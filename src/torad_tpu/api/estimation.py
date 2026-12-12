# cython: annotation_typing=False
"""Pre-tokenization admission and QoS estimates for Inkling 2 Small.

The admission proof is for the published tokenizer.json SHA-256
7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6 and
`render_inkling2_prompt` without tokenizer truncation. A custom serving
tokenizer may use the estimate for QoS, but must not use this admission verdict.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from threading import Lock
from typing import Any, Mapping, Sequence

from torad_tpu.config.context import COMPACT_MARKERS


# The lossless ByteLevel BPE vocabulary covers every byte, and no token (including
# added tokens) represents more than 46 input bytes. Offline samples cannot lower
# that ceiling: an unseen request may use longer tokens than every sample so far.
_TOKENIZER_MAX_BYTES = 46
_SAFETY_MARGIN = 1.15
_CHUNK = 32_768

# Assign each " ASCII-letter" match to the token containing the letter. Across
# the complete decoded vocabulary, a token contains at most one such match,
# counting an initial ASCII letter as a possible match across the token boundary.
# Non-ASCII UTF-8 bytes cannot represent a space or an ASCII letter.
_WORD_CLASS = bytes(1 if i == 32 else 2 if 65 <= i <= 90 or 97 <= i <= 122 else 0
                    for i in range(256))
_JSON_ESCAPE = bytes(1 if i in (8, 9, 10, 12, 13, 34, 92) else 2 if i < 32 else 0
                     for i in range(256))
_MARKER_OVERLAP = max(map(len, COMPACT_MARKERS)) - 1
_IMAGE_PARTS = ("image", "input_image", "image_url")
_TEXT_PARTS = ("text", "input_text")


@dataclass(frozen=True)
class TokenBoundEstimate:
    strict_lower_bound_tokens: int
    estimated_tokens: int
    utf8_bytes: int
    message_count: int
    tool_schema_bytes: int
    guaranteed_over_context: bool
    is_compaction: bool


def _utf8_size(value: str) -> int:
    if value.isascii():
        return len(value)
    return sum(
        len(value[start : start + _CHUNK].encode("utf-8", errors="surrogatepass"))
        for start in range(0, len(value), _CHUNK)
    )


def _json_size(value: Any) -> int:
    """Size compact, non-ASCII-escaped JSON without copying a large string."""
    if isinstance(value, str):
        size = 2
        for start in range(0, len(value), _CHUNK):
            raw = value[start:start + _CHUNK].encode("utf-8", errors="surrogatepass")
            classes = raw.translate(_JSON_ESCAPE)
            size += len(raw) + classes.count(b"\x01") + 5 * classes.count(b"\x02")
        return size
    if isinstance(value, dict):
        return 2 + max(0, len(value) - 1) + sum(
            _json_size(key) + 1 + _json_size(item) for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return 2 + max(0, len(value) - 1) + sum(_json_size(item) for item in value)
    return len(json.dumps(value))


def _schema_size(tools: Sequence[Mapping[str, Any]] | None) -> int:
    size = 0
    for tool in tools or ():
        if isinstance(tool, dict):
            fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
            size += (1 if size else 2) + _json_size({
                "description": fn.get("description") or "",
                "name": fn.get("name", ""),
                "parameters": fn.get("parameters") or fn.get("input_schema") or {},
                "type": tool.get("type") or "function",
            })
    return size


def _tool_call_sizes(call: dict[str, Any]) -> tuple[int, int]:
    fn = call["function"] if isinstance(call.get("function"), dict) else call
    name = str(fn.get("name", ""))
    args = fn.get("arguments", fn.get("input", {}))
    fixed = _utf8_size(name) + _json_size(name) + len('{"name":,"args":}')
    if isinstance(args, str):
        # The renderer parses and serializes string arguments, so source bytes
        # (e.g. JSON indentation) are useful for QoS, but cannot justify a 400.
        return fixed + max(2, _utf8_size(args)), fixed + 2
    size = fixed + _json_size(args if isinstance(args, dict) else {})
    return size, size


def _contains_compaction_marker(text: str) -> bool:
    # The existing detector joins fields with a newline; none of its markers
    # contains one. Look across chunk boundaries, but never across fields.
    for start in range(0, len(text), _CHUNK):
        chunk = text[max(0, start - _MARKER_OVERLAP) : start + _CHUNK].lower()
        if any(marker in chunk for marker in COMPACT_MARKERS):
            return True
    return False


def _content_parts(content: Any):
    """Yield exactly the text and image placeholders that the renderer emits."""
    if isinstance(content, str):
        yield content, True
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                yield part, True
            elif isinstance(part, dict):
                kind = part.get("type", "text")
                if kind in _TEXT_PARTS:
                    value = part.get("text", "")
                    yield str(value), isinstance(value, str)
                elif kind in _IMAGE_PARTS:
                    yield None, False


def _text_size_and_starts(text: str) -> tuple[int, int]:
    size = starts = 0
    last_space = False
    for start in range(0, len(text), _CHUNK):
        raw = text[start:start + _CHUNK].encode("utf-8", errors="surrogatepass")
        classes = raw.translate(_WORD_CLASS)
        size += len(raw)
        starts += classes.count(b"\x01\x02") + (last_space and classes[0] == 2)
        last_space = classes[-1] == 1
    return size, starts


def _measure(messages: Sequence[Mapping[str, Any]], schema: int) -> tuple[int, int, int, int, bool]:
    size = known_size = schema
    starts = 0
    # Exactly three reserved markers frame the thinking-effort directive and
    # another three frame a nonempty tool declaration. These literal added-token
    # markers cannot be absorbed into an adjacent BPE token or another marker.
    frames = 3 + (3 if schema else 0)
    compaction = False
    last = len(messages) - 1
    for index, message in enumerate(messages):
        role = str(message.get("role", ""))
        compact_role = role in ("system", "developer") or (index == last and role == "user")
        detect_compaction = not compaction and compact_role and isinstance(message, dict)
        content = message.get("content")
        reasoning = message.get("reasoning_content") if role == "assistant" else None
        calls = message.get("tool_calls") if role == "assistant" else None

        for value, marker_text in _content_parts(content):
            if value is None:
                frames += 4  # role, image content, image placeholder, end
                continue
            if isinstance(content, str) and not value and (calls or reasoning):
                continue
            value_size, word_starts = _text_size_and_starts(value)
            size += value_size
            known_size += value_size
            starts += word_starts
            frames += 3
            if detect_compaction and marker_text and _contains_compaction_marker(value):
                compaction = True
                detect_compaction = False
        if reasoning:
            value = str(reasoning)
            reasoning_size, word_starts = _text_size_and_starts(value)
            size += reasoning_size
            known_size += reasoning_size
            starts += word_starts
            frames += 3
        for call in calls or ():
            if isinstance(call, dict):
                approximate, known = _tool_call_sizes(call)
                size += approximate
                known_size += known
                frames += 3
        if role == "assistant":
            frames += 1  # end-sampling marker, even for an empty assistant turn
    return size, known_size, starts, frames, compaction


class PreTokenizationContextGuardV3:
    """Keep the learned QoS estimate separate from the tokenizer-proven bound.

    `effective_max_bytes_per_token` reports the observation-based ratio; the
    proof also enforces the independent vocabulary ceiling above.
    """

    def __init__(
        self,
        *,
        max_context: int = 327_680,
        conservative_max_bytes_per_token: float = 8.0,
        initial_bytes_per_token: float = 3.75,
        min_calibration_tokens: int = 256,
        ema_alpha: float = 0.15,
    ):
        if max_context < 1 or min_calibration_tokens < 1:
            raise ValueError("context and calibration thresholds must be positive")
        if not all(math.isfinite(ratio) and ratio > 0 for ratio in
                   (conservative_max_bytes_per_token, initial_bytes_per_token)):
            raise ValueError("bytes-per-token ratios must be positive and finite")
        if not 0 < ema_alpha <= 1:
            raise ValueError("ema_alpha must be in (0, 1]")

        self._max_context = max_context
        self._min_calibration_tokens = min_calibration_tokens
        self._ema_alpha = ema_alpha
        self._effective_bytes_per_token = initial_bytes_per_token
        self._effective_max_bytes_per_token = conservative_max_bytes_per_token
        # Learn separate densities so tool declarations do not train the same
        # prediction as text-dominated turns. Cold schemas default to denser JSON.
        self._bytes_per_token = [initial_bytes_per_token, initial_bytes_per_token * 0.8]
        self._lock = Lock()
        self._estimates_total = 0
        self._early_rejections_400 = 0
        self._compaction_bypasses = 0
        self._calibration_samples = 0
        self._sum_abs_pct_error = 0.0

    def estimate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> TokenBoundEstimate:
        schema = _schema_size(tools)
        size, known_size, starts, frames, compaction = _measure(messages, schema)
        shape = schema * 2 > size
        # Calibration sees unrendered source bytes; only the vocabulary can bound
        # how many known rendered bytes a token covers.
        byte_floor = (known_size + _TOKENIZER_MAX_BYTES - 1) // _TOKENIZER_MAX_BYTES
        lower = frames + max(byte_floor, starts)
        with self._lock:
            over_context = lower >= self._max_context
            reject = over_context and not compaction
            estimated = max(lower, math.ceil(size / self._bytes_per_token[shape]))
            self._estimates_total += 1
            self._compaction_bypasses += int(over_context and compaction)
            self._early_rejections_400 += int(reject)
        return TokenBoundEstimate(lower, estimated, size, len(messages), schema, reject, compaction)

    def observe_actual_encoding(self, estimate: TokenBoundEstimate, actual_tokens: int) -> None:
        if actual_tokens <= 0:
            return
        ratio = estimate.utf8_bytes / actual_tokens
        with self._lock:
            self._effective_max_bytes_per_token = max(
                self._effective_max_bytes_per_token, ratio * _SAFETY_MARGIN,
            )
            if actual_tokens < self._min_calibration_tokens:
                return
            self._calibration_samples += 1
            self._sum_abs_pct_error += 100 * abs(estimate.estimated_tokens - actual_tokens) / actual_tokens
            if ratio > 0:
                alpha = self._ema_alpha
                shape = estimate.tool_schema_bytes * 2 > estimate.utf8_bytes
                self._effective_bytes_per_token += alpha * (ratio - self._effective_bytes_per_token)
                self._bytes_per_token[shape] += alpha * (ratio - self._bytes_per_token[shape])

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "estimates_total": self._estimates_total,
                "early_rejections_400": self._early_rejections_400,
                "compaction_bypasses": self._compaction_bypasses,
                "calibration_samples": self._calibration_samples,
                "effective_bytes_per_token": self._effective_bytes_per_token,
                "effective_max_bytes_per_token": self._effective_max_bytes_per_token,
                "mean_abs_pct_error": self._sum_abs_pct_error / max(1, self._calibration_samples),
            }
