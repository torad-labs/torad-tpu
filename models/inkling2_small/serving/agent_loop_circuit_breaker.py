# cython: annotation_typing=False
"""Detect exact cross-turn tool repetition without retaining conversation content."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from hashlib import blake2b
from secrets import token_bytes
from threading import Lock
from typing import Any


_DEFAULT_SALT = b"torad-tool-loop-v3"
# A public default salt alone would allow guessing common calls or short results
# offline. Keep fingerprints stable within a process, not across restarts.
_PROCESS_KEY = token_bytes(32)
_WARNING = (
    "The same tool-call pattern has repeated. Review the latest results and change your next action, "
    "or stop and explain the blocker. Do not repeat the pattern unchanged."
)


@dataclass(frozen=True)
class ToolTurnFingerprint:
    call_signature_hex: str
    result_signature_hex: str
    tool_count: int


@dataclass(frozen=True)
class ToolLoopVerdictV3:
    action: str
    detected_period: int
    repeat_count: int
    identical_result_streak: int
    warning_nudge: str
    reason: str


def _digest_key(salt: bytes) -> bytes:
    return blake2b(salt, key=_PROCESS_KEY, digest_size=32).digest()


def _blocks(content: Any) -> Sequence[Any]:
    return content if isinstance(content, (list, tuple)) else ()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def _canonical_args(value: Any) -> bytes:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return b"\x00" + value.strip().encode("utf-8", errors="surrogatepass")
    return b"\x01" + _json_bytes(value)


def _update_frame(digest: Any, data: bytes) -> None:
    digest.update(len(data).to_bytes(8, "big"))
    digest.update(data)


def _openai_calls(message: Mapping[str, Any]) -> Iterator[tuple[Any, Any, Any]]:
    for call in _blocks(message.get("tool_calls")):
        if isinstance(call, Mapping):
            function = call.get("function")
            if isinstance(function, Mapping):
                yield call.get("id"), function.get("name"), function.get("arguments", {})


def _anthropic_calls(message: Mapping[str, Any]) -> Iterator[tuple[Any, Any, Any]]:
    for block in _blocks(message.get("content")):
        if isinstance(block, Mapping) and block.get("type") == "tool_use":
            yield block.get("id"), block.get("name"), block.get("input", {})


@dataclass
class _PendingTurn:
    call_signature_hex: str
    indices_by_id: dict[str, int]
    results: list[tuple[bytes, bool] | None]

    def record_result(self, call_id: Any, message: Mapping[str, Any], key: bytes) -> None:
        if not isinstance(call_id, str):
            return
        index = self.indices_by_id.get(call_id)
        if index is None or self.results[index] is not None:
            return
        value = message.get("content", "")
        error = message.get("is_error") is True
        digest = blake2b(key=key, digest_size=8, person=b"tool-loop-reply")
        try:
            if isinstance(value, str):
                digest.update(bytes((error, 0)))
                digest.update(value.encode("utf-8", errors="surrogatepass"))
            else:
                digest.update(bytes((error, 1)))
                digest.update(_json_bytes(value))
        except (TypeError, ValueError, RecursionError):
            return  # Invalid content is not evidence of an unchanged result.
        self.results[index] = digest.digest(), error

    def summarize(self, key: bytes) -> tuple[ToolTurnFingerprint, bool]:
        digest = blake2b(key=key, digest_size=8, person=b"tool-loop-result")
        failed = False
        for result in self.results:
            if result is None:
                return ToolTurnFingerprint(self.call_signature_hex, "", len(self.results)), False
            signature, error = result
            digest.update(signature)
            failed = failed or error
        return ToolTurnFingerprint(self.call_signature_hex, digest.hexdigest(), len(self.results)), failed


def _new_turn(message: Mapping[str, Any], key: bytes) -> _PendingTurn | None:
    # Prefer the normalized representation if both are present.
    for calls in (_openai_calls(message), _anthropic_calls(message)):
        digest = blake2b(key=key, digest_size=8, person=b"tool-loop-call")
        indices = {}
        count = 0
        for call_id, name, value in calls:
            if not isinstance(name, str) or not name:
                continue
            try:
                data = _canonical_args(value)
            except (TypeError, ValueError, RecursionError):
                continue
            _update_frame(digest, name.encode("utf-8", errors="surrogatepass"))
            _update_frame(digest, data)
            if isinstance(call_id, str) and call_id:
                indices[call_id] = count
            count += 1
        if count:
            return _PendingTurn(digest.hexdigest(), indices, [None] * count)
    return None


def _is_tool_result(block: Any) -> bool:
    return isinstance(block, Mapping) and block.get("type") == "tool_result"


def _tool_turns(
    messages: Sequence[Mapping[str, Any]], key: bytes,
) -> Iterator[tuple[ToolTurnFingerprint, bool]]:
    # Do not canonicalize anything before the last human intervention. Mixed
    # user/tool content counts as intervention, as do non-text user inputs.
    start = 0
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") == "user":
            blocks = _blocks(message.get("content"))
            if not blocks or not all(_is_tool_result(block) for block in blocks):
                start = index + 1
                break

    pending = None
    for index in range(start, len(messages)):
        message = messages[index]
        role = message.get("role")
        if role == "assistant":
            turn = _new_turn(message, key)
            if turn is not None:
                if pending is not None:
                    yield pending.summarize(key)
                pending = turn
        elif pending is not None:
            if role == "tool":
                pending.record_result(message.get("tool_call_id"), message, key)
            elif role == "user":
                for block in _blocks(message.get("content")):
                    pending.record_result(block.get("tool_use_id"), block, key)
    if pending is not None:
        yield pending.summarize(key)


def extract_tool_turn_fingerprints(
    messages: Sequence[Mapping[str, Any]], *, digest_salt: bytes = _DEFAULT_SALT,
) -> tuple[ToolTurnFingerprint, ...]:
    """Fingerprint tool turns since the most recent human intervention."""
    return tuple(fingerprint for fingerprint, _ in _tool_turns(messages, _digest_key(digest_salt)))


def _trailing_cycle(calls: list[str], max_period: int) -> tuple[int, int]:
    best_period = best_repeats = 0
    length = len(calls)
    for period in range(1, min(max_period, length // 2) + 1):
        if length // period <= best_repeats:
            break
        start = length - period
        while start and calls[start - 1] == calls[start + period - 1]:
            start -= 1
        repeats = (length - start) // period
        if repeats >= 2 and repeats > best_repeats:
            best_period, best_repeats = period, repeats
    return best_period, best_repeats


def _result_streak(results: list[str]) -> int:
    if not results or not results[-1]:
        return 0
    last = results[-1]
    count = 0
    for result in reversed(results):
        if result != last:
            break
        count += 1
    return count


class AgentToolLoopBreakerV3:
    """Evaluate one transcript at a time; only aggregate counters persist.

    Thresholds count full cycles, not individual calls. Identical explicitly
    failed results can also trip the breaker without a call cycle; identical
    successful results alone cannot.
    """

    def __init__(
        self, *, warn_repeat_threshold: int = 3, reject_repeat_threshold: int = 6,
        max_cycle_period: int = 4, digest_salt: bytes = _DEFAULT_SALT,
    ):
        if not 2 <= warn_repeat_threshold <= reject_repeat_threshold:
            raise ValueError("repeat thresholds must be ordered and at least two")
        if not 1 <= max_cycle_period <= 4:
            raise ValueError("max_cycle_period must be between one and four")
        self._warn_at = warn_repeat_threshold
        self._reject_at = reject_repeat_threshold
        self._max_period = max_cycle_period
        self._key = _digest_key(digest_salt)
        self._lock = Lock()
        self._evaluated_total = 0
        self._warnings_injected = 0
        self._loops_rejected = 0
        self._period_histogram: dict[int, int] = {}

    def evaluate_messages(self, messages: Sequence[Mapping[str, Any]]) -> ToolLoopVerdictV3:
        calls, results = [], []
        failed = False
        for fingerprint, failed in _tool_turns(messages, self._key):
            calls.append(fingerprint.call_signature_hex)
            results.append(fingerprint.result_signature_hex)
        period, repeats = _trailing_cycle(calls, self._max_period)
        result_streak = _result_streak(results)
        error_streak = result_streak if failed else 0
        evidence = max(repeats, error_streak)
        if evidence >= self._reject_at:
            action = "reject_runaway_loop"
        elif evidence >= self._warn_at:
            action = "inject_loop_warning"
        else:
            action = "allow"

        if error_streak >= self._warn_at and error_streak >= repeats:
            reason = "identical_tool_error"
        elif period:
            unchanged = all(
                results[index] and results[index] == results[index + period]
                for index in range(len(results) - period * repeats, len(results) - period)
            )
            reason = "repeating_calls_and_results" if unchanged else "repeating_tool_calls"
        else:
            reason = "no_tool_loop"
        with self._lock:
            self._evaluated_total += 1
            if period:
                self._period_histogram[period] = self._period_histogram.get(period, 0) + 1
            if action == "reject_runaway_loop":
                self._loops_rejected += 1
        return ToolLoopVerdictV3(
            action, period, repeats, result_streak, _WARNING if action == "inject_loop_warning" else "", reason,
        )

    def apply_warning_if_needed(
        self, messages: Sequence[Mapping[str, Any]], verdict: ToolLoopVerdictV3,
    ) -> list[dict[str, Any]]:
        out = [dict(message) for message in messages]
        if verdict.action == "inject_loop_warning":
            warning = {"role": "developer", "content": verdict.warning_nudge}
            if not out or out[-1] != warning:
                out.append(warning)
                with self._lock:
                    self._warnings_injected += 1
        return out

    def stats(self) -> dict[str, int | dict[int, int]]:
        with self._lock:
            return {
                "evaluated_total": self._evaluated_total,
                "warnings_injected": self._warnings_injected,
                "loops_rejected": self._loops_rejected,
                "period_histogram": dict(sorted(self._period_histogram.items())),
            }
