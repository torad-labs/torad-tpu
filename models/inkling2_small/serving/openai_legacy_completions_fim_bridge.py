# cython: annotation_typing=False
"""Resolve raw legacy completions and format OpenAI text-completion responses."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Any

from models.inkling2_small.serving.logprobs_calibration_streamer import EmittedTokenLogprobEntry


_DEFAULT_FIM_TOKENS = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")
_BATCH_ERROR = "batched prompt arrays are not supported; submit single prompt or use /v1/batches"
_UNAVAILABLE_LOGPROB = -9999.0


@dataclass(frozen=True)
class ResolvedCompletionRequestV3:
    mode: str
    rendered_prompt_text: str | None
    pretokenized_ids: tuple[int, ...] | None
    echo_prefix_text: str
    suffix_text: str | None
    max_tokens: int
    temperature: float | None
    top_p: float | None
    stop_sequences: tuple[str, ...]
    logprobs_top_k: int | None
    echo: bool
    stream: bool


def _is_array(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview))


def _integer(value: Any, name: str) -> int:
    if type(value) is int:
        return value
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _boolean(value: Any, name: str) -> bool:
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean")
    return value


def _sampling_value(value: Any, name: str, upper: float) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= upper:
        raise ValueError(f"{name} must be a number between 0 and {upper:g}")
    return float(value)


def _stop_sequences(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        stops = (value,)
    elif _is_array(value) and len(value) <= 4:
        stops = tuple(value)
    else:
        raise ValueError("stop must be a string or an array of at most four strings")
    if any(not isinstance(stop, str) or not stop for stop in stops):
        raise ValueError("stop sequences must be nonempty strings")
    return stops


def _completion(
    request_id: str, model: str, created: int, text: str, finish_reason: str | None,
    logprobs_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "id": request_id, "model": model, "created": created, "object": "text_completion",
        "choices": [{"index": 0, "text": text, "finish_reason": finish_reason, "logprobs": logprobs_payload}],
    }


def _json_logprob(value: float) -> float:
    return float(value) if isfinite(value) else _UNAVAILABLE_LOGPROB


class LegacyCompletionsAndFIMBridgeV3:
    """Transport helpers only; the caller owns tokenization and generation."""

    @staticmethod
    def resolve_request(
        body: Mapping[str, Any],
        *,
        max_vocab_id: int = 201_087,
        fim_Tokens: tuple[str, str, str] = _DEFAULT_FIM_TOKENS,
        decode_tokens_fn: Callable[[Sequence[int]], str] | None = None,
    ) -> ResolvedCompletionRequestV3:
        if not isinstance(body, Mapping):
            raise ValueError("completion request must be an object")
        prompt = body.get("prompt")
        suffix = body.get("suffix")
        if suffix is not None and not isinstance(suffix, str):
            raise ValueError("suffix must be a string")
        suffix = suffix or None
        echo = _boolean(body.get("echo"), "echo")

        pretokenized_ids = None
        echo_prefix = ""
        if isinstance(prompt, str):
            if suffix is not None:
                if echo:
                    raise ValueError("echo is not supported with a suffix")
                if not _is_array(fim_Tokens) or len(fim_Tokens) != 3 or any(
                    not isinstance(token, str) or not token for token in fim_Tokens
                ):
                    raise ValueError("FIM requires three nonempty delimiter strings")
                prefix_marker, suffix_marker, middle_marker = fim_Tokens
                rendered = f"{prefix_marker}{prompt}{suffix_marker}{suffix}{middle_marker}"
                mode = "fim_infill"
            else:
                if not prompt:
                    raise ValueError("prompt must be nonempty without a suffix")
                rendered = prompt
                echo_prefix = prompt if echo else ""
                mode = "raw_text"
        elif _is_array(prompt):
            if not prompt:
                raise ValueError("token ID prompt must be nonempty")
            if any(isinstance(token, str) or _is_array(token) for token in prompt):
                raise ValueError(_BATCH_ERROR)
            if suffix is not None:
                raise ValueError("suffix requires a text prompt, not token IDs")
            vocab_max = _integer(max_vocab_id, "max_vocab_id")
            ids = tuple(_integer(token, "prompt token ID") for token in prompt)
            if vocab_max < 0 or any(not 0 <= token <= vocab_max for token in ids):
                raise ValueError(f"prompt token IDs must be between 0 and {vocab_max}")
            pretokenized_ids = ids
            rendered = None
            mode = "token_ids"
            if echo and decode_tokens_fn is not None:
                echo_prefix = decode_tokens_fn(ids)
                if not isinstance(echo_prefix, str):
                    raise ValueError("decode_tokens_fn must return text")
        else:
            raise ValueError("prompt must be a string or an array of token IDs")

        maximum = body.get("max_tokens")
        maximum = 16 if maximum is None else _integer(maximum, "max_tokens")
        if maximum <= 0:
            raise ValueError("max_tokens must be positive")
        logprobs = body.get("logprobs")
        if logprobs is not None:
            logprobs = _integer(logprobs, "logprobs")
            if not 0 <= logprobs <= 5:
                raise ValueError("logprobs must be between 0 and 5")
        return ResolvedCompletionRequestV3(
            mode=mode, rendered_prompt_text=rendered, pretokenized_ids=pretokenized_ids,
            echo_prefix_text=echo_prefix, suffix_text=suffix, max_tokens=maximum,
            temperature=_sampling_value(body.get("temperature"), "temperature", 2.0),
            top_p=_sampling_value(body.get("top_p"), "top_p", 1.0),
            stop_sequences=_stop_sequences(body.get("stop")), logprobs_top_k=logprobs,
            echo=echo, stream=_boolean(body.get("stream"), "stream"),
        )

    @staticmethod
    def format_legacy_logprobs(
        entries: Sequence[EmittedTokenLogprobEntry], *, initial_text_offset: int = 0
    ) -> dict[str, Any]:
        """Project token entries onto legacy arrays with Unicode character offsets."""
        offset = _integer(initial_text_offset, "initial_text_offset")
        if offset < 0:
            raise ValueError("initial_text_offset must be nonnegative")
        tokens = []
        token_logprobs = []
        top_logprobs = []
        offsets = []
        for entry in entries:
            tokens.append(entry.token)
            token_logprobs.append(_json_logprob(entry.logprob))
            alternatives: dict[str, float] = {}
            for candidate in entry.top_logprobs:
                value = _json_logprob(candidate.logprob)
                # Legacy objects cannot distinguish token IDs with the same display text.
                if candidate.token not in alternatives or value > alternatives[candidate.token]:
                    alternatives[candidate.token] = value
            top_logprobs.append(alternatives)
            offsets.append(offset)
            offset += len(entry.token)
        return {
            "tokens": tokens, "token_logprobs": token_logprobs,
            "top_logprobs": top_logprobs, "text_offset": offsets,
        }

    @staticmethod
    def format_completion_response(
        *, request_id: str, model: str, created: int, text: str, finish_reason: str,
        prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0,
        echo_prefix_text: str = "", logprobs_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prompt = _integer(prompt_tokens, "prompt_tokens")
        completion = _integer(completion_tokens, "completion_tokens")
        cached = _integer(cached_tokens, "cached_tokens")
        if completion < 0 or not 0 <= cached <= prompt:
            raise ValueError("token counts must be nonnegative and cached_tokens cannot exceed prompt_tokens")
        response = _completion(request_id, model, created, echo_prefix_text + text, finish_reason, logprobs_payload)
        response["usage"] = {
            "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        return response

    @staticmethod
    def format_sse_chunk(
        *, request_id: str, model: str, created: int, text_delta: str, finish_reason: str | None = None,
        logprobs_payload: dict[str, Any] | None = None, usage: dict[str, Any] | None = None,
    ) -> bytes:
        """Encode one SSE data frame. The caller sends the terminal [DONE] frame."""
        response = _completion(request_id, model, created, text_delta, finish_reason, logprobs_payload)
        if usage is not None:
            response["usage"] = usage
        payload = json.dumps(response, separators=(",", ":"), allow_nan=False)
        return f"data: {payload}\n\n".encode("utf-8")
