# cython: annotation_typing=False
"""The OpenAI chat wire format: SSE chunks and whole-response bodies."""

from __future__ import annotations

import json
from typing import Any

from torad_tpu.api.streaming.coalescing import CoalescedSSEFlushV3

SSE_DONE = b"data: [DONE]\n\n"
SSE_SCHEDULER_STOPPED = b'data: {"error":{"message":"Scheduler stopped"}}\n\n'


def _build_llama_compat_timings(
    *,
    prompt_total: int,
    cached_tokens: int,
    completion_tokens: int,
    accounting: dict[str, Any] | None,
) -> dict[str, Any]:
    p_tot = max(0, int(prompt_total))
    c_n = min(p_tot, max(0, int(cached_tokens)))
    p_n = max(0, p_tot - c_n)
    pred_n = max(0, int(completion_tokens))
    acct = accounting if isinstance(accounting, dict) else {}
    p_ms = max(0.0, float(acct.get("prefilling_ms", 0.0) or 0.0))
    d_ms = max(0.0, float(acct.get("decoding_ms", 0.0) or 0.0))
    if pred_n > 1 and d_ms > 0.0:
        pred_pps = (pred_n - 1) / (d_ms / 1000.0)
    elif pred_n == 1 and d_ms > 0.0:
        pred_pps = 1.0 / (d_ms / 1000.0)
    else:
        pred_pps = 0.0
    return {
        "cache_n": c_n,
        "prompt_n": p_n,
        "prompt_ms": round(p_ms, 3),
        "prompt_per_second": round((p_n / (p_ms / 1000.0)), 3) if (p_n > 0 and p_ms > 0.0) else 0.0,
        "predicted_n": pred_n,
        "predicted_ms": round(d_ms, 3),
        "predicted_per_second": round(pred_pps, 3),
    }


def _usage(prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> dict[str, Any]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": min(max(0, int(prompt_tokens)), max(0, int(cached_tokens)))},
    }


class ChatChunkEncoder:
    """Encode the `chat.completion.chunk` stream of one request."""

    def __init__(self, request_id: str, created: int, model: str) -> None:
        self._request_id = request_id
        self._created = created
        self._model = model

    def _chunk(self, delta: dict[str, Any], finish_reason: str | None) -> dict[str, Any]:
        return {
            "id": self._request_id,
            "object": "chat.completion.chunk",
            "created": self._created,
            "model": self._model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    @staticmethod
    def _data(payload: dict[str, Any], *, ensure_ascii: bool = False) -> bytes:
        return f"data: {json.dumps(payload, ensure_ascii=ensure_ascii)}\n\n".encode()

    def delta(self, delta: dict[str, Any]) -> bytes:
        return self._data(self._chunk(delta, None))

    def role(self) -> bytes:
        return self.delta({"role": "assistant"})

    def flush(self, frame: CoalescedSSEFlushV3) -> bytes:
        delta: dict[str, Any] = {}
        if frame.reasoning_delta:
            delta["reasoning_content"] = frame.reasoning_delta
        if frame.text_delta:
            delta["content"] = frame.text_delta
        return self.delta(delta)

    def tool_calls(self, deltas: Any) -> bytes:
        return self.delta({"tool_calls": deltas})

    def final(self, terminal: dict[str, Any]) -> bytes:
        cached = int(terminal.get("cached_tokens", 0))
        accounting = terminal.get("request_accounting")
        chunk = self._chunk({}, terminal["finish_reason"])
        chunk["usage"] = _usage(terminal["prompt_tokens"], terminal["completion_tokens"], cached)
        chunk["timings"] = _build_llama_compat_timings(
            prompt_total=terminal["prompt_tokens"],
            cached_tokens=cached,
            completion_tokens=terminal["completion_tokens"],
            accounting=accounting if isinstance(accounting, dict) else terminal,
        )
        return self._data(chunk)

    @classmethod
    def error(cls, message: str, error_type: str) -> bytes:
        # Error events keep ASCII escaping; clients already parse them that way.
        return cls._data({"error": {"message": message, "type": error_type}}, ensure_ascii=True)

    @classmethod
    def invalid_tool_call(cls) -> bytes:
        return cls._data(
            {
                "error": {
                    "message": "Assistant produced invalid tool-call arguments.",
                    "type": "api_error",
                    "code": "invalid_tool_call",
                }
            }
        )


def completion_body(
    *,
    request_id: str,
    created: int,
    model: str,
    choices: list[dict[str, Any]],
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    accounting: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": choices,
        "usage": _usage(prompt_tokens, completion_tokens, cached_tokens),
        "timings": _build_llama_compat_timings(
            prompt_total=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            accounting=accounting,
        ),
    }
