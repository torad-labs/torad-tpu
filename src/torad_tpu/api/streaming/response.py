# cython: annotation_typing=False
"""Streaming response ownership and final tool-call validation."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Sequence
from typing import TYPE_CHECKING, Any, Optional, Tuple
from fastapi.responses import StreamingResponse

if TYPE_CHECKING:
    from torad_tpu.api.generation import GenerationCall


def _finalize_stream_tool_calls(
    tool_calls: Sequence[dict[str, Any]],
    tools: Any,
    finish_reason: Optional[str],
    healer: Any,
) -> Tuple[list, list[int]]:
    """Validate/heal tool calls at stream end.

    Returns ``(calls, bad_indices)``. Truncated finishes ("length") keep their
    partial arguments and are never flagged bad; on a complete finish,
    arguments that are neither valid JSON nor healable are reported in
    ``bad`` so the caller can fail loudly instead of committing them.
    """
    if not tool_calls:
        return [], []
    if finish_reason == "length":
        return list(tool_calls), []
    if tools and healer is not None:
        healed, audits = healer.validate_and_heal_batch(tool_calls, tools)
        bad = [i for i, a in enumerate(audits) if getattr(a, "status", None) == "invalid_json"]
        return list(healed), bad
    healed = []
    bad = []
    for i, tc in enumerate(tool_calls):
        fn = tc.get("function") if isinstance(tc, dict) else None
        args = fn.get("arguments") if isinstance(fn, dict) else None
        if isinstance(args, str) and args.strip():
            try:
                json.loads(args)
            except ValueError:
                bad.append(i)
        healed.append(tc)
    return healed, bad


class _GenerationStream(StreamingResponse):
    """Own request resources even if ASGI fails while sending response start/frames."""

    def __init__(self, iterator: AsyncGenerator[bytes, None], call: GenerationCall) -> None:
        sse_headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            **call.response_headers,
        }
        StreamingResponse.__init__(self, iterator, media_type="text/event-stream", headers=sse_headers)
        self._events = iterator
        self.call = call

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await StreamingResponse.__call__(self, scope, receive, send)
        finally:
            try:
                await self._events.aclose()
            finally:
                self.call.close()


def _sse_event(event_name: str, data: dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


# ---------------------------------------------------------------------------
# FastAPI App (OpenAI + Anthropic + Health/Metrics)
# ---------------------------------------------------------------------------
