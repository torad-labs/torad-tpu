# cython: annotation_typing=False
"""The Anthropic messages wire format: SSE content blocks and whole-message bodies."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator, Sequence
from typing import Any

from torad_tpu.api.services import ApiServices
from torad_tpu.api.streaming.response import _sse_event


def stop_reason_for(finish_reason: str, matched_stop: str | None) -> str:
    if matched_stop is not None:
        return "stop_sequence"
    if finish_reason == "tool_calls":
        return "tool_use"
    return "max_tokens" if finish_reason == "length" else "end_turn"


def _tool_use_id(raw_id: Any) -> str:
    return raw_id or f"toolu_{uuid.uuid4().hex[:12]}"


def tool_use_block(tool_call: dict[str, Any]) -> dict[str, Any]:
    """A completed tool call as a `tool_use` block of a whole message."""
    function = tool_call.get("function") or {}
    raw_args = function.get("arguments")
    tool_input: dict[str, Any]
    if not raw_args:
        tool_input = {}
    else:
        try:
            parsed = json.loads(raw_args)
            tool_input = parsed if isinstance(parsed, dict) else {"value": parsed}
        except Exception:
            tool_input = {"_raw_arguments": str(raw_args)}
    return {
        "type": "tool_use",
        "id": _tool_use_id(tool_call.get("id")),
        "name": function.get("name", ""),
        "input": tool_input,
    }


def message_body(
    *,
    message_id: str,
    model: str,
    blocks: list[dict[str, Any]],
    finish_reason: str,
    matched_stop: str | None,
    usage: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason_for(finish_reason, matched_stop),
        "stop_sequence": matched_stop,
        "usage": usage,
    }


class AnthropicStreamEncoder:
    """Encode one request's `message_*` and `content_block_*` events.

    Tracks the open content block so that switching between thinking, text and
    tool use closes the previous block, and so that an error can always end
    every block that was started. Methods that emit several frames are
    generators: frames produced before a failure have already been sent.
    """

    def __init__(self, services: ApiServices, documents: Sequence[Any], *, message_id: str, input_tokens: int) -> None:
        self._services = services
        self._documents = documents
        self._citations_enabled = any(doc.citations_enabled for doc in documents)
        self._message_id = message_id
        self._input_tokens = input_tokens
        self._index = -1
        self._open_type: str | None = None
        self._open_tools: dict[int, int] = {}
        self._thinking: list[str] = []
        self._citation_text: list[str] = []

    @staticmethod
    def _stop(index: int) -> bytes:
        return _sse_event("content_block_stop", {"type": "content_block_stop", "index": index})

    @staticmethod
    def _delta(index: int, delta: dict[str, Any]) -> bytes:
        return _sse_event("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta})

    def _start(self, content_block: dict[str, Any]) -> bytes:
        self._index += 1
        return _sse_event(
            "content_block_start",
            {"type": "content_block_start", "index": self._index, "content_block": content_block},
        )

    @staticmethod
    def _tool_use(tool_id: Any, name: Any) -> dict[str, Any]:
        return {"type": "tool_use", "id": _tool_use_id(tool_id), "name": name, "input": {}}

    @staticmethod
    def ping() -> bytes:
        return _sse_event("ping", {"type": "ping"})

    def message_start(self, *, usage: dict[str, Any] | None = None) -> bytes:
        start_usage = (
            {**usage, "output_tokens": 0}
            if usage is not None
            else {"input_tokens": self._input_tokens, "output_tokens": 0}
        )
        return _sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": self._message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self._services.config.model_id,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": start_usage,
                },
            },
        )

    def _close_citations(self) -> bytes:
        # Citations are only known once the whole text is in, so the blocks are emitted now.
        frames: list[bytes] = []
        blocks = self._services.protocols.anthropic_doc_bridge.parse_assistant_citations(
            "".join(self._citation_text), self._documents
        )
        self._citation_text.clear()
        for block in blocks:
            frames.append(self._start({"type": "text", "text": "", "citations": []}))
            frames.append(self._delta(self._index, {"type": "text_delta", "text": block["text"]}))
            for citation in block.get("citations", ()):
                frames.append(self._delta(self._index, {"type": "citations_delta", "citation": citation}))
            frames.append(self._stop(self._index))
        return b"".join(frames)

    def close_open(self) -> bytes | None:
        if self._open_type is None:
            return None
        previous, self._open_type = self._open_type, None
        if previous == "citation_text":
            return self._close_citations()
        stop = self._stop(self._index)
        if previous != "thinking":
            return stop
        codec = self._services.protocols.thinking_signature_codec
        try:
            signature = codec.sign_thinking(
                "".join(self._thinking), model_id=self._services.config.model_id, block_index=self._index
            )
        except Exception:
            # Keep the block open so the error path closes it with content_block_stop.
            self._open_type = previous
            raise
        self._thinking.clear()
        return _sse_event("content_block_delta", codec.format_sse_signature_delta(self._index, signature)) + stop

    def _close_open_on_error(self) -> bytes:
        frames: list[bytes] = []
        if self._open_type == "citation_text":
            # No content_block_start was emitted while buffering citation_text.
            self._citation_text.clear()
            self._open_type = None
        elif self._open_type is not None:
            closed = self._index
            # Close the block without computing the thinking signature:
            # the error path must always be able to terminate the block.
            self._open_type = None
            frames.append(self._stop(closed))
            for tool_index, block_index in list(self._open_tools.items()):
                if block_index == closed:
                    self._open_tools.pop(tool_index, None)
        for _, block_index in sorted(self._open_tools.items(), key=lambda entry: entry[1]):
            frames.append(self._stop(block_index))
        self._open_tools.clear()
        return b"".join(frames)

    def failure(self, error_type: str, message: str) -> list[bytes]:
        """End every open block, then the stream with an `error` event."""
        closing = self._close_open_on_error()
        error = _sse_event("error", {"type": "error", "error": {"type": error_type, "message": message}})
        return [closing, error] if closing else [error]

    def reasoning(self, text: str) -> Iterator[bytes]:
        if self._open_type != "thinking":
            closing = self.close_open()
            if closing:
                yield closing
            self._open_type = "thinking"
            yield self._start({"type": "thinking", "thinking": ""})
        self._thinking.append(text)
        yield self._delta(self._index, {"type": "thinking_delta", "thinking": text})

    def text(self, text: str) -> Iterator[bytes]:
        target = "citation_text" if self._citations_enabled else "text"
        if self._open_type != target:
            closing = self.close_open()
            if closing:
                yield closing
            self._open_type = target
            if not self._citations_enabled:
                yield self._start({"type": "text", "text": ""})
        if self._citations_enabled:
            self._citation_text.append(text)
        else:
            yield self._delta(self._index, {"type": "text_delta", "text": text})

    def tool_deltas(self, deltas: Sequence[dict[str, Any]]) -> Iterator[bytes]:
        """Stream tool_use blocks token by token so long tool calls do not stall the client."""
        for delta in deltas:
            tool_index = int(delta.get("index", 0))
            function = delta.get("function") or {}
            if tool_index not in self._open_tools:
                closing = self.close_open()
                if closing:
                    yield closing
                self._open_type = "tool_use"
                start = self._start(self._tool_use(delta.get("id"), function.get("name", "")))
                self._open_tools[tool_index] = self._index
                yield start
            arguments = function.get("arguments", "")
            if arguments:
                yield self._delta(
                    self._open_tools[tool_index], {"type": "input_json_delta", "partial_json": arguments}
                )

    def tool_calls(self, calls: Sequence[dict[str, Any]]) -> Iterator[bytes]:
        """Finish streamed tool calls, or emit whole blocks for calls that were never streamed."""
        for call in calls:
            tool_index = int(call.get("index", -1))
            streamed = tool_index in self._open_tools
            if streamed:
                self._open_tools.pop(tool_index, None)
            closing = self.close_open()
            if closing:
                yield closing
            if streamed:
                continue
            function = call.get("function") or {}
            yield self._start(self._tool_use(call.get("id"), function.get("name", "")))
            yield self._delta(
                self._index, {"type": "input_json_delta", "partial_json": function.get("arguments", "{}")}
            )
            yield self._stop(self._index)

    def message_end(
        self,
        finish_reason: str,
        matched_stop: str | None,
        output_tokens: int,
        *,
        usage: dict[str, Any] | None = None,
    ) -> Iterator[bytes]:
        closing = self.close_open()
        if closing:
            yield closing
        delta_usage = (
            {**usage, "output_tokens": output_tokens}
            if usage is not None
            else {"output_tokens": output_tokens}
        )
        yield _sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason_for(finish_reason, matched_stop), "stop_sequence": matched_stop},
                "usage": delta_usage,
            },
        )
        yield _sse_event("message_stop", {"type": "message_stop"})
