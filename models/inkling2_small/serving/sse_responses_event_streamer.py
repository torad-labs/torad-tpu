"""Typed OpenAI Responses SSE frames and one request's output lifecycle."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import index
from typing import Any
from uuid import uuid4

from models.inkling2_small.serving.openai_responses_stateful_bridge import (
    ResolvedResponsesTurnV3,
    StatefulResponsesBridgeV3,
    _response_status,
)


# Reuse the bridge's response format without retaining a transcript.
_STATELESS_FORMATTER = StatefulResponsesBridgeV3(max_stored_responses=0)


@dataclass(frozen=True)
class ResponsesSSEFrame:
    event: str
    sequence_number: int
    data: dict[str, Any]

    def encode_sse(self) -> bytes:
        payload = json.dumps(self.data, ensure_ascii=False, separators=(",", ":"))
        return f"event: {self.event}\ndata: {payload}\n\n".encode("utf-8")


def _part(kind: str, text: str) -> dict[str, Any]:
    if kind == "reasoning":
        return {"type": "summary_text", "text": text}
    return {"type": "output_text", "text": text, "annotations": []}


@dataclass
class _Item:
    kind: str
    item_id: str
    output_index: int
    call_id: str | None = None
    name: str | None = None
    fragments: list[str] = field(default_factory=list)
    closed: bool = False

    def text(self) -> str:
        return "".join(self.fragments)

    def location(self) -> dict[str, Any]:
        fields: dict[str, Any] = {"item_id": self.item_id, "output_index": self.output_index}
        if self.kind == "reasoning":
            fields["summary_index"] = 0
        elif self.kind == "message":
            fields["content_index"] = 0
        return fields

    def output(self, status: str, text: str | None = None) -> dict[str, Any]:
        item: dict[str, Any] = {"type": self.kind, "id": self.item_id, "status": status}
        if self.kind == "reasoning":
            item["summary"] = [] if text is None else [_part(self.kind, text)]
        elif self.kind == "message":
            item["role"] = "assistant"
            item["content"] = [] if text is None else [_part(self.kind, text)]
        else:
            item.update(call_id=self.call_id, name=self.name, arguments=text or "")
        return item


class ResponsesStreamAssemblerV3:
    """Assemble ordered reasoning, text, and tool deltas for a single request.

    The first fragment of each function call must arrive in call-index order
    with its ID and name. Later argument fragments may interleave between
    open calls. Switching between reasoning, text, and calls closes the
    prior channel's items; resumed reasoning and text get new output indices.
    """

    def __init__(
        self,
        *,
        response_id: str | None = None,
        model: str,
        resolved: ResolvedResponsesTurnV3,
        bridge: StatefulResponsesBridgeV3 | None = None,
        created_at: int | None = None,
    ) -> None:
        if response_id is None:
            response_id = f"resp_{uuid4().hex}"
        if not isinstance(response_id, str) or not response_id.startswith("resp_") or len(response_id) == 5:
            raise ValueError("response_id must start with resp_ and have a suffix")
        self.response_id = response_id
        self.created_at = int(time.time()) if created_at is None else index(created_at)
        self._suffix = response_id[5:]
        self._model = model
        self._resolved = resolved
        self._formatter = bridge if bridge is not None else _STATELESS_FORMATTER
        self._sequence = 0
        self._opened = False
        self._terminal = False
        self._items: list[_Item] = []
        self._open_text: _Item | None = None
        self._text_kinds: set[str] = set()
        self._calls: list[_Item] = []
        self._open_calls: list[_Item] = []

    def _frame(self, event: str, **payload: Any) -> ResponsesSSEFrame:
        sequence = self._sequence
        self._sequence += 1
        return ResponsesSSEFrame(event, sequence, {"type": event, "sequence_number": sequence, **payload})

    def _response_shell(
        self, status: str, *, output: list[dict[str, Any]] | None = None,
        error: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return {
            "id": self.response_id, "object": "response", "created_at": self.created_at, "model": self._model,
            "status": status, "previous_response_id": self._resolved.previous_response_id,
            "output": output if output is not None else [],
            "error": error, "incomplete_details": None, "usage": None,
        }

    def open_stream(self) -> tuple[ResponsesSSEFrame, ...]:
        """Start the stream exactly once, before accepting deltas."""
        if self._opened or self._terminal:
            raise RuntimeError("response stream has already been opened or terminated")
        self._opened = True
        return (
            self._frame("response.created", response=self._response_shell("in_progress")),
            self._frame("response.in_progress", response=self._response_shell("in_progress")),
        )

    def _require_open(self) -> None:
        if not self._opened or self._terminal:
            raise RuntimeError("response stream is not open")

    def _start_item(
        self, frames: list[ResponsesSSEFrame], kind: str, item_id: str, *,
        call_id: str | None = None, name: str | None = None,
    ) -> _Item:
        item = _Item(kind, item_id, len(self._items), call_id, name)
        self._items.append(item)
        frames.append(self._frame(
            "response.output_item.added", output_index=item.output_index, item=item.output("in_progress")
        ))
        if kind != "function_call":
            event = "response.reasoning_summary_part.added" if kind == "reasoning" else "response.content_part.added"
            frames.append(self._frame(event, **item.location(), part=_part(kind, "")))
        return item

    def _close_item(
        self, frames: list[ResponsesSSEFrame], item: _Item | None, status: str = "completed"
    ) -> None:
        if item is None or item.closed:
            return
        text = item.text()
        location = item.location()
        if item.kind == "reasoning":
            frames.extend((
                self._frame("response.reasoning_summary_text.done", **location, text=text),
                self._frame("response.reasoning_summary_part.done", **location, part=_part(item.kind, text)),
            ))
        elif item.kind == "message":
            frames.extend((
                self._frame("response.output_text.done", **location, text=text, logprobs=[]),
                self._frame("response.content_part.done", **location, part=_part(item.kind, text)),
            ))
        else:
            frames.append(self._frame(
                "response.function_call_arguments.done", **location, name=item.name, arguments=text
            ))
        frames.append(self._frame(
            "response.output_item.done", output_index=item.output_index, item=item.output(status, text)
        ))
        item.closed = True

    def _close_channel(self, frames: list[ResponsesSSEFrame]) -> None:
        self._close_item(frames, self._open_text)
        self._open_text = None
        for item in self._open_calls:
            self._close_item(frames, item)
        self._open_calls.clear()

    def _push_text(self, kind: str, delta: str) -> tuple[ResponsesSSEFrame, ...]:
        if not isinstance(delta, str):
            raise ValueError("reasoning delta must be text" if kind == "reasoning" else "output delta must be text")
        if not delta:
            return ()
        self._require_open()
        frames: list[ResponsesSSEFrame] = []
        if self._open_text is None or self._open_text.kind != kind:
            self._close_channel(frames)
            prefix = "rs" if kind == "reasoning" else "msg"
            ordinal = f"_{len(self._items)}" if kind in self._text_kinds else ""
            self._open_text = self._start_item(frames, kind, f"{prefix}_{self._suffix}{ordinal}")
            self._text_kinds.add(kind)
        self._open_text.fragments.append(delta)
        if kind == "reasoning":
            frames.append(self._frame(
                "response.reasoning_summary_text.delta", **self._open_text.location(), delta=delta,
            ))
        else:
            frames.append(self._frame("response.output_text.delta", **self._open_text.location(), delta=delta, logprobs=[]))
        return tuple(frames)

    def push_reasoning_delta(self, delta: str) -> tuple[ResponsesSSEFrame, ...]:
        return self._push_text("reasoning", delta)

    def push_text_delta(self, delta: str) -> tuple[ResponsesSSEFrame, ...]:
        return self._push_text("message", delta)

    def push_function_call_delta(
        self,
        *,
        call_index: int,
        call_id: str | None = None,
        name: str | None = None,
        arguments_delta: str = "",
    ) -> tuple[ResponsesSSEFrame, ...]:
        self._require_open()
        call_index = index(call_index)
        if not isinstance(arguments_delta, str):
            raise ValueError("function arguments delta must be text")
        if not 0 <= call_index <= len(self._calls):
            raise ValueError("first fragments of function calls must arrive in index order")

        frames: list[ResponsesSSEFrame] = []
        if call_index == len(self._calls):
            if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
                raise ValueError("opening a function call requires call_id and name")
            if self._open_text is not None:
                self._close_channel(frames)
            item = self._start_item(
                frames, "function_call", f"fc_{self._suffix}_{call_index}", call_id=call_id, name=name
            )
            self._calls.append(item)
            self._open_calls.append(item)
        else:
            item = self._calls[call_index]
            if (call_id is not None and call_id != item.call_id) or (name is not None and name != item.name):
                raise ValueError("function call ID and name cannot change after opening")
            if item.closed and arguments_delta:
                raise ValueError("function call arguments cannot change after closing")

        if arguments_delta:
            item.fragments.append(arguments_delta)
            frames.append(self._frame("response.function_call_arguments.delta", **item.location(), delta=arguments_delta))
        return tuple(frames)

    def finalize(
        self,
        *,
        finish_reason: str = "stop",
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        committed_token_ids: Sequence[int] | None = None,
    ) -> tuple[ResponsesSSEFrame, ...]:
        """Build and optionally store the final response before closing its stream."""
        self._require_open()
        status, _ = _response_status(finish_reason)
        items = self._items or [_Item("message", f"msg_{self._suffix}", 0)]
        response = self._formatter.build_and_store_response(
            response_id=self.response_id,
            model=self._model,
            resolved=self._resolved,
            content="".join(item.text() for item in items if item.kind == "message"),
            reasoning_content="".join(item.text() for item in items if item.kind == "reasoning"),
            tool_calls=[
                {"id": item.call_id, "function": {"name": item.name, "arguments": item.text()}}
                for item in self._calls
            ],
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            committed_token_ids=committed_token_ids,
            _created_at=self.created_at,
            _output_items=[item.output("completed" if item.closed else status, item.text()) for item in items],
        )
        frames: list[ResponsesSSEFrame] = []
        if not self._items:
            self._start_item(frames, "message", items[0].item_id)
        for item in self._items:
            self._close_item(frames, item, status)
        self._terminal = True
        frames.append(self._frame(f"response.{status}", response=response))
        return tuple(frames)

    def fail(self, code: str, message: str) -> tuple[ResponsesSSEFrame, ...]:
        """Terminate without saving the unfinished assistant turn."""
        if self._terminal:
            raise RuntimeError("response stream has already terminated")
        output = [
            item.output("completed" if item.closed else "incomplete", item.text())
            for item in self._items
        ]
        response = self._response_shell("failed", output=output, error={"code": code, "message": message})
        self._terminal = True
        return (self._frame("response.failed", response=response),)
