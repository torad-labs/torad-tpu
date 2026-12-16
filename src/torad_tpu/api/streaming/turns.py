# cython: annotation_typing=False
"""Scheduler output handling shared by all streaming and whole-response protocols."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from fastapi.responses import Response

from torad_tpu.api.admission import _scheduler_error_response, _scheduler_is_alive
from torad_tpu.api.middleware.http import _is_overloaded_error
from torad_tpu.api.prompts import _maybe_observe_autopin, _maybe_record_turn_tokens
from torad_tpu.api.services import ApiServices
from torad_tpu.scheduler.interface import OutputQueue

if TYPE_CHECKING:
    from torad_tpu.api.generation import GenerationCall

SSE_KEEPALIVE = b": keepalive\n\n"


@dataclass
class TurnOutput:
    """The reasoning, text and tool calls one generation produced so far."""

    reasoning: list[str] = field(default_factory=list)
    content: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def absorb(self, item: dict[str, Any]) -> None:
        if item.get("reasoning"):
            self.reasoning.append(item["reasoning"])
        if item.get("content"):
            self.content.append(item["content"])
        if item.get("tool_calls"):
            self.tool_calls.extend(item["tool_calls"])


@dataclass(frozen=True)
class PromptTurn:
    """A rendered, tokenized prompt and the context its completion is recorded against."""

    messages: list[dict[str, Any]]
    tools: Any
    reasoning_effort: Any
    prompt_tokens: list[int]
    vision_spans: Sequence[Any]
    input_digest: bytes | None
    page_hashes: tuple[bytes, ...] | None

    async def observe_autopin(self, services: ApiServices) -> None:
        await asyncio.to_thread(
            partial(_maybe_observe_autopin, services),
            self.messages, self.tools, self.reasoning_effort, self.prompt_tokens,
        )

    async def record_completion(
        self, services: ApiServices, output: TurnOutput, finish_reason: str, terminal: dict[str, Any],
    ) -> None:
        """Make the finished turn reusable by the next request's prefix continuity."""
        await asyncio.to_thread(
            partial(
                _maybe_record_turn_tokens,
                services,
                self.messages,
                self.tools,
                self.reasoning_effort,
                self.prompt_tokens,
                output.reasoning,
                output.content,
                output.tool_calls,
                finish_reason,
                terminal.get("generated_tokens_before_eos"),
                terminal.get("stopped_token_id"),
                precomputed_input_digest=self.input_digest,
                vision_spans=self.vision_spans,
            )
        )


class OutputPoller:
    """Wait for the next scheduler item without losing one that arrives during a timeout."""

    def __init__(self, services: ApiServices, out_q: OutputQueue, loop: asyncio.AbstractEventLoop) -> None:
        self._services = services
        self._out_q = out_q
        self._loop = loop
        self._pending: asyncio.Future[dict[str, Any] | None] | None = None

    async def wait(self, timeout: float) -> bool:
        """Return True when an item is ready for `take`; False when the timeout elapsed first."""
        if self._pending is None:
            self._pending = asyncio.ensure_future(self._services.stream_item(self._out_q, self._loop))
        done, _ = await asyncio.wait({self._pending}, timeout=timeout)
        return bool(done)

    def take(self) -> dict[str, Any] | None:
        pending, self._pending = self._pending, None
        assert pending is not None
        return pending.result()

    async def next_event(self, call: GenerationCall) -> dict[str, Any] | StreamFailure | None:
        """Return an item, a recorded failure, or a heartbeat without replacing a pending read."""
        if not await self.wait(self._services.config.sse_heartbeat_s):
            if _scheduler_is_alive(self._services):
                return None
            call.record_error("scheduler_stopped")
            return StreamFailure("scheduler_stopped", "Scheduler thread stopped unexpectedly", False)
        return stream_event(call, self.take())

    def close(self) -> None:
        if self._pending is not None and not self._pending.done():
            self._pending.cancel()


@dataclass(frozen=True)
class StreamFailure:
    code: str
    message: str
    overloaded: bool


def stream_event(call: GenerationCall, item: dict[str, Any] | None) -> dict[str, Any] | StreamFailure:
    """Classify both polled and already-consumed queue items before protocol encoding."""
    if item is None or "error" in item:
        return record_stream_failure(call, item)
    return item


def record_stream_failure(call: GenerationCall, item: dict[str, Any] | None) -> StreamFailure:
    """Account for a scheduler error item, or an output queue that closed with no terminal item."""
    code = "generation_incomplete" if item is None else str(item.get("error_code") or "scheduler_error")
    call.record_error(code, item=item)
    event = item if item is not None else {}
    return StreamFailure(
        code=code,
        message="Generation ended without a terminal result." if item is None else item["error"],
        overloaded=_is_overloaded_error(http_status=event.get("http_status"), code=str(event.get("error_code") or "")),
    )


def clamp_cached_tokens(prompt_tokens: int, cached_tokens: int | None) -> int:
    """Report at most this request's prompt as cached, and never a negative count."""
    return max(0, min(int(prompt_tokens), int(cached_tokens or 0)))


def finish_call(call: GenerationCall, terminal: dict[str, Any]) -> None:
    call.finish(
        prompt_tokens=terminal["prompt_tokens"],
        cached_tokens=clamp_cached_tokens(terminal["prompt_tokens"], terminal.get("cached_tokens")),
        completion_tokens=terminal["completion_tokens"],
        finish_reason=terminal["finish_reason"],
        accounting=terminal.get("request_accounting"),
    )


@dataclass
class DrainedOutput:
    output: TurnOutput
    terminal: dict[str, Any] | None


async def drain_output(
    call: GenerationCall,
    out_q: OutputQueue,
    loop: asyncio.AbstractEventLoop,
    *,
    anthropic: bool = False,
    on_terminal: Callable[[dict[str, Any]], None] | None = None,
    on_delta: Callable[[dict[str, Any]], None] | None = None,
) -> DrainedOutput | Response:
    """Collect one whole generation, or return the scheduler's error as its HTTP response."""
    services = call.services
    output = TurnOutput()
    terminal: dict[str, Any] | None = None
    while True:
        item = await services.stream_item(out_q, loop)
        if item is None:
            break
        if "error" in item:
            return _scheduler_error_response(call, item, anthropic=anthropic)
        if item.get("done"):
            terminal = item
            if on_terminal is not None:
                on_terminal(item)
            continue
        call.on_chunk()
        if on_delta is None:
            output.absorb(item)
        else:
            on_delta(item)
    return DrainedOutput(output, terminal)
