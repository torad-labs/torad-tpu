# cython: annotation_typing=False
"""Deliver an admitted Anthropic messages request as an SSE stream or as one message."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterator, Sequence
from functools import partial
from typing import Any

from fastapi.responses import Response
from starlette.requests import ClientDisconnect

from torad_tpu.api.anthropic.turn import AnthropicAdmission, AnthropicTurn
from torad_tpu.api.anthropic.wire import (
    AnthropicStreamEncoder,
    message_body,
    tool_use_block,
)
from torad_tpu.api.generation import GenerationCall, GenerationResult
from torad_tpu.api.middleware.http import _exception_is_overloaded
from torad_tpu.api.prompts import _render_and_encode_plan, _warm_prefix_tokens
from torad_tpu.api.services import ApiServices
from torad_tpu.api.streaming.response import (
    _GenerationStream,
    _finalize_stream_tool_calls,
)
from torad_tpu.api.streaming.turns import (
    SSE_KEEPALIVE,
    OutputPoller,
    TurnOutput,
    drain_output,
    finish_call,
    StreamFailure,
)
from torad_tpu.api.streaming.utf8 import sanitize_utf8_text_strict
from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt


class _AnthropicStream:
    """One streaming messages response: `message_start`, content blocks, then `message_stop`."""

    def __init__(self, call: GenerationCall, turn: AnthropicTurn, admission: AnthropicAdmission) -> None:
        self._call = call
        self._turn = turn
        self._services = call.services
        self._encoder = AnthropicStreamEncoder(
            self._services,
            turn.documents,
            message_id=admission.message_id,
            input_tokens=len(turn.prompt.prompt_tokens),
        )
        self._poller = OutputPoller(self._services, admission.queue, admission.loop)
        self._output = TurnOutput()

    async def events(self) -> AsyncGenerator[bytes, None]:
        call, encoder = self._call, self._encoder
        try:
            prompt_len = len(self._turn.prompt.prompt_tokens)
            est_cached = _warm_prefix_tokens(
                self._services,
                self._turn.prompt.prompt_tokens,
                precomputed_hashes=self._turn.prompt.page_hashes,
            )
            start_usage = await _attribute_anthropic_usage(
                self._services,
                self._turn,
                prompt_tokens=prompt_len,
                cached_tokens=est_cached,
                output_tokens=0,
            )
            yield encoder.message_start(usage=start_usage)
            while True:
                item = await self._poller.next_event(call)
                if item is None:
                    yield SSE_KEEPALIVE + encoder.ping()
                    continue
                if isinstance(item, StreamFailure):
                    for frame in encoder.failure(
                        "overloaded_error" if item.overloaded else "api_error", item.message
                    ):
                        yield frame
                    return
                if item.get("done"):
                    break
                for frame in self._deliver(item):
                    yield frame
            # The scheduler flushes its stop holdback before sending this terminal item.
            for frame in await self._finish(item):
                yield frame
        except ClientDisconnect:
            raise
        except Exception as exc:
            call.record_error("scheduler_error")
            for frame in encoder.failure(
                "overloaded_error" if _exception_is_overloaded(exc) else "api_error",
                str(exc) or type(exc).__name__,
            ):
                yield frame
        finally:
            self._poller.close()

    def _deliver(self, item: dict[str, Any]) -> Iterator[bytes]:
        self._call.on_chunk()
        output, encoder = self._output, self._encoder
        if item.get("reasoning"):
            output.reasoning.append(item["reasoning"])
            yield from encoder.reasoning(item["reasoning"])
        if item.get("content"):
            output.content.append(item["content"])
            yield from encoder.text(item["content"])
        yield from encoder.tool_deltas(item.get("tool_call_deltas") or [])
        calls = item.get("tool_calls") or []
        output.tool_calls.extend(calls)
        yield from encoder.tool_calls(calls)

    async def _finish(self, terminal: dict[str, Any]) -> list[bytes]:
        """Account for the finished turn; return the frames that end the stream."""
        call, turn, output = self._call, self._turn, self._output
        finish_reason = terminal["finish_reason"]
        output.tool_calls, invalid = _finalize_stream_tool_calls(
            output.tool_calls, turn.prompt.tools, finish_reason, self._services.policy.tool_call_healer
        )
        if invalid:
            call.record_error("tool_call_invalid", item=terminal)
            return self._encoder.failure("api_error", "Assistant produced invalid tool-call arguments.")
        completion_tokens = int(terminal["completion_tokens"])
        prompt_tokens = int(terminal.get("prompt_tokens", len(turn.prompt.prompt_tokens)))
        cached_tokens = int(terminal.get("cached_tokens", 0))
        finish_call(call, terminal)
        await turn.prompt.record_completion(self._services, output, finish_reason, terminal)
        usage = await _attribute_anthropic_usage(
            self._services,
            turn,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            output_tokens=completion_tokens,
        )
        return list(
            self._encoder.message_end(
                finish_reason, terminal.get("stop_sequence"), completion_tokens, usage=usage
            )
        )


def stream_anthropic(call: GenerationCall, turn: AnthropicTurn, admission: AnthropicAdmission) -> Response:
    return _GenerationStream(_AnthropicStream(call, turn, admission).events(), call)


class _PrefixTokenCounter:
    """Count the prompt tokens before each cache breakpoint, in the order they were declared."""

    def __init__(self, services: ApiServices, turn: AnthropicTurn) -> None:
        self._services = services
        self._turn = turn
        self._specs = iter(turn.breakpoints)

    def __call__(self, prefix_messages: Sequence[dict[str, Any]], include_tools: bool) -> int:
        services, turn = self._services, self._turn
        spec = next(self._specs)
        tools = turn.raw_tools[: spec.tool_prefix_count] if turn.raw_tools and include_tools else None
        if (
            len(prefix_messages) == len(turn.prompt.messages)
            and tools == turn.prompt.tools
            and list(prefix_messages) == turn.prompt.messages
        ):
            return len(turn.prompt.prompt_tokens)
        if any(isinstance(m.get("content"), list) for m in prefix_messages):
            return len(
                _render_and_encode_plan(
                    services, list(prefix_messages), tools, turn.prompt.reasoning_effort, venc=turn.vision_encoder,
                )
            )
        if services.prompts.end_sampling_id is not None:
            return len(
                _render_and_encode_plan(
                    services, list(prefix_messages), tools, turn.prompt.reasoning_effort, venc=turn.vision_encoder,
                )
            )
        rendered = render_inkling2_prompt(
            list(prefix_messages), tools=tools, reasoning_effort=turn.prompt.reasoning_effort
        )
        return len(services.prompts.tokenizer.encode(rendered, add_special_tokens=False).ids)


async def _attribute_anthropic_usage(
    services: ApiServices,
    turn: AnthropicTurn,
    *,
    prompt_tokens: int,
    cached_tokens: int,
    output_tokens: int,
) -> dict[str, Any]:
    planner = services.protocols.anthropic_cache_planner
    if turn.breakpoints:
        token_plan = await asyncio.to_thread(
            planner.resolve_token_offsets,
            turn.breakpoints,
            encode_prefix_len_fn=_PrefixTokenCounter(services, turn),
            total_prompt_tokens=prompt_tokens,
        )
        return planner.attribute_usage(
            total_prompt_tokens=prompt_tokens,
            matched_cached_tokens=cached_tokens,
            token_plan=token_plan,
        ).to_anthropic_usage_dict(output_tokens)
    if cached_tokens > 0:
        cached = min(prompt_tokens, cached_tokens)
        return {
            "input_tokens": max(0, prompt_tokens - cached),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached,
            "output_tokens": output_tokens,
        }
    return {"input_tokens": prompt_tokens, "output_tokens": output_tokens}


async def complete_anthropic(
    call: GenerationCall, turn: AnthropicTurn, admission: AnthropicAdmission
) -> GenerationResult:
    services = call.services
    drained = await drain_output(
        call, admission.queue, admission.loop, anthropic=True, on_terminal=partial(finish_call, call)
    )
    if isinstance(drained, Response):
        return drained
    incomplete = call.incomplete_response(anthropic=True)
    if incomplete is not None:
        return incomplete

    output = drained.output
    terminal = drained.terminal if drained.terminal is not None else {}
    finish_reason = terminal.get("finish_reason", "stop")
    prompt_tokens = terminal.get("prompt_tokens", len(turn.prompt.prompt_tokens))
    cached_tokens = int(terminal.get("cached_tokens", 0))
    completion_tokens = terminal.get("completion_tokens", 0)
    await turn.prompt.record_completion(services, output, finish_reason, terminal)

    tool_calls = output.tool_calls
    if turn.tool_choice is not None:
        post = services.policy.tool_choice_governor.postprocess_assistant_output(
            turn.tool_choice, text="".join(output.content), tool_calls=tool_calls, strict=False,
        )
        tool_calls = list(post.tool_calls)
        if not tool_calls and finish_reason == "tool_calls":
            finish_reason = "stop"

    blocks: list[dict[str, Any]] = []
    if output.reasoning:
        blocks.append(
            services.protocols.thinking_signature_codec.attach_signature_to_block(
                {"type": "thinking", "thinking": sanitize_utf8_text_strict("".join(output.reasoning))},
                model_id=services.config.model_id,
                block_index=len(blocks),
            )
        )
    if output.content:
        blocks.extend(
            services.protocols.anthropic_doc_bridge.parse_assistant_citations(
                sanitize_utf8_text_strict("".join(output.content)), turn.documents
            )
        )
    if tool_calls and turn.prompt.tools:
        tool_calls, _ = services.policy.tool_call_healer.validate_and_heal_batch(tool_calls, turn.prompt.tools)
    blocks.extend(tool_use_block(tc) for tc in tool_calls)

    usage = await _attribute_anthropic_usage(
        services,
        turn,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        output_tokens=completion_tokens,
    )
    return message_body(
        message_id=admission.message_id,
        model=services.config.model_id,
        blocks=blocks,
        finish_reason=finish_reason,
        matched_stop=terminal.get("stop_sequence"),
        usage=usage,
    )
