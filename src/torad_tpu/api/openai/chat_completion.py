# cython: annotation_typing=False
"""Deliver an admitted OpenAI chat request as an SSE stream or as one response body."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Iterator
from typing import Any

from fastapi.responses import JSONResponse, Response
from starlette.requests import ClientDisconnect

from torad_tpu.api.admission import _scheduler_is_alive
from torad_tpu.api.generation import GenerationCall, GenerationResult
from torad_tpu.api.middleware.http import _exception_is_overloaded
from torad_tpu.api.openai.chat_turn import ChatAdmission, ChatTurn
from torad_tpu.api.openai.chat_wire import (
    SSE_DONE,
    SSE_SCHEDULER_STOPPED,
    ChatChunkEncoder,
    completion_body,
)
from torad_tpu.api.prompts import _strip_internal_tool_keys
from torad_tpu.api.streaming.coalescing import AdaptiveSSEStreamBufferV3
from torad_tpu.api.streaming.response import (
    _GenerationStream,
    _finalize_stream_tool_calls,
)
from torad_tpu.api.streaming.turns import (
    SSE_KEEPALIVE,
    OutputPoller,
    TurnOutput,
    clamp_cached_tokens,
    drain_output,
    finish_call,
    record_stream_failure,
)
from torad_tpu.api.streaming.utf8 import sanitize_utf8_text_strict
from torad_tpu.engine.speculation.branches import CandidateBranchOutcome


class _ChatStream:
    """One streaming chat response: coalesced deltas, tool-call deltas, then usage and `[DONE]`."""

    def __init__(self, call: GenerationCall, turn: ChatTurn, admission: ChatAdmission) -> None:
        self._call = call
        self._turn = turn
        self._admission = admission
        self._services = call.services
        self._loop = admission.loop
        self._encoder = ChatChunkEncoder(admission.request_id, admission.created, self._services.config.model_id)
        self._poller = OutputPoller(self._services, admission.first_queue, admission.loop)
        self._buffer: AdaptiveSSEStreamBufferV3 = call.open_sse_coalescer()
        self._output = TurnOutput()
        self._flush_deadline: float | None = None

    def _flush(self, reason: str | None = None) -> bytes | None:
        frame = self._buffer.flush_immediate() if reason is None else self._buffer.flush_immediate(reason)
        return None if frame is None else self._encoder.flush(frame)

    async def events(self) -> AsyncGenerator[bytes, None]:
        call, services = self._call, self._services
        try:
            yield self._encoder.role()
            while True:
                wait_s = services.config.sse_heartbeat_s
                if self._flush_deadline is not None:
                    wait_s = min(wait_s, max(0.0, self._flush_deadline - self._loop.time()))
                if not await self._poller.wait(wait_s):
                    if self._flush_deadline is not None:
                        self._flush_deadline = None
                        timed = self._flush("timer")
                        if timed is not None:
                            yield timed
                        continue
                    if not _scheduler_is_alive(services):
                        call.record_error("scheduler_stopped")
                        yield SSE_SCHEDULER_STOPPED
                        return
                    yield SSE_KEEPALIVE
                    continue
                item = self._poller.take()
                if item is None or "error" in item:
                    pending = self._flush("error")
                    if pending is not None:
                        yield pending
                    failure = record_stream_failure(call, item)
                    yield self._encoder.error(
                        failure.message, "overloaded_error" if failure.overloaded else "api_error"
                    )
                    return
                if item.get("done"):
                    pending = self._flush()
                    if pending is not None:
                        yield pending
                    last, completed = await self._finish(item)
                    yield last
                    if not completed:
                        return
                    break
                for frame in self._deliver(item):
                    yield frame
            yield SSE_DONE
        except ClientDisconnect:
            raise
        except Exception as exc:
            pending = self._flush("error")
            if pending is not None:
                yield pending
            call.record_error("scheduler_error")
            yield self._encoder.error(
                str(exc) or type(exc).__name__, "overloaded_error" if _exception_is_overloaded(exc) else "api_error"
            )
        finally:
            self._poller.close()

    def _deliver(self, item: dict[str, Any]) -> Iterator[bytes]:
        """Frames for one scheduler item; text and reasoning wait in the coalescer, tool calls do not."""
        self._call.on_chunk()
        output = self._output
        if item.get("tool_calls"):
            output.tool_calls.extend(item["tool_calls"])
        reasoning = item.get("reasoning") or ""
        content = item.get("content") or ""
        if reasoning:
            output.reasoning.append(reasoning)
        if content:
            output.content.append(content)
        frame = self._buffer.push_delta(text=content, reasoning=reasoning)
        if frame is not None:
            yield self._encoder.flush(frame)
            self._flush_deadline = None
        # A channel switch flushes the old frame but retains this delta.
        if (
            self._flush_deadline is None and (reasoning or content)
            and (frame is None or frame.flush_reason == "channel_switch")
        ):
            window_ms = self._services.policy.sse_coalescer_policy.current_window_ms()
            self._flush_deadline = self._loop.time() + window_ms / 1000.0
        tool_deltas = item.get("tool_call_deltas") if "tool_call_deltas" in item else item.get("tool_calls")
        if tool_deltas:
            pending = self._flush()
            self._flush_deadline = None
            if pending is not None:
                yield pending
            yield self._encoder.tool_calls(tool_deltas)

    async def _finish(self, terminal: dict[str, Any]) -> tuple[bytes, bool]:
        """Account for the finished turn; return the last frame and whether the turn completed."""
        call, turn, output = self._call, self._turn, self._output
        finish_reason = terminal["finish_reason"]
        output.tool_calls, invalid = _finalize_stream_tool_calls(
            output.tool_calls, turn.prompt.tools, finish_reason, self._services.policy.tool_call_healer
        )
        if invalid:
            call.record_error("tool_call_invalid", item=terminal)
            return self._encoder.invalid_tool_call(), False
        self._admission.record_turn_completion(call, output.tool_calls, finish_reason)
        await turn.prompt.record_completion(self._services, output, finish_reason, terminal)
        finish_call(call, terminal)
        return self._encoder.final(terminal), True


def stream_chat(call: GenerationCall, turn: ChatTurn, admission: ChatAdmission) -> Response:
    return _GenerationStream(_ChatStream(call, turn, admission).events(), call)


def _merged_accounting(
    accounts: list[dict[str, Any]], prompt_tokens: int, cached_tokens: int
) -> dict[str, Any] | None:
    """One accounting record for every physical branch of the request."""
    if len(accounts) <= 1:
        return accounts[0] if accounts else None
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "device_prefilled_tokens": sum(int(a.get("device_prefilled_tokens", 0)) for a in accounts),
        "decoded_tokens": sum(int(a.get("decoded_tokens", 0)) for a in accounts),
        "queued_ms": round(sum(float(a.get("queued_ms", 0.0)) for a in accounts), 3),
        "prefilling_ms": round(sum(float(a.get("prefilling_ms", 0.0)) for a in accounts), 3),
        "decoding_ms": round(sum(float(a.get("decoding_ms", 0.0)) for a in accounts), 3),
        "paused_ms": round(sum(float(a.get("paused_ms", 0.0)) for a in accounts), 3),
        "parked_ms": round(sum(float(a.get("parked_ms", 0.0)) for a in accounts), 3),
        "resumed": any(bool(a.get("resumed", False)) for a in accounts),
        "adaptive_verify": any(bool(a.get("adaptive_verify", False)) for a in accounts),
        "padded_batch_size": max(int(a.get("padded_batch_size", 0)) for a in accounts),
    }


class _ChatCompletion:
    """The choices, usage and accounting that the branches of one request add up to."""

    def __init__(self, call: GenerationCall, turn: ChatTurn, admission: ChatAdmission) -> None:
        self._call = call
        self._turn = turn
        self._admission = admission
        self._prompt_tokens = len(turn.prompt.prompt_tokens)
        self._cached_tokens = 0
        self._first_finish = "stop"
        self._accounts: list[dict[str, Any]] = []
        self._choices: list[dict[str, Any]] = []
        self._outcomes: list[CandidateBranchOutcome] = []

    async def add_branch(self, branch: int, output: TurnOutput, done: dict[str, Any]) -> None:
        call, turn, admission = self._call, self._turn, self._admission
        services = call.services
        finish_reason = done["finish_reason"]
        branch_tokens = int(done["completion_tokens"])
        self._accounts.append(call.record_branch(done))
        if branch == 0:
            self._first_finish = finish_reason
            self._prompt_tokens = done["prompt_tokens"]
            self._cached_tokens = clamp_cached_tokens(self._prompt_tokens, done.get("cached_tokens"))
            await turn.prompt.record_completion(services, output, finish_reason, done)
        content = sanitize_utf8_text_strict("".join(output.content))
        reasoning = sanitize_utf8_text_strict("".join(output.reasoning))
        tool_calls = output.tool_calls
        if turn.tool_choice is not None:
            post = services.policy.tool_choice_governor.postprocess_assistant_output(
                turn.tool_choice, text=content, tool_calls=tool_calls, strict=False,
            )
            content, tool_calls = post.text, list(post.tool_calls)
            if not tool_calls and finish_reason == "tool_calls":
                finish_reason = "stop"
        if turn.response_format is not None and turn.response_format.mode != "text":
            validated = services.policy.response_format_coordinator.validate_and_extract_output(
                turn.response_format, content
            )
            if validated.stripped_markdown_fence and validated.clean_json_text is not None:
                content = validated.clean_json_text
        if tool_calls and turn.prompt.tools:
            tool_calls, _ = services.policy.tool_call_healer.validate_and_heal_batch(tool_calls, turn.prompt.tools)
        if branch == 0:
            admission.record_turn_completion(call, tool_calls, finish_reason)
        if admission.submitter.fork_plan is not None:
            self._outcomes.append(
                CandidateBranchOutcome(
                    branch,
                    content,
                    reasoning,
                    tuple(_strip_internal_tool_keys(tc) for tc in tool_calls),
                    finish_reason,
                    branch_tokens,
                )
            )
            return
        message: dict[str, Any] = {"role": "assistant", "content": content or (None if tool_calls else "")}
        if reasoning:
            message["reasoning_content"] = reasoning
        if tool_calls:
            message["tool_calls"] = [_strip_internal_tool_keys(tc) for tc in tool_calls]
        self._choices.append({"index": 0, "message": message, "finish_reason": finish_reason})

    def finish(self) -> dict[str, Any]:
        call, admission = self._call, self._admission
        fork_plan = admission.submitter.fork_plan
        choices, completion_tokens = self._choices, call.output_tokens
        if fork_plan is not None:
            choices, completion_tokens = call.services.policy.fork_coordinator.expand_and_format_openai_choices(
                fork_plan, self._outcomes
            )
        accounting = _merged_accounting(self._accounts, self._prompt_tokens, self._cached_tokens)
        call.finish(
            prompt_tokens=self._prompt_tokens,
            cached_tokens=self._cached_tokens,
            completion_tokens=completion_tokens,
            finish_reason=self._first_finish,
            accounting=accounting,
        )
        return completion_body(
            request_id=admission.request_id,
            created=admission.created,
            model=call.services.config.model_id,
            choices=choices,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=self._cached_tokens,
            accounting=accounting,
        )


async def complete_chat(call: GenerationCall, turn: ChatTurn, admission: ChatAdmission) -> GenerationResult:
    completion = _ChatCompletion(call, turn, admission)
    out_q = admission.first_queue
    for branch in range(admission.submitter.branches):
        if branch > 0:
            submitted = await admission.submitter.submit(branch)
            if isinstance(submitted, Response):
                return submitted
            _, out_q = submitted
        drained = await drain_output(call, out_q, admission.loop)
        if isinstance(drained, Response):
            return drained
        if drained.terminal is None:
            incomplete = call.incomplete_response()
            if incomplete is not None:
                return incomplete
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "server_error", "message": "Generation ended without a terminal result."}},
            )
        await completion.add_branch(branch, drained.output, drained.terminal)
    return completion.finish()
