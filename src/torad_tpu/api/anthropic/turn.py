# cython: annotation_typing=False
"""Anthropic messages requests up to the first token: validation, prompt, quota and admission."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
import re
from typing import Any

from fastapi.responses import Response

from torad_tpu.api.admission import (
    _extract_request_deadline,
    _make_deadline_gate,
    _prefill_budget_error,
    _sampling_submission_args,
)
from torad_tpu.api.generation import GenerationCall
from torad_tpu.api.media import _anthropic_to_openai_messages
from torad_tpu.api.middleware.http import _invalid_request
from torad_tpu.api.prompts import (
    _active_vision_encoder,
    _estimate_prompt,
    _prepend_instruction,
    _render_and_encode_guarded,
)
from torad_tpu.api.services import ApiServices
from torad_tpu.api.streaming.turns import PromptTurn
from torad_tpu.api.tool_choice import (
    NormalizedToolChoicePlanV3,
    ToolChoiceConstraintError,
)
from torad_tpu.config.context import CompactionBudgetExceeded
from torad_tpu.scheduler.interface import OutputQueue
from torad_tpu.scheduler.policy.entropy import parse_request_sampling_params


_BILLING_HEADER_PREFIX_RE = re.compile(
    r"\Ax-anthropic-billing-header:\s*cc_version=[^\r\n]*(?:\r?\n)*"
)


def _strip_volatile_billing_header(system: Any) -> Any:
    """Strip per-request Claude Code billing headers from the start of `system`.

    Native Claude Code prepends a changing `x-anthropic-billing-header: cc_version=...; cch=<hash>;`
    tag before the system prompt. Because Inkling renders `system` blocks directly into tokens,
    keeping that volatile transport tag invalidates page 0 of the prefix cache on every turn.
    """
    if isinstance(system, str):
        cleaned = _BILLING_HEADER_PREFIX_RE.sub("", system)
        return cleaned if cleaned != system else system
    if isinstance(system, list):
        changed = False
        idx = 0
        out: list[Any] = []
        while idx < len(system):
            blk = system[idx]
            if (
                isinstance(blk, dict)
                and blk.get("type") == "text"
                and isinstance(blk.get("text"), str)
            ):
                text = blk["text"]
                cleaned = _BILLING_HEADER_PREFIX_RE.sub("", text)
                if cleaned != text:
                    changed = True
                    idx += 1
                    if cleaned.strip():
                        out.append({**blk, "text": cleaned})
                        break
                    continue
            break
        if not changed:
            return system
        out.extend(system[idx:])
        return out
    return system


def _preprocess_anthropic_body(
    services: ApiServices, body: dict[str, Any], *, include_pdf_images: bool = True
) -> tuple[dict[str, Any], Any, str | None]:
    messages = body.get("messages")
    if not isinstance(messages, list) or any(not isinstance(msg, dict) for msg in messages):
        raise ValueError("messages must be a list of objects")
    thinking = body.get("thinking")
    if thinking is not None and not isinstance(thinking, dict):
        raise ValueError("thinking must be an object")
    raw_tools = body.get("tools")
    if raw_tools is not None and (not isinstance(raw_tools, list) or any(not isinstance(t, dict) for t in raw_tools)):
        raise ValueError("tools must be a list of objects")
    rewritten, documents, hint = services.protocols.anthropic_doc_bridge.preprocess_messages(
        messages, include_pdf_images=include_pdf_images
    )
    out = {**body, "messages": rewritten}
    raw_system = body.get("system")
    cleaned_system = _strip_volatile_billing_header(raw_system)
    if cleaned_system is not raw_system:
        out["system"] = cleaned_system
    return out, documents, hint


@dataclass(frozen=True)
class AnthropicTurn:
    """A validated messages request with its prompt rendered, ready to be admitted."""

    stream: bool
    prompt: PromptTurn
    raw_tools: Any
    documents: Any
    breakpoints: Any
    vision_encoder: Any
    max_tokens: int
    temperature: float
    top_p: float
    stop_strings: tuple[str, ...]
    sampling_args: dict[str, Any]
    deadline: Any
    tool_choice: NormalizedToolChoicePlanV3 | None


@dataclass(frozen=True)
class _Preprocessed:
    deadline: Any
    body: dict[str, Any]
    documents: Any
    citation_hint: str | None
    breakpoints: Any
    messages: list[dict[str, Any]]
    tools: Any
    reasoning_effort: Any
    max_tokens: int
    sampling: Any
    sampling_args: dict[str, Any]
    stop_strings: tuple[str, ...]


_LOOP_NUDGE = {
    "role": "system",
    "content": (
        "STOP REPEATING THE SAME TOOL CALL. Your last tool calls repeated without progress. "
        "If waiting on a background task or monitor, end your turn immediately with zero tool calls; "
        "otherwise take a different action or report the blocker."
    ),
}


def _preprocess(
    services: ApiServices, body: dict[str, Any], headers: Any, vision_encoder: Any
) -> _Preprocessed:
    deadline = _extract_request_deadline(services, headers)
    body, documents, hint = _preprocess_anthropic_body(
        services, body, include_pdf_images=(vision_encoder is not None)
    )
    breakpoints = services.protocols.anthropic_cache_planner.extract_breakpoints(body)
    messages, tools, reasoning_effort = _anthropic_to_openai_messages(body, vision_encoder=vision_encoder)
    verdict = services.policy.tool_loop_breaker.evaluate_messages(messages)
    if verdict.action == "inject_loop_warning":
        messages = services.policy.tool_loop_breaker.apply_warning_if_needed(messages, verdict)
    elif verdict.action == "reject_runaway_loop" and (not messages or messages[-1] != _LOOP_NUDGE):
        # Nudge once rather than rejecting a live conversation.
        messages = [*messages, dict(_LOOP_NUDGE)]
    raw_max = body.get("max_tokens")
    if isinstance(raw_max, bool):
        raise ValueError("max_tokens must be an integer")
    max_tokens = int(raw_max if raw_max is not None else 4096)
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    sampling = parse_request_sampling_params(
        body,
        default_temperature=services.config.default_temperature,
        default_top_p=services.config.default_top_p,
        vocab_size=max(services.prompts.vocab_size, 201_088),
    )
    logit_bias_plan = (
        services.policy.logit_bias_compiler.compile(body["logit_bias"])
        if body.get("logit_bias") is not None
        else None
    )
    sampling_args = _sampling_submission_args(services, sampling, logit_bias_plan)
    raw_stop = body.get("stop_sequences")
    if raw_stop is not None and (not isinstance(raw_stop, list) or any(not isinstance(s, str) for s in raw_stop)):
        raise ValueError("stop_sequences must be a list of strings")
    return _Preprocessed(
        deadline=deadline,
        body=body,
        documents=documents,
        citation_hint=hint,
        breakpoints=breakpoints,
        messages=messages,
        tools=tools,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        sampling=sampling,
        sampling_args=sampling_args,
        stop_strings=tuple(s for s in (raw_stop or ()) if s),
    )


async def prepare_anthropic_turn(body: dict[str, Any], call: GenerationCall) -> AnthropicTurn | Response:
    """Validate the request and render its prompt; the first refusal is returned as the response."""
    services = call.services
    vision_encoder = _active_vision_encoder(services)
    try:
        pre = await asyncio.to_thread(_preprocess, services, body, call.headers, vision_encoder)
    except (ValueError, TypeError, OverflowError) as exc:
        return _invalid_request(str(exc), anthropic=True)

    messages = _prepend_instruction(pre.messages, pre.citation_hint)
    tools = pre.tools
    tool_choice: NormalizedToolChoicePlanV3 | None = None
    if pre.body.get("tool_choice") is not None:
        try:
            tool_choice = services.policy.tool_choice_governor.resolve_anthropic_messages(
                tools, pre.body.get("tool_choice")
            )
        except (ToolChoiceConstraintError, ValueError) as exc:
            return _invalid_request(str(exc), anthropic=True)
        tools = list(tool_choice.effective_tools) if tool_choice.effective_tools else None

    estimate = await _estimate_prompt(services, messages, tools, call)
    if services.prompts.allow_early_rejection and estimate.guaranteed_over_context:
        max_prompt = max(1, services.config.max_context - 1)
        return _invalid_request(
            f"prompt is too long: >= {estimate.strict_lower_bound_tokens} tokens > {max_prompt} maximum",
            anthropic=True,
        )

    try:
        messages, prompt_tokens, plan, page_hashes = await asyncio.to_thread(
            partial(_render_and_encode_guarded, services), messages, tools, pre.reasoning_effort
        )
    except CompactionBudgetExceeded as exc:
        return _invalid_request(str(exc), anthropic=True)
    if not estimate.is_compaction:
        services.prompts.pretokenization_guard.observe_actual_encoding(estimate, len(prompt_tokens))
    # This is the final rendered input, not a wire estimate or a cache-miss count.
    # Apply the deployment floor on every Messages call, before quota or TPU submission.
    minimum = services.config.min_message_input_tokens
    if len(prompt_tokens) < minimum:
        services.counters.rejected_short_messages += 1
        return _invalid_request(
            f"prompt is too short: {len(prompt_tokens)} tokens < {minimum} minimum", anthropic=True,
        )
    if len(prompt_tokens) >= services.config.max_context:
        max_prompt = max(1, services.config.max_context - 1)
        return _invalid_request(
            f"prompt is too long: {len(prompt_tokens)} tokens > {max_prompt} maximum",
            anthropic=True,
        )

    max_tokens = min(pre.max_tokens, services.config.max_context - len(prompt_tokens))
    deadline_error = _prefill_budget_error(services, pre.deadline, anthropic=True)
    if deadline_error is not None:
        return deadline_error
    advisory = services.prompts.compaction_advisor.evaluate(
        messages,
        prompt_tokens=len(prompt_tokens),
        reserved_output_tokens=max_tokens,
        require_user_boundary=True,
    )
    call.response_headers.update(services.prompts.compaction_advisor.format_advisory_headers(advisory))
    return AnthropicTurn(
        stream=bool(pre.body.get("stream", False)),
        prompt=PromptTurn(
            messages=messages,
            tools=tools,
            reasoning_effort=pre.reasoning_effort,
            prompt_tokens=prompt_tokens,
            vision_spans=plan.vision_spans,
            input_digest=plan.last_message_digest,
            page_hashes=page_hashes,
        ),
        raw_tools=pre.tools,
        documents=pre.documents,
        breakpoints=pre.breakpoints,
        vision_encoder=vision_encoder,
        max_tokens=max_tokens,
        temperature=pre.sampling.temperature,
        top_p=pre.sampling.top_p,
        stop_strings=pre.stop_strings,
        sampling_args=pre.sampling_args,
        deadline=pre.deadline,
        tool_choice=tool_choice,
    )


@dataclass(frozen=True)
class AnthropicAdmission:
    """An admitted request: quota reserved, execution begun, scheduler submission made."""

    request_id: str
    message_id: str
    queue: OutputQueue
    loop: asyncio.AbstractEventLoop
    deadline_future: asyncio.Future[str | None] | None


async def admit_anthropic_turn(call: GenerationCall, turn: AnthropicTurn) -> AnthropicAdmission | Response:
    """Reserve quota and submit to the scheduler."""
    services = call.services
    loop = asyncio.get_running_loop()
    limited = call.reserve(len(turn.prompt.prompt_tokens), turn.max_tokens, anthropic=True)
    if limited is not None:
        return limited
    deadline_args, deadline_future = _make_deadline_gate(services, turn.deadline, loop, wait_on_stream=turn.stream)
    request_id, queue = call.submit(
        turn.prompt.prompt_tokens,
        max_tokens=turn.max_tokens,
        temperature=turn.temperature,
        top_p=turn.top_p,
        stop_strings=turn.stop_strings,
        loop=loop,
        vision_spans=turn.prompt.vision_spans,
        precomputed_page_hashes=turn.prompt.page_hashes,
        **turn.sampling_args,
        **deadline_args,
    )
    # Isolated measurement attributes all prefill to client messages, not background pinning.
    if not services.config.min_message_input_tokens:
        await turn.prompt.observe_autopin(services)
    return AnthropicAdmission(
        request_id=request_id,
        message_id=f"msg_{request_id}",
        queue=queue,
        loop=loop,
        deadline_future=deadline_future,
    )
