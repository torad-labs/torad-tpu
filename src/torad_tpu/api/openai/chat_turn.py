# cython: annotation_typing=False
"""OpenAI chat requests up to the first token: validation, prompt, quota and admission."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass
from functools import partial
from typing import Any

from fastapi.responses import JSONResponse, Response

from torad_tpu.api.admission import (
    _available_inference_capacity,
    _extract_request_deadline,
    _make_deadline_gate,
    _prefill_budget_error,
    _sampling_submission_args,
    _wait_chat_admission,
)
from torad_tpu.api.generation import GenerationCall
from torad_tpu.api.media import _expand_multimodal_messages
from torad_tpu.api.messages import UnsupportedModalityError
from torad_tpu.api.middleware.http import _invalid_request
from torad_tpu.api.prompts import (
    _active_vision_encoder,
    _estimate_prompt,
    _prepend_instruction,
    _render_and_encode_guarded,
)
from torad_tpu.api.response_format import (
    NormalizedResponseFormatPlanV3,
    ResponseFormatValidationError,
)
from torad_tpu.api.services import ApiServices
from torad_tpu.api.streaming.turns import PromptTurn
from torad_tpu.api.tool_choice import (
    NormalizedToolChoicePlanV3,
    ToolChoiceConstraintError,
)
from torad_tpu.config.context import CompactionBudgetExceeded
from torad_tpu.engine.speculation.branches import ForkExecutionPlanV3
from torad_tpu.scheduler.interface import OutputQueue
from torad_tpu.scheduler.policy.entropy import parse_request_sampling_params


@dataclass(frozen=True)
class ChatTurn:
    """A validated chat request with its prompt rendered, ready to be admitted."""

    stream: bool
    n_choices: int
    prompt: PromptTurn
    max_tokens: int
    temperature: float
    top_p: float
    stop_strings: tuple[str, ...]
    ignore_eos: bool
    sampling_args: dict[str, Any]
    deadline: Any
    response_format: NormalizedResponseFormatPlanV3 | None
    tool_choice: NormalizedToolChoicePlanV3 | None


@dataclass(frozen=True)
class _ChatOptions:
    reasoning_effort: Any
    max_tokens: int
    logit_bias_plan: Any
    deadline: Any


def _parse_options(services: ApiServices, body: dict[str, Any], headers: Any) -> _ChatOptions:
    thinking = body.get("thinking")
    if thinking is not None and not isinstance(thinking, dict):
        raise ValueError("thinking must be an object")
    output_cfg = body.get("output_config")
    if output_cfg is not None and not isinstance(output_cfg, dict):
        raise ValueError("output_config must be an object")
    reasoning_obj = body.get("reasoning")
    if reasoning_obj is not None and not isinstance(reasoning_obj, dict):
        raise ValueError("reasoning must be an object")
    from torad_tpu.models.inkling2_small.chat import (
        coerce_effort_value,
        extract_current_turn_output_config_effort,
        resolve_thinking_effort_from_obj,
    )

    thinking_eff = resolve_thinking_effort_from_obj(thinking)
    msg_oc_eff = extract_current_turn_output_config_effort(body.get("messages"))
    top_req_eff = coerce_effort_value(body.get("reasoning_effort"))
    top_oc_eff = coerce_effort_value((output_cfg or {}).get("effort"))
    top_reasoning_eff = coerce_effort_value((reasoning_obj or {}).get("effort"))
    reasoning_effort: Any
    if msg_oc_eff is not None:
        reasoning_effort = msg_oc_eff
    elif top_req_eff is not None:
        reasoning_effort = top_req_eff
    elif thinking_eff == "none":
        reasoning_effort = "none"
    elif top_oc_eff is not None:
        reasoning_effort = top_oc_eff
    elif top_reasoning_eff is not None:
        reasoning_effort = top_reasoning_eff
    else:
        reasoning_effort = thinking_eff
    raw_max = (
        body.get("max_completion_tokens")
        if body.get("max_completion_tokens") is not None
        else body.get("max_tokens")
    )
    if isinstance(raw_max, bool):
        raise ValueError("max_tokens must be an integer")
    max_tokens = int(raw_max if raw_max is not None else 4096)
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    logit_bias_plan = (
        services.policy.logit_bias_compiler.compile(body["logit_bias"])
        if body.get("logit_bias") is not None
        else None
    )
    return _ChatOptions(
        reasoning_effort, max_tokens, logit_bias_plan, _extract_request_deadline(services, headers),
    )


def _canonical_messages(
    services: ApiServices,
    raw_messages: Any,
    response_format: NormalizedResponseFormatPlanV3 | None,
    vision_encoder: Any,
) -> list[dict[str, Any]]:
    canonical = services.prompts.message_canonicalizer.canonicalize_openai_messages(
        raw_messages,
        reject_non_text_modalities=False,
        non_text_placeholder="[{kind} omitted: TPU vision encoder not loaded yet]",
        preserve_multimodal_parts=True,
    )
    messages = _expand_multimodal_messages(list(canonical.messages), vision_encoder=vision_encoder)
    verdict = services.policy.tool_loop_breaker.evaluate_messages(messages)
    if verdict.action == "reject_runaway_loop":
        raise ValueError("Repeated tool calls are not making progress.")
    messages = services.policy.tool_loop_breaker.apply_warning_if_needed(messages, verdict)
    if response_format is not None:
        messages = _prepend_instruction(messages, response_format.system_instruction_hint)
    return messages


def _context_exceeded(services: ApiServices, prompt_tokens: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "type": "exceed_context_size_error",
                "code": "context_length_exceeded",
                "n_prompt_tokens": prompt_tokens,
                "n_ctx": services.config.max_context,
                "message": message,
            }
        },
    )


async def prepare_chat_turn(body: dict[str, Any], call: GenerationCall) -> ChatTurn | Response:
    """Validate the request and render its prompt; the first refusal is returned as the response."""
    services = call.services
    stream = bool(body.get("stream", False))
    n_choices = body.get("n", 1)
    if type(n_choices) is not int or not 1 <= n_choices <= 8:
        return _invalid_request("n must be an integer between 1 and 8")
    if stream and n_choices != 1:
        return _invalid_request("n > 1 is not supported for streaming requests")
    try:
        options = _parse_options(services, body, call.headers)
    except (TypeError, ValueError, OverflowError) as exc:
        return _invalid_request(str(exc))

    raw_messages = body.get("messages")
    if raw_messages is None:
        raw_messages = []
    response_format: NormalizedResponseFormatPlanV3 | None = None
    if body.get("response_format") is not None:
        try:
            response_format = services.policy.response_format_coordinator.resolve_openai_chat(
                body.get("response_format")
            )
        except (ResponseFormatValidationError, ValueError) as exc:
            return _invalid_request(str(exc))
    try:
        messages = await asyncio.to_thread(
            _canonical_messages, services, raw_messages, response_format, _active_vision_encoder(services),
        )
    except (UnsupportedModalityError, ValueError) as exc:
        return _invalid_request(str(exc))
    tools = body.get("tools")
    if tools is not None and (not isinstance(tools, list) or any(not isinstance(tool, dict) for tool in tools)):
        return _invalid_request("tools must be a list of objects")
    tool_choice: NormalizedToolChoicePlanV3 | None = None
    if body.get("tool_choice") is not None or body.get("parallel_tool_calls") is not None:
        try:
            tool_choice = services.policy.tool_choice_governor.resolve_openai_chat(
                tools,
                body.get("tool_choice"),
                parallel_tool_calls=(
                    True if body.get("parallel_tool_calls") is None else body["parallel_tool_calls"]
                ),
            )
        except (ToolChoiceConstraintError, ValueError) as exc:
            return _invalid_request(str(exc))
        tools = list(tool_choice.effective_tools) if tool_choice.effective_tools else None
    try:
        sampling = parse_request_sampling_params(
            body,
            default_temperature=services.config.default_temperature,
            default_top_p=services.config.default_top_p,
            vocab_size=max(services.prompts.vocab_size, 201_088),
        )
        sampling_args = _sampling_submission_args(services, sampling, options.logit_bias_plan)
    except ValueError as exc:
        return _invalid_request(str(exc))
    raw_stop = body.get("stop")
    stop_strings = (
        (raw_stop,)
        if isinstance(raw_stop, str)
        else tuple(str(s) for s in raw_stop)
        if isinstance(raw_stop, list)
        else ()
    )

    estimate = await _estimate_prompt(services, messages, tools, call)
    if services.prompts.allow_early_rejection and estimate.guaranteed_over_context:
        max_prompt = max(1, services.config.max_context - 1)
        return _context_exceeded(
            services,
            estimate.strict_lower_bound_tokens,
            f"This model's maximum context length is {services.config.max_context} tokens. "
            f"However, your messages require at least {estimate.strict_lower_bound_tokens} tokens "
            f"(prompt is too long: >= {estimate.strict_lower_bound_tokens} tokens > {max_prompt} maximum).",
        )

    try:
        messages, prompt_tokens, plan, page_hashes = await asyncio.to_thread(
            partial(_render_and_encode_guarded, services), messages, tools, options.reasoning_effort
        )
    except CompactionBudgetExceeded as exc:
        return _context_exceeded(services, exc.prompt_tokens, str(exc))
    if not estimate.is_compaction:
        services.prompts.pretokenization_guard.observe_actual_encoding(estimate, len(prompt_tokens))
    if len(prompt_tokens) >= services.config.max_context:
        max_prompt = max(1, services.config.max_context - 1)
        return _context_exceeded(
            services,
            len(prompt_tokens),
            f"This model's maximum context length is {services.config.max_context} tokens. "
            f"However, your messages resulted in {len(prompt_tokens)} tokens "
            f"(prompt is too long: {len(prompt_tokens)} tokens > {max_prompt} maximum).",
        )

    max_tokens = min(options.max_tokens, services.config.max_context - len(prompt_tokens))
    advisory = services.prompts.compaction_advisor.evaluate(
        messages, prompt_tokens=len(prompt_tokens), reserved_output_tokens=max_tokens,
    )
    call.response_headers.update(services.prompts.compaction_advisor.format_advisory_headers(advisory))
    deadline_error = _prefill_budget_error(services, options.deadline)
    if deadline_error is not None:
        return deadline_error
    return ChatTurn(
        stream=stream,
        n_choices=n_choices,
        prompt=PromptTurn(
            messages=messages,
            tools=tools,
            reasoning_effort=options.reasoning_effort,
            prompt_tokens=prompt_tokens,
            vision_spans=plan.vision_spans,
            input_digest=plan.last_message_digest,
            page_hashes=page_hashes,
        ),
        max_tokens=max_tokens,
        temperature=sampling.temperature,
        top_p=sampling.top_p,
        stop_strings=stop_strings,
        ignore_eos=bool(body.get("ignore_eos", False)),
        sampling_args=sampling_args,
        deadline=options.deadline,
        response_format=response_format,
        tool_choice=tool_choice,
    )


def _deadline_expired(headers: dict[str, str]) -> JSONResponse:
    return JSONResponse(
        status_code=504,
        headers=headers,
        content={
            "error": {
                "type": "timeout_error",
                "code": "deadline_already_expired",
                "message": "Request deadline expired while waiting for admission.",
            }
        },
    )


class ChatSubmitter:
    """Submit each physical branch of a chat request to the scheduler."""

    def __init__(
        self,
        call: GenerationCall,
        turn: ChatTurn,
        loop: asyncio.AbstractEventLoop,
        fork_plan: ForkExecutionPlanV3 | None,
        first_deadline_args: dict[str, Any],
    ) -> None:
        self._call = call
        self._turn = turn
        self._loop = loop
        self._first_deadline_args = first_deadline_args
        self.fork_plan = fork_plan
        self.branches = 1 if fork_plan is None else fork_plan.tpu_branches_to_run

    async def submit(self, branch: int) -> tuple[str, OutputQueue] | JSONResponse:
        call, turn = self._call, self._turn
        services = call.services
        try:
            await _wait_chat_admission(
                services, self._loop, call.tenant_id, call.qos_tier, len(turn.prompt.prompt_tokens),
                deadline=turn.deadline,
            )
            deadline_args = (
                self._first_deadline_args
                if branch == 0
                else _make_deadline_gate(services, turn.deadline, self._loop)[0]
            )
            options = {**turn.sampling_args, **deadline_args}
            if self.fork_plan is not None and services.policy.supports_request_seed:
                options["seed"] = self.fork_plan.branch_seeds[branch]
            if turn.ignore_eos and (
                "ignore_eos" in services.policy.submit_keywords or services.policy.submit_accepts_kwargs
            ):
                options["ignore_eos"] = True
            return call.submit(
                turn.prompt.prompt_tokens,
                vision_spans=turn.prompt.vision_spans,
                precomputed_page_hashes=turn.prompt.page_hashes,
                max_tokens=turn.max_tokens,
                temperature=turn.temperature,
                top_p=turn.top_p,
                stop_strings=turn.stop_strings,
                loop=self._loop,
                **options,
            )
        except BufferError:
            return JSONResponse(status_code=503, content={"error": {"message": "Admission queue is full."}})
        except TimeoutError:
            call.record_error("deadline_exceeded")
            return _deadline_expired(dict(call.response_headers))


@dataclass(frozen=True)
class ChatAdmission:
    """An admitted request: quota reserved, execution begun, first branch submitted."""

    submitter: ChatSubmitter
    request_id: str
    first_queue: OutputQueue
    created: int
    deadline_future: asyncio.Future[str | None] | None
    loop: asyncio.AbstractEventLoop
    session_key: str | None

    def record_turn_completion(
        self, call: GenerationCall, tool_calls: list[dict[str, Any]], finish_reason: str,
    ) -> None:
        if self.session_key is not None:
            call.services.telemetry.think_time_predictor.record_turn_completed(
                self.session_key,
                tenant_id=call.tenant_id,
                finish_reason=finish_reason,
                assistant_tool_names=[(c.get("function") or {}).get("name", "") for c in tool_calls],
            )


async def admit_chat_turn(call: GenerationCall, turn: ChatTurn) -> ChatAdmission | Response:
    """Plan forks, reserve quota and submit the first branch."""
    services = call.services
    prompt_len = len(turn.prompt.prompt_tokens)
    fork_plan: ForkExecutionPlanV3 | None = None
    if turn.n_choices > 1:
        free_slots, free_kv_pages, _ = _available_inference_capacity(services)
        try:
            fork_plan = services.policy.fork_coordinator.plan_fork(
                uuid.uuid4().hex,
                prompt_len,
                n=turn.n_choices,
                temperature=turn.temperature,
                free_slots=max(1, free_slots),
                free_kv_pages=free_kv_pages,
                max_completion_tokens=turn.max_tokens,
                base_seed=call.request_seed or 0,
            )
        except BufferError as exc:
            return JSONResponse(status_code=503, content={"error": {"message": str(exc)}})
    branches = 1 if fork_plan is None else fork_plan.tpu_branches_to_run

    limited = call.reserve(prompt_len, turn.max_tokens * branches)
    if limited is not None:
        return limited

    loop = asyncio.get_running_loop()
    session_id = call.headers.get("x-torad-session-id") if call.headers is not None else None
    session_key = json.dumps((call.tenant_id, session_id)) if session_id else None
    if session_key is not None:
        services.telemetry.think_time_predictor.record_next_turn_arrived(session_key)

    call.begin_execution()
    first_deadline_args, deadline_future = _make_deadline_gate(
        services, turn.deadline, loop, wait_on_stream=turn.stream
    )
    submitter = ChatSubmitter(call, turn, loop, fork_plan, first_deadline_args)
    submitted = await submitter.submit(0)
    if isinstance(submitted, Response):
        return submitted
    request_id, first_queue = submitted
    await turn.prompt.observe_autopin(services)
    return ChatAdmission(
        submitter=submitter,
        request_id=request_id,
        first_queue=first_queue,
        created=int(time.time()),
        deadline_future=deadline_future,
        loop=loop,
        session_key=session_key,
    )
