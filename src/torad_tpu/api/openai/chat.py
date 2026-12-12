# cython: annotation_typing=False
"""OpenAI chat completions and shared offline chat execution."""

from __future__ import annotations

import asyncio
from functools import partial
import json
import time
from typing import Any, AsyncIterator, Optional, Tuple
import uuid
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect
from torad_tpu.scheduler.policy.entropy import parse_request_sampling_params
from torad_tpu.config.context import CompactionBudgetExceeded
from torad_tpu.engine.speculation.branches import CandidateBranchOutcome
from torad_tpu.api.messages import UnsupportedModalityError
from torad_tpu.api.response_format import ResponseFormatValidationError
from torad_tpu.api.tool_choice import ToolChoiceConstraintError
from torad_tpu.api.streaming.utf8 import sanitize_utf8_text_strict
from torad_tpu.api.media import _expand_multimodal_messages
from torad_tpu.api.middleware.http import _exception_is_overloaded, _invalid_request, _is_overloaded_error
from torad_tpu.api.streaming.response import _GenerationStream, _finalize_stream_tool_calls
from torad_tpu.api.services import ApiServices
from torad_tpu.api.prompts import (
    _active_vision_encoder,
    _estimate_prompt,
    _maybe_observe_autopin,
    _maybe_record_turn_tokens,
    _prepend_instruction,
    _render_and_encode_guarded,
    _strip_internal_tool_keys,
)
from torad_tpu.api.admission import (
    _available_inference_capacity,
    _await_stream_admission,
    _extract_request_deadline,
    _make_deadline_gate,
    _prefill_budget_error,
    _sampling_submission_args,
    _scheduler_error_response,
    _scheduler_is_alive,
    _wait_chat_admission,
)
from torad_tpu.api.generation import _GenerationCall, handle_generation


def _build_llama_compat_timings(
    *,
    prompt_total: int,
    cached_tokens: int,
    completion_tokens: int,
    accounting: Optional[dict[str, Any]],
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


async def _generate_chat(body: dict[str, Any], call: _GenerationCall) -> Any:
    services = call.services
    stream = bool(body.get("stream", False))
    n_choices = body.get("n", 1)
    if type(n_choices) is not int or not 1 <= n_choices <= 8:
        return _invalid_request("n must be an integer between 1 and 8")
    if stream and n_choices != 1:
        return _invalid_request("n > 1 is not supported for streaming requests")
    try:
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
        if msg_oc_eff is not None:
            reasoning_effort: Any = msg_oc_eff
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
        base_seed = body.get("seed", 0)
        if base_seed is None:
            base_seed = 0
        if n_choices > 1 and type(base_seed) is not int:
            raise ValueError("seed must be an integer")
        logit_bias_plan = (
            services.policy.logit_bias_compiler.compile(body["logit_bias"])
            if body.get("logit_bias") is not None
            else None
        )
        deadline = _extract_request_deadline(services, call.headers)
    except (TypeError, ValueError, OverflowError) as exc:
        return _invalid_request(str(exc))

    raw_messages_c = body.get("messages")
    if raw_messages_c is None:
        raw_messages_c = []
    rf_plan_c = None
    if body.get("response_format") is not None:
        try:
            rf_plan_c = services.policy.response_format_coordinator.resolve_openai_chat(body.get("response_format"))
        except (ResponseFormatValidationError, ValueError) as exc:
            return _invalid_request(str(exc))
    venc_c = _active_vision_encoder(services)

    def _prep_chat_messages() -> list[dict[str, Any]]:
        canon_c = services.prompts.message_canonicalizer.canonicalize_openai_messages(
            raw_messages_c,
            reject_non_text_modalities=False,
            non_text_placeholder="[{kind} omitted: TPU vision encoder not loaded yet]",
            preserve_multimodal_parts=True,
        )
        msgs_norm = _expand_multimodal_messages(list(canon_c.messages), vision_encoder=venc_c)
        verdict = services.policy.tool_loop_breaker.evaluate_messages(msgs_norm)
        if verdict.action == "reject_runaway_loop":
            raise ValueError("Repeated tool calls are not making progress.")
        msgs_norm = services.policy.tool_loop_breaker.apply_warning_if_needed(msgs_norm, verdict)
        if rf_plan_c is not None:
            msgs_norm = _prepend_instruction(msgs_norm, rf_plan_c.system_instruction_hint)
        return msgs_norm

    try:
        messages = await asyncio.to_thread(_prep_chat_messages)
    except (UnsupportedModalityError, ValueError) as exc:
        return _invalid_request(str(exc))
    tools = body.get("tools")
    if tools is not None and (not isinstance(tools, list) or any(not isinstance(tool, dict) for tool in tools)):
        return _invalid_request("tools must be a list of objects")
    tc_plan_c = None
    if body.get("tool_choice") is not None or body.get("parallel_tool_calls") is not None:
        try:
            tc_plan_c = services.policy.tool_choice_governor.resolve_openai_chat(
                tools,
                body.get("tool_choice"),
                parallel_tool_calls=(
                    True if body.get("parallel_tool_calls") is None else body.get("parallel_tool_calls")
                ),
            )
        except (ToolChoiceConstraintError, ValueError) as exc:
            return _invalid_request(str(exc))
        tools = list(tc_plan_c.effective_tools) if tc_plan_c.effective_tools else None
    try:
        parsed_sampling = parse_request_sampling_params(
            body,
            default_temperature=services.config.default_temperature,
            default_top_p=services.config.default_top_p,
            vocab_size=max(services.prompts.vocab_size, 201_088),
        )
        sampling_args = _sampling_submission_args(services, parsed_sampling, logit_bias_plan)
    except ValueError as exc:
        return _invalid_request(str(exc))
    temperature = parsed_sampling.temperature
    top_p = parsed_sampling.top_p
    raw_stop = body.get("stop")
    stop_strings = (
        (raw_stop,)
        if isinstance(raw_stop, str)
        else tuple(str(s) for s in raw_stop)
        if isinstance(raw_stop, list)
        else ()
    )
    ignore_eos = bool(body.get("ignore_eos", False))

    pre_est = await _estimate_prompt(services, messages, tools, call)
    if services.prompts.allow_early_rejection and pre_est.guaranteed_over_context:
        max_prompt = max(1, services.config.max_context - 1)
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "type": "exceed_context_size_error",
                    "code": "context_length_exceeded",
                    "n_prompt_tokens": pre_est.strict_lower_bound_tokens,
                    "n_ctx": services.config.max_context,
                    "message": (
                        f"This model's maximum context length is {services.config.max_context} tokens. "
                        f"However, your messages require at least {pre_est.strict_lower_bound_tokens} tokens "
                        f"(prompt is too long: >= {pre_est.strict_lower_bound_tokens} tokens > {max_prompt} maximum)."
                    ),
                }
            },
        )

    try:
        messages, prompt_tokens, prompt_plan_c, page_hashes_c = await asyncio.to_thread(
            partial(_render_and_encode_guarded, services), messages, tools, reasoning_effort
        )
    except CompactionBudgetExceeded as exc:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "type": "exceed_context_size_error",
                    "code": "context_length_exceeded",
                    "n_prompt_tokens": exc.prompt_tokens,
                    "n_ctx": services.config.max_context,
                    "message": str(exc),
                }
            },
        )
    vision_spans_c = prompt_plan_c.vision_spans
    input_digest_c = prompt_plan_c.last_message_digest
    if not pre_est.is_compaction:
        services.prompts.pretokenization_guard.observe_actual_encoding(pre_est, len(prompt_tokens))
    if len(prompt_tokens) >= services.config.max_context:
        max_prompt = max(1, services.config.max_context - 1)
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "type": "exceed_context_size_error",
                    "code": "context_length_exceeded",
                    "n_prompt_tokens": len(prompt_tokens),
                    "n_ctx": services.config.max_context,
                    "message": (
                        f"This model's maximum context length is {services.config.max_context} tokens. "
                        f"However, your messages resulted in {len(prompt_tokens)} tokens "
                        f"(prompt is too long: {len(prompt_tokens)} tokens > {max_prompt} maximum)."
                    ),
                }
            },
        )

    max_tokens = min(max_tokens, services.config.max_context - len(prompt_tokens))
    advisory = services.prompts.compaction_advisor.evaluate(
        messages, prompt_tokens=len(prompt_tokens), reserved_output_tokens=max_tokens,
    )
    call.response_headers.update(services.prompts.compaction_advisor.format_advisory_headers(advisory))
    deadline_error = _prefill_budget_error(services, deadline)
    if deadline_error is not None:
        return deadline_error

    fork_plan = None
    branches = 1
    if n_choices > 1:
        free_slots, free_kv_pages, _ = _available_inference_capacity(services)
        try:
            fork_plan = services.policy.fork_coordinator.plan_fork(
                uuid.uuid4().hex,
                len(prompt_tokens),
                n=n_choices,
                temperature=temperature,
                free_slots=max(1, free_slots),
                free_kv_pages=free_kv_pages,
                max_completion_tokens=max_tokens,
                base_seed=base_seed,
            )
        except BufferError as exc:
            return JSONResponse(status_code=503, content={"error": {"message": str(exc)}})
        branches = fork_plan.tpu_branches_to_run

    limited = call.reserve(len(prompt_tokens), max_tokens * branches)
    if limited is not None:
        return limited

    loop = asyncio.get_running_loop()
    sess_id = call.headers.get("x-torad-session-id") if call.headers is not None else None
    session_key = json.dumps((call.tenant_id, sess_id)) if sess_id else None

    def record_turn_completion(calls_done: list[dict[str, Any]], fin_r: str) -> None:
        if session_key is not None:
            services.telemetry.think_time_predictor.record_turn_completed(
                session_key,
                tenant_id=call.tenant_id,
                finish_reason=fin_r,
                assistant_tool_names=[(c.get("function") or {}).get("name", "") for c in calls_done],
            )

    if session_key is not None:
        services.telemetry.think_time_predictor.record_next_turn_arrived(session_key)

    call.begin_execution()

    deadline_args_c, admitted_fut_c = _make_deadline_gate(services, deadline, loop, wait_on_stream=stream)

    async def submit_chat_branch(branch: int) -> Tuple[str, Any]:
        await _wait_chat_admission(services,
            loop, call.tenant_id, call.qos_tier, len(prompt_tokens), deadline=deadline
        )
        opts = {**sampling_args, **(deadline_args_c if branch == 0 else _make_deadline_gate(services, deadline, loop)[0])}
        if fork_plan is not None and ("seed" in services.policy.submit_keywords or services.policy.submit_accepts_kwargs):
            opts["seed"] = fork_plan.branch_seeds[branch]
        if vision_spans_c and ("vision_spans" in services.policy.submit_keywords or services.policy.submit_accepts_kwargs):
            opts["vision_spans"] = vision_spans_c
        if page_hashes_c is not None and ("precomputed_page_hashes" in services.policy.submit_keywords or services.policy.submit_accepts_kwargs):
            opts["precomputed_page_hashes"] = page_hashes_c
        if "background" in services.policy.submit_keywords or services.policy.submit_accepts_kwargs:
            opts["background"] = call.qos_tier == "background"
        if ignore_eos and ("ignore_eos" in services.policy.submit_keywords or services.policy.submit_accepts_kwargs):
            opts["ignore_eos"] = True
        return services.runtime.scheduler.submit(
            prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_strings=stop_strings,
            loop=loop,
            cancelled=call.cancelled,
            tenant_id=call.tenant_id,
            **opts,
        )

    try:
        req_id, out_q = await submit_chat_branch(0)
    except BufferError:
        return JSONResponse(status_code=503, content={"error": {"message": "Admission queue is full."}})
    except TimeoutError:
        call.record_error("deadline_exceeded")
        return JSONResponse(
            status_code=504,
            content={
                "error": {
                    "type": "timeout_error",
                    "code": "deadline_already_expired",
                    "message": "Request deadline expired while waiting for admission.",
                }
            },
            headers=dict(call.response_headers),
        )
    call.bind_request(req_id, len(prompt_tokens))
    await asyncio.to_thread(partial(_maybe_observe_autopin, services), messages, tools, reasoning_effort, prompt_tokens)
    created = int(time.time())

    if stream:
        stream_deadline_err = await _await_stream_admission(services, call, deadline, admitted_fut_c)
        if stream_deadline_err is not None:
            return stream_deadline_err
        sse_buf = call.open_sse_coalescer()

        async def _sse_gen() -> AsyncIterator[bytes]:
            pending_get: Optional[asyncio.Task[Any]] = None
            s_reason: list[str] = []
            s_content: list[str] = []
            s_tcs: list[dict[str, Any]] = []

            def encode_delta(delta: dict[str, Any]) -> bytes:
                chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": services.config.model_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")

            def encode_flush(frame: Any) -> bytes:
                delta: dict[str, Any] = {}
                if frame.reasoning_delta:
                    delta["reasoning_content"] = frame.reasoning_delta
                if frame.text_delta:
                    delta["content"] = frame.text_delta
                return encode_delta(delta)

            flush_deadline: Optional[float] = None
            try:
                first_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": services.config.model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n".encode("utf-8")

                while True:
                    if pending_get is None:
                        pending_get = asyncio.ensure_future(services.stream_item(out_q, loop))
                    wait_s = services.config.sse_heartbeat_s
                    if flush_deadline is not None:
                        wait_s = min(wait_s, max(0.0, flush_deadline - loop.time()))
                    done_set, _ = await asyncio.wait({pending_get}, timeout=wait_s)
                    if not done_set:
                        if flush_deadline is not None:
                            frame = sse_buf.flush_immediate("timer")
                            flush_deadline = None
                            if frame is not None:
                                yield encode_flush(frame)
                            continue
                        if not _scheduler_is_alive(services):
                            call.record_error("scheduler_stopped")
                            yield b'data: {"error":{"message":"Scheduler stopped"}}\n\n'
                            return
                        yield b": keepalive\n\n"
                        continue
                    item = pending_get.result()
                    pending_get = None
                    if item is None or "error" in item:
                        frame = sse_buf.flush_immediate("error")
                        if frame is not None:
                            yield encode_flush(frame)
                        err_code_c = (
                            "generation_incomplete"
                            if item is None
                            else str(item.get("error_code") or "scheduler_error")
                        )
                        call.record_error(err_code_c, item=item)
                        err_msg = "Generation ended without a terminal result." if item is None else item["error"]
                        evt = item if isinstance(item, dict) else {}
                        overloaded = _is_overloaded_error(http_status=evt.get("http_status"), code=str(evt.get("error_code") or ""))
                        chat_type = "overloaded_error" if overloaded else "api_error"
                        yield f"data: {json.dumps({'error': {'message': err_msg, 'type': chat_type}})}\n\n".encode("utf-8")
                        return
                    if item.get("done"):
                        frame = sse_buf.flush_immediate()
                        if frame is not None:
                            yield encode_flush(frame)
                        s_tcs, bad_tc = _finalize_stream_tool_calls(s_tcs, tools, item["finish_reason"], services.policy.tool_call_healer)
                        if bad_tc:
                            call.record_error("tool_call_invalid", item=item)
                            bad_payload = {
                                "error": {
                                    "message": "Assistant produced invalid tool-call arguments.",
                                    "type": "api_error",
                                    "code": "invalid_tool_call",
                                }
                            }
                            yield f"data: {json.dumps(bad_payload, ensure_ascii=False)}\n\n".encode("utf-8")
                            return
                        record_turn_completion(s_tcs, item["finish_reason"])
                        await asyncio.to_thread(
                            partial(
                                partial(_maybe_record_turn_tokens, services),
                                messages,
                                tools,
                                reasoning_effort,
                                prompt_tokens,
                                s_reason,
                                s_content,
                                s_tcs,
                                item["finish_reason"],
                                item.get("generated_tokens_before_eos"),
                                item.get("stopped_token_id"),
                                precomputed_input_digest=input_digest_c,
                                vision_spans=vision_spans_c,
                            )
                        )
                        cached_n = int(item.get("cached_tokens", 0))
                        call.finish(
                            prompt_tokens=item["prompt_tokens"],
                            cached_tokens=cached_n,
                            completion_tokens=item["completion_tokens"],
                            finish_reason=item["finish_reason"],
                            accounting=item.get("request_accounting"),
                        )
                        fin = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": services.config.model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": item["finish_reason"]}],
                            "usage": {
                                "prompt_tokens": item["prompt_tokens"],
                                "completion_tokens": item["completion_tokens"],
                                "total_tokens": item["prompt_tokens"] + item["completion_tokens"],
                                "prompt_tokens_details": {"cached_tokens": cached_n},
                            },
                            "timings": _build_llama_compat_timings(
                                prompt_total=item["prompt_tokens"],
                                cached_tokens=cached_n,
                                completion_tokens=item["completion_tokens"],
                                accounting=item.get("request_accounting") if isinstance(item.get("request_accounting"), dict) else item,
                            ),
                        }
                        yield f"data: {json.dumps(fin, ensure_ascii=False)}\n\n".encode("utf-8")
                        break
                    call.on_chunk()
                    if item.get("tool_calls"):
                        s_tcs.extend(item["tool_calls"])
                    reasoning = item.get("reasoning") or ""
                    content = item.get("content") or ""
                    if reasoning:
                        s_reason.append(reasoning)
                    if content:
                        s_content.append(content)
                    frame = sse_buf.push_delta(text=content, reasoning=reasoning)
                    if frame is not None:
                        yield encode_flush(frame)
                        flush_deadline = None
                    if (reasoning or content) and (frame is None or frame.flush_reason == "channel_switch"):
                        # A channel switch flushes the old frame but retains this delta.
                        if flush_deadline is None:
                            flush_deadline = loop.time() + services.policy.sse_coalescer_policy._current_window_ms() / 1000.0
                    stream_tcs = item.get("tool_call_deltas") if "tool_call_deltas" in item else item.get("tool_calls")
                    if stream_tcs:
                        frame = sse_buf.flush_immediate()
                        flush_deadline = None
                        if frame is not None:
                            yield encode_flush(frame)
                        yield encode_delta({"tool_calls": stream_tcs})
                yield b"data: [DONE]\n\n"
            except (asyncio.CancelledError, GeneratorExit, ClientDisconnect):
                if not call._accounting_recorded:
                    call.record_error("client_disconnected")
                raise
            except Exception as exc:
                frame = sse_buf.flush_immediate("error")
                if frame is not None:
                    yield encode_flush(frame)
                call.record_error("scheduler_error")
                chat_type = "overloaded_error" if _exception_is_overloaded(exc) else "api_error"
                yield f"data: {json.dumps({'error': {'message': str(exc) or type(exc).__name__, 'type': chat_type}})}\n\n".encode("utf-8")
            finally:
                if pending_get is not None and not pending_get.done():
                    pending_get.cancel()
                call.close()

        return _GenerationStream(_sse_gen(), call)

    outcomes: list[CandidateBranchOutcome] = []
    choices: list[dict[str, Any]] = []
    prompt_n = len(prompt_tokens)
    cached_n = 0
    comp_n = 0
    first_finish = "stop"
    branch_accts: list[dict[str, Any]] = []
    for branch in range(branches):
        if branch > 0:
            try:
                _, out_q = await submit_chat_branch(branch)
            except BufferError:
                return JSONResponse(status_code=503, content={"error": {"message": "Admission queue is full."}})
            except TimeoutError:
                call.record_error("deadline_exceeded")
                return JSONResponse(
                    status_code=504,
                    content={
                        "error": {
                            "type": "timeout_error",
                            "code": "deadline_already_expired",
                            "message": "Request deadline expired while waiting for admission.",
                        }
                    },
                    headers=dict(call.response_headers),
                )
        reason_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        done_item: Optional[dict[str, Any]] = None
        while True:
            item = await services.stream_item(out_q, loop)
            if item is None:
                break
            if "error" in item:
                return _scheduler_error_response(call, item)
            if item.get("done"):
                done_item = item
                continue
            call.on_chunk()
            if item.get("reasoning"):
                reason_parts.append(item["reasoning"])
            if item.get("content"):
                content_parts.append(item["content"])
            if item.get("tool_calls"):
                tool_calls.extend(item["tool_calls"])
        if done_item is None:
            incomplete = call.incomplete_response()
            if incomplete is not None:
                return incomplete
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "server_error", "message": "Generation ended without a terminal result."}},
            )
        finish_reason = done_item["finish_reason"]
        branch_tokens = int(done_item["completion_tokens"])
        if isinstance(done_item.get("request_accounting"), dict):
            branch_accts.append(done_item["request_accounting"])
        comp_n += branch_tokens
        call.output_tokens = comp_n
        if branch == 0:
            first_finish = finish_reason
            prompt_n = done_item["prompt_tokens"]
            cached_n = int(done_item.get("cached_tokens", 0))
            await asyncio.to_thread(
                partial(
                    partial(_maybe_record_turn_tokens, services),
                    messages,
                    tools,
                    reasoning_effort,
                    prompt_tokens,
                    reason_parts,
                    content_parts,
                    tool_calls,
                    finish_reason,
                    done_item.get("generated_tokens_before_eos"),
                    done_item.get("stopped_token_id"),
                    precomputed_input_digest=input_digest_c,
                    vision_spans=vision_spans_c,
                )
            )
        content = sanitize_utf8_text_strict("".join(content_parts))
        reasoning = sanitize_utf8_text_strict("".join(reason_parts))
        if tc_plan_c is not None:
            post = services.policy.tool_choice_governor.postprocess_assistant_output(
                tc_plan_c, text=content, tool_calls=tool_calls, strict=False,
            )
            content, tool_calls = post.text, list(post.tool_calls)
            if not tool_calls and finish_reason == "tool_calls":
                finish_reason = "stop"
        if rf_plan_c is not None and rf_plan_c.mode != "text":
            val = services.policy.response_format_coordinator.validate_and_extract_output(rf_plan_c, content)
            if val.stripped_markdown_fence and val.clean_json_text is not None:
                content = val.clean_json_text
        if tool_calls and tools:
            tool_calls, _ = services.policy.tool_call_healer.validate_and_heal_batch(tool_calls, tools)
        if branch == 0:
            record_turn_completion(tool_calls, finish_reason)
        if fork_plan is not None:
            outcomes.append(
                CandidateBranchOutcome(
                    branch,
                    content,
                    reasoning,
                    tuple(_strip_internal_tool_keys(tc) for tc in tool_calls),
                    finish_reason,
                    branch_tokens,
                )
            )
        else:
            msg: dict[str, Any] = {"role": "assistant", "content": content or (None if tool_calls else "")}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if tool_calls:
                msg["tool_calls"] = [_strip_internal_tool_keys(tc) for tc in tool_calls]
            choices.append({"index": 0, "message": msg, "finish_reason": finish_reason})

    if fork_plan is not None:
        choices, comp_n = services.policy.fork_coordinator.expand_and_format_openai_choices(fork_plan, outcomes)
    merged_acct: Optional[dict[str, Any]] = None
    if len(branch_accts) == 1:
        merged_acct = branch_accts[0]
    elif len(branch_accts) > 1:
        merged_acct = {
            "prompt_tokens": prompt_n,
            "cached_tokens": cached_n,
            "device_prefilled_tokens": sum(int(a.get("device_prefilled_tokens", 0)) for a in branch_accts),
            "decoded_tokens": sum(int(a.get("decoded_tokens", 0)) for a in branch_accts),
            "queued_ms": round(sum(float(a.get("queued_ms", 0.0)) for a in branch_accts), 3),
            "prefilling_ms": round(sum(float(a.get("prefilling_ms", 0.0)) for a in branch_accts), 3),
            "decoding_ms": round(sum(float(a.get("decoding_ms", 0.0)) for a in branch_accts), 3),
            "paused_ms": round(sum(float(a.get("paused_ms", 0.0)) for a in branch_accts), 3),
            "parked_ms": round(sum(float(a.get("parked_ms", 0.0)) for a in branch_accts), 3),
            "resumed": any(bool(a.get("resumed", False)) for a in branch_accts),
            "adaptive_verify": any(bool(a.get("adaptive_verify", False)) for a in branch_accts),
            "padded_batch_size": max(int(a.get("padded_batch_size", 0)) for a in branch_accts),
        }
    call.finish(
        prompt_tokens=prompt_n,
        cached_tokens=cached_n,
        completion_tokens=comp_n,
        finish_reason=first_finish,
        accounting=merged_acct,
    )

    return {
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": services.config.model_id,
        "choices": choices,
        "usage": {
            "prompt_tokens": prompt_n,
            "completion_tokens": comp_n,
            "total_tokens": prompt_n + comp_n,
            "prompt_tokens_details": {"cached_tokens": cached_n},
        },
        "timings": _build_llama_compat_timings(
            prompt_total=prompt_n,
            cached_tokens=cached_n,
            completion_tokens=comp_n,
            accounting=merged_acct,
        ),
    }


def register_chat(app: FastAPI, services: ApiServices) -> None:
    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        return await handle_generation(services, request, _generate_chat)
