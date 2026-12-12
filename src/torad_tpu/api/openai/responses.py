# cython: annotation_typing=False
"""Stateful OpenAI Responses endpoints and events."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import Any, AsyncIterator, Optional, Tuple
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect
from torad_tpu.scheduler.policy.entropy import parse_request_sampling_params
from torad_tpu.api.response_format import ResponseFormatValidationError
from torad_tpu.api.openai.events import ResponsesStreamAssemblerV3
from torad_tpu.scheduler.policy.shaping import classify_qos_tier
from torad_tpu.api.tool_choice import ToolChoiceConstraintError
from torad_tpu.api.media import _expand_multimodal_messages
from torad_tpu.api.middleware.http import (
    _check_api_key,
    _exception_is_overloaded,
    _invalid_request,
    _is_overloaded_error,
    _supports_keyword,
)
from torad_tpu.api.streaming.response import _GenerationStream, _finalize_stream_tool_calls
from torad_tpu.api.services import ApiServices
from torad_tpu.api.prompts import (
    _active_vision_encoder,
    _maybe_observe_autopin,
    _maybe_record_turn_tokens,
    _prepend_instruction,
    _render_and_encode_guarded,
)
from torad_tpu.api.admission import (
    _await_stream_admission,
    _extract_request_deadline,
    _make_deadline_gate,
    _prefill_budget_error,
    _sampling_submission_args,
    _scheduler_error_response,
    _scheduler_is_alive,
)
from torad_tpu.api.generation import _GenerationCall, handle_generation


def _responses_scope_kw(fn: Any, tenant_id: str) -> Optional[dict[str, str]]:
    if _supports_keyword(fn, "tenant_id"):
        return {"tenant_id": tenant_id}
    if _supports_keyword(fn, "owner_id"):
        return {"owner_id": tenant_id}
    return None


class _ResponsesWriter:
    def __init__(self, services: ApiServices, tenant_id: str) -> None:
        self.services = services
        self.tenant_id = tenant_id

    def build_and_store_response(self, **kwargs: Any) -> dict[str, Any]:
        scope_kw = _responses_scope_kw(self.services.protocols.responses_bridge.build_and_store_response, self.tenant_id)
        if scope_kw is not None:
            kwargs.update(scope_kw)
        if not _supports_keyword(self.services.protocols.responses_bridge.build_and_store_response, "_created_at"):
            kwargs.pop("_created_at", None)
        if not _supports_keyword(self.services.protocols.responses_bridge.build_and_store_response, "_output_items"):
            kwargs.pop("_output_items", None)
        result = self.services.protocols.responses_bridge.build_and_store_response(**kwargs)
        result.pop("full_messages", None)
        result.pop("messages", None)
        return result


async def _generate_responses(body: dict[str, Any], call: _GenerationCall) -> Any:
    services = call.services
    stream_r = bool(body.get("stream", False))
    venc_r = _active_vision_encoder(services)

    def _prep_responses() -> Tuple[Any, Any, Any, Any, float, float, dict[str, Any]]:
        deadline_loc = _extract_request_deadline(services, call.headers)
        rf_loc = (
            services.policy.response_format_coordinator.resolve_openai_responses(body.get("text"))
            if body.get("text") is not None
            else None
        )
        r_scope = _responses_scope_kw(services.protocols.responses_bridge.resolve_request, call.tenant_id)
        w_scope = _responses_scope_kw(services.protocols.responses_bridge.build_and_store_response, call.tenant_id)
        if r_scope is not None and w_scope is not None:
            res_loc = services.protocols.responses_bridge.resolve_request(body, **r_scope)
        elif call.tenant_id == "default":
            res_loc = services.protocols.responses_bridge.resolve_request(body)
        else:
            if body.get("previous_response_id"):
                raise KeyError(body["previous_response_id"])
            res_loc = services.protocols.responses_bridge.resolve_request({**body, "store": False})
        tc_loc = services.policy.tool_choice_governor.resolve_openai_responses(
            res_loc.tools,
            body.get("tool_choice"),
            parallel_tool_calls=(
                True if body.get("parallel_tool_calls") is None else body.get("parallel_tool_calls")
            ),
        )
        lb_loc = (
            services.policy.logit_bias_compiler.compile(body["logit_bias"])
            if body.get("logit_bias") is not None
            else None
        )
        t_loc = res_loc.temperature if res_loc.temperature is not None else services.config.default_temperature
        tp_loc = res_loc.top_p if res_loc.top_p is not None else services.config.default_top_p
        ps_loc = parse_request_sampling_params(
            body,
            default_temperature=t_loc,
            default_top_p=tp_loc,
            vocab_size=max(services.prompts.vocab_size, 201_088),
        )
        s_args_loc = _sampling_submission_args(services, ps_loc, lb_loc)
        return deadline_loc, rf_loc, res_loc, tc_loc, t_loc, tp_loc, s_args_loc

    try:
        (
            deadline_r,
            rf_plan_r,
            resolved,
            tc_plan_r,
            temp_r,
            top_p_r,
            sampling_args_r,
        ) = await asyncio.to_thread(_prep_responses)
    except KeyError as exc:
        return JSONResponse(
            status_code=404,
            content={"error": {"type": "not_found_error", "message": f"Previous response {exc.args[0]!r} not found"}},
        )
    except (ResponseFormatValidationError, ToolChoiceConstraintError, TypeError, ValueError, OverflowError) as exc:
        return _invalid_request(str(exc))

    tools_r = list(tc_plan_r.effective_tools) if tc_plan_r.effective_tools else None

    def _prep_and_encode_responses():
        expanded_msgs = _expand_multimodal_messages(list(resolved.messages), vision_encoder=venc_r)
        render_msgs = _prepend_instruction(
            expanded_msgs,
            rf_plan_r.system_instruction_hint if rf_plan_r is not None else None,
        )
        return _render_and_encode_guarded(services, render_msgs, tools_r, resolved.reasoning_effort)

    try:
        messages_r, prompt_tokens_r, prompt_plan_r, page_hashes_r = await asyncio.to_thread(
            _prep_and_encode_responses
        )
    except ValueError as exc:
        return _invalid_request(str(exc))
    vision_spans_r = prompt_plan_r.vision_spans
    input_digest_r = prompt_plan_r.last_message_digest
    if len(prompt_tokens_r) >= services.config.max_context:
        max_prompt = max(1, services.config.max_context - 1)
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "type": "exceed_context_size_error",
                    "code": "context_length_exceeded",
                    "message": f"prompt is too long: {len(prompt_tokens_r)} tokens > {max_prompt} maximum",
                }
            },
        )

    deadline_err_r = _prefill_budget_error(services, deadline_r)
    if deadline_err_r is not None:
        return deadline_err_r

    eff_model_r = str(body.get("model") or services.config.model_id)
    loop_r = asyncio.get_running_loop()
    limited = call.reserve(len(prompt_tokens_r), resolved.max_tokens)
    if limited is not None:
        return limited
    deadline_args_r, admitted_fut_r = _make_deadline_gate(services,
        deadline_r, loop_r, wait_on_stream=stream_r
    )
    req_id_r, out_q_r = call.submit(
        prompt_tokens_r,
        max_tokens=resolved.max_tokens,
        temperature=temp_r,
        top_p=top_p_r,
        loop=loop_r,
        vision_spans=vision_spans_r,
        precomputed_page_hashes=page_hashes_r,
        **sampling_args_r,
        **deadline_args_r,
    )
    await asyncio.to_thread(
        partial(_maybe_observe_autopin, services), messages_r, resolved.tools, resolved.reasoning_effort, prompt_tokens_r
    )

    if stream_r:
        stream_deadline_err_r = await _await_stream_admission(services, call, deadline_r, admitted_fut_r)
        if stream_deadline_err_r is not None:
            return stream_deadline_err_r
        enforce_stream_tools_r = tc_plan_r.mode != "auto" or not tc_plan_r.allow_parallel_calls
        assembler_r = ResponsesStreamAssemblerV3(
            model=eff_model_r,
            resolved=resolved,
            bridge=_ResponsesWriter(services, call.tenant_id),  # type: ignore[arg-type]
        )

        async def _responses_sse_gen() -> AsyncIterator[bytes]:
            pending_get_r: Optional[asyncio.Task[Any]] = None
            sr_reason: list[str] = []
            sr_content: list[str] = []
            sr_tools: list[dict[str, Any]] = []
            next_call_idx = 0
            try:
                for frame in assembler_r.open_stream():
                    yield frame.encode_sse()
                while True:
                    if pending_get_r is None:
                        pending_get_r = asyncio.ensure_future(services.stream_item(out_q_r, loop_r))
                    done_set, _ = await asyncio.wait({pending_get_r}, timeout=services.config.sse_heartbeat_s)
                    if not done_set:
                        if not _scheduler_is_alive(services):
                            call.record_error("scheduler_stopped")
                            for frame in assembler_r.fail("server_error", "Scheduler thread stopped unexpectedly"):
                                yield frame.encode_sse()
                            return
                        yield b": keepalive\n\n"
                        continue
                    item = pending_get_r.result()
                    pending_get_r = None
                    if item is None or "error" in item:
                        err_code_r = (
                            "generation_incomplete"
                            if item is None
                            else str(item.get("error_code") or "scheduler_error")
                        )
                        call.record_error(err_code_r, item=item)
                        err_r = "Generation ended without a terminal result." if item is None else item["error"]
                        evt_status = item.get("http_status") if isinstance(item, dict) else None
                        evt_code = str(item.get("error_code") or "") if isinstance(item, dict) else ""
                        r_type = "overloaded_error" if _is_overloaded_error(http_status=evt_status, code=evt_code) else "api_error"
                        for frame in assembler_r.fail(r_type, str(err_r)):
                            yield frame.encode_sse()
                        return
                    if item.get("done"):
                        r_fin = item["finish_reason"]
                        sr_tools, bad_tc = _finalize_stream_tool_calls(sr_tools, resolved.tools, r_fin, services.policy.tool_call_healer)
                        if bad_tc:
                            call.record_error("tool_call_invalid", item=item)
                            for frame in assembler_r.fail("invalid_tool_call", "Assistant produced invalid tool-call arguments."):
                                yield frame.encode_sse()
                            return
                        if enforce_stream_tools_r:
                            post = services.policy.tool_choice_governor.postprocess_assistant_output(
                                tc_plan_r, text="".join(sr_content), tool_calls=sr_tools, strict=False,
                            )
                            sr_tools = list(post.tool_calls)
                            if not sr_tools and r_fin == "tool_calls":
                                r_fin = "stop"
                            for call_index, tc in enumerate(sr_tools):
                                fn = tc.get("function") or {}
                                for frame in assembler_r.push_function_call_delta(
                                    call_index=call_index,
                                    call_id=tc.get("id"),
                                    name=fn.get("name"),
                                    arguments_delta=str(fn.get("arguments") or ""),
                                ):
                                    yield frame.encode_sse()
                        r_pn = item["prompt_tokens"]
                        r_cn = int(item.get("cached_tokens", 0))
                        r_comp = item["completion_tokens"]
                        r_gen = item.get("generated_tokens_before_eos")
                        r_stop_tid = item.get("stopped_token_id")
                        call.finish(
                            prompt_tokens=r_pn,
                            cached_tokens=r_cn,
                            completion_tokens=r_comp,
                            finish_reason=r_fin,
                            accounting=item.get("request_accounting"),
                        )
                        def _post_stream_responses_sync() -> Tuple[Any, ...]:
                            _maybe_record_turn_tokens(services,
                                messages_r,
                                resolved.tools,
                                resolved.reasoning_effort,
                                prompt_tokens_r,
                                sr_reason,
                                sr_content,
                                sr_tools,
                                r_fin,
                                r_gen,
                                r_stop_tid,
                                precomputed_input_digest=input_digest_r,
                                vision_spans=vision_spans_r,
                            )
                            comm_ids: Optional[Tuple[int, ...]] = None
                            if (
                                not vision_spans_r
                                and r_gen is not None
                                and services.prompts.end_sampling_id is not None
                                and r_stop_tid == services.prompts.end_sampling_id
                            ):
                                comm_ids = (
                                    tuple(prompt_tokens_r)
                                    + tuple(int(t) for t in r_gen)
                                    + (int(services.prompts.end_sampling_id),)
                                )
                            return tuple(
                                assembler_r.finalize(
                                    finish_reason=r_fin,
                                    prompt_tokens=r_pn,
                                    cached_tokens=r_cn,
                                    completion_tokens=r_comp,
                                    committed_token_ids=comm_ids,
                                )
                            )

                        fin_frames = await asyncio.to_thread(_post_stream_responses_sync)
                        for frame in fin_frames:
                            yield frame.encode_sse()
                        return
                    call.on_chunk()
                    if item.get("tool_calls"):
                        sr_tools.extend(item["tool_calls"])
                    if item.get("reasoning"):
                        sr_reason.append(item["reasoning"])
                        for frame in assembler_r.push_reasoning_delta(item["reasoning"]):
                            yield frame.encode_sse()
                    if item.get("content"):
                        sr_content.append(item["content"])
                        for frame in assembler_r.push_text_delta(item["content"]):
                            yield frame.encode_sse()
                    tc_deltas = item.get("tool_call_deltas") if "tool_call_deltas" in item else item.get("tool_calls")
                    if tc_deltas and not enforce_stream_tools_r:
                        for tc in tc_deltas:
                            fn = tc.get("function") or {}
                            c_idx = int(tc.get("index", next_call_idx))
                            if c_idx >= next_call_idx:
                                next_call_idx = c_idx + 1
                            for frame in assembler_r.push_function_call_delta(
                                call_index=c_idx,
                                call_id=tc.get("id"),
                                name=fn.get("name"),
                                arguments_delta=str(fn.get("arguments") or ""),
                            ):
                                yield frame.encode_sse()
            except (asyncio.CancelledError, GeneratorExit, ClientDisconnect):
                if not call._accounting_recorded:
                    call.record_error("client_disconnected")
                raise
            except Exception as exc:
                call.record_error("scheduler_error")
                d_type = "overloaded_error" if _exception_is_overloaded(exc) else "api_error"
                for frame in assembler_r.fail(d_type, str(exc) or type(exc).__name__):
                    yield frame.encode_sse()
            finally:
                if pending_get_r is not None and not pending_get_r.done():
                    pending_get_r.cancel()
                call.close()

        return _GenerationStream(_responses_sse_gen(), call)

    r_reason: list[str] = []
    r_content: list[str] = []
    r_tools: list[dict[str, Any]] = []
    r_finish = "stop"
    r_prompt_n = len(prompt_tokens_r)
    r_cached_n = 0
    r_comp_n = 0
    r_gen_before_eos: Any = None
    r_stopped_tid: Optional[int] = None
    while True:
        item = await services.stream_item(out_q_r, loop_r)
        if item is None:
            break
        if "error" in item:
            return _scheduler_error_response(call, item)
        if item.get("done"):
            r_finish = item["finish_reason"]
            r_prompt_n = item["prompt_tokens"]
            r_cached_n = int(item.get("cached_tokens", 0))
            r_comp_n = item["completion_tokens"]
            r_gen_before_eos = item.get("generated_tokens_before_eos")
            r_stopped_tid = item.get("stopped_token_id")
            call.finish(
                prompt_tokens=r_prompt_n,
                cached_tokens=r_cached_n,
                completion_tokens=r_comp_n,
                finish_reason=r_finish,
                accounting=item.get("request_accounting"),
            )
            continue
        call.on_chunk()
        if item.get("reasoning"):
            r_reason.append(item["reasoning"])
        if item.get("content"):
            r_content.append(item["content"])
        if item.get("tool_calls"):
            r_tools.extend(item["tool_calls"])

    incomplete = call.incomplete_response()
    if incomplete is not None:
        return incomplete

    def _post_responses_sync() -> dict[str, Any]:
        _maybe_record_turn_tokens(services,
            messages_r,
            resolved.tools,
            resolved.reasoning_effort,
            prompt_tokens_r,
            r_reason,
            r_content,
            r_tools,
            r_finish,
            r_gen_before_eos,
            r_stopped_tid,
            precomputed_input_digest=input_digest_r,
            vision_spans=vision_spans_r,
        )
        committed_ids: Optional[Tuple[int, ...]] = None
        if (
            not vision_spans_r
            and r_gen_before_eos is not None
            and services.prompts.end_sampling_id is not None
            and r_stopped_tid == services.prompts.end_sampling_id
        ):
            committed_ids = (
                tuple(prompt_tokens_r)
                + tuple(int(t) for t in r_gen_before_eos)
                + (int(services.prompts.end_sampling_id),)
            )

        post_r = services.policy.tool_choice_governor.postprocess_assistant_output(
            tc_plan_r, text="".join(r_content), tool_calls=r_tools, strict=False,
        )
        content_out_r, eff_tools_r = post_r.text, list(post_r.tool_calls)
        eff_finish_r = "stop" if (not eff_tools_r and r_finish == "tool_calls") else r_finish
        if rf_plan_r is not None and rf_plan_r.mode != "text":
            rf_val_r = services.policy.response_format_coordinator.validate_and_extract_output(rf_plan_r, content_out_r)
            if rf_val_r.stripped_markdown_fence and rf_val_r.clean_json_text is not None:
                content_out_r = rf_val_r.clean_json_text

        return _ResponsesWriter(services, call.tenant_id).build_and_store_response(
            model=str(body.get("model") or services.config.model_id),
            resolved=resolved,
            content=content_out_r,
            reasoning_content="".join(r_reason),
            tool_calls=eff_tools_r,
            finish_reason=eff_finish_r,
            prompt_tokens=r_prompt_n,
            cached_tokens=r_cached_n,
            completion_tokens=r_comp_n,
            committed_token_ids=committed_ids,
        )

    return await asyncio.to_thread(_post_responses_sync)


def register_responses(app: FastAPI, services: ApiServices) -> None:
    @app.post("/v1/responses")
    async def openai_responses(request: Request):
        return await handle_generation(services, request, _generate_responses)

    @app.get("/v1/responses/{response_id}")
    async def get_openai_response(response_id: str, request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        tenant_r, _ = classify_qos_tier(request.headers, {})
        g_scope = _responses_scope_kw(services.protocols.responses_bridge.get_stored, tenant_r)
        if g_scope is not None:
            rec = services.protocols.responses_bridge.get_stored(response_id, **g_scope)
        else:
            rec = services.protocols.responses_bridge.get_stored(response_id) if tenant_r == "default" else None
        if rec is None:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Response {response_id!r} not found"}},
            )
        return {
            "id": rec.response_id,
            "object": "response",
            "created_at": int(rec.created_at),
            "model": rec.model,
            "status": "completed",
        }

    @app.delete("/v1/responses/{response_id}")
    async def delete_openai_response(response_id: str, request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        tenant_r, _ = classify_qos_tier(request.headers, {})
        d_scope = _responses_scope_kw(services.protocols.responses_bridge.delete_stored, tenant_r)
        if d_scope is not None:
            deleted = services.protocols.responses_bridge.delete_stored(response_id, **d_scope)
        else:
            deleted = tenant_r == "default" and services.protocols.responses_bridge.delete_stored(response_id)
        if not deleted:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found_error", "message": f"Response {response_id!r} not found"}},
            )
        return {"id": response_id, "object": "response.deleted", "deleted": True}
