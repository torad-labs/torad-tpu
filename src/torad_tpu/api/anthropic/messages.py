# cython: annotation_typing=False
"""Anthropic messages, token counts and streaming."""

from __future__ import annotations

import asyncio
from functools import partial
import json
from typing import Any, AsyncIterator, Optional, Sequence, Tuple
import uuid
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect
from torad_tpu.scheduler.policy.entropy import parse_request_sampling_params
from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt
from torad_tpu.config.context import CompactionBudgetExceeded
from torad_tpu.api.tool_choice import ToolChoiceConstraintError
from torad_tpu.cache.transcript.continuity import _render_multimodal_messages_segment
from torad_tpu.api.streaming.utf8 import sanitize_utf8_text_strict
from torad_tpu.api.media import _anthropic_to_openai_messages
from torad_tpu.api.middleware.http import (
    _check_api_key,
    _exception_is_overloaded,
    _invalid_request,
    _parse_json_body,
)
from torad_tpu.api.streaming.response import _GenerationStream, _finalize_stream_tool_calls, _sse_event
from torad_tpu.api.services import ApiServices
from torad_tpu.api.prompts import (
    _active_vision_encoder,
    _estimate_prompt,
    _maybe_observe_autopin,
    _maybe_record_turn_tokens,
    _prepend_instruction,
    _render_and_encode_guarded,
    _render_and_encode_plan,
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


def _preprocess_anthropic_body(services: ApiServices,
    body: dict[str, Any], *, include_pdf_images: bool = True
) -> Tuple[dict[str, Any], Any, Optional[str]]:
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
    return {**body, "messages": rewritten}, documents, hint


async def _generate_anthropic(body: dict[str, Any], call: _GenerationCall) -> Any:
    services = call.services
    venc_a = _active_vision_encoder(services)

    def _prep_anthropic_sync():
        dl_a = _extract_request_deadline(services, call.headers)
        b_a, docs_a, hint_a = _preprocess_anthropic_body(services,
            body, include_pdf_images=(venc_a is not None)
        )
        bps_a = services.protocols.anthropic_cache_planner.extract_breakpoints(b_a)
        msgs_a, tls_a, eff_a = _anthropic_to_openai_messages(b_a, vision_encoder=venc_a)
        verdict_a = services.policy.tool_loop_breaker.evaluate_messages(msgs_a)
        if verdict_a.action == "inject_loop_warning":
            msgs_a = services.policy.tool_loop_breaker.apply_warning_if_needed(msgs_a, verdict_a)
        elif verdict_a.action == "reject_runaway_loop":
            # On /v1/messages (Claude Code), nudge instead of HTTP 400 so the live session
            # breaks its loop and ends/pivots cleanly without crashing the conversation.
            nudge_msg = {
                "role": "system",
                "content": (
                    "STOP REPEATING THE SAME TOOL CALL. Your last tool calls repeated without progress. "
                    "If waiting on a background task or monitor, end your turn immediately with zero tool calls; "
                    "otherwise take a different action or report the blocker."
                ),
            }
            if not msgs_a or msgs_a[-1] != nudge_msg:
                msgs_a = [*msgs_a, nudge_msg]
        raw_max_a = b_a.get("max_tokens")
        if isinstance(raw_max_a, bool):
            raise ValueError("max_tokens must be an integer")
        max_tok_a = int(raw_max_a if raw_max_a is not None else 4096)
        if max_tok_a < 1:
            raise ValueError("max_tokens must be positive")
        samp_a = parse_request_sampling_params(
            b_a,
            default_temperature=services.config.default_temperature,
            default_top_p=services.config.default_top_p,
            vocab_size=max(services.prompts.vocab_size, 201_088),
        )
        lb_a = (
            services.policy.logit_bias_compiler.compile(b_a["logit_bias"])
            if b_a.get("logit_bias") is not None
            else None
        )
        s_args_a = _sampling_submission_args(services, samp_a, lb_a)
        raw_stop = b_a.get("stop_sequences")
        if raw_stop is not None and (
            not isinstance(raw_stop, list) or any(not isinstance(s, str) for s in raw_stop)
        ):
            raise ValueError("stop_sequences must be a list of strings")
        stops_a = tuple(s for s in (raw_stop or ()) if s)
        return dl_a, b_a, docs_a, hint_a, bps_a, msgs_a, tls_a, eff_a, max_tok_a, samp_a, s_args_a, stops_a

    try:
        (
            deadline,
            body,
            documents,
            citation_hint,
            anth_breakpoints,
            messages,
            tools,
            reasoning_effort,
            max_tokens,
            sampling,
            sampling_args,
            stop_strings,
        ) = await asyncio.to_thread(_prep_anthropic_sync)
    except (ValueError, TypeError, OverflowError) as exc:
        return _invalid_request(str(exc), anthropic=True)

    messages = _prepend_instruction(messages, citation_hint)
    raw_tools_a = tools
    tc_plan_a = None
    if body.get("tool_choice") is not None:
        try:
            tc_plan_a = services.policy.tool_choice_governor.resolve_anthropic_messages(tools, body.get("tool_choice"))
        except (ToolChoiceConstraintError, ValueError) as exc:
            return _invalid_request(str(exc), anthropic=True)
        tools = list(tc_plan_a.effective_tools) if tc_plan_a.effective_tools else None
    stream = bool(body.get("stream", False))
    temperature, top_p = sampling.temperature, sampling.top_p

    pre_est_a = await _estimate_prompt(services, messages, tools, call)
    if services.prompts.allow_early_rejection and pre_est_a.guaranteed_over_context:
        max_prompt = max(1, services.config.max_context - 1)
        return _invalid_request(
            f"prompt is too long: >= {pre_est_a.strict_lower_bound_tokens} tokens > {max_prompt} maximum",
            anthropic=True,
        )

    try:
        messages, prompt_tokens, prompt_plan_c, page_hashes_c = await asyncio.to_thread(
            partial(_render_and_encode_guarded, services), messages, tools, reasoning_effort
        )
    except CompactionBudgetExceeded as exc:
        return _invalid_request(str(exc), anthropic=True)
    vision_spans_c = prompt_plan_c.vision_spans
    input_digest_c = prompt_plan_c.last_message_digest
    if not pre_est_a.is_compaction:
        services.prompts.pretokenization_guard.observe_actual_encoding(pre_est_a, len(prompt_tokens))
    if len(prompt_tokens) >= services.config.max_context:
        max_prompt = max(1, services.config.max_context - 1)
        return _invalid_request(
            f"prompt is too long: {len(prompt_tokens)} tokens > {max_prompt} maximum",
            anthropic=True,
        )

    max_tokens = min(max_tokens, services.config.max_context - len(prompt_tokens))
    deadline_error = _prefill_budget_error(services, deadline, anthropic=True)
    if deadline_error is not None:
        return deadline_error
    advisory = services.prompts.compaction_advisor.evaluate(
        messages,
        prompt_tokens=len(prompt_tokens),
        reserved_output_tokens=max_tokens,
        require_user_boundary=True,
    )
    call.response_headers.update(services.prompts.compaction_advisor.format_advisory_headers(advisory))

    loop = asyncio.get_running_loop()
    limited = call.reserve(len(prompt_tokens), max_tokens, anthropic=True)
    if limited is not None:
        return limited
    deadline_args_a, admitted_fut_a = _make_deadline_gate(services,
        deadline, loop, wait_on_stream=stream
    )
    req_id, out_q = call.submit(
        prompt_tokens,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stop_strings=stop_strings,
        loop=loop,
        vision_spans=vision_spans_c,
        precomputed_page_hashes=page_hashes_c,
        **sampling_args,
        **deadline_args_a,
    )
    await asyncio.to_thread(partial(_maybe_observe_autopin, services), messages, tools, reasoning_effort, prompt_tokens)
    msg_id = f"msg_{req_id}"

    if stream:
        stream_deadline_err_a = await _await_stream_admission(services,
            call, deadline, admitted_fut_a, anthropic=True
        )
        if stream_deadline_err_a is not None:
            return stream_deadline_err_a
        async def _anth_sse() -> AsyncIterator[bytes]:
            pending_get: Optional[asyncio.Task[Any]] = None
            try:
                yield _sse_event(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": services.config.model_id,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": len(prompt_tokens), "output_tokens": 0},
                        },
                    },
                )
                blk_idx = -1
                cur_type: Optional[str] = None
                open_tool_indices: dict[int, int] = {}
                s_reason_a: list[str] = []
                cur_thinking_buf_a: list[str] = []
                s_content_a: list[str] = []
                s_tcs_a: list[dict[str, Any]] = []
                terminal: Optional[dict[str, Any]] = None

                citation_enabled = any(doc.citations_enabled for doc in documents)
                citation_text: list[str] = []

                def _close_open() -> Optional[bytes]:
                    nonlocal cur_type, blk_idx
                    if cur_type is None:
                        return None
                    previous_type, cur_type = cur_type, None
                    if previous_type == "citation_text":
                        frames: list[bytes] = []
                        blocks_c = services.protocols.anthropic_doc_bridge.parse_assistant_citations(
                            "".join(citation_text), documents
                        )
                        citation_text.clear()
                        for block_c in blocks_c:
                            blk_idx += 1
                            frames.append(
                                _sse_event(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": blk_idx,
                                        "content_block": {"type": "text", "text": "", "citations": []},
                                    },
                                )
                            )
                            frames.append(
                                _sse_event(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": blk_idx,
                                        "delta": {"type": "text_delta", "text": block_c["text"]},
                                    },
                                )
                            )
                            for citation in block_c.get("citations", ()):
                                frames.append(
                                    _sse_event(
                                        "content_block_delta",
                                        {
                                            "type": "content_block_delta",
                                            "index": blk_idx,
                                            "delta": {"type": "citations_delta", "citation": citation},
                                        },
                                    )
                                )
                            frames.append(
                                _sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                            )
                        return b"".join(frames)
                    stop_ev = _sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                    if previous_type == "thinking":
                        try:
                            sig = services.protocols.thinking_signature_codec.sign_thinking(
                                "".join(cur_thinking_buf_a), model_id=services.config.model_id, block_index=blk_idx
                            )
                        except Exception:
                            # Keep the block open so the error path closes it with content_block_stop.
                            cur_type = previous_type
                            raise
                        cur_thinking_buf_a.clear()
                        sig_ev = _sse_event(
                            "content_block_delta",
                            services.protocols.thinking_signature_codec.format_sse_signature_delta(blk_idx, sig),
                        )
                        return sig_ev + stop_ev
                    return stop_ev

                def _append_text(text: str):
                    nonlocal cur_type, blk_idx
                    s_content_a.append(text)
                    target = "citation_text" if citation_enabled else "text"
                    if cur_type != target:
                        closing = _close_open()
                        if closing:
                            yield closing
                        cur_type = target
                        if not citation_enabled:
                            blk_idx += 1
                            yield _sse_event(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": blk_idx,
                                    "content_block": {"type": "text", "text": ""},
                                },
                            )
                    if citation_enabled:
                        citation_text.append(text)
                    else:
                        yield _sse_event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": blk_idx,
                                "delta": {"type": "text_delta", "text": text},
                            },
                        )

                def _close_open_on_error() -> bytes:
                    nonlocal cur_type
                    frames_err: list[bytes] = []
                    if cur_type == "citation_text":
                        # No content_block_start was emitted while buffering citation_text
                        citation_text.clear()
                        cur_type = None
                    elif cur_type is not None:
                        closed_blk = blk_idx
                        # Close the block without computing the thinking signature:
                        # the error path must always be able to terminate the block.
                        cur_type = None
                        frames_err.append(_sse_event("content_block_stop", {"type": "content_block_stop", "index": closed_blk}))
                        for k_ti, v_bi in list(open_tool_indices.items()):
                            if v_bi == closed_blk:
                                open_tool_indices.pop(k_ti, None)
                    for _, rem_bi in sorted(open_tool_indices.items(), key=lambda kv: kv[1]):
                        frames_err.append(
                            _sse_event("content_block_stop", {"type": "content_block_stop", "index": rem_bi})
                        )
                    open_tool_indices.clear()
                    return b"".join(frames_err)

                try:
                    while True:
                        if pending_get is None:
                            pending_get = asyncio.ensure_future(services.stream_item(out_q, loop))
                        done_set, _ = await asyncio.wait({pending_get}, timeout=services.config.sse_heartbeat_s)
                        if not done_set:
                            if not _scheduler_is_alive(services):
                                call.record_error("scheduler_stopped")
                                c_err = _close_open_on_error()
                                if c_err:
                                    yield c_err
                                yield _sse_event(
                                    "error",
                                    {"type": "error", "error": {"type": "api_error", "message": "Scheduler thread stopped unexpectedly"}},
                                )
                                return
                            yield b": keepalive\n\n"
                            continue
                        item = pending_get.result()
                        pending_get = None
                        if item is None or "error" in item:
                            err_code_a = (
                                "generation_incomplete"
                                if item is None
                                else str(item.get("error_code") or "scheduler_error")
                            )
                            call.record_error(err_code_a, item=item)
                            err_a = "Generation ended without a terminal result." if item is None else item["error"]
                            err_code_l = str((item or {}).get("error_code") or "").lower()
                            http_st_a = (item or {}).get("http_status")
                            anth_err_type = (
                                "overloaded_error"
                                if (
                                    http_st_a in (429, 503, 504)
                                    or any(k in err_code_l for k in ("kv", "overload", "deadline", "budget", "capacity"))
                                )
                                else "api_error"
                            )
                            c_err = _close_open_on_error()
                            if c_err:
                                yield c_err
                            yield _sse_event(
                                "error", {"type": "error", "error": {"type": anth_err_type, "message": err_a}}
                            )
                            return
                        if item.get("done"):
                            terminal = item
                            break
                        call.on_chunk()
                        if item.get("reasoning"):
                            s_reason_a.append(item["reasoning"])
                            if cur_type != "thinking":
                                c = _close_open()
                                if c:
                                    yield c
                                blk_idx += 1
                                cur_type = "thinking"
                                yield _sse_event(
                                    "content_block_start",
                                    {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "thinking", "thinking": ""}},
                                )
                            cur_thinking_buf_a.append(item["reasoning"])
                            yield _sse_event(
                                "content_block_delta",
                                {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": item["reasoning"]}},
                            )
                        if item.get("content"):
                            for frame in _append_text(item["content"]):
                                yield frame
                        # Stream tool_use blocks incrementally token-by-token (fixes 15-25s silent pause on large tool calls!)
                        for tcd in item.get("tool_call_deltas") or []:
                            t_idx = int(tcd.get("index", 0))
                            fn_d = tcd.get("function") or {}
                            if t_idx not in open_tool_indices:
                                c = _close_open()
                                if c:
                                    yield c
                                blk_idx += 1
                                cur_type = "tool_use"
                                open_tool_indices[t_idx] = blk_idx
                                yield _sse_event(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": blk_idx,
                                        "content_block": {
                                            "type": "tool_use",
                                            "id": tcd.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                                            "name": fn_d.get("name", ""),
                                            "input": {},
                                        },
                                    },
                                )
                            arg_piece = fn_d.get("arguments", "")
                            if arg_piece:
                                yield _sse_event(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": open_tool_indices[t_idx],
                                        "delta": {"type": "input_json_delta", "partial_json": arg_piece},
                                    },
                                )
                        for tc in item.get("tool_calls") or []:
                            s_tcs_a.append(tc)
                            t_idx = int(tc.get("index", -1))
                            if t_idx in open_tool_indices:
                                open_tool_indices.pop(t_idx, None)
                                c = _close_open()
                                if c:
                                    yield c
                            else:
                                c = _close_open()
                                if c:
                                    yield c
                                blk_idx += 1
                                fn = tc.get("function") or {}
                                yield _sse_event(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": blk_idx,
                                        "content_block": {
                                            "type": "tool_use",
                                            "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                                            "name": fn.get("name", ""),
                                            "input": {},
                                        },
                                    },
                                )
                                yield _sse_event(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": blk_idx,
                                        "delta": {"type": "input_json_delta", "partial_json": fn.get("arguments", "{}")},
                                    },
                                )
                                yield _sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                except (asyncio.CancelledError, GeneratorExit, ClientDisconnect):
                    if not call._accounting_recorded:
                        call.record_error("client_disconnected")
                    raise
                except Exception as exc:
                    call.record_error("scheduler_error")
                    c_err = _close_open_on_error()
                    if c_err:
                        yield c_err
                    anth_type = "overloaded_error" if _exception_is_overloaded(exc) else "api_error"
                    yield _sse_event(
                        "error",
                        {"type": "error", "error": {"type": anth_type, "message": str(exc) or type(exc).__name__}},
                    )
                    return

                if terminal is None:
                    call.record_error("generation_incomplete")
                    c_err = _close_open_on_error()
                    if c_err:
                        yield c_err
                    yield _sse_event(
                        "error",
                        {"type": "error", "error": {"type": "api_error", "message": "Generation ended without a result"}},
                    )
                    return
                # The scheduler flushes its stop holdback before sending this terminal item.
                fr = terminal["finish_reason"]
                s_tcs_a, bad_tc = _finalize_stream_tool_calls(s_tcs_a, tools, fr, services.policy.tool_call_healer)
                if bad_tc:
                    call.record_error("tool_call_invalid", item=terminal)
                    c_err = _close_open_on_error()
                    if c_err:
                        yield c_err
                    yield _sse_event(
                        "error",
                        {"type": "error", "error": {"type": "api_error", "message": "Assistant produced invalid tool-call arguments."}},
                    )
                    return
                comp_n = int(terminal["completion_tokens"])
                matched_stop_a = terminal.get("stop_sequence")
                stop_reason = (
                    "tool_use" if fr == "tool_calls" else ("max_tokens" if fr == "length" else "end_turn")
                )
                call.finish(
                    prompt_tokens=terminal["prompt_tokens"],
                    cached_tokens=int(terminal.get("cached_tokens", 0)),
                    completion_tokens=comp_n,
                    finish_reason=fr,
                    accounting=terminal.get("request_accounting"),
                )
                await asyncio.to_thread(
                    partial(
                        partial(_maybe_record_turn_tokens, services),
                        messages,
                        tools,
                        reasoning_effort,
                        prompt_tokens,
                        s_reason_a,
                        s_content_a,
                        s_tcs_a,
                        fr,
                        terminal.get("generated_tokens_before_eos"),
                        terminal.get("stopped_token_id"),
                        precomputed_input_digest=input_digest_c,
                        vision_spans=vision_spans_c,
                    )
                )
                c = _close_open()
                if c:
                    yield c
                yield _sse_event(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": ("stop_sequence" if matched_stop_a is not None else stop_reason),
                            "stop_sequence": matched_stop_a,
                        },
                        "usage": {"output_tokens": comp_n},
                    },
                )
                yield _sse_event("message_stop", {"type": "message_stop"})
            except (asyncio.CancelledError, GeneratorExit, ClientDisconnect):
                if not call._accounting_recorded:
                    call.record_error("client_disconnected")
                raise
            except Exception as exc:
                call.record_error("scheduler_error")
                c_err = _close_open_on_error()
                if c_err:
                    yield c_err
                anth_type = "overloaded_error" if _exception_is_overloaded(exc) else "api_error"
                yield _sse_event(
                    "error",
                    {"type": "error", "error": {"type": anth_type, "message": str(exc) or type(exc).__name__}},
                )
            finally:
                    if pending_get is not None and not pending_get.done():
                        pending_get.cancel()
                    call.close()

        return _GenerationStream(_anth_sse(), call)

    reason_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    finish_reason = "stop"
    prompt_n = len(prompt_tokens)
    cached_n_a = 0
    comp_n = 0
    gen_before_eos_a: Any = None
    stopped_tid_a: Optional[int] = None
    matched_stop_a: Optional[str] = None
    while True:
        item = await services.stream_item(out_q, loop)
        if item is None:
            break
        if "error" in item:
            return _scheduler_error_response(call, item, anthropic=True)
        if item.get("done"):
            finish_reason = item["finish_reason"]
            prompt_n = item["prompt_tokens"]
            cached_n_a = int(item.get("cached_tokens", 0))
            comp_n = item["completion_tokens"]
            gen_before_eos_a = item.get("generated_tokens_before_eos")
            stopped_tid_a = item.get("stopped_token_id")
            matched_stop_a = item.get("stop_sequence")
            call.finish(
                prompt_tokens=prompt_n,
                cached_tokens=cached_n_a,
                completion_tokens=comp_n,
                finish_reason=finish_reason,
                accounting=item.get("request_accounting"),
            )
            continue
        call.on_chunk()
        if item.get("reasoning"):
            reason_parts.append(item["reasoning"])
        if item.get("content"):
            content_parts.append(item["content"])
        if item.get("tool_calls"):
            tool_calls.extend(item["tool_calls"])

    incomplete = call.incomplete_response(anthropic=True)
    if incomplete is not None:
        return incomplete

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
            gen_before_eos_a,
            stopped_tid_a,
            precomputed_input_digest=input_digest_c,
            vision_spans=vision_spans_c,
        )
    )

    if tc_plan_a is not None:
        post_tc_a = services.policy.tool_choice_governor.postprocess_assistant_output(
            tc_plan_a,
            text="".join(content_parts),
            tool_calls=tool_calls,
            strict=False,
        )
        tool_calls = list(post_tc_a.tool_calls)
        if not tool_calls and finish_reason == "tool_calls":
            finish_reason = "stop"

    blocks: list[dict[str, Any]] = []
    if reason_parts:
        blocks.append(
            services.protocols.thinking_signature_codec.attach_signature_to_block(
                {"type": "thinking", "thinking": sanitize_utf8_text_strict("".join(reason_parts))},
                model_id=services.config.model_id,
                block_index=len(blocks),
            )
        )
    if content_parts:
        blocks.extend(
            services.protocols.anthropic_doc_bridge.parse_assistant_citations(
                sanitize_utf8_text_strict("".join(content_parts)), documents
            )
        )
    if tool_calls and tools:
        tool_calls, _ = services.policy.tool_call_healer.validate_and_heal_batch(tool_calls, tools)
    for tc in tool_calls:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        if not raw_args:
            inp_obj: dict[str, Any] = {}
        else:
            try:
                parsed_inp = json.loads(raw_args)
                inp_obj = parsed_inp if isinstance(parsed_inp, dict) else {"value": parsed_inp}
            except Exception:
                inp_obj = {"_raw_arguments": str(raw_args)}
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                "name": fn.get("name", ""),
                "input": inp_obj,
            }
        )
    stop_reason = (
        "tool_use"
        if finish_reason == "tool_calls"
        else ("max_tokens" if finish_reason == "length" else "end_turn")
    )
    if anth_breakpoints:
        bp_iter = iter(anth_breakpoints)

        def _enc_bp_len(pref_msgs: Sequence[dict[str, Any]], inc_tools: bool) -> int:
            spec_cur = next(bp_iter)
            sub_tools = (raw_tools_a[:spec_cur.tool_prefix_count] if raw_tools_a and inc_tools else None)
            if any(isinstance(m.get("content"), list) for m in pref_msgs):
                bp_toks = _render_and_encode_plan(services,
                    list(pref_msgs), sub_tools, reasoning_effort, venc=venc_a
                )
                return len(bp_toks)
            rendered_bp = render_inkling2_prompt(
                list(pref_msgs), tools=sub_tools, reasoning_effort=reasoning_effort
            )
            return len(services.prompts.tokenizer.encode(rendered_bp, add_special_tokens=False).ids)

        bp_plan = await asyncio.to_thread(
            services.protocols.anthropic_cache_planner.resolve_token_offsets,
            anth_breakpoints,
            encode_prefix_len_fn=_enc_bp_len,
            total_prompt_tokens=prompt_n,
        )
        anth_usage = services.protocols.anthropic_cache_planner.attribute_usage(
            total_prompt_tokens=prompt_n,
            matched_cached_tokens=cached_n_a,
            token_plan=bp_plan,
        ).to_anthropic_usage_dict(comp_n)
    else:
        anth_usage = {"input_tokens": prompt_n, "output_tokens": comp_n}
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": services.config.model_id,
        "content": blocks,
        "stop_reason": "stop_sequence" if matched_stop_a is not None else stop_reason,
        "stop_sequence": matched_stop_a,
        "usage": anth_usage,
    }


def register_messages(app: FastAPI, services: ApiServices) -> None:
    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request):
        auth_err = _check_api_key(request, services.config.api_key)
        if auth_err is not None:
            return auth_err
        body, body_err = await _parse_json_body(request, anthropic=True)
        if body_err is not None or body is None:
            return body_err

        venc_ct = _active_vision_encoder(services)

        def _run_count_sync() -> Any:
            norm_body, _, doc_hint = _preprocess_anthropic_body(services,
                body, include_pdf_images=(venc_ct is not None)
            )
            if doc_hint:
                sys_cur = norm_body.get("system")
                if isinstance(sys_cur, str) and sys_cur:
                    norm_body = {**norm_body, "system": f"{sys_cur}\n\n{doc_hint}"}
                elif isinstance(sys_cur, list):
                    sys_txt = "\n".join(
                        str(b.get("text", ""))
                        for b in sys_cur
                        if isinstance(b, dict) and b.get("type") == "text"
                    )
                    # Validate non-text system blocks identically to count_tokens_planner
                    if any(not isinstance(b, dict) or b.get("type") != "text" or not isinstance(b.get("text"), str) for b in sys_cur):
                        raise ValueError("system must contain only text blocks")
                    norm_body = {
                        **norm_body,
                        "system": f"{sys_txt}\n\n{doc_hint}".strip() if sys_txt else doc_hint,
                    }
                elif sys_cur is None or sys_cur == "":
                    norm_body = {**norm_body, "system": doc_hint}

            def _encode_count(
                msgs_c: list[dict[str, Any]],
                tools_c: Optional[list[dict[str, Any]]],
                effort_c: Optional[str],
            ) -> int:
                eff_tools_c = tools_c
                if norm_body.get("tool_choice") is not None:
                    tc_plan_ct = services.policy.tool_choice_governor.resolve_anthropic_messages(
                        tools_c, norm_body.get("tool_choice")
                    )
                    eff_tools_c = list(tc_plan_ct.effective_tools) if tc_plan_ct.effective_tools else None
                if any(isinstance(m.get("content"), list) for m in msgs_c):
                    toks_mm, _ = _render_multimodal_messages_segment(
                        msgs_c,
                        0,
                        tools=eff_tools_c,
                        reasoning_effort=effort_c,
                        encode_text_fn=lambda s: list(services.prompts.tokenizer.encode(s, add_special_tokens=False).ids),
                        vision_encoder=venc_ct,
                    )
                    return len(toks_mm)
                rendered_c = render_inkling2_prompt(msgs_c, tools=eff_tools_c, reasoning_effort=effort_c)
                return len(services.prompts.tokenizer.encode(rendered_c, add_special_tokens=False).ids)

            return services.protocols.count_tokens_planner.count_tokens(
                norm_body,
                encode_fn=_encode_count,
                max_context=services.config.max_context,
                advertised_context=services.config.advertised_context,
                vision_enabled=(venc_ct is not None),
            )

        try:
            res_c = await asyncio.to_thread(_run_count_sync)
        except (ValueError, TypeError, OverflowError) as exc:
            return _invalid_request(str(exc), anthropic=True)
        return JSONResponse(
            status_code=200,
            content=res_c.to_anthropic_response(),
            headers=res_c.to_extended_headers(),
        )

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        return await handle_generation(services, request, _generate_anthropic, anthropic=True)
