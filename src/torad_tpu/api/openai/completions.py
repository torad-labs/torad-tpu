# cython: annotation_typing=False
"""OpenAI text completions and fill-in-the-middle."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Sequence
from typing import Any, Optional
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from torad_tpu.scheduler.policy.entropy import parse_request_sampling_params
from torad_tpu.api.streaming.backpressure import merge_stream_delta_dicts
from torad_tpu.api.streaming.utf8 import sanitize_utf8_text_strict
from torad_tpu.scheduler.interface import OutputQueue
from torad_tpu.api.middleware.http import _invalid_request
from torad_tpu.api.streaming.response import _GenerationStream
from torad_tpu.api.services import ApiServices
from torad_tpu.api.admission import (
    _await_stream_admission,
    _extract_request_deadline,
    _make_deadline_gate,
    _prefill_budget_error,
    _sampling_submission_args,
    _scheduler_error_response,
    _scheduler_is_alive,
)
from torad_tpu.api.generation import GenerationCall, GenerationResult, handle_generation


def _merge_ready_text(
    services: ApiServices, output: OutputQueue, first: dict[str, Any], carried: list[dict[str, Any] | None],
) -> dict[str, Any]:
    """Only the consumer drains this FIFO. Carry a non-mergeable frame into the next iteration."""
    ready = output.qsize()
    if ready < 2:
        return first
    merged = first
    for _ in range(min(7, ready)):
        if "\n" in (merged.get("content") or ""):
            break
        following = output.get_nowait()
        if following is None or following.get("tool_calls"):
            carried.append(following)
            break
        try:
            merged = merge_stream_delta_dicts(merged, following)
        except ValueError:
            carried.append(following)
            break
        services.counters.sse_coalesces += 1
    return merged


async def _generate_legacy(body_l: dict[str, Any], call: GenerationCall) -> GenerationResult:
    services = call.services
    try:
        deadline_l = _extract_request_deadline(services, call.headers)
        resolved_l = services.protocols.legacy_completions_bridge.resolve_request(
            body_l,
            max_vocab_id=(services.prompts.vocab_size - 1 if services.prompts.vocab_size > 0 else 201_087),
        )
        logit_bias_l = (
            services.policy.logit_bias_compiler.compile(body_l["logit_bias"])
            if body_l.get("logit_bias") is not None
            else None
        )
        parsed_sampling_l = parse_request_sampling_params(
            body_l,
            default_temperature=(
                services.config.default_temperature if resolved_l.temperature is None else resolved_l.temperature
            ),
            default_top_p=(services.config.default_top_p if resolved_l.top_p is None else resolved_l.top_p),
            vocab_size=max(services.prompts.vocab_size, 201_088),
        )
        sampling_args_l = _sampling_submission_args(services, parsed_sampling_l, logit_bias_l)
    except (TypeError, ValueError, OverflowError) as exc:
        return _invalid_request(str(exc))

    if resolved_l.pretokenized_ids is not None:
        if type(resolved_l.pretokenized_ids) is list:
            prompt_tokens_l = resolved_l.pretokenized_ids
        elif len(resolved_l.pretokenized_ids) >= 8192:
            prompt_tokens_l = await asyncio.to_thread(list, resolved_l.pretokenized_ids)
        else:
            prompt_tokens_l = list(resolved_l.pretokenized_ids)
    else:
        prompt_tokens_l = await asyncio.to_thread(
            lambda: list(services.prompts.tokenizer.encode(resolved_l.rendered_prompt_text or "", add_special_tokens=False).ids)
        )
    if not prompt_tokens_l:
        return _invalid_request("prompt encoded to zero tokens")
    if len(prompt_tokens_l) >= services.config.max_context:
        max_prompt_l = max(1, services.config.max_context - 1)
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "type": "exceed_context_size_error",
                    "code": "context_length_exceeded",
                    "n_prompt_tokens": len(prompt_tokens_l),
                    "n_ctx": services.config.max_context,
                    "message": (
                        f"This model's maximum context length is {services.config.max_context} tokens. "
                        f"However, your prompt resulted in {len(prompt_tokens_l)} tokens "
                        f"(prompt is too long: {len(prompt_tokens_l)} tokens > {max_prompt_l} maximum)."
                    ),
                }
            },
        )
    eff_max_tokens_l = min(resolved_l.max_tokens, max(1, services.config.max_context - len(prompt_tokens_l)))
    deadline_err_l = _prefill_budget_error(services, deadline_l)
    if deadline_err_l is not None:
        return deadline_err_l

    temp_l = services.config.default_temperature if resolved_l.temperature is None else resolved_l.temperature
    top_p_l = services.config.default_top_p if resolved_l.top_p is None else resolved_l.top_p

    loop_l = asyncio.get_running_loop()
    limited = call.reserve(len(prompt_tokens_l), eff_max_tokens_l)
    if limited is not None:
        return limited
    deadline_args_l, admitted_fut_l = _make_deadline_gate(services,
        deadline_l, loop_l, wait_on_stream=resolved_l.stream
    )
    raw_req_id_l, out_q_l = call.submit(
        prompt_tokens_l,
        max_tokens=eff_max_tokens_l,
        temperature=temp_l,
        top_p=top_p_l,
        stop_strings=resolved_l.stop_sequences,
        loop=loop_l,
        **sampling_args_l,
        **deadline_args_l,
    )
    cmpl_id_l = f"cmpl-{raw_req_id_l}" if not str(raw_req_id_l).startswith("cmpl-") else str(raw_req_id_l)
    created_l = int(time.time())
    empty_lp_l = (
        services.protocols.legacy_completions_bridge.format_legacy_logprobs([])
        if resolved_l.logprobs_top_k is not None
        else None
    )

    echo_text_l = resolved_l.echo_prefix_text
    decode_l = getattr(services.prompts.tokenizer, "decode", None)
    if resolved_l.echo and resolved_l.pretokenized_ids is not None and callable(decode_l):
        echo_text_l = await asyncio.to_thread(decode_l, list(resolved_l.pretokenized_ids))
    echo_text_l = sanitize_utf8_text_strict(echo_text_l)

    def legacy_logprobs(text: str, initial_offset: int, entries: Sequence[Any] = ()) -> Optional[dict[str, Any]]:
        if empty_lp_l is None:
            return None
        if entries:
            return services.protocols.legacy_completions_bridge.format_legacy_logprobs(
                entries, initial_text_offset=initial_offset,
            )
        if not text:
            return empty_lp_l
        # This scheduler does not carry sampled logprobs. Its tokenizer can
        # identify character spans, but probabilities must remain unknown.
        encoding = services.prompts.tokenizer.encode(text, add_special_tokens=False)
        offsets = getattr(encoding, "offsets", ())
        spans = [(start, end) for start, end in offsets if end > start]
        return {
            "tokens": [text[start:end] for start, end in spans],
            "text_offset": [initial_offset + start for start, _ in spans],
            "token_logprobs": [None] * len(spans),
            "top_logprobs": [None] * len(spans),
        }

    if resolved_l.stream:
        stream_deadline_err_l = await _await_stream_admission(services, call, deadline_l, admitted_fut_l)
        if stream_deadline_err_l is not None:
            return stream_deadline_err_l
        async def _legacy_sse_gen() -> AsyncGenerator[bytes, None]:
            pending_get_l: Optional[asyncio.Task[Any]] = None
            text_offset = len(echo_text_l)
            try:
                if echo_text_l:
                    yield services.protocols.legacy_completions_bridge.format_sse_chunk(
                        request_id=cmpl_id_l,
                        model=services.config.model_id,
                        created=created_l,
                        text_delta=echo_text_l,
                        logprobs_payload=await asyncio.to_thread(legacy_logprobs, echo_text_l, 0),
                    )
                else:
                    yield b": keepalive\n\n"
                seen_first = False
                carried: list[dict[str, Any] | None] = []
                while True:
                    if carried:
                        item_l = carried.pop()
                    else:
                        if pending_get_l is None:
                            pending_get_l = asyncio.ensure_future(services.stream_item(out_q_l, loop_l))
                        done_set_l, _ = await asyncio.wait({pending_get_l}, timeout=services.config.sse_heartbeat_s)
                        if not done_set_l:
                            if not _scheduler_is_alive(services):
                                call.record_error("scheduler_stopped")
                                yield b'data: {"error": {"message": "Scheduler thread stopped unexpectedly"}}\n\n'
                                return
                            yield b": keepalive\n\n"
                            continue
                        item_l = pending_get_l.result()
                        pending_get_l = None
                    if item_l is None or "error" in item_l:
                        err_code_l = (
                            "generation_incomplete"
                            if item_l is None
                            else str(item_l.get("error_code") or "scheduler_error")
                        )
                        call.record_error(err_code_l, item=item_l)
                        err_l = "Generation ended without a terminal result." if item_l is None else item_l["error"]
                        yield f"data: {json.dumps({'error': {'message': err_l}})}\n\n".encode("utf-8")
                        return
                    if empty_lp_l is None and not item_l.get("done") and not item_l.get("tool_calls"):
                        if seen_first:
                            item_l = _merge_ready_text(services, out_q_l, item_l, carried)
                        seen_first = True
                    if item_l.get("done"):
                        fin_l = str(item_l.get("finish_reason") or "stop")
                        p_tok_l = int(item_l.get("prompt_tokens", len(prompt_tokens_l)))
                        c_tok_l = int(item_l.get("cached_tokens", 0))
                        g_tok_l = int(item_l.get("completion_tokens", 0))
                        call.finish(
                            prompt_tokens=p_tok_l,
                            cached_tokens=c_tok_l,
                            completion_tokens=g_tok_l,
                            finish_reason=fin_l,
                            accounting=item_l.get("request_accounting"),
                        )
                        yield services.protocols.legacy_completions_bridge.format_sse_chunk(
                            request_id=cmpl_id_l,
                            model=services.config.model_id,
                            created=created_l,
                            text_delta="",
                            finish_reason=fin_l,
                            logprobs_payload=empty_lp_l,
                            usage={
                                "prompt_tokens": p_tok_l,
                                "completion_tokens": g_tok_l,
                                "total_tokens": p_tok_l + g_tok_l,
                                "prompt_tokens_details": {"cached_tokens": c_tok_l},
                            },
                        )
                        break
                    call.on_chunk()
                    piece_l = sanitize_utf8_text_strict(
                        (item_l.get("reasoning") or "") + (item_l.get("content") or "")
                    )
                    if piece_l:
                        yield services.protocols.legacy_completions_bridge.format_sse_chunk(
                            request_id=cmpl_id_l,
                            model=services.config.model_id,
                            created=created_l,
                            text_delta=piece_l,
                            logprobs_payload=legacy_logprobs(
                                piece_l, text_offset, item_l.get("token_logprobs", ())
                            ),
                        )
                        text_offset += len(piece_l)
                yield b"data: [DONE]\n\n"
            finally:
                if pending_get_l is not None and not pending_get_l.done():
                    pending_get_l.cancel()

        return _GenerationStream(_legacy_sse_gen(), call)

    token_logprobs_l: list[Any] = []
    text_parts_l: list[str] = []
    finish_reason_l = "stop"
    prompt_n_l = len(prompt_tokens_l)
    cached_n_l = 0
    comp_n_l = 0
    while True:
        item_l = await services.stream_item(out_q_l, loop_l)
        if item_l is None:
            break
        if "error" in item_l:
            return _scheduler_error_response(call, item_l)
        if item_l.get("done"):
            finish_reason_l = str(item_l.get("finish_reason") or "stop")
            prompt_n_l = int(item_l.get("prompt_tokens", len(prompt_tokens_l)))
            cached_n_l = int(item_l.get("cached_tokens", 0))
            comp_n_l = int(item_l.get("completion_tokens", 0))
            call.finish(
                prompt_tokens=prompt_n_l,
                cached_tokens=cached_n_l,
                completion_tokens=comp_n_l,
                finish_reason=finish_reason_l,
                accounting=item_l.get("request_accounting"),
            )
            continue
        call.on_chunk()
        token_logprobs_l.extend(item_l.get("token_logprobs") or ())
        if item_l.get("reasoning"):
            text_parts_l.append(item_l["reasoning"])
        if item_l.get("content"):
            text_parts_l.append(item_l["content"])

    incomplete = call.incomplete_response()
    if incomplete is not None:
        return incomplete

    generated_text_l = sanitize_utf8_text_strict("".join(text_parts_l))
    logprobs_l = None
    if empty_lp_l is not None:
        logprobs_l = await asyncio.to_thread(
            legacy_logprobs, generated_text_l, len(echo_text_l), token_logprobs_l,
        )
        if echo_text_l and logprobs_l is not None:
            echo_probs_l = await asyncio.to_thread(legacy_logprobs, echo_text_l, 0)
            if echo_probs_l is not None:
                logprobs_l = {key: echo_probs_l[key] + vals for key, vals in logprobs_l.items()}
    return services.protocols.legacy_completions_bridge.format_completion_response(
        request_id=cmpl_id_l,
        model=services.config.model_id,
        created=created_l,
        text=generated_text_l,
        finish_reason=finish_reason_l,
        prompt_tokens=prompt_n_l,
        completion_tokens=comp_n_l,
        cached_tokens=cached_n_l,
        echo_prefix_text=echo_text_l,
        logprobs_payload=logprobs_l,
    )


def register_completions(app: FastAPI, services: ApiServices) -> None:
    @app.post("/v1/completions")
    async def legacy_completions(request: Request) -> Response:
        return await handle_generation(services, request, _generate_legacy, require_alive=True)
