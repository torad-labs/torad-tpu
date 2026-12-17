# cython: annotation_typing=False
"""Anthropic messages, token counts and streaming."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from torad_tpu.api.admission import _await_stream_admission
from torad_tpu.api.anthropic.completion import complete_anthropic, stream_anthropic
from torad_tpu.api.anthropic.turn import (
    _preprocess_anthropic_body,
    admit_anthropic_turn,
    prepare_anthropic_turn,
)
from torad_tpu.api.generation import GenerationCall, GenerationResult, handle_generation
from torad_tpu.api.middleware.http import (
    _check_api_key,
    _invalid_request,
    _parse_json_body,
)
from torad_tpu.api.prompts import _active_vision_encoder
from torad_tpu.api.services import ApiServices
from torad_tpu.cache.transcript.continuity import _render_multimodal_messages_segment
from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt


async def _generate_anthropic(body: dict[str, Any], call: GenerationCall) -> GenerationResult:
    turn = await prepare_anthropic_turn(body, call)
    if isinstance(turn, Response):
        return turn
    admission = await admit_anthropic_turn(call, turn)
    if isinstance(admission, Response):
        return admission
    if not turn.stream:
        return await complete_anthropic(call, turn, admission)
    refusal = await _await_stream_admission(
        call.services, call, turn.deadline, admission.deadline_future, anthropic=True
    )
    if refusal is not None:
        return refusal
    return stream_anthropic(call, turn, admission)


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
                tools_c: list[dict[str, Any]] | None,
                effort_c: str | float | None,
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
    async def anthropic_messages(request: Request) -> Response:
        return await handle_generation(services, request, _generate_anthropic, anthropic=True)
