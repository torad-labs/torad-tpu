# cython: annotation_typing=False
"""OpenAI chat completions and shared offline chat execution."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import Response

from torad_tpu.api.admission import _await_stream_admission
from torad_tpu.api.generation import GenerationCall, GenerationResult, handle_generation
from torad_tpu.api.openai.chat_completion import complete_chat, stream_chat
from torad_tpu.api.openai.chat_turn import admit_chat_turn, prepare_chat_turn
from torad_tpu.api.openai.chat_wire import _build_llama_compat_timings
from torad_tpu.api.services import ApiServices

__all__ = ["_build_llama_compat_timings", "_generate_chat", "register_chat"]


async def _generate_chat(body: dict[str, Any], call: GenerationCall) -> GenerationResult:
    turn = await prepare_chat_turn(body, call)
    if isinstance(turn, Response):
        return turn
    admission = await admit_chat_turn(call, turn)
    if isinstance(admission, Response):
        return admission
    if not turn.stream:
        return await complete_chat(call, turn, admission)
    refusal = await _await_stream_admission(call.services, call, turn.deadline, admission.deadline_future)
    if refusal is not None:
        return refusal
    return stream_chat(call, turn, admission)


def register_chat(app: FastAPI, services: ApiServices) -> None:
    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await handle_generation(services, request, _generate_chat)
