"""Static conformance at production boundaries; no mock engines or device initialization."""

from torad_tpu.api.anthropic.messages import _generate_anthropic
from torad_tpu.api.generation import GenerationHandler
from torad_tpu.api.openai.chat import _generate_chat
from torad_tpu.api.openai.completions import _generate_legacy
from torad_tpu.api.openai.responses import _generate_responses
from torad_tpu.engine.executor import LiveTPUv3Engine
from torad_tpu.engine.interface import Engine
from torad_tpu.engine.sessions.swap import SwapEngine
from torad_tpu.scheduler.interface import Scheduler
from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler


def serving_pair(
    engine: LiveTPUv3Engine, scheduler: AsyncLiveTPUv3Scheduler,
) -> tuple[Engine, SwapEngine, Scheduler]:
    return engine, engine, scheduler


handlers: tuple[GenerationHandler, ...] = (
    _generate_chat, _generate_legacy, _generate_responses, _generate_anthropic,
)
