"""Serving runtime for Inkling 2 Small on 4-chip Cloud TPU v5p-8.

Uses lazy module-level `__getattr__` (PEP 562) so importing `prefill_ici`
to configure `LIBTPU_INIT_ARGS` never eagerly imports `jax` / `libtpu` first.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, ...]] = {
    "models.inkling2_small.serving.chat_format": (
        "INKLING2_EFFORT_MAP",
        "Inkling2StreamParser",
        "ParsedDelta",
        "render_inkling2_prompt",
    ),
    "models.inkling2_small.serving.engine": (
        "LiveSession",
        "LiveTPUv3Engine",
        "SWA_RING_SIZE",
    ),
    "models.inkling2_small.serving.http_app": (
        "IncrementalTokenizerDecoder",
        "LiveTPUv3Scheduler",
        "build_v3_app",
        "run_v3_gguf_server",
    ),
    "models.inkling2_small.serving.cli": (
        "ServerConfig",
        "build_arg_parser",
        "parse_server_args",
    ),
    "models.inkling2_small.serving.prefill_ici": (
        "V5P_PRODUCTION_LIBTPU_FLAGS",
        "ensure_v5p_libtpu_flags",
    ),
    "models.inkling2_small.serving.turn_continuity": (
        "AsyncTurnParker",
        "TurnTranscriptTokenCache",
    ),
    "models.inkling2_small.serving.batched_prefill_driver": (
        "MultiSessionPaddedPrefillBatch",
        "build_multi_session_padded_prefill_batch",
    ),
}

_SYMBOL_TO_MODULE: dict[str, str] = {
    sym: mod for mod, syms in _LAZY_EXPORTS.items() for sym in syms
}

__all__ = sorted(_SYMBOL_TO_MODULE)


def __getattr__(name: str) -> Any:
    mod_name = _SYMBOL_TO_MODULE.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val
