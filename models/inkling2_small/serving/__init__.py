"""Serving runtime components for Inkling 2 Small on 4-chip TPU v5p (v5p-8).

Uses lazy module-level `__getattr__` (PEP 562) so importing `v3_prefill_and_ici`
to configure `LIBTPU_INIT_ARGS` never eagerly imports `jax` / `libtpu` first.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, ...]] = {
    "models.inkling2_small.serving.kv_session_manager": (
        "DEFAULT_PCIE_GB_S_PER_CHIP",
        "INT4_KV_BYTES_PER_HEAD_TOKEN",
        "INT8_KV_BYTES_PER_HEAD_TOKEN",
        "PAGE_SIZE",
        "ROOT_PREFIX_HASH",
        "SCONV_TAPS",
        "SWA_RING_PAGES",
        "CapacityReport",
        "ConvStateBundle",
        "GlobalPageSnapshot",
        "HostRAMSessionSwapper",
        "KVSession",
        "KVSessionManager",
        "LocalRingSnapshot",
        "OutOfKVMemoryError",
        "PagedKVPool",
        "PoolStats",
        "RadixNode",
        "RadixPrefixCache",
        "SessionStatus",
        "SharedPrefixBatch",
        "SwapMetrics",
        "SwappedSessionRecord",
        "dequantize_kv_int4_np",
        "dequantize_kv_int8_np",
        "estimate_v5p8_291k_capacity",
        "hash_token_block",
        "quantize_kv_int4_np",
        "quantize_kv_int8_np",
    ),
    "models.inkling2_small.serving.tokenizer_adapter": (
        "Inkling2Tokenizer",
        "extract_text_and_tool_calls",
        "format_chat_prompt",
        "parse_tool_calls",
    ),
    "models.inkling2_small.serving.prefix_bundle": (
        "BUNDLE_FORMAT_VERSION",
        "AttachedPrefixBundle",
        "BundleError",
        "BundleIntegrityError",
        "BundleManifest",
        "BundleMismatchError",
        "BundlePin",
        "ChipPrefixState",
        "LoadedPrefixBundle",
        "attach_bundle_to_session_manager",
        "detach_bundle_from_session_manager",
        "estimate_bundle_size_and_load_ms",
        "hash_prefix_token_ids",
        "load_prefix_bundle",
        "save_prefix_bundle",
    ),
    "models.inkling2_small.serving.async_bucketer": (
        "DEFAULT_BATCH_BUCKETS",
        "DEFAULT_CHUNK_BUCKETS",
        "DEFAULT_DRAFT_FEED_BUCKETS",
        "DEFAULT_PAGE_BUCKETS",
        "BucketShapeKey",
        "PendingDraftCatchupError",
        "ResourceLease",
        "ResourceOwner",
        "StepFuture",
        "StepOwnedDispatcher",
        "StepPlan",
        "XLAShapeBucketer",
    ),
    "models.inkling2_small.serving.engine": (
        "ActiveRequest",
        "DecodeBatchInput",
        "DecodeBatchOutput",
        "DecodeBatchRecord",
        "DecodeDispatchMode",
        "EngineConfig",
        "GenerationRequest",
        "Inkling2ServingEngine",
        "LocalMockRunner",
        "ParsedAPIRequest",
        "PrefillChunkOutput",
        "ServingAPIHandler",
        "StepReport",
        "TPUv5pRunner",
        "TPUv5pRunnerConfig",
    ),
    "models.inkling2_small.serving.inkling2_chat_format": (
        "INKLING2_EFFORT_MAP",
        "Inkling2StreamParser",
        "ParsedDelta",
        "render_inkling2_prompt",
    ),
    "models.inkling2_small.serving.live_tpu_v3_runner": (
        "LiveSession",
        "LiveTPUv3Engine",
        "SWA_RING_SIZE",
    ),
    "models.inkling2_small.serving.v3_http_app": (
        "IncrementalTokenizerDecoder",
        "LiveTPUv3Scheduler",
        "build_v3_app",
        "run_v3_gguf_server",
    ),
    "models.inkling2_small.serving.server_cli": (
        "ContinuousBatchingCoordinator",
        "ServerConfig",
        "attach_prefix_bundle_at_boot",
        "build_arg_parser",
        "build_serving_components",
        "create_fastapi_app",
        "parse_server_args",
        "warm_system_prefix_file",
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
