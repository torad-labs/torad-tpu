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
    "models.inkling2_small.serving.prompt_lookup_drafter": (
        "HybridDraftArbiterV3",
        "PLDProposal",
        "PromptLookupIndexV3",
        "TreeVerifyTopologyV3",
        "blend_pld_and_dspark_batch",
        "leviathan_point_mass_verify_numpy",
    ),
    "models.inkling2_small.serving.compact_snapshot_and_autopin": (
        "AutoPinCandidate",
        "AutoSystemPrefixDetectorV3",
        "CompactBoundarySnapshotV3",
        "compress_boundary_snapshot",
        "decompress_boundary_snapshot",
    ),
    "models.inkling2_small.serving.live_preemption": (
        "LivePreemptionCoordinatorV3",
        "PausedDecodeSession",
    ),
    "models.inkling2_small.serving.kv_ab_evaluator": (
        "KVABReportV3",
        "KVModeEvalCell",
        "PasskeyPromptCase",
        "PromotionDecisionV3",
        "build_multi_zone_passkey_prompts",
        "compare_v5p_hbm_kv_modes",
        "evaluate_kv_promotion_gate",
        "format_kv_ab_report_markdown",
        "run_kv_mode_ab_matrix",
    ),
    "models.inkling2_small.serving.nvme_kv_tier": (
        "NVMeKVTierV3",
        "WarmRestartCacheManifestV3",
        "load_warm_restart_manifest",
        "restore_into_tiered_and_prefix_cache",
        "save_warm_restart_manifest",
    ),
    "models.inkling2_small.serving.prefix_fleet_router": (
        "AsyncFleetHealthPollerV3",
        "BoundedLoadConsistentHashRingV3",
        "NoHealthyReplicaError",
        "ReplicaHealthSnapshot",
        "RouteDecision",
        "extract_routing_prefix_key",
    ),
    "models.inkling2_small.serving.radix_subpage_cache": (
        "RadixSubPageMatch",
        "RadixSubPageNode",
        "RadixSubPagePrefixTreeV3",
    ),
    "models.inkling2_small.serving.repo_span_drafter": (
        "SharedRepoSpanCorpusV3",
        "SpanChunkEntry",
        "TenantRepoIndexV3",
    ),
    "models.inkling2_small.serving.slo_telemetry": (
        "DynamicInterleavePacerV3",
        "MultiAgentTraceLoadgenV3",
        "RollingSLORecorderV3",
    ),
    "models.inkling2_small.serving.tree_spec_bridge": (
        "PLDPackedMetaCodecV3",
        "verify_tree_leviathan_jax",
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
