# cython: annotation_typing=False
"""Production 4-chip TPU v5p-8 live inference engine (W4A8 MoE + BlockSpec 291K + Tuned DSpark).

Owns the engine lifecycle around the compiled Inkling 2 Small programs in
`torad_tpu.models.inkling2_small` (`forward`, `dspark`, `decode`): weight placement, KV page
pool and slot state, prefill/decode dispatch and warmup. Session workers consume detached
slices; the prefix cache owns parked turns and the offload tier owns host mirrors.
The programs themselves (exact 48-layer forward, W4A8 MoE, Block Attention Residuals,
ShortConv, 5-layer Tuned DSpark) are model code and never import back from this module.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from contextlib import contextmanager
from threading import RLock
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.typing import DTypeLike
from jax.sharding import PartitionSpec as P

from torad_tpu.cache.offload.tiers import TieredKVManagerV3
from torad_tpu.cache.offload.write_through import AsyncWriteThroughMirrorWorker
from torad_tpu.cache.paging.adaptive import LayerAdaptiveQuestControllerV3
from torad_tpu.cache.paging.budget import AdaptiveQuestBudgetCalibratorV3
from torad_tpu.cache.paging.checksums import KVPageIntegrityScrubberV3
from torad_tpu.cache.paging.chunks import PADDED_PREFILL_BUCKETS
from torad_tpu.cache.paging.fragmentation import IdleKVDefragPlannerV3
from torad_tpu.cache.paging.precision import HybridKVPrecisionRouterV3
from torad_tpu.cache.paging.transfer import (
    H2D_RESTORE_BATCH_PAGES,
    build_batch_restore_dkv_pages_fn,
    build_batch_restore_gkv_pages_fn,
)
from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
from torad_tpu.cache.pressure import UnifiedMemoryPressureGovernorV3
from torad_tpu.config.cache import (
    DEFAULT_GLOBAL_KV_PAGES,
    DEFAULT_IDLE_OFFLOAD_TTL_S,
    DEFAULT_KV_DISK_GB,
    KV_MODE_HYBRID_INT4,
    KV_MODE_INT4,
    KV_MODE_INT8,
    KV_MODES,
    CacheEnvironment,
)
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.config.engine import DEFAULT_MAX_BATCH_SIZE, DEFAULT_MAX_CONTEXT
from torad_tpu.config.speculation import (
    DEFAULT_DRAFT_DEPTH,
    format_batch_draft_depths_spec,
    parse_batch_draft_depths,
    resolve_draft_k_for_batch,
    validate_draft_depth,
)
from torad_tpu.engine.buffers import ResidentLayout
from torad_tpu.engine.canary_probe import _CanaryProbeMixin
from torad_tpu.engine.compilation.coordinator import CompileCoordinator
from torad_tpu.engine.compilation.manifest import (
    ABIEnvironmentSpec,
    WarmupCoverageAuditorV3,
    XLAShapeDescriptor,
    build_expected_serving_shape_matrix,
)
from torad_tpu.engine.compilation.priority import TrafficDrivenWarmupPrioritizerV3
from torad_tpu.engine.compilation.shapes import (
    DECODE_BATCH_BUCKETS,
    PREFILL_LOGITS_MODE,
    PrefillShape,
    WarmupTier,
    build_tiered_warmup_plan,
    decode_batch_buckets,
    prefill_chunk_buckets,
    uses_shared_prefix_program,
)
from torad_tpu.engine.compilation.warmup import (
    WarmupCompiler,
    WarmupResult,
    worker_count,
)
from torad_tpu.engine.decode_runner import _DecodeRunnerMixin
from torad_tpu.engine.interface import Capacity, SessionView
from torad_tpu.engine.prefill_runner import _PrefillRunnerMixin
from torad_tpu.engine.runtime_types import (
    MIRRORED_FREE_PAGE_CUSHION,
    LiveSession,
    _compile_arg,
    _compiled_result,
    _serialize_engine_execution,
)
from torad_tpu.engine.sessions import parking, transfers
from torad_tpu.engine.sessions.affinity import AgentThinkTimePredictorV3
from torad_tpu.engine.sessions.boundary import AsyncBoundarySnapshotter
from torad_tpu.engine.sessions.lifecycle import _SessionLifecycleMixin
from torad_tpu.engine.sessions.shutdown import SessionShutdown
from torad_tpu.engine.sessions.tiering import _SessionTieringMixin
from torad_tpu.engine.speculation.arbitration import MultiSourceDraftArbitratorV3
from torad_tpu.engine.speculation.calibration import DSparkNetSpeedupGuardV3
from torad_tpu.engine.speculation.lookup import HybridDraftArbiterV3
from torad_tpu.engine.speculation.spans import SharedRepoSpanCorpusV3
from torad_tpu.engine.speculation.tuning import OnlineSpecDepthAutotunerV3
from torad_tpu.engine.speculation.verification import AdaptiveVerifyControllerV3
from torad_tpu.kernels.moe.placement import EP4ExpertLoadAnalyzerV3
from torad_tpu.models.inkling2_small.config import HEAD_DIM, HIDDEN_SIZE
from torad_tpu.models.inkling2_small.dspark import (
    _dspark_arrays,
    _DSparkArraysV3,
    _make_dspark_commit_fn,
)
from torad_tpu.models.inkling2_small.loader.device import (
    expert_dimensions,
    prepare_device_weights,
)
from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import (
    Inkling2WeightsV3,
    TunedDSparkWeightsV3,
)
from torad_tpu.models.inkling2_small.programs import (
    FusedDecodeKey,
    InklingPrograms,
    PlainDecodeKey,
)
from torad_tpu.models.inkling2_small.state import (
    DSPARK_SWA_RING_SIZE,
    DSparkSlotKVStateV3,
    GlobalKVPoolV3,
    SessionSlotStatesV3,
)
from torad_tpu.observability.links import ICIStragglerAndJitterMonitorV3

__all__ = [
    "DSparkSlotKVStateV3",
    "GlobalKVPoolV3",
    "H2D_RESTORE_BATCH_PAGES",
    "LiveSession",
    "LiveTPUv3Engine",
    "MIRRORED_FREE_PAGE_CUSHION",
    "SessionSlotStatesV3",
]


class LiveTPUv3Engine(
    _SessionTieringMixin,
    _SessionLifecycleMixin,
    _CanaryProbeMixin,
    _PrefillRunnerMixin,
    _DecodeRunnerMixin,
):
    """Complete live 4-chip TPU `v5p-8` engine for abliterated Inkling 2 Small + Tuned DSpark."""

    PREFILL_CHUNKS: tuple[int, ...] = PADDED_PREFILL_BUCKETS
    BATCH_BUCKETS: tuple[int, ...] = DECODE_BATCH_BUCKETS
    # One full-context table width avoids a fresh compile as a conversation grows.
    PAGE_BUCKETS: tuple[int, ...] = ((DEFAULT_MAX_CONTEXT + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE,)
    supports_stochastic_dspark: bool = True

    _cache_environment = CacheEnvironment(os.environ)

    def __init__(
        self,
        weights: Inkling2WeightsV3,
        *,
        dspark_weights: TunedDSparkWeightsV3 | None = None,
        mesh: Mesh | None = None,
        max_context: int = DEFAULT_MAX_CONTEXT,
        max_slots: int = DEFAULT_MAX_BATCH_SIZE,
        global_kv_pages: int = DEFAULT_GLOBAL_KV_PAGES,
        global_kv_dtype: DTypeLike = jnp.int8,
        global_kv_mode: str | None = None,
        dspark_ctx_len: int = 4096,
        enable_prefix_cache: bool = True,
        prefix_cache_max_snapshots: int = 512,
        prefix_cache_max_snapshot_bytes: int = 32 * 1024**3,
        prefix_snapshot_stride_pages: int = 4,
        enable_turn_parking: bool = True,
        idle_offload_ttl_s: float | None = DEFAULT_IDLE_OFFLOAD_TTL_S,
        host_kv_budget_bytes: int = 0,
        host_warm_ttl_s: float = 14400.0,
        kv_disk_cache_dir: str | None = None,
        kv_disk_budget_bytes: int = int(DEFAULT_KV_DISK_GB * 1024**3),
        ici_wire_mode: str = "bf16",
        enable_adaptive_verify: bool | None = False,
        adaptive_min_survival: float = 0.15,
        async_prefix_snapshots: bool = True,
        async_turn_parking: bool = True,
        shard_post_conv: bool = False,
        draft_depth: int = DEFAULT_DRAFT_DEPTH,
        batch_draft_depths: dict[int, int] | None = None,
        stop_token_ids: Sequence[int] = (),
        quest_top_k_pages: int | None = None,
        quest_min_context_tokens: int | None = None,
        compact_snapshots: bool | None = None,
        hicache_write_through: bool | None = None,
        vision_encoder: Any = None,
    ) -> None:
        self._exec_lock = RLock()
        self.exec_lock_holds_over_250ms: int = 0
        self.exec_lock_max_hold_ms: float = 0.0
        self.exec_lock_last_slow_phase: str = ""
        self._exec_lock_over_by_phase: dict[str, int] = {}
        self.vision_encoder: Any = vision_encoder
        self._numerical_canary_nan_hook: Callable[..., Any] | None = None
        self._numerical_canary_probe_sid: str | None = None
        self.live_nan_events: int = 0
        self.stop_token_ids: tuple[int, ...] = tuple(int(x) for x in stop_token_ids)
        defaults = self._cache_environment
        self.quest_min_context_tokens = (
            defaults.quest_min_context_tokens if quest_min_context_tokens is None else int(quest_min_context_tokens)
        )
        if self.quest_min_context_tokens < 0:
            raise ValueError("quest-min-context-tokens must be >= 0")
        if compact_snapshots is None:
            compact_snapshots = defaults.compact_snapshots
        if hicache_write_through is None:
            hicache_write_through = defaults.hicache_write_through
        self.quest_top_k_pages: int | None = (
            int(quest_top_k_pages) if (quest_top_k_pages is not None and int(quest_top_k_pages) > 0) else None
        )
        self.draft_depth = int(draft_depth)
        validate_draft_depth(self.draft_depth)
        ici_wire_mode_norm = str(ici_wire_mode).strip().lower()
        if bool(shard_post_conv) and ici_wire_mode_norm != "bf16":
            raise ValueError(
                f"Incompatible configuration: shard_post_conv=True requires ici_wire_mode='bf16' "
                f"(got ici_wire_mode={ici_wire_mode!r}); sharded post-conv uses native bf16 "
                f"psum_scatter/all_gather and would silently ignore ici_wire_mode."
            )
        self.ici_wire_mode = ici_wire_mode_norm
        self._init_batch_draft_depths(batch_draft_depths)
        if global_kv_mode is None:
            self.global_kv_mode = KV_MODE_INT4 if jnp.dtype(global_kv_dtype) == jnp.dtype(jnp.int4) else KV_MODE_INT8
        else:
            self.global_kv_mode = str(global_kv_mode).strip().lower()
            if self.global_kv_mode not in KV_MODES:
                raise ValueError(f"Unsupported global_kv_mode={global_kv_mode!r}")
        self.devices = list(jax.devices())
        self.num_chips = len(self.devices)
        self.mesh = mesh or Mesh(np.array(self.devices), axis_names=("tp",))
        self.sharding_tp = NamedSharding(self.mesh, P("tp"))
        self.shard_post_conv = (
            bool(shard_post_conv)
            and (self.num_chips > 1)
            and (HIDDEN_SIZE % self.num_chips == 0)
        )
        self.post_conv_chans = (
            (HIDDEN_SIZE // self.num_chips) if self.shard_post_conv else HIDDEN_SIZE
        )
        weights = prepare_device_weights(weights, self.mesh, post_conv_channels=self.post_conv_chans)
        self.weights = weights
        self.dspark_weights = dspark_weights
        self.num_layers, self.experts_per_chip = expert_dimensions(weights)
        self.num_global_layers = int(weights.glob.w_qgr_i8.shape[1])
        self.num_swa_layers = int(weights.swa.w_qkvgr_i8.shape[1])
        self.v_loc = int(weights.token_embd.shape[1])
        self.max_context = int(max_context)
        self.max_pages_per_seq = (self.max_context + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        # Keep one dynamic full-context bucket matching `max_pages_per_seq` so custom `--max-context`
        # (including 320K physical headroom above 288K) never truncates block tables or adds extra buckets.
        self.PAGE_BUCKETS = (max(1, self.max_pages_per_seq),)
        # Reserve slot 0 & page 0 as dummy sinks OUTSIDE `max_slots` / `global_kv_pages`
        # so the full advertised capacity (`1..max_slots` & `1..global_kv_pages`) is usable!
        self.max_slots = int(max_slots)
        self.slot_table_size = self.max_slots + 1
        self.global_kv_pages = int(global_kv_pages)
        self.page_pool_size = self.global_kv_pages + 1
        is_hyb = self.global_kv_mode == KV_MODE_HYBRID_INT4
        self.dspark_ctx_len = int(dspark_ctx_len)
        self.dspark_swa_len = min(DSPARK_SWA_RING_SIZE, self.dspark_ctx_len)
        # None = auto-enable lossless confidence-trimmed verify for batched decode (b_pad >= 4),
        # keeping B=1..2 free of 7 extra pmax ICI collectives!
        self.enable_adaptive_verify: bool | None = enable_adaptive_verify
        self.adaptive_min_survival = float(adaptive_min_survival)
        self.adaptive_verify_ctrl = AdaptiveVerifyControllerV3()
        self._rng = np.random.default_rng()

        layout = ResidentLayout(
            pages=self.page_pool_size, slots=self.slot_table_size, global_layers=self.num_global_layers,
            swa_layers=self.num_swa_layers, layers=self.num_layers, post_conv_channels=self.post_conv_chans,
            kv_mode=self.global_kv_mode, quest=self.quest_top_k_pages is not None,
            draft_ring=self.dspark_swa_len if dspark_weights is not None else None,
        )
        self.gkv: GlobalKVPoolV3
        self.slots: SessionSlotStatesV3
        self.dkv: DSparkSlotKVStateV3 | None
        self.gkv, self.slots, self.dkv = layout.allocate(self.devices, self.sharding_tp)
        self._dspark_arrs: _DSparkArraysV3 | None = (
            _dspark_arrays(dspark_weights) if dspark_weights is not None else None
        )

        # Full advertised capacity usable (`1..global_kv_pages` & `1..max_slots`; 0 = dummy sink)
        self._free_pages: list[int] = list(range(self.global_kv_pages, 0, -1))
        self._free_slots: list[int] = list(range(self.max_slots, 0, -1))
        self.sessions: dict[str, LiveSession] = {}
        self.peak_resident: int = 0

        # Turn-aware + sub-page + pinned-prefix cache (`TurnAwarePrefixCacheV3` subclasses `V3PagePrefixCache`)
        self.enable_turn_parking = bool(enable_turn_parking and enable_prefix_cache)
        self.idle_offload_ttl_s: float | None = (
            float(idle_offload_ttl_s)
            if (idle_offload_ttl_s is not None and float(idle_offload_ttl_s) > 0.0)
            else None
        )
        self._prefix_snapshot_stride = max(1, int(prefix_snapshot_stride_pages))
        self.think_time_predictor = AgentThinkTimePredictorV3()
        self._write_through_worker: AsyncWriteThroughMirrorWorker | None = None
        self.prefix_cache: TurnAwarePrefixCacheV3 | None = (
            TurnAwarePrefixCacheV3(
                page_size=BLOCKSPEC_PAGE_SIZE,
                max_snapshots=prefix_cache_max_snapshots,
                max_snapshot_bytes=prefix_cache_max_snapshot_bytes,
                park_ttl_s=self.idle_offload_ttl_s,
                compact_snapshots=compact_snapshots,
                think_time_predictor=self.think_time_predictor,
            )
            if enable_prefix_cache
            else None
        )
        # Optional Tier-2 Host DDR5 KV pool with configurable auto-offload TTL (e.g. 30 min idle -> Host RAM)
        tier_kv_dtype = "int4" if self.global_kv_mode in ("int4", "hybrid_int4") else "int8"
        tier_fwht_rotated = self.global_kv_mode in ("int4", "hybrid_int4", "k8v4_for")
        self.kv_disk_cache_dir: str | None = (
            str(kv_disk_cache_dir).strip() if (kv_disk_cache_dir and str(kv_disk_cache_dir).strip()) else None
        )
        self.tiered_kv: TieredKVManagerV3 | None = None
        if enable_prefix_cache and (int(host_kv_budget_bytes) > 0 or self.kv_disk_cache_dir is not None):
            hot_ttl = self.idle_offload_ttl_s
            sweep_iv = min(15.0, max(1.0, (hot_ttl or host_warm_ttl_s) / 4.0))
            eff_host_bytes = max(int(host_kv_budget_bytes), 64 * 1024**2)
            self.tiered_kv = TieredKVManagerV3(
                num_chips=self.num_chips,
                page_size=BLOCKSPEC_PAGE_SIZE,
                num_layers=self.num_global_layers,
                num_kv_heads=2,
                head_dim=HEAD_DIM,
                kv_dtype=tier_kv_dtype,
                kv_mode=self.global_kv_mode,
                fwht_rotated=tier_fwht_rotated,
                max_hbm_pages=max(1, self.global_kv_pages),
                max_host_bytes=eff_host_bytes,
                ttl_hot_s=hot_ttl,
                ttl_warm_s=max(hot_ttl or 0.0, float(host_warm_ttl_s)),
                auto_sweep_interval_s=sweep_iv,
                mesh=self.mesh,
                nvme_cache_dir=self.kv_disk_cache_dir,
                max_nvme_bytes=max(1, int(kv_disk_budget_bytes)),
                include_dspark_global=(dspark_weights is not None),
            )

        self._programs = InklingPrograms(
            self.mesh, self.weights, self.dspark_weights,
            num_layers=self.num_layers, experts_per_chip=self.experts_per_chip,
            ici_wire_mode=self.ici_wire_mode, stop_token_ids=self.stop_token_ids,
            quest_top_k_pages=self.quest_top_k_pages, quest_min_context_tokens=self.quest_min_context_tokens,
        )
        # CompileCoordinator shares the lowering and caches only the resulting executable.
        self._prefill_compiled: dict[tuple[Any, ...], Callable] = {}
        self._prefill_commit_compiled: dict[tuple[Any, ...], Callable] = {}
        self._plain_decode_compiled: dict[tuple[Any, ...], Callable] = {}
        self._fused_dspark_compiled: dict[tuple[Any, ...], Callable] = {}
        self._sharding_rep = NamedSharding(self.mesh, P())
        w_init = self.weights
        self._w_common = (
            w_init.token_embd, w_init.token_embd_norm, w_init.output_res_query, w_init.output_norm,
            w_init.lm_head_i8, w_init.lm_head_sc,
            w_init.swa, w_init.glob, w_init.moe,
        )
        self._dspark_commit_fn = (
            _make_dspark_commit_fn(self.mesh, rope_freq_base=dspark_weights.rope_freq_base)
            if dspark_weights is not None
            else None
        )

        # Record sharding/shape before serving starts. Background lowering must never
        # inspect a cache buffer while the scheduler may be donating it.
        self._compile_state = jax.tree.map(
            _compile_arg, (self._w_common, self.gkv, self.slots, self._dspark_arrs, self.dkv)
        )

        # Zero-copy donated slot reset / fused boundary extract / restore helpers + async D2H snapshotter
        self._reset_slot_fn = transfers.build_reset_slot_fn(self.mesh)
        self._reset_gkv_near_slot_fn = (
            transfers.build_reset_gkv_near_slot_fn(self.mesh) if is_hyb else None
        )
        self._reset_dkv_slot_fn = transfers.build_reset_dkv_slot_fn(self.mesh) if self.dkv is not None else None
        self._restore_slot_fn = transfers.build_restore_slot_fn(self.mesh)
        self._extract_gkv_near_slot_fn = (
            transfers.build_extract_gkv_near_slot_fn(self.mesh) if is_hyb else None
        )
        self._restore_gkv_near_slot_fn = (
            transfers.build_restore_gkv_near_slot_fn(self.mesh) if is_hyb else None
        )
        self._restore_dkv_slot_fn = transfers.build_restore_dkv_slot_fn(self.mesh) if self.dkv is not None else None
        self._fused_restore_boundary_fn = (
            transfers.build_fused_restore_boundary_fn(self.mesh) if self.dkv is not None else None
        )
        self._extract_gkv_page_fn = transfers.build_extract_gkv_page_fn(self.mesh)
        self._restore_gkv_page_fn = transfers.build_restore_gkv_page_fn(self.mesh)
        self._extract_dkv_page_fn = transfers.build_extract_dkv_page_fn(self.mesh) if self.dkv is not None else None
        self._restore_dkv_page_fn = transfers.build_restore_dkv_page_fn(self.mesh) if self.dkv is not None else None
        self._reset_quest_page_fn = (
            transfers.build_reset_quest_page_fn(self.mesh) if self.quest_top_k_pages is not None else None
        )
        self._batch_restore_gkv_pages_fn = build_batch_restore_gkv_pages_fn(self.mesh)
        self._batch_restore_dkv_pages_fn = (
            build_batch_restore_dkv_pages_fn(self.mesh) if self.dkv is not None else None
        )
        self._fused_extract_boundary_fn = transfers.build_extract_slot_boundary_tuple_fn(self.mesh)
        self._hybrid_extract_boundary_fn = (
            transfers.build_hybrid_extract_slot_boundary_tuple_fn(self.mesh) if is_hyb else None
        )
        _snap_extract_fn = (
            (lambda s, d, sid: self._hybrid_extract_boundary_fn(s, d, sid, gkv=self.gkv))
            if self._hybrid_extract_boundary_fn is not None
            else self._fused_extract_boundary_fn
        )
        self._snap_extract_fn = _snap_extract_fn
        self._async_snapshotter: AsyncBoundarySnapshotter | None = (
            AsyncBoundarySnapshotter(
                self.prefix_cache,
                mesh=self.mesh,
                extract_fn=_snap_extract_fn,
            )
            if (self.prefix_cache is not None and async_prefix_snapshots)
            else None
        )
        if self.tiered_kv is not None and hicache_write_through:
            self._write_through_worker = AsyncWriteThroughMirrorWorker(
                self.tiered_kv,
                store_host_mirror_fn=self._store_host_mirror,
                prefix_cache=self.prefix_cache,
                max_pending=defaults.mirror_queue_depth,
            )

        self._async_turn_parker: parking.AsyncTurnParker | None = None
        if self.prefix_cache is not None:
            committer = self._turn_committer()
            if committer.mirrors is not None:
                self.prefix_cache.set_on_snapshot_attached(committer.mirrors.attach_snapshot)
            if self.enable_turn_parking and async_turn_parking:
                self._async_turn_parker = parking.AsyncTurnParker(
                    committer, on_error_release_pages_fn=self.prefix_cache.release_pages,
                )
        self.session_shutdown = SessionShutdown(
            parker=self._async_turn_parker, snapshots=self._async_snapshotter,
            mirror=self._write_through_worker, storage=self.tiered_kv,
        )

        # Live telemetry & Prompt-Lookup Drafter (PLD) state
        self.total_prefill_tokens = 0
        self.total_decode_tokens = 0
        self.dspark_steps = 0
        self.dspark_accepted_total = 0
        self._pld_arbiter = HybridDraftArbiterV3()
        self.repo_span_corpus = SharedRepoSpanCorpusV3()
        self.adaptive_quest_ctrl = LayerAdaptiveQuestControllerV3(
            base_top_k_pages=(self.quest_top_k_pages or 16)
        )
        self.spec_autotuner = OnlineSpecDepthAutotunerV3()
        self.memory_governor = UnifiedMemoryPressureGovernorV3(
            base_max_batch_size=max(2, self.max_slots)
        )
        if hasattr(self.memory_governor, "attach_sample_provider"):
            self.memory_governor.attach_sample_provider(self._build_memory_telemetry_sample)
        _flags_sha = hashlib.sha256(
            os.environ.get("LIBTPU_INIT_ARGS", "").strip().encode("utf-8")
        ).hexdigest()
        _bdd_spec = (
            format_batch_draft_depths_spec(self._batch_draft_depths)
            if dspark_weights is not None and self.draft_depth > 0
            else ""
        )
        self.abi_spec = ABIEnvironmentSpec(
            jax_version=str(getattr(jax, "__version__", "unknown")),
            num_chips=self.num_chips,
            global_kv_mode=self.global_kv_mode,
            ici_wire_mode=self.ici_wire_mode,
            shard_post_conv=self.shard_post_conv,
            draft_depth=(self.draft_depth if dspark_weights is not None else 0),
            max_pages_per_seq=self.max_pages_per_seq,
            libtpu_flags_sha256=_flags_sha,
            batch_draft_depths_spec=_bdd_spec,
            has_vision=(self.vision_encoder is not None),
        )
        _exp_shapes = build_expected_serving_shape_matrix(
            self.abi_spec,
            prefill_chunks=self.PREFILL_CHUNKS,
            batch_buckets=decode_batch_buckets(self.max_slots, self.BATCH_BUCKETS),
        )
        self.warmup_auditor = WarmupCoverageAuditorV3(self.abi_spec, expected_shapes=_exp_shapes)
        self._compiler = CompileCoordinator(self.warmup_auditor)
        self.warmup_prioritizer = TrafficDrivenWarmupPrioritizerV3()
        self.dspark_speedup_guard = DSparkNetSpeedupGuardV3()
        self.kv_defrag_planner = IdleKVDefragPlannerV3()
        self.kv_page_scrubber = KVPageIntegrityScrubberV3()
        self.moe_load_analyzer = EP4ExpertLoadAnalyzerV3(
            num_layers=self.num_layers,
            num_chips=self.num_chips,
        )
        self.ici_straggler_monitor = ICIStragglerAndJitterMonitorV3(num_chips=self.num_chips)
        self.draft_arbitrator = MultiSourceDraftArbitratorV3(
            max_draft_depth=max(1, int(self.draft_depth or 7))
        )
        self.quest_budget_calibrator = AdaptiveQuestBudgetCalibratorV3()
        self.kv_precision_router = HybridKVPrecisionRouterV3()
        self.pld_proposals_total = 0
        self.pld_tokens_proposed = 0
        self.pld_tokens_accepted = 0
        self.repo_span_hits = 0
        self.grammar_proposals_total = 0
        self.grammar_tokens_proposed = 0
        self.grammar_tokens_accepted = 0

        m_stats = (self.devices[0].memory_stats() if self.devices else None) or {}
        m_gib = m_stats.get("bytes_in_use", 0) / 1024**3
        m_lim = m_stats.get("bytes_limit", 0) / 1024**3
        self._cached_chip0_hbm_gib: float = float(m_gib)
        self._cached_chip0_hbm_ts: float = time.monotonic()
        print(
            f"[live_v3] Initialized {self.num_chips}-chip TPU engine ({self.num_layers}L, max_ctx={self.max_context:,}, "
            f"max_slots={self.max_slots}, global_pages={self.global_kv_pages}, kv_mode={self.global_kv_mode}, "
            f"post_conv_ch={self.post_conv_chans}, dspark={dspark_weights is not None}, "
            f"prefix_cache={self.prefix_cache is not None}, ici_wire={self.ici_wire_mode}, "
            f"chip0_HBM={m_gib:.2f}/{m_lim:.2f} GiB)",
            flush=True,
        )

    @contextmanager
    def _hold_exec_lock(self, phase: str):
        """Hold `_exec_lock` and measure outermost hold time; warn + count holds over 250 ms."""
        slow_ms: float | None = None
        phase_key = phase or "unknown"
        try:
            with self._exec_lock:
                depth = int(getattr(self, "_exec_lock_depth", 0))
                self._exec_lock_depth = depth + 1
                if depth > 0:
                    try:
                        yield
                    finally:
                        self._exec_lock_depth = depth
                    return
                self._exec_lock_released_s = 0.0
                t0 = time.perf_counter()
                try:
                    yield
                finally:
                    self._exec_lock_depth = 0
                    released_s = float(getattr(self, "_exec_lock_released_s", 0.0) or 0.0)
                    self._exec_lock_released_s = 0.0
                    held_ms = max(0.0, (time.perf_counter() - t0 - released_s) * 1000.0)
                    if held_ms > getattr(self, "exec_lock_max_hold_ms", 0.0):
                        self.exec_lock_max_hold_ms = held_ms
                    if held_ms > 250.0:
                        slow_ms = held_ms
                        self.exec_lock_holds_over_250ms = getattr(self, "exec_lock_holds_over_250ms", 0) + 1
                        counts = getattr(self, "_exec_lock_over_by_phase", None)
                        if not isinstance(counts, dict):
                            counts = self._exec_lock_over_by_phase = {}
                        if len(counts) < 64 or phase_key in counts:
                            counts[phase_key] = counts.get(phase_key, 0) + 1
                        self.exec_lock_last_slow_phase = phase_key
        finally:
            if slow_ms is not None:
                print(
                    f"[torad-tpu-lock] phase={phase_key} held_ms={slow_ms:.1f}",
                    file=sys.stderr,
                    flush=True,
                )

    @contextmanager
    def _exec_lock_released(self):
        """Release `_exec_lock` across any re-entrant depth for bounded waits, then re-acquire."""
        depth = max(1, int(getattr(self, "_exec_lock_depth", 1) or 1))
        self._exec_lock_depth = 0
        for _ in range(depth):
            self._exec_lock.release()
        t_rel = time.perf_counter()
        try:
            yield
        finally:
            rel_dt = max(0.0, time.perf_counter() - t_rel)
            for _ in range(depth):
                self._exec_lock.acquire()
            self._exec_lock_depth = depth
            self._exec_lock_released_s = float(getattr(self, "_exec_lock_released_s", 0.0) or 0.0) + rel_dt

    def exec_lock_stats(self) -> dict[str, Any]:
        return {
            "lock_holds_over_250ms": getattr(self, "exec_lock_holds_over_250ms", 0),
            "max_lock_hold_ms": round(getattr(self, "exec_lock_max_hold_ms", 0.0), 3),
            "last_slow_lock_phase": getattr(self, "exec_lock_last_slow_phase", ""),
            "lock_holds_over_250ms_by_phase": dict(getattr(self, "_exec_lock_over_by_phase", {})),
        }

    def _init_batch_draft_depths(self, batch_draft_depths: dict[int, int] | None = None) -> None:
        max_k = max(0, int(getattr(self, "draft_depth", 7) or 0))
        self._batch_draft_depths: dict[int, int] = parse_batch_draft_depths(
            batch_draft_depths, max_draft_depth=max_k
        )
        self._dspark_bucket_telemetry: dict[int, dict[str, float | int]] = {}

    def draft_k_for_batch(self, batch_size: int) -> int:
        """Return speculative `draft_k` for padded batch bucket `batch_size` (`0` without DSpark)."""
        if getattr(self, "dspark_weights", None) is None:
            return 0
        max_k = int(getattr(self, "draft_depth", 0) or 0)
        if max_k <= 0:
            return 0
        table = getattr(self, "_batch_draft_depths", None)
        return resolve_draft_k_for_batch(
            batch_size, max_draft_depth=max_k, batch_draft_depths=table
        )

    def verify_q_for_batch(self, batch_size: int) -> int:
        """Return target verify width `draft_k_for_batch(batch_size) + 1` (`1` without DSpark)."""
        dk = self.draft_k_for_batch(batch_size)
        return (dk + 1) if (getattr(self, "dspark_weights", None) is not None and dk > 0) else 1

    def _record_dspark_bucket_step(
        self,
        b_pad: int,
        draft_k: int,
        emitted_tokens: Sequence[Sequence[int]],
        *,
        step_ms: float | None = None,
    ) -> None:
        telem = getattr(self, "_dspark_bucket_telemetry", None)
        if telem is None:
            telem = {}
            self._dspark_bucket_telemetry = telem
        live = [toks for toks in emitted_tokens if toks]
        n_rows = max(1, len(live))
        acc = sum(max(0, len(toks) - 1) for toks in live)
        em = sum(len(toks) for toks in live)
        rec = telem.get(int(b_pad))
        if rec is None:
            rec = {
                "draft_k": int(draft_k),
                "steps": 0,
                "rows": 0,
                "accepted_tokens": 0,
                "emitted_tokens": 0,
                "total_step_ms": 0.0,
            }
            telem[int(b_pad)] = rec
        rec["draft_k"] = int(draft_k)
        rec["steps"] = int(rec["steps"]) + 1
        rec["rows"] = int(rec["rows"]) + n_rows
        # One count per actual occupancy, independent of padding and suppressed lookahead.
        occupancy = f"occupied_{len(live)}"
        rec[occupancy] = int(rec.get(occupancy, 0)) + 1
        rec["accepted_tokens"] = int(rec["accepted_tokens"]) + int(acc)
        rec["emitted_tokens"] = int(rec["emitted_tokens"]) + int(em)
        if step_ms is not None:
            rec["total_step_ms"] = float(rec["total_step_ms"]) + float(step_ms)

    def dspark_bucket_stats(self) -> dict[str, dict[str, Any]]:
        """Expose per-batch-bucket DSpark acceptance, emitted tokens, and step latency."""
        telem = getattr(self, "_dspark_bucket_telemetry", None) or {}
        out: dict[str, dict[str, Any]] = {}
        for b_pad in sorted(telem):
            rec = telem[b_pad]
            steps = max(1, int(rec["steps"]))
            rows = max(1, int(rec["rows"]))
            acc = int(rec["accepted_tokens"])
            em = int(rec["emitted_tokens"])
            tot_ms = float(rec["total_step_ms"])
            out[str(b_pad)] = {
                "draft_k": int(rec["draft_k"]),
                "occupied_rows": {
                    key.removeprefix("occupied_"): int(value)
                    for key, value in rec.copy().items() if key.startswith("occupied_")
                },
                "steps": int(rec["steps"]),
                "accepted_tokens": acc,
                "emitted_tokens": em,
                "mean_accepted": round(acc / rows, 4),
                "mean_emitted": round(em / rows, 4),
                "mean_step_ms": round(tot_ms / steps, 3),
            }
        return out

    def cached_chip0_hbm_gib(self) -> float:
        """Return lock-free cached chip-0 HBM GiB without calling `devices[0].memory_stats()`."""
        return round(float(getattr(self, "_cached_chip0_hbm_gib", 0.0)), 4)

    def maybe_refresh_cached_hbm(self, *, min_interval_s: float = 2.0) -> float:
        """Refresh cached chip-0 HBM telemetry off the HTTP event loop at most every `min_interval_s`."""
        now = time.monotonic()
        last = float(getattr(self, "_cached_chip0_hbm_ts", 0.0))
        if now - last < float(min_interval_s):
            return self.cached_chip0_hbm_gib()
        self._cached_chip0_hbm_ts = now
        devs = getattr(self, "devices", None)
        if devs:
            m_fn = getattr(devs[0], "memory_stats", None)
            if callable(m_fn):
                try:
                    st = m_fn() or {}
                    if "bytes_in_use" in st:
                        self._cached_chip0_hbm_gib = float(st["bytes_in_use"]) / (1024**3)
                except Exception:
                    pass
        return self.cached_chip0_hbm_gib()


    def _choose_page_bucket(
        self, sessions: Sequence[SessionView | None], *, override_pages: int | None = None
    ) -> int:
        """Pick smallest clamped page bucket >= active page count (min `min(4, max_pages_per_seq)`)."""
        if override_pages is not None:
            need = max(int(override_pages), 1)
        else:
            need = max((len(s.page_table) for s in sessions if s is not None), default=1)
            need = max(need, 1)
        for pb in self.PAGE_BUCKETS:
            pb_c = min(pb, self.max_pages_per_seq)
            if pb_c >= need:
                return pb_c
        return self.max_pages_per_seq

    @_serialize_engine_execution
    def drain_async_reclaims(self) -> int:
        """Take back slots and pages the async parker and cache released; return how many."""
        returned = 0
        if self._async_turn_parker is not None:
            freed_slots, freed_pages = self._async_turn_parker.drain_reclaimed()
            if freed_slots:
                self._free_slots.extend(freed_slots)
                returned += len(freed_slots)
            if freed_pages:
                self._free_pages.extend(freed_pages)
                returned += len(freed_pages)
            hashes = self._async_turn_parker.drain_reclaimed_hashes()
            if hashes and self.prefix_cache is not None:
                self.prefix_cache.release_pages(hashes)
                returned += len(hashes)
        if isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
            z_rec = self.prefix_cache.drain_reclaimed_pages()
            if z_rec:
                self._free_pages.extend(z_rec)
                returned += len(z_rec)
        return returned

    def wait_until_idle(self) -> None:
        """Block until every program already dispatched (including DSpark KV commits) has finished on device."""
        targets = (self.gkv, self.slots, self.dkv) if self.dkv is not None else (self.gkv, self.slots)
        jax.block_until_ready(targets)

    @property
    def compiling(self) -> bool:
        return self._compiler.busy

    def capacity(self) -> Capacity:
        """Read counters only. Never synchronize the accelerator from HTTP."""
        return Capacity(
            # Parked sessions have released their logical slots even while the
            # scheduler sleeps. The next submission drains physical reclaims.
            free_slots=max(0, self.max_slots - len(self.sessions)),
            free_pages=len(self._free_pages),
            total_pages=self.global_kv_pages,
            evictable_pages=self.prefix_cache.evictable_page_count if self.prefix_cache is not None else 0,
        )

    @property
    def free_unpinned_page_count(self) -> int:
        return len(self._free_pages)

    @property
    def async_snapshots(self) -> bool:
        return self._async_snapshotter is not None

    @property
    def has_pending_snapshots(self) -> bool:
        return self._async_snapshotter is not None and self._async_snapshotter.pending_count > 0

    def snapshot_pending(self, page_hash: bytes) -> bool:
        return self._async_snapshotter is not None and self._async_snapshotter.is_hash_pending(page_hash)

    def cache_progress(self) -> tuple[int, int]:
        """Completion counters wake requests waiting for prefix snapshots or parked turns."""
        return (
            self._async_snapshotter.completed_seq if self._async_snapshotter is not None else 0,
            self._async_turn_parker.completed_seq if self._async_turn_parker is not None else 0,
        )

    def session_transaction(self):
        """Keep capture and restore atomic with respect to device dispatch."""
        return self._exec_lock

    def release_duplicate_page(self, page: int) -> None:
        self._free_pages.append(page)

    def close(self, *, timeout: float = 5.0) -> None:
        """Wait up to one shared deadline for orderly producer and storage shutdown."""
        self.session_shutdown.close(timeout)

    @property
    def free_slot_count(self) -> int:
        self.drain_async_reclaims()
        pending_slots = self._async_turn_parker.pending_count if self._async_turn_parker is not None else 0
        return len(self._free_slots) + pending_slots

    @property
    def free_page_count(self) -> int:
        self.drain_async_reclaims()
        evictable = self.prefix_cache.evictable_page_count if self.prefix_cache is not None else 0
        return len(self._free_pages) + evictable

    def prefix_cache_stats(self, *, flush: bool = False) -> dict[str, Any]:
        if self.prefix_cache is None:
            return {"enabled": False}
        if flush:
            self.flush_prefix_snapshots()
        out = dict(self.prefix_cache.stats())
        out["enabled"] = True
        if self._async_snapshotter is not None:
            out["async_snapshotter"] = self._async_snapshotter.stats()
        if self._async_turn_parker is not None:
            out["async_turn_parker"] = self._async_turn_parker.stats()
        if self.tiered_kv is not None:
            out["tiered_kv"] = self.tiered_kv.stats()
        wt = getattr(self, "_write_through_worker", None)
        if wt is not None:
            out["hicache_write_through"] = wt.stats()
        ttp = getattr(self, "think_time_predictor", None)
        if ttp is not None:
            out["think_time_predictor"] = ttp.stats()
        return out


    def _build_bt_array(
        self, sessions: list[LiveSession | None], max_p: int, *, limit_pages: int | None = None
    ) -> np.ndarray:
        bt = np.zeros((len(sessions), max_p), dtype=np.int32)
        cap = min(max_p, int(limit_pages)) if limit_pages is not None else max_p
        for i, s in enumerate(sessions):
            if s is not None and s.page_table:
                n = min(len(s.page_table), cap)
                bt[i, :n] = s.page_table[:n]
        return bt

    @staticmethod
    def _sample_from_topk(
        top_vals: np.ndarray,
        top_ids: np.ndarray,
        greedy_id: int,
        temperature: float = 0.0,
        top_p: float = 0.95,
        rng: np.random.Generator | None = None,
    ) -> int:
        if temperature <= 1e-5:
            return int(greedy_id)
        vals = np.asarray(top_vals, dtype=np.float64).reshape(-1) / float(temperature)
        ids_flat = np.asarray(top_ids, dtype=np.int64).reshape(-1)
        vals -= np.max(vals)
        probs = np.exp(vals)
        probs /= np.sum(probs)
        order = np.argsort(-probs)
        probs_s = probs[order]
        ids_s = ids_flat[order]
        if top_p < 1.0:
            cdf = np.cumsum(probs_s)
            cut = int(np.searchsorted(cdf, top_p)) + 1
            probs_s = probs_s[:cut]
            ids_s = ids_s[:cut]
            probs_s /= np.sum(probs_s)
        g = rng or np.random.default_rng()
        return int(g.choice(ids_s, p=probs_s))

    def quiesce_compiles_for_cache_snapshot(self, timeout_s: float | None = None):
        """Yield whether it is safe for the snapshot reader to copy the XLA cache.

        By default a reader waits for the warmup wave in progress, never for live dispatch.
        """
        return self._compiler.quiesce(timeout_s)

    def _prefill_program(self, key, args, executor=None):
        if executor is None:
            compiled = self._compiler.live_cached(self._prefill_compiled, key)
            if compiled is not None:
                return compiled, False
        has_vis = len(key) > 6 and key[6] == "vision"

        def get_fn():
            return self._programs.prefill(*key[:5], use_padded_prefill=key[5], has_vision=has_vis)

        if executor is None and jax.config.jax_disable_jit:
            return get_fn(), False
        shape_desc = XLAShapeDescriptor(
            program_kind="prefill",
            batch_bucket=max(1, int(key[1])),
            q_len=max(1, int(key[2])),
            page_bucket=max(0, int(key[3])),
            logits_mode=str(key[4]),
            use_padded_prefill=bool(key[5]),
            has_vision=bool(has_vis),
        )
        return self._compiler.compile_once(
            self._prefill_compiled, key, lambda: get_fn().lower(*args), executor, shape_desc=shape_desc,
        )

    def uses_adaptive_verify(self) -> bool:
        # Off unless explicitly enabled, at every batch size (matching llama.cpp p_min=0): at
        # T=1.0, `conf7 = 1/Z = max_v q(v)` tracks entropy rather than Leviathan P(accept) and
        # forcibly trims valid draft tokens on multi-session batches (`b_pad >= 4`).
        return bool(self.enable_adaptive_verify)

    def _decode_key(
        self, batch: int, pages: int, mode: str, *, plain: bool, has_dspark: bool,
    ) -> PlainDecodeKey | FusedDecodeKey:
        """Warmup, dispatch and bucket selection must agree on the actual verification width."""
        shared = uses_shared_prefix_program(batch)
        if plain:
            return PlainDecodeKey(batch, pages, mode, shared, has_dspark)
        return FusedDecodeKey(batch, pages, mode, self.uses_adaptive_verify(), shared, self.draft_k_for_batch(batch))

    def _decode_program(self, *, plain, batch, pages, mode, has_dspark, args, executor=None):
        cache = self._plain_decode_compiled if plain else self._fused_dspark_compiled
        key = self._decode_key(batch, pages, mode, plain=plain, has_dspark=has_dspark)
        if executor is None:
            compiled = self._compiler.live_cached(cache, key)
            if compiled is not None:
                return compiled, False
            if jax.config.jax_disable_jit:
                return self._programs.decode(key), False
        if isinstance(key, FusedDecodeKey):
            width, adaptive = key.depth + 1, key.adaptive
        else:
            width, adaptive = 1, False
        shape_desc = XLAShapeDescriptor(
            program_kind="plain_decode" if plain else "dspark_decode",
            batch_bucket=batch, q_len=width, page_bucket=pages,
            stochastic_mode=mode, adaptive_verify=adaptive,
            shared_prefix=key.shared,
        )
        return self._compiler.compile_once(
            cache, key, lambda: self._programs.decode(key).lower(*args), executor, shape_desc=shape_desc,
        )

    def _put_replicated(self, *args):
        return jax.device_put(args, self._sharding_rep)

    def _prefill_commit_program(self, batch, q_len, args, executor=None):
        ckey = (batch, q_len)
        commit_cache = getattr(self, "_prefill_commit_compiled", None)
        if commit_cache is None:
            commit_cache = {}
            self._prefill_commit_compiled = commit_cache
        if executor is None:
            compiled = self._compiler.live_cached(commit_cache, ckey)
            if compiled is not None:
                return compiled, False
        if executor is None and jax.config.jax_disable_jit:
            return self._dspark_commit_fn, False
        shape_desc = XLAShapeDescriptor(
            program_kind="prefill_commit",
            batch_bucket=max(1, int(batch)),
            q_len=max(1, int(q_len)),
            page_bucket=0,
            logits_mode="none",
        )
        return self._compiler.compile_once(
            commit_cache, ckey,
            lambda: self._dspark_commit_fn.lower(*args), executor, shape_desc=shape_desc,
        )

    def _commit_bool_pair_replicated(self, commit_global: bool, commit_local: bool) -> tuple[Any, Any]:
        key = (bool(commit_global), bool(commit_local))
        cache = getattr(self, "_commit_bool_rep_cache", None)
        if cache is None:
            cache = {}
            self._commit_bool_rep_cache = cache
        pair = cache.get(key)
        if pair is None:
            pair = self._put_replicated(
                np.asarray(key[0], dtype=np.bool_),
                np.asarray(key[1], dtype=np.bool_),
            )
            cache[key] = pair
        return pair

    def _commit_prefill_taps(
        self,
        taps,
        positions,
        slot_ids,
        valid_mask,
        write_phys,
        write_offs,
        *,
        commit_global: bool = True,
        commit_local: bool = True,
        replicated_meta: tuple[Any, Any, Any, Any] | None = None,
        replicated_valid_mask: Any = None,
    ):
        cg_dev, cl_dev = self._commit_bool_pair_replicated(commit_global, commit_local)
        if replicated_meta is not None:
            pos_dev, sids_dev, wphys_dev, woffs_dev = replicated_meta
            vm_dev = (
                replicated_valid_mask
                if replicated_valid_mask is not None
                else self._put_replicated(np.asarray(valid_mask, dtype=np.bool_))[0]
            )
            metadata = (pos_dev, sids_dev, vm_dev, wphys_dev, woffs_dev, cg_dev, cl_dev)
        else:
            metadata = (
                *self._put_replicated(
                    np.asarray(positions, dtype=np.int32),
                    np.asarray(slot_ids, dtype=np.int32),
                    np.asarray(valid_mask, dtype=np.bool_),
                    np.asarray(write_phys, dtype=np.int32),
                    np.asarray(write_offs, dtype=np.int32),
                ),
                cg_dev,
                cl_dev,
            )
        args = (self._dspark_arrs, self.dkv, taps, *metadata)
        program, _ = self._prefill_commit_program(positions.shape[0], positions.shape[1], args)
        self.dkv = _compiled_result(program)(*args)

    def _run_forward_raw(
        self,
        *,
        is_prefill: bool,
        tok_ids: np.ndarray,
        q_positions: np.ndarray,
        slot_ids: np.ndarray,
        valid_batch: np.ndarray,
        block_tables: np.ndarray,
        seq_lens: np.ndarray,
        write_phys: np.ndarray,
        write_offs: np.ndarray,
        logits_mode: str = "all",
        valid_tok_mask: np.ndarray | None = None,
        n_valid_tokens: np.ndarray | None = None,
        vision_embd: Any = None,
    ):
        use_padded = (valid_tok_mask is not None) and (n_valid_tokens is not None)
        has_vis = vision_embd is not None
        key: tuple[Any, ...] = (is_prefill, *tok_ids.shape, block_tables.shape[1], logits_mode, use_padded)
        if has_vis:
            key = key + ("vision",)
        vb_np = np.asarray(valid_batch, dtype=np.bool_)
        metadata: tuple[Any, ...] = (
            np.asarray(tok_ids, dtype=np.int32),
            np.asarray(q_positions, dtype=np.int32),
            np.asarray(slot_ids, dtype=np.int32),
            vb_np,
            np.asarray(block_tables, dtype=np.int32),
            np.asarray(seq_lens, dtype=np.int32),
            np.asarray(write_phys, dtype=np.int32),
            np.asarray(write_offs, dtype=np.int32),
        )
        if use_padded:
            metadata += (
                np.asarray(valid_tok_mask, dtype=np.bool_),
                np.asarray(n_valid_tokens, dtype=np.int32),
            )
        if has_vis:
            vis_arr = jnp.asarray(vision_embd, dtype=jnp.bfloat16)
            metadata += (vis_arr,)
        rep_meta = self._put_replicated(*metadata)
        rep_commit_bundle = (
            (rep_meta[1], rep_meta[2], rep_meta[6], rep_meta[7]),
            (rep_meta[8] if (use_padded and bool(np.all(vb_np))) else None),
        )
        args = (*self._w_common, self.gkv, self.slots, *rep_meta)
        program, _ = self._prefill_program(key, args)
        fn = _compiled_result(program)
        if logits_mode == "none":
            self.gkv, self.slots, greedy_ids, taps = fn(*args)
            return greedy_ids, None, None, taps, rep_commit_bundle
        self.gkv, self.slots, greedy_ids, top_vals, top_ids, taps = fn(*args)
        return greedy_ids, top_vals, top_ids, taps, rep_commit_bundle


    def _warmup_compiler(self) -> WarmupCompiler:
        return WarmupCompiler(
            state=self._compile_state, sharding=self._sharding_rep, prefill=self._prefill_program,
            decode=self._decode_program,
            commit=self._prefill_commit_program if self._dspark_commit_fn is not None else None,
            verify_width=self.verify_q_for_batch, fused_decode=self.draft_depth > 0,
        )

    def _exercise_warm_programs(self, programs: WarmupResult, *, update_draft: bool) -> None:
        """Only foreground boot is allowed to donate and replace the live buffer handles."""
        for run in programs.prefill:
            metadata = self._put_replicated(*run.metadata())
            result = _compiled_result(run.program)(*self._w_common, self.gkv, self.slots, *metadata)
            self.gkv, self.slots = result[:2]
            commit = programs.commits.pop((run.shape.batch_size, run.shape.q_len), None)
            if update_draft and commit is not None:
                c_flags = self._put_replicated(
                    np.asarray(True, dtype=np.bool_),
                    np.asarray(True, dtype=np.bool_),
                )
                self.dkv = _compiled_result(commit)(
                    self._dspark_arrs, self.dkv, result[-1], metadata[1], metadata[2],
                    metadata[8], metadata[6], metadata[7], *c_flags,
                )
        for decode in programs.decode:
            live = (self._dspark_arrs, self.dkv) if update_draft else ()
            anchor = () if decode.plain else (self._anchor_only_flag(False),)
            result = _compiled_result(decode.program)(
                *self._w_common, self.gkv, self.slots, *live,
                *self._put_replicated(decode.metadata(self.adaptive_min_survival)), *anchor,
            )
            self.gkv, self.slots = result[:2]
            if update_draft:
                self.dkv = result[2]
        jax.block_until_ready((self.gkv, self.slots, self.dkv) if update_draft else (self.gkv, self.slots))

    def compile_cache_static_params(self) -> dict[str, Any]:
        """The allocated dimensions the cached executables were built for, not the requested budget."""
        depths = getattr(self, "_batch_draft_depths", None)
        return {
            "global_kv_pages": int(getattr(self, "global_kv_pages", 0)),
            "max_slots": int(self.max_slots),
            "max_context": int(self.max_context),
            "kv_mode": str(getattr(self, "global_kv_mode", "unknown")),
            "draft_depth": int(self.draft_depth),
            "batch_draft_depths": dict(depths) if depths else None,
            "has_dspark": self.dspark_weights is not None and self.draft_depth > 0,
            "has_vision": getattr(self, "vision_encoder", None) is not None,
            "page_size": BLOCKSPEC_PAGE_SIZE,
        }

    def warmup_shapes(
        self, *, tier: str = "all", max_compile_workers: int | None = None, run_dummy_exec: bool = True,
        on_wave_done: Callable[[], bool | None] | None = None, include_vision: bool | None = None,
    ) -> dict[str, Any]:
        """Compile reachable shapes from abstract inputs. Only boot runs dummy programs and slot helpers.

        `on_wave_done` is called after each completed wave, in the foreground too, so new
        executables can be published while later waves compile. A true return admits no further wave.
        """
        started = time.perf_counter()
        workers = worker_count(max_compile_workers, is_tpu=bool(self.devices and self.devices[0].platform == "tpu"))
        plan = build_tiered_warmup_plan(
            max_context=self.max_context, max_slots=self.max_slots, prefill_chunks=self.PREFILL_CHUNKS,
            decode_batches=decode_batch_buckets(self.max_slots, self.BATCH_BUCKETS),
            include_vision=getattr(self, "vision_encoder", None) is not None if include_vision is None else include_vision,
        ).select(tier)
        helpers = plan.slot_page_helpers and run_dummy_exec
        compiler = self._warmup_compiler()
        programs = compiler.compile(
            plan, (min(self.PAGE_BUCKETS[0], self.max_pages_per_seq),), workers=workers,
            on_wave_done=on_wave_done, warm_helpers=self._warmup_slot_page_helpers if helpers else None,
            wave=self._compiler.wave,
        )
        if run_dummy_exec:
            self._exercise_warm_programs(programs, update_draft=compiler.has_draft)
        summary = {
            "tier": tier, "compiled": programs.compiled, "skipped_cached": programs.skipped_cached,
            "elapsed_s": time.perf_counter() - started, "compile_elapsed_ms": round(programs.compile_ms, 2),
            "workers": workers, "ran_slot_page_helpers": helpers and not programs.stopped_early,
            "stopped_early": programs.stopped_early,
        }
        print(f"[live_v3] Warmup {summary}", flush=True)
        summary["shapes"] = programs.shape_reports()
        summary["cache_diagnostics"] = {
            **programs.cache_diagnostics, "static_buffer_params": self.compile_cache_static_params(),
        }
        return summary

    def warmup_vision_prefill(
        self, q_lens: Sequence[int] | None = None, *, page_buckets: Sequence[int] | None = None,
        max_compile_workers: int | None = None, run_dummy_exec: bool = False,
    ) -> dict[str, Any]:
        """Warm vision-only programs with the same shapes and commit pairing as normal warmup."""
        started = time.perf_counter()
        workers = worker_count(max_compile_workers, is_tpu=bool(self.devices and self.devices[0].platform == "tpu"))
        widths = q_lens if q_lens is not None else prefill_chunk_buckets(self.max_context, self.PREFILL_CHUNKS)
        pages = (
            tuple(int(p) for p in page_buckets) if page_buckets is not None
            else (min(self.PAGE_BUCKETS[0], self.max_pages_per_seq),)
        )
        plan = WarmupTier(
            prefill=tuple(PrefillShape(1, int(q), PREFILL_LOGITS_MODE, has_vision=True) for q in widths), decode=(),
        )
        programs = self._warmup_compiler().compile(plan, pages, workers=workers)
        if run_dummy_exec:
            self._exercise_warm_programs(programs, update_draft=False)
        return {
            "compiled": programs.compiled, "skipped_cached": programs.skipped_cached,
            "elapsed_s": time.perf_counter() - started,
        }

    def _warmup_slot_page_helpers(self, has_dspark):
        # Warm the normal JIT dispatch path using reserved slot/page zero.
        z_sid = jnp.int32(0)
        z_pid = jnp.int32(0)
        self.slots = self._reset_slot_fn(self.slots, z_sid)
        if self._reset_gkv_near_slot_fn is not None:
            self.gkv = self._reset_gkv_near_slot_fn(self.gkv, z_sid)
        if getattr(self, "_reset_quest_page_fn", None) is not None:
            self.gkv = self._reset_quest_page_fn(self.gkv, z_pid)
        if has_dspark and self._reset_dkv_slot_fn is not None:
            self.dkv = self._reset_dkv_slot_fn(self.dkv, z_sid)
        _b_dev = self._snap_extract_fn(self.slots, self.dkv, z_sid)
        if (
            getattr(self, "_fused_extract_boundary_fn", None) is not None
            and self._fused_extract_boundary_fn is not self._snap_extract_fn
        ):
            _ = self._fused_extract_boundary_fn(self.slots, self.dkv, z_sid)
        if getattr(self, "_extract_gkv_near_slot_fn", None) is not None:
            _ = self._extract_gkv_near_slot_fn(self.gkv, z_sid)
        _swa_d = _b_dev[0][:5] if len(_b_dev[0]) == 10 else _b_dev[0]
        if getattr(self, "_restore_slot_fn", None) is not None:
            self.slots = self._restore_slot_fn(self.slots, z_sid, _swa_d, _b_dev[1])
        if (
            has_dspark
            and getattr(self, "_fused_restore_boundary_fn", None) is not None
            and len(_b_dev) > 2
            and _b_dev[2] is not None
        ):
            self.slots, self.dkv = self._fused_restore_boundary_fn(
                self.slots, self.dkv, z_sid, _swa_d, _b_dev[1], _b_dev[2]
            )
        elif has_dspark and self._restore_dkv_slot_fn is not None and len(_b_dev) > 2 and _b_dev[2] is not None:
            self.dkv = self._restore_dkv_slot_fn(self.dkv, z_sid, _b_dev[2])
        if len(_b_dev[0]) == 10 and self._restore_gkv_near_slot_fn is not None:
            self.gkv = self._restore_gkv_near_slot_fn(self.gkv, z_sid, _b_dev[0][5:])
        _p_dev = self._extract_gkv_page_fn(self.gkv, z_pid)
        self.gkv = self._restore_gkv_page_fn(self.gkv, z_pid, _p_dev)
        _cap = H2D_RESTORE_BATCH_PAGES
        _p_batch_dev = tuple(
            jnp.broadcast_to(arr[:, :, None, ...], (arr.shape[0], arr.shape[1], _cap) + arr.shape[2:])
            for arr in _p_dev
        )
        self.gkv = self._batch_restore_gkv_pages_fn(
            self.gkv,
            jax.device_put(np.zeros((_cap,), dtype=np.int32), self._sharding_rep),
            _p_batch_dev,
        )
        if has_dspark and self.dkv is not None:
            if getattr(self, "_extract_dkv_page_fn", None) is not None and getattr(self, "_restore_dkv_page_fn", None) is not None:
                _dp_dev = self._extract_dkv_page_fn(self.dkv, z_pid)
                self.dkv = self._restore_dkv_page_fn(self.dkv, z_pid, _dp_dev)
                if getattr(self, "_batch_restore_dkv_pages_fn", None) is not None:
                    _dp_batch_dev = tuple(
                        jnp.broadcast_to(arr[:, :, None, ...], (arr.shape[0], arr.shape[1], _cap) + arr.shape[2:])
                        for arr in _dp_dev
                    )
                    self.dkv = self._batch_restore_dkv_pages_fn(
                        self.dkv,
                        jax.device_put(np.zeros((_cap,), dtype=np.int32), self._sharding_rep),
                        _dp_batch_dev,
                    )


V3PagedEngine = LiveTPUv3Engine
