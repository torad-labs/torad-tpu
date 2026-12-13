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
import uuid
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from threading import RLock
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from torad_tpu.cache.offload import mirror, write_through
from torad_tpu.cache.offload.tiers import KVPage, TieredKVManagerV3
from torad_tpu.cache.offload.write_through import AsyncWriteThroughMirrorWorker
from torad_tpu.cache.paging.adaptive import (
    LayerAdaptiveQuestControllerV3,
    LayerQuestSchedule,
)
from torad_tpu.cache.paging.allocation import (
    KVPagePoolExhausted,
    compute_rolling_prefill_reserved_pages,
    grow_page_table,
    required_pages,
)
from torad_tpu.cache.paging.budget import AdaptiveQuestBudgetCalibratorV3
from torad_tpu.cache.paging.checksums import KVPageIntegrityScrubberV3
from torad_tpu.cache.paging.chunks import (
    PADDED_PREFILL_BUCKETS,
    PaddedPrefillBatch,
    build_padded_prefill_batch,
    plan_next_prefill_chunk,
)
from torad_tpu.cache.paging.fragmentation import (
    IdleKVDefragPlannerV3,
    measure_page_table_contiguity,
)
from torad_tpu.cache.paging.precision import HybridKVPrecisionRouterV3
from torad_tpu.cache.paging.restore import PageRestore
from torad_tpu.cache.paging.transfer import (
    H2D_RESTORE_BATCH_PAGES,
    QuestPageBoundsV3,
    build_batch_restore_dkv_pages_fn,
    build_batch_restore_gkv_pages_fn,
    pack_dspark_pages_for_batch_restore,
    pack_host_pages_for_batch_restore,
    reset_quest_page_bounds_v3,
    restored_page_quest_bounds_v3,
)
from torad_tpu.cache.prefix.entries import SubPageTailSnapshot
from torad_tpu.cache.prefix.inspection import (
    plan_prefix_replay_and_snapshot_targets,
    should_capture_boundary_snapshot_v3,
)
from torad_tpu.cache.prefix.pages import (
    BoundarySnapshot,
    compute_page_hashes,
    copy_payload_to_host,
    hash_page,
)
from torad_tpu.cache.prefix.snapshots import decompress_boundary_snapshot
from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
from torad_tpu.cache.pressure import (
    GovernorDirectiveV3,
    MemoryTelemetrySample,
    UnifiedMemoryPressureGovernorV3,
    probe_linux_host_memory_and_vmas,
)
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
    coalesced_q_buckets,
    decode_batch_bucket,
    decode_batch_buckets,
    decode_sampling_mode,
    prefill_chunk_buckets,
    uses_shared_prefix_program,
)
from torad_tpu.engine.compilation.warmup import (
    WarmupCompiler,
    WarmupResult,
    worker_count,
)
from torad_tpu.engine.decode_batch import pack_decode_batch
from torad_tpu.engine.interface import Capacity, SessionSlotUnavailable, SessionView
from torad_tpu.engine.pipeline import PipelineBatchSignature
from torad_tpu.engine.prefill import (
    COALESCED_BATCH_SIZE,
    MultiSessionPaddedPrefillBatch,
    SessionPrefillSlicePlan,
    build_multi_session_padded_prefill_batch,
    plan_session_prefill_slice,
    select_coalesced_prefill_group,
)
from torad_tpu.engine.sessions import parking, transfers
from torad_tpu.engine.sessions.affinity import AgentThinkTimePredictorV3
from torad_tpu.engine.sessions.boundary import (
    AsyncBoundarySnapshotter,
    capture_slot_boundary_batched,
)
from torad_tpu.engine.sessions.shutdown import SessionShutdown
from torad_tpu.engine.speculation.arbitration import MultiSourceDraftArbitratorV3
from torad_tpu.engine.speculation.calibration import DSparkNetSpeedupGuardV3
from torad_tpu.engine.speculation.grammar import ToolJumpForwardDrafterV3
from torad_tpu.engine.speculation.lookup import (
    HybridDraftArbiterV3,
    PLDProposal,
    PromptLookupIndexV3,
)
from torad_tpu.engine.speculation.spans import SharedRepoSpanCorpusV3
from torad_tpu.engine.speculation.tree import PLDPackedMetaCodecV3
from torad_tpu.engine.speculation.tuning import OnlineSpecDepthAutotunerV3
from torad_tpu.engine.speculation.verification import AdaptiveVerifyControllerV3
from torad_tpu.kernels.attention.common import NEG_INF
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


MIRRORED_FREE_PAGE_CUSHION: int = 32
BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S: float = 0.015
BEGIN_PREFILL_ASYNC_WAIT_BUDGET_S: float = 0.030


def _compile_arg(arr):
    return jax.ShapeDtypeStruct(arr.shape, arr.dtype, sharding=arr.sharding, weak_type=arr.weak_type)


def _compiled_result(program):
    return program.result() if isinstance(program, Future) else program


class _AnchorTokenView:
    """Zero-XLA-compile 1D `(B,)` view of slot-0 anchor tokens from `(B, verify_q)` DSpark output."""

    __slots__ = ("_emitted",)

    def __init__(self, emitted: Any) -> None:
        self._emitted = emitted

    @property
    def shape(self) -> tuple[int, ...]:
        sh = getattr(self._emitted, "shape", ())
        return (int(sh[0]),) if len(sh) >= 1 else ()

    @property
    def ndim(self) -> int:
        return 1 if len(getattr(self._emitted, "shape", ())) >= 1 else 0

    @property
    def dtype(self) -> Any:
        return getattr(self._emitted, "dtype", np.int32)

    def __len__(self) -> int:
        sh = self.shape
        return sh[0] if sh else 0

    def block_until_ready(self) -> _AnchorTokenView:
        fn = getattr(self._emitted, "block_until_ready", None)
        if fn is not None:
            fn()
        return self

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        arr = np.asarray(self._emitted)
        col = arr[:, 0] if arr.ndim >= 2 else arr
        if dtype is not None:
            return np.asarray(col, dtype=dtype)
        return np.array(col, copy=True) if copy else np.asarray(col)

    def __getitem__(self, idx: Any) -> Any:
        return np.asarray(self)[idx]


# ---------------------------------------------------------------------------
# High-Level Live 4-Chip TPU v5p-8 Serving Engine
# ---------------------------------------------------------------------------
@dataclass
class LiveSession:
    session_id: str
    slot_id: int
    token_ids: list[int] = field(default_factory=list)
    page_table: list[int] = field(default_factory=list)  # logical page -> physical global page
    cached_page_hashes: list[bytes] = field(default_factory=list)  # prefix pages owned/pinned in V3PagePrefixCache
    dspark_pos: int = 0
    prefill_tokens: list[int] = field(default_factory=list)
    prefill_pos: int = 0
    snapshot_target_pages: frozenset[int] = field(default_factory=frozenset)
    precomputed_page_hashes: tuple[bytes, ...] = ()
    last_snapshot_committed_page: int = 0
    pld_index: PromptLookupIndexV3 | None = None
    last_pld_valid_len: int = 0
    last_pld_source: str = "local_pld"
    tenant_id: str = "default"
    tool_grammar_drafter: ToolJumpForwardDrafterV3 | None = None
    last_grammar_valid_len: int = 0
    grammar_observed_count: int = 0
    vision_spans: tuple[tuple[int, int, Any], ...] = ()
    pending_tier2_hashes: tuple[bytes, ...] = ()
    staged_tier2_pins: list[bytes] = field(default_factory=list)
    prompt_token_count: int = 0


def _serialize_engine_execution(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._hold_exec_lock(method.__name__):
            return method(self, *args, **kwargs)

    return locked


class LiveTPUv3Engine:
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
        global_kv_dtype: jnp.dtype = jnp.int8,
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
        self._dspark_last_dispatch_ts: dict[int, float] = {}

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
        last_ts = getattr(self, "_dspark_last_dispatch_ts", None)
        if step_ms is None and isinstance(last_ts, dict) and b_pad in last_ts:
            step_ms = max(0.0, (time.perf_counter() - last_ts.pop(b_pad)) * 1000.0)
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
        rec["accepted_tokens"] = int(rec["accepted_tokens"]) + int(acc)
        rec["emitted_tokens"] = int(rec["emitted_tokens"]) + int(em)
        if step_ms is not None:
            rec["total_step_ms"] = float(rec["total_step_ms"]) + float(step_ms)

    def dspark_bucket_stats(self) -> dict[str, dict[str, float | int]]:
        """Expose per-batch-bucket DSpark acceptance, emitted tokens, and step latency."""
        telem = getattr(self, "_dspark_bucket_telemetry", None) or {}
        out: dict[str, dict[str, float | int]] = {}
        for b_pad in sorted(telem):
            rec = telem[b_pad]
            steps = max(1, int(rec["steps"]))
            rows = max(1, int(rec["rows"]))
            acc = int(rec["accepted_tokens"])
            em = int(rec["emitted_tokens"])
            tot_ms = float(rec["total_step_ms"])
            out[str(b_pad)] = {
                "draft_k": int(rec["draft_k"]),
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


    def _extract_tier_page_dev(self, phys_page: int) -> Any:
        pid = jnp.int32(phys_page)
        gkv_p = self._extract_gkv_page_fn(self.gkv, pid)
        extract_d = getattr(self, "_extract_dkv_page_fn", None)
        if self.dkv is not None and extract_d is not None:
            dkv_p = extract_d(self.dkv, pid)
            return (*gkv_p, *dkv_p)
        return gkv_p

    def _put_sharded_np_tree(self, tree: Any) -> Any:
        """Single batched PJRT pytree H2D transfer across `tp` (eliminates 64x serial `device_put` stalls!)."""
        return jax.device_put(tree, self.sharding_tp)

    def capture_subpage_tail(
        self,
        tail_phys_page: int,
        token_ids: list[int] | tuple[int, ...],
        boundary_snapshot: BoundarySnapshot,
    ) -> SubPageTailSnapshot:
        extracted = jax.device_get(self._extract_tier_page_dev(tail_phys_page))
        return mirror.subpage_tail(extracted, token_ids, boundary_snapshot)

    def restore_subpage_tail(self, tail_phys_page: int, tail_snapshot: SubPageTailSnapshot) -> None:
        tl = tail_snapshot.tail_len
        kt = np.asarray(tail_snapshot.k_tail)
        vt = np.asarray(tail_snapshot.v_tail)
        kst = np.asarray(tail_snapshot.k_sc_tail)
        vst = np.asarray(tail_snapshot.v_sc_tail)
        ps = BLOCKSPEC_PAGE_SIZE
        kp_full = np.zeros(kt.shape[:-2] + (ps, kt.shape[-1]), dtype=kt.dtype)
        vp_full = np.zeros(vt.shape[:-2] + (ps, vt.shape[-1]), dtype=vt.dtype)
        ks_full = np.zeros(kst.shape[:-1] + (ps,), dtype=kst.dtype)
        vs_full = np.zeros(vst.shape[:-1] + (ps,), dtype=vst.dtype)
        kp_full[..., :tl, :] = kt
        vp_full[..., :tl, :] = vt
        ks_full[..., :tl] = kst
        vs_full[..., :tl] = vst
        if self.gkv.v_means_rot is not None:
            vm_raw = getattr(tail_snapshot, "v_means_rot", None)
            if vm_raw is None:
                raise ValueError("k8v4_for sub-page tail restore requires v_means_rot")
            vm_arr = np.asarray(vm_raw)
            if vm_arr.ndim == kp_full.ndim and vm_arr.shape[-2] == 8:
                vm_arr = vm_arr[..., 0, :]
            dev_tup = self._put_sharded_np_tree((kp_full, vp_full, ks_full, vs_full, vm_arr))
        else:
            dev_tup = self._put_sharded_np_tree((kp_full, vp_full, ks_full, vs_full))
        self.gkv = self._restore_gkv_page_fn(self.gkv, jnp.int32(tail_phys_page), dev_tup)
        restore_d = getattr(self, "_restore_dkv_page_fn", None)
        if self.dkv is not None and restore_d is not None:
            has_ds_tail = (
                tail_snapshot.dspark_k_tail is not None
                and tail_snapshot.dspark_v_tail is not None
                and tail_snapshot.dspark_k_sc_tail is not None
                and tail_snapshot.dspark_v_sc_tail is not None
            )
            if not has_ds_tail:
                if self._uses_paged_dspark_kv():
                    raise ValueError("Paged DSpark sub-page tail restore requires dspark tail tensors")
                return
            dkt = np.asarray(tail_snapshot.dspark_k_tail)
            dvt = np.asarray(tail_snapshot.dspark_v_tail)
            dkst = np.asarray(tail_snapshot.dspark_k_sc_tail)
            dvst = np.asarray(tail_snapshot.dspark_v_sc_tail)
            dkp_full = np.zeros(dkt.shape[:-2] + (ps, dkt.shape[-1]), dtype=dkt.dtype)
            dvp_full = np.zeros(dvt.shape[:-2] + (ps, dvt.shape[-1]), dtype=dvt.dtype)
            dks_full = np.zeros(dkst.shape[:-1] + (ps,), dtype=dkst.dtype)
            dvs_full = np.zeros(dvst.shape[:-1] + (ps,), dtype=dvst.dtype)
            dkp_full[..., :tl, :] = dkt
            dvp_full[..., :tl, :] = dvt
            dks_full[..., :tl] = dkst
            dvs_full[..., :tl] = dvst
            d_dev_tup = self._put_sharded_np_tree((dkp_full, dvp_full, dks_full, dvs_full))
            self.dkv = restore_d(self.dkv, jnp.int32(tail_phys_page), d_dev_tup)

    def mirror_page_to_host_tier(
        self,
        page_hash: bytes,
        phys_page: int,
        *,
        snapshot: BoundarySnapshot | None = None,
        boundary_tokens: int = 0,
        pinned: bool = False,
        allow_extract: bool = True,
    ) -> None:
        tier = self.tiered_kv
        if tier is None or tier.refresh_resident_page(
            page_hash, snapshot=snapshot, boundary_tokens=boundary_tokens, pinned=pinned
        ) or not allow_extract:
            return
        self._store_host_mirror(
            page_hash, jax.device_get(self._extract_tier_page_dev(phys_page)),
            snapshot=snapshot, boundary_tokens=boundary_tokens, pinned=pinned,
        )

    def _store_host_mirror(
        self, page_hash: bytes, host_page: Any, *, snapshot: Any,
        boundary_tokens: int, pinned: bool = False,
    ) -> None:
        if self.tiered_kv is not None:
            mirror.store(
                self.tiered_kv, page_hash, host_page, snapshot=snapshot, boundary_tokens=boundary_tokens,
                pinned=pinned, scrubber=getattr(self, "kv_page_scrubber", None),
            )

    def _replenish_mirrored_free_pages(
        self,
        target_free: int = MIRRORED_FREE_PAGE_CUSHION,
        *,
        candidate_hashes: Sequence[bytes] | None = None,
    ) -> int:
        """Proactively reclaim already-mirrored `refcount == 0` HBM cache leaves (0 device DMAs)."""
        tier = self.tiered_kv
        pc = self.prefix_cache
        if tier is None or pc is None:
            return 0
        need = (
            int(target_free)
            if candidate_hashes is not None
            else (int(target_free) - len(self._free_pages))
        )
        if need <= 0:
            return 0
        evict_mirrored_fn = getattr(pc, "evict_mirrored_only_with_meta", None)
        if not callable(evict_mirrored_fn):
            return 0
        evicted = evict_mirrored_fn(
            need,
            tier.can_back_eviction,
            candidate_hashes=candidate_hashes,
        )
        if not evicted:
            return 0
        self._free_pages.extend(phys for _, phys, *_ in evicted)
        write_through.release_resident(tier, evicted)
        return len(evicted)

    def sweep_idle_offload(self, now: float | None = None) -> dict[str, int]:
        """Offload idle contexts (`>= idle_offload_ttl_s`, e.g. 30 min) to Host DDR5 RAM and reclaim HBM3 pages."""
        now_t = time.monotonic() if now is None else float(now)
        expired_parked = 0
        reclaimed_hbm = 0
        if isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
            expired_parked = self.prefix_cache.expire_parked(now_t)
            z_reclaimed = self.prefix_cache.drain_reclaimed_pages()
            if z_reclaimed:
                self._free_pages.extend(z_reclaimed)
                reclaimed_hbm += len(z_reclaimed)
        tier_res = {"demoted": 0, "evicted": 0}
        demoted_to_host = 0
        if self.tiered_kv is not None:
            tier_res = self.tiered_kv.sweep_ttls(now_t)
            demoted_to_host = int(tier_res["demoted"])
            if demoted_to_host > 0 and self.prefix_cache is not None:
                ev = self._evict_prefix_pages_with_tier2_mirror(demoted_to_host)
                if ev:
                    self._free_pages.extend(ev)
                    reclaimed_hbm += len(ev)
            # With lazy on-eviction Tier-2 mirroring (`mirror_pages_per_close == 0`), idle HBM
            # pages past `idle_offload_ttl_s` are not yet mirrored in `tiered_kv`. Lazily mirror
            # and demote up to one bounded mirror batch per sweep tick so idle contexts offload to
            # Host DDR5 RAM without blocking active decode or dropping unmirrored pages.
            ttl_s = self.idle_offload_ttl_s
            idle_budget = self._cache_environment.mirror_pages_per_evict
            if (
                ttl_s is not None
                and ttl_s > 0.0
                and idle_budget > 0
                and self.prefix_cache is not None
            ):
                cutoff = now_t - float(ttl_s)
                ev_idle = self._evict_prefix_pages_with_tier2_mirror(
                    idle_budget,
                    mirror_budget_ref=[idle_budget],
                    max_last_access=cutoff,
                )
                if ev_idle:
                    self._free_pages.extend(ev_idle)
                    reclaimed_hbm += len(ev_idle)
                    demoted_to_host += len(ev_idle)
            reclaimed_hbm += self._replenish_mirrored_free_pages()
        return {
            "expired_parked": expired_parked,
            "demoted_to_host": demoted_to_host,
            "evicted_from_host": tier_res["evicted"],
            "reclaimed_hbm_pages": reclaimed_hbm,
        }

    def _build_memory_telemetry_sample(self) -> MemoryTelemetrySample:
        evictable_cached = (
            int(self.prefix_cache.evictable_page_count)
            if self.prefix_cache is not None
            else 0
        )
        hbm_used = max(0, self.global_kv_pages - len(self._free_pages) - evictable_cached)
        host_kv_used = 0
        host_kv_max = 0
        nvme_used = 0
        nvme_max = 0
        if self.tiered_kv is not None:
            t_stats = self.tiered_kv.stats()
            host_kv_used = int(t_stats.get("host_bytes_used", 0) or 0) + int(
                t_stats.get("snapshot_bytes", 0) or 0
            )
            host_kv_max = int(getattr(self.tiered_kv, "max_host_bytes", 0) or 0) + int(
                getattr(self.tiered_kv, "max_snapshot_bytes", 0) or 0
            )
            nvme_used, nvme_max = self.tiered_kv.disk_usage()
        snap_used = 0
        snap_max = 0
        if self.prefix_cache is not None:
            p_stats = self.prefix_cache.stats()
            # `snapshot_bytes` (`_snapshot_lru`) is 100% LRU-evictable cache on demand
            # (identical to `evictable_page_count` on HBM above); counting warm LRU fill
            # as un-reclaimable pressure permanently pinned `host_cache` >= 0.94 ("critical")
            # and clamped `effective_max_batch_size` to 2. Count only active parked turn tails.
            snap_used = int(p_stats.get("parked_tail_bytes", 0) or 0)
            snap_max = int(getattr(self.prefix_cache, "max_snapshot_bytes", 0) or 0) + int(
                getattr(self.prefix_cache, "max_parked_tail_bytes", 0) or 0
            )
        linux_mem = probe_linux_host_memory_and_vmas()
        return MemoryTelemetrySample(
            hbm_used_pages=hbm_used,
            hbm_total_pages=max(1, self.global_kv_pages),
            host_kv_used_bytes=host_kv_used,
            host_kv_max_bytes=host_kv_max,
            snapshot_used_bytes=snap_used,
            snapshot_max_bytes=snap_max,
            host_mem_available_bytes=linux_mem["host_mem_available_bytes"],
            host_mem_total_bytes=linux_mem["host_mem_total_bytes"],
            vma_count=linux_mem["vma_count"],
            max_map_count=linux_mem["max_map_count"],
            nvme_used_bytes=nvme_used,
            nvme_max_bytes=nvme_max,
        )

    def evaluate_memory_pressure(
        self,
        *,
        apply_reclaim: bool = True,
        now: float | None = None,
    ) -> GovernorDirectiveV3:
        """Sample HBM3 + Host DDR5 + Linux VMA + NVMe pressure and optionally execute proactive reclaim."""
        sample = self._build_memory_telemetry_sample()
        directive = self.memory_governor.evaluate(sample)
        if apply_reclaim and directive.state != "normal":
            if isinstance(self.prefix_cache, TurnAwarePrefixCacheV3) and directive.shorten_park_ttl_factor < 1.0:
                ttl = getattr(self.prefix_cache, "park_ttl_s", None)
                eff_now = now
                if ttl is not None:
                    eff_now = (time.monotonic() if now is None else now) + ttl * (
                        1.0 - directive.shorten_park_ttl_factor
                    )
                self.prefix_cache.expire_parked(eff_now)
                z_reclaimed = self.prefix_cache.drain_reclaimed_pages()
                if z_reclaimed:
                    self._free_pages.extend(z_reclaimed)
            if self.prefix_cache is not None and directive.proactive_hbm_evict_pages > 0:
                proactive_cap = min(
                    int(directive.proactive_hbm_evict_pages),
                    max(1, self._cache_environment.mirror_pages_per_evict),
                )
                evicted_ids = self._evict_prefix_pages_with_tier2_mirror(proactive_cap)
                if evicted_ids:
                    self._free_pages.extend(evicted_ids)
            if self.tiered_kv is not None and directive.proactive_host_demote_bytes > 0:
                self.tiered_kv.sweep_ttls(now)
                evict_fn = getattr(self.tiered_kv, "evict_host_bytes", None)
                if callable(evict_fn):
                    evict_fn(directive.proactive_host_demote_bytes,
                             min_page_bytes=directive.host_ram_reclaim_bytes)
            if (
                directive.dominant_axis == "host_ram"
                and directive.state in ("high", "critical")
                and self.prefix_cache is not None
            ):
                trim_fn = getattr(self.prefix_cache, "trim_snapshots_to_bytes", None)
                if callable(trim_fn):
                    max_sb = int(getattr(self.prefix_cache, "max_snapshot_bytes", 0) or 0)
                    target_sb = (max_sb // 4) if directive.state == "critical" else (max_sb // 2)
                    trim_fn(target_sb)
        return directive

    def maybe_enforce_memory_pressure(
        self,
        *,
        min_interval_s: float = 5.0,
        now: float | None = None,
    ) -> GovernorDirectiveV3 | None:
        """Rate-limited scheduler hook that enforces active host-RAM and HBM reclaim."""
        now_t = time.monotonic() if now is None else float(now)
        last_t = float(getattr(self, "_last_mem_pressure_eval_ts", -1e9))
        if (now_t - last_t) < max(0.25, float(min_interval_s)):
            return None
        self._last_mem_pressure_eval_ts = now_t
        return self.evaluate_memory_pressure(apply_reclaim=True, now=now_t)

    def _uses_paged_dspark_kv(self) -> bool:
        """True iff this engine holds a real paged DSpark Layer-2 KV pool."""
        dkv = getattr(self, "dkv", None)
        return dkv is not None and hasattr(dkv, "k_pages_glob")

    def boundary_dspark_compatible(
        self,
        snap: BoundarySnapshot | None,
        tail: SubPageTailSnapshot | None = None,
    ) -> bool:
        """Verify cached boundary/tail snapshots match active KV FoR and paged DSpark layouts."""
        if (
            tail is not None
            and getattr(getattr(self, "gkv", None), "v_means_rot", None) is not None
            and getattr(tail, "v_means_rot", None) is None
        ):
            return False
        if not self._uses_paged_dspark_kv():
            return True
        if snap is None or snap.dspark_state is None:
            return False
        ds = snap.dspark_state
        if isinstance(snap, BoundarySnapshot):
            if len(ds) != 4:
                return False
        elif hasattr(ds, "k_glob"):
            if ds.k_glob is not None:
                return False
        elif hasattr(ds, "k_glob_q"):
            if ds.k_glob_q is not None:
                return False
        else:
            try:
                if len(ds) != 4:
                    return False
            except TypeError:
                return False
        if tail is not None and (
            tail.dspark_k_tail is None
            or tail.dspark_v_tail is None
            or tail.dspark_k_sc_tail is None
            or tail.dspark_v_sc_tail is None
        ):
            return False
        return True

    def _verified_tier_restore_page(self, page_hash: bytes) -> tuple[KVPage, BoundarySnapshot | None] | None:
        if self.tiered_kv is None:
            return None
        return mirror.verified_restore(
            self.tiered_kv, page_hash, has_paged_dspark=self._uses_paged_dspark_kv(),
            rotated=getattr(getattr(self, "gkv", None), "v_means_rot", None) is not None,
            compatible=self.boundary_dspark_compatible, scrubber=getattr(self, "kv_page_scrubber", None),
        )

    def _find_deepest_tier2_restore_hashes(
        self,
        prompt_tokens: list[int],
        *,
        precomputed_hashes: Sequence[bytes] | None = None,
        allow_wait: bool = True,
    ) -> tuple[tuple[bytes, ...], int]:
        """Return `(cand_hashes[:best_tier2_idx+1], missing_in_hbm)` when Tier-2 holds restorable prefix pages."""
        if self.tiered_kv is None or self.prefix_cache is None:
            return (), 0
        wt = getattr(self, "_write_through_worker", None)
        wt_pending = wt is not None and wt.pending_count > 0
        if not wt_pending and not self.tiered_kv.has_restore_source:
            return (), 0
        n_tok = len(prompt_tokens)
        max_pages = (n_tok - 1) // BLOCKSPEC_PAGE_SIZE if n_tok > BLOCKSPEC_PAGE_SIZE else 0
        if max_pages <= 0:
            return (), 0
        if precomputed_hashes is not None and len(precomputed_hashes) >= max_pages:
            cand_hashes: Sequence[bytes] = precomputed_hashes[:max_pages]
        else:
            cand_hashes = self.prefix_cache.compute_page_hashes(
                prompt_tokens[: max_pages * BLOCKSPEC_PAGE_SIZE]
            )
        if allow_wait and wt_pending and wt is not None:
            if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                with self._exec_lock_released():
                    wt.wait_for_hashes(cand_hashes, timeout_s=BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S)
            else:
                wt.wait_for_hashes(cand_hashes, timeout_s=BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S)
        return self.tiered_kv.deepest_restore(
            cand_hashes, cached=self.prefix_cache,
            pinned_tail_pages=self.prefix_cache.matching_pinned_tail_pages(cand_hashes, prompt_tokens),
        )

    def _transfer_restored_pages(self, pages: list[KVPage], physical: list[int]) -> None:
        """Only the executor replaces the donated target and draft buffers."""
        cap = H2D_RESTORE_BATCH_PAGES
        indices, payload = pack_host_pages_for_batch_restore(
            pages, physical,
            is_int4_mode=self.global_kv_mode in ("int4", "hybrid_int4"),
            is_v_int4=self.global_kv_mode in ("int4", "hybrid_int4", "k8v4_for"),
            require_v_means_rot=getattr(self.gkv, "v_means_rot", None) is not None,
            batch_cap=cap,
        )
        self.gkv = self._batch_restore_gkv_pages_fn(
            self.gkv, jax.device_put(indices, self._sharding_rep), self._put_sharded_np_tree(payload),
        )
        restore_draft = getattr(self, "_batch_restore_dkv_pages_fn", None)
        if getattr(self, "dkv", None) is not None and restore_draft is not None:
            packed = pack_dspark_pages_for_batch_restore(pages, physical, batch_cap=cap)
            if packed is not None:
                indices, draft = packed
                self.dkv = restore_draft(
                    self.dkv, jax.device_put(indices, self._sharding_rep), self._put_sharded_np_tree(draft),
                )

    def _page_restore(self) -> PageRestore:
        if self.prefix_cache is None:
            raise RuntimeError("Prefix cache must be enabled for KV materialization")
        budget = [self._cache_environment.mirror_pages_per_evict]

        def reclaim(target: int, allow_pinned: bool) -> None:
            self.drain_async_reclaims()
            deficit = target - len(self._free_pages)
            if deficit > 0:
                self._free_pages.extend(self._evict_prefix_pages_with_tier2_mirror(
                    deficit, mirror_budget_ref=budget, allow_mirrored_pinned_fallback=allow_pinned,
                ))

        return PageRestore(
            self.prefix_cache, self._free_pages, reclaim,
            self._verified_tier_restore_page, self._transfer_restored_pages,
        )

    def _restore_host_pages_bounded(
        self,
        target_hashes: Sequence[bytes],
        *,
        max_restore_pages: int | None = None,
        staged_pins: list[bytes] | None = None,
    ) -> tuple[int, bool]:
        """Return the pages transferred and whether prefill can now bind the prefix."""
        if not target_hashes or self.tiered_kv is None or self.prefix_cache is None:
            return 0, True
        result = self._page_restore().run(
            target_hashes, required=False, retain=staged_pins, limit=max_restore_pages,
        )
        return result.transferred, not result.more

    def _restore_host_pages_if_needed(
        self,
        prompt_tokens: list[int],
        *,
        precomputed_hashes: Sequence[bytes] | None = None,
    ) -> int:
        """Transparently restore Tier-2 Host DDR5 KV pages back into HBM3 when an offloaded context resumes."""
        target_hashes, missing = self._find_deepest_tier2_restore_hashes(
            prompt_tokens, precomputed_hashes=precomputed_hashes
        )
        if not target_hashes or missing <= 0:
            return 0
        restored, _ = self._restore_host_pages_bounded(target_hashes, max_restore_pages=None)
        return restored

    @_serialize_engine_execution
    def materialize_handoff_pages(
        self, hashes: Sequence[bytes], *, pin_for_session: bool = False,
    ) -> list[int]:
        """Materialize KV into TPU HBM; optionally transfer cache pins to a resumed session."""
        result = self._page_restore().run(hashes, required=True, retain=[] if pin_for_session else None)
        return [result.physical[i] for i in range(len(hashes))]

    def capture_slot_boundary(self, slot_id: int, boundary_tokens: int) -> BoundarySnapshot:
        """Capture detached host-RAM snapshot via 1 fused JIT slice + async D2H + 1 `device_get`."""
        snap_fn = getattr(self, "_snap_extract_fn", None) or self._fused_extract_boundary_fn
        snap = capture_slot_boundary_batched(
            self.slots,
            self.dkv,
            slot_id,
            boundary_tokens,
            extract_fn=snap_fn,
        )
        if len(snap.swa_state) == 5 and self._extract_gkv_near_slot_fn is not None:
            near_dev = self._extract_gkv_near_slot_fn(self.gkv, jnp.int32(slot_id))
            near_host = copy_payload_to_host(jax.device_get(near_dev))
            return BoundarySnapshot(
                swa_state=tuple(snap.swa_state) + tuple(near_host),
                conv_state=snap.conv_state,
                dspark_state=snap.dspark_state,
                boundary_tokens=snap.boundary_tokens,
            )
        return snap

    def flush_prefix_snapshots(self, timeout: float | None = None) -> None:
        """Wait for any in-flight async `BoundarySnapshot`, `AsyncTurnParker`, and write-through D2H copies."""
        if self._async_snapshotter is not None:
            self._async_snapshotter.flush(timeout=timeout)
        if self._async_turn_parker is not None:
            self._async_turn_parker.flush(timeout=timeout)
            self.drain_async_reclaims()
        wt = getattr(self, "_write_through_worker", None)
        if wt is not None:
            wt.flush(timeout=timeout)

    def clear_idle_prefix_cache(self) -> list[int]:
        """Clear all cached prefix pages + snapshots when no sessions are active and recycle pages."""
        if self.sessions:
            raise RuntimeError("Cannot clear prefix cache while sessions are active")
        if self._async_snapshotter is not None:
            self._async_snapshotter.flush()
        if self._async_turn_parker is not None:
            self._async_turn_parker.flush()
            self.drain_async_reclaims()
        wt = getattr(self, "_write_through_worker", None)
        if wt is not None:
            wt.flush()
        if self.prefix_cache is None:
            return []
        freed = self.prefix_cache.clear()
        if freed:
            self._free_pages.extend(freed)
        return freed

    def restore_slot_boundary(self, slot_id: int, snapshot: BoundarySnapshot) -> None:
        """Restore a host-RAM `BoundarySnapshot` back into TPU slot `slot_id` (zero ICI traffic)."""
        if not isinstance(snapshot, BoundarySnapshot):
            snapshot = decompress_boundary_snapshot(snapshot)
        raw_swa = snapshot.swa_state
        if isinstance(raw_swa, tuple) and len(raw_swa) == 10:
            swa_host, near_host = raw_swa[:5], raw_swa[5:]
        else:
            swa_host, near_host = raw_swa, None
        fused_fn = getattr(self, "_fused_restore_boundary_fn", None)
        if (
            fused_fn is not None
            and self.dkv is not None
            and snapshot.dspark_state is not None
        ):
            swa_dev, conv_dev, dkv_dev = self._put_sharded_np_tree(
                (swa_host, snapshot.conv_state, snapshot.dspark_state)
            )
            self.slots, self.dkv = fused_fn(
                self.slots, self.dkv, jnp.int32(slot_id), swa_dev, conv_dev, dkv_dev
            )
        else:
            swa_dev, conv_dev = self._put_sharded_np_tree((swa_host, snapshot.conv_state))
            self.slots = self._restore_slot_fn(self.slots, jnp.int32(slot_id), swa_dev, conv_dev)
            if (
                self.dkv is not None
                and self._restore_dkv_slot_fn is not None
                and snapshot.dspark_state is not None
            ):
                dkv_dev = self._put_sharded_np_tree(snapshot.dspark_state)
                self.dkv = self._restore_dkv_slot_fn(self.dkv, jnp.int32(slot_id), dkv_dev)
        if near_host is not None and self._restore_gkv_near_slot_fn is not None:
            near_dev = self._put_sharded_np_tree(near_host)
            self.gkv = self._restore_gkv_near_slot_fn(self.gkv, jnp.int32(slot_id), near_dev)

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

    @_serialize_engine_execution
    def pin_system_prompt_tokens(self, token_ids: list[int], *, name: str = "system") -> bytes:
        """Prefill a shared system prompt once (or O(1)-pin on cache hit) and pin its full pages + sub-page tail."""
        if not token_ids:
            raise ValueError("token_ids must be non-empty")
        if not isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
            raise RuntimeError("System prompt pinning requires TurnAwarePrefixCacheV3")
        tokens = [int(t) for t in token_ids]
        total = len(tokens)
        full_pages = total // BLOCKSPEC_PAGE_SIZE
        tail_len = total % BLOCKSPEC_PAGE_SIZE
        hashes = self.prefix_cache.compute_page_hashes(tokens) if full_pages > 0 else []

        snapper = getattr(self, "_async_snapshotter", None)
        if snapper is not None and hashes and snapper.pending_count > 0:
            with self._exec_lock_released():
                snapper.wait_for_hashes(hashes, timeout=0.25)
        parker = getattr(self, "_async_turn_parker", None)
        if parker is not None and parker.pending_count > 0:
            with self._exec_lock_released():
                try:
                    parker.wait_if_matching(
                        tokens + [0], page_size=BLOCKSPEC_PAGE_SIZE, timeout_s=0.25
                    )
                except TypeError:
                    parker.wait_if_matching(
                        tokens + [0], page_size=BLOCKSPEC_PAGE_SIZE
                    )

        # Fast O(1) cache-hit path: if all full_pages + boundary/tail snapshot already exist in
        # `prefix_cache`, pin directly with ZERO TPU forward passes (`< 1 ms` lock hold)!
        pmatch = self.prefix_cache.match_prompt(tokens + [0], precomputed_hashes=hashes)
        fast_hit_ok = (
            pmatch.matched_tokens == total
            and pmatch.boundary_snapshot is not None
            and len(pmatch.page_hashes) == full_pages
            and (
                tail_len == 0
                or (pmatch.tail_snapshot is not None and pmatch.tail_snapshot.tail_len == tail_len)
            )
            and self.boundary_dspark_compatible(pmatch.boundary_snapshot, pmatch.tail_snapshot)
        )
        if fast_hit_ok:
            try:
                assert pmatch.boundary_snapshot is not None
                if full_pages and tail_len == 0:
                    self.prefix_cache.set_snapshot(hashes[-1], pmatch.boundary_snapshot)
                pin_key = self.prefix_cache.pin_prefix(
                    tokens,
                    tail_snapshot=(pmatch.tail_snapshot if tail_len != 0 else None),
                    name=name,
                )
                tier_fast = getattr(self, "tiered_kv", None)
                if tier_fast is not None:
                    wt = getattr(self, "_write_through_worker", None)
                    ext_ok = getattr(self, "_extract_gkv_page_fn", None) is not None
                    for p_idx, (h, phys) in enumerate(zip(hashes, pmatch.phys_pages)):
                        snap_p = (
                            pmatch.boundary_snapshot
                            if (p_idx == full_pages - 1 and tail_len == 0)
                            else None
                        )
                        bt_p = (p_idx + 1) * BLOCKSPEC_PAGE_SIZE
                        if tier_fast.refresh_resident_page(
                            h, snapshot=snap_p, boundary_tokens=bt_p, pinned=True
                        ):
                            try:
                                tier_fast.mirror_page_async(h)
                            except Exception:
                                pass
                        elif wt is not None and ext_ok:
                            wt.submit_page(
                                h,
                                lambda _p=int(phys): self._extract_tier_page_dev(_p),
                                snapshot=snap_p,
                                boundary_tokens=bt_p,
                                pinned=True,
                            )
                        else:
                            self.mirror_page_to_host_tier(
                                h,
                                int(phys),
                                snapshot=snap_p,
                                boundary_tokens=bt_p,
                                pinned=True,
                                allow_extract=ext_ok,
                            )
                return pin_key
            finally:
                if pmatch.page_hashes:
                    self.prefix_cache.release_pages(pmatch.page_hashes)
        if pmatch.page_hashes:
            self.prefix_cache.release_pages(pmatch.page_hashes)

        pin_sid = f"__pin_{name}__"
        try:
            self.prefill(pin_sid, list(tokens), temperature=0.0)
            sess = self.sessions[pin_sid]
            snapper_slow = getattr(self, "_async_snapshotter", None)
            if snapper_slow is not None and snapper_slow.pending_count > 0:
                snapper_slow.flush()
            end_snap = self.capture_slot_boundary(sess.slot_id, boundary_tokens=total)
            tail_snap: SubPageTailSnapshot | None = None
            if tail_len != 0:
                tail_snap = self.capture_subpage_tail(sess.page_table[full_pages], tokens, end_snap)
            # Ensure all full pages exist in prefix_cache before pinning
            for p_idx in range(len(sess.cached_page_hashes), full_pages):
                parent_h = hashes[p_idx - 1] if p_idx > 0 else None
                snap_p = end_snap if (p_idx == full_pages - 1 and tail_snap is None) else None
                canon, deduped = self.prefix_cache.insert_or_pin_page(
                    parent_h, hashes[p_idx], sess.page_table[p_idx], snapshot=snap_p
                )
                if deduped and canon != sess.page_table[p_idx]:
                    self._free_pages.append(sess.page_table[p_idx])
                    sess.page_table[p_idx] = canon
                sess.cached_page_hashes.append(hashes[p_idx])
            if full_pages and tail_snap is None:
                self.prefix_cache.set_snapshot(hashes[-1], end_snap)
            pin_key = self.prefix_cache.pin_prefix(tokens, tail_snapshot=tail_snap, name=name)
            tier_slow = getattr(self, "tiered_kv", None)
            if tier_slow is not None:
                for p_idx, h in enumerate(hashes):
                    self.mirror_page_to_host_tier(
                        h,
                        sess.page_table[p_idx],
                        snapshot=end_snap if (p_idx == full_pages - 1 and tail_snap is None) else None,
                        boundary_tokens=(p_idx + 1) * BLOCKSPEC_PAGE_SIZE,
                        pinned=True,
                    )
                    try:
                        tier_slow.mirror_page_async(h)
                    except Exception:
                        pass
            return pin_key
        finally:
            self.close_session(pin_sid, commit_turn=False)

    @_serialize_engine_execution
    def open_session(self, session_id: str) -> LiveSession:
        is_probe = session_id == self._numerical_canary_probe_sid
        if session_id in self.sessions:
            self.close_session(session_id)
        if not is_probe:
            self.drain_async_reclaims()
            if not self._free_slots and self._async_turn_parker is not None and self._async_turn_parker.pending_count > 0:
                if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                    with self._exec_lock_released():
                        self._async_turn_parker.flush(timeout=0.25)
                else:
                    self._async_turn_parker.flush(timeout=0.25)
                self.drain_async_reclaims()
        if not self._free_slots:
            raise SessionSlotUnavailable(f"All {self.max_slots} session slots are occupied")
        slot_id = self._free_slots[-1]
        self.slots = self._reset_slot_fn(self.slots, jnp.int32(slot_id))
        if self._reset_gkv_near_slot_fn is not None:
            self.gkv = self._reset_gkv_near_slot_fn(self.gkv, jnp.int32(slot_id))
        if not is_probe and self.dkv is not None and self._reset_dkv_slot_fn is not None:
            self.dkv = self._reset_dkv_slot_fn(self.dkv, jnp.int32(slot_id))
        self._free_slots.pop()
        sess = LiveSession(session_id=session_id, slot_id=slot_id)
        self.sessions[session_id] = sess
        if not is_probe and len(self.sessions) > self.peak_resident:
            self.peak_resident = len(self.sessions)
        return sess

    def _turn_committer(self) -> parking.TurnCommitter:
        assert self.prefix_cache is not None
        mirrors = None
        if self.tiered_kv is not None:
            mirrors = write_through.TurnMirrors(
                self.tiered_kv, getattr(self, "_write_through_worker", None), self._store_host_mirror,
            )
        return parking.TurnCommitter(self.prefix_cache, self._async_snapshotter, mirrors)

    def _evict_prefix_pages_with_tier2_mirror(
        self,
        num_needed: int,
        *,
        mirror_budget_ref: list[int] | None = None,
        max_last_access: float | None = None,
        allow_mirrored_pinned_fallback: bool = False,
    ) -> list[int]:
        """Evict HBM prefix pages, O(1)-demoting mirrored pages and backing up unmirrored pages."""
        if self.prefix_cache is None or num_needed <= 0:
            return []
        tier = self.tiered_kv
        cache = self.prefix_cache
        can_extract = getattr(self, "_extract_gkv_page_fn", None) is not None
        if tier is None or (not can_extract and not allow_mirrored_pinned_fallback):
            return [] if max_last_access is not None else cache.evict_pages(num_needed)

        evicted = cache.evict_pages_with_meta(num_needed, max_last_access=max_last_access)
        # Detachment transfers every physical ID to the allocator before optional tier work.
        freed = [phys for _, phys, *_ in evicted]
        if allow_mirrored_pinned_fallback and max_last_access is None and len(freed) < num_needed:
            pins = cache.demote_pinned_pages_with_meta(num_needed - len(freed), tier.can_back_eviction)
            freed.extend(phys for _, phys, *_ in pins)
            write_through.release_resident(tier, pins, pinned=True)
        if evicted and can_extract:
            budget = mirror_budget_ref if mirror_budget_ref is not None else [self._cache_environment.mirror_pages_per_evict]
            write_through.mirror_evictions(
                tier, getattr(self, "_write_through_worker", None), evicted, budget,
                self._extract_tier_page_dev, self._store_host_mirror,
            )
        return freed

    def _mirror_closed_pages(
        self, sess: LiveSession, hashes: Sequence[bytes], *, end_snapshot: BoundarySnapshot | None = None,
    ) -> None:
        """Extract under the execution lock while the device buffers are still ours."""
        if self.tiered_kv is None or self.prefix_cache is None or not hashes:
            return
        try:
            worker = getattr(self, "_write_through_worker", None)
            if worker is not None and self._cache_environment.mirror_pages_per_close == 0:
                if getattr(self, "_extract_gkv_page_fn", None) is not None:
                    write_through.enqueue_turn(
                        worker, self.prefix_cache, hashes, sess.page_table, len(sess.token_ids),
                        self._extract_tier_page_dev, end_snapshot,
                    )
                return
            if self._async_snapshotter is not None and self._async_snapshotter.pending_count > 0:
                if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                    with self._exec_lock_released():
                        self._async_snapshotter.wait_for_hashes(hashes, timeout_s=0.015)
                else:
                    self._async_snapshotter.wait_for_hashes(hashes, timeout_s=0.015)
            allow_extract = self._cache_environment.mirror_pages_per_close > 0
            for idx, h in enumerate(hashes):
                ent = self.prefix_cache.get_entry(h)
                if ent is None or ent.phys_page != sess.page_table[idx]:
                    continue
                boundary_tokens = (idx + 1) * BLOCKSPEC_PAGE_SIZE
                snapshot = ent.snapshot
                if end_snapshot is not None and end_snapshot.boundary_tokens == boundary_tokens:
                    snapshot = end_snapshot
                try:
                    self.mirror_page_to_host_tier(
                        h, ent.phys_page, snapshot=snapshot, boundary_tokens=boundary_tokens,
                        allow_extract=allow_extract,
                    )
                except Exception as exc:
                    print(f"[kv mirror] post-close page mirror failed: {exc}", file=sys.stderr)
        except Exception as exc:
            print(f"[kv mirror] post-close mirror failed: {exc}", file=sys.stderr)

    @_serialize_engine_execution
    def close_session(
        self,
        session_id: str,
        *,
        commit_turn: bool = True,
        finish_reason: str | None = None,
        assistant_tool_names: Sequence[str] = (),
    ) -> None:
        is_probe = session_id == self._numerical_canary_probe_sid
        if not is_probe:
            self.drain_async_reclaims()
        sess = self.sessions.pop(session_id, None)
        if sess is None:
            return

        caller_pins_released = False
        handed_off = False
        n_cached = len(sess.cached_page_hashes)
        try:
            if is_probe:
                return
            ds_guard = getattr(self, "dspark_speedup_guard", None)
            if ds_guard is not None:
                ds_guard.drop_session(session_id)
            quest_cal = getattr(self, "quest_budget_calibrator", None)
            if quest_cal is not None:
                quest_cal.close_session(session_id)
            darb = getattr(self, "draft_arbitrator", None)
            if darb is not None:
                darb.clear_session(session_id)
            if not commit_turn or not sess.token_ids or getattr(sess, "pending_tier2_hashes", ()):
                return
            full_pages_close = len(sess.token_ids) // BLOCKSPEC_PAGE_SIZE
            if self.prefix_cache is not None and full_pages_close > 0:
                if len(sess.cached_page_hashes) >= full_pages_close:
                    turn_hashes: Sequence[bytes] = sess.cached_page_hashes[:full_pages_close]
                elif len(sess.precomputed_page_hashes) >= full_pages_close:
                    turn_hashes = sess.precomputed_page_hashes[:full_pages_close]
                else:
                    turn_hashes = self.prefix_cache.compute_page_hashes(sess.token_ids)
            else:
                turn_hashes = ()
            predictor = getattr(self, "think_time_predictor", None)
            if predictor is not None:
                eff_finish, think_deadline = predictor.observe_session_close(
                    sess, getattr(self, "tokenizer", None), page_hashes=turn_hashes,
                    finish_reason=finish_reason, assistant_tool_names=assistant_tool_names,
                )
            else:
                eff_finish, think_deadline = finish_reason or "stop", 0.0
            if not self.enable_turn_parking or not isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
                if self.prefix_cache is not None and turn_hashes and hasattr(
                    self.prefix_cache, "set_turn_think_window"
                ):
                    self.prefix_cache.set_turn_think_window(
                        turn_hashes, deadline=think_deadline, finish_reason=eff_finish
                    )
                self._mirror_closed_pages(sess, turn_hashes)
                return

            try:
                total = len(sess.token_ids)
                full_pages = total // BLOCKSPEC_PAGE_SIZE
                if self._async_turn_parker is not None:
                    dev_boundary = self._snap_extract_fn(self.slots, self.dkv, jnp.int32(sess.slot_id))
                    tail_phys = sess.page_table[full_pages] if total % BLOCKSPEC_PAGE_SIZE else None
                    tail_dev = (
                        self._extract_tier_page_dev(tail_phys)
                        if tail_phys is not None else None
                    )
                    use_async_wt = (
                        getattr(self, "_write_through_worker", None) is not None
                        and self._cache_environment.mirror_pages_per_close == 0
                    )
                    host_mirrors: tuple[tuple[int, Any], ...] = (
                        () if use_async_wt else write_through.capture_turn(
                            self.tiered_kv, self.prefix_cache, turn_hashes, sess.page_table,
                            self._cache_environment.mirror_pages_per_close, self._extract_tier_page_dev,
                        )
                    )
                    park_job = parking.PendingTurnParkJob(
                        session_id=session_id, slot_id=sess.slot_id,
                        token_ids=list(sess.token_ids), page_table=list(sess.page_table),
                        cached_page_hashes=list(sess.cached_page_hashes),
                        device_boundary_tuple=dev_boundary,
                        device_tail_tuple=tail_dev,
                        tail_phys_page=tail_phys, submitted_at=time.monotonic(),
                        host_mirror_pages=host_mirrors, page_hashes=tuple(turn_hashes),
                        finish_reason=eff_finish, tool_think_deadline=think_deadline,
                    )
                    self._async_turn_parker.submit(park_job)
                    handed_off = True
                    if use_async_wt:
                        self._mirror_closed_pages(sess, turn_hashes)
                    return

                if self._async_snapshotter is not None:
                    with self._exec_lock_released():
                        self._async_snapshotter.wait_for_hashes(sess.cached_page_hashes, timeout=0.015)
                end_snap = self.capture_slot_boundary(sess.slot_id, boundary_tokens=total)
                tail_snap = (
                    self.capture_subpage_tail(sess.page_table[full_pages], sess.token_ids, end_snap)
                    if total % BLOCKSPEC_PAGE_SIZE else None
                )
                released, _ = parking.commit_turn(
                    self.prefix_cache, sess.token_ids, sess.page_table, sess.cached_page_hashes,
                    turn_hashes, end_snap, tail_snap, eff_finish, think_deadline,
                )
                caller_pins_released = True
                self._free_pages.extend(released)
                self._mirror_closed_pages(sess, turn_hashes, end_snapshot=end_snap)
            except Exception as exc:
                print(f"[turn parking] close failed for {session_id}: {exc}", file=sys.stderr)
        finally:
            if not handed_off:
                try:
                    if not caller_pins_released:
                        if n_cached and self.prefix_cache is not None and not is_probe:
                            self.prefix_cache.release_pages(sess.cached_page_hashes)
                        self._free_pages.extend(sess.page_table[n_cached:])
                    staged_pins_close = getattr(sess, "staged_tier2_pins", None)
                    if staged_pins_close and self.prefix_cache is not None and not is_probe:
                        self.prefix_cache.release_pages(staged_pins_close)
                        staged_pins_close.clear()
                        sess.pending_tier2_hashes = ()
                    if not is_probe and isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
                        self._free_pages.extend(self.prefix_cache.drain_reclaimed_pages())
                finally:
                    self._free_slots.append(sess.slot_id)
            if not is_probe:
                self._replenish_mirrored_free_pages()

    def reserved_prefill_pages(self, *, exclude_session_id: str | None = None) -> int:
        """Count unallocated KV pages committed to admitted in-progress prefills (rolling window when Tier-2 active)."""
        return compute_rolling_prefill_reserved_pages(
            self.sessions,
            page_size=BLOCKSPEC_PAGE_SIZE,
            exclude_session_id=exclude_session_id,
            use_rolling_window=(getattr(self, "tiered_kv", None) is not None),
        )

    def _count_demotable_pinned_pages(self) -> int:
        if self.prefix_cache is None or self.tiered_kv is None:
            return 0
        cnt_fn = getattr(self.prefix_cache, "count_demotable_pinned_pages", None)
        if not callable(cnt_fn):
            return 0
        tier = self.tiered_kv
        return int(cnt_fn(tier.can_back_eviction))

    def _reclaim_for_growth(
        self, target: int, *, reserved: int, mirror_budget_ref: list[int] | None,
    ) -> None:
        """Drain pending transfers before asking the prefix cache to reclaim its own victims."""
        self.drain_async_reclaims()
        parker = self._async_turn_parker
        cache = self.prefix_cache
        if len(self._free_pages) >= target:
            return
        if parker is not None and parker.pending_count and (
            not reserved or cache is None or len(self._free_pages) + cache.evictable_page_count < target
        ):
            parker.flush()
            self.drain_async_reclaims()
        deficit = target - len(self._free_pages)
        if deficit <= 0 or cache is None:
            return
        if reserved:
            over = deficit - cache.evictable_page_count
            if over > 0 and over > self._count_demotable_pinned_pages():
                return
        budget = mirror_budget_ref if mirror_budget_ref is not None else [self._cache_environment.mirror_pages_per_evict]
        pages = self._evict_prefix_pages_with_tier2_mirror(
            deficit, mirror_budget_ref=budget, allow_mirrored_pinned_fallback=self.tiered_kv is not None,
        )
        self._free_pages.extend(pages)

    def _reset_quest_page(self, page: int) -> None:
        self.gkv = self._reset_quest_page_fn(self.gkv, jnp.int32(page))

    def ensure_pages(
        self,
        sess: LiveSession,
        total_tokens: int,
        *,
        mirror_budget_ref: list[int] | None = None,
        respect_prefill_reservations: bool = False,
    ) -> None:
        need = required_pages(total_tokens, self.max_context, self.max_pages_per_seq, BLOCKSPEC_PAGE_SIZE)
        extra = need - len(sess.page_table)
        if extra <= 0:
            return
        reserved = (
            self.reserved_prefill_pages(exclude_session_id=sess.session_id) if respect_prefill_reservations else 0
        )
        if len(self._free_pages) < extra + reserved:
            self._reclaim_for_growth(extra + reserved, reserved=reserved, mirror_budget_ref=mirror_budget_ref)
        grow_page_table(
            sess.session_id, sess.page_table, self._free_pages, extra=extra, reserved=reserved,
            reset_page=self._reset_quest_page if self._reset_quest_page_fn is not None else None,
        )

    def _ensure_initial_prefill_pages(
        self, sess: LiveSession, total_tokens: int, *, start_pos: int = 0
    ) -> None:
        """Validate total prompt capacity up front, allocating incrementally if eviction is needed."""
        need = required_pages(total_tokens, self.max_context, self.max_pages_per_seq, BLOCKSPEC_PAGE_SIZE)
        extra = max(0, need - len(sess.page_table))
        if extra <= len(self._free_pages):
            self.ensure_pages(sess, total_tokens)
            return
        # Drain async reclaims before validating upper-bound pool capacity.
        self.drain_async_reclaims()
        if extra <= len(self._free_pages):
            self.ensure_pages(sess, total_tokens)
            return
        # Preserve idle fail-fast when the full prompt cannot possibly fit even after evictions.
        if need > self.global_kv_pages:
            raise RuntimeError("Global KV page pool exhausted!")
        has_parker = self._async_turn_parker is not None and self._async_turn_parker.pending_count > 0
        has_parked = (
            isinstance(self.prefix_cache, TurnAwarePrefixCacheV3)
            and self.prefix_cache.parked_turn_count() > 0
        )
        evictable = (
            int(getattr(self.prefix_cache, "evictable_page_count", 0))
            if self.prefix_cache is not None
            else 0
        )
        demotable_pinned = self._count_demotable_pinned_pages()
        if not has_parker and not has_parked and extra > (len(self._free_pages) + evictable + demotable_pinned):
            raise KVPagePoolExhausted([sess.session_id], "Out of global KV pages (Global KV page pool exhausted!)")
        # Allocate only the initial chunk's pages (1-2 pages) so eviction + Tier-2 mirroring runs
        # incrementally per prefill chunk (~15-25 ms) instead of freezing decode for seconds!
        initial_tokens = min(total_tokens, max(start_pos + 1, start_pos + 2 * BLOCKSPEC_PAGE_SIZE))
        self.ensure_pages(sess, initial_tokens)

    @_serialize_engine_execution
    def park_incomplete_prefill_to_host(self, session_id: str) -> int:
        """Capture aligned `BoundarySnapshot`, mirror completed prefill pages to Tier-2, close session, and free HBM."""
        sess = self.sessions.get(session_id)
        if sess is None:
            return 0
        pending_t2 = getattr(sess, "pending_tier2_hashes", ())
        if pending_t2:
            restorable_pos = len(pending_t2) * BLOCKSPEC_PAGE_SIZE
            self.close_session(session_id, commit_turn=False)
            return restorable_pos
        snapper_pf = getattr(self, "_async_snapshotter", None)
        if snapper_pf is not None and snapper_pf.pending_count > 0:
            with self._exec_lock_released():
                snapper_pf.flush()
            sess = self.sessions.get(session_id)
            if sess is None:
                return 0

        raw_pos = int(sess.prefill_pos)
        aligned_pages = raw_pos // BLOCKSPEC_PAGE_SIZE
        aligned_pos = aligned_pages * BLOCKSPEC_PAGE_SIZE
        if aligned_pages <= 0 or len(sess.page_table) < aligned_pages:
            self.close_session(session_id, commit_turn=False)
            return 0

        tokens_src = sess.prefill_tokens if sess.prefill_tokens else sess.token_ids
        if len(sess.precomputed_page_hashes) >= aligned_pages:
            hashes = list(sess.precomputed_page_hashes[:aligned_pages])
        else:
            hashes = compute_page_hashes(tokens_src[:aligned_pos], page_size=BLOCKSPEC_PAGE_SIZE)

        aligned_snap: BoundarySnapshot | None = None
        if self.prefix_cache is not None and hashes:
            last_ent = self.prefix_cache.get_entry(hashes[-1])
            if last_ent is not None and last_ent.snapshot is not None:
                aligned_snap = (
                    last_ent.snapshot
                    if isinstance(last_ent.snapshot, BoundarySnapshot)
                    else decompress_boundary_snapshot(last_ent.snapshot)
                )
        if aligned_snap is None and raw_pos == aligned_pos:
            aligned_snap = self.capture_slot_boundary(sess.slot_id, boundary_tokens=aligned_pos)

        if self.prefix_cache is not None:
            for p_idx in range(len(sess.cached_page_hashes), aligned_pages):
                parent_h = hashes[p_idx - 1] if p_idx > 0 else None
                snap_p = aligned_snap if p_idx == aligned_pages - 1 else None
                old_phys = sess.page_table[p_idx]
                canon, deduped = self.prefix_cache.insert_or_pin_page(
                    parent_h, hashes[p_idx], old_phys, snapshot=snap_p
                )
                if deduped and canon != old_phys:
                    self._free_pages.append(old_phys)
                    sess.page_table[p_idx] = canon
                sess.cached_page_hashes.append(hashes[p_idx])
            if aligned_snap is not None and hashes:
                self.prefix_cache.set_snapshot(hashes[-1], aligned_snap)

        tier = self.tiered_kv
        if tier is not None and hashes:
            wt = getattr(self, "_write_through_worker", None)
            if wt is not None and wt.pending_count > 0:
                with self._exec_lock_released():
                    wt.wait_for_hashes(hashes, timeout_s=0.25)
                sess = self.sessions.get(session_id)
                if sess is None:
                    return aligned_pos
            ext_ok = getattr(self, "_extract_gkv_page_fn", None) is not None
            unmirrored: list[tuple[bytes, int, BoundarySnapshot | None, int]] = []
            for p_idx, h in enumerate(hashes):
                snap_p = aligned_snap if p_idx == aligned_pages - 1 else None
                bt_p = (p_idx + 1) * BLOCKSPEC_PAGE_SIZE
                ent_cur = self.prefix_cache.get_entry(h) if self.prefix_cache is not None else None
                if snap_p is None and ent_cur is not None and ent_cur.snapshot is not None:
                    snap_p = ent_cur.snapshot
                if tier.refresh_resident_page(h, snapshot=snap_p, boundary_tokens=bt_p):
                    try:
                        tier.mirror_page_async(h)
                    except Exception:
                        pass
                    continue
                if ext_ok and p_idx < len(sess.page_table):
                    phys_p = int(ent_cur.phys_page) if ent_cur is not None else int(sess.page_table[p_idx])
                    unmirrored.append((h, phys_p, snap_p, bt_p))
            if unmirrored:
                slice_sz = 16
                for s_start in range(0, len(unmirrored), slice_sz):
                    chunk = unmirrored[s_start : s_start + slice_sz]
                    dev_pages = [self._extract_tier_page_dev(phys_p) for _h, phys_p, _s, _bt in chunk]
                    host_pages = jax.device_get(dev_pages)
                    del dev_pages
                    for (h, _phys_p, snap_p, bt_p), host_page in zip(chunk, host_pages):
                        self._store_host_mirror(h, host_page, snapshot=snap_p, boundary_tokens=bt_p)

        self.close_session(session_id, commit_turn=False)
        if tier is not None and hashes:
            self._replenish_mirrored_free_pages(
                target_free=len(hashes),
                candidate_hashes=list(reversed(hashes)),
            )
        return aligned_pos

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

    def quiesce_compiles_for_cache_snapshot(self, timeout_s: float = 0.5):
        """Yield whether it is safe for the snapshot reader to copy the XLA cache."""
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

    def _commit_prefill_taps(self, taps, positions, slot_ids, valid_mask, write_phys, write_offs):
        metadata = self._put_replicated(
            np.asarray(positions, dtype=np.int32),
            np.asarray(slot_ids, dtype=np.int32),
            np.asarray(valid_mask, dtype=np.bool_),
            np.asarray(write_phys, dtype=np.int32),
            np.asarray(write_offs, dtype=np.int32),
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
        metadata: tuple[Any, ...] = (
            np.asarray(tok_ids, dtype=np.int32),
            np.asarray(q_positions, dtype=np.int32),
            np.asarray(slot_ids, dtype=np.int32),
            np.asarray(valid_batch, dtype=np.bool_),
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
        args = (*self._w_common, self.gkv, self.slots, *self._put_replicated(*metadata))
        program, _ = self._prefill_program(key, args)
        fn = _compiled_result(program)
        if logits_mode == "none":
            self.gkv, self.slots, greedy_ids, taps = fn(*args)
            return greedy_ids, None, None, taps, None
        self.gkv, self.slots, greedy_ids, top_vals, top_ids, taps = fn(*args)
        return greedy_ids, top_vals, top_ids, taps, None

    def set_numerical_canary_hook(self, hook: Callable[..., Any] | None) -> None:
        with self._hold_exec_lock("set_numerical_canary_hook"):
            self._numerical_canary_nan_hook = hook

    def _trip_live_nan_latch(
        self, *, source: str, session_id: str | None = None, detail: str = ""
    ) -> None:
        with self._hold_exec_lock("trip_live_nan_latch"):
            self.live_nan_events += 1
            hook = self._numerical_canary_nan_hook
        if hook is not None:
            try:
                hook(source=source, detail=detail, session_id=session_id)
            except Exception:
                # A broken reporter must not let a corrupt request continue.
                pass

    def _check_live_prefill_logits(
        self,
        top_vals_np: np.ndarray,
        greedy_id: int,
        *,
        source: str,
        session_id: str | None = None,
    ) -> None:
        if np.all(np.isfinite(top_vals_np)) and 0 <= int(greedy_id) < int(self.weights.unpadded_vocab_size):
            return
        detail = f"non-finite prefill logits or invalid greedy token ({greedy_id})"
        self._trip_live_nan_latch(source=source, session_id=session_id, detail=detail)
        raise RuntimeError(f"{source}: {detail}")

    def _check_live_emitted_tokens(
        self, emitted: Sequence[int], *, source: str, session_id: str | None = None
    ) -> None:
        vocab_size = int(self.weights.unpadded_vocab_size)
        for token in emitted:
            if not 0 <= int(token) < vocab_size:
                detail = f"invalid token ({token}) emitted by decode"
                self._trip_live_nan_latch(source=source, session_id=session_id, detail=detail)
                raise RuntimeError(f"{source}: {detail}")

    @staticmethod
    def _extract_canary_probe_metrics(
        top_vals_np: np.ndarray,
        top_ids_np: np.ndarray,
        greedy_id: int,
        *,
        unpadded_vocab_size: int,
        top_k: int = 8,
    ) -> tuple[tuple[int, ...], tuple[float, ...], bool, float]:
        raw_vals = np.asarray(top_vals_np, dtype=np.float64)
        raw_ids = np.asarray(top_ids_np)
        finite = np.isfinite(raw_vals)
        has_nonfinite = not np.all(finite) or not 0 <= greedy_id < unpadded_vocab_size
        valid = finite & (raw_vals > NEG_INF * 0.5) & (raw_ids >= 0) & (raw_ids < unpadded_vocab_size)
        if has_nonfinite or not np.any(valid):
            return (), (), True, float("nan")

        vals, ids = raw_vals[valid], raw_ids[valid]
        order = np.lexsort((ids, -vals))
        # Keep the first (highest scoring) occurrence of each ID, in ranked order.
        _, first = np.unique(ids[order], return_index=True)
        order = order[np.sort(first)]
        vals, ids = vals[order], ids[order]
        logit_l2_norm = float(np.linalg.norm(vals))
        shifted = vals - np.max(vals)
        logprobs = shifted - np.log(np.sum(np.exp(shifted)))
        has_nonfinite = not np.isfinite(logit_l2_norm) or not np.all(np.isfinite(logprobs))
        k = max(1, int(top_k))
        return tuple(map(int, ids[:k])), tuple(map(float, logprobs[:k])), has_nonfinite, logit_l2_norm

    def run_numerical_canary_probe(
        self, prompt_tokens: Sequence[int], top_k: int = 8, *, skip_if_busy: bool = False
    ) -> tuple[tuple[int, ...], tuple[float, ...], bool, float] | None:
        """Run a fresh target-only prefill without publishing any cache entries."""
        with self._hold_exec_lock("run_numerical_canary_probe"):
            if skip_if_busy and (
                self.sessions or not self._free_slots
                or any(worker is not None and worker.pending_count for worker in (
                    self._async_turn_parker, getattr(self, "_async_snapshotter", None),
                ))
            ):
                return None
            tokens = [int(t) for t in prompt_tokens]
            total = len(tokens)
            if not 0 < total <= self.max_context:
                raise ValueError(f"Canary prompt length must be in [1, {self.max_context}], got {total}")

            probe_sid = f"__numerical_canary_{uuid.uuid4().hex[:8]}__"
            self._numerical_canary_probe_sid = probe_sid
            try:
                sess = self.open_session(probe_sid)
                self.ensure_pages(sess, total)
                pos = 0
                while pos < total:
                    rem = total - pos
                    n_valid, padded_chunk = plan_next_prefill_chunk(
                        pos, total, page_size=BLOCKSPEC_PAGE_SIZE, buckets=self.PREFILL_CHUNKS,
                        align_to_page_boundary=False,
                    )
                    processed_pages = (pos + n_valid + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                    pb = self._choose_page_bucket([sess], override_pages=processed_pages)
                    is_last = n_valid == rem
                    if is_last:
                        # Pin the final chunk bucket chosen at boot so periodic idle probes always
                        # execute the exact same compiled XLA/Pallas tile shape as the boot baseline
                        # (e.g. Q=256 both at boot and after background warmup compiles Q=64).
                        pinned_chunks = getattr(self, "_canary_last_chunks", None)
                        if pinned_chunks is None:
                            pinned_chunks = {}
                            self._canary_last_chunks = pinned_chunks
                        pin_key = (total, pb)
                        pinned_q = pinned_chunks.get(pin_key)
                        if pinned_q is not None:
                            padded_chunk = pinned_q
                        else:
                            padded_chunk = min(
                                (q for q in self.PREFILL_CHUNKS if q >= rem
                                 and (q > 1, 1, q, pb, PREFILL_LOGITS_MODE, True) in self._prefill_compiled),
                                default=padded_chunk,
                            )
                            pinned_chunks[pin_key] = padded_chunk

                    batch = build_padded_prefill_batch(
                        tokens, pos, n_valid, padded_chunk, sess.page_table, page_size=BLOCKSPEC_PAGE_SIZE,
                    )
                    greedy, tv, ti, _, _ = self._run_forward_raw(
                        is_prefill=(padded_chunk > 1),
                        tok_ids=batch.tok_ids,
                        q_positions=batch.q_positions,
                        slot_ids=np.asarray([sess.slot_id], dtype=np.int32),
                        valid_batch=np.asarray([True], dtype=np.bool_),
                        block_tables=self._build_bt_array([sess], pb, limit_pages=processed_pages),
                        seq_lens=batch.seq_lens,
                        write_phys=batch.write_phys,
                        write_offs=batch.write_offs,
                        logits_mode=PREFILL_LOGITS_MODE,
                        valid_tok_mask=batch.valid_tok_mask,
                        n_valid_tokens=batch.n_valid_arr,
                    )
                    pos += n_valid

                return self._extract_canary_probe_metrics(
                    np.asarray(tv)[0, -1], np.asarray(ti)[0, -1], int(np.asarray(greedy)[0, -1]),
                    unpadded_vocab_size=int(self.weights.unpadded_vocab_size), top_k=top_k,
                )
            finally:
                try:
                    self.close_session(probe_sid, commit_turn=False)
                finally:
                    self._numerical_canary_probe_sid = None

    def _match_and_bind_prefix_cache(
        self,
        sess: LiveSession,
        prompt_tokens: list[int],
        cand_hashes: Sequence[bytes] | None,
        *,
        already_waited: bool = False,
    ) -> None:
        """Bind resident prefix cache pages, boundary snapshot, and initial suffix pages onto `sess`."""
        try:
            if self.prefix_cache is not None:
                plan = plan_prefix_replay_and_snapshot_targets(
                    self.prefix_cache,
                    prompt_tokens,
                    page_size=BLOCKSPEC_PAGE_SIZE,
                    precomputed_hashes=cand_hashes,
                )
                sess.snapshot_target_pages = plan.snapshot_target_pages
                sess.precomputed_page_hashes = tuple(plan.page_hashes)

                if isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
                    if self._async_turn_parker is not None:
                        if (not already_waited) and self._async_turn_parker.pending_count > 0:
                            def _wait_park_bounded() -> bool:
                                assert self._async_turn_parker is not None
                                try:
                                    return bool(
                                        self._async_turn_parker.wait_if_matching(
                                            prompt_tokens,
                                            page_size=BLOCKSPEC_PAGE_SIZE,
                                            timeout=BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S,
                                        )
                                    )
                                except TypeError:
                                    try:
                                        return bool(
                                            self._async_turn_parker.wait_if_matching(
                                                prompt_tokens,
                                                page_size=BLOCKSPEC_PAGE_SIZE,
                                                timeout_s=BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S,
                                            )
                                        )
                                    except TypeError:
                                        return False
                                except TimeoutError:
                                    return False

                            if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                                with self._exec_lock_released():
                                    matched_park = _wait_park_bounded()
                            else:
                                matched_park = _wait_park_bounded()
                            if matched_park:
                                self.drain_async_reclaims()
                        else:
                            self.drain_async_reclaims()
                    pmatch = self.prefix_cache.match_prompt(
                        prompt_tokens, precomputed_hashes=plan.page_hashes
                    )
                    if pmatch.matched_tokens > 0 and pmatch.boundary_snapshot is not None:
                        if not self.boundary_dspark_compatible(
                            pmatch.boundary_snapshot, pmatch.tail_snapshot
                        ):
                            self.prefix_cache.release_pages(pmatch.page_hashes)
                        else:
                            sess.page_table = list(pmatch.phys_pages)
                            sess.cached_page_hashes = list(pmatch.page_hashes)
                            if self.tiered_kv is not None:
                                self.tiered_kv.touch_pages(sess.cached_page_hashes)
                            ttp = getattr(self, "think_time_predictor", None)
                            if ttp is not None and sess.cached_page_hashes:
                                ttp.record_next_turn_arrived_for_prefix(sess.cached_page_hashes)
                            self._ensure_initial_prefill_pages(
                                sess, len(prompt_tokens), start_pos=pmatch.matched_tokens
                            )
                            if pmatch.tail_snapshot is not None:
                                tail_page_idx = pmatch.matched_pages
                                self.restore_subpage_tail(sess.page_table[tail_page_idx], pmatch.tail_snapshot)
                            self.restore_slot_boundary(sess.slot_id, pmatch.boundary_snapshot)
                            sess.prefill_pos = pmatch.matched_tokens
                            sess.dspark_pos = pmatch.matched_tokens
                            sess.prefill_tokens = list(prompt_tokens)
                            return
                else:
                    if (
                        (not already_waited)
                        and self._async_snapshotter is not None
                        and plan.page_hashes
                        and self._async_snapshotter.pending_count > 0
                    ):
                        def _wait_snap_bounded() -> None:
                            assert self._async_snapshotter is not None
                            try:
                                self._async_snapshotter.wait_for_hashes(
                                    plan.page_hashes, timeout=BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S
                                )
                            except TimeoutError:
                                pass

                        if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                            with self._exec_lock_released():
                                _wait_snap_bounded()
                        else:
                            _wait_snap_bounded()
                    match = self.prefix_cache.match_prefix(prompt_tokens)
                    if match.matched_pages > 0 and match.snapshot is not None:
                        if not self.boundary_dspark_compatible(match.snapshot):
                            self.prefix_cache.release_pages(match.page_hashes)
                        else:
                            sess.page_table = list(match.phys_pages)
                            sess.cached_page_hashes = list(match.page_hashes)
                            if self.tiered_kv is not None:
                                self.tiered_kv.touch_pages(sess.cached_page_hashes)
                            ttp = getattr(self, "think_time_predictor", None)
                            if ttp is not None and sess.cached_page_hashes:
                                ttp.record_next_turn_arrived_for_prefix(sess.cached_page_hashes)
                            self.restore_slot_boundary(sess.slot_id, match.snapshot)
                            sess.prefill_pos = match.matched_tokens
                            sess.dspark_pos = match.matched_tokens
            sess.prefill_pos = int(sess.prefill_pos)
            sess.dspark_pos = int(sess.dspark_pos)
            self._ensure_initial_prefill_pages(sess, len(prompt_tokens), start_pos=sess.prefill_pos)
            sess.prefill_tokens = list(prompt_tokens)
        finally:
            staged_pins_bind = getattr(sess, "staged_tier2_pins", None)
            if staged_pins_bind and self.prefix_cache is not None:
                self.prefix_cache.release_pages(staged_pins_bind)
                staged_pins_bind.clear()

    def begin_prefill(
        self,
        session_id: str,
        prompt_tokens: list[int],
        *,
        tenant_id: str = "default",
        precomputed_hashes: Sequence[bytes] | None = None,
        vision_spans: tuple[tuple[int, int, Any], ...] = (),
    ) -> LiveSession:
        """Open a session, reuse cached/parked/pinned/Host-offloaded prefixes + boundary snapshot, and allocate suffix pages."""
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if len(prompt_tokens) > self.max_context:
            raise ValueError(f"Prompt length {len(prompt_tokens)} exceeds max_context={self.max_context}")
        cand_hashes: list[bytes] = []
        if self.prefix_cache is not None:
            wait_deadline = time.monotonic() + BEGIN_PREFILL_ASYNC_WAIT_BUDGET_S
            num_full_p = len(prompt_tokens) // BLOCKSPEC_PAGE_SIZE
            if precomputed_hashes is not None and len(precomputed_hashes) >= num_full_p:
                cand_hashes = list(precomputed_hashes[:num_full_p])
            elif num_full_p > 0:
                cand_hashes = compute_page_hashes(prompt_tokens, page_size=BLOCKSPEC_PAGE_SIZE)
            if (
                self._async_snapshotter is not None
                and cand_hashes
                and self._async_snapshotter.pending_count > 0
            ):
                snap_rem = min(
                    BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S,
                    max(0.0, wait_deadline - time.monotonic()),
                )
                try:
                    self._async_snapshotter.wait_for_hashes(
                        cand_hashes, timeout=snap_rem
                    )
                except TimeoutError:
                    pass
            if (
                isinstance(self.prefix_cache, TurnAwarePrefixCacheV3)
                and self._async_turn_parker is not None
                and self._async_turn_parker.pending_count > 0
            ):
                park_rem = max(0.0, wait_deadline - time.monotonic())
                try:
                    self._async_turn_parker.wait_if_matching(
                        prompt_tokens,
                        page_size=BLOCKSPEC_PAGE_SIZE,
                        timeout=park_rem,
                    )
                except TypeError:
                    try:
                        self._async_turn_parker.wait_if_matching(
                            prompt_tokens,
                            page_size=BLOCKSPEC_PAGE_SIZE,
                            timeout_s=park_rem,
                        )
                    except (TypeError, TimeoutError):
                        pass
                except TimeoutError:
                    pass
            wt_pre = getattr(self, "_write_through_worker", None)
            if (
                self.tiered_kv is not None
                and wt_pre is not None
                and cand_hashes
                and wt_pre.pending_count > 0
            ):
                wt_rem = min(0.005, max(0.0, wait_deadline - time.monotonic()))
                if wt_rem > 0.0:
                    try:
                        wt_pre.wait_for_hashes(cand_hashes, timeout_s=wt_rem)
                    except TimeoutError:
                        pass
        with self._hold_exec_lock("begin_prefill"):
            sess = self.open_session(session_id)
            eff_tenant = (tenant_id or "default").strip() or "default"
            sess.tenant_id = eff_tenant
            sess.prompt_token_count = len(prompt_tokens)
            sess.grammar_observed_count = len(prompt_tokens)
            sess.vision_spans = tuple(vision_spans)
            kv_router = getattr(self, "kv_precision_router", None)
            if kv_router is not None:
                try:
                    kv_router.select_precision(
                        prompt_tokens=len(prompt_tokens),
                        page_size=BLOCKSPEC_PAGE_SIZE,
                        free_hbm_ratio=len(self._free_pages) / max(1, self.global_kv_pages),
                    )
                except Exception:
                    pass
            try:
                if self.prefix_cache is not None and self.tiered_kv is not None:
                    eff_hashes = cand_hashes or precomputed_hashes
                    t2_hashes, missing_t2 = self._find_deepest_tier2_restore_hashes(
                        prompt_tokens, precomputed_hashes=eff_hashes, allow_wait=False
                    )
                    if t2_hashes and missing_t2 > 0:
                        # Always pace large Tier-2 restores (`>16` pages) in 16-page slices across
                        # prefill steps—even when `len(self.sessions) == 1`—so `begin_prefill` never
                        # holds `_exec_lock` for 1.6s+ and stalls requests arriving 1ms later!
                        if missing_t2 > H2D_RESTORE_BATCH_PAGES:
                            _, done_t2 = self._restore_host_pages_bounded(
                                t2_hashes,
                                max_restore_pages=H2D_RESTORE_BATCH_PAGES,
                                staged_pins=sess.staged_tier2_pins,
                            )
                            if not done_t2:
                                sess.pending_tier2_hashes = t2_hashes
                                sess.precomputed_page_hashes = tuple(cand_hashes)
                                sess.prefill_tokens = list(prompt_tokens)
                                sess.prefill_pos = len(t2_hashes) * BLOCKSPEC_PAGE_SIZE
                                sess.dspark_pos = sess.prefill_pos
                                return sess
                        else:
                            self._restore_host_pages_bounded(t2_hashes, max_restore_pages=None)
                self._match_and_bind_prefix_cache(
                    sess,
                    prompt_tokens,
                    (cand_hashes or precomputed_hashes),
                    already_waited=True,
                )
            except Exception:
                self.close_session(session_id, commit_turn=False)
                raise
            return sess

    def _is_prefill_shape_warm(
        self, batch: int, q_len: int, pb: int, *, has_vision: bool = False
    ) -> bool:
        has_commit = (
            getattr(self, "dspark_weights", None) is not None
            and getattr(self, "dkv", None) is not None
            and getattr(self, "_dspark_commit_fn", None) is not None
        )
        pf_key: tuple[Any, ...] = (q_len > 1, batch, q_len, pb, PREFILL_LOGITS_MODE, True)
        if has_vision:
            pf_key = pf_key + ("vision",)
        pf_compiled = getattr(self, "_prefill_compiled", ())
        commit_compiled = getattr(self, "_prefill_commit_compiled", ())
        return (
            pf_key in pf_compiled
            and (not has_commit or (batch, q_len) in commit_compiled)
        )

    @staticmethod
    def _assemble_chunk_vision_embd(
        vision_spans: Sequence[tuple[int, int, Any]],
        c_start: int,
        c_end: int,
        padded_chunk: int,
    ) -> np.ndarray | None:
        if not vision_spans:
            return None
        overlapping = [sp for sp in vision_spans if int(sp[0]) < c_end and int(sp[1]) > c_start]
        if not overlapping:
            return None
        first_arr = np.asarray(overlapping[0][2])
        feat_dim = int(first_arr.shape[-1]) if first_arr.ndim >= 2 else HIDDEN_SIZE
        vis_chunk = np.zeros((1, padded_chunk, feat_dim), dtype=jnp.bfloat16)
        for s_beg_raw, s_end_raw, emb_raw in overlapping:
            s_beg = int(s_beg_raw)
            s_end = int(s_end_raw)
            ov_beg = max(c_start, s_beg)
            ov_end = min(c_end, s_end)
            if ov_end <= ov_beg:
                continue
            emb_arr = np.asarray(emb_raw)
            vis_chunk[0, ov_beg - c_start : ov_end - c_start] = emb_arr[
                ov_beg - s_beg : ov_end - s_beg
            ].astype(jnp.bfloat16)
        return vis_chunk

    def _restore_prefill_prefix(self, sess: LiveSession, max_pages: int | None) -> bool:
        """Rebind the prompt only once all in-flight Tier-2 pages are ready."""
        if not sess.pending_tier2_hashes:
            return True
        _, complete = self._restore_host_pages_bounded(
            sess.pending_tier2_hashes, max_restore_pages=max_pages, staged_pins=sess.staged_tier2_pins,
        )
        if not complete:
            return False
        planned = sess.prefill_pos
        sess.prefill_pos = sess.dspark_pos = 0
        try:
            self._match_and_bind_prefix_cache(
                sess, list(sess.prefill_tokens), sess.precomputed_page_hashes or None,
            )
        except KVPagePoolExhausted:
            # Prefix matching acquires pins before reserving the suffix. Return
            # this attempt's ownership, not the cached pages themselves.
            if self.prefix_cache is not None and sess.cached_page_hashes:
                self.prefix_cache.release_pages(sess.cached_page_hashes)
            self._free_pages.extend(sess.page_table[len(sess.cached_page_hashes):])
            sess.page_table.clear()
            sess.cached_page_hashes.clear()
            sess.prefill_pos = sess.dspark_pos = planned
            raise
        sess.pending_tier2_hashes = ()
        return True

    def _next_prefill_slice(
        self, sess: LiveSession, temperature: float = 0.0, top_p: float = 0.95,
        max_chunk_tokens: int | None = None,
    ) -> SessionPrefillSlicePlan:
        if sess.prefill_pos >= len(sess.prefill_tokens):
            raise RuntimeError(f"Session {sess.session_id!r} has no remaining prefill tokens")
        return plan_session_prefill_slice(
            sess.session_id, sess.slot_id, sess.prefill_pos, len(sess.prefill_tokens),
            snapshot_target_pages=sess.snapshot_target_pages,
            align_to_page_boundary=self.prefix_cache is not None,
            buckets=self.PREFILL_CHUNKS, page_size=BLOCKSPEC_PAGE_SIZE,
            max_chunk_tokens=max_chunk_tokens, temperature=temperature, top_p=top_p,
        )

    @_serialize_engine_execution
    def prefill_one_chunk(
        self,
        session_id: str,
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_chunk_tokens: int | None = None,
    ) -> tuple[int, int | None]:
        """Run ONE padded prefill chunk (`16..2048` tokens; tails complete in 1 pass!).

        Returns `(chunk_tokens, first_generated_token_or_None)`. When `first_token` is not `None`,
        prefill is complete and `sess.token_ids` holds the full prompt.
        """
        sess = self.sessions[session_id]
        if not self._restore_prefill_prefix(sess, H2D_RESTORE_BATCH_PAGES):
            return 1, None
        sl = self._next_prefill_slice(sess, temperature, top_p, max_chunk_tokens)
        pos, n_valid, padded_chunk = sl.pos, sl.n_valid, sl.padded_chunk
        self.ensure_pages(sess, pos + n_valid)
        processed_pages = (pos + n_valid + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        pb = self._choose_page_bucket([sess], override_pages=processed_pages)
        bt = self._build_bt_array([sess], pb, limit_pages=processed_pages)
        vspans_sess = getattr(sess, "vision_spans", ())
        has_vis_chunk = bool(
            vspans_sess and any(int(sp[0]) < pos + n_valid and int(sp[1]) > pos for sp in vspans_sess)
        )
        # While secondary background warmup is still compiling smaller buckets (e.g. Q=1024/512/256),
        # require BOTH `_prefill_compiled` (matching `has_vision`) AND `_prefill_commit_compiled`
        # (when DSpark is active), otherwise pad up to the smallest fully warmed bucket >= n_valid!
        if (
            (getattr(self, "_prefill_compiled", ()) or getattr(self, "_prefill_commit_compiled", ()))
            and not self._is_prefill_shape_warm(1, padded_chunk, pb, has_vision=has_vis_chunk)
        ):
            padded_chunk = min(
                (
                    q
                    for q in self.PREFILL_CHUNKS
                    if q >= n_valid and self._is_prefill_shape_warm(1, q, pb, has_vision=has_vis_chunk)
                ),
                default=padded_chunk,
            )
        batch = build_padded_prefill_batch(
            sess.prefill_tokens,
            pos,
            n_valid,
            padded_chunk,
            sess.page_table,
            page_size=BLOCKSPEC_PAGE_SIZE,
        )
        vis_chunk = self._assemble_chunk_vision_embd(
            vspans_sess,
            pos,
            pos + n_valid,
            padded_chunk,
        )

        return self._execute_prefill(
            (sl,), batch, slot_ids=np.asarray([sess.slot_id], dtype=np.int32),
            valid_batch=np.asarray([True], dtype=np.bool_), block_tables=bt, vision_embd=vis_chunk,
        )[0]

    def _execute_prefill(
        self,
        slices: Sequence[SessionPrefillSlicePlan],
        batch: PaddedPrefillBatch | MultiSessionPaddedPrefillBatch,
        *,
        slot_ids: np.ndarray,
        valid_batch: np.ndarray,
        block_tables: np.ndarray,
        vision_embd: Any = None,
    ) -> list[tuple[int, int | None]]:
        """Validate the entire pass before publishing any row's progress or snapshots."""
        greedy, tv, ti, taps, _ = self._run_forward_raw(
            is_prefill=batch.tok_ids.shape[1] > 1,
            tok_ids=batch.tok_ids,
            q_positions=batch.q_positions,
            slot_ids=slot_ids,
            valid_batch=valid_batch,
            block_tables=block_tables,
            seq_lens=batch.seq_lens,
            write_phys=batch.write_phys,
            write_offs=batch.write_offs,
            logits_mode=PREFILL_LOGITS_MODE,
            valid_tok_mask=batch.valid_tok_mask,
            n_valid_tokens=batch.n_valid_arr,
            vision_embd=vision_embd,
        )
        # Intermediate chunks need no readback. Check all final rows before committing taps.
        completes = any(sl.completes_prompt for sl in slices)
        if completes:
            greedy_np, tv_np = np.asarray(greedy), np.asarray(tv)
            for row, sl in enumerate(slices):
                if sl.completes_prompt:
                    self._check_live_prefill_logits(
                        tv_np[row, -1], int(greedy_np[row, -1]), session_id=sl.session_id,
                        source="prefill" if len(slices) == 1 else "prefill_batched",
                    )

        commit_draft = (
            self.dkv is not None and self._dspark_commit_fn is not None and self._dspark_arrs is not None
        )
        if commit_draft:
            self._commit_prefill_taps(
                taps, batch.q_positions, slot_ids, valid_batch[:, None] & batch.valid_tok_mask,
                batch.write_phys, batch.write_offs,
            )
        if completes:
            ti_np = np.asarray(ti)

        results = []
        for row, sl in enumerate(slices):
            sess = self.sessions[sl.session_id]
            sess.prefill_pos = sl.pos + sl.n_valid
            if commit_draft:
                sess.dspark_pos = sess.prefill_pos
            self.total_prefill_tokens += sl.n_valid
            # Page hashing must still see the original prompt before ownership passes to decode.
            self._register_completed_prefill_pages(sess, sess.prefill_pos)
            first = None
            if sl.completes_prompt:
                sess.token_ids, sess.prefill_tokens = sess.prefill_tokens, []
                first = self._sample_from_topk(
                    tv_np[row, -1], ti_np[row, -1], int(greedy_np[row, -1]),
                    temperature=sl.temperature, top_p=sl.top_p,
                )
            results.append((sl.n_valid, first))
        return results

    def _register_completed_prefill_pages(self, sess: LiveSession, pos: int) -> None:
        if self.prefix_cache is None or (pos % BLOCKSPEC_PAGE_SIZE != 0):
            return
        full_pages_done = pos // BLOCKSPEC_PAGE_SIZE
        while len(sess.cached_page_hashes) < full_pages_done:
            cur_p_idx = len(sess.cached_page_hashes)
            end_pos = (cur_p_idx + 1) * BLOCKSPEC_PAGE_SIZE
            parent_hash = sess.cached_page_hashes[-1] if sess.cached_page_hashes else None
            if cur_p_idx < len(sess.precomputed_page_hashes):
                page_hash = sess.precomputed_page_hashes[cur_p_idx]
            else:
                page_tokens = sess.prefill_tokens[end_pos - BLOCKSPEC_PAGE_SIZE : end_pos]
                page_hash = hash_page(parent_hash, page_tokens, page_size=BLOCKSPEC_PAGE_SIZE)

            want_snap = (end_pos == pos) and should_capture_boundary_snapshot_v3(
                end_pos,
                sess.snapshot_target_pages,
                page_size=BLOCKSPEC_PAGE_SIZE,
            )
            old_phys = sess.page_table[cur_p_idx]
            pending = None
            if want_snap and self._async_snapshotter is not None:
                pending = self._async_snapshotter.submit_boundary_snapshot(
                    page_hash,
                    self.slots,
                    self.dkv,
                    sess.slot_id,
                    end_pos,
                    parent_hash=parent_hash,
                    phys_page=old_phys,
                    timeout_s=0.005,
                )
                canon_phys = pending.canonical_phys_page
                deduped = pending.deduped
            else:
                snap = (
                    self.capture_slot_boundary(sess.slot_id, boundary_tokens=end_pos)
                    if want_snap
                    else None
                )
                canon_phys, deduped = self.prefix_cache.insert_or_pin_page(
                    parent_hash, page_hash, old_phys, snapshot=snap
                )
            if deduped and canon_phys is not None and canon_phys != old_phys:
                self._free_pages.append(old_phys)
                sess.page_table[cur_p_idx] = canon_phys
            if want_snap and (pending is None or not getattr(pending, "dropped", False)):
                sess.last_snapshot_committed_page = cur_p_idx + 1
            sess.cached_page_hashes.append(page_hash)
            wt = getattr(self, "_write_through_worker", None)
            if (
                wt is not None
                and self.tiered_kv is not None
                and getattr(self, "_extract_gkv_page_fn", None) is not None
            ):
                phys_to_mirror = int(sess.page_table[cur_p_idx])
                ent_cur = self.prefix_cache.get_entry(page_hash)
                ent_snap = ent_cur.snapshot if ent_cur is not None else None
                wt.submit_page(
                    page_hash,
                    lambda _p=phys_to_mirror: self._extract_tier_page_dev(_p),
                    snapshot=ent_snap,
                    boundary_tokens=end_pos,
                )

    def can_coalesce_prefill_sessions(self, session_ids: Sequence[str]) -> bool:
        """Return True iff `session_ids` can execute as ONE warm `B=4` text coalesced prefill pass."""
        if len(session_ids) < 2 or self.max_slots < COALESCED_BATCH_SIZE:
            return False
        eff_q_buckets = coalesced_q_buckets(self.max_context)
        if not eff_q_buckets:
            return False
        max_short_q = min(max(eff_q_buckets), self.max_context)
        slices = []
        active_sess = []
        for sid in session_ids:
            sess = self.sessions.get(sid)
            if (
                sess is None
                or getattr(sess, "pending_tier2_hashes", ())
                or not sess.prefill_tokens
                or sess.prefill_pos >= len(sess.prefill_tokens)
            ):
                return False
            sl = self._next_prefill_slice(sess)
            if sl.n_valid > max_short_q:
                return False
            vspans = getattr(sess, "vision_spans", ())
            c_s, c_e = sl.pos, sl.pos + sl.n_valid
            if any(int(sp[0]) < c_e and int(sp[1]) > c_s for sp in vspans) or any(
                int(t) < 0 for t in sess.prefill_tokens[c_s:c_e]
            ):
                return False
            slices.append(sl)
            active_sess.append(sess)
        if len(slices) > COALESCED_BATCH_SIZE:
            return False
        if getattr(self, "_prefill_compiled", ()) or getattr(self, "_prefill_commit_compiled", ()):
            max_pages_needed = max(
                (sl.pos + sl.n_valid + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                for sl in slices
            )
            pb = self._choose_page_bucket(active_sess, override_pages=max_pages_needed)
            max_n_valid = max(sl.n_valid for sl in slices)
            cand_q = min((q for q in eff_q_buckets if q >= max_n_valid), default=max(eff_q_buckets))
            if not self._is_prefill_shape_warm(COALESCED_BATCH_SIZE, cand_q, pb, has_vision=False):
                return False
        return True

    @_serialize_engine_execution
    def prefill_batched_chunks(
        self,
        session_ids: Sequence[str],
        *,
        temperatures: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
        top_p: float = 0.95,
        max_total_tokens: int = 2048,
        max_fallback_forwards: int | None = None,
    ) -> list[tuple[int, int | None]]:
        """Coalesce multiple waiting session prefills into shared-weight `(B=4, Q in {256, 512})` passes.

        Prioritizes short interactive suffixes (`<= 512` tokens, e.g. multi-session tool-call returns
        after hitting `TurnAwarePrefixCacheV3`), executing up to 4 sessions in ONE TPU forward pass,
        and steps any larger multi-page prompts cleanly via `prefill_one_chunk`.
        """
        n_req = len(session_ids)
        if n_req == 0:
            return []
        temps = list(temperatures) if temperatures is not None else [0.0] * n_req
        tps = list(top_ps) if top_ps is not None else [top_p] * n_req
        if n_req == 1 or self.max_slots < COALESCED_BATCH_SIZE:
            return [
                self.prefill_one_chunk(sid, temperature=t, top_p=tp)
                for sid, t, tp in zip(session_ids, temps, tps)
            ]

        plans = []
        idx_by_sid: dict[str, int] = {}
        for idx, (sid, t, tp) in enumerate(zip(session_ids, temps, tps)):
            sess = self.sessions[sid]
            self._restore_prefill_prefix(sess, max_pages=None)
            idx_by_sid[sid] = idx
            plans.append(self._next_prefill_slice(sess, t, tp))

        eff_q_buckets = coalesced_q_buckets(self.max_context)
        max_short_q = min(max(eff_q_buckets), self.max_context)
        text_only_plans = []
        vis_plans = []
        for sl in plans:
            s_obj = self.sessions[sl.session_id]
            vspans = getattr(s_obj, "vision_spans", ())
            c_s, c_e = sl.pos, sl.pos + sl.n_valid
            has_vis_slice = any(int(sp[0]) < c_e and int(sp[1]) > c_s for sp in vspans) or any(
                int(t) < 0 for t in s_obj.prefill_tokens[c_s:c_e]
            )
            if has_vis_slice:
                vis_plans.append(sl)
            else:
                text_only_plans.append(sl)
        short_group, rest_group = select_coalesced_prefill_group(
            text_only_plans,
            max_group_size=COALESCED_BATCH_SIZE,
            max_chunk_tokens=max_short_q,
        )
        rest_group = list(vis_plans) + list(rest_group)
        results: list[tuple[int, int | None] | None] = [None] * n_req

        can_run_coalesced = False
        if len(short_group) >= 2:
            active_sess = [self.sessions[sl.session_id] for sl in short_group]
            max_pages_needed = max(
                (sl.pos + sl.n_valid + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                for sl in short_group
            )
            pb = self._choose_page_bucket(active_sess, override_pages=max_pages_needed)
            max_n_valid = max(sl.n_valid for sl in short_group)
            cand_q = min((q for q in eff_q_buckets if q >= max_n_valid), default=max(eff_q_buckets))
            can_run_coalesced = not (
                (getattr(self, "_prefill_compiled", ()) or getattr(self, "_prefill_commit_compiled", ()))
                and not self._is_prefill_shape_warm(COALESCED_BATCH_SIZE, cand_q, pb)
            )

        if len(short_group) >= 2 and can_run_coalesced:
            for sl, s in zip(short_group, active_sess):
                self.ensure_pages(s, sl.pos + sl.n_valid)
            mbatch = build_multi_session_padded_prefill_batch(
                short_group,
                {s.session_id: s.prefill_tokens for s in active_sess},
                {s.session_id: s.page_table for s in active_sess},
                page_bucket=pb,
                b_pad=COALESCED_BATCH_SIZE,
                q_buckets=eff_q_buckets,
                page_size=BLOCKSPEC_PAGE_SIZE,
            )
            committed = self._execute_prefill(
                short_group, mbatch, slot_ids=mbatch.slot_ids,
                valid_batch=mbatch.valid_batch, block_tables=mbatch.block_tables,
            )
            for sl, result in zip(short_group, committed):
                results[idx_by_sid[sl.session_id]] = result
            spent_tokens = sum(sl.n_valid for sl in short_group)
        else:
            rest_group = list(short_group) + list(rest_group)
            spent_tokens = 0

        fallback_dispatched = 0
        for sl in rest_group:
            if max_fallback_forwards is not None and fallback_dispatched >= int(max_fallback_forwards):
                results[idx_by_sid[sl.session_id]] = (0, None)
                continue
            if spent_tokens > 0 and spent_tokens >= int(max_total_tokens):
                # Never stall decode with degenerate 16-token full-weight passes once token budget is spent.
                results[idx_by_sid[sl.session_id]] = (0, None)
                continue
            rem_budget = max(16, int(max_total_tokens) - spent_tokens)
            cn, ftok = self.prefill_one_chunk(
                sl.session_id,
                temperature=sl.temperature,
                top_p=sl.top_p,
                max_chunk_tokens=rem_budget if spent_tokens > 0 else min(int(max_total_tokens), 2048),
            )
            fallback_dispatched += 1
            spent_tokens += cn
            results[idx_by_sid[sl.session_id]] = (cn, ftok)

        return [r if r is not None else (0, None) for r in results]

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
                self.dkv = _compiled_result(commit)(
                    self._dspark_arrs, self.dkv, result[-1], metadata[1], metadata[2],
                    metadata[8], metadata[6], metadata[7],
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

    def warmup_shapes(
        self, *, tier: str = "all", max_compile_workers: int | None = None, run_dummy_exec: bool = True,
        on_wave_done: Callable[[], None] | None = None, include_vision: bool | None = None,
    ) -> dict[str, Any]:
        """Compile reachable shapes from abstract inputs. Only boot runs dummy programs and slot helpers."""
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
            on_wave_done=None if run_dummy_exec else on_wave_done,
            warm_helpers=self._warmup_slot_page_helpers if helpers else None,
        )
        if run_dummy_exec:
            self._exercise_warm_programs(programs, update_draft=compiler.has_draft)
        summary = {
            "tier": tier, "compiled": programs.compiled, "skipped_cached": programs.skipped_cached,
            "elapsed_s": time.perf_counter() - started, "compile_elapsed_ms": round(programs.compile_ms, 2),
            "workers": workers, "ran_slot_page_helpers": helpers,
        }
        print(f"[live_v3] Warmup {summary}", flush=True)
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

    def prefill(
        self,
        session_id: str,
        prompt_tokens: list[int],
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> int:
        """Prefill `prompt_tokens` via padded buckets `(16..2048)` and return first generated token."""
        self.begin_prefill(session_id, prompt_tokens)
        while True:
            _, first_tok = self.prefill_one_chunk(session_id, temperature=temperature, top_p=top_p)
            if first_tok is not None:
                return first_tok

    def _uses_folded_plain_dspark(self) -> bool:
        """True when plain-decode fallback folds into the fused verify program via `anchor_only=True` (K6)."""
        return (
            getattr(self, "dspark_weights", None) is not None
            and getattr(self, "dkv", None) is not None
            and getattr(self, "_dspark_arrs", None) is not None
            and int(getattr(self, "draft_depth", 0) or 0) > 0
        )

    def _anchor_only_flag(self, anchor_only: bool) -> jax.Array:
        """Cached replicated scalar bool `anchor_only` device array (zero per-step H2D)."""
        attr = "_anchor_only_true_arr" if anchor_only else "_anchor_only_false_arr"
        arr = getattr(self, attr, None)
        if arr is None:
            val = np.bool_(bool(anchor_only))
            sharding = getattr(self, "_sharding_rep", None)
            arr = jax.device_put(val, sharding) if sharding is not None else jnp.asarray(val, dtype=jnp.bool_)
            setattr(self, attr, arr)
        return arr

    def _is_decode_key_warm(
        self,
        b_pad: int,
        pb: int,
        stochastic_mode: str,
        *,
        plain: bool,
    ) -> bool:
        use_plain_prog = bool(plain) and not self._uses_folded_plain_dspark()
        cache = (
            getattr(self, "_plain_decode_compiled", None)
            if use_plain_prog
            else getattr(self, "_fused_dspark_compiled", None)
        )
        if not cache:
            return True
        has_dspark = (
            getattr(self, "dspark_weights", None) is not None
            and getattr(self, "dkv", None) is not None
            and getattr(self, "_dspark_arrs", None) is not None
        )
        return self._decode_key(
            b_pad, pb, stochastic_mode, plain=use_plain_prog, has_dspark=has_dspark,
        ) in cache

    def resolve_warm_decode_bucket(
        self,
        active_sess: Sequence[SessionView],
        stochastic_mode: str,
        *,
        plain: bool,
    ) -> int:
        """Select nominal `b_pad`, or the smallest already-warm bucket `b_warm >= n_act` while secondary warmup runs."""
        n_act = max(1, len(active_sess))
        buckets = getattr(self, "BATCH_BUCKETS", DECODE_BATCH_BUCKETS)
        b_nom = decode_batch_bucket(n_act, buckets)
        use_plain_prog = bool(plain) and not self._uses_folded_plain_dspark()
        cache = (
            getattr(self, "_plain_decode_compiled", None)
            if use_plain_prog
            else getattr(self, "_fused_dspark_compiled", None)
        )
        if not cache:
            return b_nom

        def _is_warm(b: int) -> bool:
            step_q = 1 if plain else self.verify_q_for_batch(b)
            max_p = max(
                (
                    max(
                        len(s.page_table),
                        (len(s.token_ids) + step_q + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE,
                    )
                    for s in active_sess
                ),
                default=1,
            )
            pb_b = self._choose_page_bucket(active_sess, override_pages=max_p)
            return self._is_decode_key_warm(b, pb_b, stochastic_mode, plain=plain)

        if _is_warm(b_nom):
            return b_nom
        nom_shared = uses_shared_prefix_program(b_nom)
        max_s = max(n_act, int(getattr(self, "max_slots", b_nom) or b_nom))
        cand_buckets = decode_batch_buckets(max_s, buckets)
        return min(
            (
                b
                for b in cand_buckets
                if b >= n_act
                and uses_shared_prefix_program(b) == nom_shared
                and _is_warm(b)
            ),
            default=b_nom,
        )

    def _prepare_decode_batch(
        self,
        session_ids: list[str],
        tokens: list[int],
        *,
        plain: bool,
        temperatures: list[float] | None,
        top_ps: list[float] | None,
        top_p: float,
        preallocate_lookahead: bool,
        ignore_eos: Sequence[bool] | None,
    ) -> tuple[PipelineBatchSignature, jax.Array]:
        """Reserve live pages under the execution lock before packing the first step."""
        rows = [self.sessions[sid] for sid in session_ids]
        temps = temperatures if temperatures is not None else [0.0] * len(rows)
        ps = top_ps if top_ps is not None else [top_p] * len(rows)
        mode = decode_sampling_mode(temps, ps)
        batch = self.resolve_warm_decode_bucket(rows, mode, plain=plain)
        fused = not plain or self._uses_folded_plain_dspark()
        program_width = self.verify_q_for_batch(batch) if fused else 1
        step_width = 1 if plain else program_width

        # No earlier row can spend a later row's mandatory page on a future step.
        starved = []
        for row in rows:
            try:
                self.ensure_pages(row, len(row.token_ids) + step_width, respect_prefill_reservations=True)
            except KVPagePoolExhausted:
                starved.append(row.session_id)
        if starved:
            raise KVPagePoolExhausted(starved)
        if preallocate_lookahead:
            reserved = self.reserved_prefill_pages()
            current = self._choose_page_bucket(rows)
            warm = self._is_decode_key_warm(batch, current, mode, plain=plain)
            for row in rows:
                if len(self._free_pages) <= reserved:
                    break
                target = len(row.token_ids) + 2 * step_width
                need = (target + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                if target > self.max_context or need > self.max_pages_per_seq or need <= len(row.page_table):
                    continue
                if warm:
                    wider = self._choose_page_bucket(rows, override_pages=need)
                    if wider > current and not self._is_decode_key_warm(batch, wider, mode, plain=plain):
                        continue
                try:
                    self.ensure_pages(row, target, respect_prefill_reservations=True)
                except KVPagePoolExhausted:
                    break

        signature, meta = pack_decode_batch(
            rows, tokens, temperatures=temps, top_ps=ps, ignore_eos=ignore_eos,
            batch=batch, pages=self._choose_page_bucket(rows), stochastic_mode=mode,
            step_width=step_width, program_width=program_width if fused else None,
            use_adaptive=not plain and self.uses_adaptive_verify(),
            min_survival=self.adaptive_min_survival if fused else 0.0, rng=self._rng,
        )
        return signature, jax.device_put(meta, self._sharding_rep)

    def _dispatch_plain_meta(
        self,
        b_pad: int,
        pb: int,
        stochastic_mode: str,
        meta_j: jax.Array,
    ) -> tuple[Any, jax.Array]:
        """Dispatch one compiled Plain decode step asynchronously on TPU without blocking."""
        if self._uses_folded_plain_dspark():
            emitted8, _, next_meta = self._dispatch_dspark_meta(
                b_pad, pb, stochastic_mode, meta_j, anchor_only=True,
            )
            return _AnchorTokenView(emitted8), next_meta
        has_dspark = (
            self.dspark_weights is not None
            and self.dkv is not None
            and self._dspark_arrs is not None
        )
        args = (*self._w_common, self.gkv, self.slots)
        if has_dspark:
            args += (self._dspark_arrs, self.dkv)
        args += (meta_j,)
        program, _ = self._decode_program(
            plain=True, batch=b_pad, pages=pb, mode=stochastic_mode, has_dspark=has_dspark, args=args,
        )
        result = _compiled_result(program)(*args)
        if has_dspark:
            self.gkv, self.slots, self.dkv, next_tokens, next_meta = result
        else:
            self.gkv, self.slots, next_tokens, next_meta = result
        return next_tokens, next_meta

    @_serialize_engine_execution
    def submit_plain_step(
        self,
        session_ids: list[str],
        input_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        preallocate_lookahead: bool = True,
        ignore_eos: Sequence[bool] | None = None,
    ) -> tuple[PipelineBatchSignature, Any, jax.Array]:
        """Pack metadata and dispatch a Plain decode step asynchronously (returns device futures)."""
        sig, meta = self._prepare_decode_batch(
            session_ids, input_tokens, plain=True, temperatures=temperatures, top_ps=top_ps,
            top_p=top_p, preallocate_lookahead=preallocate_lookahead, ignore_eos=ignore_eos,
        )
        tokens, next_meta = self._dispatch_plain_meta(sig.b_pad, sig.pb, sig.stochastic_mode, meta)
        return sig, tokens, next_meta

    @_serialize_engine_execution
    def submit_plain_step_from_meta(
        self,
        sig: PipelineBatchSignature,
        meta_dev: jax.Array,
    ) -> tuple[Any, jax.Array]:
        """Dispatch a chained Plain decode step directly from on-device `next_meta` (zero H2D!)."""
        return self._dispatch_plain_meta(sig.b_pad, sig.pb, sig.stochastic_mode, meta_dev)

    def configure_session_tools(
        self,
        session_id: str,
        tools: Sequence[dict[str, Any]] | None,
        *,
        tokenizer: Any = None,
    ) -> ToolJumpForwardDrafterV3 | None:
        """Attach a compiled `ToolJumpForwardDrafterV3` to `session_id` for deterministic tool-JSON drafting."""
        s = self.sessions.get(session_id)
        tok = tokenizer if tokenizer is not None else getattr(self, "tokenizer", None)
        if s is None or tok is None or not tools:
            if s is not None:
                s.tool_grammar_drafter = None
                s.last_grammar_valid_len = 0
            return None
        drafter = ToolJumpForwardDrafterV3(
            tok,
            tools,
            draft_k=max(1, self.draft_depth),
        )
        s.tool_grammar_drafter = drafter
        s.last_grammar_valid_len = 0
        s.grammar_observed_count = max(s.grammar_observed_count, len(s.token_ids))
        return drafter

    def quest_schedule_for_batch(
        self,
        session_ids: Sequence[str],
        *,
        p95_itl_ms: float = 0.0,
        is_critical_turn: bool = False,
    ) -> LayerQuestSchedule:
        """Recommend per-Global-layer Quest page budgets for the active decode batch."""
        max_seq_len = max(
            (len(self.sessions[sid].token_ids) for sid in session_ids if sid in self.sessions),
            default=0,
        )
        hbm_free_ratio = len(self._free_pages) / max(1, self.global_kv_pages)
        return self.adaptive_quest_ctrl.recommend_schedule(
            max_seq_len=max_seq_len,
            active_batch_size=max(1, len(session_ids)),
            p95_itl_ms=p95_itl_ms,
            hbm_free_ratio=hbm_free_ratio,
            is_critical_turn=is_critical_turn,
        )

    def propose_pld_batch(
        self,
        session_ids: Sequence[str],
        anchor_tokens: Sequence[int],
    ) -> list[PLDProposal]:
        """Build/query per-session O(1)-incremental Prompt-Lookup n-gram indices for `session_ids`."""
        dk = max(1, self.draft_depth)
        proposals: list[PLDProposal] = []
        for sid, anc in zip(session_ids, anchor_tokens):
            s = self.sessions.get(sid)
            if s is None:
                proposals.append(PLDProposal((0,) * dk, 0, 0))
                continue
            if s.tool_grammar_drafter is not None:
                unseen = s.token_ids[s.grammar_observed_count :] + [int(anc)]
                if unseen:
                    s.tool_grammar_drafter.observe_accepted_tokens(unseen)
                    s.grammar_observed_count = len(s.token_ids) + 1
                g_prop = s.tool_grammar_drafter.propose_jump_forward(dk)
                if g_prop.valid_len > 0:
                    s.last_grammar_valid_len = int(g_prop.valid_len)
                    s.last_pld_valid_len = 0
                    self.grammar_proposals_total += 1
                    self.grammar_tokens_proposed += int(g_prop.valid_len)
                    proposals.append(g_prop)
                    continue
                s.last_grammar_valid_len = 0
            if s.pld_index is None:
                idx = PromptLookupIndexV3()
                if s.token_ids:
                    src_toks = (
                        s.token_ids[-32768:]
                        if (self.dspark_weights is not None and len(s.token_ids) > 32768)
                        else s.token_ids
                    )
                    idx.build(src_toks)
                s.pld_index = idx
            tail = (s.token_ids[-24:] if len(s.token_ids) >= 24 else list(s.token_ids)) + [int(anc)]
            min_ord = self._pld_arbiter.effective_min_order(sid)
            if not self.repo_span_corpus.has_tenants:
                l_prop = s.pld_index.propose_continuation(tail, draft_k=dk)
                if l_prop.matched_order >= min_ord and l_prop.valid_len > 0:
                    prop, src = l_prop, "local_pld"
                else:
                    prop, src = PLDProposal((0,) * dk, 0, 0), "none"
            else:
                prop, src = self.repo_span_corpus.propose_cascaded(
                    s.tenant_id or "default",
                    s.pld_index,
                    tail,
                    draft_k=dk,
                    local_min_order=min_ord,
                    repo_min_order=max(4, min_ord),
                )
            if prop.valid_len > 0:
                s.last_pld_valid_len = int(prop.valid_len)
                self.pld_proposals_total += 1
                self.pld_tokens_proposed += int(prop.valid_len)
                if src == "repo_corpus":
                    s.last_pld_source = "repo_span"
                    self.repo_span_hits += 1
                else:
                    s.last_pld_source = "local_pld"
                proposals.append(prop)
            else:
                s.last_pld_valid_len = 0
                s.last_pld_source = "local_pld"
                proposals.append(PLDProposal((0,) * dk, 0, 0))
        return proposals

    def pack_pld_batch_meta(
        self,
        session_ids: Sequence[str],
        anchor_tokens: Sequence[int],
        *,
        b_pad: int | None = None,
        topology_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Propose and pack PLD/repo-corpus drafts into an XLA-ready `(b_pad, draft_k + 2)` int32 matrix."""
        proposals = self.propose_pld_batch(session_ids, anchor_tokens)
        min_orders = [self._pld_arbiter.effective_min_order(sid) for sid in session_ids]
        return PLDPackedMetaCodecV3.pack_pld_meta_np(
            proposals,
            min_ngram_order=min_orders,
            topology_ids=topology_ids,
            draft_k=max(1, self.draft_depth),
            b_pad=b_pad,
        )

    def measure_session_kv_contiguity(self) -> dict[str, float]:
        """Return logical-to-physical KV page-table contiguity ratios for active sessions."""
        sessions = getattr(self, "sessions", None) or {}
        return {
            sid: measure_page_table_contiguity(s.page_table)
            for sid, s in sessions.items()
        }

    def pld_stats(self) -> dict[str, Any]:
        """Return Prompt-Lookup + Cross-Session Repo-Span + Tool-Grammar Drafter telemetry."""
        acc_rate = (
            (self.pld_tokens_accepted / self.pld_tokens_proposed)
            if self.pld_tokens_proposed > 0
            else 0.0
        )
        g_acc_rate = (
            (self.grammar_tokens_accepted / self.grammar_tokens_proposed)
            if self.grammar_tokens_proposed > 0
            else 0.0
        )
        ds_guard = getattr(self, "dspark_speedup_guard", None)
        moe_analyzer = getattr(self, "moe_load_analyzer", None)
        out: dict[str, Any] = {
            "proposals_total": self.pld_proposals_total,
            "tokens_proposed": self.pld_tokens_proposed,
            "tokens_accepted": self.pld_tokens_accepted,
            "acceptance_rate": round(acc_rate, 3),
            "repo_span_hits": self.repo_span_hits,
            "repo_span_corpus": self.repo_span_corpus.stats(),
            "tool_grammar": {
                "proposals_total": self.grammar_proposals_total,
                "tokens_proposed": self.grammar_tokens_proposed,
                "tokens_accepted": self.grammar_tokens_accepted,
                "acceptance_rate": round(g_acc_rate, 3),
            },
            "adaptive_quest": self.adaptive_quest_ctrl.stats(),
            "spec_autotuner": self.spec_autotuner.stats(),
        }
        if ds_guard is not None:
            out["dspark_speedup_guard"] = ds_guard.stats()
        if moe_analyzer is not None:
            out["moe_expert_load"] = moe_analyzer.stats()
        return out

    def commit_plain_materialized(
        self,
        session_ids: tuple[str, ...] | list[str],
        input_tokens: tuple[int, ...] | list[int],
        emitted_tokens: tuple[tuple[int, ...], ...] | list[tuple[int, ...]],
    ) -> None:
        """Commit host `token_ids` & counters for a materialized Plain decode step."""
        has_dspark = (
            self.dspark_weights is not None
            and self.dkv is not None
            and self._dspark_arrs is not None
        )
        for i, sid in enumerate(session_ids):
            emitted = emitted_tokens[i]
            if not emitted:
                continue
            self._check_live_emitted_tokens(emitted, source="decode_plain", session_id=sid)
            s = self.sessions.get(sid)
            if s is not None:
                tok_i = int(input_tokens[i])
                s.token_ids.append(tok_i)
                if s.pld_index is not None:
                    s.pld_index.append_tokens((tok_i,))
                if s.tool_grammar_drafter is not None and len(s.token_ids) > s.grammar_observed_count:
                    s.tool_grammar_drafter.observe_accepted_tokens(
                        s.token_ids[s.grammar_observed_count :]
                    )
                    s.grammar_observed_count = len(s.token_ids)
                if has_dspark:
                    s.dspark_pos = len(s.token_ids)
            self.total_decode_tokens += 1

    def decode_step_plain(
        self,
        session_ids: list[str],
        input_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        ignore_eos: Sequence[bool] | None = None,
    ) -> list[int]:
        """Single-dispatch batched 1-token decode across `B` sessions (1 packed host->TPU transfer!)."""
        n_act = len(session_ids)
        _, next_tokens, _ = self.submit_plain_step(
            session_ids,
            input_tokens,
            temperatures=temperatures,
            top_ps=top_ps,
            top_p=top_p,
            preallocate_lookahead=False,
            ignore_eos=ignore_eos,
        )
        # Single tiny host sync: (b_pad,) int32 (4 bytes at B=1!)
        next_np = np.asarray(next_tokens)
        out_tokens = [int(next_np[i]) for i in range(n_act)]
        self.commit_plain_materialized(
            session_ids,
            input_tokens,
            [(tok,) for tok in out_tokens],
        )
        return out_tokens

    def _dispatch_dspark_meta(
        self,
        b_pad: int,
        pb: int,
        stochastic_mode: str,
        meta_j: jax.Array,
        *,
        anchor_only: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Dispatch one compiled DSpark step asynchronously on TPU without blocking."""
        ts_map = getattr(self, "_dspark_last_dispatch_ts", None)
        if not anchor_only and isinstance(ts_map, dict):
            ts_map[int(b_pad)] = time.perf_counter()
        anchor_only_j = self._anchor_only_flag(anchor_only)
        args = (*self._w_common, self.gkv, self.slots, self._dspark_arrs, self.dkv, meta_j, anchor_only_j)
        program, _ = self._decode_program(
            plain=False, batch=b_pad, pages=pb, mode=stochastic_mode, has_dspark=True, args=args,
        )
        self.gkv, self.slots, self.dkv, emitted8, n_accepts, next_meta = _compiled_result(program)(*args)
        return emitted8, n_accepts, next_meta

    @_serialize_engine_execution
    def submit_dspark_step(
        self,
        session_ids: list[str],
        anchor_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        preallocate_lookahead: bool = True,
        ignore_eos: Sequence[bool] | None = None,
    ) -> tuple[PipelineBatchSignature, jax.Array, jax.Array, jax.Array]:
        """Pack metadata and dispatch a DSpark step asynchronously (all sessions must have verify_q headroom)."""
        sig, meta = self._prepare_decode_batch(
            session_ids, anchor_tokens, plain=False, temperatures=temperatures, top_ps=top_ps,
            top_p=top_p, preallocate_lookahead=preallocate_lookahead, ignore_eos=ignore_eos,
        )
        emitted, accepted, next_meta = self._dispatch_dspark_meta(sig.b_pad, sig.pb, sig.stochastic_mode, meta)
        return sig, emitted, accepted, next_meta

    @_serialize_engine_execution
    def submit_dspark_step_from_meta(
        self,
        sig: PipelineBatchSignature,
        meta_dev: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Dispatch a chained DSpark decode step directly from on-device `next_meta` (zero H2D!)."""
        return self._dispatch_dspark_meta(sig.b_pad, sig.pb, sig.stochastic_mode, meta_dev)

    def commit_dspark_materialized(
        self,
        session_ids: tuple[str, ...] | list[str],
        anchor_tokens: tuple[int, ...] | list[int],
        emitted_tokens: tuple[tuple[int, ...], ...] | list[tuple[int, ...]],
        *,
        b_pad: int | None = None,
    ) -> None:
        """Commit host `token_ids` & counters for a materialized DSpark decode step."""
        obs_sids: list[str] = []
        obs_counts: list[int] = []
        obs_overrides: list[bool] = []
        b_pad_stat = (
            int(b_pad)
            if b_pad is not None
            else decode_batch_bucket(max(1, len(session_ids)), self.BATCH_BUCKETS)
        )
        dd_batch = max(1, self.draft_k_for_batch(b_pad_stat) or int(getattr(self, "draft_depth", 0) or 1))
        for i, sid in enumerate(session_ids):
            emitted = emitted_tokens[i]
            if not emitted:
                continue
            self._check_live_emitted_tokens(emitted, source="decode_dspark", session_id=sid)
            s = self.sessions.get(sid)
            n_acc = len(emitted)
            had_override = False
            if s is not None:
                anc_i = int(anchor_tokens[i])
                new_committed = [anc_i]
                if n_acc > 1:
                    new_committed.extend(int(t) for t in emitted[:-1])
                s.token_ids.extend(new_committed)
                if s.pld_index is not None:
                    s.pld_index.append_tokens(new_committed)
                if s.tool_grammar_drafter is not None and len(s.token_ids) > s.grammar_observed_count:
                    s.tool_grammar_drafter.observe_accepted_tokens(
                        s.token_ids[s.grammar_observed_count :]
                    )
                    s.grammar_observed_count = len(s.token_ids)
                darb = getattr(self, "draft_arbitrator", None)
                if s.last_grammar_valid_len > 0:
                    had_override = True
                    acc_g = min(max(0, n_acc - 1), s.last_grammar_valid_len)
                    self.grammar_tokens_accepted += acc_g
                    if darb is not None:
                        darb.record_outcome(
                            "tool_grammar", proposed_count=s.last_grammar_valid_len, accepted_count=acc_g,
                            session_id=sid,
                        )
                    s.last_grammar_valid_len = 0
                if s.last_pld_valid_len > 0:
                    had_override = True
                    acc_pld = min(max(0, n_acc - 1), s.last_pld_valid_len)
                    self.pld_tokens_accepted += acc_pld
                    self._pld_arbiter.update_session_pld_outcome(
                        sid, acc_pld, s.last_pld_valid_len
                    )
                    if darb is not None:
                        darb.record_outcome(
                            s.last_pld_source, proposed_count=s.last_pld_valid_len, accepted_count=acc_pld,
                            session_id=sid,
                        )
                    s.last_pld_valid_len = 0
                    s.last_pld_source = "local_pld"
                if not had_override and darb is not None and int(getattr(self, "draft_depth", 0) or 0) > 0:
                    darb.record_outcome(
                        "dspark_neural",
                        proposed_count=dd_batch,
                        accepted_count=max(0, min(dd_batch, n_acc - 1)),
                        session_id=sid,
                    )
                s.dspark_pos = len(s.token_ids)
            obs_sids.append(sid)
            obs_counts.append(n_acc)
            obs_overrides.append(had_override)
            self.dspark_steps = int(getattr(self, "dspark_steps", 0)) + 1
            self.dspark_accepted_total = int(getattr(self, "dspark_accepted_total", 0)) + n_acc
            self.total_decode_tokens = int(getattr(self, "total_decode_tokens", 0)) + n_acc
        if obs_sids:
            self._record_dspark_bucket_step(b_pad_stat, dd_batch, emitted_tokens)
        ds_guard = getattr(self, "dspark_speedup_guard", None)
        if ds_guard is not None and obs_sids:
            ds_guard.observe_dspark_step(
                obs_sids,
                obs_counts,
                had_grammar_or_pld_override=obs_overrides,
            )

    def decode_step_dspark(
        self,
        session_ids: list[str],
        anchor_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        ignore_eos: Sequence[bool] | None = None,
    ) -> list[list[int]]:
        """Fused single-call Tuned DSpark Speculative Decode (`draft K(B) -> verify K(B)+1 -> accept -> scatter -> commit`)."""
        n_total = len(session_ids)
        temps = list(temperatures) if temperatures is not None else [0.0] * n_total
        tps = list(top_ps) if top_ps is not None else [top_p] * n_total

        if (
            self.dspark_weights is None
            or self.dkv is None
            or self._dspark_arrs is None
            or self.draft_depth <= 0
        ):
            return [
                [t]
                for t in self.decode_step_plain(
                    session_ids,
                    anchor_tokens,
                    temperatures=temps,
                    top_ps=tps,
                    top_p=top_p,
                    ignore_eos=ignore_eos,
                )
            ]

        # Fixed-point filter so shrinking `spec_indices` into a smaller `b_pad` with larger `verify_q` never overruns `max_context`!
        cand_indices = list(range(n_total))
        plain_set: set[int] = set()
        while cand_indices:
            cand_sess = [self.sessions[session_ids[i]] for i in cand_indices]
            cand_mode = decode_sampling_mode(
                [temps[i] for i in cand_indices],
                [tps[i] for i in cand_indices],
            )
            b_cand = self.resolve_warm_decode_bucket(cand_sess, cand_mode, plain=False)
            vq_cand = self.verify_q_for_batch(b_cand)
            next_cands: list[int] = []
            for idx in cand_indices:
                if len(self.sessions[session_ids[idx]].token_ids) + vq_cand <= self.max_context:
                    next_cands.append(idx)
                else:
                    plain_set.add(idx)
            if len(next_cands) == len(cand_indices):
                break
            cand_indices = next_cands
        spec_indices = cand_indices
        plain_indices = [i for i in range(n_total) if i in plain_set]

        results: list[list[int]] = [[] for _ in session_ids]
        if plain_indices:
            p_sids = [session_ids[i] for i in plain_indices]
            p_toks = [anchor_tokens[i] for i in plain_indices]
            p_temps = [temps[i] for i in plain_indices]
            p_tps = [tps[i] for i in plain_indices]
            p_ig = [bool(ignore_eos[i]) for i in plain_indices] if ignore_eos is not None else None
            p_out = self.decode_step_plain(
                p_sids, p_toks, temperatures=p_temps, top_ps=p_tps, top_p=top_p, ignore_eos=p_ig
            )
            for idx, tok in zip(plain_indices, p_out):
                results[idx] = [tok]
        if not spec_indices:
            return results

        spec_sids = [session_ids[i] for i in spec_indices]
        spec_ancs = [anchor_tokens[i] for i in spec_indices]
        spec_temps = [temps[i] for i in spec_indices]
        spec_tps = [tps[i] for i in spec_indices]
        spec_ig = [bool(ignore_eos[i]) for i in spec_indices] if ignore_eos is not None else None
        sig, emitted8, n_accepts, _ = self.submit_dspark_step(
            spec_sids,
            spec_ancs,
            temperatures=spec_temps,
            top_ps=spec_tps,
            top_p=top_p,
            preallocate_lookahead=False,
            ignore_eos=spec_ig,
        )

        # Single tiny host transfer: (b_pad, verify_q) + (b_pad,) int32
        emitted8_np = np.asarray(emitted8)
        n_acc_np = np.asarray(n_accepts)

        emitted_tuples: list[tuple[int, ...]] = []
        for i, orig_idx in enumerate(spec_indices):
            n_acc = int(n_acc_np[i])
            emitted = [int(x) for x in emitted8_np[i, :n_acc]]
            emitted_tuples.append(tuple(emitted))
            results[orig_idx] = emitted

        self.commit_dspark_materialized(spec_sids, spec_ancs, emitted_tuples, b_pad=sig.b_pad)
        if jax.default_backend() == "cpu":
            jax.block_until_ready(
                (self.gkv, self.slots, self.dkv) if self.dkv is not None else (self.gkv, self.slots)
            )
        return results


V3PagedEngine = LiveTPUv3Engine
