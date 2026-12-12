# cython: annotation_typing=False
"""Production 4-chip TPU v5p-8 live inference engine (W4A8 MoE + BlockSpec 291K + Tuned DSpark).

Owns the engine lifecycle around the compiled Inkling 2 Small programs in
`torad_tpu.models.inkling2_small` (`forward`, `dspark`, `decode`): weight placement, KV page
pool and slot state, prefill/decode dispatch, warmup, prefix cache, turn parking and offload.
The programs themselves (exact 48-layer forward, W4A8 MoE, Block Attention Residuals,
ShortConv, 5-layer Tuned DSpark) are model code and never import back from this module.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import wraps
import hashlib
import os
from threading import Condition, Lock, RLock
import sys
import time
from typing import Any, Callable, Optional, Sequence
import uuid

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from torad_tpu.config.engine import DEFAULT_MAX_CONTEXT, DEFAULT_MAX_BATCH_SIZE
from torad_tpu.config.speculation import DEFAULT_DRAFT_DEPTH
from torad_tpu.config.cache import DEFAULT_IDLE_OFFLOAD_TTL_S, DEFAULT_GLOBAL_KV_PAGES, DEFAULT_KV_DISK_GB
from torad_tpu.engine.interface import Capacity
from torad_tpu.engine.sessions import transfers
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.kernels.attention.common import NEG_INF
from torad_tpu.kernels.moe.mixed import MixedW3W4TP4ExpertWeights
from torad_tpu.kernels.moe.w4a8 import W4A8TP4ExpertWeights, choose_moe_max_tiles
from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import Inkling2WeightsV3, TunedDSparkWeightsV3
from torad_tpu.engine.speculation.lookup import HybridDraftArbiterV3, PLDProposal, PromptLookupIndexV3
from torad_tpu.cache.paging.adaptive import LayerAdaptiveQuestControllerV3, LayerQuestSchedule
from torad_tpu.engine.compilation.manifest import (
    ABIEnvironmentSpec,
    WarmupCoverageAuditorV3,
    XLAShapeDescriptor,
    build_expected_serving_shape_matrix,
)
from torad_tpu.engine.compilation.priority import TrafficDrivenWarmupPrioritizerV3
from torad_tpu.cache.paging.precision import HybridKVPrecisionRouterV3
from torad_tpu.engine.speculation.calibration import DSparkNetSpeedupGuardV3
from torad_tpu.observability.links import ICIStragglerAndJitterMonitorV3
from torad_tpu.cache.paging.fragmentation import IdleKVDefragPlannerV3, measure_page_table_contiguity
from torad_tpu.cache.paging.checksums import KVPageIntegrityScrubberV3
from torad_tpu.scheduler.pressure import (
    GovernorDirectiveV3,
    MemoryTelemetrySample,
    UnifiedMemoryPressureGovernorV3,
    probe_linux_host_memory_and_vmas,
)
from torad_tpu.models.inkling2_small.chat import CONTENT_TOOL_JSON
from torad_tpu.cache.prefix.snapshots import decompress_boundary_snapshot
from torad_tpu.kernels.moe.placement import EP4ExpertLoadAnalyzerV3
from torad_tpu.engine.speculation.arbitration import MultiSourceDraftArbitratorV3
from torad_tpu.engine.sessions.affinity import AgentThinkTimePredictorV3
from torad_tpu.cache.paging.budget import AdaptiveQuestBudgetCalibratorV3
from torad_tpu.engine.speculation.spans import SharedRepoSpanCorpusV3
from torad_tpu.engine.speculation.tuning import OnlineSpecDepthAutotunerV3
from torad_tpu.engine.speculation.grammar import ToolJumpForwardDrafterV3
from torad_tpu.engine.speculation.tree import PLDPackedMetaCodecV3
from torad_tpu.engine.speculation.verification import AdaptiveVerifyControllerV3
from torad_tpu.scheduler.admission import (
    KVPagePoolExhausted,
    compute_rolling_prefill_reserved_pages,
    plan_prefix_replay_and_snapshot_targets,
    should_capture_boundary_snapshot_v3,
)
from torad_tpu.engine.pipeline import PipelineBatchSignature, dspark_meta_layout, make_batch_signature
from torad_tpu.cache.paging.chunks import (
    PADDED_PREFILL_BUCKETS,
    build_padded_prefill_batch,
    plan_next_prefill_chunk,
)
from torad_tpu.scheduler.batching import (
    COALESCED_BATCH_SIZE,
    build_multi_session_padded_prefill_batch,
    plan_session_prefill_slice,
    select_coalesced_prefill_group,
)
from torad_tpu.cache.prefix.pages import (
    BoundarySnapshot,
    compute_page_hashes,
    copy_payload_to_host,
    hash_page,
)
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
from torad_tpu.engine.sessions.parking import (
    AsyncWriteThroughMirrorWorker,
    SubPageTailSnapshot,
    TurnAwarePrefixCacheV3,
    build_hybrid_extract_slot_boundary_tuple_fn,
)
from torad_tpu.cache.offload.tiers import KVPage, TieredKVManagerV3
from torad_tpu.cache.transcript.continuity import AsyncTurnParker, PendingTurnParkJob
from torad_tpu.models.inkling2_small.scan import (
    AsyncBoundarySnapshotter,
    build_extract_slot_boundary_tuple_fn,
    capture_slot_boundary_batched,
)
from torad_tpu.config.speculation import (
    format_batch_draft_depths_spec,
    parse_batch_draft_depths,
    resolve_draft_k_for_batch,
)
from torad_tpu.engine.compilation.shapes import (
    DECODE_BATCH_BUCKETS,
    PREFILL_LOGITS_MODE,
    build_tiered_warmup_plan,
    coalesced_q_buckets,
    decode_batch_bucket,
    decode_batch_buckets,
    decode_sampling_mode,
    prefill_chunk_buckets,
    uses_shared_prefix_program,
)
from torad_tpu.models.inkling2_small.config import HEAD_DIM, HIDDEN_SIZE, NUM_EXPERTS_PER_TOK
from torad_tpu.models.inkling2_small.state import (
    DSPARK_SWA_RING_SIZE,
    DSparkSlotKVStateV3,
    GLOBAL_NEAR_RING_SIZE,
    GlobalKVPoolV3,
    SWA_RING_SIZE,
    SessionSlotStatesV3,
)
from torad_tpu.models.inkling2_small.dspark import _DSparkArraysV3, _dspark_arrays, _make_dspark_commit_fn
from torad_tpu.models.inkling2_small.decode import (
    _PLAIN_META_HDR,
    _make_fused_dspark_step_fn,
    _make_plain_decode_step_fn,
)
from torad_tpu.models.inkling2_small.forward import _make_sharded_forward_fn


MIRRORED_FREE_PAGE_CUSHION: int = 32
BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S: float = 0.015
BEGIN_PREFILL_ASYNC_WAIT_BUDGET_S: float = 0.030


def _make_kv_pool_exhausted(
    session_ids: Sequence[str],
    message: str = "Out of global KV pages (Global KV page pool exhausted!)",
) -> KVPagePoolExhausted:
    try:
        return KVPagePoolExhausted(session_ids, message)  # type: ignore[call-arg]
    except TypeError:
        exc = KVPagePoolExhausted(session_ids)
        RuntimeError.__init__(exc, message)
        exc.session_ids = tuple(session_ids)
        return exc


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
    # Single static full-context page-table width (320 * 1024 = 327,680 tokens, +32K compaction headroom):
    # `blockspec_far_splitk_pallas` drives its loop dynamically via SMEM `active_pages_per_split`
    # and skips far attention entirely when `num_far_pages == 0`, so eliminating smaller buckets
    # prevents mid-conversation XLA compile stalls across 4K/16K/64K/128K->320K at zero runtime cost.
    PAGE_BUCKETS: tuple[int, ...] = (432,)
    supports_stochastic_dspark: bool = True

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
        quest_min_context_tokens: int = 0,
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
        self.quest_min_context_tokens = int(quest_min_context_tokens)
        self.quest_top_k_pages: int | None = (
            int(quest_top_k_pages) if (quest_top_k_pages is not None and int(quest_top_k_pages) > 0) else None
        )
        self.draft_depth = int(draft_depth)
        if self.draft_depth < 0 or self.draft_depth > 15:
            raise ValueError(f"draft_depth must be in [0, 15], got {self.draft_depth}")
        ici_wire_mode_norm = str(ici_wire_mode).strip().lower()
        if bool(shard_post_conv) and ici_wire_mode_norm != "bf16":
            raise ValueError(
                f"Incompatible configuration: shard_post_conv=True requires ici_wire_mode='bf16' "
                f"(got ici_wire_mode={ici_wire_mode!r}); sharded post-conv uses native bf16 "
                f"psum_scatter/all_gather and would silently ignore ici_wire_mode."
            )
        self.ici_wire_mode = ici_wire_mode_norm
        self._verify_q = self.draft_depth + 1
        self._dspark_meta_c_base = 4 + 2 * self._verify_q
        self._dspark_meta_hdr = self._dspark_meta_c_base + 5
        self._init_batch_draft_depths(batch_draft_depths)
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
        _pconv_is_8c = (
            weights.swa.attn_post_conv.shape[-2] == 8
            and weights.swa.attn_post_conv.shape[-1] == HIDDEN_SIZE
        )
        _pconv_is_c4 = weights.swa.attn_post_conv.shape[-2] == HIDDEN_SIZE
        if self.shard_post_conv and (_pconv_is_8c or _pconv_is_c4):
            d_sh = self.post_conv_chans
            _slice_ax = 2 if _pconv_is_8c else 1

            @jax.jit
            def _shard_pconv_fn(w_rep: jax.Array) -> jax.Array:
                def _slice_chip(w_loc: jax.Array) -> jax.Array:
                    rk = jax.lax.axis_index("tp")
                    sl = jax.lax.dynamic_slice_in_dim(w_loc[0], rk * d_sh, d_sh, axis=_slice_ax)
                    return sl[None, ...]

                return jax.shard_map(
                    _slice_chip,
                    mesh=self.mesh,
                    in_specs=P("tp"),
                    out_specs=P("tp"),
                    check_vma=False,
                )(w_rep)

            weights = weights._replace(
                swa=weights.swa._replace(
                    attn_post_conv=_shard_pconv_fn(weights.swa.attn_post_conv),
                    ffn_post_conv=_shard_pconv_fn(weights.swa.ffn_post_conv),
                ),
                glob=weights.glob._replace(
                    attn_post_conv=_shard_pconv_fn(weights.glob.attn_post_conv),
                    ffn_post_conv=_shard_pconv_fn(weights.glob.ffn_post_conv),
                ),
            )
        # On TPU, quantize replicated router weights per-column to native INT8 once at load time
        # (< 15 ms, halves router HBM 170 -> 85 MiB/chip, 1.18-1.23x faster 48L router, 100% real-48L top-1/top-5).
        if (
            jax.default_backend() == "tpu"
            and weights.swa.router_w.dtype != jnp.int8
            and getattr(weights.swa, "router_w_sc", None) is None
            and (int(weights.swa.router_w.shape[-1]) % 128 == 0)
            and (int(weights.swa.router_w.shape[-2]) % 128 == 0)
        ):
            @jax.jit
            def _quant_router_w_fn(rw_rep: jax.Array) -> tuple[jax.Array, jax.Array]:
                def _q_chip(rw_loc: jax.Array) -> tuple[jax.Array, jax.Array]:
                    rwf = rw_loc.astype(jnp.float32)  # (1, L, D, E)
                    am = jnp.max(jnp.abs(rwf), axis=-2, keepdims=True)
                    sc = jnp.where(am > 0.0, am * jnp.float32(1.0 / 127.0), jnp.float32(0.0))
                    inv = jnp.where(sc > 0.0, jnp.float32(1.0) / jnp.maximum(sc, jnp.float32(1e-12)), jnp.float32(0.0))
                    qi8 = jnp.clip(jnp.rint(rwf * inv), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
                    return qi8, sc[..., 0, :]

                return jax.shard_map(
                    _q_chip,
                    mesh=self.mesh,
                    in_specs=P("tp"),
                    out_specs=(P("tp"), P("tp")),
                    check_vma=False,
                )(rw_rep)

            swa_rw_i8, swa_rw_sc = _quant_router_w_fn(weights.swa.router_w)
            glob_rw_i8, glob_rw_sc = _quant_router_w_fn(weights.glob.router_w)
            weights = weights._replace(
                swa=weights.swa._replace(router_w=swa_rw_i8, router_w_sc=swa_rw_sc),
                glob=weights.glob._replace(router_w=glob_rw_i8, router_w_sc=glob_rw_sc),
            )
        if (
            isinstance(weights.moe, MixedW3W4TP4ExpertWeights)
            and hasattr(weights.moe.w3_cold, "w_gu_u8")
            and os.environ.get("TORAD_W3A8_ODD4", "1").strip().lower() not in ("0", "false", "no", "off")
            and jax.default_backend() == "tpu"
        ):
            from torad_tpu.kernels.moe.mixed import unpack_w3_bitplane_i8
            from torad_tpu.kernels.moe.odd4 import (
                W3A8TP4Odd4ColdExpertWeights,
                pack_w3_odd4_k256_jax,
                pack_w3_odd4_n512_jax,
            )

            w3c = weights.moe.w3_cold
            k_dim_w3 = int(w3c.w_gu_u8.shape[-2]) * 8 // 3
            i_loc_w3 = int(w3c.w_dn_u8.shape[-2]) * 8 // 3
            d_dim_w3 = int(w3c.w_dn_u8.shape[-1])
            if (k_dim_w3 % 256 == 0) and (i_loc_w3 % 64 == 0) and (d_dim_w3 % 512 == 0):
                @jax.jit
                def _xform_gu(gu_u8):
                    return jax.shard_map(
                        lambda x: pack_w3_odd4_k256_jax(unpack_w3_bitplane_i8(x)),
                        mesh=self.mesh,
                        in_specs=P("tp"),
                        out_specs=P("tp"),
                        check_vma=False,
                    )(gu_u8)

                @jax.jit
                def _xform_dn(dn_u8):
                    return jax.shard_map(
                        lambda x: pack_w3_odd4_n512_jax(unpack_w3_bitplane_i8(x)),
                        mesh=self.mesh,
                        in_specs=P("tp"),
                        out_specs=P("tp"),
                        check_vma=False,
                    )(dn_u8)

                gu_u32 = _xform_gu(w3c.w_gu_u8)
                jax.block_until_ready(gu_u32)
                w3c.w_gu_u8.delete()
                dn_u32 = _xform_dn(w3c.w_dn_u8)
                jax.block_until_ready(dn_u32)
                w3c.w_dn_u8.delete()
                weights = weights._replace(
                    moe=weights.moe._replace(
                        w3_cold=W3A8TP4Odd4ColdExpertWeights(
                            w_gu_u32=gu_u32,
                            w_gu_sc=w3c.w_gu_sc,
                            w_dn_u32=dn_u32,
                            w_dn_sc=w3c.w_dn_sc,
                        )
                    )
                )
        self.weights = weights
        self.dspark_weights = dspark_weights
        if isinstance(weights.moe, MixedW3W4TP4ExpertWeights):
            self.num_layers = int(weights.moe.layer_is_boundary.shape[1])
            self.experts_per_chip = int(weights.moe.w4_boundary.w_gu_i4.shape[2])
        elif isinstance(weights.moe, W4A8TP4ExpertWeights):
            self.num_layers = int(weights.moe.w_gu_i4.shape[1])
            self.experts_per_chip = int(weights.moe.w_gu_i4.shape[2])
        else:
            self.num_layers = int(weights.moe.w_gate_i4.shape[1])
            self.experts_per_chip = int(weights.moe.w_gate_i4.shape[2])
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
        if global_kv_mode is None:
            resolved_kv_mode = "int4" if jnp.dtype(global_kv_dtype) == jnp.dtype(jnp.int4) else "int8"
        else:
            resolved_kv_mode = str(global_kv_mode).strip().lower()
            if resolved_kv_mode not in ("int8", "int4", "hybrid_int4", "k8v4_for"):
                raise ValueError(f"Unsupported global_kv_mode={global_kv_mode!r}")
        self.global_kv_mode = resolved_kv_mode
        eff_k_dtype = jnp.int4 if self.global_kv_mode in ("int4", "hybrid_int4") else jnp.int8
        eff_v_dtype = jnp.int4 if self.global_kv_mode in ("int4", "hybrid_int4", "k8v4_for") else jnp.int8
        self.dspark_ctx_len = int(dspark_ctx_len)
        self.dspark_swa_len = min(DSPARK_SWA_RING_SIZE, self.dspark_ctx_len)
        # None = auto-enable lossless confidence-trimmed verify for batched decode (b_pad >= 4),
        # keeping B=1..2 free of 7 extra pmax ICI collectives!
        self.enable_adaptive_verify: bool | None = enable_adaptive_verify
        self.adaptive_min_survival = float(adaptive_min_survival)
        self.adaptive_verify_ctrl = AdaptiveVerifyControllerV3()
        self._rng = np.random.default_rng()

        def _alloc_on_device(shape: tuple[int, ...], dtype: jnp.dtype, fill_val: Any, dev: Any) -> jax.Array:
            try:
                if fill_val == 0:
                    return jnp.zeros(shape, dtype=dtype, device=dev)
                return jnp.full(shape, fill_val, dtype=dtype, device=dev)
            except TypeError:
                arr = (
                    jnp.zeros(shape, dtype=dtype)
                    if fill_val == 0
                    else jnp.full(shape, fill_val, dtype=dtype)
                )
                return jax.device_put(arr, dev)

        def _alloc(per_chip_shape: tuple[int, ...], dtype: jnp.dtype, fill_val: Any = 0) -> jax.Array:
            arrs = [
                _alloc_on_device((1,) + per_chip_shape, dtype, fill_val, d)
                for d in self.devices
            ]
            return jax.make_array_from_single_device_arrays(
                (self.num_chips,) + per_chip_shape, self.sharding_tp, arrs
            )

        # Allocate resident Global Paged KV pool (+ optional 2048-slot Near INT8 ring or FoR v_means_rot)
        # Compact 1x `(8, 128)` native TPU tiles eliminate 8x sublane padding (saving 504 KiB/page/chip!).
        is_hyb = self.global_kv_mode == "hybrid_int4"
        is_k8v4 = self.global_kv_mode == "k8v4_for"
        sc_tile_2d = (8, 128) if BLOCKSPEC_PAGE_SIZE == 1024 else (8, BLOCKSPEC_PAGE_SIZE)
        self.gkv = GlobalKVPoolV3(
            k_pages=_alloc((self.num_global_layers, self.page_pool_size, 2, BLOCKSPEC_PAGE_SIZE, HEAD_DIM), eff_k_dtype),
            v_pages=_alloc((self.num_global_layers, self.page_pool_size, 2, BLOCKSPEC_PAGE_SIZE, HEAD_DIM), eff_v_dtype),
            k_scales=_alloc((self.num_global_layers, self.page_pool_size, 2, *sc_tile_2d), jnp.bfloat16),
            v_scales=_alloc((self.num_global_layers, self.page_pool_size, 2, *sc_tile_2d), jnp.bfloat16),
            near_k_ring=(
                _alloc((self.num_global_layers, self.slot_table_size, 2, GLOBAL_NEAR_RING_SIZE, HEAD_DIM), jnp.int8)
                if is_hyb
                else None
            ),
            near_v_ring=(
                _alloc((self.num_global_layers, self.slot_table_size, 2, GLOBAL_NEAR_RING_SIZE, HEAD_DIM), jnp.int8)
                if is_hyb
                else None
            ),
            near_k_sc=(
                _alloc((self.num_global_layers, self.slot_table_size, 2, GLOBAL_NEAR_RING_SIZE), jnp.bfloat16)
                if is_hyb
                else None
            ),
            near_v_sc=(
                _alloc((self.num_global_layers, self.slot_table_size, 2, GLOBAL_NEAR_RING_SIZE), jnp.bfloat16)
                if is_hyb
                else None
            ),
            near_ring_pos=(
                _alloc((self.slot_table_size, GLOBAL_NEAR_RING_SIZE), jnp.int32, fill_val=-1)
                if is_hyb
                else None
            ),
            quest_k_min=(
                _alloc(
                    (self.num_global_layers, self.page_pool_size, 2, HEAD_DIM),
                    jnp.bfloat16,
                    fill_val=jnp.inf,
                )
                if self.quest_top_k_pages is not None
                else None
            ),
            quest_k_max=(
                _alloc(
                    (self.num_global_layers, self.page_pool_size, 2, HEAD_DIM),
                    jnp.bfloat16,
                    fill_val=-jnp.inf,
                )
                if self.quest_top_k_pages is not None
                else None
            ),
            v_means_rot=(
                _alloc((self.num_global_layers, self.page_pool_size, 2, 8, HEAD_DIM), jnp.bfloat16)
                if is_k8v4
                else None
            ),
        )
        self.slots = SessionSlotStatesV3(
            swa_k_ring=_alloc((self.num_swa_layers, self.slot_table_size, 2, SWA_RING_SIZE, HEAD_DIM), jnp.int8),
            swa_v_ring=_alloc((self.num_swa_layers, self.slot_table_size, 2, SWA_RING_SIZE, HEAD_DIM), jnp.int8),
            swa_k_sc=_alloc((self.num_swa_layers, self.slot_table_size, 2, SWA_RING_SIZE), jnp.bfloat16),
            swa_v_sc=_alloc((self.num_swa_layers, self.slot_table_size, 2, SWA_RING_SIZE), jnp.bfloat16),
            swa_ring_pos=_alloc((self.slot_table_size, SWA_RING_SIZE), jnp.int32, fill_val=-1),
            conv_k=_alloc((self.num_layers, self.slot_table_size, 3, 256), jnp.bfloat16),
            conv_v=_alloc((self.num_layers, self.slot_table_size, 3, 256), jnp.bfloat16),
            conv_attn_post=_alloc((self.num_layers, self.slot_table_size, 3, self.post_conv_chans), jnp.bfloat16),
            conv_ffn_post=_alloc((self.num_layers, self.slot_table_size, 3, self.post_conv_chans), jnp.bfloat16),
        )
        self.dkv: DSparkSlotKVStateV3 | None = None
        self._dspark_arrs: _DSparkArraysV3 | None = None
        if dspark_weights is not None:
            self._dspark_arrs = _dspark_arrays(dspark_weights)
            self.dkv = DSparkSlotKVStateV3(
                k_ctx_swa=_alloc((4, self.slot_table_size, 2, self.dspark_swa_len, HEAD_DIM), jnp.bfloat16),
                v_ctx_swa=_alloc((4, self.slot_table_size, 2, self.dspark_swa_len, HEAD_DIM), jnp.bfloat16),
                ctx_pos_swa=_alloc((self.slot_table_size, self.dspark_swa_len), jnp.int32, fill_val=-1),
                k_pages_glob=_alloc((1, self.page_pool_size, 2, BLOCKSPEC_PAGE_SIZE, HEAD_DIM), jnp.int8),
                v_pages_glob=_alloc((1, self.page_pool_size, 2, BLOCKSPEC_PAGE_SIZE, HEAD_DIM), jnp.int8),
                k_scales_glob=_alloc((1, self.page_pool_size, 2, *sc_tile_2d), jnp.bfloat16),
                v_scales_glob=_alloc((1, self.page_pool_size, 2, *sc_tile_2d), jnp.bfloat16),
                last_f_rnn=_alloc((self.slot_table_size, HIDDEN_SIZE), jnp.bfloat16),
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
        self._pending_turn_think_meta: dict[int, tuple[str, float]] = {}
        self._tool_invoke_token_id_cache: int | None = None
        self._tool_invoke_token_id_resolved: bool = False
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
            eff_hot_ttl = self.idle_offload_ttl_s if self.idle_offload_ttl_s is not None else 1800.0
            sweep_iv = min(15.0, max(1.0, eff_hot_ttl / 4.0))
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
                ttl_hot_s=eff_hot_ttl,
                ttl_warm_s=max(eff_hot_ttl, float(host_warm_ttl_s)),
                auto_sweep_interval_s=sweep_iv,
                mesh=self.mesh,
                nvme_cache_dir=self.kv_disk_cache_dir,
                max_nvme_bytes=max(1, int(kv_disk_budget_bytes)),
                include_dspark_global=(dspark_weights is not None),
            )
            if self.prefix_cache is not None:
                def _on_prefix_snapshot_attached(h: bytes, snap: Any) -> None:
                    # Share the exact snapshot reference (whether BoundarySnapshot or
                    # CompactBoundarySnapshotV3) instead of decompressing a duplicate ~113 MiB
                    # copy per page; `_verified_tier_restore_page` materializes on restore.
                    wt_cur = getattr(self, "_write_through_worker", None)
                    if wt_cur is not None:
                        wt_cur.attach_snapshot_if_inflight(h, snap)
                    if self.tiered_kv is not None:
                        self.tiered_kv.attach_snapshot(h, snap)

                self.prefix_cache.set_on_snapshot_attached(_on_prefix_snapshot_attached)

        # Compiled caches:
        #   - `_fwd_fns`: `(is_prefill, B, Q, page_bucket, logits_mode)` (padded prefill chunks)
        #   - `_plain_decode_fns`: `(B, page_bucket, stochastic_mode[, shared_prefix])`
        #   - `_fused_dspark_fns`: `(B, page_bucket, stochastic_mode[, adaptive_verify, shared_prefix])`
        self._fwd_fns: dict[tuple[Any, ...], Callable] = {}
        self._plain_decode_fns: dict[tuple[Any, ...], Callable] = {}
        self._fused_dspark_fns: dict[tuple[Any, ...], Callable] = {}
        self._compile_lock = Lock()
        self._compile_cond = Condition(self._compile_lock)
        self._compile_quiesce_waiters: int = 0
        self._compiles_in_flight: dict[tuple[int, tuple[Any, ...]], Future] = {}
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
        self._extract_slot_fn = transfers.build_extract_slot_fn(self.mesh)
        self._restore_slot_fn = transfers.build_restore_slot_fn(self.mesh)
        self._extract_gkv_near_slot_fn = (
            transfers.build_extract_gkv_near_slot_fn(self.mesh) if is_hyb else None
        )
        self._restore_gkv_near_slot_fn = (
            transfers.build_restore_gkv_near_slot_fn(self.mesh) if is_hyb else None
        )
        self._extract_dkv_slot_fn = transfers.build_extract_dkv_slot_fn(self.mesh) if self.dkv is not None else None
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
        self._fused_extract_boundary_fn = build_extract_slot_boundary_tuple_fn(self.mesh)
        self._hybrid_extract_boundary_fn = (
            build_hybrid_extract_slot_boundary_tuple_fn(self.mesh) if is_hyb else None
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
        self._async_turn_parker: AsyncTurnParker | None = (
            AsyncTurnParker(
                self._materialize_and_commit_turn_park,
                on_error_release_pages_fn=self.prefix_cache.release_pages,
            )
            if (self.enable_turn_parking and isinstance(self.prefix_cache, TurnAwarePrefixCacheV3) and async_turn_parking)
            else None
        )
        if hicache_write_through is None:
            hicache_write_through = self._hicache_write_through_enabled()
        if self.tiered_kv is not None and hicache_write_through:
            try:
                wt_depth = max(1, int(os.environ.get("TORAD_TPU_HICACHE_WRITE_THROUGH_QUEUE_DEPTH", "32")))
            except ValueError:
                wt_depth = 32
            self._write_through_worker = AsyncWriteThroughMirrorWorker(
                self.tiered_kv,
                store_host_mirror_fn=self._store_host_mirror,
                prefix_cache=self.prefix_cache,
                max_pending=wt_depth,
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
        if hasattr(self, "_fused_dspark_compiled"):
            self._fused_dspark_compiled.clear()
        if hasattr(self, "_fused_dspark_fns"):
            self._fused_dspark_fns.clear()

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

    @staticmethod
    def _unpack_tier_page_leaves(
        extracted: Sequence[Any],
    ) -> tuple[Any, Any, Any, Any, Any | None, tuple[Any, Any, Any, Any] | None]:
        """Unpack 4 (plain), 5 (k8v4), 8 (plain+DSpark), or 9 (k8v4+DSpark) tier page leaves."""
        n = len(extracted)
        if n == 4:
            kp, vp, ks, vs = extracted
            return kp, vp, ks, vs, None, None
        if n == 5:
            kp, vp, ks, vs, vm = extracted
            return kp, vp, ks, vs, vm, None
        if n == 8:
            kp, vp, ks, vs, dkp, dvp, dks, dvs = extracted
            return kp, vp, ks, vs, None, (dkp, dvp, dks, dvs)
        if n == 9:
            kp, vp, ks, vs, vm, dkp, dvp, dks, dvs = extracted
            return kp, vp, ks, vs, vm, (dkp, dvp, dks, dvs)
        raise ValueError(f"Unexpected extracted tier page leaf count: {n}")

    @classmethod
    def _build_subpage_tail_from_extracted(
        cls,
        extracted: Sequence[Any],
        token_ids: Sequence[int],
        boundary_snapshot: BoundarySnapshot,
    ) -> SubPageTailSnapshot:
        total = len(token_ids)
        tail_len = total % BLOCKSPEC_PAGE_SIZE
        if tail_len <= 0:
            raise ValueError(f"Expected non-zero tail_len for total={total}")
        kp_d, vp_d, ks_d, vs_d, vm_d, ds_tup = cls._unpack_tier_page_leaves(extracted)
        ds_kw: dict[str, Any] = {}
        if ds_tup is not None:
            dkp_d, dvp_d, dks_d, dvs_d = ds_tup
            ds_kw = {
                "dspark_k_tail": dkp_d[..., :tail_len, :],
                "dspark_v_tail": dvp_d[..., :tail_len, :],
                "dspark_k_sc_tail": dks_d[..., :tail_len],
                "dspark_v_sc_tail": dvs_d[..., :tail_len],
            }
        return SubPageTailSnapshot.from_device(
            k_tail=kp_d[..., :tail_len, :],
            v_tail=vp_d[..., :tail_len, :],
            k_sc_tail=ks_d[..., :tail_len],
            v_sc_tail=vs_d[..., :tail_len],
            tail_tokens=token_ids[total - tail_len :],
            total_tokens=total,
            boundary_snapshot=boundary_snapshot,
            v_means_rot=vm_d,
            **ds_kw,
        )

    def capture_subpage_tail(
        self,
        tail_phys_page: int,
        token_ids: list[int] | tuple[int, ...],
        boundary_snapshot: BoundarySnapshot,
    ) -> SubPageTailSnapshot:
        extracted = jax.device_get(self._extract_tier_page_dev(tail_phys_page))
        return self._build_subpage_tail_from_extracted(extracted, token_ids, boundary_snapshot)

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
        tier = self.tiered_kv
        if tier is None or tier.refresh_resident_page(
            page_hash, snapshot=snapshot, boundary_tokens=boundary_tokens, pinned=pinned
        ) or host_page is None:
            return
        kp, vp, ks, vs, vm, ds_tup = self._unpack_tier_page_leaves(host_page)
        if ds_tup is not None:
            dkp, dvp, dks, dvs = ds_tup
            raw_page = KVPage(
                k=kp, v=vp, k_scales=ks, v_scales=vs, v_means_rot=vm,
                dspark_k=dkp, dspark_v=dvp, dspark_k_scales=dks, dspark_v_scales=dvs,
            )
        else:
            raw_page = KVPage(k=kp, v=vp, k_scales=ks, v_scales=vs, v_means_rot=vm)
        page = tier.normalize_page(raw_page)
        scrubber = getattr(self, "kv_page_scrubber", None)
        if scrubber is not None:
            try:
                scrubber.register_page(
                    page_hash, page.k, page.v, page.k_scales, page.v_scales, page.v_means_rot
                )
                if (
                    page.dspark_k is not None
                    and page.dspark_v is not None
                    and page.dspark_k_scales is not None
                    and page.dspark_v_scales is not None
                ):
                    scrubber.register_page(
                        b"dspark:" + page_hash,
                        page.dspark_k,
                        page.dspark_v,
                        page.dspark_k_scales,
                        page.dspark_v_scales,
                    )
            except Exception as exc:
                print(f"[kv mirror] checksum registration failed: {exc}", file=sys.stderr)
        tier.insert_page(
            page_hash, page,
            snapshot=snapshot, boundary_tokens=boundary_tokens, pinned=pinned,
        )
        tier.mirror_page_async(page_hash)

    @staticmethod
    def _is_tier2_mirrored(tier: Any, page_hash: bytes) -> bool:
        if tier is None:
            return False
        meta_fn = getattr(tier, "get_entry_metadata", None)
        if callable(meta_fn):
            in_host, in_hbm, _snap, _bt = meta_fn(page_hash)
            if in_host:
                return True
            if in_hbm:
                hp = getattr(tier, "host_pool", None)
                return hp is None or not hasattr(hp, "num_free") or int(hp.num_free) > 0
            return False
        has_fn = getattr(tier, "has_page", None)
        return bool(has_fn(page_hash)) if callable(has_fn) else False

    @staticmethod
    def _demote_tier_page_preserving_pin(tier: Any, page_hash: bytes) -> None:
        if tier is None:
            return
        demote_fn = getattr(tier, "demote_to_host", None)
        if not callable(demote_fn):
            return
        lock = getattr(tier, "_lock", None)
        entries = getattr(tier, "_entries", None)
        if lock is not None and isinstance(entries, dict):
            with lock:
                ent = entries.get(page_hash)
                was_pinned = bool(ent is not None and getattr(ent, "pinned", False))
                if was_pinned and ent is not None:
                    ent.pinned = False
                try:
                    demote_fn(page_hash)
                except Exception:
                    pass
                finally:
                    if was_pinned and ent is not None:
                        ent.pinned = True
        else:
            try:
                demote_fn(page_hash)
            except Exception:
                pass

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
            lambda h: self._is_tier2_mirrored(tier, h),
            candidate_hashes=candidate_hashes,
        )
        if not evicted:
            return 0
        refresh_fn = getattr(tier, "refresh_resident_page", None)
        for h, phys, snap, b_toks, _par in evicted:
            if callable(refresh_fn):
                try:
                    refresh_fn(h, snapshot=snap, boundary_tokens=b_toks)
                except Exception:
                    pass
            self._demote_tier_page_preserving_pin(tier, h)
            self._free_pages.append(int(phys))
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
            # With lazy on-eviction Tier-2 mirroring (`_close_mirror_batch_size == 0`), idle HBM
            # pages past `idle_offload_ttl_s` are not yet mirrored in `tiered_kv`. Lazily mirror
            # and demote up to one bounded mirror batch per sweep tick so idle contexts offload to
            # Host DDR5 RAM without blocking active decode or dropping unmirrored pages.
            ttl_s = self.idle_offload_ttl_s
            idle_budget = self._evict_mirror_budget()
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
            nvme_tier = getattr(self.tiered_kv, "_nvme_tier", None)
            if nvme_tier is not None:
                n_stats = nvme_tier.stats()
                nvme_used = int(n_stats.get("disk_bytes_used", 0) or 0)
                nvme_max = int(getattr(nvme_tier, "max_disk_bytes", 0) or 0)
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
                    max(1, self._evict_mirror_budget()),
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
        tier = self.tiered_kv
        restored = tier.get_restore_page(page_hash) if tier is not None else None
        if restored is None:
            return None
        page, snap = restored
        if snap is not None and not isinstance(snap, BoundarySnapshot):
            snap = decompress_boundary_snapshot(snap)
        has_paged_dspark = self._uses_paged_dspark_kv()
        if has_paged_dspark:
            if (
                page.dspark_k is None
                or page.dspark_v is None
                or page.dspark_k_scales is None
                or page.dspark_v_scales is None
            ):
                return None
            if (
                not bool(np.all(np.isfinite(np.asarray(page.dspark_k_scales, dtype=np.float32))))
                or not bool(np.all(np.isfinite(np.asarray(page.dspark_v_scales, dtype=np.float32))))
            ):
                return None
            if snap is not None and not self.boundary_dspark_compatible(snap):
                snap = None
        if getattr(getattr(self, "gkv", None), "v_means_rot", None) is not None:
            if page.v_means_rot is None:
                return None
            if not bool(np.all(np.isfinite(np.asarray(page.v_means_rot, dtype=np.float32)))):
                return None
        scrubber = getattr(self, "kv_page_scrubber", None)
        if scrubber is not None:
            result = scrubber.verify_page(
                page_hash, page.k, page.v, page.k_scales, page.v_scales, page.v_means_rot
            )
            if not result.ok and (getattr(result, "quarantined", False) or result.reason != "unregistered"):
                return None
            if has_paged_dspark and page.dspark_k is not None:
                d_res = scrubber.verify_page(
                    b"dspark:" + page_hash,
                    page.dspark_k,
                    page.dspark_v,
                    page.dspark_k_scales,
                    page.dspark_v_scales,
                )
                if not d_res.ok and (getattr(d_res, "quarantined", False) or d_res.reason != "unregistered"):
                    return None
        return page, snap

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
        nvme = getattr(self.tiered_kv, "_nvme_tier", None)
        raw_entries = getattr(self.tiered_kv, "_entries", None)
        wt = getattr(self, "_write_through_worker", None)
        wt_pending = wt is not None and wt.pending_count > 0
        if isinstance(raw_entries, dict) and not raw_entries and nvme is None and not wt_pending:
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
        pinned_tail_end_indices: set[int] = set()
        pinned_map = getattr(self.prefix_cache, "_pinned_prefixes", None)
        pin_match_fn = getattr(self.prefix_cache, "_pin_matches", None)
        pc_lock = getattr(self.prefix_cache, "_lock", None)
        if isinstance(pinned_map, dict) and pinned_map and callable(pin_match_fn):
            if pc_lock is not None:
                with pc_lock:
                    pins_snap = list(pinned_map.values())
            else:
                pins_snap = list(pinned_map.values())
            for pin_obj in pins_snap:
                n_ph = len(getattr(pin_obj, "page_hashes", ()))
                if (
                    0 < n_ph <= max_pages
                    and int(getattr(pin_obj, "total_tokens", 0)) < n_tok
                    and getattr(pin_obj, "tail_snapshot", None) is not None
                    and pin_match_fn(pin_obj, cand_hashes, prompt_tokens)
                ):
                    pinned_tail_end_indices.add(n_ph - 1)
        best_tier2_idx = -1
        for idx, h in enumerate(cand_hashes):
            if self.prefix_cache.get_entry(h) is not None:
                continue
            in_host, in_hbm, snapshot, _ = self.tiered_kv.get_entry_metadata(h)
            if in_host or in_hbm or (nvme is not None and nvme.has_page(h)):
                if (
                    snapshot is not None
                    or idx in pinned_tail_end_indices
                    or (nvme is not None and nvme.has_snapshot(h))
                ):
                    best_tier2_idx = idx
                continue
            break
        if best_tier2_idx < 0:
            return (), 0
        target = tuple(cand_hashes[: best_tier2_idx + 1])
        missing = sum(1 for h in target if self.prefix_cache.get_entry(h) is None)
        return target, missing

    def _restore_host_pages_bounded(
        self,
        target_hashes: Sequence[bytes],
        *,
        max_restore_pages: int | None = None,
        staged_pins: list[bytes] | None = None,
    ) -> tuple[int, bool]:
        """Restore up to `max_restore_pages` missing Tier-2 pages (`(restored_count, is_complete)`)."""
        if not target_hashes or self.tiered_kv is None or self.prefix_cache is None:
            return 0, True
        restored = 0
        pending_batch: list[tuple[bytes | None, bytes, int, KVPage, BoundarySnapshot | None]] = []
        is_int4_mode = self.global_kv_mode in ("int4", "hybrid_int4")
        is_v_int4 = self.global_kv_mode in ("int4", "hybrid_int4", "k8v4_for")
        require_vm = getattr(self.gkv, "v_means_rot", None) is not None

        allocated: set[int] = set()
        local_pins: list[bytes] = []
        held_set = set(staged_pins) if staged_pins is not None else set()
        sync_mirror_rem = [self._evict_mirror_budget()]
        more_remaining = False
        aborted = False
        try:
            # Pass 1: Pin every already-resident prefix page first so eviction cannot drop our own ancestors.
            resident_by_idx: dict[int, int] = {}
            pin_parent: bytes | None = None
            for idx, h in enumerate(target_hashes):
                existing = self.prefix_cache.get_entry(h)
                if existing is not None:
                    if staged_pins is not None:
                        if h not in held_set:
                            self.prefix_cache.insert_or_pin_page(pin_parent, h, existing.phys_page)
                            staged_pins.append(h)
                            held_set.add(h)
                    else:
                        self.prefix_cache.insert_or_pin_page(pin_parent, h, existing.phys_page)
                        local_pins.append(h)
                    resident_by_idx[idx] = existing.phys_page
                pin_parent = h

            total_missing = len(target_hashes) - len(resident_by_idx)
            if total_missing <= 0:
                return 0, True
            target_this_step = (
                min(total_missing, max(1, int(max_restore_pages)))
                if max_restore_pages is not None
                else total_missing
            )

            # Pass 2: Pre-evict the deficit for this slice only (`<= 16` pages when chunked -> <15ms!).
            if target_this_step > len(self._free_pages):
                self.drain_async_reclaims()
            deficit = target_this_step - len(self._free_pages)
            if deficit > 0:
                reclaimed = self._evict_prefix_pages_with_tier2_mirror(
                    deficit, mirror_budget_ref=sync_mirror_rem
                )
                if reclaimed:
                    self._free_pages.extend(reclaimed)

            # Pass 3: Fetch & stage up to `target_this_step` missing Tier-2 pages.
            parent_h: bytes | None = None
            for idx, h in enumerate(target_hashes):
                if idx in resident_by_idx:
                    parent_h = h
                    continue
                if len(pending_batch) >= target_this_step:
                    more_remaining = True
                    break
                restored_page = self._verified_tier_restore_page(h)
                if restored_page is None:
                    aborted = True
                    break
                kv_p, snap = restored_page
                if not self._free_pages:
                    self.drain_async_reclaims()
                if not self._free_pages:
                    reclaimed = self._evict_prefix_pages_with_tier2_mirror(
                        1,
                        mirror_budget_ref=sync_mirror_rem,
                        allow_mirrored_pinned_fallback=True,
                    )
                    if reclaimed:
                        self._free_pages.extend(reclaimed)
                if not self._free_pages:
                    aborted = True
                    break
                new_phys = self._free_pages.pop()
                allocated.add(new_phys)
                pending_batch.append((parent_h, h, new_phys, kv_p, snap))
                parent_h = h

            cap = H2D_RESTORE_BATCH_PAGES
            for b_start in range(0, len(pending_batch), cap):
                chunk = pending_batch[b_start : b_start + cap]
                phys_arr, batch_np = pack_host_pages_for_batch_restore(
                    [it[3] for it in chunk],
                    [it[2] for it in chunk],
                    is_int4_mode=is_int4_mode,
                    is_v_int4=is_v_int4,
                    require_v_means_rot=require_vm,
                    batch_cap=cap,
                )
                self.gkv = self._batch_restore_gkv_pages_fn(
                    self.gkv,
                    jax.device_put(phys_arr, self._sharding_rep),
                    self._put_sharded_np_tree(batch_np),
                )
                batch_restore_d = getattr(self, "_batch_restore_dkv_pages_fn", None)
                if getattr(self, "dkv", None) is not None and batch_restore_d is not None:
                    ds_packed = pack_dspark_pages_for_batch_restore(
                        [it[3] for it in chunk],
                        [it[2] for it in chunk],
                        batch_cap=cap,
                    )
                    if ds_packed is not None:
                        ds_phys, ds_batch = ds_packed
                        self.dkv = batch_restore_d(
                            self.dkv,
                            jax.device_put(ds_phys, self._sharding_rep),
                            self._put_sharded_np_tree(ds_batch),
                        )
                for p_parent, p_h, p_phys, _kvp, p_snap in chunk:
                    canon, deduped = self.prefix_cache.insert_or_pin_page(
                        p_parent, p_h, p_phys, snapshot=p_snap
                    )
                    if staged_pins is not None:
                        if p_h not in held_set:
                            staged_pins.append(p_h)
                            held_set.add(p_h)
                        else:
                            self.prefix_cache.release_pages((p_h,))
                    else:
                        local_pins.append(p_h)
                    allocated.remove(p_phys)
                    if deduped and canon != p_phys:
                        self._free_pages.append(p_phys)
                    restored += 1
        finally:
            if local_pins:
                self.prefix_cache.release_pages(local_pins)
            self._free_pages.extend(allocated)
        return restored, (not more_remaining or aborted)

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
        if self.prefix_cache is None:
            raise RuntimeError("Prefix cache must be enabled for KV materialization")
        phys_ids: list[int] = []
        allocated: set[int] = set()
        pinned_hashes: list[bytes] = []
        pending_restore: list[tuple[int, bytes, int, KVPage, BoundarySnapshot | None]] = []
        is_int4_mode = self.global_kv_mode in ("int4", "hybrid_int4")
        is_v_int4 = self.global_kv_mode in ("int4", "hybrid_int4", "k8v4_for")
        require_vm = getattr(self.gkv, "v_means_rot", None) is not None

        def pin(idx, h, phys, snapshot=None):
            parent = hashes[idx - 1] if idx else None
            canon, _ = self.prefix_cache.insert_or_pin_page(parent, h, phys, snapshot=snapshot)
            pinned_hashes.append(h)
            return int(canon)

        keep_pins = False
        sync_mirror_rem = [self._evict_mirror_budget()]
        try:
            # Pass 1: Pin EVERY already-resident input page FIRST so bulk eviction can never
            # evict our own resident pages before we restore the missing ones.
            resident_phys: dict[int, int] = {}
            for idx, h in enumerate(hashes):
                existing = self.prefix_cache.get_entry(h)
                if existing is not None:
                    resident_phys[idx] = pin(idx, h, existing.phys_page)

            # Pass 2: Pre-evict the exact deficit in ONE call (resident inputs are already pinned).
            missing_in_hbm = len(hashes) - len(resident_phys)
            if missing_in_hbm > len(self._free_pages):
                self.drain_async_reclaims()
            deficit = missing_in_hbm - len(self._free_pages)
            if deficit > 0:
                self._free_pages.extend(
                    self._evict_prefix_pages_with_tier2_mirror(
                        deficit, mirror_budget_ref=sync_mirror_rem
                    )
                )

            # Pass 3: Materialize missing pages.
            for idx, h in enumerate(hashes):
                if idx in resident_phys:
                    phys_ids.append(resident_phys[idx])
                    continue
                restored = self._verified_tier_restore_page(h)
                if restored is None:
                    raise RuntimeError(f"Missing KV page {h.hex()} during materialization")
                kv_p, snapshot = restored
                if not self._free_pages:
                    self.drain_async_reclaims()
                if not self._free_pages:
                    self._free_pages.extend(
                        self._evict_prefix_pages_with_tier2_mirror(
                            1, mirror_budget_ref=sync_mirror_rem
                        )
                    )
                if not self._free_pages:
                    raise KVPagePoolExhausted(())
                phys = self._free_pages.pop()
                allocated.add(phys)
                phys_ids.append(phys)
                pending_restore.append((idx, h, phys, kv_p, snapshot))

            cap = H2D_RESTORE_BATCH_PAGES
            for b_start in range(0, len(pending_restore), cap):
                chunk = pending_restore[b_start : b_start + cap]
                phys_arr, batch_np = pack_host_pages_for_batch_restore(
                    [it[3] for it in chunk], [it[2] for it in chunk],
                    is_int4_mode=is_int4_mode, is_v_int4=is_v_int4,
                    require_v_means_rot=require_vm, batch_cap=cap,
                )
                self.gkv = self._batch_restore_gkv_pages_fn(
                    self.gkv, jax.device_put(phys_arr, self._sharding_rep),
                    self._put_sharded_np_tree(batch_np),
                )
                batch_restore_d = getattr(self, "_batch_restore_dkv_pages_fn", None)
                if getattr(self, "dkv", None) is not None and batch_restore_d is not None:
                    ds_packed = pack_dspark_pages_for_batch_restore(
                        [it[3] for it in chunk], [it[2] for it in chunk], batch_cap=cap,
                    )
                    if ds_packed is not None:
                        ds_phys, ds_batch = ds_packed
                        self.dkv = batch_restore_d(
                            self.dkv,
                            jax.device_put(ds_phys, self._sharding_rep),
                            self._put_sharded_np_tree(ds_batch),
                        )
                for idx, h, phys, _, snapshot in chunk:
                    canon = pin(idx, h, phys, snapshot=snapshot)
                    allocated.remove(phys)
                    if canon != phys:
                        self._free_pages.append(phys)
                        phys_ids[idx] = canon
            keep_pins = pin_for_session
            return phys_ids
        finally:
            if not keep_pins:
                self.prefix_cache.release_pages(pinned_hashes)
            self._free_pages.extend(allocated)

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
        self, sessions: list[LiveSession | None], *, override_pages: int | None = None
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

    @staticmethod
    def _compute_shared_far_pages(active_sessions: list[LiveSession]) -> int:
        """Count contiguous far KV pages (`<= (len - 1024) // 1024`) shared across `active_sessions`."""
        if len(active_sessions) < 2:
            return 0
        rel_ext = BLOCKSPEC_PAGE_SIZE
        min_far = min(
            max(len(s.token_ids) - rel_ext, 0) // BLOCKSPEC_PAGE_SIZE
            for s in active_sessions
        )
        if min_far <= 0:
            return 0
        pt0 = active_sessions[0].page_table
        shared = 0
        for p_idx in range(min_far):
            phys0 = pt0[p_idx]
            if all(s.page_table[p_idx] == phys0 for s in active_sessions[1:]):
                shared += 1
            else:
                break
        return shared

    def _get_fwd_fn(
        self,
        is_prefill: bool,
        batch_size: int,
        q_len: int,
        page_bucket: int,
        logits_mode: str = "all",
        *,
        use_padded_prefill: bool = False,
        has_vision: bool = False,
    ) -> Callable:
        key: tuple[Any, ...] = (
            (is_prefill, batch_size, q_len, page_bucket, logits_mode)
            if use_padded_prefill
            else (is_prefill, batch_size, q_len, page_bucket, logits_mode, "unpadded")
        )
        if has_vision:
            key = key + ("vision",)
        if key in self._fwd_fns:
            return self._fwd_fns[key]
        with self._compile_lock:
            if key not in self._fwd_fns:
                n_tok = batch_size * q_len
                # Always use exact worst-case tile bound (zero dropped routes; dynamic Pallas grid
                # runs ONLY `num_active_tiles` tiles so unused slots cost zero TPU compute!).
                max_tiles = choose_moe_max_tiles(n_tok, NUM_EXPERTS_PER_TOK, self.experts_per_chip)
                self._fwd_fns[key] = _make_sharded_forward_fn(
                    self.mesh,
                    num_layers=self.num_layers,
                    group_size=self.weights.group_size,
                    log_scale_floor=self.weights.log_scale_floor,
                    log_scale_alpha=self.weights.log_scale_alpha,
                    situ_beta=self.weights.situ_beta,
                    situ_linear_beta=self.weights.situ_linear_beta,
                    qk_clip=self.weights.qk_clip,
                    rel_clip_thr=self.weights.rel_clip,
                    route_scale=self.weights.route_scale,
                    final_logit_softcapping=self.weights.final_logit_softcapping,
                    unpadded_vocab_size=self.weights.unpadded_vocab_size,
                    moe_max_tiles=max_tiles,
                    is_prefill=is_prefill,
                    global_num_splits=min(16, max(1, page_bucket)),
                    logits_mode=logits_mode,
                    compute_taps=(self.dspark_weights is not None),
                    use_padded_prefill=use_padded_prefill,
                    ici_wire_mode=self.ici_wire_mode,
                    has_vision=has_vision,
                )
        return self._fwd_fns[key]

    def _get_plain_decode_fn(
        self,
        batch_size: int,
        page_bucket: int,
        *,
        stochastic_mode: str = "greedy",
        enable_shared_prefix: bool = False,
    ) -> Callable:
        key: tuple[Any, ...] = (
            (batch_size, page_bucket, stochastic_mode, True)
            if enable_shared_prefix
            else (batch_size, page_bucket, stochastic_mode)
        )
        if key in self._plain_decode_fns:
            return self._plain_decode_fns[key]
        with self._compile_lock:
            if key not in self._plain_decode_fns:
                max_tiles = choose_moe_max_tiles(batch_size, NUM_EXPERTS_PER_TOK, self.experts_per_chip)
                has_dspark = self.dspark_weights is not None
                self._plain_decode_fns[key] = _make_plain_decode_step_fn(
                    self.mesh,
                    num_layers=self.num_layers,
                    group_size=self.weights.group_size,
                    log_scale_floor=self.weights.log_scale_floor,
                    log_scale_alpha=self.weights.log_scale_alpha,
                    situ_beta=self.weights.situ_beta,
                    situ_linear_beta=self.weights.situ_linear_beta,
                    qk_clip=self.weights.qk_clip,
                    rel_clip_thr=self.weights.rel_clip,
                    route_scale=self.weights.route_scale,
                    final_logit_softcapping=self.weights.final_logit_softcapping,
                    unpadded_vocab_size=self.weights.unpadded_vocab_size,
                    moe_max_tiles=max_tiles,
                    global_num_splits=(1 if batch_size == 1 else min(2, max(1, page_bucket))),
                    has_dspark=has_dspark,
                    dspark_rope_freq_base=(
                        self.dspark_weights.rope_freq_base if self.dspark_weights is not None else 1_000_000.0
                    ),
                    stochastic_mode=stochastic_mode,
                    enable_shared_prefix=enable_shared_prefix,
                    ici_wire_mode=self.ici_wire_mode,
                    stop_token_ids=self.stop_token_ids,
                    quest_top_k_pages=self.quest_top_k_pages,
                    quest_min_context_tokens=self.quest_min_context_tokens if self.quest_top_k_pages else 0,
                )
        return self._plain_decode_fns[key]

    def _get_fused_dspark_fn(
        self,
        batch_size: int,
        page_bucket: int,
        *,
        stochastic_mode: str = "greedy",
        enable_adaptive_verify: bool = False,
        enable_shared_prefix: bool = False,
    ) -> Callable:
        dk = max(1, self.draft_k_for_batch(batch_size))
        vq = dk + 1
        key: tuple[Any, ...] = (
            batch_size,
            page_bucket,
            stochastic_mode,
            enable_adaptive_verify,
            enable_shared_prefix,
            dk,
        )
        if key in self._fused_dspark_fns:
            return self._fused_dspark_fns[key]
        with self._compile_lock:
            if key not in self._fused_dspark_fns:
                assert self.dspark_weights is not None
                n_tok = batch_size * vq
                max_tiles = choose_moe_max_tiles(n_tok, NUM_EXPERTS_PER_TOK, self.experts_per_chip)
                self._fused_dspark_fns[key] = _make_fused_dspark_step_fn(
                    self.mesh,
                    num_layers=self.num_layers,
                    group_size=self.weights.group_size,
                    log_scale_floor=self.weights.log_scale_floor,
                    log_scale_alpha=self.weights.log_scale_alpha,
                    situ_beta=self.weights.situ_beta,
                    situ_linear_beta=self.weights.situ_linear_beta,
                    qk_clip=self.weights.qk_clip,
                    rel_clip_thr=self.weights.rel_clip,
                    route_scale=self.weights.route_scale,
                    final_logit_softcapping=self.weights.final_logit_softcapping,
                    unpadded_vocab_size=self.weights.unpadded_vocab_size,
                    moe_max_tiles=max_tiles,
                    dspark_rope_freq_base=self.dspark_weights.rope_freq_base,
                    dspark_final_logit_softcapping=self.dspark_weights.final_logit_softcapping,
                    dspark_unpadded_vocab_size=self.dspark_weights.unpadded_vocab_size,
                    global_num_splits=(1 if batch_size == 1 else min(2, max(1, page_bucket))),
                    stochastic_mode=stochastic_mode,
                    enable_adaptive_verify=enable_adaptive_verify,
                    enable_shared_prefix=enable_shared_prefix,
                    ici_wire_mode=self.ici_wire_mode,
                    draft_depth=dk,
                    stop_token_ids=self.stop_token_ids,
                    quest_top_k_pages=self.quest_top_k_pages,
                    quest_min_context_tokens=self.quest_min_context_tokens if self.quest_top_k_pages else 0,
                )
        return self._fused_dspark_fns[key]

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
        return bool(self._compiles_in_flight)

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

    def close(self) -> None:
        """Stop producers before closing the offload tier they write to."""
        with ExitStack() as cleanup:
            # Callbacks run in reverse order, even if a producer fails to close.
            if self.tiered_kv is not None:
                cleanup.callback(self.tiered_kv.close)
            if self._write_through_worker is not None:
                cleanup.callback(self._write_through_worker.close)
            if self._async_snapshotter is not None:
                cleanup.callback(self._async_snapshotter.close, wait=False, timeout=5.0)
            if self._async_turn_parker is not None:
                cleanup.callback(self._async_turn_parker.close)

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
            raise RuntimeError(f"All {self.max_slots} session slots are occupied")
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

    def _materialize_and_commit_turn_park(self, job: PendingTurnParkJob) -> tuple[int, list[int]]:
        """Background worker body for `AsyncTurnParker`: materializes already-sliced device arrays on host
        without touching live `self.gkv`/`self.slots`/`self.dkv`, commits turn, and returns `(slot_id, freed_pages)`."""
        assert isinstance(self.prefix_cache, TurnAwarePrefixCacheV3)
        total = len(job.token_ids)
        full_pages = total // BLOCKSPEC_PAGE_SIZE
        expected_pages = (total + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE

        if job.device_tail_tuple is not None:
            raw_b, tail_host = jax.device_get((job.device_boundary_tuple, job.device_tail_tuple))
        else:
            raw_b = jax.device_get(job.device_boundary_tuple)
            tail_host = None
        host_b = copy_payload_to_host(raw_b)
        swa_tup, conv_tup, dkv_tup = host_b[0], host_b[1], (host_b[2] if len(host_b) > 2 else None)
        end_snap = BoundarySnapshot(
            swa_state=swa_tup,
            conv_state=conv_tup,
            dspark_state=dkv_tup,
            boundary_tokens=total,
        )

        tail_snap: SubPageTailSnapshot | None = None
        if tail_host is not None:
            tail_snap = self._build_subpage_tail_from_extracted(tail_host, job.token_ids, end_snap)
        if self._async_snapshotter is not None:
            self._async_snapshotter.wait_for_hashes(job.cached_page_hashes)

        aligned_snap_existing: BoundarySnapshot | None = None
        all_h = self.prefix_cache.compute_page_hashes(job.token_ids) if full_pages > 0 else []
        if full_pages > 0:
            last_ent = self.prefix_cache.get_entry(all_h[full_pages - 1])
            if last_ent is not None and last_ent.snapshot is not None:
                aligned_snap_existing = last_ent.snapshot

        pending_meta = getattr(self, "_pending_turn_think_meta", None)
        finish_reason, think_deadline = (
            pending_meta.pop(id(job), ("stop", 0.0)) if isinstance(pending_meta, dict) else ("stop", 0.0)
        )
        reclaimed_dups, private_tail = self.prefix_cache.commit_completed_turn(
            job.token_ids,
            job.page_table[:expected_pages],
            already_cached_hashes=job.cached_page_hashes,
            boundary_snapshot=end_snap,
            tail_snapshot=tail_snap,
            aligned_boundary_snapshot=aligned_snap_existing,
            release_caller_pins=True,
            finish_reason=finish_reason,
            tool_think_deadline=think_deadline,
        )
        if full_pages > 0:
            last_full_h = all_h[full_pages - 1]
            aligned_bt = full_pages * BLOCKSPEC_PAGE_SIZE
            last_snap_mat = end_snap if aligned_bt == total else aligned_snap_existing
            if last_snap_mat is not None:
                wt = getattr(self, "_write_through_worker", None)
                if wt is not None:
                    wt.attach_snapshot_if_inflight(
                        last_full_h, last_snap_mat, boundary_tokens=aligned_bt
                    )
                if self.tiered_kv is not None:
                    self.tiered_kv.attach_snapshot(
                        last_full_h, last_snap_mat, boundary_tokens=aligned_bt
                    )
        for p_idx, host_page in job.host_mirror_pages:
            try:
                h = all_h[p_idx]
                ent = self.prefix_cache.get_entry(h)
                if ent is not None and ent.phys_page != job.page_table[p_idx]:
                    # Decode computed a duplicate of a cached page.
                    continue
                boundary_tokens = (p_idx + 1) * BLOCKSPEC_PAGE_SIZE
                snapshot = end_snap if boundary_tokens == total else (
                    ent.snapshot if ent is not None else None
                )
                self._store_host_mirror(
                    h, host_page, snapshot=snapshot, boundary_tokens=boundary_tokens,
                )
            except Exception as exc:
                print(f"[kv mirror] post-park mirror failed: {exc}", file=sys.stderr)

        z_reclaimed = self.prefix_cache.drain_reclaimed_pages()
        extra_overalloc = job.page_table[expected_pages:]
        freed_all: list[int] = []
        freed_all.extend(reclaimed_dups)
        freed_all.extend(private_tail)
        freed_all.extend(extra_overalloc)
        if z_reclaimed:
            freed_all.extend(z_reclaimed)
        return job.slot_id, freed_all

    @staticmethod
    def _close_mirror_batch_size() -> int:
        # Default 0: never stall active decode on close_session() by copying gigabytes of HBM pages
        # to Host DDR5 while they are still HBM-resident. Pages mirror lazily on actual eviction in
        # `_evict_prefix_pages_with_tier2_mirror`. Set TORAD_TPU_MAX_MIRROR_PAGES_PER_CLOSE > 0 to
        # opt into eager close-time mirroring.
        try:
            return max(0, int(os.environ.get("TORAD_TPU_MAX_MIRROR_PAGES_PER_CLOSE", "0")))
        except ValueError:
            return 0

    @staticmethod
    def _hicache_write_through_enabled() -> bool:
        raw = os.environ.get("TORAD_TPU_HICACHE_WRITE_THROUGH", "1").strip().lower()
        return raw not in ("0", "false", "no", "off")

    @staticmethod
    def _evict_mirror_budget() -> int:
        # Cap unmirrored on-eviction backup pages per eviction batch (default 64, batched in 16-page
        # slices or queued asynchronously via AsyncWriteThroughMirrorWorker) so evicted 285K sessions
        # preserve their contiguous prefix chain when Host DDR5 has free slots.
        try:
            return max(0, int(os.environ.get("TORAD_TPU_MAX_MIRROR_PAGES_PER_EVICT", "64")))
        except ValueError:
            return 64

    def _resolve_tool_invoke_token_id(self) -> int | None:
        if getattr(self, "_tool_invoke_token_id_resolved", False):
            return getattr(self, "_tool_invoke_token_id_cache", None)
        tok = getattr(self, "tokenizer", None)
        if tok is None:
            return None
        tid: int | None = None
        gv = getattr(tok, "get_vocab", None)
        if callable(gv):
            try:
                voc = gv()
                if isinstance(voc, dict) and CONTENT_TOOL_JSON in voc:
                    tid = int(voc[CONTENT_TOOL_JSON])
            except Exception:
                tid = None
        self._tool_invoke_token_id_cache = tid
        self._tool_invoke_token_id_resolved = True
        return tid

    def _infer_turn_completion_signal(
        self,
        sess: LiveSession,
        *,
        finish_reason: str | None = None,
        assistant_tool_names: Sequence[str] = (),
    ) -> tuple[str, tuple[str, ...]]:
        names = tuple(str(n) for n in assistant_tool_names if n)
        if finish_reason is not None and str(finish_reason).strip():
            return str(finish_reason).strip().lower(), names
        if names:
            return "tool_calls", names
        prompt_n = int(getattr(sess, "prompt_token_count", 0) or 0)
        if prompt_n <= 0 or len(sess.token_ids) <= prompt_n:
            return "stop", ()
        tool_tid = self._resolve_tool_invoke_token_id()
        if tool_tid is None:
            return "stop", ()
        gen = sess.token_ids[prompt_n:]
        if tool_tid not in gen:
            return "stop", ()
        inferred_names: list[str] = []
        tok = getattr(self, "tokenizer", None)
        dec_fn = getattr(tok, "decode", None) if tok is not None else None
        if callable(dec_fn):
            try:
                for idx, t in enumerate(gen):
                    if t == tool_tid:
                        win = gen[max(0, idx - 6) : idx]
                        if win:
                            txt = str(dec_fn(win)).strip()
                            for sep in ("<|message_model|>", "|>"):
                                if sep in txt:
                                    txt = txt.rsplit(sep, 1)[-1].strip()
                            if txt:
                                inferred_names.append(txt)
            except Exception:
                pass
        return "tool_calls", tuple(inferred_names)

    def _observe_turn_think_window_on_close(
        self,
        sess: LiveSession,
        *,
        page_hashes: Sequence[bytes],
        finish_reason: str | None = None,
        assistant_tool_names: Sequence[str] = (),
    ) -> tuple[str, float]:
        eff_finish, eff_tools = self._infer_turn_completion_signal(
            sess, finish_reason=finish_reason, assistant_tool_names=assistant_tool_names
        )
        ttp = getattr(self, "think_time_predictor", None)
        if ttp is None:
            return eff_finish, 0.0
        try:
            s_key = (
                f"prefix:{page_hashes[-1].hex()[:16]}"
                if page_hashes
                else f"sess:{sess.session_id}"
            )
            _, _, deadline = ttp.observe_completed_turn_and_deadline(
                s_key,
                tenant_id=getattr(sess, "tenant_id", "default") or "default",
                assistant_tool_names=eff_tools,
                finish_reason=eff_finish,
                page_hashes=page_hashes,
            )
            return eff_finish, float(deadline)
        except Exception:
            return eff_finish, 0.0

    def _enqueue_write_through_pages_locked(
        self,
        sess: LiveSession,
        *,
        hashes: Sequence[bytes],
        end_snapshot: BoundarySnapshot | None = None,
    ) -> int:
        """Submit unmirrored full pages of `sess` to `AsyncWriteThroughMirrorWorker` (0 sync D2H)."""
        wt = getattr(self, "_write_through_worker", None)
        if (
            wt is None
            or self.tiered_kv is None
            or getattr(self, "_extract_gkv_page_fn", None) is None
            or not hashes
        ):
            return 0
        total = len(sess.token_ids)
        queued = 0
        for p_idx, h in enumerate(hashes):
            if p_idx >= len(sess.page_table):
                break
            phys = int(sess.page_table[p_idx])
            ent = self.prefix_cache.get_entry(h) if self.prefix_cache is not None else None
            if ent is not None and ent.phys_page != phys:
                phys = int(ent.phys_page)
            boundary_tokens = (p_idx + 1) * BLOCKSPEC_PAGE_SIZE
            snap = (
                end_snapshot
                if (end_snapshot is not None and boundary_tokens == total)
                else (ent.snapshot if ent is not None else None)
            )
            if wt.submit_page(
                h,
                lambda _p=phys: self._extract_tier_page_dev(_p),
                snapshot=snap,
                boundary_tokens=boundary_tokens,
            ):
                queued += 1
        return queued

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
        evict_meta_fn = getattr(self.prefix_cache, "evict_pages_with_meta", None)
        refresh_fn = getattr(tier, "refresh_resident_page", None) if tier is not None else None
        extract_fn = getattr(self, "_extract_gkv_page_fn", None)
        if tier is None or not callable(evict_meta_fn) or not callable(refresh_fn) or extract_fn is None:
            if tier is not None and callable(evict_meta_fn) and callable(refresh_fn) and allow_mirrored_pinned_fallback and max_last_access is None:
                pass
            else:
                return [] if max_last_access is not None else self.prefix_cache.evict_pages(num_needed)
        if max_last_access is not None:
            evicted = evict_meta_fn(num_needed, max_last_access=max_last_access)
        else:
            evicted = evict_meta_fn(num_needed)
        demoted_pins: list[tuple[bytes, int, BoundarySnapshot | None, int, bytes | None]] = []
        if (
            allow_mirrored_pinned_fallback
            and max_last_access is None
            and len(evicted) < num_needed
            and tier is not None
        ):
            demote_fn = getattr(self.prefix_cache, "demote_pinned_pages_with_meta", None)
            if callable(demote_fn):
                demoted_pins = demote_fn(
                    num_needed - len(evicted),
                    lambda h: self._is_tier2_mirrored(tier, h),
                )
        if not evicted and not demoted_pins:
            return []
        freed_phys: list[int] = [int(item[1]) for item in evicted]
        for h_p, phys_p, snap_p, bt_p, _par_p in demoted_pins:
            refresh_fn(h_p, snapshot=snap_p, boundary_tokens=bt_p, pinned=True)
            self._demote_tier_page_preserving_pin(tier, h_p)
            freed_phys.append(int(phys_p))
        if not evicted or extract_fn is None:
            return freed_phys
        # `evict_pages_with_meta` evicts leaves first (child before parent). Reversing yields strict
        # topological ancestor-before-descendant order so capping D2H mirroring preserves contiguous
        # prefix roots and NEVER leaves a mirrored snapshot whose ancestor was dropped!
        ordered_victims = list(reversed(evicted))
        wt = getattr(self, "_write_through_worker", None)
        to_extract: list[tuple[bytes, int, BoundarySnapshot | None, int, bytes | None]] = []
        already_in_tier: set[bytes] = set()
        for item in ordered_victims:
            h, phys, snap, b_toks = item[0], int(item[1]), item[2], item[3]
            par_h = item[4] if len(item) >= 5 else None
            if wt is not None and wt.mark_evicted_if_inflight(
                h, snapshot=snap, boundary_tokens=b_toks
            ):
                already_in_tier.add(h)
                continue
            if refresh_fn(h, snapshot=snap, boundary_tokens=b_toks):
                already_in_tier.add(h)
                try:
                    tier.demote_to_host(h)
                except Exception:
                    pass
            else:
                to_extract.append((h, phys, snap, b_toks, par_h))
        if to_extract:
            budget = (
                max(0, int(mirror_budget_ref[0]))
                if mirror_budget_ref is not None
                else self._evict_mirror_budget()
            )
            host_pool = getattr(tier, "host_pool", None)
            free_host_slots = (
                int(host_pool.num_free)
                if (host_pool is not None and hasattr(host_pool, "num_free"))
                else None
            )
            eff_cap = budget if free_host_slots is None else min(budget, max(0, free_host_slots))
            selected: list[tuple[bytes, int, BoundarySnapshot | None, int, bytes | None]] = []
            dropped_hashes: set[bytes] = set()
            for item in to_extract:
                h, _phys, _snap, _bt, par_h = item
                if (par_h is not None and par_h in dropped_hashes) or len(selected) >= eff_cap:
                    dropped_hashes.add(h)
                else:
                    selected.append(item)
            if mirror_budget_ref is not None:
                mirror_budget_ref[0] = max(0, budget - len(selected))
            if selected:
                sync_fallback: list[tuple[bytes, int, BoundarySnapshot | None, int, bytes | None]] = []
                if wt is not None:
                    for item in selected:
                        h, phys, snap, b_toks, _par = item
                        queued = wt.submit_page(
                            h,
                            lambda _p=phys: self._extract_tier_page_dev(_p),
                            snapshot=snap,
                            boundary_tokens=b_toks,
                            demote_after_store=True,
                            timeout_s=0.010,
                        )
                        if not queued:
                            sync_fallback.append(item)
                else:
                    sync_fallback = selected
                if sync_fallback:
                    try:
                        # Batched 16-page D2H slices bound peak temporary HBM slice memory!
                        slice_sz = 16
                        for s_start in range(0, len(sync_fallback), slice_sz):
                            chunk = sync_fallback[s_start : s_start + slice_sz]
                            dev_pages = [
                                self._extract_tier_page_dev(phys)
                                for _h, phys, _s, _bt, _par in chunk
                            ]
                            host_pages = jax.device_get(dev_pages)
                            del dev_pages
                            for (h, _phys, snap, b_toks, _par), host_page in zip(chunk, host_pages):
                                self._store_host_mirror(
                                    h, host_page, snapshot=snap, boundary_tokens=b_toks
                                )
                                try:
                                    tier.demote_to_host(h)
                                except Exception:
                                    pass
                    except Exception as exc:
                        print(f"[kv mirror] on-evict mirror failed: {exc}", file=sys.stderr)
        return freed_phys

    def _capture_turn_mirrors(self, sess: LiveSession) -> tuple[tuple[int, Any], ...]:
        tier = self.tiered_kv
        if tier is None:
            return ()
        # Extract under the execution lock: decode can donate the live GKV after close.
        # Drain each device batch to host before extracting the next or enqueuing the job.
        batch_size = self._close_mirror_batch_size()
        raw_entries = getattr(tier, "_entries", None)
        if batch_size == 0 and isinstance(raw_entries, dict) and not raw_entries:
            return ()
        batch: list[tuple[int, Any]] = []
        mirrors: list[tuple[int, Any]] = []

        def drain_batch() -> None:
            try:
                mirrors.extend(jax.device_get(batch))
            except Exception as exc:
                print(f"[kv mirror] close batch transfer failed: {exc}", file=sys.stderr)
            finally:
                batch.clear()

        full_pages = len(sess.token_ids) // BLOCKSPEC_PAGE_SIZE
        if len(sess.cached_page_hashes) >= full_pages:
            hashes: Sequence[bytes] = sess.cached_page_hashes[:full_pages]
        elif len(sess.precomputed_page_hashes) >= full_pages:
            hashes = sess.precomputed_page_hashes[:full_pages]
        else:
            hashes = self.prefix_cache.compute_page_hashes(sess.token_ids)

        for idx, h in enumerate(hashes):
            phys = sess.page_table[idx]
            entry = self.prefix_cache.get_entry(h)
            if entry is not None and entry.phys_page != phys:
                continue
            if tier.refresh_resident_page(h, snapshot=None, boundary_tokens=0):
                mirrors.append((idx, None))
            elif batch_size:
                batch.append((idx, self._extract_tier_page_dev(phys)))
                if len(batch) == batch_size:
                    drain_batch()
        if batch:
            drain_batch()
        return tuple(mirrors)

    def _mirror_closed_pages(self, sess: LiveSession, *, end_snapshot: BoundarySnapshot | None = None) -> None:
        """Best-effort mirror while close still owns the session's device pages."""
        if self.tiered_kv is None or self.prefix_cache is None:
            return
        try:
            hashes = self.prefix_cache.compute_page_hashes(sess.token_ids)
            if self._async_snapshotter is not None and self._async_snapshotter.pending_count > 0:
                if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                    with self._exec_lock_released():
                        self._async_snapshotter.wait_for_hashes(hashes, timeout_s=0.015)
                else:
                    self._async_snapshotter.wait_for_hashes(hashes, timeout_s=0.015)
            allow_extract = self._close_mirror_batch_size() > 0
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
            eff_finish, think_deadline = self._observe_turn_think_window_on_close(
                sess,
                page_hashes=turn_hashes,
                finish_reason=finish_reason,
                assistant_tool_names=assistant_tool_names,
            )
            if not self.enable_turn_parking or not isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
                if self.prefix_cache is not None and turn_hashes and hasattr(
                    self.prefix_cache, "set_turn_think_window"
                ):
                    self.prefix_cache.set_turn_think_window(
                        turn_hashes, deadline=think_deadline, finish_reason=eff_finish
                    )
                if getattr(self, "_write_through_worker", None) is not None and self._close_mirror_batch_size() == 0:
                    self._enqueue_write_through_pages_locked(sess, hashes=turn_hashes)
                else:
                    self._mirror_closed_pages(sess)
                return

            try:
                total = len(sess.token_ids)
                full_pages = total // BLOCKSPEC_PAGE_SIZE
                expected_pages = (total + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                if self._async_turn_parker is not None:
                    dev_boundary = self._snap_extract_fn(self.slots, self.dkv, jnp.int32(sess.slot_id))
                    tail_phys = sess.page_table[full_pages] if total % BLOCKSPEC_PAGE_SIZE else None
                    tail_dev = (
                        self._extract_tier_page_dev(tail_phys)
                        if tail_phys is not None else None
                    )
                    use_async_wt = (
                        getattr(self, "_write_through_worker", None) is not None
                        and self._close_mirror_batch_size() == 0
                    )
                    host_mirrors: tuple[tuple[int, Any], ...] = (
                        () if use_async_wt else self._capture_turn_mirrors(sess)
                    )
                    park_job = PendingTurnParkJob(
                        session_id=session_id, slot_id=sess.slot_id,
                        token_ids=list(sess.token_ids), page_table=list(sess.page_table),
                        cached_page_hashes=list(sess.cached_page_hashes),
                        device_boundary_tuple=dev_boundary,
                        device_tail_tuple=tail_dev,
                        tail_phys_page=tail_phys, submitted_at=time.monotonic(),
                        host_mirror_pages=host_mirrors,
                    )
                    pending_meta = getattr(self, "_pending_turn_think_meta", None)
                    if isinstance(pending_meta, dict):
                        if len(pending_meta) > 1024:
                            pending_meta.clear()
                        pending_meta[id(park_job)] = (eff_finish, think_deadline)
                    self._async_turn_parker.submit(park_job)
                    if use_async_wt:
                        self._enqueue_write_through_pages_locked(sess, hashes=turn_hashes)
                    handed_off = True
                    return

                if self._async_snapshotter is not None:
                    with self._exec_lock_released():
                        self._async_snapshotter.wait_for_hashes(sess.cached_page_hashes, timeout=0.015)
                end_snap = self.capture_slot_boundary(sess.slot_id, boundary_tokens=total)
                tail_snap = (
                    self.capture_subpage_tail(sess.page_table[full_pages], sess.token_ids, end_snap)
                    if total % BLOCKSPEC_PAGE_SIZE else None
                )
                aligned_snap_existing = None
                if full_pages > 0:
                    last_ent = self.prefix_cache.get_entry(turn_hashes[-1])
                    if last_ent is not None:
                        aligned_snap_existing = last_ent.snapshot
                reclaimed_dups, private_tail = self.prefix_cache.commit_completed_turn(
                    sess.token_ids, sess.page_table[:expected_pages],
                    already_cached_hashes=sess.cached_page_hashes,
                    boundary_snapshot=end_snap, tail_snapshot=tail_snap,
                    aligned_boundary_snapshot=aligned_snap_existing, release_caller_pins=True,
                    finish_reason=eff_finish, tool_think_deadline=think_deadline,
                )
                caller_pins_released = True
                self._free_pages.extend(reclaimed_dups)
                self._free_pages.extend(private_tail)
                self._free_pages.extend(sess.page_table[expected_pages:])
                if getattr(self, "_write_through_worker", None) is not None and self._close_mirror_batch_size() == 0:
                    self._enqueue_write_through_pages_locked(
                        sess, hashes=turn_hashes, end_snapshot=end_snap
                    )
                else:
                    self._mirror_closed_pages(sess, end_snapshot=end_snap)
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
        return int(cnt_fn(lambda h: self._is_tier2_mirrored(tier, h)))

    def ensure_pages(
        self,
        sess: LiveSession,
        total_tokens: int,
        *,
        mirror_budget_ref: list[int] | None = None,
        respect_prefill_reservations: bool = False,
    ) -> None:
        if total_tokens > self.max_context:
            raise ValueError(f"Sequence length {total_tokens} exceeds max_context={self.max_context}")
        need = (total_tokens + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        if need > self.max_pages_per_seq:
            raise ValueError(f"Required pages {need} exceeds max_pages_per_seq={self.max_pages_per_seq}")
        orig_pt_len = len(sess.page_table)
        extra = need - orig_pt_len
        if extra <= 0:
            return
        sync_budget = (
            mirror_budget_ref if mirror_budget_ref is not None else [self._evict_mirror_budget()]
        )
        try:
            if respect_prefill_reservations:
                reserved = self.reserved_prefill_pages(exclude_session_id=sess.session_id)
                if reserved > 0:
                    def _avail_for_decode(*, include_demotable_pins: bool = False) -> int:
                        evictable = (
                            int(getattr(self.prefix_cache, "evictable_page_count", 0))
                            if self.prefix_cache is not None
                            else 0
                        )
                        demotable = (
                            self._count_demotable_pinned_pages() if include_demotable_pins else 0
                        )
                        return len(self._free_pages) + evictable + demotable - reserved

                    if _avail_for_decode() < extra:
                        self.drain_async_reclaims()
                    if (
                        _avail_for_decode() < extra
                        and self._async_turn_parker is not None
                        and self._async_turn_parker.pending_count > 0
                    ):
                        self._async_turn_parker.flush()
                        self.drain_async_reclaims()
                    if (
                        _avail_for_decode() < extra
                        and isinstance(self.prefix_cache, TurnAwarePrefixCacheV3)
                    ):
                        self.prefix_cache.expire_parked()
                        z_rec = self.prefix_cache.drain_reclaimed_pages()
                        if z_rec:
                            self._free_pages.extend(z_rec)
                        while (
                            _avail_for_decode() < extra
                            and self.prefix_cache.parked_turn_count() > 0
                        ):
                            unparked = None
                            with self.prefix_cache._lock:
                                if self.prefix_cache._parked:
                                    now_c = float(self.prefix_cache._clock())
                                    v_key = self.prefix_cache._select_parked_victim_key_locked(now_c)
                                    unparked = self.prefix_cache._unpark_entry_locked(v_key)
                            if unparked is None:
                                break
                            z_rec = self.prefix_cache.drain_reclaimed_pages()
                            if z_rec:
                                self._free_pages.extend(z_rec)
                    if _avail_for_decode(include_demotable_pins=True) < extra:
                        # The remaining pages are reserved for in-progress prefill.
                        raise _make_kv_pool_exhausted([sess.session_id])
                    if len(self._free_pages) < reserved + extra and self.prefix_cache is not None:
                        reclaimed = self._evict_prefix_pages_with_tier2_mirror(
                            (reserved + extra) - len(self._free_pages),
                            mirror_budget_ref=sync_budget,
                            allow_mirrored_pinned_fallback=True,
                        )
                        if reclaimed:
                            self._free_pages.extend(reclaimed)
                        if len(self._free_pages) < reserved + extra:
                            raise _make_kv_pool_exhausted([sess.session_id])
            while len(sess.page_table) < need:
                if not self._free_pages:
                    self.drain_async_reclaims()
                if not self._free_pages and self._async_turn_parker is not None and self._async_turn_parker.pending_count > 0:
                    self._async_turn_parker.flush()
                    self.drain_async_reclaims()
                if not self._free_pages and self.prefix_cache is not None:
                    if isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
                        z_rec = self.prefix_cache.drain_reclaimed_pages()
                        if z_rec:
                            self._free_pages.extend(z_rec)
                    if not self._free_pages:
                        reclaimed = self._evict_prefix_pages_with_tier2_mirror(
                            need - len(sess.page_table), mirror_budget_ref=sync_budget
                        )
                        if reclaimed:
                            self._free_pages.extend(reclaimed)
                    # Under extreme multi-session HBM pressure, unpark oldest idle turn so its pages can evict/demote
                    if (
                        not self._free_pages
                        and isinstance(self.prefix_cache, TurnAwarePrefixCacheV3)
                        and self.prefix_cache.parked_turn_count() > 0
                    ):
                        with self.prefix_cache._lock:
                            if self.prefix_cache._parked:
                                now_c = float(self.prefix_cache._clock())
                                v_key = self.prefix_cache._select_parked_victim_key_locked(now_c)
                                self.prefix_cache._unpark_entry_locked(v_key)
                        reclaimed = self._evict_prefix_pages_with_tier2_mirror(
                            need - len(sess.page_table), mirror_budget_ref=sync_budget
                        )
                        if reclaimed:
                            self._free_pages.extend(reclaimed)
                    # Last-resort: demote idle (`active_session_refs == 0`) pinned leaves backed by Tier-2 DDR5
                    if not self._free_pages and self.tiered_kv is not None:
                        reclaimed_pin = self._evict_prefix_pages_with_tier2_mirror(
                            need - len(sess.page_table),
                            mirror_budget_ref=sync_budget,
                            allow_mirrored_pinned_fallback=True,
                        )
                        if reclaimed_pin:
                            self._free_pages.extend(reclaimed_pin)
                if not self._free_pages:
                    raise _make_kv_pool_exhausted([sess.session_id])
                alloc_p = self._free_pages[-1]
                if self._reset_quest_page_fn is not None:
                    self.gkv = self._reset_quest_page_fn(self.gkv, jnp.int32(alloc_p))
                sess.page_table.append(self._free_pages.pop())
        except BaseException:
            if len(sess.page_table) > orig_pt_len:
                newly_popped = sess.page_table[orig_pt_len:]
                del sess.page_table[orig_pt_len:]
                self._free_pages.extend(reversed(newly_popped))
            raise

    def _ensure_initial_prefill_pages(
        self, sess: LiveSession, total_tokens: int, *, start_pos: int = 0
    ) -> None:
        """Validate total prompt capacity up front, allocating incrementally if eviction is needed."""
        if total_tokens > self.max_context:
            raise ValueError(f"Sequence length {total_tokens} exceeds max_context={self.max_context}")
        need = (total_tokens + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        if need > self.max_pages_per_seq:
            raise ValueError(f"Required pages {need} exceeds max_pages_per_seq={self.max_pages_per_seq}")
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
            raise _make_kv_pool_exhausted([sess.session_id])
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

    def _get_compile_cond(self) -> Condition:
        cond = getattr(self, "_compile_cond", None)
        if cond is None:
            cond = Condition(self._compile_lock)
            self._compile_cond = cond
            if not hasattr(self, "_compile_quiesce_waiters"):
                self._compile_quiesce_waiters = 0
        return cond

    @contextmanager
    def quiesce_compiles_for_cache_snapshot(self, timeout_s: float = 0.5):
        """Pause new XLA compiles and wait until 0 compiles are in flight before reading cache files.

        Yields True when quiescent (no warmup OR live serving compile can write to the JAX compile
        cache directory while inside the `with` block), or False if an active compile did not finish
        within `timeout_s` (caller skips this barrier and retries later without stalling).
        """
        cond = self._get_compile_cond()
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        acquired = False
        with cond:
            self._compile_quiesce_waiters = int(getattr(self, "_compile_quiesce_waiters", 0)) + 1
            try:
                while self._compiles_in_flight:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    cond.wait(timeout=rem)
                acquired = not self._compiles_in_flight
            except BaseException:
                self._compile_quiesce_waiters = max(0, int(self._compile_quiesce_waiters) - 1)
                cond.notify_all()
                raise
        try:
            yield acquired
        finally:
            with cond:
                self._compile_quiesce_waiters = max(0, int(getattr(self, "_compile_quiesce_waiters", 1)) - 1)
                cond.notify_all()

    def _compile_once(
        self,
        cache,
        key,
        lower,
        executor=None,
        shape_desc: XLAShapeDescriptor | None = None,
    ):
        """Return (executable or in-flight future, owned by this caller)."""
        compiled = cache.get(key)
        aud = getattr(self, "warmup_auditor", None)
        if compiled is not None:
            if shape_desc is not None and aud is not None:
                aud.check_before_dispatch(shape_desc)
            return compiled, False
        pending_key = (id(cache), key)
        cond = self._get_compile_cond()
        with cond:
            while getattr(self, "_compile_quiesce_waiters", 0) > 0:
                cond.wait()
            compiled = cache.get(key)
            if compiled is not None:
                if shape_desc is not None and aud is not None:
                    aud.check_before_dispatch(shape_desc)
                return compiled, False
            pending = self._compiles_in_flight.get(pending_key)
            if pending is not None:
                return pending, False
            pending = Future()
            self._compiles_in_flight[pending_key] = pending

        def fail(exc):
            with cond:
                del self._compiles_in_flight[pending_key]
                if not self._compiles_in_flight:
                    cond.notify_all()
            pending.set_exception(exc)

        def compile_lowered(lowered):
            t_c0 = time.perf_counter()
            try:
                compiled = lowered.compile()
            except BaseException as exc:
                fail(exc)
            else:
                comp_ms = (time.perf_counter() - t_c0) * 1000.0
                with cond:
                    cache[key] = compiled
                    del self._compiles_in_flight[pending_key]
                    if not self._compiles_in_flight:
                        cond.notify_all()
                if shape_desc is not None and aud is not None:
                    try:
                        aud.mark_warm(shape_desc, compile_ms=comp_ms)
                    except Exception:
                        pass
                pending.set_result(compiled)

        try:
            # JAX tracing happens on the calling thread, XLA compilation on the worker.
            lowered = lower()
            if executor is None:
                compile_lowered(lowered)
            else:
                executor.submit(compile_lowered, lowered)
        except BaseException as exc:
            fail(exc)
        return pending, True

    def _prefill_program(self, key, args, executor=None):
        if executor is None:
            compiled = self._prefill_compiled.get(key)
            if compiled is not None:
                return compiled, False
        has_vis = len(key) > 6 and key[6] == "vision"

        def get_fn():
            if has_vis:
                return self._get_fwd_fn(*key[:5], use_padded_prefill=key[5], has_vision=True)
            return self._get_fwd_fn(*key[:5], use_padded_prefill=key[5])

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
        return self._compile_once(
            self._prefill_compiled, key, lambda: get_fn().lower(*args), executor, shape_desc=shape_desc,
        )

    def uses_adaptive_verify(self) -> bool:
        # Off unless explicitly enabled, at every batch size (matching llama.cpp p_min=0): at
        # T=1.0, `conf7 = 1/Z = max_v q(v)` tracks entropy rather than Leviathan P(accept) and
        # forcibly trims valid draft tokens on multi-session batches (`b_pad >= 4`).
        return bool(self.enable_adaptive_verify)

    def _decode_program(self, *, plain, batch, pages, mode, has_dspark, args, executor=None):
        # Shared-prefix follows from the batch and adaptive verify from the engine setting,
        # so warmup and dispatch cannot ask for different programs for the same batch.
        shared = uses_shared_prefix_program(batch)
        adaptive = (not plain) and self.uses_adaptive_verify()
        if plain:
            cache = self._plain_decode_compiled
            key = (batch, pages, mode, shared, has_dspark)
            if executor is None:
                compiled = cache.get(key)
                if compiled is not None:
                    return compiled, False

            def get_fn():
                return self._get_plain_decode_fn(batch, pages, stochastic_mode=mode, enable_shared_prefix=shared)

            shape_desc = XLAShapeDescriptor(
                program_kind="plain_decode",
                batch_bucket=max(1, int(batch)),
                q_len=1,
                page_bucket=max(0, int(pages)),
                stochastic_mode=str(mode),
                adaptive_verify=False,
                shared_prefix=bool(shared),
            )
        else:
            cache = self._fused_dspark_compiled
            key = (batch, pages, mode, adaptive, shared)
            if executor is None:
                compiled = cache.get(key)
                if compiled is not None:
                    return compiled, False

            def get_fn():
                return self._get_fused_dspark_fn(
                    batch, pages, stochastic_mode=mode, enable_adaptive_verify=adaptive,
                    enable_shared_prefix=shared,
                )

            shape_desc = XLAShapeDescriptor(
                program_kind="dspark_decode",
                batch_bucket=max(1, int(batch)),
                q_len=max(1, self.verify_q_for_batch(batch)),
                page_bucket=max(0, int(pages)),
                stochastic_mode=str(mode),
                adaptive_verify=bool(adaptive),
                shared_prefix=bool(shared),
            )

        if executor is None and jax.config.jax_disable_jit:
            return get_fn(), False
        return self._compile_once(
            cache, key, lambda: get_fn().lower(*args), executor, shape_desc=shape_desc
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
            compiled = commit_cache.get(ckey)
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
        return self._compile_once(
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
            if hasattr(sess, "pending_tier2_hashes"):
                sess.pending_tier2_hashes = ()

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
        pending_t2 = getattr(sess, "pending_tier2_hashes", ())
        if pending_t2:
            _, done_t2 = self._restore_host_pages_bounded(
                pending_t2,
                max_restore_pages=H2D_RESTORE_BATCH_PAGES,
                staged_pins=sess.staged_tier2_pins,
            )
            if not done_t2:
                return 1, None
            prompt_copy = list(sess.prefill_tokens)
            pre_hashes = sess.precomputed_page_hashes or None
            sess.prefill_pos = 0
            sess.dspark_pos = 0
            self._match_and_bind_prefix_cache(sess, prompt_copy, pre_hashes)
        total = len(sess.prefill_tokens)
        pos = sess.prefill_pos
        if pos >= total:
            raise RuntimeError(f"Session {session_id!r} has no remaining prefill tokens")

        step_buckets = self.PREFILL_CHUNKS
        if max_chunk_tokens is not None and max_chunk_tokens > 0:
            capped = tuple(b for b in step_buckets if b <= int(max_chunk_tokens))
            step_buckets = capped if capped else (min(step_buckets),)
        if self.prefix_cache is not None and sess.snapshot_target_pages:
            next_targets = [
                tp * BLOCKSPEC_PAGE_SIZE
                for tp in sess.snapshot_target_pages
                if pos < tp * BLOCKSPEC_PAGE_SIZE < total
            ]
            if next_targets:
                dist_to_target = min(next_targets) - pos
                le_target = tuple(b for b in step_buckets if b <= dist_to_target)
                if le_target:
                    step_buckets = le_target

        n_valid, padded_chunk = plan_next_prefill_chunk(
            pos,
            total,
            page_size=BLOCKSPEC_PAGE_SIZE,
            buckets=step_buckets,
            align_to_page_boundary=(self.prefix_cache is not None),
        )
        self.ensure_pages(sess, pos + n_valid)
        processed_pages = (pos + n_valid + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        pb = self._choose_page_bucket([sess], override_pages=processed_pages)
        bt = self._build_bt_array([sess], pb, limit_pages=processed_pages)
        completes_prompt = pos + n_valid == total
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

        greedy, tv, ti, taps, _ = self._run_forward_raw(
            is_prefill=(padded_chunk > 1),
            tok_ids=batch.tok_ids,
            q_positions=batch.q_positions,
            slot_ids=np.asarray([sess.slot_id], dtype=np.int32),
            valid_batch=np.asarray([True], dtype=np.bool_),
            block_tables=bt,
            seq_lens=batch.seq_lens,
            write_phys=batch.write_phys,
            write_offs=batch.write_offs,
            logits_mode=PREFILL_LOGITS_MODE,
            valid_tok_mask=batch.valid_tok_mask,
            n_valid_tokens=batch.n_valid_arr,
            vision_embd=vis_chunk,
        )
        if completes_prompt:
            last_greedy = int(np.asarray(greedy)[0, -1])
            last_tv = np.asarray(tv)[0, -1]
            self._check_live_prefill_logits(last_tv, last_greedy, source="prefill", session_id=session_id)

        # Commit taps to DSpark KV on EVERY prefill chunk so Layer 2's full-context paged INT8 pool
        # and the 4 SWA rings are always bit-exact across all pages, snapshots, and parked turns.
        chunk_end = pos + n_valid
        if (
            self.dkv is not None
            and self._dspark_commit_fn is not None
            and self._dspark_arrs is not None
        ):
            self._commit_prefill_taps(
                taps,
                batch.q_positions,
                [sess.slot_id],
                batch.valid_tok_mask,
                batch.write_phys,
                batch.write_offs,
            )
            sess.dspark_pos = chunk_end

        pos += n_valid
        sess.prefill_pos = pos
        self.total_prefill_tokens += n_valid

        # Register newly completed full 1024-token pages (`1` or `2` pages when `n_valid == 2048`):
        # branch-point policy (`<= 2` snapshots/prompt) + non-blocking async D2H DMA!
        self._register_completed_prefill_pages(sess, pos)

        if pos < total:
            return n_valid, None

        last_ti = np.asarray(ti)[0, -1]
        sess.token_ids = sess.prefill_tokens
        sess.prefill_tokens = []
        first_tok = self._sample_from_topk(last_tv, last_ti, last_greedy, temperature=temperature, top_p=top_p)
        return n_valid, first_tok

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
            sl = plan_session_prefill_slice(
                sid,
                sess.slot_id,
                sess.prefill_pos,
                len(sess.prefill_tokens),
                snapshot_target_pages=sess.snapshot_target_pages,
                align_to_page_boundary=(self.prefix_cache is not None),
                buckets=self.PREFILL_CHUNKS,
                page_size=BLOCKSPEC_PAGE_SIZE,
            )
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

        for sid in session_ids:
            sess_t2 = self.sessions[sid]
            pending_t2 = getattr(sess_t2, "pending_tier2_hashes", ())
            if pending_t2:
                self._restore_host_pages_bounded(
                    pending_t2,
                    max_restore_pages=None,
                    staged_pins=sess_t2.staged_tier2_pins,
                )
                prompt_copy = list(sess_t2.prefill_tokens)
                pre_hashes = sess_t2.precomputed_page_hashes or None
                sess_t2.prefill_pos = 0
                sess_t2.dspark_pos = 0
                self._match_and_bind_prefix_cache(sess_t2, prompt_copy, pre_hashes)

        plans = []
        idx_by_sid: dict[str, int] = {}
        for idx, (sid, t, tp) in enumerate(zip(session_ids, temps, tps)):
            sess = self.sessions[sid]
            total = len(sess.prefill_tokens)
            pos = sess.prefill_pos
            if pos >= total:
                raise RuntimeError(f"Session {sid!r} has no remaining prefill tokens")
            idx_by_sid[sid] = idx
            plans.append(
                plan_session_prefill_slice(
                    sid,
                    sess.slot_id,
                    pos,
                    total,
                    snapshot_target_pages=sess.snapshot_target_pages,
                    align_to_page_boundary=(self.prefix_cache is not None),
                    buckets=self.PREFILL_CHUNKS,
                    page_size=BLOCKSPEC_PAGE_SIZE,
                    temperature=t,
                    top_p=tp,
                )
            )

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
            greedy, tv, ti, taps, _ = self._run_forward_raw(
                is_prefill=(mbatch.padded_chunk > 1),
                tok_ids=mbatch.tok_ids,
                q_positions=mbatch.q_positions,
                slot_ids=mbatch.slot_ids,
                valid_batch=mbatch.valid_batch,
                block_tables=mbatch.block_tables,
                seq_lens=mbatch.seq_lens,
                write_phys=mbatch.write_phys,
                write_offs=mbatch.write_offs,
                logits_mode=PREFILL_LOGITS_MODE,
                valid_tok_mask=mbatch.valid_tok_mask,
                n_valid_tokens=mbatch.n_valid_arr,
            )
            greedy_np = np.asarray(greedy)
            tv_np = np.asarray(tv)
            ti_np = np.asarray(ti)
            for row_i, sl in enumerate(short_group):
                if sl.completes_prompt:
                    self._check_live_prefill_logits(
                        tv_np[row_i, -1], int(greedy_np[row_i, -1]),
                        source="prefill_batched", session_id=sl.session_id,
                    )

            if (
                self.dkv is not None
                and self._dspark_commit_fn is not None
                and self._dspark_arrs is not None
            ):
                tok_mask_2d = mbatch.valid_batch[:, None] & mbatch.valid_tok_mask
                self._commit_prefill_taps(
                    taps,
                    mbatch.q_positions,
                    mbatch.slot_ids,
                    tok_mask_2d,
                    mbatch.write_phys,
                    mbatch.write_offs,
                )

            for row_i, sl in enumerate(short_group):
                sess = self.sessions[sl.session_id]
                new_pos = sl.pos + sl.n_valid
                sess.prefill_pos = new_pos
                if self.dkv is not None:
                    sess.dspark_pos = new_pos
                self.total_prefill_tokens += sl.n_valid
                self._register_completed_prefill_pages(sess, new_pos)

                if not sl.completes_prompt:
                    results[idx_by_sid[sl.session_id]] = (sl.n_valid, None)
                else:
                    sess.token_ids = sess.prefill_tokens
                    sess.prefill_tokens = []
                    first_tok = self._sample_from_topk(
                        tv_np[row_i, -1],
                        ti_np[row_i, -1],
                        int(greedy_np[row_i, -1]),
                        temperature=sl.temperature,
                        top_p=sl.top_p,
                    )
                    results[idx_by_sid[sl.session_id]] = (sl.n_valid, first_tok)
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

    def warmup_shapes(
        self,
        *,
        tier: str = "all",
        max_compile_workers: Optional[int] = None,
        run_dummy_exec: bool = True,
        on_wave_done: Optional[Callable[[], None]] = None,
        include_vision: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Compile every program dispatch can reach at this engine's capacity, by tier.

        The shapes come from this engine's own buckets, slots and context through the
        planner functions dispatch uses, so callers pass no shape lists. Run dummy
        kernels/helpers only before serving: compile-only warmup uses abstract sharded
        arguments captured at engine init and can run while live decode donates buffers.
        """
        t0 = time.perf_counter()
        eff_vision = (
            bool(getattr(self, "vision_encoder", None) is not None)
            if include_vision is None
            else bool(include_vision)
        )
        plan = build_tiered_warmup_plan(
            max_context=self.max_context,
            max_slots=self.max_slots,
            prefill_chunks=self.PREFILL_CHUNKS,
            decode_batches=decode_batch_buckets(self.max_slots, self.BATCH_BUCKETS),
            include_vision=eff_vision,
        ).select(tier)
        if max_compile_workers is None:
            is_tpu = bool(self.devices and self.devices[0].platform == "tpu")
            default_workers = min(8, max(2, (os.cpu_count() or 4) // 8)) if is_tpu else 1
            max_compile_workers = int(os.environ.get("TORAD_TPU_WARMUP_WORKERS", default_workers))
        if max_compile_workers < 1:
            raise ValueError("warmup compile workers must be at least 1")

        pb = min(self.PAGE_BUCKETS[0], self.max_pages_per_seq)
        weights, gkv, slots, dw, dkv = self._compile_state
        has_dspark = dw is not None and dkv is not None
        fused_decode = has_dspark and self.draft_depth > 0

        def spec(dtype, *shape):
            return jax.ShapeDtypeStruct(shape, dtype, sharding=self._sharding_rep)

        requests = []
        prefill_runs = []
        decode_runs = []
        commits = {}
        warm_helpers = plan.slot_page_helpers and run_dummy_exec

        def _submit_prefill(shape, executor):
            b, q = shape.batch_size, shape.q_len
            has_vis = bool(getattr(shape, "has_vision", False))
            bq_i = spec(np.int32, b, q)
            b_i = spec(np.int32, b)
            bq_mask = spec(np.bool_, b, q)
            vis_args = (spec(jnp.bfloat16, b, q, HIDDEN_SIZE),) if has_vis else ()
            args = (
                *weights, gkv, slots, bq_i, bq_i, b_i, spec(np.bool_, b),
                spec(np.int32, b, pb), b_i, bq_i, bq_i, bq_mask, b_i, *vis_args,
            )
            key: tuple[Any, ...] = (q > 1, b, q, pb, shape.logits_mode, True)
            if has_vis:
                key = key + ("vision",)
            request = self._prefill_program(key, args, executor)
            requests.append(request)
            prefill_runs.append((shape, request[0]))
            return request

        def _submit_commit(b, q, executor):
            bq_i = spec(np.int32, b, q)
            args = (
                dw, dkv, spec(jnp.bfloat16, b, q, 8, HIDDEN_SIZE),
                bq_i, spec(np.int32, b), spec(np.bool_, b, q),
                bq_i, bq_i,
            )
            request = self._prefill_commit_program(b, q, args, executor)
            requests.append(request)
            commits[(b, q)] = request[0]
            return request

        def _submit_decode(shape, executor):
            b = shape.batch_size
            plain = shape.plain or not fused_decode
            vq_b = 1 if plain else self.verify_q_for_batch(b)
            width = (_PLAIN_META_HDR if plain else dspark_meta_layout(vq_b)[1]) + pb
            state_args = (dw, dkv) if has_dspark else ()
            anchor_args = () if plain else (spec(np.bool_),)
            args = (*weights, gkv, slots, *state_args, spec(np.int32, b, width), *anchor_args)
            request = self._decode_program(
                plain=plain, batch=b, pages=pb, mode=shape.stochastic_mode,
                has_dspark=has_dspark, args=args, executor=executor,
            )
            requests.append(request)
            decode_runs.append((b, plain, width, request[0]))
            return request

        decode_shapes = [
            shape for shape in plan.decode if not (shape.plain and not fused_decode)
        ]
        commit_set = (
            set(dict.fromkeys((s.batch_size, s.q_len) for s in plan.prefill))
            if (has_dspark and self._dspark_commit_fn is not None)
            else set()
        )
        commit_pairs = (
            list(dict.fromkeys((s.batch_size, s.q_len) for s in plan.prefill))
            if (has_dspark and self._dspark_commit_fn is not None)
            else []
        )
        t_comp0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max_compile_workers, thread_name_prefix="xla-warmup") as executor:
            if on_wave_done is not None and not run_dummy_exec:
                # Compile live multi-session `full_vocab` decode buckets (`B=4, 12, 2, 8, ...`) FIRST so
                # concurrent traffic never pads to `B=32` (`K=4`) while secondary warmup is running;
                # then pair each secondary prefill shape with its DSpark commit in the SAME wave,
                # followed by `top_p` decode shapes.
                seen_commits: set[tuple[int, int]] = set()
                paired_groups: list[tuple[Callable[[], Any], ...]] = []
                full_vocab_decode = [s for s in decode_shapes if s.stochastic_mode == "full_vocab"]
                other_decode = [s for s in decode_shapes if s.stochastic_mode != "full_vocab"]
                for s in full_vocab_decode:
                    paired_groups.append((lambda s=s: _submit_decode(s, executor),))
                for s in plan.prefill:
                    bq = (s.batch_size, s.q_len)
                    if bq in commit_set and bq not in seen_commits:
                        seen_commits.add(bq)
                        paired_groups.append(
                            (
                                lambda s=s: _submit_prefill(s, executor),
                                lambda bq=bq: _submit_commit(bq[0], bq[1], executor),
                            )
                        )
                    else:
                        paired_groups.append((lambda s=s: _submit_prefill(s, executor),))
                for s in other_decode:
                    paired_groups.append((lambda s=s: _submit_decode(s, executor),))

                wave_target = max(4, int(max_compile_workers))
                idx_g = 0
                while idx_g < len(paired_groups):
                    wave_fns: list[Callable[[], Any]] = []
                    while idx_g < len(paired_groups) and (
                        not wave_fns or len(wave_fns) + len(paired_groups[idx_g]) <= wave_target
                    ):
                        wave_fns.extend(paired_groups[idx_g])
                        idx_g += 1
                    wave_reqs = [fn() for fn in wave_fns]
                    for program, _ in wave_reqs:
                        _compiled_result(program)
                    if idx_g < len(paired_groups):
                        on_wave_done()
            else:
                for shape in plan.prefill:
                    _submit_prefill(shape, executor)
                for shape in decode_shapes:
                    _submit_decode(shape, executor)
                for b, q in commit_pairs:
                    _submit_commit(b, q, executor)
                if warm_helpers:
                    self._warmup_slot_page_helpers(has_dspark)
                for program, _ in requests:
                    _compiled_result(program)
        compile_elapsed_ms = (time.perf_counter() - t_comp0) * 1000.0

        if run_dummy_exec:
            for shape, program in prefill_runs:
                b, q = shape.batch_size, shape.q_len
                has_vis = bool(getattr(shape, "has_vision", False))
                positions = np.broadcast_to(np.arange(q, dtype=np.int32), (b, q))
                slot_ids = np.zeros((b,), dtype=np.int32)
                valid_mask = np.zeros((b, q), dtype=np.bool_)
                n_valid = np.ones((b,), dtype=np.int32)
                vis_meta = (
                    (jnp.zeros((b, q, HIDDEN_SIZE), dtype=jnp.bfloat16),) if has_vis else ()
                )
                metadata = self._put_replicated(
                    np.zeros((b, q), dtype=np.int32), positions, slot_ids,
                    np.zeros((b,), dtype=np.bool_), np.zeros((b, pb), dtype=np.int32),
                    np.full((b,), q if b == 1 else 1, dtype=np.int32),
                    np.zeros((b, q), dtype=np.int32), positions % BLOCKSPEC_PAGE_SIZE, valid_mask, n_valid,
                    *vis_meta,
                )
                result = _compiled_result(program)(*self._w_common, self.gkv, self.slots, *metadata)
                self.gkv, self.slots = result[:2]
                commit = commits.pop((b, q), None)
                if commit is not None:
                    self.dkv = _compiled_result(commit)(
                        self._dspark_arrs,
                        self.dkv,
                        result[-1],
                        metadata[1],
                        metadata[2],
                        metadata[8],
                        metadata[6],
                        metadata[7],
                    )

            for b, plain, width, program in decode_runs:
                meta = np.zeros((b, width), dtype=np.int32)
                if plain:
                    meta[:, 4] = 1  # seq_lens
                    c_base = 7
                else:
                    vq_b = self.verify_q_for_batch(b)
                    c_base = dspark_meta_layout(vq_b)[0]
                    meta[0, c_base + 3] = np.float32(self.adaptive_min_survival).view(np.int32)
                meta[:, c_base] = np.float32(1.0).view(np.int32)  # temps
                meta[:, c_base + 1] = np.float32(0.95).view(np.int32)  # top_ps
                live_dspark = (self._dspark_arrs, self.dkv) if has_dspark else ()
                anchor_args = () if plain else (self._anchor_only_flag(False),)
                result = _compiled_result(program)(
                    *self._w_common,
                    self.gkv,
                    self.slots,
                    *live_dspark,
                    *self._put_replicated(meta),
                    *anchor_args,
                )
                self.gkv, self.slots = result[:2]
                if has_dspark:
                    self.dkv = result[2]
            jax.block_until_ready((self.gkv, self.slots, self.dkv))

        compiled = sum(owned for _, owned in requests)
        summary = {
            "tier": tier,
            "compiled": compiled,
            "skipped_cached": len(requests) - compiled,
            "elapsed_s": time.perf_counter() - t0,
            "compile_elapsed_ms": round(compile_elapsed_ms, 2),
            "workers": max_compile_workers,
            "ran_slot_page_helpers": warm_helpers,
        }
        print(f"[live_v3] Warmup {summary}", flush=True)
        return summary

    def warmup_vision_prefill(
        self,
        q_lens: Sequence[int] | None = None,
        *,
        page_buckets: Sequence[int] | None = None,
        max_compile_workers: Optional[int] = None,
        run_dummy_exec: bool = False,
    ) -> dict[str, Any]:
        """Compile `B=1` vision-enabled prefill shapes (+ paired DSpark commits) off the live path."""
        t0 = time.perf_counter()
        eff_qs = (
            tuple(int(q) for q in q_lens)
            if q_lens is not None
            else prefill_chunk_buckets(self.max_context, self.PREFILL_CHUNKS)
        )
        eff_pbs = (
            tuple(int(p) for p in page_buckets)
            if page_buckets is not None
            else (min(self.PAGE_BUCKETS[0], self.max_pages_per_seq),)
        )
        if max_compile_workers is None:
            is_tpu = bool(self.devices and self.devices[0].platform == "tpu")
            default_workers = min(8, max(2, (os.cpu_count() or 4) // 8)) if is_tpu else 1
            max_compile_workers = int(os.environ.get("TORAD_TPU_WARMUP_WORKERS", default_workers))
        weights, gkv, slots, dw, dkv = self._compile_state
        has_dspark = dw is not None and dkv is not None

        def spec(dtype, *shape):
            return jax.ShapeDtypeStruct(shape, dtype, sharding=self._sharding_rep)

        requests = []
        runs = []
        commits = {}
        with ThreadPoolExecutor(max_workers=max(1, max_compile_workers), thread_name_prefix="xla-vis-warmup") as executor:
            for pb in eff_pbs:
                for q in eff_qs:
                    bq_i = spec(np.int32, 1, q)
                    b_i = spec(np.int32, 1)
                    bq_mask = spec(np.bool_, 1, q)
                    args = (
                        *weights, gkv, slots, bq_i, bq_i, b_i, spec(np.bool_, 1),
                        spec(np.int32, 1, pb), b_i, bq_i, bq_i, bq_mask, b_i,
                        spec(jnp.bfloat16, 1, q, HIDDEN_SIZE),
                    )
                    key = (q > 1, 1, q, pb, PREFILL_LOGITS_MODE, True, "vision")
                    req = self._prefill_program(key, args, executor)
                    requests.append(req)
                    runs.append((pb, q, req[0]))
                    if has_dspark and self._dspark_commit_fn is not None and (1, q) not in commits:
                        c_args = (
                            dw, dkv, spec(jnp.bfloat16, 1, q, 8, HIDDEN_SIZE),
                            bq_i, spec(np.int32, 1), spec(np.bool_, 1, q), bq_i, bq_i,
                        )
                        c_req = self._prefill_commit_program(1, q, c_args, executor)
                        requests.append(c_req)
                        commits[(1, q)] = c_req[0]
            for program, _ in requests:
                _compiled_result(program)

        if run_dummy_exec:
            for pb, q, program in runs:
                positions = np.arange(q, dtype=np.int32)[None, :]
                metadata = self._put_replicated(
                    np.zeros((1, q), dtype=np.int32), positions, np.zeros((1,), dtype=np.int32),
                    np.zeros((1,), dtype=np.bool_), np.zeros((1, pb), dtype=np.int32),
                    np.full((1,), q, dtype=np.int32),
                    np.zeros((1, q), dtype=np.int32), positions % BLOCKSPEC_PAGE_SIZE,
                    np.zeros((1, q), dtype=np.bool_), np.ones((1,), dtype=np.int32),
                    jnp.zeros((1, q, HIDDEN_SIZE), dtype=jnp.bfloat16),
                )
                result = _compiled_result(program)(*self._w_common, self.gkv, self.slots, *metadata)
                self.gkv, self.slots = result[:2]
            jax.block_until_ready((self.gkv, self.slots))

        compiled = sum(owned for _, owned in requests)
        return {
            "compiled": compiled,
            "skipped_cached": len(requests) - compiled,
            "elapsed_s": time.perf_counter() - t0,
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
        """True when plain-decode fallback folds into `_fused_dspark_fns` via `anchor_only=True` (K6)."""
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
        use_adaptive = (not use_plain_prog) and self.uses_adaptive_verify()
        shared_b = uses_shared_prefix_program(b_pad)
        key = (
            (b_pad, pb, stochastic_mode, shared_b, has_dspark)
            if use_plain_prog
            else (b_pad, pb, stochastic_mode, use_adaptive, shared_b)
        )
        return key in cache

    def resolve_warm_decode_bucket(
        self,
        active_sess: list[LiveSession],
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
        has_dspark = (
            getattr(self, "dspark_weights", None) is not None
            and getattr(self, "dkv", None) is not None
            and getattr(self, "_dspark_arrs", None) is not None
        )
        use_adaptive = (not use_plain_prog) and self.uses_adaptive_verify()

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
            shared_b = uses_shared_prefix_program(b)
            key = (
                (b, pb_b, stochastic_mode, shared_b, has_dspark)
                if use_plain_prog
                else (b, pb_b, stochastic_mode, use_adaptive, shared_b)
            )
            return key in cache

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
        n_act = len(session_ids)
        temps = list(temperatures) if temperatures is not None else [0.0] * n_act
        tps = list(top_ps) if top_ps is not None else [top_p] * n_act
        # Greedy rows emit the target argmax in either sampling program.
        stochastic_mode = decode_sampling_mode(temps, tps)

        active_sess = [self.sessions[sid] for sid in session_ids]
        b_pad = self.resolve_warm_decode_bucket(active_sess, stochastic_mode, plain=True)
        sess_list: list[LiveSession | None] = list(active_sess) + [None] * (b_pad - n_act)
        # Pass 1: satisfy EVERY mandatory page across the entire batch BEFORE optional lookahead
        # so an earlier row's lookahead can never steal a later row's mandatory page!
        # A row that finds no page is reported, not fatal: the caller pauses just that session.
        starved: list[str] = []
        for i in range(n_act):
            s = active_sess[i]
            try:
                self.ensure_pages(s, len(s.token_ids) + 1, respect_prefill_reservations=True)
            except KVPagePoolExhausted:
                starved.append(s.session_id)
        if starved:
            raise KVPagePoolExhausted(starved)
        if preallocate_lookahead:
            reserved_pf = self.reserved_prefill_pages()
            cur_pb = self._choose_page_bucket(sess_list)
            cur_pb_warm = self._is_decode_key_warm(b_pad, cur_pb, stochastic_mode, plain=True)
            for i in range(n_act):
                if len(self._free_pages) <= reserved_pf:
                    break
                s = active_sess[i]
                la_target = len(s.token_ids) + 2
                la_need = (la_target + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                if la_target <= self.max_context and la_need <= self.max_pages_per_seq and len(s.page_table) < la_need:
                    if cur_pb_warm:
                        la_pb = self._choose_page_bucket(sess_list, override_pages=la_need)
                        if la_pb > cur_pb and not self._is_decode_key_warm(
                            b_pad, la_pb, stochastic_mode, plain=True
                        ):
                            continue
                    try:
                        self.ensure_pages(s, la_target, respect_prefill_reservations=True)
                    except RuntimeError:
                        break

        pb = self._choose_page_bucket(sess_list)
        if self._uses_folded_plain_dspark():
            verify_q = self.verify_q_for_batch(b_pad)
            c_base, meta_hdr = dspark_meta_layout(verify_q)
            meta = np.zeros((b_pad, meta_hdr + pb), dtype=np.int32)
            meta[:, c_base + 1] = int(np.float32(1.0).view(np.int32))  # default top_ps = 1.0

            for i in range(n_act):
                s = active_sess[i]
                p = len(s.token_ids)
                meta[i, 0] = int(input_tokens[i])
                meta[i, 1] = p
                meta[i, 2] = s.slot_id
                meta[i, 3] = 3 if (ignore_eos is not None and bool(ignore_eos[i])) else 1
                # Only slot 0 is valid/written under `anchor_only=True`; slots 1..verify_q-1 stay 0.
                meta[i, 4] = s.page_table[p // BLOCKSPEC_PAGE_SIZE]
                meta[i, 4 + verify_q] = p % BLOCKSPEC_PAGE_SIZE
                meta[i, c_base + 0] = int(np.float32(temps[i]).view(np.int32))
                meta[i, c_base + 1] = int(np.float32(tps[i]).view(np.int32))
                n_pt = min(len(s.page_table), pb)
                if n_pt:
                    meta[i, meta_hdr : meta_hdr + n_pt] = s.page_table[:n_pt]

            shared_p = self._compute_shared_far_pages(active_sess)
            use_shared_prefix = shared_p > 0
            if use_shared_prefix and b_pad > n_act:
                pad_pos = (shared_p + 1) * BLOCKSPEC_PAGE_SIZE
                for i in range(n_act, b_pad):
                    meta[i, meta_hdr : meta_hdr + shared_p] = meta[
                        0, meta_hdr : meta_hdr + shared_p
                    ]
                    meta[i, 1] = pad_pos

            rng_seed = int(self._rng.integers(0, 2**31 - 1))
            meta[0, c_base + 2] = int(np.uint32(rng_seed).view(np.int32))
            meta[0, c_base + 3] = int(np.float32(self.adaptive_min_survival).view(np.int32))
            meta[0, c_base + 4] = int(shared_p)
        else:
            meta = np.zeros((b_pad, _PLAIN_META_HDR + pb), dtype=np.int32)
            meta[:, 4] = 1  # default seq_lens = 1 for padded rows
            one_bits = int(np.float32(1.0).view(np.int32))
            meta[:, 8] = one_bits  # default top_ps = 1.0

            for i in range(n_act):
                s = active_sess[i]
                p = len(s.token_ids)
                meta[i, 0] = int(input_tokens[i])
                meta[i, 1] = p
                meta[i, 2] = s.slot_id
                meta[i, 3] = 3 if (ignore_eos is not None and bool(ignore_eos[i])) else 1
                meta[i, 4] = p + 1
                meta[i, 5] = s.page_table[p // BLOCKSPEC_PAGE_SIZE]
                meta[i, 6] = p % BLOCKSPEC_PAGE_SIZE
                meta[i, 7] = int(np.float32(temps[i]).view(np.int32))
                meta[i, 8] = int(np.float32(tps[i]).view(np.int32))
                n_pt = min(len(s.page_table), pb)
                if n_pt:
                    meta[i, _PLAIN_META_HDR : _PLAIN_META_HDR + n_pt] = s.page_table[:n_pt]

            shared_p = self._compute_shared_far_pages(active_sess)
            use_shared_prefix = shared_p > 0
            if use_shared_prefix and b_pad > n_act:
                pad_pos = (shared_p + 1) * BLOCKSPEC_PAGE_SIZE
                for i in range(n_act, b_pad):
                    meta[i, _PLAIN_META_HDR : _PLAIN_META_HDR + shared_p] = meta[
                        0, _PLAIN_META_HDR : _PLAIN_META_HDR + shared_p
                    ]
                    meta[i, 1] = pad_pos
                    meta[i, 4] = pad_pos + 1

            rng_seed = int(self._rng.integers(0, 2**31 - 1))
            meta[0, 9] = int(np.uint32(rng_seed).view(np.int32))
            meta[0, 10] = int(shared_p)

        sig = make_batch_signature(
            mode="plain",
            session_ids=session_ids,
            temperatures=temps,
            top_ps=tps,
            shared_p=shared_p,
            b_pad=b_pad,
            pb=pb,
            verify_q=1,
            stochastic_mode=stochastic_mode,
            use_adaptive=False,
        )
        meta_j = jax.device_put(meta, self._sharding_rep)
        next_tokens, next_meta = self._dispatch_plain_meta(b_pad, pb, stochastic_mode, meta_j)
        return sig, next_tokens, next_meta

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
        n_act = len(session_ids)
        temps = list(temperatures) if temperatures is not None else [0.0] * n_act
        tps = list(top_ps) if top_ps is not None else [top_p] * n_act
        # Greedy rows draft and verify by argmax in either sampling program.
        stochastic_mode = decode_sampling_mode(temps, tps)

        active_sess = [self.sessions[sid] for sid in session_ids]
        b_pad = self.resolve_warm_decode_bucket(active_sess, stochastic_mode, plain=False)
        verify_q = self.verify_q_for_batch(b_pad)
        c_base, meta_hdr = dspark_meta_layout(verify_q)
        sess_list: list[LiveSession | None] = list(active_sess) + [None] * (b_pad - n_act)
        # Pass 1: satisfy EVERY mandatory page across the entire batch BEFORE optional lookahead
        # so an earlier row's lookahead can never steal a later row's mandatory page!
        # A row that finds no page is reported, not fatal: the caller pauses just that session.
        starved: list[str] = []
        for i in range(n_act):
            s = active_sess[i]
            try:
                self.ensure_pages(s, len(s.token_ids) + verify_q, respect_prefill_reservations=True)
            except KVPagePoolExhausted:
                starved.append(s.session_id)
        if starved:
            raise KVPagePoolExhausted(starved)
        if preallocate_lookahead:
            reserved_pf = self.reserved_prefill_pages()
            cur_pb = self._choose_page_bucket(sess_list)
            cur_pb_warm = self._is_decode_key_warm(b_pad, cur_pb, stochastic_mode, plain=False)
            for i in range(n_act):
                if len(self._free_pages) <= reserved_pf:
                    break
                s = active_sess[i]
                la_target = len(s.token_ids) + 2 * verify_q
                la_need = (la_target + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                if la_target <= self.max_context and la_need <= self.max_pages_per_seq and len(s.page_table) < la_need:
                    if cur_pb_warm:
                        la_pb = self._choose_page_bucket(sess_list, override_pages=la_need)
                        if la_pb > cur_pb and not self._is_decode_key_warm(
                            b_pad, la_pb, stochastic_mode, plain=False
                        ):
                            continue
                    try:
                        self.ensure_pages(s, la_target, respect_prefill_reservations=True)
                    except RuntimeError:
                        break

        pb = self._choose_page_bucket(sess_list)
        meta = np.zeros((b_pad, meta_hdr + pb), dtype=np.int32)
        meta[:, c_base + 1] = int(np.float32(1.0).view(np.int32))  # default top_ps = 1.0

        for i in range(n_act):
            s = active_sess[i]
            p0 = len(s.token_ids)
            meta[i, 0] = int(anchor_tokens[i])
            meta[i, 1] = p0
            meta[i, 2] = s.slot_id
            meta[i, 3] = 3 if (ignore_eos is not None and bool(ignore_eos[i])) else 1
            for j in range(verify_q):
                pj = p0 + j
                meta[i, 4 + j] = s.page_table[pj // BLOCKSPEC_PAGE_SIZE]
                meta[i, 4 + verify_q + j] = pj % BLOCKSPEC_PAGE_SIZE
            meta[i, c_base + 0] = int(np.float32(temps[i]).view(np.int32))
            meta[i, c_base + 1] = int(np.float32(tps[i]).view(np.int32))
            n_pt = min(len(s.page_table), pb)
            if n_pt:
                meta[i, meta_hdr : meta_hdr + n_pt] = s.page_table[:n_pt]

        shared_p = self._compute_shared_far_pages(active_sess)
        use_shared_prefix = shared_p > 0
        if use_shared_prefix and b_pad > n_act:
            pad_pos = (shared_p + 1) * BLOCKSPEC_PAGE_SIZE
            for i in range(n_act, b_pad):
                meta[i, meta_hdr : meta_hdr + shared_p] = meta[
                    0, meta_hdr : meta_hdr + shared_p
                ]
                meta[i, 1] = pad_pos

        rng_seed = int(self._rng.integers(0, 2**31 - 1))
        meta[0, c_base + 2] = int(np.uint32(rng_seed).view(np.int32))
        use_adaptive = self.uses_adaptive_verify()
        meta[0, c_base + 3] = int(np.float32(self.adaptive_min_survival).view(np.int32))
        meta[0, c_base + 4] = int(shared_p)

        sig = make_batch_signature(
            mode="dspark",
            session_ids=session_ids,
            temperatures=temps,
            top_ps=tps,
            shared_p=shared_p,
            b_pad=b_pad,
            pb=pb,
            verify_q=verify_q,
            stochastic_mode=stochastic_mode,
            use_adaptive=use_adaptive,
        )
        meta_j = jax.device_put(meta, self._sharding_rep)
        emitted8, n_accepts, next_meta = self._dispatch_dspark_meta(b_pad, pb, stochastic_mode, meta_j)
        return sig, emitted8, n_accepts, next_meta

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
