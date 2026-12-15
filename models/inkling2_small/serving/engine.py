# cython: annotation_typing=False
"""Production 4-Chip TPU v5p-8 Live Inference Engine (v3: W4A8 MoE + BlockSpec 291K + Tuned DSpark).

Executes the exact 48-layer Inkling 2 Small architecture (abliterated `Q3_K_M-imatrix` streamed
from Cloudflare R2) and 5-layer Claude-Code-tuned DSpark drafter across 4 TPU `v5p` chips
(`TP=4 / EP=4`) inside compiled `jax.shard_map` programs with `jax.lax.scan`:

  - Exact Input Norm (`token_embd_norm`) & Block Attention Residuals (`mix` over 6-layer blocks,
    layer-0 no attn_res, exact block commit `if il % 6 == 0: blocks.push_back(residual)` else `+`).
  - Exact ShortConv (`W=4`): static on 40 SWA layers & attn/ffn post-convs (`1/sqrt(5)`), dynamic
    per-KV-head on 8 Global layers (`1/3`), with exact per-session rollback for DSpark verify-8.
  - Exact Q/K/R L2-clip (`22.6274`, `8.0`), gamma-free V RMSNorm, Global log-scaling `tau`
    (`floor=128000, alpha=0.1`), bounded relative position bias (`0..1023`, `0` beyond), and
    learned attention sinks (`sinks` virtual zero-value logit).
  - Real-silicon 2,269 GB/s `W4A8` native `jnp.int4` MoE (`moe_ep4_w4a8_forward`, `G=96`) +
    1,856 GB/s `W8A8` dense projections + `BF16 lax.psum` (20-48 us across 4-chip 3D torus) +
    213 us `BlockSpec` Global Paged Attention (`page_size=1024`, zero `BoundsCheck 13`).
  - Exact 5-layer Tuned DSpark (`dspark_fuse`, `dflare_norm`, ctx K/V with NeoX RoPE, bidirectional
    8-token block attention, 7-step recurrent Markov head with FP64-folded `lm_head`).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
import hashlib
import inspect
import math
import os
from threading import Condition, Lock, RLock, local
import sys
import time
from typing import Any, Callable, NamedTuple, Optional, Sequence
import uuid

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from models.inkling2_small.kernels.attention import (
    BLOCKSPEC_PAGE_SIZE,
    LOG2E,
    NEG_INF,
    _has_abstract_tpu_mesh,
    _is_tpu_interpret_active,
    chunked_prefill_attention_v3,
    global_paged_attention_v3,
    quantize_kv_tokens,
    scatter_global_kv_pages,
    swa_fused_m1_pallas_v3,
    swa_ring_attention_v3,
    swa_ring_m1_pallas_v3,
)
from models.inkling2_small.kernels.flash_swa_prefill import (
    build_swa_q8_ring_mask_v3,
    swa_fused_q8_pallas_v3,
)
from models.inkling2_small.kernels.moe_mixed_w3w4 import (
    MixedW3W4TP4ExpertWeights,
    moe_tp4_mixed_w3w4_stacked_forward,
)
from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8TP4ExpertWeights,
    W8A8DenseWeight,
    choose_moe_max_tiles,
    dynamic_quantize_activations_i8,
    moe_ep4_w4a8_forward,
    moe_tp4_w4a8_forward,
    w8a8_dense_linear,
    w8a8_dense_pallas_v3,
)
from models.inkling2_small.kernels.fused_ops import (
    GLOB_KV_DYN_PADDED_COLS,
    GLOB_QGRS_PADDED_COLS,
    SWA_QKVGRS_PADDED_COLS,
    attn_res_mix_norm_v3,
    dspark_paged_two_way_attn_v3,
    dspark_qk_rms_rope_v3,
    dspark_rms_rope_v3,
    dspark_two_way_attn_v3,
    post_conv_res_m1_pallas_v3,
    post_conv_res_q8_pallas_v3,
    split_glob_kv_dyn,
    split_glob_qgrs,
    split_swa_qkvgrs,
)
from models.inkling2_small.kernels.fwht_kv import (
    dequant_v_for_fwht_int4_v3,
    fwht_rotate_128,
    quantize_kv_fwht_native_int4_v3,
    quantize_kv_k8v4_for_v3,
)
from models.inkling2_small.kernels.ici_overlap import (
    psum_scatter_depthwise_conv_allgather_v3,
    w8a8_row_parallel_overlapped_psum_v3,
)
from models.inkling2_small.kernels.inplace_kv_router import (
    router_matmul_sigmoid_topk_pallas_v3,
    router_sigmoid_topk_v3,
    update_global_kv_pages_v3,
    update_shortconv_slots_v3,
    update_swa_ring_v3,
)
from models.inkling2_small.loader.gguf_stream_loader import (
    Inkling2WeightsV3,
    StackedGlobalDenseV3,
    StackedSWADenseV3,
    TunedDSparkWeightsV3,
)
from models.inkling2_small.serving.prompt_lookup_drafter import (
    HybridDraftArbiterV3,
    PLDProposal,
    PromptLookupIndexV3,
)
from models.inkling2_small.serving.adaptive_kv_controller import (
    LayerAdaptiveQuestControllerV3,
    LayerQuestSchedule,
)
from models.inkling2_small.serving.compile_cache_manifest import (
    ABIEnvironmentSpec,
    WarmupCoverageAuditorV3,
    XLAShapeDescriptor,
    build_expected_serving_shape_matrix,
)
from models.inkling2_small.serving.adaptive_compile_warmup_prioritizer import (
    TrafficDrivenWarmupPrioritizerV3,
)
from models.inkling2_small.serving.adaptive_kv_quant_precision_router import (
    HybridKVPrecisionRouterV3,
)
from models.inkling2_small.serving.dspark_calibration_monitor import DSparkNetSpeedupGuardV3
from models.inkling2_small.serving.ici_link_straggler_detector import ICIStragglerAndJitterMonitorV3
from models.inkling2_small.serving.kv_fragmentation_defrag import (
    IdleKVDefragPlannerV3,
    measure_page_table_contiguity,
)
from models.inkling2_small.serving.kv_page_checksum_scrubber import KVPageIntegrityScrubberV3
from models.inkling2_small.serving.memory_pressure_governor import (
    GovernorDirectiveV3,
    MemoryTelemetrySample,
    UnifiedMemoryPressureGovernorV3,
    probe_linux_host_memory_and_vmas,
)
from models.inkling2_small.serving.chat_format import CONTENT_TOOL_JSON
from models.inkling2_small.serving.compact_snapshot_and_autopin import (
    decompress_boundary_snapshot,
)
from models.inkling2_small.serving.moe_expert_load_tracker import EP4ExpertLoadAnalyzerV3
from models.inkling2_small.serving.multi_source_draft_arbitrator import MultiSourceDraftArbitratorV3
from models.inkling2_small.serving.multi_turn_session_affinity_predictor import (
    AgentThinkTimePredictorV3,
)
from models.inkling2_small.serving.quest_page_budget_calibrator import AdaptiveQuestBudgetCalibratorV3
from models.inkling2_small.serving.repo_span_drafter import SharedRepoSpanCorpusV3
from models.inkling2_small.serving.spec_depth_autotuner import OnlineSpecDepthAutotunerV3
from models.inkling2_small.serving.structured_tool_grammar import ToolJumpForwardDrafterV3
from models.inkling2_small.serving.tree_spec_bridge import PLDPackedMetaCodecV3
from models.inkling2_small.serving.adaptive_spec import (
    AdaptiveVerifyControllerV3,
    apply_trimmed_verify_rejection,
    build_in_graph_verify_mask,
    ici_lowbit_psum_v3,
    is_residual_rejection_v3,
)
from models.inkling2_small.serving.admission import (
    KVPagePoolExhausted,
    compute_rolling_prefill_reserved_pages,
    plan_prefix_replay_and_snapshot_targets,
    should_capture_boundary_snapshot_v3,
)
from models.inkling2_small.serving.async_decode_pipeline import (
    PipelineBatchSignature,
    advance_dspark_meta_on_device,
    advance_plain_meta_on_device,
    dspark_meta_layout,
    make_batch_signature,
)
from models.inkling2_small.serving.prefill_ici import (
    PADDED_PREFILL_BUCKETS,
    all_gather_f32_i32_tp,
    all_gather_mixed_f32_i32_tp,
    build_padded_prefill_batch,
    dspark_swa_ring_valid_mask,
    extract_last_valid_hidden,
    extract_trailing_conv_state,
    mask_padded_moe_tokens,
    plan_next_prefill_chunk,
    scatter_global_kv_masked,
    scatter_swa_ring_masked,
)
from models.inkling2_small.serving.batched_prefill_driver import (
    COALESCED_BATCH_SIZE,
    build_multi_session_padded_prefill_batch,
    plan_session_prefill_slice,
    select_coalesced_prefill_group,
)
from models.inkling2_small.serving.prefix_cache import (
    BoundarySnapshot,
    V3PagePrefixCache,
    compute_page_hashes,
    copy_payload_to_host,
    hash_page,
)
from models.inkling2_small.serving.quest_and_h2d_bridge import (
    H2D_RESTORE_BATCH_PAGES,
    QuestPageBoundsV3,
    build_batch_restore_dkv_pages_fn,
    build_batch_restore_gkv_pages_fn,
    pack_dspark_pages_for_batch_restore,
    pack_host_pages_for_batch_restore,
    reset_quest_page_bounds_v3,
    restored_page_quest_bounds_v3,
    select_layer_quest_block_tables_v3,
    update_quest_page_bounds_scatter_v3,
)
from models.inkling2_small.serving.session_parking import (
    AsyncWriteThroughMirrorWorker,
    SubPageTailSnapshot,
    TurnAwarePrefixCacheV3,
    build_hybrid_extract_slot_boundary_tuple_fn,
)
from models.inkling2_small.serving.tiered_kv_manager import (
    KVPage,
    TieredKVManagerV3,
    pack_int4_nibbles,
    unpack_int4_nibbles,
)
from models.inkling2_small.serving.turn_continuity import (
    AsyncTurnParker,
    PendingTurnParkJob,
)
from models.inkling2_small.serving.scan_pipeline import (
    AsyncBoundarySnapshotter,
    build_extract_slot_boundary_tuple_fn,
    capture_slot_boundary_batched,
    choose_v3_scan_unroll,
    extract_verify_conv_new_tokens_v3,
    pack_compact_verify_conv_ring_v3,
    select_accepted_conv_window_v3,
)
from models.inkling2_small.serving.warmup_planner import (
    DECODE_BATCH_BUCKETS,
    PREFILL_LOGITS_MODE,
    BenchmarkWarmupSpec,
    PrefillShape,
    WarmupTier,
    build_tiered_warmup_plan,
    coalesced_q_buckets,
    decode_batch_bucket,
    decode_batch_buckets,
    decode_sampling_mode,
    format_batch_draft_depths_spec,
    parse_batch_draft_depths,
    prefill_chunk_buckets,
    resolve_draft_k_for_batch,
    uses_shared_prefix_program,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    HIDDEN_SIZE,
    N_LAYERS_PER_ATTN_RES_BLOCK,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    REL_EXTENT,
    RMS_NORM_EPS,
    SCONV_KERNEL_SIZE,
    SLIDING_WINDOW_SIZE,
    VOCAB_SIZE,
)

# 1024-slot SWA ring (exact sliding window! Read-only during attention via `k_new`/`v_new` + post-accept scatter -> 0 wrap/rollback hazard!)
SWA_RING_SIZE = 1024
GLOBAL_NEAR_RING_SIZE = 2048
DSPARK_SWA_RING_SIZE = 1024
DSPARK_SINK_LEN = 512
LIVE_NAN_TOKEN_SENTINEL: int = -1
MIRRORED_FREE_PAGE_CUSHION: int = 32
BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S: float = 0.015
BEGIN_PREFILL_ASYNC_WAIT_BUDGET_S: float = 0.030
_DSPARK_LOCAL_LAYERS: tuple[int, ...] = (0, 1, 3, 4)
_DSPARK_LOCAL_IDX: dict[int, int] = {0: 0, 1: 1, 3: 2, 4: 3}
_DSPARK_GLOBAL_LAYER: int = 2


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


class _CompileFuture(Future):
    compile_ms: float = 0.0


@contextmanager
def _warmup_cache_diagnostics():
    """JAX listeners are process-wide. Count only this call and its compile workers."""
    import logging

    counts = {
        "cache_hits": 0, "cache_misses": 0, "compile_requests_use_cache": 0,
        "backend_compile_s": 0.0, "cache_retrieval_s": 0.0, "new_compilations": 0,
    }
    events = {
        "/jax/compilation_cache/cache_hits": "cache_hits",
        "/jax/compilation_cache/cache_misses": "cache_misses",
        "/jax/compilation_cache/compile_requests_use_cache": "compile_requests_use_cache",
        "/jax/core/compile/backend_compile_duration": "backend_compile_s",
        "/jax/compilation_cache/cache_retrieval_time_sec": "cache_retrieval_s",
    }
    scope = local()
    lock = Lock()

    def enter_scope():
        scope.active = True

    def observe(event, value=1, **_metadata):
        key = events.get(event)
        if key and getattr(scope, "active", False):
            with lock:
                counts[key] += value
                if key == "backend_compile_s":
                    counts["new_compilations"] += 1

    enter_scope()
    removers = []
    try:
        for kind in ("event", "event_duration_secs"):
            # Older JAX builds may not expose a matching unregister API.
            try:
                unregister_kind = kind.removesuffix("_secs")
                remove = getattr(jax.monitoring, f"unregister_{unregister_kind}_listener", None)
                if remove is None:
                    remove = getattr(jax.monitoring, f"unregister_{kind}_listener")
                getattr(jax.monitoring, f"register_{kind}_listener")(observe)
                removers.append(remove)
            except Exception:
                logging.getLogger(__name__).debug("JAX %s listener unavailable", kind, exc_info=True)
        yield counts, enter_scope
    finally:
        scope.active = False
        for remove in removers:
            try:
                remove(observe)
            except Exception:
                logging.getLogger(__name__).debug("Could not remove JAX warmup listener", exc_info=True)


def _compiled_result(program):
    return program.result() if isinstance(program, Future) else program


def _w8a8_dense_linear_f32(x: jax.Array, w_i8: jax.Array, w_sc: jax.Array) -> jax.Array:
    """W8A8 dense linear returning FP32 output (exact FP32 before softcap/SiLU, half HBM weight reads)."""
    x_i8, x_sc = dynamic_quantize_activations_i8(x)
    acc = jax.lax.dot_general(
        x_i8,
        w_i8,
        dimension_numbers=(((x_i8.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    return acc.astype(jnp.float32) * (x_sc[..., None] * w_sc.astype(jnp.float32))

# ---------------------------------------------------------------------------
# Exact Mathematical Primitives (1:1 with `torad-llama.cpp/src/models/inkling2.cpp`)
# ---------------------------------------------------------------------------
def _rms_norm(x: jax.Array, weight: jax.Array | None = None, eps: float = RMS_NORM_EPS) -> jax.Array:
    xf = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    return y.astype(jnp.bfloat16)


def _l2_clip(x: jax.Array, scale: jax.Array | None, threshold: float, eps: float = 1e-6) -> jax.Array:
    """Exact `llama_model_inkling2::graph::clip` (`inkling2.cpp` L514-527)."""
    y = x.astype(jnp.float32)
    if scale is not None:
        y = y * scale.astype(jnp.float32)
    norm = jnp.sqrt(jnp.sum(y * y, axis=-1, keepdims=True)) + eps
    factor = jnp.minimum(threshold / norm, 1.0)
    return (y * factor).astype(jnp.bfloat16)


def _attn_res_mix(
    blocks_normed: jax.Array,
    n_blocks: jax.Array | int,
    cur: jax.Array,
    query: jax.Array,
) -> jax.Array:
    """Exact Block Attention Residuals `mix` (`inkling2.cpp` L566-576).

    Args:
        blocks_normed: `(8, B, Q, D)` bf16 (pre-RMS-normalized committed block states)
        n_blocks:      scalar int32 in `[0..8]`
        cur:           `(B, Q, D)` bf16
        query:         `(Q_m, D)` f32 (`Q_m = 1` for SWA/FFN/output, `3` for Global)
    Returns:
        `(Q_m, B, Q, D)` bf16
    """
    cur_norm = _rms_norm(cur, None, RMS_NORM_EPS).astype(jnp.float32)  # (B, Q, D)
    # Assemble 9 sources: slots 0..7 = committed blocks, slot 8 = cur_norm
    all_states = jnp.concatenate(
        [blocks_normed.astype(jnp.float32), cur_norm[None, ...]], axis=0
    )  # (9, B, Q, D)
    inv_sqrt_d = 1.0 / math.sqrt(float(cur.shape[-1]))
    scores = jnp.einsum("sbqd,md->msbq", all_states, query.astype(jnp.float32)) * inv_sqrt_d  # (Q_m, 9, B, Q)
    slot_ids = jnp.arange(9, dtype=jnp.int32)
    valid_slots = (slot_ids < n_blocks) | (slot_ids == 8)  # (9,)
    scores = jnp.where(valid_slots[None, :, None, None], scores, NEG_INF)
    weights = jax.nn.softmax(scores, axis=1)  # (Q_m, 9, B, Q)
    mixed = jnp.einsum("msbq,sbqd->mbqd", weights, all_states)
    return mixed.astype(jnp.bfloat16)


def _short_conv_1d(
    x_in: jax.Array,
    past: jax.Array,
    w_static: jax.Array,
    dyn_taps: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact ShortConv (`inkling2.cpp` L578-624) for batched `(B, Q_len, C)` sequences.

    Args:
        x_in:     `(B, Q_len, C)` bf16
        past:     `(B, 3, C)` bf16 (`[t-3, t-2, t-1]`)
        w_static: `(C, 4)` f32 (`[:, 0]` multiplies `t-3`, `[:, 3]` multiplies `t`)
        dyn_taps: optional `(B, Q_len, H_kv, 4)` bf16 (already reversed to `[t-3..t]`)
    Returns:
        `(out: (B, Q_len, C) bf16, x_win: (B, 3 + Q_len, C) bf16)`
        New past after accepting `n_acc` tokens is `x_win[:, n_acc : n_acc + 3, :]`!
    """
    bsz, q_len, chans = x_in.shape
    ws = w_static.astype(jnp.float32)
    if ws.ndim == 2 and ws.shape == (8, chans):
        w0, w1, w2, w3 = ws[0], ws[1], ws[2], ws[3]
    else:
        w0, w1, w2, w3 = ws[:, 0], ws[:, 1], ws[:, 2], ws[:, 3]
    p_bf16 = past.astype(jnp.bfloat16)
    x_bf16 = x_in.astype(jnp.bfloat16)
    x_win = jnp.concatenate([p_bf16, x_bf16], axis=1)  # (B, 3+Q, C)
    if q_len == 1 and dyn_taps is None:
        # Compute directly from `past` slices + `x_in` so critical-path `out` does NOT wait on `concatenate`!
        out = (
            p_bf16[:, 0:1, :].astype(jnp.float32) * w0[None, None, :]
            + p_bf16[:, 1:2, :].astype(jnp.float32) * w1[None, None, :]
            + p_bf16[:, 2:3, :].astype(jnp.float32) * w2[None, None, :]
            + x_bf16.astype(jnp.float32) * w3[None, None, :]
        )
        res = (x_bf16.astype(jnp.float32) + out) * (1.0 / math.sqrt(5.0))
        return res.astype(jnp.bfloat16), x_win
    xf = x_win.astype(jnp.float32)
    out = (
        xf[:, 0:q_len, :] * w0[None, None, :]
        + xf[:, 1 : q_len + 1, :] * w1[None, None, :]
        + xf[:, 2 : q_len + 2, :] * w2[None, None, :]
        + xf[:, 3 : q_len + 3, :] * w3[None, None, :]
    )
    if dyn_taps is not None:
        h_kv = dyn_taps.shape[2]
        hd = chans // h_kv
        df = dyn_taps.astype(jnp.float32)  # (B, Q, H_kv, 4)
        xf_h = xf.reshape(bsz, 3 + q_len, h_kv, hd)
        out_d = (
            xf_h[:, 0:q_len] * df[:, :, :, 0:1]
            + xf_h[:, 1 : q_len + 1] * df[:, :, :, 1:2]
            + xf_h[:, 2 : q_len + 2] * df[:, :, :, 2:3]
            + xf_h[:, 3 : q_len + 3] * df[:, :, :, 3:4]
        ).reshape(bsz, q_len, chans)
        out = out + out_d
        scale = 1.0 / 3.0  # 1 / sqrt(2 * 4 + 1)
    else:
        scale = 1.0 / math.sqrt(5.0)  # 1 / sqrt(4 + 1)

    res = (x_in.astype(jnp.float32) + out) * scale
    return res.astype(jnp.bfloat16), x_win


def _rope_neox(x: jax.Array, positions: jax.Array, freq_base: float = 1_000_000.0) -> jax.Array:
    """Standard NeoX split-half RoPE for DSpark (`x: (..., Q, H, D)`, `positions: (..., Q)`)."""
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (freq_base ** (jnp.arange(0, half, dtype=jnp.float32) * (2.0 / d)))
    angles = positions.astype(jnp.float32)[..., None, None] * inv_freq  # (..., Q, 1, half)
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)
    xf = x.astype(jnp.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return jnp.concatenate([y1, y2], axis=-1).astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# Per-Chip Resident KV & ShortConv State Containers (sharded along axis 0 = C)
# ---------------------------------------------------------------------------
class GlobalKVPoolV3(NamedTuple):
    """8-layer paged global KV pool per chip (`axis 0 = chip rank 0..3`), plus optional 2048-slot Near INT8 ring."""
    k_pages: jax.Array   # (C, 8, num_pages, H_kv=2, 1024, 128) int8 or int4
    v_pages: jax.Array   # (C, 8, num_pages, H_kv=2, 1024, 128) int8 or int4
    k_scales: jax.Array  # (C, 8, num_pages, H_kv=2, 8, 1024) bf16
    v_scales: jax.Array  # (C, 8, num_pages, H_kv=2, 8, 1024) bf16
    near_k_ring: jax.Array | None = None    # optional (C, 8, slot_table_size, H_kv=2, 2048, 128) int8
    near_v_ring: jax.Array | None = None    # optional (C, 8, slot_table_size, H_kv=2, 2048, 128) int8
    near_k_sc: jax.Array | None = None      # optional (C, 8, slot_table_size, H_kv=2, 2048) bf16
    near_v_sc: jax.Array | None = None      # optional (C, 8, slot_table_size, H_kv=2, 2048) bf16
    near_ring_pos: jax.Array | None = None  # optional (C, slot_table_size, 2048) int32 (-1 if empty)
    quest_k_min: jax.Array | None = None    # optional (C, 8, num_pages, H_kv=2, 128) bf16
    quest_k_max: jax.Array | None = None    # optional (C, 8, num_pages, H_kv=2, 128) bf16
    v_means_rot: jax.Array | None = None    # optional (C, 8, num_pages, H_kv=2, 8, 128) bf16 (k8v4_for FoR page mean)


class SessionSlotStatesV3(NamedTuple):
    """Per-chip resident states for `max_slots` active sessions (`axis 0 = chip rank 0..3`)."""
    # SWA 1024-token ring KV buffers for all 40 local layers:
    swa_k_ring: jax.Array      # (C, 40, max_slots, H_kv=2, 1024, 128) int8
    swa_v_ring: jax.Array      # (C, 40, max_slots, H_kv=2, 1024, 128) int8
    swa_k_sc: jax.Array        # (C, 40, max_slots, H_kv=2, 1024) bf16
    swa_v_sc: jax.Array        # (C, 40, max_slots, H_kv=2, 1024) bf16
    swa_ring_pos: jax.Array    # (C, max_slots, 1024) int32 (-1 if empty)
    # ShortConv states (lag window = 3) for all 48 layers:
    conv_k: jax.Array          # (C, 48, max_slots, 3, 256) bf16 (TP-sharded KV channels!)
    conv_v: jax.Array          # (C, 48, max_slots, 3, 256) bf16
    conv_attn_post: jax.Array  # (C, 48, max_slots, 3, 4608) bf16 (replicated)
    conv_ffn_post: jax.Array   # (C, 48, max_slots, 3, 4608) bf16 (replicated)


class DSparkSlotKVStateV3(NamedTuple):
    """Per-chip DSpark 5-layer split context KV cache + recurrent state (`axis 0 = C`).

    - 4 SWA draft layers (`0, 1, 3, 4`): `1024`-token per-slot ring (`bf16`), matching
      `dflash.attention.sliding_window = 1024`.
    - 1 Global draft layer (`2`): full-context `327K` paged `int8` pool (`page_size = 1024`)
      aligned 1:1 with `GlobalKVPoolV3` physical pages and `block_tables` (5D with `L = 1`
      and `(8, 1024)` sublane-aligned `bf16` scales so all TPU BlockSpec/DMA kernels reuse
      their production 5D path natively).
    """
    # 4 SWA draft layers (0, 1, 3, 4): 1024-token ring (clamped to `dspark_ctx` for tiny unit tests)
    k_ctx_swa: jax.Array      # (C, 4, slot_table_size, H_kv=2, swa_ctx, 128) bf16
    v_ctx_swa: jax.Array      # (C, 4, slot_table_size, H_kv=2, swa_ctx, 128) bf16
    ctx_pos_swa: jax.Array    # (C, slot_table_size, swa_ctx) int32 (-1 if empty)
    # 1 Global draft layer (2): full-context paged INT8 pool sharing `block_tables` with `GlobalKVPoolV3`
    k_pages_glob: jax.Array   # (C, 1, page_pool_size, H_kv=2, 1024, 128) int8
    v_pages_glob: jax.Array   # (C, 1, page_pool_size, H_kv=2, 1024, 128) int8
    k_scales_glob: jax.Array  # (C, 1, page_pool_size, H_kv=2, 8, 1024) bf16
    v_scales_glob: jax.Array  # (C, 1, page_pool_size, H_kv=2, 8, 1024) bf16
    last_f_rnn: jax.Array     # (C, slot_table_size, HIDDEN_SIZE) bf16


# ---------------------------------------------------------------------------
# Distributed Full-Vocab Gumbel-Max & On-Device Nucleus Sampling Helpers
# ---------------------------------------------------------------------------
def _sharded_softmax_and_gumbel_sample(
    logits_loc: jax.Array,
    temps: jax.Array,
    is_greedy: jax.Array,
    key: jax.Array,
    rank: jax.Array,
    v_loc: int,
    *,
    greedy_tok: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Zero-`top_k` distributed full-vocab softmax + Gumbel-max sampling across TP chips.

    Args:
        logits_loc: `(B, V_loc)` f32 (padded vocab IDs already masked with `NEG_INF`).
        temps:      `(B,)` f32 per-row temperatures.
        is_greedy:  `(B,)` bool mask for greedy rows in mixed batches.
        key:        PRNGKey (replicated across TP).
        rank:       scalar int32 chip rank (`axis_index("tp")`).
        v_loc:      local vocab shard size (`V_loc`).
        greedy_tok: optional precomputed `(B,)` i32 greedy token to avoid recomputing argmax.

    Returns:
        `(tok: (B,) i32, prob: (B,) f32, probs_loc: (B, V_loc) f32)`
    """
    bsz = logits_loc.shape[0]
    b_1d = jnp.arange(bsz, dtype=jnp.int32)
    valid_v = logits_loc > (NEG_INF * 0.5)
    safe_t = jnp.where(is_greedy, 1.0, temps)
    scaled = jnp.where(valid_v, logits_loc / safe_t[:, None], NEG_INF)

    # 1. Distributed full-vocab softmax (2 tiny (B,) collectives: pmax + psum)
    m_loc = jnp.max(scaled, axis=-1)
    m_glob = jax.lax.pmax(m_loc, axis_name="tp")
    exp_loc = jnp.exp2((scaled - m_glob[:, None]) * LOG2E)
    exp_loc = jnp.where(valid_v, exp_loc, 0.0)
    z_glob = jnp.maximum(jax.lax.psum(jnp.sum(exp_loc, axis=-1), axis_name="tp"), 1e-12)
    probs_loc = exp_loc / z_glob[:, None]

    # 2. Exact distributed Gumbel-max sample across chips (zero top_k, zero argsort!)
    chip_key = jax.random.fold_in(key, rank)
    u = jax.random.uniform(
        chip_key, logits_loc.shape, dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7
    )
    gumbel = -jnp.log(-jnp.log(u))
    g_score = jnp.where(valid_v, scaled + gumbel, NEG_INF)
    loc_sv = jnp.max(g_score, axis=-1)
    loc_si = jnp.argmax(g_score, axis=-1).astype(jnp.int32)
    loc_gid = rank * v_loc + loc_si
    loc_sp = probs_loc[b_1d, loc_si]

    if greedy_tok is None:
        loc_gv = jnp.max(logits_loc, axis=-1)
        loc_gi = rank * v_loc + jnp.argmax(logits_loc, axis=-1).astype(jnp.int32)
        (all_sv, all_sp, all_gv), (all_gid, all_gi) = all_gather_mixed_f32_i32_tp(
            [loc_sv, loc_sp, loc_gv], [loc_gid, loc_gi], axis_name="tp", axis=-1
        )
        win_g = jnp.argmax(all_gv, axis=-1, keepdims=True)
        greedy_tok = jnp.take_along_axis(all_gi, win_g, axis=-1)[:, 0]
    else:
        (all_sv, all_sp), (all_gid,) = all_gather_mixed_f32_i32_tp(
            [loc_sv, loc_sp], [loc_gid], axis_name="tp", axis=-1
        )

    win_s = jnp.argmax(all_sv, axis=-1, keepdims=True)
    samp_tok = jnp.take_along_axis(all_gid, win_s, axis=-1)[:, 0]
    samp_prob = jnp.take_along_axis(all_sp, win_s, axis=-1)[:, 0]

    tok = jnp.where(is_greedy, greedy_tok, samp_tok)
    prob = jnp.where(is_greedy, 1.0, samp_prob)
    return tok, prob, probs_loc


def _sharded_zero_z_gumbel_argmax(
    logits_loc: jax.Array,
    temps: jax.Array,
    is_greedy: jax.Array,
    key: jax.Array | None,
    rank: jax.Array,
    v_loc: int,
    *,
    greedy_tok: jax.Array | None = None,
    gumbel_noise: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Zero-`Z` distributed Gumbel-max sampler (`argmax_v(logits_v / T + g_v)`).

    Because `-log Z` is constant across `v`, `argmax_v(log p_v + g_v) == argmax_v(logits_v / T + g_v)`
    identically, eliminating per-step `pmax`, `exp2`, and `psum` completely (1 tiny 8-byte/row
    `all_gather` total, supporting mixed greedy + stochastic batches seamlessly).

    Returns:
        `(next_tok: (B,) i32, scaled_loc: (B, V_loc) f32)`
    """
    valid_v = logits_loc > (NEG_INF * 0.5)
    safe_t = jnp.where(is_greedy, 1.0, temps)
    scaled_loc = jnp.where(valid_v, logits_loc / safe_t[:, None], NEG_INF)

    if gumbel_noise is None:
        assert key is not None
        chip_key = jax.random.fold_in(key, rank)
        u = jax.random.uniform(
            chip_key, logits_loc.shape, dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7
        )
        gumbel_noise = -jnp.log(-jnp.log(u))

    if greedy_tok is None:
        score_loc = jnp.where(
            valid_v,
            jnp.where(is_greedy[:, None], logits_loc, scaled_loc + gumbel_noise),
            NEG_INF,
        )
    else:
        score_loc = jnp.where(valid_v, scaled_loc + gumbel_noise, NEG_INF)

    # A NaN or -Inf fails the scoring threshold too; only the explicit
    # finite padding value is exempt from the corruption check.
    loc_nonfinite = jnp.any((logits_loc != NEG_INF) & (~jnp.isfinite(logits_loc)), axis=-1)
    loc_sv = jnp.where(loc_nonfinite, jnp.float32(jnp.nan), jnp.max(score_loc, axis=-1))
    loc_gid = rank * v_loc + jnp.argmax(score_loc, axis=-1).astype(jnp.int32)
    all_sv, all_gid = all_gather_f32_i32_tp(loc_sv, loc_gid, axis_name="tp", axis=-1)
    win_s = jnp.argmax(all_sv, axis=-1, keepdims=True)
    samp_tok = jnp.take_along_axis(all_gid, win_s, axis=-1)[:, 0]
    next_tok = samp_tok if greedy_tok is None else jnp.where(is_greedy, greedy_tok, samp_tok)
    any_nonfinite = jnp.any(~jnp.isfinite(all_sv), axis=-1)
    next_tok = jnp.where(any_nonfinite, jnp.int32(LIVE_NAN_TOKEN_SENTINEL), next_tok)
    return next_tok, scaled_loc


def _sample_from_gathered_topk_on_device(
    top_vals: jax.Array,
    top_ids: jax.Array,
    greedy_tok: jax.Array,
    temps: jax.Array,
    top_ps: jax.Array,
    key: jax.Array,
) -> jax.Array:
    """Exact on-device nucleus (top-p) sampling from gathered top-K candidates `(B, K)`."""
    bsz, k_total = top_vals.shape
    b_1d = jnp.arange(bsz, dtype=jnp.int32)
    is_greedy = temps <= 1e-5
    safe_t = jnp.where(is_greedy, 1.0, temps)[:, None]

    v_f32 = top_vals.astype(jnp.float32)
    order = jnp.argsort(-v_f32, axis=-1)
    v_s = jnp.take_along_axis(v_f32, order, axis=-1)
    ids_s = jnp.take_along_axis(top_ids, order, axis=-1)
    scaled = (v_s - v_s[:, :1]) / safe_t
    scaled = jnp.where(v_s > (NEG_INF * 0.5), scaled, -1e9)
    p_raw = jnp.exp(scaled)
    p_raw = p_raw / jnp.maximum(jnp.sum(p_raw, axis=-1, keepdims=True), 1e-12)
    cdf_excl = jnp.cumsum(p_raw, axis=-1) - p_raw
    keep = (cdf_excl < top_ps[:, None]) | (jnp.arange(k_total, dtype=jnp.int32)[None, :] == 0)
    p_nuc = jnp.where(keep, p_raw, 0.0)
    p_nuc = p_nuc / jnp.maximum(jnp.sum(p_nuc, axis=-1, keepdims=True), 1e-12)

    u = jax.random.uniform(key, (bsz, 1), dtype=jnp.float32)
    cdf = jnp.cumsum(p_nuc, axis=-1)
    last_nz = jnp.max(
        jnp.where(p_nuc > 0.0, jnp.arange(k_total, dtype=jnp.int32)[None, :], jnp.int32(0)),
        axis=-1,
    )
    pick = jnp.minimum(jnp.sum((cdf <= u).astype(jnp.int32), axis=-1), last_nz)
    sampled = ids_s[b_1d, pick]
    row_nonfinite = (greedy_tok < 0) | jnp.any(~jnp.isfinite(top_vals), axis=-1)
    out_tok = jnp.where(is_greedy, greedy_tok, sampled)
    return jnp.where(row_nonfinite, jnp.int32(LIVE_NAN_TOKEN_SENTINEL), out_tok)


# ---------------------------------------------------------------------------
# Core 48-Layer Sharded Forward Step (works for Decode B x 1, Verify B x 8, & Prefill 1 x Q)
# ---------------------------------------------------------------------------
def _embed_tokens_with_optional_vision(
    tok_ids: jax.Array,
    token_embd: jax.Array,
    token_embd_norm: jax.Array,
    *,
    v_start: int | jax.Array,
    v_loc: int,
    psum_fn: Callable[[jax.Array], jax.Array],
    vision_embd: jax.Array | None = None,
) -> jax.Array:
    """Embed vocab-sharded positive `tok_ids` + `token_embd_norm`, bypassing norm where `tok_ids < 0`."""
    if vision_embd is None:
        local_ids = tok_ids - v_start
        in_shard = (local_ids >= 0) & (local_ids < v_loc)
        safe_ids = jnp.where(in_shard, local_ids, 0)
        emb_loc = jnp.where(in_shard[..., None], token_embd[safe_ids], jnp.bfloat16(0.0))
        emb = psum_fn(emb_loc)
        return _rms_norm(emb, token_embd_norm, RMS_NORM_EPS)

    safe_global = jnp.maximum(tok_ids, jnp.int32(0))
    local_ids = safe_global - v_start
    in_shard = (tok_ids >= 0) & (local_ids >= 0) & (local_ids < v_loc)
    safe_ids = jnp.where(in_shard, local_ids, 0)
    emb_loc = jnp.where(in_shard[..., None], token_embd[safe_ids], jnp.bfloat16(0.0))
    emb = psum_fn(emb_loc)
    text_cur = _rms_norm(emb, token_embd_norm, RMS_NORM_EPS)
    vis_bf16 = vision_embd if vision_embd.dtype == jnp.bfloat16 else vision_embd.astype(jnp.bfloat16)
    return jnp.where((tok_ids < 0)[:, :, None], vis_bf16, text_cur)


def _compute_k8v4_for_segment_means(
    g_vm_layer: jax.Array,
    v_h: jax.Array,
    write_phys_pages: jax.Array,
    write_page_offs: jax.Array,
    q_positions: jax.Array,
    block_tables: jax.Array,
    tok_mask_2d: jax.Array,
    *,
    v_rot_precomputed: jax.Array | None = None,
    fast_decode_cond: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute strictly causal per-page FoR means `(vm_tok, gvm_upd)` for one global layer.

    Each 1024-token segment contains at most one newly opened page (`write_page_offs == 0`),
    whose reference depends only on its opening token `v0` (and the prior page's stored mean
    when `pos >= 1024`), never on future tokens in the chunk.
    """
    bsz, q_len = write_phys_pages.shape
    vm_existing = g_vm_layer[write_phys_pages, :, 0, :]  # (B, Q, 2, 128) bf16
    n_segs = (q_len + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE

    def _compute_all_segs(_):
        b_idx_vm = jnp.arange(bsz, dtype=jnp.int32)
        t_idx_vm = jnp.arange(q_len, dtype=jnp.int32)[None, :]
        max_bt_pages = int(block_tables.shape[1])
        num_vm_pages = int(g_vm_layer.shape[0])
        vm_tok_cur = vm_existing
        seg_vm_list: list[jax.Array] = []
        prev_seg_has_open: jax.Array | None = None
        prev_seg_phys: jax.Array | None = None
        prev_seg_vm: jax.Array | None = None
        for seg_i in range(n_segs):
            t0 = seg_i * BLOCKSPEC_PAGE_SIZE
            t1 = min(q_len, t0 + BLOCKSPEC_PAGE_SIZE)
            seg_off0 = (write_page_offs[:, t0:t1] == 0) & tok_mask_2d[:, t0:t1]
            seg_has_open = jnp.any(seg_off0, axis=1)  # (B,) bool
            if t1 - t0 == 1:
                seg_open_idx = jnp.full((bsz,), t0, dtype=jnp.int32)
            else:
                seg_open_idx = t0 + jnp.argmax(seg_off0.astype(jnp.int32), axis=1)
            seg_phys = write_phys_pages[b_idx_vm, seg_open_idx]  # (B,) int32
            seg_pos = q_positions[b_idx_vm, seg_open_idx]        # (B,) int32
            if v_rot_precomputed is not None:
                v0_rot = v_rot_precomputed[b_idx_vm, seg_open_idx].astype(jnp.float32)
            else:
                v0_seg = v_h[b_idx_vm, seg_open_idx]                 # (B, 2, 128) bf16
                v0_rot = fwht_rotate_128(v0_seg, dtype=jnp.float32)  # (B, 2, 128) f32
            has_prev_pg = seg_pos >= BLOCKSPEC_PAGE_SIZE
            prev_log = jnp.clip((seg_pos // BLOCKSPEC_PAGE_SIZE) - 1, 0, max_bt_pages - 1)
            prev_phys = jnp.clip(block_tables[b_idx_vm, prev_log], 0, num_vm_pages - 1)
            vm_prev = g_vm_layer[prev_phys, :, 0, :]  # (B, 2, 128) bf16
            if prev_seg_has_open is not None and prev_seg_phys is not None and prev_seg_vm is not None:
                use_prev_seg = prev_seg_has_open & (prev_phys == prev_seg_phys)
                vm_prev = jnp.where(use_prev_seg[:, None, None], prev_seg_vm, vm_prev)
            seg_vm = jnp.where(
                has_prev_pg[:, None, None],
                (jnp.float32(0.75) * vm_prev.astype(jnp.float32) + jnp.float32(0.25) * v0_rot).astype(
                    jnp.bfloat16
                ),
                (jnp.float32(0.5) * v0_rot).astype(jnp.bfloat16),
            )
            seg_vm = jnp.where(seg_has_open[:, None, None], seg_vm, jnp.bfloat16(0.0))
            in_seg_page = (
                seg_has_open[:, None]
                & (write_phys_pages == seg_phys[:, None])
                & (t_idx_vm >= seg_open_idx[:, None])
            )
            vm_tok_cur = jnp.where(in_seg_page[:, :, None, None], seg_vm[:, None, :, :], vm_tok_cur)
            seg_vm_list.append(seg_vm)
            prev_seg_has_open = seg_has_open
            prev_seg_phys = seg_phys
            prev_seg_vm = seg_vm
        return vm_tok_cur, jnp.stack(seg_vm_list, axis=1)  # (B, n_segs, 2, 128) bf16

    if fast_decode_cond and n_segs == 1:
        any_open = jnp.any((write_page_offs == 0) & tok_mask_2d)
        return jax.lax.cond(
            any_open,
            _compute_all_segs,
            lambda _: (vm_existing, jnp.zeros((bsz, 1, 2, HEAD_DIM), dtype=jnp.bfloat16)),
            None,
        )
    return _compute_all_segs(None)


def _scatter_k8v4_for_segment_means(
    g_vm_ro: jax.Array,
    all_gvm: jax.Array,
    write_phys_pages: jax.Array,
    write_page_offs: jax.Array,
    global_write_mask: jax.Array,
    *,
    fast_decode_cond: bool = False,
) -> jax.Array:
    """Scatter each newly opened physical page's FoR mean independently (never summing page IDs)."""
    num_blocks = int(g_vm_ro.shape[0])
    num_vm_pages = int(g_vm_ro.shape[1])
    bsz, q_len = write_phys_pages.shape
    n_segs = (q_len + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE

    def _do_scatter(g_vm_in: jax.Array) -> jax.Array:
        b_idx_vm = jnp.arange(bsz, dtype=jnp.int32)
        l_idx_vm = jnp.arange(num_blocks, dtype=jnp.int32)[:, None]
        g_vm = g_vm_in
        for seg_i in range(n_segs):
            t0 = seg_i * BLOCKSPEC_PAGE_SIZE
            t1 = min(q_len, t0 + BLOCKSPEC_PAGE_SIZE)
            seg_off0_w = (write_page_offs[:, t0:t1] == 0) & global_write_mask[:, t0:t1]
            seg_has_w = jnp.any(seg_off0_w, axis=1)
            if t1 - t0 == 1:
                seg_open_w = jnp.full((bsz,), t0, dtype=jnp.int32)
            else:
                seg_open_w = t0 + jnp.argmax(seg_off0_w.astype(jnp.int32), axis=1)
            seg_phys_w = write_phys_pages[b_idx_vm, seg_open_w]
            safe_phys_w = jnp.where(seg_has_w, seg_phys_w, jnp.int32(num_vm_pages))
            vm_bcast = jnp.broadcast_to(
                all_gvm[:, :, seg_i, :, None, :],
                (num_blocks, bsz, 2, 8, HEAD_DIM),
            )
            g_vm = g_vm.at[l_idx_vm, safe_phys_w[None, :]].set(vm_bcast, mode="drop")
        return g_vm

    if fast_decode_cond and n_segs == 1:
        any_open_w = jnp.any((write_page_offs == 0) & global_write_mask)
        return jax.lax.cond(any_open_w, _do_scatter, lambda g: g, g_vm_ro)
    return _do_scatter(g_vm_ro)


def _target_forward_core(
    # Per-chip (unsqueezed) weights:
    token_embd,
    token_embd_norm,
    output_res_query,
    output_norm,
    lm_head_i8,
    lm_head_sc,
    swa_w,
    glob_w,
    moe_w,
    # Per-chip (unsqueezed) KV & slot states:
    gkv,
    slots,
    # Replicated runtime batch inputs:
    tok_ids,          # (B, Q) i32
    q_positions,      # (B, Q) i32
    slot_ids,         # (B,) i32
    valid_batch,      # (B,) bool (False for padded batch slots)
    block_tables,     # (B, max_pages) i32
    seq_lens,         # (B,) i32 (total KV len INCLUDING current Q tokens!)
    write_phys_pages, # (B, Q) i32
    write_page_offs,  # (B, Q) i32
    *,
    num_blocks: int,
    num_layers: int,
    v_loc: int,
    group_size: int,
    log_scale_floor: int,
    log_scale_alpha: float,
    situ_beta: float,
    situ_linear_beta: float,
    qk_clip: float,
    rel_clip_thr: float,
    route_scale: float,
    final_logit_softcapping: float,
    unpadded_vocab_size: int,
    moe_max_tiles: int,
    is_prefill: bool,
    global_num_splits: int = 16,
    compute_greedy: bool = True,
    compute_topk: bool = True,
    return_logits_loc: bool = False,
    logits_mode: str = "all",
    compute_taps: bool = True,
    update_conv_slots: bool = True,
    update_swa_slots: bool = True,
    valid_tok_mask: jax.Array | None = None,
    n_valid_tokens: jax.Array | None = None,
    shared_prefix_pages: int | jax.Array = 0,
    ici_wire_mode: str = "bf16",
    quest_top_k_pages: int | None = None,
    quest_min_context_tokens: int = 0,
    vision_embd: jax.Array | None = None,
    collect_moe_calib: bool = False,
):
    """Per-chip 48-layer forward core used inside `shard_map` (both standalone and fused DSpark)."""
    if logits_mode not in ("all", "last", "none"):
        raise ValueError(f"Unsupported logits_mode={logits_mode!r}")
    rank = jax.lax.axis_index("tp")
    bsz, q_len = tok_ids.shape
    n_tok = bsz * q_len
    # Real 4-chip TPU v5p-8 sweep (M=1..2048): single native bf16 psum beats c2/c4 & fp8 wire at all M!
    o_psum_chunks = 1

    def _psum_tp(arr: jax.Array) -> jax.Array:
        if ici_wire_mode == "bf16" or (ici_wire_mode == "auto" and n_tok < 32):
            return jax.lax.psum(arr, axis_name="tp")
        return ici_lowbit_psum_v3(arr, axis_name="tp", mode=ici_wire_mode)

    # 1. Vocab-sharded Token Embedding + RMSNorm (bypassed where `tok_ids < 0` when `vision_embd` provided)
    cur_raw = _embed_tokens_with_optional_vision(
        tok_ids,
        token_embd,
        token_embd_norm,
        v_start=rank * v_loc,
        v_loc=v_loc,
        psum_fn=lambda arr: jax.lax.psum(arr, axis_name="tp"),
        vision_embd=vision_embd,
    )  # (B, Q, D)

    # For B=1, Q=1 decode on TPU: keep `cur` natively 8-row-aligned (`(8, D)`, row 0 = live token,
    # rows 1..7 = 0) and `blocks_normed` compact 8-sublane `(8, D)` (`72 KiB` vs `576 KiB` = 8x less HBM!)
    # so all 97 `AttnRes` calls run in ONE vectorized 8-sublane pass and `w8a8_dense` / `MoE` have 0 pad!
    pad_m1_to_8 = (bsz == 1) and (q_len == 1) and (not is_prefill) and (jax.default_backend() == "tpu")
    if pad_m1_to_8:
        cur = jnp.pad(cur_raw.reshape(1, HIDDEN_SIZE), ((0, 7), (0, 0)))
        blocks_normed = jnp.zeros((8, HIDDEN_SIZE), dtype=jnp.bfloat16)
    else:
        cur = cur_raw
        blocks_normed = jnp.zeros((8, bsz, q_len, HIDDEN_SIZE), dtype=jnp.bfloat16)
    taps = (
        jnp.zeros((8, bsz, q_len, HIDDEN_SIZE), dtype=jnp.bfloat16)
        if compute_taps
        else jnp.zeros((1,), dtype=jnp.bfloat16)
    )

    # Strictly READ-ONLY prior SWA ring_pos (ring_pos < q_pos_min); current tokens are passed via k_new/v_new!
    swa_ring_pos_ro = slots.swa_ring_pos  # (slot_table_size, 1024)
    cur_ring_pos = swa_ring_pos_ro[slot_ids]  # (B, 1024)

    # Hoist SWA ring validity mask ONCE across all 40 SWA layers for B=1, Q=1!
    # When `swa_w.rel_bias_rev_t` `(40, 16, 1024)` is present, `swa_ring_m1_pallas_v3` rolls in VMEM
    # via hardware `pltpu.roll`, eliminating the `60 MiB/step` hoisted `_rbw_2x` HBM copy!
    swa_rev_t_all = getattr(swa_w, "rel_bias_rev_t", None)
    if pad_m1_to_8 and swa_w.rel_bias.shape[1] == SWA_RING_SIZE:
        _rp0 = cur_ring_pos[0]
        _qp0 = q_positions[0, 0]
        _sdist = _qp0 - _rp0
        _svalid = (_rp0 >= 0) & (_rp0 < _qp0) & (_sdist >= 0) & (_sdist < SLIDING_WINDOW_SIZE)
        swa_valid_f32_hoisted: jax.Array | None = jnp.broadcast_to(
            _svalid.astype(jnp.float32)[None, :], (8, SWA_RING_SIZE)
        )
        if swa_rev_t_all is None:
            _rbw_rev = swa_w.rel_bias.astype(jnp.bfloat16)[:, ::-1, :]
            _rbw_2x = jnp.concatenate([_rbw_rev, _rbw_rev], axis=1)
            _swa_off = (SWA_RING_SIZE - 1 - (_qp0 % SWA_RING_SIZE)) % SWA_RING_SIZE
            swa_rbw_aligned_all: jax.Array | None = jax.lax.dynamic_slice(
                _rbw_2x, (0, _swa_off, 0), (swa_w.rel_bias.shape[0], SWA_RING_SIZE, D_REL)
            )
        else:
            swa_rbw_aligned_all = None
    else:
        swa_valid_f32_hoisted = None
        swa_rbw_aligned_all = None

    # Keep compact new-token conv windows `(B, Q, C)` only when Q > 1 on decode/verify (DSpark rollback);
    # Otherwise yield only the 3-step trailing state `(B, 3, C)`!
    save_conv_win = (not is_prefill) and (q_len > 1)

    # Keep large KV pools & conv state tables READ-ONLY inside `lax.scan`!
    g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro = gkv.k_pages, gkv.v_pages, gkv.k_scales, gkv.v_scales
    g_vm_ro = gkv.v_means_rot
    is_k8v4_for = g_vm_ro is not None
    has_hybrid_near = gkv.near_k_ring is not None
    g_nkr_ro = gkv.near_k_ring
    g_nvr_ro = gkv.near_v_ring
    g_nks_ro = gkv.near_k_sc
    g_nvs_ro = gkv.near_v_sc
    g_nrp_ro = gkv.near_ring_pos
    swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro = (
        slots.swa_k_ring, slots.swa_v_ring, slots.swa_k_sc, slots.swa_v_sc,
    )
    ck_ro, cv_ro, cap_ro, cfp_ro = (
        slots.conv_k, slots.conv_v, slots.conv_attn_post, slots.conv_ffn_post,
    )
    # Hoist all 48 layers' ShortConv slot slices ONCE before the loop (4 slices instead of 192 gathers!)
    ck_b = ck_ro[:, slot_ids]    # (48, B, 3, 256)
    cv_b = cv_ro[:, slot_ids]    # (48, B, 3, 256)
    cap_b = cap_ro[:, slot_ids]  # (48, B, 3, c_post)
    cfp_b = cfp_ro[:, slot_ids]  # (48, B, 3, c_post)
    c_post = int(cap_ro.shape[-1])
    post_conv_is_sharded = c_post < HIDDEN_SIZE
    tp_post = HIDDEN_SIZE // c_post
    tok_mask_2d = (
        jnp.broadcast_to(valid_batch[:, None], (bsz, q_len))
        if valid_tok_mask is None
        else (valid_batch[:, None] & valid_tok_mask.astype(jnp.bool_))
    )
    if pad_m1_to_8:
        v0_m1 = valid_batch[0] & (
            valid_tok_mask[0, 0].astype(jnp.bool_) if valid_tok_mask is not None else jnp.bool_(True)
        )
        valid_tok_8_hoisted: jax.Array | None = jnp.pad(v0_m1[None], ((0, 7),), constant_values=False)
        row0_mask_8_f32: jax.Array | None = (jnp.arange(8, dtype=jnp.int32) == 0).astype(jnp.float32)[:, None]
    else:
        v0_m1 = None
        valid_tok_8_hoisted = None
        row0_mask_8_f32 = None

    n_swa_layers_init = int(swa_w.w_qkvgr_i8.shape[0])
    is_tpu_exec = bool(
        (jax.default_backend() == "tpu")
        or _has_abstract_tpu_mesh()
        or (_is_tpu_interpret_active() and jax.sharding.get_abstract_mesh().empty)
    )
    if (
        swa_rev_t_all is None
        and swa_w.rel_bias.ndim == 3
        and tuple(swa_w.rel_bias.shape[1:]) == (SLIDING_WINDOW_SIZE, D_REL)
    ):
        swa_rev_t_all = jnp.swapaxes(swa_w.rel_bias.astype(jnp.bfloat16)[:, ::-1, :], 1, 2)
    swa_kv_conv_ok = bool(
        swa_w.k_conv.ndim == 3
        and swa_w.v_conv.ndim == 3
        and tuple(swa_w.k_conv.shape[1:]) in ((8, 256), (256, 4))
        and tuple(swa_w.v_conv.shape[1:]) in ((8, 256), (256, 4))
    )
    use_fused_swa_m1 = bool(
        pad_m1_to_8
        and (swa_w.w_qkvgr_i8.shape[-1] == SWA_QKVGRS_PADDED_COLS)
        and (swa_kr_ro.shape[-2] == SLIDING_WINDOW_SIZE)
        and (swa_w.rel_bias.shape[1] == SLIDING_WINDOW_SIZE)
        and (swa_rev_t_all is not None)
        and (swa_w.k_conv.ndim == 3 and swa_w.k_conv.shape[-2] == 8 and swa_w.k_conv.shape[-1] == 256)
        and (swa_w.v_conv.ndim == 3 and swa_w.v_conv.shape[-2] == 8 and swa_w.v_conv.shape[-1] == 256)
        and (swa_valid_f32_hoisted is not None)
    )
    use_fused_swa_q8 = bool(
        (not pad_m1_to_8)
        and (not is_prefill)
        and (2 <= q_len <= 8)
        and save_conv_win
        and is_tpu_exec
        and (swa_w.w_qkvgr_i8.shape[-1] == SWA_QKVGRS_PADDED_COLS)
        and (swa_kr_ro.shape[-2] == SLIDING_WINDOW_SIZE)
        and (swa_w.rel_bias.shape[1] == SLIDING_WINDOW_SIZE)
        and (swa_rev_t_all is not None)
        and swa_kv_conv_ok
    )
    if use_fused_swa_m1:
        ck_b_8: jax.Array | None = jnp.pad(ck_b[:, 0], ((0, 0), (0, 5), (0, 0)))
        cv_b_8: jax.Array | None = jnp.pad(cv_b[:, 0], ((0, 0), (0, 5), (0, 0)))
        swa_q_clip_8: jax.Array | None = jnp.pad(
            swa_w.q_clip.reshape(n_swa_layers_init, 2, 6, HEAD_DIM), ((0, 0), (0, 0), (0, 2), (0, 0))
        )
        swa_rel_clip_8: jax.Array | None = jnp.pad(
            swa_w.rel_clip.reshape(n_swa_layers_init, 2, 6, D_REL), ((0, 0), (0, 0), (0, 2), (0, 128 - D_REL))
        )
        swa_ks_slot_8: jax.Array | None = jnp.broadcast_to(
            swa_ks_ro[:, slot_ids[0], :, None, :], (n_swa_layers_init, 2, 8, SWA_RING_SIZE)
        )
        swa_vs_slot_8: jax.Array | None = jnp.broadcast_to(
            swa_vs_ro[:, slot_ids[0], :, None, :], (n_swa_layers_init, 2, 8, SWA_RING_SIZE)
        )
        swa_valid_8_bf16: jax.Array | None = None
        swa_qp0_mod_w: jax.Array | None = None
    elif use_fused_swa_q8:
        ck_b_8 = jnp.pad(ck_b, ((0, 0), (0, 0), (0, 5), (0, 0)))
        cv_b_8 = jnp.pad(cv_b, ((0, 0), (0, 0), (0, 5), (0, 0)))
        swa_q_clip_8 = jnp.pad(
            swa_w.q_clip.reshape(n_swa_layers_init, 2, 6, HEAD_DIM), ((0, 0), (0, 0), (0, 2), (0, 0))
        )
        swa_rel_clip_8 = jnp.pad(
            swa_w.rel_clip.reshape(n_swa_layers_init, 2, 6, D_REL), ((0, 0), (0, 0), (0, 2), (0, 128 - D_REL))
        )
        swa_ks_slot_8 = jnp.broadcast_to(
            swa_ks_ro[:, slot_ids, :, None, :], (n_swa_layers_init, bsz, 2, 8, SWA_RING_SIZE)
        )
        swa_vs_slot_8 = jnp.broadcast_to(
            swa_vs_ro[:, slot_ids, :, None, :], (n_swa_layers_init, bsz, 2, 8, SWA_RING_SIZE)
        )
        swa_valid_8_bf16, swa_qp0_mod_w = build_swa_q8_ring_mask_v3(
            cur_ring_pos, q_positions, sliding_window=SLIDING_WINDOW_SIZE
        )
        if q_len < 8:
            q_row_valid = (jnp.arange(8, dtype=jnp.int32) < q_len)[None, :, None]
            swa_valid_8_bf16 = jnp.where(
                valid_batch[:, None, None] & q_row_valid,
                swa_valid_8_bf16,
                jnp.bfloat16(0.0),
            )
        else:
            swa_valid_8_bf16 = jnp.where(
                valid_batch[:, None, None],
                swa_valid_8_bf16,
                jnp.bfloat16(0.0),
            )
    else:
        ck_b_8 = cv_b_8 = swa_q_clip_8 = swa_rel_clip_8 = swa_ks_slot_8 = swa_vs_slot_8 = None
        swa_valid_8_bf16 = swa_qp0_mod_w = None

    use_fused_post_conv_m1 = bool(
        pad_m1_to_8
        and (not post_conv_is_sharded)
        and isinstance(moe_w, (W4A8TP4ExpertWeights, MixedW3W4TP4ExpertWeights))
        and (swa_w.attn_post_conv.ndim == 3 and swa_w.attn_post_conv.shape[-2] == 8 and swa_w.attn_post_conv.shape[-1] == HIDDEN_SIZE)
        and (swa_w.ffn_post_conv.ndim == 3 and swa_w.ffn_post_conv.shape[-2] == 8 and swa_w.ffn_post_conv.shape[-1] == HIDDEN_SIZE)
        and (glob_w.attn_post_conv.ndim == 3 and glob_w.attn_post_conv.shape[-2] == 8 and glob_w.attn_post_conv.shape[-1] == HIDDEN_SIZE)
        and (glob_w.ffn_post_conv.ndim == 3 and glob_w.ffn_post_conv.shape[-2] == 8 and glob_w.ffn_post_conv.shape[-1] == HIDDEN_SIZE)
    )
    use_fused_post_conv_q8 = bool(
        (not pad_m1_to_8)
        and (not is_prefill)
        and (2 <= q_len <= 8)
        and save_conv_win
        and (not post_conv_is_sharded)
        and is_tpu_exec
        and (swa_w.attn_post_conv.ndim == 3 and tuple(swa_w.attn_post_conv.shape[-2:]) in ((8, HIDDEN_SIZE), (HIDDEN_SIZE, 4)))
        and (swa_w.ffn_post_conv.ndim == 3 and tuple(swa_w.ffn_post_conv.shape[-2:]) in ((8, HIDDEN_SIZE), (HIDDEN_SIZE, 4)))
        and (glob_w.attn_post_conv.ndim == 3 and tuple(glob_w.attn_post_conv.shape[-2:]) in ((8, HIDDEN_SIZE), (HIDDEN_SIZE, 4)))
        and (glob_w.ffn_post_conv.ndim == 3 and tuple(glob_w.ffn_post_conv.shape[-2:]) in ((8, HIDDEN_SIZE), (HIDDEN_SIZE, 4)))
    )
    if use_fused_post_conv_m1:
        cap_b_8: jax.Array | None = jnp.pad(cap_b[:, 0], ((0, 0), (0, 5), (0, 0)))
        cfp_b_8: jax.Array | None = jnp.pad(cfp_b[:, 0], ((0, 0), (0, 5), (0, 0)))
        swa_ap_w8: jax.Array | None = swa_w.attn_post_conv
        swa_fp_w8: jax.Array | None = swa_w.ffn_post_conv
        glob_ap_w8: jax.Array | None = glob_w.attn_post_conv
        glob_fp_w8: jax.Array | None = glob_w.ffn_post_conv
    elif use_fused_post_conv_q8:
        cap_b_8 = jnp.pad(cap_b, ((0, 0), (0, 0), (0, 5), (0, 0)))
        cfp_b_8 = jnp.pad(cfp_b, ((0, 0), (0, 0), (0, 5), (0, 0)))

        def _norm_pconv_8d(w_pc: jax.Array) -> jax.Array:
            if w_pc.shape[-2] == 8:
                return w_pc
            return jnp.pad(jnp.swapaxes(w_pc.astype(jnp.float32), 1, 2), ((0, 0), (0, 4), (0, 0)))

        swa_ap_w8 = _norm_pconv_8d(swa_w.attn_post_conv)
        swa_fp_w8 = _norm_pconv_8d(swa_w.ffn_post_conv)
        glob_ap_w8 = _norm_pconv_8d(glob_w.attn_post_conv)
        glob_fp_w8 = _norm_pconv_8d(glob_w.ffn_post_conv)
    else:
        cap_b_8 = cfp_b_8 = swa_ap_w8 = swa_fp_w8 = glob_ap_w8 = glob_fp_w8 = None

    def _conv_out(win):
        if save_conv_win:
            return extract_verify_conv_new_tokens_v3(win)
        if n_valid_tokens is not None:
            return extract_trailing_conv_state(win, n_valid_tokens)
        return win[:, q_len : q_len + 3, :]

    # Helper: shared MoE + post-conv + residual add for layer `il` (read-only on hoisted `cfp_b`)
    def _run_moe_ffn(
        cur_in, blocks_n, n_blks, il, ffn_res_q, ffn_norm_w, router_w_stack, router_b_stack, router_l_idx, ffn_pconv_stack,
        router_w_sc_stack=None,
    ):
        res_ffn = cur_in
        x_ffn = attn_res_mix_norm_v3(
            blocks_n, n_blks, cur_in, ffn_res_q, ffn_norm_w,
            eps=RMS_NORM_EPS, squeeze_single=True,
        )  # (8, D) if pad_m1_to_8 else (B, Q, D), 0 B temp!
        # Zero padded batch slots and padded/trimmed tokens before MoE so they activate 0 expert tiles
        if pad_m1_to_8:
            assert v0_m1 is not None and valid_tok_8_hoisted is not None and row0_mask_8_f32 is not None
            x_ffn_8: jax.Array | None = jnp.where(v0_m1, x_ffn, jnp.bfloat16(0.0))
            x_flat = x_ffn_8[0:1]
            # Fused VMEM Pallas Router (`x @ router_w + sigmoid + bias + 8-pass top-k + norm`, kills 384x iota_reduce!)
            _rw_sc_kw = {"router_w_sc": router_w_sc_stack} if router_w_sc_stack is not None else {}
            topk_ids_8, topk_w_8 = router_matmul_sigmoid_topk_pallas_v3(
                x_ffn_8,
                router_w_stack,
                router_b_stack,
                valid_tok=valid_tok_8_hoisted,
                layer_idx=jnp.int32(router_l_idx),
                topk=NUM_EXPERTS_PER_TOK,
                route_scale=route_scale,
                invalid_expert_id=-1,
                **_rw_sc_kw,
            )
            topk_ids, topk_w = topk_ids_8[0:1], topk_w_8[0:1]
        else:
            x_ffn_8 = None
            x_ffn_masked, valid_tok_moe = mask_padded_moe_tokens(x_ffn, valid_batch, valid_tok_mask)
            x_flat = x_ffn_masked.reshape(n_tok, HIDDEN_SIZE)
            if n_tok <= 256 and jax.default_backend() == "tpu":
                _rw_sc_kw = {"router_w_sc": router_w_sc_stack} if router_w_sc_stack is not None else {}
                topk_ids, topk_w = router_matmul_sigmoid_topk_pallas_v3(
                    x_flat,
                    router_w_stack,
                    router_b_stack,
                    valid_tok=valid_tok_moe,
                    layer_idx=jnp.int32(router_l_idx),
                    topk=NUM_EXPERTS_PER_TOK,
                    route_scale=route_scale,
                    invalid_expert_id=-1,
                    **_rw_sc_kw,
                )
            else:
                # Large-T (`T > 256`): XLA matmul reads `router_w` once (native INT8xINT8->INT32 when quantized) + sort-free top-8!
                if router_w_stack.dtype == jnp.int8 and router_w_sc_stack is not None:
                    xf = x_flat.astype(jnp.float32)
                    xam = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
                    xsc = jnp.where(xam > 0.0, xam * jnp.float32(1.0 / 127.0), jnp.float32(0.0))
                    xinv = jnp.where(xsc > 0.0, jnp.float32(1.0) / jnp.maximum(xsc, jnp.float32(1e-12)), jnp.float32(0.0))
                    xi8 = jnp.clip(jnp.rint(xf * xinv), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
                    acc_i32 = jax.lax.dot_general(
                        xi8,
                        router_w_stack[router_l_idx],
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.int32,
                    )
                    r_logits = acc_i32.astype(jnp.float32) * (xsc * router_w_sc_stack[router_l_idx].astype(jnp.float32)[None, :])
                else:
                    r_logits = jnp.dot(
                        x_flat.astype(jnp.bfloat16),
                        router_w_stack[router_l_idx].astype(jnp.bfloat16),
                        preferred_element_type=jnp.float32,
                    )  # (T, E_total) f32
                topk_ids, topk_w = router_sigmoid_topk_v3(
                    r_logits,
                    router_b_stack[router_l_idx],
                    valid_tok=valid_tok_moe,
                    topk=NUM_EXPERTS_PER_TOK,
                    route_scale=route_scale,
                    invalid_expert_id=-1,
                )

        if post_conv_is_sharded:
            moe_axis = None
        else:
            moe_axis = "tp" if (ici_wire_mode == "bf16" or (ici_wire_mode == "auto" and n_tok < 32)) else None
        if isinstance(moe_w, MixedW3W4TP4ExpertWeights):
            moe_raw = moe_tp4_mixed_w3w4_stacked_forward(
                x_flat, topk_ids, topk_w, moe_w,
                layer_idx=jnp.int32(il),
                group_size_w4=group_size,
                max_tiles=moe_max_tiles,
                axis_name=moe_axis,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                x_padded8=x_ffn_8,
                return_padded8=use_fused_post_conv_m1,
            )
        elif isinstance(moe_w, W4A8TP4ExpertWeights):
            moe_raw = moe_tp4_w4a8_forward(
                x_flat, topk_ids, topk_w, moe_w,
                layer_idx=jnp.int32(il),
                group_size=group_size,
                max_tiles=moe_max_tiles,
                axis_name=moe_axis,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                x_padded8=x_ffn_8,
                return_padded8=use_fused_post_conv_m1,
            )
        else:
            moe_raw = moe_ep4_w4a8_forward(
                x_flat, topk_ids, topk_w, moe_w,
                chip_rank=rank,
                layer_idx=jnp.int32(il),
                group_size=group_size,
                max_tiles=moe_max_tiles,
                axis_name=moe_axis,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                # Real v5p-8 sweep: fused FFN wins at n_tok==1 (B=1 plain), while split_q2(bk=2304,bn=2304)
                # beats fused FFN by -3.93 ms at B=1 verify-8 (n_tok=8) and -7.22 ms at B=2 verify-8 (n_tok=16)!
                prefer_fused_ffn=(n_tok == 1),
            )

        if collect_moe_calib:
            e_tot_cal = int(router_b_stack.shape[-1])
            safe_ids_cal = jnp.where(
                (topk_ids >= 0) & (topk_ids < e_tot_cal),
                topk_ids,
                jnp.int32(e_tot_cal),
            ).reshape(-1)
            rc_cal = jnp.bincount(safe_ids_cal, length=e_tot_cal + 1)[:e_tot_cal].astype(jnp.int32)
            # Collect shard-local down-projection intermediate Gram (I_loc, I_loc) per chip (#19).
            if isinstance(moe_w, W4A8TP4ExpertWeights):
                from models.inkling2_small.kernels.moe_mixed_w3w4 import _unpack_tp4_gu_cols_ref
                from models.inkling2_small.kernels.moe_w4a8 import situ_activation

                i_loc_cal = int(moe_w.w_dn_i4.shape[2])
                n_gu_cal = 2 * i_loc_cal
                n_g_gu_cal = HIDDEN_SIZE // group_size
                k_top_cal = int(topk_ids.shape[1])
                n_sub_cal = min(n_tok, 64)
                sub_idx = jnp.linspace(0, max(n_tok - 1, 0), n_sub_cal).astype(jnp.int32)
                x_sub = x_flat[sub_idx].astype(jnp.float32)  # (n_sub, K)
                ids_sub = topk_ids[sub_idx]                   # (n_sub, k_top)

                def _accum_mid_gram(h_acc, step_i):
                    ids_t = ids_sub[step_i]
                    v_t = (ids_t >= 0) & (ids_t < e_tot_cal)
                    safe_t = jnp.clip(ids_t, 0, e_tot_cal - 1)
                    w_e = moe_w.w_gu_i4[il, safe_t].astype(jnp.float32).reshape(
                        k_top_cal, n_g_gu_cal, group_size, n_gu_cal
                    )
                    s_e = moe_w.w_gu_sc[il, safe_t, :n_g_gu_cal, :].astype(jnp.float32)
                    xg_t = x_sub[step_i].reshape(n_g_gu_cal, group_size)
                    gu_e = jnp.sum(jnp.einsum("gk,egkn->egn", xg_t, w_e) * s_e, axis=1)
                    g_e, u_e = _unpack_tp4_gu_cols_ref(gu_e, i_loc_cal)
                    mid_e = situ_activation(
                        g_e, u_e, beta=situ_beta, linear_beta=situ_linear_beta
                    ).astype(jnp.float32)
                    mid_e = jnp.where(v_t[:, None], mid_e, jnp.float32(0.0))
                    h_acc = h_acc + jnp.einsum("ei,ej->ij", mid_e, mid_e)
                    return h_acc, None

                h_mid_cal, _ = jax.lax.scan(
                    _accum_mid_gram,
                    jnp.zeros((i_loc_cal, i_loc_cal), dtype=jnp.float32),
                    jnp.arange(n_sub_cal, dtype=jnp.int32),
                )
            else:
                h_mid_cal = jnp.zeros((1, 1), dtype=jnp.float32)
            calib_pkt = (x_flat.astype(jnp.bfloat16), rc_cal, h_mid_cal)
        else:
            calib_pkt = None

        if use_fused_post_conv_m1:
            assert cfp_b_8 is not None
            if moe_axis is None:
                moe_raw = _psum_tp(moe_raw)
            cur_next, fp_win_8 = post_conv_res_m1_pallas_v3(
                res_ffn,
                moe_raw,
                cfp_b_8,
                ffn_pconv_stack,
                layer_idx=jnp.int32(il),
                w_idx=jnp.int32(router_l_idx),
                add_residual=True,
            )
            return cur_next, fp_win_8[0:3][None, :, :], calib_pkt

        if use_fused_post_conv_q8:
            assert cfp_b_8 is not None
            if moe_axis is None:
                moe_raw = _psum_tp(moe_raw)
            moe_out = moe_raw.reshape(bsz, q_len, HIDDEN_SIZE).astype(jnp.bfloat16)
            ffn_pconv_8 = (
                ffn_pconv_stack
                if ffn_pconv_stack.shape[-2] == 8
                else jnp.pad(jnp.swapaxes(ffn_pconv_stack.astype(jnp.float32), 1, 2), ((0, 0), (0, 4), (0, 0)))
            )
            cur_next = post_conv_res_q8_pallas_v3(
                res_ffn,
                moe_out,
                cfp_b_8,
                ffn_pconv_8,
                layer_idx=jnp.int32(il),
                w_idx=jnp.int32(router_l_idx),
                add_residual=True,
                return_past_out=False,
            )
            return cur_next, moe_out, calib_pkt

        ffn_pconv_w = ffn_pconv_stack[router_l_idx]
        past_fp = cfp_b[il]  # (B, 3, c_post) hoisted before loop!
        if post_conv_is_sharded:
            ffn_out, fp_win = psum_scatter_depthwise_conv_allgather_v3(
                moe_raw.reshape(bsz, q_len, HIDDEN_SIZE),
                past_fp,
                ffn_pconv_w,
                axis_name="tp",
                tp_size=tp_post,
            )
        else:
            if moe_axis is None:
                moe_raw = _psum_tp(moe_raw)
            moe_out = moe_raw.reshape(bsz, q_len, HIDDEN_SIZE)
            ffn_out, fp_win = _short_conv_1d(moe_out, past_fp, ffn_pconv_w, None)
        if pad_m1_to_8:
            assert row0_mask_8_f32 is not None
            cur_next = (
                (res_ffn.astype(jnp.float32) + ffn_out.reshape(1, HIDDEN_SIZE).astype(jnp.float32))
                * row0_mask_8_f32
            ).astype(jnp.bfloat16)
        else:
            cur_next = (res_ffn.astype(jnp.float32) + ffn_out.astype(jnp.float32)).astype(jnp.bfloat16)
        return cur_next, _conv_out(fp_win), calib_pkt

    # ---- SWA layer body (runs 5 times per AttnRes block; tiny carry!) ----
    def _swa_layer(carry, sub_idx):
        cur_x, blocks_n, n_blks, blk_idx = carry
        swa_i = blk_idx * 5 + sub_idx
        il = blk_idx * 6 + sub_idx
        res = cur_x

        # Single-pass VMEM AttnRes #1 + RMSNorm (static False on layer 0 -> 0 blocks DMA; static True on 1..39!)
        has_ar_arg = (
            (swa_i > 0)
            if (isinstance(swa_i, int) and num_layers == NUM_LAYERS)
            else swa_w.has_attn_res[swa_i]
        )
        inp = attn_res_mix_norm_v3(
            blocks_n, n_blks, cur_x,
            swa_w.attn_res_query[swa_i],
            swa_w.attn_norm[swa_i],
            has_attn_res=has_ar_arg,
            eps=RMS_NORM_EPS,
            squeeze_single=True,
        )

        # Fused SWA Pallas W8A8 Mega-GEMM (fixes XLA 409 GB/s M=8..192 cliff; 0-pad at M=1 & M=8!)
        swa_i_arr = jnp.int32(swa_i)
        qkvgr_raw = w8a8_dense_pallas_v3(inp, swa_w.w_qkvgr_i8, swa_w.w_qkvgr_sc, layer_idx=swa_i_arr)

        if use_fused_swa_m1:
            # End-to-end Dual-TC VMEM-fused SWA prologue + ring attention + gating (`w_qkvgr -> w_o` with 0 XLA glue!)
            assert (
                ck_b_8 is not None and cv_b_8 is not None
                and swa_q_clip_8 is not None and swa_rel_clip_8 is not None
                and swa_rev_t_all is not None
                and swa_ks_slot_8 is not None and swa_vs_slot_8 is not None
                and swa_valid_f32_hoisted is not None
            )
            gated, kq_8, vq_8, kv_sc_8, k_win_8, v_win_8 = swa_fused_m1_pallas_v3(
                qkvgr_raw,
                ck_b_8,
                cv_b_8,
                swa_w.k_conv,
                swa_w.v_conv,
                swa_q_clip_8,
                swa_rel_clip_8,
                swa_rev_t_all,
                swa_kr_ro,
                swa_vr_ro,
                swa_ks_slot_8,
                swa_vs_slot_8,
                swa_valid_f32_hoisted,
                q_positions,
                swa_idx=swa_i_arr,
                layer_idx=jnp.int32(il),
                slot_id=slot_ids[0],
                qk_clip=qk_clip,
                rel_clip_thr=rel_clip_thr,
                rms_norm_eps=RMS_NORM_EPS,
            )
            kq_t = kq_8[:, 0:1, :][None, :, :, :]  # (1, 2, 1, 128) int8
            vq_t = vq_8[:, 0:1, :][None, :, :, :]  # (1, 2, 1, 128) int8
            ks_t = kv_sc_8[:, 0:1, 0][None, :, :]  # (1, 2, 1) bf16
            vs_t = kv_sc_8[:, 0:1, 1][None, :, :]  # (1, 2, 1) bf16
            k_conv_delta = k_win_8[0:3][None, :, :]  # (1, 3, 256) bf16
            v_conv_delta = v_win_8[0:3][None, :, :]  # (1, 3, 256) bf16
            o_loc_raw = w8a8_dense_pallas_v3(gated, swa_w.w_o_i8, swa_w.w_o_sc, layer_idx=swa_i_arr)  # (8, D)
            o_loc = o_loc_raw[0:1].reshape(1, 1, HIDDEN_SIZE) if (not use_fused_post_conv_m1) else o_loc_raw
        elif use_fused_swa_q8:
            # End-to-end Dual-TC VMEM-fused SWA Verify-8 (`w_qkvgr -> w_o` with 0 XLA prologue/gather glue!)
            assert (
                ck_b_8 is not None and cv_b_8 is not None
                and swa_q_clip_8 is not None and swa_rel_clip_8 is not None
                and swa_rev_t_all is not None
                and swa_ks_slot_8 is not None and swa_vs_slot_8 is not None
                and swa_valid_8_bf16 is not None and swa_qp0_mod_w is not None
            )
            gated, kq_t, vq_t, ks_t, vs_t = swa_fused_q8_pallas_v3(
                qkvgr_raw,
                ck_b_8,
                cv_b_8,
                swa_w.k_conv,
                swa_w.v_conv,
                swa_q_clip_8,
                swa_rel_clip_8,
                swa_rev_t_all,
                swa_kr_ro,
                swa_vr_ro,
                swa_ks_slot_8,
                swa_vs_slot_8,
                swa_valid_8_bf16,
                slot_ids,
                swa_qp0_mod_w,
                swa_idx=swa_i_arr,
                layer_idx=jnp.int32(il),
                qk_clip=qk_clip,
                rel_clip_thr=rel_clip_thr,
                rms_norm_eps=RMS_NORM_EPS,
                ks_indexed_by_slot=False,
            )
            k_conv_delta = qkvgr_raw[:, :, 3072:3328].astype(jnp.bfloat16)
            v_conv_delta = qkvgr_raw[:, :, 3328:3584].astype(jnp.bfloat16)
            o_loc = w8a8_dense_pallas_v3(gated, swa_w.w_o_i8, swa_w.w_o_sc, layer_idx=swa_i_arr)
        else:
            qkvgr = qkvgr_raw[0:1].reshape(1, 1, -1) if pad_m1_to_8 else qkvgr_raw
            if swa_w.w_qkvgr_i8.shape[-1] == SWA_QKVGRS_PADDED_COLS:
                q_p, g_p, k_p, v_p, r_p, sinks = split_swa_qkvgrs(qkvgr)
            else:
                q_p = qkvgr[..., 0:1536]
                g_p = qkvgr[..., 1536:3072]
                k_p = qkvgr[..., 3072:3328]
                v_p = qkvgr[..., 3328:3584]
                r_p = qkvgr[..., 3584:3776]
                inp_3d = inp[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else inp
                sinks = jnp.dot(inp_3d.astype(jnp.float32), swa_w.w_sink[swa_i].astype(jnp.float32)).astype(jnp.bfloat16)

            # K/V Static ShortConv (hoisted slot slices -> 0 per-layer gather_fusion!)
            past_k = ck_b[il]
            past_v = cv_b[il]
            k_c, k_win = _short_conv_1d(k_p, past_k, swa_w.k_conv[swa_i], None)
            v_c, v_win = _short_conv_1d(v_p, past_v, swa_w.v_conv[swa_i], None)
            k_conv_delta = _conv_out(k_win)
            v_conv_delta = _conv_out(v_win)

            # Q/K/R L2-clip & V gamma-free RMSNorm
            q_h = _l2_clip(q_p.reshape(bsz, q_len, 12, HEAD_DIM), swa_w.q_clip[swa_i], qk_clip)
            k_h = _l2_clip(k_c.reshape(bsz, q_len, 2, HEAD_DIM), None, qk_clip)
            v_h = _rms_norm(v_c.reshape(bsz, q_len, 2, HEAD_DIM), None, RMS_NORM_EPS)
            r_h = _l2_clip(r_p.reshape(bsz, q_len, 12, D_REL), swa_w.rel_clip[swa_i], rel_clip_thr)

            # Quantize K/V & pass strictly READ-ONLY 1024-slot prior ring + dequantized k_new/v_new!
            kq, ksc, vq, vsc = quantize_kv_tokens(k_h, v_h, dtype=jnp.int8)  # (B, Q, 2, 128), (B, Q, 2)
            k_new_q = kq.astype(jnp.bfloat16) * ksc.astype(jnp.bfloat16)[..., None]  # (B, Q, 2, 128) bf16
            v_new_q = vq.astype(jnp.bfloat16) * vsc.astype(jnp.bfloat16)[..., None]  # (B, Q, 2, 128) bf16
            kq_t = kq.transpose(0, 2, 1, 3)  # (B, 2, Q, 128)
            vq_t = vq.transpose(0, 2, 1, 3)
            ks_t = ksc.transpose(0, 2, 1)    # (B, 2, Q)
            vs_t = vsc.transpose(0, 2, 1)

            if pad_m1_to_8 and swa_kr_ro.shape[-2] == SLIDING_WINDOW_SIZE and swa_w.rel_bias.shape[1] == SLIDING_WINDOW_SIZE:
                gated = swa_ring_m1_pallas_v3(
                    q_h, r_h, sinks, swa_w.rel_bias[swa_i],
                    swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro, cur_ring_pos, q_positions,
                    k_new=k_new_q, v_new=v_new_q,
                    rbw_aligned=(swa_rbw_aligned_all[swa_i] if swa_rbw_aligned_all is not None else None),
                    valid_f32=swa_valid_f32_hoisted,
                    layer_idx=swa_i_arr,
                    slot_id=slot_ids[0],
                    rel_bias_rev_t=swa_rev_t_all,
                    gate=g_p,
                    return_padded8=True,
                )  # (8, 1536) bf16
                o_loc_raw = w8a8_dense_pallas_v3(gated, swa_w.w_o_i8, swa_w.w_o_sc, layer_idx=swa_i_arr)  # (8, D)
                o_loc = o_loc_raw[0:1].reshape(1, 1, HIDDEN_SIZE) if (not use_fused_post_conv_m1) else o_loc_raw
            else:
                kr_cur = swa_kr_ro[swa_i, slot_ids]  # (B, 2, 1024, 128) contiguous read-only HBM DMA!
                vr_cur = swa_vr_ro[swa_i, slot_ids]
                ks_cur = swa_ks_ro[swa_i, slot_ids]  # (B, 2, 1024)
                vs_cur = swa_vs_ro[swa_i, slot_ids]
                attn_out = swa_ring_attention_v3(
                    q_h, r_h, sinks, swa_w.rel_bias[swa_i],
                    kr_cur, vr_cur, ks_cur, vs_cur, cur_ring_pos, q_positions,
                    k_new=k_new_q, v_new=v_new_q,
                    rbw_aligned=(swa_rbw_aligned_all[swa_i] if swa_rbw_aligned_all is not None else None),
                    valid_f32=swa_valid_f32_hoisted,
                    ring_is_modulo=True,
                    gate=g_p,
                )  # (B, Q, 12, 128) — fused VMEM sigmoid(gate)!
                gated = attn_out.reshape(bsz, q_len, 1536)
                o_loc = w8a8_dense_pallas_v3(gated, swa_w.w_o_i8, swa_w.w_o_sc, layer_idx=swa_i_arr)

        is_static_sub = isinstance(sub_idx, int)
        if use_fused_post_conv_m1 and is_static_sub:
            assert cap_b_8 is not None
            o_sum_8 = _psum_tp(o_loc)
            if sub_idx == 0:
                res_norm_1 = _rms_norm(res[0:1], None, RMS_NORM_EPS)[0]
                blocks_n = blocks_n.at[blk_idx].set(res_norm_1)
                n_blks = n_blks + 1
            cur_after_attn, ap_win_8 = post_conv_res_m1_pallas_v3(
                res,
                o_sum_8,
                cap_b_8,
                swa_w.attn_post_conv,
                layer_idx=jnp.int32(il),
                w_idx=swa_i_arr,
                add_residual=(sub_idx != 0),
            )
            ap_conv_delta = ap_win_8[0:3][None, :, :]
        elif use_fused_post_conv_q8:
            assert cap_b_8 is not None and swa_ap_w8 is not None
            o_sum = _psum_tp(o_loc).astype(jnp.bfloat16)
            ap_conv_delta = o_sum
            if is_static_sub:
                if sub_idx == 0:
                    res_norm = _rms_norm(res, None, RMS_NORM_EPS)
                    blocks_n = blocks_n.at[blk_idx].set(res_norm)
                    n_blks = n_blks + 1
                cur_after_attn = post_conv_res_q8_pallas_v3(
                    res,
                    o_sum,
                    cap_b_8,
                    swa_ap_w8,
                    layer_idx=jnp.int32(il),
                    w_idx=swa_i_arr,
                    add_residual=(sub_idx != 0),
                    return_past_out=False,
                )
            else:
                is_block_start = (sub_idx == 0)
                res_norm = _rms_norm(res, None, RMS_NORM_EPS)
                blocks_n = jnp.where(is_block_start, blocks_n.at[blk_idx].set(res_norm), blocks_n)
                n_blks = jnp.where(is_block_start, n_blks + 1, n_blks)
                o_conv = post_conv_res_q8_pallas_v3(
                    res,
                    o_sum,
                    cap_b_8,
                    swa_ap_w8,
                    layer_idx=jnp.int32(il),
                    w_idx=swa_i_arr,
                    add_residual=False,
                    return_past_out=False,
                )
                cur_after_attn = jnp.where(
                    is_block_start,
                    o_conv,
                    (res.astype(jnp.float32) + o_conv.astype(jnp.float32)).astype(jnp.bfloat16),
                )
        else:
            past_ap = cap_b[il]
            if post_conv_is_sharded:
                o_conv, ap_win = psum_scatter_depthwise_conv_allgather_v3(
                    o_loc.reshape(bsz, q_len, HIDDEN_SIZE),
                    past_ap,
                    swa_w.attn_post_conv[swa_i],
                    axis_name="tp",
                    tp_size=tp_post,
                )
            else:
                o_loc_1 = o_loc[0:1].reshape(1, 1, HIDDEN_SIZE) if (pad_m1_to_8 and o_loc.ndim == 2) else o_loc
                o_sum = _psum_tp(o_loc_1)
                o_conv, ap_win = _short_conv_1d(o_sum, past_ap, swa_w.attn_post_conv[swa_i], None)
            ap_conv_delta = _conv_out(ap_win)

            # Exact 6-layer block commit (`inkling2.cpp` L908-915):
            # sub_idx == 0 <=> il % 6 == 0: commit `res` onto `blocks_n[blk_idx]` & start new stream!
            # When `sub_idx` is a static Python int (unrolled 5-iter loop), dead RMSNorms & copies are elided!
            if is_static_sub:
                if sub_idx == 0:
                    if pad_m1_to_8:
                        assert row0_mask_8_f32 is not None
                        res_norm_1 = _rms_norm(res[0:1], None, RMS_NORM_EPS)[0]
                        blocks_n = blocks_n.at[blk_idx].set(res_norm_1)
                        cur_after_attn = (o_conv.reshape(1, HIDDEN_SIZE).astype(jnp.float32) * row0_mask_8_f32).astype(jnp.bfloat16)
                    else:
                        res_norm = _rms_norm(res, None, RMS_NORM_EPS)
                        blocks_n = blocks_n.at[blk_idx].set(res_norm)
                        cur_after_attn = o_conv
                    n_blks = n_blks + 1
                else:
                    if pad_m1_to_8:
                        assert row0_mask_8_f32 is not None
                        cur_after_attn = (
                            (res.astype(jnp.float32) + o_conv.reshape(1, HIDDEN_SIZE).astype(jnp.float32))
                            * row0_mask_8_f32
                        ).astype(jnp.bfloat16)
                    else:
                        cur_after_attn = (res.astype(jnp.float32) + o_conv.astype(jnp.float32)).astype(jnp.bfloat16)
            else:
                is_block_start = (sub_idx == 0)
                if pad_m1_to_8:
                    assert row0_mask_8_f32 is not None
                    res_norm_1 = _rms_norm(res[0:1], None, RMS_NORM_EPS)[0]
                    blocks_n = jnp.where(is_block_start, blocks_n.at[blk_idx].set(res_norm_1), blocks_n)
                else:
                    res_norm = _rms_norm(res, None, RMS_NORM_EPS)
                    blocks_n = jnp.where(is_block_start, blocks_n.at[blk_idx].set(res_norm), blocks_n)
                n_blks = jnp.where(is_block_start, n_blks + 1, n_blks)
                if pad_m1_to_8:
                    assert row0_mask_8_f32 is not None
                    o_conv_f32 = o_conv.reshape(1, HIDDEN_SIZE).astype(jnp.float32)
                    after_f32 = jnp.where(is_block_start, o_conv_f32, res.astype(jnp.float32) + o_conv_f32)
                    cur_after_attn = (after_f32 * row0_mask_8_f32).astype(jnp.bfloat16)
                else:
                    cur_after_attn = jnp.where(
                        is_block_start,
                        o_conv,
                        (res.astype(jnp.float32) + o_conv.astype(jnp.float32)).astype(jnp.bfloat16),
                    )

        # MoE FFN
        cur_next, fp_out, swa_cal = _run_moe_ffn(
            cur_after_attn, blocks_n, n_blks, il,
            swa_w.ffn_res_query[swa_i], swa_w.ffn_norm[swa_i],
            swa_w.router_w, swa_w.router_bias, swa_i, swa_w.ffn_post_conv,
            router_w_sc_stack=getattr(swa_w, "router_w_sc", None),
        )

        swa_delta = (kq_t, vq_t, ks_t, vs_t, k_conv_delta, v_conv_delta, ap_conv_delta, fp_out, swa_cal)
        return (cur_next, blocks_n, n_blks, blk_idx), swa_delta

    unroll_plan = choose_v3_scan_unroll(is_prefill, bsz, q_len, num_blocks)

    # ---- Outer 8-block scan: 5 SWA layers + 1 Global layer per block (icache-safe unroll!) ----
    def _attn_res_block(carry, blk_idx):
        cur_x, blocks_n, n_blks, taps_arr = carry

        # 1. Run 5 SWA layers (sub_idx = 0..4): static Python loop when swa_unroll==5 elides 32 dead RMSNorms!
        if unroll_plan.swa_unroll >= 5:
            swa_carry = (cur_x, blocks_n, n_blks, blk_idx)
            swa_delta_list = []
            for _sub in range(5):
                swa_carry, _sd = _swa_layer(swa_carry, _sub)
                swa_delta_list.append(_sd)
            cur_x, blocks_n, n_blks, _ = swa_carry
            swa_deltas = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *swa_delta_list)
        else:
            (cur_x, blocks_n, n_blks, _), swa_deltas = jax.lax.scan(
                _swa_layer,
                (cur_x, blocks_n, n_blks, blk_idx),
                jnp.arange(5, dtype=jnp.int32),
                unroll=unroll_plan.swa_unroll,
            )

        # 2. Capture DSpark target tap at entry to Global layer il = blk_idx*6 + 5
        # Target layers are [5, 11, 17, 23, 29, 35, 41] => blk_idx in 0..6!
        if compute_taps:
            tap_val = cur_x[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else cur_x
            if isinstance(blk_idx, int):
                if blk_idx < 7:
                    taps_arr = taps_arr.at[blk_idx].set(tap_val)
            else:
                taps_arr = jnp.where(
                    blk_idx < 7,
                    taps_arr.at[blk_idx].set(tap_val),
                    taps_arr,
                )

        # 3. Global layer (il = blk_idx*6 + 5): Single-pass 3-query VMEM AttnRes + 3 norms (0 B temp!)
        il = blk_idx * 6 + 5
        blk_idx_arr = jnp.int32(blk_idx)
        res = cur_x
        inp_qkv = attn_res_mix_norm_v3(
            blocks_n, n_blks, cur_x,
            glob_w.attn_res_query[blk_idx],
            jnp.stack(
                [glob_w.attn_q_norm[blk_idx], glob_w.attn_k_norm[blk_idx], glob_w.attn_v_norm[blk_idx]],
                axis=0,
            ),
            eps=RMS_NORM_EPS,
        )  # (3, 8, D) if pad_m1_to_8 else (3, B, Q, D)
        inp_q, inp_k, inp_v = inp_qkv[0], inp_qkv[1], inp_qkv[2]

        # Fused Global Q-branch Pallas W8A8 Mega-GEMM (`3328` w/ packed w_sink -> 0 extra GEMMs)
        qgr_raw = w8a8_dense_pallas_v3(inp_q, glob_w.w_qgr_i8, glob_w.w_qgr_sc, layer_idx=blk_idx_arr)
        qgr = qgr_raw[0:1].reshape(1, 1, -1) if pad_m1_to_8 else qgr_raw
        if glob_w.w_qgr_i8.shape[-1] == GLOB_QGRS_PADDED_COLS:
            q_p, g_p, r_p, sinks = split_glob_qgrs(qgr)
        else:
            q_p = qgr[..., 0:1536]
            g_p = qgr[..., 1536:3072]
            r_p = qgr[..., 3072:3264]
            inp_q_3d = inp_q[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else inp_q
            sinks = jnp.dot(inp_q_3d.astype(jnp.float32), glob_w.w_sink[blk_idx].astype(jnp.float32)).astype(jnp.bfloat16)

        # Fused Global K/V Pallas W8A8 GEMMs (eliminates 16 stacked-weight XLA gathers & quant/dequant chains/step)
        k_raw_p = w8a8_dense_pallas_v3(inp_k, glob_w.w_k_i8, glob_w.w_k_sc, layer_idx=blk_idx_arr)
        v_raw_p = w8a8_dense_pallas_v3(inp_v, glob_w.w_v_i8, glob_w.w_v_sc, layer_idx=blk_idx_arr)
        k_raw = k_raw_p[0:1].reshape(1, 1, -1) if pad_m1_to_8 else k_raw_p
        v_raw = v_raw_p[0:1].reshape(1, 1, -1) if pad_m1_to_8 else v_raw_p
        if glob_w.w_k_i8.shape[-1] == GLOB_KV_DYN_PADDED_COLS:
            k_p, k_dyn = split_glob_kv_dyn(k_raw)
            v_p, v_dyn = split_glob_kv_dyn(v_raw)
        else:
            inp_k_3d = inp_k[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else inp_k
            inp_v_3d = inp_v[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else inp_v
            k_p, v_p = k_raw, v_raw
            k_dyn = jnp.dot(inp_k_3d.astype(jnp.float32), glob_w.k_conv_proj[blk_idx].astype(jnp.float32)).reshape(
                bsz, q_len, 2, SCONV_KERNEL_SIZE
            )
            v_dyn = jnp.dot(inp_v_3d.astype(jnp.float32), glob_w.v_conv_proj[blk_idx].astype(jnp.float32)).reshape(
                bsz, q_len, 2, SCONV_KERNEL_SIZE
            )

        past_k = ck_b[il]
        past_v = cv_b[il]
        k_c, k_win = _short_conv_1d(k_p, past_k, glob_w.k_conv[blk_idx], k_dyn)
        v_c, v_win = _short_conv_1d(v_p, past_v, glob_w.v_conv[blk_idx], v_dyn)

        q_h = _l2_clip(q_p.reshape(bsz, q_len, 12, HEAD_DIM), glob_w.q_clip[blk_idx], qk_clip)
        k_h = _l2_clip(k_c.reshape(bsz, q_len, 2, HEAD_DIM), None, qk_clip)
        v_h = _rms_norm(v_c.reshape(bsz, q_len, 2, HEAD_DIM), None, RMS_NORM_EPS)
        r_h = _l2_clip(r_p.reshape(bsz, q_len, 12, D_REL), glob_w.rel_clip[blk_idx], rel_clip_thr)

        # Global log-scaling `tau`: 1 + alpha * log(max(1, (pos + 1) / floor))
        tau = 1.0 + log_scale_alpha * jnp.log(
            jnp.maximum((q_positions.astype(jnp.float32) + 1.0) / float(log_scale_floor), 1.0)
        )
        q_h = (q_h.astype(jnp.float32) * tau[:, :, None, None]).astype(jnp.bfloat16)
        r_h = (r_h.astype(jnp.float32) * tau[:, :, None, None]).astype(jnp.bfloat16)

        # Global KV quantization:
        #   - `hybrid_int4`: Near 2048-token unrotated INT8 ring + Far FWHT-INT4 (K & V + 5-pt MSE clip search)!
        #   - `k8v4_for`: Exact unrotated INT8 K + Frame-of-Reference (FoR) + H_128 FWHT-INT4 V!
        #   - `int4`: FWHT-rotated (q_h, k_h) + INT4 paged pool.
        #   - `int8`: lossless symmetric INT8 paged pool.
        if has_hybrid_near:
            assert (
                g_nkr_ro is not None
                and g_nvr_ro is not None
                and g_nks_ro is not None
                and g_nvs_ro is not None
                and g_nrp_ro is not None
            )
            q_for_far = fwht_rotate_128(q_h)
            gkq, gvq, gksc, gvsc = quantize_kv_fwht_native_int4_v3(
                k_h.reshape(n_tok, 2, HEAD_DIM),
                v_h.reshape(n_tok, 2, HEAD_DIM),
                rotate_k=True,
                rotate_v=True,
                mse_clip_search=True,
            )
            nkq, nksc, nvq, nvsc = quantize_kv_tokens(k_h, v_h, dtype=jnp.int8)
            k_new_q = nkq.astype(jnp.bfloat16) * nksc.astype(jnp.bfloat16)[..., None]
            v_new_q = nvq.astype(jnp.bfloat16) * nvsc.astype(jnp.bfloat16)[..., None]
            nkq_t = nkq.transpose(0, 2, 1, 3)  # (B, 2, Q, 128) int8
            nvq_t = nvq.transpose(0, 2, 1, 3)
            nks_t = nksc.transpose(0, 2, 1)    # (B, 2, Q) bf16
            nvs_t = nvsc.transpose(0, 2, 1)
            gvm_upd = jnp.zeros((1,), dtype=jnp.bfloat16)
        elif is_k8v4_for:
            assert g_vm_ro is not None
            q_for_far = q_h
            v_rot_f32 = fwht_rotate_128(v_h, dtype=jnp.float32)
            vm_tok, gvm_upd = _compute_k8v4_for_segment_means(
                g_vm_ro[blk_idx],
                v_h,
                write_phys_pages,
                write_page_offs,
                q_positions,
                block_tables,
                tok_mask_2d,
                v_rot_precomputed=v_rot_f32,
                fast_decode_cond=(not is_prefill),
            )
            gkq, gksc, gvq, gvsc, _ = quantize_kv_k8v4_for_v3(
                k_h.reshape(n_tok, 2, HEAD_DIM),
                v_h.reshape(n_tok, 2, HEAD_DIM),
                v_mean_rot=vm_tok.reshape(n_tok, 2, HEAD_DIM),
                compute_page_mean=False,
                mse_clip_search=True,
                v_rot_precomputed=v_rot_f32.reshape(n_tok, 2, HEAD_DIM),
            )
            k_new_q = (gkq.astype(jnp.bfloat16) * gksc.astype(jnp.bfloat16)[..., None]).reshape(
                bsz, q_len, 2, HEAD_DIM
            )
            if is_prefill:
                v_new_q = dequant_v_for_fwht_int4_v3(
                    gvq, gvsc, vm_tok.reshape(n_tok, 2, HEAD_DIM)
                ).reshape(bsz, q_len, 2, HEAD_DIM)
            else:
                v_new_q = (
                    gvq.astype(jnp.float32) * gvsc.astype(jnp.float32)[..., None]
                    + vm_tok.reshape(n_tok, 2, HEAD_DIM).astype(jnp.float32)
                ).astype(jnp.bfloat16).reshape(bsz, q_len, 2, HEAD_DIM)
            nkq_t = nvq_t = jnp.zeros((1,), dtype=jnp.int8)
            nks_t = nvs_t = jnp.zeros((1,), dtype=jnp.bfloat16)
        else:
            if g_kp_ro.dtype == jnp.int4:
                q_for_far = fwht_rotate_128(q_h)
                k_for_far = fwht_rotate_128(k_h)
            else:
                q_for_far = q_h
                k_for_far = k_h
            gkq, gksc, gvq, gvsc = quantize_kv_tokens(
                k_for_far.reshape(n_tok, 2, HEAD_DIM),
                v_h.reshape(n_tok, 2, HEAD_DIM),
                dtype=g_kp_ro.dtype,
            )
            k_new_q = (gkq.astype(jnp.bfloat16) * gksc.astype(jnp.bfloat16)[..., None]).reshape(
                bsz, q_len, 2, HEAD_DIM
            )
            v_new_q = (gvq.astype(jnp.bfloat16) * gvsc.astype(jnp.bfloat16)[..., None]).reshape(
                bsz, q_len, 2, HEAD_DIM
            )
            nkq_t = nvq_t = jnp.zeros((1,), dtype=jnp.int8)
            nks_t = nvs_t = jnp.zeros((1,), dtype=jnp.bfloat16)
            gvm_upd = jnp.zeros((1,), dtype=jnp.bfloat16)

        # Global Paged Attention (strictly read-only on 5D `g_kp_ro/g_vp_ro` + quantized `k_new_q/v_new_q`!)
        if is_prefill:
            _accepts_n_valid = (
                "n_valid_tokens" in inspect.signature(chunked_prefill_attention_v3).parameters
            )
            if bsz == 1:
                _nv_kw = (
                    {
                        "n_valid_tokens": (
                            n_valid_tokens[0]
                            if (n_valid_tokens is not None and getattr(n_valid_tokens, "ndim", 0) >= 1)
                            else n_valid_tokens
                        )
                    }
                    if _accepts_n_valid
                    else {}
                )
                attn_out_1 = chunked_prefill_attention_v3(
                    q_for_far[0], r_h[0], sinks[0], glob_w.rel_bias[blk_idx],
                    k_new_q[0], v_new_q[0],
                    g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
                    block_tables[0], q_positions[0, 0],
                    is_swa=False,
                    layer_idx=blk_idx_arr,
                    gate=g_p[0],
                    q_unrotated=(q_h[0] if has_hybrid_near else None),
                    unrotate_far_acc_fwht=has_hybrid_near,
                    v_means_rot=(g_vm_ro if is_k8v4_for else None),
                    v_is_fwht_rotated=is_k8v4_for,
                    near_k_ring=(g_nkr_ro[blk_idx, slot_ids[0]] if has_hybrid_near else None),
                    near_v_ring=(g_nvr_ro[blk_idx, slot_ids[0]] if has_hybrid_near else None),
                    near_k_sc=(g_nks_ro[blk_idx, slot_ids[0]] if has_hybrid_near else None),
                    near_v_sc=(g_nvs_ro[blk_idx, slot_ids[0]] if has_hybrid_near else None),
                    near_ring_pos=(g_nrp_ro[slot_ids[0]] if has_hybrid_near else None),
                    **_nv_kw,
                )
                attn_out = attn_out_1[None, ...]
            else:
                attn_rows = [
                    chunked_prefill_attention_v3(
                        q_for_far[_bi], r_h[_bi], sinks[_bi], glob_w.rel_bias[blk_idx],
                        k_new_q[_bi], v_new_q[_bi],
                        g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
                        block_tables[_bi], q_positions[_bi, 0],
                        is_swa=False,
                        layer_idx=blk_idx_arr,
                        gate=g_p[_bi],
                        q_unrotated=(q_h[_bi] if has_hybrid_near else None),
                        unrotate_far_acc_fwht=has_hybrid_near,
                        v_means_rot=(g_vm_ro if is_k8v4_for else None),
                        v_is_fwht_rotated=is_k8v4_for,
                        near_k_ring=(g_nkr_ro[blk_idx, slot_ids[_bi]] if has_hybrid_near else None),
                        near_v_ring=(g_nvr_ro[blk_idx, slot_ids[_bi]] if has_hybrid_near else None),
                        near_k_sc=(g_nks_ro[blk_idx, slot_ids[_bi]] if has_hybrid_near else None),
                        near_v_sc=(g_nvs_ro[blk_idx, slot_ids[_bi]] if has_hybrid_near else None),
                        near_ring_pos=(g_nrp_ro[slot_ids[_bi]] if has_hybrid_near else None),
                        **(
                            {
                                "n_valid_tokens": (
                                    n_valid_tokens[_bi]
                                    if (n_valid_tokens is not None and getattr(n_valid_tokens, "ndim", 0) >= 1)
                                    else n_valid_tokens
                                )
                            }
                            if _accepts_n_valid
                            else {}
                        ),
                    )
                    for _bi in range(bsz)
                ]
                attn_out = jnp.stack(attn_rows, axis=0)
        else:
            if (
                quest_top_k_pages is not None
                and quest_top_k_pages > 0
                and gkv.quest_k_min is not None
                and gkv.quest_k_max is not None
                and block_tables.shape[1] > quest_top_k_pages
            ):
                bt_far: jax.Array | None = select_layer_quest_block_tables_v3(
                    q_for_far,
                    QuestPageBoundsV3(k_min=gkv.quest_k_min, k_max=gkv.quest_k_max),
                    blk_idx_arr,
                    block_tables,
                    q_positions,
                    top_k_pages=quest_top_k_pages,
                    min_context_tokens=quest_min_context_tokens,
                    page_size=BLOCKSPEC_PAGE_SIZE,
                )
                sp_far: int | jax.Array = 0
            else:
                bt_far = None
                sp_far = shared_prefix_pages
            attn_out = global_paged_attention_v3(
                q_for_far, r_h, sinks, glob_w.rel_bias[blk_idx],
                g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
                block_tables, q_positions, seq_lens,
                k_new=k_new_q, v_new=v_new_q,
                layer_idx=blk_idx_arr,
                num_splits=global_num_splits,
                shared_prefix_pages=sp_far,
                gate=g_p,
                q_unrotated=(q_h if has_hybrid_near else None),
                unrotate_far_acc_fwht=has_hybrid_near,
                v_means_rot=(g_vm_ro if is_k8v4_for else None),
                v_is_fwht_rotated=is_k8v4_for,
                v_new_is_fwht_rotated=is_k8v4_for,
                near_k_ring=(g_nkr_ro[blk_idx, slot_ids] if has_hybrid_near else None),
                near_v_ring=(g_nvr_ro[blk_idx, slot_ids] if has_hybrid_near else None),
                near_k_sc=(g_nks_ro[blk_idx, slot_ids] if has_hybrid_near else None),
                near_v_sc=(g_nvs_ro[blk_idx, slot_ids] if has_hybrid_near else None),
                near_ring_pos=(g_nrp_ro[slot_ids] if has_hybrid_near else None),
                far_block_tables=bt_far,
            )

        gated = attn_out.reshape(bsz, q_len, 1536)
        if use_fused_post_conv_m1:
            assert cap_b_8 is not None
            gated_8 = jnp.pad(gated.reshape(1, 1536), ((0, 7), (0, 0)))
            o_loc_8 = w8a8_dense_pallas_v3(gated_8, glob_w.w_o_i8, glob_w.w_o_sc, layer_idx=blk_idx_arr)
            o_sum_8 = _psum_tp(o_loc_8)
            cur_after_attn, ap_win_8 = post_conv_res_m1_pallas_v3(
                res,
                o_sum_8,
                cap_b_8,
                glob_w.attn_post_conv,
                layer_idx=jnp.int32(il),
                w_idx=blk_idx_arr,
                add_residual=True,
            )
            g_ap_delta = ap_win_8[0:3][None, :, :]
        elif use_fused_post_conv_q8:
            assert cap_b_8 is not None and glob_ap_w8 is not None
            o_loc = w8a8_dense_pallas_v3(gated, glob_w.w_o_i8, glob_w.w_o_sc, layer_idx=blk_idx_arr)
            o_sum = _psum_tp(o_loc).astype(jnp.bfloat16)
            cur_after_attn = post_conv_res_q8_pallas_v3(
                res,
                o_sum,
                cap_b_8,
                glob_ap_w8,
                layer_idx=jnp.int32(il),
                w_idx=blk_idx_arr,
                add_residual=True,
                return_past_out=False,
            )
            g_ap_delta = o_sum
        else:
            o_loc = w8a8_dense_pallas_v3(gated, glob_w.w_o_i8, glob_w.w_o_sc, layer_idx=blk_idx_arr)

            past_ap = cap_b[il]
            if post_conv_is_sharded:
                o_conv, ap_win = psum_scatter_depthwise_conv_allgather_v3(
                    o_loc.reshape(bsz, q_len, HIDDEN_SIZE),
                    past_ap,
                    glob_w.attn_post_conv[blk_idx],
                    axis_name="tp",
                    tp_size=tp_post,
                )
            else:
                o_sum = _psum_tp(o_loc)
                o_conv, ap_win = _short_conv_1d(o_sum, past_ap, glob_w.attn_post_conv[blk_idx], None)
            g_ap_delta = _conv_out(ap_win)

            if pad_m1_to_8:
                assert row0_mask_8_f32 is not None
                cur_after_attn = (
                    (res.astype(jnp.float32) + o_conv.reshape(1, HIDDEN_SIZE).astype(jnp.float32))
                    * row0_mask_8_f32
                ).astype(jnp.bfloat16)
            else:
                cur_after_attn = (res.astype(jnp.float32) + o_conv.astype(jnp.float32)).astype(jnp.bfloat16)

        cur_next, fp_out, glob_cal = _run_moe_ffn(
            cur_after_attn, blocks_n, n_blks, il,
            glob_w.ffn_res_query[blk_idx], glob_w.ffn_norm[blk_idx],
            glob_w.router_w, glob_w.router_bias, blk_idx, glob_w.ffn_post_conv,
            router_w_sc_stack=getattr(glob_w, "router_w_sc", None),
        )

        blk_delta = (
            swa_deltas,
            gkq, gvq, gksc, gvsc, gvm_upd,
            nkq_t, nvq_t, nks_t, nvs_t,
            _conv_out(k_win), _conv_out(v_win), g_ap_delta, fp_out, glob_cal,
        )
        return (cur_next, blocks_n, n_blks, taps_arr), blk_delta

    init_carry = (cur, blocks_normed, jnp.int32(0), taps)
    n_swa_layers = num_blocks * 5
    if unroll_plan.outer_unroll >= num_blocks:
        carry = init_carry
        blk_delta_list = []
        for _blk in range(num_blocks):
            carry, _bd = _attn_res_block(carry, _blk)
            blk_delta_list.append(_bd)
        final_carry = carry
        all_deltas = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *blk_delta_list)
    else:
        final_carry, all_deltas = jax.lax.scan(
            _attn_res_block,
            init_carry,
            jnp.arange(num_blocks, dtype=jnp.int32),
            unroll=unroll_plan.outer_unroll,
        )
    (
        all_swa_deltas,
        all_gkq, all_gvq, all_gksc, all_gvsc, all_gvm,
        all_nkq, all_nvq, all_nks, all_nvs,
        all_g_ck, all_g_cv, all_g_cap, all_g_cfp, all_glob_cal,
    ) = all_deltas
    (
        all_swa_kq, all_swa_vq, all_swa_ks, all_swa_vs,
        all_swa_ck, all_swa_cv, all_swa_cap, all_swa_cfp, all_swa_cal,
    ) = all_swa_deltas
    swa_kq_40 = all_swa_kq.reshape(n_swa_layers, bsz, 2, q_len, HEAD_DIM)
    swa_vq_40 = all_swa_vq.reshape(n_swa_layers, bsz, 2, q_len, HEAD_DIM)
    swa_ks_40 = all_swa_ks.reshape(n_swa_layers, bsz, 2, q_len)
    swa_vs_40 = all_swa_vs.reshape(n_swa_layers, bsz, 2, q_len)
    cur, blocks_normed, n_blks, taps = final_carry

    # ---- Donated in-place KV & ShortConv updates AFTER scan (zero read-before-write HBM gathers!) ----

    # 2) Hardware-calibrated in-place SWA 1024-token ring update (+ optional 2048-token Global Near INT8 ring):
    #    - Small decode (`n_tok <= 16`, B=1..2): aliased Pallas DMA (1.3-1.8x faster on v5p).
    #    - Batched decode / prefill (`n_tok > 16`): donated XLA scatter (+2ms at B=24, +44ms at Q=2048).
    if update_swa_slots:
        if n_tok <= 16:
            swa_kr, swa_vr, swa_ks, swa_vs, swa_ring_pos = update_swa_ring_v3(
                swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, q_positions, tok_mask_2d,
                swa_ring_pos=swa_ring_pos_ro,
            )
            if has_hybrid_near:
                assert (
                    g_nkr_ro is not None
                    and g_nvr_ro is not None
                    and g_nks_ro is not None
                    and g_nvs_ro is not None
                    and g_nrp_ro is not None
                )
                g_nkr, g_nvr, g_nks, g_nvs, g_nrp = update_swa_ring_v3(
                    g_nkr_ro, g_nvr_ro, g_nks_ro, g_nvs_ro,
                    all_nkq, all_nvq, all_nks, all_nvs,
                    slot_ids, q_positions, tok_mask_2d,
                    swa_ring_pos=g_nrp_ro,
                )
            else:
                g_nkr, g_nvr, g_nks, g_nvs, g_nrp = None, None, None, None, None
        else:
            swa_kr, swa_vr, swa_ks, swa_vs, swa_ring_pos = scatter_swa_ring_masked(
                swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro, swa_ring_pos_ro,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, q_positions, tok_mask_2d,
            )
            if has_hybrid_near:
                assert (
                    g_nkr_ro is not None
                    and g_nvr_ro is not None
                    and g_nks_ro is not None
                    and g_nvs_ro is not None
                    and g_nrp_ro is not None
                )
                g_nkr, g_nvr, g_nks, g_nvs, g_nrp = scatter_swa_ring_masked(
                    g_nkr_ro, g_nvr_ro, g_nks_ro, g_nvs_ro, g_nrp_ro,
                    all_nkq, all_nvq, all_nks, all_nvs,
                    slot_ids, q_positions, tok_mask_2d,
                    ring_size=GLOBAL_NEAR_RING_SIZE,
                )
            else:
                g_nkr, g_nvr, g_nks, g_nvs, g_nrp = None, None, None, None, None
        swa_kv_deltas = None
    else:
        swa_kr, swa_vr, swa_ks, swa_vs, swa_ring_pos = (
            swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro, swa_ring_pos_ro,
        )
        g_nkr, g_nvr, g_nks, g_nvs, g_nrp = (
            g_nkr_ro, g_nvr_ro, g_nks_ro, g_nvs_ro, g_nrp_ro,
        )
        if has_hybrid_near:
            swa_kv_deltas = (
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                all_nkq, all_nvq, all_nks, all_nvs,
            )
        else:
            swa_kv_deltas = (swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40)

    # 3) ShortConv updates:
    #    - Verify-8 (`save_conv_win=True`): return compact `CompactVerifyConvRingV3` (eliminates `986.6 MB` concat!)
    #    - Prefill / Plain Q=1 (`save_conv_win=False`): O(B) aliased Pallas slot update (`0 B` temp!)
    if save_conv_win:
        ck_h = pack_compact_verify_conv_ring_v3(all_swa_ck, all_g_ck, q_len=q_len, has_past_prefix=False)
        cv_h = pack_compact_verify_conv_ring_v3(all_swa_cv, all_g_cv, q_len=q_len, has_past_prefix=False)
        cap_h = pack_compact_verify_conv_ring_v3(all_swa_cap, all_g_cap, q_len=q_len, has_past_prefix=False)
        cfp_h = pack_compact_verify_conv_ring_v3(all_swa_cfp, all_g_cfp, q_len=q_len, has_past_prefix=False)
        ck, cv, cap, cfp = ck_ro, cv_ro, cap_ro, cfp_ro
    else:
        ck_h = jnp.concatenate([all_swa_ck, all_g_ck[:, None, ...]], axis=1).reshape(num_layers, bsz, 3, 256)
        cv_h = jnp.concatenate([all_swa_cv, all_g_cv[:, None, ...]], axis=1).reshape(num_layers, bsz, 3, 256)
        cap_h = jnp.concatenate([all_swa_cap, all_g_cap[:, None, ...]], axis=1).reshape(num_layers, bsz, 3, c_post)
        cfp_h = jnp.concatenate([all_swa_cfp, all_g_cfp[:, None, ...]], axis=1).reshape(num_layers, bsz, 3, c_post)
        if update_conv_slots:
            ck = update_shortconv_slots_v3(ck_ro, slot_ids, ck_h, valid_batch)
            cv = update_shortconv_slots_v3(cv_ro, slot_ids, cv_h, valid_batch)
            cap = update_shortconv_slots_v3(cap_ro, slot_ids, cap_h, valid_batch)
            cfp = update_shortconv_slots_v3(cfp_ro, slot_ids, cfp_h, valid_batch)
        else:
            ck, cv, cap, cfp = ck_ro, cv_ro, cap_ro, cfp_ro

    def _pick_last_tok(arr: jax.Array) -> jax.Array:
        if n_valid_tokens is not None:
            return extract_last_valid_hidden(arr, n_valid_tokens)
        return arr[..., -1:, :]

    # 4. Final output_res_query mix + output_norm + tap[7] + W8A8 vocab-sharded lm_head + softcap(30.0)
    if logits_mode == "none":
        # Non-final prefill chunk: skip lm_head, softcap, greedy argmax, & top_k completely!
        if compute_taps:
            cur_out = attn_res_mix_norm_v3(
                blocks_normed, n_blks, cur, output_res_query, output_norm,
                eps=RMS_NORM_EPS, squeeze_single=True,
            )  # (B, Q, D), 0 B temp!
            cur_out_3d = cur_out[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else cur_out
            taps = taps.at[7].set(cur_out_3d)
        greedy_ids = jnp.zeros((bsz, 1), dtype=jnp.int32)
        top_vals = None
        top_ids = None
        logits_loc_out = None
    else:
        if logits_mode == "last":
            if compute_taps:
                cur_out = attn_res_mix_norm_v3(
                    blocks_normed, n_blks, cur, output_res_query, output_norm,
                    eps=RMS_NORM_EPS, squeeze_single=True,
                )
                cur_out_3d = cur_out[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else cur_out
                taps = taps.at[7].set(cur_out_3d)
                h_for_logits = _pick_last_tok(cur_out_3d)  # (B, 1, D)
            else:
                # Slice last valid token BEFORE output_res_query & output_norm (up to 2048x less work!)
                if pad_m1_to_8:
                    cur_out = attn_res_mix_norm_v3(
                        blocks_normed, n_blks, cur, output_res_query, output_norm,
                        eps=RMS_NORM_EPS, squeeze_single=True,
                    )
                    h_for_logits = cur_out[0:1].reshape(1, 1, HIDDEN_SIZE)
                else:
                    cur_last = _pick_last_tok(cur)
                    blocks_last = _pick_last_tok(blocks_normed)
                    h_for_logits = attn_res_mix_norm_v3(
                        blocks_last, n_blks, cur_last, output_res_query, output_norm,
                        eps=RMS_NORM_EPS, squeeze_single=True,
                    )
        else:
            cur_out = attn_res_mix_norm_v3(
                blocks_normed, n_blks, cur, output_res_query, output_norm,
                eps=RMS_NORM_EPS, squeeze_single=True,
            )
            cur_out_3d = cur_out[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else cur_out
            if compute_taps:
                taps = taps.at[7].set(cur_out_3d)
            h_for_logits = cur_out_3d

        logits_loc = _w8a8_dense_linear_f32(h_for_logits, lm_head_i8, lm_head_sc)  # (B, Q_out, V_loc) f32
        global_v = rank * v_loc + jnp.arange(v_loc, dtype=jnp.int32)
        raw_valid_v = global_v[None, None, :] < unpadded_vocab_size
        # tanh would otherwise turn +/-Inf into ordinary capped logits; finite inputs stay finite after tanh.
        loc_nonfinite = jnp.any(raw_valid_v & (~jnp.isfinite(logits_loc)), axis=-1)
        if final_logit_softcapping > 0.0:
            logits_loc = final_logit_softcapping * jnp.tanh(logits_loc / final_logit_softcapping)
        logits_loc = jnp.where(raw_valid_v, logits_loc, NEG_INF)

        # Fast on-device greedy argmax across chips (skipped when full_vocab Gumbel sampler runs directly!)
        if compute_greedy:
            # Carry the fault in the existing packed gather; no extra collective.
            loc_max_val = jnp.where(loc_nonfinite, jnp.float32(jnp.nan), jnp.max(logits_loc, axis=-1))
            loc_max_id = rank * v_loc + jnp.argmax(logits_loc, axis=-1).astype(jnp.int32)
            all_vals, all_ids = all_gather_f32_i32_tp(loc_max_val, loc_max_id, axis_name="tp", axis=-1)
            best_chip = jnp.argmax(all_vals, axis=-1)
            greedy_ids = jnp.take_along_axis(all_ids, best_chip[..., None], axis=-1)[..., 0]  # (B, Q_out)
            any_nonfinite = jnp.any(~jnp.isfinite(all_vals), axis=-1)
            greedy_ids = jnp.where(any_nonfinite, jnp.int32(LIVE_NAN_TOKEN_SENTINEL), greedy_ids)
        else:
            greedy_ids = jnp.zeros((bsz, logits_loc.shape[1]), dtype=jnp.int32)

        # Top-64 per chip -> single bitcast tiled gather `(B, Q_out, 64 * C)` for top-p sampling!
        if compute_topk and not return_logits_loc:
            k_cand = min(64, v_loc)
            top_v_loc, top_i_loc = jax.lax.top_k(logits_loc, k_cand)                           # (B, Q_out, k_cand)
            top_v_loc = jnp.where(loc_nonfinite[..., None], jnp.float32(jnp.nan), top_v_loc)
            top_i_glob = rank * v_loc + top_i_loc.astype(jnp.int32)
            top_vals, top_ids = all_gather_f32_i32_tp(
                top_v_loc, top_i_glob, axis_name="tp", axis=-1, tiled=True
            )
        else:
            top_vals = None
            top_ids = None

        if return_logits_loc and not compute_greedy:
            # Plain full-vocab sampling owns the only gather in this mode.
            logits_loc = jnp.where(raw_valid_v & loc_nonfinite[..., None], jnp.float32(jnp.nan), logits_loc)
        logits_loc_out = logits_loc if return_logits_loc else None

    # Verify normally writes tentative paged KV before acceptance. Unlike a
    # rejected draft, a corrupt row will not have a next step to overwrite it.
    global_write_mask = tok_mask_2d
    if not update_swa_slots and not update_conv_slots and compute_greedy and logits_mode == "all":
        row_nonfinite = jnp.any((greedy_ids < 0) & tok_mask_2d, axis=-1)
        global_write_mask = tok_mask_2d & (~row_nonfinite[:, None])

    # 1) Hardware-calibrated in-place Global KV pool update:
    #    - Decode / verify-8 (`n_tok <= 256`): aliased Pallas DMA (wins t=1..192 on TPU v5p).
    #    - Large chunked prefill (`n_tok > 256`): donated XLA bulk scatter (+4.6ms faster at Q=2048).
    if n_tok <= 256:
        g_kp, g_vp, g_ks, g_vs = update_global_kv_pages_v3(
            g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
            all_gkq, all_gvq,
            write_phys_pages, write_page_offs, global_write_mask,
            k_new_sc=all_gksc, v_new_sc=all_gvsc,
        )
    else:
        g_kp, g_vp, g_ks, g_vs = scatter_global_kv_masked(
            g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
            all_gkq, all_gvq, all_gksc, all_gvsc,
            write_phys_pages, write_page_offs, global_write_mask,
        )

    if gkv.quest_k_min is not None and gkv.quest_k_max is not None:
        q_bounds = QuestPageBoundsV3(k_min=gkv.quest_k_min, k_max=gkv.quest_k_max)
        for _gl_i in range(num_blocks):
            q_bounds = update_quest_page_bounds_scatter_v3(
                q_bounds,
                _gl_i,
                all_gkq[_gl_i],
                write_phys_pages,
                valid_mask=global_write_mask,
                k_scale=all_gksc[_gl_i],
            )
        new_q_kmin, new_q_kmax = q_bounds.k_min, q_bounds.k_max
    else:
        new_q_kmin, new_q_kmax = None, None

    if is_k8v4_for:
        assert g_vm_ro is not None
        g_vm: jax.Array | None = _scatter_k8v4_for_segment_means(
            g_vm_ro, all_gvm, write_phys_pages, write_page_offs, global_write_mask,
            fast_decode_cond=(not is_prefill),
        )
    else:
        g_vm = None

    new_gkv = GlobalKVPoolV3(
        k_pages=g_kp,
        v_pages=g_vp,
        k_scales=g_ks,
        v_scales=g_vs,
        near_k_ring=g_nkr,
        near_v_ring=g_nvr,
        near_k_sc=g_nks,
        near_v_sc=g_nvs,
        near_ring_pos=g_nrp,
        quest_k_min=new_q_kmin,
        quest_k_max=new_q_kmax,
        v_means_rot=g_vm,
    )
    new_slots = SessionSlotStatesV3(
        swa_k_ring=swa_kr, swa_v_ring=swa_vr, swa_k_sc=swa_ks, swa_v_sc=swa_vs,
        swa_ring_pos=swa_ring_pos,
        conv_k=ck, conv_v=cv, conv_attn_post=cap, conv_ffn_post=cfp,
    )
    taps_ret = taps.transpose(1, 2, 0, 3) if compute_taps else taps
    if collect_moe_calib:
        swa_x_c, swa_rc_c, swa_hm_c = all_swa_cal
        glob_x_c, glob_rc_c, glob_hm_c = all_glob_cal
        all_x_48 = jnp.concatenate([swa_x_c, glob_x_c[:, None, ...]], axis=1).reshape(num_layers, n_tok, HIDDEN_SIZE)
        all_rc_48 = jnp.concatenate([swa_rc_c, glob_rc_c[:, None, ...]], axis=1).reshape(num_layers, -1)
        hm_dim = int(glob_hm_c.shape[-1])
        all_hm_48 = jnp.concatenate([swa_hm_c, glob_hm_c[:, None, ...]], axis=1).reshape(num_layers, hm_dim, hm_dim)
        return (
            new_gkv, new_slots, greedy_ids, top_vals, top_ids,
            taps_ret, ck_h, cv_h, cap_h, cfp_h, swa_kv_deltas, logits_loc_out,
            all_x_48, all_rc_48, all_hm_48,
        )
    return (
        new_gkv, new_slots, greedy_ids, top_vals, top_ids,
        taps_ret, ck_h, cv_h, cap_h, cfp_h, swa_kv_deltas, logits_loc_out,
    )


def _make_sharded_forward_fn(
    mesh: Mesh,
    *,
    num_layers: int,
    group_size: int,
    log_scale_floor: int,
    log_scale_alpha: float,
    situ_beta: float,
    situ_linear_beta: float,
    qk_clip: float,
    rel_clip_thr: float,
    route_scale: float,
    final_logit_softcapping: float,
    unpadded_vocab_size: int,
    moe_max_tiles: int,
    is_prefill: bool,
    global_num_splits: int = 16,
    logits_mode: str = "all",
    compute_taps: bool = True,
    use_padded_prefill: bool = False,
    ici_wire_mode: str = "bf16",
    has_vision: bool = False,
):
    """Build a compiled 4-chip `shard_map` forward pass for chunked prefill (`logits_mode`: 'all'|'last'|'none')."""
    if logits_mode not in ("all", "last", "none"):
        raise ValueError(f"Unsupported logits_mode={logits_mode!r}")
    num_blocks = num_layers // N_LAYERS_PER_ATTN_RES_BLOCK

    def _body_core(
        token_embd,
        token_embd_norm,
        output_res_query,
        output_norm,
        lm_head_i8,
        lm_head_sc,
        swa_w,
        glob_w,
        moe_w,
        gkv,
        slots,
        tok_ids,
        q_positions,
        slot_ids,
        valid_batch,
        block_tables,
        seq_lens,
        write_phys_pages,
        write_page_offs,
        valid_tok_mask=None,
        n_valid_tokens=None,
        vision_embd=None,
    ):
        v_loc = int(token_embd.shape[1])
        (
            new_gkv, new_slots, greedy_ids, top_vals, top_ids,
            taps_out, _, _, _, _, _, _,
        ) = _target_forward_core(
            token_embd[0],
            token_embd_norm[0],
            output_res_query[0],
            output_norm[0],
            lm_head_i8[0],
            lm_head_sc[0],
            jax.tree.map(lambda a: a[0], swa_w),
            jax.tree.map(lambda a: a[0], glob_w),
            jax.tree.map(lambda a: a[0], moe_w),
            jax.tree.map(lambda a: a[0], gkv),
            jax.tree.map(lambda a: a[0], slots),
            tok_ids,
            q_positions,
            slot_ids,
            valid_batch,
            block_tables,
            seq_lens,
            write_phys_pages,
            write_page_offs,
            num_blocks=num_blocks,
            num_layers=num_layers,
            v_loc=v_loc,
            group_size=group_size,
            log_scale_floor=log_scale_floor,
            log_scale_alpha=log_scale_alpha,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            qk_clip=qk_clip,
            rel_clip_thr=rel_clip_thr,
            route_scale=route_scale,
            final_logit_softcapping=final_logit_softcapping,
            unpadded_vocab_size=unpadded_vocab_size,
            moe_max_tiles=moe_max_tiles,
            is_prefill=is_prefill,
            global_num_splits=global_num_splits,
            compute_topk=(logits_mode != "none"),
            logits_mode=logits_mode,
            compute_taps=compute_taps,
            update_conv_slots=True,
            update_swa_slots=True,
            valid_tok_mask=valid_tok_mask,
            n_valid_tokens=n_valid_tokens,
            ici_wire_mode=ici_wire_mode,
            vision_embd=vision_embd,
        )
        taps_ret = taps_out if compute_taps else jnp.zeros((1,), dtype=jnp.bfloat16)
        if logits_mode == "none":
            return (
                jax.tree.map(lambda a: a[None, ...], new_gkv),
                jax.tree.map(lambda a: a[None, ...], new_slots),
                greedy_ids,
                taps_ret,
            )
        return (
            jax.tree.map(lambda a: a[None, ...], new_gkv),
            jax.tree.map(lambda a: a[None, ...], new_slots),
            greedy_ids,
            top_vals,
            top_ids,
            taps_ret,
        )

    sharded_spec = P("tp")
    rep_spec = P()
    base_in_specs = (
        sharded_spec, sharded_spec, sharded_spec, sharded_spec, sharded_spec, sharded_spec,
        sharded_spec, sharded_spec, sharded_spec,
        sharded_spec, sharded_spec,
        rep_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec,
    )
    in_specs = base_in_specs + (rep_spec, rep_spec) if use_padded_prefill else base_in_specs
    if has_vision:
        in_specs = in_specs + (rep_spec,)
    if logits_mode == "none":
        out_specs = (sharded_spec, sharded_spec, rep_spec, rep_spec)
    else:
        out_specs = (sharded_spec, sharded_spec, rep_spec, rep_spec, rep_spec, rep_spec)

    if use_padded_prefill and has_vision:
        def _body_padded_vision(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
            valid_tok_mask, n_valid_tokens, vision_embd,
        ):
            return _body_core(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w, gkv, slots,
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
                valid_tok_mask=valid_tok_mask, n_valid_tokens=n_valid_tokens, vision_embd=vision_embd,
            )

        return jax.jit(
            jax.shard_map(_body_padded_vision, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
            donate_argnums=(9, 10),
        )

    if use_padded_prefill:
        def _body_padded(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
            valid_tok_mask, n_valid_tokens,
        ):
            return _body_core(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w, gkv, slots,
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
                valid_tok_mask=valid_tok_mask, n_valid_tokens=n_valid_tokens,
            )

        return jax.jit(
            jax.shard_map(_body_padded, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
            donate_argnums=(9, 10),
        )

    if has_vision:
        def _body_vision(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
            vision_embd,
        ):
            return _body_core(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w, gkv, slots,
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
                vision_embd=vision_embd,
            )

        return jax.jit(
            jax.shard_map(_body_vision, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
            donate_argnums=(9, 10),
        )

    def _body(
        token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
        swa_w, glob_w, moe_w, gkv, slots,
        tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
    ):
        return _body_core(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
        )

    return jax.jit(
        jax.shard_map(_body, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
        donate_argnums=(9, 10),
    )


# ---------------------------------------------------------------------------
# Compiled 4-Chip Tuned DSpark Commit & Draft-7 Functions
# ---------------------------------------------------------------------------
class _DSparkArraysV3(NamedTuple):
    """Pure-JAX array subset of `TunedDSparkWeightsV3` for clean `shard_map` tracing."""
    fuse_alpha: jax.Array
    dflare_norm: jax.Array
    attn_norm: jax.Array
    ffn_norm: jax.Array
    q_norm: jax.Array
    k_norm: jax.Array
    k_ctx_norm: jax.Array
    w_qkv_i8: jax.Array
    w_qkv_sc: jax.Array
    w_kv_ctx_i8: jax.Array
    w_kv_ctx_sc: jax.Array
    w_o_i8: jax.Array
    w_o_sc: jax.Array
    w_gate_up_i8: jax.Array
    w_gate_up_sc: jax.Array
    w_down_i8: jax.Array
    w_down_sc: jax.Array
    dspark_norm: jax.Array
    output_norm: jax.Array
    mask_embd: jax.Array
    markov_w1: jax.Array
    joint_proj_step_w: jax.Array
    joint_proj_ctx_w: jax.Array
    joint_proj_b: jax.Array
    fold_w: jax.Array
    fold_b: jax.Array


def _dspark_arrays(dw: TunedDSparkWeightsV3) -> _DSparkArraysV3:
    return _DSparkArraysV3(**{f: getattr(dw, f) for f in _DSparkArraysV3._fields})


def _dspark_commit_core(
    dw,
    dkv: DSparkSlotKVStateV3,
    taps: jax.Array,
    positions: jax.Array,
    slot_ids: jax.Array,
    valid_mask: jax.Array,
    write_phys_pages: jax.Array,
    write_page_offs: jax.Array,
    *,
    rope_freq_base: float,
) -> DSparkSlotKVStateV3:
    """Per-chip DSpark split KV commit (1024 SWA ring + full-context paged INT8 Layer 2) + `last_f_rnn`."""
    bsz, n_t, _, _ = taps.shape
    n_tok = int(bsz * n_t)
    swa_ctx = dkv.k_ctx_swa.shape[3]
    b_idx = jnp.arange(bsz, dtype=jnp.int32)

    # Local layers (0, 1, 3, 4): 1024-slot ring
    slot_pos_swa = positions % swa_ctx  # (B, N_tok)
    k_ctx_swa = dkv.k_ctx_swa
    v_ctx_swa = dkv.v_ctx_swa
    ctx_pos_swa = dkv.ctx_pos_swa
    k_pages_glob = dkv.k_pages_glob
    v_pages_glob = dkv.v_pages_glob
    k_scales_glob = dkv.k_scales_glob
    v_scales_glob = dkv.v_scales_glob

    s_2d = slot_ids[:, None]
    valid_swa = dspark_swa_ring_valid_mask(valid_mask, ring_size=swa_ctx)
    pos_swa_safe = jnp.where(valid_swa, slot_pos_swa, jnp.int32(swa_ctx))
    ctx_pos_swa = ctx_pos_swa.at[s_2d, pos_swa_safe].set(positions, mode="drop")

    # Single MXU BF16->FP32 matmul over all 5 DSpark layers
    taps_bf16 = taps if taps.dtype == jnp.bfloat16 else taps.astype(jnp.bfloat16)  # (B, N_tok, 8, D)
    all_mixed = jnp.einsum(
        "lt,bntd->lbnd",
        dw.fuse_alpha[:5].astype(jnp.bfloat16),
        taps_bf16,
        preferred_element_type=jnp.float32,
    )
    s_idx = slot_ids[:, None, None]                         # (B, 1, 1)
    h2_idx = jnp.arange(2, dtype=jnp.int32)[None, :, None]  # (1, 2, 1)
    p_idx_swa = pos_swa_safe[:, None, :]                    # (B, 1, N_tok)
    for il in range(5):
        ctx_h = _rms_norm(all_mixed[il], dw.dflare_norm[il], RMS_NORM_EPS)  # (B, N_tok, D)
        # Fused Pallas W8A8 KV context projection: [w_k_ctx(256), w_v_ctx(256)] -> 512
        kv_c = w8a8_dense_pallas_v3(ctx_h, dw.w_kv_ctx_i8, dw.w_kv_ctx_sc, layer_idx=il)
        k_c = kv_c[..., 0:256].reshape(bsz, n_t, 2, HEAD_DIM)
        v_c = kv_c[..., 256:512].reshape(bsz, n_t, 2, HEAD_DIM)
        k_c = dspark_rms_rope_v3(k_c, dw.k_ctx_norm[il], positions, freq_base=rope_freq_base, eps=RMS_NORM_EPS)
        if il in _DSPARK_LOCAL_IDX:
            swa_i = _DSPARK_LOCAL_IDX[il]
            kc_t = k_c.transpose(0, 2, 1, 3)
            vc_t = v_c.transpose(0, 2, 1, 3)
            k_ctx_swa = k_ctx_swa.at[swa_i, s_idx, h2_idx, p_idx_swa].set(kc_t, mode="drop")
            v_ctx_swa = v_ctx_swa.at[swa_i, s_idx, h2_idx, p_idx_swa].set(vc_t, mode="drop")
        else:
            gkq, gksc, gvq, gvsc = quantize_kv_tokens(k_c, v_c, dtype=jnp.int8)
            gksc = jnp.where(jnp.isfinite(gksc), gksc, jnp.zeros_like(gksc))
            gvsc = jnp.where(jnp.isfinite(gvsc), gvsc, jnp.zeros_like(gvsc))
            gkq_5 = gkq[None, ...]
            gvq_5 = gvq[None, ...]
            gksc_5 = gksc[None, ...]
            gvsc_5 = gvsc[None, ...]
            if n_tok <= 256:
                k_pages_glob, v_pages_glob, k_scales_glob, v_scales_glob = update_global_kv_pages_v3(
                    k_pages_glob,
                    v_pages_glob,
                    k_scales_glob,
                    v_scales_glob,
                    gkq_5,
                    gvq_5,
                    write_phys_pages,
                    write_page_offs,
                    valid_mask,
                    k_new_sc=gksc_5,
                    v_new_sc=gvsc_5,
                )
            else:
                k_pages_glob, v_pages_glob, k_scales_glob, v_scales_glob = scatter_global_kv_masked(
                    k_pages_glob,
                    v_pages_glob,
                    k_scales_glob,
                    v_scales_glob,
                    gkq_5,
                    gvq_5,
                    gksc_5,
                    gvsc_5,
                    write_phys_pages,
                    write_page_offs,
                    valid_mask,
                )

    # Update per-slot `last_f_rnn` ONLY on the single last valid position (up to 2048x less work on prefill!)
    any_valid = jnp.any(valid_mask, axis=1)                        # (B,)
    last_pos_idx = jnp.max(
        jnp.where(valid_mask, jnp.arange(n_t, dtype=jnp.int32)[None, :], jnp.int32(0)),
        axis=1,
    )
    last_taps = taps_bf16[b_idx, last_pos_idx]                     # (B, 8, D) bf16
    last_mix = jnp.einsum(
        "t,btd->bd",
        dw.fuse_alpha[5].astype(jnp.bfloat16),
        last_taps,
        preferred_element_type=jnp.float32,
    )
    new_f_rnn = _rms_norm(last_mix, dw.dspark_norm, RMS_NORM_EPS)  # (B, D) bf16
    safe_sids = jnp.where(any_valid, slot_ids, jnp.int32(dkv.last_f_rnn.shape[0]))
    last_f_rnn = dkv.last_f_rnn.at[safe_sids].set(new_f_rnn, mode="drop")

    return DSparkSlotKVStateV3(
        k_ctx_swa=k_ctx_swa,
        v_ctx_swa=v_ctx_swa,
        ctx_pos_swa=ctx_pos_swa,
        k_pages_glob=k_pages_glob,
        v_pages_glob=v_pages_glob,
        k_scales_glob=k_scales_glob,
        v_scales_glob=v_scales_glob,
        last_f_rnn=last_f_rnn,
    )


def _make_dspark_commit_fn(mesh: Mesh, *, rope_freq_base: float):
    """Commit target hidden-state taps `(B, N_tok, 8, D)` into DSpark's 5-layer KV cache & `last_f_rnn`."""

    def _body(dw, dkv, taps, positions, slot_ids, valid_mask, write_phys_pages, write_page_offs):
        dw = jax.tree.map(lambda a: a[0], dw)
        dkv = jax.tree.map(lambda a: a[0], dkv)
        new_dkv = _dspark_commit_core(
            dw,
            dkv,
            taps,
            positions,
            slot_ids,
            valid_mask,
            write_phys_pages,
            write_page_offs,
            rope_freq_base=rope_freq_base,
        )
        return jax.tree.map(lambda a: a[None, ...], new_dkv)

    return jax.jit(
        jax.shard_map(
            _body, mesh=mesh,
            in_specs=(P("tp"), P("tp"), P(), P(), P(), P(), P(), P()),
            out_specs=P("tp"),
            check_vma=False,
        ),
        donate_argnums=(1,),
    )


# Packed single-array host->TPU decode metadata layouts (1 PCIe transfer instead of 11!)
# Plain decode:  [tok, qpos, sid, valid, sl, wp, wo, temp_bits, top_p_bits, rng_seed, shared_p, bt...]
_PLAIN_META_HDR = 11
# DSpark decode: [anc, anc_pos, sid, valid, wp8(8), wo8(8), temp_bits, top_p_bits, rng_seed, min_surv_bits, shared_p, bt...]
_DSPARK_META_HDR = 25


def _make_plain_decode_step_fn(
    mesh: Mesh,
    *,
    num_layers: int,
    group_size: int,
    log_scale_floor: int,
    log_scale_alpha: float,
    situ_beta: float,
    situ_linear_beta: float,
    qk_clip: float,
    rel_clip_thr: float,
    route_scale: float,
    final_logit_softcapping: float,
    unpadded_vocab_size: int,
    moe_max_tiles: int,
    global_num_splits: int = 1,
    has_dspark: bool = True,
    dspark_rope_freq_base: float = 1_000_000.0,
    stochastic_mode: str = "greedy",
    enable_shared_prefix: bool = False,
    ici_wire_mode: str = "bf16",
    stop_token_ids: tuple[int, ...] = (),
    quest_top_k_pages: int | None = None,
    quest_min_context_tokens: int = 0,
):
    """Single-dispatch compiled 4-chip plain decode step: target Q=1 (+ fused DSpark commit + sampling).

    Packs all host per-step metadata + block tables into ONE single `(B, 11 + pb) int32` transfer
    (eliminating 10 extra per-step host->4-chip RPCs!) and receives ONLY `(B,) int32` back.
    """
    if stochastic_mode not in ("greedy", "full_vocab", "top_p"):
        raise ValueError(f"Unsupported stochastic_mode={stochastic_mode!r}")
    num_blocks = num_layers // N_LAYERS_PER_ATTN_RES_BLOCK

    def _run_plain(
        token_embd,
        token_embd_norm,
        output_res_query,
        output_norm,
        lm_head_i8,
        lm_head_sc,
        swa_w,
        glob_w,
        moe_w,
        gkv,
        slots,
        packed_meta,
        dw=None,
        dkv=None,
    ):
        token_embd = token_embd[0]
        token_embd_norm = token_embd_norm[0]
        output_res_query = output_res_query[0]
        output_norm = output_norm[0]
        lm_head_i8 = lm_head_i8[0]
        lm_head_sc = lm_head_sc[0]
        swa_w = jax.tree.map(lambda a: a[0], swa_w)
        glob_w = jax.tree.map(lambda a: a[0], glob_w)
        moe_w = jax.tree.map(lambda a: a[0], moe_w)
        gkv = jax.tree.map(lambda a: a[0], gkv)
        slots = jax.tree.map(lambda a: a[0], slots)
        v_loc = int(token_embd.shape[0])

        tok_ids = packed_meta[:, 0:1]
        q_positions = packed_meta[:, 1:2]
        slot_ids = packed_meta[:, 2]
        valid_batch = packed_meta[:, 3] != 0
        seq_lens = packed_meta[:, 4]
        write_phys_pages = packed_meta[:, 5:6]
        write_page_offs = packed_meta[:, 6:7]
        temps = jax.lax.bitcast_convert_type(packed_meta[:, 7], jnp.float32)
        top_ps = jax.lax.bitcast_convert_type(packed_meta[:, 8], jnp.float32)
        rng_seed = jax.lax.bitcast_convert_type(packed_meta[0, 9], jnp.uint32)
        shared_prefix_pages = packed_meta[0, 10] if enable_shared_prefix else 0
        block_tables = packed_meta[:, _PLAIN_META_HDR:]

        (
            new_gkv, new_slots, greedy_ids, top_vals, top_ids,
            taps_out, _, _, _, _, _, logits_loc,
        ) = _target_forward_core(
            token_embd,
            token_embd_norm,
            output_res_query,
            output_norm,
            lm_head_i8,
            lm_head_sc,
            swa_w,
            glob_w,
            moe_w,
            gkv,
            slots,
            tok_ids,
            q_positions,
            slot_ids,
            valid_batch,
            block_tables,
            seq_lens,
            write_phys_pages,
            write_page_offs,
            num_blocks=num_blocks,
            num_layers=num_layers,
            v_loc=v_loc,
            group_size=group_size,
            log_scale_floor=log_scale_floor,
            log_scale_alpha=log_scale_alpha,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            qk_clip=qk_clip,
            rel_clip_thr=rel_clip_thr,
            route_scale=route_scale,
            final_logit_softcapping=final_logit_softcapping,
            unpadded_vocab_size=unpadded_vocab_size,
            moe_max_tiles=moe_max_tiles,
            is_prefill=False,
            global_num_splits=global_num_splits,
            compute_greedy=(stochastic_mode != "full_vocab"),
            compute_topk=(stochastic_mode == "top_p"),
            return_logits_loc=(stochastic_mode == "full_vocab"),
            compute_taps=has_dspark,
            update_conv_slots=True,
            update_swa_slots=True,
            shared_prefix_pages=shared_prefix_pages,
            ici_wire_mode=ici_wire_mode,
            quest_top_k_pages=quest_top_k_pages,
            quest_min_context_tokens=quest_min_context_tokens,
        )

        if stochastic_mode == "greedy":
            next_tokens = greedy_ids[:, 0]
        elif stochastic_mode == "full_vocab":
            assert logits_loc is not None
            rank = jax.lax.axis_index("tp")
            next_tokens, _ = _sharded_zero_z_gumbel_argmax(
                logits_loc[:, 0, :],
                temps,
                temps <= 1e-5,
                jax.random.key(rng_seed, impl="rbg"),
                rank,
                v_loc,
                greedy_tok=None,
            )
        else:
            assert top_vals is not None and top_ids is not None
            next_tokens = _sample_from_gathered_topk_on_device(
                top_vals[:, 0, :],
                top_ids[:, 0, :],
                greedy_ids[:, 0],
                temps,
                top_ps,
                jax.random.key(rng_seed, impl="rbg"),
            )

        row_nonfinite = valid_batch & (next_tokens < 0)
        next_tokens = jnp.where(valid_batch, next_tokens, jnp.int32(0))
        row_ignore_eos = (packed_meta[:, 3] & jnp.int32(2)) != jnp.int32(0)
        plain_hit_stop = row_nonfinite
        if stop_token_ids:
            eos_hit = jnp.zeros_like(valid_batch)
            for _stid in stop_token_ids:
                eos_hit = eos_hit | (next_tokens == jnp.int32(_stid))
            plain_hit_stop = plain_hit_stop | (eos_hit & (~row_ignore_eos))
        next_meta = advance_plain_meta_on_device(
            packed_meta,
            next_tokens,
            page_size=BLOCKSPEC_PAGE_SIZE,
            meta_hdr=_PLAIN_META_HDR,
            hit_stop=plain_hit_stop,
        )

        if has_dspark:
            assert dw is not None and dkv is not None
            dw_c = jax.tree.map(lambda a: a[0], dw)
            dkv_c = jax.tree.map(lambda a: a[0], dkv)
            new_dkv = _dspark_commit_core(
                dw_c,
                dkv_c,
                taps_out,
                q_positions,
                slot_ids,
                (valid_batch & (~row_nonfinite))[:, None],
                write_phys_pages,
                write_page_offs,
                rope_freq_base=dspark_rope_freq_base,
            )
            return (
                jax.tree.map(lambda a: a[None, ...], new_gkv),
                jax.tree.map(lambda a: a[None, ...], new_slots),
                jax.tree.map(lambda a: a[None, ...], new_dkv),
                next_tokens,
                next_meta,
            )
        return (
            jax.tree.map(lambda a: a[None, ...], new_gkv),
            jax.tree.map(lambda a: a[None, ...], new_slots),
            next_tokens,
            next_meta,
        )

    sh = P("tp")
    rep = P()
    if has_dspark:
        def _body_d(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w,
            gkv, slots, dw, dkv, packed_meta,
        ):
            return _run_plain(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w, gkv, slots, packed_meta, dw=dw, dkv=dkv,
            )

        in_specs = (sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, rep)
        return jax.jit(
            jax.shard_map(_body_d, mesh=mesh, in_specs=in_specs, out_specs=(sh, sh, sh, rep, rep), check_vma=False),
            donate_argnums=(9, 10, 12),
        )

    def _body_p(
        token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
        swa_w, glob_w, moe_w,
        gkv, slots, packed_meta,
    ):
        return _run_plain(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w, gkv, slots, packed_meta,
        )

    in_specs = (sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, rep)
    return jax.jit(
        jax.shard_map(_body_p, mesh=mesh, in_specs=in_specs, out_specs=(sh, sh, rep, rep), check_vma=False),
        donate_argnums=(9, 10),
    )


def _dspark_draft7_core(
    token_embd: jax.Array,
    token_embd_norm: jax.Array,
    lm_head_i8: jax.Array,
    lm_head_sc: jax.Array,
    dw,
    dkv: DSparkSlotKVStateV3,
    anchor_tokens: jax.Array,
    anchor_pos: jax.Array,
    slot_ids: jax.Array,
    block_tables: jax.Array,
    *,
    rope_freq_base: float,
    final_logit_softcapping: float,
    unpadded_vocab_size: int,
    global_num_splits: int = 1,
    shared_prefix_pages: int | jax.Array = 0,
    stochastic_mode: str = "greedy",
    temps: jax.Array | None = None,
    top_ps: jax.Array | None = None,
    draft_key: jax.Array | None = None,
    compute_confidences: bool = False,
    ici_wire_mode: str = "bf16",
    gumbel_draft7_override: jax.Array | None = None,
    draft_depth: int = 7,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None]:
    """Per-chip 5-layer Tuned DSpark (fused W8A8 + 2-way online softmax) + `draft_depth`-step Markov head."""
    draft_k = int(draft_depth)
    if draft_k < 1 or draft_k > 15:
        raise ValueError(f"draft_depth must be in [1, 15], got {draft_k}")
    rank = jax.lax.axis_index("tp")
    v_loc = int(token_embd.shape[0])
    bsz = anchor_tokens.shape[0]
    block = draft_k + 1
    ds_ntok = bsz * block
    scale = 1.0 / math.sqrt(HEAD_DIM)
    d_ff = int(dw.w_gate_up_i8.shape[-1]) // 2

    def _ds_psum_tp(arr: jax.Array) -> jax.Array:
        if ici_wire_mode == "bf16" or (ici_wire_mode == "auto" and ds_ntok < 32):
            return jax.lax.psum(arr, axis_name="tp")
        return ici_lowbit_psum_v3(arr, axis_name="tp", mode=ici_wire_mode)

    # 1. Build 8-token input block: [rms_norm(tok_embd[anchor]), mask_embd x 7]
    v_start = rank * v_loc
    loc_id = anchor_tokens - v_start
    in_s = (loc_id >= 0) & (loc_id < v_loc)
    emb_loc = jnp.where(in_s[:, None], token_embd[jnp.where(in_s, loc_id, 0)], jnp.bfloat16(0.0))
    anc_emb = _rms_norm(jax.lax.psum(emb_loc, axis_name="tp"), token_embd_norm, RMS_NORM_EPS)  # (B, D)
    masks = jnp.broadcast_to(dw.mask_embd[None, None, :], (bsz, block - 1, HIDDEN_SIZE))
    cur = jnp.concatenate([anc_emb[:, None, :], masks], axis=1)  # (B, 8, D)
    blk_pos = anchor_pos[:, None] + jnp.arange(block, dtype=jnp.int32)[None, :]  # (B, 8)

    ctx_pos_swa = dkv.ctx_pos_swa[slot_ids]    # (B, swa_ctx)
    ctx_valid_swa = (
        (ctx_pos_swa >= 0)
        & (ctx_pos_swa < anchor_pos[:, None])
        & ((anchor_pos[:, None] - ctx_pos_swa) <= SLIDING_WINDOW_SIZE)
    )
    f_rnn = dkv.last_f_rnn[slot_ids]  # (B, D) bf16 (resident on TPU!)

    # 2. 5 Dense Transformer Layers with Pallas W8A8 Linears + VMEM RoPE + Full-Context Paged Layer 2
    for il in range(5):
        res = cur
        h = _rms_norm(cur, dw.attn_norm[il], RMS_NORM_EPS)
        qkv = w8a8_dense_pallas_v3(h, dw.w_qkv_i8, dw.w_qkv_sc, layer_idx=il)
        q_raw = qkv[..., 0:1536].reshape(bsz, block, 12, HEAD_DIM)
        k_raw = qkv[..., 1536:1792].reshape(bsz, block, 2, HEAD_DIM)
        v_blk = qkv[..., 1792:2048].reshape(bsz, block, 2, HEAD_DIM)
        q, k_blk = dspark_qk_rms_rope_v3(
            q_raw, k_raw, dw.q_norm[il], dw.k_norm[il], blk_pos,
            freq_base=rope_freq_base, eps=RMS_NORM_EPS,
        )

        if il in _DSPARK_LOCAL_IDX:
            swa_i = _DSPARK_LOCAL_IDX[il]
            k_ctx_l = dkv.k_ctx_swa[swa_i, slot_ids]  # (B, 2, swa_ctx, 128) bf16
            v_ctx_l = dkv.v_ctx_swa[swa_i, slot_ids]
            a_out = dspark_two_way_attn_v3(
                q, k_blk, v_blk, k_ctx_l, v_ctx_l, ctx_valid_swa,
                scale=scale, flatten_heads=True,
            )  # (B, block, 1536) bf16
        else:
            a_out = dspark_paged_two_way_attn_v3(
                q,
                k_blk,
                v_blk,
                dkv.k_pages_glob,
                dkv.v_pages_glob,
                dkv.k_scales_glob,
                dkv.v_scales_glob,
                block_tables,
                anchor_pos,
                num_splits=global_num_splits,
                shared_prefix_pages=shared_prefix_pages,
                scale=scale,
                flatten_heads=True,
            )  # (B, block, 1536) bf16

        o_loc = w8a8_dense_pallas_v3(a_out, dw.w_o_i8, dw.w_o_sc, layer_idx=il)
        o_sum = _ds_psum_tp(o_loc)
        cur = (res.astype(jnp.float32) + o_sum.astype(jnp.float32)).astype(jnp.bfloat16)

        res2 = cur
        h2 = _rms_norm(cur, dw.ffn_norm[il], RMS_NORM_EPS)
        gu = w8a8_dense_pallas_v3(h2, dw.w_gate_up_i8, dw.w_gate_up_sc, layer_idx=il, out_dtype=jnp.float32)
        ffn_act = (jax.nn.silu(gu[..., :d_ff]) * gu[..., d_ff:]).astype(jnp.bfloat16)
        d_loc = w8a8_dense_pallas_v3(ffn_act, dw.w_down_i8, dw.w_down_sc, layer_idx=il)
        d_sum = _ds_psum_tp(d_loc)
        cur = (res2.astype(jnp.float32) + d_sum.astype(jnp.float32)).astype(jnp.bfloat16)

    hidden = _rms_norm(cur, dw.output_norm, RMS_NORM_EPS)[:, 1:, :]  # (B, draft_k, D)

    # 3. Precompute base logits (B, draft_k, V_loc) via W8A8 lm_head & Markov context projection
    base_logits = _w8a8_dense_linear_f32(hidden, lm_head_i8, lm_head_sc)  # (B, draft_k, V_loc) f32
    f_rnn_b = jnp.broadcast_to(f_rnn[:, None, :], (bsz, draft_k, HIDDEN_SIZE))
    ctx_in = jnp.concatenate([hidden, f_rnn_b], axis=-1).astype(jnp.bfloat16)  # (B, draft_k, 9216)
    ctx_proj = (
        jnp.dot(ctx_in, dw.joint_proj_ctx_w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        + dw.joint_proj_b[None, None, :]
    )

    # 4. Exact 7-step Recurrent Markov Head (`dflash.cpp` L689-725)
    global_v = rank * v_loc + jnp.arange(v_loc, dtype=jnp.int32)
    cap = final_logit_softcapping
    init_state = jnp.zeros((bsz, 256), dtype=jnp.float32)

    if stochastic_mode == "greedy":
        def _markov_step_greedy(carry, step_idx):
            state, prev_tok = carry  # state: (B, 256) f32, prev_tok: (B,) i32
            w1_prev = dw.markov_w1[prev_tok].astype(jnp.float32)  # (B, 256)
            step_in = jnp.concatenate([state, w1_prev], axis=-1).astype(jnp.bfloat16)  # (B, 512)
            j_all = (
                jnp.dot(step_in, dw.joint_proj_step_w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
                + ctx_proj[:, step_idx, :]
            )
            gate = jax.nn.sigmoid(j_all[:, :256])
            cand = jnp.tanh(j_all[:, 256:512])
            state_new = cand + gate * (state - cand)
            latent = jnp.tanh(j_all[:, 512:768]).astype(jnp.bfloat16)
            bias_loc = (
                jnp.dot(latent, dw.fold_w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
                + dw.fold_b.astype(jnp.float32)[None, :]
            )
            logits_loc = base_logits[:, step_idx, :] + bias_loc
            if cap > 0.0:
                logits_loc = cap * jnp.tanh(logits_loc / cap)
            valid_v = global_v[None, :] < unpadded_vocab_size
            logits_loc = jnp.where(valid_v, logits_loc, NEG_INF)
            loc_mv = jnp.max(logits_loc, axis=-1)
            loc_mi = rank * v_loc + jnp.argmax(logits_loc, axis=-1).astype(jnp.int32)
            av, ai = all_gather_f32_i32_tp(loc_mv, loc_mi, axis_name="tp", axis=-1)
            m_glob = jnp.max(av, axis=-1)
            next_tok = jnp.take_along_axis(ai, jnp.argmax(av, axis=-1, keepdims=True), axis=-1)[:, 0]
            if compute_confidences:
                exp_loc = jnp.where(valid_v, jnp.exp2((logits_loc - m_glob[:, None]) * LOG2E), 0.0)
                z_glob = jnp.maximum(jax.lax.psum(jnp.sum(exp_loc, axis=-1), axis_name="tp"), 1e-12)
                top1_conf = 1.0 / z_glob
                return (state_new, next_tok), (next_tok, top1_conf)
            return (state_new, next_tok), next_tok

        _, out_g = jax.lax.scan(
            _markov_step_greedy, (init_state, anchor_tokens), jnp.arange(draft_k, dtype=jnp.int32), unroll=draft_k
        )
        if compute_confidences:
            draft_toks, conf_g = out_g
            return draft_toks.T, None, None, None, conf_g.T
        return out_g.T, None, None, None, None  # (B, draft_k) int32

    if stochastic_mode not in ("full_vocab", "top_p"):
        raise AssertionError(f"Unsupported stochastic_mode={stochastic_mode!r}")
    # Top-64 Candidate Leviathan Proposal (`dflash.cpp:735`, `speculative.cpp:1659` `draw_k = 64`):
    # Tuned DSpark was trained strictly on the teacher's top-64 tokens (`train_dspark.py` `tk_ids`
    # of size 64); its 199,994 tail logits are unsupervised. Proposing strictly from the renormalized
    # global top-64 draft candidates (`q(v) = 0` outside top-64) while verifying against the exact
    # full-200,058-vocab target `p(v)` with residual `max(0, p(v) - q_64(v))` preserves 100% exact
    # target sampling (`min(p, q_64) + max(0, p - q_64) == p` identically for all 200,058 tokens)
    # and eliminates unsupervised tail draws from poisoning the 7-step Markov chain.
    assert temps is not None and (draft_key is not None or gumbel_draft7_override is not None)
    if stochastic_mode == "top_p":
        assert top_ps is not None
    k_loc_cand = min(64, v_loc)
    k_cand_max = 64
    b_1d = jnp.arange(bsz, dtype=jnp.int32)
    is_greedy = temps <= 1e-5
    safe_t = jnp.where(is_greedy, 1.0, temps)[:, None]  # (B, 1)
    if (
        gumbel_draft7_override is not None
        and gumbel_draft7_override.ndim == 3
        and gumbel_draft7_override.shape[:2] == (draft_k, bsz)
        and gumbel_draft7_override.shape[2] >= k_cand_max
    ):
        gumbel_cand7 = gumbel_draft7_override[:, :, :k_cand_max]
    else:
        assert draft_key is not None
        u_cand7 = jax.random.uniform(
            draft_key, (draft_k, bsz, k_cand_max), dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7
        )
        gumbel_cand7 = -jnp.log(-jnp.log(u_cand7))

    ctx_steps = jnp.swapaxes(ctx_proj, 0, 1)      # (draft_k, B, 768) f32
    base_steps = jnp.swapaxes(base_logits, 0, 1)  # (draft_k, B, V_loc) f32
    valid_v = global_v[None, :] < unpadded_vocab_size

    def _markov_step_top64_candidate(carry, step_inputs):
        ctx_step, base_step, g_step = step_inputs
        state, prev_tok = carry
        w1_prev = dw.markov_w1[prev_tok].astype(jnp.float32)
        step_in = jnp.concatenate([state, w1_prev], axis=-1).astype(jnp.bfloat16)
        j_all = (
            jnp.dot(step_in, dw.joint_proj_step_w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
            + ctx_step
        )
        gate = jax.nn.sigmoid(j_all[:, :256])
        cand = jnp.tanh(j_all[:, 256:512])
        state_new = cand + gate * (state - cand)
        latent = jnp.tanh(j_all[:, 512:768]).astype(jnp.bfloat16)
        bias_loc = (
            jnp.dot(latent, dw.fold_w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
            + dw.fold_b.astype(jnp.float32)[None, :]
        )
        logits_loc = base_step + bias_loc
        if cap > 0.0:
            logits_loc = cap * jnp.tanh(logits_loc / cap)
        logits_loc = jnp.where(valid_v, logits_loc, NEG_INF)

        lv, li = jax.lax.top_k(logits_loc, k_loc_cand)
        gi = rank * v_loc + li.astype(jnp.int32)
        av, ai = all_gather_f32_i32_tp(lv, gi, axis_name="tp", axis=-1, tiled=True)  # (B, 4 * k_loc_cand)
        k_eff = min(64, int(av.shape[-1]))
        qv_64, top_idx_64 = jax.lax.top_k(av, k_eff)                                 # (B, k_eff), sorted desc
        qi_64 = jnp.take_along_axis(ai, top_idx_64, axis=-1)                         # (B, k_eff)
        greedy_tok = qi_64[:, 0]

        valid_64 = qv_64 > (NEG_INF * 0.5)
        q_scaled = jnp.where(valid_64, (qv_64 - qv_64[:, :1]) / safe_t, NEG_INF)
        q_raw = jnp.where(valid_64, jnp.exp(q_scaled), 0.0)
        q_raw = q_raw / jnp.maximum(jnp.sum(q_raw, axis=-1, keepdims=True), 1e-12)

        if stochastic_mode == "top_p":
            assert top_ps is not None
            q_cdf_excl = jnp.cumsum(q_raw, axis=-1) - q_raw
            q_keep = (q_cdf_excl < top_ps[:, None]) | (jnp.arange(k_eff, dtype=jnp.int32)[None, :] == 0)
            q_dist = jnp.where(q_keep & valid_64, q_raw, 0.0)
            q_dist = q_dist / jnp.maximum(jnp.sum(q_dist, axis=-1, keepdims=True), 1e-12)
        else:
            q_dist = q_raw

        g_eff = g_step[:, :k_eff]
        cand_score = jnp.where(
            q_dist > 0.0,
            jnp.log(jnp.maximum(q_dist, 1e-30)) + g_eff,
            NEG_INF,
        )
        d_pick = jnp.argmax(cand_score, axis=-1)
        sampled_tok = qi_64[b_1d, d_pick]
        next_tok = jnp.where(is_greedy, greedy_tok, sampled_tok)
        q_prob = jnp.where(is_greedy, 1.0, q_dist[b_1d, d_pick])
        return (state_new, next_tok), (next_tok, q_prob, q_dist, qi_64)

    _, (draft_toks, q_probs, q_dists, q_ids) = jax.lax.scan(
        _markov_step_top64_candidate,
        (init_state, anchor_tokens),
        (ctx_steps, base_steps, gumbel_cand7),
        unroll=draft_k,
    )
    q_dists_sw = jnp.swapaxes(q_dists, 0, 1)  # (B, draft_k, k_eff) f32
    conf7_cand = q_dists_sw[:, :, 0] if compute_confidences else None
    return (
        draft_toks.T,                         # (B, draft_k) i32
        q_probs.T,                            # (B, draft_k) f32
        q_dists_sw,                           # (B, draft_k, 64) f32
        jnp.swapaxes(q_ids, 0, 1),            # (B, draft_k, 64) i32
        conf7_cand,
    )


def _make_fused_dspark_step_fn(
    mesh: Mesh,
    *,
    num_layers: int,
    group_size: int,
    log_scale_floor: int,
    log_scale_alpha: float,
    situ_beta: float,
    situ_linear_beta: float,
    qk_clip: float,
    rel_clip_thr: float,
    route_scale: float,
    final_logit_softcapping: float,
    unpadded_vocab_size: int,
    moe_max_tiles: int,
    dspark_rope_freq_base: float,
    dspark_final_logit_softcapping: float,
    dspark_unpadded_vocab_size: int,
    global_num_splits: int = 16,
    stochastic_mode: str = "greedy",
    enable_adaptive_verify: bool = False,
    enable_shared_prefix: bool = False,
    ici_wire_mode: str = "bf16",
    draft_depth: int = 7,
    stop_token_ids: tuple[int, ...] = (),
    quest_top_k_pages: int | None = None,
    quest_min_context_tokens: int = 0,
):
    """Single compiled 4-chip TPU step: draft K -> verify K+1 -> accept -> post-accept scatter -> DSpark commit."""
    if stochastic_mode not in ("greedy", "full_vocab", "top_p"):
        raise ValueError(f"Unsupported stochastic_mode={stochastic_mode!r}")
    draft_k = int(draft_depth)
    if draft_k < 1 or draft_k > 15:
        raise ValueError(f"draft_depth must be in [1, 15], got {draft_k}")
    verify_q = draft_k + 1
    meta_c_base = 4 + 2 * verify_q
    meta_hdr = meta_c_base + 5
    num_blocks = num_layers // N_LAYERS_PER_ATTN_RES_BLOCK

    def _run_fused(
        token_embd,
        token_embd_norm,
        output_res_query,
        output_norm,
        lm_head_i8,
        lm_head_sc,
        swa_w,
        glob_w,
        moe_w,
        gkv,
        slots,
        dw,
        dkv,
        packed_meta,      # (B, meta_hdr + max_pages) i32 (single host->TPU transfer!)
        anchor_only,      # () bool scalar: True folds plain 1-token anchor-only decode into fused verify!
    ):
        token_embd = token_embd[0]
        token_embd_norm = token_embd_norm[0]
        output_res_query = output_res_query[0]
        output_norm = output_norm[0]
        lm_head_i8 = lm_head_i8[0]
        lm_head_sc = lm_head_sc[0]
        swa_w = jax.tree.map(lambda a: a[0], swa_w)
        glob_w = jax.tree.map(lambda a: a[0], glob_w)
        moe_w = jax.tree.map(lambda a: a[0], moe_w)
        gkv = jax.tree.map(lambda a: a[0], gkv)
        slots = jax.tree.map(lambda a: a[0], slots)
        dw = jax.tree.map(lambda a: a[0], dw)
        dkv = jax.tree.map(lambda a: a[0], dkv)
        anchor_only_b = jnp.asarray(anchor_only, dtype=jnp.bool_)

        anchor_tokens = packed_meta[:, 0]
        anchor_pos = packed_meta[:, 1]
        slot_ids = packed_meta[:, 2]
        valid_batch = packed_meta[:, 3] != 0
        write_phys8 = packed_meta[:, 4 : 4 + verify_q]
        write_offs8 = packed_meta[:, 4 + verify_q : meta_c_base]
        temps = (
            jax.lax.bitcast_convert_type(packed_meta[:, meta_c_base + 0], jnp.float32)
            if stochastic_mode != "greedy"
            else None
        )
        top_ps = (
            jax.lax.bitcast_convert_type(packed_meta[:, meta_c_base + 1], jnp.float32)
            if stochastic_mode != "greedy"
            else None
        )
        rng_seed = (
            jax.lax.bitcast_convert_type(packed_meta[0, meta_c_base + 2], jnp.uint32)
            if stochastic_mode != "greedy"
            else None
        )
        min_survival = (
            jax.lax.bitcast_convert_type(packed_meta[0, meta_c_base + 3], jnp.float32)
            if enable_adaptive_verify
            else 0.0
        )
        shared_prefix_pages = packed_meta[0, meta_c_base + 4] if enable_shared_prefix else 0
        block_tables = packed_meta[:, meta_hdr:]

        v_loc = int(token_embd.shape[0])
        bsz = anchor_tokens.shape[0]
        b_1d = jnp.arange(bsz, dtype=jnp.int32)

        if stochastic_mode != "greedy":
            assert rng_seed is not None
            k_draft, k_acc, k_res = jax.random.split(jax.random.key(rng_seed, impl="rbg"), 3)
        else:
            k_draft = k_acc = k_res = None

        # 1. On-device 5-layer Tuned DSpark + `draft_k`-step Markov draft (reads `dkv.last_f_rnn` on-device!)
        draft7, q_draft7, q_aux7, q_ids7, conf7 = _dspark_draft7_core(
            token_embd,
            token_embd_norm,
            lm_head_i8,
            lm_head_sc,
            dw,
            dkv,
            anchor_tokens,
            anchor_pos,
            slot_ids,
            block_tables,
            rope_freq_base=dspark_rope_freq_base,
            final_logit_softcapping=dspark_final_logit_softcapping,
            unpadded_vocab_size=dspark_unpadded_vocab_size,
            global_num_splits=global_num_splits,
            shared_prefix_pages=(shared_prefix_pages if enable_shared_prefix else 0),
            stochastic_mode=stochastic_mode,
            temps=temps,
            top_ps=top_ps,
            draft_key=k_draft,
            compute_confidences=enable_adaptive_verify,
            ici_wire_mode=ici_wire_mode,
            draft_depth=draft_k,
        )  # draft7: (B, draft_k) i32

        anchor_slot_mask = (jnp.arange(verify_q, dtype=jnp.int32) == jnp.int32(0))[None, :]
        anchor_valid_tok = valid_batch[:, None] & anchor_slot_mask
        if enable_adaptive_verify and conf7 is not None:
            adaptive_verify_tok = build_in_graph_verify_mask(
                valid_batch, conf7, min_survival=min_survival
            )  # (B, verify_q) bool
            valid_verify_tok = jnp.where(anchor_only_b, anchor_valid_tok, adaptive_verify_tok)
        else:
            valid_verify_tok = jnp.where(
                anchor_only_b,
                anchor_valid_tok,
                jnp.broadcast_to(valid_batch[:, None], (bsz, verify_q)),
            )

        # 2. Assemble `verify_q`-token target verification inputs directly on-device
        toks8 = jnp.concatenate([anchor_tokens[:, None], draft7], axis=1)           # (B, verify_q)
        qpos8 = anchor_pos[:, None] + jnp.arange(verify_q, dtype=jnp.int32)[None, :]  # (B, verify_q)
        seq_lens = anchor_pos + jnp.where(anchor_only_b, jnp.int32(1), jnp.int32(verify_q))  # (B,)

        # 3. 48-layer target verify-8 (`update_conv_slots=False`, `update_swa_slots=False`!)
        (
            new_gkv, new_slots, greedy8, top_vals, top_ids,
            taps8, ck_h, cv_h, cap_h, cfp_h, swa_kv_deltas, logits_loc8,
        ) = _target_forward_core(
            token_embd,
            token_embd_norm,
            output_res_query,
            output_norm,
            lm_head_i8,
            lm_head_sc,
            swa_w,
            glob_w,
            moe_w,
            gkv,
            slots,
            toks8,
            qpos8,
            slot_ids,
            valid_batch,
            block_tables,
            seq_lens,
            write_phys8,
            write_offs8,
            num_blocks=num_blocks,
            num_layers=num_layers,
            v_loc=v_loc,
            group_size=group_size,
            log_scale_floor=log_scale_floor,
            log_scale_alpha=log_scale_alpha,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            qk_clip=qk_clip,
            rel_clip_thr=rel_clip_thr,
            route_scale=route_scale,
            final_logit_softcapping=final_logit_softcapping,
            unpadded_vocab_size=unpadded_vocab_size,
            moe_max_tiles=moe_max_tiles,
            is_prefill=False,
            global_num_splits=global_num_splits,
            compute_topk=(stochastic_mode == "top_p"),
            return_logits_loc=(stochastic_mode == "full_vocab"),
            update_conv_slots=False,
            update_swa_slots=False,
            valid_tok_mask=valid_verify_tok,
            shared_prefix_pages=shared_prefix_pages if enable_shared_prefix else 0,
            ici_wire_mode=ici_wire_mode,
            quest_top_k_pages=quest_top_k_pages,
            quest_min_context_tokens=quest_min_context_tokens,
        )

        # 4. On-device exact verification (greedy OR zero-top_k full_vocab OR top-256 top_p Leviathan!)
        # When `anchor_only_b` is True, `valid_verify_tok[:, 1:]` is False so `accepted_drafts` is
        # forced to 0 (`n_accepts == 1`) and `has_rej` is False -> slot 0 emits the exact unmodified
        # target token (greedy / full_vocab / top_p) and KV/ShortConv/DSpark commit only slot 0!
        if stochastic_mode == "greedy":
            matches = (greedy8[:, :draft_k] == draft7)                                  # (B, draft_k)
            matches, n_accepts = apply_trimmed_verify_rejection(matches, valid_verify_tok)
            accepted_drafts = n_accepts - 1
            emitted8 = jnp.concatenate([draft7, jnp.zeros((bsz, 1), dtype=jnp.int32)], axis=1)
            emitted8 = emitted8.at[b_1d, accepted_drafts].set(greedy8[b_1d, accepted_drafts])
        elif stochastic_mode == "full_vocab":
            # Full-200,058-vocab distributed Gumbel-max Leviathan verification against Top-64 candidate `q_64`!
            assert (
                logits_loc8 is not None
                and q_draft7 is not None
                and q_aux7 is not None
                and q_ids7 is not None
            )
            assert temps is not None and k_acc is not None and k_res is not None
            rank = jax.lax.axis_index("tp")
            q_probs64 = q_aux7                                                          # (B, draft_k, K_cand) f32
            q_ids64 = q_ids7                                                            # (B, draft_k, K_cand) i32
            is_greedy = temps <= 1e-5                                                   # (B,)
            safe_t = jnp.where(is_greedy, 1.0, temps)[:, None, None]                    # (B, 1, 1)

            valid_v8 = logits_loc8 > (NEG_INF * 0.5)                                    # (B, verify_q, V_loc)
            scaled8 = jnp.where(valid_v8, logits_loc8 / safe_t, NEG_INF)
            m_loc8 = jnp.max(scaled8, axis=-1)                                          # (B, verify_q)
            m_glob8 = jax.lax.pmax(m_loc8, axis_name="tp")                              # (B, verify_q)
            exp_loc8 = jnp.exp2((scaled8 - m_glob8[..., None]) * LOG2E)
            exp_loc8 = jnp.where(valid_v8, exp_loc8, 0.0)

            loc_d = draft7 - rank * v_loc                                               # (B, draft_k) i32
            in_s = (loc_d >= 0) & (loc_d < v_loc)                                       # (B, draft_k) bool
            j_7 = jnp.arange(draft_k, dtype=jnp.int32)[None, :]                         # (1, draft_k)
            exp_d_loc7 = jnp.where(
                in_s,
                exp_loc8[b_1d[:, None], j_7, jnp.where(in_s, loc_d, 0)],
                0.0,
            )                                                                           # (B, draft_k) f32
            exp_d_loc8 = jnp.pad(exp_d_loc7, ((0, 0), (0, 1)))                          # (B, verify_q) f32
            sum_exp_loc8 = jnp.sum(exp_loc8, axis=-1)                                   # (B, verify_q) f32
            packed8 = jax.lax.psum(jnp.stack([sum_exp_loc8, exp_d_loc8], axis=0), axis_name="tp")
            z_glob8 = jnp.maximum(packed8[0], 1e-12)                                    # (B, verify_q) f32
            p_loc8 = exp_loc8 / z_glob8[..., None]                                      # (B, verify_q, V_loc) f32
            p_draft = packed8[1, :, :draft_k] / z_glob8[:, :draft_k]                    # (B, draft_k) f32

            acc_prob = jnp.minimum(1.0, p_draft / jnp.maximum(q_draft7, 1e-12))         # (B, draft_k)
            u_acc = jax.random.uniform(k_acc, (bsz, draft_k), dtype=jnp.float32)
            matches_stoch = u_acc < acc_prob
            matches_greedy = (greedy8[:, :draft_k] == draft7)
            matches = jnp.where(is_greedy[:, None], matches_greedy, matches_stoch)      # (B, draft_k)
            matches, n_accepts = apply_trimmed_verify_rejection(matches, valid_verify_tok)
            accepted_drafts = n_accepts - 1
            has_rej = is_residual_rejection_v3(accepted_drafts, valid_verify_tok)

            # Exact Leviathan residual (`max(0, p_k(v) - q_64(v))` on rejection, `p_k(v)` on full accept):
            # Tokens outside DSpark's top-64 have `q_64(v) = 0` and keep 100% of `p_k(v)` (`sampling.cpp:1287`).
            p_k_loc = p_loc8[b_1d, accepted_drafts, :]                                  # (B, V_loc) f32
            rej_step = jnp.minimum(accepted_drafts, draft_k - 1)                        # (B,) i32
            q_cand_p = q_probs64[b_1d, rej_step, :].astype(jnp.float32)                 # (B, K_cand) f32
            q_cand_id = q_ids64[b_1d, rej_step, :]                                      # (B, K_cand) i32
            loc_q_id = q_cand_id - rank * v_loc                                         # (B, K_cand) i32
            in_chip = (loc_q_id >= 0) & (loc_q_id < v_loc) & has_rej[:, None]
            safe_loc_id = jnp.where(in_chip, loc_q_id, jnp.int32(0))
            delta_q = jnp.where(in_chip, q_cand_p, jnp.float32(0.0))
            p_sub_loc = p_k_loc.at[b_1d[:, None], safe_loc_id].add(-delta_q)
            p_res_loc = jnp.where(has_rej[:, None], jnp.maximum(0.0, p_sub_loc), p_k_loc)
            res_sum = jax.lax.psum(jnp.sum(p_res_loc, axis=-1), axis_name="tp")         # (B,) f32
            p_final_loc = jnp.where(res_sum[:, None] > 1e-12, p_res_loc, p_k_loc)       # (B, V_loc) f32

            chip_res_key = jax.random.fold_in(k_res, rank)
            u_res = jax.random.uniform(
                chip_res_key, p_final_loc.shape, dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7
            )
            g_res_loc = -jnp.log(-jnp.log(u_res))
            res_score = jnp.where(
                p_final_loc > 0.0,
                jnp.log(jnp.maximum(p_final_loc, 1e-30)) + g_res_loc,
                NEG_INF,
            )
            loc_rv = jnp.max(res_score, axis=-1)                                        # (B,) f32
            loc_ri = rank * v_loc + jnp.argmax(res_score, axis=-1).astype(jnp.int32)    # (B,) i32
            all_rv, all_ri = all_gather_f32_i32_tp(loc_rv, loc_ri, axis_name="tp", axis=-1)
            sampled_final = jnp.take_along_axis(
                all_ri, jnp.argmax(all_rv, axis=-1, keepdims=True), axis=-1
            )[:, 0]

            final_tok = jnp.where(is_greedy, greedy8[b_1d, accepted_drafts], sampled_final)
            emitted8 = jnp.concatenate([draft7, jnp.zeros((bsz, 1), dtype=jnp.int32)], axis=1)
            emitted8 = emitted8.at[b_1d, accepted_drafts].set(final_tok)
        else:
            assert top_vals is not None and top_ids is not None
            assert temps is not None and top_ps is not None and rng_seed is not None
            q_nuc7 = q_aux7
            k_total = int(top_vals.shape[-1])
            is_greedy = temps <= 1e-5                                                   # (B,)
            safe_t = jnp.where(is_greedy, 1.0, temps)[:, None, None]                    # (B, 1, 1)

            v_f32 = top_vals.astype(jnp.float32)                                        # (B, verify_q, K)
            order = jnp.argsort(-v_f32, axis=-1)
            v_s = jnp.take_along_axis(v_f32, order, axis=-1)
            ids_s = jnp.take_along_axis(top_ids, order, axis=-1)
            scaled = (v_s - v_s[..., :1]) / safe_t
            scaled = jnp.where(v_s > (NEG_INF * 0.5), scaled, -1e9)
            p_raw = jnp.exp(scaled)
            p_raw = p_raw / jnp.maximum(jnp.sum(p_raw, axis=-1, keepdims=True), 1e-12)
            cdf_excl = jnp.cumsum(p_raw, axis=-1) - p_raw
            keep = (cdf_excl < top_ps[:, None, None]) | (jnp.arange(k_total, dtype=jnp.int32)[None, None, :] == 0)
            p_nuc = jnp.where(keep, p_raw, 0.0)
            p_nuc = p_nuc / jnp.maximum(jnp.sum(p_nuc, axis=-1, keepdims=True), 1e-12)  # (B, verify_q, K)

            assert q_draft7 is not None and q_nuc7 is not None and q_ids7 is not None
            assert k_acc is not None and k_res is not None
            p_draft = jnp.sum(
                jnp.where(ids_s[:, :draft_k, :] == draft7[:, :, None], p_nuc[:, :draft_k, :], 0.0),
                axis=-1,
            )                                                                           # (B, draft_k)
            acc_prob = jnp.minimum(1.0, p_draft / jnp.maximum(q_draft7, 1e-12))         # (B, draft_k)
            u_acc = jax.random.uniform(k_acc, (bsz, draft_k), dtype=jnp.float32)
            matches_stoch = u_acc < acc_prob
            matches_greedy = (greedy8[:, :draft_k] == draft7)
            matches = jnp.where(is_greedy[:, None], matches_greedy, matches_stoch)      # (B, draft_k)
            matches, n_accepts = apply_trimmed_verify_rejection(matches, valid_verify_tok)
            accepted_drafts = n_accepts - 1
            has_rej = is_residual_rejection_v3(accepted_drafts, valid_verify_tok)

            p_k = p_nuc[b_1d, accepted_drafts, :]                                       # (B, K)
            ids_k = ids_s[b_1d, accepted_drafts, :]                                     # (B, K)
            rej_step = jnp.minimum(accepted_drafts, draft_k - 1)
            q_nuc_k = q_nuc7[b_1d, rej_step, :]                                         # (B, K)
            q_ids_k = q_ids7[b_1d, rej_step, :]                                         # (B, K)
            q_at_p = jnp.sum(
                jnp.where(q_ids_k[:, None, :] == ids_k[:, :, None], q_nuc_k[:, None, :], 0.0),
                axis=-1,
            )                                                                           # (B, K)
            p_res_unnorm = jnp.where(has_rej[:, None], jnp.maximum(0.0, p_k - q_at_p), p_k)
            res_sum = jnp.sum(p_res_unnorm, axis=-1, keepdims=True)
            p_final = jnp.where(res_sum > 1e-12, p_res_unnorm / jnp.maximum(res_sum, 1e-12), p_k)
            u_res = jax.random.uniform(k_res, (bsz, 1), dtype=jnp.float32)
            cdf_final = jnp.cumsum(p_final, axis=-1)
            last_nz = jnp.max(
                jnp.where(p_final > 0.0, jnp.arange(k_total, dtype=jnp.int32)[None, :], jnp.int32(0)),
                axis=-1,
            )
            pick_idx = jnp.minimum(jnp.sum((cdf_final <= u_res).astype(jnp.int32), axis=-1), last_nz)
            sampled_final = ids_k[b_1d, pick_idx]
            final_tok = jnp.where(is_greedy, greedy8[b_1d, accepted_drafts], sampled_final)

            emitted8 = jnp.concatenate([draft7, jnp.zeros((bsz, 1), dtype=jnp.int32)], axis=1)
            emitted8 = emitted8.at[b_1d, accepted_drafts].set(final_tok)

        bad_verify_tok = greedy8 < 0
        if valid_verify_tok is not None:
            bad_verify_tok &= valid_verify_tok
        row_nonfinite = valid_batch & jnp.any(bad_verify_tok, axis=1)
        emitted8 = jnp.where(row_nonfinite[:, None], jnp.int32(LIVE_NAN_TOKEN_SENTINEL), emitted8)
        emitted8 = jnp.where(valid_batch[:, None], emitted8, jnp.int32(0))
        n_accepts = jnp.where(row_nonfinite, jnp.int32(1), n_accepts)

        # Clamp `n_accepts` at the earliest stop token (`<|content_model_end_sampling|>` / `<|endoftext|>`)
        # BEFORE post-accept KV/ShortConv/DSpark scatter so 0 post-EOS tokens ever enter slot/page state
        # and 100% of completed DSpark turns park cleanly!
        row_ignore_eos = (packed_meta[:, 3] & jnp.int32(2)) != jnp.int32(0)
        if stop_token_ids:
            is_stop = jnp.zeros_like(emitted8, dtype=jnp.bool_)
            for _stid in stop_token_ids:
                is_stop = is_stop | (emitted8 == jnp.int32(_stid))
            is_stop = is_stop & (~row_ignore_eos[:, None])
            j_idx = jnp.arange(verify_q, dtype=jnp.int32)[None, :]
            first_stop_plus1 = jnp.min(
                jnp.where(is_stop, j_idx + jnp.int32(1), jnp.int32(verify_q)),
                axis=1,
            )
            n_accepts = jnp.where(
                valid_batch,
                jnp.minimum(n_accepts, first_stop_plus1),
                jnp.int32(1),
            )
            dspark_hit_stop = jnp.any(
                is_stop & (j_idx < n_accepts[:, None]),
                axis=1,
            )
            dspark_hit_stop |= row_nonfinite
        else:
            dspark_hit_stop = row_nonfinite

        # 5. Post-accept ONLY SWA 1024-slot ring scatter (+ optional 2048-slot Global Near INT8 ring) &
        #    compact ShortConv `[n_accepts : n_accepts + 3]` selection (`-986.6 MB` cluster peak HBM!)
        write_batch = valid_batch & (~row_nonfinite)
        accept_mask = write_batch[:, None] & (jnp.arange(verify_q, dtype=jnp.int32)[None, :] < n_accepts[:, None])
        assert swa_kv_deltas is not None
        if len(swa_kv_deltas) == 8:
            swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40, near_kq_8, near_vq_8, near_ks_8, near_vs_8 = swa_kv_deltas
        else:
            swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40 = swa_kv_deltas
            near_kq_8 = near_vq_8 = near_ks_8 = near_vs_8 = None
        if bsz * verify_q <= 16:
            new_swa_kr, new_swa_vr, new_swa_ks, new_swa_vs, new_swa_ring_pos = update_swa_ring_v3(
                new_slots.swa_k_ring, new_slots.swa_v_ring, new_slots.swa_k_sc, new_slots.swa_v_sc,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, qpos8, accept_mask,
                swa_ring_pos=new_slots.swa_ring_pos,
            )
            if near_kq_8 is not None:
                assert (
                    new_gkv.near_k_ring is not None
                    and new_gkv.near_v_ring is not None
                    and new_gkv.near_k_sc is not None
                    and new_gkv.near_v_sc is not None
                    and new_gkv.near_ring_pos is not None
                    and near_vq_8 is not None
                    and near_ks_8 is not None
                    and near_vs_8 is not None
                )
                upd_nkr, upd_nvr, upd_nks, upd_nvs, upd_nrp = update_swa_ring_v3(
                    new_gkv.near_k_ring, new_gkv.near_v_ring, new_gkv.near_k_sc, new_gkv.near_v_sc,
                    near_kq_8, near_vq_8, near_ks_8, near_vs_8,
                    slot_ids, qpos8, accept_mask,
                    swa_ring_pos=new_gkv.near_ring_pos,
                )
                new_gkv = new_gkv._replace(
                    near_k_ring=upd_nkr,
                    near_v_ring=upd_nvr,
                    near_k_sc=upd_nks,
                    near_v_sc=upd_nvs,
                    near_ring_pos=upd_nrp,
                )
        else:
            new_swa_kr, new_swa_vr, new_swa_ks, new_swa_vs, new_swa_ring_pos = scatter_swa_ring_masked(
                new_slots.swa_k_ring, new_slots.swa_v_ring, new_slots.swa_k_sc, new_slots.swa_v_sc,
                new_slots.swa_ring_pos,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, qpos8, accept_mask,
            )
            if near_kq_8 is not None:
                assert (
                    new_gkv.near_k_ring is not None
                    and new_gkv.near_v_ring is not None
                    and new_gkv.near_k_sc is not None
                    and new_gkv.near_v_sc is not None
                    and new_gkv.near_ring_pos is not None
                    and near_vq_8 is not None
                    and near_ks_8 is not None
                    and near_vs_8 is not None
                )
                upd_nkr, upd_nvr, upd_nks, upd_nvs, upd_nrp = scatter_swa_ring_masked(
                    new_gkv.near_k_ring, new_gkv.near_v_ring, new_gkv.near_k_sc, new_gkv.near_v_sc,
                    new_gkv.near_ring_pos,
                    near_kq_8, near_vq_8, near_ks_8, near_vs_8,
                    slot_ids, qpos8, accept_mask,
                    ring_size=GLOBAL_NEAR_RING_SIZE,
                )
                new_gkv = new_gkv._replace(
                    near_k_ring=upd_nkr,
                    near_v_ring=upd_nvr,
                    near_k_sc=upd_nks,
                    near_v_sc=upd_nvs,
                    near_ring_pos=upd_nrp,
                )

        # If Global KV wrote unaccepted tail slots beyond `n_accepts` that won't be overwritten on a
        # subsequent step? Note next step's `anchor_pos = old_anchor_pos + n_accepts` ALWAYS overwrites
        # `[old_anchor_pos + n_accepts ..]` cleanly and `seq_lens` bounds attention to `< cur_len`!
        final_slots = SessionSlotStatesV3(
            swa_k_ring=new_swa_kr,
            swa_v_ring=new_swa_vr,
            swa_k_sc=new_swa_ks,
            swa_v_sc=new_swa_vs,
            swa_ring_pos=new_swa_ring_pos,
            conv_k=select_accepted_conv_window_v3(new_slots.conv_k, ck_h, slot_ids, n_accepts, write_batch),
            conv_v=select_accepted_conv_window_v3(new_slots.conv_v, cv_h, slot_ids, n_accepts, write_batch),
            conv_attn_post=select_accepted_conv_window_v3(new_slots.conv_attn_post, cap_h, slot_ids, n_accepts, write_batch),
            conv_ffn_post=select_accepted_conv_window_v3(new_slots.conv_ffn_post, cfp_h, slot_ids, n_accepts, write_batch),
        )

        # 6. On-device DSpark KV commit + `last_f_rnn` update ONLY for accepted positions `[0..n_accepts)`!
        final_dkv = _dspark_commit_core(
            dw,
            dkv,
            taps8,
            qpos8,
            slot_ids,
            accept_mask,
            write_phys8,
            write_offs8,
            rope_freq_base=dspark_rope_freq_base,
        )

        # 7. On-device next-step metadata advance (<2 us, masks any EOS row to valid_batch=0!)
        next_meta = advance_dspark_meta_on_device(
            packed_meta,
            emitted8,
            n_accepts,
            verify_q=verify_q,
            page_size=BLOCKSPEC_PAGE_SIZE,
            hit_stop=dspark_hit_stop,
        )

        return (
            jax.tree.map(lambda a: a[None, ...], new_gkv),
            jax.tree.map(lambda a: a[None, ...], final_slots),
            jax.tree.map(lambda a: a[None, ...], final_dkv),
            emitted8,
            n_accepts,
            next_meta,
        )

    sh = P("tp")
    rep = P()
    in_specs = (sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, rep, rep)
    out_specs = (sh, sh, sh, rep, rep, rep)
    _sharded = jax.shard_map(_run_fused, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)

    def _entry(
        token_embd,
        token_embd_norm,
        output_res_query,
        output_norm,
        lm_head_i8,
        lm_head_sc,
        swa_w,
        glob_w,
        moe_w,
        gkv,
        slots,
        dw,
        dkv,
        packed_meta,
        anchor_only=False,
    ):
        return _sharded(
            token_embd,
            token_embd_norm,
            output_res_query,
            output_norm,
            lm_head_i8,
            lm_head_sc,
            swa_w,
            glob_w,
            moe_w,
            gkv,
            slots,
            dw,
            dkv,
            packed_meta,
            jnp.asarray(anchor_only, dtype=jnp.bool_),
        )

    return jax.jit(
        _entry,
        donate_argnums=(9, 10, 12),
    )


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
        max_context: int = 442_368,
        max_slots: int = 32,
        global_kv_pages: int = 1280,
        global_kv_dtype: jnp.dtype = jnp.int8,
        global_kv_mode: str | None = None,
        dspark_ctx_len: int = 4096,
        enable_prefix_cache: bool = True,
        prefix_cache_max_snapshots: int = 512,
        prefix_cache_max_snapshot_bytes: int = 32 * 1024**3,
        prefix_snapshot_stride_pages: int = 4,
        enable_turn_parking: bool = True,
        idle_offload_ttl_s: float | None = 1800.0,
        host_kv_budget_bytes: int = 0,
        host_warm_ttl_s: float = 14400.0,
        kv_disk_cache_dir: str | None = None,
        kv_disk_budget_bytes: int = 256 * 1024**3,
        ici_wire_mode: str = "bf16",
        enable_adaptive_verify: bool | None = False,
        adaptive_min_survival: float = 0.15,
        async_prefix_snapshots: bool = True,
        async_turn_parking: bool = True,
        shard_post_conv: bool = False,
        draft_depth: int = 7,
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
            from models.inkling2_small.kernels.moe_mixed_w3w4 import unpack_w3_bitplane_i8
            from models.inkling2_small.kernels.w3a8_odd4_fused_pallas import (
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
        self._reset_slot_fn = self._build_reset_slot_fn()
        self._reset_gkv_near_slot_fn = (
            self._build_reset_gkv_near_slot_fn() if is_hyb else None
        )
        self._reset_dkv_slot_fn = self._build_reset_dkv_slot_fn() if self.dkv is not None else None
        self._extract_slot_fn = self._build_extract_slot_fn()
        self._restore_slot_fn = self._build_restore_slot_fn()
        self._extract_gkv_near_slot_fn = (
            self._build_extract_gkv_near_slot_fn() if is_hyb else None
        )
        self._restore_gkv_near_slot_fn = (
            self._build_restore_gkv_near_slot_fn() if is_hyb else None
        )
        self._extract_dkv_slot_fn = self._build_extract_dkv_slot_fn() if self.dkv is not None else None
        self._restore_dkv_slot_fn = self._build_restore_dkv_slot_fn() if self.dkv is not None else None
        self._fused_restore_boundary_fn = (
            self._build_fused_restore_boundary_fn() if self.dkv is not None else None
        )
        self._extract_gkv_page_fn = self._build_extract_gkv_page_fn()
        self._restore_gkv_page_fn = self._build_restore_gkv_page_fn()
        self._extract_dkv_page_fn = self._build_extract_dkv_page_fn() if self.dkv is not None else None
        self._restore_dkv_page_fn = self._build_restore_dkv_page_fn() if self.dkv is not None else None
        self._reset_quest_page_fn = (
            self._build_reset_quest_page_fn() if self.quest_top_k_pages is not None else None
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

    def _build_reset_slot_fn(self):
        def _body(slots, slot_id):
            slots = jax.tree.map(lambda a: a[0], slots)
            slots = SessionSlotStatesV3(
                swa_k_ring=slots.swa_k_ring,
                swa_v_ring=slots.swa_v_ring,
                swa_k_sc=slots.swa_k_sc,
                swa_v_sc=slots.swa_v_sc,
                swa_ring_pos=slots.swa_ring_pos.at[slot_id].set(jnp.int32(-1)),
                conv_k=slots.conv_k.at[:, slot_id].set(jnp.bfloat16(0.0)),
                conv_v=slots.conv_v.at[:, slot_id].set(jnp.bfloat16(0.0)),
                conv_attn_post=slots.conv_attn_post.at[:, slot_id].set(jnp.bfloat16(0.0)),
                conv_ffn_post=slots.conv_ffn_post.at[:, slot_id].set(jnp.bfloat16(0.0)),
            )
            return jax.tree.map(lambda a: a[None, ...], slots)

        return jax.jit(
            jax.shard_map(_body, mesh=self.mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False),
            donate_argnums=(0,),
        )

    def _build_reset_dkv_slot_fn(self):
        def _body(dkv, slot_id):
            dkv = jax.tree.map(lambda a: a[0], dkv)
            dkv = dkv._replace(
                ctx_pos_swa=dkv.ctx_pos_swa.at[slot_id].set(jnp.int32(-1)),
                last_f_rnn=dkv.last_f_rnn.at[slot_id].set(jnp.bfloat16(0.0)),
            )
            return jax.tree.map(lambda a: a[None, ...], dkv)

        return jax.jit(
            jax.shard_map(_body, mesh=self.mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False),
            donate_argnums=(0,),
        )

    def _build_extract_slot_fn(self):
        def _body(slots, slot_id):
            s = jax.tree.map(lambda a: a[0], slots)
            swa = (
                s.swa_k_ring[:, slot_id],
                s.swa_v_ring[:, slot_id],
                s.swa_k_sc[:, slot_id],
                s.swa_v_sc[:, slot_id],
                s.swa_ring_pos[slot_id],
            )
            conv = (
                s.conv_k[:, slot_id],
                s.conv_v[:, slot_id],
                s.conv_attn_post[:, slot_id],
                s.conv_ffn_post[:, slot_id],
            )
            return (
                jax.tree.map(lambda a: a[None, ...], swa),
                jax.tree.map(lambda a: a[None, ...], conv),
            )

        return jax.jit(
            jax.shard_map(
                _body, mesh=self.mesh, in_specs=(P("tp"), P()), out_specs=(P("tp"), P("tp")), check_vma=False
            )
        )

    def _build_restore_slot_fn(self):
        def _body(slots, slot_id, swa, conv):
            s = jax.tree.map(lambda a: a[0], slots)
            swa_kr, swa_vr, swa_ks, swa_vs, swa_rp = jax.tree.map(lambda a: a[0], swa)
            ck, cv, cap, cfp = jax.tree.map(lambda a: a[0], conv)
            out = SessionSlotStatesV3(
                swa_k_ring=s.swa_k_ring.at[:, slot_id].set(swa_kr),
                swa_v_ring=s.swa_v_ring.at[:, slot_id].set(swa_vr),
                swa_k_sc=s.swa_k_sc.at[:, slot_id].set(swa_ks),
                swa_v_sc=s.swa_v_sc.at[:, slot_id].set(swa_vs),
                swa_ring_pos=s.swa_ring_pos.at[slot_id].set(swa_rp),
                conv_k=s.conv_k.at[:, slot_id].set(ck),
                conv_v=s.conv_v.at[:, slot_id].set(cv),
                conv_attn_post=s.conv_attn_post.at[:, slot_id].set(cap),
                conv_ffn_post=s.conv_ffn_post.at[:, slot_id].set(cfp),
            )
            return jax.tree.map(lambda a: a[None, ...], out)

        return jax.jit(
            jax.shard_map(
                _body,
                mesh=self.mesh,
                in_specs=(P("tp"), P(), P("tp"), P("tp")),
                out_specs=P("tp"),
                check_vma=False,
            ),
            donate_argnums=(0,),
        )

    def _build_extract_dkv_slot_fn(self):
        def _body(dkv, slot_id):
            d = jax.tree.map(lambda a: a[0], dkv)
            out = (
                d.k_ctx_swa[:, slot_id],
                d.v_ctx_swa[:, slot_id],
                d.ctx_pos_swa[slot_id],
                d.last_f_rnn[slot_id],
            )
            return jax.tree.map(lambda a: a[None, ...], out)

        return jax.jit(
            jax.shard_map(_body, mesh=self.mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False)
        )

    def _build_restore_dkv_slot_fn(self):
        def _body(dkv, slot_id, snap):
            d = jax.tree.map(lambda a: a[0], dkv)
            k_swa, v_swa, p_swa, f_rnn = jax.tree.map(lambda a: a[0], snap)
            out = d._replace(
                k_ctx_swa=d.k_ctx_swa.at[:, slot_id].set(k_swa),
                v_ctx_swa=d.v_ctx_swa.at[:, slot_id].set(v_swa),
                ctx_pos_swa=d.ctx_pos_swa.at[slot_id].set(p_swa),
                last_f_rnn=d.last_f_rnn.at[slot_id].set(f_rnn),
            )
            return jax.tree.map(lambda a: a[None, ...], out)

        return jax.jit(
            jax.shard_map(
                _body,
                mesh=self.mesh,
                in_specs=(P("tp"), P(), P("tp")),
                out_specs=P("tp"),
                check_vma=False,
            ),
            donate_argnums=(0,),
        )

    def _build_fused_restore_boundary_fn(self):
        """Restore `slots` (SWA + conv) and `dkv` in ONE single sharded JIT dispatch."""
        def _body(slots, dkv, slot_id, swa, conv, dsnap):
            s = jax.tree.map(lambda a: a[0], slots)
            d = jax.tree.map(lambda a: a[0], dkv)
            swa_kr, swa_vr, swa_ks, swa_vs, swa_rp = jax.tree.map(lambda a: a[0], swa)
            ck, cv, cap, cfp = jax.tree.map(lambda a: a[0], conv)
            k_swa, v_swa, p_swa, f_rnn = jax.tree.map(lambda a: a[0], dsnap)
            out_s = SessionSlotStatesV3(
                swa_k_ring=s.swa_k_ring.at[:, slot_id].set(swa_kr),
                swa_v_ring=s.swa_v_ring.at[:, slot_id].set(swa_vr),
                swa_k_sc=s.swa_k_sc.at[:, slot_id].set(swa_ks),
                swa_v_sc=s.swa_v_sc.at[:, slot_id].set(swa_vs),
                swa_ring_pos=s.swa_ring_pos.at[slot_id].set(swa_rp),
                conv_k=s.conv_k.at[:, slot_id].set(ck),
                conv_v=s.conv_v.at[:, slot_id].set(cv),
                conv_attn_post=s.conv_attn_post.at[:, slot_id].set(cap),
                conv_ffn_post=s.conv_ffn_post.at[:, slot_id].set(cfp),
            )
            out_d = d._replace(
                k_ctx_swa=d.k_ctx_swa.at[:, slot_id].set(k_swa),
                v_ctx_swa=d.v_ctx_swa.at[:, slot_id].set(v_swa),
                ctx_pos_swa=d.ctx_pos_swa.at[slot_id].set(p_swa),
                last_f_rnn=d.last_f_rnn.at[slot_id].set(f_rnn),
            )
            return jax.tree.map(lambda a: a[None, ...], out_s), jax.tree.map(lambda a: a[None, ...], out_d)

        return jax.jit(
            jax.shard_map(
                _body,
                mesh=self.mesh,
                in_specs=(P("tp"), P("tp"), P(), P("tp"), P("tp"), P("tp")),
                out_specs=(P("tp"), P("tp")),
                check_vma=False,
            ),
            donate_argnums=(0, 1),
        )

    def _build_reset_gkv_near_slot_fn(self):
        def _body(gkv, slot_id):
            g = jax.tree.map(lambda a: a[0], gkv)
            assert g.near_ring_pos is not None
            out = g._replace(near_ring_pos=g.near_ring_pos.at[slot_id].set(jnp.int32(-1)))
            return jax.tree.map(lambda a: a[None, ...], out)

        return jax.jit(
            jax.shard_map(_body, mesh=self.mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False),
            donate_argnums=(0,),
        )

    def _build_extract_gkv_near_slot_fn(self):
        def _body(gkv, slot_id):
            g = jax.tree.map(lambda a: a[0], gkv)
            assert (
                g.near_k_ring is not None
                and g.near_v_ring is not None
                and g.near_k_sc is not None
                and g.near_v_sc is not None
                and g.near_ring_pos is not None
            )
            near = (
                g.near_k_ring[:, slot_id],
                g.near_v_ring[:, slot_id],
                g.near_k_sc[:, slot_id],
                g.near_v_sc[:, slot_id],
                g.near_ring_pos[slot_id],
            )
            return jax.tree.map(lambda a: a[None, ...], near)

        return jax.jit(
            jax.shard_map(_body, mesh=self.mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False)
        )

    def _build_restore_gkv_near_slot_fn(self):
        def _body(gkv, slot_id, near):
            g = jax.tree.map(lambda a: a[0], gkv)
            nkr, nvr, nks, nvs, nrp = jax.tree.map(lambda a: a[0], near)
            assert (
                g.near_k_ring is not None
                and g.near_v_ring is not None
                and g.near_k_sc is not None
                and g.near_v_sc is not None
                and g.near_ring_pos is not None
            )
            out = g._replace(
                near_k_ring=g.near_k_ring.at[:, slot_id].set(nkr),
                near_v_ring=g.near_v_ring.at[:, slot_id].set(nvr),
                near_k_sc=g.near_k_sc.at[:, slot_id].set(nks),
                near_v_sc=g.near_v_sc.at[:, slot_id].set(nvs),
                near_ring_pos=g.near_ring_pos.at[slot_id].set(nrp),
            )
            return jax.tree.map(lambda a: a[None, ...], out)

        return jax.jit(
            jax.shard_map(
                _body,
                mesh=self.mesh,
                in_specs=(P("tp"), P(), P("tp")),
                out_specs=P("tp"),
                check_vma=False,
            ),
            donate_argnums=(0,),
        )

    def _build_extract_gkv_page_fn(self):
        def _body(gkv, phys_page):
            g = jax.tree.map(lambda a: a[0], gkv)
            p_len = int(g.k_pages.shape[-2])
            if g.k_scales.shape[-2] * g.k_scales.shape[-1] == p_len:
                ks_1x = g.k_scales[:, phys_page].reshape(g.k_pages.shape[0], g.k_pages.shape[2], p_len)
                vs_1x = g.v_scales[:, phys_page].reshape(g.v_pages.shape[0], g.v_pages.shape[2], p_len)
            else:
                ks_1x = g.k_scales[:, phys_page, :, 0, :]
                vs_1x = g.v_scales[:, phys_page, :, 0, :]
            if g.v_means_rot is not None:
                out = (
                    g.k_pages[:, phys_page],
                    g.v_pages[:, phys_page],
                    ks_1x,
                    vs_1x,
                    g.v_means_rot[:, phys_page, :, 0, :],
                )
            else:
                out = (
                    g.k_pages[:, phys_page],
                    g.v_pages[:, phys_page],
                    ks_1x,
                    vs_1x,
                )
            return jax.tree.map(lambda a: a[None, ...], out)

        return jax.jit(
            jax.shard_map(_body, mesh=self.mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False)
        )

    def _build_reset_quest_page_fn(self):
        def _body(gkv, phys_page):
            g = jax.tree.map(lambda a: a[0], gkv)
            if g.quest_k_min is None or g.quest_k_max is None:
                return jax.tree.map(lambda a: a[None, ...], g)
            rst = reset_quest_page_bounds_v3(
                QuestPageBoundsV3(k_min=g.quest_k_min, k_max=g.quest_k_max),
                phys_page,
            )
            out = g._replace(quest_k_min=rst.k_min, quest_k_max=rst.k_max)
            return jax.tree.map(lambda a: a[None, ...], out)

        return jax.jit(
            jax.shard_map(_body, mesh=self.mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False),
            donate_argnums=(0,),
        )

    def _build_restore_gkv_page_fn(self):
        def _body(gkv, phys_page, page_tup):
            g = jax.tree.map(lambda a: a[0], gkv)
            pt = jax.tree.map(lambda a: a[0], page_tup)
            if len(pt) == 5:
                kp, vp, ks_1x, vs_1x, vm_1x = pt
            else:
                kp, vp, ks_1x, vs_1x = pt
                vm_1x = None
            sc_2d = g.k_scales.shape[-2:]
            if sc_2d[0] * sc_2d[1] == ks_1x.shape[-1]:
                ks_dev = ks_1x.reshape(*ks_1x.shape[:-1], *sc_2d)
                vs_dev = vs_1x.reshape(*vs_1x.shape[:-1], *sc_2d)
            else:
                ks_dev = jnp.broadcast_to(ks_1x[:, :, None, :], g.k_scales[:, 0].shape)
                vs_dev = jnp.broadcast_to(vs_1x[:, :, None, :], g.v_scales[:, 0].shape)
            out = g._replace(
                k_pages=g.k_pages.at[:, phys_page].set(kp.astype(g.k_pages.dtype)),
                v_pages=g.v_pages.at[:, phys_page].set(vp.astype(g.v_pages.dtype)),
                k_scales=g.k_scales.at[:, phys_page].set(ks_dev.astype(g.k_scales.dtype)),
                v_scales=g.v_scales.at[:, phys_page].set(vs_dev.astype(g.v_scales.dtype)),
            )
            if g.v_means_rot is not None:
                if vm_1x is None:
                    raise ValueError("k8v4_for page restore requires v_means_rot")
                vm_8x = jnp.broadcast_to(vm_1x[:, :, None, :], g.v_means_rot[:, 0].shape)
                out = out._replace(
                    v_means_rot=g.v_means_rot.at[:, phys_page].set(vm_8x.astype(g.v_means_rot.dtype))
                )
            if g.quest_k_min is not None:
                # Bounds of the page as restored (a sub-page tail's zero padding included).
                l_all = jnp.arange(g.k_pages.shape[0], dtype=jnp.int32)
                out = out._replace(**restored_page_quest_bounds_v3(g, l_all, phys_page, kp, ks_1x))
            return jax.tree.map(lambda a: a[None, ...], out)

        return jax.jit(
            jax.shard_map(
                _body,
                mesh=self.mesh,
                in_specs=(P("tp"), P(), P("tp")),
                out_specs=P("tp"),
                check_vma=False,
            ),
            donate_argnums=(0,),
        )

    def _build_extract_dkv_page_fn(self):
        def _body(dkv, phys_page):
            d = jax.tree.map(lambda a: a[0], dkv)
            p_len = int(d.k_pages_glob.shape[-2])
            if d.k_scales_glob.shape[-2] * d.k_scales_glob.shape[-1] == p_len:
                dks_1x = d.k_scales_glob[:, phys_page].reshape(
                    d.k_pages_glob.shape[0], d.k_pages_glob.shape[2], p_len
                )
                dvs_1x = d.v_scales_glob[:, phys_page].reshape(
                    d.v_pages_glob.shape[0], d.v_pages_glob.shape[2], p_len
                )
            else:
                dks_1x = d.k_scales_glob[:, phys_page, :, 0, :]
                dvs_1x = d.v_scales_glob[:, phys_page, :, 0, :]
            out = (
                d.k_pages_glob[:, phys_page],
                d.v_pages_glob[:, phys_page],
                dks_1x,
                dvs_1x,
            )
            return jax.tree.map(lambda a: a[None, ...], out)

        return jax.jit(
            jax.shard_map(_body, mesh=self.mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False)
        )

    def _build_restore_dkv_page_fn(self):
        def _body(dkv, phys_page, page_tup):
            d = jax.tree.map(lambda a: a[0], dkv)
            kp, vp, ks_1x, vs_1x = jax.tree.map(lambda a: a[0], page_tup)
            dsc_2d = d.k_scales_glob.shape[-2:]
            if dsc_2d[0] * dsc_2d[1] == ks_1x.shape[-1]:
                ks_dev = ks_1x.reshape(*ks_1x.shape[:-1], *dsc_2d)
                vs_dev = vs_1x.reshape(*vs_1x.shape[:-1], *dsc_2d)
            else:
                ks_dev = jnp.broadcast_to(ks_1x[:, :, None, :], d.k_scales_glob[:, 0].shape)
                vs_dev = jnp.broadcast_to(vs_1x[:, :, None, :], d.v_scales_glob[:, 0].shape)
            out = d._replace(
                k_pages_glob=d.k_pages_glob.at[:, phys_page].set(kp.astype(d.k_pages_glob.dtype)),
                v_pages_glob=d.v_pages_glob.at[:, phys_page].set(vp.astype(d.v_pages_glob.dtype)),
                k_scales_glob=d.k_scales_glob.at[:, phys_page].set(ks_dev.astype(d.k_scales_glob.dtype)),
                v_scales_glob=d.v_scales_glob.at[:, phys_page].set(vs_dev.astype(d.v_scales_glob.dtype)),
            )
            return jax.tree.map(lambda a: a[None, ...], out)

        return jax.jit(
            jax.shard_map(
                _body,
                mesh=self.mesh,
                in_specs=(P("tp"), P(), P("tp")),
                out_specs=P("tp"),
                check_vma=False,
            ),
            donate_argnums=(0,),
        )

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

    def _capture_subpage_tail(
        self,
        tail_phys_page: int,
        token_ids: list[int] | tuple[int, ...],
        boundary_snapshot: BoundarySnapshot,
    ) -> SubPageTailSnapshot:
        extracted = jax.device_get(self._extract_tier_page_dev(tail_phys_page))
        return self._build_subpage_tail_from_extracted(extracted, token_ids, boundary_snapshot)

    def _restore_subpage_tail(self, tail_phys_page: int, tail_snapshot: SubPageTailSnapshot) -> None:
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

    def _mirror_page_to_host_tier(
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

    def _boundary_dspark_compatible(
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
            if snap is not None and not self._boundary_dspark_compatible(snap):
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
                self._drain_async_reclaims()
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
                    self._drain_async_reclaims()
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
                self._drain_async_reclaims()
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
                    self._drain_async_reclaims()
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

    def _capture_slot_boundary(self, slot_id: int, boundary_tokens: int) -> BoundarySnapshot:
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
            self._drain_async_reclaims()
        wt = getattr(self, "_write_through_worker", None)
        if wt is not None:
            wt.flush(timeout=timeout)

    def clear_idle_prefix_cache(
        self, *, include_tiered_kv: bool = False, clear_autopinned: bool = False,
    ) -> list[int] | int:
        """Recycle idle pages. Cold-cell clears return a count; legacy calls return page IDs."""
        if self.sessions:
            raise RuntimeError("Cannot clear prefix cache while sessions are active")
        self.flush_prefix_snapshots()
        cache = self.prefix_cache
        freed = []
        restore_system = None
        if cache is not None:
            if clear_autopinned and isinstance(cache, TurnAwarePrefixCacheV3):
                with cache._lock:
                    for pin in tuple(cache._pinned_prefixes.values()):
                        if pin.name != "system":
                            cache.unpin_prefix(pin.key)
                        elif include_tiered_kv and any(cache.get_entry(h) is None for h in pin.page_hashes):
                            # A demoted boot pin would otherwise lose its sole backing copy.
                            restore_system = list(pin.tokens)
                            cache.unpin_prefix(pin.key)
                    if cache._pinned_prefixes:
                        # clear() rejects full-page pins. Evict all other leaves and
                        # parked turns, including those held by a think-time window.
                        freed = cache.evict_pages(len(cache) + 1)
                        if cache.enable_radix_subpage:
                            cache._init_radix_tree()
                    else:
                        freed = cache.clear()
                    freed.extend(cache.drain_reclaimed_pages())
            else:
                freed = cache.clear()
            self._free_pages.extend(freed)
        if not include_tiered_kv and not clear_autopinned:
            return freed
        cleared = len(freed)
        if include_tiered_kv and self.tiered_kv is not None:
            cleared += self.tiered_kv.clear()
        if restore_system is not None:
            self.pin_system_prompt_tokens(restore_system, name="system")
        return cleared

    def _restore_slot_boundary(self, slot_id: int, snapshot: BoundarySnapshot) -> None:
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
    def _drain_async_reclaims(self) -> int:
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
    def free_slot_count(self) -> int:
        self._drain_async_reclaims()
        pending_slots = self._async_turn_parker.pending_count if self._async_turn_parker is not None else 0
        return len(self._free_slots) + pending_slots

    @property
    def free_page_count(self) -> int:
        self._drain_async_reclaims()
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
            and self._boundary_dspark_compatible(pmatch.boundary_snapshot, pmatch.tail_snapshot)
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
                            self._mirror_page_to_host_tier(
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
            end_snap = self._capture_slot_boundary(sess.slot_id, boundary_tokens=total)
            tail_snap: SubPageTailSnapshot | None = None
            if tail_len != 0:
                tail_snap = self._capture_subpage_tail(sess.page_table[full_pages], tokens, end_snap)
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
                    self._mirror_page_to_host_tier(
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
            self._drain_async_reclaims()
            if not self._free_slots and self._async_turn_parker is not None and self._async_turn_parker.pending_count > 0:
                if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                    with self._exec_lock_released():
                        self._async_turn_parker.flush(timeout=0.25)
                else:
                    self._async_turn_parker.flush(timeout=0.25)
                self._drain_async_reclaims()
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
                    self._mirror_page_to_host_tier(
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
            self._drain_async_reclaims()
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
                end_snap = self._capture_slot_boundary(sess.slot_id, boundary_tokens=total)
                tail_snap = (
                    self._capture_subpage_tail(sess.page_table[full_pages], sess.token_ids, end_snap)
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

    def _reserved_prefill_pages(self, *, exclude_session_id: str | None = None) -> int:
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

    def _ensure_pages(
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
                reserved = self._reserved_prefill_pages(exclude_session_id=sess.session_id)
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
                        self._drain_async_reclaims()
                    if (
                        _avail_for_decode() < extra
                        and self._async_turn_parker is not None
                        and self._async_turn_parker.pending_count > 0
                    ):
                        self._async_turn_parker.flush()
                        self._drain_async_reclaims()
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
                    self._drain_async_reclaims()
                if not self._free_pages and self._async_turn_parker is not None and self._async_turn_parker.pending_count > 0:
                    self._async_turn_parker.flush()
                    self._drain_async_reclaims()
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
            self._ensure_pages(sess, total_tokens)
            return
        # Drain async reclaims before validating upper-bound pool capacity.
        self._drain_async_reclaims()
        if extra <= len(self._free_pages):
            self._ensure_pages(sess, total_tokens)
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
        self._ensure_pages(sess, initial_tokens)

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
            aligned_snap = self._capture_slot_boundary(sess.slot_id, boundary_tokens=aligned_pos)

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
    def _warmup_compile_wave(self):
        """Admit one whole wave before a pending snapshot, not a partial set of futures."""
        cond = self._get_compile_cond()
        with cond:
            cond.wait_for(lambda: not self._compile_quiesce_waiters)
            self._warmup_waves = getattr(self, "_warmup_waves", 0) + 1
        try:
            yield
        finally:
            with cond:
                self._warmup_waves -= 1
                cond.notify_all()

    @contextmanager
    def quiesce_compiles_for_cache_snapshot(self, timeout_s: float | None = None):
        """Pause new XLA compiles and wait until 0 compiles are in flight before reading cache files.

        Yields True when quiescent (no warmup OR live serving compile can write to the JAX compile
        cache directory while inside the `with` block), or False if an active compile did not finish
        within `timeout_s`. By default a publisher arriving after the next warmup wave
        has started waits for that boundary. Live compiles still get only 0.5 seconds.
        """
        cond = self._get_compile_cond()
        with cond:
            self._compile_quiesce_waiters = int(getattr(self, "_compile_quiesce_waiters", 0)) + 1
            try:
                if timeout_s is None:
                    cond.wait_for(lambda: not getattr(self, "_warmup_waves", 0))
                    timeout_s = 0.5
                acquired = cond.wait_for(
                    lambda: not getattr(self, "_warmup_waves", 0) and not self._compiles_in_flight,
                    timeout=timeout_s,
                )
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
                if executor is not None and getattr(self, "_warmup_waves", 0):
                    break  # The publisher waits for this entire wave to drain.
                cond.wait()
            compiled = cache.get(key)
            if compiled is not None:
                if shape_desc is not None and aud is not None:
                    aud.check_before_dispatch(shape_desc)
                return compiled, False
            pending = self._compiles_in_flight.get(pending_key)
            if pending is not None:
                return pending, False
            pending = _CompileFuture()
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
                pending.compile_ms = comp_ms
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

    def _uses_adaptive_verify(self) -> bool:
        # Off unless explicitly enabled, at every batch size (matching llama.cpp p_min=0): at
        # T=1.0, `conf7 = 1/Z = max_v q(v)` tracks entropy rather than Leviathan P(accept) and
        # forcibly trims valid draft tokens on multi-session batches (`b_pad >= 4`).
        return bool(self.enable_adaptive_verify)

    def _decode_program(self, *, plain, batch, pages, mode, has_dspark, args, executor=None):
        # Shared-prefix follows from the batch and adaptive verify from the engine setting,
        # so warmup and dispatch cannot ask for different programs for the same batch.
        shared = uses_shared_prefix_program(batch)
        adaptive = (not plain) and self._uses_adaptive_verify()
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
                self._ensure_pages(sess, total)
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
                                self._drain_async_reclaims()
                        else:
                            self._drain_async_reclaims()
                    pmatch = self.prefix_cache.match_prompt(
                        prompt_tokens, precomputed_hashes=plan.page_hashes
                    )
                    if pmatch.matched_tokens > 0 and pmatch.boundary_snapshot is not None:
                        if not self._boundary_dspark_compatible(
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
                                self._restore_subpage_tail(sess.page_table[tail_page_idx], pmatch.tail_snapshot)
                            self._restore_slot_boundary(sess.slot_id, pmatch.boundary_snapshot)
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
                        if not self._boundary_dspark_compatible(match.snapshot):
                            self.prefix_cache.release_pages(match.page_hashes)
                        else:
                            sess.page_table = list(match.phys_pages)
                            sess.cached_page_hashes = list(match.page_hashes)
                            if self.tiered_kv is not None:
                                self.tiered_kv.touch_pages(sess.cached_page_hashes)
                            ttp = getattr(self, "think_time_predictor", None)
                            if ttp is not None and sess.cached_page_hashes:
                                ttp.record_next_turn_arrived_for_prefix(sess.cached_page_hashes)
                            self._restore_slot_boundary(sess.slot_id, match.snapshot)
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
        self._ensure_pages(sess, pos + n_valid)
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
                    self._capture_slot_boundary(sess.slot_id, boundary_tokens=end_pos)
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
                self._ensure_pages(s, sl.pos + sl.n_valid)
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

    def compile_cache_static_params(self) -> dict[str, Any]:
        """Record the actual allocated dimensions, not the requested KV budget."""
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
        self,
        *,
        tier: str = "all",
        max_compile_workers: Optional[int] = None,
        run_dummy_exec: bool = True,
        on_wave_done: Optional[Callable[[], None]] = None,
        include_vision: Optional[bool] = None,
        warmup_spec: BenchmarkWarmupSpec | WarmupTier | None = None,
    ) -> dict[str, Any]:
        """Compile every program dispatch can reach at this engine's capacity, by tier.

        The shapes come from this engine's own buckets, slots and context through the
        planner functions dispatch uses, unless a benchmark supplies its own tier. Run dummy
        kernels/helpers only before serving: compile-only warmup uses abstract sharded
        arguments captured at engine init and can run while live decode donates buffers.
        """
        t0 = time.perf_counter()
        eff_vision = (
            bool(getattr(self, "vision_encoder", None) is not None)
            if include_vision is None
            else bool(include_vision)
        )
        if warmup_spec is not None:
            plan = warmup_spec.to_warmup_tier() if hasattr(warmup_spec, "to_warmup_tier") else warmup_spec
        else:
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
        descriptions = []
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
            descriptions.append({
                "program_kind": "prefill", "batch_bucket": b, "q_len": q,
                "page_bucket": pb, "has_vision": has_vis, "logits_mode": shape.logits_mode,
            })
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
            descriptions.append({"program_kind": "prefill_commit", "batch_bucket": b, "q_len": q})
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
            descriptions.append({
                "program_kind": "plain_decode" if plain else "dspark_decode",
                "batch_bucket": b, "q_len": vq_b, "page_bucket": pb,
                "stochastic_mode": shape.stochastic_mode, "plain": plain,
            })
            decode_runs.append((b, plain, width, request[0]))
            return request

        decode_shapes = plan.decode
        if not fused_decode:
            # Without a drafter both modes lower to the same Q=1 program.
            decode_shapes = tuple({
                (s.batch_size, s.stochastic_mode): s for s in decode_shapes
            }.values())
        commit_pairs = (
            dict.fromkeys((s.batch_size, s.q_len) for s in plan.prefill)
            if has_dspark and self._dspark_commit_fn is not None else {}
        )
        t_comp0 = time.perf_counter()
        with (
            _warmup_cache_diagnostics() as (diagnostics, enter_scope),
            ThreadPoolExecutor(
                max_workers=max_compile_workers, thread_name_prefix="xla-warmup",
                initializer=enter_scope,
            ) as executor,
        ):
            if on_wave_done is not None:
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
                    if bq in commit_pairs and bq not in seen_commits:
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
                    with self._warmup_compile_wave():
                        wave_reqs = [fn() for fn in wave_fns]
                        for program, _ in wave_reqs:
                            _compiled_result(program)
                    on_wave_done()
                if warm_helpers:
                    with self._warmup_compile_wave():
                        self._warmup_slot_page_helpers(has_dspark)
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
        if not diagnostics["cache_misses"]:
            diagnostics["cache_misses"] = max(
                0, diagnostics["compile_requests_use_cache"] - diagnostics["cache_hits"],
            )
        # JAX times compile_or_get_cached, including successful persistent
        # lookups. Never count those as new backend compilations.
        attempts = diagnostics["new_compilations"] or compiled
        diagnostics["new_compilations"] = max(
            diagnostics["cache_misses"], attempts - diagnostics["cache_hits"],
        )
        shapes = [
            {
                "shape": desc,
                "compile_ms": program.compile_ms if isinstance(program, _CompileFuture) else 0.0,
                "in_memory_hit": not owned and not isinstance(program, Future),
            }
            for desc, (program, owned) in zip(descriptions, requests, strict=True)
        ]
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
        summary["shapes"] = shapes
        summary["cache_diagnostics"] = {
            **diagnostics, "static_buffer_params": self.compile_cache_static_params(),
        }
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

    def _resolve_warm_plain_bucket(
        self, n_act: int, mode: str, pb: int | None = None,
    ) -> int | None:
        """Find a standalone Q=1 executable on an otherwise fused DSpark engine."""
        cache = getattr(self, "_plain_decode_compiled", None)
        if not cache:
            return None
        if pb is None:
            pb = min(self.PAGE_BUCKETS[0], self.max_pages_per_seq)
        return min((
            b for b, pages, sampling, shared, has_dspark in cache
            if b >= n_act and pages == pb and sampling == mode
            and shared == uses_shared_prefix_program(b) and has_dspark
        ), default=None)

    def _is_decode_key_warm(
        self,
        b_pad: int,
        pb: int,
        stochastic_mode: str,
        *,
        plain: bool,
        force_true_plain: bool = False,
    ) -> bool:
        use_plain_prog = plain and (force_true_plain or not self._uses_folded_plain_dspark())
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
        use_adaptive = (not use_plain_prog) and self._uses_adaptive_verify()
        shared_b = uses_shared_prefix_program(b_pad)
        key = (
            (b_pad, pb, stochastic_mode, shared_b, has_dspark)
            if use_plain_prog
            else (b_pad, pb, stochastic_mode, use_adaptive, shared_b)
        )
        return key in cache

    def _resolve_warm_decode_bucket(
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
        use_adaptive = (not use_plain_prog) and self._uses_adaptive_verify()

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
        *,
        force_true_plain: bool = False,
    ) -> tuple[Any, jax.Array]:
        """Dispatch one compiled Plain decode step asynchronously on TPU without blocking."""
        if (
            self._uses_folded_plain_dspark() and not force_true_plain
            and self._resolve_warm_plain_bucket(b_pad, stochastic_mode, pb) != b_pad
        ):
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
        force_true_plain: bool = False,
    ) -> tuple[PipelineBatchSignature, Any, jax.Array]:
        """Pack metadata and dispatch a Plain decode step asynchronously (returns device futures)."""
        n_act = len(session_ids)
        temps = list(temperatures) if temperatures is not None else [0.0] * n_act
        tps = list(top_ps) if top_ps is not None else [top_p] * n_act
        # Greedy rows emit the target argmax in either sampling program.
        stochastic_mode = decode_sampling_mode(temps, tps)

        active_sess = [self.sessions[sid] for sid in session_ids]
        folded = self._uses_folded_plain_dspark()
        warm_plain = self._resolve_warm_plain_bucket(n_act, stochastic_mode) if folded else None
        if folded and (force_true_plain or warm_plain is not None):
            b_pad = warm_plain or decode_batch_bucket(n_act, self.BATCH_BUCKETS)
            folded = False
        else:
            b_pad = self._resolve_warm_decode_bucket(active_sess, stochastic_mode, plain=True)
        sess_list: list[LiveSession | None] = list(active_sess) + [None] * (b_pad - n_act)
        # Pass 1: satisfy EVERY mandatory page across the entire batch BEFORE optional lookahead
        # so an earlier row's lookahead can never steal a later row's mandatory page!
        # A row that finds no page is reported, not fatal: the caller pauses just that session.
        starved: list[str] = []
        for i in range(n_act):
            s = active_sess[i]
            try:
                self._ensure_pages(s, len(s.token_ids) + 1, respect_prefill_reservations=True)
            except KVPagePoolExhausted:
                starved.append(s.session_id)
        if starved:
            raise KVPagePoolExhausted(starved)
        if preallocate_lookahead:
            reserved_pf = self._reserved_prefill_pages()
            cur_pb = self._choose_page_bucket(sess_list)
            cur_pb_warm = self._is_decode_key_warm(
                b_pad, cur_pb, stochastic_mode, plain=True, force_true_plain=not folded,
            )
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
                            b_pad, la_pb, stochastic_mode, plain=True, force_true_plain=not folded
                        ):
                            continue
                    try:
                        self._ensure_pages(s, la_target, respect_prefill_reservations=True)
                    except RuntimeError:
                        break

        pb = self._choose_page_bucket(sess_list)
        if folded:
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
        next_tokens, next_meta = self._dispatch_plain_meta(
            b_pad, pb, stochastic_mode, meta_j, force_true_plain=not folded,
        )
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
        force_true_plain: bool = False,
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
            force_true_plain=force_true_plain,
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
        b_pad = self._resolve_warm_decode_bucket(active_sess, stochastic_mode, plain=False)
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
                self._ensure_pages(s, len(s.token_ids) + verify_q, respect_prefill_reservations=True)
            except KVPagePoolExhausted:
                starved.append(s.session_id)
        if starved:
            raise KVPagePoolExhausted(starved)
        if preallocate_lookahead:
            reserved_pf = self._reserved_prefill_pages()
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
                        self._ensure_pages(s, la_target, respect_prefill_reservations=True)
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
        use_adaptive = self._uses_adaptive_verify()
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
            b_cand = self._resolve_warm_decode_bucket(cand_sess, cand_mode, plain=False)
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
