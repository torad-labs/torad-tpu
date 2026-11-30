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

from dataclasses import dataclass, field
import math
import os
import time
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from models.inkling2_small.kernels.blockspec_paged_attention import (
    BLOCKSPEC_PAGE_SIZE,
    LOG2E,
    NEG_INF,
    chunked_prefill_attention_v3,
    global_paged_attention_v3,
    quantize_kv_tokens,
    scatter_global_kv_pages,
    swa_ring_attention_v3,
)
from models.inkling2_small.kernels.moe_w4a8_int4 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W8A8DenseWeight,
    choose_moe_max_tiles,
    dynamic_quantize_activations_i8,
    moe_ep4_w4a8_forward,
    w8a8_dense_linear,
)
from models.inkling2_small.kernels.v3_fused_ops import (
    GLOB_KV_DYN_PADDED_COLS,
    GLOB_QGRS_PADDED_COLS,
    SWA_QKVGRS_PADDED_COLS,
    attn_res_mix_norm_v3,
    dspark_qk_rms_rope_v3,
    dspark_rms_rope_v3,
    dspark_two_way_attn_v3,
    split_glob_kv_dyn,
    split_glob_qgrs,
    split_swa_qkvgrs,
)
from models.inkling2_small.kernels.v3_fwht_kv_and_mixed_step import (
    fwht_rotate_128,
)
from models.inkling2_small.kernels.v3_ici_collective_overlap import (
    w8a8_row_parallel_overlapped_psum_v3,
)
from models.inkling2_small.kernels.v3_inplace_kv_and_router import (
    router_sigmoid_topk_v3,
    update_global_kv_pages_v3,
    update_shortconv_slots_v3,
    update_swa_ring_v3,
)
from models.inkling2_small.packer.r2_stream_v3_loader import (
    Inkling2WeightsV3,
    StackedGlobalDenseV3,
    StackedSWADenseV3,
    TunedDSparkWeightsV3,
)
from models.inkling2_small.serving.v3_adaptive_spec_and_wire import (
    AdaptiveVerifyControllerV3,
    apply_trimmed_verify_rejection,
    build_in_graph_verify_mask,
    ici_lowbit_psum_v3,
    is_residual_rejection_v3,
)
from models.inkling2_small.serving.v3_long_context_admission import (
    plan_prefix_replay_and_snapshot_targets,
    should_capture_boundary_snapshot_v3,
)
from models.inkling2_small.serving.v3_prefill_and_ici import (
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
from models.inkling2_small.serving.v3_prefix_cache import (
    BoundarySnapshot,
    V3PagePrefixCache,
    hash_page,
)
from models.inkling2_small.serving.v3_scan_pipeline_and_async_snap import (
    AsyncBoundarySnapshotter,
    build_extract_slot_boundary_tuple_fn,
    capture_slot_boundary_batched,
    choose_v3_scan_unroll,
    extract_verify_conv_new_tokens_v3,
    pack_compact_verify_conv_ring_v3,
    select_accepted_conv_window_v3,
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
DSPARK_SWA_RING_SIZE = 1024
DSPARK_SINK_LEN = 512
_DSPARK_LOCAL_LAYERS: tuple[int, ...] = (0, 1, 3, 4)
_DSPARK_LOCAL_IDX: dict[int, int] = {0: 0, 1: 1, 3: 2, 4: 3}
_DSPARK_GLOBAL_LAYER: int = 2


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
    x_win = jnp.concatenate([past.astype(jnp.bfloat16), x_in.astype(jnp.bfloat16)], axis=1)  # (B, 3+Q, C)
    xf = x_win.astype(jnp.float32)
    ws = w_static.astype(jnp.float32)  # (C, 4)
    out = (
        xf[:, 0:q_len, :] * ws[None, None, :, 0]
        + xf[:, 1 : q_len + 1, :] * ws[None, None, :, 1]
        + xf[:, 2 : q_len + 2, :] * ws[None, None, :, 2]
        + xf[:, 3 : q_len + 3, :] * ws[None, None, :, 3]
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
    """8-layer paged global KV pool per chip (`axis 0 = chip rank 0..3`)."""
    k_pages: jax.Array   # (C, 8, num_pages, H_kv=2, 1024, 128) int8 or int4
    v_pages: jax.Array   # (C, 8, num_pages, H_kv=2, 1024, 128) int8 or int4
    k_scales: jax.Array  # (C, 8, num_pages, H_kv=2, 8, 1024) bf16
    v_scales: jax.Array  # (C, 8, num_pages, H_kv=2, 8, 1024) bf16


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
    """Per-chip DSpark 5-layer split context KV cache + recurrent state for `slot_table_size` sessions (`axis 0 = C`)."""
    # 4 SWA draft layers (0, 1, 3, 4): 1024-token ring (clamped to `dspark_ctx` for tiny unit tests)
    k_ctx_swa: jax.Array    # (C, 4, slot_table_size, H_kv=2, swa_ctx, 128) bf16
    v_ctx_swa: jax.Array    # (C, 4, slot_table_size, H_kv=2, swa_ctx, 128) bf16
    ctx_pos_swa: jax.Array  # (C, slot_table_size, swa_ctx) int32 (-1 if empty)
    # 1 Global draft layer (2): 4096-token ring with 512-token pinned sink prefix
    k_ctx_glob: jax.Array   # (C, slot_table_size, H_kv=2, dspark_ctx, 128) bf16
    v_ctx_glob: jax.Array   # (C, slot_table_size, H_kv=2, dspark_ctx, 128) bf16
    ctx_pos_glob: jax.Array # (C, slot_table_size, dspark_ctx) int32 (-1 if empty)
    last_f_rnn: jax.Array   # (C, slot_table_size, HIDDEN_SIZE) bf16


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
    return jnp.where(is_greedy, greedy_tok, sampled)


# ---------------------------------------------------------------------------
# Core 48-Layer Sharded Forward Step (works for Decode B x 1, Verify B x 8, & Prefill 1 x Q)
# ---------------------------------------------------------------------------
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

    # 1. Vocab-sharded Token Embedding + RMSNorm
    v_start = rank * v_loc
    local_ids = tok_ids - v_start
    in_shard = (local_ids >= 0) & (local_ids < v_loc)
    safe_ids = jnp.where(in_shard, local_ids, 0)
    emb_loc = jnp.where(in_shard[..., None], token_embd[safe_ids], jnp.bfloat16(0.0))
    emb = jax.lax.psum(emb_loc, axis_name="tp")
    cur = _rms_norm(emb, token_embd_norm, RMS_NORM_EPS)  # (B, Q, D)

    blocks_normed = jnp.zeros((8, bsz, q_len, HIDDEN_SIZE), dtype=jnp.bfloat16)
    taps = jnp.zeros((8, bsz, q_len, HIDDEN_SIZE), dtype=jnp.bfloat16)

    # Strictly READ-ONLY prior SWA ring_pos (ring_pos < q_pos_min); current tokens are passed via k_new/v_new!
    swa_ring_pos_ro = slots.swa_ring_pos  # (slot_table_size, 1024)
    cur_ring_pos = swa_ring_pos_ro[slot_ids]  # (B, 1024)

    # Keep compact new-token conv windows `(B, Q, C)` only when Q > 1 on decode/verify (DSpark rollback);
    # Otherwise yield only the 3-step trailing state `(B, 3, C)`!
    save_conv_win = (not is_prefill) and (q_len > 1)

    # Keep large KV pools & conv state tables READ-ONLY inside `lax.scan`!
    g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro = gkv.k_pages, gkv.v_pages, gkv.k_scales, gkv.v_scales
    swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro = (
        slots.swa_k_ring, slots.swa_v_ring, slots.swa_k_sc, slots.swa_v_sc,
    )
    ck_ro, cv_ro, cap_ro, cfp_ro = (
        slots.conv_k, slots.conv_v, slots.conv_attn_post, slots.conv_ffn_post,
    )
    tok_mask_2d = (
        jnp.broadcast_to(valid_batch[:, None], (bsz, q_len))
        if valid_tok_mask is None
        else (valid_batch[:, None] & valid_tok_mask.astype(jnp.bool_))
    )

    def _conv_out(win):
        if save_conv_win:
            return extract_verify_conv_new_tokens_v3(win)
        if n_valid_tokens is not None:
            return extract_trailing_conv_state(win, n_valid_tokens)
        return win[:, q_len : q_len + 3, :]

    # Helper: shared MoE + post-conv + residual add for layer `il` (read-only on `cfp_ro`)
    def _run_moe_ffn(
        cur_in, blocks_n, n_blks, il, ffn_res_q, ffn_norm_w, router_w, router_b, ffn_pconv_w,
    ):
        res_ffn = cur_in
        x_ffn = attn_res_mix_norm_v3(
            blocks_n, n_blks, cur_in, ffn_res_q, ffn_norm_w,
            eps=RMS_NORM_EPS, squeeze_single=True,
        )  # (B, Q, D), 0 B temp!
        # Zero padded batch slots and padded/trimmed tokens before MoE so they activate 0 expert tiles
        x_ffn_masked, valid_tok_moe = mask_padded_moe_tokens(x_ffn, valid_batch, valid_tok_mask)
        x_flat = x_ffn_masked.reshape(n_tok, HIDDEN_SIZE)

        # Replicated BF16 Router + Sort-Free VMEM Top-8 (`router_sigmoid_topk_v3`: 0 bitonic sorts, 0 router ICI!)
        r_logits = jnp.dot(
            x_flat.astype(jnp.bfloat16),
            router_w.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )  # (T, E_total) f32
        topk_ids, topk_w = router_sigmoid_topk_v3(
            r_logits,
            router_b,
            valid_tok=valid_tok_moe,
            topk=NUM_EXPERTS_PER_TOK,
            route_scale=route_scale,
            invalid_expert_id=-1,
        )

        moe_axis = "tp" if (ici_wire_mode == "bf16" or (ici_wire_mode == "auto" and n_tok < 32)) else None
        moe_raw = moe_ep4_w4a8_forward(
            x_flat, topk_ids, topk_w, moe_w,
            chip_rank=rank,
            layer_idx=il,
            group_size=group_size,
            max_tiles=moe_max_tiles,
            axis_name=moe_axis,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            # Real v5p-8 sweep: fused FFN wins at n_tok==1 (B=1 plain), while split_q2(bk=2304,bn=2304)
            # beats fused FFN by -3.93 ms at B=1 verify-8 (n_tok=8) and -7.22 ms at B=2 verify-8 (n_tok=16)!
            prefer_fused_ffn=(n_tok == 1),
        )
        if moe_axis is None:
            moe_raw = _psum_tp(moe_raw)
        moe_out = moe_raw.reshape(bsz, q_len, HIDDEN_SIZE)

        past_fp = cfp_ro[il, slot_ids]  # (B, 3, D) read-only!
        ffn_out, fp_win = _short_conv_1d(moe_out, past_fp, ffn_pconv_w, None)
        cur_next = (res_ffn.astype(jnp.float32) + ffn_out.astype(jnp.float32)).astype(jnp.bfloat16)
        return cur_next, _conv_out(fp_win)

    # ---- SWA layer body (runs 5 times per AttnRes block; tiny carry!) ----
    def _swa_layer(carry, sub_idx):
        cur_x, blocks_n, n_blks, blk_idx = carry
        swa_i = blk_idx * 5 + sub_idx
        il = blk_idx * 6 + sub_idx
        res = cur_x

        # Single-pass VMEM AttnRes #1 + RMSNorm (skipped on layer 0 via has_attn_res; 0 B temp!)
        inp = attn_res_mix_norm_v3(
            blocks_n, n_blks, cur_x,
            swa_w.attn_res_query[swa_i],
            swa_w.attn_norm[swa_i],
            has_attn_res=swa_w.has_attn_res[swa_i],
            eps=RMS_NORM_EPS,
            squeeze_single=True,
        )

        # Fused SWA W8A8 Mega-GEMM (`3840` packed w/ 2-slice w_sink -> 0 extra GEMMs, or `3776` legacy)
        qkvgr = w8a8_dense_linear(inp, W8A8DenseWeight(swa_w.w_qkvgr_i8[swa_i], swa_w.w_qkvgr_sc[swa_i]))
        if swa_w.w_qkvgr_i8.shape[-1] == SWA_QKVGRS_PADDED_COLS:
            q_p, g_p, k_p, v_p, r_p, sinks = split_swa_qkvgrs(qkvgr)
        else:
            q_p = qkvgr[..., 0:1536]
            g_p = qkvgr[..., 1536:3072]
            k_p = qkvgr[..., 3072:3328]
            v_p = qkvgr[..., 3328:3584]
            r_p = qkvgr[..., 3584:3776]
            sinks = jnp.dot(inp.astype(jnp.float32), swa_w.w_sink[swa_i].astype(jnp.float32)).astype(jnp.bfloat16)

        # K/V Static ShortConv (read-only from ck_ro/cv_ro)
        past_k = ck_ro[il, slot_ids]
        past_v = cv_ro[il, slot_ids]
        k_c, k_win = _short_conv_1d(k_p, past_k, swa_w.k_conv[swa_i], None)
        v_c, v_win = _short_conv_1d(v_p, past_v, swa_w.v_conv[swa_i], None)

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

        kr_cur = swa_kr_ro[swa_i, slot_ids]  # (B, 2, 1024, 128) contiguous read-only HBM DMA!
        vr_cur = swa_vr_ro[swa_i, slot_ids]
        ks_cur = swa_ks_ro[swa_i, slot_ids]  # (B, 2, 1024)
        vs_cur = swa_vs_ro[swa_i, slot_ids]
        attn_out = swa_ring_attention_v3(
            q_h, r_h, sinks, swa_w.rel_bias[swa_i],
            kr_cur, vr_cur, ks_cur, vs_cur, cur_ring_pos, q_positions,
            k_new=k_new_q, v_new=v_new_q,
        )  # (B, Q, 12, 128)

        # Output gate * attn -> Overlapped chunk-pipelined W_o + ICI psum -> attn_post_conv
        gated = (attn_out.reshape(bsz, q_len, 1536).astype(jnp.float32) * jax.nn.sigmoid(g_p.astype(jnp.float32))).astype(jnp.bfloat16)
        o_sum = w8a8_row_parallel_overlapped_psum_v3(
            gated,
            W8A8DenseWeight(swa_w.w_o_i8[swa_i], swa_w.w_o_sc[swa_i]),
            axis_name="tp",
            num_chunks=o_psum_chunks,
            psum_fn=_psum_tp,
        )

        past_ap = cap_ro[il, slot_ids]
        o_conv, ap_win = _short_conv_1d(o_sum, past_ap, swa_w.attn_post_conv[swa_i], None)

        # Exact 6-layer block commit (`inkling2.cpp` L908-915):
        # sub_idx == 0 <=> il % 6 == 0: commit `res` onto `blocks_n[blk_idx]` & start new stream!
        is_block_start = (sub_idx == 0)
        res_norm = _rms_norm(res, None, RMS_NORM_EPS)
        blocks_n = jnp.where(
            is_block_start,
            blocks_n.at[blk_idx].set(res_norm),
            blocks_n,
        )
        n_blks = jnp.where(is_block_start, n_blks + 1, n_blks)
        cur_after_attn = jnp.where(
            is_block_start,
            o_conv,
            (res.astype(jnp.float32) + o_conv.astype(jnp.float32)).astype(jnp.bfloat16),
        )

        # MoE FFN
        cur_next, fp_out = _run_moe_ffn(
            cur_after_attn, blocks_n, n_blks, il,
            swa_w.ffn_res_query[swa_i], swa_w.ffn_norm[swa_i],
            swa_w.router_w[swa_i], swa_w.router_bias[swa_i], swa_w.ffn_post_conv[swa_i],
        )

        swa_delta = (kq_t, vq_t, ks_t, vs_t, _conv_out(k_win), _conv_out(v_win), _conv_out(ap_win), fp_out)
        return (cur_next, blocks_n, n_blks, blk_idx), swa_delta

    unroll_plan = choose_v3_scan_unroll(is_prefill, bsz, q_len, num_blocks)

    # ---- Outer 8-block scan: 5 SWA layers + 1 Global layer per block (icache-safe unroll!) ----
    def _attn_res_block(carry, blk_idx):
        cur_x, blocks_n, n_blks, taps_arr = carry

        # 1. Run 5 SWA layers (sub_idx = 0..4)
        (cur_x, blocks_n, n_blks, _), swa_deltas = jax.lax.scan(
            _swa_layer,
            (cur_x, blocks_n, n_blks, blk_idx),
            jnp.arange(5, dtype=jnp.int32),
            unroll=unroll_plan.swa_unroll,
        )

        # 2. Capture DSpark target tap at entry to Global layer il = blk_idx*6 + 5
        # Target layers are [5, 11, 17, 23, 29, 35, 41] => blk_idx in 0..6!
        taps_arr = jnp.where(
            blk_idx < 7,
            taps_arr.at[blk_idx].set(cur_x),
            taps_arr,
        )

        # 3. Global layer (il = blk_idx*6 + 5): Single-pass 3-query VMEM AttnRes + 3 norms (0 B temp!)
        il = blk_idx * 6 + 5
        res = cur_x
        inp_qkv = attn_res_mix_norm_v3(
            blocks_n, n_blks, cur_x,
            glob_w.attn_res_query[blk_idx],
            jnp.stack(
                [glob_w.attn_q_norm[blk_idx], glob_w.attn_k_norm[blk_idx], glob_w.attn_v_norm[blk_idx]],
                axis=0,
            ),
            eps=RMS_NORM_EPS,
        )  # (3, B, Q, D)
        inp_q, inp_k, inp_v = inp_qkv[0], inp_qkv[1], inp_qkv[2]

        # Fused Global Q-branch W8A8 Mega-GEMM (`3328` w/ packed w_sink -> 0 extra GEMMs, or `3264` legacy)
        qgr = w8a8_dense_linear(inp_q, W8A8DenseWeight(glob_w.w_qgr_i8[blk_idx], glob_w.w_qgr_sc[blk_idx]))
        if glob_w.w_qgr_i8.shape[-1] == GLOB_QGRS_PADDED_COLS:
            q_p, g_p, r_p, sinks = split_glob_qgrs(qgr)
        else:
            q_p = qgr[..., 0:1536]
            g_p = qgr[..., 1536:3072]
            r_p = qgr[..., 3072:3264]
            sinks = jnp.dot(inp_q.astype(jnp.float32), glob_w.w_sink[blk_idx].astype(jnp.float32)).astype(jnp.bfloat16)

        k_raw = w8a8_dense_linear(inp_k, W8A8DenseWeight(glob_w.w_k_i8[blk_idx], glob_w.w_k_sc[blk_idx]))
        v_raw = w8a8_dense_linear(inp_v, W8A8DenseWeight(glob_w.w_v_i8[blk_idx], glob_w.w_v_sc[blk_idx]))
        if glob_w.w_k_i8.shape[-1] == GLOB_KV_DYN_PADDED_COLS:
            k_p, k_dyn = split_glob_kv_dyn(k_raw)
            v_p, v_dyn = split_glob_kv_dyn(v_raw)
        else:
            k_p, v_p = k_raw, v_raw
            k_dyn = jnp.dot(inp_k.astype(jnp.float32), glob_w.k_conv_proj[blk_idx].astype(jnp.float32)).reshape(
                bsz, q_len, 2, SCONV_KERNEL_SIZE
            )
            v_dyn = jnp.dot(inp_v.astype(jnp.float32), glob_w.v_conv_proj[blk_idx].astype(jnp.float32)).reshape(
                bsz, q_len, 2, SCONV_KERNEL_SIZE
            )

        past_k = ck_ro[il, slot_ids]
        past_v = cv_ro[il, slot_ids]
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

        # When Global KV runs in INT4, orthogonal 128-dim Walsh-Hadamard rotation on (q_h, k_h)
        # preserves q·k identically while cutting INT4 key quantization MSE by 9.04x at 0 layout change.
        if g_kp_ro.dtype == jnp.int4:
            q_h = fwht_rotate_128(q_h)
            k_h = fwht_rotate_128(k_h)

        # Quantize current tokens & dequantize to match cached KV precision identically between Q=1 & Q=8!
        gkq, gksc, gvq, gvsc = quantize_kv_tokens(
            k_h.reshape(n_tok, 2, HEAD_DIM),
            v_h.reshape(n_tok, 2, HEAD_DIM),
            dtype=g_kp_ro.dtype,
        )
        k_new_q = (gkq.astype(jnp.bfloat16) * gksc.astype(jnp.bfloat16)[..., None]).reshape(
            bsz, q_len, 2, HEAD_DIM
        )
        v_new_q = (gvq.astype(jnp.bfloat16) * gvsc.astype(jnp.bfloat16)[..., None]).reshape(
            bsz, q_len, 2, HEAD_DIM
        )

        # Global Paged Attention (strictly read-only on 5D `g_kp_ro/g_vp_ro` + quantized `k_new_q/v_new_q`!)
        if is_prefill:
            attn_out_1 = chunked_prefill_attention_v3(
                q_h[0], r_h[0], sinks[0], glob_w.rel_bias[blk_idx],
                k_new_q[0], v_new_q[0],
                g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
                block_tables[0], q_positions[0, 0],
                is_swa=False,
                layer_idx=blk_idx,
            )
            attn_out = attn_out_1[None, ...]
        else:
            attn_out = global_paged_attention_v3(
                q_h, r_h, sinks, glob_w.rel_bias[blk_idx],
                g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
                block_tables, q_positions, seq_lens,
                k_new=k_new_q, v_new=v_new_q,
                layer_idx=blk_idx,
                num_splits=global_num_splits,
                shared_prefix_pages=shared_prefix_pages,
            )

        gated = (attn_out.reshape(bsz, q_len, 1536).astype(jnp.float32) * jax.nn.sigmoid(g_p.astype(jnp.float32))).astype(jnp.bfloat16)
        o_sum = w8a8_row_parallel_overlapped_psum_v3(
            gated,
            W8A8DenseWeight(glob_w.w_o_i8[blk_idx], glob_w.w_o_sc[blk_idx]),
            axis_name="tp",
            num_chunks=o_psum_chunks,
            psum_fn=_psum_tp,
        )

        past_ap = cap_ro[il, slot_ids]
        o_conv, ap_win = _short_conv_1d(o_sum, past_ap, glob_w.attn_post_conv[blk_idx], None)

        cur_after_attn = (res.astype(jnp.float32) + o_conv.astype(jnp.float32)).astype(jnp.bfloat16)

        cur_next, fp_out = _run_moe_ffn(
            cur_after_attn, blocks_n, n_blks, il,
            glob_w.ffn_res_query[blk_idx], glob_w.ffn_norm[blk_idx],
            glob_w.router_w[blk_idx], glob_w.router_bias[blk_idx], glob_w.ffn_post_conv[blk_idx],
        )

        blk_delta = (
            swa_deltas,
            gkq, gvq, gksc, gvsc,
            _conv_out(k_win), _conv_out(v_win), _conv_out(ap_win), fp_out,
        )
        return (cur_next, blocks_n, n_blks, taps_arr), blk_delta

    init_carry = (cur, blocks_normed, jnp.int32(0), taps)
    final_carry, all_deltas = jax.lax.scan(
        _attn_res_block,
        init_carry,
        jnp.arange(num_blocks, dtype=jnp.int32),
        unroll=unroll_plan.outer_unroll,
    )
    cur, blocks_normed, n_blks, taps = final_carry

    # ---- Donated in-place KV & ShortConv updates AFTER scan (zero read-before-write HBM gathers!) ----
    (
        all_swa_deltas,
        all_gkq, all_gvq, all_gksc, all_gvsc,
        all_g_ck, all_g_cv, all_g_cap, all_g_cfp,
    ) = all_deltas
    (
        all_swa_kq, all_swa_vq, all_swa_ks, all_swa_vs,
        all_swa_ck, all_swa_cv, all_swa_cap, all_swa_cfp,
    ) = all_swa_deltas

    # 1) Hardware-calibrated in-place Global KV pool update:
    #    - Decode / verify-8 (`n_tok <= 256`): aliased Pallas DMA (wins t=1..192 on TPU v5p).
    #    - Large chunked prefill (`n_tok > 256`): donated XLA bulk scatter (+4.6ms faster at Q=2048).
    if n_tok <= 256:
        g_kp, g_vp, g_ks, g_vs = update_global_kv_pages_v3(
            g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
            all_gkq, all_gvq,
            write_phys_pages, write_page_offs, tok_mask_2d,
            k_new_sc=all_gksc, v_new_sc=all_gvsc,
        )
    else:
        g_kp, g_vp, g_ks, g_vs = scatter_global_kv_masked(
            g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
            all_gkq, all_gvq, all_gksc, all_gvsc,
            write_phys_pages, write_page_offs, tok_mask_2d,
        )

    # 2) Hardware-calibrated in-place SWA 1024-token ring update (wrap-safe up to Q = 2048!):
    #    - Small decode (`n_tok <= 16`, B=1..2): aliased Pallas DMA (1.3-1.8x faster on v5p).
    #    - Batched decode / prefill (`n_tok > 16`): donated XLA scatter (+2ms at B=24, +44ms at Q=2048).
    n_swa_layers = num_blocks * 5
    swa_kq_40 = all_swa_kq.reshape(n_swa_layers, bsz, 2, q_len, HEAD_DIM)
    swa_vq_40 = all_swa_vq.reshape(n_swa_layers, bsz, 2, q_len, HEAD_DIM)
    swa_ks_40 = all_swa_ks.reshape(n_swa_layers, bsz, 2, q_len)
    swa_vs_40 = all_swa_vs.reshape(n_swa_layers, bsz, 2, q_len)
    if update_swa_slots:
        if n_tok <= 16:
            swa_kr, swa_vr, swa_ks, swa_vs, swa_ring_pos = update_swa_ring_v3(
                swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, q_positions, tok_mask_2d,
                swa_ring_pos=swa_ring_pos_ro,
            )
        else:
            swa_kr, swa_vr, swa_ks, swa_vs, swa_ring_pos = scatter_swa_ring_masked(
                swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro, swa_ring_pos_ro,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, q_positions, tok_mask_2d,
            )
        swa_kv_deltas = None
    else:
        swa_kr, swa_vr, swa_ks, swa_vs, swa_ring_pos = (
            swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro, swa_ring_pos_ro,
        )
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
        cap_h = jnp.concatenate([all_swa_cap, all_g_cap[:, None, ...]], axis=1).reshape(num_layers, bsz, 3, HIDDEN_SIZE)
        cfp_h = jnp.concatenate([all_swa_cfp, all_g_cfp[:, None, ...]], axis=1).reshape(num_layers, bsz, 3, HIDDEN_SIZE)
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
            taps = taps.at[7].set(cur_out)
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
                taps = taps.at[7].set(cur_out)
                h_for_logits = _pick_last_tok(cur_out)  # (B, 1, D)
            else:
                # Slice last valid token BEFORE output_res_query & output_norm (up to 2048x less work!)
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
            taps = taps.at[7].set(cur_out)
            h_for_logits = cur_out

        logits_loc = _w8a8_dense_linear_f32(h_for_logits, lm_head_i8, lm_head_sc)  # (B, Q_out, V_loc) f32
        if final_logit_softcapping > 0.0:
            logits_loc = final_logit_softcapping * jnp.tanh(logits_loc / final_logit_softcapping)

        # Mask padded vocab IDs >= unpadded_vocab_size
        global_v = rank * v_loc + jnp.arange(v_loc, dtype=jnp.int32)
        logits_loc = jnp.where(global_v[None, None, :] < unpadded_vocab_size, logits_loc, NEG_INF)

        # Fast on-device greedy argmax across chips (single bitcast u32 all_gather!)
        loc_max_val = jnp.max(logits_loc, axis=-1)                            # (B, Q_out)
        loc_max_id = rank * v_loc + jnp.argmax(logits_loc, axis=-1).astype(jnp.int32)
        all_vals, all_ids = all_gather_f32_i32_tp(loc_max_val, loc_max_id, axis_name="tp", axis=-1)
        best_chip = jnp.argmax(all_vals, axis=-1)
        greedy_ids = jnp.take_along_axis(all_ids, best_chip[..., None], axis=-1)[..., 0]  # (B, Q_out)

        # Top-64 per chip -> single bitcast tiled gather `(B, Q_out, 64 * C)` for top-p sampling!
        if compute_topk and not return_logits_loc:
            k_cand = min(64, v_loc)
            top_v_loc, top_i_loc = jax.lax.top_k(logits_loc, k_cand)                           # (B, Q_out, k_cand)
            top_i_glob = rank * v_loc + top_i_loc.astype(jnp.int32)
            top_vals, top_ids = all_gather_f32_i32_tp(
                top_v_loc, top_i_glob, axis_name="tp", axis=-1, tiled=True
            )
        else:
            top_vals = None
            top_ids = None

        logits_loc_out = logits_loc if return_logits_loc else None

    new_gkv = GlobalKVPoolV3(k_pages=g_kp, v_pages=g_vp, k_scales=g_ks, v_scales=g_vs)
    new_slots = SessionSlotStatesV3(
        swa_k_ring=swa_kr, swa_v_ring=swa_vr, swa_k_sc=swa_ks, swa_v_sc=swa_vs,
        swa_ring_pos=swa_ring_pos,
        conv_k=ck, conv_v=cv, conv_attn_post=cap, conv_ffn_post=cfp,
    )
    return (
        new_gkv, new_slots, greedy_ids, top_vals, top_ids,
        taps.transpose(1, 2, 0, 3), ck_h, cv_h, cap_h, cfp_h, swa_kv_deltas, logits_loc_out,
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
    if logits_mode == "none":
        out_specs = (sharded_spec, sharded_spec, rep_spec, rep_spec)
    else:
        out_specs = (sharded_spec, sharded_spec, rep_spec, rep_spec, rep_spec, rep_spec)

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
    *,
    rope_freq_base: float,
) -> DSparkSlotKVStateV3:
    """Per-chip DSpark split KV commit (1024 SWA ring + 4096 Global ring w/ 512 pinned sink) + `last_f_rnn`."""
    bsz, n_t, _, _ = taps.shape
    swa_ctx = dkv.k_ctx_swa.shape[3]
    glob_ctx = dkv.k_ctx_glob.shape[2]
    b_idx = jnp.arange(bsz, dtype=jnp.int32)

    # Local layers (0, 1, 3, 4): 1024-slot ring; Global layer (2): 512 pinned sink prefix + circular tail
    slot_pos_swa = positions % swa_ctx  # (B, N_tok)
    if glob_ctx > DSPARK_SINK_LEN:
        tail_cap = glob_ctx - DSPARK_SINK_LEN
        slot_pos_glob = jnp.where(
            positions < DSPARK_SINK_LEN,
            positions,
            DSPARK_SINK_LEN + (jnp.maximum(positions - DSPARK_SINK_LEN, 0) % tail_cap),
        )
    else:
        slot_pos_glob = positions % glob_ctx

    k_ctx_swa = dkv.k_ctx_swa
    v_ctx_swa = dkv.v_ctx_swa
    ctx_pos_swa = dkv.ctx_pos_swa
    k_ctx_glob = dkv.k_ctx_glob
    v_ctx_glob = dkv.v_ctx_glob
    ctx_pos_glob = dkv.ctx_pos_glob

    s_2d = slot_ids[:, None]
    valid_swa = dspark_swa_ring_valid_mask(valid_mask, ring_size=swa_ctx)
    valid_glob = dspark_swa_ring_valid_mask(valid_mask, ring_size=glob_ctx)
    pos_swa_safe = jnp.where(valid_swa, slot_pos_swa, jnp.int32(swa_ctx))
    pos_glob_safe = jnp.where(valid_glob, slot_pos_glob, jnp.int32(glob_ctx))

    ctx_pos_swa = ctx_pos_swa.at[s_2d, pos_swa_safe].set(positions, mode="drop")
    ctx_pos_glob = ctx_pos_glob.at[s_2d, pos_glob_safe].set(positions, mode="drop")

    # Single MXU BF16->FP32 matmul over all 5 DSpark layers (replaces 301 MB taps.astype(f32) copy + 5 VPU einsums!)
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
    p_idx_glob = pos_glob_safe[:, None, :]                  # (B, 1, N_tok)
    for il in range(5):
        ctx_h = _rms_norm(all_mixed[il], dw.dflare_norm[il], RMS_NORM_EPS)  # (B, N_tok, D)
        # Fused W8A8 KV context projection: [w_k_ctx(256), w_v_ctx(256)] -> 512
        kv_c = w8a8_dense_linear(ctx_h, W8A8DenseWeight(dw.w_kv_ctx_i8[il], dw.w_kv_ctx_sc[il]))
        k_c = kv_c[..., 0:256].reshape(bsz, n_t, 2, HEAD_DIM)
        v_c = kv_c[..., 256:512].reshape(bsz, n_t, 2, HEAD_DIM)
        k_c = dspark_rms_rope_v3(k_c, dw.k_ctx_norm[il], positions, freq_base=rope_freq_base, eps=RMS_NORM_EPS)
        kc_t = k_c.transpose(0, 2, 1, 3)
        vc_t = v_c.transpose(0, 2, 1, 3)
        if il in _DSPARK_LOCAL_IDX:
            swa_i = _DSPARK_LOCAL_IDX[il]
            k_ctx_swa = k_ctx_swa.at[swa_i, s_idx, h2_idx, p_idx_swa].set(kc_t, mode="drop")
            v_ctx_swa = v_ctx_swa.at[swa_i, s_idx, h2_idx, p_idx_swa].set(vc_t, mode="drop")
        else:
            k_ctx_glob = k_ctx_glob.at[s_idx, h2_idx, p_idx_glob].set(kc_t, mode="drop")
            v_ctx_glob = v_ctx_glob.at[s_idx, h2_idx, p_idx_glob].set(vc_t, mode="drop")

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
        k_ctx_glob=k_ctx_glob,
        v_ctx_glob=v_ctx_glob,
        ctx_pos_glob=ctx_pos_glob,
        last_f_rnn=last_f_rnn,
    )


def _make_dspark_commit_fn(mesh: Mesh, *, rope_freq_base: float):
    """Commit target hidden-state taps `(B, N_tok, 8, D)` into DSpark's split 5-layer KV cache & `last_f_rnn`."""

    def _body(dw, dkv, taps, positions, slot_ids, valid_mask):
        dw = jax.tree.map(lambda a: a[0], dw)
        dkv = jax.tree.map(lambda a: a[0], dkv)
        new_dkv = _dspark_commit_core(
            dw, dkv, taps, positions, slot_ids, valid_mask, rope_freq_base=rope_freq_base
        )
        return jax.tree.map(lambda a: a[None, ...], new_dkv)

    return jax.jit(
        jax.shard_map(
            _body, mesh=mesh,
            in_specs=(P("tp"), P("tp"), P(), P(), P(), P()),
            out_specs=P("tp"),
            check_vma=False,
        ),
        donate_argnums=(1,),
    )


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
    global_num_splits: int = 16,
    has_dspark: bool = True,
    dspark_rope_freq_base: float = 1_000_000.0,
    stochastic_mode: str = "greedy",
    enable_shared_prefix: bool = False,
    ici_wire_mode: str = "bf16",
):
    """Single-dispatch compiled 4-chip plain decode step: target Q=1 (+ fused DSpark commit + sampling).

    - `stochastic_mode == "greedy"`: skips `top_k` + PRNG, returns `greedy_ids[:, 0]`.
    - `stochastic_mode == "full_vocab"`: skips `top_k` + `argsort`, runs zero-`top_k` distributed Gumbel-max!
    - `stochastic_mode == "top_p"`: exact on-device top-256 nucleus (`top_p`) sampling.
    Host receives ONLY `(B,) int32` (4 bytes at `B=1`!) in ONE single TPU dispatch!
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
        tok_ids,
        q_positions,
        slot_ids,
        valid_batch,
        block_tables,
        seq_lens,
        write_phys_pages,
        write_page_offs,
        dw=None,
        dkv=None,
        temps=None,
        top_ps=None,
        rng_seed=None,
        shared_prefix_pages=0,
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
            compute_topk=(stochastic_mode == "top_p"),
            return_logits_loc=(stochastic_mode == "full_vocab"),
            update_conv_slots=True,
            update_swa_slots=True,
            shared_prefix_pages=(shared_prefix_pages if enable_shared_prefix else 0),
            ici_wire_mode=ici_wire_mode,
        )

        if stochastic_mode == "greedy":
            next_tokens = greedy_ids[:, 0]
        elif stochastic_mode == "full_vocab":
            assert logits_loc is not None and temps is not None and rng_seed is not None
            rank = jax.lax.axis_index("tp")
            next_tokens, _, _ = _sharded_softmax_and_gumbel_sample(
                logits_loc[:, 0, :],
                temps,
                temps <= 1e-5,
                jax.random.key(rng_seed, impl="rbg"),
                rank,
                v_loc,
                greedy_tok=greedy_ids[:, 0],
            )
        else:
            assert top_vals is not None and top_ids is not None
            assert temps is not None and top_ps is not None and rng_seed is not None
            next_tokens = _sample_from_gathered_topk_on_device(
                top_vals[:, 0, :],
                top_ids[:, 0, :],
                greedy_ids[:, 0],
                temps,
                top_ps,
                jax.random.key(rng_seed, impl="rbg"),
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
                valid_batch[:, None],
                rope_freq_base=dspark_rope_freq_base,
            )
            return (
                jax.tree.map(lambda a: a[None, ...], new_gkv),
                jax.tree.map(lambda a: a[None, ...], new_slots),
                jax.tree.map(lambda a: a[None, ...], new_dkv),
                next_tokens,
            )
        return (
            jax.tree.map(lambda a: a[None, ...], new_gkv),
            jax.tree.map(lambda a: a[None, ...], new_slots),
            next_tokens,
        )

    sh = P("tp")
    rep = P()
    extra_rep = (rep,) if enable_shared_prefix else ()
    if has_dspark:
        out_specs = (sh, sh, sh, rep)
        if stochastic_mode == "greedy":
            def _body_dg(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w,
                gkv, slots, dw, dkv,
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys, write_offs,
                *opt_args,
            ):
                sh_pages = opt_args[0] if enable_shared_prefix else 0
                return _run_plain(
                    token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                    swa_w, glob_w, moe_w, gkv, slots,
                    tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys, write_offs,
                    dw=dw, dkv=dkv, shared_prefix_pages=sh_pages,
                )

            in_specs = (
                sh, sh, sh, sh, sh, sh, sh, sh, sh,
                sh, sh, sh, sh,
                rep, rep, rep, rep, rep, rep, rep, rep,
            ) + extra_rep
            return jax.jit(
                jax.shard_map(_body_dg, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
                donate_argnums=(9, 10, 12),
            )

        def _body_ds(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w,
            gkv, slots, dw, dkv,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys, write_offs,
            temps, top_ps, rng_seed,
            *opt_args,
        ):
            sh_pages = opt_args[0] if enable_shared_prefix else 0
            return _run_plain(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w, gkv, slots,
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys, write_offs,
                dw=dw, dkv=dkv, temps=temps, top_ps=top_ps, rng_seed=rng_seed, shared_prefix_pages=sh_pages,
            )

        in_specs = (
            sh, sh, sh, sh, sh, sh, sh, sh, sh,
            sh, sh, sh, sh,
            rep, rep, rep, rep, rep, rep, rep, rep,
            rep, rep, rep,
        ) + extra_rep
        return jax.jit(
            jax.shard_map(_body_ds, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
            donate_argnums=(9, 10, 12),
        )

    out_specs = (sh, sh, rep)
    if stochastic_mode == "greedy":
        def _body_pg(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w,
            gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys, write_offs,
            *opt_args,
        ):
            sh_pages = opt_args[0] if enable_shared_prefix else 0
            return _run_plain(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w, gkv, slots,
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys, write_offs,
                shared_prefix_pages=sh_pages,
            )

        in_specs = (
            sh, sh, sh, sh, sh, sh, sh, sh, sh,
            sh, sh,
            rep, rep, rep, rep, rep, rep, rep, rep,
        ) + extra_rep
        return jax.jit(
            jax.shard_map(_body_pg, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
            donate_argnums=(9, 10),
        )

    def _body_ps(
        token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
        swa_w, glob_w, moe_w,
        gkv, slots,
        tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys, write_offs,
        temps, top_ps, rng_seed,
        *opt_args,
    ):
        sh_pages = opt_args[0] if enable_shared_prefix else 0
        return _run_plain(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys, write_offs,
            temps=temps, top_ps=top_ps, rng_seed=rng_seed, shared_prefix_pages=sh_pages,
        )

    in_specs = (
        sh, sh, sh, sh, sh, sh, sh, sh, sh,
        sh, sh,
        rep, rep, rep, rep, rep, rep, rep, rep,
        rep, rep, rep,
    ) + extra_rep
    return jax.jit(
        jax.shard_map(_body_ps, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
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
    *,
    rope_freq_base: float,
    final_logit_softcapping: float,
    unpadded_vocab_size: int,
    stochastic_mode: str = "greedy",
    temps: jax.Array | None = None,
    top_ps: jax.Array | None = None,
    draft_key: jax.Array | None = None,
    compute_confidences: bool = False,
    ici_wire_mode: str = "bf16",
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None]:
    """Per-chip 5-layer Tuned DSpark (fused W8A8 + 2-way online softmax) + 7-step recurrent Markov head."""
    rank = jax.lax.axis_index("tp")
    v_loc = int(token_embd.shape[0])
    bsz = anchor_tokens.shape[0]
    block = 8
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
    ctx_pos_glob = dkv.ctx_pos_glob[slot_ids]  # (B, glob_ctx)
    ctx_valid_swa = (
        (ctx_pos_swa >= 0)
        & (ctx_pos_swa < anchor_pos[:, None])
        & ((anchor_pos[:, None] - ctx_pos_swa) < SLIDING_WINDOW_SIZE)
    )
    ctx_valid_glob = (ctx_pos_glob >= 0) & (ctx_pos_glob < anchor_pos[:, None])
    f_rnn = dkv.last_f_rnn[slot_ids]  # (B, D) bf16 (resident on TPU!)

    # 2. 5 Dense Transformer Layers with Fused W8A8 Linears + VMEM RoPE + 2-Way Online Softmax + Overlapped ICI
    for il in range(5):
        res = cur
        h = _rms_norm(cur, dw.attn_norm[il], RMS_NORM_EPS)
        qkv = w8a8_dense_linear(h, W8A8DenseWeight(dw.w_qkv_i8[il], dw.w_qkv_sc[il]))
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
            ctx_valid = ctx_valid_swa
        else:
            k_ctx_l = dkv.k_ctx_glob[slot_ids]        # (B, 2, glob_ctx, 128) bf16
            v_ctx_l = dkv.v_ctx_glob[slot_ids]
            ctx_valid = ctx_valid_glob

        a_out = dspark_two_way_attn_v3(
            q, k_blk, v_blk, k_ctx_l, v_ctx_l, ctx_valid,
            scale=scale, flatten_heads=True,
        )  # (B, block, 1536) bf16

        ds_chunks = 1
        o_sum = w8a8_row_parallel_overlapped_psum_v3(
            a_out, W8A8DenseWeight(dw.w_o_i8[il], dw.w_o_sc[il]),
            axis_name="tp", num_chunks=ds_chunks, psum_fn=_ds_psum_tp,
        )
        cur = (res.astype(jnp.float32) + o_sum.astype(jnp.float32)).astype(jnp.bfloat16)

        res2 = cur
        h2 = _rms_norm(cur, dw.ffn_norm[il], RMS_NORM_EPS)
        gu = _w8a8_dense_linear_f32(h2, dw.w_gate_up_i8[il], dw.w_gate_up_sc[il])
        ffn_act = (jax.nn.silu(gu[..., :d_ff]) * gu[..., d_ff:]).astype(jnp.bfloat16)
        # dw.w_down_i8 is only ~1.18 MB (0.43 us); keep num_chunks=1 to save 5 ICI launches/step!
        d_sum = w8a8_row_parallel_overlapped_psum_v3(
            ffn_act, W8A8DenseWeight(dw.w_down_i8[il], dw.w_down_sc[il]),
            axis_name="tp", num_chunks=1, psum_fn=_ds_psum_tp,
        )
        cur = (res2.astype(jnp.float32) + d_sum.astype(jnp.float32)).astype(jnp.bfloat16)

    hidden = _rms_norm(cur, dw.output_norm, RMS_NORM_EPS)[:, 1:, :]  # (B, 7, D)

    # 3. Precompute base logits (B, 7, V_loc) via W8A8 lm_head & Markov context projection (B, 7, 768)
    base_logits = _w8a8_dense_linear_f32(hidden, lm_head_i8, lm_head_sc)  # (B, 7, V_loc) f32
    f_rnn_b = jnp.broadcast_to(f_rnn[:, None, :], (bsz, 7, HIDDEN_SIZE))
    ctx_in = jnp.concatenate([hidden, f_rnn_b], axis=-1).astype(jnp.bfloat16)  # (B, 7, 9216)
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

        _, out_g = jax.lax.scan(_markov_step_greedy, (init_state, anchor_tokens), jnp.arange(7, dtype=jnp.int32))
        if compute_confidences:
            draft_toks, conf_g = out_g
            return draft_toks.T, None, None, None, conf_g.T
        return out_g.T, None, None, None, None  # (B, 7) int32

    if stochastic_mode == "full_vocab":
        assert temps is not None and draft_key is not None
        is_greedy = temps <= 1e-5
        step_keys = jax.random.split(draft_key, 7)

        def _markov_step_full_vocab(carry, step_pack):
            step_idx, step_key = step_pack
            state, prev_tok = carry
            w1_prev = dw.markov_w1[prev_tok].astype(jnp.float32)
            step_in = jnp.concatenate([state, w1_prev], axis=-1).astype(jnp.bfloat16)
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
            logits_loc = jnp.where(global_v[None, :] < unpadded_vocab_size, logits_loc, NEG_INF)
            next_tok, q_prob, q_probs_loc = _sharded_softmax_and_gumbel_sample(
                logits_loc, temps, is_greedy, step_key, rank, v_loc
            )
            if compute_confidences:
                conf_s = jax.lax.pmax(jnp.max(q_probs_loc, axis=-1), axis_name="tp")
                return (state_new, next_tok), (next_tok, q_prob, q_probs_loc.astype(jnp.bfloat16), conf_s)
            return (state_new, next_tok), (next_tok, q_prob, q_probs_loc.astype(jnp.bfloat16))

        _, out_fv = jax.lax.scan(
            _markov_step_full_vocab,
            (init_state, anchor_tokens),
            (jnp.arange(7, dtype=jnp.int32), step_keys),
        )
        if compute_confidences:
            draft_toks, q_probs, q_probs_loc, conf_fv = out_fv
            conf7 = conf_fv.T
        else:
            draft_toks, q_probs, q_probs_loc = out_fv
            conf7 = None
        return (
            draft_toks.T,                          # (B, 7) i32
            q_probs.T,                             # (B, 7) f32
            jnp.swapaxes(q_probs_loc, 0, 1),       # (B, 7, V_loc) bf16 (chip-local!)
            None,
            conf7,
        )

    assert stochastic_mode == "top_p", f"Unsupported stochastic_mode={stochastic_mode!r}"
    assert temps is not None and top_ps is not None and draft_key is not None
    k_local = min(64, v_loc)
    b_1d = jnp.arange(bsz, dtype=jnp.int32)
    is_greedy = temps <= 1e-5
    safe_t = jnp.where(is_greedy, 1.0, temps)[:, None]  # (B, 1)
    step_keys = jax.random.split(draft_key, 7)

    def _markov_step_stochastic(carry, step_pack):
        step_idx, step_key = step_pack
        state, prev_tok = carry
        w1_prev = dw.markov_w1[prev_tok].astype(jnp.float32)
        step_in = jnp.concatenate([state, w1_prev], axis=-1).astype(jnp.bfloat16)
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
        logits_loc = jnp.where(global_v[None, :] < unpadded_vocab_size, logits_loc, NEG_INF)

        lv, li = jax.lax.top_k(logits_loc, k_local)
        gi = rank * v_loc + li.astype(jnp.int32)
        av, ai = all_gather_f32_i32_tp(lv, gi, axis_name="tp", axis=-1, tiled=True)  # (B, K)
        k_total = int(av.shape[-1])
        ord_q = jnp.argsort(-av, axis=-1)
        qv_s = jnp.take_along_axis(av, ord_q, axis=-1)
        qi_s = jnp.take_along_axis(ai, ord_q, axis=-1)
        greedy_tok = qi_s[:, 0]

        q_scaled = (qv_s - qv_s[:, :1]) / safe_t
        q_scaled = jnp.where(qv_s > (NEG_INF * 0.5), q_scaled, -1e9)
        q_raw = jnp.exp(q_scaled)
        q_raw = q_raw / jnp.maximum(jnp.sum(q_raw, axis=-1, keepdims=True), 1e-12)
        q_cdf_excl = jnp.cumsum(q_raw, axis=-1) - q_raw
        q_keep = (q_cdf_excl < top_ps[:, None]) | (jnp.arange(k_total, dtype=jnp.int32)[None, :] == 0)
        q_nuc = jnp.where(q_keep, q_raw, 0.0)
        q_nuc = q_nuc / jnp.maximum(jnp.sum(q_nuc, axis=-1, keepdims=True), 1e-12)

        u_d = jax.random.uniform(step_key, (bsz, 1), dtype=jnp.float32)
        q_cdf = jnp.cumsum(q_nuc, axis=-1)
        q_last_nz = jnp.max(
            jnp.where(q_nuc > 0.0, jnp.arange(k_total, dtype=jnp.int32)[None, :], jnp.int32(0)),
            axis=-1,
        )
        d_pick = jnp.minimum(jnp.sum((q_cdf <= u_d).astype(jnp.int32), axis=-1), q_last_nz)
        sampled_tok = qi_s[b_1d, d_pick]
        next_tok = jnp.where(is_greedy, greedy_tok, sampled_tok)
        q_prob = jnp.where(is_greedy, 1.0, q_nuc[b_1d, d_pick])
        return (state_new, next_tok), (next_tok, q_prob, q_nuc, qi_s)

    _, (draft_toks, q_probs, q_nucs, q_ids) = jax.lax.scan(
        _markov_step_stochastic,
        (init_state, anchor_tokens),
        (jnp.arange(7, dtype=jnp.int32), step_keys),
    )
    q_nucs_sw = jnp.swapaxes(q_nucs, 0, 1)  # (B, 7, K) f32
    conf7_tp = q_nucs_sw[:, :, 0] if compute_confidences else None
    return (
        draft_toks.T,                       # (B, 7) i32
        q_probs.T,                          # (B, 7) f32
        q_nucs_sw,                          # (B, 7, K) f32
        jnp.swapaxes(q_ids, 0, 1),          # (B, 7, K) i32
        conf7_tp,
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
):
    """Single compiled 4-chip TPU step: draft7 -> verify8 -> accept -> post-accept scatter -> DSpark commit."""
    if stochastic_mode not in ("greedy", "full_vocab", "top_p"):
        raise ValueError(f"Unsupported stochastic_mode={stochastic_mode!r}")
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
        anchor_tokens,    # (B,) i32
        anchor_pos,       # (B,) i32
        slot_ids,         # (B,) i32
        valid_batch,      # (B,) bool
        block_tables,     # (B, max_pages) i32
        write_phys8,      # (B, 8) i32
        write_offs8,      # (B, 8) i32
        temps=None,       # optional (B,) f32 (stochastic modes only)
        top_ps=None,      # optional (B,) f32 (top_p mode only)
        rng_seed=None,    # optional scalar u32/i32 replicated across TP (stochastic modes only)
        min_survival=0.0, # optional scalar f32 when enable_adaptive_verify=True
        shared_prefix_pages=0,  # optional scalar i32 when enable_shared_prefix=True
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

        v_loc = int(token_embd.shape[0])
        bsz = anchor_tokens.shape[0]
        b_1d = jnp.arange(bsz, dtype=jnp.int32)

        if stochastic_mode != "greedy":
            assert rng_seed is not None
            k_draft, k_acc, k_res = jax.random.split(jax.random.key(rng_seed, impl="rbg"), 3)
        else:
            k_draft = k_acc = k_res = None

        # 1. On-device 5-layer Tuned DSpark + 7-step Markov draft (reads `dkv.last_f_rnn` on-device!)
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
            rope_freq_base=dspark_rope_freq_base,
            final_logit_softcapping=dspark_final_logit_softcapping,
            unpadded_vocab_size=dspark_unpadded_vocab_size,
            stochastic_mode=stochastic_mode,
            temps=temps,
            top_ps=top_ps,
            draft_key=k_draft,
            compute_confidences=enable_adaptive_verify,
            ici_wire_mode=ici_wire_mode,
        )  # draft7: (B, 7) i32

        if enable_adaptive_verify and conf7 is not None:
            valid_verify_tok = build_in_graph_verify_mask(
                valid_batch, conf7, min_survival=min_survival
            )  # (B, 8) bool
        else:
            valid_verify_tok = None

        # 2. Assemble 8-token target verification inputs directly on-device
        toks8 = jnp.concatenate([anchor_tokens[:, None], draft7], axis=1)           # (B, 8)
        qpos8 = anchor_pos[:, None] + jnp.arange(8, dtype=jnp.int32)[None, :]       # (B, 8)
        seq_lens = jnp.where(valid_batch, anchor_pos + 8, anchor_pos + 8)           # (B,)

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
        )

        # 4. On-device exact verification (greedy OR zero-top_k full_vocab OR top-256 top_p Leviathan!)
        if stochastic_mode == "greedy":
            matches = (greedy8[:, :7] == draft7)                                        # (B, 7)
            if valid_verify_tok is not None:
                matches, n_accepts = apply_trimmed_verify_rejection(matches, valid_verify_tok)
                accepted_drafts = n_accepts - 1
                emitted8 = jnp.concatenate([draft7, jnp.zeros((bsz, 1), dtype=jnp.int32)], axis=1)
                emitted8 = emitted8.at[b_1d, accepted_drafts].set(greedy8[b_1d, accepted_drafts])
            else:
                prefix_ok = jnp.cumprod(matches.astype(jnp.int32), axis=1).astype(jnp.bool_)
                accepted_drafts = jnp.sum(prefix_ok.astype(jnp.int32), axis=1)          # (B,) in [0..7]
                n_accepts = jnp.where(valid_batch, jnp.int32(1) + accepted_drafts, jnp.int32(1))
                emitted8 = greedy8
        elif stochastic_mode == "full_vocab":
            # Zero-top_k full-vocab distributed Gumbel-max Leviathan verification!
            assert logits_loc8 is not None and q_draft7 is not None and q_aux7 is not None
            assert temps is not None and k_acc is not None and k_res is not None
            rank = jax.lax.axis_index("tp")
            q_probs_loc7 = q_aux7                                                       # (B, 7, V_loc) bf16
            is_greedy = temps <= 1e-5                                                   # (B,)
            safe_t = jnp.where(is_greedy, 1.0, temps)[:, None, None]                    # (B, 1, 1)

            valid_v8 = logits_loc8 > (NEG_INF * 0.5)                                    # (B, 8, V_loc)
            scaled8 = jnp.where(valid_v8, logits_loc8 / safe_t, NEG_INF)
            m_loc8 = jnp.max(scaled8, axis=-1)                                          # (B, 8)
            m_glob8 = jax.lax.pmax(m_loc8, axis_name="tp")                              # (B, 8)
            exp_loc8 = jnp.exp2((scaled8 - m_glob8[..., None]) * LOG2E)
            exp_loc8 = jnp.where(valid_v8, exp_loc8, 0.0)
            z_glob8 = jnp.maximum(
                jax.lax.psum(jnp.sum(exp_loc8, axis=-1), axis_name="tp"), 1e-12
            )                                                                           # (B, 8)
            p_loc8 = exp_loc8 / z_glob8[..., None]                                      # (B, 8, V_loc) f32

            loc_d = draft7 - rank * v_loc                                               # (B, 7) i32
            in_s = (loc_d >= 0) & (loc_d < v_loc)                                       # (B, 7) bool
            j_7 = jnp.arange(7, dtype=jnp.int32)[None, :]                               # (1, 7)
            p_d_loc = jnp.where(
                in_s,
                p_loc8[b_1d[:, None], j_7, jnp.where(in_s, loc_d, 0)],
                0.0,
            )                                                                           # (B, 7) f32
            p_draft = jax.lax.psum(p_d_loc, axis_name="tp")                             # (B, 7) f32

            acc_prob = jnp.minimum(1.0, p_draft / jnp.maximum(q_draft7, 1e-12))         # (B, 7)
            u_acc = jax.random.uniform(k_acc, (bsz, 7), dtype=jnp.float32)
            matches_stoch = u_acc < acc_prob
            matches_greedy = (greedy8[:, :7] == draft7)
            matches = jnp.where(is_greedy[:, None], matches_greedy, matches_stoch)      # (B, 7)
            if valid_verify_tok is not None:
                matches, n_accepts = apply_trimmed_verify_rejection(matches, valid_verify_tok)
                accepted_drafts = n_accepts - 1
                has_rej = is_residual_rejection_v3(accepted_drafts, valid_verify_tok)
            else:
                prefix_ok = jnp.cumprod(matches.astype(jnp.int32), axis=1).astype(jnp.bool_)
                accepted_drafts = jnp.sum(prefix_ok.astype(jnp.int32), axis=1)          # (B,) in [0..7]
                n_accepts = jnp.where(valid_batch, jnp.int32(1) + accepted_drafts, jnp.int32(1))
                has_rej = accepted_drafts < 7

            # Exact Leviathan residual on verified rejection (`max(0, p_k - q_k)`) or direct `p_k` on full accept / trim!
            p_k_loc = p_loc8[b_1d, accepted_drafts, :]                                  # (B, V_loc) f32
            q_k_loc = q_probs_loc7[b_1d, jnp.minimum(accepted_drafts, 6), :].astype(jnp.float32)
            p_res_loc = jnp.where(has_rej[:, None], jnp.maximum(0.0, p_k_loc - q_k_loc), p_k_loc)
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

            v_f32 = top_vals.astype(jnp.float32)                                        # (B, 8, K)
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
            p_nuc = p_nuc / jnp.maximum(jnp.sum(p_nuc, axis=-1, keepdims=True), 1e-12)  # (B, 8, K)

            assert q_draft7 is not None and q_nuc7 is not None and q_ids7 is not None
            assert k_acc is not None and k_res is not None
            p_draft = jnp.sum(
                jnp.where(ids_s[:, :7, :] == draft7[:, :, None], p_nuc[:, :7, :], 0.0),
                axis=-1,
            )                                                                           # (B, 7)
            acc_prob = jnp.minimum(1.0, p_draft / jnp.maximum(q_draft7, 1e-12))         # (B, 7)
            u_acc = jax.random.uniform(k_acc, (bsz, 7), dtype=jnp.float32)
            matches_stoch = u_acc < acc_prob
            matches_greedy = (greedy8[:, :7] == draft7)
            matches = jnp.where(is_greedy[:, None], matches_greedy, matches_stoch)      # (B, 7)
            if valid_verify_tok is not None:
                matches, n_accepts = apply_trimmed_verify_rejection(matches, valid_verify_tok)
                accepted_drafts = n_accepts - 1
                has_rej = is_residual_rejection_v3(accepted_drafts, valid_verify_tok)
            else:
                prefix_ok = jnp.cumprod(matches.astype(jnp.int32), axis=1).astype(jnp.bool_)
                accepted_drafts = jnp.sum(prefix_ok.astype(jnp.int32), axis=1)          # (B,) in [0..7]
                n_accepts = jnp.where(valid_batch, jnp.int32(1) + accepted_drafts, jnp.int32(1))
                has_rej = accepted_drafts < 7

            p_k = p_nuc[b_1d, accepted_drafts, :]                                       # (B, K)
            ids_k = ids_s[b_1d, accepted_drafts, :]                                     # (B, K)
            rej_step = jnp.minimum(accepted_drafts, 6)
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

        # 5. Post-accept ONLY SWA 1024-slot ring scatter (`mode="drop"`, 0 prior HBM reads!) &
        #    compact ShortConv `[n_accepts : n_accepts + 3]` selection (`-986.6 MB` cluster peak HBM!)
        accept_mask = valid_batch[:, None] & (jnp.arange(8, dtype=jnp.int32)[None, :] < n_accepts[:, None])  # (B, 8)
        assert swa_kv_deltas is not None
        swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40 = swa_kv_deltas
        if bsz * 8 <= 16:
            new_swa_kr, new_swa_vr, new_swa_ks, new_swa_vs, new_swa_ring_pos = update_swa_ring_v3(
                new_slots.swa_k_ring, new_slots.swa_v_ring, new_slots.swa_k_sc, new_slots.swa_v_sc,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, qpos8, accept_mask,
                swa_ring_pos=new_slots.swa_ring_pos,
            )
        else:
            new_swa_kr, new_swa_vr, new_swa_ks, new_swa_vs, new_swa_ring_pos = scatter_swa_ring_masked(
                new_slots.swa_k_ring, new_slots.swa_v_ring, new_slots.swa_k_sc, new_slots.swa_v_sc,
                new_slots.swa_ring_pos,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, qpos8, accept_mask,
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
            conv_k=select_accepted_conv_window_v3(new_slots.conv_k, ck_h, slot_ids, n_accepts, valid_batch),
            conv_v=select_accepted_conv_window_v3(new_slots.conv_v, cv_h, slot_ids, n_accepts, valid_batch),
            conv_attn_post=select_accepted_conv_window_v3(new_slots.conv_attn_post, cap_h, slot_ids, n_accepts, valid_batch),
            conv_ffn_post=select_accepted_conv_window_v3(new_slots.conv_ffn_post, cfp_h, slot_ids, n_accepts, valid_batch),
        )

        # 6. On-device DSpark KV commit + `last_f_rnn` update ONLY for accepted positions `[0..n_accepts)`!
        final_dkv = _dspark_commit_core(
            dw, dkv, taps8, qpos8, slot_ids, accept_mask, rope_freq_base=dspark_rope_freq_base
        )

        return (
            jax.tree.map(lambda a: a[None, ...], new_gkv),
            jax.tree.map(lambda a: a[None, ...], final_slots),
            jax.tree.map(lambda a: a[None, ...], final_dkv),
            emitted8,
            n_accepts,
        )

    sh = P("tp")
    rep = P()
    out_specs = (sh, sh, sh, rep, rep)
    extra_rep = (() if not enable_adaptive_verify else (rep,)) + (() if not enable_shared_prefix else (rep,))

    if stochastic_mode == "greedy":
        def _body_greedy(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w,
            gkv, slots, dw, dkv,
            anchor_tokens, anchor_pos, slot_ids, valid_batch, block_tables, write_phys8, write_offs8,
            *opt_args,
        ):
            idx = 0
            min_surv = opt_args[idx] if enable_adaptive_verify else 0.0
            if enable_adaptive_verify:
                idx += 1
            sh_pages = opt_args[idx] if enable_shared_prefix else 0
            return _run_fused(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w,
                gkv, slots, dw, dkv,
                anchor_tokens, anchor_pos, slot_ids, valid_batch, block_tables, write_phys8, write_offs8,
                min_survival=min_surv, shared_prefix_pages=sh_pages,
            )

        in_specs = (
            sh, sh, sh, sh, sh, sh, sh, sh, sh,
            sh, sh, sh, sh,
            rep, rep, rep, rep, rep, rep, rep,
        ) + extra_rep
        return jax.jit(
            jax.shard_map(_body_greedy, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
            donate_argnums=(9, 10, 12),
        )

    def _body_stochastic(
        token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
        swa_w, glob_w, moe_w,
        gkv, slots, dw, dkv,
        anchor_tokens, anchor_pos, slot_ids, valid_batch, block_tables, write_phys8, write_offs8,
        temps, top_ps, rng_seed,
        *opt_args,
    ):
        idx = 0
        min_surv = opt_args[idx] if enable_adaptive_verify else 0.0
        if enable_adaptive_verify:
            idx += 1
        sh_pages = opt_args[idx] if enable_shared_prefix else 0
        return _run_fused(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w,
            gkv, slots, dw, dkv,
            anchor_tokens, anchor_pos, slot_ids, valid_batch, block_tables, write_phys8, write_offs8,
            temps=temps, top_ps=top_ps, rng_seed=rng_seed,
            min_survival=min_surv, shared_prefix_pages=sh_pages,
        )

    in_specs = (
        sh, sh, sh, sh, sh, sh, sh, sh, sh,
        sh, sh, sh, sh,
        rep, rep, rep, rep, rep, rep, rep,
        rep, rep, rep,
    ) + extra_rep
    return jax.jit(
        jax.shard_map(_body_stochastic, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
        donate_argnums=(9, 10, 12),
    )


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


class LiveTPUv3Engine:
    """Complete live 4-chip TPU `v5p-8` engine for abliterated Inkling 2 Small + Tuned DSpark."""

    PREFILL_CHUNKS: tuple[int, ...] = PADDED_PREFILL_BUCKETS
    BATCH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32)
    # Single static full-context page-table width (288 * 1024 = 294,912 tokens):
    # `blockspec_far_splitk_pallas` drives its loop dynamically via SMEM `active_pages_per_split`
    # and skips far attention entirely when `num_far_pages == 0`, so eliminating smaller buckets
    # prevents mid-conversation XLA compile stalls across 4K/16K/64K/128K->291K at zero runtime cost.
    PAGE_BUCKETS: tuple[int, ...] = (288,)
    supports_stochastic_dspark: bool = True

    def __init__(
        self,
        weights: Inkling2WeightsV3,
        *,
        dspark_weights: TunedDSparkWeightsV3 | None = None,
        mesh: Mesh | None = None,
        max_context: int = 294_912,
        max_slots: int = 32,
        global_kv_pages: int = 1280,
        global_kv_dtype: jnp.dtype = jnp.int8,
        dspark_ctx_len: int = 4096,
        enable_prefix_cache: bool = True,
        prefix_cache_max_snapshots: int = 32,
        prefix_cache_max_snapshot_bytes: int = 4 * 1024**3,
        prefix_snapshot_stride_pages: int = 4,
        ici_wire_mode: str = "bf16",
        enable_adaptive_verify: bool | None = None,
        adaptive_min_survival: float = 0.15,
        async_prefix_snapshots: bool = True,
    ) -> None:
        self.devices = list(jax.devices())
        self.num_chips = len(self.devices)
        self.mesh = mesh or Mesh(np.array(self.devices), axis_names=("tp",))
        self.sharding_tp = NamedSharding(self.mesh, P("tp"))
        self.weights = weights
        self.dspark_weights = dspark_weights
        self.num_layers = int(weights.moe.w_gate_i4.shape[1])
        self.experts_per_chip = int(weights.moe.w_gate_i4.shape[2])
        self.num_global_layers = int(weights.glob.w_qgr_i8.shape[1])
        self.num_swa_layers = int(weights.swa.w_qkvgr_i8.shape[1])
        self.v_loc = int(weights.token_embd.shape[1])
        self.max_context = int(max_context)
        self.max_pages_per_seq = (self.max_context + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        # Reserve slot 0 & page 0 as dummy sinks OUTSIDE `max_slots` / `global_kv_pages`
        # so the full advertised capacity (`1..max_slots` & `1..global_kv_pages`) is usable!
        self.max_slots = int(max_slots)
        self.slot_table_size = self.max_slots + 1
        self.global_kv_pages = int(global_kv_pages)
        self.page_pool_size = self.global_kv_pages + 1
        self.dspark_ctx_len = int(dspark_ctx_len)
        self.dspark_swa_len = min(DSPARK_SWA_RING_SIZE, self.dspark_ctx_len)
        self.ici_wire_mode = str(ici_wire_mode).strip().lower()
        # None = auto-enable lossless confidence-trimmed verify for batched decode (b_pad >= 4),
        # keeping B=1..2 free of 7 extra pmax ICI collectives!
        self.enable_adaptive_verify: bool | None = enable_adaptive_verify
        self.adaptive_min_survival = float(adaptive_min_survival)
        self.adaptive_verify_ctrl = AdaptiveVerifyControllerV3()
        self._rng = np.random.default_rng()

        def _alloc(per_chip_shape: tuple[int, ...], dtype: jnp.dtype, fill_val: int = 0) -> jax.Array:
            arrs = [
                jax.device_put(
                    jnp.full((1,) + per_chip_shape, fill_val, dtype=dtype)
                    if fill_val != 0
                    else jnp.zeros((1,) + per_chip_shape, dtype=dtype),
                    d,
                )
                for d in self.devices
            ]
            return jax.make_array_from_single_device_arrays(
                (self.num_chips,) + per_chip_shape, self.sharding_tp, arrs
            )

        # Allocate resident Global Paged KV pool + 1024-slot SWA ring + ShortConv states in HBM3
        self.gkv = GlobalKVPoolV3(
            k_pages=_alloc((self.num_global_layers, self.page_pool_size, 2, BLOCKSPEC_PAGE_SIZE, HEAD_DIM), global_kv_dtype),
            v_pages=_alloc((self.num_global_layers, self.page_pool_size, 2, BLOCKSPEC_PAGE_SIZE, HEAD_DIM), global_kv_dtype),
            k_scales=_alloc((self.num_global_layers, self.page_pool_size, 2, 8, BLOCKSPEC_PAGE_SIZE), jnp.bfloat16),
            v_scales=_alloc((self.num_global_layers, self.page_pool_size, 2, 8, BLOCKSPEC_PAGE_SIZE), jnp.bfloat16),
        )
        self.slots = SessionSlotStatesV3(
            swa_k_ring=_alloc((self.num_swa_layers, self.slot_table_size, 2, SWA_RING_SIZE, HEAD_DIM), jnp.int8),
            swa_v_ring=_alloc((self.num_swa_layers, self.slot_table_size, 2, SWA_RING_SIZE, HEAD_DIM), jnp.int8),
            swa_k_sc=_alloc((self.num_swa_layers, self.slot_table_size, 2, SWA_RING_SIZE), jnp.bfloat16),
            swa_v_sc=_alloc((self.num_swa_layers, self.slot_table_size, 2, SWA_RING_SIZE), jnp.bfloat16),
            swa_ring_pos=_alloc((self.slot_table_size, SWA_RING_SIZE), jnp.int32, fill_val=-1),
            conv_k=_alloc((self.num_layers, self.slot_table_size, 3, 256), jnp.bfloat16),
            conv_v=_alloc((self.num_layers, self.slot_table_size, 3, 256), jnp.bfloat16),
            conv_attn_post=_alloc((self.num_layers, self.slot_table_size, 3, HIDDEN_SIZE), jnp.bfloat16),
            conv_ffn_post=_alloc((self.num_layers, self.slot_table_size, 3, HIDDEN_SIZE), jnp.bfloat16),
        )
        self.dkv: DSparkSlotKVStateV3 | None = None
        self._dspark_arrs: _DSparkArraysV3 | None = None
        if dspark_weights is not None:
            self._dspark_arrs = _dspark_arrays(dspark_weights)
            self.dkv = DSparkSlotKVStateV3(
                k_ctx_swa=_alloc((4, self.slot_table_size, 2, self.dspark_swa_len, HEAD_DIM), jnp.bfloat16),
                v_ctx_swa=_alloc((4, self.slot_table_size, 2, self.dspark_swa_len, HEAD_DIM), jnp.bfloat16),
                ctx_pos_swa=_alloc((self.slot_table_size, self.dspark_swa_len), jnp.int32, fill_val=-1),
                k_ctx_glob=_alloc((self.slot_table_size, 2, self.dspark_ctx_len, HEAD_DIM), jnp.bfloat16),
                v_ctx_glob=_alloc((self.slot_table_size, 2, self.dspark_ctx_len, HEAD_DIM), jnp.bfloat16),
                ctx_pos_glob=_alloc((self.slot_table_size, self.dspark_ctx_len), jnp.int32, fill_val=-1),
                last_f_rnn=_alloc((self.slot_table_size, HIDDEN_SIZE), jnp.bfloat16),
            )

        # Full advertised capacity usable (`1..global_kv_pages` & `1..max_slots`; 0 = dummy sink)
        self._free_pages: list[int] = list(range(self.global_kv_pages, 0, -1))
        self._free_slots: list[int] = list(range(self.max_slots, 0, -1))
        self.sessions: dict[str, LiveSession] = {}
        self.peak_resident: int = 0

        # Page-aligned (1024-token) global KV + host-RAM recurrent boundary prefix cache (Carbon P1 #7)
        self._prefix_snapshot_stride = max(1, int(prefix_snapshot_stride_pages))
        self.prefix_cache: V3PagePrefixCache | None = (
            V3PagePrefixCache(
                page_size=BLOCKSPEC_PAGE_SIZE,
                max_snapshots=prefix_cache_max_snapshots,
                max_snapshot_bytes=prefix_cache_max_snapshot_bytes,
            )
            if enable_prefix_cache
            else None
        )

        # Compiled caches:
        #   - `_fwd_fns`: `(is_prefill, B, Q, page_bucket, logits_mode)` (padded prefill chunks)
        #   - `_plain_decode_fns`: `(B, page_bucket, stochastic_mode[, shared_prefix])`
        #   - `_fused_dspark_fns`: `(B, page_bucket, stochastic_mode[, adaptive_verify, shared_prefix])`
        self._fwd_fns: dict[tuple[Any, ...], Callable] = {}
        self._plain_decode_fns: dict[tuple[Any, ...], Callable] = {}
        self._fused_dspark_fns: dict[tuple[Any, ...], Callable] = {}
        self._dspark_commit_fn = (
            _make_dspark_commit_fn(self.mesh, rope_freq_base=dspark_weights.rope_freq_base)
            if dspark_weights is not None
            else None
        )

        # Zero-copy donated slot reset / fused boundary extract / restore helpers + async D2H snapshotter
        self._reset_slot_fn = self._build_reset_slot_fn()
        self._reset_dkv_slot_fn = self._build_reset_dkv_slot_fn() if self.dkv is not None else None
        self._extract_slot_fn = self._build_extract_slot_fn()
        self._restore_slot_fn = self._build_restore_slot_fn()
        self._extract_dkv_slot_fn = self._build_extract_dkv_slot_fn() if self.dkv is not None else None
        self._restore_dkv_slot_fn = self._build_restore_dkv_slot_fn() if self.dkv is not None else None
        self._fused_extract_boundary_fn = build_extract_slot_boundary_tuple_fn(self.mesh)
        self._async_snapshotter: AsyncBoundarySnapshotter | None = (
            AsyncBoundarySnapshotter(
                self.prefix_cache,
                mesh=self.mesh,
                extract_fn=self._fused_extract_boundary_fn,
            )
            if (self.prefix_cache is not None and async_prefix_snapshots)
            else None
        )

        # Live telemetry
        self.total_prefill_tokens = 0
        self.total_decode_tokens = 0
        self.dspark_steps = 0
        self.dspark_accepted_total = 0

        m_stats = self.devices[0].memory_stats() or {}
        m_gib = m_stats.get("bytes_in_use", 0) / 1024**3
        m_lim = m_stats.get("bytes_limit", 0) / 1024**3
        print(
            f"[live_v3] Initialized {self.num_chips}-chip TPU engine ({self.num_layers}L, max_ctx={self.max_context:,}, "
            f"max_slots={self.max_slots}, global_pages={self.global_kv_pages}, "
            f"dspark={dspark_weights is not None}, prefix_cache={self.prefix_cache is not None}, "
            f"ici_wire={self.ici_wire_mode}, chip0_HBM={m_gib:.2f}/{m_lim:.2f} GiB)",
            flush=True,
        )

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
            dkv = DSparkSlotKVStateV3(
                k_ctx_swa=dkv.k_ctx_swa,
                v_ctx_swa=dkv.v_ctx_swa,
                ctx_pos_swa=dkv.ctx_pos_swa.at[slot_id].set(jnp.int32(-1)),
                k_ctx_glob=dkv.k_ctx_glob,
                v_ctx_glob=dkv.v_ctx_glob,
                ctx_pos_glob=dkv.ctx_pos_glob.at[slot_id].set(jnp.int32(-1)),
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
                d.k_ctx_glob[slot_id],
                d.v_ctx_glob[slot_id],
                d.ctx_pos_glob[slot_id],
                d.last_f_rnn[slot_id],
            )
            return jax.tree.map(lambda a: a[None, ...], out)

        return jax.jit(
            jax.shard_map(_body, mesh=self.mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False)
        )

    def _build_restore_dkv_slot_fn(self):
        def _body(dkv, slot_id, snap):
            d = jax.tree.map(lambda a: a[0], dkv)
            k_swa, v_swa, p_swa, k_glob, v_glob, p_glob, f_rnn = jax.tree.map(lambda a: a[0], snap)
            out = DSparkSlotKVStateV3(
                k_ctx_swa=d.k_ctx_swa.at[:, slot_id].set(k_swa),
                v_ctx_swa=d.v_ctx_swa.at[:, slot_id].set(v_swa),
                ctx_pos_swa=d.ctx_pos_swa.at[slot_id].set(p_swa),
                k_ctx_glob=d.k_ctx_glob.at[slot_id].set(k_glob),
                v_ctx_glob=d.v_ctx_glob.at[slot_id].set(v_glob),
                ctx_pos_glob=d.ctx_pos_glob.at[slot_id].set(p_glob),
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

    def _put_sharded_np_tree(self, tree: Any) -> Any:
        def _put(arr: np.ndarray) -> jax.Array:
            shards = [jax.device_put(arr[i : i + 1], d) for i, d in enumerate(self.devices)]
            return jax.make_array_from_single_device_arrays(arr.shape, self.sharding_tp, shards)

        return jax.tree.map(_put, tree)

    def _capture_slot_boundary(self, slot_id: int, boundary_tokens: int) -> BoundarySnapshot:
        """Capture detached host-RAM snapshot via 1 fused JIT slice + async D2H + 1 `device_get`."""
        return capture_slot_boundary_batched(
            self.slots,
            self.dkv,
            slot_id,
            boundary_tokens,
            extract_fn=self._fused_extract_boundary_fn,
        )

    def flush_prefix_snapshots(self, timeout: float | None = None) -> None:
        """Wait for any in-flight async `BoundarySnapshot` D2H copies to attach to `prefix_cache`."""
        if self._async_snapshotter is not None:
            self._async_snapshotter.flush(timeout=timeout)

    def clear_idle_prefix_cache(self) -> list[int]:
        """Clear all cached prefix pages + snapshots when no sessions are active and recycle pages."""
        if self.sessions:
            raise RuntimeError("Cannot clear prefix cache while sessions are active")
        if self._async_snapshotter is not None:
            self._async_snapshotter.flush()
        if self.prefix_cache is None:
            return []
        freed = self.prefix_cache.clear()
        if freed:
            self._free_pages.extend(freed)
        return freed

    def _restore_slot_boundary(self, slot_id: int, snapshot: BoundarySnapshot) -> None:
        """Restore a host-RAM `BoundarySnapshot` back into TPU slot `slot_id` (zero ICI traffic)."""
        swa_dev = self._put_sharded_np_tree(snapshot.swa_state)
        conv_dev = self._put_sharded_np_tree(snapshot.conv_state)
        self.slots = self._restore_slot_fn(self.slots, jnp.int32(slot_id), swa_dev, conv_dev)
        if (
            self.dkv is not None
            and self._restore_dkv_slot_fn is not None
            and snapshot.dspark_state is not None
        ):
            dkv_dev = self._put_sharded_np_tree(snapshot.dspark_state)
            self.dkv = self._restore_dkv_slot_fn(self.dkv, jnp.int32(slot_id), dkv_dev)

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
    ) -> Callable:
        key: tuple[Any, ...] = (
            (is_prefill, batch_size, q_len, page_bucket, logits_mode)
            if use_padded_prefill
            else (is_prefill, batch_size, q_len, page_bucket, logits_mode, "unpadded")
        )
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
                compute_taps=(self.dkv is not None),
                use_padded_prefill=use_padded_prefill,
                ici_wire_mode=self.ici_wire_mode,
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
        if key not in self._plain_decode_fns:
            max_tiles = choose_moe_max_tiles(batch_size, NUM_EXPERTS_PER_TOK, self.experts_per_chip)
            has_dspark = (
                self.dspark_weights is not None
                and self.dkv is not None
                and self._dspark_arrs is not None
            )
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
                global_num_splits=min(16, max(1, page_bucket)),
                has_dspark=has_dspark,
                dspark_rope_freq_base=(
                    self.dspark_weights.rope_freq_base if self.dspark_weights is not None else 1_000_000.0
                ),
                stochastic_mode=stochastic_mode,
                enable_shared_prefix=enable_shared_prefix,
                ici_wire_mode=self.ici_wire_mode,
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
        key: tuple[Any, ...] = (
            (batch_size, page_bucket, stochastic_mode, enable_adaptive_verify, enable_shared_prefix)
            if (enable_adaptive_verify or enable_shared_prefix)
            else (batch_size, page_bucket, stochastic_mode)
        )
        if key not in self._fused_dspark_fns:
            assert self.dspark_weights is not None
            n_tok = batch_size * 8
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
                global_num_splits=min(16, max(1, page_bucket)),
                stochastic_mode=stochastic_mode,
                enable_adaptive_verify=enable_adaptive_verify,
                enable_shared_prefix=enable_shared_prefix,
                ici_wire_mode=self.ici_wire_mode,
            )
        return self._fused_dspark_fns[key]

    @property
    def free_slot_count(self) -> int:
        return len(self._free_slots)

    @property
    def free_page_count(self) -> int:
        evictable = self.prefix_cache.evictable_page_count if self.prefix_cache is not None else 0
        return len(self._free_pages) + evictable

    def prefix_cache_stats(self) -> dict[str, Any]:
        if self.prefix_cache is None:
            return {"enabled": False}
        if self._async_snapshotter is not None and self._async_snapshotter.pending_count > 0:
            self._async_snapshotter.flush()
        out = dict(self.prefix_cache.stats())
        out["enabled"] = True
        if self._async_snapshotter is not None:
            out["async_snapshotter"] = self._async_snapshotter.stats()
        return out

    def open_session(self, session_id: str) -> LiveSession:
        if session_id in self.sessions:
            self.close_session(session_id)
        if not self._free_slots:
            raise RuntimeError(f"All {self.max_slots} session slots are occupied")
        slot_id = self._free_slots.pop()
        self.slots = self._reset_slot_fn(self.slots, jnp.int32(slot_id))
        if self.dkv is not None and self._reset_dkv_slot_fn is not None:
            self.dkv = self._reset_dkv_slot_fn(self.dkv, jnp.int32(slot_id))
        sess = LiveSession(session_id=session_id, slot_id=slot_id)
        self.sessions[session_id] = sess
        if len(self.sessions) > self.peak_resident:
            self.peak_resident = len(self.sessions)
        return sess

    def close_session(self, session_id: str) -> None:
        sess = self.sessions.pop(session_id, None)
        if sess is None:
            return
        n_cached = len(sess.cached_page_hashes)
        if n_cached > 0 and self.prefix_cache is not None:
            self.prefix_cache.release_pages(sess.cached_page_hashes)
        # Only return uncached private pages (`page_table[n_cached:]`) to `_free_pages`;
        # cached prefix pages remain owned by `self.prefix_cache` until LRU eviction!
        self._free_pages.extend(sess.page_table[n_cached:])
        self._free_slots.append(sess.slot_id)

    def _ensure_pages(self, sess: LiveSession, total_tokens: int) -> None:
        if total_tokens > self.max_context:
            raise ValueError(f"Sequence length {total_tokens} exceeds max_context={self.max_context}")
        need = (total_tokens + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        if need > self.max_pages_per_seq:
            raise ValueError(f"Required pages {need} exceeds max_pages_per_seq={self.max_pages_per_seq}")
        while len(sess.page_table) < need:
            if not self._free_pages and self.prefix_cache is not None:
                reclaimed = self.prefix_cache.evict_pages(need - len(sess.page_table))
                if reclaimed:
                    self._free_pages.extend(reclaimed)
            if not self._free_pages:
                raise RuntimeError("Global KV page pool exhausted!")
            sess.page_table.append(self._free_pages.pop())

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
    ):
        bsz, q_len = tok_ids.shape
        page_bucket = int(block_tables.shape[1])
        use_padded = (valid_tok_mask is not None) and (n_valid_tokens is not None)
        fn = self._get_fwd_fn(
            is_prefill,
            bsz,
            q_len,
            page_bucket,
            logits_mode,
            use_padded_prefill=use_padded,
        )
        w = self.weights
        args: tuple[Any, ...] = (
            w.token_embd, w.token_embd_norm, w.output_res_query, w.output_norm,
            w.lm_head_i8, w.lm_head_sc,
            w.swa, w.glob, w.moe,
            self.gkv, self.slots,
            jnp.asarray(tok_ids, dtype=jnp.int32),
            jnp.asarray(q_positions, dtype=jnp.int32),
            jnp.asarray(slot_ids, dtype=jnp.int32),
            jnp.asarray(valid_batch, dtype=jnp.bool_),
            jnp.asarray(block_tables, dtype=jnp.int32),
            jnp.asarray(seq_lens, dtype=jnp.int32),
            jnp.asarray(write_phys, dtype=jnp.int32),
            jnp.asarray(write_offs, dtype=jnp.int32),
        )
        if use_padded:
            assert valid_tok_mask is not None and n_valid_tokens is not None
            args = args + (
                jnp.asarray(valid_tok_mask, dtype=jnp.bool_),
                jnp.asarray(n_valid_tokens, dtype=jnp.int32),
            )
        if logits_mode == "none":
            self.gkv, self.slots, greedy_ids, taps = fn(*args)
            return greedy_ids, None, None, taps, None
        self.gkv, self.slots, greedy_ids, top_vals, top_ids, taps = fn(*args)
        return greedy_ids, top_vals, top_ids, taps, None

    def begin_prefill(self, session_id: str, prompt_tokens: list[int]) -> LiveSession:
        """Open a session, reuse any cached 1024-tok prefix pages + boundary snapshot, and allocate suffix pages."""
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if len(prompt_tokens) > self.max_context:
            raise ValueError(f"Prompt length {len(prompt_tokens)} exceeds max_context={self.max_context}")
        sess = self.open_session(session_id)
        try:
            if self.prefix_cache is not None:
                match = (
                    self._async_snapshotter.match_prefix(prompt_tokens)
                    if self._async_snapshotter is not None
                    else self.prefix_cache.match_prefix(prompt_tokens)
                )
                plan = plan_prefix_replay_and_snapshot_targets(
                    self.prefix_cache,
                    prompt_tokens,
                    page_size=BLOCKSPEC_PAGE_SIZE,
                )
                sess.snapshot_target_pages = plan.snapshot_target_pages
                sess.precomputed_page_hashes = tuple(plan.page_hashes)
                if match.matched_pages > 0 and match.snapshot is not None:
                    sess.page_table = list(match.phys_pages)
                    sess.cached_page_hashes = list(match.page_hashes)
                    self._restore_slot_boundary(sess.slot_id, match.snapshot)
                    sess.prefill_pos = match.matched_tokens
                    sess.dspark_pos = match.matched_tokens
            self._ensure_pages(sess, len(prompt_tokens))
        except Exception:
            self.close_session(session_id)
            raise
        sess.prefill_tokens = list(prompt_tokens)
        return sess

    def prefill_one_chunk(
        self,
        session_id: str,
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> tuple[int, int | None]:
        """Run ONE padded prefill chunk (`16..2048` tokens; tails complete in 1 pass!).

        Returns `(chunk_tokens, first_generated_token_or_None)`. When `first_token` is not `None`,
        prefill is complete and `sess.token_ids` holds the full prompt.
        """
        sess = self.sessions[session_id]
        total = len(sess.prefill_tokens)
        pos = sess.prefill_pos
        if pos >= total:
            raise RuntimeError(f"Session {session_id!r} has no remaining prefill tokens")

        step_buckets = self.PREFILL_CHUNKS
        if (
            self.prefix_cache is not None
            and (pos % BLOCKSPEC_PAGE_SIZE == 0)
            and (((pos // BLOCKSPEC_PAGE_SIZE) + 1) in sess.snapshot_target_pages)
            and (pos + BLOCKSPEC_PAGE_SIZE < total)
        ):
            # Land directly on the intermediate branch-point page boundary so its snapshot is captured!
            le_page = tuple(b for b in step_buckets if b <= BLOCKSPEC_PAGE_SIZE)
            if le_page:
                step_buckets = le_page

        n_valid, padded_chunk = plan_next_prefill_chunk(
            pos,
            total,
            page_size=BLOCKSPEC_PAGE_SIZE,
            buckets=step_buckets,
            align_to_page_boundary=(self.prefix_cache is not None),
        )
        batch = build_padded_prefill_batch(
            sess.prefill_tokens,
            pos,
            n_valid,
            padded_chunk,
            sess.page_table,
            page_size=BLOCKSPEC_PAGE_SIZE,
        )
        processed_pages = (pos + n_valid + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        pb = self._choose_page_bucket([sess], override_pages=processed_pages)
        bt = self._build_bt_array([sess], pb, limit_pages=processed_pages)
        logits_mode = "last" if (pos + n_valid == total) else "none"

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
            logits_mode=logits_mode,
            valid_tok_mask=batch.valid_tok_mask,
            n_valid_tokens=batch.n_valid_arr,
        )
        # Commit taps to DSpark KV cache using `batch.valid_tok_mask` (excludes padded tail slots!):
        # - When prefix caching is enabled, commit every chunk so any `k * 1024` boundary snapshot
        #   holds bit-exact DSpark KV + `last_f_rnn` state.
        # - Otherwise commit only the 512-token sink prefix + trailing `dspark_ctx_len` window.
        need_dspark_commit = (
            (self.prefix_cache is not None)
            or (self.dspark_ctx_len > DSPARK_SINK_LEN and pos < DSPARK_SINK_LEN)
            or (pos + n_valid > total - self.dspark_ctx_len)
        )
        if (
            self.dkv is not None
            and self._dspark_commit_fn is not None
            and self._dspark_arrs is not None
            and need_dspark_commit
        ):
            self.dkv = self._dspark_commit_fn(
                self._dspark_arrs,
                self.dkv,
                taps,
                jnp.asarray(batch.q_positions, dtype=jnp.int32),
                jnp.asarray([sess.slot_id], dtype=jnp.int32),
                jnp.asarray(batch.valid_tok_mask, dtype=jnp.bool_),
            )
            sess.dspark_pos = pos + n_valid

        pos += n_valid
        sess.prefill_pos = pos
        self.total_prefill_tokens += n_valid

        # Register newly completed full 1024-token pages (`1` or `2` pages when `n_valid == 2048`):
        # branch-point policy (`<= 2` snapshots/prompt) + non-blocking async D2H DMA!
        if self.prefix_cache is not None and (pos % BLOCKSPEC_PAGE_SIZE == 0):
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
                if want_snap and self._async_snapshotter is not None:
                    pending = self._async_snapshotter.submit_boundary_snapshot(
                        page_hash,
                        self.slots,
                        self.dkv,
                        sess.slot_id,
                        end_pos,
                        parent_hash=parent_hash,
                        phys_page=old_phys,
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
                sess.cached_page_hashes.append(page_hash)

        if pos < total:
            return n_valid, None

        last_greedy = int(np.asarray(greedy)[0, -1])
        last_tv = np.asarray(tv)[0, -1]
        last_ti = np.asarray(ti)[0, -1]
        sess.token_ids = sess.prefill_tokens
        sess.prefill_tokens = []
        first_tok = self._sample_from_topk(last_tv, last_ti, last_greedy, temperature=temperature, top_p=top_p)
        return n_valid, first_tok

    def warmup_shapes(
        self,
        *,
        prefill_chunks: tuple[int, ...] = PADDED_PREFILL_BUCKETS,
        decode_batches: tuple[int, ...] = (1, 8, 16, 24),
        include_stochastic: bool = True,
        include_greedy: bool = True,
    ) -> None:
        """Pre-compile hot prefill & decode XLA/Mosaic executables before serving live traffic."""
        t0 = time.perf_counter()
        pb = min(self.PAGE_BUCKETS[0], self.max_pages_per_seq)
        dummy_bt = np.zeros((1, pb), dtype=np.int32)
        dummy_sids = np.zeros((1,), dtype=np.int32)
        dummy_valid = np.zeros((1,), dtype=np.bool_)
        for q in prefill_chunks:
            if q > self.max_context:
                continue
            l_modes = ("none", "last") if q >= BLOCKSPEC_PAGE_SIZE else ("last",)
            for l_mode in l_modes:
                self._run_forward_raw(
                    is_prefill=(q > 1),
                    tok_ids=np.zeros((1, q), dtype=np.int32),
                    q_positions=np.arange(q, dtype=np.int32)[None, :],
                    slot_ids=dummy_sids,
                    valid_batch=dummy_valid,
                    block_tables=dummy_bt,
                    seq_lens=np.full((1,), q, dtype=np.int32),
                    write_phys=np.zeros((1, q), dtype=np.int32),
                    write_offs=np.arange(q, dtype=np.int32)[None, :] % BLOCKSPEC_PAGE_SIZE,
                    logits_mode=l_mode,
                    valid_tok_mask=np.zeros((1, q), dtype=np.bool_),
                    n_valid_tokens=np.ones((1,), dtype=np.int32),
                )

        w = self.weights
        has_dspark = (
            self.dspark_weights is not None
            and self.dkv is not None
            and self._dspark_arrs is not None
        )
        for b in decode_batches:
            if b > self.max_slots:
                continue
            bt_b = np.zeros((b, pb), dtype=np.int32)
            sids_b = np.zeros((b,), dtype=np.int32)
            valid_b = np.zeros((b,), dtype=np.bool_)
            # Warm single-dispatch plain Q=1 for B=1 (fallback path)
            if b == 1:
                p_common = [
                    w.token_embd, w.token_embd_norm, w.output_res_query, w.output_norm,
                    w.lm_head_i8, w.lm_head_sc,
                    w.swa, w.glob, w.moe,
                ]
                p_rt = [
                    jnp.zeros((b, 1), dtype=jnp.int32),
                    jnp.zeros((b, 1), dtype=jnp.int32),
                    jnp.asarray(sids_b),
                    jnp.asarray(valid_b),
                    jnp.asarray(bt_b),
                    jnp.ones((b,), dtype=jnp.int32),
                    jnp.zeros((b, 1), dtype=jnp.int32),
                    jnp.zeros((b, 1), dtype=jnp.int32),
                ]
                if include_stochastic:
                    fn_ps = self._get_plain_decode_fn(b, pb, stochastic_mode="full_vocab")
                    s_tail = [jnp.ones((b,), dtype=jnp.float32), jnp.ones((b,), dtype=jnp.float32), jnp.uint32(0)]
                    if has_dspark:
                        self.gkv, self.slots, self.dkv, _ = fn_ps(
                            *p_common, self.gkv, self.slots, self._dspark_arrs, self.dkv, *p_rt, *s_tail
                        )
                    else:
                        self.gkv, self.slots, _ = fn_ps(*p_common, self.gkv, self.slots, *p_rt, *s_tail)
                if include_greedy:
                    fn_pg = self._get_plain_decode_fn(b, pb, stochastic_mode="greedy")
                    if has_dspark:
                        self.gkv, self.slots, self.dkv, _ = fn_pg(
                            *p_common, self.gkv, self.slots, self._dspark_arrs, self.dkv, *p_rt
                        )
                    else:
                        self.gkv, self.slots, _ = fn_pg(*p_common, self.gkv, self.slots, *p_rt)
            if has_dspark:
                anc = jnp.zeros((b,), dtype=jnp.int32)
                apos = jnp.zeros((b,), dtype=jnp.int32)
                wp8 = jnp.zeros((b, 8), dtype=jnp.int32)
                wo8 = jnp.zeros((b, 8), dtype=jnp.int32)
                use_adaptive = (b >= 4) if self.enable_adaptive_verify is None else bool(self.enable_adaptive_verify)
                opt_warm: list[Any] = []
                if use_adaptive:
                    opt_warm.append(jnp.float32(self.adaptive_min_survival))
                if include_stochastic:
                    # Warm zero-top_k full_vocab Leviathan DSpark (official default: T=1.0, top_p=1.0)
                    fn_s = self._get_fused_dspark_fn(
                        b, pb, stochastic_mode="full_vocab", enable_adaptive_verify=use_adaptive
                    )
                    self.gkv, self.slots, self.dkv, _, _ = fn_s(
                        w.token_embd, w.token_embd_norm, w.output_res_query, w.output_norm,
                        w.lm_head_i8, w.lm_head_sc,
                        w.swa, w.glob, w.moe,
                        self.gkv, self.slots, self._dspark_arrs, self.dkv,
                        anc, apos, jnp.asarray(sids_b), jnp.asarray(valid_b),
                        jnp.asarray(bt_b), wp8, wo8,
                        jnp.ones((b,), dtype=jnp.float32),
                        jnp.ones((b,), dtype=jnp.float32),
                        jnp.uint32(0),
                        *opt_warm,
                    )
                if include_greedy:
                    fn_g = self._get_fused_dspark_fn(
                        b, pb, stochastic_mode="greedy", enable_adaptive_verify=use_adaptive
                    )
                    self.gkv, self.slots, self.dkv, _, _ = fn_g(
                        w.token_embd, w.token_embd_norm, w.output_res_query, w.output_norm,
                        w.lm_head_i8, w.lm_head_sc,
                        w.swa, w.glob, w.moe,
                        self.gkv, self.slots, self._dspark_arrs, self.dkv,
                        anc, apos, jnp.asarray(sids_b), jnp.asarray(valid_b),
                        jnp.asarray(bt_b), wp8, wo8,
                        *opt_warm,
                    )
        print(
            f"[live_v3] Warmed shapes in {time.perf_counter() - t0:.1f}s "
            f"(prefill={prefill_chunks}, decode_B={decode_batches}, "
            f"stochastic={include_stochastic}, greedy={include_greedy})",
            flush=True,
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

    def decode_step_plain(
        self,
        session_ids: list[str],
        input_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
    ) -> list[int]:
        """Single-dispatch batched 1-token decode across `B` sessions (fused DSpark commit + on-device sampling)."""
        n_act = len(session_ids)
        b_pad = next((b for b in self.BATCH_BUCKETS if b >= n_act), ((n_act + 7) // 8) * 8)
        temps = list(temperatures) if temperatures is not None else [0.0] * n_act
        tps = list(top_ps) if top_ps is not None else [top_p] * n_act

        active_sess = [self.sessions[sid] for sid in session_ids]
        sess_list: list[LiveSession | None] = list(active_sess) + [None] * (b_pad - n_act)
        toks = np.zeros((b_pad, 1), dtype=np.int32)
        qpos = np.zeros((b_pad, 1), dtype=np.int32)
        sids = np.zeros((b_pad,), dtype=np.int32)
        valid = np.zeros((b_pad,), dtype=np.bool_)
        sl = np.ones((b_pad,), dtype=np.int32)
        wp = np.zeros((b_pad, 1), dtype=np.int32)
        wo = np.zeros((b_pad, 1), dtype=np.int32)

        for i in range(n_act):
            s = active_sess[i]
            p = len(s.token_ids)
            self._ensure_pages(s, p + 1)
            toks[i, 0] = int(input_tokens[i])
            qpos[i, 0] = p
            sids[i] = s.slot_id
            valid[i] = True
            sl[i] = p + 1
            wp[i, 0] = s.page_table[p // BLOCKSPEC_PAGE_SIZE]
            wo[i, 0] = p % BLOCKSPEC_PAGE_SIZE

        pb = self._choose_page_bucket(sess_list)
        bt = self._build_bt_array(sess_list, pb)
        shared_p = self._compute_shared_far_pages(active_sess)
        use_shared_prefix = shared_p > 0
        if use_shared_prefix and b_pad > n_act:
            pad_pos = (shared_p + 1) * BLOCKSPEC_PAGE_SIZE
            for i in range(n_act, b_pad):
                bt[i, :shared_p] = bt[0, :shared_p]
                qpos[i, 0] = pad_pos
                sl[i] = pad_pos + 1

        if not any(t > 1e-5 for t in temps):
            stochastic_mode = "greedy"
        elif all(tp >= 1.0 - 1e-6 for tp, t in zip(tps, temps) if t > 1e-5):
            stochastic_mode = "full_vocab"
        else:
            stochastic_mode = "top_p"

        has_dspark = (
            self.dspark_weights is not None
            and self.dkv is not None
            and self._dspark_arrs is not None
        )
        fn = self._get_plain_decode_fn(
            b_pad,
            pb,
            stochastic_mode=stochastic_mode,
            enable_shared_prefix=use_shared_prefix,
        )
        w = self.weights
        args: list[Any] = [
            w.token_embd, w.token_embd_norm, w.output_res_query, w.output_norm,
            w.lm_head_i8, w.lm_head_sc,
            w.swa, w.glob, w.moe,
            self.gkv, self.slots,
        ]
        if has_dspark:
            args.extend([self._dspark_arrs, self.dkv])
        args.extend([
            jnp.asarray(toks, dtype=jnp.int32),
            jnp.asarray(qpos, dtype=jnp.int32),
            jnp.asarray(sids, dtype=jnp.int32),
            jnp.asarray(valid, dtype=jnp.bool_),
            jnp.asarray(bt, dtype=jnp.int32),
            jnp.asarray(sl, dtype=jnp.int32),
            jnp.asarray(wp, dtype=jnp.int32),
            jnp.asarray(wo, dtype=jnp.int32),
        ])
        if stochastic_mode != "greedy":
            temps_arr = np.zeros((b_pad,), dtype=np.float32)
            tps_arr = np.ones((b_pad,), dtype=np.float32)
            for i in range(n_act):
                temps_arr[i] = float(temps[i])
                tps_arr[i] = float(tps[i])
            rng_seed = int(self._rng.integers(0, 2**31 - 1))
            args.extend([
                jnp.asarray(temps_arr, dtype=jnp.float32),
                jnp.asarray(tps_arr, dtype=jnp.float32),
                jnp.uint32(rng_seed),
            ])
        if use_shared_prefix:
            args.append(jnp.int32(shared_p))

        if has_dspark:
            self.gkv, self.slots, self.dkv, next_tokens = fn(*args)
        else:
            self.gkv, self.slots, next_tokens = fn(*args)

        # Single tiny host sync: (b_pad,) int32 (4 bytes at B=1!)
        next_np = np.asarray(next_tokens)
        out_tokens: list[int] = []
        for i in range(n_act):
            s = active_sess[i]
            s.token_ids.append(int(input_tokens[i]))
            if has_dspark:
                s.dspark_pos = len(s.token_ids)
            out_tokens.append(int(next_np[i]))
        self.total_decode_tokens += n_act
        return out_tokens

    def decode_step_dspark(
        self,
        session_ids: list[str],
        anchor_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
    ) -> list[list[int]]:
        """Fused single-call Tuned DSpark Speculative Decode (`draft 7 -> verify 8 -> accept -> scatter -> commit`).

        Returns for each session `i` a list of `1..8` newly emitted tokens (`[accepted_drafts..., bonus_token]`),
        where the last token in the list becomes the next step's `anchor_token`!
        - When all `temperatures <= 1e-5` (or `temperatures is None`), runs the zero-overhead greedy fast path.
        - When any `temperature > 1e-5` and all stochastic rows have `top_p >= 1.0 - 1e-6`, runs the
          zero-`top_k` full-vocab distributed Gumbel-max Leviathan path (`stochastic_mode="full_vocab"`).
        - Otherwise runs exact on-device top-256 nucleus (`top_p`) Leviathan verification (`stochastic_mode="top_p"`).
        Sessions within 7 tokens of `max_context` automatically fall back to `decode_step_plain`.
        """
        n_total = len(session_ids)
        temps = list(temperatures) if temperatures is not None else [0.0] * n_total
        tps = list(top_ps) if top_ps is not None else [top_p] * n_total

        if self.dspark_weights is None or self.dkv is None or self._dspark_arrs is None:
            return [
                [t]
                for t in self.decode_step_plain(
                    session_ids, anchor_tokens, temperatures=temps, top_ps=tps, top_p=top_p
                )
            ]

        # Guard against context-limit overrun: any session with `< 8` tokens of headroom falls back to plain Q=1!
        spec_indices: list[int] = []
        plain_indices: list[int] = []
        for idx, sid in enumerate(session_ids):
            s = self.sessions[sid]
            if len(s.token_ids) + 8 <= self.max_context:
                spec_indices.append(idx)
            else:
                plain_indices.append(idx)

        results: list[list[int]] = [[] for _ in session_ids]
        if plain_indices:
            p_sids = [session_ids[i] for i in plain_indices]
            p_toks = [anchor_tokens[i] for i in plain_indices]
            p_temps = [temps[i] for i in plain_indices]
            p_tps = [tps[i] for i in plain_indices]
            p_out = self.decode_step_plain(p_sids, p_toks, temperatures=p_temps, top_ps=p_tps, top_p=top_p)
            for idx, tok in zip(plain_indices, p_out):
                results[idx] = [tok]
        if not spec_indices:
            return results

        n_act = len(spec_indices)
        b_pad = next((b for b in self.BATCH_BUCKETS if b >= n_act), ((n_act + 7) // 8) * 8)
        active_sess = [self.sessions[session_ids[i]] for i in spec_indices]
        sess_list: list[LiveSession | None] = list(active_sess) + [None] * (b_pad - n_act)

        anc_arr = np.zeros((b_pad,), dtype=np.int32)
        anc_pos = np.zeros((b_pad,), dtype=np.int32)
        sids = np.zeros((b_pad,), dtype=np.int32)
        valid = np.zeros((b_pad,), dtype=np.bool_)
        wp8 = np.zeros((b_pad, 8), dtype=np.int32)
        wo8 = np.zeros((b_pad, 8), dtype=np.int32)

        for i, orig_idx in enumerate(spec_indices):
            s = active_sess[i]
            p0 = len(s.token_ids)
            self._ensure_pages(s, p0 + 8)
            anc_arr[i] = int(anchor_tokens[orig_idx])
            anc_pos[i] = p0
            sids[i] = s.slot_id
            valid[i] = True
            for j in range(8):
                pj = p0 + j
                wp8[i, j] = s.page_table[pj // BLOCKSPEC_PAGE_SIZE]
                wo8[i, j] = pj % BLOCKSPEC_PAGE_SIZE

        pb = self._choose_page_bucket(sess_list)
        bt = self._build_bt_array(sess_list, pb)
        shared_p = self._compute_shared_far_pages(active_sess)
        use_shared_prefix = shared_p > 0
        if use_shared_prefix and b_pad > n_act:
            pad_pos = (shared_p + 1) * BLOCKSPEC_PAGE_SIZE
            for i in range(n_act, b_pad):
                bt[i, :shared_p] = bt[0, :shared_p]
                anc_pos[i] = pad_pos

        spec_temps = [temps[orig_idx] for orig_idx in spec_indices]
        spec_tps = [tps[orig_idx] for orig_idx in spec_indices]
        if not any(t > 1e-5 for t in spec_temps):
            stochastic_mode = "greedy"
        elif all(tp >= 1.0 - 1e-6 for tp, t in zip(spec_tps, spec_temps) if t > 1e-5):
            stochastic_mode = "full_vocab"
        else:
            stochastic_mode = "top_p"
        w = self.weights

        use_adaptive = (b_pad >= 4) if self.enable_adaptive_verify is None else bool(self.enable_adaptive_verify)
        opt_tail: list[Any] = []
        if use_adaptive:
            opt_tail.append(jnp.float32(self.adaptive_min_survival))
        if use_shared_prefix:
            opt_tail.append(jnp.int32(shared_p))

        if stochastic_mode == "greedy":
            fn = self._get_fused_dspark_fn(
                b_pad,
                pb,
                stochastic_mode="greedy",
                enable_adaptive_verify=use_adaptive,
                enable_shared_prefix=use_shared_prefix,
            )
            self.gkv, self.slots, self.dkv, emitted8, n_accepts = fn(
                w.token_embd, w.token_embd_norm, w.output_res_query, w.output_norm,
                w.lm_head_i8, w.lm_head_sc,
                w.swa, w.glob, w.moe,
                self.gkv, self.slots, self._dspark_arrs, self.dkv,
                jnp.asarray(anc_arr, dtype=jnp.int32),
                jnp.asarray(anc_pos, dtype=jnp.int32),
                jnp.asarray(sids, dtype=jnp.int32),
                jnp.asarray(valid, dtype=jnp.bool_),
                jnp.asarray(bt, dtype=jnp.int32),
                jnp.asarray(wp8, dtype=jnp.int32),
                jnp.asarray(wo8, dtype=jnp.int32),
                *opt_tail,
            )
        else:
            temps_arr = np.zeros((b_pad,), dtype=np.float32)
            tps_arr = np.ones((b_pad,), dtype=np.float32)
            for i, orig_idx in enumerate(spec_indices):
                temps_arr[i] = float(temps[orig_idx])
                tps_arr[i] = float(tps[orig_idx])
            rng_seed = int(self._rng.integers(0, 2**31 - 1))
            fn = self._get_fused_dspark_fn(
                b_pad,
                pb,
                stochastic_mode=stochastic_mode,
                enable_adaptive_verify=use_adaptive,
                enable_shared_prefix=use_shared_prefix,
            )
            self.gkv, self.slots, self.dkv, emitted8, n_accepts = fn(
                w.token_embd, w.token_embd_norm, w.output_res_query, w.output_norm,
                w.lm_head_i8, w.lm_head_sc,
                w.swa, w.glob, w.moe,
                self.gkv, self.slots, self._dspark_arrs, self.dkv,
                jnp.asarray(anc_arr, dtype=jnp.int32),
                jnp.asarray(anc_pos, dtype=jnp.int32),
                jnp.asarray(sids, dtype=jnp.int32),
                jnp.asarray(valid, dtype=jnp.bool_),
                jnp.asarray(bt, dtype=jnp.int32),
                jnp.asarray(wp8, dtype=jnp.int32),
                jnp.asarray(wo8, dtype=jnp.int32),
                jnp.asarray(temps_arr, dtype=jnp.float32),
                jnp.asarray(tps_arr, dtype=jnp.float32),
                jnp.uint32(rng_seed),
                *opt_tail,
            )

        # Single tiny host transfer: (b_pad, 8) + (b_pad,) int32 (36 bytes/request!)
        emitted8_np = np.asarray(emitted8)
        n_acc_np = np.asarray(n_accepts)

        for i, orig_idx in enumerate(spec_indices):
            s = active_sess[i]
            n_acc = int(n_acc_np[i])
            emitted = [int(x) for x in emitted8_np[i, :n_acc]]
            # Commit [anchor, accepted_drafts...] into session history; emitted[-1] is next step's anchor!
            s.token_ids.append(int(anchor_tokens[orig_idx]))
            if n_acc > 1:
                s.token_ids.extend(emitted[:-1])
            s.dspark_pos = len(s.token_ids)
            results[orig_idx] = emitted

            self.dspark_steps += 1
            self.dspark_accepted_total += n_acc
            self.total_decode_tokens += n_acc

        return results
