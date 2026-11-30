"""Pure-JAX references & helpers for 291K INT8 & FWHT-INT4 Spec-Verify (`q_group`) Attention.

Extends Inkling 2 Small's BF16 spec-verify (`rel_grouped_and_prefix_attention.py`),
291K+ INT8 Split-K & O(1) SWA ring (`splitk_int8_attention.py`), and Lever #4 FWHT-INT4 /
K8V4 adaptive decode (`kv_fwht_int4_attention.py`) to multi-token DSpark speculative
verification (`q_group in {2, 4, 8}`, e.g. 1 anchor + 7 drafts = 8 consecutive tokens/seq)
on 4-chip TPU `v5p-8` (`TP=4: 12 Q / 2 KV heads, gqa=6, D=128, d_rel=16, rel_extent=1024,
page_size=128`):

  1. Exact Near/Far Partition for Multi-Token Global Spec-Verify (ZERO overlap, ZERO gap):
       - Token `t in 0..q_group-1` of sequence `b` sits at `q_pos_t = base_pos[b] + t`
         (default `base_pos = seq_lens - q_group`, or explicit `q_starts`).
       - Shared cut point `near_start = max(0, base_pos - (REL_EXTENT - 1))`
         (`far_end = base_pos - REL_EXTENT = near_start - 1` when `base_pos >= 1024`):
           * Far Split-K pass covers `kv_pos in [0 .. far_end]` (identical key range for ALL
             `q_group` tokens; every key has `dist >= 1024` -> exact zero relative bias).
           * Global-Near pass covers `kv_pos in [near_start .. q_pos_t]` within at most 10
             pages (`SPEC_NUM_NEAR_PAGES = 10`). For `t > 0`, keys in
             `[near_start .. base_pos + t - 1024]` have `dist >= 1024` and receive exact `0.0`
             bias from the `1280`-col `prepare_rel_proj_spec_padded` roll table, while all
             `0 <= dist < 1024` keys receive exact relative bias.
           * SWA-Ring (`is_local=True`) masks each token `t` strictly to
             `0 <= q_pos_t - kv_pos < 1024` using an O(1) `SPEC_RING_PAGES = 10` ring buffer
             (`lp % ring_pages`), eliminating page-slot collisions across 128-token crossings
             even at `seq_len = 291,000+` (`27.03 MB/chip` across all 40 SWA layers at `B=1`).

  2. Pure-JAX FP32 References:
       - `rel_spec_verify_ring_int8_ref` (O(1) SWA ring + global-near INT8 spec-verify)
       - `rel_spec_verify_dense_int8_ref` (independent monolithic global INT8 ground truth)
       - `far_spec_verify_splitk_int8_ref`
       - `far_spec_verify_splitk_fwht_int4_ref`
       - `far_spec_verify_splitk_k8v4_ref`
       - `spec_verify_splitk_merge_gate_sink_ref`
       - `global_spec_verify_int8_ref`
       - `adaptive_spec_verify_near_int8_far_fwht_int4_ref`
       - `adaptive_spec_verify_near_int8_far_k8v4_ref`
       - `scatter_spec_swa_ring_kv_int8`

  3. `/maxkernel` Entry Points:
       - `computation`, `get_inputs` (default: Adaptive Near-INT8 / Far-FWHT-INT4 verify-8)
       - `global_int8_computation`, `get_global_int8_inputs`
       - `swa_ring_computation`, `get_swa_ring_inputs`
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.ref.kv_fwht_int4_attention import (
    INT4_BANDS,
    INT4_KV_BYTES_PER_HEAD_TOKEN,
    INT4_KV_COMPRESSION_RATIO,
    INT4_NIBBLES_PER_U32,
    INT4_PACKED_ROWS,
    INT4_SUBLANES,
    INT4_ZERO_OFFSET,
    K8V4_KV_BYTES_PER_HEAD_TOKEN,
    K8V4_KV_COMPRESSION_RATIO,
    evict_int8_page_to_fwht_int4,
    evict_v_int8_page_to_fwht_int4,
    fwht_rotate,
    gather_paged_kv_int4_for_seq,
    hadamard_matrix,
    hadamard_sign_matrix,
    quantize_pack_kv_int4,
    unpack_int4_nibbles_ref,
    unpack_kv_int4_ref,
)
from models.inkling2_small.ref.kv_int8_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_COMPRESSION_RATIO,
    dequantize_kv_int8,
    gather_paged_kv_int8_for_seq,
    quantize_kv_int8,
)
from models.inkling2_small.ref.rel_grouped_and_prefix_attention import (
    SPEC_NUM_NEAR_PAGES,
    SPEC_REL_PROJ_COLS,
    apply_spec_gate_sink,
    prepare_rel_proj_spec_padded,
)
from models.inkling2_small.ref.rel_paged_attention import PAGE_SIZE
from models.inkling2_small.ref.splitk_int8_attention import (
    ALLOWED_NUM_SPLITS_LONG_CTX,
    choose_num_splits_long_ctx,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)

# Minimum O(1) SWA ring buffer size for multi-token spec-verify (`q_group <= 128`):
# 10 pages (1,280 slots) prevents page-slot collision even when `q_group` straddles a
# 128-token boundary while covering the full 1,024-token sliding window.
SPEC_RING_PAGES = SPEC_NUM_NEAR_PAGES  # 10


def _resolve_base_positions(
    seq_lens: jax.Array,
    q_group: int,
    q_starts: jax.Array | None,
) -> jax.Array:
    if q_starts is None:
        return seq_lens.astype(jnp.int32) - jnp.int32(q_group)
    return q_starts.astype(jnp.int32)


# ===========================================================================
# 1. Multi-Token O(1) SWA Ring-Buffer INT8 Scatter
# ===========================================================================
def scatter_spec_swa_ring_kv_int8(
    k_cache_i8: jax.Array,        # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) int8
    k_scales: jax.Array,          # (num_pages, H_kv, PAGE_SIZE) float32
    v_cache_i8: jax.Array,        # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) int8
    v_scales: jax.Array,          # (num_pages, H_kv, PAGE_SIZE) float32
    k_new: jax.Array,             # (B, Q_GROUP, H_kv, HEAD_DIM) bf16/f32 OR int8 (with scales)
    v_new: jax.Array,             # matches k_new
    swa_block_tables: jax.Array,  # (B, ring_pages) int32, ring_pages >= 10
    base_positions: jax.Array,    # (B,) int32 starting logical position for token t=0
    *,
    k_new_scale: jax.Array | None = None,  # optional (B, Q_GROUP, H_kv) float32
    v_new_scale: jax.Array | None = None,  # optional (B, Q_GROUP, H_kv) float32
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Quantize (if needed) and scatter `Q_GROUP` consecutive tokens into an O(1) SWA ring cache.

    Handles `Q_GROUP` draft tokens straddling a 128-token page boundary cleanly by mapping each
    `(b, t)` at position `pos = base_positions[b] + t` to:
      - `ring_slot = (pos // PAGE_SIZE) % ring_pages`
      - `phys_page = swa_block_tables[b, ring_slot]`
      - `page_offset = pos % PAGE_SIZE`
    """
    if swa_block_tables.ndim != 2:
        raise ValueError(
            f"Expected 2D swa_block_tables (B, ring_pages), got {swa_block_tables.shape}"
        )
    ring_pages = swa_block_tables.shape[1]
    if ring_pages < SPEC_RING_PAGES:
        raise ValueError(
            f"Spec-verify SWA ring requires ring_pages >= {SPEC_RING_PAGES}, got {ring_pages}"
        )
    if (k_new_scale is None) != (v_new_scale is None):
        raise ValueError("Pass either both (k_new_scale, v_new_scale) or neither.")
    if k_new.ndim != 4 or v_new.shape != k_new.shape:
        raise ValueError(
            f"Expected 4D (B, Q_GROUP, H_kv, D) k_new/v_new, got {k_new.shape} / {v_new.shape}"
        )
    if k_new_scale is None:
        if k_new.dtype == jnp.int8 or v_new.dtype == jnp.int8:
            raise ValueError(
                "Received int8 k_new/v_new without k_new_scale/v_new_scale; "
                "pass scales explicitly or pass unquantized bf16/f32 K/V."
            )
        k_i8, k_sc, v_i8, v_sc = quantize_kv_int8(k_new, v_new)
    else:
        k_i8 = k_new.astype(jnp.int8)
        v_i8 = v_new.astype(jnp.int8)
        k_sc = k_new_scale.astype(jnp.float32)
        v_sc = v_new_scale.astype(jnp.float32)

    b_sz, q_group, h_kv, _ = k_i8.shape
    page_size = k_cache_i8.shape[2]
    t_offsets = jnp.arange(q_group, dtype=jnp.int32)
    positions = base_positions.astype(jnp.int32)[:, None] + t_offsets[None, :]  # (B, Q_GROUP)
    logical_pages = positions // page_size
    ring_slots = logical_pages % ring_pages
    page_offsets = positions % page_size

    batch_idx = jnp.arange(b_sz, dtype=jnp.int32)[:, None]
    phys_pages = swa_block_tables[batch_idx, ring_slots]  # (B, Q_GROUP)
    head_idx = jnp.arange(h_kv, dtype=jnp.int32)[None, None, :]  # (1, 1, H_kv)

    new_k_cache = k_cache_i8.at[
        phys_pages[:, :, None], head_idx, page_offsets[:, :, None], :
    ].set(k_i8)
    new_k_scales = k_scales.at[
        phys_pages[:, :, None], head_idx, page_offsets[:, :, None]
    ].set(k_sc)
    new_v_cache = v_cache_i8.at[
        phys_pages[:, :, None], head_idx, page_offsets[:, :, None], :
    ].set(v_i8)
    new_v_scales = v_scales.at[
        phys_pages[:, :, None], head_idx, page_offsets[:, :, None]
    ].set(v_sc)
    return new_k_cache, new_k_scales, new_v_cache, new_v_scales


# ===========================================================================
# 2. Near-Window & O(1) SWA-Ring INT8 Spec-Verify Reference
# ===========================================================================
def rel_spec_verify_ring_int8_ref(
    q: jax.Array,                     # (B, Q_GROUP, H_q, D) bf16
    r: jax.Array,                     # (B, Q_GROUP, H_q, d_rel) bf16
    rel_logits_proj: jax.Array,       # (d_rel, 1024) bf16
    k_cache_i8: jax.Array,            # (num_pages, H_kv, page_size, D) int8
    k_scales: jax.Array,              # (num_pages, H_kv, page_size) f32
    v_cache_i8: jax.Array,            # (num_pages, H_kv, page_size, D) int8
    v_scales: jax.Array,              # (num_pages, H_kv, page_size) f32
    block_tables: jax.Array,          # (B, ring_pages) or (B, max_pages) int32
    seq_lens: jax.Array,              # (B,) int32
    gate: jax.Array | None = None,    # (B, Q_GROUP, H_q, D) bf16 (required if apply_sink)
    sinks: jax.Array | None = None,   # (B, Q_GROUP, H_q) or (B, H_q) f32 (required if apply_sink)
    *,
    q_starts: jax.Array | None = None,
    ring_pages: int | None = None,
    is_local: bool | None = None,
    apply_sink: bool = True,
    scale: float | None = None,
):
    """Exact pure-JAX FP32 reference for near-window / O(1) SWA-ring INT8 `q_group` verify.

    Gathers ONLY the active 10-page near span `[last_page - 9 .. last_page]` (mapped modulo
    `ring_pages` when `ring_pages is not None`), so it executes in O(1) memory & compute even
    at `seq_len = 291,000+`.

    Masking modes (`effective_is_local = apply_sink if is_local is None else is_local`):
      - `effective_is_local=True` (SWA 1024): token `t` attends strictly to
        `0 <= q_pos_t - kv_pos < 1024`.
      - `effective_is_local=False` (global near): token `t` attends to
        `near_start <= kv_pos <= q_pos_t` where `near_start = max(0, base_pos - 1023)`,
        receiving exact relative bias for `dist < 1024` and `0.0` bias for `dist >= 1024`,
        pairing with `far_spec_verify_splitk_*` (`kv_pos < near_start`) with zero gap/overlap.
    """
    b_sz, q_group, h_q, d = q.shape
    h_kv = k_cache_i8.shape[1]
    page_size = k_cache_i8.shape[2]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale
    effective_is_local = apply_sink if is_local is None else is_local

    if ring_pages is not None:
        if ring_pages < SPEC_RING_PAGES:
            raise ValueError(
                f"ring_pages must be >= {SPEC_RING_PAGES} for spec-verify, got {ring_pages}"
            )
        if block_tables.shape[1] < ring_pages:
            raise ValueError(
                f"block_tables width {block_tables.shape[1]} < ring_pages={ring_pages}"
            )
    if apply_sink and (gate is None or sinks is None):
        raise ValueError("apply_sink=True requires both gate and sinks")
    if rel_logits_proj.shape != (D_REL, REL_EXTENT):
        raise ValueError(
            f"Expected raw rel_logits_proj shape {(D_REL, REL_EXTENT)}, "
            f"got {rel_logits_proj.shape}"
        )

    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts)
    p_offsets = jnp.arange(SPEC_NUM_NEAR_PAGES, dtype=jnp.int32)
    slot_offsets = jnp.arange(SPEC_NUM_NEAR_PAGES * page_size, dtype=jnp.int32)
    t_offsets = jnp.arange(q_group, dtype=jnp.int32)
    rel_proj_f32 = rel_logits_proj.astype(jnp.float32)

    outs = []
    lses = []
    for b in range(b_sz):
        base_pos = base_positions[b]
        q_pos_last = base_pos + jnp.int32(q_group - 1)
        last_page = q_pos_last // page_size
        first_page_base = last_page - jnp.int32(SPEC_NUM_NEAR_PAGES - 1)
        logical_pages = jnp.maximum(jnp.int32(0), first_page_base + p_offsets)
        if ring_pages is not None:
            phys_pages = block_tables[b, logical_pages % ring_pages]
        else:
            phys_pages = block_tables[b, logical_pages]

        k_seq, v_seq = gather_paged_kv_int8_for_seq(
            k_cache_i8, k_scales, v_cache_i8, v_scales, phys_pages
        )  # (1280, H_kv, D) f32

        kv_positions = first_page_base * page_size + slot_offsets  # (1280,) int32
        near_start = jnp.maximum(jnp.int32(0), base_pos - jnp.int32(REL_EXTENT - 1))
        q_pos = base_pos + t_offsets  # (Q_GROUP,) int32
        dist = q_pos[:, None] - kv_positions[None, :]  # (Q_GROUP, 1280)
        in_rel = (kv_positions[None, :] >= 0) & (dist >= 0) & (dist < REL_EXTENT)
        if effective_is_local:
            valid = in_rel
        else:
            valid = (kv_positions[None, :] >= near_start) & (dist >= 0)

        col_valid_any = jnp.any(valid, axis=0)  # (1280,) bool
        k_seq_safe = jnp.where(col_valid_any[:, None, None], k_seq, jnp.float32(0.0))
        v_seq_safe = jnp.where(col_valid_any[:, None, None], v_seq, jnp.float32(0.0))
        k_rep = jnp.repeat(k_seq_safe, gqa, axis=1)  # (1280, H_q, D)
        v_rep = jnp.repeat(v_seq_safe, gqa, axis=1)

        q_b = q[b].astype(jnp.float32)  # (Q_GROUP, H_q, D)
        r_b = r[b].astype(jnp.float32)  # (Q_GROUP, H_q, d_rel)
        logits = jnp.einsum("thd,shd->ths", q_b, k_rep) * sm_scale

        bias_table = jnp.einsum("thr,rd->thd", r_b, rel_proj_f32)  # (Q_GROUP, H_q, 1024)
        clamped = jnp.clip(dist, 0, REL_EXTENT - 1)
        gathered_bias = jnp.take_along_axis(bias_table, clamped[:, None, :], axis=-1)
        rel_bias = jnp.where(in_rel[:, None, :], gathered_bias, jnp.float32(0.0))
        logits = jnp.where(valid[:, None, :], logits + rel_bias, jnp.float32(-1e30))

        m = jnp.max(logits, axis=-1)  # (Q_GROUP, H_q)
        exp_l = jnp.where(valid[:, None, :], jnp.exp(logits - m[..., None]), jnp.float32(0.0))
        denom = jnp.sum(exp_l, axis=-1)
        lse = m + jnp.log(denom)
        probs = exp_l / denom[..., None]
        out_b = jnp.einsum("ths,shd->thd", probs, v_rep)

        outs.append(out_b)
        lses.append(lse)

    out_all = jnp.stack(outs, axis=0)
    lse_all = jnp.stack(lses, axis=0)
    if apply_sink:
        assert gate is not None and sinks is not None
        return apply_spec_gate_sink(out_all, gate, lse_all, sinks)
    return out_all, lse_all


def rel_spec_verify_dense_int8_ref(
    q: jax.Array,                     # (B, Q_GROUP, H_q, D) bf16
    r: jax.Array,                     # (B, Q_GROUP, H_q, d_rel) bf16
    rel_logits_proj: jax.Array,       # (d_rel, 1024) bf16
    k_cache_i8: jax.Array,            # (num_pages, H_kv, page_size, D) int8
    k_scales: jax.Array,              # (num_pages, H_kv, page_size) f32
    v_cache_i8: jax.Array,            # (num_pages, H_kv, page_size, D) int8
    v_scales: jax.Array,              # (num_pages, H_kv, page_size) f32
    block_tables: jax.Array,          # (B, max_pages) int32
    seq_lens: jax.Array,              # (B,) int32
    gate: jax.Array | None = None,    # (B, Q_GROUP, H_q, D) bf16
    sinks: jax.Array | None = None,   # (B, Q_GROUP, H_q) or (B, H_q) f32
    *,
    q_starts: jax.Array | None = None,
    is_local: bool = False,
    apply_sink: bool = True,
    scale: float | None = None,
):
    """Independent monolithic single-pass FP32 INT8 spec-verify reference (zero near/far split)."""
    b_sz, q_group, h_q, d = q.shape
    h_kv = k_cache_i8.shape[1]
    page_size = k_cache_i8.shape[2]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    if apply_sink and (gate is None or sinks is None):
        raise ValueError("apply_sink=True requires both gate and sinks")
    if rel_logits_proj.shape != (D_REL, REL_EXTENT):
        raise ValueError(
            f"Expected raw rel_logits_proj shape {(D_REL, REL_EXTENT)}, "
            f"got {rel_logits_proj.shape}"
        )

    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts)
    max_len = block_tables.shape[1] * page_size
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)
    t_offsets = jnp.arange(q_group, dtype=jnp.int32)
    rel_proj_f32 = rel_logits_proj.astype(jnp.float32)

    outs = []
    lses = []
    for b in range(b_sz):
        k_seq, v_seq = gather_paged_kv_int8_for_seq(
            k_cache_i8, k_scales, v_cache_i8, v_scales, block_tables[b]
        )
        base_pos = base_positions[b]
        q_pos = base_pos + t_offsets  # (Q_GROUP,)
        dist = q_pos[:, None] - kv_positions[None, :]  # (Q_GROUP, max_len)
        in_rel = (dist >= 0) & (dist < REL_EXTENT)
        if is_local:
            valid = in_rel
        else:
            valid = (kv_positions[None, :] >= 0) & (kv_positions[None, :] <= q_pos[:, None])

        col_valid_any = jnp.any(valid, axis=0)
        k_seq_safe = jnp.where(col_valid_any[:, None, None], k_seq, jnp.float32(0.0))
        v_seq_safe = jnp.where(col_valid_any[:, None, None], v_seq, jnp.float32(0.0))
        k_rep = jnp.repeat(k_seq_safe, gqa, axis=1)
        v_rep = jnp.repeat(v_seq_safe, gqa, axis=1)

        q_b = q[b].astype(jnp.float32)
        r_b = r[b].astype(jnp.float32)
        logits = jnp.einsum("thd,shd->ths", q_b, k_rep) * sm_scale

        bias_table = jnp.einsum("thr,rd->thd", r_b, rel_proj_f32)
        clamped = jnp.clip(dist, 0, REL_EXTENT - 1)
        gathered_bias = jnp.take_along_axis(bias_table, clamped[:, None, :], axis=-1)
        rel_bias = jnp.where(in_rel[:, None, :], gathered_bias, jnp.float32(0.0))
        logits = jnp.where(valid[:, None, :], logits + rel_bias, jnp.float32(-1e30))

        m = jnp.max(logits, axis=-1)
        exp_l = jnp.where(valid[:, None, :], jnp.exp(logits - m[..., None]), jnp.float32(0.0))
        denom = jnp.sum(exp_l, axis=-1)
        lse = m + jnp.log(denom)
        probs = exp_l / denom[..., None]
        out_b = jnp.einsum("ths,shd->thd", probs, v_rep)

        outs.append(out_b)
        lses.append(lse)

    out_all = jnp.stack(outs, axis=0)
    lse_all = jnp.stack(lses, axis=0)
    if apply_sink:
        assert gate is not None and sinks is not None
        return apply_spec_gate_sink(out_all, gate, lse_all, sinks)
    return out_all, lse_all


# ===========================================================================
# 3. Split-K Far `q_group` References (INT8, FWHT-INT4 `K4V4`, Mixed `K8V4`)
# ===========================================================================
def _splitk_spec_far_from_deq_seqs(
    q_b: jax.Array,          # (Q_GROUP, H_q, D) f32
    k_seq: jax.Array,        # (max_len, H_kv, D) f32 (invalid rows zeroed)
    v_seq: jax.Array,        # (max_len, H_kv, D) f32 (invalid rows zeroed)
    base_pos: jax.Array,     # scalar int32
    *,
    gqa: int,
    num_splits: int,
    sm_scale: float,
) -> tuple[jax.Array, jax.Array]:
    """Shared FP32 Split-K far-page reduction for one spec-verify sequence (`kv_pos < near_start`)."""
    max_len = k_seq.shape[0]
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)
    k_rep = jnp.repeat(k_seq, gqa, axis=1)  # (max_len, H_q, D)
    v_rep = jnp.repeat(v_seq, gqa, axis=1)
    logits_all = jnp.einsum("thd,shd->ths", q_b, k_rep) * sm_scale  # (Q_GROUP, H_q, max_len)

    far_end = base_pos - jnp.int32(REL_EXTENT)
    num_far_tokens = jnp.maximum(jnp.int32(0), base_pos - jnp.int32(REL_EXTENT - 1))
    num_far_pages = (num_far_tokens + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_far_pages + num_splits - 1) // num_splits

    split_outs = []
    split_lses = []
    for s in range(num_splits):
        p_start_raw = s * pages_per_split
        p_end = jnp.minimum(p_start_raw + pages_per_split, num_far_pages)
        p_start = jnp.minimum(p_start_raw, p_end)
        has_part = p_start < p_end

        tok_start = p_start * PAGE_SIZE
        tok_end_excl = jnp.minimum(p_end * PAGE_SIZE, far_end + 1)
        valid = has_part & (kv_positions >= tok_start) & (kv_positions < tok_end_excl)

        logits = jnp.where(valid[None, None, :], logits_all, jnp.float32(-1e30))
        m = jnp.max(logits, axis=-1)  # (Q_GROUP, H_q)
        exp_l = jnp.where(valid[None, None, :], jnp.exp(logits - m[..., None]), jnp.float32(0.0))
        denom = jnp.sum(exp_l, axis=-1)
        safe_denom = jnp.where(has_part, denom, jnp.float32(1.0))
        lse_s = jnp.where(has_part, m + jnp.log(safe_denom), jnp.float32(-jnp.inf))
        probs = jnp.where(has_part, exp_l / safe_denom[..., None], jnp.float32(0.0))
        out_s = jnp.einsum("ths,shd->thd", probs, v_rep)  # (Q_GROUP, H_q, D)

        split_outs.append(out_s)
        split_lses.append(lse_s)

    # (Q_GROUP, H_q, num_splits, D) and (Q_GROUP, H_q, num_splits)
    return jnp.stack(split_outs, axis=2), jnp.stack(split_lses, axis=2)


def far_spec_verify_splitk_int8_ref(
    q: jax.Array,               # (B, Q_GROUP, H_q, D) bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    q_starts: jax.Array | None = None,
    num_splits: int = 1,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact pure-JAX FP32 Split-K reference for INT8 spec-verify far pages (`kv_pos < near_start`).

    Returns `(out_parts (B, Q_GROUP, H_q, S, D) f32, lse_parts (B, Q_GROUP, H_q, S) f32)`.
    """
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")
    b_sz, q_group, h_q, d = q.shape
    h_kv = k_cache_i8.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts)
    max_len = block_tables.shape[1] * PAGE_SIZE
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)

    batch_outs = []
    batch_lses = []
    for b in range(b_sz):
        k_seq, v_seq = gather_paged_kv_int8_for_seq(
            k_cache_i8, k_scales, v_cache_i8, v_scales, block_tables[b]
        )
        far_end = base_positions[b] - jnp.int32(REL_EXTENT)
        valid_far = (kv_positions >= 0) & (kv_positions <= far_end)
        k_seq_safe = jnp.where(valid_far[:, None, None], k_seq, jnp.float32(0.0))
        v_seq_safe = jnp.where(valid_far[:, None, None], v_seq, jnp.float32(0.0))
        out_b, lse_b = _splitk_spec_far_from_deq_seqs(
            q[b].astype(jnp.float32),
            k_seq_safe,
            v_seq_safe,
            base_positions[b],
            gqa=gqa,
            num_splits=num_splits,
            sm_scale=sm_scale,
        )
        batch_outs.append(out_b)
        batch_lses.append(lse_b)

    return jnp.stack(batch_outs, axis=0), jnp.stack(batch_lses, axis=0)


def far_spec_verify_splitk_fwht_int4_ref(
    q: jax.Array,               # (B, Q_GROUP, H_q, D) bf16
    k_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    q_starts: jax.Array | None = None,
    num_splits: int = 1,
    rotate_k: bool = True,
    rotate_v: bool = True,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact pure-JAX FP32 Split-K reference for FWHT-INT4 spec-verify far pages."""
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")
    b_sz, q_group, h_q, d = q.shape
    h_kv = k_cache_i4.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts)
    max_len = block_tables.shape[1] * PAGE_SIZE
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)

    batch_outs = []
    batch_lses = []
    for b in range(b_sz):
        far_end = base_positions[b] - jnp.int32(REL_EXTENT)
        valid_far = (kv_positions >= 0) & (kv_positions <= far_end)
        k_seq, v_seq = gather_paged_kv_int4_for_seq(
            k_cache_i4,
            k_scales,
            v_cache_i4,
            v_scales,
            block_tables[b],
            rotate_k=rotate_k,
            rotate_v=rotate_v,
            valid_mask=valid_far,
        )
        out_b, lse_b = _splitk_spec_far_from_deq_seqs(
            q[b].astype(jnp.float32),
            k_seq,
            v_seq,
            base_positions[b],
            gqa=gqa,
            num_splits=num_splits,
            sm_scale=sm_scale,
        )
        batch_outs.append(out_b)
        batch_lses.append(lse_b)

    return jnp.stack(batch_outs, axis=0), jnp.stack(batch_lses, axis=0)


def far_spec_verify_splitk_k8v4_ref(
    q: jax.Array,               # (B, Q_GROUP, H_q, D) bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    q_starts: jax.Array | None = None,
    num_splits: int = 1,
    rotate_k: bool = False,
    rotate_v: bool = True,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact pure-JAX FP32 Split-K reference for Mixed INT8-K + FWHT-INT4-V spec-verify far."""
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")
    b_sz, q_group, h_q, d = q.shape
    h_kv = k_cache_i8.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts)
    max_len = block_tables.shape[1] * PAGE_SIZE
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)

    batch_outs = []
    batch_lses = []
    for b in range(b_sz):
        far_end = base_positions[b] - jnp.int32(REL_EXTENT)
        valid_far = (kv_positions >= 0) & (kv_positions <= far_end)
        vm = valid_far.reshape(block_tables.shape[1], 1, PAGE_SIZE)

        bt = block_tables[b]
        ks_blk = jnp.where(vm, k_scales[bt].astype(jnp.float32), jnp.float32(0.0))
        k_blk = k_cache_i8[bt].astype(jnp.float32) * ks_blk[..., None]
        if rotate_k:
            k_blk = fwht_rotate(k_blk, dtype=jnp.float32)
        k_seq = jnp.transpose(k_blk, (0, 2, 1, 3)).reshape(-1, h_kv, HEAD_DIM)

        v_nib = unpack_int4_nibbles_ref(v_cache_i4[bt]).astype(jnp.float32)
        vs_blk = jnp.where(vm, v_scales[bt].astype(jnp.float32), jnp.float32(0.0))
        v_blk = v_nib * vs_blk[..., None]
        if rotate_v:
            v_blk = fwht_rotate(v_blk, dtype=jnp.float32)
        v_seq = jnp.transpose(v_blk, (0, 2, 1, 3)).reshape(-1, h_kv, HEAD_DIM)

        out_b, lse_b = _splitk_spec_far_from_deq_seqs(
            q[b].astype(jnp.float32),
            k_seq,
            v_seq,
            base_positions[b],
            gqa=gqa,
            num_splits=num_splits,
            sm_scale=sm_scale,
        )
        batch_outs.append(out_b)
        batch_lses.append(lse_b)

    return jnp.stack(batch_outs, axis=0), jnp.stack(batch_lses, axis=0)


# ===========================================================================
# 4. Split-K Spec-Verify Merge + Gate Sink & End-to-End Global References
# ===========================================================================
def spec_verify_splitk_merge_gate_sink_ref(
    out_near: jax.Array,   # (B, Q_GROUP, H_q, D) f32
    lse_near: jax.Array,   # (B, Q_GROUP, H_q) f32
    out_parts: jax.Array,  # (B, Q_GROUP, H_q, S, D) f32
    lse_parts: jax.Array,  # (B, Q_GROUP, H_q, S) f32 (-inf on empty splits)
    gate: jax.Array,       # (B, Q_GROUP, H_q, D) bf16
    sinks: jax.Array,      # (B, Q_GROUP, H_q) or (B, H_q) f32
) -> jax.Array:
    """Exact FP32 FlashDecoding multi-split LSE merge + Inkling 2 gated sink for `q_group`."""
    out_near_f32 = out_near.astype(jnp.float32)
    lse_near_f32 = lse_near.astype(jnp.float32)
    out_parts_f32 = out_parts.astype(jnp.float32)
    lse_parts_f32 = lse_parts.astype(jnp.float32)

    valid_parts = lse_parts_f32 > jnp.float32(-1e20)
    lse_parts_safe = jnp.where(valid_parts, lse_parts_f32, lse_near_f32[..., None])
    m_parts = jnp.max(lse_parts_safe, axis=-1)
    m_all = jnp.maximum(lse_near_f32, m_parts)

    w_near = jnp.exp(lse_near_f32 - m_all)
    w_parts = jnp.where(
        valid_parts, jnp.exp(lse_parts_safe - m_all[..., None]), jnp.float32(0.0)
    )
    denom = w_near + jnp.sum(w_parts, axis=-1)
    num = out_near_f32 * w_near[..., None] + jnp.sum(
        jnp.where(valid_parts[..., None], out_parts_f32 * w_parts[..., None], jnp.float32(0.0)),
        axis=-2,
    )
    merged_out = num / denom[..., None]
    merged_lse = m_all + jnp.log(denom)
    return apply_spec_gate_sink(merged_out, gate, merged_lse, sinks)


def global_spec_verify_int8_ref(
    q: jax.Array,
    r: jax.Array,
    rel_logits_proj: jax.Array,
    k_cache_i8: jax.Array,
    k_scales: jax.Array,
    v_cache_i8: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    gate: jax.Array,
    sinks: jax.Array,
    *,
    q_starts: jax.Array | None = None,
    num_splits: int | None = None,
    scale: float | None = None,
) -> jax.Array:
    """End-to-end pure-JAX Split-K reference for global INT8 `q_group` spec-verify."""
    b_sz = q.shape[0]
    h_kv = k_cache_i8.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(
            b_sz, block_tables.shape[1] * PAGE_SIZE, h_kv=h_kv
        )

    out_near, lse_near = rel_spec_verify_ring_int8_ref(
        q,
        r,
        rel_logits_proj,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        block_tables,
        seq_lens,
        q_starts=q_starts,
        ring_pages=None,
        is_local=False,
        apply_sink=False,
        scale=scale,
    )
    out_parts, lse_parts = far_spec_verify_splitk_int8_ref(
        q,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        block_tables,
        seq_lens,
        q_starts=q_starts,
        num_splits=num_splits,
        scale=scale,
    )
    return spec_verify_splitk_merge_gate_sink_ref(
        out_near, lse_near, out_parts, lse_parts, gate, sinks
    )


def adaptive_spec_verify_near_int8_far_fwht_int4_ref(
    q: jax.Array,
    r: jax.Array,
    rel_logits_proj: jax.Array,
    k_near_i8: jax.Array,
    k_near_scales: jax.Array,
    v_near_i8: jax.Array,
    v_near_scales: jax.Array,
    k_far_i4: jax.Array,
    k_far_scales: jax.Array,
    v_far_i4: jax.Array,
    v_far_scales: jax.Array,
    block_tables_near: jax.Array,
    seq_lens: jax.Array,
    gate: jax.Array,
    sinks: jax.Array,
    *,
    block_tables_far: jax.Array | None = None,
    near_ring_pages: int | None = None,
    q_starts: jax.Array | None = None,
    num_splits: int | None = None,
    rotate_k: bool = True,
    rotate_v: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """End-to-end pure-JAX reference for Adaptive Near-INT8 / Far-FWHT-INT4 `q_group` verify."""
    bt_far = block_tables_near if block_tables_far is None else block_tables_far
    b_sz = q.shape[0]
    h_kv = k_far_i4.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(b_sz, bt_far.shape[1] * PAGE_SIZE, h_kv=h_kv)

    out_near, lse_near = rel_spec_verify_ring_int8_ref(
        q,
        r,
        rel_logits_proj,
        k_near_i8,
        k_near_scales,
        v_near_i8,
        v_near_scales,
        block_tables_near,
        seq_lens,
        q_starts=q_starts,
        ring_pages=near_ring_pages,
        is_local=False,
        apply_sink=False,
        scale=scale,
    )
    out_parts, lse_parts = far_spec_verify_splitk_fwht_int4_ref(
        q,
        k_far_i4,
        k_far_scales,
        v_far_i4,
        v_far_scales,
        bt_far,
        seq_lens,
        q_starts=q_starts,
        num_splits=num_splits,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
        scale=scale,
    )
    return spec_verify_splitk_merge_gate_sink_ref(
        out_near, lse_near, out_parts, lse_parts, gate, sinks
    )


def adaptive_spec_verify_near_int8_far_k8v4_ref(
    q: jax.Array,
    r: jax.Array,
    rel_logits_proj: jax.Array,
    k_near_i8: jax.Array,
    k_near_scales: jax.Array,
    v_near_i8: jax.Array,
    v_near_scales: jax.Array,
    k_far_i8: jax.Array,
    k_far_scales: jax.Array,
    v_far_i4: jax.Array,
    v_far_scales: jax.Array,
    block_tables_near: jax.Array,
    seq_lens: jax.Array,
    gate: jax.Array,
    sinks: jax.Array,
    *,
    block_tables_far: jax.Array | None = None,
    near_ring_pages: int | None = None,
    q_starts: jax.Array | None = None,
    num_splits: int | None = None,
    rotate_k: bool = False,
    rotate_v: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """End-to-end pure-JAX reference for Adaptive Near-INT8 / Far-K8V4 `q_group` verify."""
    bt_far = block_tables_near if block_tables_far is None else block_tables_far
    b_sz = q.shape[0]
    h_kv = k_far_i8.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(b_sz, bt_far.shape[1] * PAGE_SIZE, h_kv=h_kv)

    out_near, lse_near = rel_spec_verify_ring_int8_ref(
        q,
        r,
        rel_logits_proj,
        k_near_i8,
        k_near_scales,
        v_near_i8,
        v_near_scales,
        block_tables_near,
        seq_lens,
        q_starts=q_starts,
        ring_pages=near_ring_pages,
        is_local=False,
        apply_sink=False,
        scale=scale,
    )
    out_parts, lse_parts = far_spec_verify_splitk_k8v4_ref(
        q,
        k_far_i8,
        k_far_scales,
        v_far_i4,
        v_far_scales,
        bt_far,
        seq_lens,
        q_starts=q_starts,
        num_splits=num_splits,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
        scale=scale,
    )
    return spec_verify_splitk_merge_gate_sink_ref(
        out_near, lse_near, out_parts, lse_parts, gate, sinks
    )


# ===========================================================================
# 5. Standard `/maxkernel` Entry Points (4-chip TPU v5p TP=4: 12Q / 2KV)
# ===========================================================================
def computation(
    q,
    r,
    rel_logits_proj,
    k_near_i8,
    k_near_scales,
    v_near_i8,
    v_near_scales,
    k_far_i4,
    k_far_scales,
    v_far_i4,
    v_far_scales,
    block_tables,
    seq_lens,
    gate,
    sinks,
):
    """Default /maxkernel entrypoint: Adaptive Near-INT8 / Far-FWHT-INT4 `q_group` verify."""
    return adaptive_spec_verify_near_int8_far_fwht_int4_ref(
        q,
        r,
        rel_logits_proj,
        k_near_i8,
        k_near_scales,
        v_near_i8,
        v_near_scales,
        k_far_i4,
        k_far_scales,
        v_far_i4,
        v_far_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    )


def get_inputs(
    batch_size: int = 4,
    q_group: int = 8,
    max_pages: int = 20,
    seed: int = 0,
):
    """Realistic 4-chip TPU v5p Adaptive Near-INT8 / Far-FWHT-INT4 verify-8 inputs (12Q / 2KV)."""
    rng = np.random.default_rng(seed)
    num_pages = batch_size * max_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)),
        jnp.bfloat16,
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, q_group, Q_HEADS_PER_CHIP, D_REL)),
        jnp.bfloat16,
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    k_near_i8, k_near_scales, v_near_i8, v_near_scales = quantize_kv_int8(k_bf16, v_bf16)
    k_far_i4, k_far_scales, v_far_i4, v_far_scales = evict_int8_page_to_fwht_int4(
        k_near_i8, k_near_scales, v_near_i8, v_near_scales
    )
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(batch_size, max_pages),
        jnp.int32,
    )
    low = min(max_pages * PAGE_SIZE, max(q_group, REL_EXTENT + q_group))
    seq_lens = jnp.asarray(
        rng.integers(low, max_pages * PAGE_SIZE + 1, size=(batch_size,)),
        jnp.int32,
    )
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)),
        jnp.bfloat16,
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(batch_size, q_group, Q_HEADS_PER_CHIP)),
        jnp.float32,
    )
    return (
        q,
        r,
        rel_proj,
        k_near_i8,
        k_near_scales,
        v_near_i8,
        v_near_scales,
        k_far_i4,
        k_far_scales,
        v_far_i4,
        v_far_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    )


def global_int8_computation(
    q,
    r,
    rel_logits_proj,
    k_cache_i8,
    k_scales,
    v_cache_i8,
    v_scales,
    block_tables,
    seq_lens,
    gate,
    sinks,
):
    """/maxkernel entrypoint: global INT8 Split-K `q_group` spec-verify + gate_sink."""
    return global_spec_verify_int8_ref(
        q,
        r,
        rel_logits_proj,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    )


def get_global_int8_inputs(
    batch_size: int = 4,
    q_group: int = 8,
    max_pages: int = 20,
    seed: int = 0,
):
    """Realistic 4-chip TPU v5p global INT8 Split-K verify-8 inputs (12Q / 2KV)."""
    rng = np.random.default_rng(seed)
    num_pages = batch_size * max_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)),
        jnp.bfloat16,
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, q_group, Q_HEADS_PER_CHIP, D_REL)),
        jnp.bfloat16,
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    k_cache_i8, k_scales, v_cache_i8, v_scales = quantize_kv_int8(k_bf16, v_bf16)
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(batch_size, max_pages),
        jnp.int32,
    )
    low = min(max_pages * PAGE_SIZE, max(q_group, REL_EXTENT + q_group))
    seq_lens = jnp.asarray(
        rng.integers(low, max_pages * PAGE_SIZE + 1, size=(batch_size,)),
        jnp.int32,
    )
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)),
        jnp.bfloat16,
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(batch_size, q_group, Q_HEADS_PER_CHIP)),
        jnp.float32,
    )
    return (
        q,
        r,
        rel_proj,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    )


def swa_ring_computation(
    q,
    r,
    rel_logits_proj,
    k_cache_i8,
    k_scales,
    v_cache_i8,
    v_scales,
    swa_block_tables,
    seq_lens,
    gate,
    sinks,
):
    """/maxkernel entrypoint: O(1) SWA ring-buffer INT8 `q_group` verify + gate_sink."""
    return rel_spec_verify_ring_int8_ref(
        q,
        r,
        rel_logits_proj,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        swa_block_tables,
        seq_lens,
        gate,
        sinks,
        ring_pages=swa_block_tables.shape[1],
        is_local=True,
        apply_sink=True,
    )


def get_swa_ring_inputs(
    batch_size: int = 4,
    q_group: int = 8,
    ring_pages: int = SPEC_RING_PAGES,
    seq_len_min: int = 8,
    seq_len_max: int = 291_000,
    seed: int = 0,
):
    """O(1) SWA ring-buffer INT8 verify-8 inputs at arbitrary context lengths up to 291K+."""
    if ring_pages < SPEC_RING_PAGES:
        raise ValueError(f"ring_pages must be >= {SPEC_RING_PAGES}, got {ring_pages}")
    rng = np.random.default_rng(seed)
    num_pages = batch_size * ring_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)),
        jnp.bfloat16,
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, q_group, Q_HEADS_PER_CHIP, D_REL)),
        jnp.bfloat16,
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    k_cache_i8, k_scales, v_cache_i8, v_scales = quantize_kv_int8(k_bf16, v_bf16)
    swa_block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(batch_size, ring_pages),
        jnp.int32,
    )
    seq_lens = jnp.asarray(
        rng.integers(max(q_group, seq_len_min), seq_len_max + 1, size=(batch_size,)),
        jnp.int32,
    )
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)),
        jnp.bfloat16,
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(batch_size, q_group, Q_HEADS_PER_CHIP)),
        jnp.float32,
    )
    return (
        q,
        r,
        rel_proj,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        swa_block_tables,
        seq_lens,
        gate,
        sinks,
    )


__all__ = [
    "ALLOWED_NUM_SPLITS_LONG_CTX",
    "BF16_KV_BYTES_PER_HEAD_TOKEN",
    "INT4_BANDS",
    "INT4_KV_BYTES_PER_HEAD_TOKEN",
    "INT4_KV_COMPRESSION_RATIO",
    "INT4_NIBBLES_PER_U32",
    "INT4_PACKED_ROWS",
    "INT4_SUBLANES",
    "INT4_ZERO_OFFSET",
    "INT8_KV_BYTES_PER_HEAD_TOKEN",
    "INT8_KV_COMPRESSION_RATIO",
    "K8V4_KV_BYTES_PER_HEAD_TOKEN",
    "K8V4_KV_COMPRESSION_RATIO",
    "PAGE_SIZE",
    "SPEC_NUM_NEAR_PAGES",
    "SPEC_REL_PROJ_COLS",
    "SPEC_RING_PAGES",
    "adaptive_spec_verify_near_int8_far_fwht_int4_ref",
    "adaptive_spec_verify_near_int8_far_k8v4_ref",
    "apply_spec_gate_sink",
    "choose_num_splits_long_ctx",
    "computation",
    "dequantize_kv_int8",
    "evict_int8_page_to_fwht_int4",
    "evict_v_int8_page_to_fwht_int4",
    "far_spec_verify_splitk_fwht_int4_ref",
    "far_spec_verify_splitk_int8_ref",
    "far_spec_verify_splitk_k8v4_ref",
    "fwht_rotate",
    "get_global_int8_inputs",
    "get_inputs",
    "get_swa_ring_inputs",
    "global_int8_computation",
    "global_spec_verify_int8_ref",
    "hadamard_matrix",
    "hadamard_sign_matrix",
    "prepare_rel_proj_spec_padded",
    "quantize_kv_int8",
    "quantize_pack_kv_int4",
    "rel_spec_verify_dense_int8_ref",
    "rel_spec_verify_ring_int8_ref",
    "scatter_spec_swa_ring_kv_int8",
    "spec_verify_splitk_merge_gate_sink_ref",
    "swa_ring_computation",
    "unpack_int4_nibbles_ref",
    "unpack_kv_int4_ref",
]
