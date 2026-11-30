"""Pure-JAX references for Inkling 2 Small Spec-Verify & Shared-Prefix Paged Attention.

Extends `models/inkling2_small/ref/rel_paged_attention.py` with the two highest-leverage
decode optimizations ported from `torad-llama.cpp` (`fattn_rel_decode_group` and
`fattn-rel-runs.cuh`) to 4-chip TPU v5p (TP=4: 12 Q / 2 KV heads, gqa=6, D=128,
d_rel=16, rel_extent=1024, page_size=128):

  1. Multi-Token / Speculative-Verify Relative-Bias Paged Attention (`rel_spec_verify_paged_ref`):
     - Each of the `B` sequences supplies `Q_GROUP` consecutive query tokens at positions
       `q_starts[b] + t` (default `seq_lens[b] - Q_GROUP + t`) for `t in 0..Q_GROUP-1`.
     - Exact per-draft-token causal + sliding-window (1024) or global mask, relative bias
       for `0 <= q_pos_t - kv_pos < 1024`, and optional Inkling 2 gated sink.
     - Load-time table `prepare_rel_proj_spec_padded` `(16, 1280)` bf16 (`[rev | 256 zeros]`)
       covers up to 10 near pages with a single `pltpu.roll` per draft token, exact even when
       draft tokens straddle a 128-token page boundary.

  2. Shared-Prefix + Private-Suffix Two-Pass Batch Decode (`shared_prefix_paged_decode_ref`):
     - `B` decode requests share `prefix_len` tokens in shared physical pages
       `prefix_block_table (max_prefix_pages,)` and each sequence `b` owns private suffix
       tokens `[prefix_len .. seq_lens[b] - 1]` in `suffix_block_tables (B, max_suffix_pages)`.
     - Load-time table `prepare_rel_proj_prefix_padded` `(16, 2176)` bf16 (`[rev | 1152 zeros]`)
       aligns per-sequence relative biases across up to 9 near shared-prefix pages with zero
       wrap-around for ANY `seq_lens[b] >= prefix_len`, and its `[:, :1152]` slice is
       bit-identical to `prepare_rel_proj_rev_padded` for Pass 2.

Also exposes `/maxkernel` entry points (`computation` / `get_inputs`, plus
`shared_prefix_computation` / `get_shared_prefix_inputs`).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.ref.rel_paged_attention import (
    NUM_NEAR_PAGES,
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    apply_gate_sink,
    gather_paged_kv_for_seq,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)

# Spec-verify near window spans up to 10 pages when draft tokens cross a 128-token boundary
SPEC_NUM_NEAR_PAGES = REL_EXTENT // PAGE_SIZE + 2          # 10 pages
SPEC_REL_PROJ_COLS = SPEC_NUM_NEAR_PAGES * PAGE_SIZE       # 1280 = 10 * 128

# Shared-prefix Pass 1 near window spans at most 9 prefix pages; 1152 trailing zeros guarantee
# zero wrap-around for every shift in 1..1152 (including far sequences clamped to shift=1152)
PREFIX_NUM_NEAR_PAGES = NUM_NEAR_PAGES                     # 9 pages
PREFIX_BIAS_COLS = REL_PROJ_ALIGNED_COLS                   # 1152 = 9 * 128
PREFIX_REL_PROJ_COLS = REL_EXTENT + PREFIX_BIAS_COLS       # 2176 = 17 * 128


def prepare_rel_proj_spec_padded(rel_logits_proj: jax.Array) -> jax.Array:
    """Load-time transform for spec-verify: reverse distance axis + 256 trailing zeros.

    Input:  `rel_logits_proj` of shape `(16, 1024)` where col `d` is bias at distance `d`.
    Output: `(16, 1280)` bf16 where:
      - col `u in 0..1023` holds distance `1023 - u`
      - col `u in 1024..1279` holds `0.0` (256 zeros = 2 pages)

    For any 10-page window starting at `first_page_base = last_page - 9` and any draft token
    `t` (`q_group <= 128`), rolling right by `shift_t = (q_pos_t - first_page_base * 128) - 1023`
    (strictly in `[2..256]`) aligns all 10 page slices `p_idx * 128 : (p_idx + 1) * 128` with
    exact relative biases for `0 <= dist < 1024` and exact `0.0` for `dist >= 1024` or `< 0`.
    """
    if rel_logits_proj.shape != (D_REL, REL_EXTENT):
        raise ValueError(
            f"Expected rel_logits_proj shape {(D_REL, REL_EXTENT)}, got {rel_logits_proj.shape}"
        )
    rev = rel_logits_proj[:, ::-1].astype(jnp.bfloat16)
    pad = jnp.zeros((D_REL, 2 * PAGE_SIZE), dtype=jnp.bfloat16)
    return jnp.concatenate([rev, pad], axis=1)


def prepare_rel_proj_prefix_padded(rel_logits_proj: jax.Array) -> jax.Array:
    """Load-time transform for shared-prefix Pass 1: reverse distance axis + 1152 zeros.

    Input:  `rel_logits_proj` of shape `(16, 1024)` where col `d` is bias at distance `d`.
    Output: `(16, 2176)` bf16 where:
      - col `u in 0..1023` holds distance `1023 - u`
      - col `u in 1024..2175` holds `0.0` (1152 zeros = 9 full pages)

    Note: `out[:, :1152]` is bit-identical to `prepare_rel_proj_rev_padded(rel_logits_proj)`
    and `out[:, :1280]` is bit-identical to `prepare_rel_proj_spec_padded(rel_logits_proj)`.
    Rolling right by `shift_i = clip((q_pos_i - prefix_near_base * 128) - 1023, 0, 1152)`
    and taking `[:, :1152]` gives exact relative biases across all 9 near shared-prefix pages
    (and exact all-zeros when `q_pos_i >= prefix_len + 1023`).
    """
    if rel_logits_proj.shape != (D_REL, REL_EXTENT):
        raise ValueError(
            f"Expected rel_logits_proj shape {(D_REL, REL_EXTENT)}, got {rel_logits_proj.shape}"
        )
    rev = rel_logits_proj[:, ::-1].astype(jnp.bfloat16)
    pad = jnp.zeros((D_REL, PREFIX_BIAS_COLS), dtype=jnp.bfloat16)
    return jnp.concatenate([rev, pad], axis=1)


def _normalize_spec_sinks(sinks: jax.Array, b_sz: int, q_group: int, h_q: int) -> jax.Array:
    """Accept `(B, Q_GROUP, H_q)` or `(B, H_q)` sinks and return float32 `(B, Q_GROUP, H_q)`."""
    s = sinks.astype(jnp.float32)
    if s.ndim == 2:
        if s.shape != (b_sz, h_q):
            raise ValueError(f"Expected 2D sinks shape {(b_sz, h_q)}, got {s.shape}")
        return jnp.broadcast_to(s[:, None, :], (b_sz, q_group, h_q))
    if s.shape != (b_sz, q_group, h_q):
        raise ValueError(f"Expected 3D sinks shape {(b_sz, q_group, h_q)}, got {s.shape}")
    return s


def apply_spec_gate_sink(
    attn_out: jax.Array,  # (B, Q_GROUP, H_q, D) float32 or bf16
    gate: jax.Array,      # (B, Q_GROUP, H_q, D) bf16
    lse: jax.Array,       # (B, Q_GROUP, H_q) float32
    sinks: jax.Array,     # (B, Q_GROUP, H_q) or (B, H_q) float32 or bf16
) -> jax.Array:
    """Inkling 2 post-softmax gated attention sink for `(B, Q_GROUP, H_q, D)` outputs."""
    b_sz, q_group, h_q, _ = attn_out.shape
    s = _normalize_spec_sinks(sinks, b_sz, q_group, h_q)
    res = (
        attn_out.astype(jnp.float32)
        * jax.nn.sigmoid(gate.astype(jnp.float32))
        * jax.nn.sigmoid(lse[..., None] - s[..., None])
    )
    return res.astype(jnp.bfloat16)


def merge_spec_near_far_lse_with_gate_sink(
    out_near: jax.Array,  # (B, Q_GROUP, H_q, D) float32
    lse_near: jax.Array,  # (B, Q_GROUP, H_q) float32
    out_far: jax.Array,   # (B, Q_GROUP, H_q, D) float32
    lse_far: jax.Array,   # (B, Q_GROUP, H_q) float32 (-inf where no far keys exist)
    gate: jax.Array,      # (B, Q_GROUP, H_q, D) bf16
    sinks: jax.Array,     # (B, Q_GROUP, H_q) or (B, H_q) float32
) -> jax.Array:
    """Exact FlashDecoding LSE merge of spec-verify near + far branches + gated sink."""
    has_far = lse_far > jnp.float32(-1e29)
    lse_far_safe = jnp.where(has_far, lse_far, lse_near)
    m = jnp.maximum(lse_near, lse_far_safe)
    w_near = jnp.exp(lse_near - m)
    w_far = jnp.where(has_far, jnp.exp(lse_far_safe - m), jnp.float32(0.0))
    denom = w_near + w_far
    merged_out = (out_near * w_near[..., None] + out_far * w_far[..., None]) / denom[..., None]
    merged_lse = m + jnp.log(denom)
    return apply_spec_gate_sink(merged_out, gate, merged_lse, sinks)


# ===========================================================================
# 1. Multi-Token / Speculative-Verify Relative-Bias Paged Attention Reference
# ===========================================================================
def rel_spec_verify_paged_ref(
    q: jax.Array,                    # (B, Q_GROUP, H_q, D) bf16
    r: jax.Array,                    # (B, Q_GROUP, H_q, d_rel) bf16
    rel_logits_proj: jax.Array,      # (d_rel, 1024) bf16
    k_cache: jax.Array,              # (num_pages, H_kv, page_size, D) bf16
    v_cache: jax.Array,              # (num_pages, H_kv, page_size, D) bf16
    block_tables: jax.Array,         # (B, max_pages) int32
    seq_lens: jax.Array,             # (B,) int32
    gate: jax.Array | None = None,   # (B, Q_GROUP, H_q, D) bf16 (required if apply_sink)
    sinks: jax.Array | None = None,  # (B, Q_GROUP, H_q) or (B, H_q) f32 (required if apply_sink)
    *,
    q_starts: jax.Array | None = None,  # optional (B,) int32; defaults to seq_lens - Q_GROUP
    is_local: bool = True,
    apply_sink: bool = True,
    scale: float | None = None,
):
    """Exact pure-JAX FP32 reference for multi-token / spec-verify relative-bias paged attention.

    Token `t in 0..Q_GROUP-1` of sequence `b` sits at `q_pos_t = base_pos[b] + t` (where
    `base_pos = seq_lens - Q_GROUP` unless `q_starts` is given), attends to `kv_pos <= q_pos_t`
    (and `kv_pos >= q_pos_t - 1023` when `is_local=True`), and receives exact relative bias
    `r_t @ rel_logits_proj` for `0 <= q_pos_t - kv_pos < 1024`.

    Returns:
      - If `apply_sink=True`: gated bf16 output `(B, Q_GROUP, H_q, D)`.
      - If `apply_sink=False`: `(out_f32 (B, Q_GROUP, H_q, D), lse_f32 (B, Q_GROUP, H_q))`.
    """
    b_sz, q_group, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    if apply_sink and (gate is None or sinks is None):
        raise ValueError("gate and sinks must be provided when apply_sink=True")

    base_positions = (
        seq_lens.astype(jnp.int32) - jnp.int32(q_group)
        if q_starts is None
        else q_starts.astype(jnp.int32)
    )
    max_len = block_tables.shape[1] * k_cache.shape[2]
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)
    t_offsets = jnp.arange(q_group, dtype=jnp.int32)
    rel_proj_f32 = rel_logits_proj.astype(jnp.float32)

    outs = []
    lses = []
    for b in range(b_sz):
        k_seq, v_seq = gather_paged_kv_for_seq(k_cache, v_cache, block_tables[b])
        k_rep = jnp.repeat(k_seq, gqa, axis=1).astype(jnp.float32)  # (max_len, H_q, D)
        v_rep = jnp.repeat(v_seq, gqa, axis=1).astype(jnp.float32)  # (max_len, H_q, D)

        q_b = q[b].astype(jnp.float32)  # (Q_GROUP, H_q, D)
        r_b = r[b].astype(jnp.float32)  # (Q_GROUP, H_q, d_rel)
        q_pos = base_positions[b] + t_offsets  # (Q_GROUP,)

        # (Q_GROUP, H_q, max_len)
        logits = jnp.einsum("thd,shd->ths", q_b, k_rep) * sm_scale

        dist = q_pos[:, None] - kv_positions[None, :]  # (Q_GROUP, max_len)
        in_rel = (dist >= 0) & (dist < REL_EXTENT)
        clamped = jnp.clip(dist, 0, REL_EXTENT - 1)

        bias_table = jnp.einsum("thr,rd->thd", r_b, rel_proj_f32)  # (Q_GROUP, H_q, 1024)
        gathered_bias = jnp.take_along_axis(bias_table, clamped[:, None, :], axis=-1)
        rel_bias = jnp.where(in_rel[:, None, :], gathered_bias, jnp.float32(0.0))
        logits = logits + rel_bias

        if is_local:
            valid = in_rel
        else:
            valid = (kv_positions[None, :] >= 0) & (kv_positions[None, :] <= q_pos[:, None])
        logits = jnp.where(valid[:, None, :], logits, jnp.float32(-1e30))

        m = jnp.max(logits, axis=-1)  # (Q_GROUP, H_q)
        exp_l = jnp.where(valid[:, None, :], jnp.exp(logits - m[..., None]), jnp.float32(0.0))
        denom = jnp.sum(exp_l, axis=-1)  # (Q_GROUP, H_q)
        lse = m + jnp.log(denom)
        probs = exp_l / denom[..., None]
        out_b = jnp.einsum("ths,shd->thd", probs, v_rep)  # (Q_GROUP, H_q, D)

        outs.append(out_b)
        lses.append(lse)

    out_all = jnp.stack(outs, axis=0)  # (B, Q_GROUP, H_q, D) f32
    lse_all = jnp.stack(lses, axis=0)  # (B, Q_GROUP, H_q) f32
    if apply_sink:
        return apply_spec_gate_sink(out_all, gate, lse_all, sinks)
    return out_all, lse_all


def far_spec_verify_paged_ref(
    q: jax.Array,                       # (B, Q_GROUP, H_q, D) bf16
    k_cache: jax.Array,                 # (num_pages, H_kv, page_size, D) bf16
    v_cache: jax.Array,                 # (num_pages, H_kv, page_size, D) bf16
    block_tables: jax.Array,            # (B, max_pages) int32
    seq_lens: jax.Array,                # (B,) int32
    *,
    q_starts: jax.Array | None = None,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Zero-bias far-key branch (`kv_pos <= q_pos_t - 1024`) for spec-verify global layers."""
    b_sz, q_group, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    base_positions = (
        seq_lens.astype(jnp.int32) - jnp.int32(q_group)
        if q_starts is None
        else q_starts.astype(jnp.int32)
    )
    max_len = block_tables.shape[1] * k_cache.shape[2]
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)
    t_offsets = jnp.arange(q_group, dtype=jnp.int32)

    outs = []
    lses = []
    for b in range(b_sz):
        k_seq, v_seq = gather_paged_kv_for_seq(k_cache, v_cache, block_tables[b])
        k_rep = jnp.repeat(k_seq, gqa, axis=1).astype(jnp.float32)
        v_rep = jnp.repeat(v_seq, gqa, axis=1).astype(jnp.float32)

        q_b = q[b].astype(jnp.float32)
        far_limit = base_positions[b] + t_offsets - jnp.int32(REL_EXTENT)  # (Q_GROUP,)
        has_far = far_limit >= 0  # (Q_GROUP,)
        valid = (kv_positions[None, :] >= 0) & (kv_positions[None, :] <= far_limit[:, None])

        logits = jnp.einsum("thd,shd->ths", q_b, k_rep) * sm_scale
        logits = jnp.where(valid[:, None, :], logits, jnp.float32(-1e30))
        m = jnp.max(logits, axis=-1)
        exp_l = jnp.where(valid[:, None, :], jnp.exp(logits - m[..., None]), jnp.float32(0.0))
        denom = jnp.sum(exp_l, axis=-1)
        safe_denom = jnp.where(has_far[:, None], denom, jnp.float32(1.0))
        lse = jnp.where(has_far[:, None], m + jnp.log(safe_denom), jnp.float32(-jnp.inf))
        probs = jnp.where(has_far[:, None, None], exp_l / safe_denom[..., None], jnp.float32(0.0))
        out_b = jnp.einsum("ths,shd->thd", probs, v_rep)

        outs.append(out_b)
        lses.append(lse)

    return jnp.stack(outs, axis=0), jnp.stack(lses, axis=0)


# ===========================================================================
# 2. Shared-Prefix + Private-Suffix Two-Pass Batch Decode Reference
# ===========================================================================
def gather_prefix_suffix_kv_for_seq(
    k_cache: jax.Array,              # (num_pages, H_kv, page_size, D)
    v_cache: jax.Array,              # (num_pages, H_kv, page_size, D)
    prefix_block_table: jax.Array,   # (max_prefix_pages,) int32
    suffix_block_table: jax.Array,   # (max_suffix_pages,) int32
    prefix_len: int,
) -> tuple[jax.Array, jax.Array]:
    """Gather contiguous `(prefix_len + max_suffix_tokens, H_kv, D)` K/V for one sequence.

    Shared prefix tokens `[0 .. prefix_len - 1]` are read from `prefix_block_table`,
    and private suffix tokens `[prefix_len ..]` start at slot 0 of `suffix_block_table[0]`.
    Works identically for both page-aligned and unaligned `prefix_len`, and `prefix_len == 0`.
    """
    h_kv, page_size, d = k_cache.shape[1], k_cache.shape[2], k_cache.shape[3]
    parts_k = []
    parts_v = []
    if prefix_len > 0:
        num_prefix_pages = (prefix_len + page_size - 1) // page_size
        k_pre, v_pre = gather_paged_kv_for_seq(
            k_cache, v_cache, prefix_block_table[:num_prefix_pages]
        )
        parts_k.append(k_pre[:prefix_len])
        parts_v.append(v_pre[:prefix_len])
    if suffix_block_table.shape[0] > 0:
        k_suf, v_suf = gather_paged_kv_for_seq(k_cache, v_cache, suffix_block_table)
        parts_k.append(k_suf)
        parts_v.append(v_suf)
    if not parts_k:
        empty = jnp.zeros((0, h_kv, d), dtype=k_cache.dtype)
        return empty, empty
    return jnp.concatenate(parts_k, axis=0), jnp.concatenate(parts_v, axis=0)


def shared_prefix_pages_ref(
    q: jax.Array,                    # (B, H_q, D) bf16
    r: jax.Array,                    # (B, H_q, d_rel) bf16
    rel_logits_proj: jax.Array,      # (d_rel, 1024) bf16
    k_cache: jax.Array,              # (num_pages, H_kv, page_size, D) bf16
    v_cache: jax.Array,              # (num_pages, H_kv, page_size, D) bf16
    prefix_block_table: jax.Array,   # (max_prefix_pages,) int32
    seq_lens: jax.Array,             # (B,) int32
    prefix_len: int,
    *,
    is_local: bool = False,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX reference for Pass 1 (shared-prefix tokens `[0 .. prefix_len - 1]`).

    Returns `(out_prefix_f32 (B, H_q, D), lse_prefix_f32 (B, H_q))`. Any sequence that attends
    to zero shared-prefix tokens (`prefix_len == 0`, or `is_local=True` with `seq_len - prefix_len
    >= 1024` so the entire shared prefix falls outside its 1024-token window) emits
    `out_prefix = 0.0` and `lse_prefix = -inf`.
    """
    b_sz, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    page_size = k_cache.shape[2]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    p_len = int(prefix_len)
    if p_len == 0:
        return (
            jnp.zeros((b_sz, h_q, d), dtype=jnp.float32),
            jnp.full((b_sz, h_q), -jnp.inf, dtype=jnp.float32),
        )

    num_prefix_pages = (p_len + page_size - 1) // page_size
    k_pre, v_pre = gather_paged_kv_for_seq(
        k_cache, v_cache, prefix_block_table[:num_prefix_pages]
    )
    k_rep = jnp.repeat(k_pre[:p_len], gqa, axis=1).astype(jnp.float32)  # (p_len, H_q, D)
    v_rep = jnp.repeat(v_pre[:p_len], gqa, axis=1).astype(jnp.float32)  # (p_len, H_q, D)
    kv_pos = jnp.arange(p_len, dtype=jnp.int32)
    rel_proj_f32 = rel_logits_proj.astype(jnp.float32)

    outs = []
    lses = []
    for b in range(b_sz):
        q_b = q[b].astype(jnp.float32)  # (H_q, D)
        r_b = r[b].astype(jnp.float32)  # (H_q, d_rel)
        q_pos = seq_lens[b] - jnp.int32(1)

        logits = jnp.einsum("hd,shd->hs", q_b, k_rep) * sm_scale
        dist = q_pos - kv_pos
        in_rel = (dist >= 0) & (dist < REL_EXTENT)
        clamped = jnp.clip(dist, 0, REL_EXTENT - 1)
        bias_table = jnp.dot(r_b, rel_proj_f32)  # (H_q, 1024)
        rel_bias = jnp.where(in_rel[None, :], bias_table[:, clamped], jnp.float32(0.0))
        logits = logits + rel_bias

        valid = in_rel if is_local else (kv_pos <= q_pos)
        has_any = jnp.any(valid)
        logits = jnp.where(valid[None, :], logits, jnp.float32(-1e30))

        m = jnp.max(logits, axis=-1)
        exp_l = jnp.where(valid[None, :], jnp.exp(logits - m[:, None]), jnp.float32(0.0))
        denom = jnp.sum(exp_l, axis=-1)
        safe_denom = jnp.where(has_any, denom, jnp.float32(1.0))
        lse = jnp.where(has_any, m + jnp.log(safe_denom), jnp.float32(-jnp.inf))
        probs = jnp.where(has_any, exp_l / safe_denom[:, None], jnp.float32(0.0))
        out_b = jnp.einsum("hs,shd->hd", probs, v_rep)

        outs.append(out_b)
        lses.append(lse)

    return jnp.stack(outs, axis=0), jnp.stack(lses, axis=0)


def shared_prefix_paged_decode_ref(
    q: jax.Array,                    # (B, H_q, D) bf16
    r: jax.Array,                    # (B, H_q, d_rel) bf16
    rel_logits_proj: jax.Array,      # (d_rel, 1024) bf16
    k_cache: jax.Array,              # (num_pages, H_kv, page_size, D) bf16
    v_cache: jax.Array,              # (num_pages, H_kv, page_size, D) bf16
    prefix_block_table: jax.Array,   # (max_prefix_pages,) int32
    suffix_block_tables: jax.Array,  # (B, max_suffix_pages) int32
    seq_lens: jax.Array,             # (B,) int32
    prefix_len: int,
    gate: jax.Array | None = None,   # (B, H_q, D) bf16 (required if apply_sink)
    sinks: jax.Array | None = None,  # (B, H_q) f32 (required if apply_sink)
    *,
    is_local: bool = False,
    apply_sink: bool = True,
    scale: float | None = None,
):
    """Exact single-pass dense FP32 reference over shared prefix + private suffix KV pages."""
    b_sz, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale
    p_len = int(prefix_len)

    if apply_sink and (gate is None or sinks is None):
        raise ValueError("gate and sinks must be provided when apply_sink=True")

    rel_proj_f32 = rel_logits_proj.astype(jnp.float32)

    outs = []
    lses = []
    for b in range(b_sz):
        k_seq, v_seq = gather_prefix_suffix_kv_for_seq(
            k_cache, v_cache, prefix_block_table, suffix_block_tables[b], p_len
        )
        max_len = k_seq.shape[0]
        kv_positions = jnp.arange(max_len, dtype=jnp.int32)
        k_rep = jnp.repeat(k_seq, gqa, axis=1).astype(jnp.float32)
        v_rep = jnp.repeat(v_seq, gqa, axis=1).astype(jnp.float32)

        q_b = q[b].astype(jnp.float32)
        r_b = r[b].astype(jnp.float32)
        q_pos = seq_lens[b] - jnp.int32(1)

        logits = jnp.einsum("hd,shd->hs", q_b, k_rep) * sm_scale
        dist = q_pos - kv_positions
        in_rel = (dist >= 0) & (dist < REL_EXTENT)
        clamped = jnp.clip(dist, 0, REL_EXTENT - 1)
        bias_table = jnp.dot(r_b, rel_proj_f32)
        rel_bias = jnp.where(in_rel[None, :], bias_table[:, clamped], jnp.float32(0.0))
        logits = logits + rel_bias

        valid = in_rel if is_local else ((kv_positions >= 0) & (kv_positions <= q_pos))
        logits = jnp.where(valid[None, :], logits, jnp.float32(-1e30))

        m = jnp.max(logits, axis=-1)
        exp_l = jnp.where(valid[None, :], jnp.exp(logits - m[:, None]), jnp.float32(0.0))
        denom = jnp.sum(exp_l, axis=-1)
        lse = m + jnp.log(denom)
        probs = exp_l / denom[:, None]
        out_b = jnp.einsum("hs,shd->hd", probs, v_rep)

        outs.append(out_b)
        lses.append(lse)

    out_all = jnp.stack(outs, axis=0)
    lse_all = jnp.stack(lses, axis=0)
    if apply_sink:
        return apply_gate_sink(out_all, gate, lse_all, sinks)
    return out_all, lse_all


# ===========================================================================
# Standard /maxkernel entry points (4-chip TPU v5p TP=4: 12 Q / 2 KV heads)
# ===========================================================================
def computation(
    q, r, rel_logits_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks
):
    """Default MaxKernel entrypoint: sliding-window spec-verify paged attention + gate_sink."""
    return rel_spec_verify_paged_ref(
        q,
        r,
        rel_logits_proj,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        gate,
        sinks,
        is_local=True,
        apply_sink=True,
    )


def get_inputs(
    batch_size: int = 16,
    q_group: int = 4,
    max_pages: int = 16,
    seed: int = 0,
):
    """Realistic 4-chip TPU v5p per-chip Inkling 2 Small spec-verify inputs (12Q / 2KV)."""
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
    k_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(batch_size, max_pages),
        jnp.int32,
    )
    seq_lens = jnp.asarray(
        rng.integers(q_group, max_pages * PAGE_SIZE + 1, size=(batch_size,)),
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
    return (q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks)


def shared_prefix_computation(
    q,
    r,
    rel_logits_proj,
    k_cache,
    v_cache,
    prefix_block_table,
    suffix_block_tables,
    seq_lens,
    prefix_len,
    gate,
    sinks,
):
    """MaxKernel entrypoint: global shared-prefix + private-suffix batch decode + gate_sink."""
    return shared_prefix_paged_decode_ref(
        q,
        r,
        rel_logits_proj,
        k_cache,
        v_cache,
        prefix_block_table,
        suffix_block_tables,
        seq_lens,
        int(prefix_len),
        gate,
        sinks,
        is_local=False,
        apply_sink=True,
    )


def get_shared_prefix_inputs(
    batch_size: int = 16,
    prefix_len: int = 4096,
    max_suffix_pages: int = 16,
    seed: int = 0,
):
    """Realistic 4-chip TPU v5p per-chip Inkling 2 Small shared-prefix decode inputs."""
    rng = np.random.default_rng(seed)
    max_prefix_pages = max(1, (prefix_len + PAGE_SIZE - 1) // PAGE_SIZE)
    num_pages = max_prefix_pages + batch_size * max_suffix_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)),
        jnp.bfloat16,
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, Q_HEADS_PER_CHIP, D_REL)),
        jnp.bfloat16,
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    perm = rng.permutation(num_pages).astype(np.int32)
    prefix_block_table = jnp.asarray(perm[:max_prefix_pages], jnp.int32)
    suffix_block_tables = jnp.asarray(
        perm[max_prefix_pages:].reshape(batch_size, max_suffix_pages), jnp.int32
    )
    suffix_lens = rng.integers(1, max_suffix_pages * PAGE_SIZE + 1, size=(batch_size,))
    seq_lens = jnp.asarray(prefix_len + suffix_lens, jnp.int32)
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)),
        jnp.bfloat16,
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(batch_size, Q_HEADS_PER_CHIP)),
        jnp.float32,
    )
    return (
        q,
        r,
        rel_proj,
        k_cache,
        v_cache,
        prefix_block_table,
        suffix_block_tables,
        seq_lens,
        prefix_len,
        gate,
        sinks,
    )


__all__ = [
    "PAGE_SIZE",
    "PREFIX_BIAS_COLS",
    "PREFIX_NUM_NEAR_PAGES",
    "PREFIX_REL_PROJ_COLS",
    "SPEC_NUM_NEAR_PAGES",
    "SPEC_REL_PROJ_COLS",
    "apply_spec_gate_sink",
    "computation",
    "far_spec_verify_paged_ref",
    "gather_prefix_suffix_kv_for_seq",
    "get_inputs",
    "get_shared_prefix_inputs",
    "merge_spec_near_far_lse_with_gate_sink",
    "prepare_rel_proj_prefix_padded",
    "prepare_rel_proj_rev_padded",
    "prepare_rel_proj_spec_padded",
    "rel_spec_verify_paged_ref",
    "shared_prefix_computation",
    "shared_prefix_paged_decode_ref",
    "shared_prefix_pages_ref",
]
