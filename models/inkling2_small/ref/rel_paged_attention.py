"""Pure-JAX reference: Inkling 2 Small Relative-Bias Paged Attention + Gated LSE Sink.

Covers both:
  1. All 40 sliding-window layers (`window = 1024 = rel_extent`): exact relative bias
     `r @ rel_logits_proj` for `dist < 1024` + fused post-softmax gated sink:
       `out = (attn_out) * sigmoid(gate) * sigmoid(lse - sink)`.
  2. All 8 global layers (`5, 11, 17, 23, 29, 35, 41, 47`): exact split into
     near window (`dist < 1024`, relative bias) + far window (`dist >= 1024`, zero bias,
     compatible with stock `vllm-torchtpu` RPA v3), combined via FlashDecoding LSE merge
     (without `logaddexp`, matching `vllm-torchtpu#3650`'s TPU compiler workaround).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)

PAGE_SIZE = 128
NUM_NEAR_PAGES = REL_EXTENT // PAGE_SIZE + 1  # 9 pages cover any 1024-token unaligned window
REL_PROJ_ALIGNED_COLS = NUM_NEAR_PAGES * PAGE_SIZE  # 1152 = 9 * 128


def prepare_rel_proj_rev_padded(rel_logits_proj: jax.Array) -> jax.Array:
    """Load-time transform (rule P-14): reverse distance axis and pad 128 zeros.

    Input:  `rel_logits_proj` of shape `(d_rel, 1024)` where col `d` is bias at distance `d`.
    Output: `(d_rel, 1152)` bf16 where col `j in 0..1023` holds distance `1023 - j`,
            and col `1024..1151` are zero. Rolling right by `(q_pos % 128) + 1` aligns all
            9 page slices `p_idx * 128 : (p_idx + 1) * 128` directly to exact distances.
    """
    if rel_logits_proj.shape != (D_REL, REL_EXTENT):
        raise ValueError(
            f"Expected rel_logits_proj shape {(D_REL, REL_EXTENT)}, got {rel_logits_proj.shape}"
        )
    rev = rel_logits_proj[:, ::-1].astype(jnp.bfloat16)
    pad = jnp.zeros((D_REL, PAGE_SIZE), dtype=jnp.bfloat16)
    return jnp.concatenate([rev, pad], axis=1)


def apply_gate_sink(
    attn_out: jax.Array,  # (B, H_q, D) float32 or bf16
    gate: jax.Array,      # (B, H_q, D) bf16
    lse: jax.Array,       # (B, H_q) float32 (natural-log LSE)
    sinks: jax.Array,     # (B, H_q) bf16 or float32
) -> jax.Array:
    """Inkling 2 post-softmax gated attention sink: `o * sigmoid(gate) * sigmoid(lse - sink)`."""
    o = attn_out.astype(jnp.float32)
    g = gate.astype(jnp.float32)
    s = sinks.astype(jnp.float32)
    res = o * jax.nn.sigmoid(g) * jax.nn.sigmoid(lse[..., None] - s[..., None])
    return res.astype(jnp.bfloat16)


def merge_near_far_lse_with_gate_sink(
    out_near: jax.Array,   # (B, H_q, D) float32
    lse_near: jax.Array,   # (B, H_q) float32
    out_far: jax.Array,    # (B, H_q, D) float32
    lse_far: jax.Array,    # (B, H_q) float32 (-inf where no far keys exist)
    gate: jax.Array,       # (B, H_q, D) bf16
    sinks: jax.Array,      # (B, H_q) float32
) -> jax.Array:
    """Exact FlashDecoding LSE merge of near (relative-bias) + far (zero-bias) + gate_sink.

    Avoids `jnp.logaddexp` (which has known torch_tpu lowering issues) via explicit `maximum`.
    """
    m = jnp.maximum(lse_near, lse_far)
    w_near = jnp.exp(lse_near - m)
    w_far = jnp.where(jnp.isfinite(lse_far), jnp.exp(lse_far - m), 0.0)
    denom = w_near + w_far
    merged_out = (out_near * w_near[..., None] + out_far * w_far[..., None]) / denom[..., None]
    merged_lse = m + jnp.log(denom)
    return apply_gate_sink(merged_out, gate, merged_lse, sinks)


def gather_paged_kv_for_seq(
    k_cache: jax.Array,      # (num_pages, H_kv, page_size, D) head-major per page
    v_cache: jax.Array,      # (num_pages, H_kv, page_size, D) head-major per page
    block_table: jax.Array,  # (max_pages,)
) -> tuple[jax.Array, jax.Array]:
    """Gather contiguous (max_pages * page_size, H_kv, D) K/V for one sequence."""
    # k_cache[block_table]: (max_pages, H_kv, page_size, D) -> (max_pages * page_size, H_kv, D)
    h_kv, d = k_cache.shape[1], k_cache.shape[3]
    k_seq = jnp.transpose(k_cache[block_table], (0, 2, 1, 3)).reshape(-1, h_kv, d)
    v_seq = jnp.transpose(v_cache[block_table], (0, 2, 1, 3)).reshape(-1, h_kv, d)
    return k_seq, v_seq


def rel_paged_decode_attention_ref(
    q: jax.Array,               # (B, H_q, D) bf16
    r: jax.Array,               # (B, H_q, d_rel) bf16
    rel_logits_proj: jax.Array, # (d_rel, 1024) bf16 (distance 0..1023)
    k_cache: jax.Array,         # (num_pages, H_kv, page_size, D) bf16
    v_cache: jax.Array,         # (num_pages, H_kv, page_size, D) bf16
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32 (total valid tokens incl. current decode token)
    gate: jax.Array,            # (B, H_q, D) bf16
    sinks: jax.Array,           # (B, H_q) float32
    *,
    is_local: bool = True,
    apply_sink: bool = True,
    scale: float | None = None,
):
    """Exact dense pure-JAX reference for Inkling 2 paged decode attention.

    - `is_local=True`: sliding window of `REL_EXTENT` (1024) tokens.
    - `is_local=False`: full global attention (`dist >= 1024` has bias 0).
    - `apply_sink=True`: returns gated bf16 output `(B, H_q, D)`.
    - `apply_sink=False`: returns `(out_f32 (B, H_q, D), lse_f32 (B, H_q))`.
    """
    b_sz, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    max_len = block_tables.shape[1] * k_cache.shape[2]
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)

    outs = []
    lses = []
    for b in range(b_sz):
        k_seq, v_seq = gather_paged_kv_for_seq(k_cache, v_cache, block_tables[b])
        # Repeat KV heads across GQA groups: (max_len, H_q, D)
        k_rep = jnp.repeat(k_seq, gqa, axis=1).astype(jnp.float32)
        v_rep = jnp.repeat(v_seq, gqa, axis=1).astype(jnp.float32)

        q_b = q[b].astype(jnp.float32)   # (H_q, D)
        r_b = r[b].astype(jnp.float32)   # (H_q, d_rel)
        q_pos = seq_lens[b] - 1

        # Dot scores: (H_q, max_len)
        logits = jnp.einsum("hd,shd->hs", q_b, k_rep) * sm_scale

        # Relative bias for 0 <= dist < REL_EXTENT, zero beyond
        dist = q_pos - kv_positions  # (max_len,)
        bias_table = jnp.dot(r_b, rel_logits_proj.astype(jnp.float32))  # (H_q, 1024)
        in_rel = (dist >= 0) & (dist < REL_EXTENT)
        clamped = jnp.clip(dist, 0, REL_EXTENT - 1)
        rel_bias = jnp.where(in_rel[None, :], bias_table[:, clamped], 0.0)
        logits = logits + rel_bias

        # Visibility mask
        if is_local:
            valid = in_rel
        else:
            valid = (kv_positions >= 0) & (kv_positions <= q_pos)
        logits = jnp.where(valid[None, :], logits, -1e30)

        m = jnp.max(logits, axis=-1)
        exp_l = jnp.exp(logits - m[:, None])
        denom = jnp.sum(exp_l, axis=-1)
        lse = m + jnp.log(denom)
        probs = exp_l / denom[:, None]
        out_b = jnp.einsum("hs,shd->hd", probs, v_rep)

        outs.append(out_b)
        lses.append(lse)

    out_all = jnp.stack(outs, axis=0)  # (B, H_q, D) float32
    lse_all = jnp.stack(lses, axis=0)  # (B, H_q) float32
    if apply_sink:
        return apply_gate_sink(out_all, gate, lse_all, sinks)
    return out_all, lse_all


def far_paged_decode_attention_ref(
    q: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    *,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Zero-bias far-key branch (`kv_pos <= seq_len - 1 - 1024`) for global layers.

    On production TPU this maps directly to stock `vllm-torchtpu` RPA v3.
    Returns `(out_far_f32, lse_far_f32)` with `lse_far = -inf` when `seq_len <= 1024`.
    """
    b_sz, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale
    max_len = block_tables.shape[1] * k_cache.shape[2]
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)

    outs = []
    lses = []
    for b in range(b_sz):
        k_seq, v_seq = gather_paged_kv_for_seq(k_cache, v_cache, block_tables[b])
        k_rep = jnp.repeat(k_seq, gqa, axis=1).astype(jnp.float32)
        v_rep = jnp.repeat(v_seq, gqa, axis=1).astype(jnp.float32)

        q_b = q[b].astype(jnp.float32)
        far_limit = seq_lens[b] - 1 - REL_EXTENT
        has_far = far_limit >= 0
        valid = (kv_positions >= 0) & (kv_positions <= far_limit)

        logits = jnp.einsum("hd,shd->hs", q_b, k_rep) * sm_scale
        logits = jnp.where(valid[None, :], logits, -1e30)
        m = jnp.max(logits, axis=-1)
        exp_l = jnp.where(valid[None, :], jnp.exp(logits - m[:, None]), 0.0)
        denom = jnp.sum(exp_l, axis=-1)
        safe_denom = jnp.where(has_far, denom, 1.0)
        lse = jnp.where(has_far, m + jnp.log(safe_denom), -jnp.inf)
        probs = jnp.where(has_far, exp_l / safe_denom[:, None], 0.0)
        out_b = jnp.einsum("hs,shd->hd", probs, v_rep)

        outs.append(out_b)
        lses.append(lse)

    return jnp.stack(outs, axis=0), jnp.stack(lses, axis=0)


# Standard MaxKernel entry points (sliding-window layer on 1 TPU v5p chip, TP=4)
def computation(
    q, r, rel_logits_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks
):
    return rel_paged_decode_attention_ref(
        q, r, rel_logits_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks,
        is_local=True,
        apply_sink=True,
    )


def get_inputs(batch_size: int = 32, max_pages: int = 16):
    """Realistic 4-chip TPU v5p per-chip Inkling 2 Small decode inputs (12 Q / 2 KV heads)."""
    rng = np.random.default_rng(0)
    num_pages = batch_size * max_pages
    q = jnp.asarray(rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    r = jnp.asarray(rng.normal(0, 0.3, size=(batch_size, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16)
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_cache = jnp.asarray(
        rng.normal(0, 0.5, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)), jnp.bfloat16
    )
    v_cache = jnp.asarray(
        rng.normal(0, 0.5, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)), jnp.bfloat16
    )
    perm = rng.permutation(num_pages).astype(np.int32).reshape(batch_size, max_pages)
    block_tables = jnp.asarray(perm, jnp.int32)
    seq_lens = jnp.asarray(
        rng.integers(1, max_pages * PAGE_SIZE + 1, size=(batch_size,)), jnp.int32
    )
    gate = jnp.asarray(rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(batch_size, Q_HEADS_PER_CHIP)), jnp.float32)
    return (q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks)
