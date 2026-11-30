"""Pure-JAX references for 291K Shared-Prefix INT8 Two-Pass Paged Decode on TPU v5p.

Combines Inkling 2 Small's two-pass shared-prefix + private-suffix decode architecture
(`models/inkling2_small/ref/rel_grouped_and_prefix_attention.py`) with the zero-padding
TPU v5p-native symmetric INT8 paged KV cache layout (`models/inkling2_small/ref/kv_int8_attention.py`):

  - `k_cache_i8`, `v_cache_i8`: `(num_pages, H_kv, 128, 128)` `int8`
    Exact TPU v5p 8-bit tile layout `T(32, 128)(4, 1)` = 16 KiB/page (half BF16).
  - `k_scales`, `v_scales`: `(num_pages, H_kv, 128)` `float32`
    Per-token symmetric FP32 scales (`T(H_kv, 128)`, zero HBM padding, 512 B/page).
  - Total KV HBM3 footprint: `264 B / token / KV-head` vs `512 B` in BF16 (`1.939x` smaller).

Combined with grouping `BB = 16` decode sequences (`16 * 8 = 128` Q rows = full TPU v5p MXU!)
per KV head across a shared 200K-262K Claude Code repo prefix:
  - Pass 1 (`shared_prefix_pages_int8_ref`): loads every shared prefix INT8 page ONCE across
    all `BB = 16` sequences -> `16 * 512 / 264 = 31.03x` less KV HBM3 traffic than ungrouped BF16!
  - Pass 2 (`shared_prefix_paged_decode_int8_ref`): combines shared prefix tokens
    `[0 .. prefix_len - 1]` with each sequence's private suffix tokens `[prefix_len .. seq_len - 1]`
    with exact Inkling 2 relative bias (`0 <= dist < 1024`) and fused gated attention sink.

Also exposes `/maxkernel` entry points (`computation`, `get_inputs`).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.ref.kv_int8_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_COMPRESSION_RATIO,
    INT8_QUANT_MAX,
    dequantize_kv_int8,
    gather_paged_kv_int8_for_seq,
    quantize_kv_int8,
    scatter_kv_pages_int8,
)
from models.inkling2_small.ref.rel_grouped_and_prefix_attention import (
    PREFIX_BIAS_COLS,
    PREFIX_NUM_NEAR_PAGES,
    PREFIX_REL_PROJ_COLS,
    prepare_rel_proj_prefix_padded,
)
from models.inkling2_small.ref.rel_paged_attention import (
    NUM_NEAR_PAGES,
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    apply_gate_sink,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)


def gather_prefix_suffix_kv_int8_for_seq(
    k_cache_i8: jax.Array,           # (num_pages, H_kv, page_size, D) int8
    k_scales: jax.Array,             # (num_pages, H_kv, page_size) f32
    v_cache_i8: jax.Array,           # (num_pages, H_kv, page_size, D) int8
    v_scales: jax.Array,             # (num_pages, H_kv, page_size) f32
    prefix_block_table: jax.Array,   # (max_prefix_pages,) int32
    suffix_block_table: jax.Array,   # (max_suffix_pages,) int32
    prefix_len: int,
) -> tuple[jax.Array, jax.Array]:
    """Gather and FP32-dequantize `(prefix_len + max_suffix_tokens, H_kv, D)` K/V for one seq.

    Shared prefix tokens `[0 .. prefix_len - 1]` are read from `prefix_block_table`,
    and private suffix tokens `[prefix_len ..]` start at slot 0 of `suffix_block_table[0]`.
    Works identically for aligned or unaligned `prefix_len`, and `prefix_len == 0`.
    """
    h_kv, page_size, d = k_cache_i8.shape[1], k_cache_i8.shape[2], k_cache_i8.shape[3]
    parts_k = []
    parts_v = []
    if prefix_len > 0:
        num_prefix_pages = (prefix_len + page_size - 1) // page_size
        k_pre, v_pre = gather_paged_kv_int8_for_seq(
            k_cache_i8, k_scales, v_cache_i8, v_scales, prefix_block_table[:num_prefix_pages]
        )
        parts_k.append(k_pre[:prefix_len])
        parts_v.append(v_pre[:prefix_len])
    if suffix_block_table.shape[0] > 0:
        k_suf, v_suf = gather_paged_kv_int8_for_seq(
            k_cache_i8, k_scales, v_cache_i8, v_scales, suffix_block_table
        )
        parts_k.append(k_suf)
        parts_v.append(v_suf)
    if not parts_k:
        empty = jnp.zeros((0, h_kv, d), dtype=jnp.float32)
        return empty, empty
    return jnp.concatenate(parts_k, axis=0), jnp.concatenate(parts_v, axis=0)


def shared_prefix_pages_int8_ref(
    q: jax.Array,                    # (B, H_q, D) bf16
    r: jax.Array,                    # (B, H_q, d_rel) bf16
    rel_logits_proj: jax.Array,      # (d_rel, 1024) bf16
    k_cache_i8: jax.Array,           # (num_pages, H_kv, page_size, D) int8
    k_scales: jax.Array,             # (num_pages, H_kv, page_size) f32
    v_cache_i8: jax.Array,           # (num_pages, H_kv, page_size, D) int8
    v_scales: jax.Array,             # (num_pages, H_kv, page_size) f32
    prefix_block_table: jax.Array,   # (max_prefix_pages,) int32
    seq_lens: jax.Array,             # (B,) int32
    prefix_len: int,
    *,
    is_local: bool = False,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX FP32 reference for Pass 1 (shared-prefix INT8 tokens `[0 .. prefix_len - 1]`).

    Returns `(out_prefix_f32 (B, H_q, D), lse_prefix_f32 (B, H_q))`. Any sequence attending
    to zero shared-prefix tokens (`prefix_len == 0`, or `is_local=True` with `seq_len - prefix_len
    >= 1024`) emits `out_prefix = 0.0` and `lse_prefix = -inf`. NaN-safe on unused scale slots.
    """
    b_sz, h_q, d = q.shape
    h_kv = k_cache_i8.shape[1]
    page_size = k_cache_i8.shape[2]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    p_len = int(prefix_len)
    if p_len == 0:
        return (
            jnp.zeros((b_sz, h_q, d), dtype=jnp.float32),
            jnp.full((b_sz, h_q), -jnp.inf, dtype=jnp.float32),
        )

    num_prefix_pages = (p_len + page_size - 1) // page_size
    k_pre_full, v_pre_full = gather_paged_kv_int8_for_seq(
        k_cache_i8, k_scales, v_cache_i8, v_scales, prefix_block_table[:num_prefix_pages]
    )
    k_pre = k_pre_full[:p_len]  # (p_len, H_kv, D) f32
    v_pre = v_pre_full[:p_len]  # (p_len, H_kv, D) f32
    kv_pos = jnp.arange(p_len, dtype=jnp.int32)
    rel_proj_f32 = rel_logits_proj.astype(jnp.float32)

    outs = []
    lses = []
    for b in range(b_sz):
        q_b = q[b].astype(jnp.float32)  # (H_q, D)
        r_b = r[b].astype(jnp.float32)  # (H_q, d_rel)
        q_pos = seq_lens[b] - jnp.int32(1)

        dist = q_pos - kv_pos
        in_rel = (dist >= 0) & (dist < REL_EXTENT)
        valid = in_rel if is_local else (kv_pos <= q_pos)
        has_any = jnp.any(valid)

        # Mask invalid rows before einsum so poisoned unused scales never propagate NaN
        k_safe = jnp.where(valid[:, None, None], k_pre, jnp.float32(0.0))
        v_safe = jnp.where(valid[:, None, None], v_pre, jnp.float32(0.0))
        k_rep = jnp.repeat(k_safe, gqa, axis=1)  # (p_len, H_q, D)
        v_rep = jnp.repeat(v_safe, gqa, axis=1)  # (p_len, H_q, D)

        logits = jnp.einsum("hd,shd->hs", q_b, k_rep) * sm_scale
        clamped = jnp.clip(dist, 0, REL_EXTENT - 1)
        bias_table = jnp.dot(r_b, rel_proj_f32)  # (H_q, 1024)
        rel_bias = jnp.where(in_rel[None, :], bias_table[:, clamped], jnp.float32(0.0))
        logits = jnp.where(valid[None, :], logits + rel_bias, jnp.float32(-1e30))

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


def shared_prefix_paged_decode_int8_ref(
    q: jax.Array,                    # (B, H_q, D) bf16
    r: jax.Array,                    # (B, H_q, d_rel) bf16
    rel_logits_proj: jax.Array,      # (d_rel, 1024) bf16
    k_cache_i8: jax.Array,           # (num_pages, H_kv, page_size, D) int8
    k_scales: jax.Array,             # (num_pages, H_kv, page_size) f32
    v_cache_i8: jax.Array,           # (num_pages, H_kv, page_size, D) int8
    v_scales: jax.Array,             # (num_pages, H_kv, page_size) f32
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
    """Exact single-pass dense FP32 reference over shared prefix + private suffix INT8 KV pages.

    - `is_local=False`: full global attention (`dist >= 1024` has zero relative bias).
    - `is_local=True`: sliding window of `REL_EXTENT` (1024) tokens.
    - `apply_sink=True`: returns gated bf16 output `(B, H_q, D)`.
    - `apply_sink=False`: returns `(out_f32 (B, H_q, D), lse_f32 (B, H_q))`.
    - NaN-safe when unused prefix tail slots or suffix slots `>= seq_lens[b]` are NaN-poisoned.
    """
    b_sz, h_q, d = q.shape
    h_kv = k_cache_i8.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale
    p_len = int(prefix_len)

    if apply_sink and (gate is None or sinks is None):
        raise ValueError("gate and sinks must be provided when apply_sink=True")

    rel_proj_f32 = rel_logits_proj.astype(jnp.float32)

    outs = []
    lses = []
    for b in range(b_sz):
        k_seq, v_seq = gather_prefix_suffix_kv_int8_for_seq(
            k_cache_i8,
            k_scales,
            v_cache_i8,
            v_scales,
            prefix_block_table,
            suffix_block_tables[b],
            p_len,
        )
        max_len = k_seq.shape[0]
        kv_positions = jnp.arange(max_len, dtype=jnp.int32)
        q_pos = seq_lens[b] - jnp.int32(1)

        dist = q_pos - kv_positions
        in_rel = (dist >= 0) & (dist < REL_EXTENT)
        valid = in_rel if is_local else ((kv_positions >= 0) & (kv_positions <= q_pos))

        # Mask out invalid slots before einsum so NaN-poisoned scales in unused slots never leak
        k_safe = jnp.where(valid[:, None, None], k_seq, jnp.float32(0.0))
        v_safe = jnp.where(valid[:, None, None], v_seq, jnp.float32(0.0))
        k_rep = jnp.repeat(k_safe, gqa, axis=1)
        v_rep = jnp.repeat(v_safe, gqa, axis=1)

        q_b = q[b].astype(jnp.float32)
        r_b = r[b].astype(jnp.float32)

        logits = jnp.einsum("hd,shd->hs", q_b, k_rep) * sm_scale
        clamped = jnp.clip(dist, 0, REL_EXTENT - 1)
        bias_table = jnp.dot(r_b, rel_proj_f32)
        rel_bias = jnp.where(in_rel[None, :], bias_table[:, clamped], jnp.float32(0.0))
        logits = jnp.where(valid[None, :], logits + rel_bias, jnp.float32(-1e30))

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
# Standard /maxkernel entry points (4-chip TPU v5p per-chip TP=4: 12Q / 2KV)
# ===========================================================================
def computation(
    q,
    r,
    rel_logits_proj,
    k_cache_i8,
    k_scales,
    v_cache_i8,
    v_scales,
    prefix_block_table,
    suffix_block_tables,
    seq_lens,
    prefix_len,
    gate,
    sinks,
):
    """Default /maxkernel entrypoint: global shared-prefix INT8 paged decode + gate_sink."""
    return shared_prefix_paged_decode_int8_ref(
        q,
        r,
        rel_logits_proj,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        prefix_block_table,
        suffix_block_tables,
        seq_lens,
        int(prefix_len),
        gate,
        sinks,
        is_local=False,
        apply_sink=True,
    )


def get_inputs(
    batch_size: int = 16,
    prefix_len: int = 4096,
    max_suffix_pages: int = 16,
    seed: int = 0,
):
    """Realistic 4-chip TPU v5p per-chip Inkling 2 Small INT8 shared-prefix decode inputs."""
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
    k_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    k_cache_i8, k_scales, v_cache_i8, v_scales = quantize_kv_int8(k_bf16, v_bf16)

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
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        prefix_block_table,
        suffix_block_tables,
        seq_lens,
        prefix_len,
        gate,
        sinks,
    )


__all__ = [
    "BF16_KV_BYTES_PER_HEAD_TOKEN",
    "INT8_KV_BYTES_PER_HEAD_TOKEN",
    "INT8_KV_COMPRESSION_RATIO",
    "INT8_QUANT_MAX",
    "NUM_NEAR_PAGES",
    "PAGE_SIZE",
    "PREFIX_BIAS_COLS",
    "PREFIX_NUM_NEAR_PAGES",
    "PREFIX_REL_PROJ_COLS",
    "REL_PROJ_ALIGNED_COLS",
    "apply_gate_sink",
    "computation",
    "dequantize_kv_int8",
    "gather_prefix_suffix_kv_int8_for_seq",
    "get_inputs",
    "prepare_rel_proj_prefix_padded",
    "prepare_rel_proj_rev_padded",
    "quantize_kv_int8",
    "scatter_kv_pages_int8",
    "shared_prefix_paged_decode_int8_ref",
    "shared_prefix_pages_int8_ref",
]
