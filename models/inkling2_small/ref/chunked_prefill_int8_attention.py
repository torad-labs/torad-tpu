"""Pure-JAX reference & KV scatter helpers for Chunked Paged INT8 Prefill Attention.

Implements the Claude Code 291K+ context chunked prefill stack for Inkling 2 Small
on 4-chip TPU v5p (TP=4: 12 Q / 2 KV heads, GQA=6, D=128, d_rel=16, rel_extent=1024,
page_size=128):

  1. `scatter_chunk_kv_pages_int8`:
     - Quantizes a new chunk `k_new, v_new (B, H_kv, T_q, 128)` bf16 via symmetric
       per-token INT8 (`quantize_kv_int8`, or accepts pre-quantized int8 + f32 scales)
       and scatters all `T_q` tokens into the paged INT8 KV cache at absolute positions
       `q_starts[b] + 0 .. T_q - 1`.
     - Supports arbitrary unaligned `q_starts[b]` (e.g. `0, 73, 1000, 1024, 290_500`),
       optional variable-length `q_lens (B,)` (padded tail tokens dropped cleanly), and
       optional `ring_pages` modulo wrap for the 40 sliding-window layers so local KV
       memory stays O(1) even at 291,000+ context.

  2. `rel_chunked_prefill_int8_ref`:
     - Exact FP32 pure-JAX reference for chunked paged INT8 relative-bias prefill +
       fused Inkling 2 post-softmax gated attention sink (`out * sigmoid(gate) *
       sigmoid(lse - sink)`), supporting both sliding-window (`is_local=True`, with
       optional `ring_pages` wrap) and global (`is_local=False`, relative bias for
       `0 <= dist < 1024`, zero bias for `dist >= 1024`) layers.

  3. Standard `/maxkernel` entry points (`computation`, `get_inputs`,
     `local_computation`, `get_local_inputs`).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.ref.far_and_prefill_attention import (
    PREFILL_BKV,
    PREFILL_BQ,
    PREFILL_REL_PROJ_COLS,
    prepare_rel_proj_prefill,
)
from models.inkling2_small.ref.kv_int8_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_COMPRESSION_RATIO,
    INT8_QUANT_MAX,
    PAGE_SIZE,
    dequantize_kv_int8,
    gather_paged_kv_int8_for_seq,
    quantize_kv_int8,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)

# Any 128-token Q block at arbitrary unaligned q_start % 128 in 0..127 has its
# near window (0 <= q_pos - kv_pos < 1024) covered by at most 10 contiguous KV pages.
CHUNKED_NEAR_PAGES = REL_EXTENT // PAGE_SIZE + 2  # 10 pages = 1280 cols
CHUNKED_BIAS_COLS = CHUNKED_NEAR_PAGES * PAGE_SIZE  # 1280 = PREFILL_REL_PROJ_COLS


def min_swa_ring_pages(chunk_len: int) -> int:
    """Minimum ring buffer pages so scattering a `chunk_len` chunk never clobbers the 1024 window.

    For arbitrary unaligned `q_start` and chunk length `T_q >= 1`:
      `last_page - first_near_page + 1 <= 9 + ceil(T_q / 128)`.
    Examples: `T_q <= 128 -> 10 pages`, `T_q = 2048 -> 25 pages` (e.g. 32 power-of-2).
    """
    if chunk_len < 0:
        raise ValueError(f"chunk_len must be >= 0, got {chunk_len}")
    if chunk_len == 0:
        return CHUNKED_NEAR_PAGES
    return (CHUNKED_NEAR_PAGES - 1) + math.ceil(chunk_len / PAGE_SIZE)


def _extract_raw_rel_proj(rel_logits_proj: jax.Array) -> jax.Array:
    """Normalize raw `(16, 1024)` or pre-prepared `(16, 1280)` rel_proj to raw `(16, 1024)` f32."""
    if rel_logits_proj.shape == (D_REL, REL_EXTENT):
        return rel_logits_proj.astype(jnp.float32)
    if rel_logits_proj.shape == (D_REL, PREFILL_REL_PROJ_COLS):
        # prepare_rel_proj_prefill layout: [128 zeros | rel_proj[:, ::-1] | 128 zeros]
        return rel_logits_proj[:, PAGE_SIZE : PAGE_SIZE + REL_EXTENT][:, ::-1].astype(jnp.float32)
    raise ValueError(
        f"Expected rel_logits_proj shape {(D_REL, REL_EXTENT)} or "
        f"{(D_REL, PREFILL_REL_PROJ_COLS)}, got {rel_logits_proj.shape}"
    )


def scatter_chunk_kv_pages_int8(
    k_cache_i8: jax.Array,       # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) int8
    k_scales: jax.Array,         # (num_pages, H_kv, PAGE_SIZE) f32
    v_cache_i8: jax.Array,       # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) int8
    v_scales: jax.Array,         # (num_pages, H_kv, PAGE_SIZE) f32
    k_new: jax.Array,            # (B, H_kv, T_q, HEAD_DIM) bf16/f32 OR int8 (with scales)
    v_new: jax.Array,            # (B, H_kv, T_q, HEAD_DIM) bf16/f32 OR int8 (with scales)
    block_tables: jax.Array,     # (B, max_pages) int32
    q_starts: jax.Array,         # (B,) int32
    *,
    q_lens: jax.Array | None = None,        # optional (B,) int32
    ring_pages: int | None = None,          # optional modulo wrap for SWA layers
    k_new_scales: jax.Array | None = None,  # optional (B, H_kv, T_q) f32
    v_new_scales: jax.Array | None = None,  # optional (B, H_kv, T_q) f32
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Quantize (if needed) and scatter a `T_q`-token chunk into paged INT8 KV caches.

    Writes token `t in [0, q_lens[b])` of sequence `b` at absolute position
    `pos = q_starts[b] + t`:
      - `logical_page = pos // PAGE_SIZE`
      - `table_page   = logical_page % ring_pages` (when `ring_pages` is set) else `logical_page`
      - `phys_page    = block_tables[b, table_page]`
      - `page_offset  = pos % PAGE_SIZE`

    Supports arbitrary unaligned `q_starts[b]`, variable-length `q_lens` (padded slots
    `t >= q_lens[b]` are cleanly dropped via out-of-bounds scatter drop and never touch
    existing cache slots), and SWA `ring_pages` wrap-around.
    """
    if k_cache_i8.ndim != 4 or v_cache_i8.ndim != 4:
        raise ValueError(
            f"Expected 4D paged KV caches, got k={k_cache_i8.shape}, v={v_cache_i8.shape}"
        )
    if k_cache_i8.shape != v_cache_i8.shape:
        raise ValueError(
            f"k_cache_i8 shape {k_cache_i8.shape} != v_cache_i8 shape {v_cache_i8.shape}"
        )
    if k_cache_i8.dtype != jnp.int8 or v_cache_i8.dtype != jnp.int8:
        raise ValueError(
            f"Expected int8 KV caches, got k={k_cache_i8.dtype}, v={v_cache_i8.dtype}"
        )
    num_pages, h_kv, page_size, head_dim = k_cache_i8.shape
    expected_scales = (num_pages, h_kv, page_size)
    if k_scales.shape != expected_scales or v_scales.shape != expected_scales:
        raise ValueError(
            f"Expected scale shape {expected_scales}, "
            f"got k_scales={k_scales.shape}, v_scales={v_scales.shape}"
        )
    if k_new.ndim != 4 or v_new.shape != k_new.shape:
        raise ValueError(
            f"Expected 4D matching k_new/v_new (B, H_kv, T_q, D), got {k_new.shape}/{v_new.shape}"
        )
    b_sz, new_h_kv, t_q, new_d = k_new.shape
    if new_h_kv != h_kv or new_d != head_dim:
        raise ValueError(
            f"k_new (H_kv={new_h_kv}, D={new_d}) does not match cache (H_kv={h_kv}, D={head_dim})"
        )
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables shape ({b_sz}, max_pages), got {block_tables.shape}"
        )
    if q_starts.shape != (b_sz,):
        raise ValueError(f"Expected q_starts shape ({b_sz},), got {q_starts.shape}")
    if q_lens is not None and q_lens.shape != (b_sz,):
        raise ValueError(f"Expected q_lens shape ({b_sz},), got {q_lens.shape}")
    if ring_pages is not None:
        if ring_pages <= 0 or ring_pages > block_tables.shape[1]:
            raise ValueError(
                f"ring_pages={ring_pages} must be in [1, max_pages={block_tables.shape[1]}]"
            )

    if (k_new_scales is None) != (v_new_scales is None):
        raise ValueError("Pass either both (k_new_scales, v_new_scales) or neither.")
    if k_new_scales is None:
        if k_new.dtype == jnp.int8 or v_new.dtype == jnp.int8:
            raise ValueError(
                "Received int8 k_new/v_new without k_new_scales/v_new_scales; "
                "pass scales explicitly or pass unquantized bf16/f32 K/V."
            )
        if t_q == 0:
            return k_cache_i8, k_scales, v_cache_i8, v_scales
        k_i8, k_sc, v_i8, v_sc = quantize_kv_int8(k_new, v_new)
    else:
        if k_new_scales.shape != (b_sz, h_kv, t_q) or v_new_scales.shape != (b_sz, h_kv, t_q):
            raise ValueError(
                f"Expected k_new_scales/v_new_scales shape {(b_sz, h_kv, t_q)}, "
                f"got {k_new_scales.shape}/{v_new_scales.shape}"
            )
        if t_q == 0:
            return k_cache_i8, k_scales, v_cache_i8, v_scales
        k_i8 = k_new.astype(jnp.int8)
        v_i8 = v_new.astype(jnp.int8)
        k_sc = k_new_scales.astype(jnp.float32)
        v_sc = v_new_scales.astype(jnp.float32)

    t_offsets = jnp.arange(t_q, dtype=jnp.int32)  # (T_q,)
    positions = q_starts.astype(jnp.int32)[:, None] + t_offsets[None, :]  # (B, T_q)
    logical_pages = positions // page_size
    page_offsets = positions % page_size
    if ring_pages is not None:
        table_pages = logical_pages % jnp.int32(ring_pages)
    else:
        table_pages = logical_pages

    batch_idx = jnp.arange(b_sz, dtype=jnp.int32)[:, None]
    if q_lens is not None:
        valid = t_offsets[None, :] < q_lens.astype(jnp.int32)[:, None]  # (B, T_q)
        safe_table_pages = jnp.where(valid, table_pages, jnp.int32(0))
        safe_offsets = jnp.where(valid, page_offsets, jnp.int32(0))
        phys_pages = jnp.where(
            valid,
            block_tables[batch_idx, safe_table_pages],
            jnp.int32(num_pages),
        )
    else:
        safe_offsets = page_offsets
        phys_pages = block_tables[batch_idx, table_pages]

    head_idx = jnp.arange(h_kv, dtype=jnp.int32)
    # Contiguous advanced indices on axes (0, 1, 2) broadcast to (B, H_kv, T_q) with no transpose.
    # Out-of-bounds phys_pages == num_pages (padded tail tokens) are cleanly dropped.
    new_k_cache_i8 = k_cache_i8.at[
        phys_pages[:, None, :], head_idx[None, :, None], safe_offsets[:, None, :], :
    ].set(k_i8, mode="drop")
    new_k_scales = k_scales.at[
        phys_pages[:, None, :], head_idx[None, :, None], safe_offsets[:, None, :]
    ].set(k_sc, mode="drop")
    new_v_cache_i8 = v_cache_i8.at[
        phys_pages[:, None, :], head_idx[None, :, None], safe_offsets[:, None, :], :
    ].set(v_i8, mode="drop")
    new_v_scales = v_scales.at[
        phys_pages[:, None, :], head_idx[None, :, None], safe_offsets[:, None, :]
    ].set(v_sc, mode="drop")
    return new_k_cache_i8, new_k_scales, new_v_cache_i8, new_v_scales


def rel_chunked_prefill_int8_ref(
    q: jax.Array,               # (B, H_q, T_q, D) bf16
    r: jax.Array,               # (B, H_q, T_q, d_rel) bf16
    rel_logits_proj: jax.Array, # (d_rel, 1024) raw OR (d_rel, 1280) pre-prepared bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, page_size, D) int8
    k_scales: jax.Array,        # (num_pages, H_kv, page_size) f32
    v_cache_i8: jax.Array,      # (num_pages, H_kv, page_size, D) int8
    v_scales: jax.Array,        # (num_pages, H_kv, page_size) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    q_starts: jax.Array,        # (B,) int32
    gate: jax.Array,            # (B, H_q, T_q, D) bf16
    sinks: jax.Array,           # (B, H_q) f32 or bf16
    *,
    q_lens: jax.Array | None = None,  # optional (B,) int32 (defaults to T_q)
    is_local: bool = True,
    ring_pages: int | None = None,
    scale: float | None = None,
) -> jax.Array:
    """Exact pure-JAX FP32 reference for chunked paged INT8 relative-bias prefill + gate_sink.

    - `is_local=True`: sliding window `0 <= q_pos - kv_pos < 1024` with relative bias.
      Supports `ring_pages` modulo wrap so SWA layers work at `q_starts = 291_000+` with
      tiny ring buffers (`O(1)` memory, never materializing `0..q_starts`).
    - `is_local=False`: full global causal attention (`0 <= kv_pos <= q_pos`); relative
      bias for `0 <= dist < 1024`, zero bias for `dist >= 1024`.
    - Variable-length `q_lens`: padded query rows `t >= q_lens[b]` emit exact `0.0` bf16
      and never leak NaN from unused KV slots `kv_pos >= q_starts[b] + q_lens[b]`.
    """
    b_sz, h_q, t_q, d = q.shape
    h_kv = k_cache_i8.shape[1]
    page_size = k_cache_i8.shape[2]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    if ring_pages is not None:
        if not is_local:
            raise ValueError("ring_pages wrap is only supported when is_local=True")
        if ring_pages <= 0 or ring_pages > block_tables.shape[1]:
            raise ValueError(
                f"ring_pages={ring_pages} must be in [1, max_pages={block_tables.shape[1]}]"
            )

    rel_proj_f32 = _extract_raw_rel_proj(rel_logits_proj)
    if t_q == 0:
        return jnp.zeros((b_sz, h_q, 0, d), dtype=jnp.bfloat16)

    t_offsets = jnp.arange(t_q, dtype=jnp.int32)  # (T_q,)
    max_pages = block_tables.shape[1]
    span_pages = min_swa_ring_pages(t_q)
    page_slot_offsets = jnp.arange(page_size, dtype=jnp.int32)

    outs = []
    for b in range(b_sz):
        qs = q_starts[b].astype(jnp.int32)
        ql = jnp.int32(t_q) if q_lens is None else q_lens[b].astype(jnp.int32)
        q_pos = qs + t_offsets  # (T_q,)
        q_valid = t_offsets < ql  # (T_q,)

        if ring_pages is not None:
            # Gather ONLY the active SWA ring window (<= 9 + ceil(T_q/128) pages), O(1) memory!
            min_pos = jnp.maximum(jnp.int32(0), qs - jnp.int32(REL_EXTENT - 1))
            min_page = min_pos // page_size
            logical_pages = min_page + jnp.arange(span_pages, dtype=jnp.int32)  # (span,)
            table_pages = logical_pages % jnp.int32(ring_pages)
            phys_pages = block_tables[b, table_pages]
            k_seq, v_seq = gather_paged_kv_int8_for_seq(
                k_cache_i8, k_scales, v_cache_i8, v_scales, phys_pages
            )
            kv_positions = (
                logical_pages[:, None] * page_size + page_slot_offsets[None, :]
            ).reshape(-1)
        else:
            k_seq, v_seq = gather_paged_kv_int8_for_seq(
                k_cache_i8, k_scales, v_cache_i8, v_scales, block_tables[b]
            )
            kv_positions = jnp.arange(max_pages * page_size, dtype=jnp.int32)

        dist = q_pos[:, None] - kv_positions[None, :]  # (T_q, S)
        in_rel = (dist >= 0) & (dist < REL_EXTENT)
        kv_in_range = (kv_positions >= 0) & (kv_positions < qs + ql)
        if is_local:
            valid = q_valid[:, None] & in_rel & kv_in_range[None, :]
        else:
            valid = q_valid[:, None] & (dist >= 0) & kv_in_range[None, :]

        # Zero out unused/uninitialized KV slots BEFORE matmuls so NaN scales never leak
        kv_used = jnp.any(valid, axis=0)
        k_seq_safe = jnp.where(kv_used[:, None, None], k_seq, jnp.float32(0.0))
        v_seq_safe = jnp.where(kv_used[:, None, None], v_seq, jnp.float32(0.0))
        k_rep = jnp.repeat(k_seq_safe, gqa, axis=1)  # (S, H_q, D)
        v_rep = jnp.repeat(v_seq_safe, gqa, axis=1)  # (S, H_q, D)

        q_b = q[b].astype(jnp.float32)  # (H_q, T_q, D)
        r_b = r[b].astype(jnp.float32)  # (H_q, T_q, d_rel)
        logits = jnp.einsum("htd,shd->hts", q_b, k_rep) * sm_scale

        bias_table = jnp.einsum("htr,rd->htd", r_b, rel_proj_f32)  # (H_q, T_q, 1024)
        clamped = jnp.clip(dist, 0, REL_EXTENT - 1)  # (T_q, S)
        gathered_bias = jnp.take_along_axis(bias_table, clamped[None, :, :], axis=-1)
        rel_bias = jnp.where(in_rel[None, :, :], gathered_bias, jnp.float32(0.0))
        logits = jnp.where(valid[None, :, :], logits + rel_bias, jnp.float32(-1e30))

        m = jnp.max(logits, axis=-1, keepdims=True)  # (H_q, T_q, 1)
        exp_l = jnp.where(valid[None, :, :], jnp.exp(logits - m), jnp.float32(0.0))
        denom = jnp.sum(exp_l, axis=-1, keepdims=True)
        safe_denom = jnp.where(q_valid[None, :, None], denom, jnp.float32(1.0))
        lse = jnp.where(q_valid[None, :, None], m + jnp.log(safe_denom), jnp.float32(0.0))
        probs = jnp.where(q_valid[None, :, None], exp_l / safe_denom, jnp.float32(0.0))
        attn_out = jnp.einsum("hts,shd->htd", probs, v_rep)

        g_b = gate[b].astype(jnp.float32)
        s_b = sinks[b].astype(jnp.float32)[:, None, None]
        out_b = attn_out * jax.nn.sigmoid(g_b) * jax.nn.sigmoid(lse - s_b)
        out_b = jnp.where(q_valid[None, :, None], out_b, jnp.float32(0.0))
        outs.append(out_b.astype(jnp.bfloat16))

    return jnp.stack(outs, axis=0)


# ---------------------------------------------------------------------------
# Standard /maxkernel entry points (4-chip TPU v5p per-chip TP=4: 12Q / 2KV)
# ---------------------------------------------------------------------------
def computation(
    q,
    r,
    rel_logits_proj,
    k_cache_i8,
    k_scales,
    v_cache_i8,
    v_scales,
    block_tables,
    q_starts,
    gate,
    sinks,
):
    """Default /maxkernel entrypoint: global chunked paged INT8 prefill + fused gate_sink."""
    return rel_chunked_prefill_int8_ref(
        q,
        r,
        rel_logits_proj,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        block_tables,
        q_starts,
        gate,
        sinks,
        is_local=False,
    )


def local_computation(
    q,
    r,
    rel_logits_proj,
    k_cache_i8,
    k_scales,
    v_cache_i8,
    v_scales,
    block_tables,
    q_starts,
    gate,
    sinks,
):
    """/maxkernel entrypoint: local sliding-window (1024) chunked paged INT8 prefill + gate_sink."""
    return rel_chunked_prefill_int8_ref(
        q,
        r,
        rel_logits_proj,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        block_tables,
        q_starts,
        gate,
        sinks,
        is_local=True,
    )


def get_inputs(
    batch_size: int = 1,
    chunk_len: int = 256,
    prefix_len: int = 1024,
    max_pages: int = 16,
    seed: int = 0,
):
    """Realistic 4-chip TPU v5p per-chip Inkling 2 Small chunked INT8 prefill inputs (12Q / 2KV)."""
    required_pages = math.ceil((prefix_len + chunk_len) / PAGE_SIZE)
    if max_pages < required_pages:
        max_pages = required_pages
    rng = np.random.default_rng(seed)
    num_pages = batch_size * max_pages

    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, chunk_len, HEAD_DIM)),
        jnp.bfloat16,
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, Q_HEADS_PER_CHIP, chunk_len, D_REL)),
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
    q_starts = jnp.full((batch_size,), prefix_len, dtype=jnp.int32)
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, chunk_len, HEAD_DIM)),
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
        block_tables,
        q_starts,
        gate,
        sinks,
    )


def get_local_inputs(
    batch_size: int = 1,
    chunk_len: int = 256,
    prefix_len: int = 1024,
    max_pages: int = 16,
    seed: int = 0,
):
    """Realistic 4-chip TPU v5p local sliding-window chunked INT8 prefill inputs."""
    return get_inputs(
        batch_size=batch_size,
        chunk_len=chunk_len,
        prefix_len=prefix_len,
        max_pages=max_pages,
        seed=seed,
    )


__all__ = [
    "BF16_KV_BYTES_PER_HEAD_TOKEN",
    "CHUNKED_BIAS_COLS",
    "CHUNKED_NEAR_PAGES",
    "INT8_KV_BYTES_PER_HEAD_TOKEN",
    "INT8_KV_COMPRESSION_RATIO",
    "INT8_QUANT_MAX",
    "PAGE_SIZE",
    "PREFILL_BKV",
    "PREFILL_BQ",
    "PREFILL_REL_PROJ_COLS",
    "computation",
    "dequantize_kv_int8",
    "get_inputs",
    "get_local_inputs",
    "local_computation",
    "min_swa_ring_pages",
    "prepare_rel_proj_prefill",
    "quantize_kv_int8",
    "rel_chunked_prefill_int8_ref",
    "scatter_chunk_kv_pages_int8",
]
