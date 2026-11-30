"""Pure-JAX references & helpers for 291K+ INT8 Split-K Global Decode and O(1) SWA Ring Decode.

Extends Inkling 2 Small INT8 paged KV decode (`models/inkling2_small/ref/kv_int8_attention.py`)
and BF16 Split-K (`models/inkling2_small/ref/splitk_far_attention.py`) for 291K-512K Claude Code
sessions on 4-chip TPU v5p (TP=4: 12 Q / 2 KV heads, GQA=6, D=128, d_rel=16, rel_extent=1024,
page_size=128):

  1. `choose_num_splits_long_ctx`:
     - Extends Split-K up to `num_splits = 32` (`{1, 2, 4, 8, 16, 32}`) with `target_programs = 64`
       and `min_pages_per_split = 32` (~1.03 MiB INT8 KV+scales per KV head per split), so
       `B=1..16` at 291K-512K saturates both v5p TensorCores and 2,765 GB/s HBM3.

  2. `far_paged_decode_splitk_int8_ref` & `global_splitk_paged_decode_int8_ref`:
     - Exact pure-JAX FP32 references for INT8 Split-K far decode (`dist >= 1024`) and full
       global-layer Split-K decode (near + Split-K far + fused LSE merge + gated attention sink).
     - NaN-safe on uninitialized / poisoned scale slots beyond `seq_len`.

  3. `scatter_swa_ring_kv_int8` & `rel_paged_near_ring_decode_int8_ref`:
     - O(1)-memory sliding-window ring buffer (`RING_PAGES = 9` = 1,152 tokens per sequence per
       SWA layer, configurable `ring_pages >= 9`): logical page `lp = pos // 128` maps to ring
       slot `lp % ring_pages`, so `swa_block_tables` stays `(B, 9)` even at `seq_len = 291,000`
       or `1,000,000+` -> `24.33 MB/chip` across all 40 SWA layers at `B=1`!

  4. `/maxkernel` entry points: `computation`, `get_inputs`, `swa_ring_computation`,
     `get_swa_ring_inputs`.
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
    dequantize_kv_int8,
    gather_paged_kv_int8_for_seq,
    global_paged_decode_int8_ref,
    quantize_kv_int8,
    rel_paged_decode_int8_ref,
)
from models.inkling2_small.ref.rel_paged_attention import (
    NUM_NEAR_PAGES,
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    apply_gate_sink,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.ref.splitk_far_attention import (
    splitk_merge_gate_sink_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)

# SWA ring buffer holds 9 pages (1,152 tokens) per sequence -> exact 1024-token window without
# page-slot collision even when q_pos % 128 == 0.
RING_PAGES = NUM_NEAR_PAGES  # 9

# Long-context INT8 Split-K heuristic constants (TPU v5p: 2 TensorCores, 2,765 GB/s HBM3)
ALLOWED_NUM_SPLITS_LONG_CTX = (1, 2, 4, 8, 16, 32)
DEFAULT_LONG_CTX_TARGET_PROGRAMS = 64
# 32 pages * 128 tok * 264 B = 1,081,344 B (~1.03 MiB INT8 KV+scales/head), matching BF16's 1 MiB
DEFAULT_LONG_CTX_MIN_PAGES_PER_SPLIT = 32


def choose_num_splits_long_ctx(
    batch_size: int,
    max_seq_len: int,
    h_kv: int = KV_HEADS_PER_CHIP,
    *,
    target_programs: int = DEFAULT_LONG_CTX_TARGET_PROGRAMS,
    min_pages_per_split: int = DEFAULT_LONG_CTX_MIN_PAGES_PER_SPLIT,
    max_splits: int = 32,
) -> int:
    """Pick Split-K factor in `{1, 2, 4, 8, 16, 32}` for 291K-512K INT8 decode on TPU v5p.

    Balances two constraints on a single TPU v5p chip (dual TensorCore, 2,765 GB/s HBM3):
      - Concurrency: aim for up to `target_programs` (default 64, 32 per TensorCore) parallel
        grid programs across `(B, H_kv, num_splits)` so `B=1..16` saturates HBM3 bandwidth.
      - DMA amortization: keep at least `min_pages_per_split` (default 32 pages = 4,096 tokens
        = ~1.03 MiB INT8 KV+scales per KV head) per split so async DMAs amortize split launch
        and partial-merge traffic.

    Examples (`h_kv=2`):
      - `B=1,  ctx <= 8,192`   -> 1
      - `B=1,  ctx = 16,384`   -> 2
      - `B=1,  ctx = 32,768`   -> 4
      - `B=1,  ctx = 65,536`   -> 8
      - `B=1,  ctx = 131,072`  -> 16
      - `B=1,  ctx = 291,000`  -> 32
      - `B=1,  ctx = 294,912`  -> 32
      - `B=1,  ctx = 524,288`  -> 32
      - `B=2,  ctx = 294,912`  -> 16
      - `B=4,  ctx = 294,912`  -> 8
      - `B=8,  ctx = 294,912`  -> 4
      - `B=16, ctx = 294,912`  -> 2
      - `B=16, ctx = 524,288`  -> 2
      - `B=32, ctx = 294,912`  -> 1
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if h_kv <= 0:
        raise ValueError(f"h_kv must be positive, got {h_kv}")
    if max_splits not in ALLOWED_NUM_SPLITS_LONG_CTX:
        raise ValueError(
            f"max_splits must be in {ALLOWED_NUM_SPLITS_LONG_CTX}, got {max_splits}"
        )
    if min_pages_per_split <= 0 or target_programs <= 0:
        raise ValueError("min_pages_per_split and target_programs must be positive")

    far_tokens = max(0, int(max_seq_len) - REL_EXTENT)
    max_far_pages = (far_tokens + PAGE_SIZE - 1) // PAGE_SIZE
    if max_far_pages < 2 * min_pages_per_split:
        return 1

    base_programs = batch_size * h_kv
    splits_for_concurrency = target_programs // base_programs
    splits_for_pages = max_far_pages // min_pages_per_split
    raw = min(max_splits, splits_for_concurrency, splits_for_pages)
    if raw <= 1:
        return 1

    # Floor to nearest power of 2 in ALLOWED_NUM_SPLITS_LONG_CTX
    return 1 << (raw.bit_length() - 1)


def far_paged_decode_splitk_int8_ref(
    q: jax.Array,               # (B, H_q, D) bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, page_size, D) int8
    k_scales: jax.Array,        # (num_pages, H_kv, page_size) f32
    v_cache_i8: jax.Array,      # (num_pages, H_kv, page_size, D) int8
    v_scales: jax.Array,        # (num_pages, H_kv, page_size) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    num_splits: int,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact pure-JAX FP32 reference for INT8 Split-K far-context paged decode (`dist >= 1024`).

    Partitions `[0, num_far_pages)` evenly across `split_idx in 0..num_splits-1`:
      - `pages_per_split = (num_far_pages + num_splits - 1) // num_splits`
      - `p_start = min(split_idx * pages_per_split, num_far_pages)`
      - `p_end = min(split_idx * pages_per_split + pages_per_split, num_far_pages)`

    Empty splits (`p_start >= p_end`, e.g., `seq_len <= 1024` or fewer far pages than splits)
    emit `out_part = 0.0` and `lse_part = -inf`. Invalid/uninitialized scale slots beyond
    `far_end` are masked before matmuls so poisoned NaN scales never leak.

    Returns:
      `(out_parts_f32 (B, H_q, num_splits, D), lse_parts_f32 (B, H_q, num_splits))`.
    """
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    b_sz, h_q, d = q.shape
    h_kv = k_cache_i8.shape[1]
    page_size = k_cache_i8.shape[2]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    max_len = block_tables.shape[1] * page_size
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)

    batch_outs = []
    batch_lses = []
    for b in range(b_sz):
        k_seq, v_seq = gather_paged_kv_int8_for_seq(
            k_cache_i8, k_scales, v_cache_i8, v_scales, block_tables[b]
        )
        seq_len = seq_lens[b]
        far_end = seq_len - 1 - REL_EXTENT
        num_far_tokens = jnp.maximum(jnp.int32(0), seq_len - REL_EXTENT)
        num_far_pages = (num_far_tokens + page_size - 1) // page_size
        pages_per_split = (num_far_pages + num_splits - 1) // num_splits

        # Mask out invalid KV rows (> far_end) before matmuls so NaN-poisoned scales never leak
        valid_far = (kv_positions >= 0) & (kv_positions <= far_end)
        k_seq_safe = jnp.where(valid_far[:, None, None], k_seq, jnp.float32(0.0))
        v_seq_safe = jnp.where(valid_far[:, None, None], v_seq, jnp.float32(0.0))
        k_rep = jnp.repeat(k_seq_safe, gqa, axis=1)  # (max_len, H_q, D) f32
        v_rep = jnp.repeat(v_seq_safe, gqa, axis=1)  # (max_len, H_q, D) f32

        q_b = q[b].astype(jnp.float32)
        logits_all = jnp.einsum("hd,shd->hs", q_b, k_rep) * sm_scale  # (H_q, max_len)

        split_outs = []
        split_lses = []
        for s in range(num_splits):
            p_start_raw = s * pages_per_split
            p_end = jnp.minimum(p_start_raw + pages_per_split, num_far_pages)
            p_start = jnp.minimum(p_start_raw, p_end)
            has_part = p_start < p_end

            tok_start = p_start * page_size
            tok_end_excl = jnp.minimum(p_end * page_size, far_end + 1)
            valid = has_part & (kv_positions >= tok_start) & (kv_positions < tok_end_excl)

            logits = jnp.where(valid[None, :], logits_all, -1e30)
            m = jnp.max(logits, axis=-1)
            exp_l = jnp.where(valid[None, :], jnp.exp(logits - m[:, None]), 0.0)
            denom = jnp.sum(exp_l, axis=-1)
            safe_denom = jnp.where(has_part, denom, 1.0)
            lse_s = jnp.where(has_part, m + jnp.log(safe_denom), -jnp.inf)
            probs = jnp.where(has_part, exp_l / safe_denom[:, None], 0.0)
            out_s = jnp.einsum("hs,shd->hd", probs, v_rep)

            split_outs.append(out_s)
            split_lses.append(lse_s)

        batch_outs.append(jnp.stack(split_outs, axis=1))  # (H_q, num_splits, D)
        batch_lses.append(jnp.stack(split_lses, axis=1))  # (H_q, num_splits)

    return jnp.stack(batch_outs, axis=0), jnp.stack(batch_lses, axis=0)


def global_splitk_paged_decode_int8_ref(
    q: jax.Array,               # (B, H_q, D) bf16
    r: jax.Array,               # (B, H_q, d_rel) bf16
    rel_logits_proj: jax.Array, # (d_rel, 1024) bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, page_size, D) int8
    k_scales: jax.Array,        # (num_pages, H_kv, page_size) f32
    v_cache_i8: jax.Array,      # (num_pages, H_kv, page_size, D) int8
    v_scales: jax.Array,        # (num_pages, H_kv, page_size) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    gate: jax.Array,            # (B, H_q, D) bf16
    sinks: jax.Array,           # (B, H_q) f32
    *,
    num_splits: int | None = None,
    scale: float | None = None,
) -> jax.Array:
    """End-to-end Split-K pure-JAX reference for global-layer INT8 paged decode + gate_sink."""
    b_sz = q.shape[0]
    h_kv = k_cache_i8.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(
            b_sz, block_tables.shape[1] * k_cache_i8.shape[2], h_kv=h_kv
        )

    out_near, lse_near = rel_paged_decode_int8_ref(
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
        is_local=True,
        apply_sink=False,
        scale=scale,
    )
    out_parts, lse_parts = far_paged_decode_splitk_int8_ref(
        q,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        block_tables,
        seq_lens,
        num_splits=num_splits,
        scale=scale,
    )
    return splitk_merge_gate_sink_ref(out_near, lse_near, out_parts, lse_parts, gate, sinks)


# ---------------------------------------------------------------------------
# O(1)-Memory SWA Ring-Buffer INT8 Scatter & Decode Reference
# ---------------------------------------------------------------------------
def scatter_swa_ring_kv_int8(
    k_cache_i8: jax.Array,        # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) int8
    k_scales: jax.Array,          # (num_pages, H_kv, PAGE_SIZE) float32
    v_cache_i8: jax.Array,        # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) int8
    v_scales: jax.Array,          # (num_pages, H_kv, PAGE_SIZE) float32
    k_new: jax.Array,             # (B, H_kv, HEAD_DIM) bf16/f32 OR int8 (with scales)
    v_new: jax.Array,             # (B, H_kv, HEAD_DIM) bf16/f32 OR int8 (with scales)
    swa_block_tables: jax.Array,  # (B, ring_pages) int32, ring_pages >= 9
    positions: jax.Array,         # (B,) int32 (any logical position: 0 .. 1,000,000+)
    *,
    k_new_scale: jax.Array | None = None,  # optional (B, H_kv) float32
    v_new_scale: jax.Array | None = None,  # optional (B, H_kv) float32
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Quantize (if needed) and scatter decode K/V into an O(1) SWA ring-buffer INT8 cache.

    Maps logical token position `pos` to:
      - `ring_slot = (pos // page_size) % ring_pages`
      - `phys_page = swa_block_tables[b, ring_slot]`
      - `page_offset = pos % page_size`

    Because `ring_pages >= 9` (default `RING_PAGES = 9`, 1,152 slots), writing `pos` never
    clobbers any token within the active 1,024-token sliding window `[pos - 1023, pos]`, even
    at `pos = 291,000` or `1,000,000+`, keeping SWA memory strictly O(1) in sequence length.
    """
    if swa_block_tables.ndim != 2:
        raise ValueError(
            f"Expected 2D swa_block_tables (B, ring_pages), got {swa_block_tables.shape}"
        )
    ring_pages = swa_block_tables.shape[1]
    if ring_pages < RING_PAGES:
        raise ValueError(
            f"swa_block_tables requires ring_pages >= {RING_PAGES} to hold a {REL_EXTENT}-token "
            f"sliding window without page collision, got {ring_pages}"
        )
    if (k_new_scale is None) != (v_new_scale is None):
        raise ValueError("Pass either both (k_new_scale, v_new_scale) or neither.")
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

    b_sz, h_kv, _ = k_i8.shape
    page_size = k_cache_i8.shape[2]
    logical_pages = positions // page_size
    ring_slots = logical_pages % ring_pages
    page_offsets = positions % page_size
    batch_idx = jnp.arange(b_sz, dtype=jnp.int32)
    phys_pages = swa_block_tables[batch_idx, ring_slots]  # (B,) int32
    head_idx = jnp.arange(h_kv, dtype=jnp.int32)

    new_k_cache_i8 = k_cache_i8.at[
        phys_pages[:, None], head_idx[None, :], page_offsets[:, None], :
    ].set(k_i8)
    new_k_scales = k_scales.at[
        phys_pages[:, None], head_idx[None, :], page_offsets[:, None]
    ].set(k_sc)
    new_v_cache_i8 = v_cache_i8.at[
        phys_pages[:, None], head_idx[None, :], page_offsets[:, None], :
    ].set(v_i8)
    new_v_scales = v_scales.at[
        phys_pages[:, None], head_idx[None, :], page_offsets[:, None]
    ].set(v_sc)
    return new_k_cache_i8, new_k_scales, new_v_cache_i8, new_v_scales


def rel_paged_near_ring_decode_int8_ref(
    q: jax.Array,                     # (B, H_q, D) bf16
    r: jax.Array,                     # (B, H_q, d_rel) bf16
    rel_logits_proj: jax.Array,       # (d_rel, 1024) bf16
    k_cache_i8: jax.Array,            # (num_pages, H_kv, page_size, D) int8
    k_scales: jax.Array,              # (num_pages, H_kv, page_size) f32
    v_cache_i8: jax.Array,            # (num_pages, H_kv, page_size, D) int8
    v_scales: jax.Array,              # (num_pages, H_kv, page_size) f32
    swa_block_tables: jax.Array,      # (B, ring_pages) int32, ring_pages >= 9
    seq_lens: jax.Array,              # (B,) int32 (any length: 1 .. 1,000,000+)
    gate: jax.Array | None = None,    # (B, H_q, D) bf16 (required if apply_sink=True)
    sinks: jax.Array | None = None,   # (B, H_q) f32 (required if apply_sink=True)
    *,
    apply_sink: bool = True,
    scale: float | None = None,
):
    """Exact pure-JAX FP32 reference for O(1) SWA ring-buffer INT8 paged decode + relative bias.

    Gathers ONLY the 9 active ring pages `[q_page - 8 .. q_page]` mapped modulo `ring_pages`,
    so it runs in O(1) memory and compute even at `seq_len = 291,000` or `1,000,000+`.

    Returns:
      - If `apply_sink=True`: gated bf16 `(B, H_q, D)`.
      - If `apply_sink=False`: `(out_f32 (B, H_q, D), lse_f32 (B, H_q))`.
    """
    if swa_block_tables.ndim != 2 or swa_block_tables.shape[1] < RING_PAGES:
        raise ValueError(
            f"Expected swa_block_tables (B, ring_pages) with ring_pages >= {RING_PAGES}, "
            f"got {swa_block_tables.shape}"
        )
    if apply_sink and (gate is None or sinks is None):
        raise ValueError("apply_sink=True requires both gate and sinks")

    b_sz, h_q, d = q.shape
    h_kv = k_cache_i8.shape[1]
    page_size = k_cache_i8.shape[2]
    ring_pages = swa_block_tables.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    p_offsets = jnp.arange(NUM_NEAR_PAGES, dtype=jnp.int32)
    slot_offsets = jnp.arange(NUM_NEAR_PAGES * page_size, dtype=jnp.int32)

    outs = []
    lses = []
    for b in range(b_sz):
        q_pos = seq_lens[b] - 1
        q_page = q_pos // page_size
        first_page_base = q_page - (NUM_NEAR_PAGES - 1)
        logical_pages = jnp.maximum(jnp.int32(0), first_page_base + p_offsets)
        ring_slots = logical_pages % ring_pages
        phys_pages = swa_block_tables[b, ring_slots]  # (9,) int32

        k_seq, v_seq = gather_paged_kv_int8_for_seq(
            k_cache_i8, k_scales, v_cache_i8, v_scales, phys_pages
        )  # (9 * 128, H_kv, D) f32

        kv_positions = first_page_base * page_size + slot_offsets  # (1152,) int32
        dist = q_pos - kv_positions
        valid = (kv_positions >= 0) & (dist >= 0) & (dist < REL_EXTENT)

        # Mask out invalid / stale slots before matmuls so NaN scales never leak
        k_seq_safe = jnp.where(valid[:, None, None], k_seq, jnp.float32(0.0))
        v_seq_safe = jnp.where(valid[:, None, None], v_seq, jnp.float32(0.0))
        k_rep = jnp.repeat(k_seq_safe, gqa, axis=1)
        v_rep = jnp.repeat(v_seq_safe, gqa, axis=1)

        q_b = q[b].astype(jnp.float32)
        r_b = r[b].astype(jnp.float32)

        logits = jnp.einsum("hd,shd->hs", q_b, k_rep) * sm_scale
        bias_table = jnp.dot(r_b, rel_logits_proj.astype(jnp.float32))  # (H_q, 1024)
        clamped = jnp.clip(dist, 0, REL_EXTENT - 1)
        rel_bias = jnp.where(valid[None, :], bias_table[:, clamped], 0.0)
        logits = jnp.where(valid[None, :], logits + rel_bias, -1e30)

        m = jnp.max(logits, axis=-1)
        exp_l = jnp.where(valid[None, :], jnp.exp(logits - m[:, None]), 0.0)
        denom = jnp.sum(exp_l, axis=-1)
        lse = m + jnp.log(denom)
        probs = exp_l / denom[:, None]
        out_b = jnp.einsum("hs,shd->hd", probs, v_rep)

        outs.append(out_b)
        lses.append(lse)

    out_all = jnp.stack(outs, axis=0)
    lse_all = jnp.stack(lses, axis=0)
    if apply_sink:
        assert gate is not None and sinks is not None
        return apply_gate_sink(out_all, gate, lse_all, sinks)
    return out_all, lse_all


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
    seq_lens,
    gate,
    sinks,
):
    """Default /maxkernel entrypoint: global-layer INT8 Split-K paged decode + gate_sink."""
    return global_splitk_paged_decode_int8_ref(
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


def get_inputs(batch_size: int = 1, max_pages: int = 256, seed: int = 0):
    """Realistic 4-chip TPU v5p long-context global INT8 Split-K decode inputs (12Q / 2KV)."""
    rng = np.random.default_rng(seed)
    num_pages = batch_size * max_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16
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
    low = max(1, (max_pages * PAGE_SIZE) // 2)
    seq_lens = jnp.asarray(
        rng.integers(low, max_pages * PAGE_SIZE + 1, size=(batch_size,)), jnp.int32
    )
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(batch_size, Q_HEADS_PER_CHIP)), jnp.float32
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
    """/maxkernel entrypoint: O(1)-memory SWA ring-buffer INT8 paged decode + gate_sink."""
    return rel_paged_near_ring_decode_int8_ref(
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
        apply_sink=True,
    )


def get_swa_ring_inputs(
    batch_size: int = 4,
    ring_pages: int = RING_PAGES,
    seq_len_min: int = 1,
    seq_len_max: int = 291_000,
    seed: int = 0,
):
    """O(1)-memory SWA ring-buffer INT8 decode inputs at arbitrary context lengths up to 291K+."""
    if ring_pages < RING_PAGES:
        raise ValueError(f"ring_pages must be >= {RING_PAGES}, got {ring_pages}")
    rng = np.random.default_rng(seed)
    num_pages = batch_size * ring_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16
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
        rng.integers(seq_len_min, seq_len_max + 1, size=(batch_size,)), jnp.int32
    )
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(batch_size, Q_HEADS_PER_CHIP)), jnp.float32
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
    "DEFAULT_LONG_CTX_MIN_PAGES_PER_SPLIT",
    "DEFAULT_LONG_CTX_TARGET_PROGRAMS",
    "INT8_KV_BYTES_PER_HEAD_TOKEN",
    "INT8_KV_COMPRESSION_RATIO",
    "NUM_NEAR_PAGES",
    "PAGE_SIZE",
    "REL_PROJ_ALIGNED_COLS",
    "RING_PAGES",
    "apply_gate_sink",
    "choose_num_splits_long_ctx",
    "computation",
    "dequantize_kv_int8",
    "far_paged_decode_splitk_int8_ref",
    "get_inputs",
    "get_swa_ring_inputs",
    "global_paged_decode_int8_ref",
    "global_splitk_paged_decode_int8_ref",
    "prepare_rel_proj_rev_padded",
    "quantize_kv_int8",
    "rel_paged_near_ring_decode_int8_ref",
    "scatter_swa_ring_kv_int8",
    "splitk_merge_gate_sink_ref",
    "swa_ring_computation",
]
