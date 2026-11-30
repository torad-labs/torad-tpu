"""Pallas TPU v5p MegaCore 291K+ INT8 Split-K Global Decode & O(1) SWA Ring-Buffer Decode.

Closes the two critical 291K-512K Claude Code gaps for Inkling 2 Small on 4-chip TPU `v5p-8`
(`TP=4: 12 Q / 2 KV heads, GQA=6, D=128, d_rel=16, rel_extent=1024, page_size=128`):

  1. Fused INT8 Split-K Far Decode + Global Wrapper (`far_paged_decode_splitk_int8_pallas`,
     `global_splitk_paged_decode_int8_pallas`, `choose_num_splits_long_ctx`):
       - Combines zero-padding symmetric INT8 paged KV (`(num_pages, H_kv, 128, 128) int8` +
         `(num_pages, H_kv, 128) f32` scales, 264 B/tok/head = 1.939x less HBM3 than BF16) with
         all-parallel Split-K (`grid = (B, H_kv, num_splits)`, `dimension_semantics = ("parallel",
         "parallel", "parallel")`), double-buffered async KV + scale DMAs, 6:1 GQA head reuse,
         deferred `k_scale`/`v_scale` (zero `(128, 128)` dequant multiplies!), and zero DMAs on
         empty splits (`out_part = 0.0, lse_part = -inf`).
       - **SMEM-Safe Per-Batch Page Table Streaming**: TPU v5p SMEM is 1.00 MiB, so prefetching
         the full `(B, max_pages)` `block_tables` table into SMEM overflows at `B=64, max_pages=4096`
         (1024 KiB). Instead, `block_tables` lives in `pltpu.HBM` and each active program DMAs ONLY
         its sequence's single row (`max_pages * 4 B` = 10 KiB @ 291K, 16 KiB @ 512K) into SMEM —
         strictly O(max_pages) SMEM independent of `B`, while empty splits skip even the page-table
         DMA!
       - `return_packed=True` emits native 4096 B `(B, H_kv, num_splits, 8, 128)` f32 tiles wired
         directly into `splitk_merge_gate_sink_pallas` (`temp = 0 B` merge!).
       - `choose_num_splits_long_ctx` extends up to `num_splits = 32` for 291K-512K contexts so
         `B=1..16` saturates both v5p TensorCores and 2,765 GB/s HBM3.

  2. O(1)-Memory SWA Ring-Buffer INT8 Decode (`rel_paged_near_ring_decode_int8_pallas` +
     `scatter_swa_ring_kv_int8`):
       - 40 of 48 Inkling 2 Small layers use `sliding_window_size = 1024`. With a `RING_PAGES = 9`
         (1,152-slot) ring buffer per sequence per SWA layer (configurable `ring_pages >= 9`),
         logical page `lp = pos // 128` maps to ring slot `lp % ring_pages`.
       - `swa_block_tables` stays `(B, 9)` even at `seq_len = 291,000` or `1,000,000+` -> strictly
         **O(1) 24.33 MB/chip** across all 40 SWA layers at `B=1` regardless of context length!
       - Exact `rel_proj_rev_pad` 1-roll zero-gather relative bias, deferred `k_scale`/`v_scale`,
         NaN-safe stale/unused slot masking, and fused `gate_sink`.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.kernels.splitk_far_attention import (
    splitk_merge_gate_sink_pallas,
)
from models.inkling2_small.ref.rel_paged_attention import (
    NUM_NEAR_PAGES,
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.ref.splitk_int8_attention import (
    ALLOWED_NUM_SPLITS_LONG_CTX,
    RING_PAGES,
    choose_num_splits_long_ctx,
    scatter_swa_ring_kv_int8,
)
from models.inkling2_small.spec import D_REL, HEAD_DIM, REL_EXTENT

LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def _validate_int8_kv_cache(
    q: jax.Array,
    k_cache_i8: jax.Array,
    k_scales: jax.Array,
    v_cache_i8: jax.Array,
    v_scales: jax.Array,
) -> tuple[int, int, int, int]:
    """Validate shapes/dtypes of INT8 paged KV cache and return `(B, H_q, H_kv, gqa)`."""
    b_sz, h_q, d = q.shape
    if d != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
    if k_cache_i8.ndim != 4 or v_cache_i8.ndim != 4:
        raise ValueError(
            f"Expected 4D (num_pages, H_kv, {PAGE_SIZE}, {HEAD_DIM}) KV caches, "
            f"got {k_cache_i8.shape} and {v_cache_i8.shape}"
        )
    if k_cache_i8.shape != v_cache_i8.shape:
        raise ValueError(
            f"k_cache_i8 shape {k_cache_i8.shape} != v_cache_i8 shape {v_cache_i8.shape}"
        )
    if k_cache_i8.dtype != jnp.int8 or v_cache_i8.dtype != jnp.int8:
        raise ValueError(
            f"Expected int8 KV caches, got k={k_cache_i8.dtype}, v={v_cache_i8.dtype}"
        )
    num_pages, h_kv, page_size, kv_d = k_cache_i8.shape
    if page_size != PAGE_SIZE or kv_d != HEAD_DIM:
        raise ValueError(
            f"Expected page_size={PAGE_SIZE}, head_dim={HEAD_DIM}, "
            f"got page_size={page_size}, head_dim={kv_d}"
        )
    expected_scale_shape = (num_pages, h_kv, PAGE_SIZE)
    if k_scales.shape != expected_scale_shape or v_scales.shape != expected_scale_shape:
        raise ValueError(
            f"Expected scale shape {expected_scale_shape}, "
            f"got k_scales={k_scales.shape}, v_scales={v_scales.shape}"
        )
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    gqa = h_q // h_kv
    if gqa > 8:
        raise ValueError(f"gqa={gqa} > 8 not supported in single-VREG tile path")
    return b_sz, h_q, h_kv, gqa


def _resolve_rel_proj_rev_pad(rel_proj: jax.Array) -> jax.Array:
    if rel_proj.shape == (D_REL, REL_PROJ_ALIGNED_COLS):
        return rel_proj.astype(jnp.bfloat16)
    if rel_proj.shape == (D_REL, REL_EXTENT):
        return prepare_rel_proj_rev_padded(rel_proj)
    raise ValueError(
        f"Expected rel_proj shape {(D_REL, REL_PROJ_ALIGNED_COLS)} or "
        f"{(D_REL, REL_EXTENT)}, got {rel_proj.shape}"
    )


def _pad_gqa_to_8(x: jax.Array, b_sz: int, h_kv: int, gqa: int, last_dim: int) -> jax.Array:
    x_g = x.reshape(b_sz, h_kv, gqa, last_dim)
    pad_gqa = 8 - gqa
    if pad_gqa > 0:
        x_g = jnp.pad(x_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
    return x_g


# ===========================================================================
# 1. Fused INT8 Split-K Far-Context Paged Decode (`dist >= 1024`)
# ===========================================================================
def _far_paged_decode_splitk_int8_kernel(
    # SMEM scalar prefetch: ONLY seq_lens (B * 4 B) -> never overflows SMEM at large B * max_pages!
    seq_lens_smem,      # (B,) int32
    # VMEM BlockSpec input
    q_ref,              # (8, 128) bf16
    # HBM page table + INT8 paged KV caches + per-token FP32 scales
    block_tables_hbm,   # (B, max_pages) int32
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    # VMEM BlockSpec outputs (native 4096 B (8, 128) f32 tiles per split)
    out_part_ref,       # (8, 128) f32
    lse_part_ref,       # (8, 128) f32 (broadcast per-head split LSE, -inf when empty)
    # Per-batch SMEM page-table row + DMA semaphore (O(max_pages) SMEM: 10 KiB @ 291K, 16 KiB @ 512K)
    bt_row_smem,        # (max_pages,) int32
    bt_sem,             # DMA semaphore
    # Scratch VMEM double buffers + DMA semaphores
    k_vmem,             # (2, 128, 128) int8
    v_vmem,             # (2, 128, 128) int8
    ks_vmem,            # (2, 128) f32
    vs_vmem,            # (2, 128) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    ks_sems,            # DMA semaphore (2,)
    vs_sems,            # DMA semaphore (2,)
    *,
    num_splits: int,
    sm_scale: float,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    split_idx = pl.program_id(2)

    seq_len = seq_lens_smem[b]
    far_end = seq_len - 1 - REL_EXTENT
    num_far_tokens = jnp.maximum(jnp.int32(0), seq_len - REL_EXTENT)
    num_far_pages = (num_far_tokens + PAGE_SIZE - 1) >> 7

    if num_splits == 1:
        pages_per_split = num_far_pages
    elif (num_splits & (num_splits - 1)) == 0:
        split_shift = num_splits.bit_length() - 1
        pages_per_split = (num_far_pages + (num_splits - 1)) >> split_shift
    else:
        pages_per_split = (num_far_pages + (num_splits - 1)) // num_splits

    p_start_raw = split_idx * pages_per_split
    p_end = jnp.minimum(p_start_raw + pages_per_split, num_far_pages)
    p_start = jnp.minimum(p_start_raw, p_end)
    has_part = p_start < p_end

    q_tile = q_ref[...]  # (8, 128) bf16

    def _start_kv_dma(p_idx):
        phys_page = bt_row_smem[p_idx]
        slot = p_idx & 1
        pltpu.make_async_copy(
            k_cache_hbm.at[phys_page, kh, :, :], k_vmem.at[slot], k_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            v_cache_hbm.at[phys_page, kh, :, :], v_vmem.at[slot], v_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            k_scales_hbm.at[phys_page, kh, :], ks_vmem.at[slot], ks_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            v_scales_hbm.at[phys_page, kh, :], vs_vmem.at[slot], vs_sems.at[slot]
        ).start()

    def _wait_kv_dma(p_idx):
        phys_page = bt_row_smem[p_idx]
        slot = p_idx & 1
        pltpu.make_async_copy(
            k_cache_hbm.at[phys_page, kh, :, :], k_vmem.at[slot], k_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            v_cache_hbm.at[phys_page, kh, :, :], v_vmem.at[slot], v_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            k_scales_hbm.at[phys_page, kh, :], ks_vmem.at[slot], ks_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            v_scales_hbm.at[phys_page, kh, :], vs_vmem.at[slot], vs_sems.at[slot]
        ).wait()

    # Empty splits (p_start >= p_end) execute ZERO DMAs (not even block_tables) and 0 iterations!
    @pl.when(has_part)
    def _load_bt_and_start_first():
        bt_copy = pltpu.make_async_copy(block_tables_hbm.at[b, :], bt_row_smem, bt_sem)
        bt_copy.start()
        bt_copy.wait()
        _start_kv_dma(p_start)

    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)
    sm_scale_log2 = float(sm_scale * LOG2E)
    init_m = jnp.full((8, 1), -1e30, dtype=jnp.float32)
    init_l = jnp.zeros((8, 1), dtype=jnp.float32)
    init_acc = jnp.zeros((8, HEAD_DIM), dtype=jnp.float32)

    def page_body(p_idx, state):
        m_prev, l_prev, acc_prev = state

        @pl.when(p_idx + 1 < p_end)
        def _prefetch_next():
            _start_kv_dma(p_idx + 1)

        _wait_kv_dma(p_idx)
        slot = p_idx & 1

        # Bit-exact int8 -> bf16 cast (zero (128, 128) VPU dequant multiplies!)
        k_page_bf16 = k_vmem[slot].astype(jnp.bfloat16)  # (128, 128) bf16
        v_page_bf16 = v_vmem[slot].astype(jnp.bfloat16)  # (128, 128) bf16
        k_scale_vec = ks_vmem[slot]                      # (128,) f32
        v_scale_vec = vs_vmem[slot]                      # (128,) f32

        raw_scores = jax.lax.dot_general(
            q_tile,
            k_page_bf16,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

        # Exact boundary mask on final far page (kv_pos <= seq_len - 1 - 1024), NaN-safe on scales
        page_start_pos = p_idx * PAGE_SIZE
        kv_pos = page_start_pos + col_offsets  # (128,) int32
        valid = kv_pos <= far_end
        k_scale_safe = jnp.where(valid, k_scale_vec * sm_scale_log2, jnp.float32(0.0))
        scores = raw_scores * k_scale_safe[None, :]
        scores = jnp.where(valid[None, :], scores, -1e30)

        # Online FlashAttention FP32 accumulation (TPU-native exp2)
        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp2(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp2(scores - m_new), 0.0)
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        # Deferred per-token V scale on (8, 128) probs (masked so poisoned invalid scales never leak)
        v_scale_safe = jnp.where(valid, v_scale_vec, jnp.float32(0.0))
        p_scaled = jnp.where(valid[None, :], p_exp * v_scale_safe[None, :], 0.0)
        pv = jax.lax.dot_general(
            p_scaled.astype(jnp.bfloat16),
            v_page_bf16,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(
        p_start, p_end, page_body, (init_m, init_l, init_acc)
    )

    safe_l = jnp.where(has_part, l_final, 1.0)
    out_part = jnp.where(has_part, acc_final / safe_l, 0.0)
    lse_part_col = jnp.where(has_part, m_final * jnp.float32(_LN2) + jnp.log(safe_l), -jnp.inf)

    out_part_ref[...] = out_part
    lse_part_ref[...] = jnp.broadcast_to(lse_part_col, (8, HEAD_DIM))


def _far_paged_decode_splitk_int8_packed(
    q_g: jax.Array,             # (B, H_kv, 8, 128) bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    k_scales_f32: jax.Array,    # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    v_scales_f32: jax.Array,    # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    num_splits: int,
    sm_scale: float,
) -> tuple[jax.Array, jax.Array]:
    b_sz, h_kv = q_g.shape[0], q_g.shape[1]
    max_pages = block_tables.shape[1]

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(b_sz, h_kv, num_splits),
        in_specs=[
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, s, *_: (b, kh, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec((None, None, None, 8, HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)),
            pl.BlockSpec((None, None, None, 8, HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)),
        ],
        scratch_shapes=[
            pltpu.SMEM((max_pages,), jnp.int32),
            pltpu.SemaphoreType.DMA,
            pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
            pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
            pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
            pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )

    return pl.pallas_call(
        functools.partial(
            _far_paged_decode_splitk_int8_kernel,
            num_splits=num_splits,
            sm_scale=sm_scale,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, 8, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, 8, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        ),
        name=f"inkling2_v5p_far_paged_decode_splitk_int8_s{num_splits}",
    )(
        seq_lens,
        q_g,
        block_tables,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
    )


def far_paged_decode_splitk_int8_pallas(
    q: jax.Array,               # (B, H_q, 128) bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    num_splits: int | None = None,
    scale: float | None = None,
    return_packed: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Pallas TPU v5p MegaCore INT8 Split-K far-context paged decode (`dist >= 1024`).

    Runs `grid = (B, H_kv, num_splits)` with all-parallel `dimension_semantics`, streaming
    only the active sequence's `block_tables[b, :]` row into SMEM so 291K-512K contexts never
    overflow v5p's 1 MiB SMEM at any batch size.

    Returns:
      - If `return_packed=False` (default):
        `(out_parts (B, H_q, num_splits, 128) f32, lse_parts (B, H_q, num_splits) f32)`.
      - If `return_packed=True` (zero-reshape handoff into `splitk_merge_gate_sink_pallas`):
        `(out_parts_pad (B, H_kv, num_splits, 8, 128) f32, lse_parts_pad (B, H_kv, num_splits, 8, 128) f32)`.
    """
    b_sz, h_q, h_kv, gqa = _validate_int8_kv_cache(
        q, k_cache_i8, k_scales, v_cache_i8, v_scales
    )
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables shape ({b_sz}, max_pages), got {block_tables.shape}"
        )
    if seq_lens.shape != (b_sz,):
        raise ValueError(f"Expected seq_lens shape ({b_sz},), got {seq_lens.shape}")

    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(
            b_sz, block_tables.shape[1] * PAGE_SIZE, h_kv=h_kv
        )
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    q_g = _pad_gqa_to_8(q.astype(jnp.bfloat16), b_sz, h_kv, gqa, HEAD_DIM)
    k_scales_f32 = k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales.astype(jnp.float32)

    out_pad, lse_pad = _far_paged_decode_splitk_int8_packed(
        q_g,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
        block_tables,
        seq_lens,
        num_splits=num_splits,
        sm_scale=sm_scale,
    )

    if return_packed:
        return out_pad, lse_pad

    out_parts = jnp.transpose(out_pad[:, :, :, :gqa, :], (0, 1, 3, 2, 4)).reshape(
        b_sz, h_q, num_splits, HEAD_DIM
    )
    lse_parts = jnp.transpose(lse_pad[:, :, :, :gqa, 0], (0, 1, 3, 2)).reshape(
        b_sz, h_q, num_splits
    )
    return out_parts, lse_parts


# ===========================================================================
# 2. Shared Near-Window INT8 Sweep (Ring-Buffer SWA & SMEM-Safe Global Near)
# ===========================================================================
def _rel_paged_near_int8_sweep(
    *,
    kh,
    seq_len,
    resolve_phys_page,
    q_tile,             # (8, 128) bf16
    r_tile,             # (8, 16) bf16
    proj_tile,          # (16, 1152) bf16
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    k_vmem,             # (2, 128, 128) int8
    v_vmem,             # (2, 128, 128) int8
    ks_vmem,            # (2, 128) f32
    vs_vmem,            # (2, 128) f32
    bias_vmem,          # (8, 1152) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    ks_sems,            # DMA semaphore (2,)
    vs_sems,            # DMA semaphore (2,)
    sm_scale: float,
    pre_bias_hook=None,
    post_bias_hook=None,
):
    """Double-buffered async INT8 sweep over the near window (`dist < 1024`).

    Starts strictly at `first_valid_page = window_start >> 7` (`start_p_idx = first_valid_page -
    first_page_base in [0, 8]`), so page-aligned contexts (`seq_len % 128 == 0`, e.g. 1152 or
    294,912) skip the completely masked leading page and issue only 8 page DMAs instead of 9.
    """
    q_pos = seq_len - 1
    q_page = q_pos >> 7          # q_pos // 128
    q_off = q_pos & 127          # q_pos % 128
    window_start = jnp.maximum(jnp.int32(0), q_pos - (REL_EXTENT - 1))
    first_page_base = q_page - (NUM_NEAR_PAGES - 1)  # q_page - 8
    first_valid_page = window_start >> 7
    start_p_idx = first_valid_page - first_page_base  # strictly in [0, 8]

    if pre_bias_hook is not None:
        pre_bias_hook()

    # ONE MXU dot + ONE roll aligns relative biases for all 9 near pages into VMEM (pre-scaled by LOG2E)
    bias_rev = jax.lax.dot_general(
        r_tile,
        proj_tile,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # (8, 1152) f32
    bias_vmem[...] = pltpu.roll(bias_rev, shift=q_off + 1, axis=1) * jnp.float32(LOG2E)  # (8, 1152) f32

    if post_bias_hook is not None:
        post_bias_hook()

    def _start_kv_dma(p_idx):
        logical_page = jnp.maximum(jnp.int32(0), first_page_base + p_idx)
        phys_page = resolve_phys_page(logical_page)
        slot = p_idx & 1
        pltpu.make_async_copy(
            k_cache_hbm.at[phys_page, kh, :, :], k_vmem.at[slot], k_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            v_cache_hbm.at[phys_page, kh, :, :], v_vmem.at[slot], v_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            k_scales_hbm.at[phys_page, kh, :], ks_vmem.at[slot], ks_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            v_scales_hbm.at[phys_page, kh, :], vs_vmem.at[slot], vs_sems.at[slot]
        ).start()

    def _wait_kv_dma(p_idx):
        logical_page = jnp.maximum(jnp.int32(0), first_page_base + p_idx)
        phys_page = resolve_phys_page(logical_page)
        slot = p_idx & 1
        pltpu.make_async_copy(
            k_cache_hbm.at[phys_page, kh, :, :], k_vmem.at[slot], k_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            v_cache_hbm.at[phys_page, kh, :, :], v_vmem.at[slot], v_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            k_scales_hbm.at[phys_page, kh, :], ks_vmem.at[slot], ks_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            v_scales_hbm.at[phys_page, kh, :], vs_vmem.at[slot], vs_sems.at[slot]
        ).wait()

    _start_kv_dma(start_p_idx)

    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)
    sm_scale_log2 = float(sm_scale * LOG2E)
    init_m = jnp.full((8, 1), -1e30, dtype=jnp.float32)
    init_l = jnp.zeros((8, 1), dtype=jnp.float32)
    init_acc = jnp.zeros((8, HEAD_DIM), dtype=jnp.float32)

    def page_body(p_idx, state):
        m_prev, l_prev, acc_prev = state

        @pl.when(p_idx + 1 < NUM_NEAR_PAGES)
        def _prefetch_next():
            _start_kv_dma(p_idx + 1)

        _wait_kv_dma(p_idx)
        slot = p_idx & 1

        # Bit-exact int8 -> bf16 cast (zero (128, 128) dequant scale multiplies!)
        k_page_bf16 = k_vmem[slot].astype(jnp.bfloat16)  # (128, 128) bf16
        v_page_bf16 = v_vmem[slot].astype(jnp.bfloat16)  # (128, 128) bf16
        k_scale_vec = ks_vmem[slot]                      # (128,) f32
        v_scale_vec = vs_vmem[slot]                      # (128,) f32

        raw_scores = jax.lax.dot_general(
            q_tile,
            k_page_bf16,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

        # Exact sliding-window + causal mask (NaN-safe on stale / uninitialized ring slots)
        page_start_pos = (first_page_base + p_idx) * PAGE_SIZE
        kv_pos = page_start_pos + col_offsets  # (128,) int32
        valid = (kv_pos >= window_start) & (kv_pos <= q_pos)
        k_scale_safe = jnp.where(valid, k_scale_vec * sm_scale_log2, jnp.float32(0.0))
        scores = raw_scores * k_scale_safe[None, :]
        bias_page = bias_vmem[:, pl.ds(p_idx * PAGE_SIZE, PAGE_SIZE)]  # (8, 128) f32
        scores = jnp.where(valid[None, :], scores + bias_page, -1e30)

        # Online FlashAttention FP32 accumulation (TPU-native exp2)
        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp2(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp2(scores - m_new), 0.0)
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        # Deferred V scale on (8, 128) probs (masked so invalid/stale slots never leak NaN)
        v_scale_safe = jnp.where(valid, v_scale_vec, jnp.float32(0.0))
        p_scaled = jnp.where(valid[None, :], p_exp * v_scale_safe[None, :], 0.0)
        pv = jax.lax.dot_general(
            p_scaled.astype(jnp.bfloat16),
            v_page_bf16,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(
        start_p_idx, NUM_NEAR_PAGES, page_body, (init_m, init_l, init_acc)
    )

    out_f32 = acc_final / l_final        # (8, 128) f32
    lse_col = m_final * jnp.float32(_LN2) + jnp.log(l_final)  # (8, 1) f32
    return out_f32, lse_col


# ===========================================================================
# 3. SMEM-Safe Packed Near-Window Helper for Global 291K-512K Split-K Decode
# ===========================================================================
def _rel_paged_near_linear_packed_lse_kernel(
    seq_lens_smem,      # (B,) int32
    q_ref,              # (8, 128) bf16
    r_ref,              # (8, 16) bf16
    rel_proj_ref,       # (16, 1152) bf16
    block_tables_hbm,   # (B, max_pages) int32
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    out_ref,            # (8, 128) f32
    lse_ref,            # (8, 128) f32
    bt_row_smem,        # (max_pages,) int32
    bt_sem,             # DMA semaphore
    k_vmem,             # (2, 128, 128) int8
    v_vmem,             # (2, 128, 128) int8
    ks_vmem,            # (2, 128) f32
    vs_vmem,            # (2, 128) f32
    bias_vmem,          # (8, 1152) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    ks_sems,            # DMA semaphore (2,)
    vs_sems,            # DMA semaphore (2,)
    *,
    sm_scale: float,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    bt_copy = pltpu.make_async_copy(block_tables_hbm.at[b, :], bt_row_smem, bt_sem)

    out_f32, lse_col = _rel_paged_near_int8_sweep(
        kh=kh,
        seq_len=seq_lens_smem[b],
        resolve_phys_page=lambda lp: bt_row_smem[lp],
        q_tile=q_ref[...],
        r_tile=r_ref[...],
        proj_tile=rel_proj_ref[...],
        k_cache_hbm=k_cache_hbm,
        k_scales_hbm=k_scales_hbm,
        v_cache_hbm=v_cache_hbm,
        v_scales_hbm=v_scales_hbm,
        k_vmem=k_vmem,
        v_vmem=v_vmem,
        ks_vmem=ks_vmem,
        vs_vmem=vs_vmem,
        bias_vmem=bias_vmem,
        k_sems=k_sems,
        v_sems=v_sems,
        ks_sems=ks_sems,
        vs_sems=vs_sems,
        sm_scale=sm_scale,
        # Overlap 10-16 KiB block_table row DMA with MXU bias dot + VPU roll!
        pre_bias_hook=bt_copy.start,
        post_bias_hook=bt_copy.wait,
    )
    out_ref[...] = out_f32
    lse_ref[...] = jnp.broadcast_to(lse_col, (8, HEAD_DIM))


def _rel_paged_near_linear_packed_lse_hbm_bt(
    q_g: jax.Array,               # (B, H_kv, 8, 128) bf16
    r_g: jax.Array,               # (B, H_kv, 8, 16) bf16
    rel_proj_rev_pad: jax.Array,  # (16, 1152) bf16
    k_cache_i8: jax.Array,        # (num_pages, H_kv, 128, 128) int8
    k_scales_f32: jax.Array,      # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,        # (num_pages, H_kv, 128, 128) int8
    v_scales_f32: jax.Array,      # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,      # (B, max_pages) int32
    seq_lens: jax.Array,          # (B,) int32
    *,
    sm_scale: float,
) -> tuple[jax.Array, jax.Array]:
    b_sz, h_kv = q_g.shape[0], q_g.shape[1]
    max_pages = block_tables.shape[1]

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(b_sz, h_kv),
        in_specs=[
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, D_REL), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((D_REL, REL_PROJ_ALIGNED_COLS), lambda b, kh, *_: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
        ],
        scratch_shapes=[
            pltpu.SMEM((max_pages,), jnp.int32),
            pltpu.SemaphoreType.DMA,
            pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
            pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
            pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
            pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
            pltpu.VMEM((8, REL_PROJ_ALIGNED_COLS), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )
    return pl.pallas_call(
        functools.partial(_rel_paged_near_linear_packed_lse_kernel, sm_scale=sm_scale),
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name="inkling2_v5p_rel_paged_near_decode_int8_lse_hbm_bt",
    )(
        seq_lens,
        q_g,
        r_g,
        rel_proj_rev_pad,
        block_tables,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
    )


def global_splitk_paged_decode_int8_pallas(
    q: jax.Array,                   # (B, H_q, 128) bf16
    r: jax.Array,                   # (B, H_q, 16) bf16
    rel_proj: jax.Array,            # (16, 1152) pre-prepared OR (16, 1024) raw bf16
    k_cache_i8: jax.Array,          # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,            # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,          # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,            # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,        # (B, max_pages) int32
    seq_lens: jax.Array,            # (B,) int32
    gate: jax.Array,                # (B, H_q, 128) bf16
    sinks: jax.Array,               # (B, H_q) f32
    *,
    num_splits: int | None = None,
    scale: float | None = None,
) -> jax.Array:
    """Complete 291K-512K global-layer INT8 Split-K paged decode on TPU v5p MegaCore.

    3-kernel zero-reshape packed pipeline (SMEM strictly O(max_pages), independent of `B`):
      1. SMEM-safe near-window INT8 decode (`dist < 1024`) emitting packed `(B, H_kv, 8, 128)`
         `out_near_pad, lse_near_pad`.
      2. `far_paged_decode_splitk_int8_pallas` core over `grid = (B, H_kv, num_splits)` emitting
         packed `(B, H_kv, S, 8, 128)` `out_parts_pad, lse_parts_pad`.
      3. Existing `splitk_merge_gate_sink_pallas(..., return_packed=True)` fusing multi-split
         LSE merge + Inkling 2 gated attention sink in ONE VMEM pass (`temp = 0 B`!).
    """
    b_sz, h_q, h_kv, gqa = _validate_int8_kv_cache(
        q, k_cache_i8, k_scales, v_cache_i8, v_scales
    )
    if r.shape != (b_sz, h_q, D_REL):
        raise ValueError(f"Expected r shape {(b_sz, h_q, D_REL)}, got {r.shape}")
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables shape ({b_sz}, max_pages), got {block_tables.shape}"
        )
    if seq_lens.shape != (b_sz,):
        raise ValueError(f"Expected seq_lens shape ({b_sz},), got {seq_lens.shape}")

    rel_proj_rev_pad = _resolve_rel_proj_rev_pad(rel_proj)
    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(
            b_sz, block_tables.shape[1] * PAGE_SIZE, h_kv=h_kv
        )
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale

    # Pad Q/R/gate/sinks ONCE into native (8, 128) tiles shared across all 3 kernels
    q_g = _pad_gqa_to_8(q.astype(jnp.bfloat16), b_sz, h_kv, gqa, HEAD_DIM)
    r_g = _pad_gqa_to_8(r.astype(jnp.bfloat16), b_sz, h_kv, gqa, D_REL)
    gate_g = _pad_gqa_to_8(gate.astype(jnp.bfloat16), b_sz, h_kv, gqa, HEAD_DIM)
    sinks_g = _pad_gqa_to_8(sinks.astype(jnp.float32), b_sz, h_kv, gqa, 1)
    sinks_tile = jnp.broadcast_to(sinks_g, (b_sz, h_kv, 8, HEAD_DIM))

    k_scales_f32 = k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales.astype(jnp.float32)

    out_near_pad, lse_near_pad = _rel_paged_near_linear_packed_lse_hbm_bt(
        q_g,
        r_g,
        rel_proj_rev_pad,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
        block_tables,
        seq_lens,
        sm_scale=sm_scale,
    )
    out_parts_pad, lse_parts_pad = _far_paged_decode_splitk_int8_packed(
        q_g,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
        block_tables,
        seq_lens,
        num_splits=num_splits,
        sm_scale=sm_scale,
    )
    out_pad = splitk_merge_gate_sink_pallas(
        out_near_pad,
        lse_near_pad,
        out_parts_pad,
        lse_parts_pad,
        gate_g,
        sinks_tile,
        h_kv=h_kv,
        return_packed=True,
    )
    return out_pad[:, :, :gqa, :].reshape(b_sz, h_q, HEAD_DIM)


# ===========================================================================
# 4. O(1)-Memory SWA Ring-Buffer INT8 Decode (`RING_PAGES = 9`, configurable >= 9)
# ===========================================================================
def _ring_slot_fn(swa_block_tables_smem, b, ring_pages: int):
    if (ring_pages & (ring_pages - 1)) == 0:
        mask = ring_pages - 1
        return lambda lp: swa_block_tables_smem[b, lp & mask]
    return lambda lp: swa_block_tables_smem[b, lp % ring_pages]


def _rel_paged_near_ring_decode_int8_sink_kernel(
    # Tiny SMEM scalar prefetch: (B, ring_pages) int32 = 36 B/seq @ ring_pages=9!
    swa_block_tables_smem,  # (B, ring_pages) int32
    seq_lens_smem,          # (B,) int32
    # VMEM BlockSpec inputs
    q_ref,                  # (8, 128) bf16
    r_ref,                  # (8, 16) bf16
    rel_proj_ref,           # (16, 1152) bf16
    gate_ref,               # (8, 128) bf16
    sinks_ref,              # (8, 128) f32
    # HBM O(1) ring-buffer INT8 paged KV caches + FP32 scales
    k_cache_hbm,            # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,           # (num_pages, H_kv, 128) f32
    v_cache_hbm,            # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,           # (num_pages, H_kv, 128) f32
    # VMEM BlockSpec output
    out_ref,                # (8, 128) bf16
    # Scratch VMEM double buffers + bias + DMA semaphores
    k_vmem,                 # (2, 128, 128) int8
    v_vmem,                 # (2, 128, 128) int8
    ks_vmem,                # (2, 128) f32
    vs_vmem,                # (2, 128) f32
    bias_vmem,              # (8, 1152) f32
    k_sems,                 # DMA semaphore (2,)
    v_sems,                 # DMA semaphore (2,)
    ks_sems,                # DMA semaphore (2,)
    vs_sems,                # DMA semaphore (2,)
    *,
    ring_pages: int,
    sm_scale: float,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    out_f32, lse_col = _rel_paged_near_int8_sweep(
        kh=kh,
        seq_len=seq_lens_smem[b],
        resolve_phys_page=_ring_slot_fn(swa_block_tables_smem, b, ring_pages),
        q_tile=q_ref[...],
        r_tile=r_ref[...],
        proj_tile=rel_proj_ref[...],
        k_cache_hbm=k_cache_hbm,
        k_scales_hbm=k_scales_hbm,
        v_cache_hbm=v_cache_hbm,
        v_scales_hbm=v_scales_hbm,
        k_vmem=k_vmem,
        v_vmem=v_vmem,
        ks_vmem=ks_vmem,
        vs_vmem=vs_vmem,
        bias_vmem=bias_vmem,
        k_sems=k_sems,
        v_sems=v_sems,
        ks_sems=ks_sems,
        vs_sems=vs_sems,
        sm_scale=sm_scale,
    )
    lse_tile = jnp.broadcast_to(lse_col, (8, HEAD_DIM))
    gate_f32 = gate_ref[...].astype(jnp.float32)
    sink_f32 = sinks_ref[...]
    gated = out_f32 * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(lse_tile - sink_f32)
    out_ref[...] = gated.astype(jnp.bfloat16)


def _rel_paged_near_ring_decode_int8_lse_kernel(
    swa_block_tables_smem,  # (B, ring_pages) int32
    seq_lens_smem,          # (B,) int32
    q_ref,                  # (8, 128) bf16
    r_ref,                  # (8, 16) bf16
    rel_proj_ref,           # (16, 1152) bf16
    k_cache_hbm,            # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,           # (num_pages, H_kv, 128) f32
    v_cache_hbm,            # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,           # (num_pages, H_kv, 128) f32
    out_ref,                # (8, 128) f32
    lse_ref,                # (8, 128) f32
    k_vmem,                 # (2, 128, 128) int8
    v_vmem,                 # (2, 128, 128) int8
    ks_vmem,                # (2, 128) f32
    vs_vmem,                # (2, 128) f32
    bias_vmem,              # (8, 1152) f32
    k_sems,                 # DMA semaphore (2,)
    v_sems,                 # DMA semaphore (2,)
    ks_sems,                # DMA semaphore (2,)
    vs_sems,                # DMA semaphore (2,)
    *,
    ring_pages: int,
    sm_scale: float,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    out_f32, lse_col = _rel_paged_near_int8_sweep(
        kh=kh,
        seq_len=seq_lens_smem[b],
        resolve_phys_page=_ring_slot_fn(swa_block_tables_smem, b, ring_pages),
        q_tile=q_ref[...],
        r_tile=r_ref[...],
        proj_tile=rel_proj_ref[...],
        k_cache_hbm=k_cache_hbm,
        k_scales_hbm=k_scales_hbm,
        v_cache_hbm=v_cache_hbm,
        v_scales_hbm=v_scales_hbm,
        k_vmem=k_vmem,
        v_vmem=v_vmem,
        ks_vmem=ks_vmem,
        vs_vmem=vs_vmem,
        bias_vmem=bias_vmem,
        k_sems=k_sems,
        v_sems=v_sems,
        ks_sems=ks_sems,
        vs_sems=vs_sems,
        sm_scale=sm_scale,
    )
    out_ref[...] = out_f32
    lse_ref[...] = jnp.broadcast_to(lse_col, (8, HEAD_DIM))


def rel_paged_near_ring_decode_int8_pallas(
    q: jax.Array,                     # (B, H_q, 128) bf16
    r: jax.Array,                     # (B, H_q, 16) bf16
    rel_proj: jax.Array,              # (16, 1152) pre-prepared OR (16, 1024) raw bf16
    k_cache_i8: jax.Array,            # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,              # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,            # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,              # (num_pages, H_kv, 128) f32
    swa_block_tables: jax.Array,      # (B, ring_pages) int32, ring_pages >= 9
    seq_lens: jax.Array,              # (B,) int32 (any length: 1 .. 291,000 .. 1,000,000+)
    gate: jax.Array | None = None,    # (B, H_q, 128) bf16 (required if apply_sink=True)
    sinks: jax.Array | None = None,   # (B, H_q) f32 (required if apply_sink=True)
    *,
    apply_sink: bool = True,
    scale: float | None = None,
):
    """O(1)-memory Pallas TPU v5p SWA ring-buffer INT8 relative-bias decode (`window = 1024`).

    Reads `swa_block_tables[b, (first_page_base + p_idx) % ring_pages]` so SWA KV cache and
    page tables stay strictly O(1) in sequence length (`ring_pages = 9` -> `24.33 MB/chip`
    across all 40 Inkling 2 Small SWA layers at `B=1`, even at `seq_len = 291,000` or `1M+`).

    Returns:
      - If `apply_sink=True` (40 sliding-window layers): gated bf16 `(B, H_q, 128)`.
      - If `apply_sink=False`: `(out_near_f32 (B, H_q, 128), lse_near_f32 (B, H_q))`.
    """
    b_sz, h_q, h_kv, gqa = _validate_int8_kv_cache(
        q, k_cache_i8, k_scales, v_cache_i8, v_scales
    )
    if r.shape != (b_sz, h_q, D_REL):
        raise ValueError(f"Expected r shape {(b_sz, h_q, D_REL)}, got {r.shape}")
    if swa_block_tables.ndim != 2 or swa_block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected swa_block_tables shape ({b_sz}, ring_pages), got {swa_block_tables.shape}"
        )
    ring_pages = swa_block_tables.shape[1]
    if ring_pages < RING_PAGES:
        raise ValueError(
            f"swa_block_tables requires ring_pages >= {RING_PAGES}, got {ring_pages}"
        )
    if seq_lens.shape != (b_sz,):
        raise ValueError(f"Expected seq_lens shape ({b_sz},), got {seq_lens.shape}")

    rel_proj_rev_pad = _resolve_rel_proj_rev_pad(rel_proj)
    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale

    q_g = _pad_gqa_to_8(q.astype(jnp.bfloat16), b_sz, h_kv, gqa, HEAD_DIM)
    r_g = _pad_gqa_to_8(r.astype(jnp.bfloat16), b_sz, h_kv, gqa, D_REL)
    k_scales_f32 = k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales.astype(jnp.float32)

    scratch_shapes = [
        pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
        pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.VMEM((8, REL_PROJ_ALIGNED_COLS), jnp.float32),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]

    if apply_sink:
        if gate is None or sinks is None:
            raise ValueError("apply_sink=True requires both gate and sinks")
        gate_g = _pad_gqa_to_8(gate.astype(jnp.bfloat16), b_sz, h_kv, gqa, HEAD_DIM)
        sinks_g = _pad_gqa_to_8(sinks.astype(jnp.float32), b_sz, h_kv, gqa, 1)
        sinks_tile = jnp.broadcast_to(sinks_g, (b_sz, h_kv, 8, HEAD_DIM))

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(b_sz, h_kv),
            in_specs=[
                pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((None, None, 8, D_REL), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((D_REL, REL_PROJ_ALIGNED_COLS), lambda b, kh, *_: (0, 0)),
                pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            scratch_shapes=scratch_shapes,
        )
        out_pad = pl.pallas_call(
            functools.partial(
                _rel_paged_near_ring_decode_int8_sink_kernel,
                ring_pages=ring_pages,
                sm_scale=sm_scale,
            ),
            out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.bfloat16),
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
            ),
            name=f"inkling2_v5p_rel_paged_near_ring_decode_int8_r{ring_pages}_sink",
        )(
            swa_block_tables,
            seq_lens,
            q_g,
            r_g,
            rel_proj_rev_pad,
            gate_g,
            sinks_tile,
            k_cache_i8,
            k_scales_f32,
            v_cache_i8,
            v_scales_f32,
        )
        return out_pad[:, :, :gqa, :].reshape(b_sz, h_q, HEAD_DIM)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(b_sz, h_kv),
        in_specs=[
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, D_REL), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((D_REL, REL_PROJ_ALIGNED_COLS), lambda b, kh, *_: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
        ],
        scratch_shapes=scratch_shapes,
    )
    out_pad, lse_pad = pl.pallas_call(
        functools.partial(
            _rel_paged_near_ring_decode_int8_lse_kernel,
            ring_pages=ring_pages,
            sm_scale=sm_scale,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name=f"inkling2_v5p_rel_paged_near_ring_decode_int8_r{ring_pages}_lse",
    )(
        swa_block_tables,
        seq_lens,
        q_g,
        r_g,
        rel_proj_rev_pad,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
    )
    out_near = out_pad[:, :, :gqa, :].reshape(b_sz, h_q, HEAD_DIM)
    lse_near = lse_pad[:, :, :gqa, 0].reshape(b_sz, h_q)
    return out_near, lse_near


__all__ = [
    "ALLOWED_NUM_SPLITS_LONG_CTX",
    "RING_PAGES",
    "choose_num_splits_long_ctx",
    "far_paged_decode_splitk_int8_pallas",
    "global_splitk_paged_decode_int8_pallas",
    "rel_paged_near_ring_decode_int8_pallas",
    "scatter_swa_ring_kv_int8",
    "splitk_merge_gate_sink_pallas",
]
