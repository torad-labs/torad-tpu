"""Pallas TPU v5p kernels: FWHT-Rotated INT4 KV & Adaptive Near/Far Decode Attention.

Implements 4-bit FWHT-rotated paged KV cache decode attention and Lever #4 Adaptive
Near-INT8 / Far-FWHT-INT4 global decode on 4-chip TPU v5p (TP=4: 12 Q / 2 KV heads,
GQA=6, D=128, d_rel=16, rel_extent=1024, page_size=128):

  1. Exact Orthogonal Sylvester Walsh-Hadamard Rotation (`H_128`) in VMEM:
       - Bit-exact `+-1.0` bf16 sign matrix `(128, 128)` pinned once in VMEM (32 KiB)
         plus FP32 `* (1 / sqrt(128))` executes `Q_rot = Q @ H_128` once at prologue
         and `out = out_rot @ H_128` once at epilogue in ONE `(8, 128) @ (128, 128)`
         MXU matmul each (zero bf16 rounding error on `1/sqrt(128)`!).

  2. TPU v5p-Native 4-Bit Paged KV Layout (`3.765x` smaller & faster than BF16):
       - `k_cache_i4`, `v_cache_i4`: `(num_pages, H_kv, 16, 128)` `uint32`
         Exact `2 x 4096 B = 8,192 B` TPU hardware tiles per page/KV-head (zero HBM padding).
       - `k_scales`, `v_scales`: `(num_pages, H_kv, 128)` `float32` (`512 B/page`).
       - Branchless VPU 4-bit shift+mask unpack in VMEM: 16 `(8, 128)` chunks ->
         `(128, 128)` `bfloat16` (zero LUTs, zero `(128, 128)` scale multiplies!).
       - Deferred per-token FP32 scaling on `(8, 128)` tiles with `valid` masking so
         uninitialized or NaN-poisoned slots can never leak NaN.

  3. Complete Kernel Suite:
       - `far_paged_decode_fwht_int4_pallas`: Split-K double-buffered FWHT-INT4 far
         decode (`grid=(B, H_kv, num_splits)`, zero-DMA empty splits, `return_packed=True`
         directly into `splitk_merge_gate_sink_pallas`).
       - `far_paged_decode_k8v4_pallas`: Split-K mixed INT8 K + FWHT-INT4 V far decode
         (`2.560x` compression, zero K recall loss, `~0.90 GiB/chip` per 291K session).
       - `rel_paged_near_decode_fwht_int4_pallas`: full FWHT-INT4 near-window (`1024`)
         sliding-window + global-near kernel with 1-roll zero-gather relative bias.
       - `adaptive_near_int8_far_fwht_int4_decode_pallas`: Lever #4 end-to-end global
         decode combining `rel_paged_near_decode_int8_pallas(..., apply_sink=False)` +
         `far_paged_decode_fwht_int4_pallas(..., return_packed=True)` +
         `splitk_merge_gate_sink_pallas(...)`.
       - `adaptive_near_int8_far_k8v4_decode_pallas` & `global_paged_decode_fwht_int4_pallas`:
         complete end-to-end K8V4 and pure FWHT-INT4 global decode wrappers.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.kernels.kv_int8_attention import (
    rel_paged_near_decode_int8_pallas,
)
from models.inkling2_small.kernels.splitk_far_attention import (
    splitk_merge_gate_sink_pallas,
)
from models.inkling2_small.ref.kv_fwht_int4_attention import (
    ALLOWED_NUM_SPLITS,
    INT4_BANDS,
    INT4_NIBBLES_PER_U32,
    INT4_PACKED_ROWS,
    INT4_SUBLANES,
    INT4_ZERO_OFFSET,
    choose_num_splits,
    evict_int8_page_to_fwht_int4,
    evict_v_int8_page_to_fwht_int4,
    hadamard_matrix,
    hadamard_sign_matrix,
    quantize_pack_kv_int4,
    scatter_page_kv_int4,
    unpack_kv_int4_ref,
)
from models.inkling2_small.ref.rel_paged_attention import (
    NUM_NEAR_PAGES,
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.spec import D_REL, HEAD_DIM, REL_EXTENT

_INV_SQRT_HEAD_DIM = float(1.0 / math.sqrt(HEAD_DIM))


# ===========================================================================
# Shared VMEM Helpers & Input Validation
# ===========================================================================
def _unpack_kv_page_int4_vmem(q4_16: jax.Array) -> jax.Array:
    """Branchless VPU unpack of one `(16, 128)` uint32 KV page -> `(128, 128)` bf16.

    Band 0 (rows 0..7) unpacks tokens 0..63; band 1 (rows 8..15) unpacks tokens 64..127.
    Zero LUTs, zero multiplies, exact `(8, 128)` TPU sublane slices.
    """
    chunks = []
    for band in range(INT4_BANDS):
        q_band = q4_16[band * INT4_SUBLANES : (band + 1) * INT4_SUBLANES, :]  # (8, 128) u32
        for j in range(INT4_NIBBLES_PER_U32):
            if j == 0:
                q_u = q_band & jnp.uint32(0xF)
            else:
                q_u = (q_band >> jnp.uint32(4 * j)) & jnp.uint32(0xF)
            q_s = q_u.astype(jnp.int32) - jnp.int32(INT4_ZERO_OFFSET)
            chunks.append(q_s.astype(jnp.bfloat16))
    return jnp.concatenate(chunks, axis=0)  # (128, 128) bfloat16


def _fwht_rotate_tile_f32(x_bf16: jax.Array, h_sign_bf16: jax.Array) -> jax.Array:
    """Exact single-MXU-pass orthogonal FWHT rotation: `(x @ S_128) * (1 / sqrt(128))`."""
    return (
        jax.lax.dot_general(
            x_bf16,
            h_sign_bf16,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        * _INV_SQRT_HEAD_DIM
    )


def _resolve_rel_proj_rev_pad(rel_proj: jax.Array) -> jax.Array:
    if rel_proj.shape == (D_REL, REL_PROJ_ALIGNED_COLS):
        return rel_proj.astype(jnp.bfloat16)
    if rel_proj.shape == (D_REL, REL_EXTENT):
        return prepare_rel_proj_rev_padded(rel_proj)
    raise ValueError(
        f"Expected rel_proj shape {(D_REL, REL_PROJ_ALIGNED_COLS)} or "
        f"{(D_REL, REL_EXTENT)}, got {rel_proj.shape}"
    )


def _validate_int4_kv_cache(
    q: jax.Array,
    k_cache_i4: jax.Array,
    k_scales: jax.Array,
    v_cache_i4: jax.Array,
    v_scales: jax.Array,
) -> tuple[int, int, int, int]:
    """Validate shapes/dtypes of packed INT4 paged KV caches; return `(B, H_q, H_kv, gqa)`."""
    b_sz, h_q, d = q.shape
    if d != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
    if k_cache_i4.ndim != 4 or v_cache_i4.ndim != 4:
        raise ValueError(
            f"Expected 4D (num_pages, H_kv, {INT4_PACKED_ROWS}, {HEAD_DIM}) KV caches, "
            f"got {k_cache_i4.shape} and {v_cache_i4.shape}"
        )
    if k_cache_i4.shape != v_cache_i4.shape:
        raise ValueError(
            f"k_cache_i4 shape {k_cache_i4.shape} != v_cache_i4 shape {v_cache_i4.shape}"
        )
    if k_cache_i4.dtype != jnp.uint32 or v_cache_i4.dtype != jnp.uint32:
        raise ValueError(
            f"Expected uint32 packed INT4 KV caches, got k={k_cache_i4.dtype}, v={v_cache_i4.dtype}"
        )
    num_pages, h_kv, packed_rows, kv_d = k_cache_i4.shape
    if packed_rows != INT4_PACKED_ROWS or kv_d != HEAD_DIM:
        raise ValueError(
            f"Expected packed page shape ({INT4_PACKED_ROWS}, {HEAD_DIM}), "
            f"got ({packed_rows}, {kv_d})"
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


def _validate_k8v4_kv_cache(
    q: jax.Array,
    k_cache_i8: jax.Array,
    k_scales: jax.Array,
    v_cache_i4: jax.Array,
    v_scales: jax.Array,
) -> tuple[int, int, int, int]:
    """Validate shapes/dtypes of mixed INT8-K + INT4-V caches; return `(B, H_q, H_kv, gqa)`."""
    b_sz, h_q, d = q.shape
    if d != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
    if k_cache_i8.ndim != 4 or v_cache_i4.ndim != 4:
        raise ValueError(
            f"Expected 4D caches, got k={k_cache_i8.shape}, v={v_cache_i4.shape}"
        )
    if k_cache_i8.dtype != jnp.int8 or v_cache_i4.dtype != jnp.uint32:
        raise ValueError(
            f"Expected k_cache_i8=int8 and v_cache_i4=uint32, "
            f"got k={k_cache_i8.dtype}, v={v_cache_i4.dtype}"
        )
    num_pages, h_kv, k_rows, k_d = k_cache_i8.shape
    v_pages, v_hkv, v_rows, v_d = v_cache_i4.shape
    if (num_pages, h_kv) != (v_pages, v_hkv):
        raise ValueError(
            f"Mismatched K/V page pool dims: k={(num_pages, h_kv)} vs v={(v_pages, v_hkv)}"
        )
    if k_rows != PAGE_SIZE or k_d != HEAD_DIM:
        raise ValueError(f"Expected K page ({PAGE_SIZE}, {HEAD_DIM}), got ({k_rows}, {k_d})")
    if v_rows != INT4_PACKED_ROWS or v_d != HEAD_DIM:
        raise ValueError(
            f"Expected V packed page ({INT4_PACKED_ROWS}, {HEAD_DIM}), got ({v_rows}, {v_d})"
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


def _compute_split_bounds(seq_len, split_idx, num_splits: int):
    """Compute `(far_end, p_start, p_end, has_part)` matching `splitk_far_attention.py`."""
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
    return far_end, p_start, p_end, has_part


# ===========================================================================
# 1. Split-K Far-Context FWHT-INT4 Paged Decode Kernel
# ===========================================================================
def _far_paged_decode_fwht_int4_body(
    seq_lens_smem,      # (B,) int32
    q_ref,              # (8, 128) bf16
    h_ref,              # (128, 128) bf16 or None
    block_tables_hbm,   # (B, max_pages) int32
    k_cache_hbm,        # (num_pages, H_kv, 16, 128) u32
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 16, 128) u32
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    out_part_ref,       # (8, 128) f32
    lse_part_ref,       # (8, 128) f32
    bt_row_smem,        # (max_pages,) int32
    bt_sem,             # DMA semaphore
    k_vmem,             # (2, 16, 128) u32
    v_vmem,             # (2, 16, 128) u32
    ks_vmem,            # (2, 128) f32
    vs_vmem,            # (2, 128) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    ks_sems,            # DMA semaphore (2,)
    vs_sems,            # DMA semaphore (2,)
    *,
    num_splits: int,
    sm_scale: float,
    rotate_k: bool,
    rotate_v: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    split_idx = pl.program_id(2)

    seq_len = seq_lens_smem[b]
    far_end, p_start, p_end, has_part = _compute_split_bounds(seq_len, split_idx, num_splits)

    q_tile = q_ref[...]  # (8, 128) bf16
    if rotate_k:
        q_eff = _fwht_rotate_tile_f32(q_tile, h_ref[...]).astype(jnp.bfloat16)
    else:
        q_eff = q_tile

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

    # Zero-DMA fast path on empty splits (p_start >= p_end): skips even block_tables DMA!
    @pl.when(has_part)
    def _load_bt_and_start_first():
        bt_copy = pltpu.make_async_copy(block_tables_hbm.at[b, :], bt_row_smem, bt_sem)
        bt_copy.start()
        bt_copy.wait()
        _start_kv_dma(p_start)

    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)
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

        k_page_bf16 = _unpack_kv_page_int4_vmem(k_vmem[slot])  # (128, 128) bf16
        v_page_bf16 = _unpack_kv_page_int4_vmem(v_vmem[slot])  # (128, 128) bf16
        k_scale_vec = ks_vmem[slot]                            # (128,) f32
        v_scale_vec = vs_vmem[slot]                            # (128,) f32

        raw_scores = jax.lax.dot_general(
            q_eff,
            k_page_bf16,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        scores = raw_scores * (k_scale_vec * sm_scale)[None, :]

        page_start_pos = p_idx * PAGE_SIZE
        kv_pos = page_start_pos + col_offsets
        valid = kv_pos <= far_end
        scores = jnp.where(valid[None, :], scores, -1e30)

        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp(scores - m_new), 0.0)
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        p_scaled = jnp.where(valid[None, :], p_exp * v_scale_vec[None, :], 0.0)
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
    if rotate_v:
        out_unrot = _fwht_rotate_tile_f32(out_part.astype(jnp.bfloat16), h_ref[...])
        out_part = jnp.where(has_part, out_unrot, 0.0)
    lse_part_col = jnp.where(has_part, m_final + jnp.log(safe_l), -jnp.inf)

    out_part_ref[...] = out_part
    lse_part_ref[...] = jnp.broadcast_to(lse_part_col, (8, HEAD_DIM))


def _far_paged_decode_fwht_int4_noh_kernel(
    seq_lens_smem,
    q_ref,
    block_tables_hbm,
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_part_ref,
    lse_part_ref,
    bt_row_smem,
    bt_sem,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    k_sems,
    v_sems,
    ks_sems,
    vs_sems,
    *,
    num_splits: int,
    sm_scale: float,
):
    _far_paged_decode_fwht_int4_body(
        seq_lens_smem,
        q_ref,
        None,
        block_tables_hbm,
        k_cache_hbm,
        k_scales_hbm,
        v_cache_hbm,
        v_scales_hbm,
        out_part_ref,
        lse_part_ref,
        bt_row_smem,
        bt_sem,
        k_vmem,
        v_vmem,
        ks_vmem,
        vs_vmem,
        k_sems,
        v_sems,
        ks_sems,
        vs_sems,
        num_splits=num_splits,
        sm_scale=sm_scale,
        rotate_k=False,
        rotate_v=False,
    )


def far_paged_decode_fwht_int4_pallas(
    q: jax.Array,               # (B, H_q, 128) bf16
    k_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    num_splits: int | None = None,
    rotate_k: bool = True,
    rotate_v: bool = True,
    scale: float | None = None,
    return_packed: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Pallas TPU v5p Split-K double-buffered FWHT-INT4 far-context paged decode (`dist >= 1024`).

    Runs `grid = (B, H_kv, num_splits)` with all-parallel `dimension_semantics`:
      - Streams only the active sequence's `block_tables[b, :]` row into SMEM (`O(max_pages)`
        SMEM independent of `B`, avoiding TPU v5p's 1 MiB SMEM overflow at large `B * max_pages`).
      - Rotates `Q` once in VMEM (`Q @ H_128`) when `rotate_k=True`.
      - Double-buffered async DMA (`2 x (16, 128) u32` K/V + `2 x (128,) f32` scales).
      - Branchless 4-bit shift+mask unpack + deferred `k_scale`/`v_scale` (NaN-safe).
      - Un-rotates `out = out_rot @ H_128` once at epilogue when `rotate_v=True`.
      - Skips ALL DMAs (including `block_tables`) on empty splits (`p_start >= p_end`, emitting
        `out=0.0, lse=-inf`).

    Returns:
      - `return_packed=True`: `(out_parts (B, H_kv, S, 8, 128) f32, lse_parts (B, H_kv, S, 8, 128) f32)`
        feeding straight into `splitk_merge_gate_sink_pallas`.
      - `return_packed=False`: `(out_parts (B, H_q, S, 128) f32, lse_parts (B, H_q, S) f32)`.
    """
    b_sz, h_q, h_kv, gqa = _validate_int4_kv_cache(
        q, k_cache_i4, k_scales, v_cache_i4, v_scales
    )
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables shape ({b_sz}, max_pages), got {block_tables.shape}"
        )
    if seq_lens.shape != (b_sz,):
        raise ValueError(f"Expected seq_lens shape ({b_sz},), got {seq_lens.shape}")

    max_pages = block_tables.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits(b_sz, max_pages * PAGE_SIZE, h_kv=h_kv)
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    pad_gqa = 8 - gqa
    q_g = q.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, HEAD_DIM)
    if pad_gqa > 0:
        q_g = jnp.pad(q_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))

    k_scales_f32 = k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales.astype(jnp.float32)

    scratch_shapes = [
        pltpu.SMEM((max_pages,), jnp.int32),
        pltpu.SemaphoreType.DMA,
        pltpu.VMEM((2, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32),
        pltpu.VMEM((2, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]

    use_h = rotate_k or rotate_v
    if use_h:
        h_sign_bf16 = hadamard_sign_matrix(HEAD_DIM, dtype=jnp.bfloat16)
        in_specs = [
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, s, *_: (b, kh, 0, 0)),
            pl.BlockSpec((HEAD_DIM, HEAD_DIM), lambda b, kh, s, *_: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]
        kernel_fn = functools.partial(
            _far_paged_decode_fwht_int4_body,
            num_splits=num_splits,
            sm_scale=sm_scale,
            rotate_k=rotate_k,
            rotate_v=rotate_v,
        )
        call_args = (
            seq_lens,
            q_g,
            h_sign_bf16,
            block_tables,
            k_cache_i4,
            k_scales_f32,
            v_cache_i4,
            v_scales_f32,
        )
    else:
        in_specs = [
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, s, *_: (b, kh, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]
        kernel_fn = functools.partial(
            _far_paged_decode_fwht_int4_noh_kernel,
            num_splits=num_splits,
            sm_scale=sm_scale,
        )
        call_args = (
            seq_lens,
            q_g,
            block_tables,
            k_cache_i4,
            k_scales_f32,
            v_cache_i4,
            v_scales_f32,
        )

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(b_sz, h_kv, num_splits),
        in_specs=in_specs,
        out_specs=[
            pl.BlockSpec((None, None, None, 8, HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)),
            pl.BlockSpec((None, None, None, 8, HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)),
        ],
        scratch_shapes=scratch_shapes,
    )

    out_pad, lse_pad = pl.pallas_call(
        kernel_fn,
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, 8, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, 8, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        ),
        name=f"inkling2_v5p_far_paged_decode_fwht_int4_s{num_splits}",
    )(*call_args)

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
# 2. Split-K Mixed INT8-K + FWHT-INT4-V Far-Context Paged Decode (`k8v4`)
# ===========================================================================
def _far_paged_decode_k8v4_body(
    seq_lens_smem,      # (B,) int32
    q_ref,              # (8, 128) bf16
    h_ref,              # (128, 128) bf16 or None
    block_tables_hbm,   # (B, max_pages) int32
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 16, 128) u32
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    out_part_ref,       # (8, 128) f32
    lse_part_ref,       # (8, 128) f32
    bt_row_smem,        # (max_pages,) int32
    bt_sem,             # DMA semaphore
    k_vmem,             # (2, 128, 128) int8
    v_vmem,             # (2, 16, 128) u32
    ks_vmem,            # (2, 128) f32
    vs_vmem,            # (2, 128) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    ks_sems,            # DMA semaphore (2,)
    vs_sems,            # DMA semaphore (2,)
    *,
    num_splits: int,
    sm_scale: float,
    rotate_k: bool,
    rotate_v: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    split_idx = pl.program_id(2)

    seq_len = seq_lens_smem[b]
    far_end, p_start, p_end, has_part = _compute_split_bounds(seq_len, split_idx, num_splits)

    q_tile = q_ref[...]
    if rotate_k:
        q_eff = _fwht_rotate_tile_f32(q_tile, h_ref[...]).astype(jnp.bfloat16)
    else:
        q_eff = q_tile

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

    @pl.when(has_part)
    def _load_bt_and_start_first():
        bt_copy = pltpu.make_async_copy(block_tables_hbm.at[b, :], bt_row_smem, bt_sem)
        bt_copy.start()
        bt_copy.wait()
        _start_kv_dma(p_start)

    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)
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

        k_page_bf16 = k_vmem[slot].astype(jnp.bfloat16)        # (128, 128) bf16 (exact int8->bf16)
        v_page_bf16 = _unpack_kv_page_int4_vmem(v_vmem[slot])  # (128, 128) bf16
        k_scale_vec = ks_vmem[slot]                            # (128,) f32
        v_scale_vec = vs_vmem[slot]                            # (128,) f32

        raw_scores = jax.lax.dot_general(
            q_eff,
            k_page_bf16,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        scores = raw_scores * (k_scale_vec * sm_scale)[None, :]

        page_start_pos = p_idx * PAGE_SIZE
        kv_pos = page_start_pos + col_offsets
        valid = kv_pos <= far_end
        scores = jnp.where(valid[None, :], scores, -1e30)

        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp(scores - m_new), 0.0)
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        p_scaled = jnp.where(valid[None, :], p_exp * v_scale_vec[None, :], 0.0)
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
    if rotate_v:
        out_unrot = _fwht_rotate_tile_f32(out_part.astype(jnp.bfloat16), h_ref[...])
        out_part = jnp.where(has_part, out_unrot, 0.0)
    lse_part_col = jnp.where(has_part, m_final + jnp.log(safe_l), -jnp.inf)

    out_part_ref[...] = out_part
    lse_part_ref[...] = jnp.broadcast_to(lse_part_col, (8, HEAD_DIM))


def _far_paged_decode_k8v4_noh_kernel(
    seq_lens_smem,
    q_ref,
    block_tables_hbm,
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_part_ref,
    lse_part_ref,
    bt_row_smem,
    bt_sem,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    k_sems,
    v_sems,
    ks_sems,
    vs_sems,
    *,
    num_splits: int,
    sm_scale: float,
):
    _far_paged_decode_k8v4_body(
        seq_lens_smem,
        q_ref,
        None,
        block_tables_hbm,
        k_cache_hbm,
        k_scales_hbm,
        v_cache_hbm,
        v_scales_hbm,
        out_part_ref,
        lse_part_ref,
        bt_row_smem,
        bt_sem,
        k_vmem,
        v_vmem,
        ks_vmem,
        vs_vmem,
        k_sems,
        v_sems,
        ks_sems,
        vs_sems,
        num_splits=num_splits,
        sm_scale=sm_scale,
        rotate_k=False,
        rotate_v=False,
    )


def far_paged_decode_k8v4_pallas(
    q: jax.Array,               # (B, H_q, 128) bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    num_splits: int | None = None,
    rotate_k: bool = False,
    rotate_v: bool = True,
    scale: float | None = None,
    return_packed: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Pallas TPU v5p Split-K mixed INT8-K + FWHT-INT4-V far decode (`dist >= 1024`).

    Zero-recall-loss key quantization (`200 B/tok/KV-head`, `2.560x` smaller than BF16,
    `~0.90 GiB/chip` per 291K session), streaming only the active sequence's
    `block_tables[b, :]` row into SMEM (`O(max_pages)` SMEM independent of `B`), supporting
    Split-K + `return_packed=True` straight into `splitk_merge_gate_sink_pallas`.
    """
    b_sz, h_q, h_kv, gqa = _validate_k8v4_kv_cache(
        q, k_cache_i8, k_scales, v_cache_i4, v_scales
    )
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables shape ({b_sz}, max_pages), got {block_tables.shape}"
        )
    if seq_lens.shape != (b_sz,):
        raise ValueError(f"Expected seq_lens shape ({b_sz},), got {seq_lens.shape}")

    max_pages = block_tables.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits(b_sz, max_pages * PAGE_SIZE, h_kv=h_kv)
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    pad_gqa = 8 - gqa
    q_g = q.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, HEAD_DIM)
    if pad_gqa > 0:
        q_g = jnp.pad(q_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))

    k_scales_f32 = k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales.astype(jnp.float32)

    scratch_shapes = [
        pltpu.SMEM((max_pages,), jnp.int32),
        pltpu.SemaphoreType.DMA,
        pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
        pltpu.VMEM((2, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]

    use_h = rotate_k or rotate_v
    if use_h:
        h_sign_bf16 = hadamard_sign_matrix(HEAD_DIM, dtype=jnp.bfloat16)
        in_specs = [
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, s, *_: (b, kh, 0, 0)),
            pl.BlockSpec((HEAD_DIM, HEAD_DIM), lambda b, kh, s, *_: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]
        kernel_fn = functools.partial(
            _far_paged_decode_k8v4_body,
            num_splits=num_splits,
            sm_scale=sm_scale,
            rotate_k=rotate_k,
            rotate_v=rotate_v,
        )
        call_args = (
            seq_lens,
            q_g,
            h_sign_bf16,
            block_tables,
            k_cache_i8,
            k_scales_f32,
            v_cache_i4,
            v_scales_f32,
        )
    else:
        in_specs = [
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, s, *_: (b, kh, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]
        kernel_fn = functools.partial(
            _far_paged_decode_k8v4_noh_kernel,
            num_splits=num_splits,
            sm_scale=sm_scale,
        )
        call_args = (
            seq_lens,
            q_g,
            block_tables,
            k_cache_i8,
            k_scales_f32,
            v_cache_i4,
            v_scales_f32,
        )

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(b_sz, h_kv, num_splits),
        in_specs=in_specs,
        out_specs=[
            pl.BlockSpec((None, None, None, 8, HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)),
            pl.BlockSpec((None, None, None, 8, HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)),
        ],
        scratch_shapes=scratch_shapes,
    )

    out_pad, lse_pad = pl.pallas_call(
        kernel_fn,
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, 8, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, 8, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        ),
        name=f"inkling2_v5p_far_paged_decode_k8v4_s{num_splits}",
    )(*call_args)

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
# 3. Near-Window (1024) Relative-Bias FWHT-INT4 Paged Decode Kernel
# ===========================================================================
def _rel_paged_near_decode_fwht_int4_sweep(
    b,
    kh,
    seq_lens_smem,      # (B,) int32
    q_tile,             # (8, 128) bf16
    r_tile,             # (8, 16) bf16
    proj_tile,          # (16, 1152) bf16
    h_ref,              # (128, 128) bf16 or None
    block_tables_hbm,   # (B, max_pages) int32
    k_cache_hbm,        # (num_pages, H_kv, 16, 128) u32
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 16, 128) u32
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    bt_row_smem,        # (max_pages,) int32
    bt_sem,             # DMA semaphore
    k_vmem,             # (2, 16, 128) u32
    v_vmem,             # (2, 16, 128) u32
    ks_vmem,            # (2, 128) f32
    vs_vmem,            # (2, 128) f32
    bias_vmem,          # (8, 1152) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    ks_sems,            # DMA semaphore (2,)
    vs_sems,            # DMA semaphore (2,)
    *,
    sm_scale: float,
    rotate_k: bool,
    rotate_v: bool,
):
    """Double-buffered async FWHT-INT4 sweep over the near window (`dist < 1024`)."""
    seq_len = seq_lens_smem[b]
    q_pos = seq_len - 1
    q_page = q_pos >> 7
    q_off = q_pos & 127
    window_start = jnp.maximum(0, q_pos - (REL_EXTENT - 1))
    first_page_base = q_page - (NUM_NEAR_PAGES - 1)

    # Overlap per-sequence block_table row DMA with MXU bias dot + VPU roll + Q FWHT
    bt_copy = pltpu.make_async_copy(block_tables_hbm.at[b, :], bt_row_smem, bt_sem)
    bt_copy.start()

    # ONE MXU dot + ONE roll aligns relative biases for all 9 near pages into VMEM
    bias_rev = jnp.dot(r_tile, proj_tile, preferred_element_type=jnp.float32)  # (8, 1152) f32
    bias_vmem[...] = pltpu.roll(bias_rev, shift=q_off + 1, axis=1)

    if rotate_k:
        q_eff = _fwht_rotate_tile_f32(q_tile, h_ref[...]).astype(jnp.bfloat16)
    else:
        q_eff = q_tile

    bt_copy.wait()

    start_p_idx = jnp.maximum(0, -first_page_base)

    def _start_kv_dma(p_idx):
        logical_page = jnp.maximum(0, first_page_base + p_idx)
        phys_page = bt_row_smem[logical_page]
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
        logical_page = jnp.maximum(0, first_page_base + p_idx)
        phys_page = bt_row_smem[logical_page]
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

        k_page_bf16 = _unpack_kv_page_int4_vmem(k_vmem[slot])
        v_page_bf16 = _unpack_kv_page_int4_vmem(v_vmem[slot])
        k_scale_vec = ks_vmem[slot]
        v_scale_vec = vs_vmem[slot]

        raw_scores = jax.lax.dot_general(
            q_eff,
            k_page_bf16,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        scores = raw_scores * (k_scale_vec * sm_scale)[None, :]
        bias_page = bias_vmem[:, pl.ds(p_idx * PAGE_SIZE, PAGE_SIZE)]
        scores = scores + bias_page

        page_start_pos = (first_page_base + p_idx) * PAGE_SIZE
        kv_pos = page_start_pos + col_offsets
        valid = (kv_pos >= window_start) & (kv_pos <= q_pos)
        scores = jnp.where(valid[None, :], scores, -1e30)

        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp(scores - m_new), 0.0)
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        p_scaled = jnp.where(valid[None, :], p_exp * v_scale_vec[None, :], 0.0)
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

    out_f32 = acc_final / l_final
    if rotate_v:
        out_f32 = _fwht_rotate_tile_f32(out_f32.astype(jnp.bfloat16), h_ref[...])
    lse_col = m_final + jnp.log(l_final)
    return out_f32, lse_col


def _rel_paged_near_decode_fwht_int4_sink_kernel(
    seq_lens_smem,
    q_ref,
    r_ref,
    rel_proj_ref,
    gate_ref,
    sinks_ref,
    h_ref,
    block_tables_hbm,
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_ref,
    bt_row_smem,
    bt_sem,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    bias_vmem,
    k_sems,
    v_sems,
    ks_sems,
    vs_sems,
    *,
    sm_scale: float,
    rotate_k: bool,
    rotate_v: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    out_f32, lse_col = _rel_paged_near_decode_fwht_int4_sweep(
        b,
        kh,
        seq_lens_smem,
        q_ref[...],
        r_ref[...],
        rel_proj_ref[...],
        h_ref,
        block_tables_hbm,
        k_cache_hbm,
        k_scales_hbm,
        v_cache_hbm,
        v_scales_hbm,
        bt_row_smem,
        bt_sem,
        k_vmem,
        v_vmem,
        ks_vmem,
        vs_vmem,
        bias_vmem,
        k_sems,
        v_sems,
        ks_sems,
        vs_sems,
        sm_scale=sm_scale,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
    )
    lse_tile = jnp.broadcast_to(lse_col, (8, HEAD_DIM))
    gate_f32 = gate_ref[...].astype(jnp.float32)
    sink_f32 = sinks_ref[...]
    gated = out_f32 * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(lse_tile - sink_f32)
    out_ref[...] = gated.astype(jnp.bfloat16)


def _rel_paged_near_decode_fwht_int4_sink_noh_kernel(
    seq_lens_smem,
    q_ref,
    r_ref,
    rel_proj_ref,
    gate_ref,
    sinks_ref,
    block_tables_hbm,
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_ref,
    bt_row_smem,
    bt_sem,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    bias_vmem,
    k_sems,
    v_sems,
    ks_sems,
    vs_sems,
    *,
    sm_scale: float,
):
    _rel_paged_near_decode_fwht_int4_sink_kernel(
        seq_lens_smem,
        q_ref,
        r_ref,
        rel_proj_ref,
        gate_ref,
        sinks_ref,
        None,
        block_tables_hbm,
        k_cache_hbm,
        k_scales_hbm,
        v_cache_hbm,
        v_scales_hbm,
        out_ref,
        bt_row_smem,
        bt_sem,
        k_vmem,
        v_vmem,
        ks_vmem,
        vs_vmem,
        bias_vmem,
        k_sems,
        v_sems,
        ks_sems,
        vs_sems,
        sm_scale=sm_scale,
        rotate_k=False,
        rotate_v=False,
    )


def _rel_paged_near_decode_fwht_int4_lse_kernel(
    seq_lens_smem,
    q_ref,
    r_ref,
    rel_proj_ref,
    h_ref,
    block_tables_hbm,
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_ref,
    lse_ref,
    bt_row_smem,
    bt_sem,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    bias_vmem,
    k_sems,
    v_sems,
    ks_sems,
    vs_sems,
    *,
    sm_scale: float,
    rotate_k: bool,
    rotate_v: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    out_f32, lse_col = _rel_paged_near_decode_fwht_int4_sweep(
        b,
        kh,
        seq_lens_smem,
        q_ref[...],
        r_ref[...],
        rel_proj_ref[...],
        h_ref,
        block_tables_hbm,
        k_cache_hbm,
        k_scales_hbm,
        v_cache_hbm,
        v_scales_hbm,
        bt_row_smem,
        bt_sem,
        k_vmem,
        v_vmem,
        ks_vmem,
        vs_vmem,
        bias_vmem,
        k_sems,
        v_sems,
        ks_sems,
        vs_sems,
        sm_scale=sm_scale,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
    )
    out_ref[...] = out_f32
    lse_ref[...] = jnp.broadcast_to(lse_col, (8, HEAD_DIM))


def _rel_paged_near_decode_fwht_int4_lse_noh_kernel(
    seq_lens_smem,
    q_ref,
    r_ref,
    rel_proj_ref,
    block_tables_hbm,
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_ref,
    lse_ref,
    bt_row_smem,
    bt_sem,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    bias_vmem,
    k_sems,
    v_sems,
    ks_sems,
    vs_sems,
    *,
    sm_scale: float,
):
    _rel_paged_near_decode_fwht_int4_lse_kernel(
        seq_lens_smem,
        q_ref,
        r_ref,
        rel_proj_ref,
        None,
        block_tables_hbm,
        k_cache_hbm,
        k_scales_hbm,
        v_cache_hbm,
        v_scales_hbm,
        out_ref,
        lse_ref,
        bt_row_smem,
        bt_sem,
        k_vmem,
        v_vmem,
        ks_vmem,
        vs_vmem,
        bias_vmem,
        k_sems,
        v_sems,
        ks_sems,
        vs_sems,
        sm_scale=sm_scale,
        rotate_k=False,
        rotate_v=False,
    )


def rel_paged_near_decode_fwht_int4_pallas(
    q: jax.Array,                     # (B, H_q, 128) bf16
    r: jax.Array,                     # (B, H_q, 16) bf16
    rel_proj: jax.Array,              # (16, 1152) pre-prepared OR (16, 1024) raw bf16
    k_cache_i4: jax.Array,            # (num_pages, H_kv, 16, 128) uint32
    k_scales: jax.Array,              # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,            # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,              # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,          # (B, max_pages) int32
    seq_lens: jax.Array,              # (B,) int32
    gate: jax.Array | None = None,    # (B, H_q, 128) bf16 (required if apply_sink=True)
    sinks: jax.Array | None = None,   # (B, H_q) f32 (required if apply_sink=True)
    *,
    apply_sink: bool = True,
    rotate_k: bool = True,
    rotate_v: bool = True,
    scale: float | None = None,
):
    """Fused Pallas TPU v5p FWHT-INT4 relative-bias paged decode over near window (1024).

    Streams only the active sequence's `block_tables[b, :]` row into SMEM (`O(max_pages)`
    SMEM independent of `B`), overlapped with the relative-bias MXU dot + roll.

    Returns:
      - `apply_sink=True` (SWA): gated `bf16` `(B, H_q, 128)`.
      - `apply_sink=False` (global near): `(out_near_f32 (B, H_q, 128), lse_near_f32 (B, H_q))`.
    """
    b_sz, h_q, h_kv, gqa = _validate_int4_kv_cache(
        q, k_cache_i4, k_scales, v_cache_i4, v_scales
    )
    if r.shape[-1] != D_REL:
        raise ValueError(f"Expected d_rel={D_REL}, got {r.shape[-1]}")
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables shape ({b_sz}, max_pages), got {block_tables.shape}"
        )
    if seq_lens.shape != (b_sz,):
        raise ValueError(f"Expected seq_lens shape ({b_sz},), got {seq_lens.shape}")
    rel_proj_rev_pad = _resolve_rel_proj_rev_pad(rel_proj)

    max_pages = block_tables.shape[1]
    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    pad_gqa = 8 - gqa

    q_g = q.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, HEAD_DIM)
    r_g = r.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, D_REL)
    if pad_gqa > 0:
        q_g = jnp.pad(q_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        r_g = jnp.pad(r_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))

    k_scales_f32 = k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales.astype(jnp.float32)
    use_h = rotate_k or rotate_v

    scratch_shapes = [
        pltpu.SMEM((max_pages,), jnp.int32),
        pltpu.SemaphoreType.DMA,
        pltpu.VMEM((2, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32),
        pltpu.VMEM((2, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32),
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
        gate_g = gate.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, HEAD_DIM)
        sinks_g = sinks.astype(jnp.float32).reshape(b_sz, h_kv, gqa, 1)
        if pad_gqa > 0:
            gate_g = jnp.pad(gate_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
            sinks_g = jnp.pad(sinks_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        sinks_tile = jnp.broadcast_to(sinks_g, (b_sz, h_kv, 8, HEAD_DIM))

        base_in_specs = [
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, D_REL), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((D_REL, REL_PROJ_ALIGNED_COLS), lambda b, kh, *_: (0, 0)),
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
        ]
        hbm_specs = [pl.BlockSpec(memory_space=pltpu.HBM)] * 5

        if use_h:
            h_sign_bf16 = hadamard_sign_matrix(HEAD_DIM, dtype=jnp.bfloat16)
            in_specs = (
                base_in_specs
                + [pl.BlockSpec((HEAD_DIM, HEAD_DIM), lambda b, kh, *_: (0, 0))]
                + hbm_specs
            )
            kernel_fn = functools.partial(
                _rel_paged_near_decode_fwht_int4_sink_kernel,
                sm_scale=sm_scale,
                rotate_k=rotate_k,
                rotate_v=rotate_v,
            )
            call_args = (
                seq_lens,
                q_g,
                r_g,
                rel_proj_rev_pad,
                gate_g,
                sinks_tile,
                h_sign_bf16,
                block_tables,
                k_cache_i4,
                k_scales_f32,
                v_cache_i4,
                v_scales_f32,
            )
        else:
            in_specs = base_in_specs + hbm_specs
            kernel_fn = functools.partial(
                _rel_paged_near_decode_fwht_int4_sink_noh_kernel,
                sm_scale=sm_scale,
            )
            call_args = (
                seq_lens,
                q_g,
                r_g,
                rel_proj_rev_pad,
                gate_g,
                sinks_tile,
                block_tables,
                k_cache_i4,
                k_scales_f32,
                v_cache_i4,
                v_scales_f32,
            )

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(b_sz, h_kv),
            in_specs=in_specs,
            out_specs=pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            scratch_shapes=scratch_shapes,
        )
        out_pad = pl.pallas_call(
            kernel_fn,
            out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.bfloat16),
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
            ),
            name="inkling2_v5p_rel_paged_near_decode_fwht_int4_sink",
        )(*call_args)
        return out_pad[:, :, :gqa, :].reshape(b_sz, h_q, HEAD_DIM)

    # Global near branch (apply_sink=False)
    base_in_specs = [
        pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
        pl.BlockSpec((None, None, 8, D_REL), lambda b, kh, *_: (b, kh, 0, 0)),
        pl.BlockSpec((D_REL, REL_PROJ_ALIGNED_COLS), lambda b, kh, *_: (0, 0)),
    ]
    hbm_specs = [pl.BlockSpec(memory_space=pltpu.HBM)] * 5

    if use_h:
        h_sign_bf16 = hadamard_sign_matrix(HEAD_DIM, dtype=jnp.bfloat16)
        in_specs = (
            base_in_specs
            + [pl.BlockSpec((HEAD_DIM, HEAD_DIM), lambda b, kh, *_: (0, 0))]
            + hbm_specs
        )
        kernel_fn = functools.partial(
            _rel_paged_near_decode_fwht_int4_lse_kernel,
            sm_scale=sm_scale,
            rotate_k=rotate_k,
            rotate_v=rotate_v,
        )
        call_args = (
            seq_lens,
            q_g,
            r_g,
            rel_proj_rev_pad,
            h_sign_bf16,
            block_tables,
            k_cache_i4,
            k_scales_f32,
            v_cache_i4,
            v_scales_f32,
        )
    else:
        in_specs = base_in_specs + hbm_specs
        kernel_fn = functools.partial(
            _rel_paged_near_decode_fwht_int4_lse_noh_kernel,
            sm_scale=sm_scale,
        )
        call_args = (
            seq_lens,
            q_g,
            r_g,
            rel_proj_rev_pad,
            block_tables,
            k_cache_i4,
            k_scales_f32,
            v_cache_i4,
            v_scales_f32,
        )

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(b_sz, h_kv),
        in_specs=in_specs,
        out_specs=[
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
        ],
        scratch_shapes=scratch_shapes,
    )
    out_pad, lse_pad = pl.pallas_call(
        kernel_fn,
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name="inkling2_v5p_rel_paged_near_decode_fwht_int4_lse",
    )(*call_args)
    out_near = out_pad[:, :, :gqa, :].reshape(b_sz, h_q, HEAD_DIM)
    lse_near = lse_pad[:, :, :gqa, 0].reshape(b_sz, h_q)
    return out_near, lse_near


# ===========================================================================
# 4. Lever #4 End-to-End Adaptive Near-INT8 / Far-FWHT-INT4 & K8V4 Wrappers
# ===========================================================================
def adaptive_near_int8_far_fwht_int4_decode_pallas(
    q: jax.Array,                           # (B, H_q, 128) bf16
    r: jax.Array,                           # (B, H_q, 16) bf16
    rel_proj: jax.Array,                    # (16, 1152) pre-prepared OR (16, 1024) raw bf16
    k_near_i8: jax.Array,                   # (num_near_pages, H_kv, 128, 128) int8
    k_near_scales: jax.Array,               # (num_near_pages, H_kv, 128) f32
    v_near_i8: jax.Array,                   # (num_near_pages, H_kv, 128, 128) int8
    v_near_scales: jax.Array,               # (num_near_pages, H_kv, 128) f32
    k_far_i4: jax.Array,                    # (num_far_pages, H_kv, 16, 128) uint32
    k_far_scales: jax.Array,                # (num_far_pages, H_kv, 128) f32
    v_far_i4: jax.Array,                    # (num_far_pages, H_kv, 16, 128) uint32
    v_far_scales: jax.Array,                # (num_far_pages, H_kv, 128) f32
    block_tables_near: jax.Array,           # (B, max_pages) int32
    seq_lens: jax.Array,                    # (B,) int32
    gate: jax.Array,                        # (B, H_q, 128) bf16
    sinks: jax.Array,                       # (B, H_q) f32
    *,
    block_tables_far: jax.Array | None = None,
    num_splits: int | None = None,
    rotate_k: bool = True,
    rotate_v: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """Lever #4 Adaptive Near-INT8 / Far-FWHT-INT4 global decode on TPU v5p.

    Pipeline:
      1. `rel_paged_near_decode_int8_pallas(..., apply_sink=False)` over recent 1024 tokens
         in high-precision symmetric INT8 (43.8 dB SNR).
      2. `far_paged_decode_fwht_int4_pallas(..., return_packed=True)` over aged `dist >= 1024`
         pages evicted to FWHT-INT4 (`3.765x` HBM3 reduction vs BF16, Split-K across MegaCore).
      3. `splitk_merge_gate_sink_pallas(...)` fusing multi-split reduction + near/far LSE
         merge + Inkling 2 gated sink in ONE VMEM pass.
    """
    rel_proj_rev_pad = _resolve_rel_proj_rev_pad(rel_proj)
    bt_far = block_tables_near if block_tables_far is None else block_tables_far
    b_sz = q.shape[0]
    h_kv = k_far_i4.shape[1]
    if k_near_i8.shape[1] != h_kv:
        raise ValueError(
            f"Near H_kv={k_near_i8.shape[1]} != far H_kv={h_kv}"
        )
    if num_splits is None:
        num_splits = choose_num_splits(b_sz, bt_far.shape[1] * PAGE_SIZE, h_kv=h_kv)

    out_near, lse_near = rel_paged_near_decode_int8_pallas(
        q,
        r,
        rel_proj_rev_pad,
        k_near_i8,
        k_near_scales,
        v_near_i8,
        v_near_scales,
        block_tables_near,
        seq_lens,
        apply_sink=False,
        scale=scale,
    )
    out_parts_pad, lse_parts_pad = far_paged_decode_fwht_int4_pallas(
        q,
        k_far_i4,
        k_far_scales,
        v_far_i4,
        v_far_scales,
        bt_far,
        seq_lens,
        num_splits=num_splits,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
        scale=scale,
        return_packed=True,
    )
    return splitk_merge_gate_sink_pallas(
        out_near,
        lse_near,
        out_parts_pad,
        lse_parts_pad,
        gate,
        sinks,
        h_kv=h_kv,
    )


def adaptive_near_int8_far_k8v4_decode_pallas(
    q: jax.Array,                           # (B, H_q, 128) bf16
    r: jax.Array,                           # (B, H_q, 16) bf16
    rel_proj: jax.Array,                    # (16, 1152) pre-prepared OR (16, 1024) raw bf16
    k_near_i8: jax.Array,                   # (num_near_pages, H_kv, 128, 128) int8
    k_near_scales: jax.Array,               # (num_near_pages, H_kv, 128) f32
    v_near_i8: jax.Array,                   # (num_near_pages, H_kv, 128, 128) int8
    v_near_scales: jax.Array,               # (num_near_pages, H_kv, 128) f32
    k_far_i8: jax.Array,                    # (num_far_pages, H_kv, 128, 128) int8
    k_far_scales: jax.Array,                # (num_far_pages, H_kv, 128) f32
    v_far_i4: jax.Array,                    # (num_far_pages, H_kv, 16, 128) uint32
    v_far_scales: jax.Array,                # (num_far_pages, H_kv, 128) f32
    block_tables_near: jax.Array,           # (B, max_pages) int32
    seq_lens: jax.Array,                    # (B,) int32
    gate: jax.Array,                        # (B, H_q, 128) bf16
    sinks: jax.Array,                       # (B, H_q) f32
    *,
    block_tables_far: jax.Array | None = None,
    num_splits: int | None = None,
    rotate_k: bool = False,
    rotate_v: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """Adaptive Near-INT8 / Far-K8V4 global decode on TPU v5p (zero K recall loss)."""
    rel_proj_rev_pad = _resolve_rel_proj_rev_pad(rel_proj)
    bt_far = block_tables_near if block_tables_far is None else block_tables_far
    b_sz = q.shape[0]
    h_kv = k_far_i8.shape[1]
    if k_near_i8.shape[1] != h_kv:
        raise ValueError(f"Near H_kv={k_near_i8.shape[1]} != far H_kv={h_kv}")
    if num_splits is None:
        num_splits = choose_num_splits(b_sz, bt_far.shape[1] * PAGE_SIZE, h_kv=h_kv)

    out_near, lse_near = rel_paged_near_decode_int8_pallas(
        q,
        r,
        rel_proj_rev_pad,
        k_near_i8,
        k_near_scales,
        v_near_i8,
        v_near_scales,
        block_tables_near,
        seq_lens,
        apply_sink=False,
        scale=scale,
    )
    out_parts_pad, lse_parts_pad = far_paged_decode_k8v4_pallas(
        q,
        k_far_i8,
        k_far_scales,
        v_far_i4,
        v_far_scales,
        bt_far,
        seq_lens,
        num_splits=num_splits,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
        scale=scale,
        return_packed=True,
    )
    return splitk_merge_gate_sink_pallas(
        out_near,
        lse_near,
        out_parts_pad,
        lse_parts_pad,
        gate,
        sinks,
        h_kv=h_kv,
    )


def global_paged_decode_fwht_int4_pallas(
    q: jax.Array,                   # (B, H_q, 128) bf16
    r: jax.Array,                   # (B, H_q, 16) bf16
    rel_proj: jax.Array,            # (16, 1152) pre-prepared OR (16, 1024) raw bf16
    k_cache_i4: jax.Array,          # (num_pages, H_kv, 16, 128) uint32
    k_scales: jax.Array,            # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,          # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,            # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,        # (B, max_pages) int32
    seq_lens: jax.Array,            # (B,) int32
    gate: jax.Array,                # (B, H_q, 128) bf16
    sinks: jax.Array,               # (B, H_q) f32
    *,
    num_splits: int | None = None,
    rotate_k: bool = True,
    rotate_v: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """100% FWHT-INT4 global decode (near FWHT-INT4 + Split-K far FWHT-INT4 + gate_sink)."""
    rel_proj_rev_pad = _resolve_rel_proj_rev_pad(rel_proj)
    b_sz = q.shape[0]
    h_kv = k_cache_i4.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits(b_sz, block_tables.shape[1] * PAGE_SIZE, h_kv=h_kv)

    out_near, lse_near = rel_paged_near_decode_fwht_int4_pallas(
        q,
        r,
        rel_proj_rev_pad,
        k_cache_i4,
        k_scales,
        v_cache_i4,
        v_scales,
        block_tables,
        seq_lens,
        apply_sink=False,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
        scale=scale,
    )
    out_parts_pad, lse_parts_pad = far_paged_decode_fwht_int4_pallas(
        q,
        k_cache_i4,
        k_scales,
        v_cache_i4,
        v_scales,
        block_tables,
        seq_lens,
        num_splits=num_splits,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
        scale=scale,
        return_packed=True,
    )
    return splitk_merge_gate_sink_pallas(
        out_near,
        lse_near,
        out_parts_pad,
        lse_parts_pad,
        gate,
        sinks,
        h_kv=h_kv,
    )


__all__ = [
    "ALLOWED_NUM_SPLITS",
    "adaptive_near_int8_far_fwht_int4_decode_pallas",
    "adaptive_near_int8_far_k8v4_decode_pallas",
    "choose_num_splits",
    "evict_int8_page_to_fwht_int4",
    "evict_v_int8_page_to_fwht_int4",
    "far_paged_decode_fwht_int4_pallas",
    "far_paged_decode_k8v4_pallas",
    "global_paged_decode_fwht_int4_pallas",
    "hadamard_matrix",
    "quantize_pack_kv_int4",
    "rel_paged_near_decode_fwht_int4_pallas",
    "scatter_page_kv_int4",
    "unpack_kv_int4_ref",
]
