"""Pallas TPU v5p 291K INT8 & FWHT-INT4 Spec-Verify (`q_group`) Attention Kernels.

Extends Inkling 2 Small's BF16 spec-verify (`rel_grouped_and_prefix_attention.py`),
291K+ INT8 Split-K & O(1) SWA ring (`splitk_int8_attention.py`), and Lever #4 FWHT-INT4 /
K8V4 adaptive decode (`kv_fwht_int4_attention.py`) to multi-token DSpark speculative
verification (`q_group in {2, 4, 8}`, e.g. 1 anchor + 7 drafts = 8 consecutive tokens/seq)
on 4-chip TPU `v5p-8` (`TP=4: 12 Q / 2 KV heads, gqa=6, D=128, d_rel=16, rel_extent=1024,
page_size=128`):

  1. `rel_spec_verify_ring_int8_pallas`:
       - Multi-token (`q_group in {2, 4, 8}`, or any `1..128`) INT8 near-window & O(1) SWA
         ring-buffer verify kernel packing `q_group * 8` exact TPU sublane rows (`64` rows at
         `q_group=8` -> 8x KV reuse x 1.939x INT8 = 15.5x less KV HBM3 traffic vs ungrouped
         BF16!).
       - Double-buffered async DMA (`2 x (128, 128) int8` + `2 x (128,) f32` scales) +
         deferred per-token scaling (`scores * k_scale`, `p_exp * v_scale`, NaN-safe on
         masked/stale slots) + 10-page (`1280`-col) zero-gather `pltpu.roll` relative bias.
       - O(1) SWA ring buffer (`ring_pages >= 10`, e.g. `ring_pages = 10` -> 27.03 MB/chip
         across all 40 SWA layers even at `seq_len = 291,000+`) when `ring_pages is not None`,
         and SMEM-safe per-row `block_tables_hbm.at[b, :] -> SMEM((max_pages,), int32)` DMA
         overlapped with bias dots when `ring_pages is None` (never overflows v5p's 1 MiB
         SMEM even at `B=64, max_pages=4096`!).
       - Dual mode: `apply_sink=True` (SWA-1024 fused `gate_sink` -> `bf16`) and
         `apply_sink=False` (global near `[near_start .. q_pos_t]` -> `(out_near_f32,
         lse_near_f32)` with `return_packed=True` zero-reshape handoff!).

  2. Split-K Far `q_group` Verify Kernels (`grid = (B, H_kv, num_splits)`, per-row SMEM):
       - `far_spec_verify_splitk_int8_pallas`: INT8 Split-K far verify over strictly-far
         pages `kv_pos < near_start = max(0, base_pos - 1023)` (zero relative bias, zero
         overlap & zero gap against the 10-page global-near pass for every `t in 0..q_group-1`,
         zero DMAs on empty splits).
       - `far_spec_verify_splitk_fwht_int4_pallas`: FWHT-INT4 (`(num_pages, H_kv, 16, 128)`
         `uint32`) Split-K far verify (`Q_rot = Q @ H_128` once in prologue overlapped with
         page-table row DMA, branchless 4-bit shift+mask unpack, `out = out_rot @ H_128`
         once in epilogue -> 8x reuse x 3.765x INT4 = ~30x less HBM3 traffic than BF16
         ungrouped decode!). Also supports `kv_mode="k8v4"`.
       - `far_spec_verify_splitk_k8v4_pallas`: Mixed INT8-K + FWHT-INT4-V Split-K far verify
         (zero K recall loss, 8x reuse x 2.56x = 20.5x less HBM3 traffic than BF16 ungrouped).

  3. `spec_verify_splitk_merge_gate_sink_pallas`:
       - `grid = (B, H_kv)`, **`temp = 0 B`** on packed `(B, H_kv, S, q_group * 8, 128)` f32
         tiles, fusing multi-split FlashDecoding LSE reduce + near/far LSE merge + Inkling 2
         `gate_sink` for ALL `q_group` tokens in ONE VMEM pass.

  4. Unified 1-Call Global Verify Wrappers (zero intermediate reshapes):
       - `global_spec_verify_int8_pallas`
       - `adaptive_spec_verify_near_int8_far_fwht_int4_pallas`
       - `adaptive_spec_verify_near_int8_far_k8v4_pallas`
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.ref.rel_grouped_and_prefix_attention import (
    PREFIX_REL_PROJ_COLS,
    SPEC_NUM_NEAR_PAGES,
    SPEC_REL_PROJ_COLS,
    prepare_rel_proj_spec_padded,
)
from models.inkling2_small.ref.spec_verify_quant_attention import (
    ALLOWED_NUM_SPLITS_LONG_CTX,
    INT4_BANDS,
    INT4_NIBBLES_PER_U32,
    INT4_PACKED_ROWS,
    INT4_SUBLANES,
    INT4_ZERO_OFFSET,
    PAGE_SIZE,
    SPEC_RING_PAGES,
    choose_num_splits_long_ctx,
    hadamard_sign_matrix,
    scatter_spec_swa_ring_kv_int8,
)
from models.inkling2_small.spec import D_REL, HEAD_DIM, KV_HEADS_PER_CHIP, REL_EXTENT

_INV_SQRT_HEAD_DIM = float(1.0 / math.sqrt(HEAD_DIM))
_EMPTY_LSE_THRESHOLD = -1e20
LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


# ===========================================================================
# Shared Packing, Unpacking, Validation & VMEM Primitives
# ===========================================================================
def _pack_spec_tensor(
    x: jax.Array, b_sz: int, q_group: int, h_kv: int, gqa: int
) -> jax.Array:
    """Pack `(B, Q_GROUP, H_q, C)` -> `(B, H_kv, Q_GROUP * 8, C)` (8 sublanes/draft token)."""
    c = x.shape[-1]
    xg = jnp.transpose(x.reshape(b_sz, q_group, h_kv, gqa, c), (0, 2, 1, 3, 4))
    pad_gqa = 8 - gqa
    if pad_gqa > 0:
        xg = jnp.pad(xg, ((0, 0), (0, 0), (0, 0), (0, pad_gqa), (0, 0)))
    return xg.reshape(b_sz, h_kv, q_group * 8, c)


def _unpack_spec_out(
    out_pad: jax.Array, b_sz: int, q_group: int, h_kv: int, gqa: int, h_q: int
) -> jax.Array:
    """Unpack `(B, H_kv, Q_GROUP * 8, D)` -> `(B, Q_GROUP, H_q, D)`."""
    out = out_pad.reshape(b_sz, h_kv, q_group, 8, HEAD_DIM)[:, :, :, :gqa, :]
    return jnp.transpose(out, (0, 2, 1, 3, 4)).reshape(b_sz, q_group, h_q, HEAD_DIM)


def _unpack_spec_lse(
    lse_pad: jax.Array, b_sz: int, q_group: int, h_kv: int, gqa: int, h_q: int
) -> jax.Array:
    """Unpack `(B, H_kv, Q_GROUP * 8, D)` -> `(B, Q_GROUP, H_q)`."""
    lse = lse_pad[:, :, :, 0].reshape(b_sz, h_kv, q_group, 8)[:, :, :, :gqa]
    return jnp.transpose(lse, (0, 2, 1, 3)).reshape(b_sz, q_group, h_q)


def _unpack_spec_parts(
    out_pad: jax.Array,
    lse_pad: jax.Array,
    b_sz: int,
    q_group: int,
    h_kv: int,
    gqa: int,
    h_q: int,
    num_splits: int,
) -> tuple[jax.Array, jax.Array]:
    """Unpack `(B, H_kv, S, Q_GROUP * 8, D)` -> `(B, Q_GROUP, H_q, S, D)` & `(B, Q_GROUP, H_q, S)`."""
    out_u = out_pad.reshape(b_sz, h_kv, num_splits, q_group, 8, HEAD_DIM)[
        :, :, :, :, :gqa, :
    ]
    out_parts = jnp.transpose(out_u, (0, 3, 1, 4, 2, 5)).reshape(
        b_sz, q_group, h_q, num_splits, HEAD_DIM
    )
    lse_u = lse_pad[:, :, :, :, 0].reshape(b_sz, h_kv, num_splits, q_group, 8)[
        :, :, :, :, :gqa
    ]
    lse_parts = jnp.transpose(lse_u, (0, 3, 1, 4, 2)).reshape(
        b_sz, q_group, h_q, num_splits
    )
    return out_parts, lse_parts


def _pack_spec_sinks_tile(
    sinks: jax.Array, b_sz: int, q_group: int, h_q: int, h_kv: int, gqa: int
) -> jax.Array:
    """Accept `(B, Q_GROUP, H_q)` or `(B, H_q)` sinks and pack to `(B, H_kv, Q_GROUP * 8, 128)` f32."""
    sinks_f32 = sinks if sinks.dtype == jnp.float32 else sinks.astype(jnp.float32)
    if sinks_f32.ndim == 2:
        if sinks_f32.shape != (b_sz, h_q):
            raise ValueError(f"Expected 2D sinks shape {(b_sz, h_q)}, got {sinks_f32.shape}")
        sinks_f32 = jnp.broadcast_to(sinks_f32[:, None, :], (b_sz, q_group, h_q))
    elif sinks_f32.shape != (b_sz, q_group, h_q):
        raise ValueError(
            f"Expected 3D sinks shape {(b_sz, q_group, h_q)}, got {sinks_f32.shape}"
        )
    sinks_pack = _pack_spec_tensor(sinks_f32[..., None], b_sz, q_group, h_kv, gqa)
    return jnp.broadcast_to(sinks_pack, (b_sz, h_kv, q_group * 8, HEAD_DIM))


def _prepare_spec_rel_proj(rel_proj: jax.Array) -> jax.Array:
    if rel_proj.shape == (D_REL, REL_EXTENT):
        return prepare_rel_proj_spec_padded(rel_proj)
    if rel_proj.shape == (D_REL, SPEC_REL_PROJ_COLS):
        return rel_proj if rel_proj.dtype == jnp.bfloat16 else rel_proj.astype(jnp.bfloat16)
    if rel_proj.shape == (D_REL, PREFIX_REL_PROJ_COLS):
        return rel_proj[:, :SPEC_REL_PROJ_COLS].astype(jnp.bfloat16)
    raise ValueError(
        f"Expected rel_proj shape {(D_REL, REL_EXTENT)}, {(D_REL, SPEC_REL_PROJ_COLS)}, "
        f"or {(D_REL, PREFIX_REL_PROJ_COLS)}, got {rel_proj.shape}"
    )


def _resolve_base_positions(
    seq_lens: jax.Array, q_group: int, q_starts: jax.Array | None, b_sz: int
) -> jax.Array:
    if q_starts is None:
        if seq_lens.shape != (b_sz,):
            raise ValueError(f"Expected seq_lens shape ({b_sz},), got {seq_lens.shape}")
        return seq_lens.astype(jnp.int32) - jnp.int32(q_group)
    if q_starts.shape != (b_sz,):
        raise ValueError(f"Expected q_starts shape ({b_sz},), got {q_starts.shape}")
    return q_starts.astype(jnp.int32)


def _validate_spec_q(q: jax.Array, h_kv: int) -> tuple[int, int, int, int]:
    if q.ndim != 4:
        raise ValueError(f"Expected 4D q (B, Q_GROUP, H_q, {HEAD_DIM}), got {q.shape}")
    b_sz, q_group, h_q, d = q.shape
    if d != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
    if not (1 <= q_group <= PAGE_SIZE):
        raise ValueError(f"q_group={q_group} must be in [1, {PAGE_SIZE}]")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    gqa = h_q // h_kv
    if gqa > 8:
        raise ValueError(f"gqa={gqa} > 8 not supported in single-VREG sublane packing")
    return b_sz, q_group, h_q, gqa


def _validate_spec_int8_kv(
    q: jax.Array,
    k_cache_i8: jax.Array,
    k_scales: jax.Array,
    v_cache_i8: jax.Array,
    v_scales: jax.Array,
) -> tuple[int, int, int, int, int]:
    if k_cache_i8.ndim != 4 or v_cache_i8.ndim != 4:
        raise ValueError(
            f"Expected 4D (num_pages, H_kv, {PAGE_SIZE}, {HEAD_DIM}) int8 KV caches, "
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
            f"Expected page_size={PAGE_SIZE}, head_dim={HEAD_DIM}, got ({page_size}, {kv_d})"
        )
    expected_scale_shape = (num_pages, h_kv, PAGE_SIZE)
    if k_scales.shape != expected_scale_shape or v_scales.shape != expected_scale_shape:
        raise ValueError(
            f"Expected scale shape {expected_scale_shape}, "
            f"got k_scales={k_scales.shape}, v_scales={v_scales.shape}"
        )
    b_sz, q_group, h_q, gqa = _validate_spec_q(q, h_kv)
    return b_sz, q_group, h_q, h_kv, gqa


def _validate_spec_int4_kv(
    q: jax.Array,
    k_cache_i4: jax.Array,
    k_scales: jax.Array,
    v_cache_i4: jax.Array,
    v_scales: jax.Array,
) -> tuple[int, int, int, int, int]:
    if k_cache_i4.ndim != 4 or v_cache_i4.ndim != 4:
        raise ValueError(
            f"Expected 4D (num_pages, H_kv, {INT4_PACKED_ROWS}, {HEAD_DIM}) u32 KV caches, "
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
            f"Expected packed page ({INT4_PACKED_ROWS}, {HEAD_DIM}), got ({packed_rows}, {kv_d})"
        )
    expected_scale_shape = (num_pages, h_kv, PAGE_SIZE)
    if k_scales.shape != expected_scale_shape or v_scales.shape != expected_scale_shape:
        raise ValueError(
            f"Expected scale shape {expected_scale_shape}, "
            f"got k_scales={k_scales.shape}, v_scales={v_scales.shape}"
        )
    b_sz, q_group, h_q, gqa = _validate_spec_q(q, h_kv)
    return b_sz, q_group, h_q, h_kv, gqa


def _validate_spec_k8v4_kv(
    q: jax.Array,
    k_cache_i8: jax.Array,
    k_scales: jax.Array,
    v_cache_i4: jax.Array,
    v_scales: jax.Array,
) -> tuple[int, int, int, int, int]:
    if k_cache_i8.ndim != 4 or v_cache_i4.ndim != 4:
        raise ValueError(
            f"Expected 4D K8V4 caches, got k={k_cache_i8.shape}, v={v_cache_i4.shape}"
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
            f"Mismatched K/V pool dims: k={(num_pages, h_kv)} vs v={(v_pages, v_hkv)}"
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
    b_sz, q_group, h_q, gqa = _validate_spec_q(q, h_kv)
    return b_sz, q_group, h_q, h_kv, gqa


def _unpack_kv_page_int4_vmem(q4_16: jax.Array) -> jax.Array:
    """Branchless VPU unpack of `(16, 128)` uint32 KV page -> `(128, 128)` bf16."""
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
    return jnp.concatenate(chunks, axis=0)  # (128, 128) bf16


def _fwht_rotate_tile_f32(x_bf16: jax.Array, h_sign_bf16: jax.Array) -> jax.Array:
    """Single-MXU-pass orthogonal Sylvester FWHT rotation: `(x @ S_128) * (1 / sqrt(128))`."""
    return (
        jax.lax.dot_general(
            x_bf16,
            h_sign_bf16,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        * _INV_SQRT_HEAD_DIM
    )


def _compute_spec_split_bounds(base_pos, split_idx, num_splits: int):
    """Compute strictly-far Split-K page bounds (`kv_pos < near_start = max(0, base_pos - 1023)`)."""
    far_end = base_pos - jnp.int32(REL_EXTENT)
    num_far_tokens = jnp.maximum(jnp.int32(0), base_pos - jnp.int32(REL_EXTENT - 1))
    num_far_pages = (num_far_tokens + jnp.int32(PAGE_SIZE - 1)) >> 7

    if num_splits == 1:
        pages_per_split = num_far_pages
    elif (num_splits & (num_splits - 1)) == 0:
        split_shift = num_splits.bit_length() - 1
        pages_per_split = (num_far_pages + jnp.int32(num_splits - 1)) >> split_shift
    else:
        pages_per_split = (num_far_pages + jnp.int32(num_splits - 1)) // jnp.int32(num_splits)

    p_start_raw = split_idx * pages_per_split
    p_end = jnp.minimum(p_start_raw + pages_per_split, num_far_pages)
    p_start = jnp.minimum(p_start_raw, p_end)
    has_part = p_start < p_end
    return far_end, p_start, p_end, has_part


def _ring_slot_fn(swa_block_tables_smem, b, ring_pages: int):
    if (ring_pages & (ring_pages - 1)) == 0:
        mask = jnp.int32(ring_pages - 1)
        return lambda lp: swa_block_tables_smem[b, lp & mask]
    rp = jnp.int32(ring_pages)
    return lambda lp: swa_block_tables_smem[b, lp % rp]


# ===========================================================================
# 1. Near-Window & O(1) SWA-Ring INT8 `q_group` Spec-Verify Kernel
# ===========================================================================
def _rel_spec_verify_near_int8_sweep(
    *,
    kh,
    base_pos,
    resolve_phys_page,
    q_tile,             # (Q_GROUP * 8, 128) bf16
    r_ref,              # VMEM ref (Q_GROUP * 8, 16) bf16
    proj_tile,          # (16, 1280) bf16
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    k_vmem,             # (2, 128, 128) int8
    v_vmem,             # (2, 128, 128) int8
    ks_vmem,            # (2, 128) f32
    vs_vmem,            # (2, 128) f32
    bias_vmem,          # (Q_GROUP * 8, 1280) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    ks_sems,            # DMA semaphore (2,)
    vs_sems,            # DMA semaphore (2,)
    q_group: int,
    sm_scale: float,
    is_local: bool,
    pre_bias_hook=None,
    post_bias_hook=None,
):
    """Core double-buffered INT8 near-window sweep for `q_group` consecutive draft tokens.

    Sweeps active logical pages `[min_near_page .. last_page]` (at most `SPEC_NUM_NEAR_PAGES=10`
    pages, handling 128-token page crossings cleanly) with zero-gather `pltpu.roll` relative
    bias, deferred `k_scale`/`v_scale`, and NaN-safe masking of stale/uninitialized slots.
    """
    m_rows = q_group * 8

    q_pos_first = base_pos
    q_pos_last = base_pos + jnp.int32(q_group - 1)
    last_page = q_pos_last >> 7
    first_page_base = last_page - jnp.int32(SPEC_NUM_NEAR_PAGES - 1)  # last_page - 9
    near_start = jnp.maximum(jnp.int32(0), q_pos_first - jnp.int32(REL_EXTENT - 1))
    min_near_page = near_start >> 7
    start_p_idx = min_near_page - first_page_base  # strictly in [0..9]

    if pre_bias_hook is not None:
        pre_bias_hook()

    # Zero-gather 10-page VMEM relative bias: 1 MXU dot + 1 pltpu.roll per draft token (pre-scaled by LOG2E)
    base_shift = (base_pos - first_page_base * jnp.int32(PAGE_SIZE)) - jnp.int32(REL_EXTENT - 1)
    log2e_f32 = jnp.float32(LOG2E)
    sm_scale_log2 = float(sm_scale * LOG2E)

    def _bias_body(t, _):
        r_t = r_ref[pl.ds(t * 8, 8), :]  # (8, 16) bf16
        bias_rev_t = jax.lax.dot_general(
            r_t,
            proj_tile,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # (8, 1280) f32
        bias_vmem[pl.ds(t * 8, 8), :] = pltpu.roll(bias_rev_t, shift=base_shift + t, axis=1) * log2e_f32

    jax.lax.fori_loop(0, q_group, _bias_body, None)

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

    tok_offsets_mat = jax.lax.broadcasted_iota(jnp.int32, (m_rows, PAGE_SIZE), 0) >> 3
    q_pos_mat = base_pos + tok_offsets_mat
    col_mat = jax.lax.broadcasted_iota(jnp.int32, (m_rows, PAGE_SIZE), 1)
    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)

    init_m = jnp.full((m_rows, 1), -1e30, dtype=jnp.float32)
    init_l = jnp.zeros((m_rows, 1), dtype=jnp.float32)
    init_acc = jnp.zeros((m_rows, HEAD_DIM), dtype=jnp.float32)

    def _page_body(p_idx, state):
        m_prev, l_prev, acc_prev = state

        @pl.when(p_idx + 1 < SPEC_NUM_NEAR_PAGES)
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

        # Mask 1D scales BEFORE multiplying so NaN-poisoned outside-window slots never leak!
        page_start_pos = (first_page_base + p_idx) * jnp.int32(PAGE_SIZE)
        kv_pos_1d = page_start_pos + col_offsets
        col_valid_any = (kv_pos_1d >= near_start) & (kv_pos_1d <= q_pos_last)
        k_scale_safe = jnp.where(col_valid_any, k_scale_vec * sm_scale_log2, jnp.float32(0.0))

        bias_page = bias_vmem[:, pl.ds(p_idx * PAGE_SIZE, PAGE_SIZE)]  # (m_rows, 128) f32
        scores = raw_scores * k_scale_safe[None, :] + bias_page

        kv_pos_mat = page_start_pos + col_mat
        dist_mat = q_pos_mat - kv_pos_mat
        if is_local:
            valid = (kv_pos_mat >= 0) & (dist_mat >= 0) & (dist_mat < REL_EXTENT)
        else:
            valid = (kv_pos_mat >= near_start) & (dist_mat >= 0)
        scores = jnp.where(valid, scores, jnp.float32(-1e30))

        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp2(m_prev - m_new)
        p_exp = jnp.where(valid, jnp.exp2(scores - m_new), jnp.float32(0.0))
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        v_scale_safe = jnp.where(col_valid_any, v_scale_vec, jnp.float32(0.0))
        p_scaled = jnp.where(valid, p_exp * v_scale_safe[None, :], jnp.float32(0.0))
        pv = jax.lax.dot_general(
            p_scaled.astype(jnp.bfloat16),
            v_page_bf16,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(
        start_p_idx, jnp.int32(SPEC_NUM_NEAR_PAGES), _page_body, (init_m, init_l, init_acc)
    )

    out_f32 = acc_final / l_final
    lse_col = m_final * jnp.float32(_LN2) + jnp.log(l_final)
    lse_tile = jnp.broadcast_to(lse_col, (m_rows, HEAD_DIM))
    return out_f32, lse_tile


# --- Ring-mode SMEM-prefetched near kernels (O(1) SWA / compact near ring) ---
def _rel_spec_verify_ring_int8_sink_kernel(
    swa_block_tables_smem,  # (B, ring_pages) int32
    base_positions_smem,    # (B,) int32
    q_ref,                  # (Q_GROUP * 8, 128) bf16
    r_ref,                  # (Q_GROUP * 8, 16) bf16
    rel_proj_ref,           # (16, 1280) bf16
    gate_ref,               # (Q_GROUP * 8, 128) bf16
    sinks_ref,              # (Q_GROUP * 8, 128) f32
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_ref,                # (Q_GROUP * 8, 128) bf16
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
    q_group: int,
    ring_pages: int,
    sm_scale: float,
    is_local: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    out_f32, lse_tile = _rel_spec_verify_near_int8_sweep(
        kh=kh,
        base_pos=base_positions_smem[b],
        resolve_phys_page=_ring_slot_fn(swa_block_tables_smem, b, ring_pages),
        q_tile=q_ref[...],
        r_ref=r_ref,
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
        q_group=q_group,
        sm_scale=sm_scale,
        is_local=is_local,
    )
    gate_f32 = gate_ref[...].astype(jnp.float32)
    sink_f32 = sinks_ref[...]
    gated = out_f32 * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(lse_tile - sink_f32)
    out_ref[...] = gated.astype(jnp.bfloat16)


def _rel_spec_verify_ring_int8_lse_kernel(
    swa_block_tables_smem,  # (B, ring_pages) int32
    base_positions_smem,    # (B,) int32
    q_ref,
    r_ref,
    rel_proj_ref,
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_ref,                # (Q_GROUP * 8, 128) f32
    lse_ref,                # (Q_GROUP * 8, 128) f32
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
    q_group: int,
    ring_pages: int,
    sm_scale: float,
    is_local: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    out_f32, lse_tile = _rel_spec_verify_near_int8_sweep(
        kh=kh,
        base_pos=base_positions_smem[b],
        resolve_phys_page=_ring_slot_fn(swa_block_tables_smem, b, ring_pages),
        q_tile=q_ref[...],
        r_ref=r_ref,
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
        q_group=q_group,
        sm_scale=sm_scale,
        is_local=is_local,
    )
    out_ref[...] = out_f32
    lse_ref[...] = lse_tile


# --- Linear HBM-bt SMEM-safe near kernels (per-row HBM->SMEM DMA, O(max_pages) SMEM) ---
def _rel_spec_verify_linear_int8_sink_kernel(
    base_positions_smem,    # (B,) int32
    q_ref,
    r_ref,
    rel_proj_ref,
    gate_ref,
    sinks_ref,
    block_tables_hbm,       # (B, max_pages) int32
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_ref,                # (Q_GROUP * 8, 128) bf16
    bt_row_smem,            # (max_pages,) int32
    bt_sem,                 # DMA semaphore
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
    q_group: int,
    sm_scale: float,
    is_local: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    bt_copy = pltpu.make_async_copy(block_tables_hbm.at[b, :], bt_row_smem, bt_sem)
    out_f32, lse_tile = _rel_spec_verify_near_int8_sweep(
        kh=kh,
        base_pos=base_positions_smem[b],
        resolve_phys_page=lambda lp: bt_row_smem[lp],
        q_tile=q_ref[...],
        r_ref=r_ref,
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
        q_group=q_group,
        sm_scale=sm_scale,
        is_local=is_local,
        pre_bias_hook=bt_copy.start,
        post_bias_hook=bt_copy.wait,
    )
    gate_f32 = gate_ref[...].astype(jnp.float32)
    sink_f32 = sinks_ref[...]
    gated = out_f32 * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(lse_tile - sink_f32)
    out_ref[...] = gated.astype(jnp.bfloat16)


def _rel_spec_verify_linear_int8_lse_kernel(
    base_positions_smem,    # (B,) int32
    q_ref,
    r_ref,
    rel_proj_ref,
    block_tables_hbm,       # (B, max_pages) int32
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_ref,                # (Q_GROUP * 8, 128) f32
    lse_ref,                # (Q_GROUP * 8, 128) f32
    bt_row_smem,            # (max_pages,) int32
    bt_sem,                 # DMA semaphore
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
    q_group: int,
    sm_scale: float,
    is_local: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    bt_copy = pltpu.make_async_copy(block_tables_hbm.at[b, :], bt_row_smem, bt_sem)
    out_f32, lse_tile = _rel_spec_verify_near_int8_sweep(
        kh=kh,
        base_pos=base_positions_smem[b],
        resolve_phys_page=lambda lp: bt_row_smem[lp],
        q_tile=q_ref[...],
        r_ref=r_ref,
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
        q_group=q_group,
        sm_scale=sm_scale,
        is_local=is_local,
        pre_bias_hook=bt_copy.start,
        post_bias_hook=bt_copy.wait,
    )
    out_ref[...] = out_f32
    lse_ref[...] = lse_tile


def _rel_spec_verify_near_int8_packed(
    q_pack: jax.Array,           # (B, H_kv, Q_GROUP * 8, 128) bf16
    r_pack: jax.Array,           # (B, H_kv, Q_GROUP * 8, 16) bf16
    rel_proj_spec: jax.Array,    # (16, 1280) bf16
    k_cache_i8: jax.Array,       # (num_pages, H_kv, 128, 128) int8
    k_scales_f32: jax.Array,     # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,       # (num_pages, H_kv, 128, 128) int8
    v_scales_f32: jax.Array,     # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,     # (B, ring_pages) or (B, max_pages) int32
    base_positions: jax.Array,   # (B,) int32
    *,
    q_group: int,
    ring_pages: int | None,
    is_local: bool,
    apply_sink: bool,
    sm_scale: float,
    gate_pack: jax.Array | None = None,
    sinks_tile: jax.Array | None = None,
):
    b_sz, h_kv, m_rows, _ = q_pack.shape
    vmem_scratch = [
        pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
        pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.VMEM((m_rows, SPEC_REL_PROJ_COLS), jnp.float32),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]

    bt_i32 = block_tables if block_tables.dtype == jnp.int32 else block_tables.astype(jnp.int32)
    mode_tag = "local" if is_local else "globnear"

    if ring_pages is not None:
        if bt_i32.shape[1] > ring_pages:
            bt_i32 = bt_i32[:, :ring_pages]
        if apply_sink:
            assert gate_pack is not None and sinks_tile is not None
            grid_spec = pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(b_sz, h_kv),
                in_specs=[
                    pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                    pl.BlockSpec((None, None, m_rows, D_REL), lambda b, kh, *_: (b, kh, 0, 0)),
                    pl.BlockSpec((D_REL, SPEC_REL_PROJ_COLS), lambda b, kh, *_: (0, 0)),
                    pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                    pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec(
                    (None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)
                ),
                scratch_shapes=vmem_scratch,
            )
            return pl.pallas_call(
                functools.partial(
                    _rel_spec_verify_ring_int8_sink_kernel,
                    q_group=q_group,
                    ring_pages=ring_pages,
                    sm_scale=sm_scale,
                    is_local=is_local,
                ),
                out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, m_rows, HEAD_DIM), jnp.bfloat16),
                grid_spec=grid_spec,
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel", "parallel"),
                ),
                name=f"inkling2_v5p_rel_spec_verify_q{q_group}_ring{ring_pages}_{mode_tag}_int8_sink",
            )(
                bt_i32,
                base_positions,
                q_pack,
                r_pack,
                rel_proj_spec,
                gate_pack,
                sinks_tile,
                k_cache_i8,
                k_scales_f32,
                v_cache_i8,
                v_scales_f32,
            )

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(b_sz, h_kv),
            in_specs=[
                pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((None, None, m_rows, D_REL), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((D_REL, SPEC_REL_PROJ_COLS), lambda b, kh, *_: (0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=[
                pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            ],
            scratch_shapes=vmem_scratch,
        )
        return pl.pallas_call(
            functools.partial(
                _rel_spec_verify_ring_int8_lse_kernel,
                q_group=q_group,
                ring_pages=ring_pages,
                sm_scale=sm_scale,
                is_local=is_local,
            ),
            out_shape=[
                jax.ShapeDtypeStruct((b_sz, h_kv, m_rows, HEAD_DIM), jnp.float32),
                jax.ShapeDtypeStruct((b_sz, h_kv, m_rows, HEAD_DIM), jnp.float32),
            ],
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
            ),
            name=f"inkling2_v5p_rel_spec_verify_q{q_group}_ring{ring_pages}_{mode_tag}_int8_lse",
        )(
            bt_i32,
            base_positions,
            q_pack,
            r_pack,
            rel_proj_spec,
            k_cache_i8,
            k_scales_f32,
            v_cache_i8,
            v_scales_f32,
        )

    # Linear page-table mode: per-row block_tables_hbm[b, :] -> SMEM((max_pages,), int32)
    max_pages = bt_i32.shape[1]
    linear_scratch = [
        pltpu.SMEM((max_pages,), jnp.int32),
        pltpu.SemaphoreType.DMA,
    ] + vmem_scratch

    if apply_sink:
        assert gate_pack is not None and sinks_tile is not None
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(b_sz, h_kv),
            in_specs=[
                pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((None, None, m_rows, D_REL), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((D_REL, SPEC_REL_PROJ_COLS), lambda b, kh, *_: (0, 0)),
                pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(
                (None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)
            ),
            scratch_shapes=linear_scratch,
        )
        return pl.pallas_call(
            functools.partial(
                _rel_spec_verify_linear_int8_sink_kernel,
                q_group=q_group,
                sm_scale=sm_scale,
                is_local=is_local,
            ),
            out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, m_rows, HEAD_DIM), jnp.bfloat16),
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
            ),
            name=f"inkling2_v5p_rel_spec_verify_q{q_group}_linear_{mode_tag}_int8_sink",
        )(
            base_positions,
            q_pack,
            r_pack,
            rel_proj_spec,
            gate_pack,
            sinks_tile,
            bt_i32,
            k_cache_i8,
            k_scales_f32,
            v_cache_i8,
            v_scales_f32,
        )

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(b_sz, h_kv),
        in_specs=[
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, m_rows, D_REL), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((D_REL, SPEC_REL_PROJ_COLS), lambda b, kh, *_: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
        ],
        scratch_shapes=linear_scratch,
    )
    return pl.pallas_call(
        functools.partial(
            _rel_spec_verify_linear_int8_lse_kernel,
            q_group=q_group,
            sm_scale=sm_scale,
            is_local=is_local,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, m_rows, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, m_rows, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name=f"inkling2_v5p_rel_spec_verify_q{q_group}_linear_{mode_tag}_int8_lse",
    )(
        base_positions,
        q_pack,
        r_pack,
        rel_proj_spec,
        bt_i32,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
    )


def rel_spec_verify_ring_int8_pallas(
    q: jax.Array,                     # (B, Q_GROUP, H_q, 128) bf16
    r: jax.Array,                     # (B, Q_GROUP, H_q, 16) bf16
    rel_proj: jax.Array,              # (16, 1024) raw OR (16, 1280) / (16, 2176) pre-prepared bf16
    k_cache_i8: jax.Array,            # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,              # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,            # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,              # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,          # (B, ring_pages) or (B, max_pages) int32
    seq_lens: jax.Array,              # (B,) int32
    gate: jax.Array | None = None,    # (B, Q_GROUP, H_q, 128) bf16 (required if apply_sink=True)
    sinks: jax.Array | None = None,   # (B, Q_GROUP, H_q) or (B, H_q) f32 (required if apply_sink=True)
    *,
    q_starts: jax.Array | None = None,
    ring_pages: int | None = None,
    is_local: bool | None = None,
    apply_sink: bool = True,
    scale: float | None = None,
    return_packed: bool = False,
):
    """Pallas TPU v5p Near-Window & O(1) SWA-Ring INT8 `q_group` Spec-Verify Attention.

    Supports `q_group in {2, 4, 8}` (any `1..128`), packing `q_group * 8` exact sublane rows
    so ONE double-buffered INT8 KV page DMA serves all `q_group * gqa` queries simultaneously.

    Modes:
      - `ring_pages is not None` (e.g. `ring_pages = 10` for 40 SWA layers even at
        `seq_len = 291,000`): indexes `block_tables[b, lp % ring_pages]` in tiny SMEM.
      - `ring_pages is None`: streams ONLY `block_tables[b, :]` per program into SMEM
        (`O(max_pages)` SMEM, never overflows v5p's 1 MiB SMEM at `B=16/64, max_pages=2560..4096`).
      - `apply_sink=True` (default `is_local=True`): sliding-window 1024 + fused `gate_sink` ->
        `bf16` `(B, Q_GROUP, H_q, 128)` (or packed `(B, H_kv, Q_GROUP * 8, 128)`).
      - `apply_sink=False` (default `is_local=False`): global near `[near_start .. q_pos_t]` ->
        `(out_near_f32, lse_near_f32)` (or packed `(B, H_kv, Q_GROUP * 8, 128)` when
        `return_packed=True`) pairing with `far_spec_verify_splitk_*_pallas` with zero gap/overlap.
    """
    b_sz, q_group, h_q, h_kv, gqa = _validate_spec_int8_kv(
        q, k_cache_i8, k_scales, v_cache_i8, v_scales
    )
    if r.shape != (b_sz, q_group, h_q, D_REL):
        raise ValueError(f"Expected r shape {(b_sz, q_group, h_q, D_REL)}, got {r.shape}")
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected 2D block_tables ({b_sz}, ...), got {block_tables.shape}"
        )
    if ring_pages is not None:
        if ring_pages < SPEC_RING_PAGES:
            raise ValueError(
                f"ring_pages must be >= {SPEC_RING_PAGES} for spec-verify, got {ring_pages}"
            )
        if block_tables.shape[1] < ring_pages:
            raise ValueError(
                f"block_tables width {block_tables.shape[1]} < ring_pages={ring_pages}"
            )

    effective_is_local = apply_sink if is_local is None else is_local
    rel_proj_spec = _prepare_spec_rel_proj(rel_proj)
    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts, b_sz)

    q_pack = _pack_spec_tensor(q.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    r_pack = _pack_spec_tensor(r.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    k_scales_f32 = k_scales if k_scales.dtype == jnp.float32 else k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales if v_scales.dtype == jnp.float32 else v_scales.astype(jnp.float32)

    gate_pack = None
    sinks_tile = None
    if apply_sink:
        if gate is None or sinks is None:
            raise ValueError("gate and sinks must be provided when apply_sink=True")
        if gate.shape != (b_sz, q_group, h_q, HEAD_DIM):
            raise ValueError(
                f"Expected gate shape {(b_sz, q_group, h_q, HEAD_DIM)}, got {gate.shape}"
            )
        gate_pack = _pack_spec_tensor(gate.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
        sinks_tile = _pack_spec_sinks_tile(sinks, b_sz, q_group, h_q, h_kv, gqa)

    res = _rel_spec_verify_near_int8_packed(
        q_pack,
        r_pack,
        rel_proj_spec,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
        block_tables,
        base_positions,
        q_group=q_group,
        ring_pages=ring_pages,
        is_local=effective_is_local,
        apply_sink=apply_sink,
        sm_scale=sm_scale,
        gate_pack=gate_pack,
        sinks_tile=sinks_tile,
    )

    if apply_sink:
        if return_packed:
            return res
        return _unpack_spec_out(res, b_sz, q_group, h_kv, gqa, h_q)

    out_pad, lse_pad = res
    if return_packed:
        return out_pad, lse_pad
    return (
        _unpack_spec_out(out_pad, b_sz, q_group, h_kv, gqa, h_q),
        _unpack_spec_lse(lse_pad, b_sz, q_group, h_kv, gqa, h_q),
    )


# ===========================================================================
# 2. Split-K Far `q_group` Verify Kernels (INT8, FWHT-INT4 `K4V4`, Mixed `K8V4`)
# ===========================================================================
def _far_spec_verify_splitk_int8_kernel(
    # SMEM scalar prefetch: ONLY base_positions (B * 4 B) -> O(max_pages) SMEM!
    base_positions_smem,  # (B,) int32
    # VMEM BlockSpec input
    q_ref,                # (Q_GROUP * 8, 128) bf16
    # HBM page table + INT8 KV caches + FP32 scales
    block_tables_hbm,     # (B, max_pages) int32
    k_cache_hbm,          # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,         # (num_pages, H_kv, 128) f32
    v_cache_hbm,          # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,         # (num_pages, H_kv, 128) f32
    # VMEM BlockSpec outputs (exact 4096 B * Q_GROUP tiles per split)
    out_part_ref,         # (Q_GROUP * 8, 128) f32
    lse_part_ref,         # (Q_GROUP * 8, 128) f32
    # Per-batch SMEM page-table row + DMA semaphore
    bt_row_smem,          # (max_pages,) int32
    bt_sem,               # DMA semaphore
    # Double-buffered VMEM + DMA semaphores
    k_vmem,               # (2, 128, 128) int8
    v_vmem,               # (2, 128, 128) int8
    ks_vmem,              # (2, 128) f32
    vs_vmem,              # (2, 128) f32
    k_sems,               # DMA semaphore (2,)
    v_sems,               # DMA semaphore (2,)
    ks_sems,              # DMA semaphore (2,)
    vs_sems,              # DMA semaphore (2,)
    *,
    q_group: int,
    num_splits: int,
    sm_scale: float,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    split_idx = pl.program_id(2)
    m_rows = q_group * 8

    base_pos = base_positions_smem[b]
    far_end, p_start, p_end, has_part = _compute_spec_split_bounds(
        base_pos, split_idx, num_splits
    )
    q_tile = q_ref[...]  # (m_rows, 128) bf16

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

    # Empty splits execute ZERO DMAs (not even block_tables) and 0 iterations!
    @pl.when(has_part)
    def _load_bt_and_start_first():
        bt_copy = pltpu.make_async_copy(block_tables_hbm.at[b, :], bt_row_smem, bt_sem)
        bt_copy.start()
        bt_copy.wait()
        _start_kv_dma(p_start)

    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)
    sm_scale_log2 = float(sm_scale * LOG2E)
    init_m = jnp.full((m_rows, 1), -1e30, dtype=jnp.float32)
    init_l = jnp.zeros((m_rows, 1), dtype=jnp.float32)
    init_acc = jnp.zeros((m_rows, HEAD_DIM), dtype=jnp.float32)

    def _page_body(p_idx, state):
        m_prev, l_prev, acc_prev = state

        @pl.when(p_idx + 1 < p_end)
        def _prefetch_next():
            _start_kv_dma(p_idx + 1)

        _wait_kv_dma(p_idx)
        slot = p_idx & 1

        k_page_bf16 = k_vmem[slot].astype(jnp.bfloat16)
        v_page_bf16 = v_vmem[slot].astype(jnp.bfloat16)
        k_scale_vec = ks_vmem[slot]
        v_scale_vec = vs_vmem[slot]

        raw_scores = jax.lax.dot_general(
            q_tile,
            k_page_bf16,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

        page_start_pos = p_idx * jnp.int32(PAGE_SIZE)
        kv_pos = page_start_pos + col_offsets
        valid = kv_pos <= far_end
        k_scale_safe = jnp.where(valid, k_scale_vec * sm_scale_log2, jnp.float32(0.0))
        scores = jnp.where(valid[None, :], raw_scores * k_scale_safe[None, :], jnp.float32(-1e30))

        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp2(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp2(scores - m_new), jnp.float32(0.0))
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        v_scale_safe = jnp.where(valid, v_scale_vec, jnp.float32(0.0))
        p_scaled = jnp.where(valid[None, :], p_exp * v_scale_safe[None, :], jnp.float32(0.0))
        pv = jax.lax.dot_general(
            p_scaled.astype(jnp.bfloat16),
            v_page_bf16,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(
        p_start, p_end, _page_body, (init_m, init_l, init_acc)
    )

    safe_l = jnp.where(has_part, l_final, jnp.float32(1.0))
    out_part = jnp.where(has_part, acc_final / safe_l, jnp.float32(0.0))
    lse_part_col = jnp.where(has_part, m_final * jnp.float32(_LN2) + jnp.log(safe_l), jnp.float32(-jnp.inf))

    out_part_ref[...] = out_part
    lse_part_ref[...] = jnp.broadcast_to(lse_part_col, (m_rows, HEAD_DIM))


def _far_spec_verify_splitk_int8_packed(
    q_pack: jax.Array,           # (B, H_kv, Q_GROUP * 8, 128) bf16
    k_cache_i8: jax.Array,       # (num_pages, H_kv, 128, 128) int8
    k_scales_f32: jax.Array,     # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,       # (num_pages, H_kv, 128, 128) int8
    v_scales_f32: jax.Array,     # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,     # (B, max_pages) int32
    base_positions: jax.Array,   # (B,) int32
    *,
    q_group: int,
    num_splits: int,
    sm_scale: float,
) -> tuple[jax.Array, jax.Array]:
    b_sz, h_kv, m_rows, _ = q_pack.shape
    max_pages = block_tables.shape[1]
    bt_i32 = block_tables if block_tables.dtype == jnp.int32 else block_tables.astype(jnp.int32)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(b_sz, h_kv, num_splits),
        in_specs=[
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, s, *_: (b, kh, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec(
                (None, None, None, m_rows, HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)
            ),
            pl.BlockSpec(
                (None, None, None, m_rows, HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)
            ),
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
            _far_spec_verify_splitk_int8_kernel,
            q_group=q_group,
            num_splits=num_splits,
            sm_scale=sm_scale,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, m_rows, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, m_rows, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        ),
        name=f"inkling2_v5p_far_spec_verify_q{q_group}_splitk_int8_s{num_splits}",
    )(
        base_positions,
        q_pack,
        bt_i32,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
    )


def far_spec_verify_splitk_int8_pallas(
    q: jax.Array,               # (B, Q_GROUP, H_q, 128) bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    q_starts: jax.Array | None = None,
    num_splits: int | None = None,
    scale: float | None = None,
    return_packed: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Pallas TPU v5p MegaCore INT8 Split-K far `q_group` verify (`kv_pos < near_start`).

    Streams ONLY `block_tables[b, :]` per active split into SMEM (`O(max_pages)` SMEM,
    zero DMAs on empty splits).
    """
    b_sz, q_group, h_q, h_kv, gqa = _validate_spec_int8_kv(
        q, k_cache_i8, k_scales, v_cache_i8, v_scales
    )
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables shape ({b_sz}, max_pages), got {block_tables.shape}"
        )
    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(
            b_sz, block_tables.shape[1] * PAGE_SIZE, h_kv=h_kv
        )
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts, b_sz)
    q_pack = _pack_spec_tensor(q.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    k_scales_f32 = k_scales if k_scales.dtype == jnp.float32 else k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales if v_scales.dtype == jnp.float32 else v_scales.astype(jnp.float32)

    out_pad, lse_pad = _far_spec_verify_splitk_int8_packed(
        q_pack,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
        block_tables,
        base_positions,
        q_group=q_group,
        num_splits=num_splits,
        sm_scale=sm_scale,
    )
    if return_packed:
        return out_pad, lse_pad
    return _unpack_spec_parts(out_pad, lse_pad, b_sz, q_group, h_kv, gqa, h_q, num_splits)


# --- Split-K Far FWHT-INT4 (`K4V4`) & Mixed `K8V4` Kernels ---
def _far_spec_verify_splitk_fwht_body(
    base_positions_smem,  # (B,) int32
    q_ref,                # (Q_GROUP * 8, 128) bf16
    h_ref,                # (128, 128) bf16 or None
    block_tables_hbm,     # (B, max_pages) int32
    k_cache_hbm,          # (num_pages, H_kv, 16|128, 128) u32|int8
    k_scales_hbm,         # (num_pages, H_kv, 128) f32
    v_cache_hbm,          # (num_pages, H_kv, 16, 128) u32
    v_scales_hbm,         # (num_pages, H_kv, 128) f32
    out_part_ref,         # (Q_GROUP * 8, 128) f32
    lse_part_ref,         # (Q_GROUP * 8, 128) f32
    bt_row_smem,          # (max_pages,) int32
    bt_sem,               # DMA semaphore
    k_vmem,               # (2, 16|128, 128) u32|int8
    v_vmem,               # (2, 16, 128) u32
    ks_vmem,              # (2, 128) f32
    vs_vmem,              # (2, 128) f32
    k_sems,               # DMA semaphore (2,)
    v_sems,               # DMA semaphore (2,)
    ks_sems,              # DMA semaphore (2,)
    vs_sems,              # DMA semaphore (2,)
    *,
    q_group: int,
    num_splits: int,
    sm_scale: float,
    k_is_int8: bool,
    rotate_k: bool,
    rotate_v: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    split_idx = pl.program_id(2)
    m_rows = q_group * 8

    base_pos = base_positions_smem[b]
    far_end, p_start, p_end, has_part = _compute_spec_split_bounds(
        base_pos, split_idx, num_splits
    )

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

    # Overlap per-row block_tables HBM->SMEM DMA with prologue Q @ H_128 MXU rotation;
    # empty splits execute ZERO DMAs (not even block_tables)!
    bt_copy = pltpu.make_async_copy(block_tables_hbm.at[b, :], bt_row_smem, bt_sem)

    @pl.when(has_part)
    def _start_bt():
        bt_copy.start()

    q_tile = q_ref[...]  # (m_rows, 128) bf16
    if rotate_k:
        q_eff = _fwht_rotate_tile_f32(q_tile, h_ref[...]).astype(jnp.bfloat16)
    else:
        q_eff = q_tile

    @pl.when(has_part)
    def _wait_bt_and_start_first():
        bt_copy.wait()
        _start_kv_dma(p_start)

    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)
    sm_scale_log2 = float(sm_scale * LOG2E)
    init_m = jnp.full((m_rows, 1), -1e30, dtype=jnp.float32)
    init_l = jnp.zeros((m_rows, 1), dtype=jnp.float32)
    init_acc = jnp.zeros((m_rows, HEAD_DIM), dtype=jnp.float32)

    def _page_body(p_idx, state):
        m_prev, l_prev, acc_prev = state

        @pl.when(p_idx + 1 < p_end)
        def _prefetch_next():
            _start_kv_dma(p_idx + 1)

        _wait_kv_dma(p_idx)
        slot = p_idx & 1

        if k_is_int8:
            k_page_bf16 = k_vmem[slot].astype(jnp.bfloat16)      # (128, 128) bf16 (exact)
        else:
            k_page_bf16 = _unpack_kv_page_int4_vmem(k_vmem[slot])  # (128, 128) bf16
        v_page_bf16 = _unpack_kv_page_int4_vmem(v_vmem[slot])      # (128, 128) bf16
        k_scale_vec = ks_vmem[slot]
        v_scale_vec = vs_vmem[slot]

        raw_scores = jax.lax.dot_general(
            q_eff,
            k_page_bf16,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

        page_start_pos = p_idx * jnp.int32(PAGE_SIZE)
        kv_pos = page_start_pos + col_offsets
        valid = kv_pos <= far_end
        k_scale_safe = jnp.where(valid, k_scale_vec * sm_scale_log2, jnp.float32(0.0))
        scores = jnp.where(valid[None, :], raw_scores * k_scale_safe[None, :], jnp.float32(-1e30))

        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp2(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp2(scores - m_new), jnp.float32(0.0))
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        v_scale_safe = jnp.where(valid, v_scale_vec, jnp.float32(0.0))
        p_scaled = jnp.where(valid[None, :], p_exp * v_scale_safe[None, :], jnp.float32(0.0))
        pv = jax.lax.dot_general(
            p_scaled.astype(jnp.bfloat16),
            v_page_bf16,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(
        p_start, p_end, _page_body, (init_m, init_l, init_acc)
    )

    safe_l = jnp.where(has_part, l_final, jnp.float32(1.0))
    out_part = jnp.where(has_part, acc_final / safe_l, jnp.float32(0.0))
    if rotate_v:
        out_unrot = _fwht_rotate_tile_f32(out_part.astype(jnp.bfloat16), h_ref[...])
        out_part = jnp.where(has_part, out_unrot, jnp.float32(0.0))
    lse_part_col = jnp.where(has_part, m_final * jnp.float32(_LN2) + jnp.log(safe_l), jnp.float32(-jnp.inf))

    out_part_ref[...] = out_part
    lse_part_ref[...] = jnp.broadcast_to(lse_part_col, (m_rows, HEAD_DIM))


def _far_spec_verify_splitk_fwht_noh_kernel(
    base_positions_smem,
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
    q_group: int,
    num_splits: int,
    sm_scale: float,
    k_is_int8: bool,
):
    _far_spec_verify_splitk_fwht_body(
        base_positions_smem,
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
        q_group=q_group,
        num_splits=num_splits,
        sm_scale=sm_scale,
        k_is_int8=k_is_int8,
        rotate_k=False,
        rotate_v=False,
    )


def _far_spec_verify_splitk_fwht_packed(
    q_pack: jax.Array,           # (B, H_kv, Q_GROUP * 8, 128) bf16
    k_cache: jax.Array,          # (num_pages, H_kv, 16|128, 128) u32|int8
    k_scales_f32: jax.Array,     # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,       # (num_pages, H_kv, 16, 128) u32
    v_scales_f32: jax.Array,     # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,     # (B, max_pages) int32
    base_positions: jax.Array,   # (B,) int32
    *,
    q_group: int,
    num_splits: int,
    sm_scale: float,
    k_is_int8: bool,
    rotate_k: bool,
    rotate_v: bool,
) -> tuple[jax.Array, jax.Array]:
    b_sz, h_kv, m_rows, _ = q_pack.shape
    max_pages = block_tables.shape[1]
    bt_i32 = block_tables if block_tables.dtype == jnp.int32 else block_tables.astype(jnp.int32)

    k_vmem_spec = (
        pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8)
        if k_is_int8
        else pltpu.VMEM((2, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32)
    )
    scratch_shapes = [
        pltpu.SMEM((max_pages,), jnp.int32),
        pltpu.SemaphoreType.DMA,
        k_vmem_spec,
        pltpu.VMEM((2, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]

    use_h = rotate_k or rotate_v
    mode_name = "k8v4" if k_is_int8 else "fwht_int4"

    if use_h:
        h_sign_bf16 = hadamard_sign_matrix(HEAD_DIM, dtype=jnp.bfloat16)
        in_specs = [
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, s, *_: (b, kh, 0, 0)),
            pl.BlockSpec((HEAD_DIM, HEAD_DIM), lambda b, kh, s, *_: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]
        kernel_fn = functools.partial(
            _far_spec_verify_splitk_fwht_body,
            q_group=q_group,
            num_splits=num_splits,
            sm_scale=sm_scale,
            k_is_int8=k_is_int8,
            rotate_k=rotate_k,
            rotate_v=rotate_v,
        )
        call_args = (
            base_positions,
            q_pack,
            h_sign_bf16,
            bt_i32,
            k_cache,
            k_scales_f32,
            v_cache_i4,
            v_scales_f32,
        )
    else:
        in_specs = [
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh, s, *_: (b, kh, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]
        kernel_fn = functools.partial(
            _far_spec_verify_splitk_fwht_noh_kernel,
            q_group=q_group,
            num_splits=num_splits,
            sm_scale=sm_scale,
            k_is_int8=k_is_int8,
        )
        call_args = (
            base_positions,
            q_pack,
            bt_i32,
            k_cache,
            k_scales_f32,
            v_cache_i4,
            v_scales_f32,
        )

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(b_sz, h_kv, num_splits),
        in_specs=in_specs,
        out_specs=[
            pl.BlockSpec(
                (None, None, None, m_rows, HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)
            ),
            pl.BlockSpec(
                (None, None, None, m_rows, HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)
            ),
        ],
        scratch_shapes=scratch_shapes,
    )

    return pl.pallas_call(
        kernel_fn,
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, m_rows, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, m_rows, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        ),
        name=f"inkling2_v5p_far_spec_verify_q{q_group}_splitk_{mode_name}_s{num_splits}",
    )(*call_args)


def far_spec_verify_splitk_k8v4_pallas(
    q: jax.Array,               # (B, Q_GROUP, H_q, 128) bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    q_starts: jax.Array | None = None,
    num_splits: int | None = None,
    rotate_k: bool = False,
    rotate_v: bool = True,
    scale: float | None = None,
    return_packed: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Pallas TPU v5p MegaCore Mixed INT8-K + FWHT-INT4-V Split-K far `q_group` verify."""
    b_sz, q_group, h_q, h_kv, gqa = _validate_spec_k8v4_kv(
        q, k_cache_i8, k_scales, v_cache_i4, v_scales
    )
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables shape ({b_sz}, max_pages), got {block_tables.shape}"
        )
    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(
            b_sz, block_tables.shape[1] * PAGE_SIZE, h_kv=h_kv
        )
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts, b_sz)
    q_pack = _pack_spec_tensor(q.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    k_scales_f32 = k_scales if k_scales.dtype == jnp.float32 else k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales if v_scales.dtype == jnp.float32 else v_scales.astype(jnp.float32)

    out_pad, lse_pad = _far_spec_verify_splitk_fwht_packed(
        q_pack,
        k_cache_i8,
        k_scales_f32,
        v_cache_i4,
        v_scales_f32,
        block_tables,
        base_positions,
        q_group=q_group,
        num_splits=num_splits,
        sm_scale=sm_scale,
        k_is_int8=True,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
    )
    if return_packed:
        return out_pad, lse_pad
    return _unpack_spec_parts(out_pad, lse_pad, b_sz, q_group, h_kv, gqa, h_q, num_splits)


def far_spec_verify_splitk_fwht_int4_pallas(
    q: jax.Array,               # (B, Q_GROUP, H_q, 128) bf16
    k_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) u32 (or int8 when kv_mode="k8v4")
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    q_starts: jax.Array | None = None,
    num_splits: int | None = None,
    kv_mode: str = "k4v4",
    rotate_k: bool | None = None,
    rotate_v: bool = True,
    scale: float | None = None,
    return_packed: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Pallas TPU v5p MegaCore FWHT-INT4 (`k4v4` or `k8v4`) Split-K far `q_group` verify.

    Rotates `Q` once in prologue (`Q @ H_128`, overlapped with per-row `block_tables` DMA),
    unpacks 4-bit nibbles branchlessly in VMEM, un-rotates `out = out_rot @ H_128` once in
    epilogue, and executes ZERO DMAs on empty splits (`out = 0.0, lse = -inf`).
    """
    if kv_mode == "k8v4":
        return far_spec_verify_splitk_k8v4_pallas(
            q,
            k_cache_i4,
            k_scales,
            v_cache_i4,
            v_scales,
            block_tables,
            seq_lens,
            q_starts=q_starts,
            num_splits=num_splits,
            rotate_k=False if rotate_k is None else rotate_k,
            rotate_v=rotate_v,
            scale=scale,
            return_packed=return_packed,
        )
    if kv_mode != "k4v4":
        raise ValueError(f"Expected kv_mode in ('k4v4', 'k8v4'), got {kv_mode!r}")

    eff_rotate_k = True if rotate_k is None else rotate_k
    b_sz, q_group, h_q, h_kv, gqa = _validate_spec_int4_kv(
        q, k_cache_i4, k_scales, v_cache_i4, v_scales
    )
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables shape ({b_sz}, max_pages), got {block_tables.shape}"
        )
    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(
            b_sz, block_tables.shape[1] * PAGE_SIZE, h_kv=h_kv
        )
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts, b_sz)
    q_pack = _pack_spec_tensor(q.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    k_scales_f32 = k_scales if k_scales.dtype == jnp.float32 else k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales if v_scales.dtype == jnp.float32 else v_scales.astype(jnp.float32)

    out_pad, lse_pad = _far_spec_verify_splitk_fwht_packed(
        q_pack,
        k_cache_i4,
        k_scales_f32,
        v_cache_i4,
        v_scales_f32,
        block_tables,
        base_positions,
        q_group=q_group,
        num_splits=num_splits,
        sm_scale=sm_scale,
        k_is_int8=False,
        rotate_k=eff_rotate_k,
        rotate_v=rotate_v,
    )
    if return_packed:
        return out_pad, lse_pad
    return _unpack_spec_parts(out_pad, lse_pad, b_sz, q_group, h_kv, gqa, h_q, num_splits)


# ===========================================================================
# 3. Fused `temp = 0 B` Multi-Split Reduce + Near/Far LSE Merge + Gate Sink
# ===========================================================================
def _spec_verify_splitk_merge_gate_sink_kernel(
    out_near_ref,     # (Q_GROUP * 8, 128) f32
    lse_near_ref,     # (Q_GROUP * 8, 128) f32
    out_parts_ref,    # (num_splits, Q_GROUP * 8, 128) f32
    lse_parts_ref,    # (num_splits, Q_GROUP * 8, 128) f32
    gate_ref,         # (Q_GROUP * 8, 128) bf16
    sinks_ref,        # (Q_GROUP * 8, 128) f32
    out_ref,          # (Q_GROUP * 8, 128) bf16
    *,
    num_splits: int,
):
    out_near = out_near_ref[...]  # (m_rows, 128) f32
    lse_near = lse_near_ref[...]  # (m_rows, 128) f32 (always finite)

    # Pass 1: exact global max across near + all active far splits (zero -inf NaN)
    m_all = lse_near
    if num_splits <= 16:
        for s in range(num_splits):
            lse_s = lse_parts_ref[s]
            valid_s = lse_s > _EMPTY_LSE_THRESHOLD
            lse_s_safe = jnp.where(valid_s, lse_s, m_all)
            m_all = jnp.maximum(m_all, lse_s_safe)
    else:
        def _max_body(s, m_curr):
            lse_s = lse_parts_ref[s]
            valid_s = lse_s > _EMPTY_LSE_THRESHOLD
            lse_s_safe = jnp.where(valid_s, lse_s, m_curr)
            return jnp.maximum(m_curr, lse_s_safe)

        m_all = jax.lax.fori_loop(0, num_splits, _max_body, m_all)

    # Pass 2: exact FlashDecoding weighted reduction across near + all active far splits (TPU-native exp2)
    log2e = jnp.float32(LOG2E)
    w_near = jnp.exp2((lse_near - m_all) * log2e)
    denom = w_near
    num = out_near * w_near
    if num_splits <= 16:
        for s in range(num_splits):
            lse_s = lse_parts_ref[s]
            out_s = out_parts_ref[s]
            valid_s = lse_s > _EMPTY_LSE_THRESHOLD
            lse_s_safe = jnp.where(valid_s, lse_s, m_all)
            w_s = jnp.where(valid_s, jnp.exp2((lse_s_safe - m_all) * log2e), jnp.float32(0.0))
            denom = denom + w_s
            num = num + jnp.where(valid_s, out_s * w_s, jnp.float32(0.0))
    else:
        def _sum_body(s, state):
            denom_curr, num_curr = state
            lse_s = lse_parts_ref[s]
            out_s = out_parts_ref[s]
            valid_s = lse_s > _EMPTY_LSE_THRESHOLD
            lse_s_safe = jnp.where(valid_s, lse_s, m_all)
            w_s = jnp.where(valid_s, jnp.exp2((lse_s_safe - m_all) * log2e), jnp.float32(0.0))
            return (
                denom_curr + w_s,
                num_curr + jnp.where(valid_s, out_s * w_s, jnp.float32(0.0)),
            )

        denom, num = jax.lax.fori_loop(0, num_splits, _sum_body, (denom, num))

    merged_out = num / denom
    merged_lse = m_all + jnp.log(denom)

    # Fused Inkling 2 gated attention sink for all q_group tokens in one VMEM pass
    gate_f32 = gate_ref[...].astype(jnp.float32)
    sink_f32 = sinks_ref[...]
    gated = merged_out * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(merged_lse - sink_f32)
    out_ref[...] = gated.astype(jnp.bfloat16)


def _infer_h_kv(h_q: int) -> int:
    if h_q % 6 == 0:
        return h_q // 6
    if h_q % KV_HEADS_PER_CHIP == 0 and (h_q // KV_HEADS_PER_CHIP) <= 8:
        return KV_HEADS_PER_CHIP
    for gqa in range(min(8, h_q), 0, -1):
        if h_q % gqa == 0:
            return h_q // gqa
    return h_q


def spec_verify_splitk_merge_gate_sink_pallas(
    out_near: jax.Array,      # (B, Q_GROUP, H_q, 128) OR packed (B, H_kv, Q_GROUP*8, 128) f32
    lse_near: jax.Array,      # (B, Q_GROUP, H_q)      OR packed (B, H_kv, Q_GROUP*8, 128) f32
    out_parts: jax.Array,     # (B, Q_GROUP, H_q, S, 128) OR packed (B, H_kv, S, Q_GROUP*8, 128) f32
    lse_parts: jax.Array,     # (B, Q_GROUP, H_q, S)      OR packed (B, H_kv, S, Q_GROUP*8, 128) f32
    gate: jax.Array,          # (B, Q_GROUP, H_q, 128) OR packed (B, H_kv, Q_GROUP*8, 128) bf16
    sinks: jax.Array,         # (B, Q_GROUP, H_q) / (B, H_q) OR packed (B, H_kv, Q_GROUP*8, 128) f32
    *,
    h_kv: int | None = None,
    return_packed: bool = False,
) -> jax.Array:
    """Fused Pallas TPU v5p `temp = 0 B` Split-K LSE reduce + near/far merge + `gate_sink`.

    Runs `grid = (B, H_kv)` with zero scratch buffers (`temp = 0 B` when called with packed
    `(B, H_kv, [S,] Q_GROUP * 8, 128)` tiles and `return_packed=True`). Also accepts public
    unpacked shapes `(B, Q_GROUP, H_q, ...)` or hybrid (unpacked near + packed far parts).
    """
    parts_packed = lse_parts.ndim == 5
    near_packed = lse_near.ndim == 4

    if parts_packed:
        if out_parts.ndim != 5 or out_parts.shape != lse_parts.shape:
            raise ValueError(
                f"Expected matching 5D packed out_parts & lse_parts, "
                f"got {out_parts.shape} vs {lse_parts.shape}"
            )
        b_sz, h_kv_parts, num_splits, m_rows, d = out_parts.shape
        if d != HEAD_DIM or m_rows % 8 != 0 or m_rows <= 0:
            raise ValueError(
                f"Expected packed out_parts (B, H_kv, S, Q_GROUP*8, {HEAD_DIM}), "
                f"got {out_parts.shape}"
            )
        if h_kv is not None and h_kv != h_kv_parts:
            raise ValueError(f"h_kv={h_kv} disagrees with packed out_parts H_kv={h_kv_parts}")
        h_kv = h_kv_parts
        q_group = m_rows // 8
    elif out_parts.ndim == 5 and lse_parts.ndim == 4:
        b_sz, q_group, h_q_parts, num_splits, d = out_parts.shape
        if d != HEAD_DIM:
            raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
        if lse_parts.shape != (b_sz, q_group, h_q_parts, num_splits):
            raise ValueError(
                f"Expected lse_parts shape {(b_sz, q_group, h_q_parts, num_splits)}, "
                f"got {lse_parts.shape}"
            )
        if h_kv is None:
            h_kv = _infer_h_kv(h_q_parts)
        if h_q_parts % h_kv != 0 or (h_q_parts // h_kv) > 8:
            raise ValueError(f"Unsupported GQA ratio: H_q={h_q_parts}, H_kv={h_kv}")
        m_rows = q_group * 8
    else:
        raise ValueError(
            f"Unsupported out_parts/lse_parts shapes: {out_parts.shape} / {lse_parts.shape}"
        )

    if near_packed:
        expected_tile = (b_sz, h_kv, m_rows, HEAD_DIM)
        if (
            out_near.shape != expected_tile
            or lse_near.shape != expected_tile
            or gate.shape != expected_tile
            or sinks.shape != expected_tile
        ):
            raise ValueError(
                f"Expected packed near/gate/sinks shape {expected_tile}, got "
                f"out_near={out_near.shape}, lse_near={lse_near.shape}, "
                f"gate={gate.shape}, sinks={sinks.shape}"
            )
        out_near_pad = out_near if out_near.dtype == jnp.float32 else out_near.astype(jnp.float32)
        lse_near_pad = lse_near if lse_near.dtype == jnp.float32 else lse_near.astype(jnp.float32)
        gate_pad = gate if gate.dtype == jnp.bfloat16 else gate.astype(jnp.bfloat16)
        sinks_pad = sinks if sinks.dtype == jnp.float32 else sinks.astype(jnp.float32)
        gqa = None
        h_q = None
    elif out_near.ndim == 4 and lse_near.ndim == 3:
        b_n, qg_n, h_q, d_n = out_near.shape
        if b_n != b_sz or qg_n != q_group or d_n != HEAD_DIM:
            raise ValueError(
                f"out_near shape {out_near.shape} incompatible with "
                f"(B={b_sz}, Q_GROUP={q_group}, D={HEAD_DIM})"
            )
        if lse_near.shape != (b_sz, q_group, h_q):
            raise ValueError(
                f"Expected lse_near shape {(b_sz, q_group, h_q)}, got {lse_near.shape}"
            )
        if gate.shape != (b_sz, q_group, h_q, HEAD_DIM):
            raise ValueError(
                f"Expected gate shape {(b_sz, q_group, h_q, HEAD_DIM)}, got {gate.shape}"
            )
        if h_q % h_kv != 0 or (h_q // h_kv) > 8:
            raise ValueError(f"Unsupported GQA ratio: H_q={h_q}, H_kv={h_kv}")
        gqa = h_q // h_kv
        out_near_pad = _pack_spec_tensor(
            out_near.astype(jnp.float32), b_sz, q_group, h_kv, gqa
        )
        lse_near_pack = _pack_spec_tensor(
            lse_near.astype(jnp.float32)[..., None], b_sz, q_group, h_kv, gqa
        )
        lse_near_pad = jnp.broadcast_to(lse_near_pack, (b_sz, h_kv, m_rows, HEAD_DIM))
        gate_pad = _pack_spec_tensor(gate.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
        sinks_pad = _pack_spec_sinks_tile(sinks, b_sz, q_group, h_q, h_kv, gqa)
    else:
        raise ValueError(
            f"Unsupported out_near/lse_near shapes: {out_near.shape} / {lse_near.shape}"
        )

    if parts_packed:
        out_parts_pad = (
            out_parts if out_parts.dtype == jnp.float32 else out_parts.astype(jnp.float32)
        )
        lse_parts_pad = (
            lse_parts if lse_parts.dtype == jnp.float32 else lse_parts.astype(jnp.float32)
        )
    else:
        h_q_parts = out_parts.shape[2]
        gqa_p = h_q_parts // h_kv
        if gqa is not None and gqa_p != gqa:
            raise ValueError(f"out_parts H_q={h_q_parts} != out_near H_q={h_q}")
        pad_gqa_p = 8 - gqa_p
        # (B, Q_GROUP, H_kv, gqa, S, D) -> (B, H_kv, S, Q_GROUP, gqa, D)
        op_g = jnp.transpose(
            out_parts.astype(jnp.float32).reshape(b_sz, q_group, h_kv, gqa_p, num_splits, HEAD_DIM),
            (0, 2, 4, 1, 3, 5),
        )
        lp_g = jnp.transpose(
            lse_parts.astype(jnp.float32).reshape(b_sz, q_group, h_kv, gqa_p, num_splits),
            (0, 2, 4, 1, 3),
        )[..., None]
        if pad_gqa_p > 0:
            op_g = jnp.pad(op_g, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_gqa_p), (0, 0)))
            lp_g = jnp.pad(
                lp_g,
                ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_gqa_p), (0, 0)),
                constant_values=-jnp.inf,
            )
        out_parts_pad = op_g.reshape(b_sz, h_kv, num_splits, m_rows, HEAD_DIM)
        lse_parts_pad = jnp.broadcast_to(
            lp_g.reshape(b_sz, h_kv, num_splits, m_rows, 1),
            (b_sz, h_kv, num_splits, m_rows, HEAD_DIM),
        )

    out_pad = pl.pallas_call(
        functools.partial(_spec_verify_splitk_merge_gate_sink_kernel, num_splits=num_splits),
        out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, m_rows, HEAD_DIM), jnp.bfloat16),
        grid=(b_sz, h_kv),
        in_specs=[
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh: (b, kh, 0, 0)),
            pl.BlockSpec(
                (None, None, num_splits, m_rows, HEAD_DIM), lambda b, kh: (b, kh, 0, 0, 0)
            ),
            pl.BlockSpec(
                (None, None, num_splits, m_rows, HEAD_DIM), lambda b, kh: (b, kh, 0, 0, 0)
            ),
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh: (b, kh, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda b, kh: (b, kh, 0, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name=f"inkling2_v5p_spec_verify_q{q_group}_splitk_merge_gate_sink_s{num_splits}",
    )(
        out_near_pad,
        lse_near_pad,
        out_parts_pad,
        lse_parts_pad,
        gate_pad,
        sinks_pad,
    )

    if return_packed or near_packed:
        return out_pad
    assert gqa is not None and h_q is not None
    return _unpack_spec_out(out_pad, b_sz, q_group, h_kv, gqa, h_q)


# ===========================================================================
# 4. Unified 1-Call Global Spec-Verify Wrappers (INT8, FWHT-INT4, K8V4)
# ===========================================================================
def global_spec_verify_int8_pallas(
    q: jax.Array,                   # (B, Q_GROUP, H_q, 128) bf16
    r: jax.Array,                   # (B, Q_GROUP, H_q, 16) bf16
    rel_proj: jax.Array,            # (16, 1024) raw OR (16, 1280) pre-prepared bf16
    k_cache_i8: jax.Array,          # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,            # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,          # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,            # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,        # (B, max_pages) int32
    seq_lens: jax.Array,            # (B,) int32
    gate: jax.Array,                # (B, Q_GROUP, H_q, 128) bf16
    sinks: jax.Array,               # (B, Q_GROUP, H_q) or (B, H_q) f32
    *,
    q_starts: jax.Array | None = None,
    num_splits: int | None = None,
    scale: float | None = None,
) -> jax.Array:
    """1-call 291K+ global INT8 `q_group` spec-verify (INT8 near + INT8 Split-K far + merge)."""
    b_sz, q_group, h_q, h_kv, gqa = _validate_spec_int8_kv(
        q, k_cache_i8, k_scales, v_cache_i8, v_scales
    )
    if r.shape != (b_sz, q_group, h_q, D_REL):
        raise ValueError(f"Expected r shape {(b_sz, q_group, h_q, D_REL)}, got {r.shape}")
    if gate.shape != (b_sz, q_group, h_q, HEAD_DIM):
        raise ValueError(f"Expected gate shape {(b_sz, q_group, h_q, HEAD_DIM)}, got {gate.shape}")
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables shape ({b_sz}, max_pages), got {block_tables.shape}"
        )

    rel_proj_spec = _prepare_spec_rel_proj(rel_proj)
    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(
            b_sz, block_tables.shape[1] * PAGE_SIZE, h_kv=h_kv
        )
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts, b_sz)

    # Pack Q/R/gate/sinks ONCE and stream packed tiles zero-reshape across all 3 kernels
    q_pack = _pack_spec_tensor(q.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    r_pack = _pack_spec_tensor(r.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    gate_pack = _pack_spec_tensor(gate.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    sinks_tile = _pack_spec_sinks_tile(sinks, b_sz, q_group, h_q, h_kv, gqa)
    k_scales_f32 = k_scales if k_scales.dtype == jnp.float32 else k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales if v_scales.dtype == jnp.float32 else v_scales.astype(jnp.float32)

    out_near_pad, lse_near_pad = _rel_spec_verify_near_int8_packed(
        q_pack,
        r_pack,
        rel_proj_spec,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
        block_tables,
        base_positions,
        q_group=q_group,
        ring_pages=None,
        is_local=False,
        apply_sink=False,
        sm_scale=sm_scale,
    )
    out_parts_pad, lse_parts_pad = _far_spec_verify_splitk_int8_packed(
        q_pack,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
        block_tables,
        base_positions,
        q_group=q_group,
        num_splits=num_splits,
        sm_scale=sm_scale,
    )
    out_pad = spec_verify_splitk_merge_gate_sink_pallas(
        out_near_pad,
        lse_near_pad,
        out_parts_pad,
        lse_parts_pad,
        gate_pack,
        sinks_tile,
        h_kv=h_kv,
        return_packed=True,
    )
    return _unpack_spec_out(out_pad, b_sz, q_group, h_kv, gqa, h_q)


def adaptive_spec_verify_near_int8_far_fwht_int4_pallas(
    q: jax.Array,                           # (B, Q_GROUP, H_q, 128) bf16
    r: jax.Array,                           # (B, Q_GROUP, H_q, 16) bf16
    rel_proj: jax.Array,                    # (16, 1024) raw OR (16, 1280) pre-prepared bf16
    k_near_i8: jax.Array,                   # (num_near_pages, H_kv, 128, 128) int8
    k_near_scales: jax.Array,               # (num_near_pages, H_kv, 128) f32
    v_near_i8: jax.Array,                   # (num_near_pages, H_kv, 128, 128) int8
    v_near_scales: jax.Array,               # (num_near_pages, H_kv, 128) f32
    k_far_i4: jax.Array,                    # (num_far_pages, H_kv, 16, 128) uint32
    k_far_scales: jax.Array,                # (num_far_pages, H_kv, 128) f32
    v_far_i4: jax.Array,                    # (num_far_pages, H_kv, 16, 128) uint32
    v_far_scales: jax.Array,                # (num_far_pages, H_kv, 128) f32
    block_tables_near: jax.Array,           # (B, ring_pages) or (B, max_pages) int32
    seq_lens: jax.Array,                    # (B,) int32
    gate: jax.Array,                        # (B, Q_GROUP, H_q, 128) bf16
    sinks: jax.Array,                       # (B, Q_GROUP, H_q) or (B, H_q) f32
    *,
    block_tables_far: jax.Array | None = None,
    near_ring_pages: int | None = None,
    q_starts: jax.Array | None = None,
    num_splits: int | None = None,
    rotate_k: bool = True,
    rotate_v: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """1-call 291K+ Adaptive Near-INT8 / Far-FWHT-INT4 `q_group` spec-verify on TPU v5p.

    Supports separate compact near/far block tables (including O(1) `near_ring_pages=10`
    for `block_tables_near` paired with full linear `block_tables_far`), streaming packed
    `(B, H_kv, [S,] Q_GROUP * 8, 128)` tiles across all 3 kernels with zero reshapes.
    """
    b_sz, q_group, h_q, h_kv, gqa = _validate_spec_int8_kv(
        q, k_near_i8, k_near_scales, v_near_i8, v_near_scales
    )
    _, _, _, h_kv_far, _ = _validate_spec_int4_kv(
        q, k_far_i4, k_far_scales, v_far_i4, v_far_scales
    )
    if h_kv_far != h_kv:
        raise ValueError(f"Near H_kv={h_kv} != far H_kv={h_kv_far}")
    if r.shape != (b_sz, q_group, h_q, D_REL):
        raise ValueError(f"Expected r shape {(b_sz, q_group, h_q, D_REL)}, got {r.shape}")
    if gate.shape != (b_sz, q_group, h_q, HEAD_DIM):
        raise ValueError(f"Expected gate shape {(b_sz, q_group, h_q, HEAD_DIM)}, got {gate.shape}")

    bt_far = block_tables_near if block_tables_far is None else block_tables_far
    if block_tables_near.ndim != 2 or block_tables_near.shape[0] != b_sz:
        raise ValueError(
            f"Expected 2D block_tables_near ({b_sz}, ...), got {block_tables_near.shape}"
        )
    if bt_far.ndim != 2 or bt_far.shape[0] != b_sz:
        raise ValueError(f"Expected 2D block_tables_far ({b_sz}, ...), got {bt_far.shape}")
    if near_ring_pages is not None:
        if near_ring_pages < SPEC_RING_PAGES:
            raise ValueError(
                f"near_ring_pages must be >= {SPEC_RING_PAGES}, got {near_ring_pages}"
            )
        if block_tables_near.shape[1] < near_ring_pages:
            raise ValueError(
                f"block_tables_near width {block_tables_near.shape[1]} < "
                f"near_ring_pages={near_ring_pages}"
            )

    rel_proj_spec = _prepare_spec_rel_proj(rel_proj)
    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(
            b_sz, bt_far.shape[1] * PAGE_SIZE, h_kv=h_kv
        )
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts, b_sz)

    q_pack = _pack_spec_tensor(q.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    r_pack = _pack_spec_tensor(r.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    gate_pack = _pack_spec_tensor(gate.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    sinks_tile = _pack_spec_sinks_tile(sinks, b_sz, q_group, h_q, h_kv, gqa)

    kn_sc = (
        k_near_scales if k_near_scales.dtype == jnp.float32 else k_near_scales.astype(jnp.float32)
    )
    vn_sc = (
        v_near_scales if v_near_scales.dtype == jnp.float32 else v_near_scales.astype(jnp.float32)
    )
    kf_sc = (
        k_far_scales if k_far_scales.dtype == jnp.float32 else k_far_scales.astype(jnp.float32)
    )
    vf_sc = (
        v_far_scales if v_far_scales.dtype == jnp.float32 else v_far_scales.astype(jnp.float32)
    )

    out_near_pad, lse_near_pad = _rel_spec_verify_near_int8_packed(
        q_pack,
        r_pack,
        rel_proj_spec,
        k_near_i8,
        kn_sc,
        v_near_i8,
        vn_sc,
        block_tables_near,
        base_positions,
        q_group=q_group,
        ring_pages=near_ring_pages,
        is_local=False,
        apply_sink=False,
        sm_scale=sm_scale,
    )
    out_parts_pad, lse_parts_pad = _far_spec_verify_splitk_fwht_packed(
        q_pack,
        k_far_i4,
        kf_sc,
        v_far_i4,
        vf_sc,
        bt_far,
        base_positions,
        q_group=q_group,
        num_splits=num_splits,
        sm_scale=sm_scale,
        k_is_int8=False,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
    )
    out_pad = spec_verify_splitk_merge_gate_sink_pallas(
        out_near_pad,
        lse_near_pad,
        out_parts_pad,
        lse_parts_pad,
        gate_pack,
        sinks_tile,
        h_kv=h_kv,
        return_packed=True,
    )
    return _unpack_spec_out(out_pad, b_sz, q_group, h_kv, gqa, h_q)


def adaptive_spec_verify_near_int8_far_k8v4_pallas(
    q: jax.Array,                           # (B, Q_GROUP, H_q, 128) bf16
    r: jax.Array,                           # (B, Q_GROUP, H_q, 16) bf16
    rel_proj: jax.Array,                    # (16, 1024) raw OR (16, 1280) pre-prepared bf16
    k_near_i8: jax.Array,                   # (num_near_pages, H_kv, 128, 128) int8
    k_near_scales: jax.Array,               # (num_near_pages, H_kv, 128) f32
    v_near_i8: jax.Array,                   # (num_near_pages, H_kv, 128, 128) int8
    v_near_scales: jax.Array,               # (num_near_pages, H_kv, 128) f32
    k_far_i8: jax.Array,                    # (num_far_pages, H_kv, 128, 128) int8
    k_far_scales: jax.Array,                # (num_far_pages, H_kv, 128) f32
    v_far_i4: jax.Array,                    # (num_far_pages, H_kv, 16, 128) uint32
    v_far_scales: jax.Array,                # (num_far_pages, H_kv, 128) f32
    block_tables_near: jax.Array,           # (B, ring_pages) or (B, max_pages) int32
    seq_lens: jax.Array,                    # (B,) int32
    gate: jax.Array,                        # (B, Q_GROUP, H_q, 128) bf16
    sinks: jax.Array,                       # (B, Q_GROUP, H_q) or (B, H_q) f32
    *,
    block_tables_far: jax.Array | None = None,
    near_ring_pages: int | None = None,
    q_starts: jax.Array | None = None,
    num_splits: int | None = None,
    rotate_k: bool = False,
    rotate_v: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """1-call 291K+ Adaptive Near-INT8 / Far-K8V4 `q_group` spec-verify on TPU v5p."""
    b_sz, q_group, h_q, h_kv, gqa = _validate_spec_int8_kv(
        q, k_near_i8, k_near_scales, v_near_i8, v_near_scales
    )
    _, _, _, h_kv_far, _ = _validate_spec_k8v4_kv(
        q, k_far_i8, k_far_scales, v_far_i4, v_far_scales
    )
    if h_kv_far != h_kv:
        raise ValueError(f"Near H_kv={h_kv} != far H_kv={h_kv_far}")
    if r.shape != (b_sz, q_group, h_q, D_REL):
        raise ValueError(f"Expected r shape {(b_sz, q_group, h_q, D_REL)}, got {r.shape}")
    if gate.shape != (b_sz, q_group, h_q, HEAD_DIM):
        raise ValueError(f"Expected gate shape {(b_sz, q_group, h_q, HEAD_DIM)}, got {gate.shape}")

    bt_far = block_tables_near if block_tables_far is None else block_tables_far
    if block_tables_near.ndim != 2 or block_tables_near.shape[0] != b_sz:
        raise ValueError(
            f"Expected 2D block_tables_near ({b_sz}, ...), got {block_tables_near.shape}"
        )
    if bt_far.ndim != 2 or bt_far.shape[0] != b_sz:
        raise ValueError(f"Expected 2D block_tables_far ({b_sz}, ...), got {bt_far.shape}")
    if near_ring_pages is not None:
        if near_ring_pages < SPEC_RING_PAGES:
            raise ValueError(
                f"near_ring_pages must be >= {SPEC_RING_PAGES}, got {near_ring_pages}"
            )
        if block_tables_near.shape[1] < near_ring_pages:
            raise ValueError(
                f"block_tables_near width {block_tables_near.shape[1]} < "
                f"near_ring_pages={near_ring_pages}"
            )

    rel_proj_spec = _prepare_spec_rel_proj(rel_proj)
    if num_splits is None:
        num_splits = choose_num_splits_long_ctx(
            b_sz, bt_far.shape[1] * PAGE_SIZE, h_kv=h_kv
        )
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    base_positions = _resolve_base_positions(seq_lens, q_group, q_starts, b_sz)

    q_pack = _pack_spec_tensor(q.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    r_pack = _pack_spec_tensor(r.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    gate_pack = _pack_spec_tensor(gate.astype(jnp.bfloat16), b_sz, q_group, h_kv, gqa)
    sinks_tile = _pack_spec_sinks_tile(sinks, b_sz, q_group, h_q, h_kv, gqa)

    kn_sc = (
        k_near_scales if k_near_scales.dtype == jnp.float32 else k_near_scales.astype(jnp.float32)
    )
    vn_sc = (
        v_near_scales if v_near_scales.dtype == jnp.float32 else v_near_scales.astype(jnp.float32)
    )
    kf_sc = (
        k_far_scales if k_far_scales.dtype == jnp.float32 else k_far_scales.astype(jnp.float32)
    )
    vf_sc = (
        v_far_scales if v_far_scales.dtype == jnp.float32 else v_far_scales.astype(jnp.float32)
    )

    out_near_pad, lse_near_pad = _rel_spec_verify_near_int8_packed(
        q_pack,
        r_pack,
        rel_proj_spec,
        k_near_i8,
        kn_sc,
        v_near_i8,
        vn_sc,
        block_tables_near,
        base_positions,
        q_group=q_group,
        ring_pages=near_ring_pages,
        is_local=False,
        apply_sink=False,
        sm_scale=sm_scale,
    )
    out_parts_pad, lse_parts_pad = _far_spec_verify_splitk_fwht_packed(
        q_pack,
        k_far_i8,
        kf_sc,
        v_far_i4,
        vf_sc,
        bt_far,
        base_positions,
        q_group=q_group,
        num_splits=num_splits,
        sm_scale=sm_scale,
        k_is_int8=True,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
    )
    out_pad = spec_verify_splitk_merge_gate_sink_pallas(
        out_near_pad,
        lse_near_pad,
        out_parts_pad,
        lse_parts_pad,
        gate_pack,
        sinks_tile,
        h_kv=h_kv,
        return_packed=True,
    )
    return _unpack_spec_out(out_pad, b_sz, q_group, h_kv, gqa, h_q)


__all__ = [
    "ALLOWED_NUM_SPLITS_LONG_CTX",
    "INT4_PACKED_ROWS",
    "PAGE_SIZE",
    "SPEC_NUM_NEAR_PAGES",
    "SPEC_REL_PROJ_COLS",
    "SPEC_RING_PAGES",
    "adaptive_spec_verify_near_int8_far_fwht_int4_pallas",
    "adaptive_spec_verify_near_int8_far_k8v4_pallas",
    "choose_num_splits_long_ctx",
    "far_spec_verify_splitk_fwht_int4_pallas",
    "far_spec_verify_splitk_int8_pallas",
    "far_spec_verify_splitk_k8v4_pallas",
    "global_spec_verify_int8_pallas",
    "prepare_rel_proj_spec_padded",
    "rel_spec_verify_ring_int8_pallas",
    "scatter_spec_swa_ring_kv_int8",
    "spec_verify_splitk_merge_gate_sink_pallas",
]
