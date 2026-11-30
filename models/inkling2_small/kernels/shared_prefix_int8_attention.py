"""Pallas TPU v5p kernels: 291K Shared-Prefix INT8 Two-Pass Paged Decode Attention.

Upgrades Inkling 2 Small's two-pass shared-prefix + private-suffix decode architecture
(`models/inkling2_small/kernels/rel_grouped_and_prefix_attention.py`) to the zero-padding
TPU v5p-native symmetric INT8 paged KV cache layout (`models/inkling2_small/kernels/kv_int8_attention.py`):

  1. `shared_prefix_pages_int8_pallas` (Pass 1):
     - Double-buffered async INT8 KV pages + FP32 scales:
       `k_vmem, v_vmem: (2, 128, 128) int8` (32 KiB each) + `ks_vmem, vs_vmem: (2, 128) f32` (1 KiB each).
     - Deferred per-token scaling (`scores = raw_scores * (k_scale * sm_scale)[None, :]` and
       `p_scaled = p_exp * v_scale[None, :]`): ZERO `(128, 128)` VPU dequant multiplies!
     - Groups up to `BB = 16` decode sequences (`16 * 8 = 128` Q rows = full TPU v5p 128x128 MXU!)
       per KV head, loading EVERY shared prefix INT8 page ONCE per batch tile:
       `16 * (512 / 264) = 31.03x` less KV HBM3 traffic on a shared 200K-262K Claude Code repo prefix
       compared to ungrouped BF16!
     - Two-phase sweep: zero-bias MXU on all far shared-prefix pages + zero-gather `pltpu.roll`
       (`2176`-col table) on at most 9 near shared-prefix pages when any sequence has suffix `< 1024`.
     - Tiny 291K SMEM footprint: `prefix_block_table` is 1D `(2048,) int32` = **8 KiB** at 262K prefix!

  2. `private_suffix_merge_int8_pallas` (Pass 2) & `shared_prefix_paged_decode_int8_pallas`:
     - `grid = (B, H_kv)` double-buffered async INT8 sweep over each sequence's private suffix pages
       `[prefix_len .. seq_lens[b] - 1]` with exact 9-page 1-roll relative bias, fused FlashDecoding
       LSE merge with Pass 1 `(out_prefix, lse_prefix)`, and fused Inkling 2 `gate_sink` in VMEM!
     - Tiny 291K SMEM footprint: `suffix_block_tables` is `(16, 32) int32` = **2 KiB** at 4K private suffix
       (vs 160 KiB for unshared `(16, 2560)` block tables!).
     - 100% NaN-safe on poisoned unused prefix tail slots and unused suffix slots.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.ref.rel_grouped_and_prefix_attention import (
    PREFIX_BIAS_COLS,
    PREFIX_NUM_NEAR_PAGES,
    PREFIX_REL_PROJ_COLS,
    SPEC_REL_PROJ_COLS,
    prepare_rel_proj_prefix_padded,
)
from models.inkling2_small.ref.rel_paged_attention import (
    NUM_NEAR_PAGES,
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.spec import D_REL, HEAD_DIM, REL_EXTENT

LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def _validate_shared_prefix_int8_inputs(
    q: jax.Array,
    r: jax.Array,
    k_cache_i8: jax.Array,
    k_scales: jax.Array,
    v_cache_i8: jax.Array,
    v_scales: jax.Array,
) -> tuple[int, int, int, int]:
    """Validate shapes/dtypes of INT8 paged KV cache + queries and return `(B, H_q, H_kv, gqa)`."""
    b_sz, h_q, d = q.shape
    if d != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
    if r.shape != (b_sz, h_q, D_REL):
        raise ValueError(f"Expected r shape {(b_sz, h_q, D_REL)}, got {r.shape}")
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
        raise ValueError(f"gqa={gqa} > 8 not supported in single-VREG sublane packing")
    return b_sz, h_q, h_kv, gqa


def _prepare_prefix_rel_proj(rel_proj: jax.Array) -> jax.Array:
    if rel_proj.shape == (D_REL, REL_EXTENT):
        return prepare_rel_proj_prefix_padded(rel_proj)
    if rel_proj.shape == (D_REL, PREFIX_REL_PROJ_COLS):
        return rel_proj.astype(jnp.bfloat16)
    raise ValueError(
        f"Expected rel_proj shape {(D_REL, REL_EXTENT)} or {(D_REL, PREFIX_REL_PROJ_COLS)}, "
        f"got {rel_proj.shape}"
    )


def _prepare_suffix_rel_proj(rel_proj: jax.Array) -> jax.Array:
    if rel_proj.shape == (D_REL, REL_EXTENT):
        return prepare_rel_proj_rev_padded(rel_proj)
    if rel_proj.shape == (D_REL, REL_PROJ_ALIGNED_COLS):
        return rel_proj.astype(jnp.bfloat16)
    if rel_proj.shape == (D_REL, PREFIX_REL_PROJ_COLS):
        return rel_proj[:, :REL_PROJ_ALIGNED_COLS].astype(jnp.bfloat16)
    if rel_proj.shape == (D_REL, SPEC_REL_PROJ_COLS):
        return rel_proj[:, :REL_PROJ_ALIGNED_COLS].astype(jnp.bfloat16)
    raise ValueError(
        f"Expected rel_proj shape {(D_REL, REL_EXTENT)}, {(D_REL, REL_PROJ_ALIGNED_COLS)}, "
        f"or {(D_REL, PREFIX_REL_PROJ_COLS)}, got {rel_proj.shape}"
    )


# ===========================================================================
# Pass 1: Shared-Prefix INT8 Paged Attention (BB=16 -> Full 128x128 MXU!)
# ===========================================================================
def _shared_prefix_pages_int8_kernel(
    # SMEM scalar prefetch
    prefix_block_table_smem,  # (max_prefix_pages,) int32 — only 8 KiB at 262K prefix!
    seq_lens_smem,            # (B_pad,) int32
    prefix_len_smem,          # (1,) int32
    # VMEM BlockSpec inputs
    q_ref,                    # (bb * 8, 128) bf16
    r_ref,                    # (bb * 8, 16) bf16
    rel_proj_ref,             # (16, 2176) bf16 ([rev | 1152 zeros])
    # HBM INT8 paged KV caches + per-token FP32 scales
    k_cache_hbm,              # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,             # (num_pages, H_kv, 128) f32
    v_cache_hbm,              # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,             # (num_pages, H_kv, 128) f32
    # VMEM BlockSpec outputs
    out_ref,                  # (bb * 8, 128) f32
    lse_ref,                  # (bb * 8, 128) f32 (broadcast LSE, -inf if 0 prefix tokens)
    # Scratch VMEM double buffers + bias + DMA semaphores
    k_vmem,                   # (2, 128, 128) int8
    v_vmem,                   # (2, 128, 128) int8
    ks_vmem,                  # (2, 128) f32
    vs_vmem,                  # (2, 128) f32
    bias_vmem,                # (bb * 8, 1152) f32
    win_start_vmem,           # (bb * 8, 128) int32
    k_sems,                   # DMA semaphore (2,)
    v_sems,                   # DMA semaphore (2,)
    ks_sems,                  # DMA semaphore (2,)
    vs_sems,                  # DMA semaphore (2,)
    *,
    bb: int,
    sm_scale: float,
    is_local: bool,
):
    b_tile = pl.program_id(0)
    kh = pl.program_id(1)
    b0 = b_tile * jnp.int32(bb)
    m_rows = bb * 8

    prefix_len = prefix_len_smem[0]
    num_prefix_pages = (prefix_len + jnp.int32(PAGE_SIZE - 1)) >> 7
    prefix_near_base = num_prefix_pages - jnp.int32(PREFIX_NUM_NEAR_PAGES)

    # Earliest query position across this batch tile determines the far/near prefix split
    def _min_q_body(i, cur_min):
        qp = seq_lens_smem[b0 + i] - jnp.int32(1)
        return jnp.minimum(cur_min, qp)

    min_q_pos = jax.lax.fori_loop(0, bb, _min_q_body, jnp.int32(0x7FFFFFFF))
    min_near_kv = jnp.maximum(jnp.int32(0), min_q_pos - jnp.int32(REL_EXTENT - 1))
    min_valid_base = jnp.maximum(jnp.int32(0), prefix_near_base)
    near_prefix_start = jnp.minimum(
        num_prefix_pages,
        jnp.maximum(min_valid_base, min_near_kv >> 7),
    )

    q_tile = q_ref[...]  # (M_rows, 128) bf16
    col_mat = jax.lax.broadcasted_iota(jnp.int32, (m_rows, PAGE_SIZE), 1)

    def _start_prefix_dma(p_idx):
        phys_page = prefix_block_table_smem[p_idx]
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

    def _wait_prefix_dma(p_idx):
        phys_page = prefix_block_table_smem[p_idx]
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

    sm_scale_log2 = float(sm_scale * LOG2E)
    log2e_f32 = jnp.float32(LOG2E)
    init_m = jnp.full((m_rows, 1), -1e30, dtype=jnp.float32)
    init_l = jnp.zeros((m_rows, 1), dtype=jnp.float32)
    init_acc = jnp.zeros((m_rows, HEAD_DIM), dtype=jnp.float32)
    state = (init_m, init_l, init_acc)

    # -----------------------------------------------------------------------
    # Phase 1 (global layers only): Far shared-prefix INT8 pages [0 .. near_prefix_start)
    # Zero relative bias + deferred per-token scaling -> pure 128x128 MXU reuse!
    # -----------------------------------------------------------------------
    if not is_local:
        @pl.when(near_prefix_start > 0)
        def _start_first_far():
            _start_prefix_dma(jnp.int32(0))

        def _far_body(p, st):
            m_prev, l_prev, acc_prev = st

            @pl.when(p + 1 < near_prefix_start)
            def _prefetch_next_far():
                _start_prefix_dma(p + 1)

            _wait_prefix_dma(p)
            slot = p & 1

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
            scores = raw_scores * (k_scale_vec * sm_scale_log2)[None, :]

            kv_pos_mat = p * jnp.int32(PAGE_SIZE) + col_mat
            valid = kv_pos_mat < prefix_len
            scores = jnp.where(valid, scores, jnp.float32(-1e30))

            m_block = jnp.max(scores, axis=-1, keepdims=True)
            m_new = jnp.maximum(m_prev, m_block)
            alpha = jnp.exp2(m_prev - m_new)
            p_exp = jnp.where(valid, jnp.exp2(scores - m_new), jnp.float32(0.0))
            l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

            # Deferred V scale masked with `valid` so poisoned tail scales never leak NaN
            p_scaled = jnp.where(valid, p_exp * v_scale_vec[None, :], jnp.float32(0.0))
            pv = jnp.dot(
                p_scaled.astype(jnp.bfloat16), v_page_bf16, preferred_element_type=jnp.float32
            )
            acc_new = acc_prev * alpha + pv
            return (m_new, l_new, acc_new)

        state = jax.lax.fori_loop(jnp.int32(0), near_prefix_start, _far_body, state)

    # -----------------------------------------------------------------------
    # Phase 2: Near shared-prefix INT8 pages [near_prefix_start .. num_prefix_pages) (<= 9)
    # Only runs when at least one sequence in the tile has suffix < 1024.
    # -----------------------------------------------------------------------
    has_near_prefix = near_prefix_start < num_prefix_pages

    @pl.when(has_near_prefix)
    def _prep_near_bias_and_start():
        proj_tile = rel_proj_ref[...]  # (16, 2176) bf16

        def _prep_seq(i, _):
            q_pos_i = seq_lens_smem[b0 + i] - jnp.int32(1)
            rel_q_col = q_pos_i - prefix_near_base * jnp.int32(PAGE_SIZE)
            shift_i = jnp.clip(
                rel_q_col - jnp.int32(REL_EXTENT - 1),
                jnp.int32(0),
                jnp.int32(PREFIX_BIAS_COLS),
            )
            r_i = r_ref[pl.ds(i * 8, 8), :]  # (8, 16) bf16
            bias_rev = jnp.dot(r_i, proj_tile, preferred_element_type=jnp.float32)  # (8, 2176)
            rolled = pltpu.roll(bias_rev, shift=shift_i, axis=1)
            bias_vmem[pl.ds(i * 8, 8), :] = rolled[:, :PREFIX_BIAS_COLS] * log2e_f32
            if is_local:
                win_start_vmem[pl.ds(i * 8, 8), :] = jnp.full(
                    (8, PAGE_SIZE), q_pos_i - jnp.int32(REL_EXTENT - 1), dtype=jnp.int32
                )

        jax.lax.fori_loop(0, bb, _prep_seq, None)
        _start_prefix_dma(near_prefix_start)

    def _near_body(p, st):
        m_prev, l_prev, acc_prev = st

        @pl.when(p + 1 < num_prefix_pages)
        def _prefetch_next_near():
            _start_prefix_dma(p + 1)

        _wait_prefix_dma(p)
        slot = p & 1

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
        scores = raw_scores * (k_scale_vec * sm_scale_log2)[None, :]
        p_idx = p - prefix_near_base
        bias_page = bias_vmem[:, pl.ds(p_idx * PAGE_SIZE, PAGE_SIZE)]  # (M_rows, 128) f32
        scores = scores + bias_page

        kv_pos_mat = p * jnp.int32(PAGE_SIZE) + col_mat
        if is_local:
            valid = (kv_pos_mat < prefix_len) & (kv_pos_mat >= win_start_vmem[...])
        else:
            valid = kv_pos_mat < prefix_len
        scores = jnp.where(valid, scores, jnp.float32(-1e30))

        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp2(m_prev - m_new)
        p_exp = jnp.where(valid, jnp.exp2(scores - m_new), jnp.float32(0.0))
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        p_scaled = jnp.where(valid, p_exp * v_scale_vec[None, :], jnp.float32(0.0))
        pv = jnp.dot(
            p_scaled.astype(jnp.bfloat16), v_page_bf16, preferred_element_type=jnp.float32
        )
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(
        near_prefix_start, num_prefix_pages, _near_body, state
    )

    # Per-row safe epilogue: rows attending to 0 prefix tokens emit (0.0, -inf)
    has_valid = l_final > jnp.float32(0.0)
    safe_l = jnp.where(has_valid, l_final, jnp.float32(1.0))
    out_f32 = jnp.where(has_valid, acc_final / safe_l, jnp.float32(0.0))
    lse_col = jnp.where(has_valid, m_final * jnp.float32(_LN2) + jnp.log(safe_l), jnp.float32(-jnp.inf))

    out_ref[...] = out_f32
    lse_ref[...] = jnp.broadcast_to(lse_col, (m_rows, HEAD_DIM))


def shared_prefix_pages_int8_pallas(
    q: jax.Array,                    # (B, H_q, 128) bf16
    r: jax.Array,                    # (B, H_q, 16) bf16
    rel_proj: jax.Array,             # (16, 1024) raw OR (16, 2176) pre-prepared bf16
    k_cache_i8: jax.Array,           # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,             # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,           # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,             # (num_pages, H_kv, 128) f32
    prefix_block_table: jax.Array,   # (max_prefix_pages,) int32
    seq_lens: jax.Array,             # (B,) int32
    prefix_len: int | jax.Array,     # scalar int32 (>= 0)
    *,
    is_local: bool = False,
    batch_tile: int = 16,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Pass 1: Shared-prefix INT8 Pallas TPU v5p kernel reusing each prefix page across `BB` seqs.

    Groups up to `batch_tile` (default 16 -> `16 * 8 = 128` rows = full TPU v5p MXU!) decode
    requests per KV head, loading each double-buffered INT8 prefix page + FP32 scales ONCE per
    tile (`~31x` less KV HBM3 traffic vs ungrouped BF16 at `B=16`!).

    Returns `(out_prefix_f32 (B, H_q, 128), lse_prefix_f32 (B, H_q))`.
    """
    b_sz, h_q, h_kv, gqa = _validate_shared_prefix_int8_inputs(
        q, r, k_cache_i8, k_scales, v_cache_i8, v_scales
    )
    if batch_tile < 1 or batch_tile > 16:
        raise ValueError(f"batch_tile={batch_tile} must be in [1, 16]")

    rel_proj_pre = _prepare_prefix_rel_proj(rel_proj)
    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale

    # Exact B for B <= batch_tile (zero wasted rows), else batch_tile
    bb = b_sz if b_sz <= batch_tile else batch_tile
    pad_b = (-b_sz) % bb
    b_pad = b_sz + pad_b
    num_b_tiles = b_pad // bb
    m_rows = bb * 8

    prefix_len_arr = jnp.asarray(prefix_len, dtype=jnp.int32).reshape(1)
    seq_lens_i32 = seq_lens.astype(jnp.int32)

    q_b = q.astype(jnp.bfloat16)
    r_b = r.astype(jnp.bfloat16)
    if pad_b > 0:
        q_b = jnp.pad(q_b, ((0, pad_b), (0, 0), (0, 0)))
        r_b = jnp.pad(r_b, ((0, pad_b), (0, 0), (0, 0)))
        # Padded dummy slots get a far seq_len so they never pull min_q_pos earlier
        pad_sl = jnp.maximum(
            jnp.max(seq_lens_i32), prefix_len_arr[0] + jnp.int32(REL_EXTENT + 1)
        )
        seq_lens_i32 = jnp.concatenate(
            [seq_lens_i32, jnp.full((pad_b,), pad_sl, dtype=jnp.int32)], axis=0
        )

    pad_gqa = 8 - gqa
    q_g = q_b.reshape(num_b_tiles, bb, h_kv, gqa, HEAD_DIM)
    r_g = r_b.reshape(num_b_tiles, bb, h_kv, gqa, D_REL)
    if pad_gqa > 0:
        q_g = jnp.pad(q_g, ((0, 0), (0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        r_g = jnp.pad(r_g, ((0, 0), (0, 0), (0, 0), (0, pad_gqa), (0, 0)))
    # (num_b_tiles, H_kv, bb * 8, C)
    q_pack = jnp.transpose(q_g, (0, 2, 1, 3, 4)).reshape(num_b_tiles, h_kv, m_rows, HEAD_DIM)
    r_pack = jnp.transpose(r_g, (0, 2, 1, 3, 4)).reshape(num_b_tiles, h_kv, m_rows, D_REL)

    # Guard empty prefix_block_table when prefix_len == 0 (never read when prefix_len == 0)
    pbt = prefix_block_table.astype(jnp.int32)
    if pbt.shape[0] == 0:
        pbt = jnp.zeros((1,), dtype=jnp.int32)

    k_scales_f32 = k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales.astype(jnp.float32)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(num_b_tiles, h_kv),
        in_specs=[
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda bt, kh, *_: (bt, kh, 0, 0)),
            pl.BlockSpec((None, None, m_rows, D_REL), lambda bt, kh, *_: (bt, kh, 0, 0)),
            pl.BlockSpec((D_REL, PREFIX_REL_PROJ_COLS), lambda bt, kh, *_: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda bt, kh, *_: (bt, kh, 0, 0)),
            pl.BlockSpec((None, None, m_rows, HEAD_DIM), lambda bt, kh, *_: (bt, kh, 0, 0)),
        ],
        scratch_shapes=[
            pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
            pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
            pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
            pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
            pltpu.VMEM((m_rows, PREFIX_BIAS_COLS), jnp.float32),
            pltpu.VMEM((m_rows, PAGE_SIZE), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )

    out_pad, lse_pad = pl.pallas_call(
        functools.partial(
            _shared_prefix_pages_int8_kernel,
            bb=bb,
            sm_scale=sm_scale,
            is_local=is_local,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((num_b_tiles, h_kv, m_rows, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((num_b_tiles, h_kv, m_rows, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name=f"inkling2_v5p_shared_prefix_int8_bb{bb}_{'local' if is_local else 'global'}",
    )(
        pbt,
        seq_lens_i32,
        prefix_len_arr,
        q_pack,
        r_pack,
        rel_proj_pre,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
    )

    out_full = jnp.transpose(
        out_pad.reshape(num_b_tiles, h_kv, bb, 8, HEAD_DIM)[:, :, :, :gqa, :], (0, 2, 1, 3, 4)
    ).reshape(b_pad, h_q, HEAD_DIM)
    lse_full = jnp.transpose(
        lse_pad[:, :, :, 0].reshape(num_b_tiles, h_kv, bb, 8)[:, :, :, :gqa], (0, 2, 1, 3)
    ).reshape(b_pad, h_q)
    return out_full[:b_sz], lse_full[:b_sz]


# ===========================================================================
# Pass 2: Private-Suffix INT8 Sweep + Fused FlashDecoding LSE Merge + Sink
# ===========================================================================
def _private_suffix_merge_int8_body(
    b,
    kh,
    suffix_block_tables_smem,  # (B, max_suffix_pages) int32
    seq_lens_smem,             # (B,) int32
    prefix_len_smem,           # (1,) int32
    q_ref,                     # (8, 128) bf16
    r_ref,                     # (8, 16) bf16
    rel_proj_ref,              # (16, 1152) bf16 ([rev | 128 zeros])
    out_prefix_ref,            # (8, 128) f32
    lse_prefix_ref,            # (8, 128) f32
    k_cache_hbm,               # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,              # (num_pages, H_kv, 128) f32
    v_cache_hbm,               # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,              # (num_pages, H_kv, 128) f32
    k_vmem,                    # (2, 128, 128) int8
    v_vmem,                    # (2, 128, 128) int8
    ks_vmem,                   # (2, 128) f32
    vs_vmem,                   # (2, 128) f32
    bias_vmem,                 # (8, 1152) f32
    k_sems,                    # DMA semaphore (2,)
    v_sems,                    # DMA semaphore (2,)
    ks_sems,                   # DMA semaphore (2,)
    vs_sems,                   # DMA semaphore (2,)
    *,
    sm_scale: float,
    is_local: bool,
):
    """Pass 2 core: double-buffered INT8 private-suffix sweep + fused FlashDecoding LSE merge."""
    prefix_len = prefix_len_smem[0]
    seq_len = seq_lens_smem[b]
    suffix_len = seq_len - prefix_len
    has_suffix = suffix_len > 0

    sq_pos = jnp.maximum(jnp.int32(0), suffix_len - jnp.int32(1))
    sq_page = sq_pos >> 7
    sq_off = sq_pos & 127
    first_sp_base = sq_page - jnp.int32(NUM_NEAR_PAGES - 1)  # sq_page - 8
    min_near_sq = jnp.maximum(jnp.int32(0), sq_pos - jnp.int32(REL_EXTENT - 1))
    near_sp_start = min_near_sq >> 7
    start_p_idx = near_sp_start - first_sp_base  # guaranteed in [0..8]

    q_tile = q_ref[...]  # (8, 128) bf16
    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)

    def _start_suffix_dma(sp, slot):
        phys_page = suffix_block_tables_smem[b, sp]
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

    def _wait_suffix_dma(sp, slot):
        phys_page = suffix_block_tables_smem[b, sp]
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

    sm_scale_log2 = float(sm_scale * LOG2E)
    log2e_f32 = jnp.float32(LOG2E)
    init_m = jnp.full((8, 1), -1e30, dtype=jnp.float32)
    init_l = jnp.zeros((8, 1), dtype=jnp.float32)
    init_acc = jnp.zeros((8, HEAD_DIM), dtype=jnp.float32)
    state = (init_m, init_l, init_acc)

    # Phase 1 (global only): far private-suffix INT8 pages [0 .. near_sp_start)
    # Every token in these pages is strictly valid (< min_near_sq <= sq_pos) with zero bias
    if not is_local:
        num_far = jnp.where(has_suffix, near_sp_start, jnp.int32(0))

        @pl.when(num_far > 0)
        def _start_first_far():
            _start_suffix_dma(jnp.int32(0), jnp.int32(0))

        def _far_body(sp, st):
            m_prev, l_prev, acc_prev = st

            @pl.when(sp + 1 < num_far)
            def _prefetch_next_far():
                _start_suffix_dma(sp + 1, (sp + 1) & 1)

            slot = sp & 1
            _wait_suffix_dma(sp, slot)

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
            scores = raw_scores * (k_scale_vec * sm_scale_log2)[None, :]

            m_block = jnp.max(scores, axis=-1, keepdims=True)
            m_new = jnp.maximum(m_prev, m_block)
            alpha = jnp.exp2(m_prev - m_new)
            p_exp = jnp.exp2(scores - m_new)
            l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)
            p_scaled = p_exp * v_scale_vec[None, :]
            pv = jnp.dot(
                p_scaled.astype(jnp.bfloat16), v_page_bf16, preferred_element_type=jnp.float32
            )
            acc_new = acc_prev * alpha + pv
            return (m_new, l_new, acc_new)

        state = jax.lax.fori_loop(jnp.int32(0), num_far, _far_body, state)

    # Phase 2: near private-suffix INT8 pages [start_p_idx .. 9) with exact 1-roll relative bias
    @pl.when(has_suffix)
    def _prep_near_and_start():
        r_tile = r_ref[...]
        proj_tile = rel_proj_ref[...]
        bias_rev = jnp.dot(r_tile, proj_tile, preferred_element_type=jnp.float32)
        bias_vmem[...] = pltpu.roll(bias_rev, shift=sq_off + 1, axis=1) * log2e_f32
        _start_suffix_dma(first_sp_base + start_p_idx, start_p_idx & 1)

    near_end = jnp.where(has_suffix, jnp.int32(NUM_NEAR_PAGES), start_p_idx)

    def _near_body(p_idx, st):
        m_prev, l_prev, acc_prev = st

        @pl.when(p_idx + 1 < near_end)
        def _prefetch_next_near():
            next_p = p_idx + 1
            _start_suffix_dma(first_sp_base + next_p, next_p & 1)

        slot = p_idx & 1
        sp = first_sp_base + p_idx
        _wait_suffix_dma(sp, slot)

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
        scores = raw_scores * (k_scale_vec * sm_scale_log2)[None, :]
        bias_page = bias_vmem[:, pl.ds(p_idx * PAGE_SIZE, PAGE_SIZE)]  # (8, 128) f32
        scores = scores + bias_page

        sp_pos = sp * jnp.int32(PAGE_SIZE) + col_offsets
        if is_local:
            valid = (sp_pos >= min_near_sq) & (sp_pos <= sq_pos)
        else:
            valid = sp_pos <= sq_pos
        scores = jnp.where(valid[None, :], scores, jnp.float32(-1e30))

        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp2(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp2(scores - m_new), jnp.float32(0.0))
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        # Masked deferred V scale prevents NaN leakage from unused suffix slots
        p_scaled = jnp.where(valid[None, :], p_exp * v_scale_vec[None, :], jnp.float32(0.0))
        pv = jnp.dot(
            p_scaled.astype(jnp.bfloat16), v_page_bf16, preferred_element_type=jnp.float32
        )
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(start_p_idx, near_end, _near_body, state)

    safe_l = jnp.where(has_suffix, l_final, jnp.float32(1.0))
    out_suffix = jnp.where(has_suffix, acc_final / safe_l, jnp.float32(0.0))
    lse_suffix_col = jnp.where(
        has_suffix, m_final * jnp.float32(_LN2) + jnp.log(safe_l), jnp.float32(-jnp.inf)
    )
    lse_suffix = jnp.broadcast_to(lse_suffix_col, (8, HEAD_DIM))

    # Fused exact FlashDecoding LSE merge of Pass 1 (shared prefix) + Pass 2 (private suffix)
    out_prefix = out_prefix_ref[...]
    lse_prefix = lse_prefix_ref[...]
    has_prefix = lse_prefix > jnp.float32(-1e29)

    lse_p_safe = jnp.where(has_prefix, lse_prefix, lse_suffix)
    lse_s_safe = jnp.where(has_suffix, lse_suffix, lse_p_safe)
    m_merge = jnp.maximum(lse_p_safe, lse_s_safe)
    w_p = jnp.where(has_prefix, jnp.exp2((lse_p_safe - m_merge) * log2e_f32), jnp.float32(0.0))
    w_s = jnp.where(has_suffix, jnp.exp2((lse_s_safe - m_merge) * log2e_f32), jnp.float32(0.0))
    denom = w_p + w_s
    merged_out = (out_prefix * w_p + out_suffix * w_s) / denom
    merged_lse = m_merge + jnp.log(denom)
    return merged_out, merged_lse


def _private_suffix_merge_int8_sink_kernel(
    suffix_block_tables_smem,
    seq_lens_smem,
    prefix_len_smem,
    q_ref,
    r_ref,
    rel_proj_ref,
    out_prefix_ref,
    lse_prefix_ref,
    gate_ref,
    sinks_ref,
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_ref,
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
    is_local: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    merged_out, merged_lse = _private_suffix_merge_int8_body(
        b,
        kh,
        suffix_block_tables_smem,
        seq_lens_smem,
        prefix_len_smem,
        q_ref,
        r_ref,
        rel_proj_ref,
        out_prefix_ref,
        lse_prefix_ref,
        k_cache_hbm,
        k_scales_hbm,
        v_cache_hbm,
        v_scales_hbm,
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
        is_local=is_local,
    )
    gate_f32 = gate_ref[...].astype(jnp.float32)
    sink_f32 = sinks_ref[...]
    gated = merged_out * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(merged_lse - sink_f32)
    out_ref[...] = gated.astype(jnp.bfloat16)


def _private_suffix_merge_int8_nosink_kernel(
    suffix_block_tables_smem,
    seq_lens_smem,
    prefix_len_smem,
    q_ref,
    r_ref,
    rel_proj_ref,
    out_prefix_ref,
    lse_prefix_ref,
    k_cache_hbm,
    k_scales_hbm,
    v_cache_hbm,
    v_scales_hbm,
    out_ref,
    lse_ref,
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
    is_local: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    merged_out, merged_lse = _private_suffix_merge_int8_body(
        b,
        kh,
        suffix_block_tables_smem,
        seq_lens_smem,
        prefix_len_smem,
        q_ref,
        r_ref,
        rel_proj_ref,
        out_prefix_ref,
        lse_prefix_ref,
        k_cache_hbm,
        k_scales_hbm,
        v_cache_hbm,
        v_scales_hbm,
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
        is_local=is_local,
    )
    out_ref[...] = merged_out
    lse_ref[...] = merged_lse


def private_suffix_merge_int8_pallas(
    q: jax.Array,                    # (B, H_q, 128) bf16
    r: jax.Array,                    # (B, H_q, 16) bf16
    rel_proj: jax.Array,             # (16, 1024) raw OR (16, 1152)/(16, 2176) pre-prepared bf16
    k_cache_i8: jax.Array,           # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,             # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,           # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,             # (num_pages, H_kv, 128) f32
    suffix_block_tables: jax.Array,  # (B, max_suffix_pages) int32
    seq_lens: jax.Array,             # (B,) int32
    prefix_len: int | jax.Array,     # scalar int32 (>= 0)
    out_prefix: jax.Array,           # (B, H_q, 128) f32 (from Pass 1)
    lse_prefix: jax.Array,           # (B, H_q) f32 (from Pass 1, -inf if 0 prefix tokens)
    gate: jax.Array | None = None,   # (B, H_q, 128) bf16 (required when apply_sink=True)
    sinks: jax.Array | None = None,  # (B, H_q) f32 (required when apply_sink=True)
    *,
    is_local: bool = False,
    apply_sink: bool = True,
    scale: float | None = None,
):
    """Pass 2: Private-suffix INT8 paged decode + fused Pass-1 LSE merge + Inkling 2 gate_sink.

    Returns:
      - If `apply_sink=True`: final gated bf16 output `(B, H_q, 128)`.
      - If `apply_sink=False`: `(out_f32 (B, H_q, 128), lse_f32 (B, H_q))`.
    """
    b_sz, h_q, h_kv, gqa = _validate_shared_prefix_int8_inputs(
        q, r, k_cache_i8, k_scales, v_cache_i8, v_scales
    )

    rel_proj_rev = _prepare_suffix_rel_proj(rel_proj)
    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    pad_gqa = 8 - gqa

    def _pad_head(x: jax.Array) -> jax.Array:
        xg = x.reshape(b_sz, h_kv, gqa, x.shape[-1])
        if pad_gqa > 0:
            xg = jnp.pad(xg, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        return xg

    q_g = _pad_head(q.astype(jnp.bfloat16))
    r_g = _pad_head(r.astype(jnp.bfloat16))
    out_pre_g = _pad_head(out_prefix.astype(jnp.float32))
    lse_pre_g = jnp.broadcast_to(
        _pad_head(lse_prefix.astype(jnp.float32)[..., None]), (b_sz, h_kv, 8, HEAD_DIM)
    )

    sbt = suffix_block_tables.astype(jnp.int32)
    if sbt.shape[1] == 0:
        sbt = jnp.zeros((b_sz, 1), dtype=jnp.int32)
    prefix_len_arr = jnp.asarray(prefix_len, dtype=jnp.int32).reshape(1)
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
            raise ValueError("gate and sinks must be provided when apply_sink=True")
        gate_g = _pad_head(gate.astype(jnp.bfloat16))
        sinks_tile = jnp.broadcast_to(
            _pad_head(sinks.astype(jnp.float32)[..., None]), (b_sz, h_kv, 8, HEAD_DIM)
        )

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(b_sz, h_kv),
            in_specs=[
                pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((None, None, 8, D_REL), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((D_REL, REL_PROJ_ALIGNED_COLS), lambda b, kh, *_: (0, 0)),
                pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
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
                _private_suffix_merge_int8_sink_kernel,
                sm_scale=sm_scale,
                is_local=is_local,
            ),
            out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.bfloat16),
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
            ),
            name=f"inkling2_v5p_private_suffix_merge_int8_{'local' if is_local else 'global'}_sink",
        )(
            sbt,
            seq_lens.astype(jnp.int32),
            prefix_len_arr,
            q_g,
            r_g,
            rel_proj_rev,
            out_pre_g,
            lse_pre_g,
            gate_g,
            sinks_tile,
            k_cache_i8,
            k_scales_f32,
            v_cache_i8,
            v_scales_f32,
        )
        return out_pad[:, :, :gqa, :].reshape(b_sz, h_q, HEAD_DIM)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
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
        out_specs=[
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
        ],
        scratch_shapes=scratch_shapes,
    )
    out_pad, lse_pad = pl.pallas_call(
        functools.partial(
            _private_suffix_merge_int8_nosink_kernel,
            sm_scale=sm_scale,
            is_local=is_local,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name=f"inkling2_v5p_private_suffix_merge_int8_{'local' if is_local else 'global'}_lse",
    )(
        sbt,
        seq_lens.astype(jnp.int32),
        prefix_len_arr,
        q_g,
        r_g,
        rel_proj_rev,
        out_pre_g,
        lse_pre_g,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
    )
    out = out_pad[:, :, :gqa, :].reshape(b_sz, h_q, HEAD_DIM)
    lse = lse_pad[:, :, :gqa, 0].reshape(b_sz, h_q)
    return out, lse


def shared_prefix_paged_decode_int8_pallas(
    q: jax.Array,                    # (B, H_q, 128) bf16
    r: jax.Array,                    # (B, H_q, 16) bf16
    rel_proj: jax.Array,             # (16, 1024) raw OR (16, 2176) pre-prepared bf16
    k_cache_i8: jax.Array,           # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,             # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,           # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,             # (num_pages, H_kv, 128) f32
    prefix_block_table: jax.Array,   # (max_prefix_pages,) int32
    suffix_block_tables: jax.Array,  # (B, max_suffix_pages) int32
    seq_lens: jax.Array,             # (B,) int32
    prefix_len: int | jax.Array,     # scalar int32 (>= 0)
    gate: jax.Array | None = None,   # (B, H_q, 128) bf16
    sinks: jax.Array | None = None,  # (B, H_q) f32
    *,
    is_local: bool = False,
    apply_sink: bool = True,
    batch_tile: int = 16,
    scale: float | None = None,
):
    """Complete two-pass 291K shared-prefix + private-suffix INT8 paged decode on TPU v5p.

    Pass 1 (`shared_prefix_pages_int8_pallas`): loads every shared prefix INT8 page ONCE per
    batch tile (`BB=16` -> `128x128` MXU, `~31x` less KV HBM3 traffic vs ungrouped BF16!).
    Pass 2 (`private_suffix_merge_int8_pallas`): sweeps each request's private suffix INT8 pages
    with exact 9-page 1-roll relative bias and fuses FlashDecoding LSE merge + `gate_sink` in VMEM.
    """
    rel_proj_pre = _prepare_prefix_rel_proj(rel_proj)
    out_prefix, lse_prefix = shared_prefix_pages_int8_pallas(
        q,
        r,
        rel_proj_pre,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        prefix_block_table,
        seq_lens,
        prefix_len,
        is_local=is_local,
        batch_tile=batch_tile,
        scale=scale,
    )
    return private_suffix_merge_int8_pallas(
        q,
        r,
        rel_proj_pre[:, :REL_PROJ_ALIGNED_COLS],
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        suffix_block_tables,
        seq_lens,
        prefix_len,
        out_prefix,
        lse_prefix,
        gate,
        sinks,
        is_local=is_local,
        apply_sink=apply_sink,
        scale=scale,
    )


__all__ = [
    "private_suffix_merge_int8_pallas",
    "shared_prefix_paged_decode_int8_pallas",
    "shared_prefix_pages_int8_pallas",
]
