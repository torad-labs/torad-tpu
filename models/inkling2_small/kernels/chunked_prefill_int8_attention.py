"""Pallas TPU v5p kernel: 291K+ Chunked Paged INT8 Relative-Bias Prefill FlashAttention.

Built for Inkling 2 Small Claude Code sessions at 291,000+ context tokens on 4-chip
TPU v5p (v5p-8, TP=4: 12 Q / 2 KV heads, GQA=6, D=128, d_rel=16, rel_extent=1024,
page_size=128):

  1. Arbitrary-Alignment Chunked Paged Prefill (`rel_chunked_prefill_int8_pallas`):
     - Reads directly from the live symmetric per-token INT8 paged KV cache
       (`k_cache_i8, v_cache_i8: (num_pages, H_kv, 128, 128) int8`,
        `k_scales, v_scales: (num_pages, H_kv, 128) f32`) populated by
       `scatter_chunk_kv_pages_int8`.
     - Supports BOTH aligned (`q_starts[b] % 128 == 0`) AND arbitrary unaligned
       `q_starts[b]` (e.g. `0, 1, 73, 127, 300, 1024, 290_500`) as well as variable-length
       padded chunks (`q_lens (B,)`).
     - Supports `ring_pages` modulo wrap for the 40 local sliding-window layers so local
       KV cache stays O(1) memory (~87 MiB/chip across all 40 layers) even at 291K+ context.

  2. 6:1 GQA KV Reuse + Deferred Per-Token INT8 Scaling:
     - `grid = (B, H_kv, num_q_blocks)` with `BQ=128, BKV=128`, fully parallel across
       v5p's dual TensorCores (`H_kv=2`).
     - Each double-buffered async DMA (`2 x (128, 128)` int8 + `2 x (128,)` f32 scales)
       serves all 6 Q heads (`6x` GQA reuse x `1.94x` INT8 = `11.6x` less KV HBM3 traffic;
       inner-loop AI ~1,489 FLOPs/B >> 166 FLOPs/B v5p compute ridge).
     - Zero `(128, 128)` VPU dequant multiplies: bit-exact `int8 -> bf16` cast hoisted once
       per 6 Q heads, with deferred scaling `(Q @ K_i8^T) * (k_scale * sm_scale)[None, :]`
       and `jnp.where(valid, p_exp * v_scale[None, :], 0.0).astype(bf16) @ V_i8`.
     - Masking `valid` BEFORE `v_scale` multiply guarantees NaN-poisoned unused cache slots
       can never leak into outputs.

  3. Two-Phase Near/Far Sweep + Unaligned Zero-Gather 10-Page Barrel-Roll Relative Bias:
     - Phase 1 (`is_local=False` global layers only): pages `[0 .. near_start_page - 1]`
       run 100% unmasked, zero-bias double-buffered INT8 MXU FlashAttention.
     - Phase 2 (at most 10 near pages `[near_start_page .. actual_last_kv_page]`):
       Every alignment `rem = q_abs_0 % 128 in 0..127` places `offset = q_abs_0 -
       (bias_last_page - 9) * 128` strictly in `[1025, 1152]`. Using pinned
       `rel_proj_prefill (16, 1280)` (`[128 zeros | rel_proj[:, ::-1] | 128 zeros]`),
       a single 4-roll barrel-roll shear (1 dynamic roll by `(offset + 129 + 8*g) mod 1280`
       + 3 static rolls by 4, 2, 1) populates `bias_vmem (gqa, 128, 1280)` ONCE per Q block
       with zero gathers and exact 0.0 everywhere outside `0 <= dist < 1024`.
     - Fuses Inkling 2 post-softmax gated attention sink (`out * sigmoid(gate) *
       sigmoid(lse - sink)`) directly in the VMEM epilogue.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.ref.chunked_prefill_int8_attention import (
    CHUNKED_BIAS_COLS,
    CHUNKED_NEAR_PAGES,
    PAGE_SIZE,
    PREFILL_BKV,
    PREFILL_BQ,
    PREFILL_REL_PROJ_COLS,
    min_swa_ring_pages,
    prepare_rel_proj_prefill,
    quantize_kv_int8,
    scatter_chunk_kv_pages_int8,
)
from models.inkling2_small.spec import D_REL, HEAD_DIM, REL_EXTENT

LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def _resolve_rel_proj_prefill(rel_proj: jax.Array) -> jax.Array:
    """Accept raw `(16, 1024)` or pre-prepared `(16, 1280)` rel_proj and return `(16, 1280)` bf16."""
    if rel_proj.shape == (D_REL, PREFILL_REL_PROJ_COLS):
        return rel_proj.astype(jnp.bfloat16)
    if rel_proj.shape == (D_REL, REL_EXTENT):
        return prepare_rel_proj_prefill(rel_proj)
    raise ValueError(
        f"Expected rel_proj shape {(D_REL, REL_EXTENT)} or {(D_REL, PREFILL_REL_PROJ_COLS)}, "
        f"got {rel_proj.shape}"
    )


def _rel_chunked_prefill_int8_kernel(
    # SMEM scalar prefetch (4)
    block_tables_smem,  # (B, max_pages) int32
    q_starts_smem,      # (B,) int32
    q_lens_smem,        # (B,) int32
    sinks_smem,         # (B, H_kv, gqa) f32
    # VMEM BlockSpec inputs
    q_ref,              # (gqa, 128, 128) bf16
    r_ref,              # (gqa, 128, 16) bf16
    rel_proj_ref,       # (16, 1280) bf16  ([128 zeros | rel_proj[:, ::-1] | 128 zeros])
    gate_ref,           # (gqa, 128, 128) bf16
    # HBM INT8 paged KV caches + per-token FP32 scales
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    # VMEM BlockSpec output
    out_ref,            # (gqa, 128, 128) bf16
    # Scratch VMEM buffers + DMA semaphores
    k_vmem,             # (2, 128, 128) int8
    v_vmem,             # (2, 128, 128) int8
    ks_vmem,            # (2, 128) f32
    vs_vmem,            # (2, 128) f32
    bias_vmem,          # (gqa, 128, 1280) f32
    m_vmem,             # (gqa, 128, 128) f32
    l_vmem,             # (gqa, 128, 128) f32
    acc_vmem,           # (gqa, 128, 128) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    ks_sems,            # DMA semaphore (2,)
    vs_sems,            # DMA semaphore (2,)
    *,
    gqa: int,
    sm_scale: float,
    is_local: bool,
    ring_pages: int | None,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    q_blk = pl.program_id(2)

    q_start = q_starts_smem[b]
    q_len = q_lens_smem[b]
    q_blk_start_rel = q_blk * jnp.int32(PREFILL_BQ)
    block_has_valid_q = q_blk_start_rel < q_len

    q_abs_0 = q_start + q_blk_start_rel
    q_abs_end = q_abs_0 + jnp.int32(PREFILL_BQ - 1)
    kv_valid_end = q_start + q_len
    q_valid_end = jnp.maximum(jnp.int32(0), jnp.minimum(q_abs_end, kv_valid_end - jnp.int32(1)))

    # 10-page relative-bias frame [bias_first_base .. bias_last_page] (width 1280 cols).
    # For EVERY alignment rem = q_abs_0 % 128 in 0..127:
    #   - rem == 0:       bias_last_page = q0,     offset = 1152
    #   - rem in 1..127:  bias_last_page = q0 + 1, offset = 1024 + rem in [1025, 1151]
    # Hence offset is ALWAYS in [1025, 1152], and every valid dist in [0, 1023] for all
    # 128 query rows lands inside columns [0..1279] with exact 0.0 outside [0, 1023].
    bias_last_page = q_abs_end >> 7
    bias_first_base = bias_last_page - jnp.int32(CHUNKED_NEAR_PAGES - 1)
    offset = q_abs_0 - bias_first_base * jnp.int32(PAGE_SIZE)

    # First page containing any kv_pos >= max(0, q_abs_0 - 1023); guaranteed >= bias_first_base.
    near_min_pos = jnp.maximum(jnp.int32(0), q_abs_0 - jnp.int32(REL_EXTENT - 1))
    near_start_page = near_min_pos >> 7
    # Last page actually holding valid KV tokens for this Q block; guaranteed <= bias_last_page.
    actual_last_kv_page = q_valid_end >> 7

    # -----------------------------------------------------------------------
    # Step 1: Pre-shear relative bias ONCE per Q block into bias_vmem (gqa, 128, 1280)
    # Row i = 8*g + r needs circular right-shift S(i) = (offset + i - 1151) mod 1280:
    #   - 1 dynamic roll: (offset + 129 + 8*g) mod 1280 (raw in [1154, 1401])
    #   - 3 static barrel-roll stages for low 3 bits r in 0..7 (shifts +4, +2, +1)
    # -----------------------------------------------------------------------
    p_all = rel_proj_ref[...]  # (16, 1280) bf16
    sub_r = jnp.arange(8, dtype=jnp.int32)[:, None]  # (8, 1)
    offset_plus_129 = offset + jnp.int32(129)
    log2e_f32 = jnp.float32(LOG2E)
    sm_scale_log2 = float(sm_scale * LOG2E)

    def _preshear_head(h_idx, _):
        @pl.when(block_has_valid_q)
        def _do_preshear():
            def _preshear_group(g, __):
                r_g = r_ref[h_idx, pl.ds(g * 8, 8), :]  # (8, 16) bf16
                rb = jnp.dot(r_g, p_all, preferred_element_type=jnp.float32)  # (8, 1280) f32
                raw_shift = offset_plus_129 + g * jnp.int32(8)
                shift_g = jnp.where(
                    raw_shift >= jnp.int32(PREFILL_REL_PROJ_COLS),
                    raw_shift - jnp.int32(PREFILL_REL_PROJ_COLS),
                    raw_shift,
                )
                x = pltpu.roll(rb, shift=shift_g, axis=1)
                for bit in (4, 2, 1):
                    rolled = pltpu.roll(x, shift=bit, axis=1)
                    x = jnp.where((sub_r & bit) != 0, rolled, x)
                bias_vmem[h_idx, pl.ds(g * 8, 8), :] = x * log2e_f32

            jax.lax.fori_loop(0, PREFILL_BQ // 8, _preshear_group, None)

        # Initialize online softmax accumulators unconditionally (clean zero state for padded blocks)
        m_vmem[h_idx] = jnp.full((PREFILL_BQ, PREFILL_BKV), -1e30, dtype=jnp.float32)
        l_vmem[h_idx] = jnp.zeros((PREFILL_BQ, PREFILL_BKV), dtype=jnp.float32)
        acc_vmem[h_idx] = jnp.zeros((PREFILL_BQ, HEAD_DIM), dtype=jnp.float32)

    jax.lax.fori_loop(0, gqa, _preshear_head, None)

    def _phys_page_for(k_page):
        if ring_pages is not None:
            if (ring_pages & (ring_pages - 1)) == 0:
                table_page = k_page & jnp.int32(ring_pages - 1)
            else:
                table_page = k_page % jnp.int32(ring_pages)
        else:
            table_page = k_page
        return block_tables_smem[b, table_page]

    def _start_kv_dma(k_page):
        phys_page = _phys_page_for(k_page)
        slot = k_page & 1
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

    def _wait_kv_dma(k_page):
        phys_page = _phys_page_for(k_page)
        slot = k_page & 1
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

    # -----------------------------------------------------------------------
    # Step 2 (Global layers only): Phase 1 far KV pages [0, near_start_page)
    # 100% unmasked, zero relative bias, double-buffered INT8 MXU FlashAttention
    # -----------------------------------------------------------------------
    if not is_local:
        far_end = jnp.where(block_has_valid_q, near_start_page, jnp.int32(0))

        @pl.when(far_end > 0)
        def _start_first_far():
            _start_kv_dma(jnp.int32(0))

        def _far_kv_body(k_page, _):
            @pl.when(k_page + 1 < far_end)
            def _prefetch_next_far():
                _start_kv_dma(k_page + 1)

            _wait_kv_dma(k_page)
            slot = k_page & 1
            # Hoist bit-exact int8 -> bf16 cast and scales ONCE across all 6 Q heads
            k_page_bf16 = k_vmem[slot].astype(jnp.bfloat16)             # (128, 128) bf16
            v_page_bf16 = v_vmem[slot].astype(jnp.bfloat16)             # (128, 128) bf16
            k_scale_scaled = (ks_vmem[slot] * sm_scale_log2)[None, :]   # (1, 128) f32
            v_scale_row = vs_vmem[slot][None, :]                        # (1, 128) f32

            def _far_head_body(h_idx, __):
                q_h = q_ref[h_idx]
                raw_scores = jax.lax.dot_general(
                    q_h,
                    k_page_bf16,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                scores = raw_scores * k_scale_scaled
                m_prev = m_vmem[h_idx]
                m_block = jnp.max(scores, axis=-1, keepdims=True)
                m_new = jnp.maximum(m_prev, m_block)
                alpha = jnp.exp2(m_prev - m_new)
                p_exp = jnp.exp2(scores - m_new)
                l_new = l_vmem[h_idx] * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)
                p_scaled = p_exp * v_scale_row
                pv = jnp.dot(
                    p_scaled.astype(jnp.bfloat16), v_page_bf16, preferred_element_type=jnp.float32
                )
                acc_vmem[h_idx] = acc_vmem[h_idx] * alpha + pv
                m_vmem[h_idx] = m_new
                l_vmem[h_idx] = l_new

            jax.lax.fori_loop(0, gqa, _far_head_body, None)

        jax.lax.fori_loop(jnp.int32(0), far_end, _far_kv_body, None)

    # -----------------------------------------------------------------------
    # Step 3: Phase 2 near KV pages [near_start_page, actual_last_kv_page] (<= 10 pages)
    # Zero-gather VMEM bias read + deferred INT8 scaling + causal/SWA masking
    # -----------------------------------------------------------------------
    row_minus_col = (
        jnp.arange(PREFILL_BQ, dtype=jnp.int32)[:, None]
        - jnp.arange(PREFILL_BKV, dtype=jnp.int32)[None, :]
    )  # (128, 128) int32
    col_offsets = jnp.arange(PREFILL_BKV, dtype=jnp.int32)  # (128,) int32

    p2_start = jnp.where(block_has_valid_q, near_start_page, jnp.int32(0))
    p2_end = jnp.where(block_has_valid_q, actual_last_kv_page + jnp.int32(1), jnp.int32(0))

    @pl.when(block_has_valid_q)
    def _start_first_near():
        _start_kv_dma(p2_start)

    def _near_kv_body(k_page, _):
        @pl.when(k_page + 1 < p2_end)
        def _prefetch_next_near():
            _start_kv_dma(k_page + 1)

        _wait_kv_dma(k_page)
        slot = k_page & 1
        k_page_bf16 = k_vmem[slot].astype(jnp.bfloat16)             # (128, 128) bf16
        v_page_bf16 = v_vmem[slot].astype(jnp.bfloat16)             # (128, 128) bf16
        k_scale_scaled = (ks_vmem[slot] * sm_scale_log2)[None, :]   # (1, 128) f32
        v_scale_row = vs_vmem[slot][None, :]                        # (1, 128) f32

        page_start_pos = k_page * jnp.int32(PAGE_SIZE)
        dist = (q_abs_0 - page_start_pos) + row_minus_col
        kv_in_bounds = (page_start_pos + col_offsets) < kv_valid_end
        if is_local:
            valid = (dist >= 0) & (dist < REL_EXTENT) & kv_in_bounds[None, :]
        else:
            valid = (dist >= 0) & kv_in_bounds[None, :]

        bias_col = (k_page - bias_first_base) * jnp.int32(PAGE_SIZE)

        def _near_head_body(h_idx, __):
            q_h = q_ref[h_idx]
            raw_scores = jax.lax.dot_general(
                q_h,
                k_page_bf16,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            scores = raw_scores * k_scale_scaled
            bias_tile = bias_vmem[h_idx, :, pl.ds(bias_col, PREFILL_BKV)]
            scores = jnp.where(valid, scores + bias_tile, jnp.float32(-1e30))

            m_prev = m_vmem[h_idx]
            m_block = jnp.max(scores, axis=-1, keepdims=True)
            m_new = jnp.maximum(m_prev, m_block)
            alpha = jnp.exp2(m_prev - m_new)
            p_exp = jnp.where(valid, jnp.exp2(scores - m_new), jnp.float32(0.0))
            l_new = l_vmem[h_idx] * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

            # Mask valid BEFORE v_scale multiply so NaN-poisoned unused slots never leak
            p_scaled = jnp.where(valid, p_exp * v_scale_row, jnp.float32(0.0))
            pv = jnp.dot(
                p_scaled.astype(jnp.bfloat16), v_page_bf16, preferred_element_type=jnp.float32
            )
            acc_vmem[h_idx] = acc_vmem[h_idx] * alpha + pv
            m_vmem[h_idx] = m_new
            l_vmem[h_idx] = l_new

        jax.lax.fori_loop(0, gqa, _near_head_body, None)

    jax.lax.fori_loop(p2_start, p2_end, _near_kv_body, None)

    # -----------------------------------------------------------------------
    # Step 4: Fused Gate Sink Epilogue: out = (acc / l) * sigmoid(gate) * sigmoid(lse - sink)
    # Padded query rows (>= q_len) emit exact 0.0 bf16.
    # -----------------------------------------------------------------------
    q_row_valid = (q_blk_start_rel + jnp.arange(PREFILL_BQ, dtype=jnp.int32)[:, None]) < q_len

    def _epilogue_head(h_idx, _):
        l_h = l_vmem[h_idx]
        safe_l = jnp.where(q_row_valid, l_h, jnp.float32(1.0))
        out_f32 = jnp.where(q_row_valid, acc_vmem[h_idx] / safe_l, jnp.float32(0.0))
        lse_tile = jnp.where(
            q_row_valid, m_vmem[h_idx] * jnp.float32(_LN2) + jnp.log(safe_l), jnp.float32(0.0)
        )
        gate_f32 = gate_ref[h_idx].astype(jnp.float32)
        sink_val = sinks_smem[b, kh, h_idx]
        gated = out_f32 * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(lse_tile - sink_val)
        out_ref[h_idx] = jnp.where(q_row_valid, gated, jnp.float32(0.0)).astype(jnp.bfloat16)

    jax.lax.fori_loop(0, gqa, _epilogue_head, None)


def rel_chunked_prefill_int8_pallas(
    q: jax.Array,               # (B, H_q, T_q, 128) bf16
    r: jax.Array,               # (B, H_q, T_q, 16) bf16
    rel_proj: jax.Array,        # (16, 1024) raw OR (16, 1280) pre-prepared bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    q_starts: jax.Array,        # (B,) int32
    gate: jax.Array,            # (B, H_q, T_q, 128) bf16
    sinks: jax.Array,           # (B, H_q) f32 or bf16
    *,
    q_lens: jax.Array | None = None,  # optional (B,) int32 (defaults to T_q)
    is_local: bool = True,
    ring_pages: int | None = None,
    scale: float | None = None,
) -> jax.Array:
    """Pallas TPU v5p chunked paged INT8 relative-bias prefill FlashAttention + fused gate_sink.

    Handles arbitrary chunk lengths `T_q` via automatic multiple-of-128 wrapper padding,
    arbitrary unaligned `q_starts[b]` (`0, 1, 73, 127, 300, 1024, 290_500, ...`),
    variable-length chunks via `q_lens`, and SWA ring-buffer wrap via `ring_pages`.
    """
    if q.ndim != 4:
        raise ValueError(f"Expected 4D q (B, H_q, T_q, 128), got {q.shape}")
    b_sz, h_q, t_q, d = q.shape
    if d != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
    if r.shape != (b_sz, h_q, t_q, D_REL):
        raise ValueError(f"Expected r shape {(b_sz, h_q, t_q, D_REL)}, got {r.shape}")
    if gate.shape != (b_sz, h_q, t_q, d):
        raise ValueError(f"Expected gate shape {(b_sz, h_q, t_q, d)}, got {gate.shape}")
    if sinks.shape != (b_sz, h_q):
        raise ValueError(f"Expected sinks shape {(b_sz, h_q)}, got {sinks.shape}")

    if k_cache_i8.ndim != 4 or v_cache_i8.shape != k_cache_i8.shape:
        raise ValueError(
            f"Expected matching 4D INT8 KV caches, got k={k_cache_i8.shape}, v={v_cache_i8.shape}"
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
    expected_scales = (num_pages, h_kv, PAGE_SIZE)
    if k_scales.shape != expected_scales or v_scales.shape != expected_scales:
        raise ValueError(
            f"Expected scale shape {expected_scales}, "
            f"got k_scales={k_scales.shape}, v_scales={v_scales.shape}"
        )
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables shape ({b_sz}, max_pages), got {block_tables.shape}"
        )
    if q_starts.shape != (b_sz,):
        raise ValueError(f"Expected q_starts shape ({b_sz},), got {q_starts.shape}")
    if q_lens is not None and q_lens.shape != (b_sz,):
        raise ValueError(f"Expected q_lens shape ({b_sz},), got {q_lens.shape}")

    if ring_pages is not None:
        if not is_local:
            raise ValueError("ring_pages modulo wrap is only valid for local SWA layers (is_local=True)")
        if ring_pages < CHUNKED_NEAR_PAGES or ring_pages > block_tables.shape[1]:
            raise ValueError(
                f"ring_pages={ring_pages} must be in "
                f"[{CHUNKED_NEAR_PAGES}, max_pages={block_tables.shape[1]}]"
            )

    rel_proj_prefill = _resolve_rel_proj_prefill(rel_proj)
    if t_q == 0:
        return jnp.zeros((b_sz, h_q, 0, d), dtype=jnp.bfloat16)

    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    pad_t = (-t_q) % PREFILL_BQ
    t_pad = t_q + pad_t
    num_q_blocks = t_pad // PREFILL_BQ

    if pad_t > 0:
        q = jnp.pad(q, ((0, 0), (0, 0), (0, pad_t), (0, 0)))
        r = jnp.pad(r, ((0, 0), (0, 0), (0, pad_t), (0, 0)))
        gate = jnp.pad(gate, ((0, 0), (0, 0), (0, pad_t), (0, 0)))

    q_g = q.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, t_pad, d)
    r_g = r.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, t_pad, D_REL)
    gate_g = gate.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, t_pad, d)
    sinks_g = sinks.astype(jnp.float32).reshape(b_sz, h_kv, gqa)
    block_tables_i32 = block_tables.astype(jnp.int32)
    q_starts_i32 = q_starts.astype(jnp.int32)
    if q_lens is None:
        q_lens_i32 = jnp.full((b_sz,), t_q, dtype=jnp.int32)
    else:
        q_lens_i32 = jnp.minimum(q_lens.astype(jnp.int32), jnp.int32(t_q))
    k_scales_f32 = k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales.astype(jnp.float32)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4,
        grid=(b_sz, h_kv, num_q_blocks),
        in_specs=[
            pl.BlockSpec((None, None, gqa, PREFILL_BQ, d), lambda b, kh, qb, *_: (b, kh, 0, qb, 0)),
            pl.BlockSpec(
                (None, None, gqa, PREFILL_BQ, D_REL), lambda b, kh, qb, *_: (b, kh, 0, qb, 0)
            ),
            pl.BlockSpec((D_REL, PREFILL_REL_PROJ_COLS), lambda b, kh, qb, *_: (0, 0)),
            pl.BlockSpec((None, None, gqa, PREFILL_BQ, d), lambda b, kh, qb, *_: (b, kh, 0, qb, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(
            (None, None, gqa, PREFILL_BQ, d), lambda b, kh, qb, *_: (b, kh, 0, qb, 0)
        ),
        scratch_shapes=[
            pltpu.VMEM((2, PREFILL_BKV, d), jnp.int8),
            pltpu.VMEM((2, PREFILL_BKV, d), jnp.int8),
            pltpu.VMEM((2, PREFILL_BKV), jnp.float32),
            pltpu.VMEM((2, PREFILL_BKV), jnp.float32),
            pltpu.VMEM((gqa, PREFILL_BQ, CHUNKED_BIAS_COLS), jnp.float32),
            pltpu.VMEM((gqa, PREFILL_BQ, PREFILL_BKV), jnp.float32),
            pltpu.VMEM((gqa, PREFILL_BQ, PREFILL_BKV), jnp.float32),
            pltpu.VMEM((gqa, PREFILL_BQ, d), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )

    kernel_fn = functools.partial(
        _rel_chunked_prefill_int8_kernel,
        gqa=gqa,
        sm_scale=sm_scale,
        is_local=is_local,
        ring_pages=ring_pages,
    )

    layer_tag = "local" if is_local else "global"
    ring_tag = f"_ring{ring_pages}" if ring_pages is not None else ""
    out_g = pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, gqa, t_pad, d), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        ),
        name=f"inkling2_v5p_chunked_prefill_int8_{layer_tag}{ring_tag}",
    )(
        block_tables_i32,
        q_starts_i32,
        q_lens_i32,
        sinks_g,
        q_g,
        r_g,
        rel_proj_prefill,
        gate_g,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
    )

    out = out_g.reshape(b_sz, h_q, t_pad, d)
    if pad_t > 0:
        out = out[:, :, :t_q, :]
    return out


__all__ = [
    "CHUNKED_BIAS_COLS",
    "CHUNKED_NEAR_PAGES",
    "PAGE_SIZE",
    "PREFILL_BKV",
    "PREFILL_BQ",
    "PREFILL_REL_PROJ_COLS",
    "min_swa_ring_pages",
    "prepare_rel_proj_prefill",
    "quantize_kv_int8",
    "rel_chunked_prefill_int8_pallas",
    "scatter_chunk_kv_pages_int8",
]
