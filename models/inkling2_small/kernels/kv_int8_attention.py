"""Pallas TPU v5p kernels: 8-Bit Quantized Paged KV Cache Decode Attention.

Ports Q8_0-inspired 8-bit KV cache decode attention natively to TPU v5p (TP=4:
12 Q / 2 KV heads, GQA=6, D=128, d_rel=16, rel_extent=1024, page_size=128):

  1. TPU v5p-Native Symmetric INT8 Paged KV Layout:
       - `k_cache_i8`, `v_cache_i8`: `(num_pages, H_kv, 128, 128)` `int8`
         Exact TPU v5p 8-bit tile layout `T(32, 128)(4, 1)` = 16 KiB/page (half BF16).
       - `k_scales`, `v_scales`: `(num_pages, H_kv, 128)` `float32`
         Exact `T(H_kv, 128)` HBM tiling (zero padding, 512 B/page = 3.125% overhead).
       - Total HBM3 KV bytes/token/KV-head (K+V): 264 B vs 512 B BF16 -> `1.939x`
         (~1.94x) decode speedup and ~1.94x effective KV capacity on 4-chip `v5p-8`
         (~90.6 GiB -> ~175.8 GiB BF16-equivalent KV across 4 chips).

  2. Deferred Per-Token Scaling (Zero `(128, 128)` Dequant Multiplies!):
       - Every `int8` value in `[-127, 127]` casts BIT-EXACTLY to `bfloat16` (7-bit
         mantissa). Rather than multiplying `(128, 128)` K and V tiles by scales in VPU:
           * `Q @ (diag(k_scale) @ K_i8)^T = (Q @ K_i8^T) * (k_scale * sm_scale)[None, :]`
           * `P @ (diag(v_scale) @ V_i8)   = (P * v_scale[None, :]) @ V_i8`
       - Both scale multiplies act on tiny `(8, 128)` lane-aligned VREG tiles (one
         elementwise VPU op each), avoiding all `(128, 128)` VPU dequant traffic while
         keeping `k_scale` in full FP32!
       - Invalid/uninitialized page slots have their `v_scale` masked to `0.0` via
         `jnp.where(valid[None, :], ...)` before `p_scaled @ V_i8` so garbage scales in
         unwritten slots can never propagate NaN.

  3. Why Symmetric INT8 Beats FP8 (`float8_e4m3fn`) on TPU v5p:
       - `v5p` has no FP8 MXU (`peak_fp8_tflops=None`), so both INT8 and FP8 cast to
         BF16 on VPU before MXU dot. While `jnp.float8_e4m3fn` also compiles on `v5p`,
         symmetric INT8 provides 7-bit vs 3-bit mantissa precision (+12 dB higher SNR:
         ~43.8 dB vs ~31.8 dB), bit-exact `int8 -> bf16` conversion, and smaller
         generated Mosaic code for only 3.1% scale overhead.

  4. Complete Local + Far + Global Fused Coverage:
       - `rel_paged_near_decode_int8_pallas`: double-buffered INT8 near window (1024),
         pinned 36 KiB `rel_proj_rev_pad`, 1-roll zero-gather relative bias, 6:1 GQA
         reuse, dual mode `apply_sink=True` (local fused gate_sink) and `apply_sink=False`
         (global near returning `(out_near_f32, lse_near_f32)`).
       - `far_paged_decode_int8_pallas`: double-buffered INT8 far pages (`dist >= 1024`)
         with zero-DMA fast path for `seq_len <= 1024`, supporting both standalone
         `(out_far_f32, lse_far_f32)` and fused VMEM FlashDecoding LSE merge + gate_sink.
       - `global_paged_decode_int8_pallas`: two-kernel global decode wiring near + fused
         far merge with zero extra merge kernel launch.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.ref.rel_paged_attention import (
    NUM_NEAR_PAGES,
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.spec import D_REL, HEAD_DIM, REL_EXTENT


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


# ===========================================================================
# 1. Near-Window (1024) Relative-Bias INT8 Paged Decode Attention
# ===========================================================================
def _rel_paged_near_decode_int8_sweep(
    b,
    kh,
    block_tables_smem,  # (B, max_pages) int32
    seq_lens_smem,      # (B,) int32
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
    *,
    sm_scale: float,
):
    """Double-buffered async INT8 sweep over the near window (`dist < 1024`)."""
    seq_len = seq_lens_smem[b]
    q_pos = seq_len - 1
    q_page = q_pos >> 7          # q_pos // 128
    q_off = q_pos & 127          # q_pos % 128
    window_start = jnp.maximum(0, q_pos - (REL_EXTENT - 1))
    first_page_base = q_page - (NUM_NEAR_PAGES - 1)  # q_page - 8

    # ONE MXU dot + ONE roll aligns relative biases for all 9 near pages into VMEM
    bias_rev = jnp.dot(r_tile, proj_tile, preferred_element_type=jnp.float32)  # (8, 1152) f32
    bias_vmem[...] = pltpu.roll(bias_rev, shift=q_off + 1, axis=1)             # (8, 1152) f32

    start_p_idx = jnp.maximum(0, -first_page_base)

    def _start_kv_dma(p_idx):
        logical_page = jnp.maximum(0, first_page_base + p_idx)
        phys_page = block_tables_smem[b, logical_page]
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
        phys_page = block_tables_smem[b, logical_page]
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

        # Exact int8 -> bf16 cast (zero (128, 128) dequant scale multiplies!)
        k_page_bf16 = k_vmem[slot].astype(jnp.bfloat16)  # (128, 128) bf16
        v_page_bf16 = v_vmem[slot].astype(jnp.bfloat16)  # (128, 128) bf16
        k_scale_vec = ks_vmem[slot]                      # (128,) f32
        v_scale_vec = vs_vmem[slot]                      # (128,) f32

        # Deferred K scale on (8, 128) scores + zero-gather aligned relative bias slice
        raw_scores = jax.lax.dot_general(
            q_tile,
            k_page_bf16,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        scores = raw_scores * (k_scale_vec * sm_scale)[None, :]
        bias_page = bias_vmem[:, pl.ds(p_idx * PAGE_SIZE, PAGE_SIZE)]  # (8, 128) f32
        scores = scores + bias_page

        # Exact window + causal mask
        page_start_pos = (first_page_base + p_idx) * PAGE_SIZE
        kv_pos = page_start_pos + col_offsets  # (128,) int32
        valid = (kv_pos >= window_start) & (kv_pos <= q_pos)
        scores = jnp.where(valid[None, :], scores, -1e30)

        # Online FlashAttention softmax update (FP32)
        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp(scores - m_new), 0.0)
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        # Deferred V scale on (8, 128) probs (masked so invalid slots never leak NaN)
        p_scaled = jnp.where(valid[None, :], p_exp * v_scale_vec[None, :], 0.0)
        pv = jnp.dot(
            p_scaled.astype(jnp.bfloat16), v_page_bf16, preferred_element_type=jnp.float32
        )
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(
        start_p_idx, NUM_NEAR_PAGES, page_body, (init_m, init_l, init_acc)
    )

    out_f32 = acc_final / l_final        # (8, 128) f32
    lse_col = m_final + jnp.log(l_final) # (8, 1) f32
    return out_f32, lse_col


def _rel_paged_near_decode_int8_sink_kernel(
    # SMEM scalar prefetch
    block_tables_smem,  # (B, max_pages) int32
    seq_lens_smem,      # (B,) int32
    # VMEM BlockSpec inputs
    q_ref,              # (8, 128) bf16
    r_ref,              # (8, 16) bf16
    rel_proj_ref,       # (16, 1152) bf16
    gate_ref,           # (8, 128) bf16
    sinks_ref,          # (8, 128) f32
    # HBM INT8 paged KV caches + per-token FP32 scales
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    # VMEM BlockSpec output (fused gated bf16 only — no unused LSE output!)
    out_ref,            # (8, 128) bf16
    # Scratch VMEM double buffers + bias + DMA semaphores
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
    out_f32, lse_col = _rel_paged_near_decode_int8_sweep(
        b,
        kh,
        block_tables_smem,
        seq_lens_smem,
        q_ref[...],
        r_ref[...],
        rel_proj_ref[...],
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
    )
    lse_tile = jnp.broadcast_to(lse_col, (8, HEAD_DIM))
    gate_f32 = gate_ref[...].astype(jnp.float32)
    sink_f32 = sinks_ref[...]
    gated = out_f32 * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(lse_tile - sink_f32)
    out_ref[...] = gated.astype(jnp.bfloat16)


def _rel_paged_near_decode_int8_lse_kernel(
    # SMEM scalar prefetch
    block_tables_smem,  # (B, max_pages) int32
    seq_lens_smem,      # (B,) int32
    # VMEM BlockSpec inputs
    q_ref,              # (8, 128) bf16
    r_ref,              # (8, 16) bf16
    rel_proj_ref,       # (16, 1152) bf16
    # HBM INT8 paged KV caches + per-token FP32 scales
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    # VMEM BlockSpec outputs
    out_ref,            # (8, 128) f32
    lse_ref,            # (8, 128) f32 (broadcast per-head LSE)
    # Scratch VMEM double buffers + bias + DMA semaphores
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
    out_f32, lse_col = _rel_paged_near_decode_int8_sweep(
        b,
        kh,
        block_tables_smem,
        seq_lens_smem,
        q_ref[...],
        r_ref[...],
        rel_proj_ref[...],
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
    )
    out_ref[...] = out_f32
    lse_ref[...] = jnp.broadcast_to(lse_col, (8, HEAD_DIM))


def rel_paged_near_decode_int8_pallas(
    q: jax.Array,                     # (B, H_q, 128) bf16
    r: jax.Array,                     # (B, H_q, 16) bf16
    rel_proj: jax.Array,              # (16, 1152) pre-prepared OR (16, 1024) raw bf16
    k_cache_i8: jax.Array,            # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,              # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,            # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,              # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,          # (B, max_pages) int32
    seq_lens: jax.Array,              # (B,) int32
    gate: jax.Array | None = None,    # (B, H_q, 128) bf16 (required if apply_sink=True)
    sinks: jax.Array | None = None,   # (B, H_q) f32 (required if apply_sink=True)
    *,
    apply_sink: bool = True,
    scale: float | None = None,
):
    """Fused Pallas TPU v5p INT8 relative-bias paged decode over near window (1024).

    Returns:
      - If `apply_sink=True` (40 sliding-window layers): gated bf16 `(B, H_q, 128)`.
      - If `apply_sink=False` (8 global layers): `(out_near_f32 (B, H_q, 128), lse_near_f32 (B, H_q))`.
    """
    b_sz, h_q, h_kv, gqa = _validate_int8_kv_cache(
        q, k_cache_i8, k_scales, v_cache_i8, v_scales
    )
    if r.shape[-1] != D_REL:
        raise ValueError(f"Expected d_rel={D_REL}, got {r.shape[-1]}")
    rel_proj_rev_pad = _resolve_rel_proj_rev_pad(rel_proj)

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    pad_gqa = 8 - gqa

    q_g = q.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, HEAD_DIM)
    r_g = r.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, D_REL)
    if pad_gqa > 0:
        q_g = jnp.pad(q_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        r_g = jnp.pad(r_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))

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
        gate_g = gate.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, HEAD_DIM)
        sinks_g = sinks.astype(jnp.float32).reshape(b_sz, h_kv, gqa, 1)
        if pad_gqa > 0:
            gate_g = jnp.pad(gate_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
            sinks_g = jnp.pad(sinks_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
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
            functools.partial(_rel_paged_near_decode_int8_sink_kernel, sm_scale=sm_scale),
            out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.bfloat16),
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
            ),
            name="inkling2_v5p_rel_paged_near_decode_int8_sink",
        )(
            block_tables,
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

    # Global near branch (apply_sink=False): emit (out_near_f32, lse_near_f32)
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
        functools.partial(_rel_paged_near_decode_int8_lse_kernel, sm_scale=sm_scale),
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name="inkling2_v5p_rel_paged_near_decode_int8_lse",
    )(
        block_tables,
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


# ===========================================================================
# 2. Far-Context (`dist >= 1024`) INT8 Paged Decode + Fused Global Merge
# ===========================================================================
def _far_paged_decode_int8_sweep(
    b,
    kh,
    block_tables_smem,  # (B, max_pages) int32
    seq_lens_smem,      # (B,) int32
    q_tile,             # (8, 128) bf16
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    k_vmem,             # (2, 128, 128) int8
    v_vmem,             # (2, 128, 128) int8
    ks_vmem,            # (2, 128) f32
    vs_vmem,            # (2, 128) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    ks_sems,            # DMA semaphore (2,)
    vs_sems,            # DMA semaphore (2,)
    *,
    sm_scale: float,
):
    """Double-buffered async INT8 sweep over all far pages (`kv_pos <= seq_len - 1 - 1024`)."""
    seq_len = seq_lens_smem[b]
    far_limit = seq_len - 1 - REL_EXTENT
    num_far_tokens = jnp.maximum(0, seq_len - REL_EXTENT)
    num_far_pages = (num_far_tokens + PAGE_SIZE - 1) >> 7
    has_far = num_far_pages > 0

    def _start_kv_dma(p_idx):
        phys_page = block_tables_smem[b, p_idx]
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
        phys_page = block_tables_smem[b, p_idx]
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

    # Zero-DMA fast path for seq_len <= 1024
    @pl.when(has_far)
    def _start_first():
        _start_kv_dma(jnp.int32(0))

    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)
    init_m = jnp.full((8, 1), -1e30, dtype=jnp.float32)
    init_l = jnp.zeros((8, 1), dtype=jnp.float32)
    init_acc = jnp.zeros((8, HEAD_DIM), dtype=jnp.float32)

    def page_body(p_idx, state):
        m_prev, l_prev, acc_prev = state

        @pl.when(p_idx + 1 < num_far_pages)
        def _prefetch_next():
            _start_kv_dma(p_idx + 1)

        _wait_kv_dma(p_idx)
        slot = p_idx & 1

        k_page_bf16 = k_vmem[slot].astype(jnp.bfloat16)  # (128, 128) bf16
        v_page_bf16 = v_vmem[slot].astype(jnp.bfloat16)  # (128, 128) bf16
        k_scale_vec = ks_vmem[slot]                      # (128,) f32
        v_scale_vec = vs_vmem[slot]                      # (128,) f32

        # Zero relative bias for far keys (dist >= 1024), deferred K scale
        raw_scores = jax.lax.dot_general(
            q_tile,
            k_page_bf16,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        scores = raw_scores * (k_scale_vec * sm_scale)[None, :]

        page_start_pos = p_idx * PAGE_SIZE
        kv_pos = page_start_pos + col_offsets  # (128,) int32
        valid = kv_pos <= far_limit
        scores = jnp.where(valid[None, :], scores, -1e30)

        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp(scores - m_new), 0.0)
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)

        p_scaled = jnp.where(valid[None, :], p_exp * v_scale_vec[None, :], 0.0)
        pv = jnp.dot(
            p_scaled.astype(jnp.bfloat16), v_page_bf16, preferred_element_type=jnp.float32
        )
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(
        jnp.int32(0), num_far_pages, page_body, (init_m, init_l, init_acc)
    )

    safe_l = jnp.where(has_far, l_final, 1.0)
    out_far = jnp.where(has_far, acc_final / safe_l, 0.0)                 # (8, 128) f32
    lse_far_col = jnp.where(has_far, m_final + jnp.log(safe_l), -jnp.inf) # (8, 1) f32
    return has_far, out_far, lse_far_col


def _far_paged_decode_int8_standalone_kernel(
    block_tables_smem,  # (B, max_pages) int32
    seq_lens_smem,      # (B,) int32
    q_ref,              # (8, 128) bf16
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    out_ref,            # (8, 128) f32
    lse_ref,            # (8, 128) f32
    k_vmem,             # (2, 128, 128) int8
    v_vmem,             # (2, 128, 128) int8
    ks_vmem,            # (2, 128) f32
    vs_vmem,            # (2, 128) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    ks_sems,            # DMA semaphore (2,)
    vs_sems,            # DMA semaphore (2,)
    *,
    sm_scale: float,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    _, out_far, lse_far_col = _far_paged_decode_int8_sweep(
        b,
        kh,
        block_tables_smem,
        seq_lens_smem,
        q_ref[...],
        k_cache_hbm,
        k_scales_hbm,
        v_cache_hbm,
        v_scales_hbm,
        k_vmem,
        v_vmem,
        ks_vmem,
        vs_vmem,
        k_sems,
        v_sems,
        ks_sems,
        vs_sems,
        sm_scale=sm_scale,
    )
    out_ref[...] = out_far
    lse_ref[...] = jnp.broadcast_to(lse_far_col, (8, HEAD_DIM))


def _far_paged_decode_int8_fused_merge_kernel(
    block_tables_smem,  # (B, max_pages) int32
    seq_lens_smem,      # (B,) int32
    q_ref,              # (8, 128) bf16
    out_near_ref,       # (8, 128) f32
    lse_near_ref,       # (8, 128) f32
    gate_ref,           # (8, 128) bf16
    sinks_ref,          # (8, 128) f32
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    k_scales_hbm,       # (num_pages, H_kv, 128) f32
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) int8
    v_scales_hbm,       # (num_pages, H_kv, 128) f32
    out_ref,            # (8, 128) bf16
    k_vmem,             # (2, 128, 128) int8
    v_vmem,             # (2, 128, 128) int8
    ks_vmem,            # (2, 128) f32
    vs_vmem,            # (2, 128) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    ks_sems,            # DMA semaphore (2,)
    vs_sems,            # DMA semaphore (2,)
    *,
    sm_scale: float,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    has_far, out_far, lse_far_col = _far_paged_decode_int8_sweep(
        b,
        kh,
        block_tables_smem,
        seq_lens_smem,
        q_ref[...],
        k_cache_hbm,
        k_scales_hbm,
        v_cache_hbm,
        v_scales_hbm,
        k_vmem,
        v_vmem,
        ks_vmem,
        vs_vmem,
        k_sems,
        v_sems,
        ks_sems,
        vs_sems,
        sm_scale=sm_scale,
    )

    out_near = out_near_ref[...]  # (8, 128) f32
    lse_near = lse_near_ref[...]  # (8, 128) f32
    lse_far_tile = jnp.broadcast_to(lse_far_col, (8, HEAD_DIM))

    # Exact FlashDecoding LSE merge without logaddexp and without -inf NaN
    lse_far_safe = jnp.where(has_far, lse_far_tile, lse_near)
    m_merge = jnp.maximum(lse_near, lse_far_safe)
    w_near = jnp.exp(lse_near - m_merge)
    w_far = jnp.where(has_far, jnp.exp(lse_far_safe - m_merge), 0.0)
    denom = w_near + w_far
    merged_out = (out_near * w_near + out_far * w_far) / denom
    merged_lse = m_merge + jnp.log(denom)

    gate_f32 = gate_ref[...].astype(jnp.float32)
    sink_f32 = sinks_ref[...]
    gated = merged_out * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(merged_lse - sink_f32)
    out_ref[...] = gated.astype(jnp.bfloat16)


def far_paged_decode_int8_pallas(
    q: jax.Array,                       # (B, H_q, 128) bf16
    k_cache_i8: jax.Array,              # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,                # (num_pages, H_kv, 128) f32
    v_cache_i8: jax.Array,              # (num_pages, H_kv, 128, 128) int8
    v_scales: jax.Array,                # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,            # (B, max_pages) int32
    seq_lens: jax.Array,                # (B,) int32
    *,
    out_near: jax.Array | None = None,  # optional (B, H_q, 128) f32
    lse_near: jax.Array | None = None,  # optional (B, H_q) f32
    gate: jax.Array | None = None,      # optional (B, H_q, 128) bf16
    sinks: jax.Array | None = None,     # optional (B, H_q) f32
    scale: float | None = None,
):
    """Pallas TPU v5p double-buffered INT8 far-context paged decode (`dist >= 1024`).

    - Standalone (`out_near=lse_near=gate=sinks=None`):
      Returns `(out_far_f32 (B, H_q, 128), lse_far_f32 (B, H_q))` with `out_far = 0.0`,
      `lse_far = -inf` and zero KV DMAs when `seq_len <= 1024`.
    - Fused global merge (`out_near, lse_near, gate, sinks` all provided):
      Fuses FlashDecoding near+far LSE merge and Inkling 2 gated attention sink directly
      in VMEM and returns final gated bf16 `(B, H_q, 128)`.
    """
    b_sz, h_q, h_kv, gqa = _validate_int8_kv_cache(
        q, k_cache_i8, k_scales, v_cache_i8, v_scales
    )
    merge_args = (out_near, lse_near, gate, sinks)
    num_merge_set = sum(x is not None for x in merge_args)
    if num_merge_set not in (0, 4):
        raise ValueError(
            "Pass either ALL four of (out_near, lse_near, gate, sinks) for fused merge "
            "or NONE of them for standalone far decode."
        )
    fused_merge = num_merge_set == 4

    sm_scale = (1.0 / math.sqrt(HEAD_DIM)) if scale is None else scale
    pad_gqa = 8 - gqa

    q_g = q.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, HEAD_DIM)
    if pad_gqa > 0:
        q_g = jnp.pad(q_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))

    k_scales_f32 = k_scales.astype(jnp.float32)
    v_scales_f32 = v_scales.astype(jnp.float32)

    scratch_shapes = [
        pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
        pltpu.VMEM((2, PAGE_SIZE, HEAD_DIM), jnp.int8),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.VMEM((2, PAGE_SIZE), jnp.float32),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]

    if not fused_merge:
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(b_sz, h_kv),
            in_specs=[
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
            functools.partial(_far_paged_decode_int8_standalone_kernel, sm_scale=sm_scale),
            out_shape=[
                jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
                jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32),
            ],
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
            ),
            name="inkling2_v5p_far_paged_decode_int8",
        )(
            block_tables,
            seq_lens,
            q_g,
            k_cache_i8,
            k_scales_f32,
            v_cache_i8,
            v_scales_f32,
        )
        out_far = out_pad[:, :, :gqa, :].reshape(b_sz, h_q, HEAD_DIM)
        lse_far = lse_pad[:, :, :gqa, 0].reshape(b_sz, h_q)
        return out_far, lse_far

    # Fused near/far LSE merge + gate_sink path
    out_near_g = out_near.astype(jnp.float32).reshape(b_sz, h_kv, gqa, HEAD_DIM)
    lse_near_g = lse_near.astype(jnp.float32).reshape(b_sz, h_kv, gqa, 1)
    gate_g = gate.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, HEAD_DIM)
    sinks_g = sinks.astype(jnp.float32).reshape(b_sz, h_kv, gqa, 1)
    if pad_gqa > 0:
        out_near_g = jnp.pad(out_near_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        lse_near_g = jnp.pad(lse_near_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        gate_g = jnp.pad(gate_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        sinks_g = jnp.pad(sinks_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
    lse_near_tile = jnp.broadcast_to(lse_near_g, (b_sz, h_kv, 8, HEAD_DIM))
    sinks_tile = jnp.broadcast_to(sinks_g, (b_sz, h_kv, 8, HEAD_DIM))

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(b_sz, h_kv),
        in_specs=[
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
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
        functools.partial(_far_paged_decode_int8_fused_merge_kernel, sm_scale=sm_scale),
        out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name="inkling2_v5p_far_paged_decode_int8_fused_merge",
    )(
        block_tables,
        seq_lens,
        q_g,
        out_near_g,
        lse_near_tile,
        gate_g,
        sinks_tile,
        k_cache_i8,
        k_scales_f32,
        v_cache_i8,
        v_scales_f32,
    )
    return out_pad[:, :, :gqa, :].reshape(b_sz, h_q, HEAD_DIM)


def global_paged_decode_int8_pallas(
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
    scale: float | None = None,
) -> jax.Array:
    """Complete global-layer INT8 paged decode in 2 fused Pallas TPU v5p kernels.

    1. `rel_paged_near_decode_int8_pallas(..., apply_sink=False)` over near window (`dist < 1024`).
    2. `far_paged_decode_int8_pallas(..., out_near=..., lse_near=..., gate=..., sinks=...)` over
       far pages (`dist >= 1024`) with fused VMEM LSE merge + Inkling 2 gated attention sink.
    """
    rel_proj_rev_pad = _resolve_rel_proj_rev_pad(rel_proj)
    out_near, lse_near = rel_paged_near_decode_int8_pallas(
        q,
        r,
        rel_proj_rev_pad,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        block_tables,
        seq_lens,
        apply_sink=False,
        scale=scale,
    )
    return far_paged_decode_int8_pallas(
        q,
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        block_tables,
        seq_lens,
        out_near=out_near,
        lse_near=lse_near,
        gate=gate,
        sinks=sinks,
        scale=scale,
    )


__all__ = [
    "far_paged_decode_int8_pallas",
    "global_paged_decode_int8_pallas",
    "rel_paged_near_decode_int8_pallas",
]
