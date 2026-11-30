"""Pallas TPU v5p kernels for Inkling 2 Small Far-Context Decode & Relative-Bias Prefill.

Completes Inkling 2 Small attention on 4-chip TPU v5p (TP=4: 12 Q / 2 KV heads, D=128,
d_rel=16, rel_extent=1024, page_size=128):

  1. `far_paged_decode_pallas`:
     - Double-buffered async HBM3 -> VMEM paged decode (`2 x 128 x 128` bf16) sweeping all
       far pages (`kv_pos < max(0, q_pos - 1023)`, zero relative bias) with 6:1 GQA head
       reuse (padded to 8 sublanes = 1 native TPU VREG tile).
     - Cleanly handles `seq_len <= 1024` (0 far pages -> 0 DMAs, 0 loop iterations, zero NaN).
     - Supports TWO modes:
       * Standalone (`out_near is None`): emits `(out_far_f32 (B, H_q, 128), lse_far_f32 (B, H_q))`
         with `out_far = 0`, `lse_far = -inf` where `seq_len <= 1024`.
       * Fused global merge (`out_near, lse_near, gate, sinks` passed): fuses exact
         FlashDecoding LSE merge + `out * sigmoid(gate) * sigmoid(lse - sink)` directly in
         VMEM and emits final gated bf16 `(B, H_q, 128)` with zero extra kernel launch.

  2. `global_paged_decode_attention_pallas`:
     - Two-kernel global layer decode: `rel_paged_near_decode_pallas(..., apply_sink=False)`
       followed directly by fused `far_paged_decode_pallas(..., out_near=..., lse_near=..., gate=..., sinks=...)`.

  3. `rel_prefill_attention_pallas`:
     - Causal FlashAttention (`BQ=128, BKV=128`) with exact Inkling 2 relative position bias
       and fused post-softmax gated attention sink for BOTH sliding-window (`is_local=True`)
       and global (`is_local=False`) layers, supporting arbitrary `T` via wrapper padding.
     - Zero-gather, zero-HBM-bias-materialization Toeplitz relative bias:
       Pins `rel_proj_prefill (16, 1280)` bf16 (40 KiB) in VMEM and runs a 4-roll per-sublane
       barrel-roll shear (`16 x (8, 1280) -> (128, 1152)`) ONCE per Q block before the KV
       loop; inside the KV loop each near block (`block_dist in 0..8`) reads its aligned
       `(128, 128)` relative-bias tile directly from VMEM with zero compute or gathers.
     - Two-phase KV sweep for global layers (`is_local=False`): far blocks (`block_dist >= 9`)
       run unmasked zero-bias MXU FlashAttention; near blocks (`block_dist in 0..8`) add the
       pre-sheared bias tile.
     - 6:1 GQA KV reuse across `grid=(B, H_kv, num_q_blocks)`: each `(128, 128)` KV block
       DMA is shared across all 6 Q heads (6x less KV HBM traffic, AI ~768 FLOPs/B >> 166
       FLOPs/B v5p ridge, perfectly balanced across v5p's dual TensorCores via `H_kv=2`).
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.kernels.rel_paged_attention import (
    rel_paged_near_decode_pallas,
)
from models.inkling2_small.ref.far_and_prefill_attention import (
    PREFILL_BIAS_COLS,
    PREFILL_BKV,
    PREFILL_BQ,
    PREFILL_NEAR_BLOCKS,
    PREFILL_REL_PROJ_COLS,
    prepare_rel_proj_prefill,
)
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.spec import D_REL, HEAD_DIM, REL_EXTENT


# ===========================================================================
# 1. Far-Context Paged Decode Attention (+ Optional Fused Near/Far LSE Merge)
# ===========================================================================
def _far_paged_decode_sweep(
    b,
    kh,
    block_tables_smem,
    seq_lens_smem,
    q_tile,         # (8, 128) bf16
    k_cache_hbm,    # (num_pages, H_kv, 128, 128) bf16
    v_cache_hbm,    # (num_pages, H_kv, 128, 128) bf16
    k_vmem,         # (2, 128, 128) bf16
    v_vmem,         # (2, 128, 128) bf16
    k_sems,         # DMA semaphore (2,)
    v_sems,         # DMA semaphore (2,)
    *,
    sm_scale: float,
):
    """Double-buffered async sweep over all far pages (`kv_pos <= seq_len - 1 - 1024`)."""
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

    def _wait_kv_dma(p_idx):
        phys_page = block_tables_smem[b, p_idx]
        slot = p_idx & 1
        pltpu.make_async_copy(
            k_cache_hbm.at[phys_page, kh, :, :], k_vmem.at[slot], k_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            v_cache_hbm.at[phys_page, kh, :, :], v_vmem.at[slot], v_sems.at[slot]
        ).wait()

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
        k_page = k_vmem[slot]  # (128, 128) bf16
        v_page = v_vmem[slot]  # (128, 128) bf16

        # Zero relative bias for far keys (dist >= 1024)
        scores = (
            jax.lax.dot_general(
                q_tile,
                k_page,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            * sm_scale
        )

        page_start_pos = p_idx * PAGE_SIZE
        kv_pos = page_start_pos + col_offsets  # (128,) int32
        valid = kv_pos <= far_limit
        scores = jnp.where(valid[None, :], scores, -1e30)

        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp(scores - m_new), 0.0)
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)
        pv = jnp.dot(p_exp.astype(jnp.bfloat16), v_page, preferred_element_type=jnp.float32)
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(
        jnp.int32(0), num_far_pages, page_body, (init_m, init_l, init_acc)
    )

    safe_l = jnp.where(has_far, l_final, 1.0)
    out_far = jnp.where(has_far, acc_final / safe_l, 0.0)             # (8, 128) f32
    lse_far_col = jnp.where(has_far, m_final + jnp.log(safe_l), -jnp.inf)  # (8, 1) f32
    return has_far, out_far, lse_far_col


def _far_paged_decode_standalone_kernel(
    # SMEM scalar prefetch
    block_tables_smem,  # (B, max_pages) int32
    seq_lens_smem,      # (B,) int32
    # VMEM BlockSpec input
    q_ref,              # (8, 128) bf16
    # HBM paged KV caches
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    # VMEM BlockSpec outputs
    out_ref,            # (8, 128) f32
    lse_ref,            # (8, 128) f32 (col 0 holds natural-log LSE, -inf if no far keys)
    # Scratch VMEM double buffers + DMA semaphores
    k_vmem,             # (2, 128, 128) bf16
    v_vmem,             # (2, 128, 128) bf16
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    *,
    sm_scale: float,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    q_tile = q_ref[...]
    _, out_far, lse_far_col = _far_paged_decode_sweep(
        b,
        kh,
        block_tables_smem,
        seq_lens_smem,
        q_tile,
        k_cache_hbm,
        v_cache_hbm,
        k_vmem,
        v_vmem,
        k_sems,
        v_sems,
        sm_scale=sm_scale,
    )
    out_ref[...] = out_far
    lse_ref[...] = jnp.broadcast_to(lse_far_col, (8, HEAD_DIM))


def _far_paged_decode_fused_merge_kernel(
    # SMEM scalar prefetch
    block_tables_smem,  # (B, max_pages) int32
    seq_lens_smem,      # (B,) int32
    # VMEM BlockSpec inputs
    q_ref,              # (8, 128) bf16
    out_near_ref,       # (8, 128) f32
    lse_near_ref,       # (8, 128) f32 (broadcast per-head near LSE)
    gate_ref,           # (8, 128) bf16
    sinks_ref,          # (8, 128) f32 (broadcast per-head sink)
    # HBM paged KV caches
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    # VMEM BlockSpec output
    out_ref,            # (8, 128) bf16 (merged + gated sink)
    # Scratch VMEM double buffers + DMA semaphores
    k_vmem,             # (2, 128, 128) bf16
    v_vmem,             # (2, 128, 128) bf16
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    *,
    sm_scale: float,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    q_tile = q_ref[...]
    has_far, out_far, lse_far_col = _far_paged_decode_sweep(
        b,
        kh,
        block_tables_smem,
        seq_lens_smem,
        q_tile,
        k_cache_hbm,
        v_cache_hbm,
        k_vmem,
        v_vmem,
        k_sems,
        v_sems,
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


def far_paged_decode_pallas(
    q: jax.Array,                       # (B, H_q, 128) bf16
    k_cache: jax.Array,                 # (num_pages, H_kv, 128, 128) bf16
    v_cache: jax.Array,                 # (num_pages, H_kv, 128, 128) bf16
    block_tables: jax.Array,            # (B, max_pages) int32
    seq_lens: jax.Array,                # (B,) int32
    *,
    out_near: jax.Array | None = None,  # optional (B, H_q, 128) f32
    lse_near: jax.Array | None = None,  # optional (B, H_q) f32
    gate: jax.Array | None = None,      # optional (B, H_q, 128) bf16
    sinks: jax.Array | None = None,     # optional (B, H_q) f32
    scale: float | None = None,
):
    """Pallas TPU v5p double-buffered far-context paged decode attention (`dist >= 1024`).

    - Standalone (`out_near=lse_near=gate=sinks=None`):
      Returns `(out_far_f32 (B, H_q, 128), lse_far_f32 (B, H_q))`. Sequences with
      `seq_len <= 1024` emit `out_far = 0.0` and `lse_far = -inf` with zero KV DMAs.
    - Fused global merge (`out_near, lse_near, gate, sinks` all provided):
      Fuses FlashDecoding near+far LSE merge and Inkling 2 gated sink directly in VMEM
      and returns final gated bf16 output `(B, H_q, 128)`.
    """
    b_sz, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    gqa = h_q // h_kv
    if d != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
    if k_cache.shape[2] != PAGE_SIZE:
        raise ValueError(f"Expected page_size={PAGE_SIZE}, got {k_cache.shape[2]}")
    if h_q % h_kv != 0 or gqa > 8:
        raise ValueError(f"Unsupported GQA ratio: H_q={h_q}, H_kv={h_kv} (need gqa <= 8)")

    merge_args = (out_near, lse_near, gate, sinks)
    num_merge_set = sum(x is not None for x in merge_args)
    if num_merge_set not in (0, 4):
        raise ValueError(
            "Pass either ALL four of (out_near, lse_near, gate, sinks) for fused merge "
            "or NONE of them for standalone far decode."
        )
    fused_merge = num_merge_set == 4

    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale
    pad_gqa = 8 - gqa

    q_g = q.reshape(b_sz, h_kv, gqa, d)
    if pad_gqa > 0:
        q_g = jnp.pad(q_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))

    scratch_shapes = [
        pltpu.VMEM((2, PAGE_SIZE, d), jnp.bfloat16),
        pltpu.VMEM((2, PAGE_SIZE, d), jnp.bfloat16),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]

    if not fused_merge:
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(b_sz, h_kv),
            in_specs=[
                pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=[
                pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
            ],
            scratch_shapes=scratch_shapes,
        )
        out_pad, lse_pad = pl.pallas_call(
            functools.partial(_far_paged_decode_standalone_kernel, sm_scale=sm_scale),
            out_shape=[
                jax.ShapeDtypeStruct((b_sz, h_kv, 8, d), jnp.float32),
                jax.ShapeDtypeStruct((b_sz, h_kv, 8, d), jnp.float32),
            ],
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
            ),
            name="inkling2_v5p_far_paged_decode",
        )(block_tables, seq_lens, q_g, k_cache, v_cache)

        out_far = out_pad[:, :, :gqa, :].reshape(b_sz, h_q, d)
        lse_far = lse_pad[:, :, :gqa, 0].reshape(b_sz, h_q)
        return out_far, lse_far

    # Fused near/far LSE merge + gate_sink path
    out_near_g = out_near.astype(jnp.float32).reshape(b_sz, h_kv, gqa, d)
    lse_near_g = lse_near.astype(jnp.float32).reshape(b_sz, h_kv, gqa, 1)
    gate_g = gate.reshape(b_sz, h_kv, gqa, d)
    sinks_g = sinks.astype(jnp.float32).reshape(b_sz, h_kv, gqa, 1)
    if pad_gqa > 0:
        out_near_g = jnp.pad(out_near_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        lse_near_g = jnp.pad(lse_near_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        gate_g = jnp.pad(gate_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        sinks_g = jnp.pad(sinks_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
    lse_near_tile = jnp.broadcast_to(lse_near_g, (b_sz, h_kv, 8, d))
    sinks_tile = jnp.broadcast_to(sinks_g, (b_sz, h_kv, 8, d))

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(b_sz, h_kv),
        in_specs=[
            pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
        scratch_shapes=scratch_shapes,
    )
    out_pad = pl.pallas_call(
        functools.partial(_far_paged_decode_fused_merge_kernel, sm_scale=sm_scale),
        out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, 8, d), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name="inkling2_v5p_far_paged_decode_fused_merge",
    )(
        block_tables,
        seq_lens,
        q_g,
        out_near_g,
        lse_near_tile,
        gate_g,
        sinks_tile,
        k_cache,
        v_cache,
    )
    return out_pad[:, :, :gqa, :].reshape(b_sz, h_q, d)


def global_paged_decode_attention_pallas(
    q: jax.Array,                   # (B, H_q, 128) bf16
    r: jax.Array,                   # (B, H_q, 16) bf16
    rel_proj: jax.Array,            # (16, 1152) pre-prepared OR (16, 1024) raw bf16
    k_cache: jax.Array,             # (num_pages, H_kv, 128, 128) bf16
    v_cache: jax.Array,             # (num_pages, H_kv, 128, 128) bf16
    block_tables: jax.Array,        # (B, max_pages) int32
    seq_lens: jax.Array,            # (B,) int32
    gate: jax.Array,                # (B, H_q, 128) bf16
    sinks: jax.Array,               # (B, H_q) f32
    *,
    scale: float | None = None,
) -> jax.Array:
    """Complete global-layer paged decode attention in 2 fused Pallas TPU v5p kernels.

    1. `rel_paged_near_decode_pallas(..., apply_sink=False)` over near window (`dist < 1024`).
    2. `far_paged_decode_pallas(..., out_near=..., lse_near=..., gate=..., sinks=...)` over
       far pages (`dist >= 1024`) with fused LSE merge + Inkling 2 gated attention sink.
    """
    if rel_proj.shape == (D_REL, REL_EXTENT):
        rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)
    elif rel_proj.shape == (D_REL, REL_PROJ_ALIGNED_COLS):
        rel_proj_rev_pad = rel_proj
    else:
        raise ValueError(
            f"Expected rel_proj shape {(D_REL, REL_EXTENT)} or {(D_REL, REL_PROJ_ALIGNED_COLS)}, "
            f"got {rel_proj.shape}"
        )

    out_near, lse_near = rel_paged_near_decode_pallas(
        q,
        r,
        rel_proj_rev_pad,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        gate,
        sinks,
        apply_sink=False,
        scale=scale,
    )
    return far_paged_decode_pallas(
        q,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        out_near=out_near,
        lse_near=lse_near,
        gate=gate,
        sinks=sinks,
        scale=scale,
    )


# ===========================================================================
# 2. Causal Relative-Bias Prefill FlashAttention + Fused Gate Sink
# ===========================================================================
def _rel_prefill_kernel(
    # SMEM scalar prefetch
    sinks_smem,         # (B, H_kv, gqa) f32
    # VMEM BlockSpec inputs
    q_ref,              # (gqa, 128, 128) bf16
    r_ref,              # (gqa, 128, 16) bf16
    rel_proj_ref,       # (16, 1280) bf16  ([128 zeros | rel_proj[:, ::-1] | 128 zeros])
    gate_ref,           # (gqa, 128, 128) bf16
    # HBM K/V tensors
    k_hbm,              # (B, H_kv, T_pad, 128) bf16
    v_hbm,              # (B, H_kv, T_pad, 128) bf16
    # VMEM BlockSpec output
    out_ref,            # (gqa, 128, 128) bf16
    # Scratch VMEM buffers + DMA semaphores
    k_vmem,             # (2, 128, 128) bf16
    v_vmem,             # (2, 128, 128) bf16
    bias_vmem,          # (gqa, 128, 1152) f32
    m_vmem,             # (gqa, 128, 128) f32
    l_vmem,             # (gqa, 128, 128) f32
    acc_vmem,           # (gqa, 128, 128) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    *,
    gqa: int,
    sm_scale: float,
    is_local: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    q_blk = pl.program_id(2)

    # -----------------------------------------------------------------------
    # Step 1: Pre-shear relative bias ONCE per Q block into bias_vmem (gqa, 128, 1152)
    # Using 4-roll barrel-roll shear per 8-row sublane group (zero gathers, bit-exact).
    # For row i = 8*g + r (0..127), shift left by 127 - i = 8*(15 - g) + (7 - r):
    #   - 1 roll handles high 4 bits: roll right by 1280 - 8*(15 - g) = 1160 + 8*g
    #   - 3 static barrel-roll stages handle low 3 bits (4, 2, 1) across sublanes 0..7
    # -----------------------------------------------------------------------
    p_all = rel_proj_ref[...]  # (16, 1280) bf16
    sub_shift = (7 - jnp.arange(8, dtype=jnp.int32))[:, None]  # (8, 1)

    def _preshear_head(h_idx, _):
        def _preshear_group(g, __):
            r_g = r_ref[h_idx, pl.ds(g * 8, 8), :]  # (8, 16) bf16
            rb = jnp.dot(r_g, p_all, preferred_element_type=jnp.float32)  # (8, 1280) f32
            x = pltpu.roll(rb, shift=1160 + 8 * g, axis=1)
            for bit in (4, 2, 1):
                rolled = pltpu.roll(x, shift=PREFILL_REL_PROJ_COLS - bit, axis=1)
                x = jnp.where((sub_shift & bit) != 0, rolled, x)
            bias_vmem[h_idx, pl.ds(g * 8, 8), :] = x[:, :PREFILL_BIAS_COLS]
        jax.lax.fori_loop(0, PREFILL_BQ // 8, _preshear_group, None)

        # Initialize online softmax accumulators in the same head sweep
        m_vmem[h_idx] = jnp.full((PREFILL_BQ, PREFILL_BKV), -1e30, dtype=jnp.float32)
        l_vmem[h_idx] = jnp.zeros((PREFILL_BQ, PREFILL_BKV), dtype=jnp.float32)
        acc_vmem[h_idx] = jnp.zeros((PREFILL_BQ, HEAD_DIM), dtype=jnp.float32)

    jax.lax.fori_loop(0, gqa, _preshear_head, None)

    def _start_kv_dma(k_blk):
        slot = k_blk & 1
        pltpu.make_async_copy(
            k_hbm.at[b, kh, pl.ds(k_blk * PREFILL_BKV, PREFILL_BKV), :],
            k_vmem.at[slot],
            k_sems.at[slot],
        ).start()
        pltpu.make_async_copy(
            v_hbm.at[b, kh, pl.ds(k_blk * PREFILL_BKV, PREFILL_BKV), :],
            v_vmem.at[slot],
            v_sems.at[slot],
        ).start()

    def _wait_kv_dma(k_blk):
        slot = k_blk & 1
        pltpu.make_async_copy(
            k_hbm.at[b, kh, pl.ds(k_blk * PREFILL_BKV, PREFILL_BKV), :],
            k_vmem.at[slot],
            k_sems.at[slot],
        ).wait()
        pltpu.make_async_copy(
            v_hbm.at[b, kh, pl.ds(k_blk * PREFILL_BKV, PREFILL_BKV), :],
            v_vmem.at[slot],
            v_sems.at[slot],
        ).wait()

    near_start = jnp.maximum(jnp.int32(0), q_blk - jnp.int32(PREFILL_NEAR_BLOCKS - 1))

    # -----------------------------------------------------------------------
    # Step 2 (Global layers only): Phase 1 far KV blocks [0, near_start)
    # Zero relative bias, strictly causal (all 128x128 entries valid -> unmasked MXU path)
    # -----------------------------------------------------------------------
    if not is_local:
        @pl.when(near_start > 0)
        def _start_first_far():
            _start_kv_dma(jnp.int32(0))

        def _far_kv_body(k_blk, _):
            @pl.when(k_blk + 1 < near_start)
            def _prefetch_next_far():
                _start_kv_dma(k_blk + 1)

            _wait_kv_dma(k_blk)
            slot = k_blk & 1
            k_blk_tile = k_vmem[slot]  # (128, 128) bf16
            v_blk_tile = v_vmem[slot]  # (128, 128) bf16

            def _far_head_body(h_idx, __):
                q_h = q_ref[h_idx]
                scores = (
                    jax.lax.dot_general(
                        q_h,
                        k_blk_tile,
                        dimension_numbers=(((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    * sm_scale
                )
                m_prev = m_vmem[h_idx]
                m_block = jnp.max(scores, axis=-1, keepdims=True)
                m_new = jnp.maximum(m_prev, m_block)
                alpha = jnp.exp(m_prev - m_new)
                p_exp = jnp.exp(scores - m_new)
                l_new = l_vmem[h_idx] * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)
                pv = jnp.dot(
                    p_exp.astype(jnp.bfloat16), v_blk_tile, preferred_element_type=jnp.float32
                )
                acc_vmem[h_idx] = acc_vmem[h_idx] * alpha + pv
                m_vmem[h_idx] = m_new
                l_vmem[h_idx] = l_new

            jax.lax.fori_loop(0, gqa, _far_head_body, None)

        jax.lax.fori_loop(jnp.int32(0), near_start, _far_kv_body, None)

    # -----------------------------------------------------------------------
    # Step 3: Phase 2 near KV blocks [near_start, q_blk + 1) (at most 9 blocks)
    # Zero-gather VMEM bias read + exact causal (/ sliding-window) online softmax
    # -----------------------------------------------------------------------
    row_minus_col = (
        jnp.arange(PREFILL_BQ, dtype=jnp.int32)[:, None]
        - jnp.arange(PREFILL_BKV, dtype=jnp.int32)[None, :]
    )  # (128, 128) int32

    _start_kv_dma(near_start)

    def _near_kv_body(k_blk, _):
        @pl.when(k_blk + 1 <= q_blk)
        def _prefetch_next_near():
            _start_kv_dma(k_blk + 1)

        _wait_kv_dma(k_blk)
        slot = k_blk & 1
        k_blk_tile = k_vmem[slot]  # (128, 128) bf16
        v_blk_tile = v_vmem[slot]  # (128, 128) bf16

        block_dist = q_blk - k_blk  # 0..8
        bias_col = (PREFILL_NEAR_BLOCKS - 1 - block_dist) * PREFILL_BKV
        dist = block_dist * PREFILL_BKV + row_minus_col
        if is_local:
            valid = (dist >= 0) & (dist < REL_EXTENT)
        else:
            valid = dist >= 0

        def _near_head_body(h_idx, __):
            q_h = q_ref[h_idx]
            scores = (
                jax.lax.dot_general(
                    q_h,
                    k_blk_tile,
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                * sm_scale
            )
            bias_tile = bias_vmem[h_idx, :, pl.ds(bias_col, PREFILL_BKV)]
            scores = jnp.where(valid, scores + bias_tile, -1e30)

            m_prev = m_vmem[h_idx]
            m_block = jnp.max(scores, axis=-1, keepdims=True)
            m_new = jnp.maximum(m_prev, m_block)
            alpha = jnp.exp(m_prev - m_new)
            p_exp = jnp.where(valid, jnp.exp(scores - m_new), 0.0)
            l_new = l_vmem[h_idx] * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)
            pv = jnp.dot(
                p_exp.astype(jnp.bfloat16), v_blk_tile, preferred_element_type=jnp.float32
            )
            acc_vmem[h_idx] = acc_vmem[h_idx] * alpha + pv
            m_vmem[h_idx] = m_new
            l_vmem[h_idx] = l_new

        jax.lax.fori_loop(0, gqa, _near_head_body, None)

    jax.lax.fori_loop(near_start, q_blk + 1, _near_kv_body, None)

    # -----------------------------------------------------------------------
    # Step 4: Fused Gate Sink Epilogue: out = (acc / l) * sigmoid(gate) * sigmoid(lse - sink)
    # -----------------------------------------------------------------------
    def _epilogue_head(h_idx, _):
        l_h = l_vmem[h_idx]
        out_f32 = acc_vmem[h_idx] / l_h
        lse_tile = m_vmem[h_idx] + jnp.log(l_h)
        gate_f32 = gate_ref[h_idx].astype(jnp.float32)
        sink_val = sinks_smem[b, kh, h_idx]
        gated = out_f32 * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(lse_tile - sink_val)
        out_ref[h_idx] = gated.astype(jnp.bfloat16)

    jax.lax.fori_loop(0, gqa, _epilogue_head, None)


def rel_prefill_attention_pallas(
    q: jax.Array,               # (B, H_q, T, 128) bf16
    r: jax.Array,               # (B, H_q, T, 16) bf16
    k: jax.Array,               # (B, H_kv, T, 128) bf16
    v: jax.Array,               # (B, H_kv, T, 128) bf16
    rel_proj: jax.Array,        # (16, 1024) raw OR (16, 1280) pre-prepared bf16
    gate: jax.Array,            # (B, H_q, T, 128) bf16
    sinks: jax.Array,           # (B, H_q) f32 or bf16
    *,
    is_local: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """Pallas TPU v5p causal relative-bias prefill FlashAttention + fused gate_sink.

    Handles arbitrary sequence lengths `T` via automatic multiple-of-128 wrapper padding
    (causal masking naturally isolates valid tokens `< T` from padded tail slots `>= T`).
    Accepts either raw `rel_proj (16, 1024)` or pre-prepared `(16, 1280)` from
    `prepare_rel_proj_prefill`.
    """
    b_sz, h_q, seq_len, d = q.shape
    h_kv = k.shape[1]
    if d != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
    if r.shape != (b_sz, h_q, seq_len, D_REL):
        raise ValueError(f"Expected r shape {(b_sz, h_q, seq_len, D_REL)}, got {r.shape}")
    if k.shape != (b_sz, h_kv, seq_len, d) or v.shape != (b_sz, h_kv, seq_len, d):
        raise ValueError(f"Expected k/v shape {(b_sz, h_kv, seq_len, d)}, got {k.shape}/{v.shape}")
    if gate.shape != (b_sz, h_q, seq_len, d):
        raise ValueError(f"Expected gate shape {(b_sz, h_q, seq_len, d)}, got {gate.shape}")
    if sinks.shape != (b_sz, h_q):
        raise ValueError(f"Expected sinks shape {(b_sz, h_q)}, got {sinks.shape}")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")

    if rel_proj.shape == (D_REL, REL_EXTENT):
        rel_proj_prefill = prepare_rel_proj_prefill(rel_proj)
    elif rel_proj.shape == (D_REL, PREFILL_REL_PROJ_COLS):
        rel_proj_prefill = rel_proj.astype(jnp.bfloat16)
    else:
        raise ValueError(
            f"Expected rel_proj shape {(D_REL, REL_EXTENT)} or {(D_REL, PREFILL_REL_PROJ_COLS)}, "
            f"got {rel_proj.shape}"
        )

    if seq_len == 0:
        return jnp.zeros((b_sz, h_q, 0, d), dtype=jnp.bfloat16)

    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    pad_t = (-seq_len) % PREFILL_BQ
    t_pad = seq_len + pad_t
    num_q_blocks = t_pad // PREFILL_BQ

    if pad_t > 0:
        q = jnp.pad(q, ((0, 0), (0, 0), (0, pad_t), (0, 0)))
        r = jnp.pad(r, ((0, 0), (0, 0), (0, pad_t), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, 0), (0, pad_t), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, 0), (0, pad_t), (0, 0)))
        gate = jnp.pad(gate, ((0, 0), (0, 0), (0, pad_t), (0, 0)))

    q_g = q.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, t_pad, d)
    r_g = r.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, t_pad, D_REL)
    gate_g = gate.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, t_pad, d)
    sinks_g = sinks.astype(jnp.float32).reshape(b_sz, h_kv, gqa)
    k_bf16 = k.astype(jnp.bfloat16)
    v_bf16 = v.astype(jnp.bfloat16)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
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
        ],
        out_specs=pl.BlockSpec(
            (None, None, gqa, PREFILL_BQ, d), lambda b, kh, qb, *_: (b, kh, 0, qb, 0)
        ),
        scratch_shapes=[
            pltpu.VMEM((2, PREFILL_BKV, d), jnp.bfloat16),
            pltpu.VMEM((2, PREFILL_BKV, d), jnp.bfloat16),
            pltpu.VMEM((gqa, PREFILL_BQ, PREFILL_BIAS_COLS), jnp.float32),
            pltpu.VMEM((gqa, PREFILL_BQ, PREFILL_BKV), jnp.float32),
            pltpu.VMEM((gqa, PREFILL_BQ, PREFILL_BKV), jnp.float32),
            pltpu.VMEM((gqa, PREFILL_BQ, d), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )

    kernel_fn = functools.partial(
        _rel_prefill_kernel,
        gqa=gqa,
        sm_scale=sm_scale,
        is_local=is_local,
    )

    out_g = pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, gqa, t_pad, d), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        ),
        name=f"inkling2_v5p_rel_prefill_{'local' if is_local else 'global'}",
    )(
        sinks_g,
        q_g,
        r_g,
        rel_proj_prefill,
        gate_g,
        k_bf16,
        v_bf16,
    )

    out = out_g.reshape(b_sz, h_q, t_pad, d)
    if pad_t > 0:
        out = out[:, :, :seq_len, :]
    return out


__all__ = [
    "far_paged_decode_pallas",
    "global_paged_decode_attention_pallas",
    "rel_prefill_attention_pallas",
]
