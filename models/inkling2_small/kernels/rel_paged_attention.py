"""Pallas TPU v5p kernel: Fused Relative-Bias Paged Decode Attention + Gated LSE Sink.

Key algorithmic ideas (mined from `torad-llama.cpp/ggml/src/ggml-cuda/fattn-rel-decode.cuh`,
`fattn-rel-runs.cuh`, and `vllm/models/inkling2/nvidia/ops/attention.py`, redesigned for TPU v5p):
  1. Zero HBM bias materialization: the reversed, 128-zero-padded `rel_logits_proj` table
     `(16, 1152)` bf16 (only 36 KiB) stays pinned in VMEM across the entire batch.
  2. Single-roll alignment (zero gathers inside the page loop):
     One tiny MXU dot `bias_rev = r_g @ rel_proj_rev_pad` `(8, 1152)` + ONE
     `pltpu.roll(bias_rev, shift=(q_pos % 128) + 1, axis=1)` aligns all 9 near-window
     128-token pages into contiguous 128-lane slices `bias_aligned[:, p_idx*128:(p_idx+1)*128]`.
  3. 6:1 GQA KV reuse: each `(b, kh)` program loads one `(128, 128)` KV page ONCE from HBM3
     and dots all 6 Q heads (padded to 8 sublanes = 1 native TPU VREG tile) simultaneously.
  4. Double-buffered HBM3 -> VMEM async page prefetching: skips out-of-range pages when
     `seq_len < 1024`, overlapping DMA of page `p + 1` with MXU softmax compute on page `p`.
  5. Dual mode:
     - `apply_sink=True` (all 40 sliding-window layers): fuses
       `out = (acc / l) * sigmoid(gate) * sigmoid(lse - sink)` directly in VMEM.
     - `apply_sink=False` (8 global layers): outputs `(out_near_f32, lse_near_f32)` for exact
       FlashDecoding LSE merge with zero-bias far keys (`dist >= 1024`, stock RPA v3).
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
)
from models.inkling2_small.spec import D_REL, HEAD_DIM, REL_EXTENT


def _rel_paged_near_decode_kernel(
    # SMEM scalar prefetch
    block_tables_smem,  # (B, max_pages) int32
    seq_lens_smem,      # (B,) int32
    # VMEM BlockSpec inputs
    q_ref,              # (8, 128) bf16
    r_ref,              # (8, 16) bf16
    rel_proj_ref,       # (16, 1152) bf16  (reversed + 128-zero padded)
    gate_ref,           # (8, 128) bf16
    sinks_ref,          # (8, 128) f32     (broadcast per-head sink)
    # HBM paged KV caches (head-major per page for contiguous 32 KiB DMAs)
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    # VMEM BlockSpec outputs
    out_ref,            # (8, 128) bf16 (if apply_sink) or f32 (if not apply_sink)
    lse_ref,            # (8, 128) f32  (col 0 holds natural-log LSE per head)
    # Scratch VMEM double buffers + aligned bias VMEM ref + DMA semaphores
    k_vmem,             # (2, 128, 128) bf16
    v_vmem,             # (2, 128, 128) bf16
    bias_vmem,          # (8, 1152) f32
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    *,
    sm_scale: float,
    apply_sink: bool,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)

    seq_len = seq_lens_smem[b]
    q_pos = seq_len - 1
    q_page = q_pos >> 7          # q_pos // 128
    q_off = q_pos & 127          # q_pos % 128
    window_start = jnp.maximum(0, q_pos - (REL_EXTENT - 1))
    first_page_base = q_page - (NUM_NEAR_PAGES - 1)  # q_page - 8

    q_tile = q_ref[...]          # (8, 128) bf16
    r_tile = r_ref[...]          # (8, 16) bf16
    proj_tile = rel_proj_ref[...]  # (16, 1152) bf16

    # ONE MXU dot + ONE roll aligns relative biases for all 9 near pages into VMEM!
    bias_rev = jnp.dot(r_tile, proj_tile, preferred_element_type=jnp.float32)  # (8, 1152) f32
    bias_vmem[...] = pltpu.roll(bias_rev, shift=q_off + 1, axis=1)             # (8, 1152) f32

    # First valid slot in 0..8 where logical page `first_page_base + p_idx >= 0`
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

    # Kick off the first valid page's K/V DMA immediately
    _start_kv_dma(start_p_idx)

    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)
    init_m = jnp.full((8, 1), -1e30, dtype=jnp.float32)
    init_l = jnp.zeros((8, 1), dtype=jnp.float32)
    init_acc = jnp.zeros((8, HEAD_DIM), dtype=jnp.float32)

    def page_body(p_idx, state):
        m_prev, l_prev, acc_prev = state

        # Prefetch next page into the alternate VMEM slot while we compute current page
        @pl.when(p_idx + 1 < NUM_NEAR_PAGES)
        def _prefetch_next():
            _start_kv_dma(p_idx + 1)

        # Wait for current page's K & V
        _wait_kv_dma(p_idx)
        slot = p_idx & 1
        k_page = k_vmem[slot]  # (128, 128) bf16
        v_page = v_vmem[slot]  # (128, 128) bf16

        # Q @ K^T * scale + zero-gather aligned relative bias slice
        scores = (
            jax.lax.dot_general(
                q_tile,
                k_page,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            * sm_scale
        )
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
        pv = jnp.dot(p_exp.astype(jnp.bfloat16), v_page, preferred_element_type=jnp.float32)
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(
        start_p_idx, NUM_NEAR_PAGES, page_body, (init_m, init_l, init_acc)
    )

    out_f32 = acc_final / l_final               # (8, 128) f32
    lse_col = m_final + jnp.log(l_final)        # (8, 1) f32
    lse_tile = jnp.broadcast_to(lse_col, (8, HEAD_DIM))
    lse_ref[...] = lse_tile

    if apply_sink:
        gate_f32 = gate_ref[...].astype(jnp.float32)
        sink_f32 = sinks_ref[...]
        gated = out_f32 * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(lse_tile - sink_f32)
        out_ref[...] = gated.astype(jnp.bfloat16)
    else:
        out_ref[...] = out_f32


def rel_paged_near_decode_pallas(
    q: jax.Array,                     # (B, H_q, 128) bf16
    r: jax.Array,                     # (B, H_q, 16) bf16
    rel_proj_rev_pad: jax.Array,      # (16, 1152) bf16 (from prepare_rel_proj_rev_padded)
    k_cache: jax.Array,               # (num_pages, H_kv, 128, 128) bf16
    v_cache: jax.Array,               # (num_pages, H_kv, 128, 128) bf16
    block_tables: jax.Array,          # (B, max_pages) int32
    seq_lens: jax.Array,              # (B,) int32
    gate: jax.Array,                  # (B, H_q, 128) bf16
    sinks: jax.Array,                 # (B, H_q) float32
    *,
    apply_sink: bool = True,
    scale: float | None = None,
):
    """Run fused Pallas TPU v5p relative-bias paged decode attention over near window (1024).

    Returns:
      - If `apply_sink=True` (sliding-window layers): gated bf16 output `(B, H_q, 128)`.
      - If `apply_sink=False` (global layers): `(out_near_f32 (B, H_q, 128), lse_near_f32 (B, H_q))`.
    """
    b_sz, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    gqa = h_q // h_kv
    if d != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
    if r.shape[-1] != D_REL:
        raise ValueError(f"Expected d_rel={D_REL}, got {r.shape[-1]}")
    if rel_proj_rev_pad.shape != (D_REL, REL_PROJ_ALIGNED_COLS):
        raise ValueError(
            f"Expected rel_proj_rev_pad shape {(D_REL, REL_PROJ_ALIGNED_COLS)}, "
            f"got {rel_proj_rev_pad.shape}"
        )
    if k_cache.shape[2] != PAGE_SIZE:
        raise ValueError(f"Expected page_size={PAGE_SIZE}, got {k_cache.shape[2]}")
    if gqa > 8:
        raise ValueError(f"gqa={gqa} > 8 not supported in single-VREG tile path")

    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale
    pad_gqa = 8 - gqa

    # Reshape (B, H_q, ...) -> (B, H_kv, gqa, ...) and pad to 8 sublanes (native TPU tile)
    q_g = q.reshape(b_sz, h_kv, gqa, d)
    r_g = r.reshape(b_sz, h_kv, gqa, D_REL)
    gate_g = gate.reshape(b_sz, h_kv, gqa, d)
    sinks_g = sinks.astype(jnp.float32).reshape(b_sz, h_kv, gqa, 1)
    if pad_gqa > 0:
        q_g = jnp.pad(q_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        r_g = jnp.pad(r_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        gate_g = jnp.pad(gate_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        sinks_g = jnp.pad(sinks_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
    sinks_tile = jnp.broadcast_to(sinks_g, (b_sz, h_kv, 8, d))

    out_dtype = jnp.bfloat16 if apply_sink else jnp.float32

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(b_sz, h_kv),
        in_specs=[
            pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, D_REL), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((D_REL, REL_PROJ_ALIGNED_COLS), lambda b, kh, *_: (0, 0)),
            pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, d), lambda b, kh, *_: (b, kh, 0, 0)),
        ],
        scratch_shapes=[
            pltpu.VMEM((2, PAGE_SIZE, d), jnp.bfloat16),
            pltpu.VMEM((2, PAGE_SIZE, d), jnp.bfloat16),
            pltpu.VMEM((8, REL_PROJ_ALIGNED_COLS), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )

    kernel_fn = functools.partial(
        _rel_paged_near_decode_kernel,
        sm_scale=sm_scale,
        apply_sink=apply_sink,
    )

    out_pad, lse_pad = pl.pallas_call(
        kernel_fn,
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, d), out_dtype),
            jax.ShapeDtypeStruct((b_sz, h_kv, 8, d), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name="inkling2_v5p_rel_paged_near_decode",
    )(
        block_tables,
        seq_lens,
        q_g,
        r_g,
        rel_proj_rev_pad,
        gate_g,
        sinks_tile,
        k_cache,
        v_cache,
    )

    out = out_pad[:, :, :gqa, :].reshape(b_sz, h_q, d)
    if apply_sink:
        return out
    lse = lse_pad[:, :, :gqa, 0].reshape(b_sz, h_q)
    return out, lse
