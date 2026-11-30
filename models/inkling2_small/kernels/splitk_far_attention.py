"""Pallas TPU v5p MegaCore Split-K Long-Context Far-Context Attention & Fused Merge.

Ports Split-K FlashDecoding (`fattn_rel_decode_parts` + partial merge) from
`torad-llama.cpp/ggml/src/ggml-cuda/fattn-rel-decode.cuh` natively to TPU v5p MegaCore
(TP=4: 12 Q / 2 KV heads, gqa=6, D=128, d_rel=16, rel_extent=1024, page_size=128),
complementing `rel_paged_near_decode_pallas` and `far_paged_decode_pallas`:

  1. `choose_num_splits`:
     - Picks power-of-2 `num_splits in {1, 2, 4, 8, 16}` for `(B, max_seq_len, H_kv=2)` so
       low-batch long-context decode (e.g. `B=1, ctx=32K-128K` or `B=4, ctx=16K-64K`)
       saturates both TPU v5p TensorCores and full 2,765 GB/s HBM3 bandwidth without
       over-splitting tiny contexts.

  2. `far_paged_decode_splitk_pallas`:
     - `grid = (B, H_kv, num_splits)` with `dimension_semantics=("parallel", "parallel", "parallel")`
       so Mosaic distributes splits freely across v5p's dual TensorCores.
     - Evenly partitions far pages `[0, num_far_pages)` (`kv_pos <= seq_len - 1 - 1024`):
       `pages_per_split = ceil(num_far_pages / num_splits)`, `p_start = min(s * pages_per_split, num_far_pages)`,
       `p_end = min(s * pages_per_split + pages_per_split, num_far_pages)`.
     - Empty splits (`p_start >= p_end`, e.g. `seq_len <= 1024` or fewer far pages than
       splits) skip ALL KV DMAs and write `out_part = 0.0`, `lse_part = -inf`.
     - Active splits run double-buffered async HBM3 -> VMEM KV page prefetching
       (`2 x 128 x 128` bf16) with 6:1 GQA head reuse (padded to 8 sublanes = 1 native
       `(8, 128)` 4096 B f32 TPU tile), exact final-page boundary masking `kv_pos <= far_end`,
       and FP32 online FlashAttention accumulation.
     - Emits either clean public `(out_part (B, H_q, S, 128) f32, lse_part (B, H_q, S) f32)`
       or zero-reshape packed `(B, H_kv, S, 8, 128) f32` tiles (`return_packed=True`).

  3. `splitk_merge_gate_sink_pallas`:
     - Single Pallas TPU v5p kernel (`grid = (B, H_kv)`) reading `out_near (8, 128) f32`,
       `lse_near (8, 128) f32`, all `num_splits` far partials `(S, 8, 128)` f32 +
       `(S, 8, 128)` lse, `gate (8, 128)` bf16, `sinks (8, 128)` f32 in ONE VMEM pass
       (`scratch_shapes=[]`, `temp=0 B` on packed tiles).
     - Exact numerically stable two-pass multi-split FlashDecoding LSE reduction (zero
       `logaddexp`, zero `-inf` NaN when some or ALL splits are empty) fused directly with
       Inkling 2 gated attention sink `merged_out * sigmoid(gate) * sigmoid(merged_lse - sink)`
       emitting final gated `bf16` `(B, H_q, 128)`.

  4. `global_splitk_paged_decode_pallas`:
     - End-to-end 3-kernel global decode:
       `rel_paged_near_decode_pallas(..., apply_sink=False)` ->
       `far_paged_decode_splitk_pallas(..., return_packed=True)` ->
       `splitk_merge_gate_sink_pallas(...)`.
     - Accepts either raw `(16, 1024)` or pre-prepared `(16, 1152)` `rel_proj`.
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
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.ref.splitk_far_attention import (
    ALLOWED_NUM_SPLITS,
    choose_num_splits,
)
from models.inkling2_small.spec import D_REL, HEAD_DIM, KV_HEADS_PER_CHIP, REL_EXTENT

_EMPTY_LSE_THRESHOLD = -1e20


# ===========================================================================
# 1. Split-K Far-Context Paged Decode Kernel
# ===========================================================================
def _far_paged_decode_splitk_kernel(
    # SMEM scalar prefetch
    block_tables_smem,  # (B, max_pages) int32
    seq_lens_smem,      # (B,) int32
    # VMEM BlockSpec input
    q_ref,              # (8, 128) bf16
    # HBM paged KV caches (head-major per page for contiguous 32 KiB DMAs)
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    # VMEM BlockSpec outputs (exact 4096 B (8, 128) f32 tiles per split)
    out_part_ref,       # (8, 128) f32
    lse_part_ref,       # (8, 128) f32 (broadcast per-head LSE, -inf when split empty)
    # Scratch VMEM double buffers + DMA semaphores
    k_vmem,             # (2, 128, 128) bf16
    v_vmem,             # (2, 128, 128) bf16
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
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

    # Empty splits (p_start >= p_end) skip ALL KV DMAs and run 0 loop iterations.
    @pl.when(has_part)
    def _start_first():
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
        k_page = k_vmem[slot]  # (128, 128) bf16
        v_page = v_vmem[slot]  # (128, 128) bf16

        scores = (
            jax.lax.dot_general(
                q_tile,
                k_page,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            * sm_scale
        )

        # Exact boundary mask on final far page (kv_pos <= seq_len - 1 - 1024)
        page_start_pos = p_idx * PAGE_SIZE
        kv_pos = page_start_pos + col_offsets  # (128,) int32
        valid = kv_pos <= far_end
        scores = jnp.where(valid[None, :], scores, -1e30)

        # Online FlashAttention FP32 accumulation
        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp(m_prev - m_new)
        p_exp = jnp.where(valid[None, :], jnp.exp(scores - m_new), 0.0)
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)
        pv = jax.lax.dot_general(
            p_exp.astype(jnp.bfloat16),
            v_page,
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
    lse_part_col = jnp.where(has_part, m_final + jnp.log(safe_l), -jnp.inf)

    out_part_ref[...] = out_part
    lse_part_ref[...] = jnp.broadcast_to(lse_part_col, (8, HEAD_DIM))


def far_paged_decode_splitk_pallas(
    q: jax.Array,               # (B, H_q, 128) bf16
    k_cache: jax.Array,         # (num_pages, H_kv, 128, 128) bf16
    v_cache: jax.Array,         # (num_pages, H_kv, 128, 128) bf16
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    num_splits: int | None = None,
    scale: float | None = None,
    return_packed: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Pallas TPU v5p Split-K double-buffered far-context paged decode (`dist >= 1024`).

    Runs `grid = (B, H_kv, num_splits)` with all-parallel `dimension_semantics` so Mosaic
    schedules splits across both v5p TensorCores.

    Returns:
      - If `return_packed=False` (default):
        `(out_parts (B, H_q, num_splits, 128) f32, lse_parts (B, H_q, num_splits) f32)`.
      - If `return_packed=True` (zero-reshape handoff to `splitk_merge_gate_sink_pallas`):
        `(out_parts_pad (B, H_kv, num_splits, 8, 128) f32, lse_parts_pad (B, H_kv, num_splits, 8, 128) f32)`.
    """
    b_sz, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    if d != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
    if k_cache.shape[2] != PAGE_SIZE or v_cache.shape[2] != PAGE_SIZE:
        raise ValueError(f"Expected page_size={PAGE_SIZE}, got {k_cache.shape[2]}/{v_cache.shape[2]}")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    gqa = h_q // h_kv
    if gqa > 8:
        raise ValueError(f"Unsupported GQA ratio: gqa={gqa} > 8")

    if num_splits is None:
        num_splits = choose_num_splits(b_sz, block_tables.shape[1] * PAGE_SIZE, h_kv=h_kv)
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale
    pad_gqa = 8 - gqa

    q_g = q.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, d)
    if pad_gqa > 0:
        q_g = jnp.pad(q_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(b_sz, h_kv, num_splits),
        in_specs=[
            pl.BlockSpec((None, None, 8, d), lambda b, kh, s, *_: (b, kh, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec((None, None, None, 8, d), lambda b, kh, s, *_: (b, kh, s, 0, 0)),
            pl.BlockSpec((None, None, None, 8, d), lambda b, kh, s, *_: (b, kh, s, 0, 0)),
        ],
        scratch_shapes=[
            pltpu.VMEM((2, PAGE_SIZE, d), jnp.bfloat16),
            pltpu.VMEM((2, PAGE_SIZE, d), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )

    out_pad, lse_pad = pl.pallas_call(
        functools.partial(
            _far_paged_decode_splitk_kernel,
            num_splits=num_splits,
            sm_scale=sm_scale,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, 8, d), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, 8, d), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        ),
        name=f"inkling2_v5p_far_paged_decode_splitk_s{num_splits}",
    )(block_tables, seq_lens, q_g, k_cache, v_cache)

    if return_packed:
        return out_pad, lse_pad

    # Unpack (B, H_kv, S, 8, D) -> (B, H_q, S, D) and (B, H_q, S)
    out_parts = jnp.transpose(out_pad[:, :, :, :gqa, :], (0, 1, 3, 2, 4)).reshape(
        b_sz, h_q, num_splits, d
    )
    lse_parts = jnp.transpose(lse_pad[:, :, :, :gqa, 0], (0, 1, 3, 2)).reshape(
        b_sz, h_q, num_splits
    )
    return out_parts, lse_parts


# ===========================================================================
# 2. Fused Split-K Reduce + Near/Far LSE Merge + Gated Sink Kernel
# ===========================================================================
def _splitk_merge_gate_sink_kernel(
    out_near_ref,     # (8, 128) f32
    lse_near_ref,     # (8, 128) f32 (broadcast per-head near LSE)
    out_parts_ref,    # (num_splits, 8, 128) f32
    lse_parts_ref,    # (num_splits, 8, 128) f32 (broadcast per-head split LSE)
    gate_ref,         # (8, 128) bf16
    sinks_ref,        # (8, 128) f32 (broadcast per-head sink)
    out_ref,          # (8, 128) bf16
    *,
    num_splits: int,
):
    out_near = out_near_ref[...]  # (8, 128) f32
    lse_near = lse_near_ref[...]  # (8, 128) f32 (always finite: decode token is in near window)

    # Pass 1: find exact global max over near + all valid far splits (no logaddexp, no -inf NaN)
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

    # Pass 2: exact FlashDecoding weighted reduction across near + all valid far splits
    w_near = jnp.exp(lse_near - m_all)
    denom = w_near
    num = out_near * w_near
    if num_splits <= 16:
        for s in range(num_splits):
            lse_s = lse_parts_ref[s]
            out_s = out_parts_ref[s]
            valid_s = lse_s > _EMPTY_LSE_THRESHOLD
            lse_s_safe = jnp.where(valid_s, lse_s, m_all)
            w_s = jnp.where(valid_s, jnp.exp(lse_s_safe - m_all), 0.0)
            denom = denom + w_s
            num = num + jnp.where(valid_s, out_s * w_s, 0.0)
    else:
        def _sum_body(s, state):
            denom_curr, num_curr = state
            lse_s = lse_parts_ref[s]
            out_s = out_parts_ref[s]
            valid_s = lse_s > _EMPTY_LSE_THRESHOLD
            lse_s_safe = jnp.where(valid_s, lse_s, m_all)
            w_s = jnp.where(valid_s, jnp.exp(lse_s_safe - m_all), 0.0)
            return (
                denom_curr + w_s,
                num_curr + jnp.where(valid_s, out_s * w_s, 0.0),
            )

        denom, num = jax.lax.fori_loop(0, num_splits, _sum_body, (denom, num))

    merged_out = num / denom
    merged_lse = m_all + jnp.log(denom)

    # Fused Inkling 2 gated attention sink: merged_out * sigmoid(gate) * sigmoid(lse - sink)
    gate_f32 = gate_ref[...].astype(jnp.float32)
    sink_f32 = sinks_ref[...]
    gated = merged_out * jax.nn.sigmoid(gate_f32) * jax.nn.sigmoid(merged_lse - sink_f32)
    out_ref[...] = gated.astype(jnp.bfloat16)


def _infer_h_kv(h_q: int) -> int:
    """Infer H_kv from H_q (defaults to Inkling 2's 6:1 GQA when divisible by 6)."""
    if h_q % 6 == 0:
        return h_q // 6
    if h_q % KV_HEADS_PER_CHIP == 0 and (h_q // KV_HEADS_PER_CHIP) <= 8:
        return KV_HEADS_PER_CHIP
    for gqa in range(min(8, h_q), 0, -1):
        if h_q % gqa == 0:
            return h_q // gqa
    return h_q


def splitk_merge_gate_sink_pallas(
    out_near: jax.Array,      # (B, H_q, 128) OR packed (B, H_kv, 8, 128) f32
    lse_near: jax.Array,      # (B, H_q)      OR packed (B, H_kv, 8, 128) f32
    out_parts: jax.Array,     # (B, H_q, S, 128) OR packed (B, H_kv, S, 8, 128) f32
    lse_parts: jax.Array,     # (B, H_q, S)      OR packed (B, H_kv, S, 8, 128) f32
    gate: jax.Array,          # (B, H_q, 128) OR packed (B, H_kv, 8, 128) bf16
    sinks: jax.Array,         # (B, H_q)      OR packed (B, H_kv, 8, 128) f32
    *,
    h_kv: int | None = None,
    return_packed: bool = False,
) -> jax.Array:
    """Fused Pallas TPU v5p Split-K reduction + near/far LSE merge + gated attention sink.

    Accepts either:
      - Public shapes `(B, H_q, 128)`, `(B, H_q)`, `(B, H_q, S, 128)`, `(B, H_q, S)`
      - Pre-packed `(8, 128)` tiles `(B, H_kv, 8, 128)` / `(B, H_kv, S, 8, 128)` (zero
        intermediate reshapes/copies -> `temp = 0 B` when `return_packed=True`)
      - Hybrid: unpacked near/gate/sinks + pre-packed `out_parts`/`lse_parts` from
        `far_paged_decode_splitk_pallas(..., return_packed=True)`.

    Returns final gated `bf16` output `(B, H_q, 128)` (or `(B, H_kv, 8, 128)` if
    `return_packed=True`).
    """
    parts_packed = out_parts.ndim == 5
    near_packed = out_near.ndim == 4

    if parts_packed:
        if lse_parts.ndim != 5:
            raise ValueError(
                f"Expected packed lse_parts with ndim=5 matching out_parts, got {lse_parts.shape}"
            )
        b_sz, h_kv_parts, num_splits, pad_h, d = out_parts.shape
        if pad_h != 8 or d != HEAD_DIM:
            raise ValueError(f"Expected packed out_parts (..., 8, {HEAD_DIM}), got {out_parts.shape}")
        if lse_parts.shape != out_parts.shape:
            raise ValueError(
                f"Packed out_parts {out_parts.shape} and lse_parts {lse_parts.shape} must match"
            )
        if h_kv is not None and h_kv != h_kv_parts:
            raise ValueError(f"h_kv={h_kv} disagrees with packed out_parts H_kv={h_kv_parts}")
        h_kv = h_kv_parts
    elif out_parts.ndim == 4:
        b_sz, h_q_parts, num_splits, d = out_parts.shape
        if d != HEAD_DIM:
            raise ValueError(f"Expected head_dim={HEAD_DIM}, got {d}")
        if lse_parts.shape != (b_sz, h_q_parts, num_splits):
            raise ValueError(
                f"Expected lse_parts shape {(b_sz, h_q_parts, num_splits)}, got {lse_parts.shape}"
            )
        if h_kv is None:
            h_kv = _infer_h_kv(h_q_parts)
        if h_q_parts % h_kv != 0 or (h_q_parts // h_kv) > 8:
            raise ValueError(f"Unsupported GQA ratio: H_q={h_q_parts}, H_kv={h_kv}")
    else:
        raise ValueError(
            f"out_parts must have ndim 4 (unpacked) or 5 (packed), got {out_parts.shape}"
        )

    if near_packed:
        if out_near.shape != (b_sz, h_kv, 8, HEAD_DIM):
            raise ValueError(
                f"Expected packed out_near {(b_sz, h_kv, 8, HEAD_DIM)}, got {out_near.shape}"
            )
        if lse_near.shape != (b_sz, h_kv, 8, HEAD_DIM):
            raise ValueError(
                f"Expected packed lse_near {(b_sz, h_kv, 8, HEAD_DIM)}, got {lse_near.shape}"
            )
        if gate.shape != (b_sz, h_kv, 8, HEAD_DIM):
            raise ValueError(f"Expected packed gate {(b_sz, h_kv, 8, HEAD_DIM)}, got {gate.shape}")
        if sinks.shape != (b_sz, h_kv, 8, HEAD_DIM):
            raise ValueError(
                f"Expected packed sinks {(b_sz, h_kv, 8, HEAD_DIM)}, got {sinks.shape}"
            )
        out_near_pad = out_near.astype(jnp.float32)
        lse_near_pad = lse_near.astype(jnp.float32)
        gate_pad = gate.astype(jnp.bfloat16)
        sinks_pad = sinks.astype(jnp.float32)
        gqa = None
        h_q = None
    elif out_near.ndim == 3:
        b_n, h_q, d_n = out_near.shape
        if b_n != b_sz or d_n != HEAD_DIM:
            raise ValueError(f"out_near shape {out_near.shape} incompatible with batch={b_sz}, D={HEAD_DIM}")
        if h_q % h_kv != 0 or (h_q // h_kv) > 8:
            raise ValueError(f"Unsupported GQA ratio: H_q={h_q}, H_kv={h_kv}")
        gqa = h_q // h_kv
        pad_gqa = 8 - gqa

        out_near_g = out_near.astype(jnp.float32).reshape(b_sz, h_kv, gqa, HEAD_DIM)
        lse_near_g = lse_near.astype(jnp.float32).reshape(b_sz, h_kv, gqa, 1)
        gate_g = gate.astype(jnp.bfloat16).reshape(b_sz, h_kv, gqa, HEAD_DIM)
        sinks_g = sinks.astype(jnp.float32).reshape(b_sz, h_kv, gqa, 1)
        if pad_gqa > 0:
            out_near_g = jnp.pad(out_near_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
            lse_near_g = jnp.pad(lse_near_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
            gate_g = jnp.pad(gate_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
            sinks_g = jnp.pad(sinks_g, ((0, 0), (0, 0), (0, pad_gqa), (0, 0)))
        out_near_pad = out_near_g
        lse_near_pad = jnp.broadcast_to(lse_near_g, (b_sz, h_kv, 8, HEAD_DIM))
        gate_pad = gate_g
        sinks_pad = jnp.broadcast_to(sinks_g, (b_sz, h_kv, 8, HEAD_DIM))
    else:
        raise ValueError(f"out_near must have ndim 3 (unpacked) or 4 (packed), got {out_near.shape}")

    if parts_packed:
        out_parts_pad = out_parts.astype(jnp.float32)
        lse_parts_pad = lse_parts.astype(jnp.float32)
    else:
        gqa_p = out_parts.shape[1] // h_kv
        if gqa is not None and gqa_p != gqa:
            raise ValueError(f"out_parts H_q={out_parts.shape[1]} != out_near H_q={h_q}")
        pad_gqa_p = 8 - gqa_p
        op_g = jnp.transpose(
            out_parts.astype(jnp.float32).reshape(b_sz, h_kv, gqa_p, num_splits, HEAD_DIM),
            (0, 1, 3, 2, 4),
        )
        lp_g = jnp.transpose(
            lse_parts.astype(jnp.float32).reshape(b_sz, h_kv, gqa_p, num_splits),
            (0, 1, 3, 2),
        )[..., None]
        if pad_gqa_p > 0:
            op_g = jnp.pad(op_g, ((0, 0), (0, 0), (0, 0), (0, pad_gqa_p), (0, 0)))
            lp_g = jnp.pad(
                lp_g,
                ((0, 0), (0, 0), (0, 0), (0, pad_gqa_p), (0, 0)),
                constant_values=-jnp.inf,
            )
        out_parts_pad = op_g
        lse_parts_pad = jnp.broadcast_to(lp_g, (b_sz, h_kv, num_splits, 8, HEAD_DIM))

    out_pad = pl.pallas_call(
        functools.partial(_splitk_merge_gate_sink_kernel, num_splits=num_splits),
        out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.bfloat16),
        grid=(b_sz, h_kv),
        in_specs=[
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, num_splits, 8, HEAD_DIM), lambda b, kh: (b, kh, 0, 0, 0)),
            pl.BlockSpec((None, None, num_splits, 8, HEAD_DIM), lambda b, kh: (b, kh, 0, 0, 0)),
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh: (b, kh, 0, 0)),
            pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh: (b, kh, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, None, 8, HEAD_DIM), lambda b, kh: (b, kh, 0, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name=f"inkling2_v5p_splitk_merge_gate_sink_s{num_splits}",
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
    return out_pad[:, :, :gqa, :].reshape(b_sz, h_q, HEAD_DIM)


# ===========================================================================
# 3. End-to-End Global Split-K Paged Decode Wrapper
# ===========================================================================
def global_splitk_paged_decode_pallas(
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
    num_splits: int | None = None,
    scale: float | None = None,
) -> jax.Array:
    """Complete global-layer Split-K paged decode attention on TPU v5p MegaCore.

    Pipeline:
      1. `rel_paged_near_decode_pallas(..., apply_sink=False)` over near window (`dist < 1024`).
      2. `far_paged_decode_splitk_pallas(..., return_packed=True)` over far pages (`dist >= 1024`)
         across `grid = (B, H_kv, num_splits)` emitting packed `(B, H_kv, S, 8, 128)` f32 tiles.
      3. `splitk_merge_gate_sink_pallas(...)` fusing multi-split reduction + near/far LSE merge
         + Inkling 2 gated sink in ONE VMEM pass without intermediate partial reshapes.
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

    b_sz = q.shape[0]
    h_kv = k_cache.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits(b_sz, block_tables.shape[1] * PAGE_SIZE, h_kv=h_kv)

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
    out_parts_pad, lse_parts_pad = far_paged_decode_splitk_pallas(
        q,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        num_splits=num_splits,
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
    "choose_num_splits",
    "far_paged_decode_splitk_pallas",
    "global_splitk_paged_decode_pallas",
    "splitk_merge_gate_sink_pallas",
]
