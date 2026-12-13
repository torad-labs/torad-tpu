# cython: annotation_typing=False
"""Far-page split-K decode: DMA pipeline, launch variants and shared-prefix reduction."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.kernels.attention.common import (
    LOG2E,
    NEG_INF,
    _is_tpu_interpret_active,
    _mosaic_cparams,
    _should_use_pallas,
)
from torad_tpu.models.inkling2_small.config import HEAD_DIM


# ---------------------------------------------------------------------------
# Far-Page Split-K Pallas Kernel (Per-Split DMA + Shared Prefix)
# ---------------------------------------------------------------------------
def _extract_page_scales_3d(sc_4d: jax.Array, page_size: int) -> jax.Array:
    """Normalize `(num_pages, H_kv, 8, 128)` or `(num_pages, H_kv, 8, P)` into `(num_pages, H_kv, P)`."""
    if sc_4d.shape[-2] * sc_4d.shape[-1] == page_size:
        return sc_4d.reshape(*sc_4d.shape[:-2], page_size)
    return sc_4d[..., 0, :]


def _far_splitk_ref(
    q_padded: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    num_far_pages: jax.Array,
    *,
    num_splits: int,
    scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact pure-JAX reference matching Pallas BF16->FP32 MXU strided full-page far Split-K attention."""
    bsz, h_kv, q_pad, head_dim = q_padded.shape
    page_size = int(k_pages.shape[-2])
    max_pages = block_tables.shape[1]
    nfar_i32 = jnp.clip(num_far_pages.astype(jnp.int32), 0, max_pages)
    active_pps = jnp.maximum(jnp.int32(1), (jnp.max(nfar_i32) + num_splits - 1) // num_splits)
    scale_log2 = float(scale * LOG2E)
    q_bf16 = q_padded.astype(jnp.bfloat16)
    ks_3d = _extract_page_scales_3d(k_scales, page_size)
    vs_3d = _extract_page_scales_3d(v_scales, page_size)

    def _one_batch(q_b, bt_b, nfar_b):
        # q_b: (H_kv, q_pad, D) bf16, bt_b: (max_pages,) i32

        def _one_split(s_idx):
            def _step(p_idx, carry):
                gp = p_idx * num_splits + s_idx
                is_v = gp < nfar_b

                def _do_page(c):
                    m_prev, l_prev, acc_prev = c
                    safe_p = jnp.minimum(gp, max_pages - 1)
                    phys_p = bt_b[safe_p]

                    kp_bf16 = k_pages[phys_p].astype(jnp.bfloat16)
                    ks_f32 = ks_3d[phys_p].astype(jnp.float32)
                    logits2 = (
                        jnp.einsum("hqd,hpd->hqp", q_b, kp_bf16, preferred_element_type=jnp.float32)
                        * (ks_f32[:, None, :] * scale_log2)
                    )
                    p_max = jnp.max(logits2, axis=-1)
                    m_cand = jnp.maximum(m_prev, p_max)
                    alpha = jnp.exp2(m_prev - m_cand)
                    probs = jnp.exp2(logits2 - m_cand[:, :, None])

                    vs_f32 = vs_3d[phys_p].astype(jnp.float32)
                    probs_vs = (probs * vs_f32[:, None, :]).astype(jnp.bfloat16)
                    vp_bf16 = v_pages[phys_p].astype(jnp.bfloat16)
                    pv = jnp.einsum("hqp,hpd->hqd", probs_vs, vp_bf16, preferred_element_type=jnp.float32)

                    l_cand = l_prev * alpha + jnp.sum(probs, axis=-1)
                    acc_cand = acc_prev * alpha[:, :, None] + pv
                    return (m_cand, l_cand, acc_cand)

                return jax.lax.cond(is_v, _do_page, lambda c: c, carry)

            init_m = jnp.full((h_kv, q_pad), NEG_INF, dtype=jnp.float32)
            init_l = jnp.zeros((h_kv, q_pad), dtype=jnp.float32)
            init_a = jnp.zeros((h_kv, q_pad, head_dim), dtype=jnp.float32)
            m_out2, l_out, acc_out = jax.lax.fori_loop(0, active_pps, _step, (init_m, init_l, init_a))
            m_out = jnp.where(l_out > 0.0, m_out2 * (1.0 / LOG2E), NEG_INF)
            return acc_out, m_out, l_out

        return jax.vmap(_one_split)(jnp.arange(num_splits, dtype=jnp.int32))

    acc_s, m_s, l_s = jax.vmap(_one_batch)(q_bf16, block_tables.astype(jnp.int32), nfar_i32)
    # Shapes: (B, num_splits, H_kv, q_pad, D), (B, num_splits, H_kv, q_pad), (B, num_splits, H_kv, q_pad)
    return acc_s, m_s, l_s


# Ring-buffer & sub-tiling constants for TPU v5p Far-Page Decode/Split-K Pallas
# (MaxKernel run_22014e85 iter2: 2.26x geomean speedup on TPU v5p @ 215K-410K decode).
_FAR_NUM_DMA_SLOTS = 8          # Power-of-2 VMEM ring slots; index via `step & 7`
_FAR_DMA_SLOT_MASK = _FAR_NUM_DMA_SLOTS - 1
_FAR_PREFETCH_DEPTH = 6         # 6 pages (1.73 MiB) queued ahead; leaves 2 free slots per 2-page step
_FAR_SUB_PAGE_CHUNK = 256       # 256 tokens/chunk = 2 x (128, 128) MXU RHS tiles
_FAR_PIPELINED_MAX_Q_ROWS = 48  # Cross-chunk MXU/VALU pipelined fast path (peaks at <= 55 <= 64 VREGs)
_FAR_SEQ_MAX_Q_ROWS = 64        # Sequential chunk schedule for q_pad in {56, 64} (peaks at <= 60 <= 64 VREGs)
_FAR_MAX_Q_GROUP = 512          # Batch-folding cap for large q_pad > 512
_FAR_SMEM_MAX_BT_BYTES = 524288 # 512 KiB SMEM guard (< 1 MiB TPU v5p SMEM; single launch up to B=300 @ 432 pages)


def _select_far_sub_tiling(q_pad: int) -> tuple[int, int, bool, int]:
    """Selects `(q_aligned, sub_rows, use_pipelined, n_sub)` for VREG-spill-free execution."""
    if q_pad <= _FAR_PIPELINED_MAX_Q_ROWS:
        return q_pad, q_pad, True, 1
    if q_pad <= _FAR_SEQ_MAX_Q_ROWS:
        return q_pad, q_pad, False, 1
    if q_pad % _FAR_PIPELINED_MAX_Q_ROWS == 0:
        return q_pad, _FAR_PIPELINED_MAX_Q_ROWS, True, q_pad // _FAR_PIPELINED_MAX_Q_ROWS
    if q_pad % _FAR_SEQ_MAX_Q_ROWS == 0:
        return q_pad, _FAR_SEQ_MAX_Q_ROWS, False, q_pad // _FAR_SEQ_MAX_Q_ROWS
    q_aligned = ((q_pad + _FAR_PIPELINED_MAX_Q_ROWS - 1) // _FAR_PIPELINED_MAX_Q_ROWS) * _FAR_PIPELINED_MAX_Q_ROWS
    return q_aligned, _FAR_PIPELINED_MAX_Q_ROWS, True, q_aligned // _FAR_PIPELINED_MAX_Q_ROWS


def _max_far_batch_per_smem_launch(max_pages: int) -> int:
    """Computes max batch rows per Pallas launch so `(bt_i32, nfar_i32, layer_arr)` fit in SMEM."""
    bytes_per_seq = (max_pages + 1) * 4
    max_b = max(1, (_FAR_SMEM_MAX_BT_BYTES - 4) // bytes_per_seq)
    if max_b > 2 and (max_b % 2 != 0):
        max_b -= 1
    return max_b


def _can_use_far_pallas(head_dim: int, page_size: int, k_scales: jax.Array) -> bool:
    sc_w = int(k_scales.shape[-1])
    return (
        (head_dim % 128 == 0)
        and (page_size % 8 == 0)
        and (int(k_scales.shape[-2]) == 8)
        and (sc_w == page_size or (page_size == 1024 and sc_w == 128))
    )


def _build_far_cost_estimate(
    bsz: int,
    h_kv: int,
    q_pad: int,
    head_dim: int,
    page_size: int,
    max_pages: int,
    out_splits: int,
    kv_dtype: jnp.dtype,
) -> pl.CostEstimate:
    kv_bits = (
        jnp.iinfo(kv_dtype).bits
        if jnp.issubdtype(kv_dtype, jnp.integer)
        else jnp.finfo(kv_dtype).bits
    )
    kv_page_bytes = (page_size * head_dim * kv_bits) // 8
    far_flops = bsz * h_kv * max_pages * (4 * q_pad * page_size * head_dim + 6 * q_pad * page_size)
    far_trans = bsz * h_kv * max_pages * (q_pad * page_size + q_pad)
    far_bytes = (
        bsz * h_kv * max_pages * (2 * kv_page_bytes + 2 * 8 * page_size * 2)
        + bsz * h_kv * q_pad * head_dim * 2
        + bsz * out_splits * h_kv * (q_pad * head_dim + 2 * q_pad * 128) * 4
    )
    return pl.CostEstimate(
        flops=far_flops,
        transcendentals=far_trans,
        bytes_accessed=far_bytes,
    )


def _start_far_page_dma(
    k_hbm,
    v_hbm,
    ks_hbm,
    vs_hbm,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    dma_sem,
    layer_smem,
    phys_page,
    h_idx,
    slot,
    *,
    is_5d: bool,
) -> None:
    """Issues 4 async HBM -> VMEM page gathers (`K, V, K_scale, V_scale`) sharing `dma_sem.at[slot]`."""
    hbm_idx = (layer_smem[0], phys_page, h_idx) if is_5d else (phys_page, h_idx)
    pltpu.make_async_copy(k_hbm.at[hbm_idx], k_vmem.at[slot], dma_sem.at[slot]).start()
    pltpu.make_async_copy(v_hbm.at[hbm_idx], v_vmem.at[slot], dma_sem.at[slot]).start()
    pltpu.make_async_copy(ks_hbm.at[hbm_idx], ks_vmem.at[slot], dma_sem.at[slot]).start()
    pltpu.make_async_copy(vs_hbm.at[hbm_idx], vs_vmem.at[slot], dma_sem.at[slot]).start()


def _wait_far_page_dma(
    k_hbm,
    v_hbm,
    ks_hbm,
    vs_hbm,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    dma_sem,
    layer_smem,
    phys_page,
    h_idx,
    slot,
    *,
    is_5d: bool,
) -> None:
    """Waits on all 4 async HBM -> VMEM copies for `slot` before any VMEM -> VREG load."""
    hbm_idx = (layer_smem[0], phys_page, h_idx) if is_5d else (phys_page, h_idx)
    pltpu.make_async_copy(k_hbm.at[hbm_idx], k_vmem.at[slot], dma_sem.at[slot]).wait()
    pltpu.make_async_copy(v_hbm.at[hbm_idx], v_vmem.at[slot], dma_sem.at[slot]).wait()
    pltpu.make_async_copy(ks_hbm.at[hbm_idx], ks_vmem.at[slot], dma_sem.at[slot]).wait()
    pltpu.make_async_copy(vs_hbm.at[hbm_idx], vs_vmem.at[slot], dma_sem.at[slot]).wait()


def _vmem_sc_256(sc_vmem, slot: jax.Array, chunk_idx: int) -> jax.Array:
    """Load `(1, 256)` fp32 scales for `chunk_idx` (`256` tokens) from `(slots, 8, 128|P)` VMEM."""
    if sc_vmem.shape[-1] == 128:
        full = sc_vmem[slot, :, :].astype(jnp.float32)  # (8, 128) -> 1 VREG
        r0 = chunk_idx * 2
        return jnp.concatenate((full[r0 : r0 + 1, :], full[r0 + 1 : r0 + 2, :]), axis=1)
    start = chunk_idx * _FAR_SUB_PAGE_CHUNK
    stop = (chunk_idx + 1) * _FAR_SUB_PAGE_CHUNK
    return sc_vmem[slot, 0:1, start:stop].astype(jnp.float32)


def _qk_chunk_logits_256(
    q_tile: jax.Array,
    k_vmem,
    ks_vmem,
    slot: jax.Array,
    chunk_idx: int,
    scale_log2: float,
) -> jax.Array:
    """Computes scaled base-2 `Q @ K_c^T` logits for one 256-token KV sub-page chunk."""
    start = chunk_idx * _FAR_SUB_PAGE_CHUNK
    stop = (chunk_idx + 1) * _FAR_SUB_PAGE_CHUNK
    k_c = k_vmem[slot, start:stop, :].astype(jnp.bfloat16)
    raw_logits = jax.lax.dot_general(
        q_tile,
        k_c,
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    ks_c = _vmem_sc_256(ks_vmem, slot, chunk_idx) * scale_log2
    return raw_logits * ks_c


def _advance_pipelined_chunk_256(
    q_tile: jax.Array,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    cur_slot: jax.Array,
    cur_c: int,
    nxt_slot: jax.Array,
    nxt_c: int,
    logits_c: jax.Array,
    acc: jax.Array,
    m: jax.Array,
    l_lanes: jax.Array,
    scale_log2: float,
    sub_rows: int,
    head_dim: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Overlaps MXU `Q @ K_{next}^T` with VALU/EUP online softmax of `cur` and `P_{cur} @ V_{cur}`."""
    cur_start = cur_c * _FAR_SUB_PAGE_CHUNK
    cur_stop = (cur_c + 1) * _FAR_SUB_PAGE_CHUNK
    nxt_start = nxt_c * _FAR_SUB_PAGE_CHUNK
    nxt_stop = (nxt_c + 1) * _FAR_SUB_PAGE_CHUNK

    k_next = k_vmem[nxt_slot, nxt_start:nxt_stop, :].astype(jnp.bfloat16)
    raw_logits_next = jax.lax.dot_general(
        q_tile,
        k_next,
        dimension_numbers=(((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )

    lmax_128 = jnp.maximum(logits_c[:, :128], logits_c[:, 128:])
    chunk_max = jnp.broadcast_to(
        jnp.max(lmax_128, axis=1, keepdims=True),
        (sub_rows, 128),
    )
    m_new = jnp.maximum(m, chunk_max)
    alpha = jnp.exp2(m - m_new)
    probs_c = jnp.exp2(logits_c - jnp.tile(m_new, (1, 2)))

    alpha_acc = alpha if head_dim == 128 else alpha[:, 0:1]
    acc = acc * alpha_acc
    l_lanes = l_lanes * alpha + (probs_c[:, :128] + probs_c[:, 128:])
    m = m_new

    vs_c = _vmem_sc_256(vs_vmem, cur_slot, cur_c)
    p_bf16 = (probs_c * vs_c).astype(jnp.bfloat16)
    v_c = v_vmem[cur_slot, cur_start:cur_stop, :].astype(jnp.bfloat16)
    pv_c = jax.lax.dot_general(
        p_bf16,
        v_c,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )

    ks_next = _vmem_sc_256(ks_vmem, nxt_slot, nxt_c) * scale_log2
    logits_next = raw_logits_next * ks_next
    acc = acc + pv_c
    return logits_next, acc, m, l_lanes


def _finish_pipelined_chunk_256(
    v_vmem,
    vs_vmem,
    cur_slot: jax.Array,
    cur_c: int,
    logits_c: jax.Array,
    acc: jax.Array,
    m: jax.Array,
    l_lanes: jax.Array,
    sub_rows: int,
    head_dim: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Consumes the final prefetched `logits_c` of a 1-page or 2-page pipeline group."""
    cur_start = cur_c * _FAR_SUB_PAGE_CHUNK
    cur_stop = (cur_c + 1) * _FAR_SUB_PAGE_CHUNK

    lmax_128 = jnp.maximum(logits_c[:, :128], logits_c[:, 128:])
    chunk_max = jnp.broadcast_to(
        jnp.max(lmax_128, axis=1, keepdims=True),
        (sub_rows, 128),
    )
    m_new = jnp.maximum(m, chunk_max)
    alpha = jnp.exp2(m - m_new)
    probs_c = jnp.exp2(logits_c - jnp.tile(m_new, (1, 2)))

    alpha_acc = alpha if head_dim == 128 else alpha[:, 0:1]
    acc = acc * alpha_acc
    l_lanes = l_lanes * alpha + (probs_c[:, :128] + probs_c[:, 128:])
    m = m_new

    vs_c = _vmem_sc_256(vs_vmem, cur_slot, cur_c)
    p_bf16 = (probs_c * vs_c).astype(jnp.bfloat16)
    v_c = v_vmem[cur_slot, cur_start:cur_stop, :].astype(jnp.bfloat16)
    pv_c = jax.lax.dot_general(
        p_bf16,
        v_c,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    acc = acc + pv_c
    return acc, m, l_lanes


def _sequential_chunk_256(
    q_tile: jax.Array,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    slot: jax.Array,
    chunk_idx: int,
    acc: jax.Array,
    m: jax.Array,
    l_lanes: jax.Array,
    scale_log2: float,
    sub_rows: int,
    head_dim: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sequential `k_c -> logits_c -> softmax_c -> v_c` schedule for `48 < sub_rows <= 64` (<= 60 VREGs)."""
    logits_c = _qk_chunk_logits_256(q_tile, k_vmem, ks_vmem, slot, chunk_idx, scale_log2)
    return _finish_pipelined_chunk_256(
        v_vmem, vs_vmem, slot, chunk_idx, logits_c, acc, m, l_lanes, sub_rows, head_dim
    )


def _compute_fallback_page_subtile(
    q_tile: jax.Array,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    slot: jax.Array,
    acc: jax.Array,
    m: jax.Array,
    l_lanes: jax.Array,
    scale_log2: float,
    sub_rows: int,
    head_dim: int,
    page_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """General fallback when `page_size < 256` or `page_size % 256 != 0`."""
    k_tile = k_vmem[slot].astype(jnp.bfloat16)
    v_tile = v_vmem[slot].astype(jnp.bfloat16)
    if ks_vmem.shape[-1] == 128 and page_size == 1024:
        ks_full = ks_vmem[slot, :, :].astype(jnp.float32)
        vs_full = vs_vmem[slot, :, :].astype(jnp.float32)
        ks_tile = jnp.concatenate([ks_full[r : r + 1, :] for r in range(8)], axis=1) * scale_log2
        vs_tile = jnp.concatenate([vs_full[r : r + 1, :] for r in range(8)], axis=1)
    else:
        ks_tile = ks_vmem[slot, 0:1, :].astype(jnp.float32) * scale_log2
        vs_tile = vs_vmem[slot, 0:1, :].astype(jnp.float32)
    logits = (
        jax.lax.dot_general(
            q_tile,
            k_tile,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        * ks_tile
    )
    m_prev = m[:, 0:1]
    m_new_col = jnp.maximum(m_prev, jnp.max(logits, axis=1, keepdims=True))
    alpha_col = jnp.exp2(m_prev - m_new_col)
    probs = jnp.exp2(logits - m_new_col)
    pv = jax.lax.dot_general(
        (probs * vs_tile).astype(jnp.bfloat16),
        v_tile,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    acc = acc * alpha_col + pv
    l_new_col = l_lanes[:, 0:1] * alpha_col + jnp.sum(probs, axis=1, keepdims=True)
    m = jnp.broadcast_to(m_new_col, (sub_rows, 128))
    l_lanes = jnp.broadcast_to(l_new_col, (sub_rows, 128))
    return acc, m, l_lanes


def _compute_one_page_subtile(
    q_tile: jax.Array,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    slot: jax.Array,
    acc: jax.Array,
    m: jax.Array,
    l_lanes: jax.Array,
    *,
    scale_log2: float,
    sub_rows: int,
    head_dim: int,
    page_size: int,
    use_pipelined: bool,
    l_is_lane_partial: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Processes one ready KV page (`slot`) for one query sub-tile (`q_tile`)."""
    if not l_is_lane_partial:
        return _compute_fallback_page_subtile(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem, slot, acc, m, l_lanes, scale_log2, sub_rows, head_dim, page_size
        )
    if page_size == 1024 and _FAR_SUB_PAGE_CHUNK == 256 and use_pipelined:
        logits_c = _qk_chunk_logits_256(q_tile, k_vmem, ks_vmem, slot, 0, scale_log2)
        logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot, 0, slot, 1, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
        )
        logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot, 1, slot, 2, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
        )
        logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot, 2, slot, 3, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
        )
        return _finish_pipelined_chunk_256(
            v_vmem, vs_vmem, slot, 3, logits_c, acc, m, l_lanes, sub_rows, head_dim
        )
    if page_size == 1024 and _FAR_SUB_PAGE_CHUNK == 256 and not use_pipelined:
        acc, m, l_lanes = _sequential_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem, slot, 0, acc, m, l_lanes, scale_log2, sub_rows, head_dim
        )
        acc, m, l_lanes = _sequential_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem, slot, 1, acc, m, l_lanes, scale_log2, sub_rows, head_dim
        )
        acc, m, l_lanes = _sequential_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem, slot, 2, acc, m, l_lanes, scale_log2, sub_rows, head_dim
        )
        return _sequential_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem, slot, 3, acc, m, l_lanes, scale_log2, sub_rows, head_dim
        )
    if page_size >= _FAR_SUB_PAGE_CHUNK and page_size % _FAR_SUB_PAGE_CHUNK == 0:
        n_chunks = page_size // _FAR_SUB_PAGE_CHUNK
        if use_pipelined:
            logits_c = _qk_chunk_logits_256(q_tile, k_vmem, ks_vmem, slot, 0, scale_log2)
            for c in range(n_chunks - 1):
                logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
                    q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
                    slot, c, slot, c + 1, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
                )
            return _finish_pipelined_chunk_256(
                v_vmem, vs_vmem, slot, n_chunks - 1, logits_c, acc, m, l_lanes, sub_rows, head_dim
            )
        for c in range(n_chunks):
            acc, m, l_lanes = _sequential_chunk_256(
                q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem, slot, c, acc, m, l_lanes, scale_log2, sub_rows, head_dim
            )
        return acc, m, l_lanes
    return _compute_fallback_page_subtile(
        q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem, slot, acc, m, l_lanes, scale_log2, sub_rows, head_dim, page_size
    )


def _compute_two_pages_subtile(
    q_tile: jax.Array,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    slot0: jax.Array,
    slot1: jax.Array,
    acc: jax.Array,
    m: jax.Array,
    l_lanes: jax.Array,
    *,
    scale_log2: float,
    sub_rows: int,
    head_dim: int,
    page_size: int,
    use_pipelined: bool,
    l_is_lane_partial: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Processes two ready KV pages (`slot0`, `slot1` = 2,048 tokens) in one seamless 8-chunk pipeline."""
    if not l_is_lane_partial:
        acc, m, l_lanes = _compute_fallback_page_subtile(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem, slot0, acc, m, l_lanes,
            scale_log2, sub_rows, head_dim, page_size,
        )
        return _compute_fallback_page_subtile(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem, slot1, acc, m, l_lanes,
            scale_log2, sub_rows, head_dim, page_size,
        )
    if page_size == 1024 and _FAR_SUB_PAGE_CHUNK == 256 and use_pipelined:
        logits_c = _qk_chunk_logits_256(q_tile, k_vmem, ks_vmem, slot0, 0, scale_log2)
        logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot0, 0, slot0, 1, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
        )
        logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot0, 1, slot0, 2, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
        )
        logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot0, 2, slot0, 3, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
        )
        logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot0, 3, slot1, 0, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
        )
        logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot1, 0, slot1, 1, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
        )
        logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot1, 1, slot1, 2, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
        )
        logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot1, 2, slot1, 3, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
        )
        return _finish_pipelined_chunk_256(
            v_vmem, vs_vmem, slot1, 3, logits_c, acc, m, l_lanes, sub_rows, head_dim
        )
    if page_size >= _FAR_SUB_PAGE_CHUNK and page_size % _FAR_SUB_PAGE_CHUNK == 0 and use_pipelined:
        n_chunks = page_size // _FAR_SUB_PAGE_CHUNK
        logits_c = _qk_chunk_logits_256(q_tile, k_vmem, ks_vmem, slot0, 0, scale_log2)
        for c in range(n_chunks - 1):
            logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
                q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
                slot0, c, slot0, c + 1, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
            )
        logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot0, n_chunks - 1, slot1, 0, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
        )
        for c in range(n_chunks - 1):
            logits_c, acc, m, l_lanes = _advance_pipelined_chunk_256(
                q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
                slot1, c, slot1, c + 1, logits_c, acc, m, l_lanes, scale_log2, sub_rows, head_dim,
            )
        return _finish_pipelined_chunk_256(
            v_vmem, vs_vmem, slot1, n_chunks - 1, logits_c, acc, m, l_lanes, sub_rows, head_dim
        )
    acc, m, l_lanes = _compute_one_page_subtile(
        q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem, slot0, acc, m, l_lanes,
        scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
        page_size=page_size, use_pipelined=use_pipelined,
    )
    return _compute_one_page_subtile(
        q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem, slot1, acc, m, l_lanes,
        scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
        page_size=page_size, use_pipelined=use_pipelined,
    )


def _finalize_split_stats(
    m: jax.Array,
    l_lanes: jax.Array,
    *,
    sub_rows: int,
    l_is_lane_partial: bool,
) -> tuple[jax.Array, jax.Array]:
    """Performs the single deferred 128-lane XLU `sum` reduction and natural-log `m` conversion."""
    l_full_128 = (
        jnp.broadcast_to(jnp.sum(l_lanes, axis=1, keepdims=True), (sub_rows, 128))
        if l_is_lane_partial
        else l_lanes
    )
    m_nat_128 = jnp.where(
        l_full_128 > 0.0,
        m * (1.0 / LOG2E),
        NEG_INF,
    )
    return m_nat_128, l_full_128


def _maybe_prefetch_far_step(step_idx: int, total_steps: jax.Array, start_step_fn) -> None:
    @pl.when(jnp.int32(step_idx) < total_steps)
    def _pf():
        start_step_fn(jnp.int32(step_idx))


def _far_prefetch_prologue(total_steps: jax.Array, start_step_fn) -> None:
    """Conditionally prefetches stream steps `0 .. _FAR_PREFETCH_DEPTH - 1` when `< total_steps`."""
    for p in range(_FAR_PREFETCH_DEPTH):
        _maybe_prefetch_far_step(p, total_steps, start_step_fn)


def _run_multi_subtile_stream(
    n_pages: jax.Array,
    q_ref,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    acc_scrs,
    m_scrs,
    l_scrs,
    start_step_fn,
    wait_step_fn,
    *,
    n_sub: int,
    sub_rows: int,
    head_dim: int,
    page_size: int,
    scale_log2: float,
    use_pipelined: bool,
    l_is_lane_partial: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Executes the 8-slot 2-page-unrolled KV stream across `n_sub > 1` query sub-tiles in VMEM scratch."""
    _far_prefetch_prologue(n_pages, start_step_fn)

    for u in range(n_sub):
        acc_scrs[u][...] = jnp.zeros((sub_rows, head_dim), dtype=jnp.float32)
        m_scrs[u][...] = jnp.full((sub_rows, 128), NEG_INF, dtype=jnp.float32)
        l_scrs[u][...] = jnp.zeros((sub_rows, 128), dtype=jnp.float32)

    n_steady = jnp.maximum(n_pages - jnp.int32(_FAR_PREFETCH_DEPTH), jnp.int32(0))
    n_pairs = n_steady >> jnp.int32(1)
    even_end = n_pairs << jnp.int32(1)

    def _two_page_multi(pair_idx, _):
        s = pair_idx << jnp.int32(1)
        start_step_fn(s + jnp.int32(_FAR_PREFETCH_DEPTH))
        start_step_fn(s + jnp.int32(_FAR_PREFETCH_DEPTH + 1))
        wait_step_fn(s)
        wait_step_fn(s + jnp.int32(1))
        slot0 = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        slot1 = (s + jnp.int32(1)) & jnp.int32(_FAR_DMA_SLOT_MASK)
        for u in range(n_sub):
            q_u = q_ref[0, 0, u * sub_rows : (u + 1) * sub_rows, :]
            acc_u, m_u, l_u = _compute_two_pages_subtile(
                q_u, k_vmem, v_vmem, ks_vmem, vs_vmem,
                slot0, slot1, acc_scrs[u][...], m_scrs[u][...], l_scrs[u][...],
                scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
                page_size=page_size, use_pipelined=use_pipelined,
                l_is_lane_partial=l_is_lane_partial,
            )
            acc_scrs[u][...] = acc_u
            m_scrs[u][...] = m_u
            l_scrs[u][...] = l_u
        return None

    def _one_page_steady_multi(s, _):
        start_step_fn(s + jnp.int32(_FAR_PREFETCH_DEPTH))
        wait_step_fn(s)
        slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        for u in range(n_sub):
            q_u = q_ref[0, 0, u * sub_rows : (u + 1) * sub_rows, :]
            acc_u, m_u, l_u = _compute_one_page_subtile(
                q_u, k_vmem, v_vmem, ks_vmem, vs_vmem,
                slot, acc_scrs[u][...], m_scrs[u][...], l_scrs[u][...],
                scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
                page_size=page_size, use_pipelined=use_pipelined,
                l_is_lane_partial=l_is_lane_partial,
            )
            acc_scrs[u][...] = acc_u
            m_scrs[u][...] = m_u
            l_scrs[u][...] = l_u
        return None

    def _one_page_drain_multi(s, _):
        wait_step_fn(s)
        slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        for u in range(n_sub):
            q_u = q_ref[0, 0, u * sub_rows : (u + 1) * sub_rows, :]
            acc_u, m_u, l_u = _compute_one_page_subtile(
                q_u, k_vmem, v_vmem, ks_vmem, vs_vmem,
                slot, acc_scrs[u][...], m_scrs[u][...], l_scrs[u][...],
                scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
                page_size=page_size, use_pipelined=use_pipelined,
                l_is_lane_partial=l_is_lane_partial,
            )
            acc_scrs[u][...] = acc_u
            m_scrs[u][...] = m_u
            l_scrs[u][...] = l_u
        return None

    jax.lax.fori_loop(jnp.int32(0), n_pairs, _two_page_multi, None)
    jax.lax.fori_loop(even_end, n_steady, _one_page_steady_multi, None)
    jax.lax.fori_loop(n_steady, n_pages, _one_page_drain_multi, None)

    acc_parts = []
    m_parts = []
    l_parts = []
    for u in range(n_sub):
        m_nat_u, l_full_u = _finalize_split_stats(
            m_scrs[u][...],
            l_scrs[u][...],
            sub_rows=sub_rows,
            l_is_lane_partial=l_is_lane_partial,
        )
        acc_parts.append(acc_scrs[u][...])
        m_parts.append(m_nat_u)
        l_parts.append(l_full_u)
    return (
        jnp.concatenate(acc_parts, axis=0),
        jnp.concatenate(m_parts, axis=0),
        jnp.concatenate(l_parts, axis=0),
    )


def _decode_2d_grid(head_major: bool) -> tuple[jax.Array, jax.Array]:
    if head_major:
        return pl.program_id(1), pl.program_id(0)
    return pl.program_id(0), pl.program_id(1)


def _decode_splitk_grid(
    g0,
    g1,
    g2,
    *,
    split_across_cores: bool,
    head_major_splitk: bool,
):
    if split_across_cores:
        return 0, g1, g2 * 2 + g0
    if head_major_splitk:
        return g1, g0, g2
    return g0, g1, g2


def _far_nosplit_kernel(
    bt_smem,
    nfar_smem,
    layer_smem,
    q_ref,
    k_hbm,
    v_hbm,
    ks_hbm,
    vs_hbm,
    acc_out_ref,
    m_out_ref,
    l_out_ref,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    dma_sem,
    *scratches,
    is_5d: bool,
    head_major: bool,
    n_sub: int,
    sub_rows: int,
    head_dim: int,
    page_size: int,
    scale_log2: float,
    use_pipelined: bool,
    l_is_lane_partial: bool,
):
    """Single-split (`num_splits == 1`) 8-slot 2-page-pipelined paged attention kernel."""
    b, h = _decode_2d_grid(head_major)
    nfar = nfar_smem[b]

    def _start_step(s: jax.Array) -> None:
        slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        phys = bt_smem[b, s]
        _start_far_page_dma(
            k_hbm, v_hbm, ks_hbm, vs_hbm,
            k_vmem, v_vmem, ks_vmem, vs_vmem,
            dma_sem, layer_smem, phys, h, slot, is_5d=is_5d,
        )

    def _wait_step(s: jax.Array) -> None:
        slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        phys = bt_smem[b, s]
        _wait_far_page_dma(
            k_hbm, v_hbm, ks_hbm, vs_hbm,
            k_vmem, v_vmem, ks_vmem, vs_vmem,
            dma_sem, layer_smem, phys, h, slot, is_5d=is_5d,
        )

    if n_sub == 1:
        _far_prefetch_prologue(nfar, _start_step)
        q_tile = q_ref[0, 0, :, :]
        init_carry = (
            jnp.zeros((sub_rows, head_dim), dtype=jnp.float32),
            jnp.full((sub_rows, 128), NEG_INF, dtype=jnp.float32),
            jnp.zeros((sub_rows, 128), dtype=jnp.float32),
        )

        n_steady = jnp.maximum(nfar - jnp.int32(_FAR_PREFETCH_DEPTH), jnp.int32(0))
        n_pairs = n_steady >> jnp.int32(1)
        even_end = n_pairs << jnp.int32(1)

        def _two_page_step(pair_idx, carry):
            acc_c, m_c, l_c = carry
            s = pair_idx << jnp.int32(1)
            _start_step(s + jnp.int32(_FAR_PREFETCH_DEPTH))
            _start_step(s + jnp.int32(_FAR_PREFETCH_DEPTH + 1))
            _wait_step(s)
            _wait_step(s + jnp.int32(1))
            slot0 = s & jnp.int32(_FAR_DMA_SLOT_MASK)
            slot1 = (s + jnp.int32(1)) & jnp.int32(_FAR_DMA_SLOT_MASK)
            return _compute_two_pages_subtile(
                q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
                slot0, slot1, acc_c, m_c, l_c,
                scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
                page_size=page_size, use_pipelined=use_pipelined,
            )

        def _one_page_steady_step(s, carry):
            acc_c, m_c, l_c = carry
            _start_step(s + jnp.int32(_FAR_PREFETCH_DEPTH))
            _wait_step(s)
            slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
            return _compute_one_page_subtile(
                q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
                slot, acc_c, m_c, l_c,
                scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
                page_size=page_size, use_pipelined=use_pipelined,
            )

        def _one_page_drain_step(s, carry):
            acc_c, m_c, l_c = carry
            _wait_step(s)
            slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
            return _compute_one_page_subtile(
                q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
                slot, acc_c, m_c, l_c,
                scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
                page_size=page_size, use_pipelined=use_pipelined,
            )

        acc, m, l_lanes = jax.lax.fori_loop(jnp.int32(0), n_pairs, _two_page_step, init_carry)
        acc, m, l_lanes = jax.lax.fori_loop(even_end, n_steady, _one_page_steady_step, (acc, m, l_lanes))
        acc, m, l_lanes = jax.lax.fori_loop(n_steady, nfar, _one_page_drain_step, (acc, m, l_lanes))

        m_full_128, l_full_128 = _finalize_split_stats(
            m, l_lanes, sub_rows=sub_rows, l_is_lane_partial=l_is_lane_partial
        )
        acc_out_ref[0, 0] = acc
        m_out_ref[0, 0] = m_full_128
        l_out_ref[0, 0] = l_full_128
    else:
        acc_scrs = scratches[0:n_sub]
        m_scrs = scratches[n_sub : 2 * n_sub]
        l_scrs = scratches[2 * n_sub : 3 * n_sub]
        acc_cat, m_cat, l_cat = _run_multi_subtile_stream(
            nfar, q_ref, k_vmem, v_vmem, ks_vmem, vs_vmem,
            acc_scrs, m_scrs, l_scrs, _start_step, _wait_step,
            n_sub=n_sub, sub_rows=sub_rows, head_dim=head_dim, page_size=page_size,
            scale_log2=scale_log2, use_pipelined=use_pipelined, l_is_lane_partial=l_is_lane_partial,
        )
        acc_out_ref[0, 0] = acc_cat
        m_out_ref[0, 0] = m_cat
        l_out_ref[0, 0] = l_cat


def _far_fused_2split_kernel(
    bt_smem,
    nfar_smem,
    layer_smem,
    q_ref,
    k_hbm,
    v_hbm,
    ks_hbm,
    vs_hbm,
    acc_out_ref,
    m_out_ref,
    l_out_ref,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    dma_sem,
    acc0_scr,
    m0_scr,
    l0_scr,
    *,
    is_5d: bool,
    head_major: bool,
    sub_rows: int,
    head_dim: int,
    page_size: int,
    scale_log2: float,
    use_pipelined: bool,
    l_is_lane_partial: bool,
):
    """Fused 2-split (`num_splits == 2`) paged attention + exact FP32 online-softmax merge in VMEM."""
    b, h = _decode_2d_grid(head_major)
    nfar = nfar_smem[b]
    n0 = (nfar + jnp.int32(1)) >> jnp.int32(1)
    n_steady = jnp.maximum(nfar - jnp.int32(_FAR_PREFETCH_DEPTH), jnp.int32(0))

    def _logical_page(s: jax.Array) -> jax.Array:
        return jnp.where(
            s < n0,
            s << jnp.int32(1),
            ((s - n0) << jnp.int32(1)) + jnp.int32(1),
        )

    def _start_step(s: jax.Array) -> None:
        slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        phys = bt_smem[b, _logical_page(s)]
        _start_far_page_dma(
            k_hbm, v_hbm, ks_hbm, vs_hbm,
            k_vmem, v_vmem, ks_vmem, vs_vmem,
            dma_sem, layer_smem, phys, h, slot, is_5d=is_5d,
        )

    def _wait_step(s: jax.Array) -> None:
        slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        phys = bt_smem[b, _logical_page(s)]
        _wait_far_page_dma(
            k_hbm, v_hbm, ks_hbm, vs_hbm,
            k_vmem, v_vmem, ks_vmem, vs_vmem,
            dma_sem, layer_smem, phys, h, slot, is_5d=is_5d,
        )

    _far_prefetch_prologue(nfar, _start_step)

    q_tile = q_ref[0, 0, :, :]
    zero_acc = jnp.zeros((sub_rows, head_dim), dtype=jnp.float32)
    neg_inf_m = jnp.full((sub_rows, 128), NEG_INF, dtype=jnp.float32)
    zero_l = jnp.zeros((sub_rows, 128), dtype=jnp.float32)

    def _one_page_steady_step(s, carry):
        acc_c, m_c, l_c = carry
        _start_step(s + jnp.int32(_FAR_PREFETCH_DEPTH))
        _wait_step(s)
        slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        return _compute_one_page_subtile(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot, acc_c, m_c, l_c,
            scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
            page_size=page_size, use_pipelined=use_pipelined,
        )

    def _one_page_drain_step(s, carry):
        acc_c, m_c, l_c = carry
        _wait_step(s)
        slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        return _compute_one_page_subtile(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot, acc_c, m_c, l_c,
            scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
            page_size=page_size, use_pipelined=use_pipelined,
        )

    # Split 0: stream steps [0, n0) -> logical even pages 0, 2, ..., 2*(n0-1)
    s0_steady_end = jnp.minimum(n0, n_steady)
    s0_pairs = s0_steady_end >> jnp.int32(1)
    s0_even_end = s0_pairs << jnp.int32(1)

    def _s0_two_page_step(pair_idx, carry):
        acc_c, m_c, l_c = carry
        s = pair_idx << jnp.int32(1)
        _start_step(s + jnp.int32(_FAR_PREFETCH_DEPTH))
        _start_step(s + jnp.int32(_FAR_PREFETCH_DEPTH + 1))
        _wait_step(s)
        _wait_step(s + jnp.int32(1))
        slot0 = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        slot1 = (s + jnp.int32(1)) & jnp.int32(_FAR_DMA_SLOT_MASK)
        return _compute_two_pages_subtile(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot0, slot1, acc_c, m_c, l_c,
            scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
            page_size=page_size, use_pipelined=use_pipelined,
        )

    acc0, m0, l0_lanes = jax.lax.fori_loop(
        jnp.int32(0), s0_pairs, _s0_two_page_step, (zero_acc, neg_inf_m, zero_l)
    )
    acc0, m0, l0_lanes = jax.lax.fori_loop(
        s0_even_end, s0_steady_end, _one_page_steady_step, (acc0, m0, l0_lanes)
    )
    acc0, m0, l0_lanes = jax.lax.fori_loop(
        s0_steady_end, n0, _one_page_drain_step, (acc0, m0, l0_lanes)
    )

    m0_nat, l0 = _finalize_split_stats(
        m0, l0_lanes, sub_rows=sub_rows, l_is_lane_partial=l_is_lane_partial
    )
    acc0_scr[...] = acc0
    m0_scr[...] = m0_nat
    l0_scr[...] = l0

    # Split 1: stream steps [n0, nfar) -> logical odd pages 1, 3, ..., 2*(n1-1)+1
    s1_steady_end = jnp.maximum(n0, n_steady)
    s1_pairs = (s1_steady_end - n0) >> jnp.int32(1)
    s1_even_end = n0 + (s1_pairs << jnp.int32(1))

    def _s1_two_page_step(pair_idx, carry):
        acc_c, m_c, l_c = carry
        s = n0 + (pair_idx << jnp.int32(1))
        _start_step(s + jnp.int32(_FAR_PREFETCH_DEPTH))
        _start_step(s + jnp.int32(_FAR_PREFETCH_DEPTH + 1))
        _wait_step(s)
        _wait_step(s + jnp.int32(1))
        slot0 = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        slot1 = (s + jnp.int32(1)) & jnp.int32(_FAR_DMA_SLOT_MASK)
        return _compute_two_pages_subtile(
            q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
            slot0, slot1, acc_c, m_c, l_c,
            scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
            page_size=page_size, use_pipelined=use_pipelined,
        )

    acc1, m1, l1_lanes = jax.lax.fori_loop(
        jnp.int32(0), s1_pairs, _s1_two_page_step, (zero_acc, neg_inf_m, zero_l)
    )
    acc1, m1, l1_lanes = jax.lax.fori_loop(
        s1_even_end, s1_steady_end, _one_page_steady_step, (acc1, m1, l1_lanes)
    )
    acc1, m1, l1_lanes = jax.lax.fori_loop(
        s1_steady_end, nfar, _one_page_drain_step, (acc1, m1, l1_lanes)
    )

    m1_nat, l1 = _finalize_split_stats(
        m1, l1_lanes, sub_rows=sub_rows, l_is_lane_partial=l_is_lane_partial
    )

    acc0_reg = acc0_scr[...]
    m0_nat_reg = m0_scr[...]
    l0_reg = l0_scr[...]

    mf = jnp.maximum(m0_nat_reg, m1_nat)
    w0 = jnp.exp2((m0_nat_reg - mf) * LOG2E)
    w1 = jnp.exp2((m1_nat - mf) * LOG2E)
    l_full = l0_reg * w0 + l1 * w1
    w0_acc = w0 if head_dim == 128 else w0[:, 0:1]
    w1_acc = w1 if head_dim == 128 else w1[:, 0:1]
    out = acc0_reg * w0_acc + acc1 * w1_acc
    m_full = jnp.where(l_full > 0.0, mf, NEG_INF)

    acc_out_ref[0, 0] = out
    m_out_ref[0, 0] = m_full
    l_out_ref[0, 0] = l_full


def _far_splitk_kernel(
    bt_smem,
    nfar_smem,
    layer_smem,
    q_ref,
    k_hbm,
    v_hbm,
    ks_hbm,
    vs_hbm,
    acc_out_ref,
    m_out_ref,
    l_out_ref,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    dma_sem,
    *scratches,
    is_5d: bool,
    split_across_cores: bool,
    head_major_splitk: bool,
    num_splits: int,
    n_sub: int,
    sub_rows: int,
    head_dim: int,
    page_size: int,
    scale_log2: float,
    use_pipelined: bool,
    l_is_lane_partial: bool,
):
    """General `num_splits` strided Split-K kernel upgraded with 8-slot DMA, 2-page unrolling, & `l_lanes`."""
    b, h, split = _decode_splitk_grid(
        pl.program_id(0),
        pl.program_id(1),
        pl.program_id(2),
        split_across_cores=split_across_cores,
        head_major_splitk=head_major_splitk,
    )
    nfar = nfar_smem[b]
    rem_pages = jnp.maximum(nfar - split, jnp.int32(0))
    n_pages = jnp.where(
        split < num_splits,
        jax.lax.div(rem_pages + jnp.int32(num_splits - 1), jnp.int32(num_splits)),
        jnp.int32(0),
    )

    def _start_step(s: jax.Array) -> None:
        slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        phys = bt_smem[b, s * jnp.int32(num_splits) + split]
        _start_far_page_dma(
            k_hbm, v_hbm, ks_hbm, vs_hbm,
            k_vmem, v_vmem, ks_vmem, vs_vmem,
            dma_sem, layer_smem, phys, h, slot, is_5d=is_5d,
        )

    def _wait_step(s: jax.Array) -> None:
        slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
        phys = bt_smem[b, s * jnp.int32(num_splits) + split]
        _wait_far_page_dma(
            k_hbm, v_hbm, ks_hbm, vs_hbm,
            k_vmem, v_vmem, ks_vmem, vs_vmem,
            dma_sem, layer_smem, phys, h, slot, is_5d=is_5d,
        )

    if n_sub == 1:
        _far_prefetch_prologue(n_pages, _start_step)
        q_tile = q_ref[0, 0, :, :]
        init_carry = (
            jnp.zeros((sub_rows, head_dim), dtype=jnp.float32),
            jnp.full((sub_rows, 128), NEG_INF, dtype=jnp.float32),
            jnp.zeros((sub_rows, 128), dtype=jnp.float32),
        )

        n_steady = jnp.maximum(n_pages - jnp.int32(_FAR_PREFETCH_DEPTH), jnp.int32(0))
        n_pairs = n_steady >> jnp.int32(1)
        even_end = n_pairs << jnp.int32(1)

        def _two_page_step(pair_idx, carry):
            acc_c, m_c, l_c = carry
            s = pair_idx << jnp.int32(1)
            _start_step(s + jnp.int32(_FAR_PREFETCH_DEPTH))
            _start_step(s + jnp.int32(_FAR_PREFETCH_DEPTH + 1))
            _wait_step(s)
            _wait_step(s + jnp.int32(1))
            slot0 = s & jnp.int32(_FAR_DMA_SLOT_MASK)
            slot1 = (s + jnp.int32(1)) & jnp.int32(_FAR_DMA_SLOT_MASK)
            return _compute_two_pages_subtile(
                q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
                slot0, slot1, acc_c, m_c, l_c,
                scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
                page_size=page_size, use_pipelined=use_pipelined,
                l_is_lane_partial=l_is_lane_partial,
            )

        def _one_page_steady_step(s, carry):
            acc_c, m_c, l_c = carry
            _start_step(s + jnp.int32(_FAR_PREFETCH_DEPTH))
            _wait_step(s)
            slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
            return _compute_one_page_subtile(
                q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
                slot, acc_c, m_c, l_c,
                scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
                page_size=page_size, use_pipelined=use_pipelined,
                l_is_lane_partial=l_is_lane_partial,
            )

        def _one_page_drain_step(s, carry):
            acc_c, m_c, l_c = carry
            _wait_step(s)
            slot = s & jnp.int32(_FAR_DMA_SLOT_MASK)
            return _compute_one_page_subtile(
                q_tile, k_vmem, v_vmem, ks_vmem, vs_vmem,
                slot, acc_c, m_c, l_c,
                scale_log2=scale_log2, sub_rows=sub_rows, head_dim=head_dim,
                page_size=page_size, use_pipelined=use_pipelined,
                l_is_lane_partial=l_is_lane_partial,
            )

        acc, m, l_lanes = jax.lax.fori_loop(jnp.int32(0), n_pairs, _two_page_step, init_carry)
        acc, m, l_lanes = jax.lax.fori_loop(even_end, n_steady, _one_page_steady_step, (acc, m, l_lanes))
        acc, m, l_lanes = jax.lax.fori_loop(n_steady, n_pages, _one_page_drain_step, (acc, m, l_lanes))

        m_nat_128, l_full_128 = _finalize_split_stats(
            m, l_lanes, sub_rows=sub_rows, l_is_lane_partial=l_is_lane_partial
        )
        acc_out_ref[0, 0, 0] = acc
        m_out_ref[0, 0, 0] = m_nat_128
        l_out_ref[0, 0, 0] = l_full_128
    else:
        acc_scrs = scratches[0:n_sub]
        m_scrs = scratches[n_sub : 2 * n_sub]
        l_scrs = scratches[2 * n_sub : 3 * n_sub]
        acc_cat, m_cat, l_cat = _run_multi_subtile_stream(
            n_pages, q_ref, k_vmem, v_vmem, ks_vmem, vs_vmem,
            acc_scrs, m_scrs, l_scrs, _start_step, _wait_step,
            n_sub=n_sub, sub_rows=sub_rows, head_dim=head_dim, page_size=page_size,
            scale_log2=scale_log2, use_pipelined=use_pipelined, l_is_lane_partial=l_is_lane_partial,
        )
        acc_out_ref[0, 0, 0] = acc_cat
        m_out_ref[0, 0, 0] = m_cat
        l_out_ref[0, 0, 0] = l_cat


def _far_interpretation(interpret: bool) -> pltpu.InterpretParams | bool:
    if interpret and not _is_tpu_interpret_active():
        return pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    return False


def _far_nosplit_pallas(
    q_padded: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    num_far_pages: jax.Array,
    *,
    layer_idx: jax.Array | int | None = None,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
    n_valid_q_rows: jax.Array | int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Launches `_far_nosplit_kernel` directly emitting `(out, m_full, l_full)` for `num_splits == 1`."""
    is_5d = k_pages.ndim == 5
    if is_5d and layer_idx is None:
        raise ValueError("layer_idx must be provided when k_pages is 5D (L, num_pages, H_kv, P, D)")

    bsz, h_kv, q_rows, head_dim = q_padded.shape
    if q_rows <= 0:
        raise ValueError(f"q_padded.shape[2] must be positive, got {q_rows}")
    if q_rows % 8 != 0:
        q_pad8 = ((q_rows + 7) // 8) * 8
        q_in8 = jnp.pad(q_padded, ((0, 0), (0, 0), (0, q_pad8 - q_rows), (0, 0)))
        out8, m8, l8 = _far_nosplit_pallas(
            q_in8,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_tables,
            num_far_pages,
            layer_idx=layer_idx,
            scale=scale,
            n_valid_q_rows=n_valid_q_rows,
            interpret=interpret,
        )
        return out8[:, :, :q_rows, :], m8[:, :, :q_rows], l8[:, :, :q_rows]
    q_pad = q_rows

    if q_pad > _FAR_MAX_Q_GROUP:
        n_qg = (q_pad + _FAR_MAX_Q_GROUP - 1) // _FAR_MAX_Q_GROUP
        q_aligned = n_qg * _FAR_MAX_Q_GROUP
        q_in = (
            jnp.pad(q_padded, ((0, 0), (0, 0), (0, q_aligned - q_pad), (0, 0)))
            if q_aligned > q_pad
            else q_padded
        )
        q_tiled = q_in.reshape(bsz, h_kv, n_qg, _FAR_MAX_Q_GROUP, head_dim).transpose(0, 2, 1, 3, 4).reshape(
            bsz * n_qg, h_kv, _FAR_MAX_Q_GROUP, head_dim
        )
        bt_tiled = jnp.repeat(block_tables, n_qg, axis=0)
        if n_valid_q_rows is not None:
            group_starts = jnp.arange(n_qg, dtype=jnp.int32)[None, :] * _FAR_MAX_Q_GROUP
            nv_col = jnp.broadcast_to(
                jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(-1)[:, None],
                (bsz, n_qg),
            )
            nfar_tiled = jnp.where(
                group_starts < nv_col,
                jnp.asarray(num_far_pages, dtype=jnp.int32)[:, None],
                jnp.int32(0),
            ).reshape(bsz * n_qg)
        else:
            nfar_tiled = jnp.repeat(num_far_pages, n_qg, axis=0)
        out_t, m_t, l_t = _far_nosplit_pallas(
            q_tiled, k_pages, v_pages, k_scales, v_scales, bt_tiled, nfar_tiled,
            layer_idx=layer_idx, scale=scale,
            interpret=interpret,
        )
        out = out_t.reshape(bsz, n_qg, h_kv, _FAR_MAX_Q_GROUP, head_dim).transpose(0, 2, 1, 3, 4).reshape(
            bsz, h_kv, q_aligned, head_dim
        )[:, :, :q_pad, :]
        m_full = m_t.reshape(bsz, n_qg, h_kv, _FAR_MAX_Q_GROUP).transpose(0, 2, 1, 3).reshape(
            bsz, h_kv, q_aligned
        )[:, :, :q_pad]
        l_full = l_t.reshape(bsz, n_qg, h_kv, _FAR_MAX_Q_GROUP).transpose(0, 2, 1, 3).reshape(
            bsz, h_kv, q_aligned
        )[:, :, :q_pad]
        return out, m_full, l_full

    max_pages = block_tables.shape[1]
    max_b = _max_far_batch_per_smem_launch(max_pages)
    if bsz > max_b:
        outs, ms, ls = [], [], []
        nv_arr = (
            jnp.broadcast_to(jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(-1), (bsz,))
            if n_valid_q_rows is not None
            else None
        )
        for b_start in range(0, bsz, max_b):
            b_end = min(b_start + max_b, bsz)
            o_c, m_c, l_c = _far_nosplit_pallas(
                q_padded[b_start:b_end],
                k_pages,
                v_pages,
                k_scales,
                v_scales,
                block_tables[b_start:b_end],
                num_far_pages[b_start:b_end],
                layer_idx=layer_idx,
                scale=scale,
                n_valid_q_rows=(nv_arr[b_start:b_end] if nv_arr is not None else None),
                interpret=interpret,
            )
            outs.append(o_c)
            ms.append(m_c)
            ls.append(l_c)
        return jnp.concatenate(outs, axis=0), jnp.concatenate(ms, axis=0), jnp.concatenate(ls, axis=0)

    q_aligned, sub_rows, use_pipelined, n_sub = _select_far_sub_tiling(q_pad)
    if q_aligned > q_pad:
        q_in = jnp.pad(q_padded, ((0, 0), (0, 0), (0, q_aligned - q_pad), (0, 0)))
        out_a, m_a, l_a = _far_nosplit_pallas(
            q_in, k_pages, v_pages, k_scales, v_scales, block_tables, num_far_pages,
            layer_idx=layer_idx, scale=scale, n_valid_q_rows=n_valid_q_rows,
            interpret=interpret,
        )
        return out_a[:, :, :q_pad, :], m_a[:, :, :q_pad], l_a[:, :, :q_pad]

    if n_valid_q_rows is not None:
        nv_1d = jnp.broadcast_to(jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(-1), (bsz,))
        num_far_pages = jnp.where(nv_1d > 0, num_far_pages, jnp.int32(0))

    page_size = int(k_pages.shape[-2])
    l_is_lane_partial = page_size >= _FAR_SUB_PAGE_CHUNK and (page_size % _FAR_SUB_PAGE_CHUNK == 0)

    bt_i32 = block_tables.astype(jnp.int32)
    nfar_i32 = jnp.clip(num_far_pages.astype(jnp.int32), 0, max_pages)
    layer_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    q_bf16 = q_padded.astype(jnp.bfloat16)
    scale_log2 = float(scale * LOG2E)

    head_major = h_kv % 2 == 0
    grid_2d = (h_kv, bsz) if head_major else (bsz, h_kv)
    tile_idx = (lambda h, b, *_: (b, h, 0, 0)) if head_major else (lambda b, h, *_: (b, h, 0, 0))

    sc_w = int(k_scales.shape[-1])
    scratch_list = [
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, page_size, head_dim), k_pages.dtype),
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, page_size, head_dim), v_pages.dtype),
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, 8, sc_w), k_scales.dtype),
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, 8, sc_w), v_scales.dtype),
        pltpu.SemaphoreType.DMA((_FAR_NUM_DMA_SLOTS,)),
    ]
    if n_sub > 1:
        scratch_list.extend([pltpu.VMEM((sub_rows, head_dim), jnp.float32) for _ in range(n_sub)])
        scratch_list.extend([pltpu.VMEM((sub_rows, 128), jnp.float32) for _ in range(2 * n_sub)])

    bound_kernel = functools.partial(
        _far_nosplit_kernel,
        is_5d=is_5d,
        head_major=head_major,
        n_sub=n_sub,
        sub_rows=sub_rows,
        head_dim=head_dim,
        page_size=page_size,
        scale_log2=scale_log2,
        use_pipelined=use_pipelined,
        l_is_lane_partial=l_is_lane_partial,
    )

    out, m_128, l_128 = pl.pallas_call(
        bound_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((bsz, h_kv, q_pad, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bsz, h_kv, q_pad, 128), jnp.float32),
            jax.ShapeDtypeStruct((bsz, h_kv, q_pad, 128), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=grid_2d,
            in_specs=[
                pl.BlockSpec((1, 1, q_pad, head_dim), tile_idx, memory_space=pltpu.MemorySpace.VMEM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ],
            out_specs=(
                pl.BlockSpec((1, 1, q_pad, head_dim), tile_idx, memory_space=pltpu.MemorySpace.VMEM),
                pl.BlockSpec((1, 1, q_pad, 128), tile_idx, memory_space=pltpu.MemorySpace.VMEM),
                pl.BlockSpec((1, 1, q_pad, 128), tile_idx, memory_space=pltpu.MemorySpace.VMEM),
            ),
            scratch_shapes=scratch_list,
        ),
        interpret=_far_interpretation(interpret),
        compiler_params=_mosaic_cparams(("parallel", "parallel"), interpret=interpret, disable_semaphore_checks=True),
        cost_estimate=_build_far_cost_estimate(
            bsz, h_kv, q_pad, head_dim, page_size, max_pages, 1, k_pages.dtype
        ),
        name="inkling2_v5p_far_nosplit",
    )(bt_i32, nfar_i32, layer_arr, q_bf16, k_pages, v_pages, k_scales, v_scales)

    return out, m_128[..., 0], l_128[..., 0]


def _far_fused_2split_pallas(
    q_padded: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    num_far_pages: jax.Array,
    *,
    layer_idx: jax.Array | int | None = None,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
    n_valid_q_rows: jax.Array | int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Launches `_far_fused_2split_kernel` for `num_splits == 2` and `q_pad <= 64` (`B > 1` decode/verify)."""
    is_5d = k_pages.ndim == 5
    if is_5d and layer_idx is None:
        raise ValueError("layer_idx must be provided when k_pages is 5D (L, num_pages, H_kv, P, D)")

    bsz, h_kv, q_rows, head_dim = q_padded.shape
    if q_rows <= 0:
        raise ValueError(f"q_padded.shape[2] must be positive, got {q_rows}")
    if q_rows % 8 != 0:
        q_pad8 = ((q_rows + 7) // 8) * 8
        q_in8 = jnp.pad(q_padded, ((0, 0), (0, 0), (0, q_pad8 - q_rows), (0, 0)))
        out8, m8, l8 = _far_fused_2split_pallas(
            q_in8,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_tables,
            num_far_pages,
            layer_idx=layer_idx,
            scale=scale,
            n_valid_q_rows=n_valid_q_rows,
        )
        return out8[:, :, :q_rows, :], m8[:, :, :q_rows], l8[:, :, :q_rows]
    q_pad = q_rows
    if q_pad > _FAR_SEQ_MAX_Q_ROWS:
        raise ValueError(
            f"_far_fused_2split_pallas requires q_pad <= {_FAR_SEQ_MAX_Q_ROWS}, got {q_pad}"
        )

    max_pages = block_tables.shape[1]
    max_b = _max_far_batch_per_smem_launch(max_pages)
    if bsz > max_b:
        outs, ms, ls = [], [], []
        nv_arr = (
            jnp.broadcast_to(jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(-1), (bsz,))
            if n_valid_q_rows is not None
            else None
        )
        for b_start in range(0, bsz, max_b):
            b_end = min(b_start + max_b, bsz)
            o_c, m_c, l_c = _far_fused_2split_pallas(
                q_padded[b_start:b_end],
                k_pages,
                v_pages,
                k_scales,
                v_scales,
                block_tables[b_start:b_end],
                num_far_pages[b_start:b_end],
                layer_idx=layer_idx,
                scale=scale,
                n_valid_q_rows=(nv_arr[b_start:b_end] if nv_arr is not None else None),
            )
            outs.append(o_c)
            ms.append(m_c)
            ls.append(l_c)
        return jnp.concatenate(outs, axis=0), jnp.concatenate(ms, axis=0), jnp.concatenate(ls, axis=0)

    if n_valid_q_rows is not None:
        nv_1d = jnp.broadcast_to(jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(-1), (bsz,))
        num_far_pages = jnp.where(nv_1d > 0, num_far_pages, jnp.int32(0))

    page_size = int(k_pages.shape[-2])
    use_pipelined = q_pad <= _FAR_PIPELINED_MAX_Q_ROWS
    l_is_lane_partial = page_size >= _FAR_SUB_PAGE_CHUNK and (page_size % _FAR_SUB_PAGE_CHUNK == 0)

    bt_i32 = block_tables.astype(jnp.int32)
    nfar_i32 = jnp.clip(num_far_pages.astype(jnp.int32), 0, max_pages)
    layer_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    q_bf16 = q_padded.astype(jnp.bfloat16)
    scale_log2 = float(scale * LOG2E)

    head_major = h_kv % 2 == 0
    grid_2d = (h_kv, bsz) if head_major else (bsz, h_kv)
    tile_idx = (lambda h, b, *_: (b, h, 0, 0)) if head_major else (lambda b, h, *_: (b, h, 0, 0))

    sc_w = int(k_scales.shape[-1])
    scratch_list = [
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, page_size, head_dim), k_pages.dtype),
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, page_size, head_dim), v_pages.dtype),
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, 8, sc_w), k_scales.dtype),
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, 8, sc_w), v_scales.dtype),
        pltpu.SemaphoreType.DMA((_FAR_NUM_DMA_SLOTS,)),
        pltpu.VMEM((q_pad, head_dim), jnp.float32),
        pltpu.VMEM((q_pad, 128), jnp.float32),
        pltpu.VMEM((q_pad, 128), jnp.float32),
    ]

    bound_kernel = functools.partial(
        _far_fused_2split_kernel,
        is_5d=is_5d,
        head_major=head_major,
        sub_rows=q_pad,
        head_dim=head_dim,
        page_size=page_size,
        scale_log2=scale_log2,
        use_pipelined=use_pipelined,
        l_is_lane_partial=l_is_lane_partial,
    )

    out, m_128, l_128 = pl.pallas_call(
        bound_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((bsz, h_kv, q_pad, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bsz, h_kv, q_pad, 128), jnp.float32),
            jax.ShapeDtypeStruct((bsz, h_kv, q_pad, 128), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=grid_2d,
            in_specs=[
                pl.BlockSpec((1, 1, q_pad, head_dim), tile_idx, memory_space=pltpu.MemorySpace.VMEM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ],
            out_specs=(
                pl.BlockSpec((1, 1, q_pad, head_dim), tile_idx, memory_space=pltpu.MemorySpace.VMEM),
                pl.BlockSpec((1, 1, q_pad, 128), tile_idx, memory_space=pltpu.MemorySpace.VMEM),
                pl.BlockSpec((1, 1, q_pad, 128), tile_idx, memory_space=pltpu.MemorySpace.VMEM),
            ),
            scratch_shapes=scratch_list,
        ),
        compiler_params=_mosaic_cparams(("parallel", "parallel"), disable_semaphore_checks=True),
        cost_estimate=_build_far_cost_estimate(
            bsz, h_kv, q_pad, head_dim, page_size, max_pages, 1, k_pages.dtype
        ),
        name="inkling2_v5p_far_fused_2split",
    )(bt_i32, nfar_i32, layer_arr, q_bf16, k_pages, v_pages, k_scales, v_scales)

    return out, m_128[..., 0], l_128[..., 0]


def blockspec_far_splitk_pallas(
    q_padded: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    num_far_pages: jax.Array,
    *,
    layer_idx: jax.Array | int | None = None,
    num_splits: int = 16,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
    use_pallas: bool | None = None,
    n_valid_q_rows: jax.Array | int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Strided Split-K paged attention returning `(acc_s, m_s, l_s)` with `num_splits` at axis 1.

    Upgraded with the TPU v5p 8-slot async DMA ring (`_FAR_PREFETCH_DEPTH = 6`), 2-page unrolled
    cross-page MXU/VALU software pipelining, XLU-free lane-parallel `l_lanes` accumulation, and
    Megacore `H_kv` grid partitioning (`_far_nosplit_pallas` fast path when `num_splits == 1`).
    """
    is_5d = k_pages.ndim == 5
    if is_5d and layer_idx is None:
        raise ValueError("layer_idx must be provided when k_pages is 5D (L, num_pages, H_kv, P, D)")

    bsz, h_kv, q_rows, head_dim = q_padded.shape
    if q_rows <= 0:
        raise ValueError(f"q_padded.shape[2] must be positive, got {q_rows}")

    if q_rows > _FAR_MAX_Q_GROUP:
        n_qg = (q_rows + _FAR_MAX_Q_GROUP - 1) // _FAR_MAX_Q_GROUP
        q_aligned = n_qg * _FAR_MAX_Q_GROUP
        q_in = (
            jnp.pad(q_padded, ((0, 0), (0, 0), (0, q_aligned - q_rows), (0, 0)))
            if q_aligned > q_rows
            else q_padded
        )
        q_tiled = q_in.reshape(bsz, h_kv, n_qg, _FAR_MAX_Q_GROUP, head_dim).transpose(0, 2, 1, 3, 4).reshape(
            bsz * n_qg, h_kv, _FAR_MAX_Q_GROUP, head_dim
        )
        bt_tiled = jnp.repeat(block_tables, n_qg, axis=0)
        if n_valid_q_rows is not None:
            group_starts = jnp.arange(n_qg, dtype=jnp.int32)[None, :] * _FAR_MAX_Q_GROUP
            nv_col = jnp.broadcast_to(
                jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(-1)[:, None],
                (bsz, n_qg),
            )
            nfar_tiled = jnp.where(
                group_starts < nv_col,
                jnp.asarray(num_far_pages, dtype=jnp.int32)[:, None],
                jnp.int32(0),
            ).reshape(bsz * n_qg)
        else:
            nfar_tiled = jnp.repeat(num_far_pages, n_qg, axis=0)
        acc_t, m_t, l_t = blockspec_far_splitk_pallas(
            q_tiled, k_pages, v_pages, k_scales, v_scales, bt_tiled, nfar_tiled,
            layer_idx=layer_idx, num_splits=num_splits, scale=scale, use_pallas=use_pallas,
            interpret=interpret,
        )
        acc_s = acc_t.reshape(bsz, n_qg, num_splits, h_kv, _FAR_MAX_Q_GROUP, head_dim).transpose(0, 2, 3, 1, 4, 5).reshape(
            bsz, num_splits, h_kv, q_aligned, head_dim
        )[:, :, :, :q_rows, :]
        m_s = m_t.reshape(bsz, n_qg, num_splits, h_kv, _FAR_MAX_Q_GROUP).transpose(0, 2, 3, 1, 4).reshape(
            bsz, num_splits, h_kv, q_aligned
        )[:, :, :, :q_rows]
        l_s = l_t.reshape(bsz, n_qg, num_splits, h_kv, _FAR_MAX_Q_GROUP).transpose(0, 2, 3, 1, 4).reshape(
            bsz, num_splits, h_kv, q_aligned
        )[:, :, :, :q_rows]
        return acc_s, m_s, l_s

    page_size = int(k_pages.shape[-2])
    eff_pallas = _should_use_pallas(use_pallas, interpret=interpret) and _can_use_far_pallas(head_dim, page_size, k_scales)

    if not eff_pallas:
        if n_valid_q_rows is not None:
            nv_1d = jnp.broadcast_to(jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(-1), (bsz,))
            num_far_pages = jnp.where(nv_1d > 0, num_far_pages, jnp.int32(0))
        kp = k_pages[layer_idx] if is_5d else k_pages
        vp = v_pages[layer_idx] if is_5d else v_pages
        ks = k_scales[layer_idx] if is_5d else k_scales
        vs = v_scales[layer_idx] if is_5d else v_scales
        return _far_splitk_ref(
            q_padded, kp, vp, ks, vs, block_tables, num_far_pages,
            num_splits=num_splits, scale=scale,
        )

    if q_rows % 8 != 0:
        q_pad8 = ((q_rows + 7) // 8) * 8
        q_in8 = jnp.pad(q_padded, ((0, 0), (0, 0), (0, q_pad8 - q_rows), (0, 0)))
        acc8, m8, l8 = blockspec_far_splitk_pallas(
            q_in8,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_tables,
            num_far_pages,
            layer_idx=layer_idx,
            num_splits=num_splits,
            scale=scale,
            use_pallas=True,
            n_valid_q_rows=n_valid_q_rows,
            interpret=interpret,
        )
        return acc8[:, :, :, :q_rows, :], m8[:, :, :, :q_rows], l8[:, :, :, :q_rows]
    q_pad = q_rows

    if num_splits == 1:
        out_1, m_1, l_1 = _far_nosplit_pallas(
            q_padded,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_tables,
            num_far_pages,
            layer_idx=layer_idx,
            scale=scale,
            n_valid_q_rows=n_valid_q_rows,
            interpret=interpret,
        )
        return out_1[:, None, :, :, :], m_1[:, None, :, :], l_1[:, None, :, :]

    max_pages = block_tables.shape[1]
    max_b = _max_far_batch_per_smem_launch(max_pages)
    if bsz > max_b:
        accs, ms, ls = [], [], []
        nv_arr = (
            jnp.broadcast_to(jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(-1), (bsz,))
            if n_valid_q_rows is not None
            else None
        )
        for b_start in range(0, bsz, max_b):
            b_end = min(b_start + max_b, bsz)
            a_c, m_c, l_c = blockspec_far_splitk_pallas(
                q_padded[b_start:b_end],
                k_pages,
                v_pages,
                k_scales,
                v_scales,
                block_tables[b_start:b_end],
                num_far_pages[b_start:b_end],
                layer_idx=layer_idx,
                num_splits=num_splits,
                scale=scale,
                use_pallas=True,
                n_valid_q_rows=(nv_arr[b_start:b_end] if nv_arr is not None else None),
                interpret=interpret,
            )
            accs.append(a_c)
            ms.append(m_c)
            ls.append(l_c)
        return jnp.concatenate(accs, axis=0), jnp.concatenate(ms, axis=0), jnp.concatenate(ls, axis=0)

    use_subpage_256 = (
        (k_pages.dtype == jnp.int8)
        and (q_pad <= _FAR_SEQ_MAX_Q_ROWS)
        and (num_splits <= 2)
        and (page_size >= _FAR_SUB_PAGE_CHUNK)
        and (page_size % _FAR_SUB_PAGE_CHUNK == 0)
    )
    if use_subpage_256:
        q_aligned, sub_rows, use_pipelined, n_sub = _select_far_sub_tiling(q_pad)
    else:
        sub_q_tile = 128
        q_aligned = q_pad if q_pad <= sub_q_tile else (((q_pad + sub_q_tile - 1) // sub_q_tile) * sub_q_tile)
        n_sub = 1 if q_aligned <= sub_q_tile else (q_aligned // sub_q_tile)
        sub_rows = q_aligned if n_sub == 1 else sub_q_tile
        use_pipelined = False

    if q_aligned > q_pad:
        q_in = jnp.pad(q_padded, ((0, 0), (0, 0), (0, q_aligned - q_pad), (0, 0)))
        acc_a, m_a, l_a = blockspec_far_splitk_pallas(
            q_in,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_tables,
            num_far_pages,
            layer_idx=layer_idx,
            num_splits=num_splits,
            scale=scale,
            use_pallas=True,
            n_valid_q_rows=n_valid_q_rows,
            interpret=interpret,
        )
        return acc_a[:, :, :, :q_pad, :], m_a[:, :, :, :q_pad], l_a[:, :, :, :q_pad]

    if n_valid_q_rows is not None:
        nv_1d = jnp.broadcast_to(jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(-1), (bsz,))
        num_far_pages = jnp.where(nv_1d > 0, num_far_pages, jnp.int32(0))

    l_is_lane_partial = use_subpage_256

    bt_i32 = block_tables.astype(jnp.int32)
    nfar_i32 = jnp.clip(num_far_pages.astype(jnp.int32), 0, max_pages)
    layer_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    q_bf16 = q_padded.astype(jnp.bfloat16)
    scale_log2 = float(scale * LOG2E)

    split_across_cores = bsz == 1 and num_splits > 1
    splits_per_core = (num_splits + 1) // 2 if split_across_cores else num_splits
    out_splits = 2 * splits_per_core if split_across_cores else num_splits
    head_major_splitk = (not split_across_cores) and (h_kv % 2 == 0)

    if split_across_cores:
        grid_3d = (2, h_kv, splits_per_core)
    elif head_major_splitk:
        grid_3d = (h_kv, bsz, splits_per_core)
    else:
        grid_3d = (bsz, h_kv, splits_per_core)

    def _q_idx(g0, g1, g2, *_):
        b, h, _ = _decode_splitk_grid(
            g0, g1, g2, split_across_cores=split_across_cores, head_major_splitk=head_major_splitk
        )
        return b, h, 0, 0

    def _out_idx(g0, g1, g2, *_):
        b, h, s = _decode_splitk_grid(
            g0, g1, g2, split_across_cores=split_across_cores, head_major_splitk=head_major_splitk
        )
        return b, s, h, 0, 0

    sc_w = int(k_scales.shape[-1])
    scratch_list = [
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, page_size, head_dim), k_pages.dtype),
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, page_size, head_dim), v_pages.dtype),
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, 8, sc_w), k_scales.dtype),
        pltpu.VMEM((_FAR_NUM_DMA_SLOTS, 8, sc_w), v_scales.dtype),
        pltpu.SemaphoreType.DMA((_FAR_NUM_DMA_SLOTS,)),
    ]
    if n_sub > 1:
        scratch_list.extend([pltpu.VMEM((sub_rows, head_dim), jnp.float32) for _ in range(n_sub)])
        scratch_list.extend([pltpu.VMEM((sub_rows, 128), jnp.float32) for _ in range(2 * n_sub)])

    bound_kernel = functools.partial(
        _far_splitk_kernel,
        is_5d=is_5d,
        split_across_cores=split_across_cores,
        head_major_splitk=head_major_splitk,
        num_splits=num_splits,
        n_sub=n_sub,
        sub_rows=sub_rows,
        head_dim=head_dim,
        page_size=page_size,
        scale_log2=scale_log2,
        use_pipelined=use_pipelined,
        l_is_lane_partial=l_is_lane_partial,
    )

    acc_s, m_s_128, l_s_128 = pl.pallas_call(
        bound_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((bsz, out_splits, h_kv, q_pad, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bsz, out_splits, h_kv, q_pad, 128), jnp.float32),
            jax.ShapeDtypeStruct((bsz, out_splits, h_kv, q_pad, 128), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=grid_3d,
            in_specs=[
                pl.BlockSpec((1, 1, q_pad, head_dim), _q_idx, memory_space=pltpu.MemorySpace.VMEM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ],
            out_specs=(
                pl.BlockSpec((1, 1, 1, q_pad, head_dim), _out_idx, memory_space=pltpu.MemorySpace.VMEM),
                pl.BlockSpec((1, 1, 1, q_pad, 128), _out_idx, memory_space=pltpu.MemorySpace.VMEM),
                pl.BlockSpec((1, 1, 1, q_pad, 128), _out_idx, memory_space=pltpu.MemorySpace.VMEM),
            ),
            scratch_shapes=scratch_list,
        ),
        interpret=_far_interpretation(interpret),
        compiler_params=_mosaic_cparams(("parallel", "parallel", "parallel"), interpret=interpret, disable_semaphore_checks=True),
        cost_estimate=_build_far_cost_estimate(
            bsz, h_kv, q_pad, head_dim, page_size, max_pages, num_splits, k_pages.dtype
        ),
        name="inkling2_v5p_far_splitk",
    )(bt_i32, nfar_i32, layer_arr, q_bf16, k_pages, v_pages, k_scales, v_scales)

    return acc_s[:, :num_splits], m_s_128[:, :num_splits, ..., 0], l_s_128[:, :num_splits, ..., 0]


def far_decode_merged_pallas(
    q_padded: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    num_far_pages: jax.Array,
    *,
    layer_idx: jax.Array | int | None = None,
    num_splits: int | None = None,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
    use_pallas: bool | None = None,
    n_valid_q_rows: jax.Array | int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Merged Far-Page decode/verify paged attention returning `(out, m_full, l_full)` directly.

    Dispatches to the hardware-verified TPU v5p winners (`2.26x` geomean @ 215K-410K decode):
      - `_far_nosplit_pallas` when `num_splits == 1` (e.g. `B == 1`)
      - `_far_fused_2split_pallas` when `num_splits == 2` and `q_aligned <= 64` (e.g. `B > 1` decode/verify),
        fusing Split 0 + Split 1 + exact FP32 online-softmax merge in VMEM with zero Split-K HBM partials
      - `blockspec_far_splitk_pallas` + exact FP32 online-softmax merge otherwise (or non-TPU fallback).
    Supports arbitrary positive `q_rows` (auto-padding to a multiple of 8 and slicing back), both 4D and 5D
    KV pools, `num_far_pages == 0` rows, and NaN-poisoned unused physical pages.
    """
    is_5d = k_pages.ndim == 5
    if is_5d and layer_idx is None:
        raise ValueError("layer_idx must be provided when k_pages is 5D (L, num_pages, H_kv, P, D)")

    bsz, h_kv, q_rows, head_dim = q_padded.shape
    if q_rows <= 0:
        raise ValueError(f"q_padded.shape[2] must be positive, got {q_rows}")
    max_pages = int(block_tables.shape[1])
    eff_splits = (
        (1 if bsz == 1 else min(2, max(1, max_pages)))
        if num_splits is None
        else int(num_splits)
    )
    page_size = int(k_pages.shape[-2])
    eff_pallas = _should_use_pallas(use_pallas) and _can_use_far_pallas(head_dim, page_size, k_scales)
    q_pad8 = ((q_rows + 7) // 8) * 8

    if eff_pallas and eff_splits == 1:
        return _far_nosplit_pallas(
            q_padded,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_tables,
            num_far_pages,
            layer_idx=layer_idx,
            scale=scale,
            n_valid_q_rows=n_valid_q_rows,
        )

    if (
        eff_pallas
        and eff_splits == 2
        and (h_kv % 2 == 0 or bsz % 2 == 0)
        and q_pad8 <= _FAR_SEQ_MAX_Q_ROWS
    ):
        return _far_fused_2split_pallas(
            q_padded,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_tables,
            num_far_pages,
            layer_idx=layer_idx,
            scale=scale,
            n_valid_q_rows=n_valid_q_rows,
        )

    acc_s, m_s_raw, l_s_raw = blockspec_far_splitk_pallas(
        q_padded,
        k_pages,
        v_pages,
        k_scales,
        v_scales,
        block_tables,
        num_far_pages,
        layer_idx=layer_idx,
        num_splits=eff_splits,
        scale=scale,
        use_pallas=use_pallas,
        n_valid_q_rows=n_valid_q_rows,
    )
    mf = jnp.max(m_s_raw, axis=1)
    ws = jnp.exp2((m_s_raw - mf[:, None, :, :]) * LOG2E)
    l_full = jnp.sum(l_s_raw * ws, axis=1)
    out = jnp.sum(acc_s * ws[:, :, :, :, None], axis=1)
    m_full = jnp.where(l_full > 0.0, mf, NEG_INF)
    return out, m_full, l_full


def blockspec_shared_prefix_splitk_pallas(
    q_h: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    shared_block_table: jax.Array,
    num_shared_pages: jax.Array | int,
    *,
    layer_idx: jax.Array | int | None = None,
    num_splits: int = 16,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Batch-grouped shared-prefix Split-K attention reading shared far pages from HBM3 ONCE.

    Stacks all `B` sequences' grouped queries `(B, H_kv, q_grp, D)` into `(1, H_kv, B * q_grp, D)`
    (automatically tiled into `128`-row MXU tiles by `blockspec_far_splitk_pallas`), attends once
    against `shared_block_table[:num_shared_pages]`, and returns merged `(acc, m, l)` per sequence.

    Args:
        q_h: `(B, H_kv, q_grp, HEAD_DIM)` bf16/f32
        shared_block_table: `(max_pages,)` or `(1, max_pages)` `int32`
        num_shared_pages: scalar `int` or `int32` array (`<= max_pages`)
    Returns:
        `(acc_shared, m_shared, l_shared)` with shapes `(B, H_kv, q_grp, D)`, `(B, H_kv, q_grp)`, `(B, H_kv, q_grp)`.
    """
    bsz, h_kv, q_grp, head_dim = q_h.shape
    total_q = bsz * q_grp
    q_sh_pad = ((total_q + 7) // 8) * 8
    q_stacked = q_h.transpose(1, 0, 2, 3).reshape(1, h_kv, total_q, head_dim)
    if q_sh_pad > total_q:
        q_stacked = jnp.pad(q_stacked, ((0, 0), (0, 0), (0, q_sh_pad - total_q), (0, 0)))

    bt_1 = shared_block_table[None, :] if shared_block_table.ndim == 1 else shared_block_table[:1]
    nsh_1 = jnp.asarray(num_shared_pages, dtype=jnp.int32).reshape(1)

    a_s, m_s_raw, l_s_raw = blockspec_far_splitk_pallas(
        q_stacked, k_pages, v_pages, k_scales, v_scales, bt_1, nsh_1,
        layer_idx=layer_idx, num_splits=num_splits, scale=scale, use_pallas=use_pallas,
    )
    a_s = a_s[0, :, :, :total_q, :]     # (num_splits, H_kv, B * q_grp, D)
    m_s_raw = m_s_raw[0, :, :, :total_q]  # (num_splits, H_kv, B * q_grp)
    l_s_raw = l_s_raw[0, :, :, :total_q]  # (num_splits, H_kv, B * q_grp)

    m_sh = jnp.max(m_s_raw, axis=0)
    ws = jnp.exp2((m_s_raw - m_sh[None, :, :]) * LOG2E)
    l_sh = jnp.sum(l_s_raw * ws, axis=0)
    a_sh = jnp.sum(a_s * ws[:, :, :, None], axis=0)

    acc_shared = a_sh.reshape(h_kv, bsz, q_grp, head_dim).transpose(1, 0, 2, 3)
    m_shared = m_sh.reshape(h_kv, bsz, q_grp).transpose(1, 0, 2)
    l_shared = l_sh.reshape(h_kv, bsz, q_grp).transpose(1, 0, 2)
    return acc_shared, m_shared, l_shared
