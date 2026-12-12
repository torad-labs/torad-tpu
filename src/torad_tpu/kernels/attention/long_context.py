# cython: annotation_typing=False
"""Long-context far-page prefill: tiling, VMEM scheduling and launch."""

from __future__ import annotations

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.kernels.attention.common import (
    LOG2E, NEG_INF, _is_tpu_backend, _is_tpu_interpret_active, _mosaic_cparams,
)
from torad_tpu.kernels.attention.far import _far_splitk_ref
from torad_tpu.models.inkling2_small.config import HEAD_DIM


# ---------------------------------------------------------------------------
# MaxKernel TPU v5p Long-Context Far-Page Prefill Pallas Kernel (1.33x @ 128K)
# ---------------------------------------------------------------------------
# Autotuned on live TPU v5p (MaxKernel run_73273689 iter2 + 200K/360K Q=2048 sweep):
#   Q=2048 (12288 rows), 200/360 active pages:
#   7.281 ms vs 8.822 ms (1.212x @ 200K) and 12.914 ms vs 15.700 ms (1.216x @ 360K), 0.0 bit-exact diff.
_LONG_CTX_FAR_MAX_BQ = 4096
_LONG_CTX_FAR_SHORT_MAX_BQ = 512
_LONG_CTX_FAR_LARGE_Q_GRP_MIN = 8192  # Q >= 2048 @ G=6 (preserve fine n_valid tail-tile skipping for Q <= 1024)
_LONG_CTX_FAR_BQ_SUB = 128
_LONG_CTX_FAR_BK_SUB = 1024


def _choose_long_ctx_far_tiling(
    h_kv: int,
    q_grp: int,
    page_size: int,
    *,
    max_bq: int | None = None,
    bq_sub: int = _LONG_CTX_FAR_BQ_SUB,
    bk_sub: int = _LONG_CTX_FAR_BK_SUB,
) -> tuple[int, int, int, int]:
    """Compute TPU-aligned `(q_pad, bq, bq_sub, bk_sub)` for `long_ctx_far_prefill_pallas`."""
    if max_bq is None:
        max_bq = _LONG_CTX_FAR_MAX_BQ if q_grp >= _LONG_CTX_FAR_LARGE_Q_GRP_MIN else _LONG_CTX_FAR_SHORT_MAX_BQ
    q_pad = ((q_grp + 127) // 128) * 128
    effective_bq_sub = min(bq_sub, max_bq, q_pad)

    effective_max_bq = max_bq
    if h_kv == 1 and q_pad >= 2 * effective_bq_sub:
        effective_max_bq = min(max_bq, q_pad // 2)

    limit_bq = min(q_pad, effective_max_bq)
    bq = 0
    for cand in range((limit_bq // effective_bq_sub) * effective_bq_sub, 0, -effective_bq_sub):
        if q_pad % cand == 0:
            bq = cand
            break

    if bq < min(limit_bq, 256):
        target_bq = max(
            effective_bq_sub,
            (min(effective_max_bq, 512) // effective_bq_sub) * effective_bq_sub,
        )
        q_pad = ((q_pad + target_bq - 1) // target_bq) * target_bq
        bq = target_bq

    limit_bk = min(page_size, bk_sub)
    effective_bk_sub = page_size
    for cand in range((limit_bk // 128) * 128, 0, -128):
        if page_size % cand == 0:
            effective_bk_sub = cand
            break

    return q_pad, bq, effective_bq_sub, effective_bk_sub


def _long_ctx_far_prefill_impl(
    bt_smem,
    nfar_qb_smem,
    active_pages_smem,
    layer_smem,
    q_ref,
    k_ref,
    v_ref,
    ks_ref,
    vs_ref,
    vm_ref,
    out_ref,
    lse_ref,
    m_scr,
    l_scr,
    k_bf16_scr,
    v_bf16_scr,
    *,
    bq_sub: int,
    bk_sub: int,
    conv_chunk: int,
    scale_log2: float,
):
    """Single-basic-block statically unrolled software-pipelined `QK_t + PV_{t-1}` TPU v5p kernel."""
    del bt_smem, layer_smem

    bq, head_dim = q_ref.shape
    page_size = k_ref.shape[0]
    n_sub = bq // bq_sub
    n_k = page_size // bk_sub

    qb_idx = pl.program_id(1)
    p_idx = pl.program_id(2)
    nfar = nfar_qb_smem[qb_idx]
    last_p = active_pages_smem[0] - 1

    @pl.when(p_idx == 0)
    def _init():
        zero_128 = jnp.zeros((128, head_dim), dtype=jnp.float32)
        neginf_128 = jnp.full((128, head_dim), NEG_INF, dtype=jnp.float32)
        for e in range(bq // 128):
            e0 = e * 128
            e1 = e0 + 128
            out_ref[e0:e1, :] = zero_128
            m_scr[e0:e1, :] = neginf_128
            l_scr[e0:e1, :] = zero_128

    @pl.when(p_idx < nfar)
    def _body():
        tasks = [(u, k) for k in range(n_k) for u in range(n_sub)]
        num_tasks = len(tasks)
        vm_row = vm_ref[0:1, :].astype(jnp.float32) if vm_ref is not None else None

        k_converted: set[int] = set()
        v_converted: set[int] = set()
        ks_cache: dict[int, jax.Array] = {}
        vs_cache: dict[int, jax.Array] = {}

        def _ensure_k(k_idx: int) -> None:
            if k_idx not in k_converted:
                k_converted.add(k_idx)
                k0 = k_idx * bk_sub
                k1 = k0 + bk_sub
                for c0 in range(k0, k1, conv_chunk):
                    c1 = c0 + conv_chunk
                    k_bf16_scr[c0:c1, :] = k_ref[c0:c1, :].astype(jnp.bfloat16)
                if ks_ref.shape[-1] == 128 and page_size == 1024:
                    ks_full = ks_ref[:, :].astype(jnp.float32)  # (8, 128) -> 1 VREG
                    ks_1d = jnp.concatenate([ks_full[r : r + 1, :] for r in range(k0 // 128, k1 // 128)], axis=1)
                    ks_cache[k_idx] = ks_1d * jnp.float32(scale_log2)
                else:
                    ks_tile_f32 = ks_ref[:, k0:k1].astype(jnp.float32)
                    ks_cache[k_idx] = ks_tile_f32[0:1, :] * jnp.float32(scale_log2)

        def _ensure_v(k_idx: int) -> None:
            if k_idx not in v_converted:
                v_converted.add(k_idx)
                k0 = k_idx * bk_sub
                k1 = k0 + bk_sub
                for c0 in range(k0, k1, conv_chunk):
                    c1 = c0 + conv_chunk
                    v_bf16_scr[c0:c1, :] = v_ref[c0:c1, :].astype(jnp.bfloat16)
                if vs_ref.shape[-1] == 128 and page_size == 1024:
                    vs_full = vs_ref[:, :].astype(jnp.float32)  # (8, 128) -> 1 VREG
                    vs_cache[k_idx] = jnp.concatenate(
                        [vs_full[r : r + 1, :] for r in range(k0 // 128, k1 // 128)], axis=1
                    )
                else:
                    vs_tile_f32 = vs_ref[:, k0:k1].astype(jnp.float32)
                    vs_cache[k_idx] = vs_tile_f32[0:1, :]

        def _dot_qk(u_idx: int, k_idx: int) -> jax.Array:
            u0 = u_idx * bq_sub
            u1 = u0 + bq_sub
            k0 = k_idx * bk_sub
            k1 = k0 + bk_sub
            return jax.lax.dot_general(
                q_ref[u0:u1, :],
                k_bf16_scr[k0:k1, :],
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

        def _dot_pv(p_bf16: jax.Array, k_idx: int) -> jax.Array:
            k0 = k_idx * bk_sub
            k1 = k0 + bk_sub
            return jax.lax.dot_general(
                p_bf16,
                v_bf16_scr[k0:k1, :],
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

        def _online_softmax(
            s_tile: jax.Array,
            u_idx: int,
            k_idx: int,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            u0 = u_idx * bq_sub
            u1 = u0 + bq_sub
            logits = s_tile * ks_cache[k_idx]
            p_max = jnp.max(logits, axis=1, keepdims=True)
            m_prev = m_scr[u0:u1, 0:1]
            m_new = jnp.maximum(m_prev, p_max)
            m_scr[u0:u1, :] = jnp.broadcast_to(m_new, (bq_sub, head_dim))
            alpha = jnp.exp2(m_prev - m_new)
            probs = jnp.exp2(logits - m_new)
            # Reduce `p_sum` BEFORE `(probs * vs).astype(bf16)` so `probs` dies before PV.
            p_sum = jnp.sum(probs, axis=1, keepdims=True)
            p_bf16 = (probs * vs_cache[k_idx]).astype(jnp.bfloat16)
            l_prev = l_scr[u0:u1, 0:1]
            l_new = l_prev * alpha + p_sum
            l_scr[u0:u1, :] = jnp.broadcast_to(l_new, (bq_sub, head_dim))
            return p_bf16, alpha, p_sum

        def _update_acc(u_idx: int, alpha: jax.Array, pv: jax.Array, p_sum: jax.Array) -> None:
            u0 = u_idx * bq_sub
            u1 = u0 + bq_sub
            if vm_row is not None:
                out_ref[u0:u1, :] = out_ref[u0:u1, :] * alpha + pv + p_sum * vm_row
            else:
                out_ref[u0:u1, :] = out_ref[u0:u1, :] * alpha + pv

        u_0, k_0 = tasks[0]
        _ensure_k(k_0)
        s_prev = _dot_qk(u_0, k_0)
        _ensure_v(k_0)
        if num_tasks > 1:
            _ensure_k(tasks[1][1])
        p_prev, alpha_prev, psum_prev = _online_softmax(s_prev, u_0, k_0)

        for t in range(1, num_tasks):
            u_cur, k_cur = tasks[t]
            u_prev, k_prev = tasks[t - 1]
            s_cur = _dot_qk(u_cur, k_cur)
            pv_prev = _dot_pv(p_prev, k_prev)
            _ensure_v(k_cur)
            if t + 1 < num_tasks:
                _ensure_k(tasks[t + 1][1])
            _update_acc(u_prev, alpha_prev, pv_prev, psum_prev)
            p_prev, alpha_prev, psum_prev = _online_softmax(s_cur, u_cur, k_cur)

        u_last, k_last = tasks[-1]
        pv_last = _dot_pv(p_prev, k_last)
        _update_acc(u_last, alpha_prev, pv_last, psum_prev)

    @pl.when(p_idx == last_p)
    def _epilogue():
        inv_log2e = jnp.float32(1.0 / LOG2E)
        for e in range(bq // 128):
            e0 = e * 128
            e1 = e0 + 128
            acc_e = out_ref[e0:e1, :]
            m_e = m_scr[e0:e1, :]
            l_e = l_scr[e0:e1, :]
            valid = l_e > jnp.float32(0.0)
            out_ref[e0:e1, :] = jnp.where(
                valid,
                acc_e / jnp.maximum(l_e, jnp.float32(1e-12)),
                jnp.float32(0.0),
            )
            lse_e = jnp.where(
                valid,
                m_e * inv_log2e + jnp.log(jnp.maximum(l_e, jnp.float32(1e-30))),
                jnp.float32(NEG_INF),
            )
            lse_ref[:, e0:e1] = lse_e.T[:8, :]


def _long_ctx_far_prefill_kernel(
    bt_smem, nfar_qb_smem, active_pages_smem, layer_smem,
    q_ref, k_ref, v_ref, ks_ref, vs_ref,
    out_ref, lse_ref, m_scr, l_scr, k_bf16_scr, v_bf16_scr,
    *, bq_sub: int, bk_sub: int, conv_chunk: int, scale_log2: float,
):
    _long_ctx_far_prefill_impl(
        bt_smem, nfar_qb_smem, active_pages_smem, layer_smem,
        q_ref, k_ref, v_ref, ks_ref, vs_ref, None,
        out_ref, lse_ref, m_scr, l_scr, k_bf16_scr, v_bf16_scr,
        bq_sub=bq_sub, bk_sub=bk_sub, conv_chunk=conv_chunk, scale_log2=scale_log2,
    )


def _long_ctx_far_prefill_kernel_vm(
    bt_smem, nfar_qb_smem, active_pages_smem, layer_smem,
    q_ref, k_ref, v_ref, ks_ref, vs_ref, vm_ref,
    out_ref, lse_ref, m_scr, l_scr, k_bf16_scr, v_bf16_scr,
    *, bq_sub: int, bk_sub: int, conv_chunk: int, scale_log2: float,
):
    _long_ctx_far_prefill_impl(
        bt_smem, nfar_qb_smem, active_pages_smem, layer_smem,
        q_ref, k_ref, v_ref, ks_ref, vs_ref, vm_ref,
        out_ref, lse_ref, m_scr, l_scr, k_bf16_scr, v_bf16_scr,
        bq_sub=bq_sub, bk_sub=bk_sub, conv_chunk=conv_chunk, scale_log2=scale_log2,
    )


def long_ctx_far_prefill_pallas(
    q_h: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_table: jax.Array,
    num_far_pages: jax.Array | int,
    *,
    layer_idx: jax.Array | int | None = None,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
    use_pallas: bool | None = None,
    n_valid_q_rows: jax.Array | int | None = None,
    v_means_rot: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-kernel Megacore TPU v5p Far-page paged INT8/INT4 chunked prefill attention.

    Supports both 4D `(num_pages, H_kv, P, D)` per-layer buffers (`layer_idx=None`) and
    5D `(L_glob, num_pages, H_kv, P, D)` stacked global KV pools (`layer_idx=l`), plus
    per-Q-block `n_valid_q_rows` tail skipping, Frame-of-Reference `v_means_rot` FMA, and
    NaN-poisoned unused page immunity.

    Args:
        q_h: `(H_kv, q_grp, HEAD_DIM)` `bfloat16`/`float32`
        k_pages, v_pages: `([L_glob,] num_pages, H_kv, PAGE_SIZE, HEAD_DIM)` `int8`/`int4`/`bf16`
        k_scales, v_scales: `([L_glob,] num_pages, H_kv, 8, PAGE_SIZE)` `bfloat16`/`float32` (row 0 = active scale)
        block_table: `(max_pages,)` `int32`
        num_far_pages: scalar `int32` (`0 <= num_far_pages <= max_pages`)
        v_means_rot: optional `([L_glob,] num_pages, H_kv, 8, HEAD_DIM)` `bfloat16` FoR rotated page means

    Returns:
        `(out_far, lse_far)`:
          - `out_far`: `(H_kv, q_grp, HEAD_DIM)` `float32` normalized attention output (`0.0` on empty/skipped rows)
          - `lse_far`: `(H_kv, q_grp)` `float32` natural-log log-sum-exp (`NEG_INF` on empty/skipped rows)
    """
    is_5d = k_pages.ndim == 5
    if is_5d and layer_idx is None:
        raise ValueError("layer_idx must be provided when k_pages is 5D (L, num_pages, H_kv, P, D)")

    h_kv, q_grp, head_dim = q_h.shape
    page_size = int(k_pages.shape[-2])
    max_pages = int(block_table.shape[0])
    nfar_clamped = jnp.clip(jnp.asarray(num_far_pages, dtype=jnp.int32).reshape(()), 0, max_pages)

    eff_pallas = bool(use_pallas) if use_pallas is not None else (_is_tpu_backend() or interpret)
    if not eff_pallas:
        kp = k_pages[layer_idx] if is_5d else k_pages
        vp = v_pages[layer_idx] if is_5d else v_pages
        ks = k_scales[layer_idx] if is_5d else k_scales
        vs = v_scales[layer_idx] if is_5d else v_scales
        q_pad_r = ((q_grp + 7) // 8) * 8
        q_in_r = (
            jnp.pad(q_h[None, ...], ((0, 0), (0, 0), (0, q_pad_r - q_grp), (0, 0)))
            if q_pad_r > q_grp
            else q_h[None, ...]
        )
        nfar_ref = nfar_clamped.reshape(1)
        if n_valid_q_rows is not None:
            nv_r = jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(())
            nfar_ref = jnp.where(nv_r > 0, nfar_ref, jnp.int32(0))
        if v_means_rot is not None:
            from torad_tpu.kernels.attention.paged import _far_pages_xla_ref

            vm_4d = v_means_rot[layer_idx] if v_means_rot.ndim == 5 else v_means_rot
            af_b, m2_b, lf_b = _far_pages_xla_ref(
                q_in_r,
                kp,
                vp,
                ks,
                vs,
                block_table[None, :],
                nfar_ref,
                scale_log2=float(scale * LOG2E),
                v_means_4d=vm_4d,
            )
            af = af_b[0, :, :q_grp, :]
            mf = m2_b[0, :, :q_grp] * jnp.float32(1.0 / LOG2E)
            lf = lf_b[0, :, :q_grp]
        else:
            a_s, m_s, l_s = _far_splitk_ref(
                q_in_r, kp, vp, ks, vs, block_table[None, :], nfar_ref, num_splits=1, scale=scale
            )
            af = a_s[0, 0, :, :q_grp, :]
            mf = m_s[0, 0, :, :q_grp]
            lf = l_s[0, 0, :, :q_grp]
        if n_valid_q_rows is not None:
            q_pad_t, bq_t, _, _ = _choose_long_ctx_far_tiling(h_kv, q_grp, page_size)
            del q_pad_t
            nv_r = jnp.clip(jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(()), 0, q_grp)
            active_lim = ((nv_r + bq_t - 1) // bq_t) * bq_t
            row_active = jnp.arange(q_grp, dtype=jnp.int32)[None, :] < active_lim
            af = jnp.where(row_active[:, :, None], af, jnp.float32(0.0))
            mf = jnp.where(row_active, mf, jnp.float32(NEG_INF))
            lf = jnp.where(row_active, lf, jnp.float32(0.0))
        out_far = jnp.where(lf[:, :, None] > 0.0, af / jnp.maximum(lf[:, :, None], 1e-12), 0.0).astype(jnp.float32)
        lse_far = jnp.where(lf > 0.0, mf + jnp.log(jnp.maximum(lf, 1e-30)), NEG_INF).astype(jnp.float32)
        return out_far, lse_far

    q_pad, bq, bq_sub, bk_sub = _choose_long_ctx_far_tiling(h_kv, q_grp, page_size)
    n_q_blocks = q_pad // bq
    conv_chunk = 256 if (bk_sub % 256 == 0 and k_pages.dtype != jnp.float32) else 128
    scale_log2 = float(scale * LOG2E)

    q_bf16 = q_h.astype(jnp.bfloat16)
    q_in = jnp.pad(q_bf16, ((0, 0), (0, q_pad - q_grp), (0, 0))) if q_pad > q_grp else q_bf16

    bt_i32 = block_table.astype(jnp.int32)
    if n_valid_q_rows is not None:
        nv_i32 = jnp.clip(jnp.asarray(n_valid_q_rows, dtype=jnp.int32).reshape(()), 0, q_pad)
        qb_starts = jnp.arange(n_q_blocks, dtype=jnp.int32) * bq
        nfar_per_qb = jnp.where(qb_starts < nv_i32, nfar_clamped, jnp.int32(0))
    else:
        nfar_per_qb = jnp.full((n_q_blocks,), nfar_clamped, dtype=jnp.int32)

    active_pages_arr = jnp.maximum(jnp.int32(1), jnp.max(nfar_per_qb)).reshape(1)
    active_pages = active_pages_arr[0]
    layer_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)

    def _q_idx(h, qb, p, bt_s, nfar_qb_s, ap_s, l_s):
        del p, bt_s, nfar_qb_s, ap_s, l_s
        return (h, qb, 0)

    def _kv_idx(h, qb, p, bt_s, nfar_qb_s, ap_s, l_s):
        del ap_s
        safe_p = jnp.minimum(p, max_pages - 1)
        phys = jnp.where(p < nfar_qb_s[qb], bt_s[safe_p], jnp.int32(0))
        return (l_s[0], phys, h, 0, 0) if is_5d else (phys, h, 0, 0)

    def _out_idx(h, qb, p, bt_s, nfar_qb_s, ap_s, l_s):
        del p, bt_s, nfar_qb_s, ap_s, l_s
        return (h, qb, 0)

    def _lse_idx(h, qb, p, bt_s, nfar_qb_s, ap_s, l_s):
        del p, bt_s, nfar_qb_s, ap_s, l_s
        return (h, 0, qb)

    sc_w = int(k_scales.shape[-1])
    kv_blk = (None, None, None, page_size, head_dim) if is_5d else (None, None, page_size, head_dim)
    sc_blk = (None, None, None, 8, sc_w) if is_5d else (None, None, 8, sc_w)
    vm_blk = (None, None, None, 8, head_dim) if is_5d else (None, None, 8, head_dim)

    kv_bits = (
        jnp.iinfo(k_pages.dtype).bits
        if jnp.issubdtype(k_pages.dtype, jnp.integer)
        else jnp.finfo(k_pages.dtype).bits
    )
    kv_page_bytes = (page_size * head_dim * kv_bits) // 8
    total_tokens_ub = max_pages * page_size
    est_flops = int(4 * h_kv * q_pad * total_tokens_ub * head_dim + 8 * h_kv * q_pad * total_tokens_ub)
    est_transcendentals = int(
        h_kv * q_pad * total_tokens_ub + h_kv * q_pad * max_pages * (page_size // bk_sub) + h_kv * q_pad
    )
    est_bytes = int(
        h_kv * q_pad * head_dim * 2
        + 2 * h_kv * n_q_blocks * max_pages * (kv_page_bytes + 8 * sc_w * 2)
        + h_kv * q_pad * head_dim * 4
        + h_kv * 8 * q_pad * 4
        + (max_pages + n_q_blocks + 2) * 4
    )

    pallas_interp: Any = (
        pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        if (interpret and not _is_tpu_interpret_active())
        else False
    )

    in_specs_list = [
        pl.BlockSpec((None, bq, head_dim), _q_idx, memory_space=pltpu.MemorySpace.VMEM),
        pl.BlockSpec(kv_blk, _kv_idx, memory_space=pltpu.MemorySpace.VMEM),
        pl.BlockSpec(kv_blk, _kv_idx, memory_space=pltpu.MemorySpace.VMEM),
        pl.BlockSpec(sc_blk, _kv_idx, memory_space=pltpu.MemorySpace.VMEM),
        pl.BlockSpec(sc_blk, _kv_idx, memory_space=pltpu.MemorySpace.VMEM),
    ]
    call_args: tuple[Any, ...] = (
        bt_i32, nfar_per_qb, active_pages_arr, layer_arr, q_in, k_pages, v_pages, k_scales, v_scales
    )
    k_fn = _long_ctx_far_prefill_kernel
    if v_means_rot is not None:
        in_specs_list.append(pl.BlockSpec(vm_blk, _kv_idx, memory_space=pltpu.MemorySpace.VMEM))
        call_args = call_args + (v_means_rot,)
        k_fn = _long_ctx_far_prefill_kernel_vm

    out_far_pad, lse_pad = pl.pallas_call(
        functools.partial(
            k_fn,
            bq_sub=bq_sub,
            bk_sub=bk_sub,
            conv_chunk=conv_chunk,
            scale_log2=scale_log2,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((h_kv, q_pad, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((h_kv, 8, q_pad), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(h_kv, n_q_blocks, active_pages),
            in_specs=in_specs_list,
            out_specs=(
                pl.BlockSpec((None, bq, head_dim), _out_idx, memory_space=pltpu.MemorySpace.VMEM),
                pl.BlockSpec((None, 8, bq), _lse_idx, memory_space=pltpu.MemorySpace.VMEM),
            ),
            scratch_shapes=[
                pltpu.VMEM((bq, head_dim), jnp.float32),
                pltpu.VMEM((bq, head_dim), jnp.float32),
                pltpu.VMEM((page_size, head_dim), jnp.bfloat16),
                pltpu.VMEM((page_size, head_dim), jnp.bfloat16),
            ],
        ),
        compiler_params=_mosaic_cparams(
            ("parallel", "parallel", "arbitrary"),
            interpret=interpret,
            vmem_limit_bytes=(None if interpret else 48 * 1024 * 1024),
        ),
        cost_estimate=pl.CostEstimate(
            flops=est_flops,
            transcendentals=est_transcendentals,
            bytes_accessed=est_bytes,
        ),
        interpret=pallas_interp,
        name=("inkling2_v5p_long_ctx_far_prefill_for" if v_means_rot is not None else "inkling2_v5p_long_ctx_far_prefill"),
    )(*call_args)

    out_far = out_far_pad if q_pad == q_grp else out_far_pad[:, :q_grp, :]
    lse_far = lse_pad[:, 0, :q_grp]
    return out_far, lse_far
