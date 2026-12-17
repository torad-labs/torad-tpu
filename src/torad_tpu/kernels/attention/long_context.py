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
    LOG2E, NEG_INF, _is_tpu_interpret_active, _mosaic_cparams, _should_use_pallas,
)
from torad_tpu.kernels.attention.far import _far_splitk_ref
from torad_tpu.kernels.defaults import HEAD_DIM


# ---------------------------------------------------------------------------
# MaxKernel TPU v5p Long-Context Far-Page Prefill Pallas Kernel
# ---------------------------------------------------------------------------
# Silicon-verified v5p optimal tiling (`E_i8_bq8192_sub256_bk1024`, 15.82 ms/L @ Q=4096, 240p):
# - Native INT8xINT8->INT32 MXU QK (918 TOPS, matching decode Stage-2 `_quantize_q_i8`)
#   when `k_pages.dtype == jnp.int8` (`k8v4_for` & `int8` modes), eliminating `k_bf16_scr`
#   and per-page K `int8 -> bf16` VPU conversion.
# - Full-page `bk_sub=1024` avoids splitting a 1024-token page into multiple online-softmax
#   rescalings (which would double XLU `exp2` and VMEM `out_ref * alpha` traffic).
# - `bq=8192` + `bq_sub=256` with statically unrolled cross-`u` `QK_u + PV_{u-1}` overlaps
#   MXU QK, MXU PV, and XLU `exp2` while halving KV page DMA & V-dequant passes at Q=4096.
_LONG_CTX_FAR_MAX_BQ_4K_I8 = 8192
_LONG_CTX_FAR_MAX_BQ_4K_BF16 = 4096
_LONG_CTX_FAR_MAX_BQ_2K = 4096
_LONG_CTX_FAR_SHORT_MAX_BQ = 512
_LONG_CTX_FAR_LARGE_Q_GRP_MIN = 8192  # Q >= 2048 @ G=6 (preserve fine n_valid tail-tile skipping for Q <= 1024)
_LONG_CTX_FAR_I8_SUB256_Q_GRP_MIN = 1536  # Q >= 256 @ G=6 (exact multiple of 512: 2x MXU M-tile + half n_sub)
_LONG_CTX_FAR_BQ_SUB_I8_LARGE = 256
_LONG_CTX_FAR_BQ_SUB_DEFAULT = 128
_LONG_CTX_FAR_BK_SUB = 1024


def _choose_long_ctx_far_tiling(
    h_kv: int,
    q_grp: int,
    page_size: int,
    *,
    max_bq: int | None = None,
    bq_sub: int | None = None,
    bk_sub: int = _LONG_CTX_FAR_BK_SUB,
    int8_qk: bool = False,
) -> tuple[int, int, int, int]:
    """Compute TPU-aligned `(q_pad, bq, bq_sub, bk_sub)` for `long_ctx_far_prefill_pallas`."""
    if max_bq is None:
        if q_grp >= 24576:
            max_bq = _LONG_CTX_FAR_MAX_BQ_4K_I8 if int8_qk else _LONG_CTX_FAR_MAX_BQ_4K_BF16
        elif q_grp >= _LONG_CTX_FAR_LARGE_Q_GRP_MIN:
            max_bq = _LONG_CTX_FAR_MAX_BQ_2K
        else:
            max_bq = _LONG_CTX_FAR_SHORT_MAX_BQ
    if bq_sub is None:
        bq_sub = (
            _LONG_CTX_FAR_BQ_SUB_I8_LARGE
            if (int8_qk and q_grp >= _LONG_CTX_FAR_I8_SUB256_Q_GRP_MIN and max_bq >= 256)
            else _LONG_CTX_FAR_BQ_SUB_DEFAULT
        )
    align = max(128, bq_sub)
    q_pad = ((q_grp + align - 1) // align) * align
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
    q_i8_scr,
    q_sc_scr,
    *,
    bq_sub: int,
    bk_sub: int,
    conv_chunk: int,
    scale_log2: float,
    int8_qk: bool,
):
    """Cross-`u` pipelined (`QK_u + PV_{u-1}`) TPU v5p far-page prefill kernel.

    Uses 2D `(bq, head_dim)` VMEM tiles with statically unrolled cross-subtile pipelining
    at `bk_sub=1024`, keeping MXU QK, MXU PV, and XLU `exp2` overlapped with minimal rescaling.
    """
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
        zero_t = jnp.zeros((bq_sub, head_dim), dtype=jnp.float32)
        neginf_t = jnp.full((bq_sub, head_dim), NEG_INF, dtype=jnp.float32)
        for u in range(n_sub):
            u0 = u * bq_sub
            u1 = u0 + bq_sub
            out_ref[u0:u1, :] = zero_t
            m_scr[u0:u1, :] = neginf_t
            l_scr[u0:u1, :] = zero_t

        if int8_qk:
            assert q_i8_scr is not None and q_sc_scr is not None

            @pl.when(nfar > 0)
            def _quant_q():
                for u in range(n_sub):
                    u0 = u * bq_sub
                    u1 = u0 + bq_sub
                    qf = q_ref[u0:u1, :].astype(jnp.float32)
                    am = jnp.max(jnp.abs(qf), axis=1, keepdims=True)
                    qsc = jnp.where(am > 0.0, am * jnp.float32(1.0 / 127.0), jnp.float32(0.0))
                    qinv = jnp.where(
                        qsc > 0.0,
                        jnp.float32(1.0) / jnp.maximum(qsc, jnp.float32(1e-12)),
                        jnp.float32(0.0),
                    )
                    q_i8_scr[u0:u1, :] = jnp.clip(
                        jnp.rint(qf * qinv), jnp.float32(-127.0), jnp.float32(127.0)
                    ).astype(jnp.int8)
                    q_sc_scr[u0:u1, :] = jnp.broadcast_to(
                        qsc * jnp.float32(scale_log2), (bq_sub, head_dim)
                    )

    @pl.when(p_idx < nfar)
    def _body():
        vm_row = vm_ref[0:1, :].astype(jnp.float32) if vm_ref is not None else None

        # Convert V (and K only on BF16-QK path) once per page for all `n_sub` query tiles.
        if not int8_qk:
            assert k_bf16_scr is not None
            for c0 in range(0, page_size, conv_chunk):
                c1 = c0 + conv_chunk
                k_bf16_scr[c0:c1, :] = k_ref[c0:c1, :].astype(jnp.bfloat16)
        for c0 in range(0, page_size, conv_chunk):
            c1 = c0 + conv_chunk
            v_bf16_scr[c0:c1, :] = v_ref[c0:c1, :].astype(jnp.bfloat16)

        ks_chunks: list[jax.Array] = []
        vs_chunks: list[jax.Array] = []
        if ks_ref.shape[-1] == 128 and page_size == 1024:
            ks_full = ks_ref[:, :].astype(jnp.float32)  # (8, 128) -> 1 VREG
            vs_full = vs_ref[:, :].astype(jnp.float32)  # (8, 128) -> 1 VREG
            for k_idx in range(n_k):
                k0 = k_idx * bk_sub
                k1 = k0 + bk_sub
                ks_1d = jnp.concatenate(
                    [ks_full[r : r + 1, :] for r in range(k0 // 128, k1 // 128)], axis=1
                )
                ks_chunks.append(ks_1d if int8_qk else ks_1d * jnp.float32(scale_log2))
                vs_chunks.append(
                    jnp.concatenate(
                        [vs_full[r : r + 1, :] for r in range(k0 // 128, k1 // 128)], axis=1
                    )
                )
        else:
            for k_idx in range(n_k):
                k0 = k_idx * bk_sub
                k1 = k0 + bk_sub
                ks_1d = ks_ref[0:1, k0:k1].astype(jnp.float32)
                ks_chunks.append(ks_1d if int8_qk else ks_1d * jnp.float32(scale_log2))
                vs_chunks.append(vs_ref[0:1, k0:k1].astype(jnp.float32))

        def _dot_qk(u: int, k_idx: int) -> jax.Array:
            u0 = u * bq_sub
            u1 = u0 + bq_sub
            k0 = k_idx * bk_sub
            k1 = k0 + bk_sub
            if int8_qk:
                assert q_i8_scr is not None and q_sc_scr is not None
                raw = jax.lax.dot_general(
                    q_i8_scr[u0:u1, :],
                    k_ref[k0:k1, :],
                    dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.int32,
                ).astype(jnp.float32)
                return (raw * q_sc_scr[u0:u1, 0:1]) * ks_chunks[k_idx]
            assert k_bf16_scr is not None
            raw = jax.lax.dot_general(
                q_ref[u0:u1, :],
                k_bf16_scr[k0:k1, :],
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            return raw * ks_chunks[k_idx]

        def _dot_pv(p_bf16: jax.Array, k_idx: int) -> jax.Array:
            k0 = k_idx * bk_sub
            k1 = k0 + bk_sub
            return jax.lax.dot_general(
                p_bf16,
                v_bf16_scr[k0:k1, :],
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

        def _softmax_step(
            u: int,
            k_idx: int,
            logits: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            u0 = u * bq_sub
            u1 = u0 + bq_sub
            m_prev = m_scr[u0:u1, 0:1]
            l_prev = l_scr[u0:u1, 0:1]
            p_max = jnp.max(logits, axis=1, keepdims=True)
            m_new = jnp.maximum(m_prev, p_max)
            alpha = jnp.exp2(m_prev - m_new)
            probs = jnp.exp2(logits - m_new)
            p_sum = jnp.sum(probs, axis=1, keepdims=True)
            p_bf16 = (probs * vs_chunks[k_idx]).astype(jnp.bfloat16)
            l_new = l_prev * alpha + p_sum
            m_scr[u0:u1, :] = jnp.broadcast_to(m_new, (bq_sub, head_dim))
            l_scr[u0:u1, :] = jnp.broadcast_to(l_new, (bq_sub, head_dim))
            return p_bf16, alpha, p_sum

        tasks = [(u, k_idx) for k_idx in range(n_k) for u in range(n_sub)]
        u0_t, k0_t = tasks[0]
        lg_0 = _dot_qk(u0_t, k0_t)
        p_prev, al_prev, ps_prev = _softmax_step(u0_t, k0_t, lg_0)

        for t_idx in range(1, len(tasks)):
            u_cur, k_cur = tasks[t_idx]
            u_prev, k_prev = tasks[t_idx - 1]
            up0 = u_prev * bq_sub
            up1 = up0 + bq_sub
            lg_cur = _dot_qk(u_cur, k_cur)
            pv_prev = _dot_pv(p_prev, k_prev)
            if vm_row is not None:
                out_ref[up0:up1, :] = out_ref[up0:up1, :] * al_prev + pv_prev + ps_prev * vm_row
            else:
                out_ref[up0:up1, :] = out_ref[up0:up1, :] * al_prev + pv_prev
            p_prev, al_prev, ps_prev = _softmax_step(u_cur, k_cur, lg_cur)

        u_last, k_last = tasks[-1]
        ul0 = u_last * bq_sub
        ul1 = ul0 + bq_sub
        pv_last = _dot_pv(p_prev, k_last)
        if vm_row is not None:
            out_ref[ul0:ul1, :] = out_ref[ul0:ul1, :] * al_prev + pv_last + ps_prev * vm_row
        else:
            out_ref[ul0:ul1, :] = out_ref[ul0:ul1, :] * al_prev + pv_last

    @pl.when(p_idx == last_p)
    def _epilogue():
        inv_log2e = jnp.float32(1.0 / LOG2E)
        for u in range(n_sub):
            u0 = u * bq_sub
            u1 = u0 + bq_sub
            acc_e = out_ref[u0:u1, :]
            m_e = m_scr[u0:u1, :]
            l_e = l_scr[u0:u1, :]
            valid = l_e > jnp.float32(0.0)
            out_ref[u0:u1, :] = jnp.where(
                valid,
                acc_e / jnp.maximum(l_e, jnp.float32(1e-12)),
                jnp.float32(0.0),
            )
            lse_e = jnp.where(
                valid,
                m_e * inv_log2e + jnp.log(jnp.maximum(l_e, jnp.float32(1e-30))),
                jnp.float32(NEG_INF),
            )
            lse_ref[:, u0:u1] = lse_e.T[:8, :]


def _long_ctx_far_prefill_kernel(
    bt_smem, nfar_qb_smem, active_pages_smem, layer_smem,
    q_ref, k_ref, v_ref, ks_ref, vs_ref,
    out_ref, lse_ref, m_scr, l_scr, k_bf16_scr, v_bf16_scr,
    *, bq_sub: int, bk_sub: int, conv_chunk: int, scale_log2: float,
):
    _long_ctx_far_prefill_impl(
        bt_smem, nfar_qb_smem, active_pages_smem, layer_smem,
        q_ref, k_ref, v_ref, ks_ref, vs_ref, None,
        out_ref, lse_ref, m_scr, l_scr, k_bf16_scr, v_bf16_scr, None, None,
        bq_sub=bq_sub, bk_sub=bk_sub, conv_chunk=conv_chunk, scale_log2=scale_log2, int8_qk=False,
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
        out_ref, lse_ref, m_scr, l_scr, k_bf16_scr, v_bf16_scr, None, None,
        bq_sub=bq_sub, bk_sub=bk_sub, conv_chunk=conv_chunk, scale_log2=scale_log2, int8_qk=False,
    )


def _long_ctx_far_prefill_kernel_i8(
    bt_smem, nfar_qb_smem, active_pages_smem, layer_smem,
    q_ref, k_ref, v_ref, ks_ref, vs_ref,
    out_ref, lse_ref, m_scr, l_scr, v_bf16_scr, q_i8_scr, q_sc_scr,
    *, bq_sub: int, bk_sub: int, conv_chunk: int, scale_log2: float,
):
    _long_ctx_far_prefill_impl(
        bt_smem, nfar_qb_smem, active_pages_smem, layer_smem,
        q_ref, k_ref, v_ref, ks_ref, vs_ref, None,
        out_ref, lse_ref, m_scr, l_scr, None, v_bf16_scr, q_i8_scr, q_sc_scr,
        bq_sub=bq_sub, bk_sub=bk_sub, conv_chunk=conv_chunk, scale_log2=scale_log2, int8_qk=True,
    )


def _long_ctx_far_prefill_kernel_i8_vm(
    bt_smem, nfar_qb_smem, active_pages_smem, layer_smem,
    q_ref, k_ref, v_ref, ks_ref, vs_ref, vm_ref,
    out_ref, lse_ref, m_scr, l_scr, v_bf16_scr, q_i8_scr, q_sc_scr,
    *, bq_sub: int, bk_sub: int, conv_chunk: int, scale_log2: float,
):
    _long_ctx_far_prefill_impl(
        bt_smem, nfar_qb_smem, active_pages_smem, layer_smem,
        q_ref, k_ref, v_ref, ks_ref, vs_ref, vm_ref,
        out_ref, lse_ref, m_scr, l_scr, None, v_bf16_scr, q_i8_scr, q_sc_scr,
        bq_sub=bq_sub, bk_sub=bk_sub, conv_chunk=conv_chunk, scale_log2=scale_log2, int8_qk=True,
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

    eff_pallas = _should_use_pallas(use_pallas, interpret=interpret)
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
            q_pad_t, bq_t, _, _ = _choose_long_ctx_far_tiling(
                h_kv, q_grp, page_size, int8_qk=(k_pages.dtype == jnp.int8 and head_dim == HEAD_DIM)
            )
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

    use_int8_qk = (k_pages.dtype == jnp.int8) and (head_dim == HEAD_DIM)
    q_pad, bq, bq_sub, bk_sub = _choose_long_ctx_far_tiling(
        h_kv, q_grp, page_size, int8_qk=use_int8_qk
    )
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
    if use_int8_qk:
        k_fn = _long_ctx_far_prefill_kernel_i8
        scratch_shapes = [
            pltpu.VMEM((bq, head_dim), jnp.float32),
            pltpu.VMEM((bq, head_dim), jnp.float32),
            pltpu.VMEM((page_size, head_dim), jnp.bfloat16),
            pltpu.VMEM((bq, head_dim), jnp.int8),
            pltpu.VMEM((bq, head_dim), jnp.float32),
        ]
        if v_means_rot is not None:
            in_specs_list.append(pl.BlockSpec(vm_blk, _kv_idx, memory_space=pltpu.MemorySpace.VMEM))
            call_args = call_args + (v_means_rot,)
            k_fn = _long_ctx_far_prefill_kernel_i8_vm
    else:
        k_fn = _long_ctx_far_prefill_kernel
        scratch_shapes = [
            pltpu.VMEM((bq, head_dim), jnp.float32),
            pltpu.VMEM((bq, head_dim), jnp.float32),
            pltpu.VMEM((page_size, head_dim), jnp.bfloat16),
            pltpu.VMEM((page_size, head_dim), jnp.bfloat16),
        ]
        if v_means_rot is not None:
            in_specs_list.append(pl.BlockSpec(vm_blk, _kv_idx, memory_space=pltpu.MemorySpace.VMEM))
            call_args = call_args + (v_means_rot,)
            k_fn = _long_ctx_far_prefill_kernel_vm

    vmem_budget = 56 * 1024 * 1024 if bq >= 8192 else 48 * 1024 * 1024
    k_name = (
        ("inkling2_v5p_long_ctx_far_prefill_i8_for" if v_means_rot is not None else "inkling2_v5p_long_ctx_far_prefill_i8")
        if use_int8_qk
        else ("inkling2_v5p_long_ctx_far_prefill_for" if v_means_rot is not None else "inkling2_v5p_long_ctx_far_prefill")
    )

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
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=_mosaic_cparams(
            ("parallel", "parallel", "arbitrary"),
            interpret=interpret,
            vmem_limit_bytes=(None if interpret else vmem_budget),
            disable_semaphore_checks=True,
        ),
        cost_estimate=pl.CostEstimate(
            flops=est_flops,
            transcendentals=est_transcendentals,
            bytes_accessed=est_bytes,
        ),
        interpret=pallas_interp,
        name=k_name,
    )(*call_args)

    out_far = out_far_pad if q_pad == q_grp else out_far_pad[:, :q_grp, :]
    lse_far = lse_pad[:, 0, :q_grp]
    return out_far, lse_far
