"""Paged Split-K global attention over FWHT-rotated INT4 KV pools for TPU v5p.

   - `blockspec_far_splitk_fwht_int4_v3`: Mosaic Pallas TPU `v5p` paged Split-K global attention
     kernel (`PAGE_SIZE = 1024`, `GQA = 6`, `H_kv = 2`, `D = 128`, `sinks` log-sum-exp, dynamic
     strided `pages_per_split` so ANY `max_pages` / `seq_lens` runs without recompilation and
     with zero HBM DMAs on empty splits or unused pages). Streams `(64, 1024) uint8` pages into
     double-buffered VMEM, unpacks low/high nibbles branchlessly, executes BF16->FP32 MXU
     `q_rot @ k_rot^T` and `probs @ v`, and merges Split-K partials (applying `o_rot @ H_128` when
     `rotate_v=True`), with automatic CPU JAX fallback and `interpret=True` mode.
   - `adaptive_near_int8_far_fwht_int4_v3` & `global_paged_attention_fwht_int4_v3`: full v3 global
     attention wrappers combining Far FWHT-INT4 Split-K + Near bounded relative bias + causal mask
     + attention sink.

The quantizers that write these pages live in `torad_tpu.kernels.quantization.kv_fwht_int4`.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.kernels.attention.dispatch import LOG2E, NEG_INF, _compute_rel_bias_fast
from torad_tpu.kernels.quantization.fwht import fwht_rotate_128
from torad_tpu.kernels.quantization.kv_fwht_int4 import dequant_unpack_int4_v3
from torad_tpu.kernels.quantization.kv_layout import V3_PACKED_HEAD_DIM, V3_PAGE_SIZE
from torad_tpu.models.inkling2_small.config import HEAD_DIM, REL_EXTENT

__all__ = [
    "adaptive_near_int8_far_fwht_int4_v3",
    "blockspec_far_splitk_fwht_int4_v3",
    "global_paged_attention_fwht_int4_v3",
]


# ===========================================================================
# Backend & Interpret-Mode Detection Helpers
# ===========================================================================
def _is_tpu_interpret_active() -> bool:
    """Return True if `pltpu.force_tpu_interpret_mode` is currently active on this thread."""
    getter = getattr(pltpu, "get_tpu_interpret_mode_state", None)
    if callable(getter):
        try:
            return getter() is not None
        except Exception:
            pass
    state = getattr(pltpu, "_INTERPRET_MODE_STATE", None)
    if state is not None:
        return getattr(state, "params", None) is not None
    return False


def _is_tpu_aot_mesh_active() -> bool:
    """Return True when tracing under a virtual TPU abstract mesh (e.g. `check_aot`)."""
    try:
        abs_mesh = jax.sharding.get_abstract_mesh()
        abs_dev = getattr(abs_mesh, "abstract_device", None)
        if abs_dev is not None and str(getattr(abs_dev, "platform", "")).lower() == "tpu":
            return True
        dev_kind = str(getattr(abs_mesh, "device_kind", "") or "")
        return "TPU" in dev_kind.upper() or "TPU" in repr(abs_mesh).upper()
    except Exception:
        return False


def _should_use_pallas(use_pallas: bool | None, interpret: bool) -> bool:
    if interpret:
        return True
    if use_pallas is not None:
        return bool(use_pallas)
    return (
        jax.default_backend() == "tpu"
        or _is_tpu_interpret_active()
        or _is_tpu_aot_mesh_active()
    )


# ===========================================================================
# Pallas TPU v5p Paged Split-K FWHT-INT4 Global Attention Kernel
# ===========================================================================
def _extract_scale_3d(scales: jax.Array, num_pages: int, h_kv: int, page_size: int) -> jax.Array:
    """Normalize `(num_pages, H_kv, page_size)` or `(num_pages, H_kv, 8, 128|page_size)` scales for JAX ref."""
    if scales.shape == (num_pages, h_kv, page_size):
        return scales
    if scales.ndim == 4 and scales.shape[:2] == (num_pages, h_kv) and scales.shape[2] == 8 and scales.shape[2] * scales.shape[3] == page_size:
        return scales.reshape(num_pages, h_kv, page_size)
    if scales.shape == (num_pages, h_kv, 8, page_size):
        return scales[:, :, 0, :]
    raise ValueError(
        f"Expected scale shape ({num_pages}, {h_kv}, {page_size}) or "
        f"({num_pages}, {h_kv}, 8, {page_size}), got {scales.shape}"
    )


def _far_splitk_fwht_int4_partials_ref(
    q_rot_padded: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    eff_seq_lens: jax.Array,
    *,
    num_splits: int,
    scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pure-JAX strided Split-K reference matching the Pallas TPU v5p kernel (NaN-safe)."""
    bsz, h_kv, q_pad, head_dim = q_rot_padded.shape
    num_pages, _, page_size, _ = k_pages.shape
    max_pages = block_tables.shape[1]
    max_iters = (max_pages + num_splits - 1) // num_splits

    ks_3d = _extract_scale_3d(k_scales, num_pages, h_kv, page_size)
    vs_3d = _extract_scale_3d(v_scales, num_pages, h_kv, page_size)
    eff_sl = jnp.clip(eff_seq_lens.astype(jnp.int32), 0, max_pages * page_size)
    col_offs = jnp.arange(page_size, dtype=jnp.int32)

    def _one_batch(q_b, bt_b, sl_b):
        n_pages = (sl_b + page_size - 1) // page_size

        def _one_split(s_idx):
            it_idx = jnp.arange(max_iters, dtype=jnp.int32)
            gp = it_idx * num_splits + s_idx
            p_valid = gp < n_pages
            safe_gp = jnp.minimum(gp, max_pages - 1)
            safe_phys = jnp.where(p_valid, jnp.clip(bt_b[safe_gp], 0, num_pages - 1), 0)

            def _scan_page(carry, inputs):
                m_prev, l_prev, acc_prev = carry
                phys_p, gp_i, is_v = inputs

                ku = k_pages[phys_p].astype(jnp.int32)  # (H_kv, page_size, 64)
                vu = v_pages[phys_p].astype(jnp.int32)
                k_unp = jnp.concatenate(
                    [(ku & 0x0F) - 8, ((ku >> 4) & 0x0F) - 8], axis=-1
                ).astype(jnp.bfloat16)
                v_unp = jnp.concatenate(
                    [(vu & 0x0F) - 8, ((vu >> 4) & 0x0F) - 8], axis=-1
                ).astype(jnp.bfloat16)

                pos = gp_i * page_size + col_offs
                tok_valid = is_v & (pos < sl_b)  # (page_size,)
                ks_p = jnp.where(tok_valid[None, :], ks_3d[phys_p].astype(jnp.float32), 0.0)
                vs_p = jnp.where(tok_valid[None, :], vs_3d[phys_p].astype(jnp.float32), 0.0)

                raw_logits = jnp.einsum(
                    "hqd,hpd->hqp",
                    q_b.astype(jnp.bfloat16),
                    k_unp,
                    preferred_element_type=jnp.float32,
                )
                logits = jnp.where(
                    tok_valid[None, None, :],
                    raw_logits * (ks_p[:, None, :] * scale),
                    NEG_INF,
                )
                p_max = jnp.max(logits, axis=-1)
                m_cand = jnp.maximum(m_prev, p_max)
                alpha = jnp.exp2((m_prev - m_cand) * LOG2E)
                probs = jnp.where(
                    tok_valid[None, None, :],
                    jnp.exp2((logits - m_cand[:, :, None]) * LOG2E),
                    0.0,
                )
                l_cand = l_prev * alpha + jnp.sum(probs, axis=-1)
                p_vs = (probs * vs_p[:, None, :]).astype(jnp.bfloat16)
                pv = jnp.einsum(
                    "hqp,hpd->hqd",
                    p_vs,
                    v_unp,
                    preferred_element_type=jnp.float32,
                )
                acc_cand = acc_prev * alpha[:, :, None] + pv

                m_new = jnp.where(is_v, m_cand, m_prev)
                l_new = jnp.where(is_v, l_cand, l_prev)
                acc_new = jnp.where(is_v, acc_cand, acc_prev)
                return (m_new, l_new, acc_new), None

            init_m = jnp.full((h_kv, q_pad), NEG_INF, dtype=jnp.float32)
            init_l = jnp.zeros((h_kv, q_pad), dtype=jnp.float32)
            init_a = jnp.zeros((h_kv, q_pad, head_dim), dtype=jnp.float32)
            (m_out, l_out, acc_out), _ = jax.lax.scan(
                _scan_page, (init_m, init_l, init_a), (safe_phys, gp, p_valid)
            )
            return acc_out, m_out, l_out

        return jax.vmap(_one_split)(jnp.arange(num_splits, dtype=jnp.int32))

    return jax.vmap(_one_batch)(
        q_rot_padded, block_tables.astype(jnp.int32), eff_sl
    )


def _far_splitk_fwht_int4_partials_pallas(
    q_rot_padded: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    eff_seq_lens: jax.Array,
    *,
    layer_idx: jax.Array | int | None = None,
    num_splits: int = 16,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Mosaic TPU `v5p` async-DMA double-buffered Split-K kernel with dynamic `pages_per_split`."""
    is_5d = k_pages.ndim == 5
    if is_5d and layer_idx is None:
        raise ValueError("layer_idx must be provided when k_pages is 5D")

    bsz, h_kv, q_pad, head_dim = q_rot_padded.shape
    max_q_tile = 128
    if q_pad > max_q_tile:
        n_qt = (q_pad + max_q_tile - 1) // max_q_tile
        q_aligned = n_qt * max_q_tile
        q_in = (
            jnp.pad(q_rot_padded, ((0, 0), (0, 0), (0, q_aligned - q_pad), (0, 0)))
            if q_aligned > q_pad
            else q_rot_padded
        )
        q_tiled = (
            q_in.reshape(bsz, h_kv, n_qt, max_q_tile, head_dim)
            .transpose(0, 2, 1, 3, 4)
            .reshape(bsz * n_qt, h_kv, max_q_tile, head_dim)
        )
        bt_tiled = jnp.repeat(block_tables, n_qt, axis=0)
        sl_tiled = jnp.repeat(eff_seq_lens, n_qt, axis=0)
        acc_t, m_t, l_t = _far_splitk_fwht_int4_partials_pallas(
            q_tiled,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            bt_tiled,
            sl_tiled,
            layer_idx=layer_idx,
            num_splits=num_splits,
            scale=scale,
            interpret=interpret,
        )
        acc_s = (
            acc_t.reshape(bsz, n_qt, num_splits, h_kv, max_q_tile, head_dim)
            .transpose(0, 2, 3, 1, 4, 5)
            .reshape(bsz, num_splits, h_kv, q_aligned, head_dim)[:, :, :, :q_pad, :]
        )
        m_s = (
            m_t.reshape(bsz, n_qt, num_splits, h_kv, max_q_tile)
            .transpose(0, 2, 3, 1, 4)
            .reshape(bsz, num_splits, h_kv, q_aligned)[:, :, :, :q_pad]
        )
        l_s = (
            l_t.reshape(bsz, n_qt, num_splits, h_kv, max_q_tile)
            .transpose(0, 2, 3, 1, 4)
            .reshape(bsz, num_splits, h_kv, q_aligned)[:, :, :, :q_pad]
        )
        return acc_s, m_s, l_s

    if q_pad % 8 != 0:
        raise ValueError(f"q_pad={q_pad} must be a multiple of 8 for TPU VMEM")

    page_size = k_pages.shape[-2]
    packed_d = k_pages.shape[-1]
    if page_size != V3_PAGE_SIZE or packed_d != V3_PACKED_HEAD_DIM:
        raise ValueError(
            f"Expected page shape ({V3_PAGE_SIZE}, {V3_PACKED_HEAD_DIM}), got ({page_size}, {packed_d})"
        )

    max_pages = block_tables.shape[1]
    scales_has_8_row = k_scales.ndim == (5 if is_5d else 4)
    sc_w = int(k_scales.shape[-1])
    is_compact_128 = (
        scales_has_8_row
        and int(k_scales.shape[-2]) == 8
        and sc_w == 128
        and page_size == 1024
    )
    if scales_has_8_row and not (is_compact_128 or sc_w == page_size):
        raise ValueError(
            f"Unsupported 8-row scale width {sc_w} for page_size={page_size} (expected 128 or {page_size})"
        )

    # Zero-copy metadata swapaxes(-1, -2): XLA physical layout for u8[..., 1024, 64] already
    # places 1024 as minor, so swapping to (..., 64, 1024) eliminates ALL HBM relayout copies
    # (`temp_bytes == 0` on TPU v5p) and delivers pre-transposed K^T / V^T tiles in VMEM!
    k_sw = jnp.swapaxes(k_pages, -1, -2)
    v_sw = jnp.swapaxes(v_pages, -1, -2)
    ks_in = k_scales if k_scales.dtype in (jnp.float32, jnp.bfloat16) else k_scales.astype(jnp.float32)
    vs_in = v_scales if v_scales.dtype in (jnp.float32, jnp.bfloat16) else v_scales.astype(jnp.float32)

    bt_i32 = block_tables.astype(jnp.int32)
    sl_i32 = jnp.clip(eff_seq_lens.astype(jnp.int32), 0, max_pages * page_size)
    layer_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    q_bf16 = q_rot_padded.astype(jnp.bfloat16)
    scale_log2 = float(scale * LOG2E)
    neg_inf_log2 = float(NEG_INF * LOG2E)

    ks_vmem_shape = (2, 8, sc_w) if scales_has_8_row else (2, page_size)

    def kernel_fn(
        bt_smem,
        sl_smem,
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
        k_sems,
        v_sems,
        ks_sems,
        vs_sems,
    ):
        b = pl.program_id(0)
        h = pl.program_id(1)
        s_idx = pl.program_id(2)

        seq_len = sl_smem[b]
        n_pages = (seq_len + (page_size - 1)) >> 10
        # Dynamic per-sequence strided iteration count (works for ANY max_pages / seq_lens
        # without recompilation and issues ZERO HBM DMAs on empty splits or unused pages!):
        n_iters = jnp.where(
            s_idx < n_pages,
            (n_pages - s_idx + (num_splits - 1)) // num_splits,
            jnp.int32(0),
        )
        has_part = n_iters > 0
        l_idx = layer_smem[0]

        def _dma_start(it_idx):
            gp = it_idx * num_splits + s_idx
            phys = bt_smem[b, gp]
            slot = it_idx & 1
            if is_5d:
                pltpu.make_async_copy(
                    k_hbm.at[l_idx, phys, h, :, :], k_vmem.at[slot], k_sems.at[slot]
                ).start()
                pltpu.make_async_copy(
                    v_hbm.at[l_idx, phys, h, :, :], v_vmem.at[slot], v_sems.at[slot]
                ).start()
                if scales_has_8_row:
                    pltpu.make_async_copy(
                        ks_hbm.at[l_idx, phys, h, :, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).start()
                    pltpu.make_async_copy(
                        vs_hbm.at[l_idx, phys, h, :, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).start()
                else:
                    pltpu.make_async_copy(
                        ks_hbm.at[l_idx, phys, h, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).start()
                    pltpu.make_async_copy(
                        vs_hbm.at[l_idx, phys, h, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).start()
            else:
                pltpu.make_async_copy(
                    k_hbm.at[phys, h, :, :], k_vmem.at[slot], k_sems.at[slot]
                ).start()
                pltpu.make_async_copy(
                    v_hbm.at[phys, h, :, :], v_vmem.at[slot], v_sems.at[slot]
                ).start()
                if scales_has_8_row:
                    pltpu.make_async_copy(
                        ks_hbm.at[phys, h, :, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).start()
                    pltpu.make_async_copy(
                        vs_hbm.at[phys, h, :, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).start()
                else:
                    pltpu.make_async_copy(
                        ks_hbm.at[phys, h, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).start()
                    pltpu.make_async_copy(
                        vs_hbm.at[phys, h, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).start()

        def _dma_wait(it_idx):
            gp = it_idx * num_splits + s_idx
            phys = bt_smem[b, gp]
            slot = it_idx & 1
            if is_5d:
                pltpu.make_async_copy(
                    k_hbm.at[l_idx, phys, h, :, :], k_vmem.at[slot], k_sems.at[slot]
                ).wait()
                pltpu.make_async_copy(
                    v_hbm.at[l_idx, phys, h, :, :], v_vmem.at[slot], v_sems.at[slot]
                ).wait()
                if scales_has_8_row:
                    pltpu.make_async_copy(
                        ks_hbm.at[l_idx, phys, h, :, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).wait()
                    pltpu.make_async_copy(
                        vs_hbm.at[l_idx, phys, h, :, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).wait()
                else:
                    pltpu.make_async_copy(
                        ks_hbm.at[l_idx, phys, h, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).wait()
                    pltpu.make_async_copy(
                        vs_hbm.at[l_idx, phys, h, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).wait()
            else:
                pltpu.make_async_copy(
                    k_hbm.at[phys, h, :, :], k_vmem.at[slot], k_sems.at[slot]
                ).wait()
                pltpu.make_async_copy(
                    v_hbm.at[phys, h, :, :], v_vmem.at[slot], v_sems.at[slot]
                ).wait()
                if scales_has_8_row:
                    pltpu.make_async_copy(
                        ks_hbm.at[phys, h, :, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).wait()
                    pltpu.make_async_copy(
                        vs_hbm.at[phys, h, :, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).wait()
                else:
                    pltpu.make_async_copy(
                        ks_hbm.at[phys, h, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).wait()
                    pltpu.make_async_copy(
                        vs_hbm.at[phys, h, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).wait()

        @pl.when(has_part)
        def _kickoff_first():
            _dma_start(jnp.int32(0))

        q_tile = q_ref[0, 0]  # (q_pad, 128) bf16
        col_offs = jnp.arange(page_size, dtype=jnp.int32)
        init_m2 = jnp.full((q_pad, 1), neg_inf_log2, dtype=jnp.float32)
        init_l = jnp.zeros((q_pad, 1), dtype=jnp.float32)
        init_a = jnp.zeros((q_pad, head_dim), dtype=jnp.float32)

        def _page_body(it_idx, state):
            m2_prev, l_prev, a_prev = state

            @pl.when(it_idx + 1 < n_iters)
            def _prefetch_next():
                _dma_start(it_idx + 1)

            _dma_wait(it_idx)
            slot = it_idx & 1

            # Branchless VMEM nibble unpack on (64, 1024) uint8 -> (128, 1024) bf16
            ku = k_vmem[slot].astype(jnp.int32)
            vu = v_vmem[slot].astype(jnp.int32)
            k_t = jnp.concatenate(
                [(ku & 0x0F) - 8, ((ku >> 4) & 0x0F) - 8], axis=0
            ).astype(jnp.bfloat16)
            v_t = jnp.concatenate(
                [(vu & 0x0F) - 8, ((vu >> 4) & 0x0F) - 8], axis=0
            ).astype(jnp.bfloat16)

            if is_compact_128:
                ks_full = ks_vmem[slot, :, :].astype(jnp.float32)
                vs_full = vs_vmem[slot, :, :].astype(jnp.float32)
                ks_row = jnp.concatenate([ks_full[r : r + 1, :] for r in range(8)], axis=1)
                vs_row = jnp.concatenate([vs_full[r : r + 1, :] for r in range(8)], axis=1)
            elif scales_has_8_row:
                ks_row = ks_vmem[slot, 0:1, :].astype(jnp.float32)
                vs_row = vs_vmem[slot, 0:1, :].astype(jnp.float32)
            else:
                ks_row = ks_vmem[slot][None, :].astype(jnp.float32)
                vs_row = vs_vmem[slot][None, :].astype(jnp.float32)

            gp = it_idx * num_splits + s_idx
            pos = gp * page_size + col_offs
            valid = pos < seq_len  # (1024,)
            ks_safe = jnp.where(valid[None, :], ks_row, 0.0)
            vs_safe = jnp.where(valid[None, :], vs_row, 0.0)

            raw_scores = jax.lax.dot_general(
                q_tile,
                k_t,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # (q_pad, 1024)
            logits2 = jnp.where(
                valid[None, :],
                raw_scores * (ks_safe * scale_log2),
                neg_inf_log2,
            )

            p_max2 = jnp.max(logits2, axis=1, keepdims=True)
            m2_new = jnp.maximum(m2_prev, p_max2)
            alpha = jnp.exp2(m2_prev - m2_new)
            probs = jnp.where(valid[None, :], jnp.exp2(logits2 - m2_new), 0.0)
            l_new = l_prev * alpha + jnp.sum(probs, axis=1, keepdims=True)

            probs_vs = (probs * vs_safe).astype(jnp.bfloat16)
            pv = jax.lax.dot_general(
                probs_vs,
                v_t,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # (q_pad, 128)
            a_new = a_prev * alpha + pv
            return (m2_new, l_new, a_new)

        m2_f, l_f, a_f = jax.lax.fori_loop(
            jnp.int32(0), n_iters, _page_body, (init_m2, init_l, init_a)
        )
        m_nat = jnp.where(has_part, m2_f * (1.0 / LOG2E), jnp.float32(NEG_INF))
        acc_out_ref[0, 0, 0] = jnp.where(has_part, a_f, 0.0)
        m_out_ref[0, 0, 0] = jnp.broadcast_to(m_nat, (q_pad, 128))
        l_out_ref[0, 0, 0] = jnp.broadcast_to(jnp.where(has_part, l_f, 0.0), (q_pad, 128))

    pallas_interpret: Any = False
    if interpret and not _is_tpu_interpret_active():
        pallas_interpret = pltpu.InterpretParams(
            detect_races=True,
            out_of_bounds_reads="raise",
        )

    kv_page_bytes = page_size * packed_d  # 64 KiB per page per tensor
    sc_elem_bytes = 2 if ks_in.dtype == jnp.bfloat16 else 4
    sc_page_bytes = (8 if scales_has_8_row else 1) * page_size * sc_elem_bytes
    far_flops = bsz * h_kv * max_pages * (4 * q_pad * page_size * head_dim + 6 * q_pad * page_size)
    far_trans = bsz * h_kv * max_pages * (q_pad * page_size + q_pad)
    far_bytes = (
        bsz * h_kv * max_pages * (2 * kv_page_bytes + 2 * sc_page_bytes)
        + bsz * h_kv * q_pad * head_dim * 2
        + bsz * num_splits * h_kv * (q_pad * head_dim + 2 * q_pad * 128) * 4
    )

    is_interp = bool(pallas_interpret) or _is_tpu_interpret_active()
    try:
        fwht_cparams = pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            disable_bounds_checks=(not is_interp),
        )
    except TypeError:
        fwht_cparams = pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        )

    acc_s, m_s_128, l_s_128 = pl.pallas_call(
        kernel_fn,
        out_shape=(
            jax.ShapeDtypeStruct((bsz, num_splits, h_kv, q_pad, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bsz, num_splits, h_kv, q_pad, 128), jnp.float32),
            jax.ShapeDtypeStruct((bsz, num_splits, h_kv, q_pad, 128), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(bsz, h_kv, num_splits),
            in_specs=[
                pl.BlockSpec((1, 1, q_pad, head_dim), lambda b, h, s, *_: (b, h, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=(
                pl.BlockSpec((1, 1, 1, q_pad, head_dim), lambda b, h, s, *_: (b, s, h, 0, 0)),
                pl.BlockSpec((1, 1, 1, q_pad, 128), lambda b, h, s, *_: (b, s, h, 0, 0)),
                pl.BlockSpec((1, 1, 1, q_pad, 128), lambda b, h, s, *_: (b, s, h, 0, 0)),
            ),
            scratch_shapes=[
                pltpu.VMEM((2, packed_d, page_size), jnp.uint8),
                pltpu.VMEM((2, packed_d, page_size), jnp.uint8),
                pltpu.VMEM(ks_vmem_shape, ks_in.dtype),
                pltpu.VMEM(ks_vmem_shape, vs_in.dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=fwht_cparams,
        cost_estimate=pl.CostEstimate(
            flops=far_flops,
            transcendentals=far_trans,
            bytes_accessed=far_bytes,
        ),
        interpret=pallas_interpret,
        name=f"v3_far_splitk_fwht_int4_s{num_splits}",
    )(bt_i32, sl_i32, layer_arr, q_bf16, k_sw, v_sw, ks_in, vs_in)

    return acc_s, m_s_128[..., 0], l_s_128[..., 0]


def blockspec_far_splitk_fwht_int4_v3(
    q: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    sinks: jax.Array | None = None,
    *,
    num_far_pages: jax.Array | None = None,
    layer_idx: jax.Array | int | None = None,
    num_splits: int = 16,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
    rotate_k: bool = True,
    rotate_v: bool = False,
    interpret: bool = False,
    use_pallas: bool | None = None,
    return_lse: bool = False,
    return_partials: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
    """Paged Split-K FWHT-INT4 global attention for Inkling 2 Small v3 (`PAGE_SIZE = 1024`).

    Args:
        q: `(B, Q_len, H_q, 128)` or `(B, H_q, 128)` query tensor (`H_q=12, H_kv=2, GQA=6`).
        k_pages, v_pages: `(num_pages, H_kv, 1024, 64) uint8` (or 5D `(L_glob, ...)` with `layer_idx`).
        k_scales, v_scales: `(num_pages, H_kv, 1024)` or `(num_pages, H_kv, 8, 1024)` scales.
        block_tables: `(B, max_pages) int32` page table (works for ANY `max_pages` without recompilation!).
        seq_lens: `(B,) int32` valid KV sequence length per batch item.
        sinks: optional `(B, Q_len, H_q)` or `(B, H_q)` attention sink logits.
        num_far_pages: optional `(B,) int32` page limit when computing strictly far pages.
        rotate_k: apply 1-cycle MXU `q @ H_128` prologue rotation (default `True`).
        rotate_v: apply 1-cycle MXU `o_rot @ H_128` epilogue rotation after Split-K merge (default `False`).
        interpret: run Pallas TPU interpret mode (`detect_races=True, out_of_bounds_reads='raise'`).
        use_pallas: explicit override (`None` auto-selects Pallas on TPU / `check_aot` / `interpret`,
          and pure-JAX reference on CPU).
    """
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")
    if k_pages.dtype != jnp.uint8 or v_pages.dtype != jnp.uint8:
        raise ValueError(
            f"Expected uint8 packed KV pages, got k={k_pages.dtype}, v={v_pages.dtype}"
        )
    is_5d = k_pages.ndim == 5
    if not is_5d and k_pages.ndim != 4:
        raise ValueError(f"Expected 4D or 5D k_pages, got {k_pages.shape}")
    if is_5d and layer_idx is None:
        raise ValueError("layer_idx must be provided when k_pages is 5D")

    squeeze_q = q.ndim == 3
    q_4d = q[:, None, :, :] if squeeze_q else q
    if q_4d.ndim != 4 or q_4d.shape[-1] != HEAD_DIM:
        raise ValueError(f"Expected q shape (B, Q, H_q, {HEAD_DIM}) or (B, H_q, {HEAD_DIM}), got {q.shape}")

    bsz, q_len, h_q, head_dim = q_4d.shape
    h_kv = k_pages.shape[-3]
    page_size = k_pages.shape[-2]
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    gqa = h_q // h_kv
    q_grp = q_len * gqa
    q_pad = ((q_grp + 7) // 8) * 8

    # 1. Single 1-cycle MXU Hadamard prologue rotation on Q (`(q @ H_128) @ (k @ H_128)^T == q @ k^T`)
    q_work = fwht_rotate_128(q_4d.astype(jnp.bfloat16), dtype=jnp.bfloat16) if rotate_k else q_4d.astype(jnp.bfloat16)
    q_h = (
        q_work.reshape(bsz, q_len, h_kv, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, q_grp, head_dim)
    )
    q_padded = (
        jnp.pad(q_h, ((0, 0), (0, 0), (0, q_pad - q_grp), (0, 0)))
        if q_pad > q_grp
        else q_h
    )

    eff_seq_lens = seq_lens.astype(jnp.int32)
    if num_far_pages is not None:
        eff_seq_lens = jnp.minimum(eff_seq_lens, num_far_pages.astype(jnp.int32) * page_size)
    eff_seq_lens = jnp.maximum(eff_seq_lens, 0)

    # 2. Dispatch Pallas TPU v5p kernel or CPU JAX fallback
    run_pallas = _should_use_pallas(use_pallas, interpret)
    if run_pallas:
        acc_s, m_s, l_s = _far_splitk_fwht_int4_partials_pallas(
            q_padded,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_tables,
            eff_seq_lens,
            layer_idx=layer_idx,
            num_splits=num_splits,
            scale=scale,
            interpret=interpret,
        )
    else:
        kp = k_pages[layer_idx] if is_5d else k_pages
        vp = v_pages[layer_idx] if is_5d else v_pages
        ks = k_scales[layer_idx] if is_5d else k_scales
        vs = v_scales[layer_idx] if is_5d else v_scales
        acc_s, m_s, l_s = _far_splitk_fwht_int4_partials_ref(
            q_padded,
            kp,
            vp,
            ks,
            vs,
            block_tables,
            eff_seq_lens,
            num_splits=num_splits,
            scale=scale,
        )

    if return_partials:
        return acc_s, m_s, l_s

    # 3. Online-softmax merge across Split-K partials + optional Attention Sinks
    acc_s = acc_s[:, :, :, :q_grp, :]
    m_s = m_s[:, :, :, :q_grp]
    l_s = l_s[:, :, :, :q_grp]

    m_far = jnp.max(m_s, axis=1)  # (B, H_kv, q_grp)
    w_s = jnp.exp2((m_s - m_far[:, None, :, :]) * LOG2E)
    l_far = jnp.sum(l_s * w_s, axis=1)
    acc_far = jnp.sum(acc_s * w_s[:, :, :, :, None], axis=1)

    if sinks is not None:
        sinks_4d = (
            jnp.broadcast_to(sinks[:, None, :], (bsz, q_len, h_q))
            if sinks.ndim == 2
            else sinks
        )
        sinks_h = (
            sinks_4d.astype(jnp.float32)
            .reshape(bsz, q_len, h_kv, gqa)
            .transpose(0, 2, 1, 3)
            .reshape(bsz, h_kv, q_grp)
        )
        m_all = jnp.maximum(m_far, sinks_h)
        w_far = jnp.exp2((m_far - m_all) * LOG2E)
        w_sink = jnp.exp2((sinks_h - m_all) * LOG2E)
        l_all = l_far * w_far + w_sink
        out_h = (acc_far * w_far[:, :, :, None]) / jnp.maximum(l_all[:, :, :, None], 1e-12)
        lse_h = m_all + jnp.log(jnp.maximum(l_all, 1e-30))
    else:
        m_all = m_far
        l_all = l_far
        has_any = l_all > 0.0
        out_h = jnp.where(
            has_any[:, :, :, None],
            acc_far / jnp.maximum(l_all[:, :, :, None], 1e-30),
            0.0,
        )
        lse_h = jnp.where(has_any, m_all + jnp.log(jnp.maximum(l_all, 1e-30)), -jnp.inf)

    # 4. Inverse Walsh-Hadamard rotation on merged output when V is rotated (`(P @ (V @ H)) @ H == P @ V`)
    if rotate_v:
        out_h = fwht_rotate_128(out_h, dtype=jnp.float32)

    out_4d = (
        out_h.reshape(bsz, h_kv, q_len, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, q_len, h_q, head_dim)
        .astype(jnp.bfloat16)
    )
    out_final = out_4d[:, 0, :, :] if squeeze_q else out_4d

    if return_lse:
        lse_4d = (
            lse_h.reshape(bsz, h_kv, q_len, gqa)
            .transpose(0, 2, 1, 3)
            .reshape(bsz, q_len, h_q)
        )
        lse_final = lse_4d[:, 0, :] if squeeze_q else lse_4d
        return out_final, lse_final
    return out_final


def _near_tail_attention_v3(
    q: jax.Array,
    r: jax.Array,
    rel_bias_w: jax.Array,
    kn_bf16: jax.Array,
    vn_bf16: jax.Array,
    near_logical: jax.Array,
    q_positions: jax.Array,
    seq_lens: jax.Array,
    *,
    k_new: jax.Array | None = None,
    v_new: jax.Array | None = None,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute exact Inkling 2 Near-tail (`<= 2` pages = `<= 2048` tokens) bounded-RelBias stats."""
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = kn_bf16.shape[1]
    two_pages = kn_bf16.shape[2]
    page_size = two_pages // 2
    gqa = h_q // h_kv
    q_grp = q_len * gqa

    q_h = (
        q.astype(jnp.bfloat16)
        .reshape(bsz, q_len, h_kv, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, q_grp, head_dim)
    )
    q_pos_min = jnp.min(q_positions, axis=1)
    k_pos = (
        near_logical[:, :, None] * page_size
        + jnp.arange(page_size, dtype=jnp.int32)[None, None, :]
    ).reshape(bsz, two_pages)
    q_pos_g = jnp.repeat(q_positions, gqa, axis=1)
    dist = q_pos_g[:, :, None] - k_pos[:, None, :]
    prior_limit = (
        q_pos_min[:, None, None]
        if (k_new is not None and v_new is not None)
        else seq_lens[:, None, None]
    )
    valid_near = (k_pos[:, None, :] < prior_limit) & (dist >= 0)

    rel_bias = _compute_rel_bias_fast(r, rel_bias_w, q_positions, k_pos, h_kv=h_kv)
    near_logits = (
        jnp.einsum(
            "bhqd,bhkd->bhqk",
            q_h,
            kn_bf16,
            preferred_element_type=jnp.float32,
        )
        * scale
        + rel_bias
    )
    near_logits = jnp.where(valid_near[:, None, :, :], near_logits, NEG_INF)
    m_near = jnp.max(near_logits, axis=-1)
    p_near = jnp.where(
        valid_near[:, None, :, :],
        jnp.exp2((near_logits - m_near[:, :, :, None]) * LOG2E),
        0.0,
    )
    l_near = jnp.sum(p_near, axis=-1)
    acc_near = jnp.einsum(
        "bhqk,bhkd->bhqd",
        p_near.astype(jnp.bfloat16),
        vn_bf16,
        preferred_element_type=jnp.float32,
    )

    if k_new is not None and v_new is not None:
        kc_bf16 = k_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
        vc_bf16 = v_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
        dist_c = q_pos_g[:, :, None] - q_positions[:, None, :]
        valid_c = dist_c >= 0
        rb_c = _compute_rel_bias_fast(r, rel_bias_w, q_positions, q_positions, h_kv=h_kv)
        lg_c = (
            jnp.einsum(
                "bhqd,bhkd->bhqk",
                q_h,
                kc_bf16,
                preferred_element_type=jnp.float32,
            )
            * scale
            + rb_c
        )
        lg_c = jnp.where(valid_c[:, None, :, :], lg_c, NEG_INF)
        m_c = jnp.max(lg_c, axis=-1)
        p_c = jnp.where(
            valid_c[:, None, :, :],
            jnp.exp2((lg_c - m_c[:, :, :, None]) * LOG2E),
            0.0,
        )
        l_c = jnp.sum(p_c, axis=-1)
        acc_c = jnp.einsum(
            "bhqk,bhkd->bhqd",
            p_c.astype(jnp.bfloat16),
            vc_bf16,
            preferred_element_type=jnp.float32,
        )
        m_n2 = jnp.maximum(m_near, m_c)
        wn1 = jnp.exp2((m_near - m_n2) * LOG2E)
        wn2 = jnp.exp2((m_c - m_n2) * LOG2E)
        l_near = l_near * wn1 + l_c * wn2
        acc_near = acc_near * wn1[:, :, :, None] + acc_c * wn2[:, :, :, None]
        m_near = m_n2

    return acc_near, m_near, l_near


def global_paged_attention_fwht_int4_v3(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    q_positions: jax.Array,
    seq_lens: jax.Array,
    *,
    k_new: jax.Array | None = None,
    v_new: jax.Array | None = None,
    layer_idx: jax.Array | int | None = None,
    num_splits: int = 16,
    rotate_k: bool = True,
    rotate_v: bool = False,
    interpret: bool = False,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Full v3 291K Global Paged Attention over uniform FWHT-INT4 `uint8` pages (`2x` smaller KV)."""
    is_5d = k_pages.ndim == 5
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = k_pages.shape[-3]
    page_size = k_pages.shape[-2]
    gqa = h_q // h_kv
    q_grp = q_len * gqa
    scale = 1.0 / math.sqrt(head_dim)

    total_pages = (seq_lens + page_size - 1) // page_size
    q_pos_min = jnp.min(q_positions, axis=1)
    far_tok_limit = jnp.maximum(q_pos_min - REL_EXTENT + 1, 0)
    num_far_pages = jnp.minimum(far_tok_limit // page_size, jnp.maximum(total_pages - 2, 0))

    has_far = jnp.any(num_far_pages > 0)

    def _run_far(_):
        a_s, m_s, l_s = blockspec_far_splitk_fwht_int4_v3(
            q,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_tables,
            seq_lens,
            num_far_pages=num_far_pages,
            layer_idx=layer_idx,
            num_splits=num_splits,
            scale=scale,
            rotate_k=rotate_k,
            rotate_v=False,
            interpret=interpret,
            use_pallas=use_pallas,
            return_partials=True,
        )
        a_s = a_s[:, :, :, :q_grp, :]
        m_s = m_s[:, :, :, :q_grp]
        l_s = l_s[:, :, :, :q_grp]
        mf = jnp.max(m_s, axis=1)
        ws = jnp.exp2((m_s - mf[:, None, :, :]) * LOG2E)
        lf = jnp.sum(l_s * ws, axis=1)
        af = jnp.sum(a_s * ws[:, :, :, :, None], axis=1)
        if rotate_v:
            af = fwht_rotate_128(af, dtype=jnp.float32)
        return af, mf, lf

    def _empty_far(_):
        return (
            jnp.zeros((bsz, h_kv, q_grp, head_dim), dtype=jnp.float32),
            jnp.full((bsz, h_kv, q_grp), NEG_INF, dtype=jnp.float32),
            jnp.zeros((bsz, h_kv, q_grp), dtype=jnp.float32),
        )

    acc_far, m_far, l_far = jax.lax.cond(has_far, _run_far, _empty_far, None)

    max_pages = block_tables.shape[1]
    p0_idx = jnp.minimum(num_far_pages, max_pages - 1)
    p1_idx = jnp.minimum(num_far_pages + 1, max_pages - 1)
    near_logical = jnp.stack([num_far_pages, num_far_pages + 1], axis=1)
    near_phys = jnp.stack(
        [block_tables[jnp.arange(bsz), p0_idx], block_tables[jnp.arange(bsz), p1_idx]],
        axis=1,
    )

    kp_pool = k_pages[layer_idx] if is_5d else k_pages
    vp_pool = v_pages[layer_idx] if is_5d else v_pages
    ks_pool = k_scales[layer_idx] if is_5d else k_scales
    vs_pool = v_scales[layer_idx] if is_5d else v_scales
    ks_3d = _extract_scale_3d(ks_pool, kp_pool.shape[0], h_kv, page_size)
    vs_3d = _extract_scale_3d(vs_pool, vp_pool.shape[0], h_kv, page_size)

    # Mask NaN-poisoned scales on out-of-range near tail slots before dequantization
    near_k_pos = (
        near_logical[:, :, None] * page_size
        + jnp.arange(page_size, dtype=jnp.int32)[None, None, :]
    )  # (B, 2, 1024)
    prior_cap = q_pos_min[:, None, None] if (k_new is not None and v_new is not None) else seq_lens[:, None, None]
    valid_near_slot = near_k_pos < prior_cap
    ks_near = jnp.where(valid_near_slot[:, :, None, :], ks_3d[near_phys].astype(jnp.float32), 0.0)
    vs_near = jnp.where(valid_near_slot[:, :, None, :], vs_3d[near_phys].astype(jnp.float32), 0.0)

    kn = (
        dequant_unpack_int4_v3(kp_pool[near_phys], ks_near, unrotate=rotate_k, dtype=jnp.bfloat16)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, 2 * page_size, head_dim)
    )
    vn = (
        dequant_unpack_int4_v3(vp_pool[near_phys], vs_near, unrotate=rotate_v, dtype=jnp.bfloat16)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, 2 * page_size, head_dim)
    )

    acc_near, m_near, l_near = _near_tail_attention_v3(
        q,
        r,
        rel_bias_w,
        kn,
        vn,
        near_logical,
        q_positions,
        seq_lens,
        k_new=k_new,
        v_new=v_new,
        scale=scale,
    )

    sinks_h = (
        sinks.astype(jnp.float32)
        .reshape(bsz, q_len, h_kv, gqa)
        .transpose(0, 2, 1, 3)
        .reshape(bsz, h_kv, q_grp)
    )
    m_all = jnp.maximum(jnp.maximum(m_far, m_near), sinks_h)
    w_far = jnp.exp2((m_far - m_all) * LOG2E)
    w_near = jnp.exp2((m_near - m_all) * LOG2E)
    w_sink = jnp.exp2((sinks_h - m_all) * LOG2E)
    l_all = l_far * w_far + l_near * w_near + w_sink
    out_h = (acc_far * w_far[:, :, :, None] + acc_near * w_near[:, :, :, None]) / jnp.maximum(
        l_all[:, :, :, None], 1e-12
    )
    return (
        out_h.reshape(bsz, h_kv, q_len, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, q_len, h_q, head_dim)
        .astype(jnp.bfloat16)
    )


def adaptive_near_int8_far_fwht_int4_v3(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_far_pages_u8: jax.Array,
    v_far_pages_u8: jax.Array,
    k_far_scales: jax.Array,
    v_far_scales: jax.Array,
    k_near_pages_i8: jax.Array,
    v_near_pages_i8: jax.Array,
    k_near_scales: jax.Array,
    v_near_scales: jax.Array,
    far_block_tables: jax.Array,
    near_phys_pages: jax.Array,
    q_positions: jax.Array,
    seq_lens: jax.Array,
    *,
    k_new: jax.Array | None = None,
    v_new: jax.Array | None = None,
    layer_idx: jax.Array | int | None = None,
    num_splits: int = 16,
    rotate_k: bool = True,
    rotate_v: bool = False,
    interpret: bool = False,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Adaptive Near-INT8 (`<= 2` pages) + Far-FWHT-INT4 (`dist >= 1024`) Global Attention for v3."""
    is_5d_near = k_near_pages_i8.ndim == 5
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = k_far_pages_u8.shape[-3]
    page_size = k_far_pages_u8.shape[-2]
    gqa = h_q // h_kv
    q_grp = q_len * gqa
    scale = 1.0 / math.sqrt(head_dim)

    total_pages = (seq_lens + page_size - 1) // page_size
    q_pos_min = jnp.min(q_positions, axis=1)
    far_tok_limit = jnp.maximum(q_pos_min - REL_EXTENT + 1, 0)
    num_far_pages = jnp.minimum(far_tok_limit // page_size, jnp.maximum(total_pages - 2, 0))
    has_far = jnp.any(num_far_pages > 0)

    def _run_far(_):
        a_s, m_s, l_s = blockspec_far_splitk_fwht_int4_v3(
            q,
            k_far_pages_u8,
            v_far_pages_u8,
            k_far_scales,
            v_far_scales,
            far_block_tables,
            seq_lens,
            num_far_pages=num_far_pages,
            layer_idx=layer_idx,
            num_splits=num_splits,
            scale=scale,
            rotate_k=rotate_k,
            rotate_v=False,
            interpret=interpret,
            use_pallas=use_pallas,
            return_partials=True,
        )
        a_s = a_s[:, :, :, :q_grp, :]
        m_s = m_s[:, :, :, :q_grp]
        l_s = l_s[:, :, :, :q_grp]
        mf = jnp.max(m_s, axis=1)
        ws = jnp.exp2((m_s - mf[:, None, :, :]) * LOG2E)
        lf = jnp.sum(l_s * ws, axis=1)
        af = jnp.sum(a_s * ws[:, :, :, :, None], axis=1)
        if rotate_v:
            af = fwht_rotate_128(af, dtype=jnp.float32)
        return af, mf, lf

    def _empty_far(_):
        return (
            jnp.zeros((bsz, h_kv, q_grp, head_dim), dtype=jnp.float32),
            jnp.full((bsz, h_kv, q_grp), NEG_INF, dtype=jnp.float32),
            jnp.zeros((bsz, h_kv, q_grp), dtype=jnp.float32),
        )

    acc_far, m_far, l_far = jax.lax.cond(has_far, _run_far, _empty_far, None)

    near_logical = jnp.stack([num_far_pages, num_far_pages + 1], axis=1)
    kn_pool = k_near_pages_i8[layer_idx] if is_5d_near else k_near_pages_i8
    vn_pool = v_near_pages_i8[layer_idx] if is_5d_near else v_near_pages_i8
    ksn_pool = k_near_scales[layer_idx] if is_5d_near else k_near_scales
    vsn_pool = v_near_scales[layer_idx] if is_5d_near else v_near_scales
    ksn_3d = _extract_scale_3d(ksn_pool, kn_pool.shape[0], h_kv, page_size)
    vsn_3d = _extract_scale_3d(vsn_pool, vn_pool.shape[0], h_kv, page_size)

    near_k_pos = (
        near_logical[:, :, None] * page_size
        + jnp.arange(page_size, dtype=jnp.int32)[None, None, :]
    )
    prior_cap = q_pos_min[:, None, None] if (k_new is not None and v_new is not None) else seq_lens[:, None, None]
    valid_near_slot = near_k_pos < prior_cap
    ks_near = jnp.where(valid_near_slot[:, :, None, :], ksn_3d[near_phys_pages].astype(jnp.float32), 0.0)
    vs_near = jnp.where(valid_near_slot[:, :, None, :], vsn_3d[near_phys_pages].astype(jnp.float32), 0.0)

    kn = (
        (kn_pool[near_phys_pages].astype(jnp.float32) * ks_near[..., None])
        .astype(jnp.bfloat16)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, 2 * page_size, head_dim)
    )
    vn = (
        (vn_pool[near_phys_pages].astype(jnp.float32) * vs_near[..., None])
        .astype(jnp.bfloat16)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, 2 * page_size, head_dim)
    )

    acc_near, m_near, l_near = _near_tail_attention_v3(
        q,
        r,
        rel_bias_w,
        kn,
        vn,
        near_logical,
        q_positions,
        seq_lens,
        k_new=k_new,
        v_new=v_new,
        scale=scale,
    )

    sinks_h = (
        sinks.astype(jnp.float32)
        .reshape(bsz, q_len, h_kv, gqa)
        .transpose(0, 2, 1, 3)
        .reshape(bsz, h_kv, q_grp)
    )
    m_all = jnp.maximum(jnp.maximum(m_far, m_near), sinks_h)
    w_far = jnp.exp2((m_far - m_all) * LOG2E)
    w_near = jnp.exp2((m_near - m_all) * LOG2E)
    w_sink = jnp.exp2((sinks_h - m_all) * LOG2E)
    l_all = l_far * w_far + l_near * w_near + w_sink
    out_h = (acc_far * w_far[:, :, :, None] + acc_near * w_near[:, :, :, None]) / jnp.maximum(
        l_all[:, :, :, None], 1e-12
    )
    return (
        out_h.reshape(bsz, h_kv, q_len, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, q_len, h_q, head_dim)
        .astype(jnp.bfloat16)
    )
