# cython: annotation_typing=False
"""Exact near-window attention over paged KV for short decode and verify."""

from __future__ import annotations


import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.kernels.attention.common import LOG2E, NEG_INF, _mosaic_cparams


def global_near_subpage_pallas_v3(
    q_h: jax.Array,           # (B, H_kv, q_grp, 128) bf16
    r: jax.Array,             # (B, Q_len, H_q, 16) bf16
    rel_bias_w: jax.Array,    # (1024, 16) bf16
    k_pages: jax.Array,       # (L_glob, num_pages, H_kv, 1024, 128) int8/int4
    v_pages: jax.Array,       # (L_glob, num_pages, H_kv, 1024, 128) int8/int4
    k_scales: jax.Array,      # (L_glob, num_pages, H_kv, 8, 1024) bf16
    v_scales: jax.Array,      # (L_glob, num_pages, H_kv, 8, 1024) bf16
    near_phys: jax.Array,     # (B, 2) int32
    near_k_start: jax.Array,  # (B,) int32
    q_positions: jax.Array,   # (B, Q_len) int32
    prior_limit: jax.Array,   # (B,) int32
    *,
    layer_idx: jax.Array | int,
    scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sub-page 128-token chunked Pallas Global Near-Tail attention (`0` XLA gather copies!).

    Eliminates the 100x HBM amplification at short contexts (`ctx=128` streams 1 chunk = 32 KiB
    instead of gathering 2 full 1024-token pages = 5 MiB!) and removes intermediate HBM writes
    across all context lengths (`ctx=128..291K`). Uses double-buffered `128`-token async DMAs
    and aligned `pltpu.roll` relative-position bias extraction in VMEM.

    Currently supports `Q_len == 1` (`B >= 1`, `g_ratio <= 8`, `page_size == 1024`, `D == 128`).
    Returns `(acc_near: (B, H_kv, g_ratio, 128) f32, m_near: (B, H_kv, g_ratio) f32, l_near: (B, H_kv, g_ratio) f32)`.
    """
    bsz, h_kv, q_grp, head_dim = q_h.shape
    d_rel = int(r.shape[-1])
    page_size = int(k_pages.shape[-2])
    chunk_k = 128
    chunks_per_page = page_size // chunk_k  # 8
    scale_log2 = float(scale * LOG2E)

    q_pad = ((q_grp + 7) // 8) * 8
    pad_q = q_pad - q_grp
    q_8 = jnp.pad(q_h.astype(jnp.bfloat16), ((0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q else q_h.astype(jnp.bfloat16)
    r_h = r[:, 0, :, :].reshape(bsz, h_kv, q_grp, d_rel).astype(jnp.bfloat16)
    r_8 = jnp.pad(r_h, ((0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q else r_h

    # Reversed-transposed rel_bias `(16, 1024)` bf16 (32 KiB, 100% tile-aligned!)
    rbw_rev_t = rel_bias_w.astype(jnp.bfloat16)[::-1, :].T  # (16, 1024)

    p0_arr = near_phys[:, 0].astype(jnp.int32)
    p1_arr = near_phys[:, 1].astype(jnp.int32)
    nks_arr = near_k_start.astype(jnp.int32)
    qp_arr = q_positions[:, 0].astype(jnp.int32)
    plim_arr = prior_limit.astype(jnp.int32)
    valid_len = jnp.clip(plim_arr - nks_arr, 0, 2 * page_size)
    n_chunks_arr = (valid_len + chunk_k - 1) // chunk_k  # (B,) in 0..16
    l_arr = jnp.asarray([layer_idx], dtype=jnp.int32)

    is_compact_128 = int(k_scales.shape[-1]) == 128

    def _kfn(
        p0_s, p1_s, nks_s, qp_s, plim_s, nch_s, ly_s,
        q_ref, r_ref, rbw_ref,
        kp_hbm, vp_hbm, ks_hbm, vs_hbm,
        acc_out_ref, m_out_ref, l_out_ref,
        k_vmem, v_vmem, ks_vmem, vs_vmem,
        rb_pad_vmem,
        acc_vmem, m_vmem, l_vmem,
        sem_k, sem_v, sem_ks, sem_vs,
    ):
        b = pl.program_id(0)
        h = pl.program_id(1)
        l_i = ly_s[0]
        p0 = p0_s[b]
        p1 = p1_s[b]
        nks = nks_s[b]
        qp = qp_s[b]
        plim = plim_s[b]
        nch = nch_s[b]

        q_t = q_ref[0, 0]  # (8, 128) bf16
        r_t = r_ref[0, 0]  # (8, 16) bf16

        # Precompute `(8, 3072)` zero-padded reversed rel_bias scores in VMEM (96 KiB, 1 MXU op!)
        # Layout: [0..1023] = 0 (dist >= 1024), [1024..2047] = rb_rev (col 2047-d = rel_bias[d]), [2048..3071] = 0
        rb_scores = jax.lax.dot_general(
            r_t, rbw_ref[...], dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ) * LOG2E  # (8, 1024)
        z_1024 = jnp.zeros((q_pad, page_size), dtype=jnp.float32)
        rb_pad_vmem[:, pl.ds(0, page_size)] = z_1024
        rb_pad_vmem[:, pl.ds(page_size, page_size)] = rb_scores
        rb_pad_vmem[:, pl.ds(2 * page_size, page_size)] = z_1024

        acc_vmem[...] = jnp.zeros((q_pad, head_dim), dtype=jnp.float32)
        m_vmem[...] = jnp.full((q_pad, 128), jnp.float32(NEG_INF), dtype=jnp.float32)
        l_vmem[...] = jnp.zeros((q_pad, 128), dtype=jnp.float32)

        def _chunk_src(ci):
            is_p1 = ci >= chunks_per_page
            phys = jax.lax.select(is_p1, p1, p0)
            off = (ci & (chunks_per_page - 1)) * chunk_k
            sc_off = jnp.int32(0) if is_compact_128 else off
            return (
                kp_hbm.at[l_i, phys, h, pl.ds(off, chunk_k), :],
                vp_hbm.at[l_i, phys, h, pl.ds(off, chunk_k), :],
                ks_hbm.at[l_i, phys, h, :, pl.ds(sc_off, chunk_k)],
                vs_hbm.at[l_i, phys, h, :, pl.ds(sc_off, chunk_k)],
            )

        def _start_c(slot, ci):
            ks, vs, ksc, vsc = _chunk_src(ci)
            pltpu.make_async_copy(ks, k_vmem.at[slot], sem_k.at[slot]).start()
            pltpu.make_async_copy(vs, v_vmem.at[slot], sem_v.at[slot]).start()
            pltpu.make_async_copy(ksc, ks_vmem.at[slot], sem_ks.at[slot]).start()
            pltpu.make_async_copy(vsc, vs_vmem.at[slot], sem_vs.at[slot]).start()

        def _wait_c(slot, ci):
            ks, vs, ksc, vsc = _chunk_src(ci)
            pltpu.make_async_copy(ks, k_vmem.at[slot], sem_k.at[slot]).wait()
            pltpu.make_async_copy(vs, v_vmem.at[slot], sem_v.at[slot]).wait()
            pltpu.make_async_copy(ksc, ks_vmem.at[slot], sem_ks.at[slot]).wait()
            pltpu.make_async_copy(vsc, vs_vmem.at[slot], sem_vs.at[slot]).wait()

        @pl.when(nch > 0)
        def _run_chunks():
            _start_c(0, jnp.int32(0))
            j_128 = jnp.broadcast_to(jnp.arange(chunk_k, dtype=jnp.int32)[None, :], (q_pad, chunk_k))

            def _body(ci, _):
                sl = ci & 1
                nsl = (ci + 1) & 1

                @pl.when(ci + 1 < nch)
                def _pref():
                    _start_c(nsl, ci + 1)

                _wait_c(sl, ci)
                k_t = k_vmem.at[sl][...].astype(jnp.bfloat16)          # (128, 128)
                v_t = v_vmem.at[sl][...].astype(jnp.bfloat16)          # (128, 128)
                if is_compact_128:
                    r_ci = ci & (chunks_per_page - 1)
                    rmask = jax.lax.broadcasted_iota(jnp.int32, (8, chunk_k), 0) == r_ci
                    ks_t = jnp.sum(
                        jnp.where(rmask, ks_vmem.at[sl][...].astype(jnp.float32), 0.0), axis=0, keepdims=True
                    ) * scale_log2
                    vs_t = jnp.sum(
                        jnp.where(rmask, vs_vmem.at[sl][...].astype(jnp.float32), 0.0), axis=0, keepdims=True
                    )
                else:
                    ks_t = ks_vmem.at[sl][0:1, :].astype(jnp.float32) * scale_log2  # (1, 128)
                    vs_t = vs_vmem.at[sl][0:1, :].astype(jnp.float32)      # (1, 128)

                # Extract exact 128-wide rel_bias window via 128-aligned read + hardware pltpu.roll!
                k_base = nks + ci * chunk_k
                d_hi = qp - k_base
                start_u = jnp.clip(jnp.int32(2 * page_size - 1) - d_hi, jnp.int32(0), jnp.int32(3 * page_size - 2 * chunk_k))
                blk_u = start_u >> 7
                mod_u = start_u & 127
                # Load 2 adjacent 128-col blocks (256 cols) & left-roll by mod_u
                rb_pair = rb_pad_vmem[:, pl.ds(blk_u * chunk_k, 2 * chunk_k)]  # (8, 256)
                rb_c = pltpu.roll(rb_pair, shift=(2 * chunk_k - mod_u) & (2 * chunk_k - 1), axis=1)[:, :chunk_k]

                k_pos_c = k_base + j_128
                valid_c = (k_pos_c < plim) & (k_pos_c <= qp)

                lg_c = jax.lax.dot_general(
                    q_t, k_t, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ) * ks_t + rb_c
                lg_c = jnp.where(valid_c, lg_c, jnp.float32(NEG_INF))

                m_prev = m_vmem[:, 0:1]
                l_prev = l_vmem[:, 0:1]
                m_c = jnp.max(lg_c, axis=-1, keepdims=True)
                m_new = jnp.maximum(m_prev, m_c)
                alpha = jnp.exp2(m_prev - m_new)
                p_c = jnp.where(valid_c, jnp.exp2(lg_c - m_new), jnp.float32(0.0))
                l_new = l_prev * alpha + jnp.sum(p_c, axis=-1, keepdims=True)

                # Tail rows past `plim` belong to whoever used the page before: mask the product so a
                # stale NaN V scale there cannot turn 0 * NaN into NaN.
                p_vs = jnp.where(valid_c, p_c * vs_t, jnp.float32(0.0)).astype(jnp.bfloat16)
                acc_c = jax.lax.dot_general(
                    p_vs, v_t, dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
                acc_vmem[...] = acc_vmem[...] * alpha + acc_c
                m_vmem[...] = jnp.broadcast_to(m_new, (q_pad, 128))
                l_vmem[...] = jnp.broadcast_to(l_new, (q_pad, 128))
                return None

            jax.lax.fori_loop(jnp.int32(0), nch, _body, None)

        acc_out_ref[0, 0] = acc_vmem[...]
        # Convert log2-scaled m back to natural-log domain to match `global_paged_attention_v3` merge!
        m_nat = jnp.where(l_vmem[...] > 0.0, m_vmem[...] * jnp.float32(1.0 / LOG2E), jnp.float32(NEG_INF))
        m_out_ref[0, 0] = m_nat
        l_out_ref[0, 0] = l_vmem[...]

    acc_8, m_8, l_8 = pl.pallas_call(
        _kfn,
        out_shape=[
            jax.ShapeDtypeStruct((bsz, h_kv, q_pad, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bsz, h_kv, q_pad, 128), jnp.float32),
            jax.ShapeDtypeStruct((bsz, h_kv, q_pad, 128), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=7,
            grid=(bsz, h_kv),
            in_specs=[
                pl.BlockSpec((1, 1, q_pad, head_dim), lambda b, h, *_: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, q_pad, d_rel), lambda b, h, *_: (b, h, 0, 0)),
                pl.BlockSpec((d_rel, page_size), lambda b, h, *_: (0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=[
                pl.BlockSpec((1, 1, q_pad, head_dim), lambda b, h, *_: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, q_pad, 128), lambda b, h, *_: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, q_pad, 128), lambda b, h, *_: (b, h, 0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((2, chunk_k, head_dim), k_pages.dtype),
                pltpu.VMEM((2, chunk_k, head_dim), v_pages.dtype),
                pltpu.VMEM((2, 8, chunk_k), k_scales.dtype),
                pltpu.VMEM((2, 8, chunk_k), v_scales.dtype),
                pltpu.VMEM((q_pad, 3 * page_size), jnp.float32),
                pltpu.VMEM((q_pad, head_dim), jnp.float32),
                pltpu.VMEM((q_pad, 128), jnp.float32),
                pltpu.VMEM((q_pad, 128), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel", "parallel"), vmem_limit_bytes=32 * 1024 * 1024),
        name="inkling2_v5p_global_near_subpage",
    )(p0_arr, p1_arr, nks_arr, qp_arr, plim_arr, n_chunks_arr, l_arr, q_8, r_8, rbw_rev_t, k_pages, v_pages, k_scales, v_scales)

    return acc_8[:, :, :q_grp, :], m_8[:, :, :q_grp, 0], l_8[:, :, :q_grp, 0]
