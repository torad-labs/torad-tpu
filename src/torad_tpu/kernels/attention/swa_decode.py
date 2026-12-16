# cython: annotation_typing=False
"""Single-token sliding-window decode, standalone or fused with projection and ring updates."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.kernels.attention.common import LOG2E, NEG_INF, _mosaic_cparams
from torad_tpu.kernels.defaults import SLIDING_WINDOW_SIZE


def swa_ring_m1_pallas_v3(
    q: jax.Array,          # (1, 1, H_q=12, 128) bf16
    r: jax.Array,          # (1, 1, H_q=12, 16) bf16
    sinks: jax.Array,      # (1, 1, H_q=12) bf16/f32
    rel_bias_w: jax.Array, # (1024, 16) bf16 (or ignored if rel_bias_rev_t is passed)
    k_ring: jax.Array,     # (1, 2, 1024, 128) int8 OR 5D (L, S, 2, 1024, 128) w/ layer_idx + slot_id
    v_ring: jax.Array,     # (1, 2, 1024, 128) int8 OR 5D (L, S, 2, 1024, 128)
    k_ring_sc: jax.Array,  # (1, 2, 1024) bf16 OR 4D (L, S, 2, 1024)
    v_ring_sc: jax.Array,  # (1, 2, 1024) bf16 OR 4D (L, S, 2, 1024)
    ring_pos: jax.Array,   # (1, 1024) int32
    q_positions: jax.Array,# (1, 1) int32
    *,
    k_new: jax.Array,      # (1, 1, 2, 128) bf16
    v_new: jax.Array,      # (1, 1, 2, 128) bf16
    sliding_window: int = SLIDING_WINDOW_SIZE,
    rbw_aligned: jax.Array | None = None,  # optional pre-sliced (1024, 16) cyclic-aligned rel_bias_w
    valid_f32: jax.Array | None = None,    # optional hoisted (8, 1024) f32 ring mask
    layer_idx: jax.Array | int | None = None,
    slot_id: jax.Array | int | None = None,
    rel_bias_rev_t: jax.Array | None = None,  # optional (16, 1024) or (L, 16, 1024) bf16 for VMEM pltpu.roll!
    gate: jax.Array | None = None,            # optional (1, 1, H_q*128) bf16 fused sigmoid gate in VMEM!
    return_padded8: bool = False,             # when True, returns (8, H_q*128) bf16 (0 pad into w_o!)
) -> jax.Array:
    """VMEM-fused Dual-TensorCore Pallas SWA Ring Attention for B=1, Q=1 (direct 5D DMA + VMEM roll + fused gate!).

    Eliminates:
      - 40 MB/step HBM->HBM `swa_kr_ro[swa_i, slot_ids]` pre-gathers via direct 5D `PrefetchScalarGridSpec` DMA.
      - 60 MiB/step hoisted `_rbw_2x` copy & 8x lane padding via `(L, 16, 1024)` `rel_bias_rev_t` + `pltpu.roll`.
      - Post-attention `sigmoid(gate)` HBM round-trip by fusing gating directly before storing `out_ref`.
    """
    h_q = int(q.shape[2])
    h_kv = int(k_new.shape[2])
    g_ratio = h_q // h_kv
    head_dim = int(q.shape[3])
    d_rel = int(r.shape[-1])
    w_len = int(k_ring.shape[-2])
    scale_log2 = float((1.0 / math.sqrt(head_dim)) * LOG2E)
    is_5d = k_ring.ndim == 5
    use_rev_t = rel_bias_rev_t is not None
    rev_t_is_3d = (rel_bias_rev_t is not None) and (rel_bias_rev_t.ndim == 3)
    has_gate = gate is not None

    qp0 = q_positions[0, 0]
    if valid_f32 is None:
        rp = ring_pos[0]
        dist = qp0 - rp
        valid = (rp >= 0) & (rp < qp0) & (dist >= 0) & (dist < sliding_window)
        vf = jnp.broadcast_to(valid.astype(jnp.float32)[None, :], (8, w_len))
    else:
        vf = valid_f32

    q_2 = q[0, 0].reshape(h_kv, g_ratio, head_dim).astype(jnp.bfloat16)
    r_2 = r[0, 0].reshape(h_kv, g_ratio, d_rel).astype(jnp.bfloat16)
    sk_2 = sinks[0, 0].astype(jnp.float32).reshape(h_kv, g_ratio)
    pad_g = 8 - g_ratio
    q_8 = jnp.pad(q_2, ((0, 0), (0, pad_g), (0, 0))) if pad_g > 0 else q_2
    r_8 = jnp.pad(r_2, ((0, 0), (0, pad_g), (0, 0))) if pad_g > 0 else r_2
    sk_8 = jnp.pad(sk_2, ((0, 0), (0, pad_g))) if pad_g > 0 else sk_2
    sk_8_128 = jnp.broadcast_to(sk_8[:, :, None], (h_kv, 8, 128))
    if has_gate:
        assert gate is not None
        g_2 = gate[0, 0].reshape(h_kv, g_ratio, head_dim).astype(jnp.bfloat16)
        g_8 = jnp.pad(g_2, ((0, 0), (0, pad_g), (0, 0))) if pad_g > 0 else g_2
    else:
        g_8 = None

    if k_ring_sc.ndim == 4:
        assert layer_idx is not None and slot_id is not None
        ks_2 = k_ring_sc[layer_idx, slot_id]
        vs_2 = v_ring_sc[layer_idx, slot_id]
    else:
        ks_2 = k_ring_sc[0]
        vs_2 = v_ring_sc[0]
    ks_8 = jnp.broadcast_to(ks_2[:, None, :].astype(jnp.bfloat16), (h_kv, 8, w_len))
    vs_8 = jnp.broadcast_to(vs_2[:, None, :].astype(jnp.bfloat16), (h_kv, 8, w_len))
    kn_8 = jnp.broadcast_to(k_new[0, 0, :, None, :].astype(jnp.bfloat16), (h_kv, 8, head_dim))
    vn_8 = jnp.broadcast_to(v_new[0, 0, :, None, :].astype(jnp.bfloat16), (h_kv, 8, head_dim))

    if use_rev_t:
        assert rel_bias_rev_t is not None
        rbw_in = rel_bias_rev_t.astype(jnp.bfloat16)
        rbw0_8 = None
    else:
        if rbw_aligned is None:
            rbw_rev = rel_bias_w.astype(jnp.bfloat16)[::-1]
            rbw_2x = jnp.concatenate([rbw_rev, rbw_rev], axis=0)
            off = (w_len - 1 - (qp0 % w_len)) % w_len
            rbw_in = jax.lax.dynamic_slice(rbw_2x, (off, 0), (w_len, d_rel))
        else:
            rbw_in = rbw_aligned.astype(jnp.bfloat16)
        rbw0_8 = jnp.broadcast_to(rel_bias_w[0:1, :].astype(jnp.bfloat16), (8, d_rel))

    kr_in = k_ring if is_5d else k_ring[0]
    vr_in = v_ring if is_5d else v_ring[0]
    l_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    s_arr = jnp.asarray([0 if slot_id is None else slot_id], dtype=jnp.int32)
    roll_arr = jnp.asarray([(qp0 + 1) % w_len], dtype=jnp.int32)

    def kernel_fn(*all_refs):
        idx = 0
        _ly_s, _sl_s, sh_s = all_refs[0], all_refs[1], all_refs[2]
        idx = 3
        q_ref = all_refs[idx]; r_ref = all_refs[idx + 1]; sk_ref = all_refs[idx + 2]; rbw_ref = all_refs[idx + 3]
        idx += 4
        rbw0_ref = None
        if not use_rev_t:
            rbw0_ref = all_refs[idx]
            idx += 1
        kr_ref = all_refs[idx]; vr_ref = all_refs[idx + 1]
        ks_ref = all_refs[idx + 2]; vs_ref = all_refs[idx + 3]
        kn_ref = all_refs[idx + 4]; vn_ref = all_refs[idx + 5]
        vf_ref = all_refs[idx + 6]
        idx += 7
        g_ref = None
        if has_gate:
            g_ref = all_refs[idx]
            idx += 1
        out_ref = all_refs[idx]

        q_t = q_ref[0]                                                  # (8, 128) bf16
        r_t = r_ref[0]                                                  # (8, 16) bf16
        k_t = kr_ref[0].astype(jnp.bfloat16)                            # (1024, 128) bf16
        v_t = vr_ref[0].astype(jnp.bfloat16)                            # (1024, 128) bf16
        ks_t = ks_ref[0, 0:1, :].astype(jnp.float32) * scale_log2
        vf_t = vf_ref[0:1, :]
        # Ring slots outside the window may hold another session's NaN scale; 0 * NaN is NaN.
        vs_t = jnp.where(vf_t > 0.5, vs_ref[0, 0:1, :].astype(jnp.float32), jnp.float32(0.0))

        if use_rev_t:
            rb_rev_scores = jax.lax.dot_general(
                r_t, rbw_ref[...], dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ) * LOG2E  # (8, 1024) f32
            rb_self = rb_rev_scores[:, w_len - 1 : w_len]
            rb_ring = pltpu.roll(rb_rev_scores, shift=sh_s[0], axis=1)
        else:
            assert rbw0_ref is not None
            rb_ring = jax.lax.dot_general(
                r_t, rbw_ref[...], dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            ) * LOG2E
            rb_self = jnp.sum(
                r_t.astype(jnp.float32) * rbw0_ref[0:1, :].astype(jnp.float32), axis=-1, keepdims=True
            ) * LOG2E

        logits2 = jax.lax.dot_general(
            q_t, k_t, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ) * ks_t + rb_ring
        logits2 = jnp.where(vf_t > 0.5, logits2, jnp.float32(NEG_INF))

        kn_0 = kn_ref[0, 0:1, :]
        vn_0 = vn_ref[0, 0:1, :].astype(jnp.float32)
        lg_s = jnp.sum(q_t.astype(jnp.float32) * kn_0.astype(jnp.float32), axis=-1, keepdims=True) * scale_log2 + rb_self
        sk_v = sk_ref[0, :, 0:1] * LOG2E

        m_all = jnp.maximum(jnp.maximum(jnp.max(logits2, axis=-1, keepdims=True), lg_s), sk_v)
        p_r = jnp.where(vf_t > 0.5, jnp.exp2(logits2 - m_all), jnp.float32(0.0))
        p_s = jnp.exp2(lg_s - m_all)
        p_sk = jnp.exp2(sk_v - m_all)
        l_all = jnp.sum(p_r, axis=-1, keepdims=True) + p_s + p_sk

        p_vs = (p_r * vs_t).astype(jnp.bfloat16)
        acc = jax.lax.dot_general(
            p_vs, v_t, dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ) + p_s * vn_0
        out_f32 = acc / jnp.maximum(l_all, jnp.float32(1e-12))
        if has_gate:
            assert g_ref is not None
            out_f32 = out_f32 * jax.nn.sigmoid(g_ref[0].astype(jnp.float32))
        out_ref[0] = out_f32.astype(jnp.bfloat16)

    if use_rev_t:
        rbw_spec = (
            pl.BlockSpec((None, d_rel, w_len), lambda h, li, si, sh: (li[0], 0, 0))
            if rev_t_is_3d
            else pl.BlockSpec((d_rel, w_len), lambda h, *_: (0, 0))
        )
    else:
        rbw_spec = pl.BlockSpec((w_len, d_rel), lambda h, *_: (0, 0))

    kv_spec = (
        pl.BlockSpec((None, None, 1, w_len, head_dim), lambda h, li, si, sh: (li[0], si[0], h, 0, 0))
        if is_5d
        else pl.BlockSpec((1, w_len, head_dim), lambda h, *_: (h, 0, 0))
    )

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((1, 8, head_dim), lambda h, *_: (h, 0, 0)),
        pl.BlockSpec((1, 8, d_rel), lambda h, *_: (h, 0, 0)),
        pl.BlockSpec((1, 8, 128), lambda h, *_: (h, 0, 0)),
        rbw_spec,
    ]
    call_args: list[jax.Array] = [q_8, r_8, sk_8_128, rbw_in]
    if not use_rev_t:
        assert rbw0_8 is not None
        in_specs.append(pl.BlockSpec((8, d_rel), lambda h, *_: (0, 0)))
        call_args.append(rbw0_8)
    in_specs.extend([
        kv_spec,
        kv_spec,
        pl.BlockSpec((1, 8, w_len), lambda h, *_: (h, 0, 0)),
        pl.BlockSpec((1, 8, w_len), lambda h, *_: (h, 0, 0)),
        pl.BlockSpec((1, 8, head_dim), lambda h, *_: (h, 0, 0)),
        pl.BlockSpec((1, 8, head_dim), lambda h, *_: (h, 0, 0)),
        pl.BlockSpec((8, w_len), lambda h, *_: (0, 0)),
    ])
    call_args.extend([kr_in, vr_in, ks_8, vs_8, kn_8, vn_8, vf])
    if has_gate:
        assert g_8 is not None
        in_specs.append(pl.BlockSpec((1, 8, head_dim), lambda h, *_: (h, 0, 0)))
        call_args.append(g_8)

    cost_est = pl.CostEstimate(
        flops=int(h_kv * 8 * w_len * (4 * head_dim + 2 * d_rel)),
        transcendentals=int(h_kv * 8 * w_len),
        bytes_accessed=int(h_kv * (2 * w_len * head_dim + 2 * w_len * 2) + d_rel * w_len * 2),
    )

    out_8 = pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((h_kv, 8, head_dim), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(h_kv,),
            in_specs=in_specs,
            out_specs=pl.BlockSpec((1, 8, head_dim), lambda h, *_: (h, 0, 0)),
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=cost_est,
        name="inkling2_v5p_swa_ring_m1_v3",
    )(l_arr, s_arr, roll_arr, *call_args)

    out_1 = out_8[:, :g_ratio, :].reshape(1, h_q * head_dim)
    if return_padded8:
        return jnp.pad(out_1, ((0, 7), (0, 0)))
    return out_1.reshape(1, 1, h_q, head_dim)


def swa_fused_m1_pallas_v3(
    qkvgr_raw: jax.Array,      # (8, 3840) bf16 directly from w8a8_dense_pallas_v3(w_qkvgr)
    ck_b_8: jax.Array,         # (L_all, 8, 256) bf16 hoisted past_k (rows 0..2 valid)
    cv_b_8: jax.Array,         # (L_all, 8, 256) bf16 hoisted past_v (rows 0..2 valid)
    k_conv_all: jax.Array,     # (L_swa, 8, 256) f32 static K ShortConv weights (rows 0..3)
    v_conv_all: jax.Array,     # (L_swa, 8, 256) f32 static V ShortConv weights (rows 0..3)
    q_clip_8: jax.Array,       # (L_swa, 2, 8, 128) f32 hoisted padded Q clip scales
    rel_clip_8: jax.Array,     # (L_swa, 2, 8, 128) f32 hoisted padded Rel clip scales (cols 0..15)
    rel_bias_rev_t: jax.Array, # (L_swa, 16, 1024) bf16 reversed-transposed relative bias
    k_ring: jax.Array,         # (L_swa, S, 2, 1024, 128) int8 read-only SWA K ring
    v_ring: jax.Array,         # (L_swa, S, 2, 1024, 128) int8 read-only SWA V ring
    ks_slot_8: jax.Array,      # (L_swa, 2, 8, 1024) bf16 hoisted slot K scales
    vs_slot_8: jax.Array,      # (L_swa, 2, 8, 1024) bf16 hoisted slot V scales
    valid_f32: jax.Array,      # (8, 1024) f32 hoisted ring validity mask
    q_positions: jax.Array,    # (1, 1) int32
    *,
    swa_idx: jax.Array | int,
    layer_idx: jax.Array | int,
    slot_id: jax.Array | int,
    qk_clip: float,
    rel_clip_thr: float,
    rms_norm_eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """End-to-end Dual-TC VMEM-fused SWA Prologue + Ring Attention + Gating for `B=1, Q=1`!

    Replaces ~45 per-layer XLA ops (`split_swa_qkvgrs`, K/V ShortConv, Q/K/R L2-clip, V RMSNorm,
    INT8 KV quant/dequant, 8x pad/broadcast wrappers, and output reshape/pad) across all 40 SWA
    layers with ONE single Dual-TensorCore Pallas call straight from `w_qkvgr` -> `w_o`!

    Returns:
      - `gated_8`: `(8, 1536) bf16` ready directly for `w8a8_dense_pallas_v3(w_o)`
      - `kq_8`:    `(2, 8, 128) int8` (row 0 = quantized new K per KV head)
      - `vq_8`:    `(2, 8, 128) int8` (row 0 = quantized new V per KV head)
      - `kv_sc_8`: `(2, 8, 128) bf16` (`[h, 0, 0] = ksc`, `[h, 0, 1] = vsc`)
      - `k_win_8`: `(8, 256) bf16` (rows 0..2 = updated 3-step K ShortConv window)
      - `v_win_8`: `(8, 256) bf16` (rows 0..2 = updated 3-step V ShortConv window)
    """
    h_kv = 2
    head_dim = 128
    d_rel = 16
    w_len = int(k_ring.shape[-2])
    scale_log2 = float((1.0 / math.sqrt(head_dim)) * LOG2E)
    qp0 = q_positions[0, 0]

    swa_arr = jnp.asarray([swa_idx], dtype=jnp.int32)
    il_arr = jnp.asarray([layer_idx], dtype=jnp.int32)
    sl_arr = jnp.asarray([slot_id], dtype=jnp.int32)
    sh_arr = jnp.asarray([(qp0 + 1) % w_len], dtype=jnp.int32)

    def _kfn(
        sw_s, il_s, sl_s, sh_s,
        qkvgr_ref, ck_ref, cv_ref, kc_ref, vc_ref, qclip_ref, rclip_ref, rbw_ref,
        kr_ref, vr_ref, ks_ref, vs_ref, vf_ref,
        gated_ref, kq_ref, vq_ref, kvsc_ref, kwin_ref, vwin_ref,
    ):
        h = pl.program_id(0)
        row_iota = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        col_iota = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        row0_m = row_iota == 0
        col_lt16 = col_iota < 16
        col0_m = col_iota == 0
        z_8x128 = jnp.zeros((8, 128), dtype=jnp.float32)

        # 1. Extract Q (6x128) and Gate (6x128) for head-group `h` into native (8, 128) tiles
        q_f32 = z_8x128
        g_f32 = z_8x128
        for i in range(6):
            qt = jnp.where(
                h == 0,
                qkvgr_ref[:, pl.ds(i * 128, 128)],
                qkvgr_ref[:, pl.ds(768 + i * 128, 128)],
            )
            qt0 = jnp.where(row0_m, qt.astype(jnp.float32), z_8x128)
            q_f32 = q_f32 + (qt0 if i == 0 else pltpu.roll(qt0, i, axis=0))

            gt = jnp.where(
                h == 0,
                qkvgr_ref[:, pl.ds(1536 + i * 128, 128)],
                qkvgr_ref[:, pl.ds(2304 + i * 128, 128)],
            )
            gt0 = jnp.where(row0_m, gt.astype(jnp.float32), z_8x128)
            g_f32 = g_f32 + (gt0 if i == 0 else pltpu.roll(gt0, i, axis=0))

        # Q L2-clip with learned q_clip scale
        q_y = q_f32 * qclip_ref[...].astype(jnp.float32)
        q_norm = jnp.sqrt(jnp.sum(q_y * q_y, axis=-1, keepdims=True)) + jnp.float32(1e-6)
        q_t = (q_y * jnp.minimum(jnp.float32(qk_clip) / q_norm, jnp.float32(1.0))).astype(jnp.bfloat16)

        # 2. Extract R (6x16 in cols 0..15) and residual-packed Sinks (s_hi + s_lo) from [3584:3840]
        r0_row0 = jnp.where(row0_m, qkvgr_ref[:, 3584:3712].astype(jnp.float32), z_8x128)
        r1_row0 = jnp.where(row0_m, qkvgr_ref[:, 3712:3840].astype(jnp.float32), z_8x128)
        r_f32 = z_8x128
        for i in range(6):
            r_h0 = r0_row0 if i == 0 else pltpu.roll(r0_row0, (128 - i * 16) % 128, axis=1)
            if i == 0:
                r_h1 = pltpu.roll(r0_row0, 32, axis=1)  # col 96 -> 0
            elif i == 1:
                r_h1 = pltpu.roll(r0_row0, 16, axis=1)  # col 112 -> 0
            else:
                sh_r1 = (128 - (i - 2) * 16) % 128
                r_h1 = r1_row0 if sh_r1 == 0 else pltpu.roll(r1_row0, sh_r1, axis=1)
            ri = jnp.where(col_lt16, jnp.where(h == 0, r_h0, r_h1), z_8x128)
            r_f32 = r_f32 + (ri if i == 0 else pltpu.roll(ri, i, axis=0))

        # R L2-clip with learned rel_clip scale (cols 16..127 are 0!)
        r_y = r_f32 * rclip_ref[...].astype(jnp.float32)
        r_norm = jnp.sqrt(jnp.sum(r_y * r_y, axis=-1, keepdims=True)) + jnp.float32(1e-6)
        r_t_128 = (r_y * jnp.minimum(jnp.float32(rel_clip_thr) / r_norm, jnp.float32(1.0))).astype(jnp.bfloat16)

        # Sinks: s_hi at [3776:3788] (r1 cols 64..75), s_lo at [3788:3800] (r1 cols 76..87)
        s_sum_row0 = (
            pltpu.roll(r1_row0, 64, axis=1) + pltpu.roll(r1_row0, 52, axis=1)
        ).astype(jnp.bfloat16).astype(jnp.float32)
        sk_col0 = z_8x128
        for i in range(6):
            sh0 = (128 - i) % 128
            sh1 = (128 - (6 + i)) % 128
            s_h0 = s_sum_row0 if sh0 == 0 else pltpu.roll(s_sum_row0, sh0, axis=1)
            s_h1 = pltpu.roll(s_sum_row0, sh1, axis=1)
            si = jnp.where(col0_m, jnp.where(h == 0, s_h0, s_h1), z_8x128)
            sk_col0 = sk_col0 + (si if i == 0 else pltpu.roll(si, i, axis=0))
        sk_v = jnp.sum(sk_col0, axis=-1, keepdims=True) * jnp.float32(LOG2E)  # (8, 1) f32

        inv_sqrt5 = jnp.float32(1.0 / math.sqrt(5.0))
        # 3. K ShortConv + L2-clip + INT8 quantize + dequantize (100% single (8, 128) tile!)
        kp_raw = jnp.where(
            row0_m,
            jnp.where(h == 0, qkvgr_ref[:, 3072:3200], qkvgr_ref[:, 3200:3328]).astype(jnp.float32),
            z_8x128,
        )
        pk = ck_ref[...].astype(jnp.float32)
        kw = kc_ref[...].astype(jnp.float32)
        k_win4 = jnp.where(row_iota < 3, pk, jnp.where(row_iota == 3, pltpu.roll(kp_raw, 3, axis=0), z_8x128))
        k_conv_sum = jnp.sum(jnp.where(row_iota < 4, k_win4 * kw, z_8x128), axis=0, keepdims=True)
        k_c_1 = (jnp.sum(kp_raw, axis=0, keepdims=True) + k_conv_sum) * inv_sqrt5
        k_c_8 = jnp.broadcast_to(k_c_1, (8, 128)).astype(jnp.bfloat16).astype(jnp.float32)
        k_norm = jnp.sqrt(jnp.sum(k_c_8 * k_c_8, axis=-1, keepdims=True)) + jnp.float32(1e-6)
        k_h_8 = (k_c_8 * jnp.minimum(jnp.float32(qk_clip) / k_norm, jnp.float32(1.0))).astype(jnp.bfloat16).astype(jnp.float32)
        k_sc_bf16 = jnp.maximum(jnp.max(jnp.abs(k_h_8), axis=-1, keepdims=True) / jnp.float32(127.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
        k_q_i8 = jnp.clip(jnp.rint(k_h_8 / k_sc_bf16.astype(jnp.float32)), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
        kn_bf16 = (k_q_i8.astype(jnp.bfloat16) * k_sc_bf16).astype(jnp.bfloat16)  # (8, 128) bf16

        # 4. V ShortConv + RMSNorm + INT8 quantize + dequantize (100% single (8, 128) tile!)
        vp_raw = jnp.where(
            row0_m,
            jnp.where(h == 0, qkvgr_ref[:, 3328:3456], qkvgr_ref[:, 3456:3584]).astype(jnp.float32),
            z_8x128,
        )
        pv = cv_ref[...].astype(jnp.float32)
        vw = vc_ref[...].astype(jnp.float32)
        v_win4 = jnp.where(row_iota < 3, pv, jnp.where(row_iota == 3, pltpu.roll(vp_raw, 3, axis=0), z_8x128))
        v_conv_sum = jnp.sum(jnp.where(row_iota < 4, v_win4 * vw, z_8x128), axis=0, keepdims=True)
        v_c_1 = (jnp.sum(vp_raw, axis=0, keepdims=True) + v_conv_sum) * inv_sqrt5
        v_c_8 = jnp.broadcast_to(v_c_1, (8, 128)).astype(jnp.bfloat16).astype(jnp.float32)
        v_inv = jax.lax.rsqrt(jnp.mean(v_c_8 * v_c_8, axis=-1, keepdims=True) + jnp.float32(rms_norm_eps))
        v_h_8 = (v_c_8 * v_inv).astype(jnp.bfloat16).astype(jnp.float32)
        v_sc_bf16 = jnp.maximum(jnp.max(jnp.abs(v_h_8), axis=-1, keepdims=True) / jnp.float32(127.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
        v_q_i8 = jnp.clip(jnp.rint(v_h_8 / v_sc_bf16.astype(jnp.float32)), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
        vn_f32 = (v_q_i8.astype(jnp.bfloat16) * v_sc_bf16).astype(jnp.float32)  # (8, 128) f32

        # Store updated KV quant & 3-step ShortConv windows directly to output refs
        kq_ref[0] = k_q_i8
        vq_ref[0] = v_q_i8
        kvsc_ref[0] = jnp.where(col0_m, k_sc_bf16, v_sc_bf16)
        kwin_ref[...] = jnp.where(row_iota < 3, pltpu.roll(k_win4, 7, axis=0), z_8x128).astype(jnp.bfloat16)
        vwin_ref[...] = jnp.where(row_iota < 3, pltpu.roll(v_win4, 7, axis=0), z_8x128).astype(jnp.bfloat16)

        # 5. SWA Ring Attention + VMEM pltpu.roll relative bias + fused sigmoid(gate)
        k_t = kr_ref[0].astype(jnp.bfloat16)  # (1024, 128)
        v_t = vr_ref[0].astype(jnp.bfloat16)  # (1024, 128)
        ks_t = ks_ref[0:1, :].astype(jnp.float32) * jnp.float32(scale_log2)
        vf_t = vf_ref[0:1, :]
        # Ring slots outside the window may hold another session's NaN scale; 0 * NaN is NaN.
        vs_t = jnp.where(vf_t > 0.5, vs_ref[0:1, :].astype(jnp.float32), jnp.float32(0.0))

        # Zero-pad rbw (16, 1024) -> (128, 1024) in VMEM so MXU runs 1 full 128-wide tile with 0 lane slice!
        rbw_128 = jnp.pad(rbw_ref[...], ((0, 128 - d_rel), (0, 0)))
        rb_rev_scores = jax.lax.dot_general(
            r_t_128, rbw_128, dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ) * jnp.float32(LOG2E)  # (8, 1024) f32
        rb_self = rb_rev_scores[:, w_len - 1 : w_len]
        rb_ring = pltpu.roll(rb_rev_scores, shift=sh_s[0], axis=1)

        logits2 = jax.lax.dot_general(
            q_t, k_t, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ) * ks_t + rb_ring
        logits2 = jnp.where(vf_t > 0.5, logits2, jnp.float32(NEG_INF))

        lg_s = jnp.sum(q_t.astype(jnp.float32) * kn_bf16.astype(jnp.float32), axis=-1, keepdims=True) * jnp.float32(scale_log2) + rb_self

        m_all = jnp.maximum(jnp.maximum(jnp.max(logits2, axis=-1, keepdims=True), lg_s), sk_v)
        p_r = jnp.where(vf_t > 0.5, jnp.exp2(logits2 - m_all), jnp.float32(0.0))
        p_s = jnp.exp2(lg_s - m_all)
        p_sk = jnp.exp2(sk_v - m_all)
        l_all = jnp.sum(p_r, axis=-1, keepdims=True) + p_s + p_sk

        p_vs = (p_r * vs_t).astype(jnp.bfloat16)
        acc = jax.lax.dot_general(
            p_vs, v_t, dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ) + p_s * vn_f32
        out_f32 = (acc / jnp.maximum(l_all, jnp.float32(1e-12))) * jax.nn.sigmoid(g_f32)

        # 6. Scatter 6 heads (rows 0..5) into row 0 of (8, 768) -> direct (8, 1536) input for w_o!
        for i in range(6):
            ri = out_f32 if i == 0 else pltpu.roll(out_f32, 8 - i, axis=0)
            gated_ref[:, pl.ds(i * 128, 128)] = jnp.where(row0_m, ri, z_8x128).astype(jnp.bfloat16)

    cost_est = pl.CostEstimate(
        flops=int(h_kv * 8 * w_len * (4 * head_dim + 2 * d_rel)),
        transcendentals=int(h_kv * 8 * w_len),
        bytes_accessed=int(h_kv * (2 * w_len * head_dim + 2 * w_len * 2) + d_rel * w_len * 2 + 8 * 3840 * 2),
    )

    return pl.pallas_call(
        _kfn,
        out_shape=[
            jax.ShapeDtypeStruct((8, 1536), jnp.bfloat16),
            jax.ShapeDtypeStruct((h_kv, 8, head_dim), jnp.int8),
            jax.ShapeDtypeStruct((h_kv, 8, head_dim), jnp.int8),
            jax.ShapeDtypeStruct((h_kv, 8, head_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, 256), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(h_kv,),
            in_specs=[
                pl.BlockSpec((8, 3840), lambda h, *_: (0, 0)),
                pl.BlockSpec((None, 8, head_dim), lambda h, sw, il, sl, sh: (il[0], 0, h)),
                pl.BlockSpec((None, 8, head_dim), lambda h, sw, il, sl, sh: (il[0], 0, h)),
                pl.BlockSpec((None, 8, head_dim), lambda h, sw, il, sl, sh: (sw[0], 0, h)),
                pl.BlockSpec((None, 8, head_dim), lambda h, sw, il, sl, sh: (sw[0], 0, h)),
                pl.BlockSpec((None, None, 8, head_dim), lambda h, sw, il, sl, sh: (sw[0], h, 0, 0)),
                pl.BlockSpec((None, None, 8, head_dim), lambda h, sw, il, sl, sh: (sw[0], h, 0, 0)),
                pl.BlockSpec((None, d_rel, w_len), lambda h, sw, il, sl, sh: (sw[0], 0, 0)),
                pl.BlockSpec((None, None, 1, w_len, head_dim), lambda h, sw, il, sl, sh: (sw[0], sl[0], h, 0, 0)),
                pl.BlockSpec((None, None, 1, w_len, head_dim), lambda h, sw, il, sl, sh: (sw[0], sl[0], h, 0, 0)),
                pl.BlockSpec((None, None, 8, w_len), lambda h, sw, il, sl, sh: (sw[0], h, 0, 0)),
                pl.BlockSpec((None, None, 8, w_len), lambda h, sw, il, sl, sh: (sw[0], h, 0, 0)),
                pl.BlockSpec((8, w_len), lambda h, *_: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((8, 768), lambda h, *_: (0, h)),
                pl.BlockSpec((1, 8, head_dim), lambda h, *_: (h, 0, 0)),
                pl.BlockSpec((1, 8, head_dim), lambda h, *_: (h, 0, 0)),
                pl.BlockSpec((1, 8, head_dim), lambda h, *_: (h, 0, 0)),
                pl.BlockSpec((8, head_dim), lambda h, *_: (0, h)),
                pl.BlockSpec((8, head_dim), lambda h, *_: (0, h)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=cost_est,
        name="inkling2_v5p_swa_fused_m1_v3",
    )(
        swa_arr, il_arr, sl_arr, sh_arr,
        qkvgr_raw, ck_b_8, cv_b_8, k_conv_all, v_conv_all, q_clip_8, rel_clip_8, rel_bias_rev_t,
        k_ring, v_ring, ks_slot_8, vs_slot_8, valid_f32,
    )
