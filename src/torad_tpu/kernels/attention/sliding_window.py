"""VMEM-Resident Pallas TPU v5p Flash-SWA & Flash-Prefill Kernels for Inkling 2 Small (v3).

Eliminates sequential XLA `lax.scan` barriers, HBM intermediate materializations, and dynamic
multi-VREG gathers across all 40 Local (SWA) and 8 Global attention layers:

  1. `swa_ring_verify_flash_pallas_v3` (`Q = 8` across `B = 1..32`, and `Q = 1` across `B >= 2`):
       - Runs `grid = (B, H_kv)` (`dimension_semantics=("parallel", "parallel")`, `temp_bytes == 0`)
         across both TPU `v5p` TensorCores simultaneously.
       - Computes exact circular `P_circ` (`(16, 1024)`) MXU projection + `pltpu.roll` barrel-roll
         shear (`1` dynamic roll + `3` static rolls `(4, 2, 1)` for `Q = 8`; `1` roll for `Q = 1`)
         with per-query-offset `(B, 8, 1024)` sliding-window validity so eviction across `q0 >= 1017`
         is 100% exact.
       - Fuses causal `k_new / v_new` self-attention (`P_self` + `3` static rolls), `sinks`
         log-sum-exp, and optional VMEM `jax.nn.sigmoid(gate)` multiplication.

  2. `prefill_flash_band_pallas_v3` (`Q >= 128` for BOTH `is_swa=True` 40 SWA layers and
     `is_swa=False` 8 Global layers):
       - Runs `grid = (B, H_kv, Q_padded // 128)` (`32` parallel programs across both TensorCores
         at `B=1, Q=2048`, `temp_bytes == 0`), replacing 16-step sequential `lax.scan`s across all
         48 layers.
       - Streams contiguous `1152`-token (`9 x 128`) KV windows via async DMA into VMEM once per
         KV head and reuses them across all `GQA = 6` query heads, applying exact bounded
         `[0, 1024)` relative position bias via `(128, 16) @ (16, 1152)` MXU projection + `7`
         static `pltpu.roll` shifts `(64, 32, 16, 8, 4, 2, 1)` (zero gathers!).
       - For `is_swa=False` (Global), seeds online log2-softmax from Split-K Far partials
         `(init_m, init_l, init_acc)`, sweeps Far-in-tail `[0 .. 1024 + qt*128)` `(128, 128)`
         blocks (`dist >= 1025`, zero rel-bias), merges the `1152`-token Near+Causal window, and
         optionally fuses `jax.nn.sigmoid(gate)` in VMEM.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.kernels.attention.common import _is_tpu_interpret_active, _mosaic_cparams, _should_use_pallas
from torad_tpu.kernels.quantization.fwht import fwht_rotate_128
from torad_tpu.kernels.defaults import D_REL, HEAD_DIM, REL_EXTENT, SLIDING_WINDOW_SIZE

LOG2E: float = 1.4426950408889634
NEG_INF: float = -1e30

__all__ = [
    "build_global_prefill_kv_band_v3",
    "build_swa_prefill_kv_band_v3",
    "build_swa_q8_ring_mask_v3",
    "gather_global_kv_pages_pallas_v3",
    "prefill_flash_band_pallas_v3",
    "swa_fused_q8_pallas_v3",
    "swa_ring_verify_flash_pallas_v3",
]


# ===========================================================================
# 1. Parallel VMEM Flash-SWA Decode / Verify (`Q = 8` across `B`, `Q = 1` `B >= 2`)
# ===========================================================================
def swa_ring_verify_flash_pallas_v3(
    q: jax.Array,               # (B, Q, H_q=12, 128) bf16 (Q in {1, 8})
    r: jax.Array,               # (B, Q, H_q=12, 16) bf16
    sinks: jax.Array,           # (B, Q, H_q=12) bf16/f32
    rel_bias_w: jax.Array,      # (W=1024, 16) bf16
    k_ring: jax.Array,          # (B, H_kv=2, W=1024, 128) int8
    v_ring: jax.Array,          # (B, H_kv=2, W=1024, 128) int8
    k_ring_sc: jax.Array,       # (B, H_kv=2, W=1024) bf16
    v_ring_sc: jax.Array,       # (B, H_kv=2, W=1024) bf16
    ring_pos: jax.Array,        # (B, W=1024) int32
    q_positions: jax.Array,     # (B, Q) int32 (contiguous `q0 + 0..Q-1` per batch row)
    *,
    k_new: jax.Array,           # (B, Q, H_kv=2, 128) bf16
    v_new: jax.Array,           # (B, Q, H_kv=2, 128) bf16
    sliding_window: int = SLIDING_WINDOW_SIZE,
    gate: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """2D parallel VMEM Flash-SWA kernel (`grid=(B, H_kv)`, `temp_bytes == 0`) for `Q in (1, 8)`."""
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = int(k_new.shape[2])
    g_ratio = h_q // h_kv
    w_len = int(k_ring.shape[2])
    d_rel = int(rel_bias_w.shape[1])

    if not (1 <= q_len <= 8):
        raise ValueError(f"swa_ring_verify_flash_pallas_v3 expects 1 <= q_len <= 8, got {q_len}")
    if head_dim != HEAD_DIM or w_len != sliding_window or (w_len % 128 != 0):
        raise ValueError(
            f"Unsupported Flash-SWA geometry: head_dim={head_dim}, w_len={w_len}, window={sliding_window}"
        )
    if rel_bias_w.shape != (w_len, d_rel):
        raise ValueError(f"Expected rel_bias_w shape ({w_len}, {d_rel}), got {rel_bias_w.shape}")

    scale = float(1.0 / math.sqrt(head_dim))
    scale_log2 = float(scale * LOG2E)
    neg_inf_log2 = float(NEG_INF * LOG2E)
    rbw_bf16 = rel_bias_w.astype(jnp.bfloat16)

    # Circular relative bias table `P_circ`: col 0 = 0.0, cols 1..W-1 = rel_bias_w[W-1 .. 1]
    # After shifting right by `(q_pos % W)`, slot `s = pos % W` with `1 <= dist = q_pos - pos < W`
    # lands at `(s - q_pos) % W = W - dist`, which holds `rel_bias_w[dist]` identically!
    p_circ = jnp.concatenate(
        [jnp.zeros((1, d_rel), dtype=jnp.bfloat16), rbw_bf16[1:][::-1]], axis=0
    ).T  # (16, 1024) bf16

    has_gate = gate is not None

    if q_len > 1:
        pad_q = 8 - q_len
        if pad_q > 0:
            q_use = jnp.pad(q, ((0, 0), (0, pad_q), (0, 0), (0, 0)))
            r_use = jnp.pad(r, ((0, 0), (0, pad_q), (0, 0), (0, 0)))
            sinks_use = jnp.pad(sinks, ((0, 0), (0, pad_q), (0, 0)))
            kn_use = jnp.pad(k_new, ((0, 0), (0, pad_q), (0, 0), (0, 0)))
            vn_use = jnp.pad(v_new, ((0, 0), (0, pad_q), (0, 0), (0, 0)))
            qp_tail = q_positions[:, -1:] + jnp.arange(1, pad_q + 1, dtype=jnp.int32)[None, :]
            qp_use = jnp.concatenate([q_positions.astype(jnp.int32), qp_tail], axis=1)
            gate_use = (
                jnp.pad(gate, ((0, 0), (0, pad_q), (0, 0)))
                if has_gate and gate is not None
                else None
            )
        else:
            q_use, r_use, sinks_use, kn_use, vn_use, qp_use, gate_use = (
                q,
                r,
                sinks,
                k_new,
                v_new,
                q_positions,
                gate,
            )

        # Pack (B, 8, H_kv, g_ratio, D) -> (B, H_kv, g_ratio * 8, D) (`row = g * 8 + i`, 48 rows when g=6!)
        q_rows_raw = g_ratio * 8
        q_rows = ((q_rows_raw + 7) // 8) * 8
        pad_g = (q_rows // 8) - g_ratio
        g_pad = g_ratio + pad_g

        q_4d = q_use.reshape(bsz, 8, h_kv, g_ratio, head_dim).transpose(0, 2, 3, 1, 4).astype(jnp.bfloat16)
        r_4d = r_use.reshape(bsz, 8, h_kv, g_ratio, d_rel).transpose(0, 2, 3, 1, 4).astype(jnp.bfloat16)
        sk_4d = sinks_use.astype(jnp.float32).reshape(bsz, 8, h_kv, g_ratio).transpose(0, 2, 3, 1)
        if pad_g > 0:
            q_4d = jnp.pad(q_4d, ((0, 0), (0, 0), (0, pad_g), (0, 0), (0, 0)))
            r_4d = jnp.pad(r_4d, ((0, 0), (0, 0), (0, pad_g), (0, 0), (0, 0)))
            sk_4d = jnp.pad(sk_4d, ((0, 0), (0, 0), (0, pad_g), (0, 0)))

        q_in = q_4d.reshape(bsz, h_kv, q_rows, head_dim)
        r_in = r_4d.reshape(bsz, h_kv, q_rows, d_rel)
        sk_128 = jnp.broadcast_to(sk_4d.reshape(bsz, h_kv, q_rows, 1), (bsz, h_kv, q_rows, 128))

        if has_gate:
            assert gate_use is not None
            gt_4d = (
                gate_use.reshape(bsz, 8, h_kv, g_ratio, head_dim)
                .transpose(0, 2, 3, 1, 4)
                .astype(jnp.bfloat16)
            )
            if pad_g > 0:
                gt_4d = jnp.pad(gt_4d, ((0, 0), (0, 0), (0, pad_g), (0, 0), (0, 0)))
            gt_in: jax.Array | None = gt_4d.reshape(bsz, h_kv, q_rows, head_dim)
        else:
            gt_in = None

        # Exact per-offset `(B, 8, W) bf16` ring validity (`12x` smaller than `(B, 48, W) f32`!)
        # The ring is prior history only (`ring_pos < q0`): a slot at `q0 + j` is a rolled-back draft,
        # and the live token at that position comes from `k_new` (same rule as `build_swa_q8_ring_mask_v3`).
        dist_8 = qp_use[:, :, None] - ring_pos[:, None, :]  # (B, 8, W)
        valid_8_bf16 = (
            (ring_pos[:, None, :] >= 0)
            & (ring_pos[:, None, :] < qp_use[:, 0:1, None])
            & (dist_8 >= 0)
            & (dist_8 < sliding_window)
        ).astype(jnp.bfloat16)

        # Broadcast scales to 8 sublanes for native 8 x 1024 BlockSpec
        ks_8 = jnp.broadcast_to(k_ring_sc[:, :, None, :].astype(jnp.bfloat16), (bsz, h_kv, 8, w_len))
        vs_8 = jnp.broadcast_to(v_ring_sc[:, :, None, :].astype(jnp.bfloat16), (bsz, h_kv, 8, w_len))

        # Pass k_new / v_new natively as `(B, H_kv, 8, 128) bf16` (`16x` less HBM than 128-row pad; pad in VMEM!)
        kn_8 = kn_use.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
        vn_8 = vn_use.transpose(0, 2, 1, 3).astype(jnp.bfloat16)

        # `P_self`: col 0 = rel_bias_w[0]; cols 127..121 = rel_bias_w[1..7]; cols 1..120 = 0.0
        p_self = jnp.concatenate(
            [
                rbw_bf16[0:1],
                jnp.zeros((120, d_rel), dtype=jnp.bfloat16),
                rbw_bf16[1:8][::-1],
            ],
            axis=0,
        ).T  # (16, 128) bf16

        qp0_smem = jnp.mod(qp_use[:, 0].astype(jnp.int32), w_len)  # (B,) non-negative shift in [0, W)

        def kernel_q8(
            w0_smem,
            q_ref,
            r_ref,
            sk_ref,
            p_circ_ref,
            p_self_ref,
            kr_ref,
            vr_ref,
            ks_ref,
            vs_ref,
            kn_ref,
            vn_ref,
            val_ref,
            *tail_refs,
        ):
            if has_gate:
                gt_ref, out_ref = tail_refs
            else:
                gt_ref = None
                (out_ref,) = tail_refs

            b = pl.program_id(0)
            w0 = w0_smem[b]

            q_tile = q_ref[0, 0]       # (q_rows, 128) bf16
            r_tile = r_ref[0, 0]       # (q_rows, 16) bf16
            sk2 = sk_ref[0, 0, :, 0:1] * jnp.float32(LOG2E)  # (q_rows, 1) f32

            # 1. Prior 1024-token INT8 SWA ring: P_circ MXU + 1 dynamic roll + 3 static shear rolls
            rb_0 = jax.lax.dot_general(
                r_tile,
                p_circ_ref[...],
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # (q_rows, W)
            rb_r = pltpu.roll(rb_0, w0, axis=1)
            i_w = jax.lax.broadcasted_iota(jnp.int32, (q_rows, w_len), 0) & 7
            for bit in (4, 2, 1):
                rb_r = jnp.where((i_w & bit) != 0, pltpu.roll(rb_r, bit, axis=1), rb_r)

            kr_bf16 = kr_ref[0, 0].astype(jnp.bfloat16)  # (W, 128)
            vr_bf16 = vr_ref[0, 0].astype(jnp.bfloat16)  # (W, 128)
            ks_row = ks_ref[0, 0, 0:1, :].astype(jnp.float32)
            vs_row = vs_ref[0, 0, 0:1, :].astype(jnp.float32)

            qk_r = jax.lax.dot_general(
                q_tile,
                kr_bf16,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # (q_rows, W)
            val_r = jnp.tile(val_ref[0], (g_pad, 1)) > jnp.bfloat16(0.5)
            lg2_r = jnp.where(
                val_r,
                qk_r * (ks_row * scale_log2) + rb_r * jnp.float32(LOG2E),
                neg_inf_log2,
            )
            m2_r = jnp.max(lg2_r, axis=1, keepdims=True)
            m2_base = jnp.maximum(sk2, m2_r)
            p_r = jnp.where(val_r, jnp.exp2(lg2_r - m2_base), 0.0)
            l_base = jnp.exp2(sk2 - m2_base) + jnp.sum(p_r, axis=1, keepdims=True)
            # Masked slots may hold another session's NaN V scale; 0 * NaN is NaN, so mask the product.
            acc_base = jax.lax.dot_general(
                jnp.where(val_r, p_r * vs_row, 0.0).astype(jnp.bfloat16),
                vr_bf16,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # (q_rows, 128)

            # 2. Causal Q=8 self-attention on k_new / v_new (zero-padded 8 -> 128 inside VMEM!)
            rb_s = jax.lax.dot_general(
                r_tile,
                p_self_ref[...],
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # (q_rows, 128)
            i_s = jax.lax.broadcasted_iota(jnp.int32, (q_rows, 128), 0) & 7
            k_s = jax.lax.broadcasted_iota(jnp.int32, (q_rows, 128), 1)
            for bit in (4, 2, 1):
                rb_s = jnp.where((i_s & bit) != 0, pltpu.roll(rb_s, bit, axis=1), rb_s)

            kn_pad = jnp.pad(kn_ref[0, 0], ((0, 120), (0, 0)))  # (128, 128) in VMEM!
            vn_pad = jnp.pad(vn_ref[0, 0], ((0, 120), (0, 0)))  # (128, 128) in VMEM!
            qk_s = jax.lax.dot_general(
                q_tile,
                kn_pad,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # (q_rows, 128)
            val_s = (k_s < 8) & (k_s <= i_s)
            lg2_s = jnp.where(
                val_s,
                (qk_s * scale + rb_s) * jnp.float32(LOG2E),
                neg_inf_log2,
            )
            m2_s = jnp.max(lg2_s, axis=1, keepdims=True)
            m2_all = jnp.maximum(m2_base, m2_s)
            alpha = jnp.exp2(m2_base - m2_all)
            p_s = jnp.where(val_s, jnp.exp2(lg2_s - m2_all), 0.0)
            l_all = l_base * alpha + jnp.sum(p_s, axis=1, keepdims=True)
            pv_s = jax.lax.dot_general(
                p_s.astype(jnp.bfloat16),
                vn_pad,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            out_f32 = (acc_base * alpha + pv_s) / jnp.maximum(l_all, jnp.float32(1e-12))
            if has_gate:
                assert gt_ref is not None
                out_f32 = out_f32.astype(jnp.bfloat16).astype(jnp.float32) * jax.nn.sigmoid(
                    gt_ref[0, 0].astype(jnp.float32)
                )
            out_ref[0, 0] = out_f32.astype(jnp.bfloat16)

        in_specs_q8 = [
            pl.BlockSpec((1, 1, q_rows, head_dim), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, 1, q_rows, d_rel), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, 1, q_rows, 128), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((d_rel, w_len), lambda b, h, *_: (0, 0)),
            pl.BlockSpec((d_rel, 128), lambda b, h, *_: (0, 0)),
            pl.BlockSpec((1, 1, w_len, head_dim), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, 1, w_len, head_dim), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, 1, 8, w_len), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, 1, 8, w_len), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, 1, 8, head_dim), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, 1, 8, head_dim), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, 8, w_len), lambda b, h, *_: (b, 0, 0)),
        ]
        vmem_args_q8: list[jax.Array] = [
            q_in, r_in, sk_128, p_circ, p_self, k_ring, v_ring, ks_8, vs_8, kn_8, vn_8, valid_8_bf16
        ]
        if has_gate:
            assert gt_in is not None
            in_specs_q8.append(pl.BlockSpec((1, 1, q_rows, head_dim), lambda b, h, *_: (b, h, 0, 0)))
            vmem_args_q8.append(gt_in)

        pallas_interp: Any = (
            pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
            if (interpret and not _is_tpu_interpret_active())
            else False
        )
        out_raw = pl.pallas_call(
            kernel_q8,
            out_shape=jax.ShapeDtypeStruct((bsz, h_kv, q_rows, head_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(bsz, h_kv),
                in_specs=in_specs_q8,
                out_specs=pl.BlockSpec((1, 1, q_rows, head_dim), lambda b, h, *_: (b, h, 0, 0)),
            ),
            compiler_params=_mosaic_cparams(("parallel", "parallel"), interpret=interpret),
            interpret=pallas_interp,
            name="v3_swa_ring_verify_flash_q8",
        )(qp0_smem, *vmem_args_q8)

        out_5d = out_raw.reshape(bsz, h_kv, g_pad, 8, head_dim)[:, :, :g_ratio, :, :]
        out_8 = out_5d.transpose(0, 3, 1, 2, 4).reshape(bsz, 8, h_q, head_dim)
        return out_8[:, :q_len, :, :] if pad_q > 0 else out_8

    # `q_len == 1` (`B >= 2` parallel batched decode)
    q_rows = ((g_ratio + 7) // 8) * 8
    pad_g1 = q_rows - g_ratio
    q_3d = q[:, 0].reshape(bsz, h_kv, g_ratio, head_dim).astype(jnp.bfloat16)
    r_3d = r[:, 0].reshape(bsz, h_kv, g_ratio, d_rel).astype(jnp.bfloat16)
    sk_3d = sinks[:, 0].astype(jnp.float32).reshape(bsz, h_kv, g_ratio)
    if pad_g1 > 0:
        q_3d = jnp.pad(q_3d, ((0, 0), (0, 0), (0, pad_g1), (0, 0)))
        r_3d = jnp.pad(r_3d, ((0, 0), (0, 0), (0, pad_g1), (0, 0)))
        sk_3d = jnp.pad(sk_3d, ((0, 0), (0, 0), (0, pad_g1)))
    sk1_128 = jnp.broadcast_to(sk_3d[:, :, :, None], (bsz, h_kv, q_rows, 128))
    rbw0_q = jnp.broadcast_to(rbw_bf16[0:1, :], (q_rows, d_rel))
    ks1_8 = jnp.broadcast_to(k_ring_sc[:, :, None, :].astype(jnp.bfloat16), (bsz, h_kv, 8, w_len))
    vs1_8 = jnp.broadcast_to(v_ring_sc[:, :, None, :].astype(jnp.bfloat16), (bsz, h_kv, 8, w_len))
    kn1_q = jnp.broadcast_to(k_new[:, 0, :, None, :].astype(jnp.bfloat16), (bsz, h_kv, q_rows, head_dim))
    vn1_q = jnp.broadcast_to(v_new[:, 0, :, None, :].astype(jnp.bfloat16), (bsz, h_kv, q_rows, head_dim))

    qp1 = q_positions[:, 0]
    dist1 = qp1[:, None] - ring_pos
    valid1 = (
        (ring_pos >= 0) & (ring_pos < qp1[:, None]) & (dist1 >= 0) & (dist1 < sliding_window)
    ).astype(jnp.float32)
    valid1_q = jnp.broadcast_to(valid1[:, None, :], (bsz, q_rows, w_len))
    w0_1 = jnp.mod(qp1.astype(jnp.int32), w_len)

    if has_gate:
        assert gate is not None
        gt1 = gate[:, 0].reshape(bsz, h_kv, g_ratio, head_dim).astype(jnp.bfloat16)
        if pad_g1 > 0:
            gt1 = jnp.pad(gt1, ((0, 0), (0, 0), (0, pad_g1), (0, 0)))
    else:
        gt1 = None

    def kernel_q1(
        w0_smem,
        q_ref,
        r_ref,
        sk_ref,
        p_circ_ref,
        rbw0_ref,
        kr_ref,
        vr_ref,
        ks_ref,
        vs_ref,
        kn_ref,
        vn_ref,
        val_ref,
        *tail_refs,
    ):
        if has_gate:
            gt_ref, out_ref = tail_refs
        else:
            gt_ref = None
            (out_ref,) = tail_refs

        b = pl.program_id(0)
        w0 = w0_smem[b]
        q_tile = q_ref[0, 0]
        r_tile = r_ref[0, 0]
        sk2 = sk_ref[0, 0, :, 0:1] * jnp.float32(LOG2E)

        rb_0 = jax.lax.dot_general(
            r_tile,
            p_circ_ref[...],
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        rb_r = pltpu.roll(rb_0, w0, axis=1)

        kr_bf16 = kr_ref[0, 0].astype(jnp.bfloat16)
        vr_bf16 = vr_ref[0, 0].astype(jnp.bfloat16)
        ks_row = ks_ref[0, 0, 0:1, :].astype(jnp.float32)
        # Q = 1: every row shares one key mask. Masked slots may hold another session's NaN V scale.
        vs_row = jnp.where(val_ref[0, 0:1, :] > 0.5, vs_ref[0, 0, 0:1, :].astype(jnp.float32), 0.0)

        qk_r = jax.lax.dot_general(
            q_tile,
            kr_bf16,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        val_r = val_ref[0] > 0.5
        lg2_r = jnp.where(
            val_r,
            qk_r * (ks_row * scale_log2) + rb_r * jnp.float32(LOG2E),
            neg_inf_log2,
        )
        m2_r = jnp.max(lg2_r, axis=1, keepdims=True)
        lg2_new = (
            jnp.sum(q_tile.astype(jnp.float32) * kn_ref[0, 0].astype(jnp.float32), axis=1, keepdims=True)
            * scale_log2
            + jnp.sum(r_tile.astype(jnp.float32) * rbw0_ref[...].astype(jnp.float32), axis=1, keepdims=True)
            * jnp.float32(LOG2E)
        )
        m2_all = jnp.maximum(jnp.maximum(sk2, m2_r), lg2_new)
        p_r = jnp.where(val_r, jnp.exp2(lg2_r - m2_all), 0.0)
        p_new = jnp.exp2(lg2_new - m2_all)
        l_all = jnp.exp2(sk2 - m2_all) + jnp.sum(p_r, axis=1, keepdims=True) + p_new
        pv_r = jax.lax.dot_general(
            (p_r * vs_row).astype(jnp.bfloat16),
            vr_bf16,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        out_f32 = (pv_r + p_new * vn_ref[0, 0].astype(jnp.float32)) / jnp.maximum(
            l_all, jnp.float32(1e-12)
        )
        if has_gate:
            assert gt_ref is not None
            out_f32 = out_f32.astype(jnp.bfloat16).astype(jnp.float32) * jax.nn.sigmoid(
                gt_ref[0, 0].astype(jnp.float32)
            )
        out_ref[0, 0] = out_f32.astype(jnp.bfloat16)

    in_specs_q1 = [
        pl.BlockSpec((1, 1, q_rows, head_dim), lambda b, h, *_: (b, h, 0, 0)),
        pl.BlockSpec((1, 1, q_rows, d_rel), lambda b, h, *_: (b, h, 0, 0)),
        pl.BlockSpec((1, 1, q_rows, 128), lambda b, h, *_: (b, h, 0, 0)),
        pl.BlockSpec((d_rel, w_len), lambda b, h, *_: (0, 0)),
        pl.BlockSpec((q_rows, d_rel), lambda b, h, *_: (0, 0)),
        pl.BlockSpec((1, 1, w_len, head_dim), lambda b, h, *_: (b, h, 0, 0)),
        pl.BlockSpec((1, 1, w_len, head_dim), lambda b, h, *_: (b, h, 0, 0)),
        pl.BlockSpec((1, 1, 8, w_len), lambda b, h, *_: (b, h, 0, 0)),
        pl.BlockSpec((1, 1, 8, w_len), lambda b, h, *_: (b, h, 0, 0)),
        pl.BlockSpec((1, 1, q_rows, head_dim), lambda b, h, *_: (b, h, 0, 0)),
        pl.BlockSpec((1, 1, q_rows, head_dim), lambda b, h, *_: (b, h, 0, 0)),
        pl.BlockSpec((1, q_rows, w_len), lambda b, h, *_: (b, 0, 0)),
    ]
    vmem_args_q1: list[jax.Array] = [
        q_3d, r_3d, sk1_128, p_circ, rbw0_q, k_ring, v_ring, ks1_8, vs1_8, kn1_q, vn1_q, valid1_q
    ]
    if has_gate:
        assert gt1 is not None
        in_specs_q1.append(pl.BlockSpec((1, 1, q_rows, head_dim), lambda b, h, *_: (b, h, 0, 0)))
        vmem_args_q1.append(gt1)

    pallas_interp1: Any = (
        pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        if (interpret and not _is_tpu_interpret_active())
        else False
    )
    out1 = pl.pallas_call(
        kernel_q1,
        out_shape=jax.ShapeDtypeStruct((bsz, h_kv, q_rows, head_dim), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(bsz, h_kv),
            in_specs=in_specs_q1,
            out_specs=pl.BlockSpec((1, 1, q_rows, head_dim), lambda b, h, *_: (b, h, 0, 0)),
        ),
        compiler_params=_mosaic_cparams(("parallel", "parallel"), interpret=interpret),
        interpret=pallas_interp1,
        name="v3_swa_ring_decode_flash_q1",
    )(w0_1, *vmem_args_q1)
    return out1[:, :, :g_ratio, :].reshape(bsz, 1, h_q, head_dim)


# ===========================================================================
# 1b. End-to-End Dual-TC VMEM-Fused SWA Verify-8 (`Q = 8`, `B >= 1`)
# ===========================================================================
def build_swa_q8_ring_mask_v3(
    ring_pos: jax.Array,
    q_positions: jax.Array,
    *,
    slot_ids: jax.Array | None = None,
    sliding_window: int = SLIDING_WINDOW_SIZE,
) -> tuple[jax.Array, jax.Array]:
    """Hoist `(valid_8_bf16: (B, 8, W) bf16, qp0_mod_w: (B,) i32)` ONCE across all 40 SWA layers.

    Args:
        ring_pos: `(B, W)` int32 (when `slot_ids is None`) OR `(max_slots, W)` int32 (when
            `slot_ids` is provided). Strictly read-only prior history (`ring_pos < q_positions[:, 0]`).
        q_positions: `(B, 8)` int32 contiguous verify positions `q0 + 0..7` per batch row.
        slot_ids: optional `(B,)` int32 active session slot indices.
        sliding_window: SWA window length (default `1024`).

    Returns:
        `(valid_8_bf16, qp0_mod_w)` ready to pass directly into `swa_fused_q8_pallas_v3` across
        all 40 SWA layers with zero redundant per-layer mask recomputation.
    """
    cur_rp = ring_pos[slot_ids] if slot_ids is not None else ring_pos
    w_len = int(cur_rp.shape[-1])
    qp_i32 = q_positions.astype(jnp.int32)
    if qp_i32.ndim != 2 or not (1 <= int(qp_i32.shape[1]) <= 8):
        raise ValueError(f"Expected q_positions shape (B, 1..8), got {q_positions.shape}")
    q_len_in = int(qp_i32.shape[1])
    if q_len_in < 8:
        qp_tail = qp_i32[:, -1:] + jnp.arange(1, 8 - q_len_in + 1, dtype=jnp.int32)[None, :]
        qp_i32 = jnp.concatenate([qp_i32, qp_tail], axis=1)
    q0 = qp_i32[:, 0]
    dist_8 = qp_i32[:, :, None] - cur_rp[:, None, :]  # (B, 8, W)
    valid_8_bf16 = (
        (cur_rp[:, None, :] >= 0)
        & (cur_rp[:, None, :] < q0[:, None, None])
        & (dist_8 >= 0)
        & (dist_8 < sliding_window)
    ).astype(jnp.bfloat16)
    qp0_mod_w = jnp.mod(q0, jnp.int32(w_len))
    return valid_8_bf16, qp0_mod_w


def swa_fused_q8_pallas_v3(
    qkvgrs: jax.Array,              # (B, 8, 3840) bf16 raw output from w8a8_dense_pallas_v3(w_qkvgr)
    past_k_all: jax.Array,          # (L_all, B, 8, 256) bf16 hoisted 3-tap K past (rows 0..2) [or (L_all, B, 3, 256)]
    past_v_all: jax.Array,          # (L_all, B, 8, 256) bf16 hoisted 3-tap V past (rows 0..2) [or (L_all, B, 3, 256)]
    k_conv_all: jax.Array,          # (L_swa, 8, 256) f32 static K conv weights (rows 0..3) [or (L_swa, 256, 4)]
    v_conv_all: jax.Array,          # (L_swa, 8, 256) f32 static V conv weights (rows 0..3) [or (L_swa, 256, 4)]
    q_clip_all: jax.Array,          # (L_swa, 2, 8, 128) f32 hoisted padded Q clip [or (L_swa, 12, 128)]
    rel_clip_all: jax.Array,        # (L_swa, 2, 8, 128) f32 hoisted padded Rel clip [or (L_swa, 2, 8, 16) / (L_swa, 12, 16)]
    rel_bias_rev_t_all: jax.Array,  # (L_swa, 16, 1024) bf16 reversed-transposed rel_bias (`rel_bias_w[::-1].T`)
    swa_kr_ro: jax.Array,           # (L_swa, max_slots, 2, 1024, 128) int8 read-only 5D SWA K ring
    swa_vr_ro: jax.Array,           # (L_swa, max_slots, 2, 1024, 128) int8 read-only 5D SWA V ring
    swa_ks_ro: jax.Array,           # (L_swa, max_slots, 2, 8, 1024) bf16 [or (L_swa, B, 2, 8, 1024) / (L_swa, max_slots, 2, 1024)]
    swa_vs_ro: jax.Array,           # (L_swa, max_slots, 2, 8, 1024) bf16 [or (L_swa, B, 2, 8, 1024) / (L_swa, max_slots, 2, 1024)]
    valid_8_bf16: jax.Array,        # (B, 8, 1024) bf16 hoisted ring validity mask from `build_swa_q8_ring_mask_v3`
    slot_ids: jax.Array,            # (B,) int32 active session slot IDs
    qp0_mod_w: jax.Array,           # (B,) int32 `q_positions[:, 0] % W` in `[0, W)`
    *,
    swa_idx: jax.Array | int,
    layer_idx: jax.Array | int,
    qk_clip: float,
    rel_clip_thr: float,
    rms_norm_eps: float = 1e-6,
    ks_indexed_by_slot: bool = True,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """End-to-end Dual-TC VMEM-fused SWA Verify-8 (`Q = 8`, `B >= 1`) straight from `w_qkvgr` -> `w_o`!

    Replaces the entire unfused SWA verify-8 prologue + `rel_bias` reverse/transpose + 5D ring HBM
    gather + `swa_ring_verify_flash_pallas_v3` + output reshape across all 40 SWA layers with ONE
    single `grid=(B, 2)` Dual-TensorCore Pallas kernel (`dimension_semantics=("parallel", "parallel")`):

      1. Slices `Q (6x8x128)`, `R (6x8x16)`, residual-packed `sinks = sink_hi + sink_lo`, `K (8x128)`,
         `V (8x128)` directly from `qkvgrs` (`(B, 8, 3840)`) in VMEM.
      2. Runs exact 4-tap causal K/V ShortConv (`1/sqrt(5)` scaling + bf16 round) via `pltpu.roll`
         on `(8, 128)` tiles using hoisted `past_k_all` / `past_v_all` + `k_conv_all` / `v_conv_all`.
      3. Applies Q/K/R L2-clip & gamma-free V RMSNorm in VMEM.
      4. Quantizes `(k_h, v_h)` to symmetric INT8 `(kq_t, ks_t, vq_t, vs_t)`, writes them directly in
         `(B, 2, 8, 128)` / `(B, 2, 8)` layouts, and forms `k_new_q` / `v_new_q` in VMEM.
      5. Computes ONE `(48, 128) @ (128, 1024)` MXU projection on `rel_bias_rev_t_all[swa_idx]`,
         deriving BOTH prior-ring relative bias (1 dynamic `pltpu.roll` by `(qp0 + 1) & (W - 1)` +
         3 static shear rolls `(4, 2, 1)`) AND causal `Q = 8` self relative bias (slicing the aligned
         last 128 cols `W-128 : W` + static roll `1` + 3 static shear rolls `(4, 2, 1)` — zero second
         MXU projection!), then fuses prior-1024 INT8 ring attention (direct 5D DMA via `(swa_idx,
         slot_ids[b], h)`), causal `Q = 8` self-attention, FP32 online-softmax merge with `sinks`,
         and `sigmoid(gate)` directly into `(B, 8, 1536) bf16` with ZERO post-kernel transpose/reshape.

    Note on verify-8 ShortConv deltas:
        For `Q = 8`, `extract_verify_conv_new_tokens_v3(k_win)` is identical to the raw un-convolved
        `k_p = qkvgrs[:, :, 3072:3328]` and `v_p = qkvgrs[:, :, 3328:3584]`, so callers slice those
        directly from `qkvgrs` without an extra HBM write from the kernel.

    Returns:
        - `gated`: `(B, 8, 1536) bf16` ready directly for `w8a8_dense_pallas_v3(w_o)`
        - `kq_t`:  `(B, 2, 8, 128) int8`
        - `vq_t`:  `(B, 2, 8, 128) int8`
        - `ks_t`:  `(B, 2, 8) bf16`
        - `vs_t`:  `(B, 2, 8) bf16`
    """
    if qkvgrs.ndim != 3 or not (2 <= int(qkvgrs.shape[1]) <= 8) or int(qkvgrs.shape[2]) != 3840:
        raise ValueError(f"Expected qkvgrs shape (B, 2..8, 3840), got {qkvgrs.shape}")

    bsz = int(qkvgrs.shape[0])
    q_len = int(qkvgrs.shape[1])
    pad_q = 8 - q_len
    h_kv = 2
    g_ratio = 6
    q_rows = g_ratio * 8  # 48 = 6 * 8 exact sublane tiles!
    head_dim = HEAD_DIM   # 128
    d_rel = D_REL         # 16
    w_len = int(swa_kr_ro.shape[-2])

    if (
        swa_kr_ro.ndim != 5
        or swa_vr_ro.ndim != 5
        or int(swa_kr_ro.shape[2]) != h_kv
        or int(swa_kr_ro.shape[4]) != head_dim
        or w_len != SLIDING_WINDOW_SIZE
        or (w_len & (w_len - 1)) != 0
        or (w_len % 128 != 0)
    ):
        raise ValueError(
            f"Expected 5D SWA rings (L_swa, S, 2, {SLIDING_WINDOW_SIZE}, 128), got {swa_kr_ro.shape} / {swa_vr_ro.shape}"
        )
    if rel_bias_rev_t_all.ndim != 3 or tuple(rel_bias_rev_t_all.shape[1:]) != (d_rel, w_len):
        raise ValueError(
            f"Expected rel_bias_rev_t_all shape (L_swa, {d_rel}, {w_len}), got {rel_bias_rev_t_all.shape}"
        )
    if (
        valid_8_bf16.ndim != 3
        or int(valid_8_bf16.shape[0]) != bsz
        or int(valid_8_bf16.shape[2]) != w_len
        or int(valid_8_bf16.shape[1]) not in (q_len, 8)
    ):
        raise ValueError(
            f"Expected valid_8_bf16 shape {(bsz, 8, w_len)} or {(bsz, q_len, w_len)}, got {valid_8_bf16.shape}"
        )

    n_swa = int(rel_bias_rev_t_all.shape[0])

    # Normalize optional unpadded inputs (zero-overhead no-ops when hoisted in native 8x128 layout!)
    qkvgrs_in = qkvgrs.astype(jnp.bfloat16)
    if pad_q > 0:
        qkvgrs_in = jnp.pad(qkvgrs_in, ((0, 0), (0, pad_q), (0, 0)))
    valid_in = valid_8_bf16.astype(jnp.bfloat16)
    if int(valid_in.shape[1]) < 8:
        valid_in = jnp.pad(valid_in, ((0, 0), (0, 8 - int(valid_in.shape[1])), (0, 0)))
    rbw_in = rel_bias_rev_t_all.astype(jnp.bfloat16)

    if past_k_all.ndim != 4 or int(past_k_all.shape[1]) != bsz or int(past_k_all.shape[3]) != 256:
        raise ValueError(f"Expected past_k_all shape (L_all, {bsz}, 8|3, 256), got {past_k_all.shape}")
    if int(past_k_all.shape[2]) == 3:
        pk_in = jnp.pad(past_k_all.astype(jnp.bfloat16), ((0, 0), (0, 0), (0, 5), (0, 0)))
    elif int(past_k_all.shape[2]) == 8:
        pk_in = past_k_all.astype(jnp.bfloat16)
    else:
        raise ValueError(f"past_k_all axis 2 must be 8 or 3, got {past_k_all.shape}")

    if past_v_all.ndim != 4 or int(past_v_all.shape[1]) != bsz or int(past_v_all.shape[3]) != 256:
        raise ValueError(f"Expected past_v_all shape (L_all, {bsz}, 8|3, 256), got {past_v_all.shape}")
    if int(past_v_all.shape[2]) == 3:
        pv_in = jnp.pad(past_v_all.astype(jnp.bfloat16), ((0, 0), (0, 0), (0, 5), (0, 0)))
    elif int(past_v_all.shape[2]) == 8:
        pv_in = past_v_all.astype(jnp.bfloat16)
    else:
        raise ValueError(f"past_v_all axis 2 must be 8 or 3, got {past_v_all.shape}")

    if k_conv_all.ndim == 3 and tuple(k_conv_all.shape[1:]) == (8, 256):
        kc_in = k_conv_all.astype(jnp.float32)
    elif k_conv_all.ndim == 3 and tuple(k_conv_all.shape[1:]) == (256, 4):
        kc_in = jnp.pad(jnp.swapaxes(k_conv_all.astype(jnp.float32), 1, 2), ((0, 0), (0, 4), (0, 0)))
    else:
        raise ValueError(f"Expected k_conv_all shape (L_swa, 8, 256) or (L_swa, 256, 4), got {k_conv_all.shape}")

    if v_conv_all.ndim == 3 and tuple(v_conv_all.shape[1:]) == (8, 256):
        vc_in = v_conv_all.astype(jnp.float32)
    elif v_conv_all.ndim == 3 and tuple(v_conv_all.shape[1:]) == (256, 4):
        vc_in = jnp.pad(jnp.swapaxes(v_conv_all.astype(jnp.float32), 1, 2), ((0, 0), (0, 4), (0, 0)))
    else:
        raise ValueError(f"Expected v_conv_all shape (L_swa, 8, 256) or (L_swa, 256, 4), got {v_conv_all.shape}")

    if q_clip_all.ndim == 4 and tuple(q_clip_all.shape[1:]) == (2, 8, head_dim):
        qclip_in = q_clip_all.astype(jnp.float32)
    elif q_clip_all.ndim == 3 and tuple(q_clip_all.shape[1:]) == (12, head_dim):
        qclip_in = jnp.pad(
            q_clip_all.astype(jnp.float32).reshape(n_swa, 2, 6, head_dim),
            ((0, 0), (0, 0), (0, 2), (0, 0)),
        )
    else:
        raise ValueError(
            f"Expected q_clip_all shape (L_swa, 2, 8, 128) or (L_swa, 12, 128), got {q_clip_all.shape}"
        )

    if rel_clip_all.ndim == 4 and tuple(rel_clip_all.shape[1:]) == (2, 8, head_dim):
        rclip_in = rel_clip_all.astype(jnp.float32)
    elif rel_clip_all.ndim == 4 and tuple(rel_clip_all.shape[1:]) == (2, 8, d_rel):
        rclip_in = jnp.pad(rel_clip_all.astype(jnp.float32), ((0, 0), (0, 0), (0, 0), (0, head_dim - d_rel)))
    elif rel_clip_all.ndim == 3 and tuple(rel_clip_all.shape[1:]) == (12, d_rel):
        rclip_in = jnp.pad(
            rel_clip_all.astype(jnp.float32).reshape(n_swa, 2, 6, d_rel),
            ((0, 0), (0, 0), (0, 2), (0, head_dim - d_rel)),
        )
    else:
        raise ValueError(
            f"Expected rel_clip_all shape (L_swa, 2, 8, 128), (L_swa, 2, 8, 16), or (L_swa, 12, 16), "
            f"got {rel_clip_all.shape}"
        )

    swa_arr = jnp.asarray(swa_idx, dtype=jnp.int32).reshape(1)
    il_arr = jnp.asarray(layer_idx, dtype=jnp.int32).reshape(1)
    slot_ids_i32 = jnp.asarray(slot_ids, dtype=jnp.int32).reshape(bsz)
    qp0_i32 = jnp.asarray(qp0_mod_w, dtype=jnp.int32).reshape(bsz)

    # Ring scales:
    #   - 5D (L_swa, max_slots, 2, 8, W) with ks_indexed_by_slot=True  -> direct 5D DMA (0 copy!)
    #   - 5D (L_swa, B, 2, 8, W)         with ks_indexed_by_slot=False -> hoisted batch DMA (0 per-layer copy!)
    #   - 4D (L_swa, max_slots, 2, W)    -> fallback per-layer gather + 8-row broadcast
    if swa_ks_ro.ndim == 5 and swa_vs_ro.ndim == 5 and int(swa_ks_ro.shape[-2]) == 8:
        ks_in = swa_ks_ro.astype(jnp.bfloat16)
        vs_in = swa_vs_ro.astype(jnp.bfloat16)
        if ks_indexed_by_slot:
            ks_spec = pl.BlockSpec((None, None, 1, 8, w_len), lambda b, h, sw, il, sl, qp: (sw[0], sl[b], h, 0, 0))
        else:
            ks_spec = pl.BlockSpec((None, None, 1, 8, w_len), lambda b, h, sw, il, sl, qp: (sw[0], b, h, 0, 0))
    elif swa_ks_ro.ndim == 4 and swa_vs_ro.ndim == 4 and int(swa_ks_ro.shape[-1]) == w_len:
        ks_cur = swa_ks_ro[swa_arr[0], slot_ids_i32]  # (B, 2, W)
        vs_cur = swa_vs_ro[swa_arr[0], slot_ids_i32]
        ks_in = jnp.broadcast_to(ks_cur[:, :, None, :].astype(jnp.bfloat16), (bsz, h_kv, 8, w_len))
        vs_in = jnp.broadcast_to(vs_cur[:, :, None, :].astype(jnp.bfloat16), (bsz, h_kv, 8, w_len))
        ks_spec = pl.BlockSpec((None, 1, 8, w_len), lambda b, h, *_: (b, h, 0, 0))
    else:
        raise ValueError(
            f"Unsupported swa_ks_ro / swa_vs_ro shapes: {swa_ks_ro.shape} / {swa_vs_ro.shape}"
        )

    scale = float(1.0 / math.sqrt(head_dim))
    scale_log2 = float(scale * LOG2E)
    neg_inf_log2 = float(NEG_INF * LOG2E)
    inv_sqrt5_f32 = float(1.0 / math.sqrt(5.0))
    w_mask_i32 = int(w_len - 1)

    def _kfn(
        sw_s,
        il_s,
        sl_s,
        qp0_s,
        qkvgr_ref,
        pk_ref,
        pv_ref,
        kc_ref,
        vc_ref,
        qclip_ref,
        rclip_ref,
        rbw_ref,
        kr_ref,
        vr_ref,
        ks_ref,
        vs_ref,
        val_ref,
        gated_ref,
        kq_ref,
        vq_ref,
        kvsc_ref,
    ):
        b = pl.program_id(0)
        h = pl.program_id(1)
        sh0 = (qp0_s[b] + jnp.int32(1)) & jnp.int32(w_mask_i32)

        row_iota = jax.lax.broadcasted_iota(jnp.int32, (8, head_dim), 0)
        col_iota = jax.lax.broadcasted_iota(jnp.int32, (8, head_dim), 1)
        col_lt16 = col_iota < d_rel
        col0_m = col_iota == 0
        z_8x128 = jnp.zeros((8, head_dim), dtype=jnp.float32)

        # 1. Extract Q (6 heads x 8 tokens x 128) & apply learned q_clip L2-clip in VMEM
        qc_8 = qclip_ref[...].astype(jnp.float32)  # (8, 128) f32 (rows 0..5 = heads for this h_kv)
        q_tiles = []
        for g in range(g_ratio):
            qg_raw = jnp.where(
                h == 0,
                qkvgr_ref[0, :, pl.ds(g * head_dim, head_dim)],
                qkvgr_ref[0, :, pl.ds(768 + g * head_dim, head_dim)],
            ).astype(jnp.float32)
            qc_g = jnp.sum(jnp.where(row_iota == g, qc_8, z_8x128), axis=0, keepdims=True)
            qy_g = qg_raw * qc_g
            qn_g = jnp.sqrt(jnp.sum(qy_g * qy_g, axis=-1, keepdims=True)) + jnp.float32(1e-6)
            q_tiles.append(
                (qy_g * jnp.minimum(jnp.float32(qk_clip) / qn_g, jnp.float32(1.0))).astype(jnp.bfloat16)
            )
        q_tile = jnp.concatenate(q_tiles, axis=0)  # (48, 128) bf16 (`row = g * 8 + t`)

        # 2. Extract R (6 heads x 8 tokens x 16 in cols 0..15) & apply rel_clip L2-clip, plus Sinks
        r0_raw = qkvgr_ref[0, :, pl.ds(3584, head_dim)].astype(jnp.float32)  # (8, 128)
        r1_raw = qkvgr_ref[0, :, pl.ds(3712, head_dim)].astype(jnp.float32)  # (8, 128)
        rc_8 = rclip_ref[...].astype(jnp.float32)  # (8, 128) f32 (rows 0..5, cols 0..15 active)
        r_tiles = []
        for g in range(g_ratio):
            r_h0 = r0_raw if g == 0 else pltpu.roll(r0_raw, (head_dim - g * d_rel) % head_dim, axis=1)
            if g == 0:
                r_h1 = pltpu.roll(r0_raw, 32, axis=1)  # col 96 -> 0
            elif g == 1:
                r_h1 = pltpu.roll(r0_raw, 16, axis=1)  # col 112 -> 0
            else:
                sh_r1 = (head_dim - (g - 2) * d_rel) % head_dim
                r_h1 = r1_raw if sh_r1 == 0 else pltpu.roll(r1_raw, sh_r1, axis=1)
            rg_raw = jnp.where(col_lt16, jnp.where(h == 0, r_h0, r_h1), z_8x128)
            rc_g = jnp.sum(jnp.where(row_iota == g, rc_8, z_8x128), axis=0, keepdims=True)
            ry_g = rg_raw * rc_g
            rn_g = jnp.sqrt(jnp.sum(ry_g * ry_g, axis=-1, keepdims=True)) + jnp.float32(1e-6)
            r_tiles.append(
                (ry_g * jnp.minimum(jnp.float32(rel_clip_thr) / rn_g, jnp.float32(1.0))).astype(jnp.bfloat16)
            )
        r_tile_128 = jnp.concatenate(r_tiles, axis=0)  # (48, 128) bf16 (cols 16..127 == 0)

        # Sinks: s_hi at [3776:3788] (r1 cols 64..75), s_lo at [3788:3800] (r1 cols 76..87)
        s_sum = (
            pltpu.roll(r1_raw, 64, axis=1) + pltpu.roll(r1_raw, 52, axis=1)
        ).astype(jnp.bfloat16).astype(jnp.float32)  # (8, 128) cols 0..11 = 12 heads
        s_sel = jnp.where(h == 0, s_sum, pltpu.roll(s_sum, head_dim - g_ratio, axis=1))
        sk_tiles = [
            jnp.broadcast_to(
                jnp.sum(jnp.where(col_iota == g, s_sel, z_8x128), axis=-1, keepdims=True),
                (8, head_dim),
            )
            for g in range(g_ratio)
        ]
        sk2 = jnp.concatenate(sk_tiles, axis=0)[:, 0:1] * jnp.float32(LOG2E)  # (48, 1) f32

        # 3. 4-tap causal K ShortConv + L2-clip + INT8 quantize + dequantize (native (8, 128) tile!)
        inv_sqrt5 = jnp.float32(inv_sqrt5_f32)
        kp_raw = jnp.where(
            h == 0,
            qkvgr_ref[0, :, pl.ds(3072, head_dim)],
            qkvgr_ref[0, :, pl.ds(3200, head_dim)],
        ).astype(jnp.float32)  # (8, 128)
        pk_raw = pk_ref[...].astype(jnp.float32)  # (8, 128), rows 0..2 = [t-3, t-2, t-1]
        kw = kc_ref[...].astype(jnp.float32)      # (8, 128), rows 0..3 = [w0, w1, w2, w3]
        kw0 = jnp.sum(jnp.where(row_iota == 0, kw, z_8x128), axis=0, keepdims=True)
        kw1 = jnp.sum(jnp.where(row_iota == 1, kw, z_8x128), axis=0, keepdims=True)
        kw2 = jnp.sum(jnp.where(row_iota == 2, kw, z_8x128), axis=0, keepdims=True)
        kw3 = jnp.sum(jnp.where(row_iota == 3, kw, z_8x128), axis=0, keepdims=True)

        k_tap0 = jnp.where(row_iota >= 3, pltpu.roll(kp_raw, 3, axis=0), pk_raw)
        k_tap1 = jnp.where(row_iota >= 2, pltpu.roll(kp_raw, 2, axis=0), pltpu.roll(pk_raw, 7, axis=0))
        k_tap2 = jnp.where(row_iota >= 1, pltpu.roll(kp_raw, 1, axis=0), pltpu.roll(pk_raw, 6, axis=0))
        k_conv_out = k_tap0 * kw0 + k_tap1 * kw1 + k_tap2 * kw2 + kp_raw * kw3
        k_c = ((kp_raw + k_conv_out) * inv_sqrt5).astype(jnp.bfloat16).astype(jnp.float32)

        k_norm = jnp.sqrt(jnp.sum(k_c * k_c, axis=-1, keepdims=True)) + jnp.float32(1e-6)
        k_h = (
            k_c * jnp.minimum(jnp.float32(qk_clip) / k_norm, jnp.float32(1.0))
        ).astype(jnp.bfloat16).astype(jnp.float32)
        k_sc_bf16 = jnp.maximum(
            jnp.max(jnp.abs(k_h), axis=-1, keepdims=True) / jnp.float32(127.0),
            jnp.float32(1e-12),
        ).astype(jnp.bfloat16)
        k_q_i8 = jnp.clip(
            jnp.rint(k_h / k_sc_bf16.astype(jnp.float32)),
            jnp.float32(-127.0),
            jnp.float32(127.0),
        ).astype(jnp.int8)
        kn_bf16 = (k_q_i8.astype(jnp.bfloat16) * k_sc_bf16).astype(jnp.bfloat16)  # (8, 128) bf16

        # 4. 4-tap causal V ShortConv + gamma-free RMSNorm + INT8 quantize + dequantize ((8, 128) tile!)
        vp_raw = jnp.where(
            h == 0,
            qkvgr_ref[0, :, pl.ds(3328, head_dim)],
            qkvgr_ref[0, :, pl.ds(3456, head_dim)],
        ).astype(jnp.float32)  # (8, 128)
        pv_raw = pv_ref[...].astype(jnp.float32)  # (8, 128), rows 0..2 = [t-3, t-2, t-1]
        vw = vc_ref[...].astype(jnp.float32)      # (8, 128), rows 0..3 = [w0, w1, w2, w3]
        vw0 = jnp.sum(jnp.where(row_iota == 0, vw, z_8x128), axis=0, keepdims=True)
        vw1 = jnp.sum(jnp.where(row_iota == 1, vw, z_8x128), axis=0, keepdims=True)
        vw2 = jnp.sum(jnp.where(row_iota == 2, vw, z_8x128), axis=0, keepdims=True)
        vw3 = jnp.sum(jnp.where(row_iota == 3, vw, z_8x128), axis=0, keepdims=True)

        v_tap0 = jnp.where(row_iota >= 3, pltpu.roll(vp_raw, 3, axis=0), pv_raw)
        v_tap1 = jnp.where(row_iota >= 2, pltpu.roll(vp_raw, 2, axis=0), pltpu.roll(pv_raw, 7, axis=0))
        v_tap2 = jnp.where(row_iota >= 1, pltpu.roll(vp_raw, 1, axis=0), pltpu.roll(pv_raw, 6, axis=0))
        v_conv_out = v_tap0 * vw0 + v_tap1 * vw1 + v_tap2 * vw2 + vp_raw * vw3
        v_c = ((vp_raw + v_conv_out) * inv_sqrt5).astype(jnp.bfloat16).astype(jnp.float32)

        v_inv = jax.lax.rsqrt(jnp.mean(v_c * v_c, axis=-1, keepdims=True) + jnp.float32(rms_norm_eps))
        v_h = (v_c * v_inv).astype(jnp.bfloat16).astype(jnp.float32)
        v_sc_bf16 = jnp.maximum(
            jnp.max(jnp.abs(v_h), axis=-1, keepdims=True) / jnp.float32(127.0),
            jnp.float32(1e-12),
        ).astype(jnp.bfloat16)
        v_q_i8 = jnp.clip(
            jnp.rint(v_h / v_sc_bf16.astype(jnp.float32)),
            jnp.float32(-127.0),
            jnp.float32(127.0),
        ).astype(jnp.int8)
        vn_bf16 = (v_q_i8.astype(jnp.bfloat16) * v_sc_bf16).astype(jnp.bfloat16)  # (8, 128) bf16

        # Store quantized new K/V & packed (k_sc, v_sc) directly to HBM outputs
        kq_ref[0, 0] = k_q_i8
        vq_ref[0, 0] = v_q_i8
        kvsc_ref[0, 0] = jnp.where(col0_m, k_sc_bf16, v_sc_bf16)

        # 5. Single MXU relative-bias projection -> BOTH prior-1024 ring bias AND causal Q=8 self bias!
        rbw_128 = jnp.pad(rbw_ref[...], ((0, head_dim - d_rel), (0, 0)))  # (128, 1024) bf16
        rb_rev2 = jax.lax.dot_general(
            r_tile_128,
            rbw_128,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ) * jnp.float32(LOG2E)  # (48, 1024) f32 (col c = rel_bias_w[1023 - c] * LOG2E)

        # 5a. Prior 1024-token INT8 ring attention: 1 dynamic roll `(qp0 + 1) & (W-1)` + 3 static shear rolls
        rb_r = pltpu.roll(rb_rev2, sh0, axis=1)
        i_w = jax.lax.broadcasted_iota(jnp.int32, (q_rows, w_len), 0) & 7
        for bit in (4, 2, 1):
            rb_r = jnp.where((i_w & bit) != 0, pltpu.roll(rb_r, bit, axis=1), rb_r)

        kr_bf16 = kr_ref[0].astype(jnp.bfloat16)  # (1024, 128) bf16
        vr_bf16 = vr_ref[0].astype(jnp.bfloat16)  # (1024, 128) bf16
        ks_row = ks_ref[0, 0:1, :].astype(jnp.float32) * jnp.float32(scale_log2)
        vs_row = vs_ref[0, 0:1, :].astype(jnp.float32)

        qk_r = jax.lax.dot_general(
            q_tile,
            kr_bf16,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # (48, 1024) f32
        val_r = jnp.tile(val_ref[0], (g_ratio, 1)) > jnp.bfloat16(0.5)
        lg2_r = jnp.where(val_r, qk_r * ks_row + rb_r, jnp.float32(neg_inf_log2))
        m2_r = jnp.max(lg2_r, axis=1, keepdims=True)
        m2_base = jnp.maximum(sk2, m2_r)
        p_r = jnp.where(val_r, jnp.exp2(lg2_r - m2_base), jnp.float32(0.0))
        l_base = jnp.exp2(sk2 - m2_base) + jnp.sum(p_r, axis=1, keepdims=True)
        # Masked slots may hold another session's NaN V scale; 0 * NaN is NaN, so mask the product.
        acc_base = jax.lax.dot_general(
            jnp.where(val_r, p_r * vs_row, jnp.float32(0.0)).astype(jnp.bfloat16),
            vr_bf16,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # (48, 128) f32

        # 5b. Causal Q=8 self-attention (zero second rel_bias MXU dot! Slice aligned cols W-128..W!)
        rb_s = pltpu.roll(rb_rev2[:, w_len - head_dim : w_len], 1, axis=1)  # (48, 128) f32
        i_s = jax.lax.broadcasted_iota(jnp.int32, (q_rows, head_dim), 0) & 7
        k_s = jax.lax.broadcasted_iota(jnp.int32, (q_rows, head_dim), 1)
        for bit in (4, 2, 1):
            rb_s = jnp.where((i_s & bit) != 0, pltpu.roll(rb_s, bit, axis=1), rb_s)

        kn_pad = jnp.pad(kn_bf16, ((0, head_dim - 8), (0, 0)))  # (128, 128) bf16 in VMEM
        vn_pad = jnp.pad(vn_bf16, ((0, head_dim - 8), (0, 0)))  # (128, 128) bf16 in VMEM
        qk_s = jax.lax.dot_general(
            q_tile,
            kn_pad,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # (48, 128) f32
        val_s = (k_s < 8) & (k_s <= i_s)
        lg2_s = jnp.where(val_s, qk_s * jnp.float32(scale_log2) + rb_s, jnp.float32(neg_inf_log2))
        m2_s = jnp.max(lg2_s, axis=1, keepdims=True)
        m2_all = jnp.maximum(m2_base, m2_s)
        alpha = jnp.exp2(m2_base - m2_all)
        p_s = jnp.where(val_s, jnp.exp2(lg2_s - m2_all), jnp.float32(0.0))
        l_all = l_base * alpha + jnp.sum(p_s, axis=1, keepdims=True)
        pv_s = jax.lax.dot_general(
            p_s.astype(jnp.bfloat16),
            vn_pad,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # (48, 128) f32
        out_f32 = (acc_base * alpha + pv_s) / jnp.maximum(l_all, jnp.float32(1e-12))

        # 6. Fused sigmoid(gate) + direct (B, 8, 1536) store (0 post-kernel transpose/reshape!)
        for g in range(g_ratio):
            out_g = out_f32[g * 8 : (g + 1) * 8, :]  # (8, 128) f32
            gate_g = jnp.where(
                h == 0,
                qkvgr_ref[0, :, pl.ds(1536 + g * head_dim, head_dim)],
                qkvgr_ref[0, :, pl.ds(2304 + g * head_dim, head_dim)],
            ).astype(jnp.float32)
            gated_g = (
                out_g.astype(jnp.bfloat16).astype(jnp.float32) * jax.nn.sigmoid(gate_g)
            ).astype(jnp.bfloat16)
            gated_ref[0, :, pl.ds(g * head_dim, head_dim)] = gated_g

    in_specs = [
        pl.BlockSpec((1, 8, 3840), lambda b, h, *_: (b, 0, 0)),
        pl.BlockSpec((None, None, 8, head_dim), lambda b, h, sw, il, sl, qp: (il[0], b, 0, h)),
        pl.BlockSpec((None, None, 8, head_dim), lambda b, h, sw, il, sl, qp: (il[0], b, 0, h)),
        pl.BlockSpec((None, 8, head_dim), lambda b, h, sw, il, sl, qp: (sw[0], 0, h)),
        pl.BlockSpec((None, 8, head_dim), lambda b, h, sw, il, sl, qp: (sw[0], 0, h)),
        pl.BlockSpec((None, None, 8, head_dim), lambda b, h, sw, il, sl, qp: (sw[0], h, 0, 0)),
        pl.BlockSpec((None, None, 8, head_dim), lambda b, h, sw, il, sl, qp: (sw[0], h, 0, 0)),
        pl.BlockSpec((None, d_rel, w_len), lambda b, h, sw, il, sl, qp: (sw[0], 0, 0)),
        pl.BlockSpec((None, None, 1, w_len, head_dim), lambda b, h, sw, il, sl, qp: (sw[0], sl[b], h, 0, 0)),
        pl.BlockSpec((None, None, 1, w_len, head_dim), lambda b, h, sw, il, sl, qp: (sw[0], sl[b], h, 0, 0)),
        ks_spec,
        ks_spec,
        pl.BlockSpec((1, 8, w_len), lambda b, h, *_: (b, 0, 0)),
    ]

    cost_est = pl.CostEstimate(
        flops=int(bsz * h_kv * (q_rows * w_len * (4 * head_dim + 2 * d_rel) + q_rows * head_dim * 4 * head_dim)),
        transcendentals=int(bsz * h_kv * (q_rows * w_len + q_rows * head_dim + q_rows * head_dim)),
        bytes_accessed=int(
            bsz * h_kv * (2 * w_len * head_dim + 2 * 8 * w_len * 2 + 8 * 768 * 2 + 2 * 8 * head_dim)
            + bsz * (8 * 3840 * 2 + 8 * w_len * 2)
            + d_rel * w_len * 2
        ),
    )

    pallas_interp: Any = (
        pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        if (interpret and not _is_tpu_interpret_active())
        else False
    )

    gated, kq_t, vq_t, kv_sc_128 = pl.pallas_call(
        _kfn,
        out_shape=[
            jax.ShapeDtypeStruct((bsz, 8, 1536), jnp.bfloat16),
            jax.ShapeDtypeStruct((bsz, h_kv, 8, head_dim), jnp.int8),
            jax.ShapeDtypeStruct((bsz, h_kv, 8, head_dim), jnp.int8),
            jax.ShapeDtypeStruct((bsz, h_kv, 8, head_dim), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(bsz, h_kv),
            in_specs=in_specs,
            out_specs=[
                pl.BlockSpec((1, 8, 768), lambda b, h, *_: (b, 0, h)),
                pl.BlockSpec((1, 1, 8, head_dim), lambda b, h, *_: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, 8, head_dim), lambda b, h, *_: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, 8, head_dim), lambda b, h, *_: (b, h, 0, 0)),
            ],
        ),
        compiler_params=_mosaic_cparams(
            ("parallel", "parallel"),
            interpret=interpret,
            vmem_limit_bytes=32 * 1024 * 1024,
        ),
        cost_estimate=cost_est,
        interpret=pallas_interp,
        name="inkling2_v5p_swa_fused_q8_v3",
    )(
        swa_arr,
        il_arr,
        slot_ids_i32,
        qp0_i32,
        qkvgrs_in,
        pk_in,
        pv_in,
        kc_in,
        vc_in,
        qclip_in,
        rclip_in,
        rbw_in,
        swa_kr_ro,
        swa_vr_ro,
        ks_in,
        vs_in,
        valid_in,
    )

    ks_t = kv_sc_128[:, :, :, 0]  # (B, 2, 8) bf16
    vs_t = kv_sc_128[:, :, :, 1]  # (B, 2, 8) bf16
    if pad_q > 0:
        return (
            gated[:, :q_len, :],
            kq_t[:, :, :q_len, :],
            vq_t[:, :, :q_len, :],
            ks_t[:, :, :q_len],
            vs_t[:, :, :q_len],
        )
    return gated, kq_t, vq_t, ks_t, vs_t


# ===========================================================================
# 2. Chronological KV Band Builders + Parallel Flash-Prefill (`Q >= 128`)
# ===========================================================================
def build_swa_prefill_kv_band_v3(
    k_ring: jax.Array,       # (B, H_kv, 1024, 128) int8
    v_ring: jax.Array,       # (B, H_kv, 1024, 128) int8
    k_ring_sc: jax.Array,    # (B, H_kv, 1024) bf16
    v_ring_sc: jax.Array,    # (B, H_kv, 1024) bf16
    ring_pos: jax.Array,     # (B, 1024) int32
    k_new: jax.Array,        # (B, Q, H_kv, 128) bf16
    v_new: jax.Array,        # (B, Q, H_kv, 128) bf16
    q0: jax.Array,           # (B,) int32
    *,
    q_padded_len: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unwrap modulo SWA ring + `k_new/v_new` into chronological `(B, H_kv, 1024 + Q_pad, 128)` band."""
    bsz, h_kv, w_len, head_dim = k_ring.shape
    q_len = k_new.shape[1]
    pad_q = q_padded_len - q_len

    u = jnp.arange(w_len, dtype=jnp.int32)[None, :]  # (1, 1024)
    chron_slot = jnp.mod(q0[:, None] + u, w_len)     # (B, 1024)
    rp_chron = jnp.take_along_axis(ring_pos, chron_slot, axis=1)
    expected_pos = q0[:, None] - w_len + u
    valid_prior = (rp_chron >= 0) & (rp_chron == expected_pos)
    pos_prior = jnp.where(valid_prior, rp_chron, jnp.int32(-10_000_000))

    idx_4d = chron_slot[:, None, :, None]
    idx_3d = chron_slot[:, None, :]
    kr_c = jnp.take_along_axis(k_ring, idx_4d, axis=2).astype(jnp.bfloat16)
    vr_c = jnp.take_along_axis(v_ring, idx_4d, axis=2).astype(jnp.bfloat16)
    ks_c = jnp.take_along_axis(k_ring_sc, idx_3d, axis=2).astype(jnp.bfloat16)
    vs_c = jnp.take_along_axis(v_ring_sc, idx_3d, axis=2).astype(jnp.bfloat16)
    val_4d = valid_prior[:, None, :, None]
    k_prior = jnp.where(val_4d, kr_c * ks_c[..., None], jnp.bfloat16(0.0))
    v_prior = jnp.where(val_4d, vr_c * vs_c[..., None], jnp.bfloat16(0.0))

    kn_t = k_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
    vn_t = v_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
    pos_new = q0[:, None] + jnp.arange(q_len, dtype=jnp.int32)[None, :]
    if pad_q > 0:
        kn_t = jnp.pad(kn_t, ((0, 0), (0, 0), (0, pad_q), (0, 0)))
        vn_t = jnp.pad(vn_t, ((0, 0), (0, 0), (0, pad_q), (0, 0)))
        pos_new = jnp.pad(pos_new, ((0, 0), (0, pad_q)), constant_values=-10_000_000)

    k_band = jnp.concatenate([k_prior, kn_t], axis=2)
    v_band = jnp.concatenate([v_prior, vn_t], axis=2)
    pos_band = jnp.concatenate([pos_prior, pos_new], axis=1)
    return k_band, v_band, pos_band


def gather_global_kv_pages_pallas_v3(
    k_pages: jax.Array,       # ([L,] num_pages, H_kv, P, D) int8/int4/bf16
    v_pages: jax.Array,
    k_scales: jax.Array,      # ([L,] num_pages, H_kv, 8, P) or ([L,] num_pages, H_kv, P) bf16
    v_scales: jax.Array,
    page_ids: jax.Array,      # (n_pages,) int32
    *,
    layer_idx: jax.Array | int | None = None,
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-relayout TPU Mosaic DMA gather of `n_pages` global KV pages + scales.

    Uses the exact same `(1, 1, 1, P, D)` / `(1, 1, 1, 8, P)` `BlockSpec` shapes as
    `blockspec_far_splitk_pallas`, preventing XLA LayoutAssignment from propagating downstream
    axis transposes into the 5D global KV pool (which otherwise copies the entire `14-16 GiB`
    global KV pool into HBM temporaries and triggers `CompileTimeHbmOom` at high page counts).

    Returns `(kp_bf16, vp_bf16, ks_bf16, vs_bf16)` with shapes:
      - `kp_bf16, vp_bf16`: `(n_pages, H_kv, P, D)` `bf16`
      - `ks_bf16, vs_bf16`: `(n_pages, H_kv, P)` `bf16`
    """
    is_5d = k_pages.ndim == 5
    num_pages = int(k_pages.shape[1 if is_5d else 0])
    h_kv = int(k_pages.shape[-3])
    page_size = int(k_pages.shape[-2])
    head_dim = int(k_pages.shape[-1])
    pids = jnp.clip(jnp.asarray(page_ids, dtype=jnp.int32).reshape(-1), 0, max(num_pages - 1, 0))
    n_pages = int(pids.shape[0])

    has_8row_scales = (
        (is_5d and k_scales.ndim == 5 and int(k_scales.shape[-2]) == 8)
        or ((not is_5d) and k_scales.ndim == 4 and int(k_scales.shape[-2]) == 8)
    )
    eff_pallas = _should_use_pallas(use_pallas, interpret=interpret) and has_8row_scales and (page_size % 64 == 0) and (head_dim % 128 == 0) and (
        k_pages.dtype in (jnp.int8, jnp.int4, jnp.bfloat16)
    )

    if not eff_pallas:
        if is_5d:
            li = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32)
            kp = k_pages[li, pids].astype(jnp.bfloat16)
            vp = v_pages[li, pids].astype(jnp.bfloat16)
            if k_scales.ndim == 5:
                if int(k_scales.shape[-2]) * int(k_scales.shape[-1]) == page_size:
                    ks = k_scales[li, pids].reshape(n_pages, h_kv, page_size).astype(jnp.bfloat16)
                    vs = v_scales[li, pids].reshape(n_pages, h_kv, page_size).astype(jnp.bfloat16)
                else:
                    ks = k_scales[li, pids, :, 0, :].astype(jnp.bfloat16)
                    vs = v_scales[li, pids, :, 0, :].astype(jnp.bfloat16)
            else:
                ks = k_scales[li, pids].astype(jnp.bfloat16)
                vs = v_scales[li, pids].astype(jnp.bfloat16)
        else:
            kp = k_pages[pids].astype(jnp.bfloat16)
            vp = v_pages[pids].astype(jnp.bfloat16)
            if k_scales.ndim == 4:
                if int(k_scales.shape[-2]) * int(k_scales.shape[-1]) == page_size:
                    ks = k_scales[pids].reshape(n_pages, h_kv, page_size).astype(jnp.bfloat16)
                    vs = v_scales[pids].reshape(n_pages, h_kv, page_size).astype(jnp.bfloat16)
                else:
                    ks = k_scales[pids, :, 0, :].astype(jnp.bfloat16)
                    vs = v_scales[pids, :, 0, :].astype(jnp.bfloat16)
            else:
                ks = k_scales[pids].astype(jnp.bfloat16)
                vs = v_scales[pids].astype(jnp.bfloat16)
        return kp, vp, ks, vs

    layer_smem = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    sc_w = int(k_scales.shape[-1])

    def _gather_kernel(l_s, p_s, kp_ref, vp_ref, ks_ref, vs_ref, kp_out, vp_out, ks_out, vs_out):
        del l_s, p_s
        kp_out[0, 0] = (kp_ref[0, 0, 0] if is_5d else kp_ref[0, 0]).astype(jnp.bfloat16)
        vp_out[0, 0] = (vp_ref[0, 0, 0] if is_5d else vp_ref[0, 0]).astype(jnp.bfloat16)
        ks_out[0, 0] = (ks_ref[0, 0, 0] if is_5d else ks_ref[0, 0]).astype(jnp.bfloat16)
        vs_out[0, 0] = (vs_ref[0, 0, 0] if is_5d else vs_ref[0, 0]).astype(jnp.bfloat16)

    def _in_idx(p_i, h, l_s, p_s):
        phys = p_s[p_i]
        return (l_s[0], phys, h, 0, 0) if is_5d else (phys, h, 0, 0)

    kv_blk = (1, 1, 1, page_size, head_dim) if is_5d else (1, 1, page_size, head_dim)
    sc_blk = (1, 1, 1, 8, sc_w) if is_5d else (1, 1, 8, sc_w)

    pallas_interp: Any = (
        pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        if (interpret and not _is_tpu_interpret_active())
        else False
    )
    kp_out, vp_out, ks_8, vs_8 = pl.pallas_call(
        _gather_kernel,
        out_shape=[
            jax.ShapeDtypeStruct((n_pages, h_kv, page_size, head_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_pages, h_kv, page_size, head_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_pages, h_kv, 8, sc_w), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_pages, h_kv, 8, sc_w), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n_pages, h_kv),
            in_specs=[
                pl.BlockSpec(kv_blk, _in_idx),
                pl.BlockSpec(kv_blk, _in_idx),
                pl.BlockSpec(sc_blk, _in_idx),
                pl.BlockSpec(sc_blk, _in_idx),
            ],
            out_specs=[
                pl.BlockSpec((1, 1, page_size, head_dim), lambda p_i, h, *_: (p_i, h, 0, 0)),
                pl.BlockSpec((1, 1, page_size, head_dim), lambda p_i, h, *_: (p_i, h, 0, 0)),
                pl.BlockSpec((1, 1, 8, sc_w), lambda p_i, h, *_: (p_i, h, 0, 0)),
                pl.BlockSpec((1, 1, 8, sc_w), lambda p_i, h, *_: (p_i, h, 0, 0)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel", "parallel"), interpret=interpret),
        interpret=pallas_interp,
        name="v3_gather_global_kv_pages",
    )(layer_smem, pids, k_pages, v_pages, k_scales, v_scales)
    if 8 * sc_w == page_size:
        return kp_out, vp_out, ks_8.reshape(n_pages, h_kv, page_size), vs_8.reshape(n_pages, h_kv, page_size)
    return kp_out, vp_out, ks_8[:, :, 0, :], vs_8[:, :, 0, :]


def build_global_prefill_kv_band_v3(
    k_pages: jax.Array | None,   # ([L,] num_pages, H_kv, 1024, 128) int8/int4
    v_pages: jax.Array | None,
    k_scales: jax.Array | None,  # ([L,] num_pages, H_kv, 8, 1024) or (..., 1024) bf16
    v_scales: jax.Array | None,
    block_table: jax.Array | None,  # (max_pages,) int32
    num_far_pages: jax.Array,       # scalar int32
    start_pos: jax.Array,           # scalar int32
    k_chunk: jax.Array,             # (Q, H_kv, 128) bf16
    v_chunk: jax.Array,             # (Q, H_kv, 128) bf16
    *,
    layer_idx: jax.Array | int | None = None,
    q_padded_len: int,
    unrotate_fwht: bool = False,
    v_means_rot: jax.Array | None = None,
    v_is_fwht_rotated: bool = False,
    near_k_ring: jax.Array | None = None,
    near_v_ring: jax.Array | None = None,
    near_k_sc: jax.Array | None = None,
    near_v_sc: jax.Array | None = None,
    near_ring_pos: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Gather up to 2 Near global pages (`[num_far_pages * 1024 .. start_pos)`) + `k_chunk/v_chunk`
    into a right-aligned `(1, H_kv, 2048 + Q_pad, 128)` chronological KV band (`start_pos` at `2048`).
    """
    q_len, h_kv, head_dim = k_chunk.shape
    pad_q = q_padded_len - q_len
    start_i32 = jnp.asarray(start_pos, dtype=jnp.int32)
    nfar_i32 = jnp.asarray(num_far_pages, dtype=jnp.int32)

    if near_k_ring is not None:
        assert (
            near_v_ring is not None
            and near_k_sc is not None
            and near_v_sc is not None
            and near_ring_pos is not None
        )
        kr_3d = near_k_ring[0] if near_k_ring.ndim == 4 else near_k_ring
        vr_3d = near_v_ring[0] if near_v_ring.ndim == 4 else near_v_ring
        ks_2d = near_k_sc[0] if near_k_sc.ndim == 3 else near_k_sc
        vs_2d = near_v_sc[0] if near_v_sc.ndim == 3 else near_v_sc
        rp_1d = near_ring_pos[0] if near_ring_pos.ndim == 2 else near_ring_pos

        far_end = nfar_i32 * 1024
        u = jnp.arange(2048, dtype=jnp.int32)
        expected_pos = start_i32 - 2048 + u
        slot_u = jnp.mod(expected_pos, 2048)
        rp_u = rp_1d[slot_u]
        valid_u = (start_i32 > 0) & (expected_pos >= far_end) & (expected_pos < start_i32) & (rp_u == expected_pos)
        kdq_u = kr_3d[:, slot_u, :].astype(jnp.bfloat16) * ks_2d[:, slot_u, None].astype(jnp.bfloat16)
        vdq_u = vr_3d[:, slot_u, :].astype(jnp.bfloat16) * vs_2d[:, slot_u, None].astype(jnp.bfloat16)
        k_prior = jnp.where(valid_u[None, :, None], kdq_u, jnp.bfloat16(0.0))[None, ...]
        v_prior = jnp.where(valid_u[None, :, None], vdq_u, jnp.bfloat16(0.0))[None, ...]
        pos_prior = jnp.where(valid_u, expected_pos, jnp.int32(-10_000_000))[None, :]
    elif k_pages is None or block_table is None or block_table.shape[0] == 0:
        k_prior = jnp.zeros((1, h_kv, 2048, head_dim), dtype=jnp.bfloat16)
        v_prior = jnp.zeros((1, h_kv, 2048, head_dim), dtype=jnp.bfloat16)
        pos_prior = jnp.full((1, 2048), -10_000_000, dtype=jnp.int32)
    else:
        assert v_pages is not None and k_scales is not None and v_scales is not None
        max_p = block_table.shape[0]
        p0 = block_table[jnp.clip(nfar_i32, 0, max_p - 1)]
        p1 = block_table[jnp.clip(nfar_i32 + 1, 0, max_p - 1)]
        kp_g, vp_g, ks_g, vs_g = gather_global_kv_pages_pallas_v3(
            k_pages, v_pages, k_scales, v_scales, jnp.stack([p0, p1]), layer_idx=layer_idx
        )
        kp_2 = kp_g.transpose(1, 0, 2, 3).reshape(h_kv, 2048, head_dim)
        vp_2 = vp_g.transpose(1, 0, 2, 3).reshape(h_kv, 2048, head_dim)
        ks_2 = ks_g.transpose(1, 0, 2).reshape(h_kv, 2048)
        vs_2 = vs_g.transpose(1, 0, 2).reshape(h_kv, 2048)
        kdq = kp_2 * ks_2[..., None]
        vdq = vp_2 * vs_2[..., None]
        if v_means_rot is not None:
            num_vm_pages = int(v_means_rot.shape[1 if v_means_rot.ndim == 5 else 0])
            pids_vm = jnp.clip(jnp.stack([p0, p1]), 0, max(num_vm_pages - 1, 0))
            if v_means_rot.ndim == 5:
                li_vm = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32)
                vm_2 = v_means_rot[li_vm, pids_vm, :, 0, :]
            else:
                vm_2 = v_means_rot[pids_vm, :, 0, :]
            vm_band = jnp.repeat(vm_2.transpose(1, 0, 2), 1024, axis=1)
            vdq = (vdq.astype(jnp.float32) + vm_band.astype(jnp.float32)).astype(jnp.bfloat16)
        if unrotate_fwht:
            kdq = fwht_rotate_128(kdq)
            vdq = fwht_rotate_128(vdq)
        elif v_is_fwht_rotated:
            vdq = fwht_rotate_128(vdq)

        # Right-align `[far_end .. start_pos)` so `start_pos - 1` sits at index 2047!
        far_end = nfar_i32 * 1024
        n_tail = jnp.clip(start_i32 - far_end, 0, 2048)
        shift = 2048 - n_tail  # in [0, 2048]
        u = jnp.arange(2048, dtype=jnp.int32)
        src_idx = jnp.mod(u - shift, 2048)
        valid_u = (start_i32 > 0) & (u >= shift)
        k_prior = jnp.where(valid_u[None, :, None], kdq[:, src_idx, :], jnp.bfloat16(0.0))[None, ...]
        v_prior = jnp.where(valid_u[None, :, None], vdq[:, src_idx, :], jnp.bfloat16(0.0))[None, ...]
        pos_u = jnp.where(valid_u, start_i32 - 2048 + u, jnp.int32(-10_000_000))
        pos_prior = pos_u[None, :]

    kc_t = k_chunk.transpose(1, 0, 2).astype(jnp.bfloat16)[None, ...]
    vc_t = v_chunk.transpose(1, 0, 2).astype(jnp.bfloat16)[None, ...]
    pos_new = (start_i32 + jnp.arange(q_len, dtype=jnp.int32))[None, :]
    if pad_q > 0:
        kc_t = jnp.pad(kc_t, ((0, 0), (0, 0), (0, pad_q), (0, 0)))
        vc_t = jnp.pad(vc_t, ((0, 0), (0, 0), (0, pad_q), (0, 0)))
        pos_new = jnp.pad(pos_new, ((0, 0), (0, pad_q)), constant_values=-10_000_000)

    k_band = jnp.concatenate([k_prior, kc_t], axis=2)
    v_band = jnp.concatenate([v_prior, vc_t], axis=2)
    pos_band = jnp.concatenate([pos_prior, pos_new], axis=1)
    return k_band, v_band, pos_band


def prefill_flash_band_pallas_v3(
    q: jax.Array,                    # (B, Q, H_q=12, 128) bf16
    r: jax.Array,                    # (B, Q, H_q=12, 16) bf16
    sinks: jax.Array | None,         # (B, Q, H_q=12) bf16/f32 (required when init_m is None)
    rel_bias_w: jax.Array,           # (1024, 16) bf16
    k_band: jax.Array,               # (B, H_kv, (1024 if is_swa else 2048) + Q_pad, 128) bf16
    v_band: jax.Array,               # (B, H_kv, (1024 if is_swa else 2048) + Q_pad, 128) bf16
    pos_band: jax.Array,             # (B, (1024 if is_swa else 2048) + Q_pad) int32
    q0: jax.Array,                   # (B,) int32
    *,
    is_swa: bool,
    sliding_window: int = SLIDING_WINDOW_SIZE,
    init_m: jax.Array | None = None,    # optional (B, H_kv, Q * g_ratio) f32 (natural log)
    init_l: jax.Array | None = None,    # optional (B, H_kv, Q * g_ratio) f32
    init_acc: jax.Array | None = None,  # optional (B, H_kv, Q * g_ratio, 128) f32
    gate: jax.Array | None = None,      # optional (B, Q, H_q * 128) bf16/f32
    n_valid_tokens: jax.Array | int | None = None,  # optional scalar or (B,) int32 valid query count
    interpret: bool = False,
) -> jax.Array:
    """Parallel VMEM Flash-Prefill (`grid=(B, H_kv, Q_padded // 128)`, `temp_bytes == 0`) for SWA & Global."""
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = int(k_band.shape[1])
    g_ratio = h_q // h_kv
    d_rel = int(rel_bias_w.shape[1])
    q_tile = 128
    win_len = 1152  # 1 + 1024 + 127 = 9 * 128 exact TPU lane tiles!
    prior_pad = 1024 if is_swa else 2048

    num_qt = (q_len + q_tile - 1) // q_tile
    q_padded = num_qt * q_tile
    pad_q = q_padded - q_len

    if head_dim != HEAD_DIM or rel_bias_w.shape != (REL_EXTENT, d_rel) or sliding_window != 1024:
        raise ValueError(
            f"Unsupported Flash-Prefill geometry: D={head_dim}, rel_bias={rel_bias_w.shape}, W={sliding_window}"
        )
    if k_band.shape != (bsz, h_kv, prior_pad + q_padded, head_dim):
        raise ValueError(
            f"Expected k_band shape {(bsz, h_kv, prior_pad + q_padded, head_dim)}, got {k_band.shape}"
        )

    scale = float(1.0 / math.sqrt(head_dim))
    scale_log2 = float(scale * LOG2E)
    neg_inf_log2 = float(NEG_INF * LOG2E)
    has_gate = gate is not None

    q_p = jnp.pad(q, ((0, 0), (0, pad_q), (0, 0), (0, 0))) if pad_q > 0 else q
    r_p = jnp.pad(r, ((0, 0), (0, pad_q), (0, 0), (0, 0))) if pad_q > 0 else r
    # Zero-transpose `(B, num_qt, 128, H_q * 128)` bitcast view for Q (`0 B` HBM relayout!)
    grp_cols = g_ratio * head_dim  # 768 = 6 * 128 exact TPU lane multiple!
    use_grouped_win = (g_ratio == 6) and (q_tile == 128)
    q_4d = q_p.astype(jnp.bfloat16).reshape(bsz, num_qt, q_tile, h_q * head_dim)
    r_base = (
        r_p.reshape(bsz, num_qt, q_tile, h_kv, g_ratio, d_rel)
        .transpose(0, 3, 1, 4, 2, 5)
        .astype(jnp.bfloat16)
    )
    if use_grouped_win:
        r_h03 = (
            r_base[:, :, :, 0:4, :, :]
            .reshape(bsz, h_kv, num_qt, 4, 4, 32, d_rel)
            .transpose(0, 1, 2, 4, 3, 5, 6)
            .reshape(bsz, h_kv, num_qt, 4, 128, d_rel)
        )
        r_h45 = (
            r_base[:, :, :, 4:6, :, :]
            .reshape(bsz, h_kv, num_qt, 2, 2, 64, d_rel)
            .transpose(0, 1, 2, 4, 3, 5, 6)
            .reshape(bsz, h_kv, num_qt, 2, 128, d_rel)
        )
        r_6d = jnp.concatenate([r_h03, r_h45], axis=3)
    else:
        r_6d = r_base

    # Pack all `g_ratio` heads' `(128, 1)` seeds into columns `0..g_ratio-1` of a single
    # `(128, 128)` tile (`6x` less HBM traffic than `(6, 128, 128)` 128-way broadcast!).
    pad_g_cols = 128 - g_ratio
    if init_m is not None:
        assert init_l is not None and init_acc is not None
        pad_grp = pad_q * g_ratio
        m_src = jnp.pad(init_m, ((0, 0), (0, 0), (0, pad_grp))) if pad_grp > 0 else init_m
        l_src = (
            jnp.pad(init_l, ((0, 0), (0, 0), (0, pad_grp)), constant_values=1.0)
            if pad_grp > 0
            else init_l
        )
        a_src = (
            jnp.pad(init_acc, ((0, 0), (0, 0), (0, pad_grp), (0, 0)))
            if pad_grp > 0
            else init_acc
        )
        m_raw = m_src.reshape(bsz, h_kv, num_qt, q_tile, g_ratio) * jnp.float32(LOG2E)
        m_5d = jnp.pad(m_raw, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_g_cols))) if pad_g_cols > 0 else m_raw
        l_raw = l_src.reshape(bsz, h_kv, num_qt, q_tile, g_ratio)
        l_5d: jax.Array | None = (
            jnp.pad(l_raw, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_g_cols))) if pad_g_cols > 0 else l_raw
        )
        a_4d: jax.Array | None = (
            a_src.reshape(bsz, h_kv, num_qt, q_tile, grp_cols).transpose(0, 2, 3, 1, 4).reshape(
                bsz, num_qt, q_tile, h_q * head_dim
            )
        )
        has_seed_acc = True
    else:
        assert sinks is not None
        sk_p = jnp.pad(sinks, ((0, 0), (0, pad_q), (0, 0))) if pad_q > 0 else sinks
        sk_raw = (
            sk_p.astype(jnp.float32)
            .reshape(bsz, num_qt, q_tile, h_kv, g_ratio)
            .transpose(0, 3, 1, 2, 4)
            * jnp.float32(LOG2E)
        )
        m_5d = jnp.pad(sk_raw, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_g_cols))) if pad_g_cols > 0 else sk_raw
        l_5d = None
        a_4d = None
        has_seed_acc = False

    if has_gate:
        assert gate is not None
        gt_p = jnp.pad(gate, ((0, 0), (0, pad_q), (0, 0))) if pad_q > 0 else gate
        gt_4d: jax.Array | None = gt_p.astype(jnp.bfloat16).reshape(bsz, num_qt, q_tile, h_q * head_dim)
    else:
        gt_4d = None

    # `P_win` `(16, 1152)`: `[zeros(1), rel_bias_w[1023..0], zeros(127)]^T`
    # Works identically for BOTH SWA (`0 <= dist < 1024`) AND Global (`dist >= 1024` wraps into zeros!).
    rbw_bf16 = rel_bias_w.astype(jnp.bfloat16)
    p_win = jnp.concatenate(
        [
            jnp.zeros((1, d_rel), dtype=jnp.bfloat16),
            rbw_bf16[::-1],
            jnp.zeros((127, d_rel), dtype=jnp.bfloat16),
        ],
        axis=0,
    ).T  # (16, 1152) bf16
    if use_grouped_win:
        p_win_in = jnp.stack(
            [
                p_win,
                jnp.roll(p_win, 32, axis=1),
                jnp.roll(p_win, 64, axis=1),
                jnp.roll(p_win, 96, axis=1),
            ],
            axis=0,
        )  # (4, 16, 1152) bf16
    else:
        p_win_in = p_win

    pos_i32 = pos_band.astype(jnp.int32)
    band_len = int(pos_i32.shape[1])
    # Materialize `(B, 8, band_len)` in VMEM (`<= 128 KiB`) so inner loops issue contiguous
    # `(8, 128)` / `(8, 1152)` vector loads instead of 1,152 scalar SMEM loads per tile.
    pos_3d = jnp.broadcast_to(pos_i32[:, None, :], (bsz, 8, band_len))
    q0_i32 = q0.astype(jnp.int32)
    has_n_valid = n_valid_tokens is not None
    if has_n_valid:
        nv_1d: jax.Array | None = jnp.clip(
            jnp.broadcast_to(jnp.asarray(n_valid_tokens, dtype=jnp.int32).reshape(-1), (bsz,)),
            0,
            q_len,
        )
    else:
        nv_1d = None

    far_dma_len = 512

    def kernel_fn(*all_refs):
        if has_n_valid:
            q0_smem, nv_smem = all_refs[:2]
            rem_refs = all_refs[2:]
        else:
            q0_smem = all_refs[0]
            nv_smem = None
            rem_refs = all_refs[1:]

        q_ref, r_ref, m_seed_ref, p_win_ref, pos_vmem, kb_hbm, vb_hbm = rem_refs[:7]
        tail_refs = rem_refs[7:]

        idx = 0
        if has_seed_acc:
            l_seed_ref = tail_refs[idx]
            a_seed_ref = tail_refs[idx + 1]
            idx += 2
        else:
            l_seed_ref = None
            a_seed_ref = None
        if has_gate:
            gt_ref = tail_refs[idx]
            idx += 1
        else:
            gt_ref = None

        if is_swa:
            out_ref = tail_refs[idx]
            kw_vmem = tail_refs[idx + 1]
            vw_vmem = tail_refs[idx + 2]
            kw_sem = tail_refs[idx + 3]
            vw_sem = tail_refs[idx + 4]
            kf_vmem = vf_vmem = kf_sem = vf_sem = None
        else:
            out_ref = tail_refs[idx]
            kw_vmem = tail_refs[idx + 1]
            vw_vmem = tail_refs[idx + 2]
            kf_vmem = tail_refs[idx + 3]
            vf_vmem = tail_refs[idx + 4]
            kw_sem = tail_refs[idx + 5]
            vw_sem = tail_refs[idx + 6]
            kf_sem = tail_refs[idx + 7]
            vf_sem = tail_refs[idx + 8]

        b = pl.program_id(0)
        h = pl.program_id(1)
        qt = pl.program_id(2)

        def _compute_active_tile() -> None:
            win_off = qt * q_tile if is_swa else (1024 + qt * q_tile)
            # Kick off async DMA of the `1152`-token window immediately!
            pltpu.make_async_copy(
                kb_hbm.at[b, h, pl.ds(win_off, win_len), :], kw_vmem, kw_sem
            ).start()
            pltpu.make_async_copy(
                vb_hbm.at[b, h, pl.ds(win_off, win_len), :], vw_vmem, vw_sem
            ).start()

            q_base = q0_smem[b] + qt * q_tile

            # Extract per-head `(128, 1)` seeds from packed `(128, 128)` seed tile
            m_tile = m_seed_ref[0, 0, 0]
            m_list = [
                m_tile[:, 0:1] if g == 0 else pltpu.roll(m_tile, 128 - g, axis=1)[:, 0:1]
                for g in range(g_ratio)
            ]
            if l_seed_ref is not None:
                l_tile = l_seed_ref[0, 0, 0]
                l_list: list[jax.Array] | None = [
                    l_tile[:, 0:1] if g == 0 else pltpu.roll(l_tile, 128 - g, axis=1)[:, 0:1]
                    for g in range(g_ratio)
                ]
            else:
                l_list = None
            if a_seed_ref is not None:
                a_list: list[jax.Array] | None = [
                    a_seed_ref[0, 0, :, pl.ds(g * head_dim, head_dim)]
                    for g in range(g_ratio)
                ]
            else:
                a_list = None

            if not is_swa:
                # Sweep Far-in-tail `[0 .. 1024 + qt * 128)` in `512`-token (`128 KiB`) async DMAs
                # (`4x` fewer DMAs and `fori_loop` steps) with `256`-key `32`-VREG zero-spill sub-dots!
                assert kf_vmem is not None and vf_vmem is not None and kf_sem is not None and vf_sem is not None
                n_fb512 = (win_off + (far_dma_len - 1)) // far_dma_len
                pltpu.make_async_copy(
                    kb_hbm.at[b, h, pl.ds(0, far_dma_len), :], kf_vmem.at[0], kf_sem.at[0]
                ).start()
                pltpu.make_async_copy(
                    vb_hbm.at[b, h, pl.ds(0, far_dma_len), :], vf_vmem.at[0], vf_sem.at[0]
                ).start()

                q_heads_f = [
                    q_ref[0, 0, :, pl.ds(g * head_dim, head_dim)]
                    for g in range(g_ratio)
                ]
                m_st = jnp.stack(m_list, axis=0)
                l_st = (
                    jnp.stack(l_list, axis=0)
                    if l_list is not None
                    else jnp.ones((g_ratio, q_tile, 1), dtype=jnp.float32)
                )
                a_st = (
                    jnp.stack(a_list, axis=0)
                    if a_list is not None
                    else jnp.zeros((g_ratio, q_tile, head_dim), dtype=jnp.float32)
                )
                k_iota_256 = jax.lax.broadcasted_iota(jnp.int32, (1, 256), 1)

                def _attend_far_256(state, kf_sub, vf_sub, k0):
                    m_c, l_c, a_c = state
                    p_row = pos_vmem[0, :, pl.ds(k0, 256)][0:1, :]
                    val_b = (p_row >= 0) & ((k0 + k_iota_256) < win_off)
                    has_v = jnp.any(val_b)
                    m_out = []
                    l_out = []
                    a_out = []
                    for gi, qg in enumerate(q_heads_f):
                        sc_g = jax.lax.dot_general(
                            qg,
                            kf_sub,
                            dimension_numbers=(((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        lg2 = jnp.where(val_b, sc_g * scale_log2, neg_inf_log2)
                        b_max = jnp.max(lg2, axis=1, keepdims=True)
                        mn = jnp.maximum(m_c[gi], b_max)
                        al = jnp.exp2(m_c[gi] - mn)
                        pr = jnp.where(val_b, jnp.exp2(lg2 - mn), 0.0)
                        ln = l_c[gi] * al + jnp.sum(pr, axis=1, keepdims=True)
                        an = a_c[gi] * al + jax.lax.dot_general(
                            pr.astype(jnp.bfloat16),
                            vf_sub,
                            dimension_numbers=(((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        m_out.append(jnp.where(has_v, mn, m_c[gi]))
                        l_out.append(jnp.where(has_v, ln, l_c[gi]))
                        a_out.append(jnp.where(has_v, an, a_c[gi]))
                    return (jnp.stack(m_out, axis=0), jnp.stack(l_out, axis=0), jnp.stack(a_out, axis=0))

                def _far_tail_body(bi, state):
                    nxt = bi + jnp.int32(1)
                    nslot = nxt & jnp.int32(1)

                    @pl.when(nxt < n_fb512)
                    def _pref():
                        pltpu.make_async_copy(
                            kb_hbm.at[b, h, pl.ds(nxt * far_dma_len, far_dma_len), :],
                            kf_vmem.at[nslot],
                            kf_sem.at[nslot],
                        ).start()
                        pltpu.make_async_copy(
                            vb_hbm.at[b, h, pl.ds(nxt * far_dma_len, far_dma_len), :],
                            vf_vmem.at[nslot],
                            vf_sem.at[nslot],
                        ).start()

                    slot = bi & jnp.int32(1)
                    k_base = bi * far_dma_len
                    pltpu.make_async_copy(
                        kb_hbm.at[b, h, pl.ds(k_base, far_dma_len), :], kf_vmem.at[slot], kf_sem.at[slot]
                    ).wait()
                    pltpu.make_async_copy(
                        vb_hbm.at[b, h, pl.ds(k_base, far_dma_len), :], vf_vmem.at[slot], vf_sem.at[slot]
                    ).wait()

                    state = _attend_far_256(
                        state,
                        kf_vmem.at[slot][pl.ds(0, 256), :],
                        vf_vmem.at[slot][pl.ds(0, 256), :],
                        k_base,
                    )
                    k_sub1 = k_base + jnp.int32(256)
                    state = jax.lax.cond(
                        k_sub1 < win_off,
                        lambda st: _attend_far_256(
                            st,
                            kf_vmem.at[slot][pl.ds(256, 256), :],
                            vf_vmem.at[slot][pl.ds(256, 256), :],
                            k_sub1,
                        ),
                        lambda st: st,
                        state,
                    )
                    return state

                m_st, l_st, a_st = jax.lax.fori_loop(
                    jnp.int32(0), n_fb512, _far_tail_body, (m_st, l_st, a_st)
                )
                m_list = [m_st[g] for g in range(g_ratio)]
                l_list = [l_st[g] for g in range(g_ratio)]
                a_list = [a_st[g] for g in range(g_ratio)]

            # Wait for the `1152`-token Near/SWA + Causal window DMA
            pltpu.make_async_copy(
                kb_hbm.at[b, h, pl.ds(win_off, win_len), :], kw_vmem, kw_sem
            ).wait()
            pltpu.make_async_copy(
                vb_hbm.at[b, h, pl.ds(win_off, win_len), :], vw_vmem, vw_sem
            ).wait()

            # Vectorized `(1, 1152)` key positions from VMEM (`9` VREG loads instead of 1,152 scalar SMEM loads).
            kp_row = pos_vmem[0, :, pl.ds(win_off, win_len)][0:1, :]  # (1, 1152)
            kp_valid = kp_row >= 0
            has_running_state = (l_list is not None) and (a_list is not None)

            if use_grouped_win:
                iota_row = jax.lax.broadcasted_iota(jnp.int32, (q_tile, win_len), 0)
                iota_col1 = jax.lax.broadcasted_iota(jnp.int32, (q_tile, 1), 0)
                r32 = iota_row & jnp.int32(31)
                c32 = iota_col1 & jnp.int32(31)

                # Heads 0..3 packed as 4 heads x 32 consecutive queries = 128 full MXU rows (5 roll bits!)
                for s in range(4):
                    qp_s = q_base + jnp.int32(s * 32) + c32
                    dist_s = qp_s - kp_row
                    val_s = kp_valid & (dist_s >= 0)
                    if is_swa:
                        val_s = val_s & (dist_s < sliding_window)

                    rb_s = jax.lax.dot_general(
                        r_ref[0, 0, 0, s],
                        p_win_ref[s],
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    for bit in (16, 8, 4, 2, 1):
                        rb_s = jnp.where((r32 & bit) != 0, pltpu.roll(rb_s, bit, axis=1), rb_s)

                    q_s = jnp.concatenate(
                        [q_ref[0, 0, pl.ds(s * 32, 32), pl.ds(g * head_dim, head_dim)] for g in range(4)],
                        axis=0,
                    )
                    qk_s = jax.lax.dot_general(
                        q_s,
                        kw_vmem[...],
                        dimension_numbers=(((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    lg2_s = jnp.where(
                        val_s,
                        (qk_s * scale + rb_s) * jnp.float32(LOG2E),
                        neg_inf_log2,
                    )
                    m_prev_s = jnp.concatenate([m_list[g][s * 32 : (s + 1) * 32, :] for g in range(4)], axis=0)
                    w_max = jnp.max(lg2_s, axis=1, keepdims=True)
                    mn = jnp.maximum(m_prev_s, w_max)
                    al = jnp.exp2(m_prev_s - mn)
                    pr = jnp.where(val_s, jnp.exp2(lg2_s - mn), 0.0)
                    pv = jax.lax.dot_general(
                        pr.astype(jnp.bfloat16),
                        vw_vmem[...],
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    if has_running_state:
                        assert l_list is not None and a_list is not None
                        l_prev_s = jnp.concatenate([l_list[g][s * 32 : (s + 1) * 32, :] for g in range(4)], axis=0)
                        a_prev_s = jnp.concatenate([a_list[g][s * 32 : (s + 1) * 32, :] for g in range(4)], axis=0)
                        ln = l_prev_s * al + jnp.sum(pr, axis=1, keepdims=True)
                        out_s = (a_prev_s * al + pv) / jnp.maximum(ln, jnp.float32(1e-12))
                    else:
                        ln = al + jnp.sum(pr, axis=1, keepdims=True)
                        out_s = pv / jnp.maximum(ln, jnp.float32(1e-12))
                    if has_gate:
                        assert gt_ref is not None
                        gt_s = jnp.concatenate(
                            [gt_ref[0, 0, pl.ds(s * 32, 32), pl.ds(g * head_dim, head_dim)] for g in range(4)],
                            axis=0,
                        ).astype(jnp.float32)
                        out_s = out_s.astype(jnp.bfloat16).astype(jnp.float32) * jax.nn.sigmoid(gt_s)
                    out_s_bf16 = out_s.astype(jnp.bfloat16)
                    for g in range(4):
                        out_ref[0, 0, pl.ds(s * 32, 32), pl.ds(g * head_dim, head_dim)] = out_s_bf16[
                            g * 32 : (g + 1) * 32, :
                        ]

                # Heads 4..5 packed as 2 heads x 64 consecutive queries = 128 full MXU rows (6 roll bits!)
                r64 = iota_row & jnp.int32(63)
                c64 = iota_col1 & jnp.int32(63)
                for u in range(2):
                    qp_u = q_base + jnp.int32(u * 64) + c64
                    dist_u = qp_u - kp_row
                    val_u = kp_valid & (dist_u >= 0)
                    if is_swa:
                        val_u = val_u & (dist_u < sliding_window)

                    rb_u = jax.lax.dot_general(
                        r_ref[0, 0, 0, 4 + u],
                        p_win_ref[u * 2],
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    for bit in (32, 16, 8, 4, 2, 1):
                        rb_u = jnp.where((r64 & bit) != 0, pltpu.roll(rb_u, bit, axis=1), rb_u)

                    q_u = jnp.concatenate(
                        [
                            q_ref[0, 0, pl.ds(u * 64, 64), pl.ds((4 + g_off) * head_dim, head_dim)]
                            for g_off in range(2)
                        ],
                        axis=0,
                    )
                    qk_u = jax.lax.dot_general(
                        q_u,
                        kw_vmem[...],
                        dimension_numbers=(((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    lg2_u = jnp.where(
                        val_u,
                        (qk_u * scale + rb_u) * jnp.float32(LOG2E),
                        neg_inf_log2,
                    )
                    m_prev_u = jnp.concatenate(
                        [m_list[4 + g_off][u * 64 : (u + 1) * 64, :] for g_off in range(2)], axis=0
                    )
                    w_max = jnp.max(lg2_u, axis=1, keepdims=True)
                    mn = jnp.maximum(m_prev_u, w_max)
                    al = jnp.exp2(m_prev_u - mn)
                    pr = jnp.where(val_u, jnp.exp2(lg2_u - mn), 0.0)
                    pv = jax.lax.dot_general(
                        pr.astype(jnp.bfloat16),
                        vw_vmem[...],
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    if has_running_state:
                        assert l_list is not None and a_list is not None
                        l_prev_u = jnp.concatenate(
                            [l_list[4 + g_off][u * 64 : (u + 1) * 64, :] for g_off in range(2)], axis=0
                        )
                        a_prev_u = jnp.concatenate(
                            [a_list[4 + g_off][u * 64 : (u + 1) * 64, :] for g_off in range(2)], axis=0
                        )
                        ln = l_prev_u * al + jnp.sum(pr, axis=1, keepdims=True)
                        out_u = (a_prev_u * al + pv) / jnp.maximum(ln, jnp.float32(1e-12))
                    else:
                        ln = al + jnp.sum(pr, axis=1, keepdims=True)
                        out_u = pv / jnp.maximum(ln, jnp.float32(1e-12))
                    if has_gate:
                        assert gt_ref is not None
                        gt_u = jnp.concatenate(
                            [
                                gt_ref[0, 0, pl.ds(u * 64, 64), pl.ds((4 + g_off) * head_dim, head_dim)]
                                for g_off in range(2)
                            ],
                            axis=0,
                        ).astype(jnp.float32)
                        out_u = out_u.astype(jnp.bfloat16).astype(jnp.float32) * jax.nn.sigmoid(gt_u)
                    out_u_bf16 = out_u.astype(jnp.bfloat16)
                    for g_off in range(2):
                        out_ref[0, 0, pl.ds(u * 64, 64), pl.ds((4 + g_off) * head_dim, head_dim)] = out_u_bf16[
                            g_off * 64 : (g_off + 1) * 64, :
                        ]
            else:
                qp_col = q_base + jax.lax.broadcasted_iota(jnp.int32, (q_tile, 1), 0)
                dist_w = qp_col - kp_row
                val_w = kp_valid & (dist_w >= 0)
                if is_swa:
                    val_w = val_w & (dist_w < sliding_window)
                i_128 = jax.lax.broadcasted_iota(jnp.int32, (q_tile, win_len), 0)
                pw_mat = p_win_ref[...]

                for g in range(g_ratio):
                    qg = q_ref[0, 0, :, pl.ds(g * head_dim, head_dim)]
                    rg = r_ref[0, 0, 0, g]

                    rb_g = jax.lax.dot_general(
                        rg,
                        pw_mat,
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    for bit in (64, 32, 16, 8, 4, 2, 1):
                        rb_g = jnp.where((i_128 & bit) != 0, pltpu.roll(rb_g, bit, axis=1), rb_g)

                    qk_g = jax.lax.dot_general(
                        qg,
                        kw_vmem[...],
                        dimension_numbers=(((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    lg2_g = jnp.where(
                        val_w,
                        (qk_g * scale + rb_g) * jnp.float32(LOG2E),
                        neg_inf_log2,
                    )
                    w_max = jnp.max(lg2_g, axis=1, keepdims=True)
                    mn = jnp.maximum(m_list[g], w_max)
                    al = jnp.exp2(m_list[g] - mn)
                    pr = jnp.where(val_w, jnp.exp2(lg2_g - mn), 0.0)
                    pv = jax.lax.dot_general(
                        pr.astype(jnp.bfloat16),
                        vw_vmem[...],
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    if has_running_state:
                        assert l_list is not None and a_list is not None
                        ln = l_list[g] * al + jnp.sum(pr, axis=1, keepdims=True)
                        out_g = (a_list[g] * al + pv) / jnp.maximum(ln, jnp.float32(1e-12))
                    else:
                        ln = al + jnp.sum(pr, axis=1, keepdims=True)
                        out_g = pv / jnp.maximum(ln, jnp.float32(1e-12))
                    if has_gate:
                        assert gt_ref is not None
                        gt_g = gt_ref[0, 0, :, pl.ds(g * head_dim, head_dim)].astype(jnp.float32)
                        out_g = out_g.astype(jnp.bfloat16).astype(jnp.float32) * jax.nn.sigmoid(gt_g)
                    out_ref[0, 0, :, pl.ds(g * head_dim, head_dim)] = out_g.astype(jnp.bfloat16)

        if has_n_valid:
            assert nv_smem is not None
            tile_active = (qt * q_tile) < nv_smem[b]

            @pl.when(tile_active)
            def _run_active():
                _compute_active_tile()

            @pl.when(~tile_active)
            def _zero_inactive():
                z_tile = jnp.zeros((q_tile, head_dim), dtype=jnp.bfloat16)
                for g in range(g_ratio):
                    out_ref[0, 0, :, pl.ds(g * head_dim, head_dim)] = z_tile
        else:
            _compute_active_tile()

    p_win_spec = (
        pl.BlockSpec((4, d_rel, win_len), lambda b, h, qt, *_: (0, 0, 0))
        if use_grouped_win
        else pl.BlockSpec((d_rel, win_len), lambda b, h, qt, *_: (0, 0))
    )
    in_specs: list[Any] = [
        pl.BlockSpec((1, 1, q_tile, grp_cols), lambda b, h, qt, *_: (b, qt, 0, h)),
        pl.BlockSpec((1, 1, 1, g_ratio, q_tile, d_rel), lambda b, h, qt, *_: (b, h, qt, 0, 0, 0)),
        pl.BlockSpec((1, 1, 1, q_tile, 128), lambda b, h, qt, *_: (b, h, qt, 0, 0)),
        p_win_spec,
        pl.BlockSpec((1, 8, band_len), lambda b, h, qt, *_: (b, 0, 0)),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    vmem_args: list[jax.Array] = [q_4d, r_6d, m_5d, p_win_in, pos_3d, k_band, v_band]
    if has_seed_acc:
        assert l_5d is not None and a_4d is not None
        in_specs.append(
            pl.BlockSpec((1, 1, 1, q_tile, 128), lambda b, h, qt, *_: (b, h, qt, 0, 0))
        )
        in_specs.append(
            pl.BlockSpec((1, 1, q_tile, grp_cols), lambda b, h, qt, *_: (b, qt, 0, h))
        )
        vmem_args.extend([l_5d, a_4d])
    if has_gate:
        assert gt_4d is not None
        in_specs.append(
            pl.BlockSpec((1, 1, q_tile, grp_cols), lambda b, h, qt, *_: (b, qt, 0, h))
        )
        vmem_args.append(gt_4d)

    scratch_shapes: list[Any] = [
        pltpu.VMEM((win_len, head_dim), jnp.bfloat16),
        pltpu.VMEM((win_len, head_dim), jnp.bfloat16),
    ]
    if not is_swa:
        scratch_shapes.extend(
            [
                pltpu.VMEM((2, far_dma_len, head_dim), jnp.bfloat16),
                pltpu.VMEM((2, far_dma_len, head_dim), jnp.bfloat16),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ]
        )
    else:
        scratch_shapes.extend([pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA])

    pallas_interp: Any = (
        pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        if (interpret and not _is_tpu_interpret_active())
        else False
    )
    scalar_args: tuple[jax.Array, ...] = (
        (q0_i32, nv_1d) if nv_1d is not None else (q0_i32,)
    )
    out_4d = pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((bsz, num_qt, q_tile, h_q * head_dim), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalar_args),
            grid=(bsz, h_kv, num_qt),
            in_specs=in_specs,
            out_specs=pl.BlockSpec(
                (1, 1, q_tile, grp_cols), lambda b, h, qt, *_: (b, qt, 0, h)
            ),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=_mosaic_cparams(
            ("parallel", "parallel", "parallel"),
            interpret=interpret,
            disable_semaphore_checks=True,
        ),
        interpret=pallas_interp,
        name=f"v3_prefill_flash_{'swa' if is_swa else 'glob'}_qt128",
    )(*scalar_args, *vmem_args)

    # Zero-transpose reshape `(B, num_qt, 128, H_q * D)` -> `(B, Q_padded, H_q, D)[:, :Q]`!
    out_p = out_4d.reshape(bsz, q_padded, h_q, head_dim)
    return out_p[:, :q_len, :, :]
