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

from models.inkling2_small.spec import HEAD_DIM, REL_EXTENT, SLIDING_WINDOW_SIZE

LOG2E: float = 1.4426950408889634
NEG_INF: float = -1e30

__all__ = [
    "build_global_prefill_kv_band_v3",
    "build_swa_prefill_kv_band_v3",
    "gather_global_kv_pages_pallas_v3",
    "prefill_flash_band_pallas_v3",
    "swa_ring_verify_flash_pallas_v3",
]


def _is_tpu_backend() -> bool:
    try:
        return jax.default_backend() == "tpu"
    except Exception:
        return False


def _is_tpu_interpret_active() -> bool:
    getter = getattr(pltpu, "get_tpu_interpret_mode_state", None)
    if callable(getter):
        try:
            return getter() is not None
        except Exception:
            pass
    try:
        from jax._src import config as jax_config

        if jax_config.pallas_tpu_interpret_mode_context_manager.value is not None:
            return True
    except Exception:
        pass
    state = getattr(pltpu, "_INTERPRET_MODE_STATE", None)
    if state is not None:
        return getattr(state, "params", None) is not None
    return False


def _mosaic_cparams(
    dimension_semantics: tuple[str, ...],
    *,
    interpret: bool = False,
) -> pltpu.CompilerParams:
    is_interp = bool(interpret) or _is_tpu_interpret_active()
    try:
        return pltpu.CompilerParams(
            dimension_semantics=dimension_semantics,
            disable_bounds_checks=(not is_interp),
        )
    except TypeError:
        return pltpu.CompilerParams(dimension_semantics=dimension_semantics)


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

    if q_len not in (1, 8):
        raise ValueError(f"swa_ring_verify_flash_pallas_v3 expects q_len in (1, 8), got {q_len}")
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

    if q_len == 8:
        # Pack (B, 8, H_kv, g_ratio, D) -> (B, H_kv, g_ratio * 8, D) (`row = g * 8 + i`, 48 rows when g=6!)
        q_rows_raw = g_ratio * 8
        q_rows = ((q_rows_raw + 7) // 8) * 8
        pad_g = (q_rows // 8) - g_ratio
        g_pad = g_ratio + pad_g

        q_4d = q.reshape(bsz, 8, h_kv, g_ratio, head_dim).transpose(0, 2, 3, 1, 4).astype(jnp.bfloat16)
        r_4d = r.reshape(bsz, 8, h_kv, g_ratio, d_rel).transpose(0, 2, 3, 1, 4).astype(jnp.bfloat16)
        sk_4d = sinks.astype(jnp.float32).reshape(bsz, 8, h_kv, g_ratio).transpose(0, 2, 3, 1)
        if pad_g > 0:
            q_4d = jnp.pad(q_4d, ((0, 0), (0, 0), (0, pad_g), (0, 0), (0, 0)))
            r_4d = jnp.pad(r_4d, ((0, 0), (0, 0), (0, pad_g), (0, 0), (0, 0)))
            sk_4d = jnp.pad(sk_4d, ((0, 0), (0, 0), (0, pad_g), (0, 0)))

        q_in = q_4d.reshape(bsz, h_kv, q_rows, head_dim)
        r_in = r_4d.reshape(bsz, h_kv, q_rows, d_rel)
        sk_128 = jnp.broadcast_to(sk_4d.reshape(bsz, h_kv, q_rows, 1), (bsz, h_kv, q_rows, 128))

        if has_gate:
            assert gate is not None
            gt_4d = (
                gate.reshape(bsz, 8, h_kv, g_ratio, head_dim)
                .transpose(0, 2, 3, 1, 4)
                .astype(jnp.bfloat16)
            )
            if pad_g > 0:
                gt_4d = jnp.pad(gt_4d, ((0, 0), (0, 0), (0, pad_g), (0, 0), (0, 0)))
            gt_in: jax.Array | None = gt_4d.reshape(bsz, h_kv, q_rows, head_dim)
        else:
            gt_in = None

        # Exact per-offset `(B, 8, W) bf16` ring validity (`12x` smaller than `(B, 48, W) f32`!)
        dist_8 = q_positions[:, :, None] - ring_pos[:, None, :]  # (B, 8, W)
        valid_8_bf16 = (
            (ring_pos[:, None, :] >= 0)
            & (ring_pos[:, None, :] < q_positions[:, :, None])
            & (dist_8 >= 0)
            & (dist_8 < sliding_window)
        ).astype(jnp.bfloat16)

        # Broadcast scales to 8 sublanes for native 8 x 1024 BlockSpec
        ks_8 = jnp.broadcast_to(k_ring_sc[:, :, None, :].astype(jnp.bfloat16), (bsz, h_kv, 8, w_len))
        vs_8 = jnp.broadcast_to(v_ring_sc[:, :, None, :].astype(jnp.bfloat16), (bsz, h_kv, 8, w_len))

        # Pass k_new / v_new natively as `(B, H_kv, 8, 128) bf16` (`16x` less HBM than 128-row pad; pad in VMEM!)
        kn_8 = k_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
        vn_8 = v_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)

        # `P_self`: col 0 = rel_bias_w[0]; cols 127..121 = rel_bias_w[1..7]; cols 1..120 = 0.0
        p_self = jnp.concatenate(
            [
                rbw_bf16[0:1],
                jnp.zeros((120, d_rel), dtype=jnp.bfloat16),
                rbw_bf16[1:8][::-1],
            ],
            axis=0,
        ).T  # (16, 128) bf16

        qp0_smem = jnp.mod(q_positions[:, 0].astype(jnp.int32), w_len)  # (B,) non-negative shift in [0, W)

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
            acc_base = jax.lax.dot_general(
                (p_r * vs_row).astype(jnp.bfloat16),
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
        return out_5d.transpose(0, 3, 1, 2, 4).reshape(bsz, 8, h_q, head_dim)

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
        vs_row = vs_ref[0, 0, 0:1, :].astype(jnp.float32)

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
    eff_pallas = (
        (bool(use_pallas) if use_pallas is not None else _is_tpu_backend())
        or interpret
    ) and has_8row_scales and (page_size % 64 == 0) and (head_dim % 128 == 0) and (
        k_pages.dtype in (jnp.int8, jnp.int4, jnp.bfloat16)
    )

    if not eff_pallas:
        if is_5d:
            li = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32)
            kp = k_pages[li, pids].astype(jnp.bfloat16)
            vp = v_pages[li, pids].astype(jnp.bfloat16)
            if k_scales.ndim == 5:
                ks = k_scales[li, pids, :, 0, :].astype(jnp.bfloat16)
                vs = v_scales[li, pids, :, 0, :].astype(jnp.bfloat16)
            else:
                ks = k_scales[li, pids].astype(jnp.bfloat16)
                vs = v_scales[li, pids].astype(jnp.bfloat16)
        else:
            kp = k_pages[pids].astype(jnp.bfloat16)
            vp = v_pages[pids].astype(jnp.bfloat16)
            if k_scales.ndim == 4:
                ks = k_scales[pids, :, 0, :].astype(jnp.bfloat16)
                vs = v_scales[pids, :, 0, :].astype(jnp.bfloat16)
            else:
                ks = k_scales[pids].astype(jnp.bfloat16)
                vs = v_scales[pids].astype(jnp.bfloat16)
        return kp, vp, ks, vs

    layer_smem = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)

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
    sc_blk = (1, 1, 1, 8, page_size) if is_5d else (1, 1, 8, page_size)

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
            jax.ShapeDtypeStruct((n_pages, h_kv, 8, page_size), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_pages, h_kv, 8, page_size), jnp.bfloat16),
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
                pl.BlockSpec((1, 1, 8, page_size), lambda p_i, h, *_: (p_i, h, 0, 0)),
                pl.BlockSpec((1, 1, 8, page_size), lambda p_i, h, *_: (p_i, h, 0, 0)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel", "parallel"), interpret=interpret),
        interpret=pallas_interp,
        name="v3_gather_global_kv_pages",
    )(layer_smem, pids, k_pages, v_pages, k_scales, v_scales)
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
        if unrotate_fwht:
            from models.inkling2_small.kernels.fwht_kv import fwht_rotate_128

            kdq = fwht_rotate_128(kdq)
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
    q_4d = q_p.astype(jnp.bfloat16).reshape(bsz, num_qt, q_tile, h_q * head_dim)
    r_6d = (
        r_p.reshape(bsz, num_qt, q_tile, h_kv, g_ratio, d_rel)
        .transpose(0, 3, 1, 4, 2, 5)
        .astype(jnp.bfloat16)
    )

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
        m_6d = jnp.broadcast_to(
            m_src.reshape(bsz, h_kv, num_qt, q_tile, g_ratio).transpose(0, 1, 2, 4, 3)[..., None]
            * jnp.float32(LOG2E),
            (bsz, h_kv, num_qt, g_ratio, q_tile, 128),
        )
        l_6d: jax.Array | None = jnp.broadcast_to(
            l_src.reshape(bsz, h_kv, num_qt, q_tile, g_ratio).transpose(0, 1, 2, 4, 3)[..., None],
            (bsz, h_kv, num_qt, g_ratio, q_tile, 128),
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
        sk_5d = (
            sk_p.astype(jnp.float32)
            .reshape(bsz, num_qt, q_tile, h_kv, g_ratio)
            .transpose(0, 3, 1, 4, 2)
        )
        m_6d = jnp.broadcast_to(
            sk_5d[..., None] * jnp.float32(LOG2E),
            (bsz, h_kv, num_qt, g_ratio, q_tile, 128),
        )
        # Skip `12.6 MiB` HBM `ones` allocation when `init_l` is unseeded (`1.0` created in VMEM!)
        l_6d = None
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

    pos_i32 = pos_band.astype(jnp.int32)
    q0_i32 = q0.astype(jnp.int32)

    def kernel_fn(
        pos_smem,
        q0_smem,
        q_ref,
        r_ref,
        m_seed_ref,
        p_win_ref,
        kb_hbm,
        vb_hbm,
        *tail_refs,
    ):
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

        win_off = qt * q_tile if is_swa else (1024 + qt * q_tile)
        # Kick off async DMA of the `1152`-token window immediately!
        pltpu.make_async_copy(
            kb_hbm.at[b, h, pl.ds(win_off, win_len), :], kw_vmem, kw_sem
        ).start()
        pltpu.make_async_copy(
            vb_hbm.at[b, h, pl.ds(win_off, win_len), :], vw_vmem, vw_sem
        ).start()

        q_base = q0_smem[b] + qt * q_tile
        qp_col = q_base + jax.lax.broadcasted_iota(jnp.int32, (q_tile, 1), 0)  # (128, 1)

        # Load per-head seeds into VMEM registers / tuples (`g = 0 .. g_ratio - 1`)
        m_list = [m_seed_ref[0, 0, 0, g, :, 0:1] for g in range(g_ratio)]
        l_list = [
            (
                l_seed_ref[0, 0, 0, g, :, 0:1]
                if l_seed_ref is not None
                else jnp.ones((q_tile, 1), dtype=jnp.float32)
            )
            for g in range(g_ratio)
        ]
        a_list = [
            (
                a_seed_ref[0, 0, :, pl.ds(g * head_dim, head_dim)]
                if a_seed_ref is not None
                else jnp.zeros((q_tile, head_dim), dtype=jnp.float32)
            )
            for g in range(g_ratio)
        ]

        if not is_swa:
            # Sweep Far-in-tail `[0 .. 1024 + qt * 128)` (`8 + qt` blocks of `128` tokens, all `dist >= 1025`, 0 rel-bias!)
            assert kf_vmem is not None and vf_vmem is not None and kf_sem is not None and vf_sem is not None
            n_fb = 8 + qt
            pltpu.make_async_copy(kb_hbm.at[b, h, pl.ds(0, 128), :], kf_vmem.at[0], kf_sem.at[0]).start()
            pltpu.make_async_copy(vb_hbm.at[b, h, pl.ds(0, 128), :], vf_vmem.at[0], vf_sem.at[0]).start()

            m_st = jnp.stack(m_list, axis=0)  # (g_ratio, 128, 1)
            l_st = jnp.stack(l_list, axis=0)
            a_st = jnp.stack(a_list, axis=0)  # (g_ratio, 128, 128)

            def _far_tail_body(bi, state):
                m_c, l_c, a_c = state
                nxt = bi + 1
                nslot = nxt & 1

                @pl.when(nxt < n_fb)
                def _pref():
                    pltpu.make_async_copy(
                        kb_hbm.at[b, h, pl.ds(nxt * 128, 128), :], kf_vmem.at[nslot], kf_sem.at[nslot]
                    ).start()
                    pltpu.make_async_copy(
                        vb_hbm.at[b, h, pl.ds(nxt * 128, 128), :], vf_vmem.at[nslot], vf_sem.at[nslot]
                    ).start()

                slot = bi & 1
                pltpu.make_async_copy(
                    kb_hbm.at[b, h, pl.ds(bi * 128, 128), :], kf_vmem.at[slot], kf_sem.at[slot]
                ).wait()
                pltpu.make_async_copy(
                    vb_hbm.at[b, h, pl.ds(bi * 128, 128), :], vf_vmem.at[slot], vf_sem.at[slot]
                ).wait()

                kf_b = kf_vmem[slot]  # (128, 128) bf16
                vf_b = vf_vmem[slot]  # (128, 128) bf16
                p_row = jnp.stack(
                    [pos_smem[b, bi * 128 + c] for c in range(128)], axis=0
                )[None, :]  # (1, 128)
                val_b = p_row >= 0
                has_v = jnp.any(val_b)

                m_out = []
                l_out = []
                a_out = []
                for g in range(g_ratio):
                    qg = q_ref[0, 0, :, pl.ds(g * head_dim, head_dim)]
                    sc_g = jax.lax.dot_general(
                        qg,
                        kf_b,
                        dimension_numbers=(((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    lg2 = jnp.where(val_b, sc_g * scale_log2, neg_inf_log2)
                    b_max = jnp.max(lg2, axis=1, keepdims=True)
                    mn = jnp.maximum(m_c[g], b_max)
                    al = jnp.exp2(m_c[g] - mn)
                    pr = jnp.where(val_b, jnp.exp2(lg2 - mn), 0.0)
                    ln = l_c[g] * al + jnp.sum(pr, axis=1, keepdims=True)
                    an = a_c[g] * al + jax.lax.dot_general(
                        pr.astype(jnp.bfloat16),
                        vf_b,
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    m_out.append(jnp.where(has_v, mn, m_c[g]))
                    l_out.append(jnp.where(has_v, ln, l_c[g]))
                    a_out.append(jnp.where(has_v, an, a_c[g]))
                return (jnp.stack(m_out, axis=0), jnp.stack(l_out, axis=0), jnp.stack(a_out, axis=0))

            m_st, l_st, a_st = jax.lax.fori_loop(
                jnp.int32(0), n_fb, _far_tail_body, (m_st, l_st, a_st)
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

        kw_b = kw_vmem[...]  # (1152, 128) bf16
        vw_b = vw_vmem[...]  # (1152, 128) bf16
        pw_mat = p_win_ref[...]  # (16, 1152) bf16

        # Build `(1, 1152)` key positions from SMEM & `(128, 1152)` validity mask once across all 6 heads!
        kp_row = jnp.stack(
            [pos_smem[b, win_off + c] for c in range(win_len)], axis=0
        )[None, :]  # (1, 1152)
        dist_w = qp_col - kp_row  # (128, 1152)
        val_w = (kp_row >= 0) & (dist_w >= 0)
        if is_swa:
            val_w = val_w & (dist_w < sliding_window)

        i_128 = jax.lax.broadcasted_iota(jnp.int32, (q_tile, win_len), 0)

        for g in range(g_ratio):
            qg = q_ref[0, 0, :, pl.ds(g * head_dim, head_dim)]  # (128, 128) bf16
            rg = r_ref[0, 0, 0, g]  # (128, 16) bf16

            # Exact bounded `[0, 1024)` relative bias via 1 MXU dot + 7 static rolls!
            rb_g = jax.lax.dot_general(
                rg,
                pw_mat,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # (128, 1152)
            for bit in (64, 32, 16, 8, 4, 2, 1):
                rb_g = jnp.where((i_128 & bit) != 0, pltpu.roll(rb_g, bit, axis=1), rb_g)

            qk_g = jax.lax.dot_general(
                qg,
                kw_b,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # (128, 1152)
            lg2_g = jnp.where(
                val_w,
                (qk_g * scale + rb_g) * jnp.float32(LOG2E),
                neg_inf_log2,
            )
            w_max = jnp.max(lg2_g, axis=1, keepdims=True)
            mn = jnp.maximum(m_list[g], w_max)
            al = jnp.exp2(m_list[g] - mn)
            pr = jnp.where(val_w, jnp.exp2(lg2_g - mn), 0.0)
            ln = l_list[g] * al + jnp.sum(pr, axis=1, keepdims=True)
            pv = jax.lax.dot_general(
                pr.astype(jnp.bfloat16),
                vw_b,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            out_g = (a_list[g] * al + pv) / jnp.maximum(ln, jnp.float32(1e-12))
            if has_gate:
                assert gt_ref is not None
                gt_g = gt_ref[0, 0, :, pl.ds(g * head_dim, head_dim)].astype(jnp.float32)
                out_g = out_g.astype(jnp.bfloat16).astype(jnp.float32) * jax.nn.sigmoid(gt_g)
            out_ref[0, 0, :, pl.ds(g * head_dim, head_dim)] = out_g.astype(jnp.bfloat16)

    in_specs: list[Any] = [
        pl.BlockSpec((1, 1, q_tile, grp_cols), lambda b, h, qt, *_: (b, qt, 0, h)),
        pl.BlockSpec((1, 1, 1, g_ratio, q_tile, d_rel), lambda b, h, qt, *_: (b, h, qt, 0, 0, 0)),
        pl.BlockSpec((1, 1, 1, g_ratio, q_tile, 128), lambda b, h, qt, *_: (b, h, qt, 0, 0, 0)),
        pl.BlockSpec((d_rel, win_len), lambda b, h, qt, *_: (0, 0)),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    vmem_args: list[jax.Array] = [q_4d, r_6d, m_6d, p_win, k_band, v_band]
    if has_seed_acc:
        assert l_6d is not None and a_4d is not None
        in_specs.append(
            pl.BlockSpec((1, 1, 1, g_ratio, q_tile, 128), lambda b, h, qt, *_: (b, h, qt, 0, 0, 0))
        )
        in_specs.append(
            pl.BlockSpec((1, 1, q_tile, grp_cols), lambda b, h, qt, *_: (b, qt, 0, h))
        )
        vmem_args.extend([l_6d, a_4d])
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
                pltpu.VMEM((2, 128, head_dim), jnp.bfloat16),
                pltpu.VMEM((2, 128, head_dim), jnp.bfloat16),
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
    out_4d = pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((bsz, num_qt, q_tile, h_q * head_dim), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(bsz, h_kv, num_qt),
            in_specs=in_specs,
            out_specs=pl.BlockSpec(
                (1, 1, q_tile, grp_cols), lambda b, h, qt, *_: (b, qt, 0, h)
            ),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=_mosaic_cparams(("parallel", "parallel", "parallel"), interpret=interpret),
        interpret=pallas_interp,
        name=f"v3_prefill_flash_{'swa' if is_swa else 'glob'}_qt128",
    )(pos_i32, q0_i32, *vmem_args)

    # Zero-transpose reshape `(B, num_qt, 128, H_q * D)` -> `(B, Q_padded, H_q, D)[:, :Q]`!
    out_p = out_4d.reshape(bsz, q_padded, h_q, head_dim)
    return out_p[:, :q_len, :, :]
