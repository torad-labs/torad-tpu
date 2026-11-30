"""Pallas TPU v5p kernel: Fused Decode Attention Prologue (K/V sconv + K/Q/R L2-clip + V RMSNorm).

Fuses the entire Inkling 2 Small per-layer decode attention preparation into ONE Pallas
TPU launch with zero intermediate HBM3 writes:
  - K & V dynamic (or static) Short Convolution (W=4) + rolling 3-tap conv-state shift
  - K L2-clip (`16 * sqrt(2)`) and gamma-free Value RMSNorm (`eps = 1e-6`)
  - Q & R scaled L2-clip (`22.6274`, `8.0`) + log-scaling `tau` on global layers

TPU v5p layout advantages:
  - Tiling `BB = 16` tokens per program gives zero-copy `(BB * H_q, 128) = (192, 128)` and
    `(BB * H_kv, 128) = (32, 128)` bf16 hardware tiles (exact 4096 B alignment, 100% VPU
    lane occupancy across all 16 sublanes).
  - Compact `positions`, `dk`, and `dv` live in SMEM (`PrefetchScalarGridSpec`), eliminating
    1D lane-padding overhead.
  - Emits compact `r_out (B, 12, 16)` straight into `rel_paged_near_decode_pallas` (80x less
    HBM traffic than materializing the `(B, 12, 1280)` sheared relative logit table).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.spec import (
    LOG_SCALING_ALPHA,
    LOG_SCALING_N_FLOOR,
    QK_L2_CLIP_THRESHOLD,
    REL_L2_CLIP_THRESHOLD,
    RMS_NORM_EPS,
)


def _l2_clip_vmem(
    x_f32: jax.Array,           # (rows, cols) f32
    threshold: float,
    eps: float,
    tau_col: jax.Array | None,  # (rows, 1) f32 or None
) -> jax.Array:
    sum_sq = jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True)
    # Use rsqrt on clamped sum_sq to avoid 0 * inf = NaN when sum_sq == 0
    inv_norm = jax.lax.rsqrt(jnp.maximum(sum_sq, jnp.float32(1e-30)))
    norm = jnp.where(sum_sq > jnp.float32(0.0), sum_sq * inv_norm, jnp.float32(0.0))
    factor = jnp.minimum(
        jnp.float32(threshold) / (norm + jnp.float32(eps)),
        jnp.float32(1.0),
    )
    y = x_f32 * factor
    if tau_col is not None:
        y = y.astype(jnp.bfloat16).astype(jnp.float32) * tau_col
    return y.astype(jnp.bfloat16)


def _build_smem_pos_and_tau(
    pos_smem,
    bt,
    *,
    bb: int,
    h_kv: int,
    h_q: int,
    has_tau: bool,
    n_floor: int,
    alpha: float,
):
    base = bt * bb
    pos_list = [pos_smem[base + i] for i in range(bb)]

    # Expand per-token positions to 2D (bb * h_kv, 1) without tpu.reshape
    pos_kv = jnp.concatenate(
        [jnp.broadcast_to(p, (h_kv, 1)) for p in pos_list],
        axis=0,
    )

    tau_q = None
    if has_tau:
        tau_blocks = []
        for p in pos_list:
            ratio = jnp.maximum(
                (p + jnp.int32(1)).astype(jnp.float32) * jnp.float32(1.0 / n_floor),
                jnp.float32(1.0),
            )
            tau_i = jnp.float32(1.0) + jnp.float32(alpha) * jnp.log(ratio)
            tau_blocks.append(jnp.broadcast_to(tau_i, (h_q, 1)))
        tau_q = jnp.concatenate(tau_blocks, axis=0)  # (bb * h_q, 1) f32
    return pos_kv, tau_q


def _sconv_vmem(
    cur_bf16: jax.Array,        # (bb * h_kv, D) bf16
    state_ref,                  # VMEM ref (W - 1, bb * h_kv, D) bf16
    w_ref,                      # VMEM ref (W * h_kv, D) f32
    dyn_smem,                   # SMEM (B_pad, h_kv, W) f32 or None
    pos_kv: jax.Array,          # (bb * h_kv, 1) int32
    bt,
    *,
    bb: int,
    h_kv: int,
    w: int,
    dynamic: bool,
) -> jax.Array:
    scale = jnp.float32((2 * w + 1) ** -0.5 if dynamic else (w + 1) ** -0.5)
    cur_f32 = cur_bf16.astype(jnp.float32)
    w_all = w_ref[...]  # (W * h_kv, D) f32
    base = bt * bb

    acc = jnp.zeros_like(cur_f32)
    for lag in range(w):
        if lag == 0:
            xt = cur_f32
        else:
            valid = pos_kv >= jnp.int32(lag)
            xt = jnp.where(
                valid,
                state_ref[lag - 1, :, :].astype(jnp.float32),
                jnp.float32(0.0),
            )

        # Static tap weights for this lag: (h_kv, D) stacked bb times -> (bb * h_kv, D)
        w_lag_h = w_all[lag * h_kv : (lag + 1) * h_kv, :]  # (h_kv, D) f32
        wt = jnp.concatenate([w_lag_h] * bb, axis=0)
        if dynamic:
            dyn_col = jnp.concatenate(
                [
                    jnp.broadcast_to(dyn_smem[base + i, kh, lag], (1, 1))
                    for i in range(bb)
                    for kh in range(h_kv)
                ],
                axis=0,
            )  # (bb * h_kv, 1) f32
            wt = wt + dyn_col
        acc = acc + xt * wt

    # Round conv output to bf16 once before K-clip / V-norm (upstream _kv_conv_tile)
    return ((acc + cur_f32) * scale).astype(jnp.bfloat16).astype(jnp.float32)


def _attn_prologue_kernel(
    pos_smem,
    dk_smem,
    dv_smem,
    q_ref,              # (bb * h_q, D) bf16
    r_ref,              # (bb * h_q, D_rel) bf16
    k_ref,              # (bb * h_kv, D) bf16
    v_ref,              # (bb * h_kv, D) bf16
    state_k_ref,        # (W - 1, bb * h_kv, D) bf16
    state_v_ref,        # (W - 1, bb * h_kv, D) bf16
    wk_ref,             # (W * h_kv, D) f32
    wv_ref,             # (W * h_kv, D) f32
    q_scale_ref,        # (h_q_pad, D) f32
    r_scale_ref,        # (h_q_pad, D_rel) f32
    q_out_ref,          # (bb * h_q, D) bf16
    r_out_ref,          # (bb * h_q, D_rel) bf16
    k_out_ref,          # (bb * h_kv, D) bf16
    v_out_ref,          # (bb * h_kv, D) bf16
    new_state_k_ref,    # (W - 1, bb * h_kv, D) bf16
    new_state_v_ref,    # (W - 1, bb * h_kv, D) bf16
    *,
    bb: int,
    h_q: int,
    h_kv: int,
    w: int,
    dynamic: bool,
    has_tau: bool,
    qk_clip_threshold: float,
    rel_clip_threshold: float,
    eps: float,
    n_floor: int,
    alpha: float,
):
    bt = pl.program_id(0)
    pos_kv, tau_q = _build_smem_pos_and_tau(
        pos_smem,
        bt,
        bb=bb,
        h_kv=h_kv,
        h_q=h_q,
        has_tau=has_tau,
        n_floor=n_floor,
        alpha=alpha,
    )

    # 1. Q scaled L2-clip (+ optional log-scaling tau)
    qs_1 = q_scale_ref[:h_q, :]
    qs = jnp.concatenate([qs_1] * bb, axis=0)
    q_scaled = q_ref[...].astype(jnp.float32) * qs
    q_out_ref[...] = _l2_clip_vmem(q_scaled, qk_clip_threshold, eps, tau_q)

    # 2. R scaled L2-clip (+ optional log-scaling tau)
    rs_1 = r_scale_ref[:h_q, :]
    rs = jnp.concatenate([rs_1] * bb, axis=0)
    r_scaled = r_ref[...].astype(jnp.float32) * rs
    r_out_ref[...] = _l2_clip_vmem(r_scaled, rel_clip_threshold, eps, tau_q)

    # 3. K dynamic/static sconv -> L2-clip + rolling conv-state shift
    k_cur = k_ref[...]
    k_conv_f32 = _sconv_vmem(
        k_cur,
        state_k_ref,
        wk_ref,
        dk_smem,
        pos_kv,
        bt,
        bb=bb,
        h_kv=h_kv,
        w=w,
        dynamic=dynamic,
    )
    k_out_ref[...] = _l2_clip_vmem(k_conv_f32, qk_clip_threshold, eps, None)
    new_state_k_ref[0, :, :] = k_cur
    for lag in range(1, w - 1):
        new_state_k_ref[lag, :, :] = state_k_ref[lag - 1, :, :]

    # 4. V dynamic/static sconv -> gamma-free Value RMSNorm + rolling conv-state shift
    v_cur = v_ref[...]
    v_conv_f32 = _sconv_vmem(
        v_cur,
        state_v_ref,
        wv_ref,
        dv_smem,
        pos_kv,
        bt,
        bb=bb,
        h_kv=h_kv,
        w=w,
        dynamic=dynamic,
    )
    inv_d = jnp.float32(1.0 / v_conv_f32.shape[-1])
    v_rstd = jax.lax.rsqrt(
        jnp.sum(v_conv_f32 * v_conv_f32, axis=-1, keepdims=True) * inv_d
        + jnp.float32(eps)
    )
    v_out_ref[...] = (v_conv_f32 * v_rstd).astype(jnp.bfloat16)
    new_state_v_ref[0, :, :] = v_cur
    for lag in range(1, w - 1):
        new_state_v_ref[lag, :, :] = state_v_ref[lag - 1, :, :]


def attn_prologue_decode_pallas(
    q_raw: jax.Array,           # (B, H_q, D) bf16
    r_raw: jax.Array,           # (B, H_q, D_rel) bf16
    k_raw: jax.Array,           # (B, H_kv, D) bf16
    v_raw: jax.Array,           # (B, H_kv, D) bf16
    conv_state_k: jax.Array,    # (W - 1, B, H_kv, D) bf16
    conv_state_v: jax.Array,    # (W - 1, B, H_kv, D) bf16
    wk: jax.Array,              # (W, H_kv, D) bf16/f32
    wv: jax.Array,              # (W, H_kv, D) bf16/f32
    dk: jax.Array | None,       # (B, H_kv, W) bf16/f32 or None (static sconv)
    dv: jax.Array | None,       # (B, H_kv, W) bf16/f32 or None (static sconv)
    q_scale: jax.Array,         # (H_q, D) bf16/f32
    r_scale: jax.Array,         # (H_q, D_rel) bf16/f32
    positions: jax.Array,       # (B,) int32
    *,
    has_tau: bool = False,
    qk_clip_threshold: float = QK_L2_CLIP_THRESHOLD,
    rel_clip_threshold: float = REL_L2_CLIP_THRESHOLD,
    eps: float = RMS_NORM_EPS,
    n_floor: int = LOG_SCALING_N_FLOOR,
    alpha: float = LOG_SCALING_ALPHA,
    bb: int = 16,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Launch fused Pallas TPU v5p decode Attention Prologue kernel."""
    b_orig, h_q, d = q_raw.shape
    _, h_kv, d_kv = k_raw.shape
    d_rel = r_raw.shape[-1]
    w = wk.shape[0]
    if d != d_kv or d % 128 != 0:
        raise ValueError(f"Expected matching head_dim multiple of 128, got {d} vs {d_kv}")
    if conv_state_k.shape != (w - 1, b_orig, h_kv, d):
        raise ValueError(f"conv_state_k shape {conv_state_k.shape} != {(w - 1, b_orig, h_kv, d)}")
    if bb % 16 != 0:
        raise ValueError(f"bb={bb} must be a multiple of 16 for bf16 TPU tile alignment")
    dynamic = (dk is not None) and (dv is not None)
    if (dk is None) != (dv is None):
        raise ValueError("dk and dv must both be provided or both be None")

    # Pad batch dim to multiple of bb for exact (16, 128) bf16 hardware tile alignment
    pad_b = (bb - (b_orig % bb)) % bb
    b_pad = b_orig + pad_b
    if pad_b:
        q_raw = jnp.pad(q_raw, ((0, pad_b), (0, 0), (0, 0)))
        r_raw = jnp.pad(r_raw, ((0, pad_b), (0, 0), (0, 0)))
        k_raw = jnp.pad(k_raw, ((0, pad_b), (0, 0), (0, 0)))
        v_raw = jnp.pad(v_raw, ((0, pad_b), (0, 0), (0, 0)))
        conv_state_k = jnp.pad(conv_state_k, ((0, 0), (0, pad_b), (0, 0), (0, 0)))
        conv_state_v = jnp.pad(conv_state_v, ((0, 0), (0, pad_b), (0, 0), (0, 0)))
        positions = jnp.pad(positions, ((0, pad_b),))
        if dynamic:
            dk = jnp.pad(dk, ((0, pad_b), (0, 0), (0, 0)))
            dv = jnp.pad(dv, ((0, pad_b), (0, 0), (0, 0)))

    # Zero-copy views to 2D/3D hardware-aligned blocks
    q_2d = q_raw.reshape(b_pad * h_q, d)
    r_2d = r_raw.reshape(b_pad * h_q, d_rel)
    k_2d = k_raw.reshape(b_pad * h_kv, d)
    v_2d = v_raw.reshape(b_pad * h_kv, d)
    sk_3d = conv_state_k.reshape(w - 1, b_pad * h_kv, d)
    sv_3d = conv_state_v.reshape(w - 1, b_pad * h_kv, d)

    # Small per-layer weight tensors promoted to f32 and padded to 8-row multiple
    wk_rows = w * h_kv
    wk_pad = (8 - (wk_rows % 8)) % 8
    wk_2d = wk.astype(jnp.float32).reshape(wk_rows, d)
    wv_2d = wv.astype(jnp.float32).reshape(wk_rows, d)
    if wk_pad:
        wk_2d = jnp.pad(wk_2d, ((0, wk_pad), (0, 0)))
        wv_2d = jnp.pad(wv_2d, ((0, wk_pad), (0, 0)))

    h_q_pad = ((h_q + 7) // 8) * 8
    qs_pad = q_scale.astype(jnp.float32)
    rs_pad = r_scale.astype(jnp.float32)
    if h_q_pad > h_q:
        qs_pad = jnp.pad(qs_pad, ((0, h_q_pad - h_q), (0, 0)))
        rs_pad = jnp.pad(rs_pad, ((0, h_q_pad - h_q), (0, 0)))

    dk_f32 = (
        dk.astype(jnp.float32)
        if dynamic
        else jnp.zeros((b_pad, h_kv, w), dtype=jnp.float32)
    )
    dv_f32 = (
        dv.astype(jnp.float32)
        if dynamic
        else jnp.zeros((b_pad, h_kv, w), dtype=jnp.float32)
    )

    num_b_tiles = b_pad // bb

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(num_b_tiles,),
        in_specs=[
            pl.BlockSpec((bb * h_q, d), lambda bt, *_: (bt, 0)),
            pl.BlockSpec((bb * h_q, d_rel), lambda bt, *_: (bt, 0)),
            pl.BlockSpec((bb * h_kv, d), lambda bt, *_: (bt, 0)),
            pl.BlockSpec((bb * h_kv, d), lambda bt, *_: (bt, 0)),
            pl.BlockSpec((w - 1, bb * h_kv, d), lambda bt, *_: (0, bt, 0)),
            pl.BlockSpec((w - 1, bb * h_kv, d), lambda bt, *_: (0, bt, 0)),
            pl.BlockSpec((wk_2d.shape[0], d), lambda bt, *_: (0, 0)),
            pl.BlockSpec((wv_2d.shape[0], d), lambda bt, *_: (0, 0)),
            pl.BlockSpec((h_q_pad, d), lambda bt, *_: (0, 0)),
            pl.BlockSpec((h_q_pad, d_rel), lambda bt, *_: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bb * h_q, d), lambda bt, *_: (bt, 0)),
            pl.BlockSpec((bb * h_q, d_rel), lambda bt, *_: (bt, 0)),
            pl.BlockSpec((bb * h_kv, d), lambda bt, *_: (bt, 0)),
            pl.BlockSpec((bb * h_kv, d), lambda bt, *_: (bt, 0)),
            pl.BlockSpec((w - 1, bb * h_kv, d), lambda bt, *_: (0, bt, 0)),
            pl.BlockSpec((w - 1, bb * h_kv, d), lambda bt, *_: (0, bt, 0)),
        ],
    )

    kernel_fn = functools.partial(
        _attn_prologue_kernel,
        bb=bb,
        h_q=h_q,
        h_kv=h_kv,
        w=w,
        dynamic=dynamic,
        has_tau=has_tau,
        qk_clip_threshold=qk_clip_threshold,
        rel_clip_threshold=rel_clip_threshold,
        eps=eps,
        n_floor=n_floor,
        alpha=alpha,
    )

    q_o, r_o, k_o, v_o, nsk, nsv = pl.pallas_call(
        kernel_fn,
        out_shape=[
            jax.ShapeDtypeStruct((b_pad * h_q, d), jnp.bfloat16),
            jax.ShapeDtypeStruct((b_pad * h_q, d_rel), jnp.bfloat16),
            jax.ShapeDtypeStruct((b_pad * h_kv, d), jnp.bfloat16),
            jax.ShapeDtypeStruct((b_pad * h_kv, d), jnp.bfloat16),
            jax.ShapeDtypeStruct((w - 1, b_pad * h_kv, d), jnp.bfloat16),
            jax.ShapeDtypeStruct((w - 1, b_pad * h_kv, d), jnp.bfloat16),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
        ),
        name="inkling2_v5p_attn_prologue_decode",
    )(
        positions.astype(jnp.int32),
        dk_f32,
        dv_f32,
        q_2d,
        r_2d,
        k_2d,
        v_2d,
        sk_3d,
        sv_3d,
        wk_2d,
        wv_2d,
        qs_pad,
        rs_pad,
    )

    q_out = q_o.reshape(b_pad, h_q, d)[:b_orig]
    r_out = r_o.reshape(b_pad, h_q, d_rel)[:b_orig]
    k_out = k_o.reshape(b_pad, h_kv, d)[:b_orig]
    v_out = v_o.reshape(b_pad, h_kv, d)[:b_orig]
    new_sk = nsk.reshape(w - 1, b_pad, h_kv, d)[:, :b_orig]
    new_sv = nsv.reshape(w - 1, b_pad, h_kv, d)[:, :b_orig]
    return q_out, r_out, k_out, v_out, new_sk, new_sv
