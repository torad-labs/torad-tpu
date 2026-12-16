# cython: annotation_typing=False
"""Exact math primitives shared by the target forward and the DSpark drafter.

Each function is 1:1 with `torad-llama.cpp/src/models/inkling2.cpp`; the W8A8 helper keeps
FP32 output so softcap/SiLU see the exact accumulator.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from torad_tpu.kernels.attention.common import NEG_INF
from torad_tpu.kernels.moe.w4a8_layout import dynamic_quantize_activations_i8
from torad_tpu.models.inkling2_small.config import RMS_NORM_EPS


def _w8a8_dense_linear_f32(x: jax.Array, w_i8: jax.Array, w_sc: jax.Array) -> jax.Array:
    """W8A8 dense linear returning FP32 output (exact FP32 before softcap/SiLU, half HBM weight reads)."""
    x_i8, x_sc = dynamic_quantize_activations_i8(x)
    acc = jax.lax.dot_general(
        x_i8,
        w_i8,
        dimension_numbers=(((x_i8.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    return acc.astype(jnp.float32) * (x_sc[..., None] * w_sc.astype(jnp.float32))


# ---------------------------------------------------------------------------
# Exact Mathematical Primitives (1:1 with `torad-llama.cpp/src/models/inkling2.cpp`)
# ---------------------------------------------------------------------------
def _rms_norm(x: jax.Array, weight: jax.Array | None = None, eps: float = RMS_NORM_EPS) -> jax.Array:
    xf = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    return y.astype(jnp.bfloat16)


def _l2_clip(x: jax.Array, scale: jax.Array | None, threshold: float, eps: float = 1e-6) -> jax.Array:
    """Exact `llama_model_inkling2::graph::clip` (`inkling2.cpp` L514-527)."""
    y = x.astype(jnp.float32)
    if scale is not None:
        y = y * scale.astype(jnp.float32)
    norm = jnp.sqrt(jnp.sum(y * y, axis=-1, keepdims=True)) + eps
    factor = jnp.minimum(threshold / norm, 1.0)
    return (y * factor).astype(jnp.bfloat16)


def _attn_res_mix(
    blocks_normed: jax.Array,
    n_blocks: jax.Array | int,
    cur: jax.Array,
    query: jax.Array,
) -> jax.Array:
    """Exact Block Attention Residuals `mix` (`inkling2.cpp` L566-576).

    Args:
        blocks_normed: `(8, B, Q, D)` bf16 (pre-RMS-normalized committed block states)
        n_blocks:      scalar int32 in `[0..8]`
        cur:           `(B, Q, D)` bf16
        query:         `(Q_m, D)` f32 (`Q_m = 1` for SWA/FFN/output, `3` for Global)
    Returns:
        `(Q_m, B, Q, D)` bf16
    """
    cur_norm = _rms_norm(cur, None, RMS_NORM_EPS).astype(jnp.float32)  # (B, Q, D)
    # Assemble 9 sources: slots 0..7 = committed blocks, slot 8 = cur_norm
    all_states = jnp.concatenate(
        [blocks_normed.astype(jnp.float32), cur_norm[None, ...]], axis=0
    )  # (9, B, Q, D)
    inv_sqrt_d = 1.0 / math.sqrt(float(cur.shape[-1]))
    scores = jnp.einsum("sbqd,md->msbq", all_states, query.astype(jnp.float32)) * inv_sqrt_d  # (Q_m, 9, B, Q)
    slot_ids = jnp.arange(9, dtype=jnp.int32)
    valid_slots = (slot_ids < n_blocks) | (slot_ids == 8)  # (9,)
    scores = jnp.where(valid_slots[None, :, None, None], scores, NEG_INF)
    weights = jax.nn.softmax(scores, axis=1)  # (Q_m, 9, B, Q)
    mixed = jnp.einsum("msbq,sbqd->mbqd", weights, all_states)
    return mixed.astype(jnp.bfloat16)


def _short_conv_1d(
    x_in: jax.Array,
    past: jax.Array,
    w_static: jax.Array,
    dyn_taps: jax.Array | None = None,
    *,
    return_window: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Exact ShortConv (`inkling2.cpp` L578-624) for batched `(B, Q_len, C)` sequences.

    Args:
        x_in:          `(B, Q_len, C)` bf16
        past:          `(B, 3, C)` bf16 (`[t-3, t-2, t-1]`)
        w_static:      `(C, 4)` f32 (`[:, 0]` multiplies `t-3`, `[:, 3]` multiplies `t`)
        dyn_taps:      optional `(B, Q_len, H_kv, 4)` bf16 (already reversed to `[t-3..t]`)
        return_window: when `False` and `Q_len >= 16` (`Q_len % 8 == 0`), avoids allocating
                       the sublane-unaligned `(B, 3 + Q_len, C)` concatenation in HBM by
                       slicing the 8-row boundary head + 8-sublane-aligned main body directly.
    Returns:
        `(out: (B, Q_len, C) bf16, x_win: (B, 3 + Q_len, C) bf16)` (dummy `(B, 0, C)` when
        `return_window=False`).
        New past after accepting `n_acc` tokens is `x_win[:, n_acc : n_acc + 3, :]`!
    """
    bsz, q_len, chans = x_in.shape
    ws = w_static.astype(jnp.float32)
    if ws.ndim == 2 and ws.shape == (8, chans):
        w0, w1, w2, w3 = ws[0], ws[1], ws[2], ws[3]
    else:
        w0, w1, w2, w3 = ws[:, 0], ws[:, 1], ws[:, 2], ws[:, 3]
    p_bf16 = past.astype(jnp.bfloat16)
    x_bf16 = x_in.astype(jnp.bfloat16)
    if q_len == 1 and dyn_taps is None:
        # Compute directly from `past` slices + `x_in` so critical-path `out` does NOT wait on `concatenate`!
        out = (
            p_bf16[:, 0:1, :].astype(jnp.float32) * w0[None, None, :]
            + p_bf16[:, 1:2, :].astype(jnp.float32) * w1[None, None, :]
            + p_bf16[:, 2:3, :].astype(jnp.float32) * w2[None, None, :]
            + x_bf16.astype(jnp.float32) * w3[None, None, :]
        )
        res = (x_bf16.astype(jnp.float32) + out) * (1.0 / math.sqrt(5.0))
        x_win_1 = jnp.concatenate([p_bf16, x_bf16], axis=1) if return_window else x_bf16[:, :0, :]
        return res.astype(jnp.bfloat16), x_win_1
    x_win = jnp.concatenate([p_bf16, x_bf16], axis=1)  # (B, 3+Q, C)
    xf = x_win.astype(jnp.float32)
    out = (
        xf[:, 0:q_len, :] * w0[None, None, :]
        + xf[:, 1 : q_len + 1, :] * w1[None, None, :]
        + xf[:, 2 : q_len + 2, :] * w2[None, None, :]
        + xf[:, 3 : q_len + 3, :] * w3[None, None, :]
    )
    if dyn_taps is not None:
        h_kv = dyn_taps.shape[2]
        hd = chans // h_kv
        df = dyn_taps.astype(jnp.float32)  # (B, Q, H_kv, 4)
        xf_h = xf.reshape(bsz, 3 + q_len, h_kv, hd)
        out_d = (
            xf_h[:, 0:q_len] * df[:, :, :, 0:1]
            + xf_h[:, 1 : q_len + 1] * df[:, :, :, 1:2]
            + xf_h[:, 2 : q_len + 2] * df[:, :, :, 2:3]
            + xf_h[:, 3 : q_len + 3] * df[:, :, :, 3:4]
        ).reshape(bsz, q_len, chans)
        out = out + out_d
        scale = 1.0 / 3.0  # 1 / sqrt(2 * 4 + 1)
    else:
        scale = 1.0 / math.sqrt(5.0)  # 1 / sqrt(4 + 1)

    res = (x_in.astype(jnp.float32) + out) * scale
    return res.astype(jnp.bfloat16), (x_win if return_window else x_bf16[:, :0, :])


def _rope_neox(x: jax.Array, positions: jax.Array, freq_base: float = 1_000_000.0) -> jax.Array:
    """Standard NeoX split-half RoPE for DSpark (`x: (..., Q, H, D)`, `positions: (..., Q)`)."""
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (freq_base ** (jnp.arange(0, half, dtype=jnp.float32) * (2.0 / d)))
    angles = positions.astype(jnp.float32)[..., None, None] * inv_freq  # (..., Q, 1, half)
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)
    xf = x.astype(jnp.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return jnp.concatenate([y1, y2], axis=-1).astype(jnp.bfloat16)
