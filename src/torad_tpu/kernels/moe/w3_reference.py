# cython: annotation_typing=False
"""Pure-XLA reference for the W3A8 Hadamard cold bank (`w3a8_moe_tp4_ref`).

Numerical ground truth and CPU / non-Pallas fallback shared by the mixed dispatcher and the
bit-plane kernels. Depends only on the W3 layout contract and the W4A8 activation helpers.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torad_tpu.kernels.moe.w3_layout import (
    W3_GROUP_SIZE,
    W3A8TP4ColdExpertWeights,
    block_fwht_64_last,
    unpack_w3_bitplane_i8,
)
from torad_tpu.kernels.moe.w4a8_layout import dynamic_quantize_activations_i8
from torad_tpu.kernels.moe.w4a8_reference import situ_activation
from torad_tpu.models.inkling2_small.config import (
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
)

__all__ = ["w3a8_moe_tp4_ref"]


def _unpack_tp4_gu_cols_ref(gu_out: jax.Array, i_loc: int) -> tuple[jax.Array, jax.Array]:
    """Invert `pack_tp4_gu_weights_jax` column packing on `(..., 2 * I_loc)`."""
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    if tail_cols == 0:
        return gu_out[..., :i_loc], gu_out[..., i_loc:]
    g_main = gu_out[..., :main_cols]
    u_main = gu_out[..., main_cols : 2 * main_cols]
    g_tail = gu_out[..., 2 * main_cols : 2 * main_cols + tail_cols]
    u_tail = gu_out[..., 2 * main_cols + tail_cols :]
    return jnp.concatenate([g_main, g_tail], axis=-1), jnp.concatenate([u_main, u_tail], axis=-1)


def w3a8_moe_tp4_ref(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    weights: W3A8TP4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    axis_name: str | None = None,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Exact pure-JAX reference for `W3A8` Block-64 Hadamard TP=4 cold-expert bank."""
    is_4d = weights.w_gu_u8.ndim == 4
    if is_4d:
        li = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32)
        w_gu_u8 = weights.w_gu_u8[li]
        w_gu_sc = weights.w_gu_sc[li]
        w_dn_u8 = weights.w_dn_u8[li]
        w_dn_sc = weights.w_dn_sc[li]
    else:
        w_gu_u8 = weights.w_gu_u8
        w_gu_sc = weights.w_gu_sc
        w_dn_u8 = weights.w_dn_u8
        w_dn_sc = weights.w_dn_sc

    n_tok, k_dim = x.shape
    e_cold = int(w_gu_u8.shape[0])
    n_gu = int(w_gu_u8.shape[-1])
    i_loc = n_gu // 2
    d_dim = int(w_dn_u8.shape[-1])
    n_g_gu = k_dim // W3_GROUP_SIZE
    n_g_dn = i_loc // W3_GROUP_SIZE

    x_rot = block_fwht_64_last(x, dtype=jnp.bfloat16)
    x_i8, x_sc = dynamic_quantize_activations_i8(x_rot)  # (T, K) int8, (T,) f32

    w_gu_i8 = unpack_w3_bitplane_i8(w_gu_u8)  # (E_cold, K, 2*I_loc) int8
    w_dn_i8 = unpack_w3_bitplane_i8(w_dn_u8)  # (E_cold, I_loc, D) int8

    valid_route = (topk_ids >= 0) & (topk_ids < e_cold)
    safe_ids = jnp.where(valid_route, topk_ids, 0)
    safe_rw = jnp.where(valid_route, topk_weights.astype(jnp.float32), 0.0)

    def _one_token(xi8_t, xsc_t, ids_t, rw_t):
        def _one_slot(e_id, rw_e):
            # Gate+Up in rotated K space with group=64 scales
            wg = w_gu_i8[e_id].reshape(n_g_gu, W3_GROUP_SIZE, n_gu)
            wsc = w_gu_sc[e_id, :n_g_gu, :].astype(jnp.float32)
            xg = xi8_t.reshape(n_g_gu, W3_GROUP_SIZE)
            dots = jnp.einsum("gk,gkn->gn", xg.astype(jnp.int32), wg.astype(jnp.int32)).astype(jnp.float32)
            gu_f32 = jnp.sum(dots * wsc, axis=0) * xsc_t  # (2*I_loc,)
            g_f32, u_f32 = _unpack_tp4_gu_cols_ref(gu_f32, i_loc)
            mid_bf16 = situ_activation(g_f32, u_f32, beta=situ_beta, linear_beta=situ_linear_beta)
            # Rotate intermediate activation by H_64 in FP32 and quantize/round matching deployed Pallas arithmetic
            mid_rot_f32 = block_fwht_64_last(mid_bf16[None, :], dtype=jnp.float32)
            mid_am = jnp.max(jnp.abs(mid_rot_f32), axis=-1, keepdims=True)
            mid_sc = jnp.maximum(mid_am * jnp.float32(1.0 / 127.0), jnp.float32(1e-12))
            mi8 = jnp.clip(
                jnp.rint(mid_rot_f32 / mid_sc), jnp.float32(-127.0), jnp.float32(127.0)
            ).astype(jnp.int8)
            wd = w_dn_i8[e_id].reshape(n_g_dn, W3_GROUP_SIZE, d_dim)
            dsc = w_dn_sc[e_id, :n_g_dn, :].astype(jnp.float32)
            mg = mi8[0].reshape(n_g_dn, W3_GROUP_SIZE)
            dn_dots = jnp.einsum("gk,gkd->gd", mg.astype(jnp.int32), wd.astype(jnp.int32)).astype(jnp.float32)
            dn_acc = jnp.sum(dn_dots * dsc, axis=0)
            route_bf16 = (dn_acc * (mid_sc[0, 0] * rw_e)).astype(jnp.bfloat16)
            return route_bf16.astype(jnp.float32)

        outs = jax.vmap(_one_slot)(ids_t, rw_t)
        return jnp.sum(outs, axis=0).astype(jnp.bfloat16)

    has_cold = jnp.any(valid_route)
    out_loc = jax.lax.cond(
        has_cold,
        lambda _: jax.vmap(_one_token)(x_i8, x_sc, safe_ids, safe_rw),
        lambda _: jnp.zeros((n_tok, d_dim), dtype=jnp.bfloat16),
        None,
    )
    if axis_name is not None:
        return jax.lax.psum(out_loc, axis_name=axis_name)
    return out_loc
