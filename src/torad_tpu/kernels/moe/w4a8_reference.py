# cython: annotation_typing=False
"""Pure JAX W4A8 MoE and W8A8 dense reference operations. No Pallas dispatch."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torad_tpu.kernels.moe.w4a8_layout import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8TP4ExpertWeights,
    W8A8DenseWeight,
    dynamic_quantize_activations_i8,
    unpack_tp4_gu_weights_jax,
)
from torad_tpu.models.inkling2_small.config import MLP_GATE_SOFTCAP, MLP_UP_SOFTCAP


def w8a8_dense_linear(x: jax.Array, weight: W8A8DenseWeight) -> jax.Array:
    """W8A8 dense linear layer via pure XLA `INT8xINT8 -> INT32` MXU (1,856 GB/s on TPU v5p-8)."""
    x_i8, x_sc = dynamic_quantize_activations_i8(x)
    acc = jax.lax.dot_general(
        x_i8,
        weight.w_i8,
        dimension_numbers=(((x_i8.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    out = acc.astype(jnp.float32) * (x_sc[..., None] * weight.w_sc)
    return out.astype(jnp.bfloat16)


def situ_activation(
    gate: jax.Array,
    up: jax.Array,
    *,
    beta: float = MLP_GATE_SOFTCAP,
    linear_beta: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Exact Inkling 2 SiTU activation (`ggml_situ_f32` in `torad-llama.cpp`)."""
    g = gate.astype(jnp.float32)
    u = up.astype(jnp.float32)
    act = (beta * jnp.tanh(g / beta)) * jax.nn.sigmoid(g)
    up_capped = (linear_beta * jnp.tanh(u / linear_beta)) if linear_beta > 0.0 else u
    return act * up_capped


# ---------------------------------------------------------------------------
# Pure-JAX Reference Implementations (exact parity on CPU & TPU)
# ---------------------------------------------------------------------------
def w4a8_moe_gate_up_situ_ref(
    x_i8: jax.Array,
    x_sc: jax.Array,
    exp_ids: jax.Array,
    w_gate_i4: jax.Array,
    w_gate_sc: jax.Array,
    w_up_i4: jax.Array,
    w_up_sc: jax.Array,
    *,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    return_quantized_i8: bool = False,
    return_split_quantized_i8: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Exact reference for W4A8 MoE Gate+Up+SiTU over `(S, 16, K)` tiles.

    Returns:
      - `(S, 16, I) bf16` when both quant flags are False,
      - `(h_i8: (S, 16, I) int8, h_sc: (S, 16) f32)` when `return_quantized_i8=True`,
      - `(h_i8: (S, 16, I) int8, h_sc_2: (S, 2, 16) f32)` when `return_split_quantized_i8=True`.
    Accepts either raw `(E_loc, K // G, I)` or sublane-padded `(E_loc, pad8(K // G), I)` scales.
    """
    if return_quantized_i8 and return_split_quantized_i8:
        raise ValueError("Specify at most one of return_quantized_i8 or return_split_quantized_i8")
    s_tiles, tile_r, k_dim = x_i8.shape
    n_groups = k_dim // group_size
    i_dim = w_gate_i4.shape[-1]
    if w_gate_sc.shape[-2] < n_groups or w_up_sc.shape[-2] < n_groups:
        raise ValueError(
            f"Scale group axis ({w_gate_sc.shape[-2]}) smaller than K//G={n_groups}"
        )

    if s_tiles > 16:
        blk_s = 8
        pad_s = (-s_tiles) % blk_s
        x_in = jnp.pad(x_i8, ((0, pad_s), (0, 0), (0, 0))) if pad_s else x_i8
        xs_in = jnp.pad(x_sc, ((0, pad_s), (0, 0))) if pad_s else x_sc
        e_in = jnp.pad(exp_ids, ((0, pad_s),)) if pad_s else exp_ids
        n_c = x_in.shape[0] // blk_s

        def _gu_blk(_, inp):
            xb, xsb, eb = inp
            return None, w4a8_moe_gate_up_situ_ref(
                xb, xsb, eb, w_gate_i4, w_gate_sc, w_up_i4, w_up_sc,
                group_size=group_size,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                return_quantized_i8=return_quantized_i8,
                return_split_quantized_i8=return_split_quantized_i8,
            )

        _, out_c = jax.lax.scan(
            _gu_blk,
            None,
            (
                x_in.reshape(n_c, blk_s, tile_r, k_dim),
                xs_in.reshape(n_c, blk_s, tile_r),
                e_in.reshape(n_c, blk_s),
            ),
        )
        return jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:])[:s_tiles], out_c)

    x_g = x_i8.reshape(s_tiles, tile_r, n_groups, group_size).astype(jnp.int32)
    wg = w_gate_i4[exp_ids].astype(jnp.int32).reshape(s_tiles, n_groups, group_size, i_dim)
    wu = w_up_i4[exp_ids].astype(jnp.int32).reshape(s_tiles, n_groups, group_size, i_dim)
    wg_sc = w_gate_sc[:, :n_groups, :][exp_ids].astype(jnp.float32)  # (S, n_groups, I)
    wu_sc = w_up_sc[:, :n_groups, :][exp_ids].astype(jnp.float32)

    dot_g = jnp.einsum("srgk,sgkn->srgn", x_g, wg, preferred_element_type=jnp.int32).astype(jnp.float32)
    dot_u = jnp.einsum("srgk,sgkn->srgn", x_g, wu, preferred_element_type=jnp.int32).astype(jnp.float32)
    acc_g = jnp.sum(dot_g * wg_sc[:, None, :, :], axis=2) * x_sc[:, :, None].astype(jnp.float32)
    acc_u = jnp.sum(dot_u * wu_sc[:, None, :, :], axis=2) * x_sc[:, :, None].astype(jnp.float32)
    h_f32 = situ_activation(acc_g, acc_u, beta=situ_beta, linear_beta=situ_linear_beta)
    if return_split_quantized_i8:
        if i_dim % 2 != 0:
            raise ValueError(f"I={i_dim} must be even for return_split_quantized_i8=True")
        h_2 = jnp.swapaxes(h_f32.reshape(s_tiles, tile_r, 2, i_dim // 2), 1, 2)  # (S, 2, 16, I//2)
        h_i8_2, h_sc_2 = dynamic_quantize_activations_i8(h_2)
        h_i8 = jnp.swapaxes(h_i8_2, 1, 2).reshape(s_tiles, tile_r, i_dim)
        return h_i8, h_sc_2
    if return_quantized_i8:
        return dynamic_quantize_activations_i8(h_f32)
    return h_f32.astype(jnp.bfloat16)


def w4a8_moe_down_rw_ref(
    h_i8: jax.Array,
    h_sc_rw: jax.Array,
    exp_ids: jax.Array,
    w_down_i4: jax.Array,
    w_down_sc: jax.Array,
    *,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
) -> jax.Array:
    """Exact reference for W4A8 MoE Down+RouterWeight over `(S, 16, I)` tiles -> `(S, 16, D) bf16`.

    Accepts `h_sc_rw` of shape `(S, 16)` (per-row scale) OR `(S, num_splits, 16)` (paired split
    quantization from `return_split_quantized_i8=True`), and raw or `pad8`-padded `w_down_sc`.
    """
    s_tiles, tile_r, i_dim = h_i8.shape
    n_groups = i_dim // group_size
    d_dim = w_down_i4.shape[-1]
    if w_down_sc.shape[-2] < n_groups:
        raise ValueError(
            f"Down scale group axis ({w_down_sc.shape[-2]}) smaller than I//G={n_groups}"
        )

    if s_tiles > 16:
        blk_s = 8
        pad_s = (-s_tiles) % blk_s
        h_in = jnp.pad(h_i8, ((0, pad_s), (0, 0), (0, 0))) if pad_s else h_i8
        hs_pads = ((0, pad_s),) + ((0, 0),) * (h_sc_rw.ndim - 1)
        hs_in = jnp.pad(h_sc_rw, hs_pads) if pad_s else h_sc_rw
        e_in = jnp.pad(exp_ids, ((0, pad_s),)) if pad_s else exp_ids
        n_c = h_in.shape[0] // blk_s

        def _dn_blk(_, inp):
            hb, hsb, eb = inp
            return None, w4a8_moe_down_rw_ref(
                hb, hsb, eb, w_down_i4, w_down_sc, group_size=group_size
            )

        _, out_c = jax.lax.scan(
            _dn_blk,
            None,
            (
                h_in.reshape((n_c, blk_s) + h_in.shape[1:]),
                hs_in.reshape((n_c, blk_s) + hs_in.shape[1:]),
                e_in.reshape(n_c, blk_s),
            ),
        )
        return out_c.reshape((-1,) + out_c.shape[2:])[:s_tiles]

    h_g = h_i8.reshape(s_tiles, tile_r, n_groups, group_size).astype(jnp.int32)
    wd = w_down_i4[exp_ids].astype(jnp.int32).reshape(s_tiles, n_groups, group_size, d_dim)
    wd_sc = w_down_sc[:, :n_groups, :][exp_ids].astype(jnp.float32)  # (S, n_groups, D)

    dot_d = jnp.einsum("srgk,sgkn->srgn", h_g, wd, preferred_element_type=jnp.int32).astype(jnp.float32)
    weighted = dot_d * wd_sc[:, None, :, :]
    if h_sc_rw.ndim == 3:
        num_splits = h_sc_rw.shape[1]
        if n_groups % num_splits != 0:
            raise ValueError(
                f"n_groups={n_groups} must be divisible by num_splits={num_splits}"
            )
        split_sums = jnp.sum(
            weighted.reshape(s_tiles, tile_r, num_splits, n_groups // num_splits, d_dim),
            axis=3,
        )  # (S, 16, num_splits, D)
        sc_exp = jnp.swapaxes(h_sc_rw.astype(jnp.float32), 1, 2)[:, :, :, None]
        acc_d = jnp.sum(split_sums * sc_exp, axis=2)
    else:
        acc_d = jnp.sum(weighted, axis=2) * h_sc_rw[:, :, None].astype(jnp.float32)
    return acc_d.astype(jnp.bfloat16)


def moe_tp4_w4a8_ref(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    weights: W4A8TP4ExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    w4a16: bool = True,
) -> jax.Array:
    """Exact pure-JAX reference for TP=4 packed whole-expert MoE (`W4A8TP4ExpertWeights`)."""
    is_4d = weights.w_gu_i4.ndim == 4
    eff_l = 0 if layer_idx is None else layer_idx
    w_gu_i4 = weights.w_gu_i4[eff_l] if is_4d else weights.w_gu_i4
    w_gu_sc = weights.w_gu_sc[eff_l] if is_4d else weights.w_gu_sc
    w_dn_i4 = weights.w_dn_i4[eff_l] if is_4d else weights.w_dn_i4
    w_dn_sc = weights.w_dn_sc[eff_l] if is_4d else weights.w_dn_sc

    n_tok, k_dim = x.shape
    n_experts = int(w_gu_i4.shape[0])
    i_loc = int(w_dn_i4.shape[1])
    d_dim = int(w_dn_i4.shape[2])
    n_groups_k = k_dim // group_size
    n_groups_i = i_loc // group_size

    wg_i4, wu_i4 = unpack_tp4_gu_weights_jax(w_gu_i4)
    wg_sc, wu_sc = unpack_tp4_gu_weights_jax(w_gu_sc[:, :n_groups_k, :])
    wd_sc = w_dn_sc[:, :n_groups_i, :]

    valid_r = (topk_ids >= 0) & (topk_ids < n_experts) & (topk_weights > 0.0)
    safe_ids = jnp.where(valid_r, topk_ids, jnp.int32(0))
    safe_rw = jnp.where(valid_r, topk_weights.astype(jnp.float32), jnp.float32(0.0))

    if w4a16:
        x_g = x.astype(jnp.bfloat16).reshape(n_tok, n_groups_k, group_size)
        wg = wg_i4[safe_ids].astype(jnp.bfloat16).reshape(n_tok, -1, n_groups_k, group_size, i_loc)
        wu = wu_i4[safe_ids].astype(jnp.bfloat16).reshape(n_tok, -1, n_groups_k, group_size, i_loc)
        wgs = wg_sc[safe_ids].astype(jnp.float32)  # (T, K_top, n_groups_k, i_loc)
        wus = wu_sc[safe_ids].astype(jnp.float32)
        dg = jnp.einsum("tgr,tegrn->tegn", x_g, wg, preferred_element_type=jnp.float32)
        du = jnp.einsum("tgr,tegrn->tegn", x_g, wu, preferred_element_type=jnp.float32)
        acc_g = jnp.sum(dg * wgs, axis=2)
        acc_u = jnp.sum(du * wus, axis=2)
        h_bf = situ_activation(acc_g, acc_u, beta=situ_beta, linear_beta=situ_linear_beta).astype(jnp.bfloat16)
        h_g = h_bf.reshape(n_tok, -1, n_groups_i, group_size)
        wd = w_dn_i4[safe_ids].astype(jnp.bfloat16).reshape(n_tok, -1, n_groups_i, group_size, d_dim)
        wds = wd_sc[safe_ids].astype(jnp.float32)
        dd = jnp.einsum("tegm,tegmd->tegd", h_g, wd, preferred_element_type=jnp.float32)
        acc_d = jnp.sum(dd * wds, axis=2)
    else:
        x_bf16_sealed = jax.lax.optimization_barrier(x.astype(jnp.bfloat16))
        x_i8, x_sc = dynamic_quantize_activations_i8(x_bf16_sealed)
        x_g = x_i8.reshape(n_tok, n_groups_k, group_size).astype(jnp.int32)
        wg = wg_i4[safe_ids].astype(jnp.int32).reshape(n_tok, -1, n_groups_k, group_size, i_loc)
        wu = wu_i4[safe_ids].astype(jnp.int32).reshape(n_tok, -1, n_groups_k, group_size, i_loc)
        wgs = wg_sc[safe_ids].astype(jnp.float32)
        wus = wu_sc[safe_ids].astype(jnp.float32)
        dg = jnp.einsum("tgr,tegrn->tegn", x_g, wg, preferred_element_type=jnp.int32).astype(jnp.float32)
        du = jnp.einsum("tgr,tegrn->tegn", x_g, wu, preferred_element_type=jnp.int32).astype(jnp.float32)
        acc_g = jnp.sum(dg * wgs, axis=2) * x_sc[:, None, None]
        acc_u = jnp.sum(du * wus, axis=2) * x_sc[:, None, None]
        h_f32 = situ_activation(acc_g, acc_u, beta=situ_beta, linear_beta=situ_linear_beta)
        h_i8, h_sc = dynamic_quantize_activations_i8(h_f32)
        h_g = h_i8.reshape(n_tok, -1, n_groups_i, group_size).astype(jnp.int32)
        wd = w_dn_i4[safe_ids].astype(jnp.int32).reshape(n_tok, -1, n_groups_i, group_size, d_dim)
        wds = wd_sc[safe_ids].astype(jnp.float32)
        dd = jnp.einsum("tegm,tegmd->tegd", h_g, wd, preferred_element_type=jnp.int32).astype(jnp.float32)
        acc_d = jnp.sum(dd * wds, axis=2) * h_sc[:, :, None]

    local_out = jnp.sum(acc_d * safe_rw[:, :, None], axis=1, dtype=jnp.float32).astype(jnp.bfloat16)
    if axis_name is not None:
        return jax.lax.psum(local_out, axis_name=axis_name)
    return local_out
