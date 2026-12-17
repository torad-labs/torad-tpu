# cython: annotation_typing=False
"""Convert checkpoint layouts to the native Inkling layouts before allocating KV."""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from torad_tpu.kernels.moe.w3_layout import (
    MixedW3W4TP4ExpertWeights,
    W3A8TP4ColdExpertWeights,
    W3A8TP4Odd4ColdExpertWeights,
    unpack_w3_bitplane_i8,
)
from torad_tpu.kernels.moe.w4a8_layout import W4A8TP4ExpertWeights
from torad_tpu.models.inkling2_small.config import HIDDEN_SIZE
from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import Inkling2WeightsV3


def prepare_device_weights(
    weights: Inkling2WeightsV3, mesh: Mesh, *, post_conv_channels: int,
) -> Inkling2WeightsV3:
    """Take ownership of the input buffers. Odd4 packing releases the original bitplanes."""
    if post_conv_channels != HIDDEN_SIZE:
        weights = _shard_post_conv(weights, mesh, post_conv_channels)
    if jax.default_backend() == "tpu":
        weights = _quantize_routers(weights, mesh)
        weights = _pack_cold_experts(weights, mesh)
    return weights


def expert_dimensions(weights: Inkling2WeightsV3) -> tuple[int, int]:
    """Return the logical layer count and number of local experts, independent of layout."""
    moe = weights.moe
    if isinstance(moe, MixedW3W4TP4ExpertWeights):
        return int(moe.layer_is_boundary.shape[1]), int(moe.w4_boundary.w_gu_i4.shape[2])
    packed = moe.w_gu_i4 if isinstance(moe, W4A8TP4ExpertWeights) else moe.w_gate_i4
    return int(packed.shape[1]), int(packed.shape[2])


def _shard_post_conv(weights: Inkling2WeightsV3, mesh: Mesh, channels: int) -> Inkling2WeightsV3:
    _pconv_is_8c = (
        weights.swa.attn_post_conv.shape[-2] == 8
        and weights.swa.attn_post_conv.shape[-1] == HIDDEN_SIZE
    )
    _pconv_is_c4 = weights.swa.attn_post_conv.shape[-2] == HIDDEN_SIZE
    if _pconv_is_8c or _pconv_is_c4:
        _slice_ax = 2 if _pconv_is_8c else 1

        @jax.jit
        def _shard_pconv_fn(w_rep: jax.Array) -> jax.Array:
            def _slice_chip(w_loc: jax.Array) -> jax.Array:
                rk = jax.lax.axis_index("tp")
                sl = jax.lax.dynamic_slice_in_dim(w_loc[0], rk * channels, channels, axis=_slice_ax)
                return sl[None, ...]

            return jax.shard_map(
                _slice_chip,
                mesh=mesh,
                in_specs=P("tp"),
                out_specs=P("tp"),
                check_vma=False,
            )(w_rep)

        weights = weights._replace(
            swa=weights.swa._replace(
                attn_post_conv=_shard_pconv_fn(weights.swa.attn_post_conv),
                ffn_post_conv=_shard_pconv_fn(weights.swa.ffn_post_conv),
            ),
            glob=weights.glob._replace(
                attn_post_conv=_shard_pconv_fn(weights.glob.attn_post_conv),
                ffn_post_conv=_shard_pconv_fn(weights.glob.ffn_post_conv),
            ),
        )
    return weights


def _quantize_routers(weights: Inkling2WeightsV3, mesh: Mesh) -> Inkling2WeightsV3:
    """Quantize replicated routers per column once, before building the forward programs."""
    if (
        weights.swa.router_w.dtype != jnp.int8
        and getattr(weights.swa, "router_w_sc", None) is None
        and (int(weights.swa.router_w.shape[-1]) % 128 == 0)
        and (int(weights.swa.router_w.shape[-2]) % 128 == 0)
    ):
        @jax.jit
        def _quant_router_w_fn(rw_rep: jax.Array) -> tuple[jax.Array, jax.Array]:
            def _q_chip(rw_loc: jax.Array) -> tuple[jax.Array, jax.Array]:
                rwf = rw_loc.astype(jnp.float32)  # (1, L, D, E)
                am = jnp.max(jnp.abs(rwf), axis=-2, keepdims=True)
                sc = jnp.where(am > 0.0, am * jnp.float32(1.0 / 127.0), jnp.float32(0.0))
                inv = jnp.where(sc > 0.0, jnp.float32(1.0) / jnp.maximum(sc, jnp.float32(1e-12)), jnp.float32(0.0))
                qi8 = jnp.clip(jnp.rint(rwf * inv), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
                return qi8, sc[..., 0, :]

            return jax.shard_map(
                _q_chip,
                mesh=mesh,
                in_specs=P("tp"),
                out_specs=(P("tp"), P("tp")),
                check_vma=False,
            )(rw_rep)

        swa_rw_i8, swa_rw_sc = _quant_router_w_fn(weights.swa.router_w)
        glob_rw_i8, glob_rw_sc = _quant_router_w_fn(weights.glob.router_w)
        weights = weights._replace(
            swa=weights.swa._replace(router_w=swa_rw_i8, router_w_sc=swa_rw_sc),
            glob=weights.glob._replace(router_w=glob_rw_i8, router_w_sc=glob_rw_sc),
        )
    return weights


def _pack_cold_experts(weights: Inkling2WeightsV3, mesh: Mesh) -> Inkling2WeightsV3:
    moe = weights.moe
    if not isinstance(moe, MixedW3W4TP4ExpertWeights) or not isinstance(moe.w3_cold, W3A8TP4ColdExpertWeights):
        return weights
    if os.environ.get("TORAD_W3A8_ODD4", "1").strip().lower() in ("0", "false", "no", "off"):
        return weights

    w3c = moe.w3_cold
    k = int(w3c.w_gu_u8.shape[-2]) * 8 // 3
    local_width = int(w3c.w_dn_u8.shape[-2]) * 8 // 3
    width = int(w3c.w_dn_u8.shape[-1])
    if k % 256 or local_width % 64 or width % 512:
        return weights

    from torad_tpu.kernels.moe.w3_layout import pack_w3_odd4_k256_jax, pack_w3_odd4_n512_jax

    @jax.jit
    def _xform_gu(gu_u8: jax.Array) -> jax.Array:
        return jax.shard_map(
            lambda x: pack_w3_odd4_k256_jax(unpack_w3_bitplane_i8(x)),
            mesh=mesh,
            in_specs=P("tp"),
            out_specs=P("tp"),
            check_vma=False,
        )(gu_u8)

    @jax.jit
    def _xform_dn(dn_u8: jax.Array) -> jax.Array:
        return jax.shard_map(
            lambda x: pack_w3_odd4_n512_jax(unpack_w3_bitplane_i8(x)),
            mesh=mesh,
            in_specs=P("tp"),
            out_specs=P("tp"),
            check_vma=False,
        )(dn_u8)

    # Bound peak HBM: finish and release gate/up before starting down.
    gu_u32 = _xform_gu(w3c.w_gu_u8)
    jax.block_until_ready(gu_u32)
    w3c.w_gu_u8.delete()
    dn_u32 = _xform_dn(w3c.w_dn_u8)
    jax.block_until_ready(dn_u32)
    w3c.w_dn_u8.delete()
    cold = W3A8TP4Odd4ColdExpertWeights(
        w_gu_u32=gu_u32, w_gu_sc=w3c.w_gu_sc, w_dn_u32=dn_u32, w_dn_sc=w3c.w_dn_sc,
    )
    return weights._replace(moe=moe._replace(w3_cold=cold))
