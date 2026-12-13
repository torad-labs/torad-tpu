# cython: annotation_typing=False
"""Select the hot, cold and boundary expert paths for a mixed-precision stack."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torad_tpu.kernels.moe.bitplane import w3a8_moe_tp4_fast_forward
from torad_tpu.kernels.moe.bitplane_pallas import w3a8_moe_tp4_pallas
from torad_tpu.kernels.moe.odd4 import mixed_w3w4_odd4_tp4_forward
from torad_tpu.kernels.moe.w3_layout import (
    W3_BLOCK_HADAMARD,
    W3_GROUP_SIZE,
    W3_INV_SQRT_64,
    W3_MIDPOINT_MAX,
    MixedW3W4TP4ExpertWeights,
    MixedW3W4TP4LayerWeights,
    W3A8TP4ColdExpertWeights,
    block_fwht_64_axis0_np,
    block_fwht_64_last,
    get_h64_sign_bf16,
    pack_w3_bitplane_jax,
    pack_w3_bitplane_np,
    unpack_w3_bitplane_block64_i8,
    unpack_w3_bitplane_i8,
)
from torad_tpu.kernels.moe.w3_reference import w3a8_moe_tp4_ref
from torad_tpu.kernels.moe.w4a8 import moe_tp4_w4a8_forward
from torad_tpu.kernels.moe.w4a8_layout import W4A8_DEFAULT_GROUP_SIZE
from torad_tpu.kernels.moe.w4a8_pallas import _is_tpu_backend, _is_tpu_interpret_mode
from torad_tpu.kernels.quantization.mixed_moe import (
    DEFAULT_W3_BOUNDARY_LAYERS,
    DEFAULT_W4_HOT_EXPERTS,
    W3_MSE_CLIP_FACTORS,
    compute_mixed_w3w4_hbm_savings_bytes,
    compute_w3_gptq_u_inv_np,
    convert_w4a8_tp4_stack_to_mixed_w3w4,
    dequantize_w4a8_tp4_gu_dn_np,
    plan_hot_cold_expert_permutation,
    precompute_gptq_block64_schur_np,
    quantize_tp4_cold_experts_w3_from_gu_dn,
    quantize_tp4_cold_experts_w3_hadamard_gptq,
    quantize_w3_bank_jax,
    quantize_w3_hadamard_gptq_np,
)
from torad_tpu.models.inkling2_small.config import MLP_GATE_SOFTCAP, MLP_UP_SOFTCAP


def _should_use_fast_w3(use_fast_w3: bool | None) -> bool:
    if use_fast_w3 is not None:
        return bool(use_fast_w3)
    import os

    return os.environ.get("TORAD_W3A8_FAST_PALLAS", "1") != "0"


def moe_tp4_mixed_w3w4_forward(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    layer_weights: MixedW3W4TP4LayerWeights,
    *,
    group_size_w4: int = W4A8_DEFAULT_GROUP_SIZE,
    cold_gu_group_size: int | None = None,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    use_pallas: bool | None = None,
    use_fast_w3: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Unified Mixed W3/W4 TP=4 MoE forward: exact W4 on hot experts + W3 Hadamard on cold experts.

    Executes at most ONE `psum` across `axis_name` after summing hot + cold partial outputs.
    """
    e_hot = int(layer_weights.e_hot)
    if layer_weights.w3_cold is None:
        return moe_tp4_w4a8_forward(
            x,
            topk_ids,
            topk_weights,
            layer_weights.w4_hot,
            group_size=group_size_w4,
            axis_name=axis_name,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_pallas=use_pallas,
        )

    eff_pallas = (_is_tpu_backend() or bool(interpret) or _is_tpu_interpret_mode(False)) if use_pallas is None else bool(use_pallas)
    if hasattr(layer_weights.w3_cold, "w_gu_u32"):
        return mixed_w3w4_odd4_tp4_forward(
            x,
            topk_ids,
            topk_weights,
            layer_weights.w4_hot,
            layer_weights.w3_cold,
            layer_idx=None,
            group_size_w4=group_size_w4,
            cold_gu_group_size=cold_gu_group_size,
            axis_name=axis_name,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            interpret=(bool(interpret) or not eff_pallas),
        )

    is_hot = (topk_ids >= 0) & (topk_ids < e_hot)
    is_cold = topk_ids >= e_hot
    hot_ids = jnp.where(is_hot, topk_ids, jnp.int32(-1))
    hot_w = jnp.where(is_hot, topk_weights, jnp.asarray(0.0, dtype=topk_weights.dtype))
    cold_ids = jnp.where(is_cold, topk_ids - jnp.int32(e_hot), jnp.int32(-1))
    cold_w = jnp.where(is_cold, topk_weights, jnp.asarray(0.0, dtype=topk_weights.dtype))

    out_hot = moe_tp4_w4a8_forward(
        x,
        hot_ids,
        hot_w,
        layer_weights.w4_hot,
        group_size=group_size_w4,
        axis_name=None,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        use_pallas=use_pallas,
    )

    has_cold = jnp.any(is_cold & (topk_weights.astype(jnp.float32) > 0.0))

    def _add_cold(_):
        if eff_pallas:
            if _should_use_fast_w3(use_fast_w3):
                out_cold = w3a8_moe_tp4_fast_forward(
                    x,
                    cold_ids,
                    cold_w,
                    layer_weights.w3_cold,
                    axis_name=None,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                    use_pallas=True,
                    interpret=interpret,
                )
            else:
                out_cold = w3a8_moe_tp4_pallas(
                    x,
                    cold_ids,
                    cold_w,
                    layer_weights.w3_cold,
                    axis_name=None,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                    interpret=interpret,
                )
        else:
            out_cold = w3a8_moe_tp4_ref(
                x,
                cold_ids,
                cold_w,
                layer_weights.w3_cold,
                axis_name=None,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
            )
        return (out_hot.astype(jnp.float32) + out_cold.astype(jnp.float32)).astype(jnp.bfloat16)

    out_loc = jax.lax.cond(has_cold, _add_cold, lambda _: out_hot, None)
    if axis_name is not None:
        return jax.lax.psum(out_loc, axis_name=axis_name)
    return out_loc


def moe_tp4_mixed_w3w4_stacked_forward(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    weights: MixedW3W4TP4ExpertWeights,
    *,
    layer_idx: jax.Array | int,
    group_size_w4: int = W4A8_DEFAULT_GROUP_SIZE,
    cold_gu_group_size: int | None = None,
    max_tiles: int | None = None,
    tile_rows: int | None = None,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    use_pallas: bool | None = None,
    use_fast_w3: bool | None = None,
    x_padded8: jax.Array | None = None,
    return_padded8: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """Stacked 48-layer Mixed W3/W4 TP=4 MoE forward for traced `layer_idx` inside `lax.scan`.

    Boundary layers (`weights.layer_is_boundary[layer_idx] == True`) run pure `W4A8` with zero
    W3 overhead; middle layers split `topk_ids` at `e_hot = weights.w4_hot.w_gu_i4.shape[1]`
    into exact `W4` hot experts + `W3` Hadamard+GPTQ cold experts with a single TP `psum`.
    """
    li = jnp.asarray(layer_idx, dtype=jnp.int32)
    is_boundary = weights.layer_is_boundary[li]
    b_idx = weights.layer_bank_idx[li]
    e_hot = int(weights.w4_hot.w_gu_i4.shape[1])
    n_tok = int(x.shape[0])

    eff_pallas = (
        (_is_tpu_backend() or bool(interpret) or _is_tpu_interpret_mode(False))
        if use_pallas is None
        else bool(use_pallas)
    )

    def _run_boundary(_):
        return moe_tp4_w4a8_forward(
            x,
            topk_ids,
            topk_weights,
            weights.w4_boundary,
            layer_idx=b_idx,
            group_size=group_size_w4,
            max_tiles=max_tiles,
            tile_rows=tile_rows,
            axis_name=axis_name,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_pallas=use_pallas,
            x_padded8=x_padded8,
            return_padded8=return_padded8,
        )

    def _run_middle(_):
        if hasattr(weights.w3_cold, "w_gu_u32"):
            out_loc = mixed_w3w4_odd4_tp4_forward(
                x,
                topk_ids,
                topk_weights,
                weights.w4_hot,
                weights.w3_cold,
                layer_idx=b_idx,
                group_size_w4=group_size_w4,
                cold_gu_group_size=cold_gu_group_size,
                max_tiles=max_tiles,
                tile_rows=(32 if tile_rows is None else int(tile_rows)),
                axis_name=None,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                x_padded8=x_padded8,
                return_padded8=(bool(return_padded8) and n_tok == 1),
                interpret=(bool(interpret) or not eff_pallas),
            )
            if axis_name is not None:
                return jax.lax.psum(out_loc, axis_name=axis_name)
            return out_loc

        is_hot = (topk_ids >= 0) & (topk_ids < e_hot)
        is_cold = topk_ids >= e_hot
        hot_ids = jnp.where(is_hot, topk_ids, jnp.int32(-1))
        hot_w = jnp.where(is_hot, topk_weights, jnp.asarray(0.0, dtype=topk_weights.dtype))
        cold_ids = jnp.where(is_cold, topk_ids - jnp.int32(e_hot), jnp.int32(-1))
        cold_w = jnp.where(is_cold, topk_weights, jnp.asarray(0.0, dtype=topk_weights.dtype))

        out_hot = moe_tp4_w4a8_forward(
            x,
            hot_ids,
            hot_w,
            weights.w4_hot,
            layer_idx=b_idx,
            group_size=group_size_w4,
            max_tiles=max_tiles,
            tile_rows=tile_rows,
            axis_name=None,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_pallas=use_pallas,
            x_padded8=x_padded8,
            return_padded8=False,
        )

        has_cold = jnp.any(is_cold & (topk_weights.astype(jnp.float32) > 0.0))

        def _add_cold(_):
            if eff_pallas:
                if _should_use_fast_w3(use_fast_w3):
                    out_cold = w3a8_moe_tp4_fast_forward(
                        x,
                        cold_ids,
                        cold_w,
                        weights.w3_cold,
                        layer_idx=b_idx,
                        max_tiles=max_tiles,
                        tile_rows=tile_rows,
                        axis_name=None,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        use_pallas=True,
                        interpret=interpret,
                    )
                else:
                    out_cold = w3a8_moe_tp4_pallas(
                        x,
                        cold_ids,
                        cold_w,
                        weights.w3_cold,
                        layer_idx=b_idx,
                        max_tiles=max_tiles,
                        tile_rows=tile_rows,
                        axis_name=None,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        interpret=interpret,
                    )
            else:
                out_cold = w3a8_moe_tp4_ref(
                    x,
                    cold_ids,
                    cold_w,
                    weights.w3_cold,
                    layer_idx=b_idx,
                    axis_name=None,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                )
            return (out_hot.astype(jnp.float32) + out_cold.astype(jnp.float32)).astype(jnp.bfloat16)

        out_loc = jax.lax.cond(has_cold, _add_cold, lambda _: out_hot, None)
        if return_padded8 and n_tok == 1:
            out_loc = jnp.pad(out_loc, ((0, 7), (0, 0)))
        if axis_name is not None:
            return jax.lax.psum(out_loc, axis_name=axis_name)
        return out_loc

    return jax.lax.cond(is_boundary, _run_boundary, _run_middle, None)


__all__ = [
    "DEFAULT_W3_BOUNDARY_LAYERS",
    "DEFAULT_W4_HOT_EXPERTS",
    "MixedW3W4TP4ExpertWeights",
    "MixedW3W4TP4LayerWeights",
    "W3A8TP4ColdExpertWeights",
    "W3_BLOCK_HADAMARD",
    "W3_GROUP_SIZE",
    "W3_INV_SQRT_64",
    "W3_MIDPOINT_MAX",
    "W3_MSE_CLIP_FACTORS",
    "block_fwht_64_axis0_np",
    "block_fwht_64_last",
    "compute_mixed_w3w4_hbm_savings_bytes",
    "compute_w3_gptq_u_inv_np",
    "convert_w4a8_tp4_stack_to_mixed_w3w4",
    "dequantize_w4a8_tp4_gu_dn_np",
    "get_h64_sign_bf16",
    "moe_tp4_mixed_w3w4_forward",
    "moe_tp4_mixed_w3w4_stacked_forward",
    "pack_w3_bitplane_jax",
    "pack_w3_bitplane_np",
    "plan_hot_cold_expert_permutation",
    "precompute_gptq_block64_schur_np",
    "quantize_tp4_cold_experts_w3_from_gu_dn",
    "quantize_tp4_cold_experts_w3_hadamard_gptq",
    "quantize_w3_bank_jax",
    "quantize_w3_hadamard_gptq_np",
    "unpack_w3_bitplane_block64_i8",
    "unpack_w3_bitplane_i8",
    "w3a8_moe_tp4_pallas",
    "w3a8_moe_tp4_ref",
]
