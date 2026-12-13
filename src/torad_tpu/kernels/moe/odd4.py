# cython: annotation_typing=False
"""Dispatch mixed Odd-INT4 MoE work by live token count."""

from __future__ import annotations

import jax

from torad_tpu.kernels.moe.odd4_pallas import (
    mixed_w3w4_moe_tp4_dedup_in_vmem_pallas,
    mixed_w3w4_moe_tp4_small_dedup_pallas,
    mixed_w3w4_odd4_moe_tp4_prefill_pallas,
    w3a8_odd4_moe_tp4_prefill_pipelined_pallas,
)
from torad_tpu.kernels.moe.w3_layout import (
    W3A8TP4Odd4ColdExpertWeights,
    pack_w3_odd4_k256_jax,
    pack_w3_odd4_n512_jax,
    transcode_w3_bitplane_to_odd4_u32_jax,
)
from torad_tpu.kernels.moe.w4a8_layout import W4A8_DEFAULT_GROUP_SIZE, W4A8TP4ExpertWeights
from torad_tpu.models.inkling2_small.config import MLP_GATE_SOFTCAP, MLP_UP_SOFTCAP


def mixed_w3w4_odd4_tp4_forward(
    x_bf16: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    w4_hot: W4A8TP4ExpertWeights,
    w3_cold: W3A8TP4Odd4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    group_size_w4: int = W4A8_DEFAULT_GROUP_SIZE,
    cold_gu_group_size: int | None = None,
    max_tiles: int | None = None,
    tile_rows: int = 32,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    x_padded8: jax.Array | None = None,
    return_padded8: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """Unified high-speed Mixed W3/W4 Odd-INT4 dispatcher across `T=1..8`, `9..256`, and `>256`."""
    n_tok = int(x_bf16.shape[0])
    if n_tok <= 8:
        return mixed_w3w4_moe_tp4_small_dedup_pallas(
            x_bf16,
            topk_ids,
            topk_weights,
            w4_hot,
            w3_cold,
            layer_idx=layer_idx,
            group_size_w4=group_size_w4,
            cold_gu_group_size=cold_gu_group_size,
            axis_name=axis_name,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            x_padded8=x_padded8,
            return_padded8=return_padded8,
            interpret=interpret,
        )
    if n_tok <= 256:
        return mixed_w3w4_moe_tp4_dedup_in_vmem_pallas(
            x_bf16,
            topk_ids,
            topk_weights,
            w4_hot,
            w3_cold,
            layer_idx=layer_idx,
            group_size_w4=group_size_w4,
            cold_gu_group_size=cold_gu_group_size,
            axis_name=axis_name,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            interpret=interpret,
        )
    return mixed_w3w4_odd4_moe_tp4_prefill_pallas(
        x_bf16,
        topk_ids,
        topk_weights,
        w4_hot,
        w3_cold,
        layer_idx=layer_idx,
        group_size_w4=group_size_w4,
        cold_gu_group_size=cold_gu_group_size,
        max_tiles=max_tiles,
        tile_rows=tile_rows,
        axis_name=axis_name,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        interpret=interpret,
    )


__all__ = [
    "W3A8TP4Odd4ColdExpertWeights",
    "mixed_w3w4_moe_tp4_dedup_in_vmem_pallas",
    "mixed_w3w4_moe_tp4_small_dedup_pallas",
    "mixed_w3w4_odd4_moe_tp4_prefill_pallas",
    "mixed_w3w4_odd4_tp4_forward",
    "pack_w3_odd4_k256_jax",
    "pack_w3_odd4_n512_jax",
    "transcode_w3_bitplane_to_odd4_u32_jax",
    "w3a8_odd4_moe_tp4_prefill_pipelined_pallas",
]
