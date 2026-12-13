# cython: annotation_typing=False
"""Dispatch W3 bit-plane MoE work to the reference or a physical TPU path."""

from __future__ import annotations

import jax

from torad_tpu.kernels.moe.bitplane_pallas import (
    w3a8_moe_tp4_dedup_in_vmem_pallas,
    w3a8_moe_tp4_prefill_pipelined_pallas,
)
from torad_tpu.kernels.moe.w3_layout import (
    W3A8TP4ColdExpertWeights,
    choose_w3_cold_max_tiles,
)
from torad_tpu.kernels.moe.w3_reference import w3a8_moe_tp4_ref
from torad_tpu.kernels.moe.w4a8_pallas import _is_tpu_backend
from torad_tpu.models.inkling2_small.config import MLP_GATE_SOFTCAP, MLP_UP_SOFTCAP


def w3a8_moe_tp4_fast_forward(
    x_bf16: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    weights: W3A8TP4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    max_tiles: int | None = None,
    tile_rows: int | None = None,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Unified high-throughput W3A8 TP=4 MoE dispatcher (decode/verify `<=256` + prefill `>256`).

    Accepts `max_tiles`/`tile_rows` for call-signature parity with `w3a8_moe_tp4_pallas`; the prefill
    path always floors `eff_max_tiles >= choose_w3_cold_max_tiles(...)` so cold routes never drop.
    """
    eff_pallas = bool(use_pallas) if use_pallas is not None else (_is_tpu_backend() or interpret)
    if not eff_pallas:
        return w3a8_moe_tp4_ref(
            x_bf16,
            topk_ids,
            topk_weights,
            weights,
            layer_idx=layer_idx,
            axis_name=axis_name,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )
    n_tok = int(x_bf16.shape[0])
    if n_tok <= 256:
        return w3a8_moe_tp4_dedup_in_vmem_pallas(
            x_bf16,
            topk_ids,
            topk_weights,
            weights,
            layer_idx=layer_idx,
            axis_name=axis_name,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            interpret=interpret,
        )
    eff_tile_rows = 32 if tile_rows is None else max(8, int(tile_rows))
    return w3a8_moe_tp4_prefill_pipelined_pallas(
        x_bf16,
        topk_ids,
        topk_weights,
        weights,
        layer_idx=layer_idx,
        tile_rows=eff_tile_rows,
        max_tiles=max_tiles,
        axis_name=axis_name,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        interpret=interpret,
    )


__all__ = [
    "choose_w3_cold_max_tiles",
    "w3a8_moe_tp4_dedup_in_vmem_pallas",
    "w3a8_moe_tp4_fast_forward",
    "w3a8_moe_tp4_prefill_pipelined_pallas",
]
