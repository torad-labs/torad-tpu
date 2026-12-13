# cython: annotation_typing=False
"""Select EP4 and TP4 expert programs. The original public operator imports remain available here."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping

import jax
import jax.numpy as jnp

from torad_tpu.kernels.moe.w4a8_layout import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8_G128,
    W4A8_TILE_ROWS,
    W4A8ExpertWeights,
    W4A8TP4ExpertWeights,
    W8A8DenseWeight,
    _choose_tp4_tile_rows,
    choose_moe_max_tiles,
    choose_moe_tile_rows,
    dynamic_quantize_activations_i8,
    fast_pack_tp4_tiles_with_inv,
    pack_ep_ragged_tiles,
    pack_ep_ragged_tiles_with_inv,
    pack_tp4_gu_weights_jax,
    pad_w4a8_scales_to_8,
    quantize_w4a8_jax,
    quantize_w8a8_dense_jax,
    unpack_tp4_gu_weights_jax,
    w4a8_padded_num_groups,
)
from torad_tpu.kernels.moe.w4a8_pallas import (
    W4A8_DUAL_TC_MAX_TILES,
    W4A8_FUSED_MAX_I,
    _is_tpu_backend,
    _is_tpu_interpret_mode,
    w4a8_moe_down_rw_pallas,
    w4a8_moe_fused_ffn_pallas,
    w4a8_moe_gate_up_situ_pallas,
    w4a8_moe_tp4_batched_pallas,
    w4a8_moe_tp4_dedup_in_vmem_pallas,
    w4a8_moe_tp4_in_vmem_pallas,
    w4a8_moe_tp4_prefill_pinned_v2,
    w4a16_moe_tp4_m1_pallas,
    w4a16_moe_tp4_small_dedup_pallas,
    w8a8_dense_pallas_v3,
)
from torad_tpu.kernels.moe.w4a8_reference import (
    moe_tp4_w4a8_ref,
    situ_activation,
    w4a8_moe_down_rw_ref,
    w4a8_moe_gate_up_situ_ref,
    w8a8_dense_linear,
)
from torad_tpu.models.inkling2_small.config import MLP_GATE_SOFTCAP, MLP_UP_SOFTCAP

__all__ = [
    "W4A8_DEFAULT_GROUP_SIZE",
    "W4A8_DUAL_TC_MAX_TILES",
    "W4A8_FUSED_MAX_I",
    "W4A8_G128",
    "W4A8_TILE_ROWS",
    "W4A8ExpertWeights",
    "W4A8TP4ExpertWeights",
    "W8A8DenseWeight",
    "choose_moe_max_tiles",
    "choose_moe_tile_rows",
    "dynamic_quantize_activations_i8",
    "fast_pack_tp4_tiles_with_inv",
    "moe_ep4_w4a8_forward",
    "moe_tp4_w4a8_forward",
    "moe_tp4_w4a8_ref",
    "pack_ep_ragged_tiles",
    "pack_ep_ragged_tiles_with_inv",
    "pack_tp4_gu_weights_jax",
    "pad_w4a8_scales_to_8",
    "quantize_w4a8_jax",
    "quantize_w8a8_dense_jax",
    "situ_activation",
    "unpack_tp4_gu_weights_jax",
    "w4a8_moe_down_rw_pallas",
    "w4a8_moe_down_rw_ref",
    "w4a8_moe_fused_ffn_pallas",
    "w4a8_moe_gate_up_situ_pallas",
    "w4a8_moe_gate_up_situ_ref",
    "w4a8_moe_tp4_batched_pallas",
    "w4a8_moe_tp4_dedup_in_vmem_pallas",
    "w4a8_moe_tp4_in_vmem_pallas",
    "w4a8_moe_tp4_prefill_pinned_v2",
    "w4a8_padded_num_groups",
    "w4a16_moe_tp4_m1_pallas",
    "w4a16_moe_tp4_small_dedup_pallas",
    "w8a8_dense_linear",
    "w8a8_dense_pallas_v3",
]

# Serving toggle for the prologue-quantized kernel. `moe_tp4_w4a8_forward` runs inside jit, so this is read
# once when the module is imported (before warmup traces any program) and is a constant while tracing:
# nothing reads the environment per step or per token. Default ON across all silicon-verified TP=4 shapes
# (`T in (24, 32, 48, 64, 96, 128)`, bit-exact `max_abs_diff = 0.0`); set `0`/`false`/`off`/`no` to disable.
_PROLOGUE_QUANT_ENV = "TORAD_TPU_MOE_PROLOGUE_QUANT"


def _prologue_quant_opt_in_from_env(environ: Mapping[str, str] | None = None) -> bool:
    environ = os.environ if environ is None else environ
    raw = environ.get(_PROLOGUE_QUANT_ENV, "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return True


_PROLOGUE_QUANT_OPT_IN: bool = _prologue_quant_opt_in_from_env()

# Silicon-verified on live TPU v5p (4D weights, 384 experts, K=D=4608, I_loc=576, group 96, top-8):
# faster at T in (24, 32, 48, 64, 96, 128) with max_abs_diff = 0.0.
_PROLOGUE_QUANT_TESTED_TOKENS = (24, 32, 48, 64, 96, 128)


def _prologue_quant_on_tested_shape(
    n_tok: int, k_top: int, group_size: int, weights: W4A8TP4ExpertWeights
) -> bool:
    w_gu_i4, _, w_dn_i4, _ = weights
    return (
        n_tok in _PROLOGUE_QUANT_TESTED_TOKENS
        and k_top == 8
        and group_size == 96
        and w_gu_i4.ndim == 4
        and w_gu_i4.shape[1] == 384
        and w_gu_i4.shape[-2] == 4608
        and w_gu_i4.shape[-1] == 2 * 576
        and w_dn_i4.shape[-2] == 576
        and w_dn_i4.shape[-1] == 4608
    )


def moe_ep4_w4a8_forward(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    weights: W4A8ExpertWeights,
    *,
    chip_rank: jax.Array | int,
    layer_idx: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    max_tiles: int | None = None,
    tile_rows: int | None = None,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    use_pallas: bool | None = None,
    prefer_fused_ffn: bool = False,
) -> jax.Array:
    """Full EP=4 W4A8 MoE layer: dynamic quant -> pack -> GU+SiTU -> DN+RW -> reduce -> BF16 psum.

    Supports per-layer 3D `(E_loc, K, N)` weights (`layer_idx=None`) AND 4D `(L, E_loc, K, N)`
    stacked weights (`layer_idx=l`) with zero-copy direct HBM DMA inside `jax.lax.scan`, plus
    both `group_size=96` and native `group_size=128`.

    Zero dynamic float scatter-add at ALL token counts:
      - `n_tok == 1`: compacts `<= K_top` local experts, runs Dual-TC split-quantized GU+Down,
        and sums row 0 directly.
      - `1 < n_tok <= 16`: single BF16->FP32 MXU dot-reduce (`sel @ y_flat_bf16`).
      - `n_tok > 16`: gathers `(n_tok, K_top, D)` via `tok_slot_idx` from `pack_ep_ragged_tiles_with_inv`
        and reduces across `K_top` in FP32.
    """
    n_tok, k_dim = x.shape
    i_dim = weights.w_gate_i4.shape[-1]
    d_dim = weights.w_down_i4.shape[-1]
    k_top = topk_ids.shape[1]
    experts_per_chip = weights.w_gate_i4.shape[1] if weights.w_gate_i4.ndim == 4 else weights.w_gate_i4.shape[0]
    eff_use_pallas = _is_tpu_backend() if use_pallas is None else use_pallas
    can_split_quant = (i_dim % 256 == 0) and ((i_dim // 2) % group_size == 0)
    k_unit = math.lcm(group_size, 128)
    use_fused_ffn = (
        prefer_fused_ffn
        and eff_use_pallas
        and i_dim <= W4A8_FUSED_MAX_I
        and i_dim % 128 == 0
        and k_dim % k_unit == 0
        and i_dim % k_unit == 0
        and d_dim % 128 == 0
    )

    x_i8, x_sc = dynamic_quantize_activations_i8(x)

    if n_tok == 1:
        # Zero-scatter fast path for single-token decode (B=1, Q=1):
        # At most K_top (typically 8) local experts, each with 1 token -> skip full ragged
        # tile packer (bincount/cumsum/scatter) and XLA scatter-add completely.
        s_tiles = k_top if max_tiles is None else min(k_top, max_tiles)
        exp_lo = jnp.asarray(chip_rank, dtype=jnp.int32) * experts_per_chip
        exp_hi = exp_lo + experts_per_chip
        e_ids = topk_ids[0].astype(jnp.int32)      # (K_top,)
        e_w = topk_weights[0].astype(jnp.float32)  # (K_top,)
        is_local = (e_w > 0.0) & (e_ids >= exp_lo) & (e_ids < exp_hi)

        # Compact active local experts to the front of (s_tiles,) so the dynamic Pallas
        # grid executes ONLY `num_active_tiles` experts (avg 2 on EP=4).
        order = jnp.argsort((~is_local).astype(jnp.int32), stable=True)[:s_tiles]
        comp_valid = is_local[order]                                      # (s_tiles,) bool
        comp_e = e_ids[order]                                             # (s_tiles,) i32
        comp_w = e_w[order]                                               # (s_tiles,) f32
        tile_exp = jnp.where(comp_valid, comp_e - exp_lo, jnp.int32(0))   # (s_tiles,) i32
        num_active_tiles = jnp.sum(comp_valid.astype(jnp.int32))          # () i32

        def _run_single_tok(_):
            tile_x_i8 = jnp.broadcast_to(
                x_i8[:, None, :], (s_tiles, W4A8_TILE_ROWS, k_dim)
            )
            row0_x_sc = jnp.where(comp_valid, x_sc[0], jnp.float32(0.0))
            tile_x_sc = jnp.pad(
                row0_x_sc[:, None], ((0, 0), (0, W4A8_TILE_ROWS - 1))
            )

            if use_fused_ffn:
                row0_rw = jnp.where(comp_valid, comp_w, jnp.float32(0.0))
                tile_rw = jnp.pad(
                    row0_rw[:, None], ((0, 0), (0, W4A8_TILE_ROWS - 1))
                )
                y_tiles = w4a8_moe_fused_ffn_pallas(
                    tile_x_i8,
                    tile_x_sc,
                    tile_rw,
                    tile_exp,
                    weights.w_gate_i4,
                    weights.w_gate_sc,
                    weights.w_up_i4,
                    weights.w_up_sc,
                    weights.w_down_i4,
                    weights.w_down_sc,
                    layer_idx=layer_idx,
                    num_active_tiles=num_active_tiles,
                    group_size=group_size,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                    use_pallas=eff_use_pallas,
                )  # (s_tiles, 16, D) bf16
            elif can_split_quant:
                h_i8, h_sc_2 = w4a8_moe_gate_up_situ_pallas(
                    tile_x_i8,
                    tile_x_sc,
                    tile_exp,
                    weights.w_gate_i4,
                    weights.w_gate_sc,
                    weights.w_up_i4,
                    weights.w_up_sc,
                    layer_idx=layer_idx,
                    num_active_tiles=num_active_tiles,
                    group_size=group_size,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                    return_split_quantized_i8=True,
                    use_pallas=eff_use_pallas,
                )
                h0_sc_2 = jnp.where(comp_valid[:, None], h_sc_2[:, :, 0], jnp.float32(0.0))
                row0_sc_rw = h0_sc_2 * comp_w[:, None]  # (s_tiles, 2)
                h_sc_rw = jnp.pad(
                    row0_sc_rw[:, :, None], ((0, 0), (0, 0), (0, W4A8_TILE_ROWS - 1))
                )
                y_tiles = w4a8_moe_down_rw_pallas(
                    h_i8,
                    h_sc_rw,
                    tile_exp,
                    weights.w_down_i4,
                    weights.w_down_sc,
                    layer_idx=layer_idx,
                    num_active_tiles=num_active_tiles,
                    group_size=group_size,
                    use_pallas=eff_use_pallas,
                )  # (s_tiles, 16, D) bf16
            else:
                if s_tiles > W4A8_DUAL_TC_MAX_TILES:
                    h_i8, h_sc = w4a8_moe_gate_up_situ_pallas(
                        tile_x_i8,
                        tile_x_sc,
                        tile_exp,
                        weights.w_gate_i4,
                        weights.w_gate_sc,
                        weights.w_up_i4,
                        weights.w_up_sc,
                        layer_idx=layer_idx,
                        num_active_tiles=num_active_tiles,
                        group_size=group_size,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        return_quantized_i8=True,
                        use_pallas=eff_use_pallas,
                    )
                    h0_sc = jnp.where(comp_valid, h_sc[:, 0], jnp.float32(0.0))
                else:
                    h_bf16 = w4a8_moe_gate_up_situ_pallas(
                        tile_x_i8,
                        tile_x_sc,
                        tile_exp,
                        weights.w_gate_i4,
                        weights.w_gate_sc,
                        weights.w_up_i4,
                        weights.w_up_sc,
                        layer_idx=layer_idx,
                        num_active_tiles=num_active_tiles,
                        group_size=group_size,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        return_quantized_i8=False,
                        use_pallas=eff_use_pallas,
                    )
                    # Mask inactive/unwritten tiles and quantize only row 0 (16x less VPU work).
                    h0_bf16 = jnp.where(comp_valid[:, None], h_bf16[:, 0, :], jnp.bfloat16(0.0))
                    h0_i8, h0_sc = dynamic_quantize_activations_i8(h0_bf16)
                    h_i8 = jnp.broadcast_to(
                        h0_i8[:, None, :], (s_tiles, W4A8_TILE_ROWS, h0_i8.shape[-1])
                    )

                row0_sc_rw = jnp.where(comp_valid, h0_sc * comp_w, jnp.float32(0.0))
                h_sc_rw = jnp.pad(
                    row0_sc_rw[:, None], ((0, 0), (0, W4A8_TILE_ROWS - 1))
                )

                y_tiles = w4a8_moe_down_rw_pallas(
                    h_i8,
                    h_sc_rw,
                    tile_exp,
                    weights.w_down_i4,
                    weights.w_down_sc,
                    layer_idx=layer_idx,
                    num_active_tiles=num_active_tiles,
                    group_size=group_size,
                    use_pallas=eff_use_pallas,
                )  # (s_tiles, 16, D) bf16

            # Zero-scatter FP32 reduction across active local experts' row 0.
            local_out = jnp.sum(
                jnp.where(
                    comp_valid[:, None],
                    y_tiles[:, 0, :].astype(jnp.float32),
                    jnp.float32(0.0),
                ),
                axis=0,
                keepdims=True,
            )  # (1, D) f32
            return local_out.astype(jnp.bfloat16)

        local_bf16 = jax.lax.cond(
            num_active_tiles > 0,
            _run_single_tok,
            lambda _: jnp.zeros((1, d_dim), dtype=jnp.bfloat16),
            None,
        )
        if axis_name is not None:
            return jax.lax.psum(local_bf16, axis_name=axis_name)
        return local_bf16

    eff_tr = choose_moe_tile_rows(n_tok) if tile_rows is None else int(tile_rows)
    worst_tiles_for_tr = choose_moe_max_tiles(
        n_tok, k_top, experts_per_chip, tile_rows=eff_tr
    )
    if max_tiles is None:
        max_tiles = worst_tiles_for_tr
    elif tile_rows is None and eff_tr > W4A8_TILE_ROWS and max_tiles > worst_tiles_for_tr:
        # Caller passed a legacy 16-row `max_tiles` bound; tighten to the exact `eff_tr` bound!
        max_tiles = worst_tiles_for_tr

    (
        tile_x_i8,
        tile_x_sc,
        tile_rw,
        tile_exp,
        tile_tok_idx,
        tile_valid,
        tok_slot_idx,
        tok_slot_valid,
    ) = pack_ep_ragged_tiles_with_inv(
        x_i8, x_sc, topk_ids, topk_weights,
        chip_rank=chip_rank,
        experts_per_chip=experts_per_chip,
        max_tiles=max_tiles,
        tile_rows=eff_tr,
    )
    num_active_tiles = jnp.sum(jnp.any(tile_valid, axis=1).astype(jnp.int32))

    if use_fused_ffn:
        y_tiles = w4a8_moe_fused_ffn_pallas(
            tile_x_i8,
            tile_x_sc,
            tile_rw,
            tile_exp,
            weights.w_gate_i4,
            weights.w_gate_sc,
            weights.w_up_i4,
            weights.w_up_sc,
            weights.w_down_i4,
            weights.w_down_sc,
            layer_idx=layer_idx,
            num_active_tiles=num_active_tiles,
            group_size=group_size,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_pallas=eff_use_pallas,
        )  # (S, eff_tr, D) bf16
    elif can_split_quant:
        # Paired Dual-TensorCore VMEM quantization at ALL tile counts:
        # GU runs num_nt=2 (bn = I//2) across both TensorCores and quantizes each half in VMEM;
        # Down runs num_nt=2, num_kt=2 (bk = I//2, bn = 2304) scaling each half!
        h_i8, h_sc_2 = w4a8_moe_gate_up_situ_pallas(
            tile_x_i8,
            tile_x_sc,
            tile_exp,
            weights.w_gate_i4,
            weights.w_gate_sc,
            weights.w_up_i4,
            weights.w_up_sc,
            layer_idx=layer_idx,
            num_active_tiles=num_active_tiles,
            group_size=group_size,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            return_split_quantized_i8=True,
            use_pallas=eff_use_pallas,
        )
        h_sc_rw = (
            jnp.where(tile_valid[:, None, :], h_sc_2, jnp.float32(0.0))
            * tile_rw[:, None, :]
        )
        y_tiles = w4a8_moe_down_rw_pallas(
            h_i8,
            h_sc_rw,
            tile_exp,
            weights.w_down_i4,
            weights.w_down_sc,
            layer_idx=layer_idx,
            num_active_tiles=num_active_tiles,
            group_size=group_size,
            use_pallas=eff_use_pallas,
        )  # (S, eff_tr, D) bf16
    else:
        if max_tiles > W4A8_DUAL_TC_MAX_TILES:
            h_i8, h_sc = w4a8_moe_gate_up_situ_pallas(
                tile_x_i8,
                tile_x_sc,
                tile_exp,
                weights.w_gate_i4,
                weights.w_gate_sc,
                weights.w_up_i4,
                weights.w_up_sc,
                layer_idx=layer_idx,
                num_active_tiles=num_active_tiles,
                group_size=group_size,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                return_quantized_i8=True,
                use_pallas=eff_use_pallas,
            )
            h_sc = jnp.where(tile_valid, h_sc, jnp.float32(0.0))
        else:
            h_bf16 = w4a8_moe_gate_up_situ_pallas(
                tile_x_i8,
                tile_x_sc,
                tile_exp,
                weights.w_gate_i4,
                weights.w_gate_sc,
                weights.w_up_i4,
                weights.w_up_sc,
                layer_idx=layer_idx,
                num_active_tiles=num_active_tiles,
                group_size=group_size,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                use_pallas=eff_use_pallas,
            )
            h_bf16 = jnp.where(tile_valid[:, :, None], h_bf16, jnp.bfloat16(0.0))
            h_i8, h_sc = dynamic_quantize_activations_i8(h_bf16)
        h_sc_rw = jnp.where(tile_valid, h_sc * tile_rw, jnp.float32(0.0))

        y_tiles = w4a8_moe_down_rw_pallas(
            h_i8,
            h_sc_rw,
            tile_exp,
            weights.w_down_i4,
            weights.w_down_sc,
            layer_idx=layer_idx,
            num_active_tiles=num_active_tiles,
            group_size=group_size,
            use_pallas=eff_use_pallas,
        )  # (S, eff_tr, D) bf16

    # Direct active-slot gather-reduce for ALL n_tok >= 2 (zero full-buffer `y_masked` HBM copy,
    # and zero 98%-sparse `(8, 1024) @ (1024, 4608)` dot-reduce on verify-8!):
    # Every `tok_slot_valid == True` entry points strictly inside an active tile `s < num_active_tiles`
    # written by `w4a8_moe_down_rw_pallas`, and `jnp.where` / SparseCore `mask` bitwise-excludes
    # invalid routes without multiplying `0.0 * NaN`.
    y_flat = y_tiles.reshape(max_tiles * eff_tr, d_dim)
    if eff_use_pallas and n_tok >= 512 and k_top == 8 and d_dim == 4608:
        from torad_tpu.kernels.moe.sparsecore import (
            sparsecore_moe_gather_reduce_top8_v3,
        )
        local_bf16 = sparsecore_moe_gather_reduce_top8_v3(
            y_flat,
            tok_slot_idx,
            jnp.ones((n_tok, k_top), dtype=jnp.float32),
            tok_slot_valid,
            use_sparsecore=True,
        )
    else:
        y_tok_k = jnp.where(
            tok_slot_valid[:, :, None],
            y_flat[tok_slot_idx].astype(jnp.float32),
            jnp.float32(0.0),
        )
        local_bf16 = jnp.sum(y_tok_k, axis=1, dtype=jnp.float32).astype(jnp.bfloat16)

    if axis_name is not None:
        return jax.lax.psum(local_bf16, axis_name=axis_name)
    return local_bf16


def moe_tp4_w4a8_forward(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    weights: W4A8TP4ExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    max_tiles: int | None = None,
    tile_rows: int | None = None,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    use_pallas: bool | None = None,
    x_padded8: jax.Array | None = None,
    return_padded8: bool = False,
) -> jax.Array:
    """Full TP=4 Whole-Expert Native INT4 MoE layer (zero skew, zero VMEM spill!).

    Dispatches across 4 hardware-optimal regimes:
      - `n_tok == 1`: `w4a16_moe_tp4_m1_pallas` (5-stage async DMA fused-W4A8, zero sort/scatter).
      - `2 <= n_tok <= 8`: `w4a16_moe_tp4_small_dedup_pallas` (5-stage unique-expert sharing, zero scatter).
      - `8 < n_tok <= 256`: `w4a8_moe_tp4_dedup_in_vmem_pallas` (vectorized XLA CSR + 4-deep async DMA + `bm=8` streaming + active-block scatter).
        With `TORAD_TPU_MOE_PROLOGUE_QUANT=1` at process start, the tested production shape (4D weights, 384 experts,
        `K = D = 4608`, `I_loc = 576`, group 96, top-8, `T = 64 / 96 / 128`) runs its `prologue_quant=True` variant.
      - `n_tok > 256`: `w4a8_moe_tp4_batched_pallas` (spill-free tiled prefill + SparseCore gather-reduce).
    """
    is_4d = weights.w_gu_i4.ndim == 4
    n_tok, k_dim = x.shape
    n_experts = int(weights.w_gu_i4.shape[1] if is_4d else weights.w_gu_i4.shape[0])
    i_loc = int(weights.w_dn_i4.shape[-2])
    d_dim = int(weights.w_dn_i4.shape[-1])
    k_top = int(topk_ids.shape[1])
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    eff_use_pallas = _is_tpu_backend() if use_pallas is None else use_pallas
    pallas_ok = (
        eff_use_pallas
        and (k_dim % group_size == 0)
        and (i_loc % group_size == 0)
        and (i_loc % 64 == 0)
        and ((2 * i_loc) % 128 == 0)
        and (d_dim % 128 == 0)
        and (tail_cols in (0, 64))
        and (weights.w_gu_sc.shape[-2] % 8 == 0)
        and (weights.w_dn_sc.shape[-2] % 8 == 0)
    )

    if not pallas_ok:
        out = moe_tp4_w4a8_ref(
            x, topk_ids, topk_weights, weights,
            layer_idx=layer_idx, group_size=group_size, axis_name=axis_name,
            situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
            w4a16=False,
        )
        if return_padded8 and n_tok == 1:
            return jnp.pad(out, ((0, 7), (0, 0)))
        return out

    if n_tok == 1 and (k_top % 2 == 0) and k_top >= 2:
        local_bf16 = w4a16_moe_tp4_m1_pallas(
            x_padded8 if x_padded8 is not None else x,
            topk_ids,
            topk_weights,
            weights,
            layer_idx=layer_idx,
            group_size=group_size,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            return_padded8=return_padded8,
        )
        if axis_name is not None:
            return jax.lax.psum(local_bf16, axis_name=axis_name)
        return local_bf16

    if n_tok <= 8:
        local_bf16 = w4a16_moe_tp4_small_dedup_pallas(
            x, topk_ids, topk_weights, weights,
            layer_idx=layer_idx,
            group_size=group_size,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )
        if return_padded8 and n_tok == 1:
            local_bf16 = jnp.pad(local_bf16, ((0, 7), (0, 0)))
        if axis_name is not None:
            return jax.lax.psum(local_bf16, axis_name=axis_name)
        return local_bf16

    if n_tok <= 256 and (k_dim % 128 == 0) and (tile_rows is None or int(tile_rows) in (8, 16)):
        # The default call is unchanged; the opt-in kwarg is only passed on the measured production shape.
        opt_in_kw = (
            {"prologue_quant": True}
            if _PROLOGUE_QUANT_OPT_IN and _prologue_quant_on_tested_shape(n_tok, k_top, group_size, weights)
            else {}
        )
        local_bf16 = w4a8_moe_tp4_dedup_in_vmem_pallas(
            x,
            topk_ids,
            topk_weights,
            weights,
            layer_idx=layer_idx,
            group_size=group_size,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            **opt_in_kw,
        )
        if axis_name is not None:
            return jax.lax.psum(local_bf16, axis_name=axis_name)
        return local_bf16

    eff_tr = _choose_tp4_tile_rows(n_tok) if tile_rows is None else int(tile_rows)
    worst_tiles = choose_moe_max_tiles(n_tok, k_top, n_experts, tile_rows=eff_tr)
    eff_max_tiles = worst_tiles if max_tiles is None else max(int(max_tiles), worst_tiles)

    x_bf16_sealed = jax.lax.optimization_barrier(x.astype(jnp.bfloat16))
    x_i8, x_sc = dynamic_quantize_activations_i8(x_bf16_sealed)

    if n_tok <= 256:
        (
            tile_x_i8,
            tile_x_sc,
            tile_rw,
            tile_exp,
            tile_tok_idx,
            tile_valid,
            tok_slot_idx,
            tok_slot_valid,
        ) = pack_ep_ragged_tiles_with_inv(
            x_i8, x_sc, topk_ids, topk_weights,
            chip_rank=0,
            experts_per_chip=n_experts,
            max_tiles=eff_max_tiles,
            tile_rows=eff_tr,
        )
        num_active_tiles = jnp.sum(jnp.any(tile_valid, axis=1).astype(jnp.int32))
        local_bf16 = w4a8_moe_tp4_in_vmem_pallas(
            tile_x_i8,
            tile_x_sc,
            tile_rw,
            tile_exp,
            tile_tok_idx,
            n_tok,
            weights,
            layer_idx=layer_idx,
            num_active_tiles=num_active_tiles,
            group_size=group_size,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )
    else:
        use_fast_pack = (n_tok * k_top <= 65535) and (n_experts <= 32767)
        if use_fast_pack:
            (
                tile_x_i8,
                tile_x_sc,
                tile_rw,
                tile_exp,
                num_active_tiles,
                u_eid,
                u_t0,
                u_cnt,
                n_runs,
                tok_slot_idx,
                tok_slot_valid,
            ) = fast_pack_tp4_tiles_with_inv(
                x_i8,
                x_sc,
                topk_ids,
                topk_weights,
                n_experts=n_experts,
                max_tiles=eff_max_tiles,
                tile_rows=eff_tr,
            )
        else:
            (
                tile_x_i8,
                tile_x_sc,
                tile_rw,
                tile_exp,
                _tile_tok_idx,
                tile_valid,
                tok_slot_idx,
                tok_slot_valid,
            ) = pack_ep_ragged_tiles_with_inv(
                x_i8, x_sc, topk_ids, topk_weights,
                chip_rank=0,
                experts_per_chip=n_experts,
                max_tiles=eff_max_tiles,
                tile_rows=eff_tr,
            )
            num_active_tiles = jnp.sum(jnp.any(tile_valid, axis=1).astype(jnp.int32))
            u_eid = u_t0 = u_cnt = n_runs = None

        use_pinned_v2 = (
            use_fast_pack
            and not _is_tpu_interpret_mode(False)
            and eff_tr == 32
            and (2 * i_loc) == 1152
            and (k_dim % 384 == 0)
            and (d_dim % 768 == 0)
            and group_size in (64, 96, 128)
        )
        if use_pinned_v2:
            assert u_eid is not None and u_t0 is not None and u_cnt is not None and n_runs is not None
            y_tiles = w4a8_moe_tp4_prefill_pinned_v2(
                tile_x_i8,
                tile_x_sc,
                tile_rw,
                u_eid,
                u_t0,
                u_cnt,
                n_runs,
                weights,
                layer_idx=layer_idx,
                group_size=group_size,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
            )
        else:
            y_tiles = w4a8_moe_tp4_batched_pallas(
                tile_x_i8,
                tile_x_sc,
                tile_rw,
                tile_exp,
                weights,
                layer_idx=layer_idx,
                num_active_tiles=num_active_tiles,
                group_size=group_size,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
            )
        y_flat = y_tiles.reshape(eff_max_tiles * eff_tr, d_dim)
        # Vectorized XLA gather-reduce beats SparseCore gather-reduce by 1.3x-1.5x across T=512..2048 on v5p.
        # Mask in bf16 before f32 cast (NaN-safe select) with spread invalid indices to avoid HBM bank conflicts.
        y_tok_k = jnp.where(
            tok_slot_valid[:, :, None],
            y_flat[tok_slot_idx],
            jnp.bfloat16(0.0),
        ).astype(jnp.float32)
        local_bf16 = jnp.sum(y_tok_k, axis=1, dtype=jnp.float32).astype(jnp.bfloat16)

    if axis_name is not None:
        return jax.lax.psum(local_bf16, axis_name=axis_name)
    return local_bf16
