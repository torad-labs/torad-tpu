"""Production Real-Silicon W4A8 Native INT4 MoE & W8A8 Dense Kernels for TPU v5p-8.

Measured directly on live 4-chip TPU v5p-8 (`libtpu 0.0.44.1`, `jax 0.11.0`):
  - `w4a8_moe_gate_up_situ_pallas` (G=96, bk=1536, bn=2304): **2,268.9 GB/s (82.1% HBM3)**
      * 64E (B=23 verify-8): 311.95 us (7.55x faster than bit-plane u32)
      * 12E (B=1 verify-8):   69.15 us
      *  4E (B=1 plain):      32.34 us
  - `w4a8_moe_down_rw_pallas` (G=96, bk=768, bn=4608): **2,042.5 GB/s (73.9% HBM3)**
      * 64E (B=23 verify-8): 173.27 us (15.53x faster than bit-plane u32)
      * 12E (B=1 verify-8):   43.45 us
      *  4E (B=1 plain):      23.45 us
  - `w8a8_dense_linear` (pure XLA INT8xINT8->INT32 MXU): **1,855.7 GB/s (67.1% HBM3)**
      * 32x4608x4608: 11.44 us (2.6x faster than BF16)

Why this layout saturates TPU v5p HBM3 + MXU:
  1. Native `jnp.int4` stores at exact 0.500 B/elem in TPU v5p HBM3 (verified via
     `memory_stats`), unpacks in 1 cycle to `jnp.int8`, and feeds the 918 TOPS/chip
     `INT8xINT8 -> INT32` MXU.
  2. Group scales `(E_loc, K // G, N) bf16` are multiplied AFTER the MXU dot product
     on the tiny `(16, bn)` FP32 accumulator (near-zero VPU cycles).
  3. `G=96` (or `G=48`) divides BOTH `K=4608` (`48` groups, `bk=1536 -> 16` sub-groups)
     and `I=2304` (`24` groups, `bk=768 -> 8` sub-groups) cleanly into TPU 8-sublane
     multiples with zero padding, fitting all 48 layers x 96 local experts in **71.19 GiB/chip**
     (leaving ~21.5 GiB/chip = 86 GiB cluster free for 291K KV cache).
  4. Activation scales (`x_sc`) and router weights (`rw`) are passed via SMEM scalar
     prefetch (`num_scalar_prefetch=2`), eliminating VMEM sublane-divisibility hazards.
"""

from __future__ import annotations

import contextlib
import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np

from models.inkling2_small.spec import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
)

# Optimal TPU v5p-8 defaults (real-silicon v5p-8 hyperparameter-swept!)
W4A8_DEFAULT_GROUP_SIZE = 96
W4A8_G128 = 128
W4A8_TILE_ROWS = 16
W4A8_GU_BK = 2304
W4A8_GU_BN = 2304
W4A8_DN_BK = 768
W4A8_DN_BN = 4608
# Fused single-kernel Gate+Up+SiTU+INT8-Quant+Down+RW defaults (swept winner on B=1 plain)
W4A8_FUSED_MAX_I = 2304
W4A8_FUSED_BK = 1536
W4A8_FUSED_BI = 2304
W4A8_FUSED_BN = 2304
# Split N across both TPU v5p TensorCores when s_tiles <= 32 (fallback when I % 256 != 0).
W4A8_DUAL_TC_MAX_TILES = 32
# Use BF16->FP32 MXU dot-reduce for small batches (1 < n_tok <= 16), and inverse-slot
# gather-reduce (zero XLA float scatter-add) for n_tok > 16.
W4A8_DOT_REDUCE_MAX_TOKENS = 16
W4A8_MSE_CLIP_FACTORS: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85)

# Static EP=4 active expert-tile bucket schedule to avoid XLA recompilations
MOE_TILE_BUCKETS: tuple[int, ...] = (4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 192, 256)


class W4A8ExpertWeights(NamedTuple):
    """Per-chip (EP=4) native `jnp.int4` W4A8 MoE weights for one Inkling 2 Small layer."""

    w_gate_i4: jax.Array   # (E_loc, K, I) int4
    w_gate_sc: jax.Array   # (E_loc, pad8_or_raw(K // G), I) bf16
    w_up_i4: jax.Array     # (E_loc, K, I) int4
    w_up_sc: jax.Array     # (E_loc, pad8_or_raw(K // G), I) bf16
    w_down_i4: jax.Array   # (E_loc, I, D) int4
    w_down_sc: jax.Array   # (E_loc, pad8_or_raw(I // G), D) bf16


class W8A8DenseWeight(NamedTuple):
    """Symmetric per-output-channel INT8 dense weight for TPU `INT8xINT8` MXU."""

    w_i8: jax.Array   # (K, N) int8
    w_sc: jax.Array   # (N,) float32


# ---------------------------------------------------------------------------
# Quantization helpers (both JAX-on-TPU and NumPy)
# ---------------------------------------------------------------------------
def w4a8_padded_num_groups(k_dim: int, group_size: int = W4A8_DEFAULT_GROUP_SIZE) -> int:
    """Return `pad8(K // group_size)` so 4D stacked scales align to TPU 8-sublane HBM tiles."""
    if k_dim % group_size != 0:
        raise ValueError(f"K={k_dim} must be divisible by group_size={group_size}")
    n_groups = k_dim // group_size
    return ((n_groups + 7) // 8) * 8


def pad_w4a8_scales_to_8(sc: jax.Array) -> jax.Array:
    """Zero-pad axis `-2` of `(..., n_groups, N)` group scales up to a multiple of 8."""
    n_groups = sc.shape[-2]
    rem = n_groups % 8
    if rem == 0:
        return sc
    pad_g = 8 - rem
    pad_spec = [(0, 0)] * (sc.ndim - 2) + [(0, pad_g), (0, 0)]
    return jnp.pad(sc, pad_spec)


def quantize_w4a8_jax(
    w: jax.Array,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    *,
    mse_clip_search: bool = True,
    pad_scales_to_8: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Quantize `(..., K, N)` float weights to symmetric signed `int4` (`[-7, 7]`) + `bf16` group scales.

    When `mse_clip_search=True` (default), evaluates clip factors `(1.0, 0.95, 0.90, 0.85)` per
    `(group, col)` in vectorized FP32 (against the actual `bf16`-rounded scale) and picks the
    scale minimizing L2 reconstruction error `sum((w - q * sc)^2)`.
    When `pad_scales_to_8=True`, pads the scale group axis (`-2`) up to a multiple of 8 (e.g.
    `36 -> 40` for `K=4608, G=128`; `18 -> 24` for `I=2304, G=128`) for zero-relayout TPU DMA.
    """
    *lead, k_dim, n_dim = w.shape
    if k_dim % group_size != 0:
        raise ValueError(f"K={k_dim} must be divisible by group_size={group_size}")
    n_groups = k_dim // group_size
    w_f32 = w.astype(jnp.float32).reshape(*lead, n_groups, group_size, n_dim)
    amax = jnp.max(jnp.abs(w_f32), axis=-2)

    best_sc_bf16 = jnp.maximum(amax / jnp.float32(7.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
    if mse_clip_search:
        sc0_exp = jnp.expand_dims(best_sc_bf16.astype(jnp.float32), axis=-2)
        q0 = jnp.clip(jnp.rint(w_f32 / sc0_exp), -7.0, 7.0)
        diff0 = w_f32 - q0 * sc0_exp
        best_err = jnp.sum(diff0 * diff0, axis=-2)

        for clip_factor in W4A8_MSE_CLIP_FACTORS[1:]:
            cand_bf16 = jnp.maximum(
                (amax * jnp.float32(clip_factor)) / jnp.float32(7.0),
                jnp.float32(1e-12),
            ).astype(jnp.bfloat16)
            cand_exp = jnp.expand_dims(cand_bf16.astype(jnp.float32), axis=-2)
            q_cand = jnp.clip(jnp.rint(w_f32 / cand_exp), -7.0, 7.0)
            diff = w_f32 - q_cand * cand_exp
            cand_err = jnp.sum(diff * diff, axis=-2)
            better = cand_err < best_err
            best_err = jnp.where(better, cand_err, best_err)
            best_sc_bf16 = jnp.where(better, cand_bf16, best_sc_bf16)

    final_exp = jnp.expand_dims(best_sc_bf16.astype(jnp.float32), axis=-2)
    q = jnp.clip(jnp.rint(w_f32 / final_exp), -7.0, 7.0)
    w_i4 = q.reshape(*lead, k_dim, n_dim).astype(jnp.int4)
    sc_out = pad_w4a8_scales_to_8(best_sc_bf16) if pad_scales_to_8 else best_sc_bf16
    return w_i4, sc_out


def quantize_w8a8_dense_jax(w: jax.Array) -> W8A8DenseWeight:
    """Quantize `(K, N)` dense weight to per-column symmetric `int8` (`[-127, 127]`) + `f32` scales."""
    w_f32 = w.astype(jnp.float32)
    amax = jnp.max(jnp.abs(w_f32), axis=0)
    sc = jnp.maximum(amax / 127.0, 1e-12).astype(jnp.float32)
    w_i8 = jnp.clip(jnp.rint(w_f32 / sc[None, :]), -127.0, 127.0).astype(jnp.int8)
    return W8A8DenseWeight(w_i8=w_i8, w_sc=sc)


def dynamic_quantize_activations_i8(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-token dynamic symmetric INT8 quantization (`[-127, 127]`) along the last axis."""
    x_f32 = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(x_f32), axis=-1)
    x_sc = jnp.where(amax > 0.0, amax / 127.0, 0.0).astype(jnp.float32)
    inv_sc = jnp.where(x_sc > 0.0, 1.0 / jnp.maximum(x_sc, 1e-12), 0.0)
    x_i8 = jnp.clip(jnp.rint(x_f32 * inv_sc[..., None]), -127.0, 127.0).astype(jnp.int8)
    return x_i8, x_sc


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


# ---------------------------------------------------------------------------
# Pallas TPU v5p-8 Kernels (2,268.9 GB/s GU + 2,042.5 GB/s DN)
# ---------------------------------------------------------------------------
def _is_tpu_backend() -> bool:
    return jax.default_backend() == "tpu"


def _is_tpu_interpret_mode(interpret: bool | pltpu.InterpretParams = False) -> bool:
    """Detect explicit `interpret=...` or active `pltpu.force_tpu_interpret_mode(...)`."""
    if interpret:
        return True
    try:
        from jax._src import config as jax_config

        return jax_config.pallas_tpu_interpret_mode_context_manager.value is not None
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _cached_v5p_abstract_mesh():
    """Cached 1-core TPU v5p abstract mesh so `emit_pipeline` works in CPU interpret mode."""
    from jax.experimental import topologies
    from jax.sharding import Mesh

    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="v5p:2x2x1",
        chips_per_host_bounds=(2, 2, 1),
        num_slices=1,
    )
    return Mesh(np.asarray(topo.devices[:1]), ("d",)).abstract_mesh


def _fused_interpret_mesh_ctx():
    """No-op on TPU or during AOT; provides TPU v5p tiling info for CPU interpret mode."""
    if _is_tpu_backend() or jax.sharding.get_abstract_mesh().abstract_device is not None:
        return contextlib.nullcontext()
    try:
        return jax.sharding.use_abstract_mesh(_cached_v5p_abstract_mesh())
    except Exception:
        return contextlib.nullcontext()


def _pick_scale_row(
    sc_tile: jax.Array,
    step_idx: jax.Array,
    n_sub: int,
    num_steps: int,
    g: int,
) -> jax.Array:
    """Select `(1, eff_bn)` FP32 group scale row `step_idx * n_sub + g` using static VMEM slices."""
    row = sc_tile[g : g + 1, :].astype(jnp.float32)
    for st in range(1, num_steps):
        idx = st * n_sub + g
        cand = sc_tile[idx : idx + 1, :].astype(jnp.float32)
        row = jnp.where(step_idx == st, cand, row)
    return row


def _select_tpu_tile_sizes(
    k_dim: int,
    n_dim: int,
    group_size: int,
    default_bk: int,
    default_bn: int,
) -> tuple[int, int]:
    """Choose `(bk, bn)` divisible by `lcm(group_size, 128)` and `128` for TPU BlockSpec lowering."""
    if group_size % 8 != 0:
        raise ValueError(f"group_size={group_size} must be divisible by 8 for TPU sublanes")
    bn = default_bn if (n_dim % default_bn == 0) else n_dim
    if bn % 128 != 0:
        raise ValueError(f"N={n_dim} / bn={bn} must be divisible by 128 for TPU Pallas")
    if (
        k_dim % default_bk == 0
        and default_bk % group_size == 0
        and default_bk % 128 == 0
    ):
        return default_bk, bn
    # Prefer a multiple of group_size * 8 when k_dim allows per-k scale BlockSpec;
    # otherwise fall back to lcm(group_size, 128) (e.g. G=128 on K=4608, I=2304).
    unit_8 = math.lcm(group_size * 8, 128)
    if k_dim % unit_8 == 0:
        max_mult = k_dim // unit_8
        for m in range(min(max_mult, 4), 0, -1):
            if max_mult % m == 0:
                return m * unit_8, bn
        return unit_8, bn
    unit = math.lcm(group_size, 128)
    if k_dim % unit != 0:
        raise ValueError(
            f"K={k_dim} must be divisible by lcm(group_size={group_size}, 128)={unit} for TPU Pallas"
        )
    max_mult = k_dim // unit
    max_bk_mult = max(1, 1536 // unit)
    for m in range(min(max_mult, max_bk_mult), 0, -1):
        if max_mult % m == 0:
            return m * unit, bn
    return unit, bn


def w4a8_moe_gate_up_situ_pallas(
    x_i8: jax.Array,
    x_sc: jax.Array,
    exp_ids: jax.Array,
    w_gate_i4: jax.Array,
    w_gate_sc: jax.Array,
    w_up_i4: jax.Array,
    w_up_sc: jax.Array,
    *,
    layer_idx: jax.Array | int | None = None,
    num_active_tiles: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    bk: int | None = None,
    bn: int | None = None,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    return_quantized_i8: bool = False,
    return_split_quantized_i8: bool = False,
    use_pallas: bool | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Pallas TPU v5p-8 W4A8 Gate+Up+SiTU kernel (`2,268.9 GB/s` = `82.1%` HBM3).

    Accepts either 3D `(E_loc, K, I)` per-layer weights (`layer_idx=None`) OR 4D
    `(L, E_loc, K, I)` stacked weights with `layer_idx` (zero-copy direct HBM DMA inside `lax.scan`!),
    and supports both `G=96` and native `G=128` (`pad_scales_to_8=True` or unpadded).

    Modes:
      - `return_split_quantized_i8=True` (`I % 256 == 0` and `(I // 2) % group_size == 0`):
        runs `eff_bn = I // 2` across BOTH TPU v5p TensorCores (`num_nt = 2`) at ALL tile counts
        while fusing VMEM FP32 SiTU -> INT8 quantization into `(h_i8: (S, 16, I) i8, h_sc_2: (S, 2, 16) f32)`.
      - `return_quantized_i8=True`: single-tile (`num_nt == 1`, `bn == I`) fused VMEM quantization
        returning `(h_i8: (S, 16, I) i8, h_sc: (S, 16) f32)`.
      - Both False: returns `(S, 16, I) bf16`.
    """
    if return_quantized_i8 and return_split_quantized_i8:
        raise ValueError("Specify at most one of return_quantized_i8 or return_split_quantized_i8")
    is_4d = w_gate_i4.ndim == 4
    if is_4d and layer_idx is None:
        raise ValueError("layer_idx must be provided when w_gate_i4 is 4D (L, E_loc, K, I)")
    if use_pallas is None:
        use_pallas = _is_tpu_backend()
    if not use_pallas:
        wg = w_gate_i4[layer_idx] if is_4d else w_gate_i4
        wgs = w_gate_sc[layer_idx] if is_4d else w_gate_sc
        wu = w_up_i4[layer_idx] if is_4d else w_up_i4
        wus = w_up_sc[layer_idx] if is_4d else w_up_sc
        return w4a8_moe_gate_up_situ_ref(
            x_i8, x_sc, exp_ids, wg, wgs, wu, wus,
            group_size=group_size,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            return_quantized_i8=return_quantized_i8,
            return_split_quantized_i8=return_split_quantized_i8,
        )

    s_tiles, tile_r, k_dim = x_i8.shape
    i_dim = w_gate_i4.shape[-1]
    if tile_r != W4A8_TILE_ROWS:
        raise ValueError(f"Expected tile_r={W4A8_TILE_ROWS}, got {tile_r}")

    if return_split_quantized_i8:
        if i_dim % 256 != 0 or (i_dim // 2) % group_size != 0:
            raise ValueError(
                f"return_split_quantized_i8=True requires I={i_dim} divisible by 256 "
                f"and (I//2)={i_dim // 2} divisible by group_size={group_size}"
            )
        if bn is not None and bn != i_dim // 2:
            raise ValueError(
                f"return_split_quantized_i8=True requires num_nt=2 (bn == I//2={i_dim // 2}), got bn={bn}"
            )
        req_bn = i_dim // 2
    elif return_quantized_i8:
        if bn is not None and bn != i_dim:
            raise ValueError(
                f"return_quantized_i8=True requires num_nt=1 (bn == I={i_dim}), got bn={bn}"
            )
        req_bn = i_dim
    elif bn is not None:
        req_bn = bn
    elif s_tiles <= W4A8_DUAL_TC_MAX_TILES and i_dim % 256 == 0:
        req_bn = i_dim // 2
    else:
        req_bn = W4A8_GU_BN

    eff_bk, eff_bn = _select_tpu_tile_sizes(
        k_dim, i_dim, group_size,
        bk if bk is not None else W4A8_GU_BK,
        req_bn,
    )
    num_kt = k_dim // eff_bk
    num_nt = i_dim // eff_bn
    if return_split_quantized_i8 and num_nt != 2:
        raise ValueError(
            f"return_split_quantized_i8=True requires num_nt=2, got num_nt={num_nt} (I={i_dim}, bn={eff_bn})"
        )
    if return_quantized_i8 and num_nt != 1:
        raise ValueError(
            f"return_quantized_i8=True requires num_nt=1, got num_nt={num_nt} (I={i_dim}, bn={eff_bn})"
        )

    n_groups_k = k_dim // group_size
    sc_rows = w_gate_sc.shape[-2]
    if sc_rows < n_groups_k or w_up_sc.shape[-2] != sc_rows:
        raise ValueError(
            f"Invalid gate/up scale shapes {w_gate_sc.shape} / {w_up_sc.shape} for K//G={n_groups_k}"
        )
    n_sub = eff_bk // group_size
    use_full_sc = (n_sub % 8 != 0) or (sc_rows != n_groups_k)

    # Flatten to 1D in SMEM so TPU Mosaic doesn't pad trailing dim 16 -> 128 lanes (8x SMEM savings!).
    x_sc_f32 = x_sc.astype(jnp.float32).reshape(-1)  # (S * 16,) in SMEM
    exp_i32 = exp_ids.astype(jnp.int32)  # (S,) in SMEM
    layer_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)

    inv_beta = 1.0 / float(situ_beta)
    inv_lb = (1.0 / float(situ_linear_beta)) if situ_linear_beta > 0.0 else 0.0

    def _accum_tile(x_ref, wg_ref, wgs_ref, wu_ref, wus_ref, acc_g_ref, acc_u_ref, k_idx):
        @pl.when(k_idx == 0)
        def _zero():
            acc_g_ref[...] = jnp.zeros((W4A8_TILE_ROWS, eff_bn), dtype=jnp.float32)
            acc_u_ref[...] = jnp.zeros((W4A8_TILE_ROWS, eff_bn), dtype=jnp.float32)

        x_tile = x_ref[0]       # (16, eff_bk) int8
        wg_tile = wg_ref[0, 0] if is_4d else wg_ref[0]     # (eff_bk, eff_bn) int4
        wgs_tile = wgs_ref[0, 0] if is_4d else wgs_ref[0]  # (sc_rows or n_sub, eff_bn) bf16
        wu_tile = wu_ref[0, 0] if is_4d else wu_ref[0]     # (eff_bk, eff_bn) int4
        wus_tile = wus_ref[0, 0] if is_4d else wus_ref[0]  # (sc_rows or n_sub, eff_bn) bf16

        acc_g = acc_g_ref[...]
        acc_u = acc_u_ref[...]
        for g in range(n_sub):
            ks = g * group_size
            ke = ks + group_size
            xk = x_tile[:, ks:ke]
            wg_i8 = wg_tile[ks:ke, :].astype(jnp.int8)
            wu_i8 = wu_tile[ks:ke, :].astype(jnp.int8)
            dg = jax.lax.dot(xk, wg_i8, preferred_element_type=jnp.int32).astype(jnp.float32)
            du = jax.lax.dot(xk, wu_i8, preferred_element_type=jnp.int32).astype(jnp.float32)
            if use_full_sc:
                wgs_row = _pick_scale_row(wgs_tile, k_idx, n_sub, num_kt, g)
                wus_row = _pick_scale_row(wus_tile, k_idx, n_sub, num_kt, g)
            else:
                wgs_row = wgs_tile[g : g + 1, :].astype(jnp.float32)
                wus_row = wus_tile[g : g + 1, :].astype(jnp.float32)
            acc_g = acc_g + dg * wgs_row
            acc_u = acc_u + du * wus_row
        acc_g_ref[...] = acc_g
        acc_u_ref[...] = acc_u

    def _compute_situ_f32(x_sc_smem, s_idx, acc_g_ref, acc_u_ref):
        base = s_idx * W4A8_TILE_ROWS
        row_sc = jnp.stack(
            [x_sc_smem[base + r] for r in range(W4A8_TILE_ROWS)], axis=0
        )[:, None]
        g_val = acc_g_ref[...] * row_sc
        u_val = acc_u_ref[...] * row_sc
        act = (situ_beta * jnp.tanh(g_val * inv_beta)) * jax.nn.sigmoid(g_val)
        if situ_linear_beta > 0.0:
            u_val = situ_linear_beta * jnp.tanh(u_val * inv_lb)
        return act * u_val

    w_spec = (
        pl.BlockSpec((1, 1, eff_bk, eff_bn), lambda s, n, k, x_s, e_s, l_s: (l_s[0], e_s[s], k, n))
        if is_4d
        else pl.BlockSpec((1, eff_bk, eff_bn), lambda s, n, k, x_s, e_s, l_s: (e_s[s], k, n))
    )
    if use_full_sc:
        sc_spec = (
            pl.BlockSpec((1, 1, sc_rows, eff_bn), lambda s, n, k, x_s, e_s, l_s: (l_s[0], e_s[s], 0, n))
            if is_4d
            else pl.BlockSpec((1, sc_rows, eff_bn), lambda s, n, k, x_s, e_s, l_s: (e_s[s], 0, n))
        )
    else:
        sc_spec = (
            pl.BlockSpec((1, 1, n_sub, eff_bn), lambda s, n, k, x_s, e_s, l_s: (l_s[0], e_s[s], k, n))
            if is_4d
            else pl.BlockSpec((1, n_sub, eff_bn), lambda s, n, k, x_s, e_s, l_s: (e_s[s], k, n))
        )
    in_specs = [
        pl.BlockSpec((1, W4A8_TILE_ROWS, eff_bk), lambda s, n, k, x_s, e_s, l_s: (s, 0, k)),
        w_spec,
        sc_spec,
        w_spec,
        sc_spec,
    ]
    scratch_shapes = [
        pltpu.VMEM((W4A8_TILE_ROWS, eff_bn), jnp.float32),
        pltpu.VMEM((W4A8_TILE_ROWS, eff_bn), jnp.float32),
    ]

    dim_sem_3d = (
        ("arbitrary", "arbitrary", "arbitrary")
        if (num_active_tiles is not None and _is_tpu_interpret_mode(False))
        else ("parallel", "parallel", "arbitrary")
    )

    s_est = s_tiles if num_active_tiles is None else max(1, s_tiles // 2)
    gu_w_bytes = s_est * k_dim * i_dim  # 2x int4 (0.5 B each) for gate + up
    gu_sc_bytes = 4 * s_est * sc_rows * i_dim  # 2x bf16 group scales
    gu_x_bytes = s_est * W4A8_TILE_ROWS * k_dim  # int8 activations
    if return_split_quantized_i8:
        gu_out_bytes = s_est * W4A8_TILE_ROWS * (i_dim + 2 * 128 * 4)
    elif return_quantized_i8:
        gu_out_bytes = s_est * W4A8_TILE_ROWS * (i_dim + 128 * 4)
    else:
        gu_out_bytes = 2 * s_est * W4A8_TILE_ROWS * i_dim
    trans_per_elem = 3 if situ_linear_beta > 0.0 else 2
    cost_est = pl.CostEstimate(
        flops=int(4 * s_est * W4A8_TILE_ROWS * k_dim * i_dim),
        transcendentals=int(trans_per_elem * s_est * W4A8_TILE_ROWS * i_dim),
        bytes_accessed=int(gu_w_bytes + gu_sc_bytes + gu_x_bytes + gu_out_bytes),
    )

    if return_split_quantized_i8:
        def kernel_fn_split_i8(
            x_sc_smem,
            exp_smem,
            layer_smem,
            x_ref,
            wg_ref,
            wgs_ref,
            wu_ref,
            wus_ref,
            out_i8_ref,
            out_sc_ref,
            acc_g_ref,
            acc_u_ref,
        ):
            s_idx = pl.program_id(0)
            k_idx = pl.program_id(2)
            _accum_tile(x_ref, wg_ref, wgs_ref, wu_ref, wus_ref, acc_g_ref, acc_u_ref, k_idx)

            @pl.when(k_idx == num_kt - 1)
            def _epilogue_split_i8():
                h_f32 = _compute_situ_f32(x_sc_smem, s_idx, acc_g_ref, acc_u_ref)
                amax = jnp.max(jnp.abs(h_f32), axis=-1)
                h_sc = jnp.where(amax > 0.0, amax / jnp.float32(127.0), jnp.float32(0.0))
                inv_sc = jnp.where(
                    h_sc > 0.0,
                    jnp.float32(1.0) / jnp.maximum(h_sc, jnp.float32(1e-12)),
                    jnp.float32(0.0),
                )
                h_i8 = jnp.clip(
                    jnp.rint(h_f32 * inv_sc[:, None]),
                    jnp.float32(-127.0),
                    jnp.float32(127.0),
                ).astype(jnp.int8)
                out_i8_ref[0] = h_i8
                out_sc_ref[0, 0] = jnp.broadcast_to(h_sc[:, None], (W4A8_TILE_ROWS, 128))

        def _launch_split_i8(grid_s):
            h_i8, h_sc_pad = pl.pallas_call(
                kernel_fn_split_i8,
                out_shape=(
                    jax.ShapeDtypeStruct((s_tiles, W4A8_TILE_ROWS, i_dim), jnp.int8),
                    jax.ShapeDtypeStruct((s_tiles, 2, W4A8_TILE_ROWS, 128), jnp.float32),
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(grid_s, num_nt, num_kt),
                    in_specs=in_specs,
                    out_specs=(
                        pl.BlockSpec(
                            (1, W4A8_TILE_ROWS, eff_bn),
                            lambda s, n, k, x_s, e_s, l_s: (s, 0, n),
                        ),
                        pl.BlockSpec(
                            (1, 1, W4A8_TILE_ROWS, 128),
                            lambda s, n, k, x_s, e_s, l_s: (s, n, 0, 0),
                        ),
                    ),
                    scratch_shapes=scratch_shapes,
                ),
                cost_estimate=cost_est,
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=dim_sem_3d,
                ),
            )(x_sc_f32, exp_i32, layer_arr, x_i8, w_gate_i4, w_gate_sc, w_up_i4, w_up_sc)
            return h_i8, h_sc_pad[:, :, :, 0]

        with _fused_interpret_mesh_ctx():
            if num_active_tiles is None:
                return _launch_split_i8(s_tiles)
            n_act = jnp.asarray(num_active_tiles, dtype=jnp.int32)
            return jax.lax.cond(
                n_act > 0,
                lambda _: _launch_split_i8(jnp.maximum(n_act, 1)),
                lambda _: (
                    jnp.zeros((s_tiles, W4A8_TILE_ROWS, i_dim), dtype=jnp.int8),
                    jnp.zeros((s_tiles, 2, W4A8_TILE_ROWS), dtype=jnp.float32),
                ),
                None,
            )

    if return_quantized_i8:
        def kernel_fn_i8(
            x_sc_smem,
            exp_smem,
            layer_smem,
            x_ref,
            wg_ref,
            wgs_ref,
            wu_ref,
            wus_ref,
            out_i8_ref,
            out_sc_ref,
            acc_g_ref,
            acc_u_ref,
        ):
            s_idx = pl.program_id(0)
            k_idx = pl.program_id(2)
            _accum_tile(x_ref, wg_ref, wgs_ref, wu_ref, wus_ref, acc_g_ref, acc_u_ref, k_idx)

            @pl.when(k_idx == num_kt - 1)
            def _epilogue_i8():
                h_f32 = _compute_situ_f32(x_sc_smem, s_idx, acc_g_ref, acc_u_ref)
                amax = jnp.max(jnp.abs(h_f32), axis=-1)
                h_sc = jnp.where(amax > 0.0, amax / jnp.float32(127.0), jnp.float32(0.0))
                inv_sc = jnp.where(
                    h_sc > 0.0,
                    jnp.float32(1.0) / jnp.maximum(h_sc, jnp.float32(1e-12)),
                    jnp.float32(0.0),
                )
                h_i8 = jnp.clip(
                    jnp.rint(h_f32 * inv_sc[:, None]),
                    jnp.float32(-127.0),
                    jnp.float32(127.0),
                ).astype(jnp.int8)
                out_i8_ref[0] = h_i8
                out_sc_ref[0] = jnp.broadcast_to(h_sc[:, None], (W4A8_TILE_ROWS, 128))

        def _launch_i8(grid_s):
            h_i8, h_sc_pad = pl.pallas_call(
                kernel_fn_i8,
                out_shape=(
                    jax.ShapeDtypeStruct((s_tiles, W4A8_TILE_ROWS, i_dim), jnp.int8),
                    jax.ShapeDtypeStruct((s_tiles, W4A8_TILE_ROWS, 128), jnp.float32),
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(grid_s, num_nt, num_kt),
                    in_specs=in_specs,
                    out_specs=(
                        pl.BlockSpec(
                            (1, W4A8_TILE_ROWS, eff_bn),
                            lambda s, n, k, x_s, e_s, l_s: (s, 0, n),
                        ),
                        pl.BlockSpec(
                            (1, W4A8_TILE_ROWS, 128),
                            lambda s, n, k, x_s, e_s, l_s: (s, 0, 0),
                        ),
                    ),
                    scratch_shapes=scratch_shapes,
                ),
                cost_estimate=cost_est,
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=dim_sem_3d,
                ),
            )(x_sc_f32, exp_i32, layer_arr, x_i8, w_gate_i4, w_gate_sc, w_up_i4, w_up_sc)
            return h_i8, h_sc_pad[:, :, 0]

        with _fused_interpret_mesh_ctx():
            if num_active_tiles is None:
                return _launch_i8(s_tiles)
            n_act = jnp.asarray(num_active_tiles, dtype=jnp.int32)
            return jax.lax.cond(
                n_act > 0,
                lambda _: _launch_i8(jnp.maximum(n_act, 1)),
                lambda _: (
                    jnp.zeros((s_tiles, W4A8_TILE_ROWS, i_dim), dtype=jnp.int8),
                    jnp.zeros((s_tiles, W4A8_TILE_ROWS), dtype=jnp.float32),
                ),
                None,
            )

    def kernel_fn(
        x_sc_smem,
        exp_smem,
        layer_smem,
        x_ref,
        wg_ref,
        wgs_ref,
        wu_ref,
        wus_ref,
        out_ref,
        acc_g_ref,
        acc_u_ref,
    ):
        s_idx = pl.program_id(0)
        k_idx = pl.program_id(2)
        _accum_tile(x_ref, wg_ref, wgs_ref, wu_ref, wus_ref, acc_g_ref, acc_u_ref, k_idx)

        @pl.when(k_idx == num_kt - 1)
        def _epilogue():
            out_ref[0] = _compute_situ_f32(
                x_sc_smem, s_idx, acc_g_ref, acc_u_ref
            ).astype(jnp.bfloat16)

    def _launch(grid_s):
        return pl.pallas_call(
            kernel_fn,
            out_shape=jax.ShapeDtypeStruct((s_tiles, W4A8_TILE_ROWS, i_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(grid_s, num_nt, num_kt),
                in_specs=in_specs,
                out_specs=pl.BlockSpec(
                    (1, W4A8_TILE_ROWS, eff_bn),
                    lambda s, n, k, x_s, e_s, l_s: (s, 0, n),
                ),
                scratch_shapes=scratch_shapes,
            ),
            cost_estimate=cost_est,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=dim_sem_3d,
            ),
        )(x_sc_f32, exp_i32, layer_arr, x_i8, w_gate_i4, w_gate_sc, w_up_i4, w_up_sc)

    with _fused_interpret_mesh_ctx():
        if num_active_tiles is None:
            return _launch(s_tiles)
        n_act = jnp.asarray(num_active_tiles, dtype=jnp.int32)
        return jax.lax.cond(
            n_act > 0,
            lambda _: _launch(jnp.maximum(n_act, 1)),
            lambda _: jnp.zeros((s_tiles, W4A8_TILE_ROWS, i_dim), dtype=jnp.bfloat16),
            None,
        )


def w4a8_moe_down_rw_pallas(
    h_i8: jax.Array,
    h_sc_rw: jax.Array,
    exp_ids: jax.Array,
    w_down_i4: jax.Array,
    w_down_sc: jax.Array,
    *,
    layer_idx: jax.Array | int | None = None,
    num_active_tiles: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    bk: int | None = None,
    bn: int | None = None,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Pallas TPU v5p-8 W4A8 Down+RouterWeight kernel (`2,042.5 GB/s` = `73.9%` HBM3).

    Accepts either 3D `(E_loc, I, D)` per-layer weights (`layer_idx=None`) OR 4D
    `(L, E_loc, I, D)` stacked weights with `layer_idx` (zero-copy direct HBM DMA inside `lax.scan`!),
    `h_sc_rw` of shape `(S, 16)` or paired split `(S, 2, 16)`, and `G=96` or `G=128` scales.
    """
    is_4d = w_down_i4.ndim == 4
    if is_4d and layer_idx is None:
        raise ValueError("layer_idx must be provided when w_down_i4 is 4D (L, E_loc, I, D)")
    if use_pallas is None:
        use_pallas = _is_tpu_backend()
    if not use_pallas:
        wd = w_down_i4[layer_idx] if is_4d else w_down_i4
        wds = w_down_sc[layer_idx] if is_4d else w_down_sc
        return w4a8_moe_down_rw_ref(
            h_i8, h_sc_rw, exp_ids, wd, wds, group_size=group_size
        )

    s_tiles, tile_r, i_dim = h_i8.shape
    d_dim = w_down_i4.shape[-1]
    if tile_r != W4A8_TILE_ROWS:
        raise ValueError(f"Expected tile_r={W4A8_TILE_ROWS}, got {tile_r}")
    if h_sc_rw.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (S, 16) or 3D (S, splits, 16) h_sc_rw, got {h_sc_rw.shape}")

    is_split_sc = h_sc_rw.ndim == 3
    if is_split_sc:
        num_splits = h_sc_rw.shape[1]
        if h_sc_rw.shape != (s_tiles, num_splits, W4A8_TILE_ROWS) or i_dim % num_splits != 0:
            raise ValueError(
                f"Invalid split h_sc_rw shape {h_sc_rw.shape} for (S={s_tiles}, I={i_dim})"
            )
        split_width = i_dim // num_splits
        if bk is None:
            req_bk = split_width
        else:
            if split_width % bk != 0:
                raise ValueError(f"bk={bk} must divide split_width={split_width}")
            req_bk = bk
    else:
        num_splits = 1
        req_bk = bk if bk is not None else W4A8_DN_BK

    if bn is not None:
        req_bn = bn
    elif is_split_sc or s_tiles <= W4A8_DUAL_TC_MAX_TILES:
        # Real-silicon v5p-8 sweep winner: bn=2304 (num_nt=2, exact 2 TensorCores on D=4608)
        # beats bn=1152 by -8.78 ms on B=24 and -73.98 ms on Q=2048 prefill!
        if d_dim % 2304 == 0 and d_dim > 2304:
            req_bn = 2304
        elif d_dim % 1152 == 0 and d_dim > 1152:
            req_bn = 1152
        elif d_dim % 256 == 0:
            req_bn = d_dim // 2
        else:
            req_bn = W4A8_DN_BN
    else:
        req_bn = W4A8_DN_BN

    eff_bk, eff_bn = _select_tpu_tile_sizes(i_dim, d_dim, group_size, req_bk, req_bn)
    num_kt = i_dim // eff_bk
    num_nt = d_dim // eff_bn
    if is_split_sc and (num_kt % num_splits != 0):
        raise ValueError(f"num_kt={num_kt} must be a multiple of num_splits={num_splits}")
    kt_per_split = num_kt // num_splits

    n_groups_i = i_dim // group_size
    sc_rows = w_down_sc.shape[-2]
    if sc_rows < n_groups_i:
        raise ValueError(
            f"Invalid down scale shape {w_down_sc.shape} for I//G={n_groups_i}"
        )
    n_sub = eff_bk // group_size
    use_full_sc = (n_sub % 8 != 0) or (sc_rows != n_groups_i)

    # Flatten to 1D in SMEM so TPU Mosaic doesn't pad trailing dim 16 -> 128 lanes (8x SMEM savings;
    # prevents >1 MiB SMEM overflow at Q=2048/4096 prefill where S > 1024!).
    h_sc_f32 = h_sc_rw.astype(jnp.float32).reshape(-1)  # (S * splits * 16,) in SMEM
    exp_i32 = exp_ids.astype(jnp.int32)     # (S,) in SMEM
    layer_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)

    def kernel_fn(
        h_sc_smem,
        exp_smem,
        layer_smem,
        h_ref,
        wd_ref,
        wds_ref,
        out_ref,
        acc_ref,
    ):
        s_idx = pl.program_id(0)
        k_idx = pl.program_id(2)

        @pl.when(k_idx == 0)
        def _zero():
            acc_ref[...] = jnp.zeros((W4A8_TILE_ROWS, eff_bn), dtype=jnp.float32)

        h_tile = h_ref[0]       # (16, eff_bk) int8
        wd_tile = wd_ref[0, 0] if is_4d else wd_ref[0]     # (eff_bk, eff_bn) int4
        wds_tile = wds_ref[0, 0] if is_4d else wds_ref[0]  # (sc_rows or n_sub, eff_bn) bf16

        if is_split_sc:
            partial = jnp.zeros((W4A8_TILE_ROWS, eff_bn), dtype=jnp.float32)
            for g in range(n_sub):
                ks = g * group_size
                ke = ks + group_size
                hk = h_tile[:, ks:ke]
                wd_i8 = wd_tile[ks:ke, :].astype(jnp.int8)
                dd = jax.lax.dot(hk, wd_i8, preferred_element_type=jnp.int32).astype(jnp.float32)
                wds_row = (
                    _pick_scale_row(wds_tile, k_idx, n_sub, num_kt, g)
                    if use_full_sc
                    else wds_tile[g : g + 1, :].astype(jnp.float32)
                )
                partial = partial + dd * wds_row
            split_idx = k_idx if kt_per_split == 1 else (k_idx // kt_per_split)
            base = (s_idx * num_splits + split_idx) * W4A8_TILE_ROWS
            row_sc = jnp.stack(
                [h_sc_smem[base + r] for r in range(W4A8_TILE_ROWS)], axis=0
            )[:, None]
            acc_ref[...] = acc_ref[...] + partial * row_sc

            @pl.when(k_idx == num_kt - 1)
            def _epilogue_split():
                out_ref[0] = acc_ref[...].astype(jnp.bfloat16)
        else:
            acc = acc_ref[...]
            for g in range(n_sub):
                ks = g * group_size
                ke = ks + group_size
                hk = h_tile[:, ks:ke]
                wd_i8 = wd_tile[ks:ke, :].astype(jnp.int8)
                dd = jax.lax.dot(hk, wd_i8, preferred_element_type=jnp.int32).astype(jnp.float32)
                wds_row = (
                    _pick_scale_row(wds_tile, k_idx, n_sub, num_kt, g)
                    if use_full_sc
                    else wds_tile[g : g + 1, :].astype(jnp.float32)
                )
                acc = acc + dd * wds_row
            acc_ref[...] = acc

            @pl.when(k_idx == num_kt - 1)
            def _epilogue():
                base = s_idx * W4A8_TILE_ROWS
                row_sc = jnp.stack(
                    [h_sc_smem[base + r] for r in range(W4A8_TILE_ROWS)], axis=0
                )[:, None]
                out_ref[0] = (acc_ref[...] * row_sc).astype(jnp.bfloat16)

    wd_spec = (
        pl.BlockSpec((1, 1, eff_bk, eff_bn), lambda s, n, k, h_s, e_s, l_s: (l_s[0], e_s[s], k, n))
        if is_4d
        else pl.BlockSpec((1, eff_bk, eff_bn), lambda s, n, k, h_s, e_s, l_s: (e_s[s], k, n))
    )
    if use_full_sc:
        wds_spec = (
            pl.BlockSpec((1, 1, sc_rows, eff_bn), lambda s, n, k, h_s, e_s, l_s: (l_s[0], e_s[s], 0, n))
            if is_4d
            else pl.BlockSpec((1, sc_rows, eff_bn), lambda s, n, k, h_s, e_s, l_s: (e_s[s], 0, n))
        )
    else:
        wds_spec = (
            pl.BlockSpec((1, 1, n_sub, eff_bn), lambda s, n, k, h_s, e_s, l_s: (l_s[0], e_s[s], k, n))
            if is_4d
            else pl.BlockSpec((1, n_sub, eff_bn), lambda s, n, k, h_s, e_s, l_s: (e_s[s], k, n))
        )

    dim_sem_3d = (
        ("arbitrary", "arbitrary", "arbitrary")
        if (num_active_tiles is not None and _is_tpu_interpret_mode(False))
        else ("parallel", "parallel", "arbitrary")
    )

    s_est = s_tiles if num_active_tiles is None else max(1, s_tiles // 2)
    dn_w_bytes = (s_est * i_dim * d_dim) // 2  # int4 (0.5 B)
    dn_sc_bytes = 2 * s_est * sc_rows * d_dim  # bf16 group scales
    dn_h_bytes = s_est * W4A8_TILE_ROWS * i_dim  # int8 hidden activations
    dn_out_bytes = 2 * s_est * W4A8_TILE_ROWS * d_dim  # bf16 output
    cost_est = pl.CostEstimate(
        flops=int(2 * s_est * W4A8_TILE_ROWS * i_dim * d_dim),
        transcendentals=0,
        bytes_accessed=int(dn_w_bytes + dn_sc_bytes + dn_h_bytes + dn_out_bytes),
    )

    def _launch(grid_s):
        return pl.pallas_call(
            kernel_fn,
            out_shape=jax.ShapeDtypeStruct((s_tiles, W4A8_TILE_ROWS, d_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(grid_s, num_nt, num_kt),
                in_specs=[
                    pl.BlockSpec((1, W4A8_TILE_ROWS, eff_bk), lambda s, n, k, h_s, e_s, l_s: (s, 0, k)),
                    wd_spec,
                    wds_spec,
                ],
                out_specs=pl.BlockSpec((1, W4A8_TILE_ROWS, eff_bn), lambda s, n, k, h_s, e_s, l_s: (s, 0, n)),
                scratch_shapes=[pltpu.VMEM((W4A8_TILE_ROWS, eff_bn), jnp.float32)],
            ),
            cost_estimate=cost_est,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=dim_sem_3d,
            ),
        )(h_sc_f32, exp_i32, layer_arr, h_i8, w_down_i4, w_down_sc)

    with _fused_interpret_mesh_ctx():
        if num_active_tiles is None:
            return _launch(s_tiles)
        n_act = jnp.asarray(num_active_tiles, dtype=jnp.int32)
        return jax.lax.cond(
            n_act > 0,
            lambda _: _launch(jnp.maximum(n_act, 1)),
            lambda _: jnp.zeros((s_tiles, W4A8_TILE_ROWS, d_dim), dtype=jnp.bfloat16),
            None,
        )


def w4a8_moe_fused_ffn_pallas(
    x_i8: jax.Array,
    x_sc: jax.Array,
    tile_rw: jax.Array,
    exp_ids: jax.Array,
    w_gate_i4: jax.Array,
    w_gate_sc: jax.Array,
    w_up_i4: jax.Array,
    w_up_sc: jax.Array,
    w_down_i4: jax.Array,
    w_down_sc: jax.Array,
    *,
    layer_idx: jax.Array | int | None = None,
    num_active_tiles: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    bk: int | None = None,
    bi: int | None = None,
    bn: int | None = None,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    use_pallas: bool | None = None,
    interpret: bool | pltpu.InterpretParams = False,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
    """Fused single-kernel TPU v5p W4A8 MoE Gate+Up+SiTU+INT8-Quant+Down+RW (`(S, 16, D) bf16`).

    Eliminates the HBM round-trip, XLA re-quantization barrier, and second Pallas launch
    between `gate_up` and `down` by keeping the tiny `(16, I)` intermediate (`36 KiB` at
    `I=2304`) 100% resident in VMEM across two double-buffered `pltpu.emit_pipeline` stages:
      - Stage 1: stream `w_gate` + `w_up` (+ scales) over `K // bk` into VMEM, dot with `x_i8`.
      - Stage 2: exact FP32 SiTU + per-row dynamic symmetric INT8 quantization in VMEM.
      - Stage 3: stream `w_down` (+ scales) over `(D // bn, I // bi)`, dot with VMEM `h_i8`,
        apply `h_sc * tile_rw`, and write `(16, D)` BF16 output directly to `out_ref`.

    Supports both 3D `(E_loc, ...)` and 4D `(L, E_loc, ...)` stacked weights (`layer_idx`).
    """
    is_4d = w_gate_i4.ndim == 4
    if is_4d and layer_idx is None:
        raise ValueError("layer_idx must be provided when weights are 4D (L, E_loc, ...)")
    if use_pallas is None:
        use_pallas = _is_tpu_backend()
    if not use_pallas:
        wg = w_gate_i4[layer_idx] if is_4d else w_gate_i4
        wgs = w_gate_sc[layer_idx] if is_4d else w_gate_sc
        wu = w_up_i4[layer_idx] if is_4d else w_up_i4
        wus = w_up_sc[layer_idx] if is_4d else w_up_sc
        wd = w_down_i4[layer_idx] if is_4d else w_down_i4
        wds = w_down_sc[layer_idx] if is_4d else w_down_sc
        h_i8, h_sc = w4a8_moe_gate_up_situ_ref(
            x_i8, x_sc, exp_ids, wg, wgs, wu, wus,
            group_size=group_size,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            return_quantized_i8=True,
        )
        h_sc_rw = h_sc * tile_rw.astype(jnp.float32)
        return w4a8_moe_down_rw_ref(h_i8, h_sc_rw, exp_ids, wd, wds, group_size=group_size)

    s_tiles, tile_r, k_dim = x_i8.shape
    i_dim = w_gate_i4.shape[-1]
    d_dim = w_down_i4.shape[-1]
    if tile_r != W4A8_TILE_ROWS:
        raise ValueError(f"Expected tile_r={W4A8_TILE_ROWS}, got {tile_r}")

    eff_bk, eff_gu_n = _select_tpu_tile_sizes(
        k_dim,
        i_dim,
        group_size,
        bk if bk is not None else W4A8_FUSED_BK,
        i_dim,
    )
    if eff_gu_n != i_dim:
        raise ValueError(f"Fused FFN requires full I={i_dim} in VMEM, got eff_gu_n={eff_gu_n}")

    if bn is not None:
        req_bn = bn
    elif d_dim % W4A8_FUSED_BN == 0:
        req_bn = W4A8_FUSED_BN
    elif d_dim % 1152 == 0:
        req_bn = 1152
    elif d_dim % 256 == 0 and d_dim > 256:
        req_bn = d_dim // 2
    else:
        req_bn = d_dim

    eff_bi, eff_bn = _select_tpu_tile_sizes(
        i_dim,
        d_dim,
        group_size,
        bi if bi is not None else W4A8_FUSED_BI,
        req_bn,
    )

    num_kt = k_dim // eff_bk
    num_it = i_dim // eff_bi
    num_nt = d_dim // eff_bn
    n_sub_k = eff_bk // group_size
    n_sub_i = eff_bi // group_size
    n_groups_k = k_dim // group_size
    n_groups_i = i_dim // group_size
    wgs_rows = w_gate_sc.shape[-2]
    wds_rows = w_down_sc.shape[-2]
    if wgs_rows < n_groups_k or w_up_sc.shape[-2] != wgs_rows or wds_rows < n_groups_i:
        raise ValueError(
            f"Invalid scale shapes {w_gate_sc.shape} / {w_up_sc.shape} / {w_down_sc.shape}"
        )
    use_full_sc_k = (n_sub_k % 8 != 0) or (wgs_rows != n_groups_k)
    use_full_sc_i = (n_sub_i % 8 != 0) or (wds_rows != n_groups_i)

    x_sc_f32 = x_sc.astype(jnp.float32)    # (S, 16) in SMEM
    rw_f32 = tile_rw.astype(jnp.float32)   # (S, 16) in SMEM
    exp_i32 = exp_ids.astype(jnp.int32)    # (S,) in SMEM
    layer_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)

    inv_beta = 1.0 / float(situ_beta)
    inv_lb = (1.0 / float(situ_linear_beta)) if situ_linear_beta > 0.0 else 0.0

    def kernel_fn(
        x_sc_smem,
        rw_smem,
        exp_smem,
        layer_smem,
        x_ref,
        wg_hbm,
        wgs_hbm,
        wu_hbm,
        wus_hbm,
        wd_hbm,
        wds_hbm,
        out_ref,
        acc_g_ref,
        acc_u_ref,
        h_i8_ref,
        h_sc_rw_ref,
        acc_d_ref,
    ):
        s_idx = pl.program_id(0)
        e_idx = exp_smem[s_idx]
        l_idx = layer_smem[0]

        # ---- Stage 1: Double-buffered Gate+Up accumulation over K // eff_bk ----
        def stage1_body(wg_ref, wgs_ref, wu_ref, wus_ref):
            k_idx = pl.program_id(0)

            @pl.when(k_idx == 0)
            def _zero_gu():
                acc_g_ref[...] = jnp.zeros((W4A8_TILE_ROWS, i_dim), dtype=jnp.float32)
                acc_u_ref[...] = jnp.zeros((W4A8_TILE_ROWS, i_dim), dtype=jnp.float32)

            wg_tile = wg_ref[0, 0] if is_4d else wg_ref[0]       # (eff_bk, I) int4
            wgs_tile = wgs_ref[0, 0] if is_4d else wgs_ref[0]    # (wgs_rows or n_sub_k, I) bf16
            wu_tile = wu_ref[0, 0] if is_4d else wu_ref[0]       # (eff_bk, I) int4
            wus_tile = wus_ref[0, 0] if is_4d else wus_ref[0]    # (wgs_rows or n_sub_k, I) bf16
            x_tile = x_ref[0, :, pl.ds(k_idx * eff_bk, eff_bk)]  # (16, eff_bk) int8

            acc_g = acc_g_ref[...]
            acc_u = acc_u_ref[...]
            for g in range(n_sub_k):
                ks = g * group_size
                ke = ks + group_size
                xk = x_tile[:, ks:ke]
                wg_i8 = wg_tile[ks:ke, :].astype(jnp.int8)
                wu_i8 = wu_tile[ks:ke, :].astype(jnp.int8)
                dg = jax.lax.dot(xk, wg_i8, preferred_element_type=jnp.int32).astype(jnp.float32)
                du = jax.lax.dot(xk, wu_i8, preferred_element_type=jnp.int32).astype(jnp.float32)
                if use_full_sc_k:
                    wgs_row = _pick_scale_row(wgs_tile, k_idx, n_sub_k, num_kt, g)
                    wus_row = _pick_scale_row(wus_tile, k_idx, n_sub_k, num_kt, g)
                else:
                    wgs_row = wgs_tile[g : g + 1, :].astype(jnp.float32)
                    wus_row = wus_tile[g : g + 1, :].astype(jnp.float32)
                acc_g = acc_g + dg * wgs_row
                acc_u = acc_u + du * wus_row
            acc_g_ref[...] = acc_g
            acc_u_ref[...] = acc_u

        w1_spec = (
            pl.BlockSpec((1, 1, eff_bk, i_dim), lambda k: (l_idx, e_idx, k, 0))
            if is_4d
            else pl.BlockSpec((1, eff_bk, i_dim), lambda k: (e_idx, k, 0))
        )
        if use_full_sc_k:
            sc1_spec = (
                pl.BlockSpec((1, 1, wgs_rows, i_dim), lambda k: (l_idx, e_idx, 0, 0))
                if is_4d
                else pl.BlockSpec((1, wgs_rows, i_dim), lambda k: (e_idx, 0, 0))
            )
        else:
            sc1_spec = (
                pl.BlockSpec((1, 1, n_sub_k, i_dim), lambda k: (l_idx, e_idx, k, 0))
                if is_4d
                else pl.BlockSpec((1, n_sub_k, i_dim), lambda k: (e_idx, k, 0))
            )
        pltpu.emit_pipeline(
            stage1_body,
            grid=(num_kt,),
            in_specs=(w1_spec, sc1_spec, w1_spec, sc1_spec),
            out_specs=(),
        )(wg_hbm, wgs_hbm, wu_hbm, wus_hbm)

        # ---- Stage 2: Exact FP32 SiTU + dynamic symmetric INT8 quant in VMEM ----
        row_sc = jnp.stack(
            [x_sc_smem[s_idx, r] for r in range(W4A8_TILE_ROWS)], axis=0
        )[:, None]
        g_val = acc_g_ref[...] * row_sc
        u_val = acc_u_ref[...] * row_sc
        act = (situ_beta * jnp.tanh(g_val * inv_beta)) * jax.nn.sigmoid(g_val)
        if situ_linear_beta > 0.0:
            u_val = situ_linear_beta * jnp.tanh(u_val * inv_lb)
        h_f32 = act * u_val

        amax = jnp.max(jnp.abs(h_f32), axis=-1)
        h_sc = jnp.where(amax > 0.0, amax / jnp.float32(127.0), jnp.float32(0.0))
        inv_sc = jnp.where(
            h_sc > 0.0,
            jnp.float32(1.0) / jnp.maximum(h_sc, jnp.float32(1e-12)),
            jnp.float32(0.0),
        )
        h_i8_ref[...] = jnp.clip(
            jnp.rint(h_f32 * inv_sc[:, None]),
            jnp.float32(-127.0),
            jnp.float32(127.0),
        ).astype(jnp.int8)
        row_rw = jnp.stack(
            [rw_smem[s_idx, r] for r in range(W4A8_TILE_ROWS)], axis=0
        )
        h_sc_rw_ref[...] = jnp.broadcast_to((h_sc * row_rw)[:, None], (W4A8_TILE_ROWS, 128))

        # ---- Stage 3: Double-buffered Down+RW projection over (D // eff_bn, I // eff_bi) ----
        def stage3_body(wd_ref, wds_ref):
            n_idx = pl.program_id(0)
            i_idx = pl.program_id(1)

            @pl.when(i_idx == 0)
            def _zero_d():
                acc_d_ref[...] = jnp.zeros((W4A8_TILE_ROWS, eff_bn), dtype=jnp.float32)

            wd_tile = wd_ref[0, 0] if is_4d else wd_ref[0]       # (eff_bi, eff_bn) int4
            wds_tile = wds_ref[0, 0] if is_4d else wds_ref[0]    # (wds_rows or n_sub_i, eff_bn) bf16
            h_tile = h_i8_ref[:, pl.ds(i_idx * eff_bi, eff_bi)]  # (16, eff_bi) int8

            acc_d = acc_d_ref[...]
            for g in range(n_sub_i):
                ks = g * group_size
                ke = ks + group_size
                hk = h_tile[:, ks:ke]
                wd_i8 = wd_tile[ks:ke, :].astype(jnp.int8)
                dd = jax.lax.dot(hk, wd_i8, preferred_element_type=jnp.int32).astype(jnp.float32)
                wds_row = (
                    _pick_scale_row(wds_tile, i_idx, n_sub_i, num_it, g)
                    if use_full_sc_i
                    else wds_tile[g : g + 1, :].astype(jnp.float32)
                )
                acc_d = acc_d + dd * wds_row
            acc_d_ref[...] = acc_d

            @pl.when(i_idx == num_it - 1)
            def _store_d():
                row_srw = h_sc_rw_ref[:, 0:1]
                out_ref[0, :, pl.ds(n_idx * eff_bn, eff_bn)] = (
                    acc_d_ref[...] * row_srw
                ).astype(jnp.bfloat16)

        wd_spec = (
            pl.BlockSpec((1, 1, eff_bi, eff_bn), lambda n, i: (l_idx, e_idx, i, n))
            if is_4d
            else pl.BlockSpec((1, eff_bi, eff_bn), lambda n, i: (e_idx, i, n))
        )
        if use_full_sc_i:
            wds_spec = (
                pl.BlockSpec((1, 1, wds_rows, eff_bn), lambda n, i: (l_idx, e_idx, 0, n))
                if is_4d
                else pl.BlockSpec((1, wds_rows, eff_bn), lambda n, i: (e_idx, 0, n))
            )
        else:
            wds_spec = (
                pl.BlockSpec((1, 1, n_sub_i, eff_bn), lambda n, i: (l_idx, e_idx, i, n))
                if is_4d
                else pl.BlockSpec((1, n_sub_i, eff_bn), lambda n, i: (e_idx, i, n))
            )
        pltpu.emit_pipeline(
            stage3_body,
            grid=(num_nt, num_it),
            in_specs=(wd_spec, wds_spec),
            out_specs=(),
        )(wd_hbm, wds_hbm)

    s_est = s_tiles if num_active_tiles is None else max(1, s_tiles // 2)
    gu_w_bytes = s_est * k_dim * i_dim
    gu_sc_bytes = 4 * s_est * wgs_rows * i_dim
    dn_w_bytes = (s_est * i_dim * d_dim) // 2
    dn_sc_bytes = 2 * s_est * wds_rows * d_dim
    x_bytes = s_est * W4A8_TILE_ROWS * k_dim
    y_bytes = 2 * s_est * W4A8_TILE_ROWS * d_dim
    trans_per_elem = 3 if situ_linear_beta > 0.0 else 2
    cost_est = pl.CostEstimate(
        flops=int(s_est * W4A8_TILE_ROWS * (4 * k_dim * i_dim + 2 * i_dim * d_dim)),
        transcendentals=int(trans_per_elem * s_est * W4A8_TILE_ROWS * i_dim),
        bytes_accessed=int(
            gu_w_bytes + gu_sc_bytes + dn_w_bytes + dn_sc_bytes + x_bytes + y_bytes
        ),
    )

    # Real TPU & AOT always use ("parallel",) for dual-TensorCore tile execution.
    # JAX's CPU interpret mode cannot randomize a dynamic traced grid dim under ("parallel",),
    # so fall back to ("arbitrary",) only when interpreting a dynamic `num_active_tiles` grid.
    dim_sem = (
        ("arbitrary",)
        if (num_active_tiles is not None and _is_tpu_interpret_mode(interpret))
        else ("parallel",)
    )
    cparams = (
        pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vmem_limit_bytes,
        )
        if vmem_limit_bytes is not None
        else pltpu.CompilerParams(dimension_semantics=dim_sem)
    )

    def _launch(grid_s):
        return pl.pallas_call(
            kernel_fn,
            out_shape=jax.ShapeDtypeStruct((s_tiles, W4A8_TILE_ROWS, d_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4,
                grid=(grid_s,),
                in_specs=[
                    pl.BlockSpec((1, W4A8_TILE_ROWS, k_dim), lambda s, *_: (s, 0, 0)),
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY),
                ],
                out_specs=pl.BlockSpec((1, W4A8_TILE_ROWS, d_dim), lambda s, *_: (s, 0, 0)),
                scratch_shapes=[
                    pltpu.VMEM((W4A8_TILE_ROWS, i_dim), jnp.float32),
                    pltpu.VMEM((W4A8_TILE_ROWS, i_dim), jnp.float32),
                    pltpu.VMEM((W4A8_TILE_ROWS, i_dim), jnp.int8),
                    pltpu.VMEM((W4A8_TILE_ROWS, 128), jnp.float32),
                    pltpu.VMEM((W4A8_TILE_ROWS, eff_bn), jnp.float32),
                ],
            ),
            cost_estimate=cost_est,
            compiler_params=cparams,
            interpret=interpret,
        )(
            x_sc_f32,
            rw_f32,
            exp_i32,
            layer_arr,
            x_i8,
            w_gate_i4,
            w_gate_sc,
            w_up_i4,
            w_up_sc,
            w_down_i4,
            w_down_sc,
        )

    with _fused_interpret_mesh_ctx():
        if num_active_tiles is None:
            return _launch(s_tiles)
        n_act = jnp.asarray(num_active_tiles, dtype=jnp.int32)
        return jax.lax.cond(
            n_act > 0,
            lambda _: _launch(jnp.maximum(n_act, 1)),
            lambda _: jnp.zeros((s_tiles, W4A8_TILE_ROWS, d_dim), dtype=jnp.bfloat16),
            None,
        )


# ---------------------------------------------------------------------------
# EP=4 Ragged Expert Tile Packer & Full MoE Forward (decode, verify-8, prefill)
# ---------------------------------------------------------------------------
def _pack_ep_ragged_tiles_impl(
    x_i8: jax.Array,
    x_sc: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    chip_rank: jax.Array | int,
    experts_per_chip: int = 96,
    max_tiles: int = 64,
    tile_rows: int = W4A8_TILE_ROWS,
    return_inv: bool = False,
):
    n_tok, _ = x_i8.shape
    k_top = topk_ids.shape[1]
    n_assign = n_tok * k_top

    flat_tok = jnp.repeat(jnp.arange(n_tok, dtype=jnp.int32), k_top)
    flat_exp = topk_ids.reshape(-1).astype(jnp.int32)
    flat_rw = topk_weights.reshape(-1).astype(jnp.float32)

    exp_lo = jnp.asarray(chip_rank, dtype=jnp.int32) * experts_per_chip
    exp_hi = exp_lo + experts_per_chip
    # Exclude zero-weight padded batch tokens BEFORE counting/packing expert tiles
    # (e.g. B=23 padded to B=24 saves 64 dummy assignments/layer in verify-8!).
    is_local = (flat_rw > 0.0) & (flat_exp >= exp_lo) & (flat_exp < exp_hi)
    local_exp = jnp.where(is_local, flat_exp - exp_lo, experts_per_chip)

    # Sort local assignments by local_exp (invalid entries go to the end with key = E_loc)
    order = jnp.argsort(local_exp, stable=True)
    sorted_exp = local_exp[order]
    sorted_tok = flat_tok[order]
    sorted_rw = flat_rw[order]
    sorted_valid = sorted_exp < experts_per_chip

    # Compute expert-grouped tile ID and within-tile row offset for every sorted assignment!
    # 1. Per-expert counts via bincount (length E_loc + 1; last slot is non-local)
    counts = jnp.zeros((experts_per_chip + 1,), dtype=jnp.int32).at[sorted_exp].add(
        sorted_valid.astype(jnp.int32)
    )
    exp_counts = counts[:experts_per_chip]  # (E_loc,)
    exp_tiles = (exp_counts + tile_rows - 1) // tile_rows  # (E_loc,)
    exp_tile_start = jnp.cumsum(exp_tiles) - exp_tiles     # (E_loc,)
    exp_assign_start = jnp.cumsum(exp_counts) - exp_counts # (E_loc,)

    safe_exp = jnp.minimum(sorted_exp, experts_per_chip - 1)
    rank_in_exp = jnp.arange(n_assign, dtype=jnp.int32) - exp_assign_start[safe_exp]
    tile_idx = exp_tile_start[safe_exp] + (rank_in_exp // tile_rows)
    row_in_tile = rank_in_exp % tile_rows

    # Drop anything beyond max_tiles (safe when max_tiles >= min(E_loc + n_assign // 16, n_assign))
    keep = sorted_valid & (tile_idx < max_tiles)
    flat_dst = jnp.where(keep, tile_idx * tile_rows + row_in_tile, max_tiles * tile_rows)

    buf_slots = max_tiles * tile_rows + 1  # +1 sink slot for masked-out entries
    # Pad unused/invalid tile rows with sink index `n_tok` (never token 0!) to avoid
    # contention on token 0.
    dst_tok = jnp.full((buf_slots,), n_tok, dtype=jnp.int32).at[flat_dst].set(
        jnp.where(keep, sorted_tok, n_tok)
    )[:-1]
    dst_rw = jnp.zeros((buf_slots,), dtype=jnp.float32).at[flat_dst].set(
        jnp.where(keep, sorted_rw, 0.0)
    )[:-1]
    dst_valid = jnp.zeros((buf_slots,), dtype=jnp.bool_).at[flat_dst].set(keep)[:-1]

    # Map each tile s in [0, max_tiles) -> its local expert ID (0 for unused tiles)
    tile_exp_buf = jnp.zeros((max_tiles + 1,), dtype=jnp.int32).at[
        jnp.where(keep, tile_idx, max_tiles)
    ].set(safe_exp)[:-1]

    tile_tok_idx = dst_tok.reshape(max_tiles, tile_rows)
    tile_valid = dst_valid.reshape(max_tiles, tile_rows)
    tile_rw = dst_rw.reshape(max_tiles, tile_rows)

    # Gather quantized activations & scales for each tile row (clamp sink `n_tok` before gather; zero padded rows)
    safe_tok_idx = jnp.minimum(tile_tok_idx, max(n_tok - 1, 0))
    gathered_x = x_i8[safe_tok_idx]  # (S, 16, D)
    tile_x_i8 = jnp.where(tile_valid[:, :, None], gathered_x, jnp.int8(0))
    tile_x_sc = jnp.where(tile_valid, x_sc[safe_tok_idx], jnp.float32(0.0))

    if not return_inv:
        return tile_x_i8, tile_x_sc, tile_rw, tile_exp_buf, tile_tok_idx, tile_valid

    # Exact 1-to-1 inverse slot map `(n_tok, k_top)` via single bijective 1D integer set on `order`!
    inv_raw = (
        jnp.full((n_assign,), -1, dtype=jnp.int32)
        .at[order]
        .set(jnp.where(keep, flat_dst, jnp.int32(-1)))
        .reshape(n_tok, k_top)
    )
    tok_slot_valid = inv_raw >= 0
    tok_slot_idx = jnp.maximum(inv_raw, 0)
    return (
        tile_x_i8,
        tile_x_sc,
        tile_rw,
        tile_exp_buf,
        tile_tok_idx,
        tile_valid,
        tok_slot_idx,
        tok_slot_valid,
    )


def pack_ep_ragged_tiles(
    x_i8: jax.Array,
    x_sc: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    chip_rank: jax.Array | int,
    experts_per_chip: int = 96,
    max_tiles: int = 64,
    tile_rows: int = W4A8_TILE_ROWS,
    return_inv: bool = False,
):
    """Pack tokens routed to local experts `[rank*E_loc, (rank+1)*E_loc)` into `(S, 16, D)` tiles.

    Pure JAX / XLA-traceable (works inside `jax.shard_map` with zero host sync!).
    Multiple tokens routed to the SAME local expert share a single 16-row tile so each
    expert weight matrix is read from HBM3 ONCE per 16 tokens instead of once per token.

    Returns 6-tuple `(tile_x_i8, tile_x_sc, tile_rw, tile_exp_ids, tile_tok_idx, tile_valid)`
    by default (`return_inv=False`), or 8-tuple with `(tok_slot_idx, tok_slot_valid)` when
    `return_inv=True`.
    """
    return _pack_ep_ragged_tiles_impl(
        x_i8,
        x_sc,
        topk_ids,
        topk_weights,
        chip_rank=chip_rank,
        experts_per_chip=experts_per_chip,
        max_tiles=max_tiles,
        tile_rows=tile_rows,
        return_inv=return_inv,
    )


def pack_ep_ragged_tiles_with_inv(
    x_i8: jax.Array,
    x_sc: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    chip_rank: jax.Array | int,
    experts_per_chip: int = 96,
    max_tiles: int = 64,
    tile_rows: int = W4A8_TILE_ROWS,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Pack EP ragged tiles and return exact inverse slot mapping `(tok_slot_idx, tok_slot_valid)`.

    Eliminates dynamic XLA 2D float scatter-add (`.at[flat_tok].add(flat_y)`) at all `n_tok`:
    each `(token t, topk k)` maps to at most one unique destination slot in `[0, max_tiles * 16)`.
    """
    return _pack_ep_ragged_tiles_impl(
        x_i8,
        x_sc,
        topk_ids,
        topk_weights,
        chip_rank=chip_rank,
        experts_per_chip=experts_per_chip,
        max_tiles=max_tiles,
        tile_rows=tile_rows,
        return_inv=True,
    )


def choose_moe_max_tiles(n_tokens: int, k_top: int = 8, experts_per_chip: int = 96) -> int:
    """Upper bound on EP=4 local 16-row tiles needed for `n_tokens` without dropping any token.

    Worst case: every token hits all `k_top` experts on the SAME chip.
      - For `n_tokens == 1`: at most 8 local experts -> `max_tiles = 8` (`~55 us/layer`!)
      - For `n_tokens == 8` (B=1 verify-8): at most `min(64, 96)` -> we can still guarantee
        exactness with `max_tiles = min(n_tokens * k_top, experts_per_chip + (n_tokens * k_top) // 16)`.
    """
    worst_unique = min(n_tokens * k_top, experts_per_chip)
    overflow_tiles = (n_tokens * k_top) // W4A8_TILE_ROWS
    need = min(n_tokens * k_top, worst_unique + overflow_tiles)
    for b in MOE_TILE_BUCKETS:
        if b >= need:
            return b
    return ((need + 31) // 32) * 32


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

    if max_tiles is None:
        max_tiles = choose_moe_max_tiles(n_tok, k_top, experts_per_chip)

    if n_tok <= W4A8_DOT_REDUCE_MAX_TOKENS:
        tile_x_i8, tile_x_sc, tile_rw, tile_exp, tile_tok_idx, tile_valid = pack_ep_ragged_tiles(
            x_i8, x_sc, topk_ids, topk_weights,
            chip_rank=chip_rank,
            experts_per_chip=experts_per_chip,
            max_tiles=max_tiles,
        )
        tok_slot_idx = None
        tok_slot_valid = None
    else:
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
        )  # (S, 16, D) bf16
    elif can_split_quant:
        # Paired Dual-TensorCore VMEM quantization at ALL tile counts:
        # GU runs num_nt=2 (bn = I//2) across both TensorCores and quantizes each half in VMEM;
        # Down runs num_nt=4, num_kt=2 (bk = I//2, bn = 1152) scaling each half in SMEM!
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
        )  # (S, 16, D) bf16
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
        )  # (S, 16, D) bf16

    if n_tok <= W4A8_DOT_REDUCE_MAX_TOKENS:
        # Small decode / DSpark verify batches (1 < n_tok <= 16, e.g. B=1 Q=8, B=2 Q=16):
        # Replace XLA scatter-add with a single BF16->FP32 MXU dot-reduce.
        # Mask invalid/unwritten Pallas tiles to 0.0 first so uninitialized HBM NaN/Inf
        # in inactive tiles cannot poison the dot product (0.0 * NaN = NaN).
        flat_valid = tile_valid.reshape(-1)
        flat_tok = tile_tok_idx.reshape(-1)
        y_flat_bf16 = jnp.where(
            flat_valid[:, None],
            y_tiles.reshape(-1, d_dim).astype(jnp.bfloat16),
            jnp.bfloat16(0.0),
        )
        sel = flat_valid[None, :] & (
            flat_tok[None, :] == jnp.arange(n_tok, dtype=jnp.int32)[:, None]
        )
        local_bf16 = jnp.dot(
            sel.astype(jnp.bfloat16),
            y_flat_bf16,
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
    else:
        # Zero-scatter inverse-slot gather-reduce for ALL n_tok > 16 (B=3..32 verify-8 & prefill Q=512..4096):
        # Mask inactive/padded Pallas tiles first so uninitialized HBM NaN/Inf never enters gather,
        # gather (n_tok, k_top, d_dim), mask invalid/non-local slots, and sum across k_top in FP32!
        assert tok_slot_idx is not None and tok_slot_valid is not None
        y_masked = jnp.where(
            tile_valid[:, :, None],
            y_tiles,
            jnp.bfloat16(0.0),
        ).reshape(max_tiles * W4A8_TILE_ROWS, d_dim)
        if eff_use_pallas and n_tok >= 512 and k_top == 8 and d_dim == 4608:
            # Real-silicon crossover: TPU v5p 4x SparseCore gather-reduce is bit-exact (0.0000 diff)
            # and +1.4 ms (Q=512) to +7.5 ms (Q=2048) faster across 48 layers than TC VPU gather!
            from models.inkling2_small.kernels.v3_sparsecore_moe import (
                sparsecore_moe_gather_reduce_top8_v3,
            )
            local_bf16 = sparsecore_moe_gather_reduce_top8_v3(
                y_masked,
                tok_slot_idx,
                jnp.ones((n_tok, k_top), dtype=jnp.float32),
                tok_slot_valid,
                use_sparsecore=True,
            )
        else:
            y_tok_k = jnp.where(
                tok_slot_valid[:, :, None],
                y_masked[tok_slot_idx].astype(jnp.float32),
                jnp.float32(0.0),
            )
            local_bf16 = jnp.sum(y_tok_k, axis=1, dtype=jnp.float32).astype(jnp.bfloat16)

    if axis_name is not None:
        return jax.lax.psum(local_bf16, axis_name=axis_name)
    return local_bf16
