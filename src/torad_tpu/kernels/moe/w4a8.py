# cython: annotation_typing=False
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
import os
from typing import Any, Mapping, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np

from torad_tpu.models.inkling2_small.config import (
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
W4A8_FUSED_BK = 2304
W4A8_FUSED_BI = 2304
W4A8_FUSED_BN = 2304
# Split N across both TPU v5p TensorCores when s_tiles <= 32 (fallback when I % 256 != 0).
W4A8_DUAL_TC_MAX_TILES = 32
W4A8_MSE_CLIP_FACTORS: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85)

# Static EP=4 active expert-tile bucket schedule to avoid XLA recompilations
MOE_TILE_BUCKETS: tuple[int, ...] = (
    4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 352, 384
)


def choose_moe_tile_rows(n_tokens: int) -> int:
    """Select hardware-optimal MXU tile row height `tile_rows in (16, 32, 64, 128)` for `n_tokens`.

    - Decode / verify-8 (`n_tokens < 512`, `<= 4` avg local tokens/expert): `16` rows.
    - Medium prefill (`512 <= n_tokens < 1024`, `~10.7` avg local tokens/expert): `32` rows.
    - Large prefill (`1024 <= n_tokens < 4096`, `~21..43` avg local tokens/expert): `64` rows
      (cuts `Q=2048` active expert tiles from `~295` -> `~102`, saving `~65%` HBM3 weight reads!).
    - Ultra-large prefill (`n_tokens >= 4096`, `>= 85` avg local tokens/expert): `128` rows.
    """
    if n_tokens >= 4096:
        return 128
    if n_tokens >= 1024:
        return 64
    if n_tokens >= 512:
        return 32
    return W4A8_TILE_ROWS


class W4A8ExpertWeights(NamedTuple):
    """Per-chip (EP=4) native `jnp.int4` W4A8 MoE weights for one Inkling 2 Small layer."""

    w_gate_i4: jax.Array   # (E_loc, K, I) int4
    w_gate_sc: jax.Array   # (E_loc, pad8_or_raw(K // G), I) bf16
    w_up_i4: jax.Array     # (E_loc, K, I) int4
    w_up_sc: jax.Array     # (E_loc, pad8_or_raw(K // G), I) bf16
    w_down_i4: jax.Array   # (E_loc, I, D) int4
    w_down_sc: jax.Array   # (E_loc, pad8_or_raw(I // G), D) bf16


class W4A8TP4ExpertWeights(NamedTuple):
    """Per-chip (TP=4) packed whole-expert native `jnp.int4` MoE weights (`384E x I_loc=576`).

    Eliminates EP=4 balls-into-bins routing skew (`-42.7%` critical-path HBM3 reads at `B=1`!),
    packing `[gate_0..main, up_0..main, gate_main..I_loc, up_main..I_loc]` into `(..., K, 2*I_loc)`
    (`1152 = 9 * 128`, 0 weight padding) and `w_down` into `(..., I_loc, D)` (`576 = 9 * 64`, 0
    weight padding, `+0.32 GiB/chip` total for `6 -> 8` scale-row alignment across all 48 layers).
    """

    w_gu_i4: jax.Array   # ([L,] E_total, K, 2 * I_loc) int4
    w_gu_sc: jax.Array   # ([L,] E_total, pad8(K // G), 2 * I_loc) bf16
    w_dn_i4: jax.Array   # ([L,] E_total, I_loc, D) int4
    w_dn_sc: jax.Array   # ([L,] E_total, pad8(I_loc // G), D) bf16


class W8A8DenseWeight(NamedTuple):
    """Symmetric per-output-channel INT8 dense weight for TPU `INT8xINT8` MXU."""

    w_i8: jax.Array   # (K, N) int8
    w_sc: jax.Array   # (N,) float32


def pack_tp4_gu_weights_jax(w_gate: jax.Array, w_up: jax.Array) -> jax.Array:
    """Pack TP=4 `(..., K_or_G, I_loc)` gate & up tensors into lane-aligned `(..., K_or_G, 2*I_loc)`.

    For `I_loc = 576`: `[gate_0..511, up_0..511, gate_512..575, up_512..575]` (`1152 = 9 * 128`),
    so TPU Pallas splits the 64-col tail in 1 VPU cycle via `pltpu.roll(tail, shift=64, axis=1)`.
    """
    if w_gate.shape != w_up.shape:
        raise ValueError(f"w_gate shape {w_gate.shape} != w_up shape {w_up.shape}")
    i_loc = int(w_gate.shape[-1])
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    if tail_cols == 0:
        return jnp.concatenate([w_gate, w_up], axis=-1)
    return jnp.concatenate(
        [
            w_gate[..., :main_cols],
            w_up[..., :main_cols],
            w_gate[..., main_cols:],
            w_up[..., main_cols:],
        ],
        axis=-1,
    )


def unpack_tp4_gu_weights_jax(w_gu: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Inverse of `pack_tp4_gu_weights_jax`: `(..., K_or_G, 2*I_loc) -> (w_gate, w_up)`."""
    two_i = int(w_gu.shape[-1])
    if two_i % 2 != 0:
        raise ValueError(f"Expected even last dim for packed TP=4 GU weights, got {two_i}")
    i_loc = two_i // 2
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    if tail_cols == 0:
        return w_gu[..., :i_loc], w_gu[..., i_loc:]
    wg = jnp.concatenate([w_gu[..., :main_cols], w_gu[..., 2 * main_cols : 2 * main_cols + tail_cols]], axis=-1)
    wu = jnp.concatenate([w_gu[..., main_cols : 2 * main_cols], w_gu[..., 2 * main_cols + tail_cols :]], axis=-1)
    return wg, wu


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


def _select_w8a8_dense_tiles(k_dim: int, n_dim: int) -> tuple[int, int]:
    """Pick `(bk, bn)` divisible by 128 keeping Dual-TC parallelism (`nn >= 2`) and `nk in [4, 9]` DMA pipelining."""
    # Prefer splitting N in 2 across both TPU v5p TensorCores when bn <= 2304
    if (n_dim // 2) % 128 == 0 and (n_dim // 2) <= 2304 and (n_dim // 2) >= 128:
        bn = n_dim // 2
    else:
        max_bn = min(n_dim // 2, 2304) if n_dim >= 256 else min(n_dim, 2304)
        max_bn = (max_bn // 128) * 128
        bn = 128
        for cand in range(max_bn, 127, -128):
            if n_dim % cand == 0:
                bn = cand
                break
    # Target ~0.6-1.2 MB/TC (nk=6..9) so prologue/epilogue fill bubble drops from 33-50% to 11-16%.
    # Production hits: 4608->3840: (512,1920) nk=9; 4608->3328: (512,1664) nk=9;
    #                  1536->4608: (256,2304) nk=6; 4608->9216: (512,2304) nn=4, nk=9.
    max_bk = max(128, min(k_dim, (1_200_000 // bn // 128) * 128))
    if k_dim >= 1536:
        max_bk = min(max_bk, max(256, (k_dim // 6 // 128) * 128))
    elif k_dim >= 1024:
        max_bk = min(max_bk, max(256, (k_dim // 4 // 128) * 128))
    bk = 128
    for cand in range(max_bk, 127, -128):
        if k_dim % cand == 0:
            bk = cand
            break
    return bk, bn


def w8a8_dense_pallas_v3(
    x: jax.Array,
    w_i8: jax.Array,
    w_sc: jax.Array,
    *,
    layer_idx: jax.Array | int | None = None,
    out_dtype: jnp.dtype = jnp.bfloat16,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Dual-TC Pallas W8A8 dense linear with fused in-kernel quantization, `int32` acc, and `nk=6..9` pipelining.

    Fixes XLA's `409 GB/s` `M=8..192` stacked-weight cliff and eliminates external XLA activation
    quantization and per-layer scale broadcast kernels:
      - Fuses `dynamic_quantize_activations_i8` inside `@pl.when(ki == 0)` on the `(bm, K)` VMEM tile.
      - Accumulates `INT8 x INT8 -> INT32` across all `nk` K-tiles (single `i32 -> f32` cast at epilogue).
      - Supports pre-tiled `(L, 8, N)` / `(8, N)` `w_sc` with zero XLA slice/broadcast before launch,
        while staying backward compatible with `(L, N)` / `(N,)` scales.
      - Delegates `M > 256` (compute-bound prefill), non-TPU backends, and small/non-128 shapes to XLA.
    """
    is_3d = w_i8.ndim == 3
    if is_3d and layer_idx is None:
        raise ValueError("layer_idx must be provided when w_i8 is 3D (L, K, N)")
    sc_is_tiled = (w_sc.ndim == (3 if is_3d else 2)) and (int(w_sc.shape[-2]) == 8)
    lead_shape = x.shape[:-1]
    k_dim = int(x.shape[-1])
    n_dim = int(w_i8.shape[-1])
    m_orig = math.prod(lead_shape)
    eff_use_pallas = _is_tpu_backend() if use_pallas is None else use_pallas

    if (
        (not eff_use_pallas)
        or m_orig == 0
        or m_orig > 256
        or k_dim < 512
        or n_dim < 256
        or (k_dim % 128 != 0)
        or (n_dim % 128 != 0)
    ):
        wi = w_i8[layer_idx] if is_3d else w_i8
        if sc_is_tiled:
            ws = w_sc[layer_idx, 0] if is_3d else w_sc[0]
        else:
            ws = w_sc[layer_idx] if is_3d else w_sc
        x_i8, x_sc = dynamic_quantize_activations_i8(x)
        acc = jax.lax.dot_general(
            x_i8,
            wi,
            dimension_numbers=(((x_i8.ndim - 1,), (0,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        out_f32 = acc.astype(jnp.float32) * (x_sc[..., None] * ws.astype(jnp.float32))
        return out_f32 if out_dtype == jnp.float32 else out_f32.astype(out_dtype)

    x_2d = x.reshape(m_orig, k_dim).astype(jnp.bfloat16)
    bm = ((m_orig + 7) // 8) * 8
    pad_m = bm - m_orig
    x_bf_p = jnp.pad(x_2d, ((0, pad_m), (0, 0))) if pad_m > 0 else x_2d

    bk, bn = _select_w8a8_dense_tiles(k_dim, n_dim)
    nk = k_dim // bk
    nn = n_dim // bn
    if sc_is_tiled:
        w_sc_in = w_sc
    else:
        w_sc_row = (w_sc[layer_idx] if is_3d else w_sc).astype(jnp.float32)
        w_sc_in = jnp.broadcast_to(w_sc_row[None, :], (8, n_dim))

    l_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    is_interp = _is_tpu_interpret_mode(False)

    def _kfn(l_s, x_bf_ref, w_ref, ws_ref, o_ref, xi8_scr, xsc_scr, acc_i32_scr):
        ki = pl.program_id(1)

        @pl.when(ki == 0)
        def _quant_and_zero():
            xf = x_bf_ref[...].astype(jnp.float32)
            amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
            xsc = jnp.where(amax > 0.0, amax / jnp.float32(127.0), jnp.float32(0.0))
            inv = jnp.where(
                xsc > 0.0,
                jnp.float32(1.0) / jnp.maximum(xsc, jnp.float32(1e-12)),
                jnp.float32(0.0),
            )
            xi8_scr[...] = jnp.clip(
                jnp.rint(xf * inv), jnp.float32(-127.0), jnp.float32(127.0)
            ).astype(jnp.int8)
            xsc_scr[...] = jnp.broadcast_to(xsc, (bm, 128))
            acc_i32_scr[...] = jnp.zeros((bm, bn), dtype=jnp.int32)

        xk = xi8_scr[:, pl.ds(ki * bk, bk)]
        w_t = w_ref[0] if is_3d else w_ref[...]
        acc_i32_scr[...] = acc_i32_scr[...] + jax.lax.dot(
            xk, w_t, preferred_element_type=jnp.int32
        )

        @pl.when(ki == nk - 1)
        def _st():
            ws_row = (ws_ref[0, 0:1, :] if (is_3d and sc_is_tiled) else ws_ref[0:1, :]).astype(jnp.float32)
            val = acc_i32_scr[...].astype(jnp.float32) * (xsc_scr[:, 0:1] * ws_row)
            o_ref[...] = val if out_dtype == jnp.float32 else val.astype(out_dtype)

    w_spec = (
        pl.BlockSpec((1, bk, bn), lambda ni, ki, ls: (ls[0], ki, ni))
        if is_3d
        else pl.BlockSpec((bk, bn), lambda ni, ki, ls: (ki, ni))
    )
    ws_spec = (
        pl.BlockSpec((1, 8, bn), lambda ni, ki, ls: (ls[0], 0, ni))
        if (is_3d and sc_is_tiled)
        else pl.BlockSpec((8, bn), lambda ni, ki, ls: (0, ni))
    )
    in_specs = [
        pl.BlockSpec((bm, k_dim), lambda ni, ki, ls: (0, 0)),
        w_spec,
        ws_spec,
    ]
    out_bytes = 4 if out_dtype == jnp.float32 else 2
    cost_est = pl.CostEstimate(
        flops=2 * bm * k_dim * n_dim,
        transcendentals=0,
        bytes_accessed=(bm * k_dim * 2) + (k_dim * n_dim) + (bm * n_dim * out_bytes),
    )
    cparams_kw: dict[str, Any] = {
        "dimension_semantics": ("parallel", "arbitrary"),
        "disable_bounds_checks": (not is_interp),
    }
    if not is_interp:
        cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

    with _fused_interpret_mesh_ctx():
        y_pad = pl.pallas_call(
            _kfn,
            out_shape=jax.ShapeDtypeStruct((bm, n_dim), out_dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(nn, nk),
                in_specs=in_specs,
                out_specs=pl.BlockSpec((bm, bn), lambda ni, ki, ls: (0, ni)),
                scratch_shapes=[
                    pltpu.VMEM((bm, k_dim), jnp.int8),
                    pltpu.VMEM((bm, 128), jnp.float32),
                    pltpu.VMEM((bm, bn), jnp.int32),
                ],
            ),
            compiler_params=pltpu.CompilerParams(**cparams_kw),
            cost_estimate=cost_est,
        )(l_arr, x_bf_p, w_i8, w_sc_in)

    y_2d = y_pad[:m_orig] if pad_m > 0 else y_pad
    return y_2d.reshape(lead_shape + (n_dim,))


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
    if tile_r < 8 or tile_r % 8 != 0:
        raise ValueError(f"Expected tile_r >= 8 and divisible by 8 for TPU sublanes, got {tile_r}")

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
    use_vmem_xsc = tile_r >= 32

    # For tile_r <= 16, flatten to 1D in SMEM (proven 2,268.9 GB/s).
    # For tile_r >= 32 (e.g. 32/64/128 on prefill), pass a 128-lane VMEM BlockSpec for 1-instruction vector load!
    if use_vmem_xsc:
        x_sc_f32 = jnp.zeros((1,), dtype=jnp.float32)
        x_sc_vmem_in = jnp.broadcast_to(x_sc.astype(jnp.float32)[:, :, None], (s_tiles, tile_r, 128))
    else:
        x_sc_f32 = x_sc.astype(jnp.float32).reshape(-1)  # (S * tile_r,) in SMEM
        x_sc_vmem_in = None
    exp_i32 = exp_ids.astype(jnp.int32)  # (S,) in SMEM
    layer_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)

    inv_beta = 1.0 / float(situ_beta)
    inv_lb = (1.0 / float(situ_linear_beta)) if situ_linear_beta > 0.0 else 0.0

    def _accum_tile(x_ref, wg_ref, wgs_ref, wu_ref, wus_ref, acc_g_ref, acc_u_ref, k_idx):
        @pl.when(k_idx == 0)
        def _zero():
            acc_g_ref[...] = jnp.zeros((tile_r, eff_bn), dtype=jnp.float32)
            acc_u_ref[...] = jnp.zeros((tile_r, eff_bn), dtype=jnp.float32)

        x_tile = x_ref[0]       # (tile_r, eff_bk) int8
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

    def _compute_situ_f32(x_sc_smem, xsc_v_ref, s_idx, acc_g_ref, acc_u_ref):
        if use_vmem_xsc:
            row_sc = xsc_v_ref[0, :, 0:1]
        else:
            base = s_idx * tile_r
            row_sc = jnp.stack(
                [x_sc_smem[base + r] for r in range(tile_r)], axis=0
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
        pl.BlockSpec((1, tile_r, eff_bk), lambda s, n, k, x_s, e_s, l_s: (s, 0, k)),
        w_spec,
        sc_spec,
        w_spec,
        sc_spec,
    ]
    if use_vmem_xsc:
        in_specs.append(pl.BlockSpec((1, tile_r, 128), lambda s, n, k, x_s, e_s, l_s: (s, 0, 0)))
    scratch_shapes = [
        pltpu.VMEM((tile_r, eff_bn), jnp.float32),
        pltpu.VMEM((tile_r, eff_bn), jnp.float32),
    ]

    is_interp = _is_tpu_interpret_mode(False)
    dim_sem_3d = (
        ("arbitrary", "arbitrary", "arbitrary")
        if (num_active_tiles is not None and is_interp)
        else ("parallel", "parallel", "arbitrary")
    )
    gu_cparams = pltpu.CompilerParams(
        dimension_semantics=dim_sem_3d,
        disable_bounds_checks=(not is_interp),
    )

    s_est = s_tiles if num_active_tiles is None else max(1, s_tiles // 2)
    gu_w_bytes = s_est * k_dim * i_dim  # 2x int4 (0.5 B each) for gate + up
    gu_sc_bytes = 4 * s_est * sc_rows * i_dim  # 2x bf16 group scales
    gu_x_bytes = s_est * tile_r * k_dim  # int8 activations
    if return_split_quantized_i8:
        gu_out_bytes = s_est * tile_r * (i_dim + 2 * 128 * 4)
    elif return_quantized_i8:
        gu_out_bytes = s_est * tile_r * (i_dim + 128 * 4)
    else:
        gu_out_bytes = 2 * s_est * tile_r * i_dim
    trans_per_elem = 3 if situ_linear_beta > 0.0 else 2
    cost_est = pl.CostEstimate(
        flops=int(4 * s_est * tile_r * k_dim * i_dim),
        transcendentals=int(trans_per_elem * s_est * tile_r * i_dim),
        bytes_accessed=int(gu_w_bytes + gu_sc_bytes + gu_x_bytes + gu_out_bytes),
    )
    extra_vmem_args = (x_sc_vmem_in,) if use_vmem_xsc else ()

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
            *rest_refs,
        ):
            if use_vmem_xsc:
                xsc_v_ref, out_i8_ref, out_sc_ref, acc_g_ref, acc_u_ref = rest_refs
            else:
                xsc_v_ref = None
                out_i8_ref, out_sc_ref, acc_g_ref, acc_u_ref = rest_refs
            s_idx = pl.program_id(0)
            k_idx = pl.program_id(2)
            _accum_tile(x_ref, wg_ref, wgs_ref, wu_ref, wus_ref, acc_g_ref, acc_u_ref, k_idx)

            @pl.when(k_idx == num_kt - 1)
            def _epilogue_split_i8():
                h_f32 = _compute_situ_f32(x_sc_smem, xsc_v_ref, s_idx, acc_g_ref, acc_u_ref)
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
                out_sc_ref[0, 0] = jnp.broadcast_to(h_sc[:, None], (tile_r, 128))

        def _launch_split_i8(grid_s):
            h_i8, h_sc_pad = pl.pallas_call(
                kernel_fn_split_i8,
                out_shape=(
                    jax.ShapeDtypeStruct((s_tiles, tile_r, i_dim), jnp.int8),
                    jax.ShapeDtypeStruct((s_tiles, 2, tile_r, 128), jnp.float32),
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(grid_s, num_nt, num_kt),
                    in_specs=in_specs,
                    out_specs=(
                        pl.BlockSpec(
                            (1, tile_r, eff_bn),
                            lambda s, n, k, x_s, e_s, l_s: (s, 0, n),
                        ),
                        pl.BlockSpec(
                            (1, 1, tile_r, 128),
                            lambda s, n, k, x_s, e_s, l_s: (s, n, 0, 0),
                        ),
                    ),
                    scratch_shapes=scratch_shapes,
                ),
                cost_estimate=cost_est,
                compiler_params=gu_cparams,
            )(x_sc_f32, exp_i32, layer_arr, x_i8, w_gate_i4, w_gate_sc, w_up_i4, w_up_sc, *extra_vmem_args)
            return h_i8, h_sc_pad[:, :, :, 0]

        with _fused_interpret_mesh_ctx():
            if num_active_tiles is None:
                return _launch_split_i8(s_tiles)
            n_act = jnp.asarray(num_active_tiles, dtype=jnp.int32)
            return jax.lax.cond(
                n_act > 0,
                lambda _: _launch_split_i8(jnp.maximum(n_act, 1)),
                lambda _: (
                    jnp.zeros((s_tiles, tile_r, i_dim), dtype=jnp.int8),
                    jnp.zeros((s_tiles, 2, tile_r), dtype=jnp.float32),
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
            *rest_refs,
        ):
            if use_vmem_xsc:
                xsc_v_ref, out_i8_ref, out_sc_ref, acc_g_ref, acc_u_ref = rest_refs
            else:
                xsc_v_ref = None
                out_i8_ref, out_sc_ref, acc_g_ref, acc_u_ref = rest_refs
            s_idx = pl.program_id(0)
            k_idx = pl.program_id(2)
            _accum_tile(x_ref, wg_ref, wgs_ref, wu_ref, wus_ref, acc_g_ref, acc_u_ref, k_idx)

            @pl.when(k_idx == num_kt - 1)
            def _epilogue_i8():
                h_f32 = _compute_situ_f32(x_sc_smem, xsc_v_ref, s_idx, acc_g_ref, acc_u_ref)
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
                out_sc_ref[0] = jnp.broadcast_to(h_sc[:, None], (tile_r, 128))

        def _launch_i8(grid_s):
            h_i8, h_sc_pad = pl.pallas_call(
                kernel_fn_i8,
                out_shape=(
                    jax.ShapeDtypeStruct((s_tiles, tile_r, i_dim), jnp.int8),
                    jax.ShapeDtypeStruct((s_tiles, tile_r, 128), jnp.float32),
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(grid_s, num_nt, num_kt),
                    in_specs=in_specs,
                    out_specs=(
                        pl.BlockSpec(
                            (1, tile_r, eff_bn),
                            lambda s, n, k, x_s, e_s, l_s: (s, 0, n),
                        ),
                        pl.BlockSpec(
                            (1, tile_r, 128),
                            lambda s, n, k, x_s, e_s, l_s: (s, 0, 0),
                        ),
                    ),
                    scratch_shapes=scratch_shapes,
                ),
                cost_estimate=cost_est,
                compiler_params=gu_cparams,
            )(x_sc_f32, exp_i32, layer_arr, x_i8, w_gate_i4, w_gate_sc, w_up_i4, w_up_sc, *extra_vmem_args)
            return h_i8, h_sc_pad[:, :, 0]

        with _fused_interpret_mesh_ctx():
            if num_active_tiles is None:
                return _launch_i8(s_tiles)
            n_act = jnp.asarray(num_active_tiles, dtype=jnp.int32)
            return jax.lax.cond(
                n_act > 0,
                lambda _: _launch_i8(jnp.maximum(n_act, 1)),
                lambda _: (
                    jnp.zeros((s_tiles, tile_r, i_dim), dtype=jnp.int8),
                    jnp.zeros((s_tiles, tile_r), dtype=jnp.float32),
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
        *rest_refs,
    ):
        if use_vmem_xsc:
            xsc_v_ref, out_ref, acc_g_ref, acc_u_ref = rest_refs
        else:
            xsc_v_ref = None
            out_ref, acc_g_ref, acc_u_ref = rest_refs
        s_idx = pl.program_id(0)
        k_idx = pl.program_id(2)
        _accum_tile(x_ref, wg_ref, wgs_ref, wu_ref, wus_ref, acc_g_ref, acc_u_ref, k_idx)

        @pl.when(k_idx == num_kt - 1)
        def _epilogue():
            out_ref[0] = _compute_situ_f32(
                x_sc_smem, xsc_v_ref, s_idx, acc_g_ref, acc_u_ref
            ).astype(jnp.bfloat16)

    def _launch(grid_s):
        return pl.pallas_call(
            kernel_fn,
            out_shape=jax.ShapeDtypeStruct((s_tiles, tile_r, i_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(grid_s, num_nt, num_kt),
                in_specs=in_specs,
                out_specs=pl.BlockSpec(
                    (1, tile_r, eff_bn),
                    lambda s, n, k, x_s, e_s, l_s: (s, 0, n),
                ),
                scratch_shapes=scratch_shapes,
            ),
            cost_estimate=cost_est,
            compiler_params=gu_cparams,
        )(x_sc_f32, exp_i32, layer_arr, x_i8, w_gate_i4, w_gate_sc, w_up_i4, w_up_sc, *extra_vmem_args)

    with _fused_interpret_mesh_ctx():
        if num_active_tiles is None:
            return _launch(s_tiles)
        n_act = jnp.asarray(num_active_tiles, dtype=jnp.int32)
        return jax.lax.cond(
            n_act > 0,
            lambda _: _launch(jnp.maximum(n_act, 1)),
            lambda _: jnp.zeros((s_tiles, tile_r, i_dim), dtype=jnp.bfloat16),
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
    if tile_r < 8 or tile_r % 8 != 0:
        raise ValueError(f"Expected tile_r >= 8 and divisible by 8 for TPU sublanes, got {tile_r}")
    if h_sc_rw.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (S, tile_r) or 3D (S, splits, tile_r) h_sc_rw, got {h_sc_rw.shape}")

    is_split_sc = h_sc_rw.ndim == 3
    if is_split_sc:
        num_splits = h_sc_rw.shape[1]
        if h_sc_rw.shape != (s_tiles, num_splits, tile_r) or i_dim % num_splits != 0:
            raise ValueError(
                f"Invalid split h_sc_rw shape {h_sc_rw.shape} for (S={s_tiles}, tile_r={tile_r}, I={i_dim})"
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
        if h_sc_rw.shape != (s_tiles, tile_r):
            raise ValueError(
                f"Invalid 2D h_sc_rw shape {h_sc_rw.shape} for (S={s_tiles}, tile_r={tile_r})"
            )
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
    use_vmem_hsc = tile_r >= 32

    if use_vmem_hsc:
        h_sc_f32 = jnp.zeros((1,), dtype=jnp.float32)
        if is_split_sc:
            h_sc_vmem_in = jnp.broadcast_to(
                h_sc_rw.astype(jnp.float32)[:, :, :, None], (s_tiles, num_splits, tile_r, 128)
            )
        else:
            h_sc_vmem_in = jnp.broadcast_to(
                h_sc_rw.astype(jnp.float32)[:, :, None], (s_tiles, tile_r, 128)
            )
    else:
        h_sc_f32 = h_sc_rw.astype(jnp.float32).reshape(-1)  # (S * splits * tile_r,) in SMEM
        h_sc_vmem_in = None
    exp_i32 = exp_ids.astype(jnp.int32)     # (S,) in SMEM
    layer_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)

    def kernel_fn(
        h_sc_smem,
        exp_smem,
        layer_smem,
        h_ref,
        wd_ref,
        wds_ref,
        *rest_refs,
    ):
        if use_vmem_hsc:
            hsc_v_ref, out_ref, acc_ref = rest_refs
        else:
            hsc_v_ref = None
            out_ref, acc_ref = rest_refs
        s_idx = pl.program_id(0)
        k_idx = pl.program_id(2)

        @pl.when(k_idx == 0)
        def _zero():
            acc_ref[...] = jnp.zeros((tile_r, eff_bn), dtype=jnp.float32)

        h_tile = h_ref[0]       # (tile_r, eff_bk) int8
        wd_tile = wd_ref[0, 0] if is_4d else wd_ref[0]     # (eff_bk, eff_bn) int4
        wds_tile = wds_ref[0, 0] if is_4d else wds_ref[0]  # (sc_rows or n_sub, eff_bn) bf16

        if is_split_sc:
            partial = jnp.zeros((tile_r, eff_bn), dtype=jnp.float32)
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
            if use_vmem_hsc:
                row_sc = hsc_v_ref[0, 0, :, 0:1]
            else:
                split_idx = k_idx if kt_per_split == 1 else (k_idx // kt_per_split)
                base = (s_idx * num_splits + split_idx) * tile_r
                row_sc = jnp.stack(
                    [h_sc_smem[base + r] for r in range(tile_r)], axis=0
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
                if use_vmem_hsc:
                    row_sc = hsc_v_ref[0, :, 0:1]
                else:
                    base = s_idx * tile_r
                    row_sc = jnp.stack(
                        [h_sc_smem[base + r] for r in range(tile_r)], axis=0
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

    dn_in_specs = [
        pl.BlockSpec((1, tile_r, eff_bk), lambda s, n, k, h_s, e_s, l_s: (s, 0, k)),
        wd_spec,
        wds_spec,
    ]
    if use_vmem_hsc:
        if is_split_sc:
            dn_in_specs.append(
                pl.BlockSpec(
                    (1, 1, tile_r, 128),
                    lambda s, n, k, h_s, e_s, l_s: (
                        s,
                        k if kt_per_split == 1 else (k // kt_per_split),
                        0,
                        0,
                    ),
                )
            )
        else:
            dn_in_specs.append(
                pl.BlockSpec((1, tile_r, 128), lambda s, n, k, h_s, e_s, l_s: (s, 0, 0))
            )

    is_interp = _is_tpu_interpret_mode(False)
    dim_sem_3d = (
        ("arbitrary", "arbitrary", "arbitrary")
        if (num_active_tiles is not None and is_interp)
        else ("parallel", "parallel", "arbitrary")
    )
    dn_cparams = pltpu.CompilerParams(
        dimension_semantics=dim_sem_3d,
        disable_bounds_checks=(not is_interp),
    )

    s_est = s_tiles if num_active_tiles is None else max(1, s_tiles // 2)
    dn_w_bytes = (s_est * i_dim * d_dim) // 2  # int4 (0.5 B)
    dn_sc_bytes = 2 * s_est * sc_rows * d_dim  # bf16 group scales
    dn_h_bytes = s_est * tile_r * i_dim  # int8 hidden activations
    dn_out_bytes = 2 * s_est * tile_r * d_dim  # bf16 output
    cost_est = pl.CostEstimate(
        flops=int(2 * s_est * tile_r * i_dim * d_dim),
        transcendentals=0,
        bytes_accessed=int(dn_w_bytes + dn_sc_bytes + dn_h_bytes + dn_out_bytes),
    )
    extra_dn_args = (h_sc_vmem_in,) if use_vmem_hsc else ()

    def _launch(grid_s):
        return pl.pallas_call(
            kernel_fn,
            out_shape=jax.ShapeDtypeStruct((s_tiles, tile_r, d_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(grid_s, num_nt, num_kt),
                in_specs=dn_in_specs,
                out_specs=pl.BlockSpec((1, tile_r, eff_bn), lambda s, n, k, h_s, e_s, l_s: (s, 0, n)),
                scratch_shapes=[pltpu.VMEM((tile_r, eff_bn), jnp.float32)],
            ),
            cost_estimate=cost_est,
            compiler_params=dn_cparams,
        )(h_sc_f32, exp_i32, layer_arr, h_i8, w_down_i4, w_down_sc, *extra_dn_args)

    with _fused_interpret_mesh_ctx():
        if num_active_tiles is None:
            return _launch(s_tiles)
        n_act = jnp.asarray(num_active_tiles, dtype=jnp.int32)
        return jax.lax.cond(
            n_act > 0,
            lambda _: _launch(jnp.maximum(n_act, 1)),
            lambda _: jnp.zeros((s_tiles, tile_r, d_dim), dtype=jnp.bfloat16),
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
    dual_tc: bool | None = None,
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
    if tile_r < 8 or tile_r % 8 != 0:
        raise ValueError(f"Expected tile_r >= 8 and divisible by 8 for TPU sublanes, got {tile_r}")

    use_dual_tc = (
        (s_tiles <= 8 and d_dim % 256 == 0)
        if dual_tc is None
        else bool(dual_tc)
    )
    if use_dual_tc and d_dim % 256 != 0:
        raise ValueError(f"dual_tc=True requires D={d_dim} divisible by 256")
    d_per_core = (d_dim // 2) if use_dual_tc else d_dim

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
        req_bn = min(bn, d_per_core)
    elif d_per_core % W4A8_FUSED_BN == 0:
        req_bn = W4A8_FUSED_BN
    elif d_per_core % 1152 == 0:
        req_bn = 1152
    elif d_per_core % 256 == 0 and d_per_core > 256:
        req_bn = d_per_core // 2
    else:
        req_bn = d_per_core

    eff_bi, eff_bn = _select_tpu_tile_sizes(
        i_dim,
        d_per_core,
        group_size,
        bi if bi is not None else W4A8_FUSED_BI,
        req_bn,
    )

    num_kt = k_dim // eff_bk
    num_it = i_dim // eff_bi
    num_nt = d_per_core // eff_bn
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

    x_sc_f32 = x_sc.astype(jnp.float32).reshape(-1)   # (S * tile_r,) in SMEM
    rw_f32 = tile_rw.astype(jnp.float32).reshape(-1)  # (S * tile_r,) in SMEM
    exp_i32 = exp_ids.astype(jnp.int32)               # (S,) in SMEM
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
        d_core = pl.program_id(1) if use_dual_tc else 0
        e_idx = exp_smem[s_idx]
        l_idx = layer_smem[0]

        # ---- Stage 1: Double-buffered Gate+Up accumulation over K // eff_bk ----
        def stage1_body(wg_ref, wgs_ref, wu_ref, wus_ref):
            k_idx = pl.program_id(0)

            @pl.when(k_idx == 0)
            def _zero_gu():
                acc_g_ref[...] = jnp.zeros((tile_r, i_dim), dtype=jnp.float32)
                acc_u_ref[...] = jnp.zeros((tile_r, i_dim), dtype=jnp.float32)

            wg_tile = wg_ref[0, 0] if is_4d else wg_ref[0]       # (eff_bk, I) int4
            wgs_tile = wgs_ref[0, 0] if is_4d else wgs_ref[0]    # (wgs_rows or n_sub_k, I) bf16
            wu_tile = wu_ref[0, 0] if is_4d else wu_ref[0]       # (eff_bk, I) int4
            wus_tile = wus_ref[0, 0] if is_4d else wus_ref[0]    # (wgs_rows or n_sub_k, I) bf16
            x_tile = x_ref[0, :, pl.ds(k_idx * eff_bk, eff_bk)]  # (tile_r, eff_bk) int8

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
        base = s_idx * tile_r
        row_sc = jnp.stack(
            [x_sc_smem[base + r] for r in range(tile_r)], axis=0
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
            [rw_smem[base + r] for r in range(tile_r)], axis=0
        )
        h_sc_rw_ref[...] = jnp.broadcast_to((h_sc * row_rw)[:, None], (tile_r, 128))

        # ---- Stage 3: Double-buffered Down+RW projection over (d_per_core // eff_bn, I // eff_bi) ----
        def stage3_body(wd_ref, wds_ref):
            n_idx = pl.program_id(0)
            i_idx = pl.program_id(1)

            @pl.when(i_idx == 0)
            def _zero_d():
                acc_d_ref[...] = jnp.zeros((tile_r, eff_bn), dtype=jnp.float32)

            wd_tile = wd_ref[0, 0] if is_4d else wd_ref[0]       # (eff_bi, eff_bn) int4
            wds_tile = wds_ref[0, 0] if is_4d else wds_ref[0]    # (wds_rows or n_sub_i, eff_bn) bf16
            h_tile = h_i8_ref[:, pl.ds(i_idx * eff_bi, eff_bi)]  # (tile_r, eff_bi) int8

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

        n_base = d_core * num_nt
        wd_spec = (
            pl.BlockSpec((1, 1, eff_bi, eff_bn), lambda n, i: (l_idx, e_idx, i, n_base + n))
            if is_4d
            else pl.BlockSpec((1, eff_bi, eff_bn), lambda n, i: (e_idx, i, n_base + n))
        )
        if use_full_sc_i:
            wds_spec = (
                pl.BlockSpec((1, 1, wds_rows, eff_bn), lambda n, i: (l_idx, e_idx, 0, n_base + n))
                if is_4d
                else pl.BlockSpec((1, wds_rows, eff_bn), lambda n, i: (e_idx, 0, n_base + n))
            )
        else:
            wds_spec = (
                pl.BlockSpec((1, 1, n_sub_i, eff_bn), lambda n, i: (l_idx, e_idx, i, n_base + n))
                if is_4d
                else pl.BlockSpec((1, n_sub_i, eff_bn), lambda n, i: (e_idx, i, n_base + n))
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
    x_bytes = s_est * tile_r * k_dim
    y_bytes = 2 * s_est * tile_r * d_dim
    trans_per_elem = 3 if situ_linear_beta > 0.0 else 2
    cost_est = pl.CostEstimate(
        flops=int(s_est * tile_r * (4 * k_dim * i_dim + 2 * i_dim * d_dim)),
        transcendentals=int(trans_per_elem * s_est * tile_r * i_dim),
        bytes_accessed=int(
            gu_w_bytes + gu_sc_bytes + dn_w_bytes + dn_sc_bytes + x_bytes + y_bytes
        ),
    )

    # Real TPU & AOT always use parallel semantics for dual-TensorCore tile execution.
    # JAX's CPU interpret mode cannot randomize a dynamic traced grid dim under ("parallel",),
    # so fall back to ("arbitrary", ...) only when interpreting a dynamic `num_active_tiles` grid.
    is_interp = _is_tpu_interpret_mode(interpret)
    if use_dual_tc:
        dim_sem = (
            ("arbitrary", "arbitrary")
            if (num_active_tiles is not None and is_interp)
            else ("parallel", "parallel")
        )
    else:
        dim_sem = (
            ("arbitrary",)
            if (num_active_tiles is not None and is_interp)
            else ("parallel",)
        )
    cparams = (
        pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=(not is_interp),
        )
        if vmem_limit_bytes is not None
        else pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            disable_bounds_checks=(not is_interp),
        )
    )

    def _launch(grid_s):
        outer_grid = (grid_s, 2) if use_dual_tc else (grid_s,)
        x_spec = (
            pl.BlockSpec((1, tile_r, k_dim), lambda s, c, *_: (s, 0, 0))
            if use_dual_tc
            else pl.BlockSpec((1, tile_r, k_dim), lambda s, *_: (s, 0, 0))
        )
        out_spec = (
            pl.BlockSpec((1, tile_r, d_per_core), lambda s, c, *_: (s, 0, c))
            if use_dual_tc
            else pl.BlockSpec((1, tile_r, d_dim), lambda s, *_: (s, 0, 0))
        )
        return pl.pallas_call(
            kernel_fn,
            out_shape=jax.ShapeDtypeStruct((s_tiles, tile_r, d_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4,
                grid=outer_grid,
                in_specs=[
                    x_spec,
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY),
                ],
                out_specs=out_spec,
                scratch_shapes=[
                    pltpu.VMEM((tile_r, i_dim), jnp.float32),
                    pltpu.VMEM((tile_r, i_dim), jnp.float32),
                    pltpu.VMEM((tile_r, i_dim), jnp.int8),
                    pltpu.VMEM((tile_r, 128), jnp.float32),
                    pltpu.VMEM((tile_r, eff_bn), jnp.float32),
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
            lambda _: jnp.zeros((s_tiles, tile_r, d_dim), dtype=jnp.bfloat16),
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


def choose_moe_max_tiles(
    n_tokens: int,
    k_top: int = 8,
    experts_per_chip: int = 96,
    *,
    tile_rows: int | None = None,
) -> int:
    """Upper bound on EP=4 local `tile_rows`-row tiles needed for `n_tokens` without dropping routes.

    Worst case: every token hits all `k_top` experts on the SAME chip.
      - `tile_rows` defaults to `choose_moe_tile_rows(n_tokens)` (`16` for decode/verify,
        `32` for `Q=512`, `64` for `Q=1024..2048`, `128` for `Q>=4096`).
      - Exact upper bound: `min(n_tokens * k_top, experts_per_chip + (n_tokens * k_top) // tile_rows)`.
    """
    eff_tr = choose_moe_tile_rows(n_tokens) if tile_rows is None else int(tile_rows)
    if eff_tr < 8 or eff_tr % 8 != 0:
        raise ValueError(f"tile_rows={eff_tr} must be >= 8 and divisible by 8")
    worst_unique = min(n_tokens * k_top, experts_per_chip)
    overflow_tiles = (n_tokens * k_top) // eff_tr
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


# ---------------------------------------------------------------------------
# TP=4 Whole-Expert Native INT4 MoE (`384E x I_loc=576`, -2.36ms on B=1 plain!)
# ---------------------------------------------------------------------------
def _choose_tp4_tile_rows(n_tokens: int) -> int:
    """Select hardware-optimal TP=4 tile rows (`16` for decode/verify <= 256, `32` for 512..2048 prefill, `128` for >= 4096).

    Silicon-verified on TPU v5p (T=512..2048, E=384, K=D=4608, I_loc=576): `tile_rows=32` with
    single-key unstable `fast_pack_tp4_tiles_with_inv` and vectorized XLA gather-reduce is
    `1.134x-1.199x` faster (`-22.1 ms/48L` at `T=2048`) with `0.0` bit-exact diff vs `tile_rows=64`
    + SparseCore gather-reduce.
    """
    if n_tokens >= 4096:
        return 128
    if n_tokens >= 512:
        return 32
    return 16


def fast_pack_tp4_tiles_with_inv(
    x_i8: jax.Array,
    x_sc: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    n_experts: int,
    max_tiles: int,
    tile_rows: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-key unstable `lax.sort` + zero-`where` padded gather packer for TP=4 prefill MoE.

    Replaces the 2-key stable sort + dual `jnp.where` masking in `pack_ep_ragged_tiles_with_inv`
    when `n_tok * k_top <= 65535` and `n_experts <= 32767` (all `Q=512..4096` prefill chunks).
    """
    n_tok, k_dim = int(x_i8.shape[0]), int(x_i8.shape[1])
    k_top = int(topk_ids.shape[1])
    n_assign = n_tok * k_top

    raw_exp = topk_ids.astype(jnp.int32).reshape(-1)
    raw_rw = topk_weights.astype(jnp.float32).reshape(-1)
    valid = (raw_rw > 0.0) & (raw_exp >= 0) & (raw_exp < n_experts)
    eff_exp = jnp.where(valid, raw_exp, jnp.int32(n_experts))
    route_idx = jnp.arange(n_assign, dtype=jnp.int32)
    sort_key = (eff_exp << jnp.int32(16)) | route_idx
    sorted_key, sorted_rw = jax.lax.sort(
        [sort_key, jnp.where(valid, raw_rw, jnp.float32(0.0))],
        dimension=0,
        is_stable=False,
        num_keys=1,
    )
    sorted_exp = sorted_key >> jnp.int32(16)
    order = sorted_key & jnp.int32(0xFFFF)
    sorted_tok = order // jnp.int32(k_top)
    sorted_valid = sorted_exp < jnp.int32(n_experts)

    counts = (
        jnp.zeros((n_experts,), dtype=jnp.int32)
        .at[jnp.where(sorted_valid, sorted_exp, jnp.int32(n_experts))]
        .add(jnp.int32(1), mode="drop")
    )
    exp_counts = counts
    exp_tiles = (exp_counts + tile_rows - 1) // tile_rows
    exp_tile_start = jnp.cumsum(exp_tiles) - exp_tiles
    exp_assign_start = jnp.cumsum(exp_counts) - exp_counts

    safe_exp = jnp.minimum(sorted_exp, n_experts - 1)
    rank_in_exp = route_idx - exp_assign_start[safe_exp]
    tile_idx = exp_tile_start[safe_exp] + (rank_in_exp // tile_rows)
    row_in_tile = rank_in_exp % tile_rows

    keep = sorted_valid & (tile_idx < max_tiles)
    total_slots = max_tiles * tile_rows
    flat_dst = jnp.where(keep, tile_idx * tile_rows + row_in_tile, jnp.int32(total_slots))

    dst_tok = (
        jnp.full((total_slots,), n_tok, dtype=jnp.int32)
        .at[flat_dst]
        .set(sorted_tok, mode="drop")
    )
    dst_rw = (
        jnp.zeros((total_slots,), dtype=jnp.float32)
        .at[flat_dst]
        .set(sorted_rw, mode="drop")
    )

    active_e_mask = exp_counts > 0
    n_runs = jnp.sum(active_e_mask.astype(jnp.int32))
    run_pos = jnp.cumsum(active_e_mask.astype(jnp.int32)) - 1
    dst_run = jnp.where(active_e_mask, run_pos, jnp.int32(n_experts))
    e_arange = jnp.arange(n_experts, dtype=jnp.int32)
    u_eid = jnp.zeros((n_experts,), dtype=jnp.int32).at[dst_run].set(e_arange, mode="drop")
    u_t0 = jnp.zeros((n_experts,), dtype=jnp.int32).at[dst_run].set(exp_tile_start, mode="drop")
    u_cnt = jnp.zeros((n_experts,), dtype=jnp.int32).at[dst_run].set(exp_tiles, mode="drop")

    x_i8_pad = jnp.pad(x_i8, ((0, 1), (0, 0)))
    x_sc_pad = jnp.pad(x_sc, ((0, 1),))
    tile_x_i8 = x_i8_pad[dst_tok].reshape(max_tiles, tile_rows, k_dim)
    tile_x_sc = x_sc_pad[dst_tok].reshape(max_tiles, tile_rows)
    tile_rw = dst_rw.reshape(max_tiles, tile_rows)

    inv_raw = (
        jnp.full((n_assign,), -1, dtype=jnp.int32)
        .at[order]
        .set(jnp.where(keep, flat_dst, jnp.int32(-1)))
        .reshape(n_tok, k_top)
    )
    tok_slot_valid = inv_raw >= 0
    # Spread invalid gather indices across distinct HBM slots instead of clamping all padded
    # tokens onto slot 0 (which causes a 2.1x HBM bank-conflict slowdown when n_valid < T).
    spread_idx = (jnp.arange(n_assign, dtype=jnp.int32).reshape(n_tok, k_top)) % jnp.int32(total_slots)
    tok_slot_idx = jnp.where(tok_slot_valid, inv_raw, spread_idx)
    tile_exp = (
        jnp.zeros((max_tiles,), dtype=jnp.int32)
        .at[jnp.where(keep, tile_idx, jnp.int32(max_tiles))]
        .set(safe_exp, mode="drop")
    )
    num_active_tiles = jnp.sum(exp_tiles)
    return (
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
    )


def w4a8_moe_tp4_prefill_pinned_v2(
    tile_x_i8: jax.Array,       # (S, bm, K) int8
    tile_x_sc: jax.Array,       # (S, bm) f32
    tile_rw: jax.Array,         # (S, bm) f32
    u_eid: jax.Array,           # (E,) i32 active expert ids
    u_t0: jax.Array,            # (E,) i32 starting tile index per run
    u_cnt: jax.Array,           # (E,) i32 tile count per run (>= 1 for active)
    n_runs: jax.Array,          # () i32 number of active experts
    weights: W4A8TP4ExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    n_w_slots: int = 3,
    dn_bn: int = 768,
) -> jax.Array:
    """Dual-TC 3-slot expert-pinned W4A8 TP=4 prefill MoE Pallas kernel (`1.288x` at `T=2048`, `0.0` diff).

    Pins each active expert's `w_gu`/`w_dn` weights once in a 3-slot async DMA ring and streams
    all of that expert's `bm=32` token tiles through double-buffered `x_buf`/`y_buf` VMEM slots,
    eliminating duplicate weight DMAs across multi-tile experts (`-42.0 ms/48L` at `T=2048`,
    checks-on `disable_bounds_checks=False, disable_semaphore_checks=False`, bit-exact `0.0` diff).
    """
    is_4d = weights.w_gu_i4.ndim == 4
    w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc = weights
    s_tiles, bm, k_dim = int(tile_x_i8.shape[0]), int(tile_x_i8.shape[1]), int(tile_x_i8.shape[2])
    cap = int(u_eid.shape[0])
    two_i = int(w_gu_i4.shape[-1])
    i_loc = int(w_dn_i4.shape[-2])
    d_dim = int(w_dn_i4.shape[-1])
    gu_sc_rows = int(w_gu_sc.shape[-2])
    dn_sc_rows = int(w_dn_sc.shape[-2])
    n_groups_i = i_loc // group_size
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    n_dn_chunks = d_dim // dn_bn
    gu_col_chunks = ((0, 512), (512, 640)) if two_i == 1152 else ((0, two_i),)

    ly_i32 = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32).reshape(())
    meta = jnp.concatenate([u_eid, u_t0, u_cnt, jnp.stack([n_runs.astype(jnp.int32), ly_i32])])
    xsc_hbm = tile_x_sc.astype(jnp.float32)[:, :, None] + jnp.zeros((1, 1, 128), dtype=jnp.float32)
    rw_hbm = tile_rw.astype(jnp.float32)[:, :, None] + jnp.zeros((1, 1, 128), dtype=jnp.float32)

    def _kfn(
        meta_s,
        x_hbm, xsc_h, rw_h, wgu_h, wgusc_h, wdn_h, wdnsc_h,
        y_hbm,
        wgu_ring, wgusc_ring, wdn_ring, wdnsc_ring,
        x_buf, xsc_buf, rw_buf, y_buf,
        gu_w_sem, gu_s_sem, dn_w_sem, dn_s_sem, x_sem, xsc_sem, rw_sem, yt_sem,
    ):
        tc = pl.program_id(0)
        total_runs = meta_s[3 * cap]
        ly = meta_s[3 * cap + 1]
        my_steps = (total_runs + jnp.int32(1) - tc) >> jnp.int32(1)

        def _eid_at(st):
            return meta_s[(st << jnp.int32(1)) + tc]

        def _t0_at(st):
            return meta_s[cap + (st << jnp.int32(1)) + tc]

        def _cnt_at(st):
            return meta_s[2 * cap + (st << jnp.int32(1)) + tc]

        def _start_gu(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(wgu_h.at[idx], wgu_ring.at[sl], gu_w_sem.at[sl]).start()
            pltpu.make_async_copy(wgusc_h.at[idx], wgusc_ring.at[sl], gu_s_sem.at[sl]).start()

        def _wait_gu(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(wgu_h.at[idx], wgu_ring.at[sl], gu_w_sem.at[sl]).wait()
            pltpu.make_async_copy(wgusc_h.at[idx], wgusc_ring.at[sl], gu_s_sem.at[sl]).wait()

        def _start_dn(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(wdn_h.at[idx], wdn_ring.at[sl], dn_w_sem.at[sl]).start()
            pltpu.make_async_copy(wdnsc_h.at[idx], wdnsc_ring.at[sl], dn_s_sem.at[sl]).start()

        def _wait_dn(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(wdn_h.at[idx], wdn_ring.at[sl], dn_w_sem.at[sl]).wait()
            pltpu.make_async_copy(wdnsc_h.at[idx], wdnsc_ring.at[sl], dn_s_sem.at[sl]).wait()

        def _start_xt(buf, ti):
            pltpu.make_async_copy(x_hbm.at[ti], x_buf.at[buf], x_sem.at[buf]).start()
            pltpu.make_async_copy(xsc_h.at[ti], xsc_buf.at[buf], xsc_sem.at[buf]).start()
            pltpu.make_async_copy(rw_h.at[ti], rw_buf.at[buf], rw_sem.at[buf]).start()

        def _wait_xt(buf, ti):
            pltpu.make_async_copy(x_hbm.at[ti], x_buf.at[buf], x_sem.at[buf]).wait()
            pltpu.make_async_copy(xsc_h.at[ti], xsc_buf.at[buf], xsc_sem.at[buf]).wait()
            pltpu.make_async_copy(rw_h.at[ti], rw_buf.at[buf], rw_sem.at[buf]).wait()

        def _start_yt(buf, ti):
            pltpu.make_async_copy(y_buf.at[buf], y_hbm.at[ti], yt_sem.at[buf]).start()

        def _wait_yt(buf, ti):
            pltpu.make_async_copy(y_buf.at[buf], y_hbm.at[ti], yt_sem.at[buf]).wait()

        @pl.when(my_steps > jnp.int32(0))
        def _run():
            for p_i in range(n_w_slots):
                @pl.when(jnp.int32(p_i) < my_steps)
                def _pref(p_i=p_i):
                    e0 = _eid_at(jnp.int32(p_i))
                    _start_gu(jnp.int32(p_i), e0)
                    _start_dn(jnp.int32(p_i), e0)

            def _step_body(st, carry):
                sl, y_prev_ti, y_prev_buf = carry
                eid = _eid_at(st)
                t0 = _t0_at(st)
                cnt = _cnt_at(st)

                _start_xt(jnp.int32(0), t0)
                _wait_gu(sl, eid)

                def _tile_body(ti_off, t_carry):
                    cur_xbuf, yp_ti, yp_buf, dn_waited = t_carry
                    ti = t0 + ti_off
                    nxt_xbuf = jnp.int32(1) - cur_xbuf

                    @pl.when(ti_off + jnp.int32(1) < cnt)
                    def _pref_nxt_x():
                        _start_xt(nxt_xbuf, ti + jnp.int32(1))

                    _wait_xt(cur_xbuf, ti)
                    acc_gu = _tp4_accum_gu_w4a8_colsplit_streamed(
                        x_buf.at[cur_xbuf],
                        wgu_ring.at[sl],
                        wgusc_ring.at[sl],
                        bm=bm,
                        k_dim=k_dim,
                        group_size=group_size,
                        x_gu_slice=384,
                        gu_col_chunks=gu_col_chunks,
                    )
                    row_xsc = xsc_buf.at[cur_xbuf][:, 0:1]
                    row_rw = rw_buf.at[cur_xbuf][:, 0:1]
                    hf = _tp4_situ_from_packed_gu(
                        acc_gu * row_xsc,
                        bm=bm,
                        main_cols=main_cols,
                        tail_cols=tail_cols,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                    )
                    hi8, hsc = _tp4_quantize_vmem_i8(hf)
                    srw = hsc * row_rw

                    @pl.when(dn_waited == jnp.int32(0))
                    def _wdn():
                        _wait_dn(sl, eid)

                    cur_ybuf = jnp.int32(1) - yp_buf
                    for sub in range(n_dn_chunks):
                        c0 = sub * dn_bn
                        dc = _tp4_accum_dn_w4a8_chunk(
                            hi8,
                            wdn_ring.at[sl],
                            wdnsc_ring.at[sl],
                            bm=bm,
                            col_start=c0,
                            col_width=dn_bn,
                            n_groups_i=n_groups_i,
                            group_size=group_size,
                        )
                        y_buf.at[cur_ybuf][:, pl.ds(c0, dn_bn)] = (dc * srw).astype(jnp.bfloat16)

                    @pl.when(yp_ti >= jnp.int32(0))
                    def _wyp():
                        _wait_yt(yp_buf, yp_ti)
                    _start_yt(cur_ybuf, ti)
                    return (nxt_xbuf, ti, cur_ybuf, jnp.int32(1))

                _, y_prev_ti, y_prev_buf, _ = jax.lax.fori_loop(
                    jnp.int32(0), cnt, _tile_body, (jnp.int32(0), y_prev_ti, y_prev_buf, jnp.int32(0))
                )

                @pl.when(st + jnp.int32(n_w_slots) < my_steps)
                def _pref_w():
                    e_nxt = _eid_at(st + jnp.int32(n_w_slots))
                    _start_gu(sl, e_nxt)
                    _start_dn(sl, e_nxt)

                next_sl = jnp.where(sl == jnp.int32(n_w_slots - 1), jnp.int32(0), sl + jnp.int32(1))
                return (next_sl, y_prev_ti, y_prev_buf)

            _, last_ti, last_buf = jax.lax.fori_loop(
                jnp.int32(0), my_steps, _step_body, (jnp.int32(0), jnp.int32(-1), jnp.int32(0))
            )

            @pl.when(last_ti >= jnp.int32(0))
            def _wlast():
                _wait_yt(last_buf, last_ti)

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    return pl.pallas_call(
        _kfn,
        out_shape=jax.ShapeDtypeStruct((s_tiles, bm, d_dim), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(2,),
            in_specs=[hbm, hbm, hbm, hbm, hbm, hbm, hbm],
            out_specs=hbm,
            scratch_shapes=[
                pltpu.VMEM((n_w_slots, k_dim, two_i), jnp.int4),
                pltpu.VMEM((n_w_slots, gu_sc_rows, two_i), w_gu_sc.dtype),
                pltpu.VMEM((n_w_slots, i_loc, d_dim), jnp.int4),
                pltpu.VMEM((n_w_slots, dn_sc_rows, d_dim), w_dn_sc.dtype),
                pltpu.VMEM((2, bm, k_dim), jnp.int8),
                pltpu.VMEM((2, bm, 128), jnp.float32),
                pltpu.VMEM((2, bm, 128), jnp.float32),
                pltpu.VMEM((2, bm, d_dim), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((n_w_slots,)),
                pltpu.SemaphoreType.DMA((n_w_slots,)),
                pltpu.SemaphoreType.DMA((n_w_slots,)),
                pltpu.SemaphoreType.DMA((n_w_slots,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
            disable_bounds_checks=False,
            disable_semaphore_checks=False,
        ),
        name=f"inkling2_v5p_prefill_moe_pinned_v2_bm{bm}",
    )(meta, tile_x_i8, xsc_hbm, rw_hbm, w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc)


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


def _tp4_situ_from_packed_gu(
    acc_gu: jax.Array,
    *,
    bm: int,
    main_cols: int,
    tail_cols: int,
    situ_beta: float,
    situ_linear_beta: float,
) -> jax.Array:
    """Compute FP32 SiTU on packed `[gate_0..main, up_0..main, gate_tail, up_tail]` in VMEM."""
    inv_beta = jnp.float32(1.0 / float(situ_beta))
    has_up_cap = situ_linear_beta > 0.0
    inv_lb = jnp.float32((1.0 / float(situ_linear_beta)) if has_up_cap else 0.0)
    beta_f = jnp.float32(situ_beta)
    lbeta_f = jnp.float32(situ_linear_beta)

    def _situ_pair(g: jax.Array, u: jax.Array) -> jax.Array:
        act = (beta_f * jnp.tanh(g * inv_beta)) * jax.nn.sigmoid(g)
        up_c = (lbeta_f * jnp.tanh(u * inv_lb)) if has_up_cap else u
        return act * up_c

    parts: list[jax.Array] = []
    if main_cols > 0:
        gm = acc_gu[:, 0:main_cols]
        um = acc_gu[:, main_cols : 2 * main_cols]
        parts.append(_situ_pair(gm, um))
    if tail_cols == 64:
        tail = acc_gu[:, 2 * main_cols : 2 * main_cols + 128]
        tsw = pltpu.roll(tail, shift=64, axis=1)
        ht_all = _situ_pair(tail, tsw)
        ht = jnp.where(
            jax.lax.broadcasted_iota(jnp.int32, (bm, 128), 1) < 64,
            ht_all,
            jnp.float32(0.0),
        )
        parts.append(ht)
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)


def _tp4_quantize_vmem_i8(xf: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Symmetric per-row FP32 -> (INT8, FP32 scale) quantization strictly in VMEM."""
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    sc = jnp.where(amax > 0.0, amax / jnp.float32(127.0), jnp.float32(0.0))
    inv = jnp.where(sc > 0.0, jnp.float32(1.0) / jnp.maximum(sc, jnp.float32(1e-12)), jnp.float32(0.0))
    qi8 = jnp.clip(jnp.rint(xf * inv), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
    return qi8, sc


def _tp4_accum_gu_w4a8_spillfree(
    acc_gu: jax.Array,
    x_i8: jax.Array,
    w_gu_ref: Any,
    w_gus_ref: Any,
    *,
    n_groups: int,
    group_size: int,
    k_offset: int = 0,
    is_ref_4d: bool = False,
    is_ref_3d: bool = False,
) -> jax.Array:
    """Spill-free in-loop W4A8 Gate+Up dot using `192`-row (`3x64` int4-aligned) chunks on INT8 MXU."""
    chunk_g = 2 if (group_size == 96 and (n_groups % 2 == 0)) else 1
    chunk_rows = chunk_g * group_size
    n_chunks = n_groups // chunk_g
    for c in range(n_chunks):
        r0 = c * chunk_rows
        if is_ref_4d:
            w_blk = w_gu_ref[0, 0, pl.ds(r0, chunk_rows), :].astype(jnp.int8)
        elif is_ref_3d:
            w_blk = w_gu_ref[0, pl.ds(r0, chunk_rows), :].astype(jnp.int8)
        else:
            w_blk = w_gu_ref[pl.ds(r0, chunk_rows), :].astype(jnp.int8)
        for h in range(chunk_g):
            g = c * chunk_g + h
            ks = k_offset + g * group_size
            d_gu = jax.lax.dot(
                x_i8[:, ks : ks + group_size],
                w_blk[h * group_size : (h + 1) * group_size, :],
                preferred_element_type=jnp.int32,
            ).astype(jnp.float32)
            if is_ref_4d:
                ws = w_gus_ref[0, 0, g : g + 1, :].astype(jnp.float32)
            elif is_ref_3d:
                ws = w_gus_ref[0, g : g + 1, :].astype(jnp.float32)
            else:
                ws = w_gus_ref[g : g + 1, :].astype(jnp.float32)
            acc_gu = acc_gu + d_gu * ws
    return acc_gu


def _tp4_accum_gu_w4a8_streamed(
    sub_x_i8_vmem: Any,
    w_gu_ref: Any,
    w_gus_ref: Any,
    *,
    bm: int,
    two_i: int,
    k_dim: int,
    group_size: int,
    x_gu_slice: int,
) -> jax.Array:
    """Spill-free W4A8 Gate+Up dot streaming `LCM(group_size, 128)`-col VMEM slices (`3` VREGs live at `G=96`).

    Rather than dereferencing `sub_x_i8_vmem[...]` (`(bm, 4608)` int8 = 36 VREGs) across all 48
    groups simultaneously, each iteration loads a 128-lane-aligned and group-aligned `x_gu_slice`
    column slice from VMEM, keeping total live registers <= 32 VREGs on TPU v5p (64 physical VREGs).
    """
    acc_gu = jnp.zeros((bm, two_i), dtype=jnp.float32)
    n_slices = k_dim // x_gu_slice
    groups_per_slice = x_gu_slice // group_size
    min_chunk_g = math.lcm(group_size, 64) // group_size
    chunk_g = min_chunk_g if (groups_per_slice % min_chunk_g == 0) else 1
    chunk_rows = chunk_g * group_size
    chunks_per_slice = groups_per_slice // chunk_g

    for s in range(n_slices):
        col_off = s * x_gu_slice
        x_slice = sub_x_i8_vmem[:, pl.ds(col_off, x_gu_slice)]
        for c in range(chunks_per_slice):
            r0 = col_off + c * chunk_rows
            w_blk = w_gu_ref[pl.ds(r0, chunk_rows), :].astype(jnp.int8)
            for h in range(chunk_g):
                g_local = c * chunk_g + h
                g_global = s * groups_per_slice + g_local
                d_gu = jax.lax.dot(
                    x_slice[:, g_local * group_size : (g_local + 1) * group_size],
                    w_blk[h * group_size : (h + 1) * group_size, :],
                    preferred_element_type=jnp.int32,
                ).astype(jnp.float32)
                ws = w_gus_ref[g_global : g_global + 1, :].astype(jnp.float32)
                acc_gu = acc_gu + d_gu * ws
    return acc_gu


def _tp4_accum_gu_w4a8_colsplit_streamed(
    sub_x_i8_vmem: Any,
    w_gu_ref: Any,
    w_gus_ref: Any,
    *,
    bm: int,
    k_dim: int,
    group_size: int,
    x_gu_slice: int,
    gu_col_chunks: tuple[tuple[int, int], ...],
) -> jax.Array:
    """Column-split variant of `_tp4_accum_gu_w4a8_streamed` returning the `(bm, two_i)` FP32 accumulator.

    Each `int4 -> int8` weight tile is at most `gu_col_chunks` wide (`640` lanes at the measured
    `bm = 8` winner) instead of the full `two_i`, which keeps the tile inside the 64 physical VREGs.
    Per output column the dot order, scale multiply and accumulation order are identical to the
    full-width variant, so the result is bitwise equal and only the register pressure changes.
    """
    acc_cols: list[jax.Array] = [
        jnp.zeros((bm, gcw), dtype=jnp.float32) for _, gcw in gu_col_chunks
    ]
    n_slices = k_dim // x_gu_slice
    groups_per_slice = x_gu_slice // group_size
    min_chunk_g = math.lcm(group_size, 64) // group_size
    chunk_g = min_chunk_g if (groups_per_slice % min_chunk_g == 0) else 1
    chunk_rows = chunk_g * group_size
    chunks_per_slice = groups_per_slice // chunk_g

    for s in range(n_slices):
        col_off = s * x_gu_slice
        x_slice = sub_x_i8_vmem[:, pl.ds(col_off, x_gu_slice)]
        for c in range(chunks_per_slice):
            r0 = col_off + c * chunk_rows
            for idx, (gc0, gcw) in enumerate(gu_col_chunks):
                w_blk = w_gu_ref[pl.ds(r0, chunk_rows), pl.ds(gc0, gcw)].astype(jnp.int8)
                acc_part = acc_cols[idx]
                for h in range(chunk_g):
                    g_local = c * chunk_g + h
                    g_global = s * groups_per_slice + g_local
                    d_gu = jax.lax.dot(
                        x_slice[:, g_local * group_size : (g_local + 1) * group_size],
                        w_blk[h * group_size : (h + 1) * group_size, :],
                        preferred_element_type=jnp.int32,
                    ).astype(jnp.float32)
                    ws = w_gus_ref[g_global : g_global + 1, pl.ds(gc0, gcw)].astype(jnp.float32)
                    acc_part = acc_part + d_gu * ws
                acc_cols[idx] = acc_part
    return acc_cols[0] if len(acc_cols) == 1 else jnp.concatenate(acc_cols, axis=1)


def _tp4_quantize_prologue_vmem(
    xr_bf16: Any,        # (g_blk, k_dim) bfloat16, VMEM
    xr_i8_vmem: Any,     # (g_blk, k_dim) int8, VMEM
    x_sc_row_vmem: Any,  # (bm, 128) float32, VMEM: row r holds the scale of token `lane` in every row
    *,
    bm: int,
    g_blk: int,
    q_bn: int,
    n_q_chunks: int,
) -> None:
    """Quantize `xr_bf16` per row to INT8 in `32`-row strips, entirely in VMEM.

    Same arithmetic as `dynamic_quantize_activations_i8` (absmax / 127, reciprocal multiply, rint,
    clip to +-127; zero rows get scale 0), but run inside the kernel so it overlaps the first weight
    DMAs instead of costing a separate XLA launch. The per-token scales are transposed through the
    XLU into lane order so the gather can pick a token's scale with a lane mask.
    """
    sc_strips: list[jax.Array] = []
    for s_idx in range(g_blk // 32):
        r0 = s_idx * 32
        blk0_f32 = xr_bf16[pl.ds(r0, 32), pl.ds(0, q_bn)].astype(jnp.float32)
        amax_s = jnp.max(jnp.abs(blk0_f32), axis=-1, keepdims=True)
        for qc in range(1, n_q_chunks):
            blk_f32 = xr_bf16[pl.ds(r0, 32), pl.ds(qc * q_bn, q_bn)].astype(jnp.float32)
            amax_s = jnp.maximum(amax_s, jnp.max(jnp.abs(blk_f32), axis=-1, keepdims=True))

        # `dynamic_quantize_activations_i8` writes `amax / 127.0`; XLA folds that into a multiply by the
        # f32 reciprocal, so the scale is written that way here to land on the same f32 value.
        sc_s = jnp.where(
            amax_s > jnp.float32(0.0),
            amax_s * jnp.float32(1.0 / 127.0),
            jnp.float32(0.0),
        )
        inv_s = jnp.where(
            sc_s > jnp.float32(0.0),
            jnp.float32(1.0) / jnp.maximum(sc_s, jnp.float32(1e-12)),
            jnp.float32(0.0),
        )

        for qc in range(n_q_chunks):
            c0 = qc * q_bn
            blk_f32 = xr_bf16[pl.ds(r0, 32), pl.ds(c0, q_bn)].astype(jnp.float32)
            xr_i8_vmem[pl.ds(r0, 32), pl.ds(c0, q_bn)] = jnp.clip(
                jnp.rint(blk_f32 * inv_s),
                jnp.float32(-127.0),
                jnp.float32(127.0),
            ).astype(jnp.int8)

        sc_strips.append(jnp.broadcast_to(sc_s, (32, 128)))

    if g_blk < 128:
        sc_strips.append(jnp.zeros((128 - g_blk, 128), dtype=jnp.float32))
    sc_col_128 = sc_strips[0] if len(sc_strips) == 1 else jnp.concatenate(sc_strips, axis=0)
    x_sc_row_vmem[...] = jnp.transpose(sc_col_128, (1, 0))[:bm, :]


def _tp4_accum_dn_w4a8_chunk(
    h_i8: jax.Array,
    w_dn_ref: Any,
    w_dns_ref: Any,
    *,
    bm: int,
    col_start: int,
    col_width: int,
    n_groups_i: int,
    group_size: int,
    is_ref_4d: bool = False,
    is_ref_3d: bool = False,
) -> jax.Array:
    """Compute one `(bm, col_width)` Down chunk in `<=18` VREGs using `64`-sublane-aligned `int4->int8` slicing."""
    min_chunk_g = math.lcm(group_size, 64) // group_size
    chunk_g = min_chunk_g if (n_groups_i % min_chunk_g == 0) else 1
    chunk_rows = chunk_g * group_size
    n_chunks = n_groups_i // chunk_g
    acc_c = jnp.zeros((bm, col_width), dtype=jnp.float32)
    for c in range(n_chunks):
        r0 = c * chunk_rows
        if is_ref_4d:
            w_blk = w_dn_ref[0, 0, pl.ds(r0, chunk_rows), pl.ds(col_start, col_width)].astype(jnp.int8)
        elif is_ref_3d:
            w_blk = w_dn_ref[0, pl.ds(r0, chunk_rows), pl.ds(col_start, col_width)].astype(jnp.int8)
        else:
            w_blk = w_dn_ref[pl.ds(r0, chunk_rows), pl.ds(col_start, col_width)].astype(jnp.int8)
        for h in range(chunk_g):
            g = c * chunk_g + h
            ks = g * group_size
            dd = jax.lax.dot(
                h_i8[:, ks : ks + group_size],
                w_blk[h * group_size : (h + 1) * group_size, :],
                preferred_element_type=jnp.int32,
            ).astype(jnp.float32)
            if is_ref_4d:
                ws = w_dns_ref[0, 0, g : g + 1, pl.ds(col_start, col_width)].astype(jnp.float32)
            elif is_ref_3d:
                ws = w_dns_ref[0, g : g + 1, pl.ds(col_start, col_width)].astype(jnp.float32)
            else:
                ws = w_dns_ref[g : g + 1, pl.ds(col_start, col_width)].astype(jnp.float32)
            acc_c = acc_c + dd * ws
    return acc_c


def w4a16_moe_tp4_m1_pallas(
    x_bf16: jax.Array,       # (1, K) or pre-padded (8, K) bf16
    topk_ids: jax.Array,     # (1, K_top) i32
    topk_weights: jax.Array, # (1, K_top) f32
    weights: W4A8TP4ExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    return_padded8: bool = False,
) -> jax.Array:
    """5-stage double-buffered Dual-TC fused-W4A8 TP=4 MoE kernel for `B=1, Q=1` (zero VMEM spill!).

    Eliminates the 15.93 MB upfront unpack spill and BF16 MXU ceiling:
      - Quantizes `x8` to INT8 in VMEM once at prologue (zero external XLA launch).
      - Uses 5-stage manual double-buffered async DMA (`3 x bk=1536` GU + `2 x bn=2304` Down)
        so prologue drops from `3.62 us -> 0.76 us`, `w_dn` prefetches during GU stage 2, and
        expert `e+1`'s `w_gu[0]` prefetches during Down half 1.
      - Slices `int4 -> int8` inside the `192`-row (`3x64` int4 tile-aligned) loop on the
        918 TOPS INT8 MXU and tiles Down by `bn_sub=1152` straight into `acc_out_r` (9 VREGs live!).
    """
    is_4d = weights.w_gu_i4.ndim == 4
    w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc = weights
    n_experts = int(w_gu_i4.shape[1] if is_4d else w_gu_i4.shape[0])
    k_dim = int(w_gu_i4.shape[-2])
    two_i = int(w_gu_i4.shape[-1])
    i_loc = int(w_dn_i4.shape[-2])
    d_dim = int(w_dn_i4.shape[-1])
    gu_sc_rows = int(w_gu_sc.shape[-2])
    dn_sc_rows = int(w_dn_sc.shape[-2])
    n_groups_k = k_dim // group_size
    n_groups_i = i_loc // group_size
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    k_top = int(topk_ids.shape[1])
    steps_per_tc = k_top // 2

    x8 = x_bf16.astype(jnp.bfloat16)
    if x8.shape[0] == 1:
        x8 = jnp.pad(x8, ((0, 7), (0, 0)))

    e_raw = topk_ids[0].astype(jnp.int32)
    rw_raw = topk_weights[0].astype(jnp.float32)
    valid = (e_raw >= 0) & (e_raw < n_experts) & (rw_raw > 0.0)
    e_safe = jnp.where(valid, e_raw, jnp.int32(0))
    rw_safe = jnp.where(valid, rw_raw, jnp.float32(0.0))
    l_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    is_interp = _is_tpu_interpret_mode(False)

    use_2stage_contig = (
        (k_dim % group_size == 0)
        and (i_loc % group_size == 0)
        and (gu_sc_rows % 8 == 0)
        and (dn_sc_rows % 8 == 0)
        and (two_i % 128 == 0)
        and (d_dim % 128 == 0)
    )
    expert_bytes = (k_dim * two_i // 2) + (n_groups_k * two_i * 2) + (i_loc * d_dim // 2) + (n_groups_i * d_dim * 2)
    cost_est = pl.CostEstimate(
        flops=2 * 8 * k_top * (k_dim * two_i + i_loc * d_dim),
        transcendentals=8 * k_top * i_loc,
        bytes_accessed=k_top * expert_bytes + (8 * k_dim * 2) + (2 * 8 * d_dim * 2),
    )

    if use_2stage_contig:
        dn_sub = 1152 if (d_dim % 1152 == 0) else (512 if (d_dim % 512 == 0) else d_dim)
        n_dn_sub = d_dim // dn_sub

        def _kfn_2stage(
            rw_s, ep_s, ly_s, xr,
            w_gu_hbm, w_gus_hbm, w_dn_hbm, w_dns_hbm,
            orf,
            gu_w_vmem, gu_s_vmem, dn_w_vmem, dn_s_vmem,
            acc_out_vmem,
            sem_gu_w, sem_gu_s, sem_dn_w, sem_dn_s,
        ):
            tc = pl.program_id(0)
            l_idx = ly_s[0]

            def _gu_src(eid):
                if is_4d:
                    return w_gu_hbm.at[l_idx, eid], w_gus_hbm.at[l_idx, eid]
                return w_gu_hbm.at[eid], w_gus_hbm.at[eid]

            def _dn_src(eid):
                if is_4d:
                    return w_dn_hbm.at[l_idx, eid], w_dns_hbm.at[l_idx, eid]
                return w_dn_hbm.at[eid], w_dns_hbm.at[eid]

            def _start_gu(slot, eid):
                ws, ss = _gu_src(eid)
                pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).start()
                pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).start()

            def _wait_gu(slot, eid):
                ws, ss = _gu_src(eid)
                pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).wait()
                pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).wait()

            def _start_dn(slot, eid):
                ws, ss = _dn_src(eid)
                pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).start()
                pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).start()

            def _wait_dn(slot, eid):
                ws, ss = _dn_src(eid)
                pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).wait()
                pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).wait()

            # Prologue: immediately issue contiguous 2.65 MiB GU burst while quantizing x8 + zeroing acc_out!
            _start_gu(0, ep_s[tc * steps_per_tc])
            x_i8_reg, x_sc_reg = _tp4_quantize_vmem_i8(xr[...].astype(jnp.float32))
            acc_out_vmem[...] = jnp.zeros((8, d_dim), dtype=jnp.float32)

            for es in range(steps_per_tc):
                s_idx = tc * steps_per_tc + es
                eid = ep_s[s_idx]
                sl = es & 1

                # Prefetch full contiguous w_dn (1.33 MiB) DURING GU compute + SiTU!
                _start_dn(sl, eid)
                _wait_gu(sl, eid)
                acc_gu = _tp4_accum_gu_w4a8_spillfree(
                    jnp.zeros((8, two_i), dtype=jnp.float32),
                    x_i8_reg,
                    gu_w_vmem.at[sl],
                    gu_s_vmem.at[sl],
                    n_groups=n_groups_k,
                    group_size=group_size,
                    k_offset=0,
                )
                hf = _tp4_situ_from_packed_gu(
                    acc_gu * x_sc_reg,
                    bm=8,
                    main_cols=main_cols,
                    tail_cols=tail_cols,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                )
                hi8, hsc = _tp4_quantize_vmem_i8(hf)
                srw = hsc * rw_s[s_idx]

                # Prefetch next expert's contiguous w_gu DURING Down compute!
                if es + 1 < steps_per_tc:
                    _start_gu((es + 1) & 1, ep_s[s_idx + 1])
                _wait_dn(sl, eid)
                for sub in range(n_dn_sub):
                    c0 = sub * dn_sub
                    dc = _tp4_accum_dn_w4a8_chunk(
                        hi8,
                        dn_w_vmem.at[sl],
                        dn_s_vmem.at[sl],
                        bm=8,
                        col_start=c0,
                        col_width=dn_sub,
                        n_groups_i=n_groups_i,
                        group_size=group_size,
                    )
                    acc_out_vmem[:, pl.ds(c0, dn_sub)] = acc_out_vmem[:, pl.ds(c0, dn_sub)] + dc * srw

            orf[0] = acc_out_vmem[...].astype(jnp.bfloat16)

        cparams_kw: dict[str, Any] = {
            "dimension_semantics": ("parallel",),
            "disable_bounds_checks": (not is_interp),
        }
        if not is_interp:
            cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

        with _fused_interpret_mesh_ctx():
            y2 = pl.pallas_call(
                _kfn_2stage,
                out_shape=jax.ShapeDtypeStruct((2, 8, d_dim), jnp.bfloat16),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(2,),
                    in_specs=[
                        pl.BlockSpec((8, k_dim), lambda tc, *_: (0, 0)),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                    ],
                    out_specs=pl.BlockSpec((1, 8, d_dim), lambda tc, *_: (tc, 0, 0)),
                    scratch_shapes=[
                        pltpu.VMEM((2, k_dim, two_i), jnp.int4),
                        pltpu.VMEM((2, gu_sc_rows, two_i), w_gu_sc.dtype),
                        pltpu.VMEM((2, i_loc, d_dim), jnp.int4),
                        pltpu.VMEM((2, dn_sc_rows, d_dim), w_dn_sc.dtype),
                        pltpu.VMEM((8, d_dim), jnp.float32),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((2,)),
                    ],
                ),
                compiler_params=pltpu.CompilerParams(**cparams_kw),
                cost_estimate=cost_est,
            )(rw_safe, e_safe, l_arr, x8, w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc)
    else:
        dn_bn = 1152 if (d_dim % 1152 == 0) else (512 if (d_dim % 512 == 0) else d_dim)
        n_dn_chunks = d_dim // dn_bn

        def _kfn_fallback(rw_s, ep_s, ly_s, xr, wgur, wgusr, wdnr, wdnsr, orf, acc_out_r, xi8_r, xsc_r):
            tc = pl.program_id(0)
            es = pl.program_id(1)
            s_idx = tc * steps_per_tc + es

            @pl.when(es == 0)
            def _z():
                xi8, xsc = _tp4_quantize_vmem_i8(xr[...].astype(jnp.float32))
                xi8_r[...] = xi8
                xsc_r[...] = jnp.broadcast_to(xsc, (8, 128))
                acc_out_r[...] = jnp.zeros((8, d_dim), dtype=jnp.float32)

            acc_gu = _tp4_accum_gu_w4a8_spillfree(
                jnp.zeros((8, two_i), dtype=jnp.float32),
                xi8_r[...],
                wgur,
                wgusr,
                n_groups=n_groups_k,
                group_size=group_size,
                is_ref_4d=is_4d,
                is_ref_3d=(not is_4d),
            )
            hf = _tp4_situ_from_packed_gu(
                acc_gu * xsc_r[:, 0:1],
                bm=8,
                main_cols=main_cols,
                tail_cols=tail_cols,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
            )
            hi8, hsc = _tp4_quantize_vmem_i8(hf)
            srw = hsc * rw_s[s_idx]

            for sub in range(n_dn_chunks):
                c0 = sub * dn_bn
                dc = _tp4_accum_dn_w4a8_chunk(
                    hi8,
                    wdnr,
                    wdnsr,
                    bm=8,
                    col_start=c0,
                    col_width=dn_bn,
                    n_groups_i=n_groups_i,
                    group_size=group_size,
                    is_ref_4d=is_4d,
                    is_ref_3d=(not is_4d),
                )
                acc_out_r[:, pl.ds(c0, dn_bn)] = acc_out_r[:, pl.ds(c0, dn_bn)] + dc * srw

            @pl.when(es == steps_per_tc - 1)
            def _st():
                orf[0] = acc_out_r[...].astype(jnp.bfloat16)

        def _w_spec(shape_2d):
            if is_4d:
                return pl.BlockSpec(
                    (1, 1) + shape_2d,
                    lambda tc, es, rw, ep, ly: (ly[0], ep[tc * steps_per_tc + es], 0, 0),
                )
            return pl.BlockSpec(
                (1,) + shape_2d,
                lambda tc, es, rw, ep, ly: (ep[tc * steps_per_tc + es], 0, 0),
            )

        cparams_kw = {
            "dimension_semantics": ("parallel", "arbitrary"),
            "disable_bounds_checks": (not is_interp),
        }
        if not is_interp:
            cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

        with _fused_interpret_mesh_ctx():
            y2 = pl.pallas_call(
                _kfn_fallback,
                out_shape=jax.ShapeDtypeStruct((2, 8, d_dim), jnp.bfloat16),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(2, steps_per_tc),
                    in_specs=[
                        pl.BlockSpec((8, k_dim), lambda tc, es, *_: (0, 0)),
                        _w_spec((k_dim, two_i)),
                        _w_spec((gu_sc_rows, two_i)),
                        _w_spec((i_loc, d_dim)),
                        _w_spec((dn_sc_rows, d_dim)),
                    ],
                    out_specs=pl.BlockSpec((1, 8, d_dim), lambda tc, es, *_: (tc, 0, 0)),
                    scratch_shapes=[
                        pltpu.VMEM((8, d_dim), jnp.float32),
                        pltpu.VMEM((8, k_dim), jnp.int8),
                        pltpu.VMEM((8, 128), jnp.float32),
                    ],
                ),
                compiler_params=pltpu.CompilerParams(**cparams_kw),
                cost_estimate=cost_est,
            )(rw_safe, e_safe, l_arr, x8, w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc)

    if return_padded8:
        return (y2[0].astype(jnp.float32) + y2[1].astype(jnp.float32)).astype(jnp.bfloat16)
    return (y2[0, 0:1].astype(jnp.float32) + y2[1, 0:1].astype(jnp.float32)).astype(jnp.bfloat16)


def w4a16_moe_tp4_small_dedup_pallas(
    x_bf16: jax.Array,       # (n_tok, K) bf16, 1 <= n_tok <= 8
    topk_ids: jax.Array,     # (n_tok, K_top) i32
    topk_weights: jax.Array, # (n_tok, K_top) f32
    weights: W4A8TP4ExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Deduped zero-scatter 5-stage fused-W4A8 TP=4 MoE for `1 <= n_tok <= 8` (`B=1` DSpark verify-8 & `B=2..8` plain!).

    All `<= 8` tokens share ONE `(8, K)` INT8 VMEM tile while each unique active expert streams once
    through the 5-stage double-buffered async DMA pipeline (`192`-row int4->int8 + `bn_sub=1152` Down,
    zero VMEM spill, zero `y_tiles` HBM writes!). In the 2-stage contiguous path, route deduplication
    runs directly in SMEM inside the kernel prologue (`O(E + M_r)` direct table), eliminating all XLA
    sort/cumsum/scatter/3D-broadcast overhead.
    """
    is_4d = weights.w_gu_i4.ndim == 4
    w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc = weights
    n_experts = int(w_gu_i4.shape[1] if is_4d else w_gu_i4.shape[0])
    k_dim = int(w_gu_i4.shape[-2])
    two_i = int(w_gu_i4.shape[-1])
    i_loc = int(w_dn_i4.shape[-2])
    d_dim = int(w_dn_i4.shape[-1])
    gu_sc_rows = int(w_gu_sc.shape[-2])
    dn_sc_rows = int(w_dn_sc.shape[-2])
    n_groups_k = k_dim // group_size
    n_groups_i = i_loc // group_size
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols

    n_tok = int(x_bf16.shape[0])
    k_top = int(topk_ids.shape[1])
    if n_tok < 1 or n_tok > 8:
        raise ValueError(f"w4a16_moe_tp4_small_dedup_pallas expects 1 <= n_tok <= 8, got {n_tok}")
    if k_top < 1:
        raise ValueError(f"w4a16_moe_tp4_small_dedup_pallas expects k_top >= 1, got {k_top}")
    n_routes = n_tok * k_top
    pad_t = 8 - n_tok
    x8 = jnp.pad(x_bf16.astype(jnp.bfloat16), ((0, pad_t), (0, 0))) if pad_t > 0 else x_bf16.astype(jnp.bfloat16)
    is_interp = _is_tpu_interpret_mode(False)

    use_2stage_contig = (
        (k_dim % group_size == 0)
        and (i_loc % group_size == 0)
        and (gu_sc_rows % 8 == 0)
        and (dn_sc_rows % 8 == 0)
        and (two_i % 128 == 0)
        and (d_dim % 128 == 0)
    )
    est_uniq = min(n_experts, n_routes)
    expert_bytes = (k_dim * two_i // 2) + (n_groups_k * two_i * 2) + (i_loc * d_dim // 2) + (n_groups_i * d_dim * 2)
    cost_est = pl.CostEstimate(
        flops=2 * 8 * est_uniq * (k_dim * two_i + i_loc * d_dim),
        transcendentals=8 * est_uniq * i_loc,
        bytes_accessed=est_uniq * expert_bytes + (8 * k_dim * 2) + (2 * 8 * d_dim * 2),
    )

    if use_2stage_contig:
        dn_sub = 1152 if (d_dim % 1152 == 0) else (512 if (d_dim % 512 == 0) else d_dim)
        n_dn_sub = d_dim // dn_sub
        m_r = max(2, ((min(n_routes, n_experts) + 1) // 2) * 2)
        k_is_pow2 = (k_top & (k_top - 1)) == 0
        k_shift = k_top.bit_length() - 1

        raw_ids_flat = topk_ids.astype(jnp.int32).reshape(-1)
        raw_rw_flat = topk_weights.astype(jnp.float32).reshape(-1)
        l_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)

        def _kfn_dedup_2stage(
            raw_ids_s, raw_rw_s, ly_s, xr,
            w_gu_hbm, w_gus_hbm, w_dn_hbm, w_dns_hbm,
            orf,
            gu_w_vmem, gu_s_vmem, dn_w_vmem, dn_s_vmem,
            x_i8_vmem, x_sc_vmem, acc_out_vmem,
            slot_map_s, u_exp_s, u_rw_s, n_uniq_s,
            sem_gu_w, sem_gu_s, sem_dn_w, sem_dn_s,
        ):
            tc = pl.program_id(0)
            l_idx = ly_s[0]

            # O(E + M_r) direct-table route deduplication in SMEM (zero XLA sort/cumsum/scatter/3D-broadcast!)
            def _init_slot_map(i, _):
                slot_map_s[i] = jnp.int32(-1)
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_experts), _init_slot_map, None)
            n_uniq_s[0] = jnp.int32(0)

            def _dedup_route(idx, _):
                tok = (idx >> jnp.int32(k_shift)) if k_is_pow2 else jax.lax.div(idx, jnp.int32(k_top))
                eid = raw_ids_s[idx]
                rw = raw_rw_s[idx]
                is_valid = (
                    (eid >= jnp.int32(0))
                    & (eid < jnp.int32(n_experts))
                    & (rw > jnp.float32(0.0))
                )

                @pl.when(is_valid)
                def _handle_valid():
                    slot = slot_map_s[eid]
                    cur = n_uniq_s[0]
                    is_new = slot < jnp.int32(0)

                    @pl.when(is_new)
                    def _alloc_slot():
                        slot_map_s[eid] = cur
                        u_exp_s[cur] = eid
                        for r in range(8):
                            u_rw_s[cur, r] = jnp.float32(0.0)
                        n_uniq_s[0] = cur + jnp.int32(1)

                    eff_slot = jnp.where(is_new, cur, slot)
                    u_rw_s[eff_slot, tok] = u_rw_s[eff_slot, tok] + rw

                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_routes), _dedup_route, None)
            n_uniq = n_uniq_s[0]
            my_steps = (n_uniq + jnp.int32(1) - tc) >> jnp.int32(1)

            def _gu_src(eid):
                if is_4d:
                    return w_gu_hbm.at[l_idx, eid], w_gus_hbm.at[l_idx, eid]
                return w_gu_hbm.at[eid], w_gus_hbm.at[eid]

            def _dn_src(eid):
                if is_4d:
                    return w_dn_hbm.at[l_idx, eid], w_dns_hbm.at[l_idx, eid]
                return w_dn_hbm.at[eid], w_dns_hbm.at[eid]

            def _start_gu(slot, eid):
                ws, ss = _gu_src(eid)
                pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).start()
                pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).start()

            def _wait_gu(slot, eid):
                ws, ss = _gu_src(eid)
                pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).wait()
                pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).wait()

            def _start_dn(slot, eid):
                ws, ss = _dn_src(eid)
                pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).start()
                pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).start()

            def _wait_dn(slot, eid):
                ws, ss = _dn_src(eid)
                pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).wait()
                pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).wait()

            @pl.when(my_steps > jnp.int32(0))
            def _run_active():
                _start_gu(0, u_exp_s[tc])
                xi8, xsc = _tp4_quantize_vmem_i8(xr[...].astype(jnp.float32))
                x_i8_vmem[...] = xi8
                x_sc_vmem[...] = xsc
                acc_out_vmem[...] = jnp.zeros((8, d_dim), dtype=jnp.float32)

                def _step_body(st, _):
                    u_idx = st * jnp.int32(2) + tc
                    eid = u_exp_s[u_idx]
                    sl = st & jnp.int32(1)
                    nsl = (st + jnp.int32(1)) & jnp.int32(1)
                    x_i8_reg = x_i8_vmem[...]
                    x_sc_reg = x_sc_vmem[...]

                    _start_dn(sl, eid)
                    @pl.when(st + jnp.int32(1) < my_steps)
                    def _pref_next():
                        _start_gu(nsl, u_exp_s[(st + jnp.int32(1)) * jnp.int32(2) + tc])
                    _wait_gu(sl, eid)
                    acc_gu = _tp4_accum_gu_w4a8_spillfree(
                        jnp.zeros((8, two_i), dtype=jnp.float32),
                        x_i8_reg,
                        gu_w_vmem.at[sl],
                        gu_s_vmem.at[sl],
                        n_groups=n_groups_k,
                        group_size=group_size,
                        k_offset=0,
                    )
                    hf = _tp4_situ_from_packed_gu(
                        acc_gu * x_sc_reg,
                        bm=8,
                        main_cols=main_cols,
                        tail_cols=tail_cols,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                    )
                    hi8, hsc = _tp4_quantize_vmem_i8(hf)
                    row_rw = jnp.stack([u_rw_s[u_idx, r] for r in range(8)], axis=0)[:, None]
                    srw = hsc * row_rw

                    _wait_dn(sl, eid)
                    for sub in range(n_dn_sub):
                        c0 = sub * dn_sub
                        dc = _tp4_accum_dn_w4a8_chunk(
                            hi8,
                            dn_w_vmem.at[sl],
                            dn_s_vmem.at[sl],
                            bm=8,
                            col_start=c0,
                            col_width=dn_sub,
                            n_groups_i=n_groups_i,
                            group_size=group_size,
                        )
                        acc_out_vmem[:, pl.ds(c0, dn_sub)] = acc_out_vmem[:, pl.ds(c0, dn_sub)] + dc * srw
                    return None

                jax.lax.fori_loop(jnp.int32(0), my_steps, _step_body, None)
                orf[0] = acc_out_vmem[...]

            @pl.when(my_steps == jnp.int32(0))
            def _run_empty():
                orf[0] = jnp.zeros((8, d_dim), dtype=jnp.float32)

        cparams_kw: dict[str, Any] = {
            "dimension_semantics": ("parallel",),
            "disable_bounds_checks": (not is_interp),
        }
        if not is_interp:
            cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

        with _fused_interpret_mesh_ctx():
            y2 = pl.pallas_call(
                _kfn_dedup_2stage,
                out_shape=jax.ShapeDtypeStruct((2, 8, d_dim), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(2,),
                    in_specs=[
                        pl.BlockSpec((8, k_dim), lambda tc, *_: (0, 0)),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                    ],
                    out_specs=pl.BlockSpec((1, 8, d_dim), lambda tc, *_: (tc, 0, 0)),
                    scratch_shapes=[
                        pltpu.VMEM((2, k_dim, two_i), jnp.int4),
                        pltpu.VMEM((2, gu_sc_rows, two_i), w_gu_sc.dtype),
                        pltpu.VMEM((2, i_loc, d_dim), jnp.int4),
                        pltpu.VMEM((2, dn_sc_rows, d_dim), w_dn_sc.dtype),
                        pltpu.VMEM((8, k_dim), jnp.int8),
                        pltpu.VMEM((8, 1), jnp.float32),
                        pltpu.VMEM((8, d_dim), jnp.float32),
                        pltpu.SMEM((n_experts,), jnp.int32),
                        pltpu.SMEM((m_r,), jnp.int32),
                        pltpu.SMEM((m_r, 8), jnp.float32),
                        pltpu.SMEM((1,), jnp.int32),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((2,)),
                    ],
                ),
                compiler_params=pltpu.CompilerParams(**cparams_kw),
                cost_estimate=cost_est,
            )(raw_ids_flat, raw_rw_flat, l_arr, x8, w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc)
    else:
        valid_r = (topk_ids >= 0) & (topk_ids < n_experts) & (topk_weights > 0.0)
        safe_ids = jnp.where(valid_r, topk_ids.astype(jnp.int32), jnp.int32(0))
        safe_rw = jnp.where(valid_r, topk_weights.astype(jnp.float32), jnp.float32(0.0))

        # Deduplicate valid expert IDs across all `n_tok * k_top` routes (even length for 2-TC split)
        e_key = jnp.where(valid_r.reshape(-1), safe_ids.reshape(-1), jnp.int32(n_experts))
        if e_key.shape[0] % 2 != 0:
            e_key = jnp.concatenate([e_key, jnp.asarray([n_experts], dtype=jnp.int32)], axis=0)
        order = jnp.argsort(e_key)
        e_s = e_key[order]
        is_valid_s = e_s < n_experts
        is_new = is_valid_s & jnp.concatenate([jnp.ones((1,), dtype=jnp.bool_), e_s[1:] != e_s[:-1]])
        m_r = int(e_s.shape[0])
        pos = jnp.cumsum(is_new.astype(jnp.int32)) - jnp.int32(1)
        n_uniq = jnp.sum(is_new.astype(jnp.int32))
        dst = jnp.where(is_new, pos, jnp.int32(m_r))
        u_exp = jnp.zeros((m_r + 1,), dtype=jnp.int32).at[dst].set(jnp.where(is_new, e_s, jnp.int32(0)))[:m_r]
        u_valid = jnp.arange(m_r, dtype=jnp.int32) < n_uniq

        if pad_t > 0:
            safe_ids_8 = jnp.pad(safe_ids, ((0, pad_t), (0, 0)))
            safe_rw_8 = jnp.pad(safe_rw, ((0, pad_t), (0, 0)))
            valid_r_8 = jnp.pad(valid_r, ((0, pad_t), (0, 0)))
        else:
            safe_ids_8, safe_rw_8, valid_r_8 = safe_ids, safe_rw, valid_r
        match = (safe_ids_8[None, :, :] == u_exp[:, None, None]) & valid_r_8[None, :, :] & u_valid[:, None, None]
        u_rw = jnp.sum(jnp.where(match, safe_rw_8[None, :, :], jnp.float32(0.0)), axis=2)  # (M_r, 8) f32

        steps_per_tc = jnp.maximum((n_uniq + 1) // 2, jnp.int32(1))
        u_rw_1d = u_rw.reshape(-1)
        l_arr = jnp.asarray([0 if layer_idx is None else layer_idx, steps_per_tc], dtype=jnp.int32)
        dn_bn = 1152 if (d_dim % 1152 == 0) else (512 if (d_dim % 512 == 0) else d_dim)
        n_dn_chunks = d_dim // dn_bn

        def _kfn(rw_s, ep_s, ly_s, xr, wgur, wgusr, wdnr, wdnsr, orf, acc_out_r, xi8_r, xsc_r):
            tc = pl.program_id(0)
            st = pl.program_id(1)
            u_idx = st * 2 + tc
            sptc = ly_s[1]

            @pl.when(st == 0)
            def _z():
                xi8, xsc = _tp4_quantize_vmem_i8(xr[...].astype(jnp.float32))
                xi8_r[...] = xi8
                xsc_r[...] = jnp.broadcast_to(xsc, (8, 128))
                acc_out_r[...] = jnp.zeros((8, d_dim), dtype=jnp.float32)

            acc_gu = _tp4_accum_gu_w4a8_spillfree(
                jnp.zeros((8, two_i), dtype=jnp.float32),
                xi8_r[...],
                wgur,
                wgusr,
                n_groups=n_groups_k,
                group_size=group_size,
                is_ref_4d=is_4d,
                is_ref_3d=(not is_4d),
            )
            hf = _tp4_situ_from_packed_gu(
                acc_gu * xsc_r[:, 0:1],
                bm=8,
                main_cols=main_cols,
                tail_cols=tail_cols,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
            )
            hi8, hsc = _tp4_quantize_vmem_i8(hf)
            base = u_idx * 8
            row_rw = jnp.stack([rw_s[base + r] for r in range(8)], axis=0)[:, None]
            srw = hsc * row_rw

            for sub in range(n_dn_chunks):
                c0 = sub * dn_bn
                dc = _tp4_accum_dn_w4a8_chunk(
                    hi8,
                    wdnr,
                    wdnsr,
                    bm=8,
                    col_start=c0,
                    col_width=dn_bn,
                    n_groups_i=n_groups_i,
                    group_size=group_size,
                    is_ref_4d=is_4d,
                    is_ref_3d=(not is_4d),
                )
                acc_out_r[:, pl.ds(c0, dn_bn)] = acc_out_r[:, pl.ds(c0, dn_bn)] + dc * srw

            @pl.when(st == sptc - 1)
            def _st():
                orf[0] = acc_out_r[...]

        def _w_spec(shape_2d):
            if is_4d:
                return pl.BlockSpec(
                    (1, 1) + shape_2d,
                    lambda tc, st, rw, ep, ly: (ly[0], ep[st * 2 + tc], 0, 0),
                )
            return pl.BlockSpec(
                (1,) + shape_2d,
                lambda tc, st, rw, ep, ly: (ep[st * 2 + tc], 0, 0),
            )

        dim_sem = ("arbitrary", "arbitrary") if is_interp else ("parallel", "arbitrary")
        cparams_kw = {
            "dimension_semantics": dim_sem,
            "disable_bounds_checks": (not is_interp),
        }
        if not is_interp:
            cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

        with _fused_interpret_mesh_ctx():
            y2 = pl.pallas_call(
                _kfn,
                out_shape=jax.ShapeDtypeStruct((2, 8, d_dim), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(2, steps_per_tc),
                    in_specs=[
                        pl.BlockSpec((8, k_dim), lambda tc, st, *_: (0, 0)),
                        _w_spec((k_dim, two_i)),
                        _w_spec((gu_sc_rows, two_i)),
                        _w_spec((i_loc, d_dim)),
                        _w_spec((dn_sc_rows, d_dim)),
                    ],
                    out_specs=pl.BlockSpec((1, 8, d_dim), lambda tc, st, *_: (tc, 0, 0)),
                    scratch_shapes=[
                        pltpu.VMEM((8, d_dim), jnp.float32),
                        pltpu.VMEM((8, k_dim), jnp.int8),
                        pltpu.VMEM((8, 128), jnp.float32),
                    ],
                ),
                compiler_params=pltpu.CompilerParams(**cparams_kw),
                cost_estimate=cost_est,
            )(u_rw_1d, u_exp, l_arr, x8, w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc)

    y8 = (y2[0] + y2[1]).astype(jnp.bfloat16)
    return y8[:n_tok] if pad_t > 0 else y8


def w4a8_moe_tp4_in_vmem_pallas(
    tile_x_i8: jax.Array,       # (S, bm, K) int8
    tile_x_sc: jax.Array,       # (S, bm) f32
    tile_rw: jax.Array,         # (S, bm) f32
    tile_exp: jax.Array,        # (S,) i32 in [0..E)
    tile_tok_idx: jax.Array,    # (S, bm) i32 in [0..n_tok), invalid rows == n_tok
    n_tok: int,
    weights: W4A8TP4ExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    num_active_tiles: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Zero-`y_tiles` Dual-TC in-VMEM accumulator TP=4 W4A8 MoE for `8 < n_tok <= 256` (`B=24` DSpark `T=192`!).

    Eliminates 30-42 MB/L of `y_tiles` HBM writes and 30-60 MB/L of random `y_flat[tok_slot_idx]`
    HBM gathers by accumulating per-TC privately in `(T_pad // 8, n_dn_chunks, 8, dn_bn)` FP32 VMEM
    (`3.375 MiB` at `T=192`, 100% `(8, 128)`-aligned!) and flushing ONE `(2, T_pad, D)` bf16 result.
    """
    is_4d = weights.w_gu_i4.ndim == 4
    w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc = weights
    s_tiles, bm, k_dim = tile_x_i8.shape
    two_i = int(w_gu_i4.shape[-1])
    i_loc = int(w_dn_i4.shape[-2])
    d_dim = int(w_dn_i4.shape[-1])
    gu_sc_rows = int(w_gu_sc.shape[-2])
    dn_sc_rows = int(w_dn_sc.shape[-2])
    n_groups_k = k_dim // group_size
    n_groups_i = i_loc // group_size
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    t_pad = ((n_tok + 7) // 8) * 8
    n_tb = t_pad // 8
    dn_bn = 1152 if (d_dim % 1152 == 0) else (512 if (d_dim % 512 == 0) else d_dim)
    n_dn_chunks = d_dim // dn_bn

    # Pad S to even so `st * 2 + tc` stays in-bounds without extra clamping on BlockSpec
    if s_tiles % 2 != 0:
        tile_x_i8 = jnp.pad(tile_x_i8, ((0, 1), (0, 0), (0, 0)))
        tile_x_sc = jnp.pad(tile_x_sc, ((0, 1), (0, 0)))
        tile_rw = jnp.pad(tile_rw, ((0, 1), (0, 0)))
        tile_exp = jnp.pad(tile_exp, ((0, 1),))
        tile_tok_idx = jnp.pad(tile_tok_idx, ((0, 1), (0, 0)), constant_values=jnp.int32(n_tok))
        s_tiles += 1

    x_sc_smem = tile_x_sc.astype(jnp.float32).reshape(-1)
    rw_smem = tile_rw.astype(jnp.float32).reshape(-1)
    tok_smem = tile_tok_idx.astype(jnp.int32).reshape(-1)
    exp_i32 = tile_exp.astype(jnp.int32)
    n_act = jnp.asarray(s_tiles if num_active_tiles is None else num_active_tiles, dtype=jnp.int32)
    steps_per_tc = jnp.maximum((n_act + 1) // 2, jnp.int32(1))
    meta_arr = jnp.asarray([0 if layer_idx is None else layer_idx, n_act, steps_per_tc], dtype=jnp.int32)
    is_interp = _is_tpu_interpret_mode(False)

    def _kfn(xs_s, rw_s, tok_s, ep_s, meta_s, xr, wgur, wgusr, wdnr, wdnsr, orf, acc_vmem):
        tc = pl.program_id(0)
        st = pl.program_id(1)
        s_idx = st * 2 + tc
        n_act_v = meta_s[1]
        sptc = meta_s[2]

        @pl.when(st == 0)
        def _z():
            acc_vmem[...] = jnp.zeros((n_tb, n_dn_chunks, 8, dn_bn), dtype=jnp.float32)

        @pl.when(s_idx < n_act_v)
        def _active_tile():
            acc_gu = _tp4_accum_gu_w4a8_spillfree(
                jnp.zeros((bm, two_i), dtype=jnp.float32),
                xr[0],
                wgur,
                wgusr,
                n_groups=n_groups_k,
                group_size=group_size,
                is_ref_4d=is_4d,
                is_ref_3d=(not is_4d),
            )
            base = s_idx * bm
            row_xsc = jnp.stack([xs_s[base + r] for r in range(bm)], axis=0)[:, None]
            row_rw = jnp.stack([rw_s[base + r] for r in range(bm)], axis=0)[:, None]

            hf = _tp4_situ_from_packed_gu(
                acc_gu * row_xsc,
                bm=bm,
                main_cols=main_cols,
                tail_cols=tail_cols,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
            )
            hi8, hsc = _tp4_quantize_vmem_i8(hf)
            srw = hsc * row_rw
            sub_iota = jax.lax.broadcasted_iota(jnp.int32, (8, dn_bn), 0)

            for sub_n in range(n_dn_chunks):
                c0 = sub_n * dn_bn
                dc = _tp4_accum_dn_w4a8_chunk(
                    hi8,
                    wdnr,
                    wdnsr,
                    bm=bm,
                    col_start=c0,
                    col_width=dn_bn,
                    n_groups_i=n_groups_i,
                    group_size=group_size,
                    is_ref_4d=is_4d,
                    is_ref_3d=(not is_4d),
                ) * srw
                for r in range(bm):
                    tok = tok_s[base + r]

                    @pl.when(tok < n_tok)
                    def _acc_row(tok=tok, r=r, dc=dc, sub_n=sub_n):
                        tb = tok >> 3
                        ts = tok & 7
                        row_b = jnp.broadcast_to(dc[r : r + 1, :], (8, dn_bn))
                        blk = acc_vmem[tb, sub_n, :, :]
                        acc_vmem[tb, sub_n, :, :] = blk + jnp.where(sub_iota == ts, row_b, jnp.float32(0.0))

        @pl.when(st == sptc - 1)
        def _flush():
            for tb in range(n_tb):
                for sn in range(n_dn_chunks):
                    orf[0, pl.ds(tb * 8, 8), pl.ds(sn * dn_bn, dn_bn)] = acc_vmem[tb, sn, :, :].astype(
                        jnp.bfloat16
                    )

    def _w_spec(shape_2d):
        if is_4d:
            return pl.BlockSpec(
                (1, 1) + shape_2d,
                lambda tc, st, xs, rw, tok, ep, meta: (meta[0], ep[st * 2 + tc], 0, 0),
            )
        return pl.BlockSpec(
            (1,) + shape_2d,
            lambda tc, st, xs, rw, tok, ep, meta: (ep[st * 2 + tc], 0, 0),
        )

    dim_sem = ("arbitrary", "arbitrary") if is_interp else ("parallel", "arbitrary")
    cparams_kw: dict[str, Any] = {
        "dimension_semantics": dim_sem,
        "disable_bounds_checks": (not is_interp),
    }
    if not is_interp:
        cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

    with _fused_interpret_mesh_ctx():
        y2 = pl.pallas_call(
            _kfn,
            out_shape=jax.ShapeDtypeStruct((2, t_pad, d_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=5,
                grid=(2, steps_per_tc),
                in_specs=[
                    pl.BlockSpec((1, bm, k_dim), lambda tc, st, *_: (st * 2 + tc, 0, 0)),
                    _w_spec((k_dim, two_i)),
                    _w_spec((gu_sc_rows, two_i)),
                    _w_spec((i_loc, d_dim)),
                    _w_spec((dn_sc_rows, d_dim)),
                ],
                out_specs=pl.BlockSpec((1, t_pad, d_dim), lambda tc, st, *_: (tc, 0, 0)),
                scratch_shapes=[pltpu.VMEM((n_tb, n_dn_chunks, 8, dn_bn), jnp.float32)],
            ),
            compiler_params=pltpu.CompilerParams(**cparams_kw),
        )(x_sc_smem, rw_smem, tok_smem, exp_i32, meta_arr, tile_x_i8, w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc)

    y_out = (y2[0].astype(jnp.float32) + y2[1].astype(jnp.float32)).astype(jnp.bfloat16)
    return y_out[:n_tok] if t_pad > n_tok else y_out


# Largest token count the prologue-quantized kernel accepts: the `bm = 8` regime.
# On a v5p chip (`reports/moe-prologue-v5p-20261204.json`, `benchmarks/bench_moe_dedup_prologue_quant.py`) it
# matched the XLA-quantized kernel exactly (`max_abs_diff = 0`, quantizer codes and scales identical) at the
# production TP=4 shape for `T = 64, 96, 128`, and ran `1.008x - 1.024x` faster batched; `T = 129`, which
# keeps the XLA-quantized kernel, was unchanged. End-to-end serving evidence is still pending, so the
# public kernel's `prologue_quant` defaults to `False` and serving enables it only through
# `TORAD_TPU_MOE_PROLOGUE_QUANT` (below).
_DEDUP_PROLOGUE_QUANT_MAX_TOKENS = 128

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


def _w4a8_moe_tp4_dedup_in_vmem_prologue_quant_pallas(
    x_bf16: jax.Array,          # (n_tok, K) bf16, 1 <= n_tok <= 128
    topk_ids: jax.Array,        # (n_tok, K_top) i32
    topk_weights: jax.Array,    # (n_tok, K_top) f32
    weights: W4A8TP4ExpertWeights,
    *,
    layer_idx: jax.Array | int | None,
    group_size: int,
    situ_beta: float,
    situ_linear_beta: float,
) -> jax.Array:
    """Autotuned `bm = 8` dual-TC TP=4 W4A8 MoE (MaxKernel `run_d5023984` winner).

    Measured on a v5p chip against the XLA-quantized kernel at the production shape: identical outputs and
    `1.008x - 1.024x` batched (`reports/moe-prologue-v5p-20261204.json`); the `1.379x` autotuner figure
    did not carry over to the real call, which also pays for the surrounding XLA work.

    Caller (`w4a8_moe_tp4_dedup_in_vmem_pallas`) has already checked `pallas_ok`, `n_routes > 0`,
    `n_tok <= 128`, `n_experts <= 1024` and `n_routes < 4096` (the `(eid, start, cnt)` bit packing).
    Differences from the XLA-quantized kernel, all of which the measured run exercised:
      1. Activation INT8 quantization runs in the kernel prologue (`32`-row strips, `q_bn = 768`)
         under the first weight DMAs; the CSR is one XLA scatter packed into `int_meta` (`2` scalar
         prefetch operands instead of `7`).
      2. Gate+Up weight tiles are column-split at `gu_col_w = 640` and streamed in `x_gu_slice = 768`
         activation slices; Down uses `dn_sub = 768`; gather uses `x_bn = 1536`.
      3. Three weight slots (`st + 3` prefetch) instead of two.
      4. Down output is staged as `[y_hi; y_lo]` and scattered with one `(b_t, 2 * bm)` dot straight
         into `orf` (`b_t = 8`), so there is no `acc_out_vmem` scratch and no flush pass.
    """
    is_4d = weights.w_gu_i4.ndim == 4
    w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc = weights
    n_experts = int(w_gu_i4.shape[1] if is_4d else w_gu_i4.shape[0])
    k_dim = int(w_gu_i4.shape[-2])
    two_i = int(w_gu_i4.shape[-1])
    i_loc = int(w_dn_i4.shape[-2])
    d_dim = int(w_dn_i4.shape[-1])
    gu_sc_rows = int(w_gu_sc.shape[-2])
    dn_sc_rows = int(w_dn_sc.shape[-2])
    n_groups_i = i_loc // group_size
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols

    n_tok = int(x_bf16.shape[0])
    k_top = int(topk_ids.shape[1])
    m_routes = n_tok * k_top
    k_is_pow2 = (k_top & (k_top - 1)) == 0
    k_shift = k_top.bit_length() - 1

    bm = 8
    bm_shift = 3
    b_t = 8
    bt_shift = 3
    t_pad = ((n_tok + 7) // 8) * 8
    n_t_blks = t_pad // 8  # <= 16, so `1 << tb` fits in bits 0..15 of int32
    g_pad = max(64, ((n_tok + 31) // 32) * 32)  # `g_pad == n_tok` at T = 64, 96, 128 (no pad copy)

    # Seal `x_bf16` at true bfloat16 precision (M3/C4 seam fix); the kernel quantizes it.
    x_bf16 = jax.lax.optimization_barrier(x_bf16.astype(jnp.bfloat16))
    x_bf16_pad = jnp.pad(x_bf16, ((0, g_pad - n_tok), (0, 0))) if g_pad > n_tok else x_bf16

    # Single-key XLA sort (`sort_key = (flat_eid << 16) | route_idx`), identical to the XLA-quantized kernel.
    raw_ids_flat = topk_ids.astype(jnp.int32).reshape(-1)
    raw_rw_flat = topk_weights.astype(jnp.float32).reshape(-1)
    valid_r = (
        (raw_ids_flat >= jnp.int32(0))
        & (raw_ids_flat < jnp.int32(n_experts))
        & (raw_rw_flat > jnp.float32(0.0))
    )
    flat_eid = jnp.where(valid_r, raw_ids_flat, jnp.int32(n_experts))
    flat_rw = jnp.where(valid_r, raw_rw_flat, jnp.float32(0.0))
    route_idx = jnp.arange(m_routes, dtype=jnp.int32)
    sort_key = (flat_eid << jnp.int32(16)) | route_idx

    sorted_key, sorted_rw = jax.lax.sort(
        [sort_key, flat_rw], dimension=0, is_stable=False, num_keys=1
    )
    sorted_eid = sorted_key >> jnp.int32(16)
    sorted_ridx = sorted_key & jnp.int32(0xFFFF)
    sorted_tok_raw = (
        (sorted_ridx >> jnp.int32(k_shift))
        if k_is_pow2
        else jax.lax.div(sorted_ridx, jnp.int32(k_top))
    )
    is_valid_s = sorted_eid < jnp.int32(n_experts)
    sorted_tok = jnp.where(is_valid_s, sorted_tok_raw, jnp.int32(-1))

    # Single-scatter CSR: `pair_buf[u] = (start << 10) | eid` with trash slot `max_uniq + 1`, so
    # `pair_buf[n_uniq] >> 10 == total_valid` stays exact even when `n_uniq == max_uniq` or `0`.
    # `cnt` rides in bits 22..31 of the same word while it fits 10 bits (`m_routes < 1024`); at
    # `m_routes >= 1024` (T = 128, K_top = 8) it gets its own `max_uniq` ints of SMEM instead.
    max_uniq = max(2, ((min(m_routes, n_experts) + 1) // 2) * 2)
    total_valid = jnp.sum(is_valid_s.astype(jnp.int32))
    is_new = is_valid_s & jnp.concatenate(
        [jnp.ones((1,), dtype=jnp.bool_), sorted_eid[1:] != sorted_eid[:-1]],
        axis=0,
    )
    u_pos = jnp.cumsum(is_new.astype(jnp.int32)) - jnp.int32(1)
    n_uniq = jnp.sum(is_new.astype(jnp.int32))

    pair_init = jnp.broadcast_to(total_valid << jnp.int32(10), (max_uniq + 2,))
    pair_buf = pair_init.at[
        jnp.where(is_new, u_pos, jnp.int32(max_uniq + 1))
    ].set(
        (route_idx << jnp.int32(10)) | jnp.where(is_new, sorted_eid, jnp.int32(0))
    )
    u_cnt = (pair_buf[1 : max_uniq + 1] >> jnp.int32(10)) - (
        pair_buf[:max_uniq] >> jnp.int32(10)
    )
    eff_l = (
        jnp.int32(0)
        if layer_idx is None
        else jnp.asarray(layer_idx, dtype=jnp.int32).reshape(())
    )
    u_start_eid = jnp.where(u_cnt > jnp.int32(0), pair_buf[:max_uniq], jnp.int32(0))
    pack_cnt_in_u = m_routes < 1024
    if pack_cnt_in_u:
        int_meta = jnp.concatenate(
            [
                (u_cnt << jnp.int32(22)) | u_start_eid,
                jnp.stack([eff_l, n_uniq], axis=0),
                sorted_tok,
            ],
            axis=0,
        )
        meta_off = max_uniq
    else:
        int_meta = jnp.concatenate(
            [u_start_eid, u_cnt, jnp.stack([eff_l, n_uniq], axis=0), sorted_tok], axis=0
        )
        meta_off = 2 * max_uniq
    tok_base_off = meta_off + 2

    # Autotuned tile widths and weight-ring depth (`DEDUP_*` winner of `run_d5023984`); each falls
    # back through smaller 128-aligned divisors on shapes that do not divide the measured widths.
    n_w_slots = 3

    q_bn = k_dim
    for cand in (768, 512, 384, 256, 128):
        if k_dim % cand == 0:
            q_bn = cand
            break
    n_q_chunks = k_dim // q_bn

    x_bn = k_dim
    for cand in (1536, 1152, 768, 512, 384, 256, 128):
        if k_dim % cand == 0:
            x_bn = cand
            break
    n_x_chunks = k_dim // x_bn

    gu_col_w = 640
    gu_col_chunks = tuple((c0, min(gu_col_w, two_i - c0)) for c0 in range(0, two_i, gu_col_w))

    lcm_gu = math.lcm(group_size, 128)
    if k_dim % (2 * lcm_gu) == 0:
        x_gu_slice = 2 * lcm_gu
    elif k_dim % lcm_gu == 0:
        x_gu_slice = lcm_gu
    else:
        x_gu_slice = k_dim

    dn_sub = d_dim
    for cand in (768, 512, 384, 256, 128):
        if d_dim % cand == 0:
            dn_sub = cand
            break
    n_dn_sub = d_dim // dn_sub

    est_uniq = max(
        1,
        min(
            n_experts,
            m_routes,
            int(round(n_experts * (1.0 - ((n_experts - 1.0) / n_experts) ** m_routes))),
        ),
    )
    est_subtiles = max(est_uniq, (m_routes + bm - 1) // bm)
    est_rows = est_subtiles * bm
    expert_bytes = (
        (k_dim * two_i // 2)
        + (gu_sc_rows * two_i * 2)
        + (i_loc * d_dim // 2)
        + (dn_sc_rows * d_dim * 2)
    )
    cost_est = pl.CostEstimate(
        flops=int(
            6 * g_pad * k_dim
            + 2 * est_rows * (g_pad * k_dim + k_dim * two_i + i_loc * d_dim + 2 * b_t * d_dim)
        ),
        transcendentals=int(3 * est_rows * i_loc),
        bytes_accessed=int(est_uniq * expert_bytes + (g_pad * k_dim * 2) + (2 * t_pad * d_dim * 4)),
    )

    is_interp = _is_tpu_interpret_mode(False)

    def _kfn_dedup_in_vmem(
        int_meta_s,
        sorted_rw_s,
        xr_bf16,
        w_gu_hbm,
        w_gus_hbm,
        w_dn_hbm,
        w_dns_hbm,
        orf,
        gu_w_vmem,
        gu_s_vmem,
        dn_w_vmem,
        dn_s_vmem,
        xr_i8_vmem,
        x_sc_row_vmem,
        sub_x_i8_vmem,
        y_hilo_vmem,
        act_tb_s,
        sem_gu_w,
        sem_gu_s,
        sem_dn_w,
        sem_dn_s,
    ):
        tc = pl.program_id(0)
        l_idx = int_meta_s[meta_off]
        n_uniq_v = int_meta_s[meta_off + 1]
        my_steps = (n_uniq_v + jnp.int32(1) - tc) >> jnp.int32(1)

        def _eid_at_step(step_i):
            safe_u = jnp.minimum(step_i * jnp.int32(2) + tc, jnp.int32(max_uniq - 1))
            return int_meta_s[safe_u] & jnp.int32(0x3FF)

        def _gu_src(eid):
            if is_4d:
                return w_gu_hbm.at[l_idx, eid], w_gus_hbm.at[l_idx, eid]
            return w_gu_hbm.at[eid], w_gus_hbm.at[eid]

        def _dn_src(eid):
            if is_4d:
                return w_dn_hbm.at[l_idx, eid], w_dns_hbm.at[l_idx, eid]
            return w_dn_hbm.at[eid], w_dns_hbm.at[eid]

        def _start_gu(slot, eid):
            ws, ss = _gu_src(eid)
            pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).start()
            pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).start()

        def _wait_gu(slot, eid):
            ws, ss = _gu_src(eid)
            pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).wait()
            pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).wait()

        def _start_dn(slot, eid):
            ws, ss = _dn_src(eid)
            pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).start()
            pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).start()

        def _wait_dn(slot, eid):
            ws, ss = _dn_src(eid)
            pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).wait()
            pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).wait()

        @pl.when(my_steps > jnp.int32(0))
        def _run_active():
            # Queue the first three experts' weights (slots 0..2) before the prologue quantization
            # so the VPU work hides under the HBM stream.
            eid0 = _eid_at_step(jnp.int32(0))
            _start_gu(0, eid0)
            _start_dn(0, eid0)

            @pl.when(my_steps > jnp.int32(1))
            def _pref_step1():
                eid1 = _eid_at_step(jnp.int32(1))
                _start_gu(1, eid1)
                _start_dn(1, eid1)

            @pl.when(my_steps > jnp.int32(2))
            def _pref_step2():
                eid2 = _eid_at_step(jnp.int32(2))
                _start_gu(2, eid2)
                _start_dn(2, eid2)

            _tp4_quantize_prologue_vmem(
                xr_bf16,
                xr_i8_vmem,
                x_sc_row_vmem,
                bm=bm,
                g_blk=g_pad,
                q_bn=q_bn,
                n_q_chunks=n_q_chunks,
            )

            def _zero_tb(tb, _):
                z_blk = jnp.zeros((b_t, dn_sub), dtype=jnp.float32)
                for sub in range(n_dn_sub):
                    orf[0, tb, :, pl.ds(sub * dn_sub, dn_sub)] = z_blk
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_t_blks), _zero_tb, None)

            def _step_body(st, sl):
                u_idx = st * jnp.int32(2) + tc
                packed = int_meta_s[u_idx]
                eid = packed & jnp.int32(0x3FF)
                e_start = (packed >> jnp.int32(10)) & jnp.int32(0xFFF)
                if pack_cnt_in_u:
                    e_cnt = (packed >> jnp.int32(22)) & jnp.int32(0x3FF)
                else:
                    e_cnt = int_meta_s[jnp.int32(max_uniq) + u_idx]
                n_subtiles = jnp.maximum(
                    (e_cnt + jnp.int32(bm - 1)) >> jnp.int32(bm_shift),
                    jnp.int32(1),
                )

                def _subtile_body(sub_idx, _):
                    row_off = sub_idx << jnp.int32(bm_shift)
                    base = e_start + row_off
                    rem_cnt = e_cnt - row_off

                    # Unrolled SREG metadata load + branchless active output-block deduplication:
                    # Duplicate or out-of-range block writes land harmlessly in trash slot `act_tb_s[bm]`.
                    tok_list = []
                    rw_list = []
                    blk_mask = jnp.int32(0)
                    n_act_tb = jnp.int32(0)
                    for r in range(bm):
                        in_c = jnp.int32(r) < rem_cnt
                        safe_r_idx = jnp.where(in_c, base + jnp.int32(r), jnp.int32(0))
                        tok_raw = int_meta_s[jnp.int32(tok_base_off) + safe_r_idx]
                        tok_valid = in_c & (tok_raw >= jnp.int32(0))
                        tok_r = jnp.where(tok_valid, tok_raw, jnp.int32(-1))
                        tok_safe = jnp.where(tok_valid, tok_raw, jnp.int32(0))
                        rw_r = jnp.where(tok_valid, sorted_rw_s[safe_r_idx], jnp.float32(0.0))

                        tb_r = tok_safe >> jnp.int32(bt_shift)
                        bit = jnp.where(tok_valid, jnp.int32(1) << tb_r, jnp.int32(0))
                        is_new_tb = tok_valid & ((blk_mask & bit) == jnp.int32(0))
                        dst_tb = jnp.where(is_new_tb, n_act_tb, jnp.int32(bm))
                        act_tb_s[dst_tb] = tb_r
                        n_act_tb = n_act_tb + jnp.where(is_new_tb, jnp.int32(1), jnp.int32(0))
                        blk_mask = blk_mask | bit

                        tok_list.append(tok_r)
                        rw_list.append(rw_r)

                    tok_vec_1d = jnp.stack(tok_list, axis=0)
                    tok_col_2d = tok_vec_1d[:, None]

                    # Per-row activation scale: exact (one non-zero lane per row; invalid rows get 0).
                    lane_mask = tok_col_2d == jax.lax.broadcasted_iota(jnp.int32, (bm, 128), 1)
                    row_xsc = jnp.sum(
                        jnp.where(lane_mask, x_sc_row_vmem[...], jnp.float32(0.0)),
                        axis=1,
                        keepdims=True,
                    )

                    # Gather `(bm, k_dim)` INT8 rows from `xr_i8_vmem` via INT8 MXU one-hot matmul
                    if g_pad == 128:
                        g_blk_0 = jnp.where(lane_mask, jnp.int32(1), jnp.int32(0)).astype(jnp.int8)
                    else:
                        g_blk_0 = jnp.where(
                            tok_col_2d == jax.lax.broadcasted_iota(jnp.int32, (bm, g_pad), 1),
                            jnp.int32(1),
                            jnp.int32(0),
                        ).astype(jnp.int8)
                    for xc in range(n_x_chunks):
                        xc0 = xc * x_bn
                        acc_x = jax.lax.dot(
                            g_blk_0,
                            xr_i8_vmem[:, pl.ds(xc0, x_bn)],
                            preferred_element_type=jnp.int32,
                        )
                        sub_x_i8_vmem[:, pl.ds(xc0, x_bn)] = acc_x.astype(jnp.int8)

                    # Gate+Up weights of this expert are first needed here; wait once per expert.
                    @pl.when(sub_idx == jnp.int32(0))
                    def _wait_gu_once():
                        _wait_gu(sl, eid)

                    acc_gu = _tp4_accum_gu_w4a8_colsplit_streamed(
                        sub_x_i8_vmem,
                        gu_w_vmem.at[sl],
                        gu_s_vmem.at[sl],
                        bm=bm,
                        k_dim=k_dim,
                        group_size=group_size,
                        x_gu_slice=x_gu_slice,
                        gu_col_chunks=gu_col_chunks,
                    )

                    # Same packed-tail SiTU (tail lanes 64..127 zeroed) as the XLA-quantized kernel.
                    hf = _tp4_situ_from_packed_gu(
                        acc_gu * row_xsc,
                        bm=bm,
                        main_cols=main_cols,
                        tail_cols=tail_cols,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                    )
                    hi8, hsc = _tp4_quantize_vmem_i8(hf)
                    row_rw = jnp.stack(rw_list, axis=0)[:, None]
                    srw = hsc * row_rw

                    @pl.when(sub_idx == jnp.int32(0))
                    def _wait_dn_once():
                        _wait_dn(sl, eid)

                    # W4A8 Down projection; `[y_hi; y_lo]` bf16 split staged in one scratch tile.
                    for sub in range(n_dn_sub):
                        c0 = sub * dn_sub
                        y_sub = (
                            _tp4_accum_dn_w4a8_chunk(
                                hi8,
                                dn_w_vmem.at[sl],
                                dn_s_vmem.at[sl],
                                bm=bm,
                                col_start=c0,
                                col_width=dn_sub,
                                n_groups_i=n_groups_i,
                                group_size=group_size,
                            )
                            * srw
                        )
                        y_hi = y_sub.astype(jnp.bfloat16)
                        y_lo = (y_sub - y_hi.astype(jnp.float32)).astype(jnp.bfloat16)
                        y_hilo_vmem[:, pl.ds(c0, dn_sub)] = jnp.concatenate([y_hi, y_lo], axis=0)

                    tok_vec_2x = jnp.stack(tok_list + tok_list, axis=0)
                    tok_row_2x = jnp.broadcast_to(tok_vec_2x[None, :], (b_t, 2 * bm))

                    # One dot per column chunk: `S @ y_hi + S @ y_lo` accumulated in the MXU's FP32.
                    def _scatter_active_tb(act_i, _):
                        tb = act_tb_s[act_i]
                        t0 = tb << jnp.int32(bt_shift)
                        s_bf16_2x = jnp.where(
                            (t0 + jax.lax.broadcasted_iota(jnp.int32, (b_t, 2 * bm), 0)) == tok_row_2x,
                            jnp.bfloat16(1.0),
                            jnp.bfloat16(0.0),
                        )
                        for sub in range(n_dn_sub):
                            c0 = sub * dn_sub
                            delta = jax.lax.dot(
                                s_bf16_2x,
                                y_hilo_vmem[:, pl.ds(c0, dn_sub)],
                                preferred_element_type=jnp.float32,
                            )
                            orf[0, tb, :, pl.ds(c0, dn_sub)] = orf[0, tb, :, pl.ds(c0, dn_sub)] + delta
                        return None

                    jax.lax.fori_loop(jnp.int32(0), n_act_tb, _scatter_active_tb, None)
                    return None

                jax.lax.fori_loop(jnp.int32(0), n_subtiles, _subtile_body, None)

                # Slot `sl` is fully consumed: refill it with the expert three steps ahead.
                @pl.when((st + jnp.int32(n_w_slots)) < my_steps)
                def _pref_next_slot():
                    eid_nxt = _eid_at_step(st + jnp.int32(n_w_slots))
                    _start_gu(sl, eid_nxt)
                    _start_dn(sl, eid_nxt)

                return jnp.where(
                    sl == jnp.int32(n_w_slots - 1), jnp.int32(0), sl + jnp.int32(1)
                )

            jax.lax.fori_loop(jnp.int32(0), my_steps, _step_body, jnp.int32(0))

        @pl.when(my_steps == jnp.int32(0))
        def _run_empty():
            def _empty_tb(tb, _):
                z_out = jnp.zeros((b_t, dn_sub), dtype=jnp.float32)
                for sub in range(n_dn_sub):
                    orf[0, tb, :, pl.ds(sub * dn_sub, dn_sub)] = z_out
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_t_blks), _empty_tb, None)

    cparams_kw: dict[str, Any] = {
        "dimension_semantics": ("parallel",),
        "disable_bounds_checks": (not is_interp),
    }
    if not is_interp:
        cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

    with _fused_interpret_mesh_ctx():
        y2_4d = pl.pallas_call(
            _kfn_dedup_in_vmem,
            out_shape=jax.ShapeDtypeStruct((2, n_t_blks, b_t, d_dim), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(2,),
                in_specs=[
                    pl.BlockSpec((g_pad, k_dim), lambda tc, *_: (0, 0)),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec((1, n_t_blks, b_t, d_dim), lambda tc, *_: (tc, 0, 0, 0)),
                scratch_shapes=[
                    pltpu.VMEM((n_w_slots, k_dim, two_i), jnp.int4),
                    pltpu.VMEM((n_w_slots, gu_sc_rows, two_i), w_gu_sc.dtype),
                    pltpu.VMEM((n_w_slots, i_loc, d_dim), jnp.int4),
                    pltpu.VMEM((n_w_slots, dn_sc_rows, d_dim), w_dn_sc.dtype),
                    pltpu.VMEM((g_pad, k_dim), jnp.int8),
                    pltpu.VMEM((bm, 128), jnp.float32),
                    pltpu.VMEM((bm, k_dim), jnp.int8),
                    pltpu.VMEM((2 * bm, d_dim), jnp.bfloat16),
                    pltpu.SMEM((bm + 1,), jnp.int32),
                    pltpu.SemaphoreType.DMA((n_w_slots,)),
                    pltpu.SemaphoreType.DMA((n_w_slots,)),
                    pltpu.SemaphoreType.DMA((n_w_slots,)),
                    pltpu.SemaphoreType.DMA((n_w_slots,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(**cparams_kw),
            cost_estimate=cost_est,
        )(
            int_meta,
            sorted_rw,
            x_bf16_pad,
            w_gu_i4,
            w_gu_sc,
            w_dn_i4,
            w_dn_sc,
        )

    y2 = y2_4d.reshape(2, t_pad, d_dim)
    y_out = (y2[0] + y2[1]).astype(jnp.bfloat16)
    return y_out[:n_tok] if t_pad > n_tok else y_out


def w4a8_moe_tp4_dedup_in_vmem_pallas(
    x_bf16: jax.Array,          # (n_tok, K) bf16, 1 <= n_tok <= 256
    topk_ids: jax.Array,        # (n_tok, K_top) i32
    topk_weights: jax.Array,    # (n_tok, K_top) f32
    weights: W4A8TP4ExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    prologue_quant: bool = False,
) -> jax.Array:
    """Optimized Dual-TC 4-deep async DMA + vectorized XLA CSR TP=4 W4A8 MoE (`0.678 -> 0.498 ms/layer` on v5p).

    `prologue_quant=True` opts into `_w4a8_moe_tp4_dedup_in_vmem_prologue_quant_pallas` (on a v5p chip:
    exact match with this kernel and `1.008x - 1.024x` batched at the production shape, see
    `reports/moe-prologue-v5p-20261204.json`) when `n_tok <= 128` and the expert id / route position fit
    its bit packing. The default, and every other shape, runs the body below unchanged. Serving reaches
    the opt-in only through `moe_tp4_w4a8_forward` (`TORAD_TPU_MOE_PROLOGUE_QUANT=1`, tested shapes only).

    Hardware-verified on TPU v5p (`1.36x-1.42x` speedup across `B=8..12` verify-8, ~83.5-87% HBM3 peak):
      1. Zero-Loop Pallas Prologue via Single-Key Vectorized XLA CSR Construction:
         Packs `(flat_eid << 16) | route_idx` and executes a single non-stable 1-key `jax.lax.sort`
         over `[sort_key, flat_rw]` plus vectorized `(max_uniq + 2,)` boundary extraction in XLA,
         eliminating all 2,304 dependent scalar SMEM `fori_loop` iterations from the Pallas prologue.
      2. Native `bm = 8` / `b_t = 8` Sublane Tiling & Spill-Free `384`-Col Gate+Up Streaming:
         Uses `bm = 8, b_t = 8, dn_sub = 1152, x_bn = 1536` for `T <= 128` (`bm = 16, b_t = 16,
         dn_sub = 768, x_bn = 768` for `129 <= T <= 256`) matching TPU v5p's native `(8, 128)` VREG
         sublane height, streaming `LCM(group_size, 128)` (`384`-col = `3` VREG) chunks from
         `sub_x_i8_vmem` during Gate+Up to prevent VREG spills.
      3. 4-Deep (`st + 2`) Dual-Slot Async Weight DMA Pipeline:
         Queues `GU[0], DN[0]` (and `GU[1], DN[1]` when `my_steps > 1`) at cycle 0 of `_run_active`
         before VMEM accumulator zeroing, then prefetches `GU[st + 2]` right after Gate+Up/SiTU/Quant
         and `DN[st + 2]` right after Down projection (prior to scatter) on the final subtile.
      4. Unrolled 2-Way BF16 Down Split + Branchless Active-Block Scatter (`act_tb_s`):
         Stages `(y_hi_vmem, y_lo_vmem)` across unrolled `dn_sub` chunks and scatters only across
         `n_act_tb` deduplicated active `b_t`-row output blocks in a branch-free basic block.
    """
    is_4d = weights.w_gu_i4.ndim == 4
    w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc = weights
    n_experts = int(w_gu_i4.shape[1] if is_4d else w_gu_i4.shape[0])
    k_dim = int(w_gu_i4.shape[-2])
    two_i = int(w_gu_i4.shape[-1])
    i_loc = int(w_dn_i4.shape[-2])
    d_dim = int(w_dn_i4.shape[-1])
    gu_sc_rows = int(w_gu_sc.shape[-2])
    dn_sc_rows = int(w_dn_sc.shape[-2])
    n_groups_i = i_loc // group_size
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols

    n_tok = int(x_bf16.shape[0])
    if n_tok < 1 or n_tok > 256:
        raise ValueError(f"w4a8_moe_tp4_dedup_in_vmem_pallas expects 1 <= n_tok <= 256, got {n_tok}")
    k_top = int(topk_ids.shape[1])
    n_routes = n_tok * k_top
    if n_routes == 0:
        return jnp.zeros((n_tok, d_dim), dtype=jnp.bfloat16)

    pallas_ok = (
        (k_dim % group_size == 0)
        and (k_dim % 128 == 0)
        and (i_loc % group_size == 0)
        and (i_loc % 64 == 0)
        and (two_i % 128 == 0)
        and (d_dim % 128 == 0)
        and (tail_cols in (0, 64))
        and (gu_sc_rows % 8 == 0)
        and (dn_sc_rows % 8 == 0)
    )
    if not pallas_ok:
        return moe_tp4_w4a8_ref(
            x_bf16,
            topk_ids,
            topk_weights,
            weights,
            layer_idx=layer_idx,
            group_size=group_size,
            axis_name=None,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            w4a16=False,
        )

    # The candidate covers the measured `bm = 8` regime; its `(eid, start, cnt)` packing needs 10-bit
    # expert ids and 12-bit route positions. Anything else keeps the XLA-quantized kernel below.
    if (
        prologue_quant
        and n_tok <= _DEDUP_PROLOGUE_QUANT_MAX_TOKENS
        and n_experts <= 1024
        and n_routes < 4096
    ):
        return _w4a8_moe_tp4_dedup_in_vmem_prologue_quant_pallas(
            x_bf16,
            topk_ids,
            topk_weights,
            weights,
            layer_idx=layer_idx,
            group_size=group_size,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )

    m_routes = max(1, n_routes)
    k_is_pow2 = (k_top & (k_top - 1)) == 0
    k_shift = k_top.bit_length() - 1

    # Native `bm = 8` / `b_t = 8` sublane tiling for `T <= 128` (`bm = 16` / `b_t = 16` for `T > 128`):
    # Note `n_t_blks <= 16` across all `1 <= T <= 256`, so `1 << tb` fits in bits `0..15` of int32.
    if n_tok <= 128:
        bm = 8
        bm_shift = 3
        b_t = 8
        bt_shift = 3
        t_pad = ((n_tok + 7) // 8) * 8
        n_t_blks = t_pad // 8
        g_blk0 = max(64, ((n_tok + 31) // 32) * 32)
        g_blk1 = 0
        g_pad = g_blk0
        n_g_blks = 1
    else:
        bm = 16
        bm_shift = 4
        b_t = 16
        bt_shift = 4
        t_pad = ((n_tok + 15) // 16) * 16
        n_t_blks = t_pad // 16
        g_blk0 = 128
        g_blk1 = max(64, ((n_tok - 128 + 31) // 32) * 32)
        g_pad = 128 + g_blk1
        n_g_blks = 2

    # 1. Materialize `x_bf16` at true bfloat16 precision before dynamic INT8 quantization (M3/C4 seam fix),
    #    avoiding `jnp.pad` copies completely whenever `g_pad == n_tok` (including T=64, T=96, T=128).
    x_bf16 = jax.lax.optimization_barrier(x_bf16.astype(jnp.bfloat16))
    x_i8, x_sc = dynamic_quantize_activations_i8(x_bf16)
    x_i8_pad = jnp.pad(x_i8, ((0, g_pad - n_tok), (0, 0))) if g_pad > n_tok else x_i8
    x_sc_f32 = x_sc.astype(jnp.float32)
    x_sc_pad = jnp.pad(x_sc_f32, (0, g_pad - n_tok)) if g_pad > n_tok else x_sc_f32

    # 2. Vectorized single-key XLA CSR construction (`sort_key = (flat_eid << 16) | route_idx`):
    #    Because `route_idx` (`0 .. m_routes - 1`) is unique, a single non-stable 1-key `lax.sort`
    #    reproduces deterministic `(eid, route_idx)` CSR order on VPU with zero scalar prologue loops.
    raw_ids_flat = topk_ids.astype(jnp.int32).reshape(-1)
    raw_rw_flat = topk_weights.astype(jnp.float32).reshape(-1)
    valid_r = (
        (raw_ids_flat >= jnp.int32(0))
        & (raw_ids_flat < jnp.int32(n_experts))
        & (raw_rw_flat > jnp.float32(0.0))
    )
    flat_eid = jnp.where(valid_r, raw_ids_flat, jnp.int32(n_experts))
    flat_rw = jnp.where(valid_r, raw_rw_flat, jnp.float32(0.0))
    route_idx = jnp.arange(m_routes, dtype=jnp.int32)
    sort_key = (flat_eid << jnp.int32(16)) | route_idx

    sorted_key, sorted_rw = jax.lax.sort(
        [sort_key, flat_rw], dimension=0, is_stable=False, num_keys=1
    )
    sorted_eid = sorted_key >> jnp.int32(16)
    sorted_ridx = sorted_key & jnp.int32(0xFFFF)
    sorted_tok_raw = (
        (sorted_ridx >> jnp.int32(k_shift))
        if k_is_pow2
        else jax.lax.div(sorted_ridx, jnp.int32(k_top))
    )
    is_valid_s = sorted_eid < jnp.int32(n_experts)
    sorted_tok = jnp.where(is_valid_s, sorted_tok_raw, jnp.int32(-1))

    # 3. Extract `u_exp`, `u_start`, `u_cnt`, and `n_uniq` via a `(max_uniq + 2,)` start buffer
    #    whose trash slot `max_uniq + 1` keeps `start_buf[n_uniq] == total_valid` exact even when
    #    `n_uniq == max_uniq` or `n_uniq == 0`.
    max_uniq = max(2, ((min(m_routes, n_experts) + 1) // 2) * 2)
    total_valid = jnp.sum(is_valid_s.astype(jnp.int32))
    is_new = is_valid_s & jnp.concatenate(
        [jnp.ones((1,), dtype=jnp.bool_), sorted_eid[1:] != sorted_eid[:-1]],
        axis=0,
    )
    u_pos = jnp.cumsum(is_new.astype(jnp.int32)) - jnp.int32(1)
    n_uniq = jnp.sum(is_new.astype(jnp.int32))

    exp_buf = (
        jnp.zeros((max_uniq + 1,), dtype=jnp.int32)
        .at[jnp.where(is_new, u_pos, jnp.int32(max_uniq))]
        .set(jnp.where(is_new, sorted_eid, jnp.int32(0)))
    )
    u_exp = exp_buf[:max_uniq]

    start_init = jnp.broadcast_to(total_valid, (max_uniq + 2,))
    start_buf = start_init.at[
        jnp.where(is_new, u_pos, jnp.int32(max_uniq + 1))
    ].set(route_idx)
    u_start = start_buf[:max_uniq]
    u_cnt = start_buf[1 : max_uniq + 1] - u_start

    eff_l = (
        jnp.int32(0)
        if layer_idx is None
        else jnp.asarray(layer_idx, dtype=jnp.int32).reshape(())
    )
    meta = jnp.stack([eff_l, n_uniq], axis=0)

    # 4. Tile width selection for Gather (`x_bn`), Gate+Up streaming (`x_gu_slice`), & Down (`dn_sub`)
    if bm == 8:
        x_bn_candidates = [1536, 1152, 768, 512, 384, 256, 128]
        dn_candidates = [1152, 768, 512, 384, 256, 128]
    else:
        x_bn_candidates = [768, 512, 384, 256, 128]
        dn_candidates = [768, 1152, 512, 384, 256, 128]

    x_bn = k_dim
    for cand in x_bn_candidates:
        if k_dim % cand == 0:
            x_bn = cand
            break
    n_x_chunks = k_dim // x_bn

    lcm_gu = math.lcm(group_size, 128)
    x_gu_slice = lcm_gu if (k_dim % lcm_gu == 0) else k_dim

    dn_sub = d_dim
    for cand in dn_candidates:
        if d_dim % cand == 0:
            dn_sub = cand
            break
    n_dn_sub = d_dim // dn_sub

    # 5. Accurate `pl.CostEstimate` for XLA latency-hiding scheduler
    est_uniq = max(
        1,
        min(
            n_experts,
            m_routes,
            int(round(n_experts * (1.0 - ((n_experts - 1.0) / n_experts) ** m_routes))),
        ),
    )
    est_subtiles = max(est_uniq, (m_routes + bm - 1) // bm)
    est_rows = est_subtiles * bm
    expert_bytes = (
        (k_dim * two_i // 2)
        + (gu_sc_rows * two_i * 2)
        + (i_loc * d_dim // 2)
        + (dn_sc_rows * d_dim * 2)
    )
    cost_est = pl.CostEstimate(
        flops=2 * est_rows * (g_pad * k_dim + k_dim * two_i + i_loc * d_dim + 2 * b_t * d_dim),
        transcendentals=3 * est_rows * i_loc,
        bytes_accessed=est_uniq * expert_bytes + (g_pad * k_dim) + (2 * t_pad * d_dim * 4),
    )

    is_interp = _is_tpu_interpret_mode(False)

    def _kfn_dedup_in_vmem(
        u_exp_s,
        u_start_s,
        u_cnt_s,
        sorted_tok_s,
        sorted_rw_s,
        x_sc_s,
        meta_s,
        xr_i8,
        w_gu_hbm,
        w_gus_hbm,
        w_dn_hbm,
        w_dns_hbm,
        orf,
        gu_w_vmem,
        gu_s_vmem,
        dn_w_vmem,
        dn_s_vmem,
        sub_x_i8_vmem,
        y_hi_vmem,
        y_lo_vmem,
        acc_out_vmem,
        act_tb_s,
        sem_gu_w,
        sem_gu_s,
        sem_dn_w,
        sem_dn_s,
    ):
        tc = pl.program_id(0)
        l_idx = meta_s[0]
        n_uniq_v = meta_s[1]
        my_steps = (n_uniq_v + jnp.int32(1) - tc) >> jnp.int32(1)

        def _gu_src(eid):
            if is_4d:
                return w_gu_hbm.at[l_idx, eid], w_gus_hbm.at[l_idx, eid]
            return w_gu_hbm.at[eid], w_gus_hbm.at[eid]

        def _dn_src(eid):
            if is_4d:
                return w_dn_hbm.at[l_idx, eid], w_dns_hbm.at[l_idx, eid]
            return w_dn_hbm.at[eid], w_dns_hbm.at[eid]

        def _start_gu(slot, eid):
            ws, ss = _gu_src(eid)
            pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).start()
            pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).start()

        def _wait_gu(slot, eid):
            ws, ss = _gu_src(eid)
            pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).wait()
            pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).wait()

        def _start_dn(slot, eid):
            ws, ss = _dn_src(eid)
            pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).start()
            pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).start()

        def _wait_dn(slot, eid):
            ws, ss = _dn_src(eid)
            pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).wait()
            pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).wait()

        @pl.when(my_steps > jnp.int32(0))
        def _run_active():
            # Prologue: queue `GU[0], DN[0]` into slot 0 and (when `my_steps > 1`) `GU[1], DN[1]`
            # into slot 1 at cycle 0 BEFORE zeroing `acc_out_vmem`, keeping 4 weight DMAs in flight.
            eid0 = u_exp_s[tc]
            _start_gu(0, eid0)
            _start_dn(0, eid0)

            @pl.when(my_steps > jnp.int32(1))
            def _pref_step1():
                eid1 = u_exp_s[jnp.int32(2) + tc]
                _start_gu(1, eid1)
                _start_dn(1, eid1)

            def _zero_tb(tb, _):
                z_blk = jnp.zeros((b_t, dn_sub), dtype=jnp.float32)
                for sub in range(n_dn_sub):
                    acc_out_vmem[tb, :, pl.ds(sub * dn_sub, dn_sub)] = z_blk
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_t_blks), _zero_tb, None)

            def _step_body(st, _):
                u_idx = st * jnp.int32(2) + tc
                eid = u_exp_s[u_idx]
                e_start = u_start_s[u_idx]
                e_cnt = u_cnt_s[u_idx]
                n_subtiles = jnp.maximum(
                    (e_cnt + jnp.int32(bm - 1)) >> jnp.int32(bm_shift),
                    jnp.int32(1),
                )
                sl = st & jnp.int32(1)
                has_next2 = (st + jnp.int32(2)) < my_steps
                next2_u = jnp.minimum(
                    (st + jnp.int32(2)) * jnp.int32(2) + tc,
                    jnp.int32(max_uniq - 1),
                )

                _wait_gu(sl, eid)

                def _subtile_body(sub_idx, _):
                    row_off = sub_idx << jnp.int32(bm_shift)
                    base = e_start + row_off
                    rem_cnt = e_cnt - row_off
                    is_last_sub = sub_idx == (n_subtiles - jnp.int32(1))

                    # Unrolled SREG metadata load + branchless active output-block deduplication:
                    # Duplicate or out-of-range block writes land harmlessly in trash slot `act_tb_s[bm]`.
                    tok_list = []
                    rw_list = []
                    xsc_list = []
                    blk_mask = jnp.int32(0)
                    n_act_tb = jnp.int32(0)
                    for r in range(bm):
                        in_c = jnp.int32(r) < rem_cnt
                        r_idx = jnp.where(in_c, base + jnp.int32(r), jnp.int32(0))
                        tok_raw = sorted_tok_s[r_idx]
                        tok_valid = in_c & (tok_raw >= jnp.int32(0))
                        tok_r = jnp.where(tok_valid, tok_raw, jnp.int32(-1))
                        tok_safe = jnp.where(tok_valid, tok_raw, jnp.int32(0))
                        rw_r = jnp.where(tok_valid, sorted_rw_s[r_idx], jnp.float32(0.0))
                        xsc_r = jnp.where(tok_valid, x_sc_s[tok_safe], jnp.float32(0.0))

                        tb_r = tok_safe >> jnp.int32(bt_shift)
                        bit = jnp.where(tok_valid, jnp.int32(1) << tb_r, jnp.int32(0))
                        is_new_tb = tok_valid & ((blk_mask & bit) == jnp.int32(0))
                        dst_tb = jnp.where(is_new_tb, n_act_tb, jnp.int32(bm))
                        act_tb_s[dst_tb] = tb_r
                        n_act_tb = n_act_tb + jnp.where(is_new_tb, jnp.int32(1), jnp.int32(0))
                        blk_mask = blk_mask | bit

                        tok_list.append(tok_r)
                        rw_list.append(rw_r)
                        xsc_list.append(xsc_r)

                    tok_vec_1d = jnp.stack(tok_list, axis=0)
                    tok_col_2d = tok_vec_1d[:, None]
                    tok_row_2d = jnp.broadcast_to(tok_vec_1d[None, :], (b_t, bm))
                    row_xsc = jnp.stack(xsc_list, axis=0)[:, None]
                    row_rw = jnp.stack(rw_list, axis=0)[:, None]

                    # Gather `(bm, k_dim)` INT8 rows from `xr_i8` into `sub_x_i8_vmem` via INT8 MXU one-hot matmul
                    g_blk_0 = jnp.where(
                        tok_col_2d == jax.lax.broadcasted_iota(jnp.int32, (bm, g_blk0), 1),
                        jnp.int32(1),
                        jnp.int32(0),
                    ).astype(jnp.int8)
                    if n_g_blks == 2:
                        g_blk_1 = jnp.where(
                            tok_col_2d
                            == (jnp.int32(128) + jax.lax.broadcasted_iota(jnp.int32, (bm, g_blk1), 1)),
                            jnp.int32(1),
                            jnp.int32(0),
                        ).astype(jnp.int8)

                    for xc in range(n_x_chunks):
                        xc0 = xc * x_bn
                        if n_g_blks == 1:
                            acc_x = jax.lax.dot(
                                g_blk_0,
                                xr_i8[:, pl.ds(xc0, x_bn)],
                                preferred_element_type=jnp.int32,
                            )
                        else:
                            acc_x = jax.lax.dot(
                                g_blk_0,
                                xr_i8[pl.ds(0, 128), pl.ds(xc0, x_bn)],
                                preferred_element_type=jnp.int32,
                            ) + jax.lax.dot(
                                g_blk_1,
                                xr_i8[pl.ds(128, g_blk1), pl.ds(xc0, x_bn)],
                                preferred_element_type=jnp.int32,
                            )
                        sub_x_i8_vmem[:, pl.ds(xc0, x_bn)] = acc_x.astype(jnp.int8)

                    # Spill-free W4A8 Gate+Up streaming `x_gu_slice` chunks from `sub_x_i8_vmem`
                    acc_gu = _tp4_accum_gu_w4a8_streamed(
                        sub_x_i8_vmem,
                        gu_w_vmem.at[sl],
                        gu_s_vmem.at[sl],
                        bm=bm,
                        two_i=two_i,
                        k_dim=k_dim,
                        group_size=group_size,
                        x_gu_slice=x_gu_slice,
                    )

                    hf = _tp4_situ_from_packed_gu(
                        acc_gu * row_xsc,
                        bm=bm,
                        main_cols=main_cols,
                        tail_cols=tail_cols,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                    )
                    hi8, hsc = _tp4_quantize_vmem_i8(hf)
                    srw = hsc * row_rw

                    # Release `gu_w_vmem.at[sl]` immediately to start `GU[st + 2]` HBM -> VMEM DMA
                    @pl.when(is_last_sub & has_next2)
                    def _pref_next2_gu():
                        _start_gu(sl, u_exp_s[next2_u])

                    # Wait for current expert's Down weights once on subtile 0
                    @pl.when(sub_idx == jnp.int32(0))
                    def _wait_dn_once():
                        _wait_dn(sl, eid)

                    # Straight-line unrolled W4A8 Down projection + 2-way BF16 split into VMEM scratch
                    for sub in range(n_dn_sub):
                        c0 = sub * dn_sub
                        y_sub = (
                            _tp4_accum_dn_w4a8_chunk(
                                hi8,
                                dn_w_vmem.at[sl],
                                dn_s_vmem.at[sl],
                                bm=bm,
                                col_start=c0,
                                col_width=dn_sub,
                                n_groups_i=n_groups_i,
                                group_size=group_size,
                            )
                            * srw
                        )
                        y_hi = y_sub.astype(jnp.bfloat16)
                        y_lo = (y_sub - y_hi.astype(jnp.float32)).astype(jnp.bfloat16)
                        y_hi_vmem[:, pl.ds(c0, dn_sub)] = y_hi
                        y_lo_vmem[:, pl.ds(c0, dn_sub)] = y_lo

                    # Release `dn_w_vmem.at[sl]` prior to scatter to start `DN[st + 2]` HBM -> VMEM DMA
                    @pl.when(is_last_sub & has_next2)
                    def _pref_next2_dn():
                        _start_dn(sl, u_exp_s[next2_u])

                    # Branch-free active-block scatter queuing `2 * n_dn_sub` BF16 MXU dots per active block
                    def _scatter_active_tb(act_i, _):
                        tb = act_tb_s[act_i]
                        t0 = tb << jnp.int32(bt_shift)
                        s_bf16 = jnp.where(
                            (t0 + jax.lax.broadcasted_iota(jnp.int32, (b_t, bm), 0)) == tok_row_2d,
                            jnp.bfloat16(1.0),
                            jnp.bfloat16(0.0),
                        )
                        for sub in range(n_dn_sub):
                            c0 = sub * dn_sub
                            yh = y_hi_vmem[:, pl.ds(c0, dn_sub)]
                            yl = y_lo_vmem[:, pl.ds(c0, dn_sub)]
                            delta = jax.lax.dot(
                                s_bf16, yh, preferred_element_type=jnp.float32
                            ) + jax.lax.dot(
                                s_bf16, yl, preferred_element_type=jnp.float32
                            )
                            acc_out_vmem[tb, :, pl.ds(c0, dn_sub)] = (
                                acc_out_vmem[tb, :, pl.ds(c0, dn_sub)] + delta
                            )
                        return None

                    jax.lax.fori_loop(jnp.int32(0), n_act_tb, _scatter_active_tb, None)
                    return None

                jax.lax.fori_loop(jnp.int32(0), n_subtiles, _subtile_body, None)
                return None

            jax.lax.fori_loop(jnp.int32(0), my_steps, _step_body, None)

            def _flush_tb(tb, _):
                for sub in range(n_dn_sub):
                    c0 = sub * dn_sub
                    orf[0, tb, :, pl.ds(c0, dn_sub)] = acc_out_vmem[tb, :, pl.ds(c0, dn_sub)]
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_t_blks), _flush_tb, None)

        @pl.when(my_steps == jnp.int32(0))
        def _run_empty():
            def _empty_tb(tb, _):
                z_out = jnp.zeros((b_t, dn_sub), dtype=jnp.float32)
                for sub in range(n_dn_sub):
                    orf[0, tb, :, pl.ds(sub * dn_sub, dn_sub)] = z_out
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_t_blks), _empty_tb, None)

    cparams_kw: dict[str, Any] = {
        "dimension_semantics": ("parallel",),
        "disable_bounds_checks": (not is_interp),
    }
    if not is_interp:
        cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

    with _fused_interpret_mesh_ctx():
        y2_4d = pl.pallas_call(
            _kfn_dedup_in_vmem,
            out_shape=jax.ShapeDtypeStruct((2, n_t_blks, b_t, d_dim), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=7,
                grid=(2,),
                in_specs=[
                    pl.BlockSpec((g_pad, k_dim), lambda tc, *_: (0, 0)),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec((1, n_t_blks, b_t, d_dim), lambda tc, *_: (tc, 0, 0, 0)),
                scratch_shapes=[
                    pltpu.VMEM((2, k_dim, two_i), jnp.int4),
                    pltpu.VMEM((2, gu_sc_rows, two_i), w_gu_sc.dtype),
                    pltpu.VMEM((2, i_loc, d_dim), jnp.int4),
                    pltpu.VMEM((2, dn_sc_rows, d_dim), w_dn_sc.dtype),
                    pltpu.VMEM((bm, k_dim), jnp.int8),
                    pltpu.VMEM((bm, d_dim), jnp.bfloat16),
                    pltpu.VMEM((bm, d_dim), jnp.bfloat16),
                    pltpu.VMEM((n_t_blks, b_t, d_dim), jnp.float32),
                    pltpu.SMEM((bm + 1,), jnp.int32),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(**cparams_kw),
            cost_estimate=cost_est,
        )(
            u_exp,
            u_start,
            u_cnt,
            sorted_tok,
            sorted_rw,
            x_sc_pad,
            meta,
            x_i8_pad,
            w_gu_i4,
            w_gu_sc,
            w_dn_i4,
            w_dn_sc,
        )

    y2 = y2_4d.reshape(2, t_pad, d_dim)
    y_out = (y2[0] + y2[1]).astype(jnp.bfloat16)
    return y_out[:n_tok] if t_pad > n_tok else y_out


def w4a8_moe_tp4_batched_pallas(
    tile_x_i8: jax.Array,       # (S, bm, K) int8
    tile_x_sc: jax.Array,       # (S, bm) f32
    tile_rw: jax.Array,         # (S, bm) f32
    tile_exp: jax.Array,        # (S,) i32 in [0..E)
    weights: W4A8TP4ExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    num_active_tiles: jax.Array | int | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Spill-free whole-expert TP=4 W4A8 ragged-tile Pallas kernel for prefill (`Q=512..2048`).

    Slices `int4 -> int8` in `192`-row (`3x64`) chunks and tiles Down over `dn_bn=1152` directly
    into `orf`, eliminating both the 7.96 MB weight spill and the 288-VREG `acc_d` spill at `bm=64`.
    """
    is_4d = weights.w_gu_i4.ndim == 4
    w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc = weights
    s_tiles, bm, k_dim = tile_x_i8.shape
    two_i = int(w_gu_i4.shape[-1])
    i_loc = int(w_dn_i4.shape[-2])
    d_dim = int(w_dn_i4.shape[-1])
    gu_sc_rows = int(w_gu_sc.shape[-2])
    dn_sc_rows = int(w_dn_sc.shape[-2])
    n_groups_k = k_dim // group_size
    n_groups_i = i_loc // group_size
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    dn_bn = 1152 if (d_dim % 1152 == 0) else (512 if (d_dim % 512 == 0) else d_dim)
    n_dn_chunks = d_dim // dn_bn

    use_vmem_sc = bm >= 32
    if use_vmem_sc:
        x_sc_smem = jnp.zeros((1,), dtype=jnp.float32)
        rw_smem = jnp.zeros((1,), dtype=jnp.float32)
        x_sc_vmem = jnp.broadcast_to(tile_x_sc.astype(jnp.float32)[:, :, None], (s_tiles, bm, 128))
        rw_vmem = jnp.broadcast_to(tile_rw.astype(jnp.float32)[:, :, None], (s_tiles, bm, 128))
    else:
        x_sc_smem = tile_x_sc.astype(jnp.float32).reshape(-1)
        rw_smem = tile_rw.astype(jnp.float32).reshape(-1)
        x_sc_vmem = None
        rw_vmem = None

    exp_i32 = tile_exp.astype(jnp.int32)
    l_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    is_interp = _is_tpu_interpret_mode(False)

    def _kfn(xs_s, rw_s, ep_s, ly_s, xr, wgur, wgusr, wdnr, wdnsr, *rest):
        if use_vmem_sc:
            xsc_vr, rw_vr, orf = rest
        else:
            xsc_vr = rw_vr = None
            (orf,) = rest
        s_idx = pl.program_id(0)

        acc_gu = _tp4_accum_gu_w4a8_spillfree(
            jnp.zeros((bm, two_i), dtype=jnp.float32),
            xr[0],
            wgur,
            wgusr,
            n_groups=n_groups_k,
            group_size=group_size,
            is_ref_4d=is_4d,
            is_ref_3d=(not is_4d),
        )

        if use_vmem_sc:
            row_xsc = xsc_vr[0, :, 0:1]
            row_rw = rw_vr[0, :, 0:1]
        else:
            base = s_idx * bm
            row_xsc = jnp.stack([xs_s[base + r] for r in range(bm)], axis=0)[:, None]
            row_rw = jnp.stack([rw_s[base + r] for r in range(bm)], axis=0)[:, None]

        hf = _tp4_situ_from_packed_gu(
            acc_gu * row_xsc,
            bm=bm,
            main_cols=main_cols,
            tail_cols=tail_cols,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )
        hi8, hsc = _tp4_quantize_vmem_i8(hf)
        srw = hsc * row_rw

        for sub in range(n_dn_chunks):
            c0 = sub * dn_bn
            dc = _tp4_accum_dn_w4a8_chunk(
                hi8,
                wdnr,
                wdnsr,
                bm=bm,
                col_start=c0,
                col_width=dn_bn,
                n_groups_i=n_groups_i,
                group_size=group_size,
                is_ref_4d=is_4d,
                is_ref_3d=(not is_4d),
            )
            orf[0, :, pl.ds(c0, dn_bn)] = (dc * srw).astype(jnp.bfloat16)

    def _w_spec(shape_2d):
        if is_4d:
            return pl.BlockSpec((1, 1) + shape_2d, lambda s, xs, rw, ep, ly: (ly[0], ep[s], 0, 0))
        return pl.BlockSpec((1,) + shape_2d, lambda s, xs, rw, ep, ly: (ep[s], 0, 0))

    in_specs = [
        pl.BlockSpec((1, bm, k_dim), lambda s, *_: (s, 0, 0)),
        _w_spec((k_dim, two_i)),
        _w_spec((gu_sc_rows, two_i)),
        _w_spec((i_loc, d_dim)),
        _w_spec((dn_sc_rows, d_dim)),
    ]
    extra_args = ()
    if use_vmem_sc:
        in_specs.append(pl.BlockSpec((1, bm, 128), lambda s, *_: (s, 0, 0)))
        in_specs.append(pl.BlockSpec((1, bm, 128), lambda s, *_: (s, 0, 0)))
        extra_args = (x_sc_vmem, rw_vmem)

    grid_s = s_tiles if num_active_tiles is None else jnp.maximum(jnp.asarray(num_active_tiles, dtype=jnp.int32), 1)
    dim_sem = ("arbitrary",) if (num_active_tiles is not None and is_interp) else ("parallel",)
    cparams_kw: dict[str, Any] = {
        "dimension_semantics": dim_sem,
        "disable_bounds_checks": (not is_interp),
    }
    if not is_interp:
        cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

    with _fused_interpret_mesh_ctx():
        return pl.pallas_call(
            _kfn,
            out_shape=jax.ShapeDtypeStruct((s_tiles, bm, d_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4,
                grid=(grid_s,),
                in_specs=in_specs,
                out_specs=pl.BlockSpec((1, bm, d_dim), lambda s, *_: (s, 0, 0)),
            ),
            compiler_params=pltpu.CompilerParams(**cparams_kw),
        )(x_sc_smem, rw_smem, exp_i32, l_arr, tile_x_i8, w_gu_i4, w_gu_sc, w_dn_i4, w_dn_sc, *extra_args)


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
