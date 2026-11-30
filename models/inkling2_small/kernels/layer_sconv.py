"""Pallas TPU v5p kernel: Single-Pass VMEM Static Hidden-Dim Short Convolution + Residual Add.

Implements Inkling 2 Small's `attn_sconv` and `mlp_sconv` (`D = 4608`, `W = 4`) in one
single-pass Pallas TPU launch with zero intermediate HBM3 buffers (`temp = 0 B` whenever
`B % 16 == 0`):
  - Exact `(BB=16, 4608)` bf16 hardware tile alignment (16x128 = 4096 B tiles, 100% VPU
    lane occupancy, zero DMA padding overhead).
  - Compact `positions (B,)` int32 prefetched into SMEM via `PrefetchScalarGridSpec` for
    `pos >= lag` boundary masking.
  - Fuses the W=4 depthwise conv, `(W + 1)^-0.5` scaling, bf16 rounding, optional FP32
    residual add, and rolling 3-tap `conv_state` shift in VMEM (< 3 MiB double-buffered
    out of v5p's 64 MiB VMEM).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _layer_sconv_kernel(
    pos_smem,       # SMEM (B_pad,) int32
    x_ref,          # VMEM (bb, D) bf16
    state_ref,      # VMEM (W - 1, bb, D) bf16
    weight_ref,     # VMEM (W, D) bf16/f32
    *opt_and_out,   # [residual_ref (bb, D)], out_ref (bb, D), new_state_ref (W - 1, bb, D)
    bb: int,
    w: int,
    has_residual: bool,
):
    idx = 0
    residual_ref = None
    if has_residual:
        residual_ref = opt_and_out[idx]
        idx += 1
    out_ref = opt_and_out[idx]
    new_state_ref = opt_and_out[idx + 1]

    bt = pl.program_id(0)
    base = bt * bb
    pos_col = jnp.concatenate(
        [jnp.broadcast_to(pos_smem[base + i], (1, 1)) for i in range(bb)],
        axis=0,
    )  # (bb, 1) int32 — avoids tpu.reshape

    scale = jnp.float32((w + 1) ** -0.5)
    cur_bf16 = x_ref[...]  # (bb, D) bf16
    cur_f32 = cur_bf16.astype(jnp.float32)

    w0 = weight_ref[0, :].astype(jnp.float32)[None, :]  # (1, D) f32
    acc = cur_f32 * w0

    for lag in range(1, w):
        valid = pos_col >= jnp.int32(lag)
        xt = jnp.where(
            valid,
            state_ref[lag - 1, :, :].astype(jnp.float32),
            jnp.float32(0.0),
        )
        wl = weight_ref[lag, :].astype(jnp.float32)[None, :]
        acc = acc + xt * wl

    y_bf16 = ((acc + cur_f32) * scale).astype(jnp.bfloat16)

    if has_residual:
        res_f32 = residual_ref[...].astype(jnp.float32)
        out_ref[...] = (res_f32 + y_bf16.astype(jnp.float32)).astype(jnp.bfloat16)
    else:
        out_ref[...] = y_bf16

    # Rolling 3-tap conv_state update (stores pre-conv input x)
    if w > 1:
        new_state_ref[0, :, :] = cur_bf16
        for lag in range(1, w - 1):
            new_state_ref[lag, :, :] = state_ref[lag - 1, :, :]


def layer_sconv_decode_pallas(
    x: jax.Array,                       # (B, D) bf16
    conv_state: jax.Array,              # (W - 1, B, D) bf16
    weight: jax.Array,                  # (W, D) bf16/f32
    positions: jax.Array,               # (B,) int32
    *,
    residual: jax.Array | None = None,  # optional (B, D) bf16/f32
    bb: int = 16,
) -> tuple[jax.Array, jax.Array]:
    """Launch single-pass Pallas TPU v5p kernel for static hidden-dim short conv + residual.

    Automatically pads `B` to a multiple of `bb` (default 16 for exact `(16, 128)` bf16
    TPU hardware tile alignment) when `B % bb != 0`, and slices back to `B`. When
    `B % bb == 0` and inputs are already bf16 / int32, compiles with `temp_bytes == 0`.
    """
    b_orig, d = x.shape
    w = weight.shape[0]
    if weight.shape != (w, d):
        raise ValueError(f"weight shape {weight.shape} != {(w, d)}")
    if conv_state.shape != (w - 1, b_orig, d):
        raise ValueError(f"conv_state shape {conv_state.shape} != {(w - 1, b_orig, d)}")
    if positions.shape != (b_orig,):
        raise ValueError(f"positions shape {positions.shape} != {(b_orig,)}")
    if residual is not None and residual.shape != (b_orig, d):
        raise ValueError(f"residual shape {residual.shape} != {(b_orig, d)}")
    if d % 128 != 0:
        raise ValueError(f"D={d} must be a multiple of 128 for TPU v5p tiling")
    if bb % 16 != 0:
        raise ValueError(f"bb={bb} must be a multiple of 16 for bf16 TPU tile alignment")

    if b_orig == 0:
        return jnp.empty((0, d), dtype=jnp.bfloat16), conv_state

    pad_b = (bb - (b_orig % bb)) % bb
    b_pad = b_orig + pad_b
    if pad_b:
        x = jnp.pad(x, ((0, pad_b), (0, 0)))
        conv_state = jnp.pad(conv_state, ((0, 0), (0, pad_b), (0, 0)))
        positions = jnp.pad(positions, ((0, pad_b),))
        if residual is not None:
            residual = jnp.pad(residual, ((0, pad_b), (0, 0)))

    if positions.dtype != jnp.int32:
        positions = positions.astype(jnp.int32)

    num_b_tiles = b_pad // bb
    has_residual = residual is not None

    in_specs = [
        pl.BlockSpec((bb, d), lambda bt, *_: (bt, 0)),
        pl.BlockSpec((w - 1, bb, d), lambda bt, *_: (0, bt, 0)),
        pl.BlockSpec((w, d), lambda bt, *_: (0, 0)),
    ]
    args = [positions, x, conv_state, weight]
    if has_residual:
        in_specs.append(pl.BlockSpec((bb, d), lambda bt, *_: (bt, 0)))
        args.append(residual)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(num_b_tiles,),
        in_specs=in_specs,
        out_specs=[
            pl.BlockSpec((bb, d), lambda bt, *_: (bt, 0)),
            pl.BlockSpec((w - 1, bb, d), lambda bt, *_: (0, bt, 0)),
        ],
    )

    kernel_fn = functools.partial(
        _layer_sconv_kernel,
        bb=bb,
        w=w,
        has_residual=has_residual,
    )

    out, new_state = pl.pallas_call(
        kernel_fn,
        out_shape=[
            jax.ShapeDtypeStruct((b_pad, d), jnp.bfloat16),
            jax.ShapeDtypeStruct((w - 1, b_pad, d), jnp.bfloat16),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=60 * 1024**2,
        ),
        name="inkling2_v5p_layer_sconv_decode",
    )(*args)

    if pad_b:
        return out[:b_orig], new_state[:, :b_orig, :]
    return out, new_state
