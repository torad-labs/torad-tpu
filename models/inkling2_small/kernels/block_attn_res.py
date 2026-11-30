"""Pallas TPU v5p kernel: Single-Pass VMEM Fused Block Attention Residual + RMSNorm.

Why TPU v5p beats GPU Triton here (3x less HBM3 traffic):
  - On GPU, Triton must stream `stack (N_STACK, T, D)` and `last (T, D)` from HBM three
    separate times (Pass 1: per-source RMS & dots; Pass 2: mix RMS; Pass 3: output norm).
  - On TPU v5p (64 MiB VMEM/core), one token tile (`BT = 16`, `N_STACK = 8`, `D = 4608`)
    occupies only ~1.3 MiB in VMEM for all `stack + last + addend` tiles combined.
  - Every HBM3 tensor is DMA'd into VMEM **once** by Mosaic's double-buffered pipeline,
    scored, mixed in FP32, and passed straight through the fused sublayer RMSNorm in VMEM
    with zero intermediate HBM3 traffic.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.spec import ATTN_RES_NORMALIZE_VALUES, RMS_NORM_EPS


def _block_attn_res_kernel(
    stack_ref,      # (N_STACK, BT, D) bf16
    last_ref,       # (BT, D) bf16/f32
    query_ref,      # (D,) bf16/f32
    *opt_and_out,
    n_stack: int,
    has_addend: bool,
    apply_norm: bool,
    eps: float,
    norm_eps: float,
    normalize_values: bool,
):
    idx = 0
    addend_ref = None
    if has_addend:
        addend_ref = opt_and_out[idx]
        idx += 1
    norm_w_ref = None
    if apply_norm:
        norm_w_ref = opt_and_out[idx]
        idx += 1
    out_ref = opt_and_out[idx]

    q = query_ref[...].astype(jnp.float32)[None, :]  # (1, D)
    bt = last_ref.shape[0]
    inv_d = jnp.float32(1.0 / last_ref.shape[1])

    # Load last (+ optional addend) once into VREG/VMEM in FP32
    x_last = last_ref[...].astype(jnp.float32)
    if has_addend:
        x_last = x_last + addend_ref[...].astype(jnp.float32)

    # Pass 1 (VMEM-only): per-source inverse RMS and query dot products
    rstds = []
    logits = []
    for n in range(n_stack):
        x_n = stack_ref[n, :, :].astype(jnp.float32)
        rstd_n = jax.lax.rsqrt(jnp.sum(x_n * x_n, axis=-1) * inv_d + jnp.float32(eps))
        logit_n = jnp.sum(x_n * q, axis=-1) * rstd_n
        rstds.append(rstd_n)
        logits.append(logit_n)

    rstd_last = jax.lax.rsqrt(
        jnp.sum(x_last * x_last, axis=-1) * inv_d + jnp.float32(eps)
    )
    logit_last = jnp.sum(x_last * q, axis=-1) * rstd_last
    rstds.append(rstd_last)
    logits.append(logit_last)

    # Numerically stable softmax across the (N_STACK + 1) sources per token
    logits_mat = jnp.stack(logits, axis=0)  # (N_SRC, BT)
    probs = jax.nn.softmax(logits_mat, axis=0)  # (N_SRC, BT)
    if normalize_values:
        rstd_mat = jnp.stack(rstds, axis=0)  # (N_SRC, BT)
        weights = probs * rstd_mat
    else:
        weights = probs

    # Pass 2 (VMEM-only, zero extra HBM3 reads): FP32 weighted mix
    mix = jnp.zeros((bt, last_ref.shape[1]), dtype=jnp.float32)
    for n in range(n_stack):
        w_n = weights[n : n + 1, :].T  # (BT, 1)
        mix = mix + w_n * stack_ref[n, :, :].astype(jnp.float32)
    w_last = weights[n_stack : n_stack + 1, :].T
    mix = mix + w_last * x_last

    # Pass 3 (VMEM-only): optional fused sublayer RMSNorm
    if apply_norm:
        out_rstd = jax.lax.rsqrt(
            jnp.sum(mix * mix, axis=-1, keepdims=True) * inv_d + jnp.float32(norm_eps)
        )
        nw = norm_w_ref[...].astype(jnp.float32)[None, :]
        out_ref[...] = (mix * out_rstd * nw).astype(out_ref.dtype)
    else:
        out_ref[...] = mix.astype(out_ref.dtype)


def block_attn_res_pallas(
    stack: jax.Array,               # (N_STACK, T, D) bf16
    last: jax.Array,                # (T, D) bf16 or f32
    query: jax.Array,               # (D,) bf16 or f32
    *,
    addend: jax.Array | None = None,
    norm_w: jax.Array | None = None,
    eps: float = RMS_NORM_EPS,
    norm_eps: float = RMS_NORM_EPS,
    normalize_values: bool = ATTN_RES_NORMALIZE_VALUES,
    bt: int = 16,
) -> jax.Array:
    """Launch single-pass Pallas TPU v5p kernel for Inkling 2 Block Attention Residual.

    Automatically pads `T` to a multiple of `bt` (default 16 for exact bf16 4096-byte
    TPU tile alignment) when `T % bt != 0`, and slices back to `T`.
    """
    n_stack, t_orig, d = stack.shape
    if last.shape != (t_orig, d):
        raise ValueError(f"last shape {last.shape} != ({t_orig}, {d})")
    if query.shape != (d,):
        raise ValueError(f"query shape {query.shape} != ({d},)")
    if d % 128 != 0:
        raise ValueError(f"D={d} must be a multiple of 128 for TPU v5p tiling")
    if bt % 16 != 0:
        raise ValueError(f"bt={bt} must be a multiple of 16 for bf16 TPU tile alignment")
    if addend is not None and addend.shape != (t_orig, d):
        raise ValueError(f"addend shape {addend.shape} != ({t_orig}, {d})")
    if norm_w is not None and norm_w.shape != (d,):
        raise ValueError(f"norm_w shape {norm_w.shape} != ({d},)")

    if t_orig == 0:
        out_dtype = jnp.bfloat16 if norm_w is not None else jnp.float32
        return jnp.empty((0, d), dtype=out_dtype)

    # Pad token dim to multiple of bt for exact (16, 128) bf16 hardware tile alignment
    pad_t = (bt - (t_orig % bt)) % bt
    if pad_t:
        stack = jnp.pad(stack, ((0, 0), (0, pad_t), (0, 0)))
        last = jnp.pad(last, ((0, pad_t), (0, 0)))
        if addend is not None:
            addend = jnp.pad(addend, ((0, pad_t), (0, 0)))

    t_padded = t_orig + pad_t
    num_t_tiles = t_padded // bt
    has_addend = addend is not None
    apply_norm = norm_w is not None
    out_dtype = jnp.bfloat16 if apply_norm else jnp.float32

    in_specs = [
        pl.BlockSpec((n_stack, bt, d), lambda i: (0, i, 0)),
        pl.BlockSpec((bt, d), lambda i: (i, 0)),
        pl.BlockSpec((d,), lambda i: (0,)),
    ]
    args = [stack, last, query]

    if has_addend:
        in_specs.append(pl.BlockSpec((bt, d), lambda i: (i, 0)))
        args.append(addend)
    if apply_norm:
        in_specs.append(pl.BlockSpec((d,), lambda i: (0,)))
        args.append(norm_w)

    kernel_fn = functools.partial(
        _block_attn_res_kernel,
        n_stack=n_stack,
        has_addend=has_addend,
        apply_norm=apply_norm,
        eps=eps,
        norm_eps=norm_eps,
        normalize_values=normalize_values,
    )

    out = pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((t_padded, d), out_dtype),
        grid=(num_t_tiles,),
        in_specs=tuple(in_specs),
        out_specs=pl.BlockSpec((bt, d), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=60 * 1024**2,
        ),
        name="inkling2_v5p_block_attn_res",
    )(*args)

    return out[:t_orig] if pad_t else out
