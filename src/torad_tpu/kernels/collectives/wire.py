# cython: annotation_typing=False
"""Quantized ICI reduction kernels and wire formats."""

from __future__ import annotations

from collections.abc import Callable
import functools
import jax
import jax.numpy as jnp


FP8_E4M3_DTYPE = jnp.float8_e4m3fn


FP8_E4M3_MAX: float = 448.0


INT8_WIRE_MAX: float = 127.0


VALID_ICI_WIRE_MODES: tuple[str, ...] = ("bf16", "fp8_e4m3", "int8", "auto")


def _resolve_axis_size(axis_name: str | None) -> int:
    """Return static collective axis size, or `1` when `axis_name` is `None` or unbound."""
    if axis_name is None:
        return 1
    try:
        return int(jax.lax.axis_size(axis_name))
    except (NameError, ValueError, KeyError):
        return 1


def _safe_row_scale(
    amax: jax.Array,
    qmax: float,
    row_finite: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute `(scale_f32, inv_scale_f32, usable)` with zero/non-finite/subnormal row protection.

    Mirrors `vllm_torchtpu/kernels/fp8_wire.py` `row_scale`, additionally guarding:
      1. Backends where `jnp.max` lowers to IEEE `maxNum` (ignoring single-lane `NaN`s) via
         explicit `row_finite = jnp.all(jnp.isfinite(xf), axis=-1, keepdims=True)`.
      2. Subnormal rows whose reciprocal `1 / scale` would overflow `float32`.
    Any row with `amax == 0`, any non-finite lane (`NaN` or `+-Inf`), or overflowing `1 / scale`
    gets `usable = False`, `scale = 0.0`, and `inv_scale = 0.0` so the caller zeros the row whole.
    """
    raw_scale = amax.astype(jnp.float32) / jnp.float32(qmax)
    cand_usable = jnp.isfinite(raw_scale) & (raw_scale > jnp.float32(0.0))
    if row_finite is not None:
        cand_usable = cand_usable & row_finite
    safe_denom = jnp.where(cand_usable, raw_scale, jnp.float32(1.0))
    raw_sinv = jnp.where(cand_usable, jnp.float32(1.0) / safe_denom, jnp.float32(0.0))
    usable = cand_usable & jnp.isfinite(raw_sinv)
    scale = jnp.where(usable, raw_scale, jnp.float32(0.0))
    sinv = jnp.where(usable, raw_sinv, jnp.float32(0.0))
    return scale, sinv, usable


def rowquant_fp8_e4m3_v3(x_bf16: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-row dynamic `float8_e4m3fn` quantization with zero & non-finite row safety.

    Args:
        x_bf16: `(..., D)` activation tensor (`bfloat16` or `float32`).

    Returns:
        `(x_fp8, row_scale_f32)` where `x_fp8` has shape `(..., D)` (`float8_e4m3fn`) and
        `row_scale_f32` has shape `(..., 1)` (`float32`).
    """
    if x_bf16.ndim < 1:
        raise ValueError(f"Expected >=1D tensor for rowquant_fp8_e4m3_v3, got shape {x_bf16.shape}")
    xf = x_bf16.astype(jnp.float32)
    row_finite = jnp.all(jnp.isfinite(xf), axis=-1, keepdims=True)
    clean_in = jnp.where(row_finite, xf, jnp.float32(0.0))
    amax = jnp.max(jnp.abs(clean_in), axis=-1, keepdims=True)
    scale, sinv, usable = _safe_row_scale(amax, FP8_E4M3_MAX, row_finite=row_finite)
    clean_xf = jnp.where(usable, clean_in, jnp.float32(0.0))
    scaled = jnp.clip(clean_xf * sinv, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    x_fp8 = jnp.where(usable, scaled, jnp.float32(0.0)).astype(FP8_E4M3_DTYPE)
    return x_fp8, scale


def dequant_sum_fp8_e4m3_v3(
    gathered_fp8: jax.Array,
    gathered_scale_f32: jax.Array,
) -> jax.Array:
    """Dequantize gathered `(C, ..., D) float8_e4m3fn` in FP32 and sum across shards to `bfloat16`."""
    if gathered_fp8.ndim < 2:
        raise ValueError(
            f"Expected >=2D (num_shards, ..., D) gathered_fp8, got shape {gathered_fp8.shape}"
        )
    sc = gathered_scale_f32.astype(jnp.float32)
    if sc.ndim == gathered_fp8.ndim - 1:
        sc = sc[..., None]
    elif sc.ndim != gathered_fp8.ndim:
        raise ValueError(
            f"Incompatible gathered_scale_f32 shape {gathered_scale_f32.shape} for {gathered_fp8.shape}"
        )
    deq_f32 = gathered_fp8.astype(jnp.float32) * sc
    return jnp.sum(deq_f32, axis=0).astype(jnp.bfloat16)


def rowquant_int8_v3(x_bf16: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-row symmetric `int8` (`[-127, 127]`) quantization with zero & non-finite row safety.

    Args:
        x_bf16: `(..., D)` activation tensor (`bfloat16` or `float32`).

    Returns:
        `(x_i8, row_scale_f32)` where `x_i8` has shape `(..., D)` (`int8`) and
        `row_scale_f32` has shape `(..., 1)` (`float32`).
    """
    if x_bf16.ndim < 1:
        raise ValueError(f"Expected >=1D tensor for rowquant_int8_v3, got shape {x_bf16.shape}")
    xf = x_bf16.astype(jnp.float32)
    row_finite = jnp.all(jnp.isfinite(xf), axis=-1, keepdims=True)
    clean_in = jnp.where(row_finite, xf, jnp.float32(0.0))
    amax = jnp.max(jnp.abs(clean_in), axis=-1, keepdims=True)
    scale, sinv, usable = _safe_row_scale(amax, INT8_WIRE_MAX, row_finite=row_finite)
    clean_xf = jnp.where(usable, clean_in, jnp.float32(0.0))
    q_f32 = jnp.clip(jnp.round(clean_xf * sinv), -INT8_WIRE_MAX, INT8_WIRE_MAX)
    x_i8 = jnp.where(usable, q_f32, jnp.float32(0.0)).astype(jnp.int8)
    return x_i8, scale


def dequant_sum_int8_v3(
    gathered_i8: jax.Array,
    gathered_scale_f32: jax.Array,
) -> jax.Array:
    """Dequantize gathered `(C, ..., D) int8` in FP32 and sum across shards to `bfloat16`."""
    if gathered_i8.ndim < 2:
        raise ValueError(
            f"Expected >=2D (num_shards, ..., D) gathered_i8, got shape {gathered_i8.shape}"
        )
    sc = gathered_scale_f32.astype(jnp.float32)
    if sc.ndim == gathered_i8.ndim - 1:
        sc = sc[..., None]
    elif sc.ndim != gathered_i8.ndim:
        raise ValueError(
            f"Incompatible gathered_scale_f32 shape {gathered_scale_f32.shape} for {gathered_i8.shape}"
        )
    # Every int8 in [-127, 127] converts bit-exactly through bf16 -> f32 on TPU MXU/VPU
    deq_f32 = gathered_i8.astype(jnp.bfloat16).astype(jnp.float32) * sc
    return jnp.sum(deq_f32, axis=0).astype(jnp.bfloat16)


def ici_lowbit_psum_v3(
    x_bf16: jax.Array,
    *,
    axis_name: str | None = "tp",
    mode: str = "auto",
    min_tokens_for_lowbit: int = 32,
) -> jax.Array:
    """Drop-in replacement for `jax.lax.psum(x_bf16, axis_name="tp")` with FP8/INT8 ICI wire.

    Modes:
      - `"bf16"`: native `jax.lax.psum(x_bf16, axis_name=axis_name)`.
      - `"fp8_e4m3"`: safe per-row dynamic `float8_e4m3fn` quantization + single fused
        `jax.lax.all_gather` of `(x_fp8, row_scale_f32)` + FP32 dequantize & cross-shard sum -> BF16.
      - `"int8"`: symmetric per-row `int8` (`[-127, 127]`) quantization + `all_gather` + FP32 sum.
      - `"auto"`: uses `"bf16"` when total tokens `T < min_tokens_for_lowbit`, and `"fp8_e4m3"`
        when `T >= min_tokens_for_lowbit`.

    Gracefully returns `x_bf16` (as `bfloat16`) when `axis_name` is `None`, unbound, or size `1`.
    """
    if mode not in VALID_ICI_WIRE_MODES:
        raise ValueError(f"Unsupported ICI wire mode={mode!r}; expected one of {VALID_ICI_WIRE_MODES}")
    if min_tokens_for_lowbit < 0:
        raise ValueError(f"min_tokens_for_lowbit must be >= 0, got {min_tokens_for_lowbit}")
    if x_bf16.ndim < 1:
        raise ValueError(f"Expected >=1D activation tensor, got shape {x_bf16.shape}")

    x_in = x_bf16 if x_bf16.dtype == jnp.bfloat16 else x_bf16.astype(jnp.bfloat16)
    axis_size = _resolve_axis_size(axis_name)
    if axis_size <= 1 or x_in.size == 0:
        return x_in

    assert axis_name is not None
    orig_shape = x_in.shape
    hidden_dim = orig_shape[-1]
    total_tokens = int(x_in.size // hidden_dim)

    effective_mode = mode
    if effective_mode == "auto":
        effective_mode = "bf16" if total_tokens < min_tokens_for_lowbit else "fp8_e4m3"

    if effective_mode == "bf16":
        return jax.lax.psum(x_in, axis_name=axis_name)

    x_2d = x_in.reshape(total_tokens, hidden_dim)
    if effective_mode == "fp8_e4m3":
        x_fp8, row_scale_f32 = rowquant_fp8_e4m3_v3(x_2d)
        gathered_fp8, gathered_scale_f32 = jax.lax.all_gather(
            (x_fp8, row_scale_f32),
            axis_name=axis_name,
            axis=0,
            tiled=False,
        )
        out_2d = dequant_sum_fp8_e4m3_v3(gathered_fp8, gathered_scale_f32)
        return out_2d.reshape(orig_shape)

    # effective_mode == "int8"
    x_i8, row_scale_f32 = rowquant_int8_v3(x_2d)
    gathered_i8, gathered_scale_f32 = jax.lax.all_gather(
        (x_i8, row_scale_f32),
        axis_name=axis_name,
        axis=0,
        tiled=False,
    )
    out_2d = dequant_sum_int8_v3(gathered_i8, gathered_scale_f32)
    return out_2d.reshape(orig_shape)


def make_ici_lowbit_psum_fn(
    *,
    axis_name: str | None = "tp",
    mode: str = "auto",
    min_tokens_for_lowbit: int = 32,
) -> Callable[[jax.Array], jax.Array]:
    """Bind `(axis_name, mode, min_tokens_for_lowbit)` into a 1-arg `collective_psum_fn`."""
    if mode not in VALID_ICI_WIRE_MODES:
        raise ValueError(f"Unsupported ICI wire mode={mode!r}; expected one of {VALID_ICI_WIRE_MODES}")
    return functools.partial(
        ici_lowbit_psum_v3,
        axis_name=axis_name,
        mode=mode,
        min_tokens_for_lowbit=min_tokens_for_lowbit,
    )
