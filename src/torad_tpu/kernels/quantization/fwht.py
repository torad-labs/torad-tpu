"""Exact orthogonal 128-dim Walsh-Hadamard rotation for KV quantization and attention.

`fwht_rotate_128` is the shared primitive: the KV quantizers rotate before INT4 quantization and
the attention kernels rotate queries / un-rotate accumulators around FWHT-INT4 pools. It depends
only on the model's `HEAD_DIM`, so both sides import it from here.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
import numpy as np

from torad_tpu.kernels.defaults import HEAD_DIM

INV_SQRT_128: float = float(1.0 / math.sqrt(HEAD_DIM))
OUTLIER_SMOOTHING_FACTOR_128: float = float(math.sqrt(HEAD_DIM))  # 11.3137085x

__all__ = [
    "INV_SQRT_128",
    "OUTLIER_SMOOTHING_FACTOR_128",
    "fwht_rotate_128",
    "get_fwht_128_bf16",
    "get_fwht_sign_128_bf16",
]


@functools.lru_cache(maxsize=4)
def _sylvester_hadamard_sign_np(n: int = HEAD_DIM) -> np.ndarray:
    """Exact unnormalized Sylvester Walsh-Hadamard sign matrix (`+-1.0` in float64)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard dimension n must be a positive power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    h.setflags(write=False)
    return h


_SIGN_128_BF16_NP: np.ndarray = _sylvester_hadamard_sign_np(HEAD_DIM).astype(np.float32)
_NORM_128_F64_NP: np.ndarray = _sylvester_hadamard_sign_np(HEAD_DIM) * INV_SQRT_128


def get_fwht_sign_128_bf16() -> jax.Array:
    """Return cached `(128, 128) bfloat16` Sylvester Hadamard sign matrix `S_128` (`+-1.0` exact)."""
    return jnp.asarray(_SIGN_128_BF16_NP, dtype=jnp.bfloat16)


def get_fwht_128_bf16() -> jax.Array:
    """Return `(128, 128) bfloat16` normalized Walsh-Hadamard matrix `H_128 / sqrt(128)`."""
    return jnp.asarray(_NORM_128_F64_NP, dtype=jnp.bfloat16)


def fwht_rotate_128(
    x: jax.Array,
    *,
    dtype: DTypeLike | None = None,
) -> jax.Array:
    """Apply exact orthogonal symmetric 128-dim Walsh-Hadamard rotation along the last axis.

    Since `H_128 = S_128 / sqrt(128)` satisfies `H_128 == H_128.T` and `H_128 @ H_128.T == I`,
    `(q @ H_128) @ (k @ H_128)^T == q @ k^T` and `(p @ (v @ H_128)) @ H_128 == p @ v` identically!

    On `bfloat16` inputs, executes a single 1-cycle `(N, 128) bf16 @ (128, 128) bf16 -> f32` MXU
    matmul against the exact `+-1.0` `bfloat16` sign matrix followed by FP32 `* (1 / sqrt(128))`,
    avoiding `bfloat16` rounding error on `1 / sqrt(128)` while running at full MXU throughput.
    """
    if x.shape[-1] != HEAD_DIM:
        raise ValueError(f"fwht_rotate_128 expects last axis == {HEAD_DIM}, got {x.shape}")
    out_dtype = x.dtype if dtype is None else dtype
    contract_dims = (((x.ndim - 1,), (0,)), ((), ()))
    if x.dtype == jnp.bfloat16:
        s_bf16 = get_fwht_sign_128_bf16()
        y_f32 = (
            jax.lax.dot_general(
                x,
                s_bf16,
                dimension_numbers=contract_dims,
                preferred_element_type=jnp.float32,
            )
            * jnp.float32(INV_SQRT_128)
        )
    else:
        s_f32 = jnp.asarray(_SIGN_128_BF16_NP, dtype=jnp.float32)
        y_f32 = (
            jax.lax.dot_general(
                x.astype(jnp.float32),
                s_f32,
                dimension_numbers=contract_dims,
                preferred_element_type=jnp.float32,
            )
            * jnp.float32(INV_SQRT_128)
        )
    return y_f32.astype(out_dtype)
