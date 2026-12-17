# cython: annotation_typing=False
"""Per-token, per-head symmetric INT8 / INT4 KV quantization (the plain, un-rotated path)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

__all__ = ["quantize_kv_tokens"]


def quantize_kv_tokens(
    k: jax.Array,
    v: jax.Array,
    *,
    dtype: DTypeLike = jnp.int8,
    scale_dtype: DTypeLike = jnp.bfloat16,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-token per-head symmetric quantization of K and V to `int8` (`[-127,127]`) or `int4` (`[-7,7]`).

    Args:
        k, v: `(..., H_kv, HEAD_DIM)` float/bf16.
    Returns:
        `(k_q, k_sc, v_q, v_sc)` where `k_sc, v_sc` have shape `(..., H_kv)` and dtype `scale_dtype`.
    """
    qmax = 7.0 if dtype == jnp.int4 else 127.0
    k_f = k.astype(jnp.float32)
    v_f = v.astype(jnp.float32)
    k_sc = jnp.maximum(jnp.max(jnp.abs(k_f), axis=-1) / qmax, 1e-12).astype(scale_dtype)
    v_sc = jnp.maximum(jnp.max(jnp.abs(v_f), axis=-1) / qmax, 1e-12).astype(scale_dtype)
    k_q = jnp.clip(jnp.rint(k_f / k_sc.astype(jnp.float32)[..., None]), -qmax, qmax).astype(dtype)
    v_q = jnp.clip(jnp.rint(v_f / v_sc.astype(jnp.float32)[..., None]), -qmax, qmax).astype(dtype)
    return k_q, k_sc, v_q, v_sc
