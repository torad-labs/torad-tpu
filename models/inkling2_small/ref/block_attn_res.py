"""Pure-JAX reference for Inkling 2 Small Fused Block Attention Residual.

Matches upstream `vllm/models/inkling2/nvidia/ops/attn_res.py` and `config.json`:
  - `n_layers_per_attn_res_block = 6` -> up to `N_STACK = 8` stored blocks + 1 running
    partial block (`last`, optionally incremented by `addend`), all accumulated in fp32.
  - Per source `n in 0..N_STACK`:
      rstd_n  = rsqrt(mean(x_n^2) + eps)
      logit_n = dot(query, x_n) * rstd_n
  - `probs = softmax(logits)` over sources `0..N_STACK`.
  - Inkling 2 Small sets `attn_res_normalize_values = True`:
      weights_n = probs_n * rstd_n
      mix       = sum_n weights_n * x_n        (fp32)
  - Optional fused sublayer RMSNorm (`norm_w is not None`):
      out = (mix * rsqrt(mean(mix^2) + norm_eps) * norm_w).astype(bf16)
    Otherwise returns `mix` directly in fp32.

Also exposes `computation` + `get_inputs` for direct `/maxkernel` handoff on a TPU v5p VM.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from models.inkling2_small.spec import (
    ATTN_RES_NORMALIZE_VALUES,
    HIDDEN_SIZE,
    NUM_LAYERS,
    N_LAYERS_PER_ATTN_RES_BLOCK,
    RMS_NORM_EPS,
)

MAX_ATTN_RES_STACK = NUM_LAYERS // N_LAYERS_PER_ATTN_RES_BLOCK  # 8 completed blocks


def block_attn_res_ref(
    stack: jax.Array,               # (N_STACK, T, D) bfloat16 (N_STACK >= 0)
    last: jax.Array,                # (T, D) bfloat16 or float32
    query: jax.Array,               # (D,) bfloat16 or float32
    *,
    addend: jax.Array | None = None,   # optional (T, D) bfloat16 or float32
    norm_w: jax.Array | None = None,   # optional (D,) bfloat16 or float32
    eps: float = RMS_NORM_EPS,
    norm_eps: float = RMS_NORM_EPS,
    normalize_values: bool = ATTN_RES_NORMALIZE_VALUES,
) -> jax.Array:
    """Pure-JAX FP32 reference for Inkling 2 Block Attention Residual + optional RMSNorm."""
    last_f32 = last.astype(jnp.float32)
    if addend is not None:
        last_f32 = last_f32 + addend.astype(jnp.float32)

    if stack.shape[0] > 0:
        sources = jnp.concatenate(
            [stack.astype(jnp.float32), last_f32[None, :, :]], axis=0
        )  # (N_STACK + 1, T, D)
    else:
        sources = last_f32[None, :, :]  # (1, T, D)

    q_f32 = query.astype(jnp.float32)
    mean_sq = jnp.mean(sources * sources, axis=-1)  # (N_SRC, T)
    rstd = jax.lax.rsqrt(mean_sq + jnp.float32(eps))
    dots = jnp.einsum("ntd,d->nt", sources, q_f32)
    logits = dots * rstd

    probs = jax.nn.softmax(logits, axis=0)  # (N_SRC, T)
    weights = probs * rstd if normalize_values else probs
    mix = jnp.einsum("nt,ntd->td", weights, sources)  # (T, D) fp32

    if norm_w is None:
        return mix

    out_rstd = jax.lax.rsqrt(
        jnp.mean(mix * mix, axis=-1, keepdims=True) + jnp.float32(norm_eps)
    )
    out = mix * out_rstd * norm_w.astype(jnp.float32)[None, :]
    return out.astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# MaxKernel entrypoints (computation + get_inputs) for TPU v5p VM handoff
# ---------------------------------------------------------------------------
def computation(
    stack: jax.Array,
    last: jax.Array,
    query: jax.Array,
    addend: jax.Array,
    norm_w: jax.Array,
) -> jax.Array:
    return block_attn_res_ref(
        stack,
        last,
        query,
        addend=addend,
        norm_w=norm_w,
        eps=RMS_NORM_EPS,
        norm_eps=RMS_NORM_EPS,
        normalize_values=ATTN_RES_NORMALIZE_VALUES,
    )


def get_inputs(
    *,
    num_tokens: int = 32,
    n_stack: int = MAX_ATTN_RES_STACK,
    hidden_size: int = HIDDEN_SIZE,
    seed: int = 0,
):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    stack = jax.random.normal(k1, (n_stack, num_tokens, hidden_size), dtype=jnp.bfloat16)
    last = jax.random.normal(k2, (num_tokens, hidden_size), dtype=jnp.bfloat16)
    query = jax.random.normal(k3, (hidden_size,), dtype=jnp.bfloat16) * jnp.bfloat16(0.2)
    addend = jax.random.normal(k4, (num_tokens, hidden_size), dtype=jnp.bfloat16) * jnp.bfloat16(0.5)
    norm_w = (jnp.ones((hidden_size,), dtype=jnp.float32) + 0.1 * jax.random.normal(k5, (hidden_size,))).astype(jnp.bfloat16)
    return stack, last, query, addend, norm_w
