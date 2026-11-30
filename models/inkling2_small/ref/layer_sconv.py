"""Pure-JAX reference for Inkling 2 Small Static Hidden-Dim Short Convolution.

Matches upstream `vllm/models/inkling2/nvidia/ops/sconv.py` and `torad-llama.cpp/src/models/inkling2.cpp`
for the two per-layer hidden-stream static short convolutions (`attn_sconv` and `mlp_sconv`,
`D = 4608`, `W = 4`):

  1. Causal depthwise W=4 static convolution with rolling 3-tap `conv_state (W - 1, B, D)`:
       y = (sum_{l=0..W-1} w[l, c] * x[t - l] + x[t]) * (W + 1)^-0.5
     where taps with `pos - l < 0` are masked to zero, accumulated in FP32 and rounded
     once to bf16.
  2. Optional fused residual add in FP32, rounded to bf16:
       out = (residual + y).astype(bf16)   if residual is not None else y
  3. Rolling conv-state shift (stores pre-conv input `x`):
       new_state[0] = x, new_state[lag] = conv_state[lag - 1] for lag in 1..W-2.

Also exposes `computation` + `get_inputs` for direct `/maxkernel` handoff on a TPU v5p VM.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from models.inkling2_small.spec import HIDDEN_SIZE, SCONV_KERNEL_SIZE


def layer_sconv_decode_ref(
    x: jax.Array,                       # (B, D) bf16
    conv_state: jax.Array,              # (W - 1, B, D) bf16 (lags 1..W-1)
    weight: jax.Array,                  # (W, D) bf16 or f32 (lags 0..W-1)
    positions: jax.Array,               # (B,) int32
    *,
    residual: jax.Array | None = None,  # optional (B, D) bf16 or f32
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX FP32 reference returning `(out_bf16 (B, D), new_conv_state (W - 1, B, D))`."""
    w = weight.shape[0]
    scale = jnp.float32((w + 1) ** -0.5)

    cur_bf16 = x.astype(jnp.bfloat16)
    cur_f32 = cur_bf16.astype(jnp.float32)

    acc = cur_f32 * weight[0].astype(jnp.float32)[None, :]
    for lag in range(1, w):
        valid = (positions >= jnp.int32(lag))[:, None]
        xt = jnp.where(
            valid,
            conv_state[lag - 1].astype(jnp.float32),
            jnp.float32(0.0),
        )
        acc = acc + xt * weight[lag].astype(jnp.float32)[None, :]

    y_bf16 = ((acc + cur_f32) * scale).astype(jnp.bfloat16)

    if residual is not None:
        out = (
            residual.astype(jnp.float32) + y_bf16.astype(jnp.float32)
        ).astype(jnp.bfloat16)
    else:
        out = y_bf16

    if w > 1:
        new_state = jnp.concatenate([cur_bf16[None, :, :], conv_state[:-1]], axis=0)
    else:
        new_state = conv_state

    return out, new_state


# ---------------------------------------------------------------------------
# MaxKernel entrypoints (computation + get_inputs) for TPU v5p VM handoff
# ---------------------------------------------------------------------------
def computation(
    x: jax.Array,
    conv_state: jax.Array,
    weight: jax.Array,
    positions: jax.Array,
    residual: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return layer_sconv_decode_ref(x, conv_state, weight, positions, residual=residual)


def get_inputs(
    *,
    batch_size: int = 32,
    hidden_size: int = HIDDEN_SIZE,
    w: int = SCONV_KERNEL_SIZE,
    seed: int = 0,
):
    """Generate realistic TPU v5p Inkling 2 Small hidden-stream sconv inputs."""
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = (jax.random.normal(k1, (batch_size, hidden_size)) * 1.5).astype(jnp.bfloat16)
    conv_state = (
        jax.random.normal(k2, (w - 1, batch_size, hidden_size)) * 1.5
    ).astype(jnp.bfloat16)
    weight = (jax.random.normal(k3, (w, hidden_size)) * 0.4).astype(jnp.bfloat16)
    residual = (jax.random.normal(k4, (batch_size, hidden_size)) * 2.0).astype(jnp.bfloat16)
    # Include pos=0,1,2 (partial history masking), pos=3 (full tap history), and long ctx
    base_pos = jnp.array([0, 1, 2, 3, 16, 100, 1024, 8192], dtype=jnp.int32)
    positions = base_pos[jnp.arange(batch_size) % base_pos.shape[0]]
    return x, conv_state, weight, positions, residual
