"""Pure-JAX reference: TPU-native 4-bit MoE Down Projection + Fused Router Weight Scaling.

Matches Inkling 2 Small `ffn_down_exps` dimensions (`K = 2304 = 9 * 256`, `N = 4608 = 18 * 256`,
`E = 96` experts/chip at EP=4 on 4-chip TPU v5p) and matches `Q3_K_M`'s higher precision on
`ffn_down_exps` (`Q4_K` vs `Q3_K` on gate/up):

Packing layout (5.00 bits/weight, block-16 granularity matching NVFP4, 100% TPU 4096 B aligned):
For weights W of shape (E, K, N) with K % 256 == 0 and N % 128 == 0:
  - K is split into `num_kp = K // 256` tiles of 256 rows (`2304 / 256 = 9` exact tiles).
  - Within each 256-row tile, row `k = 8 * p + r` (chunk `p in 0..31`, sublane `r in 0..7`):
      * `q4`    : (E, K // 256, 32, N) uint32   (4 bands x 8 sublanes; 8 4-bit nibbles/u32)
      * `scales`: (E, K // 256, 16, N) bfloat16 (G = 16 contiguous K-rows; 16 bf16 rows = 4096 B)
  - Signed 4-bit integer: q = nibble - 8 in [-8, 7].
  - Dequantized weight: w = q.astype(bf16) * scale.
  - Epilogue fuses per-token expert `router_weights` (already scaled by `route_scale = 8.0`)
    directly into the FP32 accumulator before casting to bf16.

Exposes `computation(...)` and `get_inputs()` for direct `/maxkernel` handoff on a TPU v5p VM.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.spec import (
    EXPERTS_PER_CHIP,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    NUM_EXPERTS_PER_TOK,
    ROUTE_SCALE,
)

K_TILE = 256
GROUP_SIZE = 16
GROUPS_PER_TILE = K_TILE // GROUP_SIZE      # 16 (exact 16x128 bf16 = 4096 B hardware tile)
SUBLANES = 8
CHUNKS_PER_TILE = K_TILE // SUBLANES        # 32
NIBBLES_PER_U32 = 8
BANDS_PER_TILE = CHUNKS_PER_TILE // NIBBLES_PER_U32  # 4


class Packed4BitWeights(NamedTuple):
    """TPU-native 4-bit packed weights for E experts of shape (K, N)."""

    q4: jax.Array      # (E, K // 256, 32, N), uint32
    scales: jax.Array  # (E, K // 256, 16, N), bfloat16


def quantize_pack_4bit_tpu(weights_f32: np.ndarray) -> Packed4BitWeights:
    """Quantize and pack float32 weights (..., K, N) into 256-row TPU-native 4-bit layout."""
    w = np.asarray(weights_f32, dtype=np.float32)
    leading = w.shape[:-2]
    k, n = w.shape[-2], w.shape[-1]
    if k % K_TILE != 0:
        raise ValueError(f"K={k} must be a multiple of {K_TILE}")
    if n % 128 != 0:
        raise ValueError(f"N={n} must be a multiple of 128")

    num_kp = k // K_TILE
    # (..., num_kp, 16 groups, 16 rows, N)
    w_grp = w.reshape(*leading, num_kp, GROUPS_PER_TILE, GROUP_SIZE, n)
    amax = np.max(np.abs(w_grp), axis=-2)
    scales_f32 = np.where(amax > 0.0, amax / 7.0, 1.0).astype(np.float32)
    scales_bf16 = jnp.asarray(scales_f32, dtype=jnp.bfloat16)
    scales_eff = np.asarray(scales_bf16, dtype=np.float32)

    q_signed = np.clip(
        np.round(w_grp / np.maximum(scales_eff[..., None, :], 1e-8)), -8, 7
    ).astype(np.int32)
    q_unsigned = (q_signed + 8).astype(np.uint32)  # [0, 15]

    # (..., num_kp, 4 bands, 8 nibbles, 8 sublanes, N)
    q_bands = q_unsigned.reshape(
        *leading, num_kp, BANDS_PER_TILE, NIBBLES_PER_U32, SUBLANES, n
    )
    q4 = np.zeros((*leading, num_kp, BANDS_PER_TILE, SUBLANES, n), dtype=np.uint32)
    for j in range(NIBBLES_PER_U32):
        q4 |= q_bands[..., j, :, :] << np.uint32(4 * j)

    return Packed4BitWeights(
        q4=jnp.asarray(q4.reshape(*leading, num_kp, 32, n), dtype=jnp.uint32),
        scales=scales_bf16.reshape(*leading, num_kp, GROUPS_PER_TILE, n),
    )


def unpack_4bit_tpu_ref(q4: jax.Array, scales: jax.Array) -> jax.Array:
    """Pure-JAX branchless unpack for one expert: (num_kp, 32/16, N) -> (K, N) bfloat16."""
    num_kp, _, n = q4.shape
    q4_bands = q4.reshape(num_kp, BANDS_PER_TILE, SUBLANES, n)
    shifts = (jnp.arange(NIBBLES_PER_U32, dtype=jnp.uint32) * 4)[None, None, :, None, None]
    # (num_kp, 4 bands, 8 nibbles, 8 sublanes, N)
    q_u = (q4_bands[:, :, None, :, :] >> shifts) & jnp.uint32(0xF)
    q_s = (q_u.astype(jnp.int32) - jnp.int32(8)).reshape(
        num_kp, GROUPS_PER_TILE, GROUP_SIZE, n
    ).astype(jnp.bfloat16)
    w = q_s * scales[:, :, None, :]
    return w.reshape(num_kp * K_TILE, n)


def moe_4bit_down_ref(
    x: jax.Array,                        # (num_slots, M, K) bfloat16
    down_q4: jax.Array,                  # (E, K // 256, 32, N) uint32
    down_scales: jax.Array,              # (E, K // 256, 16, N) bfloat16
    expert_ids: jax.Array,               # (num_slots,) int32
    router_weights: jax.Array | None = None,  # (num_slots, M) float32/bfloat16
) -> jax.Array:
    """Pure-JAX reference for HBM3-resident 4-bit MoE Down Projection + optional router scale."""
    num_slots = x.shape[0]
    outputs = []
    for s in range(num_slots):
        eid = expert_ids[s]
        w_down = unpack_4bit_tpu_ref(down_q4[eid], down_scales[eid])
        out = jnp.dot(x[s], w_down, preferred_element_type=jnp.float32)
        if router_weights is not None:
            out = out * router_weights[s].astype(jnp.float32)[:, None]
        outputs.append(out.astype(jnp.bfloat16))
    return jnp.stack(outputs, axis=0)


# Standard MaxKernel entry points
computation = moe_4bit_down_ref


def get_inputs(
    num_slots: int = NUM_EXPERTS_PER_TOK,
    m: int = 16,
    k: int = INTERMEDIATE_SIZE,
    n: int = HIDDEN_SIZE,
    num_experts: int = EXPERTS_PER_CHIP,
):
    """Generate realistic TPU v5p per-chip Inkling 2 Small inputs for MaxKernel / benchmarking."""
    rng = np.random.default_rng(1)
    down = quantize_pack_4bit_tpu(rng.normal(0, 0.04, size=(num_experts, k, n)))
    x = jnp.asarray(rng.normal(0, 0.5, size=(num_slots, m, k)), dtype=jnp.bfloat16)
    expert_ids = jnp.asarray(rng.integers(0, num_experts, size=(num_slots,)), dtype=jnp.int32)
    raw_w = rng.uniform(0.05, 0.25, size=(num_slots, m)).astype(np.float32)
    router_weights = jnp.asarray(raw_w * ROUTE_SCALE, dtype=jnp.float32)
    return x, down.q4, down.scales, expert_ids, router_weights
