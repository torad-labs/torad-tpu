"""Pure-JAX reference: TPU-native 3-bit bit-plane MoE Gate+Up + Inkling 2 Softcapped SiTU.

Packing layout (3.50 bits/weight, 100% TPU 4096 B tile aligned, zero LUT gathers):
For weights W of shape (E, K, N) with K % 512 == 0 and N % 128 == 0:
  - K is split into `num_kp = K // 512` super-tiles of 512 rows (2 x 256-row sub-tiles).
  - Within each 256-row sub-tile, row `k = 8 * p + r` (p in 0..31, sublane r in 0..7):
      * `lo2`   : (E, K // 512, 32, N) uint32   (16 rows per 256-row sub-tile; 2 bits/weight)
      * `hi1`   : (E, K // 512, 16, N) uint32   (8 rows per 256-row sub-tile; 1 bit/weight)
      * `scales`: (E, K // 512, 16, N) bfloat16 (G = 32 contiguous K-rows; 16 bf16 rows = 4096 B tile)
  - Unpacked signed 3-bit integer: q = ((lo2_digit | (hi1_digit << 2)) - 4) in [-4, 3].
  - Dequantized weight: w = q.astype(bf16) * scale.

This file also exposes `computation(...)` and `get_inputs()` for direct use with MaxKernel.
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
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
)

K_SUPER_TILE = 512
K_SUB_TILE = 256
GROUP_SIZE = 32
GROUPS_PER_SUBTILE = K_SUB_TILE // GROUP_SIZE   # 8
GROUPS_PER_SUPERTILE = K_SUPER_TILE // GROUP_SIZE  # 16
SUBLANES = 8
CHUNKS_PER_SUBTILE = K_SUB_TILE // SUBLANES     # 32


class Packed3BitWeights(NamedTuple):
    """TPU-native 3-bit packed weights for E experts of shape (K, N)."""

    lo2: jax.Array     # (E, K // 512, 32, N), uint32
    hi1: jax.Array     # (E, K // 512, 16, N), uint32
    scales: jax.Array  # (E, K // 512, 16, N), bfloat16


def quantize_pack_3bit_tpu(weights_f32: np.ndarray) -> Packed3BitWeights:
    """Quantize and pack float32 weights (..., K, N) into 512-row TPU-native 3-bit bit-planes."""
    w = np.asarray(weights_f32, dtype=np.float32)
    leading = w.shape[:-2]
    k, n = w.shape[-2], w.shape[-1]
    if k % K_SUPER_TILE != 0:
        raise ValueError(f"K={k} must be a multiple of {K_SUPER_TILE}")
    if n % 128 != 0:
        raise ValueError(f"N={n} must be a multiple of 128")

    num_kp = k // K_SUPER_TILE
    # (..., num_kp, 2 subtiles, 8 groups, 32 rows, N)
    w_grp = w.reshape(*leading, num_kp, 2, GROUPS_PER_SUBTILE, GROUP_SIZE, n)
    amax = np.max(np.abs(w_grp), axis=-2)
    scales_f32 = np.where(amax > 0.0, amax / 3.0, 1.0).astype(np.float32)
    scales_bf16 = jnp.asarray(scales_f32, dtype=jnp.bfloat16)
    scales_eff = np.asarray(scales_bf16, dtype=np.float32)

    q_signed = np.clip(
        np.round(w_grp / np.maximum(scales_eff[..., None, :], 1e-8)), -4, 3
    ).astype(np.int32)
    q_unsigned = (q_signed + 4).astype(np.uint32)  # [0, 7]

    # (..., num_kp, 2 subtiles, 32 chunks p, 8 sublanes r, N)
    q_chunks = q_unsigned.reshape(*leading, num_kp, 2, CHUNKS_PER_SUBTILE, SUBLANES, n)
    lo_bits = q_chunks & np.uint32(3)
    hi_bits = (q_chunks >> np.uint32(2)) & np.uint32(1)

    lo2 = np.zeros((*leading, num_kp, 2, 2 * SUBLANES, n), dtype=np.uint32)
    hi1 = np.zeros((*leading, num_kp, 2, SUBLANES, n), dtype=np.uint32)

    for p in range(16):
        lo2[..., :SUBLANES, :] |= lo_bits[..., p, :, :] << np.uint32(2 * p)
        lo2[..., SUBLANES:, :] |= lo_bits[..., 16 + p, :, :] << np.uint32(2 * p)
    for p in range(32):
        hi1 |= hi_bits[..., p, :, :] << np.uint32(p)

    return Packed3BitWeights(
        lo2=jnp.asarray(lo2.reshape(*leading, num_kp, 32, n), dtype=jnp.uint32),
        hi1=jnp.asarray(hi1.reshape(*leading, num_kp, 16, n), dtype=jnp.uint32),
        scales=scales_bf16.reshape(*leading, num_kp, GROUPS_PER_SUPERTILE, n),
    )


def unpack_3bit_tpu_ref(lo2: jax.Array, hi1: jax.Array, scales: jax.Array) -> jax.Array:
    """Pure-JAX branchless unpack for one expert: (num_kp, 32/16/16, N) -> (K, N) bfloat16."""
    num_kp, _, n = lo2.shape
    lo2_sub = lo2.reshape(num_kp * 2, 16, n)
    hi1_sub = hi1.reshape(num_kp * 2, 8, n)
    sc_sub = scales.reshape(num_kp * 2, 8, n)

    shifts_lo = (jnp.arange(16, dtype=jnp.uint32) * 2)[None, :, None, None]
    shifts_hi = jnp.arange(32, dtype=jnp.uint32)[None, :, None, None]

    lo_a = (lo2_sub[:, None, :SUBLANES, :] >> shifts_lo) & jnp.uint32(3)
    lo_b = (lo2_sub[:, None, SUBLANES:, :] >> shifts_lo) & jnp.uint32(3)
    lo_all = jnp.concatenate([lo_a, lo_b], axis=1)             # (num_kp*2, 32, 8, N)
    hi_all = (hi1_sub[:, None, :, :] >> shifts_hi) & jnp.uint32(1)

    q_signed = (lo_all | (hi_all << jnp.uint32(2))).astype(jnp.int32) - jnp.int32(4)
    q_grouped = q_signed.reshape(num_kp * 2, GROUPS_PER_SUBTILE, GROUP_SIZE, n).astype(jnp.bfloat16)
    w = q_grouped * sc_sub[:, :, None, :]
    return w.reshape(num_kp * K_SUPER_TILE, n)


def softcapped_situ(
    gate: jax.Array,
    up: jax.Array,
    *,
    gate_cap: float = MLP_GATE_SOFTCAP,
    up_cap: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Inkling 2 exact Softcapped SiTU (sigmoid on RAW gate BEFORE tanh softcap)."""
    g = gate.astype(jnp.float32)
    u = up.astype(jnp.float32)
    sig = jax.nn.sigmoid(g)
    g_cap = gate_cap * jnp.tanh(g / gate_cap)
    u_cap = up_cap * jnp.tanh(u / up_cap)
    return ((g_cap * sig) * u_cap).astype(jnp.bfloat16)


def moe_3bit_gate_up_situ_ref(
    x: jax.Array,             # (num_slots, M, K) bfloat16
    gate_lo2: jax.Array,      # (E, K // 512, 32, N) uint32
    gate_hi1: jax.Array,      # (E, K // 512, 16, N) uint32
    gate_scales: jax.Array,   # (E, K // 512, 16, N) bfloat16
    up_lo2: jax.Array,        # (E, K // 512, 32, N) uint32
    up_hi1: jax.Array,        # (E, K // 512, 16, N) uint32
    up_scales: jax.Array,     # (E, K // 512, 16, N) bfloat16
    expert_ids: jax.Array,    # (num_slots,) int32
) -> jax.Array:
    """Pure-JAX reference for HBM3-resident 3-bit MoE Gate+Up+SiTU across active expert slots."""
    num_slots = x.shape[0]
    outputs = []
    for s in range(num_slots):
        eid = expert_ids[s]
        w_gate = unpack_3bit_tpu_ref(gate_lo2[eid], gate_hi1[eid], gate_scales[eid])
        w_up = unpack_3bit_tpu_ref(up_lo2[eid], up_hi1[eid], up_scales[eid])
        gate_out = jnp.dot(x[s], w_gate, preferred_element_type=jnp.float32)
        up_out = jnp.dot(x[s], w_up, preferred_element_type=jnp.float32)
        outputs.append(softcapped_situ(gate_out, up_out))
    return jnp.stack(outputs, axis=0)


# Standard MaxKernel entry points
computation = moe_3bit_gate_up_situ_ref


def get_inputs(
    num_slots: int = 8,
    m: int = 16,
    k: int = HIDDEN_SIZE,
    n: int = INTERMEDIATE_SIZE,
    num_experts: int = EXPERTS_PER_CHIP,
):
    """Generate realistic TPU v5p per-chip Inkling 2 Small inputs for MaxKernel / benchmarking."""
    rng = np.random.default_rng(0)
    gate = quantize_pack_3bit_tpu(rng.normal(0, 0.04, size=(num_experts, k, n)))
    up = quantize_pack_3bit_tpu(rng.normal(0, 0.04, size=(num_experts, k, n)))
    x = jnp.asarray(rng.normal(0, 0.5, size=(num_slots, m, k)), dtype=jnp.bfloat16)
    expert_ids = jnp.asarray(rng.integers(0, num_experts, size=(num_slots,)), dtype=jnp.int32)
    return (
        x,
        gate.lo2, gate.hi1, gate.scales,
        up.lo2, up.hi1, up.scales,
        expert_ids,
    )
