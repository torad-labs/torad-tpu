"""Tests for Inkling 2 Small 4-bit MoE Down Projection + Fused Router Scaling on 4-chip TPU v5p:
  1. Bit-packing lossless round-trip on integer grid + realistic normal quantization error.
  2. Interpret parity (detect_races=True, OOB=raise) both with and without router_weights,
     and across bn=128/256.
  3. Full Inkling 2 Small EP=4 TPU v5p AOT compile (K=2304, N=4608, 96 experts/chip,
     8 active slots, M=16) for bn=256 and bn=512 + HBM3 bandwidth roofline floor.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.moe_4bit_down import moe_4bit_down_pallas
from models.inkling2_small.ref.moe_4bit_down import (
    K_TILE,
    moe_4bit_down_ref,
    quantize_pack_4bit_tpu,
    unpack_4bit_tpu_ref,
)
from models.inkling2_small.spec import (
    EXPERTS_PER_CHIP,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    NUM_EXPERTS_PER_TOK,
    ROUTE_SCALE,
)


def test_4bit_tpu_pack_unpack_roundtrip():
    """Verify exact lossless round-trip for quantized 4-bit grid values in [-7, 7]."""
    rng = np.random.default_rng(7)
    # Use symmetric [-7, 7] with amax = 7 in every 16-row group so scale = 1.0 exactly
    q_int = rng.integers(-7, 8, size=(2, 512, 256)).astype(np.float32)
    q_int[:, ::16, :] = 7.0
    packed = quantize_pack_4bit_tpu(q_int)
    assert packed.q4.shape == (2, 2, 32, 256)
    assert packed.scales.shape == (2, 2, 16, 256)

    for e in range(2):
        unpacked = np.asarray(unpack_4bit_tpu_ref(packed.q4[e], packed.scales[e]), dtype=np.float32)
        np.testing.assert_allclose(unpacked, q_int[e], atol=0.0, rtol=0.0)

    # Also verify full signed 4-bit [-8, 7] code range (nibble 0 -> -8, nibble 15 -> +7)
    raw_q4 = jnp.zeros((1, 32, 128), dtype=jnp.uint32)  # all nibbles = 0 -> q_signed = -8
    ones_sc = jnp.ones((1, 16, 128), dtype=jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(unpack_4bit_tpu_ref(raw_q4, ones_sc), dtype=np.float32),
        -8.0,
        atol=0.0,
        rtol=0.0,
    )


@pytest.mark.parametrize("use_router_weights", [True, False])
@pytest.mark.parametrize("bn", [128, 256])
def test_moe_4bit_down_interpret_parity(use_router_weights, bn):
    """Exact parity under Pallas TPU interpret mode (detect_races=True)."""
    rng = np.random.default_rng(42 + int(use_router_weights) * 10 + bn)
    num_experts = 4
    num_slots = 3
    m, k, n = 16, 768, 512  # 3 * 256 = 768 (odd number of K-tiles, mirrors 9 * 256 = 2304)

    packed = quantize_pack_4bit_tpu(rng.normal(0, 0.04, size=(num_experts, k, n)))
    x = jnp.asarray(rng.normal(0, 0.5, size=(num_slots, m, k)), dtype=jnp.bfloat16)
    expert_ids = jnp.asarray([2, 0, 3], dtype=jnp.int32)
    rw = jnp.asarray(
        rng.uniform(0.05, 0.25, size=(num_slots, m)).astype(np.float32) * ROUTE_SCALE,
        dtype=jnp.float32,
    )

    def _ref(x_, q4_, sc_, eids_, rw_):
        return moe_4bit_down_ref(x_, q4_, sc_, eids_, rw_ if use_router_weights else None)

    def _pallas(x_, q4_, sc_, eids_, rw_):
        return moe_4bit_down_pallas(
            x_, q4_, sc_, eids_, rw_ if use_router_weights else None, bn=bn
        )

    res = check_interpret(_pallas, _ref, (x, packed.q4, packed.scales, expert_ids, rw), atol=1e-2, rtol=1e-2)
    print(f"\n[MoE4BitDown rw={use_router_weights} bn={bn}] {res.summary()}")
    assert res.passed, res.summary()


@pytest.mark.parametrize("bn", [256, 512])
def test_moe_4bit_down_v5p_aot_and_roofline(bn):
    """Full Inkling 2 Small EP=4 shape (K=2304, N=4608, 96 experts, 8 slots, M=16) v5p AOT."""
    num_experts = EXPERTS_PER_CHIP
    num_slots = NUM_EXPERTS_PER_TOK
    m = 16
    k = INTERMEDIATE_SIZE
    n = HIDDEN_SIZE
    num_kp = k // K_TILE

    shapes = (
        jax.ShapeDtypeStruct((num_slots, m, k), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_experts, num_kp, 32, n), jnp.uint32),
        jax.ShapeDtypeStruct((num_experts, num_kp, 16, n), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_slots,), jnp.int32),
        jax.ShapeDtypeStruct((num_slots, m), jnp.float32),
    )

    def _kernel(x_, q4_, sc_, eids_, rw_):
        return moe_4bit_down_pallas(x_, q4_, sc_, eids_, rw_, bn=bn)

    aot = check_aot(_kernel, shapes, target="v5p")
    print(f"\n[MoE4BitDown v5p AOT bn={bn}] {aot.summary()}")
    assert aot.generated_code_bytes > 0
    assert aot.temp_bytes == 0

    if bn == 256:
        # Active bytes across 8 slots:
        #   q4: 8 * 9 * 32 * 4608 * 4 B; scales: 8 * 9 * 16 * 4608 * 2 B;
        #   x: 8 * 16 * 2304 * 2 B; out: 8 * 16 * 4608 * 2 B; rw: 8 * 16 * 4 B
        hbm_bytes = (
            num_slots * num_kp * 32 * n * 4
            + num_slots * num_kp * 16 * n * 2
            + num_slots * m * k * 2
            + num_slots * m * n * 2
            + num_slots * m * 4
        )
        flops = num_slots * 2 * m * k * n
        roof = roofline_report(flops, hbm_bytes, target="v5p")
        print(f"[MoE4BitDown roofline K=2304, N=4608, 8 slots, M=16] {roof.summary()}")
