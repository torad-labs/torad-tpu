"""$0 verification tests for Inkling 2 Small HBM3 3-bit MoE Gate+Up+SiTU on TPU v5p."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.moe_3bit_gate_up_situ import (
    moe_3bit_gate_up_situ_pallas,
)
from models.inkling2_small.ref.moe_3bit_gate_up_situ import (
    K_SUPER_TILE,
    moe_3bit_gate_up_situ_ref,
    quantize_pack_3bit_tpu,
    unpack_3bit_tpu_ref,
)
from models.inkling2_small.spec import (
    EXPERTS_PER_CHIP,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    plan_v5p4_memory,
)


def test_v5p4_memory_plan_fits_in_hbm3():
    plan = plan_v5p4_memory()
    assert plan.experts_per_chip == 96
    assert plan.free_hbm_gib_per_chip > 20.0
    assert plan.free_hbm_gib_cluster > 100.0
    assert plan.expert_hbm_read_us < 10.0
    print("\n" + plan.summary())


def test_pack_unpack_3bit_roundtrip():
    rng = np.random.default_rng(0)
    k, n = 1024, 256
    q_int = rng.integers(-4, 4, size=(k // 32, 32, n), dtype=np.int32)
    scales = rng.uniform(0.05, 0.25, size=(k // 32, 1, n)).astype(np.float32)
    w_ref = (q_int.astype(np.float32) * scales).reshape(k, n)

    packed = quantize_pack_3bit_tpu(w_ref)
    unpacked = np.asarray(
        unpack_3bit_tpu_ref(packed.lo2, packed.hi1, packed.scales), dtype=np.float32
    )
    assert float(np.max(np.abs(unpacked - w_ref))) < 0.2


def test_interpret_parity_exact():
    """Verify Pallas 3-bit MoE Gate+Up+SiTU against pure-JAX reference with race checks."""
    rng = np.random.default_rng(42)
    m, k, n = 16, 1024, 256
    num_experts = 6
    expert_ids = jnp.asarray([4, 0, 5, 2], dtype=jnp.int32)
    num_slots = expert_ids.shape[0]

    gate = quantize_pack_3bit_tpu(rng.normal(0, 0.08, size=(num_experts, k, n)))
    up = quantize_pack_3bit_tpu(rng.normal(0, 0.08, size=(num_experts, k, n)))
    x = jnp.asarray(rng.normal(0, 0.5, size=(num_slots, m, k)), dtype=jnp.bfloat16)

    inputs = (
        x,
        gate.lo2, gate.hi1, gate.scales,
        up.lo2, up.hi1, up.scales,
        expert_ids,
    )
    pallas_fn = functools.partial(moe_3bit_gate_up_situ_pallas, bn=128)
    res = check_interpret(
        pallas_fn,
        moe_3bit_gate_up_situ_ref,
        inputs,
        rtol=1e-2,
        atol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print("\n" + res.summary())


def test_aot_compile_v5p_full_inkling2_small_shapes():
    """Compile real Inkling 2 Small per-chip TPU v5p shapes (K=4608, N=2304, 96 experts/chip)."""
    num_slots = 8
    m = 16
    k = HIDDEN_SIZE          # 4608 = 9 * 512
    n = INTERMEDIATE_SIZE    # 2304 = 9 * 256
    num_kp = k // K_SUPER_TILE
    e = EXPERTS_PER_CHIP     # 96

    inputs = (
        jax.ShapeDtypeStruct((num_slots, m, k), jnp.bfloat16),
        jax.ShapeDtypeStruct((e, num_kp, 32, n), jnp.uint32),
        jax.ShapeDtypeStruct((e, num_kp, 16, n), jnp.uint32),
        jax.ShapeDtypeStruct((e, num_kp, 16, n), jnp.bfloat16),
        jax.ShapeDtypeStruct((e, num_kp, 32, n), jnp.uint32),
        jax.ShapeDtypeStruct((e, num_kp, 16, n), jnp.uint32),
        jax.ShapeDtypeStruct((e, num_kp, 16, n), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_slots,), jnp.int32),
    )

    pallas_fn = functools.partial(moe_3bit_gate_up_situ_pallas, bn=256)
    res = check_aot(pallas_fn, inputs, target="v5p")
    assert res.generated_code_bytes > 0

    # Roofline for 8 active expert slots x M=16 tokens on 1 v5p chip
    flops = num_slots * 2 * (2 * m * k * n)
    weight_bytes = num_slots * int(2 * k * n * 3.5 / 8)
    act_bytes = num_slots * (m * k + m * n) * 2
    roof = roofline_report(flops, weight_bytes + act_bytes, target="v5p")
    print("\n" + res.summary())
    print(roof.summary())
