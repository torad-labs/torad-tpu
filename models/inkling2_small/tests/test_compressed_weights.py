"""$0 verification tests for Lever #1 weight compression on 4-chip TPU v5p:
  1. Exact 4.50-bpw MoE Down (`G=32`, packed u32 bf16 scales):
     - Lossless pack/unpack round-trip (scales_u32 + 4-bit nibbles + full [-8, 7] range).
     - Gaussian quantization quality vs G=16 (5.00 bpw) reference.
     - Pallas TPU interpret parity (`detect_races=True`, `OOB=raise`) with/without
       `router_weights` across `bn=256` and `bn=512`.
     - Real Mosaic `v5p` AOT compilation (`temp_bytes == 0`) on full Inkling 2 Small
       EP=4 shape (`K=2304, N=4608, 96E, 8 slots, M=16`) + roofline comparison vs 5.0 bpw.
  2. INT8 Dense Linear (`W_i8: (K, N) int8`, `scales: (N,) f32`):
     - Quantization round-trip + zero-column safety + cosine similarity `> 0.9999` vs BF16.
     - Pallas TPU interpret parity (`detect_races=True`, `OOB=raise`) across `M=1, 7, 16, 32`
       and Q / K / O / router-like shapes (`bn=128` & `256`, `bf16` & `f32` outputs).
     - Real Mosaic `v5p` AOT compilation (`temp_bytes == 0`) on ALL real Inkling 2 Small
       TP=4 shapes (`Q: 4608->1536`, `K: 4608->256`, `O: 1536->4608`, `LM head: 4608->50304`
       & `4608->50432`, `bf16` & `f32`) + roofline speedup vs BF16 (~2x!).
  3. 291K Full-Cluster Capacity & Decode Latency Planner (`plan_v5p4_291k_capacity`):
     - Exact HBM3 accounting across BF16 / INT8 / K8V4 / FWHT-INT4 KV modes on 4x v5p-8.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.compressed_weights import (
    dense_int8_linear_pallas,
    moe_4bit_down_g32_pallas,
)
from models.inkling2_small.ref.compressed_weights import (
    G32_GROUPS_PER_TILE,
    K_TILE,
    computation,
    dense_int8_linear_computation,
    dense_int8_linear_ref,
    dequantize_dense_int8,
    get_dense_int8_linear_inputs,
    get_inputs,
    get_moe_4bit_down_g32_inputs,
    moe_4bit_down_g32_computation,
    moe_4bit_down_g32_ref,
    pack_scales_bf16_to_u32,
    plan_v5p4_291k_capacity,
    quantize_dense_int8,
    quantize_pack_4bit_g32_tpu,
    unpack_4bit_g32_tpu_ref,
    unpack_scales_u32_to_bf16,
)
from models.inkling2_small.ref.moe_4bit_down import (
    quantize_pack_4bit_tpu as quantize_pack_4bit_g16_tpu,
    unpack_4bit_tpu_ref as unpack_4bit_g16_tpu_ref,
)
from models.inkling2_small.spec import (
    EXPERTS_PER_CHIP,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    NUM_EXPERTS_PER_TOK,
    Q_HEADS_PER_CHIP,
    ROUTE_SCALE,
)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / max(denom, 1e-12))


# ---------------------------------------------------------------------------
# 1. Exact 4.50-bpw MoE Down (G=32, packed u32 bf16 scales)
# ---------------------------------------------------------------------------
def test_4bit_g32_pack_unpack_roundtrip_and_quant_accuracy():
    """Verify exact lossless pack/unpack (scales_u32 + nibbles), 4.50 bpw size, and G=32 vs G=16 accuracy."""
    rng = np.random.default_rng(7)

    # (a) Bit-exact round-trip of pack_scales_bf16_to_u32 / unpack_scales_u32_to_bf16
    # Include positive, negative, tiny, large, and zero bf16 values across multiple 256-col blocks
    raw_sc = rng.normal(0.0, 0.5, size=(2, 3, 8, 512)).astype(np.float32)
    raw_sc[0, 0, 0, 0] = 0.0
    raw_sc[0, 0, 0, 128] = -0.0
    raw_sc[0, 0, 1, 1] = 1e-6
    raw_sc[0, 0, 1, 255] = 1e4
    sc_bf16 = jnp.asarray(raw_sc, dtype=jnp.bfloat16)
    sc_u32 = pack_scales_bf16_to_u32(sc_bf16)
    assert sc_u32.shape == (2, 3, 8, 256)
    assert sc_u32.dtype == jnp.uint32
    sc_roundtrip = unpack_scales_u32_to_bf16(sc_u32)
    assert sc_roundtrip.shape == sc_bf16.shape
    assert sc_roundtrip.dtype == jnp.bfloat16
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(sc_roundtrip, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(sc_bf16, jnp.uint16)),
    )

    # (b) Exact lossless round-trip for integer grid in [-7, 7] with amax = 7 per 32-row group
    q_int = rng.integers(-7, 8, size=(2, 512, 512)).astype(np.float32)
    q_int[:, ::32, :] = 7.0
    packed = quantize_pack_4bit_g32_tpu(q_int)
    assert packed.q4.shape == (2, 2, 32, 512)
    assert packed.scales_u32.shape == (2, 2, 8, 256)
    assert packed.q4.dtype == jnp.uint32
    assert packed.scales_u32.dtype == jnp.uint32

    # Verify exact 4.50 bits/weight storage (zero half-tile padding)
    total_bytes = packed.q4.nbytes + packed.scales_u32.nbytes
    total_weights = 2 * 512 * 512
    bpw = (total_bytes * 8.0) / total_weights
    assert bpw == 4.5, f"Expected exact 4.50 bpw, got {bpw}"

    for e in range(2):
        unpacked = np.asarray(
            unpack_4bit_g32_tpu_ref(packed.q4[e], packed.scales_u32[e]), dtype=np.float32
        )
        np.testing.assert_allclose(unpacked, q_int[e], atol=0.0, rtol=0.0)

    # (c) Verify full signed 4-bit [-8, 7] code range (nibble 0 -> -8, nibble 15 -> +7)
    raw_q4_min = jnp.zeros((1, 32, 256), dtype=jnp.uint32)
    raw_q4_max = jnp.full((1, 32, 256), jnp.uint32(0xFFFFFFFF), dtype=jnp.uint32)
    ones_sc_u32 = pack_scales_bf16_to_u32(jnp.ones((1, 8, 256), dtype=jnp.bfloat16))
    np.testing.assert_allclose(
        np.asarray(unpack_4bit_g32_tpu_ref(raw_q4_min, ones_sc_u32), dtype=np.float32),
        -8.0,
        atol=0.0,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(unpack_4bit_g32_tpu_ref(raw_q4_max, ones_sc_u32), dtype=np.float32),
        7.0,
        atol=0.0,
        rtol=0.0,
    )

    # (d) Realistic Gaussian weight quantization accuracy: G=32 (4.50 bpw) vs G=16 (5.00 bpw)
    w_gauss = rng.normal(0.0, 0.04, size=(2, 1024, 512)).astype(np.float32)
    p32 = quantize_pack_4bit_g32_tpu(w_gauss)
    p16 = quantize_pack_4bit_g16_tpu(w_gauss)
    w_rec32 = np.asarray(unpack_4bit_g32_tpu_ref(p32.q4[0], p32.scales_u32[0]), dtype=np.float32)
    w_rec16 = np.asarray(unpack_4bit_g16_tpu_ref(p16.q4[0], p16.scales[0]), dtype=np.float32)

    cos32 = _cosine_similarity(w_gauss[0], w_rec32)
    cos16 = _cosine_similarity(w_gauss[0], w_rec16)
    rmse32 = float(np.sqrt(np.mean((w_gauss[0] - w_rec32) ** 2)))
    rmse16 = float(np.sqrt(np.mean((w_gauss[0] - w_rec16) ** 2)))
    snr32 = float(10.0 * np.log10(np.mean(w_gauss[0] ** 2) / max(rmse32**2, 1e-12)))
    snr16 = float(10.0 * np.log10(np.mean(w_gauss[0] ** 2) / max(rmse16**2, 1e-12)))
    print(
        f"\n[4-bit Gaussian Quant] G=16 (5.00 bpw): cos={cos16:.6f}, SNR={snr16:.2f} dB, RMSE={rmse16:.5f} | "
        f"G=32 (4.50 bpw): cos={cos32:.6f}, SNR={snr32:.2f} dB, RMSE={rmse32:.5f} (delta={snr32 - snr16:+.2f} dB)"
    )
    assert cos32 > 0.994
    assert snr32 > 19.0


@pytest.mark.parametrize("use_router_weights", [True, False])
@pytest.mark.parametrize("bn", [256, 512])
def test_moe_4bit_down_g32_interpret_parity(use_router_weights, bn):
    """Exact parity under Pallas TPU interpret mode (`detect_races=True`, `OOB=raise`)."""
    rng = np.random.default_rng(100 + int(use_router_weights) * 10 + bn)
    num_experts = 4
    num_slots = 3
    m, k, n = 16, 768, 1024  # 3 * 256 odd K-tiles, 1024 divisible by both bn=256 and bn=512

    packed = quantize_pack_4bit_g32_tpu(rng.normal(0.0, 0.04, size=(num_experts, k, n)))
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(num_slots, m, k)), dtype=jnp.bfloat16)
    expert_ids = jnp.asarray([2, 0, 3], dtype=jnp.int32)
    rw = jnp.asarray(
        rng.uniform(0.05, 0.25, size=(num_slots, m)).astype(np.float32) * ROUTE_SCALE,
        dtype=jnp.float32,
    )

    def _ref(x_, q4_, sc_u32_, eids_, rw_):
        return moe_4bit_down_g32_ref(x_, q4_, sc_u32_, eids_, rw_ if use_router_weights else None)

    def _pallas(x_, q4_, sc_u32_, eids_, rw_):
        return moe_4bit_down_g32_pallas(
            x_, q4_, sc_u32_, eids_, rw_ if use_router_weights else None, bn=bn
        )

    res = check_interpret(
        _pallas,
        _ref,
        (x, packed.q4, packed.scales_u32, expert_ids, rw),
        atol=1e-2,
        rtol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    print(f"\n[MoE4BitDown-G32 rw={use_router_weights} bn={bn}] {res.summary()}")
    assert res.passed, res.summary()


@pytest.mark.parametrize("bn", [256, 512])
def test_moe_4bit_down_g32_v5p_aot_and_roofline(bn):
    """Full Inkling 2 Small EP=4 shape (K=2304, N=4608, 96E, 8 slots, M=16) Mosaic v5p AOT."""
    num_experts = EXPERTS_PER_CHIP
    num_slots = NUM_EXPERTS_PER_TOK
    m = 16
    k = INTERMEDIATE_SIZE
    n = HIDDEN_SIZE
    num_kp = k // K_TILE

    shapes = (
        jax.ShapeDtypeStruct((num_slots, m, k), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_experts, num_kp, 32, n), jnp.uint32),
        jax.ShapeDtypeStruct((num_experts, num_kp, G32_GROUPS_PER_TILE, n // 2), jnp.uint32),
        jax.ShapeDtypeStruct((num_slots,), jnp.int32),
        jax.ShapeDtypeStruct((num_slots, m), jnp.float32),
    )

    def _kernel_rw(x_, q4_, sc_u32_, eids_, rw_):
        return moe_4bit_down_g32_pallas(x_, q4_, sc_u32_, eids_, rw_, bn=bn)

    aot_rw = check_aot(_kernel_rw, shapes, target="v5p")
    print(f"\n[MoE4BitDown-G32 v5p AOT rw=True  bn={bn}] {aot_rw.summary()}")
    assert aot_rw.generated_code_bytes > 0
    assert aot_rw.temp_bytes == 0

    if bn == 256:
        # Also verify router_weights=None compiles with temp_bytes == 0
        def _kernel_norw(x_, q4_, sc_u32_, eids_):
            return moe_4bit_down_g32_pallas(x_, q4_, sc_u32_, eids_, None, bn=bn)

        aot_norw = check_aot(_kernel_norw, shapes[:4], target="v5p")
        print(f"[MoE4BitDown-G32 v5p AOT rw=False bn={bn}] {aot_norw.summary()}")
        assert aot_norw.generated_code_bytes > 0
        assert aot_norw.temp_bytes == 0

        # Active HBM3 bytes across 8 slots: 4.50 bpw vs 5.00 bpw baseline
        act_bytes = num_slots * (m * k * 2 + m * n * 2 + m * 4)
        q4_bytes = num_slots * num_kp * 32 * n * 4
        sc_g32_bytes = num_slots * num_kp * G32_GROUPS_PER_TILE * (n // 2) * 4
        sc_g16_bytes = num_slots * num_kp * 16 * n * 2
        flops = num_slots * 2 * m * k * n

        roof_g32 = roofline_report(flops, q4_bytes + sc_g32_bytes + act_bytes, target="v5p")
        roof_g16 = roofline_report(flops, q4_bytes + sc_g16_bytes + act_bytes, target="v5p")
        speedup = roof_g16.floor_us / roof_g32.floor_us
        print(
            f"[MoE4BitDown roofline 8 slots M=16] 5.0b={roof_g16.floor_us:.2f} us -> "
            f"4.5b={roof_g32.floor_us:.2f} us ({speedup:.3f}x) | {roof_g32.summary()}"
        )
        assert speedup > 1.09


# ---------------------------------------------------------------------------
# 2. Per-Output-Channel Symmetric INT8 Dense Linear
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("m", [1, 7, 16, 32])
@pytest.mark.parametrize(
    "shape_name,k,n,bk,out_dtype",
    [
        ("Q_like", 768, 512, 256, jnp.bfloat16),       # num_kt=3 (odd), bn=256 (num_nt=2)
        ("K_like", 1024, 256, 512, jnp.bfloat16),      # num_kt=2 (bk=512), bn=256 (num_nt=1)
        ("O_like", 768, 512, 256, jnp.bfloat16),       # num_kt=3, bn=256
        ("LM_128_f32", 768, 384, 256, jnp.float32),    # num_kt=3, auto bn=128 (num_nt=3), f32
    ],
)
def test_dense_int8_interpret_parity_and_accuracy(m, shape_name, k, n, bk, out_dtype):
    """Interpret parity (`detect_races=True`, `OOB=raise`) + >0.9999 cosine similarity vs BF16 dense."""
    rng = np.random.default_rng(1000 + m * 31 + k + n)
    w_f32 = rng.normal(0.0, 0.02, size=(k, n)).astype(np.float32)
    # Test zero-column safety (no NaN / div-by-zero)
    w_f32[:, 0] = 0.0
    q_w = quantize_dense_int8(w_f32)
    assert q_w.w_i8.shape == (k, n)
    assert q_w.w_i8.dtype == jnp.int8
    assert q_w.scales.shape == (n,)
    assert q_w.scales.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(q_w.scales)))
    assert np.all(np.asarray(q_w.w_i8[:, 0]) == 0)

    # Verify dequantization accuracy on weights
    w_deq = np.asarray(dequantize_dense_int8(q_w.w_i8, q_w.scales), dtype=np.float32)
    w_cos = _cosine_similarity(w_f32, w_deq)
    assert w_cos > 0.9999, f"INT8 weight cosine too low: {w_cos}"

    x = jnp.asarray(rng.normal(0.0, 0.5, size=(m, k)), dtype=jnp.bfloat16)

    def _ref(x_, wi8_, sc_):
        return dense_int8_linear_ref(x_, wi8_, sc_, out_dtype=out_dtype)

    def _pallas(x_, wi8_, sc_):
        return dense_int8_linear_pallas(x_, wi8_, sc_, bm=16, bk=bk, out_dtype=out_dtype)

    res = check_interpret(
        _pallas,
        _ref,
        (x, q_w.w_i8, q_w.scales),
        atol=1e-2,
        rtol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, f"[{shape_name} M={m}] {res.summary()}"

    # Compare against full-precision BF16 dense matmul (cosine similarity > 0.9999)
    bf16_out = np.asarray(
        jnp.dot(x, jnp.asarray(w_f32, dtype=jnp.bfloat16), preferred_element_type=jnp.float32).astype(
            out_dtype
        ),
        dtype=np.float32,
    )
    int8_out = np.asarray(_ref(x, q_w.w_i8, q_w.scales), dtype=np.float32)
    out_cos = _cosine_similarity(bf16_out, int8_out)
    assert out_cos > 0.9999, f"[{shape_name} M={m}] INT8 vs BF16 output cos={out_cos:.6f}"
    if m == 16:
        print(
            f"\n[DenseINT8 {shape_name:<10s} M={m:2d} K={k} N={n} bk={bk}] "
            f"{res.summary()} | vs BF16 cos={out_cos:.6f}"
        )


def test_maxkernel_entry_points():
    """Verify MaxKernel `computation` and `get_inputs` entry points for both kernels."""
    assert computation is moe_4bit_down_g32_computation
    assert get_inputs is get_moe_4bit_down_g32_inputs

    moe_in = get_moe_4bit_down_g32_inputs(num_slots=2, m=16, k=512, n=512, num_experts=4)
    moe_out = moe_4bit_down_g32_computation(*moe_in)
    assert moe_out.shape == (2, 16, 512)
    assert moe_out.dtype == jnp.bfloat16

    dense_in = get_dense_int8_linear_inputs(m=16, k=512, n=256)
    dense_out = dense_int8_linear_computation(*dense_in)
    assert dense_out.shape == (16, 256)
    assert dense_out.dtype == jnp.bfloat16


@pytest.mark.parametrize(
    "proj_name,k,n,bn,bk,out_dtype",
    [
        ("Q/Gate", HIDDEN_SIZE, Q_HEADS_PER_CHIP * HEAD_DIM, 256, 512, jnp.bfloat16),
        ("K/V", HIDDEN_SIZE, KV_HEADS_PER_CHIP * HEAD_DIM, 256, 512, jnp.bfloat16),
        ("O-proj", Q_HEADS_PER_CHIP * HEAD_DIM, HIDDEN_SIZE, 256, 512, jnp.bfloat16),
        ("LM-50304-bf16", HIDDEN_SIZE, 50304, 128, 512, jnp.bfloat16),
        ("LM-50304-f32", HIDDEN_SIZE, 50304, 128, 512, jnp.float32),
        ("LM-50432-bf16", HIDDEN_SIZE, 50432, 256, 512, jnp.bfloat16),
    ],
)
def test_dense_int8_linear_v5p_aot_and_roofline(proj_name, k, n, bn, bk, out_dtype):
    """Real Mosaic v5p AOT compile (`temp_bytes == 0`) on all Inkling 2 Small TP=4 dense shapes."""
    m = 16
    shapes = (
        jax.ShapeDtypeStruct((m, k), jnp.bfloat16),
        jax.ShapeDtypeStruct((k, n), jnp.int8),
        jax.ShapeDtypeStruct((n,), jnp.float32),
    )

    def _kernel(x_, wi8_, sc_):
        return dense_int8_linear_pallas(
            x_, wi8_, sc_, bm=16, bn=bn, bk=bk, out_dtype=out_dtype
        )

    aot = check_aot(_kernel, shapes, target="v5p")
    print(f"\n[DenseINT8 v5p AOT {proj_name:<13s} ({k}->{n}, bn={bn}, bk={bk})] {aot.summary()}")
    assert aot.generated_code_bytes > 0
    assert aot.temp_bytes == 0

    out_elem_bytes = 2 if out_dtype == jnp.bfloat16 else 4
    act_bytes = m * k * 2 + m * n * out_elem_bytes
    bf16_bytes = k * n * 2 + act_bytes
    int8_bytes = k * n * 1 + n * 4 + act_bytes
    flops = 2 * m * k * n

    roof_bf16 = roofline_report(flops, bf16_bytes, target="v5p")
    roof_int8 = roofline_report(flops, int8_bytes, target="v5p")
    speedup = roof_bf16.floor_us / roof_int8.floor_us
    print(
        f"[DenseINT8 roofline {proj_name:<13s} M=16] BF16={roof_bf16.floor_us:.2f} us -> "
        f"INT8={roof_int8.floor_us:.2f} us ({speedup:.3f}x) | {roof_int8.summary()}"
    )
    assert speedup > 1.80


# ---------------------------------------------------------------------------
# 3. 291K Full-Cluster Capacity & Decode Latency Planner
# ---------------------------------------------------------------------------
def test_v5p4_291k_capacity_and_latency_plan():
    """Verify exact 4x TPU v5p-8 HBM3 savings, 291K session counts, and decode speedup."""
    plan = plan_v5p4_291k_capacity(ctx_len=291_000, swa_ring_pages=32)
    print("\n" + plan.summary())

    # Exact MoE down saving: 2.8477 GiB/chip = 11.39 GiB cluster
    assert abs(plan.down_saved_gib_per_chip - 2.84765625) < 1e-4
    # Exact TP=4 dense saving (W_q/gate/o/k/v/r + TP=4 lm_head + TP=4 embed): > 1.52 GiB/chip
    assert plan.dense_saved_gib_per_chip > 1.52
    assert plan.total_saved_gib_per_chip > 4.35
    assert plan.total_saved_gib_cluster > 17.4

    # Free KV HBM3 jumps from ~22.66 GiB/chip -> >27.0 GiB/chip (>108 GiB cluster)
    assert 22.6 < plan.baseline.free_kv_gib_per_chip < 22.7
    assert plan.compressed.free_kv_gib_per_chip > 27.0

    modes = {km.mode: km for km in plan.kv_modes}
    assert set(modes.keys()) == {"bf16", "int8", "k8v4", "fwht_int4"}
    for km in plan.kv_modes:
        assert km.compressed_sessions > km.baseline_sessions
    assert modes["fwht_int4"].compressed_sessions >= 42

    # Decode latency speedups on v5p
    assert plan.decode_b1.moe_down_speedup > 1.09
    assert plan.decode_b1.dense_attn_speedup > 1.95
    assert plan.decode_b1.lm_head_speedup > 1.95
    assert plan.decode_b16.moe_down_speedup > 1.09
    assert plan.decode_b16.dense_attn_speedup > 1.90
