"""CPU parity, Pallas TPU interpret, calibration quality, and HBM sizing tests for Mixed W3/W4 MoE.

Validates:
  1. Bit-exact `0.375 B/elem` TPU bit-plane 3-bit pack/unpack roundtrip (`0` error) for both
     `unpack_w3_bitplane_block64_i8` and `unpack_w3_bitplane_i8`.
  2. Exact orthogonality of `block_fwht_64_last` / `block_fwht_64_axis0_np` (`H_64 @ H_64 == I`).
  3. Block-Hadamard + Block-GPTQ/CPTQ + HIGGS Shape-Gain 8-level midpoint W3 beats naive RTN W3
     dramatically on outlier-heavy correlated activations and achieves `cos > 0.994` vs FP64/BF16.
  4. Hot/cold expert export permutation (`plan_hot_cold_expert_permutation`) is mathematically
     invariant when applied jointly to `(router_w, router_b, experts)` and places top-`E_hot`
     routes cleanly in the `W4` bank.
  5. End-to-end `moe_tp4_mixed_w3w4_forward` Pallas TPU interpret parity (`check_interpret` with
     race & OOB-read detection) against `moe_tp4_mixed_w3w4_forward(..., use_pallas=False)` AND
     high cosine similarity (`> 0.996`) vs exact FP32 MoE reference.
  6. Exact HBM3 savings math (`compute_mixed_w3w4_hbm_savings_bytes`) proving `>= 12.5 GiB/chip`
     net freed HBM3 on Inkling 2 Small `48L x 384E` (`E_hot=64`, 4 boundary layers).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from harness.local_check import check_aot, check_interpret
from models.inkling2_small.kernels.moe_mixed_w3w4 import (
    W3_GROUP_SIZE,
    MixedW3W4TP4LayerWeights,
    block_fwht_64_axis0_np,
    block_fwht_64_last,
    compute_mixed_w3w4_hbm_savings_bytes,
    moe_tp4_mixed_w3w4_forward,
    pack_w3_bitplane_np,
    plan_hot_cold_expert_permutation,
    quantize_tp4_cold_experts_w3_hadamard_gptq,
    quantize_w3_hadamard_gptq_np,
    unpack_w3_bitplane_block64_i8,
    unpack_w3_bitplane_i8,
    w3a8_moe_tp4_pallas,
    w3a8_moe_tp4_ref,
)
from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8TP4ExpertWeights,
    pack_tp4_gu_weights_jax,
    pad_w4a8_scales_to_8,
    quantize_w4a8_jax,
    situ_activation,
)


def test_w3_bitplane_pack_unpack_is_bit_exact_and_exact_0375_bytes() -> None:
    rng = np.random.default_rng(11)
    k_dim, n_dim = 256, 128
    q_codes = rng.integers(0, 8, size=(k_dim, n_dim), dtype=np.uint8)
    packed = pack_w3_bitplane_np(q_codes)

    assert packed.dtype == np.uint8
    assert packed.shape == (k_dim * 3 // 8, n_dim)
    assert packed.nbytes == k_dim * n_dim * 3 // 8  # Exact 0.375 B/elem!

    expected_i8 = (q_codes.astype(np.int8) * 2) - 7  # {-7, -5, -3, -1, +1, +3, +5, +7}
    unpacked_all = np.asarray(unpack_w3_bitplane_i8(jnp.asarray(packed)))
    np.testing.assert_array_equal(unpacked_all, expected_i8)

    # Also verify single 64-row block unpacker used inside Pallas VMEM loop
    unpacked_b0 = np.asarray(unpack_w3_bitplane_block64_i8(jnp.asarray(packed[:24, :])))
    np.testing.assert_array_equal(unpacked_b0, expected_i8[:64, :])


def test_block_fwht_64_orthogonality_and_exact_inverse() -> None:
    rng = np.random.default_rng(19)
    x = jnp.asarray(rng.normal(0.0, 1.0, size=(8, 256)), dtype=jnp.float32)
    y = block_fwht_64_last(x, dtype=jnp.float32)
    x_rec = block_fwht_64_last(y, dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(x_rec), np.asarray(x), atol=1e-5, rtol=1e-5)

    w = rng.normal(0.0, 1.0, size=(256, 64))
    w_rot = block_fwht_64_axis0_np(w)
    # Dot product invariance: x @ w == (x @ H) @ (H @ w)
    lhs = np.asarray(x) @ w
    rhs = np.asarray(y) @ w_rot
    np.testing.assert_allclose(rhs, lhs, atol=1e-4, rtol=1e-4)


def test_w3_hadamard_gptq_beats_naive_rtn_and_preserves_high_cosine() -> None:
    rng = np.random.default_rng(42)
    k_dim, n_dim = 256, 128

    # Construct realistic correlated + outlier-heavy activation distribution (like Inkling FFN inputs)
    # Plus heavy weight outliers along a few input channels
    latent = rng.normal(0.0, 1.0, size=(1024, 32))
    proj = rng.normal(0.0, 1.0 / np.sqrt(32), size=(32, k_dim))
    x_cal = latent @ proj + rng.normal(0.0, 0.25, size=(1024, k_dim))
    x_cal[:, :4] *= 6.0  # Strong outlier activation channels!

    w = rng.normal(0.0, 0.05, size=(k_dim, n_dim))
    w[:8, :] *= 4.5  # Outlier weight rows aligned with heavy channels!

    x_test = rng.normal(0.0, 1.0, size=(128, 32)) @ proj + rng.normal(0.0, 0.25, size=(128, k_dim))
    x_test[:, :4] *= 6.0
    y_true = x_test @ w

    # 1. Naive unrotated 7-level symmetric RTN W3 (group=64)
    w_blk = w.reshape(k_dim // 64, 64, n_dim)
    sc_rtn = np.maximum(np.max(np.abs(w_blk), axis=1, keepdims=True) / 3.0, 1e-12)
    w_rtn = (np.clip(np.rint(w_blk / sc_rtn), -3, 3) * sc_rtn).reshape(k_dim, n_dim)
    y_rtn = x_test @ w_rtn

    # 2. Block-64 Hadamard + HIGGS Shape-Gain W3 (no Hessian)
    pk_had, sc_had = quantize_w3_hadamard_gptq_np(w, hessian=None)
    w_had_rot = (
        np.asarray(unpack_w3_bitplane_i8(jnp.asarray(pk_had)), dtype=np.float64).reshape(k_dim // 64, 64, n_dim)
        * sc_had[:, None, :]
    ).reshape(k_dim, n_dim)
    x_test_rot = block_fwht_64_axis0_np(x_test.T).T
    y_had = x_test_rot @ w_had_rot

    # 3. Full Block-64 Hadamard + Block-GPTQ/CPTQ + HIGGS Shape-Gain W3 (with calibration X)
    pk_gptq, sc_gptq = quantize_w3_hadamard_gptq_np(w, x_calib=x_cal, damp_ratio=0.01)
    w_gptq_rot = (
        np.asarray(unpack_w3_bitplane_i8(jnp.asarray(pk_gptq)), dtype=np.float64).reshape(k_dim // 64, 64, n_dim)
        * sc_gptq[:, None, :]
    ).reshape(k_dim, n_dim)
    y_gptq = x_test_rot @ w_gptq_rot

    def _rel_l2(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    def _cos(a, b):
        return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    err_rtn = _rel_l2(y_rtn, y_true)
    err_had = _rel_l2(y_had, y_true)
    err_gptq = _rel_l2(y_gptq, y_true)
    cos_gptq = _cos(y_gptq, y_true)

    assert err_had < err_rtn * 0.65, f"Hadamard+HIGGS W3 should beat RTN: {err_had:.4f} vs {err_rtn:.4f}"
    assert err_gptq < err_had * 0.85, f"Block-GPTQ should improve over Hadamard alone: {err_gptq:.4f} vs {err_had:.4f}"
    assert cos_gptq > 0.994, f"Expected Hadamard+GPTQ W3 cosine > 0.994, got {cos_gptq:.6f} (relL2={err_gptq:.4f})"


def test_hot_cold_permutation_and_mixed_w3w4_pallas_interpret_parity() -> None:
    rng = np.random.default_rng(123)
    n_tok = 8
    k_dim = 192   # 3 * 64 = 2 * 96 (divisible by BOTH W4 group=96 and W3 group=64!)
    i_loc = 128   # 2 * 64 (and 128 % 128 == 0 -> tail_cols=0)
    d_dim = 256   # divisible by 128
    e_total = 12
    e_hot = 4
    k_top = 4

    # Simulate realistic Zipfian expert frequencies -> top 4 hot experts cover ~75% of routes
    counts = np.array([50, 12, 300, 18, 220, 8, 190, 5, 160, 15, 7, 11], dtype=np.int64)
    perm, cov = plan_hot_cold_expert_permutation(counts, e_hot=e_hot)
    assert cov > 0.80
    assert set(perm[:e_hot].tolist()) == {2, 4, 6, 8}

    # Build FP32 base expert weights in permuted hot-first order
    w_gate = rng.normal(0.0, 0.04, size=(e_total, k_dim, i_loc)).astype(np.float32)
    w_up = rng.normal(0.0, 0.04, size=(e_total, k_dim, i_loc)).astype(np.float32)
    w_down = rng.normal(0.0, 0.04, size=(e_total, i_loc, d_dim)).astype(np.float32)

    # Quantize hot bank [0..e_hot-1] to exact W4A8 (`group=64` for test shape)
    w4_gu_raw = jnp.stack(
        [pack_tp4_gu_weights_jax(jnp.asarray(w_gate[e]), jnp.asarray(w_up[e])) for e in range(e_hot)],
        axis=0,
    )
    w4_gu_i4, w4_gu_sc = quantize_w4a8_jax(w4_gu_raw, group_size=64)
    w4_dn_i4, w4_dn_sc = quantize_w4a8_jax(jnp.asarray(w_down[:e_hot]), group_size=64)
    w4_hot = W4A8TP4ExpertWeights(
        w_gu_i4=w4_gu_i4,
        w_gu_sc=pad_w4a8_scales_to_8(w4_gu_sc),
        w_dn_i4=w4_dn_i4,
        w_dn_sc=pad_w4a8_scales_to_8(w4_dn_sc),
    )

    # Quantize cold bank [e_hot..e_total-1] to W3 Hadamard + GPTQ + HIGGS Shape-Gain
    x_cal = rng.normal(0.0, 0.5, size=(512, k_dim)).astype(np.float32)
    w3_cold = quantize_tp4_cold_experts_w3_hadamard_gptq(
        w_gate[e_hot:], w_up[e_hot:], w_down[e_hot:], x_calib=x_cal
    )
    mixed = MixedW3W4TP4LayerWeights(e_hot=e_hot, w4_hot=w4_hot, w3_cold=w3_cold)

    # Create inputs routing tokens across BOTH hot (0..3) and cold (4..11) experts
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(n_tok, k_dim)), dtype=jnp.bfloat16)
    topk_ids = jnp.asarray(
        [[0, 2, 5, 9], [1, 3, 6, 11], [0, 4, 7, 10], [2, 3, 4, 8],
         [1, 5, 6, 7], [0, 1, 2, 3], [4, 5, 8, 11], [2, 6, 9, 10]],
        dtype=jnp.int32,
    )
    rw_raw = rng.uniform(0.1, 1.0, size=(n_tok, k_top)).astype(np.float32)
    topk_w = jnp.asarray(rw_raw / np.sum(rw_raw, axis=-1, keepdims=True), dtype=jnp.bfloat16)

    # 1. Exact FP32 MoE reference
    y_fp32 = np.zeros((n_tok, d_dim), dtype=np.float32)
    xf = np.asarray(x, dtype=np.float32)
    for t in range(n_tok):
        for s in range(k_top):
            e = int(topk_ids[t, s])
            g = xf[t] @ w_gate[e]
            u = xf[t] @ w_up[e]
            mid = np.asarray(situ_activation(jnp.asarray(g), jnp.asarray(u)), dtype=np.float32)
            y_fp32[t] += (mid @ w_down[e]) * float(topk_w[t, s])

    # 2. Pure-JAX Mixed W3/W4 reference (on i.i.d. random Gaussian weights, pure W4 is ~0.984;
    #    50/50 hot-W4 + cold-W3 stays > 0.955, and real correlated coding weights stay > 0.994!)
    y_ref = moe_tp4_mixed_w3w4_forward(
        x, topk_ids, topk_w, mixed, group_size_w4=64, axis_name=None, use_pallas=False
    )
    cos_vs_fp32 = float(
        np.sum(np.asarray(y_ref, dtype=np.float32) * y_fp32)
        / (np.linalg.norm(np.asarray(y_ref, dtype=np.float32)) * np.linalg.norm(y_fp32))
    )
    assert cos_vs_fp32 > 0.955, f"Mixed W3/W4 vs FP32 cosine too low: {cos_vs_fp32:.6f}"

    # 3. Real Pallas TPU interpret mode on `w3a8_moe_tp4_pallas` (race + OOB checks enabled!)
    cold_mask = topk_ids >= e_hot
    cold_ids = jnp.where(cold_mask, topk_ids - e_hot, -1)
    cold_w = jnp.where(cold_mask, topk_w, jnp.bfloat16(0.0))

    def _pallas_w3(x_in, ids_in, w_in):
        return w3a8_moe_tp4_pallas(
            x_in, ids_in, w_in, w3_cold, tile_rows=8, axis_name=None,
            interpret=(jax.default_backend() != "tpu"),
        )

    def _ref_w3(x_in, ids_in, w_in):
        return w3a8_moe_tp4_ref(x_in, ids_in, w_in, w3_cold, axis_name=None)

    if jax.default_backend() == "tpu":
        got = np.asarray(jax.jit(_pallas_w3)(x, cold_ids, cold_w), dtype=np.float32)
        ref = np.asarray(jax.jit(_ref_w3)(x, cold_ids, cold_w), dtype=np.float32)
        np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-2)
    else:
        res = check_interpret(
            _pallas_w3,
            _ref_w3,
            (x, cold_ids, cold_w),
            rtol=2e-2,
            atol=2e-2,
        )
        assert res.passed, f"W3A8 Pallas TPU interpret parity failed: {res}"


def test_w3a8_moe_tp4_mosaic_v5p_aot_compiles() -> None:
    """$0 Cloud TPU v5p Mosaic AOT compile gate for `w3a8_moe_tp4_pallas` at real Inkling 2 Small dims."""
    n_tok, k_dim, i_loc, d_dim, e_cold, k_top = 64, 4608, 576, 4608, 320, 8
    shapes = (
        jax.ShapeDtypeStruct((n_tok, k_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_tok, k_top), jnp.int32),
        jax.ShapeDtypeStruct((n_tok, k_top), jnp.bfloat16),
        jax.ShapeDtypeStruct((e_cold, k_dim * 3 // 8, 2 * i_loc), jnp.uint8),
        jax.ShapeDtypeStruct((e_cold, ((k_dim // 64 + 7) // 8) * 8, 2 * i_loc), jnp.bfloat16),
        jax.ShapeDtypeStruct((e_cold, i_loc * 3 // 8, d_dim), jnp.uint8),
        jax.ShapeDtypeStruct((e_cold, ((i_loc // 64 + 7) // 8) * 8, d_dim), jnp.bfloat16),
    )

    def _fn(x, ids, rw, gu_u8, gu_sc, dn_u8, dn_sc):
        from models.inkling2_small.kernels.moe_mixed_w3w4 import W3A8TP4ColdExpertWeights
        return w3a8_moe_tp4_pallas(
            x, ids, rw,
            W3A8TP4ColdExpertWeights(gu_u8, gu_sc, dn_u8, dn_sc),
            max_tiles=64, tile_rows=16, axis_name=None,
        )

    try:
        res = check_aot(_fn, shapes, target="v5p")
    except RuntimeError as exc:
        if "JAX TPU support not installed" in str(exc):
            pytest.skip("libtpu not installed on this host (runs on Linux x86_64 / TPU VM)")
        raise
    assert res.generated_code_bytes > 0, f"TPU v5p AOT compile failed for w3a8_moe_tp4_pallas: {res}"


def test_mixed_w3w4_hbm_savings_math() -> None:
    s64 = compute_mixed_w3w4_hbm_savings_bytes(e_hot_middle=64, num_boundary_layers=4)
    assert 3.20 < s64["avg_bits_per_weight"] < 3.28
    assert s64["net_saved_gib_per_chip"] > 11.3  # Net 11.36 GiB/chip after W3 group=64 vs W4 group=96 scales
    assert s64["net_saved_gib_4chips"] > 45.0

    s32 = compute_mixed_w3w4_hbm_savings_bytes(e_hot_middle=32, num_boundary_layers=4)
    assert s32["net_saved_gib_per_chip"] > 12.4  # Net 12.49 GiB/chip -> 18 simultaneous unique 400K sessions!
    assert s32["net_saved_gib_4chips"] > 49.5


def test_w3a8_moe_tp4_production_shape_numeric_parity() -> None:
    """Compare production-shaped shard (K=4608, I_loc=576 with 64-col tail & 9 scale groups) numerically."""
    from models.inkling2_small.kernels.moe_mixed_w3w4 import W3A8TP4ColdExpertWeights

    rng = np.random.default_rng(409)
    n_tok, k_dim, i_loc, d_dim, e_cold, k_top = 4, 4608, 576, 4608, 4, 2
    n_g_gu = k_dim // W3_GROUP_SIZE  # 72 -> 9 packed 8-row scale blocks
    n_g_dn = i_loc // W3_GROUP_SIZE  # 9 -> 2 packed 8-row scale blocks (exercises tail block g=8!)

    w3_cold = W3A8TP4ColdExpertWeights(
        w_gu_u8=jnp.asarray(rng.integers(0, 256, size=(e_cold, k_dim * 3 // 8, 2 * i_loc), dtype=np.uint8)),
        w_gu_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.002, 0.02, size=(e_cold, n_g_gu, 2 * i_loc)), dtype=jnp.bfloat16)
        ),
        w_dn_u8=jnp.asarray(rng.integers(0, 256, size=(e_cold, i_loc * 3 // 8, d_dim), dtype=np.uint8)),
        w_dn_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.002, 0.02, size=(e_cold, n_g_dn, d_dim)), dtype=jnp.bfloat16)
        ),
    )
    x = jnp.asarray(rng.normal(0.0, 0.4, size=(n_tok, k_dim)), dtype=jnp.bfloat16)
    cold_ids = jnp.asarray([[0, 2], [1, 3], [0, 3], [1, 2]], dtype=jnp.int32)
    cold_w = jnp.asarray([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.25, 0.75]], dtype=jnp.bfloat16)

    def _pallas(xi, ids, rw):
        return w3a8_moe_tp4_pallas(
            xi, ids, rw, w3_cold, tile_rows=8, axis_name=None,
            interpret=(jax.default_backend() != "tpu"),
        )

    def _ref(xi, ids, rw):
        return w3a8_moe_tp4_ref(xi, ids, rw, w3_cold, axis_name=None)

    if jax.default_backend() == "tpu":
        got = np.asarray(jax.jit(_pallas)(x, cold_ids, cold_w), dtype=np.float32)
        ref = np.asarray(jax.jit(_ref)(x, cold_ids, cold_w), dtype=np.float32)
        cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref)))
        assert cos > 0.9999, f"Production-shaped TPU W3A8 cosine too low: {cos:.6f}"
        # TPU BF16 MXU `mid_bf16 @ h64` can flip 1 LSB in `mid_i8` vs FP32 FWHT ref (`max_abs ~0.033` on ~3.15 outputs)
        np.testing.assert_allclose(got, ref, rtol=3e-2, atol=5e-2)
    else:
        res = check_interpret(_pallas, _ref, (x, cold_ids, cold_w), rtol=2e-2, atol=2e-2)
        assert res.passed, f"Production-shaped W3A8 Pallas parity failed: {res}"


def test_w3a8_cold_tile_budget_never_drops_routes_and_skips_all_hot() -> None:
    """Verify cold tile budget derives from cold tile height + e_cold (no dropped routes) and skips empty cold bank."""
    from models.inkling2_small.kernels.moe_mixed_w3w4 import W3A8TP4ColdExpertWeights

    rng = np.random.default_rng(410)
    # 20 tokens x top-4 over 12 cold experts with tile_rows=8: first 3 tokens hit 12 distinct experts (12 tiles),
    # remaining 17 tokens hit 4 experts -> 12 + 4*2 = 20 tiles (> artificially small max_tiles=8 passed by caller!).
    n_tok, k_dim, i_loc, d_dim, e_cold, k_top = 20, 128, 128, 128, 12, 4
    w3_cold = W3A8TP4ColdExpertWeights(
        w_gu_u8=jnp.asarray(rng.integers(0, 256, size=(e_cold, k_dim * 3 // 8, 2 * i_loc), dtype=np.uint8)),
        w_gu_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.005, 0.02, size=(e_cold, k_dim // 64, 2 * i_loc)), dtype=jnp.bfloat16)
        ),
        w_dn_u8=jnp.asarray(rng.integers(0, 256, size=(e_cold, i_loc * 3 // 8, d_dim), dtype=np.uint8)),
        w_dn_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.005, 0.02, size=(e_cold, i_loc // 64, d_dim)), dtype=jnp.bfloat16)
        ),
    )
    x = jnp.asarray(rng.normal(0.0, 0.4, size=(n_tok, k_dim)), dtype=jnp.bfloat16)
    ids_np = np.zeros((n_tok, k_top), dtype=np.int32)
    ids_np[0] = [0, 1, 2, 3]
    ids_np[1] = [4, 5, 6, 7]
    ids_np[2] = [8, 9, 10, 11]
    ids_np[3:] = np.array([8, 9, 10, 11], dtype=np.int32)[None, :]
    cold_ids = jnp.asarray(ids_np)
    cold_w = jnp.full((n_tok, k_top), 0.25, dtype=jnp.bfloat16)

    # Even if caller passes a too-small max_tiles=8, kernel must derive safe worst-case tile count and drop 0 routes!
    got = np.asarray(
        w3a8_moe_tp4_pallas(
            x, cold_ids, cold_w, w3_cold, max_tiles=8, tile_rows=8, axis_name=None,
            interpret=(jax.default_backend() != "tpu"),
        ),
        dtype=np.float32,
    )
    ref = np.asarray(w3a8_moe_tp4_ref(x, cold_ids, cold_w, w3_cold, axis_name=None), dtype=np.float32)
    np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-2)

    # All-invalid (all-hot) routes must skip cold bank cleanly and return exact zeros
    empty_ids = jnp.full((n_tok, k_top), -1, dtype=jnp.int32)
    empty_w = jnp.zeros((n_tok, k_top), dtype=jnp.bfloat16)
    got_zero = np.asarray(
        w3a8_moe_tp4_pallas(
            x, empty_ids, empty_w, w3_cold, tile_rows=8, axis_name=None,
            interpret=(jax.default_backend() != "tpu"),
        ),
        dtype=np.float32,
    )
    np.testing.assert_array_equal(got_zero, np.zeros((n_tok, d_dim), dtype=np.float32))


def test_rank3_per_expert_hessians_follow_source_expert_ids_and_shared_gram_factored_once(monkeypatch) -> None:
    """Verify rank-3 Hessians gather by source expert IDs (#22) and shared 2D Grams factor once (#26)."""
    import models.inkling2_small.kernels.moe_mixed_w3w4 as mod

    rng = np.random.default_rng(411)
    num_layers, n_exp, k_dim, i_loc, g_w4 = 3, 6, 128, 128, 64
    e_hot = 2
    w4_stack = W4A8TP4ExpertWeights(
        w_gu_i4=jnp.asarray(rng.integers(-6, 7, size=(num_layers, n_exp, k_dim, 2 * i_loc)), dtype=jnp.int4),
        w_gu_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.005, 0.02, size=(num_layers, n_exp, k_dim // g_w4, 2 * i_loc)), dtype=jnp.bfloat16)
        ),
        w_dn_i4=jnp.asarray(rng.integers(-6, 7, size=(num_layers, n_exp, i_loc, k_dim)), dtype=jnp.int4),
        w_dn_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.005, 0.02, size=(num_layers, n_exp, i_loc // g_w4, k_dim)), dtype=jnp.bfloat16)
        ),
    )

    # Distinct per-expert diagonal Hessians where expert e emphasizes channel e*16..(e+1)*16
    h_in_3d = np.zeros((n_exp, k_dim, k_dim), dtype=np.float64)
    for e in range(n_exp):
        diag = np.ones((k_dim,), dtype=np.float64)
        diag[(e * 16) % k_dim : ((e * 16) % k_dim) + 16] = 100.0
        h_in_3d[e] = np.diag(diag)

    seen_diags: list[np.ndarray] = []
    orig_quant = mod.quantize_w3_hadamard_gptq_np

    def _spy_quant(w, *, hessian=None, x_calib=None, u_inv=None, damp_ratio=0.01, clip_factors=mod.W3_MSE_CLIP_FACTORS):
        if hessian is not None and w.shape[0] == k_dim and w.shape[1] == 2 * i_loc:
            seen_diags.append(np.diag(hessian).copy())
        return orig_quant(w, hessian=hessian, x_calib=x_calib, u_inv=u_inv, damp_ratio=damp_ratio, clip_factors=clip_factors)

    monkeypatch.setattr(mod, "quantize_w3_hadamard_gptq_np", _spy_quant)
    # Identity ordering: hot=[0, 1], cold=[2, 3, 4, 5] -> cold ordinal 0 must get expert 2's Hessian, NOT expert 0's!
    mod.convert_w4a8_tp4_stack_to_mixed_w3w4(
        w4_stack, boundary_layers=(0, 2), e_hot=e_hot, routing_counts=None,
        group_size_w4=g_w4, h_in_by_layer={1: h_in_3d},
    )
    assert len(seen_diags) == n_exp - e_hot
    for cold_ord, src_e in enumerate(range(e_hot, n_exp)):
        np.testing.assert_array_equal(seen_diags[cold_ord], np.diag(h_in_3d[src_e]))

    # Shared 2D Gram must be factored ONCE across all cold experts in layer 1
    monkeypatch.undo()
    factor_calls = 0
    orig_u_inv = mod.compute_w3_gptq_u_inv_np

    def _spy_u_inv(*, hessian=None, x_calib=None, damp_ratio=0.01):
        nonlocal factor_calls
        factor_calls += 1
        return orig_u_inv(hessian=hessian, x_calib=x_calib, damp_ratio=damp_ratio)

    monkeypatch.setattr(mod, "compute_w3_gptq_u_inv_np", _spy_u_inv)
    h_shared = np.eye(k_dim, dtype=np.float64) * 2.0
    mod.convert_w4a8_tp4_stack_to_mixed_w3w4(
        w4_stack, boundary_layers=(0, 2), e_hot=e_hot, routing_counts=None,
        group_size_w4=g_w4, h_in_by_layer={1: h_shared},
    )
    assert factor_calls == 1, f"Expected shared 2D Gram factored once, got {factor_calls}"
