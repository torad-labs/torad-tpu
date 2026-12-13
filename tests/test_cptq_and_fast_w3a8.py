"""Unit & Pallas-interpret verification for 200K–400K Sequential CPTQ and Fast Dual-TC W3A8 Kernels."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.harness.local_check import check_aot, check_interpret
from torad_tpu.kernels.quantization.calibration import (
    CPTQ_ARCHIVE_SCHEMA_VERSION,
    accumulate_shard_local_mid_grams_jax,
    canonical_mixed_perm_sha256,
    compute_cptq_repair_operator_np,
    compute_native_router_topk_jax,
    evaluate_cold_layer_output_f32_jax,
    load_cptq_calib_archive,
    quantize_layer_mixed_w3w4_cptq_single_chip,
    save_cptq_calib_archive,
)
from torad_tpu.kernels.moe.mixed import (
    W3A8TP4ColdExpertWeights,
    quantize_tp4_cold_experts_w3_hadamard_gptq,
    w3a8_moe_tp4_ref,
)
from torad_tpu.kernels.moe.w4a8 import pack_tp4_gu_weights_jax
from torad_tpu.kernels.moe.bitplane import (
    choose_w3_cold_max_tiles,
    w3a8_moe_tp4_dedup_in_vmem_pallas,
    w3a8_moe_tp4_prefill_pipelined_pallas,
)
from torad_tpu.kernels.moe.placement import (
    IDENTITY_EXPERT_PERMUTATION_SHA256,
    compute_expert_permutation_sha256,
)


def _make_cold_bank(
    seed: int,
    *,
    e_cold: int = 8,
    k_dim: int = 256,
    i_loc: int = 192,  # 128 + 64 -> exercises production tail_cols = 64!
    d_dim: int = 256,
) -> tuple[W3A8TP4ColdExpertWeights, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w_gate = rng.normal(0.0, 0.04, size=(e_cold, k_dim, i_loc)).astype(np.float32)
    w_up = rng.normal(0.0, 0.04, size=(e_cold, k_dim, i_loc)).astype(np.float32)
    w_down = rng.normal(0.0, 0.04, size=(e_cold, i_loc, d_dim)).astype(np.float32)
    w_gu_ref = np.stack(
        [np.asarray(pack_tp4_gu_weights_jax(jnp.asarray(w_gate[e]), jnp.asarray(w_up[e])), dtype=np.float32) for e in range(e_cold)],
        axis=0,
    )
    cold_w = quantize_tp4_cold_experts_w3_hadamard_gptq(w_gate, w_up, w_down)
    return cold_w, w_gu_ref, w_down


def test_cptq_identity_when_zero_drift_and_repairs_upstream_plus_dn_error() -> None:
    rng = np.random.default_rng(7)
    n_tok, k_dim, i_loc, d_dim, e_cold, k_top = 384, 192, 128, 192, 4, 2

    # Correlated outlier activations matching deep-context MoE inputs
    latent = rng.normal(0.0, 1.0, size=(n_tok, 24)).astype(np.float32)
    proj = rng.normal(0.0, 1.0 / np.sqrt(24.0), size=(24, k_dim)).astype(np.float32)
    x_ref = latent @ proj + rng.normal(0.0, 0.25, size=(n_tok, k_dim)).astype(np.float32)
    x_ref[:, :4] *= 5.0

    # Zero-drift check: H_qq == G_qref => C == I identically
    h_exact = (x_ref.T @ x_ref).astype(np.float64) / n_tok
    op_id = compute_cptq_repair_operator_np(h_exact, h_exact)
    np.testing.assert_allclose(op_id.c_repair, np.eye(k_dim, dtype=np.float32), atol=1e-6)
    assert op_id.rel_delta_frob == 0.0

    # Inject structured upstream layer quantization drift into x_q (simulating layers 0..l-1)
    drift_mat = np.eye(k_dim, dtype=np.float32) + rng.normal(0.0, 0.012, size=(k_dim, k_dim)).astype(np.float32)
    x_q = x_ref @ drift_mat + rng.normal(0.0, 0.04, size=(n_tok, k_dim)).astype(np.float32)

    w_gate = rng.normal(0.0, 0.05, size=(e_cold, k_dim, i_loc)).astype(np.float32)
    w_up = rng.normal(0.0, 0.05, size=(e_cold, k_dim, i_loc)).astype(np.float32)
    w_down = rng.normal(0.0, 0.05, size=(e_cold, i_loc, d_dim)).astype(np.float32)
    w_gu_ref = np.stack(
        [np.asarray(pack_tp4_gu_weights_jax(jnp.asarray(w_gate[e]), jnp.asarray(w_up[e])), dtype=np.float32) for e in range(e_cold)],
        axis=0,
    )
    cold_ids = rng.integers(0, e_cold, size=(n_tok, k_top), dtype=np.int32)
    cold_w = np.full((n_tok, k_top), 0.5, dtype=np.float32)

    # 1. Baseline single-pass GPTQ without cross-layer CPTQ repair (`cptq_alpha=0.0`)
    _, delta_no_cptq, diag_no_cptq = quantize_layer_mixed_w3w4_cptq_single_chip(
        jnp.asarray(w_gu_ref),
        jnp.asarray(w_down),
        jnp.asarray(x_q),
        jnp.asarray(x_ref),
        jnp.asarray(cold_ids),
        jnp.asarray(cold_w),
        cptq_alpha=0.0,
    )

    # 2. Full 2-stage CPTQ (`w_gu` CPTQ + shard-local `w_dn` CPTQ, `cptq_alpha=0.85`)
    _, delta_cptq, diag_cptq = quantize_layer_mixed_w3w4_cptq_single_chip(
        jnp.asarray(w_gu_ref),
        jnp.asarray(w_down),
        jnp.asarray(x_q),
        jnp.asarray(x_ref),
        jnp.asarray(cold_ids),
        jnp.asarray(cold_w),
        cptq_alpha=0.85,
    )

    assert diag_cptq["gu_c_rel_delta"] > 0.0
    assert diag_cptq["dn_c_rel_delta"] > 0.0
    assert diag_cptq["layer_cold_out_cosine"] > diag_no_cptq["layer_cold_out_cosine"], (
        f"Expected 2-stage CPTQ cosine > single-pass GPTQ: {diag_cptq} vs {diag_no_cptq}"
    )
    assert float(jnp.linalg.norm(delta_cptq)) < float(jnp.linalg.norm(delta_no_cptq)), (
        f"Expected 2-stage CPTQ L2 error < single-pass GPTQ"
    )


def test_cptq_shard_local_dn_hessians_distinct_per_tp_chip() -> None:
    """Verifies Astra finding #19: each TP chip computes its own disjoint `I_loc` down-projection CPTQ."""
    rng = np.random.default_rng(19)
    n_tok, k_dim, i_loc, d_dim, e_cold = 256, 128, 128, 128, 2
    x = rng.normal(0.0, 0.8, size=(n_tok, k_dim)).astype(np.float32)
    cold_ids = np.tile(np.arange(e_cold, dtype=np.int32)[None, :], (n_tok, 1))
    cold_w = np.full((n_tok, e_cold), 0.5, dtype=np.float32)

    # Chip 0 emphasizes first 16 intermediate channels; Chip 1 emphasizes last 16 channels
    w_gu_c0 = rng.normal(0.0, 0.04, size=(e_cold, k_dim, 2 * i_loc)).astype(np.float32)
    w_gu_c0[:, :, :16] *= 6.0
    w_gu_c1 = rng.normal(0.0, 0.04, size=(e_cold, k_dim, 2 * i_loc)).astype(np.float32)
    w_gu_c1[:, :, i_loc - 16 : i_loc] *= 6.0
    w_dn_c0 = rng.normal(0.0, 0.04, size=(e_cold, i_loc, d_dim)).astype(np.float32)
    w_dn_c1 = rng.normal(0.0, 0.04, size=(e_cold, i_loc, d_dim)).astype(np.float32)

    w3_c0, _, d0 = quantize_layer_mixed_w3w4_cptq_single_chip(
        jnp.asarray(w_gu_c0), jnp.asarray(w_dn_c0), jnp.asarray(x), jnp.asarray(x),
        jnp.asarray(cold_ids), jnp.asarray(cold_w),
    )
    w3_c1, _, d1 = quantize_layer_mixed_w3w4_cptq_single_chip(
        jnp.asarray(w_gu_c1), jnp.asarray(w_dn_c1), jnp.asarray(x), jnp.asarray(x),
        jnp.asarray(cold_ids), jnp.asarray(cold_w),
    )
    assert d0["layer_cold_out_cosine"] > 0.96
    assert d1["layer_cold_out_cosine"] > 0.96
    assert not np.array_equal(np.asarray(w3_c0.w_dn_u8), np.asarray(w3_c1.w_dn_u8))


def test_cptq_archive_roundtrip_and_canonical_perm_sha(tmp_path: Path) -> None:
    rc = np.arange(24, dtype=np.float64).reshape(4, 6)
    h_in = {2: np.eye(64, dtype=np.float32), 3: 2.0 * np.eye(64, dtype=np.float32)}
    g_in = {2: np.eye(64, dtype=np.float32)}
    h_mid = {(2, 0): np.eye(64, dtype=np.float32), (2, 1): 3.0 * np.eye(64, dtype=np.float32)}

    arc = save_cptq_calib_archive(
        tmp_path / "calib.npz",
        routing_counts=rc,
        h_in_by_layer=h_in,
        g_in_by_layer=g_in,
        h_mid_by_layer_chip=h_mid,
        metadata={"depths": [204800, 307200, 401408]},
    )
    loaded = load_cptq_calib_archive(arc)
    assert loaded["schema_version"] == CPTQ_ARCHIVE_SCHEMA_VERSION
    np.testing.assert_allclose(loaded["routing_counts"], rc)
    np.testing.assert_allclose(loaded["h_mid"][(2, 1)], 3.0 * np.eye(64))
    assert loaded["metadata"]["depths"] == [204800, 307200, 401408]

    # Rejects legacy/incompatible archive (Astra #20)
    bad = tmp_path / "bad.npz"
    np.savez(bad, calib_rc=rc)
    with pytest.raises(ValueError, match="Unsupported CPTQ calibration archive"):
        load_cptq_calib_archive(bad)

    # Canonical permutation SHA matches sharded_checkpoint / moe_expert_load_tracker (Astra #31)
    ident = np.broadcast_to(np.arange(6, dtype=np.int32)[None, :], (4, 6))
    assert canonical_mixed_perm_sha256(ident) == IDENTITY_EXPERT_PERMUTATION_SHA256
    non_id = ident.copy()
    non_id[0, 0], non_id[0, 1] = 1, 0
    assert canonical_mixed_perm_sha256(non_id) == compute_expert_permutation_sha256(non_id)


def test_choose_w3_cold_max_tiles_prevents_adversarial_2048_route_drops() -> None:
    """Verifies Astra finding #1: adversarial 2048-token cold distribution requiring 816 tiles never drops."""
    cap = choose_w3_cold_max_tiles(n_tok=2048, k_top=8, e_cold=320, tile_rows=32)
    assert cap >= 816, f"Adversarial 2048-token prefill needs >=816 tiles at bm=32, got {cap}"


def test_w3a8_dedup_in_vmem_pallas_parity_with_tail_cols_64_and_all_hot_skip() -> None:
    """Verifies Dual-TC 4-deep async-DMA `w3a8_moe_tp4_dedup_in_vmem_pallas` with `tail_cols=64` (Astra #24)."""
    cold_w, _, _ = _make_cold_bank(31, e_cold=8, k_dim=256, i_loc=192, d_dim=256)
    rng = np.random.default_rng(32)
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(12, 256)), dtype=jnp.bfloat16)
    # Mix active cold experts [0..7] and masked hot experts (-1)
    ids_np = rng.integers(-3, 8, size=(12, 4), dtype=np.int32)
    ids_np = np.where(ids_np < 0, -1, ids_np)
    w_np = np.where(ids_np >= 0, rng.uniform(0.1, 0.4, size=(12, 4)), 0.0).astype(np.float32)
    ids = jnp.asarray(ids_np)
    rw = jnp.asarray(w_np)

    def _pallas(xi, ii, wi):
        return w3a8_moe_tp4_dedup_in_vmem_pallas(
            xi, ii, wi, cold_w, axis_name=None, interpret=(jax.default_backend() != "tpu")
        )

    def _ref(xi, ii, wi):
        return w3a8_moe_tp4_ref(xi, ii, wi, cold_w, axis_name=None)

    if jax.default_backend() == "tpu":
        np.testing.assert_allclose(
            np.asarray(jax.jit(_pallas)(x, ids, rw), dtype=np.float32),
            np.asarray(jax.jit(_ref)(x, ids, rw), dtype=np.float32),
            rtol=3e-2,
            atol=3e-2,
        )
    else:
        res = check_interpret(_pallas, _ref, (x, ids, rw), rtol=3e-2, atol=3e-2)
        assert res.passed, f"w3a8_moe_tp4_dedup_in_vmem_pallas parity failed: {res}"

    # All-hot skip (zero cold routes) must return exact zeros cleanly
    all_hot_ids = jnp.full((12, 4), -1, dtype=jnp.int32)
    all_hot_w = jnp.zeros((12, 4), dtype=jnp.bfloat16)
    out_zero = np.asarray(_pallas(x, all_hot_ids, all_hot_w), dtype=np.float32)
    np.testing.assert_array_equal(out_zero, np.zeros((12, 256), dtype=np.float32))


def test_w3a8_prefill_pipelined_pallas_parity_with_tail_cols_64_and_all_hot_skip() -> None:
    """Verifies Dual-TC pipelined prefill kernel with `tail_cols=64` and all-hot fast skip (Astra #1, #24, #25)."""
    cold_w, _, _ = _make_cold_bank(41, e_cold=6, k_dim=256, i_loc=192, d_dim=256)
    rng = np.random.default_rng(42)
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(40, 256)), dtype=jnp.bfloat16)
    ids_np = rng.integers(-2, 6, size=(40, 4), dtype=np.int32)
    ids_np = np.where(ids_np < 0, -1, ids_np)
    w_np = np.where(ids_np >= 0, rng.uniform(0.1, 0.4, size=(40, 4)), 0.0).astype(np.float32)
    ids = jnp.asarray(ids_np)
    rw = jnp.asarray(w_np)

    def _pallas(xi, ii, wi):
        return w3a8_moe_tp4_prefill_pipelined_pallas(
            xi, ii, wi, cold_w, tile_rows=16, axis_name=None, interpret=(jax.default_backend() != "tpu")
        )

    def _ref(xi, ii, wi):
        return w3a8_moe_tp4_ref(xi, ii, wi, cold_w, axis_name=None)

    if jax.default_backend() == "tpu":
        np.testing.assert_allclose(
            np.asarray(jax.jit(_pallas)(x, ids, rw), dtype=np.float32),
            np.asarray(jax.jit(_ref)(x, ids, rw), dtype=np.float32),
            rtol=3e-2,
            atol=3e-2,
        )
    else:
        res = check_interpret(_pallas, _ref, (x, ids, rw), rtol=3e-2, atol=3e-2)
        assert res.passed, f"w3a8_moe_tp4_prefill_pipelined_pallas parity failed: {res}"

    # All-hot skip (zero cold routes) must return exact zeros cleanly
    all_hot_ids = jnp.full((40, 4), -1, dtype=jnp.int32)
    all_hot_w = jnp.zeros((40, 4), dtype=jnp.bfloat16)
    out_zero = np.asarray(_pallas(x, all_hot_ids, all_hot_w), dtype=np.float32)
    np.testing.assert_array_equal(out_zero, np.zeros((40, 256), dtype=np.float32))


@pytest.mark.parametrize("n_tok,mode", [(1, "dedup"), (8, "dedup"), (64, "dedup"), (160, "dedup"), (2048, "prefill")])
def test_w3a8_fast_kernels_mosaic_v5p_aot_compile_at_594b_dims(n_tok: int, mode: str) -> None:
    """$0 Cloud TPU v5p Mosaic AOT compile gate for fast W3A8 kernels at exact 594B dims."""
    k_dim, i_loc, d_dim, e_cold, k_top = 4608, 576, 4608, 320, 8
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
        w = W3A8TP4ColdExpertWeights(gu_u8, gu_sc, dn_u8, dn_sc)
        if mode == "dedup":
            return w3a8_moe_tp4_dedup_in_vmem_pallas(x, ids, rw, w, axis_name=None)
        return w3a8_moe_tp4_prefill_pipelined_pallas(x, ids, rw, w, tile_rows=32, axis_name=None)

    try:
        res = check_aot(_fn, shapes, target="v5p")
    except RuntimeError as exc:
        if "JAX TPU support not installed" in str(exc):
            pytest.skip("libtpu not installed on this host (runs on Linux x86_64 / TPU VM)")
        raise
    assert res.generated_code_bytes > 0, f"TPU v5p AOT compile failed for {mode} T={n_tok}: {res}"


def test_cptq_routed_row_gathering_is_exact_and_archive_compatible_with_converter(tmp_path: Path) -> None:
    """Verifies routed-row-only mid-Gram/output exactness AND `h_mid_c<c>_<l>` converter compatibility."""
    from tools.convert_mixed_w3w4_moe import load_calib_archive

    rng = np.random.default_rng(77)
    n_tok, e_cold, k_dim, i_loc, d_dim = 128, 6, 128, 128, 128
    xq = jnp.asarray(rng.normal(0.0, 1.0, size=(n_tok, k_dim)), dtype=jnp.float32)
    xr = jnp.asarray(rng.normal(0.0, 1.0, size=(n_tok, k_dim)), dtype=jnp.float32)
    ids = np.full((n_tok, 2), -1, dtype=np.int32)
    w = np.zeros((n_tok, 2), dtype=np.float32)
    for t in range(0, n_tok, 4):
        ids[t, 0] = t % e_cold
        w[t, 0] = 0.6
        ids[t, 1] = (t + 1) % e_cold
        w[t, 1] = 0.4
    w_gu_ref = jnp.asarray(rng.normal(0.0, 0.2, size=(e_cold, k_dim, 2 * i_loc)), dtype=jnp.float32)
    w_gu_q = w_gu_ref + jnp.asarray(rng.normal(0.0, 0.02, size=(e_cold, k_dim, 2 * i_loc)), dtype=jnp.float32)
    w_dn_q = jnp.asarray(rng.normal(0.0, 0.2, size=(e_cold, i_loc, d_dim)), dtype=jnp.float32)

    max_routed = int(np.max(np.bincount(ids[ids >= 0], minlength=e_cold)))
    assert max_routed < 32
    h_full, g_full, ws_full = accumulate_shard_local_mid_grams_jax(
        xq, xr, jnp.asarray(ids), jnp.asarray(w), w_gu_ref, w_gu_q, max_rows_per_expert=None
    )
    h_cap, g_cap, ws_cap = accumulate_shard_local_mid_grams_jax(
        xq, xr, jnp.asarray(ids), jnp.asarray(w), w_gu_ref, w_gu_q, max_rows_per_expert=32
    )
    np.testing.assert_allclose(np.asarray(h_cap), np.asarray(h_full), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(g_cap), np.asarray(g_full), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(float(ws_cap), float(ws_full), rtol=1e-6, atol=1e-6)

    y_full = evaluate_cold_layer_output_f32_jax(
        xq, jnp.asarray(ids), jnp.asarray(w), w_gu_q, w_dn_q, max_rows_per_expert=None
    )
    y_cap = evaluate_cold_layer_output_f32_jax(
        xq, jnp.asarray(ids), jnp.asarray(w), w_gu_q, w_dn_q, max_rows_per_expert=32
    )
    np.testing.assert_allclose(np.asarray(y_cap), np.asarray(y_full), rtol=1e-5, atol=1e-5)

    arc = tmp_path / "compat_cptq.npz"
    save_cptq_calib_archive(
        arc,
        routing_counts=np.ones((4, 8), dtype=np.float64),
        h_in_by_layer={2: np.eye(64, dtype=np.float32)},
        h_mid_by_layer_chip={(2, 0): np.eye(64, dtype=np.float32) * 1.5, (2, 1): np.eye(64, dtype=np.float32) * 2.5},
        g_mid_by_layer_chip={(2, 0): np.eye(64, dtype=np.float32) * 1.4},
    )
    h_in_c, _, h_mid_c, _ = load_calib_archive(arc)
    assert 2 in h_in_c and 2 in h_mid_c
    assert h_mid_c[2].shape == (2, 64, 64)
    np.testing.assert_allclose(h_mid_c[2][0], np.eye(64) * 1.5, atol=1e-6)
    np.testing.assert_allclose(h_mid_c[2][1], np.eye(64) * 2.5, atol=1e-6)


@pytest.mark.parametrize("module", ["bitplane", "odd4", "w3_layout", "new_operator"])
def test_benchmark_cache_tracks_uncommitted_runtime_code(tmp_path: Path, module: str) -> None:
    from benchmarks.bench_real_world_k8v4_w3w4_tpu import compute_run_cache_fingerprint

    def key():
        return compute_run_cache_fingerprint(
            ckpt_uri="local", ckpt_manifest_bytes=b"{}", expert_permutation_sha256="identity",
            config={}, parity_prompts={}, needle_prompts={}, coding_prompts={}, repo_root=tmp_path,
        )

    operator = tmp_path / "src" / "torad_tpu" / "kernels" / "moe" / f"{module}.py"
    operator.parent.mkdir(parents=True)
    operator.write_text("limit = 8\n")
    original = key()
    operator.write_text("limit = 16\n")
    assert key() != original
    operator.write_text("limit = 8\n")
    assert key() == original


def test_native_int8_router_and_needle_final_answer_stripping() -> None:
    """Verifies INT8 router parity and that needle scoring ignores thinking scratchpads."""
    from benchmarks.bench_real_world_k8v4_w3w4_tpu import score_needle_bindings

    rng = np.random.default_rng(91)
    x = jnp.asarray(rng.normal(0.0, 1.0, size=(8, 128)), dtype=jnp.bfloat16)
    rw_f = rng.normal(0.0, 0.5, size=(128, 32)).astype(np.float32)
    rw_sc = np.max(np.abs(rw_f), axis=0) / 127.0
    rw_i8 = jnp.asarray(np.clip(np.rint(rw_f / np.maximum(rw_sc[None, :], 1e-12)), -127, 127), dtype=jnp.int8)
    rb = jnp.asarray(rng.normal(0.0, 0.05, size=(32,)), dtype=jnp.bfloat16)
    ids, w = compute_native_router_topk_jax(x, rw_i8, rb, jnp.asarray(rw_sc, dtype=jnp.bfloat16), route_scale=2.5, k_top=4)
    assert ids.shape == (8, 4) and w.shape == (8, 4)
    np.testing.assert_allclose(np.asarray(jnp.sum(w, axis=1)), np.full((8,), 2.5), rtol=1e-4, atol=1e-4)

    kv = [("ALPHA_UUID", "torad-uuid-1234-abcd"), ("BETA_BUILD_SHA", "build-sha-1234-ef99")]
    only_thoughts = "<|content_thinking|>ALPHA_UUID = torad-uuid-1234-abcd\nBETA_BUILD_SHA = build-sha-1234-ef99"
    assert score_needle_bindings(only_thoughts, kv) == {"ALPHA_UUID": False, "BETA_BUILD_SHA": False}
    with_answer = (
        "<|content_thinking|>BETA_BUILD_SHA = build-sha-1234-ef99\n"
        "<|content_text|>ALPHA_UUID = torad-uuid-1234-abcd\n"
        "<|content_model_end_sampling|>"
    )
    assert score_needle_bindings(with_answer, kv) == {"ALPHA_UUID": True, "BETA_BUILD_SHA": False}


def test_w3a8_fast_kernels_stacked_4d_traced_layer_uneven_routes_and_tp4_psum() -> None:
    """Tests stacked 4D weights (traced nonzero layer_idx), uneven/cancelling routes, and 4-chip TP4 psum."""
    from jax.sharding import Mesh, PartitionSpec as P

    layers = [_make_cold_bank(100 + l, e_cold=6, k_dim=256, i_loc=192, d_dim=256)[0] for l in range(3)]
    stacked = W3A8TP4ColdExpertWeights(
        w_gu_u8=jnp.stack([w.w_gu_u8 for w in layers], axis=0),
        w_gu_sc=jnp.stack([w.w_gu_sc for w in layers], axis=0),
        w_dn_u8=jnp.stack([w.w_dn_u8 for w in layers], axis=0),
        w_dn_sc=jnp.stack([w.w_dn_sc for w in layers], axis=0),
    )
    rng = np.random.default_rng(109)
    # Uneven routes: expert 0 gets 15 tokens (>bm=8 -> 2 subtiles), expert 5 gets 1 token, others 0!
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(16, 256)), dtype=jnp.bfloat16)
    ids_np = np.full((16, 4), -1, dtype=np.int32)
    ids_np[:14, 0] = 0
    ids_np[0, 1] = 5
    ids_np[15, 2] = 0
    w_np = np.where(ids_np >= 0, rng.uniform(0.2, 0.5, size=(16, 4)), 0.0).astype(np.float32)
    ids = jnp.asarray(ids_np)
    rw = jnp.asarray(w_np)
    is_interp = jax.default_backend() != "tpu"

    def _run_dedup(xi, ii, wi, li):
        return w3a8_moe_tp4_dedup_in_vmem_pallas(
            xi, ii, wi, stacked, layer_idx=li, axis_name=None, interpret=is_interp
        )

    def _run_prefill(xi, ii, wi, li):
        return w3a8_moe_tp4_prefill_pipelined_pallas(
            xi, ii, wi, stacked, layer_idx=li, tile_rows=8, axis_name=None, interpret=is_interp
        )

    def _run_ref(xi, ii, wi, li):
        return w3a8_moe_tp4_ref(xi, ii, wi, stacked, layer_idx=li, axis_name=None)

    li_traced = jnp.int32(2)
    ref_out = np.asarray(_run_ref(x, ids, rw, li_traced), dtype=np.float32)
    dedup_out = np.asarray(_run_dedup(x, ids, rw, li_traced), dtype=np.float32)
    prefill_out = np.asarray(_run_prefill(x, ids, rw, li_traced), dtype=np.float32)
    np.testing.assert_allclose(dedup_out, ref_out, rtol=3e-2, atol=3e-2)
    np.testing.assert_allclose(prefill_out, ref_out, rtol=3e-2, atol=3e-2)

    # Gate A check 1: TWO distinct runtime `layer_idx` values (0 and 2) through ONE compiled executable!
    dedup_jit = jax.jit(_run_dedup)
    prefill_jit = jax.jit(_run_prefill)
    for li_val in (0, 2):
        li_j = jnp.int32(li_val)
        ref_l = np.asarray(_run_ref(x, ids, rw, li_j), dtype=np.float32)
        np.testing.assert_allclose(np.asarray(dedup_jit(x, ids, rw, li_j), dtype=np.float32), ref_l, rtol=3e-2, atol=3e-2)
        np.testing.assert_allclose(np.asarray(prefill_jit(x, ids, rw, li_j), dtype=np.float32), ref_l, rtol=3e-2, atol=3e-2)

    # Gate A check 2: Cancellation-sensitive positive routes (expert 1 ~= -expert 0 on w_dn)!
    c_e0_gu, c_e0_dn = _make_cold_bank(501, e_cold=1, k_dim=256, i_loc=192, d_dim=256)[1:]
    cancel_w = quantize_tp4_cold_experts_w3_hadamard_gptq(
        np.concatenate([c_e0_gu[:, :, :192], c_e0_gu[:, :, :192]], axis=0),
        np.concatenate([c_e0_gu[:, :, 192:], c_e0_gu[:, :, 192:]], axis=0),
        np.concatenate([c_e0_dn, -0.95 * c_e0_dn], axis=0),
    )
    cancel_ids = jnp.broadcast_to(jnp.asarray([[0, 1]], dtype=jnp.int32), (16, 2))
    cancel_rw = jnp.full((16, 2), 0.5, dtype=jnp.float32)
    cancel_ref = np.asarray(w3a8_moe_tp4_ref(x, cancel_ids, cancel_rw, cancel_w, axis_name=None), dtype=np.float32)
    cancel_dedup = np.asarray(
        w3a8_moe_tp4_dedup_in_vmem_pallas(x, cancel_ids, cancel_rw, cancel_w, axis_name=None, interpret=is_interp),
        dtype=np.float32,
    )
    cancel_pref = np.asarray(
        w3a8_moe_tp4_prefill_pipelined_pallas(x, cancel_ids, cancel_rw, cancel_w, tile_rows=8, axis_name=None, interpret=is_interp),
        dtype=np.float32,
    )
    np.testing.assert_allclose(cancel_dedup, cancel_ref, rtol=5e-2, atol=3e-2)
    np.testing.assert_allclose(cancel_pref, cancel_ref, rtol=5e-2, atol=3e-2)

    # Gate A check 3: 4-device TP4 `shard_map` with 4 DISTINCT shards (BOTH dedup AND prefill)!
    devs = jax.devices()
    if len(devs) >= 4:
        mesh = Mesh(np.array(devs[:4]), ("tp",))
        per_chip_stacked = []
        ref_sum = np.zeros_like(ref_out)
        for c in range(4):
            c_layers = [_make_cold_bank(200 + c * 10 + l, e_cold=6, k_dim=256, i_loc=192, d_dim=256)[0] for l in range(3)]
            c_st = W3A8TP4ColdExpertWeights(
                w_gu_u8=jnp.stack([w.w_gu_u8 for w in c_layers], axis=0),
                w_gu_sc=jnp.stack([w.w_gu_sc for w in c_layers], axis=0),
                w_dn_u8=jnp.stack([w.w_dn_u8 for w in c_layers], axis=0),
                w_dn_sc=jnp.stack([w.w_dn_sc for w in c_layers], axis=0),
            )
            per_chip_stacked.append(c_st)
            ref_sum += np.asarray(w3a8_moe_tp4_ref(x, ids, rw, c_st, layer_idx=jnp.int32(2), axis_name=None), dtype=np.float32)

        sh_stacked = W3A8TP4ColdExpertWeights(
            w_gu_u8=jnp.stack([s.w_gu_u8 for s in per_chip_stacked], axis=0),
            w_gu_sc=jnp.stack([s.w_gu_sc for s in per_chip_stacked], axis=0),
            w_dn_u8=jnp.stack([s.w_dn_u8 for s in per_chip_stacked], axis=0),
            w_dn_sc=jnp.stack([s.w_dn_sc for s in per_chip_stacked], axis=0),
        )

        def _tp4_dedup(xi, ii, wi, sw):
            sw_loc = jax.tree.map(lambda a: a[0], sw)
            return w3a8_moe_tp4_dedup_in_vmem_pallas(
                xi, ii, wi, sw_loc, layer_idx=jnp.int32(2), axis_name="tp", interpret=is_interp
            )

        def _tp4_prefill(xi, ii, wi, sw):
            sw_loc = jax.tree.map(lambda a: a[0], sw)
            return w3a8_moe_tp4_prefill_pipelined_pallas(
                xi, ii, wi, sw_loc, layer_idx=jnp.int32(2), tile_rows=8, axis_name="tp", interpret=is_interp
            )

        tp4_dedup_out = jax.shard_map(
            _tp4_dedup, mesh=mesh, in_specs=(P(), P(), P(), P("tp")), out_specs=P(), check_vma=False
        )(x, ids, rw, sh_stacked)
        tp4_pref_out = jax.shard_map(
            _tp4_prefill, mesh=mesh, in_specs=(P(), P(), P(), P("tp")), out_specs=P(), check_vma=False
        )(x, ids, rw, sh_stacked)
        np.testing.assert_allclose(np.asarray(tp4_dedup_out, dtype=np.float32), ref_sum, rtol=4e-2, atol=4e-2)
        np.testing.assert_allclose(np.asarray(tp4_pref_out, dtype=np.float32), ref_sum, rtol=4e-2, atol=4e-2)
