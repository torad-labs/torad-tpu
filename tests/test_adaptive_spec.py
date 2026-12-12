"""$0 CPU & Mosaic TPU v5p AOT tests for `v3_adaptive_spec_and_wire.py`.

Covers:
  1. Multi-shard `ici_lowbit_psum_v3` parity (`jax.vmap(..., axis_name="tp")` across 4 TP ranks)
     for `"bf16"`, `"fp8_e4m3"`, `"int8"`, and `"auto"`, including all-zero rows, subnormal rows,
     large dynamic-range outliers, NaN/Inf row isolation, and single-device/unbound-axis fallback
     (`cos > 0.999` vs exact FP32 sum).
  2. Prefix monotonicity & 100% lossless target verification of `compute_dspark_draft_confidences` +
     `build_in_graph_verify_mask` + `apply_trimmed_verify_rejection` across both greedy and Gumbel
     stochastic verification, proving trimmed tail slots never corrupt accepted prefix tokens or the
     replacement/bonus token (including Monte Carlo 0-TVD distribution check).
  3. `StepCostTableV3` & `AdaptiveVerifyControllerV3` budget selection and EMA overhead calibration
     (ignoring `> 4x` stalls), verifying low-confidence tail trimming strictly improves expected
     `tokens/ms` over full `7 * B` verification under high batch cost slopes.
  4. `$0` Mosaic TPU `v5p` AOT compilation (`check_aot(..., target="v5p")`) on device-side
     confidence + verify mask + trimmed rejection + FP8 quant/dequant kernels, plus 4-chip virtual
     `v5p:2x2x1` `shard_map` AOT compilation of `ici_lowbit_psum_v3`.
"""

from __future__ import annotations

import subprocess
import sys
import time
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import topologies
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np
import pytest

from benchmarks.harness import AOTResult, check_aot
from torad_tpu.engine.speculation.verification import (
    AdaptiveVerifyControllerV3,
    DSPARK_NUM_DRAFTS,
    DSPARK_VERIFY_BLOCK,
    FP8_E4M3_DTYPE,
    StepCostTableV3,
    allocate_draft_budget_v3,
    apply_trimmed_verify_rejection,
    build_in_graph_verify_mask,
    choose_draft_budget_v3,
    compute_draft_survival,
    compute_dspark_draft_confidences,
    dequant_sum_fp8_e4m3_v3,
    dequant_sum_int8_v3,
    estimate_ici_wire_savings_v3,
    ici_lowbit_psum_v3,
    is_residual_rejection_v3,
    make_ici_lowbit_psum_fn,
    rowquant_fp8_e4m3_v3,
    rowquant_int8_v3,
    survival_probabilities_np,
    verify_greedy_trimmed_v3,
    verify_gumbel_trimmed_v3,
)
from torad_tpu.models.inkling2_small.config import HIDDEN_SIZE, V5P_NUM_CHIPS, VOCAB_SIZE


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / max(denom, 1e-12))


def _check_aot_with_lock_retry(
    kernel_fn: Callable[..., Any],
    inputs: Sequence[Any],
    *,
    target: str = "v5p",
) -> AOTResult:
    """Run `check_aot` with brief retry if a concurrent pytest holds `/tmp/libtpu_lockfile`."""
    for attempt in range(12):
        try:
            return check_aot(kernel_fn, inputs, target=target)
        except jax.errors.JaxRuntimeError as exc:
            if "libtpu_lockfile" in str(exc) and attempt < 11:
                time.sleep(0.5)
                continue
            raise
    raise RuntimeError("Unreachable")


# ---------------------------------------------------------------------------
# 0. Zero `torch` Dependency Check
# ---------------------------------------------------------------------------
def test_zero_torch_dependency_on_import():
    from pathlib import Path

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.path.insert(0, sys.argv[1]); "
                "import torad_tpu.engine.speculation.verification as m; "
                "assert 'torch' not in sys.modules, 'torch must not be imported!'; "
                "assert hasattr(m, 'ici_lowbit_psum_v3') and hasattr(m, 'AdaptiveVerifyControllerV3')"
            ),
            str(Path(__file__).resolve().parents[1] / "src"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# 1. FP8 E4M3 & INT8 Per-Row ICI All-Reduce Wire (`ici_lowbit_psum_v3`)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["bf16", "fp8_e4m3", "int8", "auto"])
def test_ici_lowbit_psum_v3_4shard_parity_and_outliers(mode: str):
    """4-rank `jax.vmap(..., axis_name='tp')` parity including zero, subnormal, and outlier rows."""
    rng = np.random.default_rng(20261130)
    bsz, q_len, dim = 6, 8, 512  # T = 48 >= min_tokens_for_lowbit=32
    x_f32 = rng.standard_normal((V5P_NUM_CHIPS, bsz, q_len, dim)).astype(np.float32) * 1.5

    # Row (b=0, q=0): all-zero across ALL 4 shards
    x_f32[:, 0, 0, :] = 0.0
    # Row (b=0, q=1): zero on shards 0, 2; normal on shards 1, 3
    x_f32[[0, 2], 0, 1, :] = 0.0
    # Row (b=1, q=0): huge outlier > FP8_E4M3_MAX (448.0) on shard 0, small values on shards 1..3
    x_f32[0, 1, 0, :] = rng.standard_normal(dim).astype(np.float32) * 1200.0
    x_f32[0, 1, 0, 0] = 3500.0
    # Row (b=2, q=0): subnormal / near-underflow float32 values whose 1/scale overflows f32
    x_f32[:, 2, 0, :] = 1.0e-38

    x_shards = jnp.asarray(x_f32, dtype=jnp.bfloat16)
    exact_fp32_sum = np.sum(np.asarray(x_shards, dtype=np.float32), axis=0)

    fn = jax.vmap(
        lambda s: ici_lowbit_psum_v3(s, axis_name="tp", mode=mode, min_tokens_for_lowbit=32),
        axis_name="tp",
    )
    out_shards = fn(x_shards)
    assert out_shards.shape == (V5P_NUM_CHIPS, bsz, q_len, dim)
    assert out_shards.dtype == jnp.bfloat16

    out0 = np.asarray(out_shards[0], dtype=np.float32)
    assert np.all(np.isfinite(out0)), f"Non-finite output in mode={mode}"
    # Every TP rank receives the exact same all-reduced result
    for r in range(1, V5P_NUM_CHIPS):
        np.testing.assert_array_equal(np.asarray(out_shards[r], dtype=np.float32), out0)

    # All-zero row remains exact 0.0
    np.testing.assert_array_equal(out0[0, 0, :], 0.0)

    cos_all = _cosine_similarity(out0, exact_fp32_sum)
    cos_outlier = _cosine_similarity(out0[1, 0], exact_fp32_sum[1, 0])
    print(f"\n[ici_lowbit_psum_v3 mode={mode:8s}] cos_all={cos_all:.6f}, cos_outlier={cos_outlier:.6f}")
    assert cos_all > 0.999, f"mode={mode}: expected cos > 0.999, got {cos_all:.6f}"
    assert cos_outlier > 0.999, f"mode={mode}: expected outlier row cos > 0.999, got {cos_outlier:.6f}"


def test_ici_lowbit_psum_v3_auto_threshold_and_single_device_fallback():
    """Verify `mode='auto'` switches cleanly at `min_tokens_for_lowbit`, and unmapped/1-rank returns `x`."""
    rng = np.random.default_rng(77)
    dim = 256

    # 1. T = 16 < 32 => "auto" must match "bf16" bit-for-bit
    x_small = jnp.asarray(rng.standard_normal((4, 2, 8, dim)), dtype=jnp.bfloat16)
    out_auto_small = jax.vmap(
        lambda s: ici_lowbit_psum_v3(s, axis_name="tp", mode="auto", min_tokens_for_lowbit=32),
        axis_name="tp",
    )(x_small)
    out_bf16_small = jax.vmap(
        lambda s: ici_lowbit_psum_v3(s, axis_name="tp", mode="bf16", min_tokens_for_lowbit=32),
        axis_name="tp",
    )(x_small)
    np.testing.assert_array_equal(
        np.asarray(out_auto_small, dtype=np.float32),
        np.asarray(out_bf16_small, dtype=np.float32),
    )

    # 2. T = 32 >= 32 => "auto" must match "fp8_e4m3" bit-for-bit
    x_large = jnp.asarray(rng.standard_normal((4, 4, 8, dim)), dtype=jnp.bfloat16)
    out_auto_large = jax.vmap(
        lambda s: ici_lowbit_psum_v3(s, axis_name="tp", mode="auto", min_tokens_for_lowbit=32),
        axis_name="tp",
    )(x_large)
    out_fp8_large = jax.vmap(
        lambda s: ici_lowbit_psum_v3(s, axis_name="tp", mode="fp8_e4m3", min_tokens_for_lowbit=32),
        axis_name="tp",
    )(x_large)
    np.testing.assert_array_equal(
        np.asarray(out_auto_large, dtype=np.float32),
        np.asarray(out_fp8_large, dtype=np.float32),
    )

    # 3. Unmapped axis, axis_name=None, and size-1 axis return x_bf16 unchanged
    single = x_large[0]
    for m in ("bf16", "fp8_e4m3", "int8", "auto"):
        fn_bound = make_ici_lowbit_psum_fn(axis_name="tp", mode=m)
        np.testing.assert_array_equal(
            np.asarray(fn_bound(single), dtype=np.float32),
            np.asarray(single, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(ici_lowbit_psum_v3(single, axis_name=None, mode=m), dtype=np.float32),
            np.asarray(single, dtype=np.float32),
        )
        out_vmap1 = jax.vmap(lambda s: ici_lowbit_psum_v3(s, axis_name="tp", mode=m), axis_name="tp")(
            single[None, ...]
        )
        np.testing.assert_array_equal(
            np.asarray(out_vmap1[0], dtype=np.float32),
            np.asarray(single, dtype=np.float32),
        )

    # 4. Verify exact B=24, Q=8 (T=192, D=4608, 96 ops/step) bandwidth accounting (~170 MB -> ~85 MB)
    savings = estimate_ici_wire_savings_v3(24 * 8)
    assert 169.0 <= savings.bf16_mb_per_step <= 171.0
    assert 84.5 <= savings.lowbit_mb_per_step <= 85.5
    assert savings.compression_ratio > 1.998


@pytest.mark.parametrize("mode", ["fp8_e4m3", "int8"])
def test_ici_lowbit_psum_v3_nan_and_inf_row_safety(mode: str):
    """Non-finite rows (`NaN`, `+Inf`, `-Inf`) on one shard are zeroed whole without poisoning sum."""
    rng = np.random.default_rng(909)
    t_rows, dim = 32, 256
    x_np = rng.standard_normal((V5P_NUM_CHIPS, t_rows, dim)).astype(np.float32)
    x_shards_clean = jnp.asarray(x_np, dtype=jnp.bfloat16)

    # Inject NaN, +Inf, and -Inf on shard 0 rows 0, 1, 2
    x_bad_np = np.asarray(x_shards_clean, dtype=np.float32).copy()
    x_bad_np[0, 0, 5] = np.nan
    x_bad_np[0, 1, 13] = np.inf
    x_bad_np[0, 2, 29] = -np.inf
    x_shards_bad = jnp.asarray(x_bad_np, dtype=jnp.bfloat16)

    out = np.asarray(
        jax.vmap(lambda s: ici_lowbit_psum_v3(s, axis_name="tp", mode=mode), axis_name="tp")(x_shards_bad)[0],
        dtype=np.float32,
    )
    assert np.all(np.isfinite(out)), f"mode={mode} leaked non-finite values!"

    # Rows 0..2 equal sum of finite shards 1..3; rows 3..31 match all 4 shards
    ref_1_to_3 = np.sum(np.asarray(x_shards_clean[1:], dtype=np.float32), axis=0)
    ref_all_4 = np.sum(np.asarray(x_shards_clean, dtype=np.float32), axis=0)
    assert _cosine_similarity(out[:3], ref_1_to_3[:3]) > 0.999
    assert _cosine_similarity(out[3:], ref_all_4[3:]) > 0.999


# ---------------------------------------------------------------------------
# 2. Device-Side Confidence, Prefix-Monotonic Mask, & 100% Lossless Verification
# ---------------------------------------------------------------------------
def test_compute_dspark_draft_confidences_unsharded_and_tp_sharded():
    """Verify exact top-1 softmax & top-2 margin confidences across unsharded and 4-shard TP vocab."""
    rng = np.random.default_rng(1234)
    bsz, k_steps, vocab = 4, DSPARK_NUM_DRAFTS, 512
    logits_np = rng.standard_normal((bsz, k_steps, vocab)).astype(np.float32) * 2.5
    temps_np = np.asarray([0.0, 0.7, 1.0, 1.6], dtype=np.float32)

    # Exact NumPy reference
    t_eff = np.where(temps_np <= 1e-5, 1.0, temps_np)[:, None, None]
    scaled = logits_np / t_eff
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    probs = np.exp(scaled) / np.sum(np.exp(scaled), axis=-1, keepdims=True)
    sorted_p = np.sort(probs, axis=-1)
    ref_top1 = sorted_p[..., -1]
    ref_margin = sorted_p[..., -1] - sorted_p[..., -2]

    logits_j = jnp.asarray(logits_np)
    temps_j = jnp.asarray(temps_np)
    got_top1 = np.asarray(compute_dspark_draft_confidences(logits_j, temps=temps_j, metric="top1_prob"))
    got_margin = np.asarray(compute_dspark_draft_confidences(logits_j, temps=temps_j, metric="top2_margin"))
    np.testing.assert_allclose(got_top1, ref_top1, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got_margin, ref_margin, rtol=1e-5, atol=1e-6)

    # 4-shard TP vocab split `(4, B, 7, V // 4)` matches unsharded to float32 precision
    v_loc = vocab // V5P_NUM_CHIPS
    sharded_logits = logits_j.reshape(bsz, k_steps, V5P_NUM_CHIPS, v_loc).transpose(2, 0, 1, 3)
    got_tp_top1 = np.asarray(
        jax.vmap(
            lambda sl: compute_dspark_draft_confidences(sl, temps=temps_j, axis_name="tp", metric="top1_prob"),
            axis_name="tp",
        )(sharded_logits)[0]
    )
    got_tp_margin = np.asarray(
        jax.vmap(
            lambda sl: compute_dspark_draft_confidences(sl, temps=temps_j, axis_name="tp", metric="top2_margin"),
            axis_name="tp",
        )(sharded_logits)[0]
    )
    np.testing.assert_allclose(got_tp_top1, ref_top1, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got_tp_margin, ref_margin, rtol=1e-5, atol=1e-6)

    # Degenerate all -inf row produces 0.0 (zero NaN)
    deg = jnp.full((2, k_steps, 64), -1.0e30, dtype=jnp.float32)
    deg_conf = np.asarray(compute_dspark_draft_confidences(deg))
    assert np.all(deg_conf == 0.0)


def test_build_in_graph_verify_mask_prefix_monotonic_and_anchor_invariant():
    """Slot 0 is always `valid_batch`, and draft slots `1..7` are strictly prefix-monotonic."""
    valid_batch = jnp.asarray([True, True, True, False, True], dtype=jnp.bool_)
    draft_conf = jnp.asarray(
        [
            [0.95, 0.90, 0.80, 0.20, 0.99, 0.99, 0.99],  # drops below 0.5 at j=3 -> keeps 3 drafts
            [0.40, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99],  # drops below 0.5 at j=0 -> keeps 0 drafts
            [0.98, 0.98, 0.98, 0.98, 0.98, 0.98, 0.98],  # capped by max_drafts=5 -> keeps 5 drafts
            [0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99],  # invalid batch -> all 8 slots False!
            [0.95, 0.95, float("nan"), 0.99, 0.99, 0.99, 0.99],  # NaN at j=2 -> stops cleanly at 2 drafts
        ],
        dtype=jnp.float32,
    )
    max_drafts = jnp.asarray([7, 7, 5, 7, 7], dtype=jnp.int32)
    mask = np.asarray(
        build_in_graph_verify_mask(
            valid_batch,
            draft_conf,
            min_survival=0.50,
            max_drafts=max_drafts,
        )
    )
    assert mask.shape == (5, DSPARK_VERIFY_BLOCK)
    assert mask.dtype == np.bool_

    # Anchor slot 0 ALWAYS equals valid_batch
    np.testing.assert_array_equal(mask[:, 0], np.asarray(valid_batch))

    # Every row is prefix-monotonic across all 8 slots (once False, never True again)
    for b in range(mask.shape[0]):
        row_int = mask[b].astype(np.int32)
        assert np.all(np.diff(row_int) <= 0), f"Row {b} is not prefix-monotonic: {mask[b]}"

    np.testing.assert_array_equal(mask[0], [True, True, True, True, False, False, False, False])
    np.testing.assert_array_equal(mask[1], [True, False, False, False, False, False, False, False])
    np.testing.assert_array_equal(mask[2], [True, True, True, True, True, True, False, False])
    np.testing.assert_array_equal(mask[3], [False] * 8)
    np.testing.assert_array_equal(mask[4], [True, True, True, False, False, False, False, False])


def test_greedy_trimmed_verification_100pct_lossless_under_corrupted_tail():
    """Trimmed tail slots (even when filled with garbage logits/IDs from skipped MoE) never corrupt output."""
    rng = np.random.default_rng(42)
    bsz = 16
    valid_batch = jnp.asarray([b < 14 for b in range(bsz)], dtype=jnp.bool_)
    draft_conf = jnp.asarray(rng.uniform(0.35, 0.99, size=(bsz, DSPARK_NUM_DRAFTS)), dtype=jnp.float32)
    max_drafts = jnp.asarray([0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 7, 1, 3, 7, 7], dtype=jnp.int32)

    valid_verify_tok = build_in_graph_verify_mask(
        valid_batch,
        draft_conf,
        min_survival=0.30,
        max_drafts=max_drafts,
    )

    clean_greedy8 = rng.integers(10, 5000, size=(bsz, DSPARK_VERIFY_BLOCK), dtype=np.int32)
    draft7 = clean_greedy8[:, :DSPARK_NUM_DRAFTS].copy()
    # Inject deterministic mismatches at varying positions on half the rows; other rows match all 7!
    for b in range(0, bsz, 2):
        mismatch_j = b % DSPARK_NUM_DRAFTS
        draft7[b, mismatch_j] = clean_greedy8[b, mismatch_j] + 1

    # Corrupt greedy8 at ALL trimmed slots (~valid_verify_tok) to simulate skipped MoE FFN garbage!
    vvt_np = np.asarray(valid_verify_tok)
    corrupted_greedy8 = np.where(vvt_np, clean_greedy8, -999999).astype(np.int32)

    emitted, n_accepts, gated_matches = verify_greedy_trimmed_v3(
        jnp.asarray(corrupted_greedy8),
        jnp.asarray(draft7),
        valid_verify_tok,
    )
    emitted_np = np.asarray(emitted)
    n_acc_np = np.asarray(n_accepts)
    gm_np = np.asarray(gated_matches)

    for b in range(bsz):
        if not bool(valid_batch[b]):
            assert n_acc_np[b] == 1
            assert not np.any(gm_np[b])
            continue
        admitted_drafts = int(vvt_np[b, 1:].sum())  # first trimmed slot is admitted_drafts + 1
        assert 1 <= n_acc_np[b] <= admitted_drafts + 1
        assert not np.any(gm_np[b, admitted_drafts:])
        # CRITICAL LOSSLESSNESS INVARIANT: every emitted token matches exact untrimmed greedy target!
        np.testing.assert_array_equal(
            emitted_np[b, : n_acc_np[b]],
            clean_greedy8[b, : n_acc_np[b]],
        )


def test_gumbel_stochastic_trimmed_verification_corrupted_tail_and_exact_tvd():
    """Prove Gumbel stochastic verification is immune to corrupted tails AND achieves 0-TVD exactness."""
    rng = np.random.default_rng(31415)
    bsz, vocab = 8, 32
    valid_batch = jnp.ones((bsz,), dtype=jnp.bool_)
    max_drafts = jnp.asarray([0, 1, 2, 3, 4, 5, 6, 7], dtype=jnp.int32)
    draft_conf = jnp.full((bsz, DSPARK_NUM_DRAFTS), 0.95, dtype=jnp.float32)
    vvt = build_in_graph_verify_mask(valid_batch, draft_conf, min_survival=0.2, max_drafts=max_drafts)
    vvt_np = np.asarray(vvt)

    clean_target_logits = rng.standard_normal((bsz, DSPARK_VERIFY_BLOCK, vocab)).astype(np.float32) * 1.4
    draft_logits = rng.standard_normal((bsz, DSPARK_NUM_DRAFTS, vocab)).astype(np.float32) * 1.4
    temps = jnp.full((bsz,), 0.85, dtype=jnp.float32)

    # Sample drafts from q = softmax(draft_logits / T)
    d_scaled = draft_logits / 0.85
    d_scaled -= np.max(d_scaled, axis=-1, keepdims=True)
    q_probs_np = np.exp(d_scaled) / np.sum(np.exp(d_scaled), axis=-1, keepdims=True)
    draft_ids_np = np.zeros((bsz, DSPARK_NUM_DRAFTS), dtype=np.int32)
    q_draft_np = np.zeros((bsz, DSPARK_NUM_DRAFTS), dtype=np.float32)
    for b in range(bsz):
        for j in range(DSPARK_NUM_DRAFTS):
            tok = int(rng.choice(vocab, p=q_probs_np[b, j]))
            draft_ids_np[b, j] = tok
            q_draft_np[b, j] = q_probs_np[b, j, tok]

    # Corrupt target_logits with NaN / +Inf / huge garbage on ALL trimmed slots!
    corrupted_target_logits = clean_target_logits.copy()
    for b in range(bsz):
        for s in range(DSPARK_VERIFY_BLOCK):
            if not vvt_np[b, s]:
                corrupted_target_logits[b, s, :] = 1.0e5
                corrupted_target_logits[b, s, 0] = np.nan
                corrupted_target_logits[b, s, 1] = np.inf

    key = jax.random.PRNGKey(98765)
    em_clean, n_clean, _ = verify_gumbel_trimmed_v3(
        jnp.asarray(clean_target_logits),
        jnp.asarray(draft_ids_np),
        jnp.asarray(q_draft_np),
        jnp.asarray(q_probs_np),
        vvt,
        temps=temps,
        rng_key=key,
    )
    em_corr, n_corr, _ = verify_gumbel_trimmed_v3(
        jnp.asarray(corrupted_target_logits),
        jnp.asarray(draft_ids_np),
        jnp.asarray(q_draft_np),
        jnp.asarray(q_probs_np),
        vvt,
        temps=temps,
        rng_key=key,
    )
    np.testing.assert_array_equal(np.asarray(n_corr), np.asarray(n_clean))
    for b in range(bsz):
        k = int(n_clean[b])
        np.testing.assert_array_equal(np.asarray(em_corr[b, :k]), np.asarray(em_clean[b, :k]))

    # Monte Carlo 0-TVD distribution test across max_drafts in {0, 1, 2} with strongly mismatched q vs p!
    # Position-independent target distributions p_0, p_1, p_2 over V=6 allow exact marginal checking
    # at EVERY emitted step!
    v_mc = 6
    n_trials = 24_000
    p_logits_1 = np.array(
        [
            [1.8, -0.5, 0.4, -1.2, 0.9, -0.3],   # pos 0
            [-0.8, 1.5, 0.2, 0.7, -1.1, 0.1],    # pos 1
            [0.3, -0.9, 1.7, -0.4, 0.5, -0.6],   # pos 2
        ]
        + [[0.0] * v_mc] * 5,
        dtype=np.float32,
    )
    # Intentionally skewed drafter q != p so any bug in residual vs direct sampling creates huge TVD!
    q_logits_1 = np.array(
        [
            [-1.0, 2.2, -0.5, 1.1, -0.8, 0.4],
            [2.0, -1.2, 0.8, -0.9, 1.0, -0.5],
            [-0.7, 1.8, -1.1, 1.4, -0.4, 0.9],
        ]
        + [[0.0] * v_mc] * 4,
        dtype=np.float32,
    )
    p_exact = np.exp(p_logits_1) / np.sum(np.exp(p_logits_1), axis=-1, keepdims=True)
    q_exact = np.exp(q_logits_1) / np.sum(np.exp(q_logits_1), axis=-1, keepdims=True)

    for kept_drafts in (0, 1, 2):
        # Sample n_trials drafts from q_exact
        d_ids = np.zeros((n_trials, DSPARK_NUM_DRAFTS), dtype=np.int32)
        d_qprob = np.zeros((n_trials, DSPARK_NUM_DRAFTS), dtype=np.float32)
        for j in range(DSPARK_NUM_DRAFTS):
            picks = rng.choice(v_mc, size=n_trials, p=q_exact[j]).astype(np.int32)
            d_ids[:, j] = picks
            d_qprob[:, j] = q_exact[j, picks]

        vvt_mc = build_in_graph_verify_mask(
            jnp.ones((n_trials,), dtype=jnp.bool_),
            jnp.ones((n_trials, DSPARK_NUM_DRAFTS), dtype=jnp.float32),
            max_drafts=kept_drafts,
        )
        em_mc, n_mc, _ = verify_gumbel_trimmed_v3(
            jnp.broadcast_to(jnp.asarray(p_logits_1)[None, :, :], (n_trials, DSPARK_VERIFY_BLOCK, v_mc)),
            jnp.asarray(d_ids),
            jnp.asarray(d_qprob),
            jnp.broadcast_to(jnp.asarray(q_exact)[None, :, :], (n_trials, DSPARK_NUM_DRAFTS, v_mc)),
            vvt_mc,
            temps=jnp.ones((n_trials,), dtype=jnp.float32),
            rng_key=jax.random.PRNGKey(1000 + kept_drafts),
        )
        em_mc_np = np.asarray(em_mc)
        n_mc_np = np.asarray(n_mc)

        # Position 0 is ALWAYS emitted; verify TVD < 0.015 against p_exact[0]
        counts0 = np.bincount(em_mc_np[:, 0], minlength=v_mc) / float(n_trials)
        tvd0 = 0.5 * float(np.sum(np.abs(counts0 - p_exact[0])))
        assert tvd0 < 0.015, f"kept_drafts={kept_drafts}: pos 0 TVD={tvd0:.4f} >= 0.015"

        # For kept_drafts >= 1, conditioned on n_accepts >= 2 (pos 0 accepted -> independent of pos 1!),
        # emitted[:, 1] (which at kept_drafts=1 is ALWAYS a trimmed-stop bonus token!) must match p_exact[1]!
        if kept_drafts >= 1:
            mask1 = n_mc_np >= 2
            assert int(mask1.sum()) > 2000
            counts1 = np.bincount(em_mc_np[mask1, 1], minlength=v_mc) / float(mask1.sum())
            tvd1 = 0.5 * float(np.sum(np.abs(counts1 - p_exact[1])))
            assert tvd1 < 0.02, f"kept_drafts={kept_drafts}: pos 1 TVD={tvd1:.4f} >= 0.02"


# ---------------------------------------------------------------------------
# 3. Host-Side StepCostTableV3 & AdaptiveVerifyControllerV3
# ---------------------------------------------------------------------------
def test_step_cost_table_and_controller_trim_low_conf_tails_for_higher_tok_per_ms():
    """Under high batch MoE cost slopes, trimming low-confidence tails strictly improves tokens/ms."""
    # High batch slope: B=24 base anchor verify=6.0 ms + 0.14 ms per extra verified draft token
    b_bucket = 24
    verify_samples = [
        (b_bucket, tok, 6.0 + 0.14 * (tok - b_bucket))
        for tok in range(b_bucket, b_bucket * DSPARK_VERIFY_BLOCK + 1, 8)
    ]
    cost_table = StepCostTableV3.from_samples(verify_samples, draft_samples=[(b_bucket, 1.2)])
    ctrl = AdaptiveVerifyControllerV3(cost_table, batch_buckets=(1, 8, 16, 24, 32))

    # Realistic DSpark confidence profile: strong prefix (j=0..1), uncertain tail (j=2..6)
    conf = np.tile(
        np.array([[0.92, 0.85, 0.35, 0.30, 0.25, 0.20, 0.20]], dtype=np.float32),
        (b_bucket, 1),
    )
    plan = ctrl.select_verify_plan(conf, b_bucket=b_bucket, now=10.0)

    assert plan.total_scheduled_drafts == b_bucket * DSPARK_NUM_DRAFTS  # 168
    assert 0 < plan.draft_budget < plan.total_scheduled_drafts
    assert plan.num_trimmed_drafts > 0
    assert plan.expected_tokens_per_ms > plan.full_expected_tokens_per_ms * 1.15
    print(
        f"\n[AdaptiveVerify B=24] budget={plan.draft_budget}/{plan.total_scheduled_drafts}, "
        f"min_survival={plan.min_survival:.4f}, tok/ms: {plan.full_expected_tokens_per_ms:.3f} -> "
        f"{plan.expected_tokens_per_ms:.3f} (+{100.0 * (plan.expected_tokens_per_ms / plan.full_expected_tokens_per_ms - 1.0):.1f}%)"
    )

    # Device-side `build_in_graph_verify_mask` agrees 1:1 with host `plan.valid_verify_tok`
    dev_mask = np.asarray(
        build_in_graph_verify_mask(
            jnp.ones((b_bucket,), dtype=jnp.bool_),
            jnp.asarray(conf),
            min_survival=plan.min_survival,
            max_drafts=jnp.asarray(plan.max_drafts),
        )
    )
    np.testing.assert_array_equal(dev_mask, plan.valid_verify_tok)

    # Also verify default 4-chip TPU v5p roofline table trims uncertain drafts at B=24 and keeps certain drafts
    v5p_ctrl = AdaptiveVerifyControllerV3(StepCostTableV3.default_v5p())
    v5p_plan_low = v5p_ctrl.select_verify_plan(conf, b_bucket=24)
    assert v5p_plan_low.draft_budget < 24 * DSPARK_NUM_DRAFTS
    assert v5p_plan_low.expected_tokens_per_ms > v5p_plan_low.full_expected_tokens_per_ms

    certain_conf = np.full((24, DSPARK_NUM_DRAFTS), 0.99, dtype=np.float32)
    v5p_plan_high = v5p_ctrl.select_verify_plan(certain_conf, b_bucket=24)
    assert v5p_plan_high.draft_budget == 24 * DSPARK_NUM_DRAFTS


def test_adaptive_controller_ema_overhead_calibration_and_stall_rejection():
    """EMA overhead tracks normal drift and ignores >4x compile stalls or <0.25x catch-up gaps."""
    table = StepCostTableV3.from_samples(
        [(8, 8, 5.0), (8, 64, 9.0)],
        draft_samples=[(8, 1.0)],
    )
    ctrl = AdaptiveVerifyControllerV3(table, async_lag=1)
    # Expected step_cost(8, 64) = 1.0 + 9.0 = 10.0 ms
    assert pytest.approx(float(table.step_cost(8, 64))) == 10.0

    # Compile stall (50 ms > 4 * 10 ms) MUST be ignored!
    accepted_stall = ctrl.observe_step_time(50.0, b_bucket=8, active_tokens=64)
    assert not accepted_stall
    assert ctrl.overhead_ms == 0.0

    # Host catch-up gap (1.5 ms < 10 / 4 = 2.5 ms) MUST be ignored!
    accepted_gap = ctrl.observe_step_time(1.5, b_bucket=8, active_tokens=64)
    assert not accepted_gap
    assert ctrl.overhead_ms == 0.0

    # Normal step running +2.0 ms slower (12.0 ms) updates signed EMA overhead toward +2.0 ms
    for _ in range(25):
        assert ctrl.observe_step_time(12.0, b_bucket=8, active_tokens=64)
    assert 1.2 < ctrl.overhead_ms < 2.0

    # Verify async_lag=1 request queue + expand_plan
    rids = ["req-0", "req-1"]
    low_conf = np.full((2, DSPARK_NUM_DRAFTS), 0.15, dtype=np.float32)
    ctrl.record_confidences(rids, low_conf)
    # With async_lag=1, first plan still sees default confidences (1.0) -> keeps all 14 drafts
    plan_step0 = ctrl.plan_for_requests(rids, b_bucket=8)
    assert plan_step0.draft_budget == 14

    # Recording a second batch drains the first -> low_conf takes effect and trims!
    ctrl.record_confidences(rids, low_conf)
    plan_step1 = ctrl.plan_for_requests(rids, b_bucket=8)
    assert plan_step1.draft_budget < 14

    # Expanding into MoE tile padding re-admits up to extra_tokens
    expanded = ctrl.expand_plan(plan_step1, np.vstack([low_conf, np.zeros((6, 7), dtype=np.float32)]), 4)
    assert expanded.draft_budget == min(plan_step1.draft_budget + 4, 14)


# ---------------------------------------------------------------------------
# 4. $0 Mosaic TPU `v5p` AOT Compilation Checks (`check_aot(..., target="v5p")`)
# ---------------------------------------------------------------------------
def test_v5p_aot_compilation_wire_and_adaptive_spec_kernels():
    """Compile FP8 wire quant/dequant, confidence+mask+rejection, and 4-chip shard_map on TPU v5p."""
    bsz, q_len = 24, DSPARK_VERIFY_BLOCK
    t_tok = bsz * q_len  # 192 tokens
    v_loc = VOCAB_SIZE // V5P_NUM_CHIPS  # 50,256 vocab rows/chip

    # 1. FP8 E4M3 rowquant on v5p (T=192, D=4608)
    aot_fp8_q = _check_aot_with_lock_retry(
        rowquant_fp8_e4m3_v3,
        (jax.ShapeDtypeStruct((t_tok, HIDDEN_SIZE), jnp.bfloat16),),
        target="v5p",
    )
    assert aot_fp8_q.generated_code_bytes > 0
    assert aot_fp8_q.temp_bytes == 0

    # 2. FP8 E4M3 cross-shard dequant+sum on v5p ((4, 192, 4608) fp8 + (4, 192, 1) f32)
    aot_fp8_dq = _check_aot_with_lock_retry(
        dequant_sum_fp8_e4m3_v3,
        (
            jax.ShapeDtypeStruct((V5P_NUM_CHIPS, t_tok, HIDDEN_SIZE), FP8_E4M3_DTYPE),
            jax.ShapeDtypeStruct((V5P_NUM_CHIPS, t_tok, 1), jnp.float32),
        ),
        target="v5p",
    )
    assert aot_fp8_dq.generated_code_bytes > 0

    # 3. Device-side DSpark confidence + prefix-monotonic verify mask + trimmed rejection on v5p
    def _device_adaptive_gate_kernel(
        draft_logits_loc: jax.Array,
        temps: jax.Array,
        valid_batch: jax.Array,
        min_survival: jax.Array,
        max_drafts: jax.Array,
        raw_matches: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        conf = compute_dspark_draft_confidences(draft_logits_loc, temps=temps)
        vvt = build_in_graph_verify_mask(
            valid_batch,
            conf,
            min_survival=min_survival,
            max_drafts=max_drafts,
        )
        gated_matches, n_accepts = apply_trimmed_verify_rejection(raw_matches, vvt)
        return conf, vvt, gated_matches, n_accepts

    aot_gate = _check_aot_with_lock_retry(
        _device_adaptive_gate_kernel,
        (
            jax.ShapeDtypeStruct((bsz, DSPARK_NUM_DRAFTS, v_loc), jnp.bfloat16),
            jax.ShapeDtypeStruct((bsz,), jnp.float32),
            jax.ShapeDtypeStruct((bsz,), jnp.bool_),
            jax.ShapeDtypeStruct((), jnp.float32),
            jax.ShapeDtypeStruct((bsz,), jnp.int32),
            jax.ShapeDtypeStruct((bsz, DSPARK_NUM_DRAFTS), jnp.bool_),
        ),
        target="v5p",
    )
    assert aot_gate.generated_code_bytes > 0

    # 4. 4-chip virtual TPU `v5p:2x2x1` `shard_map` AOT of `ici_lowbit_psum_v3` ("auto", "fp8_e4m3", "int8")
    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="v5p:2x2x1",
        chips_per_host_bounds=(2, 2, 1),
        num_slices=1,
    )
    mesh4 = Mesh(np.asarray(topo.devices[:4]), ("tp",))
    for wire_mode, shape_4d in (
        ("auto", (4, 24, 8, HIDDEN_SIZE)),  # T=192 -> FP8 E4M3 all_gather
        ("auto", (4, 2, 8, HIDDEN_SIZE)),   # T=16  -> BF16 psum
        ("int8", (4, 24, 8, HIDDEN_SIZE)),  # T=192 -> INT8 all_gather
    ):
        sharded_fn = jax.shard_map(
            lambda xs: ici_lowbit_psum_v3(xs[0], axis_name="tp", mode=wire_mode),
            mesh=mesh4,
            in_specs=P("tp", None, None, None),
            out_specs=P(),
            check_vma=False,
        )
        with jax.sharding.use_abstract_mesh(mesh4.abstract_mesh):
            comp = (
                jax.jit(sharded_fn)
                .trace(jax.ShapeDtypeStruct(shape_4d, jnp.bfloat16))
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
        mem = comp.memory_analysis()
        assert int(mem.generated_code_size_in_bytes) > 0

    print(
        f"\n[v5p AOT fp8_quant ] {aot_fp8_q.summary()}\n"
        f"[v5p AOT fp8_deqsum] {aot_fp8_dq.summary()}\n"
        f"[v5p AOT spec_gate ] {aot_gate.summary()}"
    )
