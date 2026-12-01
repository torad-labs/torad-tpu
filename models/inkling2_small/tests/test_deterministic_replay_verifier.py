"""CPU replay of speculative decoding and promotion-gate regressions."""

from pathlib import Path
import shutil

import numpy as np
import pytest

from models.inkling2_small.serving import deterministic_replay_verifier as replay
from models.inkling2_small.serving.prompt_lookup_drafter import PLDProposal
from models.inkling2_small.serving.structured_tool_grammar import blend_grammar_pld_dspark_batch


@pytest.fixture
def verifier():
    return replay.LeviathanDistributionVerifierV3()


def test_categorical_tvd_normalizes_counts():
    assert replay.compute_categorical_tvd(
        np.array([3, 1, 0]), np.array([0.5, 0.25, 0.25])
    ) == 0.25


@pytest.mark.parametrize(
    ("p", "draft", "expected_accept"),
    [([0.0, 1.0], 0, 0.0), ([0.0, 1.0], 1, 1.0), ([0.01, 0.59, 0.40], 0, 0.01)],
)
def test_chain_point_mass_preserves_the_target_with_adversarial_drafts(
    verifier, p, draft, expected_accept
):
    p = np.array(p)
    result = verifier.verify_chain_point_mass_exactness(p, [draft], num_trials=8_000, seed=121)
    assert result.passed
    assert result.num_trials == 8_000
    assert result.vocab_size == p.size
    assert result.mean_accepted_tokens == pytest.approx(expected_accept, abs=0.005)
    if expected_accept in (0.0, 1.0):
        assert result.empirical_tvd == 0.0


def test_chain_monte_carlo_budget_shrinks_with_trial_count(verifier):
    p = np.array([0.1, 0.2, 0.3, 0.4])
    for n in (1_000, 4_000):
        result = verifier.verify_chain_point_mass_exactness(p, [0], num_trials=n, seed=1)
        assert result.passed
        assert result.max_tvd_bound == pytest.approx(4.5 * np.sqrt(np.sum(p * (1 - p)) / n))


@pytest.mark.parametrize(
    ("p", "q"),
    [
        ([0.11, 0.21, 0.31, 0.37], [0.36, 0.30, 0.22, 0.12]),  # full vocabulary
        ([0.4, 0.0, 0.6, 0.0], [0.0, 0.75, 0.0, 0.25]),        # disjoint support
        ([0.1, 0.2, 0.7, 0.0], [0.1, 0.2, 0.7, 0.0]),        # zero residual
        ([0.5, 0.0, 0.3, 0.2], [0.0, 0.2, 0.8, 0.0]),        # partial support
    ],
)
def test_stochastic_step_recovers_target_and_overlap_acceptance(verifier, p, q):
    p, q = np.array(p), np.array(q)
    result = verifier.verify_general_leviathan_step_exactness(p, q, num_trials=12_000, seed=83)
    assert result.passed
    assert result.mean_accepted_tokens == pytest.approx(np.minimum(p, q).sum(), abs=0.015)


def test_audit_fails_if_replay_samples_the_wrong_distribution(verifier, monkeypatch):
    def biased_verify(target, draft, rng):
        return np.zeros_like(target[..., 0], dtype=int), np.zeros(len(draft), dtype=int)

    monkeypatch.setattr(replay, "leviathan_point_mass_verify_numpy", biased_verify)
    result = verifier.verify_chain_point_mass_exactness(np.array([0.25, 0.75]), [0], num_trials=3_000)
    assert result.empirical_tvd == 0.75
    assert not result.passed


def test_greedy_verifier_always_emits_the_argmax_across_hits_and_misses():
    jnp = pytest.importorskip("jax.numpy")
    from models.inkling2_small.serving.adaptive_spec import verify_greedy_trimmed_v3

    target_ids = jnp.array([[3, 2, 0], [3, 2, 0], [3, 2, 0]])
    drafts = jnp.array([[0, 2], [3, 1], [3, 2]])
    emitted, lengths, _ = verify_greedy_trimmed_v3(
        target_ids, drafts, jnp.ones(target_ids.shape, dtype=bool)
    )
    np.testing.assert_array_equal(lengths, [1, 2, 3])
    for actual, wanted, length in zip(emitted, target_ids, lengths):
        np.testing.assert_array_equal(actual[:length], wanted[:length])


def test_full_vocab_replay_matches_target_in_serving_gumbel_verifier(verifier):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from models.inkling2_small.serving.adaptive_spec import verify_gumbel_trimmed_v3

    p = np.array([0.08, 0.15, 0.23, 0.54])
    q = np.array([0.39, 0.11, 0.37, 0.13])
    n = 8_000
    draft = np.random.default_rng(85).choice(p.size, size=(n, 1), p=q)
    emitted, lengths, _ = jax.jit(verify_gumbel_trimmed_v3)(
        jnp.broadcast_to(jnp.log(p), (n, 2, p.size)),
        jnp.asarray(draft, dtype=jnp.int32),
        jnp.asarray(q[draft], dtype=jnp.float32),
        jnp.broadcast_to(jnp.asarray(q, dtype=jnp.float32), (n, 1, p.size)),
        jnp.ones((n, 2), dtype=bool),
        temps=jnp.ones(n),
        rng_key=jax.random.PRNGKey(23),
    )
    result = verifier.verify_general_leviathan_step_exactness(p, q, num_trials=n, seed=24)
    assert result.passed
    counts = np.bincount(np.asarray(emitted[:, 0]), minlength=p.size)
    assert replay.compute_categorical_tvd(counts, p) < result.max_tvd_bound
    assert np.mean(np.asarray(lengths) - 1) == pytest.approx(np.minimum(p, q).sum(), abs=0.015)


def test_nucleus_leviathan_preserves_truncated_target_not_raw_softmax(verifier):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from models.inkling2_small.serving.engine import _sample_from_gathered_topk_on_device

    # Exclusive CDF cutoff includes the token crossing top_p=0.8. Target and
    # draft top-p sets differ and gathered candidates are not in vocab order.
    target_raw = np.array([0.26, 0.05, 0.16, 0.45, 0.08])
    draft_raw = np.array([0.23, 0.48, 0.08, 0.06, 0.15])
    p = np.array([0.26, 0.0, 0.16, 0.45, 0.0]) / 0.87
    q = np.array([0.23, 0.48, 0.0, 0.0, 0.15]) / 0.86
    ids = np.random.default_rng(75).permutation(p.size)
    n = 12_000
    sample = jax.jit(_sample_from_gathered_topk_on_device)
    result = verifier.verify_general_leviathan_step_exactness(p, q, num_trials=n, seed=75)
    assert result.passed
    assert result.mean_accepted_tokens == pytest.approx(q[0], abs=0.015)
    for seed, (raw, expected) in enumerate(((target_raw, p), (draft_raw, q))):
        emitted = sample(
            jnp.broadcast_to(jnp.log(raw[ids]), (n, p.size)),
            jnp.broadcast_to(jnp.asarray(ids, dtype=jnp.int32), (n, p.size)),
            jnp.full(n, np.argmax(raw), dtype=jnp.int32),
            jnp.ones(n), jnp.full(n, 0.8), jax.random.PRNGKey(seed),
        )
        counts = np.bincount(np.asarray(emitted), minlength=p.size)
        assert not counts[expected == 0].any()
        assert replay.compute_categorical_tvd(counts, expected) < result.max_tvd_bound


def test_hybrid_replays_grammar_and_pld_overlays_without_changing_the_target(verifier):
    p = np.array([0.50, 0.25, 0.20, 0.05])
    empty = PLDProposal((0, 0, 0), 0, 0)
    grammar = PLDProposal((3, 0, 0), 99, 1)
    pld = PLDProposal((2, 1, 0), 4, 2)
    merged, merged_q, sources = blend_grammar_pld_dspark_batch(
        [grammar, empty], [pld, pld], np.full((2, 3), 2), np.full((2, 3), 0.25),
    )
    np.testing.assert_array_equal(sources, [[2, 1, 0], [1, 1, 0]])
    np.testing.assert_array_equal(merged_q, [[1, 1, 0.25], [1, 1, 0.25]])
    for row, expected_first in zip(merged, (3, 2)):
        assert row[0] == expected_first
        result = verifier.verify_chain_point_mass_exactness(p, row[:2], num_trials=8_000, seed=69)
        assert result.passed
        # The trailing stochastic position is not treated as q=1.0.
        expected_accepted = p[expected_first] * (1 + p[1])
        assert result.mean_accepted_tokens == pytest.approx(expected_accepted, abs=0.02)


@pytest.mark.parametrize(
    ("topology", "branches", "expected_accept"),
    [(0, [[1, 3, 2, 0, 1, 3, 2]], 7.0), (1, [[1, 3, 2, 0], [2, 0, 3]], 3.0)],
)
def test_tree_chooses_the_target_branch_and_emits_a_bonus(
    verifier, topology, branches, expected_accept
):
    pytest.importorskip("jax")
    ids = [1, 3, 2, 0, 1, 3, 2, 0] if topology == 0 else [2, 1, 1, 1, 1, 0, 3, 1]
    result = verifier.verify_tree_leviathan_step_exactness(
        np.eye(4)[ids], branches, topology_id=topology, num_trials=128, seed=2,
    )
    assert result.passed
    assert result.empirical_tvd == 0.0
    assert result.mean_accepted_tokens == expected_accept


@pytest.mark.parametrize("secondary", [2, 0])
def test_tree_retries_residual_for_distinct_or_duplicate_siblings(verifier, secondary):
    pytest.importorskip("jax")
    p = np.array([0.15, 0.25, 0.40, 0.20])
    n = 8_000
    result = verifier.verify_tree_leviathan_step_exactness(
        np.vstack([p, np.tile([0., 0., 0., 1.], (7, 1))]),
        [[0, 1, 1, 1], [secondary, 2, 1]], num_trials=n, seed=190,
    )
    assert result.passed
    # All accepted children have target concentrated on 3, which their children
    # do not propose. Duplicate siblings can accept only once, with mass p[0].
    expected = p[0] + (p[secondary] if secondary != 0 else 0)
    assert result.mean_accepted_tokens == pytest.approx(expected, abs=0.015)


def test_logit_metrics_are_shift_invariant_except_raw_drift():
    ref = np.array([[10_003.0, 10_002.0, 10_001.0, 10_000.0]])
    metrics = replay.compute_logit_kl_and_agreement(ref, ref + 20_000, temperature=0.5, top_k=2)
    assert metrics["mean_kl_nats"] == pytest.approx(0.0, abs=1e-14)
    assert metrics["p99_kl_nats"] == pytest.approx(0.0, abs=1e-14)
    assert metrics["top1_agreement_rate"] == 1.0
    assert metrics["mean_topk_overlap"] == 1.0
    assert metrics["max_topk_logit_margin_diff"] == 0.0
    assert metrics["max_abs_logit_diff"] == 20_000.0


def test_logit_kl_matches_an_analytic_temperature_scaled_example():
    logits = np.array([[1_000, 1_000 + 2 * np.log(3)]])
    metrics = replay.compute_logit_kl_and_agreement(
        logits, np.array([[0, 0]]), temperature=2, top_k=1,
    )
    expected = 0.25 * np.log(0.5) + 0.75 * np.log(1.5)
    assert metrics["mean_kl_nats"] == pytest.approx(expected, abs=1e-13)
    assert metrics["p99_kl_nats"] == pytest.approx(expected, abs=1e-13)
    assert metrics["top1_agreement_rate"] == 0.0
    assert metrics["mean_topk_overlap"] == 0.0


@pytest.mark.parametrize("mode", ["int8", "int4", "hybrid_int4"])
def test_quantized_modes_accept_small_drift_and_reject_corruption(mode):
    ref = np.tile([5, 3, 2, 1, 0, -1], (100, 1))
    auditor = replay.QuantizedKVLogitDriftAuditorV3()
    good = auditor.audit_logits(mode, ref, ref + [0.01, 0, -0.01, 0, 0, 0])
    bad = auditor.audit_logits(mode, ref, -ref)
    assert good.passed
    assert (good.kv_mode, good.num_positions, good.mean_top5_overlap) == (mode, 100, 1.0)
    assert good.top1_agreement_rate == 1.0
    assert not bad.passed
    assert bad.max_abs_logit_diff == 10.0
    assert bad.mean_top5_overlap == pytest.approx(0.8)


def test_tail_kl_can_block_promotion_even_when_mean_and_top1_pass():
    ref = np.tile([4., 3., 2., 1., 0., -0.1] + [-5.] * 16, (100, 1))
    candidate = ref.copy()
    candidate[:3, 6:] = -0.2  # Change aggregate tail mass without moving any top-five margins.
    auditor = replay.QuantizedKVLogitDriftAuditorV3()
    result = auditor.audit_logits("int4", ref, candidate)
    assert result.mean_kl_nats < 0.015
    assert result.p99_kl_nats > 0.06
    assert result.top1_agreement_rate == result.mean_top5_overlap == 1.0
    assert not result.passed
    assert replay.QuantizedKVLogitDriftAuditorV3(max_p99_kl_nats=1).audit_logits(
        "int4", ref, candidate
    ).passed


def test_top1_flip_can_block_promotion_even_at_negligible_kl():
    ref = np.tile([4., 3.999, 2., 1., 0., -1.], (20, 1))
    candidate = ref.copy()
    candidate[0, 1] += 0.002
    result = replay.QuantizedKVLogitDriftAuditorV3().audit_logits("int8", ref, candidate)
    assert result.p99_kl_nats < 1e-6
    assert result.top1_agreement_rate == 0.95
    assert not result.passed


def test_top5_boundary_margin_drift_blocks_promotion_even_with_low_kl():
    ref = np.array([[8., 1., 0., -1., -2., -3.]])
    candidate = ref.copy()
    candidate[0, -1] += 0.5
    result = replay.QuantizedKVLogitDriftAuditorV3().audit_logits("hybrid_int4", ref, candidate)
    assert result.mean_kl_nats < 0.015
    assert result.top1_agreement_rate == result.mean_top5_overlap == 1.0
    assert not result.passed


def test_invalid_inputs_cannot_produce_a_pass(verifier):
    with pytest.raises(ValueError):
        verifier.verify_chain_point_mass_exactness(np.array([1.0, 0.0]), [-1])
    with pytest.raises(ValueError):
        verifier.verify_general_leviathan_step_exactness(np.array([0.4, 0.6]), np.array([0.0, 0.0]))
    with pytest.raises(ValueError):
        replay.compute_logit_kl_and_agreement(np.ones((2, 3)), np.ones((2, 1)))
    with pytest.raises(ValueError):
        replay.compute_logit_kl_and_agreement(np.ones((2, 3)), np.ones((2, 3)), temperature=0.0)


def test_cython_translates_verifier_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(replay.__file__).name
    shutil.copyfile(replay.__file__, source)
    cythonize(
        [Extension("_deterministic_replay_verifier_test", [str(source)])],
        compiler_directives={
            "language_level": "3", "annotation_typing": False,
            "binding": True, "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert source.with_suffix(".c").stat().st_size > 0
    print(f"Translated with Cython {cython.__version__}")
