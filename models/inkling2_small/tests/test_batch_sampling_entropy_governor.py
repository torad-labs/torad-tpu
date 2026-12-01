"""Public sampling and speculative-verification contracts."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from models.inkling2_small.serving import batch_sampling_entropy_governor as sampling
from models.inkling2_small.serving.batch_sampling_entropy_governor import (
    AdaptiveSamplingFilterV3,
    SamplingParamsV3,
    apply_penalties_and_filters_topk,
    parse_request_sampling_params,
)


def test_parse_request_defaults_and_canonical_logit_bias():
    assert parse_request_sampling_params({}) == SamplingParamsV3(top_p=0.95)
    assert parse_request_sampling_params({"temperature": None, "top_p": None},
                                         default_temperature=0.5, default_top_p=0.8) == SamplingParamsV3(0.5, 0.8)
    params = parse_request_sampling_params({
        "temperature": 0.9, "top_p": 0.8, "top_k": 3, "min_p": 0.2,
        "frequency_penalty": -2, "presence_penalty": 2, "repetition_penalty": 0.8,
        "logit_bias": {"0": -1000, 5: 1000, "8": 0.25},
    }, vocab_size=9)
    assert params == SamplingParamsV3(0.9, 0.8, 3, 0.2, -2, 2, 0.8, {0: -100, 5: 100, 8: 0.25})
    assert params.has_custom_modifiers
    assert not SamplingParamsV3(temperature=1, top_p=0.4).has_custom_modifiers


@pytest.mark.parametrize("body", [
    {"temperature": -1}, {"temperature": float("nan")}, {"temperature": float("inf")},
    {"top_p": 0}, {"top_p": 1.1}, {"top_p": None, "top_k": -1}, {"top_k": 1.25},
    {"min_p": -0.1}, {"min_p": 1.1}, {"frequency_penalty": -2.1},
    {"presence_penalty": 2.1}, {"repetition_penalty": 0},
    {"logit_bias": {"-1": 0}}, {"logit_bias": {"12": 0}}, {"logit_bias": {"1.5": 0}},
    {"logit_bias": {"1": float("nan")}}, {"logit_bias": []},
])
def test_invalid_sampling_params_fail_at_request_parse(body):
    with pytest.raises(ValueError):
        parse_request_sampling_params(body, vocab_size=12)


def test_bias_then_sign_aware_repetition_then_per_occurrence_penalties():
    ids = np.array([10, 11, 12])
    logits = np.array([-2.0, -4.0, 1.0])
    params = SamplingParamsV3(
        temperature=2, logit_bias={10: 6, 11: 1, 12: -1},
        repetition_penalty=2, frequency_penalty=0.25, presence_penalty=0.5,
    )
    filtered, p = apply_penalties_and_filters_topk(ids, logits, params, token_counts={10: 2, 11: 1, 999: 9})
    # 10: (-2+6)/2 - (2*.25 + .5) = 1. 11: (-4+1)*2 - (.25+.5) = -6.75.
    # 12: 1-1 = 0, with no count-dependent penalties.
    expected = np.exp(np.array([1.0, 0.0, -6.75]) / 2)
    np.testing.assert_array_equal(filtered, [10, 12, 11])
    np.testing.assert_allclose(p, expected / expected.sum())
    np.testing.assert_array_equal(logits, [-2, -4, 1])


def test_greedy_uses_post_modifier_best_token_even_with_all_filters_enabled():
    params = SamplingParamsV3(
        temperature=1e-5, top_k=1, min_p=1, top_p=0.01,
        logit_bias={5: 4}, frequency_penalty=1, repetition_penalty=2,
    )
    ids, p = apply_penalties_and_filters_topk(
        np.array([9, 5]), np.array([5.0, 3.0]), params, token_counts={9: 2},
    )
    np.testing.assert_array_equal(ids, [5])
    np.testing.assert_array_equal(p, [1])


def test_top_k_then_min_p_then_nucleus_over_renormalized_support():
    ids = np.array([2, 4, 6, 8, 10])
    logits = np.log([10, 5, 3, 2, 1])
    params = SamplingParamsV3(temperature=1, top_k=4, min_p=0.25, top_p=0.8)
    picked, p = apply_penalties_and_filters_topk(ids, logits, params)
    # Min-p keeps [10, 5, 3]. Nucleus 0.8 over their mass is crossed by [10, 5].
    np.testing.assert_array_equal(picked, [2, 4])
    np.testing.assert_allclose(p, [2 / 3, 1 / 3])
    picked, p = apply_penalties_and_filters_topk(ids, logits, SamplingParamsV3(temperature=1, top_k=2))
    np.testing.assert_array_equal(picked, [2, 4])
    np.testing.assert_allclose(p, [2 / 3, 1 / 3])


def test_min_p_preserves_maximum_ties_and_masks_do_not_leak_probability():
    picked, p = apply_penalties_and_filters_topk(
        np.array([4, 1, 9, 12]), np.array([1000., 1000., 999., -np.inf]),
        SamplingParamsV3(temperature=0.0001, min_p=1),
    )
    np.testing.assert_array_equal(picked, [4, 1])
    np.testing.assert_allclose(p, [0.5, 0.5])


@pytest.mark.parametrize("ids,logits", [
    ([], []), ([1, 1], [1, 2]), ([1], [np.nan]), ([1], [np.inf]),
    ([1], [-np.inf]), ([1, 2], [1]), ([-1], [1]), ([1.5], [1]),
])
def test_invalid_candidate_sets_cannot_produce_a_distribution(ids, logits):
    with pytest.raises(ValueError):
        apply_penalties_and_filters_topk(np.array(ids), np.array(logits), SamplingParamsV3())


def test_sample_one_counts_generated_tokens_and_prompt_penalties_are_opt_in():
    ids, logits = np.array([7, 9]), np.array([2.0, 1.0])
    params = SamplingParamsV3(frequency_penalty=1.5)
    no_prompt = AdaptiveSamplingFilterV3(params, prompt_tokens=[7])
    with_prompt = AdaptiveSamplingFilterV3(params, prompt_tokens=[7], include_prompt_in_penalties=True)
    assert [no_prompt.sample_one(ids, logits) for _ in range(3)] == [7, 9, 7]
    assert with_prompt.sample_one(ids, logits) == 9


def test_verifier_updates_counts_after_each_accept_and_before_bonus():
    ids = np.array([[7, 9], [7, 9], [7, 9]])
    logits = np.array([[2.0, 1.0]] * 3)
    tracker = AdaptiveSamplingFilterV3(SamplingParamsV3(frequency_penalty=1.5))
    assert tracker.verify_draft_chain_exact([7, 9], ids, logits, draft_probs=[1.0, 1.0]) == (7, 9, 7)
    # Only emitted tokens, including the bonus, influence the following request.
    assert tracker.sample_one(ids[0], logits[0]) == 9


def test_first_rejection_emits_residual_and_never_counts_rejected_draft_tail():
    ids = np.array([[7, 9], [7, 9], [7, 9], [7, 9]])
    logits = np.array([[2.0, 1.0]] * 4)
    tracker = AdaptiveSamplingFilterV3(SamplingParamsV3(frequency_penalty=1.5))
    assert tracker.verify_draft_chain_exact([7, 7, 7], ids, logits) == (7, 9)
    assert tracker.sample_one(ids[0], logits[0]) == 7
    empty = AdaptiveSamplingFilterV3(SamplingParamsV3())
    assert empty.verify_draft_chain_exact([], ids[:1], logits[:1]) == (7,)


class _RejectionRNG:
    def random(self):
        return 0.99

    def choice(self, ids, *, p):
        self.distribution = dict(zip(ids.tolist(), p.tolist()))
        return ids[int(np.argmax(p))]


def test_residual_subtracts_all_draft_mass_even_when_proposal_has_extra_support():
    rng = _RejectionRNG()
    tracker = AdaptiveSamplingFilterV3(SamplingParamsV3(temperature=1), rng=rng)
    ids = np.array([[7, 9, 11], [7, 9, 11]])
    logits = np.log(np.array([[0.2, 0.5, 0.3], [0.5, 0.4, 0.1]]))
    proposals = [{7: 0.6, 9: 0.3, 11: 0.05, 99: 0.05}]
    assert tracker.verify_draft_chain_exact(
        [7], ids, logits, draft_probs=[0.6], draft_distributions=proposals,
    ) == (11,)
    assert rng.distribution == pytest.approx({7: 0, 9: 4 / 9, 11: 5 / 9})


def test_scalar_stochastic_proposals_are_rejected_instead_of_inventing_a_residual():
    tracker = AdaptiveSamplingFilterV3(SamplingParamsV3())
    ids, logits = np.array([[7, 9], [7, 9]]), np.array([[2.0, 1.0]] * 2)
    with pytest.raises(ValueError, match="full draft distribution"):
        tracker.verify_draft_chain_exact([7], ids, logits, draft_probs=[0.7])
    with pytest.raises(ValueError, match="match"):
        tracker.verify_draft_chain_exact([7], ids, logits, draft_probs=[0.7],
                                         draft_distributions=[{7: 0.6, 9: 0.4}])


def test_modified_target_distribution_survives_stochastic_draft_verification():
    rng = np.random.default_rng(59493)
    ids = np.array([1, 2, 3, 4])
    logits = np.log(np.array([4.0, 3.0, 2.0, 1.0]))
    candidates, rows = np.vstack([ids, ids]), np.vstack([logits, logits])
    params = SamplingParamsV3(
        temperature=1, top_k=3, min_p=0.45, top_p=0.85, logit_bias={3: np.log(2)},
        frequency_penalty=np.log(2), presence_penalty=np.log(2), repetition_penalty=1,
    )
    proposal = {1: 0.4, 2: 0.1, 3: 0.2, 4: 0.3}
    counts = np.zeros(5)
    n = 5000
    for draft in rng.choice(ids, n, p=list(proposal.values())):
        tracker = AdaptiveSamplingFilterV3(params, prompt_tokens=[1], include_prompt_in_penalties=True, rng=rng)
        token = tracker.verify_draft_chain_exact([draft], candidates, rows, draft_distributions=[proposal])[0]
        counts[token] += 1
    # Modified weights: [1, 3, 4, 1]. Top-k keeps [4, 3, 1], min-p keeps [4, 3].
    np.testing.assert_allclose(counts / n, [0, 0, 3 / 7, 4 / 7, 0], atol=0.025, rtol=0)


def test_invalid_later_target_rows_do_not_commit_accepted_counts():
    params = SamplingParamsV3(frequency_penalty=1.5)
    tracker = AdaptiveSamplingFilterV3(params)
    ids = np.array([[7, 9], [7, 9]])
    with pytest.raises(ValueError):
        tracker.verify_draft_chain_exact([7], ids, np.array([[2.0, 1.0], [np.nan, 1.0]]))
    assert tracker.sample_one(ids[0], np.array([2.0, 1.0])) == 7


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "batch_sampling_entropy_governor.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(sampling.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
