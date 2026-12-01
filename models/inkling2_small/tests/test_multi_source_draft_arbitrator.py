from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import multi_source_draft_arbitrator as arb


def _pick(slot, source, n, confidence=0.75):
    return arb.SlotDraftCandidate(slot, source, tuple(range(100, 100 + n)), confidence)


def _expected(p, depth):
    return sum(p ** i for i in range(1, depth + 1))


def test_cpu_verify_chooses_best_sources_and_sums_only_surviving_prefixes():
    planner = arb.MultiSourceDraftArbitratorV3()
    proposals = [
        _pick(2, "local_pld", 2), _pick(2, "schema_jump", 1, 0.95),
        _pick(3, "repo_span", 4, 0.99),
    ]
    plan = planner.arbitrate_step((2, 3, 6), proposals, dspark_available=False)
    assert plan.batch_mode == "cpu_token_verify"
    assert plan.verify_depth == 4
    assert plan.slot_sources == {2: "local_pld", 3: "repo_span", 6: "plain"}
    assert plan.slot_cpu_draft_tokens == {2: (100, 101), 3: (100, 101, 102, 103)}
    want = (3 + _expected((0.68 + 0.75) / 2, 2) + _expected((0.62 + 0.99) / 2, 4)) / 13.5
    assert plan.expected_batch_tokens_per_ms == pytest.approx(want)
    assert plan.estimated_step_ms == 13.5
    assert plan.reason
    with pytest.raises(FrozenInstanceError):
        plan.verify_depth = 0
    with pytest.raises(FrozenInstanceError):
        proposals[0].slot_id = -1


def test_cpu_verify_does_not_choose_a_wider_shape_for_unused_candidates():
    plan = arb.MultiSourceDraftArbitratorV3().arbitrate_step(
        (0,), [_pick(0, "schema_jump", 1, 1), _pick(0, "repo_span", 7, 0.01)], dspark_available=False,
    )
    assert plan.batch_mode == "cpu_token_verify"
    assert plan.verify_depth == 1
    assert plan.slot_sources == {0: "schema_jump"}


def test_tie_priority_and_same_source_order_are_deterministic():
    planner = arb.MultiSourceDraftArbitratorV3()
    proposals = [
        arb.SlotDraftCandidate(1, "schema_jump", (102,), 0.65),
        _pick(1, "schema_jump", 1, 0.65), _pick(1, "tool_grammar", 1, 0.68),
        _pick(1, "local_pld", 1, 0.92), _pick(1, "repo_span", 1, 0.98),
        _pick(2, "tool_grammar", 1, 0.68), _pick(2, "local_pld", 1, 0.92),
        _pick(2, "repo_span", 1, 0.98), _pick(3, "repo_span", 1, 0.98), _pick(3, "local_pld", 1, 0.92),
    ]
    first = planner.arbitrate_step((1, 2, 3), proposals, dspark_available=False)
    second = planner.arbitrate_step((1, 2, 3), tuple(reversed(proposals)), dspark_available=False)
    assert first == second
    assert first.slot_sources == {1: "schema_jump", 2: "tool_grammar", 3: "local_pld"}
    assert first.slot_cpu_draft_tokens[1] == (100,)


def test_hybrid_pays_one_batch_cost_and_keeps_only_cpu_proposals_that_beat_neural():
    planner = arb.MultiSourceDraftArbitratorV3()
    plan = planner.arbitrate_step(
        (0, 1, 2, 3),
        [_pick(0, "tool_grammar", 7, 1), _pick(1, "repo_span", 1, 0.05)],
    )
    assert plan.batch_mode == "dspark_hybrid"
    assert plan.verify_depth == 7
    assert plan.slot_sources == {0: "tool_grammar", 1: "dspark_neural", 2: "dspark_neural", 3: "dspark_neural"}
    assert plan.slot_cpu_draft_tokens == {0: tuple(range(100, 107))}
    assert plan.estimated_step_ms == 18
    assert plan.expected_batch_tokens_per_ms == pytest.approx(
        (4 + _expected(0.96, 7) + 3 * _expected(0.58, 7)) / 18
    )


def test_hybrid_reselects_cpu_winner_at_the_real_depth_and_truncates_tokens():
    plan = arb.MultiSourceDraftArbitratorV3().arbitrate_step(
        (0, 1, 2, 3), [
            _pick(0, "schema_jump", 3, 0.85), _pick(0, "repo_span", 7, 1.0),
        ],
        dspark_draft_depth=2, cpu_verify_step_ms=60, dspark_hybrid_step_ms=12,
    )
    # At full length the repo draft is stronger; at two tokens schema wins.
    assert _expected(0.81, 7) > _expected(0.9, 3)
    assert plan.batch_mode == "dspark_hybrid"
    assert plan.verify_depth == 2
    assert plan.slot_sources[0] == "schema_jump"
    assert plan.slot_cpu_draft_tokens == {0: (100, 101)}
    assert plan.expected_batch_tokens_per_ms == pytest.approx(
        (4 + _expected(0.9, 2) + 3 * _expected(0.58, 2)) / 12
    )


def test_dense_cpu_candidates_outperform_neural_overhead_for_the_whole_batch():
    planner = arb.MultiSourceDraftArbitratorV3()
    plan = planner.arbitrate_step((0, 1, 2, 3), [_pick(i, "schema_jump", 7, 1) for i in range(4)])
    assert plan.batch_mode == "cpu_token_verify"
    assert plan.estimated_step_ms == 13.5
    assert set(plan.slot_sources.values()) == {"schema_jump"}


def test_drift_and_itl_filter_modes_but_never_disable_plain():
    planner = arb.MultiSourceDraftArbitratorV3()
    slots = (1, 2, 3, 4)
    drafts = [_pick(1, "tool_grammar", 7, 1)]
    unblocked = planner.arbitrate_step(slots, drafts, itl_headroom_ms=18)
    assert unblocked.batch_mode == "dspark_hybrid"
    assert planner.arbitrate_step(slots, drafts, itl_headroom_ms=13.5).batch_mode == "cpu_token_verify"
    assert planner.arbitrate_step(slots, drafts, dspark_drift_blocked=True).batch_mode == "cpu_token_verify"
    assert planner.arbitrate_step(slots, drafts, dspark_draft_depth=0).batch_mode == "cpu_token_verify"
    fallback = planner.arbitrate_step(slots, drafts, itl_headroom_ms=5)
    assert fallback.batch_mode == "plain" and fallback.verify_depth == 0
    assert fallback.estimated_step_ms == 11.5
    assert fallback.expected_batch_tokens_per_ms == pytest.approx(4 / 11.5)
    assert fallback.slot_cpu_draft_tokens == {}
    assert fallback.slot_sources == {s: "plain" for s in slots}


def test_plain_wins_below_break_even_and_empty_batch_stays_empty():
    planner = arb.MultiSourceDraftArbitratorV3()
    plan = planner.arbitrate_step((2, 3), [_pick(2, "repo_span", 1, 0.01)],
                                  cpu_verify_step_ms=30, dspark_hybrid_step_ms=99)
    assert plan.batch_mode == "plain"
    empty = planner.arbitrate_step((), [_pick(2, "repo_span", 1)])
    assert empty.batch_mode == "plain"
    assert empty.expected_batch_tokens_per_ms == 0
    assert empty.slot_sources == empty.slot_cpu_draft_tokens == {}


def test_learning_changes_decisions_and_stats_are_detached():
    planner = arb.MultiSourceDraftArbitratorV3(ema_alpha=0.5)
    draft = [_pick(0, "repo_span", 1, 0.02)]
    settings = {"dspark_available": False, "cpu_verify_step_ms": 16}
    assert planner.arbitrate_step((0,), draft, **settings).batch_mode == "plain"
    planner.record_outcome("repo_span", proposed_count=8, accepted_count=8)
    assert planner.arbitrate_step((0,), draft, **settings).batch_mode == "cpu_token_verify"
    planner.record_outcome("dspark_neural", proposed_count=3, accepted_count=0)
    snapshot = planner.stats()
    assert snapshot["source_acceptance_ewma"]["repo_span"] == pytest.approx(0.81)
    assert snapshot["source_acceptance_ewma"]["dspark_neural"] == pytest.approx(0.29)
    assert snapshot["source_proposed_tokens"]["repo_span"] == 8
    assert snapshot["source_accepted_tokens"]["repo_span"] == 8
    assert snapshot["total_proposed_tokens"] == 11 and snapshot["total_accepted_tokens"] == 8
    assert snapshot["mode_selection_counts"] == {"plain": 1, "cpu_token_verify": 1, "dspark_hybrid": 0}
    snapshot["source_acceptance_ewma"].clear()
    snapshot["mode_selection_counts"]["plain"] = 100
    assert planner.stats()["source_acceptance_ewma"]["repo_span"] == pytest.approx(0.81)
    assert planner.stats()["mode_selection_counts"]["plain"] == 1


def test_simultaneous_feedback_and_planning_preserve_every_count():
    planner = arb.MultiSourceDraftArbitratorV3()
    proposals = [_pick(1, "schema_jump", 3, 1.0)]

    def step(_):
        planner.record_outcome("schema_jump", proposed_count=3, accepted_count=3)
        return planner.arbitrate_step((1,), proposals).batch_mode

    with ThreadPoolExecutor(max_workers=8) as executor:
        decisions = list(executor.map(step, range(128)))
    stats = planner.stats()
    assert decisions == ["cpu_token_verify"] * 128
    assert stats["source_proposed_tokens"]["schema_jump"] == stats["source_accepted_tokens"]["schema_jump"] == 384
    assert stats["mode_selection_counts"]["cpu_token_verify"] == 128


def test_invalid_inputs_cannot_poison_source_calibration_or_yield():
    planner = arb.MultiSourceDraftArbitratorV3(max_draft_depth=2)
    for kwargs in ({"proposed_count": 1, "accepted_count": 2}, {"proposed_count": 0, "accepted_count": -1}):
        with pytest.raises(ValueError):
            planner.record_outcome("repo_span", **kwargs)
    with pytest.raises(ValueError, match="source"):
        planner.record_outcome("unknown", proposed_count=2, accepted_count=1)
    with pytest.raises(ValueError, match="depth"):
        planner.arbitrate_step((1,), [_pick(1, "repo_span", 3)])
    with pytest.raises(ValueError, match="confidence"):
        planner.arbitrate_step((1,), [_pick(1, "repo_span", 1, float("nan"))])
    with pytest.raises(ValueError, match="distinct"):
        planner.arbitrate_step((1, 1), [])
    with pytest.raises(ValueError, match="plain_step_ms"):
        planner.arbitrate_step((1,), [], plain_step_ms=0)
    planner.record_outcome("repo_span", proposed_count=0, accepted_count=0)
    assert planner.stats()["total_proposed_tokens"] == 0
    assert planner.arbitrate_step((1,), []).verify_depth == 2


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "multi_source_draft_arbitrator.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(Path(arb.__file__))],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0


@pytest.mark.parametrize("field", ["plain_step_ms", "cpu_verify_step_ms", "dspark_hybrid_step_ms"])
def test_subnormal_step_latencies_are_rejected_before_goodput_is_computed(field):
    import json

    arbitrator = arb.MultiSourceDraftArbitratorV3()
    with pytest.raises(ValueError, match=field):
        arbitrator.arbitrate_step([0], [_pick(0, "schema_jump", 3)], **{field: 5e-324})
    json.dumps(arbitrator.stats(), allow_nan=False)
