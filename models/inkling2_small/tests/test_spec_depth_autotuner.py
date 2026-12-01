"""CPU and native-extension coverage for the host-side speculative-depth policy."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest

from models.inkling2_small.serving import spec_depth_autotuner as spec

Cost = spec.TPUv5pSpecCostModelV3
Tuner = spec.OnlineSpecDepthAutotunerV3


@pytest.mark.parametrize(
    ("hints", "regime"),
    [
        ({}, "prose"),
        ({"temperature": 0.0}, "prose"),
        ({"pld_matched_order": 3, "in_thinking_block": True}, "reasoning"),
        ({"pld_matched_order": 4, "in_thinking_block": True}, "code_pld"),
        ({"has_grammar_hint": True, "pld_matched_order": 7, "in_thinking_block": True}, "tool_json"),
    ],
)
def test_classify_uses_draft_source_before_thinking_or_temperature(hints, regime):
    assert spec.classify_spec_regime(**hints) == regime


@pytest.mark.parametrize(("alpha", "k", "tokens"), [(0, 7, 1), (1, 7, 8), (0.5, 7, 1.9921875), (0.9, 0, 1)])
def test_chain_expected_emission_includes_the_target_token(alpha, k, tokens):
    assert Cost.expected_tokens_chain(alpha, k) == tokens


def test_chain_expectation_is_continuous_near_unit_acceptance():
    assert Cost.expected_tokens_chain(1.0 - 1e-7, 7) == pytest.approx(8.0, abs=3e-6)
    assert Cost.expected_tokens_chain(1.0 - 1.01e-6, 7) == pytest.approx(8.0, abs=3e-5)


@pytest.mark.parametrize("k", [3, 5, 7])
def test_chain_acceptance_can_be_recovered_from_mean_emissions(k):
    for alpha in np.linspace(0.0, 1.0, 101):
        assert Cost.implied_alpha_chain(Cost.expected_tokens_chain(alpha, k), k) == pytest.approx(alpha, abs=1e-7)


def test_secondary_only_walks_when_the_primary_root_misses():
    p, rescue = 0.45, 0.75
    primary = sum(p**depth for depth in range(5))
    secondary = (1 - p) * rescue * (1 + p + p**2)
    assert Cost.expected_tokens_top2_branched(p, 0) == pytest.approx(primary)
    assert Cost.expected_tokens_top2_branched(p, rescue) == pytest.approx(primary + secondary)
    assert primary + secondary > Cost.expected_tokens_chain(p, 7)
    assert Cost.expected_tokens_top2_branched(1, 1) == 5
    assert Cost.expected_tokens_top2_branched(1 - 1e-7, 1) < 5
    assert Cost.expected_tokens_top2_branched(0, 1) == 2


def test_step_cost_is_q1_without_drafting_and_draft_plus_verify_otherwise():
    model = Cost()
    assert model.estimate_step_ms(4, 0) == model.base_q1_ms(4, 8192)
    assert model.estimate_step_ms(4, 7) == model.dspark_draft_ms(4, 7) + model.target_verify_ms(4, 8, 8192)
    assert model.estimate_step_ms(4, 7, seq_len=32768) > model.estimate_step_ms(4, 7)
    assert model.estimate_step_ms(24, 7) > model.estimate_step_ms(24, 3) > model.estimate_step_ms(24, 0)


def test_initial_roofline_tracks_the_documented_v5p_measurements():
    model = Cost()
    assert model.estimate_step_ms(1, 0, seq_len=128) == pytest.approx(4.94, rel=0.1)
    assert model.estimate_step_ms(1, 7) == pytest.approx(12.97, rel=0.1)
    assert model.estimate_step_ms(24, 7) == pytest.approx(67.90, rel=0.1)


def test_latency_ema_learns_the_observed_depth_without_changing_other_arms():
    model = Cost()
    before = model.estimate_step_ms(24, 7)
    plain = model.estimate_step_ms(24, 0)
    for _ in range(12):
        model.observe_step(24, 7, observed_step_ms=before / 2)
    assert before / 2 < model.estimate_step_ms(24, 7) < before * 0.6
    assert model.estimate_step_ms(24, 0) == plain
    assert model.estimate_step_ms(24, 7, topology_id=1) == before


@pytest.mark.parametrize("depth", [0, 3, 5, 7])
def test_depth_mask_preserves_the_static_verify_buffer(depth):
    result = spec.build_active_depth_mask_np(depth)
    assert result.shape == (7,)
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result, [j < depth for j in range(7)])
    np.testing.assert_array_equal(Tuner.build_active_depth_mask_np(depth), result)


def test_depth_mask_respects_custom_static_capacity():
    np.testing.assert_array_equal(spec.build_active_depth_mask_np(2, max_draft_k=4), [True, True, False, False])


@pytest.mark.parametrize(("batch", "regime", "hint"), [(1, "tool_json", False), (24, "prose", True), (32, "tool_json", True)])
def test_grammar_chooses_full_chain_even_under_batch_pressure(batch, regime, hint):
    tuner = Tuner()
    action = tuner.recommend(batch, regime, has_grammar_hint=hint)
    assert (action.active_draft_k, action.topology_id, action.min_survival_threshold) == (7, 0, 0.05)


def test_grammar_respects_a_restricted_prewarmed_depth_set():
    assert Tuner(allowed_depths=(0, 3, 5)).recommend(24, "tool_json").active_draft_k == 5


def _run_step(tuner, batch, regime, alpha, latency, *, rescue=0.5):
    action = tuner.recommend(batch, regime)
    k, topology = action.active_draft_k, action.topology_id
    emitted = (
        Cost.expected_tokens_top2_branched(alpha, rescue) if topology else Cost.expected_tokens_chain(alpha, k)
    )
    step_ms = latency[k]
    tuner.observe_step(batch, regime, active_draft_k=k, topology_id=topology, accepted_tokens_mean=emitted, step_ms=step_ms)
    return action, emitted, step_ms


def test_high_acceptance_at_batch_one_converges_to_full_chain():
    tuner = Tuner()
    latency = {0: 5.0, 3: 8.5, 5: 10.7, 7: 12.97}
    history = [_run_step(tuner, 1, "code_pld", 0.94, latency) for _ in range(120)]
    tail = history[-40:]
    assert sum(action.active_draft_k == 7 and action.topology_id == 0 for action, _, _ in tail) >= 32
    emitted = [tokens for _, tokens, _ in tail]
    assert np.median(emitted) == pytest.approx(6.5, abs=0.1)
    assert sum(emitted) / sum(ms for _, _, ms in tail) > 0.98 * 6.5 / latency[7]


def test_batch_pressure_improves_realized_goodput_by_more_than_thirty_percent():
    tuner = Tuner()
    latency = {0: 37.5, 3: 54.0, 5: 60.0, 7: 67.9}
    history = [_run_step(tuner, 24, "prose", 0.10, latency) for _ in range(100)]
    tail = history[-40:]
    assert all(item[0].active_draft_k in (0, 3) for item in tail)
    realized = sum(item[1] for item in tail) / sum(item[2] for item in tail)
    fixed_seven = Cost.expected_tokens_chain(0.10, 7) / latency[7]
    assert realized > 1.30 * fixed_seven
    assert tuner.stats()["plain_fallback_count"] > 0


def test_plain_fallback_detects_recovery_and_returns_to_seven_within_forty_steps():
    tuner = Tuner(discount_gamma=0.97)
    latency = {0: 37.5, 3: 54.0, 5: 60.0, 7: 67.9}
    # Give the full chain stale low-reward observations before the plain-only stretch.
    for _ in range(20):
        tuner.observe_step(
            24, "prose", active_draft_k=7, topology_id=0,
            accepted_tokens_mean=Cost.expected_tokens_chain(0.15, 7), step_ms=latency[7],
        )
    history = [_run_step(tuner, 24, "prose", 0.15, latency) for _ in range(79)]
    assert history[-1][0].active_draft_k == 0
    recovery = [_run_step(tuner, 24, "prose", 0.90, latency) for _ in range(39)]
    assert any(action.active_draft_k == 7 and action.topology_id == 0 for action, _, _ in recovery)
    assert sum(action.active_draft_k == 7 and action.topology_id == 0 for action, _, _ in recovery[-8:]) >= 7


@pytest.mark.parametrize("rescue", [0.0, 0.85])
def test_mid_entropy_selects_the_faster_topology_after_observation(rescue):
    tuner = Tuner(allowed_depths=(7,), exploration_c=0)
    latency = {7: 13.0}
    for topology in (0, 1):
        emitted = Cost.expected_tokens_top2_branched(0.45, rescue) if topology else Cost.expected_tokens_chain(0.45, 7)
        for _ in range(15):
            tuner.observe_step(1, "reasoning", active_draft_k=7, topology_id=topology, accepted_tokens_mean=emitted, step_ms=13.0)
    action, _, _ = _run_step(tuner, 1, "reasoning", 0.45, latency, rescue=rescue)
    assert action.topology_id == int(rescue > 0)
    assert tuner.stats()["branched_topology_count"] == int(rescue > 0)
    assert tuner.stats()["regimes"][1]["reasoning"]["alpha"] == pytest.approx(0.45)


@pytest.mark.parametrize("exploration", [0, 0.08])
def test_severe_pressure_keeps_full_chain_when_shallower_arms_are_slower(exploration):
    tuner = Tuner(allowed_depths=(0, 3, 7), exploration_c=exploration)
    for k, step_ms in [(0, 59.0), (3, 68.0), (7, 67.9)]:
        for _ in range(30):
            tuner.observe_step(24, "prose", active_draft_k=k, topology_id=0,
                               accepted_tokens_mean=Cost.expected_tokens_chain(0.15, k), step_ms=step_ms)
    assert tuner.recommend(24, "prose").active_draft_k == 7


def test_online_feedback_does_not_cross_batch_or_task_regimes():
    tuner = Tuner()
    for _ in range(12):
        tuner.observe_step(17, "prose", active_draft_k=7, topology_id=0,
                           accepted_tokens_mean=Cost.expected_tokens_chain(0.12, 7), step_ms=67.9)
    tuner.recommend(24, "reasoning")
    tuner.recommend(16, "prose")
    regimes = tuner.stats()["regimes"]
    assert regimes[24]["prose"]["alpha"] == pytest.approx(0.12)
    assert regimes[24]["reasoning"]["alpha"] > 0.3
    assert regimes[16]["prose"]["alpha"] > 0.3


def test_bad_feedback_cannot_poison_learning_or_throughput():
    tuner = Tuner()
    for emitted, step_ms in [(float("nan"), 5), (2, float("inf")), (2, 0), (6, 5)]:
        with pytest.raises(ValueError):
            tuner.observe_step(1, "prose", active_draft_k=3, topology_id=0, accepted_tokens_mean=emitted, step_ms=step_ms)
    assert tuner.stats()["mean_realized_tokens_per_ms"] == 0.0


def test_sixteen_workers_can_recommend_observe_and_report_without_losing_samples():
    tuner = Tuner()
    barrier = threading.Barrier(16)

    def worker(i):
        barrier.wait()
        regime, batch = ("tool_json", 1) if i % 2 == 0 else ("prose", 24)
        for _ in range(80):
            action = tuner.recommend(batch, regime)
            tuner.observe_step(batch, regime, active_draft_k=action.active_draft_k, topology_id=action.topology_id,
                               accepted_tokens_mean=1.0, step_ms=10.0)
            snapshot = tuner.stats()
            assert 0 <= snapshot["plain_fallback_count"] <= snapshot["num_recommendations"]
            assert action.active_draft_k in (0, 3, 5, 7)
            assert action.topology_id == 0 or action.active_draft_k == 7

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(worker, range(16)))
    snapshot = tuner.stats()
    assert snapshot["num_recommendations"] == snapshot["num_observations"] == 16 * 80
    assert snapshot["mean_realized_tokens_per_ms"] == pytest.approx(0.1)
    assert snapshot["regimes"][1]["tool_json"]["selected_action_counts"] == {"7:0": 640}
    assert sum(snapshot["regimes"][24]["prose"]["selected_action_counts"].values()) == 640
    snapshot["regimes"][1]["tool_json"]["selected_action_counts"].clear()
    assert tuner.stats()["regimes"][1]["tool_json"]["selected_action_counts"] == {"7:0": 640}


def test_native_extension_compiles_and_can_observe_and_recommend(tmp_path):
    pytest.importorskip("Cython")
    pytest.importorskip("setuptools")
    source = Path(spec.__file__)
    shutil.copyfile(source, tmp_path / "spec_depth_autotuner.py")
    subprocess.run(
        [sys.executable, "-m", "Cython.Build.Cythonize", "-i", source.name],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        [
            sys.executable, "-c",
            "import importlib.machinery as m, spec_depth_autotuner as s; "
            "assert any(s.__file__.endswith(x) for x in m.EXTENSION_SUFFIXES); "
            "t = s.OnlineSpecDepthAutotunerV3(); a = t.recommend(1, 'tool_json'); "
            "t.observe_step(1, 'tool_json', active_draft_k=7, topology_id=0, "
            "accepted_tokens_mean=8.0, step_ms=12.97); "
            "assert (a.active_draft_k, a.topology_id) == (7, 0); "
            "assert t.stats()['regimes'][1]['tool_json']['alpha'] == 1.0",
        ],
        cwd=tmp_path,
        check=True,
    )
