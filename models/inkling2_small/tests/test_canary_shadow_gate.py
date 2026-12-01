"""Contract tests for the canary gate, without a model or network."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from threading import Barrier

import pytest

from models.inkling2_small.serving.canary_shadow_gate import (
    ROLLOUT_STAGES,
    CanaryShadowGateV3,
    ShadowComparisonSample,
    build_synthetic_canary_probes,
)


def sample(**changes):
    return replace(
        ShadowComparisonSample(
            sample_id="sample-1",
            timestamp=0.0,
            is_greedy=True,
            primary_status=200,
            candidate_status=200,
            primary_ttft_ms=100.0,
            candidate_ttft_ms=110.0,
            candidate_max_itl_ms=20.0,
            primary_tokens=24,
            candidate_tokens=24,
            exact_prefix_match_tokens=16,
        ),
        **changes,
    )


def start_shadow(gate):
    assert gate.record_probe_results(total_probes=3, passed_probes=3).stage == "shadow"


def test_probe_suite_has_repeatable_greedy_tool_and_context_checks():
    probes = build_synthetic_canary_probes()
    assert probes == build_synthetic_canary_probes()
    assert len({probe.probe_id for probe in probes}) == len(probes)
    by_category = {probe.category: probe for probe in probes}
    assert set(by_category) == {"greedy_determinism", "tool_json_schema", "multi_turn_continuity"}
    assert all(probe.temperature == 0 and probe.max_tokens > 0 for probe in probes)
    assert by_category["greedy_determinism"].expected_substring
    tool_probe = by_category["tool_json_schema"]
    assert tool_probe.require_valid_tool_json
    assert tool_probe.tools[0]["input_schema"]["required"]
    multi_turn = by_category["multi_turn_continuity"]
    assert [msg["role"] for msg in multi_turn.messages] == ["user", "assistant", "user"]
    assert multi_turn.expected_substring in multi_turn.messages[0]["content"]
    assert multi_turn.expected_substring not in multi_turn.messages[-1]["content"]
    with pytest.raises(FrozenInstanceError):
        multi_turn.temperature = 1.0


@pytest.mark.parametrize(("total", "passed"), [(0, 0), (3, 2), (3, 4)])
def test_incomplete_probes_latch_rollback_until_reset(total, passed):
    gate = CanaryShadowGateV3(shadow_sample_rate=1.0)
    gate.record_shadow_comparison(sample())
    assert gate.verdict().stage == "probing"
    assert not gate.try_acquire_shadow_slot("before-probes")
    verdict = gate.record_probe_results(total_probes=total, passed_probes=passed)
    assert (verdict.stage, verdict.traffic_weight, verdict.healthy) == ("rolled_back", 0.0, False)
    assert gate.record_probe_results(total_probes=3, passed_probes=3) == verdict
    assert gate.record_shadow_comparison(sample()) == verdict
    assert not gate.try_acquire_shadow_slot("after-rollback")
    gate.reset()
    assert gate.verdict().stage == "probing"
    start_shadow(gate)


def test_rollout_requires_new_evidence_at_each_traffic_weight():
    assert ROLLOUT_STAGES == (
        "probing", "shadow", "canary_10pct", "canary_50pct", "promoted", "rolled_back"
    )
    gate = CanaryShadowGateV3(min_samples_per_stage=5, shadow_sample_rate=1.0)
    start_shadow(gate)
    for current, weight, next_stage, next_weight in (
        ("shadow", 0.0, "canary_10pct", 0.10),
        ("canary_10pct", 0.10, "canary_50pct", 0.50),
        ("canary_50pct", 0.50, "promoted", 1.0),
    ):
        assert gate.try_acquire_shadow_slot(current)
        gate.release_shadow_slot()
        for _ in range(4):
            verdict = gate.record_shadow_comparison(sample())
            assert (verdict.stage, verdict.traffic_weight, verdict.healthy) == (current, weight, True)
        verdict = gate.record_shadow_comparison(sample())
        assert (verdict.stage, verdict.traffic_weight, verdict.healthy) == (next_stage, next_weight, True)
        assert verdict.window_samples == 5
        assert gate.verdict() == verdict
    assert not gate.try_acquire_shadow_slot("after-promotion")
    # A comparison already in flight must not hide a hard failure.
    assert gate.record_shadow_comparison(sample(tool_json_valid=False)).stage == "rolled_back"


@pytest.mark.parametrize(
    ("changes", "metric", "value"),
    [
        ({"candidate_status": 503}, "candidate_5xx_rate", 1 / 5),
        ({"exact_prefix_match_tokens": 15}, "greedy_mismatch_rate", 1 / 5),
        ({"candidate_max_itl_ms": 251.0}, "p95_candidate_itl_ms", 251.0),
        ({"candidate_ttft_ms": 136.0}, "median_ttft_ratio", 1.36),
    ],
)
def test_metric_breaches_roll_back_at_five_samples_even_at_promotion_boundary(
    changes, metric, value
):
    gate = CanaryShadowGateV3(min_samples_per_stage=5)
    start_shadow(gate)
    for _ in range(3 if metric == "median_ttft_ratio" else 1):
        assert gate.record_shadow_comparison(sample(**changes)).stage == "shadow"
    for _ in range(1 if metric == "median_ttft_ratio" else 3):
        assert gate.record_shadow_comparison(sample()).stage == "shadow"
    verdict = gate.record_shadow_comparison(sample())
    assert (verdict.stage, verdict.traffic_weight, verdict.healthy) == ("rolled_back", 0.0, False)
    assert getattr(verdict, metric) == pytest.approx(value)
    assert metric in verdict.reason


def test_a_breaching_window_cannot_advance_even_if_minimum_is_below_five():
    gate = CanaryShadowGateV3(min_samples_per_stage=1)
    start_shadow(gate)
    for _ in range(4):
        assert gate.record_shadow_comparison(sample(candidate_status=500)).stage == "shadow"
    assert gate.record_shadow_comparison(sample(candidate_status=500)).stage == "rolled_back"


def test_malformed_tools_roll_back_on_first_comparison_and_stats_omit_input_text():
    gate = CanaryShadowGateV3(shadow_sample_rate=1.0)
    sensitive = "caller supplied private text"
    gate.record_probe_results(total_probes=3, passed_probes=3, detail=sensitive)
    assert gate.try_acquire_shadow_slot(sensitive)
    gate.release_shadow_slot()
    comparison = sample(sample_id=sensitive, tool_json_valid=False)
    with pytest.raises(FrozenInstanceError):
        comparison.tool_json_valid = True
    verdict = gate.record_shadow_comparison(comparison)
    assert (verdict.stage, verdict.traffic_weight, verdict.healthy) == ("rolled_back", 0.0, False)
    assert verdict.window_samples == 1
    assert "tool_json" in verdict.reason
    assert sensitive not in repr(gate.stats())
    assert sensitive not in repr(verdict)


def test_rates_use_candidate_errors_and_greedy_prefix_capped_at_shorter_completion():
    gate = CanaryShadowGateV3(
        min_samples_per_stage=5, max_5xx_rate=0.20, max_greedy_mismatch_rate=0.25,
        max_p95_itl_ms=250.0, max_ttft_ratio=1.35,
    )
    start_shadow(gate)
    for comparison in (
        sample(candidate_status=599, exact_prefix_match_tokens=15),
        sample(primary_status=500, candidate_tokens=6, exact_prefix_match_tokens=6),
        sample(primary_tokens=0, exact_prefix_match_tokens=0),
        sample(is_greedy=False, exact_prefix_match_tokens=0),
        sample(candidate_max_itl_ms=250.0),
    ):
        verdict = gate.record_shadow_comparison(
            replace(comparison, candidate_ttft_ms=135.0)
        )
    assert verdict.stage == "canary_10pct"  # Equal to the limit is not a breach.
    assert verdict.candidate_5xx_rate == pytest.approx(0.20)
    assert verdict.greedy_mismatch_rate == pytest.approx(0.25)
    assert verdict.p95_candidate_itl_ms == 250.0
    assert verdict.median_ttft_ratio == pytest.approx(1.35)


def test_window_evicts_old_measurements_but_stage_counts_all_samples():
    gate = CanaryShadowGateV3(window_size=3, min_samples_per_stage=6)
    start_shadow(gate)
    gate.record_shadow_comparison(sample(candidate_status=500))
    for _ in range(4):
        verdict = gate.record_shadow_comparison(sample())
    assert verdict.stage == "shadow"
    assert verdict.window_samples == 3
    assert verdict.candidate_5xx_rate == 0.0
    assert gate.record_shadow_comparison(sample()).stage == "canary_10pct"


def test_ttft_uses_median_of_paired_ratios_not_ratio_of_medians():
    gate = CanaryShadowGateV3()
    start_shadow(gate)
    for primary, candidate in [(0.0, 0.0), (10.0, 20.0), (100.0, 100.0), (1000.0, 1200.0)]:
        verdict = gate.record_shadow_comparison(
            sample(primary_ttft_ms=primary, candidate_ttft_ms=candidate)
        )
    assert verdict.median_ttft_ratio == pytest.approx(1.2)


def test_hash_sampling_is_repeatable_and_respects_rate_boundaries():
    def selected(rate):
        gate = CanaryShadowGateV3(shadow_sample_rate=rate)
        start_shadow(gate)
        ids = set()
        for i in range(1000):
            request = f"request-{i}"
            if gate.try_acquire_shadow_slot(request):
                ids.add(request)
                gate.release_shadow_slot()
        return ids

    low = selected(0.02)
    assert 0 < len(low) < 100
    assert low == selected(0.02)
    assert selected(0.0) < low < selected(0.5) < selected(1.0)
    assert len(selected(1.0)) == 1000


def test_concurrent_shadow_slots_stay_bounded_across_reset():
    gate = CanaryShadowGateV3(shadow_sample_rate=1.0, max_concurrent_shadows=2)
    start_shadow(gate)
    ready = Barrier(8)

    def acquire(i):
        ready.wait()
        return gate.try_acquire_shadow_slot(f"request-{i}")

    with ThreadPoolExecutor(max_workers=8) as executor:
        assert sum(executor.map(acquire, range(8))) == 2

    assert gate.stats()["active_shadows"] == 2
    gate.reset()
    start_shadow(gate)
    assert not gate.try_acquire_shadow_slot("old-leases-still-live")
    gate.release_shadow_slot()
    assert gate.try_acquire_shadow_slot("slot-reopened")
    assert not gate.try_acquire_shadow_slot("at-capacity")
    gate.release_shadow_slot()
    gate.release_shadow_slot()
    assert gate.stats()["active_shadows"] == 0


def test_reset_clears_stage_evidence_and_restarts_the_probe_clock():
    now = 40.0
    gate = CanaryShadowGateV3(clock=lambda: now)
    assert gate.stats()["stage_started_at"] == 40.0
    now = 41.0
    start_shadow(gate)
    assert gate.stats()["stage_started_at"] == 41.0
    gate.record_shadow_comparison(sample())
    assert gate.stats()["samples_in_current_stage"] == 1
    now = 42.0
    gate.reset()
    stats = gate.stats()
    assert stats["stage_started_at"] == 42.0
    assert stats["samples_in_current_stage"] == 0
    assert gate.verdict().window_samples == 0
