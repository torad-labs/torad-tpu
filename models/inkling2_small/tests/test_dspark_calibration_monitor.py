"""Exercise the host routing policy without a TPU."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import dspark_calibration_monitor as monitor


def test_cold_session_gets_calibration_steps_before_falling_back():
    guard = monitor.DSparkNetSpeedupGuardV3()
    for _ in range(6):
        decision = guard.decide_batch_mode(["hex"])
        assert decision.use_dspark
        assert not decision.is_probe_step
        guard.observe_dspark_step(["hex"], [1])

    decision = guard.decide_batch_mode(["hex"])
    assert not decision.use_dspark
    assert decision.reason == "below_breakeven_fallback"
    assert decision.estimated_net_speedup == pytest.approx(1 / 1.32)
    assert decision.session_mean_emitted == decision.global_mean_emitted == 1
    with pytest.raises(FrozenInstanceError):
        decision.use_dspark = True


def test_healthy_session_in_mixed_batch_keeps_dspark():
    guard = monitor.DSparkNetSpeedupGuardV3(min_steps_before_bypass=2)
    for _ in range(2):
        guard.observe_dspark_step(["hex", "prose"], [1, 2])
    decision = guard.decide_batch_mode(["hex", "prose"])
    assert decision.use_dspark
    assert decision.session_mean_emitted == 1.5
    assert not guard.decide_batch_mode(["hex"]).use_dspark


def test_observed_cost_replaces_priors_after_both_paths_have_timings():
    guard = monitor.DSparkNetSpeedupGuardV3(
        default_cost_ratio_by_batch={1: 2, 8: 3.75}, ema_alpha=0.5
    )
    sessions = ["a", "b", "c"]
    guard.observe_dspark_step(sessions, [2] * 3, step_ms=12)
    # B=3 shares the B=4 bucket: the prior at B=4 is 2.75.
    assert guard.decide_batch_mode(sessions).estimated_net_speedup == pytest.approx(2 / 2.75)

    guard.observe_plain_step(4, 8)
    guard.observe_plain_step(3, 12)  # plain EMA is 10
    guard.observe_dspark_step(sessions, [2] * 3, step_ms=18)  # DSpark EMA is 15
    assert guard.decide_batch_mode(sessions).estimated_net_speedup == pytest.approx(2 / 1.5)
    assert guard.decide_batch_mode(["a"]).estimated_net_speedup == pytest.approx(2 / 2)


def test_reprobe_recovers_without_resetting_or_restarting_the_session():
    guard = monitor.DSparkNetSpeedupGuardV3(
        min_steps_before_bypass=2, probe_interval_steps=3
    )
    for _ in range(2):
        guard.observe_dspark_step(["payload"], [1])

    for _ in range(2):
        assert not guard.decide_batch_mode(["payload"]).use_dspark
    probe = guard.decide_batch_mode(["payload"])
    assert probe.use_dspark and probe.is_probe_step
    assert probe.reason == "periodic_reprobe"

    guard.observe_dspark_step(["payload"], [3])
    recovered = guard.decide_batch_mode(["payload"])
    assert recovered.use_dspark and not recovered.is_probe_step
    assert guard.stats() == {
        "decisions_total": 4,
        "dspark_steps_chosen": 2,
        "plain_fallbacks": 2,
        "reprobes_issued": 1,
        "global_mean_emitted": pytest.approx(1.4),
        "global_drift_alert": False,
        "tracked_sessions": 1,
    }


def test_interleaved_slow_sessions_each_get_reprobed():
    guard = monitor.DSparkNetSpeedupGuardV3(
        min_steps_before_bypass=2, probe_interval_steps=2, ema_alpha=1
    )
    for _ in range(2):
        guard.observe_dspark_step(["a", "b", "healthy"], [1, 1, 8])
    assert not guard.stats()["global_drift_alert"]
    for session_id in ("a", "b"):
        assert not guard.decide_batch_mode([session_id]).use_dspark
    for session_id in ("a", "b"):
        assert guard.decide_batch_mode([session_id]).is_probe_step
        guard.observe_dspark_step([session_id], [1])


def test_hints_override_fallback_without_training_the_acceptance_estimate():
    guard = monitor.DSparkNetSpeedupGuardV3(min_steps_before_bypass=2)
    for _ in range(2):
        guard.observe_dspark_step(["a", "b"], [1, 1])

    for _ in range(4):
        hinted = guard.decide_batch_mode(["a", "b"], has_grammar_or_pld_hint=[False, True])
        assert hinted.use_dspark and not hinted.is_probe_step
        assert hinted.reason == "grammar_or_pld_hint"
        guard.observe_dspark_step(
            ["a", "b"], [1, 8], had_grammar_or_pld_override=[False, True]
        )
    guard.observe_dspark_step(["b"], [8], had_grammar_or_pld_override=[True])

    decision = guard.decide_batch_mode(["a", "b"])
    assert not decision.use_dspark
    assert decision.session_mean_emitted == decision.global_mean_emitted == 1


def test_fleet_drift_applies_to_fresh_sessions_and_probes_despite_churn():
    guard = monitor.DSparkNetSpeedupGuardV3(
        min_steps_before_bypass=2, probe_interval_steps=3, max_tracked_sessions=2
    )
    guard.observe_dspark_step(["old-a"], [1])
    assert not guard.stats()["global_drift_alert"]
    guard.observe_dspark_step(["old-b"], [1])
    assert guard.stats()["global_drift_alert"]

    for session_id in ("new-a", "new-b"):
        assert not guard.decide_batch_mode([session_id]).use_dspark
    assert guard.decide_batch_mode(["new-c"]).is_probe_step
    guard.observe_dspark_step(["new-c"], [3])
    assert not guard.stats()["global_drift_alert"]
    assert guard.decide_batch_mode(["new-d"]).use_dspark


def test_tracking_evicts_least_recently_used_session_and_supports_drop():
    guard = monitor.DSparkNetSpeedupGuardV3(
        max_tracked_sessions=2, min_steps_before_bypass=1, ema_alpha=1
    )
    guard.observe_dspark_step(["old", "current"], [1, 1])
    guard.decide_batch_mode(["old"])
    guard.observe_dspark_step(["good"], [4])

    assert guard.stats()["tracked_sessions"] == 2
    assert not guard.decide_batch_mode(["old"]).use_dspark
    assert guard.decide_batch_mode(["current"]).use_dspark
    guard.drop_session("old")
    guard.drop_session("old")
    assert guard.stats()["tracked_sessions"] == 1
    assert guard.decide_batch_mode(["old"]).use_dspark


def test_invalid_observations_do_not_mutate_state():
    guard = monitor.DSparkNetSpeedupGuardV3()
    initial = guard.stats()
    with pytest.raises(ValueError):
        guard.observe_dspark_step(["one", "two"], [1, -1])
    with pytest.raises(ValueError):
        guard.observe_dspark_step(["one", "two"], [1])
    with pytest.raises(ValueError):
        guard.observe_dspark_step(["one"], [1], had_grammar_or_pld_override=[])
    with pytest.raises(ValueError):
        guard.observe_plain_step(1, float("nan"))
    with pytest.raises(ValueError):
        guard.decide_batch_mode(["one"], has_grammar_or_pld_hint=[])
    assert guard.stats() == initial


def test_concurrent_calls_keep_stats_consistent_and_tracking_bounded():
    guard = monitor.DSparkNetSpeedupGuardV3(max_tracked_sessions=4)

    def run(session_id):
        for _ in range(20):
            decision = guard.decide_batch_mode([session_id])
            assert decision.use_dspark and not decision.is_probe_step
            guard.observe_dspark_step([session_id], [3], step_ms=15)
            guard.observe_plain_step(1, 10)
            stats = guard.stats()
            assert stats["tracked_sessions"] <= 4
            assert stats["decisions_total"] == stats["dspark_steps_chosen"]

    with ThreadPoolExecutor(max_workers=8) as workers:
        list(workers.map(run, map(str, range(8))))
    assert guard.stats()["decisions_total"] == 160
    assert guard.stats()["global_mean_emitted"] == 3


def test_cython_translates_the_guard(tmp_path):
    pytest.importorskip("Cython")
    output = tmp_path / "dspark_calibration_monitor.c"
    subprocess.run(
        [sys.executable, "-m", "cython", "-3", "-o", str(output), str(Path(monitor.__file__))],
        check=True,
    )
    assert output.stat().st_size > 0
