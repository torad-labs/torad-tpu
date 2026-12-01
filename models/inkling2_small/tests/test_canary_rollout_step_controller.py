"""Exercise staged canary rollout and fail-closed rollback on the CPU."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import canary_rollout_step_controller as ramp


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def tick(controller, samples=0, **overrides):
    values = {"samples_in_stage": samples, "error_rate": 0.0, "ttft_p99_ratio": 1.0}
    return controller.evaluate_tick(**(values | overrides))


def test_default_schedule_requires_both_gates_and_advances_one_stage_at_a_time():
    clock = Clock()
    controller = ramp.ClosedLoopCanaryRolloutControllerV3(clock=clock)
    stages = ramp.DEFAULT_RAMP_STAGES
    assert tuple((s.name, s.traffic_weight, s.min_samples, s.min_bake_s) for s in stages) == (
        ("shadow_0pct", 0.0, 32, 60.0),
        ("canary_5pct", 0.05, 64, 120.0),
        ("canary_25pct", 0.25, 128, 180.0),
        ("canary_50pct", 0.50, 256, 300.0),
        ("promoted_100pct", 1.0, 0, 0.0),
    )

    for current, following in zip(stages, stages[1:]):
        entered = clock.now
        early = tick(controller, current.min_samples * 100)
        assert early.action == "hold"
        assert early.current_stage == current.name and early.elapsed_in_stage_s == 0

        clock.now += current.min_bake_s
        under_sampled = tick(controller, current.min_samples - 1)
        assert under_sampled.action == "hold" and under_sampled.elapsed_in_stage_s == current.min_bake_s
        assert under_sampled.reason == "awaiting_bake_or_samples"

        advanced = tick(controller, current.min_samples)
        assert advanced.previous_stage == current.name and advanced.current_stage == following.name
        assert advanced.action == "advance" and advanced.traffic_weight == following.traffic_weight
        assert advanced.samples_in_stage == current.min_samples
        assert advanced.elapsed_in_stage_s == clock.now - entered
        assert controller.stats()["stage_entered_at"] == clock.now
        assert controller.stats()["samples_in_stage"] == 0

    final = tick(controller)
    assert final.action == "completed" and final.current_stage == "promoted_100pct"
    assert final.traffic_weight == 1.0
    with pytest.raises(FrozenInstanceError):
        final.traffic_weight = 0


@pytest.mark.parametrize(("metrics", "reason"), [
    ({"numerical_canary_healthy": False, "error_rate": 1.0}, "numerical_canary_unhealthy"),
    ({"error_rate": 0.011, "ttft_p99_ratio": 9}, "error_rate_breach"),
    ({"ttft_p99_ratio": 1.26, "greedy_match_rate": 0.8}, "ttft_p99_regression"),
    ({"greedy_match_rate": 0.979}, "greedy_divergence"),
    ({"error_rate": float("nan")}, "error_rate_breach"),
])
def test_any_health_breach_rolls_back_before_a_single_sample_or_bake_second(metrics, reason):
    controller = ramp.ClosedLoopCanaryRolloutControllerV3(clock=Clock())
    decision = tick(controller, **metrics)
    assert decision == ramp.CanaryControllerDecisionV3(
        "shadow_0pct", "rolled_back", 0.0, "rollback", reason, 0.0, 0,
    )
    # A good sample cannot undo rollback, nor erase root-cause last_reason in stats().
    latest = tick(controller, 1000)
    assert latest.action == "rollback" and latest.current_stage == "rolled_back"
    assert latest.reason == "already_rolled_back" and latest.traffic_weight == 0.0
    assert controller.stats()["rollbacks"] == 1
    assert controller.stats()["last_reason"] == reason
    with pytest.raises(ValueError, match="samples_in_stage"):
        tick(controller, -1, error_rate=1.0)


def test_equal_health_thresholds_still_allow_promotion():
    stages = (
        ramp.CanaryRampStageSpecV3("before", 0.0, 0, 0.0),
        ramp.CanaryRampStageSpecV3("after", 1.0, 0, 0.0),
    )
    controller = ramp.ClosedLoopCanaryRolloutControllerV3(stages=stages, clock=Clock())
    decision = tick(controller, error_rate=0.01, ttft_p99_ratio=1.25, greedy_match_rate=0.98)
    assert decision.action == "advance" and decision.current_stage == "after"


@pytest.mark.parametrize(("metrics", "reason"), [
    ({"numerical_canary_healthy": False}, "numerical_canary_unhealthy"),
    ({"error_rate": 0.1}, "error_rate_breach"),
    ({"ttft_p99_ratio": 2.0}, "ttft_p99_regression"),
    ({"greedy_match_rate": 0.7}, "greedy_divergence"),
])
def test_promoted_stage_stays_monitored_and_can_emergency_rollback(metrics, reason):
    clock = Clock()
    controller = ramp.ClosedLoopCanaryRolloutControllerV3(clock=clock)
    for stage in ramp.DEFAULT_RAMP_STAGES[:-1]:
        clock.now += stage.min_bake_s
        assert tick(controller, stage.min_samples).action == "advance"
    assert tick(controller).action == "completed"
    decision = tick(controller, **metrics)
    assert decision.previous_stage == "promoted_100pct" and decision.current_stage == "rolled_back"
    assert decision.action == "rollback" and decision.traffic_weight == 0.0 and decision.reason == reason


def test_operator_reset_restarts_bake_and_does_not_reuse_old_stage_samples():
    clock = Clock()
    controller = ramp.ClosedLoopCanaryRolloutControllerV3(clock=clock)
    clock.now = 61
    assert tick(controller, 32).current_stage == "canary_5pct"
    clock.now = 80
    assert tick(controller, 41, error_rate=0.1).action == "rollback"
    controller.reset_rollout()

    stats = controller.stats()
    assert stats["current_stage"] == "shadow_0pct" and stats["traffic_weight"] == 0.0
    assert stats["stage_entered_at"] == 80 and stats["samples_in_stage"] == 0
    assert stats["resets"] == stats["rollbacks"] == 1
    assert tick(controller, 1000).action == "hold"
    clock.now = 140
    assert tick(controller, 32).action == "advance"


@pytest.mark.parametrize("stages", [
    (),
    (ramp.CanaryRampStageSpecV3("unfinished", 0.5, 0, 0.0),),
    (ramp.CanaryRampStageSpecV3("first", 1.0, 0, 0.0), ramp.CanaryRampStageSpecV3("last", 1.0, 0, 0.0)),
    (ramp.CanaryRampStageSpecV3("bad", -0.1, 0, 0.0), ramp.DEFAULT_RAMP_STAGES[-1]),
    (ramp.CanaryRampStageSpecV3("bad", 0.0, -1, 0.0), ramp.DEFAULT_RAMP_STAGES[-1]),
    (ramp.CanaryRampStageSpecV3("bad", 0.0, 0, float("inf")), ramp.DEFAULT_RAMP_STAGES[-1]),
    (ramp.CanaryRampStageSpecV3("rolled_back", 0.0, 0, 0.0), ramp.DEFAULT_RAMP_STAGES[-1]),
    (ramp.CanaryRampStageSpecV3("promoted_100pct", 0.0, 0, 0.0), ramp.DEFAULT_RAMP_STAGES[-1]),
])
def test_invalid_stage_specs_are_rejected(stages):
    with pytest.raises(ValueError):
        ramp.ClosedLoopCanaryRolloutControllerV3(stages=stages)


def test_concurrent_ticks_do_not_duplicate_an_eligible_transition():
    clock = Clock()
    controller = ramp.ClosedLoopCanaryRolloutControllerV3(clock=clock)
    clock.now = 60.0
    with ThreadPoolExecutor(max_workers=8) as workers:
        decisions = list(workers.map(lambda _: tick(controller, 1000), range(32)))
    assert sum(d.action == "advance" for d in decisions) == 1
    assert {d.current_stage for d in decisions} == {"canary_5pct"}
    assert controller.stats()["advances"] == 1


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    source = Path(ramp.__file__)
    assert source.read_text(encoding="utf-8").splitlines()[0] == "# cython: annotation_typing=False"
    output = tmp_path / "canary_rollout_step_controller.c"
    subprocess.run([
        sys.executable, "-m", "cython", "-3", "-X",
        "annotation_typing=False,binding=True,embedsignature=False", "-o", str(output), str(source),
    ], check=True)
    assert output.stat().st_size > 0
