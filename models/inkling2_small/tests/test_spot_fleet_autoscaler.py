"""Exercise the Spot fleet planner through its public API."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import shutil

import pytest

from models.inkling2_small.serving import spot_fleet_autoscaler as autoscaler
from models.inkling2_small.serving.spot_fleet_autoscaler import (
    ReplicaPoolEntry,
    ScaleDrainAction,
    SpotFleetAutoscalerV3,
)


def replica(replica_id, *, is_spot=True, **changes):
    return replace(
        ReplicaPoolEntry(replica_id, is_spot, True, False, 0, 0, 0, 0.0, 0, 0, 0.0),
        **changes,
    )


@pytest.fixture
def anchor():
    return replica("anchor", is_spot=False)


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def test_snapshot_and_plan_are_immutable(anchor):
    planner = SpotFleetAutoscalerV3()
    with pytest.raises(FrozenInstanceError):
        anchor.healthy = False
    with pytest.raises(FrozenInstanceError):
        planner.recommend([anchor]).action = "scale_up"
    with pytest.raises(FrozenInstanceError):
        ScaleDrainAction("spot", "anchor", 12, "preemption").estimated_pages_to_ship = 0


def test_hold_at_minimum_when_idle(anchor):
    decision = SpotFleetAutoscalerV3().recommend([anchor])
    assert decision.action == "hold"
    assert decision.desired_total_replicas == 1
    assert decision.spot_replicas_to_add == 0
    assert decision.replicas_to_cordone == decision.drain_plan == ()
    assert decision.estimated_prefill_clear_s == decision.fleet_slot_utilization == 0.0


def test_prefill_backlog_adds_only_enough_replicas_to_hit_queue_target(anchor):
    fleet = [replace(anchor, uncached_prefill_backlog_tokens=51_000)]
    decision = SpotFleetAutoscalerV3().recommend(fleet)
    assert decision.action == "scale_up"
    assert decision.desired_total_replicas == 3
    assert decision.spot_replicas_to_add == 2
    assert decision.estimated_prefill_clear_s == 6.0
    assert decision.replicas_to_cordone == decision.drain_plan == ()


def test_slot_sizing_clears_queued_demand_and_finishes_strictly_below_target(anchor):
    planner = SpotFleetAutoscalerV3(scale_up_slot_utilization=0.75)
    decision = planner.recommend([replace(anchor, active_decode_sessions=24, pending_requests=24)])
    assert decision.action == "scale_up"
    assert decision.fleet_slot_utilization == 1.5
    # With only one addition, 48 of 64 slots would still be at the threshold.
    assert decision.spot_replicas_to_add == 2
    assert decision.desired_total_replicas == 3


def test_itl_alone_adds_one_replica_and_respects_the_strict_boundary(anchor):
    planner = SpotFleetAutoscalerV3()
    assert planner.recommend([replace(anchor, p95_itl_ms=225)]).action == "hold"
    decision = planner.recommend([replace(anchor, p95_itl_ms=225.01)])
    assert decision.action == "scale_up"
    assert decision.spot_replicas_to_add == 1


def test_combined_pressure_takes_the_larger_requirement_and_honors_max(anchor):
    fleet = [replace(anchor, pending_requests=80, uncached_prefill_backlog_tokens=200_000)]
    unconstrained = SpotFleetAutoscalerV3(max_replicas=20).recommend(fleet)
    assert unconstrained.spot_replicas_to_add == 11  # 12 replicas clear the backlog in 2s.
    planner = SpotFleetAutoscalerV3(max_replicas=4)
    decision = planner.recommend(fleet)
    assert decision.action == "scale_up"
    assert (decision.desired_total_replicas, decision.spot_replicas_to_add) == (4, 3)
    at_max = planner.recommend([*fleet, *(replica(str(n)) for n in range(3))])
    assert (at_max.action, at_max.spot_replicas_to_add) == ("hold", 0)


def test_acknowledging_scale_up_starts_cooldown_but_recommending_does_not(anchor):
    clock = Clock()
    planner = SpotFleetAutoscalerV3(clock=clock)
    fleet = [replace(anchor, pending_requests=25), replica("idle", idle_seconds=500, p95_itl_ms=240)]
    first = planner.recommend(fleet)
    assert first.action == "scale_up"
    assert planner.recommend(fleet) == first
    planner.acknowledge_scale_action(first)
    assert planner.recommend(fleet).action == "hold"
    clock.now = 44.99
    assert planner.recommend(fleet).action == "hold"
    clock.now = 45.0
    assert planner.recommend(fleet).action == "scale_up"


def test_emergency_bypasses_scale_up_cooldown_and_targets_least_loaded_survivor(anchor):
    clock = Clock()
    planner = SpotFleetAutoscalerV3(max_replicas=5, clock=clock)
    planner.acknowledge_scale_action(planner.recommend([replace(anchor, pending_requests=31)]))

    fleet = [
        replace(anchor, active_decode_sessions=24),
        replica("receiver", active_decode_sessions=8, pending_requests=2),
        replica("unhealthy", healthy=False),
        replica("interrupted-b", draining=True, active_decode_sessions=29, unique_kv_pages=120),
        replica("interrupted-a", draining=True, active_decode_sessions=28, unique_kv_pages=45),
    ]
    decision = planner.recommend(fleet)
    assert decision == planner.recommend(list(reversed(fleet)))
    assert decision.action == "emergency_spot_replace"
    assert (decision.desired_total_replicas, decision.spot_replicas_to_add) == (4, 1)
    assert decision.replicas_to_cordone == ("interrupted-a", "interrupted-b")
    assert [
        (drain.victim_replica_id, drain.target_replica_id, drain.estimated_pages_to_ship)
        for drain in decision.drain_plan
    ] == [("interrupted-a", "receiver", 45), ("interrupted-b", "receiver", 120)]


def test_emergency_restores_fleet_floor_even_without_current_demand(anchor):
    planner = SpotFleetAutoscalerV3(min_replicas=3)
    fleet = [anchor, replica("preempting", draining=True), replica("broken", healthy=False)]
    decision = planner.recommend(fleet)
    assert decision.action == "emergency_spot_replace"
    assert decision.spot_replicas_to_add == 2
    assert decision.drain_plan[0].target_replica_id == "anchor"


def test_emergency_without_a_survivor_does_not_invent_a_handoff_target():
    planner = SpotFleetAutoscalerV3()
    decision = planner.recommend([replica("preempting", draining=True, unique_kv_pages=120)])
    assert decision.action == "emergency_spot_replace"
    assert (decision.desired_total_replicas, decision.spot_replicas_to_add) == (1, 1)
    assert decision.replicas_to_cordone == ("preempting",)
    assert decision.drain_plan == ()


def test_drain_does_not_require_emergency_when_survivors_have_enough_slots(anchor):
    planner = SpotFleetAutoscalerV3(max_replicas=2)
    fleet = [anchor, replica("preempting", draining=True, active_decode_sessions=32)]
    assert planner.recommend(fleet).action == "hold"


def test_scale_down_minimizes_turns_then_pages_then_prefers_longer_idle(anchor):
    planner = SpotFleetAutoscalerV3()
    fleet = [
        anchor,
        replica("more-turns", unique_parked_turns=2, unique_kv_pages=1, idle_seconds=450),
        replica("more-pages", unique_parked_turns=1, unique_kv_pages=16, idle_seconds=400),
        replica("less-idle", unique_parked_turns=1, unique_kv_pages=15, idle_seconds=200),
        replica("victim", unique_parked_turns=1, unique_kv_pages=15, idle_seconds=300),
        replica("busy", active_decode_sessions=1, idle_seconds=500),
        replica("queued", pending_requests=1, idle_seconds=500),
        replica("recent", idle_seconds=179.99),
    ]
    decision = planner.recommend(fleet)
    assert decision.action == "scale_down"
    assert decision.desired_total_replicas == len(fleet) - 1
    assert decision.replicas_to_cordone == ("victim",)
    assert len(decision.drain_plan) == 1
    drain, = decision.drain_plan
    assert (drain.victim_replica_id, drain.target_replica_id, drain.estimated_pages_to_ship) == (
        "victim", "anchor", 15,
    )


def test_scale_down_accepts_exact_idle_utilization_and_itl_boundaries(anchor):
    planner = SpotFleetAutoscalerV3(scale_down_slot_utilization=0.25)
    fleet = [replace(anchor, active_decode_sessions=16, p95_itl_ms=175), replica("spot", idle_seconds=180)]
    decision = planner.recommend(fleet)
    assert decision.action == "scale_down"
    assert decision.replicas_to_cordone == ("spot",)
    assert decision.drain_plan == ()


@pytest.mark.parametrize("constraint", ["itl", "utilization", "replica_floor", "anchor_floor", "no_spot"])
def test_scale_down_respects_fleet_floors_and_headroom(anchor, constraint):
    idle = replica("spot", idle_seconds=500)
    kwargs = {}
    if constraint == "itl":
        anchor = replace(anchor, p95_itl_ms=175.01)
    elif constraint == "utilization":
        anchor = replace(anchor, active_decode_sessions=18)
    elif constraint == "replica_floor":
        kwargs["min_replicas"] = 2
    elif constraint == "anchor_floor":
        kwargs["min_anchor_on_demand"] = 2
    elif constraint == "no_spot":
        idle = replace(idle, is_spot=False)
    assert SpotFleetAutoscalerV3(**kwargs).recommend([anchor, idle]).action == "hold"


def test_scale_down_does_not_create_new_prefill_pressure(anchor):
    fleet = [replace(anchor, uncached_prefill_backlog_tokens=34_000), replica("spot", idle_seconds=500)]
    assert SpotFleetAutoscalerV3().recommend(fleet).action == "hold"


def test_scale_down_stays_cooling_after_ack_and_does_not_block_scale_up(anchor):
    clock = Clock()
    planner = SpotFleetAutoscalerV3(clock=clock)
    fleet = [anchor, replica("spot", idle_seconds=500)]
    drain = planner.recommend(fleet)
    assert drain.action == "scale_down"
    planner.acknowledge_scale_action(drain)
    assert planner.recommend(fleet).action == "hold"
    assert planner.recommend([replace(anchor, pending_requests=26)]).action == "scale_up"
    clock.now = 299.99
    assert planner.recommend(fleet).action == "hold"
    clock.now = 300.0
    assert planner.recommend(fleet).action == "scale_down"


def test_stats_snapshot_counts_acknowledgements_across_threads(anchor):
    clock = Clock()
    planner = SpotFleetAutoscalerV3(clock=clock)
    decision = planner.recommend([replace(anchor, pending_requests=30)])

    def acknowledge(_):
        planner.acknowledge_scale_action(decision)
        return planner.stats()["scale_up_count"]

    with ThreadPoolExecutor(max_workers=4) as workers:
        counts = list(workers.map(acknowledge, range(40)))
    assert all(1 <= count <= 40 for count in counts)
    snapshot = planner.stats()
    assert snapshot["scale_up_count"] == 40
    assert snapshot["last_scale_up_at"] == 0.0
    snapshot["scale_up_count"] = 0
    assert planner.stats()["scale_up_count"] == 40


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    pytest.importorskip("setuptools")
    from Cython.Build import cythonize

    source = tmp_path / Path(autoscaler.__file__).name
    shutil.copyfile(autoscaler.__file__, source)
    extensions = cythonize(
        [str(source)],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert Path(extensions[0].sources[0]) == source.with_suffix(".c")
    assert source.with_suffix(".c").stat().st_size > 0
