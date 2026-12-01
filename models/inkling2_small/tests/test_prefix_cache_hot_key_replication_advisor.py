"""Check stable placement, hysteresis, and bounded route leases."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Barrier

import pytest

from models.inkling2_small.serving import prefix_cache_hot_key_replication_advisor as advisor


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


_ROSTER = ("replica-a", "replica-b", "replica-c", "replica-d")


def test_scale_up_preserves_top_hrw_assignments_and_hints_only_added_members():
    controller = advisor.SelectivePrefixReplicationControllerV3(per_replica_hot_concurrency=2, clock=Clock())
    plans = [controller.acquire_route("ab12", _ROSTER)[0] for _ in range(7)]
    assert [p.replication_factor for p in plans] == [1, 1, 2, 2, 3, 3, 4]
    assert [p.hot_key_active for p in plans] == [False, False, True, True, True, True, True]
    rank = plans[-1].target_replicas
    assert len(set(rank)) == 4
    assert all(p.target_replicas == rank[:p.replication_factor] for p in plans)
    assert all(p.selected_replica in p.target_replicas for p in plans)
    assert plans[2].selected_replica == rank[1]
    assert controller.drain_warm_hints() == [
        advisor.PrefixWarmHintV3("ab12", (rank[index],), index + 1) for index in range(1, 4)
    ]
    assert controller.drain_warm_hints() == []


def test_hrw_is_independent_of_input_order_and_changes_minimally_on_health_loss():
    def expanded(roster):
        controller = advisor.SelectivePrefixReplicationControllerV3(per_replica_hot_concurrency=1)
        return [controller.acquire_route("deadbeef", roster)[0] for _ in range(3)][-1]

    original = expanded(_ROSTER).target_replicas
    assert expanded(_ROSTER[::-1]).target_replicas == original
    remaining = tuple(replica for replica in _ROSTER if replica != original[0])
    failed = expanded(remaining).target_replicas
    assert failed[:2] == original[1:] and set(failed) == set(remaining)


def test_scale_down_requires_low_concurrency_and_expired_cooldown():
    clock = Clock()
    controller = advisor.SelectivePrefixReplicationControllerV3(
        per_replica_hot_concurrency=4, scale_down_ratio=0.6, scale_down_cooldown_s=10, clock=clock,
    )
    leases = [controller.acquire_route("ab12", _ROSTER)[1] for _ in range(5)]
    assert len(controller.drain_warm_hints()) == 1

    for lease in leases[:3]:
        assert controller.release_route(lease)
    clock.now = 9.9
    early, early_lease = controller.acquire_route("ab12", _ROSTER)
    assert early.replication_factor == 2  # Low concurrency, but cooldown is still active.
    clock.now = 10.0
    busy, busy_lease = controller.acquire_route("ab12", _ROSTER)
    assert busy.replication_factor == 2  # Three already active, above 2.4.
    assert controller.release_route(early_lease)
    assert controller.release_route(busy_lease)
    reduced, _ = controller.acquire_route("ab12", _ROSTER)
    assert reduced.replication_factor == 1 and reduced.reason == "scaled_down"
    assert controller.stats()["scale_downs"] == 1


def test_low_demand_can_return_to_single_replica_with_minimal_concurrency_limit():
    clock = Clock()
    controller = advisor.SelectivePrefixReplicationControllerV3(per_replica_hot_concurrency=1, clock=clock)
    one, a = controller.acquire_route("a", _ROSTER)
    two, b = controller.acquire_route("a", _ROSTER)
    assert one.replication_factor == 1 and two.replication_factor == 2
    assert controller.release_route(a) and controller.release_route(b)
    clock.now = 10
    assert controller.acquire_route("a", _ROSTER)[0].replication_factor == 1


def test_rate_proxy_decays_but_cannot_create_replication_without_inflight_pressure():
    clock = Clock()
    controller = advisor.SelectivePrefixReplicationControllerV3(rate_half_life_s=10, clock=clock)
    first, lease = controller.acquire_route("a", _ROSTER)
    controller.release_route(lease)
    clock.now = 10
    second, lease = controller.acquire_route("a", _ROSTER)
    controller.release_route(lease)
    assert second.replication_factor == first.replication_factor == 1
    assert second.effective_demand - 1 == pytest.approx(1.5 * (first.effective_demand - 1))
    for _ in range(50):
        plan, lease = controller.acquire_route("a", _ROSTER)
        controller.release_route(lease)
    assert plan.replication_factor == 1 and plan.effective_demand > second.effective_demand


def test_warm_replica_selected_below_limit_otherwise_least_loaded():
    controller = advisor.SelectivePrefixReplicationControllerV3(per_replica_hot_concurrency=2)
    controller.acquire_route("aa", _ROSTER)
    controller.acquire_route("aa", _ROSTER)
    plan, _ = controller.acquire_route("aa", _ROSTER)
    primary, peer = plan.target_replicas
    warm, _ = controller.acquire_route(
        "aa", _ROSTER, replica_inflight={primary: 0, peer: 1}, warm_replicas={peer},
    )
    assert warm.selected_replica == peer
    # Use a two-replica roster so increasing in-flight load cannot add a third candidate.
    load_balanced, _ = controller.acquire_route(
        "aa", (peer, primary), replica_inflight={primary: 0, peer: 2}, warm_replicas={peer},
    )
    assert load_balanced.selected_replica == primary
    tied, _ = controller.acquire_route("aa", (peer, primary), replica_inflight={primary: 1, peer: 1})
    assert tied.selected_replica == peer  # Equal reported load, fewer live leases.


def test_round_robin_breaks_ties_when_replicas_have_equal_active_leases():
    clock = Clock()
    controller = advisor.SelectivePrefixReplicationControllerV3(per_replica_hot_concurrency=1, clock=clock)
    roster = _ROSTER[:2]
    first, left = controller.acquire_route("aa", roster)
    second, right = controller.acquire_route("aa", roster)
    assert first.selected_replica != second.selected_replica
    assert controller.release_route(left) and controller.release_route(right)
    placements = []
    for _ in range(4):
        plan, lease = controller.acquire_route("aa", roster)
        placements.append(plan.selected_replica)
        controller.release_route(lease)
    assert placements == [first.selected_replica, second.selected_replica] * 2


def test_leaked_leases_expire_as_capacity_is_reused_or_reported():
    clock = Clock()
    controller = advisor.SelectivePrefixReplicationControllerV3(
        max_tracked_prefixes=1, max_active_leases=1, lease_ttl_s=5, clock=clock,
    )
    _, leaked = controller.acquire_route("a", _ROSTER)
    clock.now = 4.999
    with pytest.raises(RuntimeError, match="lease"):
        controller.acquire_route("b", _ROSTER)
    clock.now = 5
    _, live = controller.acquire_route("b", _ROSTER)
    assert not controller.release_route(leaked)
    assert controller.stats()["active_leases"] == 1
    clock.now = 10
    stats = controller.stats()
    assert stats["active_leases"] == 0 and stats["expired_leases"] == 2
    assert not controller.release_route(live)


def test_bounds_do_not_discard_active_leases_and_idle_prefixes_are_reclaimed():
    controller = advisor.SelectivePrefixReplicationControllerV3(max_tracked_prefixes=1, max_active_leases=2)
    _, first = controller.acquire_route("a", _ROSTER)
    with pytest.raises(RuntimeError, match="prefix"):
        controller.acquire_route("b", _ROSTER)
    _, second = controller.acquire_route("a", _ROSTER)
    with pytest.raises(RuntimeError, match="lease"):
        controller.acquire_route("a", _ROSTER)
    assert controller.release_route(first) and not controller.release_route(first)
    assert controller.release_route(second)
    _, third = controller.acquire_route("b", _ROSTER)
    assert not controller.release_route("unknown")
    assert controller.release_route(third)
    stats = controller.stats()
    assert stats["tracked_prefixes"] == 1 and stats["active_leases"] == 0
    assert stats["prefix_evictions"] == 1


def test_warm_hint_queue_is_bounded_and_prompt_like_keys_are_not_exposed():
    controller = advisor.SelectivePrefixReplicationControllerV3(
        max_tracked_prefixes=1, per_replica_hot_concurrency=1, max_replication_factor=3, clock=Clock(),
    )
    raw = "private prompt " * 20
    plans = [controller.acquire_route(raw, _ROSTER)[0] for _ in range(3)]
    assert len({plan.prefix_key for plan in plans}) == 1
    assert re.fullmatch("[0-9a-f]{64}", plans[-1].prefix_key)
    assert plans[-1].prefix_key == advisor.SelectivePrefixReplicationControllerV3().acquire_route(raw, _ROSTER)[0].prefix_key
    hints = controller.drain_warm_hints()
    assert len(hints) == 1 and hints[0].replication_factor == 3
    assert controller.stats()["warm_hints_dropped"] == 1
    assert raw not in json.dumps({"plan": asdict(plans[-1]), "hint": asdict(hints[0]), "stats": controller.stats()})


def test_parallel_routes_do_not_lose_active_counts_or_duplicate_leases():
    controller = advisor.SelectivePrefixReplicationControllerV3(per_replica_hot_concurrency=2)
    acquired = Barrier(12)

    def run():
        plan, lease = controller.acquire_route("cafe", _ROSTER)
        acquired.wait(timeout=5.0)
        assert controller.release_route(lease)
        assert not controller.release_route(lease)
        return plan, lease

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda _: run(), range(12)))
    assert len({lease for _, lease in results}) == 12
    assert sorted(plan.replication_factor for plan, _ in results) == [1, 1, 2, 2, 3, 3] + [4] * 6
    assert controller.stats()["active_leases"] == 0
    assert controller.stats()["scale_ups"] == 3


@pytest.mark.parametrize(("prefix", "replicas"), [("", _ROSTER), (" ", _ROSTER), ("aa", ()), ("aa", ("",))])
def test_empty_prefix_or_invalid_health_roster_does_not_admit_work(prefix, replicas):
    controller = advisor.SelectivePrefixReplicationControllerV3()
    with pytest.raises(ValueError):
        controller.acquire_route(prefix, replicas)
    assert controller.stats()["active_leases"] == 0


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    source = Path(advisor.__file__)
    assert source.read_text(encoding="utf-8").splitlines()[0] == "# cython: annotation_typing=False"
    output = tmp_path / "prefix_cache_hot_key_replication_advisor.c"
    subprocess.run([
        sys.executable, "-m", "cython", "-3", "-X",
        "annotation_typing=False,binding=True,embedsignature=False", "-o", str(output), str(source),
    ], check=True)
    assert output.stat().st_size > 0
