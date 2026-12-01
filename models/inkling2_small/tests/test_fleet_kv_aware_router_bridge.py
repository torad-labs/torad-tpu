"""Route PP spillover using production ring decisions and production Bloom digests."""

import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from models.inkling2_small.serving import fleet_kv_aware_router_bridge as bridge
from models.inkling2_small.serving.multi_replica_kv_directory import FleetKVPageDirectoryV3, ReplicaKVDigestV3
from models.inkling2_small.serving.prefix_fleet_router import (
    BoundedLoadConsistentHashRingV3,
    NoHealthyReplicaError,
    ReplicaHealthSnapshot,
    extract_routing_prefix_key,
)


PAGES = tuple(hashlib.sha256(f"page-{i}".encode()).digest() for i in range(5))


def _replica(replica_id, **kwargs):
    return ReplicaHealthSnapshot(replica_id, f"http://{replica_id}", **kwargs)


def _ring(*replicas):
    ring = BoundedLoadConsistentHashRingV3(clock=lambda: 100)
    for replica in replicas:
        ring.upsert_replica(replica)
    return ring


def _key_for(replica_id, *replicas, prompt=550):
    probe_ring = _ring(*replicas)
    for index in range(100):
        body = {"system": f"routing prefix {index}"}
        if probe_ring.route_request(body, prompt_tokens_estimate=prompt).replica_id == replica_id:
            return extract_routing_prefix_key(body)[1]
    pytest.fail(f"no routing key for {replica_id}")


def _directory(entries=()):
    directory = FleetKVPageDirectoryV3(clock=lambda: 100)
    for replica_id, count, timestamp in entries:
        directory.ingest_digest(ReplicaKVDigestV3.from_page_hashes(
            replica_id, PAGES[:count], target_fpr=1e-6, created_at=timestamp,
        ))
    return directory


def _bridge(ring, directory=None, **kwargs):
    settings = dict(
        page_size=100, prefill_toks_per_ms=1, handoff_ms_per_page=10,
        handoff_fixed_overhead_ms=5, queue_penalty_ms_per_inflight=10,
        min_handoff_savings_ms=80,
    )
    settings.update(kwargs)
    return bridge.KVAwareSpilloverCoordinatorV3(ring, directory or _directory(), **settings)


def test_primary_warm_keeps_ring_target_and_charges_only_uncached_tokens_and_queue():
    primary = _replica("primary", inflight_requests=2)
    peer = _replica("peer")
    ring = _ring(primary, peer)
    key = _key_for("primary", primary, peer)
    planner = _bridge(ring, _directory([("primary", 2, 100), ("peer", 2, 100)]))
    plan = planner.plan_route(key, ordered_page_hashes=PAGES, estimated_prompt_tokens=550)
    assert (plan.target_replica, plan.base_route_reason, plan.strategy) == (
        "primary", "consistent_hash", "primary_warm",
    )
    assert plan.donor_replica is None and plan.matched_contiguous_pages == 2
    assert plan.estimated_ttft_ms == 370
    assert plan.estimated_ttft_saved_ms == 200
    assert plan.handoff_headers == {}


def test_redirect_chooses_fastest_eligible_warm_replica_not_most_cached_pages():
    cold = _replica("cold", inflight_requests=2)
    more_cached = _replica("more-cached", inflight_requests=15)
    fastest = _replica("fastest", inflight_requests=1)
    ring = _ring(cold, more_cached, fastest)
    key = _key_for("cold", cold, more_cached, fastest)
    planner = _bridge(ring, _directory([("more-cached", 3, 100), ("fastest", 2, 100)]))

    plan = planner.plan_route(key, ordered_page_hashes=PAGES, estimated_prompt_tokens=550)
    assert (plan.target_replica, plan.strategy) == ("fastest", "redirected_to_warm_peer")
    assert plan.matched_contiguous_pages == 2
    assert plan.estimated_ttft_ms == 360
    assert plan.estimated_ttft_saved_ms == 210
    assert plan.donor_replica is None and plan.handoff_headers == {}


@pytest.mark.parametrize("donor", [
    _replica("peer", max_batch_size=1, active_decode_sessions=1),
    _replica("peer", active_decode_sessions=4),  # Equal to bounded cap, not below it.
    _replica("peer", draining=True),
    _replica("peer", max_context=450),
])
def test_healthy_replica_that_cannot_take_the_turn_can_still_donate(donor):
    cold = _replica("cold", inflight_requests=2)
    ring = _ring(cold, donor)
    key = _key_for("cold", cold, donor)
    plan = _bridge(ring, _directory([("peer", 3, 100)])).plan_route(
        key, ordered_page_hashes=PAGES, estimated_prompt_tokens=550,
    )
    assert (plan.target_replica, plan.strategy, plan.donor_replica) == (
        "cold", "cold_target_with_donor_handoff", "peer",
    )
    assert plan.matched_contiguous_pages == 3
    assert plan.estimated_ttft_ms == 305
    assert plan.estimated_ttft_saved_ms == 265
    assert plan.handoff_headers == {"X-Torad-KV-Donor-Replica": "peer", "X-Torad-KV-Donor-Pages": "3"}


def test_pending_gate_and_local_inflight_reservations_block_new_decode_redirects():
    cold = _replica("cold")
    queued = _replica("queued", pending_requests=9)
    reserved = _replica("reserved", max_batch_size=1)
    ring = _ring(cold, queued, reserved)
    key = _key_for("cold", cold, queued, reserved)
    ring.record_local_dispatch("reserved")
    plan = _bridge(ring, _directory([("queued", 3, 100), ("reserved", 4, 100)])).plan_route(
        key, ordered_page_hashes=PAGES, estimated_prompt_tokens=550,
    )
    assert plan.strategy == "cold_target_with_donor_handoff"
    assert plan.donor_replica == "reserved"
    assert ring.stats()["replicas"]["reserved"]["local_inflight_delta"] == 1


def test_expired_excluded_unhealthy_and_preempted_digests_never_supply_kv():
    nodes = (
        _replica("cold"), _replica("expired"), _replica("excluded"),
        _replica("unhealthy", healthy=False), _replica("dead", scheduler_alive=False),
        _replica("preempted", preempted=True),
    )
    ring = _ring(*nodes)
    key = _key_for("cold", *nodes)
    directory = _directory([
        (replica.replica_id, 5, 69 if replica.replica_id == "expired" else 100) for replica in nodes[1:]
    ])
    plan = _bridge(ring, directory).plan_route(
        key, ordered_page_hashes=PAGES, estimated_prompt_tokens=550, exclude_replicas=["excluded"],
    )
    assert plan.target_replica == "cold"
    assert plan.strategy == "primary_cold"
    assert plan.donor_replica is None
    assert plan.handoff_headers == {}


def test_does_not_pay_for_slow_handoff_and_accepts_savings_exactly_at_threshold():
    cold = _replica("cold")
    donor = _replica("donor", max_batch_size=1, active_decode_sessions=1)
    ring = _ring(cold, donor)
    key = _key_for("cold", cold, donor)
    directory = _directory([("donor", 1, 100)])
    settings = {"ordered_page_hashes": PAGES, "estimated_prompt_tokens": 550}

    expensive = _bridge(ring, directory, handoff_ms_per_page=120).plan_route(key, **settings)
    assert expensive.strategy == "primary_cold" and expensive.estimated_ttft_ms == 550
    threshold = _bridge(ring, directory, handoff_ms_per_page=15).plan_route(key, **settings)
    assert threshold.strategy == "cold_target_with_donor_handoff"
    assert threshold.estimated_ttft_saved_ms == 80


def test_without_hashes_preserves_real_spot_failover_and_never_checks_directory():
    class NoLookup:
        def rank_donor_replicas(self, *args, **kwargs):
            pytest.fail("donor directory was consulted without page hashes")

    old = _replica("old")
    next_peer = _replica("next-peer", inflight_requests=2)
    ring = _ring(old, next_peer)
    key = _key_for("old", old, next_peer)
    planner = _bridge(ring, NoLookup())
    ring.acquire_dispatch("prefix", key, 550)
    assert planner.plan_route(key, estimated_prompt_tokens=550).target_replica == "old"
    ring.upsert_replica(replace(old, draining=True))

    moved = planner.plan_route(key, estimated_prompt_tokens=550)
    assert (moved.target_replica, moved.base_route_reason, moved.strategy) == (
        "next-peer", "spot_failover", "spillover_cold",
    )
    assert moved.estimated_ttft_ms == 570
    assert moved.estimated_ttft_saved_ms == 0


def test_full_pages_prove_minimum_prompt_size_for_context_gate_and_costs():
    too_small = _replica("small", max_context=400)
    large = _replica("large")
    ring = _ring(too_small, large)
    plan = _bridge(ring, _directory([("small", 2, 100)])).plan_route(
        "arbitrary-prefix", ordered_page_hashes=[page.hex() for page in PAGES],
    )
    assert plan.target_replica == "large"
    assert plan.strategy == "cold_target_with_donor_handoff"
    assert plan.estimated_ttft_ms == 325


def test_excluding_the_only_replica_propagates_router_error_without_removing_it():
    ring = _ring(_replica("only"))
    planner = _bridge(ring)
    with pytest.raises(NoHealthyReplicaError):
        planner.plan_route("same", exclude_replicas=["only"])
    assert planner.plan_route("same").target_replica == "only"
    assert planner.stats()["plans_total"] == 1


def test_concurrent_plans_keep_detached_strategy_metrics_and_never_reserve_dispatch():
    ring = _ring(_replica("primary"))
    planner = _bridge(ring, _directory([("primary", 5, 100)]))
    with ThreadPoolExecutor(max_workers=8) as workers:
        plans = list(workers.map(lambda i: planner.plan_route(str(i), ordered_page_hashes=PAGES), range(80)))
    assert {plan.strategy for plan in plans} == {"primary_warm"}
    stats = planner.stats()
    assert stats["plans_total"] == stats["plans_by_strategy"]["primary_warm"] == 80
    assert stats["estimated_ttft_saved_ms"] == 40_000
    stats["plans_by_strategy"].clear()
    assert planner.stats()["plans_by_strategy"]["primary_warm"] == 80
    assert ring.stats()["replicas"]["primary"]["local_inflight_delta"] == 0


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "fleet_kv_aware_router_bridge.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(bridge.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0


def test_shallow_primary_warmth_can_lose_to_deep_peer_without_mutating_session():
    primary, peer = _replica("primary"), _replica("peer")
    ring = _ring(primary, peer)
    key = _key_for("primary", primary, peer)
    ring.acquire_dispatch("session", key, 550)
    before = ring.stats()
    directory = _directory([("primary", 1, 100), ("peer", 5, 100)])
    plan = _bridge(ring, directory).plan_route(key, key_kind="session", ordered_page_hashes=PAGES)
    assert (plan.target_replica, plan.strategy) == ("peer", "redirected_to_warm_peer")
    assert plan.base_route_reason == "sticky_session"
    assert ring.stats() == before
