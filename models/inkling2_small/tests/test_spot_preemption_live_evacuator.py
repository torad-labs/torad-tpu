"""Emergency planning covers drain timing, receive capacity, and shared KV pages."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from models.inkling2_small.serving import spot_preemption_live_evacuator as evacuation
from models.inkling2_small.serving.spot_preemption_live_evacuator import (
    EvacuableSessionCandidate,
    SpotPreemptionEvacuatorV3,
)


def _session(session_id, pages=(), *, qos="standard", remaining_ms=0, offline=False):
    hashes = tuple(page if isinstance(page, (str, bytes)) else page.to_bytes(2, "big") for page in pages)
    return EvacuableSessionCandidate(
        session_id, "synthetic-tenant", qos, len(hashes) * 100, hashes, remaining_ms, offline,
    )


def _planner(**overrides):
    settings = dict(
        deadline_budget_ms=1000, finish_grace_ms=400, warm_bundle_export_ms=100,
        page_transfer_ms=100, prefill_toks_per_ms=10, page_size=100,
    )
    settings.update(overrides)
    return SpotPreemptionEvacuatorV3(**settings)


def test_aborts_background_and_offline_and_reserves_only_longest_concurrent_finish():
    candidates = [
        _session("offline-critical", [99], qos="critical", remaining_ms=20, offline=True),
        _session("background", [98], qos="background", remaining_ms=2),
        _session("final-interactive", [96], qos="interactive", remaining_ms=350),
        _session("final-standard", [95], remaining_ms=300),
        _session("long-critical", [1, 2, 3], qos="critical", remaining_ms=401),
        _session("parked", [4, 5]),
        _session("spare", [6]),
    ]
    plan = _planner().build_evacuation_plan(candidates, healthy_peer_replicas=["anchor"])
    assert plan.deadline_budget_ms == 1000
    assert plan.abort_immediately_session_ids == ("offline-critical", "background")
    assert plan.finish_in_place_session_ids == ("final-interactive", "final-standard")
    assert plan.evacuate_kv_sessions == ("long-critical", "parked")
    assert plan.ordered_unique_page_hashes_to_push == ("0001", "0002", "0003", "0004", "0005")
    assert plan.estimated_transfer_ms == 500
    assert plan.estimated_prefill_ms_saved == 50
    assert plan.target_peer_replica == "anchor" and plan.export_warm_state_bundle


def test_shared_chains_boost_marginal_density_and_are_credited_per_session():
    candidates = [
        _session("first", [1, 2, 3], qos="critical"),
        _session("independent-critical", [20, 21], qos="critical"),
        _session("shared-interactive", [1, "0002", b"\x00\x03", 4], qos="interactive"),
        _session("identical-standard", ["0001", "0002", "0003", "0004"]),
    ]
    plan = _planner().build_evacuation_plan(
        candidates, healthy_peer_replicas=["spot"], peer_free_kv_pages={"spot": 5},
    )
    assert plan.evacuate_kv_sessions == ("first", "shared-interactive", "identical-standard")
    assert plan.ordered_unique_page_hashes_to_push == ("0001", "0002", "0003", "0004")
    assert plan.estimated_transfer_ms == 400
    assert plan.estimated_prefill_ms_saved == 110  # 3 + 4 + 4 logical pages, four physical transfers.


def test_skips_unrestorable_partial_chains_and_can_pack_exact_capacity():
    candidates = [_session("huge", [1, 2, 3], qos="critical"), _session("restorable", [4, 5])]
    plan = _planner(
        deadline_budget_ms=300, finish_grace_ms=0, warm_bundle_export_ms=100,
    ).build_evacuation_plan(candidates, healthy_peer_replicas=["target"], peer_free_kv_pages={"target": 2})
    assert plan.evacuate_kv_sessions == ("restorable",)
    assert plan.ordered_unique_page_hashes_to_push == ("0004", "0005")
    assert plan.estimated_transfer_ms + 100 == plan.deadline_budget_ms


def test_no_peer_still_plans_warm_export_and_honors_finish_deadline():
    candidates = [
        _session("offline", offline=True), _session("exact", [1], remaining_ms=200),
        _session("too-long", [2], remaining_ms=201), _session("parked", [3]),
    ]
    plan = _planner(deadline_budget_ms=200).build_evacuation_plan(candidates)
    assert plan.abort_immediately_session_ids == ("offline",)
    assert plan.finish_in_place_session_ids == ("exact",)
    assert plan.target_peer_replica is None
    assert plan.evacuate_kv_sessions == plan.ordered_unique_page_hashes_to_push == ()
    assert plan.estimated_transfer_ms == plan.estimated_prefill_ms_saved == 0
    assert plan.export_warm_state_bundle


def test_metadata_reservation_never_overcommits_a_low_deadline():
    plan = _planner(
        deadline_budget_ms=200, finish_grace_ms=200, warm_bundle_export_ms=150,
    ).build_evacuation_plan(
        [_session("exact", remaining_ms=200), _session("parked", [1])], healthy_peer_replicas=["peer"],
    )
    assert plan.finish_in_place_session_ids == ("exact",)
    assert plan.evacuate_kv_sessions == plan.ordered_unique_page_hashes_to_push == ()
    assert plan.estimated_transfer_ms <= plan.deadline_budget_ms - 150
    assert plan.export_warm_state_bundle


@pytest.mark.parametrize("peers,free,expected,max_pages", [
    (["spot", "region-Anchor-a", "region-anchor-b"], {"spot": 9, "region-Anchor-a": 3, "region-anchor-b": 2},
     "region-Anchor-a", 3),
    (["spot", "anchor"], {"spot": 4, "anchor": 0}, "spot", 4),
    (["b", "a", "c"], {"b": 5, "a": 5, "c": 4}, "a", 5),
    (["known", "anchor-unknown"], {"known": 2}, "known", 2),
    (["spot", "anchor"], {"unhealthy": 9, "spot": 0, "anchor": 0}, "anchor", 0),
    (["spot", "anchor"], None, "anchor", 9),
])
def test_peer_selection_respects_health_capacity_anchor_preference_and_deterministic_ties(
    peers, free, expected, max_pages,
):
    candidates = [_session(f"turn-{i}", [i]) for i in range(9)]
    plan = _planner().build_evacuation_plan(candidates, healthy_peer_replicas=peers, peer_free_kv_pages=free)
    assert plan.target_peer_replica == expected
    assert len(plan.ordered_unique_page_hashes_to_push) == max_pages
    assert plan.estimated_transfer_ms <= 900


def test_saved_prefill_ignores_shed_sessions_and_deduplicates_hash_representations():
    moves = _planner().build_evacuation_plan(
        [_session("first", [b"\xaa", "AA", b"\xbb"]), _session("shed", ["aa"], qos="background")],
        healthy_peer_replicas=["survivor"], peer_free_kv_pages={"survivor": 2},
    )
    assert moves.ordered_unique_page_hashes_to_push == ("aa", "bb")
    assert moves.evacuate_kv_sessions == ("first",)
    assert moves.estimated_prefill_ms_saved == 20


@pytest.mark.parametrize("overrides", [
    {"deadline_budget_ms": float("nan")}, {"finish_grace_ms": -1},
    {"warm_bundle_export_ms": 1001}, {"page_transfer_ms": 0},
    {"prefill_toks_per_ms": float("inf")}, {"page_size": 0},
])
def test_invalid_budget_cannot_create_a_plan(overrides):
    with pytest.raises(ValueError):
        _planner(**overrides)


@pytest.mark.parametrize("candidates", [
    [_session("bad-tier", qos="unknown")],
    [_session("bad-remaining", remaining_ms=float("nan"))],
    [_session("bad-hash", ["not hex"])],
    [_session("duplicate"), _session("duplicate", [1])],
])
def test_invalid_candidates_do_not_change_plan_stats(candidates):
    planner = _planner()
    with pytest.raises(ValueError):
        planner.build_evacuation_plan(candidates, healthy_peer_replicas=["peer"])
    assert planner.stats()["plans_total"] == 0


def test_concurrent_plans_do_not_leak_session_or_peer_ids_in_stats():
    planner = _planner()
    candidates = [_session("unique-parked-turn", [1, 2]), _session("unique-offline-batch", offline=True)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        plans = list(pool.map(
            lambda _: planner.build_evacuation_plan(candidates, healthy_peer_replicas=["unique-peer"]),
            range(64),
        ))
    assert all(plan == plans[0] for plan in plans)
    stats = planner.stats()
    assert stats["plans_total"] == 64
    assert stats["pages_planned"] == 128
    assert stats["estimated_prefill_ms_saved"] == 1280
    assert "unique-" not in repr(stats)


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "spot_preemption_live_evacuator.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(evacuation.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
