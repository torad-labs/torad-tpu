"""Exercise the scheduler-facing prefill planner and its production translation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import shutil

import pytest

from models.inkling2_small.serving import adaptive_chunked_prefill_planner as prefill
from models.inkling2_small.serving.adaptive_chunked_prefill_planner import (
    PrefillCandidate,
    RooflineChunkedPrefillPlannerV3,
)


def _candidate(
    sid, *, position=0, remaining=10_000, hashes=(), targets=(),
    tier="standard", queued=0.0, tenant="one",
):
    return PrefillCandidate(
        sid, tenant, position + remaining, position, tuple(hashes),
        frozenset(targets), tier, queued,
    )


def test_cold_swarm_has_one_producer_until_the_boundary_is_committed():
    planner = RooflineChunkedPrefillPlannerV3()
    prefix = tuple(i.to_bytes(2, "big") for i in range(31))
    swarm = [
        _candidate(str(i), hashes=(*prefix, bytes([i])), remaining=100_000)
        for i in range(4)
    ]

    for pos in range(0, 30 * 1024, 2048):
        plan = planner.plan_next_step([replace(swarm[0], prefill_pos=pos), *swarm[1:]])
        assert plan.mode == "solo_chunk"
        assert plan.session_ids == ("0",)
        assert plan.held_followers == ("1", "2", "3")
        assert plan.chunk_tokens_per_session == (2048,)
        assert not plan.landed_on_branch_boundary

    almost_done = [replace(swarm[0], prefill_pos=30 * 1024), *swarm[1:]]
    plan = planner.plan_next_step(almost_done)
    assert plan.session_ids == ("0",)
    assert plan.held_followers == ("1", "2", "3")
    assert plan.chunk_tokens_per_session == (1024,)
    assert plan.padded_q_bucket == 1024
    assert plan.landed_on_branch_boundary

    committed = [replace(candidate, prefill_pos=31 * 1024) for candidate in swarm]
    assert planner.plan_next_step(committed).held_followers == ()
    assert planner.stats()["singleflight_holds"] == 16 * 3
    assert planner.stats()["branch_boundary_landings"] == 1


def test_election_prefers_tier_then_progress_over_fifo():
    planner = RooflineChunkedPrefillPlannerV3()
    hashes = (b"a", b"b", b"c", b"d")
    ahead = _candidate("ahead", position=2100, hashes=hashes)
    first = _candidate("first", hashes=hashes, tier="interactive")
    second = _candidate("second", position=1200, hashes=hashes, tier="interactive", queued=3)

    plan = planner.plan_next_step([ahead, first, second])

    assert plan.session_ids == ("second",)
    assert set(plan.held_followers) == {"ahead", "first"}


def test_diverging_followers_release_at_their_own_boundary():
    planner = RooflineChunkedPrefillPlannerV3()
    leader = _candidate("leader", hashes=(b"a", b"b", b"c", b"d"))
    early = _candidate("early", hashes=(b"a", b"b", b"x", b"y"))
    late = _candidate("late", hashes=(b"a", b"b", b"c", b"d", b"z"))

    first = planner.plan_next_step([leader, early, late])
    assert first.held_followers == ("early", "late")
    assert first.chunk_tokens_per_session == (2048,)
    assert first.landed_on_branch_boundary

    later = planner.plan_next_step([replace(leader, prefill_pos=2048), early, late])
    assert later.session_ids == ("leader",)
    assert later.held_followers == ("late",)
    assert later.chunk_tokens_per_session == (2048,)
    assert later.landed_on_branch_boundary


def test_released_swarm_can_be_replanned_before_follower_positions_refresh():
    planner = RooflineChunkedPrefillPlannerV3()
    leader = _candidate("leader", hashes=(b"a", b"b", b"c"))
    follower1 = _candidate("f1", hashes=(b"a", b"b", b"c", b"x"))
    follower2 = _candidate("f2", hashes=(b"a", b"b", b"c", b"y"))
    assert planner.plan_next_step([leader, follower1, follower2]).held_followers == ("f1", "f2")

    committed = [replace(leader, prefill_pos=3072), follower1, follower2]
    assert planner.plan_next_step(committed).held_followers == ()
    assert planner.plan_next_step(committed).held_followers == ()


def test_cancelled_leader_releases_followers_for_reelection():
    planner = RooflineChunkedPrefillPlannerV3()
    hashes = (b"a", b"b", b"c")
    group = [_candidate(sid, hashes=hashes) for sid in ("leader", "next", "last")]
    assert planner.plan_next_step(group).session_ids == ("leader",)

    plan = planner.plan_next_step(group[1:])
    assert plan.session_ids == ("next",)
    assert plan.held_followers == ("last",)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (_candidate("left", hashes=(b"a", b"b")), _candidate("right", hashes=(b"a", b"b"), tenant="two")),
        (_candidate("left", hashes=(b"a", b"b")), _candidate("right", position=1024, hashes=(b"a", b"b"))),
        (_candidate("left", hashes=(b"a", b"b", b"c")), _candidate("right", hashes=(b"x", b"b", b"c"))),
    ],
    ids=("tenant-isolation", "too-few-uncomputed-pages", "diverged-prefix"),
)
def test_singleflight_requires_enough_uncomputed_pages_in_the_same_tenant(left, right):
    assert RooflineChunkedPrefillPlannerV3().plan_next_step([left, right]).held_followers == ()


@pytest.mark.parametrize(
    ("decode_sessions", "decode_step_ms", "expected"),
    [(0, 300.0, 2048), (1, 14.0, 1024), (8, 215.0, 256), (1, 300.0, 16)],
)
def test_solo_uses_largest_shape_that_fits_and_always_makes_progress(
    decode_sessions, decode_step_ms, expected,
):
    planner = RooflineChunkedPrefillPlannerV3()
    plan = planner.plan_next_step(
        [_candidate("prefill")],
        active_decode_sessions=decode_sessions,
        active_decode_step_ms=decode_step_ms,
    )
    assert plan.mode == "solo_chunk"
    assert plan.chunk_tokens_per_session == (expected,)
    assert plan.padded_q_bucket == expected
    assert plan.estimated_ms == planner.estimate_prefill_ms(expected)
    assert planner.stats()["itl_clamped_chunks"] == int(expected < 2048)


def test_ema_changes_the_shape_choice_without_mixing_batch_sizes():
    planner = RooflineChunkedPrefillPlannerV3()
    initial = planner.estimate_prefill_ms(1024)
    for _ in range(20):
        planner.observe_prefill_latency(1024, 1, 300.0)
    slow = planner.estimate_prefill_ms(1024)
    assert initial < slow <= 300.0
    planner.observe_prefill_latency(1024, 1, 10.0)
    assert 10.0 < planner.estimate_prefill_ms(1024) < slow
    planner.observe_prefill_latency(1024, 1, 300.0)
    before = planner.estimate_prefill_ms(1024)
    planner.observe_prefill_latency(1024, 2, 10.0)
    assert planner.estimate_prefill_ms(1024) == before
    assert planner.plan_next_step([_candidate("cold")], active_decode_sessions=1).padded_q_bucket == 512


def test_nearest_explicit_branch_wins_and_pads_only_as_far_as_needed():
    planner = RooflineChunkedPrefillPlannerV3()
    plan = planner.plan_next_step([_candidate("branch", position=900, targets=(1, 2))])

    assert plan.chunk_tokens_per_session == (124,)
    assert plan.padded_q_bucket == 256
    assert plan.landed_on_branch_boundary


def test_branch_beyond_the_budget_waits_for_another_chunk():
    plan = RooflineChunkedPrefillPlannerV3().plan_next_step(
        [_candidate("branch", position=400, targets=(1,))],
        active_decode_sessions=1,
        active_decode_step_ms=210.0,
    )
    assert plan.chunk_tokens_per_session == (256,)
    assert not plan.landed_on_branch_boundary


def test_short_resumes_pack_four_in_qos_fifo_order_with_per_row_q():
    planner = RooflineChunkedPrefillPlannerV3()
    candidates = [
        _candidate("background", position=2048, remaining=160, tier="background"),
        _candidate("standard", position=2048, remaining=450),
        _candidate("new", position=2048, remaining=300, tier="interactive", queued=2),
        _candidate("old", position=4096, remaining=80, tier="interactive", queued=1),
        _candidate("middle", position=3072, remaining=200, tier="interactive", queued=1.5),
    ]

    plan = planner.plan_next_step(candidates)
    assert plan.mode == "coalesced_batch"
    assert plan.session_ids == ("old", "middle", "new", "standard")
    assert plan.chunk_tokens_per_session == (80, 200, 300, 450)
    assert plan.padded_q_bucket == 512
    assert plan.estimated_ms == planner.estimate_prefill_ms(512, 4)


def test_batch_fits_decode_headroom_without_an_slo_floor_for_batching():
    planner = RooflineChunkedPrefillPlannerV3()
    candidates = [_candidate(str(i), remaining=200, position=2048) for i in range(4)]
    planner.observe_prefill_latency(256, 4, 400.0)
    planner.observe_prefill_latency(256, 3, 400.0)
    planner.observe_prefill_latency(256, 2, 60.0)

    narrow = planner.plan_next_step(candidates, active_decode_sessions=2, active_decode_step_ms=175.0)
    assert narrow.mode == "coalesced_batch"
    assert narrow.session_ids == ("0", "1")
    assert narrow.padded_q_bucket == 256
    assert narrow.estimated_ms <= 75.0
    blocked = planner.plan_next_step(candidates, active_decode_sessions=2, active_decode_step_ms=220.0)
    assert blocked.mode == "solo_chunk"
    assert blocked.session_ids == ("0",)
    assert blocked.estimated_ms <= 30.0


def test_short_batch_lands_on_a_branch_without_crossing_it():
    plan = RooflineChunkedPrefillPlannerV3().plan_next_step([
        _candidate("branch", position=900, remaining=350, targets=(1,)),
        _candidate("peer", position=2048, remaining=200),
    ])
    assert plan.mode == "coalesced_batch"
    assert plan.chunk_tokens_per_session == (124, 200)
    assert plan.padded_q_bucket == 256
    assert plan.landed_on_branch_boundary


def test_no_pending_tokens_yields_idle_and_stats_are_thread_safe():
    planner = RooflineChunkedPrefillPlannerV3()
    idle = planner.plan_next_step([_candidate("done", remaining=0)])
    assert idle.mode == "idle_hold"
    assert idle.session_ids == idle.chunk_tokens_per_session == idle.held_followers == ()
    assert idle.padded_q_bucket == idle.estimated_ms == 0

    candidates = [_candidate("first", remaining=100), _candidate("second", remaining=50)]

    def dispatch(_):
        planner.observe_prefill_latency(256, 2, 10.0)
        return planner.plan_next_step(candidates).mode

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert set(executor.map(dispatch, range(40))) == {"coalesced_batch"}

    assert planner.stats() == {
        "plans_issued": 41,
        "coalesced_batches": 40,
        "singleflight_holds": 0,
        "branch_boundary_landings": 0,
        "itl_clamped_chunks": 0,
    }


def test_cython_translates_planner_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(prefill.__file__).name
    shutil.copyfile(prefill.__file__, source)
    cythonize(
        [Extension("_adaptive_chunked_prefill_planner_test", [str(source)])],
        compiler_directives={
            "language_level": "3", "annotation_typing": False,
            "binding": True, "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert source.with_suffix(".c").stat().st_size > 0
    print(f"Translated with Cython {cython.__version__}")
