"""Unit tests for 250K+ Branching Snapshots, Prefix-Aware Admission, & Sampling Grouping (`v3_long_context_admission.py`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pytest

from models.inkling2_small.serving.admission import (
    PrefixAwareAdmissionControllerV3,
    V3_APPROX_BOUNDARY_SNAPSHOT_BYTES,
    classify_sampling_mode_v3,
    decompose_engine_page_pool_v3,
    engine_tracks_kv_pages_v3,
    estimate_required_new_pages_v3,
    inspect_prefix_match_v3,
    partition_batch_by_sampling_regime_v3,
    plan_pending_admissions_v3,
    plan_prefix_replay_and_snapshot_targets,
    select_admissible_pending_indices_v3,
    should_capture_boundary_snapshot_v3,
)
from models.inkling2_small.serving.prefix_cache import (
    BoundarySnapshot,
    V3PagePrefixCache,
    V3_PREFIX_PAGE_SIZE,
)

SNAP_124_MIB = V3_APPROX_BOUNDARY_SNAPSHOT_BYTES  # 124 MiB per BoundarySnapshot


def _make_tokens(seed: int, length: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return rng.integers(1, 131_072, size=length, dtype=np.int32).tolist()


def _make_snapshot(boundary_tokens: int, *, nbytes: int = SNAP_124_MIB) -> BoundarySnapshot:
    return BoundarySnapshot(
        swa_state=("swa", boundary_tokens),
        conv_state=("conv", boundary_tokens),
        dspark_state=("dspark", boundary_tokens),
        boundary_tokens=boundary_tokens,
        nbytes=nbytes,
    )


def _simulate_prefill_with_plan(
    cache: V3PagePrefixCache,
    prompt_tokens: Sequence[int],
    *,
    next_phys_page: int,
    snap_nbytes: int = SNAP_124_MIB,
    release_at_end: bool = True,
) -> tuple[int, int, list[bytes]]:
    """Simulate `LiveTPUv3Engine.begin_prefill` + `prefill_one_chunk` using `plan_prefix_replay_and_snapshot_targets`.

    Returns `(next_phys_page_after, captured_snapshots_count, pinned_hashes)`.
    """
    plan = plan_prefix_replay_and_snapshot_targets(cache, prompt_tokens)
    match = cache.match_prefix(prompt_tokens)
    assert match.matched_pages == plan.deepest_restorable_pages
    assert match.matched_tokens == plan.replay_start_tokens

    pinned_hashes = list(match.page_hashes)
    captured = 0
    phys_cursor = next_phys_page

    # Replay/prefill starts strictly at `match.matched_pages` (0-based page index)
    for page_idx in range(match.matched_pages, plan.num_full_pages):
        page_1based = page_idx + 1
        pos_tokens = page_1based * cache.page_size
        parent_hash = pinned_hashes[-1] if pinned_hashes else None
        page_hash = plan.page_hashes[page_idx]

        want_snap = should_capture_boundary_snapshot_v3(
            pos_tokens, plan.snapshot_target_pages, page_size=cache.page_size
        )
        assert want_snap == plan.should_capture_snapshot_at_page(page_1based)
        assert want_snap == plan.should_capture_snapshot_at_pos(pos_tokens)

        snap = _make_snapshot(pos_tokens, nbytes=snap_nbytes) if want_snap else None
        if snap is not None:
            captured += 1

        alloc_phys = phys_cursor
        phys_cursor += 1
        canon_phys, deduped = cache.insert_or_pin_page(
            parent_hash, page_hash, alloc_phys, snapshot=snap
        )
        if deduped and canon_phys != alloc_phys:
            # Duplicate page returned to `_free_pages` in `LiveTPUv3Engine`
            phys_cursor -= 1
        pinned_hashes.append(page_hash)

    if release_at_end:
        cache.release_pages(pinned_hashes)
    return phys_cursor, captured, pinned_hashes


# ---------------------------------------------------------------------------
# 1. 240-Page Branching Scenario (Zero 29.7 GiB D2H Cascade)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tail_tokens", [48, 0])
def test_240_page_branching_snapshot_policy_and_zero_replay_req3(tail_tokens: int):
    """Prove 240-page branch captures ONLY `{240, 245}` (2 vs 241 snapshots) & Req 3 restores with 0 replay."""
    cache = V3PagePrefixCache(
        page_size=V3_PREFIX_PAGE_SIZE,
        max_snapshots=32,
        max_snapshot_bytes=4 * 1024**3,  # 4 GiB host-RAM snapshot cap
    )

    shared_240 = _make_tokens(101, 240 * V3_PREFIX_PAGE_SIZE)
    req1_tokens = shared_240 + _make_tokens(202, 5 * V3_PREFIX_PAGE_SIZE + tail_tokens)
    req2_tokens = shared_240 + _make_tokens(303, 5 * V3_PREFIX_PAGE_SIZE + tail_tokens)
    req3_tokens = shared_240 + _make_tokens(404, 3 * V3_PREFIX_PAGE_SIZE + 64)

    # --- Request 1: 245 cold pages, snapshot ONLY at final page 245 ---
    plan1 = inspect_prefix_match_v3(cache, req1_tokens)
    assert plan1.num_full_pages == 245
    assert plan1.deepest_matched_pages == 0
    assert plan1.deepest_restorable_pages == 0
    assert plan1.snapshot_target_pages == frozenset({245})

    next_phys, snaps_req1, _ = _simulate_prefill_with_plan(
        cache, req1_tokens, next_phys_page=1, release_at_end=True
    )
    assert snaps_req1 == 1
    assert next_phys == 246
    assert cache.cached_page_count == 245
    assert cache.cached_snapshot_count == 1
    assert cache.get_entry(plan1.page_hashes[244]).snapshot is not None
    assert all(cache.get_entry(plan1.page_hashes[i]).snapshot is None for i in range(240))

    # --- Request 2: shares 240 pages (245,760 tokens) + 5 divergent pages ---
    stats_before = cache.stats()
    refcounts_before = [cache.get_entry(h).refcount for h in plan1.page_hashes]

    plan2 = inspect_prefix_match_v3(cache, req2_tokens)

    # Read-only guarantee: zero refcount / hit / miss / pinned mutation!
    assert cache.stats() == stats_before
    assert [cache.get_entry(h).refcount for h in plan1.page_hashes] == refcounts_before

    assert plan2.deepest_matched_pages == 240
    assert plan2.deepest_restorable_pages == 0
    assert plan2.num_full_pages == 245
    assert len(plan2.page_hashes) == 245
    assert plan2.snapshot_target_pages == frozenset({240, 245})
    assert plan2.snapshot_target_positions == frozenset(
        {240 * V3_PREFIX_PAGE_SIZE, 245 * V3_PREFIX_PAGE_SIZE}
    )

    # Legacy cascade would have captured 241 snapshots (240 intermediate + 1 final = 29,884 MiB);
    # branch-point policy captures ONLY 2 snapshots (248 MiB), saving 239 D2H copies!
    assert len(plan2.legacy_cascade_snapshot_pages) == 241
    assert len(plan2.snapshot_target_pages) == 2
    assert plan2.saved_snapshot_copies == 239
    d2h_bytes_legacy = len(plan2.legacy_cascade_snapshot_pages) * SNAP_124_MIB
    d2h_bytes_branch = len(plan2.snapshot_target_pages) * SNAP_124_MIB
    assert d2h_bytes_legacy == 241 * 124 * 1024 * 1024  # ~29.18 GiB (31.34 GB)
    assert d2h_bytes_branch == 2 * 124 * 1024 * 1024    # 248 MiB

    next_phys, snaps_req2, _ = _simulate_prefill_with_plan(
        cache, req2_tokens, next_phys_page=next_phys, release_at_end=True
    )
    assert snaps_req2 == 2
    # Only the 5 divergent pages allocated new physical pages; pages 1..240 deduplicated!
    assert next_phys == 246 + 5
    assert cache.cached_page_count == 250
    # Total snapshots in host RAM = 3 ({req1_p245, shared_p240, req2_p245}), well under max_snapshots=32!
    assert cache.cached_snapshot_count == 3
    assert cache.snapshot_bytes == 3 * SNAP_124_MIB
    assert cache.get_entry(plan2.page_hashes[239]).snapshot is not None
    assert all(cache.get_entry(plan2.page_hashes[i]).snapshot is None for i in range(239))

    # --- Request 3: shares those same 240 pages -> restores directly at page 240 with 0 replay! ---
    plan3 = inspect_prefix_match_v3(cache, req3_tokens)
    assert plan3.deepest_matched_pages == 240
    assert plan3.deepest_restorable_pages == 240
    assert plan3.replay_cached_pages == 0
    assert plan3.replay_start_tokens == 240 * V3_PREFIX_PAGE_SIZE  # 245,760 tokens
    # Page 240 ALREADY has a snapshot, so Req 3 snapshots ONLY its own final boundary (page 243)!
    assert plan3.snapshot_target_pages == frozenset({243})

    next_phys, snaps_req3, _ = _simulate_prefill_with_plan(
        cache, req3_tokens, next_phys_page=next_phys, release_at_end=True
    )
    assert snaps_req3 == 1
    assert cache.cached_snapshot_count == 4


def test_legacy_cascade_evicts_branch_snapshots_while_branch_policy_retains_all():
    """Demonstrate why the old 240-snapshot cascade thrashed `max_snapshots=32` LRU."""
    shared_240 = _make_tokens(11, 240 * V3_PREFIX_PAGE_SIZE)
    other_conv = _make_tokens(22, 10 * V3_PREFIX_PAGE_SIZE + 16)
    req1 = shared_240 + _make_tokens(33, 5 * V3_PREFIX_PAGE_SIZE + 16)
    req2 = shared_240 + _make_tokens(44, 5 * V3_PREFIX_PAGE_SIZE + 16)

    # Under our policy: other_conv's snapshot at page 10 survives untouched alongside req1 & req2!
    cache = V3PagePrefixCache(page_size=1024, max_snapshots=32, max_snapshot_bytes=4 * 1024**3)
    p = 1
    p, _, _ = _simulate_prefill_with_plan(cache, other_conv, next_phys_page=p)
    other_h10 = cache.compute_page_hashes(other_conv)[9]
    assert cache.get_entry(other_h10).snapshot is not None

    p, _, _ = _simulate_prefill_with_plan(cache, req1, next_phys_page=p)
    p, _, _ = _simulate_prefill_with_plan(cache, req2, next_phys_page=p)
    assert cache.get_entry(other_h10).snapshot is not None
    assert cache.cached_snapshot_count == 4


def test_multi_level_branching_short_and_exact_page_multiples():
    """Verify nested tree branches, `< 1024` prompts, `None` cache, and exact `1024 * K` retries."""
    cache = V3PagePrefixCache(page_size=64, max_snapshots=16)

    # Empty & sub-page prompts: zero targets, zero new pages for empty, 1 page for sub-page
    assert inspect_prefix_match_v3(cache, []).snapshot_target_pages == frozenset()
    sub = _make_tokens(1, 40)
    plan_sub = inspect_prefix_match_v3(cache, sub)
    assert plan_sub.total_pages == 1
    assert plan_sub.num_full_pages == 0
    assert plan_sub.snapshot_target_pages == frozenset()
    assert inspect_prefix_match_v3(None, _make_tokens(2, 512), page_size=64).snapshot_target_pages == frozenset()

    # Exact 20-page prompt: cold run snapshots page 20; exact retry promotes page 19 so 3rd retry restores 19!
    exact_20 = _make_tokens(5, 20 * 64)
    p1 = inspect_prefix_match_v3(cache, exact_20)
    assert p1.snapshot_target_pages == frozenset({20})
    phys, c1, _ = _simulate_prefill_with_plan(cache, exact_20, next_phys_page=1, snap_nbytes=512)
    assert c1 == 1

    p2 = inspect_prefix_match_v3(cache, exact_20)
    assert p2.deepest_matched_pages == 20
    assert p2.deepest_restorable_pages == 0  # page 20 leaves 0 tokens for logits
    assert p2.snapshot_target_pages == frozenset({19})
    phys, c2, _ = _simulate_prefill_with_plan(cache, exact_20, next_phys_page=phys, snap_nbytes=512)
    assert c2 == 1

    p3 = inspect_prefix_match_v3(cache, exact_20)
    assert p3.deepest_restorable_pages == 19
    assert p3.required_new_pages == 1
    assert p3.snapshot_target_pages == frozenset()

    # Nested branch at page 10 (`< 19`) promotes `{10, 14}`
    branch_10 = exact_20[: 10 * 64] + _make_tokens(6, 4 * 64 + 9)
    pb = inspect_prefix_match_v3(cache, branch_10)
    assert pb.deepest_matched_pages == 10
    assert pb.deepest_restorable_pages == 0
    assert pb.snapshot_target_pages == frozenset({10, 14})


# ---------------------------------------------------------------------------
# 2. 250K Cached Follow-Up Admission Under Tight HBM & HOL Anti-Starvation
# ---------------------------------------------------------------------------
def test_250k_cached_followup_admission_tight_hbm_and_anti_starvation():
    """With 8 free KV pages, admit 250,000-tok follow-up (`need_new==1`) past a 280-page cold prompt."""
    cache = V3PagePrefixCache(page_size=V3_PREFIX_PAGE_SIZE, max_snapshots=32)

    # Turn 1 populated 244 full pages (249,856 tokens) with a BoundarySnapshot at page 244
    base_244_pages = _make_tokens(777, 244 * V3_PREFIX_PAGE_SIZE + 20)
    _, snaps_t1, _ = _simulate_prefill_with_plan(
        cache, base_244_pages, next_phys_page=1, release_at_end=False  # still pinned by active/recent turn
    )
    assert snaps_t1 == 1
    assert cache.pinned_page_count == 244
    assert cache.evictable_page_count == 0

    # Turn 2: 250,000 tokens sharing all 244 cached pages + 144 new suffix tokens (`total_pages = 245`)
    followup_250k = base_244_pages[: 244 * V3_PREFIX_PAGE_SIZE] + _make_tokens(778, 144)
    assert len(followup_250k) == 250_000

    # Naive charging without prefix_cache asks for 245 pages; prefix-aware asks for ONLY 1 page!
    assert estimate_required_new_pages_v3(followup_250k, prefix_cache=None) == 245
    assert estimate_required_new_pages_v3(followup_250k, prefix_cache=cache) == 1

    # Queued behind a 280-page cold prompt (`286,720` tokens) with ONLY `8` free KV pages left!
    cold_280_pages = _make_tokens(999, 280 * V3_PREFIX_PAGE_SIZE)
    assert estimate_required_new_pages_v3(cold_280_pages, prefix_cache=cache) == 280

    admitted = select_admissible_pending_indices_v3(
        [cold_280_pages, followup_250k],
        free_unpinned_pages=8,
        evictable_cached_pages=0,
        active_decode_count=2,
        max_batch_slots_available=4,
        prefix_cache=cache,
        max_hol_skips=8,
    )
    # Index 1 (`followup_250k`, needing 1 page + 2 decode headroom <= 8) bypasses blocked index 0!
    assert admitted == [1]

    # --- Intra-tick anti-starvation cap (`max_hol_skips=8`) ---
    twelve_followups = [
        base_244_pages[: 244 * V3_PREFIX_PAGE_SIZE] + _make_tokens(1000 + i, 144)
        for i in range(12)
    ]
    admitted_burst = select_admissible_pending_indices_v3(
        [cold_280_pages] + twelve_followups,
        free_unpinned_pages=40,
        evictable_cached_pages=0,
        active_decode_count=2,
        max_batch_slots_available=16,
        prefix_cache=cache,
        max_hol_skips=8,
    )
    # Exactly 8 follow-ups bypass `cold_280_pages`; follow-ups 9..12 wait so `cold_280_pages` never starves!
    assert admitted_burst == [1, 2, 3, 4, 5, 6, 7, 8]

    # --- Inter-tick anti-starvation via `PrefixAwareAdmissionControllerV3` & `first_waiter_skips` ---
    @dataclass
    class _FakePendingReq:
        req_id: str
        prompt_tokens: list[int]

    ctrl = PrefixAwareAdmissionControllerV3(max_hol_skips=8)
    cold_req = _FakePendingReq("cold-280", cold_280_pages)

    # Ticks 1..8: each tick has `[cold_req, one_250k_followup]` with only 8 free pages -> bypasses 8 times
    for tick in range(8):
        f_req = _FakePendingReq(f"warm-{tick}", twelve_followups[tick])
        picked = ctrl.select_from_requests(
            [cold_req, f_req],
            free_unpinned_pages=8,
            evictable_cached_pages=0,
            active_decode_count=2,
            max_batch_slots_available=4,
            prefix_cache=cache,
        )
        assert picked == [1]
        assert ctrl.first_waiter_skips == tick + 1

    # Tick 9 (still only 8 free pages): `first_waiter_skips == 8 >= max_hol_skips` -> holds back bypass!
    f_req_9 = _FakePendingReq("warm-9", twelve_followups[8])
    picked_blocked = ctrl.select_from_requests(
        [cold_req, f_req_9],
        free_unpinned_pages=8,
        evictable_cached_pages=0,
        active_decode_count=2,
        max_batch_slots_available=4,
        prefix_cache=cache,
    )
    assert picked_blocked == []
    assert (
        select_admissible_pending_indices_v3(
            [cold_280_pages, followup_250k],
            free_unpinned_pages=8,
            evictable_cached_pages=0,
            active_decode_count=2,
            max_batch_slots_available=4,
            prefix_cache=cache,
            max_hol_skips=8,
            first_waiter_skips=8,
        )
        == []
    )

    # Tick 10: active streams finish and free pages rise to 285 -> `cold_280_pages` admits immediately!
    picked_unstarved = ctrl.select_from_requests(
        [cold_req, f_req_9],
        free_unpinned_pages=285,
        evictable_cached_pages=0,
        active_decode_count=2,
        max_batch_slots_available=4,
        prefix_cache=cache,
    )
    assert picked_unstarved == [0, 1]
    assert ctrl.first_waiter_skips == 0


# ---------------------------------------------------------------------------
# 3. Evictable Page Double-Counting Guards
# ---------------------------------------------------------------------------
def test_evictable_pages_never_double_counted_across_admissions_or_self_pin():
    """Ensure evictable prefix-cache pages are never double-counted across concurrent admissions."""
    cache = V3PagePrefixCache(page_size=V3_PREFIX_PAGE_SIZE, max_snapshots=16)

    # Populate 50 unpinned (`refcount == 0`) evictable pages in `cache`
    old_session_tokens = _make_tokens(500, 50 * V3_PREFIX_PAGE_SIZE + 10)
    next_phys, _, _ = _simulate_prefill_with_plan(
        cache, old_session_tokens, next_phys_page=1, release_at_end=True
    )
    assert cache.evictable_page_count == 50

    # Two 40-page cold prompts arrive in the SAME tick with `free_unpinned=10, evictable=50` (60 total)
    cold_a = _make_tokens(601, 40 * V3_PREFIX_PAGE_SIZE)
    cold_b = _make_tokens(602, 40 * V3_PREFIX_PAGE_SIZE)

    plan = plan_pending_admissions_v3(
        [cold_a, cold_b],
        free_unpinned_pages=10,
        evictable_cached_pages=50,
        active_decode_count=0,
        max_batch_slots_available=4,
        prefix_cache=cache,
    )
    # `cold_a` consumes 10 free + 30 evictable = 40 pages, leaving ONLY 20 evictable (< 40 for `cold_b`)!
    assert plan.admitted_indices == [0]
    assert plan.free_unpinned_pages_used == 10
    assert plan.evictable_pages_used == 30
    assert plan.blocked_head_index == 1

    # Self-pin vs eviction guard: `followup_51` pins all 50 unpinned pages in `cache` AND needs 1 new page.
    # With `free_unpinned=0` and ONLY those 50 pages in `cache`, 0 evictable pages remain after pinning!
    followup_51 = old_session_tokens[: 50 * V3_PREFIX_PAGE_SIZE] + _make_tokens(603, 100)
    assert estimate_required_new_pages_v3(followup_51, prefix_cache=cache) == 1
    assert (
        select_admissible_pending_indices_v3(
            [followup_51],
            free_unpinned_pages=0,
            evictable_cached_pages=cache.evictable_page_count,  # 50 (all belonging to followup_51!)
            active_decode_count=0,
            max_batch_slots_available=4,
            prefix_cache=cache,
        )
        == []
    )

    # Adding 2 unpinned pages from an unrelated closed session makes `evictable_page_count == 52`,
    # allowing TWO concurrent follow-ups sharing `old_session_tokens`'s 50 pages (1 new page each)
    # to BOTH be admitted in the same tick!
    other_2 = _make_tokens(604, 2 * V3_PREFIX_PAGE_SIZE + 5)
    _simulate_prefill_with_plan(cache, other_2, next_phys_page=next_phys, release_at_end=True)
    assert cache.evictable_page_count == 52

    followup_51_b = old_session_tokens[: 50 * V3_PREFIX_PAGE_SIZE] + _make_tokens(605, 200)
    shared_plan = plan_pending_admissions_v3(
        [followup_51, followup_51_b],
        free_unpinned_pages=0,
        evictable_cached_pages=cache.evictable_page_count,  # 52 = 50 shared + 2 evictable
        active_decode_count=0,
        max_batch_slots_available=4,
        prefix_cache=cache,
    )
    assert shared_plan.admitted_indices == [0, 1]
    assert shared_plan.newly_pinned_cached_pages == 50
    assert shared_plan.evictable_pages_used == 2

    # Engine `free_page_count` decomposition guard (`LiveTPUv3Engine.free_page_count == len(_free_pages) + evictable`)
    class _MockEngineWithRawList:
        def __init__(self, raw_free: int, pc: V3PagePrefixCache):
            self._free_pages = list(range(raw_free))
            self.prefix_cache = pc

        @property
        def free_page_count(self) -> int:
            return len(self._free_pages) + self.prefix_cache.evictable_page_count

    class _MockEnginePropertyOnly:
        def __init__(self, raw_free: int, pc: V3PagePrefixCache):
            self._raw = raw_free
            self.prefix_cache = pc

        @property
        def free_page_count(self) -> int:
            return self._raw + self.prefix_cache.evictable_page_count

    eng1 = _MockEngineWithRawList(10, cache)
    eng2 = _MockEnginePropertyOnly(10, cache)
    assert engine_tracks_kv_pages_v3(eng1) is True
    assert decompose_engine_page_pool_v3(eng1) == (10, 52)
    assert decompose_engine_page_pool_v3(eng2) == (10, 52)


# ---------------------------------------------------------------------------
# 4. Sampling-Regime Fast-Path & Cost-Aware Batch Partitioning
# ---------------------------------------------------------------------------
def test_sampling_regime_fast_path_and_batch_partitioning():
    """Verify mixed `greedy + (temp=0.6, top_p=1.0)` takes zero-sort `full_vocab` & large `top_p` outliers split."""
    @dataclass
    class _Req:
        temperature: float
        top_p: float

    # 1. Mixed `greedy (temp=0.0, nominal top_p=0.95)` + `(temp=0.6, top_p=1.0)` -> ZERO-SORT `full_vocab`!
    mixed_zero_sort = [
        _Req(temperature=0.0, top_p=0.95),  # greedy ignores nominal top_p=0.95!
        _Req(temperature=0.0, top_p=1.0),
        _Req(temperature=0.6, top_p=1.0),
        _Req(temperature=0.8, top_p=1.0),
        _Req(temperature=0.0, top_p=0.8),
        _Req(temperature=0.6, top_p=1.0),
        _Req(temperature=0.0, top_p=0.95),
        _Req(temperature=0.7, top_p=1.0),
    ]
    part_fast = partition_batch_by_sampling_regime_v3(mixed_zero_sort)
    assert part_fast.unified_stochastic_mode == "full_vocab"
    assert part_fast.can_use_zero_sort_fast_path is True
    assert part_fast.can_use_full_vocab_fast_path is True
    assert part_fast.requires_top_p_sort is False
    assert part_fast.was_split is False
    assert len(part_fast) == 1
    assert part_fast[0].stochastic_mode == "full_vocab"
    assert part_fast[0].uses_zero_sort_fast_path is True
    assert part_fast[0].requires_top_p_sort is False
    assert part_fast[0].indices == tuple(range(8))

    # 2. Pure greedy batch -> unified `'greedy'` fast path
    pure_greedy = [{"temperature": 0.0, "top_p": 0.9} for _ in range(8)]
    part_greedy = partition_batch_by_sampling_regime_v3(pure_greedy)
    assert part_greedy.unified_stochastic_mode == "greedy"
    assert part_greedy.can_use_zero_sort_fast_path is True
    assert part_greedy.was_split is False
    assert part_greedy[0].stochastic_mode == "greedy"

    # 3a. Tiny greedy + `top_p < 1.0` batch (`len=4 < split_min_total_batch=6`) stays unified (`greedy` is exact inside `top_p`)
    tiny_greedy_top_p = [
        (0.0, 0.95),
        (0.0, 1.0),
        (0.7, 0.9),  # 0 < top_p < 1.0
        (0.0, 1.0),
    ]
    part_tiny = partition_batch_by_sampling_regime_v3(tiny_greedy_top_p, split_min_total_batch=6)
    assert part_tiny.was_split is False
    assert part_tiny.requires_top_p_sort is True
    assert part_tiny.can_use_zero_sort_fast_path is False
    assert len(part_tiny) == 1
    assert part_tiny[0].stochastic_mode == "top_p"

    # 3b. Simultaneous stochastic `full_vocab` (`temp=0.6, top_p=1.0`) + stochastic `top_p` (`temp=0.7, top_p=0.9`)
    #     ALWAYS splits even at `len=4` so `full_vocab` rows never truncate their support to top-256!
    tiny_stoch_conflict = [
        (0.0, 0.95),
        (0.6, 1.0),
        (0.7, 0.9),
        (0.0, 1.0),
    ]
    part_tiny_conflict = partition_batch_by_sampling_regime_v3(tiny_stoch_conflict, split_min_total_batch=6)
    assert part_tiny_conflict.was_split is True
    assert len(part_tiny_conflict) == 2
    assert {g.stochastic_mode for g in part_tiny_conflict.groups} == {"full_vocab", "top_p"}

    # 4. Verify-8 batch (`len=8 >= 6`) with ONE `top_p=0.9` outlier polluting 7 greedy/full_vocab peers:
    #    splits cleanly into `(fast_group [7 items, full_vocab], top_p_group [1 item, b_pad=1])`!
    verify8_with_outlier = [
        _Req(0.0, 0.95),
        _Req(0.6, 1.0),
        _Req(0.0, 1.0),
        _Req(0.8, 0.9),   # index 3: single top_p < 1.0 outlier
        _Req(0.0, 0.95),
        _Req(0.6, 1.0),
        _Req(0.0, 0.95),
        _Req(0.5, 1.0),
    ]
    part_split = partition_batch_by_sampling_regime_v3(verify8_with_outlier, split_min_total_batch=6)
    assert part_split.was_split is True
    assert part_split.requires_top_p_sort is True
    assert len(part_split) == 2

    fast_grp, top_p_grp = part_split.groups
    assert fast_grp.stochastic_mode == "full_vocab"
    assert fast_grp.uses_zero_sort_fast_path is True
    assert fast_grp.indices == (0, 1, 2, 4, 5, 6, 7)
    assert top_p_grp.stochastic_mode == "top_p"
    assert top_p_grp.requires_top_p_sort is True
    assert top_p_grp.indices == (3,)

    # 5. Skewed `top_p`-heavy batch (`1 greedy + 7 top_p=0.9`, `len=8`) does NOT split because
    #    7 `top_p` items still pad to XLA bucket `b_pad=8` (splitting would pay a wasted sweep).
    skewed_top_p = [_Req(0.0, 1.0)] + [_Req(0.7, 0.9) for _ in range(7)]
    part_skew = partition_batch_by_sampling_regime_v3(skewed_top_p, split_min_total_batch=6)
    assert part_skew.was_split is False
    assert len(part_skew) == 1
    assert part_skew[0].stochastic_mode == "top_p"

    # Direct classifier sanity checks
    assert classify_sampling_mode_v3([0.0, 0.0], [0.5, 0.9]) == "greedy"
    assert classify_sampling_mode_v3([0.0, 0.6], [0.5, 1.0]) == "full_vocab"
    assert classify_sampling_mode_v3([0.0, 0.6], [1.0, 0.95]) == "top_p"


def test_active_decode_wrapper_validation_and_thread_safety():
    """Verify `_ActiveDecode`-style `.req` items, empty inputs, validation errors, and thread safety."""
    import threading
    import models.inkling2_small.serving.admission as mod

    required_exports = {
        "inspect_prefix_match_v3",
        "plan_prefix_replay_and_snapshot_targets",
        "estimate_required_new_pages_v3",
        "select_admissible_pending_indices_v3",
        "partition_batch_by_sampling_regime_v3",
    }
    assert required_exports.issubset(set(mod.__all__))

    @dataclass
    class _InnerReq:
        temperature: float
        top_p: float

    @dataclass
    class _ActiveWrap:
        req: _InnerReq

    wrapped = [_ActiveWrap(_InnerReq(0.0, 0.9)), _ActiveWrap(_InnerReq(0.6, 1.0))]
    part = partition_batch_by_sampling_regime_v3(wrapped)
    assert part.can_use_zero_sort_fast_path is True
    assert part.unified_stochastic_mode == "full_vocab"

    empty_part = partition_batch_by_sampling_regime_v3([])
    assert len(empty_part) == 0
    assert empty_part.can_use_zero_sort_fast_path is True
    assert empty_part.was_split is False

    with pytest.raises(ValueError):
        inspect_prefix_match_v3(None, [1, 2, 3], page_size=0)
    with pytest.raises(ValueError):
        select_admissible_pending_indices_v3(
            [[1, 2]],
            free_unpinned_pages=4,
            evictable_cached_pages=0,
            active_decode_count=0,
            max_batch_slots_available=1,
            max_hol_skips=-1,
        )
    with pytest.raises(ValueError):
        partition_batch_by_sampling_regime_v3([], split_min_total_batch=0)

    # Concurrent read-only inspections never corrupt refcounts while sessions pin/release
    cache = V3PagePrefixCache(page_size=64, max_snapshots=8)
    toks = _make_tokens(808, 16 * 64 + 12)
    _simulate_prefill_with_plan(cache, toks, next_phys_page=1, snap_nbytes=256, release_at_end=True)

    errors: list[Exception] = []

    def _inspector() -> None:
        try:
            for _ in range(50):
                info = inspect_prefix_match_v3(cache, toks)
                assert info.deepest_restorable_pages == 16
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def _mutator() -> None:
        try:
            for _ in range(50):
                m = cache.match_prefix(toks)
                assert m.matched_pages == 16
                cache.release_pages(m.page_hashes)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_inspector) for _ in range(3)] + [
        threading.Thread(target=_mutator) for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert cache.pinned_page_count == 0
    assert cache.evictable_page_count == 16

