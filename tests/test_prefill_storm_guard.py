"""Unit tests for graceful prefill-storm protection (wall-time pacing, two-lane admission, single-pass selection)."""

from __future__ import annotations

import pytest

from tests.support.engines import NoPrefillReservations
from torad_tpu.cache.paging.allocation import KVPagePoolExhausted
from torad_tpu.scheduler.interleave import (
    PrefillStormGuard,
    choose_prefill_pass_indices,
    filter_two_lane_admission_indices,
)


def test_wall_time_pacing_caps_prefill_share_under_decode_load():
    guard = PrefillStormGuard(
        max_prefill_time_share=0.25,
        min_decode_steps_per_prefill=4,
        max_decode_steps_without_prefill=16,
    )
    # Idle decode -> always allow prefill
    assert guard.should_interleave_prefill(has_active_decode=False) is True

    # Simulate 200ms heavy prefill slice while decode is active -> puts credit at -0.200s
    guard.record_prefill_slice(0.200, while_decode_active=True)

    # At 60ms/decode-step and 25% prefill share, each decode step earns 20ms credit.
    # Need 10 decode steps (600ms decode = 75% share) before next prefill slice!
    allowed_at_step = None
    for step in range(1, 15):
        guard.record_decode_step(0.060, has_waiting_prefill=True)
        if guard.should_interleave_prefill(has_active_decode=True):
            allowed_at_step = step
            break
    assert allowed_at_step == 10
    assert guard.prefill_deferrals >= 6


def test_wall_time_pacing_starvation_floor_guarantees_progress():
    guard = PrefillStormGuard(
        max_prefill_time_share=0.25,
        min_decode_steps_per_prefill=4,
        max_decode_steps_without_prefill=12,
    )
    # Massive 1.0s prefill debt, tiny 1ms decode steps
    guard.record_prefill_slice(1.0, while_decode_active=True)
    allowed = False
    for _ in range(12):
        guard.record_decode_step(0.001, has_waiting_prefill=True)
        if guard.should_interleave_prefill(has_active_decode=True):
            allowed = True
            break
    assert allowed is True


def test_two_lane_admission_caps_heavy_cold_prefills_while_passing_warm_turns():
    # Candidates: 4 heavy cold (50K, 80K, 100K, 40K) + 3 warm cached turns (120..1800 cold tokens)
    cands = [0, 1, 2, 3, 4, 5, 6]
    cold = [50_000, 120, 80_000, 500, 100_000, 1800, 40_000]

    # Default cap=2 admits the 2 shortest heavy cold requests (6: 40K, 0: 50K) + all warm turns!
    kept_default, deferred_default = filter_two_lane_admission_indices(
        cands,
        cold,
        active_heavy_prefills=0,
        warm_cold_tokens_threshold=2048,
    )
    assert kept_default == [0, 1, 3, 5, 6]
    assert deferred_default == 2

    # Explicit cap=1 admits ONLY the single shortest heavy cold request (6: 40K) + all warm turns!
    kept_cap1, deferred_cap1 = filter_two_lane_admission_indices(
        cands,
        cold,
        active_heavy_prefills=0,
        max_concurrent_heavy_prefills=1,
        warm_cold_tokens_threshold=2048,
    )
    assert kept_cap1 == [1, 3, 5, 6]
    assert deferred_cap1 == 3

    # Wait-time aging promotes a starved 200K waiter (>= max_wait_s) ahead of fresh shorter heavy jobs!
    kept_aged, deferred_aged = filter_two_lane_admission_indices(
        [0, 1, 2],
        [200_000, 12_000, 25_000],
        active_heavy_prefills=0,
        max_concurrent_heavy_prefills=1,
        warm_cold_tokens_threshold=2048,
        wait_seconds_by_candidate=[50.0, 0.5, 1.0],
        max_wait_s=45.0,
    )
    assert kept_aged == [0]
    assert deferred_aged == 2

    # Fast-cold bypass: even with 2 deep heavy prefills active (cap=2), a fresh 9K cold prompt bypasses!
    kept_bypass, deferred_bypass = filter_two_lane_admission_indices(
        [0, 1],
        [200_000, 9_000],
        active_heavy_prefills=2,
        max_concurrent_heavy_prefills=2,
        warm_cold_tokens_threshold=2048,
        active_fast_cold_prefills=0,
    )
    assert kept_bypass == [1]
    assert deferred_bypass == 1

    # When heavy cap is already full, ONLY warm turns enter!
    kept2, deferred2 = filter_two_lane_admission_indices(
        [0, 1, 2],
        [45_000, 250, 90_000],
        active_heavy_prefills=1,
        max_concurrent_heavy_prefills=1,
        warm_cold_tokens_threshold=2048,
    )
    assert kept2 == [1]
    assert deferred2 == 2


def test_backlog_mode_accelerates_prefill_drain_and_bounds_chunk_size():
    guard = PrefillStormGuard(
        max_prefill_time_share=0.25,
        backlog_prefill_time_share=0.65,
        min_decode_steps_per_prefill=4,
        max_decode_steps_without_prefill=16,
        backlog_min_decode_steps_per_prefill=2,
        backlog_max_decode_steps_without_prefill=6,
    )
    assert guard.max_concurrent_heavy_prefills == 2
    # 200ms prefill slice under active decode
    guard.record_prefill_slice(0.200, while_decode_active=True)
    # Under restart backlog (65% share -> 1.857x credit ratio), two 60ms decode steps earn 223ms credit!
    guard.record_decode_step(0.060, has_waiting_prefill=True, has_heavy_backlog=True)
    assert guard.should_interleave_prefill(has_active_decode=True, has_heavy_backlog=True) is False
    guard.record_decode_step(0.060, has_waiting_prefill=True, has_heavy_backlog=True)
    assert guard.should_interleave_prefill(has_active_decode=True, has_heavy_backlog=True) is True

    sel_backlog = choose_prefill_pass_indices(
        [120_000],
        has_active_decode=True,
        has_heavy_backlog=True,
        active_token_budget=512,
        backlog_token_budget=2048,
    )
    assert sel_backlog.mode == "single_srtf"
    assert sel_backlog.indices == (0,)
    assert sel_backlog.token_budget == 2048


def test_scheduler_serializes_heavy_restart_burst_one_by_one_and_hints_shared_prefix():
    """Simulate 4 heavy restarted sessions sharing a 2-page prefix: release strictly 1-by-1, shortest first."""
    from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler

    class _FakeSess:
        def __init__(self, sid: str, tokens: list[int]):
            self.session_id = sid
            self.prefill_tokens = list(tokens)
            self.prefill_pos = 0
            self.token_ids: list[int] = []
            self.snapshot_target_pages: frozenset[int] = frozenset({len(tokens) // 1024})

    class _FakeEngine(NoPrefillReservations):
        max_slots = 16
        max_context = 327_680
        dspark_weights = None
        stop_token_ids = (2,)
        draft_depth = 0
        free_page_count = 512

        def __init__(self):
            self.sessions: dict[str, _FakeSess] = {}
            self.begin_order: list[tuple[str, int, frozenset[int]]] = []
            self.max_concurrent_prefills = 0
            self.active_backlog_chunk_caps: list[int] = []
            self.decode_steps: dict[str, int] = {}

        def begin_prefill(self, sid: str, prompt_tokens: list[int], **_options):
            sess = _FakeSess(sid, prompt_tokens)
            self.sessions[sid] = sess
            return sess

        def prefill_one_chunk(self, sid: str, *, temperature=0.0, top_p=0.95, max_chunk_tokens=None):
            active_pfs = sum(1 for s in self.sessions.values() if s.prefill_tokens)
            self.max_concurrent_prefills = max(self.max_concurrent_prefills, active_pfs)
            active_decs = sum(1 for s in self.sessions.values() if not s.prefill_tokens)
            if active_decs > 0 and max_chunk_tokens is not None:
                self.active_backlog_chunk_caps.append(int(max_chunk_tokens))
            sess = self.sessions[sid]
            if sess.prefill_pos == 0:
                self.begin_order.append((sid, len(sess.prefill_tokens), sess.snapshot_target_pages))
            step = min(int(max_chunk_tokens or 2048), len(sess.prefill_tokens) - sess.prefill_pos)
            sess.prefill_pos += step
            if sess.prefill_pos >= len(sess.prefill_tokens):
                sess.token_ids = list(sess.prefill_tokens)
                sess.prefill_tokens = []
                return step, 10
            return step, None

        def decode_step_plain(self, session_ids, input_tokens, temperatures=None, top_ps=None):
            out = []
            for sid in session_ids:
                n = self.decode_steps.get(sid, 0) + 1
                self.decode_steps[sid] = n
                out.append(2 if n >= 4 else 11)
            return out

        def close_session(self, sid: str, *, commit_turn: bool = True):
            self.sessions.pop(sid, None)

    class _FakeTok:
        def get_vocab(self):
            return {"<eos>": 2}

        def decode(self, ids, skip_special_tokens=False):
            return "ok"

    shared = list(range(2048))  # 2 full pages shared prefix
    # Pre-build 4 heavy prompts out-of-order (8K, 4K, 10K, 6K) so all 4 land in the burst together.
    prompts = [
        shared + [1000 + i for i in range(6000)],
        shared + [2000 + i for i in range(2000)],
        shared + [3000 + i for i in range(8000)],
        shared + [4000 + i for i in range(4000)],
    ]
    # Start scheduling only after all four submissions: the hint requires waiting peers.
    from threading import Event
    ready = Event()

    class BurstScheduler(AsyncLiveTPUv3Scheduler):
        def _run_loop(self):
            ready.wait()
            super()._run_loop()

    eng = _FakeEngine()
    sched = BurstScheduler(eng, _FakeTok(), use_dspark=False, max_batch_size=8)
    try:
        queues = [
            sched.submit(p, max_tokens=8, temperature=1.0, top_p=0.95)
            for p in prompts
        ]
        ready.set()
        for _req_id, q in queues:
            items = []
            while True:
                it = q.get(timeout=10.0)
                if it is None:
                    break
                items.append(it)
            assert any(it.get("done") for it in items)
        # Strictly 1 heavy prefill in flight at a time (never 2+ parallel heavy prefills)!
        assert eng.max_concurrent_prefills == 1
        assert len(eng.begin_order) == 4
        # At least one session admitted while peers waited receives the shared-prefix snapshot hint (page 2)!
        assert any(2 in snaps for _sid, _plen, snaps in eng.begin_order)
        # Under active decode + queued heavy backlog, prefill uses 2048-token chunks to avoid MoE starvation!
        assert 2048 in eng.active_backlog_chunk_caps
    finally:
        ready.set()
        sched.stop()


def test_choose_prefill_pass_coalesces_warm_only_and_never_runs_multi_heavy():
    # Mix of heavy cold + 3 warm suffixes -> coalesces ONLY the warm suffixes in ONE pass!
    sel = choose_prefill_pass_indices(
        [100_000, 180, 75_000, 420, 90],
        has_active_decode=True,
        active_token_budget=512,
        coalesced_max_chunk=512,
        coalesced_batch_size=4,
    )
    assert sel.mode == "coalesced_warm"
    assert sel.indices == (1, 3, 4)

    # All heavy cold prefills -> picks SINGLE shortest-remaining job, bounded to 512 tokens (no 16-tok loop!)
    sel_heavy = choose_prefill_pass_indices(
        [120_000, 35_000, 80_000, 60_000],
        has_active_decode=True,
        active_token_budget=512,
    )
    assert sel_heavy.mode == "single_srtf"
    assert sel_heavy.indices == (1,)
    assert sel_heavy.token_budget == 512

    # Idle decode -> single SRTF gets full 2048-token chunk
    sel_idle = choose_prefill_pass_indices(
        [120_000, 35_000],
        has_active_decode=False,
        idle_token_budget=2048,
    )
    assert sel_idle.mode == "single_srtf"
    assert sel_idle.indices == (1,)
    assert sel_idle.token_budget == 2048

    # Anti-starvation: after 8 head-of-line skips, head job (0) runs
    sel_hol = choose_prefill_pass_indices(
        [120_000, 1_000],
        has_active_decode=True,
        head_hol_skips=8,
        max_hol_skips=8,
    )
    assert sel_hol.mode == "single_srtf"
    assert sel_hol.indices == (0,)


def test_tier2_host_only_prefix_classified_as_warm_in_admission():
    """Offloaded Tier-2 host pages must count as warm prefix so resumed 220K turns don't starve."""
    from torad_tpu.scheduler.admission import plan_pending_admissions_v3
    from torad_tpu.cache.prefix.pages import BoundarySnapshot, compute_page_hashes
    from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
    from tests.test_tiered_kv_manager import make_manager, make_page

    ps = 16
    cache = TurnAwarePrefixCacheV3(page_size=ps, compact_snapshots=False)
    prompt = list(range(10 * ps + 5))  # 165 tokens, 10 full pages + 5 new tail
    hashes = compute_page_hashes(prompt, page_size=ps)
    snap = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=10 * ps)
    with make_manager(page_size=ps, use_pinned_host=False) as tier:
        for i, h in enumerate(hashes):
            tier.insert_page(
                h,
                make_page(i, page_size=ps),
                snapshot=(snap if i == len(hashes) - 1 else None),
                boundary_tokens=(i + 1) * ps,
            )
            tier.demote_to_host(h)

        # With heavy lane occupied (`warm_only_threshold=10`), Tier-2 aware admission classifies
        # this 165-token resumed turn as WARM (cold_tokens=5 <= 10) and admits it immediately!
        plan = plan_pending_admissions_v3(
            [prompt],
            free_unpinned_pages=32,
            evictable_cached_pages=0,
            active_decode_count=2,
            max_batch_slots_available=4,
            prefix_cache=cache,
            warm_only_threshold=10,
            page_size=ps,
            precomputed_hashes_list=[hashes],
            tiered_kv=tier,
        )
        assert plan.admitted_indices == [0]
        assert plan.per_candidate_cold_tokens == [5]
        assert plan.deferred_heavy == 0


def test_lazy_on_eviction_mirroring_does_zero_d2h_on_default_close(monkeypatch):
    """Default close_session() must NOT synchronously device_get() pages; pages mirror on eviction."""
    from torad_tpu.engine import executor as runtime
    from tests.test_prod_hardening_engine import _engine_for_close
    from tests.test_tiered_kv_manager import make_manager, make_page

    monkeypatch.delenv("TORAD_TPU_MAX_MIRROR_PAGES_PER_CLOSE", raising=False)
    size = runtime.BLOCKSPEC_PAGE_SIZE
    extracted: list[int] = []

    def extract(_gkv, phys):
        extracted.append(int(phys))
        page = make_page(int(phys))
        return page.k, page.v, page.k_scales, page.v_scales

    monkeypatch.setattr(runtime.jax, "device_get", lambda tree: tree)
    with make_manager(use_pinned_host=False) as tier:
        eng = _engine_for_close(runtime, tier)
        eng.enable_turn_parking = False
        eng._extract_gkv_page_fn = extract
        tokens = [7] * (4 * size)
        hashes = eng.prefix_cache.compute_page_hashes(tokens)
        for idx, h in enumerate(hashes):
            eng.prefix_cache.insert_or_pin_page(hashes[idx - 1] if idx else None, h, idx + 1)
        eng.sessions["s"] = runtime.LiveSession(
            session_id="s",
            slot_id=0,
            token_ids=tokens,
            page_table=[1, 2, 3, 4],
            cached_page_hashes=list(hashes),
        )
        eng.close_session("s")
        # Zero synchronous D2H copies during close_session()!
        assert extracted == []

        # Evicting 2 leaf pages lazily mirrors ONLY those 2 pages in ancestor-first order!
        freed = eng._evict_prefix_pages_with_tier2_mirror(2)
        assert len(freed) == 2
        assert extracted == list(reversed(freed))
        for idx in (3, 2):
            assert tier.get_restore_page(hashes[idx]) is not None
        assert tier.get_restore_page(hashes[0]) is None


def test_fast_cold_overflow_never_blocks_warm_turns_behind_it():
    """A non-fitting fast-cold overflow waiter must never become blocked_head_idx or stall warm turns."""
    from torad_tpu.scheduler.admission import plan_pending_admissions_v3
    from torad_tpu.cache.prefix.pages import BoundarySnapshot, V3PagePrefixCache

    ps = 8
    cache = V3PagePrefixCache(page_size=ps)
    warm_prefix = [10] * (3 * ps)
    hashes = cache.compute_page_hashes(warm_prefix)
    snap = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=3 * ps)
    for idx, h in enumerate(hashes):
        cache.insert_or_pin_page(hashes[idx - 1] if idx else None, h, idx + 1, snapshot=(snap if idx == 2 else None))

    # Candidate 0: 9-page fast-cold prompt (cold=72 <= overflow=100, does NOT fit in free=4 pages!).
    # Candidates 1..4: 4 warm prompts (each needs only 1 new page, cold=4 <= warm_only=10).
    fast_cold_prompt = list(range(1000, 1000 + 9 * ps))
    warm_prompts = [warm_prefix + [200 + i, 201 + i, 202 + i, 203 + i] for i in range(4)]
    plan = plan_pending_admissions_v3(
        [fast_cold_prompt, *warm_prompts],
        free_unpinned_pages=4,
        evictable_cached_pages=0,
        active_decode_count=0,
        max_batch_slots_available=4,
        prefix_cache=cache,
        max_hol_skips=1,  # Even with hol_skips=1, ALL 4 warm prompts must still pass!
        warm_only_threshold=10,
        fast_cold_overflow_threshold=100,
        page_size=ps,
    )
    assert plan.admitted_indices == [1, 2, 3, 4]
    assert plan.blocked_head_index is None
    assert plan.deferred_heavy == 1


def test_evict_mirror_budget_caps_bulk_sync_and_preserves_ancestors_first(monkeypatch):
    """Emergency bulk eviction caps sync D2H pages and mirrors topological ancestors first (never orphaned leaves)."""
    from torad_tpu.engine import executor as runtime
    from torad_tpu.cache.prefix.pages import BoundarySnapshot
    from tests.test_prod_hardening_engine import _engine_for_close
    from tests.test_tiered_kv_manager import make_manager, make_page

    monkeypatch.setenv("TORAD_TPU_MAX_MIRROR_PAGES_PER_EVICT", "2")
    size = runtime.BLOCKSPEC_PAGE_SIZE
    extracted: list[int] = []

    def extract(_gkv, phys):
        extracted.append(int(phys))
        page = make_page(int(phys))
        return page.k, page.v, page.k_scales, page.v_scales

    monkeypatch.setattr(runtime.jax, "device_get", lambda tree: tree)
    with make_manager(use_pinned_host=False) as tier:
        eng = _engine_for_close(runtime, tier)
        eng._extract_gkv_page_fn = extract
        tokens = [9] * (4 * size)
        hashes = eng.prefix_cache.compute_page_hashes(tokens)
        snap = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=4 * size)
        for idx, h in enumerate(hashes):
            eng.prefix_cache.insert_or_pin_page(
                hashes[idx - 1] if idx else None, h, idx + 1, snapshot=(snap if idx == 3 else None)
            )
        eng.prefix_cache.release_pages(hashes)
        freed = eng._evict_prefix_pages_with_tier2_mirror(4)
        assert len(freed) == 4
        # Sync D2H capped at 2 pages, mirroring contiguous root ancestors (phys 1 & 2), NEVER orphaned leaf phys 4!
        assert extracted == [1, 2]
        assert tier.get_restore_page(hashes[0]) is not None
        assert tier.get_restore_page(hashes[1]) is not None
        assert tier.get_restore_page(hashes[3]) is None


def test_reserved_prefill_pages_cannot_be_stolen_by_warm_cache_pin():
    """With 11 evictable pages and 10 reserved for in-progress prefill A, warm B cannot pin 10 + allocate 1."""
    from torad_tpu.scheduler.admission import plan_pending_admissions_v3
    from torad_tpu.cache.prefix.pages import BoundarySnapshot, V3PagePrefixCache

    ps = 8
    cache = V3PagePrefixCache(page_size=ps)
    prefix = [42] * (10 * ps)
    hashes = cache.compute_page_hashes(prefix)
    snap = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=10 * ps)
    for idx, h in enumerate(hashes):
        cache.insert_or_pin_page(hashes[idx - 1] if idx else None, h, idx + 1, snapshot=(snap if idx == 9 else None))
    # Plus 1 unrelated evictable page -> 11 evictable total.
    extra_h = cache.compute_page_hashes([99] * ps)[0]
    cache.insert_or_pin_page(None, extra_h, 11)
    cache.release_pages(hashes + [extra_h])
    assert cache.evictable_page_count == 11

    warm_b = prefix + [1, 2, 3]  # pins 10 evictable pages + needs 1 new page
    plan = plan_pending_admissions_v3(
        [warm_b],
        free_unpinned_pages=0,
        evictable_cached_pages=11,
        active_decode_count=0,
        max_batch_slots_available=2,
        prefix_cache=cache,
        reserved_pages=10,
        page_size=ps,
    )
    assert plan.admitted_indices == []


def test_parked_pages_cannot_steal_reserved_prefill_capacity():
    """With 11 evictable pages (10 parked-only + 1 freeable) and 10 reserved for A, warm B cannot steal them."""
    from torad_tpu.scheduler.admission import plan_pending_admissions_v3
    from torad_tpu.cache.prefix.pages import BoundarySnapshot
    from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3

    ps = 8
    cache = TurnAwarePrefixCacheV3(page_size=ps, compact_snapshots=False)
    prefix = [77] * (10 * ps)
    snap = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=10 * ps)
    cache.commit_completed_turn(
        prefix,
        list(range(1, 11)),
        boundary_snapshot=snap,
        release_caller_pins=True,
    )
    extra_h = cache.compute_page_hashes([88] * ps)[0]
    cache.insert_or_pin_page(None, extra_h, 11)
    cache.release_pages([extra_h])
    assert cache.evictable_page_count == 11

    warm_b = prefix + [1, 2, 3]
    plan = plan_pending_admissions_v3(
        [warm_b],
        free_unpinned_pages=0,
        evictable_cached_pages=11,
        active_decode_count=0,
        max_batch_slots_available=2,
        prefix_cache=cache,
        reserved_pages=10,
        page_size=ps,
    )
    assert plan.admitted_indices == []


def test_restore_host_pages_pins_resident_inputs_before_eviction(monkeypatch):
    """_restore_host_pages_if_needed must pin resident ancestors BEFORE bulk eviction so it never evicts its own input."""
    from torad_tpu.engine import executor as runtime
    from torad_tpu.cache.prefix.pages import BoundarySnapshot
    from tests.test_prod_hardening_engine import _engine_for_close
    from tests.test_tiered_kv_manager import make_manager, make_page

    size = runtime.BLOCKSPEC_PAGE_SIZE
    monkeypatch.setattr(runtime.jax, "device_get", lambda tree: tree)
    monkeypatch.setattr(runtime.jax, "device_put", lambda x, *_a, **_k: x)
    with make_manager(use_pinned_host=False) as tier:
        eng = _engine_for_close(runtime, tier)
        eng.global_kv_mode = "int8"
        eng._free_pages = []
        eng._extract_gkv_page_fn = lambda _g, p: (make_page(int(p)).k, make_page(int(p)).v, make_page(int(p)).k_scales, make_page(int(p)).v_scales)
        eng._batch_restore_gkv_pages_fn = lambda g, _p, _b: g
        eng._put_sharded_np_tree = lambda x: x
        eng._sharding_rep = None

        # Prefix A has 2 pages: page 0 is resident in HBM (oldest LRU!), page 1 is offloaded in Tier-2.
        # Unrelated prefix B has 1 page resident in HBM (newer LRU!).
        tok_a = [1] * size + [2] * size + [3]
        h_a = eng.prefix_cache.compute_page_hashes(tok_a)
        snap_a1 = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=2 * size)
        eng.prefix_cache.insert_or_pin_page(None, h_a[0], 1)
        eng.prefix_cache.release_pages([h_a[0]])  # oldest unpinned page!
        tier.insert_page(h_a[1], make_page(2), snapshot=snap_a1, boundary_tokens=2 * size)
        tier.demote_to_host(h_a[1])

        tok_b = [9] * size
        h_b = eng.prefix_cache.compute_page_hashes(tok_b)
        eng.prefix_cache.insert_or_pin_page(None, h_b[0], 3)
        eng.prefix_cache.release_pages([h_b[0]])  # newer unpinned page

        restored = eng._restore_host_pages_if_needed(tok_a, precomputed_hashes=h_a)
        assert restored == 1
        # A's resident ancestor h_a[0] MUST still be in HBM (unrelated h_b[0] evicted instead!).
        assert eng.prefix_cache.get_entry(h_a[0]) is not None
        assert eng.prefix_cache.get_entry(h_a[1]) is not None
        assert eng.prefix_cache.get_entry(h_b[0]) is None


def test_decode_cannot_steal_pages_reserved_for_in_progress_prefill():
    """Growing decode must respect `reserved_prefill_pages()` so an admitted prefill never hits OOM."""
    import pytest
    from torad_tpu.engine import executor as runtime
    from tests.test_prod_hardening_engine import _engine_for_close

    size = runtime.BLOCKSPEC_PAGE_SIZE
    eng = _engine_for_close(runtime, None)
    eng.max_context = 10 * size
    eng.max_pages_per_seq = 10
    eng._reset_quest_page_fn = None
    eng._free_pages = [10, 11]  # Only 2 free pages left, 0 evictable.
    eng.sessions["pf"] = runtime.LiveSession(
        session_id="pf", slot_id=0, prefill_tokens=[1] * (3 * size), page_table=[1]
    )  # Reserves 2 unallocated pages!
    eng.sessions["dec"] = runtime.LiveSession(
        session_id="dec", slot_id=1, token_ids=[2] * size, page_table=[2]
    )
    # Reported as this one session's shortage, so the scheduler pauses it alone.
    with pytest.raises(KVPagePoolExhausted) as starved:
        eng.ensure_pages(eng.sessions["dec"], size + 1, respect_prefill_reservations=True)
    assert starved.value.session_ids == ("dec",)
    # Both reserved pages remain intact for the in-progress prefill!
    assert eng._free_pages == [10, 11]
    eng.ensure_pages(eng.sessions["pf"], 3 * size)
    assert len(eng.sessions["pf"].page_table) == 3


def test_scheduler_defers_only_page_blocked_decoder_without_aborting_batch():
    """When one decoder needs a page reserved for an active prefill, scheduler defers ONLY it and steps peers."""
    from types import SimpleNamespace
    from torad_tpu.engine import executor as runtime
    from torad_tpu.scheduler.loop import (
        AsyncLiveTPUv3Scheduler,
        PackedDecodeStepMeta,
        _ActiveDecode,
        _AsyncOutQueue,
        _PendingRequest,
    )
    from tests.test_prod_hardening_engine import _engine_for_close

    size = runtime.BLOCKSPEC_PAGE_SIZE
    eng = _engine_for_close(runtime, None)
    eng.max_context = 10 * size
    eng.max_pages_per_seq = 10
    eng.draft_depth = 7
    eng._reset_quest_page_fn = None
    eng._free_pages = [10, 11]  # 2 free pages, ALL reserved by in-progress prefill `pf`!
    eng.sessions["pf"] = runtime.LiveSession(
        session_id="pf", slot_id=0, prefill_tokens=[1] * (3 * size), page_table=[1]
    )
    eng.sessions["dec_ok"] = runtime.LiveSession(
        session_id="dec_ok", slot_id=1, token_ids=[2] * (size - 20), page_table=[2]
    )  # 0 new pages needed!
    eng.sessions["dec_blocked"] = runtime.LiveSession(
        session_id="dec_blocked", slot_id=2, token_ids=[3] * size, page_table=[3]
    )  # Needs 1 new page (blocked by `pf`'s 2-page reservation)!

    sched = AsyncLiveTPUv3Scheduler.__new__(AsyncLiveTPUv3Scheduler)
    sched.engine = eng

    def _mk_act(sid: str):
        req = _PendingRequest(
            req_id=sid, prompt_tokens=[1], max_tokens=16, temperature=0.0, top_p=1.0,
            stop_strings=(), out_queue=_AsyncOutQueue(), loop=None,
        )
        return _ActiveDecode(req=req, session_id=sid, next_input_token=5, decoder=None, parser=None)

    act_ok = _mk_act("dec_ok")
    act_blocked = _mk_act("dec_blocked")
    import pytest
    from torad_tpu.scheduler.decode import pack_decode_step

    from torad_tpu.scheduler.delivery import hold_for_thinking
    act_ok.force_plain_step_once = act_blocked.force_plain_step_once = True
    _, _, plain_meta = pack_decode_step(eng, [act_ok, act_blocked], True, pytest.fail, eng.max_context, [])
    ds_kept, pl_kept, deferred = sched._partition_decode_by_page_budget(
        PackedDecodeStepMeta.empty(), plain_meta
    )
    assert ds_kept.acts == []
    assert [a.session_id for a in pl_kept.acts] == ["dec_ok"]
    assert [a.session_id for a in deferred] == ["dec_blocked"]
    assert hold_for_thinking(pl_kept.acts, end_message=2)
    # The deferred request did not execute: it still needs its one plain refresh.
    _, draft, plain = pack_decode_step(eng, deferred, True, pytest.fail, eng.max_context, [])
    assert not draft.acts and plain.acts == [act_blocked]


def test_decoder_starved_by_prefill_reservation_at_dispatch_pauses_alone():
    """A reservation shortage the partition did not foresee pauses only that decoder; its batch steps on."""
    import pytest
    from torad_tpu.engine import executor as runtime
    from torad_tpu.scheduler.loop import (
        AsyncLiveTPUv3Scheduler,
        _ActiveDecode,
        _AsyncOutQueue,
        _PendingRequest,
    )
    from tests.test_prod_hardening_engine import _engine_for_close

    size = runtime.BLOCKSPEC_PAGE_SIZE
    eng = _engine_for_close(runtime, None)
    eng.max_context = 10 * size
    eng.max_pages_per_seq = 10
    eng._reset_quest_page_fn = None
    eng._free_pages = [10, 11]  # 2 free pages, ALL reserved by in-progress prefill `pf`!
    eng.sessions["pf"] = runtime.LiveSession(
        session_id="pf", slot_id=0, prefill_tokens=[1] * (3 * size), page_table=[1]
    )
    eng.sessions["dec_ok"] = runtime.LiveSession(
        session_id="dec_ok", slot_id=1, token_ids=[2] * (size - 20), page_table=[2]
    )
    eng.sessions["dec_blocked"] = runtime.LiveSession(
        session_id="dec_blocked", slot_id=2, token_ids=[3] * size, page_table=[3]
    )

    # The engine names only the starved row, before any device work, and keeps the reservation.
    with pytest.raises(KVPagePoolExhausted) as starved:
        eng.submit_plain_step(["dec_ok", "dec_blocked"], [5, 5])
    assert starved.value.session_ids == ("dec_blocked",)
    assert eng._free_pages == [10, 11]

    sched = AsyncLiveTPUv3Scheduler.__new__(AsyncLiveTPUv3Scheduler)
    sched.engine = eng
    sched._vtc = None
    sched._beat_watchdog = lambda *args, **kwargs: None
    paused: list[str] = []

    class _Preemptor:
        def suspend_active_decode(self, engine, act, *, vtc=None, page_pressure=False):
            paused.append(act.session_id)

    sched._preemptor = _Preemptor()

    def _mk_act(sid: str):
        req = _PendingRequest(
            req_id=sid, prompt_tokens=[1], max_tokens=16, temperature=0.0, top_p=1.0,
            stop_strings=(), out_queue=_AsyncOutQueue(), loop=None,
        )
        return _ActiveDecode(req=req, session_id=sid, next_input_token=5, decoder=None, parser=None)

    group = [_mk_act("dec_ok"), _mk_act("dec_blocked")]
    still_active: list = []
    detok_entries: list = []
    sched._set_aside_page_starved(group, starved.value.session_ids, still_active, detok_entries)
    assert paused == ["dec_blocked"]
    assert [a.session_id for a in still_active] == ["dec_ok"]
    assert detok_entries == []  # Nobody in the batch got an error.


@pytest.mark.parametrize("mode, width", [("plain", 1), ("folded", 1), ("dspark", 8)])
def test_mandatory_batch_allocations_run_before_optional_lookahead(mode, width):
    """Earlier row's optional lookahead must never steal a later row's mandatory page in the same batch."""
    from torad_tpu.engine import executor as runtime
    from tests.test_prod_hardening_engine import _engine_for_close

    size = runtime.BLOCKSPEC_PAGE_SIZE
    eng = _engine_for_close(runtime, None)
    eng.max_context = 10 * size
    eng.max_pages_per_seq = 10
    eng._reset_quest_page_fn = None
    eng._free_pages = [10, 11]  # 2 free pages: 1 reserved for prefill `pf`, 1 unreserved!
    eng.sessions["pf"] = runtime.LiveSession(
        session_id="pf", slot_id=0, prefill_tokens=[1] * (2 * size), page_table=[1]
    )  # 1 reserved page
    # A fits exactly this step. B crosses a page boundary on the last write.
    eng.sessions["row_a"] = runtime.LiveSession(
        session_id="row_a", slot_id=1, token_ids=[2] * (size - width), page_table=[2]
    )
    eng.sessions["row_b"] = runtime.LiveSession(
        session_id="row_b", slot_id=2, token_ids=[3] * (size - width + 1), page_table=[3]
    )
    import numpy as np

    eng._rng = np.random.default_rng(9)
    eng._sharding_rep = None
    eng.adaptive_min_survival = 0.1
    eng.enable_adaptive_verify = False
    eng.draft_depth = 7
    eng.dspark_weights = eng._dspark_arrs = None if mode == "plain" else object()
    # Stop at the device boundary; run real reservation, packing and dispatch selection.
    class Submitted(Exception):
        pass

    def dispatch(*args, **kwargs):
        raise Submitted

    eng._dispatch_dspark_meta = dispatch
    if mode == "plain":
        eng._dispatch_plain_meta = dispatch
    submit = eng.submit_dspark_step if mode == "dspark" else eng.submit_plain_step
    with pytest.raises(Submitted):
        submit(["row_a", "row_b"], [5, 5])

    assert len(eng.sessions["row_b"].page_table) == 2  # Mandatory page satisfied!
    assert len(eng.sessions["row_a"].page_table) == 1  # Optional lookahead cleanly skipped!
    assert eng._free_pages == [10]  # Prefill's reserved page untouched!


def test_heavy_prefill_backlog_uses_cold_tokens_not_total_prompt_length():
    """A warm 80K Claude Code turn in _pending (<= 2048 cold tokens) must not trigger backlog pacing."""
    from collections import deque
    from types import SimpleNamespace

    from torad_tpu.cache.prefix.pages import BoundarySnapshot, V3PagePrefixCache
    from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler, _AsyncOutQueue, _PendingRequest

    ps = 1024
    pc = V3PagePrefixCache(page_size=ps)
    cached_prefix = [7] * (8 * ps)  # 8192 cached tokens (> 2048 warm threshold!)
    hashes = pc.compute_page_hashes(cached_prefix)
    snap = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=len(cached_prefix))
    for i, h in enumerate(hashes):
        pc.insert_or_pin_page(hashes[i - 1] if i else None, h, i + 1, snapshot=(snap if i == len(hashes) - 1 else None))
    pc.release_pages(hashes)

    eng = SimpleNamespace(
        max_slots=8,
        global_kv_pages=64,
        dspark_weights=None,
        prefix_cache=pc,
        tiered_kv=None,
        sessions={},
        _free_pages=list(range(20, 64)),
    )
    tok = SimpleNamespace(decode=lambda ids, **_: " ".join(str(x) for x in ids), get_vocab=lambda: {})
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=8)
    warm_prompt = cached_prefix + [99] * 256  # 8448 total, only 256 cold!
    warm_req = _PendingRequest(
        req_id="warm",
        prompt_tokens=warm_prompt,
        max_tokens=32,
        temperature=1.0,
        top_p=1.0,
        stop_strings=(),
        out_queue=_AsyncOutQueue(),
        loop=None,
        page_hashes=tuple(pc.compute_page_hashes(warm_prompt)),
    )
    sched._pending = deque([warm_req])
    assert not sched._has_heavy_prefill_backlog()

    cold_prompt = [55] * 8192  # 8192 cold tokens (> 4096 threshold!)
    cold_req = _PendingRequest(
        req_id="cold",
        prompt_tokens=cold_prompt,
        max_tokens=32,
        temperature=1.0,
        top_p=1.0,
        stop_strings=(),
        out_queue=_AsyncOutQueue(),
        loop=None,
        page_hashes=tuple(pc.compute_page_hashes(cold_prompt)),
    )
    sched._pending = deque([warm_req, cold_req])
    assert sched._has_heavy_prefill_backlog()


def test_sweep_idle_offload_mirrors_and_demotes_lazy_idle_pages(monkeypatch):
    """Idle HBM pages past idle_offload_ttl_s lazily mirror and demote to Host DDR5 RAM; fresh pages stay."""
    import time

    from torad_tpu.engine import executor as runtime
    from torad_tpu.cache.prefix.pages import BoundarySnapshot
    from tests.test_prod_hardening_engine import _engine_for_close
    from tests.test_tiered_kv_manager import make_manager, make_page

    size = runtime.BLOCKSPEC_PAGE_SIZE
    extracted: list[int] = []

    def extract(_gkv, phys):
        extracted.append(int(phys))
        page = make_page(int(phys))
        return page.k, page.v, page.k_scales, page.v_scales

    monkeypatch.setattr(runtime.jax, "device_get", lambda tree: tree)
    with make_manager(use_pinned_host=False) as tier:
        eng = _engine_for_close(runtime, tier)
        eng.idle_offload_ttl_s = 1800.0
        eng._extract_gkv_page_fn = extract
        eng._free_pages = []

        tokens = [13] * (2 * size)
        hashes = eng.prefix_cache.compute_page_hashes(tokens)
        snap = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=2 * size)
        for idx, h in enumerate(hashes):
            eng.prefix_cache.insert_or_pin_page(
                hashes[idx - 1] if idx else None, h, idx + 1, snapshot=(snap if idx == 1 else None)
            )
        eng.prefix_cache.release_pages(hashes)

        # Fresh sweep (now): nothing idle yet -> 0 demoted, 0 extracted.
        fresh = eng.sweep_idle_offload(now=time.monotonic() + 10.0)
        assert fresh["demoted_to_host"] == 0
        assert extracted == []

        # Idle sweep (+1900s > 1800s): lazily mirrors ancestor-first and demotes both pages to Host DDR5!
        idle = eng.sweep_idle_offload(now=time.monotonic() + 1900.0)
        assert idle["demoted_to_host"] == 2
        assert idle["reclaimed_hbm_pages"] == 2
        assert extracted == [1, 2]
        assert sorted(eng._free_pages) == [1, 2]
        assert tier.get_restore_page(hashes[0]) is not None
        assert tier.get_restore_page(hashes[1]) is not None


def test_starvation_floor_no_longer_clamps_backlog_jobs_to_six_steps():
    """Fast 12ms decode steps under negative credit debt must NOT be interrupted after 6 steps (72ms << 200ms prefill)."""
    from torad_tpu.scheduler.interleave import (
        DEFAULT_BACKLOG_MAX_DECODE_STEPS_WITHOUT_PREFILL,
        DEFAULT_MAX_DECODE_STEPS_WITHOUT_PREFILL,
    )

    assert DEFAULT_BACKLOG_MAX_DECODE_STEPS_WITHOUT_PREFILL >= 18
    assert DEFAULT_MAX_DECODE_STEPS_WITHOUT_PREFILL >= 24

    # Non-heavy backlog with backlog_jobs >= 1: must respect credit debt across > 6 fast decode steps
    guard = PrefillStormGuard()
    guard.record_prefill_slice(0.200, while_decode_active=True)
    allowed_at = None
    for step in range(1, 30):
        guard.record_decode_step(0.012, has_waiting_prefill=True, has_heavy_backlog=False)
        if guard.should_interleave_prefill(
            has_active_decode=True,
            has_heavy_backlog=False,
            backlog_jobs=2,
        ):
            allowed_at = step
            break
    assert allowed_at == DEFAULT_MAX_DECODE_STEPS_WITHOUT_PREFILL
    assert guard.prefill_deferrals >= 15
    # Decode wall time (24 * 12ms = 288ms) vs 200ms prefill -> >= 55% decode share!
    decode_share = guard.total_decode_wall_s / (guard.total_decode_wall_s + guard.total_prefill_wall_s)
    assert decode_share >= 0.55

    # `reset_steps=False` debits credit without clobbering `_decode_steps_since_prefill`, and
    # `update_ema=False` credits decode without polluting `_decode_step_ema_ms`.
    g2 = PrefillStormGuard()
    g2.record_decode_step(0.012, has_waiting_prefill=True)
    assert g2._decode_step_ema_ms is not None and abs(g2._decode_step_ema_ms - 12.0) < 1e-6
    g2.record_prefill_slice(0.180, while_decode_active=True, reset_steps=False)
    assert g2._decode_steps_since_prefill == 1
    assert g2._credit_s < -0.15
    g2.record_decode_step(0.015, has_waiting_prefill=True, update_ema=False)
    assert g2._decode_steps_since_prefill == 2
    assert abs(g2._decode_step_ema_ms - 12.0) < 1e-6


def test_async_pipelined_prefill_shadow_wall_time_attribution_prevents_decode_cliff():
    """Simulate a pipelined TPU engine where `_step_prefill_chunk` returns in 2ms on host while the
    next `materialize()` blocks for 200ms (async prefill shadow) + 12ms (clean decode).

    Verifies the exact fleet-c23 fix:
      1. PrefillStormGuard debits ~200ms to prefill and credits only ~12ms to decode
         (`prefill_deferrals > 0`, `_credit_s < 0` immediately after prefill shadow materializes),
      2. Decode achieves >= 50% wall-time share with uninterrupted lookahead decode streaks
         (not 2-step thrash),
      3. `_decode_step_ema_ms` stays at ~12ms (never poisoned to ~200ms),
      4. `_prefill_planner` and `_storm_guard._cost_model` observe true ~200ms TPU prefill latency,
      5. `wait_until_idle()` is NEVER called (`wait_idle_calls == 0`).
    """
    import time
    from types import SimpleNamespace
    import numpy as np

    from torad_tpu.engine.pipeline import PipelineBatchSignature
    from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler

    PREFILL_TPU_S = 0.200
    PREFILL_HOST_ENQUEUE_S = 0.002
    DECODE_TPU_S = 0.012

    class _DelayedDeviceArray:
        def __init__(self, values: list[int], ready_at: float):
            self._values = np.asarray(values, dtype=np.int32)
            self._ready_at = ready_at

        def __array__(self, dtype=None, copy=None):
            rem = self._ready_at - time.perf_counter()
            if rem > 0.0:
                time.sleep(rem)
            return np.asarray(self._values, dtype=dtype) if dtype is not None else self._values

    class _Sess:
        def __init__(self, sid: str, slot_id: int, toks: list[int]):
            self.session_id = sid
            self.slot_id = slot_id
            self.prefill_tokens = list(toks)
            self.prefill_pos = 0
            self.token_ids: list[int] = []
            self.page_table = [slot_id * 16 + i + 1 for i in range(max(4, (len(toks) + 1023) // 1024 + 2))]
            self.snapshot_target_pages = frozenset()

    class _AsyncPipelinedSimEngine(NoPrefillReservations):
        max_slots = 16
        max_context = 327_680
        dspark_weights = None
        stop_token_ids = (2,)
        draft_depth = 0
        free_page_count = 512

        def __init__(self):
            self.sessions: dict[str, _Sess] = {}
            self._next_slot = 0
            self._tpu_busy_until = 0.0
            self.wait_idle_calls = 0
            self.events: list[str] = []
            self.lookahead_calls = 0
            self.credit_after_first_shadow_samples: list[float] = []

        def _advance_tpu(self, dur_s: float) -> float:
            now = time.perf_counter()
            start = max(now, self._tpu_busy_until)
            self._tpu_busy_until = start + dur_s
            return self._tpu_busy_until

        def begin_prefill(self, sid: str, prompt_tokens: list[int], **_kw):
            slot = self._next_slot
            self._next_slot += 1
            s = _Sess(sid, slot, prompt_tokens)
            self.sessions[sid] = s
            return s

        def prefill_one_chunk(self, sid: str, *, temperature=0.0, top_p=0.95, max_chunk_tokens=None):
            s = self.sessions[sid]
            rem = len(s.prefill_tokens) - s.prefill_pos
            step = min(int(max_chunk_tokens or 2048), rem)
            s.prefill_pos += step
            self.events.append(f"pf:{sid}:{step}")
            if s.prefill_pos >= len(s.prefill_tokens):
                # Final slice transfers `first_tok` via D2H: syncs TPU before returning.
                ready = self._advance_tpu(0.005 if len(s.prefill_tokens) <= 128 else PREFILL_TPU_S)
                wait_rem = ready - time.perf_counter()
                if wait_rem > 0.0:
                    time.sleep(wait_rem)
                s.token_ids = list(s.prefill_tokens)
                s.prefill_tokens = []
                return step, 10
            # Incomplete slice: async TPU enqueue returns in ~2ms while TPU runs for 200ms!
            self._advance_tpu(PREFILL_TPU_S)
            time.sleep(PREFILL_HOST_ENQUEUE_S)
            return step, None

        def submit_plain_step(self, session_ids, input_tokens, temperatures=None, top_ps=None):
            sids = tuple(session_ids)
            temps = tuple(float(t) for t in (temperatures or [0.0] * len(sids)))
            tps = tuple(float(p) for p in (top_ps or [1.0] * len(sids)))
            max_pages = max(len(self.sessions[sid].page_table) for sid in sids)
            pb = max(4, max_pages)
            sig = PipelineBatchSignature(
                mode="plain",
                session_ids=sids,
                temperatures=temps,
                top_ps=tps,
                shared_p=0,
                b_pad=max(1, len(sids)),
                pb=pb,
                verify_q=1,
                stochastic_mode="greedy",
                use_adaptive=False,
            )
            ready = self._advance_tpu(DECODE_TPU_S)
            self.events.append("dec_cold")
            return sig, _DelayedDeviceArray([11] * len(sids), ready), {"step": 0}

        def submit_plain_step_from_meta(self, sig, next_meta_dev):
            self.lookahead_calls += 1
            ready = self._advance_tpu(DECODE_TPU_S)
            self.events.append("dec_la")
            return _DelayedDeviceArray([11] * len(sig.session_ids), ready), {"step": next_meta_dev["step"] + 1}

        def commit_plain_materialized(self, session_ids, input_tokens, emitted_tokens):
            for sid, toks in zip(session_ids, emitted_tokens):
                sess = self.sessions.get(sid)
                if sess is not None:
                    sess.token_ids.extend(int(t) for t in toks)

        def submit_dspark_step(self, session_ids, input_tokens, **_kw):
            raise NotImplementedError

        def submit_dspark_step_from_meta(self, sig, meta_dev):
            raise NotImplementedError

        def commit_dspark_materialized(self, sig, emitted, n_acc, next_meta):
            raise NotImplementedError

        def wait_until_idle(self):
            self.wait_idle_calls += 1

        def close_session(self, sid: str, *, commit_turn: bool = True):
            self.sessions.pop(sid, None)

    tok = SimpleNamespace(
        get_vocab=lambda: {"<eos>": 2},
        decode=lambda ids, **_: " ".join(str(x) for x in ids),
    )
    eng = _AsyncPipelinedSimEngine()
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=8)
    try:
        assert sched._supports_async_pipeline is True
        # Warm decoder running ~75 tokens (~0.9s of clean decode) while a heavy 10K cold prompt prefills
        # across multiple async 200ms slices!
        _, q_dec = sched.submit([1] * 32, max_tokens=75, temperature=0.0, top_p=1.0)
        # Wait until decoder emits its first token and establishes ~12ms clean decode EMA.
        first_item = q_dec.get(timeout=5.0)
        assert first_item is not None
        for _ in range(4):
            nxt = q_dec.get(timeout=5.0)
            assert nxt is not None
        # Zero burst credit right before heavy prefill arrives so pacing kicks in on slice #1.
        sched._storm_guard._credit_s = 0.0

        # Submit a 10,240-token heavy cold prompt (5 x 2048 chunks -> 4 async incomplete 200ms slices + 1 final slice)
        _, q_heavy = sched.submit([7] * 10_240, max_tokens=2, temperature=0.0, top_p=1.0)

        # Observe credit right after the first async prefill slice shadow is attributed:
        observed_negative_credit = False
        dec_done = False
        while not dec_done:
            if sched._storm_guard._credit_s < -0.05:
                observed_negative_credit = True
            it = q_dec.get(timeout=10.0)
            if it is None:
                dec_done = True

        # Snapshot stats right as active decode finishes (before any idle-only prefill tail runs).
        stats = sched._storm_guard.stats()
        ema_ms = sched._storm_guard._decode_step_ema_ms
        lookahead_while_active = eng.lookahead_calls
        events_while_active = list(eng.events)

        # Drain heavy prefill completion
        while q_heavy.get(timeout=10.0) is not None:
            pass

        decode_share = 1.0 - float(stats["prefill_wall_share"])

        # 1. Negative credit debited accurately & prefill deferrals fired!
        assert observed_negative_credit is True, f"Expected negative _credit_s after async prefill shadow, stats={stats}"
        assert int(stats["prefill_deferrals"]) > 0, f"Expected prefill_deferrals > 0, stats={stats}"

        # 2. Decode retains >= 50% wall-time share and runs uninterrupted lookahead streaks (NOT 2-step thrash)!
        assert decode_share >= 0.50, f"Expected decode wall share >= 50%, got {decode_share:.3f} (stats={stats})"
        assert lookahead_while_active >= 30, f"Expected uninterrupted lookahead decode chaining, got {lookahead_while_active}"
        # Check max consecutive decode events between heavy prefill slices >= 10 (vs 2 before fix!)
        heavy_pf_indices = [
            i for i, ev in enumerate(events_while_active) if ev.startswith("pf:") and not ev.endswith(":32")
        ]
        streaks = [
            sum(1 for ev in events_while_active[a + 1 : b] if ev.startswith("dec_"))
            for a, b in zip(heavy_pf_indices[:-1], heavy_pf_indices[1:])
        ]
        assert streaks and max(streaks) >= 10, f"Expected >=10 consecutive decode steps between prefill slices, got streaks={streaks}"

        # 3. Clean decode EMA stays near ~12ms (never poisoned to 200ms!)
        assert ema_ms is not None and 5.0 <= ema_ms <= 35.0, f"Expected clean decode EMA ~12ms, got {ema_ms}"

        # 4. Prefill cost models learned true ~200ms TPU prefill latency (not 2ms host enqueue!)
        observed_pf_ms = sched._storm_guard._cost_model.predict_chunk_ms(2048, 2048, batch_size=1)
        assert observed_pf_ms >= 100.0, f"Expected true TPU prefill latency >= 100ms in cost model, got {observed_pf_ms}"
        planner_ms = sched._prefill_planner.estimate_prefill_ms(2048, 1, prefix_pos=2048)
        assert planner_ms >= 100.0, f"Expected true TPU prefill latency >= 100ms in prefill planner, got {planner_ms}"

        # 5. Zero `wait_until_idle()` stalls on pipelined engine (P1-F preserved!)
        assert eng.wait_idle_calls == 0

        # 6. Multi-chunk 2500-token tool turn (`> 512`, `<= 4096`) is warm for admission/budget,
        #    but does NOT bypass negative leaky-bucket debt until its final `<= 512`-token slice!
        from torad_tpu.scheduler.loop import _AsyncOutQueue, _PendingRequest, _PrefillJob
        from collections import deque

        eng.begin_prefill("tool-2500", [3] * 2500)
        tool_req = _PendingRequest(
            req_id="tool-2500",
            prompt_tokens=[3] * 2500,
            max_tokens=16,
            temperature=0.0,
            top_p=1.0,
            stop_strings=(),
            out_queue=_AsyncOutQueue(),
            loop=None,
        )
        sched._prefilling = deque([_PrefillJob(req=tool_req, session_id="tool-2500", cached_tokens=0)])
        from torad_tpu.scheduler.prefill import interleave_budget

        assert interleave_budget(
            eng, sched._prefilling, active=True, heavy=False, normal=2048, backlog=1024,
            interactive=512, idle=2048, warm_threshold=4096,
        ) == 2048
        assert sched._has_short_warm_waiting_prefill() is False
        eng.sessions["tool-2500"].prefill_pos = 2048  # 452 remaining <= 512
        assert sched._has_short_warm_waiting_prefill() is True
        sched._prefilling.clear()
    finally:
        sched.stop()

