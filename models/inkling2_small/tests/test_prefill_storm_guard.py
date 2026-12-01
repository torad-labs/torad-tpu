"""Unit tests for graceful prefill-storm protection (wall-time pacing, two-lane admission, single-pass selection)."""

from __future__ import annotations

from models.inkling2_small.serving.prefill_storm_guard import (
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

    # Default cap=1 admits ONLY the single shortest heavy cold request (6: 40K) + all warm turns!
    kept_default, deferred_default = filter_two_lane_admission_indices(
        cands,
        cold,
        active_heavy_prefills=0,
        warm_cold_tokens_threshold=2048,
    )
    assert kept_default == [1, 3, 5, 6]
    assert deferred_default == 3

    # With cap=2, shortest 2 heavy (6: 40K, 0: 50K) + all 3 warm (1, 3, 5) admitted; (2, 4) deferred.
    kept, deferred = filter_two_lane_admission_indices(
        cands,
        cold,
        active_heavy_prefills=0,
        max_concurrent_heavy_prefills=2,
        warm_cold_tokens_threshold=2048,
    )
    assert kept == [0, 1, 3, 5, 6]
    assert deferred == 2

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


def test_backlog_mode_accelerates_prefill_drain_and_uses_2048_chunks():
    guard = PrefillStormGuard(
        max_prefill_time_share=0.25,
        backlog_prefill_time_share=0.65,
        min_decode_steps_per_prefill=4,
        max_decode_steps_without_prefill=16,
        backlog_min_decode_steps_per_prefill=2,
        backlog_max_decode_steps_without_prefill=6,
    )
    assert guard.max_concurrent_heavy_prefills == 1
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
    from models.inkling2_small.serving.scheduler import AsyncLiveTPUv3Scheduler

    class _FakeSess:
        def __init__(self, sid: str, tokens: list[int]):
            self.session_id = sid
            self.prefill_tokens = list(tokens)
            self.prefill_pos = 0
            self.token_ids: list[int] = []
            self.snapshot_target_pages: frozenset[int] = frozenset({len(tokens) // 1024})

    class _FakeEngine:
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

        def begin_prefill(self, sid: str, prompt_tokens: list[int]):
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
    eng = _FakeEngine()
    sched = AsyncLiveTPUv3Scheduler(eng, _FakeTok(), use_dspark=False, max_batch_size=8)
    try:
        queues = [
            sched.submit(p, max_tokens=8, temperature=1.0, top_p=0.95)
            for p in prompts
        ]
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
        # Under active decode + queued heavy backlog, prefill uses 2048-token chunks (not throttled to 512)!
        assert 2048 in eng.active_backlog_chunk_caps
    finally:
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
