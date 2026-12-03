"""Failing-first behavioral & integration tests for Work-Soak Scheduler, Singleflight, Adaptive Draft K(B), Warmup, Drafter Negative-ID Safety, & Vision Prefill Hooks."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models.inkling2_small.serving import compile_cache_manifest as manifest_mod
from models.inkling2_small.serving import engine as engine_mod
from models.inkling2_small.serving import prefill_storm_guard as storm_mod
from models.inkling2_small.serving import scheduler as sched_mod
from models.inkling2_small.serving import warmup_planner as warmup_mod
from models.inkling2_small.serving.admission import (
    decompose_engine_page_pool_v3,
    partition_batch_by_sampling_regime_v3,
)
from models.inkling2_small.serving.async_decode_pipeline import make_batch_signature
from models.inkling2_small.serving.prefix_cache import (
    BoundarySnapshot,
    V3PagePrefixCache,
    compute_page_hashes,
)
from models.inkling2_small.serving.prompt_lookup_drafter import PromptLookupIndexV3
from models.inkling2_small.serving.repo_span_drafter import SharedRepoSpanCorpusV3
from models.inkling2_small.serving.scan_pipeline import AsyncBoundarySnapshotter
from models.inkling2_small.serving.session_parking import TurnAwarePrefixCacheV3


# ---------------------------------------------------------------------------
# Fix 1: Prefill Anti-Starvation, Async Reclaim Wakeup, & 2x2048 Chunk Budget
# ---------------------------------------------------------------------------
def test_fix1_decompose_page_pool_drains_async_reclaims_first():
    drained = [0]

    class _Eng:
        def __init__(self):
            self._free_pages = [1, 2]
            self.prefix_cache = SimpleNamespace(evictable_page_count=3)

        def _drain_async_reclaims(self) -> int:
            drained[0] += 1
            if len(self._free_pages) == 2:
                self._free_pages.extend([10, 11, 12, 13])
                return 4
            return 0

    eng = _Eng()
    free_unpinned, evictable = decompose_engine_page_pool_v3(eng)
    assert drained[0] == 1
    assert free_unpinned == 6
    assert evictable == 3


def test_fix1_paused_pending_wakes_during_pipelined_decode_on_reclaim_or_snapshot_or_age():
    sched = sched_mod.AsyncLiveTPUv3Scheduler.__new__(sched_mod.AsyncLiveTPUv3Scheduler)
    sched._inbox = sched_mod.queue.SimpleQueue()
    sched._prefilling = deque()
    sched._storm_guard = storm_mod.PrefillStormGuard()

    parker_stats = {"pending": 1, "completed": 0, "errors": 0}
    snap_stats = {"completed": 5}
    eng = SimpleNamespace(
        _free_pages=[],
        free_page_count=0,
        prefix_cache=SimpleNamespace(evictable_page_count=0),
        _async_turn_parker=SimpleNamespace(
            stats=lambda: dict(parker_stats),
            has_reclaimable=lambda: False,
        ),
        _async_snapshotter=SimpleNamespace(
            completed_seq=5,
            stats=lambda: dict(snap_stats),
        ),
    )
    sched.engine = eng

    req = sched_mod._PendingRequest(
        req_id="r1",
        prompt_tokens=[1] * 4096,
        max_tokens=16,
        temperature=0.0,
        top_p=1.0,
        stop_strings=(),
        out_queue=sched_mod._AsyncOutQueue(),
        loop=None,
        created_at=time.perf_counter(),
    )
    sched._pending = deque([req])
    sched._pending_admission_paused = True
    sched._paused_admission_sig = (0, 0, 0, 5, 0)

    # Initially nothing changed and wait_s < 8.0s -> stays paused
    assert sched._is_prefill_interleave_due() is False

    # Case A: AsyncBoundarySnapshotter completes a snapshot -> wakes immediately!
    eng._async_snapshotter.completed_seq = 6
    snap_stats["completed"] = 6
    assert sched._is_prefill_interleave_due() is True

    # Reset baseline
    sched._paused_admission_sig = (0, 0, 0, 6, 0)
    assert sched._is_prefill_interleave_due() is False

    # Case B: AsyncTurnParker completes a turn park -> wakes immediately!
    parker_stats["completed"] = 1
    assert sched._is_prefill_interleave_due() is True

    # Reset baseline & check max_pending_wait_s <= 8.0s wakeup
    sched._paused_admission_sig = (0, 0, 0, 6, 1)
    assert sched._is_prefill_interleave_due() is False
    req.created_at = time.perf_counter() - 8.5
    assert sched._is_prefill_interleave_due() is True


def test_fix1_per_job_anti_starvation_rescues_non_head_prefilling_jobs():
    # Job 0: 200K deep cold; Job 1: 12K mid-size cold; Jobs 2, 3: newly arrived <= 512 warm turns.
    # Job 0 just got a slice (hol_skips=0, wait=0.1s), while Job 1 has been skipped 4 times (or waited >= 1.5s)!
    sel_skips = storm_mod.choose_prefill_pass_indices(
        [200_000, 12_000, 256, 300],
        has_active_decode=True,
        has_heavy_backlog=True,
        job_hol_skips=[0, 4, 0, 0],
        job_wait_s=[0.1, 0.4, 0.05, 0.05],
        max_hol_skips=4,
        max_job_chunk_wait_s=1.5,
    )
    assert sel_skips.mode == "single_srtf"
    assert sel_skips.indices == (1,)
    assert sel_skips.token_budget >= 2048

    # Also rescues Job 2 (513..2048 warm turn) when wait_s >= 1.5s behind arriving <= 512 coalesced batches!
    sel_wait = storm_mod.choose_prefill_pass_indices(
        [200_000, 1_500, 200, 300],
        has_active_decode=True,
        has_heavy_backlog=True,
        job_hol_skips=[0, 2, 0, 0],
        job_wait_s=[0.2, 1.6, 0.02, 0.02],
        max_hol_skips=4,
        max_job_chunk_wait_s=1.5,
    )
    assert sel_wait.mode == "single_srtf"
    assert sel_wait.indices == (1,)


def test_fix1_heavy_defaults_age_ordering_and_2x2048_interleave_budget():
    assert storm_mod.DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS == 2
    assert storm_mod.DEFAULT_HEAVY_AGING_TAU_S == pytest.approx(6.0)
    assert storm_mod.DEFAULT_HEAVY_MAX_WAIT_S == pytest.approx(8.0)

    # A 180K prompt waiting 8.2s beats fresh 20K and 30K arrivals!
    kept, deferred = storm_mod.filter_two_lane_admission_indices(
        [0, 1, 2],
        [180_000, 20_000, 30_000],
        active_heavy_prefills=0,
        wait_seconds_by_candidate=[8.2, 0.2, 0.1],
    )
    assert kept == [0, 1]
    assert deferred == 1

    # Negative credit debt paces heavy backlog via leaky-bucket share and bounds worst-case starvation to <= 10 decode steps
    guard = storm_mod.PrefillStormGuard()
    guard.record_prefill_slice(1.5, while_decode_active=True)
    guard.record_decode_step(0.030, has_waiting_prefill=True, has_heavy_backlog=True)
    assert guard.should_interleave_prefill(
        has_active_decode=True,
        has_heavy_backlog=True,
        active_decode_count=12,
    ) is False
    # Warm interactive turns (`has_warm_prefill=True`) still bypass heavy credit debt after 1 step!
    assert guard.should_interleave_prefill(
        has_active_decode=True,
        has_warm_prefill=True,
        has_heavy_backlog=True,
        active_decode_count=12,
    ) is True

    # Scheduler dispatches strictly ONE bounded Q=2048 chunk per active-decode interleave so ITL stays smooth!
    chunks_run: list[int] = []
    decode_gate = threading.Event()
    first_decode_entered = threading.Event()

    class _Sess:
        def __init__(self, sid: str, toks: list[int]):
            self.session_id = sid
            self.prefill_tokens = list(toks)
            self.prefill_pos = 0
            self.token_ids: list[int] = []
            self.snapshot_target_pages = frozenset()

    class _Eng:
        max_slots = 16
        max_context = 327_680
        dspark_weights = None
        stop_token_ids = (2,)
        draft_depth = 0
        free_page_count = 512

        def __init__(self):
            self.sessions: dict[str, _Sess] = {}
            self.events: list[str] = []

        def begin_prefill(self, sid: str, prompt_tokens: list[int], **_kw):
            s = _Sess(sid, prompt_tokens)
            self.sessions[sid] = s
            return s

        def prefill_one_chunk(self, sid: str, *, temperature=0.0, top_p=0.95, max_chunk_tokens=None):
            s = self.sessions[sid]
            step = min(2048, int(max_chunk_tokens or 2048), len(s.prefill_tokens) - s.prefill_pos)
            s.prefill_pos += step
            chunks_run.append(step)
            self.events.append(f"pf:{step}")
            if s.prefill_pos >= len(s.prefill_tokens):
                s.token_ids = list(s.prefill_tokens)
                s.prefill_tokens = []
                return step, 10
            return step, None

        def decode_step_plain(self, session_ids, input_tokens, **_kw):
            first_decode_entered.set()
            decode_gate.wait(timeout=5.0)
            self.events.append(f"dec:{len(session_ids)}")
            return [11 for _ in session_ids]

        def wait_until_idle(self):
            self.events.append("wait_idle")

        def close_session(self, sid: str, *, commit_turn: bool = True):
            self.sessions.pop(sid, None)

    tok = SimpleNamespace(get_vocab=lambda: {"<eos>": 2}, decode=lambda ids, **_: "x")
    eng = _Eng()
    sched = sched_mod.AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=16)
    try:
        # Start 1 active decoder and hold its decode_step_plain on `decode_gate` so it CANNOT finish before heavy arrives!
        _, q_dec = sched.submit([1] * 32, max_tokens=20, temperature=0.0, top_p=1.0)
        assert q_dec.get(timeout=2.0) is not None
        assert first_decode_entered.wait(timeout=2.0)
        eng.events.clear()
        # Queue an 8192-token cold prompt while the original decoder is pinned inside decode_step_plain!
        _, q_heavy = sched.submit([7] * 8192, max_tokens=2, temperature=0.0, top_p=1.0)
        decode_gate.set()
        while q_heavy.get(timeout=5.0) is not None:
            pass
        while q_dec.get(timeout=5.0) is not None:
            pass
        # Verify a genuine active-decode interleave bracketed by dec:* on BOTH sides ran strictly ONE bounded 2048 chunk!
        dec_positions = [idx for idx, ev in enumerate(eng.events) if ev.startswith("dec:")]
        assert len(dec_positions) >= 2, f"Expected competing decode steps around interleave, got {eng.events}"
        found_active_one_chunk_window = False
        for d0, d1 in zip(dec_positions[:-1], dec_positions[1:]):
            window = eng.events[d0 + 1 : d1]
            if window == ["pf:2048", "wait_idle"]:
                found_active_one_chunk_window = True
                break
        assert found_active_one_chunk_window, (
            f"Expected ['pf:2048', 'wait_idle'] strictly between two active decode steps, got {eng.events}"
        )
    finally:
        decode_gate.set()
        sched.stop()


# ---------------------------------------------------------------------------
# Fix 2: Singleflight Shared-Prefix Snapshot Race
# ---------------------------------------------------------------------------
def test_fix2_singleflight_holds_follower_until_async_snapshot_publishes():
    ps = 1024
    cache = TurnAwarePrefixCacheV3(page_size=ps, compact_snapshots=False)
    gate = threading.Event()

    def _extract_fn(slots, dkv, sid):
        return ((np.zeros((1, 4), dtype=np.float32),), (np.zeros((1, 4), dtype=np.float32),), None)

    snapper = AsyncBoundarySnapshotter(
        cache,
        extract_fn=_extract_fn,
        before_device_get_hook=lambda: gate.wait(timeout=5.0),
    )
    try:
        shared_prefix = [42] * (3 * ps)
        leader_toks = shared_prefix + [100] * 1500
        follower_toks = shared_prefix + [200] * 300
        l_hashes = tuple(compute_page_hashes(leader_toks, page_size=ps))
        f_hashes = tuple(compute_page_hashes(follower_toks, page_size=ps))

        # Leader reaches 3 * ps and submits async boundary snapshot for page 3 (`l_hashes[2]`),
        # so `l_pos == 3 * ps` (no longer `< 3 * ps`!), while D2H is still blocked on `gate`!
        for i in range(2):
            cache.insert_or_pin_page(l_hashes[i - 1] if i else None, l_hashes[i], i + 1, snapshot=None)
        snapper.submit_boundary_snapshot(
            l_hashes[2],
            slots=None,
            dkv=None,
            slot_id=1,
            boundary_tokens=3 * ps,
            parent_hash=l_hashes[1],
            phys_page=3,
        )
        assert snapper.is_hash_pending(l_hashes[2]) is True
        seq_before = snapper.completed_seq
        assert cache.get_entry(l_hashes[2]).snapshot is None

        # Scheduler singleflight check MUST still hold follower while `is_hash_pending(l_hashes[2])`!
        l_sess = SimpleNamespace(
            prefill_pos=3 * ps,
            prefill_tokens=leader_toks,
            snapshot_target_pages=frozenset({3}),
        )
        eng = SimpleNamespace(
            prefix_cache=cache,
            tiered_kv=None,
            _async_snapshotter=snapper,
            sessions={"sess-leader": l_sess},
        )
        tok = SimpleNamespace(get_vocab=lambda: {}, decode=lambda ids, **_: "")
        sched = sched_mod.AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=8)
        try:
            l_req = sched_mod._PendingRequest(
                req_id="leader",
                prompt_tokens=leader_toks,
                max_tokens=8,
                temperature=0.0,
                top_p=1.0,
                stop_strings=(),
                out_queue=sched_mod._AsyncOutQueue(),
                loop=None,
                page_hashes=l_hashes,
            )
            f_req = sched_mod._PendingRequest(
                req_id="follower",
                prompt_tokens=follower_toks,
                max_tokens=8,
                temperature=0.0,
                top_p=1.0,
                stop_strings=(),
                out_queue=sched_mod._AsyncOutQueue(),
                loop=None,
                page_hashes=f_hashes,
            )
            sched._prefilling = deque([sched_mod._PrefillJob(req=l_req, session_id="sess-leader", cached_tokens=0)])
            kept, held = sched._filter_shared_prefix_singleflight(
                [0], [f_req], {0: len(follower_toks)}, warm_thresh=2048
            )
            assert kept == []
            assert held == 1

            # Now release D2H gate -> snapshot attaches to cache BEFORE `completed_seq` increments!
            gate.set()
            snapper.flush(timeout=3.0)
            assert snapper.is_hash_pending(l_hashes[2]) is False
            assert snapper.completed_seq > seq_before
            assert cache.get_entry(l_hashes[2]).snapshot is not None

            # Fresh cold estimate on follower MUST immediately see 300 cold tokens (not stale 3372!)
            f_req.last_estimated_cold_tokens = len(follower_toks)
            est_after = sched._estimate_pending_cold_tokens(f_req)
            assert est_after == 300
        finally:
            sched.stop()
    finally:
        gate.set()
        snapper.close()


# ---------------------------------------------------------------------------
# Fix 3: Batch-Adaptive draft_k_for_batch(b_pad) & Single-Sweep Mixed Sampling
# ---------------------------------------------------------------------------
def test_fix3_batch_adaptive_draft_depths_and_unified_mixed_sampling(monkeypatch):
    monkeypatch.delenv("TORAD_TPU_BATCH_DRAFT_DEPTHS", raising=False)
    from models.inkling2_small.tests.test_warmup_planner import _dispatch_engine, _fake_program

    eng, caches = _dispatch_engine(max_slots=32, max_context=8192, dspark=True, prefix_cache=False)
    eng._init_batch_draft_depths(None)

    assert hasattr(engine_mod, "V3PagedEngine")
    assert hasattr(sched_mod, "V3ContinuousScheduler")
    assert eng.draft_k_for_batch(1) == 7
    assert eng.draft_k_for_batch(2) == 7
    assert eng.draft_k_for_batch(4) == 7
    assert eng.draft_k_for_batch(8) == 7
    assert eng.draft_k_for_batch(12) == 7
    assert eng.draft_k_for_batch(16) == 7
    assert eng.draft_k_for_batch(24) == 4
    assert eng.draft_k_for_batch(32) == 4
    assert eng.verify_q_for_batch(1) == 8
    assert eng.verify_q_for_batch(8) == 8
    assert eng.verify_q_for_batch(16) == 8
    assert eng.verify_q_for_batch(32) == 5

    # Env override check
    monkeypatch.setenv("TORAD_TPU_BATCH_DRAFT_DEPTHS", "1:7,2:5,4:4,8:3,16:2,32:1")
    eng._init_batch_draft_depths(None)
    assert eng.draft_k_for_batch(2) == 5
    assert eng.verify_q_for_batch(2) == 6
    assert eng.draft_k_for_batch(32) == 1
    assert eng.verify_q_for_batch(32) == 2

    # Restore default adaptive schedule & exercise REAL _get_fused_dspark_fn + _unpack_dspark_step_device_arrays
    # + _advance_dspark_meta_on_device across B=4 (Q=8) -> B=8 (Q=4) -> B=32 (Q=3) transitions!
    monkeypatch.delenv("TORAD_TPU_BATCH_DRAFT_DEPTHS", raising=False)
    eng._init_batch_draft_depths(None)
    eng.mesh = object()
    eng.stop_token_ids = (2,)
    eng.num_layers = 48
    eng.experts_per_chip = 64
    eng.global_kv_mode = "hybrid_int4"
    eng.ici_wire_mode = "bf16"
    eng.shard_post_conv = True
    eng.quest_top_k_pages = None
    eng.weights = SimpleNamespace(
        group_size=128,
        log_scale_floor=-10.0,
        log_scale_alpha=1.0,
        situ_beta=1.0,
        situ_linear_beta=1.0,
        qk_clip=0.0,
        rel_clip=0.0,
        route_scale=1.0,
        final_logit_softcapping=0.0,
        unpadded_vocab_size=131072,
    )
    eng.dspark_weights = SimpleNamespace(
        rope_freq_base=10000.0,
        sliding_window=1024,
        final_logit_softcapping=0.0,
        unpadded_vocab_size=131072,
    )
    eng._fused_dspark_fns = {}
    eng._compile_once = engine_mod.LiveTPUv3Engine._compile_once.__get__(eng, engine_mod.LiveTPUv3Engine)

    lowered_draft_ks: dict[int, int] = {}

    def _real_meta_step_builder(mesh, **kw):
        dk_built = int(kw["draft_depth"])
        vq_built = dk_built + 1

        def _step_fn(*args):
            if np.ndim(args[-1]) == 0:
                gkv, slots, dw, dkv, packed_meta, anchor_only = (
                    args[-6], args[-5], args[-4], args[-3], args[-2], bool(np.asarray(args[-1]))
                )
            else:
                gkv, slots, dw, dkv, packed_meta, anchor_only = (
                    args[-5], args[-4], args[-3], args[-2], args[-1], False
                )
            pm = jnp.asarray(packed_meta, dtype=jnp.int32)
            # Validate `packed_meta` column layout against `vq_built` (derived from `_get_fused_dspark_fn`'s `draft_depth`!):
            # if `_get_fused_dspark_fn` passed global `draft_depth=7` instead of `dk_built`, `pm.shape[1]` mismatches!
            _, expected_hdr = engine_mod.dspark_meta_layout(vq_built)
            assert pm.shape[1] == expected_hdr + eng.PAGE_BUCKETS[0], (
                f"Expected packed_meta width {expected_hdr + eng.PAGE_BUCKETS[0]} for vq={vq_built}, got {pm.shape[1]}"
            )
            bsz = int(pm.shape[0])
            lowered_draft_ks[bsz] = dk_built
            valid_b = pm[:, 3] != 0
            # Simulate rejection on odd rows (accept 1 token) and multi-token accept on even rows (`min(3, vq_built)`)!
            even_mask = (jnp.arange(bsz, dtype=jnp.int32) % 2) == 0
            n_acc = (
                jnp.ones((bsz,), dtype=jnp.int32)
                if anchor_only
                else jnp.where(valid_b, jnp.where(even_mask, jnp.int32(min(3, vq_built)), jnp.int32(1)), jnp.int32(1))
            )
            base_tok = jnp.arange(1, vq_built + 1, dtype=jnp.int32)[None, :] + (jnp.arange(bsz, dtype=jnp.int32)[:, None] * 10)
            emitted = jnp.where(valid_b[:, None], base_tok, jnp.int32(0))
            next_meta = engine_mod.advance_dspark_meta_on_device(
                pm,
                emitted,
                n_acc,
                verify_q=vq_built,
                page_size=engine_mod.BLOCKSPEC_PAGE_SIZE,
            )
            return gkv, slots, dkv, emitted, n_acc, next_meta

        _step_fn.lower = lambda *a: SimpleNamespace(compile=lambda: (lambda *ca: _step_fn(*ca[len(eng._w_common) :])))
        return _step_fn

    monkeypatch.setattr(engine_mod, "_make_fused_dspark_step_fn", _real_meta_step_builder)
    eng._free_pages = list(range(1, 256))
    for i in range(28):
        sid = f"s{i}"
        # Put s0 near the 1024-token page boundary (`1022`) to exercise cross-page lookahead advance too!
        init_len = 1022 if i == 0 else 64
        pt = [i * 2 + 1, i * 2 + 2]
        eng.sessions[sid] = engine_mod.LiveSession(session_id=sid, slot_id=i + 1, token_ids=[1] * init_len, page_table=pt)

    # Consecutive bucket transitions: B=4 (expected Q=8) -> B=8 (expected Q=8) -> B=16 (expected Q=8) -> B=28->32 (expected Q=5)
    expected_bucket_widths = [
        (4, 4, 7, 8),
        (8, 8, 7, 8),
        (16, 16, 7, 8),
        (28, 32, 4, 5),
    ]
    for n_live, exp_b_pad, exp_dk, exp_vq in expected_bucket_widths:
        sids = [f"s{i}" for i in range(n_live)]
        ancs = [2] * n_live
        sig, em_dev, na_dev, next_meta_dev = eng.submit_dspark_step(sids, ancs)
        assert sig.b_pad == exp_b_pad
        assert sig.verify_q == exp_vq
        assert lowered_draft_ks[exp_b_pad] == exp_dk
        assert em_dev.shape == (exp_b_pad, exp_vq)
        em_np = np.asarray(em_dev)
        na_np = np.asarray(na_dev)
        emitted_tuples = [tuple(int(x) for x in em_np[r, : int(na_np[r])]) for r in range(n_live)]
        eng.commit_dspark_materialized(sids, ancs, emitted_tuples)
        # Also verify lookahead chain at this bucket width via `submit_dspark_step_from_meta`!
        em_dev2, na_dev2, _ = eng.submit_dspark_step_from_meta(sig, next_meta_dev)
        assert em_dev2.shape == (exp_b_pad, exp_vq)
        # Even rows accepted min(3, exp_vq) tokens; odd rows rejected after 1 token!
        assert len(emitted_tuples[0]) == min(3, exp_vq)
        assert len(emitted_tuples[1]) == 1

    bstats = eng.dspark_bucket_stats()
    assert bstats["4"]["draft_k"] == 7 and bstats["4"]["steps"] >= 1
    assert bstats["8"]["draft_k"] == 7 and bstats["8"]["steps"] >= 1
    assert bstats["16"]["draft_k"] == 7 and bstats["16"]["steps"] >= 1
    assert bstats["32"]["draft_k"] == 4 and bstats["32"]["steps"] >= 1

    # F1: Mixed sampling regime partitioning
    # (a) greedy + top_p < 1.0 unifies into ONE "top_p" group (greedy is 100% exact inside top-256!)
    greedy_and_top_p = [
        SimpleNamespace(temperature=0.0, top_p=1.0),
        SimpleNamespace(temperature=0.8, top_p=0.95),
        SimpleNamespace(temperature=0.0, top_p=0.95),
        SimpleNamespace(temperature=0.7, top_p=0.9),
        SimpleNamespace(temperature=0.0, top_p=1.0),
        SimpleNamespace(temperature=0.0, top_p=1.0),
        SimpleNamespace(temperature=0.0, top_p=1.0),
        SimpleNamespace(temperature=0.0, top_p=1.0),
    ]
    part_gtp = partition_batch_by_sampling_regime_v3(greedy_and_top_p)
    assert part_gtp.was_split is False
    assert len(part_gtp.groups) == 1
    assert part_gtp.groups[0].stochastic_mode == "top_p"

    # (b) greedy + stochastic full_vocab (temp > 0, top_p == 1.0) unifies into ONE "full_vocab" group!
    greedy_and_full = [
        SimpleNamespace(temperature=0.0, top_p=0.95),
        SimpleNamespace(temperature=0.8, top_p=1.0),
        SimpleNamespace(temperature=0.0, top_p=1.0),
        SimpleNamespace(temperature=0.6, top_p=1.0),
    ]
    part_gf = partition_batch_by_sampling_regime_v3(greedy_and_full)
    assert part_gf.was_split is False
    assert len(part_gf.groups) == 1
    assert part_gf.groups[0].stochastic_mode == "full_vocab"

    # (c) Simultaneous stochastic full_vocab (temp=1.0, top_p=1.0) AND stochastic top_p (temp=0.8, top_p=0.95)
    # MUST ALWAYS split into ("full_vocab", ...) and ("top_p", ...) even at B=4 and B=8 so the
    # full-vocab row's support beyond top-256 is NEVER truncated!
    for mixed_conflict in (
        [
            SimpleNamespace(temperature=0.0, top_p=1.0),
            SimpleNamespace(temperature=1.0, top_p=1.0),
            SimpleNamespace(temperature=0.8, top_p=0.95),
            SimpleNamespace(temperature=0.0, top_p=0.95),
        ],
        [
            SimpleNamespace(temperature=0.0, top_p=1.0),
            SimpleNamespace(temperature=0.6, top_p=1.0),
            SimpleNamespace(temperature=0.8, top_p=0.95),
            SimpleNamespace(temperature=0.0, top_p=0.95),
            SimpleNamespace(temperature=0.0, top_p=1.0),
            SimpleNamespace(temperature=0.7, top_p=1.0),
            SimpleNamespace(temperature=0.0, top_p=1.0),
            SimpleNamespace(temperature=0.0, top_p=1.0),
        ],
    ):
        part_conflict = partition_batch_by_sampling_regime_v3(mixed_conflict)
        assert part_conflict.was_split is True
        assert len(part_conflict.groups) == 2
        modes_by_grp = {g.stochastic_mode: g for g in part_conflict.groups}
        assert set(modes_by_grp) == {"full_vocab", "top_p"}
        # Every stochastic full_vocab item MUST land in the "full_vocab" group, NEVER in "top_p"!
        for idx in modes_by_grp["top_p"].indices:
            it = mixed_conflict[idx]
            assert not (it.temperature > 1e-5 and it.top_p >= 1.0 - 1e-6)


# ---------------------------------------------------------------------------
# Fix 4: Zero Live _exec_lock XLA Compiles (Commit Pairing + Batched Fallback)
# ---------------------------------------------------------------------------
def test_fix4_prefill_commit_pairing_and_batched_unwarm_fallback():
    from models.inkling2_small.tests.test_warmup_planner import _dispatch_engine, _fake_program

    eng, caches = _dispatch_engine(max_slots=8, max_context=8192, dspark=True, prefix_cache=True)
    names = {id(cache): name for name, cache in caches.items()}
    live_compiles: list[tuple[str, Any]] = []

    def _compile_once(cache, key, lower, executor=None, shape_desc=None):
        if executor is None:
            live_compiles.append((names[id(cache)], key))
        prog = cache[key] = _fake_program(names[id(cache)], key)
        return prog, True

    eng._compile_once = _compile_once
    eng.warmup_shapes(tier="essential", run_dummy_exec=False, max_compile_workers=1)

    # 1. Essential MUST already include "top_p" for B=1 and B=8!
    warm_dspark_modes = {(k[0], k[2]) for k in caches["dspark_decode"]}
    assert (1, "top_p") in warm_dspark_modes
    assert (8, "top_p") in warm_dspark_modes

    # 2. Simulate partial wave where (True, 1, 512, ...) is in _prefill_compiled, WITHOUT (1, 512) in _prefill_commit_compiled:
    pb = eng.PAGE_BUCKETS[0]
    caches["prefill"][(True, 1, 512, pb, "last", True)] = _fake_program("prefill", (True, 1, 512, pb, "last", True))
    assert (1, 512) not in caches["prefill_commit"]

    eng._free_pages = list(range(1, 64))
    s1 = engine_mod.LiveSession(session_id="u1", slot_id=1, prefill_tokens=[1] * 300)
    eng.sessions["u1"] = s1
    eng._ensure_pages(s1, 300)
    eng.prefill_one_chunk("u1")
    # Must have padded up to Q=2048 (which HAS both prefill & prefill_commit warm) -> ZERO live compiles!
    assert live_compiles == []

    # 3. Before B=4 coalesced shapes finish warming, prefill_batched_chunks MUST fall back to prefill_one_chunk!
    eng.sessions = {}
    eng._free_pages = list(range(1, 64))
    for i in range(3):
        sid = f"w{i}"
        s = engine_mod.LiveSession(session_id=sid, slot_id=i + 1, prefill_tokens=[2] * 200)
        eng.sessions[sid] = s
        eng._ensure_pages(s, 200)
    out = eng.prefill_batched_chunks(["w0", "w1", "w2"], temperatures=[0.0, 0.7, 1.0], top_ps=[1.0, 0.95, 1.0])
    assert len(out) == 3
    assert all(first is not None for _, first in out)
    assert live_compiles == []


# ---------------------------------------------------------------------------
# Fix 5: Cached HBM Telemetry, Repo-Span Lock Skip, Tail-32K PLD, & Negative Vision IDs
# ---------------------------------------------------------------------------
def test_fix5_negative_vision_tokens_safe_in_pld_and_repo_span_and_lock_free_empty_corpus():
    # Negative int32 vision token span [-2_147_483_648 .. -1024] interspersed with positive text tokens
    vis_span = [-2_147_483_648, -2_147_483_647, -500_000, -1024]
    tokens = [10, 20, 30, 40, 50] + vis_span + [60, 70, 80, 10, 20, 30, 40, 50]

    pld = PromptLookupIndexV3()
    pld.build(tokens)  # Must NOT raise OverflowError on uint64!
    pld.append_tokens([-2048, -2047, 90, 91, 92])

    # Continuation after [10, 20, 30, 40, 50] hits vis_span at index 5 -> MUST stop before negative vision token!
    prop_vis = pld.propose_continuation([10, 20, 30, 40, 50], draft_k=7)
    assert all(t >= 0 for t in prop_vis.tokens[: prop_vis.valid_len])
    assert prop_vis.valid_len == 0

    # Positive continuation after [60, 70, 80] proposes [10, 20, 30, 40, 50] cleanly (stops before appended -2048!)
    prop_txt = pld.propose_continuation([60, 70, 80], draft_k=7)
    assert prop_txt.valid_len == 5
    assert prop_txt.tokens[:5] == (10, 20, 30, 40, 50)

    # Tail containing negative vision tokens never proposes garbage
    assert pld.propose_continuation([-2048, -2047, 90], draft_k=4).valid_len == 0

    # SharedRepoSpanCorpusV3: fast has_tenants property + negative token safety
    corpus = SharedRepoSpanCorpusV3(chunk_size=32, overlap=8)
    assert corpus.has_tenants is False
    corpus.ingest_tokens("tenant_v", [100 + i for i in range(12)] + vis_span + [300 + i for i in range(20)])
    assert corpus.has_tenants is True
    r_prop = corpus.propose_continuation("tenant_v", [300 + i for i in range(8)], draft_k=4)
    assert r_prop.valid_len == 4
    assert r_prop.tokens[:4] == (308, 309, 310, 311)
    # Match right before vis_span truncates before negative tokens
    r_before_vis = corpus.propose_continuation("tenant_v", [100 + i for i in range(4, 12)], draft_k=4)
    assert all(t >= 0 for t in r_before_vis.tokens[: r_before_vis.valid_len])
    assert r_before_vis.valid_len == 0


# ---------------------------------------------------------------------------
# Fix 6: vision_spans / vision_embd Prefill Hook & HBM Vision Byte Accounting
# ---------------------------------------------------------------------------
def test_fix6_vision_embd_bypasses_token_embd_norm_and_budget_subtracts_vision_bytes():
    # 1. HBM budget subtracts vision_bytes_per_chip when supplied
    gib = 1024**3
    dev = SimpleNamespace(memory_stats=lambda: {"bytes_limit": int(95.0 * gib), "bytes_in_use": int(75.0 * gib)})
    b0 = sched_mod.compute_v3_hbm_kv_budget([dev], vision_bytes_per_chip=0)
    b_vis = sched_mod.compute_v3_hbm_kv_budget([dev], vision_bytes_per_chip=512 * 1024**2)
    assert b0["available_kv_bytes"] - b_vis["available_kv_bytes"] == 512 * 1024**2

    # 2. Scheduler submit -> begin_prefill propagates vision_spans & precomputed_page_hashes
    captured_bp: dict[str, Any] = {}

    class _VisEng:
        max_slots = 4
        max_context = 8192
        dspark_weights = None
        stop_token_ids = (2,)
        draft_depth = 0
        prefix_cache = V3PagePrefixCache(page_size=1024)

        def __init__(self):
            self.sessions: dict[str, Any] = {}

        def begin_prefill(
            self,
            sid: str,
            prompt_tokens: list[int],
            *,
            tenant_id: str = "default",
            precomputed_hashes=None,
            vision_spans=(),
        ):
            captured_bp["hashes"] = tuple(precomputed_hashes or ())
            captured_bp["vision_spans"] = tuple(vision_spans)
            s = SimpleNamespace(
                session_id=sid,
                prefill_tokens=list(prompt_tokens),
                prefill_pos=0,
                token_ids=[],
                vision_spans=tuple(vision_spans),
                snapshot_target_pages=frozenset(),
            )
            self.sessions[sid] = s
            return s

        def prefill_one_chunk(self, sid: str, **_kw):
            s = self.sessions[sid]
            n = len(s.prefill_tokens)
            s.prefill_pos = n
            s.token_ids = list(s.prefill_tokens)
            s.prefill_tokens = []
            return n, 2

        def close_session(self, sid: str, *, commit_turn: bool = True):
            self.sessions.pop(sid, None)

    tok = SimpleNamespace(get_vocab=lambda: {"<eos>": 2}, decode=lambda ids, **_: "")
    v_eng = _VisEng()
    sched = sched_mod.V3ContinuousScheduler(v_eng, tok, use_dspark=False, max_batch_size=4)
    try:
        emb = np.ones((2, 4608), dtype=np.float32) * 3.25
        v_spans = ((1, 3, emb),)
        fake_hashes = (b"h" * 32,)
        _, out_q = sched.submit(
            [10, -2000, -1999, 20] + [30] * 1024,
            max_tokens=2,
            temperature=0.0,
            top_p=1.0,
            vision_spans=v_spans,
            precomputed_page_hashes=fake_hashes,
        )
        while out_q.get(timeout=3.0) is not None:
            pass
        assert captured_bp["hashes"] == fake_hashes
        assert len(captured_bp["vision_spans"]) == 1
        assert captured_bp["vision_spans"][0][:2] == (1, 3)
    finally:
        sched.stop()

    # 3. Verify chunk vision slice assembly & _target_forward_core exact token_embd_norm bypass semantics
    tok_ids = jnp.asarray([[5, -2000, -1999, 6]], dtype=jnp.int32)
    token_embd = jnp.arange(16 * 8, dtype=jnp.float32).reshape(16, 8).astype(jnp.bfloat16)
    token_embd_norm = jnp.full((8,), 2.0, dtype=jnp.float32)
    vis_embd = jnp.full((1, 4, 8), 7.5, dtype=jnp.bfloat16)

    cur = engine_mod._embed_tokens_with_optional_vision(
        tok_ids,
        token_embd,
        token_embd_norm,
        v_start=0,
        v_loc=16,
        psum_fn=lambda x: x,
        vision_embd=vis_embd,
    )
    # Positions 1 & 2 (tok_ids < 0) MUST equal vis_embd (7.5 bf16) WITHOUT RMSNorm!
    np.testing.assert_allclose(np.asarray(cur[0, 1], dtype=np.float32), 7.5, rtol=1e-2)
    np.testing.assert_allclose(np.asarray(cur[0, 2], dtype=np.float32), 7.5, rtol=1e-2)
    # Positions 0 & 3 (tok_ids >= 0) MUST equal _rms_norm(token_embd[tok], token_embd_norm)!
    expected_0 = engine_mod._rms_norm(token_embd[5:6][None, :, :], token_embd_norm)[0, 0]
    np.testing.assert_allclose(np.asarray(cur[0, 0], dtype=np.float32), np.asarray(expected_0, dtype=np.float32), rtol=1e-3)


def test_fix5_cached_hbm_and_tail_32k_pld_cap_and_scheduler_metrics_snapshot():
    from models.inkling2_small.tests.test_warmup_planner import _dispatch_engine

    eng, _ = _dispatch_engine(max_slots=8, max_context=131072, dspark=True, prefix_cache=False)
    calls = [0]

    def _mem_stats():
        calls[0] += 1
        return {"bytes_in_use": int(78.5 * (1024**3)), "bytes_limit": int(95.73 * (1024**3))}

    eng.devices = [SimpleNamespace(memory_stats=_mem_stats, platform="cpu")]
    eng._cached_chip0_hbm_gib = 0.0
    eng._cached_chip0_hbm_ts = 0.0

    # Refresh once on background/scheduler thread -> 1 call
    val = eng.maybe_refresh_cached_hbm(min_interval_s=2.0)
    assert val == pytest.approx(78.5, abs=0.01)
    assert calls[0] == 1

    # 100 rapid HTTP /health reads via cached_chip0_hbm_gib() -> ZERO memory_stats() calls!
    for _ in range(100):
        assert eng.cached_chip0_hbm_gib() == pytest.approx(78.5, abs=0.01)
    assert calls[0] == 1

    # Tail-32768 PLD cap when dspark_weights is present & len(token_ids) > 32768
    eng._pld_arbiter = engine_mod.HybridDraftArbiterV3()
    eng.repo_span_corpus = SharedRepoSpanCorpusV3()
    eng.pld_proposals_total = 0
    eng.pld_tokens_proposed = 0
    eng.repo_span_hits = 0
    big_toks = list(range(100, 100 + 60_000)) + [701, 702, 703, 704, 888, 701, 702, 703]
    eng.sessions["long"] = engine_mod.LiveSession(session_id="long", slot_id=1, token_ids=big_toks)
    props = eng.propose_pld_batch(["long"], [704])
    assert eng.sessions["long"].pld_index.token_count == 32768
    assert props[0].valid_len >= 1
    assert props[0].tokens[0] == 888

    # Scheduler metrics_snapshot includes dspark_bucket_stats
    eng._init_batch_draft_depths(None)
    eng._record_dspark_bucket_step(1, 7, [(10, 11, 12)], step_ms=18.5)
    tok = SimpleNamespace(get_vocab=lambda: {}, decode=lambda ids, **_: "")
    sched = sched_mod.V3ContinuousScheduler(eng, tok, use_dspark=True, max_batch_size=8)
    try:
        ms = sched.metrics_snapshot()
        assert "dspark_bucket_stats" in ms
        assert ms["dspark_bucket_stats"]["1"]["draft_k"] == 7
        assert ms["dspark_bucket_stats"]["1"]["emitted_tokens"] == 3
    finally:
        sched.stop()


# ---------------------------------------------------------------------------
# Cross-Review F2, F3, F4, F5 Regression Tests
# ---------------------------------------------------------------------------
def test_cross_review_f2_vision_prefill_warmup_and_warm_shape_padding():
    from models.inkling2_small.tests.test_warmup_planner import _dispatch_engine, _fake_program

    eng, caches = _dispatch_engine(max_slots=8, max_context=8192, dspark=True, prefix_cache=True)
    eng.vision_encoder = object()
    names = {id(cache): name for name, cache in caches.items()}
    live_compiles: list[tuple[str, Any]] = []

    def _compile_once(cache, key, lower, executor=None, shape_desc=None):
        if executor is None:
            live_compiles.append((names[id(cache)], key))
        prog = cache[key] = _fake_program(names[id(cache)], key)
        return prog, True

    eng._compile_once = _compile_once
    eng.warmup_shapes(tier="essential", run_dummy_exec=False, max_compile_workers=1)

    pb = eng.PAGE_BUCKETS[0]
    # Essential warmup with vision_encoder present MUST warm (True, 1, 2048, pb, "last", True, "vision")!
    assert (True, 1, 2048, pb, "last", True, "vision") in caches["prefill"]
    # Even if text Q=512 + commit (1, 512) are warm, vision Q=512 is NOT warm yet!
    caches["prefill"][(True, 1, 512, pb, "last", True)] = _fake_program("prefill", (True, 1, 512, pb, "last", True))
    caches["prefill_commit"][(1, 512)] = _fake_program("prefill_commit", (1, 512))
    assert eng._is_prefill_shape_warm(1, 512, pb, has_vision=False) is True
    assert eng._is_prefill_shape_warm(1, 512, pb, has_vision=True) is False

    # Running a 300-token image prefill chunk MUST pad up to warmed Q=2048 "vision" -> ZERO live compiles!
    eng._free_pages = list(range(1, 64))
    emb = np.ones((4, eng.HIDDEN_SIZE if hasattr(eng, "HIDDEN_SIZE") else 4608), dtype=np.float32)
    s_vis = engine_mod.LiveSession(
        session_id="vis1",
        slot_id=1,
        prefill_tokens=[10] * 10 + [-2000, -1999, -1998, -1997] + [20] * 286,
        vision_spans=((10, 14, emb),),
    )
    eng.sessions["vis1"] = s_vis
    eng._ensure_pages(s_vis, 300)
    cn, ftok = eng.prefill_one_chunk("vis1")
    assert cn == 300
    assert ftok is not None
    assert live_compiles == []

    # Explicit warmup_vision_prefill helper warms requested Q buckets cleanly
    res_vis = eng.warmup_vision_prefill(q_lens=(512,), max_compile_workers=1, run_dummy_exec=False)
    assert res_vis["compiled"] >= 1
    assert eng._is_prefill_shape_warm(1, 512, pb, has_vision=True) is True


def test_cross_review_f3_page_starved_filter_fixed_point_verify_q():
    # 0 unreserved pages (`free=2, reserved_pf=2`).
    # 8 decoders each have 1 allocated 1024-token page:
    #   - 4 rows at len=1021 (need 2nd page at Q=4)
    #   - 4 rows at len=1017 (fit at B=8 Q=4 since 1017+4 <= 1024, but NEED 2nd page at B=4 Q=8 since 1017+8 = 1025 > 1024!)
    sessions = {}
    acts = []
    for i in range(8):
        sid = f"dec-{i}"
        tok_len = 1021 if i < 4 else 1017
        sessions[sid] = SimpleNamespace(session_id=sid, token_ids=[1] * tok_len, page_table=[i + 1])
        req = SimpleNamespace(req_id=f"r{i}", temperature=0.0, top_p=1.0)
        acts.append(
            sched_mod._ActiveDecode(
                req=req,
                session_id=sid,
                next_input_token=5,
                decoder=SimpleNamespace(),
                parser=SimpleNamespace(),
            )
        )

    eng = SimpleNamespace(
        max_slots=16,
        max_context=32768,
        dspark_weights=object(),
        draft_depth=7,
        stop_token_ids=(2,),
        _free_pages=[100, 101],
        prefix_cache=None,
        sessions=sessions,
        _reserved_prefill_pages=lambda: 2,
        verify_q_for_batch=lambda b: 8 if b <= 4 else 4,
    )
    tok = SimpleNamespace(get_vocab=lambda: {}, decode=lambda ids, **_: "")
    sched = sched_mod.AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=True, max_batch_size=16)
    try:
        ds_meta = sched_mod.PackedDecodeStepMeta(
            acts=acts,
            session_ids=[a.session_id for a in acts],
            input_tokens=[5] * 8,
            temperatures=[0.0] * 8,
            top_ps=[1.0] * 8,
            has_stochastic=False,
        )
        ds_kept, pl_kept, deferred = sched._partition_decode_by_page_budget(
            ds_meta, sched_mod.PackedDecodeStepMeta.empty()
        )
        assert ds_kept.acts == []
        assert len(deferred) == 8
    finally:
        sched.stop()


def test_cross_review_f4_rejected_or_failed_leader_does_not_leave_follower_paused():
    cache = TurnAwarePrefixCacheV3(page_size=1024)
    shared = [55] * 3072
    leader_toks = shared + [1] * 500
    follower_toks = shared + [2] * 500
    l_hashes = tuple(compute_page_hashes(leader_toks, page_size=1024))
    f_hashes = tuple(compute_page_hashes(follower_toks, page_size=1024))

    class _Eng:
        max_slots = 4
        max_context = 16384
        dspark_weights = None
        stop_token_ids = (2,)
        draft_depth = 0
        prefix_cache = cache

        def __init__(self):
            self._free_pages = list(range(1, 64))
            self.sessions: dict[str, Any] = {}

        def begin_prefill(self, sid: str, prompt_tokens: list[int], **_kw):
            s = SimpleNamespace(
                session_id=sid,
                prefill_tokens=list(prompt_tokens),
                prefill_pos=0,
                token_ids=[],
                page_table=[self._free_pages.pop() for _ in range(4)],
                snapshot_target_pages=frozenset({3}),
            )
            self.sessions[sid] = s
            return s

        def close_session(self, sid: str, *, commit_turn: bool = True):
            s = self.sessions.pop(sid, None)
            if s is not None:
                self._free_pages.extend(s.page_table)

    tok = SimpleNamespace(get_vocab=lambda: {"<eos>": 2}, decode=lambda ids, **_: "")
    eng = _Eng()
    sched = sched_mod.AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=4)
    sched.stop()  # Drive `_admit_pending()` deterministically without background thread race!

    q_a = sched_mod._AsyncOutQueue()
    q_b = sched_mod._AsyncOutQueue()
    req_a = sched_mod._PendingRequest(
        req_id="leader-reject",
        prompt_tokens=leader_toks,
        max_tokens=8,
        temperature=0.0,
        top_p=1.0,
        stop_strings=(),
        out_queue=q_a,
        loop=None,
        page_hashes=l_hashes,
        prefill_viability_check=lambda _cold: "deadline_exceeded",
    )
    req_b = sched_mod._PendingRequest(
        req_id="follower-ok",
        prompt_tokens=follower_toks,
        max_tokens=8,
        temperature=0.0,
        top_p=1.0,
        stop_strings=(),
        out_queue=q_b,
        loop=None,
        page_hashes=f_hashes,
    )
    sched._pending = deque([req_a, req_b])

    # Tick 1: singleflight selects A and holds B; A is rejected by viability check!
    sched._admit_pending()
    assert len(sched._prefilling) == 0
    assert [r.req_id for r in sched._pending] == ["follower-ok"]
    # MUST NOT overwrite `_pending_admission_paused = False` after A's rejection freed the slot/prefix!
    assert sched._pending_admission_paused is False

    # Tick 2: with zero new arrivals and zero 8s wait, B MUST immediately admit!
    sched._admit_pending()
    assert len(sched._prefilling) == 1
    assert sched._prefilling[0].req.req_id == "follower-ok"
    assert len(sched._pending) == 0


def test_cross_review_f5_unwarmed_coalesced_prefill_respects_two_forward_interleave_bound():
    from models.inkling2_small.tests.test_warmup_planner import _dispatch_engine, _fake_program

    eng, caches = _dispatch_engine(max_slots=8, max_context=8192, dspark=True, prefix_cache=True)
    names = {id(cache): name for name, cache in caches.items()}
    forward_calls: list[tuple[int, int]] = []

    def _compile_once(cache, key, lower, executor=None, shape_desc=None):
        base = _fake_program(names[id(cache)], key)
        if names[id(cache)] == "prefill":
            def _wrapped(*args):
                forward_calls.append((int(key[1]), int(key[2])))
                return base(*args)
            cache[key] = _wrapped
            return _wrapped, True
        cache[key] = base
        return base, True

    eng._compile_once = _compile_once
    # Warm ONLY essential (`(1, 2048)` prefill + commit; `B=4` coalesced shapes are NOT warm!)
    eng.warmup_shapes(tier="essential", run_dummy_exec=False, max_compile_workers=1)
    eng._free_pages = list(range(1, 128))

    tok = SimpleNamespace(get_vocab=lambda: {"<eos>": 2}, decode=lambda ids, **_: "")
    sched = sched_mod.AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=True, max_batch_size=8)
    sched.stop()

    # Active decoder present!
    act_req = SimpleNamespace(req_id="act", temperature=0.0, top_p=1.0, tenant_id="default")
    sched._active.append(
        sched_mod._ActiveDecode(
            req=act_req,
            session_id="s-act",
            next_input_token=5,
            decoder=SimpleNamespace(),
            parser=SimpleNamespace(),
        )
    )
    eng.sessions["s-act"] = engine_mod.LiveSession(session_id="s-act", slot_id=1, token_ids=[1] * 64, page_table=[1])

    # Enqueue 4 warm suffixes (200 tokens each) into `sched._prefilling`
    for i in range(4):
        sid = f"w-{i}"
        s = engine_mod.LiveSession(session_id=sid, slot_id=i + 2, prefill_tokens=[3] * 200)
        eng.sessions[sid] = s
        eng._ensure_pages(s, 200)
        req_i = sched_mod._PendingRequest(
            req_id=f"r-{i}",
            prompt_tokens=[3] * 200,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            stop_strings=(),
            out_queue=sched_mod._AsyncOutQueue(),
            loop=None,
        )
        sched._prefilling.append(sched_mod._PrefillJob(req=req_i, session_id=sid, cached_tokens=0))

    forward_calls.clear()
    sched._step_prefill_chunk(token_budget=4096)
    # With active decode and unwarmed B=4 coalesced prefill, one interleave MUST run at most 2 B=1 forwards (NEVER 4 or 8)!
    assert 1 <= len(forward_calls) <= 2, f"Expected <= 2 TPU forwards in one interleave, got {len(forward_calls)}: {forward_calls}"


def test_all_reachable_batch_draft_depths_hit_fused_pallas_paths(monkeypatch):
    """Permanent invariant: EVERY reachable decode batch bucket `b` in `DECODE_BATCH_BUCKETS` (`1..32`)
    at its configured `q_len = resolve_draft_k_for_batch(b) + 1` MUST hit the fused Pallas paths for
    `swa_ring_verify_flash_pallas_v3`, `swa_fused_q8_pallas_v3`, `post_conv_res_q8_pallas_v3`, and
    TP4 Pallas MoE (`w4a16_moe_tp4_small_dedup_pallas` / `w4a8_moe_tp4_dedup_in_vmem_pallas`), with
    ZERO silent fallback to generic XLA!
    """
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from models.inkling2_small.kernels import attention as attn_mod
    from models.inkling2_small.kernels import flash_swa_prefill as fswa_mod
    from models.inkling2_small.kernels import moe_w4a8 as moe_mod
    from models.inkling2_small.loader.gguf_stream_loader import (
        StackedGlobalDenseV3,
        StackedSWADenseV3,
    )

    devs = jax.local_devices(backend="cpu")
    if len(devs) < 4:
        pytest.skip("Requires 4 JAX host CPU devices")
    mesh = Mesh(np.asarray(devs[:4]), ("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))
    sh_rep = NamedSharding(mesh, P())

    reachable_buckets = warmup_mod.decode_batch_buckets(32, warmup_mod.DECODE_BATCH_BUCKETS)
    assert reachable_buckets == (1, 2, 4, 8, 12, 16, 24, 32)

    # 1. Verify `swa_ring_attention_v3` dispatches to `swa_ring_verify_flash_pallas_v3` (never XLA scan/dense)
    #    for EVERY reachable `(b, q_len)`!
    flash_verify_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(attn_mod, "_is_tpu_backend", lambda: True)

    def _spy_flash_verify(q, *args, **kwargs):
        flash_verify_calls.append((int(q.shape[0]), int(q.shape[1])))
        return jnp.zeros_like(q, dtype=jnp.bfloat16)

    monkeypatch.setattr(fswa_mod, "swa_ring_verify_flash_pallas_v3", _spy_flash_verify)

    for b in reachable_buckets:
        q_len = warmup_mod.resolve_draft_k_for_batch(b, max_draft_depth=7) + 1
        assert 2 <= q_len <= 8, f"Bucket b={b} produced out-of-range verify q_len={q_len}"
        flash_verify_calls.clear()
        _ = jax.jit(
            lambda q_, r_, sk_, rw_, kr_, vr_, ks_, vs_, rp_, qp_, kn_, vn_: attn_mod.swa_ring_attention_v3(
                q_, r_, sk_, rw_, kr_, vr_, ks_, vs_, rp_, qp_,
                k_new=kn_, v_new=vn_, ring_is_modulo=True,
            )
        ).trace(
            jax.ShapeDtypeStruct((b, q_len, 12, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((b, q_len, 12, 16), jnp.bfloat16),
            jax.ShapeDtypeStruct((b, q_len, 12), jnp.bfloat16),
            jax.ShapeDtypeStruct((1024, 16), jnp.bfloat16),
            jax.ShapeDtypeStruct((b, 2, 1024, 128), jnp.int8),
            jax.ShapeDtypeStruct((b, 2, 1024, 128), jnp.int8),
            jax.ShapeDtypeStruct((b, 2, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((b, 2, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((b, 1024), jnp.int32),
            jax.ShapeDtypeStruct((b, q_len), jnp.int32),
            jax.ShapeDtypeStruct((b, q_len, 2, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((b, q_len, 2, 128), jnp.bfloat16),
        )
        assert flash_verify_calls == [(b, q_len)], (
            f"swa_ring_attention_v3 fell back to XLA at b={b}, q_len={q_len}!"
        )

    # 2. Trace real `_make_sharded_forward_fn` across EVERY reachable `(b, q_len)` on simulated TPU backend
    #    with production TP4 MoE + packed SWA/Global/PostConv layouts and assert ALL fused Pallas kernels fire!
    swa_fused_calls: list[tuple[int, int]] = []
    post_conv_calls: list[tuple[int, int]] = []
    moe_small_calls: list[int] = []
    moe_vmem_calls: list[int] = []
    moe_xla_ref_calls: list[int] = []

    monkeypatch.setattr(engine_mod.jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(moe_mod, "_is_tpu_backend", lambda: True)
    monkeypatch.setattr(
        engine_mod,
        "w8a8_dense_pallas_v3",
        lambda x, w_i8, w_sc, *, layer_idx=None: jnp.zeros(
            x.shape[:-1] + (int(w_i8.shape[-1]),), dtype=jnp.bfloat16
        ),
    )
    monkeypatch.setattr(
        engine_mod,
        "attn_res_mix_norm_v3",
        lambda blocks_n, n_blks, cur, q, nw=None, *, has_attn_res=None, eps=1e-6, squeeze_single=False: (
            jnp.zeros(cur.shape, dtype=jnp.bfloat16)
            if squeeze_single
            else jnp.zeros((int(q.shape[0]),) + cur.shape, dtype=jnp.bfloat16)
        ),
    )
    monkeypatch.setattr(
        engine_mod,
        "router_matmul_sigmoid_topk_pallas_v3",
        lambda x_flat, rw, rb, *, valid_tok=None, layer_idx=0, topk=8, route_scale=1.0, invalid_expert_id=-1: (
            jnp.zeros((int(x_flat.shape[0]), int(topk)), dtype=jnp.int32),
            jnp.full((int(x_flat.shape[0]), int(topk)), 1.0 / float(topk), dtype=jnp.float32),
        ),
    )
    monkeypatch.setattr(
        engine_mod,
        "global_paged_attention_v3",
        lambda q, *a, **kw: jnp.zeros(q.shape, dtype=jnp.bfloat16),
    )
    monkeypatch.setattr(
        engine_mod,
        "scatter_global_kv_pages",
        lambda kp, vp, ks, vs, *a, **kw: (kp, vp, ks, vs),
    )

    def _spy_swa_fused_q8(qkvgrs, *args, **kwargs):
        b_i, q_i = int(qkvgrs.shape[0]), int(qkvgrs.shape[1])
        swa_fused_calls.append((b_i, q_i))
        return (
            jnp.zeros((b_i, q_i, 1536), dtype=jnp.bfloat16),
            jnp.zeros((b_i, 2, q_i, 128), dtype=jnp.int8),
            jnp.zeros((b_i, 2, q_i, 128), dtype=jnp.int8),
            jnp.zeros((b_i, 2, q_i), dtype=jnp.bfloat16),
            jnp.zeros((b_i, 2, q_i), dtype=jnp.bfloat16),
        )

    def _spy_post_conv_q8(res, x, *args, **kwargs):
        post_conv_calls.append((int(x.shape[0]), int(x.shape[1])))
        return jnp.zeros_like(x, dtype=jnp.bfloat16)

    def _spy_moe_small(x, *args, **kwargs):
        moe_small_calls.append(int(x.shape[0]))
        return jnp.zeros((int(x.shape[0]), engine_mod.HIDDEN_SIZE), dtype=jnp.bfloat16)

    def _spy_moe_vmem(x, *args, **kwargs):
        moe_vmem_calls.append(int(x.shape[0]))
        return jnp.zeros((int(x.shape[0]), engine_mod.HIDDEN_SIZE), dtype=jnp.bfloat16)

    def _spy_moe_ref(x, *args, **kwargs):
        moe_xla_ref_calls.append(int(x.shape[0]))
        return jnp.zeros((int(x.shape[0]), engine_mod.HIDDEN_SIZE), dtype=jnp.bfloat16)

    monkeypatch.setattr(engine_mod, "swa_fused_q8_pallas_v3", _spy_swa_fused_q8)
    monkeypatch.setattr(engine_mod, "post_conv_res_q8_pallas_v3", _spy_post_conv_q8)
    monkeypatch.setattr(moe_mod, "w4a16_moe_tp4_small_dedup_pallas", _spy_moe_small)
    monkeypatch.setattr(moe_mod, "w4a8_moe_tp4_dedup_in_vmem_pallas", _spy_moe_vmem)
    monkeypatch.setattr(moe_mod, "moe_tp4_w4a8_ref", _spy_moe_ref)

    def _tp_spec(dtype, *s):
        return jax.ShapeDtypeStruct((4,) + s, dtype, sharding=sh_tp)

    def _rep_spec(dtype, *s):
        return jax.ShapeDtypeStruct(s, dtype, sharding=sh_rep)

    d_m = engine_mod.HIDDEN_SIZE  # 4608
    n_swa, n_glob, n_lay = 5, 1, 6
    e_tot, i_loc = 384, 384
    v_loc = 128

    swa_spec = StackedSWADenseV3(
        has_attn_res=_tp_spec(jnp.bool_, n_swa),
        attn_res_query=_tp_spec(jnp.float32, n_swa, 1, d_m),
        attn_norm=_tp_spec(jnp.float32, n_swa, d_m),
        ffn_res_query=_tp_spec(jnp.float32, n_swa, d_m),
        ffn_norm=_tp_spec(jnp.float32, n_swa, d_m),
        w_qkvgr_i8=_tp_spec(jnp.int8, n_swa, d_m, 3840),
        w_qkvgr_sc=_tp_spec(jnp.bfloat16, n_swa, 3840),
        w_o_i8=_tp_spec(jnp.int8, n_swa, 1536, d_m),
        w_o_sc=_tp_spec(jnp.bfloat16, n_swa, d_m),
        w_sink=_tp_spec(jnp.bfloat16, n_swa, d_m, 12),
        q_clip=_tp_spec(jnp.float32, n_swa, 12, 128),
        rel_clip=_tp_spec(jnp.float32, n_swa, 12, 16),
        rel_bias=_tp_spec(jnp.bfloat16, n_swa, 1024, 16),
        k_conv=_tp_spec(jnp.float32, n_swa, 8, 256),
        v_conv=_tp_spec(jnp.float32, n_swa, 8, 256),
        attn_post_conv=_tp_spec(jnp.float32, n_swa, 8, d_m),
        ffn_post_conv=_tp_spec(jnp.float32, n_swa, 8, d_m),
        router_w=_tp_spec(jnp.bfloat16, n_swa, d_m, e_tot),
        router_bias=_tp_spec(jnp.float32, n_swa, e_tot),
        rel_bias_rev_t=_tp_spec(jnp.bfloat16, n_swa, 16, 1024),
    )
    glob_spec = StackedGlobalDenseV3(
        attn_res_query=_tp_spec(jnp.float32, n_glob, 3, d_m),
        attn_q_norm=_tp_spec(jnp.float32, n_glob, d_m),
        attn_k_norm=_tp_spec(jnp.float32, n_glob, d_m),
        attn_v_norm=_tp_spec(jnp.float32, n_glob, d_m),
        ffn_res_query=_tp_spec(jnp.float32, n_glob, d_m),
        ffn_norm=_tp_spec(jnp.float32, n_glob, d_m),
        w_qgr_i8=_tp_spec(jnp.int8, n_glob, d_m, 3328),
        w_qgr_sc=_tp_spec(jnp.bfloat16, n_glob, 3328),
        w_k_i8=_tp_spec(jnp.int8, n_glob, d_m, 384),
        w_k_sc=_tp_spec(jnp.bfloat16, n_glob, 384),
        w_v_i8=_tp_spec(jnp.int8, n_glob, d_m, 384),
        w_v_sc=_tp_spec(jnp.bfloat16, n_glob, 384),
        w_o_i8=_tp_spec(jnp.int8, n_glob, 1536, d_m),
        w_o_sc=_tp_spec(jnp.bfloat16, n_glob, d_m),
        w_sink=_tp_spec(jnp.bfloat16, n_glob, d_m, 12),
        q_clip=_tp_spec(jnp.float32, n_glob, 12, 128),
        rel_clip=_tp_spec(jnp.float32, n_glob, 12, 16),
        rel_bias=_tp_spec(jnp.bfloat16, n_glob, 1024, 16),
        k_conv=_tp_spec(jnp.float32, n_glob, 256, 4),
        v_conv=_tp_spec(jnp.float32, n_glob, 256, 4),
        k_conv_proj=_tp_spec(jnp.bfloat16, n_glob, d_m, 8),
        v_conv_proj=_tp_spec(jnp.bfloat16, n_glob, d_m, 8),
        attn_post_conv=_tp_spec(jnp.float32, n_glob, 8, d_m),
        ffn_post_conv=_tp_spec(jnp.float32, n_glob, 8, d_m),
        router_w=_tp_spec(jnp.bfloat16, n_glob, d_m, e_tot),
        router_bias=_tp_spec(jnp.float32, n_glob, e_tot),
    )
    moe_spec = moe_mod.W4A8TP4ExpertWeights(
        w_gu_i4=_tp_spec(jnp.int4, n_lay, e_tot, d_m, 2 * i_loc),
        w_gu_sc=_tp_spec(jnp.bfloat16, n_lay, e_tot, 40, 2 * i_loc),
        w_dn_i4=_tp_spec(jnp.int4, n_lay, e_tot, i_loc, d_m),
        w_dn_sc=_tp_spec(jnp.bfloat16, n_lay, e_tot, 8, d_m),
    )
    gkv_spec = engine_mod.GlobalKVPoolV3(
        k_pages=_tp_spec(jnp.int8, n_glob, 4, 2, 1024, 128),
        v_pages=_tp_spec(jnp.int8, n_glob, 4, 2, 1024, 128),
        k_scales=_tp_spec(jnp.bfloat16, n_glob, 4, 2, 8, 1024),
        v_scales=_tp_spec(jnp.bfloat16, n_glob, 4, 2, 8, 1024),
    )
    slots_spec = engine_mod.SessionSlotStatesV3(
        swa_k_ring=_tp_spec(jnp.int8, n_swa, 33, 2, 1024, 128),
        swa_v_ring=_tp_spec(jnp.int8, n_swa, 33, 2, 1024, 128),
        swa_k_sc=_tp_spec(jnp.bfloat16, n_swa, 33, 2, 1024),
        swa_v_sc=_tp_spec(jnp.bfloat16, n_swa, 33, 2, 1024),
        swa_ring_pos=_tp_spec(jnp.int32, 33, 1024),
        conv_k=_tp_spec(jnp.bfloat16, n_lay, 33, 3, 256),
        conv_v=_tp_spec(jnp.bfloat16, n_lay, 33, 3, 256),
        conv_attn_post=_tp_spec(jnp.bfloat16, n_lay, 33, 3, d_m),
        conv_ffn_post=_tp_spec(jnp.bfloat16, n_lay, 33, 3, d_m),
    )
    w_common_specs = (
        _tp_spec(jnp.bfloat16, v_loc, d_m),
        _tp_spec(jnp.float32, d_m),
        _tp_spec(jnp.float32, d_m),
        _tp_spec(jnp.float32, d_m),
        _tp_spec(jnp.int8, d_m, v_loc),
        _tp_spec(jnp.bfloat16, v_loc),
        swa_spec,
        glob_spec,
        moe_spec,
    )

    fwd_fn = engine_mod._make_sharded_forward_fn(
        mesh,
        num_layers=n_lay,
        group_size=128,
        log_scale_floor=128000,
        log_scale_alpha=0.1,
        situ_beta=2.0,
        situ_linear_beta=4.0,
        qk_clip=22.6274,
        rel_clip_thr=8.0,
        route_scale=8.0,
        final_logit_softcapping=30.0,
        unpadded_vocab_size=500,
        moe_max_tiles=64,
        is_prefill=False,
        global_num_splits=2,
        logits_mode="all",
        compute_taps=False,
    )

    for b in reachable_buckets:
        q_len = warmup_mod.resolve_draft_k_for_batch(b, max_draft_depth=7) + 1
        n_tok = b * q_len
        swa_fused_calls.clear()
        post_conv_calls.clear()
        moe_small_calls.clear()
        moe_vmem_calls.clear()
        moe_xla_ref_calls.clear()

        _ = fwd_fn.trace(
            *w_common_specs,
            gkv_spec,
            slots_spec,
            _rep_spec(jnp.int32, b, q_len),
            _rep_spec(jnp.int32, b, q_len),
            _rep_spec(jnp.int32, b),
            _rep_spec(jnp.bool_, b),
            _rep_spec(jnp.int32, b, 2),
            _rep_spec(jnp.int32, b),
            _rep_spec(jnp.int32, b, q_len),
            _rep_spec(jnp.int32, b, q_len),
        )
        assert swa_fused_calls and all(c == (b, q_len) for c in swa_fused_calls), (
            f"swa_fused_q8_pallas_v3 missed at b={b}, q_len={q_len}: {swa_fused_calls}"
        )
        assert post_conv_calls and all(c == (b, q_len) for c in post_conv_calls), (
            f"post_conv_res_q8_pallas_v3 missed at b={b}, q_len={q_len}: {post_conv_calls}"
        )
        assert moe_xla_ref_calls == [], (
            f"TP4 MoE fell back to XLA ref at b={b}, q_len={q_len} (n_tok={n_tok})!"
        )
        if n_tok <= 8:
            assert moe_small_calls and all(t == n_tok for t in moe_small_calls)
        else:
            assert moe_vmem_calls and all(t == n_tok for t in moe_vmem_calls)


def test_p1b_p2_10_p2_12_bounded_snapshot_waits_and_nonblocking_submit():
    """Verify `wait_for_hashes(timeout_s=...)` returns cleanly on timeout, `submit_boundary_snapshot(timeout_s=...)`
    skips queuing when `max_pending` is saturated without stalling, and `completed_seq` increments by 1.
    """
    ps = 1024
    cache = TurnAwarePrefixCacheV3(page_size=ps, compact_snapshots=False)
    gate = threading.Event()

    def _extract_fn(slots, dkv, sid):
        return ((np.zeros((1, 4), dtype=np.float32),), (np.zeros((1, 4), dtype=np.float32),), None)

    snapper = AsyncBoundarySnapshotter(
        cache,
        extract_fn=_extract_fn,
        max_pending=1,
        before_device_get_hook=lambda: gate.wait(timeout=5.0),
    )
    try:
        toks = [11] * (3 * ps)
        hashes = compute_page_hashes(toks, page_size=ps)
        # Item 0 enters worker (`before_device_get_hook` holds it); Item 1 fills `_queue` (`len == max_pending == 1`).
        p0 = snapper.submit_boundary_snapshot(hashes[0], None, None, 1, ps, phys_page=10)
        # Give worker a moment to pop p0 so p1 sits in `_queue`
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and len(snapper._queue) > 0:
            time.sleep(0.002)
        p1 = snapper.submit_boundary_snapshot(hashes[1], None, None, 1, 2 * ps, parent_hash=hashes[0], phys_page=11)

        # `wait_for_hashes(..., timeout_s=0.020)` MUST return cleanly in ~20ms without raising TimeoutError!
        t0 = time.monotonic()
        done_cnt = snapper.wait_for_hashes([hashes[0], hashes[1]], timeout_s=0.020)
        elapsed_wait = time.monotonic() - t0
        assert done_cnt == 0
        assert elapsed_wait < 0.5

        # `submit_boundary_snapshot(..., timeout_s=0.005)` with full queue MUST drop cleanly in ~5ms
        # while still registering `insert_or_pin_page`!
        t1 = time.monotonic()
        p2 = snapper.submit_boundary_snapshot(
            hashes[2], None, None, 1, 3 * ps, parent_hash=hashes[1], phys_page=12, timeout_s=0.005
        )
        elapsed_sub = time.monotonic() - t1
        assert elapsed_sub < 0.5
        assert p2.dropped is True
        assert p2.done() is True
        assert p2.wait(timeout=0.01) is None
        assert p2.canonical_phys_page == 12
        assert snapper.stats()["dropped_queue_full"] == 1

        gate.set()
        snapper.flush(timeout=5.0)
        assert p0.done() and p1.done()
        assert snapper.completed_seq == 2
        assert snapper.stats()["completed"] == 2
    finally:
        gate.set()
        snapper.close(wait=False)


def test_p1c_p2_11_p2_2_decode_page_deferral_cap_and_unpark_under_reservation():
    """Verify `P2-2` unparks idle turns + evicts unpinned pages under prefill reservation, and `P1-C`/`P2-11`
    tracks `decode_page_deferrals` and suspends streams after 8 consecutive page deferrals.
    """
    # 1. `P2-2`: `_ensure_pages(..., respect_prefill_reservations=True)` unparks idle turn & preserves reservation!
    eng = engine_mod.LiveTPUv3Engine.__new__(engine_mod.LiveTPUv3Engine)
    eng.max_context = 8192
    eng.max_pages_per_seq = 8
    eng.prefix_cache = TurnAwarePrefixCacheV3(page_size=1024, compact_snapshots=False)
    eng.tiered_kv = None
    eng._async_turn_parker = None
    eng._reset_quest_page_fn = None
    # 2 free pages reserved for an in-progress 2048-token prefill (`reserved == 2`)
    eng._free_pages = [50, 51]
    pf_sess = engine_mod.LiveSession(session_id="pf", slot_id=2, prefill_tokens=[9] * 2048, page_table=[])
    dec_sess = engine_mod.LiveSession(session_id="dec", slot_id=1, token_ids=[1] * 1024, page_table=[10])
    eng.sessions = {"pf": pf_sess, "dec": dec_sess}

    # Park an idle completed 1024-token turn holding physical page 77
    parked_toks = [42] * 1024
    snap = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=1024)
    eng.prefix_cache.commit_completed_turn(
        parked_toks, [77], boundary_snapshot=snap, aligned_boundary_snapshot=snap, release_caller_pins=True
    )
    assert eng.prefix_cache.parked_turn_count() == 1
    assert V3PagePrefixCache.evictable_page_count.fget(eng.prefix_cache) == 0
    assert eng.prefix_cache.evictable_page_count == 1

    # `dec` crosses 1024 -> 1025 while `reserved == 2` equals `len(_free_pages) == 2`:
    # MUST unpark the idle turn, evict page 77, allocate it to `dec`, and leave `[50, 51]` untouched for `pf`!
    eng._ensure_pages(dec_sess, 1025, respect_prefill_reservations=True)
    assert dec_sess.page_table == [10, 77]
    assert eng.prefix_cache.parked_turn_count() == 0
    assert eng._free_pages == [50, 51]

    # 2. `P1-C` & `P2-11`: `decode_page_deferrals` counter + suspension at `consecutive_page_deferrals >= 8`
    suspended: list[str] = []
    sessions = {
        "d0": SimpleNamespace(session_id="d0", token_ids=[1] * 1024, page_table=[1]),
    }
    eng_sched = SimpleNamespace(
        max_slots=8,
        max_context=8192,
        dspark_weights=None,
        draft_depth=0,
        stop_token_ids=(2,),
        _free_pages=[90, 91],
        prefix_cache=None,
        sessions=sessions,
        _reserved_prefill_pages=lambda: 2,
    )
    tok = SimpleNamespace(get_vocab=lambda: {"<eos>": 2}, decode=lambda ids, **_: "")
    sched = sched_mod.AsyncLiveTPUv3Scheduler(eng_sched, tok, use_dspark=False, max_batch_size=8)
    sched.stop()
    sched._preemptor.suspend_active_decode = lambda _e, a, vtc=None: suspended.append(a.session_id)

    act = sched_mod._ActiveDecode(
        req=SimpleNamespace(req_id="r0", temperature=0.0, top_p=1.0, tenant_id="default"),
        session_id="d0",
        next_input_token=5,
        decoder=SimpleNamespace(),
        parser=SimpleNamespace(),
    )
    pl_meta = sched_mod.PackedDecodeStepMeta(
        acts=[act],
        session_ids=["d0"],
        input_tokens=[5],
        temperatures=[0.0],
        top_ps=[1.0],
        has_stochastic=False,
    )
    for step_i in range(1, 9):
        _, pl_kept, deferred = sched._partition_decode_by_page_budget(
            sched_mod.PackedDecodeStepMeta.empty(), pl_meta
        )
        assert pl_kept.acts == []
        assert deferred == [act]
        assert act.consecutive_page_deferrals == step_i
        assert sched.prefill_storm_stats()["decode_page_deferrals"] == step_i

    still_active: list[sched_mod._ActiveDecode] = []
    detok_entries: list[sched_mod.PackedDetokEntry] = []
    starved_ids = [a.session_id for a in deferred if a.consecutive_page_deferrals >= 8]
    assert starved_ids == ["d0"]
    sched._set_aside_page_starved(deferred, starved_ids, still_active, detok_entries)
    assert suspended == ["d0"]
    assert act.consecutive_page_deferrals == 0
    assert still_active == []


def test_warm_4k_bypass_deep_cold_srtf_and_chunked_tier2_restore():
    """Regression coverage for soak16 Gate 4 (<4K warm TTFT, <60s cold SRTF) & Gate 5 (<2.5s max ITL):
    1. `DEFAULT_WARM_COLD_TOKENS_THRESHOLD == 4096` lets 2,049..4,095 uncached warm turns bypass
       `max_concurrent_heavy_prefills` immediately and prefill in <=2048-token chunks.
    2. >=2 deep (>49K) cold prefills run strict SRTF without 1.5s ping-pong, while <=49K fast-cold
       jobs still rescue at 1.5s / 4 skips.
    """
    assert storm_mod.DEFAULT_WARM_COLD_TOKENS_THRESHOLD == 4096
    kept, deferred = storm_mod.filter_two_lane_admission_indices(
        [0, 1, 2],
        [180_000, 3_200, 150_000],
        active_heavy_prefills=2,
        wait_seconds_by_candidate=[0.5, 0.05, 0.4],
    )
    # 3,200-token warm turn bypasses full heavy lane immediately!
    assert kept == [1]
    assert deferred == 2

    sel_warm_3k = storm_mod.choose_prefill_pass_indices(
        [160_000, 3_200],
        has_active_decode=True,
        has_heavy_backlog=False,
    )
    assert sel_warm_3k.indices == (1,)
    assert sel_warm_3k.token_budget == 2048

    # Two deep cold forks (130K vs 170K): 170K fork with raw wait=2.0s must NOT preempt 130K SRTF leader!
    class _FakeSess:
        def __init__(self, rem: int):
            self.prefill_tokens = [1] * rem
            self.prefill_pos = 0
            self.token_ids = []
            self.snapshot_target_pages = frozenset()

    chosen_sids: list[str] = []

    class _FakeEng:
        max_slots = 16
        max_context = 327_680
        dspark_weights = None
        stop_token_ids = (2,)
        draft_depth = 0
        free_page_count = 1024

        def __init__(self):
            self.sessions = {"deep_short": _FakeSess(130_000), "deep_long": _FakeSess(170_000)}

        def prefill_one_chunk(self, sid: str, *, temperature=0.0, top_p=0.95, max_chunk_tokens=None):
            chosen_sids.append(sid)
            s = self.sessions[sid]
            step = min(int(max_chunk_tokens or 2048), len(s.prefill_tokens) - s.prefill_pos)
            s.prefill_pos += step
            return step, None

    eng = _FakeEng()
    tok = SimpleNamespace(get_vocab=lambda: {"<eos>": 2}, decode=lambda ids, **_: "")
    sched = sched_mod.AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=8)
    sched.stop()
    now_p = time.perf_counter()
    j_long = sched_mod._PrefillJob(
        req=SimpleNamespace(req_id="rL", prompt_tokens=[1] * 170_000, temperature=0.0, top_p=1.0, cancelled=threading.Event(), created_at=now_p - 5.0),
        session_id="deep_long",
        cached_tokens=0,
    )
    j_long.hol_skips = 6
    j_long.last_slice_at = now_p - 2.2
    j_short = sched_mod._PrefillJob(
        req=SimpleNamespace(req_id="rS", prompt_tokens=[1] * 130_000, temperature=0.0, top_p=1.0, cancelled=threading.Event(), created_at=now_p - 5.0),
        session_id="deep_short",
        cached_tokens=0,
    )
    j_short.hol_skips = 0
    j_short.last_slice_at = now_p - 0.1
    sched._prefilling.extend([j_long, j_short])
    sched._active.append(
        sched_mod._ActiveDecode(
            req=SimpleNamespace(req_id="rA", temperature=0.0, top_p=1.0, tenant_id="default", cancelled=threading.Event()),
            session_id="act0",
            next_input_token=5,
            decoder=SimpleNamespace(),
            parser=SimpleNamespace(),
        )
    )
    sched._step_prefill_chunk(2048)
    assert chosen_sids == ["deep_short"]

