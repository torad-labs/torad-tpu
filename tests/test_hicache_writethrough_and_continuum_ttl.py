"""Tests for L1: HiCache Async Write-Through DDR5 Mirroring, Continuum Tool-Call TTL,
KVFlow Cost-Aware Eviction Ordering, and Default-On Compact Snapshots / Radix Subpage Cache.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import ml_dtypes
import numpy as np
import pytest

from torad_tpu.engine import executor as engine_mod
from torad_tpu.engine.sessions import affinity as affinity_mod
from torad_tpu.cache.prefix import pages as pc_mod
from torad_tpu.engine.sessions import parking as sp_mod
from torad_tpu.models.inkling2_small.chat import CONTENT_TOOL_JSON
from torad_tpu.cache.prefix.snapshots import (
    CompactBoundarySnapshotV3,
    compress_boundary_snapshot,
)
from torad_tpu.cache.prefix.pages import (
    BoundarySnapshot,
    V3PagePrefixCache,
    compute_page_hashes,
)
from torad_tpu.engine.sessions.parking import (
    AsyncWriteThroughMirrorWorker,
    SubPageTailSnapshot,
    TurnAwarePrefixCacheV3,
)
from torad_tpu.cache.transcript.continuity import AsyncTurnParker
from tests.test_prod_hardening_engine import _engine_for_close
from tests.test_tiered_kv_manager import make_manager, make_page


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


def _make_large_boundary_snapshot(
    boundary_tokens: int,
    *,
    hybrid: bool = False,
    seed: int = 1,
) -> BoundarySnapshot:
    """Create a realistic >64 KiB `BoundarySnapshot` with 4-tensor paged `dspark_state`."""
    rng = np.random.default_rng(seed)
    c, l_swa, h, d, w_swa = 2, 4, 2, 16, 128
    occ_swa = min(boundary_tokens, w_swa)
    pos_swa = np.full((c, w_swa), -1, dtype=np.int32)
    pos_swa[:, :occ_swa] = np.arange(occ_swa, dtype=np.int32)[None, :]
    k_swa = np.zeros((c, l_swa, h, w_swa, d), dtype=np.int8)
    v_swa = np.zeros((c, l_swa, h, w_swa, d), dtype=np.int8)
    k_sc = np.zeros((c, l_swa, h, w_swa), dtype=ml_dtypes.bfloat16)
    v_sc = np.zeros((c, l_swa, h, w_swa), dtype=ml_dtypes.bfloat16)
    if occ_swa > 0:
        k_swa[..., :occ_swa, :] = rng.integers(-60, 60, size=(c, l_swa, h, occ_swa, d), dtype=np.int8)
        v_swa[..., :occ_swa, :] = rng.integers(-60, 60, size=(c, l_swa, h, occ_swa, d), dtype=np.int8)
        k_sc[..., :occ_swa] = rng.standard_normal((c, l_swa, h, occ_swa)).astype(ml_dtypes.bfloat16)
        v_sc[..., :occ_swa] = rng.standard_normal((c, l_swa, h, occ_swa)).astype(ml_dtypes.bfloat16)
    swa: tuple[Any, ...] = (k_swa, v_swa, k_sc, v_sc, pos_swa)
    if hybrid:
        w_near = 256
        occ_near = min(boundary_tokens, w_near)
        pos_near = np.full((c, w_near), -1, dtype=np.int32)
        pos_near[:, :occ_near] = np.arange(occ_near, dtype=np.int32)[None, :]
        nk = np.zeros((c, 2, h, w_near, d), dtype=np.int8)
        nv = np.zeros((c, 2, h, w_near, d), dtype=np.int8)
        nks = np.zeros((c, 2, h, w_near), dtype=ml_dtypes.bfloat16)
        nvs = np.zeros((c, 2, h, w_near), dtype=ml_dtypes.bfloat16)
        if occ_near > 0:
            nk[..., :occ_near, :] = rng.integers(-50, 50, size=(c, 2, h, occ_near, d), dtype=np.int8)
            nv[..., :occ_near, :] = rng.integers(-50, 50, size=(c, 2, h, occ_near, d), dtype=np.int8)
            nks[..., :occ_near] = rng.standard_normal((c, 2, h, occ_near)).astype(ml_dtypes.bfloat16)
            nvs[..., :occ_near] = rng.standard_normal((c, 2, h, occ_near)).astype(ml_dtypes.bfloat16)
        swa = swa + (nk, nv, nks, nvs, pos_near)

    conv = tuple(
        rng.standard_normal((c, 8, 3, 16)).astype(ml_dtypes.bfloat16) for _ in range(4)
    )
    # 4-tensor paged-Layer-2 DSpark layout: `(k_ctx_swa, v_ctx_swa, ctx_pos_swa, last_f_rnn)`
    w_ds = 256
    occ_ds = min(boundary_tokens, w_ds)
    ds_pos = np.full((c, w_ds), -1, dtype=np.int32)
    ds_pos[:, :occ_ds] = np.arange(occ_ds, dtype=np.int32)[None, :]
    ds_k = np.zeros((c, 4, h, w_ds, d), dtype=ml_dtypes.bfloat16)
    ds_v = np.zeros((c, 4, h, w_ds, d), dtype=ml_dtypes.bfloat16)
    if occ_ds > 0:
        ds_k[..., :occ_ds, :] = rng.standard_normal((c, 4, h, occ_ds, d)).astype(ml_dtypes.bfloat16)
        ds_v[..., :occ_ds, :] = rng.standard_normal((c, 4, h, occ_ds, d)).astype(ml_dtypes.bfloat16)
    ds_rnn = rng.standard_normal((c, 64)).astype(ml_dtypes.bfloat16)
    dspark = (ds_k, ds_v, ds_pos, ds_rnn)
    snap = BoundarySnapshot(
        swa_state=swa,
        conv_state=conv,
        dspark_state=dspark,
        boundary_tokens=boundary_tokens,
    )
    assert snap.nbytes > 65_536
    return snap


def _make_fake_dev_page(phys: int, *, page_size: int = engine_mod.BLOCKSPEC_PAGE_SIZE):
    p = make_page(int(phys), page_size=page_size)
    return (p.k, p.v, p.k_scales, p.v_scales)


# --------------------------------------------------------------------------- #
# 1. HiCache Asynchronous Write-Through Backup
# --------------------------------------------------------------------------- #
def test_write_through_worker_zero_exec_lock_hold_during_d2h_and_insert():
    """`AsyncWriteThroughMirrorWorker` runs `device_get` + `normalize_page` + `insert_page`
    completely off `_exec_lock` while the engine thread remains free to hold `_exec_lock`.
    """
    exec_lock = threading.RLock()
    entered_d2h = threading.Event()
    release_d2h = threading.Event()
    d2h_thread_ids: list[int] = []
    store_saw_lock_owned: list[bool] = []
    caller_tid = threading.get_ident()

    with make_manager(use_pinned_host=False, max_host_pages=16) as tier:
        eng = _engine_for_close(engine_mod, tier)
        eng._exec_lock = exec_lock

        def _device_get_spy(dev_tree):
            d2h_thread_ids.append(threading.get_ident())
            entered_d2h.set()
            assert release_d2h.wait(timeout=5.0)
            return dev_tree

        def _store_spy(page_hash, host_page, *, snapshot, boundary_tokens, pinned=False):
            # Confirm worker thread does NOT own `_exec_lock`!
            store_saw_lock_owned.append(exec_lock._is_owned())
            eng._store_host_mirror(
                page_hash,
                host_page,
                snapshot=snapshot,
                boundary_tokens=boundary_tokens,
                pinned=pinned,
            )

        with AsyncWriteThroughMirrorWorker(
            tier,
            store_host_mirror_fn=_store_spy,
            prefix_cache=eng.prefix_cache,
            max_pending=8,
            device_get_fn=_device_get_spy,
        ) as wt:
            h0 = compute_page_hashes([7] * engine_mod.BLOCKSPEC_PAGE_SIZE, page_size=engine_mod.BLOCKSPEC_PAGE_SIZE)[0]
            # Hold `_exec_lock` across submission AND while background worker completes D2H + insert!
            with exec_lock:
                ok = wt.submit_page(
                    h0,
                    lambda: _make_fake_dev_page(1),
                    boundary_tokens=engine_mod.BLOCKSPEC_PAGE_SIZE,
                )
                assert ok is True
                assert entered_d2h.wait(timeout=5.0)
                release_d2h.set()
                assert wt.flush(timeout=5.0) is True

            assert d2h_thread_ids == [wt._worker.ident]
            assert d2h_thread_ids[0] != caller_tid
            assert store_saw_lock_owned == [False]
            assert tier.get_restore_page(h0) is not None
            assert wt.stats()["stored"] == 1


def test_write_through_bounded_queue_dedup_and_host_full_backpressure():
    """Bounded queue drops cleanly when saturated, dedups in-flight hashes, and skips when DDR5 is full."""
    gate = threading.Event()
    entered = threading.Event()
    extract_calls: list[int] = []

    with make_manager(use_pinned_host=False, max_host_pages=2) as tier:
        eng = _engine_for_close(engine_mod, tier)

        def _hook():
            entered.set()
            gate.wait(timeout=5.0)

        with AsyncWriteThroughMirrorWorker(
            tier,
            store_host_mirror_fn=eng._store_host_mirror,
            max_pending=1,
            device_get_fn=lambda x: x,
            before_device_get_hook=_hook,
        ) as wt:
            ps = engine_mod.BLOCKSPEC_PAGE_SIZE
            hashes = [compute_page_hashes([i + 1] * ps, page_size=ps)[0] for i in range(4)]

            def _ext(idx: int):
                extract_calls.append(idx)
                return _make_fake_dev_page(idx + 1)

            # Job 0 enters worker and blocks at gate.
            assert wt.submit_page(hashes[0], lambda: _ext(0)) is True
            assert entered.wait(timeout=5.0)
            # Wait briefly so Job 0 is popped from `_queue` (now `_queue` is empty, `_inflight` has Job 0).
            deadline = time.monotonic() + 2.0
            while len(wt._queue) > 0 and time.monotonic() < deadline:
                time.sleep(0.002)

            # Duplicate submit of in-flight hash[0] dedups without extracting!
            assert wt.submit_page(hashes[0], lambda: _ext(99)) is True
            assert 99 not in extract_calls

            # Job 1 fills bounded `_queue` (max_pending=1, and host_pool has 2 slots total).
            assert wt.submit_page(hashes[1], lambda: _ext(1)) is True
            # Job 2 sees queue full (`len == max_pending == 1`) -> drops non-blockingly without extracting!
            assert wt.submit_page(hashes[2], lambda: _ext(2), timeout_s=0.0) is False
            assert 2 not in extract_calls

            gate.set()
            assert wt.flush(timeout=5.0) is True
            tier.flush_d2h(timeout=5.0)

            # Both host slots (max_host_pages=2) are now occupied -> Job 3 drops due to host_full (no error)!
            assert tier.host_pool.num_free == 0
            assert wt.submit_page(hashes[3], lambda: _ext(3)) is False
            assert 3 not in extract_calls

            # Re-submitting already-mirrored hash[0] hits O(1) `already_mirrored` (0 extracts)!
            pre_ext = len(extract_calls)
            assert wt.submit_page(hashes[0], lambda: _ext(100)) is True
            assert len(extract_calls) == pre_ext

            st = wt.stats()
            assert st["stored"] == 2
            assert st["deduped"] == 1
            assert st["dropped_queue_full"] == 1
            assert st["dropped_host_full"] == 1
            assert st["already_mirrored"] == 1
            assert st["errors"] == 0


def test_chunked_prefill_write_through_and_o1_eviction_demotion(monkeypatch):
    """Completed prefill pages write through asynchronously; later eviction demotes in O(1) with 0 D2H."""
    monkeypatch.setattr(engine_mod.jax, "device_get", lambda tree: tree)
    ps = engine_mod.BLOCKSPEC_PAGE_SIZE
    n_pages = 16
    extracts: list[int] = []

    def _extract(_gkv, phys):
        extracts.append(int(phys))
        return _make_fake_dev_page(int(phys))

    with make_manager(use_pinned_host=False, max_host_pages=64) as tier:
        eng = _engine_for_close(engine_mod, tier)
        eng._extract_gkv_page_fn = _extract
        eng._write_through_worker = AsyncWriteThroughMirrorWorker(
            tier,
            store_host_mirror_fn=eng._store_host_mirror,
            prefix_cache=eng.prefix_cache,
            max_pending=32,
            device_get_fn=lambda x: x,
        )
        try:
            tokens = [42] * (n_pages * ps)
            hashes = compute_page_hashes(tokens, page_size=ps)
            sess = engine_mod.LiveSession(
                session_id="pf-wt",
                slot_id=1,
                prefill_tokens=tokens,
                page_table=list(range(1, n_pages + 1)),
                precomputed_page_hashes=tuple(hashes),
                snapshot_target_pages=frozenset({n_pages}),
            )
            eng.capture_slot_boundary = lambda sid, boundary_tokens: BoundarySnapshot(
                swa_state=(), conv_state=(), boundary_tokens=boundary_tokens
            )
            # Simulate chunked prefill completing 2 pages per 2048-token chunk.
            for chunk_pages in range(2, n_pages + 1, 2):
                eng._register_completed_prefill_pages(sess, chunk_pages * ps)

            assert eng._write_through_worker.flush(timeout=5.0) is True
            tier.flush_d2h(timeout=5.0)
            assert len(extracts) == n_pages

            # Release session pins, then evict ALL 16 pages: MUST demote in O(1) with ZERO new D2H copies!
            eng.prefix_cache.release_pages(hashes)
            extracts_before_evict = len(extracts)
            freed = eng._evict_prefix_pages_with_tier2_mirror(n_pages)
            assert len(freed) == n_pages
            assert len(extracts) == extracts_before_evict  # 0 D2H copies during eviction!

            # Every single evicted page is host-resident and restorable from Tier-2 DDR5!
            for h in hashes:
                assert eng.prefix_cache.get_entry(h) is None
                in_host, in_hbm, _, _ = tier.get_entry_metadata(h)
                assert in_host is True and in_hbm is False
                assert tier.get_restore_page(h) is not None
        finally:
            eng._write_through_worker.close()


def test_async_turn_parker_write_through_decode_pages_and_snapshot_handoff(monkeypatch):
    """`close_session` with `AsyncTurnParker` backs up decode-generated pages via write-through
    with zero sync `jax.device_get` under `_exec_lock`, and preserves the boundary snapshot.
    """
    monkeypatch.delenv("TORAD_TPU_MAX_MIRROR_PAGES_PER_CLOSE", raising=False)
    ps = engine_mod.BLOCKSPEC_PAGE_SIZE
    d2h_on_caller_thread = [0]
    caller_tid = threading.get_ident()

    def _device_get_checked(tree):
        if threading.get_ident() == caller_tid:
            d2h_on_caller_thread[0] += 1
        return tree

    monkeypatch.setattr(engine_mod.jax, "device_get", _device_get_checked)

    with make_manager(use_pinned_host=False, max_host_pages=32) as tier:
        eng = _engine_for_close(engine_mod, tier)
        eng._pending_turn_think_meta = {}
        eng.think_time_predictor = affinity_mod.AgentThinkTimePredictorV3()
        eng._extract_gkv_page_fn = lambda _gkv, phys: _make_fake_dev_page(int(phys))
        eng._snap_extract_fn = lambda *args: ((), (), None)
        eng._write_through_worker = AsyncWriteThroughMirrorWorker(
            tier,
            store_host_mirror_fn=eng._store_host_mirror,
            prefix_cache=eng.prefix_cache,
            max_pending=16,
            device_get_fn=_device_get_checked,
        )
        eng._async_turn_parker = AsyncTurnParker(eng._materialize_and_commit_turn_park)
        try:
            # 2 prefill pages + 2 decode-generated pages = 4 full pages (page-aligned turn)
            tokens = [11] * (4 * ps)
            hashes = compute_page_hashes(tokens, page_size=ps)
            eng.prefix_cache.insert_or_pin_page(None, hashes[0], 1)
            eng.prefix_cache.insert_or_pin_page(hashes[0], hashes[1], 2)
            sess = engine_mod.LiveSession(
                session_id="decode-wt",
                slot_id=3,
                token_ids=tokens,
                page_table=[1, 2, 3, 4],
                cached_page_hashes=[hashes[0], hashes[1]],
                prompt_token_count=2 * ps,
            )
            eng.sessions[sess.session_id] = sess
            eng.close_session(sess.session_id, finish_reason="tool_calls")

            # ZERO synchronous `jax.device_get` happened on the caller thread during `close_session()`!
            assert d2h_on_caller_thread[0] == 0

            eng.flush_prefix_snapshots(timeout=5.0)
            tier.flush_d2h(timeout=5.0)

            # All 4 pages (including decode-generated pages 2 and 3) + final boundary snapshot in Tier-2!
            for h in hashes:
                assert tier.get_restore_page(h) is not None
            _, final_snap = tier.get_restore_page(hashes[-1])
            assert final_snap is not None
            assert final_snap.boundary_tokens == 4 * ps
        finally:
            eng._async_turn_parker.close()
            eng._write_through_worker.close()


def test_inflight_write_through_eviction_handoff_zero_duplicate_extract(monkeypatch):
    """Evicting a page while its write-through transfer is in flight performs 0 extra extracts,
    demotes cleanly on completion, and `_find_deepest_tier2_restore_hashes` awaits the in-flight page.
    """
    ps = engine_mod.BLOCKSPEC_PAGE_SIZE
    gate = threading.Event()
    entered = threading.Event()
    extract_calls: list[int] = []

    def _extract(_gkv, phys):
        extract_calls.append(int(phys))
        return _make_fake_dev_page(int(phys))

    with make_manager(use_pinned_host=False, max_host_pages=16) as tier:
        eng = _engine_for_close(engine_mod, tier)
        eng._extract_gkv_page_fn = _extract
        eng._write_through_worker = AsyncWriteThroughMirrorWorker(
            tier,
            store_host_mirror_fn=eng._store_host_mirror,
            prefix_cache=eng.prefix_cache,
            max_pending=8,
            device_get_fn=lambda x: x,
            before_device_get_hook=lambda: (entered.set(), gate.wait(timeout=5.0)),
        )
        try:
            tokens = [55] * (2 * ps)
            hashes = compute_page_hashes(tokens, page_size=ps)
            snap = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=2 * ps)
            eng.prefix_cache.insert_or_pin_page(None, hashes[0], 10)
            eng.prefix_cache.insert_or_pin_page(hashes[0], hashes[1], 11, snapshot=snap)

            # Submit both pages to write-through; page 0 enters worker and waits on gate.
            assert eng._write_through_worker.submit_page(hashes[0], lambda: _extract(None, 10), boundary_tokens=ps)
            assert entered.wait(timeout=5.0)
            assert eng._write_through_worker.submit_page(
                hashes[1], lambda: _extract(None, 11), snapshot=snap, boundary_tokens=2 * ps
            )
            assert extract_calls == [10, 11]

            # Evict both pages while BOTH are still in-flight!
            eng.prefix_cache.release_pages(hashes)
            freed = eng._evict_prefix_pages_with_tier2_mirror(2)
            assert sorted(freed) == [10, 11]
            # Zero duplicate device extracts!
            assert extract_calls == [10, 11]

            # Release at the wait boundary, not 10ms into a 15ms timeout.
            # This also proves the lookup actually asks for the in-flight pages.
            wait = eng._write_through_worker.wait_for_hashes

            def release_on_wait(page_hashes, **kwargs):
                assert tuple(page_hashes) == tuple(hashes)
                gate.set()
                return wait(page_hashes, **kwargs)

            monkeypatch.setattr(eng._write_through_worker, "wait_for_hashes", release_on_wait)
            target, missing = eng._find_deepest_tier2_restore_hashes(tokens + [999])
            assert target == tuple(hashes)
            assert missing == 2

            # Both pages were demoted to host-only (`hbm_resident == False`, `host_resident == True`)!
            for h in hashes:
                in_host, in_hbm, _, _ = tier.get_entry_metadata(h)
                assert in_host is True and in_hbm is False
            assert eng._write_through_worker.stats()["demoted_after_store"] == 2
        finally:
            gate.set()
            eng._write_through_worker.close()


def test_burst_eviction_default_budget_64_sliced_16_and_285k_zero_drop(monkeypatch):
    """Default `TORAD_TPU_MAX_MIRROR_PAGES_PER_EVICT` is 64 (in 16-page `device_get` slices),
    and a 285K (278-page) pre-mirrored session demotes 100% of its chain with 0 drops.
    """
    monkeypatch.delenv("TORAD_TPU_MAX_MIRROR_PAGES_PER_EVICT", raising=False)
    monkeypatch.delenv("TORAD_TPU_HICACHE_WRITE_THROUGH", raising=False)
    assert engine_mod.LiveTPUv3Engine._evict_mirror_budget() == 64
    assert engine_mod.LiveTPUv3Engine._hicache_write_through_enabled() is True

    monkeypatch.setenv("TORAD_TPU_HICACHE_WRITE_THROUGH", "0")
    assert engine_mod.LiveTPUv3Engine._hicache_write_through_enabled() is False
    monkeypatch.delenv("TORAD_TPU_HICACHE_WRITE_THROUGH", raising=False)

    ps = engine_mod.BLOCKSPEC_PAGE_SIZE
    d2h_batch_sizes: list[int] = []

    def _spy_device_get(tree):
        if isinstance(tree, list):
            d2h_batch_sizes.append(len(tree))
        return tree

    monkeypatch.setattr(engine_mod.jax, "device_get", _spy_device_get)

    # Part A: 48 unmirrored pages burst-evicted with default budget 64 -> 3 x 16-page slices, 0 dropped!
    with make_manager(use_pinned_host=False, max_host_pages=80) as tier:
        eng = _engine_for_close(engine_mod, tier)
        eng._extract_gkv_page_fn = lambda _gkv, phys: _make_fake_dev_page(int(phys))
        toks_48 = [3] * (48 * ps)
        h_48 = compute_page_hashes(toks_48, page_size=ps)
        snap_48 = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=48 * ps)
        for idx, h in enumerate(h_48):
            eng.prefix_cache.insert_or_pin_page(
                h_48[idx - 1] if idx else None, h, idx + 1, snapshot=(snap_48 if idx == 47 else None)
            )
        eng.prefix_cache.release_pages(h_48)
        freed = eng._evict_prefix_pages_with_tier2_mirror(48)
        assert len(freed) == 48
        assert d2h_batch_sizes == [16, 16, 16]
        assert all(tier.get_restore_page(h) is not None for h in h_48)

    # Part B: 285K-token (278-page) pre-mirrored session demotes 100% of its 278 pages in O(1), 0 drops!
    d2h_batch_sizes.clear()
    with make_manager(use_pinned_host=False, max_hbm_pages=300, max_host_pages=300) as tier:
        eng = _engine_for_close(engine_mod, tier)
        eng._extract_gkv_page_fn = lambda _gkv, phys: _make_fake_dev_page(int(phys))
        toks_278 = list(range(278 * ps))
        h_278 = compute_page_hashes(toks_278, page_size=ps)
        snap_278 = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=278 * ps)
        shared_dummy_page = make_page(1, page_size=ps)
        for idx, h in enumerate(h_278):
            eng.prefix_cache.insert_or_pin_page(
                h_278[idx - 1] if idx else None, h, idx + 1, snapshot=(snap_278 if idx == 277 else None)
            )
            tier.insert_page(
                h,
                shared_dummy_page,
                snapshot=(snap_278 if idx == 277 else None),
                boundary_tokens=(idx + 1) * ps,
            )
            tier.mirror_page_async(h)
        tier.flush_d2h(timeout=10.0)
        eng.prefix_cache.release_pages(h_278)

        freed_278 = eng._evict_prefix_pages_with_tier2_mirror(278)
        assert len(freed_278) == 278
        assert d2h_batch_sizes == []  # 0 D2H copies during 278-page bulk eviction!
        target, missing = eng._find_deepest_tier2_restore_hashes(toks_278 + [999999])
        assert len(target) == 278
        assert missing == 278


# --------------------------------------------------------------------------- #
# 2. Continuum Tool-Call Think-Time TTL & KVFlow Eviction Ordering
# --------------------------------------------------------------------------- #
def test_think_time_predictor_soft_ttl_tool_vs_stop_and_prefix_observation():
    """`AgentThinkTimePredictorV3` grants bounded soft-TTL for tool pauses, 0s for terminal `stop`,
    adapts online, and observes multi-turn arrivals by prefix hash without `x-torad-session-id`.
    """
    clock = _FakeClock(1000.0)
    pred = affinity_mod.AgentThinkTimePredictorV3(
        clock=clock, default_tool_ttl_s=15.0, max_tool_ttl_s=45.0, lead_time_s=1.5
    )

    # Cold start: terminal stop -> 0s; tool_calls -> 15s; subagent_wait -> bounded <= 45s.
    assert pred.compute_soft_retention_ttl_s(finish_reason="stop") == 0.0
    assert pred.compute_soft_retention_ttl_s(finish_reason="tool_calls") == pytest.approx(15.0)
    assert pred.compute_soft_retention_ttl_s(
        assistant_tool_names=["Bash"], finish_reason="tool_calls"
    ) == pytest.approx(15.0)
    sub_ttl = pred.compute_soft_retention_ttl_s(
        assistant_tool_names=["Agent"], finish_reason="tool_calls"
    )
    assert 15.0 <= sub_ttl <= 45.0

    # Observe tool-call completion + prefix-based next-turn arrival (no explicit session header!).
    chain = (b"p0" * 16, b"p1" * 16)
    entry, ttl, deadline = pred.observe_completed_turn_and_deadline(
        "prefix:turn1",
        tenant_id="agent-team",
        assistant_tool_names=["Read"],
        finish_reason="tool_calls",
        page_hashes=chain,
    )
    assert ttl == pytest.approx(15.0)
    assert deadline == pytest.approx(1015.0)
    assert entry.pause_category == "fast_tool"

    # Terminal stop returns deadline == 0.0.
    _, stop_ttl, stop_dl = pred.observe_completed_turn_and_deadline(
        "prefix:stop1", tenant_id="agent-team", finish_reason="stop", page_hashes=(b"s0" * 16,)
    )
    assert stop_ttl == 0.0 and stop_dl == 0.0

    # Returning turn matches by deepest prefix hash -> increments `turns_observed`!
    clock.advance(2.0)
    elapsed = pred.record_next_turn_arrived_for_prefix(chain)
    assert elapsed == pytest.approx(2.0)
    st = pred.stats()
    assert st["turns_observed"] == 1
    assert st["tool_call_turns"] == 1
    assert st["terminal_stop_turns"] == 1
    assert st["soft_ttl_windows_granted"] == 1

    # After 8 fast 2.0s observations, soft-TTL adapts smoothly downward toward ~3.5s (bounded > 0).
    for i in range(8):
        h = (f"fast-{i}".encode().ljust(32, b"0"),)
        pred.observe_completed_turn_and_deadline(
            f"f-{i}", tenant_id="agent-team", assistant_tool_names=["Read"], finish_reason="tool_calls", page_hashes=h
        )
        clock.advance(2.0)
        assert pred.record_next_turn_arrived_for_prefix(h) == pytest.approx(2.0)
    adapted = pred.compute_soft_retention_ttl_s(
        tenant_id="agent-team", assistant_tool_names=["Read"], finish_reason="tool_calls"
    )
    assert 2.0 <= adapted < 6.0


def test_kvflow_continuum_eviction_protects_tool_window_and_never_starves():
    """Unpinned terminal `stop` and expired leaves evict BEFORE active tool-call think-window leaves;
    expired think windows revert to true LRU; allocations NEVER starve when only think-window leaves remain.
    """
    clock = _FakeClock(100.0)
    ps = 16
    cache = TurnAwarePrefixCacheV3(page_size=ps, clock=clock, compact_snapshots=False)

    # Branch A (older, t=100): tool_calls pause -> active think deadline = 115.0!
    ha = compute_page_hashes([1] * (2 * ps), page_size=ps)
    cache.insert_or_pin_page(None, ha[0], 1)
    cache.insert_or_pin_page(ha[0], ha[1], 2)
    cache.release_pages(ha, tool_think_deadline=115.0, finish_reason="tool_calls")

    # Branch B (newer, t=105): terminal `stop` -> deadline = 0.0!
    clock.advance(5.0)  # now=105
    hb = compute_page_hashes([2] * (2 * ps), page_size=ps)
    cache.insert_or_pin_page(None, hb[0], 3)
    cache.insert_or_pin_page(hb[0], hb[1], 4)
    cache.release_pages(hb, tool_think_deadline=0.0, finish_reason="stop")

    # Branch C (t=106): short tool_calls pause -> deadline = 109.0 (expires soon!)
    clock.advance(1.0)  # now=106
    hc = compute_page_hashes([3] * ps, page_size=ps)
    cache.insert_or_pin_page(None, hc[0], 5)
    cache.release_pages(hc, tool_think_deadline=109.0, finish_reason="tool_calls")

    # At t=110: Branch B is terminal `stop` (t=105), Branch C is EXPIRED (109 <= 110, t=106),
    # Branch A is STILL PROTECTED (110 < 115, t=100)!
    clock.advance(4.0)  # now=110
    # Evict 3 pages -> MUST evict B1(4), B0(3), C0(5), keeping ALL of active tool-call Branch A (1, 2)!
    ev1 = cache.evict_pages(3)
    assert ev1 == [4, 3, 5]
    assert ha[0] in cache and ha[1] in cache
    assert cache.stats()["stop_or_expired_evictions"] == 3
    assert cache.stats()["think_window_forced_evictions"] == 0

    # At t=110, ONLY active think-window Branch A remains -> eviction MUST NOT starve!
    ev2 = cache.evict_pages(2)
    assert ev2 == [2, 1]
    assert cache.cached_page_count == 0
    assert cache.stats()["think_window_forced_evictions"] == 2


def test_kvflow_continuum_evicts_expired_tool_leaf_in_true_lru_order_and_protects_parked_tool_turns():
    """Once a tool-call leaf's think deadline expires, it returns to LRU ordering;
    and parked terminal `stop` turns unpark BEFORE active tool-call leaves or parked tool turns.
    """
    clock = _FakeClock(200.0)
    ps = 16
    cache = TurnAwarePrefixCacheV3(page_size=ps, clock=clock, compact_snapshots=False)

    # 1. Expired think-window leaf (t=200, deadline=210) vs newer stop leaf (t=205) checked at t=215:
    ha = compute_page_hashes([10] * ps, page_size=ps)
    cache.insert_or_pin_page(None, ha[0], 10)
    cache.release_pages(ha, tool_think_deadline=210.0, finish_reason="tool_calls")

    clock.advance(5.0)  # now=205
    hb = compute_page_hashes([20] * ps, page_size=ps)
    cache.insert_or_pin_page(None, hb[0], 20)
    cache.release_pages(hb, tool_think_deadline=0.0, finish_reason="stop")

    clock.advance(10.0)  # now=215 (ha expired at 210, older last_access=200 < hb's 205!)
    assert cache.evict_pages(1) == [10]
    assert cache.evict_pages(1) == [20]

    # 2. Unpinned active tool-call leaf (30) vs parked terminal `stop` turn (40, 41) vs parked tool turn (50):
    h_unpinned_tool = compute_page_hashes([30] * ps, page_size=ps)
    cache.insert_or_pin_page(None, h_unpinned_tool[0], 30)
    cache.release_pages(h_unpinned_tool, tool_think_deadline=clock() + 15.0, finish_reason="tool_calls")

    # Parked terminal `stop` turn (longer -> higher raw MARCONI utility, yet MUST evict FIRST!)
    stop_toks = [40] * (2 * ps)
    cache.commit_completed_turn(
        stop_toks,
        [40, 41],
        boundary_snapshot=BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=2 * ps),
        release_caller_pins=True,
        finish_reason="stop",
        tool_think_deadline=0.0,
    )
    # Parked active tool-call turn (shorter -> lower raw MARCONI utility, protected by deadline=now+20s!)
    tool_toks = [50] * ps
    cache.commit_completed_turn(
        tool_toks,
        [50],
        boundary_snapshot=BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=ps),
        release_caller_pins=True,
        finish_reason="tool_calls",
        tool_think_deadline=clock() + 20.0,
    )

    # Evicting 2 pages MUST evict parked terminal `stop` turn [41, 40], leaving BOTH active tool entries intact!
    ev_stop = cache.evict_pages(2)
    assert ev_stop == [41, 40]
    assert h_unpinned_tool[0] in cache
    assert cache.parked_turn_count() == 1

    # Evicting 2 more pages MUST NOT starve -> evicts unpinned tool leaf (30), then parked tool turn (50)!
    ev_rest = cache.evict_pages(2)
    assert ev_rest == [30, 50]
    assert cache.cached_page_count == 0


def test_shared_internal_prefix_inherits_max_descendant_protection_and_beats_unshared_leaves():
    """Shared internal nodes (`child_count > 1` or multi-session hit count) inherit the maximum
    think-time protection across descendants and outlive unshared single-session cold leaves.
    """
    clock = _FakeClock(500.0)
    ps = 16
    cache = TurnAwarePrefixCacheV3(page_size=ps, clock=clock, compact_snapshots=False)

    # Shared root S0 -> 3 children: A1 (`stop`), B1 (`tool_calls`, t+15), C1 (`tool_calls`, t+30).
    root_toks = [77] * ps
    ha = compute_page_hashes(root_toks + [101] * ps, page_size=ps)
    hb = compute_page_hashes(root_toks + [102] * ps, page_size=ps)
    hc = compute_page_hashes(root_toks + [103] * ps, page_size=ps)
    assert ha[0] == hb[0] == hc[0]
    s0 = ha[0]

    cache.insert_or_pin_page(None, s0, 1)
    cache.insert_or_pin_page(s0, ha[1], 2)
    cache.insert_or_pin_page(None, s0, 999)  # dedup hit #1
    cache.insert_or_pin_page(s0, hb[1], 3)
    cache.insert_or_pin_page(None, s0, 998)  # dedup hit #2
    cache.insert_or_pin_page(s0, hc[1], 4)

    cache.release_pages(hc, tool_think_deadline=530.0, finish_reason="tool_calls")
    cache.release_pages(hb, tool_think_deadline=515.0, finish_reason="tool_calls")
    # Terminal `stop` on sibling A MUST NOT wipe S0's inherited protection from B & C!
    cache.release_pages(ha, tool_think_deadline=0.0, finish_reason="stop")

    s0_ent = cache.get_entry(s0)
    assert s0_ent is not None
    assert s0_ent.is_shared_prefix is True
    assert s0_ent.effective_think_deadline == pytest.approx(530.0)

    # Add an unrelated NEWER single-session unshared branch U0 (t=540, terminal `stop`)
    clock.advance(40.0)  # now=540 (all think windows now expired!)
    hu = compute_page_hashes([200] * ps, page_size=ps)
    cache.insert_or_pin_page(None, hu[0], 50)
    cache.release_pages(hu, tool_think_deadline=0.0, finish_reason="stop")

    # Evict 4 pages at t=540: A1(2), B1(3), C1(4), AND unshared newer U0(50) MUST ALL evict
    # BEFORE shared multi-agent prefix root S0(1)!
    ev4 = cache.evict_pages(4)
    assert set(ev4) == {2, 3, 4, 50}
    assert s0 in cache
    # Evicting 1 more reclaims S0(1) cleanly (zero starvation).
    assert cache.evict_pages(1) == [1]


def test_engine_close_and_resume_wires_think_time_predictor_automatically():
    """`LiveTPUv3Engine` infers `tool_calls` vs `stop` from generated tokens at `close_session`
    and observes returning turns on `_match_and_bind_prefix_cache` without HTTP session headers.
    """
    clock = _FakeClock(300.0)
    ps = engine_mod.BLOCKSPEC_PAGE_SIZE
    tool_tok_id = 99999

    eng = _engine_for_close(engine_mod, None)
    eng.enable_turn_parking = True
    eng._pending_turn_think_meta = {}
    eng.think_time_predictor = affinity_mod.AgentThinkTimePredictorV3(clock=clock)
    eng.prefix_cache = TurnAwarePrefixCacheV3(
        page_size=ps, clock=clock, compact_snapshots=False, think_time_predictor=eng.think_time_predictor
    )
    eng.tokenizer = SimpleNamespace(
        get_vocab=lambda: {CONTENT_TOOL_JSON: tool_tok_id},
        decode=lambda ids: "Bash",
    )
    snap = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=ps)
    eng.capture_slot_boundary = lambda sid, boundary_tokens: snap
    eng.capture_subpage_tail = lambda *a, **k: None
    eng.restore_slot_boundary = lambda sid, s: None
    eng._ensure_initial_prefill_pages = lambda sess, total, start_pos=0: None
    eng._uses_paged_dspark_kv = lambda: False

    # Turn 1 generates `<|content_invoke_tool_json|>` -> inferred as `tool_calls` ("Bash" -> shell_exec)!
    prompt_t1 = [7] * (ps - 4)
    gen_t1 = [10, 11, tool_tok_id, 12]
    full_t1 = prompt_t1 + gen_t1
    h_t1 = compute_page_hashes(full_t1, page_size=ps)
    eng.sessions["t1"] = engine_mod.LiveSession(
        session_id="t1",
        slot_id=1,
        token_ids=full_t1,
        page_table=[101],
        cached_page_hashes=[],
        prompt_token_count=len(prompt_t1),
    )
    eng.close_session("t1")
    assert eng.think_time_predictor.stats()["tool_call_turns"] == 1
    assert eng.think_time_predictor.stats()["soft_ttl_windows_granted"] == 1
    assert eng.prefix_cache.get_entry(h_t1[0]).effective_think_deadline == pytest.approx(315.0)

    # Turn 2 arrives 4.5s later matching Turn 1's prefix -> observes elapsed pause (`turns_observed == 1`)!
    clock.advance(4.5)
    sess_t2 = engine_mod.LiveSession(session_id="t2", slot_id=2)
    eng._match_and_bind_prefix_cache(sess_t2, full_t1 + [88, 89], h_t1)
    assert eng.think_time_predictor.stats()["turns_observed"] == 1
    assert eng.prefix_cache_stats()["think_time_predictor"]["turns_observed"] == 1


# --------------------------------------------------------------------------- #
# 3. Default-On Compact Snapshots & Radix Subpage Cache + Lossless Round-Trip
# --------------------------------------------------------------------------- #
def test_compact_snapshots_and_radix_subpage_defaults_and_env_escape_hatches(monkeypatch):
    """Both `compact_snapshots` and `enable_radix_subpage` default ON, with `=0` env escape hatches."""
    monkeypatch.delenv("TORAD_TPU_COMPACT_SNAPSHOTS", raising=False)
    monkeypatch.delenv("TORAD_TPU_RADIX_SUBPAGE", raising=False)
    c_default = TurnAwarePrefixCacheV3(page_size=16)
    assert c_default.compact_snapshots is True
    assert c_default.enable_radix_subpage is True
    assert c_default._radix is not None
    assert c_default.stats()["compact_snapshots"] is True
    assert c_default.stats()["radix_subpage"]["enabled"] is True

    monkeypatch.setenv("TORAD_TPU_COMPACT_SNAPSHOTS", "0")
    monkeypatch.setenv("TORAD_TPU_RADIX_SUBPAGE", "0")
    c_disabled = TurnAwarePrefixCacheV3(page_size=16)
    assert c_disabled.compact_snapshots is False
    assert c_disabled.enable_radix_subpage is False
    assert c_disabled._radix is None
    assert c_disabled.stats()["compact_snapshots"] is False
    assert c_disabled.stats()["radix_subpage"]["enabled"] is False


@pytest.mark.parametrize("hybrid", [False, True])
def test_compact_snapshots_lossless_roundtrip_with_paged_dspark_and_tier2_restore(hybrid: bool):
    """Compacted `BoundarySnapshot` + 4-tensor paged `dspark_state` cuts host RAM, passes
    `boundary_dspark_compatible`, and round-trips through `match_prompt`, `match_prefix`,
    `evict_pages_with_meta`, and Tier-2 restore cleanly.
    """
    ps = 16
    cache = TurnAwarePrefixCacheV3(page_size=ps, compact_snapshots=True, enable_radix_subpage=True)
    snap = _make_large_boundary_snapshot(boundary_tokens=2 * ps, hybrid=hybrid, seed=9)
    raw_bytes = snap.nbytes
    toks = list(range(1000, 1000 + 2 * ps))
    hashes = compute_page_hashes(toks, page_size=ps)

    cache.insert_or_pin_page(None, hashes[0], 1)
    cache.insert_or_pin_page(hashes[0], hashes[1], 2, snapshot=snap)
    stored_entry = cache.get_entry(hashes[1])
    assert isinstance(stored_entry.snapshot, CompactBoundarySnapshotV3)
    assert stored_entry.snapshot.nbytes < raw_bytes
    assert cache.stats()["compacted_snapshots"] >= 1
    assert cache.stats()["compacted_bytes_saved"] > 0

    # `boundary_dspark_compatible` handles BOTH raw `BoundarySnapshot` and `CompactBoundarySnapshotV3`!
    eng = _engine_for_close(engine_mod, None)
    eng.dkv = SimpleNamespace(k_pages_glob=object())
    assert eng.boundary_dspark_compatible(snap) is True
    assert eng.boundary_dspark_compatible(stored_entry.snapshot) is True

    # `match_prefix` & `match_prompt` materialize full `BoundarySnapshot` with lossless SWA/Conv/pos/rnn!
    cache.release_pages(hashes)
    m_pref = cache.match_prefix(toks + [777])
    assert isinstance(m_pref.snapshot, BoundarySnapshot)
    assert len(m_pref.snapshot.swa_state) == (10 if hybrid else 5)
    assert len(m_pref.snapshot.dspark_state) == 4
    for a, b in zip(snap.swa_state, m_pref.snapshot.swa_state):
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))
    for a, b in zip(snap.conv_state, m_pref.snapshot.conv_state):
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))
    # DSpark ctx_pos and last_f_rnn are bit-exact; k_ctx/v_ctx cosine > 0.9999.
    np.testing.assert_array_equal(snap.dspark_state[2], m_pref.snapshot.dspark_state[2])
    np.testing.assert_array_equal(snap.dspark_state[3].view(np.uint8), m_pref.snapshot.dspark_state[3].view(np.uint8))
    for idx in (0, 1):
        xa = np.asarray(snap.dspark_state[idx], dtype=np.float32).ravel()
        xb = np.asarray(m_pref.snapshot.dspark_state[idx], dtype=np.float32).ravel()
        cos = float(np.dot(xa, xb) / (np.linalg.norm(xa) * np.linalg.norm(xb) + 1e-12))
        assert cos > 0.9999
    cache.release_pages(m_pref.page_hashes)

    # `evict_pages_with_meta` decompresses compacted snapshots cleanly for Tier-2 / NVMe!
    evicted = cache.evict_pages_with_meta(2)
    assert len(evicted) == 2
    ev_h1 = next(item for item in evicted if item[0] == hashes[1])
    assert isinstance(ev_h1[2], BoundarySnapshot)
    assert len(ev_h1[2].dspark_state) == 4


def test_snapshot_callback_shares_the_stored_payload_with_the_host_tier(tmp_path):
    cache = TurnAwarePrefixCacheV3(page_size=16, compact_snapshots=True)
    tokens = list(range(16))
    h, = cache.compute_page_hashes(tokens)
    raw = _make_large_boundary_snapshot(boundary_tokens=len(tokens))
    cache.insert_or_pin_page(None, h, 7)
    with make_manager(use_pinned_host=False, nvme_cache_dir=str(tmp_path)) as tier:
        tier.insert_page(h, make_page(1))
        cache.set_on_snapshot_attached(tier.attach_snapshot)
        assert cache.set_snapshot(h, raw)
        stored = cache.get_entry(h).snapshot
        assert isinstance(stored, CompactBoundarySnapshotV3)
        assert stored.nbytes < raw.nbytes
        assert tier.get_entry_metadata(h)[2] is stored
        assert tier.stats()["snapshot_bytes"] == stored.nbytes

        tier.demote_to_host(h)
        released = tier.evict_host_bytes(tier.host_pool.bytes_per_page, include_snapshots=False)
        assert released["bytes_freed"] == tier.host_pool.bytes_per_page
        assert released["snapshot_bytes_unlinked"] == stored.nbytes
        assert not tier.has_page(h)
        assert tier._nvme_tier.flush()
        page, boundary = tier.get_restore_page(h)
        np.testing.assert_array_equal(page.k, make_page(1).k)
        np.testing.assert_array_equal(boundary.swa_state[0], raw.swa_state[0])


@pytest.mark.parametrize("timing", ["already-resident", "from-prefix", "during-store"])
def test_write_through_keeps_the_compact_snapshot_until_restore(timing):
    cache = TurnAwarePrefixCacheV3(page_size=16, compact_snapshots=True)
    h, = cache.compute_page_hashes(list(range(16)))
    raw = _make_large_boundary_snapshot(boundary_tokens=16)
    cache.insert_or_pin_page(None, h, 1)
    with make_manager(use_pinned_host=False) as tier:
        eng = _engine_for_close(engine_mod, tier)

        def store(key, host_page, **metadata):
            if timing == "during-store":
                # Publish after the worker took its metadata, before the tier entry exists.
                assert metadata["snapshot"] is None
                assert cache.set_snapshot(key, raw)
            eng._store_host_mirror(key, host_page, **metadata)

        if timing != "during-store":
            assert cache.set_snapshot(h, raw)
        if timing == "already-resident":
            tier.insert_page(h, make_page(1))
            tier.demote_to_host(h)
        with AsyncWriteThroughMirrorWorker(tier, prefix_cache=cache, store_host_mirror_fn=store) as wt:
            cache.set_on_snapshot_attached(wt.attach_snapshot_if_inflight)
            supplied = cache.get_entry(h).snapshot if timing == "already-resident" else None
            assert wt.submit_page(h, _make_fake_dev_page(1, page_size=16),
                                  snapshot=supplied, is_host_ready=True)
            assert wt.flush()
            stored = cache.get_entry(h).snapshot
            assert isinstance(stored, CompactBoundarySnapshotV3)
            assert tier.get_entry_metadata(h)[2] is stored
            _, restored = eng._verified_tier_restore_page(h)
            assert isinstance(restored, BoundarySnapshot)
            np.testing.assert_array_equal(restored.swa_state[0], raw.swa_state[0])


def test_radix_subpage_default_enabled_serves_midpage_sibling_forks(monkeypatch):
    """Default `TurnAwarePrefixCacheV3()` (no explicit flag) enables `radix_subpage` COW forks."""
    monkeypatch.delenv("TORAD_TPU_RADIX_SUBPAGE", raising=False)
    ps = 16
    cache = TurnAwarePrefixCacheV3(page_size=ps)
    shared = list(range(3000, 3000 + 2 * ps + 5))
    bs = _make_large_boundary_snapshot(boundary_tokens=len(shared), hybrid=False, seed=3)
    tail = SubPageTailSnapshot(
        k_tail=np.ones((5, 4), dtype=np.int8),
        v_tail=np.ones((5, 4), dtype=np.int8),
        k_sc_tail=np.ones((5, 2), dtype=np.int16),
        v_sc_tail=np.ones((5, 2), dtype=np.int16),
        tail_tokens=tuple(shared[-5:]),
        total_tokens=len(shared),
        boundary_snapshot=bs,
    )
    cache.insert_subpage_branch(shared, [801, 802], boundary_snapshot=bs, tail_snapshot=tail)
    for sib in range(3):
        m = cache.match_prompt(shared + [9000 + sib])
        assert m.source == "radix_subpage"
        assert m.matched_tokens == len(shared)
        assert isinstance(m.boundary_snapshot, BoundarySnapshot)
        assert m.tail_snapshot is not None
        assert isinstance(m.tail_snapshot.boundary_snapshot, BoundarySnapshot)
        cache.release_pages(m.page_hashes)
    assert cache.stats()["radix_subpage_hits"] == 3


# --------------------------------------------------------------------------- #
# 4. Cython 3.x Directive & Translation Check
# --------------------------------------------------------------------------- #
def test_edited_serving_files_preserve_cython_directive_and_compile(tmp_path: Path):
    """Every edited serving `.py` preserves `# cython: annotation_typing=False` and compiles cleanly."""
    modules = (sp_mod, pc_mod, affinity_mod, engine_mod)
    for mod in modules:
        src = Path(mod.__file__).read_text(encoding="utf-8")
        first_line = src.splitlines()[0].strip()
        assert first_line == "# cython: annotation_typing=False", f"Missing Cython directive in {mod.__file__}"

    cython = pytest.importorskip("Cython")
    for mod in (sp_mod, pc_mod, affinity_mod):
        c_out = tmp_path / f"{Path(mod.__file__).stem}.c"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "cython",
                "-3",
                "-X",
                "annotation_typing=False,binding=True,embedsignature=False",
                "-o",
                str(c_out),
                str(Path(mod.__file__)),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Cython {cython.__version__} failed on {mod.__file__}:\n{proc.stderr}"
        assert c_out.stat().st_size > 0
