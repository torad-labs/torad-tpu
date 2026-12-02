"""CPU regressions for production engine ownership and background work."""

import sys
from threading import RLock
from types import SimpleNamespace

import pytest

from models.inkling2_small.serving.background_warmer import BackgroundShapeWarmer
from models.inkling2_small.serving.engine import LiveTPUv3Engine
from models.inkling2_small.serving.hang_watchdog import SchedulerHangWatchdogV3
from models.inkling2_small.serving.live_preemption import _hash_full_pages


def test_metrics_can_read_with_pending_worker_without_flushing():
    def unexpected():
        pytest.fail("metrics waited for async work")

    engine = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    engine.prefix_cache = SimpleNamespace(stats=lambda: {"pages": 3})
    engine._async_snapshotter = SimpleNamespace(pending_count=1, flush=unexpected, stats=dict)
    engine._async_turn_parker = SimpleNamespace(pending_count=1, flush=unexpected, stats=dict)
    engine.tiered_kv = None
    assert engine.prefix_cache_stats()["pages"] == 3


@pytest.mark.parametrize("free_slots,pending", [([], 0), ([1], 1)])
def test_idle_canary_skips_with_no_slot_or_pending_snapshot(free_slots, pending):
    engine = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    engine._exec_lock = RLock()
    engine.sessions = {}
    engine._free_slots = free_slots
    engine._async_snapshotter = SimpleNamespace(pending_count=pending)
    engine._async_turn_parker = None
    assert engine.run_numerical_canary_probe([1], skip_if_busy=True) is None


def test_preemption_hash_preserves_high_bits_and_preceding_context():
    assert _hash_full_pages([1, 2], 1, 2) != _hash_full_pages([257, 2], 1, 2)
    assert _hash_full_pages([1, 2], 2, 1)[1] != _hash_full_pages([3, 2], 2, 1)[1]


def test_watchdog_diagnoses_dead_detokenizer_without_stderr(monkeypatch):
    watchdog = SchedulerHangWatchdogV3(detok_alive_fn=lambda: False)
    monkeypatch.setattr(sys, "stderr", None)
    assert watchdog.check_once()
    assert watchdog.stall_reason == "detokenizer_thread_dead"


def test_failed_compile_cache_upload_leaves_entries_dirty(tmp_path):
    results = iter([0, 1])
    warmer = BackgroundShapeWarmer(
        compile_cache_dir=tmp_path, on_cache_dirty_fn=lambda: next(results)
    )
    (tmp_path / "new-cache").touch()
    warmer._sync_cache_if_dirty()
    warmer._sync_cache_if_dirty()
    assert warmer.status()["cache_uploads"] == 1


def test_post_commit_mirror_failure_cannot_free_cache_page_or_leak_slot(monkeypatch):
    from models.inkling2_small.serving import engine as runtime

    page_size = runtime.BLOCKSPEC_PAGE_SIZE
    engine = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    engine._exec_lock = RLock()
    engine._numerical_canary_probe_sid = None
    engine._async_turn_parker = engine._async_snapshotter = None
    engine.enable_turn_parking = True
    cache = engine.prefix_cache = runtime.TurnAwarePrefixCacheV3(page_size=page_size)
    engine.tiered_kv = object()
    engine._free_slots = []
    engine._free_pages = []
    tokens = list(range(page_size))
    h, = cache.compute_page_hashes(tokens)
    snap = runtime.BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=page_size)
    cache.insert_or_pin_page(None, h, 17, snapshot=snap)
    engine.sessions = {"s": SimpleNamespace(
        slot_id=2, token_ids=tokens, page_table=[17, 19], cached_page_hashes=[h],
    )}
    engine._capture_slot_boundary = lambda *args, **kwargs: snap

    def broken_mirror(*args, **kwargs):
        raise OSError("offload failed")

    monkeypatch.setattr(engine, "_mirror_page_to_host_tier", broken_mirror)
    engine.close_session("s")
    assert engine.sessions == {}
    assert engine._free_slots == [2]
    assert engine._free_pages == [19]
    assert cache.get_entry(h).refcount == 1
    assert cache.estimate_parked_match_tokens(tokens + [9]) == page_size


def test_failed_park_leaves_new_page_owned_by_caller(monkeypatch):
    from models.inkling2_small.serving.session_parking import TurnAwarePrefixCacheV3

    cache = TurnAwarePrefixCacheV3(page_size=2)
    tokens = [4, 5, 6, 7]
    h0, h1 = cache.compute_page_hashes(tokens)
    cache.insert_or_pin_page(None, h0, 11)

    def fail(_):
        raise RuntimeError("budget update failed")

    monkeypatch.setattr(cache, "_enforce_parked_budget", fail)
    with pytest.raises(RuntimeError, match="budget update failed"):
        cache.commit_completed_turn(tokens, [11, 12], already_cached_hashes=[h0], release_caller_pins=True)
    assert cache.get_entry(h0).refcount == 1
    assert cache.get_entry(h1) is None
    assert cache.evict_pages(2) == []


@pytest.mark.parametrize("field", ["probe_id", "prompt_sha256"])
def test_pinned_golden_must_match_active_probe(field):
    from dataclasses import replace

    from models.inkling2_small.serving.numerical_canary import (
        NumericalCanaryFingerprint,
        NumericalCanaryV3,
    )

    observe = lambda *args: ((11,), (-0.5,), False, 20)
    good = NumericalCanaryV3(observe, prompt_tokens=[1, 2, 3])
    assert good.run_boot_probe().ok
    fingerprint = NumericalCanaryFingerprint.from_dict(good.status()["baseline_fingerprint"])
    invalid = NumericalCanaryV3(
        observe, prompt_tokens=[1, 2, 3],
        pinned_fingerprint=replace(fingerprint, **{field: "different"}),
    )
    outcome = invalid.run_boot_probe()
    assert not outcome.ok
    assert field in str(invalid.status())


@pytest.mark.parametrize("status", [400, 403, 404, 409, 422])
def test_checkpoint_upload_does_not_retry_permanent_http_errors(monkeypatch, status):
    from models.inkling2_small.loader import sharded_checkpoint as checkpoint

    requests = []
    response = SimpleNamespace(status=status, read=lambda: b"rejected")
    connection = SimpleNamespace(
        request=lambda *args, **kwargs: requests.append(args),
        getresponse=lambda: response, close=lambda: None,
    )
    monkeypatch.setattr(checkpoint, "_get_gcs_bearer_token", lambda **kwargs: "mock-token")
    monkeypatch.setattr(checkpoint.http.client, "HTTPSConnection", lambda *args, **kwargs: connection)
    monkeypatch.setattr(checkpoint.time, "sleep", lambda delay: pytest.fail("retried permanent error"))
    with pytest.raises(OSError, match=f"HTTP {status}"):
        checkpoint._gcs_upload_bytes("gs://example-bucket/object", b"bytes")
    assert len(requests) == 1


def test_checkpoint_worker_does_not_write_http_200_into_nonzero_range():
    from models.inkling2_small.loader.sharded_checkpoint import _SHM_FETCH_WORKER_SRC

    # Load the subprocess definitions, not the stdin loop.
    worker = {}
    exec(_SHM_FETCH_WORKER_SRC.split("\npool = None\n", 1)[0], worker)
    output = bytearray(b"unchanged")

    def readinto(_):
        pytest.fail("ignored Range body must not be read")

    connection = SimpleNamespace(
        request=lambda *args, **kwargs: None, close=lambda: None,
        getresponse=lambda: SimpleNamespace(status=200, readinto=readinto),
    )
    worker["get_conn"] = lambda *args, **kwargs: connection
    with pytest.raises(ValueError, match="ignored non-zero range"):
        worker["fetch_range_into"]("http", "localhost", 80, "/", 4, 12, memoryview(output), False)
    assert output == b"unchanged"


@pytest.mark.parametrize("pin_for_session", [False, True])
def test_materialization_protects_existing_pages_and_accounts_for_allocated_pages(monkeypatch, pin_for_session):
    import numpy as np

    from models.inkling2_small.serving import engine as runtime

    engine = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    engine._exec_lock = RLock()
    engine.prefix_cache = runtime.TurnAwarePrefixCacheV3(page_size=2)
    h0, h1 = engine.prefix_cache.compute_page_hashes([5, 6, 7, 8])
    other, = engine.prefix_cache.compute_page_hashes([9, 10])
    for h, phys in ((h0, 17), (other, 23)):
        engine.prefix_cache.insert_or_pin_page(None, h, phys)
        engine.prefix_cache.release_pages([h])
    engine.global_kv_mode = "int8"
    engine._free_pages = []
    engine._drain_async_reclaims = lambda: None
    snap = runtime.BoundarySnapshot(boundary_tokens=4)
    payload = object()
    engine.tiered_kv = SimpleNamespace(get_restore_page=lambda _: (payload, snap))
    engine.gkv = {}
    engine._sharding_rep = None
    engine._put_sharded_np_tree = lambda tree: tree

    def pack(pages, phys, **kwargs):
        return np.asarray(phys), pages

    engine._batch_restore_gkv_pages_fn = (
        lambda gkv, indices, pages: gkv | dict(zip(map(int, indices), pages))
    )
    monkeypatch.setattr(runtime, "pack_host_pages_for_batch_restore", pack)
    hashes = [h0, h1]
    assert engine.materialize_handoff_pages(hashes, pin_for_session=pin_for_session) == [17, 23]
    assert engine.gkv[23] is payload
    assert engine.prefix_cache.get_entry(other) is None
    assert engine._free_pages == []
    if pin_for_session:
        assert engine.prefix_cache.evict_pages(2) == []
        engine.prefix_cache.release_pages(hashes)
    assert engine.prefix_cache.evict_pages(2) == [23, 17]


def test_tier_demotion_does_not_reissue_an_occupied_virtual_page():
    from models.inkling2_small.tests.test_tiered_kv_manager import make_manager, make_page

    with make_manager(max_hbm_pages=2) as manager:
        manager.insert_page(b"first", make_page(1))
        manager.insert_page(b"second", make_page(2))
        one = manager.insert_page(b"third", make_page(3), pinned=True)
        two = manager.insert_page(b"fourth", make_page(4), pinned=True)
        assert one != two
        assert manager.stats()["hbm_pages_used"] == 2


@pytest.mark.parametrize("retry_status", [200, 401])
def test_checkpoint_upload_refreshes_unauthorized_token_once(monkeypatch, retry_status):
    from models.inkling2_small.loader import sharded_checkpoint as checkpoint

    refreshes = []
    sent = []
    statuses = iter([401, retry_status])

    def token(*, force_refresh=False):
        refreshes.append(force_refresh)
        return "fresh-test-token" if force_refresh else "stale-test-token"

    connection = SimpleNamespace(
        request=lambda *a, headers, **kw: sent.append(headers["Authorization"]),
        getresponse=lambda: SimpleNamespace(status=next(statuses), read=lambda: b""),
        close=lambda: None,
    )
    monkeypatch.setattr(checkpoint, "_get_gcs_bearer_token", token)
    monkeypatch.setattr(checkpoint.http.client, "HTTPSConnection", lambda *a, **kw: connection)
    monkeypatch.setattr(checkpoint.time, "sleep", lambda _: pytest.fail("auth refresh should be immediate"))
    if retry_status == 401:
        with pytest.raises(OSError, match="HTTP 401"):
            checkpoint._gcs_upload_bytes("gs://example-bucket/object", b"bytes", retries=1)
    else:
        assert checkpoint._gcs_upload_bytes("gs://example-bucket/object", b"bytes", retries=1) == 5
    assert refreshes == [False, True]
    assert sent == ["Bearer stale-test-token", "Bearer fresh-test-token"]


def test_watchdog_detokenizer_health_agrees_and_probe_errors_are_unknown():
    dead = SchedulerHangWatchdogV3(detok_alive_fn=lambda: False)
    assert not dead.healthy
    assert not dead.status()["healthy"]
    assert dead.status()["detokenizer_alive"] is False

    def unavailable():
        raise RuntimeError("liveness unavailable")

    unknown = SchedulerHangWatchdogV3(detok_alive_fn=unavailable)
    assert not unknown.check_once()
    assert unknown.healthy
    assert unknown.status()["detokenizer_alive"] is None


def test_pinned_subpage_estimate_does_not_record_a_hit():
    from models.inkling2_small.serving.session_parking import TurnAwarePrefixCacheV3
    from models.inkling2_small.tests.test_session_parking import _tail_snapshot

    cache = TurnAwarePrefixCacheV3(page_size=4)
    tokens = list(range(3))
    cache.pin_prefix(tokens, tail_snapshot=_tail_snapshot(0, 3))
    stats = cache.stats()
    assert cache.estimate_parked_match_tokens(tokens + [99]) == len(tokens)
    assert cache.estimate_parked_match_tokens(tokens) == 0
    assert cache.stats() == stats


def test_idle_turn_parker_releases_completed_job_device_arrays():
    from weakref import ref

    from models.inkling2_small.serving.turn_continuity import AsyncTurnParker, PendingTurnParkJob

    class DeviceArray:
        pass

    parker = AsyncTurnParker(lambda job: (job.slot_id, []))
    try:
        buf = DeviceArray()
        live = ref(buf)
        parker.submit(PendingTurnParkJob(
            session_id="s", slot_id=1, token_ids=[], page_table=[], cached_page_hashes=[],
            device_boundary_tuple=(buf,), device_tail_tuple=None, tail_phys_page=None,
            submitted_at=0.0,
        ))
        del buf
        assert parker.flush(timeout=5)
        assert live() is None
    finally:
        parker.close()


def test_int4_scrubber_baseline_matches_the_mirrored_storage_format():
    import ml_dtypes

    from models.inkling2_small.serving.kv_page_checksum_scrubber import KVPageIntegrityScrubberV3
    from models.inkling2_small.tests.test_tiered_kv_manager import make_manager, make_page

    engine = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    engine.kv_page_scrubber = KVPageIntegrityScrubberV3()
    with make_manager(kv_dtype="int4") as tier:
        engine.tiered_kv = tier
        page = make_page(7, kv_dtype="int4")
        raw = page.k.astype(ml_dtypes.int4), page.v.astype(ml_dtypes.int4), page.k_scales, page.v_scales
        engine._store_host_mirror(b"int4", raw, snapshot=None, boundary_tokens=8)
        tier.flush_d2h(timeout=5)
        packed = tier.get_page(b"int4")
        assert str(packed.k.dtype) == "uint8"
        assert engine.kv_page_scrubber.verify_page(
            b"int4", packed.k, packed.v, packed.k_scales, packed.v_scales,
        ).ok


def test_layerwise_promotion_never_exposes_unloaded_layers():
    import numpy as np

    from models.inkling2_small.tests.test_tiered_kv_manager import make_manager, make_page

    with make_manager() as tier:
        page = make_page(3)
        tier.insert_page(b"host", page)
        tier.demote_to_host(b"host")
        # Streaming only the first layer leaves the other virtual HBM layers empty.
        assert tier.stream_pages_layerwise_to_hbm([b"host"], layer_ids=(0,)).wait(timeout=5)
        np.testing.assert_array_equal(tier.get_page(b"host").k, page.k)


def test_completing_swap_after_last_tier_ref_release_does_not_block_expiry():
    from models.inkling2_small.tests.test_tiered_kv_manager import make_manager, make_page

    with make_manager() as tier:
        tier.insert_page(b"swap", make_page(1))
        record = tier.swap_out_session("s", [b"swap"])
        tier.release_page(b"swap")
        tier.complete_swap(record)
        assert tier.sweep_ttls(now=1e30)["evicted"] == 1


def test_preemption_captures_and_restores_state_under_engine_lock(monkeypatch):
    from models.inkling2_small.serving.live_preemption import LivePreemptionCoordinatorV3
    from models.inkling2_small.tests.test_live_preemption import FakeEngine, fresh_stream, run_decode

    engine = FakeEngine()
    engine._exec_lock = RLock()
    act = fresh_stream(engine, "s", "t")
    run_decode(engine, act, 10)

    def locked(fn):
        def check(*args, **kwargs):
            assert engine._exec_lock._is_owned()
            return fn(*args, **kwargs)
        return check

    for name in (
        "_capture_slot_boundary", "_capture_subpage_tail", "_mirror_page_to_host_tier",
        "close_session", "open_session", "_restore_slot_boundary", "_restore_subpage_tail",
    ):
        monkeypatch.setattr(engine, name, locked(getattr(engine, name)))
    coordinator = LivePreemptionCoordinatorV3()
    coordinator.suspend_active_decode(engine, act)
    assert coordinator.pop_and_resume_next(engine).session_id == "s"


def test_system_pin_releases_temp_session_under_one_execution_lock():
    from models.inkling2_small.serving.session_parking import TurnAwarePrefixCacheV3

    engine = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    engine._exec_lock = RLock()
    engine.prefix_cache = TurnAwarePrefixCacheV3()
    opened = []

    def fail_after_open(sid, *args, **kwargs):
        assert engine._exec_lock._is_owned()
        opened.append(sid)
        raise RuntimeError("prefill failed after opening session")

    def close(sid, *, commit_turn):
        assert engine._exec_lock._is_owned() and not commit_turn
        opened.remove(sid)

    engine.prefill = fail_after_open
    engine.close_session = close
    with pytest.raises(RuntimeError, match="prefill failed"):
        engine.pin_system_prompt_tokens([1, 2])
    assert not opened


def _engine_for_close(runtime, tier):
    engine = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    engine._exec_lock = RLock()
    engine._numerical_canary_probe_sid = None
    engine._async_turn_parker = engine._async_snapshotter = None
    engine.enable_turn_parking = True
    engine.prefix_cache = runtime.TurnAwarePrefixCacheV3(page_size=runtime.BLOCKSPEC_PAGE_SIZE)
    engine._free_slots = []
    engine._free_pages = []
    engine.slots = engine.dkv = engine.gkv = object()
    engine.tiered_kv = tier
    engine.sessions = {}
    return engine


def test_queued_closes_bound_live_device_copies_and_preserve_the_full_prefix(monkeypatch):
    from threading import Event
    from weakref import WeakSet

    from models.inkling2_small.serving import engine as runtime
    from models.inkling2_small.serving.turn_continuity import AsyncTurnParker
    from models.inkling2_small.tests.test_tiered_kv_manager import make_manager, make_page

    monkeypatch.setenv("TORAD_TPU_MAX_MIRROR_PAGES_PER_CLOSE", "2")
    live = WeakSet()
    peak = 0
    started, unblock = Event(), Event()

    class DevicePage:
        def __init__(self, phys):
            page = make_page(phys)
            self.payload = (page.k, page.v, page.k_scales, page.v_scales)

    def extract(gkv, phys):
        nonlocal peak
        buf = DevicePage(int(phys))
        live.add(buf)
        peak = max(peak, len(live))
        return buf

    def device_get(tree):
        return runtime.jax.tree.map(
            lambda x: x.payload if isinstance(x, DevicePage) else x, tree
        )

    monkeypatch.setattr(runtime.jax, "device_get", device_get)
    size = runtime.BLOCKSPEC_PAGE_SIZE
    with make_manager(use_pinned_host=False) as tier:
        engine = _engine_for_close(runtime, tier)
        engine._snap_extract_fn = lambda *args: ((), (), None)
        engine._extract_gkv_page_fn = extract
        hashes = []

        def commit(job):
            started.set()
            if not unblock.wait(5):
                raise TimeoutError("test did not release the parker")
            return engine._materialize_and_commit_turn_park(job)

        parker = engine._async_turn_parker = AsyncTurnParker(commit)
        try:
            for i in range(2):
                tokens = [i + 1] * (5 * size)
                sess = runtime.LiveSession(
                    session_id=str(i), slot_id=i, token_ids=tokens,
                    page_table=list(range(i * 5 + 1, i * 5 + 6)),
                )
                hashes.append(engine.prefix_cache.compute_page_hashes(tokens))
                engine.sessions[sess.session_id] = sess
                engine.close_session(sess.session_id)
                assert started.wait(5)
            assert parker.pending_count == 2
            assert peak <= 2
            assert not live
            unblock.set()
            assert parker.flush(timeout=5)
            assert engine.prefix_cache.evict_pages(10)
            for chain in hashes:
                assert all(engine.prefix_cache.get_entry(h) is None for h in chain)
                assert all(tier.get_restore_page(h) is not None for h in chain)
                _, snapshot = tier.get_restore_page(chain[-1])
                assert snapshot.boundary_tokens == 5 * size
        finally:
            unblock.set()
            parker.close()


@pytest.mark.parametrize("limit", [0, 2])
def test_sync_close_refreshes_resident_pages_and_only_extracts_when_enabled(monkeypatch, limit):
    from models.inkling2_small.serving import engine as runtime
    from models.inkling2_small.tests.test_tiered_kv_manager import make_manager, make_page

    monkeypatch.setenv("TORAD_TPU_MAX_MIRROR_PAGES_PER_CLOSE", str(limit))
    size = runtime.BLOCKSPEC_PAGE_SIZE
    with make_manager(use_pinned_host=False) as tier:
        engine = _engine_for_close(runtime, tier)
        engine.enable_turn_parking = False
        tokens = [1] * (4 * size)
        hashes = engine.prefix_cache.compute_page_hashes(tokens)
        for idx, h in enumerate(hashes):
            engine.prefix_cache.insert_or_pin_page(hashes[idx - 1] if idx else None, h, idx + 1)
        snapshot = runtime.BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=size)
        engine.prefix_cache.set_snapshot(hashes[0], snapshot)
        tier.insert_page(hashes[0], make_page(0))
        if limit == 0:
            # A positive presence sample is stale by the time the refresh sees the other hashes.
            monkeypatch.setattr(tier, "has_page", lambda _: True)
        extracted = []

        def extract(gkv, phys):
            extracted.append(int(phys))
            page = make_page(int(phys))
            return page.k, page.v, page.k_scales, page.v_scales

        engine._extract_gkv_page_fn = extract
        engine.sessions["s"] = runtime.LiveSession(
            session_id="s", slot_id=0, token_ids=tokens,
            page_table=[1, 2, 3, 4], cached_page_hashes=list(hashes),
        )
        engine.close_session("s")
        assert extracted == ([2, 3, 4] if limit else [])
        assert tier.get_restore_page(hashes[0])[1] is snapshot
        assert (tier.get_restore_page(hashes[-1]) is not None) == bool(limit)


def test_commit_dspark_materialized_records_valid_draft_arbitrator_sources():
    from models.inkling2_small.serving import engine as runtime
    from models.inkling2_small.serving.multi_source_draft_arbitrator import (
        MultiSourceDraftArbitratorV3,
    )

    engine = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    engine._exec_lock = RLock()
    engine.weights = SimpleNamespace(unpadded_vocab_size=1024)
    engine._numerical_canary_nan_hook = None
    engine.draft_depth = 7
    engine.draft_arbitrator = MultiSourceDraftArbitratorV3(max_draft_depth=7)
    engine.grammar_tokens_accepted = 0
    engine.pld_tokens_accepted = 0
    engine._pld_arbiter = SimpleNamespace(update_session_pld_outcome=lambda *a, **kw: None)
    engine.dspark_steps = 0
    engine.dspark_accepted_total = 0
    engine.total_decode_tokens = 0
    engine.dspark_speedup_guard = None

    s_ds = runtime.LiveSession(session_id="ds", slot_id=0, token_ids=[1, 2])
    s_gram = runtime.LiveSession(
        session_id="gram", slot_id=1, token_ids=[1, 2], last_grammar_valid_len=3
    )
    s_pld = runtime.LiveSession(
        session_id="pld", slot_id=2, token_ids=[1, 2], last_pld_valid_len=4, last_pld_source="local_pld"
    )
    s_repo = runtime.LiveSession(
        session_id="repo", slot_id=3, token_ids=[1, 2], last_pld_valid_len=5, last_pld_source="repo_span"
    )
    engine.sessions = {"ds": s_ds, "gram": s_gram, "pld": s_pld, "repo": s_repo}

    engine.commit_dspark_materialized(
        ["ds", "gram", "pld", "repo"],
        [10, 20, 30, 40],
        [(11, 12, 13, 14), (21, 22, 23), (31, 32, 33, 34, 35), (41, 42)],
    )
    stats = engine.draft_arbitrator.stats()
    assert stats["source_proposed_tokens"]["dspark_neural"] == 7
    assert stats["source_accepted_tokens"]["dspark_neural"] == 3
    assert stats["source_proposed_tokens"]["tool_grammar"] == 3
    assert stats["source_accepted_tokens"]["tool_grammar"] == 2
    assert stats["source_proposed_tokens"]["local_pld"] == 4
    assert stats["source_accepted_tokens"]["local_pld"] == 4
    assert stats["source_proposed_tokens"]["repo_span"] == 5
    assert stats["source_accepted_tokens"]["repo_span"] == 1
    assert s_gram.last_grammar_valid_len == 0
    assert s_pld.last_pld_valid_len == 0
    assert s_repo.last_pld_valid_len == 0 and s_repo.last_pld_source == "local_pld"
