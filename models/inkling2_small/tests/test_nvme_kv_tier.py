"""Tests for nvme_kv_tier (Tier-3 disk store + warm-restart manifest)."""

from __future__ import annotations

import hashlib
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pytest

import ml_dtypes

from models.inkling2_small.serving.prefix_cache import BoundarySnapshot
from models.inkling2_small.serving.prefix_cache import compute_page_hashes
from models.inkling2_small.serving.session_parking import TurnAwarePrefixCacheV3
from models.inkling2_small.serving.nvme_kv_tier import (
    NVMeKVTierV3,
    WarmRestartCacheManifestV3,
    load_warm_restart_manifest,
    restore_into_tiered_and_prefix_cache,
    save_warm_restart_manifest,
)
from models.inkling2_small.serving.tiered_kv_manager import KVPage, TieredKVManagerV3


def _bf16(arr):
    return np.asarray(arr, dtype=ml_dtypes.bfloat16)


def _make_page(seed: int = 0, *, kv_dtype: str = "int8", page_size: int = 8,
               num_layers: int = 2, num_kv_heads: int = 1, num_chips: int = 1,
               head_dim: int = 4) -> KVPage:
    rng = np.random.default_rng(seed)
    shape = (num_chips, num_layers, num_kv_heads, page_size, head_dim)
    if kv_dtype == "int4":
        k = rng.integers(-8, 8, size=shape, dtype=np.int8).astype(ml_dtypes.int4)
        v = rng.integers(-8, 8, size=shape, dtype=np.int8).astype(ml_dtypes.int4)
    else:
        k = rng.integers(-127, 127, size=shape, dtype=np.int8)
        v = rng.integers(-127, 127, size=shape, dtype=np.int8)
    sc_shape = (num_chips, num_layers, num_kv_heads, page_size)
    k_sc = _bf16(rng.random(sc_shape))
    v_sc = _bf16(rng.random(sc_shape))
    return KVPage(k=k, v=v, k_scales=k_sc, v_scales=v_sc)


def _boundary_snapshot(page_size: int = 8, *, boundary_tokens: int | None = None) -> BoundarySnapshot:
    swa = (
        np.arange(4, dtype=ml_dtypes.bfloat16).reshape(4),
        np.arange(4, dtype=np.int8).reshape(4),
        np.arange(4, dtype=np.int32).reshape(4),
    )
    conv = (np.arange(6, dtype=np.float32),)
    return BoundarySnapshot(
        swa_state=swa,
        conv_state=conv,
        dspark_state=None,
        boundary_tokens=boundary_tokens if boundary_tokens is not None else page_size,
    )


def _hash(n: int) -> bytes:
    return hashlib.sha256(n.to_bytes(8, "little")).digest()


def test_put_get_roundtrip_int8(tmp_path):
    store = NVMeKVTierV3(tmp_path)
    page = _make_page(1, kv_dtype="int8")
    h = _hash(1)
    nbytes = store.put_page(h, page, boundary_tokens=1024)
    assert nbytes > 0
    got = store.get_page(h)
    assert got is not None
    p, snap, bt = got
    assert bt == 1024
    assert snap is None
    assert p.k.dtype == np.int8
    np.testing.assert_array_equal(p.k, page.k)
    np.testing.assert_array_equal(p.v, page.v)
    np.testing.assert_array_equal(np.asarray(p.k_scales), np.asarray(page.k_scales))
    np.testing.assert_array_equal(np.asarray(p.v_scales), np.asarray(page.v_scales))
    store.close()


def test_put_get_roundtrip_int4(tmp_path):
    store = NVMeKVTierV3(tmp_path)
    page = _make_page(2, kv_dtype="int4")
    h = _hash(2)
    store.put_page(h, page)
    p, snap, bt = store.get_page(h)
    assert "int4" in str(p.k.dtype)
    assert np.array_equal(np.asarray(p.k).astype(np.int32), np.asarray(page.k).astype(np.int32))
    assert np.array_equal(np.asarray(p.v).astype(np.int32), np.asarray(page.v).astype(np.int32))
    assert p.k_scales.dtype == ml_dtypes.bfloat16
    store.close()


def test_boundary_snapshot_roundtrip(tmp_path):
    store = NVMeKVTierV3(tmp_path)
    page = _make_page(3)
    snap = _boundary_snapshot(boundary_tokens=512)
    h = _hash(3)
    store.put_page(h, page, snapshot=snap, boundary_tokens=512)
    _, got, bt = store.get_page(h)
    assert bt == 512
    assert got is not None
    assert got.boundary_tokens == 512
    for a, b in zip(got.swa_state, snap.swa_state):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    assert got.conv_state[0].dtype == np.float32
    assert got.swa_state[0].dtype == ml_dtypes.bfloat16
    assert got.swa_state[2].dtype == np.int32
    store.close()


def test_dedup_and_snapshot_backfill(tmp_path):
    store = NVMeKVTierV3(tmp_path)
    page = _make_page(4)
    h = _hash(4)
    n1 = store.put_page(h, page)
    n2 = store.put_page(h, page)  # dedup, no rewrite
    assert n1 == n2
    assert store.stats()["pages_on_disk"] == 1
    snap = _boundary_snapshot(boundary_tokens=8)
    n3 = store.put_page(h, page, snapshot=snap)  # backfill snapshot
    assert n3 >= 0
    _, got, _ = store.get_page(h)
    assert got is not None and got.boundary_tokens == 8
    store.close()


def test_crc_corruption_quarantine(tmp_path):
    store = NVMeKVTierV3(tmp_path)
    page = _make_page(5)
    h = _hash(5)
    store.put_page(h, page)
    path = next(tmp_path.rglob("*.kvp"))
    data = path.read_bytes()
    data = data[:20] + bytes([data[20] ^ 0xFF]) + data[21:]
    path.write_bytes(data)
    assert store.get_page(h) is None
    assert store.stats()["corrupt_files_quarantined"] == 1
    assert not path.exists()
    assert store.get_page(h) is None  # gone for good, no crash
    store.close()


def test_truncated_file_quarantine(tmp_path):
    store = NVMeKVTierV3(tmp_path)
    page = _make_page(6)
    h = _hash(6)
    store.put_page(h, page)
    path = next(tmp_path.rglob("*.kvp"))
    with open(path, "r+b") as f:
        f.truncate(path.stat().st_size // 2)
    assert store.get_page(h) is None
    assert store.stats()["corrupt_files_quarantined"] == 1
    store.close()


def test_max_disk_bytes_lru_eviction(tmp_path):
    probe = NVMeKVTierV3(tmp_path / "probe")
    size = probe.put_page(_hash(100), _make_page(100))
    probe.close()
    store = NVMeKVTierV3(tmp_path / "lru", max_disk_bytes=int(size * 2.5))
    a, b, c = _hash(101), _hash(102), _hash(103)
    store.put_page(a, _make_page(101))
    store.put_page(b, _make_page(102))
    store.get_page(a)  # make 'a' recently used
    store.put_page(c, _make_page(103))  # should evict b
    assert store.has_page(a)
    assert not store.has_page(b)
    assert store.has_page(c)
    assert store.stats()["evictions"] >= 1
    store.close()


def test_ttl_cold_sweep(tmp_path):
    tick = [1000.0]
    store = NVMeKVTierV3(tmp_path, ttl_cold_s=100.0, clock=lambda: tick[0])
    h1, h2 = _hash(201), _hash(202)
    store.put_page(h1, _make_page(201))
    tick[0] += 50
    store.put_page(h2, _make_page(202))
    tick[0] += 60  # h1 is now 110s old, h2 is 60s
    removed = store.sweep_ttl()
    assert h1 in removed
    assert h2 not in removed
    assert store.has_page(h2)
    assert store.stats()["ttl_evictions"] == 1
    store.close()


def test_index_rebuild_after_crash(tmp_path):
    store = NVMeKVTierV3(tmp_path)
    h = _hash(301)
    store.put_page(h, _make_page(301))
    store.close()
    idx = tmp_path / "index.json"
    idx.unlink()  # simulate crash before index persist / lost index
    store2 = NVMeKVTierV3(tmp_path)
    assert store2.has_page(h)
    got = store2.get_page(h)
    assert got is not None
    store2.close()


def test_async_put_flush(tmp_path):
    store = NVMeKVTierV3(tmp_path)
    hashes = [_hash(400 + i) for i in range(6)]
    for i, h in enumerate(hashes):
        assert store.put_page_async(h, _make_page(400 + i)) > 0
    assert store.flush(timeout=10.0)
    for h in hashes:
        assert store.has_page(h)
    assert store.stats()["async_writes_completed"] >= 6
    store.close()


def test_async_dedups(tmp_path):
    store = NVMeKVTierV3(tmp_path)
    h = _hash(500)
    store.put_page(h, _make_page(500))
    store.put_page_async(h, _make_page(500))
    assert store.flush(timeout=5)
    assert store.stats()["pages_on_disk"] == 1
    store.close()


def test_pinned_prefix_and_parked_turn_warm_restart(tmp_path):
    page_size = 8
    tokens = list(range(100, 100 + page_size))

    tiered = TieredKVManagerV3(
        num_chips=1,
        page_size=page_size,
        num_layers=1,
        num_kv_heads=1,
        head_dim=4,
        kv_dtype="int8",
        max_hbm_pages=8,
        max_host_pages=16,
    )
    pc = TurnAwarePrefixCacheV3(page_size=page_size, max_snapshots=8)
    page = _make_page(42, page_size=page_size, num_layers=1, num_kv_heads=1, head_dim=4)
    hashes = compute_page_hashes(tokens, page_size=page_size)
    phys = tiered.insert_page(hashes[0], page)
    _, _ = pc.insert_or_pin_page(None, hashes[0], phys, snapshot=_boundary_snapshot(page_size))
    pc.pin_prefix(tokens, name="sys")

    # Park a turn
    turn_tokens = list(range(200, 200 + page_size))
    turn_hashes = compute_page_hashes(turn_tokens, page_size=page_size)
    turn_page = _make_page(43, page_size=page_size, num_layers=1, num_kv_heads=1, head_dim=4)
    turn_phys = tiered.insert_page(turn_hashes[0], turn_page)
    snap = _boundary_snapshot(page_size, boundary_tokens=page_size)
    pc.commit_completed_turn(
        turn_tokens,
        [turn_phys],
        boundary_snapshot=snap,
    )

    stats = save_warm_restart_manifest(tmp_path, prefix_cache=pc, tiered_kv=tiered)
    assert stats["pinned_prefixes"] == 1
    assert stats["parked_turns"] == 1
    assert stats["pages_written"] == 2
    assert stats["missing_pages"] == 0

    # Simulate restart: fresh tiered manager + fresh prefix cache
    tiered2 = TieredKVManagerV3(
        num_chips=1,
        page_size=page_size,
        num_layers=1,
        num_kv_heads=1,
        head_dim=4,
        kv_dtype="int8",
        max_hbm_pages=8,
        max_host_pages=16,
    )
    pc2 = TurnAwarePrefixCacheV3(page_size=page_size, max_snapshots=8)
    restored = restore_into_tiered_and_prefix_cache(
        tmp_path, tiered_kv=tiered2, prefix_cache=pc2
    )
    assert restored["pinned_prefixes"] == 1
    assert restored["parked_turns"] == 1
    assert restored["tiered_pages"] == 2
    assert restored["missing_pages"] == 0

    pins = pc2.list_pinned_prefixes()
    assert len(pins) == 1 and pins[0]["name"] == "sys"
    assert pc2.parked_turn_count() == 1
    tiered.close()
    tiered2.close()


def test_snapshot_upgrade_uses_only_the_extra_disk_bytes(tmp_path):
    page = _make_page(42)
    snap = _boundary_snapshot()
    h, neighbor = _hash(1), _hash(2)
    with NVMeKVTierV3(tmp_path / "probe") as probe:
        upgraded_size = probe.put_page(h, page, snapshot=snap)
        neighbor_size = probe.put_page(neighbor, page)
    with NVMeKVTierV3(tmp_path / "tight", max_disk_bytes=upgraded_size + neighbor_size + 64) as store:
        store.put_page(h, page)
        store.put_page(neighbor, page)
        store.put_page(h, page, snapshot=snap)
        assert store.has_page(neighbor)
        assert store.get_page(h)[1] is not None
        assert store.stats()["evictions"] == 0


def test_failed_overwrite_and_unlink_keep_disk_index_and_bytes(tmp_path, monkeypatch):
    from models.inkling2_small.serving import nvme_kv_tier as module

    h = _hash(91)
    with NVMeKVTierV3(tmp_path) as store:
        page = _make_page(91)
        size = store.put_page(h, page)
        path = next(tmp_path.rglob("*.kvp"))
        original = path.read_bytes()

        def fail(*_args, **_kwargs):
            raise OSError("injected disk failure")

        with monkeypatch.context() as patch:
            patch.setattr(module.os, "replace", fail)
            with pytest.raises(OSError):
                store.put_page(h, page, snapshot=_boundary_snapshot())
        assert store.has_page(h) and store.stats()["disk_bytes_used"] == size
        assert path.read_bytes() == original
        assert not list(tmp_path.rglob("*.tmp*"))

        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", fail)
            with pytest.raises(OSError):
                store.delete_page(h)
        assert store.has_page(h) and store.stats()["disk_bytes_used"] == size
        assert store.delete_page(h)
        assert not store.has_page(h) and store.stats()["disk_bytes_used"] == 0


def test_async_writer_survives_one_write_failure(tmp_path, monkeypatch):
    from models.inkling2_small.serving import nvme_kv_tier as module

    fail_hash, good_hash = _hash(80), _hash(81)
    write = module._atomic_write

    def fail_once(path, payload):
        if path.stem == fail_hash.hex():
            raise OSError("injected disk failure")
        return write(path, payload)

    monkeypatch.setattr(module, "_atomic_write", fail_once)
    store = NVMeKVTierV3(tmp_path, async_workers=1)
    try:
        store.put_page_async(fail_hash, _make_page())
        assert store.flush(timeout=2)
        store.put_page_async(good_hash, _make_page())
        assert store.flush(timeout=2), "later writes lost their worker"
        assert store.has_page(good_hash) and not store.has_page(fail_hash)
        assert store.stats()["write_errors"] == 1
        assert store.stats()["async_writes_completed"] == 2
    finally:
        if store.flush(timeout=0):
            store.close()


def test_async_write_limit_reserves_space_before_serializing(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started, release = Event(), Event()
    with NVMeKVTierV3(tmp_path, max_pending_writes=1) as store:
        build = store._build_file

        def blocked_build(*args):
            started.set()
            assert release.wait(5)
            return build(*args)

        monkeypatch.setattr(store, "_build_file", blocked_build)
        with ThreadPoolExecutor(max_workers=1) as workers:
            first = workers.submit(store.put_page_async, _hash(82), _make_page())
            try:
                assert started.wait(5)
                with pytest.raises(BufferError):
                    store.put_page_async(_hash(83), _make_page())
            finally:
                release.set()
            assert first.result(timeout=5) > 0
        assert store.flush(timeout=2)
        assert store.has_page(_hash(82)) and not store.has_page(_hash(83))


def test_async_snapshotless_write_losing_the_race_preserves_snapshot(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started, release = Event(), Event()
    h = _hash(84)
    with NVMeKVTierV3(tmp_path) as store:
        build = store._build_file

        def slow_snapshotless(page, snapshot, boundary_tokens):
            if snapshot is None:
                started.set()
                assert release.wait(5)
            return build(page, snapshot, boundary_tokens)

        monkeypatch.setattr(store, "_build_file", slow_snapshotless)
        with ThreadPoolExecutor(max_workers=1) as workers:
            pending = workers.submit(store.put_page_async, h, _make_page())
            try:
                assert started.wait(5)
                store.put_page(h, _make_page(), snapshot=_boundary_snapshot(), boundary_tokens=8)
            finally:
                release.set()
            pending.result(timeout=5)
        assert store.flush(timeout=2)
        _, snapshot, tokens = store.get_page(h)
        assert snapshot is not None and snapshot.boundary_tokens == tokens == 8


@pytest.mark.parametrize("indexed", [False, True])
def test_ttl_rebases_persisted_access_to_a_new_monotonic_epoch(tmp_path, monkeypatch, indexed):
    from models.inkling2_small.serving import nvme_kv_tier as module

    wall = [1_700_000_000.0]
    monkeypatch.setattr(module.time, "time", lambda: wall[0])
    h = _hash(60)
    with NVMeKVTierV3(tmp_path, clock=lambda: 10_000.0) as store:
        store.put_page(h, _make_page())
        wall[0] += 50
        if indexed:
            assert store.get_page(h) is not None
    if not indexed:
        (tmp_path / "index.json").unlink()
    tick = [3.0]
    wall[0] += 40
    with NVMeKVTierV3(tmp_path, ttl_cold_s=100, clock=lambda: tick[0]) as reopened:
        assert not reopened.sweep_ttl()
        tick[0] += 25
        assert (reopened.sweep_ttl() == [h]) is not indexed
        tick[0] += 70
        assert not reopened.has_page(h) or reopened.sweep_ttl() == [h]


@pytest.mark.parametrize("turns", [
    [[1, 2, 3]],
    [list(range(8)) + [90], list(range(8)) + [91]],
])
def test_warm_manifest_preserves_full_turn_identity(tmp_path, turns):
    original = TurnAwarePrefixCacheV3(page_size=8, max_snapshots=8)
    with NVMeKVTierV3(tmp_path) as store:
        for index, tokens in enumerate(turns):
            hashes = compute_page_hashes(tokens, page_size=8)
            pages = [10, 11 + index] if hashes else [11 + index]
            original.commit_completed_turn(tokens, pages, boundary_snapshot=_boundary_snapshot(boundary_tokens=len(tokens)))
            for h in hashes:
                store.put_page(h, _make_page())
        save_warm_restart_manifest(tmp_path, prefix_cache=original, nvme=store)
        assert not store._closed
    new_cache = TurnAwarePrefixCacheV3(page_size=8, max_snapshots=8)
    restored = restore_into_tiered_and_prefix_cache(tmp_path, prefix_cache=new_cache)
    assert restored["parked_turns"] == len(turns)
    assert new_cache.parked_turn_count() == len(turns)
    assert set(new_cache._parked) == set(original._parked)


@pytest.mark.parametrize("fail_save", [False, True])
def test_warm_manifest_closes_only_owned_writer_on_success_and_failure(tmp_path, monkeypatch, fail_save):
    from models.inkling2_small.serving import nvme_kv_tier as module

    opened = []

    def capture(root_dir):
        opened.append(NVMeKVTierV3(root_dir))
        return opened[-1]

    def fail(*_args):
        raise OSError("injected manifest write failure")

    monkeypatch.setattr(module, "NVMeKVTierV3", capture)
    if fail_save:
        monkeypatch.setattr(WarmRestartCacheManifestV3, "save", fail)
    try:
        if fail_save:
            with pytest.raises(OSError):
                save_warm_restart_manifest(tmp_path)
        else:
            save_warm_restart_manifest(tmp_path)
        assert all(not thread.is_alive() for store in opened for thread in store._workers)
    finally:
        for store in opened:
            if not store._closed:
                store.close()


def test_manifest_bytes_roundtrip(tmp_path):
    m = WarmRestartCacheManifestV3()
    m.pinned_prefixes.append(
        {
            "name": "sys",
            "tokens": [1, 2, 3],
            "total_tokens": 3,
            "total_pages": 1,
            "page_hashes": ["ab" * 32],
            "tail_snapshot": None,
            "hits": 1,
            "created_at": 1.0,
        }
    )
    path = tmp_path / "warm_manifest"
    path.mkdir()
    m.save(tmp_path)
    loaded = load_warm_restart_manifest(tmp_path)
    assert loaded.pinned_prefixes[0]["tokens"] == [1, 2, 3]
    assert loaded.pinned_prefixes[0]["name"] == "sys"


def test_crc_frame_constant():
    from models.inkling2_small.serving import nvme_kv_tier as mod

    assert mod.MAGIC == b"TKVP3\x00\x00\x01"


def test_tiered_kv_manager_nvme_spill_and_promote_roundtrip(tmp_path):
    tick = [100.0]
    tiered = TieredKVManagerV3(
        num_chips=1,
        page_size=8,
        num_layers=1,
        num_kv_heads=1,
        head_dim=4,
        kv_dtype="int8",
        max_hbm_pages=4,
        max_host_pages=4,
        ttl_hot_s=10.0,
        ttl_warm_s=30.0,
        nvme_cache_dir=str(tmp_path),
        clock=lambda: tick[0],
    )
    try:
        h = _hash(909)
        orig_page = _make_page(909, page_size=8, num_layers=1, num_kv_heads=1, head_dim=4)
        snap = _boundary_snapshot(8, boundary_tokens=8)
        tiered.insert_page(h, orig_page, snapshot=snap, boundary_tokens=8)

        # Advance past both hot (10s) and warm (30s) TTLs -> demotes to DDR5 and spills to NVMe!
        tick[0] += 45.0
        swept = tiered.sweep_ttls()
        assert swept["demoted"] == 1
        assert swept["evicted"] == 1
        assert tiered._nvme_tier.flush(timeout=5.0)
        assert tiered.stats()["nvme_spills"] == 1
        assert tiered.stats()["entries"] == 0

        # Promote from Tier-3 NVMe back into Tier-1 HBM seamlessly!
        promoted = tiered.promote_pages_to_hbm([h])
        assert h in promoted
        assert tiered.stats()["nvme_promotions"] == 1
        restored = tiered.get_page(h)
        assert restored is not None
        np.testing.assert_array_equal(restored.k, orig_page.k)
        np.testing.assert_array_equal(restored.v, orig_page.v)
    finally:
        tiered.close()

