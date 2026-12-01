import hashlib
import os
import random
import shutil
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from models.inkling2_small.serving import gcs_r2_model_pack_cache as pack_cache

ArtifactDescriptor = pack_cache.ArtifactDescriptor
VerifiedRangeChunkCacheV3 = pack_cache.VerifiedRangeChunkCacheV3


def descriptor(data, *, chunk_size=8, version="etag-1", with_sha=True):
    hashes = (
        tuple(
            hashlib.sha256(data[start : start + chunk_size]).hexdigest()
            for start in range(0, len(data), chunk_size)
        )
        if with_sha
        else ()
    )
    return ArtifactDescriptor("weights", "https://example.test/weights", len(data), version, hashes)


def chunk_path(directory, artifact, index):
    identity = f"{artifact.artifact_id}|{artifact.version_tag}|{index}"
    return directory / (hashlib.sha256(identity.encode()).hexdigest() + ".pkc")


def no_network(*args):
    pytest.fail(f"unexpected remote fetch: {args}")


def test_exact_ranges_and_tail_reuse_after_restart(tmp_path):
    data = bytes(range(35))
    artifact = descriptor(data)
    cache = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8)
    calls = []

    def fetch(uri, first, last):
        assert uri == artifact.uri
        calls.append((first, last))
        return data[first : last + 1]

    assert cache.read_range(artifact, 3, 18, fetch_fn=fetch) == data[3:21]
    assert cache.read_range(artifact, 33, 2, fetch_fn=fetch) == data[33:]
    assert sorted(calls) == [(0, 7), (8, 15), (16, 23), (32, 34)]
    stats = cache.stats()
    assert (stats.cache_misses, stats.bytes_fetched_remote) == (4, 27)

    cache.prefetch_artifact(artifact, fetch_fn=fetch)
    assert calls.count((24, 31)) == 1
    restarted = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8)
    assert restarted.stats().disk_bytes_used == sum(p.stat().st_size for p in tmp_path.glob("*.pkc"))
    assert restarted.read_range(artifact, 0, len(data), fetch_fn=no_network) == data
    stats = restarted.stats()
    assert (stats.cache_hits, stats.bytes_from_nvme) == (5, len(data))
    assert stats.bytes_fetched_remote == 0

    rng = random.Random(2301)
    for _ in range(100):
        start = rng.randrange(len(data) + 1)
        end = rng.randrange(start, len(data) + 1)
        assert restarted.read_range(artifact, start, end - start, fetch_fn=no_network) == data[start:end]


def test_changed_version_never_serves_old_weights_even_without_hashes(tmp_path):
    old = b"original"
    new = b"new bytes"[: len(old)]
    cache = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8)
    artifact = descriptor(old, with_sha=False)
    assert cache.read_range(artifact, 0, len(old), fetch_fn=lambda *_: old) == old

    bumped = descriptor(new, version="etag-2", with_sha=False)
    assert cache.read_range(bumped, 0, len(new), fetch_fn=lambda *_: new) == new
    assert cache.read_range(artifact, 0, len(old), fetch_fn=no_network) == old


@pytest.mark.parametrize("damage", ["magic", "truncated", "trailing", "crc", "sha"])
def test_corrupt_chunk_is_discarded_and_refetched_once(tmp_path, damage):
    data = b"model-v1"
    artifact = descriptor(data)
    cache = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8)
    cache.read_range(artifact, 0, 8, fetch_fn=lambda *_: data)
    path = chunk_path(tmp_path, artifact, 0)
    header = struct.Struct(">7sII")
    assert path.read_bytes() == header.pack(b"TRPK3\x00\x01", 8, zlib.crc32(data)) + data

    frame = path.read_bytes()
    changed_payload = b"not-valid"[:8]
    damaged = {
        "magic": b"?" + frame[1:],
        "truncated": frame[:-1],
        "trailing": frame + b"x",
        "crc": frame[: header.size] + changed_payload,
        "sha": header.pack(b"TRPK3\x00\x01", 8, zlib.crc32(changed_payload)) + changed_payload,
    }[damage]
    path.write_bytes(damaged)
    calls = []

    def fetch(uri, first, last):
        calls.append((first, last))
        return data

    assert cache.read_range(artifact, 1, 6, fetch_fn=fetch) == data[1:7]
    assert calls == [(0, 7)]
    assert cache.stats().corrupt_quarantines == 1
    assert cache.read_range(artifact, 0, 8, fetch_fn=no_network) == data


@pytest.mark.parametrize("bad", [b"short", b"bad-hash", b"longer-than-requested"])
def test_invalid_remote_bytes_are_not_published(tmp_path, bad):
    data = b"model-v1"
    artifact = descriptor(data)
    cache = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8)
    with pytest.raises(ValueError):
        cache.read_range(artifact, 0, 8, fetch_fn=lambda *_: bad)
    assert list(tmp_path.glob("*.pkc")) == []
    assert cache.read_range(artifact, 0, 8, fetch_fn=lambda *_: data) == data


def test_four_overlapping_reads_share_one_remote_fetch(tmp_path):
    data = b"model-v1"
    artifact = descriptor(data)
    cache = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8)
    ready = threading.Barrier(5)
    fetching = threading.Event()
    release = threading.Event()
    calls = []

    def fetch(uri, first, last):
        calls.append((first, last))
        fetching.set()
        assert release.wait(10)
        return data

    def load(offset):
        ready.wait(10)
        return cache.read_range(artifact, offset, 3, fetch_fn=fetch)

    with ThreadPoolExecutor(max_workers=4) as loaders:
        futures = [loaders.submit(load, i) for i in range(4)]
        try:
            ready.wait(10)
            assert fetching.wait(10)
        finally:
            release.set()
        assert [f.result() for f in futures] == [data[i : i + 3] for i in range(4)]
    assert calls == [(0, 7)]
    assert cache.stats().cache_misses == 1


def test_prefetch_runs_separate_chunks_concurrently_and_honors_worker_limit(tmp_path):
    data = bytes(range(48))
    artifact = descriptor(data)
    cache = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8, max_parallel_fetches=2)
    pairs = threading.Barrier(2)
    lock = threading.Lock()
    active = peak = 0

    def fetch(uri, first, last):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        pairs.wait(10)  # A serial implementation cannot reach the barrier.
        with lock:
            active -= 1
        return data[first : last + 1]

    assert cache.prefetch_artifact(artifact, fetch_fn=fetch) == {
        "chunks": 6,
        "cache_hits": 0,
        "cache_misses": 6,
        "bytes_from_nvme": 0,
        "bytes_fetched_remote": 48,
    }
    assert peak == 2
    assert cache.read_range(artifact, 0, 48, fetch_fn=no_network) == data


def test_lru_uses_disk_mtimes_on_restart_and_persists_hits(tmp_path):
    data = bytes(range(24))
    artifact = descriptor(data)
    framed_size = 8 + struct.calcsize(">7sII")

    def fetch(uri, first, last):
        return data[first : last + 1]

    cache = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8, max_cache_bytes=2 * framed_size)
    cache.read_range(artifact, 0, 8, fetch_fn=fetch)
    cache.read_range(artifact, 8, 8, fetch_fn=fetch)
    first = chunk_path(tmp_path, artifact, 0)
    second = chunk_path(tmp_path, artifact, 1)
    os.utime(first, (1, 1))
    os.utime(second, (2, 2))

    cache = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8, max_cache_bytes=2 * framed_size)
    cache.read_range(artifact, 0, 1, fetch_fn=no_network)
    cache = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8, max_cache_bytes=2 * framed_size)
    cache.read_range(artifact, 16, 8, fetch_fn=fetch)

    assert first.exists()
    assert not second.exists()
    assert cache.stats().evicted_chunks == 1
    assert cache.stats().disk_bytes_used == 2 * framed_size
    smaller = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8, max_cache_bytes=framed_size)
    assert smaller.stats().disk_bytes_used == framed_size
    assert smaller.stats().evicted_chunks == 1


def test_chunk_too_large_for_budget_is_read_but_not_stored(tmp_path):
    data = b"model-v1"
    artifact = descriptor(data)
    cache = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8, max_cache_bytes=5)
    assert cache.read_range(artifact, 2, 4, fetch_fn=lambda *_: data) == data[2:6]
    assert cache.stats().disk_bytes_used == 0
    assert list(tmp_path.iterdir()) == []


def test_invalid_ranges_do_not_fetch_and_empty_ranges_return_immediately(tmp_path):
    cache = VerifiedRangeChunkCacheV3(tmp_path, chunk_size_bytes=8)
    artifact = descriptor(b"model-v1")
    for offset, length in [(-1, 2), (0, -1), (7, 2), (9, 0)]:
        with pytest.raises(ValueError):
            cache.read_range(artifact, offset, length, fetch_fn=no_network)
    assert cache.read_range(artifact, 8, 0, fetch_fn=no_network) == b""
    assert cache.prefetch_artifact(descriptor(b""), fetch_fn=no_network)["chunks"] == 0


def test_cython_translates_cache_with_production_directives(tmp_path):
    pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(pack_cache.__file__).name
    shutil.copyfile(pack_cache.__file__, source)
    cythonize(
        [Extension("_gcs_r2_model_pack_cache_test", [str(source)])],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert source.with_suffix(".c").stat().st_size > 0
