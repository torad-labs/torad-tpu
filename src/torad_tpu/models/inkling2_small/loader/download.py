"""Verified local chunks for immutable, versioned model pack artifacts."""

from __future__ import annotations

import hashlib
import io
import os
import struct
import tempfile
import threading
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path


# The fetcher must read the descriptor's immutable version, using inclusive bounds.
RangeFetchFn = Callable[[str, int, int], bytes]

_MAGIC = b"TRPK3\x00\x01"
_HEADER = struct.Struct(">7sII")  # magic, payload length, CRC32 (network byte order)
_HEX = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class ArtifactDescriptor:
    """An immutable artifact version and optional per-chunk SHA-256 hex digests."""

    artifact_id: str
    uri: str
    total_bytes: int
    version_tag: str
    chunk_sha256s: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChunkCacheStats:
    """Counters for actual chunk loads, not callers sharing an in-flight load."""

    cache_hits: int
    cache_misses: int
    bytes_from_nvme: int
    bytes_fetched_remote: int
    corrupt_quarantines: int
    evicted_chunks: int
    disk_bytes_used: int


class VerifiedRangeChunkCacheV3:
    """Disk-backed range cache with an instance-wide worker limit and singleflight.

    Use a directory dedicated to one chunk size and one active cache instance.
    Reopen it after restart to reuse its chunks. The budget counts framed cache
    files, excluding temporary writes while they are in progress.
    """

    def __init__(
        self,
        cache_dir: Path | str,
        *,
        chunk_size_bytes: int = 64 * 1024**2,
        max_cache_bytes: int = 128 * 1024**3,
        max_parallel_fetches: int = 8,
    ):
        if not 0 < chunk_size_bytes <= 0xFFFFFFFF:
            raise ValueError("chunk_size_bytes must fit in a positive uint32")
        if max_cache_bytes < 0 or max_parallel_fetches < 1:
            raise ValueError("cache budget must be nonnegative and worker count positive")

        self._directory = Path(cache_dir)
        self._directory.mkdir(parents=True, exist_ok=True)
        self._chunk_size = chunk_size_bytes
        self._max_cache_bytes = max_cache_bytes
        self._parallelism = max_parallel_fetches
        self._lock = threading.Lock()
        self._flights: dict[str, Future[tuple[bytes, bool]]] = {}
        self._hits = self._misses = self._nvme = self._remote = 0
        self._quarantines = self._evictions = 0

        # An interrupted writer may leave a staging file, but never a partial .pkc.
        for path in self._directory.glob(".pkc-*.tmp"):
            path.unlink(missing_ok=True)

        files = []
        for path in self._directory.glob("*.pkc"):
            key = path.stem
            if len(key) == 64 and all(c in _HEX for c in key) and path.is_file():
                info = path.stat()
                files.append((info.st_mtime_ns, key, info.st_size))
        self._lru = OrderedDict((key, size) for _, key, size in sorted(files))
        self._disk_bytes = sum(self._lru.values())
        self._evict()
        self._executor = ThreadPoolExecutor(
            max_workers=max_parallel_fetches, thread_name_prefix="model-pack-cache"
        )

    def _path(self, key: str) -> Path:
        return self._directory / (key + ".pkc")

    def _evict(self) -> None:
        # Caller holds the index lock after construction.
        while self._disk_bytes > self._max_cache_bytes:
            key = next(iter(self._lru))
            self._path(key).unlink(missing_ok=True)
            self._disk_bytes -= self._lru.pop(key)
            self._evictions += 1

    def _chunk_count(self, artifact: ArtifactDescriptor) -> int:
        if artifact.total_bytes < 0:
            raise ValueError("artifact size must be nonnegative")
        # The version is the last string field in the on-disk key's encoding.
        if "|" in artifact.version_tag:
            raise ValueError("version_tag cannot contain '|'")
        count = (artifact.total_bytes + self._chunk_size - 1) // self._chunk_size
        if artifact.chunk_sha256s and len(artifact.chunk_sha256s) != count:
            raise ValueError("expected one SHA-256 digest per artifact chunk")
        return count

    def _read_cached(self, key: str, size: int, sha256: str | None) -> bytes | None:
        path = self._path(key)
        with self._lock:
            try:
                stream = path.open("rb")
            except FileNotFoundError:
                self._disk_bytes -= self._lru.pop(key, 0)
                return None

        # An open file remains readable if another chunk's publication evicts it.
        with stream:
            header = stream.read(_HEADER.size)
            if len(header) == _HEADER.size:
                magic, stored_size, crc = _HEADER.unpack(header)
                if magic == _MAGIC and stored_size == size:
                    data = stream.read(size)
                    if (
                        len(data) == size
                        and not stream.read(1)
                        and zlib.crc32(data) == crc
                        and (sha256 is None or hashlib.sha256(data).hexdigest() == sha256)
                    ):
                        with self._lock:
                            if key in self._lru:
                                os.utime(stream.fileno(), None)
                                self._lru.move_to_end(key)
                            self._hits += 1
                            self._nvme += size
                        return data

        with self._lock:
            path.unlink(missing_ok=True)
            self._disk_bytes -= self._lru.pop(key, 0)
            self._quarantines += 1
        return None

    def _publish(self, key: str, data: bytes) -> None:
        framed_size = _HEADER.size + len(data)
        if framed_size > self._max_cache_bytes:
            return

        staging = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self._directory, prefix=".pkc-", suffix=".tmp", delete=False
            ) as stream:
                staging = Path(stream.name)
                stream.write(_HEADER.pack(_MAGIC, len(data), zlib.crc32(data)))
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            with self._lock:
                os.replace(staging, self._path(key))
                staging = None
                self._lru[key] = framed_size
                self._disk_bytes += framed_size
                self._evict()
        finally:
            if staging is not None:
                staging.unlink(missing_ok=True)

    def _load_chunk(
        self, key: str, artifact: ArtifactDescriptor, index: int, fetch_fn: RangeFetchFn
    ) -> tuple[bytes, bool]:
        try:
            first = index * self._chunk_size
            size = min(self._chunk_size, artifact.total_bytes - first)
            sha256 = artifact.chunk_sha256s[index].lower() if artifact.chunk_sha256s else None
            data = self._read_cached(key, size, sha256)
            if data is not None:
                return data, True

            with self._lock:
                self._misses += 1
            data = fetch_fn(artifact.uri, first, first + size - 1)
            with self._lock:
                self._remote += len(data)
            if len(data) != size:
                raise ValueError(f"chunk {index}: expected {size} bytes, fetched {len(data)}")
            if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
                raise ValueError(f"chunk {index}: remote SHA-256 mismatch")
            self._publish(key, data)
            return data, False
        finally:
            with self._lock:
                del self._flights[key]

    def _chunk_future(
        self, artifact: ArtifactDescriptor, index: int, fetch_fn: RangeFetchFn
    ) -> Future[tuple[bytes, bool]]:
        identity = f"{artifact.artifact_id}|{artifact.version_tag}|{index}"
        key = hashlib.sha256(identity.encode()).hexdigest()
        with self._lock:
            future = self._flights.get(key)
            if future is None:
                future = self._executor.submit(self._load_chunk, key, artifact, index, fetch_fn)
                self._flights[key] = future
            return future

    def _chunks(
        self, artifact: ArtifactDescriptor, indices: range, fetch_fn: RangeFetchFn
    ) -> Iterator[tuple[int, bytes, bool]]:
        # A prefetch may cover tens of GB. Keep only a worker-sized window of
        # futures, and replenish it as chunks complete, not in range order.
        pending = {}
        remaining = iter(indices)
        for _ in range(min(self._parallelism, len(indices))):
            index = next(remaining)
            pending[self._chunk_future(artifact, index, fetch_fn)] = index
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            while done:
                future = done.pop()
                index = pending.pop(future)
                data, hit = future.result()
                next_index = next(remaining, None)
                if next_index is not None:
                    pending[self._chunk_future(artifact, next_index, fetch_fn)] = next_index
                yield index, data, hit

    def read_range(
        self, artifact: ArtifactDescriptor, offset: int, length: int, *, fetch_fn: RangeFetchFn
    ) -> bytes:
        """Return exactly the requested bytes, fetching only overlapping chunks."""
        end = offset + length
        if offset < 0 or length < 0 or end > artifact.total_bytes:
            raise ValueError("requested range is outside the artifact")
        if not length:
            return b""

        self._chunk_count(artifact)
        first = offset // self._chunk_size
        last = (end - 1) // self._chunk_size
        if first == last:
            data, _ = self._chunk_future(artifact, first, fetch_fn).result()
            start = offset % self._chunk_size
            return data[start : start + length]

        with io.BytesIO() as output:
            for index, data, _ in self._chunks(artifact, range(first, last + 1), fetch_fn):
                chunk_start = index * self._chunk_size
                start = max(0, offset - chunk_start)
                stop = min(len(data), end - chunk_start)
                output.seek(chunk_start + start - offset)
                output.write(memoryview(data)[start:stop])
            return output.getvalue()

    def prefetch_artifact(
        self, artifact: ArtifactDescriptor, *, fetch_fn: RangeFetchFn
    ) -> dict[str, int]:
        """Verify every chunk without assembling the artifact in memory.

        Counts describe the chunks and data sources resolved by this call,
        including any loads joined through singleflight.
        """
        count = self._chunk_count(artifact)
        hits = nvme = remote = 0
        for _, data, hit in self._chunks(artifact, range(count), fetch_fn):
            if hit:
                hits += 1
                nvme += len(data)
            else:
                remote += len(data)
        return {
            "chunks": count,
            "cache_hits": hits,
            "cache_misses": count - hits,
            "bytes_from_nvme": nvme,
            "bytes_fetched_remote": remote,
        }

    def stats(self) -> ChunkCacheStats:
        """Return a consistent snapshot of cumulative I/O and current disk use."""
        with self._lock:
            return ChunkCacheStats(
                cache_hits=self._hits,
                cache_misses=self._misses,
                bytes_from_nvme=self._nvme,
                bytes_fetched_remote=self._remote,
                corrupt_quarantines=self._quarantines,
                evicted_chunks=self._evictions,
                disk_bytes_used=self._disk_bytes,
            )
