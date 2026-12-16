# cython: annotation_typing=False
"""Transfer detached KV pages to host storage, coalescing eviction and snapshot updates."""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import jax

from torad_tpu.cache.offload.tiers import TieredKVManagerV3
from torad_tpu.cache.prefix.pages import (
    BoundarySnapshot,
    EvictedPage,
    StoredBoundarySnapshot,
    V3PagePrefixCache,
)
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE

_logger = logging.getLogger(__name__)


def release_resident(
    tier: TieredKVManagerV3, victims: Sequence[EvictedPage], *, pinned: bool = False,
) -> None:
    """The cache has already released these physical IDs; only tier metadata remains."""
    for key, _, snapshot, end, _ in victims:
        try:
            tier.refresh_resident_page(key, snapshot=snapshot, boundary_tokens=end, pinned=pinned)
            tier.release_mirrored_hbm(key)
        except Exception:
            _logger.exception("Failed to demote a mirrored page")


def mirror_evictions(
    tier: TieredKVManagerV3, writer: AsyncWriteThroughMirrorWorker | None,
    victims: Sequence[EvictedPage], budget: list[int],
    extract: Callable[[int], Any], store: Callable[..., None],
) -> None:
    """Back up evicted pages in prefix order. This operation never owns the free list."""
    try:
        pending: list[EvictedPage] = []
        # Eviction returns leaves first. Spend scarce copies on parents before descendants.
        for item in reversed(victims):
            key, _, snapshot, end, _ = item
            if writer is not None and writer.mark_evicted_if_inflight(
                key, snapshot=snapshot, boundary_tokens=end,
            ):
                continue
            if tier.refresh_resident_page(key, snapshot=snapshot, boundary_tokens=end):
                tier.release_mirrored_hbm(key)
            else:
                pending.append(item)

        if not pending:
            return
        count = max(0, min(budget[0], tier.host_pool.num_free, len(pending)))
        budget[0] -= count
        synchronous: list[EvictedPage] = []
        for item in pending[:count]:
            key, phys, snapshot, end, _ = item
            if writer is None or not writer.submit_page(
                key, lambda page=phys: extract(page), snapshot=snapshot, boundary_tokens=end,
                demote_after_store=True, timeout_s=0.010,
            ):
                synchronous.append(item)

        # Bound temporary device copies even when the async queue is full.
        for start in range(0, len(synchronous), 16):
            chunk = synchronous[start:start + 16]
            host_pages = jax.device_get([extract(item[1]) for item in chunk])
            for (key, _, snapshot, end, _), host_page in zip(chunk, host_pages):
                store(key, host_page, snapshot=snapshot, boundary_tokens=end)
                tier.release_mirrored_hbm(key)
    except Exception:
        _logger.exception("Failed to back up evicted pages")


def capture_turn(
    tier: TieredKVManagerV3 | None, cache: V3PagePrefixCache, hashes: Sequence[bytes],
    pages: Sequence[int], batch_size: int, extract: Callable[[int], Any],
) -> tuple[tuple[int, Any], ...]:
    """Finish each bounded batch before the executor may donate its live buffers again."""
    if tier is None or not hashes:
        return ()
    mirrors: list[tuple[int, Any]] = []
    batch: list[tuple[int, Any]] = []
    # Refresh, extraction and transfer are all optional. Keep completed copies if
    # the tier fails; the detached turn can still be parked without a host backup.
    try:
        if not batch_size and not tier.has_resident_pages:
            return ()
        for idx, key in enumerate(hashes):
            phys = pages[idx]
            entry = cache.get_entry(key)
            if entry is not None and entry.phys_page != phys:
                continue
            if tier.refresh_resident_page(key, snapshot=None, boundary_tokens=0):
                mirrors.append((idx, None))
            elif batch_size:
                batch.append((idx, extract(phys)))
                if len(batch) == batch_size:
                    mirrors.extend(jax.device_get(batch))
                    batch.clear()
        if batch:
            mirrors.extend(jax.device_get(batch))
    except Exception:
        _logger.exception("Failed to capture a turn for host backup")
    return tuple(mirrors)


def enqueue_turn(
    worker: AsyncWriteThroughMirrorWorker, cache: V3PagePrefixCache,
    hashes: Sequence[bytes], pages: Sequence[int], total: int,
    extract: Callable[[int], Any], boundary: BoundarySnapshot | None,
) -> None:
    """Submit only detached page slices, selecting canonical pages after deduplication."""
    tier = getattr(worker, "_tiered_kv", None)
    refresh_fn = getattr(tier, "refresh_resident_page", None) if tier is not None else None
    queue_full = False
    for i, key in enumerate(hashes):
        if i >= len(pages):
            break
        entry = cache.get_entry(key)
        phys = int(entry.phys_page if entry is not None else pages[i])
        end = (i + 1) * BLOCKSPEC_PAGE_SIZE
        snapshot = boundary if boundary is not None and end == total else (entry.snapshot if entry else None)
        if callable(refresh_fn) and refresh_fn(key, snapshot=snapshot, boundary_tokens=end):
            continue
        if queue_full:
            if snapshot is not None:
                worker.attach_snapshot_if_inflight(key, snapshot, boundary_tokens=end)
            continue
        if not worker.submit_page(
            key, lambda page=phys: extract(page), snapshot=snapshot, boundary_tokens=end,
        ):
            queue_full = True


@dataclass(frozen=True, slots=True)
class TurnMirrors:
    """Propagate host snapshots and captured pages without owning any slot or page pins."""

    tier: TieredKVManagerV3
    writer: AsyncWriteThroughMirrorWorker | None
    store: Callable[..., None]

    def attach_snapshot(self, key: bytes, snapshot: StoredBoundarySnapshot) -> None:
        # Keep compact snapshots compact. The copy may still be queued or already stored.
        end = snapshot.boundary_tokens
        if self.writer is not None:
            self.writer.attach_snapshot_if_inflight(key, snapshot, boundary_tokens=end)
        self.tier.attach_snapshot(key, snapshot, boundary_tokens=end)

    def publish(
        self, cache: V3PagePrefixCache, hashes: Sequence[bytes], pages: Sequence[int],
        captured: Sequence[tuple[int, Any]], boundary: BoundarySnapshot, aligned: StoredBoundarySnapshot | None,
    ) -> None:
        """A cache commit is final even when an optional backup fails."""
        if aligned is not None and hashes:
            try:
                self.attach_snapshot(hashes[-1], aligned)
            except Exception:
                _logger.exception("Failed to mirror a parked boundary")

        for i, page in captured:
            try:
                key = hashes[i]
                entry = cache.get_entry(key)
                if entry is not None and entry.phys_page != pages[i]:
                    continue
                end = (i + 1) * BLOCKSPEC_PAGE_SIZE
                snapshot = boundary if end == boundary.boundary_tokens else (entry.snapshot if entry else None)
                self.store(key, page, snapshot=snapshot, boundary_tokens=end)
            except Exception:
                _logger.exception("Failed to mirror a parked page")


@dataclass
class WriteThroughMirrorJob:
    """One detached device KV page slice queued for asynchronous Tier-2 Host DDR5 backup."""

    page_hash: bytes
    device_page: Any
    snapshot: Any = None
    boundary_tokens: int = 0
    pinned: bool = False
    demote_after_store: bool = False
    is_host_ready: bool = False


class AsyncWriteThroughMirrorWorker:
    """Bounded background D2H write-through worker backing full KV pages up to Host DDR5.

    Design invariants:
      1. **Zero `_exec_lock` hold for host transfers**: callers invoke `submit_page` with a
         lightweight device-slice extractor (`_extract_tier_page_dev`) that allocates a detached
         per-page TPU slice in stream order and kicks `.copy_to_host_async()`, then returns
         immediately. The worker thread runs `jax.device_get` -> `normalize_page` ->
         `tiered_kv.insert_page` completely outside the engine execution lock.
      2. **Zero-drop eviction handoff**: if a page is evicted from HBM while its write-through
         transfer is still in flight, `mark_evicted_if_inflight` attaches its latest boundary
         snapshot and instructs the worker to `demote_to_host` right after storing (0 extra D2H).
      3. **Bounded HBM & DDR5 backpressure**: caps pending slices at `max_pending` and skips
         extraction when `tiered_kv.host_pool` has no remaining free DDR5 slots.
    """

    def __init__(
        self,
        tiered_kv: Any,
        *,
        store_host_mirror_fn: Callable[..., Any],
        prefix_cache: V3PagePrefixCache | None = None,
        max_pending: int = 32,
        device_get_fn: Callable[[Any], Any] | None = None,
        before_device_get_hook: Callable[[], None] | None = None,
    ) -> None:
        if int(max_pending) < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending}")
        self._tiered_kv = tiered_kv
        self._store_host_mirror_fn = store_host_mirror_fn
        self._prefix_cache = prefix_cache
        self.max_pending = int(max_pending)
        self._device_get = device_get_fn if device_get_fn is not None else jax.device_get
        self._before_device_get_hook = before_device_get_hook

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque[WriteThroughMirrorJob | None] = deque()
        self._inflight: dict[bytes, WriteThroughMirrorJob] = {}
        self._submitted_seq: int = 0
        self._completed_seq: int = 0
        self._stored_count: int = 0
        self._deduped_count: int = 0
        self._already_mirrored_count: int = 0
        self._demoted_after_store_count: int = 0
        self._dropped_queue_full_count: int = 0
        self._dropped_host_full_count: int = 0
        self._errors: int = 0
        self._last_error: BaseException | None = None
        self._closed: bool = False

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="tpu-hicache-write-through",
            daemon=True,
        )
        self._worker.start()

    @staticmethod
    def _kick_async_d2h(tree: Any) -> None:
        if tree is None:
            return
        if isinstance(tree, (tuple, list)):
            for item in tree:
                AsyncWriteThroughMirrorWorker._kick_async_d2h(item)
            return
        fn = getattr(tree, "copy_to_host_async", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    def _has_free_host_capacity_locked(self) -> bool:
        host_pool = getattr(self._tiered_kv, "host_pool", None)
        if host_pool is None or not hasattr(host_pool, "num_free"):
            return True
        tier_q = getattr(self._tiered_kv, "_queue", ())
        pending_tier = len(tier_q) if isinstance(tier_q, (list, tuple, deque)) else 0
        avail = int(host_pool.num_free) - len(self._inflight) - pending_tier
        return avail > 0

    def submit_page(
        self,
        page_hash: bytes,
        extract_or_dev_page: Any,
        *,
        snapshot: Any = None,
        boundary_tokens: int = 0,
        pinned: bool = False,
        demote_after_store: bool = False,
        is_host_ready: bool = False,
        block: bool = False,
        timeout_s: float | None = 0.0,
    ) -> bool:
        """Enqueue a full KV page for background D2H backup. Returns True if covered/queued."""
        if not isinstance(page_hash, bytes) or not page_hash:
            raise ValueError("page_hash must be non-empty bytes")

        # 1. Fast path: already in flight -> merge metadata without re-extracting.
        with self._cond:
            if self._closed:
                return False
            existing = self._inflight.get(page_hash)
            if existing is not None:
                if snapshot is not None and existing.snapshot is None:
                    existing.snapshot = snapshot
                    if boundary_tokens > 0:
                        existing.boundary_tokens = int(boundary_tokens)
                existing.pinned = existing.pinned or bool(pinned)
                existing.demote_after_store = existing.demote_after_store or bool(demote_after_store)
                self._deduped_count += 1
                return True

        # 2. Fast path: already backed up in tiered_kv -> O(1) refresh (+ optional demote), 0 D2H.
        refresh_fn = getattr(self._tiered_kv, "refresh_resident_page", None)
        if callable(refresh_fn):
            if refresh_fn(
                page_hash,
                snapshot=snapshot,
                boundary_tokens=int(boundary_tokens),
                pinned=bool(pinned),
            ):
                if demote_after_store:
                    demote_fn = getattr(self._tiered_kv, "demote_to_host", None)
                    if callable(demote_fn):
                        try:
                            demote_fn(page_hash)
                        except Exception:
                            pass
                with self._cond:
                    self._already_mirrored_count += 1
                return True

        # 3. Check bounded queue & DDR5 host capacity BEFORE slicing on device.
        eff_timeout = None if (block and timeout_s is None) else max(0.0, float(timeout_s or 0.0))
        deadline = None if eff_timeout is None else (time.monotonic() + eff_timeout)
        with self._cond:
            if self._closed:
                return False
            if page_hash in self._inflight:
                existing = self._inflight[page_hash]
                if snapshot is not None and existing.snapshot is None:
                    existing.snapshot = snapshot
                    if boundary_tokens > 0:
                        existing.boundary_tokens = int(boundary_tokens)
                existing.pinned = existing.pinned or bool(pinned)
                existing.demote_after_store = existing.demote_after_store or bool(demote_after_store)
                self._deduped_count += 1
                return True
            while len(self._queue) >= self.max_pending and not self._closed:
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        self._dropped_queue_full_count += 1
                        return False
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
            if self._closed:
                return False
            if not self._has_free_host_capacity_locked():
                self._dropped_host_full_count += 1
                return False

        # 4. Slice detached device buffer on caller stream and initiate async D2H DMA.
        dev_page = extract_or_dev_page() if callable(extract_or_dev_page) else extract_or_dev_page
        if dev_page is None:
            return False
        if not is_host_ready:
            self._kick_async_d2h(dev_page)

        with self._cond:
            if self._closed:
                return False
            existing = self._inflight.get(page_hash)
            if existing is not None:
                if snapshot is not None and existing.snapshot is None:
                    existing.snapshot = snapshot
                    if boundary_tokens > 0:
                        existing.boundary_tokens = int(boundary_tokens)
                existing.pinned = existing.pinned or bool(pinned)
                existing.demote_after_store = existing.demote_after_store or bool(demote_after_store)
                self._deduped_count += 1
                return True
            job = WriteThroughMirrorJob(
                page_hash=page_hash,
                device_page=dev_page,
                snapshot=snapshot,
                boundary_tokens=int(boundary_tokens),
                pinned=bool(pinned),
                demote_after_store=bool(demote_after_store),
                is_host_ready=bool(is_host_ready),
            )
            self._inflight[page_hash] = job
            self._queue.append(job)
            self._submitted_seq += 1
            self._cond.notify_all()
            return True

    def is_inflight(self, page_hash: bytes) -> bool:
        if not page_hash:
            return False
        with self._cond:
            return page_hash in self._inflight

    def mark_evicted_if_inflight(
        self,
        page_hash: bytes,
        *,
        snapshot: Any = None,
        boundary_tokens: int = 0,
    ) -> bool:
        """If `page_hash` is already queued/in-flight, mark it for immediate host demotion after store."""
        if not page_hash:
            return False
        with self._cond:
            job = self._inflight.get(page_hash)
            if job is None:
                return False
            job.demote_after_store = True
            if snapshot is not None and job.snapshot is None:
                job.snapshot = snapshot
                bt = int(boundary_tokens) if boundary_tokens > 0 else int(
                    getattr(snapshot, "boundary_tokens", 0) or 0
                )
                if bt > 0:
                    job.boundary_tokens = bt
            return True

    def attach_snapshot_if_inflight(
        self,
        page_hash: bytes,
        snapshot: Any,
        *,
        boundary_tokens: int = 0,
    ) -> bool:
        """Attach a late-arriving `BoundarySnapshot` onto an in-flight write-through page."""
        if not page_hash or snapshot is None:
            return False
        with self._cond:
            job = self._inflight.get(page_hash)
            if job is None or job.snapshot is not None:
                return False
            job.snapshot = snapshot
            bt = int(boundary_tokens) if boundary_tokens > 0 else int(
                getattr(snapshot, "boundary_tokens", 0) or 0
            )
            if bt > 0:
                job.boundary_tokens = bt
            return True

    def wait_for_hashes(
        self,
        page_hashes: Sequence[bytes],
        *,
        timeout_s: float | None = None,
    ) -> int:
        """Wait for any in-flight write-through jobs matching `page_hashes` (returns count completed)."""
        if not page_hashes:
            return 0
        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))
        with self._cond:
            targets = [h for h in page_hashes if h in self._inflight]
            if not targets:
                return 0
            target_set = set(targets)
            while not self._closed and any(h in self._inflight for h in target_set):
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
            return sum(1 for h in target_set if h not in self._inflight)

    def flush(self, timeout: float | None = None) -> bool:
        """Block until all write-through mirror jobs submitted so far have completed."""
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        with self._cond:
            target = self._submitted_seq
            while self._completed_seq < target and not self._closed:
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return False
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
            return self._completed_seq >= target

    @property
    def pending_count(self) -> int:
        with self._cond:
            return max(0, self._submitted_seq - self._completed_seq)

    def stats(self) -> dict[str, Any]:
        with self._cond:
            return {
                "enabled": not self._closed,
                "max_pending": self.max_pending,
                "submitted": self._submitted_seq,
                "completed": self._completed_seq,
                "pending": max(0, self._submitted_seq - self._completed_seq),
                "inflight": len(self._inflight),
                "stored": self._stored_count,
                "deduped": self._deduped_count,
                "already_mirrored": self._already_mirrored_count,
                "demoted_after_store": self._demoted_after_store_count,
                "dropped_queue_full": self._dropped_queue_full_count,
                "dropped_host_full": self._dropped_host_full_count,
                "errors": self._errors,
            }

    def close(self, *, wait: bool = True, timeout: float | None = None) -> None:
        with self._cond:
            if not self._closed:
                self._closed = True
                self._queue.append(None)
                self._cond.notify_all()
        if wait:
            # Joining the FIFO already waits for every job accepted before the sentinel.
            self._worker.join(timeout=timeout)
            if self._worker.is_alive():
                raise TimeoutError("Write-through mirror worker did not stop")

    def __enter__(self) -> "AsyncWriteThroughMirrorWorker":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(wait=(exc_type is None))

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                job = self._queue.popleft()
                self._cond.notify_all()
            if job is None:
                return

            finished_inflight = False
            try:
                if self._before_device_get_hook is not None:
                    self._before_device_get_hook()
                dev = job.device_page
                job.device_page = None
                host_page = dev if job.is_host_ready else self._device_get(dev)
                del dev

                with self._cond:
                    snap = job.snapshot
                    b_toks = job.boundary_tokens
                    pinned = job.pinned
                if snap is None and self._prefix_cache is not None:
                    ent = self._prefix_cache.get_entry(job.page_hash)
                    if ent is not None and ent.snapshot is not None:
                        snap = ent.snapshot
                if b_toks <= 0 and snap is not None:
                    b_toks = int(getattr(snap, "boundary_tokens", 0) or 0)

                self._store_host_mirror_fn(
                    job.page_hash,
                    host_page,
                    snapshot=snap,
                    boundary_tokens=b_toks,
                    pinned=pinned,
                )
                del host_page

                stored_snap = snap
                demoted_done = False
                while True:
                    with self._cond:
                        need_demote = job.demote_after_store and not demoted_done
                        late_snap = job.snapshot if (stored_snap is None and job.snapshot is not None) else None
                        late_bt = job.boundary_tokens
                        if not need_demote and late_snap is None:
                            if self._inflight.get(job.page_hash) is job:
                                self._inflight.pop(job.page_hash, None)
                            self._stored_count += 1
                            self._completed_seq += 1
                            finished_inflight = True
                            self._cond.notify_all()
                            break
                    if late_snap is not None:
                        refresh_fn = getattr(self._tiered_kv, "refresh_resident_page", None)
                        if callable(refresh_fn):
                            refresh_fn(
                                job.page_hash,
                                snapshot=late_snap,
                                boundary_tokens=(
                                    late_bt
                                    if late_bt > 0
                                    else int(getattr(late_snap, "boundary_tokens", 0) or 0)
                                ),
                            )
                        stored_snap = late_snap
                    if need_demote:
                        demote_fn = getattr(self._tiered_kv, "demote_to_host", None)
                        if callable(demote_fn):
                            try:
                                demote_fn(job.page_hash)
                            except Exception:
                                pass
                        demoted_done = True
                        with self._cond:
                            self._demoted_after_store_count += 1
            except Exception as exc:
                print(
                    f"[hicache write-through] mirror failed for {job.page_hash.hex()[:16]}: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                with self._cond:
                    self._errors += 1
                    self._last_error = exc
                    if not finished_inflight:
                        if self._inflight.get(job.page_hash) is job:
                            self._inflight.pop(job.page_hash, None)
                        self._completed_seq += 1
                        finished_inflight = True
                        self._cond.notify_all()
            finally:
                if not finished_inflight:
                    with self._cond:
                        if self._inflight.get(job.page_hash) is job:
                            self._inflight.pop(job.page_hash, None)
                        self._completed_seq += 1
                        self._cond.notify_all()
