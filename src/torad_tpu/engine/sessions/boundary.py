# cython: annotation_typing=False
"""Stage independent slot slices before the next donation; publish host snapshots to the prefix cache."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh

from torad_tpu.cache.prefix.pages import (
    BoundarySnapshot,
    PrefixMatch,
    StoredBoundarySnapshot,
    V3PagePrefixCache,
)
from torad_tpu.engine.sessions.transfers import (
    build_extract_slot_boundary_tuple_fn,
    extract_slot_boundary_tuple_fn,
)


def _stage_snapshot(
    extract: Callable[..., Any], slots: Any, dkv: Any, slot_id: int,
) -> tuple[Any, Any, Any]:
    """Dispatch the device slice on the producer thread before a subsequent step can donate the buffers."""
    borrowed = any(isinstance(leaf, np.ndarray) for leaf in jax.tree.leaves((slots, dkv)))
    sliced_tuple = extract(slots, dkv, jnp.int32(slot_id))
    leaves = jax.tree.leaves(sliced_tuple)
    if borrowed:
        # Only used if a synthetic test passed raw host `np.ndarray`s that PJRT CPU might zero-copy
        # borrow while Python mutates `np_arr[:] = ...` in place; real `jax.Array`s skip this!
        for leaf in leaves:
            if hasattr(leaf, "block_until_ready"):
                leaf.block_until_ready()
    for leaf in leaves:
        copy_fn = getattr(leaf, "copy_to_host_async", None)
        if callable(copy_fn):
            copy_fn()
    return sliced_tuple


def _materialize_snapshot_from_sliced_tuple(
    sliced_tuple: tuple[Any, Any, Any],
    boundary_tokens: int,
) -> BoundarySnapshot:
    """Fetch all pre-staged D2H leaves in ONE `jax.device_get` call and build `BoundarySnapshot`."""
    swa_host, conv_host, dkv_host = jax.device_get(sliced_tuple)

    def _ensure_detached_c_contig(x: Any) -> Any:
        if isinstance(x, np.ndarray):
            if not x.flags["C_CONTIGUOUS"]:
                return np.ascontiguousarray(x)
            return x
        return np.array(x, copy=True, order="C")

    swa_np = jax.tree.map(_ensure_detached_c_contig, swa_host)
    conv_np = jax.tree.map(_ensure_detached_c_contig, conv_host)
    dkv_np = None if dkv_host is None else jax.tree.map(_ensure_detached_c_contig, dkv_host)
    return BoundarySnapshot(
        swa_state=swa_np,
        conv_state=conv_np,
        dspark_state=dkv_np,
        boundary_tokens=int(boundary_tokens),
    )


def capture_slot_boundary_batched(
    slots: Any,
    dkv: Any,
    slot_id: int,
    boundary_tokens: int,
    *,
    extract_fn: Callable[..., Any] | None = None,
) -> BoundarySnapshot:
    """Capture a `BoundarySnapshot` using 1 fused JIT slice + async D2H initiation + 1 `device_get`.

    Replaces 2 separate JIT dispatches + 12–16 sequential blocking `np.array(...)` transfers with
    a single pipelined D2H burst.
    """
    fn = extract_slot_boundary_tuple_fn if extract_fn is None else extract_fn
    sliced_tuple = _stage_snapshot(fn, slots, dkv, slot_id)
    return _materialize_snapshot_from_sliced_tuple(sliced_tuple, boundary_tokens)


class PendingBoundarySnapshot:
    """Handle for an in-flight async D2H boundary snapshot submitted to `AsyncBoundarySnapshotter`."""

    __slots__ = (
        "_done_event",
        "_error",
        "_overwrite",
        "_sliced_tuple",
        "_snapshot",
        "_stored_in_cache",
        "boundary_tokens",
        "canonical_phys_page",
        "deduped",
        "dropped",
        "page_hash",
        "seq_id",
        "slot_id",
    )

    def __init__(
        self,
        *,
        page_hash: bytes,
        slot_id: int,
        boundary_tokens: int,
        seq_id: int,
        sliced_tuple: tuple[Any, Any, Any] | None,
        overwrite: bool,
        canonical_phys_page: int | None = None,
        deduped: bool = False,
        dropped: bool = False,
    ) -> None:
        self.page_hash = page_hash
        self.slot_id = int(slot_id)
        self.boundary_tokens = int(boundary_tokens)
        self.seq_id = int(seq_id)
        self.canonical_phys_page = canonical_phys_page
        self.deduped = bool(deduped)
        self.dropped = bool(dropped)
        self._overwrite = bool(overwrite)
        self._sliced_tuple: tuple[Any, Any, Any] | None = sliced_tuple
        self._done_event = threading.Event()
        self._snapshot: BoundarySnapshot | None = None
        self._stored_in_cache: bool = False
        self._error: BaseException | None = None

    def done(self) -> bool:
        return self._done_event.is_set()

    @property
    def stored_in_cache(self) -> bool:
        return self._stored_in_cache

    def wait(self, timeout: float | None = None) -> BoundarySnapshot | None:
        if not self._done_event.wait(timeout=timeout):
            raise TimeoutError(
                f"Timed out after {timeout}s waiting for BoundarySnapshot of page {self.page_hash.hex()}"
            )
        if self._error is not None:
            raise self._error
        if self.dropped:
            return self._snapshot
        assert self._snapshot is not None
        return self._snapshot


class AsyncBoundarySnapshotter:
    """Non-blocking device-to-host `BoundarySnapshot` pipeline backed by a single worker thread.

    Guarantees race-free execution:
      1. **Device buffer safety**: `submit_boundary_snapshot` dispatches `extract_fn(slots, dkv, slot_id)`
         and `.copy_to_host_async()` on the caller thread BEFORE returning, allocating compact
         per-slot device slices in stream order so subsequent donated mutations of `slots` and `dkv`
         cannot corrupt the in-flight snapshot.
      2. **Cache lookup safety (`get_or_wait_snapshot`)**: the worker attaches `BoundarySnapshot` to
         `V3PagePrefixCache` *before* clearing `self._inflight[page_hash]` and setting `done_event`,
         closing every race window between background completion and concurrent lookups.
    """

    def __init__(
        self,
        prefix_cache: V3PagePrefixCache | None = None,
        *,
        mesh: Mesh | None = None,
        extract_fn: Callable[..., Any] | None = None,
        max_pending: int = 16,
        before_device_get_hook: Callable[[], None] | None = None,
    ) -> None:
        if int(max_pending) < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending}")

        self.prefix_cache = prefix_cache
        self.max_pending = int(max_pending)
        self._extract_fn = (
            extract_fn if extract_fn is not None else build_extract_slot_boundary_tuple_fn(mesh)
        )
        self._before_device_get_hook = before_device_get_hook

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque[PendingBoundarySnapshot | None] = deque()
        self._inflight: dict[bytes, PendingBoundarySnapshot] = {}

        self._submitted_seq: int = 0
        self._completed_seq: int = 0
        self._stored_count: int = 0
        self._dropped_missing_entry_count: int = 0
        self._dropped_queue_full_count: int = 0
        self._last_error: BaseException | None = None
        self._closed: bool = False

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="v3-async-boundary-snap",
            daemon=True,
        )
        self._worker.start()

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                item = self._queue.popleft()
                self._cond.notify_all()

            if item is None:
                return

            snap: BoundarySnapshot | None = None
            stored = False
            err: BaseException | None = None
            try:
                if self._before_device_get_hook is not None:
                    self._before_device_get_hook()
                sliced = item._sliced_tuple
                item._sliced_tuple = None  # release device slice refs as soon as host copy completes
                assert sliced is not None
                snap = _materialize_snapshot_from_sliced_tuple(sliced, item.boundary_tokens)
                del sliced

                if self.prefix_cache is not None:
                    try:
                        stored = self.prefix_cache.set_snapshot(
                            item.page_hash,
                            snap,
                            overwrite=item._overwrite,
                        )
                    except KeyError:
                        # Page was evicted (or not yet inserted) before D2H completed.
                        stored = False
            except BaseException as exc:  # noqa: BLE001
                err = exc
            finally:
                with self._cond:
                    item._snapshot = snap
                    item._stored_in_cache = stored
                    item._error = err
                    if err is not None:
                        self._last_error = err
                    elif stored:
                        self._stored_count += 1
                    elif self.prefix_cache is not None:
                        self._dropped_missing_entry_count += 1

                    if self._inflight.get(item.page_hash) is item:
                        self._inflight.pop(item.page_hash, None)
                    self._completed_seq += 1
                    item._done_event.set()
                    self._cond.notify_all()

    def _wait_for_space_locked(self, deadline: float | None) -> bool:
        """An expired queue budget drops the optional copy, not the page registration."""
        while not self._closed:
            if len(self._queue) < self.max_pending:
                return True
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return False
            self._cond.wait(remaining)
        raise RuntimeError("AsyncBoundarySnapshotter is closed")

    def submit_boundary_snapshot(
        self,
        page_hash: bytes,
        slots: Any,
        dkv: Any,
        slot_id: int,
        boundary_tokens: int,
        *,
        parent_hash: bytes | None = None,
        phys_page: int | None = None,
        overwrite: bool = False,
        timeout_s: float | None = None,
    ) -> PendingBoundarySnapshot:
        """Slice `slot_id` on device, initiate async D2H DMA, and enqueue cache attachment.

        If `phys_page` is supplied and `self.prefix_cache` is attached, synchronously registers the
        page via `insert_or_pin_page(parent_hash, page_hash, phys_page, snapshot=None)` before
        queuing the snapshot so `(canonical_phys_page, deduped)` is available immediately on the
        returned `PendingBoundarySnapshot`. When `timeout_s` is provided and `self._queue` remains
        at `self.max_pending` after `timeout_s`, skips queuing the optional snapshot (`dropped=True`)
        without stalling the caller thread.
        """
        if not isinstance(page_hash, bytes) or not page_hash:
            raise ValueError("page_hash must be non-empty bytes")
        if int(boundary_tokens) < 0:
            raise ValueError(f"boundary_tokens must be >= 0, got {boundary_tokens}")

        deadline = None if timeout_s is None else time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            stage = self._wait_for_space_locked(deadline)

        # Never hold the worker lock during a device dispatch. Another producer may
        # claim the last slot, or close() may seal the queue while we are staging.
        sliced = _stage_snapshot(self._extract_fn, slots, dkv, slot_id) if stage else None
        with self._cond:
            dropped = not self._wait_for_space_locked(deadline) or not stage
            canon_phys, deduped = None, False
            if phys_page is not None and self.prefix_cache is not None:
                canon_phys, deduped = self.prefix_cache.insert_or_pin_page(
                    parent_hash, page_hash, int(phys_page), snapshot=None,
                )
            pending = PendingBoundarySnapshot(
                page_hash=page_hash,
                slot_id=slot_id,
                boundary_tokens=boundary_tokens,
                seq_id=self._submitted_seq if dropped else self._submitted_seq + 1,
                sliced_tuple=None if dropped else sliced,
                overwrite=overwrite,
                canonical_phys_page=canon_phys,
                deduped=deduped,
                dropped=dropped,
            )
            if dropped:
                self._dropped_queue_full_count += 1
                pending._done_event.set()
                return pending

            self._submitted_seq = pending.seq_id
            self._inflight[page_hash] = pending
            self._queue.append(pending)
            self._cond.notify_all()
            return pending

    def get_or_wait_snapshot(
        self,
        page_hash: bytes,
        *,
        timeout: float | None = None,
    ) -> StoredBoundarySnapshot | None:
        """Race-free lookup: await in-flight D2H if pending, else read from `V3PagePrefixCache`."""
        with self._cond:
            inflight = self._inflight.get(page_hash)

        if inflight is not None:
            snap = inflight.wait(timeout=timeout)
            if self.prefix_cache is not None:
                entry = self.prefix_cache.get_entry(page_hash)
                if entry is not None and entry.snapshot is not None:
                    return entry.snapshot
            return snap

        if self.prefix_cache is None:
            return None
        entry = self.prefix_cache.get_entry(page_hash)
        return None if entry is None else entry.snapshot

    def wait_for_hashes(
        self,
        page_hashes: Sequence[bytes],
        *,
        timeout_s: float | None = None,
        timeout: float | None = 0.25,
    ) -> int:
        """Await ONLY in-flight snapshots matching `page_hashes` (returns cleanly on `timeout_s`).

        `timeout` bounds the wait for callers that do not pass `timeout_s`; `timeout_s`
        remains for backwards compatibility and takes precedence when both are set. Pass
        `timeout=None, timeout_s=None` to wait unbounded.
        """
        if not page_hashes:
            return 0
        with self._cond:
            if not self._inflight:
                return 0
            to_wait = [self._inflight[h] for h in page_hashes if h in self._inflight]
        if not to_wait:
            return 0
        eff_timeout = timeout_s if timeout_s is not None else timeout
        if eff_timeout is None:
            for pending in to_wait:
                pending.wait(timeout=None)
            return len(to_wait)
        deadline = time.monotonic() + max(0.0, float(eff_timeout))
        completed = 0
        for pending in to_wait:
            rem = deadline - time.monotonic()
            if rem <= 0.0 and not pending._done_event.is_set():
                break
            if not pending._done_event.wait(timeout=max(0.0, rem)):
                break
            if pending._error is not None:
                raise pending._error
            completed += 1
        return completed

    def match_prefix(
        self,
        token_ids: Sequence[int],
        *,
        timeout: float | None = None,
    ) -> PrefixMatch:
        """Match longest prefix against `V3PagePrefixCache`, awaiting any matching in-flight snapshot."""
        if self.prefix_cache is None:
            raise RuntimeError("AsyncBoundarySnapshotter has no attached V3PagePrefixCache")
        n_tok = len(token_ids)
        ps = self.prefix_cache.page_size
        max_pages = (n_tok - 1) // ps if n_tok > ps else 0
        if max_pages > 0:
            cand_hashes = self.prefix_cache.compute_page_hashes(token_ids[: max_pages * ps])
            self.wait_for_hashes(cand_hashes, timeout=timeout)
        return self.prefix_cache.match_prefix(token_ids)

    def flush(self, timeout: float | None = None) -> None:
        """Block until all snapshots submitted before this call have completed and attached."""
        deadline = None if timeout is None else (time.monotonic() + float(timeout))
        with self._cond:
            target_seq = self._submitted_seq
            while self._completed_seq < target_seq:
                if deadline is None:
                    self._cond.wait()
                else:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise TimeoutError(
                            f"AsyncBoundarySnapshotter.flush timed out after {timeout}s "
                            f"(completed={self._completed_seq}/{target_seq})"
                        )
                    self._cond.wait(timeout=rem)
            err = self._last_error
            self._last_error = None

        if err is not None:
            raise err

    @property
    def completed_seq(self) -> int:
        return self._completed_seq

    def is_hash_pending(self, page_hash: bytes) -> bool:
        """Return True iff `page_hash` currently has an in-flight `BoundarySnapshot` D2H transfer."""
        if not page_hash or not self._inflight:
            return False
        with self._cond:
            return page_hash in self._inflight

    @property
    def pending_count(self) -> int:
        with self._cond:
            return self._submitted_seq - self._completed_seq

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {
                "submitted": self._submitted_seq,
                "completed": self._completed_seq,
                "pending": self._submitted_seq - self._completed_seq,
                "inflight_hashes": len(self._inflight),
                "stored_in_cache": self._stored_count,
                "dropped_missing_entry": self._dropped_missing_entry_count,
                "dropped_queue_full": self._dropped_queue_full_count,
            }

    def close(self, *, wait: bool = True, timeout: float | None = None) -> None:
        """Seal the FIFO before waiting so transfer errors cannot strand the worker."""
        with self._cond:
            if not self._closed:
                self._closed = True
                self._queue.append(None)
                self._cond.notify_all()
        self._worker.join(timeout=timeout)
        if wait:
            if self._worker.is_alive():
                raise TimeoutError(f"Snapshot worker did not stop within {timeout}s")
            self.flush()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None,
    ) -> None:
        self.close(wait=(exc_type is None))
