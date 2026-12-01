"""Prune disconnected requests and retain only their completed KV prefix pages."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any, Sequence

from models.inkling2_small.serving.prefix_cache import compute_page_hashes


@dataclass(frozen=True)
class CancellationSalvageResult:
    """Newly registered prefix coverage and physical pages the caller can free."""

    session_id: str
    salvaged_pages: int
    salvaged_tokens: int
    freed_phys_pages: tuple[int, ...]
    deduped_phys_pages: tuple[int, ...]
    attached_aligned_snapshot: bool


class DisconnectSalvageCoordinatorV3:
    """Reclaim cancelled sessions without creating a parked-turn pin."""

    def __init__(self, *, page_size: int = 1024, min_salvage_pages: int = 1) -> None:
        if page_size <= 0 or min_salvage_pages < 0:
            raise ValueError("page_size must be positive and min_salvage_pages nonnegative")
        self._page_size = page_size
        self._min_salvage_pages = min_salvage_pages
        self._stats_lock = Lock()
        self._stats = {
            "cancelled_before_start": 0,
            "aborted_sessions_processed": 0,
            "salvaged_pages_total": 0,
            "salvaged_tokens_total": 0,
            "tail_pages_freed_immediately": 0,
        }

    def prune_cancelled_requests(self, pending_queue: Any) -> list[Any]:
        """Remove cancelled items in place from the scheduler-owned FIFO."""
        cancelled = []
        live = []
        for item in pending_queue:
            is_set = getattr(getattr(item, "cancelled", None), "is_set", None)
            if callable(is_set) and is_set():
                cancelled.append(item)
            else:
                live.append(item)

        if cancelled:
            pending_queue.clear()
            pending_queue.extend(live)
            with self._stats_lock:
                self._stats["cancelled_before_start"] += len(cancelled)
        return cancelled

    def salvage_aborted_session(
        self,
        session_id: str,
        committed_tokens: Sequence[int],
        page_table: Sequence[int],
        *,
        prefix_cache: Any = None,
        already_cached_hashes: Sequence[bytes] = (),
        aligned_snapshot: Any = None,
    ) -> CancellationSalvageResult:
        """Release this session's pins and report pages safe to return to the pool.

        The caller supplies a stable page table and only tokens whose KV writes
        have completed. Pages pinned by other sessions keep those sessions' pins.
        An aligned snapshot is reported attached only if it is available on the
        terminal registration; the prefix cache may decline it for budget reasons.
        """
        page_size = self._page_size
        full_pages = min(len(committed_tokens) // page_size, len(page_table))
        cached_pages = len(already_cached_hashes)
        first_private = cached_pages
        salvaged_pages = 0
        duplicates = []
        attached = False

        if prefix_cache is not None:
            if full_pages < self._min_salvage_pages:
                if cached_pages:
                    prefix_cache.release_pages(already_cached_hashes)
            else:
                boundary = full_pages * page_size
                hashes = compute_page_hashes(committed_tokens[:boundary], page_size=page_size)
                if tuple(hashes[:cached_pages]) != tuple(already_cached_hashes):
                    raise ValueError("already_cached_hashes must match the committed prefix")

                registered = cached_pages
                try:
                    for i in range(cached_pages, full_pages):
                        parent = hashes[i - 1] if i else None
                        snapshot = None
                        if (
                            i == full_pages - 1
                            and getattr(aligned_snapshot, "boundary_tokens", -1) == boundary
                        ):
                            snapshot = aligned_snapshot
                        phys_page = int(page_table[i])
                        canonical, deduped = prefix_cache.insert_or_pin_page(
                            parent, hashes[i], phys_page, snapshot=snapshot
                        )
                        registered = i + 1
                        if deduped and canonical != phys_page:
                            duplicates.append(phys_page)
                        if snapshot is not None:
                            entry = prefix_cache.get_entry(hashes[i])
                            attached = (
                                entry is not None
                                and getattr(entry.snapshot, "boundary_tokens", -1) == boundary
                            )
                finally:
                    if registered:
                        # Drop exactly the pins this session owned, including any
                        # pages registered before a subsequent insertion failed.
                        prefix_cache.release_pages(hashes[:registered])

                first_private = full_pages
                salvaged_pages = full_pages - cached_pages

        tail = tuple(int(p) for p in page_table[first_private:])
        deduped_phys_pages = tuple(duplicates)
        salvaged_tokens = salvaged_pages * page_size
        with self._stats_lock:
            self._stats["aborted_sessions_processed"] += 1
            self._stats["salvaged_pages_total"] += salvaged_pages
            self._stats["salvaged_tokens_total"] += salvaged_tokens
            self._stats["tail_pages_freed_immediately"] += len(tail)

        return CancellationSalvageResult(
            session_id=session_id,
            salvaged_pages=salvaged_pages,
            salvaged_tokens=salvaged_tokens,
            freed_phys_pages=deduped_phys_pages + tail,
            deduped_phys_pages=deduped_phys_pages,
            attached_aligned_snapshot=attached,
        )

    def stats(self) -> dict[str, int]:
        """Return a synchronized copy of the cancellation counters."""
        with self._stats_lock:
            return self._stats.copy()
