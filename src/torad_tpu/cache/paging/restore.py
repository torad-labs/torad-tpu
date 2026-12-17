# cython: annotation_typing=False
"""Pin, allocate and publish host-backed pages for both prefill and handoff."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from torad_tpu.cache.offload.format import KVPage
from torad_tpu.cache.paging.allocation import KVPagePoolExhausted
from torad_tpu.cache.paging.transfer import H2D_RESTORE_BATCH_PAGES
from torad_tpu.cache.prefix.pages import BoundarySnapshot, V3PagePrefixCache


@dataclass(frozen=True, slots=True)
class RestoredPages:
    physical: dict[int, int]
    transferred: int
    more: bool


@dataclass(frozen=True, slots=True)
class PageRestore:
    """One restore attempt under the executor's device lock, with a shared eviction budget."""

    cache: V3PagePrefixCache
    free: list[int]
    reclaim: Callable[[int, bool], None]
    load: Callable[[bytes], tuple[KVPage, BoundarySnapshot | None] | None]
    transfer: Callable[[list[KVPage], list[int]], None]

    def run(
        self,
        hashes: Sequence[bytes],
        *,
        required: bool,
        retain: list[bytes] | None = None,
        limit: int | None = None,
    ) -> RestoredPages:
        """Handoff needs the entire chain. Prefill can recompute from the last good page.

        Pin residents before eviction. A successful slice hands its pins to the
        caller or releases them; a failure never touches earlier slices' pins.
        """
        physical: dict[int, int] = {}
        held = set(retain or ())
        acquired: list[bytes] = []
        allocated: set[int] = set()
        pending: list[tuple[int, int, KVPage, BoundarySnapshot | None]] = []

        def pin(index: int, page: int, snapshot: BoundarySnapshot | None = None) -> int:
            key = hashes[index]
            parent = hashes[index - 1] if index else None
            canonical, _ = self.cache.insert_or_pin_page(parent, key, page, snapshot=snapshot)
            if key in held:
                self.cache.release_pages((key,))
            else:
                acquired.append(key)
            return canonical

        try:
            for index, key in enumerate(hashes):
                entry = self.cache.get_entry(key)
                if entry is not None:
                    physical[index] = entry.phys_page if key in held else pin(index, entry.phys_page)

            missing = len(hashes) - len(physical)
            target = missing if limit is None else min(missing, max(1, limit))
            if target > len(self.free):
                self.reclaim(target, False)

            for index, key in enumerate(hashes):
                if len(pending) == target:
                    break
                if index in physical:
                    continue
                restored = self.load(key)
                if restored is None:
                    if required:
                        raise RuntimeError(f"Missing KV page {key.hex()} during materialization")
                    break
                if not self.free:
                    self.reclaim(1, not required)
                if not self.free:
                    if required:
                        raise KVPagePoolExhausted(())
                    break
                page = self.free.pop()
                allocated.add(page)
                payload, snapshot = restored
                pending.append((index, page, payload, snapshot))

            cap = H2D_RESTORE_BATCH_PAGES
            for start in range(0, len(pending), cap):
                batch = pending[start : start + cap]
                self.transfer([item[2] for item in batch], [item[1] for item in batch])
                # Only publish after both target and draft state have transferred.
                for index, page, _, snapshot in batch:
                    canonical = pin(index, page, snapshot)
                    physical[index] = canonical
                    allocated.remove(page)
                    if canonical != page:
                        self.free.append(page)

            if retain is not None:
                retain.extend(acquired)
                acquired.clear()
            return RestoredPages(physical, len(pending), len(pending) == target < missing)
        finally:
            if acquired:
                self.cache.release_pages(acquired)
            self.free.extend(allocated)
