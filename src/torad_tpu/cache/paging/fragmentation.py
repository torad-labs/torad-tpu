"""Physical KV page allocation and idle relocation for paged attention."""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from heapq import merge
from itertools import pairwise
from operator import index, itemgetter


@dataclass(frozen=True)
class PageRelocationMove:
    src_phys: int
    dst_phys: int
    page_hash: bytes | None = None


@dataclass(frozen=True)
class DefragTickPlanV3:
    moves: tuple[PageRelocationMove, ...]
    updated_page_table: tuple[int, ...]
    before_contiguity_ratio: float
    after_contiguity_ratio: float
    target_id: str | None


def measure_page_table_contiguity(page_table: Sequence[int]) -> float:
    """Return the fraction of logical neighbors that are forward physical neighbors."""
    if len(page_table) <= 1:
        return 1.0
    return sum(b == a + 1 for a, b in pairwise(page_table)) / (len(page_table) - 1)


class ContiguousRunKVAllocatorV3:
    """Own pages 1 through total_pages; page 0 is reserved for the dummy sink."""

    def __init__(self, total_pages: int) -> None:
        total_pages = index(total_pages)
        if total_pages < 0:
            raise ValueError("total_pages must be nonnegative")
        self.total_pages = total_pages
        self._free_count = total_pages
        # Sorted, disjoint half-open extents, with no adjacent extents.
        self._free_runs = [(1, total_pages + 1)] if total_pages else []

    @property
    def free_count(self) -> int:
        return self._free_count

    def _best_fit(self, count: int) -> int | None:
        best = None
        best_size = self.total_pages + 1
        for run_idx, (start, stop) in enumerate(self._free_runs):
            size = stop - start
            if size == count:
                return run_idx
            if count <= size < best_size:
                best = run_idx
                best_size = size
        return best

    def _covering_run(self, start: int, count: int) -> int | None:
        run_idx = bisect_right(self._free_runs, start, key=itemgetter(0)) - 1
        if run_idx >= 0 and start + count <= self._free_runs[run_idx][1]:
            return run_idx
        return None

    def _take(self, run_idx: int, start: int, count: int) -> None:
        lo, hi = self._free_runs[run_idx]
        stop = start + count
        self._free_runs[run_idx:run_idx + 1] = [
            (a, b) for a, b in ((lo, start), (stop, hi)) if a < b
        ]
        self._free_count -= count

    def allocate(self, count: int) -> list[int]:
        count = index(count)
        if count < 0:
            raise ValueError("count must be nonnegative")
        if count > self.free_count:
            raise MemoryError(f"requested {count} KV pages, only {self.free_count} free")
        if not count:
            return []
        run_idx = self._best_fit(count)
        if run_idx is not None:
            start = self._free_runs[run_idx][0]
            self._take(run_idx, start, count)
            return list(range(start, start + count))

        # Longest-first minimizes the number of runs and thus the number of breaks.
        pages = []
        consumed = {}
        for start, stop in sorted(self._free_runs, key=lambda run: run[0] - run[1]):
            end = min(stop, start + count - len(pages))
            pages.extend(range(start, end))
            consumed[start] = end
            if len(pages) == count:
                break
        remaining = []
        for start, stop in self._free_runs:
            start = consumed.get(start, start)
            if start < stop:
                remaining.append((start, stop))
        self._free_runs = remaining
        self._free_count -= count
        return pages

    def free(self, pages: Sequence[int]) -> None:
        """Validate the entire release before changing ownership."""
        try:
            ordered = sorted(index(page) for page in pages)
        except TypeError as exc:
            raise ValueError("physical KV page IDs must be integers") from exc
        if not ordered:
            return
        if ordered[0] < 1 or ordered[-1] > self.total_pages:
            raise ValueError("physical KV page ID out of range")

        coalesced: list[tuple[int, int]] = []
        for start, stop in merge(self._free_runs, ((p, p + 1) for p in ordered)):
            if coalesced:
                lo, hi = coalesced[-1]
                if start < hi:
                    raise ValueError(f"physical KV page {start} was freed twice")
                if start == hi:
                    coalesced[-1] = (lo, stop)
                    continue
            coalesced.append((start, stop))
        self._free_runs = coalesced
        self._free_count += len(ordered)

    def fragmentation_metrics(self) -> dict[str, float | int]:
        largest = max((stop - start for start, stop in self._free_runs), default=0)
        return {
            "total_pages": self.total_pages,
            "free_pages": self.free_count,
            "used_pages": self.total_pages - self.free_count,
            "num_free_runs": len(self._free_runs),
            "largest_free_run": largest,
            "external_fragmentation_ratio": (
                1.0 - largest / self.free_count if self.free_count else 0.0
            ),
        }


class IdleKVDefragPlannerV3:
    """Relocate one logical segment into one free extent per idle tick."""

    def plan_chain_defrag(
        self,
        target_id: str,
        page_table: Sequence[int],
        allocator: ContiguousRunKVAllocatorV3,
        *,
        page_hashes: Sequence[bytes] | None = None,
        pinned_in_use_phys: set[int] | None = None,
        min_chain_len: int = 8,
        target_contiguity: float = 0.85,
        max_moves_per_tick: int = 8,
    ) -> DefragTickPlanV3:
        """Plan copies and commit page ownership only for a strict improvement.

        Pass a live, unpadded table of exclusively owned allocated pages, not
        shared prefix pages. In one idle section, the caller must apply the
        copies and publish the new table and any hash-index changes before any
        further allocation or kernel dispatch can reuse the old pages.
        """
        table = tuple(page_table)
        length = len(table)
        before = measure_page_table_contiguity(table)
        unchanged = DefragTickPlanV3((), table, before, before, None)
        limit = min(length, max_moves_per_tick, allocator.free_count)
        if (
            length <= 1
            or length < min_chain_len
            or before >= target_contiguity
            or limit <= 0
            or (pinned_in_use_phys and not pinned_in_use_phys.isdisjoint(table))
        ):
            return unchanged

        table = tuple(index(page) for page in table)
        if len(set(table)) != length or any(
            not 1 <= page <= allocator.total_pages
            or allocator._covering_run(page, 1) is not None
            for page in table
        ):
            raise ValueError("page_table must contain distinct, allocated KV pages")
        if page_hashes is not None and len(page_hashes) != length:
            raise ValueError("page_hashes must match page_table length")

        # Prefix counts of broken edges let us score a window without copying
        # the page table. Moving a window fixes every internal edge. Only its
        # two outside edges depend on where we place it.
        breaks = [0]
        for left_page, right_page in pairwise(table):
            breaks.append(breaks[-1] + int(right_page != left_page + 1))
        best_gain = 0
        best = None
        for count in range(1, limit + 1):
            generic_run = allocator._best_fit(count)
            if generic_run is None:
                break
            generic_start = allocator._free_runs[generic_run][0]
            for start in range(length - count + 1):
                end = start + count
                broken = breaks[min(end, length - 1)] - breaks[max(0, start - 1)]
                if broken <= best_gain:
                    continue
                left = table[start - 1] + 1 if start else None
                right = table[end] - count if end < length else None
                # Only these two positions can attach to an unchanged
                # neighbor. For all other positions, best-fit is sufficient.
                for dst in (left, right, generic_start):
                    if dst is None:
                        continue
                    gain = broken - (left is not None and dst != left) - (
                        right is not None and dst != right
                    )
                    if gain <= best_gain:
                        continue
                    run_idx = (
                        generic_run if dst == generic_start else allocator._covering_run(dst, count)
                    )
                    if run_idx is not None:
                        best_gain = gain
                        best = (start, end, dst, run_idx)

        if best is None:
            return unchanged

        start, end, dst, run_idx = best
        destinations = tuple(range(dst, dst + end - start))
        moves = tuple(
            PageRelocationMove(
                table[logical], physical,
                None if page_hashes is None else page_hashes[logical],
            )
            for logical, physical in enumerate(destinations, start)
        )
        updated = table[:start] + destinations + table[end:]
        after = measure_page_table_contiguity(updated)

        # Destinations are all initially free, so no copy can overwrite any
        # source, even before the other copies have run.
        allocator._take(run_idx, dst, end - start)
        allocator.free(table[start:end])
        return DefragTickPlanV3(moves, updated, before, after, target_id)
