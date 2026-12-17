# cython: annotation_typing=False
"""Read-only prefix inspection and reusable boundary planning for scheduling and execution."""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from torad_tpu.cache.prefix.pages import (
    V3_PREFIX_PAGE_SIZE,
    PrefixCacheEntry,
    V3PagePrefixCache,
    compute_page_hashes,
)


def resolve_page_size(
    prefix_cache: V3PagePrefixCache | None,
    page_size: int,
) -> int:
    ps = int(page_size)
    if ps <= 0:
        raise ValueError(f"page_size must be > 0, got {page_size}")
    if prefix_cache is not None:
        cache_ps = getattr(prefix_cache, "page_size", None)
        if cache_ps is not None:
            cache_ps_int = int(cache_ps)
            if cache_ps_int <= 0:
                raise ValueError(f"prefix_cache.page_size must be > 0, got {cache_ps}")
            if ps != cache_ps_int:
                # If caller left the default 1024 on a custom-page-size test cache, adopt cache_ps;
                # if caller explicitly passed a conflicting non-default page_size, reject mismatch.
                if ps == V3_PREFIX_PAGE_SIZE:
                    return cache_ps_int
                raise ValueError(
                    f"page_size={ps} does not match prefix_cache.page_size={cache_ps_int}"
                )
    return ps


# ---------------------------------------------------------------------------
# 1. Zero-29GiB-Cascade Branch-Point Snapshot Policy
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PrefixInspectionV3:
    """Read-only prefix-cache inspection and branch-point snapshot plan for one prompt.

    Attributes:
        total_tokens: Length of `prompt_tokens`.
        page_size: KV page size in tokens (`1024` in production).
        total_pages: Total physical KV pages needed by the prompt (`ceil(total_tokens / page_size)`).
        num_full_pages: Number of full `page_size`-token pages (`total_tokens // page_size`).
        max_restorable_pages: Maximum pages `match_prefix` may restore (`(total_tokens - 1) // page_size`),
            always leaving `>= 1` suffix token to produce the first output logit.
        deepest_matched_pages: Total contiguous cached full pages matching `prompt_tokens`.
        deepest_restorable_pages: Deepest matched page `<= max_restorable_pages` that already holds
            a live `BoundarySnapshot` (exact page count where replay starts).
        replay_start_tokens: Token offset `deepest_restorable_pages * page_size` where prefill starts.
        replay_cached_pages: Number of already-cached full pages replayed due to missing snapshots.
        page_hashes: Precomputed rolling SHA-256 hashes for all `num_full_pages` full pages.
        matched_phys_pages: Physical page IDs of the `deepest_matched_pages` matched entries.
        restorable_phys_pages: Physical page IDs of the `deepest_restorable_pages` restorable entries.
        unpinned_restorable_hashes: Subset of restorable `page_hashes` currently at `refcount == 0`.
        snapshot_target_pages: At most **2** 1-based page counts (`pos // page_size`) where prefill
            should capture a `BoundarySnapshot` (branch point + prompt's final full page).
        snapshot_target_positions: Exact token positions `{p * page_size for p in snapshot_target_pages}`.
        legacy_cascade_snapshot_pages: 1-based pages that the naive `existing_entry.snapshot is None`
            rule would have snapshotted during prefill (for diagnostics and savings verification).
    """

    total_tokens: int
    page_size: int
    total_pages: int
    num_full_pages: int
    max_restorable_pages: int
    deepest_matched_pages: int
    deepest_restorable_pages: int
    replay_start_tokens: int
    replay_cached_pages: int
    page_hashes: list[bytes]
    matched_phys_pages: list[int]
    restorable_phys_pages: list[int]
    unpinned_restorable_hashes: frozenset[bytes]
    snapshot_target_pages: frozenset[int]
    snapshot_target_positions: frozenset[int]
    legacy_cascade_snapshot_pages: frozenset[int]

    @property
    def required_new_pages(self) -> int:
        """Net new physical KV pages needed beyond `deepest_restorable_pages`."""
        return max(0, self.total_pages - self.deepest_restorable_pages)

    @property
    def suffix_tokens_to_prefill(self) -> int:
        """Total tokens remaining to execute starting from `replay_start_tokens`."""
        return max(0, self.total_tokens - self.replay_start_tokens)

    @property
    def saved_snapshot_copies(self) -> int:
        """Number of redundant D2H `BoundarySnapshot` copies eliminated vs legacy replay."""
        return max(0, len(self.legacy_cascade_snapshot_pages) - len(self.snapshot_target_pages))

    def should_capture_snapshot_at_page(self, page_count_1based: int) -> bool:
        """Return `True` iff 1-based `page_count_1based` (`pos // page_size`) is a snapshot target."""
        return int(page_count_1based) in self.snapshot_target_pages

    def should_capture_snapshot_at_pos(self, pos_tokens: int) -> bool:
        """Return `True` iff token boundary `pos_tokens` (`k * page_size`) is a snapshot target."""
        pos = int(pos_tokens)
        if pos <= 0 or (pos % self.page_size) != 0:
            return False
        return (pos // self.page_size) in self.snapshot_target_pages


PrefixReplayPlanV3 = PrefixInspectionV3


def _lookup_prefix_chain_readonly(
    prefix_cache: V3PagePrefixCache,
    page_hashes: Sequence[bytes],
) -> tuple[list[PrefixCacheEntry], list[bool], list[bool]]:
    """Read contiguous matching `PrefixCacheEntry` nodes with zero refcount/LRU/telemetry mutation."""
    entries: list[PrefixCacheEntry] = []
    has_snapshot: list[bool] = []
    is_unpinned: list[bool] = []

    lock = getattr(prefix_cache, "_lock", None)
    raw_entries = getattr(prefix_cache, "_entries", None)
    parked_counts = getattr(prefix_cache, "_parked_page_counts", None)

    if lock is not None and isinstance(raw_entries, dict):
        with lock:
            expected_parent: bytes | None = None
            for h in page_hashes:
                entry = raw_entries.get(h)
                if entry is None or entry.parent_hash != expected_parent:
                    break
                entries.append(entry)
                has_snapshot.append(entry.snapshot is not None)
                evictable_now = entry.refcount == 0 or (
                    isinstance(parked_counts, dict)
                    and entry.refcount <= parked_counts.get(h, 0)
                )
                is_unpinned.append(evictable_now)
                expected_parent = h
        return entries, has_snapshot, is_unpinned

    expected_parent = None
    for h in page_hashes:
        entry = prefix_cache.get_entry(h)
        if entry is None or entry.parent_hash != expected_parent:
            break
        entries.append(entry)
        has_snapshot.append(entry.snapshot is not None)
        evictable_now = entry.refcount == 0 or (
            isinstance(parked_counts, dict)
            and entry.refcount <= parked_counts.get(h, 0)
        )
        is_unpinned.append(evictable_now)
        expected_parent = h
    return entries, has_snapshot, is_unpinned


def inspect_prefix_match_v3(
    prefix_cache: V3PagePrefixCache | None,
    prompt_tokens: Sequence[int],
    page_size: int = V3_PREFIX_PAGE_SIZE,
    *,
    precomputed_hashes: Sequence[bytes] | None = None,
) -> PrefixInspectionV3:
    """Inspect cached prefix state and select `<= 2` snapshot targets with zero cache mutation.

    Computes rolling SHA-256 hashes outside `prefix_cache._lock` (or reuses `precomputed_hashes`),
    inspects the contiguous prefix chain in a single read-only pass (without modifying `refcount`,
    LRU order, or hit/miss stats), and selects at most two 1-based page counts (`pos // page_size`)
    for `BoundarySnapshot` capture:
      1. `deepest_matched_pages` when `deepest_matched_pages > deepest_restorable_pages`
         (promotes ONLY the branch point instead of every intermediate snapshotless page), and
      2. `num_full_pages` (`len(prompt_tokens) // page_size`) so follow-up turns restore in O(1).
    """
    ps = resolve_page_size(prefix_cache, page_size)
    n_tokens = len(prompt_tokens)
    if n_tokens <= 0:
        return PrefixInspectionV3(
            total_tokens=0,
            page_size=ps,
            total_pages=0,
            num_full_pages=0,
            max_restorable_pages=0,
            deepest_matched_pages=0,
            deepest_restorable_pages=0,
            replay_start_tokens=0,
            replay_cached_pages=0,
            page_hashes=[],
            matched_phys_pages=[],
            restorable_phys_pages=[],
            unpinned_restorable_hashes=frozenset(),
            snapshot_target_pages=frozenset(),
            snapshot_target_positions=frozenset(),
            legacy_cascade_snapshot_pages=frozenset(),
        )

    total_pages = (n_tokens + ps - 1) // ps
    num_full_pages = n_tokens // ps
    max_restorable_pages = (n_tokens - 1) // ps if n_tokens > ps else 0
    if num_full_pages > 0:
        if precomputed_hashes is not None and len(precomputed_hashes) >= num_full_pages:
            page_hashes = list(precomputed_hashes[:num_full_pages])
        else:
            page_hashes = compute_page_hashes(prompt_tokens, page_size=ps)
    else:
        page_hashes = []

    if prefix_cache is None or num_full_pages == 0:
        return PrefixInspectionV3(
            total_tokens=n_tokens,
            page_size=ps,
            total_pages=total_pages,
            num_full_pages=num_full_pages,
            max_restorable_pages=max_restorable_pages,
            deepest_matched_pages=0,
            deepest_restorable_pages=0,
            replay_start_tokens=0,
            replay_cached_pages=0,
            page_hashes=page_hashes,
            matched_phys_pages=[],
            restorable_phys_pages=[],
            unpinned_restorable_hashes=frozenset(),
            snapshot_target_pages=frozenset(),
            snapshot_target_positions=frozenset(),
            legacy_cascade_snapshot_pages=frozenset(),
        )

    matched_entries, matched_has_snap, matched_is_unpinned = _lookup_prefix_chain_readonly(
        prefix_cache, page_hashes
    )
    deepest_matched_pages = len(matched_entries)
    matched_phys_pages = [e.phys_page for e in matched_entries]

    deepest_restorable_pages = 0
    restorable_scan_limit = min(deepest_matched_pages, max_restorable_pages)
    for idx in range(restorable_scan_limit):
        if matched_has_snap[idx]:
            deepest_restorable_pages = idx + 1

    restorable_phys_pages = matched_phys_pages[:deepest_restorable_pages]
    unpinned_restorable_hashes = frozenset(
        page_hashes[idx]
        for idx in range(deepest_restorable_pages)
        if matched_is_unpinned[idx]
    )

    can_store_snapshots = (
        int(getattr(prefix_cache, "max_snapshots", 1)) > 0
        and int(getattr(prefix_cache, "max_snapshot_bytes", 1)) > 0
    )

    targets: set[int] = set()
    if can_store_snapshots:
        # Target 1: Single branch point where this prompt diverges from an unsnapshotted cached chain.
        if deepest_matched_pages > deepest_restorable_pages:
            if not matched_has_snap[deepest_matched_pages - 1]:
                targets.add(deepest_matched_pages)
            elif (
                max_restorable_pages > deepest_restorable_pages
                and not matched_has_snap[max_restorable_pages - 1]
            ):
                # Exact-length retries need page K-1 even if longer turns can restore page K.
                targets.add(max_restorable_pages)

        # Target 2: Prompt's own final full-page boundary so follow-up turns restore in O(1).
        if num_full_pages > deepest_restorable_pages:
            final_already_snapshotted = (
                num_full_pages <= deepest_matched_pages
                and matched_has_snap[num_full_pages - 1]
            )
            if not final_already_snapshotted:
                targets.add(num_full_pages)

    assert len(targets) <= 2

    # Compute exact set of pages the buggy `live_tpu_v3_runner.py:2848` check would have copied
    legacy_targets: set[int] = set()
    if can_store_snapshots:
        last_full_end_page = ((n_tokens - 1) // ps) if n_tokens > ps else (1 if n_tokens == ps else 0)
        for p in range(deepest_restorable_pages + 1, num_full_pages + 1):
            if p <= deepest_matched_pages:
                if not matched_has_snap[p - 1]:
                    legacy_targets.add(p)
            elif p == last_full_end_page:
                legacy_targets.add(p)

    replay_start_tokens = deepest_restorable_pages * ps
    replay_cached_pages = max(0, restorable_scan_limit - deepest_restorable_pages)
    target_fset = frozenset(targets)
    target_pos_fset = frozenset(p * ps for p in target_fset)

    return PrefixInspectionV3(
        total_tokens=n_tokens,
        page_size=ps,
        total_pages=total_pages,
        num_full_pages=num_full_pages,
        max_restorable_pages=max_restorable_pages,
        deepest_matched_pages=deepest_matched_pages,
        deepest_restorable_pages=deepest_restorable_pages,
        replay_start_tokens=replay_start_tokens,
        replay_cached_pages=replay_cached_pages,
        page_hashes=page_hashes,
        matched_phys_pages=matched_phys_pages,
        restorable_phys_pages=restorable_phys_pages,
        unpinned_restorable_hashes=unpinned_restorable_hashes,
        snapshot_target_pages=target_fset,
        snapshot_target_positions=target_pos_fset,
        legacy_cascade_snapshot_pages=frozenset(legacy_targets),
    )


def plan_prefix_replay_and_snapshot_targets(
    prefix_cache: V3PagePrefixCache | None,
    prompt_tokens: Sequence[int],
    page_size: int = V3_PREFIX_PAGE_SIZE,
    *,
    inspection: PrefixInspectionV3 | None = None,
    precomputed_hashes: Sequence[bytes] | None = None,
) -> PrefixReplayPlanV3:
    """Plan prefix restoration offset, precomputed page hashes, and `<= 2` snapshot target pages.

    Drop-in planner for `LiveTPUv3Engine.begin_prefill` / `prefill_one_chunk`. Reuses a precomputed
    `inspection` or `precomputed_hashes` when supplied by the admission layer so page hashing runs
    only once per request.
    """
    if inspection is not None:
        return inspection
    return inspect_prefix_match_v3(
        prefix_cache, prompt_tokens, page_size=page_size, precomputed_hashes=precomputed_hashes
    )


def should_capture_boundary_snapshot_v3(
    pos_tokens: int,
    snapshot_target_pages: AbstractSet[int],
    *,
    page_size: int = V3_PREFIX_PAGE_SIZE,
) -> bool:
    """O(1) predicate for `LiveTPUv3Engine.prefill_one_chunk` at `pos % page_size == 0`."""
    ps = int(page_size)
    if ps <= 0:
        raise ValueError(f"page_size must be > 0, got {page_size}")
    pos = int(pos_tokens)
    if pos <= 0 or (pos % ps) != 0:
        return False
    return (pos // ps) in snapshot_target_pages
