# cython: annotation_typing=False
"""250K+ Branching Snapshot Policy, Prefix-Aware KV Admission, & Sampling-Regime Grouping (TPU v3).

Solves three long-context (`250K-291K` tokens) and multi-client serving bottlenecks for
Inkling 2 Small + Tuned DSpark on 4-chip Cloud TPU `v5p-8` so they plug directly into
`v3_prefix_cache.py`, `live_tpu_v3_runner.py`, `v3_http_app.py`, and `v3_async_scheduler.py`:

  1. **Zero-29GiB-Cascade Branch-Point Snapshot Policy**
     (`inspect_prefix_match_v3`, `plan_prefix_replay_and_snapshot_targets`):
     - Read-only (`zero refcount / LRU / hit-miss mutation`) prefix inspection that finds both
       `deepest_matched_pages` (all contiguous cached KV pages matching `prompt_tokens`) and
       `deepest_restorable_pages` (the deepest matched page `<= (len(prompt_tokens) - 1) // page_size`
       that already holds a live host-RAM `BoundarySnapshot`, where replay can actually start).
     - Selects **at most 2** 1-based page counts (`snapshot_target_pages: frozenset[int]`) for
       `BoundarySnapshot` capture during prefill:
         (a) the **single branch point** `deepest_matched_pages` when
             `deepest_matched_pages > deepest_restorable_pages`, and
         (b) `num_full_pages` (`len(prompt_tokens) // page_size`), the prompt's own final
             full-page boundary (when not already snapshotted) so follow-up turns restore in O(1).
     - Eliminates the intermediate-page D2H cascade (`240 * 124 MiB = 29.76 GiB` down to
       `<= 2 * 124 MiB = 248 MiB`, a **120x** D2H reduction on 240-page shared prefixes).

  2. **Prefix-Aware Non-Blocking KV Page Admission**
     (`estimate_required_new_pages_v3`, `select_admissible_pending_indices_v3`,
      `plan_pending_admissions_v3`, `decompose_engine_page_pool_v3`,
      `PrefixAwareAdmissionControllerV3`):
     - Charges only `total_pages - deepest_restorable_pages` new physical KV pages so a 250K
       follow-up turn sharing 244 restorable pages needs **1** new page instead of 245.
     - Tracks `free_unpinned_pages` and `evictable_cached_pages` across multiple simultaneous
       admissions in a single scheduler tick without double-counting evictable prefix-cache pages
       (neither across concurrent cold prompts nor against unpinned cached pages that an admitted
       warm prompt itself transitions from `refcount == 0` to `refcount > 0`).
     - Eliminates head-of-line (HOL) blocking behind a large cold prompt while bounding bypasses
       with `max_hol_skips` (`first_waiter_skips >= max_hol_skips` reserves capacity so a large
       cold prompt never starves).

  3. **Sampling-Mode Batch Grouping**
     (`partition_batch_by_sampling_regime_v3`, `classify_sampling_mode_v3`):
     - Recognizes that greedy (`temperature <= 1e-5`, regardless of `top_p`) is an exact special
       case inside `_sharded_softmax_and_gumbel_sample` (`stochastic_mode="full_vocab"`), so mixed
       `greedy + (temperature > 0, top_p >= 1.0)` batches run in ONE unified zero-sort
       `"full_vocab"` step (`zero top_k`, `zero all_gather(256)`, `zero argsort`).
     - Keeps small mixed batches (`len(items) < split_min_total_batch`) unified to avoid an extra
       HBM3 weight sweep, and partitions larger batches into `(fast_group, top_p_group)` whenever
       isolating `0 < top_p < 1.0` requests shrinks the compiled `top_p` batch bucket.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Any, Iterator, Mapping, Optional, Sequence, Tuple

from models.inkling2_small.serving.prefix_cache import (
    PrefixCacheEntry,
    V3PagePrefixCache,
    V3_PREFIX_PAGE_SIZE,
    compute_page_hashes,
)

V3_LONG_CONTEXT_PAGE_SIZE: int = V3_PREFIX_PAGE_SIZE


class KVPagePoolExhausted(RuntimeError):
    """No free or evictable KV page is left for these sessions' next decode step.

    Raised before any device work, so the caller can set just these sessions aside
    and run the step for everyone else.
    """

    def __init__(self, session_ids: Sequence[str]) -> None:
        self.session_ids = tuple(session_ids)
        super().__init__(
            f"Global KV page pool exhausted for {len(self.session_ids)} session(s)"
        )
V3_GREEDY_TEMP_EPS: float = 1e-5
V3_FULL_VOCAB_TOP_P_MIN: float = 1.0 - 1e-6
V3_DECODE_BATCH_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32)
V3_APPROX_BOUNDARY_SNAPSHOT_BYTES: int = 124 * 1024 * 1024
ROLLING_PREFILL_WINDOW_PAGES: int = 32
DEFAULT_MIN_DECODE_HEADROOM_PAGES: int = 8
DEFAULT_MAX_FAST_COLD_OVERFLOW: int = 2


def _resolve_page_size(
    prefix_cache: Optional[V3PagePrefixCache],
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
) -> Tuple[list[PrefixCacheEntry], list[bool], list[bool]]:
    """Read contiguous matching `PrefixCacheEntry` nodes with zero refcount/LRU/telemetry mutation."""
    entries: list[PrefixCacheEntry] = []
    has_snapshot: list[bool] = []
    is_unpinned: list[bool] = []

    lock = getattr(prefix_cache, "_lock", None)
    raw_entries = getattr(prefix_cache, "_entries", None)
    parked_counts = getattr(prefix_cache, "_parked_page_counts", None)

    if lock is not None and isinstance(raw_entries, dict):
        with lock:
            expected_parent: Optional[bytes] = None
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
    prefix_cache: Optional[V3PagePrefixCache],
    prompt_tokens: Sequence[int],
    page_size: int = V3_PREFIX_PAGE_SIZE,
    *,
    precomputed_hashes: Optional[Sequence[bytes]] = None,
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
    ps = _resolve_page_size(prefix_cache, page_size)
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
            elif max_restorable_pages > deepest_restorable_pages:
                # Exact-multiple retry (`n_tokens == K * page_size`) where page K already has a
                # snapshot for longer follow-ups, but page K-1 (`max_restorable_pages`) does not:
                # promote K-1 so exact-length retries also restore K-1 pages in O(1).
                if not matched_has_snap[max_restorable_pages - 1]:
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
            else:
                if p == last_full_end_page:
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
    prefix_cache: Optional[V3PagePrefixCache],
    prompt_tokens: Sequence[int],
    page_size: int = V3_PREFIX_PAGE_SIZE,
    *,
    inspection: Optional[PrefixInspectionV3] = None,
    precomputed_hashes: Optional[Sequence[bytes]] = None,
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


# ---------------------------------------------------------------------------
# 2. Prefix-Aware Non-Blocking KV Page Admission
# ---------------------------------------------------------------------------
def engine_tracks_kv_pages_v3(engine: Any) -> bool:
    """Return `True` if `engine` exposes KV page pool capacity (`_free_pages` or `free_page_count`)."""
    if getattr(engine, "_free_pages", None) is not None:
        return True
    if getattr(engine, "free_unpinned_page_count", None) is not None:
        return True
    if getattr(engine, "free_page_count", None) is not None:
        return True
    return False


def decompose_engine_page_pool_v3(engine: Any) -> Tuple[int, int]:
    """Decompose `engine`'s available KV capacity into `(free_unpinned_pages, evictable_cached_pages)`.

    Drains completed `AsyncTurnParker` reclaims first when `_drain_async_reclaims` is present so
    `len(engine._free_pages)` is never stale during continuous admission.
    Guards against the `LiveTPUv3Engine.free_page_count` trap: `engine.free_page_count` ALREADY
    sums `len(engine._free_pages) + engine.prefix_cache.evictable_page_count`, so adding
    `evictable_page_count` to `free_page_count` would double-count every evictable prefix page!
    """
    drain_fn = getattr(engine, "_drain_async_reclaims", None)
    if callable(drain_fn):
        drain_fn()

    prefix_cache = getattr(engine, "prefix_cache", None)
    evictable = int(prefix_cache.evictable_page_count) if prefix_cache is not None else 0

    raw_free_list = getattr(engine, "_free_pages", None)
    if raw_free_list is not None:
        return max(0, len(raw_free_list)), max(0, evictable)

    free_unpinned_attr = getattr(engine, "free_unpinned_page_count", None)
    if free_unpinned_attr is not None:
        return max(0, int(free_unpinned_attr)), max(0, evictable)

    total_free_attr = getattr(engine, "free_page_count", None)
    if total_free_attr is not None:
        total_free = max(0, int(total_free_attr))
        return max(0, total_free - max(0, evictable)), max(0, evictable)

    return 0, max(0, evictable)


def _estimate_parked_match_tokens_safe(
    prefix_cache: Optional[V3PagePrefixCache],
    prompt_tokens: Sequence[int],
    *,
    precomputed_hashes: Optional[Sequence[bytes]] = None,
) -> int:
    """Read-only parked/pinned turn match estimate via `estimate_parked_match_tokens` when exposed."""
    if prefix_cache is None or not prompt_tokens:
        return 0
    parked_fn = getattr(prefix_cache, "estimate_parked_match_tokens", None)
    if not callable(parked_fn):
        return 0
    try:
        if precomputed_hashes is not None:
            try:
                return max(
                    0,
                    min(
                        len(prompt_tokens) - 1,
                        int(parked_fn(prompt_tokens, precomputed_hashes=precomputed_hashes)),
                    ),
                )
            except TypeError:
                pass
        return max(0, min(len(prompt_tokens) - 1, int(parked_fn(prompt_tokens))))
    except Exception:
        return 0


def _estimate_tier2_restorable_pages(
    prefix_cache: Optional[V3PagePrefixCache],
    tiered_kv: Any,
    page_hashes: Sequence[bytes],
    max_restorable_pages: int,
    hbm_restorable_pages: int,
) -> int:
    """Count deepest contiguous restorable prefix page across HBM + Tier-2 Host/NVMe (`0` if none deeper)."""
    if tiered_kv is None or max_restorable_pages <= hbm_restorable_pages or not page_hashes:
        return 0
    raw_entries = getattr(tiered_kv, "_entries", None)
    nvme = getattr(tiered_kv, "_nvme_tier", None)
    if isinstance(raw_entries, dict) and not raw_entries and nvme is None:
        return 0
    get_meta = getattr(tiered_kv, "get_entry_metadata", None)
    if not callable(get_meta):
        return 0
    limit = min(int(max_restorable_pages), len(page_hashes))
    best_pages = 0
    for idx in range(limit):
        h = page_hashes[idx]
        if prefix_cache is not None and prefix_cache.get_entry(h) is not None:
            continue
        try:
            in_host, in_hbm, snap, _ = get_meta(h)
        except Exception:
            break
        has_nvme = bool(nvme is not None and nvme.has_page(h))
        if in_host or in_hbm or has_nvme:
            if snap is not None or (nvme is not None and nvme.has_snapshot(h)):
                best_pages = idx + 1
            continue
        break
    return best_pages


def estimate_cold_prefill_tokens_v3(
    prefix_cache: Optional[V3PagePrefixCache],
    prompt_tokens: Sequence[int],
    *,
    page_size: int = V3_PREFIX_PAGE_SIZE,
    inspection: Optional[PrefixInspectionV3] = None,
    precomputed_hashes: Optional[Sequence[bytes]] = None,
    tiered_kv: Any = None,
) -> int:
    """Estimate uncached/cold tokens for two-lane admission without mutating cache state.

    Combines HBM page-aligned restorable prefix hits (`info.replay_start_tokens`), parked-turn /
    pinned sub-page hits (`estimate_parked_match_tokens`), and Tier-2 Host/NVMe offloaded prefix
    hits so a long follow-up turn parked or offloaded at e.g. 218K/220K tokens is classified as
    warm (`<= 2048` cold) instead of being starved behind heavy cold prefills.
    """
    n_tokens = len(prompt_tokens)
    if n_tokens <= 0:
        return 0
    if prefix_cache is None:
        return n_tokens

    replay_tokens = 0
    info: Optional[PrefixInspectionV3] = inspection
    if info is not None:
        replay_tokens = max(0, int(info.replay_start_tokens))
    else:
        pc_has_entries = bool(getattr(prefix_cache, "_entries", True))
        if pc_has_entries or tiered_kv is not None:
            try:
                info = inspect_prefix_match_v3(
                    prefix_cache, prompt_tokens, page_size=page_size, precomputed_hashes=precomputed_hashes
                )
                replay_tokens = max(0, int(info.replay_start_tokens))
            except Exception:
                replay_tokens = 0
                info = None

    hashes_for_lookup = (
        info.page_hashes
        if (info is not None and info.page_hashes)
        else precomputed_hashes
    )
    parked_tokens = _estimate_parked_match_tokens_safe(
        prefix_cache, prompt_tokens, precomputed_hashes=hashes_for_lookup
    )
    tier2_tokens = 0
    if tiered_kv is not None and info is not None:
        t2_pages = _estimate_tier2_restorable_pages(
            prefix_cache,
            tiered_kv,
            info.page_hashes,
            info.max_restorable_pages,
            info.deepest_restorable_pages,
        )
        tier2_tokens = t2_pages * info.page_size
    return max(0, n_tokens - max(replay_tokens, parked_tokens, tier2_tokens))


def estimate_required_new_pages_v3(
    prompt_tokens: Sequence[int],
    *,
    prefix_cache: Optional[V3PagePrefixCache] = None,
    page_size: int = V3_PREFIX_PAGE_SIZE,
) -> int:
    """Return net new physical KV pages needed (`total_pages - effective_restorable_pages`).

    Charges ONLY for suffix/unrestored pages not already backed by a snapshot-restorable entry
    or parked turn in `prefix_cache`. Does not mutate `prefix_cache` refcounts or LRU state.
    """
    ps = _resolve_page_size(prefix_cache, page_size)
    n_tokens = len(prompt_tokens)
    if n_tokens <= 0:
        return 0
    total_pages = (n_tokens + ps - 1) // ps
    if prefix_cache is None:
        return total_pages
    info = inspect_prefix_match_v3(prefix_cache, prompt_tokens, page_size=ps)
    parked_tokens = _estimate_parked_match_tokens_safe(prefix_cache, prompt_tokens)
    parked_full_pages = min(info.max_restorable_pages, parked_tokens // ps)
    effective_restorable = max(info.deepest_restorable_pages, parked_full_pages)
    return max(0, info.total_pages - effective_restorable)


def compute_rolling_prefill_reserved_pages(
    sessions: Any,
    page_size: int = V3_PREFIX_PAGE_SIZE,
    window_pages: int = ROLLING_PREFILL_WINDOW_PAGES,
    *,
    exclude_session_id: Optional[str] = None,
    use_rolling_window: bool = True,
) -> int:
    """Compute O(S) unallocated KV pages reserved for in-progress prefills.

    Shared helper for `scheduler.py` and `engine.py`. Accepts either a `Mapping[str, LiveSession]`
    (such as `engine.sessions`) or any iterable of session objects exposing `prefill_tokens` and
    `page_table` (and optional `session_id`).

    For each session actively prefilling (`bool(prefill_tokens)`):
      - `remaining = max(0, ceil(len(prefill_tokens) / page_size) - len(page_table))`
      - When `use_rolling_window=True` and `window_pages > 0`, charges `min(remaining, window_pages)`
        (vLLM-V1 incremental rolling lookahead) so 285K cold prompts at `pos=16K` reserve only
        `window_pages` ahead instead of locking `~269` future pages upfront.
      - When `use_rolling_window=False` or `window_pages <= 0`, reserves the full `remaining`.
    """
    ps = int(page_size)
    if ps <= 0:
        raise ValueError(f"page_size must be > 0, got {page_size}")
    win = int(window_pages)
    if win < 0:
        raise ValueError(f"window_pages must be >= 0, got {window_pages}")
    if sessions is None:
        return 0

    reserved = 0
    if isinstance(sessions, Mapping):
        entries_iter = sessions.items()
        for sid, sess in entries_iter:
            if exclude_session_id is not None and (
                sid == exclude_session_id or getattr(sess, "session_id", None) == exclude_session_id
            ):
                continue
            ptoks = getattr(sess, "prefill_tokens", None)
            if not ptoks:
                continue
            n_tok = len(ptoks)
            if n_tok <= 0:
                continue
            need_p = (n_tok + ps - 1) // ps
            ptab = getattr(sess, "page_table", None)
            alloc_p = len(ptab) if ptab is not None else 0
            rem_p = need_p - alloc_p
            if rem_p > 0:
                reserved += min(rem_p, win) if (use_rolling_window and win > 0) else rem_p
        return reserved

    for sess in sessions:
        if exclude_session_id is not None and getattr(sess, "session_id", None) == exclude_session_id:
            continue
        ptoks = getattr(sess, "prefill_tokens", None)
        if not ptoks:
            continue
        n_tok = len(ptoks)
        if n_tok <= 0:
            continue
        need_p = (n_tok + ps - 1) // ps
        ptab = getattr(sess, "page_table", None)
        alloc_p = len(ptab) if ptab is not None else 0
        rem_p = need_p - alloc_p
        if rem_p > 0:
            reserved += min(rem_p, win) if (use_rolling_window and win > 0) else rem_p
    return reserved


@dataclass(frozen=True)
class AdmissionBatchPlanV3:
    """Detailed admission result for one scheduler tick."""

    admitted_indices: list[int]
    per_candidate_new_pages: list[int]
    per_candidate_cold_tokens: list[int]
    free_unpinned_pages_used: int
    evictable_pages_used: int
    newly_pinned_cached_pages: int
    blocked_head_index: Optional[int]
    next_first_waiter_skips: int
    deferred_heavy: int = 0
    per_candidate_charged_pages: Tuple[int, ...] = ()
    rolling_window_applied: bool = False
    over_capacity_indices: Tuple[int, ...] = ()
    committed_prefill_full_pages: int = 0


def _resolve_total_pool_capacity(
    tiered_kv: Any,
    total_pool_capacity: Optional[int],
    *,
    observed_available_pages: int,
) -> Optional[int]:
    if total_pool_capacity is not None:
        cap = int(total_pool_capacity)
        if cap <= 0:
            raise ValueError(f"total_pool_capacity must be > 0, got {total_pool_capacity}")
        return cap
    if tiered_kv is not None:
        raw_cap = getattr(tiered_kv, "max_hbm_pages", None)
        if raw_cap is not None:
            try:
                cap_int = int(raw_cap)
            except (TypeError, ValueError):
                cap_int = 0
            if cap_int > 0:
                return max(cap_int, max(0, int(observed_available_pages)))
    return None


def plan_pending_admissions_v3(
    pending_prompt_tokens_list: Sequence[Sequence[int]],
    *,
    free_unpinned_pages: int,
    evictable_cached_pages: int,
    active_decode_count: int,
    max_batch_slots_available: int,
    prefix_cache: Optional[V3PagePrefixCache] = None,
    max_hol_skips: int = 8,
    first_waiter_skips: int = 0,
    tracked_waiter_index: int = 0,
    warm_only_threshold: Optional[int] = None,
    fast_cold_overflow_threshold: Optional[int] = None,
    max_fast_cold_overflow: int = DEFAULT_MAX_FAST_COLD_OVERFLOW,
    reserved_pages: int = 0,
    page_size: int = V3_PREFIX_PAGE_SIZE,
    precomputed_hashes_list: Optional[Sequence[Optional[Sequence[bytes]]]] = None,
    tiered_kv: Any = None,
    rolling_window_pages: int = ROLLING_PREFILL_WINDOW_PAGES,
    total_pool_capacity: Optional[int] = None,
    min_decode_headroom_pages: int = DEFAULT_MIN_DECODE_HEADROOM_PAGES,
    inflight_prefill_full_pages: int = 0,
    inflight_prefill_count: int = 0,
) -> AdmissionBatchPlanV3:
    """Select pending request indices admissible in the current tick with exact KV pool accounting.

    Invariants enforced:
      1. **Prefix-aware charging**: Each prompt is charged only `total_pages - deepest_restorable_pages`
         new pages, allowing a 250,000-token follow-up sharing 244 cached pages (`need_new == 1`)
         to enter immediately with only a handful of free pages.
      2. **vLLM-V1 Rolling Window Prefill Reservation**: When `tiered_kv is not None` (Tier-2 DDR5
         backs evictions) and `total_prompt_pages <= total_pool_capacity`, each heavy cold prefill
         candidate is charged `min(need_new, rolling_window_pages)` (default `32` pages = `32,768`
         tokens ahead) against immediate HBM capacity while guaranteeing at least
         `max(min_decode_headroom_pages, active_decode_count)` (default `>= max(8, active_decode_count)`)
         pages remain free for active decode growth. Prompts exceeding `total_pool_capacity` are
         strictly rejected (fail-fast preserved).
      3. **Zero evictable double-counting**:
         - New-page spillover past `free_unpinned_pages` deducts from `evictable_cached_pages`
           monotonically across simultaneous admissions in the same tick.
         - Unpinned cached pages (`refcount == 0`) that an admitted request *pins* via prefix match
           are removed from the evictable pool (`claimed_unpinned_hashes`) so neither that request
           nor a concurrent request in the same tick can count them as evictable for new pages,
           while two requests sharing the *same* prefix share those pinned pages at zero extra cost.
      4. **Bounded HOL-skip anti-starvation**: Fitting requests may bypass the first blocked waiter
         only while `skips_on_blocked_head < max_hol_skips`. Once `skips_on_blocked_head >= max_hol_skips`,
         no further requests bypass the head waiter until enough pages free up to admit it.
    """
    ps = _resolve_page_size(prefix_cache, page_size)
    hol_cap = int(max_hol_skips)
    if hol_cap < 0:
        raise ValueError(f"max_hol_skips must be >= 0, got {max_hol_skips}")
    rolling_win = int(rolling_window_pages)
    if rolling_win < 0:
        raise ValueError(f"rolling_window_pages must be >= 0, got {rolling_window_pages}")
    min_dec_headroom = int(min_decode_headroom_pages)
    if min_dec_headroom < 0:
        raise ValueError(
            f"min_decode_headroom_pages must be >= 0, got {min_decode_headroom_pages}"
        )

    slots_avail = max(0, int(max_batch_slots_available))
    init_free = max(0, int(free_unpinned_pages))
    init_evictable = max(0, int(evictable_cached_pages))
    active_dec_cnt = max(0, int(active_decode_count))
    base_reserved = max(0, int(reserved_pages))
    prior_head_skips = max(0, int(first_waiter_skips))
    init_committed_pf_full = max(0, int(inflight_prefill_full_pages))
    init_inflight_pf_cnt = max(0, int(inflight_prefill_count))

    pool_cap = _resolve_total_pool_capacity(
        tiered_kv,
        total_pool_capacity,
        observed_available_pages=init_free + init_evictable,
    )
    rolling_enabled = tiered_kv is not None and rolling_win > 0

    n_pending = len(pending_prompt_tokens_list)
    if slots_avail <= 0 or n_pending == 0:
        return AdmissionBatchPlanV3(
            admitted_indices=[],
            per_candidate_new_pages=[],
            per_candidate_cold_tokens=[],
            free_unpinned_pages_used=0,
            evictable_pages_used=0,
            newly_pinned_cached_pages=0,
            blocked_head_index=(0 if n_pending > 0 else None),
            next_first_waiter_skips=(prior_head_skips if n_pending > 0 else 0),
            committed_prefill_full_pages=init_committed_pf_full,
        )

    cache_evictable_total = (
        max(0, int(prefix_cache.evictable_page_count)) if prefix_cache is not None else 0
    )
    # If caller passed a smaller `evictable_cached_pages` than `prefix_cache.evictable_page_count`
    # (e.g. `evictable_cached_pages=0` in a tight-free-pool test), those `excluded_by_caller`
    # unpinned cache pages were already excluded from `init_evictable` and are not deducted twice.
    excluded_by_caller = max(0, cache_evictable_total - init_evictable)

    rem_free = init_free
    evicted_used = 0
    claimed_unpinned_hashes: set[bytes] = set()

    admitted: list[int] = []
    per_cand_new: list[int] = []
    per_cand_charged: list[int] = []
    per_cand_cold: list[int] = []
    over_capacity: list[int] = []
    blocked_head_idx: Optional[int] = None
    blocked_head_skips: int = 0
    deferred_heavy = 0
    fast_cold_admitted = 0
    fast_cold_cap = max(0, int(max_fast_cold_overflow))
    rolling_applied_any = False
    committed_prefill_full_pages = init_committed_pf_full
    concurrent_prefills_so_far = init_inflight_pf_cnt
    heavy_cold_token_floor = 4 * ps

    for idx, prompt_tokens in enumerate(pending_prompt_tokens_list):
        if len(admitted) >= slots_avail:
            if blocked_head_idx is None:
                blocked_head_idx = idx
                blocked_head_skips = prior_head_skips if idx == tracked_waiter_index else 0
            break

        # Anti-starvation barrier: once `blocked_head_idx` has been bypassed `hol_cap` times,
        # reserve remaining HBM pages and batch slots for `blocked_head_idx`.
        if blocked_head_idx is not None and blocked_head_skips >= hol_cap:
            break

        if prefix_cache is not None:
            pre_h = (
                precomputed_hashes_list[idx]
                if (precomputed_hashes_list is not None and idx < len(precomputed_hashes_list))
                else None
            )
            info = inspect_prefix_match_v3(
                prefix_cache, prompt_tokens, page_size=ps, precomputed_hashes=pre_h
            )
            total_prompt_pages = info.total_pages
            parked_tokens = _estimate_parked_match_tokens_safe(
                prefix_cache, prompt_tokens, precomputed_hashes=info.page_hashes
            )
            parked_full_pages = min(info.max_restorable_pages, parked_tokens // ps)
            effective_restorable = max(info.deepest_restorable_pages, parked_full_pages)
            need_new = max(0, info.total_pages - effective_restorable)
            tier2_pages = _estimate_tier2_restorable_pages(
                prefix_cache,
                tiered_kv,
                info.page_hashes,
                info.max_restorable_pages,
                info.deepest_restorable_pages,
            )
            cold_tokens = len(prompt_tokens) - max(
                info.replay_start_tokens, parked_tokens, tier2_pages * ps
            )
            new_unpinned_for_cand = info.unpinned_restorable_hashes - claimed_unpinned_hashes
        else:
            n_tok = len(prompt_tokens)
            cold_tokens = n_tok
            total_prompt_pages = (n_tok + ps - 1) // ps if n_tok > 0 else 0
            need_new = total_prompt_pages
            new_unpinned_for_cand = frozenset()

        exceeds_total_capacity = pool_cap is not None and total_prompt_pages > pool_cap
        used_rolling_for_cand = (
            rolling_enabled and (not exceeds_total_capacity) and need_new > rolling_win
        )
        charge_pages = rolling_win if used_rolling_for_cand else need_new

        per_cand_new.append(need_new)
        per_cand_charged.append(charge_pages)
        per_cand_cold.append(max(0, cold_tokens))

        # When the heavy lane is occupied, inspect past cold waiters without reserving pages
        # or slots. An optional bounded fast-cold overflow candidate may be admitted if it fits,
        # but a non-fitting fast-cold candidate MUST NOT become `blocked_head_idx` or stall warm work!
        is_fast_cold_overflow = False
        if warm_only_threshold is not None and cold_tokens > warm_only_threshold:
            if (
                fast_cold_overflow_threshold is not None
                and cold_tokens <= fast_cold_overflow_threshold
                and fast_cold_admitted < fast_cold_cap
            ):
                is_fast_cold_overflow = True
            else:
                deferred_heavy += 1
                continue

        if exceeds_total_capacity:
            over_capacity.append(idx)
            if is_fast_cold_overflow:
                deferred_heavy += 1
                continue
            if blocked_head_idx is None:
                blocked_head_idx = idx
                blocked_head_skips = prior_head_skips if idx == tracked_waiter_index else 0
                if blocked_head_skips >= hol_cap:
                    break
            continue

        is_heavy_cold_cand = cold_tokens > heavy_cold_token_floor and need_new > 4
        if rolling_enabled and (
            active_dec_cnt > 0
            or used_rolling_for_cand
            or (concurrent_prefills_so_far >= 1 and is_heavy_cold_cand)
        ):
            cand_decode_headroom = max(min_dec_headroom, active_dec_cnt)
        else:
            cand_decode_headroom = active_dec_cnt
        cand_reserve = cand_decode_headroom + base_reserved

        total_claimed_after = len(claimed_unpinned_hashes) + len(new_unpinned_for_cand)
        pinned_from_caller_evictable = max(0, total_claimed_after - excluded_by_caller)
        evict_pool_fits_both = (pinned_from_caller_evictable + evicted_used) <= init_evictable
        avail_evictable = (
            init_evictable - pinned_from_caller_evictable - evicted_used
            if evict_pool_fits_both
            else 0
        )
        total_hbm_avail_for_new = init_free + init_evictable - pinned_from_caller_evictable

        # Working-set-safe rolling prefill guard:
        # 1. Single-request rolling window when `active_dec_cnt == 0` (no swappable active decodes):
        #    preserved iff `need_new <= free_unpinned + evictable_cached` (cannot materialize pages
        #    beyond free+evictable when zero active decodes exist to swap out).
        # 2. Second+ concurrent heavy cold prefill (`concurrent_prefills_so_far >= 1` / `committed_prefill_full_pages > 0`):
        #    admitted in parallel ONLY when `committed_prefill_full_pages + need_new + cand_decode_headroom`
        #    fits in `init_free + init_evictable` (prevents two 250K cold prefills from colliding mid-prefill!).
        working_set_fits = True
        if rolling_enabled and is_heavy_cold_cand:
            if concurrent_prefills_so_far == 0 and committed_prefill_full_pages == 0:
                if active_dec_cnt == 0 and need_new > total_hbm_avail_for_new:
                    working_set_fits = False
            elif used_rolling_for_cand or active_dec_cnt == 0:
                if (committed_prefill_full_pages + need_new + cand_decode_headroom) > total_hbm_avail_for_new:
                    working_set_fits = False

        if (
            working_set_fits
            and evict_pool_fits_both
            and (rem_free + avail_evictable >= charge_pages + cand_reserve)
        ):
            from_free = min(rem_free, charge_pages)
            from_evict = charge_pages - from_free
            rem_free -= from_free
            evicted_used += from_evict
            if new_unpinned_for_cand:
                claimed_unpinned_hashes.update(new_unpinned_for_cand)
            admitted.append(idx)
            committed_prefill_full_pages += need_new
            concurrent_prefills_so_far += 1
            if used_rolling_for_cand:
                rolling_applied_any = True
            if is_fast_cold_overflow:
                fast_cold_admitted += 1
            if blocked_head_idx is not None:
                blocked_head_skips += 1
        elif is_fast_cold_overflow:
            deferred_heavy += 1
            continue
        else:
            if blocked_head_idx is None:
                blocked_head_idx = idx
                blocked_head_skips = prior_head_skips if idx == tracked_waiter_index else 0
                if blocked_head_skips >= hol_cap:
                    break

    return AdmissionBatchPlanV3(
        admitted_indices=admitted,
        per_candidate_new_pages=per_cand_new,
        per_candidate_cold_tokens=per_cand_cold,
        free_unpinned_pages_used=init_free - rem_free,
        evictable_pages_used=evicted_used,
        newly_pinned_cached_pages=len(claimed_unpinned_hashes),
        blocked_head_index=blocked_head_idx,
        next_first_waiter_skips=(blocked_head_skips if blocked_head_idx is not None else 0),
        deferred_heavy=deferred_heavy,
        per_candidate_charged_pages=tuple(per_cand_charged),
        rolling_window_applied=rolling_applied_any,
        over_capacity_indices=tuple(over_capacity),
        committed_prefill_full_pages=committed_prefill_full_pages,
    )


def select_admissible_pending_indices_v3(
    pending_prompt_tokens_list: Sequence[Sequence[int]],
    *,
    free_unpinned_pages: int,
    evictable_cached_pages: int,
    active_decode_count: int,
    max_batch_slots_available: int,
    prefix_cache: Optional[V3PagePrefixCache] = None,
    max_hol_skips: int = 8,
    first_waiter_skips: int = 0,
    page_size: int = V3_PREFIX_PAGE_SIZE,
) -> list[int]:
    """Return 0-based indices into `pending_prompt_tokens_list` to admit in this scheduler tick."""
    plan = plan_pending_admissions_v3(
        pending_prompt_tokens_list,
        free_unpinned_pages=free_unpinned_pages,
        evictable_cached_pages=evictable_cached_pages,
        active_decode_count=active_decode_count,
        max_batch_slots_available=max_batch_slots_available,
        prefix_cache=prefix_cache,
        max_hol_skips=max_hol_skips,
        first_waiter_skips=first_waiter_skips,
        page_size=page_size,
    )
    return plan.admitted_indices


class PrefixAwareAdmissionControllerV3:
    """Stateful per-scheduler helper tracking `first_waiter_skips` across ticks by waiter identity."""

    def __init__(
        self,
        *,
        max_hol_skips: int = 8,
        page_size: int = V3_PREFIX_PAGE_SIZE,
        rolling_window_pages: int = ROLLING_PREFILL_WINDOW_PAGES,
        min_decode_headroom_pages: int = DEFAULT_MIN_DECODE_HEADROOM_PAGES,
        total_pool_capacity: Optional[int] = None,
    ) -> None:
        if int(max_hol_skips) < 0:
            raise ValueError(f"max_hol_skips must be >= 0, got {max_hol_skips}")
        if int(page_size) <= 0:
            raise ValueError(f"page_size must be > 0, got {page_size}")
        if int(rolling_window_pages) < 0:
            raise ValueError(f"rolling_window_pages must be >= 0, got {rolling_window_pages}")
        if int(min_decode_headroom_pages) < 0:
            raise ValueError(
                f"min_decode_headroom_pages must be >= 0, got {min_decode_headroom_pages}"
            )
        if total_pool_capacity is not None and int(total_pool_capacity) <= 0:
            raise ValueError(f"total_pool_capacity must be > 0, got {total_pool_capacity}")
        self.max_hol_skips: int = int(max_hol_skips)
        self.page_size: int = int(page_size)
        self.rolling_window_pages: int = int(rolling_window_pages)
        self.min_decode_headroom_pages: int = int(min_decode_headroom_pages)
        self.total_pool_capacity: Optional[int] = (
            int(total_pool_capacity) if total_pool_capacity is not None else None
        )
        self._tracked_waiter_key: Optional[object] = None
        self._first_waiter_skips: int = 0

    @property
    def first_waiter_skips(self) -> int:
        return self._first_waiter_skips

    def select_from_requests(self, pending_requests: Sequence[Any], **kwargs: Any) -> list[int]:
        return self.plan_from_requests(pending_requests, **kwargs).admitted_indices

    def plan_from_requests(
        self,
        pending_requests: Sequence[Any],
        *,
        free_unpinned_pages: int,
        evictable_cached_pages: int,
        active_decode_count: int,
        max_batch_slots_available: int,
        prefix_cache: Optional[V3PagePrefixCache] = None,
        warm_only_threshold: Optional[int] = None,
        fast_cold_overflow_threshold: Optional[int] = None,
        max_fast_cold_overflow: int = DEFAULT_MAX_FAST_COLD_OVERFLOW,
        reserved_pages: int = 0,
        tiered_kv: Any = None,
        rolling_window_pages: Optional[int] = None,
        total_pool_capacity: Optional[int] = None,
        min_decode_headroom_pages: Optional[int] = None,
        inflight_prefill_full_pages: int = 0,
        inflight_prefill_count: int = 0,
    ) -> AdmissionBatchPlanV3:
        """Plan admission and reuse each candidate's cache inspection & precomputed page hashes."""

        tokens_list: list[Sequence[int]] = [
            getattr(r, "prompt_tokens", r) for r in pending_requests
        ]
        hashes_list: list[Optional[Sequence[bytes]]] = [
            getattr(r, "page_hashes", None) for r in pending_requests
        ]
        tracked_waiter_index = -1
        if self._tracked_waiter_key is not None:
            keys_to_check = pending_requests if warm_only_threshold is not None else pending_requests[:1]
            for idx, request in enumerate(keys_to_check):
                if getattr(request, "req_id", id(request)) == self._tracked_waiter_key:
                    tracked_waiter_index = idx
                    break

        eff_rolling = (
            self.rolling_window_pages if rolling_window_pages is None else int(rolling_window_pages)
        )
        eff_pool_cap = (
            self.total_pool_capacity if total_pool_capacity is None else int(total_pool_capacity)
        )
        eff_headroom = (
            self.min_decode_headroom_pages
            if min_decode_headroom_pages is None
            else int(min_decode_headroom_pages)
        )

        plan = plan_pending_admissions_v3(
            tokens_list,
            free_unpinned_pages=free_unpinned_pages,
            evictable_cached_pages=evictable_cached_pages,
            active_decode_count=active_decode_count,
            max_batch_slots_available=max_batch_slots_available,
            prefix_cache=prefix_cache,
            max_hol_skips=self.max_hol_skips,
            first_waiter_skips=self._first_waiter_skips if tracked_waiter_index >= 0 else 0,
            tracked_waiter_index=tracked_waiter_index,
            warm_only_threshold=warm_only_threshold,
            fast_cold_overflow_threshold=fast_cold_overflow_threshold,
            max_fast_cold_overflow=max_fast_cold_overflow,
            reserved_pages=reserved_pages,
            page_size=self.page_size,
            precomputed_hashes_list=hashes_list,
            tiered_kv=tiered_kv,
            rolling_window_pages=eff_rolling,
            total_pool_capacity=eff_pool_cap,
            min_decode_headroom_pages=eff_headroom,
            inflight_prefill_full_pages=inflight_prefill_full_pages,
            inflight_prefill_count=inflight_prefill_count,
        )

        if plan.blocked_head_index is None:
            self._tracked_waiter_key = None
            self._first_waiter_skips = 0
        else:
            rem_head_req = pending_requests[plan.blocked_head_index]
            self._tracked_waiter_key = getattr(rem_head_req, "req_id", id(rem_head_req))
            self._first_waiter_skips = plan.next_first_waiter_skips

        return plan


# ---------------------------------------------------------------------------
# 3. Sampling-Mode Batch Grouping
# ---------------------------------------------------------------------------
def _extract_sampling_params(item: Any) -> Tuple[float, float]:
    """Extract `(temperature, top_p)` from a request, `_ActiveDecode`, dict, or `(temp, top_p)` tuple."""
    if item is None:
        return 0.0, 1.0
    if isinstance(item, dict):
        temp = float(item.get("temperature", item.get("temp", 0.0)))
        top_p = float(item.get("top_p", 1.0))
        return temp, top_p
    if hasattr(item, "temperature"):
        temp = float(item.temperature)
        top_p = float(getattr(item, "top_p", 1.0))
        return temp, top_p
    req = getattr(item, "req", None)
    if req is not None and hasattr(req, "temperature"):
        temp = float(req.temperature)
        top_p = float(getattr(req, "top_p", 1.0))
        return temp, top_p
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return float(item[0]), float(item[1])
    raise TypeError(
        f"Cannot extract (temperature, top_p) from item of type {type(item).__name__!r}"
    )


def _pad_to_batch_bucket(count: int, buckets: Sequence[int] = V3_DECODE_BATCH_BUCKETS) -> int:
    if count <= 0:
        return 0
    for b in buckets:
        if b >= count:
            return int(b)
    return ((count + 7) // 8) * 8


def classify_sampling_mode_v3(
    temperatures: Sequence[float],
    top_ps: Sequence[float],
    *,
    greedy_temp_eps: float = V3_GREEDY_TEMP_EPS,
    full_vocab_top_p_min: float = V3_FULL_VOCAB_TOP_P_MIN,
) -> str:
    """Classify a batch's exact `stochastic_mode` (`'greedy'`, `'full_vocab'`, or `'top_p'`).

    Because `_sharded_softmax_and_gumbel_sample` branches on `is_greedy = (temps <= 1e-5)` per row,
    any greedy request (`temperature <= 1e-5`, even if its nominal `top_p == 0.95`) is bit-exact
    inside `'full_vocab'` without triggering `top_k(64) + all_gather(256) + argsort(256)`.
    """
    if len(temperatures) != len(top_ps):
        raise ValueError(
            f"temperatures length ({len(temperatures)}) != top_ps length ({len(top_ps)})"
        )
    has_stochastic = False
    for temp, tp in zip(temperatures, top_ps):
        if float(temp) > greedy_temp_eps:
            has_stochastic = True
            if float(tp) < full_vocab_top_p_min:
                return "top_p"
    return "full_vocab" if has_stochastic else "greedy"


@dataclass(frozen=True)
class SamplingGroupV3:
    """One homogeneous or compatible sampling sub-batch for `decode_step_dspark` / `decode_step_plain`."""

    stochastic_mode: str
    indices: Tuple[int, ...]
    items: Tuple[Any, ...]
    temperatures: Tuple[float, ...]
    top_ps: Tuple[float, ...]

    @property
    def uses_zero_sort_fast_path(self) -> bool:
        return self.stochastic_mode in ("greedy", "full_vocab")

    @property
    def requires_top_p_sort(self) -> bool:
        return self.stochastic_mode == "top_p"


@dataclass(frozen=True)
class SamplingBatchPartitionV3:
    """Partition plan across `'greedy'`, `'full_vocab'`, and `'top_p'` decode regimes."""

    groups: Tuple[SamplingGroupV3, ...]
    unified_stochastic_mode: str
    can_use_zero_sort_fast_path: bool
    can_use_full_vocab_fast_path: bool
    requires_top_p_sort: bool
    was_split: bool

    def __len__(self) -> int:
        return len(self.groups)

    def __iter__(self) -> Iterator[SamplingGroupV3]:
        return iter(self.groups)

    def __getitem__(self, idx: int) -> SamplingGroupV3:
        return self.groups[idx]


def partition_batch_by_sampling_regime_v3(
    items: Sequence[Any],
    *,
    split_min_total_batch: Optional[int] = None,
    batch_buckets: Sequence[int] = V3_DECODE_BATCH_BUCKETS,
) -> SamplingBatchPartitionV3:
    """Group or keep unified a decode batch across `'greedy'`, `'full_vocab'`, and `'top_p'`.

    Rules:
      1. **Zero-sort fast path (`greedy` / `full_vocab`)**:
         When `all(temp <= 1e-5 or top_p >= 1.0 - 1e-6)`, NO request needs nucleus sorting:
           - all `temp <= 1e-5` -> 1 unified `'greedy'` group;
           - mixed `greedy + (temp > 0, top_p >= 1.0)` or pure `top_p >= 1.0` -> 1 unified
             `'full_vocab'` group (`can_use_zero_sort_fast_path=True`, `was_split=False`).
      2. **Unified `greedy` + `top_p < 1.0` (`split_min_total_batch=None`)**:
         `_make_fused_dspark_step_fn(..., stochastic_mode="top_p")` evaluates `temps <= 1e-5`
         via exact full-vocab `greedy8` argmax, so `greedy` + `top_p < 1.0` stays in 1 unified
         `'top_p'` group with zero loss of fidelity and only 1 weight sweep!
      3. **Semantic preservation for stochastic `full_vocab` (`temp > 1e-5, top_p >= 1.0`)**:
         `'top_p'` restricts target candidates to top-64 per chip (256 total), which would zero out
         the tail beyond top-256 of a stochastic `full_vocab` row. Whenever a batch simultaneously
         contains BOTH a stochastic `full_vocab` row AND a stochastic `top_p < 1.0` row, ALWAYS
         split into `(fast_group ['full_vocab'], top_p_group ['top_p'])` so every request preserves
         its exact sampling distribution.
      4. **Explicit `split_min_total_batch` override**:
         On `greedy` + `top_p < 1.0` batches, when an explicit `split_min_total_batch >= 1` is
         passed and isolating `top_p` shrinks the compiled `top_p` batch bucket
         (`pad(n_top_p) < pad(n_total)`), splits into `(fast_group, top_p_group)`.
    """
    min_split: Optional[int] = None
    if split_min_total_batch is not None:
        min_split = int(split_min_total_batch)
        if min_split < 1:
            raise ValueError(f"split_min_total_batch must be >= 1, got {split_min_total_batch}")

    n_total = len(items)
    if n_total == 0:
        return SamplingBatchPartitionV3(
            groups=(),
            unified_stochastic_mode="greedy",
            can_use_zero_sort_fast_path=True,
            can_use_full_vocab_fast_path=True,
            requires_top_p_sort=False,
            was_split=False,
        )

    temps: list[float] = []
    tps: list[float] = []
    fast_indices: list[int] = []
    stoch_full_indices: list[int] = []
    top_p_indices: list[int] = []

    for idx, item in enumerate(items):
        t, tp = _extract_sampling_params(item)
        temps.append(t)
        tps.append(tp)
        if t <= V3_GREEDY_TEMP_EPS:
            fast_indices.append(idx)
        elif tp >= V3_FULL_VOCAB_TOP_P_MIN:
            fast_indices.append(idx)
            stoch_full_indices.append(idx)
        else:
            top_p_indices.append(idx)

    unified_mode = classify_sampling_mode_v3(temps, tps)
    zero_sort_ok = unified_mode in ("greedy", "full_vocab")

    # Always separate stochastic `full_vocab` from stochastic `top_p < 1.0` for exact support;
    # keep `greedy + top_p < 1.0` unified unless an explicit `split_min_total_batch` shrinks `b_top_p`.
    should_split = False
    if stoch_full_indices and top_p_indices:
        should_split = True
    elif min_split is not None and fast_indices and top_p_indices and n_total >= min_split:
        b_unified = _pad_to_batch_bucket(n_total, batch_buckets)
        b_top_p = _pad_to_batch_bucket(len(top_p_indices), batch_buckets)
        should_split = b_top_p < b_unified

    if not should_split:
        single_group = SamplingGroupV3(
            stochastic_mode=unified_mode,
            indices=tuple(range(n_total)),
            items=tuple(items),
            temperatures=tuple(temps),
            top_ps=tuple(tps),
        )
        return SamplingBatchPartitionV3(
            groups=(single_group,),
            unified_stochastic_mode=unified_mode,
            can_use_zero_sort_fast_path=zero_sort_ok,
            can_use_full_vocab_fast_path=zero_sort_ok,
            requires_top_p_sort=(not zero_sort_ok),
            was_split=False,
        )

    fast_temps = tuple(temps[i] for i in fast_indices)
    fast_tps = tuple(tps[i] for i in fast_indices)
    fast_mode = classify_sampling_mode_v3(fast_temps, fast_tps)
    fast_group = SamplingGroupV3(
        stochastic_mode=fast_mode,
        indices=tuple(fast_indices),
        items=tuple(items[i] for i in fast_indices),
        temperatures=fast_temps,
        top_ps=fast_tps,
    )
    top_p_group = SamplingGroupV3(
        stochastic_mode="top_p",
        indices=tuple(top_p_indices),
        items=tuple(items[i] for i in top_p_indices),
        temperatures=tuple(temps[i] for i in top_p_indices),
        top_ps=tuple(tps[i] for i in top_p_indices),
    )
    return SamplingBatchPartitionV3(
        groups=(fast_group, top_p_group),
        unified_stochastic_mode="top_p",
        can_use_zero_sort_fast_path=False,
        can_use_full_vocab_fast_path=False,
        requires_top_p_sort=True,
        was_split=True,
    )


__all__ = [
    "AdmissionBatchPlanV3",
    "DEFAULT_MAX_FAST_COLD_OVERFLOW",
    "DEFAULT_MIN_DECODE_HEADROOM_PAGES",
    "KVPagePoolExhausted",
    "PrefixAwareAdmissionControllerV3",
    "PrefixInspectionV3",
    "PrefixReplayPlanV3",
    "ROLLING_PREFILL_WINDOW_PAGES",
    "SamplingBatchPartitionV3",
    "SamplingGroupV3",
    "V3_APPROX_BOUNDARY_SNAPSHOT_BYTES",
    "V3_DECODE_BATCH_BUCKETS",
    "V3_FULL_VOCAB_TOP_P_MIN",
    "V3_GREEDY_TEMP_EPS",
    "V3_LONG_CONTEXT_PAGE_SIZE",
    "classify_sampling_mode_v3",
    "compute_rolling_prefill_reserved_pages",
    "decompose_engine_page_pool_v3",
    "engine_tracks_kv_pages_v3",
    "estimate_cold_prefill_tokens_v3",
    "estimate_required_new_pages_v3",
    "inspect_prefix_match_v3",
    "partition_batch_by_sampling_regime_v3",
    "plan_pending_admissions_v3",
    "plan_prefix_replay_and_snapshot_targets",
    "select_admissible_pending_indices_v3",
    "should_capture_boundary_snapshot_v3",
]
