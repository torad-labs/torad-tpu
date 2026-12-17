# cython: annotation_typing=False
"""Select shared-prefix leaders and snapshot hints without mutating queues."""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence
from torad_tpu.engine.interface import Engine
from torad_tpu.scheduler.prefill import is_heavy_prefill_job
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.scheduler.requests import _PendingRequest, _PrefillJob


MIN_SHARED_PAGES = 2
MIN_SHARED_TOKENS = MIN_SHARED_PAGES * BLOCKSPEC_PAGE_SIZE


def _reusable_pages(tokens: Sequence[int]) -> int:
    """Leave one suffix token for the first logits, not a whole page."""
    return max(0, (len(tokens) - 1) // BLOCKSPEC_PAGE_SIZE)


def shared_full_pages_between(
    tokens_a: Sequence[int],
    hashes_a: Sequence[bytes],
    tokens_b: Sequence[int],
    hashes_b: Sequence[bytes],
    *,
    max_pages_a: int,
) -> int:
    """Find the last shared page in logarithmic time with chained page digests."""
    ps = BLOCKSPEC_PAGE_SIZE
    max_p = min(max_pages_a, len(tokens_b) // ps)
    if max_p <= 0:
        return 0
    if len(hashes_a) >= max_p and len(hashes_b) >= max_p:
        if hashes_a[0] != hashes_b[0]:
            return 0
        # Each page digest includes its parent, so equality covers every earlier page.
        if max_p == 1 or hashes_a[max_p - 1] == hashes_b[max_p - 1]:
            return max_p
        matched, different = 1, max_p
        while different - matched > 1:
            mid = (matched + different) // 2
            if hashes_a[mid - 1] == hashes_b[mid - 1]:
                matched = mid
            else:
                different = mid
        return matched
    if tokens_a[:ps] != tokens_b[:ps]:
        return 0
    matched = 1
    while matched < max_p:
        lo = matched * ps
        hi = lo + ps
        if tokens_a[lo:hi] != tokens_b[lo:hi]:
            break
        matched += 1
    return matched


def find_peer_shared_prefix_page(
    prompt_tokens: Sequence[int],
    peers: Sequence[_PendingRequest],
    *,
    own_hashes: Sequence[bytes] = (),
    max_peers: int = 16,
) -> Optional[int]:
    """Find the deepest full-page shared prefix between `prompt_tokens` and waiting peers.

    On a cold restart or subagent burst, hinting this single branch-point page on the
    first admitted heavy session ensures subsequent queued sessions hit the cached boundary
    snapshot in O(1) instead of replaying the shared system/repo prefix.
    """
    own_pages = _reusable_pages(prompt_tokens)
    if own_pages < MIN_SHARED_PAGES:
        return None
    best_pages = 0
    for peer in peers[:max_peers]:
        limit = min(own_pages, _reusable_pages(peer.prompt_tokens))
        if limit <= best_pages:
            continue
        matched = shared_full_pages_between(
            prompt_tokens, own_hashes, peer.prompt_tokens, peer.page_hashes, max_pages_a=limit,
        )
        best_pages = max(best_pages, matched)
        if best_pages == own_pages:
            break
    return best_pages or None


def select_prefix_leaders(
    engine: Engine,
    prefilling: Iterable[_PrefillJob],
    admitted_idx: list[int],
    pending_list: Sequence[_PendingRequest],
    cold_by_idx: dict[int, int],
    *,
    dedup_within_batch: bool = True,
) -> tuple[list[int], int]:
    """Hold heavy followers whose uncached prefix (`>= 2` pages) is already being prefilled by a leader.

    Prevents 5 simultaneous subagents sharing a cold 74K system prompt from running redundant
    parallel cold prefills, while unrelated cold requests still use all heavy lanes freely.
    """
    ps = BLOCKSPEC_PAGE_SIZE
    sessions_map = getattr(engine, "sessions", {})
    pc = getattr(engine, "prefix_cache", None)
    # Only the scheduler submits copies; the worker can only finish them during selection.
    is_pending_fn = getattr(engine, "snapshot_pending", None) if getattr(engine, "has_pending_snapshots", True) else None

    # Active prefilling jobs with >2 uncached pages that have not yet reached their end.
    active_leaders: list[tuple[Sequence[int], Sequence[bytes], int, Any]] = []
    for job in prefilling:
        if not is_heavy_prefill_job(engine, job, MIN_SHARED_TOKENS):
            continue
        sess = sessions_map.get(job.session_id)
        cur_pos = int(getattr(sess, "prefill_pos", 0) or 0) if sess is not None else 0
        active_leaders.append((job.req.prompt_tokens, job.req.page_hashes, cur_pos, sess))

    kept: list[int] = []
    held = 0
    batch_leaders: list[tuple[Sequence[int], Sequence[bytes], int]] = []
    for idx in admitted_idx:
        req = pending_list[idx]
        cold_n = cold_by_idx.get(idx, len(req.prompt_tokens))
        if cold_n <= MIN_SHARED_TOKENS or len(req.prompt_tokens) < MIN_SHARED_TOKENS:
            kept.append(idx)
            continue
        cached_pages_est = max(0, (len(req.prompt_tokens) - cold_n) // ps)
        own_max_p = _reusable_pages(req.prompt_tokens)
        is_follower = False

        # Hold if any uncached shared prefix page (>= 2 pages) already has an in-flight async snapshot D2H
        if callable(is_pending_fn) and len(req.page_hashes) >= cached_pages_est + MIN_SHARED_PAGES:
            check_limit = min(len(req.page_hashes), own_max_p)
            for p_i in range(cached_pages_est + MIN_SHARED_PAGES - 1, check_limit):
                if is_pending_fn(req.page_hashes[p_i]):
                    is_follower = True
                    break

        # Check already-prefilling heavy leaders first.
        if not is_follower:
            for l_toks, l_hashes, l_pos, l_sess in active_leaders:
                l_max_p = _reusable_pages(l_toks)
                shared_p = shared_full_pages_between(
                    req.prompt_tokens,
                    req.page_hashes,
                    l_toks,
                    l_hashes,
                    max_pages_a=min(own_max_p, l_max_p),
                )
                if shared_p >= cached_pages_est + MIN_SHARED_PAGES:
                    shared_hash = (
                        req.page_hashes[shared_p - 1]
                        if len(req.page_hashes) >= shared_p
                        else (l_hashes[shared_p - 1] if len(l_hashes) >= shared_p else None)
                    )
                    snap_pending = bool(
                        callable(is_pending_fn)
                        and shared_hash is not None
                        and is_pending_fn(shared_hash)
                    )
                    if l_pos < shared_p * ps or snap_pending or pc is None:
                        cur_snaps = getattr(l_sess, "snapshot_target_pages", None) if l_sess is not None else None
                        if l_sess is None or snap_pending or pc is None or (
                            isinstance(cur_snaps, frozenset) and shared_p in cur_snaps
                        ):
                            if isinstance(cur_snaps, frozenset) and shared_p not in cur_snaps and l_pos < shared_p * ps:
                                l_sess.snapshot_target_pages = cur_snaps | frozenset((shared_p,))
                            is_follower = True
                            break
                        if isinstance(cur_snaps, frozenset) and l_pos < shared_p * ps:
                            l_sess.snapshot_target_pages = cur_snaps | frozenset((shared_p,))
                            is_follower = True
                            break

        # Also deduplicate two peers sharing an uncached prefix admitted in the SAME tick.
        if dedup_within_batch and not is_follower:
            for l_toks, l_hashes, l_max_p in batch_leaders:
                # Same-batch deduplication only needs the threshold, not a snapshot target.
                threshold = cached_pages_est + MIN_SHARED_PAGES
                limit = min(own_max_p, l_max_p)
                if limit < threshold:
                    continue
                if shared_full_pages_between(
                    req.prompt_tokens, req.page_hashes, l_toks, l_hashes, max_pages_a=threshold,
                ) == threshold:
                    is_follower = True
                    break

        if is_follower:
            held += 1
        else:
            kept.append(idx)
            batch_leaders.append((req.prompt_tokens, req.page_hashes, own_max_p))

    return kept, held
