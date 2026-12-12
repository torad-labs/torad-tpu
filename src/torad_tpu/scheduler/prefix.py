# cython: annotation_typing=False
"""Select shared-prefix leaders and snapshot hints without mutating queues."""

from __future__ import annotations

from typing import Any, Callable, Iterable, Optional, Sequence
from torad_tpu.engine.interface import Engine
from torad_tpu.scheduler.prefill import is_heavy_prefill_job
from torad_tpu.kernels.attention.dispatch import BLOCKSPEC_PAGE_SIZE
from torad_tpu.scheduler.requests import _PendingRequest, _PrefillJob


def shared_full_pages_between(
    tokens_a: Sequence[int],
    hashes_a: Sequence[bytes],
    tokens_b: Sequence[int],
    hashes_b: Sequence[bytes],
    *,
    max_pages_a: int,
) -> int:
    """Count contiguous shared full pages between two prompts (O(pages) via precomputed hashes)."""
    ps = BLOCKSPEC_PAGE_SIZE
    max_p = min(max_pages_a, len(tokens_b) // ps)
    if max_p <= 0:
        return 0
    if len(hashes_a) >= max_p and len(hashes_b) >= max_p:
        if hashes_a[0] != hashes_b[0]:
            return 0
        matched = 1
        while matched < max_p and hashes_a[matched] == hashes_b[matched]:
            matched += 1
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
    ps = BLOCKSPEC_PAGE_SIZE
    own_full_pages = len(prompt_tokens) // ps
    if own_full_pages < 2 or not peers:
        return None
    best_pages = 0
    checked = 0
    for peer in peers:
        pt = peer.prompt_tokens
        if pt is prompt_tokens:
            continue
        checked += 1
        if min(own_full_pages - 1, len(pt) // ps) <= best_pages:
            if checked >= max_peers:
                break
            continue
        matched = shared_full_pages_between(
            prompt_tokens,
            own_hashes,
            pt,
            peer.page_hashes,
            max_pages_a=own_full_pages - 1,
        )
        if matched > best_pages:
            best_pages = matched
        if checked >= max_peers:
            break
    return best_pages if best_pages >= 1 else None


def select_prefix_leaders(
    engine: Engine,
    prefilling: Iterable[_PrefillJob],
    admitted_idx: list[int],
    pending_list: Sequence[_PendingRequest],
    cold_by_idx: dict[int, int],
    warm_thresh: int,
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
    is_pending_fn = getattr(engine, "snapshot_pending", None)
    min_shared_uncached_pages = 2
    sf_min_cold = min_shared_uncached_pages * ps

    # Active prefilling jobs with >2 uncached pages that have not yet reached their end.
    active_leaders: list[tuple[Sequence[int], Sequence[bytes], int, Any]] = []
    for job in prefilling:
        if not is_heavy_prefill_job(engine, job, sf_min_cold):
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
        if cold_n <= sf_min_cold or len(req.prompt_tokens) < sf_min_cold:
            kept.append(idx)
            continue
        cached_pages_est = max(0, (len(req.prompt_tokens) - cold_n) // ps)
        own_max_p = max(0, (len(req.prompt_tokens) - 1) // ps)
        is_follower = False

        # Hold if any uncached shared prefix page (>= 2 pages) already has an in-flight async snapshot D2H
        if callable(is_pending_fn) and len(req.page_hashes) >= cached_pages_est + min_shared_uncached_pages:
            check_limit = min(len(req.page_hashes), own_max_p)
            for p_i in range(cached_pages_est + min_shared_uncached_pages - 1, check_limit):
                if is_pending_fn(req.page_hashes[p_i]):
                    is_follower = True
                    break

        # Check already-prefilling heavy leaders first.
        if not is_follower:
            for l_toks, l_hashes, l_pos, l_sess in active_leaders:
                l_max_p = max(0, (len(l_toks) - 1) // ps)
                shared_p = shared_full_pages_between(
                    req.prompt_tokens,
                    req.page_hashes,
                    l_toks,
                    l_hashes,
                    max_pages_a=min(own_max_p, l_max_p),
                )
                if shared_p >= cached_pages_est + min_shared_uncached_pages:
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
                shared_p = shared_full_pages_between(
                    req.prompt_tokens,
                    req.page_hashes,
                    l_toks,
                    l_hashes,
                    max_pages_a=min(own_max_p, l_max_p),
                )
                if shared_p >= cached_pages_est + min_shared_uncached_pages:
                    is_follower = True
                    break

        if is_follower:
            held += 1
        else:
            kept.append(idx)
            batch_leaders.append((req.prompt_tokens, req.page_hashes, own_max_p))

    return kept, held
