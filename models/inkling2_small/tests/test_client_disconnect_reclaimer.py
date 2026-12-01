from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from threading import Event
from types import SimpleNamespace

import pytest

from models.inkling2_small.serving import client_disconnect_reclaimer as reclaimer
from models.inkling2_small.serving.prefix_cache import (
    BoundarySnapshot,
    V3PagePrefixCache,
    compute_page_hashes,
)

CancellationSalvageResult = reclaimer.CancellationSalvageResult
DisconnectSalvageCoordinatorV3 = reclaimer.DisconnectSalvageCoordinatorV3


@pytest.mark.parametrize("queue_type", [deque, list])
def test_remove_only_cancelled_pending_requests_in_fifo_order(queue_type):
    coordinator = DisconnectSalvageCoordinatorV3()
    first = SimpleNamespace(cancelled=Event())
    live = SimpleNamespace(cancelled=Event())
    second = SimpleNamespace(cancelled=Event())
    no_event = SimpleNamespace()
    first.cancelled.set()
    second.cancelled.set()
    queue = queue_type([first, live, second, no_event])

    assert coordinator.prune_cancelled_requests(queue) == [first, second]
    assert list(queue) == [live, no_event]
    assert coordinator.prune_cancelled_requests(queue) == []
    assert coordinator.stats()["cancelled_before_start"] == 2


def test_aborted_turn_warms_an_evictable_prefix_for_the_follow_up():
    coordinator = DisconnectSalvageCoordinatorV3()
    cache = V3PagePrefixCache()
    tokens = list(range(2051))
    snapshot = BoundarySnapshot(boundary_tokens=2048, swa_state=b"aligned-state")

    result = coordinator.salvage_aborted_session(
        "aborted", tokens, [11, 12, 13], prefix_cache=cache, aligned_snapshot=snapshot
    )

    assert result == CancellationSalvageResult("aborted", 2, 2048, (13,), (), True)
    assert cache.pinned_page_count == 0
    assert cache.evictable_page_count == 2
    follow_up = cache.match_prefix(tokens[:2048] + [3048])
    assert follow_up.matched_tokens == 2048
    assert follow_up.phys_pages == [11, 12]
    assert follow_up.snapshot is snapshot
    cache.release_pages(follow_up.page_hashes)
    assert cache.evict_pages(2) == [12, 11]
    assert coordinator.stats() == {
        "cancelled_before_start": 0,
        "aborted_sessions_processed": 1,
        "salvaged_pages_total": 2,
        "salvaged_tokens_total": 2048,
        "tail_pages_freed_immediately": 1,
    }


def test_dedup_returns_private_copy_and_releases_only_this_sessions_pins():
    coordinator = DisconnectSalvageCoordinatorV3(page_size=4)
    cache = V3PagePrefixCache(page_size=4)
    tokens = list(range(10))
    first, second = compute_page_hashes(tokens, page_size=4)
    cache.insert_or_pin_page(None, first, 20)  # Caller already owns this pin.
    cache.insert_or_pin_page(first, second, 21)  # Another session owns this pin.
    snapshot = BoundarySnapshot(boundary_tokens=8)

    result = coordinator.salvage_aborted_session(
        "dedup",
        tokens,
        [20, 31, 32, 33],
        prefix_cache=cache,
        already_cached_hashes=(first,),
        aligned_snapshot=snapshot,
    )

    assert result == CancellationSalvageResult("dedup", 1, 4, (31, 32, 33), (31,), True)
    assert cache.get_entry(first).refcount == 0
    assert cache.get_entry(second).refcount == 1
    assert cache.get_entry(second).phys_page == 21
    assert cache.get_entry(second).snapshot is snapshot
    assert coordinator.stats()["tail_pages_freed_immediately"] == 2
    cache.release_pages((second,))


def test_canonical_page_id_is_not_freed_when_insert_deduplicates_to_it():
    coordinator = DisconnectSalvageCoordinatorV3(page_size=4)
    cache = V3PagePrefixCache(page_size=4)
    tokens = [1, 2, 3, 4]
    (page_hash,) = compute_page_hashes(tokens, page_size=4)
    cache.insert_or_pin_page(None, page_hash, 10)
    result = coordinator.salvage_aborted_session("same", tokens, [10], prefix_cache=cache)
    assert result.freed_phys_pages == result.deduped_phys_pages == ()
    assert cache.get_entry(page_hash).refcount == 1


@pytest.mark.parametrize("use_cache", [False, True])
def test_no_salvage_returns_only_private_pages_and_drops_existing_pins(use_cache):
    coordinator = DisconnectSalvageCoordinatorV3(page_size=4, min_salvage_pages=3)
    cache = V3PagePrefixCache(page_size=4)
    tokens = list(range(10))
    first, _ = compute_page_hashes(tokens, page_size=4)
    if use_cache:
        cache.insert_or_pin_page(None, first, 20)

    result = coordinator.salvage_aborted_session(
        "short", tokens, [20, 21, 22],
        prefix_cache=cache if use_cache else None,
        already_cached_hashes=(first,),
    )
    assert result == CancellationSalvageResult("short", 0, 0, (21, 22), (), False)
    assert cache.cached_page_count == int(use_cache)
    assert cache.pinned_page_count == 0
    assert coordinator.stats()["tail_pages_freed_immediately"] == 2


def test_existing_prefix_only_releases_pins_and_frees_uncommitted_tail():
    coordinator = DisconnectSalvageCoordinatorV3(page_size=4)
    cache = V3PagePrefixCache(page_size=4)
    tokens = list(range(5))
    (first,) = compute_page_hashes(tokens, page_size=4)
    cache.insert_or_pin_page(None, first, 20)
    result = coordinator.salvage_aborted_session(
        "only-tail", tokens, [20, 21], prefix_cache=cache, already_cached_hashes=(first,)
    )
    assert result == CancellationSalvageResult("only-tail", 0, 0, (21,), (), False)
    assert cache.get_entry(first).refcount == 0


@pytest.mark.parametrize(
    ("token_count", "pages", "boundary", "expected_pages", "tail", "attached"),
    [
        (0, [11], 0, 0, (11,), False),
        (3, [11], 4, 0, (11,), False),
        (6, [11, 12], 6, 1, (12,), False),
        (8, [11], 8, 1, (), False),
        (8, [11], 4, 1, (), True),
        (9, [11, 12, 13], 4, 2, (13,), False),
        (9, [11, 12, 13], 8, 2, (13,), True),
    ],
)
def test_only_full_materialized_pages_carry_a_snapshot_at_the_final_boundary(
    token_count, pages, boundary, expected_pages, tail, attached
):
    coordinator = DisconnectSalvageCoordinatorV3(page_size=4)
    cache = V3PagePrefixCache(page_size=4)
    tokens = list(range(token_count))
    result = coordinator.salvage_aborted_session(
        "partial", tokens, pages, prefix_cache=cache,
        aligned_snapshot=BoundarySnapshot(boundary_tokens=boundary),
    )

    assert result == CancellationSalvageResult(
        "partial", expected_pages, 4 * expected_pages, tail, (), attached
    )
    assert cache.cached_page_count == expected_pages
    assert cache.pinned_page_count == 0
    assert cache.cached_snapshot_count == int(attached)
    for page_hash in compute_page_hashes(tokens[: 4 * max(expected_pages - 1, 0)], page_size=4):
        assert cache.get_entry(page_hash).snapshot is None


def test_snapshot_budget_rejection_does_not_claim_snapshot_was_attached():
    coordinator = DisconnectSalvageCoordinatorV3(page_size=4)
    cache = V3PagePrefixCache(page_size=4, max_snapshots=0)
    result = coordinator.salvage_aborted_session(
        "no-snapshot-room", list(range(4)), [11], prefix_cache=cache,
        aligned_snapshot=BoundarySnapshot(boundary_tokens=4),
    )
    assert result == CancellationSalvageResult("no-snapshot-room", 1, 4, (), (), False)
    assert cache.evict_pages(1) == [11]


def test_concurrent_aborts_of_the_same_prefix_do_not_leak_pins_or_stats():
    coordinator = DisconnectSalvageCoordinatorV3(page_size=4)
    cache = V3PagePrefixCache(page_size=4)

    def abort(i):
        return coordinator.salvage_aborted_session(
            str(i), [1, 2, 3, 4], [i, 1000 + i], prefix_cache=cache
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(abort, range(40)))
    (canonical,) = cache.evict_pages(40)
    duplicates = {p for result in results for p in result.deduped_phys_pages}
    freed = {p for result in results for p in result.freed_phys_pages}
    assert duplicates == set(range(40)) - {canonical}
    assert freed == duplicates | set(range(1000, 1040))
    assert coordinator.stats() == {
        "cancelled_before_start": 0,
        "aborted_sessions_processed": 40,
        "salvaged_pages_total": 40,
        "salvaged_tokens_total": 160,
        "tail_pages_freed_immediately": 40,
    }


def test_registration_failure_does_not_leave_successful_inserts_pinned():
    coordinator = DisconnectSalvageCoordinatorV3(page_size=4)
    cache = V3PagePrefixCache(page_size=4)
    with pytest.raises(ValueError, match="phys_page"):
        coordinator.salvage_aborted_session("invalid", list(range(8)), [11, -1], prefix_cache=cache)
    assert cache.pinned_page_count == 0
    assert cache.evict_pages(1) == [11]


def test_cython_translates_reclaimer_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(reclaimer.__file__).name
    shutil.copyfile(reclaimer.__file__, source)
    cythonize(
        [Extension("_client_disconnect_reclaimer_test", [str(source)])],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    generated = source.with_suffix(".c")
    with generated.open() as translated:
        assert f"Generated by Cython {cython.__version__}" in translated.readline()
