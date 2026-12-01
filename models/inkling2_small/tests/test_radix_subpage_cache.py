"""Tests for the cross-session sub-page radix cache (sibling-subagent COW forks)."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from models.inkling2_small.serving.prefix_cache import BoundarySnapshot
from models.inkling2_small.serving.radix_subpage_cache import (
    RadixSubPageNode,
    RadixSubPagePrefixTreeV3,
)
from models.inkling2_small.serving.session_parking import SubPageTailSnapshot

PAGE = 16  # small page size so tests stay cheap; production default is 1024


def _boundary_snapshot(boundary_tokens: int) -> BoundarySnapshot:
    arr = lambda shape, fill: np.full(shape, fill % 120, dtype=np.int8)  # noqa: E731
    return BoundarySnapshot(
        swa_state=tuple(arr((2, 2), boundary_tokens + i) for i in range(5)),
        conv_state=tuple(arr((3, 3), 7 + i) for i in range(4)),
        dspark_state=tuple(np.full((4, 4), 11 + i, dtype=np.float32) for i in range(7)),
        boundary_tokens=boundary_tokens,
    )


def _tail_snapshot(tail_start: int, tail_end: int) -> SubPageTailSnapshot:
    n = tail_end - tail_start
    assert n > 0
    return SubPageTailSnapshot(
        k_tail=np.full((n, 4), tail_start % 127, dtype=np.int8),
        v_tail=np.full((n, 4), (tail_start + 1) % 127, dtype=np.int8),
        k_sc_tail=np.full((n, 2), 3, dtype=np.int16),
        v_sc_tail=np.full((n, 2), 4, dtype=np.int16),
        tail_tokens=tuple(range(tail_start, tail_end)),
        total_tokens=tail_end,
        boundary_snapshot=_boundary_snapshot(tail_end),
    )


def _seq(n: int, seed: int = 7) -> list[int]:
    return [(i * 7919 + 13 + seed) % 100003 for i in range(n)]


def _make_tree(**kwargs) -> RadixSubPagePrefixTreeV3:
    kwargs.setdefault("page_size", PAGE)
    return RadixSubPagePrefixTreeV3(**kwargs)


def _find_node_at(tree: RadixSubPagePrefixTreeV3, depth: int):
    stack = [tree._root]
    while stack:
        node = stack.pop()
        if node.depth == depth:
            return node
        stack.extend(node.children.values())
    return None


def test_mid_edge_split_four_siblings():
    tree = _make_tree(page_size=1024)
    shared = _seq(14_850)
    # Insert the full 14,850-token shared prefix as one branch (page-misaligned tail).
    tree.insert_branch_point(
        shared,
        boundary_snapshot=_boundary_snapshot(14_850),
        tail_snapshot=_tail_snapshot(14_336, 14_850),  # 514-token tail of page 14 (14850 % 1024)
    )
    # Four siblings diverge at token 14,850.
    for i in range(4):
        fork = shared + [1000 + i, 2000 + i, 3000 + i]
        tree.insert_branch_point(fork, boundary_snapshot=_boundary_snapshot(14_853))
    node = _find_node_at(tree, 14_850)
    assert node is not None
    assert node.depth // 1024 == 14 and node.depth % 1024 == 514
    assert len(node.children) == 4
    assert sorted(child.edge_tokens[0] for child in node.children.values()) == [1000, 1001, 1002, 1003]


def test_match_falls_back_to_ancestor_when_split_node_has_no_snapshot():
    tree = _make_tree()
    shared = _seq(900)
    tree.insert_branch_point(shared[:896], boundary_snapshot=_boundary_snapshot(896))
    # Deeper branch without a snapshot at 900.
    tree.insert_branch_point(shared, boundary_snapshot=None)
    match = tree.match_longest_resumable(shared + [42])
    assert match.matched_tokens == 896
    assert match.boundary_snapshot is not None
    assert match.boundary_snapshot.boundary_tokens == 896


def test_match_prefers_deepest_resumable():
    tree = _make_tree()
    shared = _seq(900)
    tree.insert_branch_point(shared[:896], boundary_snapshot=_boundary_snapshot(896))
    tree.insert_branch_point(shared, boundary_snapshot=_boundary_snapshot(900), tail_snapshot=_tail_snapshot(896, 900))
    match = tree.match_longest_resumable(shared + [7])
    assert match.matched_tokens == 900
    assert match.tail_snapshot is not None
    assert match.tail_snapshot.total_tokens == 900


def test_match_always_leaves_at_least_one_suffix_token():
    tree = _make_tree()
    shared = _seq(100)
    tree.insert_branch_point(shared, boundary_snapshot=_boundary_snapshot(100), tail_snapshot=_tail_snapshot(96, 100))
    # prompt = shared + 1 token; limit is len-1, so the 100 node is resumable
    match = tree.match_longest_resumable(shared + [63])
    assert match.matched_tokens == 100
    assert match.matched_tokens < len(shared) + 1
    # exact-length prompt: the node at the very end is beyond the limit (limit = len-1)
    exact = tree.match_longest_resumable(shared)
    assert exact.matched_tokens <= len(shared) - 1


def test_match_page_aligned_still_leaves_one_suffix_token():
    tree = _make_tree()
    toks = _seq(256, seed=3)
    tree.insert_branch_point(toks, boundary_snapshot=_boundary_snapshot(256))
    match = tree.match_longest_resumable(toks + [5])
    assert match.matched_tokens == 256
    assert match.matched_tokens < len(toks) + 1


def test_longest_match_respects_limit_on_partial_prompt():
    tree = _make_tree()
    toks = _seq(200)
    tree.insert_branch_point(toks, boundary_snapshot=_boundary_snapshot(200))
    match = tree.match_longest_resumable(toks[:150])
    # Deepest resumable node within tokens[:149] walk; no node at 150, so it
    # falls back to nothing (no snapshot) — but must never exceed input-1.
    assert match.matched_tokens <= 149


def test_fork_cow_tail_snapshot_zero_copy_and_copy():
    tail = _tail_snapshot(14836, 14850)
    tree = _make_tree()
    forks = [tree.fork_cow_tail_snapshot(tail) for _ in range(4)]
    for f in forks:
        assert f.k_tail is tail.k_tail
        assert f.v_sc_tail is tail.v_sc_tail
        assert f.total_tokens == 14850
        assert f.tail_tokens == tail.tail_tokens
    copies = [tree.fork_cow_tail_snapshot(tail, copy_arrays=True) for _ in range(4)]
    for c in copies:
        assert c.k_tail is not tail.k_tail
        assert np.array_equal(c.k_tail, tail.k_tail)
        assert np.array_equal(c.v_sc_tail, tail.v_sc_tail)
    copies[0].k_tail[0, 0] = 127 - int(copies[0].k_tail[0, 0])
    assert int(copies[0].k_tail[0, 0]) != int(tail.k_tail[0, 0])


def test_fork_cow_isolation_across_siblings():
    tree = _make_tree()
    tail = _tail_snapshot(0, 10)
    a = tree.fork_cow_tail_snapshot(tail, copy_arrays=True)
    b = tree.fork_cow_tail_snapshot(tail, copy_arrays=True)
    a.k_tail[0, 0] = 1
    b.k_tail[0, 0] = 2
    assert int(a.k_tail[0, 0]) != int(b.k_tail[0, 0])
    assert int(tail.k_tail[0, 0]) not in (1, 2)


def test_laplace_smoothed_eviction_fresh_beats_stale():
    tree = _make_tree(max_nodes=3)
    stale = tree.insert_branch_point(_seq(64, seed=11), boundary_snapshot=_boundary_snapshot(64))
    fresh = tree.insert_branch_point(_seq(64, seed=17), boundary_snapshot=_boundary_snapshot(64))
    stale.hits = 1
    stale.last_access = time.time() - 10_000
    fresh.last_access = time.time()
    # third distinct branch forces an eviction
    tree.insert_branch_point(_seq(64, seed=23), boundary_snapshot=_boundary_snapshot(64))
    assert tree.match_longest_resumable(_seq(64, seed=17) + [1]).matched_tokens == 64
    assert tree.match_longest_resumable(_seq(64, seed=11) + [1]).matched_tokens == 0


def test_lock_refcount_protects_from_eviction():
    tree = _make_tree()
    toks = _seq(128)
    node = tree.insert_branch_point(toks, boundary_snapshot=_boundary_snapshot(128))
    tree.lock_node(node)
    tree.max_bytes = 0
    tree.max_nodes = 1
    tree._evict_to_budget()
    assert tree.match_longest_resumable(toks + [1]).matched_tokens == 128
    tree.unlock_node(node)
    tree._evict_to_budget()
    assert tree.match_longest_resumable(toks + [1]).matched_tokens == 0


def test_locked_context_manager():
    tree = _make_tree()
    toks = _seq(64)
    node = tree.insert_branch_point(toks, boundary_snapshot=_boundary_snapshot(64))
    with tree.locked(node):
        assert node.lock_refcount == 1
    assert node.lock_refcount == 0


def test_single_child_unsnapshotted_node_collapses_on_leaf_eviction():
    tree = _make_tree()
    shared = _seq(200)
    tree.insert_branch_point(shared, boundary_snapshot=_boundary_snapshot(200))
    # Branch at 120: split at 120 creates an unsnapshotted mid node at depth 120
    # with the rest of edge to 200 behind it.
    branch = shared[:120] + [7] * 30
    tree.insert_branch_point(branch, boundary_snapshot=_boundary_snapshot(150))
    mid = _find_node_at(tree, 120)
    assert mid is not None
    assert mid.boundary_snapshot is None
    nodes_before = tree.stats()["nodes"]
    # Collapse mid (120) into the 200-node happens when its 150 sibling leaf is evicted.
    # Lock the 200 node so it survives; the 150 leaf is the only eviction candidate.
    keep = _find_node_at(tree, 200)
    tree.lock_node(keep)
    tree.max_bytes = 0
    tree.max_nodes = 2
    tree._evict_to_budget()
    assert tree.stats()["nodes"] < nodes_before
    assert _find_node_at(tree, 200) is not None
    assert _find_node_at(tree, 150) is None
    tree.unlock_node(keep)
    assert _find_node_at(tree, 200) is None


def test_budget_pressure_keeps_internal_ancestors_of_pinned_descendants():
    tree = _make_tree(max_nodes=3)
    tokens = _seq(PAGE * 2)
    tree.insert_branch_point(tokens[:PAGE], boundary_snapshot=_boundary_snapshot(PAGE))
    pinned = tree.insert_branch_point(tokens, boundary_snapshot=_boundary_snapshot(PAGE * 2))
    tree.lock_node(pinned)

    tree.max_nodes = 1
    tree.insert_branch_point(_seq(PAGE, seed=40), boundary_snapshot=_boundary_snapshot(PAGE))
    assert tree.match_longest_resumable(tokens + [99]).matched_tokens == len(tokens)
    assert tree.stats()["nodes"] == 3
    assert tree.stats()["locked_nodes"] == 1
    assert tree.stats()["total_bytes"] == sum(node.nbytes for node in tree._iter_nodes())

    tree.unlock_node(pinned)
    assert tree.stats()["nodes"] == 1
    assert tree.stats()["total_bytes"] == tree._root.nbytes


def test_concurrent_insert_match_stress():
    tree = _make_tree()
    base = _seq(124)
    errors = []

    def worker(tid):
        try:
            for i in range(30):
                toks = base + [(tid * 131 + i) % 100003, i % 7, (i * 13) % 5, (i * 7) % 11]
                tree.insert_branch_point(toks, boundary_snapshot=_boundary_snapshot(len(toks)))
                m = tree.match_longest_resumable(toks + [1])
                assert m.matched_tokens >= 128
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert tree.stats()["nodes"] > 0


def test_insert_validates_tail_snapshot():
    tree = _make_tree()
    toks = _seq(100)  # 100 % 16 = 4
    with pytest.raises(ValueError):
        tree.insert_branch_point(toks, boundary_snapshot=_boundary_snapshot(100), tail_snapshot=_tail_snapshot(0, 99))


def test_page_aligned_insert_rejects_tail_snapshot():
    tree = _make_tree()
    toks = _seq(32)
    with pytest.raises(ValueError):
        tree.insert_branch_point(toks, boundary_snapshot=_boundary_snapshot(32), tail_snapshot=_tail_snapshot(16, 32))


def test_stats_keys():
    tree = _make_tree()
    stats = tree.stats()
    for key in ("nodes", "max_nodes", "total_bytes", "max_bytes", "hits", "evictions", "splits", "locked_nodes"):
        assert key in stats


def test_insert_returns_node_and_records_page_hashes():
    tree = _make_tree()
    toks = _seq(100)
    node = tree.insert_branch_point(toks, boundary_snapshot=_boundary_snapshot(100), tail_snapshot=_tail_snapshot(96, 100))
    assert isinstance(node, RadixSubPageNode)
    assert node.depth == 100
    assert len(node.page_hashes) == 100 // PAGE
    assert len(set(node.page_hashes)) == len(node.page_hashes)


def test_bytes_accounting_exact_across_insert_overwrite_and_evict():
    tree = _make_tree()
    toks_a = _seq(100, seed=1)
    toks_b = _seq(100, seed=2)
    tail_a = _tail_snapshot(96, 100)
    node_a = tree.insert_branch_point(
        toks_a, boundary_snapshot=tail_a.boundary_snapshot, tail_snapshot=tail_a
    )
    # Boundary snapshot bytes must be counted once (not 688 + 600 + 504 = 1792).
    assert node_a.nbytes == 96 + 4 * len(toks_a) + 32 * (len(toks_a) // PAGE) + tail_a.nbytes
    expected_sum = sum(n.nbytes for n in tree._iter_nodes())
    assert tree.stats()["total_bytes"] == expected_sum

    # Overwrite same branch point with updated snapshot; total_bytes stays exact.
    distinct = _boundary_snapshot(100)
    tail = _tail_snapshot(96, 100)
    updated = tree.insert_branch_point(toks_a, boundary_snapshot=distinct, tail_snapshot=tail)
    assert updated.nbytes == 96 + 4 * len(toks_a) + 32 * (len(toks_a) // PAGE) + distinct.nbytes + tail.nbytes
    assert tree.stats()["total_bytes"] == sum(n.nbytes for n in tree._iter_nodes())

    # Insert second branch and evict everything down to root via max_bytes=0.
    tree.insert_branch_point(
        toks_b, boundary_snapshot=_boundary_snapshot(100), tail_snapshot=_tail_snapshot(96, 100)
    )
    assert tree.stats()["total_bytes"] == sum(n.nbytes for n in tree._iter_nodes())
    tree.max_bytes = 0
    tree._evict_to_budget()
    assert tree.stats()["nodes"] == 1
    assert tree.stats()["total_bytes"] == tree._root.nbytes

