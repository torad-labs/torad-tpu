"""Radix (compressed trie) sub-page prefix cache with COW tail forking.

`TurnAwarePrefixCacheV3` matches full `1024`-token pages, parked turns and pinned
prefixes.  This module closes the remaining gap they leave: sibling subagents that
fork from a shared unpinned prefix branching mid-page (e.g. 14,850 tokens of shared
context, leaving a 514-token partial page before each sibling's brief) re-prefill
that partial page today.  The fix is an SGLang RadixAttention-style compressed
radix tree over raw token ids, where any node may carry the recurrent boundary
state at its exact depth — token granularity, no page alignment required.

Design notes:

  * **Compressed edges**: each non-root node carries the edge tokens from its
    parent.  Inserting a sequence that shares a proper prefix of an edge splits
    that edge in O(split) — the children rehang off a new mid node.
  * **Resumable nodes** carry `boundary_snapshot` (compacted via
    `compress_boundary_snapshot` when large) and, when `total_tokens % page_size`
    is non-zero, a `tail_snapshot` describing the partial trailing page.
  * **`match_longest_resumable`** walks at most `len(token_ids) - 1` tokens of the
    prompt (always leaving >= 1 suffix token for the forward pass) and returns the
    deepest resumable node on that path, incrementing `hits`/`last_access` along it.
  * **COW fork**: `fork_cow_tail_snapshot` hands out sibling tail snapshots that
    share the same immutable host arrays (zero copy) or private copies
    (`copy_arrays=True`).  Materializing a private HBM tail page is a host-to-device
    copy; the shared host arrays are never mutated in place.
  * **Eviction** is leaf-first with Laplace-smoothed MARCONI utility
    ``(hits + 1.0) * total_tokens / (nbytes * (age_s + 1.0))``, skipping
    `lock_refcount > 0` nodes; un-snapshotted single-child internal nodes collapse
    upward after a leaf is evicted.

Threading: all public methods take an internal `RLock`.
"""

from __future__ import annotations

import copy
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Iterator, Optional, Sequence

from models.inkling2_small.serving.compact_snapshot_and_autopin import (
    CompactBoundarySnapshotV3,
    compress_boundary_snapshot,
    decompress_boundary_snapshot,
)
from models.inkling2_small.serving.prefix_cache import (
    BoundarySnapshot,
    V3_PREFIX_PAGE_SIZE,
    compute_page_hashes,
)
from models.inkling2_small.serving.session_parking import SubPageTailSnapshot

DEFAULT_MAX_NODES: int = 1024
DEFAULT_MAX_BYTES: int = 4 * 1024**3

_SNAPSHOT_BYTES_OVERHEAD = 96
_EDGE_TOKEN_BYTES = 4
_PAGE_HASH_BYTES = 32


def _snapshot_bytes(snap: Any) -> int:
    return int(getattr(snap, "nbytes", 0) or 0) if snap is not None else 0


@dataclass
class RadixSubPageNode:
    """One node of the radix tree (the root has `edge_tokens == ()` and depth 0)."""

    edge_tokens: tuple[int, ...]
    depth: int  # total tokens from the root to this node
    parent: Optional["RadixSubPageNode"] = field(default=None, repr=False)
    children: dict[int, "RadixSubPageNode"] = field(default_factory=dict, repr=False)
    page_hashes: tuple[bytes, ...] = ()
    boundary_snapshot: BoundarySnapshot | CompactBoundarySnapshotV3 | None = None
    tail_snapshot: Optional[SubPageTailSnapshot] = None
    lock_refcount: int = 0
    hits: int = 0
    last_access: float = 0.0
    created_at: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.depth

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def nbytes(self) -> int:
        bs_bytes = _snapshot_bytes(self.boundary_snapshot)
        if self.tail_snapshot is not None:
            tail_bytes = self.tail_snapshot.tail_only_nbytes
            if self.tail_snapshot.boundary_snapshot is not self.boundary_snapshot:
                bs_bytes += _snapshot_bytes(self.tail_snapshot.boundary_snapshot)
        else:
            tail_bytes = 0
        return (
            _SNAPSHOT_BYTES_OVERHEAD
            + _EDGE_TOKEN_BYTES * len(self.edge_tokens)
            + _PAGE_HASH_BYTES * len(self.page_hashes)
            + bs_bytes
            + tail_bytes
        )


@dataclass
class RadixSubPageMatch:
    """Result of `RadixSubPagePrefixTreeV3.match_longest_resumable`."""

    matched_tokens: int
    matched_pages: int
    page_hashes: list[bytes]
    boundary_snapshot: Optional[BoundarySnapshot]
    tail_snapshot: Optional[SubPageTailSnapshot]
    node: Optional[RadixSubPageNode]


class RadixSubPagePrefixTreeV3:
    """Thread-safe compressed radix tree over token sequences with resumable snapshots."""

    def __init__(
        self,
        *,
        page_size: int = V3_PREFIX_PAGE_SIZE,
        max_nodes: int = DEFAULT_MAX_NODES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        compact_min_bytes: int = 65_536,
        clock=time.time,
    ) -> None:
        if int(page_size) <= 0:
            raise ValueError(f"page_size must be > 0, got {page_size}")
        if int(max_nodes) < 1:
            raise ValueError(f"max_nodes must be >= 1, got {max_nodes}")
        if int(max_bytes) < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
        self.page_size = int(page_size)
        self.max_nodes = int(max_nodes)
        self.max_bytes = int(max_bytes)
        self.compact_min_bytes = max(0, int(compact_min_bytes))
        self._clock = clock
        self._lock = threading.RLock()

        now = float(self._clock())
        self._root = RadixSubPageNode(edge_tokens=(), depth=0, created_at=now, last_access=now)
        self._node_count = 1
        self._bytes = self._root.nbytes
        self._hits = 0
        self._evictions = 0
        self._splits = 0

    # ------------------------------------------------------------------ #
    # snapshots
    # ------------------------------------------------------------------ #
    def _compact_boundary(self, snap):
        if snap is None or isinstance(snap, CompactBoundarySnapshotV3):
            return snap
        raw = int(getattr(snap, "nbytes", 0) or 0)
        if raw < self.compact_min_bytes:
            return snap
        try:
            comp = compress_boundary_snapshot(snap)
        except (ValueError, TypeError, IndexError):
            return snap
        if comp.nbytes > 0 and comp.nbytes < raw:
            return comp
        return snap

    @staticmethod
    def _materialize(snap) -> Optional[BoundarySnapshot]:
        if snap is None:
            return None
        if isinstance(snap, BoundarySnapshot):
            return snap
        return decompress_boundary_snapshot(snap)

    # ------------------------------------------------------------------ #
    # insert
    # ------------------------------------------------------------------ #
    def insert_branch_point(
        self,
        token_ids: Sequence[int],
        *,
        boundary_snapshot: BoundarySnapshot | CompactBoundarySnapshotV3 | None,
        tail_snapshot: SubPageTailSnapshot | None = None,
    ) -> RadixSubPageNode:
        """Insert the branch point at the end of `token_ids`, splitting edges as needed."""
        tokens = tuple(int(t) for t in token_ids)
        total = len(tokens)
        if tail_snapshot is not None:
            if tail_snapshot.total_tokens != total:
                raise ValueError(
                    f"tail_snapshot.total_tokens ({tail_snapshot.total_tokens}) != len(token_ids) ({total})"
                )
            expected_tail = total % self.page_size
            if expected_tail == 0:
                raise ValueError("tail_snapshot must be None for a page-aligned total")
            if tail_snapshot.tail_len != expected_tail:
                raise ValueError(
                    f"tail_snapshot covers {tail_snapshot.tail_len} tokens, expected {expected_tail}"
                )

        boundary = self._compact_boundary(boundary_snapshot)
        if tail_snapshot is not None:
            original = tail_snapshot.boundary_snapshot
            compact = boundary if original is boundary_snapshot else self._compact_boundary(original)
            if compact is not original:
                tail_snapshot = replace(tail_snapshot, boundary_snapshot=compact)

        with self._lock:
            node = self._root
            consumed = 0
            while consumed < total:
                first = tokens[consumed]
                child = node.children.get(first)
                if child is None:
                    child = self._make_node(tokens[consumed:], node)
                    node.children[first] = child
                    self._node_count += 1
                    self._bytes += child.nbytes
                    consumed = total
                    node = child
                    break
                edge = child.edge_tokens
                match_len = 0
                max_m = min(len(edge), total - consumed)
                while match_len < max_m and edge[match_len] == tokens[consumed + match_len]:
                    match_len += 1
                if match_len == len(edge):
                    consumed += match_len
                    node = child
                    continue
                # split the child edge at `match_len`
                mid = self._make_node(edge[:match_len], node)
                old_child_nbytes = child.nbytes
                child.edge_tokens = edge[match_len:]
                child.parent = mid
                mid.children[child.edge_tokens[0]] = child
                mid.page_hashes = tuple(
                    compute_page_hashes(tokens[: consumed + match_len], page_size=self.page_size)
                )
                node.children[first] = mid
                self._node_count += 1
                self._splits += 1
                self._bytes += mid.nbytes + (child.nbytes - old_child_nbytes)
                consumed += match_len
                node = mid
            old_node_nbytes = node.nbytes
            node.depth = total
            node.page_hashes = (
                tuple(compute_page_hashes(tokens, page_size=self.page_size))
                if total >= self.page_size
                else ()
            )
            node.boundary_snapshot = boundary
            node.tail_snapshot = tail_snapshot
            node.last_access = float(self._clock())
            self._bytes += node.nbytes - old_node_nbytes
            self._evict_to_budget()
            return node

    def _make_node(self, edge: Sequence[int], parent: RadixSubPageNode) -> RadixSubPageNode:
        now = float(self._clock())
        return RadixSubPageNode(
            edge_tokens=tuple(edge),
            depth=parent.depth + len(edge),
            parent=parent,
            created_at=now,
            last_access=now,
        )

    # ------------------------------------------------------------------ #
    # match
    # ------------------------------------------------------------------ #
    def match_longest_resumable(self, token_ids: Sequence[int]) -> RadixSubPageMatch:
        tokens = list(token_ids)
        limit = len(tokens) - 1  # always leave >= 1 suffix token for the forward pass
        now = float(self._clock())
        with self._lock:
            best: Optional[RadixSubPageNode] = None
            visited: list[RadixSubPageNode] = []
            node = self._root
            consumed = 0
            while consumed < limit:
                first = tokens[consumed]
                child = node.children.get(first)
                if child is None:
                    break
                edge = child.edge_tokens
                remaining = limit - consumed
                m = 0
                max_m = min(len(edge), remaining)
                while m < max_m and edge[m] == tokens[consumed + m]:
                    m += 1
                if m == 0:
                    break
                visited.append(child)
                if m == len(edge):
                    consumed += m
                    node = child
                    if self._is_resumable(child):
                        best = child
                    continue
                # In-edge position: an interior point of a compressed edge is not a node,
                # so it carries no snapshot — matching stops here.
                break
            for n in visited:
                n.hits += 1
                n.last_access = now
            self._hits += len(visited)
            if best is None:
                return RadixSubPageMatch(0, 0, [], None, None, None)
            # Keep one coherent set of immutable payload references across replacement/eviction.
            depth, hashes = best.depth, best.page_hashes
            boundary, tail = best.boundary_snapshot, best.tail_snapshot

        bs = self._materialize(boundary)
        if tail is not None and not isinstance(tail.boundary_snapshot, BoundarySnapshot):
            tail = (replace(tail, boundary_snapshot=bs) if tail.boundary_snapshot is boundary
                    else tail.decompressed())
        return RadixSubPageMatch(depth, depth // self.page_size, list(hashes), bs, tail, best)

    def _is_resumable(self, node: RadixSubPageNode) -> bool:
        if node.boundary_snapshot is None:
            return False
        rem = node.depth % self.page_size
        if rem:
            if node.tail_snapshot is None:
                return False
            if node.tail_snapshot.tail_len != rem:
                return False
        return True

    # ------------------------------------------------------------------ #
    # COW fork
    # ------------------------------------------------------------------ #
    def fork_cow_tail_snapshot(
        self, tail_snapshot: SubPageTailSnapshot, *, copy_arrays: bool = False
    ) -> SubPageTailSnapshot:
        """Fork a tail snapshot for one sibling subagent.

        `copy_arrays=False` (default): the fork shares the immutable host-RAM arrays
        with every other sibling (zero copy); each sibling materializes its own HBM
        tail page via a device copy. `copy_arrays=True`: deep-copies the arrays so the
        sibling owns private host memory too.
        """
        if copy_arrays:
            return copy.deepcopy(tail_snapshot)
        return SubPageTailSnapshot(
            k_tail=tail_snapshot.k_tail,
            v_tail=tail_snapshot.v_tail,
            k_sc_tail=tail_snapshot.k_sc_tail,
            v_sc_tail=tail_snapshot.v_sc_tail,
            tail_tokens=tail_snapshot.tail_tokens,
            total_tokens=tail_snapshot.total_tokens,
            boundary_snapshot=tail_snapshot.boundary_snapshot,
            dspark_k_tail=tail_snapshot.dspark_k_tail,
            dspark_v_tail=tail_snapshot.dspark_v_tail,
            dspark_k_sc_tail=tail_snapshot.dspark_k_sc_tail,
            dspark_v_sc_tail=tail_snapshot.dspark_v_sc_tail,
            v_means_rot=tail_snapshot.v_means_rot,
        )

    # ------------------------------------------------------------------ #
    # locking
    # ------------------------------------------------------------------ #
    def lock_node(self, node: RadixSubPageNode) -> RadixSubPageNode:
        with self._lock:
            node.lock_refcount += 1
        return node

    def unlock_node(self, node: RadixSubPageNode) -> RadixSubPageNode:
        with self._lock:
            if node.lock_refcount > 0:
                node.lock_refcount -= 1
                if node.lock_refcount == 0 and (self._node_count > self.max_nodes or self._bytes > self.max_bytes):
                    self._evict_to_budget()
        return node

    @contextmanager
    def locked(self, node: RadixSubPageNode) -> Iterator[RadixSubPageNode]:
        self.lock_node(node)
        try:
            yield node
        finally:
            self.unlock_node(node)

    # ------------------------------------------------------------------ #
    # eviction
    # ------------------------------------------------------------------ #
    def _node_utility(self, node: RadixSubPageNode, now: float) -> float:
        age = max(0.0, now - node.last_access)
        return (float(node.hits) + 1.0) * float(node.depth) / (max(1, node.nbytes) * (age + 1.0))

    def _detach(self, node: RadixSubPageNode) -> None:
        parent = node.parent
        assert parent is not None
        del parent.children[node.edge_tokens[0]]
        self._node_count -= 1
        self._bytes -= node.nbytes
        node.parent = None

    def _collapse_single_child_up(self, node: RadixSubPageNode) -> None:
        """Merge un-snapshotted single-child nodes with their only child, walking up."""
        cur = node
        while self._can_collapse(cur):
            (child,) = cur.children.values()
            parent = cur.parent
            old_child_bytes = child.nbytes
            child.edge_tokens = cur.edge_tokens + child.edge_tokens
            child.parent = parent
            assert parent is not None
            parent.children[cur.edge_tokens[0]] = child
            self._bytes -= cur.nbytes + old_child_bytes - child.nbytes
            self._node_count -= 1
            cur = parent

    def _can_collapse(self, node: RadixSubPageNode) -> bool:
        return (
            node is not self._root
            and node.parent is not None
            and node.boundary_snapshot is None
            and node.tail_snapshot is None
            and node.lock_refcount == 0
            and len(node.children) == 1
        )

    def _evict_to_budget(self) -> None:
        now = float(self._clock())
        while self._node_count > 1 and (
            self._node_count > self.max_nodes or self._bytes > self.max_bytes
        ):
            victim = min(
                (n for n in self._iter_nodes() if n is not self._root and n.is_leaf and n.lock_refcount == 0),
                key=lambda n: self._node_utility(n, now),
                default=None,
            )
            if victim is None:
                break  # pinned leaves keep their entire path alive until they unlock
            parent = victim.parent
            self._detach(victim)
            self._evictions += 1
            if parent is not None:
                self._collapse_single_child_up(parent)

    def _iter_nodes(self) -> Iterator[RadixSubPageNode]:
        stack = [self._root]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(node.children.values())

    # ------------------------------------------------------------------ #
    # stats
    # ------------------------------------------------------------------ #
    def stats(self) -> dict[str, Any]:
        with self._lock:
            nodes = list(self._iter_nodes())
            snapshot_nodes = sum(1 for n in nodes if n.boundary_snapshot is not None)
            return {
                "nodes": self._node_count,
                "max_nodes": self.max_nodes,
                "total_bytes": self._bytes,
                "max_bytes": self.max_bytes,
                "page_size": self.page_size,
                "snapshot_nodes": snapshot_nodes,
                "locked_nodes": sum(1 for n in nodes if n.lock_refcount > 0),
                "hits": self._hits,
                "evictions": self._evictions,
                "splits": self._splits,
            }


__all__ = [
    "RadixSubPageNode",
    "RadixSubPageMatch",
    "RadixSubPagePrefixTreeV3",
    "DEFAULT_MAX_NODES",
    "DEFAULT_MAX_BYTES",
]
