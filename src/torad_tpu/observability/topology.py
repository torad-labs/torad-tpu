# cython: annotation_typing=False
"""Read-only, prompt-free snapshots of the KV prefix tree and storage tiers."""

from __future__ import annotations

import struct
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import blake2b
from heapq import nlargest
from secrets import token_bytes
from typing import Any, NamedTuple


_DEGREE_BUCKETS = ("leaf", "linear", "fork_2_4", "fork_5_plus")
_AGE_BUCKETS = ("lt_60s", "60s_to_300s", "300s_to_900s", "gt_900s")
# Even the default salt must not let a report recipient enumerate short token
# paths offline. IDs correlate within one process, not across restarts.
_PROCESS_KEY = token_bytes(32)


@dataclass(frozen=True)
class TierResidencyBreakdown:
    hbm_cached_pages: int
    hbm_pinned_pages: int
    hbm_evictable_pages: int
    host_ddr5_pages: int
    nvme_disk_pages: int
    mirrored_hbm_and_host: int
    mirrored_host_and_nvme: int


@dataclass(frozen=True)
class AnonymizedPrefixBranchSummary:
    node_digest: str
    depth_tokens: int
    child_count: int
    refcount: int
    has_boundary_snapshot: bool
    is_pinned: bool


@dataclass(frozen=True)
class KVTopologyReportV3:
    tier_residency: TierResidencyBreakdown
    radix_node_count: int
    max_prefix_depth_tokens: int
    branching_degree_histogram: dict[str, int]
    parked_turn_age_histogram: dict[str, int]
    active_session_shared_page_ratio: float
    hot_branches: tuple[AnonymizedPrefixBranchSummary, ...]


class _Branch(NamedTuple):
    depth: int
    children: int
    refcount: int
    has_snapshot: bool

    def rank(self) -> tuple[bool, int, int, int]:
        return self.refcount > 0, self.refcount, self.children, self.depth


def _prefix_snapshot(cache: Any) -> tuple[dict, int, tuple[float, ...], Any]:
    if cache is None:
        return {}, 0, (), None
    with cache._lock:
        entries = {
            digest: (entry.parent_hash, len(entry.children), entry.refcount, entry.snapshot is not None)
            for digest, entry in cache._entries.items()
        }
        parked_at = tuple(entry.created_at for entry in getattr(cache, "_parked", {}).values())
        return entries, cache.page_size, parked_at, getattr(cache, "_radix", None)


def _page_branches(entries: dict, page_size: int) -> list[_Branch]:
    depths: dict[Any, int] = {}
    branches: list[_Branch] = []
    # Insertion and restore require the parent to be cached before its child;
    # eviction removes leaves first and never changes that order.
    for digest, (parent, children, refs, has_snapshot) in entries.items():
        depth = depths.get(parent, 0) + page_size
        depths[digest] = depth
        branches.append(_Branch(depth, children, refs, has_snapshot))
    return branches


def _radix_snapshot(tree: Any) -> tuple[list[_Branch], list[tuple[int, tuple[int, ...]]]]:
    branches: list[_Branch] = []
    paths: list[tuple[int, tuple[int, ...]]] = []
    if tree is not None:
        with tree._lock:
            stack = [(-1, tree._root)]
            while stack:
                parent, node = stack.pop()
                index = len(branches)
                stack.extend((index, child) for child in reversed(node.children.values()))
                has_snapshot = node.boundary_snapshot is not None or (
                    node.tail_snapshot is not None and node.tail_snapshot.boundary_snapshot is not None
                )
                branches.append(_Branch(node.depth, len(node.children), node.lock_refcount, has_snapshot))
                # Edges are immutable tuples, replaced rather than edited on splits.
                paths.append((parent, node.edge_tokens))
    return branches, paths


def _tier_residency(entries: dict, manager: Any, disk: Any) -> TierResidencyBreakdown:
    hbm = set(entries)
    pinned = {digest for digest, (_, _, refs, _) in entries.items() if refs > 0}
    host = set()
    if manager is not None:
        with manager._lock:
            for digest, entry in manager._entries.items():
                if entry.phys_page is not None:
                    hbm.add(digest)
                    if entry.refcount > 0 or entry.pinned:
                        pinned.add(digest)
                if entry.host_slot is not None:
                    host.add(digest)
            if disk is None:
                disk = manager._nvme_tier

    cold = set()
    if disk is not None:
        with disk._lock:
            cold = set(disk._index)
    return TierResidencyBreakdown(
        len(hbm), len(pinned), len(hbm) - len(pinned), len(host), len(cold),
        len(hbm & host), len(host & cold),
    )


def _parked_histogram(now: float, parked_at: tuple[float, ...]) -> dict[str, int]:
    buckets = dict.fromkeys(_AGE_BUCKETS, 0)
    for created_at in parked_at:
        age = now - created_at
        index = 0 if age < 60 else 1 if age < 300 else 2 if age <= 900 else 3
        buckets[_AGE_BUCKETS[index]] += 1
    return buckets


def _shared_page_ratio(tables: Mapping[str, Sequence[int]] | None) -> float:
    allocated: set[int] = set()
    shared: set[int] = set()
    if tables is not None:
        for page_table in tables.values():
            pages = {page for page in page_table if page >= 0}
            shared.update(allocated & pages)
            allocated.update(pages)
    return len(shared) / len(allocated) if allocated else 0.0


class KVCacheTopologyInspectorV3:
    """Take independent locked snapshots; never match prefixes or touch storage.

    Residency counts distinct page hashes, including engine prefix pages and any
    standalone tier-manager entries. Branch metrics use the explicit or attached
    radix tree when populated, otherwise the page trie. The real radix root counts
    toward its histogram but is not a hot prefix. Session sharing counts distinct
    physical pages and expects the caller to supply a stable page-table snapshot.
    """

    def __init__(
        self, *, digest_salt: bytes = b"torad-kv-topo-v3", top_k_branches: int = 16,
        clock: Callable[[], float] = time.monotonic,
    ):
        if top_k_branches < 0:
            raise ValueError("top_k_branches must be nonnegative")
        self._key = blake2b(digest_salt, key=_PROCESS_KEY, digest_size=32).digest()
        self._top_k = top_k_branches
        self._clock = clock

    def _radix_digest(
        self, index: int, paths: list[tuple[int, tuple[int, ...]]], states: dict[int, Any],
    ) -> str:
        # Hash only the selected nodes and their ancestors. Feeding packed
        # tokens incrementally keeps IDs stable across edge splits and merges.
        pending = []
        while index not in states:
            pending.append(index)
            index = paths[index][0]
        digest = states[index]
        for index in reversed(pending):
            digest = digest.copy()
            edge = paths[index][1]
            digest.update(struct.pack(f"<{len(edge)}i", *edge))
            states[index] = digest
        return digest.hexdigest()

    def inspect(
        self, *, prefix_cache: Any = None, radix_tree: Any = None, tiered_kv: Any = None,
        nvme_tier: Any = None, active_session_page_tables: Mapping[str, Sequence[int]] | None = None,
    ) -> KVTopologyReportV3:
        entries, page_size, parked_at, attached_radix = _prefix_snapshot(prefix_cache)
        residency = _tier_residency(entries, tiered_kv, nvme_tier)
        branches, paths = _radix_snapshot(radix_tree if radix_tree is not None else attached_radix)
        if len(branches) <= 1 and entries:
            branches, paths = _page_branches(entries, page_size), []

        degree_histogram = dict.fromkeys(_DEGREE_BUCKETS, 0)
        max_depth = 0
        for branch in branches:
            count = branch.children
            bucket = count if count <= 1 else 2 if count <= 4 else 3
            degree_histogram[_DEGREE_BUCKETS[bucket]] += 1
            max_depth = max(max_depth, branch.depth)

        selected = nlargest(self._top_k, range(1 if paths else 0, len(branches)),
                            key=lambda index: branches[index].rank())
        page_hashes = tuple(entries) if selected and not paths else ()
        states = {0: blake2b(key=self._key, digest_size=6, person=b"kv-topo-radix")} if selected and paths else {}
        hot = []
        for index in selected:
            branch = branches[index]
            digest = (
                self._radix_digest(index, paths, states) if paths else
                blake2b(page_hashes[index], key=self._key, digest_size=6, person=b"kv-topo-page").hexdigest()
            )
            hot.append(AnonymizedPrefixBranchSummary(
                digest, branch.depth, branch.children, branch.refcount, branch.has_snapshot, branch.refcount > 0,
            ))
        return KVTopologyReportV3(
            residency, len(branches), max_depth, degree_histogram,
            _parked_histogram(self._clock(), parked_at),
            _shared_page_ratio(active_session_page_tables), tuple(hot),
        )


def format_topology_markdown(report: KVTopologyReportV3) -> str:
    """Render an operator summary from the sanitized report alone."""
    tier = report.tier_residency
    degrees = ", ".join(f"{key}: {report.branching_degree_histogram[key]}" for key in _DEGREE_BUCKETS)
    ages = ", ".join(f"{key}: {report.parked_turn_age_histogram[key]}" for key in _AGE_BUCKETS)
    lines = [
        "# KV cache topology", "",
        f"- HBM: {tier.hbm_cached_pages} cached, {tier.hbm_pinned_pages} pinned, "
        f"{tier.hbm_evictable_pages} evictable",
        f"- Host DDR5: {tier.host_ddr5_pages} pages; NVMe: {tier.nvme_disk_pages} pages",
        f"- Mirrored pages: HBM/DDR5 {tier.mirrored_hbm_and_host}, DDR5/NVMe {tier.mirrored_host_and_nvme}",
        f"- Active-session shared pages: {report.active_session_shared_page_ratio:.1%}",
        f"- Prefix tree: {report.radix_node_count} nodes, maximum depth {report.max_prefix_depth_tokens} tokens",
        f"- Branch degrees: {degrees}",
        f"- Parked-turn ages: {ages}",
    ]
    if report.hot_branches:
        lines.extend([
            "", "## Hot branches", "",
            "| Node | Depth (tokens) | Children | Refs | Boundary snapshot | Pinned |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ])
        for branch in report.hot_branches:
            lines.append(
                f"| `{branch.node_digest}` | {branch.depth_tokens} | {branch.child_count} | {branch.refcount} | "
                f"{'yes' if branch.has_boundary_snapshot else 'no'} | {'yes' if branch.is_pinned else 'no'} |"
            )
    return "\n".join(lines) + "\n"
