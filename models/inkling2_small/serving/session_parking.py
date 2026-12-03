# cython: annotation_typing=False
"""Session parking for `LiveTPUv3Engine`: park whole decode turns so resume is free.

`V3PagePrefixCache` resumes prefill at page boundaries, but two gaps remain:

  1. Decode-generated pages and sub-page tails are dropped on `close_session`, forcing
     multi-turn agent loops to re-prefill everything the model itself generated.
  2. Non-page-aligned system prompts (e.g. 14,850 tokens) and freshly finished turns
     have no page-boundary snapshot to resume from.

This module closes both gaps without changing the base page cache:

  * `SubPageTailSnapshot` — host-RAM copy of the trailing sub-page KV data
    (tail of `k_pages` / `v_pages` / scales) plus the tokens and the recurrent
    `BoundarySnapshot` at the exact tail position.
  * `TurnAwarePrefixCacheV3` — subclasses `V3PagePrefixCache` and adds:
      - **Pinned system prefixes** (`pin_prefix` / `unpin_prefix` / `list_pinned_prefixes`):
        full pages pinned against eviction plus an optional sub-page tail, so
        `match_prompt` returns `matched_tokens == 14850` for a 14,850-token system prompt.
      - **Completed-turn parking** (`commit_completed_turn`): registers decode-generated
        pages into the page cache, parks a `ParkedTurnEntry` keyed by the SHA-256 of the
        full token sequence, bounded by `max_parked_turns` / `max_parked_tail_bytes` /
        optional `park_ttl_s`.
      - **Unified matching** (`match_prompt`): returns the longest of (parked turn,
        pinned sub-page prefix, page-aligned prefix) with at least one suffix token left.
      - **MARCONI FLOP-weighted utility eviction** via `compute_entry_utility` and
        zombie-page prevention: a `BoundarySnapshot` is never evicted while its pages
        have no nearer snapshot unless the dependent leaf KV page is evicted with it.
  * `build_hybrid_extract_slot_boundary_tuple_fn` — like `build_extract_slot_boundary_tuple_fn`
    but also slices the 5 `hybrid_int4` near-ring tensors in the same fused dispatch.

Threading: `TurnAwarePrefixCacheV3` reuses the base class lock (upgraded to `RLock`),
so all public methods are thread-safe and may call base-class helpers internally.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import os
import sys
import threading
import time
from typing import Any, Callable, Literal, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P

from models.inkling2_small.serving.compact_snapshot_and_autopin import (
    CompactBoundarySnapshotV3,
    compress_boundary_snapshot,
    decompress_boundary_snapshot,
)
from models.inkling2_small.serving.prefix_cache import (
    BoundarySnapshot,
    PrefixCacheEntry,
    PrefixMatch,
    V3PagePrefixCache,
    V3_PREFIX_PAGE_SIZE,
    compute_page_hashes,
    copy_payload_to_host,
    estimate_payload_nbytes,
)
from models.inkling2_small.serving.scan_pipeline import (
    _slice_dkv_states_core,
    _slice_slot_states_core,
    build_extract_slot_boundary_tuple_fn,
)

V3_SESSION_PAGE_SIZE: int = V3_PREFIX_PAGE_SIZE
DEFAULT_MAX_PARKED_TURNS: int = 256
DEFAULT_MAX_PARKED_TAIL_BYTES: int = 8 * 1024**3


def _token_hash(token_ids: Sequence[int]) -> bytes:
    return hashlib.sha256(np.ascontiguousarray(token_ids, dtype="<i4").view(np.uint8)).digest()


def compute_entry_utility(*, hits: float, total_tokens: int, nbytes: int, age_s: float) -> float:
    """MARCONI FLOP-weighted utility of a cache entry.

    ``hits * total_tokens`` estimates the attention work saved by keeping the entry;
    dividing by ``nbytes * (age_s + 1)`` prefers small, fresh, frequently-reused entries.
    """
    return float(hits) * float(total_tokens) / max(float(nbytes) * (float(age_s) + 1.0), 1.0)


@dataclass(frozen=True)
class SubPageTailSnapshot:
    """Host-RAM snapshot of the partial trailing global KV page (`0 < tail_len < page_size`).

    `boundary_snapshot` is the recurrent state at the exact tail position (i.e. at
    `total_tokens`). It supports both the 5-tuple standard `swa_state` and the 10-tuple
    `hybrid_int4` `swa_state` (`swa_*` + `near_*`) layouts.
    """

    k_tail: Any
    v_tail: Any
    k_sc_tail: Any
    v_sc_tail: Any
    tail_tokens: tuple[int, ...]
    total_tokens: int
    boundary_snapshot: BoundarySnapshot | CompactBoundarySnapshotV3
    dspark_k_tail: Any = None
    dspark_v_tail: Any = None
    dspark_k_sc_tail: Any = None
    dspark_v_sc_tail: Any = None

    def __post_init__(self) -> None:
        tokens = tuple(int(t) for t in self.tail_tokens)
        if not tokens:
            raise ValueError("tail_tokens must be non-empty for a sub-page tail snapshot")
        object.__setattr__(self, "tail_tokens", tokens)
        total = int(self.total_tokens)
        if total < len(tokens):
            raise ValueError(f"total_tokens ({total}) must be >= tail length ({len(tokens)})")
        object.__setattr__(self, "total_tokens", total)
        if not isinstance(self.boundary_snapshot, (BoundarySnapshot, CompactBoundarySnapshotV3)):
            raise TypeError("boundary_snapshot must be a BoundarySnapshot or CompactBoundarySnapshotV3")

    def decompressed(self, *, _memo: Optional[dict[int, BoundarySnapshot]] = None) -> "SubPageTailSnapshot":
        """Return a `SubPageTailSnapshot` whose `boundary_snapshot` is materialized as `BoundarySnapshot`."""
        bs = self.boundary_snapshot
        if isinstance(bs, BoundarySnapshot):
            return self
        if _memo is not None and id(bs) in _memo:
            dec = _memo[id(bs)]
        else:
            dec = decompress_boundary_snapshot(bs)
            if _memo is not None:
                _memo[id(bs)] = dec
        return SubPageTailSnapshot(
            k_tail=self.k_tail,
            v_tail=self.v_tail,
            k_sc_tail=self.k_sc_tail,
            v_sc_tail=self.v_sc_tail,
            tail_tokens=self.tail_tokens,
            total_tokens=self.total_tokens,
            boundary_snapshot=dec,
            dspark_k_tail=self.dspark_k_tail,
            dspark_v_tail=self.dspark_v_tail,
            dspark_k_sc_tail=self.dspark_k_sc_tail,
            dspark_v_sc_tail=self.dspark_v_sc_tail,
        )

    @property
    def tail_len(self) -> int:
        return len(self.tail_tokens)

    @property
    def tail_only_nbytes(self) -> int:
        """Host-RAM bytes of the partial page KV/scales + token tuple, excluding `boundary_snapshot`."""
        return (
            estimate_payload_nbytes(self.k_tail)
            + estimate_payload_nbytes(self.v_tail)
            + estimate_payload_nbytes(self.k_sc_tail)
            + estimate_payload_nbytes(self.v_sc_tail)
            + estimate_payload_nbytes(self.dspark_k_tail)
            + estimate_payload_nbytes(self.dspark_v_tail)
            + estimate_payload_nbytes(self.dspark_k_sc_tail)
            + estimate_payload_nbytes(self.dspark_v_sc_tail)
            + 8 * self.tail_len
        )

    @property
    def nbytes(self) -> int:
        return self.tail_only_nbytes + int(self.boundary_snapshot.nbytes)

    @classmethod
    def from_device(
        cls,
        *,
        k_tail: Any,
        v_tail: Any,
        k_sc_tail: Any,
        v_sc_tail: Any,
        tail_tokens: Sequence[int],
        total_tokens: int,
        boundary_snapshot: BoundarySnapshot,
        dspark_k_tail: Any = None,
        dspark_v_tail: Any = None,
        dspark_k_sc_tail: Any = None,
        dspark_v_sc_tail: Any = None,
    ) -> "SubPageTailSnapshot":
        """Copy (possibly device-resident) arrays into detached host RAM and build the snapshot."""
        return cls(
            k_tail=copy_payload_to_host(k_tail),
            v_tail=copy_payload_to_host(v_tail),
            k_sc_tail=copy_payload_to_host(k_sc_tail),
            v_sc_tail=copy_payload_to_host(v_sc_tail),
            tail_tokens=tuple(int(t) for t in tail_tokens),
            total_tokens=total_tokens,
            boundary_snapshot=boundary_snapshot,
            dspark_k_tail=None if dspark_k_tail is None else copy_payload_to_host(dspark_k_tail),
            dspark_v_tail=None if dspark_v_tail is None else copy_payload_to_host(dspark_v_tail),
            dspark_k_sc_tail=None if dspark_k_sc_tail is None else copy_payload_to_host(dspark_k_sc_tail),
            dspark_v_sc_tail=None if dspark_v_sc_tail is None else copy_payload_to_host(dspark_v_sc_tail),
        )


@dataclass
class ParkedTurnEntry:
    """One parked turn: full-page hashes + sub-page tail + boundary state."""

    key: bytes
    page_hashes: tuple[bytes, ...]
    phys_pages: tuple[int, ...]
    total_tokens: int
    full_pages: int
    tail_tokens: tuple[int, ...]
    tail_len: int
    boundary_snapshot: Optional[BoundarySnapshot]
    aligned_boundary_snapshot: Optional[BoundarySnapshot]
    tail_snapshot: Optional[SubPageTailSnapshot]
    hits: int = 0
    created_at: float = 0.0
    last_access: float = 0.0
    finish_reason: str = "stop"
    tool_think_deadline: float = 0.0

    @property
    def nbytes(self) -> int:
        tail_bs = self.tail_snapshot.boundary_snapshot if self.tail_snapshot is not None else None
        unique_boundaries = {
            id(s): s
            for s in (self.boundary_snapshot, self.aligned_boundary_snapshot, tail_bs)
            if s is not None
        }
        total = sum(int(s.nbytes) for s in unique_boundaries.values())
        if self.tail_snapshot is not None:
            total += self.tail_snapshot.tail_only_nbytes
        return total + 32 * len(self.page_hashes)


@dataclass
class PinnedPrefix:
    """A permanently pinned prefix (system prompt), optionally with a sub-page tail."""

    key: bytes
    name: str
    tokens: tuple[int, ...]
    page_hashes: tuple[bytes, ...]
    total_tokens: int
    total_pages: int
    tail_snapshot: Optional[SubPageTailSnapshot]
    hits: int = 0
    created_at: float = 0.0


@dataclass
class ParkedTurnMatch:
    """Result of `TurnAwarePrefixCacheV3.match_prompt`."""

    matched_tokens: int
    matched_pages: int
    page_hashes: list[bytes]
    phys_pages: list[int]
    boundary_snapshot: Optional[BoundarySnapshot]
    tail_snapshot: Optional[SubPageTailSnapshot]
    source: Literal["parked_turn", "pinned_subpage", "radix_subpage", "page_prefix", "miss"]


class TurnAwarePrefixCacheV3(V3PagePrefixCache):
    """`V3PagePrefixCache` + sub-page tails, pinned system prefixes and parked turns.

    Capacity defaults are sized for host RAM: 512 snapshots / 32 GiB snapshot budget /
    256 parked turns / 8 GiB parked tail bytes (all configurable). `park_ttl_s` is an
    optional TTL for parked turns (disabled by default).
    """

    def __init__(
        self,
        *,
        page_size: int = V3_PREFIX_PAGE_SIZE,
        max_snapshots: int = 512,
        max_snapshot_bytes: int = 32 * 1024**3,
        max_parked_turns: int = DEFAULT_MAX_PARKED_TURNS,
        max_parked_tail_bytes: int = DEFAULT_MAX_PARKED_TAIL_BYTES,
        park_ttl_s: float | None = None,
        compact_snapshots: bool | None = None,
        compact_min_bytes: int = 65_536,
        enable_radix_subpage: bool | None = None,
        max_radix_nodes: int = 1024,
        max_radix_bytes: int = 4 * 1024**3,
        think_time_predictor: Any = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        super().__init__(
            page_size=page_size,
            max_snapshots=max_snapshots,
            max_snapshot_bytes=max_snapshot_bytes,
            clock=clock,
        )
        # Base class uses a plain Lock; upgrade to RLock so our methods can compose
        # base-class helpers while holding the lock.
        self._lock = threading.RLock()

        if int(max_parked_turns) < 0:
            raise ValueError(f"max_parked_turns must be >= 0, got {max_parked_turns}")
        if int(max_parked_tail_bytes) < 0:
            raise ValueError(f"max_parked_tail_bytes must be >= 0, got {max_parked_tail_bytes}")
        self.max_parked_turns = int(max_parked_turns)
        self.max_parked_tail_bytes = int(max_parked_tail_bytes)
        if compact_snapshots is None:
            raw_compact_env = os.environ.get("TORAD_TPU_COMPACT_SNAPSHOTS", "").strip().lower()
            self.compact_snapshots = raw_compact_env not in ("0", "false", "no", "off")
        else:
            self.compact_snapshots = bool(compact_snapshots)
        self.compact_min_bytes = max(0, int(compact_min_bytes))
        if enable_radix_subpage is None:
            raw_radix_env = os.environ.get("TORAD_TPU_RADIX_SUBPAGE", "").strip().lower()
            self.enable_radix_subpage = raw_radix_env not in ("0", "false", "no", "off")
        else:
            self.enable_radix_subpage = bool(enable_radix_subpage)
        self._think_time_predictor: Any = think_time_predictor
        if park_ttl_s is not None and float(park_ttl_s) <= 0:
            raise ValueError(f"park_ttl_s must be > 0 or None, got {park_ttl_s}")
        self.park_ttl_s = None if park_ttl_s is None else float(park_ttl_s)

        self._parked: dict[bytes, ParkedTurnEntry] = {}
        self._parked_tail_bytes: int = 0
        self._parked_evictions: int = 0
        self._parked_hits: int = 0

        self._pinned_prefixes: dict[bytes, PinnedPrefix] = {}
        self._pinned_names: dict[str, bytes] = {}
        self._pinned_page_counts: dict[bytes, int] = {}
        self._parked_page_counts: dict[bytes, int] = {}

        self._reclaimed_pages: list[int] = []
        self._page_hits: dict[bytes, int] = {}
        self._snapshot_zombie_evictions: int = 0
        self._compacted_snapshots: int = 0
        self._compacted_bytes_saved: int = 0
        self._radix_hits: int = 0
        self._max_radix_nodes = max(1, int(max_radix_nodes))
        self._max_radix_bytes = max(0, int(max_radix_bytes))
        self._on_snapshot_attached: Optional[Callable[[bytes, Any], None]] = None
        self._radix: Any = None
        if self.enable_radix_subpage:
            self._init_radix_tree()

    def _init_radix_tree(self) -> None:
        from models.inkling2_small.serving.radix_subpage_cache import RadixSubPagePrefixTreeV3

        self._radix = RadixSubPagePrefixTreeV3(
            page_size=self.page_size,
            max_nodes=self._max_radix_nodes,
            max_bytes=self._max_radix_bytes,
            compact_min_bytes=(self.compact_min_bytes if self.compact_snapshots else 1 << 60),
            clock=self._clock,
        )

    def set_on_snapshot_attached(self, fn: Optional[Callable[[bytes, Any], None]]) -> None:
        """Register an optional callback invoked (outside `self._lock`) when `set_snapshot` stores a snapshot."""
        self._on_snapshot_attached = fn

    def set_snapshot(
        self,
        page_hash: bytes,
        snapshot: BoundarySnapshot,
        *,
        overwrite: bool = False,
    ) -> bool:
        stored = super().set_snapshot(page_hash, snapshot, overwrite=overwrite)
        if stored:
            cb = self._on_snapshot_attached
            if cb is not None:
                try:
                    cb(page_hash, snapshot)
                except Exception as exc:
                    print(
                        f"[prefix_cache] on_snapshot_attached callback failed: "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
        return stored

    def _maybe_compact_boundary(
        self,
        snap: BoundarySnapshot | CompactBoundarySnapshotV3 | None,
        *,
        _memo: Optional[dict[int, BoundarySnapshot | CompactBoundarySnapshotV3]] = None,
    ) -> BoundarySnapshot | CompactBoundarySnapshotV3 | None:
        if snap is None or not self.compact_snapshots:
            return snap
        if isinstance(snap, CompactBoundarySnapshotV3):
            return snap
        if _memo is not None and id(snap) in _memo:
            return _memo[id(snap)]
        raw_bytes = int(snap.nbytes)
        if raw_bytes < self.compact_min_bytes:
            return snap
        try:
            comp = compress_boundary_snapshot(snap)
        except (ValueError, TypeError, IndexError):
            return snap
        if comp.nbytes > 0 and comp.nbytes < raw_bytes:
            self._compacted_snapshots += 1
            self._compacted_bytes_saved += raw_bytes - int(comp.nbytes)
            if _memo is not None:
                _memo[id(snap)] = comp
            return comp
        return snap

    def _maybe_compact_tail(
        self,
        tail: SubPageTailSnapshot | None,
        *,
        _memo: Optional[dict[int, BoundarySnapshot | CompactBoundarySnapshotV3]] = None,
    ) -> SubPageTailSnapshot | None:
        if tail is None or not self.compact_snapshots:
            return tail
        comp_bs = self._maybe_compact_boundary(tail.boundary_snapshot, _memo=_memo)
        if comp_bs is tail.boundary_snapshot:
            return tail
        return SubPageTailSnapshot(
            k_tail=tail.k_tail,
            v_tail=tail.v_tail,
            k_sc_tail=tail.k_sc_tail,
            v_sc_tail=tail.v_sc_tail,
            tail_tokens=tail.tail_tokens,
            total_tokens=tail.total_tokens,
            boundary_snapshot=comp_bs,
            dspark_k_tail=tail.dspark_k_tail,
            dspark_v_tail=tail.dspark_v_tail,
            dspark_k_sc_tail=tail.dspark_k_sc_tail,
            dspark_v_sc_tail=tail.dspark_v_sc_tail,
        )

    def _attach_snapshot_locked(
        self,
        entry: PrefixCacheEntry,
        snapshot: Any,
        *,
        overwrite: bool = False,
    ) -> bool:
        comp = self._maybe_compact_boundary(snapshot)
        return super()._attach_snapshot_locked(entry, comp, overwrite=overwrite)  # type: ignore[arg-type]

    def match_prefix(self, token_ids: Sequence[int]) -> PrefixMatch:
        m = super().match_prefix(token_ids)
        if m.snapshot is not None and not isinstance(m.snapshot, BoundarySnapshot):
            return PrefixMatch(
                matched_tokens=m.matched_tokens,
                matched_pages=m.matched_pages,
                page_hashes=m.page_hashes,
                phys_pages=m.phys_pages,
                snapshot=decompress_boundary_snapshot(m.snapshot),
            )
        return m

    # ------------------------------------------------------------------ #
    # lock helpers
    # ------------------------------------------------------------------ #
    def _pin_hashes_locked(self, hashes: Sequence[bytes], *, parked: bool = False) -> None:
        for h in hashes:
            entry = self._entries.get(h)
            if entry is None:
                raise KeyError(f"Cannot pin unknown page_hash {h.hex()}")
            if entry.refcount == 0:
                self._pinned_pages += 1
                self._unqueue_leaf_locked(h)
            entry.refcount += 1
            self._pinned_page_counts[h] = self._pinned_page_counts.get(h, 0) + 1
            if parked:
                self._parked_page_counts[h] = self._parked_page_counts.get(h, 0) + 1

    def _unpin_hashes_locked(self, hashes: Sequence[bytes], *, parked: bool = False) -> None:
        for h in hashes:
            entry = self._entries.get(h)
            if entry is None:
                continue
            entry.refcount -= 1
            count = self._pinned_page_counts.get(h, 0) - 1
            if count > 0:
                self._pinned_page_counts[h] = count
            else:
                self._pinned_page_counts.pop(h, None)
            if parked:
                pcount = self._parked_page_counts.get(h, 0) - 1
                if pcount > 0:
                    self._parked_page_counts[h] = pcount
                else:
                    self._parked_page_counts.pop(h, None)
            if entry.refcount == 0:
                self._pinned_pages -= 1
                if not entry.children:
                    self._enqueue_evictable_leaf_locked(entry)

    # ------------------------------------------------------------------ #
    # Pinned system prefixes
    # ------------------------------------------------------------------ #
    def pin_prefix(
        self,
        token_ids: Sequence[int],
        *,
        tail_snapshot: SubPageTailSnapshot | None = None,
        name: str | None = None,
    ) -> bytes:
        """Pin a (possibly non-page-aligned) prefix so it is never evicted.

        Full pages must already be present in the cache (i.e. the prefix was prefilled
        once). `tail_snapshot` is required for non-page-aligned prefixes and must carry
        the trailing `<page_size` tokens. Returns the pin key (SHA-256 of the tokens).
        """
        tokens = tuple(int(t) for t in token_ids)
        if not tokens:
            raise ValueError("token_ids must be non-empty")
        total = len(tokens)
        full = total // self.page_size
        aligned_tail = total - full * self.page_size
        if aligned_tail == 0:
            if tail_snapshot is not None:
                raise ValueError("tail_snapshot must be None for a page-aligned prefix")
        else:
            if tail_snapshot is None:
                raise ValueError(
                    f"Non-page-aligned prefix of {total} tokens requires a tail_snapshot "
                    f"covering the trailing {aligned_tail} tokens"
                )
            if tail_snapshot.tail_len != aligned_tail:
                raise ValueError(
                    f"tail_snapshot covers {tail_snapshot.tail_len} tokens, expected {aligned_tail}"
                )
        hashes = tuple(compute_page_hashes(tokens, page_size=self.page_size))
        key = _token_hash(tokens)
        comp_tail = self._maybe_compact_tail(tail_snapshot)
        now = float(self._clock())
        with self._lock:
            for h in hashes:
                if h not in self._entries:
                    raise KeyError(
                        f"Cannot pin page {h.hex()}: page not in cache "
                        "(prefill the prefix before pinning)"
                    )
            if key in self._pinned_prefixes:
                self._unpin_prefix_locked(key)
            if name is not None and name in self._pinned_names:
                old_key = self._pinned_names[name]
                if old_key != key:
                    self._unpin_prefix_locked(old_key)
            self._pin_hashes_locked(hashes)
            pin = PinnedPrefix(
                key=key,
                name=name or key.hex(),
                tokens=tokens,
                page_hashes=hashes,
                total_tokens=total,
                total_pages=full,
                tail_snapshot=comp_tail,
                created_at=now,
            )
            self._pinned_prefixes[key] = pin
            if name is not None:
                self._pinned_names[name] = key
            return key

    def _resolve_pin_key(self, key_or_name: Any) -> Optional[bytes]:
        if isinstance(key_or_name, (bytes, bytearray)):
            return bytes(key_or_name)
        s = str(key_or_name)
        if s in self._pinned_names:
            return self._pinned_names[s]
        try:
            return bytes.fromhex(s)
        except ValueError:
            return None

    def unpin_prefix(self, key_or_name: str | bytes) -> bool:
        with self._lock:
            return self._unpin_prefix_locked(self._resolve_pin_key(key_or_name))

    def _unpin_prefix_locked(self, key: Optional[bytes]) -> bool:
        if key is None:
            return False
        pin = self._pinned_prefixes.pop(key, None)
        if pin is None:
            return False
        self._pinned_names.pop(pin.name, None)
        self._unpin_hashes_locked(list(pin.page_hashes))
        return True

    def list_pinned_prefixes(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for pin in self._pinned_prefixes.values():
                out.append(
                    {
                        "key": pin.key.hex(),
                        "name": pin.name,
                        "total_tokens": pin.total_tokens,
                        "page_count": pin.total_pages,
                        "tail_len": 0 if pin.tail_snapshot is None else pin.tail_snapshot.tail_len,
                        "hits": pin.hits,
                        "created_at": pin.created_at,
                    }
                )
            return out

    # ------------------------------------------------------------------ #
    # Zombie-page prevention + MARCONI utility eviction
    # ------------------------------------------------------------------ #
    def _protected_snapshot_hashes(self) -> set[bytes]:
        protected = set(self._pinned_page_counts)
        for entry in self._parked.values():
            protected.update(entry.page_hashes)
        return protected

    def _has_nearer_snapshot(self, entry: PrefixCacheEntry) -> bool:
        parent = entry.parent_hash
        while parent is not None:
            parent_entry = self._entries.get(parent)
            if parent_entry is None:
                return False
            if parent_entry.snapshot is not None:
                return True
            parent = parent_entry.parent_hash
        return False

    def _snapshot_victim_order(self, protect: set[bytes], now: float) -> list[bytes]:
        def utility(h: bytes) -> float:
            entry = self._entries.get(h)
            if entry is None:
                return 0.0
            snap = entry.snapshot
            # Laplace-smooth hits (+1.0) so brand-new snapshots (`hits == 0`, `age ~ 0`) have positive
            # FLOP/byte utility and beat stale abandoned entries (`age >> 0`) instead of tying at 0.0.
            hits = float(self._page_hits.get(h, 0)) + 1.0
            total_tokens = snap.boundary_tokens if snap is not None else 0
            age = max(0.0, now - entry.last_access)
            return compute_entry_utility(hits=hits, total_tokens=total_tokens, nbytes=max(1, snap.nbytes if snap else 1), age_s=age)

        cands = [h for h in self._snapshot_lru if h not in protect]
        cands.sort(key=utility)
        return cands

    def _evict_snapshots_for_budget_locked(
        self,
        *,
        incoming_bytes: int,
        incoming_count: int,
        protect_hash: Optional[bytes] = None,
        protect_hashes: Optional[set[bytes]] = None,
    ) -> None:
        protect: set[bytes] = set()
        if protect_hash is not None:
            protect.add(protect_hash)
        if protect_hashes:
            protect.update(protect_hashes)
        protect.update(self._protected_snapshot_hashes())

        now = float(self._clock())
        while self._snapshot_lru and (
            len(self._snapshot_lru) + incoming_count > self.max_snapshots
            or self._snapshot_bytes + incoming_bytes > self.max_snapshot_bytes
        ):
            victim_hash: Optional[bytes] = None
            for cand in self._snapshot_victim_order(protect, now):
                entry = self._entries.get(cand)
                if entry is None:
                    victim_hash = cand
                    break
                if self._has_nearer_snapshot(entry):
                    # A nearer (earlier) snapshot keeps the chain resumable; safe to drop this one.
                    victim_hash = cand
                    break
                if entry.refcount == 0 and not entry.children:
                    # Dependent leaf KV page: drop snapshot and page together (no zombie).
                    victim_hash = cand
                    break
                # else: no nearer snapshot and the page is pinned/non-leaf; skip candidate.
            if victim_hash is None:
                break  # better to exceed budget than create a zombie page
            victim = self._entries.get(victim_hash)
            self._detach_snapshot_locked(victim)
            if victim is not None and victim.refcount == 0 and not victim.children:
                # Drop the dependent leaf page along with its snapshot.
                self._entries.pop(victim_hash, None)
                self._phys_to_hash.pop(victim.phys_page, None)
                self._entry_seq.pop(victim_hash, None)
                self._unqueue_leaf_locked(victim_hash)
                parent = victim.parent_hash and self._entries.get(victim.parent_hash)
                if parent is not None:
                    parent.children.discard(victim_hash)
                    if parent.refcount == 0 and not parent.children:
                        self._enqueue_evictable_leaf_locked(parent, now=now)
                self._reclaimed_pages.append(victim.phys_page)
                self._evictions += 1
                self._snapshot_zombie_evictions += 1

    def drain_reclaimed_pages(self) -> list[int]:
        """Return and clear phys pages freed by zombie snapshot eviction."""
        with self._lock:
            out = self._reclaimed_pages
            self._reclaimed_pages = []
            return out

    # ------------------------------------------------------------------ #
    # Parked turns
    # ------------------------------------------------------------------ #
    def _parked_match_len(
        self,
        entry: ParkedTurnEntry,
        page_hashes: Sequence[bytes],
        token_ids: Sequence[int],
        token_count: int,
    ) -> Optional[int]:
        page_size = self.page_size
        full = entry.full_pages
        if full > len(page_hashes):
            return None
        if tuple(page_hashes[:full]) != entry.page_hashes:
            return None
        aligned = full * page_size
        if entry.tail_len:
            tail_end = aligned + entry.tail_len
            if token_count > tail_end and tuple(token_ids[aligned:tail_end]) == entry.tail_tokens:
                return tail_end
            if aligned > 0 and aligned < token_count:
                return aligned
            return None
        if aligned > 0 and aligned < token_count:
            return aligned
        return None

    def _parked_boundary_for(
        self, entry: ParkedTurnEntry, matched: int, token_count: int
    ) -> Optional[BoundarySnapshot]:
        if matched == entry.total_tokens:
            return entry.boundary_snapshot
        aligned = entry.full_pages * self.page_size
        if matched == aligned:
            if entry.aligned_boundary_snapshot is not None:
                return entry.aligned_boundary_snapshot
            if entry.boundary_snapshot is not None and entry.boundary_snapshot.boundary_tokens == aligned:
                return entry.boundary_snapshot
        return None

    def _unpark_entry_locked(self, key: bytes) -> Optional[ParkedTurnEntry]:
        entry = self._parked.pop(key, None)
        if entry is None:
            return None
        self._parked_tail_bytes -= entry.nbytes
        self._unpin_hashes_locked(entry.page_hashes, parked=True)
        return entry

    def expire_parked(self, now: float | None = None) -> int:
        """Drop parked turns older than `park_ttl_s`. Returns the number expired."""
        with self._lock:
            return self._expire_parked(now)

    def commit_completed_turn(
        self,
        token_ids: Sequence[int],
        page_table: Sequence[int],
        *,
        already_cached_hashes: Sequence[bytes] = (),
        boundary_snapshot: BoundarySnapshot | None = None,
        tail_snapshot: "SubPageTailSnapshot | None" = None,
        aligned_boundary_snapshot: BoundarySnapshot | None = None,
        release_caller_pins: bool = False,
        finish_reason: str = "stop",
        tool_think_deadline: float | None = None,
        assistant_tool_names: Sequence[str] = (),
        tenant_id: str = "default",
        session_key: str | None = None,
    ) -> tuple[list[int], list[int]]:
        """Register decode-generated pages and park the completed turn.

        Returns `(reclaimed_dup_phys_pages, private_unregistered_tail_phys_pages)`:
          * `reclaimed_dup_phys_pages` — phys pages whose content was deduplicated onto an
            existing cache entry; free them.
          * `private_unregistered_tail_phys_pages` — trailing sub-page phys pages that are
            not registered in the cache; owned by the caller.
        """
        page_size = self.page_size
        tokens = list(token_ids)
        total = len(tokens)
        if total == 0:
            raise ValueError("token_ids must be non-empty")
        full_pages = total // page_size
        aligned = total == full_pages * page_size
        tail_len = total - full_pages * page_size

        expected_pages = full_pages + (0 if aligned else 1)
        if len(page_table) < expected_pages:
            raise ValueError(
                f"page_table has {len(page_table)} entries, expected at least {expected_pages} for {total} tokens"
            )

        if tail_snapshot is not None:
            if aligned:
                raise ValueError("tail_snapshot must be None for a page-aligned turn")
            if tail_snapshot.tail_len != tail_len:
                raise ValueError(
                    f"tail_snapshot covers {tail_snapshot.tail_len} tokens, expected {tail_len}"
                )
            if tail_snapshot.total_tokens != total:
                raise ValueError(
                    f"tail_snapshot.total_tokens ({tail_snapshot.total_tokens}) != len(token_ids) ({total})"
                )

        if boundary_snapshot is not None:
            bt = boundary_snapshot.boundary_tokens
            if bt != total and bt != full_pages * page_size:
                raise ValueError(
                    f"boundary_snapshot is at {bt} tokens, expected {total} or {full_pages * page_size}"
                )
        if aligned_boundary_snapshot is not None:
            if aligned_boundary_snapshot.boundary_tokens != full_pages * page_size:
                raise ValueError(
                    f"aligned_boundary_snapshot must be at {full_pages * page_size} tokens, "
                    f"got {aligned_boundary_snapshot.boundary_tokens}"
                )

        hashes = compute_page_hashes(tokens, page_size=page_size)
        if len(already_cached_hashes) > full_pages:
            raise ValueError(
                f"already_cached_hashes has {len(already_cached_hashes)} entries but only {full_pages} full pages exist"
            )
        if tuple(hashes[: len(already_cached_hashes)]) != tuple(already_cached_hashes):
            raise ValueError("already_cached_hashes does not match a prefix of this turn's page hashes")

        if aligned:
            aligned_snap = aligned_boundary_snapshot
            if aligned_snap is None and boundary_snapshot is not None and boundary_snapshot.boundary_tokens == total:
                aligned_snap = boundary_snapshot
        else:
            aligned_snap = aligned_boundary_snapshot

        comp_memo: dict[int, BoundarySnapshot | CompactBoundarySnapshotV3] = {}
        comp_boundary = self._maybe_compact_boundary(boundary_snapshot, _memo=comp_memo)
        comp_aligned = self._maybe_compact_boundary(aligned_snap, _memo=comp_memo)
        comp_tail = self._maybe_compact_tail(tail_snapshot, _memo=comp_memo)

        canon_pages: list[int] = []
        reclaimed: list[int] = []
        newly_pinned_hashes: list[bytes] = []
        new_entries: list[bytes] = []
        key = _token_hash(tokens)
        parked_added = False
        with self._lock:
            try:
                self._expire_parked()
                canon_pages.extend(self._entries[h].phys_page for h in already_cached_hashes)
                for i in range(len(already_cached_hashes), full_pages):
                    parent = hashes[i - 1] if i > 0 else None
                    snap = comp_aligned if i == full_pages - 1 else None
                    canon, deduped = self.insert_or_pin_page(
                        parent, hashes[i], page_table[i], snapshot=snap  # type: ignore[arg-type]
                    )
                    newly_pinned_hashes.append(hashes[i])
                    if not deduped:
                        new_entries.append(hashes[i])
                    canon_pages.append(int(canon))
                    if deduped and canon != page_table[i]:
                        reclaimed.append(page_table[i])

                existing = self._parked.get(key)
                if existing is not None:
                    self._unpin_hashes_locked(existing.page_hashes, parked=True)
                    self._parked_tail_bytes -= existing.nbytes
                    del self._parked[key]

                now = float(self._clock())
                eff_finish = (str(finish_reason or "stop").strip().lower()) or "stop"
                if tool_think_deadline is not None:
                    eff_deadline = max(0.0, float(tool_think_deadline))
                elif self._think_time_predictor is not None:
                    s_key = session_key or (f"turn:{key.hex()[:16]}")
                    obs_fn = getattr(
                        self._think_time_predictor, "observe_completed_turn_and_deadline", None
                    )
                    if callable(obs_fn):
                        _, _, eff_deadline = obs_fn(
                            s_key,
                            tenant_id=tenant_id,
                            assistant_tool_names=assistant_tool_names,
                            finish_reason=eff_finish,
                            page_hashes=hashes,
                        )
                    else:
                        ttl_fn = getattr(
                            self._think_time_predictor, "compute_soft_retention_ttl_s", None
                        )
                        ttl_s = (
                            float(
                                ttl_fn(
                                    tenant_id=tenant_id,
                                    assistant_tool_names=assistant_tool_names,
                                    finish_reason=eff_finish,
                                )
                            )
                            if callable(ttl_fn)
                            else 0.0
                        )
                        eff_deadline = (now + ttl_s) if ttl_s > 0.0 else 0.0
                else:
                    eff_deadline = 0.0
                entry = ParkedTurnEntry(
                    key=key,
                    page_hashes=tuple(hashes),
                    phys_pages=tuple(canon_pages),
                    total_tokens=total,
                    full_pages=full_pages,
                    tail_tokens=tuple(tokens[full_pages * page_size :]),
                    tail_len=tail_len,
                    boundary_snapshot=comp_boundary,  # type: ignore[arg-type]
                    aligned_boundary_snapshot=comp_aligned,  # type: ignore[arg-type]
                    tail_snapshot=comp_tail,
                    created_at=now,
                    last_access=now,
                    finish_reason=eff_finish,
                    tool_think_deadline=eff_deadline,
                )
                self._parked[key] = entry
                self._parked_tail_bytes += entry.nbytes
                self._pin_hashes_locked(entry.page_hashes, parked=True)
                if hashes:
                    self._set_turn_think_window_locked(
                        hashes, deadline=eff_deadline, finish_reason=eff_finish
                    )
                parked_added = True
                self._enforce_parked_budget(now)
                if release_caller_pins and hashes:
                    self.release_pages(hashes)
            except Exception:
                if parked_added and key in self._parked:
                    self._unpark_entry_locked(key)
                self.release_pages(newly_pinned_hashes)
                # Return ownership of newly inserted device pages to the caller.
                for h in reversed(new_entries):
                    entry = self._entries.pop(h)
                    self._detach_snapshot_locked(entry)
                    self._phys_to_hash.pop(entry.phys_page)
                    self._entry_seq.pop(h, None)
                    self._unqueue_leaf_locked(h)
                    if entry.parent_hash is not None:
                        parent = self._entries[entry.parent_hash]
                        parent.children.discard(h)
                        if parent.refcount == 0 and not parent.children:
                            self._enqueue_evictable_leaf_locked(parent)
                raise
            if self._radix is not None:
                try:
                    if comp_boundary is not None and (aligned or comp_tail is not None):
                        if getattr(comp_boundary, "boundary_tokens", total) == total:
                            self._radix.insert_branch_point(
                                tokens,
                                boundary_snapshot=comp_boundary,
                                tail_snapshot=comp_tail,
                            )
                    elif comp_aligned is not None and full_pages > 0:
                        self._radix.insert_branch_point(
                            tokens[: full_pages * page_size],
                            boundary_snapshot=comp_aligned,
                            tail_snapshot=None,
                        )
                except Exception as exc:
                    print(
                        f"[prefix_cache] radix insert_branch_point failed: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )

        private_tail = [int(p) for p in page_table[full_pages:expected_pages]]
        return reclaimed, private_tail

    def insert_subpage_branch(
        self,
        token_ids: Sequence[int],
        page_table: Sequence[int],
        *,
        already_cached_hashes: Sequence[bytes] = (),
        boundary_snapshot: BoundarySnapshot | None,
        tail_snapshot: "SubPageTailSnapshot | None" = None,
    ) -> list[int]:
        """Register an unpinned mid-page branch point in the radix sub-page cache for COW sibling forks."""
        tokens = list(token_ids)
        total = len(tokens)
        if total == 0:
            raise ValueError("token_ids must be non-empty")
        page_size = self.page_size
        full_pages = total // page_size
        hashes = compute_page_hashes(tokens, page_size=page_size)
        reclaimed: list[int] = []
        comp_memo: dict[int, BoundarySnapshot | CompactBoundarySnapshotV3] = {}
        comp_boundary = self._maybe_compact_boundary(boundary_snapshot, _memo=comp_memo)
        comp_tail = self._maybe_compact_tail(tail_snapshot, _memo=comp_memo)
        with self._lock:
            for i in range(len(already_cached_hashes), full_pages):
                parent = hashes[i - 1] if i > 0 else None
                canon, deduped = self.insert_or_pin_page(parent, hashes[i], page_table[i], snapshot=None)
                self.release_pages([hashes[i]])
                if deduped and canon != page_table[i]:
                    reclaimed.append(int(page_table[i]))
            if self._radix is not None:
                self._radix.insert_branch_point(
                    tokens,
                    boundary_snapshot=comp_boundary,
                    tail_snapshot=comp_tail,
                )
        return reclaimed

    def _expire_parked(self, now: float | None = None) -> int:
        if self.park_ttl_s is None:
            return 0
        now = float(self._clock() if now is None else now)
        expired = [k for k, e in self._parked.items() if now - e.created_at > self.park_ttl_s]
        for k in list(expired):
            self._unpark_entry_locked(k)
            self._parked_evictions += 1
        return len(expired)

    def _entry_utility(self, entry: ParkedTurnEntry, now: float) -> float:
        age = max(0.0, now - entry.last_access)
        # Laplace-smooth hits (+1.0) so freshly parked turns survive tool-execution pauses
        # instead of being immediately evicted (`utility == 0.0`) ahead of stale 1-hit turns.
        return compute_entry_utility(
            hits=float(entry.hits) + 1.0,
            total_tokens=entry.total_tokens,
            nbytes=max(1, entry.nbytes),
            age_s=age,
        )

    def _parked_eviction_sort_key(self, entry: ParkedTurnEntry, now: float) -> tuple[int, float, float]:
        """Continuum / MARCONI parked-turn victim key: terminal/expired turns BEFORE active tool pauses."""
        in_think_window = 1 if entry.tool_think_deadline > now else 0
        return (
            in_think_window,
            entry.tool_think_deadline if in_think_window else 0.0,
            self._entry_utility(entry, now),
        )

    def _select_parked_victim_key_locked(self, now: float) -> bytes:
        return min(self._parked, key=lambda k: self._parked_eviction_sort_key(self._parked[k], now))

    def _enforce_parked_budget(self, now: float) -> None:
        while self._parked and (
            len(self._parked) > self.max_parked_turns
            or self._parked_tail_bytes > self.max_parked_tail_bytes
        ):
            victim_key = self._select_parked_victim_key_locked(now)
            self._unpark_entry_locked(victim_key)
            self._parked_evictions += 1

    def parked_turn_count(self) -> int:
        with self._lock:
            return len(self._parked)

    def parked_tail_bytes(self) -> int:
        with self._lock:
            return self._parked_tail_bytes

    def unpark(self, token_ids: Sequence[int]) -> bool:
        """Drop the parked turn for `token_ids` (if any). Returns True when one was dropped."""
        with self._lock:
            key = _token_hash(token_ids)
            return self._unpark_entry_locked(key) is not None

    # ------------------------------------------------------------------ #
    # Unified matching
    # ------------------------------------------------------------------ #
    def _pin_matches(
        self,
        pin: PinnedPrefix,
        cand_hashes: Sequence[bytes],
        prompt_tokens: Sequence[int],
    ) -> bool:
        """O(pages + tail) pinned-prefix match avoiding full-prompt Python tuple copies."""
        n_pages = len(pin.page_hashes)
        if n_pages > 0:
            if len(cand_hashes) < n_pages:
                return False
            # Reject mismatched rolling hashes in O(1) at the boundary (strongest collision-free check),
            # then verify the page chain and only the sub-page tail (< page_size ints).
            if cand_hashes[n_pages - 1] != pin.page_hashes[n_pages - 1]:
                return False
            for i in range(n_pages - 1):
                if cand_hashes[i] != pin.page_hashes[i]:
                    return False
            tail_start = n_pages * self.page_size
            if tail_start >= pin.total_tokens:
                return True
            tail_len = pin.total_tokens - tail_start
            pin_tail = pin.tokens[tail_start:]
            for j in range(tail_len):
                if int(prompt_tokens[tail_start + j]) != pin_tail[j]:
                    return False
            return True
        # Sub-page pin (< page_size tokens): short direct comparison.
        for j in range(pin.total_tokens):
            if int(prompt_tokens[j]) != pin.tokens[j]:
                return False
        return True

    def estimate_parked_match_tokens(
        self,
        prompt_tokens: Sequence[int],
        *,
        precomputed_hashes: Sequence[bytes] | None = None,
    ) -> int:
        """Fast, read-only lookup returning longest parked or pinned match (0 if none).

        Has zero mutation, zero LRU/stats side effects, and acquires `self._lock` briefly
        so admission/scheduling paths can identify warm parked turns without cold-prefill stalls.
        """
        n = len(prompt_tokens)
        if n <= 1:
            return 0
        page_size = self.page_size
        with self._lock:
            if not self._parked and not self._pinned_prefixes:
                return 0
            max_parked_full = max((e.full_pages for e in self._parked.values()), default=0)
            max_pin_full = max((len(p.page_hashes) for p in self._pinned_prefixes.values()), default=0)
            max_full = max(max_parked_full, max_pin_full)
        need_pages = min(n // page_size, max_full)
        if precomputed_hashes is not None and len(precomputed_hashes) >= need_pages:
            cand_hashes: Sequence[bytes] = precomputed_hashes[:need_pages]
        elif need_pages > 0:
            cand_hashes = compute_page_hashes(prompt_tokens[: need_pages * page_size], page_size=page_size)
        else:
            cand_hashes = ()
        now = float(self._clock())
        best = 0
        with self._lock:
            ttl = self.park_ttl_s
            for entry in self._parked.values():
                if ttl is not None and (now - entry.created_at) > ttl:
                    continue
                matched = self._parked_match_len(entry, cand_hashes, prompt_tokens, n)
                if matched is None or matched <= best:
                    continue
                if self._parked_boundary_for(entry, matched, n) is None:
                    continue
                req_pages = matched // page_size
                if not all(h in self._entries for h in entry.page_hashes[:req_pages]):
                    continue
                best = matched
            for pin in self._pinned_prefixes.values():
                if not best < pin.total_tokens < n:
                    continue
                if not self._pin_matches(pin, cand_hashes, prompt_tokens):
                    continue
                if not all(h in self._entries for h in pin.page_hashes):
                    continue
                boundary = pin.tail_snapshot.boundary_snapshot if pin.tail_snapshot is not None else None
                if boundary is None and pin.page_hashes:
                    boundary = self._entries[pin.page_hashes[-1]].snapshot
                if boundary is not None:
                    best = pin.total_tokens
        return best

    def match_prompt(
        self,
        token_ids: Sequence[int],
        *,
        precomputed_hashes: Sequence[bytes] | None = None,
    ) -> ParkedTurnMatch:
        """Return the longest match (parked turn > pinned sub-page > page prefix)."""
        tokens = list(token_ids)
        n = len(tokens)
        if n == 0:
            return ParkedTurnMatch(0, 0, [], [], None, None, "miss")

        page_size = self.page_size
        num_full_pages = n // page_size
        if precomputed_hashes is not None and len(precomputed_hashes) >= num_full_pages:
            cand_hashes = list(precomputed_hashes[:num_full_pages])
        else:
            cand_hashes = compute_page_hashes(tokens, page_size=page_size) if num_full_pages > 0 else []
        now = float(self._clock())

        with self._lock:
            self._expire_parked(now)
            # Priority: parked=4 > pinned=3 > page=2 > radix=1 (strictly longer token match always wins)
            best: tuple[int, int] | None = None
            best_match: ParkedTurnMatch | None = None
            best_parked: ParkedTurnEntry | None = None
            best_pinned: PinnedPrefix | None = None

            # 1) Parked turns
            for entry in self._parked.values():
                matched = self._parked_match_len(entry, cand_hashes, tokens, n)
                if matched is None or matched <= 0:
                    continue
                b_snap = self._parked_boundary_for(entry, matched, n)
                if b_snap is None:
                    continue
                cand = (matched, 4)
                if best is None or cand > best:
                    page_hashes = list(entry.page_hashes[: matched // page_size])
                    phys = [
                        e.phys_page for h in page_hashes if (e := self._entries.get(h)) is not None
                    ]
                    if len(phys) != len(page_hashes):
                        continue
                    best = cand
                    best_parked = entry
                    best_pinned = None
                    best_match = ParkedTurnMatch(
                        matched_tokens=matched,
                        matched_pages=len(page_hashes),
                        page_hashes=page_hashes,
                        phys_pages=phys,
                        boundary_snapshot=b_snap,
                        tail_snapshot=entry.tail_snapshot if (matched == entry.total_tokens) else None,
                        source="parked_turn",
                    )

            # 2) Pinned sub-page prefixes
            for pin in self._pinned_prefixes.values():
                if pin.total_tokens >= n:
                    continue
                if not self._pin_matches(pin, cand_hashes, tokens):
                    continue
                matched = pin.total_tokens
                cand = (matched, 3)
                if best is None or cand > best:
                    boundary = pin.tail_snapshot.boundary_snapshot if pin.tail_snapshot is not None else None
                    if boundary is None and pin.page_hashes:
                        last = self._entries.get(pin.page_hashes[-1])
                        boundary = last.snapshot if last is not None else None
                    phys = [
                        e.phys_page for h in pin.page_hashes if (e := self._entries.get(h)) is not None
                    ]
                    # Like every other source, a match must be resumable: without its
                    # boundary state or all its pages the caller would cold-prefill and
                    # the pins taken below would never be released.
                    if boundary is None or len(phys) != len(pin.page_hashes):
                        continue
                    best = cand
                    best_parked = None
                    best_pinned = pin
                    best_match = ParkedTurnMatch(
                        matched_tokens=matched,
                        matched_pages=len(pin.page_hashes),
                        page_hashes=list(pin.page_hashes),
                        phys_pages=phys,
                        boundary_snapshot=boundary,
                        tail_snapshot=pin.tail_snapshot,
                        source="pinned_subpage",
                    )

            # 3) Page-aligned prefix match
            page_match = self._page_prefix_candidate(cand_hashes, n)
            if page_match is not None:
                matched, chain, snap = page_match
                cand = (matched, 2)
                if best is None or cand > best:
                    best = cand
                    best_parked = None
                    best_pinned = None
                    best_match = ParkedTurnMatch(
                        matched_tokens=matched,
                        matched_pages=len(chain),
                        page_hashes=[e.page_hash for e in chain],
                        phys_pages=[e.phys_page for e in chain],
                        boundary_snapshot=snap,
                        tail_snapshot=None,
                        source="page_prefix",
                    )

            # 4) Radix sub-page prefix tree (unpinned mid-page COW sibling forks)
            if self._radix is not None:
                rm = self._radix.match_longest_resumable(tokens)
                if rm.matched_tokens > 0 and rm.boundary_snapshot is not None:
                    cand = (rm.matched_tokens, 1)
                    if best is None or cand > best:
                        phys = [
                            e.phys_page for h in rm.page_hashes if (e := self._entries.get(h)) is not None
                        ]
                        if len(phys) == len(rm.page_hashes):
                            best = cand
                            best_parked = None
                            best_pinned = None
                            forked_tail = (
                                self._radix.fork_cow_tail_snapshot(rm.tail_snapshot)
                                if rm.tail_snapshot is not None
                                else None
                            )
                            best_match = ParkedTurnMatch(
                                matched_tokens=rm.matched_tokens,
                                matched_pages=rm.matched_pages,
                                page_hashes=rm.page_hashes,
                                phys_pages=phys,
                                boundary_snapshot=rm.boundary_snapshot,
                                tail_snapshot=forked_tail,
                                source="radix_subpage",
                            )

            if best_match is None:
                self._misses += 1
                return ParkedTurnMatch(0, 0, [], [], None, None, "miss")

            # Pin matched pages so callers can release them via `release_pages`.
            for h in best_match.page_hashes:
                self._pin_page_hash_locked(h)

            self._hits += 1
            self._matched_tokens_total += best_match.matched_tokens
            self._page_hits_update(best_match.page_hashes)
            if best_match.source == "parked_turn":
                if best_parked is not None:
                    self._parked_hits += 1
                    best_parked.hits += 1
                    best_parked.last_access = now
            elif best_match.source == "pinned_subpage":
                if best_pinned is not None:
                    best_pinned.hits += 1
            elif best_match.source == "radix_subpage":
                self._radix_hits += 1
        # Materialize any compacted snapshots outside the cache lock so concurrent lookups never block.
        dec_memo: dict[int, BoundarySnapshot] = {}
        bs_out = best_match.boundary_snapshot
        if bs_out is not None and not isinstance(bs_out, BoundarySnapshot):
            dec_bs = decompress_boundary_snapshot(bs_out)
            dec_memo[id(bs_out)] = dec_bs
            bs_out = dec_bs
        ts_out = best_match.tail_snapshot
        if ts_out is not None and not isinstance(ts_out.boundary_snapshot, BoundarySnapshot):
            ts_out = ts_out.decompressed(_memo=dec_memo)
        if bs_out is not best_match.boundary_snapshot or ts_out is not best_match.tail_snapshot:
            return ParkedTurnMatch(
                matched_tokens=best_match.matched_tokens,
                matched_pages=best_match.matched_pages,
                page_hashes=best_match.page_hashes,
                phys_pages=best_match.phys_pages,
                boundary_snapshot=bs_out,
                tail_snapshot=ts_out,
                source=best_match.source,
            )
        return best_match

    def _pin_page_hash_locked(self, h: bytes) -> None:
        entry = self._entries.get(h)
        if entry is None:
            return
        if entry.refcount == 0:
            self._pinned_pages += 1
            self._unqueue_leaf_locked(h)
        entry.refcount += 1
        now = float(self._clock())
        entry.last_access = now
        self._entry_seq[h] = self._next_access_seq_locked()

    def _page_hits_update(self, hashes: Sequence[bytes]) -> None:
        for h in hashes:
            self._page_hits[h] = self._page_hits.get(h, 0) + 1
            ent = self._entries.get(h)
            if ent is not None:
                ent.session_hit_count += 1

    def _page_prefix_candidate(
        self, cand_hashes: list[bytes], n: int
    ) -> tuple[int, list[PrefixCacheEntry], Optional[BoundarySnapshot]] | None:
        page_size = self.page_size
        max_pages = (n - 1) // page_size if n > page_size else 0
        if max_pages <= 0:
            return None
        chain: list[PrefixCacheEntry] = []
        best_len = 0
        expected: Optional[bytes] = None
        for idx, h in enumerate(cand_hashes[:max_pages]):
            entry = self._entries.get(h)
            if entry is None or entry.parent_hash != expected:
                break
            chain.append(entry)
            if entry.snapshot is not None:
                best_len = idx + 1
            expected = h
        if best_len <= 0:
            return None
        return best_len * page_size, chain[:best_len], chain[best_len - 1].snapshot

    @property
    def evictable_page_count(self) -> int:
        """Count cached pages reclaimable under HBM3 pressure (unpinned + parked-only pages)."""
        with self._lock:
            return sum(
                1
                for h, entry in self._entries.items()
                if entry.refcount <= self._parked_page_counts.get(h, 0)
            )

    def evict_pages_with_meta(
        self,
        num_needed: int,
        *,
        max_last_access: Optional[float] = None,
        allow_think_window_eviction: bool = True,
    ) -> list[tuple[bytes, int, Optional[BoundarySnapshot], int, Optional[bytes]]]:
        """Evict up to `num_needed` pages with metadata in KVFlow / Continuum cost-aware order.

        Eviction order:
          1. Unpinned terminal `stop` and expired soft-TTL leaves (unshared before shared).
          2. Expired and terminal `stop` parked turns (unparked lowest MARCONI utility first).
          3. Active tool-call think-window leaves and parked turns ONLY when nothing else
             can satisfy `num_needed` (so allocations NEVER starve!).

        Active sessions and explicitly pinned system prefixes (`pin_prefix`) are never evicted.
        When `max_last_access` is given (idle TTL offload), only already-unreferenced idle leaves
        with `last_access <= max_last_access` are evicted; active think-window leaves and
        non-expired parked turns stay intact. Any compacted `BoundarySnapshot` is decompressed
        outside `self._lock` before returning so Tier-2 / NVMe mirrors always receive lossless
        `BoundarySnapshot` payloads.
        """
        target = int(num_needed)
        if target <= 0:
            return []
        with self._lock:
            # Pass 1: Evict unpinned terminal `stop` / expired soft-TTL leaves first.
            evicted = super().evict_pages_with_meta(
                target,
                max_last_access=max_last_access,
                allow_think_window_eviction=False,
            )
            if max_last_access is None and len(evicted) < target:
                now = float(self._clock())
                # Pass 2: Expire TTL parked turns and unpark expired/terminal `stop` parked turns
                # BEFORE touching any leaf inside an active tool-call think-time window.
                if self._parked:
                    self._expire_parked(now)
                    if len(evicted) < target:
                        evicted.extend(
                            super().evict_pages_with_meta(
                                target - len(evicted),
                                allow_think_window_eviction=False,
                            )
                        )
                    while len(evicted) < target and self._parked:
                        victim_key = self._select_parked_victim_key_locked(now)
                        if self._parked[victim_key].tool_think_deadline > now:
                            break
                        self._unpark_entry_locked(victim_key)
                        self._parked_evictions += 1
                        more = super().evict_pages_with_meta(
                            target - len(evicted),
                            allow_think_window_eviction=False,
                        )
                        if more:
                            evicted.extend(more)
                # Pass 3: Anti-starvation fallback — if only active think-window leaves/turns remain,
                # evict soonest-expiring think-window leaves, then soonest-expiring parked turns.
                if allow_think_window_eviction and len(evicted) < target:
                    more_think = super().evict_pages_with_meta(
                        target - len(evicted),
                        allow_think_window_eviction=True,
                    )
                    if more_think:
                        evicted.extend(more_think)
                    while len(evicted) < target and self._parked:
                        victim_key = self._select_parked_victim_key_locked(now)
                        self._unpark_entry_locked(victim_key)
                        self._parked_evictions += 1
                        more = super().evict_pages_with_meta(
                            target - len(evicted),
                            allow_think_window_eviction=True,
                        )
                        if more:
                            evicted.extend(more)
        # Decompress any compacted snapshots outside the cache lock for downstream Tier-2/NVMe safety.
        if self.compact_snapshots and evicted:
            out: list[tuple[bytes, int, Optional[BoundarySnapshot], int, Optional[bytes]]] = []
            for h, phys, snap, b_toks, par_h in evicted:
                if snap is not None and not isinstance(snap, BoundarySnapshot):
                    snap = decompress_boundary_snapshot(snap)
                out.append((h, phys, snap, b_toks, par_h))
            return out
        return evicted

    def evict_pages(self, num_needed: int) -> list[int]:
        """Evict up to `num_needed` pages, unparking lowest-utility completed turns if needed.

        Active sessions and explicitly pinned system prefixes (`pin_prefix`) are never evicted.
        """
        return [phys for _h, phys, _snap, _bt, _par in self.evict_pages_with_meta(num_needed)]

    def clear(self, *, force: bool = False) -> list[int]:
        """Clear cache entries, automatically unparking idle parked turns first."""
        with self._lock:
            for k in list(self._parked):
                self._unpark_entry_locked(k)
            if force:
                for k in list(self._pinned_prefixes):
                    self._unpin_prefix_locked(k)
            if self._radix is not None:
                from models.inkling2_small.serving.radix_subpage_cache import RadixSubPagePrefixTreeV3

                self._radix = RadixSubPagePrefixTreeV3(
                    page_size=self.page_size,
                    max_nodes=self._max_radix_nodes,
                    max_bytes=self._max_radix_bytes,
                    compact_min_bytes=(self.compact_min_bytes if self.compact_snapshots else 1 << 60),
                    clock=self._clock,
                )
            return super().clear(force=force)

    # ------------------------------------------------------------------ #
    # Stats
    # ------------------------------------------------------------------ #
    def stats(self) -> dict[str, Any]:
        base = super().stats()
        with self._lock:
            base.update(
                {
                    "parked_turns": len(self._parked),
                    "parked_tail_bytes": self._parked_tail_bytes,
                    "parked_evictions": self._parked_evictions,
                    "parked_hits": self._parked_hits,
                    "pinned_prefixes": len(self._pinned_prefixes),
                    "pinned_pages": len(self._pinned_page_counts),
                    "zombie_snapshot_evictions": self._snapshot_zombie_evictions,
                    "reclaimed_pages_pending": len(self._reclaimed_pages),
                    "compact_snapshots": self.compact_snapshots,
                    "compacted_snapshots": self._compacted_snapshots,
                    "compacted_bytes_saved": self._compacted_bytes_saved,
                    "parked_tool_turns": sum(
                        1 for e in self._parked.values() if e.tool_think_deadline > 0.0
                    ),
                    "radix_subpage_hits": self._radix_hits,
                    "radix_subpage": (
                        {**self._radix.stats(), "enabled": True}
                        if self._radix is not None
                        else {"enabled": False}
                    ),
                }
            )
        return base


# --------------------------------------------------------------------------- #
# Hybrid-INT4 (near SWA) async boundary snapshot extractor
# --------------------------------------------------------------------------- #
def _slice_near_core(gkv: Any, slot_id: jax.Array) -> tuple[jax.Array, ...]:
    if getattr(gkv, "near_k_ring", None) is None:
        raise ValueError("GlobalKVPoolV3 has no near_* tensors; not a hybrid_int4 pool")
    sid = jnp.asarray(slot_id, dtype=jnp.int32)
    has_chip_axis = gkv.near_k_ring.ndim >= 6
    ax = 2 if has_chip_axis else 1
    pos_ax = 1 if has_chip_axis else 0
    return (
        jax.lax.dynamic_index_in_dim(gkv.near_k_ring, sid, axis=ax, keepdims=False),
        jax.lax.dynamic_index_in_dim(gkv.near_v_ring, sid, axis=ax, keepdims=False),
        jax.lax.dynamic_index_in_dim(gkv.near_k_sc, sid, axis=ax, keepdims=False),
        jax.lax.dynamic_index_in_dim(gkv.near_v_sc, sid, axis=ax, keepdims=False),
        jax.lax.dynamic_index_in_dim(gkv.near_ring_pos, sid, axis=pos_ax, keepdims=False),
    )


def build_hybrid_extract_slot_boundary_tuple_fn(
    mesh: Mesh | None = None,
    *,
    gkv: Any | None = None,
) -> Callable[..., Any]:
    """Like `build_extract_slot_boundary_tuple_fn`, but also slices the 5 `hybrid_int4` near-ring tensors.

    Returns `extract(slots, dkv, slot_id, *, gkv=None)`:
      - when the pool (`gkv` arg or the `gkv` passed at build time) exposes `near_k_ring`,
        a single fused `jax.jit(jax.shard_map(...))` dispatch slices `(swa_5 + near_5, conv_4,
        dspark_7)` together;
      - otherwise it transparently falls back to the base extractor.

    Usable as the `extract_fn` for `AsyncBoundarySnapshotter` via a small closure:
    ``AsyncBoundarySnapshotter(cache, extract_fn=lambda s, d, sid: extract(s, d, sid, gkv=self.gkv))``.
    """
    base = build_extract_slot_boundary_tuple_fn(mesh)

    if mesh is None:

        @jax.jit
        def _fused(slots, dkv, g, slot_id):
            swa, conv = _slice_slot_states_core(slots, slot_id)
            dkv_out = _slice_dkv_states_core(dkv, slot_id)
            near = _slice_near_core(g, slot_id)
            return swa + near, conv, dkv_out

        def extract(slots, dkv, slot_id, *, gkv: Any | None = None):
            g = gkv if gkv is not None else gkv_default
            if g is None or getattr(g, "near_k_ring", None) is None:
                return base(slots, dkv, slot_id)
            return _fused(slots, dkv, g, jnp.asarray(slot_id, dtype=jnp.int32))

    else:

        def _body_with_dkv(slots, dkv, g, slot_id):
            s = jax.tree.map(lambda a: a[0], slots)
            d = jax.tree.map(lambda a: a[0], dkv)
            gg = jax.tree.map(lambda a: a[0], g)
            swa, conv = _slice_slot_states_core(s, slot_id)
            dkv_out = _slice_dkv_states_core(d, slot_id)
            near = _slice_near_core(gg, slot_id)
            add = lambda t: jax.tree.map(lambda a: a[None, ...], t)
            return add(swa + near), add(conv), add(dkv_out)

        def _body_no_dkv(slots, g, slot_id):
            s = jax.tree.map(lambda a: a[0], slots)
            gg = jax.tree.map(lambda a: a[0], g)
            swa, conv = _slice_slot_states_core(s, slot_id)
            near = _slice_near_core(gg, slot_id)
            add = lambda t: jax.tree.map(lambda a: a[None, ...], t)
            return add(swa + near), add(conv), None

        jit_with = jax.jit(
            jax.shard_map(
                _body_with_dkv,
                mesh=mesh,
                in_specs=(P("tp"), P("tp"), P("tp"), P()),
                out_specs=(P("tp"), P("tp"), P("tp")),
                check_vma=False,
            )
        )
        jit_without = jax.jit(
            jax.shard_map(
                _body_no_dkv,
                mesh=mesh,
                in_specs=(P("tp"), P("tp"), P()),
                out_specs=(P("tp"), P("tp"), P()),
                check_vma=False,
            )
        )

        def extract(slots, dkv, slot_id, *, gkv: Any | None = None):
            g = gkv if gkv is not None else gkv_default
            if g is None or getattr(g, "near_k_ring", None) is None:
                return base(slots, dkv, slot_id)
            sid = jnp.asarray(slot_id, dtype=jnp.int32)
            if dkv is not None:
                return jit_with(slots, dkv, g, sid)
            return jit_without(slots, g, sid)

    gkv_default = gkv
    return extract


# --------------------------------------------------------------------------- #
# HiCache Asynchronous Write-Through DDR5 Mirror Worker
# --------------------------------------------------------------------------- #
@dataclass
class WriteThroughMirrorJob:
    """One detached device KV page slice queued for asynchronous Tier-2 Host DDR5 backup."""

    page_hash: bytes
    device_page: Any
    snapshot: Any = None
    boundary_tokens: int = 0
    pinned: bool = False
    demote_after_store: bool = False
    is_host_ready: bool = False


class AsyncWriteThroughMirrorWorker:
    """Bounded background D2H write-through worker backing full KV pages up to Host DDR5.

    Design invariants:
      1. **Zero `_exec_lock` hold for host transfers**: callers invoke `submit_page` with a
         lightweight device-slice extractor (`_extract_tier_page_dev`) that allocates a detached
         per-page TPU slice in stream order and kicks `.copy_to_host_async()`, then returns
         immediately. The worker thread runs `jax.device_get` -> `normalize_page` ->
         `tiered_kv.insert_page` completely outside the engine execution lock.
      2. **Zero-drop eviction handoff**: if a page is evicted from HBM while its write-through
         transfer is still in flight, `mark_evicted_if_inflight` attaches its latest boundary
         snapshot and instructs the worker to `demote_to_host` right after storing (0 extra D2H).
      3. **Bounded HBM & DDR5 backpressure**: caps pending slices at `max_pending` and skips
         extraction when `tiered_kv.host_pool` has no remaining free DDR5 slots.
    """

    def __init__(
        self,
        tiered_kv: Any,
        *,
        store_host_mirror_fn: Callable[..., Any],
        prefix_cache: Optional[V3PagePrefixCache] = None,
        max_pending: int = 32,
        device_get_fn: Optional[Callable[[Any], Any]] = None,
        before_device_get_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        if int(max_pending) < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending}")
        self._tiered_kv = tiered_kv
        self._store_host_mirror_fn = store_host_mirror_fn
        self._prefix_cache = prefix_cache
        self.max_pending = int(max_pending)
        self._device_get = device_get_fn if device_get_fn is not None else jax.device_get
        self._before_device_get_hook = before_device_get_hook

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque[Optional[WriteThroughMirrorJob]] = deque()
        self._inflight: dict[bytes, WriteThroughMirrorJob] = {}
        self._submitted_seq: int = 0
        self._completed_seq: int = 0
        self._stored_count: int = 0
        self._deduped_count: int = 0
        self._already_mirrored_count: int = 0
        self._demoted_after_store_count: int = 0
        self._dropped_queue_full_count: int = 0
        self._dropped_host_full_count: int = 0
        self._errors: int = 0
        self._last_error: Optional[BaseException] = None
        self._closed: bool = False

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="tpu-hicache-write-through",
            daemon=True,
        )
        self._worker.start()

    @staticmethod
    def _kick_async_d2h(tree: Any) -> None:
        if tree is None:
            return
        if isinstance(tree, (tuple, list)):
            for item in tree:
                AsyncWriteThroughMirrorWorker._kick_async_d2h(item)
            return
        fn = getattr(tree, "copy_to_host_async", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    def _has_free_host_capacity_locked(self) -> bool:
        host_pool = getattr(self._tiered_kv, "host_pool", None)
        if host_pool is None or not hasattr(host_pool, "num_free"):
            return True
        tier_q = getattr(self._tiered_kv, "_queue", ())
        pending_tier = len(tier_q) if isinstance(tier_q, (list, tuple, deque)) else 0
        avail = int(host_pool.num_free) - len(self._inflight) - pending_tier
        return avail > 0

    def submit_page(
        self,
        page_hash: bytes,
        extract_or_dev_page: Any,
        *,
        snapshot: Any = None,
        boundary_tokens: int = 0,
        pinned: bool = False,
        demote_after_store: bool = False,
        is_host_ready: bool = False,
        block: bool = False,
        timeout_s: Optional[float] = 0.0,
    ) -> bool:
        """Enqueue a full KV page for background D2H backup. Returns True if covered/queued."""
        if not isinstance(page_hash, bytes) or not page_hash:
            raise ValueError("page_hash must be non-empty bytes")

        # 1. Fast path: already in flight -> merge metadata without re-extracting.
        with self._cond:
            if self._closed:
                return False
            existing = self._inflight.get(page_hash)
            if existing is not None:
                if snapshot is not None and existing.snapshot is None:
                    existing.snapshot = snapshot
                    if boundary_tokens > 0:
                        existing.boundary_tokens = int(boundary_tokens)
                existing.pinned = existing.pinned or bool(pinned)
                existing.demote_after_store = existing.demote_after_store or bool(demote_after_store)
                self._deduped_count += 1
                return True

        # 2. Fast path: already backed up in tiered_kv -> O(1) refresh (+ optional demote), 0 D2H.
        refresh_fn = getattr(self._tiered_kv, "refresh_resident_page", None)
        if callable(refresh_fn):
            snap_ref = (
                decompress_boundary_snapshot(snapshot)
                if (snapshot is not None and not isinstance(snapshot, BoundarySnapshot))
                else snapshot
            )
            if refresh_fn(
                page_hash,
                snapshot=snap_ref,
                boundary_tokens=int(boundary_tokens),
                pinned=bool(pinned),
            ):
                if demote_after_store:
                    demote_fn = getattr(self._tiered_kv, "demote_to_host", None)
                    if callable(demote_fn):
                        try:
                            demote_fn(page_hash)
                        except Exception:
                            pass
                with self._cond:
                    self._already_mirrored_count += 1
                return True

        # 3. Check bounded queue & DDR5 host capacity BEFORE slicing on device.
        eff_timeout = None if (block and timeout_s is None) else max(0.0, float(timeout_s or 0.0))
        deadline = None if eff_timeout is None else (time.monotonic() + eff_timeout)
        with self._cond:
            if self._closed:
                return False
            if page_hash in self._inflight:
                existing = self._inflight[page_hash]
                if snapshot is not None and existing.snapshot is None:
                    existing.snapshot = snapshot
                    if boundary_tokens > 0:
                        existing.boundary_tokens = int(boundary_tokens)
                existing.pinned = existing.pinned or bool(pinned)
                existing.demote_after_store = existing.demote_after_store or bool(demote_after_store)
                self._deduped_count += 1
                return True
            while len(self._queue) >= self.max_pending and not self._closed:
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        self._dropped_queue_full_count += 1
                        return False
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
            if self._closed:
                return False
            if not self._has_free_host_capacity_locked():
                self._dropped_host_full_count += 1
                return False

        # 4. Slice detached device buffer on caller stream and initiate async D2H DMA.
        dev_page = extract_or_dev_page() if callable(extract_or_dev_page) else extract_or_dev_page
        if dev_page is None:
            return False
        if not is_host_ready:
            self._kick_async_d2h(dev_page)

        with self._cond:
            if self._closed:
                return False
            existing = self._inflight.get(page_hash)
            if existing is not None:
                if snapshot is not None and existing.snapshot is None:
                    existing.snapshot = snapshot
                    if boundary_tokens > 0:
                        existing.boundary_tokens = int(boundary_tokens)
                existing.pinned = existing.pinned or bool(pinned)
                existing.demote_after_store = existing.demote_after_store or bool(demote_after_store)
                self._deduped_count += 1
                return True
            job = WriteThroughMirrorJob(
                page_hash=page_hash,
                device_page=dev_page,
                snapshot=snapshot,
                boundary_tokens=int(boundary_tokens),
                pinned=bool(pinned),
                demote_after_store=bool(demote_after_store),
                is_host_ready=bool(is_host_ready),
            )
            self._inflight[page_hash] = job
            self._queue.append(job)
            self._submitted_seq += 1
            self._cond.notify_all()
            return True

    def is_inflight(self, page_hash: bytes) -> bool:
        if not page_hash:
            return False
        with self._cond:
            return page_hash in self._inflight

    def mark_evicted_if_inflight(
        self,
        page_hash: bytes,
        *,
        snapshot: Any = None,
        boundary_tokens: int = 0,
    ) -> bool:
        """If `page_hash` is already queued/in-flight, mark it for immediate host demotion after store."""
        if not page_hash:
            return False
        with self._cond:
            job = self._inflight.get(page_hash)
            if job is None:
                return False
            job.demote_after_store = True
            if snapshot is not None and job.snapshot is None:
                job.snapshot = snapshot
                bt = int(boundary_tokens) if boundary_tokens > 0 else int(
                    getattr(snapshot, "boundary_tokens", 0) or 0
                )
                if bt > 0:
                    job.boundary_tokens = bt
            return True

    def attach_snapshot_if_inflight(
        self,
        page_hash: bytes,
        snapshot: Any,
        *,
        boundary_tokens: int = 0,
    ) -> bool:
        """Attach a late-arriving `BoundarySnapshot` onto an in-flight write-through page."""
        if not page_hash or snapshot is None:
            return False
        with self._cond:
            job = self._inflight.get(page_hash)
            if job is None or job.snapshot is not None:
                return False
            job.snapshot = snapshot
            bt = int(boundary_tokens) if boundary_tokens > 0 else int(
                getattr(snapshot, "boundary_tokens", 0) or 0
            )
            if bt > 0:
                job.boundary_tokens = bt
            return True

    def wait_for_hashes(
        self,
        page_hashes: Sequence[bytes],
        *,
        timeout_s: Optional[float] = None,
    ) -> int:
        """Wait for any in-flight write-through jobs matching `page_hashes` (returns count completed)."""
        if not page_hashes:
            return 0
        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))
        with self._cond:
            targets = [h for h in page_hashes if h in self._inflight]
            if not targets:
                return 0
            target_set = set(targets)
            while not self._closed and any(h in self._inflight for h in target_set):
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
            return sum(1 for h in target_set if h not in self._inflight)

    def flush(self, timeout: Optional[float] = None) -> bool:
        """Block until all write-through mirror jobs submitted so far have completed."""
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        with self._cond:
            target = self._submitted_seq
            while self._completed_seq < target and not self._closed:
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return False
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
            return self._completed_seq >= target

    @property
    def pending_count(self) -> int:
        with self._cond:
            return max(0, self._submitted_seq - self._completed_seq)

    def stats(self) -> dict[str, Any]:
        with self._cond:
            return {
                "enabled": not self._closed,
                "max_pending": self.max_pending,
                "submitted": self._submitted_seq,
                "completed": self._completed_seq,
                "pending": max(0, self._submitted_seq - self._completed_seq),
                "inflight": len(self._inflight),
                "stored": self._stored_count,
                "deduped": self._deduped_count,
                "already_mirrored": self._already_mirrored_count,
                "demoted_after_store": self._demoted_after_store_count,
                "dropped_queue_full": self._dropped_queue_full_count,
                "dropped_host_full": self._dropped_host_full_count,
                "errors": self._errors,
            }

    def close(self, *, wait: bool = True, timeout: float = 5.0) -> None:
        if wait:
            self.flush(timeout=timeout)
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._queue.append(None)
            self._cond.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=timeout)

    def __enter__(self) -> "AsyncWriteThroughMirrorWorker":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(wait=(exc_type is None))

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                job = self._queue.popleft()
                self._cond.notify_all()
            if job is None:
                return

            finished_inflight = False
            try:
                if self._before_device_get_hook is not None:
                    self._before_device_get_hook()
                dev = job.device_page
                job.device_page = None
                host_page = dev if job.is_host_ready else self._device_get(dev)
                del dev

                with self._cond:
                    snap = job.snapshot
                    b_toks = job.boundary_tokens
                    pinned = job.pinned
                if snap is None and self._prefix_cache is not None:
                    ent = self._prefix_cache.get_entry(job.page_hash)
                    if ent is not None and ent.snapshot is not None:
                        snap = ent.snapshot
                if snap is not None and not isinstance(snap, BoundarySnapshot):
                    snap = decompress_boundary_snapshot(snap)
                if b_toks <= 0 and snap is not None:
                    b_toks = int(getattr(snap, "boundary_tokens", 0) or 0)

                self._store_host_mirror_fn(
                    job.page_hash,
                    host_page,
                    snapshot=snap,
                    boundary_tokens=b_toks,
                    pinned=pinned,
                )
                del host_page

                stored_snap = snap
                demoted_done = False
                while True:
                    with self._cond:
                        need_demote = job.demote_after_store and not demoted_done
                        late_snap = job.snapshot if (stored_snap is None and job.snapshot is not None) else None
                        late_bt = job.boundary_tokens
                        if not need_demote and late_snap is None:
                            if self._inflight.get(job.page_hash) is job:
                                self._inflight.pop(job.page_hash, None)
                            self._stored_count += 1
                            self._completed_seq += 1
                            finished_inflight = True
                            self._cond.notify_all()
                            break
                    if late_snap is not None:
                        if not isinstance(late_snap, BoundarySnapshot):
                            late_snap = decompress_boundary_snapshot(late_snap)
                        refresh_fn = getattr(self._tiered_kv, "refresh_resident_page", None)
                        if callable(refresh_fn):
                            refresh_fn(
                                job.page_hash,
                                snapshot=late_snap,
                                boundary_tokens=(
                                    late_bt
                                    if late_bt > 0
                                    else int(getattr(late_snap, "boundary_tokens", 0) or 0)
                                ),
                            )
                        stored_snap = late_snap
                    if need_demote:
                        demote_fn = getattr(self._tiered_kv, "demote_to_host", None)
                        if callable(demote_fn):
                            try:
                                demote_fn(job.page_hash)
                            except Exception:
                                pass
                        demoted_done = True
                        with self._cond:
                            self._demoted_after_store_count += 1
            except Exception as exc:
                print(
                    f"[hicache write-through] mirror failed for {job.page_hash.hex()[:16]}: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                with self._cond:
                    self._errors += 1
                    self._last_error = exc
                    if not finished_inflight:
                        if self._inflight.get(job.page_hash) is job:
                            self._inflight.pop(job.page_hash, None)
                        self._completed_seq += 1
                        finished_inflight = True
                        self._cond.notify_all()
            finally:
                if not finished_inflight:
                    with self._cond:
                        if self._inflight.get(job.page_hash) is job:
                            self._inflight.pop(job.page_hash, None)
                        self._completed_seq += 1
                        self._cond.notify_all()


__all__ = [
    "AsyncWriteThroughMirrorWorker",
    "PinnedPrefix",
    "ParkedTurnEntry",
    "ParkedTurnMatch",
    "SubPageTailSnapshot",
    "TurnAwarePrefixCacheV3",
    "WriteThroughMirrorJob",
    "build_hybrid_extract_slot_boundary_tuple_fn",
    "compute_entry_utility",
]
