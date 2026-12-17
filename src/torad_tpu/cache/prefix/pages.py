# cython: annotation_typing=False
"""Page-Aligned (1024-token) Prefix Cache for LiveTPUv3Engine (4-Chip TPU v5p-8).

Caches full `BLOCKSPEC_PAGE_SIZE = 1024` global KV physical pages across multi-turn
conversations and concurrent agents sharing a system prompt / repo context, paired with
bounded host-RAM `BoundarySnapshot`s of the recurrent non-global state required by
Inkling 2 Small + Tuned DSpark to resume bit-exact prefill at any `k * 1024` boundary:

  - Global KV pages (`LiveTPUv3Engine.gkv`): shared directly in TPU HBM3 by physical page ID
    (`phys_page`), protected via exact reference counting (`refcount > 0` = pinned by active
    sessions; `refcount == 0` = evictable via leaf-first LRU).
  - Recurrent boundary state (`BoundarySnapshot` in host RAM):
      * 40-layer SWA ring buffer (`swa_k_ring`, `swa_v_ring`, `swa_k_sc`, `swa_v_sc`, `swa_ring_pos`)
      * 48-layer ShortConv 3-tap tails (`conv_k`, `conv_v`, `conv_attn_post`, `conv_ffn_post`)
      * 5-layer Tuned DSpark context KV + recurrent hidden state (`k_ctx`, `v_ctx`, `ctx_pos`, `last_f_rnn`)
    Capped by both `max_snapshots` and `max_snapshot_bytes` using LRU eviction on host RAM
    without disturbing cached HBM3 global KV pages.

Design invariants:
  1. **Zero false collisions**: every cached page is addressed by a chained SHA-256 digest
     `SHA-256(parent_hash || little_endian_int32(page_tokens))`.
  2. **Always leaves >= 1 suffix token**: `match_prefix` caps matched pages at
     `(len(token_ids) - 1) // page_size` so the caller always executes a final target forward
     pass to produce the first output logit.
  3. **Snapshot-backed resumption**: `match_prefix` returns the longest contiguous cached page
     chain whose final page carries a `BoundarySnapshot`, pinning only those matched pages.
  4. **Prefix-closed leaf-first LRU eviction**: `evict_pages` evicts only `refcount == 0`
     leaves ordered by `(last_access, access_seq)` and promotes newly childless unpinned
     parents with their original access timestamps.
"""

from collections import OrderedDict
from dataclasses import dataclass, field, fields, is_dataclass
import hashlib
import heapq
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from torad_tpu.cache.prefix.snapshots import CompactBoundarySnapshotV3

V3_PREFIX_PAGE_SIZE: int = 1024
ROOT_PARENT_HASH: bytes = b"\x00" * 32


def estimate_payload_nbytes(payload: Any) -> int:
    """Estimate total buffer byte footprint of an arbitrary host/device snapshot payload."""
    visiting: set[int] = set()

    def _walk(obj: Any) -> int:
        if obj is None:
            return 0
        if isinstance(obj, (bytes, bytearray)):
            return len(obj)
        if isinstance(obj, memoryview):
            return int(obj.nbytes)
        if isinstance(obj, np.ndarray):
            return int(obj.nbytes)
        if not isinstance(obj, type):
            nbytes_attr = getattr(obj, "nbytes", None)
            if isinstance(nbytes_attr, int):
                return nbytes_attr

        obj_id = id(obj)
        if obj_id in visiting:
            return 0

        if isinstance(obj, (tuple, list)):
            visiting.add(obj_id)
            total = 0
            for item in obj:
                total += _walk(item)
            visiting.discard(obj_id)
            return total
        if isinstance(obj, dict):
            visiting.add(obj_id)
            total = 0
            for val in obj.values():
                total += _walk(val)
            visiting.discard(obj_id)
            return total
        if is_dataclass(obj) and not isinstance(obj, type):
            visiting.add(obj_id)
            total = 0
            for f in fields(obj):
                total += _walk(getattr(obj, f.name))
            visiting.discard(obj_id)
            return total
        return 0

    return _walk(payload)


def copy_payload_to_host(payload: Any) -> Any:
    """Recursively copy array leaves (JAX/NumPy) into detached contiguous host-RAM NumPy arrays.

    Safe to call on slices of donated TPU slot buffers (`SessionSlotStatesV3`, `DSparkSlotKVStateV3`).
    Preserves `bfloat16`, `int8`, `int32`, `float32`, NamedTuples, tuples, lists, and dicts.
    """
    if payload is None or isinstance(payload, (int, float, bool, str, bytes)):
        return payload
    if isinstance(payload, bytearray):
        return bytes(payload)
    if isinstance(payload, np.ndarray):
        return np.array(payload, copy=True, order="C")
    if hasattr(payload, "__array__"):
        return np.array(payload, copy=True, order="C")
    if isinstance(payload, tuple):
        items = [copy_payload_to_host(x) for x in payload]
        if hasattr(payload, "_fields"):
            return type(payload)(*items)
        return tuple(items)
    if isinstance(payload, list):
        return [copy_payload_to_host(x) for x in payload]
    if isinstance(payload, dict):
        return {k: copy_payload_to_host(v) for k, v in payload.items()}
    return payload


def hash_page(
    parent_hash: Optional[bytes],
    page_tokens: Sequence[int],
    *,
    page_size: int = V3_PREFIX_PAGE_SIZE,
) -> bytes:
    """Compute one chained SHA-256 digest `SHA-256(parent_hash || int32_le(page_tokens))`."""
    if page_size <= 0:
        raise ValueError(f"page_size must be > 0, got {page_size}")
    if len(page_tokens) != page_size:
        raise ValueError(f"Expected exactly {page_size} tokens for one page, got {len(page_tokens)}")
    raw = np.ascontiguousarray(page_tokens, dtype="<i4")
    if raw.ndim != 1:
        raise ValueError(f"page_tokens must be 1D, got shape {raw.shape}")
    parent = ROOT_PARENT_HASH if parent_hash is None else parent_hash
    h = hashlib.sha256()
    h.update(parent)
    h.update(memoryview(raw).cast("B"))
    return h.digest()


def compute_page_hashes(
    token_ids: Sequence[int],
    *,
    page_size: int = V3_PREFIX_PAGE_SIZE,
) -> list[bytes]:
    """Compute the chained SHA-256 hashes for all `len(token_ids) // page_size` full pages."""
    if page_size <= 0:
        raise ValueError(f"page_size must be > 0, got {page_size}")
    n_full = len(token_ids) // page_size
    if n_full <= 0:
        return []
    raw = np.ascontiguousarray(token_ids[: n_full * page_size], dtype="<i4")
    if raw.ndim != 1:
        raise ValueError(f"token_ids must be 1D, got shape {raw.shape}")
    mv = memoryview(raw).cast("B")
    stride = page_size * 4
    parent = ROOT_PARENT_HASH
    out: list[bytes] = []
    for idx in range(n_full):
        h = hashlib.sha256()
        h.update(parent)
        h.update(mv[idx * stride : (idx + 1) * stride])
        parent = h.digest()
        out.append(parent)
    return out


@dataclass
class BoundarySnapshot:
    """Host-RAM snapshot of recurrent session state at an exact `k * page_size` boundary.

    Attributes:
        swa_state: Optional payload holding SWA ring buffers (`swa_k_ring`, `swa_v_ring`,
            `swa_k_sc`, `swa_v_sc`, `swa_ring_pos`).
        conv_state: Optional payload holding 48-layer ShortConv 3-tap states (`conv_k`,
            `conv_v`, `conv_attn_post`, `conv_ffn_post`).
        dspark_state: Optional payload holding 5-layer DSpark context KV & recurrent state
            (`k_ctx`, `v_ctx`, `ctx_pos`, `last_f_rnn`).
        boundary_tokens: Exact token boundary `k * page_size` at which this snapshot was taken.
        nbytes: Byte size in host RAM. If omitted (`0`), automatically computed from array/bytes
            leaves inside `swa_state`, `conv_state`, and `dspark_state`.
    """

    swa_state: Any = None
    conv_state: Any = None
    dspark_state: Any = None
    boundary_tokens: int = 0
    nbytes: int = 0

    def __post_init__(self) -> None:
        self.boundary_tokens = int(self.boundary_tokens)
        if self.boundary_tokens < 0:
            raise ValueError(f"boundary_tokens must be >= 0, got {self.boundary_tokens}")
        nbytes_val = int(self.nbytes)
        if nbytes_val < 0:
            raise ValueError(f"nbytes must be >= 0, got {nbytes_val}")
        if nbytes_val == 0:
            self.nbytes = (
                estimate_payload_nbytes(self.swa_state)
                + estimate_payload_nbytes(self.conv_state)
                + estimate_payload_nbytes(self.dspark_state)
            )
        else:
            self.nbytes = nbytes_val

    @classmethod
    def from_host_copy(
        cls,
        *,
        boundary_tokens: int,
        swa_state: Any = None,
        conv_state: Any = None,
        dspark_state: Any = None,
    ) -> "BoundarySnapshot":
        """Create a `BoundarySnapshot` by deep-copying all array leaves to detached host RAM."""
        return cls(
            swa_state=copy_payload_to_host(swa_state),
            conv_state=copy_payload_to_host(conv_state),
            dspark_state=copy_payload_to_host(dspark_state),
            boundary_tokens=boundary_tokens,
        )


# Eviction transfers the stored representation without allocating restored arrays.
StoredBoundarySnapshot = Union[BoundarySnapshot, "CompactBoundarySnapshotV3"]
EvictedPage = tuple[bytes, int, Optional[StoredBoundarySnapshot], int, Optional[bytes]]


@dataclass
class PrefixCacheEntry:
    """One cached `page_size`-token physical global KV page in the hash-chained prefix trie."""

    page_hash: bytes
    phys_page: int
    refcount: int = 0
    last_access: float = 0.0
    parent_hash: Optional[bytes] = None
    children: set[bytes] = field(default_factory=set)
    snapshot: Optional[StoredBoundarySnapshot] = None
    tool_think_deadline: float = 0.0
    inherited_think_deadline: float = 0.0
    finish_reason: str = "stop"
    session_hit_count: int = 0
    shared_branch_peak: int = 0

    @property
    def effective_think_deadline(self) -> float:
        return (
            self.tool_think_deadline
            if self.tool_think_deadline >= self.inherited_think_deadline
            else self.inherited_think_deadline
        )

    @property
    def is_shared_prefix(self) -> bool:
        return self.shared_branch_peak > 1 or len(self.children) > 1 or self.session_hit_count > 1


@dataclass
class PrefixMatch:
    """Result of matching a prompt's page-aligned prefix against `V3PagePrefixCache`."""

    matched_tokens: int
    matched_pages: int
    page_hashes: list[bytes]
    phys_pages: list[int]
    snapshot: Optional[BoundarySnapshot] = None
    first_diverging_page: Optional[int] = None


class V3PagePrefixCache:
    """Thread-safe, page-aligned (`1024`-token) prefix cache for `LiveTPUv3Engine`.

    Maps SHA-256 hash-chained full pages to physical global KV page IDs (`phys_page`) with:
      - Exact per-page reference counting (`refcount > 0` pins HBM3 pages against eviction),
      - Snapshot-aware longest prefix matching capped at `(len(token_ids) - 1) // page_size`,
      - Duplicate-page deduplication on concurrent prefills (`insert_or_pin_page`),
      - Leaf-first LRU eviction returning reclaimed `phys_page` IDs (`evict_pages`),
      - Bounded host-RAM `BoundarySnapshot` LRU cache (`max_snapshots`, `max_snapshot_bytes`).
    """

    def __init__(
        self,
        *,
        page_size: int = V3_PREFIX_PAGE_SIZE,
        max_snapshots: int = 32,
        max_snapshot_bytes: int = 4 * 1024**3,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if int(page_size) <= 0:
            raise ValueError(f"page_size must be > 0, got {page_size}")
        if int(max_snapshots) < 0:
            raise ValueError(f"max_snapshots must be >= 0, got {max_snapshots}")
        if int(max_snapshot_bytes) < 0:
            raise ValueError(f"max_snapshot_bytes must be >= 0, got {max_snapshot_bytes}")

        self.page_size: int = int(page_size)
        self.max_snapshots: int = int(max_snapshots)
        self.max_snapshot_bytes: int = int(max_snapshot_bytes)
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic

        self._lock: threading.Lock = threading.Lock()
        self._entries: dict[bytes, PrefixCacheEntry] = {}
        self._phys_to_hash: dict[int, bytes] = {}

        # Logical monotonic access sequence per entry so LRU tie-breaks deterministically
        # even when `time.monotonic()` returns identical timestamps across rapid calls.
        self._access_seq: int = 0
        self._entry_seq: dict[bytes, int] = {}

        # KVFlow / Continuum cost-aware leaf eviction heaps (all lazily invalidated by `_leaf_heap_gen`):
        #   - Tier 0 (`_leaf_heap`): unshared terminal `stop` or expired soft-TTL leaves `(last_access, seq, gen, h)`
        #   - Tier 1 (`_shared_leaf_heap`): shared (`child_count > 1` or multi-session) expired/stop leaves
        #   - Tier 2 (`_think_evict_heap`): active tool-call think-window leaves (`now < effective_think_deadline`),
        #     ordered `(shared_tier, eff_deadline, last_access, seq, gen, h)` so allocations NEVER starve.
        #   - `_think_expiry_heap`: `(eff_deadline, gen, h)` promotes expired Tier-2 leaves back to Tier 0/1 in O(log N).
        self._leaf_push_gen: int = 0
        self._leaf_heap: list[Tuple[float, int, int, bytes]] = []
        self._shared_leaf_heap: list[Tuple[float, int, int, bytes]] = []
        self._think_expiry_heap: list[Tuple[float, int, bytes]] = []
        self._think_evict_heap: list[Tuple[int, float, float, int, int, bytes]] = []
        self._leaf_heap_gen: dict[bytes, int] = {}
        self._think_leaf_hashes: set[bytes] = set()

        # Bounded host-RAM snapshot LRU: `page_hash -> snapshot.nbytes` (oldest at front).
        self._snapshot_lru: "OrderedDict[bytes, int]" = OrderedDict()
        self._snapshot_bytes: int = 0

        # Telemetry counters
        self._hits: int = 0
        self._misses: int = 0
        self._page0_misses: int = 0
        self._last_first_diverging_page: Optional[int] = None
        self._pinned_pages: int = 0
        self._evictions: int = 0
        self._stop_or_expired_evictions: int = 0
        self._think_window_forced_evictions: int = 0
        self._matched_tokens_total: int = 0
        self._deduped_inserts: int = 0
        self._demoted_pin_counts: dict[bytes, int] = {}
        self._pinned_demotions: int = 0
        self._mirrored_only_evictions: int = 0

    def compute_page_hashes(self, token_ids: Sequence[int]) -> list[bytes]:
        """Compute the chain of `len(token_ids) // page_size` full-page SHA-256 hashes."""
        return compute_page_hashes(token_ids, page_size=self.page_size)

    def _next_access_seq_locked(self) -> int:
        self._access_seq += 1
        return self._access_seq

    def _unqueue_leaf_locked(self, h: bytes) -> None:
        self._leaf_heap_gen.pop(h, None)
        self._think_leaf_hashes.discard(h)

    def _push_unprotected_leaf_locked(self, entry: PrefixCacheEntry) -> None:
        h = entry.page_hash
        self._leaf_push_gen += 1
        gen = self._leaf_push_gen
        seq = self._entry_seq.get(h, 0)
        self._leaf_heap_gen[h] = gen
        self._think_leaf_hashes.discard(h)
        target_heap = self._shared_leaf_heap if entry.is_shared_prefix else self._leaf_heap
        heapq.heappush(target_heap, (entry.last_access, seq, gen, h))
        self._maybe_compact_leaf_heaps_locked()

    def _enqueue_evictable_leaf_locked(
        self, entry: PrefixCacheEntry, *, now: Optional[float] = None
    ) -> None:
        h = entry.page_hash
        if entry.refcount != 0 or entry.children:
            self._unqueue_leaf_locked(h)
            return
        eff_deadline = entry.effective_think_deadline
        if eff_deadline > 0.0:
            cur_now = float(self._clock()) if now is None else float(now)
            if eff_deadline > cur_now:
                self._leaf_push_gen += 1
                gen = self._leaf_push_gen
                seq = self._entry_seq.get(h, 0)
                shared_tier = 1 if entry.is_shared_prefix else 0
                self._leaf_heap_gen[h] = gen
                self._think_leaf_hashes.add(h)
                heapq.heappush(self._think_expiry_heap, (eff_deadline, gen, h))
                heapq.heappush(
                    self._think_evict_heap,
                    (shared_tier, eff_deadline, entry.last_access, seq, gen, h),
                )
                self._maybe_compact_leaf_heaps_locked()
                return
        self._push_unprotected_leaf_locked(entry)

    def _maybe_compact_leaf_heaps_locked(self) -> None:
        limit = 4 * len(self._entries) + 64
        if (
            len(self._leaf_heap) > limit
            or len(self._shared_leaf_heap) > limit
            or len(self._think_expiry_heap) > limit
            or len(self._think_evict_heap) > limit
        ):
            self._compact_leaf_heap_locked()

    def _compact_leaf_heap_locked(self) -> None:
        live_unshared: list[Tuple[float, int, int, bytes]] = [
            item for item in self._leaf_heap if self._leaf_heap_gen.get(item[3]) == item[2]
        ]
        heapq.heapify(live_unshared)
        self._leaf_heap = live_unshared

        live_shared: list[Tuple[float, int, int, bytes]] = [
            item for item in self._shared_leaf_heap if self._leaf_heap_gen.get(item[3]) == item[2]
        ]
        heapq.heapify(live_shared)
        self._shared_leaf_heap = live_shared

        live_exp: list[Tuple[float, int, bytes]] = [
            item for item in self._think_expiry_heap if self._leaf_heap_gen.get(item[2]) == item[1]
        ]
        heapq.heapify(live_exp)
        self._think_expiry_heap = live_exp

        live_think: list[Tuple[int, float, float, int, int, bytes]] = [
            item for item in self._think_evict_heap if self._leaf_heap_gen.get(item[5]) == item[4]
        ]
        heapq.heapify(live_think)
        self._think_evict_heap = live_think

    def _promote_expired_think_leaves_locked(self, now: float) -> None:
        while self._think_expiry_heap:
            deadline, gen, h = self._think_expiry_heap[0]
            if self._leaf_heap_gen.get(h) != gen:
                heapq.heappop(self._think_expiry_heap)
                continue
            if deadline > now:
                break
            heapq.heappop(self._think_expiry_heap)
            self._think_leaf_hashes.discard(h)
            entry = self._entries.get(h)
            if entry is None or entry.refcount != 0 or entry.children:
                self._leaf_heap_gen.pop(h, None)
                continue
            self._push_unprotected_leaf_locked(entry)

    def _pop_from_unprotected_heap_locked(
        self,
        heap: list[Tuple[float, int, int, bytes]],
        max_last_access: Optional[float],
    ) -> Optional[PrefixCacheEntry]:
        while heap:
            last_acc, seq, gen, h = heapq.heappop(heap)
            if self._leaf_heap_gen.get(h) != gen:
                continue
            if max_last_access is not None and last_acc > max_last_access:
                heapq.heappush(heap, (last_acc, seq, gen, h))
                return None
            self._unqueue_leaf_locked(h)
            entry = self._entries.get(h)
            if entry is None or entry.refcount != 0 or entry.children:
                continue
            return entry
        return None

    def _pop_from_think_heap_locked(self) -> Optional[PrefixCacheEntry]:
        while self._think_evict_heap:
            _shared, _deadline, _last_acc, _seq, gen, h = heapq.heappop(self._think_evict_heap)
            if self._leaf_heap_gen.get(h) != gen:
                continue
            self._unqueue_leaf_locked(h)
            entry = self._entries.get(h)
            if entry is None or entry.refcount != 0 or entry.children:
                continue
            return entry
        return None

    def _set_turn_think_window_locked(
        self,
        page_hashes: Sequence[bytes],
        *,
        deadline: float,
        finish_reason: str = "stop",
    ) -> None:
        if not page_hashes:
            return
        d = max(0.0, float(deadline))
        fr = (str(finish_reason or "stop").strip().lower()) or "stop"
        now_val = float(self._clock()) if d > 0.0 else None

        deepest: Optional[PrefixCacheEntry] = None
        for h in reversed(page_hashes):
            ent = self._entries.get(h)
            if ent is not None:
                deepest = ent
                break
        if deepest is None:
            return

        deepest.finish_reason = fr
        if d > 0.0:
            if d > deepest.tool_think_deadline:
                deepest.tool_think_deadline = d
        elif not deepest.children:
            deepest.tool_think_deadline = 0.0
        if deepest.refcount == 0 and not deepest.children:
            self._enqueue_evictable_leaf_locked(deepest, now=now_val)

        par_h = deepest.parent_hash
        while par_h is not None:
            anc = self._entries.get(par_h)
            if anc is None:
                break
            child_max = 0.0
            for ch in anc.children:
                ch_ent = self._entries.get(ch)
                if ch_ent is not None:
                    ch_d = ch_ent.effective_think_deadline
                    if ch_d > child_max:
                        child_max = ch_d
            if d > 0.0:
                anc.inherited_think_deadline = max(anc.inherited_think_deadline, child_max, d)
            else:
                anc.inherited_think_deadline = child_max
                if child_max <= 0.0 and len(anc.children) <= 1 and not anc.is_shared_prefix:
                    anc.tool_think_deadline = 0.0
                    anc.finish_reason = fr
            if anc.refcount == 0 and not anc.children:
                self._enqueue_evictable_leaf_locked(anc, now=now_val)
            par_h = anc.parent_hash

    def set_turn_think_window(
        self,
        page_hashes: Sequence[bytes],
        *,
        deadline: float,
        finish_reason: str = "stop",
    ) -> None:
        """Apply a Continuum tool-call think-time deadline (or terminal stop) along a prefix chain.

        Shared internal nodes (`child_count > 1` or multi-session hit count) inherit the maximum
        active protection across their descendants.
        """
        if not page_hashes:
            return
        with self._lock:
            self._set_turn_think_window_locked(
                page_hashes, deadline=deadline, finish_reason=finish_reason
            )

    def _detach_snapshot_locked(self, entry: PrefixCacheEntry) -> None:
        old_bytes = self._snapshot_lru.pop(entry.page_hash, None)
        if old_bytes is not None:
            self._snapshot_bytes -= old_bytes
        entry.snapshot = None

    def _evict_snapshots_for_budget_locked(
        self,
        *,
        incoming_bytes: int,
        incoming_count: int,
        protect_hash: Optional[bytes] = None,
    ) -> None:
        while self._snapshot_lru and (
            len(self._snapshot_lru) + incoming_count > self.max_snapshots
            or self._snapshot_bytes + incoming_bytes > self.max_snapshot_bytes
        ):
            victim_hash: Optional[bytes] = None
            for cand_hash in self._snapshot_lru:
                if cand_hash != protect_hash:
                    victim_hash = cand_hash
                    break
            if victim_hash is None:
                break
            victim_bytes = self._snapshot_lru.pop(victim_hash)
            self._snapshot_bytes -= victim_bytes
            victim_entry = self._entries.get(victim_hash)
            if victim_entry is not None:
                victim_entry.snapshot = None

    def trim_snapshots_to_bytes(self, target_bytes: int) -> int:
        """Evict oldest cached snapshots until `_snapshot_bytes <= target_bytes`. Returns bytes freed."""
        goal = max(0, int(target_bytes))
        freed = 0
        with self._lock:
            while self._snapshot_lru and self._snapshot_bytes > goal:
                victim_hash, victim_bytes = self._snapshot_lru.popitem(last=False)
                self._snapshot_bytes = max(0, self._snapshot_bytes - victim_bytes)
                victim_entry = self._entries.get(victim_hash)
                if victim_entry is not None:
                    victim_entry.snapshot = None
                freed += int(victim_bytes)
        return freed

    def _attach_snapshot_locked(
        self,
        entry: PrefixCacheEntry,
        snapshot: BoundarySnapshot,
        *,
        overwrite: bool = False,
    ) -> bool:
        if entry.snapshot is not None and not overwrite:
            if entry.page_hash in self._snapshot_lru:
                self._snapshot_lru.move_to_end(entry.page_hash, last=True)
            return False

        snap_bytes = int(snapshot.nbytes)
        if self.max_snapshots <= 0 or snap_bytes > self.max_snapshot_bytes:
            return False

        if entry.snapshot is not None:
            self._detach_snapshot_locked(entry)

        self._evict_snapshots_for_budget_locked(
            incoming_bytes=snap_bytes,
            incoming_count=1,
            protect_hash=entry.page_hash,
        )
        if (
            len(self._snapshot_lru) + 1 > self.max_snapshots
            or self._snapshot_bytes + snap_bytes > self.max_snapshot_bytes
        ):
            return False

        entry.snapshot = snapshot
        self._snapshot_lru[entry.page_hash] = snap_bytes
        self._snapshot_bytes += snap_bytes
        return True

    def match_prefix(self, token_ids: Sequence[int]) -> PrefixMatch:
        """Find and pin the longest cached snapshot-backed prefix leaving >= 1 suffix token.

        Always caps matched pages at `(len(token_ids) - 1) // page_size` so the caller still
        executes at least one final forward token to produce the first output logit.
        Increments `refcount` on all returned pages to pin them against LRU eviction until
        `release_pages(match.page_hashes)` is called.
        """
        n_tokens = len(token_ids)
        max_match_pages = (n_tokens - 1) // self.page_size if n_tokens > self.page_size else 0
        if max_match_pages <= 0:
            with self._lock:
                self._misses += 1
            return PrefixMatch(
                matched_tokens=0,
                matched_pages=0,
                page_hashes=[],
                phys_pages=[],
                snapshot=None,
            )

        # Hash outside the lock to avoid holding the mutex across CPU hashing on 291K prompts.
        cand_hashes = compute_page_hashes(
            token_ids[: max_match_pages * self.page_size],
            page_size=self.page_size,
        )

        with self._lock:
            chain: list[PrefixCacheEntry] = []
            best_len = 0
            expected_parent: Optional[bytes] = None
            first_div = len(cand_hashes)
            for idx, h in enumerate(cand_hashes):
                entry = self._entries.get(h)
                if entry is None or entry.parent_hash != expected_parent:
                    first_div = idx
                    break
                chain.append(entry)
                if entry.snapshot is not None:
                    best_len = idx + 1
                expected_parent = h

            self._last_first_diverging_page = first_div
            if best_len <= 0:
                self._misses += 1
                if first_div == 0 and self._entries:
                    self._page0_misses += 1
                return PrefixMatch(
                    matched_tokens=0,
                    matched_pages=0,
                    page_hashes=[],
                    phys_pages=[],
                    snapshot=None,
                    first_diverging_page=first_div,
                )

            now = float(self._clock())
            op_seq = self._next_access_seq_locked()
            matched_entries = chain[:best_len]
            matched_hashes: list[bytes] = []
            matched_phys: list[int] = []

            for entry in matched_entries:
                if entry.refcount == 0:
                    self._pinned_pages += 1
                    self._unqueue_leaf_locked(entry.page_hash)
                entry.refcount += 1
                entry.session_hit_count += 1
                entry.last_access = now
                self._entry_seq[entry.page_hash] = op_seq
                matched_hashes.append(entry.page_hash)
                matched_phys.append(entry.phys_page)

            boundary_entry = matched_entries[best_len - 1]
            if boundary_entry.page_hash in self._snapshot_lru:
                self._snapshot_lru.move_to_end(boundary_entry.page_hash, last=True)

            matched_tokens = best_len * self.page_size
            self._hits += 1
            self._matched_tokens_total += matched_tokens
            return PrefixMatch(
                matched_tokens=matched_tokens,
                matched_pages=best_len,
                page_hashes=matched_hashes,
                phys_pages=matched_phys,
                snapshot=boundary_entry.snapshot,
                first_diverging_page=first_div,
            )

    def insert_or_pin_page(
        self,
        parent_hash: Optional[bytes],
        page_hash: bytes,
        phys_page: int,
        *,
        snapshot: Optional[BoundarySnapshot] = None,
    ) -> Tuple[int, bool]:
        """Insert a newly populated global KV page or deduplicate onto an existing cached page.

        Args:
            parent_hash: SHA-256 hash of the preceding page (`None` for page 0).
            page_hash: SHA-256 hash of this full `page_size`-token page.
            phys_page: Physical global KV page ID allocated by `LiveTPUv3Engine`.
            snapshot: Optional `BoundarySnapshot` captured at the end of this page.

        Returns:
            `(canonical_phys_page, deduped)`:
              - If `page_hash` already existed in the cache, increments `refcount` on the existing
                entry, attaches `snapshot` if provided and currently missing, and returns
                `(existing_phys_page, True)`. The caller should return its duplicate `phys_page`
                (when `phys_page != existing_phys_page`) back to `_free_pages`.
              - Otherwise inserts a new `PrefixCacheEntry` with `refcount=1` and returns
                `(phys_page, False)`.
        """
        phys_id = int(phys_page)
        if phys_id < 0:
            raise ValueError(f"phys_page must be >= 0, got {phys_id}")

        with self._lock:
            now = float(self._clock())
            op_seq = self._next_access_seq_locked()

            existing = self._entries.get(page_hash)
            if existing is not None:
                if existing.parent_hash != parent_hash:
                    raise ValueError(
                        f"Parent mismatch for existing page {page_hash.hex()}: "
                        f"cached={existing.parent_hash}, passed={parent_hash}"
                    )
                if snapshot is not None:
                    self._attach_snapshot_locked(existing, snapshot, overwrite=False)
                if existing.refcount == 0:
                    self._pinned_pages += 1
                    self._unqueue_leaf_locked(page_hash)
                existing.refcount += 1
                existing.session_hit_count += 1
                existing.last_access = now
                self._entry_seq[page_hash] = op_seq
                self._deduped_inserts += 1
                return existing.phys_page, True

            if phys_id in self._phys_to_hash:
                owner = self._phys_to_hash[phys_id]
                raise ValueError(
                    f"phys_page {phys_id} is already mapped to cached page {owner.hex()}"
                )

            parent_entry: Optional[PrefixCacheEntry] = None
            if parent_hash is not None:
                parent_entry = self._entries.get(parent_hash)
                if parent_entry is None:
                    raise KeyError(
                        f"Parent page_hash {parent_hash.hex()} is not present in V3PagePrefixCache"
                    )

            entry = PrefixCacheEntry(
                page_hash=page_hash,
                phys_page=phys_id,
                refcount=1,
                last_access=now,
                parent_hash=parent_hash,
                children=set(),
                snapshot=None,
            )
            # Snapshot admission can fail or evict a leaf. Protect this parent during
            # admission, but don't publish the new physical owner or consume pins yet.
            if parent_entry is not None:
                parent_entry.children.add(page_hash)
            if snapshot is not None:
                try:
                    self._attach_snapshot_locked(entry, snapshot, overwrite=False)
                except Exception:
                    if parent_entry is not None:
                        parent_entry.children.discard(page_hash)
                    raise

            if self._demoted_pin_counts.pop(page_hash, 0) > 0:
                restored_pins = 0
                pinned_prefixes = getattr(self, "_pinned_prefixes", None)
                if isinstance(pinned_prefixes, dict) and pinned_prefixes:
                    for pin_obj in pinned_prefixes.values():
                        if page_hash in getattr(pin_obj, "page_hashes", ()):
                            restored_pins += 1
                if restored_pins > 0:
                    entry.refcount += restored_pins
                    pinned_counts = getattr(self, "_pinned_page_counts", None)
                    if isinstance(pinned_counts, dict):
                        pinned_counts[page_hash] = pinned_counts.get(page_hash, 0) + restored_pins
            self._entries[page_hash] = entry
            self._phys_to_hash[phys_id] = page_hash
            self._entry_seq[page_hash] = op_seq
            self._pinned_pages += 1

            if parent_entry is not None:
                if len(parent_entry.children) > parent_entry.shared_branch_peak:
                    parent_entry.shared_branch_peak = len(parent_entry.children)
                parent_entry.last_access = now
                self._entry_seq[parent_entry.page_hash] = op_seq
                self._unqueue_leaf_locked(parent_entry.page_hash)

            return phys_id, False

    def set_snapshot(
        self,
        page_hash: bytes,
        snapshot: BoundarySnapshot,
        *,
        overwrite: bool = False,
    ) -> bool:
        """Attach (or replace when `overwrite=True`) a `BoundarySnapshot` on a cached page.

        Does not modify `refcount`. Returns `True` if the snapshot was stored, `False` if
        skipped (already present with `overwrite=False`, or exceeds snapshot budget).
        """
        with self._lock:
            entry = self._entries.get(page_hash)
            if entry is None:
                raise KeyError(f"Unknown page_hash {page_hash.hex()}")
            return self._attach_snapshot_locked(entry, snapshot, overwrite=overwrite)

    def release_pages(
        self,
        page_hashes: Sequence[bytes],
        *,
        tool_think_deadline: Optional[float] = None,
        finish_reason: Optional[str] = None,
    ) -> None:
        """Decrement `refcount` on pinned pages when a session closes, leaving them cached."""
        if not page_hashes:
            return

        with self._lock:
            # Validate all decrements before mutating so a bad call never corrupts refcounts.
            decrements: dict[bytes, int] = {}
            for h in page_hashes:
                decrements[h] = decrements.get(h, 0) + 1

            for h, dec in decrements.items():
                entry = self._entries.get(h)
                if entry is None:
                    raise KeyError(f"Cannot release unknown page_hash {h.hex()}")
                if entry.refcount < dec:
                    raise ValueError(
                        f"Refcount underflow for page_hash {h.hex()}: "
                        f"refcount={entry.refcount}, release_count={dec}"
                    )

            now = float(self._clock())
            op_seq = self._next_access_seq_locked()
            if tool_think_deadline is not None or finish_reason is not None:
                self._set_turn_think_window_locked(
                    page_hashes,
                    deadline=(0.0 if tool_think_deadline is None else float(tool_think_deadline)),
                    finish_reason=(finish_reason or "stop"),
                )
            for h, dec in decrements.items():
                entry = self._entries[h]
                entry.refcount -= dec
                entry.last_access = now
                self._entry_seq[h] = op_seq
                if entry.refcount == 0:
                    self._pinned_pages -= 1
                    if not entry.children:
                        self._enqueue_evictable_leaf_locked(entry, now=now)

    def evict_pages_with_meta(
        self,
        num_needed: int,
        *,
        max_last_access: Optional[float] = None,
        allow_think_window_eviction: bool = True,
        allow_mirrored_pinned_fallback: bool = False,
        is_mirrored_fn: Optional[Callable[[bytes], bool]] = None,
    ) -> list[EvictedPage]:
        """Evict up to `num_needed` unreferenced (`refcount == 0`) leaves in KVFlow/Continuum order.

        Eviction priority:
          1. Unpinned unshared terminal `stop` / expired soft-TTL leaves (oldest LRU first).
          2. Unpinned shared (`child_count > 1` or multi-session) terminal/expired leaves.
          3. Unpinned active tool-call think-window leaves (`now < effective_think_deadline`),
             ONLY when `allow_think_window_eviction=True` and `max_last_access is None` so
             allocations never starve.

        When `max_last_access` is set, stops once the oldest evictable leaf is fresher than
        `max_last_access` (leaving non-idle and think-window leaves untouched).
        """
        target = int(num_needed)
        if target <= 0:
            return []

        with self._lock:
            now_cached: Optional[float] = None

            def _get_now() -> float:
                nonlocal now_cached
                if now_cached is None:
                    now_cached = float(self._clock())
                return now_cached

            evicted: list[EvictedPage] = []
            while len(evicted) < target:
                if self._think_expiry_heap:
                    self._promote_expired_think_leaves_locked(_get_now())

                from_think = False
                entry = self._pop_from_unprotected_heap_locked(self._leaf_heap, max_last_access)
                if entry is None:
                    entry = self._pop_from_unprotected_heap_locked(
                        self._shared_leaf_heap, max_last_access
                    )
                if entry is None and max_last_access is None and allow_think_window_eviction:
                    entry = self._pop_from_think_heap_locked()
                    from_think = entry is not None
                if entry is None:
                    break

                h = entry.page_hash
                snap = entry.snapshot
                b_toks = int(getattr(snap, "boundary_tokens", 0) or 0) if snap is not None else 0
                if entry.snapshot is not None:
                    self._detach_snapshot_locked(entry)

                self._entries.pop(h, None)
                self._phys_to_hash.pop(entry.phys_page, None)
                self._entry_seq.pop(h, None)
                self._think_leaf_hashes.discard(h)

                if entry.parent_hash is not None:
                    parent = self._entries.get(entry.parent_hash)
                    if parent is not None:
                        parent.children.discard(h)
                        if parent.refcount == 0 and not parent.children:
                            p_now = _get_now() if parent.effective_think_deadline > 0.0 else None
                            self._enqueue_evictable_leaf_locked(parent, now=p_now)

                evicted.append((h, entry.phys_page, snap, b_toks, entry.parent_hash))
                self._evictions += 1
                if from_think:
                    self._think_window_forced_evictions += 1
                else:
                    self._stop_or_expired_evictions += 1

        if (
            allow_mirrored_pinned_fallback
            and max_last_access is None
            and is_mirrored_fn is not None
            and len(evicted) < target
        ):
            evicted.extend(
                self.demote_pinned_pages_with_meta(target - len(evicted), is_mirrored_fn)
            )
        return evicted

    def evict_mirrored_only_with_meta(
        self,
        num_needed: int,
        is_mirrored_fn: Callable[[bytes], bool],
        *,
        candidate_hashes: Optional[Sequence[bytes]] = None,
    ) -> list[EvictedPage]:
        """Evict up to `num_needed` unreferenced (`refcount == 0`, not pinned) leaves where `is_mirrored_fn(h)` is True."""
        target = int(num_needed)
        if target <= 0:
            return []

        evicted: list[EvictedPage] = []
        with self._lock:
            now = float(self._clock())
            pinned_counts = getattr(self, "_pinned_page_counts", None)

            def _evict_one_leaf_locked(entry: PrefixCacheEntry) -> EvictedPage:
                h = entry.page_hash
                snap = entry.snapshot
                b_toks = int(getattr(snap, "boundary_tokens", 0) or 0) if snap is not None else 0
                from_think = entry.effective_think_deadline > now
                if entry.snapshot is not None:
                    self._detach_snapshot_locked(entry)
                self._unqueue_leaf_locked(h)
                self._entries.pop(h, None)
                self._phys_to_hash.pop(entry.phys_page, None)
                self._entry_seq.pop(h, None)
                if entry.parent_hash is not None:
                    parent = self._entries.get(entry.parent_hash)
                    if parent is not None:
                        parent.children.discard(h)
                        if parent.refcount == 0 and not parent.children:
                            p_now = now if parent.effective_think_deadline > 0.0 else None
                            self._enqueue_evictable_leaf_locked(parent, now=p_now)
                self._evictions += 1
                self._mirrored_only_evictions += 1
                if from_think:
                    self._think_window_forced_evictions += 1
                else:
                    self._stop_or_expired_evictions += 1
                return (h, entry.phys_page, snap, b_toks, entry.parent_hash)

            if candidate_hashes is not None:
                for h_cand in candidate_hashes:
                    if len(evicted) >= target:
                        break
                    ent_c = self._entries.get(h_cand)
                    if ent_c is None or ent_c.refcount != 0 or ent_c.children:
                        continue
                    if isinstance(pinned_counts, dict) and pinned_counts.get(h_cand, 0) > 0:
                        continue
                    if not is_mirrored_fn(h_cand):
                        continue
                    evicted.append(_evict_one_leaf_locked(ent_c))
            else:
                def _leaf_rank(ent: PrefixCacheEntry) -> Tuple[int, int, float, int, bytes]:
                    h_e = ent.page_hash
                    in_think = 1 if ent.effective_think_deadline > now else 0
                    shared_t = 1 if ent.is_shared_prefix else 0
                    return (in_think, shared_t, ent.last_access, self._entry_seq.get(h_e, 0), h_e)

                cand_heap: list[Tuple[int, int, float, int, bytes]] = []
                for ent in self._entries.values():
                    if ent.refcount == 0 and not ent.children:
                        if isinstance(pinned_counts, dict) and pinned_counts.get(ent.page_hash, 0) > 0:
                            continue
                        cand_heap.append(_leaf_rank(ent))
                heapq.heapify(cand_heap)

                while cand_heap and len(evicted) < target:
                    _it, _sh, _la, _sq, h_cand = heapq.heappop(cand_heap)
                    ent_c = self._entries.get(h_cand)
                    if ent_c is None or ent_c.refcount != 0 or ent_c.children:
                        continue
                    if isinstance(pinned_counts, dict) and pinned_counts.get(h_cand, 0) > 0:
                        continue
                    if not is_mirrored_fn(h_cand):
                        continue
                    par_hash = ent_c.parent_hash
                    evicted.append(_evict_one_leaf_locked(ent_c))
                    if par_hash is not None:
                        par_ent = self._entries.get(par_hash)
                        if par_ent is not None and par_ent.refcount == 0 and not par_ent.children:
                            if not (isinstance(pinned_counts, dict) and pinned_counts.get(par_hash, 0) > 0):
                                heapq.heappush(cand_heap, _leaf_rank(par_ent))

        return evicted

    def evict_mirrored_only(
        self,
        num_needed: int,
        is_mirrored_fn: Callable[[bytes], bool],
    ) -> list[int]:
        """Evict up to `num_needed` unreferenced (`refcount == 0`, not pinned) already-mirrored leaves."""
        return [
            phys
            for _h, phys, _snap, _bt, _par in self.evict_mirrored_only_with_meta(
                num_needed, is_mirrored_fn
            )
        ]

    def count_demotable_pinned_pages(self, is_mirrored_fn: Callable[[bytes], bool]) -> int:
        """Count idle pinned pages (`active_session_refs == 0`) backed by Tier-2 DDR5 mirrors."""
        with self._lock:
            pinned_counts = getattr(self, "_pinned_page_counts", None)
            if not isinstance(pinned_counts, dict) or not pinned_counts:
                return 0
            parked_counts = getattr(self, "_parked_page_counts", None)
            rem_children: dict[bytes, int] = {
                h: len(ent.children) for h, ent in self._entries.items()
            }
            ready: list[bytes] = [h for h, cnt in rem_children.items() if cnt == 0]
            count = 0
            while ready:
                h = ready.pop()
                ent = self._entries.get(h)
                if ent is None:
                    continue
                if ent.refcount == 0:
                    if ent.parent_hash is not None and ent.parent_hash in rem_children:
                        rem_children[ent.parent_hash] -= 1
                        if rem_children[ent.parent_hash] == 0:
                            ready.append(ent.parent_hash)
                    continue
                pin_cnt = pinned_counts.get(h, 0)
                park_cnt = parked_counts.get(h, 0) if isinstance(parked_counts, dict) else 0
                if pin_cnt > 0 and park_cnt == 0 and ent.refcount == pin_cnt and is_mirrored_fn(h):
                    count += 1
                    if ent.parent_hash is not None and ent.parent_hash in rem_children:
                        rem_children[ent.parent_hash] -= 1
                        if rem_children[ent.parent_hash] == 0:
                            ready.append(ent.parent_hash)
                elif park_cnt > 0 and ent.refcount == park_cnt:
                    if ent.parent_hash is not None and ent.parent_hash in rem_children:
                        rem_children[ent.parent_hash] -= 1
                        if rem_children[ent.parent_hash] == 0:
                            ready.append(ent.parent_hash)
            return count

    def demote_pinned_pages_with_meta(
        self,
        num_needed: int,
        is_mirrored_fn: Callable[[bytes], bool],
    ) -> list[EvictedPage]:
        """Last-resort HBM demotion of idle pinned leaves (`active_session_refs == 0`) mirrored in Tier-2.

        Preserves `PinnedPrefix` metadata and records demoted pin counts so future Tier-2 restores
        re-attach pin protection automatically without re-prefilling.
        """
        target = int(num_needed)
        if target <= 0:
            return []

        demoted: list[EvictedPage] = []
        with self._lock:
            pinned_counts = getattr(self, "_pinned_page_counts", None)
            if not isinstance(pinned_counts, dict) or not pinned_counts:
                return []
            parked_counts = getattr(self, "_parked_page_counts", None)
            now = float(self._clock())

            def _idle_pin_count(ent: PrefixCacheEntry) -> int:
                if ent.children:
                    return 0
                h_e = ent.page_hash
                pin_c = pinned_counts.get(h_e, 0)
                park_c = parked_counts.get(h_e, 0) if isinstance(parked_counts, dict) else 0
                if pin_c > 0 and park_c == 0 and ent.refcount == pin_c:
                    return pin_c
                return 0

            cand_heap: list[Tuple[float, int, bytes]] = []
            for ent in self._entries.values():
                if _idle_pin_count(ent) > 0:
                    h_e = ent.page_hash
                    cand_heap.append((ent.last_access, self._entry_seq.get(h_e, 0), h_e))
            heapq.heapify(cand_heap)

            while cand_heap and len(demoted) < target:
                _la, _sq, h_cand = heapq.heappop(cand_heap)
                ent_c = self._entries.get(h_cand)
                if ent_c is None:
                    continue
                pin_c = _idle_pin_count(ent_c)
                if pin_c <= 0 or not is_mirrored_fn(h_cand):
                    continue
                snap = ent_c.snapshot
                b_toks = int(getattr(snap, "boundary_tokens", 0) or 0) if snap is not None else 0
                if ent_c.snapshot is not None:
                    self._detach_snapshot_locked(ent_c)
                self._unqueue_leaf_locked(h_cand)
                self._entries.pop(h_cand, None)
                self._phys_to_hash.pop(ent_c.phys_page, None)
                self._entry_seq.pop(h_cand, None)
                self._pinned_pages = max(0, self._pinned_pages - 1)
                pinned_counts.pop(h_cand, None)
                self._demoted_pin_counts[h_cand] = pin_c

                par_h = ent_c.parent_hash
                if par_h is not None:
                    par_ent = self._entries.get(par_h)
                    if par_ent is not None:
                        par_ent.children.discard(h_cand)
                        if par_ent.refcount == 0 and not par_ent.children:
                            p_now = now if par_ent.effective_think_deadline > 0.0 else None
                            self._enqueue_evictable_leaf_locked(par_ent, now=p_now)
                        elif _idle_pin_count(par_ent) > 0:
                            heapq.heappush(
                                cand_heap,
                                (par_ent.last_access, self._entry_seq.get(par_h, 0), par_h),
                            )

                demoted.append((h_cand, ent_c.phys_page, snap, b_toks, par_h))
                self._evictions += 1
                self._pinned_demotions += 1

        return demoted

    def evict_pages(self, num_needed: int) -> list[int]:
        """Evict up to `num_needed` unreferenced (`refcount == 0`) leaf-first LRU pages.

        Returns the list of freed `phys_page` IDs so `LiveTPUv3Engine.ensure_pages` can
        reclaim HBM3 physical pages cleanly when `_free_pages` runs low.
        """
        return [phys for _h, phys, _snap, _bt, _par in self.evict_pages_with_meta(num_needed)]

    def clear(self, *, force: bool = False) -> list[int]:
        """Remove all cached entries and return their `phys_page` IDs.

        Raises `RuntimeError` if any pages are currently pinned (`refcount > 0`) unless
        `force=True`.
        """
        with self._lock:
            if self._pinned_pages > 0 and not force:
                raise RuntimeError(
                    f"Cannot clear V3PagePrefixCache with {self._pinned_pages} pinned pages "
                    "(pass force=True to override)"
                )
            freed = [entry.phys_page for entry in self._entries.values()]
            self._entries.clear()
            self._phys_to_hash.clear()
            self._entry_seq.clear()
            self._leaf_heap.clear()
            self._shared_leaf_heap.clear()
            self._think_expiry_heap.clear()
            self._think_evict_heap.clear()
            self._leaf_heap_gen.clear()
            self._think_leaf_hashes.clear()
            self._snapshot_lru.clear()
            self._snapshot_bytes = 0
            self._pinned_pages = 0
            self._demoted_pin_counts.clear()
            return freed

    def resident_hashes(self) -> tuple[bytes, ...]:
        """Snapshot the page keys without lending out mutable entries or their lock."""
        with self._lock:
            return tuple(self._entries)

    def get_entry(self, page_hash: bytes) -> Optional[PrefixCacheEntry]:
        """Return the cached `PrefixCacheEntry` for `page_hash`, or `None` if absent."""
        with self._lock:
            return self._entries.get(page_hash)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, page_hash: object) -> bool:
        if not isinstance(page_hash, bytes):
            return False
        with self._lock:
            return page_hash in self._entries

    @property
    def cached_page_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def pinned_page_count(self) -> int:
        with self._lock:
            return self._pinned_pages

    @property
    def evictable_page_count(self) -> int:
        with self._lock:
            return len(self._entries) - self._pinned_pages

    @property
    def cached_snapshot_count(self) -> int:
        with self._lock:
            return len(self._snapshot_lru)

    @property
    def snapshot_bytes(self) -> int:
        with self._lock:
            return self._snapshot_bytes

    def stats(self) -> dict[str, Union[int, float]]:
        """Return live thread-safe telemetry counters for `/metrics` and diagnostics."""
        with self._lock:
            total_lookups = self._hits + self._misses
            hit_rate = float(self._hits) / float(total_lookups) if total_lookups > 0 else 0.0
            cached_pages = len(self._entries)
            return {
                "hits": self._hits,
                "misses": self._misses,
                "page0_misses": self._page0_misses,
                "last_first_diverging_page": (
                    -1 if self._last_first_diverging_page is None else self._last_first_diverging_page
                ),
                "hit_rate": hit_rate,
                "cached_pages": cached_pages,
                "pinned_pages": self._pinned_pages,
                "evictable_pages": cached_pages - self._pinned_pages,
                "evictions": self._evictions,
                "stop_or_expired_evictions": self._stop_or_expired_evictions,
                "think_window_forced_evictions": self._think_window_forced_evictions,
                "think_window_protected_leaves": len(self._think_leaf_hashes),
                "cached_snapshots": len(self._snapshot_lru),
                "snapshot_bytes": self._snapshot_bytes,
                "matched_tokens": self._matched_tokens_total,
                "deduped_inserts": self._deduped_inserts,
                "pinned_demotions": self._pinned_demotions,
                "mirrored_only_evictions": self._mirrored_only_evictions,
            }


__all__ = [
    "BoundarySnapshot",
    "PrefixCacheEntry",
    "PrefixMatch",
    "ROOT_PARENT_HASH",
    "V3PagePrefixCache",
    "V3_PREFIX_PAGE_SIZE",
    "compute_page_hashes",
    "copy_payload_to_host",
    "estimate_payload_nbytes",
    "hash_page",
]
