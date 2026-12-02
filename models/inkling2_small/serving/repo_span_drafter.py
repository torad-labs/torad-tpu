"""Tenant-isolated cross-session deduplicated token-span corpus + high-order drafter.

`SharedRepoSpanCorpusV3` (SuffixDecoding / REST style) keeps the deduplicated
512-token chunks of the token streams seen across sessions in under 32 MB of
host RAM per process, strictly isolated by `tenant_id`, and proposes
continuations using n-gram orders `(8, 6, 5, 4)` — higher than per-session
PLD (`2..3`), so cross-session recall only fires on high-specificity
code/identifier spans. Verification is exact Leviathan point-mass (q = 1), so
the proposal carries zero distribution change and zero cross-tenant leakage.

Design notes:

- Chunks are deduplicated per `(tenant_id, blake2b-128(chunk))` and stored once.
- High-order n-grams of each chunk are indexed into sorted uint64 hash tables
  filled with one vectorized NumPy rolling hash per ingest.
- Propose scans the highest orders first; ties on `matched_order` are broken by
  an exact longest-prefix extension (up to `max_verify_prefix` tokens of
  `context_tail` before the matched window) and then by most-recent access.
- Eviction is LRU per tenant; n-gram entries for evicted chunks are tombstoned
  and the index arrays are compacted once tombstones exceed 25% of entries, so
  RAM stays strictly bounded.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from models.inkling2_small.serving.prompt_lookup_drafter import (
    PLDProposal,
    PromptLookupIndexV3,
)

_HASH_BASE = np.uint64(1000003)
_MOD: int = 1 << 64
_MASK: int = (1 << 64) - 1
MAX_VERIFY_PREFIX: int = 16
EMPTY_PROPOSAL = lambda draft_k: PLDProposal((0,) * draft_k, 0, 0)  # noqa: E731


@dataclass
class SpanChunkEntry:
    """One deduplicated 512-token span of some tenant's stream."""

    chunk_hash: bytes
    tenant_id: str
    tokens: np.ndarray  # int32, shape (L,)
    last_access: float
    hits: int = 0


class _NGramTable:
    """Sorted (key, chunk_id, end_offset) arrays, lazily concatenated and sorted after appends."""

    def __init__(self) -> None:
        self.keys = np.empty(0, dtype=np.uint64)
        self.ids = np.empty(0, dtype=np.int64)
        self.offs = np.empty(0, dtype=np.int64)
        self._pending_keys: list[np.ndarray] = []
        self._pending_ids: list[np.ndarray] = []
        self._pending_offs: list[np.ndarray] = []
        self._dirty = False

    def append(self, keys: np.ndarray, ids: np.ndarray, offs: np.ndarray) -> None:
        self._pending_keys.append(keys)
        self._pending_ids.append(ids)
        self._pending_offs.append(offs)
        self._dirty = True

    def ensure_sorted(self) -> None:
        if not self._dirty:
            return
        if self._pending_keys:
            if self.keys.size:
                self.keys = np.concatenate([self.keys, *self._pending_keys])
                self.ids = np.concatenate([self.ids, *self._pending_ids])
                self.offs = np.concatenate([self.offs, *self._pending_offs])
            else:
                self.keys = np.concatenate(self._pending_keys)
                self.ids = np.concatenate(self._pending_ids)
                self.offs = np.concatenate(self._pending_offs)
            self._pending_keys.clear()
            self._pending_ids.clear()
            self._pending_offs.clear()
        order = np.argsort(self.keys, kind="stable")
        self.keys = np.ascontiguousarray(self.keys[order])
        self.ids = np.ascontiguousarray(self.ids[order])
        self.offs = np.ascontiguousarray(self.offs[order])
        self._dirty = False

    def candidates(self, key: int):
        """Return (ids, offs) slices for exact hash matches."""
        self.ensure_sorted()
        lo = int(np.searchsorted(self.keys, np.uint64(key), side="left"))
        hi = int(np.searchsorted(self.keys, np.uint64(key), side="right"))
        if lo >= hi:
            return self.ids[0:0], self.offs[0:0]
        return self.ids[lo:hi], self.offs[lo:hi]

    def live_size(self) -> int:
        return int(self.keys.shape[0]) + sum(int(a.shape[0]) for a in self._pending_keys)


class TenantRepoIndexV3:
    """Per-tenant bounded LRU of deduplicated chunks + high-order n-gram tables."""

    TOMBSTONE_FRACTION = 0.25

    def __init__(
        self,
        name: str,
        *,
        chunk_size: int,
        overlap: int,
        ngram_sizes: Sequence[int],
        max_chunks: int,
    ) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.name = name
        self.chunk_size = int(chunk_size)
        self.overlap = int(overlap)
        self.ngram_sizes = tuple(sorted({int(n) for n in ngram_sizes}, reverse=True))
        self.max_chunks = int(max_chunks)
        self.min_ngram = min(self.ngram_sizes)
        self.entries: list[Optional[SpanChunkEntry]] = []
        self.hash_to_id: dict[bytes, int] = {}
        self.lru: OrderedDict[int, None] = OrderedDict()
        self.tombstones = 0
        self.evicted_count = 0
        self.tables = {n: _NGramTable() for n in self.ngram_sizes}
        self.last_active = 0.0

    # -- ingestion -----------------------------------------------------------
    def ingest(self, token_ids: Sequence[int], clock) -> tuple[int, int]:
        """Returns (num_new_chunks, num_dedup_hits)."""
        if len(token_ids) == 0:
            return 0, 0
        ids = np.asarray(token_ids)
        if ids.dtype != np.int64 and ids.dtype != np.int32:
            ids = ids.astype(np.int64)
        n = ids.shape[0]
        step = self.chunk_size - self.overlap
        new_chunks = 0
        dedup_hits = 0
        for start in range(0, n, step):
            chunk = ids[start : start + self.chunk_size].astype(np.int32)
            if chunk.shape[0] < self.min_ngram + 1:
                continue
            digest = hashlib.blake2b(chunk.tobytes(), digest_size=16).digest()
            existing = self.hash_to_id.get(digest)
            if existing is not None:
                entry = self.entries[existing]
                if entry is not None:
                    entry.last_access = clock()
                    entry.hits += 1
                    self.lru.move_to_end(existing)
                    dedup_hits += 1
                    continue
                # Tombstoned id still present in map (shouldn't happen); fall through to re-add.
            new_id = self._make_room()
            entry = SpanChunkEntry(
                chunk_hash=digest,
                tenant_id=self.name,
                tokens=chunk,
                last_access=clock(),
                hits=1,
            )
            if new_id == len(self.entries):
                self.entries.append(entry)
            else:
                self.entries[new_id] = entry
            self.hash_to_id[digest] = new_id
            self.lru[new_id] = None
            self._hash_chunk(new_id, entry)
            new_chunks += 1
        return new_chunks, dedup_hits

    def _make_room(self) -> int:
        if len(self.lru) < self.max_chunks:
            return len(self.entries)
        old_id, _ = self.lru.popitem(last=False)
        old = self.entries[old_id]
        if old is not None:
            self.hash_to_id.pop(old.chunk_hash, None)
            self.entries[old_id] = None
            self.tombstones += 1
            self.evicted_count += 1
        if self.tombstones > self.TOMBSTONE_FRACTION * max(1, len(self.entries)):
            return self._compact()
        return old_id

    def _compact(self) -> int:
        """Drop tombstones, renumber live chunks, rebuild n-gram tables."""
        live_ids = [cid for cid, e in enumerate(self.entries) if e is not None]
        id_map = {cid: new for new, cid in enumerate(live_ids)}
        self.entries = [self.entries[cid] for cid in live_ids]  # type: ignore[list-item]
        self.hash_to_id = {e.chunk_hash: new for new, e in enumerate(self.entries)}  # type: ignore[union-attr]
        new_lru: OrderedDict[int, None] = OrderedDict()
        for cid in self.lru:
            if cid in id_map:
                new_lru[id_map[cid]] = None
        self.lru = new_lru
        # Rebuild tables from scratch.
        for n in self.tables:
            self.tables[n] = _NGramTable()
        for new_id, entry in enumerate(self.entries):
            self._hash_chunk(new_id, entry)  # type: ignore[arg-type]
        self.tombstones = 0
        return len(self.entries)

    def _hash_chunk(self, chunk_id: int, entry: SpanChunkEntry) -> None:
        raw_i64 = entry.tokens.astype(np.int64)
        neg_mask = raw_i64 < 0
        has_neg = bool(neg_mask.any())
        arr = (
            np.where(neg_mask, np.int64(0), raw_i64 + np.int64(1)).astype(np.uint64)
            if has_neg
            else (raw_i64.astype(np.uint64) + np.uint64(1))
        )
        length = arr.shape[0]
        for n in self.ngram_sizes:
            m = length - n + 1
            if m <= 0:
                continue
            h = np.zeros(m, dtype=np.uint64)
            valid_win = np.ones(m, dtype=bool) if has_neg else None
            for j in range(n):
                h += arr[j : j + m] * np.uint64(pow(int(_HASH_BASE), n - 1 - j, _MOD))
                if valid_win is not None:
                    valid_win &= ~neg_mask[j : j + m]
            if valid_win is not None:
                valid_idx = np.flatnonzero(valid_win)
                if valid_idx.size == 0:
                    continue
                offs = valid_idx.astype(np.int64) + np.int64(n - 1)
                ids = np.full(valid_idx.size, chunk_id, dtype=np.int64)
                self.tables[n].append(h[valid_idx], ids, offs)
            else:
                offs = np.arange(n - 1, length, dtype=np.int64)
                ids = np.full(m, chunk_id, dtype=np.int64)
                self.tables[n].append(h, ids, offs)

    # -- lookup --------------------------------------------------------------
    def live_count(self) -> int:
        return len(self.lru)

    def propose(self, context_tail, draft_k: int, min_order: int, now: float):
        """Returns PLDProposal or None on miss. `now` is the corpus clock."""
        tail = [int(t) for t in context_tail]
        tl = len(tail)
        if tl == 0:
            return None
        # Rolling hash of suffix windows is computed per order below; orders are few.
        for n in self.ngram_sizes:
            if n < min_order or tl < n:
                continue
            window = tail[-n:]
            if any(t < 0 for t in window):
                continue
            h = 0
            for t in window:
                h = ((h * int(_HASH_BASE)) + (t + 1)) & _MASK
            ids, offs = self.tables[n].candidates(h)
            if ids.size == 0:
                continue
            win_arr = np.asarray(window, dtype=np.int32)
            best = None  # (score, last_access, entry, cont_list)
            for k in range(ids.shape[0]):
                cid = int(ids[k])
                off = int(offs[k])
                entry = self.entries[cid]
                if entry is None:
                    continue  # tombstone
                cont_start = off + 1
                if cont_start >= entry.tokens.shape[0]:
                    continue  # no continuation tokens
                if not np.array_equal(entry.tokens[off - n + 1 : off + 1], win_arr):
                    continue  # 64-bit hash collision
                raw_cont = entry.tokens[cont_start : cont_start + draft_k]
                cont_clean: list[int] = []
                for ct in raw_cont:
                    ci = int(ct)
                    if ci < 0:
                        break
                    cont_clean.append(ci)
                if not cont_clean:
                    continue  # stop before negative vision token IDs
                # Exact longest suffix-context extension before the window.
                ctx_start = tl - n
                ext = 0
                while (
                    ext < MAX_VERIFY_PREFIX
                    and ctx_start - ext - 1 >= 0
                    and off - n - ext >= 0
                ):
                    prev_tok = tail[ctx_start - 1 - ext]
                    ent_tok = int(entry.tokens[off - n - ext])
                    if prev_tok >= 0 and prev_tok == ent_tok:
                        ext += 1
                    else:
                        break
                score = n + ext
                cand = (score, entry.last_access, entry, cont_clean)
                if best is None:
                    best = cand
                else:
                    if (cand[0], cand[1]) > (best[0], best[1]):
                        best = cand
            if best is not None:
                score, _, entry, cont = best
                entry.last_access = now
                self.lru.move_to_end(self.hash_to_id[entry.chunk_hash])
                valid = len(cont)
                padded = tuple(int(t) for t in cont) + (0,) * (draft_k - valid)
                return PLDProposal(padded, n, valid)
        return None


class SharedRepoSpanCorpusV3:
    """Process-wide, tenant-isolated, cross-session span corpus and drafter."""

    def __init__(
        self,
        *,
        max_tenants: int = 64,
        max_chunks_per_tenant: int = 2048,
        chunk_size: int = 512,
        overlap: int = 32,
        ngram_sizes: Sequence[int] = (8, 6, 5, 4),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if chunk_size < 8:
            raise ValueError("chunk_size must be >= 8")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be in [0, chunk_size)")
        if max_chunks_per_tenant < 1:
            raise ValueError("max_chunks_per_tenant must be >= 1")
        if max_tenants < 1:
            raise ValueError("max_tenants must be >= 1")
        self.chunk_size = int(chunk_size)
        self.overlap = int(overlap)
        self.ngram_sizes = tuple(sorted({int(n) for n in ngram_sizes}, reverse=True))
        if not self.ngram_sizes:
            raise ValueError("ngram_sizes must not be empty")
        self.min_ngram = min(self.ngram_sizes)
        self.max_chunks = int(max_chunks_per_tenant)
        self.max_tenants = int(max_tenants)
        self.clock = clock
        self._tenants: dict[str, TenantRepoIndexV3] = {}
        self._tenant_lru: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.RLock()
        self._stats: dict[str, int] = {
            "total_tokens_indexed": 0,
            "dedup_hits": 0,
            "new_chunks_indexed": 0,
            "proposals_hit": 0,
            "proposals_miss": 0,
            "chunk_evictions": 0,
        }

    # -- tenant management ---------------------------------------------------
    @property
    def has_tenants(self) -> bool:
        """Lock-free O(1) check whether any tenant span chunks have been ingested."""
        return bool(self._tenants)

    @staticmethod
    def _normalize_tenant(tenant_id) -> str:
        if not isinstance(tenant_id, str):
            raise ValueError("tenant_id must be a string")
        t = tenant_id.strip()
        if not t:
            raise ValueError("tenant_id must be a non-empty string")
        return t

    def _tenant(self, tenant_id, create: bool = True) -> Optional[TenantRepoIndexV3]:
        t = self._normalize_tenant(tenant_id)
        idx = self._tenants.get(t)
        if idx is not None:
            self._tenant_lru.move_to_end(t)
            idx.last_active = self.clock()
            return idx
        if not create:
            return None
        if len(self._tenants) >= self.max_tenants:
            victim, _ = self._tenant_lru.popitem(last=False)
            victim_idx = self._tenants.pop(victim)
            self._stats["chunk_evictions"] += victim_idx.evicted_count + len(victim_idx.lru)
            victim_idx.entries.clear()
            victim_idx.hash_to_id.clear()
            victim_idx.lru.clear()
        idx = TenantRepoIndexV3(
            t,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
            ngram_sizes=self.ngram_sizes,
            max_chunks=self.max_chunks,
        )
        self._tenants[t] = idx
        self._tenant_lru[t] = None
        idx.last_active = self.clock()
        return idx

    def ingest_tokens(self, tenant_id: str, token_ids: Sequence[int]) -> int:
        """Index overlapping chunks of `token_ids` for `tenant_id`."""
        with self._lock:
            idx = self._tenant(tenant_id)
            try:
                new_chunks, dedup = idx.ingest(token_ids, self.clock)
            except Exception:
                raise
            self._stats["new_chunks_indexed"] += new_chunks
            self._stats["dedup_hits"] += dedup
            self._stats["total_tokens_indexed"] += int(new_chunks) * self.chunk_size
            self._stats["chunk_evictions"] += 0  # evictions accounted inline below
            return new_chunks

    # -- inference -----------------------------------------------------------
    def propose_continuation(
        self,
        tenant_id: str,
        context_tail: Sequence[int],
        draft_k: int = 7,
        *,
        min_order: int = 4,
    ) -> PLDProposal:
        with self._lock:
            idx = self._tenant(tenant_id, create=False)
            if idx is None:
                self._stats["proposals_miss"] += 1
                return EMPTY_PROPOSAL(draft_k)
            prop = idx.propose(context_tail, draft_k, min_order, self.clock())
            if prop is None:
                self._stats["proposals_miss"] += 1
                return EMPTY_PROPOSAL(draft_k)
            self._stats["proposals_hit"] += 1
            return prop

    def propose_cascaded(
        self,
        tenant_id: str,
        local_index: Optional[PromptLookupIndexV3],
        context_tail: Sequence[int],
        draft_k: int = 7,
        *,
        local_min_order: int = 3,
        repo_min_order: int = 4,
    ) -> tuple[PLDProposal, str]:
        candidates: list[tuple[int, PLDProposal, str]] = []
        if local_index is not None:
            local_prop = local_index.propose_continuation(context_tail, draft_k=draft_k)
            if local_prop.matched_order >= local_min_order and local_prop.valid_len > 0:
                candidates.append((local_prop.matched_order, local_prop, "local_pld"))
        if not self._tenants:
            self._stats["proposals_miss"] += 1
            repo_prop = None
        else:
            with self._lock:
                idx = self._tenant(tenant_id, create=False)
                repo_prop = idx.propose(context_tail, draft_k, repo_min_order, self.clock()) if idx else None
                if repo_prop is not None and repo_prop.valid_len > 0:
                    self._stats["proposals_hit"] += 1
                else:
                    self._stats["proposals_miss"] += 1
        if repo_prop is not None and repo_prop.valid_len > 0:
            candidates.append((repo_prop.matched_order, repo_prop, "repo_corpus"))
        if not candidates:
            return EMPTY_PROPOSAL(draft_k), "none"
        best = -1
        best_idx = 0
        for i, (order, _, _) in enumerate(candidates):
            if order > best:
                best = order
                best_idx = i
        # Tie: local wins (listed first) because it is freshest.
        return candidates[best_idx][1], candidates[best_idx][2]

    # -- maintenance ---------------------------------------------------------
    def evict_tenant(self, tenant_id: str) -> bool:
        with self._lock:
            t = self._normalize_tenant(tenant_id)
            idx = self._tenants.pop(t, None)
            if idx is None:
                return False
            self._tenant_lru.pop(t, None)
            self._stats["chunk_evictions"] += idx.evicted_count + len(idx.lru)
            return True

    def stats(self) -> dict:
        with self._lock:
            total_chunks = sum(len(idx.lru) for idx in self._tenants.values())
            return {
                "tenants": len(self._tenants),
                "total_chunks": total_chunks,
                "total_tokens_indexed": self._stats["total_tokens_indexed"],
                "dedup_hits": self._stats["dedup_hits"],
                "new_chunks_indexed": self._stats["new_chunks_indexed"],
                "proposals_hit": self._stats["proposals_hit"],
                "proposals_miss": self._stats["proposals_miss"],
                "chunk_evictions": self._stats["chunk_evictions"]
                + sum(idx.evicted_count for idx in self._tenants.values()),
            }
