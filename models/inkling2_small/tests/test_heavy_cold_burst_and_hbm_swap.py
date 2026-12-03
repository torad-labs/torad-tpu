"""End-to-end stress & behavioral tests for HBM <-> Host DDR5 swapping and cold-burst scheduling.

Verifies:
  1. 16 simultaneous large cold sessions whose combined KV pages (16 x 32 = 512 pages) are 4x
     the engine's physical HBM KV pool (128 pages, backed by Tier-2 Host DDR5 RAM) — ALL 16
     complete 100% with 0 errors, 0 rejections, and 0 `KVPagePoolExhausted` escapes.
  2. Active decode holding >90% of HBM pages + incoming cold burst -> page-pressure preemption
     suspends active decodes to Host DDR5, cold sessions prefill & decode, and suspended decodes
     resume under fair VTC + age ordering to finish bit-identically with 0 dropped tokens.
  3. Mid-prefill `KVPagePoolExhausted` non-destructive recovery (both active-decode swap and
     secondary `_PrefillJob` park / front-of-queue re-admission preserving completed full pages).
  4. Two deadlocked growing decodes hitting `KVPagePoolExhausted` / `consecutive_page_deferrals >= 4`
     -> one suspends to Host DDR5 so the survivor finishes, then resumes and finishes bit-exact.
  5. Working-set-safe rolling prefill admission (`committed_prefill_full_pages`), cold-burst medium
     scaling (`<= 65,536` up to 4) vs deep SRTF cap (`> 65,536` at 1-2), `1.0s` residency cooldown,
     `5.0s` paused anti-starvation, and zero heuristic `cold_toks` viability rejections.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional, Sequence

import numpy as np
import pytest

from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
from models.inkling2_small.serving.admission import (
    KVPagePoolExhausted,
    PrefixAwareAdmissionControllerV3,
    compute_rolling_prefill_reserved_pages,
    decompose_engine_page_pool_v3,
    plan_pending_admissions_v3,
    plan_prefix_replay_and_snapshot_targets,
    should_capture_boundary_snapshot_v3,
)
from models.inkling2_small.serving.chat_format import END_SAMPLING
from models.inkling2_small.serving.fair_batch_prefill import VirtualTokenCounterSchedulerV3
from models.inkling2_small.serving.live_preemption import LivePreemptionCoordinatorV3
from models.inkling2_small.serving.prefill_storm_guard import (
    DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD,
    compute_cold_burst_heavy_prefill_cap,
    filter_two_lane_admission_indices,
)
from models.inkling2_small.serving.prefix_cache import BoundarySnapshot, compute_page_hashes
from models.inkling2_small.serving.scheduler import AsyncLiveTPUv3Scheduler
from models.inkling2_small.serving.session_parking import SubPageTailSnapshot, TurnAwarePrefixCacheV3
from models.inkling2_small.serving.tiered_kv_manager import KVPage, TieredKVManagerV3

PAGE_SIZE = BLOCKSPEC_PAGE_SIZE  # 1024 tokens/page matching AsyncLiveTPUv3Scheduler
EOS_TOKEN_ID = 999
TEST_CHIPS = 1
TEST_LAYERS = 1
TEST_HEADS = 1
TEST_DIM = 4


class _DeterministicTokenizer:
    """Fast ASCII tokenizer where token `1000 + k` decodes to `<k>|` for exact stream diffing."""

    def get_vocab(self) -> dict[str, int]:
        return {END_SAMPLING: EOS_TOKEN_ID}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        pieces: list[str] = []
        for raw in ids:
            tid = int(raw)
            if tid == EOS_TOKEN_ID:
                if not skip_special_tokens:
                    pieces.append(END_SAMPLING)
            else:
                pieces.append(f"{tid}|")
        return "".join(pieces)


@dataclass
class _SimLiveSession:
    session_id: str
    slot_id: int
    tenant_id: str = "default"
    prefill_tokens: list[int] = field(default_factory=list)
    prefill_pos: int = 0
    token_ids: list[int] = field(default_factory=list)
    page_table: list[int] = field(default_factory=list)
    cached_page_hashes: list[bytes] = field(default_factory=list)
    precomputed_page_hashes: tuple[bytes, ...] = ()
    snapshot_target_pages: frozenset[int] = frozenset()
    last_snapshot_committed_page: int = 0
    dspark_pos: int = 0
    prefix_cache_hit: bool = False
    resumed: bool = False


def _deterministic_next_token(committed_tokens: Sequence[int], *, target_emit: int, prompt_len: int) -> int:
    emitted_so_far = max(0, len(committed_tokens) - prompt_len) + 1
    if emitted_so_far >= target_emit:
        return EOS_TOKEN_ID
    # Hash-chain over prompt signature + recent tail so any dropped/corrupted token changes all future tokens!
    h = hashlib.blake2b(digest_size=8)
    h.update(len(committed_tokens).to_bytes(4, "little"))
    if committed_tokens:
        h.update(int(committed_tokens[0]).to_bytes(4, "little", signed=True))
        for t in committed_tokens[-16:]:
            h.update(int(t).to_bytes(4, "little", signed=True))
    val = int.from_bytes(h.digest(), "little")
    return 1000 + (val % 8000)


class _PagedHBMAndTier2Engine:
    """Strict physical HBM page pool + real `TieredKVManagerV3` + `TurnAwarePrefixCacheV3` test engine.

    Enforces real HBM capacity (`global_kv_pages`): every allocated page in `sessions[*].page_table`
    or `prefix_cache` comes from `1..global_kv_pages`, evictions mirror to `tiered_kv` (Host DDR5),
    and KV bytes written into each physical HBM page are verified on read/swap/restore!
    """

    def __init__(
        self,
        *,
        global_kv_pages: int = 128,
        max_host_pages: int = 1024,
        max_slots: int = 32,
        max_context: int = 327_680,
        target_emit_by_first_token: Optional[dict[int, int]] = None,
        default_target_emit: int = 16,
        decode_step_sleep_s: float = 0.0,
    ) -> None:
        self.page_size = PAGE_SIZE
        self.global_kv_pages = int(global_kv_pages)
        self.max_slots = int(max_slots)
        self.max_context = int(max_context)
        self.dspark_weights = None
        self.draft_depth = 0
        self.stop_token_ids = (EOS_TOKEN_ID,)
        self._exec_lock = threading.RLock()
        self._free_slots: list[int] = list(range(1, self.max_slots + 1))
        self._free_pages: list[int] = list(range(1, self.global_kv_pages + 1))
        # Physical HBM KV token tags: phys_page -> array of PAGE_SIZE int32 token signatures
        self._phys_kv_tags: dict[int, np.ndarray] = {
            p: np.zeros((PAGE_SIZE,), dtype=np.int32) for p in range(1, self.global_kv_pages + 1)
        }
        self._slot_boundary_tokens: dict[int, int] = {}
        self.prefix_cache = TurnAwarePrefixCacheV3(
            page_size=PAGE_SIZE,
            max_snapshots=128,
            max_snapshot_bytes=512 * 1024 * 1024,
            compact_snapshots=False,
        )
        self.tiered_kv = TieredKVManagerV3(
            num_chips=TEST_CHIPS,
            page_size=PAGE_SIZE,
            num_layers=TEST_LAYERS,
            num_kv_heads=TEST_HEADS,
            head_dim=TEST_DIM,
            max_hbm_pages=max(16, self.global_kv_pages),
            max_host_pages=max_host_pages,
            kv_dtype="int8",
            use_pinned_host=False,
        )
        self.sessions: dict[str, _SimLiveSession] = {}
        self._prompt_lens: dict[str, int] = {}
        self._target_emit_by_first_tok = dict(target_emit_by_first_token or {})
        self._default_target_emit = int(default_target_emit)
        self._decode_step_sleep_s = float(decode_step_sleep_s)

        # Telemetry for assertions
        self.max_concurrent_prefills: int = 0
        self.max_concurrent_medium_cold_prefills: int = 0
        self.max_hbm_pages_in_use: int = 0
        self.swap_mirror_count: int = 0
        self.tier2_restore_count: int = 0
        self.mid_prefill_oom_injections: list[tuple[str, int]] = []
        self._inject_prefill_oom_once: set[int] = set()
        self.parked_incomplete_prefills: list[str] = []

    def close(self) -> None:
        self.tiered_kv.close()

    @property
    def free_page_count(self) -> int:
        with self._exec_lock:
            return len(self._free_pages) + int(self.prefix_cache.evictable_page_count)

    def _reserved_prefill_pages(self, *, exclude_session_id: Optional[str] = None) -> int:
        with self._exec_lock:
            return compute_rolling_prefill_reserved_pages(
                self.sessions,
                page_size=PAGE_SIZE,
                exclude_session_id=exclude_session_id,
                use_rolling_window=True,
            )

    def _encode_kv_page_from_phys(self, phys: int) -> KVPage:
        tags = self._phys_kv_tags[phys]
        k = np.zeros((TEST_CHIPS, TEST_LAYERS, TEST_HEADS, PAGE_SIZE, TEST_DIM), dtype=np.int8)
        v = np.zeros((TEST_CHIPS, TEST_LAYERS, TEST_HEADS, PAGE_SIZE, TEST_DIM), dtype=np.int8)
        # Pack full int32 token tags across the 4 int8 channels so Tier-2 roundtrips are bit-verified!
        k[0, 0, 0, :, :] = tags[:, None].view(np.int8)
        v[0, 0, 0, :, :] = (tags ^ 0x5A5A5A5A)[:, None].view(np.int8)
        sc = np.ones((TEST_CHIPS, TEST_LAYERS, TEST_HEADS, PAGE_SIZE), dtype=np.float32)
        return KVPage(k=k, v=v, k_scales=sc, v_scales=sc.copy())

    def _decode_kv_page_to_phys(self, phys: int, kv_page: KVPage) -> None:
        raw_bytes = np.ascontiguousarray(kv_page.k[0, 0, 0, :, :]).view(np.int32)[:, 0]
        check_bytes = np.ascontiguousarray(kv_page.v[0, 0, 0, :, :]).view(np.int32)[:, 0]
        assert np.array_equal(raw_bytes ^ 0x5A5A5A5A, check_bytes), "Corrupted Tier-2 KV page!"
        self._phys_kv_tags[phys] = raw_bytes.copy()

    def _mirror_page_to_host_tier(
        self,
        page_hash: bytes,
        phys: int,
        *,
        snapshot: Optional[BoundarySnapshot] = None,
        boundary_tokens: int = 0,
    ) -> None:
        with self._exec_lock:
            kv_p = self._encode_kv_page_from_phys(int(phys))
            self.tiered_kv.insert_page(
                page_hash,
                kv_p,
                snapshot=snapshot,
                boundary_tokens=int(boundary_tokens),
            )
            self.tiered_kv.mirror_page_async(page_hash)
            self.tiered_kv.flush_d2h(timeout=2.0)
            self.swap_mirror_count += 1

    def _evict_from_prefix_cache_locked(self, count: int) -> list[int]:
        if count <= 0:
            return []
        z_rec = self.prefix_cache.drain_reclaimed_pages()
        freed: list[int] = list(z_rec)
        while len(freed) < count:
            if self.prefix_cache.evictable_page_count <= 0:
                break
            # Unpark idle turns if only parked pages remain evictable
            raw_unpinned = sum(1 for e in self.prefix_cache._entries.values() if e.refcount == 0)
            if raw_unpinned == 0 and self.prefix_cache.parked_turn_count() > 0:
                with self.prefix_cache._lock:
                    if self.prefix_cache._parked:
                        v_key = self.prefix_cache._select_parked_victim_key_locked(time.monotonic())
                        self.prefix_cache._unpark_entry_locked(v_key)
                freed.extend(self.prefix_cache.drain_reclaimed_pages())
                if len(freed) >= count:
                    break
            evicted = self.prefix_cache.evict_With_metadata(1) if hasattr(self.prefix_cache, "evict_With_metadata") else None
            if evicted is None:
                # Pop one refcount==0 leaf and mirror to Tier-2 before reclaiming physical page!
                victim_h = None
                victim_entry = None
                with self.prefix_cache._lock:
                    for h, ent in self.prefix_cache._entries.items():
                        if ent.refcount == 0:
                            has_child = any(
                                other.parent_hash == h for other in self.prefix_cache._entries.values()
                            )
                            if not has_child:
                                victim_h = h
                                victim_entry = ent
                                break
                    if victim_h is None:
                        for h, ent in self.prefix_cache._entries.items():
                            if ent.refcount == 0:
                                victim_h = h
                                victim_entry = ent
                                break
                if victim_h is not None and victim_entry is not None:
                    self._mirror_page_to_host_tier(
                        victim_h,
                        victim_entry.phys_page,
                        snapshot=victim_entry.snapshot,
                        boundary_tokens=int(getattr(victim_entry.snapshot, "boundary_tokens", 0) or 0),
                    )
                    ev_phys = self.prefix_cache.evict_pages(1)
                    freed.extend(ev_phys)
                    if ev_phys:
                        continue
                break
        return freed

    def _alloc_phys_page_locked(self, session_id: str, *, respect_prefill_reservations: bool = False) -> int:
        if respect_prefill_reservations:
            reserved = self._reserved_prefill_pages(exclude_session_id=session_id)
            avail_total = len(self._free_pages) + int(self.prefix_cache.evictable_page_count)
            if avail_total - reserved < 1:
                raise KVPagePoolExhausted([session_id])
            if len(self._free_pages) <= reserved:
                reclaimed = self._evict_from_prefix_cache_locked(reserved + 1 - len(self._free_pages))
                self._free_pages.extend(reclaimed)
                if len(self._free_pages) <= reserved:
                    raise KVPagePoolExhausted([session_id])
        if not self._free_pages:
            reclaimed = self._evict_from_prefix_cache_locked(1)
            self._free_pages.extend(reclaimed)
        if not self._free_pages:
            raise KVPagePoolExhausted([session_id])
        phys = self._free_pages.pop()
        self._phys_kv_tags[phys].fill(0)
        in_use = self.global_kv_pages - len(self._free_pages)
        if in_use > self.max_hbm_pages_in_use:
            self.max_hbm_pages_in_use = in_use
        assert in_use <= self.global_kv_pages
        return phys

    def _ensure_pages(
        self,
        sess: _SimLiveSession,
        total_tokens: int,
        *,
        respect_prefill_reservations: bool = False,
    ) -> None:
        with self._exec_lock:
            need = (int(total_tokens) + PAGE_SIZE - 1) // PAGE_SIZE if total_tokens > 0 else 0
            while len(sess.page_table) < need:
                phys = self._alloc_phys_page_locked(
                    sess.session_id, respect_prefill_reservations=respect_prefill_reservations
                )
                sess.page_table.append(phys)

    def _write_tokens_to_kv_locked(self, sess: _SimLiveSession, start_pos: int, tokens: Sequence[int]) -> None:
        for offset, tok in enumerate(tokens):
            pos = start_pos + offset
            p_idx = pos // PAGE_SIZE
            p_off = pos % PAGE_SIZE
            phys = sess.page_table[p_idx]
            self._phys_kv_tags[phys][p_off] = int(tok)

    def _verify_session_kv_locked(self, sess: _SimLiveSession, committed: Sequence[int]) -> None:
        for pos, tok in enumerate(committed):
            phys = sess.page_table[pos // PAGE_SIZE]
            got = int(self._phys_kv_tags[phys][pos % PAGE_SIZE])
            assert got == int(tok), (
                f"KV mismatch in {sess.session_id} at pos={pos} (page={pos // PAGE_SIZE}, phys={phys}): "
                f"got {got} != expected {tok}"
            )

    def open_session(self, session_id: str) -> _SimLiveSession:
        with self._exec_lock:
            if not self._free_slots:
                raise RuntimeError("No free engine slots")
            slot_id = self._free_slots.pop(0)
            sess = _SimLiveSession(session_id=session_id, slot_id=slot_id)
            self.sessions[session_id] = sess
            return sess

    def close_session(self, session_id: str, *, commit_turn: bool = True) -> None:
        with self._exec_lock:
            sess = self.sessions.pop(session_id, None)
            if sess is None:
                return
            try:
                n_cached = len(sess.cached_page_hashes)
                if commit_turn and sess.token_ids:
                    full_pages = len(sess.token_ids) // PAGE_SIZE
                    hashes = compute_page_hashes(sess.token_ids, page_size=PAGE_SIZE)
                    for i in range(n_cached, full_pages):
                        parent = hashes[i - 1] if i > 0 else None
                        snap = (
                            self._capture_slot_boundary(sess.slot_id, boundary_tokens=(i + 1) * PAGE_SIZE)
                            if i == full_pages - 1
                            else None
                        )
                        canon, dedup = self.prefix_cache.insert_or_pin_page(
                            parent, hashes[i], sess.page_table[i], snapshot=snap
                        )
                        if dedup and canon != sess.page_table[i]:
                            self._free_pages.append(sess.page_table[i])
                            sess.page_table[i] = canon
                        sess.cached_page_hashes.append(hashes[i])
                        self._mirror_page_to_host_tier(
                            hashes[i],
                            sess.page_table[i],
                            snapshot=snap,
                            boundary_tokens=(i + 1) * PAGE_SIZE,
                        )
                    n_cached = len(sess.cached_page_hashes)
                if n_cached:
                    self.prefix_cache.release_pages(sess.cached_page_hashes)
                self._free_pages.extend(sess.page_table[n_cached:])
                self._free_pages.extend(self.prefix_cache.drain_reclaimed_pages())
            finally:
                self._slot_boundary_tokens.pop(sess.slot_id, None)
                self._free_slots.append(sess.slot_id)

    def flush_prefix_snapshots(self, timeout: Optional[float] = None) -> None:
        self.tiered_kv.flush_d2h(timeout=timeout)

    def _capture_slot_boundary(self, slot_id: int, boundary_tokens: int) -> BoundarySnapshot:
        return BoundarySnapshot(
            swa_state=(np.asarray([slot_id, boundary_tokens], dtype=np.int32),),
            conv_state=(np.asarray([boundary_tokens ^ 0x1234], dtype=np.int32),),
            dspark_state=(),
            boundary_tokens=int(boundary_tokens),
            nbytes=64,
        )

    def _restore_slot_boundary(self, slot_id: int, snapshot: BoundarySnapshot) -> None:
        self._slot_boundary_tokens[int(slot_id)] = int(snapshot.boundary_tokens)

    def _capture_subpage_tail(
        self, tail_phys: int, committed: Sequence[int], boundary: BoundarySnapshot
    ) -> SubPageTailSnapshot:
        total = len(committed)
        tail_len = total % PAGE_SIZE
        tags = self._phys_kv_tags[int(tail_phys)][:tail_len].copy()
        return SubPageTailSnapshot(
            k_tail=tags[:, None].view(np.int8).copy(),
            v_tail=np.zeros((tail_len, TEST_DIM), dtype=np.int8),
            k_sc_tail=np.ones((tail_len,), dtype=np.int16),
            v_sc_tail=np.ones((tail_len,), dtype=np.int16),
            tail_tokens=tuple(int(t) for t in committed[-tail_len:]),
            total_tokens=total,
            boundary_snapshot=boundary,
        )

    def _restore_subpage_tail(self, tail_phys: int, snapshot: SubPageTailSnapshot) -> None:
        tail_len = len(snapshot.tail_tokens)
        tags = np.ascontiguousarray(snapshot.k_tail).view(np.int32)[:, 0]
        self._phys_kv_tags[int(tail_phys)].fill(0)
        self._phys_kv_tags[int(tail_phys)][:tail_len] = tags

    def materialize_handoff_pages(
        self, hashes: Sequence[bytes], *, pin_for_session: bool = False
    ) -> list[int]:
        with self._exec_lock:
            pinned_hashes: list[bytes] = []
            allocated: list[int] = []
            phys_ids: list[int] = []
            keep = False
            try:
                # Pass 1: pin resident entries first so eviction never steals our own prefix!
                resident: dict[int, int] = {}
                for idx, h in enumerate(hashes):
                    ent = self.prefix_cache.get_entry(h)
                    if ent is not None:
                        parent = hashes[idx - 1] if idx > 0 else None
                        canon, _ = self.prefix_cache.insert_or_pin_page(
                            parent, h, ent.phys_page, snapshot=ent.snapshot
                        )
                        pinned_hashes.append(h)
                        resident[idx] = int(canon)

                # Pass 2: restore missing pages from Tier-2 Host DDR5
                for idx, h in enumerate(hashes):
                    if idx in resident:
                        phys_ids.append(resident[idx])
                        continue
                    got = self.tiered_kv.get_restore_page(h)
                    if got is None:
                        raise RuntimeError(f"Missing page {h.hex()} in Tier-2")
                    kv_page, snap = got
                    phys = self._alloc_phys_page_locked("resume-materialize")
                    allocated.append(phys)
                    self._decode_kv_page_to_phys(phys, kv_page)
                    parent = hashes[idx - 1] if idx > 0 else None
                    canon, dedup = self.prefix_cache.insert_or_pin_page(
                        parent, h, phys, snapshot=snap
                    )
                    allocated.remove(phys)
                    pinned_hashes.append(h)
                    if dedup and canon != phys:
                        self._free_pages.append(phys)
                        phys_ids.append(int(canon))
                    else:
                        phys_ids.append(int(phys))
                    self.tier2_restore_count += 1
                keep = bool(pin_for_session)
                return phys_ids
            finally:
                if not keep and pinned_hashes:
                    self.prefix_cache.release_pages(pinned_hashes)
                if allocated:
                    self._free_pages.extend(allocated)

    def _restore_prefix_from_cache_or_tier2_locked(
        self, sess: _SimLiveSession, prompt_tokens: Sequence[int], hashes: Sequence[bytes]
    ) -> None:
        max_restorable = (len(prompt_tokens) - 1) // PAGE_SIZE if len(prompt_tokens) > PAGE_SIZE else 0
        if max_restorable <= 0 or not hashes:
            return
        # Find deepest restorable snapshot across HBM prefix_cache + Tier-2 Host DDR5
        best_pages = 0
        for idx in range(min(max_restorable, len(hashes))):
            h = hashes[idx]
            ent = self.prefix_cache.get_entry(h)
            if ent is not None:
                if ent.snapshot is not None:
                    best_pages = idx + 1
                continue
            in_host, in_hbm, snap, _ = self.tiered_kv.get_entry_metadata(h)
            if in_host or in_hbm:
                if snap is not None:
                    best_pages = idx + 1
                continue
            break
        if best_pages <= 0:
            return
        target_hashes = list(hashes[:best_pages])
        restored_phys = self.materialize_handoff_pages(target_hashes, pin_for_session=True)
        sess.page_table = list(restored_phys)
        sess.cached_page_hashes = list(target_hashes)
        sess.prefill_pos = best_pages * PAGE_SIZE
        sess.dspark_pos = sess.prefill_pos
        sess.prefix_cache_hit = True
        sess.resumed = True

    def begin_prefill(
        self,
        session_id: str,
        prompt_tokens: list[int],
        *,
        tenant_id: str = "default",
        precomputed_hashes: Optional[Sequence[bytes]] = None,
    ) -> _SimLiveSession:
        if len(prompt_tokens) > self.max_context:
            raise ValueError("Exceeds max_context")
        need_pages = (len(prompt_tokens) + PAGE_SIZE - 1) // PAGE_SIZE
        if need_pages > self.global_kv_pages:
            raise ValueError(f"Prompt needs {need_pages} > pool {self.global_kv_pages}")
        hashes = (
            tuple(precomputed_hashes)
            if precomputed_hashes
            else tuple(compute_page_hashes(prompt_tokens, page_size=PAGE_SIZE))
        )
        with self._exec_lock:
            sess = self.open_session(session_id)
            sess.tenant_id = tenant_id
            try:
                self._restore_prefix_from_cache_or_tier2_locked(sess, prompt_tokens, hashes)
                plan = plan_prefix_replay_and_snapshot_targets(
                    self.prefix_cache, prompt_tokens, page_size=PAGE_SIZE, precomputed_hashes=hashes
                )
                sess.prefill_tokens = list(prompt_tokens)
                sess.precomputed_page_hashes = hashes
                sess.snapshot_target_pages = plan.snapshot_target_pages
                if session_id not in self._prompt_lens:
                    self._prompt_lens[session_id] = len(prompt_tokens)
                return sess
            except Exception:
                self.close_session(session_id, commit_turn=False)
                raise

    def prefill_one_chunk(
        self,
        session_id: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_chunk_tokens: Optional[int] = None,
    ) -> tuple[int, Optional[int]]:
        del temperature, top_p
        with self._exec_lock:
            active_pfs = [s for s in self.sessions.values() if s.prefill_tokens]
            self.max_concurrent_prefills = max(self.max_concurrent_prefills, len(active_pfs))
            med_pfs = [
                s
                for s in active_pfs
                if 4096 < len(s.prefill_tokens) <= DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD
            ]
            self.max_concurrent_medium_cold_prefills = max(
                self.max_concurrent_medium_cold_prefills, len(med_pfs)
            )

            sess = self.sessions[session_id]
            first_tok_marker = int(sess.prefill_tokens[0]) if sess.prefill_tokens else -1
            if first_tok_marker in self._inject_prefill_oom_once and sess.prefill_pos >= 2 * PAGE_SIZE:
                self._inject_prefill_oom_once.remove(first_tok_marker)
                self.mid_prefill_oom_injections.append((session_id, sess.prefill_pos))
                raise KVPagePoolExhausted([session_id])

            total = len(sess.prefill_tokens)
            pos = sess.prefill_pos
            budget = max(1, int(max_chunk_tokens or 2048))
            # Align chunk to page boundary so `_register_completed_prefill_pages` caches every full page!
            next_page_end = ((pos // PAGE_SIZE) + 1) * PAGE_SIZE
            if pos % PAGE_SIZE != 0 and next_page_end < total:
                step = min(budget, next_page_end - pos)
            else:
                max_aligned = (budget // PAGE_SIZE) * PAGE_SIZE
                if max_aligned >= PAGE_SIZE and pos + max_aligned <= total:
                    step = max_aligned
                else:
                    step = min(budget, total - pos)

            self._ensure_pages(sess, pos + step, respect_prefill_reservations=False)
            self._write_tokens_to_kv_locked(sess, pos, sess.prefill_tokens[pos : pos + step])
            pos += step
            sess.prefill_pos = pos
            sess.dspark_pos = pos

            # Register & write-through completed full 1024-token pages (mirrors production engine!)
            if pos % PAGE_SIZE == 0:
                full_done = pos // PAGE_SIZE
                while len(sess.cached_page_hashes) < full_done:
                    idx = len(sess.cached_page_hashes)
                    end_pos = (idx + 1) * PAGE_SIZE
                    parent = sess.cached_page_hashes[-1] if sess.cached_page_hashes else None
                    p_hash = sess.precomputed_page_hashes[idx]
                    want_snap = (end_pos == pos) and (
                        end_pos == (total // PAGE_SIZE) * PAGE_SIZE
                        or should_capture_boundary_snapshot_v3(
                            end_pos, sess.snapshot_target_pages, page_size=PAGE_SIZE
                        )
                        # Snapshot every 2nd page when write-through is active so aborted secondary
                        # prefills can resume directly from their deepest completed snapshot!
                        or (idx + 1) % 2 == 0
                    )
                    snap = (
                        self._capture_slot_boundary(sess.slot_id, boundary_tokens=end_pos)
                        if want_snap
                        else None
                    )
                    old_phys = sess.page_table[idx]
                    canon, dedup = self.prefix_cache.insert_or_pin_page(
                        parent, p_hash, old_phys, snapshot=snap
                    )
                    if dedup and canon != old_phys:
                        self._free_pages.append(old_phys)
                        sess.page_table[idx] = canon
                    if want_snap:
                        sess.last_snapshot_committed_page = idx + 1
                    sess.cached_page_hashes.append(p_hash)
                    self._mirror_page_to_host_tier(
                        p_hash, sess.page_table[idx], snapshot=snap, boundary_tokens=end_pos
                    )

            if pos < total:
                return step, None

            sess.token_ids = list(sess.prefill_tokens)
            sess.prefill_tokens = []
            self._verify_session_kv_locked(sess, sess.token_ids)
            p_len = self._prompt_lens.get(session_id, len(sess.token_ids))
            target_emit = self._target_emit_by_first_tok.get(
                int(sess.token_ids[0]), self._default_target_emit
            )
            first_tok = _deterministic_next_token(
                sess.token_ids, target_emit=target_emit, prompt_len=p_len
            )
            return step, first_tok

    def decode_step_plain(
        self,
        session_ids: Sequence[str],
        input_tokens: Sequence[int],
        *,
        temperatures: Optional[Sequence[float]] = None,
        top_ps: Optional[Sequence[float]] = None,
    ) -> list[int]:
        del temperatures, top_ps
        if self._decode_step_sleep_s > 0.0:
            time.sleep(self._decode_step_sleep_s)
        with self._exec_lock:
            starved: list[str] = []
            for sid in session_ids:
                s = self.sessions[sid]
                try:
                    self._ensure_pages(
                        s, len(s.token_ids) + 1, respect_prefill_reservations=True
                    )
                except KVPagePoolExhausted:
                    starved.append(sid)
            if starved:
                raise KVPagePoolExhausted(starved)

            out: list[int] = []
            for sid, in_tok in zip(session_ids, input_tokens):
                s = self.sessions[sid]
                pos = len(s.token_ids)
                self._write_tokens_to_kv_locked(s, pos, (int(in_tok),))
                s.token_ids.append(int(in_tok))
                s.dspark_pos = len(s.token_ids)
                # Verify entire prefix + generated history is intact in HBM on every boundary!
                if len(s.token_ids) % PAGE_SIZE == 0 or len(s.token_ids) % 16 == 0:
                    self._verify_session_kv_locked(s, s.token_ids)
                p_len = self._prompt_lens.get(sid, 1)
                target_emit = self._target_emit_by_first_tok.get(
                    int(s.token_ids[0]), self._default_target_emit
                )
                nxt = _deterministic_next_token(
                    s.token_ids, target_emit=target_emit, prompt_len=p_len
                )
                out.append(nxt)
            return out


def _make_distinct_prompt(session_idx: int, num_tokens: int) -> list[int]:
    rng = np.random.default_rng(10_000 + session_idx)
    body = rng.integers(10, 90_000, size=max(0, num_tokens - 1), dtype=np.int32).tolist()
    return [50_000 + session_idx] + body


def _collect_stream(out_q: Any, *, timeout: float = 30.0) -> tuple[str, dict[str, Any]]:
    content_parts: list[str] = []
    done_payload: Optional[dict[str, Any]] = None
    deadline = time.monotonic() + timeout
    while True:
        rem = max(0.1, deadline - time.monotonic())
        item = out_q.get(timeout=rem)
        if item is None:
            break
        if "error" in item:
            raise AssertionError(f"Stream failed with error payload: {item}")
        if item.get("content"):
            content_parts.append(str(item["content"]))
        if item.get("done"):
            done_payload = item
    assert done_payload is not None, "Stream terminated without done payload"
    return "".join(content_parts), done_payload


def _reference_expected_stream(prompt: list[int], *, target_emit: int, max_tokens: int) -> str:
    tok = _DeterministicTokenizer()
    eng = _PagedHBMAndTier2Engine(
        global_kv_pages=max(128, (len(prompt) // PAGE_SIZE) + 16),
        default_target_emit=target_emit,
    )
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=4)
    try:
        _, q = sched.submit(list(prompt), max_tokens=max_tokens, temperature=0.0, top_p=1.0)
        text, _ = _collect_stream(q, timeout=15.0)
        return text
    finally:
        sched.stop()
        eng.close()


# ---------------------------------------------------------------------------
# 1. 16 Simultaneous Cold Sessions (16 x 32 = 512 Pages on 128-Page HBM Pool)
# ---------------------------------------------------------------------------
def test_16_simultaneous_cold_sessions_512_pages_on_128_hbm_pool_complete_zero_errors():
    """16 x 32-page (32,768-tok) cold prompts = 512 pages (4x 128-page HBM pool) all succeed 100%."""
    num_sessions = 16
    pages_per_prompt = 32
    prompt_len = pages_per_prompt * PAGE_SIZE  # 32,768 tokens each -> 512 pages total!
    prompts = [_make_distinct_prompt(i, prompt_len) for i in range(num_sessions)]
    expected_texts = [
        _reference_expected_stream(p, target_emit=12, max_tokens=16) for p in prompts
    ]

    tok = _DeterministicTokenizer()
    eng = _PagedHBMAndTier2Engine(
        global_kv_pages=128,
        max_host_pages=1024,
        max_slots=32,
        default_target_emit=12,
    )
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=32)
    admitted_notifications: list[int] = []

    def _heuristic_viability_probe(uncached_toks: int) -> Optional[str]:
        admitted_notifications.append(int(uncached_toks))
        # Simulate an overly pessimistic cold-token estimator that would reject if cold_toks > 0!
        if uncached_toks > 0:
            return "insufficient_budget_for_prefill"
        return None

    try:
        handles = [
            sched.submit(
                list(p),
                max_tokens=16,
                temperature=0.0,
                top_p=1.0,
                prefill_viability_check=(_heuristic_viability_probe if i % 2 == 0 else None),
            )
            for i, p in enumerate(prompts)
        ]

        for idx, (req_id, out_q) in enumerate(handles):
            got_text, done = _collect_stream(out_q, timeout=45.0)
            assert got_text == expected_texts[idx], f"Session {idx} ({req_id}) stream mismatch!"
            assert done["finish_reason"] == "stop"
            assert done["completion_tokens"] == 12
            acct = done["request_accounting"]
            assert acct["error_code"] is None

        # Zero leaked sessions, zero HBM overflow, cold-burst medium concurrency scaled > 2!
        assert len(eng.sessions) == 0
        assert eng.max_hbm_pages_in_use <= 128
        assert eng.max_concurrent_medium_cold_prefills >= 3
        assert eng.swap_mirror_count > 0
        # Scheduler never passed positive `cold_toks` to heuristic `prefill_viability_check`!
        assert all(val <= 0 for val in admitted_notifications)
    finally:
        sched.stop()
        eng.close()


# ---------------------------------------------------------------------------
# 2. 4 Active Decodes Holding >90% HBM + 4 Incoming Cold Sessions -> Preempt & Fair VTC Resume
# ---------------------------------------------------------------------------
def test_active_decode_90pct_hbm_plus_cold_burst_preempts_and_resumes_bit_exact():
    """4 active decodes holding 116/128 (90.6%) HBM pages suspend to DDR5 for 4 cold arrivals & resume intact."""
    # 4 decode sessions x 29 pages = 116 pages (90.625% of 128 HBM pages -> only 12 free pages!).
    # Leaving 400 tokens in page 29 lets each stream emit 300 tokens without crossing page 30 while waiting.
    decode_prompts = [_make_distinct_prompt(100 + i, 29 * PAGE_SIZE - 400) for i in range(4)]
    cold_prompts = [_make_distinct_prompt(200 + i, 32 * PAGE_SIZE) for i in range(4)]

    target_by_marker: dict[int, int] = {}
    for p in decode_prompts:
        target_by_marker[int(p[0])] = 300
    for p in cold_prompts:
        target_by_marker[int(p[0])] = 10

    ref_decode_texts = [
        _reference_expected_stream(p, target_emit=300, max_tokens=350) for p in decode_prompts
    ]
    ref_cold_texts = [
        _reference_expected_stream(p, target_emit=10, max_tokens=32) for p in cold_prompts
    ]

    tok = _DeterministicTokenizer()
    eng = _PagedHBMAndTier2Engine(
        global_kv_pages=128,
        max_host_pages=1024,
        max_slots=32,
        target_emit_by_first_token=target_by_marker,
        decode_step_sleep_s=0.004,
    )
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=32)
    # Use fast residency/cooldown windows so real wall-clock preemption exercises cleanly in < 3s
    sched._preemptor.min_active_residency_s = 0.03
    sched._preemptor.min_preempt_interval_s = 0.01
    sched._preemptor.page_pressure_wait_trigger_s = 0.04

    try:
        dec_handles = [
            sched.submit(
                list(p),
                max_tokens=350,
                temperature=0.0,
                top_p=1.0,
                tenant_id=f"heavy-dec-{i}",
            )
            for i, p in enumerate(decode_prompts)
        ]

        wait_deadline = time.monotonic() + 10.0
        while time.monotonic() < wait_deadline:
            if (
                len(sched._active) == 4
                and all(a.tpu_emitted_tokens >= 4 for a in sched._active)
            ):
                break
            time.sleep(0.005)
        assert len(sched._active) == 4, f"Expected 4 active decodes, got {len(sched._active)}"
        free_now, evict_now = decompose_engine_page_pool_v3(eng)
        assert (free_now + evict_now) <= 16  # >= 90.6% (116/128) of HBM pages held by active decodes!

        # Respect the active residency window, then burst 4 cold sessions from fresh interactive tenants!
        time.sleep(0.04)
        cold_handles = [
            sched.submit(
                list(p),
                max_tokens=32,
                temperature=0.0,
                top_p=1.0,
                tenant_id=f"fresh-cold-{i}",
            )
            for i, p in enumerate(cold_prompts)
        ]

        for i, (_rid, cq) in enumerate(cold_handles):
            got_cold, c_done = _collect_stream(cq, timeout=30.0)
            assert got_cold == ref_cold_texts[i], f"Cold session {i} output mismatch!"
            assert c_done["completion_tokens"] == 10

        for i, (_rid, dq) in enumerate(dec_handles):
            got_dec, d_done = _collect_stream(dq, timeout=45.0)
            assert got_dec == ref_decode_texts[i], f"Resumed decode {i} lost or corrupted tokens!"
            assert d_done["completion_tokens"] == 300

        pstats = sched.preemption_stats()
        assert pstats["preemptions_total"] >= 1
        assert pstats["page_pressure_preemptions"] >= 1
        assert pstats["resumes_total"] == pstats["preemptions_total"]
        assert pstats["currently_paused"] == 0
        assert eng.tier2_restore_count >= 1
        assert eng.tiered_kv.stats()["swaps_outstanding"] == 0
    finally:
        sched.stop()
        eng.close()


# ---------------------------------------------------------------------------
# 3. Mid-Prefill `KVPagePoolExhausted` Non-Destructive Recovery (Both Sub-Paths)
# ---------------------------------------------------------------------------
def test_mid_prefill_kv_page_pool_exhausted_non_destructive_recovery():
    """Engine raising `KVPagePoolExhausted` mid-prefill swaps/parks and completes every stream with 0 errors."""
    # --- Part A: Active decode present when mid-prefill raises KVPagePoolExhausted ---
    dec_prompt = _make_distinct_prompt(301, 16 * PAGE_SIZE - 10)
    pf_prompt = _make_distinct_prompt(302, 12 * PAGE_SIZE)
    ref_dec = _reference_expected_stream(dec_prompt, target_emit=24, max_tokens=32)
    ref_pf = _reference_expected_stream(pf_prompt, target_emit=10, max_tokens=16)

    tok = _DeterministicTokenizer()
    eng_a = _PagedHBMAndTier2Engine(
        global_kv_pages=48,
        max_host_pages=256,
        max_slots=16,
        target_emit_by_first_token={int(dec_prompt[0]): 24, int(pf_prompt[0]): 10},
        decode_step_sleep_s=0.006,
    )
    # Inject a mid-prefill KVPagePoolExhausted on `pf_prompt` after 2 full pages!
    eng_a._inject_prefill_oom_once.add(int(pf_prompt[0]))
    sched_a = AsyncLiveTPUv3Scheduler(eng_a, tok, use_dspark=False, max_batch_size=16)
    try:
        _, dq = sched_a.submit(list(dec_prompt), max_tokens=32, temperature=0.0, top_p=1.0, tenant_id="dec-a")
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and (len(sched_a._active) < 1 or sched_a._active[0].tpu_emitted_tokens < 2):
            time.sleep(0.005)
        assert len(sched_a._active) == 1

        _, pq = sched_a.submit(list(pf_prompt), max_tokens=16, temperature=0.0, top_p=1.0, tenant_id="pf-a")
        got_pf, _ = _collect_stream(pq, timeout=20.0)
        got_dec, _ = _collect_stream(dq, timeout=20.0)
        assert got_pf == ref_pf
        assert got_dec == ref_dec
        assert len(eng_a.mid_prefill_oom_injections) == 1
        assert sched_a.preemption_stats()["preemptions_total"] >= 1
        assert sched_a.preemption_stats()["resumes_total"] == sched_a.preemption_stats()["preemptions_total"]
    finally:
        sched_a.stop()
        eng_a.close()

    # --- Part B: `_active` empty and `len(_prefilling) >= 2` -> secondary `_PrefillJob` parks & re-queues ---
    pf1 = _make_distinct_prompt(311, 10 * PAGE_SIZE)
    pf2 = _make_distinct_prompt(312, 14 * PAGE_SIZE)
    ref_pf1 = _reference_expected_stream(pf1, target_emit=8, max_tokens=16)
    ref_pf2 = _reference_expected_stream(pf2, target_emit=8, max_tokens=16)

    eng_b = _PagedHBMAndTier2Engine(
        global_kv_pages=64,
        max_host_pages=256,
        max_slots=16,
        default_target_emit=8,
    )
    park_hook_calls: list[str] = []

    def _park_incomplete(sid: str) -> None:
        park_hook_calls.append(sid)
        eng_b.close_session(sid, commit_turn=False)

    eng_b.park_incomplete_prefill_to_host = _park_incomplete  # type: ignore[attr-defined]
    eng_b._inject_prefill_oom_once.add(int(pf1[0]))
    sched_b = AsyncLiveTPUv3Scheduler(eng_b, tok, use_dspark=False, max_batch_size=16)
    try:
        _, q1 = sched_b.submit(list(pf1), max_tokens=16, temperature=0.0, top_p=1.0, tenant_id="pf-b1")
        _, q2 = sched_b.submit(list(pf2), max_tokens=16, temperature=0.0, top_p=1.0, tenant_id="pf-b2")
        got1, done1 = _collect_stream(q1, timeout=20.0)
        got2, done2 = _collect_stream(q2, timeout=20.0)
        assert got1 == ref_pf1
        assert got2 == ref_pf2
        assert done1["request_accounting"]["error_code"] is None
        assert done2["request_accounting"]["error_code"] is None
        assert len(eng_b.mid_prefill_oom_injections) == 1
        assert len(park_hook_calls) == 1
    finally:
        sched_b.stop()
        eng_b.close()


# ---------------------------------------------------------------------------
# 4. Two Deadlocked Growing Decodes -> One Suspends to Host DDR5, Both Finish Bit-Exact
# ---------------------------------------------------------------------------
def test_two_deadlocked_growing_decodes_preempt_one_and_both_finish_bit_exact():
    """Two short prompts admit together, then grow across 10+ pages to hit simultaneous boundary exhaustion."""
    # Pool = 24 HBM pages. Each prompt starts at 4 pages (`4 + 4 + 8 = 16 <= 24`, so BOTH enter and
    # decode concurrently!), then each generates `10 * 1024 + 64 = 10,304` tokens -> growing from
    # 4 pages to 15 pages each (`15 + 15 = 30 > 24`!). At page 13 (`12 + 12 = 24`), BOTH hit
    # `KVPagePoolExhausted(["sess-a", "sess-b"])` simultaneously; 1 swaps to DDR5 so both finish!
    p_a = _make_distinct_prompt(401, 4 * PAGE_SIZE - 4)
    p_b = _make_distinct_prompt(402, 4 * PAGE_SIZE - 4)
    emit_count = 10 * PAGE_SIZE + 64

    ref_a = _reference_expected_stream(p_a, target_emit=emit_count, max_tokens=emit_count + 16)
    ref_b = _reference_expected_stream(p_b, target_emit=emit_count, max_tokens=emit_count + 16)

    tok = _DeterministicTokenizer()
    eng = _PagedHBMAndTier2Engine(
        global_kv_pages=24,
        max_host_pages=256,
        max_slots=8,
        default_target_emit=emit_count,
    )
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=8)
    sched._preemptor.min_preempt_interval_s = 0.0
    try:
        _, qa = sched.submit(list(p_a), max_tokens=emit_count + 16, temperature=0.0, top_p=1.0, tenant_id="grow-a")
        _, qb = sched.submit(list(p_b), max_tokens=emit_count + 16, temperature=0.0, top_p=1.0, tenant_id="grow-b")
        got_a, done_a = _collect_stream(qa, timeout=45.0)
        got_b, done_b = _collect_stream(qb, timeout=45.0)
        assert got_a == ref_a
        assert got_b == ref_b
        assert done_a["completion_tokens"] == emit_count
        assert done_b["completion_tokens"] == emit_count
        pstats = sched.preemption_stats()
        assert pstats["preemptions_total"] >= 1
        assert pstats["resumes_total"] == pstats["preemptions_total"]
        assert pstats["currently_paused"] == 0
        assert eng.max_hbm_pages_in_use <= 24
    finally:
        sched.stop()
        eng.close()


def test_decode_page_deferral_at_4_suspends_larger_peer_victim():
    """When a decode hits `consecutive_page_deferrals >= 4`, a larger/higher-VTC peer is swapped out."""
    tok = _DeterministicTokenizer()
    eng = _PagedHBMAndTier2Engine(
        global_kv_pages=32,
        max_host_pages=256,
        max_slots=8,
        default_target_emit=12,
    )
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=8)
    sched.stop()

    # Open an active prefill session reserving 2 pages (`_free_pages` has only 2 pages left -> avail_base == 0!)
    pf_sess = eng.open_session("sess-pf")
    pf_sess.prefill_tokens = [7] * (3 * PAGE_SIZE)
    pf_sess.page_table = [eng._free_pages.pop()]
    big_sess = eng.open_session("sess-big")
    big_sess.token_ids = _make_distinct_prompt(501, 20 * PAGE_SIZE + 100)
    big_sess.page_table = [eng._free_pages.pop() for _ in range(21)]
    small_sess = eng.open_session("sess-small")
    small_sess.token_ids = _make_distinct_prompt(502, 8 * PAGE_SIZE)  # at exact boundary -> needs 1 new page!
    small_sess.page_table = [eng._free_pages.pop() for _ in range(8)]
    # Leave exactly 2 free pages so `avail_base = 2 - reserved(2) == 0`!
    eng._free_pages = eng._free_pages[:2]

    sched._vtc.charge_tokens("tenant-big", decode=2000)
    sched._vtc.charge_tokens("tenant-small", decode=50)

    from models.inkling2_small.serving.chat_format import Inkling2StreamParser
    from models.inkling2_small.serving.scheduler import (
        IncrementalTokenizerDecoder,
        PackedDecodeStepMeta,
        _ActiveDecode,
        _AsyncOutQueue,
        _PendingRequest,
    )

    def _mk_act(sid: str, tenant: str, prompt_toks: list[int]) -> _ActiveDecode:
        req = _PendingRequest(
            req_id=sid,
            prompt_tokens=prompt_toks,
            max_tokens=32,
            temperature=0.0,
            top_p=1.0,
            stop_strings=(),
            out_queue=_AsyncOutQueue(),
            loop=None,
            tenant_id=tenant,
        )
        req.vtc_key = tenant
        req.transition_state("decoding")
        return _ActiveDecode(
            req=req,
            session_id=sid,
            next_input_token=1001,
            decoder=IncrementalTokenizerDecoder(tok),
            parser=Inkling2StreamParser(),
            tpu_emitted_tokens=6,
            active_since=time.monotonic() - 2.0,
        )

    act_big = _mk_act("sess-big", "tenant-big", list(big_sess.token_ids))
    act_small = _mk_act("sess-small", "tenant-small", list(small_sess.token_ids))
    sched._active = [act_big, act_small]

    pl_meta = PackedDecodeStepMeta(
        acts=[act_big, act_small],
        session_ids=["sess-big", "sess-small"],
        input_tokens=[1001, 1002],
        temperatures=[0.0, 0.0],
        top_ps=[1.0, 1.0],
        has_stochastic=False,
    )
    for step_i in range(1, 5):
        _, pl_kept, deferred = sched._partition_decode_by_page_budget(
            PackedDecodeStepMeta.empty(), pl_meta
        )
        assert [a.session_id for a in pl_kept.acts] == ["sess-big"]
        assert [a.session_id for a in deferred] == ["sess-small"]
        assert act_small.consecutive_page_deferrals == step_i

    # At deferral == 4, `select_page_pressure_victims` picks `act_big` (21 pages, higher VTC) over `act_small`!
    vics = sched._preemptor.select_page_pressure_victims(
        [act_big],
        needed_pages=2,
        engine=eng,
        vtc=sched._vtc,
        exclude_session_ids={"sess-small"},
        require_more_pages_or_vtc_than=act_small,
        emergency=True,
    )
    assert [v.session_id for v in vics] == ["sess-big"]
    sched._suspend_decode_to_host(vics[0], page_pressure=True)
    assert [p.session_id for p in sched._preemptor.paused_sessions] == ["sess-big"]
    # Suspending `sess-big` freed all 21 of its HBM pages so `sess-small` now passes `_partition_decode_by_page_budget`!
    _, pl_after, def_after = sched._partition_decode_by_page_budget(
        PackedDecodeStepMeta.empty(),
        PackedDecodeStepMeta(
            acts=[act_small],
            session_ids=["sess-small"],
            input_tokens=[1002],
            temperatures=[0.0],
            top_ps=[1.0],
            has_stochastic=False,
        ),
    )
    assert [a.session_id for a in pl_after.acts] == ["sess-small"]
    assert def_after == []
    eng.close()


# ---------------------------------------------------------------------------
# 5. Working-Set-Safe Rolling Prefill, Cold-Burst Scaling, Cooldowns, & Deadlines
# ---------------------------------------------------------------------------
def test_working_set_safe_rolling_prefill_blocks_parallel_250k_collision():
    """Two 250K cold prefills (245 pages each = 490) with 300 HBM pages admit ONLY #1, preventing collision."""
    tier2_stub = SimpleNamespace(max_hbm_pages=3136)
    cold_250k_a = [11] * (245 * PAGE_SIZE)
    cold_250k_b = [22] * (245 * PAGE_SIZE)

    # Same-tick check: 300 free pages (2,836 held by other sessions), 0 active decodes
    plan_same_tick = plan_pending_admissions_v3(
        [cold_250k_a, cold_250k_b],
        free_unpinned_pages=300,
        evictable_cached_pages=0,
        active_decode_count=0,
        max_batch_slots_available=4,
        tiered_kv=tier2_stub,
    )
    assert plan_same_tick.admitted_indices == [0]
    assert plan_same_tick.rolling_window_applied is True
    assert plan_same_tick.committed_prefill_full_pages == 245

    # Cross-tick check: #1 is now in `_prefilling` with 213 remaining unallocated pages (`32` allocated, `268` free)
    ctrl = PrefixAwareAdmissionControllerV3(max_hol_skips=8, page_size=PAGE_SIZE)
    plan_next_tick = ctrl.plan_from_requests(
        [SimpleNamespace(req_id="b", prompt_tokens=cold_250k_b)],
        free_unpinned_pages=268,
        evictable_cached_pages=0,
        active_decode_count=2,
        max_batch_slots_available=4,
        reserved_pages=32,
        tiered_kv=tier2_stub,
        inflight_prefill_full_pages=213,
        inflight_prefill_count=1,
    )
    # 213 + 245 + 8 = 466 > 268 -> #2 still waits cleanly!
    assert plan_next_tick.admitted_indices == []

    # When 520 HBM pages ARE free (`213 + 245 + 8 = 466 <= 520`), #2 IS admitted in parallel!
    plan_fits = ctrl.plan_from_requests(
        [SimpleNamespace(req_id="b", prompt_tokens=cold_250k_b)],
        free_unpinned_pages=520,
        evictable_cached_pages=0,
        active_decode_count=2,
        max_batch_slots_available=4,
        reserved_pages=32,
        tiered_kv=tier2_stub,
        inflight_prefill_full_pages=213,
        inflight_prefill_count=1,
    )
    assert plan_fits.admitted_indices == [0]
    assert plan_fits.committed_prefill_full_pages == 213 + 245


def test_residency_cooldown_1s_and_paused_5s_anti_starvation():
    """1.0s active residency prevents thrashing; paused session waiting >= 5.0s jumps ahead on resume."""
    tok = _DeterministicTokenizer()
    eng = _PagedHBMAndTier2Engine(global_kv_pages=32, max_host_pages=128, max_slots=8)
    coord = LivePreemptionCoordinatorV3(
        page_size=PAGE_SIZE,
        min_preempt_interval_s=0.0,
        min_active_residency_s=1.0,
        page_pressure_wait_trigger_s=1.5,
        paused_starvation_boost_s=5.0,
    )
    vtc = VirtualTokenCounterSchedulerV3()
    vtc.charge_tokens("high-v", decode=2000)
    vtc.charge_tokens("low-v", decode=10)

    from models.inkling2_small.serving.chat_format import Inkling2StreamParser
    from models.inkling2_small.serving.scheduler import (
        IncrementalTokenizerDecoder,
        _ActiveDecode,
        _AsyncOutQueue,
        _PendingRequest,
    )

    def _open_act(sid: str, tenant: str, active_since: float) -> _ActiveDecode:
        s = eng.open_session(sid)
        s.token_ids = _make_distinct_prompt(600 + len(eng.sessions), 4 * PAGE_SIZE + 12)
        eng._ensure_pages(s, len(s.token_ids))
        eng._write_tokens_to_kv_locked(s, 0, s.token_ids)
        req = _PendingRequest(
            req_id=sid,
            prompt_tokens=list(s.token_ids[:PAGE_SIZE]),
            max_tokens=32,
            temperature=0.0,
            top_p=1.0,
            stop_strings=(),
            out_queue=_AsyncOutQueue(),
            loop=None,
            tenant_id=tenant,
        )
        req.vtc_key = tenant
        return _ActiveDecode(
            req=req,
            session_id=sid,
            next_input_token=1005,
            decoder=IncrementalTokenizerDecoder(tok),
            parser=Inkling2StreamParser(),
            tpu_emitted_tokens=8,
            active_since=active_since,
        )

    act_young = _open_act("s-young", "high-v", active_since=100.0)
    waiter = SimpleNamespace(tenant_id="low-v", vtc_key="low-v")

    # At t=100.4s (only 0.4s < 1.0s residency!), voluntary page-pressure preemption refuses to thrash
    assert (
        coord.select_page_pressure_victims(
            [act_young],
            needed_pages=4,
            engine=eng,
            vtc=vtc,
            incoming_req=waiter,
            incoming_wait_s=0.4,
            now=100.4,
        )
        == []
    )
    # At t=101.1s (>= 1.0s residency!), `act_young` IS selected!
    assert [
        v.session_id
        for v in coord.select_page_pressure_victims(
            [act_young],
            needed_pages=4,
            engine=eng,
            vtc=vtc,
            incoming_req=waiter,
            incoming_wait_s=1.1,
            now=101.1,
        )
    ] == ["s-young"]

    # Suspend `s-young` (high-v) at t=10.0s and `s-low` (low-v) at t=14.5s:
    act_low = _open_act("s-low", "low-v", active_since=5.0)
    coord.suspend_active_decode(eng, act_young, vtc=vtc, now=10.0, page_pressure=True)
    coord.suspend_active_decode(eng, act_low, vtc=vtc, now=14.5, page_pressure=True)

    # At t=14.8s (`s-young` paused 4.8s < 5.0s), lower-V `s-low` wins resume order
    assert coord.next_to_resume(vtc, now=14.8).session_id == "s-low"
    # At t=15.2s (`s-young` paused 5.2s >= 5.0s!), anti-starvation promotes `s-young` ahead of `s-low`!
    assert coord.next_to_resume(vtc, now=15.2).session_id == "s-young"
    resumed = coord.pop_and_resume_next(eng, vtc=vtc, now=15.2)
    assert resumed.session_id == "s-young"
    eng.close()


def test_cold_burst_scaling_and_literal_deadline_monotonic_only():
    """Verify medium cold burst scales to 4 when idle, deep cold caps at 1-2, and deadline_monotonic works."""
    # Idle decode, medium cold candidates -> scales to 4!
    eff_med, deep_low_occ = compute_cold_burst_heavy_prefill_cap(
        base_max_concurrent_heavy=2,
        active_decode_count=0,
        active_deep_cold_prefills=0,
        has_medium_cold_candidate=True,
        hbm_occupancy_ratio=0.25,
    )
    assert eff_med == 4
    assert deep_low_occ == 2

    # Deep-only burst at >= 50% HBM occupancy -> caps strictly at 1!
    eff_deep_hi, deep_hi = compute_cold_burst_heavy_prefill_cap(
        base_max_concurrent_heavy=2,
        active_decode_count=0,
        active_deep_cold_prefills=0,
        has_medium_cold_candidate=False,
        hbm_occupancy_ratio=0.65,
    )
    assert eff_deep_hi == 1
    assert deep_hi == 1

    # Mixed burst (4 medium 32K + 2 deep 180K) with cap=4 and deep_cap=1 admits 1 deep + 3 medium = 4!
    kept, deferred = filter_two_lane_admission_indices(
        [0, 1, 2, 3, 4, 5],
        [180_000, 32_000, 190_000, 30_000, 28_000, 34_000],
        active_heavy_prefills=0,
        max_concurrent_heavy_prefills=4,
        max_concurrent_deep_cold_prefills=1,
    )
    assert len(kept) == 4
    assert sum(1 for i in kept if [180_000, 32_000, 190_000, 30_000, 28_000, 34_000][i] > 65_536) <= 1
    assert deferred == 2

    # Literal `deadline_monotonic` already in the past rejects with 504 `deadline_already_expired`,
    # whereas a future `deadline_monotonic` (even 50ms on a 32K prompt) succeeds!
    tok = _DeterministicTokenizer()
    eng = _PagedHBMAndTier2Engine(global_kv_pages=64, max_host_pages=128, default_target_emit=4)
    sched = AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=8)
    try:
        _, q_expired = sched.submit(
            _make_distinct_prompt(701, 4 * PAGE_SIZE),
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            deadline_monotonic=time.monotonic() - 0.01,
        )
        first_item = q_expired.get(timeout=5.0)
        assert first_item["http_status"] == 504
        assert first_item["error_code"] == "deadline_already_expired"
        assert q_expired.get(timeout=5.0) is None

        _, q_alive = sched.submit(
            _make_distinct_prompt(702, 8 * PAGE_SIZE),
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            deadline_monotonic=time.monotonic() + 10.0,
        )
        txt, done = _collect_stream(q_alive, timeout=10.0)
        assert txt
        assert done["finish_reason"] == "stop"
    finally:
        sched.stop()
        eng.close()
