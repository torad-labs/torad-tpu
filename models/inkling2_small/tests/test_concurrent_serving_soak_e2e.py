# cython: annotation_typing=False
"""Concurrent multi-session E2E serving soak & anti-starvation stress tests.

Exercises the real serving stack end-to-end over `httpx.AsyncClient(ASGITransport)` with
zero external network sockets and a fast deterministic mock TPU v5p engine:
  - `ContinuousBatchingSchedulerV3` (`AsyncLiveTPUv3Scheduler`)
  - `PrefillStormGuard` + `choose_prefill_pass_indices` anti-starvation floor
  - `TurnAwarePrefixCacheV3` (1,024-token page prefix cache + sub-page parked turns)
  - `TieredKVManagerV3` (HBM3 <-> Host DDR5 write-through mirror, TTL demotion, & restore)
  - FastAPI `build_v3_app` (`/v1/chat/completions`, `/v1/messages`, `/metrics`, `/metrics/prometheus`)

Explicitly covers production failure modes:
  (a) Mixed-traffic anti-starvation: continuous rapid warm-cached turns alongside an
      >= 8,192-token cold prompt AND a parked-turn continuation -> bounded latency, zero starvation.
  (b) Concurrent streaming `/v1/chat/completions` + `/v1/messages` (with `stop_sequences`,
      `Idempotency-Key`, `TORAD_TPU_ENFORCE_RATE_LIMITS=1`), mid-stream client disconnects,
      and concurrent `GET /metrics` + `GET /metrics/prometheus` scraping -> zero leaked
      slots/pages, zero leaked rate-limiter quota, zero wedged `Idempotency-Key`, fast
      non-blocking `/metrics`, valid Anthropic SSE `output_tokens` + no `end_turn` after
      `error`, and escaped Prometheus labels.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import re
import socket
import threading
import time
from typing import Any, Optional, Sequence

import httpx
import ml_dtypes
import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
from models.inkling2_small.serving.admission import (
    plan_prefix_replay_and_snapshot_targets,
    should_capture_boundary_snapshot_v3,
)
from models.inkling2_small.serving.chat_format import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    END_SAMPLING,
    ENDOFTEXT,
    MSG_MODEL,
)
from models.inkling2_small.serving.http_app import build_v3_app
from models.inkling2_small.serving.prefill_storm_guard import PrefillStormGuard
from models.inkling2_small.serving.prefix_cache import BoundarySnapshot, hash_page
from models.inkling2_small.serving.prometheus_fleet_exporter import (
    merge_prometheus_text_blocks,
)
from models.inkling2_small.serving.scheduler import (
    AsyncLiveTPUv3Scheduler,
    resolve_stop_token_ids,
)
from models.inkling2_small.serving.session_parking import (
    SubPageTailSnapshot,
    TurnAwarePrefixCacheV3,
)
from models.inkling2_small.serving.tenant_rate_limit_headers_and_token_bucket import (
    TenantRateLimitQuotaV3,
)
from models.inkling2_small.serving.tiered_kv_manager import KVPage, TieredKVManagerV3

# Production continuous-batching v3 scheduler alias
ContinuousBatchingSchedulerV3 = AsyncLiveTPUv3Scheduler

BF16 = ml_dtypes.bfloat16

MARKER_STOP_STREAM = "[TRIGGER_STOP_SEQ]"
MARKER_PREFILL_ERROR = "[TRIGGER_PREFILL_ERROR]"
MARKER_DECODE_ERROR = "[TRIGGER_DECODE_ERROR]"
MARKER_LONG_STREAM = "[TRIGGER_LONG_STREAM]"
_TARGET_TAG_RE = re.compile(r"\[TARGET:([A-Za-z0-9_-]+)\]")


def _build_soak_tokenizer() -> Tokenizer:
    """Build a deterministic byte-level BPE tokenizer supporting all Inkling 2 control tokens."""
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    specials = [
        "<unk>",
        "<|message_system|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|content_xml|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|endoftext|>",
    ]
    trainer = BpeTrainer(
        vocab_size=384,
        special_tokens=specials,
        initial_alphabet=ByteLevel.alphabet(),
    )
    tok.train_from_iterator(
        [
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi ",
            "workspace module function scheduler cache page token latency throughput session turn ",
            "STOP <<STOP>> TRIGGER_STOP_SEQ TRIGGER_PREFILL_ERROR TRIGGER_DECODE_ERROR TRIGGER_LONG_STREAM ",
            "0123456789 {}:;,.\"\\/\n",
        ],
        trainer=trainer,
    )
    return tok


def _make_boundary_snapshot(boundary_tokens: int) -> BoundarySnapshot:
    seed = int(boundary_tokens) % 97
    swa = tuple(np.full((2, 2), seed + i, dtype=np.int8) for i in range(5))
    conv = tuple(np.full((2, 2), 11 + i, dtype=np.int16) for i in range(4))
    dspark = tuple(np.full((2, 2), 3.0 + i, dtype=np.float32) for i in range(7))
    return BoundarySnapshot(
        swa_state=swa,
        conv_state=conv,
        dspark_state=dspark,
        boundary_tokens=int(boundary_tokens),
    )


def _make_tail_snapshot(
    prompt_and_gen_tokens: Sequence[int],
    page_size: int,
    boundary_snapshot: BoundarySnapshot,
) -> SubPageTailSnapshot:
    total = len(prompt_and_gen_tokens)
    tail_len = total % page_size
    assert tail_len > 0
    tail_toks = tuple(int(t) for t in prompt_and_gen_tokens[total - tail_len :])
    return SubPageTailSnapshot(
        k_tail=np.zeros((tail_len, 4), dtype=np.int8),
        v_tail=np.zeros((tail_len, 4), dtype=np.int8),
        k_sc_tail=np.ones((tail_len, 1), dtype=np.int16),
        v_sc_tail=np.ones((tail_len, 1), dtype=np.int16),
        tail_tokens=tail_toks,
        total_tokens=total,
        boundary_snapshot=boundary_snapshot,
    )


class _MockTPUDevice:
    def memory_stats(self) -> dict[str, int]:
        gib = 1024**3
        return {"bytes_limit": int(95.73 * gib), "bytes_in_use": int(74.20 * gib)}


@dataclass
class _MockLiveSession:
    session_id: str
    slot_id: int
    tenant_id: str = "default"
    token_ids: list[int] = field(default_factory=list)
    prefill_tokens: list[int] = field(default_factory=list)
    prefill_pos: int = 0
    dspark_pos: int = 0
    page_table: list[int] = field(default_factory=list)
    cached_page_hashes: list[bytes] = field(default_factory=list)
    precomputed_page_hashes: tuple[bytes, ...] = ()
    snapshot_target_pages: frozenset[int] = field(default_factory=frozenset)
    script_tokens: list[int] = field(default_factory=list)
    script_cursor: int = 0
    decode_steps_run: int = 0
    inject_prefill_error: bool = False
    inject_decode_error_at_step: Optional[int] = None
    target_tag: Optional[str] = None


class DeterministicMockTPUv3Engine:
    """Thread-safe CPU stand-in for `LiveTPUv3Engine` wired to real `TurnAwarePrefixCacheV3`
    and real `TieredKVManagerV3`, enforcing exact slot and KV physical-page conservation.
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        max_slots: int = 16,
        max_context: int = 32768,
        global_kv_pages: int = 160,
        prefill_chunk_sleep_s: float = 0.0015,
        decode_step_sleep_s: float = 0.0010,
        ttl_hot_s: float = 120.0,
        clock: Any = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_chips = 4
        self.devices = [_MockTPUDevice()]
        self.max_slots = int(max_slots)
        self.max_context = int(max_context)
        self.global_kv_pages = int(global_kv_pages)
        self.max_pages_per_seq = int(global_kv_pages)
        self.dspark_weights = object()
        self.draft_depth = 7
        self.supports_stochastic_dspark = True
        self.stop_token_ids = tuple(sorted(resolve_stop_token_ids(tokenizer)))

        self._prefill_sleep_s = float(prefill_chunk_sleep_s)
        self._decode_sleep_s = float(decode_step_sleep_s)
        self._clock = clock if clock is not None else time.monotonic
        self._exec_lock = threading.RLock()

        self._free_slots: list[int] = list(range(self.max_slots - 1, -1, -1))
        self._free_pages: list[int] = list(range(self.global_kv_pages, 0, -1))
        self.sessions: dict[str, _MockLiveSession] = {}

        self.prefix_cache = TurnAwarePrefixCacheV3(
            page_size=BLOCKSPEC_PAGE_SIZE,
            max_snapshots=256,
            max_parked_turns=128,
            compact_snapshots=False,
            clock=self._clock,
        )
        self.tiered_kv = TieredKVManagerV3(
            num_chips=1,
            page_size=BLOCKSPEC_PAGE_SIZE,
            num_layers=1,
            num_kv_heads=1,
            head_dim=8,
            kv_dtype="int8",
            global_layer_ids=(5,),
            max_hbm_pages=self.global_kv_pages,
            max_host_pages=self.global_kv_pages * 2,
            ttl_hot_s=float(ttl_hot_s),
            ttl_warm_s=3600.0,
            use_pinned_host=False,
            clock=self._clock,
        )

        # Pre-encode deterministic response scripts
        self._normal_reply_ids = list(
            tokenizer.encode(
                f"{MSG_MODEL}{CONTENT_THINKING}check{END_MESSAGE}"
                f"{MSG_MODEL}{CONTENT_TEXT}Verified response ok.{END_MESSAGE}{END_SAMPLING}",
                add_special_tokens=False,
            ).ids
        )
        self._stop_seq_reply_ids = list(
            tokenizer.encode(
                f"{MSG_MODEL}{CONTENT_TEXT}Prefix before stop <<STOP>>LEAKED_AFTER_STOP and more"
                f"{END_MESSAGE}{END_SAMPLING}",
                add_special_tokens=False,
            ).ids
        )
        long_body = " ".join(f"chunk{i}" for i in range(120))
        self._long_reply_ids = list(
            tokenizer.encode(
                f"{MSG_MODEL}{CONTENT_TEXT}{long_body}{END_MESSAGE}{END_SAMPLING}",
                add_special_tokens=False,
            ).ids
        )

        # Telemetry & verification counters
        self.total_prefill_tokens: int = 0
        self.total_decode_tokens: int = 0
        self.dspark_steps: int = 0
        self.dspark_accepted_total: int = 0
        self.parked_turn_matches: int = 0
        self.page_prefix_matches: int = 0
        self.tiered_kv_restores: int = 0
        self.coalesced_prefill_batches: int = 0
        self.committed_turns: int = 0
        self.aborted_sessions: int = 0
        self.peak_active_sessions: int = 0
        self.active_decode_reached = threading.Event()
        self._active_decode_session_count_ge_2 = threading.Event()
        self._target_decode_events: dict[str, threading.Event] = {}
        self._target_aborted_events: dict[str, threading.Event] = {}
        self._target_admitted_events: dict[str, threading.Event] = {}
        self._target_barriers: dict[str, tuple[threading.Event, threading.Event]] = {}
        self._target_begin_counts: dict[str, int] = {}
        self._target_prefill_chunks: dict[str, int] = {}
        self.prefill_dispatch_log: list[tuple[str, ...]] = []

    def register_target_admitted_event(self, tag: str) -> threading.Event:
        """Register an event fired as soon as `tag` enters `begin_prefill`."""
        with self._exec_lock:
            ev = threading.Event()
            self._target_admitted_events[tag] = ev
            return ev

    def register_target_events(self, tag: str) -> tuple[threading.Event, threading.Event]:
        """Register per-target `(first_decode_step_event, aborted_close_event)` hooks."""
        with self._exec_lock:
            dec_ev = threading.Event()
            abort_ev = threading.Event()
            self._target_decode_events[tag] = dec_ev
            self._target_aborted_events[tag] = abort_ev
            return dec_ev, abort_ev

    def register_prefill_barrier(self, tag: str) -> tuple[threading.Event, threading.Event]:
        """Register a `(leader_entered_event, release_leader_event)` barrier for `tag`."""
        with self._exec_lock:
            entered = threading.Event()
            release = threading.Event()
            self._target_barriers[tag] = (entered, release)
            return entered, release

    def target_begin_count(self, tag: str) -> int:
        with self._exec_lock:
            return int(self._target_begin_counts.get(tag, 0))

    def target_prefill_chunks(self, tag: str) -> int:
        with self._exec_lock:
            return int(self._target_prefill_chunks.get(tag, 0))

    def shutdown(self) -> None:
        self.tiered_kv.close()

    def _make_dummy_kv_page(self, fill_seed: int) -> KVPage:
        val = np.int8((int(fill_seed) % 120) + 1)
        k = np.full((1, 1, 1, BLOCKSPEC_PAGE_SIZE, 8), val, dtype=np.int8)
        v = np.full((1, 1, 1, BLOCKSPEC_PAGE_SIZE, 8), val, dtype=np.int8)
        sc = np.ones((1, 1, 1, BLOCKSPEC_PAGE_SIZE), dtype=BF16)
        return KVPage(k=k, v=v, k_scales=sc, v_scales=sc)

    def _mirror_page_to_tier2(
        self, page_hash: bytes, phys_page: int, snapshot: Optional[BoundarySnapshot], boundary_tokens: int
    ) -> None:
        kv_page = self._make_dummy_kv_page(phys_page ^ boundary_tokens)
        self.tiered_kv.insert_page(
            page_hash,
            kv_page,
            snapshot=snapshot,
            boundary_tokens=boundary_tokens,
        )
        self.tiered_kv.mirror_page_async(page_hash)

    def _restore_host_pages_if_needed_locked(self, prompt_tokens: Sequence[int]) -> int:
        if len(prompt_tokens) < BLOCKSPEC_PAGE_SIZE:
            return 0
        hashes = self.prefix_cache.compute_page_hashes(prompt_tokens)
        restored = 0
        pinned_hashes: list[bytes] = []
        try:
            for idx, h in enumerate(hashes):
                if self.prefix_cache.get_entry(h) is not None:
                    continue
                got = self.tiered_kv.get_restore_page(h)
                if got is None:
                    break
                _kv_page, snap = got
                phys = self._alloc_phys_page_locked()
                parent_h = hashes[idx - 1] if idx > 0 else None
                canon, deduped = self.prefix_cache.insert_or_pin_page(
                    parent_h, h, phys, snapshot=snap
                )
                pinned_hashes.append(h)
                if deduped and canon != phys:
                    self._free_pages.append(phys)
                restored += 1
                self.tiered_kv_restores += 1
        finally:
            if pinned_hashes:
                self.prefix_cache.release_pages(pinned_hashes)
        return restored

    def demote_idle_hbm_to_host_tier(self, future_now: float) -> int:
        """Simulate idle TTL sweep: demote HBM pages to Host DDR5 and evict unpinned HBM cache entries."""
        with self._exec_lock:
            self.tiered_kv.flush_d2h(timeout=5.0)
            sweep = self.tiered_kv.sweep_ttls(future_now)
            evicted_phys = self.prefix_cache.evict_pages(max(1, int(sweep["demoted"])))
            if evicted_phys:
                self._free_pages.extend(evicted_phys)
            z_rec = self.prefix_cache.drain_reclaimed_pages()
            if z_rec:
                self._free_pages.extend(z_rec)
            return len(evicted_phys)

    def _alloc_phys_page_locked(self) -> int:
        z_rec = self.prefix_cache.drain_reclaimed_pages()
        if z_rec:
            self._free_pages.extend(z_rec)
        if not self._free_pages:
            reclaimed = self.prefix_cache.evict_pages(1)
            if reclaimed:
                self._free_pages.extend(reclaimed)
        if not self._free_pages and self.prefix_cache.parked_turn_count() > 0:
            with self.prefix_cache._lock:
                if self.prefix_cache._parked:
                    now_c = float(self.prefix_cache._clock())
                    victim_k = min(
                        self.prefix_cache._parked,
                        key=lambda k: self.prefix_cache._entry_utility(
                            self.prefix_cache._parked[k], now_c
                        ),
                    )
                    self.prefix_cache._unpark_entry_locked(victim_k)
            reclaimed = self.prefix_cache.evict_pages(1)
            if reclaimed:
                self._free_pages.extend(reclaimed)
        if not self._free_pages:
            raise RuntimeError("Global KV page pool exhausted!")
        return self._free_pages.pop()

    def _ensure_pages_locked(self, sess: _MockLiveSession, total_tokens: int) -> None:
        if total_tokens > self.max_context:
            raise ValueError(f"Sequence length {total_tokens} exceeds max_context={self.max_context}")
        need = (total_tokens + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        while len(sess.page_table) < need:
            sess.page_table.append(self._alloc_phys_page_locked())

    def _ensure_pages(self, sess: _MockLiveSession, total_tokens: int) -> None:
        with self._exec_lock:
            self._ensure_pages_locked(sess, total_tokens)

    def _capture_slot_boundary(self, slot_id: int, *, boundary_tokens: int) -> BoundarySnapshot:
        del slot_id
        return _make_boundary_snapshot(boundary_tokens)

    def _capture_subpage_tail(
        self, tail_phys: int, committed: Sequence[int], boundary: BoundarySnapshot
    ) -> SubPageTailSnapshot:
        del tail_phys
        return _make_tail_snapshot(committed, BLOCKSPEC_PAGE_SIZE, boundary)

    def _mirror_page_to_host_tier(
        self,
        page_hash: bytes,
        phys_page: int,
        *,
        snapshot: Optional[BoundarySnapshot] = None,
        boundary_tokens: int = 0,
        pinned: bool = False,
    ) -> None:
        del pinned
        with self._exec_lock:
            self._mirror_page_to_tier2(page_hash, phys_page, snapshot, boundary_tokens)

    def open_session(self, session_id: str) -> _MockLiveSession:
        with self._exec_lock:
            if session_id in self.sessions:
                self.close_session(session_id, commit_turn=False)
            z_rec = self.prefix_cache.drain_reclaimed_pages()
            if z_rec:
                self._free_pages.extend(z_rec)
            if not self._free_slots:
                raise RuntimeError(f"All {self.max_slots} session slots are occupied")
            slot_id = self._free_slots.pop()
            sess = _MockLiveSession(
                session_id=session_id,
                slot_id=slot_id,
                script_tokens=list(self._long_reply_ids),
            )
            self.sessions[session_id] = sess
            if len(self.sessions) > self.peak_active_sessions:
                self.peak_active_sessions = len(self.sessions)
            return sess

    def materialize_handoff_pages(
        self, hashes: Sequence[bytes], *, pin_for_session: bool = False
    ) -> list[int]:
        with self._exec_lock:
            phys_ids: list[int] = []
            for idx, h in enumerate(hashes):
                existing = self.prefix_cache.get_entry(h)
                if existing is not None:
                    phys = int(existing.phys_page)
                    if pin_for_session:
                        parent_h = hashes[idx - 1] if idx > 0 else None
                        canon, _ = self.prefix_cache.insert_or_pin_page(parent_h, h, phys)
                        phys = int(canon)
                    phys_ids.append(phys)
                    continue
                got = self.tiered_kv.get_restore_page(h)
                if got is None:
                    raise RuntimeError(f"Missing KV page {h.hex()} during materialization")
                _kv_p, snap = got
                phys = self._alloc_phys_page_locked()
                if pin_for_session:
                    parent_h = hashes[idx - 1] if idx > 0 else None
                    canon, deduped = self.prefix_cache.insert_or_pin_page(
                        parent_h, h, phys, snapshot=snap
                    )
                    if deduped and canon != phys:
                        self._free_pages.append(phys)
                    phys = int(canon)
                phys_ids.append(phys)
            return phys_ids

    @property
    def free_page_count(self) -> int:
        return len(self._free_pages) + int(self.prefix_cache.evictable_page_count)

    def prefix_cache_stats(self, *, flush: bool = False) -> dict[str, Any]:
        del flush
        # Non-blocking read (never acquires `_exec_lock` or flushes workers on `/metrics`)
        out = dict(self.prefix_cache.stats())
        out["enabled"] = True
        out["tiered_kv"] = self.tiered_kv.stats()
        return out

    def _select_script_for_prompt(
        self, prompt_tokens: Sequence[int]
    ) -> tuple[list[int], bool, Optional[int], Optional[str]]:
        tail_slice = list(prompt_tokens[-160:]) if len(prompt_tokens) > 160 else list(prompt_tokens)
        tail_text = self.tokenizer.decode(tail_slice, skip_special_tokens=False)
        m_tag = _TARGET_TAG_RE.search(tail_text)
        tag = m_tag.group(1) if m_tag is not None else None
        if MARKER_PREFILL_ERROR in tail_text:
            return list(self._normal_reply_ids), True, None, tag
        if MARKER_DECODE_ERROR in tail_text:
            # Fail on step 3 so steps 1..2 stream genuine text_delta chunks BEFORE the error!
            return list(self._long_reply_ids), False, 3, tag
        if MARKER_STOP_STREAM in tail_text:
            return list(self._stop_seq_reply_ids), False, None, tag
        if MARKER_LONG_STREAM in tail_text:
            return list(self._long_reply_ids), False, None, tag
        return list(self._normal_reply_ids), False, None, tag

    def begin_prefill(
        self,
        session_id: str,
        prompt_tokens: list[int],
        *,
        tenant_id: str = "default",
    ) -> _MockLiveSession:
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if len(prompt_tokens) > self.max_context:
            raise ValueError(f"Prompt length {len(prompt_tokens)} exceeds max_context={self.max_context}")

        with self._exec_lock:
            if session_id in self.sessions:
                self.close_session(session_id, commit_turn=False)
            z_rec = self.prefix_cache.drain_reclaimed_pages()
            if z_rec:
                self._free_pages.extend(z_rec)
            if not self._free_slots:
                raise RuntimeError(f"All {self.max_slots} session slots are occupied")

            slot_id = self._free_slots.pop()
            script, pf_err, dec_err_step, tag = self._select_script_for_prompt(prompt_tokens)
            if tag is not None:
                self._target_begin_counts[tag] = self._target_begin_counts.get(tag, 0) + 1
                ad_ev = self._target_admitted_events.get(tag)
                if ad_ev is not None:
                    ad_ev.set()
            sess = _MockLiveSession(
                session_id=session_id,
                slot_id=slot_id,
                tenant_id=tenant_id,
                script_tokens=script,
                inject_prefill_error=pf_err,
                inject_decode_error_at_step=dec_err_step,
                target_tag=tag,
            )
            self.sessions[session_id] = sess
            if len(self.sessions) > self.peak_active_sessions:
                self.peak_active_sessions = len(self.sessions)

            try:
                self._restore_host_pages_if_needed_locked(prompt_tokens)
                plan = plan_prefix_replay_and_snapshot_targets(
                    self.prefix_cache, prompt_tokens, page_size=BLOCKSPEC_PAGE_SIZE
                )
                sess.snapshot_target_pages = plan.snapshot_target_pages
                sess.precomputed_page_hashes = tuple(plan.page_hashes)

                pmatch = self.prefix_cache.match_prompt(prompt_tokens)
                if pmatch.matched_tokens > 0 and pmatch.boundary_snapshot is not None:
                    sess.page_table = list(pmatch.phys_pages)
                    sess.cached_page_hashes = list(pmatch.page_hashes)
                    self.tiered_kv.touch_pages(sess.cached_page_hashes)
                    self._ensure_pages_locked(sess, len(prompt_tokens))
                    sess.prefill_pos = int(pmatch.matched_tokens)
                    sess.dspark_pos = int(pmatch.matched_tokens)
                    sess.prefill_tokens = list(prompt_tokens)
                    if pmatch.source == "parked_turn":
                        self.parked_turn_matches += 1
                    elif pmatch.source == "page_prefix":
                        self.page_prefix_matches += 1
                    return sess

                self._ensure_pages_locked(sess, len(prompt_tokens))
                sess.prefill_tokens = list(prompt_tokens)
                return sess
            except Exception:
                self.close_session(session_id, commit_turn=False)
                raise

    def _register_completed_prefill_pages_locked(self, sess: _MockLiveSession, pos: int) -> None:
        if pos % BLOCKSPEC_PAGE_SIZE != 0:
            return
        full_pages_done = pos // BLOCKSPEC_PAGE_SIZE
        while len(sess.cached_page_hashes) < full_pages_done:
            cur_p_idx = len(sess.cached_page_hashes)
            end_pos = (cur_p_idx + 1) * BLOCKSPEC_PAGE_SIZE
            parent_hash = sess.cached_page_hashes[-1] if sess.cached_page_hashes else None
            if cur_p_idx < len(sess.precomputed_page_hashes):
                page_hash = sess.precomputed_page_hashes[cur_p_idx]
            else:
                page_tokens = sess.prefill_tokens[end_pos - BLOCKSPEC_PAGE_SIZE : end_pos]
                page_hash = hash_page(parent_hash, page_tokens, page_size=BLOCKSPEC_PAGE_SIZE)

            want_snap = (end_pos == pos) and should_capture_boundary_snapshot_v3(
                end_pos, sess.snapshot_target_pages, page_size=BLOCKSPEC_PAGE_SIZE
            )
            snap = _make_boundary_snapshot(end_pos) if want_snap else None
            old_phys = sess.page_table[cur_p_idx]
            canon, deduped = self.prefix_cache.insert_or_pin_page(
                parent_hash, page_hash, old_phys, snapshot=snap
            )
            if deduped and canon != old_phys:
                self._free_pages.append(old_phys)
                sess.page_table[cur_p_idx] = canon
            elif want_snap and snap is not None:
                self.prefix_cache.set_snapshot(page_hash, snap)
            sess.cached_page_hashes.append(page_hash)
            self._mirror_page_to_tier2(
                page_hash, sess.page_table[cur_p_idx], snapshot=snap, boundary_tokens=end_pos
            )

    def _step_one_prefill_locked(
        self, sess: _MockLiveSession, max_chunk_tokens: int
    ) -> tuple[int, Optional[int]]:
        if sess.inject_prefill_error:
            raise RuntimeError("Injected deterministic TPU prefill failure")
        total = len(sess.prefill_tokens)
        pos = sess.prefill_pos
        if pos >= total:
            raise RuntimeError(f"Session {sess.session_id!r} has no remaining prefill tokens")

        cap = max(1, int(max_chunk_tokens))
        next_page_boundary = ((pos // BLOCKSPEC_PAGE_SIZE) + 1) * BLOCKSPEC_PAGE_SIZE
        n_valid = min(cap, total - pos, next_page_boundary - pos)
        if sess.target_tag is not None:
            self._target_prefill_chunks[sess.target_tag] = (
                self._target_prefill_chunks.get(sess.target_tag, 0) + 1
            )
        pos += n_valid
        sess.prefill_pos = pos
        self.total_prefill_tokens += n_valid
        self._register_completed_prefill_pages_locked(sess, pos)

        if pos < total:
            return n_valid, None

        sess.token_ids = list(sess.prefill_tokens)
        sess.prefill_tokens = []
        first_tok = int(sess.script_tokens[0])
        sess.script_cursor = 1
        return n_valid, first_tok

    def _maybe_wait_prefill_barriers(self, session_ids: Sequence[str]) -> None:
        barriers: list[tuple[threading.Event, threading.Event]] = []
        with self._exec_lock:
            for sid in session_ids:
                sess = self.sessions.get(sid)
                if sess is not None and sess.target_tag in self._target_barriers:
                    barriers.append(self._target_barriers.pop(sess.target_tag))
        for entered_ev, release_ev in barriers:
            entered_ev.set()
            release_ev.wait(timeout=5.0)

    def prefill_one_chunk(
        self,
        session_id: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_chunk_tokens: Optional[int] = None,
    ) -> tuple[int, Optional[int]]:
        del temperature, top_p
        self._maybe_wait_prefill_barriers((session_id,))
        if self._prefill_sleep_s > 0.0:
            time.sleep(self._prefill_sleep_s)
        with self._exec_lock:
            sess = self.sessions[session_id]
            self.prefill_dispatch_log.append((sess.target_tag or "other",))
            cap = 512 if max_chunk_tokens is None else int(max_chunk_tokens)
            return self._step_one_prefill_locked(sess, cap)

    def prefill_batched_chunks(
        self,
        session_ids: list[str],
        *,
        temperatures: list[float],
        top_ps: list[float],
    ) -> list[tuple[int, Optional[int]]]:
        del temperatures, top_ps
        self._maybe_wait_prefill_barriers(session_ids)
        if self._prefill_sleep_s > 0.0:
            time.sleep(self._prefill_sleep_s)
        with self._exec_lock:
            self.coalesced_prefill_batches += 1
            self.prefill_dispatch_log.append(
                tuple(self.sessions[sid].target_tag or "other" for sid in session_ids)
            )
            return [self._step_one_prefill_locked(self.sessions[sid], 512) for sid in session_ids]

    def decode_step_dspark(
        self,
        session_ids: list[str],
        anchor_tokens: list[int],
        *,
        temperatures: Optional[list[float]] = None,
        top_ps: Optional[list[float]] = None,
    ) -> list[list[int]]:
        del temperatures, top_ps
        if self._decode_sleep_s > 0.0:
            time.sleep(self._decode_sleep_s)
        with self._exec_lock:
            for sid in session_ids:
                sess_chk = self.sessions[sid]
                if (
                    sess_chk.inject_decode_error_at_step is not None
                    and sess_chk.decode_steps_run + 1 >= sess_chk.inject_decode_error_at_step
                ):
                    raise RuntimeError("Injected deterministic mid-stream TPU decode error")

            self.dspark_steps += 1
            self.active_decode_reached.set()
            if len(session_ids) >= 2:
                self._active_decode_session_count_ge_2.set()

            out_bursts: list[list[int]] = []
            stop_set = set(self.stop_token_ids)
            for sid, anc in zip(session_ids, anchor_tokens):
                sess = self.sessions[sid]
                sess.decode_steps_run += 1
                sess.token_ids.append(int(anc))
                self._ensure_pages_locked(sess, len(sess.token_ids))

                burst: list[int] = []
                for _ in range(4):
                    if sess.script_cursor < len(sess.script_tokens):
                        nxt = int(sess.script_tokens[sess.script_cursor])
                        sess.script_cursor += 1
                    else:
                        nxt = int(self.stop_token_ids[0])
                    burst.append(nxt)
                    if nxt in stop_set:
                        # Stop cleanly at the end of the burst so `clean_eos == True` parks the turn!
                        break

                if len(burst) > 1:
                    sess.token_ids.extend(burst[:-1])
                    self._ensure_pages_locked(sess, len(sess.token_ids))
                if sess.target_tag is not None:
                    t_ev = self._target_decode_events.get(sess.target_tag)
                    if t_ev is not None:
                        t_ev.set()
                self.total_decode_tokens += len(burst)
                self.dspark_accepted_total += max(0, len(burst) - 1)
                out_bursts.append(burst)
            return out_bursts

    def decode_step_plain(
        self,
        session_ids: list[str],
        input_tokens: list[int],
        *,
        temperatures: Optional[list[float]] = None,
        top_ps: Optional[list[float]] = None,
        top_p: float = 0.95,
    ) -> list[int]:
        del temperatures, top_ps, top_p
        bursts = self.decode_step_dspark(session_ids, input_tokens)
        return [b[0] for b in bursts]

    def close_session(self, session_id: str, *, commit_turn: bool = True) -> None:
        with self._exec_lock:
            sess = self.sessions.pop(session_id, None)
            if sess is None:
                return

            n_cached = len(sess.cached_page_hashes)
            caller_pins_released = False
            try:
                if commit_turn and sess.token_ids:
                    total = len(sess.token_ids)
                    full_pages = total // BLOCKSPEC_PAGE_SIZE
                    expected_pages = (total + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                    end_snap = _make_boundary_snapshot(total)
                    tail_snap = (
                        _make_tail_snapshot(sess.token_ids, BLOCKSPEC_PAGE_SIZE, end_snap)
                        if (total % BLOCKSPEC_PAGE_SIZE) != 0
                        else None
                    )
                    aligned_snap: Optional[BoundarySnapshot] = None
                    if full_pages > 0:
                        all_hashes = self.prefix_cache.compute_page_hashes(sess.token_ids)
                        last_ent = self.prefix_cache.get_entry(all_hashes[full_pages - 1])
                        if last_ent is not None and last_ent.snapshot is not None:
                            aligned_snap = last_ent.snapshot
                        else:
                            aligned_snap = _make_boundary_snapshot(full_pages * BLOCKSPEC_PAGE_SIZE)

                    reclaimed_dups, private_tail = self.prefix_cache.commit_completed_turn(
                        sess.token_ids,
                        sess.page_table[:expected_pages],
                        already_cached_hashes=sess.cached_page_hashes,
                        boundary_snapshot=end_snap,
                        tail_snapshot=tail_snap,
                        aligned_boundary_snapshot=aligned_snap,
                        release_caller_pins=True,
                    )
                    caller_pins_released = True
                    self.committed_turns += 1
                    self._free_pages.extend(reclaimed_dups)
                    self._free_pages.extend(private_tail)
                    self._free_pages.extend(sess.page_table[expected_pages:])
                else:
                    self.aborted_sessions += 1
                    if sess.target_tag is not None:
                        a_ev = self._target_aborted_events.get(sess.target_tag)
                        if a_ev is not None:
                            a_ev.set()
            finally:
                try:
                    if not caller_pins_released:
                        if n_cached:
                            self.prefix_cache.release_pages(sess.cached_page_hashes)
                        self._free_pages.extend(sess.page_table[n_cached:])
                    z_rec = self.prefix_cache.drain_reclaimed_pages()
                    if z_rec:
                        self._free_pages.extend(z_rec)
                finally:
                    self._free_slots.append(sess.slot_id)


def _parse_anthropic_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse raw Anthropic SSE payload into `(event_name, json_data)` pairs."""
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = "message"
    for line in raw_text.splitlines():
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            payload_str = line[5:].strip()
            if payload_str:
                events.append((cur_event, json.loads(payload_str)))
    return events


def _parse_openai_sse(raw_text: str) -> tuple[list[dict[str, Any]], bool]:
    """Parse raw OpenAI `/v1/chat/completions` SSE chunks and `[DONE]` sentinel."""
    chunks: list[dict[str, Any]] = []
    saw_done = False
    for line in raw_text.splitlines():
        if not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if payload_str == "[DONE]":
            saw_done = True
            break
        if payload_str:
            chunks.append(json.loads(payload_str))
    return chunks, saw_done


def _build_text_for_min_tokens(tokenizer: Tokenizer, prefix_tag: str, min_tokens: int) -> str:
    """Deterministically build a message string encoding to `>= min_tokens` tokens."""
    block = (
        f"{prefix_tag} workspace scheduler cache page token latency session turn "
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
    )
    unit_ids = tokenizer.encode(block, add_special_tokens=False).ids
    repeats = max(1, (min_tokens // max(1, len(unit_ids))) + 2)
    text = (block * repeats).strip()
    while len(tokenizer.encode(text, add_special_tokens=False).ids) < min_tokens:
        text += " " + block
    return text


def _assert_zero_engine_and_scheduler_leaks(
    engine: DeterministicMockTPUv3Engine,
    scheduler: ContinuousBatchingSchedulerV3,
) -> None:
    """Assert 100% conservation of slots, physical KV pages, and scheduler queues."""
    engine.tiered_kv.flush_d2h(timeout=5.0)
    assert len(engine.sessions) == 0, f"Leaked engine sessions: {list(engine.sessions)}"
    assert len(scheduler._active) == 0, f"Leaked active decodes: {len(scheduler._active)}"
    assert len(scheduler._prefilling) == 0, f"Leaked prefilling jobs: {len(scheduler._prefilling)}"
    assert len(scheduler._pending) == 0, f"Leaked pending requests: {len(scheduler._pending)}"
    assert not scheduler._pipeline.has_in_flight

    # Exact slot conservation
    assert len(engine._free_slots) == engine.max_slots
    assert set(engine._free_slots) == set(range(engine.max_slots))

    # Exact KV physical-page conservation (zero leaked pages, zero duplicate frees)
    free_set = set(engine._free_pages)
    assert len(free_set) == len(engine._free_pages), "Duplicate page ID in engine._free_pages!"
    cached_phys = set(engine.prefix_cache._phys_to_hash.keys())
    assert free_set.isdisjoint(cached_phys), (
        f"Physical page simultaneously free and cached: {free_set & cached_phys}"
    )
    assert len(free_set) + len(cached_phys) == engine.global_kv_pages, (
        f"KV page leak: free={len(free_set)} + cached={len(cached_phys)} != total={engine.global_kv_pages}"
    )
    with engine.prefix_cache._lock:
        for h, ent in engine.prefix_cache._entries.items():
            # `_pinned_page_counts` tracks total cache-held pins (parked turns + pinned system prefixes);
            # at rest with zero live sessions, `ent.refcount` must equal `_pinned_page_counts.get(h, 0)`.
            cache_held_pins = engine.prefix_cache._pinned_page_counts.get(h, 0)
            assert ent.refcount == cache_held_pins, (
                f"Leaked session refcount on page {h.hex()[:12]}: "
                f"refcount={ent.refcount} != cache_held_pins={cache_held_pins}"
            )


# ===========================================================================
# (a) Mixed-Traffic Anti-Starvation + Parked-Turn Continuation + TieredKV E2E
# ===========================================================================
def test_mixed_traffic_anti_starvation_cold_8192_warm_bursts_and_parked_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Continuous rapid warm-cached turns + >=8,192-token cold prompt + parked-turn continuation
    achieve bounded latency and zero starvation across `ContinuousBatchingSchedulerV3`,
    `PrefillStormGuard`, `TurnAwarePrefixCacheV3`, and `TieredKVManagerV3`.
    """

    def _forbid_external_connect(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("Soak E2E test must never open an external network connection")

    monkeypatch.setattr(socket, "create_connection", _forbid_external_connect)

    now_box = [1000.0]

    def _clock() -> float:
        return now_box[0] + time.monotonic()

    tokenizer = _build_soak_tokenizer()
    engine = DeterministicMockTPUv3Engine(
        tokenizer,
        max_slots=16,
        max_context=32768,
        global_kv_pages=160,
        prefill_chunk_sleep_s=0.0015,
        decode_step_sleep_s=0.0010,
        ttl_hot_s=10.0,
        clock=_clock,
    )
    scheduler = ContinuousBatchingSchedulerV3(
        engine,
        tokenizer,
        use_dspark=True,
        max_batch_size=16,
        prefill_token_budget=512,
        idle_prefill_token_budget=2048,
        active_decode_steps_per_prefill=4,
    )
    assert isinstance(scheduler._storm_guard, PrefillStormGuard)

    app = build_v3_app(
        scheduler,
        tokenizer,
        model_id="inkling-2-small-soak",
        max_context=engine.max_context,
        enable_preemption_watcher=False,
    )

    shared_system_prompt = _build_text_for_min_tokens(tokenizer, "SHARED_SYS_PREFIX", 2250)
    tier2_system_prompt = _build_text_for_min_tokens(tokenizer, "TIER2_DDR5_PREFIX", 2200)
    cold_8k_user_prompt = _build_text_for_min_tokens(tokenizer, "UNIQUE_COLD_8192_PROMPT", 8350)

    async def _run_soak() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
                timeout=httpx.Timeout(30.0),
            ) as client:
                # 1. Seed TieredKVManagerV3 prefix, demote HBM -> Host DDR5, and verify Tier-2 restore!
                seed_t2 = await client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [
                            {"role": "system", "content": tier2_system_prompt},
                            {"role": "user", "content": "seed tier2 cache"},
                        ],
                        "max_tokens": 16,
                    },
                )
                assert seed_t2.status_code == 200
                # Expire parked turn on the tier2 seed so its pages become unpinned & demotable to DDR5
                with engine.prefix_cache._lock:
                    for pkey in list(engine.prefix_cache._parked.keys()):
                        engine.prefix_cache._unpark_entry_locked(pkey)
                now_box[0] += 30.0
                demoted_n = engine.demote_idle_hbm_to_host_tier(_clock())
                assert demoted_n >= 2
                assert engine.tiered_kv.stats()["host_only"] >= 2

                restored_t2 = await client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [
                            {"role": "system", "content": tier2_system_prompt},
                            {"role": "user", "content": "followup after host DDR5 offload"},
                        ],
                        "max_tokens": 16,
                    },
                )
                assert restored_t2.status_code == 200
                assert restored_t2.json()["usage"]["prompt_tokens_details"]["cached_tokens"] >= 2048
                assert engine.tiered_kv_restores >= 2

                # 2. Seed Turn 1 for shared workspace prefix + non-page-aligned parked-turn continuation
                turn1_msgs = [
                    {"role": "system", "content": shared_system_prompt},
                    {"role": "user", "content": "Turn 1: inspect serving scheduler invariants."},
                ]
                r_turn1 = await client.post(
                    "/v1/chat/completions",
                    json={"messages": turn1_msgs, "max_tokens": 32},
                )
                assert r_turn1.status_code == 200
                turn1_body = r_turn1.json()
                turn1_prompt_toks = int(turn1_body["usage"]["prompt_tokens"])
                assert turn1_prompt_toks >= 2250
                assert turn1_prompt_toks % BLOCKSPEC_PAGE_SIZE != 0
                assistant_turn1 = turn1_body["choices"][0]["message"]
                assert engine.prefix_cache.parked_turn_count() >= 1
                parked_hits_before = int(engine.prefix_cache.stats()["parked_hits"])

                # 3. Sustained Mixed-Traffic Anti-Starvation Storm:
                #    - 4x continuous background warm-cached loops running nonstop while cold runs
                #    - 1x >=8,192-token cold streaming prompt (`[TARGET:cold-8k]`)
                #    - 2x parked-turn continuations (resuming mid-page from Turn 1's SubPageTailSnapshot)
                cold_8k_tagged = cold_8k_user_prompt + " [TARGET:cold-8k]"
                cold_admitted_ev = engine.register_target_admitted_event("cold-8k")
                cold_done = asyncio.Event()
                warm_started = asyncio.Event()
                warm_results: list[tuple[float, int]] = []
                warm_completed_after_cold_admitted = 0
                warm_loop_active_when_cold_finished = False

                async def _continuous_warm_loop(worker_idx: int) -> None:
                    nonlocal warm_completed_after_cold_admitted
                    seq = 0
                    while not cold_done.is_set():
                        t0 = time.perf_counter()
                        resp = await client.post(
                            "/v1/chat/completions",
                            json={
                                "messages": [
                                    {"role": "system", "content": shared_system_prompt},
                                    {
                                        "role": "user",
                                        "content": (
                                            f"Sustained warm [TARGET:warm-loop] w{worker_idx} turn #{seq}"
                                        ),
                                    },
                                ],
                                "max_tokens": 16,
                                "stream": True,
                            },
                        )
                        elapsed_s = time.perf_counter() - t0
                        assert resp.status_code == 200
                        chunks, saw_done = _parse_openai_sse(resp.text)
                        assert saw_done
                        usage_chunk = next((c for c in reversed(chunks) if c.get("usage")), None)
                        assert usage_chunk is not None
                        cached_n = int(
                            usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"]
                        )
                        warm_results.append((elapsed_s, cached_n))
                        if cold_admitted_ev.is_set() and not cold_done.is_set():
                            warm_completed_after_cold_admitted += 1
                        if len(warm_results) >= 2:
                            warm_started.set()
                        seq += 1

                async def _run_cold_8192() -> tuple[float, int, int, int]:
                    nonlocal warm_loop_active_when_cold_finished
                    t0 = time.perf_counter()
                    resp = await client.post(
                        "/v1/messages",
                        json={
                            "messages": [{"role": "user", "content": cold_8k_tagged}],
                            "max_tokens": 24,
                            "stream": True,
                        },
                    )
                    elapsed_s = time.perf_counter() - t0
                    assert resp.status_code == 200
                    evs = _parse_anthropic_sse(resp.text)
                    msg_start = next((d for e, d in evs if e == "message_start"), None)
                    msg_delta = next((d for e, d in evs if e == "message_delta"), None)
                    assert msg_start is not None and msg_delta is not None, f"Unexpected SSE: {evs}"
                    inp_toks = int(msg_start["message"]["usage"]["input_tokens"])
                    out_toks = int(msg_delta["usage"]["output_tokens"])
                    warm_loop_active_when_cold_finished = not cold_done.is_set()
                    return elapsed_s, inp_toks, out_toks, len(evs)

                async def _run_parked_continuation(branch_idx: int) -> tuple[float, int, int]:
                    await asyncio.sleep(0.004 * branch_idx)
                    t0 = time.perf_counter()
                    cont_msgs = [
                        *turn1_msgs,
                        {
                            "role": "assistant",
                            "content": assistant_turn1.get("content") or "",
                            **(
                                {"reasoning_content": assistant_turn1["reasoning_content"]}
                                if assistant_turn1.get("reasoning_content")
                                else {}
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Turn 2 continuation branch {branch_idx}: verify parked tail.",
                        },
                    ]
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={"messages": cont_msgs, "max_tokens": 20, "stream": True},
                    )
                    elapsed_s = time.perf_counter() - t0
                    assert resp.status_code == 200
                    chunks, saw_done = _parse_openai_sse(resp.text)
                    assert saw_done
                    usage = next((c["usage"] for c in reversed(chunks) if c.get("usage")), None)
                    assert usage is not None
                    return (
                        elapsed_s,
                        int(usage["prompt_tokens"]),
                        int(usage["prompt_tokens_details"]["cached_tokens"]),
                    )

                t_storm0 = time.perf_counter()
                warm_loops = [asyncio.create_task(_continuous_warm_loop(w)) for w in range(4)]
                cold_task: Optional[asyncio.Task[Any]] = None
                parked_tasks: list[asyncio.Task[Any]] = []
                try:
                    await asyncio.wait_for(warm_started.wait(), timeout=3.0)
                    cold_task = asyncio.create_task(_run_cold_8192())
                    parked_tasks = [
                        asyncio.create_task(_run_parked_continuation(0)),
                        asyncio.create_task(_run_parked_continuation(1)),
                    ]
                    # Fail fast under a real starvation regression instead of hanging CI forever!
                    cold_res, parked_results = await asyncio.wait_for(
                        asyncio.gather(cold_task, asyncio.gather(*parked_tasks)),
                        timeout=6.0,
                    )
                finally:
                    cold_done.set()
                    for pending_t in [*([] if cold_task is None else [cold_task]), *parked_tasks]:
                        if not pending_t.done():
                            pending_t.cancel()
                    await asyncio.gather(
                        *([] if cold_task is None else [cold_task]),
                        *parked_tasks,
                        return_exceptions=True,
                    )
                    try:
                        await asyncio.wait_for(asyncio.gather(*warm_loops), timeout=3.0)
                    except asyncio.TimeoutError:
                        for wt in warm_loops:
                            wt.cancel()
                        await asyncio.gather(*warm_loops, return_exceptions=True)
                        pytest.fail("Continuous warm producers failed to drain cleanly")
                storm_wall_s = time.perf_counter() - t_storm0

                cold_lat_s, cold_inp_toks, cold_out_toks, cold_ev_count = cold_res
                assert warm_loop_active_when_cold_finished is True, (
                    "Cold 8,192-token prompt must complete while sustained warm pressure is STILL active"
                )
                assert warm_completed_after_cold_admitted >= 4, (
                    "Expected >=4 warm turns completed strictly AFTER cold prompt admission, "
                    f"got {warm_completed_after_cold_admitted}"
                )
                assert cold_inp_toks >= 8192, f"Expected >=8192 cold tokens, got {cold_inp_toks}"
                assert cold_out_toks > 0 and cold_ev_count >= 4
                assert cold_lat_s < 5.0, f"8,192-token cold prompt starved ({cold_lat_s:.2f}s)!"
                cold_chunks = engine.target_prefill_chunks("cold-8k")
                assert 4 <= cold_chunks <= 20, (
                    f"Cold 8,192-token prompt prefill chunk count out of bounds: {cold_chunks}"
                )

                # Measure actual warm-ready pressure & anti-starvation step bound DURING cold's prefill window
                cold_pass_indices = [
                    idx
                    for idx, tags in enumerate(engine.prefill_dispatch_log)
                    if "cold-8k" in tags
                ]
                assert len(cold_pass_indices) == cold_chunks
                cold_window = engine.prefill_dispatch_log[
                    cold_pass_indices[0] : cold_pass_indices[-1] + 1
                ]
                warm_passes_during_cold = sum(1 for tags in cold_window if "warm-loop" in tags)
                assert warm_passes_during_cold >= 2, (
                    f"Expected active warm prefills interleaved during cold's window, got {cold_window}"
                )
                max_consec_warm_skips = 0
                cur_warm_run = 0
                for tags in cold_window:
                    if "cold-8k" in tags:
                        cur_warm_run = 0
                    elif "warm-loop" in tags:
                        cur_warm_run += 1
                        if cur_warm_run > max_consec_warm_skips:
                            max_consec_warm_skips = cur_warm_run
                assert max_consec_warm_skips <= 10, (
                    f"Cold head waited {max_consec_warm_skips} consecutive warm passes "
                    "(violates max_hol_skips anti-starvation bound!)"
                )
                assert storm_wall_s < 6.0

                assert len(warm_results) >= 6
                warm_latencies = sorted(lat for lat, _ in warm_results)
                for _lat, cached_n in warm_results:
                    assert cached_n >= 2048, f"Warm turn missed shared prefix cache: cached={cached_n}"
                median_warm_s = warm_latencies[len(warm_latencies) // 2]
                assert median_warm_s < 1.5, f"Warm turns stalled behind cold prefill ({median_warm_s:.2f}s)"

                # Verify parked-turn continuation matched exact non-page-aligned parked tail!
                parked_hits_after = int(engine.prefix_cache.stats()["parked_hits"])
                assert parked_hits_after > parked_hits_before
                assert engine.parked_turn_matches >= 2
                for p_lat_s, p_prompt_n, p_cached_n in parked_results:
                    assert p_lat_s < 2.0
                    assert p_cached_n > turn1_prompt_toks
                    assert p_cached_n % BLOCKSPEC_PAGE_SIZE != 0, (
                        f"Expected sub-page parked tail hit, got page-aligned {p_cached_n}"
                    )
                    assert p_prompt_n > p_cached_n

                storm_stats = scheduler.prefill_storm_stats()
                assert storm_stats["prefill_wall_share"] >= 0.0
                assert scheduler.decode_steps_dispatched >= 4

    try:
        asyncio.run(_run_soak())
        _assert_zero_engine_and_scheduler_leaks(engine, scheduler)
    finally:
        scheduler.stop()
        engine.shutdown()


# ===========================================================================
# (b) Concurrent Streaming Protocols, Disconnects, Rate Limits, Idempotency & Metrics
# ===========================================================================
def test_concurrent_streaming_protocols_disconnects_rate_limits_idempotency_and_metrics_soak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent `/v1/chat/completions` + `/v1/messages` (with `stop_sequences`, `Idempotency-Key`,
    `TORAD_TPU_ENFORCE_RATE_LIMITS=1`), mid-stream client disconnects, error streams, and concurrent
    `GET /metrics` + `GET /metrics/prometheus` scraping leave zero leaked slots/pages/quotas/keys.
    """

    def _forbid_external_connect(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("Soak E2E test must never open an external network connection")

    monkeypatch.setattr(socket, "create_connection", _forbid_external_connect)
    monkeypatch.setenv("TORAD_TPU_ENFORCE_RATE_LIMITS", "1")

    tokenizer = _build_soak_tokenizer()
    engine = DeterministicMockTPUv3Engine(
        tokenizer,
        max_slots=16,
        max_context=32768,
        global_kv_pages=160,
        prefill_chunk_sleep_s=0.0012,
        decode_step_sleep_s=0.0015,
    )
    scheduler = ContinuousBatchingSchedulerV3(
        engine,
        tokenizer,
        use_dspark=True,
        max_batch_size=16,
        prefill_token_budget=512,
        idle_prefill_token_budget=2048,
    )
    # Frozen deterministic clock for zero-refill output-token-bucket reconciliation verification
    frozen_now = [1000.0]

    def _frozen_clock() -> float:
        return frozen_now[0]

    app = build_v3_app(
        scheduler,
        tokenizer,
        model_id="inkling-2-small-soak",
        max_context=engine.max_context,
        enable_preemption_watcher=False,
        clock_fn=_frozen_clock,
    )

    # Configure tight RPM tenant quota (proves 429 RPM enforcement) AND tight OTPM tenant quota
    # (`otpm = 1024 + n_normal` under a frozen clock: Req 1 reserves 1024 and refunds unused tokens,
    # Req 2 succeeds ONLY because unused reserved output tokens were refunded, and Req 3 is denied
    # with 429 on `output_tokens` ONLY because actual emitted output tokens were charged!)
    n_normal_output_tokens = len(engine._normal_reply_ids)
    app.state.rate_limiter.set_tenant_quota(
        "tenant-tight-cap",
        TenantRateLimitQuotaV3(rpm=2, itpm=50_000, otpm=50_000),
    )
    app.state.rate_limiter.set_tenant_quota(
        "tenant-otpm-reconcile",
        TenantRateLimitQuotaV3(rpm=10, itpm=50_000, otpm=1024 + n_normal_output_tokens),
    )

    tricky_prom_tenant = 'tenant"quote\\slash\nnewline'

    async def _asgi_midstream_disconnect(
        path: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        frames_before_drop: int = 3,
    ) -> int:
        """Drive ASGI `scope/receive/send` directly to emit `http.disconnect` only AFTER
        both `frames_before_drop` frames AND at least one content/text SSE delta have streamed.
        """
        raw_body = json.dumps(payload).encode("utf-8")
        raw_headers = [(b"content-type", b"application/json")] + [
            (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()
        ]
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": raw_headers,
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }
        sent_body_req = False
        disconnect_gate = asyncio.Event()
        body_frames_seen = 0
        saw_content_delta = False

        async def receive() -> dict[str, Any]:
            nonlocal sent_body_req
            if not sent_body_req:
                sent_body_req = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            await disconnect_gate.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            nonlocal body_frames_seen, saw_content_delta
            if message["type"] == "http.response.body" and message.get("body"):
                chunk_bytes = bytes(message["body"])
                body_frames_seen += 1
                if b"text_delta" in chunk_bytes or b'"content":' in chunk_bytes:
                    saw_content_delta = True
                if body_frames_seen >= frames_before_drop and saw_content_delta:
                    disconnect_gate.set()

        await app(scope, receive, send)
        assert saw_content_delta, f"Disconnected before any content delta streamed on {path}"
        return body_frames_seen

    async def _run_protocol_and_disconnect_soak() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
                timeout=httpx.Timeout(30.0),
            ) as client:
                stop_scraping = asyncio.Event()
                scrape_latencies_ms: list[float] = []
                scrape_count = 0

                async def _metrics_scraper() -> None:
                    nonlocal scrape_count
                    while not stop_scraping.is_set():
                        t0 = time.perf_counter()
                        m_resp = await client.get("/metrics")
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        assert m_resp.status_code == 200
                        data = m_resp.json()
                        assert "prefill_storm_guard" in data
                        assert "rate_limiter" in data
                        assert "idempotency" in data
                        scrape_latencies_ms.append(dt_ms)
                        scrape_count += 1

                        t1 = time.perf_counter()
                        p_resp = await client.get("/metrics/prometheus")
                        p_dt_ms = (time.perf_counter() - t1) * 1000.0
                        assert p_resp.status_code == 200
                        scrape_latencies_ms.append(p_dt_ms)
                        await asyncio.sleep(0.004)

                scraper_task = asyncio.create_task(_metrics_scraper())
                try:
                    # --- Phase 1: Isolated mid-decode Anthropic SSE error (after content_block_delta) ---
                    # Proves: `event: error` is terminal, NO `message_delta`/`end_turn`/`message_stop`
                    # follows an error, rate-limiter reservation reconciles, and Idempotency-Key un-wedges!
                    err_idem_headers = {
                        "Idempotency-Key": "idem-anth-decode-err",
                        "X-Tenant-Id": "tenant-err-check",
                    }
                    err_payload = {
                        "messages": [
                            {"role": "user", "content": f"Run {MARKER_DECODE_ERROR} now"}
                        ],
                        "max_tokens": 64,
                        "stream": True,
                    }
                    err_resp = await client.post(
                        "/v1/messages", headers=err_idem_headers, json=err_payload
                    )
                    assert err_resp.status_code == 200
                    assert "anthropic-ratelimit-requests-limit" in {
                        k.lower() for k in err_resp.headers.keys()
                    }
                    err_events = _parse_anthropic_sse(err_resp.text)
                    err_event_names = [name for name, _ in err_events]
                    assert "message_start" in err_event_names
                    assert "error" in err_event_names
                    err_pos = err_event_names.index("error")
                    text_deltas_before_err = [
                        d["delta"]["text"]
                        for n, d in err_events[:err_pos]
                        if n == "content_block_delta"
                        and d.get("delta", {}).get("type") == "text_delta"
                        and d.get("delta", {}).get("text")
                    ]
                    assert len(text_deltas_before_err) >= 1, (
                        f"Expected >=1 text_delta BEFORE mid-output decode error, got: {err_events}"
                    )
                    assert err_pos == len(err_event_names) - 1, (
                        f"Events emitted after `error`: {err_event_names}"
                    )
                    assert "message_delta" not in err_event_names
                    assert "message_stop" not in err_event_names
                    assert '"end_turn"' not in err_resp.text

                    # Same Idempotency-Key must NOT be wedged after the aborted/errored stream!
                    retry_after_err = await client.post(
                        "/v1/messages",
                        headers=err_idem_headers,
                        json={
                            "messages": [{"role": "user", "content": "Healthy retry on same key"}],
                            "max_tokens": 16,
                            "stream": False,
                        },
                    )
                    assert retry_after_err.status_code == 200
                    assert retry_after_err.json()["usage"]["output_tokens"] > 0

                    # --- Phase 2: Full Concurrent Multi-Protocol Storm ---
                    # Simultaneously run:
                    #   - Streaming `/v1/messages` with `stop_sequences: ["<<STOP>>"]`
                    #   - Streaming `/v1/messages` normal `end_turn` + `output_tokens`
                    #   - Streaming `/v1/messages` mid-prefill error alongside healthy peers
                    #   - Streaming `/v1/chat/completions` (normal + `stop: ["<<STOP>>"]` + tricky Prometheus tenant)
                    #   - Concurrent `Idempotency-Key` singleflight leader + follower + replay + 422 conflict
                    #   - Rate-limit 429 enforcement check (`TORAD_TPU_ENFORCE_RATE_LIMITS=1`)
                    #   - Mid-stream client disconnects (both ASGI `http.disconnect` AND cancelled httpx tasks)

                    async def _anth_stop_seq_worker(idx: int) -> None:
                        r = await client.post(
                            "/v1/messages",
                            headers={"X-Tenant-Id": f"tenant-anth-stop-{idx}"},
                            json={
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": f"Stream {idx} with {MARKER_STOP_STREAM}",
                                    }
                                ],
                                "max_tokens": 64,
                                "stop_sequences": ["<<STOP>>"],
                                "stream": True,
                            },
                        )
                        assert r.status_code == 200
                        evs = _parse_anthropic_sse(r.text)
                        ev_names = [n for n, _ in evs]
                        assert ev_names[0] == "message_start"
                        assert ev_names[-2:] == ["message_delta", "message_stop"]
                        text_emitted = "".join(
                            d["delta"]["text"]
                            for n, d in evs
                            if n == "content_block_delta"
                            and d.get("delta", {}).get("type") == "text_delta"
                        )
                        assert "Prefix before stop " in text_emitted
                        assert "<<STOP>>" not in text_emitted
                        assert "LEAKED_AFTER_STOP" not in text_emitted
                        delta_ev = next((d for n, d in evs if n == "message_delta"), None)
                        assert delta_ev is not None, f"Missing message_delta in SSE: {evs}"
                        assert delta_ev["delta"] == {
                            "stop_reason": "stop_sequence",
                            "stop_sequence": "<<STOP>>",
                        }
                        assert int(delta_ev["usage"]["output_tokens"]) > 0

                    async def _anth_normal_worker(idx: int) -> None:
                        r = await client.post(
                            "/v1/messages",
                            headers={"X-Tenant-Id": f"tenant-anth-ok-{idx}"},
                            json={
                                "messages": [{"role": "user", "content": f"Normal anthropic #{idx}"}],
                                "max_tokens": 32,
                                "stream": True,
                            },
                        )
                        assert r.status_code == 200
                        evs = _parse_anthropic_sse(r.text)
                        delta_ev = next((d for n, d in evs if n == "message_delta"), None)
                        assert delta_ev is not None, f"Missing message_delta in SSE: {evs}"
                        assert delta_ev["delta"]["stop_reason"] == "end_turn"
                        assert int(delta_ev["usage"]["output_tokens"]) > 0

                    pf_err_prompt = (
                        _build_text_for_min_tokens(tokenizer, "SINGLE_SRTF_PREFILL_ERR", 650)
                        + f" {MARKER_PREFILL_ERROR}"
                    )

                    async def _anth_prefill_error_worker() -> None:
                        r = await client.post(
                            "/v1/messages",
                            headers={
                                "X-Tenant-Id": "tenant-pf-err",
                                "Idempotency-Key": "idem-pf-err-stream",
                            },
                            json={
                                "messages": [{"role": "user", "content": pf_err_prompt}],
                                "max_tokens": 32,
                                "stream": True,
                            },
                        )
                        assert r.status_code == 200
                        evs = _parse_anthropic_sse(r.text)
                        names = [n for n, _ in evs]
                        assert "error" in names
                        assert "message_delta" not in names
                        assert "message_stop" not in names

                    async def _openai_stream_worker(idx: int, use_stop: bool) -> None:
                        marker = MARKER_STOP_STREAM if use_stop else f"OpenAI chat #{idx}"
                        body: dict[str, Any] = {
                            "user": tricky_prom_tenant if idx == 0 else f"tenant-oai-{idx}",
                            "messages": [{"role": "user", "content": marker}],
                            "max_tokens": 48,
                            "stream": True,
                        }
                        if use_stop:
                            body["stop"] = ["<<STOP>>"]
                        r = await client.post("/v1/chat/completions", json=body)
                        assert r.status_code == 200
                        assert "x-ratelimit-limit-requests" in {
                            k.lower() for k in r.headers.keys()
                        }
                        chunks, saw_done = _parse_openai_sse(r.text)
                        assert saw_done
                        full_txt = "".join(
                            (c["choices"][0].get("delta") or {}).get("content") or ""
                            for c in chunks
                            if c.get("choices")
                        )
                        if use_stop:
                            assert "<<STOP>>" not in full_txt
                            assert "LEAKED_AFTER_STOP" not in full_txt
                        else:
                            assert "Verified response ok." in full_txt
                        usage_c = next(c["usage"] for c in reversed(chunks) if c.get("usage"))
                        assert int(usage_c["completion_tokens"]) > 0

                    async def _idempotency_singleflight_and_conflict_worker() -> None:
                        idem_key = "idem-concurrent-singleflight-1"
                        sf_tag = "sf-leader-1"
                        sf_entered_ev, sf_release_ev = engine.register_prefill_barrier(sf_tag)
                        idem_body = {
                            "user": "tenant-idem",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": f"Singleflight [TARGET:{sf_tag}] {MARKER_LONG_STREAM}",
                                }
                            ],
                            "max_tokens": 20,
                            "stream": False,
                        }
                        coalesced_before = int(
                            app.state.idempotency_registry.stats()["followers_coalesced"]
                        )
                        # Launch leader first and wait until it is genuinely in-flight on TPU!
                        leader_task = asyncio.create_task(
                            client.post(
                                "/v1/chat/completions",
                                headers={"Idempotency-Key": idem_key},
                                json=idem_body,
                            )
                        )
                        try:
                            entered = await asyncio.to_thread(sf_entered_ev.wait, 3.0)
                            assert entered, "Singleflight leader never entered engine prefill"
                            # Attach follower while leader is held in-flight -> true singleflight!
                            follower_task = asyncio.create_task(
                                client.post(
                                    "/v1/chat/completions",
                                    headers={"Idempotency-Key": idem_key},
                                    json=idem_body,
                                )
                            )
                            attach_deadline = time.perf_counter() + 3.0
                            while (
                                int(app.state.idempotency_registry.stats()["followers_coalesced"])
                                <= coalesced_before
                                and time.perf_counter() < attach_deadline
                            ):
                                await asyncio.sleep(0.001)
                            assert (
                                int(app.state.idempotency_registry.stats()["followers_coalesced"])
                                == coalesced_before + 1
                            ), "Follower did not coalesce onto the in-flight leader!"
                        finally:
                            sf_release_ev.set()

                        r1, r2 = await asyncio.gather(leader_task, follower_task)
                        assert r1.status_code == 200 and r2.status_code == 200
                        assert r1.json()["id"] == r2.json()["id"]
                        assert engine.target_begin_count(sf_tag) == 1, (
                            f"Expected exactly 1 engine execution for singleflight key, "
                            f"got {engine.target_begin_count(sf_tag)}"
                        )

                        # Cached replay after completion must still NOT re-execute the engine
                        r_replay = await client.post(
                            "/v1/chat/completions",
                            headers={"Idempotency-Key": idem_key},
                            json=idem_body,
                        )
                        assert r_replay.status_code == 200
                        assert r_replay.headers.get("X-Torad-Idempotency-Replayed") == "true"
                        assert r_replay.json()["id"] == r1.json()["id"]
                        assert engine.target_begin_count(sf_tag) == 1

                        # Payload mismatch -> 422
                        r_conflict = await client.post(
                            "/v1/chat/completions",
                            headers={"Idempotency-Key": idem_key},
                            json={**idem_body, "max_tokens": 21},
                        )
                        assert r_conflict.status_code == 422

                    async def _rate_limit_enforcement_worker() -> None:
                        # (1) RPM enforcement check
                        hdrs = {"X-Tenant-Id": "tenant-tight-cap"}
                        payload = {
                            "messages": [{"role": "user", "content": "quota check"}],
                            "max_tokens": 8,
                        }
                        ok1 = await client.post("/v1/chat/completions", headers=hdrs, json=payload)
                        ok2 = await client.post("/v1/chat/completions", headers=hdrs, json=payload)
                        denied = await client.post("/v1/chat/completions", headers=hdrs, json=payload)
                        assert ok1.status_code == 200 and ok2.status_code == 200
                        assert denied.status_code == 429
                        assert int(denied.headers.get("Retry-After", "0")) >= 1

                        # (2) Tight output token-bucket reconciliation check (frozen clock, 0 refill!):
                        #     otpm == 1024 + n_normal_output_tokens; each request reserves 1024 output tokens.
                        #     - Req 1: reserves 1024, emits n_normal -> reconciles balance to exactly 1024.
                        #     - Req 2: succeeds (200) ONLY because unused (1024 - n_normal) was refunded!
                        #              emits n_normal -> reconciles balance to 1024 - n_normal (< 1024).
                        #     - Req 3: denied (429 on output_tokens) ONLY because emitted 2*n_normal WAS charged!
                        otpm_hdrs = {"X-Tenant-Id": "tenant-otpm-reconcile"}
                        otpm_payload = {
                            "messages": [{"role": "user", "content": "otpm reconciliation check"}],
                            "max_tokens": 1024,
                        }
                        ot1 = await client.post(
                            "/v1/chat/completions", headers=otpm_hdrs, json=otpm_payload
                        )
                        assert ot1.status_code == 200
                        assert int(ot1.json()["usage"]["completion_tokens"]) == n_normal_output_tokens
                        ot2 = await client.post(
                            "/v1/chat/completions", headers=otpm_hdrs, json=otpm_payload
                        )
                        assert ot2.status_code == 200, (
                            f"Unused reserved output tokens were NOT refunded: {ot2.status_code} {ot2.text}"
                        )
                        assert int(ot2.json()["usage"]["completion_tokens"]) == n_normal_output_tokens
                        ot3 = await client.post(
                            "/v1/chat/completions", headers=otpm_hdrs, json=otpm_payload
                        )
                        assert ot3.status_code == 429, (
                            f"Actual emitted output tokens were NOT charged: {ot3.status_code} {ot3.text}"
                        )
                        assert "output_tokens" in ot3.text

                    async def _midstream_disconnect_workers() -> None:
                        # (1) Real ASGI `http.disconnect` mid-stream on both OpenAI & Anthropic SSE
                        #     with per-target abort verification!
                        _disc_oai_dec, disc_oai_abort = engine.register_target_events("disc-oai")
                        _disc_anth_dec, disc_anth_abort = engine.register_target_events("disc-anth")
                        frames_oai, frames_anth = await asyncio.gather(
                            _asgi_midstream_disconnect(
                                "/v1/chat/completions",
                                {
                                    "messages": [
                                        {
                                            "role": "user",
                                            "content": f"Drop OAI [TARGET:disc-oai] {MARKER_LONG_STREAM}",
                                        }
                                    ],
                                    "max_tokens": 200,
                                    "stream": True,
                                },
                                {
                                    "X-Tenant-Id": "tenant-disc-oai",
                                    "Idempotency-Key": "idem-disc-oai-stream",
                                },
                                frames_before_drop=3,
                            ),
                            _asgi_midstream_disconnect(
                                "/v1/messages",
                                {
                                    "messages": [
                                        {
                                            "role": "user",
                                            "content": f"Drop Anth [TARGET:disc-anth] {MARKER_LONG_STREAM}",
                                        }
                                    ],
                                    "max_tokens": 200,
                                    "stream": True,
                                },
                                {
                                    "X-Tenant-Id": "tenant-disc-anth",
                                    "Idempotency-Key": "idem-disc-anth-stream",
                                },
                                frames_before_drop=3,
                            ),
                        )
                        assert frames_oai >= 3 and frames_anth >= 3
                        assert await asyncio.to_thread(disc_oai_abort.wait, 3.0)
                        assert await asyncio.to_thread(disc_anth_abort.wait, 3.0)

                        # (2) Cancelled in-flight `httpx.AsyncClient(ASGITransport)` tasks:
                        #     each target runs in its OWN concurrent coroutine, cancels IMMEDIATELY
                        #     on its own first decode step (so a fast target can never finish early),
                        #     drains cleanly in `finally:`, and verifies its own abort event!
                        cancel_specs = [
                            (
                                "/v1/chat/completions" if i % 2 == 0 else "/v1/messages",
                                f"tenant-cancel-{i}",
                                f"idem-cancel-task-{i}",
                                f"cancel-{i}",
                            )
                            for i in range(4)
                        ]

                        async def _cancel_one_target(
                            path: str, tenant: str, ikey: str, tag: str
                        ) -> None:
                            dec_ev, abort_ev = engine.register_target_events(tag)
                            req_task = asyncio.create_task(
                                client.post(
                                    path,
                                    headers={
                                        "X-Tenant-Id": tenant,
                                        "Idempotency-Key": ikey,
                                    },
                                    json={
                                        "messages": [
                                            {
                                                "role": "user",
                                                "content": f"Cancel [TARGET:{tag}] {MARKER_LONG_STREAM}",
                                            }
                                        ],
                                        "max_tokens": 240,
                                        "stream": True,
                                    },
                                )
                            )
                            try:
                                ready = await asyncio.to_thread(dec_ev.wait, 3.0)
                                assert ready, f"Target {tag!r} never entered decode before cancel"
                                assert not req_task.done(), (
                                    f"Target {tag!r} finished naturally before cancel fired!"
                                )
                                req_task.cancel()
                                with pytest.raises(asyncio.CancelledError):
                                    await req_task
                                aborted = await asyncio.to_thread(abort_ev.wait, 3.0)
                                assert aborted, f"Target {tag!r} did not abort cleanly after cancel"
                            finally:
                                if not req_task.done():
                                    req_task.cancel()
                                    await asyncio.gather(req_task, return_exceptions=True)

                        await asyncio.gather(*(_cancel_one_target(*spec) for spec in cancel_specs))

                        # Retry ALL 6 disconnected/cancelled Idempotency-Keys under their EXACT
                        # original `(endpoint, X-Tenant-Id, Idempotency-Key)` scope -> ZERO wedged keys!
                        all_retry_targets = [
                            ("/v1/chat/completions", "tenant-disc-oai", "idem-disc-oai-stream"),
                            ("/v1/messages", "tenant-disc-anth", "idem-disc-anth-stream"),
                            *((p, t, k) for p, t, k, _ in cancel_specs),
                        ]
                        for retry_path, retry_tenant, key_to_retry in all_retry_targets:
                            retry_r = await client.post(
                                retry_path,
                                headers={
                                    "X-Tenant-Id": retry_tenant,
                                    "Idempotency-Key": key_to_retry,
                                },
                                json={
                                    "messages": [{"role": "user", "content": "post-disconnect retry"}],
                                    "max_tokens": 12,
                                },
                            )
                            assert retry_r.status_code == 200, (
                                f"Idempotency-Key ({retry_tenant!r}, {key_to_retry!r}) wedged "
                                f"after disconnect: {retry_r.status_code} {retry_r.text}"
                            )

                    await asyncio.gather(
                        *(_anth_stop_seq_worker(i) for i in range(4)),
                        *(_anth_normal_worker(i) for i in range(4)),
                        _anth_prefill_error_worker(),
                        *(_openai_stream_worker(i, use_stop=(i % 2 == 1)) for i in range(6)),
                        _idempotency_singleflight_and_conflict_worker(),
                        _rate_limit_enforcement_worker(),
                        _midstream_disconnect_workers(),
                    )
                finally:
                    stop_scraping.set()
                    await scraper_task

                # Give background scheduler loop one brief tick to finish aborting cancelled slots
                deadline = time.perf_counter() + 2.0
                while len(engine.sessions) > 0 and time.perf_counter() < deadline:
                    await asyncio.sleep(0.005)

                # --- Phase 3: Verify `/metrics` & `/metrics/prometheus` & Zero-Leak Accounting ---
                assert scrape_count >= 5
                assert max(scrape_latencies_ms) < 250.0, (
                    f"/metrics blocked on engine execution: max={max(scrape_latencies_ms):.1f}ms"
                )

                final_m_resp = await client.get("/metrics")
                assert final_m_resp.status_code == 200
                final_m = final_m_resp.json()
                assert final_m["inflight_requests"] == 0
                assert final_m["active_decode_sessions"] == 0
                assert final_m["prefilling_sessions"] == 0
                assert final_m["pending_requests"] == 0

                # Zero leaked rate-limiter reservations; every allowed reservation reconciled!
                rl_stats = final_m["rate_limiter"]
                assert rl_stats["active_reservations"] == 0, f"Leaked reservations: {rl_stats}"
                assert rl_stats["denied"] >= 1
                assert rl_stats["allowed"] > 0
                assert rl_stats["allowed"] == rl_stats["reconciled"], (
                    f"Quota reservation leak: allowed={rl_stats['allowed']} != reconciled={rl_stats['reconciled']}"
                )

                # Zero wedged in-flight Idempotency-Keys!
                idem_stats = final_m["idempotency"]
                assert idem_stats["inflight_entries"] == 0, f"Wedged idempotency keys: {idem_stats}"
                assert idem_stats["replayed_hits"] >= 1
                assert idem_stats["payload_conflicts"] >= 1

                # Escaped Prometheus labels asserted against a LITERAL wire oracle + strict grammar parse!
                prom_resp = await client.get("/metrics/prometheus")
                assert prom_resp.status_code == 200
                prom_text = prom_resp.text
                expected_literal_wire_label = r'tenant="tenant\"quote\\slash\nnewline"'
                assert expected_literal_wire_label in prom_text, (
                    f"Expected literal escaped Prometheus label {expected_literal_wire_label!r} in:\n{prom_text}"
                )
                merged_prom = merge_prometheus_text_blocks({"replica-soak-0": prom_text})
                assert expected_literal_wire_label in merged_prom

    try:
        asyncio.run(_run_protocol_and_disconnect_soak())
        _assert_zero_engine_and_scheduler_leaks(engine, scheduler)
        assert engine.aborted_sessions >= 6
    finally:
        scheduler.stop()
        engine.shutdown()
