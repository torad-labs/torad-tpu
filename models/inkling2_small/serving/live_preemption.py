# cython: annotation_typing=False
"""Live mid-decode preemption for the v3 serving stack.

`LivePreemptionCoordinatorV3` lets the decode scheduler suspend a low-priority
(background) decode stream to free an HBM decode slot / KV pages, and resume it
later from the exact next token — without dropping, duplicating, or disconnecting
its SSE stream. It also pauses a stream whose next step finds no free KV page, so
one session crossing a page boundary on a full pool does not fail its whole batch. The suspended stream's KV pages move HBM -> host (via
`TieredKVManagerV3.swap_out_session`) or are registered with the prefix cache, the
boundary state is captured via ``engine._capture_slot_boundary`` /
``engine._capture_subpage_tail``, and the engine session is closed with
``commit_turn=False`` so the slot returns to the pool. Resume allocates a fresh
session, puts pages back, restores the boundary/tail snapshots, and hands back the
*same* `_ActiveDecode` object. The detokenizer thread may still be working through
the stream's last step when it pauses; it writes its text buffers and stop flags
into that object, so a copy taken at pause time would replay or lose text and miss
a stop string.

Anti-thrash guards:
  - `min_preempt_interval_s` — global cooldown between preemptions.
  - `v_advantage_margin` — incoming tenant's virtual time must lag the victim's by
    at least this many virtual tokens, unless the victim is marked background.
  - `max_preempts_per_request` — a session can only be preempted so many times.
  - `max_paused_sessions` — bound on the paused backlog.
  - `min_decode_tokens_before_preempt` — a stream that has not emitted its first
    few tokens is never preempted.
"""

from __future__ import annotations

from contextlib import nullcontext
import time
from dataclasses import dataclass
from typing import AbstractSet, Any, Optional, Sequence, Tuple

from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
from models.inkling2_small.serving.admission import (
    KVPagePoolExhausted,
    decompose_engine_page_pool_v3,
    engine_tracks_kv_pages_v3,
)
from models.inkling2_small.serving.fair_batch_prefill import PreemptionCandidate
from models.inkling2_small.serving.prefix_cache import compute_page_hashes
from models.inkling2_small.serving.scheduler import _ActiveDecode


def _page_size_of(engine: Any, override: Optional[int]) -> int:
    if override is not None:
        return int(override)
    for obj in (engine, getattr(engine, "tiered_kv", None), getattr(engine, "prefix_cache", None)):
        size = getattr(obj, "page_size", None)
        if isinstance(size, int) and size > 0:
            return size
    gkv = getattr(engine, "global_kv", None)
    size = getattr(gkv, "page_size", None)
    if isinstance(size, int) and size > 0:
        return size
    return BLOCKSPEC_PAGE_SIZE


def _hash_full_pages(committed: Sequence[int], full_pages: int, page_size: int) -> Tuple[bytes, ...]:
    return tuple(compute_page_hashes(committed[:full_pages * page_size], page_size=page_size))


@dataclass
class PausedDecodeSession:
    """Exact mid-stream state of a preempted `_ActiveDecode`."""

    act: _ActiveDecode
    req: Any
    session_id: str
    tenant_id: str
    committed_token_ids: Tuple[int, ...]
    page_hashes: Tuple[bytes, ...]
    boundary_snapshot: Any
    tail_snapshot: Any
    swap_record: Any
    paused_at: float
    preempt_count: int
    vtc_key: str = ""
    paused_mono: float = 0.0
    explicit_now_at_pause: bool = False


def _resume_page_demand(engine: Any, paused: "PausedDecodeSession") -> int:
    """HBM pages a paused session needs from `(free_unpinned + evictable)` to resume.

    Pages already pinned (`refcount > parked_count`) in the prefix cache cost 0 from
    `(free_unpinned + evictable)`. Unpinned cached pages (`refcount == 0` / parked-only)
    are counted inside `evictable_page_count`, so pinning them consumes 1 unit of
    `(free_unpinned + evictable)` just like restoring an evicted Tier-2 page does.
    """
    cache = getattr(engine, "prefix_cache", None)
    get_entry = getattr(cache, "get_entry", None) if cache is not None else None
    tier = getattr(engine, "tiered_kv", None)
    tracks_evictable = cache is not None and getattr(cache, "evictable_page_count", None) is not None
    parked_counts = getattr(cache, "_parked_page_counts", None) if tracks_evictable else None

    if tracks_evictable and callable(get_entry):
        needed_full = 0
        for h in paused.page_hashes:
            entry = get_entry(h)
            if entry is not None:
                rc = int(getattr(entry, "refcount", 0) or 0)
                pk = int(parked_counts.get(h, 0)) if isinstance(parked_counts, dict) else 0
                if rc > pk:
                    continue
            needed_full += 1
        tail_plus_step = 2 if paused.tail_snapshot is not None else 1
        return needed_full + tail_plus_step

    def resident(h: bytes) -> bool:
        if callable(get_entry) and get_entry(h) is not None:
            return True
        if tier is not None:
            entry_fn = getattr(tier, "_entry", None)
            if callable(entry_fn):
                try:
                    entry = entry_fn(h)
                except Exception:
                    entry = None
                if entry is not None and getattr(entry, "phys_page", None) is not None:
                    return True
        return False

    missing = sum(1 for h in paused.page_hashes if not resident(h))
    return missing + 2


class LivePreemptionCoordinatorV3:
    """Coordinates zero-token-drop preemption of live decode streams."""

    def __init__(
        self,
        *,
        min_preempt_interval_s: float = 0.5,
        min_active_residency_s: float = 1.0,
        page_pressure_wait_trigger_s: float = 1.5,
        paused_starvation_boost_s: float = 5.0,
        v_advantage_margin: float = 256.0,
        max_preempts_per_request: int = 3,
        max_paused_sessions: int = 64,
        min_decode_tokens_before_preempt: int = 4,
        page_size: Optional[int] = None,
        background_tenants: Optional[Sequence[str]] = None,
    ) -> None:
        self.min_preempt_interval_s = float(min_preempt_interval_s)
        self.min_active_residency_s = max(0.0, float(min_active_residency_s))
        self.page_pressure_wait_trigger_s = max(0.0, float(page_pressure_wait_trigger_s))
        self.paused_starvation_boost_s = max(0.0, float(paused_starvation_boost_s))
        self.v_advantage_margin = float(v_advantage_margin)
        self.max_preempts_per_request = int(max_preempts_per_request)
        self.max_paused_sessions = int(max_paused_sessions)
        self.min_decode_tokens_before_preempt = int(min_decode_tokens_before_preempt)
        self.page_size = page_size
        self.background_tenants = {str(t) for t in (background_tenants or ())}
        self._paused: list[PausedDecodeSession] = []
        self._last_preempt_at: Optional[float] = None
        self._stats = {
            "preemptions_total": 0,
            "page_pressure_preemptions": 0,
            "resumes_total": 0,
            "skipped_cooldown": 0,
            "skipped_margin": 0,
            "resume_retries": 0,
        }

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, int]:
        return {
            "preemptions_total": int(self._stats["preemptions_total"]),
            "page_pressure_preemptions": int(self._stats["page_pressure_preemptions"]),
            "resumes_total": int(self._stats["resumes_total"]),
            "currently_paused": len(self._paused),
            "skipped_cooldown": int(self._stats["skipped_cooldown"]),
            "skipped_margin": int(self._stats["skipped_margin"]),
            "resume_retries": int(self._stats["resume_retries"]),
        }

    @property
    def paused_sessions(self) -> Tuple[PausedDecodeSession, ...]:
        return tuple(self._paused)

    # ------------------------------------------------------------- selection
    def _tenant(self, obj: Any) -> str:
        return str(getattr(obj, "tenant_id", None) or getattr(getattr(obj, "req", None), "tenant_id", "default") or "default")

    def _vtc_key(self, obj: Any) -> str:
        direct = getattr(obj, "vtc_key", None)
        if direct:
            return str(direct)
        req = getattr(obj, "req", None)
        if req is not None:
            rk = getattr(req, "vtc_key", None)
            if rk:
                return str(rk)
        return self._tenant(obj)

    @staticmethod
    def _lookup_session(engine: Any, session_id: str) -> Any:
        if engine is None:
            return None
        sessions = getattr(engine, "sessions", None)
        if isinstance(sessions, dict):
            sess = sessions.get(session_id)
            if sess is not None:
                return sess
        getter = getattr(engine, "session", None)
        return getter(session_id) if callable(getter) else None

    def _session_total_pages(self, engine: Any, act: Any) -> int:
        sess = self._lookup_session(engine, str(getattr(act, "session_id", "")))
        if sess is None:
            return 1
        ptab = getattr(sess, "page_table", None)
        if ptab is not None:
            return max(0, len(ptab))
        toks = getattr(sess, "token_ids", None)
        if toks:
            ps = _page_size_of(engine, self.page_size)
            return (len(toks) + ps - 1) // ps
        return 1

    def _marginal_reclaimable_pages(
        self,
        engine: Any,
        act: Any,
        released_hash_counts: dict[bytes, int],
    ) -> int:
        """Exact marginal HBM pages freed (`free_unpinned + evictable`) if `act` is suspended next."""
        if engine is None:
            return 1
        sess = self._lookup_session(engine, str(getattr(act, "session_id", "")))
        if sess is None:
            return 0
        ptab = getattr(sess, "page_table", None)
        total_pages = len(ptab) if ptab is not None else 0
        if total_pages <= 0:
            return 0
        tiered = getattr(engine, "tiered_kv", None)
        cache = getattr(engine, "prefix_cache", None)
        if tiered is None and cache is not None:
            # Without Tier-2 Host DDR5, `_register_pages_in_cache` pins full pages in HBM;
            # only sub-page tail / uncached overshoot pages return to `_free_pages`.
            ps = _page_size_of(engine, self.page_size)
            toks = getattr(sess, "token_ids", None) or ()
            full_pages = len(toks) // ps
            return max(0, total_pages - full_pages)

        c_hashes = tuple(getattr(sess, "cached_page_hashes", ()) or ())
        private_pages = max(0, total_pages - len(c_hashes))
        if cache is None or not c_hashes:
            return total_pages

        get_entry = getattr(cache, "get_entry", None)
        parked_counts = getattr(cache, "_parked_page_counts", None)
        freed_cached = 0
        for h in c_hashes[:total_pages]:
            prev_rel = released_hash_counts.get(h, 0)
            new_rel = prev_rel + 1
            released_hash_counts[h] = new_rel
            entry = get_entry(h) if callable(get_entry) else None
            if entry is None:
                continue
            rc = int(getattr(entry, "refcount", 1) or 0)
            pk = int(parked_counts.get(h, 0)) if isinstance(parked_counts, dict) else 0
            # Counts as newly evictable on the exact release that drops live refcount <= parked pins.
            if (rc - prev_rel) > pk and (rc - new_rel) <= pk:
                freed_cached += 1
        return private_pages + freed_cached

    def _is_background(self, act: Any) -> bool:
        req = getattr(act, "req", None)
        if bool(getattr(act, "background", False)):
            return True
        if req is not None:
            if bool(getattr(req, "background", False)):
                return True
            if getattr(req, "tenant_class", None) == "background":
                return True
            if getattr(req, "priority", None) == "background":
                return True
        return self._tenant(act) in self.background_tenants

    def _is_finished_or_cancelled(self, act: Any) -> bool:
        if bool(getattr(act, "finished", False)):
            return True
        if bool(getattr(act, "async_stopped", False)):
            return True
        req = getattr(act, "req", None)
        cancelled = getattr(req, "cancelled", None) if req is not None else None
        if cancelled is None:
            return False
        is_set = getattr(cancelled, "is_set", None)
        return bool(is_set()) if callable(is_set) else bool(cancelled)

    def select_preemption_victim(
        self,
        incoming_req: Any,
        active_decodes: Sequence[Any],
        vtc: Any,
        *,
        engine: Any = None,
        now: Optional[float] = None,
    ) -> Optional[PreemptionCandidate]:
        """Pick the best preemption victim for `incoming_req`, or None if none qualifies."""
        now = time.monotonic() if now is None else float(now)
        if (
            self._last_preempt_at is not None
            and now - self._last_preempt_at < self.min_preempt_interval_s
        ):
            self._stats["skipped_cooldown"] += 1
            return None

        incoming_key = self._vtc_key(incoming_req)
        in_v = float(vtc.virtual_time(incoming_key)) if vtc is not None else 0.0

        eligible: list[Any] = []
        margin_blocked = 0
        for act in active_decodes:
            if act is None or self._is_finished_or_cancelled(act):
                continue
            emitted = int(getattr(act, "tpu_emitted_tokens", 0))
            if emitted < self.min_decode_tokens_before_preempt:
                continue
            session_id = str(getattr(act, "session_id", ""))
            count = int(getattr(act, "preempt_count", 0) or 0)
            if count >= self.max_preempts_per_request:
                continue
            v_key = self._vtc_key(act)
            victim = PreemptionCandidate(
                session_id=session_id,
                tenant_id=v_key,
                uncommitted_tokens=emitted,
                pinned=bool(getattr(act, "pinned", False)),
            )
            if bool(getattr(act, "pinned", False)):
                continue
            if not self._is_background(act):
                v = float(vtc.virtual_time(v_key)) if vtc is not None else 0.0
                if v - in_v < self.v_advantage_margin:
                    margin_blocked += 1
                    continue
            eligible.append(victim)

        if not eligible:
            if margin_blocked:
                self._stats["skipped_margin"] += 1
            return None
        chosen = (
            vtc.select_preemption_victim(eligible)
            if vtc is not None
            else max(eligible, key=lambda c: (c.uncommitted_tokens,))
        )
        if chosen is None:
            return None
        chosen_act = next(
            (a for a in active_decodes if str(getattr(a, "session_id", "")) == chosen.session_id),
            None,
        )
        if chosen_act is None:
            return chosen
        return PreemptionCandidate(
            session_id=chosen.session_id,
            tenant_id=self._tenant(chosen_act),
            uncommitted_tokens=chosen.uncommitted_tokens,
            pinned=chosen.pinned,
        )

    def select_page_pressure_victims(
        self,
        active_decodes: Sequence[Any],
        *,
        needed_pages: int,
        engine: Any = None,
        vtc: Any = None,
        incoming_req: Optional[Any] = None,
        incoming_wait_s: float = 0.0,
        exclude_session_ids: Optional[AbstractSet[str]] = None,
        require_more_pages_or_vtc_than: Optional[Any] = None,
        emergency: bool = False,
        min_active_residency_s: Optional[float] = None,
        now: Optional[float] = None,
    ) -> list[Any]:
        """Select active decode victim(s) to swap to Host DDR5 so `needed_pages` free in HBM."""
        now_val = time.monotonic() if now is None else float(now)
        if engine is not None:
            self.prune_cancelled(engine)
        paused_room = max(0, self.max_paused_sessions - len(self._paused))
        if paused_room <= 0 or not active_decodes:
            return []

        if (
            not emergency
            and self._last_preempt_at is not None
            and 0.0 <= (now_val - self._last_preempt_at) < self.min_preempt_interval_s
        ):
            self._stats["skipped_cooldown"] += 1
            return []

        eff_residency = (
            self.min_active_residency_s
            if min_active_residency_s is None
            else max(0.0, float(min_active_residency_s))
        )
        in_v = (
            float(vtc.virtual_time(self._vtc_key(incoming_req)))
            if (incoming_req is not None and vtc is not None)
            else 0.0
        )
        ref_act = require_more_pages_or_vtc_than
        ref_v = (
            float(vtc.virtual_time(self._vtc_key(ref_act)))
            if (ref_act is not None and vtc is not None)
            else 0.0
        )
        ref_pages = self._session_total_pages(engine, ref_act) if ref_act is not None else 0

        ranked: list[tuple[tuple[int, float, int, int, str], Any]] = []
        cooldown_blocked = 0
        margin_blocked = 0
        for act in active_decodes:
            if act is None or self._is_finished_or_cancelled(act):
                continue
            if bool(getattr(act, "pinned", False)):
                continue
            sid = str(getattr(act, "session_id", ""))
            if exclude_session_ids is not None and sid in exclude_session_ids:
                continue
            emitted = int(getattr(act, "tpu_emitted_tokens", 0))
            count = int(getattr(act, "preempt_count", 0) or 0)
            is_bg = self._is_background(act)
            if not emergency:
                if emitted < self.min_decode_tokens_before_preempt:
                    cooldown_blocked += 1
                    continue
                if count >= self.max_preempts_per_request:
                    continue
                act_since = getattr(act, "active_since", None)
                if act_since is not None and 0.0 <= (now_val - float(act_since)) < eff_residency:
                    cooldown_blocked += 1
                    continue

            act_v = float(vtc.virtual_time(self._vtc_key(act))) if vtc is not None else 0.0
            act_pages = self._session_total_pages(engine, act)
            if act_pages <= 0:
                continue

            if ref_act is not None:
                if not is_bg and act_pages <= ref_pages and act_v <= ref_v:
                    margin_blocked += 1
                    continue
            elif not emergency and incoming_req is not None:
                waited_long = float(incoming_wait_s) >= self.page_pressure_wait_trigger_s
                if not is_bg and not waited_long and act_v <= in_v:
                    margin_blocked += 1
                    continue

            sort_key = (0 if is_bg else 1, -act_v, -act_pages, count, sid)
            ranked.append((sort_key, act))

        if not ranked:
            if cooldown_blocked:
                self._stats["skipped_cooldown"] += 1
            elif margin_blocked:
                self._stats["skipped_margin"] += 1
            return []

        ranked.sort(key=lambda item: item[0])
        target_pages = max(1, int(needed_pages))
        released_hashes: dict[bytes, int] = {}
        chosen: list[Any] = []
        freed_so_far = 0
        for _key, act in ranked:
            if len(chosen) >= paused_room:
                break
            probe_hashes = dict(released_hashes)
            gain = self._marginal_reclaimable_pages(engine, act, probe_hashes)
            if gain <= 0:
                continue
            released_hashes = probe_hashes
            chosen.append(act)
            freed_so_far += gain
            if freed_so_far >= target_pages:
                break

        if not chosen or (not emergency and freed_so_far < target_pages):
            return []
        return chosen

    # ------------------------------------------------------------- suspend
    def _resolve_session(self, engine: Any, act: Any) -> Any:
        sessions = getattr(engine, "sessions", None)
        sess = None
        if isinstance(sessions, dict):
            sess = sessions.get(act.session_id)
        if sess is None:
            getter = getattr(engine, "session", None)
            sess = getter(act.session_id) if callable(getter) else None
        if sess is None:
            raise KeyError(f"engine has no live session {act.session_id!r}")
        return sess

    def _hash_pages(self, engine: Any, committed: Sequence[int], full_pages: int, page_size: int) -> Tuple[bytes, ...]:
        cache = getattr(engine, "prefix_cache", None)
        if cache is not None and callable(getattr(cache, "compute_page_hashes", None)):
            return tuple(h for h in cache.compute_page_hashes(list(committed))[:full_pages])
        return _hash_full_pages(committed, full_pages, page_size)

    def _capture_boundary(self, engine: Any, slot_id: int, total: int):
        fn = getattr(engine, "_capture_slot_boundary", None) or getattr(engine, "capture_slot_boundary", None)
        if callable(fn):
            return fn(slot_id, boundary_tokens=total)
        return None

    def _capture_tail(self, engine: Any, sess: Any, committed: Sequence[int], tail_phys: int, boundary):
        fn = getattr(engine, "_capture_subpage_tail", None) or getattr(engine, "capture_subpage_tail", None)
        if callable(fn):
            return fn(tail_phys, committed, boundary)
        return None

    def suspend_active_decode(
        self,
        engine: Any,
        act: _ActiveDecode,
        *,
        vtc: Any = None,
        now: Optional[float] = None,
        page_pressure: bool = False,
    ) -> PausedDecodeSession:
        """Suspend an in-flight decode stream; frees its HBM slot + pages, keeps all state."""
        explicit_now = now is not None
        mono_now = time.monotonic()
        now = mono_now if now is None else float(now)
        self.prune_cancelled(engine)
        if len(self._paused) >= self.max_paused_sessions:
            raise RuntimeError(
                f"live preemption limit reached ({self.max_paused_sessions} paused sessions)"
            )

        with getattr(engine, "_exec_lock", None) or nullcontext():
            # 1. Drain any in-flight async snapshots so state is coherent before we read it.
            flush = getattr(engine, "flush_prefix_snapshots", None)
            if callable(flush):
                flush()

            sess = self._resolve_session(engine, act)
            committed = tuple(int(t) for t in sess.token_ids)
            total = len(committed)
            page_size = _page_size_of(engine, self.page_size)
            full_pages = total // page_size
            tail_len = total % page_size

            # 2. Capture boundary state (recurrent state at exactly `total` tokens).
            boundary = self._capture_boundary(engine, sess.slot_id, total)

            # 3. Capture the sub-page tail (KV bytes of the partial page) if any.
            tail_snapshot = None
            if tail_len:
                tail_phys = sess.page_table[full_pages]
                tail_snapshot = self._capture_tail(engine, sess, committed, tail_phys, boundary)

            # 4. Move full pages to the host tier (or register them in the prefix cache).
            hashes = self._hash_pages(engine, committed, full_pages, page_size)
            tiered = getattr(engine, "tiered_kv", None)
            swap_record = None
            if tiered is not None:
                mirror = getattr(engine, "_mirror_page_to_host_tier", None)
                for i, h in enumerate(hashes):
                    if callable(mirror):
                        mirror(
                            h,
                            sess.page_table[i],
                            snapshot=boundary if (i + 1) * page_size == total else None,
                            boundary_tokens=(i + 1) * page_size,
                        )
                swap_record = tiered.swap_out_session(
                    sess.session_id,
                    hashes,
                    snapshot=boundary,
                    boundary_tokens=total,
                    token_count=total,
                )
            elif getattr(engine, "prefix_cache", None) is not None:
                self._register_pages_in_cache(engine, sess, hashes, boundary, page_size)

            # 5. Free the slot; decoder/parser/out_queue stay alive on the paused record.
            try:
                self._close_session(engine, sess.session_id)
            except Exception:
                if swap_record is not None:
                    tiered.complete_swap(swap_record)
                elif hashes and getattr(engine, "prefix_cache", None) is not None:
                    engine.prefix_cache.release_pages(hashes)
                raise

        preempt_count = int(getattr(act, "preempt_count", 0) or 0) + 1

        vtc_key = self._vtc_key(act)
        paused = PausedDecodeSession(
            act=act,
            req=act.req,
            session_id=act.session_id,
            tenant_id=self._tenant(act),
            committed_token_ids=committed,
            page_hashes=tuple(hashes),
            boundary_snapshot=boundary,
            tail_snapshot=tail_snapshot,
            swap_record=swap_record,
            paused_at=now,
            preempt_count=preempt_count,
            vtc_key=vtc_key,
            paused_mono=mono_now,
            explicit_now_at_pause=explicit_now,
        )
        self._paused.append(paused)
        self._last_preempt_at = now
        self._stats["preemptions_total"] += 1
        if page_pressure:
            self._stats["page_pressure_preemptions"] += 1
        self._vtc_set_active(vtc, vtc_key, delta=-1)
        return paused

    def _register_pages_in_cache(self, engine, sess, hashes, boundary, page_size):
        """Prefix-cache fallback: pin full pages in the cache so close_session keeps them."""
        cache = engine.prefix_cache
        insert = getattr(cache, "insert_or_pin_page", None)
        if not callable(insert):
            return
        # Keep independent paused pins after close releases the caller's pages.
        parked = []
        try:
            for i, h in enumerate(hashes):
                parent = hashes[i - 1] if i else None
                phys = sess.page_table[i]
                if i >= len(sess.cached_page_hashes):
                    snap = boundary if (i + 1) * page_size == len(sess.token_ids) else None
                    canon, deduped = insert(parent, h, phys, snapshot=snap)
                    if deduped and canon != phys:
                        engine._free_pages.append(phys)
                        sess.page_table[i] = canon
                    sess.cached_page_hashes.append(h)
                insert(parent, h, sess.page_table[i])
                parked.append(h)
        except Exception:
            cache.release_pages(parked)
            raise

    # --------------------------------------------------------------- resume
    @staticmethod
    def _close_session(engine: Any, session_id: str) -> None:
        try:
            engine.close_session(session_id, commit_turn=False)
        except TypeError:
            engine.close_session(session_id)

    @staticmethod
    def _discard_swap(engine: Any, paused: PausedDecodeSession) -> None:
        if paused.swap_record is not None:
            tier = getattr(engine, "tiered_kv", None)
            if tier is not None:
                complete = getattr(tier, "complete_swap", None)
                if callable(complete):
                    complete(paused.swap_record)
                else:
                    with tier._lock:
                        if tier._swaps.get(paused.session_id) is paused.swap_record:
                            del tier._swaps[paused.session_id]
        elif paused.page_hashes:
            cache = getattr(engine, "prefix_cache", None)
            release = getattr(cache, "release_pages", None) if cache is not None else None
            if callable(release):
                release(paused.page_hashes)

    def discard_paused(self, engine: Any, session_id: str) -> bool:
        """Release the swap record and end a paused stream without resuming it."""
        for index, paused in enumerate(self._paused):
            if paused.session_id == session_id:
                self._paused.pop(index)
                self._discard_swap(engine, paused)
                req = paused.req
                finish = getattr(req, "finish_once", None)
                if callable(finish):
                    finish()
                else:
                    req.out_queue.put(None)
                return True
        return False

    def prune_cancelled(self, engine: Any) -> int:
        """Discard cancelled streams and return the number of freed paused slots."""
        cancelled = [p.session_id for p in self._paused if self._is_finished_or_cancelled(p)]
        return sum(self.discard_paused(engine, session_id) for session_id in cancelled)


    def paused_page_demand(self, engine: Any) -> int:
        return sum(_resume_page_demand(engine, p) for p in self._paused)

    def pause_age(self, paused: PausedDecodeSession, now: Optional[float] = None) -> float:
        if now is not None:
            return max(0.0, float(now) - float(paused.paused_at))
        if paused.explicit_now_at_pause and paused.paused_mono > 0.0:
            return max(0.0, time.monotonic() - float(paused.paused_mono))
        return max(0.0, time.monotonic() - float(paused.paused_at))

    def is_starved(self, paused: PausedDecodeSession, now: Optional[float] = None) -> bool:
        if self.paused_starvation_boost_s <= 0.0:
            return False
        return self.pause_age(paused, now=now) >= self.paused_starvation_boost_s

    @staticmethod
    def _available_pool_pages(engine: Any) -> Optional[int]:
        if not engine_tracks_kv_pages_v3(engine):
            return None
        cache = getattr(engine, "prefix_cache", None)
        if getattr(engine, "_free_pages", None) is not None or (
            cache is not None and getattr(cache, "evictable_page_count", None) is not None
        ):
            free_unpinned, evictable = decompose_engine_page_pool_v3(engine)
            available = free_unpinned + evictable
        else:
            raw_avail = getattr(engine, "free_page_count", None)
            if raw_avail is None:
                return None
            available = max(0, int(raw_avail))
        reserved_fn = getattr(engine, "_reserved_prefill_pages", None)
        if callable(reserved_fn):
            available = max(0, available - int(reserved_fn()))
        return available

    def _ordered_paused(
        self, vtc: Any = None, now: Optional[float] = None
    ) -> list[PausedDecodeSession]:
        def key(p: PausedDecodeSession):
            vk = p.vtc_key or p.tenant_id
            if vtc is not None:
                try:
                    v = float(vtc.virtual_time(vk))
                except Exception:
                    v = 0.0
            else:
                v = 0.0
            if self.is_starved(p, now=now):
                return (0, float(p.paused_at), v)
            return (1, v, float(p.paused_at))

        return sorted(self._paused, key=key)

    def _select_resumable_paused(
        self,
        engine: Any,
        *,
        vtc: Any = None,
        now: Optional[float] = None,
        active_decode_count: int = 0,
        headroom_pages: Optional[int] = None,
    ) -> Optional[PausedDecodeSession]:
        if not self._paused:
            return None
        ordered = self._ordered_paused(vtc, now=now)
        available = self._available_pool_pages(engine)
        if available is None:
            return ordered[0]
        eff_headroom = (
            max(0, int(headroom_pages))
            if headroom_pages is not None
            else max(0, int(active_decode_count))
        )
        head = ordered[0]
        if _resume_page_demand(engine, head) + eff_headroom <= available:
            return head
        # Anti-starvation: once the head paused decode has waited >= 5.0s, hold freeing
        # pages for it instead of letting younger small paused decodes bypass it.
        if self.is_starved(head, now=now):
            return None
        for cand in ordered[1:]:
            if _resume_page_demand(engine, cand) + eff_headroom <= available:
                return cand
        return None

    def can_resume_next(
        self,
        engine: Any,
        *,
        active_count: int = 0,
        active_decode_count: int = 0,
        headroom_pages: Optional[int] = None,
        vtc: Any = None,
        now: Optional[float] = None,
    ) -> bool:
        self.prune_cancelled(engine)
        if not self._paused:
            return False
        max_slots = getattr(engine, "max_slots", None)
        if max_slots is None:
            max_slots = 32
        if int(active_count) >= int(max_slots):
            return False
        return (
            self._select_resumable_paused(
                engine,
                vtc=vtc,
                now=now,
                active_decode_count=active_decode_count,
                headroom_pages=headroom_pages,
            )
            is not None
        )

    def next_to_resume(
        self, vtc: Any = None, *, now: Optional[float] = None
    ) -> Optional[PausedDecodeSession]:
        return self._pick_resume(vtc, now=now) if self._paused else None

    @staticmethod
    def _pool_can_take(
        engine: Any, paused: PausedDecodeSession, *, headroom_pages: int = 0
    ) -> bool:
        """Whether the KV pool has room to resume `paused` now."""
        available = LivePreemptionCoordinatorV3._available_pool_pages(engine)
        if available is None:
            return True
        return _resume_page_demand(engine, paused) + max(0, int(headroom_pages)) <= int(available)

    def _vtc_set_active(self, vtc: Any, tenant: str, delta: int) -> None:
        if vtc is None or delta == 0:
            return
        if delta < 0:
            complete = getattr(vtc, "complete_request", None)
            if callable(complete):
                try:
                    complete(tenant)
                except Exception:
                    pass
            return
        active = getattr(vtc, "_active", None)
        if isinstance(active, dict):
            active[tenant] = int(active.get(tenant, 0)) + int(delta)

    def _pick_resume(
        self, vtc: Any, *, now: Optional[float] = None
    ) -> PausedDecodeSession:
        return self._ordered_paused(vtc, now=now)[0]

    def _validate_swap(self, engine: Any, paused: PausedDecodeSession) -> None:
        if paused.swap_record is None:
            return
        tier = getattr(engine, "tiered_kv", None)
        if tier is None:
            raise RuntimeError("KV swap tier is unavailable")
        cache = getattr(engine, "prefix_cache", None)
        nvme = getattr(tier, "_nvme_tier", None)
        with tier._lock:
            if tier._swaps.get(paused.session_id) is not paused.swap_record:
                raise RuntimeError("paused decode KV swap record is missing")
            for h in paused.page_hashes:
                if cache is not None and cache.get_entry(h) is not None:
                    continue
                if tier.host_slot(h) is not None:
                    continue
                if nvme is not None and nvme.has_page(h):
                    continue
                raise RuntimeError("paused decode KV swap page is missing")

    def _restore_full_pages(self, engine: Any, paused: PausedDecodeSession) -> list[int]:
        self._validate_swap(engine, paused)
        if paused.swap_record is not None:
            record = engine.tiered_kv.swap_in_session(paused.session_id)
            return [record.phys_pages[h] for h in record.page_hashes]
        if not paused.page_hashes:
            return []
        cache = getattr(engine, "prefix_cache", None)
        if cache is None:
            raise RuntimeError(
                f"paused session {paused.session_id} has {len(paused.page_hashes)} full pages "
                "but the engine exposes no tiered_kv or prefix_cache to restore them from"
            )
        out: list[int] = []
        for h in paused.page_hashes:
            entry = cache.get_entry(h)
            phys = getattr(entry, "phys_page", None) if entry is not None else None
            if phys is None:
                raise RuntimeError(f"prefix cache lost page for resumed session {paused.session_id}")
            out.append(int(phys))
        return out

    def pop_and_resume_next(
        self,
        engine: Any,
        *,
        vtc: Any = None,
        now: Optional[float] = None,
        active_decode_count: int = 0,
        headroom_pages: Optional[int] = None,
    ) -> Optional[_ActiveDecode]:
        """Resume the highest-priority fitting paused session (starved >= 5s first, then lowest V, oldest first)."""
        self.prune_cancelled(engine)
        if not self._paused:
            return None
        pick = self._select_resumable_paused(
            engine,
            vtc=vtc,
            now=now,
            active_decode_count=active_decode_count,
            headroom_pages=headroom_pages,
        )
        if pick is None:
            pick = self._pick_resume(vtc, now=now)

        total = len(pick.committed_token_ids)
        page_size = _page_size_of(engine, self.page_size)
        full_pages = total // page_size

        sess = None
        borrowed_pages = 0
        used_materializer = False
        try:
            with getattr(engine, "_exec_lock", None) or nullcontext():
                sess = engine.open_session(pick.session_id)
                materialize = getattr(engine, "materialize_handoff_pages", None)
                if callable(materialize) and getattr(engine, "prefix_cache", None) is not None:
                    self._validate_swap(engine, pick)
                    if pick.page_hashes:
                        sess.page_table = list(
                            materialize(pick.page_hashes, pin_for_session=True)
                        )
                        sess.cached_page_hashes = list(pick.page_hashes)
                    used_materializer = True
                else:
                    restored = self._restore_full_pages(engine, pick)
                    sess.page_table = restored
                    borrowed_pages = len(restored)

                compat = getattr(engine, "_boundary_dspark_compatible", None)
                if callable(compat) and not compat(pick.boundary_snapshot, pick.tail_snapshot):
                    raise RuntimeError(
                        f"preempted snapshot for session {pick.session_id} is incompatible with active engine KV/DSpark layout"
                    )

                if pick.tail_snapshot is not None:
                    ensure = getattr(engine, "_ensure_pages", None)
                    if callable(ensure):
                        ensure(sess, total)
                    if len(sess.page_table) <= full_pages:
                        raise RuntimeError(
                            f"engine could not allocate the tail page for resumed session {pick.session_id}"
                        )
                    tail_phys = sess.page_table[full_pages]
                    restore = getattr(engine, "_restore_subpage_tail", None) or getattr(engine, "restore_subpage_tail", None)
                    if callable(restore):
                        restore(tail_phys, pick.tail_snapshot)

                if pick.boundary_snapshot is not None:
                    restore_b = getattr(engine, "_restore_slot_boundary", None) or getattr(engine, "restore_slot_boundary", None)
                    if callable(restore_b):
                        restore_b(sess.slot_id, pick.boundary_snapshot)

                sess.token_ids = list(pick.committed_token_ids)
                sess.dspark_pos = total
                sess.tenant_id = pick.tenant_id
                if not used_materializer:
                    sess.cached_page_hashes = list(pick.page_hashes)
        except Exception as exc:
            # Resume failure handling: transient I/O/scheduler errors keep the stream
            # paused so the caller can retry later; a broken swap record is fatal and
            # the stream is ended once with an error.
            stays_paused = isinstance(exc, KVPagePoolExhausted) or isinstance(
                exc, (OSError, TimeoutError, ConnectionError)
            )
            try:
                if sess is not None:
                    with getattr(engine, "_exec_lock", None) or nullcontext():
                        if not used_materializer:
                            # Full pages belong to the swap tier or prefix cache; only
                            # the new slot and any private tail belong to this attempt.
                            sess.page_table = sess.page_table[borrowed_pages:]
                            sess.cached_page_hashes = []
                        self._close_session(engine, pick.session_id)
            finally:
                if stays_paused:
                    self._stats["resume_retries"] += 1
                else:
                    if pick in self._paused:
                        self._paused.remove(pick)
                    self._discard_swap(engine, pick)
                    req = pick.req
                    finish = getattr(req, "finish_once", None)
                    if callable(finish):
                        finish({"error": "could not resume paused decode"})
                    else:
                        req.out_queue.put({"error": "could not resume paused decode"})
                        req.out_queue.put(None)
            raise

        act = pick.act
        act.session_id = sess.session_id
        act.preempt_count = pick.preempt_count
        act.active_since = time.monotonic() if now is None else float(now)

        if pick.swap_record is not None:
            self._discard_swap(engine, pick)
        elif used_materializer and pick.page_hashes:
            engine.prefix_cache.release_pages(pick.page_hashes)
        self._paused.remove(pick)
        self._stats["resumes_total"] += 1
        self._vtc_set_active(vtc, pick.vtc_key or pick.tenant_id, delta=+1)
        return act
