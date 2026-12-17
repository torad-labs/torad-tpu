# cython: annotation_typing=False
"""Session open/close, system-prompt pinning, KV page allocation/reclaim, and parking."""

from __future__ import annotations

import sys
import time
from typing import Any, Sequence

import jax
import jax.numpy as jnp

from torad_tpu.cache.offload import write_through
from torad_tpu.cache.paging.allocation import (
    KVPagePoolExhausted,
    compute_rolling_prefill_reserved_pages,
    grow_page_table,
    required_pages,
)
from torad_tpu.cache.prefix.entries import SubPageTailSnapshot
from torad_tpu.cache.prefix.pages import BoundarySnapshot, compute_page_hashes
from torad_tpu.cache.prefix.snapshots import decompress_boundary_snapshot
from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.engine.interface import SessionSlotUnavailable
from torad_tpu.engine.runtime_types import LiveSession, _EngineMixinBase, _serialize_engine_execution
from torad_tpu.engine.sessions import parking


class _SessionLifecycleMixin(_EngineMixinBase):
    """Extracted _SessionLifecycleMixin methods mixed into `LiveTPUv3Engine`."""

    @_serialize_engine_execution
    def pin_system_prompt_tokens(self, token_ids: list[int], *, name: str = "system") -> bytes:
        """Prefill a shared system prompt once (or O(1)-pin on cache hit) and pin its full pages + sub-page tail."""
        if not token_ids:
            raise ValueError("token_ids must be non-empty")
        if not isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
            raise RuntimeError("System prompt pinning requires TurnAwarePrefixCacheV3")
        tokens = [int(t) for t in token_ids]
        total = len(tokens)
        full_pages = total // BLOCKSPEC_PAGE_SIZE
        tail_len = total % BLOCKSPEC_PAGE_SIZE
        hashes = self.prefix_cache.compute_page_hashes(tokens) if full_pages > 0 else []

        snapper = getattr(self, "_async_snapshotter", None)
        if snapper is not None and hashes and snapper.pending_count > 0:
            with self._exec_lock_released():
                snapper.wait_for_hashes(hashes, timeout=0.25)
        parker = getattr(self, "_async_turn_parker", None)
        if parker is not None and parker.pending_count > 0:
            with self._exec_lock_released():
                try:
                    parker.wait_if_matching(
                        tokens + [0], page_size=BLOCKSPEC_PAGE_SIZE, timeout_s=0.25
                    )
                except TypeError:
                    parker.wait_if_matching(
                        tokens + [0], page_size=BLOCKSPEC_PAGE_SIZE
                    )

        # Fast O(1) cache-hit path: if all full_pages + boundary/tail snapshot already exist in
        # `prefix_cache`, pin directly with ZERO TPU forward passes (`< 1 ms` lock hold)!
        pmatch = self.prefix_cache.match_prompt(tokens + [0], precomputed_hashes=hashes)
        fast_hit_ok = (
            pmatch.matched_tokens == total
            and pmatch.boundary_snapshot is not None
            and len(pmatch.page_hashes) == full_pages
            and (
                tail_len == 0
                or (pmatch.tail_snapshot is not None and pmatch.tail_snapshot.tail_len == tail_len)
            )
            and self.boundary_dspark_compatible(pmatch.boundary_snapshot, pmatch.tail_snapshot)
        )
        if fast_hit_ok:
            try:
                assert pmatch.boundary_snapshot is not None
                if full_pages and tail_len == 0:
                    self.prefix_cache.set_snapshot(hashes[-1], pmatch.boundary_snapshot)
                pin_key = self.prefix_cache.pin_prefix(
                    tokens,
                    tail_snapshot=(pmatch.tail_snapshot if tail_len != 0 else None),
                    name=name,
                )
                tier_fast = getattr(self, "tiered_kv", None)
                if tier_fast is not None:
                    wt = getattr(self, "_write_through_worker", None)
                    ext_ok = getattr(self, "_extract_gkv_page_fn", None) is not None
                    for p_idx, (h, phys) in enumerate(zip(hashes, pmatch.phys_pages)):
                        snap_p = (
                            pmatch.boundary_snapshot
                            if (p_idx == full_pages - 1 and tail_len == 0)
                            else None
                        )
                        bt_p = (p_idx + 1) * BLOCKSPEC_PAGE_SIZE
                        if tier_fast.refresh_resident_page(
                            h, snapshot=snap_p, boundary_tokens=bt_p, pinned=True
                        ):
                            try:
                                tier_fast.mirror_page_async(h)
                            except Exception:
                                pass
                        elif wt is not None and ext_ok:
                            wt.submit_page(
                                h,
                                lambda _p=int(phys): self._extract_tier_page_dev(_p),
                                snapshot=snap_p,
                                boundary_tokens=bt_p,
                                pinned=True,
                            )
                        else:
                            self.mirror_page_to_host_tier(
                                h,
                                int(phys),
                                snapshot=snap_p,
                                boundary_tokens=bt_p,
                                pinned=True,
                                allow_extract=ext_ok,
                            )
                return pin_key
            finally:
                if pmatch.page_hashes:
                    self.prefix_cache.release_pages(pmatch.page_hashes)
        if pmatch.page_hashes:
            self.prefix_cache.release_pages(pmatch.page_hashes)

        pin_sid = f"__pin_{name}__"
        try:
            self.prefill(pin_sid, list(tokens), temperature=0.0)
            sess = self.sessions[pin_sid]
            snapper_slow = getattr(self, "_async_snapshotter", None)
            if snapper_slow is not None and snapper_slow.pending_count > 0:
                snapper_slow.flush()
            end_snap = self.capture_slot_boundary(sess.slot_id, boundary_tokens=total)
            tail_snap: SubPageTailSnapshot | None = None
            if tail_len != 0:
                tail_snap = self.capture_subpage_tail(sess.page_table[full_pages], tokens, end_snap)
            # Ensure all full pages exist in prefix_cache before pinning
            for p_idx in range(len(sess.cached_page_hashes), full_pages):
                parent_h = hashes[p_idx - 1] if p_idx > 0 else None
                snap_p = end_snap if (p_idx == full_pages - 1 and tail_snap is None) else None
                canon, deduped = self.prefix_cache.insert_or_pin_page(
                    parent_h, hashes[p_idx], sess.page_table[p_idx], snapshot=snap_p
                )
                if deduped and canon != sess.page_table[p_idx]:
                    self._free_pages.append(sess.page_table[p_idx])
                    sess.page_table[p_idx] = canon
                sess.cached_page_hashes.append(hashes[p_idx])
            if full_pages and tail_snap is None:
                self.prefix_cache.set_snapshot(hashes[-1], end_snap)
            pin_key = self.prefix_cache.pin_prefix(tokens, tail_snapshot=tail_snap, name=name)
            tier_slow = getattr(self, "tiered_kv", None)
            if tier_slow is not None:
                for p_idx, h in enumerate(hashes):
                    self.mirror_page_to_host_tier(
                        h,
                        sess.page_table[p_idx],
                        snapshot=end_snap if (p_idx == full_pages - 1 and tail_snap is None) else None,
                        boundary_tokens=(p_idx + 1) * BLOCKSPEC_PAGE_SIZE,
                        pinned=True,
                    )
                    try:
                        tier_slow.mirror_page_async(h)
                    except Exception:
                        pass
            return pin_key
        finally:
            self.close_session(pin_sid, commit_turn=False)

    @_serialize_engine_execution
    def open_session(self, session_id: str) -> LiveSession:
        is_probe = session_id == self._numerical_canary_probe_sid
        if session_id in self.sessions:
            self.close_session(session_id)
        if not is_probe:
            self.drain_async_reclaims()
            if not self._free_slots and self._async_turn_parker is not None and self._async_turn_parker.pending_count > 0:
                if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                    with self._exec_lock_released():
                        self._async_turn_parker.flush(timeout=0.25)
                else:
                    self._async_turn_parker.flush(timeout=0.25)
                self.drain_async_reclaims()
        if not self._free_slots:
            raise SessionSlotUnavailable(f"All {self.max_slots} session slots are occupied")
        slot_id = self._free_slots[-1]
        self.slots = self._reset_slot_fn(self.slots, jnp.int32(slot_id))
        if self._reset_gkv_near_slot_fn is not None:
            self.gkv = self._reset_gkv_near_slot_fn(self.gkv, jnp.int32(slot_id))
        if not is_probe and self.dkv is not None and self._reset_dkv_slot_fn is not None:
            self.dkv = self._reset_dkv_slot_fn(self.dkv, jnp.int32(slot_id))
        self._free_slots.pop()
        sess = LiveSession(session_id=session_id, slot_id=slot_id)
        self.sessions[session_id] = sess
        if not is_probe and len(self.sessions) > self.peak_resident:
            self.peak_resident = len(self.sessions)
        return sess

    def _turn_committer(self) -> parking.TurnCommitter:
        assert self.prefix_cache is not None
        mirrors = None
        if self.tiered_kv is not None:
            mirrors = write_through.TurnMirrors(
                self.tiered_kv, getattr(self, "_write_through_worker", None), self._store_host_mirror,
            )
        return parking.TurnCommitter(self.prefix_cache, self._async_snapshotter, mirrors)

    def _evict_prefix_pages_with_tier2_mirror(
        self,
        num_needed: int,
        *,
        mirror_budget_ref: list[int] | None = None,
        max_last_access: float | None = None,
        allow_mirrored_pinned_fallback: bool = False,
    ) -> list[int]:
        """Evict HBM prefix pages, O(1)-demoting mirrored pages and backing up unmirrored pages."""
        if self.prefix_cache is None or num_needed <= 0:
            return []
        flush_wt = getattr(self, "_flush_deferred_write_through", None)
        if callable(flush_wt):
            for s in tuple(getattr(self, "sessions", {}).values()):
                if getattr(s, "deferred_wt_pages", None):
                    flush_wt(s)
        tier = self.tiered_kv
        cache = self.prefix_cache
        can_extract = getattr(self, "_extract_gkv_page_fn", None) is not None
        if tier is None or (not can_extract and not allow_mirrored_pinned_fallback):
            return [] if max_last_access is not None else cache.evict_pages(num_needed)

        evicted = cache.evict_pages_with_meta(num_needed, max_last_access=max_last_access)
        # Detachment transfers every physical ID to the allocator before optional tier work.
        freed = [phys for _, phys, *_ in evicted]
        if allow_mirrored_pinned_fallback and max_last_access is None and len(freed) < num_needed:
            pins = cache.demote_pinned_pages_with_meta(num_needed - len(freed), tier.can_back_eviction)
            freed.extend(phys for _, phys, *_ in pins)
            write_through.release_resident(tier, pins, pinned=True)
        if evicted and can_extract:
            budget = mirror_budget_ref if mirror_budget_ref is not None else [self._cache_environment.mirror_pages_per_evict]
            write_through.mirror_evictions(
                tier, getattr(self, "_write_through_worker", None), evicted, budget,
                self._extract_tier_page_dev, self._store_host_mirror,
            )
        return freed

    def _mirror_closed_pages(
        self, sess: LiveSession, hashes: Sequence[bytes], *, end_snapshot: BoundarySnapshot | None = None,
    ) -> None:
        """Extract under the execution lock while the device buffers are still ours."""
        if self.tiered_kv is None or self.prefix_cache is None or not hashes:
            return
        try:
            worker = getattr(self, "_write_through_worker", None)
            if worker is not None and self._cache_environment.mirror_pages_per_close == 0:
                if getattr(self, "_extract_gkv_page_fn", None) is not None:
                    write_through.enqueue_turn(
                        worker, self.prefix_cache, hashes, sess.page_table, len(sess.token_ids),
                        self._extract_tier_page_dev, end_snapshot,
                    )
                return
            if self._async_snapshotter is not None and self._async_snapshotter.pending_count > 0:
                if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                    with self._exec_lock_released():
                        self._async_snapshotter.wait_for_hashes(hashes, timeout_s=0.015)
                else:
                    self._async_snapshotter.wait_for_hashes(hashes, timeout_s=0.015)
            allow_extract = self._cache_environment.mirror_pages_per_close > 0
            for idx, h in enumerate(hashes):
                ent = self.prefix_cache.get_entry(h)
                if ent is None or ent.phys_page != sess.page_table[idx]:
                    continue
                boundary_tokens = (idx + 1) * BLOCKSPEC_PAGE_SIZE
                snapshot = ent.snapshot
                if end_snapshot is not None and end_snapshot.boundary_tokens == boundary_tokens:
                    snapshot = end_snapshot
                try:
                    self.mirror_page_to_host_tier(
                        h, ent.phys_page, snapshot=snapshot, boundary_tokens=boundary_tokens,
                        allow_extract=allow_extract,
                    )
                except Exception as exc:
                    print(f"[kv mirror] post-close page mirror failed: {exc}", file=sys.stderr)
        except Exception as exc:
            print(f"[kv mirror] post-close mirror failed: {exc}", file=sys.stderr)

    @_serialize_engine_execution
    def close_session(
        self,
        session_id: str,
        *,
        commit_turn: bool = True,
        finish_reason: str | None = None,
        assistant_tool_names: Sequence[str] = (),
    ) -> None:
        is_probe = session_id == self._numerical_canary_probe_sid
        if not is_probe:
            self.drain_async_reclaims()
        sess = self.sessions.pop(session_id, None)
        if sess is None:
            return

        caller_pins_released = False
        handed_off = False
        n_cached = len(sess.cached_page_hashes)
        try:
            if is_probe:
                return
            ds_guard = getattr(self, "dspark_speedup_guard", None)
            if ds_guard is not None:
                ds_guard.drop_session(session_id)
            quest_cal = getattr(self, "quest_budget_calibrator", None)
            if quest_cal is not None:
                quest_cal.close_session(session_id)
            darb = getattr(self, "draft_arbitrator", None)
            if darb is not None:
                darb.clear_session(session_id)
            if not commit_turn or not sess.token_ids or bool(getattr(sess, "pending_tier2_hashes", ())):
                sess.deferred_dspark_local = None
                flush_wt_abort = getattr(self, "_flush_deferred_write_through", None)
                if callable(flush_wt_abort) and getattr(sess, "deferred_wt_pages", None):
                    flush_wt_abort(sess)
                return
            if getattr(sess, "deferred_dspark_local", None) is not None:
                flush_ds = getattr(self, "_flush_deferred_dspark_local_for_slot", None)
                if callable(flush_ds):
                    flush_ds(sess.slot_id)
                else:
                    sess.deferred_dspark_local = None
            if getattr(sess, "deferred_wt_pages", None):
                sess.deferred_wt_pages.clear()
            full_pages_close = len(sess.token_ids) // BLOCKSPEC_PAGE_SIZE
            if self.prefix_cache is not None and full_pages_close > 0:
                if len(sess.cached_page_hashes) >= full_pages_close:
                    turn_hashes: Sequence[bytes] = sess.cached_page_hashes[:full_pages_close]
                elif len(sess.precomputed_page_hashes) >= full_pages_close:
                    turn_hashes = sess.precomputed_page_hashes[:full_pages_close]
                else:
                    turn_hashes = self.prefix_cache.compute_page_hashes(sess.token_ids)
            else:
                turn_hashes = ()
            predictor = getattr(self, "think_time_predictor", None)
            if predictor is not None:
                eff_finish, think_deadline = predictor.observe_session_close(
                    sess, getattr(self, "tokenizer", None), page_hashes=turn_hashes,
                    finish_reason=finish_reason, assistant_tool_names=assistant_tool_names,
                )
            else:
                eff_finish, think_deadline = finish_reason or "stop", 0.0
            if not self.enable_turn_parking or not isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
                if self.prefix_cache is not None and turn_hashes and hasattr(
                    self.prefix_cache, "set_turn_think_window"
                ):
                    self.prefix_cache.set_turn_think_window(
                        turn_hashes, deadline=think_deadline, finish_reason=eff_finish
                    )
                self._mirror_closed_pages(sess, turn_hashes)
                return

            try:
                total = len(sess.token_ids)
                full_pages = total // BLOCKSPEC_PAGE_SIZE
                if self._async_turn_parker is not None:
                    dev_boundary = self._snap_extract_fn(self.slots, self.dkv, jnp.int32(sess.slot_id))
                    tail_phys = sess.page_table[full_pages] if total % BLOCKSPEC_PAGE_SIZE else None
                    tail_dev = (
                        self._extract_tier_page_dev(tail_phys)
                        if tail_phys is not None else None
                    )
                    use_async_wt = (
                        getattr(self, "_write_through_worker", None) is not None
                        and self._cache_environment.mirror_pages_per_close == 0
                    )
                    host_mirrors: tuple[tuple[int, Any], ...] = (
                        () if use_async_wt else write_through.capture_turn(
                            self.tiered_kv, self.prefix_cache, turn_hashes, sess.page_table,
                            self._cache_environment.mirror_pages_per_close, self._extract_tier_page_dev,
                        )
                    )
                    park_job = parking.PendingTurnParkJob(
                        session_id=session_id, slot_id=sess.slot_id,
                        token_ids=list(sess.token_ids), page_table=list(sess.page_table),
                        cached_page_hashes=list(sess.cached_page_hashes),
                        device_boundary_tuple=dev_boundary,
                        device_tail_tuple=tail_dev,
                        tail_phys_page=tail_phys, submitted_at=time.monotonic(),
                        host_mirror_pages=host_mirrors, page_hashes=tuple(turn_hashes),
                        finish_reason=eff_finish, tool_think_deadline=think_deadline,
                    )
                    self._async_turn_parker.submit(park_job)
                    handed_off = True
                    if use_async_wt:
                        self._mirror_closed_pages(sess, turn_hashes)
                    return

                if self._async_snapshotter is not None:
                    with self._exec_lock_released():
                        self._async_snapshotter.wait_for_hashes(sess.cached_page_hashes, timeout=0.015)
                end_snap = self.capture_slot_boundary(sess.slot_id, boundary_tokens=total)
                tail_snap = (
                    self.capture_subpage_tail(sess.page_table[full_pages], sess.token_ids, end_snap)
                    if total % BLOCKSPEC_PAGE_SIZE else None
                )
                released, _ = parking.commit_turn(
                    self.prefix_cache, sess.token_ids, sess.page_table, sess.cached_page_hashes,
                    turn_hashes, end_snap, tail_snap, eff_finish, think_deadline,
                )
                caller_pins_released = True
                self._free_pages.extend(released)
                self._mirror_closed_pages(sess, turn_hashes, end_snapshot=end_snap)
            except Exception as exc:
                print(f"[turn parking] close failed for {session_id}: {exc}", file=sys.stderr)
        finally:
            if not handed_off:
                try:
                    if not caller_pins_released:
                        if n_cached and self.prefix_cache is not None and not is_probe:
                            self.prefix_cache.release_pages(sess.cached_page_hashes)
                        self._free_pages.extend(sess.page_table[n_cached:])
                    staged_pins_close = getattr(sess, "staged_tier2_pins", None)
                    if staged_pins_close and self.prefix_cache is not None and not is_probe:
                        self.prefix_cache.release_pages(staged_pins_close)
                        staged_pins_close.clear()
                        sess.pending_tier2_hashes = ()
                    if not is_probe and isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
                        self._free_pages.extend(self.prefix_cache.drain_reclaimed_pages())
                finally:
                    self._free_slots.append(sess.slot_id)
            if not is_probe:
                self._replenish_mirrored_free_pages()

    def reserved_prefill_pages(self, *, exclude_session_id: str | None = None) -> int:
        """Count unallocated KV pages committed to admitted in-progress prefills (rolling window when Tier-2 active)."""
        return compute_rolling_prefill_reserved_pages(
            self.sessions,
            page_size=BLOCKSPEC_PAGE_SIZE,
            exclude_session_id=exclude_session_id,
            use_rolling_window=(getattr(self, "tiered_kv", None) is not None),
        )

    def _count_demotable_pinned_pages(self) -> int:
        if self.prefix_cache is None or self.tiered_kv is None:
            return 0
        cnt_fn = getattr(self.prefix_cache, "count_demotable_pinned_pages", None)
        if not callable(cnt_fn):
            return 0
        tier = self.tiered_kv
        return int(cnt_fn(tier.can_back_eviction))

    def _reclaim_for_growth(
        self, target: int, *, reserved: int, mirror_budget_ref: list[int] | None,
    ) -> None:
        """Drain pending transfers before asking the prefix cache to reclaim its own victims."""
        self.drain_async_reclaims()
        parker = self._async_turn_parker
        cache = self.prefix_cache
        if len(self._free_pages) >= target:
            return
        if parker is not None and parker.pending_count and (
            not reserved or cache is None or len(self._free_pages) + cache.evictable_page_count < target
        ):
            parker.flush()
            self.drain_async_reclaims()
        deficit = target - len(self._free_pages)
        if deficit <= 0 or cache is None:
            return
        if reserved:
            over = deficit - cache.evictable_page_count
            if over > 0 and over > self._count_demotable_pinned_pages():
                return
        budget = mirror_budget_ref if mirror_budget_ref is not None else [self._cache_environment.mirror_pages_per_evict]
        pages = self._evict_prefix_pages_with_tier2_mirror(
            deficit, mirror_budget_ref=budget, allow_mirrored_pinned_fallback=self.tiered_kv is not None,
        )
        self._free_pages.extend(pages)

    def _reset_quest_page(self, page: int) -> None:
        self.gkv = self._reset_quest_page_fn(self.gkv, jnp.int32(page))

    def ensure_pages(
        self,
        sess: LiveSession,
        total_tokens: int,
        *,
        mirror_budget_ref: list[int] | None = None,
        respect_prefill_reservations: bool = False,
    ) -> None:
        need = required_pages(total_tokens, self.max_context, self.max_pages_per_seq, BLOCKSPEC_PAGE_SIZE)
        extra = need - len(sess.page_table)
        if extra <= 0:
            return
        reserved = (
            self.reserved_prefill_pages(exclude_session_id=sess.session_id) if respect_prefill_reservations else 0
        )
        if len(self._free_pages) < extra + reserved:
            self._reclaim_for_growth(extra + reserved, reserved=reserved, mirror_budget_ref=mirror_budget_ref)
        grow_page_table(
            sess.session_id, sess.page_table, self._free_pages, extra=extra, reserved=reserved,
            reset_page=self._reset_quest_page if self._reset_quest_page_fn is not None else None,
        )

    def _ensure_initial_prefill_pages(
        self, sess: LiveSession, total_tokens: int, *, start_pos: int = 0
    ) -> None:
        """Validate total prompt capacity up front, allocating incrementally if eviction is needed."""
        need = required_pages(total_tokens, self.max_context, self.max_pages_per_seq, BLOCKSPEC_PAGE_SIZE)
        extra = max(0, need - len(sess.page_table))
        if extra <= len(self._free_pages):
            self.ensure_pages(sess, total_tokens)
            return
        # Drain async reclaims before validating upper-bound pool capacity.
        self.drain_async_reclaims()
        if extra <= len(self._free_pages):
            self.ensure_pages(sess, total_tokens)
            return
        # Preserve idle fail-fast when the full prompt cannot possibly fit even after evictions.
        if need > self.global_kv_pages:
            raise RuntimeError("Global KV page pool exhausted!")
        has_parker = self._async_turn_parker is not None and self._async_turn_parker.pending_count > 0
        has_parked = (
            isinstance(self.prefix_cache, TurnAwarePrefixCacheV3)
            and self.prefix_cache.parked_turn_count() > 0
        )
        evictable = (
            int(getattr(self.prefix_cache, "evictable_page_count", 0))
            if self.prefix_cache is not None
            else 0
        )
        demotable_pinned = self._count_demotable_pinned_pages()
        if not has_parker and not has_parked and extra > (len(self._free_pages) + evictable + demotable_pinned):
            raise KVPagePoolExhausted([sess.session_id], "Out of global KV pages (Global KV page pool exhausted!)")
        # Allocate only the initial chunk's pages (1-2 pages) so eviction + Tier-2 mirroring runs
        # incrementally per prefill chunk (~15-25 ms) instead of freezing decode for seconds!
        initial_tokens = min(total_tokens, max(start_pos + 1, start_pos + 2 * BLOCKSPEC_PAGE_SIZE))
        self.ensure_pages(sess, initial_tokens)

    @_serialize_engine_execution
    def park_incomplete_prefill_to_host(self, session_id: str) -> int:
        """Capture aligned `BoundarySnapshot`, mirror completed prefill pages to Tier-2, close session, and free HBM."""
        sess = self.sessions.get(session_id)
        if sess is None:
            return 0
        pending_t2 = getattr(sess, "pending_tier2_hashes", ())
        if pending_t2:
            restorable_pos = len(pending_t2) * BLOCKSPEC_PAGE_SIZE
            self.close_session(session_id, commit_turn=False)
            return restorable_pos
        if getattr(sess, "deferred_dspark_local", None) is not None:
            flush_ds = getattr(self, "_flush_deferred_dspark_local_for_slot", None)
            if callable(flush_ds):
                flush_ds(sess.slot_id)
            else:
                sess.deferred_dspark_local = None
        flush_wt = getattr(self, "_flush_deferred_write_through", None)
        if callable(flush_wt) and getattr(sess, "deferred_wt_pages", None):
            flush_wt(sess)
        snapper_pf = getattr(self, "_async_snapshotter", None)
        if snapper_pf is not None and snapper_pf.pending_count > 0:
            with self._exec_lock_released():
                snapper_pf.flush()
            sess = self.sessions.get(session_id)
            if sess is None:
                return 0

        raw_pos = int(sess.prefill_pos)
        aligned_pages = raw_pos // BLOCKSPEC_PAGE_SIZE
        aligned_pos = aligned_pages * BLOCKSPEC_PAGE_SIZE
        if aligned_pages <= 0 or len(sess.page_table) < aligned_pages:
            self.close_session(session_id, commit_turn=False)
            return 0

        tokens_src = sess.prefill_tokens if sess.prefill_tokens else sess.token_ids
        if len(sess.precomputed_page_hashes) >= aligned_pages:
            hashes = list(sess.precomputed_page_hashes[:aligned_pages])
        else:
            hashes = compute_page_hashes(tokens_src[:aligned_pos], page_size=BLOCKSPEC_PAGE_SIZE)

        aligned_snap: BoundarySnapshot | None = None
        if self.prefix_cache is not None and hashes:
            last_ent = self.prefix_cache.get_entry(hashes[-1])
            if last_ent is not None and last_ent.snapshot is not None:
                aligned_snap = (
                    last_ent.snapshot
                    if isinstance(last_ent.snapshot, BoundarySnapshot)
                    else decompress_boundary_snapshot(last_ent.snapshot)
                )
        if aligned_snap is None and raw_pos == aligned_pos:
            aligned_snap = self.capture_slot_boundary(sess.slot_id, boundary_tokens=aligned_pos)

        if self.prefix_cache is not None:
            for p_idx in range(len(sess.cached_page_hashes), aligned_pages):
                parent_h = hashes[p_idx - 1] if p_idx > 0 else None
                snap_p = aligned_snap if p_idx == aligned_pages - 1 else None
                old_phys = sess.page_table[p_idx]
                canon, deduped = self.prefix_cache.insert_or_pin_page(
                    parent_h, hashes[p_idx], old_phys, snapshot=snap_p
                )
                if deduped and canon != old_phys:
                    self._free_pages.append(old_phys)
                    sess.page_table[p_idx] = canon
                sess.cached_page_hashes.append(hashes[p_idx])
            if aligned_snap is not None and hashes:
                self.prefix_cache.set_snapshot(hashes[-1], aligned_snap)

        tier = self.tiered_kv
        if tier is not None and hashes:
            wt = getattr(self, "_write_through_worker", None)
            if wt is not None and wt.pending_count > 0:
                with self._exec_lock_released():
                    wt.wait_for_hashes(hashes, timeout_s=0.25)
                sess = self.sessions.get(session_id)
                if sess is None:
                    return aligned_pos
            ext_ok = getattr(self, "_extract_gkv_page_fn", None) is not None
            unmirrored: list[tuple[bytes, int, BoundarySnapshot | None, int]] = []
            for p_idx, h in enumerate(hashes):
                snap_p = aligned_snap if p_idx == aligned_pages - 1 else None
                bt_p = (p_idx + 1) * BLOCKSPEC_PAGE_SIZE
                ent_cur = self.prefix_cache.get_entry(h) if self.prefix_cache is not None else None
                if snap_p is None and ent_cur is not None and ent_cur.snapshot is not None:
                    snap_p = ent_cur.snapshot
                if tier.refresh_resident_page(h, snapshot=snap_p, boundary_tokens=bt_p):
                    try:
                        tier.mirror_page_async(h)
                    except Exception:
                        pass
                    continue
                if ext_ok and p_idx < len(sess.page_table):
                    phys_p = int(ent_cur.phys_page) if ent_cur is not None else int(sess.page_table[p_idx])
                    unmirrored.append((h, phys_p, snap_p, bt_p))
            if unmirrored:
                slice_sz = 16
                for s_start in range(0, len(unmirrored), slice_sz):
                    chunk = unmirrored[s_start : s_start + slice_sz]
                    dev_pages = [self._extract_tier_page_dev(phys_p) for _h, phys_p, _s, _bt in chunk]
                    host_pages = jax.device_get(dev_pages)
                    del dev_pages
                    for (h, _phys_p, snap_p, bt_p), host_page in zip(chunk, host_pages):
                        self._store_host_mirror(h, host_page, snapshot=snap_p, boundary_tokens=bt_p)

        self.close_session(session_id, commit_turn=False)
        if tier is not None and hashes:
            self._replenish_mirrored_free_pages(
                target_free=len(hashes),
                candidate_hashes=list(reversed(hashes)),
            )
        return aligned_pos
