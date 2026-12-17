# cython: annotation_typing=False
"""Prefix binding, chunked prefill execution, vision chunk assembly, and coalesced prefill."""

from __future__ import annotations

import time
from typing import Any, Sequence

import jax.numpy as jnp
import numpy as np

from torad_tpu.cache.paging.allocation import KVPagePoolExhausted
from torad_tpu.cache.paging.chunks import PaddedPrefillBatch, build_padded_prefill_batch
from torad_tpu.cache.paging.transfer import H2D_RESTORE_BATCH_PAGES
from torad_tpu.cache.prefix.inspection import (
    plan_prefix_replay_and_snapshot_targets,
    should_capture_boundary_snapshot_v3,
)
from torad_tpu.cache.prefix.pages import compute_page_hashes, hash_page
from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.engine.compilation.shapes import PREFILL_LOGITS_MODE, coalesced_q_buckets
from torad_tpu.engine.prefill import (
    COALESCED_BATCH_SIZE,
    MultiSessionPaddedPrefillBatch,
    SessionPrefillSlicePlan,
    build_multi_session_padded_prefill_batch,
    plan_session_prefill_slice,
    select_coalesced_prefill_group,
)
from torad_tpu.engine.runtime_types import (
    BEGIN_PREFILL_ASYNC_WAIT_BUDGET_S,
    BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S,
    MIRRORED_FREE_PAGE_CUSHION,
    LiveSession,
    _EngineMixinBase,
    _serialize_engine_execution,
)
from torad_tpu.models.inkling2_small.config import HIDDEN_SIZE


class _PrefillRunnerMixin(_EngineMixinBase):
    """Extracted _PrefillRunnerMixin methods mixed into `LiveTPUv3Engine`."""

    def _match_and_bind_prefix_cache(
        self,
        sess: LiveSession,
        prompt_tokens: list[int],
        cand_hashes: Sequence[bytes] | None,
        *,
        already_waited: bool = False,
    ) -> None:
        """Bind resident prefix cache pages, boundary snapshot, and initial suffix pages onto `sess`."""
        try:
            if self.prefix_cache is not None:
                plan = plan_prefix_replay_and_snapshot_targets(
                    self.prefix_cache,
                    prompt_tokens,
                    page_size=BLOCKSPEC_PAGE_SIZE,
                    precomputed_hashes=cand_hashes,
                )
                sess.snapshot_target_pages = plan.snapshot_target_pages
                sess.precomputed_page_hashes = tuple(plan.page_hashes)

                if isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
                    if self._async_turn_parker is not None:
                        if (not already_waited) and self._async_turn_parker.pending_count > 0:
                            def _wait_park_bounded() -> bool:
                                assert self._async_turn_parker is not None
                                try:
                                    return bool(
                                        self._async_turn_parker.wait_if_matching(
                                            prompt_tokens,
                                            page_size=BLOCKSPEC_PAGE_SIZE,
                                            timeout=BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S,
                                        )
                                    )
                                except TypeError:
                                    try:
                                        return bool(
                                            self._async_turn_parker.wait_if_matching(
                                                prompt_tokens,
                                                page_size=BLOCKSPEC_PAGE_SIZE,
                                                timeout_s=BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S,
                                            )
                                        )
                                    except TypeError:
                                        return False
                                except TimeoutError:
                                    return False

                            if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                                with self._exec_lock_released():
                                    matched_park = _wait_park_bounded()
                            else:
                                matched_park = _wait_park_bounded()
                            if matched_park:
                                self.drain_async_reclaims()
                        else:
                            self.drain_async_reclaims()
                    pmatch = self.prefix_cache.match_prompt(
                        prompt_tokens, precomputed_hashes=plan.page_hashes
                    )
                    if pmatch.matched_tokens > 0 and pmatch.boundary_snapshot is not None:
                        if not self.boundary_dspark_compatible(
                            pmatch.boundary_snapshot, pmatch.tail_snapshot
                        ):
                            self.prefix_cache.release_pages(pmatch.page_hashes)
                        else:
                            sess.page_table = list(pmatch.phys_pages)
                            sess.cached_page_hashes = list(pmatch.page_hashes)
                            if self.tiered_kv is not None:
                                self.tiered_kv.touch_pages(sess.cached_page_hashes)
                            ttp = getattr(self, "think_time_predictor", None)
                            if ttp is not None and sess.cached_page_hashes:
                                ttp.record_next_turn_arrived_for_prefix(sess.cached_page_hashes)
                            self._ensure_initial_prefill_pages(
                                sess, len(prompt_tokens), start_pos=pmatch.matched_tokens
                            )
                            if pmatch.tail_snapshot is not None:
                                tail_page_idx = pmatch.matched_pages
                                self.restore_subpage_tail(sess.page_table[tail_page_idx], pmatch.tail_snapshot)
                            self.restore_slot_boundary(sess.slot_id, pmatch.boundary_snapshot)
                            sess.prefill_pos = pmatch.matched_tokens
                            sess.dspark_pos = pmatch.matched_tokens
                            sess.prefill_tokens = list(prompt_tokens)
                            sess.prefill_tokens_arr = np.asarray(prompt_tokens, dtype=np.int32)
                            return
                else:
                    if (
                        (not already_waited)
                        and self._async_snapshotter is not None
                        and plan.page_hashes
                        and self._async_snapshotter.pending_count > 0
                    ):
                        def _wait_snap_bounded() -> None:
                            assert self._async_snapshotter is not None
                            try:
                                self._async_snapshotter.wait_for_hashes(
                                    plan.page_hashes, timeout=BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S
                                )
                            except TimeoutError:
                                pass

                        if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                            with self._exec_lock_released():
                                _wait_snap_bounded()
                        else:
                            _wait_snap_bounded()
                    match = self.prefix_cache.match_prefix(prompt_tokens)
                    if match.matched_pages > 0 and match.snapshot is not None:
                        if not self.boundary_dspark_compatible(match.snapshot):
                            self.prefix_cache.release_pages(match.page_hashes)
                        else:
                            sess.page_table = list(match.phys_pages)
                            sess.cached_page_hashes = list(match.page_hashes)
                            if self.tiered_kv is not None:
                                self.tiered_kv.touch_pages(sess.cached_page_hashes)
                            ttp = getattr(self, "think_time_predictor", None)
                            if ttp is not None and sess.cached_page_hashes:
                                ttp.record_next_turn_arrived_for_prefix(sess.cached_page_hashes)
                            self.restore_slot_boundary(sess.slot_id, match.snapshot)
                            sess.prefill_pos = match.matched_tokens
                            sess.dspark_pos = match.matched_tokens
            sess.prefill_pos = int(sess.prefill_pos)
            sess.dspark_pos = int(sess.dspark_pos)
            self._ensure_initial_prefill_pages(sess, len(prompt_tokens), start_pos=sess.prefill_pos)
            sess.prefill_tokens = list(prompt_tokens)
            sess.prefill_tokens_arr = np.asarray(prompt_tokens, dtype=np.int32)
        finally:
            staged_pins_bind = getattr(sess, "staged_tier2_pins", None)
            if staged_pins_bind and self.prefix_cache is not None:
                self.prefix_cache.release_pages(staged_pins_bind)
                staged_pins_bind.clear()

    def begin_prefill(
        self,
        session_id: str,
        prompt_tokens: list[int],
        *,
        tenant_id: str = "default",
        precomputed_hashes: Sequence[bytes] | None = None,
        vision_spans: tuple[tuple[int, int, Any], ...] = (),
    ) -> LiveSession:
        """Open a session, reuse cached/parked/pinned/Host-offloaded prefixes + boundary snapshot, and allocate suffix pages."""
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if len(prompt_tokens) > self.max_context:
            raise ValueError(f"Prompt length {len(prompt_tokens)} exceeds max_context={self.max_context}")
        cand_hashes: list[bytes] = []
        if self.prefix_cache is not None:
            wait_deadline = time.monotonic() + BEGIN_PREFILL_ASYNC_WAIT_BUDGET_S
            num_full_p = len(prompt_tokens) // BLOCKSPEC_PAGE_SIZE
            if precomputed_hashes is not None and len(precomputed_hashes) >= num_full_p:
                cand_hashes = list(precomputed_hashes[:num_full_p])
            elif num_full_p > 0:
                cand_hashes = compute_page_hashes(prompt_tokens, page_size=BLOCKSPEC_PAGE_SIZE)
            if (
                self._async_snapshotter is not None
                and cand_hashes
                and self._async_snapshotter.pending_count > 0
            ):
                snap_rem = min(
                    BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S,
                    max(0.0, wait_deadline - time.monotonic()),
                )
                try:
                    self._async_snapshotter.wait_for_hashes(
                        cand_hashes, timeout=snap_rem
                    )
                except TimeoutError:
                    pass
            if (
                isinstance(self.prefix_cache, TurnAwarePrefixCacheV3)
                and self._async_turn_parker is not None
                and self._async_turn_parker.pending_count > 0
            ):
                park_rem = max(0.0, wait_deadline - time.monotonic())
                try:
                    self._async_turn_parker.wait_if_matching(
                        prompt_tokens,
                        page_size=BLOCKSPEC_PAGE_SIZE,
                        timeout=park_rem,
                    )
                except TypeError:
                    try:
                        self._async_turn_parker.wait_if_matching(
                            prompt_tokens,
                            page_size=BLOCKSPEC_PAGE_SIZE,
                            timeout_s=park_rem,
                        )
                    except (TypeError, TimeoutError):
                        pass
                except TimeoutError:
                    pass
            wt_pre = getattr(self, "_write_through_worker", None)
            if (
                self.tiered_kv is not None
                and wt_pre is not None
                and cand_hashes
                and wt_pre.pending_count > 0
            ):
                wt_rem = min(0.005, max(0.0, wait_deadline - time.monotonic()))
                if wt_rem > 0.0:
                    try:
                        wt_pre.wait_for_hashes(cand_hashes, timeout_s=wt_rem)
                    except TimeoutError:
                        pass
        with self._hold_exec_lock("begin_prefill"):
            sess = self.open_session(session_id)
            eff_tenant = (tenant_id or "default").strip() or "default"
            sess.tenant_id = eff_tenant
            sess.prompt_token_count = len(prompt_tokens)
            sess.grammar_observed_count = len(prompt_tokens)
            sess.vision_spans = tuple(vision_spans)
            kv_router = getattr(self, "kv_precision_router", None)
            if kv_router is not None:
                try:
                    kv_router.select_precision(
                        prompt_tokens=len(prompt_tokens),
                        page_size=BLOCKSPEC_PAGE_SIZE,
                        free_hbm_ratio=len(self._free_pages) / max(1, self.global_kv_pages),
                    )
                except Exception:
                    pass
            try:
                if self.prefix_cache is not None and self.tiered_kv is not None:
                    eff_hashes = cand_hashes or precomputed_hashes
                    t2_hashes, missing_t2 = self._find_deepest_tier2_restore_hashes(
                        prompt_tokens, precomputed_hashes=eff_hashes, allow_wait=False
                    )
                    if t2_hashes and missing_t2 > 0:
                        # Always pace large Tier-2 restores (`>16` pages) in 16-page slices across
                        # prefill steps—even when `len(self.sessions) == 1`—so `begin_prefill` never
                        # holds `_exec_lock` for 1.6s+ and stalls requests arriving 1ms later!
                        if missing_t2 > H2D_RESTORE_BATCH_PAGES:
                            _, done_t2 = self._restore_host_pages_bounded(
                                t2_hashes,
                                max_restore_pages=H2D_RESTORE_BATCH_PAGES,
                                staged_pins=sess.staged_tier2_pins,
                            )
                            if not done_t2:
                                sess.pending_tier2_hashes = t2_hashes
                                sess.precomputed_page_hashes = tuple(cand_hashes)
                                sess.prefill_tokens = list(prompt_tokens)
                                sess.prefill_tokens_arr = np.asarray(prompt_tokens, dtype=np.int32)
                                sess.prefill_pos = len(t2_hashes) * BLOCKSPEC_PAGE_SIZE
                                sess.dspark_pos = sess.prefill_pos
                                return sess
                        else:
                            self._restore_host_pages_bounded(t2_hashes, max_restore_pages=None)
                self._match_and_bind_prefix_cache(
                    sess,
                    prompt_tokens,
                    (cand_hashes or precomputed_hashes),
                    already_waited=True,
                )
            except Exception:
                self.close_session(session_id, commit_turn=False)
                raise
            return sess

    def _is_prefill_shape_warm(
        self, batch: int, q_len: int, pb: int, *, has_vision: bool = False
    ) -> bool:
        has_commit = (
            getattr(self, "dspark_weights", None) is not None
            and getattr(self, "dkv", None) is not None
            and getattr(self, "_dspark_commit_fn", None) is not None
        )
        pf_key: tuple[Any, ...] = (q_len > 1, batch, q_len, pb, PREFILL_LOGITS_MODE, True)
        if has_vision:
            pf_key = pf_key + ("vision",)
        pf_compiled = getattr(self, "_prefill_compiled", ())
        commit_compiled = getattr(self, "_prefill_commit_compiled", ())
        return (
            pf_key in pf_compiled
            and (not has_commit or (batch, q_len) in commit_compiled)
        )

    @staticmethod
    def _assemble_chunk_vision_embd(
        vision_spans: Sequence[tuple[int, int, Any]],
        c_start: int,
        c_end: int,
        padded_chunk: int,
    ) -> np.ndarray | None:
        if not vision_spans:
            return None
        overlapping = [sp for sp in vision_spans if int(sp[0]) < c_end and int(sp[1]) > c_start]
        if not overlapping:
            return None
        first_arr = np.asarray(overlapping[0][2])
        feat_dim = int(first_arr.shape[-1]) if first_arr.ndim >= 2 else HIDDEN_SIZE
        vis_chunk = np.zeros((1, padded_chunk, feat_dim), dtype=jnp.bfloat16)
        for s_beg_raw, s_end_raw, emb_raw in overlapping:
            s_beg = int(s_beg_raw)
            s_end = int(s_end_raw)
            ov_beg = max(c_start, s_beg)
            ov_end = min(c_end, s_end)
            if ov_end <= ov_beg:
                continue
            emb_arr = np.asarray(emb_raw)
            vis_chunk[0, ov_beg - c_start : ov_end - c_start] = emb_arr[
                ov_beg - s_beg : ov_end - s_beg
            ].astype(jnp.bfloat16)
        return vis_chunk

    def _restore_prefill_prefix(self, sess: LiveSession, max_pages: int | None) -> bool:
        """Rebind the prompt only once all in-flight Tier-2 pages are ready."""
        if not sess.pending_tier2_hashes:
            return True
        _, complete = self._restore_host_pages_bounded(
            sess.pending_tier2_hashes, max_restore_pages=max_pages, staged_pins=sess.staged_tier2_pins,
        )
        if not complete:
            return False
        planned = sess.prefill_pos
        sess.prefill_pos = sess.dspark_pos = 0
        try:
            self._match_and_bind_prefix_cache(
                sess, list(sess.prefill_tokens), sess.precomputed_page_hashes or None,
            )
        except KVPagePoolExhausted:
            # Prefix matching acquires pins before reserving the suffix. Return
            # this attempt's ownership, not the cached pages themselves.
            if self.prefix_cache is not None and sess.cached_page_hashes:
                self.prefix_cache.release_pages(sess.cached_page_hashes)
            self._free_pages.extend(sess.page_table[len(sess.cached_page_hashes):])
            sess.page_table.clear()
            sess.cached_page_hashes.clear()
            sess.prefill_pos = sess.dspark_pos = planned
            raise
        sess.pending_tier2_hashes = ()
        return True

    def _next_prefill_slice(
        self, sess: LiveSession, temperature: float = 0.0, top_p: float = 0.95,
        max_chunk_tokens: int | None = None,
    ) -> SessionPrefillSlicePlan:
        if sess.prefill_pos >= len(sess.prefill_tokens):
            raise RuntimeError(f"Session {sess.session_id!r} has no remaining prefill tokens")
        eff_max_chunk = max_chunk_tokens
        # While background warmup is still compiling larger secondary solo buckets (e.g. Q=8192),
        # cap `eff_max_chunk` to the widest already-warm B=1 bucket so live prefill never compiles
        # under `_exec_lock`!
        if getattr(self, "_prefill_compiled", ()) or getattr(self, "_prefill_commit_compiled", ()):
            vspans = getattr(sess, "vision_spans", ())
            warm_qs = [
                q
                for q in self.PREFILL_CHUNKS
                if self._is_prefill_shape_warm(
                    1,
                    q,
                    self._choose_page_bucket(
                        [sess],
                        override_pages=(sess.prefill_pos + q + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE,
                    ),
                    has_vision=bool(
                        vspans and any(int(sp[0]) < sess.prefill_pos + q and int(sp[1]) > sess.prefill_pos for sp in vspans)
                    ),
                )
            ]
            if warm_qs:
                widest_warm_q = max(warm_qs)
                eff_max_chunk = (
                    widest_warm_q if eff_max_chunk is None else min(int(eff_max_chunk), widest_warm_q)
                )
        return plan_session_prefill_slice(
            sess.session_id, sess.slot_id, sess.prefill_pos, len(sess.prefill_tokens),
            snapshot_target_pages=sess.snapshot_target_pages,
            align_to_page_boundary=self.prefix_cache is not None,
            buckets=self.PREFILL_CHUNKS, page_size=BLOCKSPEC_PAGE_SIZE,
            max_chunk_tokens=eff_max_chunk, temperature=temperature, top_p=top_p,
        )

    @staticmethod
    def _prefill_tokens_source(sess: LiveSession) -> Sequence[int] | np.ndarray:
        ptoks_arr = getattr(sess, "prefill_tokens_arr", None)
        if ptoks_arr is not None and int(ptoks_arr.shape[0]) == len(sess.prefill_tokens):
            return ptoks_arr
        return sess.prefill_tokens

    @_serialize_engine_execution
    def prefill_one_chunk(
        self,
        session_id: str,
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_chunk_tokens: int | None = None,
    ) -> tuple[int, int | None]:
        """Run ONE padded prefill chunk (`16..2048` tokens; tails complete in 1 pass!).

        Returns `(chunk_tokens, first_generated_token_or_None)`. When `first_token` is not `None`,
        prefill is complete and `sess.token_ids` holds the full prompt.
        """
        sess = self.sessions[session_id]
        if not self._restore_prefill_prefix(sess, H2D_RESTORE_BATCH_PAGES):
            return 1, None
        sl = self._next_prefill_slice(sess, temperature, top_p, max_chunk_tokens)
        pos, n_valid, padded_chunk = sl.pos, sl.n_valid, sl.padded_chunk
        self.ensure_pages(sess, pos + n_valid)
        processed_pages = (pos + n_valid + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        pb = self._choose_page_bucket([sess], override_pages=processed_pages)
        bt = self._build_bt_array([sess], pb, limit_pages=processed_pages)
        vspans_sess = getattr(sess, "vision_spans", ())
        has_vis_chunk = bool(
            vspans_sess and any(int(sp[0]) < pos + n_valid and int(sp[1]) > pos for sp in vspans_sess)
        )
        # While secondary background warmup is still compiling smaller buckets (e.g. Q=1024/512/256),
        # require BOTH `_prefill_compiled` (matching `has_vision`) AND `_prefill_commit_compiled`
        # (when DSpark is active), otherwise pad up to the smallest fully warmed bucket >= n_valid!
        if (
            (getattr(self, "_prefill_compiled", ()) or getattr(self, "_prefill_commit_compiled", ()))
            and not self._is_prefill_shape_warm(1, padded_chunk, pb, has_vision=has_vis_chunk)
        ):
            padded_chunk = min(
                (
                    q
                    for q in self.PREFILL_CHUNKS
                    if q >= n_valid and self._is_prefill_shape_warm(1, q, pb, has_vision=has_vis_chunk)
                ),
                default=padded_chunk,
            )
        batch = build_padded_prefill_batch(
            self._prefill_tokens_source(sess),
            pos,
            n_valid,
            padded_chunk,
            sess.page_table,
            page_size=BLOCKSPEC_PAGE_SIZE,
        )
        vis_chunk = self._assemble_chunk_vision_embd(
            vspans_sess,
            pos,
            pos + n_valid,
            padded_chunk,
        )

        return self._execute_prefill(
            (sl,), batch, slot_ids=np.asarray([sess.slot_id], dtype=np.int32),
            valid_batch=np.asarray([True], dtype=np.bool_), block_tables=bt, vision_embd=vis_chunk,
        )[0]

    def _execute_prefill(
        self,
        slices: Sequence[SessionPrefillSlicePlan],
        batch: PaddedPrefillBatch | MultiSessionPaddedPrefillBatch,
        *,
        slot_ids: np.ndarray,
        valid_batch: np.ndarray,
        block_tables: np.ndarray,
        vision_embd: Any = None,
    ) -> list[tuple[int, int | None]]:
        """Validate the entire pass before publishing any row's progress or snapshots."""
        # Release (or flush on sub-window interleave slices) any prior chunk's deferred `taps`
        # (302 MiB/chip at Q=4096) before dispatching `_run_forward_raw` so PJRT reuses the buffer.
        k_ctx_swa_pre = getattr(self.dkv, "k_ctx_swa", None)
        swa_ctx_pre = int(k_ctx_swa_pre.shape[3]) if k_ctx_swa_pre is not None else 0
        for sl_pre in slices:
            sess_pre = self.sessions.get(sl_pre.session_id)
            if sess_pre is not None and sess_pre.deferred_dspark_local is not None:
                if sl_pre.n_valid >= swa_ctx_pre:
                    sess_pre.deferred_dspark_local = None
                else:
                    flush_ds = getattr(self, "_flush_deferred_dspark_local_for_slot", None)
                    if callable(flush_ds):
                        flush_ds(sess_pre.slot_id)
                    else:
                        sess_pre.deferred_dspark_local = None

        greedy, tv, ti, taps, rep_commit_bundle = self._run_forward_raw(
            is_prefill=batch.tok_ids.shape[1] > 1,
            tok_ids=batch.tok_ids,
            q_positions=batch.q_positions,
            slot_ids=slot_ids,
            valid_batch=valid_batch,
            block_tables=block_tables,
            seq_lens=batch.seq_lens,
            write_phys=batch.write_phys,
            write_offs=batch.write_offs,
            logits_mode=PREFILL_LOGITS_MODE,
            valid_tok_mask=batch.valid_tok_mask,
            n_valid_tokens=batch.n_valid_arr,
            vision_embd=vision_embd,
        )
        # Intermediate chunks need no readback. Check all final rows before committing taps.
        completes = any(sl.completes_prompt for sl in slices)
        if completes:
            greedy_np, tv_np = np.asarray(greedy), np.asarray(tv)
            for row, sl in enumerate(slices):
                if sl.completes_prompt:
                    self._check_live_prefill_logits(
                        tv_np[row, -1], int(greedy_np[row, -1]), session_id=sl.session_id,
                        source="prefill" if len(slices) == 1 else "prefill_batched",
                    )

        commit_draft = (
            self.dkv is not None and self._dspark_commit_fn is not None and self._dspark_arrs is not None
        )
        if commit_draft:
            valid_commit_mask = valid_batch[:, None] & batch.valid_tok_mask
            can_skip_dspark_local = False
            if len(slices) == 1 and not completes:
                sl0 = slices[0]
                sess0 = self.sessions[sl0.session_id]
                end_pos0 = sl0.pos + sl0.n_valid
                rem_after0 = len(sess0.prefill_tokens) - end_pos0
                k_ctx_swa = getattr(self.dkv, "k_ctx_swa", None)
                if k_ctx_swa is not None:
                    swa_ctx = int(k_ctx_swa.shape[3])
                    want_snap0 = (
                        self.prefix_cache is not None
                        and (end_pos0 % BLOCKSPEC_PAGE_SIZE == 0)
                        and should_capture_boundary_snapshot_v3(
                            end_pos0,
                            sess0.snapshot_target_pages,
                            page_size=BLOCKSPEC_PAGE_SIZE,
                        )
                    )
                    can_skip_dspark_local = (not want_snap0) and (rem_after0 >= swa_ctx)
            rep_meta_4 = rep_commit_bundle[0] if isinstance(rep_commit_bundle, tuple) else None
            rep_vm = rep_commit_bundle[1] if isinstance(rep_commit_bundle, tuple) else None
            self._commit_prefill_taps(
                taps,
                batch.q_positions,
                slot_ids,
                valid_commit_mask,
                batch.write_phys,
                batch.write_offs,
                commit_global=True,
                commit_local=(not can_skip_dspark_local),
                replicated_meta=rep_meta_4,
                replicated_valid_mask=rep_vm,
            )
            if can_skip_dspark_local:
                self.sessions[slices[0].session_id].deferred_dspark_local = (
                    taps,
                    np.asarray(batch.q_positions, dtype=np.int32),
                    np.asarray(valid_commit_mask, dtype=np.bool_),
                    np.asarray(batch.write_phys, dtype=np.int32),
                    np.asarray(batch.write_offs, dtype=np.int32),
                )
            else:
                for sl_c in slices:
                    self.sessions[sl_c.session_id].deferred_dspark_local = None
        if completes:
            ti_np = np.asarray(ti)

        defer_wt = len(self._free_pages) > MIRRORED_FREE_PAGE_CUSHION
        results = []
        for row, sl in enumerate(slices):
            sess = self.sessions[sl.session_id]
            sess.prefill_pos = sl.pos + sl.n_valid
            if commit_draft:
                sess.dspark_pos = sess.prefill_pos
            self.total_prefill_tokens += sl.n_valid
            # Page hashing must still see the original prompt before ownership passes to decode.
            self._register_completed_prefill_pages(sess, sess.prefill_pos, defer_write_through=defer_wt)
            first = None
            if sl.completes_prompt:
                sess.token_ids, sess.prefill_tokens = sess.prefill_tokens, []
                sess.prefill_tokens_arr = None
                first = self._sample_from_topk(
                    tv_np[row, -1], ti_np[row, -1], int(greedy_np[row, -1]),
                    temperature=sl.temperature, top_p=sl.top_p,
                )
            results.append((sl.n_valid, first))
        return results

    def _flush_deferred_write_through(
        self, sess: LiveSession, *, max_pages: int | None = None
    ) -> int:
        pending_wt = getattr(sess, "deferred_wt_pages", None)
        if not pending_wt:
            return 0
        wt = getattr(self, "_write_through_worker", None)
        if (
            wt is None
            or self.tiered_kv is None
            or self.prefix_cache is None
            or getattr(self, "_extract_gkv_page_fn", None) is None
        ):
            pending_wt.clear()
            return 0
        n_drain = len(pending_wt) if max_pages is None else min(len(pending_wt), max(0, int(max_pages)))
        if n_drain <= 0:
            return 0
        batch_items = pending_wt[:n_drain]
        del pending_wt[:n_drain]
        submitted = 0
        for page_hash, phys_to_mirror, end_pos in batch_items:
            ent_cur = self.prefix_cache.get_entry(page_hash)
            if ent_cur is None or int(ent_cur.phys_page) != int(phys_to_mirror):
                continue
            wt.submit_page(
                page_hash,
                lambda _p=int(phys_to_mirror): self._extract_tier_page_dev(_p),
                snapshot=ent_cur.snapshot,
                boundary_tokens=end_pos,
            )
            submitted += 1
        return submitted

    def _register_completed_prefill_pages(
        self, sess: LiveSession, pos: int, *, defer_write_through: bool = False
    ) -> None:
        if self.prefix_cache is None or (pos % BLOCKSPEC_PAGE_SIZE != 0):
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
                end_pos,
                sess.snapshot_target_pages,
                page_size=BLOCKSPEC_PAGE_SIZE,
            )
            old_phys = sess.page_table[cur_p_idx]
            pending = None
            if want_snap and self._async_snapshotter is not None:
                pending = self._async_snapshotter.submit_boundary_snapshot(
                    page_hash,
                    self.slots,
                    self.dkv,
                    sess.slot_id,
                    end_pos,
                    parent_hash=parent_hash,
                    phys_page=old_phys,
                    timeout_s=0.005,
                )
                canon_phys = pending.canonical_phys_page
                deduped = pending.deduped
            else:
                snap = (
                    self.capture_slot_boundary(sess.slot_id, boundary_tokens=end_pos)
                    if want_snap
                    else None
                )
                canon_phys, deduped = self.prefix_cache.insert_or_pin_page(
                    parent_hash, page_hash, old_phys, snapshot=snap
                )
            if deduped and canon_phys is not None and canon_phys != old_phys:
                self._free_pages.append(old_phys)
                sess.page_table[cur_p_idx] = canon_phys
            if want_snap and (pending is None or not getattr(pending, "dropped", False)):
                sess.last_snapshot_committed_page = cur_p_idx + 1
            sess.cached_page_hashes.append(page_hash)
            wt = getattr(self, "_write_through_worker", None)
            if (
                wt is not None
                and self.tiered_kv is not None
                and getattr(self, "_extract_gkv_page_fn", None) is not None
            ):
                phys_to_mirror = int(sess.page_table[cur_p_idx])
                ent_cur = self.prefix_cache.get_entry(page_hash)
                ent_snap = ent_cur.snapshot if ent_cur is not None else None
                if self.tiered_kv.refresh_resident_page(
                    page_hash, snapshot=ent_snap, boundary_tokens=end_pos
                ):
                    continue
                if defer_write_through:
                    sess.deferred_wt_pages.append((page_hash, phys_to_mirror, end_pos))
                else:
                    wt.submit_page(
                        page_hash,
                        lambda _p=phys_to_mirror: self._extract_tier_page_dev(_p),
                        snapshot=ent_snap,
                        boundary_tokens=end_pos,
                    )

    def can_coalesce_prefill_sessions(self, session_ids: Sequence[str]) -> bool:
        """Return True iff `session_ids` can execute as ONE warm `B=4` text coalesced prefill pass."""
        if len(session_ids) < 2 or self.max_slots < COALESCED_BATCH_SIZE:
            return False
        eff_q_buckets = coalesced_q_buckets(self.max_context)
        if not eff_q_buckets:
            return False
        max_short_q = min(max(eff_q_buckets), self.max_context)
        slices = []
        active_sess = []
        for sid in session_ids:
            sess = self.sessions.get(sid)
            if (
                sess is None
                or bool(getattr(sess, "pending_tier2_hashes", ()))
                or not sess.prefill_tokens
                or sess.prefill_pos >= len(sess.prefill_tokens)
            ):
                return False
            sl = self._next_prefill_slice(sess)
            if sl.n_valid > max_short_q:
                return False
            vspans = getattr(sess, "vision_spans", ())
            c_s, c_e = sl.pos, sl.pos + sl.n_valid
            if any(int(sp[0]) < c_e and int(sp[1]) > c_s for sp in vspans) or any(
                int(t) < 0 for t in sess.prefill_tokens[c_s:c_e]
            ):
                return False
            slices.append(sl)
            active_sess.append(sess)
        if len(slices) > COALESCED_BATCH_SIZE:
            return False
        if getattr(self, "_prefill_compiled", ()) or getattr(self, "_prefill_commit_compiled", ()):
            max_pages_needed = max(
                (sl.pos + sl.n_valid + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                for sl in slices
            )
            pb = self._choose_page_bucket(active_sess, override_pages=max_pages_needed)
            max_n_valid = max(sl.n_valid for sl in slices)
            cand_q = min((q for q in eff_q_buckets if q >= max_n_valid), default=max(eff_q_buckets))
            if not self._is_prefill_shape_warm(COALESCED_BATCH_SIZE, cand_q, pb, has_vision=False):
                return False
        return True

    @_serialize_engine_execution
    def prefill_batched_chunks(
        self,
        session_ids: Sequence[str],
        *,
        temperatures: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
        top_p: float = 0.95,
        max_total_tokens: int | None = None,
        max_fallback_forwards: int | None = None,
    ) -> list[tuple[int, int | None]]:
        """Coalesce multiple waiting session prefills into shared-weight `(B=4, Q in {256, 512})` passes.

        Prioritizes short interactive suffixes (`<= 512` tokens, e.g. multi-session tool-call returns
        after hitting `TurnAwarePrefixCacheV3`), executing up to 4 sessions in ONE TPU forward pass,
        and steps any larger multi-page prompts cleanly via `prefill_one_chunk`.
        """
        n_req = len(session_ids)
        if n_req == 0:
            return []
        max_solo_q = max(self.PREFILL_CHUNKS)
        eff_max_total = max_solo_q if max_total_tokens is None else int(max_total_tokens)
        temps = list(temperatures) if temperatures is not None else [0.0] * n_req
        tps = list(top_ps) if top_ps is not None else [top_p] * n_req
        if n_req == 1 or self.max_slots < COALESCED_BATCH_SIZE:
            return [
                self.prefill_one_chunk(sid, temperature=t, top_p=tp)
                for sid, t, tp in zip(session_ids, temps, tps)
            ]

        plans = []
        idx_by_sid: dict[str, int] = {}
        for idx, (sid, t, tp) in enumerate(zip(session_ids, temps, tps)):
            sess = self.sessions[sid]
            self._restore_prefill_prefix(sess, max_pages=None)
            idx_by_sid[sid] = idx
            plans.append(self._next_prefill_slice(sess, t, tp))

        eff_q_buckets = coalesced_q_buckets(self.max_context)
        max_short_q = min(max(eff_q_buckets), self.max_context)
        text_only_plans = []
        vis_plans = []
        for sl in plans:
            s_obj = self.sessions[sl.session_id]
            vspans = getattr(s_obj, "vision_spans", ())
            c_s, c_e = sl.pos, sl.pos + sl.n_valid
            has_vis_slice = any(int(sp[0]) < c_e and int(sp[1]) > c_s for sp in vspans) or any(
                int(t) < 0 for t in s_obj.prefill_tokens[c_s:c_e]
            )
            if has_vis_slice:
                vis_plans.append(sl)
            else:
                text_only_plans.append(sl)
        short_group, rest_group = select_coalesced_prefill_group(
            text_only_plans,
            max_group_size=COALESCED_BATCH_SIZE,
            max_chunk_tokens=max_short_q,
        )
        rest_group = list(vis_plans) + list(rest_group)
        results: list[tuple[int, int | None] | None] = [None] * n_req

        can_run_coalesced = False
        if len(short_group) >= 2:
            active_sess = [self.sessions[sl.session_id] for sl in short_group]
            max_pages_needed = max(
                (sl.pos + sl.n_valid + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                for sl in short_group
            )
            pb = self._choose_page_bucket(active_sess, override_pages=max_pages_needed)
            max_n_valid = max(sl.n_valid for sl in short_group)
            cand_q = min((q for q in eff_q_buckets if q >= max_n_valid), default=max(eff_q_buckets))
            can_run_coalesced = not (
                (getattr(self, "_prefill_compiled", ()) or getattr(self, "_prefill_commit_compiled", ()))
                and not self._is_prefill_shape_warm(COALESCED_BATCH_SIZE, cand_q, pb)
            )

        if len(short_group) >= 2 and can_run_coalesced:
            for sl, s in zip(short_group, active_sess):
                self.ensure_pages(s, sl.pos + sl.n_valid)
            mbatch = build_multi_session_padded_prefill_batch(
                short_group,
                {s.session_id: self._prefill_tokens_source(s) for s in active_sess},
                {s.session_id: s.page_table for s in active_sess},
                page_bucket=pb,
                b_pad=COALESCED_BATCH_SIZE,
                q_buckets=eff_q_buckets,
                page_size=BLOCKSPEC_PAGE_SIZE,
            )
            committed = self._execute_prefill(
                short_group, mbatch, slot_ids=mbatch.slot_ids,
                valid_batch=mbatch.valid_batch, block_tables=mbatch.block_tables,
            )
            for sl, result in zip(short_group, committed):
                results[idx_by_sid[sl.session_id]] = result
            spent_tokens = sum(sl.n_valid for sl in short_group)
        else:
            rest_group = list(short_group) + list(rest_group)
            spent_tokens = 0

        fallback_dispatched = 0
        for sl in rest_group:
            if max_fallback_forwards is not None and fallback_dispatched >= int(max_fallback_forwards):
                results[idx_by_sid[sl.session_id]] = (0, None)
                continue
            if spent_tokens > 0 and spent_tokens >= eff_max_total:
                # Never stall decode with degenerate 16-token full-weight passes once token budget is spent.
                results[idx_by_sid[sl.session_id]] = (0, None)
                continue
            rem_budget = max(16, eff_max_total - spent_tokens)
            cn, ftok = self.prefill_one_chunk(
                sl.session_id,
                temperature=sl.temperature,
                top_p=sl.top_p,
                max_chunk_tokens=rem_budget if spent_tokens > 0 else min(eff_max_total, max_solo_q),
            )
            fallback_dispatched += 1
            spent_tokens += cn
            results[idx_by_sid[sl.session_id]] = (cn, ftok)

        return [r if r is not None else (0, None) for r in results]

    def prefill(
        self,
        session_id: str,
        prompt_tokens: list[int],
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> int:
        """Prefill `prompt_tokens` via padded buckets `(16..2048)` and return first generated token."""
        self.begin_prefill(session_id, prompt_tokens)
        while True:
            _, first_tok = self.prefill_one_chunk(session_id, temperature=temperature, top_p=top_p)
            if first_tok is not None:
                sess_done = self.sessions.get(session_id)
                if sess_done is not None:
                    self._flush_deferred_write_through(sess_done)
                return first_tok
