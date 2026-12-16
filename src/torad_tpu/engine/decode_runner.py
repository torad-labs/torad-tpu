# cython: annotation_typing=False
"""Plain & DSpark decode dispatch, warm bucket resolution, PLD/grammar drafting, and commits."""

from __future__ import annotations

import time
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from torad_tpu.cache.paging.adaptive import LayerQuestSchedule
from torad_tpu.cache.paging.allocation import KVPagePoolExhausted
from torad_tpu.cache.paging.fragmentation import measure_page_table_contiguity
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.engine.compilation.shapes import (
    DECODE_BATCH_BUCKETS,
    decode_batch_bucket,
    decode_batch_buckets,
    decode_sampling_mode,
    uses_shared_prefix_program,
)
from torad_tpu.engine.decode_batch import pack_decode_batch
from torad_tpu.engine.interface import SessionView
from torad_tpu.engine.pipeline import PipelineBatchSignature
from torad_tpu.engine.runtime_types import (
    _AnchorTokenView,
    _EngineMixinBase,
    _compiled_result,
    _serialize_engine_execution,
)
from torad_tpu.engine.speculation.grammar import ToolJumpForwardDrafterV3
from torad_tpu.engine.speculation.lookup import PLDProposal, PromptLookupIndexV3
from torad_tpu.engine.speculation.tree import PLDPackedMetaCodecV3


class _DecodeRunnerMixin(_EngineMixinBase):
    """Extracted _DecodeRunnerMixin methods mixed into `LiveTPUv3Engine`."""

    def _uses_folded_plain_dspark(self) -> bool:
        """True when plain-decode fallback folds into the fused verify program via `anchor_only=True` (K6)."""
        return (
            getattr(self, "dspark_weights", None) is not None
            and getattr(self, "dkv", None) is not None
            and getattr(self, "_dspark_arrs", None) is not None
            and int(getattr(self, "draft_depth", 0) or 0) > 0
        )

    def _anchor_only_flag(self, anchor_only: bool) -> jax.Array:
        """Cached replicated scalar bool `anchor_only` device array (zero per-step H2D)."""
        attr = "_anchor_only_true_arr" if anchor_only else "_anchor_only_false_arr"
        arr = getattr(self, attr, None)
        if arr is None:
            val = np.bool_(bool(anchor_only))
            sharding = getattr(self, "_sharding_rep", None)
            arr = jax.device_put(val, sharding) if sharding is not None else jnp.asarray(val, dtype=jnp.bool_)
            setattr(self, attr, arr)
        return arr

    def _is_decode_key_warm(
        self,
        b_pad: int,
        pb: int,
        stochastic_mode: str,
        *,
        plain: bool,
    ) -> bool:
        use_plain_prog = bool(plain) and not self._uses_folded_plain_dspark()
        cache = (
            getattr(self, "_plain_decode_compiled", None)
            if use_plain_prog
            else getattr(self, "_fused_dspark_compiled", None)
        )
        if not cache:
            return True
        has_dspark = (
            getattr(self, "dspark_weights", None) is not None
            and getattr(self, "dkv", None) is not None
            and getattr(self, "_dspark_arrs", None) is not None
        )
        return self._decode_key(
            b_pad, pb, stochastic_mode, plain=use_plain_prog, has_dspark=has_dspark,
        ) in cache

    def resolve_warm_decode_bucket(
        self,
        active_sess: Sequence[SessionView],
        stochastic_mode: str,
        *,
        plain: bool,
    ) -> int:
        """Select nominal `b_pad`, or the smallest already-warm bucket `b_warm >= n_act` while secondary warmup runs."""
        n_act = max(1, len(active_sess))
        buckets = getattr(self, "BATCH_BUCKETS", DECODE_BATCH_BUCKETS)
        b_nom = decode_batch_bucket(n_act, buckets)
        use_plain_prog = bool(plain) and not self._uses_folded_plain_dspark()
        cache = (
            getattr(self, "_plain_decode_compiled", None)
            if use_plain_prog
            else getattr(self, "_fused_dspark_compiled", None)
        )
        if not cache:
            return b_nom

        def _is_warm(b: int) -> bool:
            step_q = 1 if plain else self.verify_q_for_batch(b)
            max_p = max(
                (
                    max(
                        len(s.page_table),
                        (len(s.token_ids) + step_q + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE,
                    )
                    for s in active_sess
                ),
                default=1,
            )
            pb_b = self._choose_page_bucket(active_sess, override_pages=max_p)
            return self._is_decode_key_warm(b, pb_b, stochastic_mode, plain=plain)

        if _is_warm(b_nom):
            return b_nom
        nom_shared = uses_shared_prefix_program(b_nom)
        max_s = max(n_act, int(getattr(self, "max_slots", b_nom) or b_nom))
        cand_buckets = decode_batch_buckets(max_s, buckets)
        return min(
            (
                b
                for b in cand_buckets
                if b >= n_act
                and uses_shared_prefix_program(b) == nom_shared
                and _is_warm(b)
            ),
            default=b_nom,
        )

    def _prepare_decode_batch(
        self,
        session_ids: list[str],
        tokens: list[int],
        *,
        plain: bool,
        temperatures: list[float] | None,
        top_ps: list[float] | None,
        top_p: float,
        preallocate_lookahead: bool,
        ignore_eos: Sequence[bool] | None,
        budgeted_bucket: int | None = None,
    ) -> tuple[PipelineBatchSignature, jax.Array]:
        """Reserve live pages under the execution lock before packing the first step."""
        rows = [self.sessions[sid] for sid in session_ids]
        temps = temperatures if temperatures is not None else [0.0] * len(rows)
        ps = top_ps if top_ps is not None else [top_p] * len(rows)
        mode = decode_sampling_mode(temps, ps)
        # A smaller bucket published during warmup may require a deeper verify step.
        # Keep the program selected for these exact rows until submission.
        batch = budgeted_bucket if budgeted_bucket is not None else self.resolve_warm_decode_bucket(rows, mode, plain=plain)
        fused = not plain or self._uses_folded_plain_dspark()
        program_width = self.verify_q_for_batch(batch) if fused else 1
        step_width = 1 if plain else program_width

        # No earlier row can spend a later row's mandatory page on a future step.
        starved = []
        for row in rows:
            try:
                self.ensure_pages(row, len(row.token_ids) + step_width, respect_prefill_reservations=True)
            except KVPagePoolExhausted:
                starved.append(row.session_id)
        if starved:
            raise KVPagePoolExhausted(starved)
        flush_wt = getattr(self, "_flush_deferred_write_through", None)
        if callable(flush_wt):
            wt_budget = max(1, 4 // max(1, len(rows)))
            for row in rows:
                if getattr(row, "deferred_wt_pages", None):
                    flush_wt(row, max_pages=wt_budget)
        if preallocate_lookahead:
            reserved = self.reserved_prefill_pages()
            current = self._choose_page_bucket(rows)
            warm = self._is_decode_key_warm(batch, current, mode, plain=plain)
            for row in rows:
                if len(self._free_pages) <= reserved:
                    break
                target = len(row.token_ids) + 2 * step_width
                need = (target + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
                if target > self.max_context or need > self.max_pages_per_seq or need <= len(row.page_table):
                    continue
                if warm:
                    wider = self._choose_page_bucket(rows, override_pages=need)
                    if wider > current and not self._is_decode_key_warm(batch, wider, mode, plain=plain):
                        continue
                try:
                    self.ensure_pages(row, target, respect_prefill_reservations=True)
                except KVPagePoolExhausted:
                    break

        signature, meta = pack_decode_batch(
            rows, tokens, temperatures=temps, top_ps=ps, ignore_eos=ignore_eos,
            batch=batch, pages=self._choose_page_bucket(rows), stochastic_mode=mode,
            step_width=step_width, program_width=program_width if fused else None,
            use_adaptive=not plain and self.uses_adaptive_verify(),
            min_survival=self.adaptive_min_survival if fused else 0.0, rng=self._rng,
        )
        return signature, jax.device_put(meta, self._sharding_rep)

    def _dispatch_plain_meta(
        self,
        b_pad: int,
        pb: int,
        stochastic_mode: str,
        meta_j: jax.Array,
    ) -> tuple[Any, jax.Array]:
        """Dispatch one compiled Plain decode step asynchronously on TPU without blocking."""
        if self._uses_folded_plain_dspark():
            emitted8, _, next_meta = self._dispatch_dspark_meta(
                b_pad, pb, stochastic_mode, meta_j, anchor_only=True,
            )
            return _AnchorTokenView(emitted8), next_meta
        has_dspark = (
            self.dspark_weights is not None
            and self.dkv is not None
            and self._dspark_arrs is not None
        )
        args = (*self._w_common, self.gkv, self.slots)
        if has_dspark:
            args += (self._dspark_arrs, self.dkv)
        args += (meta_j,)
        program, _ = self._decode_program(
            plain=True, batch=b_pad, pages=pb, mode=stochastic_mode, has_dspark=has_dspark, args=args,
        )
        result = _compiled_result(program)(*args)
        if has_dspark:
            self.gkv, self.slots, self.dkv, next_tokens, next_meta = result
        else:
            self.gkv, self.slots, next_tokens, next_meta = result
        return next_tokens, next_meta

    @_serialize_engine_execution
    def submit_plain_step(
        self,
        session_ids: list[str],
        input_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        preallocate_lookahead: bool = True,
        ignore_eos: Sequence[bool] | None = None,
    ) -> tuple[PipelineBatchSignature, Any, jax.Array]:
        """Pack metadata and dispatch a Plain decode step asynchronously (returns device futures)."""
        sig, meta = self._prepare_decode_batch(
            session_ids, input_tokens, plain=True, temperatures=temperatures, top_ps=top_ps,
            top_p=top_p, preallocate_lookahead=preallocate_lookahead, ignore_eos=ignore_eos,
        )
        tokens, next_meta = self._dispatch_plain_meta(sig.b_pad, sig.pb, sig.stochastic_mode, meta)
        return sig, tokens, next_meta

    @_serialize_engine_execution
    def submit_plain_step_from_meta(
        self,
        sig: PipelineBatchSignature,
        meta_dev: jax.Array,
    ) -> tuple[Any, jax.Array]:
        """Dispatch a chained Plain decode step directly from on-device `next_meta` (zero H2D!)."""
        return self._dispatch_plain_meta(sig.b_pad, sig.pb, sig.stochastic_mode, meta_dev)

    def configure_session_tools(
        self,
        session_id: str,
        tools: Sequence[dict[str, Any]] | None,
        *,
        tokenizer: Any = None,
    ) -> ToolJumpForwardDrafterV3 | None:
        """Attach a compiled `ToolJumpForwardDrafterV3` to `session_id` for deterministic tool-JSON drafting."""
        s = self.sessions.get(session_id)
        tok = tokenizer if tokenizer is not None else getattr(self, "tokenizer", None)
        if s is None or tok is None or not tools:
            if s is not None:
                s.tool_grammar_drafter = None
                s.last_grammar_valid_len = 0
            return None
        drafter = ToolJumpForwardDrafterV3(
            tok,
            tools,
            draft_k=max(1, self.draft_depth),
        )
        s.tool_grammar_drafter = drafter
        s.last_grammar_valid_len = 0
        s.grammar_observed_count = max(s.grammar_observed_count, len(s.token_ids))
        return drafter

    def quest_schedule_for_batch(
        self,
        session_ids: Sequence[str],
        *,
        p95_itl_ms: float = 0.0,
        is_critical_turn: bool = False,
    ) -> LayerQuestSchedule:
        """Recommend per-Global-layer Quest page budgets for the active decode batch."""
        max_seq_len = max(
            (len(self.sessions[sid].token_ids) for sid in session_ids if sid in self.sessions),
            default=0,
        )
        hbm_free_ratio = len(self._free_pages) / max(1, self.global_kv_pages)
        return self.adaptive_quest_ctrl.recommend_schedule(
            max_seq_len=max_seq_len,
            active_batch_size=max(1, len(session_ids)),
            p95_itl_ms=p95_itl_ms,
            hbm_free_ratio=hbm_free_ratio,
            is_critical_turn=is_critical_turn,
        )

    def propose_pld_batch(
        self,
        session_ids: Sequence[str],
        anchor_tokens: Sequence[int],
    ) -> list[PLDProposal]:
        """Build/query per-session O(1)-incremental Prompt-Lookup n-gram indices for `session_ids`."""
        dk = max(1, self.draft_depth)
        proposals: list[PLDProposal] = []
        for sid, anc in zip(session_ids, anchor_tokens):
            s = self.sessions.get(sid)
            if s is None:
                proposals.append(PLDProposal((0,) * dk, 0, 0))
                continue
            if s.tool_grammar_drafter is not None:
                unseen = s.token_ids[s.grammar_observed_count :] + [int(anc)]
                if unseen:
                    s.tool_grammar_drafter.observe_accepted_tokens(unseen)
                    s.grammar_observed_count = len(s.token_ids) + 1
                g_prop = s.tool_grammar_drafter.propose_jump_forward(dk)
                if g_prop.valid_len > 0:
                    s.last_grammar_valid_len = int(g_prop.valid_len)
                    s.last_pld_valid_len = 0
                    self.grammar_proposals_total += 1
                    self.grammar_tokens_proposed += int(g_prop.valid_len)
                    proposals.append(g_prop)
                    continue
                s.last_grammar_valid_len = 0
            if s.pld_index is None:
                idx = PromptLookupIndexV3()
                if s.token_ids:
                    src_toks = (
                        s.token_ids[-32768:]
                        if (self.dspark_weights is not None and len(s.token_ids) > 32768)
                        else s.token_ids
                    )
                    idx.build(src_toks)
                s.pld_index = idx
            tail = (s.token_ids[-24:] if len(s.token_ids) >= 24 else list(s.token_ids)) + [int(anc)]
            min_ord = self._pld_arbiter.effective_min_order(sid)
            if not self.repo_span_corpus.has_tenants:
                l_prop = s.pld_index.propose_continuation(tail, draft_k=dk)
                if l_prop.matched_order >= min_ord and l_prop.valid_len > 0:
                    prop, src = l_prop, "local_pld"
                else:
                    prop, src = PLDProposal((0,) * dk, 0, 0), "none"
            else:
                prop, src = self.repo_span_corpus.propose_cascaded(
                    s.tenant_id or "default",
                    s.pld_index,
                    tail,
                    draft_k=dk,
                    local_min_order=min_ord,
                    repo_min_order=max(4, min_ord),
                )
            if prop.valid_len > 0:
                s.last_pld_valid_len = int(prop.valid_len)
                self.pld_proposals_total += 1
                self.pld_tokens_proposed += int(prop.valid_len)
                if src == "repo_corpus":
                    s.last_pld_source = "repo_span"
                    self.repo_span_hits += 1
                else:
                    s.last_pld_source = "local_pld"
                proposals.append(prop)
            else:
                s.last_pld_valid_len = 0
                s.last_pld_source = "local_pld"
                proposals.append(PLDProposal((0,) * dk, 0, 0))
        return proposals

    def pack_pld_batch_meta(
        self,
        session_ids: Sequence[str],
        anchor_tokens: Sequence[int],
        *,
        b_pad: int | None = None,
        topology_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Propose and pack PLD/repo-corpus drafts into an XLA-ready `(b_pad, draft_k + 2)` int32 matrix."""
        proposals = self.propose_pld_batch(session_ids, anchor_tokens)
        min_orders = [self._pld_arbiter.effective_min_order(sid) for sid in session_ids]
        return PLDPackedMetaCodecV3.pack_pld_meta_np(
            proposals,
            min_ngram_order=min_orders,
            topology_ids=topology_ids,
            draft_k=max(1, self.draft_depth),
            b_pad=b_pad,
        )

    def measure_session_kv_contiguity(self) -> dict[str, float]:
        """Return logical-to-physical KV page-table contiguity ratios for active sessions."""
        sessions = getattr(self, "sessions", None) or {}
        return {
            sid: measure_page_table_contiguity(s.page_table)
            for sid, s in sessions.items()
        }

    def pld_stats(self) -> dict[str, Any]:
        """Return Prompt-Lookup + Cross-Session Repo-Span + Tool-Grammar Drafter telemetry."""
        acc_rate = (
            (self.pld_tokens_accepted / self.pld_tokens_proposed)
            if self.pld_tokens_proposed > 0
            else 0.0
        )
        g_acc_rate = (
            (self.grammar_tokens_accepted / self.grammar_tokens_proposed)
            if self.grammar_tokens_proposed > 0
            else 0.0
        )
        ds_guard = getattr(self, "dspark_speedup_guard", None)
        moe_analyzer = getattr(self, "moe_load_analyzer", None)
        out: dict[str, Any] = {
            "proposals_total": self.pld_proposals_total,
            "tokens_proposed": self.pld_tokens_proposed,
            "tokens_accepted": self.pld_tokens_accepted,
            "acceptance_rate": round(acc_rate, 3),
            "repo_span_hits": self.repo_span_hits,
            "repo_span_corpus": self.repo_span_corpus.stats(),
            "tool_grammar": {
                "proposals_total": self.grammar_proposals_total,
                "tokens_proposed": self.grammar_tokens_proposed,
                "tokens_accepted": self.grammar_tokens_accepted,
                "acceptance_rate": round(g_acc_rate, 3),
            },
            "adaptive_quest": self.adaptive_quest_ctrl.stats(),
            "spec_autotuner": self.spec_autotuner.stats(),
        }
        if ds_guard is not None:
            out["dspark_speedup_guard"] = ds_guard.stats()
        if moe_analyzer is not None:
            out["moe_expert_load"] = moe_analyzer.stats()
        return out

    def commit_plain_materialized(
        self,
        session_ids: tuple[str, ...] | list[str],
        input_tokens: tuple[int, ...] | list[int],
        emitted_tokens: tuple[tuple[int, ...], ...] | list[tuple[int, ...]],
    ) -> None:
        """Commit host `token_ids` & counters for a materialized Plain decode step."""
        has_dspark = (
            self.dspark_weights is not None
            and self.dkv is not None
            and self._dspark_arrs is not None
        )
        for i, sid in enumerate(session_ids):
            emitted = emitted_tokens[i]
            if not emitted:
                continue
            self._check_live_emitted_tokens(emitted, source="decode_plain", session_id=sid)
            s = self.sessions.get(sid)
            if s is not None:
                tok_i = int(input_tokens[i])
                s.token_ids.append(tok_i)
                if s.pld_index is not None:
                    s.pld_index.append_tokens((tok_i,))
                if s.tool_grammar_drafter is not None and len(s.token_ids) > s.grammar_observed_count:
                    s.tool_grammar_drafter.observe_accepted_tokens(
                        s.token_ids[s.grammar_observed_count :]
                    )
                    s.grammar_observed_count = len(s.token_ids)
                if has_dspark:
                    s.dspark_pos = len(s.token_ids)
            self.total_decode_tokens += 1

    def decode_step_plain(
        self,
        session_ids: list[str],
        input_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        ignore_eos: Sequence[bool] | None = None,
    ) -> list[int]:
        """Single-dispatch batched 1-token decode across `B` sessions (1 packed host->TPU transfer!)."""
        n_act = len(session_ids)
        _, next_tokens, _ = self.submit_plain_step(
            session_ids,
            input_tokens,
            temperatures=temperatures,
            top_ps=top_ps,
            top_p=top_p,
            preallocate_lookahead=False,
            ignore_eos=ignore_eos,
        )
        # Single tiny host sync: (b_pad,) int32 (4 bytes at B=1!)
        next_np = np.asarray(next_tokens)
        out_tokens = [int(next_np[i]) for i in range(n_act)]
        self.commit_plain_materialized(
            session_ids,
            input_tokens,
            [(tok,) for tok in out_tokens],
        )
        return out_tokens

    def _dispatch_dspark_meta(
        self,
        b_pad: int,
        pb: int,
        stochastic_mode: str,
        meta_j: jax.Array,
        *,
        anchor_only: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Dispatch one compiled DSpark step asynchronously on TPU without blocking."""
        anchor_only_j = self._anchor_only_flag(anchor_only)
        args = (*self._w_common, self.gkv, self.slots, self._dspark_arrs, self.dkv, meta_j, anchor_only_j)
        program, _ = self._decode_program(
            plain=False, batch=b_pad, pages=pb, mode=stochastic_mode, has_dspark=True, args=args,
        )
        self.gkv, self.slots, self.dkv, emitted8, n_accepts, next_meta = _compiled_result(program)(*args)
        return emitted8, n_accepts, next_meta

    @_serialize_engine_execution
    def submit_dspark_step(
        self,
        session_ids: list[str],
        anchor_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        preallocate_lookahead: bool = True,
        ignore_eos: Sequence[bool] | None = None,
        budgeted_bucket: int | None = None,
    ) -> tuple[PipelineBatchSignature, jax.Array, jax.Array, jax.Array]:
        """Pack metadata and dispatch a DSpark step asynchronously (all sessions must have verify_q headroom)."""
        sig, meta = self._prepare_decode_batch(
            session_ids, anchor_tokens, plain=False, temperatures=temperatures, top_ps=top_ps,
            budgeted_bucket=budgeted_bucket,
            top_p=top_p, preallocate_lookahead=preallocate_lookahead, ignore_eos=ignore_eos,
        )
        emitted, accepted, next_meta = self._dispatch_dspark_meta(sig.b_pad, sig.pb, sig.stochastic_mode, meta)
        return sig, emitted, accepted, next_meta

    @_serialize_engine_execution
    def submit_dspark_step_from_meta(
        self,
        sig: PipelineBatchSignature,
        meta_dev: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Dispatch a chained DSpark decode step directly from on-device `next_meta` (zero H2D!)."""
        return self._dispatch_dspark_meta(sig.b_pad, sig.pb, sig.stochastic_mode, meta_dev)

    def commit_dspark_materialized(
        self,
        session_ids: tuple[str, ...] | list[str],
        anchor_tokens: tuple[int, ...] | list[int],
        emitted_tokens: tuple[tuple[int, ...], ...] | list[tuple[int, ...]],
        *,
        b_pad: int | None = None,
        submitted_at: float | None = None,
    ) -> None:
        """Commit host `token_ids` & counters for a materialized DSpark decode step."""
        step_ms = (time.perf_counter() - submitted_at) * 1000.0 if submitted_at is not None else None
        obs_sids: list[str] = []
        obs_counts: list[int] = []
        obs_overrides: list[bool] = []
        b_pad_stat = (
            int(b_pad)
            if b_pad is not None
            else decode_batch_bucket(max(1, len(session_ids)), self.BATCH_BUCKETS)
        )
        dd_batch = max(1, self.draft_k_for_batch(b_pad_stat) or int(getattr(self, "draft_depth", 0) or 1))
        for i, sid in enumerate(session_ids):
            emitted = emitted_tokens[i]
            if not emitted:
                continue
            self._check_live_emitted_tokens(emitted, source="decode_dspark", session_id=sid)
            s = self.sessions.get(sid)
            n_acc = len(emitted)
            had_override = False
            if s is not None:
                anc_i = int(anchor_tokens[i])
                new_committed = [anc_i]
                if n_acc > 1:
                    new_committed.extend(int(t) for t in emitted[:-1])
                s.token_ids.extend(new_committed)
                if s.pld_index is not None:
                    s.pld_index.append_tokens(new_committed)
                if s.tool_grammar_drafter is not None and len(s.token_ids) > s.grammar_observed_count:
                    s.tool_grammar_drafter.observe_accepted_tokens(
                        s.token_ids[s.grammar_observed_count :]
                    )
                    s.grammar_observed_count = len(s.token_ids)
                darb = getattr(self, "draft_arbitrator", None)
                if s.last_grammar_valid_len > 0:
                    had_override = True
                    acc_g = min(max(0, n_acc - 1), s.last_grammar_valid_len)
                    self.grammar_tokens_accepted += acc_g
                    if darb is not None:
                        darb.record_outcome(
                            "tool_grammar", proposed_count=s.last_grammar_valid_len, accepted_count=acc_g,
                            session_id=sid,
                        )
                    s.last_grammar_valid_len = 0
                if s.last_pld_valid_len > 0:
                    had_override = True
                    acc_pld = min(max(0, n_acc - 1), s.last_pld_valid_len)
                    self.pld_tokens_accepted += acc_pld
                    self._pld_arbiter.update_session_pld_outcome(
                        sid, acc_pld, s.last_pld_valid_len
                    )
                    if darb is not None:
                        darb.record_outcome(
                            s.last_pld_source, proposed_count=s.last_pld_valid_len, accepted_count=acc_pld,
                            session_id=sid,
                        )
                    s.last_pld_valid_len = 0
                    s.last_pld_source = "local_pld"
                if not had_override and darb is not None and int(getattr(self, "draft_depth", 0) or 0) > 0:
                    darb.record_outcome(
                        "dspark_neural",
                        proposed_count=dd_batch,
                        accepted_count=max(0, min(dd_batch, n_acc - 1)),
                        session_id=sid,
                    )
                s.dspark_pos = len(s.token_ids)
            obs_sids.append(sid)
            obs_counts.append(n_acc)
            obs_overrides.append(had_override)
            self.dspark_steps = int(getattr(self, "dspark_steps", 0)) + 1
            self.dspark_accepted_total = int(getattr(self, "dspark_accepted_total", 0)) + n_acc
            self.total_decode_tokens = int(getattr(self, "total_decode_tokens", 0)) + n_acc
        if obs_sids:
            self._record_dspark_bucket_step(b_pad_stat, dd_batch, emitted_tokens, step_ms=step_ms)
        ds_guard = getattr(self, "dspark_speedup_guard", None)
        if ds_guard is not None and obs_sids:
            ds_guard.observe_dspark_step(
                obs_sids,
                obs_counts,
                had_grammar_or_pld_override=obs_overrides,
            )

    def decode_step_dspark(
        self,
        session_ids: list[str],
        anchor_tokens: list[int],
        *,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        top_p: float = 0.95,
        ignore_eos: Sequence[bool] | None = None,
        budgeted_bucket: int | None = None,
    ) -> list[list[int]]:
        """Fused single-call Tuned DSpark Speculative Decode (`draft K(B) -> verify K(B)+1 -> accept -> scatter -> commit`)."""
        n_total = len(session_ids)
        temps = list(temperatures) if temperatures is not None else [0.0] * n_total
        tps = list(top_ps) if top_ps is not None else [top_p] * n_total

        if (
            self.dspark_weights is None
            or self.dkv is None
            or self._dspark_arrs is None
            or self.draft_depth <= 0
        ):
            return [
                [t]
                for t in self.decode_step_plain(
                    session_ids,
                    anchor_tokens,
                    temperatures=temps,
                    top_ps=tps,
                    top_p=top_p,
                    ignore_eos=ignore_eos,
                )
            ]

        # Fixed-point filter so shrinking `spec_indices` into a smaller `b_pad` with larger `verify_q` never overruns `max_context`!
        cand_indices = list(range(n_total))
        plain_set: set[int] = set()
        while cand_indices:
            cand_sess = [self.sessions[session_ids[i]] for i in cand_indices]
            cand_mode = decode_sampling_mode(
                [temps[i] for i in cand_indices],
                [tps[i] for i in cand_indices],
            )
            b_cand = (
                budgeted_bucket if budgeted_bucket is not None and len(cand_indices) == n_total
                else self.resolve_warm_decode_bucket(cand_sess, cand_mode, plain=False)
            )
            vq_cand = self.verify_q_for_batch(b_cand)
            next_cands: list[int] = []
            for idx in cand_indices:
                if len(self.sessions[session_ids[idx]].token_ids) + vq_cand <= self.max_context:
                    next_cands.append(idx)
                else:
                    plain_set.add(idx)
            if len(next_cands) == len(cand_indices):
                break
            cand_indices = next_cands
        spec_indices = cand_indices
        plain_indices = [i for i in range(n_total) if i in plain_set]

        results: list[list[int]] = [[] for _ in session_ids]
        if plain_indices:
            p_sids = [session_ids[i] for i in plain_indices]
            p_toks = [anchor_tokens[i] for i in plain_indices]
            p_temps = [temps[i] for i in plain_indices]
            p_tps = [tps[i] for i in plain_indices]
            p_ig = [bool(ignore_eos[i]) for i in plain_indices] if ignore_eos is not None else None
            p_out = self.decode_step_plain(
                p_sids, p_toks, temperatures=p_temps, top_ps=p_tps, top_p=top_p, ignore_eos=p_ig
            )
            for idx, tok in zip(plain_indices, p_out):
                results[idx] = [tok]
        if not spec_indices:
            return results

        spec_sids = [session_ids[i] for i in spec_indices]
        spec_ancs = [anchor_tokens[i] for i in spec_indices]
        spec_temps = [temps[i] for i in spec_indices]
        spec_tps = [tps[i] for i in spec_indices]
        spec_ig = [bool(ignore_eos[i]) for i in spec_indices] if ignore_eos is not None else None
        submitted_at = time.perf_counter()
        sig, emitted8, n_accepts, _ = self.submit_dspark_step(
            spec_sids,
            spec_ancs,
            temperatures=spec_temps,
            top_ps=spec_tps,
            top_p=top_p,
            preallocate_lookahead=False,
            ignore_eos=spec_ig,
            budgeted_bucket=b_cand,
        )

        # Single tiny host transfer: (b_pad, verify_q) + (b_pad,) int32
        emitted8_np = np.asarray(emitted8)
        n_acc_np = np.asarray(n_accepts)

        emitted_tuples: list[tuple[int, ...]] = []
        for i, orig_idx in enumerate(spec_indices):
            n_acc = int(n_acc_np[i])
            emitted = [int(x) for x in emitted8_np[i, :n_acc]]
            emitted_tuples.append(tuple(emitted))
            results[orig_idx] = emitted

        self.commit_dspark_materialized(
            spec_sids, spec_ancs, emitted_tuples, b_pad=sig.b_pad, submitted_at=submitted_at,
        )
        if jax.default_backend() == "cpu":
            jax.block_until_ready(
                (self.gkv, self.slots, self.dkv) if self.dkv is not None else (self.gkv, self.slots)
            )
        return results
