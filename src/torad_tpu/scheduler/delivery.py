# cython: annotation_typing=False
"""Turn committed decode rows into detokenizer work and release their session leases."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Protocol

from torad_tpu.engine.interface import Engine
from torad_tpu.engine.pipeline import AsyncDecodePipelineController
from torad_tpu.observability.slo import format_dspark_split_key
from torad_tpu.scheduler.dispatch import DecodedBatch
from torad_tpu.scheduler.fairness import (
    BatchAwareDraftControllerV3,
    VirtualTokenCounterSchedulerV3,
)
from torad_tpu.scheduler.policy.budget import detect_trailing_token_loop
from torad_tpu.scheduler.requests import PackedDetokEntry, _ActiveDecode


class CloseSession(Protocol):
    def __call__(self, session_id: str, *, commit_turn: bool) -> None: ...


def _answer_reserve(max_tokens: int) -> int:
    return min(2048, max_tokens // 8) if max_tokens >= 2048 else 0


def hold_for_thinking(acts: Sequence[_ActiveDecode], end_message: int | None) -> bool:
    if end_message is None:
        return False
    for act in acts:
        if act.pending_force_end_thinking or act.force_plain_step_once:
            return True
        if act.in_thinking_block and not act.thinking_forced_closed:
            reserve = _answer_reserve(act.req.max_tokens)
            if reserve and act.req.max_tokens - act.tpu_emitted_tokens <= reserve + 16:
                return True
    return False


class DecodeDelivery:
    """One delivery path for synchronous batches, lookahead, and pipeline drains."""

    def __init__(
        self, engine: Engine, pipeline: AsyncDecodePipelineController, close: CloseSession,
        vtc: VirtualTokenCounterSchedulerV3, drafts: BatchAwareDraftControllerV3, *,
        stop_ids: frozenset[int], thinking: int | None, end_message: int | None,
    ) -> None:
        self.engine = engine
        self.pipeline = pipeline
        self.close = close
        self.vtc = vtc
        self.drafts = drafts
        self.stop_ids = stop_ids
        self.device_stops = frozenset(int(t) for t in (getattr(engine, "stop_token_ids", ()) or ()))
        self.thinking = thinking
        self.end_message = end_message
        self.forced_thinking_closes = {"loop": 0, "cliff": 0}
        self._dspark_split_lock = threading.Lock()
        self._dspark_split_totals: dict[str, list[int]] = {}

    def _session_len(self, sid: str) -> int:
        session = self.engine.sessions.get(sid)
        return len(session.token_ids) if session is not None else 0

    def _release(self, act: _ActiveDecode, reason: str, *, clean_eos: bool = False, masked: bool = False) -> None:
        # An outstanding device write still owns the slot. Only a masked EOS
        # guarantees that a speculative suffix did not advance its KV state.
        if self.pipeline.has_in_flight and self.pipeline.mark_finished_after_inflight(
            act.session_id, reason=reason, committed_token_count=self._session_len(act.session_id),
            commit_turn=clean_eos and masked,
        ):
            return
        if not clean_eos:
            self.close(act.session_id, commit_turn=False)
            return
        act.req.transition_state("parked")
        try:
            self.close(act.session_id, commit_turn=True)
        finally:
            act.req.transition_state("decoding")

    def deliver(
        self, batch: DecodedBatch, max_ctx: int, entries: list[PackedDetokEntry],
    ) -> list[_ActiveDecode]:
        if batch.draft_depth:
            self._record_dspark_split_step(
                batch.acts, batch.tokens, b_pad=batch.padded_batch, use_adaptive=batch.adaptive,
            )
            accepted = trials = 0
            for row in batch.tokens:
                if row:
                    accepted += len(row) - 1
                    trials += min(batch.draft_depth, len(row))
            if trials:
                self.drafts.update_acceptance(accepted, trials)

        survivors = []
        for act, tokens in zip(batch.acts, batch.tokens, strict=True):
            if not tokens:
                continue
            if not batch.draft_depth:
                act.req.padded_batch_size = max(act.req.padded_batch_size, batch.padded_batch)
            act.consecutive_page_deferrals = 0
            try:
                if self._scan(act, tokens, max_ctx, entries):
                    survivors.append(act)
            except Exception as exc:
                act.finished = True
                self._release(act, "decode_error")
                logging.getLogger(__name__).exception("Decode row %s failed", act.session_id)
                entries.append(PackedDetokEntry(act=act, token_ids=(), error_message=str(exc)))
        return survivors

    def _scan(
        self, act: _ActiveDecode, raw_tokens: Sequence[int], max_ctx: int, detok_entries: list[PackedDetokEntry],
    ) -> bool:
        cancelled = act.req.cancelled.is_set()
        if cancelled or act.async_stopped:
            act.finished = True
            act.finish_reason = "stop"
            self._release(act, "cancelled" if cancelled else "async_stopped")
            detok_entries.append(PackedDetokEntry(
                act=act, token_ids=(), cancelled=cancelled, finalize=not cancelled, finish_reason="stop",
            ))
            return False

        stop_ids = frozenset() if act.req.ignore_eos else self.stop_ids
        th_tid = self.thinking
        end_msg_tid = self.end_message
        max_toks = act.req.max_tokens
        act.req.transition_state("decoding", progressed=True)
        # A page-starved row may be packed more than once before a token actually arrives.
        act.force_plain_step_once = False
        kept: list[int] = []
        hit_stop_tid: int | None = None
        prev_think_count = act.thinking_tokens_used
        for t in raw_tokens:
            ti = int(t)
            kept.append(ti)
            act.tpu_emitted_tokens += 1
            if th_tid is not None and ti == th_tid:
                act.in_thinking_block = True
                act.thinking_tail_tokens.clear()
            elif end_msg_tid is not None and ti == end_msg_tid:
                act.in_thinking_block = False
                act.pending_force_end_thinking = False
                act.thinking_tail_tokens.clear()
            elif act.in_thinking_block:
                act.thinking_tokens_used += 1
                act.thinking_tail_tokens.append(ti)
            if ti in stop_ids:
                act.finished = True
                act.finish_reason = "stop"
                hit_stop_tid = ti
                break
            if act.tpu_emitted_tokens >= max_toks:
                act.finished = True
                act.finish_reason = "length"
                break

        act.req.decoded_tokens = act.tpu_emitted_tokens
        act.next_input_token = int(raw_tokens[-1])

        if (
            not act.finished
            and kept
            and end_msg_tid is not None
            and act.in_thinking_block
            and not act.thinking_forced_closed
            and kept[-1] != th_tid
        ):
            cliff_reserve = _answer_reserve(max_toks)
            cliff_hit = cliff_reserve > 0 and (max_toks - act.tpu_emitted_tokens) <= cliff_reserve
            loop_hit = False
            if (
                not cliff_hit
                and not act.pending_force_end_thinking
                and act.thinking_tokens_used >= 96
                and (prev_think_count // 32) != (act.thinking_tokens_used // 32)
            ):
                loop_hit = detect_trailing_token_loop(
                    tuple(act.thinking_tail_tokens),
                    max_period=64,
                    min_repeats=8,
                    min_total_tokens=64,
                ).is_looping
            if act.pending_force_end_thinking or cliff_hit or loop_hit:
                if self.pipeline.has_in_flight:
                    act.pending_force_end_thinking = True
                else:
                    # Substitute `<|end_message|>` before `kept[-1]` is emitted to detokenizer OR
                    # committed to TPU KV cache, and route next step via `plain` (`anchor_only=True`)
                    # so DSpark refreshes its 7 drafts cleanly from `<|end_message|>`.
                    reason_key = "cliff" if cliff_hit else "loop"
                    self.forced_thinking_closes[reason_key] = self.forced_thinking_closes.get(reason_key, 0) + 1
                    kept[-1] = end_msg_tid
                    act.next_input_token = end_msg_tid
                    act.in_thinking_block = False
                    act.thinking_forced_closed = True
                    act.pending_force_end_thinking = False
                    act.force_plain_step_once = True
                    act.thinking_tail_tokens.clear()
        if kept:
            self.vtc.charge_tokens(act.req.vtc_key, decode=len(kept))

        if not act.finished and self._session_len(act.session_id) >= max_ctx:
            act.finished = True
            act.finish_reason = "length"

        if not act.finished:
            detok_entries.append(PackedDetokEntry(act=act, token_ids=tuple(kept)))
            return True

        clean_eos = len(kept) == len(raw_tokens) and hit_stop_tid is not None
        generated = None
        if clean_eos:
            session = self.engine.sessions.get(act.session_id)
            prompt_len = len(act.req.prompt_tokens)
            if session is not None and len(session.token_ids) >= prompt_len:
                generated = tuple(int(x) for x in session.token_ids[prompt_len:])
        masked = clean_eos and hit_stop_tid in self.device_stops
        self._release(
            act, "eos_on_device_masked" if masked else "eos_overshoot", clean_eos=clean_eos, masked=masked,
        )
        self.vtc.complete_request(act.req.vtc_key)
        detok_entries.append(PackedDetokEntry(
            act=act, token_ids=tuple(kept), finalize=True, finish_reason=act.finish_reason,
            generated_tokens_before_eos=generated, stopped_token_id=hit_stop_tid,
        ))
        return False

    def _record_dspark_split_step(
        self,
        acts: Sequence[_ActiveDecode],
        emitted_lists: Sequence[Sequence[int]],
        *,
        b_pad: int,
        use_adaptive: bool,
    ) -> None:
        b_val = max(1, int(b_pad))
        adapt_val = bool(use_adaptive)
        local_counts: dict[str, list[int]] = {}
        for act, toks in zip(acts, emitted_lists):
            act.req.padded_batch_size = max(act.req.padded_batch_size, b_val)
            if adapt_val:
                act.req.adaptive_verify = True
            if not toks:
                continue
            key = format_dspark_split_key(b_val, adapt_val, bool(act.req.resumed))
            rec = local_counts.get(key)
            if rec is None:
                local_counts[key] = [1, len(toks)]
            else:
                rec[0] += 1
                rec[1] += len(toks)
        if not local_counts:
            return
        with self._dspark_split_lock:
            for key, (steps_inc, acc_inc) in local_counts.items():
                cur = self._dspark_split_totals.get(key)
                if cur is None:
                    if len(self._dspark_split_totals) >= 128:
                        continue
                    self._dspark_split_totals[key] = [steps_inc, acc_inc]
                else:
                    cur[0] += steps_inc
                    cur[1] += acc_inc

    def dspark_split_totals(self) -> dict[str, dict[str, int]]:
        """Return cumulative DSpark `(steps, accepted)` split by `(b_pad, adaptive_verify, warm|cold)`."""
        with self._dspark_split_lock:
            return {
                k: {"steps": int(v[0]), "accepted": int(v[1])}
                for k, v in sorted(self._dspark_split_totals.items())
            }
