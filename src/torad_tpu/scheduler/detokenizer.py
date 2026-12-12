# cython: annotation_typing=False
"""Off-thread stream parsing and completion."""

from __future__ import annotations

from dataclasses import dataclass
import queue
import sys
import time
from typing import Any, Optional
from torad_tpu.models.inkling2_small.chat import ParsedDelta
from torad_tpu.scheduler.tokens import _filter_stop_strings
from torad_tpu.scheduler.requests import PackedDetokBatch, PackedDetokEntry, _ActiveDecode


@dataclass(slots=True)
class Detokenizer:
    """Consume ordered decode batches without retaining the scheduler or device engine."""

    _detok_queue: queue.SimpleQueue[PackedDetokBatch | None]
    _stop_token_ids: frozenset[int]
    _control_token_ids: frozenset[int]
    _has_full_control_vocab: bool

    def _emit_parsed_delta(self, act: _ActiveDecode, delta: ParsedDelta) -> None:
        reasoning = delta.reasoning_delta
        content = delta.content_delta
        tcs = delta.tool_calls
        tc_deltas = delta.tool_call_deltas
        parser_stopped = delta.stopped
        stops = act.req.stop_strings

        if stops:
            if content:
                combined = act._stop_hold_buf + content
                emit_content, hold_suffix, hit_stop_str = _filter_stop_strings(combined, stops)
                if hit_stop_str:
                    act._stop_hold_buf = ""
                    if reasoning or emit_content or tcs or tc_deltas:
                        act.req.emit(
                            {
                                "reasoning": reasoning,
                                "content": emit_content,
                                "tool_calls": tcs,
                                "tool_call_deltas": tc_deltas,
                            }
                        )
                    act._matched_stop_sequence = hit_stop_str
                    act._detok_stopped = True
                    act._detok_finish_reason = "stop"
                    act.async_stopped = True
                    return
                if parser_stopped:
                    emit_content = emit_content + hold_suffix
                    act._stop_hold_buf = ""
                else:
                    act._stop_hold_buf = hold_suffix
            elif parser_stopped and act._stop_hold_buf:
                emit_content = act._stop_hold_buf
                act._stop_hold_buf = ""
            else:
                emit_content = ""

            if reasoning or emit_content or tcs or tc_deltas:
                act.req.emit(
                    {
                        "reasoning": reasoning,
                        "content": emit_content,
                        "tool_calls": tcs,
                        "tool_call_deltas": tc_deltas,
                    }
                )
            if parser_stopped:
                act._detok_stopped = True
                act._detok_finish_reason = "stop"
                act.async_stopped = True
            return

        if reasoning or content or tcs or tc_deltas:
            act.req.emit(
                {
                    "reasoning": reasoning,
                    "content": content,
                    "tool_calls": tcs,
                    "tool_call_deltas": tc_deltas,
                }
            )
        if parser_stopped:
            act._detok_stopped = True
            act._detok_finish_reason = "stop"
            act.async_stopped = True

    def _emit_token(self, act: _ActiveDecode, tok_id: int) -> None:
        if act._detok_stopped:
            return
        if act.first_token_time is None:
            act.first_token_time = time.perf_counter()
        tid_i = int(tok_id)
        is_ctrl = bool(
            self._control_token_ids
            and tid_i in self._control_token_ids
            and not (act.req.ignore_eos and tid_i in self._stop_token_ids)
        )
        if is_ctrl and getattr(act.decoder, "_pending_ids", None):
            pending_piece = act.decoder.flush()
            if pending_piece:
                pending_delta = act.parser.feed(
                    pending_piece,
                    is_special_token=(False if self._has_full_control_vocab else None),
                )
                self._emit_parsed_delta(act, pending_delta)
                if act._detok_stopped:
                    return
        piece, hit_eos = act.decoder.push(tid_i)
        act.emitted_tokens += 1
        if hit_eos:
            if act._stop_hold_buf:
                act.req.emit(
                    {"reasoning": "", "content": act._stop_hold_buf, "tool_calls": []}
                )
                act._stop_hold_buf = ""
            act._detok_stopped = True
            act._detok_finish_reason = "stop"
            act.async_stopped = True
            return
        if piece:
            is_spec: Optional[bool] = (
                True
                if is_ctrl
                else (False if self._has_full_control_vocab else None)
            )
            delta = act.parser.feed(piece, is_special_token=is_spec)
            self._emit_parsed_delta(act, delta)

    def _process_detok_entry(self, entry: PackedDetokEntry) -> None:
        act = entry.act

        if act.req.state == "terminal":
            return

        if entry.cancelled:
            act._detok_stopped = True
            act.async_stopped = True
            act.req.decoded_tokens = max(act.emitted_tokens, act.req.decoded_tokens)
            act.req.finish_once()
            return

        if entry.error_message is not None:
            act._detok_stopped = True
            act.async_stopped = True
            act.req.decoded_tokens = max(act.emitted_tokens, act.req.decoded_tokens)
            act.req.finish_once({"error": entry.error_message})
            return

        if not act._detok_stopped and entry.token_ids:
            for tok_id in entry.token_ids:
                if act.req.cancelled.is_set():
                    act._detok_stopped = True
                    act.async_stopped = True
                    break
                self._emit_token(act, tok_id)
                if act._detok_stopped:
                    break

        if entry.finalize:
            if not act._detok_stopped:
                rem_piece = act.decoder.flush()
                if rem_piece:
                    self._emit_parsed_delta(act, act.parser.feed(rem_piece))
            if not act._detok_stopped:
                flushed = act.parser.flush()
                self._emit_parsed_delta(act, flushed)
            if not act._detok_stopped and act._stop_hold_buf:
                act.req.emit(
                    {"reasoning": "", "content": act._stop_hold_buf, "tool_calls": []}
                )
                act._stop_hold_buf = ""

            raw_fin = entry.finish_reason or act.finish_reason
            if not act._detok_stopped and raw_fin == "length":
                final_reason = "length"
            elif act.parser.all_tool_calls:
                final_reason = "tool_calls"
            elif act._detok_stopped:
                final_reason = act._detok_finish_reason
            else:
                final_reason = raw_fin

            act.req.cached_tokens = max(act.req.cached_tokens, int(act.cached_tokens))
            if act.req.cached_tokens > 0:
                act.req.resumed = True
            act.req.decoded_tokens = act.emitted_tokens
            done_payload: dict[str, Any] = {
                "done": True,
                "finish_reason": final_reason,
                "prompt_tokens": len(act.req.prompt_tokens),
                "cached_tokens": act.cached_tokens,
                "completion_tokens": act.emitted_tokens,
            }
            if entry.generated_tokens_before_eos is not None:
                done_payload["generated_tokens_before_eos"] = entry.generated_tokens_before_eos
            if act._matched_stop_sequence is not None:
                done_payload["stop_sequence"] = act._matched_stop_sequence
            if entry.stopped_token_id is not None:
                done_payload["stopped_token_id"] = entry.stopped_token_id
            act.req.finish_once(done_payload)

    def run(self) -> None:
        while True:
            batch = self._detok_queue.get()
            if batch is None:
                break
            for entry in batch.entries:
                try:
                    self._process_detok_entry(entry)
                except Exception as exc:
                    print(
                        f"[tpu-v3-detokenizer] Stream detok error ({entry.act.req.req_id}): {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    entry.act._detok_stopped = True
                    entry.act.async_stopped = True
                    entry.act.req.finish_once({"error": str(exc)})
