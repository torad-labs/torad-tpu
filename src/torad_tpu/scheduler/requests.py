# cython: annotation_typing=False
"""Request lifetime, accounting and packed decode handoffs."""

from __future__ import annotations

import asyncio
import math
import os
from collections import deque
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Optional, Tuple
from torad_tpu.models.inkling2_small.chat import Inkling2StreamParser
from torad_tpu.scheduler.policy.shaping import derive_session_lineage_key
from torad_tpu.scheduler.tokens import IncrementalTokenizerDecoder, StreamingStopSequenceHoldbackV3
from torad_tpu.scheduler.stream import _AsyncOutQueue


def _default_request_deadline_s() -> float:
    raw = os.environ.get("TORAD_TPU_DEFAULT_REQUEST_DEADLINE_S", "").strip()
    if not raw:
        return math.inf
    try:
        value = float(raw)
    except ValueError:
        return math.inf
    if not math.isfinite(value) or value <= 0:
        return math.inf
    return value


def _req_vtc_key(req: Any) -> str:
    return getattr(req, "vtc_key", "") or getattr(req, "tenant_id", "") or "default"


def _finish_req_once(req: Any, payload: Optional[dict[str, Any]] = None) -> bool:
    fin = getattr(req, "finish_once", None)
    if callable(fin):
        return bool(fin(payload))
    out_q = getattr(req, "out_queue", None)
    if out_q is not None:
        if payload is not None:
            out_q.put(payload)
        out_q.put(None)
        return True
    return False


_TRACKED_STATE_ATTRS: dict[str, str] = {
    "queued": "queued_ms",
    "prefilling": "prefilling_ms",
    "decoding": "decoding_ms",
    "paused": "paused_ms",
    "parked": "parked_ms",
}


@dataclass
class _PendingRequest:
    req_id: str
    prompt_tokens: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    stop_strings: Tuple[str, ...]
    out_queue: _AsyncOutQueue
    loop: Optional[asyncio.AbstractEventLoop]
    tenant_id: str = "default"
    created_at: float = field(default_factory=lambda: time.perf_counter())
    cancelled: threading.Event = field(default_factory=threading.Event)
    prefill_viability_check: Optional[Callable[[int], Optional[str]]] = None
    page_hashes: Tuple[bytes, ...] = ()
    vision_spans: Tuple[Tuple[int, int, Any], ...] = ()
    # Background work (offline batches) admits after every interactive request and
    # is the first to be paused when an interactive one needs its slot.
    background: bool = False
    ignore_eos: bool = False
    deadline_monotonic: Optional[float] = None
    last_estimated_cold_tokens: Optional[int] = None
    last_estimated_cold_sig: Optional[Tuple[int, int]] = None
    vtc_key: str = ""
    vtc_prefill_charged: bool = field(init=False, default=False)
    state: str = field(init=False, default="queued")
    state_since: float = field(init=False)
    last_progress_at: float = field(init=False)
    deadline_at: float = field(init=False)
    queued_ms: float = field(init=False, default=0.0)
    prefilling_ms: float = field(init=False, default=0.0)
    decoding_ms: float = field(init=False, default=0.0)
    paused_ms: float = field(init=False, default=0.0)
    parked_ms: float = field(init=False, default=0.0)
    cached_tokens: int = field(init=False, default=0)
    device_prefilled_tokens: int = field(init=False, default=0)
    decoded_tokens: int = field(init=False, default=0)
    resumed: bool = field(init=False, default=False)
    adaptive_verify: bool = field(init=False, default=False)
    padded_batch_size: int = field(init=False, default=0)
    finish_reason: Optional[str] = field(init=False, default=None)
    error_code: Optional[str] = field(init=False, default=None)
    _stream_lock: Any = field(init=False, default_factory=threading.Lock, repr=False)
    _on_finish_accounting: Optional[Callable[[str, dict[str, Any]], Any]] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.vtc_key:
            if self.tenant_id == "default" and len(self.prompt_tokens) >= 2048:
                self.vtc_key = derive_session_lineage_key(
                    "default", prompt_tokens=self.prompt_tokens
                )
            else:
                self.vtc_key = self.tenant_id
        self.state_since = self.last_progress_at = self.received_at
        self.deadline_at = self.received_at + _default_request_deadline_s()

    @property
    def received_at(self) -> float:
        return self.created_at

    def _accumulate_state_ms_locked(self, now: float) -> None:
        attr = _TRACKED_STATE_ATTRS.get(self.state)
        if attr is not None:
            elapsed_ms = max(0.0, (now - self.state_since) * 1000.0)
            setattr(self, attr, float(getattr(self, attr)) + elapsed_ms)

    def transition(self, state: str, *, progressed: bool = False) -> None:
        with self._stream_lock:
            if self.state != "terminal":
                now = time.perf_counter()
                if self.state != state:
                    self._accumulate_state_ms_locked(now)
                    self.state, self.state_since = state, now
                if progressed:
                    self.last_progress_at = now

    def transition_state(self, state: str, *, progressed: bool = False) -> None:
        self.transition(state, progressed=progressed)

    def _accounting_snapshot_locked(self, now: Optional[float] = None) -> dict[str, Any]:
        q_ms = self.queued_ms
        pf_ms = self.prefilling_ms
        dec_ms = self.decoding_ms
        pau_ms = self.paused_ms
        prk_ms = self.parked_ms
        if self.state == "terminal":
            end_ts = self.state_since
        else:
            end_ts = time.perf_counter() if now is None else now
            cur_elapsed = max(0.0, (end_ts - self.state_since) * 1000.0)
            if self.state == "queued":
                q_ms += cur_elapsed
            elif self.state == "prefilling":
                pf_ms += cur_elapsed
            elif self.state == "decoding":
                dec_ms += cur_elapsed
            elif self.state == "paused":
                pau_ms += cur_elapsed
            elif self.state == "parked":
                prk_ms += cur_elapsed
        return {
            "request_id": self.req_id,
            "tenant_id": self.tenant_id,
            "state": self.state,
            "prompt_tokens": len(self.prompt_tokens),
            "cached_tokens": int(self.cached_tokens),
            "device_prefilled_tokens": int(self.device_prefilled_tokens),
            "decoded_tokens": int(self.decoded_tokens),
            "queued_ms": round(q_ms, 3),
            "prefilling_ms": round(pf_ms, 3),
            "decoding_ms": round(dec_ms, 3),
            "paused_ms": round(pau_ms, 3),
            "parked_ms": round(prk_ms, 3),
            "e2e_ms": round(max(0.0, (end_ts - self.received_at) * 1000.0), 3),
            "resumed": bool(self.resumed),
            "adaptive_verify": bool(self.adaptive_verify),
            "padded_batch_size": int(self.padded_batch_size),
            "finish_reason": self.finish_reason,
            "error_code": self.error_code,
        }

    def accounting_snapshot(self) -> dict[str, Any]:
        with self._stream_lock:
            return self._accounting_snapshot_locked()

    def emit(self, payload: dict[str, Any]) -> None:
        with self._stream_lock:
            if self.state != "terminal":
                self.out_queue.put(payload)

    def finish_once(self, payload: Optional[dict[str, Any]] = None) -> bool:
        """Publish exactly one terminal payload (if any) and one end-of-stream."""
        with self._stream_lock:
            if self.state == "terminal":
                return False
            now = time.perf_counter()
            self._accumulate_state_ms_locked(now)
            self.state, self.state_since = "terminal", now
            if isinstance(payload, dict):
                if payload.get("finish_reason") is not None:
                    self.finish_reason = str(payload["finish_reason"])
                if payload.get("error_code") is not None:
                    self.error_code = str(payload["error_code"])
                elif "error" in payload and self.error_code is None:
                    self.error_code = "scheduler_error"
                if "cached_tokens" in payload and payload["cached_tokens"] is not None:
                    self.cached_tokens = max(self.cached_tokens, max(0, int(payload["cached_tokens"])))
                    if self.cached_tokens > 0:
                        self.resumed = True
                if "completion_tokens" in payload and payload["completion_tokens"] is not None:
                    self.decoded_tokens = max(0, int(payload["completion_tokens"]))
            else:
                if self.error_code is None:
                    self.error_code = "cancelled" if self.cancelled.is_set() else "aborted"
            acct = self._accounting_snapshot_locked(now)
            if self._on_finish_accounting is not None:
                self._on_finish_accounting(self.req_id, acct)
            if payload is not None:
                out_payload = dict(payload)
                out_payload.setdefault("request_accounting", acct)
                out_payload.setdefault("prompt_tokens", acct["prompt_tokens"])
                out_payload.setdefault("cached_tokens", acct["cached_tokens"])
                out_payload.setdefault("device_prefilled_tokens", acct["device_prefilled_tokens"])
                out_payload.setdefault("decoded_tokens", acct["decoded_tokens"])
                out_payload.setdefault("queued_ms", acct["queued_ms"])
                out_payload.setdefault("prefilling_ms", acct["prefilling_ms"])
                out_payload.setdefault("decoding_ms", acct["decoding_ms"])
                out_payload.setdefault("paused_ms", acct["paused_ms"])
                out_payload.setdefault("parked_ms", acct["parked_ms"])
                out_payload.setdefault("resumed", acct["resumed"])
                out_payload.setdefault("adaptive_verify", acct["adaptive_verify"])
                out_payload.setdefault("padded_batch_size", acct["padded_batch_size"])
                self.out_queue.put(out_payload)
            self.out_queue.put(None)
            return True


@dataclass
class _PrefillJob:
    req: _PendingRequest
    session_id: str
    cached_tokens: int = 0
    hol_skips: int = 0
    last_slice_at: Optional[float] = None
    admitted_at: Optional[float] = None
    consecutive_page_exhaustions: int = 0


@dataclass
class _ActiveDecode:
    req: _PendingRequest
    session_id: str
    next_input_token: int
    decoder: IncrementalTokenizerDecoder
    parser: Inkling2StreamParser
    is_stochastic: bool = False
    cached_tokens: int = 0
    # Tracked in O(1) on the TPU scheduler thread:
    tpu_emitted_tokens: int = 0
    in_thinking_block: bool = False
    thinking_tokens_used: int = 0
    thinking_forced_closed: bool = False
    pending_force_end_thinking: bool = False
    force_plain_step_once: bool = False
    thinking_tail_tokens: deque[int] = field(default_factory=lambda: deque(maxlen=400))
    consecutive_page_deferrals: int = 0
    preempt_count: int = 0
    active_since: Optional[float] = None
    finished: bool = False
    finish_reason: str = "stop"
    # Written atomically (GIL bool store) by detokenizer worker, read in O(1) on TPU thread:
    async_stopped: bool = False
    # Owned exclusively by the background detokenizer worker thread:
    emitted_tokens: int = 0
    first_token_time: Optional[float] = None
    stop_tail: str = ""
    # Built on first content when the request has stop strings; owns the held-back partial match.
    _stop_matcher: StreamingStopSequenceHoldbackV3 | None = None
    _detok_stopped: bool = False
    _detok_finish_reason: str = "stop"
    _matched_stop_sequence: Optional[str] = None


@dataclass(frozen=True, slots=True)
class DecodePartition:
    """Rows in a sampling group, with its exact bucket when a page budget was applied."""

    indices: tuple[int, ...]
    mode: str
    bucket: int | None = None


@dataclass(frozen=True)
class PackedDecodeStepMeta:
    """Single-pass packed metadata for one batched TPU decode dispatch (DSpark or Plain)."""

    acts: list[_ActiveDecode]
    session_ids: list[str]
    input_tokens: list[int]
    temperatures: list[float]
    top_ps: list[float]
    has_stochastic: bool
    partitions: tuple[DecodePartition, ...] = ()

    @classmethod
    def empty(cls) -> "PackedDecodeStepMeta":
        return cls(
            acts=[],
            session_ids=[],
            input_tokens=[],
            temperatures=[],
            top_ps=[],
            has_stochastic=False,
        )


@dataclass(frozen=True)
class PackedDetokEntry:
    """One stream's raw token slice + lifecycle action inside a `PackedDetokBatch`."""

    act: _ActiveDecode
    token_ids: Tuple[int, ...]
    finalize: bool = False
    finish_reason: Optional[str] = None
    cancelled: bool = False
    error_message: Optional[str] = None
    generated_tokens_before_eos: Optional[Tuple[int, ...]] = None
    stopped_token_id: Optional[int] = None


@dataclass(frozen=True)
class PackedDetokBatch:
    """Single-enqueue step payload handed from the TPU thread to the background detokenizer."""

    entries: Tuple[PackedDetokEntry, ...]
