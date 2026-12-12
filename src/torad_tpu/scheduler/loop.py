# cython: annotation_typing=False
"""Coordinate admission, prefill and decode on a single device-dispatch thread.

Only this loop mutates the live request lists. HTTP observes a SchedulerStatus
sample and receives tokens via scheduler.stream. The detokenizer consumes packed
batches independently, so text parsing cannot delay device dispatch.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from dataclasses import dataclass, field
import math
import os
import queue
import sys
import threading
import time
from typing import AbstractSet, Any, Callable, Iterable, Optional, Sequence, Tuple
import uuid
import weakref

from torad_tpu.scheduler import prefill
from torad_tpu.scheduler.decode import pack_decode_step, partition_decode_by_page_budget
from torad_tpu.scheduler.detokenizer import Detokenizer
from torad_tpu.scheduler.prefix import find_peer_shared_prefix_page, select_prefix_leaders
from torad_tpu.scheduler.tokens import (
    IncrementalTokenizerDecoder,
    STOP_TOKEN_STRINGS,
    resolve_stop_token_ids,
    resolve_tokenizer_special_ids,
)
from torad_tpu.scheduler.stream import AsyncTokenStream, DualAsyncQueue, _AsyncOutQueue, aget_stream_item
from torad_tpu.scheduler.requests import (
    PackedDecodeStepMeta,
    PackedDetokBatch,
    PackedDetokEntry,
    _ActiveDecode,
    _PendingRequest,
    _PrefillJob,
    _finish_req_once,
    _req_vtc_key,
)
from torad_tpu.cache.paging.sizing import (
    DSPARK_SWA_RING_SIZE_DEFAULT,
    SWA_RING_SIZE_DEFAULT,
    compute_v3_hbm_kv_budget,
    recommend_global_kv_pages,
)
from torad_tpu.config.engine import DEFAULT_MAX_BATCH_SIZE
from torad_tpu.engine.interface import Engine
from torad_tpu.scheduler.interface import SchedulerStatus
from torad_tpu.kernels.attention.dispatch import BLOCKSPEC_PAGE_SIZE
from torad_tpu.models.inkling2_small.chat import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_TOOL_JSON,
    END_MESSAGE,
    END_SAMPLING,
    ENDOFTEXT,
    Inkling2StreamParser,
    MSG_MODEL,
    ParsedDelta,
)
from torad_tpu.scheduler.policy.budget import (
    detect_trailing_token_loop,
)
from torad_tpu.scheduler.fairness import (
    BatchAwareDraftControllerV3,
    VirtualTokenCounterSchedulerV3,
)
from torad_tpu.scheduler.admission import (
    page_counts,
    KVPagePoolExhausted,
    PrefixAwareAdmissionControllerV3,
    compute_rolling_prefill_reserved_pages,
    decompose_engine_page_pool_v3,
    engine_tracks_kv_pages_v3,
    estimate_cold_prefill_tokens_v3,
    partition_batch_by_sampling_regime_v3,
)
from torad_tpu.scheduler.policy.shaping import derive_session_lineage_key
from torad_tpu.scheduler.interleave import (
    DEFAULT_FAST_COLD_TOKENS_THRESHOLD,
    DEFAULT_HEAVY_AGING_TAU_S,
    DEFAULT_HEAVY_MAX_WAIT_S,
    DEFAULT_MAX_HOL_SKIPS,
    DEFAULT_MAX_JOB_CHUNK_WAIT_S,
    DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD,
    PrefillPassSelection,
    PrefillStormGuard,
    choose_prefill_pass_indices,
    compute_cold_burst_heavy_prefill_cap,
    filter_two_lane_admission_indices,
)
from torad_tpu.cache.prefix.pages import compute_page_hashes
from torad_tpu.observability.slo import format_dspark_split_key
from torad_tpu.engine.compilation.shapes import decode_batch_bucket, decode_sampling_mode
from torad_tpu.engine.pipeline import (
    AsyncDecodePipelineController,
    MaterializedDecodeStep,
)
from torad_tpu.models.inkling2_small.config import HEAD_DIM, HIDDEN_SIZE


MAX_DECODE_PAGE_DEFERRALS = 8
DEFAULT_REQUEST_MAX_WAIT_S = 30.0
DEADLINE_EXPIRED = "deadline_already_expired"


class AsyncLiveTPUv3Scheduler:
    """Zero-bubble continuous-batching TPU v3 scheduler with off-thread detokenization.

    The scheduler owns request queues and the active set. Off-thread decoding removes:
      - `loop.run_in_executor` per-token thread wakeups (via `_AsyncOutQueue.aget()`),
      - per-request `tokenizer.get_vocab()` 201K-entry dictionary copies, and
      - the 2-6 ms synchronous host detokenization/parsing bubble between TPU steps.
    """

    def __init__(
        self,
        engine: Engine,
        tokenizer: Any,
        *,
        use_dspark: bool = True,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
        prefill_token_budget: Optional[int] = None,
        active_prefill_token_budget: Optional[int] = None,
        idle_prefill_token_budget: Optional[int] = None,
        active_decode_steps_per_prefill: int = 4,
        hang_watchdog: Any = None,
        max_wait_s: float = DEFAULT_REQUEST_MAX_WAIT_S,
        detokenizer_type: type[Detokenizer] = Detokenizer,
    ) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.use_dspark = bool(use_dspark and (getattr(engine, "dspark_weights", None) is not None))
        engine_cap = int(getattr(engine, "max_slots", max_batch_size))
        self.max_batch_size = max(1, min(int(max_batch_size), engine_cap))
        if prefill_token_budget is None:
            self.prefill_token_budget = 2048
            self.active_prefill_token_budget = (
                max(1, int(active_prefill_token_budget))
                if active_prefill_token_budget is not None
                else 512
            )
        else:
            self.prefill_token_budget = max(1, int(prefill_token_budget))
            self.active_prefill_token_budget = (
                max(1, int(active_prefill_token_budget))
                if active_prefill_token_budget is not None
                else self.prefill_token_budget
            )
        self.idle_prefill_token_budget = (
            max(self.active_prefill_token_budget, int(idle_prefill_token_budget))
            if idle_prefill_token_budget is not None
            else max(self.active_prefill_token_budget, 2048)
        )
        self.backlog_prefill_token_budget = min(
            self.idle_prefill_token_budget,
            max(self.active_prefill_token_budget, self.prefill_token_budget),
        )
        self.active_decode_steps_per_prefill = max(1, int(active_decode_steps_per_prefill))
        self._decode_steps_since_prefill: int = 0
        self._prefill_accepts_max_chunk: bool = False
        pf_fn = getattr(engine, "prefill_one_chunk", None)
        if pf_fn is not None:
            try:
                import inspect as _inspect

                sig = _inspect.signature(pf_fn)
                self._prefill_accepts_max_chunk = "max_chunk_tokens" in sig.parameters
            except (TypeError, ValueError):
                self._prefill_accepts_max_chunk = False
        self._begin_prefill_accepts_tenant: bool = False
        self._begin_prefill_accepts_hashes: bool = False
        self._begin_prefill_accepts_vision_spans: bool = False
        bp_fn = getattr(engine, "begin_prefill", None)
        if bp_fn is not None:
            try:
                import inspect as _inspect_bp

                bp_params = _inspect_bp.signature(bp_fn).parameters
                self._begin_prefill_accepts_tenant = "tenant_id" in bp_params
                self._begin_prefill_accepts_hashes = "precomputed_hashes" in bp_params
                self._begin_prefill_accepts_vision_spans = "vision_spans" in bp_params
            except (TypeError, ValueError):
                self._begin_prefill_accepts_tenant = False
                self._begin_prefill_accepts_hashes = False
                self._begin_prefill_accepts_vision_spans = False
        self._deferred_heavy_req_ids: set[str] = set()

        # Precompute stop & thinking boundary token IDs ONCE at scheduler init (0 `get_vocab()` calls per request!)
        (
            self._stop_token_ids,
            self._thinking_token_id,
            self._end_message_token_id,
            self._control_token_ids,
        ) = resolve_tokenizer_special_ids(tokenizer)
        self._has_full_control_vocab: bool = (
            bool(self._stop_token_ids)
            and (len(self._control_token_ids - self._stop_token_ids) >= 5)
        )
        self.forced_thinking_closes: dict[str, int] = {"loop": 0, "cliff": 0}

        self._inbox: "queue.SimpleQueue[Optional[_PendingRequest]]" = queue.SimpleQueue()
        self._detok_queue: "queue.SimpleQueue[Optional[PackedDetokBatch]]" = queue.SimpleQueue()
        self._pending: "deque[_PendingRequest]" = deque()
        # Monotonic capacity-change counter: admission retries anything paused
        # only after this advances (reclaim / close / pause) or a new request arrives.
        self._capacity_wake_seq: int = 0
        self._admission_paused_seq: Optional[int] = None
        self._paused_admission_sig: Optional[Tuple[int, ...]] = None
        self._paused_age_epoch: int = 0
        self._prefilling: "deque[_PrefillJob]" = deque()
        self._requests: dict[str, _PendingRequest] = {}
        self._finished_accounting_lock = threading.Lock()
        self._finished_accounting: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._dspark_split_lock = threading.Lock()
        self._dspark_split_totals: dict[str, list[int]] = {}
        self._submit_lock = threading.Lock()
        self.max_wait_s = float(max_wait_s)
        self._active: list[_ActiveDecode] = []
        self._stop_ev = threading.Event()
        self._admission_ctrl = PrefixAwareAdmissionControllerV3(
            max_hol_skips=8, page_size=BLOCKSPEC_PAGE_SIZE
        )
        self._vtc = VirtualTokenCounterSchedulerV3()
        _eng_dd = int(getattr(engine, "draft_depth", 7) or 0)
        _init_dk = _eng_dd if _eng_dd in BatchAwareDraftControllerV3.DRAFT_CHOICES else 7
        self._draft_ctrl = BatchAwareDraftControllerV3(initial_draft_k=_init_dk)
        self._close_accepts_commit_turn: bool = False
        close_fn = getattr(engine, "close_session", None)
        if close_fn is not None:
            try:
                import inspect as _inspect_close

                self._close_accepts_commit_turn = (
                    "commit_turn" in _inspect_close.signature(close_fn).parameters
                )
            except (TypeError, ValueError):
                self._close_accepts_commit_turn = False
        self._supports_async_pipeline: bool = all(
            callable(getattr(engine, attr, None))
            for attr in (
                "submit_plain_step",
                "submit_plain_step_from_meta",
                "commit_plain_materialized",
                "submit_dspark_step",
                "submit_dspark_step_from_meta",
                "commit_dspark_materialized",
            )
        )
        self._engine_stop_token_ids: frozenset[int] = frozenset(
            int(t) for t in (getattr(engine, "stop_token_ids", ()) or ())
        )
        def _fn_accepts_kw(fn: Any, kw_name: str) -> bool:
            if not callable(fn):
                return False
            try:
                import inspect as _inspect_kw
                sig_p = _inspect_kw.signature(fn).parameters
                return kw_name in sig_p or any(
                    p.kind == _inspect_kw.Parameter.VAR_KEYWORD for p in sig_p.values()
                )
            except (TypeError, ValueError):
                return False

        self._submit_dspark_accepts_ignore_eos: bool = _fn_accepts_kw(
            getattr(engine, "submit_dspark_step", None), "ignore_eos"
        )
        self._submit_plain_accepts_ignore_eos: bool = _fn_accepts_kw(
            getattr(engine, "submit_plain_step", None), "ignore_eos"
        )
        self._decode_dspark_accepts_ignore_eos: bool = _fn_accepts_kw(
            getattr(engine, "decode_step_dspark", None), "ignore_eos"
        )
        self._decode_plain_accepts_ignore_eos: bool = _fn_accepts_kw(
            getattr(engine, "decode_step_plain", None), "ignore_eos"
        )
        self._pipeline = AsyncDecodePipelineController(
            page_size=BLOCKSPEC_PAGE_SIZE,
            close_session_fn=self._try_close_engine_session,
        )
        from torad_tpu.scheduler.policy.chunking import (
            RooflineChunkedPrefillPlannerV3,
        )
        from torad_tpu.scheduler.disconnect import (
            DisconnectSalvageCoordinatorV3,
        )
        from torad_tpu.scheduler.preemption import LivePreemptionCoordinatorV3
        from torad_tpu.scheduler.control import (
            ClosedLoopServingGovernorV3,
            ControlTickInputsV3,
        )
        from torad_tpu.cache.prefix.replay import (
            BackgroundPrefixPinReplayerV3,
        )

        self._preemptor = LivePreemptionCoordinatorV3(
            page_size=BLOCKSPEC_PAGE_SIZE,
            max_preempts_per_request=8,
        )
        self._storm_guard = PrefillStormGuard(
            min_decode_steps_per_prefill=self.active_decode_steps_per_prefill,
        )
        # Pending async prefill slice awaiting TPU completion on the next materialized decode step:
        # (dispatch_started_ts, host_returned_ts, obs_bucket, obs_prefix_pos, obs_batch_size, while_decode_active)
        self._pending_async_prefill: Optional[Tuple[float, float, int, int, int, bool]] = None
        self._prefill_planner = RooflineChunkedPrefillPlannerV3(page_size=BLOCKSPEC_PAGE_SIZE)
        self._prefix_replayer = BackgroundPrefixPinReplayerV3(page_size=BLOCKSPEC_PAGE_SIZE)
        self._disconnect_reclaimer = DisconnectSalvageCoordinatorV3(page_size=BLOCKSPEC_PAGE_SIZE)
        self._closed_loop_governor = ClosedLoopServingGovernorV3(
            quest_controller=getattr(engine, "adaptive_quest_ctrl", None),
            memory_governor=getattr(engine, "memory_governor", None),
            dspark_guard=getattr(engine, "dspark_speedup_guard", None),
            base_max_batch_size=self.max_batch_size,
        )
        if hasattr(self._closed_loop_governor, "attach_inputs_provider"):
            self._closed_loop_governor.attach_inputs_provider(
                lambda: ControlTickInputsV3(
                    active_decode_count=len(self._active),
                    pending_prefill_count=len(self._prefilling) + len(self._pending),
                    recent_max_itl_ms=float(self.last_host_post_step_us / 1000.0),
                )
            )
        self._autopin_queue: "queue.SimpleQueue[Tuple[list[int], str]]" = queue.SimpleQueue()
        self.decode_steps_dispatched: int = 0
        self.decode_page_deferrals: int = 0
        self.last_host_post_step_us: float = 0.0
        self._hang_watchdog: Any = None
        self._watchdog_beat_fn: Any = None

        detokenizer = detokenizer_type(
            self._detok_queue, self._stop_token_ids, self._control_token_ids, self._has_full_control_vocab
        )
        self._detok_thread = threading.Thread(
            target=detokenizer.run, name="tpu-v3-detokenizer", daemon=True
        )
        self._thread = threading.Thread(
            target=self._run_loop, name="tpu-v3-scheduler", daemon=True
        )
        if hang_watchdog is not None:
            self.attach_watchdog(hang_watchdog)
        self._detok_thread.start()
        self._thread.start()

    def attach_watchdog(self, watchdog: Any) -> None:
        """Attach a duck-typed scheduler heartbeat sink, or detach it with None."""
        self._hang_watchdog = watchdog
        beat_fn = getattr(watchdog, "heartbeat", None) if watchdog is not None else None
        self._watchdog_beat_fn = beat_fn if callable(beat_fn) else None
        if watchdog is not None:
            bind_fn = getattr(watchdog, "bind_scheduler", None)
            if callable(bind_fn):
                bind_fn(self)

    @property
    def hang_watchdog(self) -> Any:
        return self._hang_watchdog

    supports_admission_wait = True

    def status(self) -> SchedulerStatus:
        """Sample host counters without locking the scheduler or calling into JAX."""
        return SchedulerStatus(
            alive=self._thread.is_alive(),
            active=len(self._active),
            prefilling=len(self._prefilling),
            pending=len(self._pending),
            incoming=self._inbox.qsize(),
            paused=len(self._preemptor.paused_sessions),
            in_flight=self._pipeline.has_in_flight,
            detokenizer_alive=self._detok_thread.is_alive(),
            stopping=self._stop_ev.is_set(),
            compiling=bool(getattr(self.engine, "compiling", False)),
        )

    def _watchdog_active_work(self) -> int:
        return (
            len(self._active)
            + len(self._prefilling)
            + len(self._pending)
            + len(self._preemptor.paused_sessions)
            + (1 if self._pipeline.has_in_flight else 0)
        )

    def oldest_request_progress(self) -> Optional[dict[str, Any]]:
        """Sample request age off the hot path, without taking the engine lock."""
        active = [req for req in self._requests.copy().values() if req.state != "terminal"]
        oldest = min(active, key=lambda req: req.last_progress_at, default=None)
        if oldest is None:
            return None
        last_progress = oldest.last_progress_at
        return {
            "request_id": oldest.req_id,
            "state": oldest.state,
            "last_progress_at": last_progress,
            "stall_seconds": max(0.0, time.perf_counter() - last_progress),
        }

    def _store_finished_accounting(self, req_id: str, acct: dict[str, Any]) -> None:
        with self._finished_accounting_lock:
            self._finished_accounting[req_id] = acct
            self._finished_accounting.move_to_end(req_id)
            while len(self._finished_accounting) > 4096:
                self._finished_accounting.popitem(last=False)

    def pop_request_accounting(self, req_id: str) -> Optional[dict[str, Any]]:
        """Return and remove the finalized accounting record for ``req_id``, or live snapshot if still active."""
        rid = str(req_id)
        with self._finished_accounting_lock:
            acct = self._finished_accounting.pop(rid, None)
        if acct is not None:
            return acct
        req = self._requests.get(rid)
        if req is not None:
            return req.accounting_snapshot()
        return None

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

    def _beat_watchdog(
        self,
        phase: Optional[str] = None,
        *,
        active_work: Optional[int] = None,
        prefill_step: bool = False,
        decode_step: bool = False,
        loop_tick: bool = False,
    ) -> None:
        beat_fn = self._watchdog_beat_fn
        if beat_fn is None:
            return
        beat_fn(
            phase,
            active_work=self._watchdog_active_work() if active_work is None else active_work,
            prefill_step=prefill_step,
            decode_step=decode_step,
            loop_tick=loop_tick,
        )

    def stop(self, timeout: Optional[float] = 2.0) -> None:
        with self._submit_lock:
            self._stop_ev.set()
            self._inbox.put(None)
        deadline = None if timeout is None else time.monotonic() + timeout
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        if self._detok_thread.is_alive():
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            self._detok_thread.join(timeout=remaining)

    def submit(
        self,
        prompt_tokens: list[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop_strings: Tuple[str, ...] = (),
        loop: Optional[asyncio.AbstractEventLoop] = None,
        cancelled: Optional[threading.Event] = None,
        tenant_id: str = "default",
        prefill_viability_check: Optional[Callable[[int], Optional[str]]] = None,
        background: bool = False,
        ignore_eos: bool = False,
        vision_spans: Tuple[Tuple[int, int, Any], ...] = (),
        precomputed_page_hashes: Optional[Tuple[bytes, ...]] = None,
        deadline_at: Optional[float] = None,
        deadline_monotonic: Optional[float] = None,
    ) -> Tuple[str, _AsyncOutQueue]:
        """Submit with an optional absolute deadline on the perf_counter clock."""
        received_at = time.perf_counter()
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
        clean_stops = tuple(s for s in stop_strings if s)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        q = _AsyncOutQueue(loop=loop)
        if precomputed_page_hashes is not None:
            pre_hashes: Tuple[bytes, ...] = tuple(precomputed_page_hashes)
        else:
            pc = getattr(self.engine, "prefix_cache", None)
            ps = int(getattr(pc, "page_size", BLOCKSPEC_PAGE_SIZE) or BLOCKSPEC_PAGE_SIZE)
            pre_hashes = (
                tuple(compute_page_hashes(prompt_tokens, page_size=ps))
                if (pc is not None and ps > 0 and len(prompt_tokens) >= ps)
                else ()
            )
        req = _PendingRequest(
            req_id=req_id,
            prompt_tokens=prompt_tokens,
            max_tokens=max(1, int(max_tokens)),
            temperature=float(temperature),
            top_p=float(top_p),
            stop_strings=clean_stops,
            out_queue=q,
            loop=loop,
            tenant_id=str(tenant_id or "default"),
            created_at=received_at,
            cancelled=cancelled or threading.Event(),
            prefill_viability_check=prefill_viability_check,
            page_hashes=pre_hashes,
            vision_spans=tuple(vision_spans),
            background=bool(background),
            ignore_eos=bool(ignore_eos),
            deadline_monotonic=(float(deadline_monotonic) if deadline_monotonic is not None else None),
        )
        if deadline_at is not None:
            req.deadline_at = min(req.deadline_at, float(deadline_at))
        if deadline_monotonic is not None:
            rem_mono = float(deadline_monotonic) - time.monotonic()
            req.deadline_at = min(req.deadline_at, received_at + rem_mono)
        with self._submit_lock:
            req._on_finish_accounting = self._store_finished_accounting
            if self._stop_ev.is_set():
                req.finish_once({"error": "scheduler stopped", "error_code": "scheduler_stopped"})
            else:
                req._on_finish = lambda rid, _r=self._requests: _r.pop(rid, None)
                self._requests[req_id] = req
                self._inbox.put(req)
        return req_id, q

    def enqueue_auto_pin(self, token_ids: list[int], *, name: str = "auto-system") -> None:
        """Thread-safely queue a recurring system+tools prefix to be pinned on the TPU thread."""
        if token_ids:
            self._autopin_queue.put((list(token_ids), str(name)))
            self._prefix_replayer.enqueue(str(name), token_ids)

    def preemption_stats(self) -> dict[str, int]:
        """Return live mid-decode preemption & resume counters."""
        return self._preemptor.stats()

    def prefill_storm_stats(self) -> dict[str, float | int]:
        """Return wall-time prefill pacing, two-lane admission, and decode page-deferral counters."""
        out = dict(self._storm_guard.stats())
        out["decode_page_deferrals"] = int(getattr(self, "decode_page_deferrals", 0))
        return out

    def prefill_planner_stats(self) -> dict[str, Any]:
        """Return roofline chunked-prefill & singleflight leader/follower counters."""
        return self._prefill_planner.stats()

    def prefix_replayer_stats(self) -> dict[str, Any]:
        """Return zero-interference background prefix-pin replay counters."""
        return self._prefix_replayer.stats()

    def disconnect_reclaimer_stats(self) -> dict[str, int]:
        """Return client-disconnect queue pruning & partial-turn KV salvage counters."""
        return self._disconnect_reclaimer.stats()

    def closed_loop_governor_stats(self) -> dict[str, Any]:
        """Return unified closed-loop SLO/memory/Quest/DSpark arbiter counters."""
        return self._closed_loop_governor.stats()

    def metrics_snapshot(self) -> dict[str, Any]:
        """Return lock-free scheduler & per-batch-bucket DSpark telemetry snapshot."""
        snap: dict[str, Any] = {
            "active_decode_sessions": len(self._active),
            "prefilling_sessions": len(self._prefilling),
            "pending_requests": len(self._pending),
            "decode_steps_dispatched": self.decode_steps_dispatched,
            "last_host_post_step_us": round(self.last_host_post_step_us, 2),
            "prefill_storm_guard": self.prefill_storm_stats(),
            "prefill_planner": self.prefill_planner_stats(),
            "preemption": self.preemption_stats(),
        }
        bstats_fn = getattr(self.engine, "dspark_bucket_stats", None)
        if callable(bstats_fn):
            snap["dspark_bucket_stats"] = bstats_fn()
        snap["dspark_split_totals"] = self.dspark_split_totals()
        snap["forced_thinking_closes"] = dict(self.forced_thinking_closes)
        return snap

    def _drain_autopin_queue(self) -> None:
        """Execute at most one queued system-prefix pin ONLY when the replica is completely idle."""
        if (
            self._autopin_queue.empty()
            or self._pipeline.has_in_flight
            or self._active
            or self._prefilling
            or self._pending
        ):
            return
        pin_fn = getattr(self.engine, "pin_system_prompt_tokens", None)
        if not callable(pin_fn):
            while not self._autopin_queue.empty():
                try:
                    self._autopin_queue.get_nowait()
                except queue.Empty:
                    break
            return
        try:
            toks, name = self._autopin_queue.get_nowait()
        except queue.Empty:
            return
        if self._watchdog_beat_fn is not None:
            self._beat_watchdog("offload", active_work=max(1, self._watchdog_active_work()))
        try:
            pin_fn(toks, name=name)
            replayer = getattr(self, "_prefix_replayer", None)
            if replayer is not None:
                pinned_tuple = tuple(toks)
                replayer.step_once(
                    open_replay_fn=lambda _sid, _t: len(_t),
                    advance_chunk_fn=lambda _sid, _b: 0,
                    finalize_pin_fn=lambda _sid, _n, _t: None,
                    abort_replay_fn=lambda _sid: None,
                    is_already_pinned_fn=lambda cand, _pt=pinned_tuple: cand == _pt,
                )
        except Exception as exc:
            print(
                f"[tpu-v3-scheduler] Auto-pin {name!r} skipped: {exc}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            if self._watchdog_beat_fn is not None:
                active_work = self._watchdog_active_work()
                self._beat_watchdog("idle" if active_work == 0 else None, active_work=active_work)


    # ------------------------------------------------------------------
    # Hot TPU Scheduler Thread Helpers (O(1) Integer Checks Only!)
    # ------------------------------------------------------------------
    def _note_capacity_wake(self) -> None:
        self._capacity_wake_seq = int(getattr(self, "_capacity_wake_seq", 0)) + 1

    @property
    def _pending_admission_paused(self) -> bool:
        return getattr(self, "_admission_paused_seq", None) is not None

    @_pending_admission_paused.setter
    def _pending_admission_paused(self, paused: bool) -> None:
        if paused:
            cur_seq = int(getattr(self, "_capacity_wake_seq", 0))
            self._capacity_wake_seq = cur_seq
            self._admission_paused_seq = cur_seq
        else:
            self._admission_paused_seq = None
            self._paused_admission_sig = None
            self._paused_age_epoch = 0

    def _close_engine_session(self, session_id: str, *, commit_turn: bool = True) -> None:
        if getattr(self, "_close_accepts_commit_turn", False):
            self.engine.close_session(session_id, commit_turn=commit_turn)
        else:
            self.engine.close_session(session_id)
        self._note_capacity_wake()

    def _abort_engine_session(self, session_id: str) -> None:
        self._try_close_engine_session(session_id, commit_turn=False)

    def _try_close_engine_session(self, session_id: str, *, commit_turn: bool) -> None:
        try:
            self._close_engine_session(session_id, commit_turn=commit_turn)
        except Exception as exc:
            print(f"[tpu-v3-scheduler] Session {session_id} close error: {exc}", file=sys.stderr)

    def _reset_pipeline_after_error(self) -> None:
        try:
            self._pipeline.abort()
        except Exception as exc:
            print(f"[tpu-v3-scheduler] Async pipeline drain error: {exc}", file=sys.stderr)
        finally:
            self._pending_async_prefill = None
            self._pipeline = AsyncDecodePipelineController(
                page_size=BLOCKSPEC_PAGE_SIZE,
                close_session_fn=self._try_close_engine_session,
            )

    @staticmethod
    def _notify_unadmitted(req: _PendingRequest) -> None:
        if req.prefill_viability_check is not None:
            try:
                req.prefill_viability_check(-1)
            except Exception:
                pass

    def _fail_unstarted_request(
        self, req: _PendingRequest, session_id: Optional[str], exc: Exception
    ) -> None:
        if session_id is not None:
            self._abort_engine_session(session_id)
        self._notify_unadmitted(req)
        _finish_req_once(req, {"error": str(exc)})

    def _reject_prefill_deadline(
        self, req: _PendingRequest, session_id: Optional[str], reason: str
    ) -> None:
        if session_id is not None:
            park_fn = getattr(self.engine, "park_incomplete_prefill_to_host", None)
            sess_map = getattr(self.engine, "sessions", None)
            sess = sess_map.get(session_id) if isinstance(sess_map, dict) else None
            pf_pos = int(getattr(sess, "prefill_pos", 0) or 0) if sess is not None else 0
            if callable(park_fn) and pf_pos >= BLOCKSPEC_PAGE_SIZE:
                try:
                    park_fn(session_id)
                    self._note_capacity_wake()
                except Exception:
                    self._abort_engine_session(session_id)
            else:
                self._abort_engine_session(session_id)
        self._notify_unadmitted(req)
        _finish_req_once(
            req,
            {"error": "Request deadline exceeded.", "error_code": reason, "http_status": 504},
        )

    def _check_admitted_deadline(
        self, req: _PendingRequest, session_id: Optional[str]
    ) -> bool:
        """Verify deadline has not literally passed and resolve any stream admission future.

        Never rejects on heuristic `cold_toks` estimates: only rejects when the absolute
        deadline has already expired (`time.monotonic() >= deadline_monotonic` or
        `time.perf_counter() >= deadline_at`, or `prefill_viability_check(0)` reports an
        already-expired budget), while always resolving any awaiting `admitted_fut`.
        """
        dl_mono = getattr(req, "deadline_monotonic", None)
        if dl_mono is not None and time.monotonic() >= float(dl_mono):
            self._reject_prefill_deadline(req, session_id, DEADLINE_EXPIRED)
            return False
        dl_at = getattr(req, "deadline_at", None)
        if dl_at is not None and time.perf_counter() >= float(dl_at):
            self._reject_prefill_deadline(req, session_id, DEADLINE_EXPIRED)
            return False
        if req.prefill_viability_check is not None:
            if getattr(req, "vtc_prefill_charged", False):
                self._notify_unadmitted(req)
                return True
            reject_reason = req.prefill_viability_check(0)
            if reject_reason is not None:
                if reject_reason == "insufficient_budget_for_prefill":
                    self._notify_unadmitted(req)
                else:
                    self._reject_prefill_deadline(req, session_id, reject_reason)
                    return False
        return True

    @staticmethod
    def _is_req_deadline_expired(req: Any, now_perf: float, now_mono: float) -> bool:
        if now_perf >= float(getattr(req, "deadline_at", float("inf"))):
            return True
        dl_mono = getattr(req, "deadline_monotonic", None)
        return dl_mono is not None and now_mono >= float(dl_mono)

    def _expire_deadline_requests(self) -> None:
        now = time.perf_counter()
        now_mono = time.monotonic()
        for req in tuple(self._pending):
            if self._is_req_deadline_expired(req, now, now_mono):
                self._pending.remove(req)
                self._note_capacity_wake()
                self._reject_prefill_deadline(req, None, DEADLINE_EXPIRED)
        for job in tuple(self._prefilling):
            if self._is_req_deadline_expired(job.req, now, now_mono):
                self._prefilling.remove(job)
                self._reject_prefill_deadline(job.req, job.session_id, DEADLINE_EXPIRED)
        for paused in list(self._preemptor.paused_sessions):
            if self._is_req_deadline_expired(paused.req, now, now_mono):
                payload = {
                    "error": "Request deadline exceeded.",
                    "error_code": DEADLINE_EXPIRED,
                    "http_status": 504,
                }
                _finish_req_once(paused.req, payload)
                self._discard_paused(paused.session_id)

    def _discard_paused(self, session_id: str) -> None:
        try:
            if self._preemptor.discard_paused(self.engine, session_id):
                self._note_capacity_wake()
        except Exception as exc:
            print(f"[tpu-v3-scheduler] Paused session {session_id} cleanup error: {exc}", file=sys.stderr)

    def _wait_for_work(self) -> None:
        # Reclaims and client cancellation don't push to the inbox. Give them a
        # bounded observation interval, shortened for the nearest request deadline.
        if self._stop_ev.is_set():
            return
        now = time.perf_counter()
        wait = min((r.deadline_at - now for r in self._requests.copy().values()), default=0.05)
        try:
            req = self._inbox.get(timeout=max(0.0, min(0.05, wait)))
        except queue.Empty:
            return
        if req is not None:
            self._accept_pending(req)

    def _waiting_rank(self, req: _PendingRequest, now: float) -> tuple:
        rec = getattr(req, "received_at", getattr(req, "created_at", now))
        if now - rec >= self.max_wait_s:
            return (0, rec)
        vkey = _req_vtc_key(req)
        return (1, getattr(req, "background", False), self._vtc.virtual_time(vkey), rec)

    def _can_admit_pages(self, prompt_len: int) -> bool:
        free_pages = getattr(self.engine, "free_page_count", None)
        if free_pages is None:
            return True
        need_pages = (prompt_len + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        if not self._active and not self._prefilling:
            return True
        return int(free_pages) >= need_pages + len(self._active)

    def _paused_is_ahead_of_pending(self) -> bool:
        """A paused stream resumes before any waiting request it outranks (or once paused >= 5.0s)."""
        if not self._pending:
            return True
        pick = self._preemptor.next_to_resume(self._vtc)
        if pick is None:
            return False
        is_starved_fn = getattr(self._preemptor, "is_starved", None)
        if callable(is_starved_fn) and bool(is_starved_fn(pick)):
            return True
        now = time.perf_counter()
        return self._waiting_rank(pick.req, now) <= min(self._waiting_rank(r, now) for r in self._pending)

    def _suspend_decode_to_host(self, act: _ActiveDecode, *, page_pressure: bool = False) -> None:
        self._beat_watchdog("offload")
        act.consecutive_page_deferrals = 0
        try:
            self._preemptor.suspend_active_decode(
                self.engine, act, vtc=self._vtc, page_pressure=page_pressure
            )
        except TypeError:
            self._preemptor.suspend_active_decode(self.engine, act, vtc=self._vtc)
        req = getattr(act, "req", None)
        tr_fn = getattr(req, "transition", None) or getattr(req, "transition_state", None)
        if callable(tr_fn):
            tr_fn("paused")
        self._note_capacity_wake()

    def _set_aside_page_starved(
        self,
        group: Sequence[_ActiveDecode],
        starved: Sequence[str],
        still_active: list[_ActiveDecode],
        detok_entries: list[PackedDetokEntry],
    ) -> None:
        """Pause sessions that found no free KV page, breaking multi-decode deadlocks cleanly.

        When >=2 growing decodes hit `KVPagePoolExhausted` simultaneously on a full pool,
        suspending all of them causes both to resume and collide again. Instead, keep the
        lowest-VTC / furthest-along decode active and swap its peer(s) to Host DDR5 so the
        survivor immediately gets the freed pages and finishes its turn.
        """
        starved_ids = set(starved)
        non_starved: list[_ActiveDecode] = []
        starved_acts: list[_ActiveDecode] = []
        for act in group:
            if act.finished:
                continue
            if act.session_id in starved_ids:
                starved_acts.append(act)
            else:
                non_starved.append(act)

        still_active.extend(non_starved)
        if not starved_acts:
            return

        # If a single starved decode is competing with a larger / higher-VTC non-starved decode
        # with zero prefill reservation, swap the larger peer once deferrals/starvation accumulate.
        res_fn = getattr(self.engine, "reserved_prefill_pages", None)
        reserved_pf = int(res_fn() or 0) if callable(res_fn) else 0
        sel_fn = getattr(self._preemptor, "select_page_pressure_victims", None)
        if (
            len(starved_acts) == 1
            and non_starved
            and reserved_pf <= 0
            and getattr(self.engine, "tiered_kv", None) is not None
            and callable(sel_fn)
            and (
                int(getattr(starved_acts[0], "consecutive_page_deferrals", 0)) >= 4
                or int(getattr(starved_acts[0], "preempt_count", 0)) >= 1
            )
        ):
            s_act = starved_acts[0]
            peer_vics = sel_fn(
                non_starved,
                needed_pages=2,
                engine=self.engine,
                vtc=self._vtc,
                exclude_session_ids={s_act.session_id},
                require_more_pages_or_vtc_than=s_act,
                emergency=True,
            )
            if peer_vics:
                vic = peer_vics[0]
                try:
                    self._suspend_decode_to_host(vic, page_pressure=True)
                    still_active[:] = [a for a in still_active if a.session_id != vic.session_id]
                    s_act.consecutive_page_deferrals = 0
                    still_active.append(s_act)
                    return
                except Exception:
                    pass

        # Deadlock breaker for >=2 simultaneously starved growing decodes: keep 1 survivor active
        # as long as suspending its peer(s) frees >= 1 unreserved HBM page!
        survivor: Optional[_ActiveDecode] = None
        if len(starved_acts) >= 2 and engine_tracks_kv_pages_v3(self.engine):
            def _surv_key(a: _ActiveDecode) -> tuple[float, int, str]:
                v = (
                    float(self._vtc.virtual_time(_req_vtc_key(a.req)))
                    if getattr(self, "_vtc", None) is not None
                    else 0.0
                )
                return (v, -int(getattr(a, "tpu_emitted_tokens", 0)), a.session_id)

            survivor = min(starved_acts, key=_surv_key)

        victims_to_pause = [a for a in starved_acts if a is not survivor]
        for act in victims_to_pause:
            try:
                self._suspend_decode_to_host(act, page_pressure=(survivor is not None))
            except Exception as exc:
                self._abort_engine_session(act.session_id)
                detok_entries.append(
                    PackedDetokEntry(act=act, token_ids=(), error_message=f"KV cache is full: {exc}")
                )

        if survivor is not None:
            free_unp, evict_c = decompose_engine_page_pool_v3(self.engine)
            cur_res = int(res_fn() or 0) if callable(res_fn) else 0
            if (free_unp + evict_c) > cur_res:
                survivor.consecutive_page_deferrals = 0
                still_active.append(survivor)
            else:
                try:
                    self._suspend_decode_to_host(survivor, page_pressure=False)
                except Exception as exc:
                    self._abort_engine_session(survivor.session_id)
                    detok_entries.append(
                        PackedDetokEntry(
                            act=survivor, token_ids=(), error_message=f"KV cache is full: {exc}"
                        )
                    )

    def _accept_pending(self, req: _PendingRequest) -> None:
        """Queue a new request, first lifting its tenant's virtual time if it was idle.

        Without the lift an idle or never-seen tenant keeps a low counter and jumps
        ahead of (and preempts) every busy tenant until it has used as much as they
        have over their whole lifetime.
        """
        busy = {_req_vtc_key(r) for r in self._pending}
        busy.update(_req_vtc_key(a.req) for a in self._active)
        busy.update(_req_vtc_key(j.req) for j in self._prefilling)
        busy.update(_req_vtc_key(p.req) if hasattr(p, "req") else p.tenant_id for p in self._preemptor.paused_sessions)
        rk = _req_vtc_key(req)
        if rk not in busy:
            self._vtc.lift_on_arrival(rk, busy)
        self._pending.append(req)
        self._note_capacity_wake()

    def _drain_inbox(self) -> None:
        while not self._inbox.empty():
            try:
                item = self._inbox.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                self._accept_pending(item)

    def _filter_shared_prefix_singleflight(
        self,
        admitted_idx: list[int],
        pending_list: Sequence[_PendingRequest],
        cold_by_idx: dict[int, int],
        warm_thresh: int,
        *,
        dedup_within_batch: bool = True,
    ) -> tuple[list[int], int]:
        return select_prefix_leaders(
            self.engine, self._prefilling,
            admitted_idx, pending_list, cold_by_idx, warm_thresh,
            dedup_within_batch=dedup_within_batch,
        )

    def _call_begin_prefill(self, sid: str, req: _PendingRequest) -> Any:
        kw: dict[str, Any] = {}
        if self._begin_prefill_accepts_tenant:
            kw["tenant_id"] = req.tenant_id
        if self._begin_prefill_accepts_hashes and req.page_hashes:
            kw["precomputed_hashes"] = req.page_hashes
        if getattr(self, "_begin_prefill_accepts_vision_spans", False) and req.vision_spans:
            kw["vision_spans"] = req.vision_spans
        return self.engine.begin_prefill(sid, req.prompt_tokens, **kw)

    def _record_heavy_deferrals(
        self, pending_list: Sequence[_PendingRequest], admitted_set: set[int], warm_thresh: int,
        cold_by_idx: dict[int, int],
    ) -> None:
        """Count each deferred heavy request once instead of spin-incrementing every scheduler tick."""
        still_pending_ids = {
            pending_list[i].req_id for i in range(len(pending_list)) if i not in admitted_set
        }
        self._deferred_heavy_req_ids &= still_pending_ids
        newly_deferred = 0
        for i, req in enumerate(pending_list):
            if i in admitted_set:
                continue
            if cold_by_idx.get(i, len(req.prompt_tokens)) > warm_thresh:
                if req.req_id not in self._deferred_heavy_req_ids:
                    self._deferred_heavy_req_ids.add(req.req_id)
                    newly_deferred += 1
        self._storm_guard.heavy_admission_deferrals += newly_deferred


    def _current_cache_epoch(self) -> Tuple[int, int]:
        progress = getattr(self.engine, "cache_progress", None)
        return progress() if progress is not None else (0, 0)

    def _admission_readiness_sig(self, slots_avail: Optional[int] = None) -> Tuple[int, int, int, int, int]:
        if slots_avail is None:
            max_b = int(getattr(self, "max_batch_size", 0) or 0)
            act_n = len(getattr(self, "_active", ())) + len(getattr(self, "_prefilling", ()))
            slots_avail = max(0, max_b - act_n)
        else:
            slots_avail = max(0, int(slots_avail))
        w_th = self._storm_guard.warm_cold_tokens_threshold
        act_h = sum(1 for j in self._prefilling if prefill.is_heavy_prefill_job(self.engine, j, w_th))
        free_p = sum(page_counts(self.engine))
        snap_done, park_done = self._current_cache_epoch()
        return (slots_avail, act_h, free_p, snap_done, park_done)

    def _age_wake_quantum_s(
        self,
        *,
        slots_avail: Optional[int] = None,
        max_pending_wait_s: float = DEFAULT_HEAVY_MAX_WAIT_S,
    ) -> float:
        base_q = max(0.1, float(max_pending_wait_s))
        if getattr(self, "_active", None):
            eff_slots = slots_avail
            if eff_slots is None:
                max_b = int(getattr(self, "max_batch_size", 0) or 0)
                act_n = len(getattr(self, "_active", ())) + len(getattr(self, "_prefilling", ()))
                eff_slots = max(0, max_b - act_n)
            if eff_slots > 0:
                return min(base_q, 0.5)
        return base_q

    def _pending_admission_should_wake(
        self,
        *,
        slots_avail: Optional[int] = None,
        max_pending_wait_s: float = DEFAULT_HEAVY_MAX_WAIT_S,
    ) -> bool:
        if not self._pending:
            return False
        paused_seq = getattr(self, "_admission_paused_seq", None)
        if paused_seq is None:
            return True
        if int(getattr(self, "_capacity_wake_seq", 0)) != paused_seq:
            return True
        if self._admission_readiness_sig(slots_avail=slots_avail) != getattr(self, "_paused_admission_sig", None):
            return True
        oldest_wait = max(0.0, time.perf_counter() - min(r.created_at for r in self._pending))
        quantum = self._age_wake_quantum_s(slots_avail=slots_avail, max_pending_wait_s=max_pending_wait_s)
        age_epoch = int(oldest_wait // quantum)
        if age_epoch > int(getattr(self, "_paused_age_epoch", 0)):
            return True
        return False

    def _estimate_pending_cold_tokens(self, req: _PendingRequest) -> int:
        cur_epoch = self._current_cache_epoch()
        if req.last_estimated_cold_tokens is not None and req.last_estimated_cold_sig == cur_epoch:
            return int(req.last_estimated_cold_tokens)
        pc = getattr(self.engine, "prefix_cache", None)
        if pc is None:
            return len(req.prompt_tokens)
        tier2 = getattr(self.engine, "tiered_kv", None)
        est = int(
            estimate_cold_prefill_tokens_v3(
                pc,
                req.prompt_tokens,
                precomputed_hashes=req.page_hashes or None,
                tiered_kv=tier2,
            )
        )
        req.last_estimated_cold_tokens = est
        req.last_estimated_cold_sig = cur_epoch
        return est

    def _has_heavy_prefill_backlog(self) -> bool:
        thresh = self._storm_guard.warm_cold_tokens_threshold
        if any(self._estimate_pending_cold_tokens(r) > thresh for r in self._pending):
            return True
        return any(
            prefill.remaining_prefill_tokens(self.engine, job) > thresh
            and prefill.is_heavy_prefill_job(self.engine, job, thresh)
            for job in self._prefilling
        )

    def _admit_pending(self) -> None:
        self._drain_inbox()
        self._drain_autopin_queue()
        # Drop any cancelled requests in `_pending` up front via `DisconnectSalvageCoordinatorV3`
        if self._pending:
            cancelled = self._disconnect_reclaimer.prune_cancelled_requests(self._pending)
            if cancelled:
                self._note_capacity_wake()
                for cand in cancelled:
                    if getattr(cand, "prefill_viability_check", None) is not None:
                        try:
                            cand.prefill_viability_check(-1)
                        except Exception:
                            pass
                    _finish_req_once(cand)

        slots_avail = self.max_batch_size - (len(self._active) + len(self._prefilling))
        # Live zero-drop preemption: if all slots are full and an underserved/interactive tenant
        # arrives while a background or high-virtual-time stream is decoding, suspend the victim.
        if (
            self._pending
            and slots_avail <= 0
            and self._active
            and not self._pipeline.has_in_flight
            and engine_tracks_kv_pages_v3(self.engine)
        ):
            lead_req = min(
                self._pending,
                key=lambda r: (
                    getattr(r, "background", False),
                    self._vtc.virtual_time(_req_vtc_key(r)),
                    getattr(r, "created_at", 0.0),
                ),
            )
            victim = self._preemptor.select_preemption_victim(
                lead_req, self._active, self._vtc, engine=self.engine
            )
            if victim is not None:
                vic_act = next(
                    (a for a in self._active if a.session_id == victim.session_id), None
                )
                if vic_act is not None:
                    try:
                        self._beat_watchdog("offload")
                        self._preemptor.suspend_active_decode(
                            self.engine, vic_act, vtc=self._vtc
                        )
                        vic_req = getattr(vic_act, "req", None)
                        if vic_req is not None:
                            vic_req.transition_state("paused")
                        self._note_capacity_wake()
                        self._active = [
                            a for a in self._active if a.session_id != victim.session_id
                        ]
                        slots_avail = self.max_batch_size - (
                            len(self._active) + len(self._prefilling)
                        )
                    except Exception as exc:
                        print(
                            f"[tpu-v3-scheduler] Preempt {victim.session_id} skipped: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )

        # Resume paused sessions when slots free up and no lower-V new request is ahead of them.
        if self._preemptor.paused_sessions:
            # A client that left while paused must not keep its swap or pins until a resume.
            self._preemptor.prune_cancelled(self.engine)
        if (
            slots_avail > 0
            and self._preemptor.paused_sessions
            and not self._pipeline.has_in_flight
        ):
            while slots_avail > 0 and self._paused_is_ahead_of_pending():
                try:
                    can_res = self._preemptor.can_resume_next(
                        self.engine,
                        active_count=len(self._active) + len(self._prefilling),
                        active_decode_count=len(self._active),
                        vtc=self._vtc,
                    )
                except TypeError:
                    can_res = self._preemptor.can_resume_next(
                        self.engine,
                        active_count=len(self._active) + len(self._prefilling),
                        vtc=self._vtc,
                    )
                if not can_res:
                    break
                try:
                    if self._watchdog_beat_fn is not None:
                        # The paused session is not in any of the counted queues.
                        self._beat_watchdog(
                            "offload", active_work=self._watchdog_active_work() + 1
                        )
                    try:
                        resumed = self._preemptor.pop_and_resume_next(
                            self.engine,
                            vtc=self._vtc,
                            active_decode_count=len(self._active),
                        )
                    except TypeError:
                        resumed = self._preemptor.pop_and_resume_next(
                            self.engine, vtc=self._vtc
                        )
                except Exception as exc:
                    print(
                        f"[tpu-v3-scheduler] Resume paused decode failed: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                if resumed is None:
                    break
                resumed_req = getattr(resumed, "req", None)
                if resumed_req is not None:
                    resumed_req.transition_state("decoding")
                self._active.append(resumed)
                slots_avail = self.max_batch_size - (
                    len(self._active) + len(self._prefilling)
                )

        def _pause_admission() -> None:
            self._admission_paused_seq = self._capacity_wake_seq
            self._paused_admission_sig = self._admission_readiness_sig(slots_avail=None)
            if self._pending:
                oldest_wait = max(0.0, time.perf_counter() - min(r.created_at for r in self._pending))
                cur_slots = self.max_batch_size - (len(self._active) + len(self._prefilling))
                quantum = self._age_wake_quantum_s(
                    slots_avail=cur_slots, max_pending_wait_s=DEFAULT_HEAVY_MAX_WAIT_S
                )
                self._paused_age_epoch = int(oldest_wait // quantum)
            else:
                self._paused_age_epoch = 0

        if not self._pending or slots_avail <= 0:
            if self._pending:
                _pause_admission()
            return
        if self._admission_paused_seq is not None:
            # Wake whenever async reclaim frees pages OR capacity/lane/snapshot/age advances.
            drain = getattr(self.engine, "drain_async_reclaims", None)
            reclaimed_any = bool(callable(drain) and drain())
            if reclaimed_any:
                self._note_capacity_wake()
            if not reclaimed_any and not self._pending_admission_should_wake(slots_avail=slots_avail):
                return
            self._admission_paused_seq = None
            self._paused_admission_sig = None
            self._paused_age_epoch = 0

        now = time.perf_counter()
        tier2 = getattr(self.engine, "tiered_kv", None)
        if not engine_tracks_kv_pages_v3(self.engine):
            pending_list = list(self._pending)
            warm_thresh = self._storm_guard.warm_cold_tokens_threshold
            active_heavy = sum(
                1 for j in self._prefilling if prefill.is_heavy_prefill_job(self.engine, j, warm_thresh)
            )
            active_fast_cold = sum(
                1 for j in self._prefilling if prefill.is_fast_cold_prefill_job(self.engine, j, warm_thresh)
            )
            cands = list(range(len(pending_list)))
            pc = getattr(self.engine, "prefix_cache", None)
            sf_min_cold = min(warm_thresh, 2 * BLOCKSPEC_PAGE_SIZE)
            cold_ests = [
                estimate_cold_prefill_tokens_v3(
                    pc,
                    pending_list[i].prompt_tokens,
                    precomputed_hashes=pending_list[i].page_hashes or None,
                    tiered_kv=tier2,
                )
                if len(pending_list[i].prompt_tokens) > sf_min_cold else len(pending_list[i].prompt_tokens)
                for i in cands
            ]
            wait_secs = [max(0.0, now - pending_list[i].created_at) for i in cands]
            kept, _ = filter_two_lane_admission_indices(
                cands,
                cold_ests,
                active_heavy_prefills=active_heavy,
                max_concurrent_heavy_prefills=self._storm_guard.max_concurrent_heavy_prefills,
                warm_cold_tokens_threshold=warm_thresh,
                wait_seconds_by_candidate=wait_secs,
                active_fast_cold_prefills=active_fast_cold,
            )
            cold_by_idx = {i: cold_ests[i] for i in cands}
            kept, _ = self._filter_shared_prefix_singleflight(kept, pending_list, cold_by_idx, warm_thresh)
            admitted_idx = kept[:slots_avail]
            admitted_set = set(admitted_idx)
            self._record_heavy_deferrals(pending_list, admitted_set, warm_thresh, cold_by_idx)
            if not admitted_idx:
                _pause_admission()
                return
            self._pending = deque(r for i, r in enumerate(pending_list) if i not in admitted_set)
            waiting_peers = list(self._pending)
            for idx in admitted_idx:
                req = pending_list[idx]
                sid = f"sess-{req.req_id}"
                try:
                    cached_toks = 0
                    has_bp = hasattr(self.engine, "begin_prefill")
                    if has_bp:
                        if self._watchdog_beat_fn is not None:
                            self._beat_watchdog(
                                "prefill", active_work=self._watchdog_active_work() + 1
                            )
                        sess = self._call_begin_prefill(sid, req)
                        cached_toks = int(getattr(sess, "prefill_pos", 0) or 0)
                        req.cached_tokens = max(0, cached_toks)
                        req.resumed = bool(
                            cached_toks > 0
                            or getattr(sess, "resumed", False)
                            or getattr(sess, "resumed_from_park", False)
                            or getattr(sess, "prefix_cache_hit", False)
                        )
                        if (
                            waiting_peers
                            and (len(req.prompt_tokens) - cached_toks) > min(warm_thresh, 2 * BLOCKSPEC_PAGE_SIZE)
                            and hasattr(sess, "snapshot_target_pages")
                        ):
                            peer_p = find_peer_shared_prefix_page(
                                req.prompt_tokens, waiting_peers, own_hashes=req.page_hashes
                            )
                            cur_snaps = getattr(sess, "snapshot_target_pages", None)
                            if peer_p is not None and isinstance(cur_snaps, frozenset):
                                sess.snapshot_target_pages = cur_snaps | frozenset((peer_p,))
                    if not self._check_admitted_deadline(req, sid if has_bp else None):
                        continue
                    self._prefilling.append(_PrefillJob(req=req, session_id=sid, cached_tokens=cached_toks))
                    req.transition_state("prefilling")
                except Exception as exc:
                    self._fail_unstarted_request(req, sid, exc)
            return

        pending_raw = list(self._pending)
        # Multi-tenant / multi-session-lineage VTC fair ordering when >1 distinct keys are waiting
        distinct_tenants = {_req_vtc_key(r) for r in pending_raw}
        now = time.perf_counter()
        if len(distinct_tenants) > 1 or any(getattr(r, "background", False) for r in pending_raw):
            pending_list = sorted(
                pending_raw,
                key=lambda r: self._waiting_rank(r, now),
            )
        else:
            pending_list = sorted(pending_raw, key=lambda r: self._waiting_rank(r, now))
        free_unpinned, evictable_cached = decompose_engine_page_pool_v3(self.engine)
        # Reserve unallocated pages for in-progress incremental prefills via `reserved_pages`
        # (rolling lookahead window when `tier2` Host DDR5 backs evictions!).
        sessions_map = getattr(self.engine, "sessions", None)
        reserved_prefill = (
            compute_rolling_prefill_reserved_pages(
                sessions_map,
                page_size=BLOCKSPEC_PAGE_SIZE,
                use_rolling_window=(tier2 is not None),
            )
            if isinstance(sessions_map, dict)
            else 0
        )
        inflight_pf_full = prefill.inflight_prefill_pages(self.engine, self._prefilling)
        pc = getattr(self.engine, "prefix_cache", None)
        warm_thresh = self._storm_guard.warm_cold_tokens_threshold
        active_heavy = sum(
            1 for job in self._prefilling if prefill.is_heavy_prefill_job(self.engine, job, warm_thresh)
        )
        active_fast_cold = sum(
            1 for job in self._prefilling if prefill.is_fast_cold_prefill_job(self.engine, job, warm_thresh)
        )
        active_deep_cold = sum(
            1 for job in self._prefilling if prefill.is_deep_cold_prefill_job(self.engine, job)
        )

        def _compute_burst_caps(cur_free_u: int, cur_evict_c: int, cur_act_dec: int) -> tuple[int, Optional[int]]:
            base_cap = self._storm_guard.max_concurrent_heavy_prefills
            if getattr(self._storm_guard, "_explicit_heavy_cap", False) or cur_act_dec > 0:
                return base_cap, None
            has_med_cand = any(
                warm_thresh < self._estimate_pending_cold_tokens(r) <= DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD
                for r in pending_list
            )
            pool_tot = int(
                getattr(self.engine, "global_kv_pages", 0)
                or getattr(tier2, "max_hbm_pages", 0)
                or 0
            )
            occ = (
                max(0.0, 1.0 - float(cur_free_u + cur_evict_c) / float(pool_tot))
                if pool_tot > 0
                else 0.0
            )
            return compute_cold_burst_heavy_prefill_cap(
                base_max_concurrent_heavy=base_cap,
                active_decode_count=cur_act_dec,
                active_deep_cold_prefills=active_deep_cold,
                has_medium_cold_candidate=has_med_cand,
                hbm_occupancy_ratio=occ,
            )

        heavy_cap, deep_cold_cap = _compute_burst_caps(
            free_unpinned, evictable_cached, len(self._active)
        )
        heavy_lane_occupied = active_heavy >= heavy_cap and bool(self._prefilling)
        # When heavy cap is full, keep `warm_only_threshold = warm_thresh` so cold waiters can NEVER
        # become `blocked_head_idx` and stall warm turns behind them; optionally permit at most 1
        # fitting fast-cold overflow (<= 48K cold tokens) when `active_fast_cold == 0`.
        plan_warm_only_thresh: Optional[int] = warm_thresh if heavy_lane_occupied else None
        plan_fast_cold_overflow: Optional[int] = (
            DEFAULT_FAST_COLD_TOKENS_THRESHOLD
            if (heavy_lane_occupied and active_fast_cold == 0)
            else None
        )
        # Exclude heavy followers already covered by an active singleflight leader BEFORE page/slot
        # planning so a held follower never consumes `slots_avail` or blocks a warm turn behind it.
        sf_min_cold = min(warm_thresh, 2 * BLOCKSPEC_PAGE_SIZE)
        sf_held: set[int] = set()
        if any(prefill.is_heavy_prefill_job(self.engine, job, sf_min_cold) for job in self._prefilling):
            active_cand_cold = {
                i: (
                    estimate_cold_prefill_tokens_v3(
                        pc,
                        pending_list[i].prompt_tokens,
                        precomputed_hashes=pending_list[i].page_hashes or None,
                        tiered_kv=tier2,
                    )
                    if len(pending_list[i].prompt_tokens) > sf_min_cold
                    else len(pending_list[i].prompt_tokens)
                )
                for i in range(len(pending_list))
            }
            kept_vs_active, _ = self._filter_shared_prefix_singleflight(
                list(range(len(pending_list))), pending_list, active_cand_cold, warm_thresh,
                dedup_within_batch=False,
            )
            sf_held = set(range(len(pending_list))) - set(kept_vs_active)
        eligible_indices = [i for i in range(len(pending_list)) if i not in sf_held]
        # Rank single-tenant candidates by lane (warm -> starved heavy -> fast-cold -> aged deep)
        # BEFORE `plan_from_requests` so `slots_avail` never hides a 9K fast-cold victim or warm
        # turn behind queued 200K cold prompts.
        if len(eligible_indices) > 1 and len(distinct_tenants) <= 1 and not any(r.background for r in pending_raw):
            def _lane_rank(orig_i: int) -> Tuple[int, float, int]:
                req_i = pending_list[orig_i]
                cold_i = self._estimate_pending_cold_tokens(req_i)
                if cold_i <= warm_thresh:
                    return (0, float(orig_i), orig_i)
                wait_i = max(0.0, now - req_i.created_at)
                if wait_i >= DEFAULT_HEAVY_MAX_WAIT_S:
                    return (1, -wait_i, orig_i)
                if cold_i <= DEFAULT_FAST_COLD_TOKENS_THRESHOLD:
                    return (2, float(cold_i) / (1.0 + wait_i / DEFAULT_HEAVY_AGING_TAU_S), orig_i)
                return (3, float(cold_i) / (1.0 + wait_i / DEFAULT_HEAVY_AGING_TAU_S), orig_i)

            eligible_indices.sort(key=_lane_rank)
        eligible_reqs = [pending_list[i] for i in eligible_indices]

        plan = self._admission_ctrl.plan_from_requests(
            eligible_reqs,
            free_unpinned_pages=free_unpinned,
            evictable_cached_pages=evictable_cached,
            active_decode_count=len(self._active),
            max_batch_slots_available=slots_avail,
            prefix_cache=pc,
            warm_only_threshold=plan_warm_only_thresh,
            fast_cold_overflow_threshold=plan_fast_cold_overflow,
            reserved_pages=reserved_prefill,
            tiered_kv=tier2,
            inflight_prefill_full_pages=inflight_pf_full,
            inflight_prefill_count=len(self._prefilling),
        )
        admitted_idx = [eligible_indices[j] for j in plan.admitted_indices]

        # Fix 1(a) Page-Pressure Live Preemption: when eligible pending request(s) are blocked by HBM
        # pages (`slots_avail > 0`, `not admitted_idx`, `self._active` non-empty, `not has_in_flight`)
        # AND the lead waiter has lower VTC virtual time than an active decode OR waited >= 1.5s,
        # suspend enough active decode victim(s) (respecting >= 1.0s residency cooldown) to Tier-2
        # Host DDR5 and re-run `plan_from_requests` in the SAME tick!
        sel_pp_fn = getattr(self._preemptor, "select_page_pressure_victims", None)
        if (
            not admitted_idx
            and eligible_reqs
            and slots_avail > 0
            and self._active
            and not self._pipeline.has_in_flight
            and callable(sel_pp_fn)
            and 0 not in set(plan.over_capacity_indices)
        ):
            lead_cand_idx = None
            for pos_e, req_e in enumerate(eligible_reqs):
                if pos_e in set(plan.over_capacity_indices):
                    continue
                c_tok_e = (
                    int(plan.per_candidate_cold_tokens[pos_e])
                    if pos_e < len(plan.per_candidate_cold_tokens)
                    else len(req_e.prompt_tokens)
                )
                if plan_warm_only_thresh is not None and c_tok_e > plan_warm_only_thresh:
                    if (
                        plan_fast_cold_overflow is None
                        or c_tok_e > plan_fast_cold_overflow
                    ):
                        continue
                lead_cand_idx = pos_e
                break

            if lead_cand_idx is not None:
                lead_req_pp = eligible_reqs[lead_cand_idx]
                lead_wait_s = max(0.0, now - lead_req_pp.created_at)
                lead_new_p = (
                    int(plan.per_candidate_new_pages[lead_cand_idx])
                    if lead_cand_idx < len(plan.per_candidate_new_pages)
                    else max(1, (len(lead_req_pp.prompt_tokens) + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE)
                )
                lead_charge_p = (
                    int(plan.per_candidate_charged_pages[lead_cand_idx])
                    if lead_cand_idx < len(plan.per_candidate_charged_pages)
                    else lead_new_p
                )
                min_hd = self._admission_ctrl.min_decode_headroom_pages
                # If only 1 active decode exists, suspending it makes `active_decode_count == 0`,
                # where `plan_from_requests` requires `lead_new_p` (or `inflight_pf_full + lead_new_p + min_hd`).
                base_target = max(
                    lead_charge_p + reserved_prefill + max(min_hd, max(0, len(self._active) - 1)),
                    (
                        (inflight_pf_full + lead_new_p + (min_hd if inflight_pf_full > 0 else 0))
                        if len(self._active) <= 1 or inflight_pf_full > 0
                        else 0
                    ),
                )
                needed_to_free = max(1, base_target - (free_unpinned + evictable_cached))
                victims_pp = sel_pp_fn(
                    self._active,
                    needed_pages=needed_to_free,
                    engine=self.engine,
                    vtc=self._vtc,
                    incoming_req=lead_req_pp,
                    incoming_wait_s=lead_wait_s,
                )
                if victims_pp:
                    suspended_ids: set[str] = set()
                    for vic_act in victims_pp:
                        try:
                            self._suspend_decode_to_host(vic_act, page_pressure=True)
                            suspended_ids.add(vic_act.session_id)
                        except Exception as exc:
                            print(
                                f"[tpu-v3-scheduler] Page-pressure preempt {vic_act.session_id} skipped: {exc}",
                                file=sys.stderr,
                                flush=True,
                            )
                    if suspended_ids:
                        self._active = [
                            a for a in self._active if a.session_id not in suspended_ids
                        ]
                        slots_avail = self.max_batch_size - (
                            len(self._active) + len(self._prefilling)
                        )
                        free_unpinned, evictable_cached = decompose_engine_page_pool_v3(self.engine)
                        heavy_cap, deep_cold_cap = _compute_burst_caps(
                            free_unpinned, evictable_cached, len(self._active)
                        )
                        heavy_lane_occupied = active_heavy >= heavy_cap and bool(self._prefilling)
                        plan_warm_only_thresh = warm_thresh if heavy_lane_occupied else None
                        plan_fast_cold_overflow = (
                            DEFAULT_FAST_COLD_TOKENS_THRESHOLD
                            if (heavy_lane_occupied and active_fast_cold == 0)
                            else None
                        )
                        plan = self._admission_ctrl.plan_from_requests(
                            eligible_reqs,
                            free_unpinned_pages=free_unpinned,
                            evictable_cached_pages=evictable_cached,
                            active_decode_count=len(self._active),
                            max_batch_slots_available=slots_avail,
                            prefix_cache=pc,
                            warm_only_threshold=plan_warm_only_thresh,
                            fast_cold_overflow_threshold=plan_fast_cold_overflow,
                            reserved_pages=reserved_prefill,
                            tiered_kv=tier2,
                            inflight_prefill_full_pages=inflight_pf_full,
                            inflight_prefill_count=len(self._prefilling),
                        )
                        admitted_idx = [eligible_indices[j] for j in plan.admitted_indices]

        cold_by_idx: dict[int, int] = {
            i: len(pending_list[i].prompt_tokens) for i in range(len(pending_list))
        }
        cur_epoch = self._current_cache_epoch()
        for pos, orig_i in enumerate(eligible_indices):
            if pos < len(plan.per_candidate_cold_tokens):
                cold_est = int(plan.per_candidate_cold_tokens[pos])
                cold_by_idx[orig_i] = cold_est
                pending_list[orig_i].last_estimated_cold_tokens = cold_est
                pending_list[orig_i].last_estimated_cold_sig = cur_epoch
        # Preserve idle fail-fast contract: if completely idle and head prompt exceeds total pool,
        # admit index 0 so `begin_prefill` immediately returns a clean capacity error to the caller.
        if (
            not admitted_idx
            and not self._active
            and not self._prefilling
            and not self._preemptor.paused_sessions
        ):
            admitted_idx = [0]

        if not admitted_idx:
            self._record_heavy_deferrals(pending_list, set(), warm_thresh, cold_by_idx)
            # If pending requests are held ONLY by heavy-lane / singleflight (not page-blocked),
            # let a fitting paused decode resume into spare HBM capacity beyond in-flight prefills.
            if (
                slots_avail > 0
                and self._preemptor.paused_sessions
                and not self._pipeline.has_in_flight
                and (not eligible_reqs or plan.deferred_heavy > 0)
            ):
                spare_hd = max(len(self._active), self._admission_ctrl.min_decode_headroom_pages) + inflight_pf_full
                if self._preemptor.can_resume_next(
                    self.engine,
                    active_count=len(self._active) + len(self._prefilling),
                    active_decode_count=len(self._active),
                    headroom_pages=spare_hd,
                    vtc=self._vtc,
                ):
                    try:
                        resumed_bg = self._preemptor.pop_and_resume_next(
                            self.engine,
                            vtc=self._vtc,
                            active_decode_count=len(self._active),
                            headroom_pages=spare_hd,
                        )
                        if resumed_bg is not None:
                            r_req = getattr(resumed_bg, "req", None)
                            if r_req is not None:
                                r_req.transition_state("decoding")
                            self._active.append(resumed_bg)
                    except Exception:
                        pass
            _pause_admission()
            return

        # Two-lane + aged heavy + fast-cold bypass + singleflight shared-prefix admission.
        if len(admitted_idx) > 1 or self._prefilling or deep_cold_cap is not None:
            cold_ests = [cold_by_idx[idx] for idx in admitted_idx]
            wait_secs = [max(0.0, now - pending_list[idx].created_at) for idx in admitted_idx]
            admitted_idx, _ = filter_two_lane_admission_indices(
                admitted_idx,
                cold_ests,
                active_heavy_prefills=active_heavy,
                max_concurrent_heavy_prefills=heavy_cap,
                warm_cold_tokens_threshold=warm_thresh,
                wait_seconds_by_candidate=wait_secs,
                active_fast_cold_prefills=active_fast_cold,
                active_deep_cold_prefills=active_deep_cold,
                max_concurrent_deep_cold_prefills=deep_cold_cap,
            )
            admitted_idx, _ = self._filter_shared_prefix_singleflight(
                admitted_idx, pending_list, cold_by_idx, warm_thresh
            )
            if not admitted_idx:
                self._record_heavy_deferrals(pending_list, set(), warm_thresh, cold_by_idx)
                _pause_admission()
                return

        admitted_set = set(admitted_idx)
        self._record_heavy_deferrals(pending_list, admitted_set, warm_thresh, cold_by_idx)
        self._pending = deque(r for i, r in enumerate(pending_list) if i not in admitted_set)
        waiting_peers = list(self._pending)
        for idx in admitted_idx:
            req = pending_list[idx]
            sid = f"sess-{req.req_id}"
            try:
                cached_toks = 0
                has_bp = hasattr(self.engine, "begin_prefill")
                if has_bp:
                    if self._watchdog_beat_fn is not None:
                        self._beat_watchdog(
                            "prefill", active_work=self._watchdog_active_work() + 1
                        )
                    sess = self._call_begin_prefill(sid, req)
                    cached_toks = int(getattr(sess, "prefill_pos", 0) or 0)
                    req.cached_tokens = max(0, cached_toks)
                    req.resumed = bool(
                        cached_toks > 0
                        or getattr(sess, "resumed", False)
                        or getattr(sess, "resumed_from_park", False)
                        or getattr(sess, "prefix_cache_hit", False)
                    )
                    if (
                        waiting_peers
                        and (len(req.prompt_tokens) - cached_toks) > warm_thresh
                        and hasattr(sess, "snapshot_target_pages")
                    ):
                        peer_p = find_peer_shared_prefix_page(
                            req.prompt_tokens, waiting_peers, own_hashes=req.page_hashes
                        )
                        cur_snaps = getattr(sess, "snapshot_target_pages", None)
                        if peer_p is not None and isinstance(cur_snaps, frozenset):
                            sess.snapshot_target_pages = cur_snaps | frozenset((peer_p,))
                cold_toks = max(0, len(req.prompt_tokens) - cached_toks)
                if not self._check_admitted_deadline(req, sid if has_bp else None):
                    continue
                if not getattr(req, "vtc_prefill_charged", False):
                    self._vtc.charge_tokens(
                        req.vtc_key, hbm_cached=cached_toks, cold_prefill=cold_toks
                    )
                    req.vtc_prefill_charged = True
                self._prefilling.append(_PrefillJob(req=req, session_id=sid, cached_tokens=cached_toks))
                req.transition_state("prefilling")
            except Exception as exc:
                self._fail_unstarted_request(req, sid, exc)


    def _session_len(self, session_id: str) -> int:
        sess = getattr(self.engine, "sessions", {}).get(session_id)
        return len(sess.token_ids) if sess is not None else 0

    def _activate_after_prefill(
        self,
        job: _PrefillJob,
        first_tok: int,
        max_ctx: int,
        detok_entries: list[PackedDetokEntry],
    ) -> None:
        self._note_capacity_wake()
        if job.req.cancelled.is_set():
            self._abort_engine_session(job.session_id)
            job.req.finish_once()
            return
        ti = int(first_tok)
        job.req.cached_tokens = max(job.req.cached_tokens, int(job.cached_tokens))
        if job.req.cached_tokens > 0:
            job.req.resumed = True
        job.req.decoded_tokens = max(job.req.decoded_tokens, 1)
        job.req.transition_state("decoding", progressed=True)
        req_stop_ids = frozenset() if job.req.ignore_eos else self._stop_token_ids
        act = _ActiveDecode(
            req=job.req,
            session_id=job.session_id,
            next_input_token=ti,
            decoder=IncrementalTokenizerDecoder(self.tokenizer, stop_ids=req_stop_ids),
            parser=Inkling2StreamParser(
                stop_on_control_strings=(not job.req.ignore_eos and not bool(self._stop_token_ids))
            ),
            is_stochastic=(job.req.temperature > 1e-5),
            cached_tokens=job.cached_tokens,
            tpu_emitted_tokens=1,
            in_thinking_block=(
                self._thinking_token_id is not None and ti == self._thinking_token_id
            ),
            active_since=time.monotonic(),
        )
        if ti in req_stop_ids:
            act.finished = True
            act.finish_reason = "stop"
        elif act.tpu_emitted_tokens >= act.req.max_tokens:
            act.finished = True
            act.finish_reason = "length"
        elif self._session_len(act.session_id) >= max_ctx:
            act.finished = True
            act.finish_reason = "length"

        if act.finished:
            gen_before_eos: Optional[Tuple[int, ...]] = () if ti in req_stop_ids else None
            stopped_tid: Optional[int] = ti if ti in req_stop_ids else None
            if ti in req_stop_ids:
                act.req.transition_state("parked")
                try:
                    self._try_close_engine_session(act.session_id, commit_turn=True)
                finally:
                    act.req.transition_state("decoding")
            else:
                self._abort_engine_session(act.session_id)
            self._vtc.complete_request(act.req.vtc_key)
            detok_entries.append(
                PackedDetokEntry(
                    act=act,
                    token_ids=(ti,),
                    finalize=True,
                    finish_reason=act.finish_reason,
                    generated_tokens_before_eos=gen_before_eos,
                    stopped_token_id=stopped_tid,
                )
            )
        else:
            self._active.append(act)
            detok_entries.append(PackedDetokEntry(act=act, token_ids=(ti,)))

    def _partition_decode_by_page_budget(
        self,
        dspark_meta: PackedDecodeStepMeta,
        plain_meta: PackedDecodeStepMeta,
    ) -> tuple[PackedDecodeStepMeta, PackedDecodeStepMeta, list[_ActiveDecode]]:
        result = partition_decode_by_page_budget(self.engine, dspark_meta, plain_meta)
        if result[2]:
            self.decode_page_deferrals = getattr(self, "decode_page_deferrals", 0) + len(result[2])
        return result

    def _recover_prefill_page_exhaustion(
        self,
        primary_idx: int,
        max_ctx: int,
        detok_entries: list[PackedDetokEntry],
        *,
        needed_pages: int = 4,
    ) -> bool:
        """Recover non-destructively when prefill hits `KVPagePoolExhausted` (Fix 1b).

        1. Flushes any in-flight async decode pipeline.
        2. Drains async turn-parker / prefix reclaims.
        3. Suspends active decode victim(s) to Host DDR5 via `self._preemptor.suspend_active_decode`,
           OR when `self._active` is empty and `len(self._prefilling) >= 2`, parks/aborts a secondary
           `_PrefillJob` (`idx != primary_idx`) and re-queues its `req` at the front of `self._pending`
           (preserving completed full pages in `prefix_cache`/`tiered_kv` with zero dropped streams!).
        """
        reclaimed = False
        if self._pipeline.has_in_flight:
            self._flush_pipeline_if_active(max_ctx, detok_entries)
            reclaimed = True

        drain = getattr(self.engine, "drain_async_reclaims", None)
        if callable(drain) and drain():
            self._note_capacity_wake()
            reclaimed = True

        if self._active:
            sel_fn = getattr(self._preemptor, "select_page_pressure_victims", None)
            if callable(sel_fn):
                victims = sel_fn(
                    self._active,
                    needed_pages=max(2, int(needed_pages)),
                    engine=self.engine,
                    vtc=self._vtc,
                    emergency=True,
                )
            else:
                victims = [self._active[-1]]
            suspended_sids: set[str] = set()
            for vic_act in victims:
                try:
                    self._suspend_decode_to_host(vic_act, page_pressure=True)
                    suspended_sids.add(vic_act.session_id)
                except Exception as exc:
                    print(
                        f"[tpu-v3-scheduler] Emergency prefill preempt {vic_act.session_id} failed: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            if suspended_sids:
                self._active = [a for a in self._active if a.session_id not in suspended_sids]
                return True

        if not self._active and len(self._prefilling) >= 2:
            sec_indices = [i for i in range(len(self._prefilling)) if i != primary_idx]
            if sec_indices:
                sec_idx = max(sec_indices, key=lambda i: prefill.remaining_prefill_tokens(self.engine, self._prefilling[i]))
                other = self._prefilling[sec_idx]
                del self._prefilling[sec_idx]
                park_fn = getattr(self.engine, "park_incomplete_prefill_to_host", None)
                try:
                    if callable(park_fn):
                        park_fn(other.session_id)
                        if other.session_id in getattr(self.engine, "sessions", {}):
                            self._abort_engine_session(other.session_id)
                    else:
                        flush_snaps = getattr(self.engine, "flush_prefix_snapshots", None)
                        if callable(flush_snaps):
                            flush_snaps()
                        self._abort_engine_session(other.session_id)
                except Exception:
                    self._abort_engine_session(other.session_id)
                ts_fn = getattr(other.req, "transition_state", None)
                if callable(ts_fn):
                    ts_fn("queued")
                self._pending.appendleft(other.req)
                self._note_capacity_wake()
                return True

        return reclaimed

    def _step_prefill_chunk(
        self, token_budget: int, *, while_decode_active: Optional[bool] = None
    ) -> float:
        spent = 0
        started = time.perf_counter()
        admission_s = 0.0
        max_ctx = int(getattr(self.engine, "max_context", 327_680))
        batched_fn = getattr(self.engine, "prefill_batched_chunks", None)
        detok_entries: list[PackedDetokEntry] = []
        passes_dispatched = 0
        prev_was_heavy = False
        had_incomplete_slice = False
        self._pending_async_prefill = None
        last_slice_async_meta: Optional[Tuple[float, float, int, int, int]] = None

        while self._prefilling and spent < token_budget:
            # Drop any cancelled prefill jobs cleanly before selecting the next pass
            if any(j.req.cancelled.is_set() for j in self._prefilling):
                kept_pf: "deque[_PrefillJob]" = deque()
                while self._prefilling:
                    cand = self._prefilling.popleft()
                    if cand.req.cancelled.is_set():
                        self._abort_engine_session(cand.session_id)
                        cand.req.finish_once()
                    else:
                        kept_pf.append(cand)
                self._prefilling = kept_pf
            if not self._prefilling:
                break

            rem_list = [prefill.remaining_prefill_tokens(self.engine, j) for j in self._prefilling]
            max_passes_when_active = 1
            now_pf = time.perf_counter()
            raw_skips = [j.hol_skips for j in self._prefilling]
            raw_waits = [
                now_pf - (j.req.created_at if j.last_slice_at is None else j.last_slice_at)
                for j in self._prefilling
            ]
            # Preserve strict SRTF completion across >=2 deep (>49K) cold prefills so two 150K cold forks
            # do not ping-pong every 1.5s (which doubles both TTFTs), while keeping the 1.5s / 4-skip
            # rescue intact for warm (<=4K) and fast-cold (<=49K) jobs.
            deep_indices = [i for i, r in enumerate(rem_list) if int(r) > DEFAULT_FAST_COLD_TOKENS_THRESHOLD]
            shortest_deep_idx = min(deep_indices, key=lambda i: int(rem_list[i])) if len(deep_indices) >= 2 else -1
            job_skips = [
                (0 if (len(deep_indices) >= 2 and int(rem_list[i]) > DEFAULT_FAST_COLD_TOKENS_THRESHOLD and i != shortest_deep_idx and raw_waits[i] < 25.0) else raw_skips[i])
                for i in range(len(self._prefilling))
            ]
            job_waits = [
                (0.0 if (len(deep_indices) >= 2 and int(rem_list[i]) > DEFAULT_FAST_COLD_TOKENS_THRESHOLD and i != shortest_deep_idx and raw_waits[i] < 25.0) else raw_waits[i])
                for i in range(len(self._prefilling))
            ]
            heavy_backlog = self._has_heavy_prefill_backlog()
            pf_totals = [len(j.req.prompt_tokens) for j in self._prefilling]
            pf_positions = [max(0, tot - int(r)) for tot, r in zip(pf_totals, rem_list)]
            sel = choose_prefill_pass_indices(
                rem_list,
                has_active_decode=bool(self._active),
                has_heavy_backlog=heavy_backlog,
                active_token_budget=min(token_budget - spent, self.active_prefill_token_budget),
                backlog_token_budget=min(token_budget - spent, self.backlog_prefill_token_budget),
                idle_token_budget=max(1, token_budget - spent),
                coalesced_max_chunk=512,
                coalesced_batch_size=4,
                head_hol_skips=job_skips[0],
                head_wait_s=job_waits[0],
                max_hol_skips=DEFAULT_MAX_HOL_SKIPS,
                max_head_wait_s=DEFAULT_MAX_JOB_CHUNK_WAIT_S,
                job_hol_skips=job_skips,
                job_wait_s=job_waits,
                max_job_chunk_wait_s=DEFAULT_MAX_JOB_CHUNK_WAIT_S,
                prefix_positions=pf_positions,
                total_prompt_tokens=pf_totals,
                active_decode_count=len(self._active),
            )
            if passes_dispatched >= 1 and prev_was_heavy:
                warm_waiting = [i for i, r in enumerate(rem_list) if int(r) <= 512]
                if warm_waiting:
                    if len(warm_waiting) >= 2:
                        chosen_w = tuple(warm_waiting[:4])
                        sel = PrefillPassSelection(
                            mode="coalesced_warm",
                            indices=chosen_w,
                            token_budget=sum(max(1, int(rem_list[i])) for i in chosen_w),
                        )
                    else:
                        best_w = min(warm_waiting, key=lambda i: int(rem_list[i]))
                        sel = PrefillPassSelection(
                            mode="single_srtf",
                            indices=(best_w,),
                            token_budget=max(1, min(token_budget - spent, 512)),
                        )
            if sel.mode == "none":
                break

            # Coalesced warm-suffix pass (`2..4` jobs each <= 512 remaining tokens -> ONE TPU pass!)
            can_coal_fn = getattr(self.engine, "can_coalesce_prefill_sessions", None)
            can_coalesce_now = (
                sel.mode == "coalesced_warm"
                and batched_fn is not None
                and (
                    not callable(can_coal_fn)
                    or bool(can_coal_fn([self._prefilling[i].session_id for i in sel.indices]))
                )
            )
            if can_coalesce_now:
                chosen_set = set(sel.indices)
                batch_jobs = [self._prefilling[i] for i in sel.indices]
                sess_map_b = getattr(self.engine, "sessions", {})
                had_t2_batch = [
                    bool(getattr(sess_map_b.get(j.session_id), "pending_tier2_hashes", ()))
                    for j in batch_jobs
                ]
                for idx_j, cand_j in enumerate(self._prefilling):
                    if idx_j not in chosen_set:
                        cand_j.hol_skips += 1
                batch_prefix_pos = max((int(pf_positions[i]) for i in sel.indices), default=0)
                t_pf_batch0 = time.perf_counter()
                try:
                    # The selected jobs have been removed from the prefill queue for this pass.
                    if self._watchdog_beat_fn is not None:
                        self._beat_watchdog(
                            "prefill", active_work=self._watchdog_active_work()
                        )
                    batch_out = batched_fn(
                        [j.session_id for j in batch_jobs],
                        temperatures=[j.req.temperature for j in batch_jobs],
                        top_ps=[j.req.top_p for j in batch_jobs],
                    )
                    if self._watchdog_beat_fn is not None:
                        self._beat_watchdog(
                            "prefill",
                            active_work=self._watchdog_active_work(),
                            prefill_step=True,
                        )
                except KVPagePoolExhausted as pf_oom:
                    lead_j = batch_jobs[0]
                    lead_j.consecutive_page_exhaustions = int(
                        getattr(lead_j, "consecutive_page_exhaustions", 0)
                    ) + 1
                    recovered = self._recover_prefill_page_exhaustion(
                        sel.indices[0], max_ctx, detok_entries, needed_pages=max(2, len(batch_jobs))
                    )
                    if (
                        not recovered
                        and not self._active
                        and len(self._prefilling) <= 1
                        and not self._preemptor.paused_sessions
                        and lead_j.consecutive_page_exhaustions >= 8
                    ):
                        for j in batch_jobs:
                            if j in self._prefilling:
                                self._prefilling.remove(j)
                            self._fail_unstarted_request(j.req, j.session_id, pf_oom)
                    break
                except Exception as exc:
                    for j in batch_jobs:
                        self._prefilling.remove(j)
                        self._fail_unstarted_request(j.req, j.session_id, exc)
                    continue

                passes_dispatched += 1
                prev_was_heavy = False
                sliced_at = time.perf_counter()
                batch_obs_n = max((max(int(cn), 1) for cn, _ in batch_out), default=1)
                batch_obs_bucket = next(
                    (b for b in (16, 64, 256, 512, 1024, 2048) if b >= batch_obs_n), 2048
                )
                batch_all_incomplete = bool(batch_out) and all(ft is None for _, ft in batch_out)
                if batch_all_incomplete:
                    if self._supports_async_pipeline:
                        last_slice_async_meta = (
                            t_pf_batch0,
                            sliced_at,
                            batch_obs_bucket,
                            batch_prefix_pos,
                            max(1, len(batch_jobs)),
                        )
                    else:
                        pf_batch_ms = max(0.01, (sliced_at - t_pf_batch0) * 1000.0)
                        self._prefill_planner.observe_prefill_latency(
                            batch_obs_bucket, max(1, len(batch_jobs)), pf_batch_ms
                        )
                        self._storm_guard.observe_prefill_latency(
                            batch_obs_bucket,
                            max(1, len(batch_jobs)),
                            pf_batch_ms,
                            prefix_pos=batch_prefix_pos,
                        )
                else:
                    last_slice_async_meta = None
                    pf_batch_ms = max(0.01, (sliced_at - t_pf_batch0) * 1000.0)
                    self._prefill_planner.observe_prefill_latency(
                        batch_obs_bucket, max(1, len(batch_jobs)), pf_batch_ms
                    )
                    self._storm_guard.observe_prefill_latency(
                        batch_obs_bucket,
                        max(1, len(batch_jobs)),
                        pf_batch_ms,
                        prefix_pos=batch_prefix_pos,
                    )
                sess_map_after_b = getattr(self.engine, "sessions", {})
                for j, had_t2_j, (chunk_n, first_tok) in zip(batch_jobs, had_t2_batch, batch_out):
                    j.consecutive_page_exhaustions = 0
                    spent += max(int(chunk_n), 1)
                    sess_j = sess_map_after_b.get(j.session_id)
                    still_t2_j = bool(getattr(sess_j, "pending_tier2_hashes", ())) if sess_j is not None else False
                    if not still_t2_j:
                        j.req.device_prefilled_tokens = int(getattr(j.req, "device_prefilled_tokens", 0)) + max(0, int(chunk_n))
                        if had_t2_j and sess_j is not None:
                            pos_after_j = int(getattr(sess_j, "prefill_pos", 0) or 0)
                            restored_c = max(0, pos_after_j - max(0, int(chunk_n)))
                            if restored_c > j.cached_tokens:
                                j.cached_tokens = restored_c
                                j.req.cached_tokens = restored_c
                                j.req.resumed = True
                    j.hol_skips = 0
                    j.last_slice_at = sliced_at
                    ts_b = getattr(j.req, "transition_state", None)
                    if callable(ts_b):
                        ts_b("prefilling", progressed=True)
                    if first_tok is not None:
                        self._prefilling.remove(j)
                        self._activate_after_prefill(j, int(first_tok), max_ctx, detok_entries)
                    else:
                        had_incomplete_slice = True

                if not self._inbox.empty():
                    t_admit = time.perf_counter()
                    self._admit_pending()
                    admission_s += time.perf_counter() - t_admit

                # While decodes are active, bound passes per interleave (`1`, or `2` under multi-job/heavy backlog).
                if self._active and passes_dispatched >= max_passes_when_active:
                    break
                continue

            # Single-session SRTF pass (never loops rest_group!)
            best_idx = sel.indices[0]
            for idx_j, cand_j in enumerate(self._prefilling):
                if idx_j == best_idx:
                    cand_j.hol_skips = 0
                else:
                    cand_j.hol_skips += 1
            job = self._prefilling[best_idx]
            rem_before_slice = int(rem_list[best_idx])
            chunk_cap = max(1, min(token_budget - spent, sel.token_budget))
            sess_before = getattr(self.engine, "sessions", {}).get(job.session_id)
            had_t2_single = bool(getattr(sess_before, "pending_tier2_hashes", ())) if sess_before is not None else False
            prev_snap_page = int(getattr(sess_before, "last_snapshot_committed_page", 0) or 0)
            t_pf_slice0 = time.perf_counter()
            try:
                self._beat_watchdog("prefill")
                if hasattr(self.engine, "prefill_one_chunk"):
                    if self._prefill_accepts_max_chunk:
                        chunk_n, first_tok = self.engine.prefill_one_chunk(
                            job.session_id,
                            temperature=job.req.temperature,
                            top_p=job.req.top_p,
                            max_chunk_tokens=chunk_cap,
                        )
                    else:
                        chunk_n, first_tok = self.engine.prefill_one_chunk(
                            job.session_id,
                            temperature=job.req.temperature,
                            top_p=job.req.top_p,
                        )
                else:
                    first_tok = self.engine.prefill(
                        job.session_id,
                        job.req.prompt_tokens,
                        temperature=job.req.temperature,
                        top_p=job.req.top_p,
                    )
                    chunk_n = len(job.req.prompt_tokens)
                self._beat_watchdog("prefill", prefill_step=True)
            except KVPagePoolExhausted as pf_oom:
                job.consecutive_page_exhaustions = int(
                    getattr(job, "consecutive_page_exhaustions", 0)
                ) + 1
                need_chunk_p = max(2, (chunk_cap + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE)
                recovered = self._recover_prefill_page_exhaustion(
                    best_idx, max_ctx, detok_entries, needed_pages=need_chunk_p
                )
                if (
                    not recovered
                    and not self._active
                    and len(self._prefilling) <= 1
                    and not self._preemptor.paused_sessions
                    and job.consecutive_page_exhaustions >= 8
                ):
                    if job in self._prefilling:
                        self._prefilling.remove(job)
                    self._fail_unstarted_request(job.req, job.session_id, pf_oom)
                break
            except Exception as exc:
                del self._prefilling[best_idx]
                self._fail_unstarted_request(job.req, job.session_id, exc)
                continue

            job.consecutive_page_exhaustions = 0
            passes_dispatched += 1
            prev_was_heavy = rem_before_slice > 512
            t_pf_slice1 = time.perf_counter()
            pf_elapsed_ms = max(0.01, (t_pf_slice1 - t_pf_slice0) * 1000.0)
            obs_n = max(int(chunk_n), 1)
            obs_bucket = next((b for b in (16, 64, 256, 512, 1024, 2048) if b >= obs_n), 2048)
            obs_prefix_pos = int(pf_positions[best_idx])
            if first_tok is None and self._supports_async_pipeline:
                # Defer latency observation until the next materialized decode step reveals
                # actual TPU execution time (avoiding poisoning with ~2ms host enqueue latency).
                last_slice_async_meta = (
                    t_pf_slice0,
                    t_pf_slice1,
                    obs_bucket,
                    obs_prefix_pos,
                    1,
                )
            else:
                if first_tok is not None:
                    last_slice_async_meta = None
                self._prefill_planner.observe_prefill_latency(obs_bucket, 1, pf_elapsed_ms)
                self._storm_guard.observe_prefill_latency(
                    obs_bucket, 1, pf_elapsed_ms, prefix_pos=obs_prefix_pos
                )
            spent += obs_n
            sess_after_pf = getattr(self.engine, "sessions", {}).get(job.session_id)
            still_t2_single = bool(getattr(sess_after_pf, "pending_tier2_hashes", ())) if sess_after_pf is not None else False
            if not still_t2_single:
                job.req.device_prefilled_tokens = int(getattr(job.req, "device_prefilled_tokens", 0)) + max(0, int(chunk_n))
                if had_t2_single and sess_after_pf is not None:
                    pos_after_s = int(getattr(sess_after_pf, "prefill_pos", 0) or 0)
                    restored_c = max(0, pos_after_s - max(0, int(chunk_n)))
                    if restored_c > job.cached_tokens:
                        job.cached_tokens = restored_c
                        job.req.cached_tokens = restored_c
                        job.req.resumed = True
            job.last_slice_at = time.perf_counter()
            ts_s = getattr(job.req, "transition_state", None)
            if callable(ts_s):
                ts_s("prefilling", progressed=True)
            if first_tok is None:
                had_incomplete_slice = True
                sess_after = getattr(self.engine, "sessions", {}).get(job.session_id)
                cur_snap_page = int(getattr(sess_after, "last_snapshot_committed_page", 0) or 0)
                if cur_snap_page > prev_snap_page and self._pending and not getattr(self.engine, "async_snapshots", False):
                    # Synchronous snapshot committed: immediately wake waiting singleflight followers!
                    # (When snapshots are asynchronous, `completed_seq` wakes followers once D2H finishes.)
                    self._note_capacity_wake()
                if (not self._inbox.empty()) or (
                    self._pending
                    and self._admission_paused_seq is None
                    and passes_dispatched >= max_passes_when_active
                ):
                    t_admit = time.perf_counter()
                    self._admit_pending()
                    admission_s += time.perf_counter() - t_admit
                if self._active and passes_dispatched >= max_passes_when_active:
                    break
                continue

            del self._prefilling[best_idx]
            self._activate_after_prefill(job, int(first_tok), max_ctx, detok_entries)
            if (self._pending or (not self._inbox.empty())) and passes_dispatched >= max_passes_when_active:
                t_admit = time.perf_counter()
                self._admit_pending()
                admission_s += time.perf_counter() - t_admit
            if self._active and passes_dispatched >= max_passes_when_active:
                break

        if detok_entries:
            self._detok_queue.put(PackedDetokBatch(entries=tuple(detok_entries)))
        if self._supports_async_pipeline:
            if last_slice_async_meta is not None and self._active:
                eff_while_active = (
                    bool(self._active)
                    if while_decode_active is None
                    else bool(while_decode_active)
                )
                d_ts, h_ts, o_bkt, o_pos, o_bs = last_slice_async_meta
                self._pending_async_prefill = (
                    d_ts,
                    h_ts,
                    o_bkt,
                    o_pos,
                    o_bs,
                    eff_while_active,
                )
            else:
                self._pending_async_prefill = None
        elif had_incomplete_slice and self._active:
            # Non-pipelined synchronous engines (`decode_step_*` without `submit_*_step`) sync
            # incomplete slices so slice device time is charged before the next sync decode;
            # pipelined `LiveTPUv3Engine` and completed `first_tok` slices skip this barrier
            # so host packing + async decode lookahead overlap without full-device stalls.
            wait = getattr(self.engine, "wait_until_idle", None)
            if callable(wait):
                wait()
        return time.perf_counter() - started - admission_s


    @staticmethod
    def _thinking_answer_cliff_reserve(max_toks: int) -> int:
        if max_toks < 2048:
            return 0
        return min(2048, max_toks // 8)

    def _holds_lookahead_for_thinking_guard(self, acts: Sequence[_ActiveDecode]) -> bool:
        if self._end_message_token_id is None:
            return False
        for act in acts:
            if act.pending_force_end_thinking or act.force_plain_step_once:
                return True
            if not act.in_thinking_block or act.thinking_forced_closed:
                continue
            reserve = self._thinking_answer_cliff_reserve(act.req.max_tokens)
            if reserve > 0 and (act.req.max_tokens - act.tpu_emitted_tokens) <= reserve + 16:
                return True
        return False

    def _scan_emitted_tokens_o1(
        self,
        act: _ActiveDecode,
        raw_tokens: Sequence[int],
        max_ctx: int,
        detok_entries: list[PackedDetokEntry],
        *,
        defer_close_if_inflight: bool = False,
    ) -> bool:
        """O(1)-per-token integer scan on TPU thread. Returns `True` if `act` remains active."""
        cancelled = act.req.cancelled.is_set()
        if cancelled or act.async_stopped:
            act.finished = True
            act.finish_reason = "stop"
            if defer_close_if_inflight and self._pipeline.has_in_flight:
                deferred = self._pipeline.mark_finished_after_inflight(
                    act.session_id,
                    reason="cancelled" if cancelled else "async_stopped",
                    committed_token_count=self._session_len(act.session_id),
                    commit_turn=False,
                )
                if not deferred:
                    self._abort_engine_session(act.session_id)
            else:
                self._abort_engine_session(act.session_id)
            detok_entries.append(PackedDetokEntry(
                act=act, token_ids=(), cancelled=cancelled, finalize=not cancelled, finish_reason="stop",
            ))
            return False

        stop_ids = frozenset() if act.req.ignore_eos else self._stop_token_ids
        th_tid = self._thinking_token_id
        end_msg_tid = self._end_message_token_id
        max_toks = act.req.max_tokens
        act.req.transition_state("decoding", progressed=True)
        kept: list[int] = []
        hit_stop_tid: Optional[int] = None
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
            cliff_reserve = self._thinking_answer_cliff_reserve(max_toks)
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
                if defer_close_if_inflight and self._pipeline.has_in_flight:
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
            self._vtc.charge_tokens(act.req.vtc_key, decode=len(kept))

        if not act.finished and self._session_len(act.session_id) >= max_ctx:
            act.finished = True
            act.finish_reason = "length"

        if act.finished:
            clean_eos = (len(kept) == len(raw_tokens)) and (hit_stop_tid is not None)
            gen_before_eos: Optional[Tuple[int, ...]] = None
            if clean_eos:
                sess = getattr(self.engine, "sessions", {}).get(act.session_id)
                p_len = len(act.req.prompt_tokens)
                if sess is not None and len(sess.token_ids) >= p_len:
                    gen_before_eos = tuple(int(x) for x in sess.token_ids[p_len:])
            # Park turn iff `s.token_ids` had no post-stop spec-decode overshoot.
            # When a pipelined step `t+1` is already in flight on TPU, defer closing until
            # step `t+1` completes; keep `commit_turn=True` ONLY when the stop token was masked
            # on-device (`valid_batch=0` for step `t+1`), else `commit_turn=False`!
            can_commit_turn = clean_eos
            if defer_close_if_inflight and self._pipeline.has_in_flight:
                on_device_masked = (
                    clean_eos
                    and (hit_stop_tid is not None)
                    and (hit_stop_tid in self._engine_stop_token_ids)
                )
                deferred = self._pipeline.mark_finished_after_inflight(
                    act.session_id,
                    reason=("eos_on_device_masked" if on_device_masked else "eos_overshoot"),
                    committed_token_count=self._session_len(act.session_id),
                    commit_turn=bool(can_commit_turn and on_device_masked),
                )
                if not deferred:
                    if can_commit_turn:
                        act.req.transition_state("parked")
                        try:
                            self._try_close_engine_session(act.session_id, commit_turn=True)
                        finally:
                            act.req.transition_state("decoding")
                    else:
                        self._abort_engine_session(act.session_id)
            else:
                if can_commit_turn:
                    act.req.transition_state("parked")
                    try:
                        self._try_close_engine_session(act.session_id, commit_turn=True)
                    finally:
                        act.req.transition_state("decoding")
                else:
                    self._abort_engine_session(act.session_id)
            self._vtc.complete_request(act.req.vtc_key)
            detok_entries.append(
                PackedDetokEntry(
                    act=act,
                    token_ids=tuple(kept),
                    finalize=True,
                    finish_reason=act.finish_reason,
                    generated_tokens_before_eos=gen_before_eos,
                    stopped_token_id=hit_stop_tid,
                )
            )
            return False

        detok_entries.append(PackedDetokEntry(act=act, token_ids=tuple(kept)))
        return True

    def _has_warm_waiting_prefill(self) -> bool:
        thresh = self._storm_guard.warm_cold_tokens_threshold
        return any(prefill.remaining_prefill_tokens(self.engine, j) <= thresh for j in self._prefilling)

    def _has_short_warm_waiting_prefill(self) -> bool:
        """True iff a waiting prefill can finish in a single short interactive slice (`<= 512` tokens).

        Only single-slice warm completions bypass negative leaky-bucket debt; multi-chunk
        `513..4096` deep-context tool turns are still admitted via the warm lane but remain
        wall-time-paced across slices so active decode is never starved.
        """
        thresh = min(512, self._storm_guard.warm_cold_tokens_threshold)
        return any(prefill.remaining_prefill_tokens(self.engine, j) <= thresh for j in self._prefilling)

    def _record_completed_decode_step(
        self,
        dec_wall_s: float,
        *,
        has_waiting_prefill: bool,
        has_heavy_backlog: bool,
    ) -> None:
        """Record a completed decode step on `_storm_guard`, attributing any pending async
        prefill shadow time to prefill instead of polluting decode wall-time or EMA.
        """
        raw_dec_s = max(0.0, float(dec_wall_s))
        pending = getattr(self, "_pending_async_prefill", None)
        if pending is not None:
            self._pending_async_prefill = None
            (
                dispatch_started_ts,
                host_returned_ts,
                obs_bucket,
                obs_prefix_pos,
                obs_batch_size,
                while_decode_active,
            ) = pending
            ema_ms = self._storm_guard._decode_step_ema_ms
            clean_cap_s = max(0.005, (float(ema_ms) if ema_ms is not None else 15.0) / 1000.0)
            clean_dec_s = min(raw_dec_s, clean_cap_s)
            shadow_prefill_s = max(0.0, raw_dec_s - clean_dec_s)
            if shadow_prefill_s > 0.0:
                self._storm_guard.record_prefill_slice(
                    shadow_prefill_s,
                    while_decode_active=while_decode_active,
                    reset_steps=False,
                )
            total_pf_ms = max(
                0.01,
                (max(0.0, host_returned_ts - dispatch_started_ts) + shadow_prefill_s) * 1000.0,
            )
            self._prefill_planner.observe_prefill_latency(obs_bucket, obs_batch_size, total_pf_ms)
            self._storm_guard.observe_prefill_latency(
                obs_bucket,
                obs_batch_size,
                total_pf_ms,
                prefix_pos=obs_prefix_pos,
            )
            self._storm_guard.record_decode_step(
                clean_dec_s,
                has_waiting_prefill=has_waiting_prefill,
                has_heavy_backlog=has_heavy_backlog,
                update_ema=False,
            )
            return
        self._storm_guard.record_decode_step(
            raw_dec_s,
            has_waiting_prefill=has_waiting_prefill,
            has_heavy_backlog=has_heavy_backlog,
        )

    def _is_prefill_interleave_due(self) -> bool:
        """Return True if admission or a wall-time-paced prefill slice should run after this decode step."""
        if (not self._inbox.empty()) or self._pending_admission_should_wake():
            return True
        if self._prefilling:
            act_cnt = len(getattr(self, "_active", ()))
            return self._storm_guard.should_interleave_prefill(
                has_active_decode=True,
                has_warm_prefill=self._has_short_warm_waiting_prefill(),
                has_heavy_backlog=self._has_heavy_prefill_backlog(),
                extra_decode_steps=1,
                active_decode_count=act_cnt,
                backlog_jobs=len(self._prefilling),
            )
        return False

    def _process_materialized_pipeline_step(
        self,
        mat: MaterializedDecodeStep,
        acts: Tuple[_ActiveDecode, ...],
        max_ctx: int,
        detok_entries: list[PackedDetokEntry],
    ) -> list[_ActiveDecode]:
        """Commit a materialized async step to engine state and scan stop tokens."""
        sig = mat.signature
        b_pad_step = int(getattr(sig, "b_pad", 0) or decode_batch_bucket(max(1, len(acts))))
        if sig.mode == "dspark":
            try:
                self.engine.commit_dspark_materialized(
                    sig.session_ids, mat.input_tokens, mat.emitted_tokens, b_pad=sig.b_pad
                )
            except TypeError:
                self.engine.commit_dspark_materialized(
                    sig.session_ids, mat.input_tokens, mat.emitted_tokens
                )
            self._record_dspark_split_step(
                acts,
                mat.emitted_tokens,
                b_pad=b_pad_step,
                use_adaptive=bool(getattr(sig, "use_adaptive", False)),
            )
            draft_k_cur = max(1, int(sig.verify_q) - 1)
            live_rows = [toks for toks in mat.emitted_tokens if toks]
            if live_rows:
                acc_drafts = sum(max(0, len(toks) - 1) for toks in live_rows)
                # Truncated-geometric Bernoulli trials: `acc` accepts + 1 rejection (capped at `draft_k`).
                draft_trials = sum(min(draft_k_cur, max(0, len(toks) - 1) + 1) for toks in live_rows)
                self._draft_ctrl.update_acceptance(acc_drafts, draft_trials)
        else:
            self.engine.commit_plain_materialized(
                sig.session_ids, mat.input_tokens, mat.emitted_tokens
            )
            for act in acts:
                act.req.padded_batch_size = max(act.req.padded_batch_size, b_pad_step)

        survivors: list[_ActiveDecode] = []
        defer_close = self._pipeline.has_in_flight
        for act, toks in zip(acts, mat.emitted_tokens):
            if not toks:
                continue
            act.consecutive_page_deferrals = 0
            try:
                if self._scan_emitted_tokens_o1(
                    act,
                    toks,
                    max_ctx,
                    detok_entries,
                    defer_close_if_inflight=defer_close,
                ):
                    survivors.append(act)
            except Exception as exc:
                self._fail_decode_row(act, exc, detok_entries)
        self.decode_steps_dispatched += 1
        self._beat_watchdog("decode", decode_step=True)
        return survivors

    def _fail_decode_group(
        self, acts: Sequence[_ActiveDecode], error: str, detok_entries: list[PackedDetokEntry],
    ) -> None:
        self._note_capacity_wake()
        for act in acts:
            if not act.finished:
                self._abort_engine_session(act.session_id)
                detok_entries.append(PackedDetokEntry(act=act, token_ids=(), error_message=error))

    def _fail_decode_row(
        self, act: _ActiveDecode, exc: Exception, detok_entries: list[PackedDetokEntry]
    ) -> None:
        """Fail one decode stream alone; batch siblings keep going."""
        act.finished = True
        self._abort_engine_session(act.session_id)
        self._note_capacity_wake()
        print(
            f"[tpu-v3-scheduler] Decode row {act.session_id} failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
        detok_entries.append(
            PackedDetokEntry(act=act, token_ids=(), error_message=str(exc))
        )

    def _flush_pipeline_if_active(
        self, max_ctx: int, detok_entries: list[PackedDetokEntry]
    ) -> None:
        """Drain any in-flight async decode step before prefill, admission, or batch change."""
        cur = self._pipeline.in_flight
        if cur is None:
            return
        acts: Tuple[_ActiveDecode, ...] = cur.user_context
        sig = cur.signature
        try:
            self._beat_watchdog("decode")
            mat = self._pipeline.flush()
            if mat is None:
                return
            survivors = self._process_materialized_pipeline_step(
                mat, acts, max_ctx, detok_entries
            )
            in_batch_ids = set(sig.session_ids)
            other_acts = [a for a in self._active if a.session_id not in in_batch_ids]
            self._active = other_acts + survivors
        except Exception as exc:
            err_msg = str(exc)
            print(
                f"[tpu-v3-scheduler] Async pipeline flush error: {err_msg}",
                file=sys.stderr,
                flush=True,
            )
            self._reset_pipeline_after_error()
            in_batch_ids = set(sig.session_ids)
            self._fail_decode_group(acts, err_msg, detok_entries)
            self._active = [a for a in self._active if a.session_id not in in_batch_ids]

    def _cleanup_on_stop(self) -> None:
        self._pending_async_prefill = None
        detok_entries: list[PackedDetokEntry] = []
        if self._pipeline.has_in_flight:
            max_ctx = int(getattr(self.engine, "max_context", 294_912))
            self._flush_pipeline_if_active(max_ctx, detok_entries)
        for act in self._active:
            self._abort_engine_session(act.session_id)
            detok_entries.append(PackedDetokEntry(act=act, token_ids=(), cancelled=True))
        self._active.clear()
        if detok_entries:
            self._detok_queue.put(PackedDetokBatch(entries=tuple(detok_entries)))

        while self._prefilling:
            job = self._prefilling.popleft()
            self._abort_engine_session(job.session_id)
            _finish_req_once(job.req)

        self._drain_inbox()
        while self._pending:
            req = self._pending.popleft()
            if getattr(req, "prefill_viability_check", None) is not None:
                try:
                    req.prefill_viability_check(-1)
                except Exception:
                    pass
            _finish_req_once(req)

        for paused in self._preemptor.paused_sessions:
            try:
                self._preemptor.discard_paused(self.engine, paused.session_id)
            except Exception:
                pass
            _finish_req_once(paused.req)
        self._preemptor._paused.clear()

    def _run_loop(self) -> None:
        try:
            while not self._stop_ev.is_set():
                try:
                    self._expire_deadline_requests()
                    if (
                        not self._active
                        and not self._prefilling
                        and not self._pipeline.has_in_flight
                        and self._autopin_queue.empty()
                    ):
                        self._beat_watchdog("idle", active_work=0, loop_tick=True)
                        enforce_mem_idle = getattr(self.engine, "maybe_enforce_memory_pressure", None)
                        if callable(enforce_mem_idle):
                            enforce_mem_idle()
                        if not self._pending and not self._preemptor.paused_sessions:
                            try:
                                first = self._inbox.get(timeout=0.05)
                            except queue.Empty:
                                continue
                            if first is None:
                                continue
                            self._accept_pending(first)
                            if self._inbox.empty():
                                time.sleep(0.00005)
                        else:
                            # Requests are queued but capacity is blocked: sleep on the
                            # inbox instead of busy-spinning admission checks.
                            self._wait_for_work()
                            # 50 us micro-coalesce on idle wakeup so same-turn asyncio burst
                            # submissions enter `_pending` together before first TPU dispatch.
                            time.sleep(0.00005)

                    self._beat_watchdog(loop_tick=True)
                    refresh_hbm = getattr(self.engine, "maybe_refresh_cached_hbm", None)
                    if callable(refresh_hbm):
                        refresh_hbm()
                    enforce_mem = getattr(self.engine, "maybe_enforce_memory_pressure", None)
                    if callable(enforce_mem):
                        enforce_mem()
                    max_ctx = int(getattr(self.engine, "max_context", 327_680))

                    # 0. Warm 1-step async host<->TPU decode pipeline steady-state fast path:
                    #    Dispatch step `t+1` from on-device `next_meta` BEFORE blocking to
                    #    materialize step `t`, eliminating the ~0.9-1.16 ms inter-step host bubble!
                    t_dec_iter0 = time.perf_counter()
                    ran_decode_step = False
                    if self._pipeline.has_in_flight:
                        self._drain_inbox()
                        detok_entries: list[PackedDetokEntry] = []
                        in_flight = self._pipeline.in_flight
                        assert in_flight is not None
                        sig = in_flight.signature
                        acts: Tuple[_ActiveDecode, ...] = in_flight.user_context
                        prefill_due = self._is_prefill_interleave_due()
                        batch_unchanged = (
                            len(self._active) == len(acts)
                            and all(
                                a.session_id == sid
                                for a, sid in zip(self._active, sig.session_ids)
                            )
                        )
                        draft_switched_off = False
                        if batch_unchanged and sig.mode == "dspark" and len(acts) >= 16:
                            max_sl = max(
                                (self._session_len(sid) for sid in sig.session_ids),
                                default=1024,
                            )
                            if self._draft_ctrl.select(len(acts), max(max_sl, 1)) == 0:
                                draft_switched_off = True

                        sessions_map = getattr(self.engine, "sessions", {})
                        can_chain = (
                            batch_unchanged
                            and (not draft_switched_off)
                            and (not self._holds_lookahead_for_thinking_guard(acts))
                            and self._pipeline.can_pipeline_step(
                                mode=sig.mode,
                                session_ids=sig.session_ids,
                                sessions=sessions_map,
                                temperatures=sig.temperatures,
                                top_ps=sig.top_ps,
                                shared_p=sig.shared_p,
                                b_pad=sig.b_pad,
                                pb=sig.pb,
                                step_max_tokens=sig.step_max_tokens,
                                max_context=max_ctx,
                                prefill_due=prefill_due,
                                active_decodes=acts,
                                stochastic_mode=sig.stochastic_mode,
                                use_adaptive=sig.use_adaptive,
                            )
                        )
                        if can_chain:
                            try:
                                self._beat_watchdog("decode")
                                if sig.mode == "dspark":
                                    prev_h, _ = self._pipeline.enqueue_lookahead(
                                        lambda nm, _s=sig: self.engine.submit_dspark_step_from_meta(_s, nm),
                                        user_context=acts,
                                    )
                                else:
                                    prev_h, _ = self._pipeline.enqueue_lookahead(
                                        lambda nm, _s=sig: self.engine.submit_plain_step_from_meta(_s, nm),
                                        user_context=acts,
                                    )
                                mat = self._pipeline.materialize(prev_h)
                                t_post0 = time.perf_counter()
                                survivors = self._process_materialized_pipeline_step(
                                    mat, acts, max_ctx, detok_entries
                                )
                                self._active = survivors
                                if detok_entries:
                                    self._detok_queue.put(
                                        PackedDetokBatch(entries=tuple(detok_entries))
                                    )
                                self.last_host_post_step_us = (
                                    time.perf_counter() - t_post0
                                ) * 1e6
                                self._record_completed_decode_step(
                                    time.perf_counter() - t_dec_iter0,
                                    has_waiting_prefill=bool(self._prefilling or self._pending),
                                    has_heavy_backlog=self._has_heavy_prefill_backlog(),
                                )
                                if self._prefilling:
                                    self._decode_steps_since_prefill += 1
                                else:
                                    self._decode_steps_since_prefill = 0
                                continue
                            except Exception as exc:
                                err_msg = str(exc)
                                print(
                                    f"[tpu-v3-scheduler] Async pipelined decode error: {err_msg}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                self._reset_pipeline_after_error()
                                self._fail_decode_group(acts, err_msg, detok_entries)
                                self._active = []
                                if detok_entries:
                                    self._detok_queue.put(
                                        PackedDetokBatch(entries=tuple(detok_entries))
                                    )
                                continue

                        # Drain in-flight step cleanly before prefill, admission, or batch/regime change
                        self._flush_pipeline_if_active(max_ctx, detok_entries)
                        ran_decode_step = True
                        if detok_entries:
                            self._detok_queue.put(
                                PackedDetokBatch(entries=tuple(detok_entries))
                            )
                    else:
                        self._admit_pending()
                        # Measure decode wall time strictly AFTER admission/Tier-2 restore so
                        # restore/begin_prefill latency never falsely credits prefill budget.
                        t_dec_iter0 = time.perf_counter()

                        # 1. Run ONE batched decode step across all active streams with < 50 us host post-step
                        if self._active:
                            detok_entries = []
                            self._active, dspark_meta, plain_meta = pack_decode_step(
                                self.engine, self._active, self.use_dspark, self._abort_engine_session,
                                max_ctx, detok_entries,
                            )
                            dspark_meta, plain_meta, deferred_for_pages = self._partition_decode_by_page_budget(
                                dspark_meta, plain_meta
                            )

                            still_active: list[_ActiveDecode] = []

                            if dspark_meta.acts and len(dspark_meta.acts) >= 16:
                                max_sl = max(
                                    (self._session_len(sid) for sid in dspark_meta.session_ids),
                                    default=1024,
                                )
                                if self._draft_ctrl.select(len(dspark_meta.acts), max(max_sl, 1)) == 0:
                                    plain_meta = PackedDecodeStepMeta(
                                        acts=plain_meta.acts + dspark_meta.acts,
                                        session_ids=plain_meta.session_ids + dspark_meta.session_ids,
                                        input_tokens=plain_meta.input_tokens + dspark_meta.input_tokens,
                                        temperatures=plain_meta.temperatures + dspark_meta.temperatures,
                                        top_ps=plain_meta.top_ps + dspark_meta.top_ps,
                                        has_stochastic=(plain_meta.has_stochastic or dspark_meta.has_stochastic),
                                    )
                                    dspark_meta = PackedDecodeStepMeta.empty()

                            ds_groups = (
                                partition_batch_by_sampling_regime_v3(dspark_meta.acts).groups
                                if dspark_meta.acts
                                else ()
                            )
                            can_use_async_cold = (
                                self._supports_async_pipeline
                                and (
                                    (len(ds_groups) == 1 and not plain_meta.acts)
                                    or (not ds_groups and bool(plain_meta.acts))
                                )
                            )

                            if can_use_async_cold:
                                sessions_map = getattr(self.engine, "sessions", {})
                                if ds_groups:
                                    grp = ds_groups[0]
                                    grp_acts_t = tuple(grp.items)
                                    grp_sids = [a.session_id for a in grp_acts_t]
                                    grp_toks = [a.next_input_token for a in grp_acts_t]
                                    grp_temps = list(grp.temperatures) if grp.stochastic_mode != "greedy" else None
                                    grp_tps = list(grp.top_ps) if grp.stochastic_mode != "greedy" else None
                                    grp_ig = [a.req.ignore_eos for a in grp_acts_t]
                                    grp_kw: dict[str, Any] = {
                                        "temperatures": grp_temps,
                                        "top_ps": grp_tps,
                                    }
                                    if any(grp_ig) and self._submit_dspark_accepts_ignore_eos:
                                        grp_kw["ignore_eos"] = grp_ig
                                    try:
                                        self._beat_watchdog("decode")
                                        sig, emitted_dev, n_acc_dev, next_meta_dev = self.engine.submit_dspark_step(
                                            grp_sids,
                                            grp_toks,
                                            **grp_kw,
                                        )
                                        h0 = self._pipeline.submit_initial(
                                            sig,
                                            emitted_dev,
                                            n_acc_dev,
                                            next_meta_dev,
                                            input_tokens=grp_toks,
                                            user_context=grp_acts_t,
                                        )
                                        self._drain_inbox()
                                        prefill_due = self._is_prefill_interleave_due()
                                        if (
                                            not self._holds_lookahead_for_thinking_guard(grp_acts_t)
                                            and self._pipeline.can_pipeline_step(
                                            mode=sig.mode,
                                            session_ids=sig.session_ids,
                                            sessions=sessions_map,
                                            temperatures=sig.temperatures,
                                            top_ps=sig.top_ps,
                                            shared_p=sig.shared_p,
                                            b_pad=sig.b_pad,
                                            pb=sig.pb,
                                            step_max_tokens=sig.step_max_tokens,
                                            max_context=max_ctx,
                                            prefill_due=prefill_due,
                                            active_decodes=grp_acts_t,
                                            stochastic_mode=sig.stochastic_mode,
                                            use_adaptive=sig.use_adaptive,
                                        )):
                                            h0, _ = self._pipeline.enqueue_lookahead(
                                                lambda nm, _s=sig: self.engine.submit_dspark_step_from_meta(_s, nm),
                                                user_context=grp_acts_t,
                                            )
                                        mat = self._pipeline.materialize(h0)
                                        t_post0 = time.perf_counter()
                                        still_active = self._process_materialized_pipeline_step(
                                            mat, grp_acts_t, max_ctx, detok_entries
                                        )
                                    except KVPagePoolExhausted as exc:
                                        t_post0 = time.perf_counter()
                                        self._set_aside_page_starved(
                                            grp_acts_t, exc.session_ids, still_active, detok_entries
                                        )
                                    except Exception as exc:
                                        t_post0 = time.perf_counter()
                                        err_msg = str(exc)
                                        print(
                                            f"[tpu-v3-scheduler] DSpark async decode batch error: {err_msg}",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                                        self._reset_pipeline_after_error()
                                        self._fail_decode_group(grp_acts_t, err_msg, detok_entries)
                                else:
                                    pl_acts_t = tuple(plain_meta.acts)
                                    pl_ig = [a.req.ignore_eos for a in pl_acts_t]
                                    pl_kw: dict[str, Any] = {
                                        "temperatures": plain_meta.temperatures,
                                        "top_ps": plain_meta.top_ps,
                                    }
                                    if any(pl_ig) and self._submit_plain_accepts_ignore_eos:
                                        pl_kw["ignore_eos"] = pl_ig
                                    try:
                                        self._beat_watchdog("decode")
                                        sig, tok_dev, next_meta_dev = self.engine.submit_plain_step(
                                            plain_meta.session_ids,
                                            plain_meta.input_tokens,
                                            **pl_kw,
                                        )
                                        h0 = self._pipeline.submit_initial(
                                            sig,
                                            tok_dev,
                                            None,
                                            next_meta_dev,
                                            input_tokens=plain_meta.input_tokens,
                                            user_context=pl_acts_t,
                                        )
                                        self._drain_inbox()
                                        prefill_due = self._is_prefill_interleave_due()
                                        if (
                                            not (self.use_dspark and plain_meta.has_forced_plain_once)
                                            and not self._holds_lookahead_for_thinking_guard(pl_acts_t)
                                            and self._pipeline.can_pipeline_step(
                                            mode=sig.mode,
                                            session_ids=sig.session_ids,
                                            sessions=sessions_map,
                                            temperatures=sig.temperatures,
                                            top_ps=sig.top_ps,
                                            shared_p=sig.shared_p,
                                            b_pad=sig.b_pad,
                                            pb=sig.pb,
                                            step_max_tokens=sig.step_max_tokens,
                                            max_context=max_ctx,
                                            prefill_due=prefill_due,
                                            active_decodes=pl_acts_t,
                                            stochastic_mode=sig.stochastic_mode,
                                            use_adaptive=False,
                                        )):
                                            h0, _ = self._pipeline.enqueue_lookahead(
                                                lambda nm, _s=sig: self.engine.submit_plain_step_from_meta(_s, nm),
                                                user_context=pl_acts_t,
                                            )
                                        mat = self._pipeline.materialize(h0)
                                        t_post0 = time.perf_counter()
                                        still_active = self._process_materialized_pipeline_step(
                                            mat, pl_acts_t, max_ctx, detok_entries
                                        )
                                    except KVPagePoolExhausted as exc:
                                        t_post0 = time.perf_counter()
                                        self._set_aside_page_starved(
                                            pl_acts_t, exc.session_ids, still_active, detok_entries
                                        )
                                    except Exception as exc:
                                        t_post0 = time.perf_counter()
                                        err_msg = str(exc)
                                        print(
                                            f"[tpu-v3-scheduler] Plain async decode batch error: {err_msg}",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                                        self._reset_pipeline_after_error()
                                        self._fail_decode_group(pl_acts_t, err_msg, detok_entries)
                            else:
                                if ds_groups:
                                    t_post0 = time.perf_counter()
                                    dk_fn = getattr(self.engine, "draft_k_for_batch", None)
                                    for grp in ds_groups:
                                        grp_acts = grp.items
                                        grp_sids = [a.session_id for a in grp_acts]
                                        grp_toks = [a.next_input_token for a in grp_acts]
                                        b_pad_g = decode_batch_bucket(len(grp_acts))
                                        draft_k_cur = max(
                                            1,
                                            int(dk_fn(b_pad_g))
                                            if callable(dk_fn)
                                            else int(getattr(self.engine, "draft_depth", 7) or 7),
                                        )
                                        survivor_start = len(still_active)
                                        try:
                                            self._beat_watchdog("decode")
                                            ds_ig = [a.req.ignore_eos for a in grp_acts]
                                            ds_kw: dict[str, Any] = {}
                                            if grp.stochastic_mode != "greedy":
                                                ds_kw["temperatures"] = list(grp.temperatures)
                                                ds_kw["top_ps"] = list(grp.top_ps)
                                            if any(ds_ig) and self._decode_dspark_accepts_ignore_eos:
                                                ds_kw["ignore_eos"] = ds_ig
                                            emitted_lists = self.engine.decode_step_dspark(
                                                grp_sids,
                                                grp_toks,
                                                **ds_kw,
                                            )
                                            t_post0 = time.perf_counter()
                                            use_adapt_fn = getattr(self.engine, "uses_adaptive_verify", None)
                                            use_adapt_cur = (
                                                bool(use_adapt_fn())
                                                if callable(use_adapt_fn)
                                                else bool(getattr(self.engine, "enable_adaptive_verify", False))
                                            )
                                            self._record_dspark_split_step(
                                                grp_acts,
                                                emitted_lists,
                                                b_pad=int(b_pad_g),
                                                use_adaptive=use_adapt_cur,
                                            )
                                            acc_drafts = sum(max(0, len(toks) - 1) for toks in emitted_lists)
                                            draft_trials = sum(
                                                min(draft_k_cur, max(0, len(toks) - 1) + 1)
                                                for toks in emitted_lists
                                                if toks
                                            )
                                            if draft_trials > 0:
                                                self._draft_ctrl.update_acceptance(acc_drafts, draft_trials)
                                            for act, toks in zip(grp_acts, emitted_lists):
                                                act.consecutive_page_deferrals = 0
                                                try:
                                                    if self._scan_emitted_tokens_o1(act, toks, max_ctx, detok_entries):
                                                        still_active.append(act)
                                                except Exception as exc:
                                                    self._fail_decode_row(act, exc, detok_entries)
                                            self.decode_steps_dispatched += 1
                                            self._beat_watchdog("decode", decode_step=True)
                                        except KVPagePoolExhausted as exc:
                                            t_post0 = time.perf_counter()
                                            del still_active[survivor_start:]
                                            self._set_aside_page_starved(
                                                grp_acts, exc.session_ids, still_active, detok_entries
                                            )
                                        except Exception as exc:
                                            t_post0 = time.perf_counter()
                                            err_msg = str(exc)
                                            print(
                                                f"[tpu-v3-scheduler] DSpark decode batch error: {err_msg}",
                                                file=sys.stderr,
                                                flush=True,
                                            )
                                            del still_active[survivor_start:]
                                            self._fail_decode_group(grp_acts, err_msg, detok_entries)
                                else:
                                    t_post0 = time.perf_counter()

                                if plain_meta.acts:
                                    survivor_start = len(still_active)
                                    try:
                                        self._beat_watchdog("decode")
                                        pl_ig_sync = [a.req.ignore_eos for a in plain_meta.acts]
                                        pl_sync_kw: dict[str, Any] = {
                                            "temperatures": plain_meta.temperatures,
                                            "top_ps": plain_meta.top_ps,
                                        }
                                        if any(pl_ig_sync) and self._decode_plain_accepts_ignore_eos:
                                            pl_sync_kw["ignore_eos"] = pl_ig_sync
                                        next_toks = self.engine.decode_step_plain(
                                            plain_meta.session_ids,
                                            plain_meta.input_tokens,
                                            **pl_sync_kw,
                                        )
                                        t_post0 = time.perf_counter()
                                        b_pad_p = decode_batch_bucket(max(1, len(plain_meta.acts)))
                                        for act, nxt in zip(plain_meta.acts, next_toks):
                                            act.req.padded_batch_size = max(act.req.padded_batch_size, int(b_pad_p))
                                            act.consecutive_page_deferrals = 0
                                            try:
                                                if self._scan_emitted_tokens_o1(act, (nxt,), max_ctx, detok_entries):
                                                    still_active.append(act)
                                            except Exception as exc:
                                                self._fail_decode_row(act, exc, detok_entries)
                                        self.decode_steps_dispatched += 1
                                        self._beat_watchdog("decode", decode_step=True)
                                    except KVPagePoolExhausted as exc:
                                        t_post0 = time.perf_counter()
                                        del still_active[survivor_start:]
                                        self._set_aside_page_starved(
                                            plain_meta.acts, exc.session_ids, still_active, detok_entries
                                        )
                                    except Exception as exc:
                                        t_post0 = time.perf_counter()
                                        err_msg = str(exc)
                                        print(
                                            f"[tpu-v3-scheduler] Plain decode batch error: {err_msg}",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                                        del still_active[survivor_start:]
                                        self._fail_decode_group(plain_meta.acts, err_msg, detok_entries)

                            if deferred_for_pages:
                                # Fix 1(c): when an active decode row hits `consecutive_page_deferrals >= 4`
                                # and another active decode holds more pages or higher VTC virtual time,
                                # suspend that victim to Host DDR5 so the starved decode finishes its turn!
                                sel_dec_fn = getattr(self._preemptor, "select_page_pressure_victims", None)
                                remaining_deferred = list(deferred_for_pages)
                                if callable(sel_dec_fn):
                                    starved_4 = [
                                        a
                                        for a in remaining_deferred
                                        if int(getattr(a, "consecutive_page_deferrals", 0)) >= 4
                                    ]
                                    for s_act in starved_4:
                                        if s_act not in remaining_deferred:
                                            continue
                                        peer_pool = [
                                            a
                                            for a in (still_active + remaining_deferred)
                                            if a.session_id != s_act.session_id and not a.finished
                                        ]
                                        vics = sel_dec_fn(
                                            peer_pool,
                                            needed_pages=2,
                                            engine=self.engine,
                                            vtc=self._vtc,
                                            exclude_session_ids={s_act.session_id},
                                            require_more_pages_or_vtc_than=s_act,
                                            emergency=True,
                                        )
                                        if vics:
                                            vic = vics[0]
                                            try:
                                                self._suspend_decode_to_host(vic, page_pressure=True)
                                                still_active = [
                                                    a for a in still_active if a.session_id != vic.session_id
                                                ]
                                                remaining_deferred = [
                                                    a for a in remaining_deferred if a.session_id != vic.session_id
                                                ]
                                                s_act.consecutive_page_deferrals = 0
                                                break
                                            except Exception as exc:
                                                print(
                                                    f"[tpu-v3-scheduler] Decode starvation preempt {vic.session_id} skipped: {exc}",
                                                    file=sys.stderr,
                                                    flush=True,
                                                )

                                starved_deferred_ids = [
                                    a.session_id
                                    for a in remaining_deferred
                                    if int(getattr(a, "consecutive_page_deferrals", 0)) >= MAX_DECODE_PAGE_DEFERRALS
                                ]
                                if starved_deferred_ids:
                                    self._set_aside_page_starved(
                                        remaining_deferred,
                                        starved_deferred_ids,
                                        still_active,
                                        detok_entries,
                                    )
                                else:
                                    still_active.extend(remaining_deferred)
                            self._active = still_active
                            ran_decode_step = bool(dspark_meta.acts or plain_meta.acts)
                            if detok_entries:
                                self._detok_queue.put(PackedDetokBatch(entries=tuple(detok_entries)))
                            self.last_host_post_step_us = (time.perf_counter() - t_post0) * 1e6

                    dec_wall_s = time.perf_counter() - t_dec_iter0

                    # 2. Admit newly arrived requests & interleave wall-time-paced prefill when pipeline is idle!
                    if not self._pipeline.has_in_flight:
                        self._admit_pending()
                        heavy_backlog = self._has_heavy_prefill_backlog()
                        if ran_decode_step:
                            self._record_completed_decode_step(
                                dec_wall_s,
                                has_waiting_prefill=bool(self._prefilling),
                                has_heavy_backlog=heavy_backlog,
                            )
                        if self._prefilling:
                            if self._active and ran_decode_step:
                                self._decode_steps_since_prefill += 1
                                if self._storm_guard.should_interleave_prefill(
                                    has_active_decode=True,
                                    has_warm_prefill=self._has_short_warm_waiting_prefill(),
                                    has_heavy_backlog=heavy_backlog,
                                    active_decode_count=len(self._active),
                                    backlog_jobs=len(self._prefilling),
                                ):
                                    self._decode_steps_since_prefill = 0
                                    total_rem_pf = sum(
                                        prefill.remaining_prefill_tokens(self.engine, j) for j in self._prefilling
                                    )
                                    if (
                                        heavy_backlog
                                        and self.prefill_token_budget >= 2048
                                        and (total_rem_pf >= 4096 or len(self._prefilling) >= 2)
                                    ):
                                        step_budget = max(self.backlog_prefill_token_budget, 4096)
                                    elif heavy_backlog:
                                        step_budget = self.backlog_prefill_token_budget
                                    elif len(self._prefilling) >= 2 or self._has_warm_waiting_prefill():
                                        step_budget = max(self.active_prefill_token_budget, min(self.idle_prefill_token_budget, 2048))
                                    else:
                                        step_budget = self.active_prefill_token_budget
                                    self._storm_guard.record_prefill_slice(
                                        self._step_prefill_chunk(step_budget, while_decode_active=True),
                                        while_decode_active=True,
                                    )
                            else:
                                self._decode_steps_since_prefill = 0
                                total_rem_pf = sum(
                                    prefill.remaining_prefill_tokens(self.engine, j) for j in self._prefilling
                                )
                                idle_budget = (
                                    max(self.idle_prefill_token_budget, 4096)
                                    if (
                                        self.prefill_token_budget >= 2048
                                        and (total_rem_pf >= 4096 or len(self._prefilling) >= 2)
                                    )
                                    else self.idle_prefill_token_budget
                                )
                                self._storm_guard.record_prefill_slice(
                                    self._step_prefill_chunk(idle_budget, while_decode_active=False),
                                    while_decode_active=False,
                                )
                        else:
                            self._decode_steps_since_prefill = 0
                            self._pending_async_prefill = None
                            self._storm_guard.reset_idle()
                    else:
                        if ran_decode_step or self._active:
                            self._record_completed_decode_step(
                                dec_wall_s,
                                has_waiting_prefill=bool(self._prefilling or self._pending),
                                has_heavy_backlog=self._has_heavy_prefill_backlog(),
                            )
                        if self._prefilling:
                            self._decode_steps_since_prefill += 1
                        else:
                            self._decode_steps_since_prefill = 0
                            self._pending_async_prefill = None
                            self._storm_guard.reset_idle()
                except Exception as exc:
                    print(
                        f"[tpu-v3-scheduler] Unexpected scheduler loop error: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(0.01)
        finally:
            try:
                self._cleanup_on_stop()
            finally:
                self._detok_queue.put(None)


V3ContinuousScheduler = AsyncLiveTPUv3Scheduler


__all__ = [
    "AsyncLiveTPUv3Scheduler",
    "AsyncTokenStream",
    "DualAsyncQueue",
    "IncrementalTokenizerDecoder",
    "PackedDecodeStepMeta",
    "PackedDetokBatch",
    "PackedDetokEntry",
    "V3ContinuousScheduler",
    "_AsyncOutQueue",
    "aget_stream_item",
    "compute_v3_hbm_kv_budget",
    "recommend_global_kv_pages",
    "resolve_stop_token_ids",
]
