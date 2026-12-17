# cython: annotation_typing=False
"""Coordinate admission, prefill and decode on a single device-dispatch thread.

Only this loop mutates the live request lists. HTTP observes a SchedulerStatus
sample and receives tokens via scheduler.stream. The detokenizer consumes packed
batches independently, so text parsing cannot delay device dispatch.
"""

from __future__ import annotations

import asyncio
import queue
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from typing import Any, Optional, Tuple

from torad_tpu.cache.paging.sizing import compute_v3_hbm_kv_budget, recommend_global_kv_pages
from torad_tpu.cache.prefix.pages import compute_page_hashes
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.config.engine import DEFAULT_MAX_BATCH_SIZE
from torad_tpu.engine.interface import Engine, PipelinedDecode, SessionSlotUnavailable
from torad_tpu.engine.pipeline import AsyncDecodePipelineController, InFlightDecodeHandle
from torad_tpu.models.inkling2_small.chat import Inkling2StreamParser
from torad_tpu.scheduler import prefill
from torad_tpu.scheduler.admission import (
    KVPagePoolExhausted,
    PrefixAwareAdmissionControllerV3,
    V3_GREEDY_TEMP_EPS,
    decompose_engine_page_pool_v3,
    engine_tracks_kv_pages_v3,
    page_counts,
)
from torad_tpu.scheduler.decode import pack_decode_step, partition_decode_by_page_budget
from torad_tpu.scheduler.delivery import DecodeDelivery, hold_for_thinking
from torad_tpu.scheduler.detokenizer import Detokenizer
from torad_tpu.scheduler.dispatch import DecodedBatch, DecodeDispatcher
from torad_tpu.scheduler.fairness import BatchAwareDraftControllerV3, VirtualTokenCounterSchedulerV3
from torad_tpu.scheduler.interface import SchedulerStatus
from torad_tpu.scheduler.interleave import DEFAULT_HEAVY_MAX_WAIT_S, PrefillStormGuard
from torad_tpu.scheduler.prefix import MIN_SHARED_TOKENS, find_peer_shared_prefix_page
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
from torad_tpu.scheduler.selection import AdmissionDecision, AdmissionRound, cache_epoch, estimate_pending_cold_tokens
from torad_tpu.scheduler.stream import AsyncTokenStream, DualAsyncQueue, _AsyncOutQueue, aget_stream_item
from torad_tpu.scheduler.tokens import IncrementalTokenizerDecoder, resolve_stop_token_ids, resolve_tokenizer_special_ids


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

    # The TPU program samples with one key per packed batch, not per request.
    supports_request_seed = False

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
        self._submit_lock = threading.Lock()
        self.max_wait_s = float(max_wait_s)
        self._active: list[_ActiveDecode] = []
        self._stop_ev = threading.Event()
        # CPU and benchmark engines may not expose device telemetry.
        self._refresh_hbm = getattr(engine, "maybe_refresh_cached_hbm", None)
        self._enforce_memory = getattr(engine, "maybe_enforce_memory_pressure", None)
        self._admission_ctrl = PrefixAwareAdmissionControllerV3(
            max_hol_skips=8, page_size=BLOCKSPEC_PAGE_SIZE
        )
        self._vtc = VirtualTokenCounterSchedulerV3()
        _eng_dd = int(getattr(engine, "draft_depth", 7) or 0)
        _init_dk = _eng_dd if _eng_dd in BatchAwareDraftControllerV3.DRAFT_CHOICES else 7
        self._draft_ctrl = BatchAwareDraftControllerV3(initial_draft_k=_init_dk)
        self._supports_async_pipeline = isinstance(engine, PipelinedDecode)
        self._pipeline = AsyncDecodePipelineController(
            page_size=BLOCKSPEC_PAGE_SIZE,
            close_session_fn=self._try_close_engine_session,
        )
        self._dispatch = DecodeDispatcher(engine, self._pipeline, self._draft_ctrl)
        self._delivery = DecodeDelivery(
            engine, self._pipeline, self._try_close_engine_session, self._vtc, self._draft_ctrl,
            stop_ids=self._stop_token_ids, thinking=self._thinking_token_id, end_message=self._end_message_token_id,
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
        shutdown = getattr(engine, "session_shutdown", None)
        if shutdown is None:
            self._thread.start()
        else:
            shutdown.start_dispatch(self._thread)
        self._detok_thread.start()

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
            # Retirement is a single move. Readers see the live request or its
            # final accounting even if the detokenizer finishes during a disconnect.
            self._requests.pop(req_id, None)
            self._finished_accounting[req_id] = acct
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
        # finish_once takes the stream lock before publishing accounting. Never
        # take that lock under the registry lock in the opposite order.
        return req.accounting_snapshot() if req is not None else None

    @property
    def forced_thinking_closes(self) -> dict[str, int]:
        return self._delivery.forced_thinking_closes

    def dspark_split_totals(self) -> dict[str, dict[str, int]]:
        return self._delivery.dspark_split_totals()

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
        req._on_finish_accounting = self._store_finished_accounting
        with self._submit_lock:
            if not self._stop_ev.is_set():
                self._requests[req_id] = req
                self._inbox.put(req)
                return req_id, q
        # Release a waiting HTTP admission future even if stop raced with submission.
        self._notify_unadmitted(req)
        req.finish_once({"error": "scheduler stopped", "error_code": "scheduler_stopped"})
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
        self.engine.close_session(session_id, commit_turn=commit_turn)
        self._note_capacity_wake()

    def _abort_engine_session(self, session_id: str) -> None:
        self._try_close_engine_session(session_id, commit_turn=False)

    def _salvage_or_abort_prefill_session(self, session_id: str) -> None:
        park_fn = getattr(self.engine, "park_incomplete_prefill_to_host", None)
        sess_map = getattr(self.engine, "sessions", None)
        sess = sess_map.get(session_id) if isinstance(sess_map, dict) else None
        pf_pos = int(getattr(sess, "prefill_pos", 0) or 0) if sess is not None else 0
        if callable(park_fn) and pf_pos >= BLOCKSPEC_PAGE_SIZE:
            try:
                park_fn(session_id)
                self._note_capacity_wake()
                return
            except Exception:
                pass
        self._abort_engine_session(session_id)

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
            self._salvage_or_abort_prefill_session(session_id)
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
            swap_eng: Any = self.engine
            if self._preemptor.discard_paused(swap_eng, session_id):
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
        try:
            swap_eng: Any = self.engine
            self._preemptor.suspend_active_decode(
                swap_eng, act, vtc=self._vtc, page_pressure=page_pressure
            )
        except Exception:
            if act.session_id in self.engine.sessions:
                raise
            # The slot was already released. Retire just its stream; neither a
            # second close nor another decode of this row can be valid.
            self._vtc.complete_request(act.req.vtc_key)
            act.req.finish_once({"error": "could not suspend decode", "error_code": "preemption_failed"})
        else:
            act.consecutive_page_deferrals = 0
            req = getattr(act, "req", None)
            transition = getattr(req, "transition_state", None) or getattr(req, "transition", None)
            if callable(transition):
                transition("paused")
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

    def _begin_prefill(
        self, sid: str, req: _PendingRequest, waiting_peers: Sequence[_PendingRequest],
    ) -> int | None:
        """Return the bound cache hit, or None while a staged restore is unresolved."""
        if self._watchdog_beat_fn is not None:
            self._beat_watchdog("prefill", active_work=self._watchdog_active_work() + 1)
        sess = self.engine.begin_prefill(
            sid, req.prompt_tokens,
            tenant_id=req.tenant_id,
            precomputed_hashes=req.page_hashes or None,
            vision_spans=req.vision_spans,
        )
        restoring = bool(getattr(sess, "pending_tier2_hashes", ()))
        cached = 0 if restoring else max(0, int(getattr(sess, "prefill_pos", 0) or 0))
        req.cached_tokens = cached
        req.resumed = bool(
            cached or getattr(sess, "resumed", False)
            or getattr(sess, "resumed_from_park", False) or getattr(sess, "prefix_cache_hit", False)
        )
        if waiting_peers and len(req.prompt_tokens) - cached > MIN_SHARED_TOKENS:
            targets = getattr(sess, "snapshot_target_pages", None)
            if isinstance(targets, frozenset):
                page = find_peer_shared_prefix_page(
                    req.prompt_tokens, waiting_peers, own_hashes=req.page_hashes
                )
                if page is not None:
                    sess.snapshot_target_pages = targets | frozenset((page,))
        return None if restoring else cached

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
        snap_done, park_done = cache_epoch(self.engine)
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

    def _has_heavy_prefill_backlog(self) -> bool:
        thresh = self._storm_guard.warm_cold_tokens_threshold
        if any(estimate_pending_cold_tokens(self.engine, r, reuse=True) > thresh for r in self._pending):
            return True
        return any(
            prefill.remaining_prefill_tokens(self.engine, job) > thresh
            and prefill.is_heavy_prefill_job(self.engine, job, thresh)
            for job in self._prefilling
        )

    def _pause_admission(self) -> None:
        self._admission_paused_seq = self._capacity_wake_seq
        self._paused_admission_sig = self._admission_readiness_sig(slots_avail=None)
        oldest_wait = max(0.0, time.perf_counter() - min(r.created_at for r in self._pending))
        quantum = self._age_wake_quantum_s(
            slots_avail=self._available_slots(), max_pending_wait_s=DEFAULT_HEAVY_MAX_WAIT_S
        )
        self._paused_age_epoch = int(oldest_wait // quantum)

    def _available_slots(self) -> int:
        return self.max_batch_size - len(self._active) - len(self._prefilling)

    def _suspend_victims(self, victims: Sequence[_ActiveDecode], *, page_pressure: bool) -> bool:
        """Remove only streams whose device slot was relinquished."""
        suspended = set()
        for victim in victims:
            try:
                self._suspend_decode_to_host(victim, page_pressure=page_pressure)
            except Exception as exc:
                print(f"[tpu-v3-scheduler] Preempt {victim.session_id} skipped: {exc}", file=sys.stderr, flush=True)
            else:
                suspended.add(victim.session_id)
        if suspended:
            self._active = [act for act in self._active if act.session_id not in suspended]
        return bool(suspended)

    def _resume_next(self, *, headroom_pages: int | None = None) -> bool:
        if not self._preemptor.can_resume_next(
            self.engine,
            active_count=len(self._active) + len(self._prefilling),
            active_decode_count=len(self._active),
            headroom_pages=headroom_pages,
            vtc=self._vtc,
        ):
            return False
        if self._watchdog_beat_fn is not None:
            self._beat_watchdog("offload", active_work=self._watchdog_active_work() + 1)
        try:
            swap_eng: Any = self.engine
            resumed = self._preemptor.pop_and_resume_next(
                swap_eng, vtc=self._vtc, active_decode_count=len(self._active),
                headroom_pages=headroom_pages,
            )
        except Exception as exc:
            print(f"[tpu-v3-scheduler] Resume paused decode failed: {exc}", file=sys.stderr, flush=True)
            return False
        if resumed is None:
            return False
        resumed.req.transition_state("decoding")
        self._active.append(resumed)
        return True

    def _rebalance_slots(self) -> None:
        if self._preemptor.paused_sessions:
            self._preemptor.prune_cancelled(self.engine)
        if self._pipeline.has_in_flight:
            return
        if self._pending and self._available_slots() <= 0 and self._active and engine_tracks_kv_pages_v3(self.engine):
            lead = min(self._pending, key=lambda r: (r.background, self._vtc.virtual_time(_req_vtc_key(r)), r.created_at))
            victim = self._preemptor.select_preemption_victim(lead, self._active, self._vtc, engine=self.engine)
            if victim is not None:
                targets = [act for act in self._active if act.session_id == victim.session_id]
                self._suspend_victims(targets, page_pressure=False)
        while (
            not self._stop_ev.is_set() and self._available_slots() > 0
            and self._preemptor.paused_sessions and self._paused_is_ahead_of_pending()
        ):
            if not self._resume_next():
                break

    def _select_prefills(self) -> AdmissionDecision:
        now = time.perf_counter()
        pages = self._admission_ctrl if engine_tracks_kv_pages_v3(self.engine) else None
        pending = list(self._pending)
        if pages is not None:
            pending.sort(key=lambda req: self._waiting_rank(req, now))
        admission = AdmissionRound(self.engine, self._storm_guard, pages, pending, self._prefilling, now=now)

        def select() -> AdmissionDecision:
            return admission.select(
                slots=self._available_slots(), active=len(self._active), paused=bool(self._preemptor.paused_sessions),
            )

        decision = select()
        if self._pipeline.has_in_flight:
            return decision
        pressure = decision.pressure
        if pressure is not None:
            victims = self._preemptor.select_page_pressure_victims(
                self._active, needed_pages=pressure.needed_pages, engine=self.engine, vtc=self._vtc,
                incoming_req=pressure.request, incoming_wait_s=max(0.0, now - pressure.request.created_at),
            )
            if self._suspend_victims(victims, page_pressure=True):
                decision = select()
        if decision.resume_headroom is not None:
            self._resume_next(headroom_pages=decision.resume_headroom)
        return decision

    def _admit_pending(self) -> None:
        self._drain_inbox()
        # A blocked dispatch can finish after stop(). Pending requests now belong
        # to shutdown, not to an admission pass inside the retiring tick.
        if self._stop_ev.is_set():
            return
        self._drain_autopin_queue()
        if self._pending:
            cancelled = self._disconnect_reclaimer.prune_cancelled_requests(self._pending)
            if cancelled:
                self._note_capacity_wake()
                for cand in cancelled:
                    self._notify_unadmitted(cand)
                    _finish_req_once(cand)

        self._rebalance_slots()
        if not self._pending:
            return
        slots = self._available_slots()
        if slots <= 0:
            self._pause_admission()
            return
        if self._admission_paused_seq is not None:
            drain = getattr(self.engine, "drain_async_reclaims", None)
            if callable(drain) and drain():
                self._note_capacity_wake()
            elif not self._pending_admission_should_wake(slots_avail=slots):
                return
            self._admission_paused_seq = None
            self._paused_admission_sig = None
            self._paused_age_epoch = 0

        decision = self._select_prefills()
        # A heavy request counts once over its entire wait, even across multiple swaps.
        seen = self._deferred_heavy_req_ids
        seen.intersection_update(r.req_id for r in decision.waiting)
        self._storm_guard.heavy_admission_deferrals += len(decision.deferred_heavy - seen)
        seen.update(decision.deferred_heavy)
        if not decision.ready:
            self._pause_admission()
            return
        self._pending = deque(decision.waiting)
        self._start_prefills(decision)

    def _start_prefills(self, decision: AdmissionDecision) -> None:
        """Open and charge each selected request exactly once on both engine types."""
        for index, req in enumerate(decision.ready):
            if self._stop_ev.is_set():
                # An earlier row may have blocked while opening. Return unstarted
                # rows to the same shutdown drain as all other queued requests.
                self._pending.extend(decision.ready[index:])
                return
            sid = f"sess-{req.req_id}"
            try:
                cached = self._begin_prefill(sid, req, decision.waiting)
                if not self._check_admitted_deadline(req, sid):
                    continue
                if cached is not None:
                    prefill.charge_prefill(req, cached, self._vtc)
                self._prefilling.append(
                    _PrefillJob(
                        req=req,
                        session_id=sid,
                        cached_tokens=req.cached_tokens,
                        admitted_at=time.perf_counter(),
                    )
                )
                req.transition_state("prefilling")
            except SessionSlotUnavailable as exc:
                # No physical slot changed hands. This is temporary capacity
                # pressure, not an internal error or a session to abort.
                self._notify_unadmitted(req)
                req.finish_once({"error": str(exc), "http_status": 503, "error_code": "overloaded"})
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
            self._salvage_or_abort_prefill_session(job.session_id)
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
            is_stochastic=(job.req.temperature > V3_GREEDY_TEMP_EPS),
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
            victims = self._preemptor.select_page_pressure_victims(
                self._active, needed_pages=max(2, int(needed_pages)),
                engine=self.engine, vtc=self._vtc, emergency=True,
            )
            if self._suspend_victims(victims, page_pressure=True):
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

    def _reclaim_prefill_pages(
        self, plan: prefill.PrefillPass, error: KVPagePoolExhausted, max_ctx: int,
        entries: list[PackedDetokEntry],
    ) -> None:
        lead = plan.rows[0].job
        lead.consecutive_page_exhaustions += 1
        recovered = self._recover_prefill_page_exhaustion(
            plan.primary, max_ctx, entries, needed_pages=plan.needed_pages,
        )
        if (
            not recovered and not self._active and len(self._prefilling) == 1
            and not self._preemptor.paused_sessions and lead.consecutive_page_exhaustions >= 8
        ):
            self._prefilling.remove(lead)
            self._fail_unstarted_request(lead.req, lead.session_id, error)

    def _observe_prefill(self, bucket: int, batch: int, prefix_pos: int, elapsed_ms: float) -> None:
        self._prefill_planner.observe_prefill_latency(bucket, batch, elapsed_ms)
        self._storm_guard.observe_prefill_latency(bucket, batch, elapsed_ms, prefix_pos=prefix_pos)

    def _step_prefill_chunk(
        self, token_budget: int, *, while_decode_active: bool | None = None,
    ) -> float:
        """Spend one interleave budget, yielding after one successful pass with active decodes."""
        started = time.perf_counter()
        admission_s = 0.0
        max_ctx = self.engine.max_context
        entries: list[PackedDetokEntry] = []
        after_heavy = had_incomplete = False
        self._pending_async_prefill = None
        # A pass already submitted still owns its result and accounting. Only
        # start another pass while the scheduler accepts device work.
        while self._prefilling and token_budget > 0 and not self._stop_ev.is_set():
            for job in tuple(self._prefilling):
                if job.req.cancelled.is_set():
                    self._prefilling.remove(job)
                    self._salvage_or_abort_prefill_session(job.session_id)
                    job.req.finish_once()
            if not self._prefilling:
                break
            plan = prefill.plan_pass(
                self.engine, self._prefilling, now=time.perf_counter(), active=len(self._active),
                heavy=self._has_heavy_prefill_backlog(), after_heavy=after_heavy, budget=token_budget,
                interactive=self.active_prefill_token_budget, backlog=self.backlog_prefill_token_budget,
            )
            dispatched = time.perf_counter()
            try:
                self._beat_watchdog("prefill")
                results = plan.execute(self.engine)
                self._beat_watchdog("prefill", prefill_step=True)
            except KVPagePoolExhausted as exc:
                self._reclaim_prefill_pages(plan, exc, max_ctx, entries)
                break
            except Exception as exc:
                for row in plan.rows:
                    self._prefilling.remove(row.job)
                    self._fail_unstarted_request(row.job.req, row.job.session_id, exc)
                continue

            sliced_at = time.perf_counter()
            after_heavy = plan.heavy
            batch = len(plan.rows)
            bucket = prefill.latency_bucket(results)
            completed = any(token is not None for _, token in results)
            if self._supports_async_pipeline and not completed and self._active:
                # The next materialized decode reveals device time, not the host enqueue.
                self._pending_async_prefill = (
                    dispatched, sliced_at, bucket, plan.prefix_pos, batch,
                    True if while_decode_active is None else while_decode_active,
                )
            else:
                self._pending_async_prefill = None
                if completed or not self._supports_async_pipeline:
                    self._observe_prefill(bucket, batch, plan.prefix_pos, max(0.01, (sliced_at - dispatched) * 1000))

            published = False
            for row, (count, first) in zip(plan.rows, results, strict=True):
                token_budget -= max(1, int(count))
                published |= row.advance(self.engine, int(count), sliced_at, self._vtc)
                if first is None:
                    had_incomplete = True
                else:
                    self._prefilling.remove(row.job)
                    try:
                        self._activate_after_prefill(row.job, int(first), max_ctx, entries)
                    except Exception as exc:
                        self._fail_unstarted_request(row.job.req, row.job.session_id, exc)

            # Async snapshots signal their own completion. A synchronous boundary
            # must wake a paused follower even when it came from a coalesced row.
            wake = published and self._pending and not getattr(self.engine, "async_snapshots", False)
            if wake:
                self._note_capacity_wake()
            if not self._inbox.empty() or (self._pending and (wake or completed or not self._pending_admission_paused)):
                before = time.perf_counter()
                self._admit_pending()
                admission_s += time.perf_counter() - before
            if self._active:
                break

        if entries:
            self._detok_queue.put(PackedDetokBatch(entries=tuple(entries)))
        if had_incomplete and self._active and not self._supports_async_pipeline:
            wait = getattr(self.engine, "wait_until_idle", None)
            if callable(wait):
                wait()
        return time.perf_counter() - started - admission_s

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
            self._observe_prefill(obs_bucket, obs_batch_size, obs_prefix_pos, total_pf_ms)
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

    def _decode_failed(
        self, acts: Sequence[_ActiveDecode], exc: Exception, entries: list[PackedDetokEntry],
    ) -> None:
        print(f"[tpu-v3-scheduler] Decode failed: {exc}", file=sys.stderr, flush=True)
        if self._pipeline.has_in_flight:
            self._reset_pipeline_after_error()
        self._note_capacity_wake()
        for act in acts:
            if not act.finished:
                self._abort_engine_session(act.session_id)
                entries.append(PackedDetokEntry(act=act, token_ids=(), error_message=str(exc)))

    def _deliver(
        self, batch: DecodedBatch, max_ctx: int, entries: list[PackedDetokEntry],
    ) -> list[_ActiveDecode]:
        survivors = self._delivery.deliver(batch, max_ctx, entries)
        self.decode_steps_dispatched += 1
        self._beat_watchdog("decode", decode_step=True)
        return survivors

    def _can_chain(self, current: InFlightDecodeHandle, max_ctx: int) -> bool:
        self._drain_inbox()
        due = self._is_prefill_interleave_due()
        return (
            not self._stop_ev.is_set()
            and not hold_for_thinking(current.user_context, self._end_message_token_id)
            and self._dispatch.can_chain(current, max_ctx, due)
        )

    def _flush_pipeline_if_active(
        self, max_ctx: int, detok_entries: list[PackedDetokEntry],
    ) -> None:
        current = self._pipeline.in_flight
        if current is None:
            return
        ids = set(current.signature.session_ids)
        other = [act for act in self._active if act.session_id not in ids]
        try:
            self._beat_watchdog("decode")
            batch = self._dispatch.complete(current, chain=False, drain=True)
            other.extend(self._deliver(batch, max_ctx, detok_entries))
        except Exception as exc:
            self._decode_failed(current.user_context, exc, detok_entries)
        self._active = other

    def _continue_decode(self, max_ctx: int, entries: list[PackedDetokEntry]) -> None:
        """A chained step skips admission; draining puts the next tick back under queue control."""
        current = self._pipeline.in_flight
        assert current is not None
        if not self._dispatch.batch_unchanged(current, self._active) or not self._can_chain(current, max_ctx):
            self._flush_pipeline_if_active(max_ctx, entries)
            return
        try:
            self._beat_watchdog("decode")
            batch = self._dispatch.complete(current, chain=True)
            post = time.perf_counter()
            self._active = self._deliver(batch, max_ctx, entries)
            self.last_host_post_step_us = (time.perf_counter() - post) * 1e6
        except Exception as exc:
            self._decode_failed(current.user_context, exc, entries)
            self._active = []

    def _run_decode_groups(self, max_ctx: int, entries: list[PackedDetokEntry]) -> bool:
        self._active, draft, plain = pack_decode_step(
            self.engine, self._active, self.use_dspark, self._abort_engine_session, max_ctx, entries,
        )
        draft, plain = self._dispatch.select_drafting(draft, plain)
        draft, plain, deferred = self._partition_decode_by_page_budget(draft, plain)
        groups = self._dispatch.groups(draft, plain)
        survivors: list[_ActiveDecode] = []
        post = time.perf_counter()
        for group in groups:
            if self._stop_ev.is_set():
                # Keep undispatched rows owned by the shutdown drain.
                survivors.extend(group.acts)
                continue
            try:
                self._beat_watchdog("decode")
                if self._supports_async_pipeline:
                    # Even without lookahead, use the submitted signature: staged warmup
                    # can pad into a different batch bucket with a different draft depth.
                    single = len(groups) == 1
                    current = self._dispatch.submit(group, preallocate_lookahead=single)
                    batch = self._dispatch.complete(current, chain=single and self._can_chain(current, max_ctx))
                else:
                    batch = self._dispatch.synchronous(group)
                post = time.perf_counter()
                survivors.extend(self._deliver(batch, max_ctx, entries))
            except KVPagePoolExhausted as exc:
                post = time.perf_counter()
                if self._pipeline.has_in_flight:
                    self._reset_pipeline_after_error()
                self._set_aside_page_starved(group.acts, exc.session_ids, survivors, entries)
            except Exception as exc:
                post = time.perf_counter()
                self._decode_failed(group.acts, exc, entries)
        if deferred:
            if self._stop_ev.is_set():
                survivors.extend(deferred)
            else:
                survivors = self._recover_deferred_rows(survivors, deferred, entries)
        self._active = survivors
        self.last_host_post_step_us = (time.perf_counter() - post) * 1e6
        return bool(groups)

    def _recover_deferred_rows(
        self, still_active: list[_ActiveDecode], deferred_for_pages: list[_ActiveDecode],
        detok_entries: list[PackedDetokEntry],
    ) -> list[_ActiveDecode]:
        """Release pressure without dropping a decoder or re-packing a completed row."""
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
        return still_active

    def _cleanup_on_stop(self) -> None:
        self._pending_async_prefill = None
        detok_entries: list[PackedDetokEntry] = []
        if self._pipeline.has_in_flight:
            self._flush_pipeline_if_active(self.engine.max_context, detok_entries)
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
            self._notify_unadmitted(req)
            _finish_req_once(req)

        for paused in self._preemptor.paused_sessions:
            try:
                swap_eng_stop: Any = self.engine
                self._preemptor.discard_paused(swap_eng_stop, paused.session_id)
            except Exception:
                pass
            _finish_req_once(paused.req)

    def _interleave_prefill(self, *, decoded: bool, elapsed: float) -> None:
        """Charge decode time, excluding admission and host restores, before spending prefill credit."""
        pipelined = self._pipeline.has_in_flight
        if not pipelined:
            self._admit_pending()
        heavy = self._has_heavy_prefill_backlog()
        if decoded:
            self._record_completed_decode_step(
                elapsed, has_waiting_prefill=bool(self._prefilling or (pipelined and self._pending)),
                has_heavy_backlog=heavy,
            )
        if not self._prefilling:
            self._pending_async_prefill = None
            if not pipelined or not self._pending:
                self._storm_guard.reset_idle()
            return
        if pipelined:
            return

        active = bool(self._active) and decoded
        if active and not self._storm_guard.should_interleave_prefill(
            has_active_decode=True, has_warm_prefill=self._has_short_warm_waiting_prefill(),
            has_heavy_backlog=heavy, active_decode_count=len(self._active), backlog_jobs=len(self._prefilling),
        ):
            return
        budget = prefill.interleave_budget(
            self.engine, self._prefilling, active=active, heavy=heavy,
            normal=self.prefill_token_budget, backlog=self.backlog_prefill_token_budget,
            interactive=self.active_prefill_token_budget, idle=self.idle_prefill_token_budget,
            warm_threshold=self._storm_guard.warm_cold_tokens_threshold,
        )
        duration = self._step_prefill_chunk(budget, while_decode_active=active)
        self._storm_guard.record_prefill_slice(duration, while_decode_active=active)

    def _run_tick(self, max_ctx: int) -> None:
        if not self._pipeline.has_in_flight:
            self._admit_pending()
        start = time.perf_counter()
        entries: list[PackedDetokEntry] = []
        if self._pipeline.has_in_flight:
            self._continue_decode(max_ctx, entries)
            decoded = True
        else:
            decoded = bool(self._active) and self._run_decode_groups(max_ctx, entries)
        if entries:
            self._detok_queue.put(PackedDetokBatch(entries=tuple(entries)))
        self._interleave_prefill(decoded=decoded, elapsed=time.perf_counter() - start)

    def _wake_idle(self) -> bool:
        self._beat_watchdog("idle", active_work=0, loop_tick=True)
        if self._enforce_memory is not None:
            self._enforce_memory()
        if self._pending or self._preemptor.paused_sessions:
            self._wait_for_work()
        else:
            try:
                first = self._inbox.get(timeout=0.05)
            except queue.Empty:
                return False
            if first is None:
                return False
            self._accept_pending(first)
            if not self._inbox.empty():
                return True
        # Let same-turn submissions arrive together before the first dispatch.
        time.sleep(0.00005)
        return True

    def _run_loop(self) -> None:
        try:
            while not self._stop_ev.is_set():
                self._expire_deadline_requests()
                if not (self._active or self._prefilling or self._pipeline.has_in_flight):
                    if self._autopin_queue.empty() and not self._wake_idle():
                        continue
                self._beat_watchdog(loop_tick=True)
                if self._refresh_hbm is not None:
                    self._refresh_hbm()
                if self._enforce_memory is not None:
                    self._enforce_memory()
                self._run_tick(self.engine.max_context)
        except Exception as exc:
            # Row failures are handled at dispatch. An uncontained failure may follow
            # buffer donation; replaying the tick cannot be assumed safe.
            with self._submit_lock:
                self._stop_ev.set()
                outstanding = self._requests.copy()
            print(f"[tpu-v3-scheduler] Scheduler stopped: {exc}", file=sys.stderr, flush=True)
            for req in outstanding.values():
                req.finish_once({"error": "scheduler failed", "error_code": "scheduler_failed", "http_status": 503})
            if self._pipeline.has_in_flight:
                self._reset_pipeline_after_error()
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
