"""Detect stalled TPU scheduler work and dump Python stacks before a fatal exit."""

from __future__ import annotations

import faulthandler
import inspect
import math
import os
import sys
import threading
import time
import traceback
from typing import Any, Callable, Mapping, Optional

VALID_PHASES: tuple[str, ...] = ("idle", "prefill", "decode", "warmup", "offload")
DEFAULT_WATCHDOG_ENABLED: bool = True
DEFAULT_DECODE_STALL_S: float = 90.0
DEFAULT_PREFILL_STALL_S: float = 120.0
DEFAULT_WARMUP_STALL_S: float = 300.0
DEFAULT_OFFLOAD_STALL_S: float = 120.0
DEFAULT_EXIT_GRACE_S: float = 10.0
DEFAULT_POLL_INTERVAL_S: float = 1.0
WATCHDOG_FATAL_EXIT_CODE: int = 86

_ENV_PREFIX = "TORAD_TPU_WATCHDOG_"
_OPT_OUT = frozenset(("0", "false", "no", "off"))
_UNQUEUED_PHASES = frozenset(("warmup", "offload"))
_MIN_INTERVAL_S = 0.001
_MISSING = object()


def _duration(
    explicit: Optional[float],
    environ: Mapping[str, str],
    name: str,
    default: float,
    minimum: float = _MIN_INTERVAL_S,
) -> float:
    raw = environ.get(_ENV_PREFIX + name, "") if explicit is None else explicit
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(minimum, value) if math.isfinite(value) else default


def _scheduler_stopping(scheduler: Any) -> bool:
    is_set = getattr(getattr(scheduler, "_stop_ev", None), "is_set", None)
    return callable(is_set) and bool(is_set())


def _scheduler_alive(scheduler: Any) -> Optional[bool]:
    is_alive = getattr(getattr(scheduler, "_thread", None), "is_alive", None)
    return bool(is_alive()) if callable(is_alive) else None


def _detok_alive(scheduler: Any) -> Optional[bool]:
    is_alive = getattr(getattr(scheduler, "_detok_thread", None), "is_alive", None)
    return bool(is_alive()) if callable(is_alive) else None


def _engine_compiling(scheduler: Any) -> bool:
    """Return True if the engine has an in-flight XLA `.compile()` (host CPU compile, not ICI hang)."""
    eng = getattr(scheduler, "engine", None)
    in_flight = getattr(eng, "_compiles_in_flight", None)
    if in_flight is None:
        return False
    try:
        return len(in_flight) > 0
    except TypeError:
        return bool(in_flight)


def _queue_work(scheduler: Any) -> Optional[int]:
    """Sample queue lengths without taking any scheduler-owned locks."""
    work = None
    for name in ("_active", "_prefilling", "_pending"):
        requests = getattr(scheduler, name, _MISSING)
        if requests is not _MISSING:
            if work is None:
                work = 0
            try:
                work += len(requests)
            except TypeError:
                # Missing collections on partial schedulers may be set to None.
                pass
    if work is None:
        return None
    pipeline = getattr(scheduler, "_pipeline", None)
    empty = getattr(getattr(scheduler, "_inbox", None), "empty", None)
    return work + int(bool(getattr(pipeline, "has_in_flight", False))) + int(
        callable(empty) and not empty()
    )


class SchedulerHangWatchdogV3:
    """One-shot watchdog. Scheduler heartbeats never inspect queues or do I/O."""

    def __init__(
        self,
        scheduler: Any = None,
        *,
        enabled: Optional[bool] = None,
        decode_stall_s: Optional[float] = None,
        prefill_stall_s: Optional[float] = None,
        warmup_stall_s: Optional[float] = None,
        offload_stall_s: Optional[float] = None,
        exit_grace_s: Optional[float] = None,
        poll_interval_s: Optional[float] = None,
        exit_code: int = WATCHDOG_FATAL_EXIT_CODE,
        on_fatal_hang: Optional[Callable[..., Any]] = None,
        detok_alive_fn: Optional[Callable[[], bool]] = None,
        clock_fn: Callable[[], float] = time.monotonic,
        dump_stream: Optional[Any] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> None:
        env = os.environ if environ is None else environ
        if enabled is None:
            enabled = (
                DEFAULT_WATCHDOG_ENABLED
                and env.get(_ENV_PREFIX + "ENABLED", "1").strip().lower() not in _OPT_OUT
            )
        self._enabled = bool(enabled)
        self._phase_thresholds = {
            "decode": _duration(decode_stall_s, env, "DECODE_STALL_S", DEFAULT_DECODE_STALL_S),
            "prefill": _duration(prefill_stall_s, env, "PREFILL_STALL_S", DEFAULT_PREFILL_STALL_S),
            "warmup": _duration(warmup_stall_s, env, "WARMUP_STALL_S", DEFAULT_WARMUP_STALL_S),
            "offload": _duration(offload_stall_s, env, "OFFLOAD_STALL_S", DEFAULT_OFFLOAD_STALL_S),
        }
        self._exit_grace_s = min(
            threading.TIMEOUT_MAX,
            _duration(exit_grace_s, env, "EXIT_GRACE_S", DEFAULT_EXIT_GRACE_S, minimum=0.0),
        )
        self._poll_interval_s = min(
            threading.TIMEOUT_MAX,
            _duration(poll_interval_s, env, "POLL_INTERVAL_S", DEFAULT_POLL_INTERVAL_S),
        )
        self._exit_code = exit_code
        self._on_fatal_hang = on_fatal_hang
        self._detok_alive_fn = detok_alive_fn
        self._clock_fn = clock_fn
        self._dump_stream = dump_stream

        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._scheduler = scheduler
        self._last_progress_ts = self._last_idle_ts = float(clock_fn())
        self._phase = "idle"
        self._reported_active_work = 0
        self._prefill_steps = self._decode_steps = self._loop_ticks = 0
        self._stall_reason: Optional[str] = None
        self._stalled_at: Optional[float] = None
        self._stall_detected_seconds = 0.0
        self._dump_finished = False
        self._traceback_dumped = False
        self._fatal_triggered = False
        # Oldest in-flight request progress sample, refreshed on loop ticks so a
        # spinning scheduler with no per-request progress is visible to /health.
        self._oldest_request: Optional[dict[str, Any]] = None

    def bind_scheduler(self, scheduler: Any) -> None:
        with self._lock:
            self._scheduler = scheduler

    def _sample_oldest_request(self) -> None:
        """Refresh the oldest in-flight request sample from the bound scheduler."""
        scheduler = self._scheduler
        sampler = getattr(scheduler, "oldest_request_progress", None) if scheduler else None
        sample = None
        if callable(sampler):
            try:
                sample = sampler()
            except Exception:
                sample = None
        self._oldest_request = sample

    def heartbeat(
        self,
        phase: Optional[str] = None,
        *,
        active_work: Optional[int] = None,
        prefill_step: bool = False,
        decode_step: bool = False,
        loop_tick: bool = False,
    ) -> None:
        now = float(self._clock_fn())
        if active_work is not None:
            active_work = max(0, int(active_work))
        if loop_tick and not (prefill_step or decode_step):
            # A bare loop tick is not proof of progress: only real work
            # (prefill slices, decode steps, offloads) may move the clock.
            self._sample_oldest_request()
        with self._lock:
            if not loop_tick or prefill_step or decode_step:
                self._last_progress_ts = max(self._last_progress_ts, now)
            if phase is not None:
                self._phase = phase
            if active_work is not None:
                self._reported_active_work = active_work
                if active_work == 0 and self._phase not in _UNQUEUED_PHASES and self._stall_reason is None:
                    self._last_idle_ts = max(self._last_idle_ts, now)
            if prefill_step:
                self._prefill_steps += 1
            if decode_step:
                self._decode_steps += 1
            if loop_tick:
                self._loop_ticks += 1

    def tick_idle(self) -> None:
        self.heartbeat("idle", active_work=0, loop_tick=True)

    def note_phase(self, phase: str, *, active_work: Optional[int] = None) -> None:
        self.heartbeat(phase, active_work=active_work)

    def record_prefill_chunk(self, *, active_work: Optional[int] = None) -> None:
        self.heartbeat("prefill", active_work=active_work, prefill_step=True)

    def record_decode_step(self, *, active_work: Optional[int] = None) -> None:
        self.heartbeat("decode", active_work=active_work, decode_step=True)

    def _timing_locked(
        self, now: float, queue_work: Optional[int], *, compiling: bool = False
    ) -> tuple[int, float, float]:
        if queue_work is None:
            active_work = self._reported_active_work
        elif self._phase == "idle":
            active_work = queue_work
        else:
            # Non-idle phases may pop a request from scheduler queues while calling into TPU/engine
            # (e.g. begin_prefill or coalesced batched prefill); honor reported work too.
            active_work = max(queue_work, self._reported_active_work)
        if self._phase in _UNQUEUED_PHASES:
            active_work = max(active_work, 1)
        threshold = self._phase_thresholds.get(self._phase, self._phase_thresholds["decode"])
        if compiling:
            threshold = max(threshold, self._phase_thresholds["warmup"])
        if self._stall_reason is not None:
            return active_work, self._stall_detected_seconds, threshold
        if active_work == 0:
            # Busy time starts no earlier than our last idle observation.
            self._last_idle_ts = max(self._last_idle_ts, now)
            return active_work, 0.0, threshold
        stall_s = max(0.0, now - max(self._last_progress_ts, self._last_idle_ts))
        return active_work, stall_s, threshold

    def _detokenizer_alive(self, scheduler: Any = None) -> Optional[bool]:
        if self._detok_alive_fn is not None:
            try:
                return bool(self._detok_alive_fn())
            except Exception:
                # Unavailable liveness telemetry is not evidence that the worker died.
                return None
        sched = self._scheduler if scheduler is None else scheduler
        try:
            return _detok_alive(sched)
        except Exception:
            return None

    def check_once(self) -> bool:
        """Latch and diagnose the first stall; only the background worker can exit."""
        if not self._enabled:
            return False
        with self._lock:
            scheduler = self._scheduler
        alive = _scheduler_alive(scheduler)
        detok_alive = self._detokenizer_alive(scheduler)
        queue_work = _queue_work(scheduler)
        compiling = _engine_compiling(scheduler)
        now = float(self._clock_fn())
        if _scheduler_stopping(scheduler):
            return False
        with self._lock:
            if scheduler is not self._scheduler:
                return False
            if self._stall_reason is not None:
                return True
            if self._stop_ev.is_set():
                return False
            active_work, stall_s, threshold = self._timing_locked(
                now, queue_work, compiling=compiling
            )
            phase = self._phase
            if alive is False:
                reason = "scheduler_thread_dead"
            elif detok_alive is False:
                reason = "detokenizer_thread_dead"
            elif active_work > 0 and stall_s >= threshold:
                reason = f"phase_{phase}_stalled"
            else:
                return False
            self._stall_reason = reason
            self._stalled_at = now
            self._stall_detected_seconds = stall_s
            prefill_steps, decode_steps, loop_ticks = self._prefill_steps, self._decode_steps, self._loop_ticks

        self._dump_diagnostics(
            "[torad-tpu-watchdog] FATAL SCHEDULER HANG DETECTED: "
            f"reason={reason} phase={phase} active_work={active_work} "
            f"stall_seconds={stall_s:.3f} threshold_s={threshold:g} "
            f"prefill_steps={prefill_steps} decode_steps={decode_steps} loop_ticks={loop_ticks} "
            f"scheduler_alive={alive} detokenizer_alive={detok_alive} exit_grace_s={self._exit_grace_s:g}"
        )
        return True

    def _dump_diagnostics(self, header: str) -> None:
        stream = sys.stderr if self._dump_stream is None else self._dump_stream
        dumped = False
        try:
            if stream is None:
                return
            stream.write(header + "\n")
            # faulthandler writes directly to the fd; keep the header first.
            stream.flush()
            try:
                faulthandler.dump_traceback(file=stream, all_threads=True)
            except (OSError, ValueError, AttributeError):
                for ident, frame in sys._current_frames().items():
                    stream.write(f"\nThread 0x{ident:x} (most recent call last):\n")
                    stream.write("".join(traceback.format_stack(frame)))
            stream.flush()
            dumped = True
        except (OSError, ValueError):
            # A closed diagnostic sink must not prevent recovery.
            pass
        finally:
            with self._lock:
                self._traceback_dumped = dumped
                self._dump_finished = True

    def start(self) -> None:
        if not self._enabled:
            return
        now = float(self._clock_fn())
        thread = threading.Thread(target=self._run, name="torad-tpu-hang-watchdog", daemon=True)
        with self._lock:
            if self._thread is not None or self._stop_ev.is_set():
                return
            self._last_progress_ts = self._last_idle_ts = now
            self._thread = thread
        thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        with self._lock:
            self._stop_ev.set()
            thread = self._thread
        # start() publishes the thread before starting it. In that window the
        # stop event still cancels the worker as soon as it enters _run.
        if thread is not None and thread is not threading.current_thread() and thread.is_alive():
            thread.join(timeout_s)

    def _run(self) -> None:
        while not self._stop_ev.wait(self._poll_interval_s):
            if not self.check_once():
                continue
            with self._lock:
                # A concurrent manual check may still be writing the dump.
                dump_finished = self._dump_finished
            if dump_finished:
                break
        else:
            return

        if self._exit_grace_s > 0 and self._stop_ev.wait(self._exit_grace_s):
            return
        with self._lock:
            scheduler = self._scheduler
        if _scheduler_stopping(scheduler):
            return
        with self._lock:
            if self._stop_ev.is_set():
                return
            self._fatal_triggered = True
        self._invoke_fatal()

    def _invoke_fatal(self) -> None:
        callback = self._on_fatal_hang
        if callback is None:
            os._exit(self._exit_code)
            return
        try:
            signature = inspect.signature(callback)
        except (TypeError, ValueError):
            callback(self._exit_code)
            return
        try:
            signature.bind(self._exit_code)
        except TypeError:
            callback()
        else:
            callback(self._exit_code)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def running(self) -> bool:
        with self._lock:
            thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def stalled(self) -> bool:
        with self._lock:
            return self._stall_reason is not None

    @property
    def healthy(self) -> bool:
        with self._lock:
            scheduler = self._scheduler
            stalled = self._stall_reason is not None
        return not stalled and (
            not self._enabled or _scheduler_stopping(scheduler)
            or (_scheduler_alive(scheduler) is not False and self._detokenizer_alive(scheduler) is not False)
        )

    @property
    def phase(self) -> str:
        with self._lock:
            return self._phase

    @property
    def stall_seconds(self) -> float:
        with self._lock:
            scheduler = self._scheduler
        queue_work = _queue_work(scheduler)
        now = float(self._clock_fn())
        with self._lock:
            return self._timing_locked(now, queue_work)[1]

    @property
    def oldest_stalled_request(self) -> Optional[dict[str, Any]]:
        with self._lock:
            return self._oldest_request

    @property
    def stall_reason(self) -> Optional[str]:
        with self._lock:
            return self._stall_reason

    @property
    def traceback_dumped(self) -> bool:
        with self._lock:
            return self._traceback_dumped

    @property
    def fatal_triggered(self) -> bool:
        with self._lock:
            return self._fatal_triggered

    def status(self) -> dict[str, Any]:
        with self._lock:
            scheduler, thread = self._scheduler, self._thread
        running = thread is not None and thread.is_alive()
        alive = _scheduler_alive(scheduler)
        detok_alive = self._detokenizer_alive(scheduler)
        stopping = _scheduler_stopping(scheduler)
        queue_work = _queue_work(scheduler)
        compiling = _engine_compiling(scheduler)
        now = float(self._clock_fn())
        with self._lock:
            active_work, stall_s, threshold = self._timing_locked(
                now, queue_work, compiling=compiling
            )
            reason = self._stall_reason
            phase = self._phase
            prefill_steps, decode_steps, loop_ticks = self._prefill_steps, self._decode_steps, self._loop_ticks
            dumped, fatal = self._traceback_dumped, self._fatal_triggered
            oldest = self._oldest_request
        return {
            "enabled": self._enabled,
            "oldest_stalled_request": oldest,

            "running": running,
            "healthy": reason is None and (
                not self._enabled or stopping or (alive is not False and detok_alive is not False)
            ),
            "stalled": reason is not None,
            "stall_reason": reason,
            "phase": phase,
            "active_work": active_work,
            "stall_seconds": round(stall_s, 3),
            "threshold_seconds": threshold,
            "prefill_steps": prefill_steps,
            "decode_steps": decode_steps,
            "loop_ticks": loop_ticks,
            "scheduler_alive": alive,
            "detokenizer_alive": detok_alive,
            "traceback_dumped": dumped,
            "fatal_triggered": fatal,
            "thresholds": {
                "decode_stall_s": self._phase_thresholds["decode"],
                "prefill_stall_s": self._phase_thresholds["prefill"],
                "warmup_stall_s": self._phase_thresholds["warmup"],
                "offload_stall_s": self._phase_thresholds["offload"],
                "exit_grace_s": self._exit_grace_s,
                "poll_interval_s": self._poll_interval_s,
            },
        }


__all__ = [
    "DEFAULT_DECODE_STALL_S",
    "DEFAULT_EXIT_GRACE_S",
    "DEFAULT_OFFLOAD_STALL_S",
    "DEFAULT_POLL_INTERVAL_S",
    "DEFAULT_PREFILL_STALL_S",
    "DEFAULT_WARMUP_STALL_S",
    "DEFAULT_WATCHDOG_ENABLED",
    "SchedulerHangWatchdogV3",
    "VALID_PHASES",
    "WATCHDOG_FATAL_EXIT_CODE",
]
