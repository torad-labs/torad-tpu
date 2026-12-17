# cython: annotation_typing=False
"""Coordinate shape warmup and incremental publication of the persistent JAX cache."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


def _lower_priority() -> None:
    # Linux nice is per-thread; never change process priority on other hosts.
    if sys.platform == "linux":
        try:
            os.nice(5)
        except OSError:
            pass


class WarmupStatus(TypedDict):
    stage: str
    essential_elapsed_s: float | None
    background_elapsed_s: float | None
    background_done: bool
    error: str | None
    cache_uploads: int
    cache_entries_before: int | None
    cache_entries_after: int | None
    compilation_complete: bool


class WarmupReport(WarmupStatus):
    cache_publication_complete: bool


class BackgroundShapeWarmer:
    """Compile secondary shapes and publish completed keys on separate workers.

    Wave callbacks only signal the publisher. A slow mirror cannot hold a compile
    worker or the engine lock. Acknowledgements are local to each destination.
    """

    def __init__(
        self,
        *,
        secondary_fn: Callable[[], object] | None = None,
        compile_cache_dir: Path | None = None,
        on_cache_dirty_fn: Callable[[], int | None] | None = None,
        clock_fn: Callable[[], float] = time.perf_counter,
        expected_uploads: int | None = None,
        destinations: Sequence[str] = (),
        publish_destination_fn: Callable[[str, list[str]], bool] | None = None,
        static_buffer_params: dict[str, Any] | None = None,
        fingerprint: dict[str, Any] | None = None,
        initial_cache_entries: Iterable[str] | None = None,
    ):
        self._secondary_fn = secondary_fn
        self._cache_dir = compile_cache_dir
        self._on_cache_dirty_fn = on_cache_dirty_fn
        self._clock = clock_fn
        self._expected_uploads = max(1, int(expected_uploads or 1))
        self._destinations = tuple(dict.fromkeys(destinations))
        if self._destinations and publish_destination_fn is None:
            raise ValueError("destinations require publish_destination_fn")
        self._publish_destination_fn = publish_destination_fn
        self._static_buffer_params = dict(static_buffer_params or {})
        self._fingerprint = dict(fingerprint or {})
        self._cv = threading.Condition()
        self._stopping = False
        self._thread: threading.Thread | None = None
        self._publisher: threading.Thread | None = None
        self._queued = False
        self._publishing = False
        self._baseline_keys = (
            frozenset(initial_cache_entries) if initial_cache_entries is not None else self._cache_entries()
        )
        self._dirty_keys: set[str] = set()
        self._acknowledged_keys: dict[str, set[str]] = {d: set() for d in self._destinations}
        self._legacy_ack: set[str] = set()
        self._last_publication_timestamp: float | None = None
        self._last_publication_error: str | None = None
        self._essential_report: object = None
        self._secondary_report: object = None
        entry_count = len(self._baseline_keys) if self._baseline_keys is not None else None
        self._status: WarmupStatus = {
            "stage": "idle",
            "essential_elapsed_s": None,
            "background_elapsed_s": None,
            "background_done": False,
            "error": None,
            "cache_uploads": 0,
            "cache_entries_before": entry_count,
            "cache_entries_after": entry_count,
            "compilation_complete": False,
        }

    def _cache_entries(self) -> frozenset[str] | None:
        if self._cache_dir is None:
            return frozenset()
        from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import (
            snapshot_compile_cache_keys,
        )
        try:
            return snapshot_compile_cache_keys(self._cache_dir)
        except OSError as exc:
            logger.warning("Could not inspect the JAX compile cache: %s", exc)
            return None

    def _idle(self) -> bool:
        return not self._queued and not self._publishing

    def _publication_complete(self) -> bool:
        if not self._idle() or self._last_publication_error is not None:
            return False
        if self._destinations:
            return all(self._dirty_keys <= ack for ack in self._acknowledged_keys.values())
        return self._on_cache_dirty_fn is None or self._dirty_keys <= self._legacy_ack

    def status(self) -> WarmupReport:
        with self._cv:
            return {**self._status, "cache_publication_complete": self._publication_complete()}

    def publication_status(self) -> dict[str, Any]:
        with self._cv:
            diagnostics = [
                report.get("cache_diagnostics", {})
                for report in (self._essential_report, self._secondary_report)
                if isinstance(report, dict)
            ]
            return {
                "compilation_complete": self._status["compilation_complete"],
                "cache_publication_complete": self._publication_complete(),
                "destinations": list(self._destinations),
                "acknowledged_keys_by_destination": {
                    d: len(keys) for d, keys in self._acknowledged_keys.items()
                },
                "pending_keys_by_destination": {
                    d: len(self._dirty_keys - keys) for d, keys in self._acknowledged_keys.items()
                },
                "dirty_keys": len(self._dirty_keys),
                "cache_uploads": self._status["cache_uploads"],
                "last_publication_timestamp": self._last_publication_timestamp,
                "last_publication_error": self._last_publication_error,
                "cache_hits": sum(d.get("cache_hits", 0) for d in diagnostics),
                "new_compilations": sum(d.get("new_compilations", 0) for d in diagnostics),
                "fingerprint": self._fingerprint.copy(),
                "static_buffer_params": self._static_buffer_params.copy(),
            }

    def warmup_report(self) -> dict[str, Any] | None:
        with self._cv:
            return self._essential_report if isinstance(self._essential_report, dict) else None

    def _enqueue_locked(self) -> None:
        if self._cache_dir is None or not (self._destinations or self._on_cache_dirty_fn):
            return
        self._queued = True
        if self._publisher is None:
            self._publisher = threading.Thread(
                target=self._publish_loop, name="torad-tpu-cache-publisher", daemon=True,
            )
            self._publisher.start()
        self._cv.notify_all()

    def enqueue_cache_publish(self) -> None:
        """Coalesce notifications while a publication is already in flight."""
        with self._cv:
            if not self._stopping:
                self._enqueue_locked()

    def secondary_wave_done(self) -> bool:
        """Publish a finished background wave; true asks the compiler to admit no further wave."""
        self.enqueue_cache_publish()
        with self._cv:
            return self._stopping

    def flush_cache_publications(self, timeout_s: float = 30.0) -> bool:
        """Attempt all outstanding keys once, including keys written since the last wave."""
        with self._cv:
            self._enqueue_locked()
            return self._cv.wait_for(self._idle, timeout=timeout_s) and self._publication_complete()

    def sync_completed_cache(self) -> None:
        """Synchronous compatibility API. Engine wave callbacks use enqueue_cache_publish."""
        self.flush_cache_publications()

    def _sync_cache_if_dirty(self) -> None:
        self.sync_completed_cache()

    def _publish_loop(self) -> None:
        _lower_priority()
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._queued or self._stopping)
                if not self._queued:
                    self._publisher = None
                    return
                self._queued = False
                self._publishing = True
            try:
                error = self._publish_pass()
            except Exception as exc:
                error = str(exc) or "upload_unacknowledged"
                logger.warning("Could not publish the JAX compile cache: %s", exc, exc_info=True)
            with self._cv:
                self._last_publication_error = error
                self._publishing = False
                if self._idle() and self._status["stage"] == "publishing":
                    self._status.update({"stage": "complete", "background_done": True})
                self._cv.notify_all()

    def _publish_pass(self) -> str | None:
        entries = self._cache_entries()
        if entries is None or self._baseline_keys is None:
            return "cache_snapshot_unavailable"
        with self._cv:
            self._status["cache_entries_after"] = len(entries)
            self._dirty_keys.update(entries - self._baseline_keys)
        error = None
        # Only the publisher mutates the sets. Never hold the status lock during I/O.
        for dest in self._destinations or (None,):
            ack = self._legacy_ack if dest is None else self._acknowledged_keys[dest]
            pending = sorted(self._dirty_keys - ack)
            if not pending:
                continue
            try:
                if dest is None:
                    assert self._on_cache_dirty_fn is not None
                    result = self._on_cache_dirty_fn()
                    count = 1 if result is None else max(0, int(result))
                    ok = count >= self._expected_uploads
                else:
                    assert self._publish_destination_fn is not None
                    ok = self._publish_destination_fn(dest, pending)
                    count = int(bool(ok))
            except Exception as exc:
                logger.warning("Could not upload the JAX compile cache to %s: %s", dest, exc, exc_info=True)
                error = str(exc) or "upload_unacknowledged"
                continue
            with self._cv:
                self._status["cache_uploads"] += count
                if ok:
                    ack.update(pending)
                    self._last_publication_timestamp = time.time()
                else:
                    error = "upload_unacknowledged"
        return error

    def warm_essential(self, essential_fn: Callable[[], object]) -> None:
        with self._cv:
            if self._status["stage"] != "idle":
                raise RuntimeError("Essential warmup has already started")
            self._status["stage"] = "essential_warming"
        started = self._clock()
        try:
            report = essential_fn()
        except Exception as exc:
            with self._cv:
                self._status.update({"stage": "failed", "error": str(exc), "background_done": True})
            raise
        finally:
            with self._cv:
                self._status["essential_elapsed_s"] = self._clock() - started
        with self._cv:
            self._essential_report = report
            self._essential_finished()

    def _essential_finished(self) -> None:
        self._enqueue_locked()
        if self._secondary_fn is None:
            self._status.update({
                "stage": "complete" if self._idle() else "publishing",
                "compilation_complete": True, "background_elapsed_s": 0.0, "background_done": self._idle(),
            })

    def start(self, *, essential_elapsed_s: float | None = None) -> None:
        """Start secondary compilation after foreground warmup, without blocking readiness."""
        with self._cv:
            if self._thread is not None or self._stopping:
                return
            if self._status["stage"] == "idle" and essential_elapsed_s is not None:
                self._status["essential_elapsed_s"] = essential_elapsed_s
                self._essential_finished()
            elif self._status["essential_elapsed_s"] is None or self._status["error"] is not None:
                raise RuntimeError("Essential warmup must finish before starting the worker")
            if self._secondary_fn is not None:
                self._status["stage"] = "ready_background_warming"
                self._thread = threading.Thread(
                    target=self._run, name="torad-tpu-shape-warmer", daemon=True,
                )
                self._thread.start()

    def stop(self, timeout_s: float | None = None) -> None:
        """Start no further tier or background wave and join before the engine and cache lock are released.

        XLA compilation cannot be interrupted, so the wave in flight finishes. A caller supplying
        a timeout retains ownership until it joins again.
        """
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
            threads = self._thread, self._publisher
        for thread in threads:
            if thread is not None and thread is not threading.current_thread():
                thread.join(None if deadline is None else max(0.0, deadline - time.monotonic()))
        with self._cv:
            if not self._status["compilation_complete"] and self._status["error"] is None:
                self._status["stage"] = "stopped"

    def _run(self) -> None:
        _lower_priority()
        with self._cv:
            self._cv.wait_for(self._idle)
            if self._stopping:
                self._status.update({"stage": "stopped", "background_done": True})
                return
        error = None
        report = None
        started = self._clock()
        try:
            assert self._secondary_fn is not None
            report = self._secondary_fn()
        except Exception as exc:
            error = str(exc)
            logger.exception("Secondary shape warmup failed")
        elapsed = self._clock() - started
        with self._cv:
            self._secondary_report = report
            stopped = self._stopping or self._status["stage"] == "stopped"
            self._status.update({
                "compilation_complete": error is None and not stopped,
                "background_elapsed_s": elapsed, "error": error,
            })
            # Preserve earlier executables even when a later shape failed.
            self._enqueue_locked()
            self._cv.wait_for(self._idle)
            self._status.update({
                "stage": "stopped" if stopped else "failed" if error is not None else "complete",
                "background_done": True,
            })
