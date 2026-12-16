"""Coordinate foreground and background shape warmup without owning engine state."""

import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Callable, TypedDict

_LOG = logging.getLogger(__name__)


def _is_compile_cache_entry(rel: Path) -> bool:
    """Match JAX executable cache keys, ignoring LRU -atime, lock, and hidden temp files."""
    return not (
        rel.name.endswith(("-atime", ".lock"))
        or any(part.startswith(".") for part in rel.parts)
    )


class WarmupStatus(TypedDict):
    stage: str
    essential_elapsed_s: float | None
    background_elapsed_s: float | None
    background_done: bool
    error: str | None
    cache_uploads: int
    cache_entries_before: int | None
    cache_entries_after: int | None


class BackgroundShapeWarmer:
    """Run essential work on the caller and compile secondary shapes on one daemon.

    Construct before essential warmup to snapshot the restored persistent cache.
    Call `warm_essential(fn)`, or pass the elapsed time of work already done to
    `start`. The secondary callback must not execute on live device buffers.
    A cache callback can return the number of successful uploads (None means one).
    """

    def __init__(
        self,
        *,
        secondary_fn: Callable[[], object] | None = None,
        compile_cache_dir: Path | None = None,
        on_cache_dirty_fn: Callable[[], int | None] | None = None,
        clock_fn: Callable[[], float] = time.perf_counter,
        expected_uploads: int | None = None,
    ):
        self._secondary_fn = secondary_fn
        self._cache_dir = compile_cache_dir
        self._on_cache_dirty_fn = on_cache_dirty_fn
        self._clock = clock_fn
        self._expected_uploads = (
            max(1, int(expected_uploads)) if expected_uploads is not None else None
        )
        self._lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None
        self._entries = self._cache_entries()
        entry_count = len(self._entries) if self._entries is not None else None
        self._status: WarmupStatus = {
            "stage": "idle",
            "essential_elapsed_s": None,
            "background_elapsed_s": None,
            "background_done": False,
            "error": None,
            "cache_uploads": 0,
            "cache_entries_before": entry_count,
            "cache_entries_after": entry_count,
        }

    def sync_completed_cache(self) -> None:
        """Flush newly completed cache entries at a quiescent barrier (0 compiles in flight)."""
        if self._stopping.is_set():
            return
        self._sync_cache_if_dirty()

    def warm_essential(self, essential_fn: Callable[[], None]) -> None:
        with self._lock:
            if self._status["stage"] != "idle":
                raise RuntimeError("Essential warmup has already started")
            self._status["stage"] = "essential_warming"
        started = self._clock()
        try:
            essential_fn()
        except Exception as exc:
            with self._lock:
                self._status.update({"stage": "failed", "error": str(exc), "background_done": True})
            raise
        finally:
            with self._lock:
                self._status["essential_elapsed_s"] = self._clock() - started

    def start(self, *, essential_elapsed_s: float | None = None) -> None:
        """Start the worker after essential warmup, without waiting for it."""
        with self._lock:
            if self._thread is not None or self._stopping.is_set():
                return
            if self._status["stage"] == "idle" and essential_elapsed_s is not None:
                self._status["essential_elapsed_s"] = essential_elapsed_s
            elif (self._status["stage"] != "essential_warming"
                  or self._status["essential_elapsed_s"] is None):
                raise RuntimeError("Essential warmup must finish before starting the worker")
            if self._secondary_fn is None:
                self._status.update({
                    "stage": "complete", "background_elapsed_s": 0.0, "background_done": True,
                })
            else:
                self._status["stage"] = "ready_background_warming"
            self._thread = threading.Thread(
                target=self._run, name="torad-tpu-shape-warmer", daemon=True,
            )
            self._thread.start()

    def status(self) -> WarmupStatus:
        with self._lock:
            return self._status.copy()

    def stop(self, timeout_s: float | None = None) -> None:
        """Join before the engine and cache lock are released. XLA cannot be interrupted.

        A caller supplying a timeout retains ownership until it joins again.
        """
        with self._lock:
            self._stopping.set()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout_s)

    def _cache_entries(self) -> set[Path] | None:
        if self._cache_dir is None:
            return set()
        try:
            return {
                rel
                for path in self._cache_dir.rglob("*")
                if not path.is_symlink()
                and path.is_file()
                and _is_compile_cache_entry(rel := path.relative_to(self._cache_dir))
            }
        except OSError as exc:
            _LOG.warning("Could not inspect the JAX compile cache: %s", exc)
            return None

    def _sync_cache_if_dirty(self) -> None:
        with self._sync_lock:
            entries = self._cache_entries()
            if entries is None:
                return
            previous = self._entries
            with self._lock:
                self._status["cache_entries_after"] = len(entries)
            if previous is not None and entries - previous and self._on_cache_dirty_fn is not None:
                try:
                    uploaded = self._on_cache_dirty_fn()
                except Exception as exc:
                    _LOG.warning("Could not upload the JAX compile cache: %s", exc)
                    return
                count = 1 if uploaded is None else uploaded
                if count <= 0:
                    return
                with self._lock:
                    self._status["cache_uploads"] += count
                if self._expected_uploads is not None and count < self._expected_uploads:
                    # Partial mirror failure: keep previous watermark so the next barrier retries.
                    return
            self._entries = entries

    def _run(self) -> None:
        # Linux nice is per-thread; do not change the serving process priority on other hosts.
        if sys.platform == "linux":
            try:
                os.nice(5)
            except OSError:
                pass
        self._sync_cache_if_dirty()
        if self._secondary_fn is None:
            return
        if self._stopping.is_set():
            with self._lock:
                self._status["background_done"] = True
            return
        error = None
        started = self._clock()
        try:
            self._secondary_fn()
        except Exception as exc:
            error = str(exc)
            _LOG.exception("Secondary shape warmup failed")
        elapsed = self._clock() - started
        # Keep any new executables even if a later shape failed to compile.
        self._sync_cache_if_dirty()
        with self._lock:
            self._status.update({
                "stage": "complete" if error is None else "failed",
                "background_elapsed_s": elapsed,
                "background_done": True,
                "error": error,
            })
