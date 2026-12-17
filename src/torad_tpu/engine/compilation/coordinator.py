# cython: annotation_typing=False
"""Coordinate live dispatch, background XLA compilation and persistent cache snapshots."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future
from contextlib import contextmanager, suppress
from threading import Condition
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from jax.stages import Lowered

    from torad_tpu.engine.compilation.manifest import (
        WarmupCoverageAuditorV3,
        XLAShapeDescriptor,
    )

Program = Callable[..., Any]
Key = tuple[Any, ...]

# After a warmup wave boundary, a snapshot reader gives live compiles this long to finish.
_BOUNDARY_TIMEOUT_S = 0.5


class CompileFuture(Future[Program]):
    """The shared outcome of one compilation and how long its owner spent compiling it."""

    compile_ms: float = 0.0


class CompileCoordinator:
    """One in-flight compilation per cache and shape; no engine or device state."""

    def __init__(self, auditor: WarmupCoverageAuditorV3 | None = None) -> None:
        self._auditor = auditor
        self._condition = Condition()
        self._pending: dict[tuple[int, Key], Future[Program]] = {}
        # Readers block new compiles. A reader waiting for a wave boundary only blocks new waves,
        # so live dispatch never waits behind background warmup.
        self._readers = 0
        self._wave_waiters = 0
        self._waves = 0

    @property
    def busy(self) -> bool:
        return bool(self._pending)

    @contextmanager
    def wave(self) -> Iterator[None]:
        """Admit one whole warmup wave. A reader waiting for a boundary reads before the next wave."""
        with self._condition:
            self._condition.wait_for(lambda: not self._readers and not self._wave_waiters)
            self._waves += 1
        try:
            yield
        finally:
            with self._condition:
                self._waves -= 1
                self._condition.notify_all()

    @contextmanager
    def quiesce(self, timeout_s: float | None = None) -> Iterator[bool]:
        """Prevent new writes while the snapshot reader waits for existing compiles to finish.

        Without a timeout the reader first waits for the warmup wave in progress, then gives
        in-flight compiles `_BOUNDARY_TIMEOUT_S`. Yields False if they are still running.
        """
        with self._condition:
            if timeout_s is None:
                self._wave_waiters += 1
                try:
                    self._condition.wait_for(lambda: not self._waves)
                finally:
                    self._wave_waiters -= 1
                    self._condition.notify_all()
                timeout_s = _BOUNDARY_TIMEOUT_S
            self._readers += 1
        try:
            with self._condition:
                idle = self._condition.wait_for(
                    lambda: not self._pending and not self._waves, timeout=max(0.0, timeout_s),
                )
            yield idle
        finally:
            with self._condition:
                self._readers -= 1
                self._condition.notify_all()

    def live_cached(self, cache: dict[Key, Program], key: Key) -> Program | None:
        """The hot path does not construct or hash a shape descriptor."""
        program = cache.get(key)
        if program is not None and self._auditor is not None:
            self._auditor.record_live_lookup(hit=True)
        return program

    def compile_once(
        self,
        cache: dict[Key, Program],
        key: Key,
        lower: Callable[[], Lowered],
        executor: Executor | None = None,
        *,
        shape_desc: XLAShapeDescriptor,
    ) -> tuple[Program | Future[Program], bool]:
        """Lower on the requesting thread. Joiners share the outcome, including cancellation.

        Warmup submissions inside an admitted wave never wait for a timed reader: the reader
        reports a busy cache instead of stranding the rest of the wave.
        """
        pending_key = (id(cache), key)
        with self._condition:
            while True:
                cached = cache.get(key)
                if cached is not None:
                    if executor is None and self._auditor is not None:
                        self._auditor.record_live_lookup(hit=True)
                    return cached, False
                current = self._pending.get(pending_key)
                if current is not None:
                    return current, False
                if not self._readers or (executor is not None and self._waves):
                    break
                self._condition.wait()
            shared = CompileFuture()
            self._pending[pending_key] = shared

        def compile_program() -> Program:
            start = time.perf_counter()
            program = lowered.compile()
            shared.compile_ms = (time.perf_counter() - start) * 1000.0
            if self._auditor is not None:
                # An optional coverage report must not invalidate a usable executable.
                with suppress(Exception):
                    self._auditor.mark_warm(shape_desc, compile_ms=shared.compile_ms)
            return program

        def publish(work: Future[Program]) -> None:
            # An executor may cancel a queued job without ever entering compile_program.
            # Retire the key on the work future's completion, not inside the worker.
            cancelled = work.cancelled()
            error = None if cancelled else work.exception()
            with self._condition:
                if not cancelled and error is None:
                    cache[key] = work.result()
                del self._pending[pending_key]
                if not self._pending:
                    self._condition.notify_all()
            if cancelled:
                shared.cancel()
            elif shared.set_running_or_notify_cancel():
                if error is not None:
                    shared.set_exception(error)
                else:
                    shared.set_result(work.result())

        try:
            if executor is None and self._auditor is not None:
                self._auditor.record_live_lookup(hit=False)
            lowered = lower()
            if executor is None:
                work: Future[Program] = Future()
                work.set_result(compile_program())
            else:
                work = executor.submit(compile_program)
        except BaseException as exc:
            # A failed trace or submission has no executor future to notify joiners.
            failed: Future[Program] = Future()
            failed.set_exception(exc)
            publish(failed)
            raise
        work.add_done_callback(publish)
        return shared, True
