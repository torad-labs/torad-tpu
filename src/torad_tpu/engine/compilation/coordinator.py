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


class CompileCoordinator:
    """One in-flight compilation per cache and shape; no engine or device state."""

    def __init__(self, auditor: WarmupCoverageAuditorV3 | None = None) -> None:
        self._auditor = auditor
        self._condition = Condition()
        self._pending: dict[tuple[int, Key], Future[Program]] = {}
        self._readers = 0

    @property
    def busy(self) -> bool:
        return bool(self._pending)

    @contextmanager
    def quiesce(self, timeout_s: float) -> Iterator[bool]:
        """Prevent new writes while the snapshot reader waits for existing compiles to finish."""
        with self._condition:
            self._readers += 1
        try:
            with self._condition:
                idle = self._condition.wait_for(lambda: not self._pending, timeout=max(0.0, timeout_s))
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
        """Lower on the requesting thread. Joiners share the outcome, including cancellation."""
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
                if not self._readers:
                    break
                self._condition.wait()
            shared: Future[Program] = Future()
            self._pending[pending_key] = shared

        def compile_program() -> Program:
            start = time.perf_counter()
            program = lowered.compile()
            if self._auditor is not None:
                # An optional coverage report must not invalidate a usable executable.
                with suppress(Exception):
                    self._auditor.mark_warm(shape_desc, compile_ms=(time.perf_counter() - start) * 1000.0)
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
