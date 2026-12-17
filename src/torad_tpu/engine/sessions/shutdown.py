# cython: annotation_typing=False
"""Bound the owner's wait without closing a consumer while its producers still use it."""

from __future__ import annotations

from concurrent.futures import Future
from contextlib import ExitStack
from threading import Lock, Thread
from types import TracebackType
from typing import Protocol


class _Closable(Protocol):
    def close(self) -> None: ...


class SessionShutdown:
    """Drain once in dependency order, even if a caller stops waiting for a stuck transfer."""

    def __init__(
        self, *, parker: _Closable | None, snapshots: _Closable | None,
        mirror: _Closable | None, storage: _Closable | None,
    ) -> None:
        self._start = Lock()
        self._done: Future[None] = Future()
        cleanup = ExitStack()
        # Callbacks unwind in reverse. Publish the outcome only after storage closes.
        cleanup.push(self._finish)
        for resource in (storage, mirror, snapshots, parker):
            if resource is not None:
                cleanup.callback(resource.close)
        self._cleanup = cleanup
        self._thread = Thread(target=cleanup.close, name="session-shutdown", daemon=True)

    def start_dispatch(self, worker: Thread) -> None:
        """The last producer started must drain before parking and storage shut down."""
        with self._start:
            if self._thread.ident is not None:
                raise RuntimeError("session resources are already closing")
            worker.start()
            self._cleanup.callback(worker.join)

    def _finish(
        self, exc_type: type[BaseException] | None, error: BaseException | None, tb: TracebackType | None,
    ) -> bool:
        if error is None:
            self._done.set_result(None)
        else:
            self._done.set_exception(error)
        return True  # Report on the closing thread via Future.result(), not on the daemon.

    def close(self, timeout: float) -> None:
        with self._start:
            if self._thread.ident is None:
                self._thread.start()
        self._done.result(timeout=timeout)
