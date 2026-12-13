# cython: annotation_typing=False
"""Single-producer token delivery to synchronous or asyncio consumers."""

from __future__ import annotations

import asyncio
import queue
import threading
from typing import Any, Optional


class _AsyncOutQueue:
    """Async-native token stream queue backed by `loop.call_soon_threadsafe(self._aq.put_nowait, item)`.

    - `await out_q.aget()` suspends directly on the asyncio event loop with **zero** executor threads,
      supporting 500+ concurrent SSE connections without touching `ThreadPoolExecutor`.
    - `.get(block=..., timeout=...)` and `.get_nowait()` remain 100% compatible with synchronous
      callers and unit tests.
    """

    def __init__(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = loop
        self._aq: "asyncio.Queue[Optional[dict[str, Any]]]" = asyncio.Queue()
        self._sq: "queue.Queue[Optional[dict[str, Any]]]" = queue.Queue()
        self._lock = threading.Lock()
        self._pre_loop_items: list[Optional[dict[str, Any]]] = []
        self._async_active: bool = False

    def put(self, item: Optional[dict[str, Any]], block: bool = True, timeout: Optional[float] = None) -> None:
        _ = (block, timeout)
        self.put_nowait(item)

    def put_nowait(self, item: Optional[dict[str, Any]]) -> None:
        if not self._async_active:
            self._sq.put_nowait(item)

        loop = self._loop
        if loop is not None:
            if not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(self._aq.put_nowait, item)
                except RuntimeError:
                    # Event loop closed concurrently during shutdown/teardown
                    pass
            return

        with self._lock:
            loop = self._loop
            if loop is None:
                self._pre_loop_items.append(item)
            elif not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(self._aq.put_nowait, item)
                except RuntimeError:
                    pass

    async def aget(self) -> Optional[dict[str, Any]]:
        """Await the next streamed delta dict (or `None` sentinel) with zero executor threads."""
        if not self._async_active:
            self._async_active = True
            while True:
                try:
                    self._sq.get_nowait()
                except queue.Empty:
                    break

        if self._loop is None:
            running_loop = asyncio.get_running_loop()
            with self._lock:
                if self._loop is None:
                    self._loop = running_loop
                    for buffered in self._pre_loop_items:
                        self._aq.put_nowait(buffered)
                    self._pre_loop_items.clear()

        item = await self._aq.get()
        if item is None and not self._sq.empty():
            while True:
                try:
                    self._sq.get_nowait()
                except queue.Empty:
                    break
        return item

    def get(self, block: bool = True, timeout: Optional[float] = None) -> Optional[dict[str, Any]]:
        """Synchronous fallback `.get()` for backwards compatibility with `queue.Queue` callers."""
        return self._sq.get(block=block, timeout=timeout)

    def get_nowait(self) -> Optional[dict[str, Any]]:
        """Drain the same FIFO as the active consumer, including its terminal sentinel."""
        return self._aq.get_nowait() if self._async_active else self._sq.get_nowait()

    def empty(self) -> bool:
        return self._aq.empty() if self._async_active else self._sq.empty()

    def qsize(self) -> int:
        return self._aq.qsize() if self._async_active else self._sq.qsize()


DualAsyncQueue = _AsyncOutQueue


AsyncTokenStream = _AsyncOutQueue


async def aget_stream_item(
    out_q: Any,
    loop: Optional[asyncio.AbstractEventLoop] = None,
) -> Optional[dict[str, Any]]:
    """Consume one item from `out_q` via zero-executor `out_q.aget()`, falling back for legacy queues."""
    aget_fn = getattr(out_q, "aget", None)
    if aget_fn is not None:
        return await aget_fn()
    ev_loop = loop or asyncio.get_running_loop()
    return await ev_loop.run_in_executor(None, out_q.get)
