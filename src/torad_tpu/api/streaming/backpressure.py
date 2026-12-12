# cython: annotation_typing=False
"""Lossless stream batching and backpressure for the detokenizer-to-SSE path."""

from __future__ import annotations

import asyncio
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from queue import Empty
from typing import Any


_STALL_ERROR = "Client stream stalled beyond hard_stall_timeout_s"
# Both SSE consumers handle these fields in this order within a scheduler item.
_STREAM_FIELDS = ("reasoning", "content", "tool_call_deltas", "tool_calls")


@dataclass(frozen=True)
class StreamBackpressureStats:
    """Queue counters; buffered_bytes estimates the UTF-8 payload and framing."""

    pushed_items: int
    emitted_batches: int
    coalesced_deltas: int
    in_place_compactions: int
    high_watermark_events: int
    hard_stall_aborts: int
    buffered_bytes: int


class _BatchBoundary(ValueError):
    """Two items cannot be represented by one delta without losing information."""


def _terminal(item: Mapping[str, Any]) -> bool:
    return item.get("done") is True or "error" in item


def _can_batch(older: Mapping[str, Any], newer: Mapping[str, Any]) -> bool:
    if _terminal(older) or _terminal(newer):
        return False
    # In the legacy shape completed calls are emitted as deltas only if the
    # incremental-delta key is absent. Batching must not mask that signal.
    if (older.get("tool_calls") and "tool_call_deltas" not in older
            and "tool_call_deltas" in newer):
        return False
    if (newer.get("tool_calls") and "tool_call_deltas" not in newer
            and "tool_call_deltas" in older):
        return False
    newer_field_seen = False
    for key in _STREAM_FIELDS:
        if newer_field_seen and older.get(key):
            return False
        newer_field_seen = newer_field_seen or bool(newer.get(key))
    return True


def _merge_tool_fields(target: dict[str, Any], fields: Mapping[str, Any]) -> None:
    for key, value in fields.items():
        old = target.get(key)
        if key == "arguments" and isinstance(old, str) and isinstance(value, str):
            target[key] = old + value
        elif key == "function" and isinstance(value, Mapping):
            function = dict(old or {})
            _merge_tool_fields(function, value)
            target[key] = function
        elif key not in target or old is None or old == "":
            target[key] = value
        elif value is not None and value != "" and old != value:
            raise _BatchBoundary(f"Conflicting tool delta field: {key}")


def _merge_tool_deltas(older: Any, newer: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    by_index: dict[Any, dict[str, Any]] = {}
    for deltas in (older, newer):
        for delta in deltas or ():
            index = delta.get("index")
            target = by_index.get(index)
            if target is None:
                target = {}
                result.append(target)
                if index is not None:
                    by_index[index] = target
            _merge_tool_fields(target, delta)
    return result


def merge_stream_delta_dicts(
    older: Mapping[str, Any], newer: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine each field in arrival order without mutating the inputs.

    Terminal items, and conflicting metadata that cannot fit in one dict,
    raise ValueError so the caller can keep the two entries separate.
    """
    if _terminal(older) or _terminal(newer):
        raise _BatchBoundary("Terminal stream items must remain separate")

    merged = dict(older)
    for key, value in newer.items():
        if key == "tool_call_deltas":
            continue  # Normalize both lists, including repeated indices in either.
        if key not in merged:
            merged[key] = value
        elif key in ("reasoning", "content"):
            merged[key] = (merged[key] or "") + (value or "")
        elif key == "tool_calls":
            merged[key] = [*(merged[key] or ()), *(value or ())]
        elif merged[key] != value:
            raise _BatchBoundary(f"Conflicting stream delta field: {key}")
    if "tool_call_deltas" in older or "tool_call_deltas" in newer:
        merged["tool_call_deltas"] = _merge_tool_deltas(
            older.get("tool_call_deltas"), newer.get("tool_call_deltas"),
        )
    return merged


def _delta_chars(item: Mapping[str, Any]) -> int:
    count = len(item.get("reasoning") or "") + len(item.get("content") or "")
    for delta in item.get("tool_call_deltas") or ():
        for fields in (delta, delta.get("function") or {}):
            arguments = fields.get("arguments")
            if isinstance(arguments, str):
                count += len(arguments)
    return count


class AdaptiveSSETokenCoalescerV3:
    """Batch only while deltas are queued behind the one being consumed.

    Call flush before awaiting an empty queue or ending the stream. With no
    backlog, push already flushes synchronously; no timer task is needed.
    """

    def __init__(
        self,
        *,
        max_coalesce_ms: float = 8.0,
        flush_char_threshold: int = 96,
        immediate_first_chunk: bool = True,
        flush_on_newline: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_window = max_coalesce_ms / 1000.0
        self._char_threshold = flush_char_threshold
        self._immediate_first = immediate_first_chunk
        self._flush_on_newline = flush_on_newline
        self._clock = clock
        self._seen_chunk = False
        self._buffer: dict[str, Any] | None = None
        self._started_at = 0.0
        self._chars = 0

    def push(self, item: Mapping[str, Any], *, queue_depth: int = 0) -> list[dict[str, Any]]:
        outputs: list[dict[str, Any]] = []
        buffered = self._buffer
        if _terminal(item):
            if buffered is not None:
                self.flush()
                outputs.append(buffered)
            outputs.append(dict(item))
            return outputs

        chars = _delta_chars(item)
        meaningful = bool(chars or item.get("tool_call_deltas") or item.get("tool_calls"))
        first = meaningful and not self._seen_chunk
        self._seen_chunk = self._seen_chunk or meaningful
        now = self._clock()

        if buffered is not None:
            if _can_batch(buffered, item):
                try:
                    self._buffer = merge_stream_delta_dicts(buffered, item)
                except _BatchBoundary:
                    self.flush()
                    outputs.append(buffered)
            else:
                self.flush()
                outputs.append(buffered)
        if self._buffer is None:
            self._buffer = dict(item)
            self._started_at = now
        self._chars += chars

        # Eight ready items are enough to justify using the full window.
        window = self._max_window * min(8, max(0, queue_depth)) / 8
        if (
            (first and self._immediate_first)
            or now >= self._started_at + window
            or self._chars >= self._char_threshold
            or item.get("tool_calls")
            or (self._flush_on_newline and "\n" in (item.get("content") or ""))
        ):
            outputs.append(self._buffer)
            self.flush()
        return outputs

    def flush(self) -> dict[str, Any] | None:
        buffered = self._buffer
        self._buffer = None
        self._chars = 0
        return buffered


def _wire_size(value: Any) -> int:
    """Estimate compact UTF-8 JSON size without serializing/escaping each delta."""
    if value is None or value is True:
        return 4
    if value is False:
        return 5
    if isinstance(value, str):
        return 2 + (len(value) if value.isascii() else len(value.encode("utf-8")))
    if isinstance(value, Mapping):
        return 2 + max(0, len(value) - 1) + sum(
            _wire_size(key) + 1 + _wire_size(part) for key, part in value.items()
        )
    if isinstance(value, (list, tuple)):
        return 2 + max(0, len(value) - 1) + sum(_wire_size(part) for part in value)
    return len(str(value))


def _wake(waiter: asyncio.Future[None]) -> None:
    if not waiter.done():
        waiter.set_result(None)


class BoundedBackpressureStreamV3:
    """One FIFO shared by the producer thread and sync and async consumers.

    Pressure compacts items, not their token payload. The limits are watermarks:
    large payloads and unmergeable entries can exceed them until a consumer
    drains the queue or the stall timeout expires. Timeout is observed on the
    next put/get; there is no producer wait for consumer progress.
    """

    def __init__(
        self,
        *,
        max_buffered_items: int = 64,
        high_watermark_bytes: int = 256 * 1024,
        hard_stall_timeout_s: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._item_limit = max_buffered_items
        self._byte_limit = high_watermark_bytes
        self._stall_timeout = hard_stall_timeout_s
        self._clock = clock
        self._lock = threading.Lock()
        self._items: list[tuple[dict[str, Any] | None, int]] = []
        self._waiters: set[asyncio.Future[None]] = set()
        self._closed = False
        self._stalled_since: float | None = None
        self._bytes = 0
        self._pushed = 0
        self._emitted = 0
        self._compactions = 0
        self._watermarks = 0
        self._aborts = 0

    def _over_watermark(self) -> bool:
        return len(self._items) > self._item_limit or self._bytes > self._byte_limit

    def _compact(self, *, continuing_pressure: bool) -> bool:
        items = self._items
        # Prefer cheap pairs. During sustained byte-only pressure, don't
        # repeatedly copy a large batch just to append one small fragment.
        balance = continuing_pressure and len(items) <= self._item_limit
        pairs = []
        for i in range(len(items) - 1):
            older, older_size = items[i]
            newer, newer_size = items[i + 1]
            if older is None or newer is None:
                continue
            if balance and max(older_size, newer_size) > 2 * min(older_size, newer_size):
                continue
            if _can_batch(older, newer):
                pairs.append((older_size + newer_size, i))
        for size, i in sorted(pairs):
            older, _ = items[i]
            newer, _ = items[i + 1]
            try:
                merged = merge_stream_delta_dicts(older, newer)
            except _BatchBoundary:
                continue
            merged_size = _wire_size(merged)
            items[i] = (merged, merged_size)
            del items[i + 1]
            self._bytes += merged_size - size
            self._compactions += 1
            return True
        return False

    def _expire_stall(self) -> bool:
        if self._stalled_since is None:
            return False
        if self._clock() < self._stalled_since + self._stall_timeout:
            return False
        error = {"error": _STALL_ERROR}
        size = _wire_size(error)
        self._items[:] = [(error, size), (None, 0)]
        self._bytes = size
        self._stalled_since = None
        self._closed = True
        self._aborts += 1
        return True

    def put_nowait(self, item: dict[str, Any] | None) -> None:
        """Enqueue a scheduler delta (ownership is transferred) or the EOF sentinel."""
        size = 0 if item is None else _wire_size(item)
        with self._lock:
            if self._closed:
                return
            if not self._expire_stall():
                self._items.append((item, size))
                self._pushed += 1
                self._bytes += size
                self._closed = item is None
                if self._over_watermark():
                    continuing = self._stalled_since is not None
                    if not continuing:
                        self._watermarks += 1
                    while self._compact(continuing_pressure=continuing):
                        if len(self._items) <= self._item_limit:
                            break
                    if not self._over_watermark():
                        self._stalled_since = None
                    elif not continuing:
                        self._stalled_since = self._clock()
            # Only blocked readers get notifications; these callbacks carry no
            # items and do not form a second queue when the SSE sender stalls.
            waiters = self._waiters
            if waiters:
                self._waiters = set()
        for waiter in waiters:
            try:
                waiter.get_loop().call_soon_threadsafe(_wake, waiter)
            except RuntimeError:
                # The consumer loop can close while the producer is winding down.
                pass

    def _pop(self) -> dict[str, Any] | None:
        self._expire_stall()
        item, size = self._items.pop(0)
        self._bytes -= size
        if item is not None:
            self._emitted += 1
        if self._stalled_since is not None:
            self._stalled_since = self._clock() if self._over_watermark() else None
        return item

    def get_nowait(self) -> dict[str, Any] | None:
        with self._lock:
            if not self._items:
                raise Empty
            return self._pop()

    async def aget(self) -> dict[str, Any] | None:
        loop = asyncio.get_running_loop()
        while True:
            with self._lock:
                if self._items:
                    return self._pop()
                if self._closed:
                    return None
                waiter = loop.create_future()
                self._waiters.add(waiter)
            try:
                await waiter
            finally:
                with self._lock:
                    self._waiters.discard(waiter)

    def qsize(self) -> int:
        """Snapshot of pending items, for the coalescer's queue_depth input."""
        with self._lock:
            return len(self._items)

    def stats(self) -> StreamBackpressureStats:
        with self._lock:
            return StreamBackpressureStats(
                pushed_items=self._pushed,
                emitted_batches=self._emitted,
                coalesced_deltas=self._compactions,
                in_place_compactions=self._compactions,
                high_watermark_events=self._watermarks,
                hard_stall_aborts=self._aborts,
                buffered_bytes=self._bytes,
            )
