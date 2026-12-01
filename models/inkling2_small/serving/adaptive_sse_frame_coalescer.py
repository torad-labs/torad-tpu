# cython: annotation_typing=False
"""Adaptive text/reasoning pacing after the immediate first SSE delta."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from operator import index
from threading import Lock
import time
from typing import Any


@dataclass(frozen=True)
class CoalescedSSEFlushV3:
    """One flush; a caller emits reasoning before text when both are present."""

    text_delta: str
    reasoning_delta: str
    raw_chunks_merged: int
    held_ms: float
    flush_reason: str


class AdaptiveSSECoalescerPolicyV3:
    """Share an active-stream count and pacing policy across independent streams."""

    def __init__(
        self,
        *,
        low_concurrency_streams: int = 4,
        high_concurrency_streams: int = 24,
        max_window_ms: float = 12.0,
        max_buffered_chars: int = 128,
        max_buffered_chunks: int = 8,
        flush_on_newline: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._low = index(low_concurrency_streams)
        self._high = index(high_concurrency_streams)
        self._max_chars = index(max_buffered_chars)
        self._max_chunks = index(max_buffered_chunks)
        self._max_window_ms = float(max_window_ms)
        if not 0 <= self._low < self._high:
            raise ValueError("concurrency thresholds must satisfy 0 <= low < high")
        if min(self._max_chars, self._max_chunks) < 1:
            raise ValueError("buffered character and chunk limits must be positive")
        if not isfinite(self._max_window_ms) or self._max_window_ms < 0:
            raise ValueError("max_window_ms must be finite and non-negative")
        self._flush_on_newline = flush_on_newline
        self._clock = clock
        self._lock = Lock()
        self._active_streams = 0
        self._total_streams = 0
        self._raw_chunks = 0
        self._flushed = 0
        self._saved = 0
        self._ttft = 0

    def target_window_ms(self, active_streams: int) -> float:
        """Linearly interpolate the hold window between the two thresholds."""
        if active_streams <= self._low:
            return 0.0
        if active_streams >= self._high:
            return self._max_window_ms
        return self._max_window_ms * ((active_streams - self._low) / (self._high - self._low))

    def open_stream(self) -> AdaptiveSSEStreamBufferV3:
        return AdaptiveSSEStreamBufferV3(self)

    def _open(self) -> None:
        with self._lock:
            self._active_streams += 1
            self._total_streams += 1

    def _close(self) -> None:
        with self._lock:
            self._active_streams -= 1

    def _current_window_ms(self) -> float:
        with self._lock:
            return self.target_window_ms(self._active_streams)

    def _record(
        self, *, raw_chunks: int = 0, frame: CoalescedSSEFlushV3 | None = None, first: bool = False
    ) -> None:
        with self._lock:
            self._raw_chunks += raw_chunks
            if frame is not None:
                self._flushed += 1
                self._saved += frame.raw_chunks_merged - 1
            self._ttft += first

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_streams": self._active_streams,
                "total_streams": self._total_streams,
                "raw_chunks_in": self._raw_chunks,
                "frames_flushed": self._flushed,
                "chunks_saved": self._saved,
                "ttft_immediate_flushes": self._ttft,
            }


class AdaptiveSSEStreamBufferV3:
    """Buffer only text/reasoning; the caller owns timers and wire emission.

    Flush before emitting any tool, error, or finish frame. Closing disposes
    of the buffer (for example on a disconnect); flush explicitly on a normal
    finish. If text is pending and reasoning resumes, the single-result API
    returns the earlier text first and keeps the new chunk for the next flush.
    """

    def __init__(self, policy: AdaptiveSSECoalescerPolicyV3) -> None:
        self._policy = policy
        self._lock = Lock()
        self._closed = False
        self._first_sent = False
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self._started_at = 0.0
        self._chunks = 0
        self._chars = 0
        self._newline = False
        self._policy._open()

    def _append(self, text: str, reasoning: str, now: float) -> None:
        if not self._chunks:
            self._started_at = now
        if text:
            self._text.append(text)
        if reasoning:
            self._reasoning.append(reasoning)
        self._chars += len(text) + len(reasoning)
        self._chunks += 1
        if self._policy._flush_on_newline and ("\n" in text or "\n" in reasoning):
            self._newline = True

    def _clear(self) -> None:
        self._text.clear()
        self._reasoning.clear()
        self._chunks = self._chars = 0
        self._newline = False

    def _flush(self, now: float, reason: str) -> CoalescedSSEFlushV3:
        frame = CoalescedSSEFlushV3(
            "".join(self._text), "".join(self._reasoning), self._chunks,
            max(0.0, (now - self._started_at) * 1000.0), reason,
        )
        self._clear()
        return frame

    def _due_reason(self, now: float) -> str | None:
        if self._reasoning and self._text:
            return "channel_switch"
        window_ms = self._policy._current_window_ms()
        if window_ms == 0:
            return "unthrottled_low_concurrency"
        if self._chunks >= self._policy._max_chunks:
            return "chunk_cap"
        if self._chars >= self._policy._max_chars:
            return "char_cap"
        if self._newline:
            return "newline_boundary"
        if now >= self._started_at + window_ms / 1000.0:
            return "window_elapsed"
        return None

    def push_delta(self, *, text: str = "", reasoning: str = "") -> CoalescedSSEFlushV3 | None:
        with self._lock:
            if self._closed:
                raise RuntimeError("SSE stream buffer is closed")
            if not text and not reasoning:
                return None
            if not self._first_sent:
                self._first_sent = True
                frame = CoalescedSSEFlushV3(text, reasoning, 1, 0.0, "first_token_ttft")
                self._policy._record(raw_chunks=1, frame=frame, first=True)
                return frame

            now = self._policy._clock()
            if self._text and reasoning:
                # A single flush emits reasoning then text, so it cannot
                # also represent earlier text followed by new reasoning.
                frame = self._flush(now, "channel_switch")
                self._append(text, reasoning, now)
            else:
                self._append(text, reasoning, now)
                reason = self._due_reason(now)
                frame = self._flush(now, reason) if reason is not None else None
            self._policy._record(raw_chunks=1, frame=frame)
            return frame

    def flush_if_due(self) -> CoalescedSSEFlushV3 | None:
        with self._lock:
            if not self._chunks:
                return None
            now = self._policy._clock()
            reason = self._due_reason(now)
            if reason is None:
                return None
            frame = self._flush(now, reason)
            self._policy._record(frame=frame)
            return frame

    def flush_immediate(self, reason: str = "terminal_or_tool_boundary") -> CoalescedSSEFlushV3 | None:
        with self._lock:
            if not self._chunks:
                return None
            frame = self._flush(self._policy._clock(), reason)
            self._policy._record(frame=frame)
            return frame

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._clear()
                self._policy._close()
