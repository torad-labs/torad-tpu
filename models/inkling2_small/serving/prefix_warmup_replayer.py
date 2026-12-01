# cython: annotation_typing=False
"""Replay hot prefixes in idle serving ticks, using the engine's own KV slots."""

from __future__ import annotations

from dataclasses import dataclass, replace
from threading import Lock
from typing import Any, Callable, Sequence
from uuid import uuid4


@dataclass(frozen=True)
class PrefixReplayJob:
    job_id: str
    name: str
    token_ids: tuple[int, ...]
    priority_score: float
    cursor_pos: int = 0
    session_id: str | None = None


@dataclass(frozen=True)
class ReplayTickResult:
    ran: bool
    job_id: str | None
    name: str | None
    tokens_advanced: int
    completed_and_pinned: bool
    aborted_for_foreground: bool
    reason: str


class BackgroundPrefixPinReplayerV3:
    """Run at most one prefill slice per tick, and only while serving is idle.

    Call from the scheduler that owns foreground dispatch, with fresh activity
    counts. Before admitting foreground work, give replay a tick with the new
    counts so it can release its slot. An in-flight slice cannot be interrupted;
    the slice size bounds work between those scheduling points. No worker is
    started and queue/stat callers never hold the engine callback lock.

    Callbacks own slot allocation, KV page layout and cleanup. Opening must not
    compute the uncached suffix; advancing takes a token budget and returns the
    absolute new cursor. Finalizing pins the prefix and closes the replay
    session. Abort must also accept an ID from a partially failed open.
    """

    def __init__(
        self,
        *,
        page_size: int = 1024,
        slice_tokens: int = 512,
        max_queued_jobs: int = 32,
        abort_active_job_on_foreground_arrival: bool = True,
    ) -> None:
        if page_size <= 0 or slice_tokens <= 0 or max_queued_jobs < 0:
            raise ValueError("page_size and slice_tokens must be positive; queue capacity must be nonnegative")
        self.page_size = page_size
        self.slice_tokens = slice_tokens
        self.max_queued_jobs = max_queued_jobs
        self.abort_active_job_on_foreground_arrival = abort_active_job_on_foreground_arrival
        self._state_lock = Lock()
        self._tick_lock = Lock()
        self._queue: dict[tuple[int, ...], PrefixReplayJob] = {}
        self._resume_first: tuple[int, ...] | None = None
        self._active: PrefixReplayJob | None = None
        self._jobs_completed = 0
        self._tokens_replayed = 0
        self._foreground_aborts = 0
        self._already_pinned_skips = 0

    def _evict_lowest(self) -> tuple[int, ...]:
        # Preserve FIFO on ties by evicting the newest of equal-priority jobs.
        victim = min(reversed(self._queue.values()), key=lambda job: job.priority_score)
        del self._queue[victim.token_ids]
        if self._resume_first == victim.token_ids:
            self._resume_first = None
        return victim.token_ids

    def enqueue(
        self, name: str, token_ids: Sequence[int], *, priority_score: float = 1.0
    ) -> PrefixReplayJob | None:
        """Return the retained job, or None for an empty or dropped prefix."""
        tokens = tuple(token_ids)
        if not tokens:
            return None
        with self._state_lock:
            active = self._active
            if active is not None and active.token_ids == tokens:
                if priority_score > active.priority_score:
                    active = replace(active, priority_score=priority_score)
                    self._active = active
                return active

            job = self._queue.get(tokens)
            if job is not None:
                if priority_score > job.priority_score:
                    job = replace(job, priority_score=priority_score)
                    self._queue[tokens] = job
                return job

            job = PrefixReplayJob(uuid4().hex, name, tokens, priority_score)
            self._queue[tokens] = job
            if len(self._queue) > self.max_queued_jobs and self._evict_lowest() == tokens:
                return None
            return job

    def enqueue_batch(
        self, items: Sequence[tuple[str, Sequence[int]]], *, base_priority: float = 100.0
    ) -> int:
        """Accept a utility-ranked replay_pin_queue; count successful enqueues."""
        accepted = 0
        for rank, (name, tokens) in enumerate(items):
            if self.enqueue(name, tokens, priority_score=base_priority - rank) is not None:
                accepted += 1
        return accepted

    def can_step_now(
        self,
        *,
        active_decode_sessions: int = 0,
        prefilling_sessions: int = 0,
        pending_requests: int = 0,
        memory_pressure_state: str = "normal",
        draining: bool = False,
    ) -> tuple[bool, str]:
        if draining:
            return False, "draining"
        if memory_pressure_state != "normal":
            return False, "memory_pressure"
        if pending_requests:
            return False, "pending_requests"
        if prefilling_sessions:
            return False, "prefilling_sessions"
        if active_decode_sessions:
            return False, "active_decode_sessions"
        return True, "idle_ok"

    def step_once(
        self,
        *,
        open_replay_fn: Callable[[str, list[int]], int],
        advance_chunk_fn: Callable[[str, int], int],
        finalize_pin_fn: Callable[[str, str, tuple[int, ...]], None],
        abort_replay_fn: Callable[[str], None],
        is_already_pinned_fn: Callable[[tuple[int, ...]], bool] | None = None,
        active_decode_sessions: int = 0,
        prefilling_sessions: int = 0,
        pending_requests: int = 0,
        memory_pressure_state: str = "normal",
        draining: bool = False,
    ) -> ReplayTickResult:
        allowed, reason = self.can_step_now(
            active_decode_sessions=active_decode_sessions,
            prefilling_sessions=prefilling_sessions,
            pending_requests=pending_requests,
            memory_pressure_state=memory_pressure_state,
            draining=draining,
        )
        if not self._tick_lock.acquire(blocking=False):
            return ReplayTickResult(False, None, None, 0, False, False, "step_in_progress")
        try:
            if not allowed:
                return self._pause(reason, abort_replay_fn)

            job = self._next_unpinned_job(is_already_pinned_fn)
            if job is None:
                return ReplayTickResult(False, None, None, 0, False, False, "queue_empty")

            session_id = job.session_id
            opening = session_id is None
            if session_id is None:
                session_id = f"prefix-replay-{uuid4().hex}"

            length = len(job.token_ids)
            try:
                pos = min(length, open_replay_fn(session_id, list(job.token_ids))) if opening else job.cursor_pos
                new_pos = pos
                if pos < length:
                    new_pos = min(length, advance_chunk_fn(session_id, self.slice_tokens))
                advanced = new_pos - pos
                if pos < 0 or not 0 <= advanced <= self.slice_tokens:
                    raise ValueError("replay callbacks returned a cursor outside the slice budget")

                with self._state_lock:
                    active = self._active
                    assert active is not None
                    self._active = replace(active, session_id=session_id, cursor_pos=new_pos)
                    self._tokens_replayed += advanced

                completed = new_pos == length
                if completed:
                    finalize_pin_fn(session_id, job.name, job.token_ids)
                    with self._state_lock:
                        self._active = None
                        self._jobs_completed += 1
            except Exception:
                try:
                    abort_replay_fn(session_id)
                finally:
                    with self._state_lock:
                        self._active = None
                raise

            return ReplayTickResult(
                True, job.job_id, job.name, advanced, completed, False,
                "pinned" if completed else "slice_replayed",
            )
        finally:
            self._tick_lock.release()

    def _next_unpinned_job(
        self, is_already_pinned_fn: Callable[[tuple[int, ...]], bool] | None
    ) -> PrefixReplayJob | None:
        with self._state_lock:
            if self._active is not None:
                return self._active
            checks = len(self._queue)

        # New producers cannot extend the current tick's cache probes.
        for _ in range(checks):
            with self._state_lock:
                tokens = self._resume_first
                if tokens is None:
                    tokens = max(self._queue.values(), key=lambda job: job.priority_score).token_ids
                self._resume_first = None
                job = self._queue.pop(tokens)
                self._active = job

            try:
                if is_already_pinned_fn is None or not is_already_pinned_fn(tokens):
                    return job
            except Exception:
                with self._state_lock:
                    self._active = None
                raise

            with self._state_lock:
                self._active = None
                self._already_pinned_skips += 1
        return None

    def _pause(self, reason: str, abort: Callable[[str], None]) -> ReplayTickResult:
        with self._state_lock:
            job = self._active
        if job is None or job.session_id is None or not self.abort_active_job_on_foreground_arrival:
            return ReplayTickResult(False, None, None, 0, False, False, reason)

        abort(job.session_id)
        with self._state_lock:
            active = self._active
            assert active is not None
            if len(self._queue) >= self.max_queued_jobs:
                self._evict_lowest()
            self._queue[active.token_ids] = replace(active, cursor_pos=0, session_id=None)
            self._resume_first = active.token_ids
            self._active = None
            self._foreground_aborts += 1
        return ReplayTickResult(False, job.job_id, job.name, 0, False, True, reason)

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            active = self._active
            return {
                "queued_jobs": len(self._queue),
                "active_job": None if active is None else {
                    "job_id": active.job_id,
                    "name": active.name,
                    "cursor_pos": active.cursor_pos,
                    "session_id": active.session_id,
                    "priority_score": active.priority_score,
                    "total_tokens": len(active.token_ids),
                },
                "jobs_completed": self._jobs_completed,
                "tokens_replayed": self._tokens_replayed,
                "foreground_aborts": self._foreground_aborts,
                "already_pinned_skips": self._already_pinned_skips,
            }
