# cython: annotation_typing=False
"""Transfer a completed turn from device ownership to the prefix cache."""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax

from torad_tpu.cache.offload import mirror
from torad_tpu.cache.prefix.entries import SubPageTailSnapshot
from torad_tpu.cache.prefix.pages import (
    BoundarySnapshot,
    StoredBoundarySnapshot,
    copy_payload_to_host,
)
from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE

if TYPE_CHECKING:
    from torad_tpu.cache.offload.write_through import TurnMirrors
    from torad_tpu.engine.sessions.boundary import AsyncBoundarySnapshotter


@dataclass
class PendingTurnParkJob:
    session_id: str
    slot_id: int
    token_ids: list[int]
    page_table: list[int]
    cached_page_hashes: list[bytes]
    device_boundary_tuple: tuple[Any, ...]
    device_tail_tuple: tuple[Any, ...] | None
    tail_phys_page: int | None
    submitted_at: float
    host_mirror_pages: tuple[tuple[int, Any], ...] = ()
    page_hashes: tuple[bytes, ...] = ()
    finish_reason: str = "stop"
    tool_think_deadline: float = 0.0


def commit_turn(
    cache: TurnAwarePrefixCacheV3, tokens: list[int], pages: list[int],
    cached: Sequence[bytes], hashes: Sequence[bytes], boundary: BoundarySnapshot,
    tail: SubPageTailSnapshot | None, finish_reason: str, think_deadline: float,
) -> tuple[list[int], StoredBoundarySnapshot | None]:
    """Transfer caller pins once. Return only pages not owned by the committed turn."""
    total = len(tokens)
    used = (total + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
    last = cache.get_entry(hashes[-1]) if hashes else None
    aligned = last.snapshot if last is not None else None
    duplicates, private_tail = cache.commit_completed_turn(
        tokens, pages[:used], already_cached_hashes=cached,
        boundary_snapshot=boundary, tail_snapshot=tail,
        aligned_boundary_snapshot=aligned, release_caller_pins=True,
        finish_reason=finish_reason, tool_think_deadline=think_deadline,
    )
    return duplicates + private_tail + pages[used:], boundary if total % BLOCKSPEC_PAGE_SIZE == 0 else aligned


@dataclass(frozen=True, slots=True)
class TurnCommitter:
    """The worker sees detached slices and host services, never live donated buffers."""

    cache: TurnAwarePrefixCacheV3
    snapshots: AsyncBoundarySnapshotter | None
    mirrors: TurnMirrors | None

    def __call__(self, job: PendingTurnParkJob) -> tuple[int, list[int]]:
        raw, tail_host = jax.device_get((job.device_boundary_tuple, job.device_tail_tuple))
        state = copy_payload_to_host(raw)
        boundary = BoundarySnapshot(
            swa_state=state[0], conv_state=state[1], dspark_state=state[2] if len(state) > 2 else None,
            boundary_tokens=len(job.token_ids),
        )
        tail = mirror.subpage_tail(tail_host, job.token_ids, boundary) if tail_host is not None else None
        if self.snapshots is not None:
            self.snapshots.wait_for_hashes(job.cached_page_hashes)

        freed, aligned = commit_turn(
            self.cache, job.token_ids, job.page_table, job.cached_page_hashes, job.page_hashes,
            boundary, tail, job.finish_reason, job.tool_think_deadline,
        )
        if self.mirrors is not None:
            self.mirrors.publish(
                self.cache, job.page_hashes, job.page_table, job.host_mirror_pages, boundary, aligned,
            )
        return job.slot_id, freed


class AsyncTurnParker:
    """Off-loads `close_session()` D2H snapshot materialization & prefix-cache commit off the TPU thread."""

    def __init__(
        self,
        materialize_and_commit_fn: Callable[[PendingTurnParkJob], tuple[int, list[int]]],
        *,
        on_error_release_pages_fn: Callable[[list[bytes]], None] | None = None,
    ) -> None:
        self._commit_fn = materialize_and_commit_fn
        self._on_error_release_pages_fn = on_error_release_pages_fn
        self._q: queue.Queue[tuple[int, PendingTurnParkJob] | None] = queue.Queue()
        self._reclaimed: deque[tuple[int, list[int]]] = deque()
        self._reclaimed_hashes: deque[bytes] = deque()
        self._reclaim_lock = threading.Lock()
        self._cond = threading.Condition()
        self._pending_count: int = 0
        self._completed_count: int = 0
        self._errors: int = 0
        self._closed: bool = False
        self._next_job_id: int = 0
        self._inflight_jobs: dict[int, PendingTurnParkJob] = {}
        self._worker = threading.Thread(
            target=self._worker_loop, name="tpu-async-turn-parker", daemon=True
        )
        self._worker.start()

    @staticmethod
    def _kick_async_d2h(tree: Any) -> None:
        if tree is None:
            return
        if isinstance(tree, (tuple, list)):
            for item in tree:
                AsyncTurnParker._kick_async_d2h(item)
            return
        fn = getattr(tree, "copy_to_host_async", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    @property
    def completed_seq(self) -> int:
        return self._completed_count

    @property
    def pending_count(self) -> int:
        with self._cond:
            return self._pending_count

    def submit(self, job: PendingTurnParkJob) -> None:
        self._kick_async_d2h(job.device_boundary_tuple)
        self._kick_async_d2h(job.device_tail_tuple)
        with self._cond:
            if self._closed:
                raise RuntimeError("AsyncTurnParker is closed")
            self._next_job_id += 1
            job_id = self._next_job_id
            self._inflight_jobs[job_id] = job
            self._pending_count += 1
            # Publish to the unbounded FIFO before close can enqueue its sentinel.
            self._q.put((job_id, job))

    @staticmethod
    def _job_could_match(
        job: PendingTurnParkJob,
        prompt_tokens: Sequence[int],
        page_size: int = BLOCKSPEC_PAGE_SIZE,
    ) -> bool:
        """O(1) check whether an in-flight parked turn could supply cached prefix tokens for `prompt_tokens`."""
        n_p = len(prompt_tokens)
        j_toks = job.token_ids
        n_j = len(j_toks)
        if n_p <= 1 or n_j <= 0:
            return False
        base = len(job.cached_page_hashes) * max(1, int(page_size))
        if n_p <= base:
            return False
        head_n = min(32, n_p, n_j)
        for i in range(head_n):
            if int(prompt_tokens[i]) != int(j_toks[i]):
                return False
        if n_p >= n_j:
            tail_start = max(0, n_j - 32)
            for i in range(tail_start, n_j):
                if int(prompt_tokens[i]) != int(j_toks[i]):
                    return False
        if base < n_j:
            chk_n = min(16, n_p - base, n_j - base)
            for i in range(chk_n):
                if int(prompt_tokens[base + i]) != int(j_toks[base + i]):
                    return False
        return True

    def wait_if_matching(
        self,
        prompt_tokens: Sequence[int],
        *,
        page_size: int = BLOCKSPEC_PAGE_SIZE,
        timeout_s: float | None = None,
        timeout: float | None = None,
    ) -> bool:
        eff_timeout = timeout_s if timeout_s is not None else timeout
        if eff_timeout is not None and float(eff_timeout) < 0.0:
            raise ValueError(f"timeout_s must be >= 0, got {eff_timeout}")
        deadline = (time.monotonic() + float(eff_timeout)) if eff_timeout is not None else None
        with self._cond:
            target_ids = [
                jid
                for jid, job in self._inflight_jobs.items()
                if self._job_could_match(job, prompt_tokens, page_size=page_size)
            ]
            if not target_ids:
                return False
            while not self._closed and any(jid in self._inflight_jobs for jid in target_ids):
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return False
                else:
                    rem = None
                self._cond.wait(timeout=rem)
            return not any(jid in self._inflight_jobs for jid in target_ids)

    def drain_reclaimed(self) -> tuple[list[int], list[int]]:
        slots: list[int] = []
        pages: list[int] = []
        with self._reclaim_lock:
            while self._reclaimed:
                s_id, p_list = self._reclaimed.popleft()
                slots.append(s_id)
                pages.extend(p_list)
        return slots, pages

    def drain_reclaimed_hashes(self) -> list[bytes]:
        hashes: list[bytes] = []
        with self._reclaim_lock:
            while self._reclaimed_hashes:
                hashes.append(self._reclaimed_hashes.popleft())
        return hashes

    def flush(self, timeout: float | None = None) -> bool:
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        with self._cond:
            while self._pending_count > 0 and not self._closed:
                rem = (deadline - time.monotonic()) if deadline is not None else None
                if rem is not None and rem <= 0:
                    return False
                self._cond.wait(timeout=rem)
            return self._pending_count == 0

    def close(self, timeout: float | None = None) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        self._q.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=timeout)

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {
                "pending": self._pending_count,
                "completed": self._completed_count,
                "errors": self._errors,
            }

    def _worker_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                with self._cond:
                    self._cond.notify_all()
                break
            job_id, job = item
            try:
                slot_id, freed_pages = self._commit_fn(job)
                with self._reclaim_lock:
                    self._reclaimed.append((slot_id, freed_pages))
            except Exception as exc:
                print(
                    f"[async_turn_parker] commit failed for {job.session_id}: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                n_cached = len(job.cached_page_hashes)
                cached_phys = set(job.page_table[:n_cached])
                fallback_pages = list(job.page_table[n_cached:])
                if (
                    job.tail_phys_page is not None
                    and job.tail_phys_page not in fallback_pages
                    and job.tail_phys_page not in cached_phys
                ):
                    fallback_pages.append(job.tail_phys_page)
                hashes_to_enqueue = list(job.cached_page_hashes)
                if hashes_to_enqueue and self._on_error_release_pages_fn is not None:
                    try:
                        self._on_error_release_pages_fn(hashes_to_enqueue)
                        hashes_to_enqueue = []
                    except Exception as rel_exc:
                        print(
                            f"[async_turn_parker] error-path release_pages failed for {job.session_id}: "
                            f"{type(rel_exc).__name__}: {rel_exc}",
                            file=sys.stderr,
                        )
                with self._reclaim_lock:
                    self._reclaimed.append((job.slot_id, fallback_pages))
                    if hashes_to_enqueue:
                        self._reclaimed_hashes.extend(hashes_to_enqueue)
                with self._cond:
                    self._errors += 1
            finally:
                del item, job
                with self._cond:
                    self._inflight_jobs.pop(job_id, None)
                    self._pending_count -= 1
                    self._completed_count += 1
                    self._cond.notify_all()
