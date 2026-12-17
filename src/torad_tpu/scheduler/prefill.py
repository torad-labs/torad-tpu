# cython: annotation_typing=False
"""Classify cold work and account for outstanding prefill page demand."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from torad_tpu.cache.paging.chunks import PADDED_PREFILL_BUCKETS
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.engine.interface import Engine
from torad_tpu.scheduler.interleave import (
    DEFAULT_FAST_COLD_TOKENS_THRESHOLD,
    DEFAULT_MAX_JOB_CHUNK_WAIT_S,
    DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD,
    PrefillPassSelection,
    choose_prefill_pass_indices,
)
from torad_tpu.scheduler.fairness import VirtualTokenCounterSchedulerV3
from torad_tpu.scheduler.policy.chunking import (
    SOLO_WARM_PREFILL_BUCKETS,
    WARM_PREFILL_CHUNK_BUCKETS,
)
from torad_tpu.scheduler.requests import _PendingRequest, _PrefillJob


def charge_prefill(req: _PendingRequest, cached: int, vtc: VirtualTokenCounterSchedulerV3) -> None:
    """Charge a bound prefix once, never a proposed restore depth."""
    if not req.vtc_prefill_charged:
        vtc.charge_tokens(
            req.vtc_key, hbm_cached=cached, cold_prefill=max(0, len(req.prompt_tokens) - cached),
        )
        req.vtc_prefill_charged = True


def remaining_prefill_tokens(engine: Engine, job: _PrefillJob) -> int:
    sess = getattr(engine, "sessions", {}).get(job.session_id)
    if sess is not None and getattr(sess, "prefill_tokens", None):
        return max(0, len(sess.prefill_tokens) - int(getattr(sess, "prefill_pos", 0)))
    return len(job.req.prompt_tokens)


def is_heavy_prefill_job(engine: Engine, job: _PrefillJob, warm_thresh: int) -> bool:
    """Keep a heavy prefill counted until it finishes so #2 waits for #1's prefix cache commit."""
    init_cold = max(0, len(job.req.prompt_tokens) - int(job.cached_tokens))
    return init_cold > warm_thresh or remaining_prefill_tokens(engine, job) > warm_thresh


def is_fast_cold_prefill_job(engine: Engine, job: _PrefillJob, warm_thresh: int) -> bool:
    if not is_heavy_prefill_job(engine, job, warm_thresh):
        return False
    init_cold = max(0, len(job.req.prompt_tokens) - int(job.cached_tokens))
    return init_cold <= DEFAULT_FAST_COLD_TOKENS_THRESHOLD


def is_deep_cold_prefill_job(engine: Engine, job: _PrefillJob) -> bool:
    init_cold = max(0, len(job.req.prompt_tokens) - int(job.cached_tokens))
    return (
        init_cold > DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD
        or remaining_prefill_tokens(engine, job) > DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD
    )


def inflight_prefill_pages(engine: Engine, jobs: Iterable[_PrefillJob]) -> int:
    if not jobs:
        return 0
    sessions_map = getattr(engine, "sessions", {})
    ps = BLOCKSPEC_PAGE_SIZE
    total_rem = 0
    for job in jobs:
        sess = sessions_map.get(job.session_id)
        if sess is not None and getattr(sess, "page_table", None) is not None:
            ptoks = getattr(sess, "prefill_tokens", None) or job.req.prompt_tokens
            need_p = (len(ptoks) + ps - 1) // ps if ptoks else 0
            alloc_p = len(sess.page_table)
            total_rem += max(0, need_p - alloc_p)
        else:
            rem_t = remaining_prefill_tokens(engine, job)
            total_rem += (rem_t + ps - 1) // ps if rem_t > 0 else 0
    return total_rem


def interleave_budget(
    engine: Engine, jobs: Sequence[_PrefillJob], *, active: bool, heavy: bool, normal: int,
    backlog: int, interactive: int, idle: int, warm_threshold: int,
) -> int:
    """Choose one slice budget; only a cold backlog may widen active work to two full chunks."""
    multiple = len(jobs) >= 2
    if active and not heavy:
        if multiple or any(remaining_prefill_tokens(engine, job) <= warm_threshold for job in jobs):
            return max(interactive, min(idle, 2048))
        return interactive
    budget = backlog if active else idle
    if normal >= 2048 and (multiple or sum(remaining_prefill_tokens(engine, j) for j in jobs) >= (4096 if active else 2049)):
        return max(budget, 4096 if active else 16384)
    return budget


_SHORT_SUFFIX = 512
_MAX_COALESCED = 4
_DEEP_UNDERWAY_COMMIT_TOKENS = 16_384
_DEEP_LEADER_AGE_S = 25.0


def _select_indices(
    jobs: Sequence[_PrefillJob], remaining: list[int], positions: list[int], *, now: float,
    active: int, heavy: bool, after_heavy: bool, budget: int, interactive: int, backlog: int,
) -> PrefillPassSelection:
    if after_heavy:
        # Between large idle slices, finish any short suffixes already waiting.
        short = tuple(i for i, n in enumerate(remaining) if n <= _SHORT_SUFFIX)[:_MAX_COALESCED]
        if len(short) >= 2:
            return PrefillPassSelection("coalesced_warm", short, sum(max(1, remaining[i]) for i in short))
        if short:
            return PrefillPassSelection("single_srtf", short, min(budget, _SHORT_SUFFIX))

    waits = [now - (j.req.created_at if j.last_slice_at is None else j.last_slice_at) for j in jobs]
    skips = [j.hol_skips for j in jobs]
    # Run one committed deep cold prefill to completion rather than alternating chunks
    # or letting newly admitted shorter deep prompts leapfrog an elder waiter forever:
    #   1. Finish any deep job already underway (>= 16K device tokens invested).
    #   2. Next, promote any deep job waiting >= 25s in `_prefilling` in FIFO order.
    #   3. Otherwise pick Shortest-Remaining-Tokens-First among fresh deep arrivals.
    deep = [i for i, n in enumerate(remaining) if n > DEFAULT_FAST_COLD_TOKENS_THRESHOLD]
    if len(deep) >= 2:
        def _deep_leader_key(i: int) -> tuple[int, int, float, int]:
            job = jobs[i]
            device_done = max(0, positions[i] - int(job.cached_tokens))
            if device_done >= _DEEP_UNDERWAY_COMMIT_TOKENS:
                return (0, 0, 0.0, remaining[i])
            admitted_at = job.req.created_at if job.admitted_at is None else job.admitted_at
            in_prefill_s = max(0.0, now - float(admitted_at))
            aged = 0 if in_prefill_s >= _DEEP_LEADER_AGE_S else 1
            return (1, aged, (-in_prefill_s if aged == 0 else 0.0), remaining[i])

        leader = min(deep, key=_deep_leader_key)
        for i in deep:
            if i != leader:
                skips[i], waits[i] = 0, 0.0
    return choose_prefill_pass_indices(
        remaining, has_active_decode=bool(active), active_decode_count=active,
        has_heavy_backlog=heavy, active_token_budget=min(budget, interactive),
        backlog_token_budget=min(budget, backlog), idle_token_budget=budget,
        coalesced_max_chunk=_SHORT_SUFFIX, coalesced_batch_size=_MAX_COALESCED,
        job_hol_skips=skips, job_wait_s=waits, max_job_chunk_wait_s=DEFAULT_MAX_JOB_CHUNK_WAIT_S,
        prefix_positions=positions,
        warm_buckets=(WARM_PREFILL_CHUNK_BUCKETS if active else SOLO_WARM_PREFILL_BUCKETS),
    )


@dataclass(frozen=True, slots=True)
class PrefillRow:
    job: _PrefillJob
    restoring: bool
    snapshot_page: int

    def advance(
        self, engine: Engine, count: int, sliced_at: float, vtc: VirtualTokenCounterSchedulerV3,
    ) -> bool:
        """Charge device work once; a restored prefix is cached, not computed."""
        job = self.job
        session = engine.sessions.get(job.session_id)
        if not getattr(session, "pending_tier2_hashes", ()):
            job.req.device_prefilled_tokens += max(0, count)
            if self.restoring and session is not None:
                restored = max(0, session.prefill_pos - max(0, count))
                job.cached_tokens = job.req.cached_tokens = restored
                job.req.resumed = restored > 0
                charge_prefill(job.req, restored, vtc)
        job.consecutive_page_exhaustions = job.hol_skips = 0
        job.last_slice_at = sliced_at
        job.req.transition_state("prefilling", progressed=True)
        return (getattr(session, "last_snapshot_committed_page", 0) or 0) > self.snapshot_page


@dataclass(frozen=True, slots=True)
class PrefillPass:
    """One dispatch in queue order. Only the scheduler changes queue membership."""

    rows: tuple[PrefillRow, ...]
    primary: int
    chunk_cap: int
    prefix_pos: int
    heavy: bool

    @property
    def needed_pages(self) -> int:
        if len(self.rows) > 1:
            return len(self.rows)
        return max(2, (self.chunk_cap + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE)

    def execute(self, engine: Engine) -> list[tuple[int, int | None]]:
        if len(self.rows) == 1:
            job = self.rows[0].job
            return [engine.prefill_one_chunk(
                job.session_id, temperature=job.req.temperature, top_p=job.req.top_p,
                max_chunk_tokens=self.chunk_cap,
            )]
        return engine.prefill_batched_chunks(
            [r.job.session_id for r in self.rows],
            temperatures=[r.job.req.temperature for r in self.rows],
            top_ps=[r.job.req.top_p for r in self.rows],
        )


def plan_pass(
    engine: Engine, jobs: Sequence[_PrefillJob], *, now: float, active: int, heavy: bool,
    after_heavy: bool, budget: int, interactive: int, backlog: int,
) -> PrefillPass:
    """Choose from a nonempty queue and count skips only for rows bypassed by this dispatch."""
    remaining = [remaining_prefill_tokens(engine, job) for job in jobs]
    positions = [max(0, len(j.req.prompt_tokens) - n) for j, n in zip(jobs, remaining)]
    selection = _select_indices(
        jobs, remaining, positions, now=now, active=active, heavy=heavy, after_heavy=after_heavy,
        budget=budget, interactive=interactive, backlog=backlog,
    )
    indices = selection.indices
    if len(indices) > 1:
        ready = getattr(engine, "can_coalesce_prefill_sessions", None)
        if not callable(getattr(engine, "prefill_batched_chunks", None)) or (
            ready is not None and not ready([jobs[i].session_id for i in indices])
        ):
            indices = indices[:1]

    for i, job in enumerate(jobs):
        if i not in indices:
            job.hol_skips += 1
    rows = []
    for i in indices:
        job = jobs[i]
        session = engine.sessions.get(job.session_id)
        rows.append(PrefillRow(
            job, bool(getattr(session, "pending_tier2_hashes", ())),
            getattr(session, "last_snapshot_committed_page", 0) or 0,
        ))
    return PrefillPass(
        tuple(rows), indices[0], max(1, min(budget, selection.token_budget)),
        max(positions[i] for i in indices), remaining[indices[0]] > _SHORT_SUFFIX,
    )


def latency_bucket(results: Sequence[tuple[int, int | None]]) -> int:
    longest = max(n for n, _ in results)
    return next((b for b in PADDED_PREFILL_BUCKETS if b >= longest), PADDED_PREFILL_BUCKETS[-1])
