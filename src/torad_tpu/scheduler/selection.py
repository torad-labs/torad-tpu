# cython: annotation_typing=False
"""Choose which waiting requests can start together. Only the loop changes the live queues."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from torad_tpu.engine.interface import Engine
from torad_tpu.scheduler import prefill
from torad_tpu.scheduler.admission import (
    AdmissionBatchPlanV3,
    PrefixAwareAdmissionControllerV3,
    decompose_engine_page_pool_v3,
    estimate_cold_prefill_tokens_v3,
)
from torad_tpu.scheduler.interleave import (
    DEFAULT_FAST_COLD_TOKENS_THRESHOLD,
    DEFAULT_HEAVY_AGING_TAU_S,
    DEFAULT_HEAVY_MAX_WAIT_S,
    DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD,
    PrefillStormGuard,
    compute_cold_burst_heavy_prefill_cap,
    filter_two_lane_admission_indices,
)
from torad_tpu.scheduler.prefix import MIN_SHARED_TOKENS, select_prefix_leaders
from torad_tpu.scheduler.requests import _PendingRequest, _PrefillJob, _req_vtc_key


@dataclass(frozen=True, slots=True)
class PagePressure:
    request: _PendingRequest
    needed_pages: int


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    """Return requests rather than indices into a filtered, reordered page plan."""

    ready: tuple[_PendingRequest, ...]
    waiting: tuple[_PendingRequest, ...]
    deferred_heavy: frozenset[str]
    pressure: PagePressure | None
    resume_headroom: int | None


def cache_epoch(engine: Engine) -> tuple[int, int]:
    progress = getattr(engine, "cache_progress", None)
    return progress() if progress is not None else (0, 0)


def estimate_pending_cold_tokens(engine: Engine, req: _PendingRequest, *, reuse: bool = False) -> int:
    """Admission must see synchronous writes. Only the per-decode backlog hint may reuse a prior estimate."""
    epoch = cache_epoch(engine)
    if reuse and req.last_estimated_cold_tokens is not None and req.last_estimated_cold_sig == epoch:
        return req.last_estimated_cold_tokens
    cache = getattr(engine, "prefix_cache", None)
    if cache is None:
        return len(req.prompt_tokens)
    cold = estimate_cold_prefill_tokens_v3(
        cache, req.prompt_tokens, precomputed_hashes=req.page_hashes or None,
        tiered_kv=getattr(engine, "tiered_kv", None),
    )
    req.last_estimated_cold_tokens = cold
    req.last_estimated_cold_sig = epoch
    return cold


def _page_pressure(
    plan: AdmissionBatchPlanV3, candidates: Sequence[_PendingRequest], *,
    cold_limit: int | None, active: int, available: int, reserved: int,
    full_prefill: int, min_headroom: int,
) -> PagePressure | None:
    """Target the first fitting lane; swapping the last decoder must leave room for a full prefill."""
    if not active or 0 in plan.over_capacity_indices:
        return None
    for i, cold in enumerate(plan.per_candidate_cold_tokens):
        if i in plan.over_capacity_indices or (cold_limit is not None and cold > cold_limit):
            continue
        target = plan.per_candidate_charged_pages[i] + reserved + max(min_headroom, active - 1)
        if active == 1 or full_prefill:
            full = full_prefill + plan.per_candidate_new_pages[i] + (min_headroom if full_prefill else 0)
            target = max(target, full)
        return PagePressure(candidates[i], max(1, target - available))
    return None


class AdmissionRound:
    """Keep the same wait order and prefill jobs while re-sampling capacity after a swap."""

    def __init__(
        self, engine: Engine, guard: PrefillStormGuard, pages: PrefixAwareAdmissionControllerV3 | None,
        pending: Sequence[_PendingRequest], prefilling: Sequence[_PrefillJob], *, now: float,
    ) -> None:
        self.engine = engine
        self.guard = guard
        self.pages = pages
        self.pending = pending
        self.prefilling = prefilling
        self.now = now
        self.warm = guard.warm_cold_tokens_threshold
        self.heavy = sum(prefill.is_heavy_prefill_job(engine, j, self.warm) for j in prefilling)
        self.fast = sum(prefill.is_fast_cold_prefill_job(engine, j, self.warm) for j in prefilling)
        self.deep = sum(prefill.is_deep_cold_prefill_job(engine, j) for j in prefilling)

    def _estimate(self, i: int) -> int:
        if i not in self._cold:
            self._cold[i] = estimate_pending_cold_tokens(self.engine, self.pending[i])
        return self._cold[i]

    def _lane_rank(self, i: int) -> tuple[int, float, int]:
        req = self.pending[i]
        cold = self._estimate(i)
        if cold <= self.warm:
            return 0, float(i), i
        wait = max(0.0, self.now - req.created_at)
        if wait >= DEFAULT_HEAVY_MAX_WAIT_S:
            return 1, -wait, i
        lane = 2 if cold <= DEFAULT_FAST_COLD_TOKENS_THRESHOLD else 3
        return lane, cold / (1.0 + wait / DEFAULT_HEAVY_AGING_TAU_S), i

    def _eligible(self, cold: dict[int, int], has_leader: bool) -> list[int]:
        # A follower held by a running leader must not consume the last slot in the page plan.
        indices = list(range(len(self.pending)))
        if has_leader:
            indices, _ = select_prefix_leaders(
                self.engine, self.prefilling, indices, self.pending, cold, dedup_within_batch=False,
            )
        # Preserve the caller's virtual-time ordering across tenants and priority classes.
        if (len(indices) > 1 and len({_req_vtc_key(r) for r in self.pending}) == 1
                and not any(r.background for r in self.pending)):
            indices.sort(key=self._lane_rank)
        return indices

    def _burst_limits(self, active: int, available: int) -> tuple[int, int | None]:
        cap = self.guard.max_concurrent_heavy_prefills
        if self.pages is None or active or self.guard.fixed_heavy_cap:
            return cap, None
        tier = getattr(self.engine, "tiered_kv", None)
        total = getattr(self.engine, "global_kv_pages", 0) or getattr(tier, "max_hbm_pages", 0)
        return compute_cold_burst_heavy_prefill_cap(
            base_max_concurrent_heavy=cap,
            active_decode_count=active,
            active_deep_cold_prefills=self.deep,
            has_medium_cold_candidate=any(
                self.warm < self._estimate(i) <= DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD
                for i in range(len(self.pending))
            ),
            hbm_occupancy_ratio=max(0.0, 1.0 - available / total) if total else 0.0,
        )

    def select(self, *, slots: int, active: int, paused: bool) -> AdmissionDecision:
        """Choose a batch for the current capacity without starting or suspending a session."""
        pressure = None
        resume_headroom = None
        if self.pages is not None:
            free, evictable = decompose_engine_page_pool_v3(self.engine)
        else:
            free, evictable = 0, 0
        self._cold: dict[int, int] = {}
        cap, deep_cap = self._burst_limits(active, free + evictable)
        # A copy can outlive its prefill job. Exclude these followers before a
        # slot is spent, even when every existing session has moved to decode.
        filter_followers = bool(getattr(self.engine, "has_pending_snapshots", False)) or any(
            prefill.is_heavy_prefill_job(self.engine, j, MIN_SHARED_TOKENS) for j in self.prefilling
        )
        cold = self._cold
        if self.pages is None or filter_followers:
            for i, req in enumerate(self.pending):
                if len(req.prompt_tokens) > MIN_SHARED_TOKENS:
                    self._estimate(i)
                else:
                    cold[i] = len(req.prompt_tokens)
        if self.pages is None:
            chosen = list(range(len(self.pending)))
        else:
            eligible = self._eligible(cold, filter_followers)
            candidates = [self.pending[i] for i in eligible]
            reserved = self.engine.reserved_prefill_pages()
            full = prefill.inflight_prefill_pages(self.engine, self.prefilling)
            warm_only = self.warm if self.heavy >= cap else None
            overflow = DEFAULT_FAST_COLD_TOKENS_THRESHOLD if warm_only is not None and not self.fast else None
            epoch = cache_epoch(self.engine)
            plan = self.pages.plan_from_requests(
                candidates,
                free_unpinned_pages=free,
                evictable_cached_pages=evictable,
                active_decode_count=active,
                max_batch_slots_available=slots,
                prefix_cache=getattr(self.engine, "prefix_cache", None),
                warm_only_threshold=warm_only,
                fast_cold_overflow_threshold=overflow,
                reserved_pages=reserved,
                tiered_kv=getattr(self.engine, "tiered_kv", None),
                inflight_prefill_full_pages=full,
                inflight_prefill_count=len(self.prefilling),
            )
            for pos, estimate in enumerate(plan.per_candidate_cold_tokens):
                cold[eligible[pos]] = estimate
                candidates[pos].last_estimated_cold_tokens = estimate
                candidates[pos].last_estimated_cold_sig = epoch
            chosen = [eligible[pos] for pos in plan.admitted_indices]
            if not chosen and eligible and not active and not self.prefilling and not paused:
                # Let the engine return a capacity error instead of stranding an oversized head.
                chosen = [eligible[0]]
            if not chosen:
                minimum = self.pages.min_decode_headroom_pages
                pressure = _page_pressure(
                    plan, candidates, cold_limit=overflow or warm_only, active=active,
                    available=free + evictable, reserved=reserved, full_prefill=full, min_headroom=minimum,
                )
                if paused and (not candidates or plan.deferred_heavy):
                    resume_headroom = max(active, minimum) + full

        if chosen:
            chosen, _ = filter_two_lane_admission_indices(
                chosen, [cold[i] for i in chosen],
                active_heavy_prefills=self.heavy,
                max_concurrent_heavy_prefills=cap,
                warm_cold_tokens_threshold=self.warm,
                wait_seconds_by_candidate=[max(0.0, self.now - self.pending[i].created_at) for i in chosen],
                active_fast_cold_prefills=self.fast,
                active_deep_cold_prefills=self.deep,
                max_concurrent_deep_cold_prefills=deep_cap,
            )
            chosen, _ = select_prefix_leaders(self.engine, self.prefilling, chosen, self.pending, cold)
            chosen = chosen[:slots]
        admitted = set(chosen)
        return AdmissionDecision(
            ready=tuple(self.pending[i] for i in chosen),
            waiting=tuple(req for i, req in enumerate(self.pending) if i not in admitted),
            deferred_heavy=frozenset(
                req.req_id for i, req in enumerate(self.pending) if i not in admitted and cold.get(i, len(req.prompt_tokens)) > self.warm
            ),
            pressure=pressure,
            resume_headroom=resume_headroom,
        )
