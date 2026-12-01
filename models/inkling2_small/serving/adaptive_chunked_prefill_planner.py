"""Plan prefill work using committed prefix progress and decode latency headroom."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import chain
from math import inf, isfinite
from threading import Lock
from typing import Any, Literal, Sequence

__all__ = ["PrefillCandidate", "PrefillDispatchPlanV3", "RooflineChunkedPrefillPlannerV3"]

_QOS_RANK = {"interactive": 0, "standard": 1, "background": 2}
_EMA_ALPHA = 0.2


@dataclass(frozen=True)
class PrefillCandidate:
    """Queued prompt with chained full-page hashes and one-based snapshot targets."""

    session_id: str
    tenant_id: str
    total_tokens: int
    prefill_pos: int
    page_hashes: tuple[bytes, ...]
    snapshot_target_pages: frozenset[int] = frozenset()
    qos_tier: Literal["interactive", "standard", "background"] = "standard"
    enqueued_at: float = 0.0


@dataclass(frozen=True)
class PrefillDispatchPlanV3:
    """One dispatch; chunk lengths are valid tokens and the Q bucket is per row."""

    mode: Literal["solo_chunk", "coalesced_batch", "idle_hold"]
    session_ids: tuple[str, ...]
    chunk_tokens_per_session: tuple[int, ...]
    padded_q_bucket: int
    estimated_ms: float
    held_followers: tuple[str, ...]
    landed_on_branch_boundary: bool
    reason: str


@dataclass(frozen=True)
class _Flight:
    leader_id: str
    page: int
    boundary_hash: bytes


def _normalize_buckets(buckets: Sequence[int]) -> tuple[int, ...]:
    result = tuple(sorted(set(buckets)))
    if not result or result[0] <= 0:
        raise ValueError("prefill buckets must be nonempty and positive")
    return result


class RooflineChunkedPrefillPlannerV3:
    """Choose an already-warmed prefill shape for one scheduler iteration.

    Pass the full queue, including held followers, and advance `prefill_pos`
    only after the pages and boundary snapshot are committed. The scheduler owns
    cache lookup and attachment: refresh follower positions from the cache
    before dispatching their slices.
    """

    def __init__(
        self,
        *,
        page_size: int = 1024,
        buckets: Sequence[int] = (16, 64, 256, 512, 1024, 2048),
        coalesced_q_buckets: Sequence[int] = (256, 512),
        coalesced_batch_size: int = 4,
        prefill_tokens_per_ms: float = 8.5,
        dispatch_overhead_ms: float = 1.8,
        itl_slo_ms: float = 250.0,
        min_shared_pages_for_singleflight: int = 2,
    ) -> None:
        if min(page_size, coalesced_batch_size, min_shared_pages_for_singleflight) <= 0:
            raise ValueError("page size, batch size, and shared-page minimum must be positive")
        if not isfinite(prefill_tokens_per_ms) or prefill_tokens_per_ms <= 0:
            raise ValueError("prefill throughput must be positive and finite")
        if not isfinite(dispatch_overhead_ms) or dispatch_overhead_ms < 0:
            raise ValueError("dispatch overhead must be nonnegative and finite")
        if not isfinite(itl_slo_ms) or itl_slo_ms <= 0:
            raise ValueError("ITL SLO must be positive and finite")

        self._page_size = page_size
        self._buckets = _normalize_buckets(buckets)
        self._coalesced_buckets = _normalize_buckets(coalesced_q_buckets)
        self._batch_size = coalesced_batch_size
        self._tokens_per_ms = prefill_tokens_per_ms
        self._overhead_ms = dispatch_overhead_ms
        self._itl_slo_ms = itl_slo_ms
        self._min_shared_pages = min_shared_pages_for_singleflight
        self._lock = Lock()
        self._latency_ms: dict[tuple[int, int], float] = {}
        self._flights: dict[str, _Flight] = {}
        self._committed: dict[str, tuple[int, bytes]] = {}
        self._stats = dict(
            plans_issued=0,
            coalesced_batches=0,
            singleflight_holds=0,
            branch_boundary_landings=0,
            itl_clamped_chunks=0,
        )

    def observe_prefill_latency(self, padded_q_bucket: int, batch_size: int, elapsed_ms: float) -> None:
        """Calibrate one shape separately, using the first observation as the EMA seed."""
        if padded_q_bucket <= 0 or batch_size <= 0 or not isfinite(elapsed_ms) or elapsed_ms <= 0:
            raise ValueError("observe a positive shape and positive finite elapsed time")
        key = (batch_size, padded_q_bucket)
        with self._lock:
            previous = self._latency_ms.get(key, elapsed_ms)
            self._latency_ms[key] = previous + _EMA_ALPHA * (elapsed_ms - previous)

    def _estimate_ms(self, padded_q_bucket: int, batch_size: int) -> float:
        measured = self._latency_ms.get((batch_size, padded_q_bucket))
        if measured is not None:
            return measured
        return self._overhead_ms + padded_q_bucket * batch_size / self._tokens_per_ms

    def estimate_prefill_ms(self, padded_q_bucket: int, batch_size: int = 1) -> float:
        with self._lock:
            return self._estimate_ms(padded_q_bucket, batch_size)

    def _shared_pages(self, leader: PrefillCandidate, follower: PrefillCandidate) -> int:
        if leader.tenant_id != follower.tenant_id:
            return 0
        first_uncomputed = max(leader.prefill_pos, follower.prefill_pos) // self._page_size
        for candidate in (leader, follower):
            committed = self._committed.get(candidate.session_id)
            if committed is not None:
                first_uncomputed = max(first_uncomputed, committed[0])
        required = first_uncomputed + self._min_shared_pages
        limit = min(
            len(leader.page_hashes), len(follower.page_hashes),
            leader.total_tokens // self._page_size, follower.total_tokens // self._page_size,
        )
        if required > limit:
            return 0

        shared = 0
        while shared < limit and leader.page_hashes[shared] == follower.page_hashes[shared]:
            shared += 1
        return shared if shared >= required else 0

    def _still_waiting(self, candidate: PrefillCandidate, page: int, boundary_hash: bytes) -> bool:
        return (
            candidate.prefill_pos < page * self._page_size <= candidate.total_tokens
            and len(candidate.page_hashes) >= page
            and candidate.page_hashes[page - 1] == boundary_hash
        )

    def _find_flights(
        self, candidates: Sequence[PrefillCandidate], pending: list[PrefillCandidate],
    ) -> dict[str, set[int]]:
        by_id = {candidate.session_id: candidate for candidate in candidates}
        self._committed = {
            sid: (page, digest)
            for sid, (page, digest) in self._committed.items()
            if sid in by_id and self._still_waiting(by_id[sid], page, digest)
        }
        flights: dict[str, _Flight] = {}
        targets: dict[str, set[int]] = {}
        for sid, flight in self._flights.items():
            follower, leader = by_id.get(sid), by_id.get(flight.leader_id)
            if (
                follower is None or leader is None
                or leader.tenant_id != follower.tenant_id
                or not self._still_waiting(follower, flight.page, flight.boundary_hash)
                or len(leader.page_hashes) < flight.page
                or leader.page_hashes[flight.page - 1] != flight.boundary_hash
            ):
                continue
            # Keep the election even when only the last page remains. When it
            # commits, remember the boundary until followers attach it so the
            # same cold-looking followers cannot elect a second producer.
            if leader.prefill_pos >= flight.page * self._page_size:
                self._committed[sid] = (flight.page, flight.boundary_hash)
            else:
                flights[sid] = flight
                targets.setdefault(leader.session_id, set()).add(flight.page)

        election_order = sorted(
            pending,
            key=lambda c: (c.session_id not in targets, _QOS_RANK[c.qos_tier], -c.prefill_pos),
        )
        for i, leader in enumerate(election_order):
            if leader.session_id in flights:
                continue
            for j in range(i + 1, len(election_order)):
                follower = election_order[j]
                sid = follower.session_id
                if sid in flights or sid in targets:
                    continue
                page = self._shared_pages(leader, follower)
                if page:
                    flights[sid] = _Flight(leader.session_id, page, leader.page_hashes[page - 1])
                    targets.setdefault(leader.session_id, set()).add(page)
        self._flights = flights
        return targets

    def _slice(
        self, candidate: PrefillCandidate, max_tokens: int, shared_targets: dict[str, set[int]],
    ) -> tuple[int, bool]:
        start = candidate.prefill_pos
        end = min(start + max_tokens, candidate.total_tokens)
        landing = min(
            (
                p * self._page_size
                for p in chain(candidate.snapshot_target_pages, shared_targets.get(candidate.session_id, ()))
                if start < p * self._page_size <= end
            ),
            default=None,
        )
        return (end - start, False) if landing is None else (landing - start, True)

    def _batch(
        self, eligible: list[PrefillCandidate], headroom: float, held: tuple[str, ...],
        shared_targets: dict[str, set[int]],
    ) -> PrefillDispatchPlanV3 | None:
        max_q = self._coalesced_buckets[-1]
        short = [c for c in eligible if c.total_tokens - c.prefill_pos <= max_q][:self._batch_size]
        slices = [self._slice(c, max_q, shared_targets) for c in short]
        for count in range(len(short), 1, -1):
            chunks = tuple(n for n, _ in slices[:count])
            max_chunk = max(chunks)
            for q in self._coalesced_buckets:
                if q >= max_chunk:
                    elapsed = self._estimate_ms(q, count)
                    if elapsed <= headroom:
                        return PrefillDispatchPlanV3(
                            "coalesced_batch", tuple(c.session_id for c in short[:count]),
                            chunks, q, elapsed, held, any(landed for _, landed in slices[:count]),
                            "packed short suffixes",
                        )
        return None

    def _solo(
        self, candidate: PrefillCandidate, headroom: float, held: tuple[str, ...],
        shared_targets: dict[str, set[int]],
    ) -> PrefillDispatchPlanV3:
        buckets = self._buckets
        if headroom < inf:
            # Reserve at least the smallest shape's time for progress.
            budget = max(headroom, self._estimate_ms(buckets[0], 1))
            buckets = tuple(q for q in buckets if self._estimate_ms(q, 1) <= budget)

        ideal, landed = self._slice(candidate, self._buckets[-1], shared_targets)
        chunk = min(ideal, buckets[-1])
        q = buckets[bisect_left(buckets, chunk)]
        clamped = q < self._buckets[bisect_left(self._buckets, ideal)]
        if clamped:
            self._stats["itl_clamped_chunks"] += 1
        return PrefillDispatchPlanV3(
            "solo_chunk", (candidate.session_id,), (chunk,), q, self._estimate_ms(q, 1), held,
            landed and chunk == ideal,
            "decode headroom limited the chunk" if clamped else "highest-priority prefill",
        )

    def plan_next_step(
        self,
        candidates: Sequence[PrefillCandidate],
        *,
        active_decode_sessions: int = 0,
        active_decode_step_ms: float = 14.0,
    ) -> PrefillDispatchPlanV3:
        pending = sorted(
            (c for c in candidates if c.prefill_pos < c.total_tokens),
            key=lambda c: (_QOS_RANK[c.qos_tier], c.enqueued_at),
        )
        headroom = self._itl_slo_ms - active_decode_step_ms if active_decode_sessions > 0 else inf
        with self._lock:
            shared_targets = self._find_flights(candidates, pending)
            held = tuple(c.session_id for c in pending if c.session_id in self._flights)
            eligible = [c for c in pending if c.session_id not in self._flights]
            if not eligible:
                plan = PrefillDispatchPlanV3(
                    "idle_hold", (), (), 0, 0.0, held, False, "no eligible prefill",
                )
            else:
                plan = self._batch(eligible, headroom, held, shared_targets)
                if plan is None:
                    plan = self._solo(eligible[0], headroom, held, shared_targets)

            self._stats["plans_issued"] += 1
            self._stats["coalesced_batches"] += int(plan.mode == "coalesced_batch")
            self._stats["singleflight_holds"] += len(held)
            self._stats["branch_boundary_landings"] += int(plan.landed_on_branch_boundary)
            return plan

    def stats(self) -> dict[str, Any]:
        """Return a snapshot; singleflight holds count followers per plan."""
        with self._lock:
            return dict(self._stats)
