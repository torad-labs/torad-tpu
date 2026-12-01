# cython: annotation_typing=False
"""Estimate whether a bounded-load route should reuse local or peer KV pages."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral
from threading import Lock
from typing import Any

from .multi_replica_kv_directory import FleetKVPageDirectoryV3
from .prefix_fleet_router import BoundedLoadConsistentHashRingV3, RouteDecision


_SPILLOVER_REASONS = {"bounded_load_spillover", "spot_failover"}
_STRATEGIES = (
    "primary_warm", "primary_cold", "redirected_to_warm_peer",
    "cold_target_with_donor_handoff", "spillover_cold",
)


@dataclass(frozen=True)
class KVAwareRoutePlanV3:
    target_replica: str
    base_route_reason: str
    strategy: str
    donor_replica: str | None
    matched_contiguous_pages: int
    estimated_ttft_ms: float
    estimated_ttft_saved_ms: float
    handoff_headers: dict[str, str]


def _integer(name: str, value: int, minimum: int) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _cost(name: str, value: float, *, positive: bool = False) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {name}") from exc
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"invalid {name}")
    return value


class KVAwareSpilloverCoordinatorV3:
    """Plan from a ring snapshot, then score Bloom matches outside its lock.

    The ring still owns base routing and affinity. A plan is not a slot
    reservation or proof of KV residency; the caller dispatches the request
    and negotiates any suggested peer handoff. Do not call while holding the
    ring lock.
    """

    def __init__(
        self, ring: BoundedLoadConsistentHashRingV3, kv_directory: FleetKVPageDirectoryV3,
        *, page_size: int = 1024, prefill_toks_per_ms: float = 38.0,
        handoff_ms_per_page: float = 1.8, handoff_fixed_overhead_ms: float = 12.0,
        queue_penalty_ms_per_inflight: float = 18.0, min_handoff_savings_ms: float = 80.0,
    ):
        self._ring = ring
        self._directory = kv_directory
        self._page_size = _integer("page_size", page_size, 1)
        self._prefill_rate = _cost("prefill_toks_per_ms", prefill_toks_per_ms, positive=True)
        self._handoff_per_page = _cost("handoff_ms_per_page", handoff_ms_per_page)
        self._handoff_overhead = _cost("handoff_fixed_overhead_ms", handoff_fixed_overhead_ms)
        self._queue_penalty = _cost("queue_penalty_ms_per_inflight", queue_penalty_ms_per_inflight)
        self._min_savings = _cost("min_handoff_savings_ms", min_handoff_savings_ms)
        self._lock = Lock()
        self._counts = dict.fromkeys(_STRATEGIES, 0)
        self._saved_ms = 0.0

    def _ring_view(
        self, key_kind: str, prefix_key: str, prompt_tokens: int, excluded: set[str], *, include_peers: bool,
    ) -> tuple[RouteDecision, float, dict[str, float], set[str]]:
        ring = self._ring
        with ring._lock:
            base = ring.peek_route(
                key_kind, prefix_key, prompt_tokens_estimate=prompt_tokens, exclude_replicas=excluded,
            )
            base_snapshot = ring._replicas[base.replica_id]

            def queue_cost(snap):
                return self._queue_penalty * max(0, snap.inflight_requests + ring._delta_of(snap))

            base_queue = queue_cost(base_snapshot)
            if not include_peers:
                return base, base_queue, {}, set()
            candidates, cap = ring._candidates(prompt_tokens, excluded)
            redirect_queues = {
                snap.replica_id: queue_cost(snap) for snap in candidates if ring._load_of(snap) < cap
            }
            donors = {
                rid for rid, snap in ring._replicas.items()
                if rid not in excluded and snap.healthy and snap.scheduler_alive and not snap.preempted
            }
            return base, base_queue, redirect_queues, donors

    def _finish(
        self, base: RouteDecision, target: str, strategy: str, matched: int,
        ttft_ms: float, cold_ttft_ms: float, donor: str | None = None,
    ) -> KVAwareRoutePlanV3:
        saved = max(0.0, cold_ttft_ms - ttft_ms)
        headers = {} if donor is None else {
            "X-Torad-KV-Donor-Replica": donor,
            "X-Torad-KV-Donor-Pages": str(matched),
        }
        with self._lock:
            self._counts[strategy] += 1
            self._saved_ms += saved
        return KVAwareRoutePlanV3(target, base.reason, strategy, donor, matched, ttft_ms, saved, headers)

    def plan_route(
        self, prefix_key: str, *, ordered_page_hashes: Sequence[bytes | str] = (),
        estimated_prompt_tokens: int = 0, exclude_replicas: Iterable[str] = (),
        key_kind: str | None = None,
    ) -> KVAwareRoutePlanV3:
        """Prefer local reuse unless redirect or handoff justifies its cost."""
        page_count = len(ordered_page_hashes)
        # Full pages prove a minimum context size, even if the text estimate
        # was absent or too low.
        prompt_tokens = max(
            _integer("estimated_prompt_tokens", estimated_prompt_tokens, 0), page_count * self._page_size,
        )
        base, base_queue, redirect_queues, healthy_donors = self._ring_view(
            key_kind or ("prefix" if prefix_key else "stateless"), prefix_key, prompt_tokens,
            set(exclude_replicas), include_peers=page_count > 0,
        )
        target = base.replica_id
        cold_ttft = prompt_tokens / self._prefill_rate + base_queue
        cold_strategy = "spillover_cold" if base.reason in _SPILLOVER_REASONS else "primary_cold"
        if not page_count:
            return self._finish(base, target, cold_strategy, 0, cold_ttft, cold_ttft)

        matches = self._directory.rank_donor_replicas(ordered_page_hashes, healthy_replicas=healthy_donors)

        def remaining_prefill(matched: int) -> float:
            return (prompt_tokens - matched * self._page_size) / self._prefill_rate

        primary_depth = next((match.matched_contiguous_pages for match in matches if match.replica_id == target), 0)
        primary_ttft = remaining_prefill(primary_depth) + base_queue

        def is_worthwhile(ttft: float) -> bool:
            saved = primary_ttft - ttft
            return saved > 0 and saved >= self._min_savings

        redirect = min(
            (
                (remaining_prefill(match.matched_contiguous_pages) + redirect_queues[match.replica_id], match)
                for match in matches if match.replica_id != target and match.replica_id in redirect_queues
            ),
            key=lambda choice: choice[0], default=None,
        )
        if redirect is not None and is_worthwhile(redirect[0]):
            ttft, match = redirect
            return self._finish(
                base, match.replica_id, "redirected_to_warm_peer", match.matched_contiguous_pages, ttft, cold_ttft,
            )

        donor = next((match for match in matches if match.replica_id != target), None)
        if donor is not None:
            # Savings are linear in depth. If the per-page transfer cost is
            # at least the per-page prefill cost, no donor can save time.
            depth = donor.matched_contiguous_pages
            handoff_ttft = (
                remaining_prefill(depth) + base_queue + self._handoff_overhead + depth * self._handoff_per_page
            )
            if is_worthwhile(handoff_ttft):
                return self._finish(
                    base, target, "cold_target_with_donor_handoff", depth, handoff_ttft, cold_ttft, donor.replica_id,
                )

        strategy = "primary_warm" if primary_depth else cold_strategy
        return self._finish(base, target, strategy, primary_depth, primary_ttft, cold_ttft)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "plans_total": sum(self._counts.values()),
                "plans_by_strategy": self._counts.copy(),
                "estimated_ttft_saved_ms": self._saved_ms,
            }
