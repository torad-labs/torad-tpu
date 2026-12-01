"""Plan v5p-8 Spot fleet changes and KV handoffs without cloud API calls."""

from __future__ import annotations

from dataclasses import dataclass
import math
from threading import Lock
import time
from typing import Any, Callable, Literal, Sequence


_SPOT_SLOTS = 32


@dataclass(frozen=True)
class ReplicaPoolEntry:
    replica_id: str
    is_spot: bool
    healthy: bool
    draining: bool
    active_decode_sessions: int
    pending_requests: int
    uncached_prefill_backlog_tokens: int
    p95_itl_ms: float
    unique_parked_turns: int
    unique_kv_pages: int
    idle_seconds: float
    max_slots: int = _SPOT_SLOTS


@dataclass(frozen=True)
class ScaleDrainAction:
    victim_replica_id: str
    target_replica_id: str
    estimated_pages_to_ship: int
    reason: str


@dataclass(frozen=True)
class AutoscalerDecisionV3:
    action: Literal["hold", "scale_up", "scale_down", "emergency_spot_replace"]
    desired_total_replicas: int
    spot_replicas_to_add: int
    replicas_to_cordone: tuple[str, ...]
    drain_plan: tuple[ScaleDrainAction, ...]
    reason: str
    estimated_prefill_clear_s: float
    fleet_slot_utilization: float


def _slot_demand(replica: ReplicaPoolEntry) -> int:
    return replica.active_decode_sessions + replica.pending_requests


def _load(work: int, capacity: float) -> float:
    return work / capacity if capacity else (math.inf if work else 0.0)


def _handoffs(
    victims: Sequence[ReplicaPoolEntry],
    receivers: Sequence[ReplicaPoolEntry],
    reason: str,
) -> tuple[ScaleDrainAction, ...]:
    if not receivers:
        return ()
    receiver = min(
        receivers,
        key=lambda r: (_load(_slot_demand(r), r.max_slots), r.replica_id),
    )
    return tuple(
        ScaleDrainAction(victim.replica_id, receiver.replica_id, victim.unique_kv_pages, reason)
        for victim in victims
    )


class SpotFleetAutoscalerV3:
    """Use the supplied fleet snapshot, counting load separately from usable capacity.

    Pending requests need eventual decode slots. Load on unavailable replicas
    still needs service, but only healthy, non-draining replicas contribute
    capacity. Decision metrics describe this snapshot, not projected capacity.
    A new Spot replica contributes 32 slots; anchor capacity is managed by the caller.
    """

    def __init__(
        self,
        *,
        min_replicas: int = 1,
        max_replicas: int = 8,
        min_anchor_on_demand: int = 1,
        prefill_tokens_per_sec_per_replica: float = 8500.0,
        target_prefill_queue_s: float = 2.0,
        scale_up_slot_utilization: float = 0.78,
        scale_down_slot_utilization: float = 0.28,
        itl_slo_ms: float = 250.0,
        scale_up_cooldown_s: float = 45.0,
        scale_down_cooldown_s: float = 300.0,
        min_idle_before_scale_down_s: float = 180.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not 0 <= min_replicas <= max_replicas or not 0 <= min_anchor_on_demand <= max_replicas:
            raise ValueError("replica floors must be between zero and max_replicas")
        if not (
            prefill_tokens_per_sec_per_replica > 0
            and target_prefill_queue_s > 0
            and scale_up_slot_utilization > 0
        ):
            raise ValueError("prefill rate, queue target, and scale-up utilization must be positive")
        self._min_replicas = min_replicas
        self._max_replicas = max_replicas
        self._min_anchor_on_demand = min_anchor_on_demand
        self._prefill_rate = prefill_tokens_per_sec_per_replica
        self._queue_target = target_prefill_queue_s
        self._up_utilization = scale_up_slot_utilization
        self._down_utilization = scale_down_slot_utilization
        self._itl_slo = itl_slo_ms
        self._up_cooldown = scale_up_cooldown_s
        self._down_cooldown = scale_down_cooldown_s
        self._min_idle = min_idle_before_scale_down_s
        self._clock = clock
        self._lock = Lock()
        self._last_scale_up_at: float | None = None
        self._last_scale_down_at: float | None = None
        self._acknowledged = {"scale_up": 0, "scale_down": 0, "emergency_spot_replace": 0}

    def recommend(self, fleet: Sequence[ReplicaPoolEntry]) -> AutoscalerDecisionV3:
        """Recommend a change; cooldowns advance only after acknowledgement."""
        ready = [r for r in fleet if r.healthy and not r.draining]
        draining = sorted((r for r in fleet if r.draining), key=lambda r: r.replica_id)
        slots = sum(r.max_slots for r in ready)
        demand = sum(_slot_demand(r) for r in fleet)
        backlog = sum(r.uncached_prefill_backlog_tokens for r in fleet)
        clear_s = _load(backlog, len(ready) * self._prefill_rate)
        utilization = _load(demand, slots)
        itl = max((r.p95_itl_ms for r in fleet), default=0.0)

        if draining and (demand > slots or len(ready) < self._min_replicas):
            # Reuse the outgoing replicas' positions under the steady-state limit.
            remaining = len(fleet) - len(draining)
            needed = max(
                math.ceil((demand - slots) / _SPOT_SLOTS),
                self._min_replicas - len(ready),
            )
            add = min(needed, max(0, self._max_replicas - remaining))
            reason = "draining replicas leave insufficient serving capacity"
            return AutoscalerDecisionV3(
                "emergency_spot_replace", remaining + add, add,
                tuple(r.replica_id for r in draining), _handoffs(draining, ready, reason),
                reason, clear_s, utilization,
            )

        with self._lock:
            now = self._clock()
            last_up, last_down = self._last_scale_up_at, self._last_scale_down_at

        pressure = []
        if utilization >= self._up_utilization:
            pressure.append("slot utilization")
        if clear_s > self._queue_target:
            pressure.append("prefill backlog")
        if itl > 0.90 * self._itl_slo:
            pressure.append("inter-token latency")

        reason = "no scaling condition met"
        if pressure:
            if len(fleet) >= self._max_replicas:
                reason = "fleet is at its replica limit"
            elif last_up is not None and now - last_up < self._up_cooldown:
                reason = "scale-up cooldown"
            else:
                slot_add = max(0, math.ceil((demand / self._up_utilization - slots) / _SPOT_SLOTS))
                # Exactly reaching the scale-up threshold is not enough.
                if _load(demand, slots + slot_add * _SPOT_SLOTS) >= self._up_utilization:
                    slot_add += 1
                prefill_add = math.ceil(backlog / (self._prefill_rate * self._queue_target)) - len(ready)
                add = min(max(1, slot_add, prefill_add), self._max_replicas - len(fleet))
                return AutoscalerDecisionV3(
                    "scale_up", len(fleet) + add, add, (), (),
                    ", ".join(pressure), clear_s, utilization,
                )
        elif (
            len(ready) > self._min_replicas
            and sum(not r.is_spot for r in ready) >= self._min_anchor_on_demand
            and utilization <= self._down_utilization
            and itl <= 0.70 * self._itl_slo
            and _load(backlog, (len(ready) - 1) * self._prefill_rate) <= self._queue_target
        ):
            if last_down is not None and now - last_down < self._down_cooldown:
                reason = "scale-down cooldown"
            else:
                victim = min(
                    (
                        r for r in ready
                        if r.is_spot and _slot_demand(r) == 0 and r.idle_seconds >= self._min_idle
                        and _load(demand, slots - r.max_slots) < self._up_utilization
                        and (not r.unique_parked_turns or len(ready) > 1)
                    ),
                    key=lambda r: (r.unique_parked_turns, r.unique_kv_pages, -r.idle_seconds, r.replica_id),
                    default=None,
                )
                if victim is not None:
                    reason = "low fleet load; retire the idle Spot replica with the least unique KV state"
                    plan = ()
                    if victim.unique_parked_turns:
                        plan = _handoffs([victim], [r for r in ready if r != victim], reason)
                    return AutoscalerDecisionV3(
                        "scale_down", len(fleet) - 1, 0, (victim.replica_id,), plan,
                        reason, clear_s, utilization,
                    )
                reason = "no idle Spot replica can be retired without losing serving headroom or handoff capacity"
        return AutoscalerDecisionV3("hold", len(fleet), 0, (), (), reason, clear_s, utilization)

    def acknowledge_scale_action(self, decision: AutoscalerDecisionV3) -> None:
        """Record a plan accepted by the caller, not a recommendation it ignored."""
        if decision.action == "hold":
            return
        with self._lock:
            now = self._clock()
            if decision.action == "scale_down":
                self._last_scale_down_at = now
            else:
                self._last_scale_up_at = now
            self._acknowledged[decision.action] += 1

    def stats(self) -> dict[str, Any]:
        """Return a detached snapshot of acknowledged actions and cooldown timestamps."""
        with self._lock:
            return {
                "last_scale_up_at": self._last_scale_up_at,
                "last_scale_down_at": self._last_scale_down_at,
                **{f"{action}_count": count for action, count in self._acknowledged.items()},
            }
