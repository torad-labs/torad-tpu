"""Replica circuit state and a shared pre-first-byte hedge budget.

Use one instance at the fleet's routing boundary and call `plan_hedge` once
per dispatched primary, even if it is ineligible to hedge. The router owns
the timer, first-byte race, and request dispatch. It must report the admitted
probe's outcome (including timeout) and not feed stale pre-ejection outcomes
into a half-open circuit: outcome reports are keyed only by replica ID.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import isfinite, lcm
from threading import Lock
import time
from typing import Any, Callable, Literal


CircuitState = Literal["closed", "open", "half_open"]


@dataclass(frozen=True)
class ReplicaCircuitSnapshot:
    replica_id: str
    state: CircuitState
    consecutive_failures: int
    open_until: float
    half_open_in_flight: bool
    p95_ttft_ms: float
    total_requests: int
    total_failures: int
    ejections: int


@dataclass(frozen=True)
class HedgeDecision:
    should_hedge: bool
    hedge_delay_ms: float
    reason: str
    budget_tokens_remaining: float


class HedgeBudgetTokenBucketV3:
    """Start with a burst, then earn credits only from primary traffic.

    A zero fraction disables hedging, including the initial burst. Over any
    interval, at most the starting credits plus its primary credits can be
    spent. All arithmetic on credits is exact at the configured decimal rates.
    """

    def __init__(self, *, max_hedge_fraction: float = 0.05, burst_capacity: float = 4.0):
        if not 0 <= max_hedge_fraction <= 1:
            raise ValueError("max_hedge_fraction must be in [0, 1]")
        if not isfinite(burst_capacity) or burst_capacity < 0:
            raise ValueError("burst_capacity must be finite and nonnegative")
        rate = Fraction(str(max_hedge_fraction))
        capacity = Fraction(str(burst_capacity))
        self._units_per_token = lcm(rate.denominator, capacity.denominator)
        self._refill_units = rate.numerator * (self._units_per_token // rate.denominator)
        self._capacity_units = capacity.numerator * (self._units_per_token // capacity.denominator)
        self._units = self._capacity_units if self._refill_units else 0
        self._lock = Lock()

    @property
    def tokens_remaining(self) -> float:
        with self._lock:
            return self._units / self._units_per_token

    def on_primary_request(self) -> None:
        with self._lock:
            self._units = min(self._capacity_units, self._units + self._refill_units)

    def try_consume_hedge(self) -> bool:
        with self._lock:
            if self._units < self._units_per_token:
                return False
            self._units -= self._units_per_token
            return True


@dataclass
class _ReplicaCircuit:
    ttft_samples: deque[float]
    state: CircuitState = "closed"
    consecutive_failures: int = 0
    open_until: float = 0.0
    cooldown_s: float = 0.0
    p95_ttft_ms: float = 0.0
    total_requests: int = 0
    total_failures: int = 0
    ejections: int = 0

    def snapshot(self, replica_id: str) -> ReplicaCircuitSnapshot:
        return ReplicaCircuitSnapshot(
            replica_id=replica_id,
            state=self.state,
            consecutive_failures=self.consecutive_failures,
            open_until=self.open_until,
            half_open_in_flight=self.state == "half_open",
            p95_ttft_ms=self.p95_ttft_ms,
            total_requests=self.total_requests,
            total_failures=self.total_failures,
            ejections=self.ejections,
        )


class TailLatencyHedgerAndBreakerV3:
    """Admit one recovery probe per ejected replica and cap hedges fleet-wide."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        open_cooldown_s: float = 15.0,
        max_open_cooldown_s: float = 120.0,
        min_hedge_delay_ms: float = 250.0,
        max_hedge_delay_ms: float = 5000.0,
        hedge_p95_multiplier: float = 1.75,
        max_hedge_fraction: float = 0.05,
        burst_capacity: float = 4.0,
        ttft_window_size: int = 64,
        clock: Callable[[], float] = time.monotonic,
    ):
        if failure_threshold < 1 or ttft_window_size < 1:
            raise ValueError("failure_threshold and ttft_window_size must be positive")
        if not 0 <= open_cooldown_s <= max_open_cooldown_s or not isfinite(max_open_cooldown_s):
            raise ValueError("cooldowns must be finite, nonnegative, and ordered")
        if not 0 <= min_hedge_delay_ms <= max_hedge_delay_ms or not isfinite(max_hedge_delay_ms):
            raise ValueError("hedge delays must be finite, nonnegative, and ordered")
        if not isfinite(hedge_p95_multiplier) or hedge_p95_multiplier <= 0:
            raise ValueError("hedge_p95_multiplier must be finite and positive")
        self._failure_threshold = failure_threshold
        self._open_cooldown_s = open_cooldown_s
        self._max_open_cooldown_s = max_open_cooldown_s
        self._min_hedge_delay_ms = min_hedge_delay_ms
        self._max_hedge_delay_ms = max_hedge_delay_ms
        self._hedge_p95_multiplier = hedge_p95_multiplier
        self._ttft_window_size = ttft_window_size
        self._clock = clock
        self._budget = HedgeBudgetTokenBucketV3(
            max_hedge_fraction=max_hedge_fraction, burst_capacity=burst_capacity
        )
        self._replicas: dict[str, _ReplicaCircuit] = {}
        self._primary_requests = 0
        self._hedges_fired = 0
        self._lock = Lock()

    def _can_admit(self, replica: _ReplicaCircuit | None) -> bool:
        return (
            replica is None
            or replica.state == "closed"
            or (replica.state == "open" and self._clock() >= replica.open_until)
        )

    @staticmethod
    def _claim_probe(replica: _ReplicaCircuit | None) -> None:
        if replica is not None and replica.state == "open":
            replica.state = "half_open"

    def is_replica_available(self, replica_id: str) -> bool:
        """Admit a request, claiming the probe slot if the cooldown expired."""
        with self._lock:
            replica = self._replicas.get(replica_id)
            if not self._can_admit(replica):
                return False
            self._claim_probe(replica)
            return True

    def record_outcome(
        self,
        replica_id: str,
        *,
        ok: bool,
        status_code: int = 200,
        ttft_ms: float | None = None,
        timed_out: bool = False,
    ) -> ReplicaCircuitSnapshot:
        failed = not ok or timed_out or status_code >= 500
        with self._lock:
            replica = self._replicas.get(replica_id)
            if replica is None:
                replica = _ReplicaCircuit(deque(maxlen=self._ttft_window_size))
                self._replicas[replica_id] = replica
            replica.total_requests += 1
            if failed:
                replica.total_failures += 1
            elif ttft_ms is not None and isfinite(ttft_ms) and ttft_ms >= 0:
                replica.ttft_samples.append(ttft_ms)
                samples = sorted(replica.ttft_samples)
                # Nearest-rank p95.
                replica.p95_ttft_ms = samples[(95 * len(samples) - 1) // 100]

            # Late completions received during cooldown count in the totals,
            # but only the admitted probe can change an ejected circuit.
            if replica.state != "open":
                if failed:
                    replica.consecutive_failures += 1
                    if replica.state == "half_open" or replica.consecutive_failures >= self._failure_threshold:
                        cooldown = self._open_cooldown_s
                        if replica.state == "half_open":
                            cooldown = min(self._max_open_cooldown_s, 2 * replica.cooldown_s)
                        replica.cooldown_s = cooldown
                        replica.open_until = self._clock() + cooldown
                        replica.ejections += 1
                        replica.state = "open"
                else:
                    replica.consecutive_failures = 0
                    if replica.state == "half_open":
                        replica.state = "closed"
                        replica.open_until = 0.0
                        replica.cooldown_s = 0.0
            return replica.snapshot(replica_id)

    def plan_hedge(
        self,
        primary_replica_id: str,
        backup_replica_id: str | None,
        *,
        is_idempotent_inference: bool = True,
        first_byte_received: bool = False,
    ) -> HedgeDecision:
        """Plan without spending a token or reserving a recovery probe."""
        with self._lock:
            self._primary_requests += 1
            self._budget.on_primary_request()
            tokens = self._budget.tokens_remaining
            if first_byte_received:
                reason = "first_byte_received"
            elif not is_idempotent_inference:
                reason = "not_idempotent"
            elif backup_replica_id is None:
                reason = "no_backup"
            elif backup_replica_id == primary_replica_id:
                reason = "same_replica"
            elif not self._can_admit(self._replicas.get(backup_replica_id)):
                reason = "backup_unavailable"
            elif tokens < 1:
                reason = "budget_exhausted"
            else:
                replica = self._replicas.get(primary_replica_id)
                p95 = (
                    replica.p95_ttft_ms
                    if replica is not None and len(replica.ttft_samples) >= 5
                    else 2 * self._min_hedge_delay_ms
                )
                delay = min(
                    self._max_hedge_delay_ms,
                    max(self._min_hedge_delay_ms, self._hedge_p95_multiplier * p95),
                )
                return HedgeDecision(True, delay, "scheduled", tokens)
            return HedgeDecision(False, 0.0, reason, tokens)

    def try_fire_scheduled_hedge(
        self, backup_replica_id: str, *, first_byte_received: bool = False
    ) -> bool:
        """Recheck eligibility and acquire the budget and probe slot together."""
        if first_byte_received:
            return False
        with self._lock:
            replica = self._replicas.get(backup_replica_id)
            if not self._can_admit(replica) or not self._budget.try_consume_hedge():
                return False
            self._claim_probe(replica)
            self._hedges_fired += 1
            return True

    def stats(self) -> dict[str, Any]:
        """Return detached counters and circuit state for observability."""
        with self._lock:
            return {
                "primary_requests": self._primary_requests,
                "hedges_fired": self._hedges_fired,
                "budget_tokens_remaining": self._budget.tokens_remaining,
                "replicas": {
                    replica_id: asdict(replica.snapshot(replica_id))
                    for replica_id, replica in self._replicas.items()
                },
            }
