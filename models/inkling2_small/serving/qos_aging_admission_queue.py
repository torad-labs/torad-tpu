# cython: annotation_typing=False
"""Age queued prefills across QoS tiers and share admission within a tier band."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral
from threading import Lock
from typing import Any


_BASE_PRIORITY = {"critical": 100.0, "interactive": 60.0, "standard": 25.0, "background": 5.0}
_PRIORITY_BAND_WIDTH = 5.0
_SHORT_SUFFIX_BONUS = 4.0


@dataclass(frozen=True)
class QueuedAdmissionTicketV3:
    request_id: str
    tenant_id: str
    qos_tier: str
    uncached_tokens: int
    enqueued_at: float
    payload: Any = None


@dataclass(frozen=True)
class PoppedAdmissionDecisionV3:
    ticket: QueuedAdmissionTicketV3
    wait_ms: float
    effective_score: float
    starvation_escalated: bool


@dataclass
class _TenantCredit:
    queued: int = 0
    deficit: int = 0


def _integer(name: str, value: int, minimum: int) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _duration(name: str, value: float, *, positive: bool = False) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {name}") from exc
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"invalid {name}")
    return value


class StarvationFreeQoSAdmissionQueueV3:
    """Schedule an oldest fitting escalated ticket, then deficit RR by score band.

    The token budget is always hard: a large escalated ticket remains pending
    until a call supplies enough budget (or no budget), without blocking other
    runnable work. At that point only older fitting escalated tickets take
    precedence over it.

    Below escalation, wait age grows quadratically. Five-point bands let
    comparable tenants share turns instead of racing on tiny score or size
    differences. Each visit can admit one request and charges its token cost;
    tenants that empty their queue forfeit their remaining credit.
    """

    def __init__(
        self, *, max_queue_depth: int = 256, aging_quantum_s: float = 2.0,
        max_wait_before_escalation_s: float = 15.0, tenant_quantum_tokens: int = 8192,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._depth = _integer("max_queue_depth", max_queue_depth, 1)
        self._aging_quantum = _duration("aging_quantum_s", aging_quantum_s, positive=True)
        self._escalation_wait = _duration("max_wait_before_escalation_s", max_wait_before_escalation_s)
        self._tenant_quantum = _integer("tenant_quantum_tokens", tenant_quantum_tokens, 1)
        self._clock = clock
        self._lock = Lock()
        self._tickets: dict[str, QueuedAdmissionTicketV3] = {}
        self._tenants: OrderedDict[str, _TenantCredit] = OrderedDict()
        self._popped = 0
        self._cancelled = 0
        self._escalations = 0

    def _now(self) -> float:
        now = float(self._clock())
        if not math.isfinite(now):
            raise ValueError("clock must return a finite timestamp")
        return now

    def enqueue(
        self, request_id: str, tenant_id: str, *, qos_tier: str = "interactive",
        uncached_tokens: int = 1024, payload: Any = None,
    ) -> QueuedAdmissionTicketV3:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a nonempty string")
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a nonempty string")
        if not isinstance(qos_tier, str) or qos_tier not in _BASE_PRIORITY:
            raise ValueError("invalid QoS tier")
        tokens = _integer("uncached_tokens", uncached_tokens, 1)
        with self._lock:
            if request_id in self._tickets:
                raise ValueError("request_id is already queued")
            if len(self._tickets) >= self._depth:
                raise BufferError("QoS admission queue is full")
            ticket = QueuedAdmissionTicketV3(request_id, tenant_id, qos_tier, tokens, self._now(), payload)
            self._tickets[request_id] = ticket
            tenant = self._tenants.get(tenant_id)
            if tenant is None:
                self._tenants[tenant_id] = _TenantCredit(queued=1)
            else:
                tenant.queued += 1
            return ticket

    def _remove(self, ticket: QueuedAdmissionTicketV3) -> None:
        del self._tickets[ticket.request_id]
        tenant = self._tenants[ticket.tenant_id]
        tenant.queued -= 1
        if tenant.queued == 0:
            del self._tenants[ticket.tenant_id]

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            ticket = self._tickets.get(request_id)
            if ticket is None:
                return False
            self._remove(ticket)
            self._cancelled += 1
            return True

    def _score(self, ticket: QueuedAdmissionTicketV3, wait: float) -> float:
        age = wait / self._aging_quantum
        suffix_bonus = _SHORT_SUFFIX_BONUS * (self._tenant_quantum / (self._tenant_quantum + ticket.uncached_tokens))
        return _BASE_PRIORITY[ticket.qos_tier] + age * age + suffix_bonus

    def _choose_by_deficit(
        self, eligible: dict[str, PoppedAdmissionDecisionV3],
    ) -> PoppedAdmissionDecisionV3:
        quantum = self._tenant_quantum
        order = [tenant_id for tenant_id in self._tenants if tenant_id in eligible]
        # Skip whole empty rounds arithmetically; a 120K-token request should
        # not require many scheduler polls or a loop proportional to its cost.
        rounds = min(
            max(1, (eligible[tenant_id].ticket.uncached_tokens - self._tenants[tenant_id].deficit + quantum - 1)
                // quantum)
            for tenant_id in order
        )
        if rounds > 1:
            for tenant_id in order:
                self._tenants[tenant_id].deficit += (rounds - 1) * quantum
        for tenant_id in order:
            tenant = self._tenants[tenant_id]
            tenant.deficit += quantum
            self._tenants.move_to_end(tenant_id)
            decision = eligible[tenant_id]
            if decision.ticket.uncached_tokens <= tenant.deficit:
                return decision
        raise AssertionError("deficit round did not fund any eligible ticket")

    def pop_next(self, *, max_uncached_tokens_budget: int | None = None) -> PoppedAdmissionDecisionV3 | None:
        if max_uncached_tokens_budget is not None:
            max_uncached_tokens_budget = _integer("max_uncached_tokens_budget", max_uncached_tokens_budget, 0)
        with self._lock:
            if not self._tickets:
                return None
            now = self._now()
            escalated = None
            best_band = -1
            eligible: dict[str, PoppedAdmissionDecisionV3] = {}
            for ticket in self._tickets.values():
                if max_uncached_tokens_budget is not None and ticket.uncached_tokens > max_uncached_tokens_budget:
                    continue
                wait = max(0.0, now - ticket.enqueued_at)
                if wait >= self._escalation_wait:
                    if escalated is None or ticket.enqueued_at < escalated.ticket.enqueued_at:
                        escalated = PoppedAdmissionDecisionV3(ticket, wait * 1000, self._score(ticket, wait), True)
                elif escalated is None:
                    score = self._score(ticket, wait)
                    band = math.floor(score / _PRIORITY_BAND_WIDTH) if math.isfinite(score) else math.inf
                    if band > best_band:
                        eligible.clear()
                        best_band = band
                    if band == best_band:
                        previous = eligible.get(ticket.tenant_id)
                        if previous is None or score > previous.effective_score:
                            eligible[ticket.tenant_id] = PoppedAdmissionDecisionV3(ticket, wait * 1000, score, False)

            if escalated is not None:
                decision = escalated
                self._escalations += 1
            elif eligible:
                decision = self._choose_by_deficit(eligible)
            else:
                return None

            ticket = decision.ticket
            tenant = self._tenants[ticket.tenant_id]
            # One admission per visit prevents accumulated surplus from
            # letting a tenant with many small requests burst ahead of peers.
            # Escalations can borrow credit, but still pay their token cost.
            tenant.deficit = min(self._tenant_quantum - 1, tenant.deficit - ticket.uncached_tokens)
            self._tenants.move_to_end(ticket.tenant_id)
            self._remove(ticket)
            self._popped += 1
            return decision

    def stats(self) -> dict[str, Any]:
        with self._lock:
            by_tier = dict.fromkeys(_BASE_PRIORITY, 0)
            oldest = None
            for ticket in self._tickets.values():
                by_tier[ticket.qos_tier] += 1
                oldest = ticket.enqueued_at if oldest is None else min(oldest, ticket.enqueued_at)
            wait = 0.0 if oldest is None else max(0.0, self._now() - oldest)
            return {
                "queued_total": len(self._tickets), "queued_by_tier": by_tier,
                "active_tenants": len(self._tenants), "popped_total": self._popped,
                "cancelled_total": self._cancelled, "starvation_escalations": self._escalations,
                "max_current_wait_ms": wait * 1000,
            }
