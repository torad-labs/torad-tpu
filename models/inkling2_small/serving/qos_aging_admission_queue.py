# cython: annotation_typing=False
"""Age queued prefills across QoS tiers and share admission across Autellix session lineages."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Integral
from threading import Lock
import time
from typing import Any

from models.inkling2_small.serving.tenant_qos_shaper import (
    CACHED_PREFILL_WEIGHT,
    DECODE_WEIGHT,
    DEFAULT_MAX_LINEAGE_CACHE_ENTRIES,
    SessionLineageResolverV3,
    UNCACHED_PREFILL_WEIGHT,
    compute_jains_fairness_index,
)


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
    session_lineage_id: str = ""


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
    comparable tenants or Autellix `(verified_tenant_id, session_lineage_id)`
    lineages share turns instead of racing on tiny score or size differences.
    Cumulative lineage service (bounded-LRU, exponentially decayed) demotes
    chatty swarms relative to quiet interactive sessions within the same tenant
    without ever breaking starvation-freedom.
    """

    def __init__(
        self, *, max_queue_depth: int = 256, aging_quantum_s: float = 2.0,
        max_wait_before_escalation_s: float = 15.0, tenant_quantum_tokens: int = 8192,
        clock: Callable[[], float] = time.monotonic,
        max_tracked_lineages: int = DEFAULT_MAX_LINEAGE_CACHE_ENTRIES,
        service_decay_half_life_s: float = 30.0,
        max_service_penalty: float = 15.0,
    ):
        self._depth = _integer("max_queue_depth", max_queue_depth, 1)
        self._aging_quantum = _duration("aging_quantum_s", aging_quantum_s, positive=True)
        self._escalation_wait = _duration("max_wait_before_escalation_s", max_wait_before_escalation_s)
        self._tenant_quantum = _integer("tenant_quantum_tokens", tenant_quantum_tokens, 1)
        self._max_tracked_lineages = _integer("max_tracked_lineages", max_tracked_lineages, 1)
        self._service_half_life = _duration(
            "service_decay_half_life_s", service_decay_half_life_s, positive=True
        )
        self._max_service_penalty = _duration("max_service_penalty", max_service_penalty)
        self._clock = clock
        self._lock = Lock()
        self._lineage_resolver = SessionLineageResolverV3(max_entries=self._max_tracked_lineages)
        self._tickets: dict[str, QueuedAdmissionTicketV3] = {}
        self._tenants: OrderedDict[str, _TenantCredit] = OrderedDict()
        # Bounded-LRU per-lane cumulative service: lane -> (last_ts, recorded_service, admitted_service).
        self._lineage_service: OrderedDict[str, tuple[float, float, float]] = OrderedDict()
        self._popped = 0
        self._cancelled = 0
        self._escalations = 0

    def _now(self) -> float:
        now = float(self._clock())
        if not math.isfinite(now):
            raise ValueError("clock must return a finite timestamp")
        return now

    def _resolve_lane(
        self,
        tenant_id: str,
        *,
        session_lineage_id: str | None = None,
        session_hint: str | None = None,
        prompt_tokens: Sequence[int] | None = None,
        headers: Mapping[str, str] | None = None,
        body: Mapping[str, Any] | None = None,
        system_prefix_tokens: int = 0,
        user_turn_token_id: int | None = None,
        end_message_token_id: int | None = None,
    ) -> tuple[str, str]:
        explicit = (
            session_lineage_id.strip()
            if isinstance(session_lineage_id, str) and session_lineage_id.strip()
            else (session_hint.strip() if isinstance(session_hint, str) and session_hint.strip() else "")
        )
        if explicit or prompt_tokens or headers is not None or body is not None:
            lineage = self._lineage_resolver.derive_key(
                tenant_id,
                session_hint=explicit or None,
                prompt_tokens=prompt_tokens,
                headers=headers,
                body=body,
                system_prefix_tokens=system_prefix_tokens,
                user_turn_token_id=user_turn_token_id,
                end_message_token_id=end_message_token_id,
            )
            return lineage, lineage
        return tenant_id, ""

    def _decayed_lane_service(self, lane_key: str, now: float) -> tuple[float, float]:
        entry = self._lineage_service.get(lane_key)
        if entry is None:
            return 0.0, 0.0
        last_ts, recorded, admitted = entry
        age = max(0.0, now - last_ts)
        if age >= 32.0 * self._service_half_life:
            return 0.0, 0.0
        decay = 2.0 ** (-age / self._service_half_life)
        return recorded * decay, admitted * decay

    def _store_lane_service(self, lane_key: str, now: float, recorded: float, admitted: float) -> None:
        while self._lineage_service:
            oldest = next(iter(self._lineage_service))
            if now - self._lineage_service[oldest][0] < 32.0 * self._service_half_life:
                break
            self._lineage_service.popitem(last=False)
        self._lineage_service[lane_key] = (now, recorded, admitted)
        self._lineage_service.move_to_end(lane_key)
        while len(self._lineage_service) > self._max_tracked_lineages:
            self._lineage_service.popitem(last=False)

    def _service_penalty(self, lane_key: str, now: float) -> float:
        if self._max_service_penalty <= 0.0:
            return 0.0
        recorded, admitted = self._decayed_lane_service(lane_key, now)
        # Preserve classic DRR within a 2-quantum burst when no external service
        # has been reported; demote sustained multi-turn or decode-heavy lineages.
        excess_admitted = max(0.0, admitted - 2.0 * float(self._tenant_quantum))
        effective_service = recorded + excess_admitted
        if effective_service <= 0.0:
            return 0.0
        scale = max(1.0, float(self._tenant_quantum) * 0.25)
        return min(
            self._max_service_penalty,
            _PRIORITY_BAND_WIDTH * math.log2(1.0 + effective_service / scale),
        )

    def record_service(
        self,
        tenant_id: str,
        *,
        tokens: float = 0.0,
        uncached_prefill_tokens: int = 0,
        cached_prefill_tokens: int = 0,
        decode_tokens: int = 0,
        session_lineage_id: str | None = None,
        session_hint: str | None = None,
        prompt_tokens: Sequence[int] | None = None,
        headers: Mapping[str, str] | None = None,
        body: Mapping[str, Any] | None = None,
        system_prefix_tokens: int = 0,
    ) -> float:
        """Record cumulative Autellix service for `(verified_tenant_id, session_lineage_id)`."""
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a nonempty string")
        extra = float(tokens) if math.isfinite(float(tokens)) and float(tokens) > 0.0 else 0.0
        cost = (
            extra
            + max(0, int(uncached_prefill_tokens)) * UNCACHED_PREFILL_WEIGHT
            + max(0, int(cached_prefill_tokens)) * CACHED_PREFILL_WEIGHT
            + max(0, int(decode_tokens)) * DECODE_WEIGHT
        )
        lane_key, _ = self._resolve_lane(
            tenant_id,
            session_lineage_id=session_lineage_id,
            session_hint=session_hint,
            prompt_tokens=prompt_tokens,
            headers=headers,
            body=body,
            system_prefix_tokens=system_prefix_tokens,
        )
        with self._lock:
            now = self._now()
            recorded, admitted = self._decayed_lane_service(lane_key, now)
            if cost > 0.0:
                recorded += cost
                self._store_lane_service(lane_key, now, recorded, admitted)
            return recorded + admitted

    def lineage_service(
        self,
        tenant_id: str,
        *,
        session_lineage_id: str | None = None,
        session_hint: str | None = None,
    ) -> float:
        """Return current decayed cumulative service for a tenant or session lineage."""
        lane_key, _ = self._resolve_lane(
            tenant_id, session_lineage_id=session_lineage_id, session_hint=session_hint
        )
        with self._lock:
            now = self._now()
            recorded, admitted = self._decayed_lane_service(lane_key, now)
            return recorded + admitted

    def enqueue(
        self, request_id: str, tenant_id: str, *, qos_tier: str = "interactive",
        uncached_tokens: int = 1024, payload: Any = None,
        session_lineage_id: str | None = None,
        session_hint: str | None = None,
        prompt_tokens: Sequence[int] | None = None,
        headers: Mapping[str, str] | None = None,
        body: Mapping[str, Any] | None = None,
        system_prefix_tokens: int = 0,
        user_turn_token_id: int | None = None,
        end_message_token_id: int | None = None,
    ) -> QueuedAdmissionTicketV3:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a nonempty string")
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a nonempty string")
        if not isinstance(qos_tier, str) or qos_tier not in _BASE_PRIORITY:
            raise ValueError("invalid QoS tier")
        tokens = _integer("uncached_tokens", uncached_tokens, 1)
        lane_key, ticket_lineage = self._resolve_lane(
            tenant_id,
            session_lineage_id=session_lineage_id,
            session_hint=session_hint,
            prompt_tokens=prompt_tokens,
            headers=headers,
            body=body,
            system_prefix_tokens=system_prefix_tokens,
            user_turn_token_id=user_turn_token_id,
            end_message_token_id=end_message_token_id,
        )
        with self._lock:
            if request_id in self._tickets:
                raise ValueError("request_id is already queued")
            if len(self._tickets) >= self._depth:
                raise BufferError("QoS admission queue is full")
            ticket = QueuedAdmissionTicketV3(
                request_id, tenant_id, qos_tier, tokens, self._now(), payload, ticket_lineage
            )
            self._tickets[request_id] = ticket
            lane = self._tenants.get(lane_key)
            if lane is None:
                self._tenants[lane_key] = _TenantCredit(queued=1)
            else:
                lane.queued += 1
            return ticket

    def _remove(self, ticket: QueuedAdmissionTicketV3) -> None:
        del self._tickets[ticket.request_id]
        lane_key = ticket.session_lineage_id or ticket.tenant_id
        lane = self._tenants[lane_key]
        lane.queued -= 1
        if lane.queued == 0:
            del self._tenants[lane_key]

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            ticket = self._tickets.get(request_id)
            if ticket is None:
                return False
            self._remove(ticket)
            self._cancelled += 1
            return True

    def _score(self, ticket: QueuedAdmissionTicketV3, wait: float, lane_key: str, now: float) -> float:
        age = wait / self._aging_quantum
        suffix_bonus = _SHORT_SUFFIX_BONUS * (self._tenant_quantum / (self._tenant_quantum + ticket.uncached_tokens))
        return _BASE_PRIORITY[ticket.qos_tier] + age * age + suffix_bonus - self._service_penalty(lane_key, now)

    def _choose_by_deficit(
        self, eligible: dict[str, PoppedAdmissionDecisionV3],
    ) -> PoppedAdmissionDecisionV3:
        quantum = self._tenant_quantum
        order = [lane_key for lane_key in self._tenants if lane_key in eligible]
        # Skip whole empty rounds arithmetically; a 120K-token request should
        # not require many scheduler polls or a loop proportional to its cost.
        rounds = min(
            max(1, (eligible[lane_key].ticket.uncached_tokens - self._tenants[lane_key].deficit + quantum - 1)
                // quantum)
            for lane_key in order
        )
        if rounds > 1:
            for lane_key in order:
                self._tenants[lane_key].deficit += (rounds - 1) * quantum
        for lane_key in order:
            lane = self._tenants[lane_key]
            lane.deficit += quantum
            self._tenants.move_to_end(lane_key)
            decision = eligible[lane_key]
            if decision.ticket.uncached_tokens <= lane.deficit:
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
            best_band = -math.inf
            eligible: dict[str, PoppedAdmissionDecisionV3] = {}
            for ticket in self._tickets.values():
                if max_uncached_tokens_budget is not None and ticket.uncached_tokens > max_uncached_tokens_budget:
                    continue
                lane_key = ticket.session_lineage_id or ticket.tenant_id
                wait = max(0.0, now - ticket.enqueued_at)
                if wait >= self._escalation_wait:
                    if escalated is None or ticket.enqueued_at < escalated.ticket.enqueued_at:
                        escalated = PoppedAdmissionDecisionV3(
                            ticket, wait * 1000, self._score(ticket, wait, lane_key, now), True
                        )
                elif escalated is None:
                    score = self._score(ticket, wait, lane_key, now)
                    band = math.floor(score / _PRIORITY_BAND_WIDTH) if math.isfinite(score) else math.inf
                    if band > best_band:
                        eligible.clear()
                        best_band = band
                    if band == best_band:
                        previous = eligible.get(lane_key)
                        if previous is None or score > previous.effective_score:
                            eligible[lane_key] = PoppedAdmissionDecisionV3(ticket, wait * 1000, score, False)

            if escalated is not None:
                decision = escalated
                self._escalations += 1
            elif eligible:
                decision = self._choose_by_deficit(eligible)
            else:
                return None

            ticket = decision.ticket
            lane_key = ticket.session_lineage_id or ticket.tenant_id
            lane = self._tenants[lane_key]
            # One admission per visit prevents accumulated surplus from
            # letting a lane with many small requests burst ahead of peers.
            # Escalations can borrow credit, but still pay their token cost.
            lane.deficit = min(self._tenant_quantum - 1, lane.deficit - ticket.uncached_tokens)
            self._tenants.move_to_end(lane_key)
            recorded, admitted = self._decayed_lane_service(lane_key, now)
            self._store_lane_service(lane_key, now, recorded, admitted + float(ticket.uncached_tokens))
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

    def lineage_stats(self) -> dict[str, Any]:
        """Return Autellix per-lineage fairness and bounded-LRU service telemetry."""
        with self._lock:
            now = self._now()
            unique_tenants = {ticket.tenant_id for ticket in self._tickets.values()}
            per_lineage: dict[str, float] = {}
            for lane_key in self._lineage_service:
                recorded, admitted = self._decayed_lane_service(lane_key, now)
                total = recorded + admitted
                if total > 0.0:
                    per_lineage[lane_key] = total
            return {
                "active_tenants": len(unique_tenants),
                "active_lineages": len(self._tenants),
                "tracked_lineages": len(self._lineage_service),
                "jains_fairness_index": compute_jains_fairness_index(list(per_lineage.values())),
                "per_lineage_service": per_lineage,
            }
