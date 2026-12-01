# cython: annotation_typing=False
"""Priority dispatch and tenant admission for a shared TPU slice.

The scheduler supplies allocator snapshots and reports actual token usage. Pop
claims a slot and the estimated prompt pages until the allocator confirms start;
decode growth and cache misses still require the allocator's own page checks.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal, Optional


QoSTier = Literal["interactive", "standard", "background"]
DEFAULT_TIER_WEIGHTS: Mapping[QoSTier, float] = {
    "interactive": 4.0,
    "standard": 2.0,
    "background": 1.0,
}
_DEFAULT_ACTIVE_PER_TIER = {"interactive": 32, "standard": 20, "background": 10}
_TIER_PRIORITY = {"interactive": 1, "standard": 2, "background": 3}
_PRIORITY_ALIASES: dict[str, QoSTier] = {
    "interactive": "interactive",
    "high": "interactive",
    "lead": "interactive",
    "foreground": "interactive",
    "background": "background",
    "batch": "background",
    "low": "background",
    "subagent_bulk": "background",
}

UNCACHED_PREFILL_WEIGHT = 1.0
CACHED_PREFILL_WEIGHT = 0.05
DECODE_WEIGHT = 4.0


def _folded_keys(values: Any) -> dict[str, Any]:
    if not isinstance(values, Mapping):
        return {}
    return {key.casefold(): value for key, value in values.items() if isinstance(key, str)}


def _first_text(*values: Any) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def classify_qos_tier(
    headers: Optional[Mapping[str, str]] = None,
    body: Optional[Mapping[str, Any]] = None,
) -> tuple[str, QoSTier]:
    """Read QoS hints, preferring headers to body fields.

    Tenant IDs are opaque and retain their case. These fields are hints, not
    authentication: enforce tenant identity and allowed tiers at the API boundary.
    """
    http = _folded_keys(headers)
    data = _folded_keys(body)
    meta = _folded_keys(data.get("metadata"))
    tenant = _first_text(http.get("x-tenant-id"), data.get("user"), meta.get("user_id"))
    priority = _first_text(
        http.get("x-torad-priority"), http.get("x-qos-tier"),
        meta.get("priority"), meta.get("qos_tier"), data.get("service_tier"),
    )
    return tenant or "default", _PRIORITY_ALIASES.get(priority.casefold(), "standard")


@dataclass(frozen=True)
class AdmissionGateVerdict:
    admit_to_queue: bool
    can_start_immediately: bool
    reason: str
    retry_after_s: float = 0.0
    qos_tier: QoSTier = "standard"
    tenant_id: str = "default"


@dataclass
class QueuedQoSTicket:
    request_id: str
    tenant_id: str
    qos_tier: QoSTier
    prompt_tokens: int
    estimated_cached_tokens: int
    enqueued_at: float
    virtual_finish_tag: float
    payload: Any = None


class QueueFullError(OverflowError):
    """Atomic enqueue rejection carrying the same 429 verdict as check_arrival."""

    def __init__(self, verdict: AdmissionGateVerdict) -> None:
        super().__init__(verdict.reason)
        self.verdict = verdict


class TenantQoSShaperV3:
    """Work-conserving QoS queue within slot, page, and per-tenant limits.

    Queueing and dispatch are atomic, including under concurrent producers.
    Snapshots must exclude not-yet-acknowledged claims; call on_request_started
    once the scheduler accounts for that slot and its prompt-page commitment.
    A direct start based on check_arrival is only a hint until the caller
    commits it under the scheduler's allocator lock. Prefer enqueue + pop
    when other requests are waiting so they participate in QoS ordering.
    """

    def __init__(
        self,
        *,
        max_slots: int = 32,
        total_kv_pages: int = 3648,
        page_size: int = 1024,
        interactive_slot_reserve: int = 4,
        interactive_page_reserve_ratio: float = 0.12,
        max_active_per_tier: Optional[Mapping[str, int]] = None,
        max_active_per_background_tenant: int = 8,
        max_active_per_standard_tenant: int = 16,
        max_queued_per_tenant: int = 24,
        max_global_queued: int = 128,
        decay_half_life_s: float = 30.0,
        starvation_boost_after_s: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
        retry_work_per_second: float = 2_000.0,
    ) -> None:
        if min(max_slots, total_kv_pages, page_size) < 1:
            raise ValueError("slot and page capacity must be positive")
        if interactive_slot_reserve < 0 or not 0 <= interactive_page_reserve_ratio <= 1:
            raise ValueError("invalid interactive headroom")
        self.max_slots = max_slots
        self.total_kv_pages = total_kv_pages
        self.page_size = page_size
        self.interactive_slot_reserve = min(max_slots, interactive_slot_reserve)
        self.interactive_page_reserve = math.ceil(total_kv_pages * interactive_page_reserve_ratio)
        tier_caps = {**_DEFAULT_ACTIVE_PER_TIER, **(max_active_per_tier or {})}
        # These are ceilings on a tenant, not a ceiling on fleet-wide background use.
        self._tenant_caps = {
            "interactive": tier_caps["interactive"],
            "standard": min(tier_caps["standard"], max_active_per_standard_tenant),
            "background": min(tier_caps["background"], max_active_per_background_tenant),
        }
        if min(*self._tenant_caps.values(), max_queued_per_tenant, max_global_queued) < 0:
            raise ValueError("tenant and queue limits must be nonnegative")
        if not math.isfinite(decay_half_life_s) or decay_half_life_s <= 0:
            raise ValueError("decay half-life must be finite and positive")
        if not math.isfinite(starvation_boost_after_s) or starvation_boost_after_s < 0:
            raise ValueError("starvation boost time must be finite and nonnegative")
        if not math.isfinite(retry_work_per_second) or retry_work_per_second <= 0:
            raise ValueError("retry work rate must be finite and positive")
        self.max_queued_per_tenant = max_queued_per_tenant
        self.max_global_queued = max_global_queued
        self.decay_half_life_s = decay_half_life_s
        self.starvation_boost_after_s = starvation_boost_after_s
        # Rough cold-prefill budget: ~1/4 of the measured 8.5k tokens/s on v5p-8.
        self._retry_work_per_second = retry_work_per_second
        self._clock = clock

        self._lock = threading.RLock()
        self._queued: dict[str, QueuedQoSTicket] = {}
        self._queued_by_tenant: Counter[str] = Counter()
        self._active: dict[str, tuple[str, QoSTier]] = {}
        self._active_by_tenant: Counter[str] = Counter()
        self._claimed_pages: dict[str, int] = {}
        # (last update, measured normalized service, estimated dispatch frontier).
        self._service: OrderedDict[str, tuple[float, float, float]] = OrderedDict()
        self._headroom_holds = 0
        self._rejections_429 = 0
        self._total_weighted_virtual_tokens_served = 0.0

    @staticmethod
    def _token_counts(prompt: int, cached: int) -> tuple[int, int]:
        prompt = max(0, prompt)
        return prompt, min(prompt, max(0, cached))

    @staticmethod
    def _prefill_cost(prompt: int, cached: int) -> float:
        return (prompt - cached) * UNCACHED_PREFILL_WEIGHT + cached * CACHED_PREFILL_WEIGHT

    def _pages_needed(self, prompt: int, cached: int) -> int:
        if prompt == cached:
            return 0
        # Only whole cached pages are reusable when appending a suffix: a
        # shared partial tail can require a private copy before the append.
        return (prompt + self.page_size - 1) // self.page_size - cached // self.page_size

    def _available(self, active_slots_used: int, free_kv_pages: int) -> tuple[int, int]:
        used = max(len(self._active), active_slots_used + len(self._claimed_pages))
        return self.max_slots - used, free_kv_pages - sum(self._claimed_pages.values())

    def _start_reason(
        self, tenant_id: str, qos_tier: QoSTier, slots: int, pages: int, needed: int,
    ) -> str:
        if qos_tier != "interactive" and (
            slots - 1 < self.interactive_slot_reserve
            or pages - needed < self.interactive_page_reserve
        ):
            return "reserved_headroom_hold"
        if self._active_by_tenant[tenant_id] >= self._tenant_caps[qos_tier]:
            return "tenant_concurrency_cap"
        return "ok" if slots >= 1 and pages >= needed else "capacity_hold"

    def _queue_rejection(self, tenant_id: str, qos_tier: QoSTier) -> Optional[AdmissionGateVerdict]:
        if len(self._queued) >= self.max_global_queued:
            reason = "global_queue_overflow"
        elif qos_tier != "interactive" and self._queued_by_tenant[tenant_id] >= self.max_queued_per_tenant:
            reason = "tenant_queue_overflow"
        else:
            return None
        work = sum(
            self._prefill_cost(ticket.prompt_tokens, ticket.estimated_cached_tokens)
            for ticket in self._queued.values()
            if reason == "global_queue_overflow" or ticket.tenant_id == tenant_id
        )
        self._rejections_429 += 1
        return AdmissionGateVerdict(
            False, False, reason, max(1.0, work / self._retry_work_per_second), qos_tier, tenant_id,
        )

    def check_arrival(
        self,
        tenant_id: str,
        qos_tier: QoSTier,
        *,
        prompt_tokens: int,
        estimated_cached_tokens: int = 0,
        active_slots_used: int,
        free_kv_pages: int,
    ) -> AdmissionGateVerdict:
        """Return a 429 verdict or indicate whether the request fits right now."""
        with self._lock:
            rejection = self._queue_rejection(tenant_id, qos_tier)
            if rejection is not None:
                return rejection
            prompt, cached = self._token_counts(prompt_tokens, estimated_cached_tokens)
            slots, pages = self._available(active_slots_used, free_kv_pages)
            reason = self._start_reason(tenant_id, qos_tier, slots, pages, self._pages_needed(prompt, cached))
            if reason == "reserved_headroom_hold":
                self._headroom_holds += 1
            # Interactive work can run into physical exhaustion without a QoS hold.
            return AdmissionGateVerdict(
                True, reason == "ok", "ok" if reason == "capacity_hold" else reason,
                qos_tier=qos_tier, tenant_id=tenant_id,
            )

    def _decayed_service(self, tenant_id: str, now: float) -> tuple[float, float]:
        last, measured, estimated = self._service.get(tenant_id, (now, 0.0, 0.0))
        age = max(0.0, now - last)
        if age >= 32 * self.decay_half_life_s:
            return 0.0, 0.0
        decay = 2.0 ** (-age / self.decay_half_life_s)
        return measured * decay, estimated * decay

    def _record_service(self, tenant_id: str, now: float, measured: float, estimated: float) -> None:
        # Forget history below 2**-32 of its original value, even for tenants
        # that never return. Entries are kept in update order for amortized cleanup.
        while self._service:
            oldest = next(iter(self._service))
            if now - self._service[oldest][0] < 32 * self.decay_half_life_s:
                break
            self._service.popitem(last=False)
        self._service[tenant_id] = (now, measured, estimated)
        self._service.move_to_end(tenant_id)

    def _finish_tag(self, tenant_id: str, qos_tier: QoSTier, prompt: int, cached: int, now: float) -> float:
        measured, estimated = self._decayed_service(tenant_id, now)
        # Charge forecast work at dispatch so a burst pays its share even if
        # no tokens have been reported yet. Actual usage can overtake the
        # forecast; adding both would charge the same prefill twice.
        return max(measured, estimated) + self._prefill_cost(prompt, cached) / DEFAULT_TIER_WEIGHTS[qos_tier]

    def enqueue(
        self,
        request_id: str,
        tenant_id: str,
        qos_tier: QoSTier,
        *,
        prompt_tokens: int,
        estimated_cached_tokens: int = 0,
        payload: Any = None,
    ) -> QueuedQoSTicket:
        """Queue one ticket or raise QueueFullError if the current cap is exhausted."""
        with self._lock:
            if request_id in self._queued or request_id in self._active:
                raise ValueError(f"request {request_id!r} is already tracked")
            rejection = self._queue_rejection(tenant_id, qos_tier)
            if rejection is not None:
                raise QueueFullError(rejection)
            now = self._clock()
            prompt, cached = self._token_counts(prompt_tokens, estimated_cached_tokens)
            ticket = QueuedQoSTicket(
                request_id, tenant_id, qos_tier, prompt, cached, now,
                self._finish_tag(tenant_id, qos_tier, prompt, cached, now), payload,
            )
            self._queued[request_id] = ticket
            self._queued_by_tenant[tenant_id] += 1
            return replace(ticket)

    def pop_next_runnable(
        self, *, active_slots_used: int, free_kv_pages: int,
    ) -> Optional[QueuedQoSTicket]:
        """Claim the best eligible request without blocking on an ineligible head."""
        with self._lock:
            if not self._queued:
                return None
            slots, pages = self._available(active_slots_used, free_kv_pages)
            now = self._clock()
            best: Optional[QueuedQoSTicket] = None
            best_key: Optional[tuple[int, float, float]] = None
            best_tag = 0.0
            best_pages = 0
            held = False
            for ticket in self._queued.values():
                needed = self._pages_needed(ticket.prompt_tokens, ticket.estimated_cached_tokens)
                reason = self._start_reason(ticket.tenant_id, ticket.qos_tier, slots, pages, needed)
                if reason != "ok":
                    held = held or reason == "reserved_headroom_hold"
                    continue
                tag = self._finish_tag(
                    ticket.tenant_id, ticket.qos_tier, ticket.prompt_tokens,
                    ticket.estimated_cached_tokens, now,
                )
                if (
                    ticket.qos_tier != "interactive"
                    and now - ticket.enqueued_at > self.starvation_boost_after_s
                ):
                    key = (0, ticket.enqueued_at, tag)
                else:
                    key = (_TIER_PRIORITY[ticket.qos_tier], tag, ticket.enqueued_at)
                if best_key is None or key < best_key:
                    best, best_key, best_tag, best_pages = ticket, key, tag, needed
            self._headroom_holds += int(held)
            if best is None:
                return None

            request_id, tenant_id = best.request_id, best.tenant_id
            self._queued.pop(request_id)
            self._decrement(self._queued_by_tenant, tenant_id)
            self._active[request_id] = (tenant_id, best.qos_tier)
            self._active_by_tenant[tenant_id] += 1
            self._claimed_pages[request_id] = best_pages
            measured, _ = self._decayed_service(tenant_id, now)
            self._record_service(tenant_id, now, measured, best_tag)
            best.virtual_finish_tag = best_tag
            return best

    @staticmethod
    def _decrement(counts: Counter[str], tenant_id: str) -> None:
        counts[tenant_id] -= 1
        if not counts[tenant_id]:
            counts.pop(tenant_id)

    def on_request_started(self, request_id: str, tenant_id: str, qos_tier: QoSTier) -> None:
        """Acknowledge a dispatch claim or record a started direct admission."""
        with self._lock:
            owner = (tenant_id, qos_tier)
            active = self._active.get(request_id)
            if active is None:
                if request_id in self._queued:
                    raise ValueError(f"request {request_id!r} has not been dispatched")
                self._active[request_id] = owner
                self._active_by_tenant[tenant_id] += 1
            elif active != owner:
                raise ValueError(f"request {request_id!r} has a different owner or tier")
            self._claimed_pages.pop(request_id, None)

    def on_tokens_served(
        self,
        tenant_id: str,
        qos_tier: QoSTier,
        *,
        uncached_prefill_tokens: int = 0,
        cached_prefill_tokens: int = 0,
        decode_tokens: int = 0,
    ) -> None:
        """Record actual hardware-weighted work and accrue tier-normalized service."""
        cost = (
            max(0, uncached_prefill_tokens) * UNCACHED_PREFILL_WEIGHT
            + max(0, cached_prefill_tokens) * CACHED_PREFILL_WEIGHT
            + max(0, decode_tokens) * DECODE_WEIGHT
        )
        if not cost:
            return
        with self._lock:
            now = self._clock()
            measured, estimated = self._decayed_service(tenant_id, now)
            measured += cost / DEFAULT_TIER_WEIGHTS[qos_tier]
            self._record_service(tenant_id, now, measured, estimated)
            self._total_weighted_virtual_tokens_served += cost

    def on_request_finished(self, request_id: str, tenant_id: str) -> None:
        """Release the active slot and any unacknowledged page claim."""
        with self._lock:
            active = self._active.get(request_id)
            if active is not None and active[0] == tenant_id:
                self._active.pop(request_id)
                self._decrement(self._active_by_tenant, tenant_id)
                self._claimed_pages.pop(request_id, None)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            active_by_tier = dict.fromkeys(_TIER_PRIORITY, 0)
            queued_by_tier = dict.fromkeys(_TIER_PRIORITY, 0)
            for _, tier in self._active.values():
                active_by_tier[tier] += 1
            for ticket in self._queued.values():
                queued_by_tier[ticket.qos_tier] += 1
            return {
                "active_by_tier": active_by_tier,
                "active_by_tenant": dict(self._active_by_tenant),
                "queued_by_tier": queued_by_tier,
                "queued_by_tenant": dict(self._queued_by_tenant),
                "headroom_holds": self._headroom_holds,
                "rejections_429": self._rejections_429,
                "total_weighted_virtual_tokens_served": self._total_weighted_virtual_tokens_served,
            }
