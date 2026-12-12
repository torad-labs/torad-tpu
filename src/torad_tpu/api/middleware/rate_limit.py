# cython: annotation_typing=False
"""Atomic tenant request/input/output rate reservations and SDK retry headers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from math import ceil, floor, inf, isfinite, ulp
from operator import index
from threading import Lock
import time
from typing import Any
from uuid import uuid4


_DIMENSIONS = ("requests", "input_tokens", "output_tokens")


def _nonnegative_int(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a nonnegative integer")
    value = index(value)
    if value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class TenantRateLimitQuotaV3:
    rpm: int
    itpm: int
    otpm: int
    cached_input_weight: float = 0.1
    burst_multiplier: float = 1.0

    def __post_init__(self) -> None:
        limits = tuple(_nonnegative_int(v, name) for v, name in zip(
            (self.rpm, self.itpm, self.otpm), ("rpm", "itpm", "otpm"),
        ))
        if min(limits) == 0:
            raise ValueError("per-minute limits must be positive")
        if not 0 <= self.cached_input_weight <= 1:
            raise ValueError("cached_input_weight must be between 0 and 1")
        burst = self.burst_multiplier
        if not isfinite(burst) or burst <= 0 or any(not isfinite(limit * burst) for limit in limits):
            raise ValueError("burst_multiplier and bucket capacities must be finite and positive")


@dataclass(frozen=True)
class RateLimitDecisionV3:
    allowed: bool
    limiting_dimension: str | None
    retry_after_s: float
    reservation_id: str | None
    limit_requests: int
    remaining_requests: int
    reset_requests_s: float
    limit_input_tokens: int
    remaining_input_tokens: int
    reset_input_tokens_s: float
    limit_output_tokens: int
    remaining_output_tokens: int
    reset_output_tokens_s: float
    charged_input_tokens: float
    reserved_output_tokens: int


_DEFAULT_QUOTAS = {
    "critical": TenantRateLimitQuotaV3(240, 4_000_000, 240_000),
    "interactive": TenantRateLimitQuotaV3(120, 2_000_000, 120_000),
    "standard": TenantRateLimitQuotaV3(60, 1_000_000, 60_000),
    "background": TenantRateLimitQuotaV3(30, 500_000, 30_000),
}


@dataclass
class _Bucket:
    limit: int
    capacity: float
    balance: float

    def refill(self, elapsed: float) -> None:
        self.balance = min(self.capacity, self.balance + elapsed * (self.limit / 60.0))

    def wait_for(self, cost: float) -> float:
        missing = cost - self.balance
        if missing <= ulp(max(abs(cost), abs(self.balance))):
            return 0.0
        return missing / (self.limit / 60.0)

    def reset_s(self) -> float:
        return self.wait_for(self.capacity)


def _full_buckets(quota: TenantRateLimitQuotaV3) -> tuple[_Bucket, ...]:
    return tuple(
        _Bucket(index(limit), capacity, capacity)
        for limit in (quota.rpm, quota.itpm, quota.otpm)
        for capacity in (limit * quota.burst_multiplier,)
    )


@dataclass
class _Tenant:
    key: str | tuple[str, str]
    quota: TenantRateLimitQuotaV3
    buckets: tuple[_Bucket, ...]
    updated_at: float
    spent_output: _Bucket
    output_reserved: int = 0
    output_refill_integral: float = 0.0
    active: dict[str, float] = field(default_factory=dict)

    def refill(self, now: float) -> None:
        if now > self.updated_at:
            elapsed = now - self.updated_at
            for bucket in self.buckets:
                bucket.refill(elapsed)
            self.spent_output.refill(elapsed)
            self.output_refill_integral += elapsed * (self.spent_output.limit / 60.0)
            self.updated_at = now

    def apply_quota(self, quota: TenantRateLimitQuotaV3) -> None:
        if quota == self.quota:
            return
        buckets = _full_buckets(quota)
        for old, new in zip(self.buckets, buckets):
            # Changing tiers/policy changes the budget, not tokens already spent.
            new.balance -= max(0.0, old.capacity - old.balance)
        new_spent = _Bucket(buckets[2].limit, buckets[2].capacity, buckets[2].capacity)
        new_spent.balance -= max(0.0, self.spent_output.capacity - self.spent_output.balance)
        self.quota, self.buckets, self.spent_output = quota, buckets, new_spent


def _deduct_clamped(bucket: _Bucket, amount: int | float) -> None:
    """Deduct a nonnegative amount clamped to debt_floor without float overflow."""
    if amount <= 0:
        return
    debt_floor = min(-bucket.capacity, bucket.balance)
    max_drop = bucket.balance - debt_floor
    if amount >= max_drop:
        bucket.balance = debt_floor
    else:
        bucket.balance -= amount


@dataclass(frozen=True)
class _Reservation:
    tenant: _Tenant
    created_refill_integral: float
    expires_at: float
    output_tokens: int


def _tenant_key(tenant_id: str) -> str:
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id must be a nonempty string")
    return tenant_id


def _snapshot_decision(
    state: _Tenant, dimension: str | None, wait: float, reservation_id: str | None,
    charged_input: float, output_tokens: int,
) -> RateLimitDecisionV3:
    req, inp, out = state.buckets
    return RateLimitDecisionV3(
        allowed=dimension is None, limiting_dimension=dimension, retry_after_s=wait,
        reservation_id=reservation_id,
        limit_requests=req.limit, remaining_requests=max(0, floor(req.balance)), reset_requests_s=req.reset_s(),
        limit_input_tokens=inp.limit, remaining_input_tokens=max(0, floor(inp.balance)), reset_input_tokens_s=inp.reset_s(),
        limit_output_tokens=out.limit, remaining_output_tokens=max(0, floor(out.balance)), reset_output_tokens_s=out.reset_s(),
        charged_input_tokens=charged_input, reserved_output_tokens=output_tokens,
    )


def _openai_duration(delay: float) -> str:
    return f"{delay:.9f}".rstrip("0").rstrip(".") + "s"


def _retry_seconds(decision: RateLimitDecisionV3) -> str:
    return str(max(1, ceil(decision.retry_after_s)))


class MultiDimensionalRateLimiterV3:
    """Independent default QoS budgets; explicit tenant overrides share one budget.

    Tenant identity and authorized tiers come from the caller. State can only be
    evicted once it is full and has no live reservations; otherwise identity
    churn could reset quotas or orphan a completion. Expiry ends reconciliation,
    not the original charge.
    """

    def __init__(
        self,
        *,
        default_quotas: Mapping[str, TenantRateLimitQuotaV3] | None = None,
        max_tenants: int = 4096,
        max_reservations: int = 16384,
        reservation_ttl_s: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_tenants = index(max_tenants)
        self._max_reservations = index(max_reservations)
        self._ttl = float(reservation_ttl_s)
        if min(self._max_tenants, self._max_reservations) <= 0 or not isfinite(self._ttl) or self._ttl <= 0:
            raise ValueError("capacities and reservation TTL must be positive and finite")
        self._quotas = dict(_DEFAULT_QUOTAS)
        if default_quotas is not None:
            for tier, quota in default_quotas.items():
                if tier not in self._quotas or not isinstance(quota, TenantRateLimitQuotaV3):
                    raise ValueError("defaults must map a known QoS tier to a tenant quota")
                self._quotas[tier] = quota
        self._overrides: dict[str, TenantRateLimitQuotaV3] = {}
        self._tenants: OrderedDict[str | tuple[str, str], _Tenant] = OrderedDict()
        self._reservations: OrderedDict[str, _Reservation] = OrderedDict()
        self._clock = clock
        self._wall_clock = time.time if wall_clock is None else wall_clock
        self._lock = Lock()
        self._totals = dict.fromkeys(("allowed", "denied", "reconciled", "expired_reservations", "tenant_evictions"), 0)

    def set_tenant_quota(self, tenant_id: str, quota: TenantRateLimitQuotaV3) -> None:
        tenant_id = _tenant_key(tenant_id)
        if not isinstance(quota, TenantRateLimitQuotaV3):
            raise ValueError("quota must be a TenantRateLimitQuotaV3")
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            self._overrides[tenant_id] = quota
            state = self._tenants.get(tenant_id)
            if state is not None:
                state.refill(now)
                state.apply_quota(quota)
                return
            tier_states = [
                self._tenants.pop((tenant_id, tier)) for tier in self._quotas
                if (tenant_id, tier) in self._tenants
            ]
            if not tier_states:
                return
            buckets = _full_buckets(quota)
            spent_out = _Bucket(buckets[2].limit, buckets[2].capacity, buckets[2].capacity)
            state = self._tenants[tenant_id] = _Tenant(
                tenant_id, quota, buckets, now, spent_output=spent_out,
            )
            for tier_state in tier_states:
                tier_state.refill(now)
                for old, new in zip(tier_state.buckets, state.buckets):
                    new.balance -= max(0.0, old.capacity - old.balance)
                state.spent_output.balance -= max(0.0, tier_state.spent_output.capacity - tier_state.spent_output.balance)
                state.output_reserved += tier_state.output_reserved
            by_id = {id(tier_state): tier_state for tier_state in tier_states}
            for reservation_id, receipt in self._reservations.items():
                old_state = by_id.get(id(receipt.tenant))
                if old_state is not None:
                    aged_so_far = max(0.0, old_state.output_refill_integral - receipt.created_refill_integral)
                    self._reservations[reservation_id] = replace(
                        receipt,
                        tenant=state,
                        created_refill_integral=state.output_refill_integral - aged_so_far,
                    )
                    state.active[reservation_id] = receipt.expires_at

    def has_override(self, tenant_id: str) -> bool:
        with self._lock:
            return _tenant_key(tenant_id) in self._overrides

    def _expire_locked(self, now: float) -> None:
        while self._reservations:
            entry = next(iter(self._reservations.values()))
            if entry.expires_at > now:
                break
            reservation_id, _ = self._reservations.popitem(last=False)
            settle_at = min(now, entry.expires_at)
            entry.tenant.refill(settle_at)
            del entry.tenant.active[reservation_id]
            entry.tenant.output_reserved -= entry.output_tokens
            # Use the accrued output refill integral across any live quota rate
            # changes so an expired reservation settles only its unrefilled remainder.
            aged = max(0.0, entry.tenant.output_refill_integral - entry.created_refill_integral)
            unrefilled_charge = max(0.0, entry.output_tokens - aged)
            _deduct_clamped(entry.tenant.spent_output, unrefilled_charge)
            self._totals["expired_reservations"] += 1

    def _eviction_slot_locked(self, now: float) -> tuple[str | tuple[str, str] | None, float]:
        if len(self._tenants) < self._max_tenants:
            return None, 0.0
        soonest = inf
        for tenant_key, state in self._tenants.items():
            state.refill(now)
            wait = max(
                state.spent_output.reset_s(),
                *(bucket.reset_s() for bucket in state.buckets),
            )
            if state.active:
                wait = max(wait, max(state.active.values()) - now)
            if wait <= 0:
                return tenant_key, 0.0
            soonest = min(soonest, wait)
        return None, soonest

    def check_and_reserve(
        self,
        tenant_id: str,
        *,
        qos_tier: str = "interactive",
        uncached_input_tokens: int,
        cached_input_tokens: int = 0,
        reserved_output_tokens: int = 256,
    ) -> RateLimitDecisionV3:
        tenant_id = _tenant_key(tenant_id)
        if qos_tier not in self._quotas:
            raise ValueError("unknown QoS tier")
        cold = _nonnegative_int(uncached_input_tokens, "uncached_input_tokens")
        cached = _nonnegative_int(cached_input_tokens, "cached_input_tokens")
        output = _nonnegative_int(reserved_output_tokens, "reserved_output_tokens")

        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            override = self._overrides.get(tenant_id)
            quota = self._quotas[qos_tier] if override is None else override
            key = (tenant_id, qos_tier) if override is None else tenant_id
            charge = cold + quota.cached_input_weight * cached
            costs = (1, charge, output)
            state = self._tenants.get(key)
            new = state is None
            if new:
                buckets = _full_buckets(quota)
                spent_out = _Bucket(buckets[2].limit, buckets[2].capacity, buckets[2].capacity)
                state = _Tenant(key, quota, buckets, now, spent_output=spent_out)
            for name, cost, bucket in zip(_DIMENSIONS, costs, state.buckets):
                if cost > bucket.capacity:
                    self._totals["denied"] += 1
                    if new:
                        return _snapshot_decision(state, name, 60.0, None, charge, output)
                    snapshot = _Tenant(
                        key,
                        quota,
                        tuple(replace(b) for b in state.buckets),
                        state.updated_at,
                        spent_output=replace(state.spent_output),
                    )
                    snapshot.refill(now)
                    return _snapshot_decision(snapshot, name, 60.0, None, charge, output)

            if not new:
                state.refill(now)
                state.apply_quota(quota)

            waits = [bucket.wait_for(cost) for bucket, cost in zip(state.buckets, costs)]
            victim = None
            if new:
                victim, slot_wait = self._eviction_slot_locked(now)
                waits[0] = max(waits[0], slot_wait)
            if len(self._reservations) == self._max_reservations:
                waits[0] = max(waits[0], next(iter(self._reservations.values())).expires_at - now)

            slowest = max(range(len(waits)), key=waits.__getitem__)
            if waits[slowest] > 0:
                self._totals["denied"] += 1
                return _snapshot_decision(state, _DIMENSIONS[slowest], waits[slowest], None, charge, output)

            reservation_id = uuid4().hex
            if victim is not None:
                del self._tenants[victim]
                self._totals["tenant_evictions"] += 1
            if new:
                self._tenants[key] = state
            else:
                self._tenants.move_to_end(key)
            for bucket, cost in zip(state.buckets, costs):
                # An accepted spend can only go below zero by rounding noise.
                bucket.balance = max(0.0, bucket.balance - cost)
            expires_at = now + self._ttl
            self._reservations[reservation_id] = _Reservation(state, state.output_refill_integral, expires_at, output)
            state.active[reservation_id] = expires_at
            state.output_reserved += output
            self._totals["allowed"] += 1
            return _snapshot_decision(state, None, 0.0, reservation_id, charge, output)

    def reconcile_completion(self, reservation_id: str, *, actual_output_tokens: int) -> bool:
        """Apply unused output credit or bounded overage exactly once."""
        actual = _nonnegative_int(actual_output_tokens, "actual_output_tokens")
        if not isinstance(reservation_id, str) or not reservation_id:
            return False
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            entry = self._reservations.pop(reservation_id, None)
            if entry is None:
                return False
            state = entry.tenant
            state.refill(now)
            del state.active[reservation_id]
            state.output_reserved -= entry.output_tokens
            _deduct_clamped(state.spent_output, actual)
            if state.key in self._tenants:
                self._tenants.move_to_end(state.key)
            bucket = state.buckets[2]
            if actual < entry.output_tokens:
                # Refund can restore at most up to (spent_output - output_reserved),
                # order-independently preventing delayed zero-refunds from resurrecting
                # another request's spent burst.
                cap = min(bucket.capacity, state.spent_output.balance - state.output_reserved)
                if cap > bucket.balance:
                    refund = entry.output_tokens - actual
                    bucket.balance = cap if refund >= cap - bucket.balance else bucket.balance + refund
            elif actual > entry.output_tokens:
                _deduct_clamped(bucket, actual - entry.output_tokens)
            self._totals["reconciled"] += 1
            return True

    @staticmethod
    def format_openai_headers(decision: RateLimitDecisionV3) -> dict[str, str]:
        headers = {
            "x-ratelimit-limit-requests": str(decision.limit_requests),
            "x-ratelimit-limit-tokens": str(decision.limit_input_tokens + decision.limit_output_tokens),
            "x-ratelimit-remaining-requests": str(decision.remaining_requests),
            "x-ratelimit-remaining-tokens": str(decision.remaining_input_tokens + decision.remaining_output_tokens),
            "x-ratelimit-reset-requests": _openai_duration(decision.reset_requests_s),
            "x-ratelimit-reset-tokens": _openai_duration(max(decision.reset_input_tokens_s, decision.reset_output_tokens_s)),
        }
        if not decision.allowed:
            headers["Retry-After"] = _retry_seconds(decision)
        return headers

    def format_anthropic_headers(
        self, decision: RateLimitDecisionV3, *, now_epoch_s: float | None = None
    ) -> dict[str, str]:
        now = self._wall_clock() if now_epoch_s is None else now_epoch_s
        headers = {}
        for dimension, limit, remaining, delay in (
            ("requests", decision.limit_requests, decision.remaining_requests, decision.reset_requests_s),
            ("input-tokens", decision.limit_input_tokens, decision.remaining_input_tokens, decision.reset_input_tokens_s),
            ("output-tokens", decision.limit_output_tokens, decision.remaining_output_tokens, decision.reset_output_tokens_s),
            ("tokens", decision.limit_input_tokens + decision.limit_output_tokens,
             decision.remaining_input_tokens + decision.remaining_output_tokens,
             max(decision.reset_input_tokens_s, decision.reset_output_tokens_s)),
        ):
            prefix = f"anthropic-ratelimit-{dimension}"
            headers[f"{prefix}-limit"] = str(limit)
            headers[f"{prefix}-remaining"] = str(remaining)
            headers[f"{prefix}-reset"] = datetime.fromtimestamp(now + delay, timezone.utc).isoformat().replace("+00:00", "Z")
        if not decision.allowed:
            headers["retry-after"] = _retry_seconds(decision)
        return headers

    def stats(self) -> dict[str, Any]:
        """Return aggregate counts only; omit tenant IDs and all request content."""
        with self._lock:
            self._expire_locked(self._clock())
            return {"tenant_count": len(self._tenants), "active_reservations": len(self._reservations), **self._totals}
