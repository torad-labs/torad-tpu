"""Thread-safe, hardware-weighted admission and attribution for shared TPU serving."""

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from itertools import chain, count
from math import inf, isfinite
from operator import index
from threading import Lock
import time
from typing import Any


@dataclass(frozen=True)
class TenantQuotaPolicyV3:
    """Token weights reflect hardware cost; tune decode weight for DSpark efficiency."""

    window_seconds: float = 60.0
    soft_units_per_window: float = 250_000.0
    hard_units_per_window: float = 500_000.0
    burst_credit_max_units: float = 100_000.0
    max_requests_per_window: int = 120
    uncached_prefill_weight: float = 1.0
    cached_prefill_weight: float = 0.05
    decode_token_weight: float = 4.0
    protect_interactive: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        limits = (
            self.soft_units_per_window, self.hard_units_per_window,
            self.burst_credit_max_units, self.uncached_prefill_weight,
            self.cached_prefill_weight, self.decode_token_weight,
        )
        if any(not isfinite(value) or value < 0 for value in limits):
            raise ValueError("quota limits and token weights must be finite and non-negative")
        if not isfinite(self.window_seconds) or self.window_seconds <= 0:
            raise ValueError("window_seconds must be finite and positive")
        if self.soft_units_per_window > self.hard_units_per_window:
            raise ValueError("soft quota cannot exceed hard quota")
        if index(self.max_requests_per_window) <= 0:
            raise ValueError("max_requests_per_window must be positive")


@dataclass(frozen=True)
class QuotaCheckVerdict:
    """An admission decision; usage and credit reflect any accepted reservation."""

    allowed: bool
    effective_qos_tier: str
    downgraded: bool
    estimated_units: float
    window_units_used: float
    burst_credit_remaining: float
    retry_after_s: float
    reason: str

    @property
    def status_code(self) -> int:
        return 200 if self.allowed else 429


_DEFAULT_POLICY = TenantQuotaPolicyV3()


def compute_weighted_tpu_units(
    uncached_prefill_tokens: int,
    cached_prefill_tokens: int,
    decode_tokens: int,
    *,
    policy: TenantQuotaPolicyV3 | None = None,
) -> float:
    """Price cold prefill, cached prefill, and decode independently."""
    policy = _DEFAULT_POLICY if policy is None else policy
    uncached = index(uncached_prefill_tokens)
    cached = index(cached_prefill_tokens)
    decode = index(decode_tokens)
    if min(uncached, cached, decode) < 0:
        raise ValueError("token counts must be non-negative")
    return float(
        uncached * policy.uncached_prefill_weight
        + cached * policy.cached_prefill_weight
        + decode * policy.decode_token_weight
    )


@dataclass
class _Entry:
    expires_at: float
    units: float
    completed: bool = False


@dataclass
class _Totals:
    uncached_tokens: int = 0
    cached_tokens: int = 0
    decode_tokens: int = 0
    weighted_units: float = 0.0
    chip_ms: float = 0.0
    soft_downgrades: int = 0
    hard_rejections: int = 0


class _TenantWindow:
    def __init__(self, policy: TenantQuotaPolicyV3, now: float) -> None:
        self.policy = policy
        self.updated_at = now
        self.units = 0.0
        self.credit = policy.burst_credit_max_units
        self.entries: OrderedDict[str, _Entry] = OrderedDict()
        self.totals = _Totals()

    def _refill_rate(self, units: float) -> float:
        soft = self.policy.soft_units_per_window
        headroom = max(0.0, 1.0 - units / soft) if soft else float(units == 0)
        return self.policy.burst_credit_max_units * headroom / self.policy.window_seconds

    def _excess(self, units: float) -> float:
        return max(0.0, units - self.policy.hard_units_per_window)

    def _after_expiry(self, used: float, credit: float, remaining: float) -> float:
        # Spent credit only refills with time. Unfunded actuals block additional
        # burst while live, but their expired portion is no longer window debt.
        if credit < 0.0:
            return min(0.0, credit + self._excess(used) - self._excess(remaining))
        return credit

    def advance(self, now: float) -> None:
        maximum = self.policy.burst_credit_max_units
        while self.entries:
            entry = next(iter(self.entries.values()))
            if entry.expires_at > now:
                break
            self.credit = min(maximum, self.credit + self._refill_rate(self.units) *
                              (entry.expires_at - self.updated_at))
            self.entries.popitem(last=False)
            remaining = max(0.0, self.units - entry.units) if self.entries else 0.0
            self.credit = self._after_expiry(self.units, self.credit, remaining)
            self.units = remaining
            self.updated_at = entry.expires_at

        self.credit = min(maximum, self.credit + self._refill_rate(self.units) * (now - self.updated_at))
        self.updated_at = now

    def burst_needed(self, used: float, estimated: float) -> float:
        # Existing overage has already consumed its credits. Test only the
        # new overage against free credits, not the full window against both.
        return max(0.0, estimated - max(0.0, self.policy.hard_units_per_window - used))

    def set_units(self, units: float) -> None:
        self.credit = min(
            self.policy.burst_credit_max_units,
            self.credit + (self._excess(self.units) - self._excess(units)),
        )
        self.units = units

    def wait(self, now: float, estimated: float = 0.0, *, for_eviction: bool = False) -> float:
        """Project the first fit without modifying live usage or refilling early."""
        maximum = self.policy.burst_credit_max_units
        limit = 0 if for_eviction else self.policy.max_requests_per_window - 1
        used, credit, requests = self.units, self.credit, len(self.entries)
        cursor = now
        for entry in chain(self.entries.values(), (None,)):
            until_expiry = entry.expires_at - cursor if entry is not None else inf
            rate = self._refill_rate(used)
            if requests <= limit:
                required = maximum if for_eviction else self.burst_needed(used, estimated)
                if credit >= required:
                    return cursor - now
                if rate > 0 and required <= maximum:
                    refill_delay = (required - credit) / rate
                    if refill_delay <= until_expiry:
                        return cursor - now + refill_delay
            if entry is None:
                break
            credit = min(maximum, credit + rate * until_expiry)
            requests -= 1
            remaining = max(0.0, used - entry.units) if requests else 0.0
            credit = self._after_expiry(used, credit, remaining)
            used = remaining
            cursor = entry.expires_at
        return inf

    def summary(self) -> dict[str, Any]:
        return {
            "window_units_used": self.units,
            "window_requests": len(self.entries),
            "burst_credit_remaining": max(0.0, self.credit),
            **asdict(self.totals),
        }


class TenantCostLedgerV3:
    """Local quota ledger; reservations and reconciliations are atomic.

    Burst credit fills from zero over one window at idle, proportionally
    slower as usage approaches soft quota. Tenant slots can be reused once a
    tenant's window is empty and credit is full. Process totals survive reuse.
    """

    def __init__(
        self,
        default_policy: TenantQuotaPolicyV3 | None = None,
        *,
        tenant_overrides: Mapping[str, TenantQuotaPolicyV3] | None = None,
        max_tenants: int = 512,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._default = _DEFAULT_POLICY if default_policy is None else default_policy
        self._overrides = dict(tenant_overrides or {})
        self._max_tenants = index(max_tenants)
        if self._max_tenants <= 0:
            raise ValueError("max_tenants must be positive")
        self._clock = clock
        self._lock = Lock()
        self._ids = count(1)
        self._tenants: dict[str, _TenantWindow] = {}
        self._totals = _Totals()

    def _policy_for(self, tenant_id: str) -> TenantQuotaPolicyV3:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        return self._overrides.get(tenant_id, self._default)

    def _tenant(
        self, tenant_id: str, policy: TenantQuotaPolicyV3, now: float
    ) -> tuple[_TenantWindow | None, float]:
        state = self._tenants.get(tenant_id)
        if state is not None:
            state.advance(now)
            return state, 0.0
        if len(self._tenants) == self._max_tenants:
            retry = inf
            for existing_id, existing in self._tenants.items():
                existing.advance(now)
                delay = existing.wait(now, for_eviction=True)
                if delay == 0.0:
                    del self._tenants[existing_id]
                    break
                retry = min(retry, delay)
            else:
                return None, retry
        state = _TenantWindow(policy, now)
        self._tenants[tenant_id] = state
        return state, 0.0

    def _append(self, state: _TenantWindow, now: float, units: float, *, completed: bool) -> str:
        reservation_id = f"{next(self._ids):x}"
        state.entries[reservation_id] = _Entry(now + state.policy.window_seconds, units, completed)
        state.set_units(state.units + units)
        return reservation_id

    def check_and_reserve(
        self,
        tenant_id: str,
        *,
        requested_qos_tier: str = "standard",
        estimated_uncached_tokens: int = 0,
        estimated_cached_tokens: int = 0,
        estimated_decode_tokens: int = 64,
    ) -> tuple[str | None, QuotaCheckVerdict]:
        """Reserve estimated work, downgrade soft excess, or reject without booking."""
        if requested_qos_tier not in ("interactive", "standard", "background"):
            raise ValueError("requested_qos_tier must be interactive, standard, or background")
        policy = self._policy_for(tenant_id)
        estimated = compute_weighted_tpu_units(
            estimated_uncached_tokens, estimated_cached_tokens, estimated_decode_tokens, policy=policy
        )
        with self._lock:
            now = self._clock()
            state, capacity_retry = self._tenant(tenant_id, policy, now)
            if state is None:
                self._totals.hard_rejections += 1
                return None, QuotaCheckVerdict(
                    False, requested_qos_tier, False, estimated, 0.0,
                    policy.burst_credit_max_units, capacity_retry, "tenant_capacity",
                )

            request_limit = len(state.entries) >= policy.max_requests_per_window
            unit_limit = state.burst_needed(state.units, estimated) > state.credit
            if request_limit or unit_limit:
                state.totals.hard_rejections += 1
                self._totals.hard_rejections += 1
                return None, QuotaCheckVerdict(
                    False, requested_qos_tier, False, estimated, state.units,
                    max(0.0, state.credit), state.wait(now, estimated),
                    "request_quota_exceeded" if request_limit else "hard_quota_exceeded",
                )

            reservation_id = self._append(state, now, estimated, completed=False)
            downgraded = state.units > policy.soft_units_per_window and (
                requested_qos_tier == "standard"
                or (requested_qos_tier == "interactive" and not policy.protect_interactive)
            )
            if downgraded:
                state.totals.soft_downgrades += 1
                self._totals.soft_downgrades += 1
            return reservation_id, QuotaCheckVerdict(
                True, "background" if downgraded else requested_qos_tier,
                downgraded, estimated, state.units, max(0.0, state.credit), 0.0,
                "soft_quota_qos_downgrade" if downgraded else "allowed",
            )

    def reconcile_completed(
        self,
        tenant_id: str,
        reservation_id: str | None,
        *,
        actual_uncached_tokens: int,
        actual_cached_tokens: int,
        actual_decode_tokens: int,
        chip_ms: float = 0.0,
    ) -> float:
        """Replace live estimates in place, or book late/unreserved work on completion."""
        policy = self._policy_for(tenant_id)
        uncached, cached, decode = map(
            index, (actual_uncached_tokens, actual_cached_tokens, actual_decode_tokens)
        )
        actual = compute_weighted_tpu_units(uncached, cached, decode, policy=policy)
        chip_ms = float(chip_ms)
        if not isfinite(chip_ms) or chip_ms < 0:
            raise ValueError("chip_ms must be finite and non-negative")

        with self._lock:
            now = self._clock()
            state, _ = self._tenant(tenant_id, policy, now)
            if state is None:
                raise OverflowError("no tenant slot for unreserved completion")
            entry = state.entries.get(reservation_id) if reservation_id is not None else None
            if entry is None:
                self._append(state, now, actual, completed=True)
            else:
                if entry.completed:
                    return entry.units
                state.set_units(max(0.0, state.units - entry.units) + actual)
                entry.units = actual
                entry.completed = True

            for totals in (state.totals, self._totals):
                totals.uncached_tokens += uncached
                totals.cached_tokens += cached
                totals.decode_tokens += decode
                totals.weighted_units += actual
                totals.chip_ms += chip_ms
            return actual

    def tenant_summary(self, tenant_id: str) -> dict[str, Any]:
        """Return current window and cumulative attribution for a tracked tenant."""
        policy = self._policy_for(tenant_id)
        with self._lock:
            state = self._tenants.get(tenant_id)
            if state is None:
                return _TenantWindow(policy, 0.0).summary()
            state.advance(self._clock())
            return state.summary()

    def stats(self) -> dict[str, Any]:
        """Snapshot tenant windows and lifetime process totals."""
        with self._lock:
            now = self._clock()
            tenants = {}
            for name, state in self._tenants.items():
                state.advance(now)
                tenants[name] = state.summary()
            return {
                "tenant_count": len(tenants),
                "max_tenants": self._max_tenants,
                "tenants": tenants,
                **asdict(self._totals),
            }

    def render_prometheus(self) -> str:
        tenants = self.stats()["tenants"]
        lines: list[str] = []
        for key, description in (
            ("weighted_units", "Completed weighted TPU compute units"),
            ("soft_downgrades", "Admissions downgraded at soft quota"),
            ("hard_rejections", "Admissions rejected at hard quota or request limit"),
        ):
            metric = f"inkling_tenant_quota_{key}_total"
            lines.extend((f"# HELP {metric} {description}", f"# TYPE {metric} counter"))
            for tenant_id, summary in tenants.items():
                label = tenant_id.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
                lines.append(f'{metric}{{tenant="{label}"}} {summary[key]}')
        return "\n".join(lines) + "\n"
