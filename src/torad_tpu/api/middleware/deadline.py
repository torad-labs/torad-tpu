# cython: annotation_typing=False
"""Carry client timeout budgets across hops and reject impossible prefills."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import floor, isfinite
from operator import index
from threading import Lock
import time
from typing import Any


_DOWNSTREAM_HEADER = "X-Torad-Remaining-Budget-Ms"
_TIMEOUT_HEADERS = (
    (_DOWNSTREAM_HEADER.lower(), "torad_budget_ms", 1000.0),
    ("x-stainless-timeout", "stainless_timeout_s", 1.0),
    ("x-request-timeout-s", "request_timeout_s", 1.0),
)


@dataclass(frozen=True)
class RequestDeadlineBudgetV3:
    source: str
    initial_budget_s: float
    started_at_s: float
    deadline_at_s: float
    network_margin_s: float


@dataclass(frozen=True)
class PrefillDeadlineVerdictV3:
    viable: bool
    remaining_s: float
    estimated_min_ttft_s: float
    reason: str
    recommended_http_status: int | None


def _finite_float(raw: Any, name: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if isinstance(raw, bool) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _token_count(value: int, name: str) -> int:
    try:
        count = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonnegative integer") from exc
    if isinstance(value, bool) or count < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return count


class DeadlineBudgetPropagatorV3:
    """Use local monotonic deadlines and send only remaining time between hosts.

    The minimum bounds the positive server fallback, not explicit hints:
    raising a small client or forwarded timeout would renew its deadline.
    """

    def __init__(
        self,
        default_budget_s: float = 600.0,
        min_budget_s: float = 0.05,
        max_budget_s: float = 3600.0,
        network_margin_s: float = 0.05,
        safety_factor: float = 0.8,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        default = _finite_float(default_budget_s, "default_budget_s")
        minimum = _finite_float(min_budget_s, "min_budget_s")
        maximum = _finite_float(max_budget_s, "max_budget_s")
        margin = _finite_float(network_margin_s, "network_margin_s")
        safety = _finite_float(safety_factor, "safety_factor")
        if default <= 0:
            raise ValueError("default_budget_s must be positive")
        if not 0 <= minimum <= maximum or maximum == 0:
            raise ValueError("budget limits must satisfy 0 <= min <= max and max > 0")
        if margin < 0 or not 0 < safety <= 1:
            raise ValueError("network margin must be nonnegative and safety_factor in (0, 1]")

        self._default = min(max(default, minimum), maximum)
        self._maximum = maximum
        self._margin = margin
        self._safety = safety
        self._clock = clock
        self._lock = Lock()
        self._sources = dict.fromkeys(("default", *(source for _, source, _ in _TIMEOUT_HEADERS)), 0)
        self._totals = dict.fromkeys((
            "budgets_extracted", "invalid_headers", "prefill_viable",
            "deadline_expired", "prefill_rejected", "propagations",
        ), 0)

    def extract_budget(self, headers: Mapping[str, str]) -> RequestDeadlineBudgetV3:
        """Take the tightest valid explicit timeout; malformed top-priority values fail."""
        now = self._clock()
        folded = {name.lower(): value for name, value in headers.items() if isinstance(name, str)}
        source = "default"
        seconds = self._default
        matched = False
        for header, origin, divisor in _TIMEOUT_HEADERS:
            if header in folded:
                try:
                    candidate = _finite_float(folded[header], header) / divisor
                except ValueError:
                    if not matched:
                        with self._lock:
                            self._totals["invalid_headers"] += 1
                        raise
                    continue
                if not matched or candidate < seconds:
                    seconds = candidate
                    source = origin
                matched = True
        seconds = min(self._maximum, max(0.0, seconds))
        with self._lock:
            self._totals["budgets_extracted"] += 1
            self._sources[source] += 1
        return RequestDeadlineBudgetV3(source, seconds, now, now + seconds, self._margin)

    def remaining_seconds(self, budget: RequestDeadlineBudgetV3) -> float:
        return max(0.0, budget.deadline_at_s - self._clock())

    def _usable_seconds(self, budget: RequestDeadlineBudgetV3) -> float:
        return max(0.0, self.remaining_seconds(budget) - budget.network_margin_s)

    def _prefill_usable_seconds(self, budget: RequestDeadlineBudgetV3) -> float:
        if budget.source == "torad_budget_ms":
            return self.remaining_seconds(budget)
        return self._usable_seconds(budget)

    def evaluate_prefill_viability(
        self,
        budget: RequestDeadlineBudgetV3,
        *,
        uncached_tokens: int,
        queued_prefill_tokens_ahead: int = 0,
        prefill_tokens_per_s: float = 32_000.0,
    ) -> PrefillDeadlineVerdictV3:
        """Reject only if the remaining time cannot cover optimistic prefill."""
        remaining = self._prefill_usable_seconds(budget)
        if remaining <= 0:
            with self._lock:
                self._totals["deadline_expired"] += 1
            return PrefillDeadlineVerdictV3(False, 0.0, 0.0, "deadline_already_expired", 504)

        queued = _token_count(queued_prefill_tokens_ahead, "queued_prefill_tokens_ahead")
        uncached = _token_count(uncached_tokens, "uncached_tokens")
        rate = _finite_float(prefill_tokens_per_s, "prefill_tokens_per_s")
        if rate <= 0:
            raise ValueError("prefill_tokens_per_s must be positive")
        estimate = ((queued + uncached) / rate) * self._safety
        viable = estimate <= remaining
        with self._lock:
            self._totals["prefill_viable" if viable else "prefill_rejected"] += 1
        return PrefillDeadlineVerdictV3(
            viable, remaining, estimate,
            "within_deadline_budget" if viable else "insufficient_budget_for_prefill",
            None if viable else 504,
        )

    def format_downstream_headers(self, budget: RequestDeadlineBudgetV3) -> dict[str, str]:
        """Reserve travel margin and round down so a hop never gains time."""
        milliseconds = floor(self._usable_seconds(budget) * 1000)
        with self._lock:
            self._totals["propagations"] += 1
        return {_DOWNSTREAM_HEADER: str(milliseconds)}

    def stats(self) -> dict[str, Any]:
        """Return detached counters without raw headers or request identities."""
        with self._lock:
            return {**self._totals, "sources": self._sources.copy()}
