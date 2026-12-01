"""Learn per-tenant agent pauses and recommend bounded just-in-time KV promotions.

This planner does not allocate pages. The caller supplies currently free HBM
pages (net of outstanding reservations) and is responsible for starting H2D.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import math
import re
from threading import Lock
import time
from typing import Any, Callable, Sequence


_Delays = tuple[float, float, float]
_PRIORS: dict[str, _Delays] = {
    # p25, p50, p90 in seconds
    "fast_tool": (0.12, 0.25, 0.4),
    "shell_exec": (8.0, 12.0, 40.0),
    "subagent_wait": (15.0, 35.0, 90.0),
    "human_idle": (60.0, 120.0, 600.0),
}
_TOOL_PARTS = re.compile(r"[^a-zA-Z0-9]+|(?<=[a-z0-9])(?=[A-Z])")
_SHELL_TOOLS = frozenset(("bash", "exec", "execute", "run", "terminal"))
_WAIT_TOOLS = frozenset(("agent", "subagent", "thread", "wait", "await", "sleep", "schedule"))
_TOOL_FINISHES = frozenset(("tool_calls", "tool_use", "function_call"))


def classify_turn_pause_category(
    assistant_tool_names: Sequence[str], *, finish_reason: str = "stop",
) -> str:
    """Use the slowest named tool; a tool finish without names still implies a tool."""
    parts = {
        part.casefold()
        for name in assistant_tool_names
        for part in _TOOL_PARTS.split(name)
        if part
    }
    if parts & _WAIT_TOOLS:
        return "subagent_wait"
    if parts & _SHELL_TOOLS:
        return "shell_exec"
    if parts or finish_reason.strip().casefold() in _TOOL_FINISHES:
        return "fast_tool"
    return "human_idle"


@dataclass(frozen=True)
class ParkedSessionWatchEntry:
    session_key: str
    tenant_id: str
    pause_category: str
    parked_at: float
    predicted_return_p25_s: float
    predicted_return_p50_s: float
    page_hashes: tuple[bytes, ...]
    priority_score: float


@dataclass(frozen=True)
class PrePromotionRecommendation:
    session_key: str
    tenant_id: str
    pause_category: str
    page_hashes: tuple[bytes, ...]
    seconds_until_predicted_p50: float
    confidence: float


@dataclass
class _Watch:
    entry: ParkedSessionWatchEntry
    p90: float
    promoted: bool = False


def _quantile(ordered: Sequence[float], q: float) -> float:
    index = q * (len(ordered) - 1)
    first = int(index)
    last = min(first + 1, len(ordered) - 1)
    return ordered[first] + (index - first) * (ordered[last] - ordered[first])


def _blend(prior: _Delays, history: Sequence[float], warmup_samples: int) -> _Delays:
    if not history:
        return prior
    ordered = sorted(history)
    weight = min(1.0, len(ordered) / warmup_samples)
    return tuple(
        baseline * (1.0 - weight) + _quantile(ordered, q) * weight
        for baseline, q in zip(prior, (0.25, 0.50, 0.90))
    )


def _summary(delays: _Delays, samples: int) -> dict[str, float | int]:
    p25, p50, p90 = delays
    return {"p25": p25, "p50": p50, "p90": p90, "samples": samples}


class AgentThinkTimePredictorV3:
    """Shrink sparse tenant buckets toward the category-wide prediction.

    Once a bucket warms up, only its sliding window contributes. A watch keeps
    the prediction made at parking time so later samples do not move its window
    or change how that prediction is scored.
    """

    def __init__(
        self,
        *,
        max_history_per_bucket: int = 128,
        max_watched_sessions: int = 256,
        lead_time_s: float = 1.5,
        clock: Callable[[], float] = time.monotonic,
    ):
        if max_history_per_bucket < 1 or max_watched_sessions < 1:
            raise ValueError("history and watch limits must be positive")
        if not math.isfinite(lead_time_s) or lead_time_s < 0:
            raise ValueError("lead_time_s must be finite and nonnegative")

        self._clock = clock
        self._lead_time = lead_time_s
        self._max_history = max_history_per_bucket
        self._max_watched = max_watched_sessions
        self._warmup_samples = min(8, max_history_per_bucket)
        self._watch: OrderedDict[str, _Watch] = OrderedDict()
        self._global: dict[str, deque[float]] = {
            category: deque(maxlen=max_history_per_bucket) for category in _PRIORS
        }
        self._tenant: dict[tuple[str, str], deque[float]] = {}
        self._lock = Lock()
        self._turns_completed = 0
        self._turns_observed = 0
        self._watches_evicted = 0
        self._promotions_recommended = 0
        self._prediction_hits = 0
        self._prediction_early = 0
        self._prediction_late = 0

    def record_turn_completed(
        self,
        session_key: str,
        *,
        tenant_id: str = "default",
        assistant_tool_names: Sequence[str] = (),
        finish_reason: str = "stop",
        page_hashes: Sequence[bytes] = (),
    ) -> ParkedSessionWatchEntry:
        category = classify_turn_pause_category(assistant_tool_names, finish_reason=finish_reason)
        pages = tuple(page_hashes)
        with self._lock:
            now = self._clock()
            global_history = self._global[category]
            local_history = self._tenant.get((tenant_id, category), ())
            global_delays = _blend(_PRIORS[category], global_history, self._warmup_samples)
            p25, p50, p90 = _blend(global_delays, local_history, self._warmup_samples)
            evidence = min(1.0, (len(local_history) + 0.5 * len(global_history)) / self._warmup_samples)
            scale = max(p50, self._lead_time, 1e-9)
            confidence = (0.5 + 0.5 * evidence) * (scale / (scale + p90 - p25))

            entry = ParkedSessionWatchEntry(session_key, tenant_id, category, now, p25, p50, pages, confidence)
            self._watch.pop(session_key, None)
            self._watch[session_key] = _Watch(entry, p90)
            if len(self._watch) > self._max_watched:
                self._watch.popitem(last=False)
                self._watches_evicted += 1
            self._turns_completed += 1
            return entry

    def record_next_turn_arrived(self, session_key: str) -> float | None:
        with self._lock:
            watch = self._watch.pop(session_key, None)
            if watch is None:
                return None
            entry = watch.entry
            elapsed = max(0.0, self._clock() - entry.parked_at)
            category = entry.pause_category
            self._global[category].append(elapsed)
            bucket_key = (entry.tenant_id, category)
            bucket = self._tenant.get(bucket_key)
            if bucket is None:
                bucket = self._tenant[bucket_key] = deque(maxlen=self._max_history)
            bucket.append(elapsed)
            self._turns_observed += 1

            if watch.promoted:
                if elapsed < entry.predicted_return_p25_s:
                    self._prediction_late += 1
                elif elapsed > watch.p90:
                    self._prediction_early += 1
                else:
                    self._prediction_hits += 1
            return elapsed

    def recommend_jit_promotions(
        self, *, free_hbm_pages: int, hbm_reserve_pages: int = 32, max_sessions: int = 2,
    ) -> tuple[PrePromotionRecommendation, ...]:
        """Return each eligible watch at most once, conservatively charging all its pages."""
        if hbm_reserve_pages < 0:
            raise ValueError("hbm_reserve_pages must be nonnegative")
        remaining = free_hbm_pages - hbm_reserve_pages
        if remaining <= 0 or max_sessions <= 0:
            return ()

        with self._lock:
            now = self._clock()
            candidates: list[tuple[float, float, _Watch]] = []
            for watch in self._watch.values():
                entry = watch.entry
                if watch.promoted or not 0 < len(entry.page_hashes) <= remaining:
                    continue
                age = now - entry.parked_at
                if max(0.0, entry.predicted_return_p25_s - self._lead_time) <= age <= watch.p90 + self._lead_time:
                    candidates.append((entry.predicted_return_p50_s - age, -entry.priority_score, watch))
            candidates.sort(key=lambda candidate: candidate[:2])

            recommendations = []
            for seconds_until_p50, _, watch in candidates:
                entry = watch.entry
                pages = len(entry.page_hashes)
                if pages > remaining:
                    continue
                watch.promoted = True
                recommendations.append(PrePromotionRecommendation(
                    entry.session_key, entry.tenant_id, entry.pause_category, entry.page_hashes,
                    seconds_until_p50, entry.priority_score,
                ))
                remaining -= pages
                if len(recommendations) >= max_sessions or not remaining:
                    break
            self._promotions_recommended += len(recommendations)
            return tuple(recommendations)

    def stats(self) -> dict[str, Any]:
        """Snapshot watch counts and bucket quantiles; early/late describe the forecast."""
        with self._lock:
            global_delays = {
                category: _blend(_PRIORS[category], history, self._warmup_samples)
                for category, history in self._global.items()
            }
            tenants: dict[str, dict[str, dict[str, float | int]]] = {}
            for (tenant, category), history in self._tenant.items():
                delays = _blend(global_delays[category], history, self._warmup_samples)
                tenants.setdefault(tenant, {})[category] = _summary(delays, len(history))
            return {
                "watched_sessions": len(self._watch),
                "promoted_sessions": sum(watch.promoted for watch in self._watch.values()),
                "turns_completed": self._turns_completed,
                "turns_observed": self._turns_observed,
                "watches_evicted": self._watches_evicted,
                "promotions_recommended": self._promotions_recommended,
                "prediction_hits": self._prediction_hits,
                "prediction_early": self._prediction_early,
                "prediction_late": self._prediction_late,
                "global_quantiles": {
                    category: _summary(delays, len(self._global[category]))
                    for category, delays in global_delays.items()
                },
                "tenant_quantiles": tenants,
            }
