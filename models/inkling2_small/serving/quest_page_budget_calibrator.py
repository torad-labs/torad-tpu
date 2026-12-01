"""Host-side Quest far-KV budget policy with session-local recall telemetry."""

from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, isfinite
from operator import index
from sys import float_info
from threading import Lock
from typing import Any


COMPILED_QUEST_PAGE_BUCKETS: tuple[int, ...] = (16, 32, 64, 96, 128, 192, 256, 320)


@dataclass(frozen=True)
class QuestBudgetDecisionV3:
    """Selection and estimated fraction of committed-page reads avoided."""

    mode: str
    effective_top_k_pages: int
    pages_skipped: int
    hbm_bandwidth_savings_ratio: float
    reason: str


@dataclass
class _RecallSignals:
    coverage: float | None = None
    entropy: float | None = None


def _observed_metric(value: float, name: str, *, maximum: float = float("inf")) -> float:
    normalized = float(value)
    if not isfinite(normalized) or not 0 <= normalized <= maximum:
        raise ValueError(f"{name} must be finite and in [0, {maximum:g}]")
    return normalized


def _blend(previous: float | None, sample: float, alpha: float) -> float:
    return sample if previous is None else previous + alpha * (sample - previous)


class AdaptiveQuestBudgetCalibratorV3:
    """Widen sparse budgets from recent observations and reuse compiled widths.

    Full-attention decisions bypass the sparse selector: their effective page
    count is accounting, not a new compile bucket. Savings are the logical
    page-read fraction, not measured memory bandwidth.
    """

    def __init__(
        self,
        *,
        compiled_buckets: Sequence[int] = COMPILED_QUEST_PAGE_BUCKETS,
        min_pages_for_sparse: int = 32,
        base_sparsity_ratio: float = 0.25,
        min_topk_pages: int = 16,
        min_score_mass_coverage: float = 0.88,
        high_entropy_nats_threshold: float = 3.5,
        ewma_alpha: float = 0.25,
        max_sessions: int = 512,
    ) -> None:
        self._buckets = tuple(sorted({index(bucket) for bucket in compiled_buckets}))
        if self._buckets and self._buckets[0] <= 0:
            raise ValueError("compiled_buckets must contain positive page counts")
        self._min_pages = index(min_pages_for_sparse)
        self._min_topk = index(min_topk_pages)
        self._max_sessions = index(max_sessions)
        if self._min_pages < 0 or self._min_topk <= 0 or self._max_sessions <= 0:
            raise ValueError("invalid page thresholds or session limit")
        self._base_ratio = _observed_metric(base_sparsity_ratio, "base_sparsity_ratio", maximum=1.0)
        self._min_coverage = _observed_metric(min_score_mass_coverage, "min_score_mass_coverage", maximum=1.0)
        self._max_entropy = _observed_metric(high_entropy_nats_threshold, "high_entropy_nats_threshold")
        self._alpha = _observed_metric(ewma_alpha, "ewma_alpha", maximum=1.0)
        if self._alpha == 0:
            raise ValueError("ewma_alpha must be positive")

        self._lock = Lock()
        self._sessions: OrderedDict[str, _RecallSignals] = OrderedDict()
        self._full_decisions = 0
        self._sparse_decisions = 0
        self._total_savings = 0.0

    def observe_step_recall_proxy(
        self,
        session_id: str,
        *,
        topk_score_mass_coverage: float | None = None,
        output_entropy_nats: float | None = None,
    ) -> None:
        """Update each observed signal independently; missing values do not decay it."""
        coverage = (
            None if topk_score_mass_coverage is None else
            _observed_metric(topk_score_mass_coverage, "topk_score_mass_coverage", maximum=1.0)
        )
        entropy = (
            None if output_entropy_nats is None else _observed_metric(output_entropy_nats, "output_entropy_nats")
        )
        if coverage is None and entropy is None:
            return
        with self._lock:
            signals = self._sessions.get(session_id)
            if signals is None:
                if len(self._sessions) == self._max_sessions:
                    self._sessions.popitem(last=False)
                signals = self._sessions[session_id] = _RecallSignals()
            self._sessions.move_to_end(session_id)
            if coverage is not None:
                signals.coverage = _blend(signals.coverage, coverage, self._alpha)
            if entropy is not None:
                signals.entropy = _blend(signals.entropy, entropy, self._alpha)

    def _bucket_for(self, total: int, signals: _RecallSignals | None) -> int | None:
        ratio = self._base_ratio
        if signals is not None:
            coverage, entropy = signals.coverage, signals.entropy
            if coverage is not None and coverage < self._min_coverage:
                ratio *= min(4.0, (self._min_coverage / max(0.1, coverage)) ** 1.5)
            if entropy is not None and entropy > self._max_entropy:
                ratio *= 1.5
        if ratio >= 1.0 or total > float_info.max:
            return None
        requested = max(self._min_topk, ceil(total * ratio))
        position = bisect_left(self._buckets, requested)
        if position < len(self._buckets) and self._buckets[position] < total:
            return self._buckets[position]
        return None

    def recommend_budget(
        self,
        session_id: str,
        *,
        total_committed_pages: int,
        is_compaction: bool = False,
        task_hint: str = "default",
    ) -> QuestBudgetDecisionV3:
        total = index(total_committed_pages)
        if total < 0:
            raise ValueError("total_committed_pages must be non-negative")
        with self._lock:
            signals = self._sessions.get(session_id)
            if signals is not None:
                self._sessions.move_to_end(session_id)
            if is_compaction:
                reason = "compaction_requires_full_attention"
            elif task_hint == "exhaustive_audit":
                reason = "exhaustive_task_hint"
            elif total < self._min_pages:
                reason = "below_sparse_page_threshold"
            else:
                bucket = self._bucket_for(total, signals)
                if bucket is not None:
                    skipped = total - bucket
                    savings = skipped / max(1, total)
                    self._sparse_decisions += 1
                    self._total_savings += savings
                    return QuestBudgetDecisionV3("quest_sparse", bucket, skipped, savings, "compiled_sparse_budget")
                reason = "widened_to_full_attention"
            self._full_decisions += 1
            return QuestBudgetDecisionV3("full_attention", total, 0, 0.0, reason)

    def close_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def stats(self) -> dict[str, Any]:
        """Snapshot counters and the per-decision mean, including full attention."""
        with self._lock:
            total = self._full_decisions + self._sparse_decisions
            return {
                "active_sessions": len(self._sessions),
                "full_attention_decisions": self._full_decisions,
                "quest_sparse_decisions": self._sparse_decisions,
                "average_hbm_bandwidth_savings_ratio": self._total_savings / total if total else 0.0,
            }
