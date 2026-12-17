# cython: annotation_typing=False
"""Host-side HiSparse + Quest far-KV budget policy with session-local temporal & recall telemetry."""

from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import ceil, isfinite
from operator import index
from sys import float_info
from threading import Lock
from typing import Any


COMPILED_QUEST_PAGE_BUCKETS: tuple[int, ...] = (16, 32, 64, 96, 128, 192, 256, 320)
DEFAULT_QUEST_MIN_CONTEXT_TOKENS: int = 65_536
DEFAULT_HISPARSE_OVERLAP_THRESHOLD: float = 0.75
DEFAULT_ITL_SQUEEZE_MIN_BATCH: int = 12
DEFAULT_ITL_SQUEEZE_MIN_CONTEXT_TOKENS: int = 131_072
DEFAULT_ITL_SQUEEZE_FACTOR: float = 0.50
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE as DEFAULT_PAGE_SIZE
# Peak retrieval sensitivity global layers in Inkling 2 Small (0-indexed among the 8 global layers).
DEFAULT_CRITICAL_RETRIEVAL_GLOBAL_LAYERS: tuple[int, ...] = (2, 3, 4)


@dataclass(frozen=True)
class QuestBudgetDecisionV3:
    """Selection, HiSparse temporal hot-set metadata, and estimated fraction of reads avoided."""

    mode: str
    effective_top_k_pages: int
    pages_skipped: int
    hbm_bandwidth_savings_ratio: float
    reason: str
    temporal_jaccard_overlap: float | None = None
    sticky_hot_pages: tuple[int, ...] = ()
    sticky_promoted: bool = False
    itl_squeezed: bool = False


@dataclass(frozen=True)
class HiSparseHotSetSnapshotV3:
    """Per-session HiSparse temporal working-set state after observing top-k pages."""

    session_id: str
    step_count: int
    temporal_jaccard_overlap: float | None
    temporal_jaccard_ewma: float | None
    sticky_promoted: bool
    sticky_hot_pages: tuple[int, ...]
    sticky_hit_streak: int


@dataclass
class _RecallSignals:
    coverage: float | None = None
    entropy: float | None = None
    prev_topk_pages: tuple[int, ...] = ()
    last_temporal_jaccard_overlap: float | None = None
    temporal_jaccard_ewma: float | None = None
    sticky_hot_pages: tuple[int, ...] = ()
    sticky_active: bool = False
    sticky_hit_streak: int = 0
    page_streaks: dict[int, int] = field(default_factory=dict)
    temporal_steps: int = 0


def _observed_metric(value: float, name: str, *, maximum: float = float("inf")) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and in [0, {maximum:g}]")
    normalized = float(value)
    if not isfinite(normalized) or not 0 <= normalized <= maximum:
        raise ValueError(f"{name} must be finite and in [0, {maximum:g}]")
    return normalized


def _nonnegative_int(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative integer")
    number = index(value)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _normalize_page_ids(pages: Sequence[int]) -> tuple[int, ...]:
    seen: set[int] = set()
    ordered: list[int] = []
    for raw in pages:
        pid = _nonnegative_int(raw, "topk_pages element")
        if pid not in seen:
            seen.add(pid)
            ordered.append(pid)
    return tuple(ordered)


def _blend(previous: float | None, sample: float, alpha: float) -> float:
    return sample if previous is None else previous + alpha * (sample - previous)


class AdaptiveQuestBudgetCalibratorV3:
    """HiSparse temporal hot-set tracker + Quest compiled-bucket budget calibrator.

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
        min_context_tokens: int = DEFAULT_QUEST_MIN_CONTEXT_TOKENS,
        page_size: int = DEFAULT_PAGE_SIZE,
        hot_set_overlap_threshold: float = DEFAULT_HISPARSE_OVERLAP_THRESHOLD,
        critical_retrieval_layers: Sequence[int] = DEFAULT_CRITICAL_RETRIEVAL_GLOBAL_LAYERS,
        itl_squeeze_min_batch: int = DEFAULT_ITL_SQUEEZE_MIN_BATCH,
        itl_squeeze_min_context_tokens: int = DEFAULT_ITL_SQUEEZE_MIN_CONTEXT_TOKENS,
        itl_squeeze_factor: float = DEFAULT_ITL_SQUEEZE_FACTOR,
    ) -> None:
        self._buckets = tuple(sorted({index(bucket) for bucket in compiled_buckets}))
        if self._buckets and self._buckets[0] <= 0:
            raise ValueError("compiled_buckets must contain positive page counts")
        self._min_pages = _nonnegative_int(min_pages_for_sparse, "min_pages_for_sparse")
        self._min_topk = _nonnegative_int(min_topk_pages, "min_topk_pages")
        self._max_sessions = _nonnegative_int(max_sessions, "max_sessions")
        if self._min_topk <= 0 or self._max_sessions <= 0:
            raise ValueError("invalid page thresholds or session limit")
        self._base_ratio = _observed_metric(base_sparsity_ratio, "base_sparsity_ratio", maximum=1.0)
        self._min_coverage = _observed_metric(min_score_mass_coverage, "min_score_mass_coverage", maximum=1.0)
        self._max_entropy = _observed_metric(high_entropy_nats_threshold, "high_entropy_nats_threshold")
        self._alpha = _observed_metric(ewma_alpha, "ewma_alpha", maximum=1.0)
        if self._alpha == 0:
            raise ValueError("ewma_alpha must be positive")

        self._min_context_tokens = _nonnegative_int(min_context_tokens, "min_context_tokens")
        self._page_size = _nonnegative_int(page_size, "page_size")
        if self._page_size <= 0:
            raise ValueError("page_size must be positive")
        self._hot_overlap_threshold = _observed_metric(
            hot_set_overlap_threshold, "hot_set_overlap_threshold", maximum=1.0
        )
        self._critical_layers = frozenset(
            _nonnegative_int(layer, "critical_retrieval_layers element")
            for layer in critical_retrieval_layers
        )
        self._itl_squeeze_min_batch = _nonnegative_int(itl_squeeze_min_batch, "itl_squeeze_min_batch")
        if self._itl_squeeze_min_batch <= 0:
            raise ValueError("itl_squeeze_min_batch must be positive")
        self._itl_squeeze_min_context_tokens = _nonnegative_int(
            itl_squeeze_min_context_tokens, "itl_squeeze_min_context_tokens"
        )
        self._itl_squeeze_factor = _observed_metric(itl_squeeze_factor, "itl_squeeze_factor", maximum=1.0)
        if self._itl_squeeze_factor == 0:
            raise ValueError("itl_squeeze_factor must be positive")

        self._lock = Lock()
        self._sessions: OrderedDict[str, _RecallSignals] = OrderedDict()
        self._full_decisions = 0
        self._sparse_decisions = 0
        self._total_savings = 0.0
        # HiSparse temporal & policy telemetry counters
        self._hisparse_events = 0
        self._temporal_overlap_count = 0
        self._temporal_overlap_sum = 0.0
        self._sticky_promotions = 0
        self._critical_layer_fallbacks = 0
        self._short_context_fallbacks = 0
        self._itl_squeeze_decisions = 0

    def _get_or_create_session_locked(self, session_id: str) -> _RecallSignals:
        signals = self._sessions.get(session_id)
        if signals is None:
            if len(self._sessions) == self._max_sessions:
                self._sessions.popitem(last=False)
            signals = self._sessions[session_id] = _RecallSignals()
        self._sessions.move_to_end(session_id)
        return signals

    def _update_temporal_topk_locked(
        self,
        session_id: str,
        signals: _RecallSignals,
        curr_pages: tuple[int, ...],
    ) -> HiSparseHotSetSnapshotV3:
        signals.temporal_steps += 1
        self._hisparse_events += 1
        curr_set = set(curr_pages)
        new_streaks = {pid: signals.page_streaks.get(pid, 0) + 1 for pid in curr_set}

        overlap: float | None = None
        if signals.prev_topk_pages:
            prev_set = set(signals.prev_topk_pages)
            inter = prev_set & curr_set
            union = prev_set | curr_set
            overlap = (len(inter) / len(union)) if union else 0.0
            signals.last_temporal_jaccard_overlap = overlap
            signals.temporal_jaccard_ewma = _blend(signals.temporal_jaccard_ewma, overlap, self._alpha)
            self._temporal_overlap_count += 1
            self._temporal_overlap_sum += overlap

            if overlap >= self._hot_overlap_threshold and inter:
                signals.sticky_active = True
                signals.sticky_hit_streak += 1
                # Rank promoted hot pages by persistence streak (descending), then ascending page ID.
                promoted = sorted(inter, key=lambda pid: (-new_streaks[pid], pid))
                signals.sticky_hot_pages = tuple(promoted)
                self._sticky_promotions += 1
            else:
                signals.sticky_active = False
                signals.sticky_hit_streak = 0
                signals.sticky_hot_pages = ()
        else:
            signals.sticky_active = False
            signals.sticky_hit_streak = 0
            signals.sticky_hot_pages = ()

        signals.prev_topk_pages = curr_pages
        signals.page_streaks = new_streaks
        return HiSparseHotSetSnapshotV3(
            session_id=session_id,
            step_count=signals.temporal_steps,
            temporal_jaccard_overlap=overlap,
            temporal_jaccard_ewma=signals.temporal_jaccard_ewma,
            sticky_promoted=signals.sticky_active,
            sticky_hot_pages=signals.sticky_hot_pages,
            sticky_hit_streak=signals.sticky_hit_streak,
        )

    def observe_temporal_topk(
        self,
        session_id: str,
        topk_pages: Sequence[int],
    ) -> HiSparseHotSetSnapshotV3:
        """Record a decode step's selected top-k pages and update HiSparse hot-set reuse state."""
        normalized = _normalize_page_ids(topk_pages)
        with self._lock:
            signals = self._get_or_create_session_locked(session_id)
            return self._update_temporal_topk_locked(session_id, signals, normalized)

    def get_session_hot_set(self, session_id: str) -> HiSparseHotSetSnapshotV3 | None:
        """Return the current HiSparse temporal working-set snapshot for `session_id`, if tracked."""
        with self._lock:
            signals = self._sessions.get(session_id)
            if signals is None:
                return None
            return HiSparseHotSetSnapshotV3(
                session_id=session_id,
                step_count=signals.temporal_steps,
                temporal_jaccard_overlap=signals.last_temporal_jaccard_overlap,
                temporal_jaccard_ewma=signals.temporal_jaccard_ewma,
                sticky_promoted=signals.sticky_active,
                sticky_hot_pages=signals.sticky_hot_pages,
                sticky_hit_streak=signals.sticky_hit_streak,
            )

    def observe_step_recall_proxy(
        self,
        session_id: str,
        *,
        topk_score_mass_coverage: float | None = None,
        output_entropy_nats: float | None = None,
        topk_pages: Sequence[int] | None = None,
    ) -> None:
        """Update each observed signal independently; missing values do not decay it."""
        coverage = (
            None
            if topk_score_mass_coverage is None
            else _observed_metric(topk_score_mass_coverage, "topk_score_mass_coverage", maximum=1.0)
        )
        entropy = (
            None
            if output_entropy_nats is None
            else _observed_metric(output_entropy_nats, "output_entropy_nats")
        )
        pages = None if topk_pages is None else _normalize_page_ids(topk_pages)
        if coverage is None and entropy is None and pages is None:
            return
        with self._lock:
            signals = self._get_or_create_session_locked(session_id)
            if coverage is not None:
                signals.coverage = _blend(signals.coverage, coverage, self._alpha)
            if entropy is not None:
                signals.entropy = _blend(signals.entropy, entropy, self._alpha)
            if pages is not None:
                self._update_temporal_topk_locked(session_id, signals, pages)

    def _bucket_for(
        self,
        total: int,
        signals: _RecallSignals | None,
        *,
        itl_squeeze: bool = False,
        active_batch: int = 1,
    ) -> tuple[int | None, bool]:
        ratio = self._base_ratio
        recall_degraded = False
        if signals is not None:
            coverage, entropy = signals.coverage, signals.entropy
            if coverage is not None and coverage < self._min_coverage:
                ratio *= min(4.0, (self._min_coverage / max(0.1, coverage)) ** 1.5)
                recall_degraded = True
            if entropy is not None and entropy > self._max_entropy:
                ratio *= 1.5
                recall_degraded = True

        itl_applied = False
        if itl_squeeze and not recall_degraded:
            squeeze = self._itl_squeeze_factor
            if active_batch >= 2 * self._itl_squeeze_min_batch:
                squeeze = max(0.35, squeeze * 0.85)
            ratio *= squeeze
            itl_applied = True

        if ratio >= 1.0 or total > float_info.max:
            return None, False
        requested = max(self._min_topk, ceil(total * ratio))
        position = bisect_left(self._buckets, requested)
        if position < len(self._buckets) and self._buckets[position] < total:
            return self._buckets[position], itl_applied
        return None, False

    def recommend_budget(
        self,
        session_id: str,
        *,
        total_committed_pages: int,
        is_compaction: bool = False,
        task_hint: str = "default",
        context_tokens: int | None = None,
        active_batch: int = 1,
        layer_idx: int | None = None,
        is_critical_layer: bool = False,
    ) -> QuestBudgetDecisionV3:
        total = _nonnegative_int(total_committed_pages, "total_committed_pages")
        batch = _nonnegative_int(active_batch, "active_batch")
        if batch <= 0:
            raise ValueError("active_batch must be positive")
        ctx_tokens = None if context_tokens is None else _nonnegative_int(context_tokens, "context_tokens")
        l_idx = None if layer_idx is None else _nonnegative_int(layer_idx, "layer_idx")

        with self._lock:
            signals = self._sessions.get(session_id)
            if signals is not None:
                self._sessions.move_to_end(session_id)

            overlap = signals.last_temporal_jaccard_overlap if signals is not None else None
            sticky_active = bool(signals is not None and signals.sticky_active and signals.sticky_hot_pages)

            if is_compaction:
                reason = "compaction_requires_full_attention"
            elif task_hint == "exhaustive_audit":
                reason = "exhaustive_task_hint"
            elif is_critical_layer or (l_idx is not None and l_idx in self._critical_layers):
                reason = "critical_retrieval_layer_dense_fallback"
                self._critical_layer_fallbacks += 1
                self._hisparse_events += 1
            elif ctx_tokens is not None and ctx_tokens < self._min_context_tokens:
                reason = "below_min_context_tokens"
                self._short_context_fallbacks += 1
                self._hisparse_events += 1
            elif total < self._min_pages:
                reason = "below_sparse_page_threshold"
            else:
                eff_tokens = (
                    ctx_tokens
                    if ctx_tokens is not None
                    else (total * self._page_size if total <= float_info.max else 0)
                )
                itl_squeeze = (
                    batch >= self._itl_squeeze_min_batch
                    and eff_tokens >= self._itl_squeeze_min_context_tokens
                )
                bucket, itl_applied = self._bucket_for(
                    total,
                    signals,
                    itl_squeeze=itl_squeeze,
                    active_batch=batch,
                )
                if bucket is not None:
                    skipped = total - bucket
                    savings = skipped / max(1, total)
                    self._sparse_decisions += 1
                    self._total_savings += savings
                    sticky_pages = signals.sticky_hot_pages[:bucket] if (sticky_active and signals is not None) else ()
                    if itl_applied:
                        self._itl_squeeze_decisions += 1
                        self._hisparse_events += 1
                    if itl_applied and sticky_active:
                        sparse_reason = "hisparse_sticky_itl_squeeze"
                    elif itl_applied:
                        sparse_reason = "itl_squeeze_sparse_budget"
                    elif sticky_active:
                        sparse_reason = "hisparse_sticky_hot_set"
                    else:
                        sparse_reason = "compiled_sparse_budget"
                    return QuestBudgetDecisionV3(
                        "quest_sparse",
                        bucket,
                        skipped,
                        savings,
                        sparse_reason,
                        temporal_jaccard_overlap=overlap,
                        sticky_hot_pages=sticky_pages,
                        sticky_promoted=sticky_active,
                        itl_squeezed=itl_applied,
                    )
                reason = "widened_to_full_attention"

            self._full_decisions += 1
            return QuestBudgetDecisionV3(
                "full_attention",
                total,
                0,
                0.0,
                reason,
                temporal_jaccard_overlap=overlap,
            )

    def close_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def _hisparse_stats_locked(self) -> dict[str, Any]:
        return {
            "temporal_observations": self._temporal_overlap_count,
            "average_temporal_jaccard_overlap": (
                self._temporal_overlap_sum / self._temporal_overlap_count
                if self._temporal_overlap_count
                else 0.0
            ),
            "sticky_hot_set_promotions": self._sticky_promotions,
            "active_sticky_sessions": sum(1 for s in self._sessions.values() if s.sticky_active),
            "critical_layer_dense_fallbacks": self._critical_layer_fallbacks,
            "short_context_dense_fallbacks": self._short_context_fallbacks,
            "itl_squeeze_decisions": self._itl_squeeze_decisions,
        }

    def hisparse_stats(self) -> dict[str, Any]:
        """Return HiSparse temporal hot-set, critical-layer bypass, and ITL-squeeze telemetry."""
        with self._lock:
            return self._hisparse_stats_locked()

    def stats(self) -> dict[str, Any]:
        """Snapshot counters and the per-decision mean, including full attention."""
        with self._lock:
            total = self._full_decisions + self._sparse_decisions
            snapshot: dict[str, Any] = {
                "active_sessions": len(self._sessions),
                "full_attention_decisions": self._full_decisions,
                "quest_sparse_decisions": self._sparse_decisions,
                "average_hbm_bandwidth_savings_ratio": self._total_savings / total if total else 0.0,
            }
            if self._hisparse_events > 0:
                snapshot["hisparse"] = self._hisparse_stats_locked()
            return snapshot


QuestPageBudgetCalibrator = AdaptiveQuestBudgetCalibratorV3

__all__ = [
    "AdaptiveQuestBudgetCalibratorV3",
    "COMPILED_QUEST_PAGE_BUCKETS",
    "DEFAULT_CRITICAL_RETRIEVAL_GLOBAL_LAYERS",
    "DEFAULT_HISPARSE_OVERLAP_THRESHOLD",
    "DEFAULT_ITL_SQUEEZE_FACTOR",
    "DEFAULT_ITL_SQUEEZE_MIN_BATCH",
    "DEFAULT_ITL_SQUEEZE_MIN_CONTEXT_TOKENS",
    "DEFAULT_PAGE_SIZE",
    "DEFAULT_QUEST_MIN_CONTEXT_TOKENS",
    "HiSparseHotSetSnapshotV3",
    "QuestBudgetDecisionV3",
    "QuestPageBudgetCalibrator",
]
