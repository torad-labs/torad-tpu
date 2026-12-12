"""Host-side Quest scheduling for Inkling 2 Small's global attention layers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from threading import Lock
from typing import Any, Optional, Sequence

import numpy as np

INKLING2_GLOBAL_LAYER_IDS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)
_NUM_GLOBAL_LAYERS = len(INKLING2_GLOBAL_LAYER_IDS)
_MIN_LAYER_PAGES = 4

# Preserve the proposed relative sensitivities while making their mean one.
_RAW_PYRAMID_SENSITIVITY = (0.75, 0.95, 1.30, 1.40, 1.35, 1.20, 0.90, 0.65)
DEFAULT_PYRAMID_SENSITIVITY_WEIGHTS: tuple[float, ...] = tuple(
    weight * _NUM_GLOBAL_LAYERS / sum(_RAW_PYRAMID_SENSITIVITY)
    for weight in _RAW_PYRAMID_SENSITIVITY
)


@dataclass(frozen=True)
class LayerQuestSchedule:
    """A page budget per global layer, in model order. None means dense attention."""

    mode: str
    mean_top_k_pages: Optional[int]
    per_layer_top_k_pages: tuple[Optional[int], ...]
    pinned_sink_pages: int
    pinned_recent_pages: int
    estimated_bandwidth_saving_ratio: float


def calibrate_layer_retrieval_weights(
    far_attn_mass_by_layer: Sequence[float] | np.ndarray,
    *,
    min_weight: float = 0.5,
    max_weight: float = 2.0,
    prior_blend: float = 0.25,
) -> tuple[float, ...]:
    """Blend normalized far-attention mass with the prior and keep unit mean."""
    mass = np.asarray(far_attn_mass_by_layer, dtype=np.float64)
    if mass.shape != (_NUM_GLOBAL_LAYERS,) or not np.all(np.isfinite(mass)):
        raise ValueError(f"expected {_NUM_GLOBAL_LAYERS} finite far-attention masses")
    if not (0 <= min_weight <= 1 <= max_weight and math.isfinite(max_weight)):
        raise ValueError("weight bounds must be finite, non-negative, and contain 1")
    if not 0 <= prior_blend <= 1:
        raise ValueError("prior_blend must be between 0 and 1")

    prior = np.asarray(DEFAULT_PYRAMID_SENSITIVITY_WEIGHTS)
    mass = np.maximum(mass, 0)
    peak = mass.max()
    if peak > 0:
        empirical = mass / peak
        empirical /= empirical.mean()
        ratios = (1 - prior_blend) * empirical + prior_blend * prior
    else:
        ratios = prior

    # Redistribute the deficit (or excess) over available room in the same
    # direction for each layer. This preserves order without crossing a bound.
    upper = min(max_weight, _NUM_GLOBAL_LAYERS)
    weights = np.clip(ratios, min_weight, upper)
    correction = _NUM_GLOBAL_LAYERS - weights.sum()
    if correction != 0:
        room = (upper if correction > 0 else min_weight) - weights
        weights += room * (correction / room.sum())
    return tuple(np.clip(weights, min_weight, upper).tolist())


def allocate_integer_layer_budgets(
    mean_top_k: int,
    weights: Sequence[float],
    *,
    max_available_pages: int,
    min_pages_per_layer: int = 4,
) -> tuple[int, ...]:
    """Apportion an exact total using bounded quotas and Hamilton rounding.

    Ties in remainder favor higher weight, then lower layer index. If there
    are fewer pages than the requested minimum, all layers use all pages.
    """
    weights = tuple(float(weight) for weight in weights)
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("layer weights must be finite and non-negative")
    if min_pages_per_layer < 0 or max_available_pages < 0:
        raise ValueError("page limits must be non-negative")

    count = len(weights)
    floor = min(min_pages_per_layer, max_available_pages)
    mean = min(max_available_pages, max(floor, mean_top_k))
    if not count or mean in (floor, max_available_pages):
        return (mean,) * count

    # Float ratios have power-of-two denominators. Using shared integer units
    # makes quota floors, remainder ties, and the final page count exact.
    ratios = [weight.as_integer_ratio() for weight in weights]
    denominator = max(den for _, den in ratios)
    units = [num * (denominator // den) for num, den in ratios]
    remaining = mean * count
    active = list(range(count))
    budgets = [0] * count
    while active:
        divisor = sum(units[i] for i in active)
        if divisor:
            numerators = [remaining * units[i] for i in active]
        else:
            divisor = len(active)
            numerators = [remaining] * divisor
        low, high = floor * divisor, max_available_pages * divisor
        bounded = [min(high, max(low, value)) for value in numerators]
        total = sum(bounded)
        target = remaining * divisor
        if total == target:
            remainders = []
            for i, numerator in zip(active, bounded):
                budgets[i], fraction = divmod(numerator, divisor)
                remainders.append((fraction, units[i], -i))
            extras = remaining - sum(budgets[i] for i in active)
            if extras:
                for _, _, neg_i in sorted(remainders, reverse=True)[:extras]:
                    budgets[-neg_i] += 1
            break

        # If clamping over-spent, the final scale must shrink, so quotas
        # already below the floor stay there. The converse applies to caps.
        next_active = []
        for i, numerator in zip(active, numerators):
            if total > target and numerator < low:
                budgets[i] = floor
                remaining -= floor
            elif total < target and numerator > high:
                budgets[i] = max_available_pages
                remaining -= max_available_pages
            else:
                next_active.append(i)
        active = next_active
    return tuple(budgets)


class LayerAdaptiveQuestControllerV3:
    """Choose global KV budgets from sequence length, live ITL, and batch size."""

    def __init__(
        self,
        base_top_k_pages: int = 16,
        min_top_k_pages: int = 6,
        max_top_k_pages: int = 64,
        dense_below_tokens: int = 16_384,
        pinned_sink_pages: int = 1,
        pinned_recent_pages: int = 2,
        page_size: int = 1024,
        itl_slo_ms: float = 250.0,
        layer_weights: Optional[Sequence[float]] = None,
    ) -> None:
        if not (
            base_top_k_pages > 0
            and 0 < min_top_k_pages <= max_top_k_pages
            and max_top_k_pages >= _MIN_LAYER_PAGES
        ):
            raise ValueError("invalid top-K page limits")
        if page_size <= 0 or min(dense_below_tokens, pinned_sink_pages, pinned_recent_pages) < 0:
            raise ValueError("page size must be positive and token and pin counts non-negative")
        if not math.isfinite(itl_slo_ms) or itl_slo_ms <= 0:
            raise ValueError("ITL SLO must be finite and positive")
        weights = (
            DEFAULT_PYRAMID_SENSITIVITY_WEIGHTS
            if layer_weights is None
            else tuple(float(weight) for weight in layer_weights)
        )
        if len(weights) != _NUM_GLOBAL_LAYERS or any(
            not math.isfinite(weight) or weight < 0 for weight in weights
        ):
            raise ValueError(f"expected {_NUM_GLOBAL_LAYERS} finite, non-negative layer weights")

        self.base_top_k_pages = base_top_k_pages
        self.min_top_k_pages = min_top_k_pages
        self.max_top_k_pages = max_top_k_pages
        self.dense_below_tokens = dense_below_tokens
        self.pinned_sink_pages = pinned_sink_pages
        self.pinned_recent_pages = pinned_recent_pages
        self.page_size = page_size
        self.itl_slo_ms = itl_slo_ms
        self.layer_weights = weights
        self._lock = Lock()
        self._counts = dict.fromkeys(
            (
                "schedules_issued",
                "dense_short_count",
                "dense_critical_count",
                "adaptive_quest_count",
                "itl_squeeze_count",
                "quality_boost_count",
            ),
            0,
        )

    def update_calibration(self, far_attn_mass_by_layer: Sequence[float]) -> tuple[float, ...]:
        weights = calibrate_layer_retrieval_weights(far_attn_mass_by_layer)
        with self._lock:
            self.layer_weights = weights
        return weights

    def recommend_schedule(
        self,
        *,
        max_seq_len: int,
        active_batch_size: int = 1,
        p95_itl_ms: float = 0.0,
        hbm_free_ratio: float = 0.5,
        is_critical_turn: bool = False,
    ) -> LayerQuestSchedule:
        """Recommend budgets for the batch's longest logical page inventory.

        The policy uses ITL and batch size as feedback; HBM free ratio does not
        affect the budget because allocation occupancy is not read bandwidth.
        """
        total_pages = (max_seq_len + self.page_size - 1) // self.page_size
        with self._lock:
            mean_top_k = None
            per_layer = (None,) * _NUM_GLOBAL_LAYERS
            saving = 0.0
            if is_critical_turn:
                mode = "dense_critical"
            elif max_seq_len <= self.dense_below_tokens or total_pages <= self.min_top_k_pages:
                mode = "dense_short"
            else:
                mode = "adaptive_quest"
                mean_top_k = self.base_top_k_pages
                if p95_itl_ms > 0.85 * self.itl_slo_ms or active_batch_size >= 16:
                    mean_top_k = mean_top_k * 3 // 4
                    self._counts["itl_squeeze_count"] += 1
                elif active_batch_size <= 2 and 0 <= p95_itl_ms < 0.40 * self.itl_slo_ms:
                    mean_top_k = mean_top_k * 3 // 2
                    self._counts["quality_boost_count"] += 1
                mean_top_k = min(
                    self.max_top_k_pages,
                    total_pages,
                    max(self.min_top_k_pages, _MIN_LAYER_PAGES, mean_top_k),
                )
                budgets = allocate_integer_layer_budgets(
                    mean_top_k,
                    self.layer_weights,
                    max_available_pages=total_pages,
                    min_pages_per_layer=min(_MIN_LAYER_PAGES, total_pages),
                )
                per_layer = tuple(k if k < total_pages else None for k in budgets)
                saving = max(0.0, 1.0 - sum(budgets) / (_NUM_GLOBAL_LAYERS * total_pages))
            self._counts["schedules_issued"] += 1
            self._counts[f"{mode}_count"] += 1
        return LayerQuestSchedule(
            mode, mean_top_k, per_layer, self.pinned_sink_pages, self.pinned_recent_pages, saving
        )

    def select_adaptive_pages_numpy(
        self,
        q_min_max_scores: np.ndarray,
        schedule: LayerQuestSchedule,
        *,
        seq_len: int,
    ) -> list[np.ndarray]:
        """Reference selector; pins count toward K and take precedence over it.

        Scores may include padding after the sequence's last logical page.
        Equal far-page scores favor the lower logical index.
        """
        if seq_len < 0:
            raise ValueError("sequence length must be non-negative")
        num_pages = (seq_len + self.page_size - 1) // self.page_size
        scores = np.asarray(q_min_max_scores)
        if (
            scores.ndim != 2
            or scores.shape[0] != _NUM_GLOBAL_LAYERS
            or scores.shape[1] < num_pages
            or len(schedule.per_layer_top_k_pages) != _NUM_GLOBAL_LAYERS
        ):
            raise ValueError("expected scores and budgets for every global layer and logical page")

        pages = np.arange(num_pages, dtype=np.int32)
        sink_end = min(schedule.pinned_sink_pages, num_pages)
        recent_start = max(sink_end, num_pages - schedule.pinned_recent_pages)
        far = pages[sink_end:recent_start]
        pinned = num_pages - len(far)
        selected = []
        for i, k in enumerate(schedule.per_layer_top_k_pages):
            if k is None or k >= num_pages:
                selected.append(pages.copy())
                continue
            take = max(0, k - pinned)
            ranked = np.argsort(-scores[i, sink_end:recent_start], kind="stable")[:take]
            selected.append(
                np.concatenate((pages[:sink_end], np.sort(far[ranked]), pages[recent_start:]))
            )
        return selected

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {**self._counts, "layer_weights": self.layer_weights}
