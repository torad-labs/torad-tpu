# cython: annotation_typing=False
"""Stage-by-stage canary promotion from caller-provided health evidence."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from operator import index
from threading import Lock
import time
from typing import Any


@dataclass(frozen=True)
class CanaryRampStageSpecV3:
    name: str
    traffic_weight: float
    min_samples: int
    min_bake_s: float


@dataclass(frozen=True)
class CanaryControllerDecisionV3:
    """On a transition, elapsed time and samples describe the stage being left."""

    previous_stage: str
    current_stage: str
    traffic_weight: float
    action: str
    reason: str
    elapsed_in_stage_s: float
    samples_in_stage: int


DEFAULT_RAMP_STAGES: tuple[CanaryRampStageSpecV3, ...] = (
    CanaryRampStageSpecV3("shadow_0pct", 0.0, 32, 60.0),
    CanaryRampStageSpecV3("canary_5pct", 0.05, 64, 120.0),
    CanaryRampStageSpecV3("canary_25pct", 0.25, 128, 180.0),
    CanaryRampStageSpecV3("canary_50pct", 0.50, 256, 300.0),
    CanaryRampStageSpecV3("promoted_100pct", 1.0, 0, 0.0),
)
_ROLLED_BACK = "rolled_back"


class ClosedLoopCanaryRolloutControllerV3:
    """Choose traffic weights from stage-local samples and a monotonic bake clock.

    The caller scopes samples to the current stage and applies the returned
    traffic weight. Health can veto any stage, including full promotion.
    Rollback is sticky until an operator resets the rollout.
    """

    def __init__(
        self,
        stages: Sequence[CanaryRampStageSpecV3] = DEFAULT_RAMP_STAGES,
        *,
        max_error_rate: float = 0.01,
        max_ttft_p99_ratio: float = 1.25,
        min_greedy_match_rate: float = 0.98,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._stages = tuple(stages)
        names = {_ROLLED_BACK}
        previous_weight = -1.0
        for stage in self._stages:
            if not isinstance(stage.name, str) or not stage.name.strip() or stage.name in names:
                raise ValueError("stage names must be non-empty, distinct, and not rolled_back")
            if not 0 <= stage.traffic_weight <= 1 or not previous_weight < stage.traffic_weight:
                raise ValueError("traffic weights must be strictly ascending in [0, 1]")
            if index(stage.min_samples) < 0 or not isfinite(stage.min_bake_s) or stage.min_bake_s < 0:
                raise ValueError("stage sample and bake requirements must be non-negative and finite")
            names.add(stage.name)
            previous_weight = stage.traffic_weight
        if previous_weight != 1.0:
            raise ValueError("the final rollout stage must send 100% traffic")
        if not 0 <= max_error_rate <= 1 or not 0 <= min_greedy_match_rate <= 1:
            raise ValueError("error and greedy match thresholds must lie in [0, 1]")
        if not isfinite(max_ttft_p99_ratio) or max_ttft_p99_ratio <= 0:
            raise ValueError("max_ttft_p99_ratio must be finite and positive")

        self._max_error_rate = max_error_rate
        self._max_ttft_ratio = max_ttft_p99_ratio
        self._min_greedy_rate = min_greedy_match_rate
        self._clock = clock
        self._lock = Lock()
        self._stage: int | None = 0
        self._entered_at = self._clock()
        self._samples = 0
        self._last_reason = "rollout_initialized"
        self._counts = dict.fromkeys(("holds", "advances", "rollbacks", "completed_ticks", "resets"), 0)

    def _breach(
        self, error_rate: float, ttft_p99_ratio: float,
        greedy_match_rate: float, numerical_canary_healthy: bool,
    ) -> str | None:
        if not numerical_canary_healthy:
            return "numerical_canary_unhealthy"
        # Closed intervals reject unusable telemetry (NaN, infinity, or
        # rates outside their physical range) rather than treating it as safe.
        if not 0 <= error_rate <= self._max_error_rate:
            return "error_rate_breach"
        if not 0 <= ttft_p99_ratio <= self._max_ttft_ratio:
            return "ttft_p99_regression"
        if not self._min_greedy_rate <= greedy_match_rate <= 1:
            return "greedy_divergence"
        return None

    def _enter(self, stage: int | None, now: float) -> None:
        self._stage = stage
        self._entered_at = now
        self._samples = 0

    def evaluate_tick(
        self,
        *,
        samples_in_stage: int,
        error_rate: float,
        ttft_p99_ratio: float,
        greedy_match_rate: float = 1.0,
        numerical_canary_healthy: bool = True,
    ) -> CanaryControllerDecisionV3:
        """Evaluate rollback before either promotion gate, including at 100%."""
        if isinstance(samples_in_stage, bool):
            raise ValueError("samples_in_stage must be non-negative")
        samples = index(samples_in_stage)
        if samples < 0:
            raise ValueError("samples_in_stage must be non-negative")
        with self._lock:
            now = self._clock()
            elapsed = max(0.0, now - self._entered_at)
            current = self._stage
            if current is None:
                return CanaryControllerDecisionV3(
                    _ROLLED_BACK, _ROLLED_BACK, 0.0, "rollback", "already_rolled_back", elapsed, 0,
                )
            stage = self._stages[current]
            breach = self._breach(error_rate, ttft_p99_ratio, greedy_match_rate, numerical_canary_healthy)
            if breach is not None:
                self._enter(None, now)
                self._last_reason = breach
                self._counts["rollbacks"] += 1
                return CanaryControllerDecisionV3(
                    stage.name, _ROLLED_BACK, 0.0, "rollback", breach, elapsed, samples,
                )

            self._samples = samples
            if current == len(self._stages) - 1:
                action, reason = "completed", "rollout_promoted"
                destination = stage
                self._counts["completed_ticks"] += 1
            elif elapsed >= stage.min_bake_s and samples >= stage.min_samples:
                action, reason = "advance", "stage_gates_passed"
                destination = self._stages[current + 1]
                self._enter(current + 1, now)
                self._counts["advances"] += 1
            else:
                action, reason = "hold", "awaiting_bake_or_samples"
                destination = stage
                self._counts["holds"] += 1

            self._last_reason = reason
            return CanaryControllerDecisionV3(
                stage.name, destination.name, destination.traffic_weight,
                action, reason, elapsed, samples,
            )

    def reset_rollout(self) -> None:
        """Return to the first stage with fresh bake time and sample evidence."""
        with self._lock:
            self._enter(0, self._clock())
            self._last_reason = "operator_reset"
            self._counts["resets"] += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            stage = self._stages[self._stage] if self._stage is not None else None
            return {
                "current_stage": stage.name if stage is not None else _ROLLED_BACK,
                "traffic_weight": stage.traffic_weight if stage is not None else 0.0,
                "stage_entered_at": self._entered_at,
                "elapsed_in_stage_s": max(0.0, self._clock() - self._entered_at),
                "samples_in_stage": self._samples,
                "last_reason": self._last_reason,
                **self._counts,
            }


CanaryRolloutControllerV3 = ClosedLoopCanaryRolloutControllerV3
