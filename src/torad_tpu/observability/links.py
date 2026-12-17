# cython: annotation_typing=False
"""Identify shape-local latency tails and persistent chip skew from step telemetry."""

from __future__ import annotations

import math
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from numbers import Integral
from sys import float_info
from threading import Lock
from typing import Any, Callable, Sequence


_MODES = {"plain", "dspark", "prefill"}
_MAD_SIGMA = 1.4826
_MIN_STEP_MS = 1e-6


@dataclass(frozen=True)
class ShapeStepSample:
    batch_bucket: int
    page_bucket: int
    mode: str
    step_ms: float
    per_chip_step_ms: tuple[float, ...] | None = None
    per_chip_hbm_bytes: tuple[int, ...] | None = None


@dataclass(frozen=True)
class GrayFailureVerdictV3:
    status: str
    recommended_action: str
    suspected_straggler_chip: int | None
    p99_over_median_ratio: float
    chip_skew_ratio: float
    consecutive_anomalous_windows: int
    reason: str


_WARMING = GrayFailureVerdictV3("healthy", "none", None, 1.0, 1.0, 0, "waiting_for_shape_baseline")
_ACTION_SEVERITY = {"none": 0, "degrade_ici_wire_int8": 1, "shed_batch_cap": 1, "cordon_gray_failure": 2}


def _int_at_least(name: str, value: int, minimum: int) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _positive_ms(value: float, name: str, *, minimum: float = 0.0) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and greater than {minimum:g}") from exc
    if isinstance(value, bool) or not math.isfinite(normalized) or normalized <= minimum:
        raise ValueError(f"{name} must be finite and greater than {minimum:g}")
    return normalized


def _median(values: Sequence[int | float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    upper = ordered[middle]
    if len(ordered) % 2:
        return float(upper)
    lower = ordered[middle - 1]
    return lower + (upper - lower) / 2


def _finite_ratio(numerator: float, denominator: float) -> float:
    return min(numerator / denominator, float_info.max)


def _chip_signal(
    values: Sequence[int | float], threshold: float,
) -> tuple[int | None, float]:
    if len(values) < 2:
        return None, 1.0
    chip = max(range(len(values)), key=values.__getitem__)
    peak = values[chip]
    peers = [value for index, value in enumerate(values) if index != chip]
    reference = _median(peers)
    # No peer baseline (e.g. uninitialized HBM counters) is not skew evidence.
    ratio = _finite_ratio(peak, reference) if reference > 0 else 1.0
    return (chip if ratio >= threshold and peak not in peers else None), ratio


@dataclass
class _DominanceRun:
    chip: int | None = None
    samples: int = 0
    start: int = 0

    def update(self, chip: int | None, revision: int) -> None:
        if chip is not None and chip == self.chip:
            self.samples += 1
        else:
            self.chip = chip
            self.samples = int(chip is not None)
            self.start = revision


@dataclass(frozen=True)
class _Reading:
    ms: float
    timing_skew: float
    hbm_skew: float


@dataclass(frozen=True)
class _ShapeMetrics:
    median_ms: float
    mad_ms: float
    p99_ms: float
    tail_ratio: float
    outliers: int
    timing_skew: float
    hbm_skew: float


@dataclass
class _Bucket:
    readings: deque[_Reading]
    timing: _DominanceRun = field(default_factory=_DominanceRun)
    memory: _DominanceRun = field(default_factory=_DominanceRun)
    revision: int = 0
    evaluated_revision: int = 0
    last_observed_at: float = 0.0
    verdict: GrayFailureVerdictV3 = _WARMING


class ICIStragglerAndJitterMonitorV3:
    """Advisory monitor; no replica, wire-mode, or batch changes are made here.

    Warm shapes are evaluated independently against their sliding median and
    MAD. A single tail observation cannot justify a mitigation. A hardware
    cordon needs a run of timing dominance by the same chip, with fresh
    observations between votes. Missing chip timings break that run. Polling
    frequency does not affect the decision.
    """

    def __init__(
        self, *, num_chips: int = 4, window_size: int = 64, min_baseline_samples: int = 12,
        jitter_p99_over_median_threshold: float = 2.5, straggler_chip_skew_threshold: float = 1.25,
        sustain_windows_for_cordon: int = 3, max_shapes: int = 64,
        stale_shape_ttl_s: float = 300.0, clock: Callable[[], float] = time.monotonic,
    ):
        self._num_chips = _int_at_least("num_chips", num_chips, 1)
        self._window_size = _int_at_least("window_size", window_size, 2)
        self._min_samples = _int_at_least("min_baseline_samples", min_baseline_samples, 1)
        if self._min_samples > self._window_size:
            raise ValueError("min_baseline_samples cannot exceed window_size")
        self._jitter_threshold = _positive_ms(jitter_p99_over_median_threshold, "jitter threshold")
        self._skew_threshold = _positive_ms(straggler_chip_skew_threshold, "chip skew threshold")
        if self._jitter_threshold <= 1 or self._skew_threshold <= 1:
            raise ValueError("jitter and chip skew ratios must exceed one")
        self._sustain = _int_at_least("sustain_windows_for_cordon", sustain_windows_for_cordon, 1)
        self._capacity = _int_at_least("max_shapes", max_shapes, 1)
        self._stale_ttl = _positive_ms(stale_shape_ttl_s, "stale_shape_ttl_s")
        self._clock = clock
        # A vote needs fresh timings across at least an eighth of a full
        # window, with a four-step minimum for small windows.
        self._vote_stride = max(4, (self._window_size + 7) // 8)
        self._lock = Lock()
        self._buckets: OrderedDict[tuple[int, int, str], _Bucket] = OrderedDict()
        self._observed_total = 0

    def _expire_locked(self, now: float) -> None:
        while self._buckets:
            oldest = next(iter(self._buckets.values()))
            if now - oldest.last_observed_at < self._stale_ttl:
                break
            self._buckets.popitem(last=False)

    def observe_step(self, sample: ShapeStepSample) -> None:
        duration = _positive_ms(sample.step_ms, "step_ms", minimum=_MIN_STEP_MS)
        batch = _int_at_least("batch_bucket", sample.batch_bucket, 1)
        page = _int_at_least("page_bucket", sample.page_bucket, 0)
        if sample.mode not in _MODES:
            raise ValueError("mode must be plain, dspark, or prefill")

        times = sample.per_chip_step_ms
        memory = sample.per_chip_hbm_bytes
        if times is not None and len(times) != self._num_chips:
            raise ValueError("per_chip_step_ms must contain one timing per chip")
        if memory is not None and len(memory) != self._num_chips:
            raise ValueError("per_chip_hbm_bytes must contain one byte count per chip")
        timing_chip, timing_skew = _chip_signal(
            () if times is None else tuple(
                _positive_ms(value, "per-chip step time", minimum=_MIN_STEP_MS) for value in times
            ),
            self._skew_threshold,
        )
        memory_chip, hbm_skew = _chip_signal(
            () if memory is None else tuple(_int_at_least("per-chip HBM bytes", value, 0) for value in memory),
            self._skew_threshold,
        )

        key = batch, page, sample.mode
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) == self._capacity:
                    self._buckets.popitem(last=False)
                bucket = self._buckets[key] = _Bucket(deque(maxlen=self._window_size))
            self._buckets.move_to_end(key)
            bucket.last_observed_at = now
            bucket.revision += 1
            bucket.readings.append(_Reading(duration, timing_skew, hbm_skew))
            bucket.timing.update(timing_chip, bucket.revision)
            bucket.memory.update(memory_chip, bucket.revision)
            self._observed_total += 1

    def _metrics(self, bucket: _Bucket) -> _ShapeMetrics:
        ordered = sorted(reading.ms for reading in bucket.readings)
        p50 = _median(ordered)
        mad = _median([abs(value - p50) for value in ordered])
        p99 = ordered[(99 * len(ordered) - 1) // 100]  # nearest rank
        # Require both a material ratio and separation from ordinary variation.
        cutoff = max(p50 * self._jitter_threshold, p50 + 3 * _MAD_SIGMA * mad)
        return _ShapeMetrics(
            p50, mad, p99, _finite_ratio(p99, p50), sum(value >= cutoff for value in ordered),
            max(reading.timing_skew for reading in bucket.readings),
            max(reading.hbm_skew for reading in bucket.readings),
        )

    def _evaluate_bucket(
        self, bucket: _Bucket, metrics: _ShapeMetrics | None = None,
    ) -> GrayFailureVerdictV3:
        if bucket.revision == bucket.evaluated_revision or len(bucket.readings) < self._min_samples:
            return bucket.verdict
        if metrics is None:
            metrics = self._metrics(bucket)
        # Two observations are the minimum; a busy window needs at least
        # five percent in order to recommend a change based on its tail.
        quorum = max(2, (len(bucket.readings) + 19) // 20)
        tail_high = metrics.tail_ratio >= self._jitter_threshold
        repeated_spikes = tail_high and metrics.outliers >= quorum
        timing = bucket.timing
        memory = bucket.memory

        status, action, chip, consecutive = "healthy", "none", None, 0
        reason = "shape_within_jitter_and_timing_limits"
        if timing.samples >= quorum:
            chip = timing.chip
            first_vote = max(self._min_samples, timing.start + quorum - 1)
            consecutive = 1 + (bucket.revision - first_vote) // self._vote_stride
            if consecutive >= self._sustain:
                status, action, reason = "chip_straggler_gray_failure", "cordon_gray_failure", "sustained_slow_chip"
            else:
                status, reason = "transient_jitter", "waiting_for_sustained_chip_dominance"
        elif repeated_spikes:
            consecutive = 1
            if memory.samples >= quorum:
                status, action, reason = "transient_jitter", "shed_batch_cap", "repeated_latency_spikes_with_hbm_skew"
            else:
                status = "ici_bandwidth_degraded"
                action = "degrade_ici_wire_int8"
                reason = "repeated_latency_spikes_without_a_persistent_slow_chip"
        elif tail_high or metrics.timing_skew >= self._skew_threshold:
            status, reason = "transient_jitter", "isolated_spike_or_insufficient_chip_evidence"

        bucket.evaluated_revision = bucket.revision
        bucket.verdict = GrayFailureVerdictV3(
            status, action, chip, metrics.tail_ratio, max(metrics.timing_skew, metrics.hbm_skew),
            consecutive, reason,
        )
        return bucket.verdict

    def evaluate_shape(self, batch_bucket: int, page_bucket: int, mode: str) -> GrayFailureVerdictV3:
        """Read one fresh shape's verdict without casting a hysteresis vote."""
        with self._lock:
            self._expire_locked(self._clock())
            bucket = self._buckets.get((batch_bucket, page_bucket, mode))
            return _WARMING if bucket is None else self._evaluate_bucket(bucket)

    def evaluate(self) -> GrayFailureVerdictV3:
        """Return the most actionable warmed bucket without mixing shape baselines."""
        with self._lock:
            self._expire_locked(self._clock())
            verdicts = [
                self._evaluate_bucket(bucket) for bucket in self._buckets.values()
                if len(bucket.readings) >= self._min_samples
            ]
            return max(verdicts, default=_WARMING, key=lambda verdict: (
                _ACTION_SEVERITY[verdict.recommended_action], verdict.suspected_straggler_chip is not None,
                verdict.status != "healthy", verdict.consecutive_anomalous_windows,
                verdict.p99_over_median_ratio, verdict.chip_skew_ratio,
            ))

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._observed_total = 0

    def stats(self) -> dict[str, Any]:
        """Return detached telemetry without casting hysteresis votes."""
        with self._lock:
            self._expire_locked(self._clock())
            buckets = {}
            for (batch, page, mode), bucket in self._buckets.items():
                metrics = self._metrics(bucket)
                buckets[f"{batch}:{page}:{mode}"] = {
                    "samples": len(bucket.readings),
                    "warmed": len(bucket.readings) >= self._min_samples,
                    "median_ms": metrics.median_ms,
                    "mad_ms": metrics.mad_ms,
                    "p99_ms": metrics.p99_ms,
                    "p99_over_median_ratio": metrics.tail_ratio,
                    "jitter_outliers": metrics.outliers,
                    "timing_skew_ratio": metrics.timing_skew,
                    "hbm_skew_ratio": metrics.hbm_skew,
                    "timing_dominant_chip": bucket.timing.chip,
                    "timing_dominance_streak": bucket.timing.samples,
                    "hbm_dominant_chip": bucket.memory.chip,
                    "hbm_dominance_streak": bucket.memory.samples,
                    "consecutive_anomalous_windows": self._evaluate_bucket(bucket, metrics).consecutive_anomalous_windows,
                }
            return {"observed_total": self._observed_total, "buckets": buckets}
