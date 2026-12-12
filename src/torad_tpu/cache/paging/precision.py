# cython: annotation_typing=False
"""KV precision policy, Hysteresis quality guard, and v5p-8 HBM page-pool capacity planner."""

from __future__ import annotations

from dataclasses import dataclass
import math
from operator import index
from threading import Lock
from typing import Any


KV_PRECISION_MODES: tuple[str, ...] = ("int8", "int4", "hybrid_int4")
DEFAULT_NUM_GLOBAL_LAYERS: int = 8
DEFAULT_KV_HEADS_PER_CHIP: int = 2
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE as DEFAULT_PAGE_SIZE
DEFAULT_HEAD_DIM: int = 128
DEFAULT_HYBRID_NEAR_RING_SIZE: int = 2048
DEFAULT_MAX_SLOTS: int = 32
DEFAULT_PAGE_MULTIPLE: int = 64
DEFAULT_TARGET_CONTEXT_TOKENS: int = 262_144

_QOS_TIERS = ("critical", "interactive", "standard", "background")
_BULK_TIERS = ("standard", "background")
_LONG_CONTEXT_PAGES = 64
_RECOVERY_PASSES = 3


@dataclass(frozen=True)
class KVPrecisionDecisionV3:
    """Near-window count includes the sink; sink width is the configured reservation."""

    kv_mode: str
    int8_near_window_pages: int
    int8_sink_pages: int
    estimated_bytes_saved_ratio: float
    reason: str


@dataclass(frozen=True)
class GlobalKVPageCapacityProjectionV3:
    """Exact per-chip HBM3 global KV page-pool capacity projection matching `LiveTPUv3Engine`."""

    kv_mode: str
    hbm_budget_bytes: int
    usable_pool_bytes: int
    bytes_per_page: int
    hybrid_near_ring_bytes: int
    projected_pages: int
    projected_tokens: int
    int8_baseline_pages: int
    int8_baseline_tokens: int
    page_gain: int
    page_gain_ratio: float
    bytes_saved_per_page_ratio: float
    max_concurrent_sessions_at_context: int
    baseline_concurrent_sessions_at_context: int


@dataclass(frozen=True)
class QualityGuardHysteresisStateV3:
    """Snapshot of the quality canary hysteresis circuit breaker."""

    circuit_open: bool
    trip_min_cosine: float
    trip_max_kl: float
    recover_min_cosine: float
    recover_max_kl: float
    trip_consecutive_failures: int
    recovery_consecutive_passes: int
    current_failure_streak: int
    current_passing_streak: int
    total_canary_samples: int
    total_trips: int
    total_recoveries: int
    last_cosine_similarity: float | None
    last_kl_divergence: float | None


def _nonnegative_int(value: int, field: str) -> int:
    try:
        number = index(value)
    except TypeError:
        raise ValueError(f"{field} must be a nonnegative integer") from None
    if isinstance(value, bool) or number < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return number


def _positive_int(value: int, field: str) -> int:
    number = _nonnegative_int(value, field)
    if number <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return number


def _kv_mode_bytes_per_page(
    kv_mode: str,
    *,
    num_global_layers: int,
    h_kv: int,
    page_size: int,
    head_dim: int,
    has_dspark: bool,
    include_quest_bounds: bool,
) -> int:
    """Exact per-chip bytes per global KV page matching `compute_v3_hbm_kv_budget` 1:1."""
    kv_dtype_bytes = 1.0 if kv_mode == "int8" else (0.75 if kv_mode == "k8v4_for" else 0.5)
    kv_data_per_page = int(round(2 * num_global_layers * h_kv * page_size * head_dim * kv_dtype_bytes))
    sc_elems_per_page = int(page_size) if int(page_size) == 1024 else 8 * int(page_size)
    # Compact 1x (8, 128) bf16 native tile scales when page_size == 1024 (else 8-row aligned)
    kv_scales_per_page = 2 * num_global_layers * h_kv * sc_elems_per_page * 2
    v_means_per_page = (num_global_layers * h_kv * 8 * head_dim * 2) if kv_mode == "k8v4_for" else 0
    # DSpark Layer-2 INT8 global paged pool aligned 1:1 with GlobalKVPoolV3
    dspark_kv_per_page = (
        (2 * h_kv * page_size * head_dim + 2 * h_kv * sc_elems_per_page * 2)
        if has_dspark
        else 0
    )
    # Optional Quest per-page bf16 (k_min, k_max) bounding boxes
    quest_bounds_per_page = (2 * num_global_layers * h_kv * head_dim * 2) if include_quest_bounds else 0
    return kv_data_per_page + kv_scales_per_page + v_means_per_page + dspark_kv_per_page + quest_bounds_per_page


def _hybrid_near_ring_bytes(
    *,
    num_global_layers: int,
    max_slots: int,
    h_kv: int,
    head_dim: int,
    hybrid_near_ring_size: int,
) -> int:
    """Exact per-chip `hybrid_int4` 2048-token INT8 Near ring bytes matching `LiveTPUv3Engine`."""
    slot_table_size = max_slots + 1
    return (
        2 * num_global_layers * slot_table_size * h_kv * hybrid_near_ring_size * head_dim
        + 2 * num_global_layers * slot_table_size * h_kv * hybrid_near_ring_size * 2
        + slot_table_size * hybrid_near_ring_size * 4
    )


def _usable_pages_for_bytes(usable_bytes: int, bytes_per_page: int, page_multiple: int) -> int:
    if usable_bytes <= 0 or bytes_per_page <= 0:
        return 0
    # Reserve 1 slot for dummy sink page 0 (`page_pool_size = global_kv_pages + 1`).
    raw_usable = max(0, (usable_bytes // bytes_per_page) - 1)
    if raw_usable <= 0:
        return 0
    aligned = (raw_usable // page_multiple) * page_multiple
    return int(aligned) if aligned > 0 else int(raw_usable)


def project_global_pages(
    hbm_budget_bytes: int,
    kv_mode: str = "hybrid_int4",
    *,
    max_slots: int = DEFAULT_MAX_SLOTS,
    has_dspark: bool = True,
    num_global_layers: int = DEFAULT_NUM_GLOBAL_LAYERS,
    h_kv: int = DEFAULT_KV_HEADS_PER_CHIP,
    page_size: int = DEFAULT_PAGE_SIZE,
    head_dim: int = DEFAULT_HEAD_DIM,
    hybrid_near_ring_size: int = DEFAULT_HYBRID_NEAR_RING_SIZE,
    page_multiple: int = DEFAULT_PAGE_MULTIPLE,
    include_quest_bounds: bool = False,
    target_context_tokens: int = DEFAULT_TARGET_CONTEXT_TOKENS,
) -> GlobalKVPageCapacityProjectionV3:
    """Project global KV page-pool capacity and gain vs `int8` for a per-chip HBM byte budget.

    `hbm_budget_bytes` is the per-chip HBM3 budget available for the paged global KV pool
    (after model weights, SWA/ShortConv slot states, DSpark SWA state, and XLA scratch reserve).
    For `hybrid_int4`, the fixed per-slot 2048-token INT8 Near ring (`281,419,776` bytes at
    `max_slots=32`) is deducted from `hbm_budget_bytes` before dividing by per-page bytes.
    """
    budget = _nonnegative_int(hbm_budget_bytes, "hbm_budget_bytes")
    mode = str(kv_mode).strip().lower()
    if mode not in KV_PRECISION_MODES:
        raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected one of {KV_PRECISION_MODES}")
    slots = _positive_int(max_slots, "max_slots")
    n_layers = _positive_int(num_global_layers, "num_global_layers")
    n_kv = _positive_int(h_kv, "h_kv")
    p_size = _positive_int(page_size, "page_size")
    h_dim = _positive_int(head_dim, "head_dim")
    near_sz = _positive_int(hybrid_near_ring_size, "hybrid_near_ring_size")
    multiple = _positive_int(page_multiple, "page_multiple")
    ctx_tokens = _positive_int(target_context_tokens, "target_context_tokens")

    int8_bpp = _kv_mode_bytes_per_page(
        "int8",
        num_global_layers=n_layers,
        h_kv=n_kv,
        page_size=p_size,
        head_dim=h_dim,
        has_dspark=bool(has_dspark),
        include_quest_bounds=bool(include_quest_bounds),
    )
    mode_bpp = _kv_mode_bytes_per_page(
        mode,
        num_global_layers=n_layers,
        h_kv=n_kv,
        page_size=p_size,
        head_dim=h_dim,
        has_dspark=bool(has_dspark),
        include_quest_bounds=bool(include_quest_bounds),
    )
    near_bytes = (
        _hybrid_near_ring_bytes(
            num_global_layers=n_layers,
            max_slots=slots,
            h_kv=n_kv,
            head_dim=h_dim,
            hybrid_near_ring_size=near_sz,
        )
        if mode == "hybrid_int4"
        else 0
    )
    usable_bytes = max(0, budget - near_bytes)

    projected = _usable_pages_for_bytes(usable_bytes, mode_bpp, multiple)
    baseline = _usable_pages_for_bytes(budget, int8_bpp, multiple)
    page_gain = projected - baseline
    page_gain_ratio = (projected / baseline) if baseline > 0 else (1.0 if projected == 0 else 0.0)
    bytes_saved_ratio = max(0.0, 1.0 - (mode_bpp / int8_bpp)) if int8_bpp > 0 else 0.0

    pages_per_session = (ctx_tokens + p_size - 1) // p_size
    max_sessions = projected // pages_per_session if pages_per_session > 0 else 0
    base_sessions = baseline // pages_per_session if pages_per_session > 0 else 0

    return GlobalKVPageCapacityProjectionV3(
        kv_mode=mode,
        hbm_budget_bytes=budget,
        usable_pool_bytes=usable_bytes,
        bytes_per_page=mode_bpp,
        hybrid_near_ring_bytes=near_bytes,
        projected_pages=projected,
        projected_tokens=projected * p_size,
        int8_baseline_pages=baseline,
        int8_baseline_tokens=baseline * p_size,
        page_gain=page_gain,
        page_gain_ratio=page_gain_ratio,
        bytes_saved_per_page_ratio=bytes_saved_ratio,
        max_concurrent_sessions_at_context=max_sessions,
        baseline_concurrent_sessions_at_context=base_sessions,
    )


def compare_kv_mode_capacities(
    hbm_budget_bytes: int,
    **kwargs: Any,
) -> dict[str, GlobalKVPageCapacityProjectionV3]:
    """Return exact page-pool capacity projections for `int8`, `int4`, and `hybrid_int4`."""
    return {
        mode: project_global_pages(hbm_budget_bytes, mode, **kwargs)
        for mode in KV_PRECISION_MODES
    }


class HybridKVPrecisionRouterV3:
    """Use fleet-wide pressure hysteresis and quality guard hysteresis for per-turn decisions.

    Only the caller can act on a recommendation. The byte savings estimate
    covers the logical KV payload, not scales, allocator overhead or migration.
    Use `project_global_pages(...)` for exact per-chip HBM3 page-pool sizing.
    """

    def __init__(
        self,
        *,
        compress_enter_free_ratio: float = 0.35,
        compress_exit_free_ratio: float = 0.50,
        min_pages_for_int4: int = 16,
        int8_sink_pages: int = 2,
        base_int8_near_pages: int = 8,
        min_ab_cosine_similarity: float = 0.992,
        max_ab_kl_divergence: float = 0.03,
        recover_ab_cosine_similarity: float | None = None,
        recover_ab_kl_divergence: float | None = None,
        trip_consecutive_failures: int = 1,
        recovery_consecutive_passes: int = _RECOVERY_PASSES,
        require_initial_canary_pass: bool = False,
    ):
        if not 0 <= compress_enter_free_ratio < compress_exit_free_ratio <= 1:
            raise ValueError("pressure thresholds must satisfy 0 <= enter < exit <= 1")
        if not -1 <= min_ab_cosine_similarity <= 1:
            raise ValueError("min_ab_cosine_similarity must be between minus one and one")
        if not math.isfinite(max_ab_kl_divergence) or max_ab_kl_divergence < 0:
            raise ValueError("max_ab_kl_divergence must be finite and nonnegative")

        rec_cos = min_ab_cosine_similarity if recover_ab_cosine_similarity is None else float(recover_ab_cosine_similarity)
        rec_kl = max_ab_kl_divergence if recover_ab_kl_divergence is None else float(recover_ab_kl_divergence)
        if not math.isfinite(rec_cos) or not min_ab_cosine_similarity <= rec_cos <= 1.0:
            raise ValueError("recover_ab_cosine_similarity must be in [min_ab_cosine_similarity, 1.0]")
        if not math.isfinite(rec_kl) or not 0.0 <= rec_kl <= max_ab_kl_divergence:
            raise ValueError("recover_ab_kl_divergence must be in [0.0, max_ab_kl_divergence]")

        trip_fails = _positive_int(trip_consecutive_failures, "trip_consecutive_failures")
        rec_passes = _positive_int(recovery_consecutive_passes, "recovery_consecutive_passes")

        sink = _nonnegative_int(int8_sink_pages, "int8_sink_pages")
        if sink not in (1, 2):
            raise ValueError("int8_sink_pages must be one or two")
        self._sink = sink
        self._protected = sink + _nonnegative_int(base_int8_near_pages, "base_int8_near_pages")
        self._min_pages = _nonnegative_int(min_pages_for_int4, "min_pages_for_int4")
        self._enter = compress_enter_free_ratio
        self._exit = compress_exit_free_ratio
        self._critical_emergency = compress_enter_free_ratio * 0.5
        self._min_cosine = min_ab_cosine_similarity
        self._max_kl = max_ab_kl_divergence
        self._recover_cosine = rec_cos
        self._recover_kl = rec_kl
        self._trip_failures = trip_fails
        self._recovery_passes = rec_passes

        self._lock = Lock()
        self._pressure = False
        self._quality_open = bool(require_initial_canary_pass)
        self._consecutive_passing = 0
        self._consecutive_failing = 0
        self._total_canary_samples = 0
        self._total_trips = 0
        self._total_recoveries = 0
        self._last_cosine: float | None = None
        self._last_kl: float | None = None
        self._int8_decisions = 0
        self._hybrid_decisions = 0
        self._total_saved = 0.0

    def record_quality_canary(self, cosine_similarity: float, kl_divergence: float) -> bool:
        """Apply hysteresis quality guard: fail closed on invalid/poor samples; recover on fresh streak."""
        valid_sample = (
            not isinstance(cosine_similarity, bool)
            and not isinstance(kl_divergence, bool)
            and math.isfinite(cosine_similarity)
            and math.isfinite(kl_divergence)
            and -1.0 <= cosine_similarity <= 1.0
            and kl_divergence >= 0.0
        )
        passed_trip = valid_sample and cosine_similarity >= self._min_cosine and kl_divergence <= self._max_kl
        passed_recover = valid_sample and cosine_similarity >= self._recover_cosine and kl_divergence <= self._recover_kl

        with self._lock:
            self._total_canary_samples += 1
            self._last_cosine = float(cosine_similarity) if valid_sample else None
            self._last_kl = float(kl_divergence) if valid_sample else None

            if not valid_sample:
                # Non-finite or out-of-range telemetry ALWAYS trips immediately (fail closed).
                if not self._quality_open:
                    self._total_trips += 1
                self._quality_open = True
                self._consecutive_passing = 0
                self._consecutive_failing += 1
            elif self._quality_open:
                if passed_recover:
                    self._consecutive_passing += 1
                    self._consecutive_failing = 0
                    if self._consecutive_passing >= self._recovery_passes:
                        self._quality_open = False
                        self._consecutive_passing = 0
                        self._total_recoveries += 1
                else:
                    self._consecutive_passing = 0
                    if not passed_trip:
                        self._consecutive_failing += 1
            else:
                if passed_trip:
                    self._consecutive_failing = 0
                else:
                    self._consecutive_failing += 1
                    self._consecutive_passing = 0
                    if self._consecutive_failing >= self._trip_failures:
                        self._quality_open = True
                        self._total_trips += 1

            return not self._quality_open

    def quality_guard_state(self) -> QualityGuardHysteresisStateV3:
        """Return an immutable snapshot of the hysteresis quality guard state."""
        with self._lock:
            return QualityGuardHysteresisStateV3(
                circuit_open=self._quality_open,
                trip_min_cosine=self._min_cosine,
                trip_max_kl=self._max_kl,
                recover_min_cosine=self._recover_cosine,
                recover_max_kl=self._recover_kl,
                trip_consecutive_failures=self._trip_failures,
                recovery_consecutive_passes=self._recovery_passes,
                current_failure_streak=self._consecutive_failing,
                current_passing_streak=self._consecutive_passing,
                total_canary_samples=self._total_canary_samples,
                total_trips=self._total_trips,
                total_recoveries=self._total_recoveries,
                last_cosine_similarity=self._last_cosine,
                last_kl_divergence=self._last_kl,
            )

    def project_global_pages(
        self,
        hbm_budget_bytes: int,
        kv_mode: str = "hybrid_int4",
        **kwargs: Any,
    ) -> GlobalKVPageCapacityProjectionV3:
        """Project global KV page-pool capacity and gain vs `int8` under multi-agent concurrency."""
        return project_global_pages(hbm_budget_bytes, kv_mode, **kwargs)

    def select_precision(
        self,
        *,
        prompt_tokens: int,
        page_size: int = 1024,
        free_hbm_ratio: float,
        qos_tier: str = "interactive",
        is_compaction: bool = False,
        task_sensitivity: str = "normal",
    ) -> KVPrecisionDecisionV3:
        tokens = _nonnegative_int(prompt_tokens, "prompt_tokens")
        size = _nonnegative_int(page_size, "page_size")
        if not size:
            raise ValueError("page_size must be positive")
        if not 0 <= free_hbm_ratio <= 1:
            raise ValueError("free_hbm_ratio must be in [0, 1]")
        if qos_tier not in _QOS_TIERS:
            raise ValueError("unknown qos_tier")
        pages = (tokens + size - 1) // size

        with self._lock:
            if free_hbm_ratio <= self._enter:
                self._pressure = True
            elif free_hbm_ratio >= self._exit:
                self._pressure = False

            hybrid = False
            if self._quality_open:
                reason = "quality_canary_circuit_open"
            elif is_compaction:
                reason = "compaction_protected_int8"
            elif task_sensitivity == "high_precision":
                reason = "task_sensitivity_protected_int8"
            elif pages <= self._protected or pages < self._min_pages:
                reason = "short_context_int8"
            elif self._pressure and (qos_tier != "critical" or free_hbm_ratio <= self._critical_emergency):
                hybrid = True
                reason = "emergency_hbm_pressure" if qos_tier == "critical" else "hbm_pressure"
            elif pages >= _LONG_CONTEXT_PAGES and qos_tier in _BULK_TIERS:
                hybrid = True
                reason = "long_context_tier_policy"
            else:
                reason = "ample_hbm_headroom"

            if not hybrid:
                self._int8_decisions += 1
                return KVPrecisionDecisionV3("int8", pages, self._sink, 0.0, reason)

            saved = 0.5 * ((pages - self._protected) / pages)
            self._hybrid_decisions += 1
            self._total_saved += saved
            return KVPrecisionDecisionV3("hybrid_int4", self._protected, self._sink, saved, reason)

    def stats(self) -> dict[str, Any]:
        """Return a fleet snapshot; INT8 decisions count as zero savings."""
        with self._lock:
            count = self._int8_decisions + self._hybrid_decisions
            return {
                "pressure_latch_active": self._pressure,
                "quality_circuit_open": self._quality_open,
                "int8_decisions": self._int8_decisions,
                "hybrid_int4_decisions": self._hybrid_decisions,
                "avg_estimated_bytes_saved_ratio": self._total_saved / count if count else 0.0,
                "quality_canary_samples": self._total_canary_samples,
                "quality_trips": self._total_trips,
                "quality_recoveries": self._total_recoveries,
                "quality_consecutive_passing": self._consecutive_passing,
            }


__all__ = [
    "DEFAULT_HEAD_DIM",
    "DEFAULT_HYBRID_NEAR_RING_SIZE",
    "DEFAULT_KV_HEADS_PER_CHIP",
    "DEFAULT_MAX_SLOTS",
    "DEFAULT_NUM_GLOBAL_LAYERS",
    "DEFAULT_PAGE_MULTIPLE",
    "DEFAULT_PAGE_SIZE",
    "DEFAULT_TARGET_CONTEXT_TOKENS",
    "GlobalKVPageCapacityProjectionV3",
    "HybridKVPrecisionRouterV3",
    "KVPrecisionDecisionV3",
    "KV_PRECISION_MODES",
    "QualityGuardHysteresisStateV3",
    "compare_kv_mode_capacities",
    "project_global_pages",
]
