"""Choose a KV precision policy without changing page residency or storage."""

from __future__ import annotations

from dataclasses import dataclass
import math
from operator import index
from threading import Lock
from typing import Any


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


def _nonnegative_int(value: int, field: str) -> int:
    try:
        number = index(value)
    except TypeError:
        raise ValueError(f"{field} must be a nonnegative integer") from None
    if isinstance(value, bool) or number < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return number


class HybridKVPrecisionRouterV3:
    """Use fleet-wide hysteresis and quality state for per-turn decisions.

    Only the caller can act on a recommendation. The byte savings estimate
    covers the logical KV payload, not scales, allocator overhead or migration.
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
    ):
        if not 0 <= compress_enter_free_ratio < compress_exit_free_ratio <= 1:
            raise ValueError("pressure thresholds must satisfy 0 <= enter < exit <= 1")
        if not -1 <= min_ab_cosine_similarity <= 1:
            raise ValueError("min_ab_cosine_similarity must be between minus one and one")
        if not math.isfinite(max_ab_kl_divergence) or max_ab_kl_divergence < 0:
            raise ValueError("max_ab_kl_divergence must be finite and nonnegative")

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

        self._lock = Lock()
        self._pressure = False
        self._quality_open = False
        self._consecutive_passing = 0
        self._int8_decisions = 0
        self._hybrid_decisions = 0
        self._total_saved = 0.0

    def record_quality_canary(self, cosine_similarity: float, kl_divergence: float) -> bool:
        """Fail closed on poor/invalid samples; three fresh passes restore eligibility."""
        passed = self._min_cosine <= cosine_similarity <= 1 and 0 <= kl_divergence <= self._max_kl
        with self._lock:
            if not passed:
                self._quality_open = True
                self._consecutive_passing = 0
            elif self._quality_open:
                self._consecutive_passing += 1
                if self._consecutive_passing == _RECOVERY_PASSES:
                    self._quality_open = False
                    self._consecutive_passing = 0
            return not self._quality_open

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
            }
