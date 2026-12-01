"""Watermark policy for HBM pages, host memory and mappings, and NVMe KV."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import sys
from threading import Lock
import time
from typing import Any


PRESSURE_STATES: tuple[str, ...] = ("normal", "elevated", "high", "critical")
_AXES = ("hbm", "host_cache", "host_ram", "vma", "nvme")
_PARK_TTL_FACTORS = (1.0, 0.5, 0.2, 0.05)


@dataclass(frozen=True)
class MemoryTelemetrySample:
    hbm_used_pages: int
    hbm_total_pages: int
    host_kv_used_bytes: int
    host_kv_max_bytes: int
    snapshot_used_bytes: int
    snapshot_max_bytes: int
    host_mem_available_bytes: int | None = None
    host_mem_total_bytes: int | None = None
    vma_count: int | None = None
    max_map_count: int | None = None
    nvme_used_bytes: int = 0
    nvme_max_bytes: int = 0


def probe_linux_host_memory_and_vmas() -> dict[str, int | None]:
    """Read kernel RAM headroom and the calling process's map count, if available."""
    fields: dict[str, int | None] = {
        "host_mem_total_bytes": None,
        "host_mem_available_bytes": None,
        "vma_count": None,
        "max_map_count": None,
    }
    if not sys.platform.startswith("linux"):
        return fields

    mem_keys = {"MemTotal:": "host_mem_total_bytes", "MemAvailable:": "host_mem_available_bytes"}
    try:
        with open("/proc/meminfo", encoding="ascii", errors="replace") as meminfo:
            for line in meminfo:
                parts = line.split()
                if len(parts) == 3 and parts[0] in mem_keys and parts[2] == "kB":
                    try:
                        fields[mem_keys[parts[0]]] = int(parts[1]) * 1024
                    except ValueError:
                        continue
                    if all(fields[key] is not None for key in mem_keys.values()):
                        break
    except OSError:
        pass
    try:
        with open("/proc/sys/vm/max_map_count", encoding="ascii") as limit:
            fields["max_map_count"] = int(limit.read())
    except (OSError, ValueError):
        pass
    try:
        with open("/proc/self/maps", "rb") as maps:
            fields["vma_count"] = sum(1 for _ in maps)
    except OSError:
        pass
    return fields


@dataclass(frozen=True)
class GovernorDirectiveV3:
    state: str
    dominant_axis: str
    peak_utilization: float
    effective_max_batch_size: int
    proactive_hbm_evict_pages: int
    proactive_host_demote_bytes: int
    shorten_park_ttl_factor: float
    force_compact_snapshots: bool
    shed_background_tasks: bool
    trigger_live_preemption: bool
    vma_pressure_warning: bool


def _known(value: int | None) -> bool:
    return value is not None and math.isfinite(value)


def _ratio(used: int | None, capacity: int | None) -> float:
    if not _known(used) or not _known(capacity) or capacity <= 0:
        return 0.0
    return max(0, used) / capacity


def _excess(used: int, capacity: int, target: Fraction) -> int:
    if not _known(used) or not _known(capacity) or capacity <= 0:
        return 0
    return max(0, used - capacity * target.numerator // target.denominator)


class UnifiedMemoryPressureGovernorV3:
    """Use the busiest resource to set pressure; reclaim only over target."""

    def __init__(
        self,
        *,
        base_max_batch_size: int = 32,
        min_batch_size: int = 2,
        elevated_watermark: float = 0.70,
        high_watermark: float = 0.85,
        critical_watermark: float = 0.94,
        hysteresis_band: float = 0.05,
        min_host_avail_gib: float = 8.0,
    ):
        if not 1 <= min_batch_size <= base_max_batch_size:
            raise ValueError("batch sizes must satisfy 1 <= min <= base")
        if not 0 < elevated_watermark < high_watermark < critical_watermark <= 1:
            raise ValueError("watermarks must increase in (0, 1]")
        if not 0 <= hysteresis_band < elevated_watermark:
            raise ValueError("hysteresis band must be nonnegative and below the first watermark")
        if not math.isfinite(min_host_avail_gib) or min_host_avail_gib < 0:
            raise ValueError("minimum available host RAM must be finite and nonnegative")

        self._watermarks = (0.0, elevated_watermark, high_watermark, critical_watermark)
        # Preserve exact decimal boundaries for comparisons and whole-page/byte targets.
        marks = tuple(Fraction(str(value)) for value in self._watermarks)
        band = Fraction(str(hysteresis_band))
        self._exit_watermarks = tuple(float(mark - band) for mark in marks)
        self._batch_limits = (
            base_max_batch_size, base_max_batch_size,
            max(min_batch_size, base_max_batch_size // 2), min_batch_size,
        )
        self._targets = (marks[1], marks[1] - band)
        # Hitting the host reserve is critical even on a machine with a small RAM total.
        reserve_scaled = Fraction(str(min_host_avail_gib)) * (1024**3) * marks[3]
        self._reserve_scaled = float(reserve_scaled)
        self._target_available = tuple(math.ceil(reserve_scaled / target) for target in self._targets)
        self._lock = Lock()
        self._level = 0
        self._dominant_axis = _AXES[0]
        self._peak_utilization = 0.0
        self._evaluations = 0
        self._transitions = 0

    @property
    def current_state(self) -> str:
        with self._lock:
            return PRESSURE_STATES[self._level]

    def evaluate(self, sample: MemoryTelemetrySample) -> GovernorDirectiveV3:
        """Enter at a watermark and leave only below that level's exit watermark."""
        available = sample.host_mem_available_bytes
        total = sample.host_mem_total_bytes
        host_ram = 0.0
        if _known(available) and available >= 0:
            if _known(total) and total > 0:
                host_ram = _ratio(total - available, total)
            if self._reserve_scaled:
                reserve_pressure = min(1.0, self._reserve_scaled / available) if available else 1.0
                host_ram = max(host_ram, reserve_pressure)
        ratios = (
            _ratio(sample.hbm_used_pages, sample.hbm_total_pages),
            # A large free KV budget must not mask exhausted snapshot storage (or vice versa).
            max(_ratio(sample.host_kv_used_bytes, sample.host_kv_max_bytes),
                _ratio(sample.snapshot_used_bytes, sample.snapshot_max_bytes)),
            host_ram,
            _ratio(sample.vma_count, sample.max_map_count),
            _ratio(sample.nvme_used_bytes, sample.nvme_max_bytes),
        )
        peak = max(ratios)
        axis = _AXES[ratios.index(peak)]
        with self._lock:
            level = self._level
            if level < 3 and peak >= self._watermarks[level + 1]:
                while level < 3 and peak >= self._watermarks[level + 1]:
                    level += 1
            else:
                while level > 0 and peak < self._exit_watermarks[level]:
                    level -= 1
            self._transitions += int(level != self._level)
            self._level = level
            self._dominant_axis = axis
            self._peak_utilization = peak
            self._evaluations += 1

        hbm_evict = host_demote = 0
        if level >= 2:
            target = self._targets[level - 2]
            hbm_evict = _excess(sample.hbm_used_pages, sample.hbm_total_pages, target)
            host_demote = _excess(sample.host_kv_used_bytes, sample.host_kv_max_bytes, target)
            if _known(available) and available >= 0:
                free_target = self._target_available[level - 2]
                if _known(total) and total > 0:
                    free_target = max(free_target, total - total * target.numerator // target.denominator)
                # Only movable KV counts here; snapshots use the compaction directive.
                host_demote = min(max(0, sample.host_kv_used_bytes) if _known(sample.host_kv_used_bytes) else 0,
                                  max(host_demote, free_target - available))

        return GovernorDirectiveV3(
            state=PRESSURE_STATES[level],
            dominant_axis=axis,
            peak_utilization=peak,
            effective_max_batch_size=self._batch_limits[level],
            proactive_hbm_evict_pages=hbm_evict,
            proactive_host_demote_bytes=host_demote,
            shorten_park_ttl_factor=_PARK_TTL_FACTORS[level],
            force_compact_snapshots=level >= 1,
            shed_background_tasks=level >= 2,
            trigger_live_preemption=level == 3 and ratios[0] >= self._watermarks[3],
            vma_pressure_warning=ratios[3] >= self._watermarks[2],
        )

    def apply_directive(
        self,
        directive: GovernorDirectiveV3,
        *,
        prefix_cache: Any = None,
        tiered_kv: Any = None,
        now: float | None = None,
    ) -> dict[str, int]:
        """Run cache maintenance, returning actual counts, not requested targets.

        The serving adapter must return the physical IDs from its `evict_pages` hook
        to the engine's free list before handing them back here; this method only
        counts them. Pass `now` in the cache's clock domain when using a custom clock.
        The tiered sweep can reclaim only TTL-eligible entries, not an exact byte target.
        """
        expired = reclaimed = 0
        tier_counts: dict[str, int] = {}
        if directive.shorten_park_ttl_factor < 1.0:
            expire = getattr(prefix_cache, "expire_parked", None)
            if expire is not None:
                park_now = now
                ttl = getattr(prefix_cache, "park_ttl_s", None)
                if ttl is not None:
                    # Advance only the expiry clock; leave the shared TTL and tier clock alone.
                    park_now = (time.monotonic() if now is None else now) + ttl * (
                        1 - directive.shorten_park_ttl_factor
                    )
                expired = expire(park_now)
        if directive.proactive_hbm_evict_pages > 0:
            evict = getattr(prefix_cache, "evict_pages", None)
            if evict is not None:
                reclaimed = len(evict(directive.proactive_hbm_evict_pages))
        if directive.proactive_host_demote_bytes > 0 or (
            directive.shed_background_tasks and directive.dominant_axis == "nvme"
        ):
            sweep = getattr(tiered_kv, "sweep_ttls", None)
            if sweep is not None:
                tier_counts = sweep(now)
        return {
            "expired_parked": expired,
            "reclaimed_hbm_pages": reclaimed,
            "demoted_to_host": tier_counts.get("demoted", 0),
            "evicted_from_host": tier_counts.get("evicted", 0),
            "evicted_from_nvme": tier_counts.get("nvme_evicted", 0),
        }

    def stats(self) -> dict[str, Any]:
        """Take one consistent snapshot of the governor's policy state."""
        with self._lock:
            return {
                "current_state": PRESSURE_STATES[self._level],
                "dominant_axis": self._dominant_axis,
                "peak_utilization": self._peak_utilization,
                "evaluations": self._evaluations,
                "transitions": self._transitions,
            }
