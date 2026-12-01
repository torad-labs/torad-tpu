"""Exercise memory pressure policy without TPU hardware."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from io import BytesIO, StringIO
from unittest.mock import Mock, call

import pytest

from models.inkling2_small.serving import memory_pressure_governor as pressure
from models.inkling2_small.serving.memory_pressure_governor import (
    PRESSURE_STATES,
    MemoryTelemetrySample,
    UnifiedMemoryPressureGovernorV3,
    probe_linux_host_memory_and_vmas,
)


GIB = 1024**3
IDLE = MemoryTelemetrySample(0, 100, 0, 1000, 0, 100)


@pytest.mark.parametrize(
    ("pages", "state", "batch", "ttl", "compact", "shed", "preempt"),
    [
        (69, "normal", 32, 1.0, False, False, False),
        (70, "elevated", 32, 0.5, True, False, False),
        (85, "high", 16, 0.2, True, True, False),
        (94, "critical", 2, 0.05, True, True, True),
    ],
)
def test_each_hbm_watermark_enables_its_own_controls(
    pages, state, batch, ttl, compact, shed, preempt
):
    directive = UnifiedMemoryPressureGovernorV3().evaluate(replace(IDLE, hbm_used_pages=pages))
    assert directive.state == state
    assert directive.effective_max_batch_size == batch
    assert directive.shorten_park_ttl_factor == ttl
    assert directive.force_compact_snapshots is compact
    assert directive.shed_background_tasks is shed
    assert directive.trigger_live_preemption is preempt
    if not shed:
        assert directive.proactive_hbm_evict_pages == directive.proactive_host_demote_bytes == 0


def test_hysteresis_holds_at_each_exit_boundary_and_allows_multi_level_recovery():
    governor = UnifiedMemoryPressureGovernorV3()
    assert PRESSURE_STATES == ("normal", "elevated", "high", "critical")
    sequence = [
        (94, "critical"), (89, "critical"), (88, "high"),
        (80, "high"), (79, "elevated"), (65, "elevated"), (64, "normal"),
        (95, "critical"), (0, "normal"),
    ]
    assert [
        governor.evaluate(replace(IDLE, hbm_used_pages=used)).state for used, _ in sequence
    ] == [state for _, state in sequence]


def test_default_and_custom_batch_limits_respect_the_minimum():
    governor = UnifiedMemoryPressureGovernorV3(base_max_batch_size=5, min_batch_size=3)
    assert governor.evaluate(replace(IDLE, hbm_used_pages=85)).effective_max_batch_size == 3


@pytest.mark.parametrize(
    ("metrics", "axis", "ratio"),
    [
        ({"host_kv_used_bytes": 950}, "host_cache", 0.95),
        ({"snapshot_used_bytes": 95}, "host_cache", 0.95),
        ({"host_mem_available_bytes": 10 * GIB, "host_mem_total_bytes": 200 * GIB}, "host_ram", 0.95),
        ({"vma_count": 95, "max_map_count": 100}, "vma", 0.95),
        ({"nvme_used_bytes": 950, "nvme_max_bytes": 1000}, "nvme", 0.95),
    ],
)
def test_any_saturated_axis_can_drive_critical_without_live_preemption(metrics, axis, ratio):
    directive = UnifiedMemoryPressureGovernorV3().evaluate(replace(IDLE, **metrics))
    assert (directive.state, directive.dominant_axis) == ("critical", axis)
    assert directive.peak_utilization == pytest.approx(ratio)
    assert not directive.trigger_live_preemption


def test_absolute_host_headroom_matters_even_without_a_ram_total():
    governor = UnifiedMemoryPressureGovernorV3()
    directive = governor.evaluate(replace(IDLE, host_mem_available_bytes=7 * GIB))
    assert (directive.state, directive.dominant_axis) == ("critical", "host_ram")
    assert governor.evaluate(replace(IDLE, host_mem_available_bytes=16 * GIB)).state == "normal"


def test_missing_capacities_do_not_trigger_pressure():
    directive = UnifiedMemoryPressureGovernorV3().evaluate(
        MemoryTelemetrySample(100, 0, 100, 0, 100, 0, vma_count=100, nvme_used_bytes=100)
    )
    assert directive.state == "normal"
    assert directive.peak_utilization == 0
    assert not directive.vma_pressure_warning


def test_vma_warning_is_independent_of_dominance_and_state_hysteresis():
    governor = UnifiedMemoryPressureGovernorV3()
    sample = replace(IDLE, hbm_used_pages=94, vma_count=85, max_map_count=100)
    assert governor.evaluate(sample).vma_pressure_warning
    retained = governor.evaluate(replace(sample, hbm_used_pages=0, vma_count=84))
    assert retained.state == "high"
    assert not retained.vma_pressure_warning
    assert not retained.trigger_live_preemption


@pytest.mark.parametrize("capacity", [89, 90, 91, 100, 103])
def test_high_reclaims_only_the_excess_to_the_exact_integer_watermark(capacity):
    high = UnifiedMemoryPressureGovernorV3().evaluate(
        replace(IDLE, hbm_used_pages=capacity * 9 // 10, hbm_total_pages=capacity,
                host_kv_used_bytes=900, host_kv_max_bytes=1001)
    )
    assert high.proactive_hbm_evict_pages == capacity * 9 // 10 - capacity * 7 // 10
    assert high.proactive_host_demote_bytes == 200


def test_critical_reclaims_below_the_elevated_watermark_for_headroom():
    sample = replace(IDLE, hbm_used_pages=90, host_kv_used_bytes=900)
    high = UnifiedMemoryPressureGovernorV3().evaluate(sample)
    critical = UnifiedMemoryPressureGovernorV3().evaluate(replace(sample, hbm_used_pages=94))
    assert critical.proactive_hbm_evict_pages > high.proactive_hbm_evict_pages + 4
    assert critical.proactive_host_demote_bytes > high.proactive_host_demote_bytes


def test_physical_ram_pressure_requests_reclaim_even_below_the_kv_budget():
    sample = replace(IDLE, host_kv_used_bytes=6 * GIB, host_kv_max_bytes=64 * GIB,
                     host_mem_available_bytes=7 * GIB, host_mem_total_bytes=128 * GIB)
    directive = UnifiedMemoryPressureGovernorV3().evaluate(sample)
    assert directive.proactive_host_demote_bytes == 6 * GIB


def test_apply_uses_actual_reclaim_counts_and_only_advances_the_park_clock():
    governor = UnifiedMemoryPressureGovernorV3()
    directive = governor.evaluate(replace(IDLE, hbm_used_pages=85, host_kv_used_bytes=900))
    prefix = Mock(park_ttl_s=20)
    prefix.expire_parked.return_value = 2
    prefix.evict_pages.return_value = [7, 8, 9]
    tiered = Mock()
    tiered.sweep_ttls.return_value = {"demoted": 4, "evicted": 5, "nvme_evicted": 6}

    assert governor.apply_directive(directive, prefix_cache=prefix, tiered_kv=tiered, now=100) == {
        "expired_parked": 2, "reclaimed_hbm_pages": 3, "demoted_to_host": 4,
        "evicted_from_host": 5, "evicted_from_nvme": 6,
    }
    assert prefix.method_calls == [call.expire_parked(116), call.evict_pages(15)]
    tiered.sweep_ttls.assert_called_once_with(100)
    assert prefix.park_ttl_s == 20


def test_apply_skips_normal_work_and_allows_absent_cache_hooks():
    governor = UnifiedMemoryPressureGovernorV3()
    prefix = Mock()
    tiered = Mock()
    counts = governor.apply_directive(governor.evaluate(IDLE), prefix_cache=prefix, tiered_kv=tiered)
    assert not any(counts.values())
    assert not prefix.method_calls and not tiered.method_calls
    critical = governor.evaluate(replace(IDLE, hbm_used_pages=95))
    assert not any(governor.apply_directive(critical, prefix_cache=object()).values())


def test_nvme_pressure_sweeps_expired_disk_entries_even_without_a_host_target():
    governor = UnifiedMemoryPressureGovernorV3()
    directive = governor.evaluate(replace(IDLE, nvme_used_bytes=95, nvme_max_bytes=100))
    tiered = Mock()
    tiered.sweep_ttls.return_value = {"nvme_evicted": 8}
    assert governor.apply_directive(directive, tiered_kv=tiered, now=100)["evicted_from_nvme"] == 8


def test_probe_reads_linux_byte_counts_and_own_vmas(monkeypatch):
    files = {
        "/proc/meminfo": "MemTotal: 32768 kB\nMemFree: 100 kB\nMemAvailable: 4096 kB\n",
        "/proc/sys/vm/max_map_count": "65530\n",
        "/proc/self/maps": "mapping one\nmapping two\n",
    }
    def proc_open(path, mode="r", **_):
        data = files[path]
        return BytesIO(data.encode("ascii")) if mode == "rb" else StringIO(data)

    monkeypatch.setattr(pressure.sys, "platform", "linux")
    monkeypatch.setattr(pressure, "open", proc_open, raising=False)
    assert probe_linux_host_memory_and_vmas() == {
        "host_mem_total_bytes": 32768 * 1024,
        "host_mem_available_bytes": 4096 * 1024,
        "max_map_count": 65530,
        "vma_count": 2,
    }


def test_probe_keeps_available_metrics_when_proc_files_fail(monkeypatch):
    def proc_open(path, mode="r", **_):
        if path == "/proc/meminfo":
            return StringIO("MemTotal: 64 kB\nMemAvailable: unavailable\n")
        if path == "/proc/sys/vm/max_map_count":
            return StringIO("invalid\n")
        raise FileNotFoundError(path)

    monkeypatch.setattr(pressure.sys, "platform", "linux")
    monkeypatch.setattr(pressure, "open", proc_open, raising=False)
    assert probe_linux_host_memory_and_vmas() == {
        "host_mem_total_bytes": 64 * 1024,
        "host_mem_available_bytes": None,
        "max_map_count": None,
        "vma_count": None,
    }


def test_probe_does_not_open_proc_files_on_macos(monkeypatch):
    proc_open = Mock(side_effect=AssertionError("no /proc on macOS"))
    monkeypatch.setattr(pressure.sys, "platform", "darwin")
    monkeypatch.setattr(pressure, "open", proc_open, raising=False)
    assert probe_linux_host_memory_and_vmas() == {
        "host_mem_total_bytes": None, "host_mem_available_bytes": None,
        "max_map_count": None, "vma_count": None,
    }


def test_directive_and_sample_are_frozen_and_stats_are_thread_safe():
    governor = UnifiedMemoryPressureGovernorV3()
    hot = replace(IDLE, hbm_used_pages=95)

    def read_and_evaluate(_):
        directive = governor.evaluate(hot)
        stats = governor.stats()
        return directive, stats

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(read_and_evaluate, range(100)))
    for directive, stats in results:
        assert stats["current_state"] == directive.state == "critical"
        assert 1 <= stats["evaluations"] <= 100
    assert governor.stats()["evaluations"] == 100
    stats = governor.stats()
    stats["current_state"] = "normal"
    assert governor.stats()["current_state"] == "critical"
    with pytest.raises(FrozenInstanceError):
        hot.hbm_used_pages = 0
    with pytest.raises(FrozenInstanceError):
        directive.state = "normal"
