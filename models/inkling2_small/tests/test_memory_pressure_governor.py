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


def test_tiered_kv_bounds_snapshot_lru_and_evicts_host_bytes_on_pressure():
    import numpy as np
    from models.inkling2_small.serving.prefix_cache import BoundarySnapshot, V3PagePrefixCache
    from models.inkling2_small.serving.tiered_kv_manager import KVPage, TieredKVManagerV3

    clock_t = [100.0]

    def _make_page():
        return KVPage(
            k=np.zeros((1, 2, 2, 4, 8), dtype=np.int8),
            v=np.zeros((1, 2, 2, 4, 8), dtype=np.int8),
            k_scales=np.ones((1, 2, 2, 4), dtype=np.float32).astype(np.uint16),
            v_scales=np.ones((1, 2, 2, 4), dtype=np.float32).astype(np.uint16),
        )

    def _make_snap(nbytes_payload: int, btok: int = 4) -> BoundarySnapshot:
        arr = np.zeros((nbytes_payload,), dtype=np.uint8)
        return BoundarySnapshot(swa_state=(arr,), conv_state=(), boundary_tokens=btok)

    # Cap Tier-2 snapshot storage to 250 bytes -> at most 2x 100-byte snapshots fit at once.
    tier = TieredKVManagerV3(
        num_chips=1,
        page_size=4,
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        kv_dtype="int8",
        max_hbm_pages=8,
        max_host_pages=8,
        max_snapshot_bytes=250,
        ttl_hot_s=90.0,
        ttl_warm_s=3600.0,
        global_layer_ids=(0, 1),
        use_pinned_host=False,
        clock=lambda: clock_t[0],
    )
    try:
        hashes = [f"page-{i}".encode() for i in range(4)]
        for i, h in enumerate(hashes):
            clock_t[0] += 1.0
            tier.insert_page(h, _make_page(), snapshot=None, boundary_tokens=(i + 1) * 4)
            assert tier.attach_snapshot(h, _make_snap(100, (i + 1) * 4)) is True
            tier.demote_to_host(h)

        st = tier.stats()
        assert st["snapshot_bytes"] <= 250
        assert st["snapshot_count"] == 2
        assert st["max_snapshot_bytes"] == 250
        # Oldest 2 snapshots evicted via LRU; newest 2 retained.
        assert tier.get_entry_metadata(hashes[0])[2] is None
        assert tier.get_entry_metadata(hashes[1])[2] is None
        assert tier.get_entry_metadata(hashes[2])[2] is not None
        assert tier.get_entry_metadata(hashes[3])[2] is not None

        # On-demand host RAM reclaim evicts snapshots + host pages immediately without waiting for TTL.
        reclaimed = tier.evict_host_bytes(target_bytes=tier.host_pool.bytes_per_page * 2 + 200)
        assert reclaimed["bytes_freed"] == tier.host_pool.bytes_per_page * 2
        assert reclaimed["snapshot_bytes_unlinked"] == 200
        assert reclaimed["snapshots_evicted"] == reclaimed["pages_evicted"] == 2
        assert tier.stats()["snapshot_count"] == 0
        assert tier.stats()["host_slots_used"] <= 2
    finally:
        tier.close()

    # Prefix cache snapshot trimming frees oldest snapshots down to target_bytes.
    pc = V3PagePrefixCache(page_size=4, max_snapshots=8, max_snapshot_bytes=1024)
    parent = None
    for i in range(4):
        h = f"pc-{i}".encode()
        pc.insert_or_pin_page(parent, h, i, snapshot=_make_snap(100, (i + 1) * 4))
        parent = h
    assert pc.stats()["cached_snapshots"] == 4
    freed = pc.trim_snapshots_to_bytes(200)
    assert freed >= 200
    assert pc.stats()["snapshot_bytes"] <= 200
    assert pc.stats()["cached_snapshots"] == 2


def test_shared_snapshot_cannot_satisfy_physical_ram_reclaim():
    import numpy as np
    from models.inkling2_small.serving.engine import LiveTPUv3Engine
    from models.inkling2_small.serving.prefix_cache import BoundarySnapshot, V3PagePrefixCache
    from models.inkling2_small.tests.test_tiered_kv_manager import make_manager, make_page

    eng = object.__new__(LiveTPUv3Engine)
    eng.prefix_cache = V3PagePrefixCache(page_size=16)
    eng.memory_governor = UnifiedMemoryPressureGovernorV3(min_host_avail_gib=0)
    h = b"shared-snapshot"
    snap = BoundarySnapshot(swa_state=(np.zeros(512, np.uint8),), boundary_tokens=16)
    eng.prefix_cache.insert_or_pin_page(None, h, 0, snapshot=snap)
    with make_manager(use_pinned_host=False, clock=lambda: 100.0) as tier:
        eng.tiered_kv = tier
        tier.insert_page(h, make_page(7), snapshot=snap)
        tier.demote_to_host(h)
        eng._build_memory_telemetry_sample = lambda: replace(
            IDLE, host_kv_used_bytes=tier.host_pool.bytes_used + snap.nbytes,
            host_kv_max_bytes=tier.max_host_bytes, host_mem_available_bytes=100,
            host_mem_total_bytes=1000,
        )
        # The 200-byte RAM deficit is smaller than the shared 512-byte snapshot.
        directive = eng.evaluate_memory_pressure(now=100.0)
        assert directive.proactive_host_demote_bytes == 200
        assert eng.prefix_cache.get_entry(h).snapshot is snap
        assert tier.host_pool.bytes_used == 0


def test_engine_maybe_enforce_memory_pressure_reclaims_host_ram_on_critical():
    import numpy as np
    from models.inkling2_small.serving.engine import LiveTPUv3Engine
    from models.inkling2_small.serving.prefix_cache import BoundarySnapshot, V3PagePrefixCache
    from models.inkling2_small.serving.tiered_kv_manager import KVPage, TieredKVManagerV3

    eng = object.__new__(LiveTPUv3Engine)
    eng.global_kv_pages = 8
    eng._free_pages = [4, 5, 6, 7]
    eng.prefix_cache = V3PagePrefixCache(page_size=4, max_snapshots=8, max_snapshot_bytes=1000)
    eng.tiered_kv = TieredKVManagerV3(
        num_chips=1,
        page_size=4,
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        kv_dtype="int8",
        max_hbm_pages=8,
        max_host_pages=8,
        max_snapshot_bytes=1000,
        global_layer_ids=(0, 1),
        use_pinned_host=False,
    )
    eng.memory_governor = UnifiedMemoryPressureGovernorV3(base_max_batch_size=16)
    try:
        parent = None
        for i in range(4):
            h = f"e-{i}".encode()
            snap = BoundarySnapshot(swa_state=(np.zeros((200,), dtype=np.uint8),), conv_state=(), boundary_tokens=4)
            eng.prefix_cache.insert_or_pin_page(parent, h, i, snapshot=snap)
            page = KVPage(
                k=np.zeros((1, 2, 2, 4, 8), dtype=np.int8),
                v=np.zeros((1, 2, 2, 4, 8), dtype=np.int8),
                k_scales=np.ones((1, 2, 2, 4), dtype=np.uint16),
                v_scales=np.ones((1, 2, 2, 4), dtype=np.uint16),
            )
            eng.tiered_kv.insert_page(h, page, snapshot=snap, boundary_tokens=4)
            eng.tiered_kv.demote_to_host(h)
            parent = h

        # Simulate critical Linux host_ram pressure (`MemAvailable` = 2% of 100 GiB).
        eng._build_memory_telemetry_sample = lambda: MemoryTelemetrySample(
            hbm_used_pages=4,
            hbm_total_pages=8,
            host_kv_used_bytes=eng.tiered_kv.stats()["host_bytes_used"] + eng.tiered_kv.stats()["snapshot_bytes"],
            host_kv_max_bytes=eng.tiered_kv.max_host_bytes + eng.tiered_kv.max_snapshot_bytes,
            snapshot_used_bytes=0,
            snapshot_max_bytes=1000,
            host_mem_available_bytes=2 * 1024**3,
            host_mem_total_bytes=100 * 1024**3,
        )

        d1 = eng.maybe_enforce_memory_pressure(min_interval_s=5.0, now=100.0)
        assert d1 is not None and d1.state == "critical" and d1.dominant_axis == "host_ram"
        assert eng.tiered_kv.stats()["host_slots_used"] == 0
        assert eng.tiered_kv.stats()["snapshot_count"] == 0
        assert eng.prefix_cache.stats()["snapshot_bytes"] <= 250
        # Rate-limited inside min_interval_s
        assert eng.maybe_enforce_memory_pressure(min_interval_s=5.0, now=102.0) is None
    finally:
        eng.tiered_kv.close()
