"""Shape-local tail and per-chip hysteresis contracts for the ICI monitor."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from models.inkling2_small.serving import ici_link_straggler_detector as detector
from models.inkling2_small.serving.ici_link_straggler_detector import (
    ICIStragglerAndJitterMonitorV3,
    ShapeStepSample,
)


def _step(ms, times=None, hbm=None, *, batch=4, page=128, mode="plain"):
    return ShapeStepSample(batch, page, mode, ms, times, hbm)


def _observe(monitor, sample, count):
    for _ in range(count):
        monitor.observe_step(sample)


def test_baselines_compare_only_matching_shapes_and_modes():
    monitor = ICIStragglerAndJitterMonitorV3()
    _observe(monitor, _step(5), 52)
    for kwargs in ({"batch": 8}, {"page": 256}, {"mode": "prefill"}, {"mode": "dspark"}):
        _observe(monitor, _step(150, **kwargs), 12)

    verdict = monitor.evaluate()
    assert verdict.status == "healthy"
    assert verdict.recommended_action == "none"
    assert verdict.p99_over_median_ratio == 1
    buckets = monitor.stats()["buckets"]
    assert len(buckets) == 5
    assert sorted(bucket["median_ms"] for bucket in buckets.values()) == [5, 150, 150, 150, 150]
    assert all(bucket["mad_ms"] == 0 for bucket in buckets.values())


def test_one_isolated_spike_and_repeated_reads_can_never_escalate():
    monitor = ICIStragglerAndJitterMonitorV3()
    _observe(monitor, _step(10, (10, 10, 10, 10)), 63)
    monitor.observe_step(_step(100, (10, 10, 100, 10), (80, 80, 140, 80)))
    first = monitor.evaluate()
    assert first.status in {"healthy", "transient_jitter"}
    assert first.recommended_action == "none"
    assert first.p99_over_median_ratio == 10
    for _ in range(10):
        assert monitor.evaluate() == first
    _observe(monitor, _step(10, (10, 10, 10, 10)), 64)
    assert monitor.evaluate().status == "healthy"
    bucket, = monitor.stats()["buckets"].values()
    assert bucket["samples"] == 64


def test_recurrent_shape_local_latency_spikes_recommend_ici_mitigation_not_cordon():
    monitor = ICIStragglerAndJitterMonitorV3()
    for index in range(64):
        ms = 35 if index % 8 == 0 else 10
        monitor.observe_step(_step(ms, (ms, ms, ms, ms)))
    result = monitor.evaluate()
    assert result.status == "ici_bandwidth_degraded"
    assert result.recommended_action == "degrade_ici_wire_int8"
    assert result.suspected_straggler_chip is None
    assert result.p99_over_median_ratio == 3.5
    assert result.chip_skew_ratio == 1


def test_large_mad_distinguishes_a_broad_baseline_from_recurrent_extreme_spikes():
    monitor = ICIStragglerAndJitterMonitorV3()
    for ms, count in ((1, 20), (10, 24), (19, 12), (26, 8)):
        _observe(monitor, _step(ms), count)
    result = monitor.evaluate()
    bucket, = monitor.stats()["buckets"].values()
    assert bucket["median_ms"] == 10 and bucket["mad_ms"] == 9
    assert result.p99_over_median_ratio == 2.6
    assert result.recommended_action == "none"


def test_one_persistently_slow_chip_requires_fresh_sustained_windows_then_cordons():
    monitor = ICIStragglerAndJitterMonitorV3(sustain_windows_for_cordon=3)
    _observe(monitor, _step(12, (12, 12, 12, 12)), 48)
    for epoch in range(1, 4):
        _observe(monitor, _step(18, (12, 12, 18, 12)), 8)
        verdict = monitor.evaluate()
        assert verdict.suspected_straggler_chip == 2
        assert verdict.chip_skew_ratio == pytest.approx(1.5)
        assert verdict.consecutive_anomalous_windows == epoch
        assert verdict.recommended_action == ("cordon_gray_failure" if epoch == 3 else "none")
        for _ in range(4):
            assert monitor.evaluate() == verdict
    assert verdict.status == "chip_straggler_gray_failure"

    # Missing timing and then a clean measurement cannot provide more votes.
    monitor.observe_step(_step(12))
    monitor.observe_step(_step(12, (12, 12, 12, 12)))
    assert monitor.evaluate().recommended_action == "none"


def test_alternating_chip_identity_never_combines_into_one_cordon_streak():
    monitor = ICIStragglerAndJitterMonitorV3(window_size=12, min_baseline_samples=4)
    for chip in (1, 2, 1, 2, 1, 2):
        times = tuple(20 if index == chip else 10 for index in range(4))
        _observe(monitor, _step(20, times), 4)
        verdict = monitor.evaluate()
        assert verdict.suspected_straggler_chip == chip
        assert verdict.consecutive_anomalous_windows == 1
        assert verdict.recommended_action == "none"


def test_equal_slowest_chips_do_not_name_an_arbitrary_hardware_culprit():
    monitor = ICIStragglerAndJitterMonitorV3(window_size=12, min_baseline_samples=4, sustain_windows_for_cordon=1)
    _observe(monitor, _step(20, (20, 20, 10, 10)), 12)
    verdict = monitor.evaluate()
    assert verdict.chip_skew_ratio == 2
    assert verdict.suspected_straggler_chip is None
    assert verdict.recommended_action == "none"


def test_recurrent_jitter_with_hbm_imbalance_advises_batch_shed_never_cordon():
    monitor = ICIStragglerAndJitterMonitorV3()
    for index in range(64):
        ms = 36 if index % 8 == 0 else 10
        monitor.observe_step(_step(ms, (ms,) * 4, (80, 160, 80, 80)))
    for _ in range(4):
        verdict = monitor.evaluate()
        assert verdict.recommended_action == "shed_batch_cap"
        assert verdict.suspected_straggler_chip is None
        assert verdict.chip_skew_ratio == 2
        monitor.observe_step(_step(10, (10,) * 4, (80, 160, 80, 80)))


def test_missing_telemetry_cannot_vote_for_a_chip_and_small_buckets_do_not_gate():
    monitor = ICIStragglerAndJitterMonitorV3(window_size=12, min_baseline_samples=4, sustain_windows_for_cordon=2)
    _observe(monitor, _step(30, (10, 10, 30, 10)), 3)
    assert monitor.evaluate().recommended_action == "none"
    monitor.observe_step(_step(30, (10, 10, 30, 10)))
    assert monitor.evaluate().consecutive_anomalous_windows == 1
    _observe(monitor, _step(30), 12)
    assert monitor.evaluate().suspected_straggler_chip is None
    assert monitor.evaluate().recommended_action == "none"


@pytest.mark.parametrize("sample", [
    _step(0), _step(-1), _step(float("nan")), _step(float("inf")),
    _step(10, (1, 1, 1)), _step(10, (1, 1, 1, float("nan"))), _step(10, (1, 1, 1, 0)),
    _step(10, hbm=(80, 80)), _step(10, hbm=(80, 80, 80, -1)),
    _step(10, hbm=(80, 80, 80, 1.25)), _step(10, mode="other"),
])
def test_invalid_telemetry_does_not_enter_the_window(sample):
    monitor = ICIStragglerAndJitterMonitorV3()
    with pytest.raises(ValueError):
        monitor.observe_step(sample)
    assert monitor.stats()["observed_total"] == 0
    assert monitor.stats()["buckets"] == {}


def test_concurrent_observations_are_bounded_and_reset_clears_hysteresis():
    monitor = ICIStragglerAndJitterMonitorV3(window_size=12, min_baseline_samples=4)

    def work(_):
        _observe(monitor, _step(20, (20, 10, 10, 10)), 10)
        monitor.evaluate()
        return monitor.stats()["observed_total"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(work, range(16)))
    assert max(counts) == monitor.stats()["observed_total"] == 160
    stats = monitor.stats()
    bucket, = stats["buckets"].values()
    assert bucket["samples"] == 12
    stats["buckets"].clear()
    assert monitor.stats()["buckets"]
    monitor.reset()
    assert monitor.stats()["observed_total"] == 0
    assert monitor.stats()["buckets"] == {}
    assert monitor.evaluate().status == "healthy"


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "ici_link_straggler_detector.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(detector.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0


def test_cordon_evidence_depends_on_observations_not_read_frequency():
    frequent = ICIStragglerAndJitterMonitorV3()
    occasional = ICIStragglerAndJitterMonitorV3()
    baseline = _step(12, (12, 12, 12, 12))
    suspect = _step(18, (12, 12, 18, 12))
    for sample in [baseline] * 48 + [suspect] * 24:
        frequent.observe_step(sample)
        occasional.observe_step(sample)
        frequent.evaluate()
        frequent.evaluate()
    assert frequent.evaluate() == occasional.evaluate()
    assert occasional.evaluate().recommended_action == "cordon_gray_failure"
    occasional.observe_step(baseline)
    assert occasional.evaluate().recommended_action == "none"


def test_stale_cordons_disappear_and_returning_shapes_rebuild_baseline():
    now = [0.0]
    monitor = ICIStragglerAndJitterMonitorV3(
        min_baseline_samples=4, sustain_windows_for_cordon=1,
        stale_shape_ttl_s=10, clock=lambda: now[0],
    )
    for _ in range(4):
        monitor.observe_step(_step(18, (12, 12, 18, 12)))
    assert monitor.evaluate().recommended_action == "cordon_gray_failure"
    now[0] = 10
    assert monitor.evaluate().recommended_action == "none"
    monitor.observe_step(_step(18, (12, 12, 18, 12)))
    assert monitor.evaluate().recommended_action == "none"
    assert monitor.stats()["buckets"]["4:128:plain"]["samples"] == 1


def test_shape_capacity_evicts_least_recently_observed_bucket():
    monitor = ICIStragglerAndJitterMonitorV3(max_shapes=2)
    for page in (64, 128, 64, 256):
        monitor.observe_step(_step(12, page=page))
    assert set(monitor.stats()["buckets"]) == {"4:64:plain", "4:256:plain"}


@pytest.mark.parametrize("tiny", [1e-6, 5e-324])
@pytest.mark.parametrize("per_chip", [False, True])
def test_near_zero_durations_are_not_valid_ratio_denominators(tiny, per_chip):
    monitor = ICIStragglerAndJitterMonitorV3()
    sample = _step(1, (tiny, 1, 1, 1)) if per_chip else _step(tiny)
    with pytest.raises(ValueError):
        monitor.observe_step(sample)
    assert monitor.stats()["observed_total"] == 0
