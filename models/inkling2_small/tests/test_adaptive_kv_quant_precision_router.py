from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import adaptive_kv_quant_precision_router as precision


def _select(router, free, pages=32, **kwargs):
    return router.select_precision(prompt_tokens=pages * 1024, free_hbm_ratio=free, **kwargs)


def test_pressure_hysteresis_enters_inclusively_and_exits_inclusively():
    router = precision.HybridKVPrecisionRouterV3()
    for free, expected in (
        (0.51, "int8"), (0.36, "int8"), (0.35, "hybrid_int4"), (0.36, "hybrid_int4"),
        (0.49, "hybrid_int4"), (0.50, "int8"), (0.36, "int8"),
    ):
        decision = _select(router, free)
        assert decision.kv_mode == expected
        assert router.stats()["pressure_latch_active"] is (expected == "hybrid_int4")


def test_quality_failure_opens_circuit_and_recovery_requires_three_consecutive_passes():
    router = precision.HybridKVPrecisionRouterV3()
    assert not router.record_quality_canary(0.991, 0.01)
    protected = _select(router, 0.10, pages=96, qos_tier="background", is_compaction=True)
    assert protected.kv_mode == "int8" and protected.reason == "quality_canary_circuit_open"
    assert router.stats()["pressure_latch_active"]  # pressure still updates behind the quality gate
    assert not router.record_quality_canary(0.992, 0.03)
    assert not router.record_quality_canary(0.993, 0.01)
    assert not router.record_quality_canary(1.0, 0.0301)
    assert not router.record_quality_canary(0.992, 0.03)
    assert not router.record_quality_canary(0.992, 0.03)
    assert _select(router, 0.4).reason == "quality_canary_circuit_open"
    assert router.record_quality_canary(0.992, 0.03)
    assert not router.stats()["quality_circuit_open"]
    assert _select(router, 0.4).kv_mode == "hybrid_int4"


@pytest.mark.parametrize(("cosine", "kl"), [
    (float("nan"), 0.01), (0.999, float("nan")), (float("inf"), 0.0),
    (0.999, -0.001),
])
def test_bad_canary_telemetry_cannot_unlock_compression(cosine, kl):
    router = precision.HybridKVPrecisionRouterV3()
    assert not router.record_quality_canary(cosine, kl)
    assert router.stats()["quality_circuit_open"]
    assert _select(router, 0.05).reason == "quality_canary_circuit_open"


def test_compaction_and_sensitive_turns_keep_every_page_int8_even_in_an_emergency():
    router = precision.HybridKVPrecisionRouterV3()
    compact = _select(router, 0.01, pages=200, qos_tier="background",
                      is_compaction=True, task_sensitivity="high_precision")
    sensitive = _select(router, 0.01, pages=200, qos_tier="standard", task_sensitivity="high_precision")
    assert compact.reason == "compaction_protected_int8"
    assert sensitive.reason == "task_sensitivity_protected_int8"
    for result in (compact, sensitive):
        assert (result.kv_mode, result.int8_near_window_pages, result.estimated_bytes_saved_ratio) == ("int8", 200, 0)
    assert _select(router, 0.4, pages=200).kv_mode == "hybrid_int4"


def test_bulk_long_context_policy_applies_without_pressure_only_to_bulk_tiers():
    router = precision.HybridKVPrecisionRouterV3()
    for tier in ("standard", "background"):
        too_short = _select(router, 0.9, pages=63, qos_tier=tier)
        long = _select(router, 0.9, pages=64, qos_tier=tier)
        assert too_short.reason == "ample_hbm_headroom"
        assert long.kv_mode == "hybrid_int4" and long.reason == "long_context_tier_policy"
    for tier in ("interactive", "critical"):
        assert _select(router, 0.9, pages=128, qos_tier=tier).kv_mode == "int8"
    assert not router.stats()["pressure_latch_active"]


def test_critical_tier_requires_actual_emergency_headroom_not_just_latched_pressure():
    router = precision.HybridKVPrecisionRouterV3(compress_enter_free_ratio=0.4)
    for free, mode in ((0.4, "int8"), (0.20001, "int8"), (0.2, "hybrid_int4"), (0.21, "int8")):
        decision = _select(router, free, pages=100, qos_tier="critical")
        assert decision.kv_mode == mode
    assert router.stats()["pressure_latch_active"]
    assert _select(router, 0.21, pages=100, qos_tier="interactive").kv_mode == "hybrid_int4"


def test_page_accounting_protects_sink_and_recent_window_without_double_counting():
    router = precision.HybridKVPrecisionRouterV3()
    for tokens in (0, 1024, 15 * 1024):
        result = router.select_precision(prompt_tokens=tokens, free_hbm_ratio=0.1)
        assert result.reason == "short_context_int8" and result.kv_mode == "int8"
        assert result.int8_near_window_pages == tokens // 1024
        assert result.int8_sink_pages == 2  # The configured leading reservation.
    result = router.select_precision(prompt_tokens=15 * 1024 + 1, free_hbm_ratio=0.1)
    assert result.kv_mode == "hybrid_int4" and result.int8_near_window_pages == 10
    assert result.int8_sink_pages == 2
    assert result.estimated_bytes_saved_ratio == pytest.approx(0.5 * 6 / 16)
    with pytest.raises(FrozenInstanceError):
        result.kv_mode = "int8"

    small = precision.HybridKVPrecisionRouterV3(min_pages_for_int4=1, int8_sink_pages=1, base_int8_near_pages=2)
    assert small.select_precision(prompt_tokens=12, page_size=4, free_hbm_ratio=0).reason == "short_context_int8"
    result = small.select_precision(prompt_tokens=13, page_size=4, free_hbm_ratio=0)
    assert (result.int8_sink_pages, result.int8_near_window_pages, result.estimated_bytes_saved_ratio) == (1, 3, 0.125)


def test_concurrent_decisions_count_each_turn_and_average_includes_int8():
    router = precision.HybridKVPrecisionRouterV3()
    assert router.stats()["avg_estimated_bytes_saved_ratio"] == 0

    def decide(turn):
        return _select(router, 0.1, pages=32, is_compaction=turn % 2 == 0)

    with ThreadPoolExecutor(max_workers=8) as executor:
        decisions = list(executor.map(decide, range(128)))
    stats = router.stats()
    assert stats["int8_decisions"] == stats["hybrid_int4_decisions"] == 64
    assert stats["avg_estimated_bytes_saved_ratio"] == pytest.approx(
        sum(d.estimated_bytes_saved_ratio for d in decisions) / len(decisions)
    )
    stats["int8_decisions"] = 0
    assert router.stats()["int8_decisions"] == 64


@pytest.mark.parametrize("settings", [
    {"compress_enter_free_ratio": 0.5, "compress_exit_free_ratio": 0.5},
    {"compress_enter_free_ratio": -0.1},
    {"compress_exit_free_ratio": float("nan")},
    {"compress_exit_free_ratio": 1.1},
    {"int8_sink_pages": 3}, {"base_int8_near_pages": -1},
    {"min_ab_cosine_similarity": 1.1}, {"max_ab_kl_divergence": float("inf")},
])
def test_invalid_router_configuration_is_rejected(settings):
    with pytest.raises(ValueError):
        precision.HybridKVPrecisionRouterV3(**settings)


@pytest.mark.parametrize("changes", [
    {"free_hbm_ratio": float("nan")}, {"free_hbm_ratio": -0.01}, {"free_hbm_ratio": 1.01},
    {"prompt_tokens": -1}, {"page_size": 0}, {"qos_tier": "misspelled"},
])
def test_invalid_requests_do_not_change_pressure_or_counters(changes):
    router = precision.HybridKVPrecisionRouterV3()
    default = {"prompt_tokens": 16_384, "free_hbm_ratio": 0.1}
    with pytest.raises(ValueError):
        router.select_precision(**(default | changes))
    assert not router.stats()["pressure_latch_active"]
    assert router.stats()["hybrid_int4_decisions"] == router.stats()["int8_decisions"] == 0


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "adaptive_kv_quant_precision_router.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(Path(precision.__file__))],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
