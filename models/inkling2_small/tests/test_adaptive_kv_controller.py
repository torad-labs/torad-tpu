"""Tests for per-layer Quest budgets and logical page selection."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from models.inkling2_small.serving.adaptive_kv_controller import (
    DEFAULT_PYRAMID_SENSITIVITY_WEIGHTS,
    INKLING2_GLOBAL_LAYER_IDS,
    LayerAdaptiveQuestControllerV3,
    LayerQuestSchedule,
    allocate_integer_layer_budgets,
    calibrate_layer_retrieval_weights,
)


def test_default_prior_favors_mid_stack_retrieval():
    assert INKLING2_GLOBAL_LAYER_IDS == (5, 11, 17, 23, 29, 35, 41, 47)
    weights = DEFAULT_PYRAMID_SENSITIVITY_WEIGHTS
    assert len(weights) == 8
    assert np.mean(weights) == pytest.approx(1)
    assert min(weights[2:6]) > max(weights[0], weights[-1])
    assert weights[3] / weights[-1] == pytest.approx(1.40 / 0.65)


def test_calibration_normalizes_empirical_attention_mass():
    mass = np.linspace(0.3, 0.7, num=8)
    weights = calibrate_layer_retrieval_weights(mass, prior_blend=0)
    assert weights == pytest.approx(mass / mass.mean())
    assert sum(weights) == pytest.approx(8, abs=1e-6)


@pytest.mark.parametrize("mass", [np.zeros(8), [-0.1] * 8])
def test_calibration_without_positive_evidence_uses_prior(mass):
    assert calibrate_layer_retrieval_weights(mass) == pytest.approx(
        DEFAULT_PYRAMID_SENSITIVITY_WEIGHTS
    )


def test_calibration_ignores_negative_mass():
    assert calibrate_layer_retrieval_weights([-0.1] + [0.5] * 7) == pytest.approx(
        calibrate_layer_retrieval_weights([0] + [0.5] * 7)
    )


def test_calibration_blends_normalized_empirical_mass_with_prior():
    mass = np.linspace(0.35, 0.7, num=8)
    actual = calibrate_layer_retrieval_weights(mass, prior_blend=0.25)
    expected = 0.75 * mass / mass.mean() + 0.25 * np.asarray(
        DEFAULT_PYRAMID_SENSITIVITY_WEIGHTS
    )
    assert actual == pytest.approx(expected)


def test_calibration_stays_normalized_and_monotone_after_clamping():
    weights = calibrate_layer_retrieval_weights(
        [0, 0, 0.01, 0.02, 0.03, 0.08, 0.1, 1.0],
        min_weight=0.7,
        max_weight=1.4,
        prior_blend=0,
    )
    assert sum(weights) == pytest.approx(8, abs=1e-6)
    assert all(0.7 <= weight <= 1.4 for weight in weights)
    assert tuple(sorted(weights)) == weights
    assert weights[0] < weights[-1]


@pytest.mark.parametrize("mean", [7, 11, 13, 17, 23, 31])
def test_apportionment_spends_exact_budget_for_odd_means(mean):
    weights = DEFAULT_PYRAMID_SENSITIVITY_WEIGHTS
    budgets = allocate_integer_layer_budgets(mean, weights, max_available_pages=320)
    assert sum(budgets) == 8 * mean
    assert 4 <= min(budgets) < max(budgets) <= 320
    by_sensitivity = sorted(zip(weights, budgets))
    assert [k for _, k in by_sensitivity] == sorted(budgets)


def test_apportionment_awards_extra_pages_by_largest_remainder():
    assert allocate_integer_layer_budgets(
        5, [0.9, 1.16, 0.94], max_available_pages=32
    ) == (4, 6, 5)


def test_apportionment_uses_lower_index_to_break_equal_remainders():
    assert allocate_integer_layer_budgets(
        5, [0.9, 0.9, 1.2], max_available_pages=32
    ) == (5, 4, 6)


def test_apportionment_redistributes_spend_from_capped_layers():
    assert allocate_integer_layer_budgets(
        8, [100, 1, 2, 0], max_available_pages=10
    ) == (10, 8, 10, 4)


@pytest.mark.parametrize(
    ("mean", "capacity", "expected"), [(1, 100, 4), (20, 7, 7), (20, 2, 2), (8, 0, 0)]
)
def test_apportionment_clamps_to_the_feasible_budget(mean, capacity, expected):
    assert allocate_integer_layer_budgets(
        mean, DEFAULT_PYRAMID_SENSITIVITY_WEIGHTS, max_available_pages=capacity
    ) == (expected,) * 8


def test_apportionment_can_spend_capacity_on_zero_weight_layers():
    assert allocate_integer_layer_budgets(
        8, [0, 1, 0], max_available_pages=9
    ) == (8, 9, 7)


def test_apportionment_preserves_budget_and_order_with_generated_bounds():
    rng = np.random.default_rng(42)
    for _ in range(100):
        weights = rng.integers(0, 25, size=8)
        capacity = int(rng.integers(0, 40))
        floor = int(rng.integers(0, 15))
        mean = int(rng.integers(0, 50))
        budgets = allocate_integer_layer_budgets(
            mean, weights, max_available_pages=capacity, min_pages_per_layer=floor
        )
        assert sum(budgets) == 8 * min(capacity, max(floor, mean))
        assert all(min(floor, capacity) <= k <= capacity for k in budgets)
        assert all(
            budgets[i] >= budgets[j]
            for i in range(8)
            for j in range(8)
            if weights[i] > weights[j]
        )


def test_short_context_is_dense_at_the_token_threshold():
    controller = LayerAdaptiveQuestControllerV3()
    schedule = controller.recommend_schedule(max_seq_len=16_384)
    assert schedule == LayerQuestSchedule("dense_short", None, (None,) * 8, 1, 2, 0.0)
    assert controller.recommend_schedule(max_seq_len=16_385).mode == "adaptive_quest"


def test_short_page_inventory_is_dense_even_above_token_threshold():
    controller = LayerAdaptiveQuestControllerV3(dense_below_tokens=0)
    schedule = controller.recommend_schedule(max_seq_len=6 * 1024)
    assert schedule.mode == "dense_short"
    assert schedule.per_layer_top_k_pages == (None,) * 8


@pytest.mark.parametrize("seq_len", [1000, 280_000])
def test_critical_turn_is_dense_regardless_of_length_or_pressure(seq_len):
    controller = LayerAdaptiveQuestControllerV3()
    schedule = controller.recommend_schedule(
        max_seq_len=seq_len, is_critical_turn=True, active_batch_size=32, p95_itl_ms=300
    )
    assert schedule == LayerQuestSchedule("dense_critical", None, (None,) * 8, 1, 2, 0.0)


@pytest.mark.parametrize(("batch_size", "itl"), [(4, 230.0), (16, 40.0)])
def test_latency_or_batch_pressure_tightens_the_budget(batch_size, itl):
    controller = LayerAdaptiveQuestControllerV3()
    baseline = controller.recommend_schedule(
        max_seq_len=280_000, active_batch_size=4, p95_itl_ms=150
    )
    squeezed = controller.recommend_schedule(
        max_seq_len=280_000, active_batch_size=batch_size, p95_itl_ms=itl
    )
    assert squeezed.mean_top_k_pages == 12 < baseline.mean_top_k_pages
    assert squeezed.estimated_bandwidth_saving_ratio > baseline.estimated_bandwidth_saving_ratio


def test_idle_batch_spends_more_pages_on_recall():
    controller = LayerAdaptiveQuestControllerV3()
    schedule = controller.recommend_schedule(
        max_seq_len=100_000, active_batch_size=1, p95_itl_ms=40.0
    )
    assert schedule.mode == "adaptive_quest"
    assert schedule.mean_top_k_pages == 24
    assert sum(schedule.per_layer_top_k_pages) == 8 * 24
    assert schedule.estimated_bandwidth_saving_ratio == pytest.approx(1 - 24 / 98)


@pytest.mark.parametrize(
    ("batch_size", "itl", "expected"), [(4, 230.0, 14), (1, 40.0, 19), (2, 100.0, 16)]
)
def test_adjustment_clamps_mean_and_quality_boundary_is_strict(batch_size, itl, expected):
    controller = LayerAdaptiveQuestControllerV3(min_top_k_pages=14, max_top_k_pages=19)
    assert controller.recommend_schedule(
        max_seq_len=280_000, active_batch_size=batch_size, p95_itl_ms=itl
    ).mean_top_k_pages == expected


def test_assignments_covering_all_pages_skip_selection_per_layer():
    controller = LayerAdaptiveQuestControllerV3()
    schedule = controller.recommend_schedule(
        max_seq_len=16 * 1024 + 1, active_batch_size=4, p95_itl_ms=150
    )
    budgets = schedule.per_layer_top_k_pages
    assert schedule.mean_top_k_pages == 16
    assert None in budgets and any(k is not None for k in budgets)
    assert sum(17 if k is None else k for k in budgets) == 8 * 16
    assert schedule.estimated_bandwidth_saving_ratio == pytest.approx(1 - 16 / 17)


def test_quality_boost_cannot_exceed_page_inventory():
    schedule = LayerAdaptiveQuestControllerV3().recommend_schedule(max_seq_len=17_000)
    assert schedule.mean_top_k_pages == 17
    assert schedule.per_layer_top_k_pages == (None,) * 8
    assert schedule.estimated_bandwidth_saving_ratio == 0.0


def test_selector_pins_sink_and_recent_pages_and_selects_exact_layer_needles():
    controller = LayerAdaptiveQuestControllerV3()
    schedule = LayerQuestSchedule("adaptive_quest", 5, (5,) * 8, 1, 2, 0.5)
    scores = np.zeros((8, 12), dtype=np.float32)
    scores[:, [0, 8, 9]] = -np.inf
    scores[:, 10:] = 1000  # Padded pages are not candidates.
    for row in range(8):
        scores[row, 1 + row % 5] = 9
        scores[row, 6] = 7
    pages = controller.select_adaptive_pages_numpy(scores, schedule, seq_len=9 * 1024 + 1)
    assert len(pages) == 8
    for row, indices in enumerate(pages):
        assert indices.dtype == np.int32
        np.testing.assert_array_equal(indices, [0, 1 + row % 5, 6, 8, 9])


def test_selector_supports_dense_layers_and_retains_pins_when_windows_overlap():
    controller = LayerAdaptiveQuestControllerV3(page_size=8)
    schedule = LayerQuestSchedule("adaptive_quest", 1, (None,) + (1,) * 7, 2, 3, 0.0)
    scores = np.full((8, 4), -np.inf, dtype=np.float32)
    for indices in controller.select_adaptive_pages_numpy(scores, schedule, seq_len=32):
        np.testing.assert_array_equal(indices, [0, 1, 2, 3])


def test_selector_respects_distinct_budgets_from_controller():
    controller = LayerAdaptiveQuestControllerV3()
    schedule = controller.recommend_schedule(
        max_seq_len=100 * 1024, active_batch_size=4, p95_itl_ms=150
    )
    scores = np.tile(np.arange(100, dtype=np.float32), (8, 1))
    for k, indices in zip(
        schedule.per_layer_top_k_pages,
        controller.select_adaptive_pages_numpy(scores, schedule, seq_len=100 * 1024),
    ):
        np.testing.assert_array_equal(indices, [0, *range(101 - k, 100)])


def test_selector_breaks_ties_by_logical_page_index():
    controller = LayerAdaptiveQuestControllerV3()
    schedule = LayerQuestSchedule("adaptive_quest", 4, (4,) * 8, 1, 2, 0.5)
    scores = np.full((8, 8), -np.inf, dtype=np.float32)
    for indices in controller.select_adaptive_pages_numpy(scores, schedule, seq_len=8192):
        np.testing.assert_array_equal(indices, [0, 1, 6, 7])


def test_calibration_replaces_layer_weights_used_by_the_controller():
    controller = LayerAdaptiveQuestControllerV3(layer_weights=np.ones(8))
    baseline = controller.recommend_schedule(max_seq_len=100_000)
    assert baseline.per_layer_top_k_pages == (24,) * 8
    updated = controller.update_calibration([0.01] * 7 + [0.9])
    after = controller.recommend_schedule(max_seq_len=100_000)
    assert controller.stats()["layer_weights"] == updated
    assert after.per_layer_top_k_pages[-1] == max(after.per_layer_top_k_pages)
    assert after.per_layer_top_k_pages[-1] > baseline.per_layer_top_k_pages[-1]
    assert after.mean_top_k_pages == baseline.mean_top_k_pages


def test_schedule_is_immutable_and_stats_count_concurrent_calls():
    controller = LayerAdaptiveQuestControllerV3()
    requests = [
        {"max_seq_len": 16_384},
        {"max_seq_len": 280_000, "is_critical_turn": True},
        {"max_seq_len": 280_000, "p95_itl_ms": 230},
        {"max_seq_len": 100_000, "p95_itl_ms": 40},
    ] * 16
    with ThreadPoolExecutor(max_workers=4) as executor:
        schedules = list(executor.map(lambda req: controller.recommend_schedule(**req), requests))
    with pytest.raises(FrozenInstanceError):
        schedules[0].mode = "adaptive_quest"
    assert controller.stats() == {
        "schedules_issued": 64,
        "dense_short_count": 16,
        "dense_critical_count": 16,
        "adaptive_quest_count": 32,
        "itl_squeeze_count": 16,
        "quality_boost_count": 16,
        "layer_weights": DEFAULT_PYRAMID_SENSITIVITY_WEIGHTS,
    }
