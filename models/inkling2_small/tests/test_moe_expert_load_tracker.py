"""Check EP routing telemetry and permutations without loading JAX or weights."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

import numpy as np
import pytest

from models.inkling2_small.serving import moe_expert_load_tracker as tracker


def test_lpt_fills_each_chip_and_breaks_ties_by_index():
    counts = np.array([0, 8, 0, 8, 5, 5, 0, 0])

    expert_to_chip, chip_to_experts = tracker.compute_balanced_ep_permutation(counts)

    np.testing.assert_array_equal(chip_to_experts, [[1, 6], [3, 7], [4, 0], [5, 2]])
    np.testing.assert_array_equal(expert_to_chip, [2, 0, 3, 1, 2, 3, 0, 1])


@pytest.mark.parametrize("num_chips", [1, 2, 4, 5])
def test_batched_permutation_preserves_every_expert_and_has_an_inverse(num_chips):
    counts = np.random.default_rng(42).integers(0, 40, size=(12, num_chips * 9))
    counts[0] = 0

    expert_to_chip, chip_to_experts = tracker.compute_balanced_ep_permutation(
        counts, num_chips=num_chips
    )

    assert expert_to_chip.shape == counts.shape
    assert chip_to_experts.shape == (12, num_chips, 9)
    for layer in range(len(counts)):
        np.testing.assert_array_equal(
            np.sort(chip_to_experts[layer].ravel()), np.arange(counts.shape[1])
        )
        np.testing.assert_array_equal(
            expert_to_chip[layer, chip_to_experts[layer]],
            np.repeat(np.arange(num_chips)[:, None], 9, axis=1),
        )
        one_layer = tracker.compute_balanced_ep_permutation(counts[layer], num_chips=num_chips)
        np.testing.assert_array_equal(expert_to_chip[layer], one_layer[0])
        np.testing.assert_array_equal(chip_to_experts[layer], one_layer[1])


def test_tile_rounding_is_per_expert_per_batch_and_padding_is_not_work():
    analyzer = tracker.EP4ExpertLoadAnalyzerV3(num_layers=2, num_experts=8, tile_m=4)
    analyzer.observe_routing_batch(1, np.array([[0, 0, 1, 2], [0, -1, 2, -99]]))
    analyzer.observe_routing_batch(1, np.array([0, 0, 0, 3, 4, 4, 4, 4, 4]))

    report = analyzer.layer_report(1)
    assert report.layer_idx == 1
    assert report.chip_token_assignments == (7, 3, 5, 0)
    assert report.chip_active_tiles == (3, 2, 2, 0)
    assert report.straggler_chip == 0
    assert report.max_over_mean_token_skew == pytest.approx(28 / 15)
    assert report.max_over_mean_tile_skew == pytest.approx(12 / 7)
    assert report.tile_fill_efficiency == pytest.approx(15 / 28)
    assert analyzer.layer_report(0).chip_active_tiles == (0, 0, 0, 0)


def test_rebalance_targets_tile_stragglers_even_when_tokens_peak_elsewhere():
    analyzer = tracker.EP4ExpertLoadAnalyzerV3(num_layers=1, num_experts=8)
    analyzer.observe_routing_batch(0, np.array([0] * 8 + [2, 3]))

    report = analyzer.layer_report(0)
    assert report.chip_token_assignments == (8, 2, 0, 0)
    assert report.chip_active_tiles == (1, 2, 0, 0)
    assert report.straggler_chip == 1

    # The same expert's second invocation costs another tile, even though it
    # has fewer routed tokens in total than expert 0.
    analyzer.observe_routing_batch(0, np.array([2]))
    plan = analyzer.build_rebalance_plan()
    assert plan.before_mean_skew == 3.0
    assert plan.after_mean_skew == 2.0
    np.testing.assert_array_equal(plan.chip_to_experts[0], [[2, 7], [0, 5], [3, 6], [1, 4]])
    assert plan.hot_expert_candidates == ((0, 0, 8 / 11), (0, 2, 2 / 11))
    assert analyzer.layer_report(0).chip_active_tiles == (1, 3, 0, 0)


def test_hot_experts_are_capped_per_layer_and_unseen_layers_do_not_bias_skew():
    analyzer = tracker.EP4ExpertLoadAnalyzerV3(num_layers=3, num_experts=16)
    analyzer.observe_routing_batch(0, np.repeat([0, 1, 2, 3], 17))
    analyzer.observe_routing_batch(1, np.repeat([4, 5, 6, 7], 9))
    analyzer.observe_routing_batch(2, np.full((1, 8), -1))

    plan = analyzer.build_rebalance_plan(top_hot_per_layer=1)
    assert (plan.num_layers, plan.num_experts, plan.num_chips) == (3, 16, 4)
    assert plan.expert_to_chip.shape == (3, 16)
    assert plan.chip_to_experts.shape == (3, 4, 4)
    assert plan.before_mean_skew == 4.0
    assert plan.after_mean_skew == 1.0
    assert plan.hot_expert_candidates == ((0, 0, 0.25), (1, 4, 0.25))
    assert analyzer.build_rebalance_plan(top_hot_per_layer=0).hot_expert_candidates == ()


def test_concurrent_observations_are_all_counted_and_reset_clears_them():
    analyzer = tracker.EP4ExpertLoadAnalyzerV3(num_layers=2, num_experts=8)
    routing = np.array([[0, 2, 4, 6, -1, -1, -1, -1]])

    def observe(layer_idx):
        analyzer.observe_routing_batch(layer_idx, routing)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(observe, [0, 1] * 64))

    for layer_idx in (0, 1):
        report = analyzer.layer_report(layer_idx)
        assert report.chip_token_assignments == report.chip_active_tiles == (64,) * 4
        assert report.straggler_chip == 0
        assert report.tile_fill_efficiency == 1 / 8

    snapshot = analyzer.stats()
    assert snapshot["observed_batches"] == 128
    assert snapshot["total_token_assignments"] == snapshot["total_active_tiles"] == 512
    analyzer.reset()

    assert analyzer.stats()["observed_batches"] == 0
    assert analyzer.stats()["total_token_assignments"] == analyzer.stats()["total_active_tiles"] == 0
    assert snapshot["observed_batches"] == 128
    empty = analyzer.layer_report(0)
    assert empty.chip_token_assignments == empty.chip_active_tiles == (0,) * 4
    assert empty.max_over_mean_token_skew == empty.max_over_mean_tile_skew == 1.0
    assert empty.tile_fill_efficiency == 0.0
    plan = analyzer.build_rebalance_plan()
    assert plan.before_mean_skew == plan.after_mean_skew == 1.0
    assert plan.hot_expert_candidates == ()


@pytest.mark.parametrize(
    "counts", [np.zeros((1, 2, 4)), np.zeros(5), np.array([0, -1, 0, 0]),
               np.array([0, np.inf, 0, 0]), np.zeros(0)],
)
def test_bad_workloads_cannot_produce_placement(counts):
    with pytest.raises(ValueError):
        tracker.compute_balanced_ep_permutation(counts)


def test_invalid_routing_is_rejected_without_changing_telemetry():
    analyzer = tracker.EP4ExpertLoadAnalyzerV3(num_layers=1, num_experts=8)
    with pytest.raises(IndexError):
        analyzer.observe_routing_batch(-1, np.array([0]))
    with pytest.raises(IndexError):
        analyzer.layer_report(1)
    with pytest.raises(ValueError):
        analyzer.observe_routing_batch(0, np.array([0, 8, -1]))
    with pytest.raises(TypeError):
        analyzer.observe_routing_batch(0, np.array([0.5]))
    assert analyzer.stats()["observed_batches"] == 0


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(tracker.__file__).name
    shutil.copyfile(tracker.__file__, source)
    cythonize(
        [str(source)],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert source.with_suffix(".c").stat().st_size > 0
