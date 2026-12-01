"""Check Quest recall adaptation and compiled bucket invariants on the host."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import shutil

import pytest

from models.inkling2_small.serving import quest_page_budget_calibrator as quest


@pytest.mark.parametrize(
    ("pages", "kwargs", "reason"),
    [
        (300, {"is_compaction": True, "task_hint": "exhaustive_audit"}, "compaction_requires_full_attention"),
        (300, {"task_hint": "exhaustive_audit"}, "exhaustive_task_hint"),
        (31, {}, "below_sparse_page_threshold"),
        (0, {}, "below_sparse_page_threshold"),
    ],
)
def test_full_attention_overrides_preserve_every_page(pages, kwargs, reason):
    decider = quest.AdaptiveQuestBudgetCalibratorV3()
    assert decider.recommend_budget("session", total_committed_pages=pages, **kwargs) == (
        quest.QuestBudgetDecisionV3("full_attention", pages, 0, 0.0, reason)
    )


@pytest.mark.parametrize(
    ("pages", "expected"),
    [(32, 16), (64, 16), (65, 32), (128, 32), (129, 64), (256, 64), (257, 96), (320, 96)],
)
def test_default_budget_rounds_up_to_the_first_compiled_bucket(pages, expected):
    report = quest.AdaptiveQuestBudgetCalibratorV3().recommend_budget(
        "unobserved", total_committed_pages=pages
    )
    assert quest.COMPILED_QUEST_PAGE_BUCKETS == (16, 32, 64, 96, 128, 192, 256, 320)
    assert report.mode == "quest_sparse"
    assert report.effective_top_k_pages == expected
    assert report.pages_skipped == pages - expected
    assert report.hbm_bandwidth_savings_ratio == pytest.approx((pages - expected) / pages)


@pytest.mark.parametrize(
    ("buckets", "pages", "kwargs"),
    [
        ((16, 32), 65, {"min_topk_pages": 33}),
        ((64, 128), 64, {}),
        ((16, 32, 64), 100, {"base_sparsity_ratio": 1.0}),
        ((), 256, {}),
    ],
)
def test_missing_adequate_sparse_executable_falls_back_to_full(buckets, pages, kwargs):
    decider = quest.AdaptiveQuestBudgetCalibratorV3(compiled_buckets=buckets, **kwargs)
    report = decider.recommend_budget("session", total_committed_pages=pages)
    assert report == quest.QuestBudgetDecisionV3("full_attention", pages, 0, 0.0, "widened_to_full_attention")


def test_coverage_and_entropy_widen_independently_and_compose():
    decider = quest.AdaptiveQuestBudgetCalibratorV3()
    decider.observe_step_recall_proxy("normal", topk_score_mass_coverage=0.95, output_entropy_nats=3.5)
    decider.observe_step_recall_proxy("diffuse", topk_score_mass_coverage=0.95, output_entropy_nats=4.0)
    decider.observe_step_recall_proxy("missed", topk_score_mass_coverage=0.55)
    decider.observe_step_recall_proxy("both", topk_score_mass_coverage=0.55, output_entropy_nats=4.0)
    expected = {"normal": 96, "diffuse": 128, "missed": 192, "both": 256}
    for session, k in expected.items():
        report = decider.recommend_budget(session, total_committed_pages=320)
        # Base 80 rounds to 96; each signal increases the compiled budget
        # from that baseline and may be amplified by the other signal.
        assert report.effective_top_k_pages == k

    decider.observe_step_recall_proxy("severe", topk_score_mass_coverage=0.0, output_entropy_nats=7.0)
    report = decider.recommend_budget("severe", total_committed_pages=320)
    assert report.mode == "full_attention" and report.reason == "widened_to_full_attention"


def test_ewma_keeps_metrics_independent_and_widens_even_after_one_recovering_step():
    decider = quest.AdaptiveQuestBudgetCalibratorV3(
        ewma_alpha=0.25, compiled_buckets=(16, 32, 48, 64, 80, 96, 128, 192, 256, 320),
    )
    decider.observe_step_recall_proxy("s", topk_score_mass_coverage=0.6, output_entropy_nats=4)
    decider.observe_step_recall_proxy("s", topk_score_mass_coverage=1.0)
    decider.observe_step_recall_proxy("s", output_entropy_nats=0)

    # Coverage is .7, entropy is 3.0. Only coverage widens.
    raw = math.ceil(320 * 0.25 * (0.88 / 0.7) ** 1.5)
    assert 96 < raw <= 128
    assert decider.recommend_budget("s", total_committed_pages=320).effective_top_k_pages == 128

    for _ in range(12):
        decider.observe_step_recall_proxy("s", topk_score_mass_coverage=1.0)
    assert decider.recommend_budget("s", total_committed_pages=320).effective_top_k_pages == 80


def test_zero_coverage_scaling_is_capped_at_four_before_snapping():
    decider = quest.AdaptiveQuestBudgetCalibratorV3(base_sparsity_ratio=0.1)
    decider.observe_step_recall_proxy("s", topk_score_mass_coverage=0)
    budget = decider.recommend_budget("s", total_committed_pages=250)
    assert budget.mode == "quest_sparse" and budget.effective_top_k_pages == 128


def test_session_lru_and_close_never_reuse_another_sessions_signal():
    decider = quest.AdaptiveQuestBudgetCalibratorV3(max_sessions=2)
    for name in ("a", "b"):
        decider.observe_step_recall_proxy(name, topk_score_mass_coverage=0)
    assert decider.recommend_budget("a", total_committed_pages=256).mode == "full_attention"
    decider.observe_step_recall_proxy("c", output_entropy_nats=6)

    assert decider.stats()["active_sessions"] == 2
    assert decider.recommend_budget("b", total_committed_pages=256).effective_top_k_pages == 64
    assert decider.recommend_budget("a", total_committed_pages=256).mode == "full_attention"
    decider.close_session("a")
    decider.close_session("does not exist")
    assert decider.recommend_budget("a", total_committed_pages=256).effective_top_k_pages == 64
    assert decider.stats()["active_sessions"] == 1


def test_invalid_observation_is_atomic_and_absent_signals_do_not_create_sessions():
    decider = quest.AdaptiveQuestBudgetCalibratorV3()
    decider.observe_step_recall_proxy("noop")
    for values in (
        {"topk_score_mass_coverage": -1},
        {"topk_score_mass_coverage": 1.1},
        {"topk_score_mass_coverage": 0, "output_entropy_nats": float("nan")},
        {"output_entropy_nats": -1},
    ):
        with pytest.raises(ValueError):
            decider.observe_step_recall_proxy("bad", **values)
    assert decider.stats()["active_sessions"] == 0
    with pytest.raises(ValueError):
        decider.recommend_budget("bad", total_committed_pages=-1)


def test_reported_budget_always_matches_geometry_and_bandwidth_fraction():
    decider = quest.AdaptiveQuestBudgetCalibratorV3(compiled_buckets=(96, 16, 48, 48, 32))
    buckets = {16, 32, 48, 96}
    for pages in range(512):
        report = decider.recommend_budget("unseen", total_committed_pages=pages)
        if report.mode == "quest_sparse":
            assert report.effective_top_k_pages in buckets
            assert report.effective_top_k_pages < pages
            assert report.effective_top_k_pages >= max(16, math.ceil(pages * 0.25))
        else:
            assert report.effective_top_k_pages == pages
        assert report.pages_skipped == pages - report.effective_top_k_pages
        assert report.hbm_bandwidth_savings_ratio == report.pages_skipped / max(1, pages)


def test_parallel_decisions_count_full_and_sparse_and_average_across_both():
    decider = quest.AdaptiveQuestBudgetCalibratorV3()

    def run(compaction):
        return decider.recommend_budget("shared", total_committed_pages=256, is_compaction=compaction)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run, [False, True] * 100))

    assert decider.stats() == {
        "active_sessions": 0,
        "full_attention_decisions": 100,
        "quest_sparse_decisions": 100,
        "average_hbm_bandwidth_savings_ratio": pytest.approx(0.375),
    }


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(quest.__file__).name
    shutil.copyfile(quest.__file__, source)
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


def test_page_totals_beyond_float_range_recommend_full_attention():
    calibrator = quest.AdaptiveQuestBudgetCalibratorV3()
    for total in (10**400, 10**1200):
        result = calibrator.recommend_budget("large", total_committed_pages=total)
        assert result.mode == "full_attention"
        assert result.effective_top_k_pages == total and result.hbm_bandwidth_savings_ratio == 0
