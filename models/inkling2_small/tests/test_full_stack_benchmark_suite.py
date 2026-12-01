from dataclasses import replace
from math import isfinite
from pathlib import Path
import shutil
import socket

import pytest

from models.inkling2_small.serving import full_stack_benchmark_suite as benchmark
from models.inkling2_small.serving.live_slo_autotune_loop import ClosedLoopServingGovernorV3


def by_subsystem(scorecard):
    return {row.subsystem: row for row in scorecard.rows}


def test_default_scorecard_runs_all_six_behaviors_without_sockets(monkeypatch):
    def unexpected_socket(*args, **kwargs):
        pytest.fail("the CPU scorecard must not open sockets")

    monkeypatch.setattr(socket, "socket", unexpected_socket)
    scorecard = benchmark.FullStackBenchmarkSuiteV3().run_scorecard()
    assert scorecard.passed, [row for row in scorecard.rows if not row.passed]
    assert 0 < scorecard.total_elapsed_ms < 500
    rows = by_subsystem(scorecard)
    assert set(rows) == {
        "radix_subpage_cow",
        "speculative_cascade",
        "closed_loop_governor",
        "kv_allocator_defrag",
        "moe_ep4_balancer",
        "fleet_routing_hedging",
    }
    assert scorecard.summary["subsystems_passed"] == len(rows)
    for row in rows.values():
        assert row.passed and row.detail
        assert isfinite(row.ops_per_sec) and row.ops_per_sec > 0
        assert 0 < row.p50_us <= row.p99_us

    assert rows["radix_subpage_cow"].key_metric_value == 1.0
    assert rows["speculative_cascade"].key_metric_value == 1.0
    assert rows["closed_loop_governor"].key_metric_value == 1.0
    assert rows["kv_allocator_defrag"].key_metric_value > 0
    assert rows["moe_ep4_balancer"].key_metric_value > 0
    assert rows["fleet_routing_hedging"].key_metric_name == "affinity_hit_rate"
    assert rows["fleet_routing_hedging"].key_metric_value == 1.0


def test_a_seed_reproduces_workload_outcomes_without_carrying_state_between_runs():
    suite = benchmark.FullStackBenchmarkSuiteV3(iterations=3, seed=709)
    first = suite.run_scorecard()
    second = suite.run_scorecard()

    assert first.passed and second.passed
    assert first.summary == second.summary
    assert first.summary["iterations"] == 3
    assert first.summary["seed"] == 709
    assert [(r.passed, r.key_metric_value, r.detail) for r in first.rows] == [
        (r.passed, r.key_metric_value, r.detail) for r in second.rows
    ]


def test_scorecard_flags_an_actual_governor_invariant_regression(monkeypatch):
    original_step = ClosedLoopServingGovernorV3.step

    def allow_replay_under_pressure(self, inputs):
        plan = original_step(self, inputs)
        if plan.regime == "memory_emergency":
            return replace(plan, allow_background_replay=True)
        return plan

    monkeypatch.setattr(ClosedLoopServingGovernorV3, "step", allow_replay_under_pressure)
    result = benchmark.FullStackBenchmarkSuiteV3(iterations=1).run_scorecard()
    rows = by_subsystem(result)
    assert not result.passed
    assert not rows["closed_loop_governor"].passed
    assert rows["closed_loop_governor"].key_metric_value == 0.75
    assert all(row.passed for name, row in rows.items() if name != "closed_loop_governor")


def row(name, p99, *, passed=True, detail=""):
    return benchmark.SubsystemBenchmarkRow(name, passed, 100.0, p99 / 2, p99, "hit|rate", 1.0, detail)


def card(*rows):
    return benchmark.FullStackScorecardV3(all(r.passed for r in rows), rows, 10.0, {})


def test_comparison_enforces_p99_ratio_and_invariants_per_subsystem():
    baseline = card(row("slowdown", 10), row("faster", 20), row("broken", 10), row("missing", 10))
    candidate = card(row("slowdown", 21), row("faster", 10), row("broken", 10, passed=False))
    diff = benchmark.compare_scorecards(baseline, candidate)

    assert not diff["passed"]
    assert any("slowdown" in msg and "p99" in msg for msg in diff["regressions"])
    assert any("broken" in msg for msg in diff["regressions"])
    assert any("missing" in msg for msg in diff["regressions"])
    assert any("faster" in msg for msg in diff["improvements"])
    assert benchmark.compare_scorecards(card(row("boundary", 10)), card(row("boundary", 20)))["passed"]


@pytest.mark.parametrize("ratio", [0.5, float("nan"), float("inf")])
def test_invalid_ratio_cannot_disable_regression_gate(ratio):
    with pytest.raises(ValueError):
        benchmark.compare_scorecards(card(), card(), max_p99_regression_ratio=ratio)


def test_markdown_contains_status_timings_and_escaped_metrics():
    scorecard = card(row("healthy", 10), row("bad", 20, passed=False, detail="error|note\nnext line"))
    markdown = benchmark.format_scorecard_markdown(scorecard)
    assert "p99" in markdown
    assert "healthy" in markdown and "PASS" in markdown
    assert "bad" in markdown and "FAIL" in markdown
    assert r"hit\|rate" in markdown
    assert r"error\|note" in markdown
    assert "next line" in markdown


def test_cython_translates_scorecard_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(benchmark.__file__).name
    shutil.copyfile(benchmark.__file__, source)
    cythonize(
        [Extension("_full_stack_benchmark_suite_test", [str(source)])],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    with source.with_suffix(".c").open() as translated:
        assert f"Generated by Cython {cython.__version__}" in translated.readline()
