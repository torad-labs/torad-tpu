"""Verify Wave 25 and Wave 24 continuity on CPU without network access."""

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from models.inkling2_small.serving import waves_25_e2e_harness as e2e


_PHASES = (
    "cross_protocol_tool_choice_and_parallel_clamping",
    "cache_aware_rate_limiter_and_sdk_headers",
    "hot_prefix_hrw_selective_replication",
    "wave_24_regression_continuity",
)


def test_all_phases_across_eighteen_seeds_stay_under_50ms_without_sockets(monkeypatch):
    def forbidden_socket(*args, **kwargs):
        pytest.fail("the CPU verification harness must not open a socket")

    monkeypatch.setattr(socket, "socket", forbidden_socket)
    monkeypatch.setattr(socket, "create_connection", forbidden_socket)
    harness = e2e.Waves25RuntimeHarnessV3()
    for seed in range(18):
        report = harness.run_all_phases(seed=seed)
        assert report.passed, (seed, [(phase.phase, phase.error) for phase in report.phases])
        assert report.seed == seed and 0 <= report.total_duration_ms < 250, report.total_duration_ms
        assert tuple(phase.phase for phase in report.phases) == _PHASES
        assert all(phase.passed and phase.error is None and phase.duration_ms >= 0 for phase in report.phases)
    with pytest.raises(FrozenInstanceError):
        report.passed = False

    tools, quota, replication, continuity = [phase.metrics for phase in report.phases]
    assert tools["protocols_verified"] == ("openai_chat", "openai_responses", "anthropic_messages")
    assert tools["none_stripped_calls"] == tools["required_protocols_enforced"] == 3
    assert tools["named_single_tool_plans"] == 3 and tools["clamped_parallel_calls"] == 6
    assert quota["weighted_input_tokens"] == 50
    assert quota["atomic_denial_dimensions"] == ("output_tokens", "input_tokens", "requests")
    assert quota["output_tokens_refunded"] == 25 and quota["bounded_output_debt_tokens"] == 60
    assert quota["openai_retry_after"] == quota["anthropic_retry_after"] == "25"
    assert replication["scale_up_factors"] == (1, 1, 2, 2, 3)
    assert replication["warm_hint_factors"] == (2, 3)
    assert replication["warm_selected_rank"] == 3 and replication["least_loaded_selected_rank"] == 2
    assert replication["scale_down_factors"] == (3, 3, 2, 2, 1)
    assert replication["remaining_active_leases"] == 0
    assert continuity["wave24_phases_passed"] == 4 and continuity["wave24_seed"] == report.seed


def test_same_seed_metrics_repeat_and_report_is_strict_json():
    first = e2e.Waves25RuntimeHarnessV3.run_all_phases(seed=198)
    second = e2e.Waves25RuntimeHarnessV3.run_all_phases(seed=198)
    assert first.passed and second.passed
    assert [phase.metrics for phase in first.phases] == [phase.metrics for phase in second.phases]
    payload = first.to_dict()
    assert type(payload["phases"]) is list
    assert payload["passed"] is True and payload["seed"] == 198
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    markdown = e2e.format_wave_25_markdown(first)
    assert "**PASS**" in markdown and all(name in markdown for name in _PHASES)


def test_an_incorrect_header_is_captured_without_failing_other_phases(monkeypatch):
    original = e2e.MultiDimensionalRateLimiterV3.format_openai_headers

    def corrupt(decision):
        return {**original(decision), "x-ratelimit-remaining-tokens": "incorrect"}

    monkeypatch.setattr(e2e.MultiDimensionalRateLimiterV3, "format_openai_headers", staticmethod(corrupt))
    report = e2e.Waves25RuntimeHarnessV3.run_all_phases()
    assert not report.passed and report.seed == 20261201
    assert tuple(phase.passed for phase in report.phases) == (True, False, True, True)
    assert "OpenAI" in report.phases[1].error and report.phases[1].metrics == {}
    assert "**FAIL**" in e2e.format_wave_25_markdown(report)


def test_wave24_regression_names_failing_phase_without_hiding_new_coverage(monkeypatch):
    runtime = e2e.Waves24RuntimeHarnessV3.run_all

    def fail_nested(*, seed):
        nested = runtime(seed=seed)
        failed = replace(nested.phases[0], passed=False, error="synthetic regression")
        return replace(nested, all_passed=False, phases=(failed, *nested.phases[1:]))

    monkeypatch.setattr(e2e.Waves24RuntimeHarnessV3, "run_all", staticmethod(fail_nested))
    report = e2e.Waves25RuntimeHarnessV3.run_all_phases(seed=1)
    assert not report.passed and tuple(phase.passed for phase in report.phases) == (True, True, True, False)
    assert "legacy_completions_and_fim" in report.phases[3].error
    assert "synthetic regression" in report.phases[3].error


def test_markdown_escapes_evidence_and_includes_phase_timing():
    phase = e2e.Wave25PhaseResult("phase|name", True, 0.125, {"note": "first\n|last"})
    report = e2e.Waves25VerificationReportV3(True, 7, 1.5, (phase,))
    markdown = e2e.format_wave_25_markdown(report)
    assert "| phase\\|name | PASS | 0.12 | note=first \\|last |" in markdown
    assert "1.50 ms" in markdown


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    source = Path(e2e.__file__)
    assert source.read_text(encoding="utf-8").splitlines()[0] == "# cython: annotation_typing=False"
    output = tmp_path / "waves_25_e2e_harness.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(source)],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
