"""Exercise Wave 27 CPU reports, failure isolation and binary translation."""

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from models.inkling2_small.serving import waves_27_e2e_harness as e2e


_PHASES = (
    "w3c_traceparent_and_otlp_genai_spans",
    "deadline_budget_prefill_viability_and_propagation",
    "tool_safe_conversation_compaction_advisory",
    "wave_26_regression_continuity",
)


def test_eighteen_seeds_pass_below_50ms_each_without_sockets(monkeypatch):
    def forbidden_socket(*args, **kwargs):
        pytest.fail("the harness must not open sockets")

    monkeypatch.setattr(socket, "socket", forbidden_socket)
    monkeypatch.setattr(socket, "create_connection", forbidden_socket)
    for seed in range(18):
        report = e2e.Waves27RuntimeHarnessV3.run_all_phases(seed=seed)
        assert report.passed, (seed, [(phase.phase, phase.error) for phase in report.phases])
        assert report.seed == seed and 0 <= report.total_duration_ms < 500, report.total_duration_ms
        assert tuple(phase.phase for phase in report.phases) == _PHASES
        assert all(phase.passed and phase.error is None and phase.duration_ms >= 0 for phase in report.phases)
    with pytest.raises(FrozenInstanceError):
        report.passed = False
    trace, deadline, compaction, nested = (phase.metrics for phase in report.phases)
    assert trace["invalid_traceparents_rejected"] >= 2
    assert trace["invalid_tracestates_dropped"] >= 2
    assert trace["otlp_server_spans_drained"] == 1 and trace["sensitive_values_exported"] == 0
    assert deadline["budget_source_precedence"] == (
        "torad_budget_ms", "stainless_timeout_s", "request_timeout_s", "default",
    )
    assert deadline["prefill_rejection_status"] == 504 and deadline["optimistic_boundary_accepted"]
    initial, elapsed, hop, expired = deadline["downstream_budgets_ms"]
    assert initial > elapsed > hop > expired == 0
    assert compaction["urgency_tiers"] == ("none", "soft_compact_soon", "hard_compact_now", "over_limit")
    assert compaction["preserved_leading_instructions"] == 2 and compaction["split_tool_groups"] == 0
    assert compaction["protocols_checked"] == ("openai", "anthropic")
    for wave in (26, 25, 24):
        assert nested[f"wave{wave}_seed"] == report.seed
        assert nested[f"wave{wave}_phases_passed"] == 4


def test_seed_repeats_evidence_and_report_round_trips_strict_json():
    run = e2e.Waves27RuntimeHarnessV3.run_all_phases
    first, second = run(seed=123), run(seed=123)
    assert first.passed and second.passed
    assert [phase.metrics for phase in first.phases] == [phase.metrics for phase in second.phases]
    payload = first.to_dict()
    assert payload["passed"] and payload["seed"] == 123 and type(payload["phases"]) is list
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    markdown = e2e.format_wave_27_markdown(first)
    assert "**PASS**" in markdown and all(phase in markdown for phase in _PHASES)


def test_expired_budget_propagation_regression_fails_only_deadline_phase(monkeypatch):
    original = e2e.DeadlineBudgetPropagatorV3.format_downstream_headers

    def renew_expired(self, budget):
        headers = original(self, budget)
        if self.remaining_seconds(budget) == 0:
            return {"X-Torad-Remaining-Budget-Ms": "100"}
        return headers

    monkeypatch.setattr(e2e.DeadlineBudgetPropagatorV3, "format_downstream_headers", renew_expired)
    report = e2e.Waves27RuntimeHarnessV3.run_all_phases()
    assert report.seed == 20261201 and not report.passed
    assert tuple(phase.passed for phase in report.phases) == (True, False, True, True)
    assert "expired" in report.phases[1].error
    assert report.to_dict()["phases"][1]["metrics"] == {}
    assert "**FAIL**" in e2e.format_wave_27_markdown(report)


def test_wave26_failure_surfaces_nested_phase_without_hiding_wave27_checks(monkeypatch):
    previous = e2e.Waves26RuntimeHarnessV3.run_all_phases

    def broken(*, seed):
        report = previous(seed=seed)
        phase = replace(report.phases[2], passed=False, error="synthetic coalescing regression")
        return replace(report, passed=False, phases=(*report.phases[:2], phase, report.phases[3]))

    monkeypatch.setattr(e2e.Waves26RuntimeHarnessV3, "run_all_phases", staticmethod(broken))
    report = e2e.Waves27RuntimeHarnessV3.run_all_phases(seed=12)
    assert not report.passed and tuple(phase.passed for phase in report.phases) == (True, True, True, False)
    assert "adaptive_sse_zero_ttft_coalescing" in report.phases[3].error
    assert "synthetic coalescing regression" in report.phases[3].error


def test_markdown_escapes_table_cells_and_shows_phase_duration():
    phase = e2e.Wave27PhaseResult("one|two", True, 0.25, {"note": "safe\n|last"})
    report = e2e.Waves27VerificationReportV3(True, 7, 1.5, (phase,))
    markdown = e2e.format_wave_27_markdown(report)
    assert "| one\\|two | PASS | 0.25 | note=safe \\|last |" in markdown
    assert "1.50 ms" in markdown


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    source = Path(e2e.__file__)
    assert source.read_text(encoding="utf-8").splitlines()[0] == "# cython: annotation_typing=False"
    output = tmp_path / "waves_27_e2e_harness.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(source)],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
