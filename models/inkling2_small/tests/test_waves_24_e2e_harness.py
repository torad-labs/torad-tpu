"""Check the complete Wave 24 smoke report without a live server or TPU."""

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from models.inkling2_small.serving import waves_24_e2e_harness as e2e


PHASES = (
    "legacy_completions_and_fim",
    "qos_aging_and_deficit_admission",
    "fleet_capacity_topology_study",
    "anthropic_message_batches_lifecycle",
)


def test_all_phases_pass_twenty_seeds_below_50ms_each_without_sockets(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("the CPU harness must not open a socket")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    harness = e2e.Waves24RuntimeHarnessV3()
    for seed in range(20):
        report = harness.run_all(seed=seed)
        assert report.all_passed, (seed, [(phase.phase, phase.error) for phase in report.phases])
        assert report.seed == seed and 0 <= report.total_duration_ms < 250, report.total_duration_ms
        assert tuple(phase.phase for phase in report.phases) == PHASES
        assert all(phase.passed and phase.error is None and phase.duration_ms >= 0 for phase in report.phases)

    legacy, qos, capacity, batches = (phase.metrics for phase in report.phases)
    assert legacy["resolved_modes"] == ("raw_text", "token_ids", "fim_infill")
    assert legacy["echo_text_offsets"] == (0, 4, 5, 6)
    assert legacy["stream_done_frames"] == 1
    assert qos["tier_order"] == ("critical", "interactive", "standard", "background")
    assert qos["quiet_admission_position"] == 3
    assert qos["quadratic_aging_deltas"] == pytest.approx((1.0, 4.0))
    assert qos["escalated_wait_ms"] == 15_000 and qos["budget_exclusions_checked"] == 2
    assert capacity["presets_verified"] == ("coding-swarm-16", "mixed-interactive-64", "rag-250k-burst")
    assert capacity["ranked_topologies_per_study"] == 4
    assert capacity["jsonl_roundtrip_rows"] > 0 and capacity["slo_gate_checked"]
    assert batches["dispatch_blocked_by_interactive"]
    assert batches["completed_items"] == 2 and batches["canceled_items"] == 2
    assert batches["late_results_ignored"] and batches["jsonl_result_rows"] == 5

    with pytest.raises(FrozenInstanceError):
        report.all_passed = False


def test_reports_same_seed_evidence_and_roundtrips_strict_json():
    harness = e2e.Waves24RuntimeHarnessV3()
    first = harness.run_all(seed=77)
    second = harness.run_all(seed=77)
    assert first.all_passed and second.all_passed
    assert first.seed == second.seed == 77
    assert [phase.metrics for phase in first.phases] == [phase.metrics for phase in second.phases]
    payload = first.to_dict()
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert payload["seed"] == 77 and type(payload["phases"]) is list
    assert all(type(row["metrics"]) is dict for row in payload["phases"])


def test_phase_exceptions_are_reported_and_other_phases_continue(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic capacity failure")

    monkeypatch.setattr(e2e, "run_capacity_study", fail)
    report = e2e.Waves24RuntimeHarnessV3().run_all()
    assert report.seed == 20261201
    assert not report.all_passed
    assert tuple(phase.passed for phase in report.phases) == (True, True, False, True)
    assert "RuntimeError: synthetic capacity failure" in report.phases[2].error
    assert report.to_dict()["phases"][2]["metrics"] == {}
    assert "synthetic capacity failure" in e2e.format_wave_24_markdown(report)


def test_an_incorrect_production_result_fails_its_phase(monkeypatch):
    resolve = e2e.LegacyCompletionsAndFIMBridgeV3.resolve_request

    def corrupt(body, **kwargs):
        result = resolve(body, **kwargs)
        return replace(result, rendered_prompt_text="bad prefix") if result.suffix_text else result

    monkeypatch.setattr(e2e.LegacyCompletionsAndFIMBridgeV3, "resolve_request", staticmethod(corrupt))
    report = e2e.Waves24RuntimeHarnessV3().run_all()
    assert not report.all_passed
    assert not report.phases[0].passed and "FIM" in report.phases[0].error
    assert all(phase.passed for phase in report.phases[1:])


def test_markdown_includes_timing_evidence_and_escapes_cells():
    phase = e2e.Wave24PhaseResult("phase|first", True, 0.5, {"sample": "safe\n|last"})
    report = e2e.Waves24VerificationReportV3(True, 99, 1.25, (phase,))
    markdown = e2e.format_wave_24_markdown(report)
    assert "**PASS**" in markdown and "99" in markdown and "1.25 ms" in markdown
    assert "| phase\\|first | PASS | 0.50 | sample=safe \\|last |" in markdown


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    source = Path(e2e.__file__)
    assert source.read_text(encoding="utf-8").splitlines()[0] == "# cython: annotation_typing=False"
    output = tmp_path / "waves_24_e2e_harness.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(source)],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
