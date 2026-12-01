"""Verify the Waves 22–23 scenarios through each real host-side component."""

from dataclasses import FrozenInstanceError, asdict
import json
from pathlib import Path
import shutil
import socket

import pytest

from models.inkling2_small.serving import waves_22_23_e2e_harness as harness


_PHASES = (
    "idempotency_singleflight_and_transient_retry",
    "signed_thinking_and_utf8_surrogate_streaming",
    "hysteresis_kv_precision_and_canary_circuit",
    "quest_sparse_budget_recall_adaptation",
)


def test_harness_passes_all_four_real_workflows_without_network(monkeypatch):
    def no_network(*_args, **_kwargs):
        pytest.fail("the CPU harness must not open sockets")

    monkeypatch.setattr(socket, "socket", no_network)
    report = harness.Waves22To23RuntimeHarnessV3().run_all_phases()

    assert report.passed, [(phase.phase, phase.detail) for phase in report.phases]
    assert tuple(phase.phase for phase in report.phases) == _PHASES
    assert all(phase.passed and not phase.detail for phase in report.phases)
    assert report.elapsed_ms >= 0.0
    assert report.summary_metrics == {"seed": 37, "phases_total": 4, "phases_passed": 4, "phases_failed": 0}

    idem, thinking, precision, quest = (phase.metrics for phase in report.phases)
    assert idem["concurrent_leaders"] == 1 and idem["concurrent_followers"] == 3
    assert idem["replay_status_code"] == 200 and idem["transient_status_code"] == 503
    assert idem["retry_action"] == "leader_execute" and idem["stale_completion_ignored"]
    assert idem["payload_conflict"] == "conflict_payload_mismatch"
    assert idem["stream_conflict"] == "conflict_stream_in_flight"

    assert thinking["healed_text"] == "Probe 🚀 and 💡."
    assert thinking["repaired_surrogate_pairs"] == 1 and thinking["replaced_malformed_units"] == 0
    assert thinking["signature_delta_type"] == "signature_delta"
    assert thinking["verified_blocks"] == thinking["tampered_blocks_stripped"] == 1

    assert precision["hysteresis_modes"] == ("int8", "hybrid_int4", "hybrid_int4", "int8")
    assert precision["compaction_reason"] == "compaction_protected_int8"
    assert precision["critical_modes"] == ("int8", "hybrid_int4")
    assert precision["canary_eligibility_after_pass"] == (False, False, True)
    assert precision["canary_recovery_modes"] == ("int8", "int8", "hybrid_int4")

    assert quest["initial_sparse_pages"] == 64 and quest["initial_savings_ratio"] == 0.75
    assert quest["widened_sparse_pages"] == 96
    assert quest["diffuse_reason"] == "widened_to_full_attention"
    assert quest["compaction_reason"] == "compaction_requires_full_attention"
    assert quest["active_sessions_after_close"] == 0


def test_same_seed_is_repeatable_and_report_can_be_serialized():
    runner = harness.Waves22To23RuntimeHarnessV3(seed=42)
    first = runner.run_all_phases()
    again = runner.run_all_phases()
    assert first.passed and again.passed
    assert first.phases == again.phases
    assert first.summary_metrics == again.summary_metrics
    assert first.summary_metrics["seed"] == 42
    assert json.loads(json.dumps(asdict(first)))["passed"] is True
    with pytest.raises(FrozenInstanceError):
        first.passed = False


def test_a_forbidden_signature_event_fails_its_phase_but_not_the_others(monkeypatch):
    original = harness.ThinkingBlockSignatureCodecV3.format_sse_signature_delta

    def corrupt_event(index, signature):
        event = original(index, signature)
        event["delta"]["type"] = "thinking_delta"
        return event

    monkeypatch.setattr(
        harness.ThinkingBlockSignatureCodecV3, "format_sse_signature_delta", staticmethod(corrupt_event)
    )
    report = harness.Waves22To23RuntimeHarnessV3().run_all_phases()
    failures = [phase for phase in report.phases if not phase.passed]
    assert not report.passed and report.summary_metrics["phases_passed"] == 3
    failed, = failures
    assert failed.phase == _PHASES[1]
    assert "signature" in failed.detail.lower()
    assert failed.detail in harness.format_waves_22_23_markdown(report)


def test_markdown_reports_workflow_evidence_and_limits_to_host_verification():
    markdown = harness.format_waves_22_23_markdown(harness.Waves22To23RuntimeHarnessV3().run_all_phases())
    assert markdown.startswith("# Waves 22–23 Verification")
    assert "PASS" in markdown and "CPU" in markdown
    assert all(phase in markdown for phase in _PHASES)
    assert "signature_delta" in markdown and "widened_to_full_attention" in markdown
    assert markdown.endswith("\n")


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(harness.__file__).name
    shutil.copyfile(harness.__file__, source)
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
