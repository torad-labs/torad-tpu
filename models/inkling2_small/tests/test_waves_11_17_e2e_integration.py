"""Run the four linked production scenarios on CPU with no network interfaces."""

from dataclasses import FrozenInstanceError
from pathlib import Path
import json
import socket
import subprocess
import sys

import pytest

from models.inkling2_small.serving import kv_page_checksum_scrubber
from models.inkling2_small.serving import waves_11_17_e2e_integration as e2e


PHASES = (
    "admission_quota_and_loop_safety",
    "reasoning_and_schema_generation",
    "kv_integrity_topology_and_jit_promotion",
    "artifact_preflight_upgrade_and_alerts",
)


def test_all_governance_phases_use_production_components_without_sockets(monkeypatch):
    def unexpected_socket(*args, **kwargs):
        pytest.fail("the CPU harness must not open a socket")

    monkeypatch.setattr(socket, "socket", unexpected_socket)
    monkeypatch.setattr(socket, "create_connection", unexpected_socket)
    report = e2e.ExtendedFleetGovernanceHarnessV3().run_all_phases()

    assert report.passed, [(phase.phase, phase.detail) for phase in report.phases]
    assert tuple(phase.phase for phase in report.phases) == PHASES
    assert all(phase.passed for phase in report.phases)
    assert report.summary_metrics["phases_passed"] == len(PHASES)
    assert 0 <= report.elapsed_ms < 300, report.elapsed_ms
    with pytest.raises(FrozenInstanceError):
        report.passed = False

    admission, generation, integrity, rollout = [phase.metrics for phase in report.phases]
    assert admission["context_rejections"] == admission["compaction_bypasses"] == 1
    assert (admission["tool_warning_repeats"], admission["tool_rejection_repeats"]) == (3, 6)
    assert admission["quota_soft_tier"] == "background"
    assert admission["quota_hard_status"] == 429
    assert admission["quota_reconciled_units"] < admission["quota_reserved_units"]
    assert admission["openai_cached_tokens"] == admission["anthropic_cache_read_tokens"] == 4
    assert admission["openai_prompt_tokens"] == sum(
        admission[name] for name in ("anthropic_cache_read_tokens",
                                    "anthropic_cache_creation_tokens",
                                    "anthropic_uncached_input_tokens")
    )

    assert generation["reasoning_budget_tokens"] == admission["openai_completion_tokens"]
    assert generation["thinking_closed_at_tokens"] == 4
    assert generation["decode_loop_period"] == 2
    assert generation["schema_jump_tokens"] > 0
    assert generation["schema_validated"] and generation["schema_rejected_extra_key"]

    assert integrity["scrub_checked_pages"] == 3
    assert integrity["quarantined_pages"] == integrity["evicted_corrupt_pages"] == 2
    assert integrity["topology_private_fields_exposed"] == 0
    assert integrity["host_pages"] == integrity["nvme_pages"] == integrity["host_nvme_mirrors"] == 1
    assert integrity["hbm_pages_after"] == integrity["hbm_pages_before"] + generation["schema_page_count"]
    assert integrity["learned_shell_p50_s"] == integrity["observed_shell_pause_s"]
    assert integrity["jit_promoted_pages"] == generation["schema_page_count"] == 1

    assert rollout["artifact_valid"] and rollout["truncated_artifact_rejected"]
    assert rollout["failed_preflight_blocked"]
    assert rollout["cutover_order"] == ("spot", "anchor")
    assert rollout["rollback_restored_old_routing"]
    assert rollout["rollback_kept_upgraded"] == ("spot",)
    assert rollout["prometheus_replica_samples"] == 2
    assert rollout["alert_transitions"] == ("pending", "firing", "resolved")


def test_same_seed_replays_metrics_and_reports_no_run_state():
    harness = e2e.ExtendedFleetGovernanceHarnessV3(seed=71)
    first = harness.run_all_phases()
    second = harness.run_all_phases()

    assert first.passed and second.passed
    assert first.phases == second.phases
    assert first.summary_metrics == second.summary_metrics
    assert json.loads(json.dumps(first.summary_metrics))["phases_passed"] == 4


def test_failed_phase_reports_the_cause_and_does_not_claim_a_cutover(monkeypatch):
    def fail_scrub(*args, **kwargs):
        raise RuntimeError("synthetic scrub read failed")

    monkeypatch.setattr(kv_page_checksum_scrubber.KVPageIntegrityScrubberV3,
                        "run_idle_scrub_tick", fail_scrub)
    report = e2e.ExtendedFleetGovernanceHarnessV3().run_all_phases()

    assert not report.passed
    assert [phase.passed for phase in report.phases] == [True, True, False, False]
    assert "synthetic scrub read failed" in report.phases[2].detail
    assert "kv_integrity_topology_and_jit_promotion" in report.phases[3].detail
    assert "cutover_order" not in report.summary_metrics
    markdown = e2e.format_governance_e2e_markdown(report)
    assert "**FAIL**" in markdown
    assert "synthetic scrub read failed" in markdown


def test_markdown_includes_the_phase_verdict_and_evidence_and_escapes_cells():
    phase = e2e.GovernancePhaseResult("phase|one", True, {"signal": "safe\n|sample"})
    report = e2e.ExtendedGovernanceReportV3(True, (phase,), 12.5, {"phases_passed": 1})
    markdown = e2e.format_governance_e2e_markdown(report)

    assert "**PASS**" in markdown and "12.50 ms" in markdown
    assert "| phase\\|one | PASS | signal=safe \\|sample |" in markdown


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "waves_11_17_e2e_integration.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(Path(e2e.__file__))],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
