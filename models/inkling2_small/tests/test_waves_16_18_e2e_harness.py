"""Run production sampling, storage, and fleet control paths entirely on CPU."""

from dataclasses import FrozenInstanceError
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from models.inkling2_small.serving import waves_16_18_e2e_harness as e2e


_PHASES = (
    "sampling_fork_and_logprobs_selection",
    "stateful_responses_and_offline_idle_spooling",
    "nvme_slab_compaction_and_ici_gray_failure",
    "capacity_replay_and_cost_ranking",
)


def test_all_phases_use_real_components_without_opening_network_sockets(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("this harness may not open sockets")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    report = e2e.Waves16To18RuntimeHarnessV3().run_all_phases()

    assert report.passed, [(result.phase, result.detail) for result in report.phases]
    assert tuple(result.phase for result in report.phases) == _PHASES
    assert all(result.passed for result in report.phases)
    assert report.summary_metrics["phases_passed"] == 4
    assert 0 <= report.elapsed_ms < 250, report.elapsed_ms
    with pytest.raises(FrozenInstanceError):
        report.passed = False

    sampling, state, storage, replay = (result.metrics for result in report.phases)
    assert sampling["sampled_branches"] == 4
    assert sampling["sampling_filtered_candidates"] == 2
    assert sampling["verified_accept_branches"] == sampling["verified_reject_branches"] == 2
    assert sampling["schema_valid_branches"] == 3
    assert sampling["winner_choice_index"] == 1 and sampling["most_confident_raw_choice_index"] == 3
    assert sampling["greedy_physical_branches"] == 1 and sampling["greedy_logical_choices"] == 4

    assert state["prior_tokens_reused"] == 5 + sampling["winning_completion_tokens"]
    assert state["prior_tokens_after_instruction_change"] == 0
    assert state["interactive_blocked"] and state["quiet_window_blocked"]
    assert state["idle_leases"] == 2 and state["requeued_leases"] == 1
    assert state["durable_results"] == 4 and state["prefix_groups"] == 2

    assert storage["packed_pages"] == storage["recovered_bit_exact_pages"] == state["prefix_groups"]
    assert storage["orphaned_files_removed"] == 1
    assert storage["ici_shape_count"] == 3
    assert storage["isolated_spike_status"] == "transient_jitter"
    assert storage["gray_failure_action"] == "cordon_gray_failure" and storage["straggler_chip"] == 2

    assert replay["replay_prefix_groups"] == storage["recovered_bit_exact_pages"]
    assert replay["ranked_topologies"] == ("anchor-plus-spot", "four-anchors", "one-anchor")
    assert replay["winning_slo_attainment"] >= 0.95 > replay["underprovisioned_slo_attainment"]
    assert replay["winning_cost_per_million"] < replay["overprovisioned_cost_per_million"]
    assert replay["winning_prefix_hit_rate"] > 0


def test_seed_repeats_metrics_and_markdown_reports_evidence():
    harness = e2e.Waves16To18RuntimeHarnessV3(seed=91)
    first, second = harness.run_all_phases(), harness.run_all_phases()
    assert first.passed and second.passed
    assert first.phases == second.phases
    assert first.summary_metrics == second.summary_metrics
    report_md = e2e.format_waves_16_18_markdown(first)
    assert "**PASS**" in report_md
    assert "winning_slo_attainment" in report_md
    for phase in _PHASES:
        assert phase in report_md


def test_failed_slab_recovery_blocks_replay_without_hiding_the_failure(monkeypatch):
    def fail_read(*args, **kwargs):
        raise ValueError("synthetic corrupt slab")

    monkeypatch.setattr(e2e.NVMeKVStorageCompactorV3, "read_slab_entry", fail_read)
    report = e2e.Waves16To18RuntimeHarnessV3().run_all_phases()
    assert not report.passed
    assert [phase.passed for phase in report.phases] == [True, True, False, False]
    assert "synthetic corrupt slab" in report.phases[2].detail
    assert "nvme_slab_compaction_and_ici_gray_failure" in report.phases[3].detail
    assert "winning_slo_attainment" not in report.summary_metrics
    assert "**FAIL**" in e2e.format_waves_16_18_markdown(report)


def test_markdown_escapes_phase_names_and_metric_values():
    result = e2e.Wave18PhaseResult("phase|name", True, {"sample": "a\nb|c"})
    report = e2e.Waves16To18VerificationReportV3(True, (result,), 1.25, {})
    md = e2e.format_waves_16_18_markdown(report)
    assert "1.25 ms" in md
    assert "| phase\\|name | PASS | sample=a b\\|c |" in md


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "waves_16_18_e2e_harness.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(Path(e2e.__file__))],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
