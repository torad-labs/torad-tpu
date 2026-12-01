"""Public-contract tests for the real CPU serving lifecycle."""
from dataclasses import FrozenInstanceError, replace

import pytest

from models.inkling2_small.serving.multi_wave_e2e_harness import (
    MultiWaveServingHarnessV3,
    format_e2e_report_markdown,
)


@pytest.mark.parametrize(("page_size", "num_agents", "seed"), [(64, 8, 42), (7, 4, 73), (2, 1, 5)])
def test_cpu_lifecycle_preserves_state_through_restart_and_spot_drain(
    tmp_path, page_size, num_agents, seed,
):
    report = MultiWaveServingHarnessV3(
        work_dir=tmp_path, page_size=page_size, seed=seed,
    ).run_full_lifecycle_scenario(num_agents=num_agents)
    assert report.passed, format_e2e_report_markdown(report)
    assert report.elapsed_ms >= 0
    phases = {phase.phase: phase.metrics for phase in report.phases}
    assert all(phase.passed for phase in report.phases)

    fork = phases["prefix_and_cow"]
    assert fork["cow_forks"] == 4
    assert fork["fork_matched_tokens"] % page_size != 0
    assert fork["pinned_system_pages"] == 1

    restart = phases["tiering_and_restart"]
    assert restart["host_only_pages"] == restart["nvme_spills"] == restart["restored_pages"] == 2
    assert restart["restored_pins"] == restart["restored_turns"] == 1
    assert restart["restart_resumed_tokens"] == fork["fork_matched_tokens"]

    drain = phases["spot_drain"]
    assert drain["source_health_status"] == 503
    assert drain["resumed_turns"] == drain["negotiations"] == num_agents
    assert drain["pages_sent"] == num_agents + 1
    assert drain["pages_deduped"] == 2 * num_agents - 1
    assert drain["wire_bytes"] > 0

    compaction = phases["proactive_compaction"]
    assert compaction["compaction_tokens_saved"] > compaction["compaction_original_tokens"] / 2
    assert compaction["compaction_tokens_saved"] == (
        compaction["compaction_original_tokens"] - compaction["compaction_rewritten_tokens"]
    )

    draft = phases["draft_and_slo"]
    assert draft["repo_tokens_accepted"] > 0
    assert draft["grammar_tokens_accepted"] > 0
    assert draft["goodput_requests"] == num_agents
    assert draft["goodput_ratio"] == pytest.approx(num_agents / (num_agents + 1))
    assert draft["jains_fairness_index"] == pytest.approx(0.9)
    assert "inkling_goodput_ratio" in draft["prometheus"]
    assert "inkling_jains_fairness_index 0.9" in draft["prometheus"]


def test_repeated_runs_have_the_same_results_and_leave_existing_files_alone(tmp_path):
    marker = tmp_path / "existing-file"
    marker.write_text("keep")
    harness = MultiWaveServingHarnessV3(work_dir=str(tmp_path), page_size=9, seed=17)
    first = harness.run_full_lifecycle_scenario(num_agents=4)
    second = harness.run_full_lifecycle_scenario(num_agents=4)
    assert first.passed, format_e2e_report_markdown(first)
    assert first.phases == second.phases
    assert first.summary_metrics == second.summary_metrics
    assert marker.read_text() == "keep"


def test_report_is_frozen_and_markdown_surfaces_the_phase_and_failure():
    report = MultiWaveServingHarnessV3().run_full_lifecycle_scenario(num_agents=4)
    assert report.passed, format_e2e_report_markdown(report)
    phase = report.phases[0]
    with pytest.raises(FrozenInstanceError):
        report.passed = False
    with pytest.raises(FrozenInstanceError):
        phase.passed = False
    assert "PASS" in format_e2e_report_markdown(report)
    failed = replace(report, passed=False, phases=(replace(phase, passed=False, detail="missing | cache"),))
    markdown = format_e2e_report_markdown(failed)
    assert "FAIL" in markdown
    assert phase.phase in markdown
    assert "missing | cache" in markdown or r"missing \| cache" in markdown


def test_invalid_workload_cannot_silently_skip_lifecycle_checks():
    with pytest.raises(ValueError, match="page_size"):
        MultiWaveServingHarnessV3(page_size=1)
    with pytest.raises(ValueError, match="num_agents"):
        MultiWaveServingHarnessV3().run_full_lifecycle_scenario(num_agents=0)
