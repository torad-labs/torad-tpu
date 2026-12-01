"""Verify the Wave 21 protocol and Spot workflows against the CPU implementations."""

from dataclasses import FrozenInstanceError
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from models.inkling2_small.serving import waves_21_spot_and_protocol_e2e as e2e


_PHASES = (
    "count_tokens_digest_cache_and_compaction_advisory",
    "streaming_aho_corasick_stop_holdback",
    "spot_30s_evacuation_and_shared_page_knapsack",
    "peer_kv_push_and_signed_warm_state_recovery",
)


def test_four_linked_phases_pass_on_cpu_without_sockets(monkeypatch):
    def no_sockets(*args, **kwargs):
        pytest.fail("the in-memory harness may not open a socket")

    monkeypatch.setattr(socket, "socket", no_sockets)
    monkeypatch.setattr(socket, "create_connection", no_sockets)
    report = e2e.Wave21ProtocolAndEvacuationHarnessV3().run_all_phases()

    assert report.passed, [(phase.phase, phase.detail) for phase in report.phases]
    assert tuple(phase.phase for phase in report.phases) == _PHASES
    assert all(phase.passed for phase in report.phases)
    assert report.summary_metrics["phases_passed"] == len(_PHASES)
    assert 0 <= report.elapsed_ms < 100, report.elapsed_ms
    with pytest.raises(FrozenInstanceError):
        report.passed = False

    count, streaming, evac, handoff = [phase.metrics for phase in report.phases]
    assert count["count_cache_misses"] == count["count_cache_hits"] == count["full_encode_calls"] == 1
    assert count["input_tokens"] >= int(0.85 * count["advertised_context"])
    assert count["recommend_compaction"] and not count["exceeds_physical_context"]
    assert count["retained_raw_prompt_fields"] == 0
    assert count["breakpoint_ttls"] == ("5m", "1h")
    assert count["effective_session_ttl_seconds"] == 3600
    assert count["cache_read_input_tokens"] + count["cache_creation_input_tokens"] + count["uncached_input_tokens"] == count["input_tokens"]

    assert streaming["matched_streams"] == 4
    assert streaming["stop_prefix_leaks"] == 0
    assert streaming["false_alarm_eos_flushed"]
    assert streaming["unicode_stop_matched"] and streaming["same_start_longest_checked"]

    assert evac["target_peer"] == "anchor-0"
    assert evac["abort_immediately"] == ("background", "offline-batch")
    assert evac["finish_in_place"] == ("interactive-short",)
    assert evac["evacuated_sessions"] == ("critical-long", "interactive-long", "standard-parked")
    assert evac["shared_prefix_pages"] == 2 and evac["unique_pages_to_push"] == evac["anchor_free_pages"] == 5
    assert evac["logical_pages_saved"] == 9
    assert evac["estimated_total_evacuation_ms"] < evac["deadline_budget_ms"] == 24_000
    assert handoff["peer_replica"] == evac["target_peer"]
    assert handoff["pages_sent"] == handoff["pages_received"] == handoff["bit_exact_pages"] == evac["unique_pages_to_push"]
    assert handoff["deduplicated_page_copies"] == evac["logical_pages_saved"] - evac["unique_pages_to_push"]
    assert handoff["parked_turns_restored"] == handoff["continued_turns"] == len(evac["evacuated_sessions"])
    assert handoff["warm_pins_restored"] == 1 and handoff["warm_turn_entries_restored"] == 6
    assert handoff["tampered_warm_state_rejected"] and handoff["tampered_kv_bundle_rejected"]


def test_repeated_seed_reports_the_same_phase_metrics():
    harness = e2e.Wave21ProtocolAndEvacuationHarnessV3(seed=72)
    first, second = harness.run_all_phases(), harness.run_all_phases()
    assert first.passed and second.passed
    assert first.phases == second.phases
    assert first.summary_metrics == second.summary_metrics
    markdown = e2e.format_wave_21_markdown(first)
    assert "**PASS**" in markdown and "estimated_total_evacuation_ms" in markdown
    assert all(phase in markdown for phase in _PHASES)


def test_plan_failure_is_reported_and_the_peer_is_not_claimed(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic plan failure")

    monkeypatch.setattr(e2e.SpotPreemptionEvacuatorV3, "build_evacuation_plan", fail)
    report = e2e.Wave21ProtocolAndEvacuationHarnessV3().run_all_phases()
    assert not report.passed
    assert tuple(phase.passed for phase in report.phases) == (True, True, False, False)
    assert "synthetic plan failure" in report.phases[2].detail
    assert _PHASES[2] in report.phases[3].detail
    assert "pages_received" not in report.summary_metrics
    assert "**FAIL**" in e2e.format_wave_21_markdown(report)


def test_markdown_escapes_phase_and_evidence_cells():
    phase = e2e.Wave21PhaseResult("holds|back", True, {"chunks": "safe\n|clean"})
    report = e2e.Wave21VerificationReportV3(True, (phase,), 1.25, {})
    rendered = e2e.format_wave_21_markdown(report)
    assert "| holds\\|back | PASS | chunks=safe \\|clean |" in rendered
    assert "1.25 ms" in rendered


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "waves_21_spot_and_protocol_e2e.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(Path(e2e.__file__))],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
