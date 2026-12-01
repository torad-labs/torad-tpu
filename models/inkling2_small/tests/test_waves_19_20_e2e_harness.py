"""Run the Waves 19–20 verification workflows against the real CPU components."""

from dataclasses import FrozenInstanceError, asdict, replace
import json
from pathlib import Path
import shutil
import socket

import pytest

from models.inkling2_small.serving import waves_19_20_e2e_harness as harness


_PHASES = (
    "streaming_responses_and_tool_call_healing",
    "anthropic_cache_breakpoints_and_ttl_accounting",
    "bloom_kv_directory_and_spillover_handoff_routing",
    "traffic_warmup_shield_and_draft_arbitration",
)


def test_harness_verifies_end_to_end_workflows_without_network(monkeypatch):
    def network_called(*_args, **_kwargs):
        pytest.fail("CPU verification must not access the network")

    monkeypatch.setattr(socket, "socket", network_called)
    report = harness.Waves19To20RuntimeHarnessV3().run_all_phases()

    assert report.passed, [(phase.phase, phase.detail) for phase in report.phases]
    assert tuple(phase.phase for phase in report.phases) == _PHASES
    assert all(phase.passed and not phase.detail for phase in report.phases)
    assert report.elapsed_ms >= 0
    assert report.summary_metrics == {
        "seed": 29, "phases_total": 4, "phases_passed": 4, "phases_failed": 0,
    }

    events, cache, routing, warmup = (phase.metrics for phase in report.phases)
    assert events["non_strict_status"] == "repaired_syntactic"
    assert events["strict_status"] == "invalid_json"
    assert events["resumed_prefix_tokens"] > 0
    assert events["turn1_sse_frames"] > 0 and events["turn2_sse_frames"] > 0

    assert cache["resolved_offsets"] == (3, 6, 9, 12)
    assert cache["cold_usage"]["cache_creation"] == {
        "ephemeral_1h_input_tokens": 6, "ephemeral_5m_input_tokens": 6,
    }
    assert cache["resumed_usage"]["cache_read_input_tokens"] == 9
    assert cache["resumed_usage"]["cache_creation"] == {
        "ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 4,
    }

    assert routing["routing_strategies"] == (
        "primary_warm", "redirected_to_warm_peer", "cold_target_with_donor_handoff",
    )
    assert routing["handoff_headers"]["X-Torad-KV-Donor-Replica"] == routing["warm_peer"]
    assert routing["handoff_headers"]["X-Torad-KV-Donor-Pages"] == "6"

    assert warmup["active_prefill_action"] == warmup["active_decode_action"] == "pad_to_compiled"
    assert warmup["idle_decode_action"] == "compile_cold"
    assert warmup["cold_stalls_avoided"] == 2
    assert warmup["cpu_draft_sources"] == ("schema_jump", "tool_grammar", "local_pld", "repo_span")
    assert warmup["draft_modes"] == ("cpu_token_verify", "dspark_hybrid", "plain")
    assert warmup["itl_fallback_reason"] == "plain_itl_fallback"


def test_same_seed_replays_metrics_and_report_is_serializable():
    runner = harness.Waves19To20RuntimeHarnessV3(seed=17)
    first = runner.run_all_phases()
    repeat = runner.run_all_phases()
    changed = harness.Waves19To20RuntimeHarnessV3(seed=18).run_all_phases()
    assert first.passed and repeat.passed and changed.passed
    assert first.phases == repeat.phases and first.summary_metrics == repeat.summary_metrics
    assert changed.summary_metrics["seed"] == 18
    assert json.loads(json.dumps(asdict(first)))["passed"] is True
    with pytest.raises(FrozenInstanceError):
        first.passed = False


def test_component_regression_is_visible_and_other_phases_still_run(monkeypatch):
    original = harness.ResponsesSSEFrame.encode_sse

    def corrupt_sequence(frame):
        if frame.sequence_number == 1:
            frame = replace(frame, sequence_number=0, data={**frame.data, "sequence_number": 0})
        return original(frame)

    monkeypatch.setattr(harness.ResponsesSSEFrame, "encode_sse", corrupt_sequence)
    report = harness.Waves19To20RuntimeHarnessV3().run_all_phases()

    assert not report.passed
    assert report.summary_metrics["phases_failed"] == 1
    failed, *passed = report.phases
    assert failed.phase == _PHASES[0] and not failed.passed
    assert "sequence" in failed.detail.lower()
    assert all(phase.passed for phase in passed)
    markdown = harness.format_waves_19_20_markdown(report)
    assert "FAIL" in markdown and failed.detail in markdown


def test_markdown_names_phases_exposes_metrics_and_does_not_claim_live_TPU():
    report = harness.Waves19To20RuntimeHarnessV3().run_all_phases()
    markdown = harness.format_waves_19_20_markdown(report)
    assert markdown.startswith("# Waves 19–20 Verification")
    assert "PASS" in markdown and "CPU" in markdown
    assert all(phase in markdown for phase in _PHASES)
    assert "repaired_syntactic" in markdown and "cold_target_with_donor_handoff" in markdown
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
