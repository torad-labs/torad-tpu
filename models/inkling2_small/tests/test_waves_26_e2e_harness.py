"""Exercise the Wave 26 verification report and its nested CPU regressions."""

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from models.inkling2_small.serving import waves_26_e2e_harness as e2e


_PHASES = (
    "structured_response_format_and_schema_validation",
    "developer_role_and_multimodal_canonicalization",
    "adaptive_sse_zero_ttft_coalescing",
    "wave_25_regression_continuity",
)


def test_eighteen_seeds_pass_below_50ms_each_without_network(monkeypatch):
    def forbidden_socket(*args, **kwargs):
        pytest.fail("the CPU harness must not open sockets")

    monkeypatch.setattr(socket, "socket", forbidden_socket)
    monkeypatch.setattr(socket, "create_connection", forbidden_socket)
    harness = e2e.Waves26RuntimeHarnessV3()
    for seed in range(18):
        report = harness.run_all_phases(seed=seed)
        assert report.passed, (seed, [(phase.phase, phase.error) for phase in report.phases])
        assert report.seed == seed and 0 <= report.total_duration_ms < 500, report.total_duration_ms
        assert tuple(phase.phase for phase in report.phases) == _PHASES
        assert all(phase.passed and phase.error is None and phase.duration_ms >= 0 for phase in report.phases)
    with pytest.raises(FrozenInstanceError):
        report.passed = False

    structured, messages, sse, nested = [phase.metrics for phase in report.phases]
    assert structured["structured_modes"] == ("json_object", "chat_json_schema", "responses_json_schema")
    assert structured["fences_stripped"] == structured["invalid_json_rejections"] == 2
    assert structured["strict_schema_rejections"] == 6
    assert structured["malformed_format_rejected"]
    assert messages["developer_roles_mapped"] == messages["merged_leading_system_messages"] == 2
    assert messages["content_arrays_flattened"] == 4 and messages["tool_only_turn_preserved"]
    assert messages["rejected_modalities"] == ("image_url", "input_audio")
    assert sse["low_window_ms"] == 0.0 and sse["high_window_ms"] == 12.0
    assert sse["first_token_immediate_flushes"] == 24 and sse["first_token_max_hold_ms"] == 0.0
    assert sse["channel_switch_flushes"] == 2 and sse["terminal_characters_lost"] == 0
    assert sse["active_streams_after_close"] == 0
    assert nested["wave25_seed"] == report.seed and nested["wave25_phases_passed"] == nested["wave24_phases_passed"] == 4


def test_seed_repeats_evidence_and_to_dict_is_strict_json():
    first = e2e.Waves26RuntimeHarnessV3.run_all_phases(seed=123)
    second = e2e.Waves26RuntimeHarnessV3.run_all_phases(seed=123)
    assert first.passed and second.passed
    assert [phase.metrics for phase in first.phases] == [phase.metrics for phase in second.phases]
    payload = first.to_dict()
    assert payload["passed"] and payload["seed"] == 123 and type(payload["phases"]) is list
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    markdown = e2e.format_wave_26_markdown(first)
    assert "**PASS**" in markdown
    assert all(phase in markdown for phase in _PHASES)


def test_channel_policy_regression_fails_only_its_phase(monkeypatch):
    original = e2e.AdaptiveSSECoalescerPolicyV3.target_window_ms

    def broken(self, active_streams):
        return 8.0 if active_streams >= 24 else original(self, active_streams)

    monkeypatch.setattr(e2e.AdaptiveSSECoalescerPolicyV3, "target_window_ms", broken)
    report = e2e.Waves26RuntimeHarnessV3.run_all_phases()
    assert report.seed == 20261201 and not report.passed
    assert tuple(phase.passed for phase in report.phases) == (True, True, False, True)
    assert "coalescing window" in report.phases[2].error
    assert report.to_dict()["phases"][2]["metrics"] == {}
    assert "**FAIL**" in e2e.format_wave_26_markdown(report)


def test_wave25_failure_reports_nested_phase_without_hiding_wave26_checks(monkeypatch):
    previous = e2e.Waves25RuntimeHarnessV3.run_all_phases

    def broken(*, seed):
        nested = previous(seed=seed)
        phase = replace(nested.phases[1], passed=False, error="synthetic SDK header regression")
        return replace(nested, passed=False, phases=(nested.phases[0], phase, *nested.phases[2:]))

    monkeypatch.setattr(e2e.Waves25RuntimeHarnessV3, "run_all_phases", staticmethod(broken))
    report = e2e.Waves26RuntimeHarnessV3.run_all_phases(seed=12)
    assert not report.passed and tuple(phase.passed for phase in report.phases) == (True, True, True, False)
    assert "cache_aware_rate_limiter_and_sdk_headers" in report.phases[3].error
    assert "synthetic SDK header regression" in report.phases[3].error


def test_markdown_escapes_cells_and_includes_per_phase_duration():
    phase = e2e.Wave26PhaseResult("first|phase", True, 0.25, {"note": "safe\n|last"})
    report = e2e.Waves26VerificationReportV3(True, 7, 1.5, (phase,))
    markdown = e2e.format_wave_26_markdown(report)
    assert "| first\\|phase | PASS | 0.25 | note=safe \\|last |" in markdown
    assert "1.50 ms" in markdown


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    source = Path(e2e.__file__)
    assert source.read_text(encoding="utf-8").splitlines()[0] == "# cython: annotation_typing=False"
    output = tmp_path / "waves_26_e2e_harness.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(source)],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
