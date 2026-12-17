"""Socket-free end-to-end contract for fleet control and upgrade continuity."""

from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    from benchmarks.suites.handoff import (
        FullFleetControlPlaneHarnessV3,
    )

    return FullFleetControlPlaneHarnessV3(work_dir=tmp_path_factory.mktemp("fleet")).run_all_phases()


def test_gateway_keeps_affinity_and_rescues_both_protocols_before_first_byte(report):
    gateway = next(phase for phase in report.phases if phase.phase == "gateway")
    assert gateway.passed, gateway.detail
    assert gateway.metrics["prefix_sticky"] and gateway.metrics["session_sticky"]
    assert gateway.metrics["spot_503_rescues"] == 2
    assert gateway.metrics["sse_rescued"] and gateway.metrics["json_rescued"]
    assert gateway.metrics["canary_stages"] == (
        "probing", "shadow", "canary_10pct", "canary_50pct", "rolled_back",
    )
    assert "5xx" in gateway.metrics["canary_rollback_reason"]
    assert report.summary_metrics["spot_503_rescues"] == 2


def test_stalled_replica_recovers_with_one_probe_and_fleet_preserves_kv(report):
    control = next(phase for phase in report.phases if phase.phase == "fleet_control")
    assert control.passed, control.detail
    assert control.metrics["circuit_states"] == ("open", "half_open", "closed")
    assert control.metrics["recovery_probes"] == 1
    assert 0 < control.metrics["hedge_fraction"] <= 0.05
    assert control.metrics["emergency_action"] == "emergency_spot_replace"
    assert control.metrics["idle_action"] == "scale_down"
    assert control.metrics["retired_replica"] == "spot-low-kv"


def test_binary_upgrade_rejects_xla_manifest_but_preserves_portable_state(report):
    upgrade = next(phase for phase in report.phases if phase.phase == "cross_upgrade")
    assert upgrade.passed, upgrade.detail
    assert upgrade.metrics["abi_matched"] is False
    assert upgrade.metrics["wrong_hmac_rejected"] is True
    assert upgrade.metrics["turns_restored"] == 2
    assert upgrade.metrics["spans_restored"] == 1
    assert upgrade.metrics["pins_restored"] == upgrade.metrics["pins_replayed"] == 1
    assert upgrade.metrics["foreground_aborts"] == 1
    assert upgrade.metrics["replay_slices_after_abort"] == (4, 4, 3)
    assert upgrade.metrics["tool_blocks_elided"] == 1


def test_full_report_is_repeatable_and_markdown_reports_failure(tmp_path):
    from benchmarks.suites.handoff import (
        FleetE2EPhaseResult,
        FullFleetControlPlaneHarnessV3,
        FullFleetVerificationReportV3,
        format_fleet_e2e_markdown,
    )

    harness = FullFleetControlPlaneHarnessV3(work_dir=str(tmp_path), seed=31)
    report = harness.run_all_phases()
    assert report.passed, format_fleet_e2e_markdown(report)
    assert report.elapsed_ms >= 0
    repeat = harness.run_all_phases()
    assert repeat.phases == report.phases
    assert repeat.summary_metrics == report.summary_metrics
    assert "PASS" in format_fleet_e2e_markdown(report)
    failure = FullFleetVerificationReportV3(
        False, (FleetE2EPhaseResult("gateway", False, {}, "No fallback"),), 0.0, {},
    )
    rendered = format_fleet_e2e_markdown(failure)
    assert "FAIL" in rendered and "gateway" in rendered and "No fallback" in rendered


def test_harness_translates_with_cython(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = Path(__file__).resolve().parents[1] / "benchmarks" / "suites" / "handoff.py"
    extensions = cythonize(
        str(source), build_dir=str(tmp_path), compiler_directives={
            "language_level": 3, "annotation_typing": False, "binding": True,
            "embedsignature": False,
        },
        quiet=True, force=True,
    )
    generated = Path(extensions[0].sources[0])
    assert generated.is_relative_to(tmp_path)
    assert generated.stat().st_size > 0
