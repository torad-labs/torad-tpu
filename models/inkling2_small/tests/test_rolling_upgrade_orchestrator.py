"""Drive the upgrade planner with live snapshots and the production canary gate."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from models.inkling2_small.serving import rolling_upgrade_orchestrator as upgrade
from models.inkling2_small.serving.canary_shadow_gate import CanaryShadowGateV3, ShadowComparisonSample
from models.inkling2_small.serving.session_checkpoint_bundle import CrossUpgradeWarmStateBundleV3


def _replica(name, *, anchor=False, active=0, healthy=True, version="old"):
    return upgrade.ReplicaUpgradeTarget(name, version, anchor, active, healthy)


def _planner(replicas, **kwargs):
    return upgrade.RollingUpgradeOrchestratorV3(replicas, target_version="new", **kwargs)


def _expect(planner, action, target, **kwargs):
    step = planner.next_step(**kwargs)
    assert (step.action, step.target_replica_id, step.target_version) == (action, target, "new"), step
    return step


def _export_and_boot(planner, name, *, warm=False):
    export = _expect(planner, "export_warm_state", name)
    assert export.metadata["require_hmac"] is True
    assert _expect(planner, "export_warm_state", name) == export
    planner.mark_step_completed(export)
    boot = _expect(planner, "boot_and_import_candidate", name, warm_state_imported=warm)
    assert boot.metadata["require_hmac"] is True
    assert boot.metadata["replay_pins"] is True
    planner.mark_step_completed(boot)
    return boot


def _comparison(**changes):
    sample = ShadowComparisonSample("synthetic", 0, True, 200, 200, 10, 11, 20, 24, 24, 16)
    return replace(sample, **changes)


def _promote(gate):
    gate.record_probe_results(total_probes=3, passed_probes=3)
    for _ in range(3):
        gate.record_shadow_comparison(_comparison())
    assert gate.verdict().stage == "promoted"


def test_preflight_failure_latches_and_never_retires_a_replica():
    planner = _planner([_replica("spot")])
    assert planner.status().phase == "preflight"
    _expect(planner, "preflight_artifact", None)
    planner.record_preflight_result(False, errors=("truncated GGUF", "invalid scales"))
    rollback = _expect(planner, "rollback_candidate", None)
    assert "truncated GGUF" in rollback.reason and "invalid scales" in rollback.reason
    planner.record_preflight_result(True)
    assert planner.status().phase == "rolled_back"
    assert planner.status().pending_replicas == ("spot",)
    assert planner.status().draining_replicas == ()


def test_signed_import_and_real_canary_precede_cordon(tmp_path):
    gate = CanaryShadowGateV3(min_samples_per_stage=1)
    planner = _planner([_replica("spot")], canary_gate=gate)
    planner.record_preflight_result(True)
    _export_and_boot(planner, "spot", warm=True)
    _expect(planner, "boot_and_import_candidate", "spot")  # Boot alone is not proof of import.
    assert planner.status().canary_traffic_pct == 0
    assert planner.status().draining_replicas == ()

    path = tmp_path / "warm-state"
    key = b"synthetic-rollout-key"
    CrossUpgradeWarmStateBundleV3.save_file(path, hmac_secret=key)
    with pytest.raises(PermissionError):
        CrossUpgradeWarmStateBundleV3.load_file(path, hmac_secret=b"wrong")
    _expect(planner, "boot_and_import_candidate", "spot")
    CrossUpgradeWarmStateBundleV3.load_file(path, hmac_secret=key)

    first = _expect(planner, "advance_canary", "spot", warm_state_imported=True)
    assert first.metadata["stage"] == "probing"
    planner.mark_step_completed(first)
    assert _expect(planner, "advance_canary", "spot").metadata["stage"] == "probing"

    gate.record_probe_results(total_probes=3, passed_probes=3)
    for stage, pct in (("shadow", 0), ("canary_10pct", 10), ("canary_50pct", 50)):
        step = _expect(planner, "advance_canary", "spot")
        assert step.metadata["stage"] == stage
        assert planner.status().canary_traffic_pct == pct
        gate.record_shadow_comparison(_comparison())

    cordon = _expect(planner, "cordon_and_drain_old", "spot")
    assert planner.status().phase == "rolling_waves"
    assert planner.status().canary_traffic_pct == 100
    assert planner.status().draining_replicas == ()
    planner.mark_step_completed(cordon)
    assert planner.status().draining_replicas == ("spot",)
    # Zero active requests measured before cordon does not prove the drain.
    _expect(planner, "wait_for_drain", "spot")
    cutover = _expect(planner, "finalize_cutover", "spot", live_replicas={"spot": _replica("spot")})
    planner.mark_step_completed(cutover)
    _expect(planner, "complete", None, candidate_healthy=False)
    assert planner.status().phase == "completed"


def test_each_wave_boots_its_own_candidate_and_spot_replicas_go_first():
    replicas = [_replica("on-demand", anchor=True), _replica("busy", active=3),
                _replica("idle-z"), _replica("idle-a"), _replica("already", version="new")]
    planner = _planner(replicas, min_healthy_replicas=len(replicas))
    order = ("idle-a", "idle-z", "busy", "on-demand")
    assert planner.status().pending_replicas == order
    planner.record_preflight_result(True)
    for index, name in enumerate(order):
        _export_and_boot(planner, name, warm=True)
        _expect(planner, "boot_and_import_candidate", name)
        cordon = _expect(planner, "cordon_and_drain_old", name, warm_state_imported=True)
        planner.mark_step_completed(cordon)
        live = {replica.replica_id: replace(replica, active_requests=0) for replica in replicas}
        planner.mark_step_completed(_expect(planner, "finalize_cutover", name, live_replicas=live))
        status = planner.status()
        assert status.upgraded_replicas == ("already", *order[:index + 1])
        assert status.pending_replicas == order[index + 1:]
        assert not status.draining_replicas
    _expect(planner, "complete", None)


@pytest.mark.parametrize("minimum,budget", [(3, 3), (1, 0)])
def test_capacity_floor_and_unavailability_budget_block_cordon_independently(minimum, budget):
    replicas = [_replica("spot"), _replica("anchor", anchor=True), _replica("ready", version="new")]
    planner = _planner(replicas, min_healthy_replicas=minimum, max_unavailable=budget)
    live = {replica.replica_id: replica for replica in replicas if replica.replica_id != "ready"}
    _expect(planner, "preflight_artifact", None, live_replicas=live)
    planner.record_preflight_result(True)
    _export_and_boot(planner, "spot")
    waiting = _expect(planner, "wait_for_drain", "spot", warm_state_imported=True)
    assert "capacity" in waiting.reason
    assert not planner.status().draining_replicas

    # Even if callers stop supplying fresh telemetry, the stale healthy
    # inventory must not override the latest missing replica.
    _expect(planner, "wait_for_drain", "spot")
    live["ready"] = _replica("ready", version="new")
    _expect(planner, "cordon_and_drain_old", "spot", live_replicas=live)


def test_drain_timeout_starts_at_cordon_ack_and_explicitly_flags_forced_cutover():
    now = [100.0]
    old = _replica("spot", active=4)
    planner = _planner([old], clock=lambda: now[0], drain_timeout_s=10)
    planner.record_preflight_result(True)
    _export_and_boot(planner, "spot")
    cordon = _expect(planner, "cordon_and_drain_old", "spot", warm_state_imported=True)
    now[0] = 500
    planner.mark_step_completed(cordon)
    _expect(planner, "wait_for_drain", "spot", live_replicas={"spot": old})
    now[0] = 509.99
    _expect(planner, "wait_for_drain", "spot")
    now[0] = 510
    cutover = _expect(planner, "finalize_cutover", "spot")
    assert cutover.metadata["force"] is True
    assert cutover.metadata["active_requests"] == 4
    assert "timeout" in cutover.metadata["warning"]
    planner.mark_step_completed(cutover)
    _expect(planner, "complete", None)


def test_live_sse_count_must_reach_zero_before_a_normal_cutover():
    old = _replica("spot", active=2)
    planner = _planner([old])
    planner.record_preflight_result(True)
    _export_and_boot(planner, "spot")
    planner.mark_step_completed(_expect(planner, "cordon_and_drain_old", "spot", warm_state_imported=True))
    _expect(planner, "wait_for_drain", "spot", live_replicas={"spot": replace(old, active_requests=1)})
    _expect(planner, "wait_for_drain", "spot", live_replicas={})
    cutover = _expect(planner, "finalize_cutover", "spot", live_replicas={"spot": replace(old, active_requests=0)})
    assert cutover.metadata["force"] is False
    assert "warning" not in cutover.metadata


def test_failed_canary_requests_rollback_and_preserves_untouched_replicas():
    gate = CanaryShadowGateV3()
    planner = _planner([_replica("anchor", anchor=True), _replica("spot")], canary_gate=gate)
    planner.record_preflight_result(True)
    _export_and_boot(planner, "spot")
    _expect(planner, "advance_canary", "spot", warm_state_imported=True)
    gate.record_probe_results(total_probes=3, passed_probes=2)
    step = _expect(planner, "rollback_candidate", "spot")
    assert "probe_failed" in step.reason
    assert planner.status().pending_replicas == ("spot", "anchor")
    assert planner.status().upgraded_replicas == ()
    assert planner.status().canary_traffic_pct == 0
    _expect(planner, "rollback_candidate", "spot")


@pytest.mark.parametrize("failure", ["candidate", "late_canary"])
def test_failure_after_cordon_rolls_back_the_candidate_and_restores_old_routing(failure):
    gate = CanaryShadowGateV3(min_samples_per_stage=1)
    planner = _planner([_replica("spot", active=1)], canary_gate=gate)
    planner.record_preflight_result(True)
    _export_and_boot(planner, "spot")
    _promote(gate)
    planner.mark_step_completed(_expect(planner, "cordon_and_drain_old", "spot", warm_state_imported=True))
    if failure == "late_canary":
        gate.record_shadow_comparison(_comparison(tool_json_valid=False))
    step = _expect(planner, "rollback_candidate", "spot", candidate_healthy=failure != "candidate")
    assert step.metadata["restore_old_routing"] is True
    assert planner.status().draining_replicas == ("spot",)
    planner.mark_step_completed(step)
    assert planner.status().draining_replicas == ()
    assert planner.status().phase == "rolled_back"


def test_failure_after_first_wave_keeps_completed_version_in_status():
    planner = _planner([_replica("spot"), _replica("anchor", anchor=True)])
    planner.record_preflight_result(True)
    _export_and_boot(planner, "spot")
    planner.mark_step_completed(_expect(planner, "cordon_and_drain_old", "spot", warm_state_imported=True))
    live = {"spot": _replica("spot"), "anchor": _replica("anchor", anchor=True)}
    planner.mark_step_completed(_expect(planner, "finalize_cutover", "spot", live_replicas=live))
    _export_and_boot(planner, "anchor")
    _expect(planner, "rollback_candidate", "anchor", candidate_healthy=False)
    assert planner.status().upgraded_replicas == ("spot",)
    assert planner.status().pending_replicas == ("anchor",)


def test_candidate_failure_during_preflight_latches_rollback():
    planner = _planner([_replica("spot")])
    _expect(planner, "rollback_candidate", None, candidate_healthy=False)
    assert planner.status().phase == "rolled_back"


def test_stale_cutover_ack_cannot_mark_a_replica_upgraded():
    planner = _planner([_replica("spot")])
    planner.record_preflight_result(True)
    export = _expect(planner, "export_warm_state", "spot")
    with pytest.raises(ValueError):
        planner.mark_step_completed(replace(export, action="finalize_cutover"))
    assert planner.status().upgraded_replicas == ()
    assert _expect(planner, "export_warm_state", "spot") == export


def test_every_replica_already_targeted_needs_no_cordon():
    planner = _planner([_replica("existing", version="new")])
    _expect(planner, "preflight_artifact", None)
    planner.record_preflight_result(True)
    _expect(planner, "complete", None)
    assert planner.status().upgraded_replicas == ("existing",)


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "rolling_upgrade_orchestrator.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(upgrade.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
