# cython: annotation_typing=False
"""Plan a one-surge, one-drain upgrade without touching the fleet directly."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from torad_tpu.fleet.shadow import CanaryShadowGateV3


@dataclass(frozen=True)
class ReplicaUpgradeTarget:
    replica_id: str
    current_version: str
    is_anchor: bool = False
    active_requests: int = 0
    healthy: bool = True


@dataclass(frozen=True)
class UpgradeStepActionV3:
    action: str
    target_replica_id: str | None
    target_version: str
    reason: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class UpgradeRolloutStatusV3:
    phase: str
    target_version: str
    upgraded_replicas: tuple[str, ...]
    draining_replicas: tuple[str, ...]
    pending_replicas: tuple[str, ...]
    canary_traffic_pct: int
    aborted_reason: str = ""


_OBSERVATION_ACTIONS = {"preflight_artifact", "advance_canary", "wait_for_drain", "complete"}


class RollingUpgradeOrchestratorV3:
    """A serial planner; the caller executes and acknowledges the latest action.

    A replica ID names a stable slot. A replacement boots alongside the old
    replica, which keeps serving until the replacement is healthy and has
    authenticated its signed warm-state bundle. The caller supplies those
    observations for the current candidate and a complete snapshot of stable
    slots (excluding the surge). Until cutover, that slot's activity pertains
    to the old replica. An omitted slot does not count as healthy or drained.

    The canary gate promotes the release on the first replacement; subsequent
    waves still require a healthy, warm replacement and stop on a late gate
    rollback. Rollback only undoes the active wave, not finalized cutovers.
    """

    def __init__(
        self,
        replicas: Sequence[ReplicaUpgradeTarget],
        *,
        target_version: str,
        min_healthy_replicas: int = 1,
        max_unavailable: int = 0,
        drain_timeout_s: float = 120.0,
        canary_gate: CanaryShadowGateV3 | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not target_version:
            raise ValueError("target_version must be nonempty")
        if min_healthy_replicas < 0 or max_unavailable < 0:
            raise ValueError("replica capacity limits must be nonnegative")
        if not math.isfinite(drain_timeout_s) or drain_timeout_s < 0:
            raise ValueError("drain_timeout_s must be finite and nonnegative")

        self._replicas = {replica.replica_id: replica for replica in replicas}
        if len(self._replicas) != len(replicas) or "" in self._replicas:
            raise ValueError("replica IDs must be unique and nonempty")
        if any(replica.active_requests < 0 for replica in replicas):
            raise ValueError("active_requests must be nonnegative")
        self._live = self._replicas.copy()
        self._pending = [
            replica.replica_id for replica in sorted(
                replicas, key=lambda item: (item.is_anchor, item.active_requests, item.replica_id),
            )
            if replica.current_version != target_version
        ]
        self._upgraded = sorted(
            replica.replica_id for replica in replicas if replica.current_version == target_version
        )
        self._target_version = target_version
        self._min_healthy = min_healthy_replicas
        self._max_unavailable = max_unavailable
        self._drain_timeout = drain_timeout_s
        self._gate = canary_gate
        self._clock = clock
        self._phase = "preflight"
        self._traffic_pct = 0
        self._aborted_reason = ""
        self._rollback_target: str | None = None
        self._rollback_completed = False
        self._issued: tuple[str, str | None, str] | None = None
        self._reset_wave()

    def _reset_wave(self) -> None:
        self._stage = "export"
        self._candidate_requested = False
        self._cordon_requested = False
        self._drain_started_at: float | None = None

    def _abort(self, reason: str, target: str | None) -> None:
        self._phase = "rolled_back"
        self._aborted_reason = reason
        self._rollback_target = target
        self._traffic_pct = 0
        self._issued = None

    def record_preflight_result(self, passed: bool, *, errors: Sequence[str] = ()) -> None:
        """Record the global artifact check without overwriting a later verdict."""
        if self._phase != "preflight":
            return
        if passed:
            self._phase = "canary" if self._pending else "completed"
        else:
            self._abort("; ".join(errors) or "artifact preflight failed", None)

    def _issue(self, action: str, target: str | None, reason: str, **metadata: Any) -> UpgradeStepActionV3:
        self._issued = action, target, self._target_version
        return UpgradeStepActionV3(action, target, self._target_version, reason, metadata)

    def _rollback_step(self) -> UpgradeStepActionV3:
        return self._issue(
            "rollback_candidate", self._rollback_target, self._aborted_reason,
            canary_traffic_pct=0,
            remove_candidate=self._candidate_requested and not self._rollback_completed,
            restore_old_routing=self._cordon_requested and not self._rollback_completed,
        )

    def next_step(
        self,
        live_replicas: Mapping[str, ReplicaUpgradeTarget] | None = None,
        *,
        candidate_healthy: bool = True,
        warm_state_imported: bool = False,
    ) -> UpgradeStepActionV3:
        """Recommend an action from the current phase and reported observations."""
        if self._phase == "completed":
            return self._issue("complete", None, "all replica slots are at the target version")
        if self._phase == "rolled_back":
            return self._rollback_step()
        target = None if self._phase == "preflight" else self._pending[0]
        if not candidate_healthy:
            self._abort("candidate failed health checks", target)
            return self._rollback_step()
        if live_replicas is not None:
            self._live = dict(live_replicas)
        if target is None:
            return self._issue("preflight_artifact", None, "verify artifact integrity before launch")

        # Evidence is recorded by the probes and shadow sampler. Sampling the
        # production verdict here cannot itself advance the traffic stage.
        verdict = self._gate.verdict() if self._gate is not None else None
        if verdict is not None and verdict.stage == "rolled_back":
            self._abort(f"canary rollback: {verdict.reason}", target)
            return self._rollback_step()

        if self._stage == "export":
            return self._issue(
                "export_warm_state", target, "export signed state while the old replica is serving",
                bundle_format="CrossUpgradeWarmStateBundleV3", require_hmac=True,
                source_version=self._replicas[target].current_version,
            )
        if self._stage == "boot" or (self._stage == "import" and not warm_state_imported):
            self._candidate_requested = True
            return self._issue(
                "boot_and_import_candidate", target, "stage a surge replica and verify its signed warm state",
                bundle_format="CrossUpgradeWarmStateBundleV3", require_hmac=True, replay_pins=True,
                awaiting_import=self._stage == "import",
            )
        if self._stage == "import":
            self._stage = "ready"

        self._traffic_pct = 100 if verdict is None else round(100 * verdict.traffic_weight)
        if verdict is not None and (self._traffic_pct < 100 or not verdict.healthy):
            return self._issue(
                "advance_canary", target, verdict.reason,
                stage=verdict.stage, canary_traffic_pct=self._traffic_pct, healthy=verdict.healthy,
            )
        self._phase = "rolling_waves"

        # The verified surge replaces the target slot in the budget. It is
        # counted exactly once, even if the old replica has already gone down.
        healthy_after = 1 + sum(
            replica_id != target and replica_id in self._live and self._live[replica_id].healthy
            for replica_id in self._replicas
        )
        unavailable_after = len(self._replicas) - healthy_after
        capacity = {
            "healthy_replicas_after": healthy_after, "min_healthy_replicas": self._min_healthy,
            "unavailable_after": unavailable_after, "max_unavailable": self._max_unavailable,
        }
        if healthy_after < self._min_healthy or unavailable_after > self._max_unavailable:
            return self._issue("wait_for_drain", target, "insufficient serving capacity for cutover", **capacity)
        if self._drain_started_at is None:
            self._cordon_requested = True
            return self._issue(
                "cordon_and_drain_old", target, "stop new admissions on the old replica; keep active streams alive",
                **capacity,
            )

        old = self._live.get(target)
        active = old.active_requests if old is not None and old.active_requests >= 0 else None
        elapsed = max(0.0, self._clock() - self._drain_started_at)
        drain = {"active_requests": active, "drain_elapsed_s": elapsed, "drain_timeout_s": self._drain_timeout}
        if active != 0 and elapsed < self._drain_timeout:
            return self._issue("wait_for_drain", target, "wait for the old replica to report zero active requests",
                               **drain)
        if active != 0:
            return self._issue(
                "finalize_cutover", target, "drain deadline reached", force=True,
                warning="drain timeout: retiring the old replica may drop active requests", **drain, **capacity,
            )
        return self._issue("finalize_cutover", target, "old replica drained", force=False, **drain, **capacity)

    def mark_step_completed(self, action: UpgradeStepActionV3) -> None:
        """Acknowledge an executed action; import readiness still needs telemetry."""
        if action.action in _OBSERVATION_ACTIONS:
            return
        if self._issued != (action.action, action.target_replica_id, action.target_version):
            raise ValueError("upgrade step is not the current outstanding action")
        if action.action == "rollback_candidate":
            self._rollback_completed = True
            self._drain_started_at = None
        elif action.action == "export_warm_state":
            self._stage = "boot"
        elif action.action == "boot_and_import_candidate":
            self._stage = "import"
        elif action.action == "cordon_and_drain_old":
            self._drain_started_at = self._clock()
            # New requests could have arrived between the last sample and the
            # admission stop. Only a post-cordon sample can prove a clean drain.
            self._live.pop(self._pending[0], None)
        elif action.action == "finalize_cutover":
            target = self._pending.pop(0)
            self._upgraded.append(target)
            self._live[target] = replace(
                self._replicas[target], current_version=self._target_version, healthy=True, active_requests=0,
            )
            self._reset_wave()
            if not self._pending:
                self._phase = "completed"
        self._issued = None

    def status(self) -> UpgradeRolloutStatusV3:
        draining = () if self._drain_started_at is None else (self._pending[0],)
        return UpgradeRolloutStatusV3(
            self._phase, self._target_version, tuple(self._upgraded), draining,
            tuple(self._pending), self._traffic_pct, self._aborted_reason,
        )
