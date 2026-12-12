# cython: annotation_typing=False
"""Host-side throughput calibration for tuned DSpark (draft K=7, verify Q=8).

Callers route the whole decode batch, then report the path that actually ran.
Each plain step emits one token per live slot, so DSpark's relative throughput
is its mean emitted tokens per slot divided by its relative step time.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite
from threading import Lock
from typing import Any, Mapping, Sequence


_DEFAULT_COST_RATIOS = {1: 1.32, 2: 1.40, 4: 1.52, 8: 1.68, 16: 1.85, 32: 2.05}


def _batch_bucket(batch_size: int) -> int:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    return 1 << (batch_size - 1).bit_length()


def _positive_finite(value: float) -> bool:
    return isfinite(value) and value > 0


@dataclass(frozen=True)
class DSparkRoutingDecision:
    use_dspark: bool
    is_probe_step: bool
    estimated_net_speedup: float
    session_mean_emitted: float
    global_mean_emitted: float
    reason: str


@dataclass
class _Session:
    emitted_ema: float
    steps: int = 1
    bypass_steps: int = 0


class DSparkNetSpeedupGuardV3:
    """Choose DSpark or plain Q=1 while continuing to sample both regimes.

    A mature, profitable session keeps DSpark on for its batch unless fleet
    drift trips. Cold sessions use the fleet estimate for telemetry but do not
    count as local evidence for bypass. The fleet alert uses the same break-even
    threshold after enough unforced batch observations, normalized by each
    observation's bucket cost so traffic at different batch sizes is comparable.
    """

    def __init__(
        self,
        *,
        min_net_speedup: float = 0.98,
        min_steps_before_bypass: int = 6,
        probe_interval_steps: int = 16,
        ema_alpha: float = 0.20,
        max_tracked_sessions: int = 512,
        default_cost_ratio_by_batch: Mapping[int, float] | None = None,
    ):
        if not _positive_finite(min_net_speedup):
            raise ValueError("min_net_speedup must be finite and positive")
        if not 0 < ema_alpha <= 1:
            raise ValueError("ema_alpha must be in (0, 1]")
        if min_steps_before_bypass < 1 or probe_interval_steps < 1 or max_tracked_sessions < 1:
            raise ValueError("step counts and session capacity must be positive")

        ratios = dict(
            _DEFAULT_COST_RATIOS if default_cost_ratio_by_batch is None else default_cost_ratio_by_batch
        )
        if not ratios or any(size < 1 or not _positive_finite(ratio) for size, ratio in ratios.items()):
            raise ValueError("cost priors require positive batch sizes and finite positive ratios")
        self._prior_sizes = sorted(ratios)
        self._prior_ratios = ratios
        self._min_net_speedup = min_net_speedup
        self._min_steps = min_steps_before_bypass
        self._probe_interval = probe_interval_steps
        self._alpha = ema_alpha
        self._max_sessions = max_tracked_sessions

        self._lock = Lock()
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._plain_ms: dict[int, float] = {}
        self._dspark_ms: dict[int, float] = {}
        self._global_emitted = 1.0
        self._global_net = 0.0
        self._global_steps = 0
        self._fleet_bypass_steps = 0
        self._decisions_total = 0
        self._dspark_steps_chosen = 0
        self._reprobes_issued = 0

    def _ema(self, previous: float, sample: float) -> float:
        return previous + self._alpha * (sample - previous)

    def _cost_ratio(self, bucket: int) -> float:
        plain_ms = self._plain_ms.get(bucket)
        dspark_ms = self._dspark_ms.get(bucket)
        if plain_ms is not None and dspark_ms is not None:
            return dspark_ms / plain_ms

        sizes = self._prior_sizes
        index = bisect_left(sizes, bucket)
        if index == 0:
            return self._prior_ratios[sizes[0]]
        if index == len(sizes):
            return self._prior_ratios[sizes[-1]]
        lo, hi = sizes[index - 1], sizes[index]
        lo_ratio, hi_ratio = self._prior_ratios[lo], self._prior_ratios[hi]
        return lo_ratio + (hi_ratio - lo_ratio) * ((bucket - lo) / (hi - lo))

    def _drift_alert(self) -> bool:
        return self._global_steps >= self._min_steps and self._global_net < self._min_net_speedup

    def observe_plain_step(self, batch_size: int, step_ms: float) -> None:
        bucket = _batch_bucket(batch_size)
        if not _positive_finite(step_ms):
            raise ValueError("step_ms must be finite and positive")
        with self._lock:
            self._plain_ms[bucket] = self._ema(self._plain_ms.get(bucket, step_ms), step_ms)

    def observe_dspark_step(
        self,
        session_ids: Sequence[str],
        emitted_counts: Sequence[int],
        *,
        step_ms: float | None = None,
        had_grammar_or_pld_override: Sequence[bool] | None = None,
    ) -> None:
        """Record one step, excluding deterministic overrides from acceptance EMAs."""
        size = len(session_ids)
        bucket = _batch_bucket(size)
        if len(emitted_counts) != size or any(count < 0 for count in emitted_counts):
            raise ValueError("expected one nonnegative emitted count per session")
        if had_grammar_or_pld_override is not None and len(had_grammar_or_pld_override) != size:
            raise ValueError("expected one override flag per session")
        if step_ms is not None and not _positive_finite(step_ms):
            raise ValueError("step_ms must be finite and positive")

        with self._lock:
            if step_ms is not None:
                self._dspark_ms[bucket] = self._ema(self._dspark_ms.get(bucket, step_ms), step_ms)
            total = 0
            count = 0
            for index, (session_id, emitted) in enumerate(zip(session_ids, emitted_counts)):
                if had_grammar_or_pld_override is not None and had_grammar_or_pld_override[index]:
                    continue
                total += emitted
                count += 1
                state = self._sessions.get(session_id)
                if state is None:
                    self._sessions[session_id] = _Session(float(emitted))
                    if len(self._sessions) > self._max_sessions:
                        self._sessions.popitem(last=False)
                else:
                    state.emitted_ema = self._ema(state.emitted_ema, emitted)
                    state.steps += 1
                    state.bypass_steps = 0
                    self._sessions.move_to_end(session_id)

            if count:
                mean_emitted = total / count
                net = mean_emitted / self._cost_ratio(bucket)
                if self._global_steps:
                    self._global_emitted = self._ema(self._global_emitted, mean_emitted)
                    self._global_net = self._ema(self._global_net, net)
                else:
                    self._global_emitted = mean_emitted
                    self._global_net = net
                self._global_steps += 1
                if not self._drift_alert():
                    self._fleet_bypass_steps = 0

    def drop_session(self, session_id: str) -> None:
        """Forget local calibration when a session ends, retaining fleet evidence."""
        with self._lock:
            self._sessions.pop(session_id, None)

    def _reprobe_due(self, active: list[_Session], fleet_drift: bool) -> bool:
        # Per-session clocks prevent interleaved batches from starving a session.
        # The fleet clock still samples when drift bypasses untracked sessions.
        due = False
        if fleet_drift:
            self._fleet_bypass_steps += 1
            due = self._fleet_bypass_steps >= self._probe_interval
        for state in active:
            state.bypass_steps += 1
            due = due or state.bypass_steps >= self._probe_interval
        if due:
            self._fleet_bypass_steps = 0
            for state in active:
                state.bypass_steps = 0
        return due

    def decide_batch_mode(
        self,
        session_ids: Sequence[str],
        *,
        has_grammar_or_pld_hint: Sequence[bool] | None = None,
    ) -> DSparkRoutingDecision:
        """Route a nonempty batch of distinct session IDs and count the decision."""
        size = len(session_ids)
        bucket = _batch_bucket(size)
        if has_grammar_or_pld_hint is not None and len(has_grammar_or_pld_hint) != size:
            raise ValueError("expected one hint flag per session")
        hinted = has_grammar_or_pld_hint is not None and any(has_grammar_or_pld_hint)

        with self._lock:
            cost_ratio = self._cost_ratio(bucket)
            emission_floor = self._min_net_speedup * cost_ratio
            total = 0.0
            has_mature_session = False
            has_profitable_session = False
            active = []
            for session_id in session_ids:
                state = self._sessions.get(session_id)
                if state is None:
                    total += self._global_emitted
                    continue
                self._sessions.move_to_end(session_id)
                active.append(state)
                total += state.emitted_ema
                if state.steps >= self._min_steps:
                    has_mature_session = True
                    has_profitable_session = has_profitable_session or state.emitted_ema >= emission_floor

            fleet_drift = self._drift_alert()
            use_dspark, probe = True, False
            if hinted:
                reason = "grammar_or_pld_hint"
            elif fleet_drift or (has_mature_session and not has_profitable_session):
                probe = self._reprobe_due(active, fleet_drift)
                use_dspark = probe
                reason = "periodic_reprobe" if probe else "below_breakeven_fallback"
            else:
                reason = "dspark_enabled"

            self._decisions_total += 1
            self._dspark_steps_chosen += use_dspark
            self._reprobes_issued += probe
            mean_emitted = total / size
            return DSparkRoutingDecision(
                use_dspark, probe, mean_emitted / cost_ratio, mean_emitted, self._global_emitted, reason
            )

    def stats(self) -> dict[str, Any]:
        """Return a consistent snapshot of routing and calibration."""
        with self._lock:
            return {
                "decisions_total": self._decisions_total,
                "dspark_steps_chosen": self._dspark_steps_chosen,
                "plain_fallbacks": self._decisions_total - self._dspark_steps_chosen,
                "reprobes_issued": self._reprobes_issued,
                "global_mean_emitted": self._global_emitted,
                "global_drift_alert": self._drift_alert(),
                "tracked_sessions": len(self._sessions),
            }
