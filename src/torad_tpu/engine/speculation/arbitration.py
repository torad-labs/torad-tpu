# cython: annotation_typing=False
"""Compare whole-batch decode modes using independently calibrated draft sources.

The caller supplies measured step costs for the current batch and verifier
shapes. Within one CPU-only mode the supplied cost is fixed across depths;
when two depths earn the same goodput, use the narrower verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
import math
from operator import index
from threading import Lock
from typing import Any, Sequence


_CPU_PRIORITY = {"schema_jump": 0, "tool_grammar": 1, "local_pld": 2, "repo_span": 3}
_NEURAL = "dspark_neural"
_PRIORS = {"schema_jump": 0.95, "tool_grammar": 0.92, "local_pld": 0.68, "repo_span": 0.62, _NEURAL: 0.58}
_MODES = ("plain", "cpu_token_verify", "dspark_hybrid")


def _nonnegative_int(value: int, name: str) -> int:
    try:
        number = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonnegative integer") from exc
    if number < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return number


def _step_latency(value: float, name: str) -> float:
    try:
        latency = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and greater than 1e-6 ms") from exc
    if not math.isfinite(latency) or latency <= 1e-6:
        raise ValueError(f"{name} must be finite and greater than 1e-6 ms")
    return latency


@dataclass(frozen=True)
class SlotDraftCandidate:
    slot_id: int
    source: str
    tokens: tuple[int, ...]
    prior_confidence: float = 0.75

    def __post_init__(self) -> None:
        if self.source not in _CPU_PRIORITY:
            raise ValueError(f"unknown CPU draft source: {self.source!r}")
        confidence = float(self.prior_confidence)
        if not 0 < confidence <= 1:
            raise ValueError("prior_confidence must be in (0, 1]")
        tokens = tuple(_nonnegative_int(token, "draft token ID") for token in self.tokens)
        if not tokens:
            raise ValueError("draft depth must be at least one")
        object.__setattr__(self, "slot_id", _nonnegative_int(self.slot_id, "slot_id"))
        object.__setattr__(self, "prior_confidence", confidence)
        object.__setattr__(self, "tokens", tokens)


@dataclass(frozen=True)
class BatchArbitrationPlanV3:
    batch_mode: str
    verify_depth: int
    slot_sources: dict[int, str]
    slot_cpu_draft_tokens: dict[int, tuple[int, ...]]
    expected_batch_tokens_per_ms: float
    estimated_step_ms: float
    reason: str


def _yield_curve(probability: float, depth: int) -> tuple[float, ...]:
    # Token i is emitted from the draft only if all i tokens survive. An
    # iterative sum also handles p=0 and p=1 without a division or cancellation.
    accepted = [0.0]
    survival = probability
    for _ in range(depth):
        accepted.append(accepted[-1] + survival)
        survival *= probability
    return tuple(accepted)


_Scored = tuple[SlotDraftCandidate, tuple[float, ...]]
_Choice = tuple[SlotDraftCandidate, float]


def _best_cpu(scored: Sequence[_Scored], depth: int) -> dict[int, _Choice]:
    best: dict[int, _Choice] = {}
    for candidate, curve in scored:
        expected = curve[min(depth, len(curve) - 1)]
        prior = best.get(candidate.slot_id)
        if prior is None or expected > prior[1] or (
            expected == prior[1]
            and (_CPU_PRIORITY[candidate.source], candidate.tokens)
            < (_CPU_PRIORITY[prior[0].source], prior[0].tokens)
        ):
            best[candidate.slot_id] = candidate, expected
    return best


def _batch_plan(
    slots: Sequence[int],
    mode: str,
    depth: int,
    choices: dict[int, _Choice],
    rate: float,
    step_ms: float,
    reason: str,
) -> BatchArbitrationPlanV3:
    default_source = _NEURAL if mode == "dspark_hybrid" else "plain"
    sources = {slot: choices[slot][0].source if slot in choices else default_source for slot in slots}
    # The verifier owns its padding/mask. An absent CPU tail is never guessed
    # or represented as synthetic token IDs that could accidentally be accepted.
    tokens = {slot: choices[slot][0].tokens[:depth] for slot in slots if slot in choices}
    return BatchArbitrationPlanV3(mode, depth, sources, tokens, rate, step_ms, reason)


def _wins(rate: float, step_ms: float, incumbent: BatchArbitrationPlanV3) -> bool:
    # On equal goodput prefer less blocking latency. When both are equal,
    # the incumbent is the simpler mode (plain, then CPU, then hybrid).
    return (rate, -step_ms) > (incumbent.expected_batch_tokens_per_ms, -incumbent.estimated_step_ms)


class MultiSourceDraftArbitratorV3:
    """Pick per-slot proposals and pay each candidate mode's step cost once."""

    def __init__(self, *, max_draft_depth: int = 7, ema_alpha: float = 0.20, max_sessions: int = 1024):
        self._max_depth = _nonnegative_int(max_draft_depth, "max_draft_depth")
        if not self._max_depth:
            raise ValueError("max_draft_depth must be positive")
        if not 0 < ema_alpha <= 1:
            raise ValueError("ema_alpha must be in (0, 1]")
        self._max_sessions = _nonnegative_int(max_sessions, "max_sessions")
        if not self._max_sessions:
            raise ValueError("max_sessions must be positive")
        self._alpha = float(ema_alpha)
        self._lock = Lock()
        self._rates = dict(_PRIORS)
        self._proposed = dict.fromkeys(_PRIORS, 0)
        self._accepted = dict.fromkeys(_PRIORS, 0)
        self._modes = dict.fromkeys(_MODES, 0)
        # Per-session tally: session_id -> [proposed, accepted]. Bounded by an LRU cap so
        # per-session dicts never grow without limit over server uptime.
        self._sessions: "OrderedDict[str, list[int]]" = OrderedDict()

    def _note_session(self, session_id: str) -> None:
        entry = self._sessions.get(session_id)
        if entry is None:
            entry = [0, 0]
            self._sessions[session_id] = entry
        else:
            self._sessions.move_to_end(session_id)
        return entry

    def clear_session(self, session_id: str) -> None:
        """Drop all per-session state for `session_id` (called from engine close)."""
        if not session_id:
            return
        with self._lock:
            self._sessions.pop(session_id, None)

    def record_outcome(
        self,
        source: str,
        *,
        proposed_count: int,
        accepted_count: int,
        session_id: str | None = None,
    ) -> None:
        if source not in _PRIORS:
            raise ValueError(f"unknown draft source: {source!r}")
        proposed = _nonnegative_int(proposed_count, "proposed_count")
        accepted = _nonnegative_int(accepted_count, "accepted_count")
        if accepted > proposed:
            raise ValueError("accepted_count cannot exceed proposed_count")
        if not proposed:
            return
        with self._lock:
            last = self._rates[source]
            self._rates[source] = last + self._alpha * (accepted / proposed - last)
            self._proposed[source] += proposed
            self._accepted[source] += accepted
            if session_id:
                entry = self._note_session(session_id)
                entry[0] += proposed
                entry[1] += accepted
                while len(self._sessions) > self._max_sessions:
                    self._sessions.popitem(last=False)

    def arbitrate_step(
        self,
        active_slot_ids: Sequence[int],
        candidates: Sequence[SlotDraftCandidate],
        *,
        dspark_available: bool = True,
        dspark_drift_blocked: bool = False,
        dspark_draft_depth: int = 7,
        plain_step_ms: float = 11.5,
        cpu_verify_step_ms: float = 13.5,
        dspark_hybrid_step_ms: float = 18.0,
        itl_headroom_ms: float = 250.0,
    ) -> BatchArbitrationPlanV3:
        slots = tuple(_nonnegative_int(slot, "active slot ID") for slot in active_slot_ids)
        active = set(slots)
        if len(active) != len(slots):
            raise ValueError("active slot IDs must be distinct")
        neural_depth = min(_nonnegative_int(dspark_draft_depth, "dspark_draft_depth"), self._max_depth)
        plain_step_ms = _step_latency(plain_step_ms, "plain_step_ms")
        cpu_verify_step_ms = _step_latency(cpu_verify_step_ms, "cpu_verify_step_ms")
        dspark_hybrid_step_ms = _step_latency(dspark_hybrid_step_ms, "dspark_hybrid_step_ms")
        if math.isnan(itl_headroom_ms):
            raise ValueError("itl_headroom_ms must not be NaN")

        with self._lock:
            rates = self._rates.copy()
        scored = []
        lengths = set()
        for candidate in candidates:
            if candidate.slot_id not in active:
                continue
            width = len(candidate.tokens)
            if width > self._max_depth:
                raise ValueError(f"candidate draft depth {width} exceeds max_draft_depth")
            probability = 0.5 * (rates[candidate.source] + candidate.prior_confidence)
            scored.append((candidate, _yield_curve(probability, width)))
            lengths.add(width)

        size = len(slots)
        reason = (
            "empty_batch" if not size else "plain_itl_fallback" if plain_step_ms > itl_headroom_ms
            else "plain_has_best_expected_goodput"
        )
        best = _batch_plan(slots, "plain", 0, {}, size / plain_step_ms, plain_step_ms, reason)

        if lengths and cpu_verify_step_ms <= itl_headroom_ms:
            top_yield = -1.0
            for depth in sorted(lengths):
                choices = _best_cpu(scored, depth)
                expected = math.fsum(item[1] for item in choices.values())
                if expected > top_yield:
                    top_yield, cpu_depth, cpu_choices = expected, depth, choices
            rate = (size + top_yield) / cpu_verify_step_ms
            if _wins(rate, cpu_verify_step_ms, best):
                best = _batch_plan(slots, "cpu_token_verify", cpu_depth, cpu_choices,
                                   rate, cpu_verify_step_ms, "cpu_verify_has_best_expected_goodput")

        if (size and neural_depth and dspark_available and not dspark_drift_blocked
                and dspark_hybrid_step_ms <= itl_headroom_ms):
            neural = _yield_curve(rates[_NEURAL], neural_depth)[-1]
            # Use the actual shared hybrid depth, not the yield of CPU tokens
            # that cannot fit this verifier shape.
            choices = {slot: choice for slot, choice in _best_cpu(scored, neural_depth).items() if choice[1] > neural}
            expected = (size - len(choices)) * neural + math.fsum(item[1] for item in choices.values())
            rate = (size + expected) / dspark_hybrid_step_ms
            if _wins(rate, dspark_hybrid_step_ms, best):
                best = _batch_plan(slots, "dspark_hybrid", neural_depth, choices,
                                   rate, dspark_hybrid_step_ms, "hybrid_has_best_expected_goodput")

        with self._lock:
            self._modes[best.batch_mode] += 1
        return best

    def stats(self) -> dict[str, Any]:
        """Return a detached snapshot; counts represent emitted verifier outcomes."""
        with self._lock:
            return {
                "source_acceptance_ewma": self._rates.copy(),
                "source_proposed_tokens": self._proposed.copy(),
                "source_accepted_tokens": self._accepted.copy(),
                "total_proposed_tokens": sum(self._proposed.values()),
                "total_accepted_tokens": sum(self._accepted.values()),
                "mode_selection_counts": self._modes.copy(),
                "sessions_tracked": len(self._sessions),
                "sessions_capacity": self._max_sessions,
            }
