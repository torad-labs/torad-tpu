"""In-process rollout decisions for a primary and a candidate serving binary.

A caller runs the probes, sends shadow requests, and routes traffic according to
the verdict. The gate never receives live prompts or completions. It retains
only derived measurements, not sample IDs, request IDs, or probe detail.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from hashlib import blake2b
from math import ceil
from statistics import median
from threading import Lock
from typing import Any, Callable, NamedTuple


ROLLOUT_STAGES: tuple[str, ...] = (
    "probing", "shadow", "canary_10pct", "canary_50pct", "promoted", "rolled_back"
)
_TRAFFIC_WEIGHTS = dict(zip(ROLLOUT_STAGES, (0.0, 0.0, 0.10, 0.50, 1.0, 0.0)))
_SHADOW_STAGES = ROLLOUT_STAGES[1:4]
_HASH_SPACE = 1 << 64


@dataclass(frozen=True)
class CanaryProbeSpec:
    probe_id: str
    category: str
    messages: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...]
    max_tokens: int
    temperature: float
    expected_substring: str | None = None
    require_valid_tool_json: bool = False


def build_synthetic_canary_probes() -> tuple[CanaryProbeSpec, ...]:
    """Return fresh, deterministic fixtures for the server's Messages route."""
    return (
        CanaryProbeSpec(
            probe_id="greedy-echo",
            category="greedy_determinism",
            messages=({"role": "user", "content": "Reply with exactly: CANARY READY"},),
            tools=(),
            max_tokens=32,
            temperature=0.0,
            expected_substring="CANARY READY",
        ),
        CanaryProbeSpec(
            probe_id="tool-schema",
            category="tool_json_schema",
            messages=(
                {
                    "role": "user",
                    "content": "Call set_canary_mode with mode verify. Do not reply with text.",
                },
            ),
            tools=(
                {
                    "name": "set_canary_mode",
                    "description": "Select the mode for a synthetic smoke probe.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"mode": {"type": "string", "enum": ["verify"]}},
                        "required": ["mode"],
                        "additionalProperties": False,
                    },
                },
            ),
            max_tokens=96,
            temperature=0.0,
            require_valid_tool_json=True,
        ),
        CanaryProbeSpec(
            probe_id="multi-turn-recall",
            category="multi_turn_continuity",
            messages=(
                {"role": "user", "content": "Remember this label: blue-kite-47."},
                {"role": "assistant", "content": "I'll remember the label."},
                {"role": "user", "content": "What was the label? Reply with only the label."},
            ),
            tools=(),
            max_tokens=32,
            temperature=0.0,
            expected_substring="blue-kite-47",
        ),
    )


@dataclass(frozen=True)
class ShadowComparisonSample:
    """Comparison telemetry only; sample_id must be an opaque identifier."""

    sample_id: str
    timestamp: float
    is_greedy: bool
    primary_status: int
    candidate_status: int
    primary_ttft_ms: float
    candidate_ttft_ms: float
    candidate_max_itl_ms: float
    primary_tokens: int
    candidate_tokens: int
    exact_prefix_match_tokens: int
    tool_json_valid: bool = True


@dataclass(frozen=True)
class CanaryGateVerdict:
    stage: str
    traffic_weight: float
    healthy: bool
    reason: str
    window_samples: int
    candidate_5xx_rate: float
    greedy_mismatch_rate: float
    p95_candidate_itl_ms: float
    median_ttft_ratio: float


class _Measurement(NamedTuple):
    candidate_5xx: bool
    greedy_mismatch: bool | None
    max_itl_ms: float
    ttft_ratio: float | None


class CanaryShadowGateV3:
    """Serialize admission and rollout decisions; attribute evidence on receipt.

    Each traffic stage has its own rolling window. A transition verdict carries
    the measurements that triggered it, while the next stage starts collecting
    from zero. The caller must release each acquired slot once, even on rollback
    or reset.
    """

    def __init__(
        self,
        *,
        shadow_sample_rate: float = 0.02,
        max_concurrent_shadows: int = 2,
        min_samples_per_stage: int = 20,
        max_5xx_rate: float = 0.01,
        max_greedy_mismatch_rate: float = 0.05,
        max_p95_itl_ms: float = 250.0,
        max_ttft_ratio: float = 1.35,
        window_size: int = 128,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not 0.0 <= shadow_sample_rate <= 1.0:
            raise ValueError("shadow_sample_rate must be in [0, 1]")
        if max_concurrent_shadows < 0 or min_samples_per_stage < 1 or window_size < 1:
            raise ValueError("shadow concurrency must be nonnegative; sample counts must be positive")
        if not (0.0 <= max_5xx_rate <= 1.0 and 0.0 <= max_greedy_mismatch_rate <= 1.0):
            raise ValueError("error rate limits must be in [0, 1]")
        if not (max_p95_itl_ms >= 0.0 and max_ttft_ratio >= 0.0):
            raise ValueError("latency limits must be nonnegative")

        self._lock = Lock()
        self._clock = clock
        self._sample_threshold = int(shadow_sample_rate * _HASH_SPACE)
        self._max_concurrent_shadows = max_concurrent_shadows
        self._active_shadows = 0
        self._min_samples_per_stage = min_samples_per_stage
        self._max_5xx_rate = max_5xx_rate
        self._max_greedy_mismatch_rate = max_greedy_mismatch_rate
        self._max_p95_itl_ms = max_p95_itl_ms
        self._max_ttft_ratio = max_ttft_ratio
        self._window: deque[_Measurement] = deque(maxlen=window_size)
        self.reset()

    def record_probe_results(
        self, *, total_probes: int, passed_probes: int, detail: str = ""
    ) -> CanaryGateVerdict:
        """Resolve probing once. Caller-supplied diagnostics are not retained."""
        with self._lock:
            if self._verdict.stage != "probing":
                return self._verdict
            if total_probes > 0 and passed_probes == total_probes:
                return self._transition(self._verdict, "shadow", "probes_passed")
            return self._transition(self._verdict, "rolled_back", "probe_failed")

    def try_acquire_shadow_slot(self, request_id: str) -> bool:
        """Admit a deterministic sample without retaining the request ID."""
        with self._lock:
            if (
                self._verdict.stage not in _SHADOW_STAGES
                or self._active_shadows >= self._max_concurrent_shadows
            ):
                return False
            digest = blake2b(request_id.encode("utf-8"), digest_size=8).digest()
            if int.from_bytes(digest, "big") >= self._sample_threshold:
                return False
            self._active_shadows += 1
            return True

    def release_shadow_slot(self) -> None:
        with self._lock:
            if self._active_shadows:
                self._active_shadows -= 1

    def record_shadow_comparison(self, sample: ShadowComparisonSample) -> CanaryGateVerdict:
        """Consume one comparison, checking failures before advancing traffic."""
        with self._lock:
            stage = self._verdict.stage
            if stage in ("probing", "rolled_back"):
                return self._verdict

            mismatch = None
            if sample.is_greedy:
                mismatch = (
                    sample.primary_tokens > 0
                    and sample.exact_prefix_match_tokens
                    < min(sample.primary_tokens, sample.candidate_tokens, 16)
                )
            # A primary without a first token supplies no baseline for a ratio.
            ratio = None
            if sample.primary_ttft_ms > 0.0:
                ratio = sample.candidate_ttft_ms / sample.primary_ttft_ms
            self._window.append(
                _Measurement(
                    500 <= sample.candidate_status < 600,
                    mismatch,
                    sample.candidate_max_itl_ms,
                    ratio,
                )
            )
            self._samples_in_current_stage += 1
            verdict = self._measure(stage)
            if not sample.tool_json_valid:
                return self._transition(verdict, "rolled_back", "tool_json_invalid")
            breach = self._breach(verdict)
            if breach:
                if self._samples_in_current_stage >= 5:
                    return self._transition(verdict, "rolled_back", breach)
                verdict = replace(verdict, healthy=False, reason=breach)
            elif stage in _SHADOW_STAGES and (
                self._samples_in_current_stage >= self._min_samples_per_stage
            ):
                next_stage = ROLLOUT_STAGES[ROLLOUT_STAGES.index(stage) + 1]
                return self._transition(verdict, next_stage, "stage_passed")

            self._verdict = verdict
            return verdict

    def verdict(self) -> CanaryGateVerdict:
        with self._lock:
            return self._verdict

    def reset(self) -> None:
        """Restart probing without releasing leases still held by callers."""
        with self._lock:
            self._transition(
                CanaryGateVerdict("probing", 0.0, True, "awaiting_probes", 0, 0.0, 0.0, 0.0, 0.0),
                "probing",
                "awaiting_probes",
            )

    def stats(self) -> dict[str, Any]:
        """Return an atomic, detached snapshot of the last decision and active stage."""
        with self._lock:
            return {
                **asdict(self._verdict),
                "samples_in_current_stage": self._samples_in_current_stage,
                "active_shadows": self._active_shadows,
                "stage_started_at": self._stage_started_at,
            }

    def _transition(
        self, verdict: CanaryGateVerdict, stage: str, reason: str
    ) -> CanaryGateVerdict:
        self._stage_started_at = self._clock()
        self._window.clear()
        self._samples_in_current_stage = 0
        self._verdict = replace(
            verdict, stage=stage, traffic_weight=_TRAFFIC_WEIGHTS[stage],
            healthy=stage != "rolled_back", reason=reason,
        )
        return self._verdict

    def _measure(self, stage: str) -> CanaryGateVerdict:
        n = len(self._window)
        greedy = [m.greedy_mismatch for m in self._window if m.greedy_mismatch is not None]
        ratios = [m.ttft_ratio for m in self._window if m.ttft_ratio is not None]
        itls = sorted(m.max_itl_ms for m in self._window)
        return CanaryGateVerdict(
            stage=stage,
            traffic_weight=_TRAFFIC_WEIGHTS[stage],
            healthy=True,
            reason="collecting_samples" if stage != "promoted" else "promoted",
            window_samples=n,
            candidate_5xx_rate=sum(m.candidate_5xx for m in self._window) / n,
            greedy_mismatch_rate=sum(greedy) / len(greedy) if greedy else 0.0,
            p95_candidate_itl_ms=itls[ceil(0.95 * n) - 1],
            median_ttft_ratio=median(ratios) if ratios else 0.0,
        )

    def _breach(self, verdict: CanaryGateVerdict) -> str:
        if verdict.candidate_5xx_rate > self._max_5xx_rate:
            return "candidate_5xx_rate"
        if verdict.p95_candidate_itl_ms > self._max_p95_itl_ms:
            return "p95_candidate_itl_ms"
        if verdict.median_ttft_ratio > self._max_ttft_ratio:
            return "median_ttft_ratio"
        if verdict.greedy_mismatch_rate > self._max_greedy_mismatch_rate:
            return "greedy_mismatch_rate"
        return ""
