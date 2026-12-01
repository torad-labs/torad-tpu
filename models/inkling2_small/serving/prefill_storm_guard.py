"""Graceful prefill-storm protection for continuous-batching TPU serving.

Prevents bursts of cold/long prefills from starving active decode and compaction streams:
  1. **Wall-time-paced decode protection (`PrefillStormGuard`)**: leaky-bucket time credit
     ensuring prefill uses at most `max_prefill_time_share` (default 25%) of TPU wall time
     while active decodes are streaming (guaranteeing >=75% decode throughput for live turns
     and compactions), while allowing 100% prefill throughput when decode is idle.
  2. **Two-lane admission (`filter_two_lane_admission_indices`)**: warm/cached turns
     (`cold_tokens <= 2048`) bypass immediately into active prefill, while heavy cold prefills
     (`cold_tokens > 2048`) are bounded to at most `max_concurrent_heavy_prefills` (default 2)
     in flight so extra cold bursts wait cleanly in `_pending` without pinning HBM pages or
     thrashing slots.
  3. **Bounded single-pass prefill selection (`choose_prefill_pass_indices`)**: while active
     decodes are streaming, executes at most ONE TPU forward pass per interleave — either
     coalescing `2..4` short warm suffixes (`<= 512` tokens) or running ONE shortest-remaining
     chunk (`<= 512` tokens) — completely eliminating degenerate multi-pass 16-token loops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

DEFAULT_MAX_PREFILL_TIME_SHARE: float = 0.25
DEFAULT_WARM_COLD_TOKENS_THRESHOLD: int = 2048
DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS: int = 2
DEFAULT_MIN_DECODE_STEPS_PER_PREFILL: int = 4
DEFAULT_MAX_DECODE_STEPS_WITHOUT_PREFILL: int = 16
DEFAULT_MAX_TIME_CREDIT_S: float = 0.50
DEFAULT_MAX_TIME_DEBT_S: float = 1.50


@dataclass(frozen=True)
class PrefillPassSelection:
    """Which waiting prefill job indices to step in the next TPU prefill slice."""

    mode: str  # "coalesced_warm" | "single_srtf" | "none"
    indices: tuple[int, ...]
    token_budget: int


class PrefillStormGuard:
    """Wall-time leaky-bucket controller preventing prefill storms from starving decode."""

    def __init__(
        self,
        *,
        max_prefill_time_share: float = DEFAULT_MAX_PREFILL_TIME_SHARE,
        min_decode_steps_per_prefill: int = DEFAULT_MIN_DECODE_STEPS_PER_PREFILL,
        max_decode_steps_without_prefill: int = DEFAULT_MAX_DECODE_STEPS_WITHOUT_PREFILL,
        max_credit_s: float = DEFAULT_MAX_TIME_CREDIT_S,
        max_debt_s: float = DEFAULT_MAX_TIME_DEBT_S,
        warm_cold_tokens_threshold: int = DEFAULT_WARM_COLD_TOKENS_THRESHOLD,
        max_concurrent_heavy_prefills: int = DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS,
    ) -> None:
        share = float(max_prefill_time_share)
        if not (0.0 < share < 1.0):
            raise ValueError(f"max_prefill_time_share must be in (0, 1), got {share}")
        self.max_prefill_time_share: float = share
        self._credit_ratio: float = share / (1.0 - share)
        self.min_decode_steps_per_prefill: int = max(1, int(min_decode_steps_per_prefill))
        self.max_decode_steps_without_prefill: int = max(
            self.min_decode_steps_per_prefill, int(max_decode_steps_without_prefill)
        )
        self.max_credit_s: float = max(0.01, float(max_credit_s))
        self.max_debt_s: float = max(0.05, float(max_debt_s))
        self.warm_cold_tokens_threshold: int = max(1, int(warm_cold_tokens_threshold))
        self.max_concurrent_heavy_prefills: int = max(1, int(max_concurrent_heavy_prefills))

        self._credit_s: float = 0.0
        self._decode_steps_since_prefill: int = 0
        self.total_decode_wall_s: float = 0.0
        self.total_prefill_wall_s: float = 0.0
        self.prefill_deferrals: int = 0
        self.heavy_admission_deferrals: int = 0

    def reset_idle(self) -> None:
        """Reset decode-step streak when no prefills are waiting."""
        self._decode_steps_since_prefill = 0
        if self._credit_s < 0.0:
            self._credit_s = 0.0

    def record_decode_step(self, wall_s: float, *, has_waiting_prefill: bool) -> None:
        """Credit prefill wall-time allowance proportionally to actual decode wall time."""
        dt = max(0.0, float(wall_s))
        self.total_decode_wall_s += dt
        self._credit_s = min(self.max_credit_s, self._credit_s + dt * self._credit_ratio)
        if has_waiting_prefill:
            self._decode_steps_since_prefill += 1
        else:
            self._decode_steps_since_prefill = 0

    def record_prefill_slice(self, wall_s: float, *, while_decode_active: bool) -> None:
        """Debit actual TPU wall time spent in prefill (only while active decodes exist)."""
        dt = max(0.0, float(wall_s))
        self.total_prefill_wall_s += dt
        self._decode_steps_since_prefill = 0
        if while_decode_active:
            self._credit_s = max(-self.max_debt_s, self._credit_s - dt)

    def should_interleave_prefill(
        self,
        *,
        has_active_decode: bool,
        has_warm_prefill: bool = False,
        extra_decode_steps: int = 0,
    ) -> bool:
        """Return True iff prefill is allowed to take ONE slice now without starving decode."""
        if not has_active_decode:
            return True
        steps = self._decode_steps_since_prefill + max(0, int(extra_decode_steps))
        # Starvation floor: guarantee prefill always makes steady progress even under fast decode.
        if steps >= self.max_decode_steps_without_prefill:
            return True
        # Warm interactive turns (`<= 512` cold tokens) may interleave slightly earlier when credit >= 0.
        min_steps = (
            max(1, self.min_decode_steps_per_prefill // 2)
            if has_warm_prefill
            else self.min_decode_steps_per_prefill
        )
        if steps < min_steps:
            return False
        if self._credit_s >= -1e-9:
            return True
        self.prefill_deferrals += 1
        return False

    def stats(self) -> dict[str, float | int]:
        total = self.total_decode_wall_s + self.total_prefill_wall_s
        prefill_share = (self.total_prefill_wall_s / total) if total > 0.0 else 0.0
        return {
            "credit_ms": round(self._credit_s * 1000.0, 2),
            "decode_steps_since_prefill": self._decode_steps_since_prefill,
            "prefill_wall_share": round(prefill_share, 4),
            "prefill_deferrals": self.prefill_deferrals,
            "heavy_admission_deferrals": self.heavy_admission_deferrals,
        }


def filter_two_lane_admission_indices(
    candidate_indices: Sequence[int],
    cold_tokens_by_candidate: Sequence[int],
    *,
    active_heavy_prefills: int,
    max_concurrent_heavy_prefills: int = DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS,
    warm_cold_tokens_threshold: int = DEFAULT_WARM_COLD_TOKENS_THRESHOLD,
) -> tuple[list[int], int]:
    """Filter admitted indices into fast warm lane (unlimited) + bounded heavy cold lane.

    Returns `(kept_indices, deferred_heavy_count)`.
    """
    cap = max(1, int(max_concurrent_heavy_prefills))
    thresh = max(1, int(warm_cold_tokens_threshold))
    cur_heavy = max(0, int(active_heavy_prefills))

    kept: list[int] = []
    deferred_heavy = 0
    for idx, cold_n in zip(candidate_indices, cold_tokens_by_candidate):
        if int(cold_n) <= thresh:
            kept.append(int(idx))
        elif cur_heavy < cap:
            kept.append(int(idx))
            cur_heavy += 1
        else:
            deferred_heavy += 1
    return kept, deferred_heavy


def choose_prefill_pass_indices(
    remaining_tokens: Sequence[int],
    *,
    has_active_decode: bool,
    active_token_budget: int = 512,
    idle_token_budget: int = 2048,
    coalesced_max_chunk: int = 512,
    coalesced_batch_size: int = 4,
    head_hol_skips: int = 0,
    max_hol_skips: int = 8,
) -> PrefillPassSelection:
    """Select strictly ONE bounded TPU prefill forward pass for the current interleave.

    Priority:
      1. If `>= 2` waiting jobs have `remaining <= coalesced_max_chunk` (`512` tokens — warm
         cached turns!), coalesce up to `coalesced_batch_size` (`4`) of them in ONE shared-weight
         pass and yield immediately back to decode without touching heavy cold prefills.
      2. Otherwise select ONE single job via Shortest-Remaining-Tokens-First (SRTF) with
         `max_hol_skips` starvation guard, bounded by `active_token_budget` when decodes are
         active or `idle_token_budget` when decode is idle.
    """
    n = len(remaining_tokens)
    if n == 0:
        return PrefillPassSelection(mode="none", indices=(), token_budget=0)

    max_q = max(1, int(coalesced_max_chunk))
    b_cap = max(2, int(coalesced_batch_size))
    warm_indices = [i for i, rem in enumerate(remaining_tokens) if int(rem) <= max_q]
    if len(warm_indices) >= 2:
        chosen = tuple(warm_indices[:b_cap])
        budget = sum(max(1, int(remaining_tokens[i])) for i in chosen)
        return PrefillPassSelection(mode="coalesced_warm", indices=chosen, token_budget=budget)

    # Single-job SRTF with head-of-line anti-starvation guard
    if head_hol_skips >= max_hol_skips:
        best_idx = 0
    else:
        best_idx = 0
        best_rem = int(remaining_tokens[0])
        for i in range(1, n):
            rem = int(remaining_tokens[i])
            if rem < best_rem:
                best_rem = rem
                best_idx = i

    budget = max(1, int(active_token_budget if has_active_decode else idle_token_budget))
    return PrefillPassSelection(mode="single_srtf", indices=(best_idx,), token_budget=budget)


__all__ = [
    "DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS",
    "DEFAULT_MAX_DECODE_STEPS_WITHOUT_PREFILL",
    "DEFAULT_MAX_PREFILL_TIME_SHARE",
    "DEFAULT_MAX_TIME_CREDIT_S",
    "DEFAULT_MAX_TIME_DEBT_S",
    "DEFAULT_MIN_DECODE_STEPS_PER_PREFILL",
    "DEFAULT_WARM_COLD_TOKENS_THRESHOLD",
    "PrefillPassSelection",
    "PrefillStormGuard",
    "choose_prefill_pass_indices",
    "filter_two_lane_admission_indices",
]
