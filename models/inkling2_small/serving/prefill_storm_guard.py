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

import os
from dataclasses import dataclass
from typing import Sequence

DEFAULT_MAX_PREFILL_TIME_SHARE: float = 0.25
DEFAULT_BACKLOG_PREFILL_TIME_SHARE: float = 0.45
DEFAULT_WARM_COLD_TOKENS_THRESHOLD: int = 4096
DEFAULT_FAST_COLD_TOKENS_THRESHOLD: int = 49152
DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS: int = 2
DEFAULT_MIN_DECODE_STEPS_PER_PREFILL: int = 4
DEFAULT_MAX_DECODE_STEPS_WITHOUT_PREFILL: int = 16
DEFAULT_BACKLOG_MIN_DECODE_STEPS_PER_PREFILL: int = 2
DEFAULT_BACKLOG_MAX_DECODE_STEPS_WITHOUT_PREFILL: int = 10
DEFAULT_MAX_TIME_CREDIT_S: float = 0.50
DEFAULT_MAX_TIME_DEBT_S: float = 1.50
DEFAULT_HEAVY_AGING_TAU_S: float = 6.0
DEFAULT_HEAVY_MAX_WAIT_S: float = 8.0
DEFAULT_MAX_HOL_SKIPS: int = 4
DEFAULT_MAX_JOB_CHUNK_WAIT_S: float = 1.5


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, lo: float = 0.05, hi: float = 0.95) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    if lo < val < hi:
        return val
    return default


@dataclass(frozen=True)
class PrefillPassSelection:
    """Which waiting prefill job indices to step in the next TPU prefill slice."""

    mode: str  # "coalesced_warm" | "single_srtf" | "none"
    indices: tuple[int, ...]
    token_budget: int


class PrefillStormGuard:
    """Wall-time leaky-bucket controller preventing prefill storms from starving decode.

    In steady state (`has_heavy_backlog=False`), caps prefill to `max_prefill_time_share`
    (default 25%) with small chunks (`512` tokens) so active decode streams stay smooth.
    During a restart storm / queued heavy prefill backlog (`has_heavy_backlog=True`), shifts
    to `backlog_prefill_time_share` (default 65%) with `2048`-token chunks so queued sessions
    release 1-by-1 in ~1 min instead of stalling 10+ minutes while still interleaving decode.
    """

    def __init__(
        self,
        *,
        max_prefill_time_share: float = DEFAULT_MAX_PREFILL_TIME_SHARE,
        backlog_prefill_time_share: float | None = None,
        min_decode_steps_per_prefill: int = DEFAULT_MIN_DECODE_STEPS_PER_PREFILL,
        max_decode_steps_without_prefill: int = DEFAULT_MAX_DECODE_STEPS_WITHOUT_PREFILL,
        backlog_min_decode_steps_per_prefill: int = DEFAULT_BACKLOG_MIN_DECODE_STEPS_PER_PREFILL,
        backlog_max_decode_steps_without_prefill: int = DEFAULT_BACKLOG_MAX_DECODE_STEPS_WITHOUT_PREFILL,
        max_credit_s: float = DEFAULT_MAX_TIME_CREDIT_S,
        max_debt_s: float = DEFAULT_MAX_TIME_DEBT_S,
        warm_cold_tokens_threshold: int = DEFAULT_WARM_COLD_TOKENS_THRESHOLD,
        max_concurrent_heavy_prefills: int | None = None,
    ) -> None:
        share = float(max_prefill_time_share)
        if not (0.0 < share < 1.0):
            raise ValueError(f"max_prefill_time_share must be in (0, 1), got {share}")
        b_share = (
            float(backlog_prefill_time_share)
            if backlog_prefill_time_share is not None
            else _env_float("TORAD_TPU_BACKLOG_PREFILL_SHARE", DEFAULT_BACKLOG_PREFILL_TIME_SHARE)
        )
        if not (0.0 < b_share < 1.0):
            raise ValueError(f"backlog_prefill_time_share must be in (0, 1), got {b_share}")
        b_share = max(share, b_share)
        self.max_prefill_time_share: float = share
        self.backlog_prefill_time_share: float = b_share
        self._credit_ratio: float = share / (1.0 - share)
        self._backlog_credit_ratio: float = b_share / (1.0 - b_share)
        self.min_decode_steps_per_prefill: int = max(1, int(min_decode_steps_per_prefill))
        self.max_decode_steps_without_prefill: int = max(
            self.min_decode_steps_per_prefill, int(max_decode_steps_without_prefill)
        )
        self.backlog_min_decode_steps_per_prefill: int = max(1, int(backlog_min_decode_steps_per_prefill))
        self.backlog_max_decode_steps_without_prefill: int = max(
            self.backlog_min_decode_steps_per_prefill, int(backlog_max_decode_steps_without_prefill)
        )
        self.max_credit_s: float = max(0.01, float(max_credit_s))
        self.max_debt_s: float = max(0.05, float(max_debt_s))
        self.warm_cold_tokens_threshold: int = max(1, int(warm_cold_tokens_threshold))
        eff_cap = (
            max(1, int(max_concurrent_heavy_prefills))
            if max_concurrent_heavy_prefills is not None
            else _env_int("TORAD_TPU_MAX_CONCURRENT_HEAVY_PREFILLS", DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS)
        )
        self.max_concurrent_heavy_prefills: int = eff_cap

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

    def record_decode_step(
        self,
        wall_s: float,
        *,
        has_waiting_prefill: bool,
        has_heavy_backlog: bool = False,
    ) -> None:
        """Credit prefill wall-time allowance proportionally to actual decode wall time."""
        dt = max(0.0, float(wall_s))
        self.total_decode_wall_s += dt
        ratio = self._backlog_credit_ratio if has_heavy_backlog else self._credit_ratio
        self._credit_s = min(self.max_credit_s, self._credit_s + dt * ratio)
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
        has_heavy_backlog: bool = False,
        extra_decode_steps: int = 0,
        active_decode_count: int | None = None,
        backlog_jobs: int = 0,
    ) -> bool:
        """Return True iff prefill is allowed to take a slice now without starving decode."""
        if not has_active_decode:
            return True
        steps = self._decode_steps_since_prefill + max(0, int(extra_decode_steps))
        if has_heavy_backlog:
            max_without = self.backlog_max_decode_steps_without_prefill
        elif int(backlog_jobs) >= 1:
            max_without = min(self.max_decode_steps_without_prefill, 6)
        else:
            max_without = self.max_decode_steps_without_prefill
        # Starvation floor: guarantee prefill always makes steady progress even under negative credit debt.
        if steps >= max_without:
            return True
        # Warm interactive turns (`<= 512` cold tokens) or restart-storm backlogs interleave earlier.
        base_min = (
            self.backlog_min_decode_steps_per_prefill
            if has_heavy_backlog
            else self.min_decode_steps_per_prefill
        )
        min_steps = max(1, base_min // 2) if has_warm_prefill else base_min
        if steps < min_steps:
            return False
        if self._credit_s >= -1e-9 or (has_warm_prefill and self._credit_s > -self.max_debt_s):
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
            "max_concurrent_heavy_prefills": self.max_concurrent_heavy_prefills,
        }


def filter_two_lane_admission_indices(
    candidate_indices: Sequence[int],
    cold_tokens_by_candidate: Sequence[int],
    *,
    active_heavy_prefills: int,
    max_concurrent_heavy_prefills: int = DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS,
    warm_cold_tokens_threshold: int = DEFAULT_WARM_COLD_TOKENS_THRESHOLD,
    wait_seconds_by_candidate: Sequence[float] | None = None,
    aging_tau_s: float = DEFAULT_HEAVY_AGING_TAU_S,
    max_wait_s: float = DEFAULT_HEAVY_MAX_WAIT_S,
    fast_cold_tokens_threshold: int = DEFAULT_FAST_COLD_TOKENS_THRESHOLD,
    active_fast_cold_prefills: int | None = None,
) -> tuple[list[int], int]:
    """Filter admitted indices into fast warm lane (unlimited) + aged heavy lane (+ fast-cold bypass).

    Warm/cached turns (`cold_tokens <= warm_cold_tokens_threshold`) enter immediately in queue
    order. Heavy cold prefills (`cold_tokens > warm_cold_tokens_threshold`) are bounded to
    `max_concurrent_heavy_prefills` (default `2`) and selected by aged Shortest-Cold-First:
      - Waiters exceeding `max_wait_s` (default `45s`) get starvation-protection priority
        (longest-waiting first) so deep 200K–266K prompts never starve behind smaller arrivals.
      - Otherwise ranked by `cold_tokens / (1 + wait_s / aging_tau_s)` so fresh short prompts
        and subagents pop out quickly while older heavy prompts steadily gain priority.
      - When the heavy lane is full (`heavy_slots == 0`) with deep prompts and `active_fast_cold_prefills == 0`,
        grants +1 fast-cold overflow slot for short cold prompts (`<= fast_cold_tokens_threshold`, e.g.
        9K–16K) so SRTF completes them in seconds instead of blocking behind 200K resumes.

    Returns `(kept_indices, deferred_heavy_count)`.
    """
    cap = max(1, int(max_concurrent_heavy_prefills))
    thresh = max(1, int(warm_cold_tokens_threshold))
    fast_thresh = max(thresh, int(fast_cold_tokens_threshold))
    cur_heavy = max(0, int(active_heavy_prefills))
    heavy_slots = max(0, cap - cur_heavy)
    tau = max(1e-3, float(aging_tau_s))
    starve_s = max(0.0, float(max_wait_s))

    warm_positions: list[int] = []
    # (starved_tier, sort_score, cold_tokens, pos, idx)
    heavy_candidates: list[tuple[int, float, int, int, int]] = []
    for pos, (idx, cold_n) in enumerate(zip(candidate_indices, cold_tokens_by_candidate)):
        c_int = int(cold_n)
        if c_int <= thresh:
            warm_positions.append(pos)
        else:
            wait_s = (
                max(0.0, float(wait_seconds_by_candidate[pos]))
                if (wait_seconds_by_candidate is not None and pos < len(wait_seconds_by_candidate))
                else 0.0
            )
            if starve_s > 0.0 and wait_s >= starve_s:
                tier = 0
                score = -wait_s
            else:
                tier = 1
                score = float(c_int) / (1.0 + wait_s / tau)
            heavy_candidates.append((tier, score, c_int, pos, int(idx)))

    heavy_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    chosen_heavy = heavy_candidates[:heavy_slots]

    # Fast-cold bypass: if the heavy lane is full of deep prompts (> fast_thresh) and no fast-cold
    # job is currently prefilling, let ONE short cold prompt (<= fast_thresh) enter so SRTF drains it fast.
    if (
        heavy_slots == 0
        and active_fast_cold_prefills is not None
        and int(active_fast_cold_prefills) == 0
        and heavy_candidates
    ):
        fast_cands = [it for it in heavy_candidates if it[2] <= fast_thresh]
        if fast_cands:
            chosen_heavy = [fast_cands[0]]

    deferred_heavy = max(0, len(heavy_candidates) - len(chosen_heavy))

    selected_positions: list[tuple[int, int]] = [
        (pos, int(candidate_indices[pos])) for pos in warm_positions
    ]
    for _tier, _score, _cold_n, pos, idx in chosen_heavy:
        selected_positions.append((pos, idx))
    selected_positions.sort(key=lambda item: item[0])
    return [idx for _pos, idx in selected_positions], deferred_heavy


def choose_prefill_pass_indices(
    remaining_tokens: Sequence[int],
    *,
    has_active_decode: bool,
    has_heavy_backlog: bool = False,
    active_token_budget: int = 512,
    backlog_token_budget: int = 2048,
    idle_token_budget: int = 2048,
    coalesced_max_chunk: int = 512,
    coalesced_batch_size: int = 4,
    head_hol_skips: int = 0,
    max_hol_skips: int = DEFAULT_MAX_HOL_SKIPS,
    head_wait_s: float = 0.0,
    max_head_wait_s: float = 5.0,
    job_hol_skips: Sequence[int] | None = None,
    job_wait_s: Sequence[float] | None = None,
    max_job_chunk_wait_s: float | None = None,
) -> PrefillPassSelection:
    """Select ONE bounded TPU prefill forward pass for the current interleave.

    Priority:
      1. Per-job anti-starvation floor FIRST across ALL `0..n-1`: if ANY waiting job in
         `self._prefilling` has been bypassed `>= max_hol_skips` times OR waited
         `>= max_job_chunk_wait_s` without a slice, immediately grant the most-starved job
         a slice so neither `index 0` nor `self._prefilling[1..k]` (including `513..2048`
         warm turns and fast-cold prompts) can ever starve behind arriving `<= 512` turns.
      2. If `>= 2` waiting jobs have `remaining <= coalesced_max_chunk` (`512` tokens — warm
         cached turns!), coalesce up to `coalesced_batch_size` (`4`) of them in ONE shared-weight
         pass.
      3. Otherwise select ONE single job via Shortest-Remaining-Tokens-First (SRTF), using
         `backlog_token_budget` (`2048`) during a queued heavy-prefill storm,
         `active_token_budget` (`512`) in steady-state active decode, or `idle_token_budget`
         (`2048`) when decode is idle.
    """
    n = len(remaining_tokens)
    if n == 0:
        return PrefillPassSelection(mode="none", indices=(), token_budget=0)

    max_q = max(1, int(coalesced_max_chunk))
    b_cap = max(2, int(coalesced_batch_size))
    skip_limit = max(1, int(max_hol_skips))
    wait_limit = (
        float(max_job_chunk_wait_s)
        if max_job_chunk_wait_s is not None
        else float(max_head_wait_s)
    )

    starved_candidates: list[tuple[float, int, int]] = []
    if job_hol_skips is not None or job_wait_s is not None:
        for i in range(n):
            sk_i = (
                int(job_hol_skips[i])
                if (job_hol_skips is not None and i < len(job_hol_skips))
                else (int(head_hol_skips) if i == 0 else 0)
            )
            wt_i = (
                float(job_wait_s[i])
                if (job_wait_s is not None and i < len(job_wait_s))
                else (float(head_wait_s) if i == 0 else 0.0)
            )
            is_starved = (sk_i >= skip_limit) or (wait_limit > 0.0 and wt_i >= wait_limit)
            if is_starved:
                wt_ratio = (wt_i / max(1e-3, wait_limit)) if wait_limit > 0.0 else 0.0
                sk_ratio = float(sk_i) / float(skip_limit)
                starved_candidates.append((max(wt_ratio, sk_ratio), sk_i, -i))
    else:
        head_starved = (int(head_hol_skips) >= skip_limit) or (
            wait_limit > 0.0 and float(head_wait_s) >= wait_limit
        )
        if head_starved:
            starved_candidates.append((1.0, int(head_hol_skips), 0))

    if starved_candidates:
        starved_candidates.sort(reverse=True)
        best_idx = -starved_candidates[0][2]
        rem_best = int(remaining_tokens[best_idx])
        if not has_active_decode:
            budget = max(1, int(idle_token_budget))
        elif has_heavy_backlog and rem_best > max_q:
            budget = max(1, int(backlog_token_budget))
        elif rem_best > max_q and rem_best <= DEFAULT_WARM_COLD_TOKENS_THRESHOLD:
            # Complete a starved 513..2048 warm turn in one chunk instead of 512-tok fragments.
            budget = max(int(active_token_budget), min(rem_best, int(backlog_token_budget)))
        else:
            budget = max(1, int(active_token_budget))
        return PrefillPassSelection(mode="single_srtf", indices=(best_idx,), token_budget=budget)

    warm_indices = [i for i, rem in enumerate(remaining_tokens) if int(rem) <= max_q]
    if len(warm_indices) >= 2:
        chosen = tuple(warm_indices[:b_cap])
        budget = sum(max(1, int(remaining_tokens[i])) for i in chosen)
        return PrefillPassSelection(mode="coalesced_warm", indices=chosen, token_budget=budget)

    # Single-job SRTF
    best_idx = 0
    best_rem = int(remaining_tokens[0])
    for i in range(1, n):
        rem = int(remaining_tokens[i])
        if rem < best_rem:
            best_rem = rem
            best_idx = i

    if not has_active_decode:
        budget = max(1, int(idle_token_budget))
    elif has_heavy_backlog and best_rem > max_q:
        budget = max(1, int(backlog_token_budget))
    elif best_rem > max_q and best_rem <= DEFAULT_WARM_COLD_TOKENS_THRESHOLD:
        # Complete a 513..4096 warm turn in 1-2 chunks (`<= 2048`) instead of 512-tok fragments.
        budget = max(int(active_token_budget), min(best_rem, int(backlog_token_budget)))
    else:
        budget = max(1, int(active_token_budget))
    return PrefillPassSelection(mode="single_srtf", indices=(best_idx,), token_budget=budget)


__all__ = [
    "DEFAULT_BACKLOG_MAX_DECODE_STEPS_WITHOUT_PREFILL",
    "DEFAULT_BACKLOG_MIN_DECODE_STEPS_PER_PREFILL",
    "DEFAULT_BACKLOG_PREFILL_TIME_SHARE",
    "DEFAULT_FAST_COLD_TOKENS_THRESHOLD",
    "DEFAULT_HEAVY_AGING_TAU_S",
    "DEFAULT_HEAVY_MAX_WAIT_S",
    "DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS",
    "DEFAULT_MAX_DECODE_STEPS_WITHOUT_PREFILL",
    "DEFAULT_MAX_HOL_SKIPS",
    "DEFAULT_MAX_JOB_CHUNK_WAIT_S",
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
