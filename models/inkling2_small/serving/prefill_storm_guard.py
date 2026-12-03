# cython: annotation_typing=False
"""Graceful prefill-storm protection for continuous-batching TPU serving.

Prevents bursts of cold/long prefills from starving active decode and compaction streams:
  1. **Wall-time-paced decode protection (`PrefillStormGuard`)**: leaky-bucket time credit
     ensuring prefill uses at most `max_prefill_time_share` (default 25%) of TPU wall time
     while active decodes are streaming (guaranteeing >=75% decode throughput for live turns
     and compactions), while allowing 100% prefill throughput when decode is idle.
  2. **Two-lane admission + medium-tool fast lane (`filter_two_lane_admission_indices`)**:
     warm/cached turns (`cold_tokens <= 4096`) bypass immediately into active prefill, heavy cold
     prefills are bounded to `max_concurrent_heavy_prefills` (default 2), and `16K-32K` medium
     tool-result turns get accelerated aging and a widened fast-cold overflow lane so they never
     sit behind two 285K cold prefills for hundreds of seconds.
  3. **Quadratic context-depth dynamic prefill selection (`choose_prefill_pass_indices`)**: while
     active decodes are streaming, executes at most ONE TPU forward pass per interleave and
     dynamically clamps the chunk budget by current prefix depth `L` and active decode concurrency
     to already-warmed hardware buckets `(16, 64, 128, 256, 512, 1024, 2048)` with smooth
     transitions (`smooth_factor=0.75`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

from models.inkling2_small.serving.adaptive_chunked_prefill_planner import (
    DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR,
    QuadraticPrefillCostModel,
    WARM_PREFILL_CHUNK_BUCKETS,
    align_chunk_to_warm_bucket,
    compute_dynamic_prefill_chunk_budget,
    context_depth_chunk_cap,
    estimate_fallback_prefix_position,
)

DEFAULT_MAX_PREFILL_TIME_SHARE: float = 0.25
DEFAULT_BACKLOG_PREFILL_TIME_SHARE: float = 0.45
DEFAULT_WARM_COLD_TOKENS_THRESHOLD: int = 4096
DEFAULT_MEDIUM_TOOL_TOKENS_THRESHOLD: int = 32768
DEFAULT_FAST_COLD_TOKENS_THRESHOLD: int = 49152
DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD: int = 65536
DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS: int = 2
DEFAULT_MAX_CONCURRENT_FAST_COLD_PREFILLS: int = 2
DEFAULT_MAX_COLD_BURST_MEDIUM_PREFILLS: int = 4
DEFAULT_MIN_DECODE_STEPS_PER_PREFILL: int = 4
DEFAULT_MAX_DECODE_STEPS_WITHOUT_PREFILL: int = 24
DEFAULT_BACKLOG_MIN_DECODE_STEPS_PER_PREFILL: int = 2
DEFAULT_BACKLOG_MAX_DECODE_STEPS_WITHOUT_PREFILL: int = 20
DEFAULT_MAX_TIME_CREDIT_S: float = 0.50
DEFAULT_MAX_TIME_DEBT_S: float = 1.50
DEFAULT_HEAVY_AGING_TAU_S: float = 6.0
DEFAULT_HEAVY_MAX_WAIT_S: float = 8.0
DEFAULT_MEDIUM_TOOL_AGING_BOOST: float = 2.0
DEFAULT_MEDIUM_TOOL_MAX_WAIT_S: float = 4.0
DEFAULT_MEDIUM_TOOL_OVERFLOW_WAIT_S: float = 8.0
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
        self._explicit_heavy_cap: bool = (
            max_concurrent_heavy_prefills is not None
            or bool(os.environ.get("TORAD_TPU_MAX_CONCURRENT_HEAVY_PREFILLS", "").strip())
        )
        self.max_concurrent_heavy_prefills: int = eff_cap

        self._credit_s: float = 0.0
        self._decode_steps_since_prefill: int = 0
        self.total_decode_wall_s: float = 0.0
        self.total_prefill_wall_s: float = 0.0
        self.prefill_deferrals: int = 0
        self.heavy_admission_deferrals: int = 0
        self._last_active_decode_count: int = 0
        self._decode_step_ema_ms: float | None = None
        self._last_prefill_chunk_budget: int | None = None
        self._cost_model = QuadraticPrefillCostModel()

    def reset_idle(self) -> None:
        """Reset decode-step streak when no prefills are waiting."""
        self._decode_steps_since_prefill = 0
        self._last_prefill_chunk_budget = None
        if self._credit_s < 0.0:
            self._credit_s = 0.0

    def observe_prefill_latency(
        self,
        padded_q_bucket: int,
        batch_size: int,
        elapsed_ms: float,
        *,
        prefix_pos: int = 0,
    ) -> None:
        """Calibrate the guard's quadratic prefill runtime model from observed TPU timings."""
        self._cost_model.observe(
            padded_q_bucket, batch_size, elapsed_ms, prefix_pos=prefix_pos
        )

    def recommended_prefill_token_budget(
        self,
        prefix_pos: int,
        *,
        has_active_decode: bool,
        active_decode_count: int | None = None,
        base_budget: int = 2048,
        itl_slo_ms: float = 250.0,
        smooth_factor: float = DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR,
        warm_buckets: Sequence[int] = WARM_PREFILL_CHUNK_BUCKETS,
    ) -> int:
        """Return a smoothed warm-bucket prefill token budget calibrated to live decode & depth."""
        dec_cnt = (
            max(0, int(active_decode_count))
            if active_decode_count is not None
            else (max(1, self._last_active_decode_count) if has_active_decode else 0)
        )
        chosen = self._cost_model.recommend_chunk_bucket(
            prefix_pos,
            has_active_decode=has_active_decode,
            active_decode_count=dec_cnt,
            max_budget=base_budget,
            itl_slo_ms=itl_slo_ms,
            decode_step_ms=self._decode_step_ema_ms,
            previous_budget=self._last_prefill_chunk_budget if has_active_decode else None,
            smooth_factor=smooth_factor,
            warm_buckets=warm_buckets,
        )
        self._last_prefill_chunk_budget = chosen
        return chosen

    def record_decode_step(
        self,
        wall_s: float,
        *,
        has_waiting_prefill: bool,
        has_heavy_backlog: bool = False,
        update_ema: bool = True,
    ) -> None:
        """Credit prefill wall-time allowance proportionally to actual decode wall time."""
        dt = max(0.0, float(wall_s))
        self.total_decode_wall_s += dt
        if update_ema and dt > 0.0:
            step_ms = dt * 1000.0
            if self._decode_step_ema_ms is None:
                self._decode_step_ema_ms = step_ms
            else:
                self._decode_step_ema_ms += 0.2 * (step_ms - self._decode_step_ema_ms)
        ratio = self._backlog_credit_ratio if has_heavy_backlog else self._credit_ratio
        self._credit_s = min(self.max_credit_s, self._credit_s + dt * ratio)
        if has_waiting_prefill:
            self._decode_steps_since_prefill += 1
        else:
            self._decode_steps_since_prefill = 0

    def record_prefill_slice(
        self,
        wall_s: float,
        *,
        while_decode_active: bool,
        reset_steps: bool = True,
    ) -> None:
        """Debit actual TPU wall time spent in prefill (only while active decodes exist)."""
        dt = max(0.0, float(wall_s))
        self.total_prefill_wall_s += dt
        if reset_steps:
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
        if active_decode_count is not None:
            self._last_active_decode_count = max(0, int(active_decode_count))
        elif not has_active_decode:
            self._last_active_decode_count = 0
        if not has_active_decode:
            return True
        steps = self._decode_steps_since_prefill + max(0, int(extra_decode_steps))
        if has_heavy_backlog:
            max_without = self.backlog_max_decode_steps_without_prefill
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


def compute_cold_burst_heavy_prefill_cap(
    *,
    base_max_concurrent_heavy: int = DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS,
    active_decode_count: int,
    active_deep_cold_prefills: int = 0,
    has_medium_cold_candidate: bool = False,
    hbm_occupancy_ratio: float = 0.0,
    max_cold_burst_medium: int = DEFAULT_MAX_COLD_BURST_MEDIUM_PREFILLS,
) -> tuple[int, int]:
    """Compute `(effective_max_concurrent_heavy_prefills, deep_cold_cap)` for cold bursts.

    While active decodes are streaming (`active_decode_count > 0`), preserves
    `(base_max_concurrent_heavy, base_max_concurrent_heavy)`.
    When `active_decode_count == 0` (pure cold burst):
      - Scales medium cold concurrency (`<= 65,536` cold tokens) up to `max_cold_burst_medium` (`4`)
        when their combined pages fit in HBM (`plan_pending_admissions_v3` enforces working-set fit).
      - Bounds deep cold prompts (`> 65,536` cold tokens) to `1` (or `2` when HBM occupancy `< 50%`)
        so SRTF completes #1's TTFT quickly without ping-ponging.
    """
    base_cap = max(1, int(base_max_concurrent_heavy))
    if int(active_decode_count) > 0:
        return base_cap, base_cap
    deep_cap = min(max(base_cap, 2), 2) if float(hbm_occupancy_ratio) < 0.5 else 1
    if has_medium_cold_candidate and int(active_deep_cold_prefills) == 0:
        eff_cap = max(base_cap, int(max_cold_burst_medium))
    elif has_medium_cold_candidate:
        eff_cap = max(base_cap, deep_cap + 1)
    else:
        eff_cap = deep_cap
    return eff_cap, deep_cap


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
    max_concurrent_fast_cold_prefills: int = DEFAULT_MAX_CONCURRENT_FAST_COLD_PREFILLS,
    medium_tool_tokens_threshold: int = DEFAULT_MEDIUM_TOOL_TOKENS_THRESHOLD,
    medium_tool_aging_boost: float = DEFAULT_MEDIUM_TOOL_AGING_BOOST,
    medium_tool_max_wait_s: float = DEFAULT_MEDIUM_TOOL_MAX_WAIT_S,
    medium_tool_overflow_wait_s: float = DEFAULT_MEDIUM_TOOL_OVERFLOW_WAIT_S,
    deep_cold_tokens_threshold: int = DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD,
    active_deep_cold_prefills: int = 0,
    max_concurrent_deep_cold_prefills: int | None = None,
) -> tuple[list[int], int]:
    """Filter admitted indices into warm lane + aged heavy lane + widened medium-tool fast lane.

    Warm/cached turns (`cold_tokens <= warm_cold_tokens_threshold`) enter immediately in queue
    order. Heavy cold prefills (`cold_tokens > warm_cold_tokens_threshold`) are bounded to
    `max_concurrent_heavy_prefills` (default `2`) and selected by aged Shortest-Cold-First:
      - Waiters exceeding `max_wait_s` (or `medium_tool_max_wait_s` for `<= 32K` tool-result turns)
        get starvation-protection priority (longest-waiting first) so deep 200K–285K prompts never
        starve while `16K–32K` tool-result turns age rapidly ahead of fresh deep prompts.
      - Otherwise ranked by `cold_tokens / (1 + wait_s / eff_tau)` with accelerated aging for
        medium tool-result turns (`<= medium_tool_tokens_threshold`, default `32,768`).
      - When the heavy lane is full (`heavy_slots == 0`) with deep prompts:
        * Grants up to `max_concurrent_fast_cold_prefills` (default `2`) fast-cold overflow slots
          for `<= fast_cold_tokens_threshold` prompts (prioritizing `<= 32K` tool-result turns).
        * Grants `+1` aged overflow bypass for `<= medium_tool_tokens_threshold` tool-result turns
          that have waited `>= medium_tool_overflow_wait_s` so `16K–32K` turns never sit behind
          two `285K` cold prefills for hundreds of seconds.

    Returns `(kept_indices, deferred_heavy_count)`.
    """
    cap = max(1, int(max_concurrent_heavy_prefills))
    thresh = max(1, int(warm_cold_tokens_threshold))
    fast_thresh = max(thresh, int(fast_cold_tokens_threshold))
    medium_thresh = max(thresh, min(fast_thresh, int(medium_tool_tokens_threshold)))
    cur_heavy = max(0, int(active_heavy_prefills))
    heavy_slots = max(0, cap - cur_heavy)
    tau = max(1e-3, float(aging_tau_s))
    starve_s = max(0.0, float(max_wait_s))
    tool_boost = max(1.0, float(medium_tool_aging_boost))
    tool_starve_s = min(starve_s, max(0.0, float(medium_tool_max_wait_s))) if starve_s > 0.0 else 0.0
    overflow_wait_s = max(0.0, float(medium_tool_overflow_wait_s))
    fast_cap = max(1, int(max_concurrent_fast_cold_prefills))

    warm_positions: list[int] = []
    # (starved_tier, sort_score, cold_tokens, pos, idx, wait_s)
    heavy_candidates: list[tuple[int, float, int, int, int, float]] = []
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
            is_medium_tool = c_int <= medium_thresh
            eff_starve_s = tool_starve_s if is_medium_tool else starve_s
            eff_tau = (tau / tool_boost) if is_medium_tool else tau
            if eff_starve_s > 0.0 and wait_s >= eff_starve_s:
                tier = 0
                score = -wait_s
            else:
                tier = 1
                score = float(c_int) / (1.0 + wait_s / eff_tau)
            heavy_candidates.append((tier, score, c_int, pos, int(idx), wait_s))

    heavy_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    if max_concurrent_deep_cold_prefills is None:
        chosen_heavy = heavy_candidates[:heavy_slots]
    else:
        deep_thresh = max(thresh, int(deep_cold_tokens_threshold))
        deep_rem = max(0, max(1, int(max_concurrent_deep_cold_prefills)) - max(0, int(active_deep_cold_prefills)))
        chosen_heavy = []
        for cand_item in heavy_candidates:
            if len(chosen_heavy) >= heavy_slots:
                break
            if cand_item[2] > deep_thresh:
                if deep_rem <= 0:
                    continue
                deep_rem -= 1
            chosen_heavy.append(cand_item)

    # Fast-cold + aged medium-tool overflow lane when the heavy lane is occupied by deep prompts.
    if heavy_slots == 0 and heavy_candidates:
        fast_cands = [it for it in heavy_candidates if it[2] <= fast_thresh]
        if fast_cands:
            fast_cands.sort(
                key=lambda item: (item[0], 0 if item[2] <= medium_thresh else 1, item[1], item[2], item[3])
            )
            if active_fast_cold_prefills is not None:
                cur_fast = max(0, int(active_fast_cold_prefills))
                fast_slots = max(0, fast_cap - cur_fast)
                if fast_slots > 0:
                    chosen_heavy = fast_cands[:fast_slots]
                elif (
                    cur_fast <= fast_cap
                    and wait_seconds_by_candidate is not None
                    and overflow_wait_s > 0.0
                ):
                    aged_medium = [
                        it
                        for it in fast_cands
                        if it[2] <= medium_thresh and it[5] >= overflow_wait_s
                    ]
                    if aged_medium:
                        chosen_heavy = [aged_medium[0]]
            elif wait_seconds_by_candidate is not None and overflow_wait_s > 0.0:
                aged_medium = [
                    it
                    for it in fast_cands
                    if it[2] <= medium_thresh and it[5] >= overflow_wait_s
                ]
                if aged_medium:
                    chosen_heavy = [aged_medium[0]]

    deferred_heavy = max(0, len(heavy_candidates) - len(chosen_heavy))

    selected_positions: list[tuple[int, int]] = [
        (pos, int(candidate_indices[pos])) for pos in warm_positions
    ]
    for _tier, _score, _cold_n, pos, idx, _wait_s in chosen_heavy:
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
    prefix_positions: Sequence[int] | None = None,
    total_prompt_tokens: Sequence[int] | None = None,
    active_decode_count: int = 1,
    previous_token_budget: int | None = None,
    smooth_factor: float = DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR,
    itl_budget_ms: float | None = None,
    decode_step_ms: float | None = None,
    cost_model: QuadraticPrefillCostModel | None = None,
    warm_buckets: Sequence[int] = WARM_PREFILL_CHUNK_BUCKETS,
) -> PrefillPassSelection:
    """Select ONE bounded TPU prefill forward pass for the current interleave.

    Priority:
      1. Per-job anti-starvation floor FIRST across ALL `0..n-1`: if ANY waiting job in
         `self._prefilling` has been bypassed `>= max_hol_skips` times OR waited
         `>= max_job_chunk_wait_s` without a slice, immediately grant the most-starved job
         a slice so neither `index 0` nor `self._prefilling[1..k]` (including `513..2048`
         warm turns and fast-cold prompts) can ever starve behind arriving `<= 512` turns.
      2. If `>= 2` waiting jobs have `remaining <= coalesced_max_chunk` (bounded by context
         depth when `prefix_positions` is supplied under active decode), coalesce up to
         `coalesced_batch_size` (`4`) of them in ONE shared-weight pass.
      3. Otherwise select ONE single job via Shortest-Remaining-Tokens-First (SRTF), clamping
         its `token_budget` dynamically by prefix depth `L` and `active_decode_count` to an
         already-warmed hardware bucket in `(2048, 1024, 512, 256, 128, 64, 16)` when
         `has_active_decode=True`, or allowing full `idle_token_budget` (`2048`) when idle.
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
    dec_count = max(0, int(active_decode_count)) if has_active_decode else 0

    def _prefix_pos_for(idx: int, rem_val: int) -> int:
        if prefix_positions is not None and idx < len(prefix_positions):
            return max(0, int(prefix_positions[idx]))
        if total_prompt_tokens is not None and idx < len(total_prompt_tokens):
            return max(0, int(total_prompt_tokens[idx]) - max(0, int(rem_val)))
        return estimate_fallback_prefix_position(rem_val, active_decode_count=dec_count)

    def _dynamic_single_budget(idx: int, rem_val: int) -> int:
        if not has_active_decode:
            return align_chunk_to_warm_bucket(
                max(1, int(idle_token_budget)), warm_buckets=warm_buckets, mode="floor"
            )
        if has_heavy_backlog and rem_val > max_q:
            raw_budget = max(1, int(backlog_token_budget))
        elif rem_val > max_q and rem_val <= DEFAULT_WARM_COLD_TOKENS_THRESHOLD:
            # Complete a 513..4096 warm turn in 1-2 warm chunks (`<= 2048`) when depth permits.
            upper_warm = max(int(active_token_budget), int(backlog_token_budget))
            wanted = max(int(active_token_budget), min(rem_val, upper_warm))
            raw_budget = min(
                align_chunk_to_warm_bucket(upper_warm, warm_buckets=warm_buckets, mode="floor"),
                align_chunk_to_warm_bucket(wanted, warm_buckets=warm_buckets, mode="ceil"),
            )
        else:
            raw_budget = max(1, int(active_token_budget))

        pos = _prefix_pos_for(idx, rem_val)
        return compute_dynamic_prefill_chunk_budget(
            pos,
            has_active_decode=True,
            active_decode_count=dec_count,
            base_budget=raw_budget,
            previous_budget=previous_token_budget,
            smooth_factor=smooth_factor,
            itl_budget_ms=itl_budget_ms,
            decode_step_ms=decode_step_ms,
            cost_model=cost_model,
            warm_buckets=warm_buckets,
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
        budget = _dynamic_single_budget(best_idx, rem_best)
        return PrefillPassSelection(mode="single_srtf", indices=(best_idx,), token_budget=budget)

    warm_indices: list[int] = []
    for i, rem in enumerate(remaining_tokens):
        rem_i = int(rem)
        eff_max_q = max_q
        if has_active_decode and (prefix_positions is not None or total_prompt_tokens is not None):
            pos_i = _prefix_pos_for(i, rem_i)
            depth_cap_i = context_depth_chunk_cap(
                pos_i,
                active_decode_count=dec_count,
                has_active_decode=True,
                warm_buckets=warm_buckets,
            )
            eff_max_q = min(max_q, depth_cap_i)
        if rem_i <= eff_max_q:
            warm_indices.append(i)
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

    budget = _dynamic_single_budget(best_idx, best_rem)
    return PrefillPassSelection(mode="single_srtf", indices=(best_idx,), token_budget=budget)


__all__ = [
    "DEFAULT_BACKLOG_MAX_DECODE_STEPS_WITHOUT_PREFILL",
    "DEFAULT_BACKLOG_MIN_DECODE_STEPS_PER_PREFILL",
    "DEFAULT_BACKLOG_PREFILL_TIME_SHARE",
    "DEFAULT_FAST_COLD_TOKENS_THRESHOLD",
    "DEFAULT_HEAVY_AGING_TAU_S",
    "DEFAULT_HEAVY_MAX_WAIT_S",
    "DEFAULT_MAX_COLD_BURST_MEDIUM_PREFILLS",
    "DEFAULT_MAX_CONCURRENT_FAST_COLD_PREFILLS",
    "DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS",
    "DEFAULT_MAX_DECODE_STEPS_WITHOUT_PREFILL",
    "DEFAULT_MAX_HOL_SKIPS",
    "DEFAULT_MAX_JOB_CHUNK_WAIT_S",
    "DEFAULT_MAX_PREFILL_TIME_SHARE",
    "DEFAULT_MAX_TIME_CREDIT_S",
    "DEFAULT_MAX_TIME_DEBT_S",
    "DEFAULT_MEDIUM_COLD_BURST_TOKENS_THRESHOLD",
    "DEFAULT_MEDIUM_TOOL_AGING_BOOST",
    "DEFAULT_MEDIUM_TOOL_MAX_WAIT_S",
    "DEFAULT_MEDIUM_TOOL_OVERFLOW_WAIT_S",
    "DEFAULT_MEDIUM_TOOL_TOKENS_THRESHOLD",
    "DEFAULT_MIN_DECODE_STEPS_PER_PREFILL",
    "DEFAULT_WARM_COLD_TOKENS_THRESHOLD",
    "PrefillPassSelection",
    "PrefillStormGuard",
    "choose_prefill_pass_indices",
    "compute_cold_burst_heavy_prefill_cap",
    "filter_two_lane_admission_indices",
]
