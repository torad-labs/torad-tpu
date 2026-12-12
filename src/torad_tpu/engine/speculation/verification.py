"""FP8/INT8 ICI All-Reduce Wire & Confidence-Gated Adaptive Speculative Verification for TPU v5p-8 (v3).

Provides two orthogonal, zero-recompilation serving accelerations for Inkling 2 Small + Tuned DSpark
(`K = 7` drafts, `Q = 8` verify block) on 4-chip Cloud TPU `v5p-8`:

1. **FP8 E4M3 & INT8 Per-Row ICI All-Reduce Wire (`ici_lowbit_psum_v3`)**:
   - Replaces the 96 synchronous BF16 `lax.psum` collectives per decode/verify step (`169.87 MB/step`
     at `B = 24, Q = 8, D = 4608`) with per-row dynamic `jnp.float8_e4m3fn` or symmetric `int8`
     quantization, a single fused pytree `jax.lax.all_gather` of `(x_lowbit, row_scale_f32)`
     (`1 byte/elem + 4 B/row` = **1.9983x smaller ICI payload**, `85.01 MB/step`), and exact FP32
     cross-shard dequantize + sum back to `bfloat16`.
   - Zero-row, subnormal, and non-finite (`NaN`/`+-Inf`) rows are cleanly zeroed via `usable` scale
     gating (`fp8_wire.py` `row_scale` semantics) so poisoned rows never emit `NaN` or corrupt finite
     shards.
   - `"auto"` mode keeps native `jax.lax.psum` when total tokens `T < min_tokens_for_lowbit` (`32`),
     switching to `"fp8_e4m3"` at `T >= min_tokens_for_lowbit` where collectives become ICI-bandwidth
     bound. Unmapped or size-1 axes return `x_bf16` directly.

2. **Confidence-Gated Adaptive Speculative Verification (`compute_dspark_draft_confidences`,
   `build_in_graph_verify_mask`, `apply_trimmed_verify_rejection`, `StepCostTableV3`,
   `AdaptiveVerifyControllerV3`)**:
   - Pure NumPy + JAX port of `vllm_torchtpu/spec_decode/adaptive_verification.py` (zero `torch`
     dependency!).
   - Device-side `compute_dspark_draft_confidences` extracts calibrated step confidences `(B, 7)`
     purely from `draft_logits` (never looking at the sampled token `d_j`, preserving unbiased
     acceptance conditionals).
   - `build_in_graph_verify_mask` constructs static-shape, prefix-monotonic `valid_verify_tok: (B, 8)`
     masks on-device (`valid_verify_tok[:, 0] == valid_batch`, `valid_verify_tok[:, j+1]` gated by
     cumulative survival `>= min_survival` and `j < max_drafts`), skipping MoE expert activations for
     trimmed tail slots with zero XLA recompilations.
   - `apply_trimmed_verify_rejection` forces `matches[:, j] = False` whenever `~valid_verify_tok[:, j+1]`
     so `n_accepts` stops cleanly at or before the first trimmed slot, and `is_residual_rejection_v3`
     distinguishes verified rejections (Leviathan residual `max(0, p_k - q_k)`) from trimmed stops
     (direct sample from `p_k`), guaranteeing **100% mathematical losslessness** under both greedy and
     Gumbel stochastic verification.
   - Host-side `StepCostTableV3` and `AdaptiveVerifyControllerV3` track `(B_bucket, active_tokens) ->
     step_ms` with signed EMA overhead calibration (ignoring `> 4x` compile/host stalls) and choose
     optimal `draft_budget` / `min_survival` / `max_drafts` maximizing `expected_emitted_tokens /
     predicted_step_ms`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import functools
import time

import jax
import jax.numpy as jnp
import numpy as np

from torad_tpu.models.inkling2_small.config import (
    EXPERTS_PER_CHIP,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    V5P_HBM_GB_S_PER_CHIP,
    V5P_NUM_CHIPS,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
from torad_tpu.kernels.collectives.wire import (
    FP8_E4M3_DTYPE as FP8_E4M3_DTYPE,
    FP8_E4M3_MAX as FP8_E4M3_MAX,
    INT8_WIRE_MAX as INT8_WIRE_MAX,
    VALID_ICI_WIRE_MODES as VALID_ICI_WIRE_MODES,
    _resolve_axis_size as _resolve_axis_size,
    _safe_row_scale as _safe_row_scale,
    dequant_sum_fp8_e4m3_v3 as dequant_sum_fp8_e4m3_v3,
    dequant_sum_int8_v3 as dequant_sum_int8_v3,
    ici_lowbit_psum_v3 as ici_lowbit_psum_v3,
    make_ici_lowbit_psum_fn as make_ici_lowbit_psum_fn,
    rowquant_fp8_e4m3_v3 as rowquant_fp8_e4m3_v3,
    rowquant_int8_v3 as rowquant_int8_v3,
)

from torad_tpu.models.inkling2_small.verification import (
    DSPARK_NUM_DRAFTS as DSPARK_NUM_DRAFTS,
    DSPARK_VERIFY_BLOCK as DSPARK_VERIFY_BLOCK,
    LOG2E as LOG2E,
    NEG_INF as NEG_INF,
    apply_trimmed_verify_rejection as apply_trimmed_verify_rejection,
    build_in_graph_verify_mask as build_in_graph_verify_mask,
    compute_draft_survival as compute_draft_survival,
    compute_dspark_draft_confidences as compute_dspark_draft_confidences,
    is_residual_rejection_v3 as is_residual_rejection_v3,
    verify_greedy_trimmed_v3 as verify_greedy_trimmed_v3,
    verify_gumbel_trimmed_v3 as verify_gumbel_trimmed_v3,
)
DEFAULT_BATCH_BUCKETS_V3: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32)

OVERHEAD_EMA_ALPHA: float = 0.05
STALL_FACTOR: float = 4.0


# ---------------------------------------------------------------------------
# 1. FP8 E4M3 & INT8 Per-Row ICI All-Reduce Wire for v3
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ICIWireSavingsV3:
    """Step-level ICI wire payload comparison for Inkling 2 Small v3 (`96` collectives/step)."""

    num_tokens: int
    hidden_size: int
    num_collectives_per_step: int
    bf16_bytes_per_op: int
    lowbit_bytes_per_op: int
    bf16_mb_per_step: float
    lowbit_mb_per_step: float
    compression_ratio: float


def estimate_ici_wire_savings_v3(
    num_tokens: int,
    *,
    hidden_size: int = HIDDEN_SIZE,
    num_collectives_per_step: int = NUM_LAYERS * 2,
) -> ICIWireSavingsV3:
    """Compute exact BF16 vs 8-bit (`fp8_e4m3` / `int8` + `f32` row scale) ICI payload per step."""
    if num_tokens <= 0 or hidden_size <= 0 or num_collectives_per_step <= 0:
        raise ValueError("num_tokens, hidden_size, and num_collectives_per_step must be positive")
    bf16_op = num_tokens * hidden_size * 2
    lowbit_op = num_tokens * hidden_size * 1 + num_tokens * 4
    bf16_mb = (num_collectives_per_step * bf16_op) / 1e6
    lowbit_mb = (num_collectives_per_step * lowbit_op) / 1e6
    return ICIWireSavingsV3(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        num_collectives_per_step=num_collectives_per_step,
        bf16_bytes_per_op=bf16_op,
        lowbit_bytes_per_op=lowbit_op,
        bf16_mb_per_step=bf16_mb,
        lowbit_mb_per_step=lowbit_mb,
        compression_ratio=bf16_op / float(lowbit_op),
    )


# ---------------------------------------------------------------------------
# 2. Device-Side Zero-Recompilation Confidence & Lossless Verify Masking
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 3. Host-Side StepCostTableV3 & AdaptiveVerifyControllerV3 (Pure NumPy, zero torch!)
# ---------------------------------------------------------------------------
@dataclass
class StepCostTableV3:
    """Profiled or analytical `(B_bucket, active_tokens) -> step_ms` cost model for v3.

    Ports `StepCostTable` from `vllm_torchtpu/spec_decode/adaptive_verification.py` to pure NumPy
    for Inkling 2 Small + Tuned DSpark (`K = 7` drafts, `Q = 8` verify block). Within each `B_bucket`,
    `verify_ms` interpolates linearly in `active_tokens` (and within MoE tile buckets when
    `token_buckets` is specified); between `B_bucket` entries it interpolates linearly in batch size.
    """

    batch_grid: np.ndarray
    verify_tokens: tuple[np.ndarray, ...]
    verify_ms: list[np.ndarray]
    draft_buckets: np.ndarray
    draft_ms: np.ndarray
    token_buckets: np.ndarray | None = None

    @classmethod
    def from_samples(
        cls,
        verify_samples: Sequence[tuple[int, int, float]],
        *,
        draft_samples: Sequence[tuple[int, float]] | None = None,
        token_buckets: Sequence[int] | None = None,
    ) -> StepCostTableV3:
        """Construct from `(b_bucket, active_tokens, verify_ms)` and optional `(b_bucket, draft_ms)`.

        When `draft_samples` is omitted (`None`), `draft_ms` defaults to `0.0` so `verify_samples`
        directly represents end-to-end `step_ms(b_bucket, active_tokens)`.
        """
        if not verify_samples:
            raise ValueError("verify_samples must be non-empty")

        def _curve(pts: Iterable[tuple[int, float]]) -> tuple[np.ndarray, np.ndarray]:
            dedup: dict[int, float] = {}
            for tok, ms in pts:
                dedup[int(tok)] = float(ms)
            ordered = sorted(dedup.items())
            arr = np.asarray(ordered, dtype=np.float64)
            return arr[:, 0].astype(np.int64), arr[:, 1].copy()

        grid = sorted({int(b) for b, _, _ in verify_samples})
        curves = [_curve((t, ms) for b, t, ms in verify_samples if int(b) == g) for g in grid]

        if draft_samples:
            d_buckets, d_ms = _curve(draft_samples)
            # Larger draft batch never costs less; flatten measurement noise as in adaptive_verification.py
            d_ms = np.maximum.accumulate(d_ms)
        else:
            d_buckets = np.asarray(grid, dtype=np.int64)
            d_ms = np.zeros(len(grid), dtype=np.float64)

        tb = (
            np.asarray(sorted({int(x) for x in token_buckets}), dtype=np.int64)
            if token_buckets is not None
            else None
        )
        return cls(
            batch_grid=np.asarray(grid, dtype=np.int64),
            verify_tokens=tuple(t for t, _ in curves),
            verify_ms=[ms for _, ms in curves],
            draft_buckets=d_buckets,
            draft_ms=d_ms,
            token_buckets=tb,
        )

    @classmethod
    def default_v5p(
        cls,
        *,
        batch_buckets: Sequence[int] = DEFAULT_BATCH_BUCKETS_V3,
        kv_len: int = 4096,
        gate_up_bpw: float = 4.5,
        down_bpw: float = 4.5,
    ) -> StepCostTableV3:
        """Build a 4-chip TPU `v5p-8` roofline cost table for Inkling 2 Small + Tuned DSpark.

        Models per-chip HBM3 reads (`2765 GB/s/chip`) across 48 layers:
          - Fixed dense W8A8 + KV attention + ICI overhead per `B_bucket`.
          - Coupon-collector expected active MoE experts per chip
            `96 * (1 - (1 - 8/384)^active_tokens)` across 48 layers, capturing why trimming low-
            survival draft tails at `B >= 8` sharply reduces unique MoE expert HBM3 traffic!
          - 5-layer Tuned DSpark + 7-step Markov draft time per `B_bucket`.
        """
        expert_bytes = (
            (2 * HIDDEN_SIZE * INTERMEDIATE_SIZE * gate_up_bpw + INTERMEDIATE_SIZE * HIDDEN_SIZE * down_bpw)
            / 8.0
        )
        hbm_bytes_per_ms = V5P_HBM_GB_S_PER_CHIP * 1e6  # bytes/ms per chip
        dense_layer_bytes_per_chip = (
            (HIDDEN_SIZE * 3776 + 1536 * HIDDEN_SIZE) / V5P_NUM_CHIPS
        )  # W8A8 1 B/param
        dense_fixed_ms = (NUM_LAYERS * dense_layer_bytes_per_chip) / (0.72 * hbm_bytes_per_ms) + 0.85

        p_miss_single = 1.0 - (NUM_EXPERTS_PER_TOK / float(N_ROUTED_EXPERTS))
        verify_samples: list[tuple[int, int, float]] = []
        draft_samples: list[tuple[int, float]] = []

        for b in sorted({int(x) for x in batch_buckets}):
            kv_bytes_per_chip = float(b) * kv_len * 2 * 128 * 2 * (40 * 0.25 + 8 * 1.0)
            attn_ms = kv_bytes_per_chip / (0.65 * hbm_bytes_per_ms)
            for act_tok in range(1, b * DSPARK_VERIFY_BLOCK + 1):
                if act_tok == 1 or act_tok == b or act_tok % 4 == 0 or act_tok == b * DSPARK_VERIFY_BLOCK:
                    uniq_experts = EXPERTS_PER_CHIP * (1.0 - (p_miss_single ** act_tok))
                    moe_bytes = NUM_LAYERS * uniq_experts * expert_bytes
                    moe_ms = moe_bytes / (0.70 * hbm_bytes_per_ms)
                    mxu_ici_ms = 0.012 * act_tok
                    verify_samples.append((b, act_tok, dense_fixed_ms + attn_ms + moe_ms + mxu_ici_ms))
            draft_samples.append((b, 0.55 + 0.035 * b))

        return cls.from_samples(verify_samples, draft_samples=draft_samples)

    @property
    def max_tokens(self) -> int:
        return int(max(int(t[-1]) for t in self.verify_tokens))

    def draft_cost(self, b_bucket: int) -> float:
        """Draft-7 forward cost (ms) for `b_bucket`."""
        idx = int(np.searchsorted(self.draft_buckets, b_bucket))
        return float(self.draft_ms[min(idx, len(self.draft_ms) - 1)])

    def verify_cost(self, b_bucket: int, active_tokens: np.ndarray | int) -> np.ndarray:
        """Target verify-8 forward cost (ms) for `(b_bucket, active_tokens)`."""
        orig_shape = np.shape(active_tokens)
        toks = np.atleast_1d(np.asarray(active_tokens, dtype=np.float64))
        grid = self.batch_grid
        hi = int(np.searchsorted(grid, b_bucket))
        if hi == 0 or hi == len(grid) or grid[hi] == b_bucket:
            cost = self._curve(min(hi, len(grid) - 1), toks)[0]
            return cost.reshape(orig_shape)
        lo = hi - 1
        w = float(b_bucket - grid[lo]) / float(grid[hi] - grid[lo])
        cost_lo, valid_lo = self._curve(lo, toks)
        cost_hi, valid_hi = self._curve(hi, toks)
        cost = np.where(
            valid_lo & valid_hi,
            (1.0 - w) * cost_lo + w * cost_hi,
            np.where(valid_hi, cost_hi, cost_lo),
        )
        return cost.reshape(orig_shape)

    def step_cost(self, b_bucket: int, active_tokens: np.ndarray | int) -> np.ndarray:
        """Total table step cost `draft_cost(b_bucket) + verify_cost(b_bucket, active_tokens)`."""
        return self.draft_cost(b_bucket) + self.verify_cost(b_bucket, active_tokens)

    def observe_sample(
        self,
        b_bucket: int,
        active_tokens: int,
        measured_step_ms: float,
        *,
        ema: float = 0.2,
    ) -> None:
        """Update nearest `(b_bucket, active_tokens)` knot online with EMA smoothing."""
        if not np.isfinite(measured_step_ms) or measured_step_ms <= 0.0:
            return
        idx_b = int(np.argmin(np.abs(self.batch_grid - int(b_bucket))))
        net_verify_ms = max(0.05, float(measured_step_ms) - self.draft_cost(int(self.batch_grid[idx_b])))
        toks = self.verify_tokens[idx_b]
        idx_t = int(np.argmin(np.abs(toks - int(active_tokens))))
        if int(toks[idx_t]) == int(active_tokens):
            old = float(self.verify_ms[idx_b][idx_t])
            self.verify_ms[idx_b][idx_t] = old + float(ema) * (net_verify_ms - old)

    def _curve(self, i: int, num_tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tokens, ms = self.verify_tokens[i], self.verify_ms[i]
        cost = np.interp(num_tokens, tokens, ms)
        if self.token_buckets is not None and self.token_buckets.size > 0:
            point_bucket = np.searchsorted(self.token_buckets, tokens)
            query_bucket = np.searchsorted(self.token_buckets, num_tokens)
            for b in np.unique(query_bucket):
                in_bucket = point_bucket == b
                if in_bucket.any():
                    q = query_bucket == b
                    cost[q] = np.interp(num_tokens[q], tokens[in_bucket], ms[in_bucket])
        valid = (num_tokens >= tokens[0]) & (num_tokens <= tokens[-1])
        return cost, valid


def survival_probabilities_np(
    confidences: np.ndarray,
    valid_batch: np.ndarray | None = None,
    num_drafts: np.ndarray | int = DSPARK_NUM_DRAFTS,
) -> np.ndarray:
    """Compute `(B, K)` running product of draft confidences, `-inf` for invalid/unscheduled slots."""
    conf = np.asarray(confidences, dtype=np.float64)
    if conf.ndim != 2:
        raise ValueError(f"Expected 2D (B, K) confidences, got shape {conf.shape}")
    bsz, k_max = conf.shape
    clean = np.where(np.isfinite(conf), np.clip(conf, 0.0, 1.0), 0.0)
    survival = np.cumprod(clean, axis=1)

    nd = np.broadcast_to(np.asarray(num_drafts, dtype=np.int64), (bsz,))
    steps = np.arange(k_max, dtype=np.int64)[None, :]
    sched_ok = steps < nd[:, None]
    if valid_batch is not None:
        vb = np.asarray(valid_batch, dtype=bool)
        if vb.shape != (bsz,):
            raise ValueError(f"Expected valid_batch shape ({bsz},), got {vb.shape}")
        sched_ok = sched_ok & vb[:, None]
    return np.where(sched_ok, survival, -np.inf)


def predicted_step_ms_v3(
    table_ms: np.ndarray | float,
    overhead_ms: float,
    *,
    stall_factor: float = STALL_FACTOR,
) -> np.ndarray:
    """Table step cost plus signed calibrated overhead, bounded below by `table_ms / stall_factor`."""
    arr = np.asarray(table_ms, dtype=np.float64)
    return np.maximum(arr + float(overhead_ms), arr / float(stall_factor))


def allocate_draft_budget_v3(survival: np.ndarray, budget: int) -> np.ndarray:
    """Allocate `budget` globally highest-survival draft slots into prefix lengths `(B,) int32`."""
    bsz = survival.shape[0]
    if budget <= 0:
        return np.zeros(bsz, dtype=np.int32)
    finite_count = int(np.isfinite(survival).sum())
    eff_budget = min(int(budget), finite_count)
    if eff_budget <= 0:
        return np.zeros(bsz, dtype=np.int32)
    flat = survival.ravel()
    if eff_budget >= flat.size:
        return np.isfinite(survival).sum(axis=1).astype(np.int32)
    winners = np.argpartition(-flat, eff_budget - 1)[:eff_budget]
    admitted = np.zeros(flat.shape, dtype=bool)
    admitted[winners] = True
    return admitted.reshape(survival.shape).sum(axis=1).astype(np.int32)


def budget_to_min_survival_v3(survival: np.ndarray, budget: int) -> float:
    """Map global integer `budget` to a scalar `min_survival` cutoff separating kept vs trimmed tails."""
    scores = np.sort(survival[np.isfinite(survival)])[::-1]
    if scores.size == 0:
        return 0.0
    if budget <= 0:
        return float(scores[0] + 1e-6)
    if budget >= scores.size:
        return 0.0
    hi_keep = float(scores[budget - 1])
    lo_trim = float(scores[budget])
    if hi_keep > lo_trim:
        return 0.5 * (hi_keep + lo_trim)
    return hi_keep


def choose_draft_budget_v3(
    survival: np.ndarray,
    *,
    b_bucket: int,
    num_active_reqs: int,
    costs: StepCostTableV3,
    overhead_ms: float = 0.0,
    num_non_draft_tokens: int | None = None,
) -> tuple[int, float, np.ndarray]:
    """Select global `draft_budget` maximizing `expected_emitted_tokens / predicted_step_ms`.

    Returns:
        `(best_budget, min_survival, tokens_per_ms_curve)` where `tokens_per_ms_curve[k]` is the
        predicted throughput (`tokens/ms`) at global draft budget `k in 0..num_finite_drafts`.
    """
    scores = np.sort(survival[np.isfinite(survival)])[::-1]
    budgets = np.arange(scores.size + 1, dtype=np.int64)
    base_tokens = int(num_active_reqs if num_non_draft_tokens is None else num_non_draft_tokens)
    expected_tokens = float(num_active_reqs) + np.concatenate(([0.0], np.cumsum(scores)))
    raw_ms = costs.step_cost(b_bucket, base_tokens + budgets)
    pred_ms = predicted_step_ms_v3(raw_ms, overhead_ms)
    toks_per_ms = expected_tokens / np.maximum(pred_ms, 1e-9)
    best_budget = int(np.argmax(toks_per_ms))
    min_surv = budget_to_min_survival_v3(survival, best_budget)
    return best_budget, min_surv, toks_per_ms


@dataclass(frozen=True)
class AdaptiveVerifyPlanV3:
    """Host-decided adaptive verification plan for one `v3` decode/verify step."""

    b_bucket: int
    num_active_reqs: int
    total_scheduled_drafts: int
    draft_budget: int
    min_survival: float
    max_drafts: np.ndarray            # (B,) int32
    valid_verify_tok: np.ndarray      # (B, 8) bool
    active_tokens: int
    expected_emitted_tokens: float
    full_expected_emitted_tokens: float
    predicted_step_ms: float
    full_predicted_step_ms: float
    expected_tokens_per_ms: float
    full_expected_tokens_per_ms: float

    @property
    def num_trimmed_drafts(self) -> int:
        return int(self.total_scheduled_drafts - self.draft_budget)


class AdaptiveVerifyControllerV3:
    """Host-side adaptive verification controller for Inkling 2 Small + Tuned DSpark (v3).

    Supports both:
      1. Direct batch planning (`select_verify_plan(confidences, valid_batch, b_bucket=...)`)
      2. Stateful per-request confidence tracking + EMA step-overhead calibration
         (`record_confidences`, `plan_for_requests`, `observe_step_time`), ignoring compile or host
         stalls outside `[predicted_ms / 4, 4 * predicted_ms]` just like `adaptive_verification.py`.
    """

    def __init__(
        self,
        cost_table: StepCostTableV3 | None = None,
        *,
        num_speculative_tokens: int = DSPARK_NUM_DRAFTS,
        batch_buckets: Sequence[int] = DEFAULT_BATCH_BUCKETS_V3,
        async_lag: int = 0,
        calibrate_overhead: bool = True,
        overhead_ema: float = OVERHEAD_EMA_ALPHA,
        stall_factor: float = STALL_FACTOR,
        update_table_online: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if num_speculative_tokens <= 0:
            raise ValueError(f"num_speculative_tokens must be >= 1, got {num_speculative_tokens}")
        if async_lag < 0:
            raise ValueError(f"async_lag must be >= 0, got {async_lag}")
        self.cost_table: StepCostTableV3 = (
            cost_table if cost_table is not None else StepCostTableV3.default_v5p(batch_buckets=batch_buckets)
        )
        self.num_speculative_tokens: int = int(num_speculative_tokens)
        self.batch_buckets: tuple[int, ...] = tuple(sorted({int(b) for b in batch_buckets}))
        self.async_lag: int = int(async_lag)
        self.calibrate_overhead: bool = bool(calibrate_overhead)
        self.overhead_ema: float = float(overhead_ema)
        self.stall_factor: float = float(stall_factor)
        self.update_table_online: bool = bool(update_table_online)
        self._clock: Callable[[], float] = clock

        self.overhead_ms: float = 0.0
        self.forced_budget: int | None = None
        self._default_conf: np.ndarray = np.ones(self.num_speculative_tokens, dtype=np.float32)
        self._confidences: dict[str, np.ndarray] = {}
        self._pending: deque[tuple[list[str], np.ndarray]] = deque()
        self._last_step: tuple[float, int, int] | None = None

        self.num_decisions: int = 0
        self.num_scheduled_drafts: int = 0
        self.num_verified_drafts: int = 0
        self.num_trimmed_steps: int = 0

    @property
    def verified_fraction(self) -> float:
        if self.num_scheduled_drafts <= 0:
            return 1.0
        return float(self.num_verified_drafts) / float(self.num_scheduled_drafts)

    def resolve_b_bucket(self, batch_size: int) -> int:
        for b in self.batch_buckets:
            if b >= batch_size:
                return b
        return ((batch_size + 7) // 8) * 8

    def reset(self) -> None:
        self._pending.clear()
        self._confidences.clear()
        self._last_step = None
        self.overhead_ms = 0.0

    def record_confidences(
        self,
        req_ids: Sequence[str],
        confidences: np.ndarray | jax.Array,
    ) -> None:
        """Record `(N, K)` draft confidences for `req_ids` (honoring `async_lag` queue depth)."""
        arr = np.asarray(confidences, dtype=np.float32)
        if arr.shape != (len(req_ids), self.num_speculative_tokens):
            raise ValueError(
                f"Expected confidences shape ({len(req_ids)}, {self.num_speculative_tokens}), got {arr.shape}"
            )
        self._pending.append((list(req_ids), arr.copy()))
        self._drain(keep=self.async_lag)

    def _drain(self, keep: int) -> None:
        while len(self._pending) > keep:
            rids, arr = self._pending.popleft()
            for r, row in zip(rids, arr):
                self._confidences[r] = row

    def observe_step_time(
        self,
        elapsed_ms: float,
        *,
        b_bucket: int,
        active_tokens: int,
    ) -> bool:
        """Calibrate `overhead_ms` from a measured step duration; returns `False` if rejected as stall."""
        if not np.isfinite(elapsed_ms) or elapsed_ms <= 0.0:
            return False
        expected_ms = float(self.cost_table.step_cost(b_bucket, active_tokens))
        predicted_ms = float(
            predicted_step_ms_v3(expected_ms, self.overhead_ms, stall_factor=self.stall_factor)
        )
        if not (predicted_ms / self.stall_factor <= elapsed_ms <= self.stall_factor * predicted_ms):
            return False
        if self.calibrate_overhead:
            sample = float(elapsed_ms) - expected_ms
            self.overhead_ms += self.overhead_ema * (sample - self.overhead_ms)
        if self.update_table_online:
            self.cost_table.observe_sample(b_bucket, active_tokens, elapsed_ms)
        return True

    def select_verify_plan(
        self,
        confidences: np.ndarray | jax.Array,
        valid_batch: np.ndarray | jax.Array | None = None,
        *,
        b_bucket: int | None = None,
        num_drafts: np.ndarray | int | None = None,
        now: float | None = None,
    ) -> AdaptiveVerifyPlanV3:
        """Choose optimal `(draft_budget, min_survival, max_drafts, valid_verify_tok)` for a step."""
        conf_np = np.asarray(confidences, dtype=np.float64)
        if conf_np.ndim != 2:
            raise ValueError(f"Expected 2D (B, K) confidences, got shape {conf_np.shape}")
        bsz, k_len = conf_np.shape
        vb_np = (
            np.ones(bsz, dtype=bool)
            if valid_batch is None
            else np.asarray(valid_batch, dtype=bool)
        )
        if vb_np.shape != (bsz,):
            raise ValueError(f"Expected valid_batch shape ({bsz},), got {vb_np.shape}")

        resolved_bucket = int(self.resolve_b_bucket(bsz) if b_bucket is None else b_bucket)
        nd = k_len if num_drafts is None else num_drafts
        survival = survival_probabilities_np(conf_np, valid_batch=vb_np, num_drafts=nd)

        num_active_reqs = int(vb_np.sum())
        finite_scores = np.sort(survival[np.isfinite(survival)])[::-1]
        total_drafts = int(finite_scores.size)

        ts = self._clock() if now is None else float(now)
        last_step, self._last_step = self._last_step, None
        if self.forced_budget is None and last_step is not None and num_active_reqs > 0:
            prev_ts, prev_bucket, prev_toks = last_step
            self.observe_step_time(
                (ts - prev_ts) * 1e3,
                b_bucket=prev_bucket,
                active_tokens=prev_toks,
            )

        if num_active_reqs == 0:
            z_md = np.zeros(bsz, dtype=np.int32)
            z_vvt = np.zeros((bsz, k_len + 1), dtype=bool)
            base_ms = float(
                predicted_step_ms_v3(
                    self.cost_table.step_cost(resolved_bucket, 1),
                    self.overhead_ms,
                    stall_factor=self.stall_factor,
                )
            )
            return AdaptiveVerifyPlanV3(
                b_bucket=resolved_bucket,
                num_active_reqs=0,
                total_scheduled_drafts=0,
                draft_budget=0,
                min_survival=0.0,
                max_drafts=z_md,
                valid_verify_tok=z_vvt,
                active_tokens=0,
                expected_emitted_tokens=0.0,
                full_expected_emitted_tokens=0.0,
                predicted_step_ms=base_ms,
                full_predicted_step_ms=base_ms,
                expected_tokens_per_ms=0.0,
                full_expected_tokens_per_ms=0.0,
            )

        if self.forced_budget is not None:
            budget = min(max(int(self.forced_budget), 0), total_drafts)
            min_surv = budget_to_min_survival_v3(survival, budget)
        else:
            budget, min_surv, _ = choose_draft_budget_v3(
                survival,
                b_bucket=resolved_bucket,
                num_active_reqs=num_active_reqs,
                costs=self.cost_table,
                overhead_ms=self.overhead_ms,
            )
            self._last_step = (ts, resolved_bucket, num_active_reqs + budget)

        max_drafts = allocate_draft_budget_v3(survival, budget)
        j_grid = np.arange(k_len, dtype=np.int32)[None, :]
        draft_mask = vb_np[:, None] & (j_grid < max_drafts[:, None])
        valid_verify_tok = np.concatenate([vb_np[:, None], draft_mask], axis=1)

        exp_emitted = float(num_active_reqs) + float(finite_scores[:budget].sum())
        full_emitted = float(num_active_reqs) + float(finite_scores.sum())
        pred_ms = float(
            predicted_step_ms_v3(
                self.cost_table.step_cost(resolved_bucket, num_active_reqs + budget),
                self.overhead_ms,
                stall_factor=self.stall_factor,
            )
        )
        full_ms = float(
            predicted_step_ms_v3(
                self.cost_table.step_cost(resolved_bucket, num_active_reqs + total_drafts),
                self.overhead_ms,
                stall_factor=self.stall_factor,
            )
        )

        if self.forced_budget is None:
            self.num_decisions += 1
            self.num_scheduled_drafts += total_drafts
            self.num_verified_drafts += budget
            self.num_trimmed_steps += int(budget < total_drafts)

        return AdaptiveVerifyPlanV3(
            b_bucket=resolved_bucket,
            num_active_reqs=num_active_reqs,
            total_scheduled_drafts=total_drafts,
            draft_budget=budget,
            min_survival=min_surv,
            max_drafts=max_drafts,
            valid_verify_tok=valid_verify_tok,
            active_tokens=num_active_reqs + budget,
            expected_emitted_tokens=exp_emitted,
            full_expected_emitted_tokens=full_emitted,
            predicted_step_ms=pred_ms,
            full_predicted_step_ms=full_ms,
            expected_tokens_per_ms=exp_emitted / max(pred_ms, 1e-9),
            full_expected_tokens_per_ms=full_emitted / max(full_ms, 1e-9),
        )

    def plan_for_requests(
        self,
        req_ids: Sequence[str],
        *,
        b_bucket: int | None = None,
        now: float | None = None,
    ) -> AdaptiveVerifyPlanV3:
        """Plan a padded `b_bucket` step from cached per-request confidences (unseen -> `1.0`)."""
        self._drain(keep=self.async_lag)
        active_set = set(req_ids)
        self._confidences = {r: c for r, c in self._confidences.items() if r in active_set}

        n_act = len(req_ids)
        resolved_bucket = int(self.resolve_b_bucket(max(n_act, 1)) if b_bucket is None else b_bucket)
        if resolved_bucket < n_act:
            raise ValueError(f"b_bucket={resolved_bucket} < len(req_ids)={n_act}")

        conf_padded = np.zeros((resolved_bucket, self.num_speculative_tokens), dtype=np.float32)
        valid_batch = np.zeros(resolved_bucket, dtype=bool)
        for i, rid in enumerate(req_ids):
            conf_padded[i] = self._confidences.get(rid, self._default_conf)
            valid_batch[i] = True

        return self.select_verify_plan(
            conf_padded,
            valid_batch,
            b_bucket=resolved_bucket,
            now=now,
        )

    def expand_plan(
        self,
        plan: AdaptiveVerifyPlanV3,
        confidences: np.ndarray | jax.Array,
        extra_tokens: int,
    ) -> AdaptiveVerifyPlanV3:
        """Re-admit up to `extra_tokens` best trimmed drafts (e.g. into MoE 16-row tile padding)."""
        if extra_tokens <= 0 or plan.draft_budget >= plan.total_scheduled_drafts:
            return plan
        conf_np = np.asarray(confidences, dtype=np.float64)
        vb_np = plan.valid_verify_tok[:, 0]
        survival = survival_probabilities_np(conf_np, valid_batch=vb_np, num_drafts=conf_np.shape[1])
        finite_scores = np.sort(survival[np.isfinite(survival)])[::-1]
        new_budget = min(plan.draft_budget + int(extra_tokens), plan.total_scheduled_drafts)
        if new_budget == plan.draft_budget:
            return plan

        max_drafts = allocate_draft_budget_v3(survival, new_budget)
        min_surv = budget_to_min_survival_v3(survival, new_budget)
        j_grid = np.arange(conf_np.shape[1], dtype=np.int32)[None, :]
        valid_verify_tok = np.concatenate(
            [vb_np[:, None], vb_np[:, None] & (j_grid < max_drafts[:, None])],
            axis=1,
        )
        exp_emitted = float(plan.num_active_reqs) + float(finite_scores[:new_budget].sum())
        pred_ms = float(
            predicted_step_ms_v3(
                self.cost_table.step_cost(plan.b_bucket, plan.num_active_reqs + new_budget),
                self.overhead_ms,
                stall_factor=self.stall_factor,
            )
        )
        if self._last_step is not None:
            started, b_bkt, _ = self._last_step
            self._last_step = (started, b_bkt, plan.num_active_reqs + new_budget)
        if self.forced_budget is None:
            self.num_verified_drafts += new_budget - plan.draft_budget
            if new_budget == plan.total_scheduled_drafts and plan.draft_budget < plan.total_scheduled_drafts:
                self.num_trimmed_steps = max(0, self.num_trimmed_steps - 1)

        return AdaptiveVerifyPlanV3(
            b_bucket=plan.b_bucket,
            num_active_reqs=plan.num_active_reqs,
            total_scheduled_drafts=plan.total_scheduled_drafts,
            draft_budget=new_budget,
            min_survival=min_surv,
            max_drafts=max_drafts,
            valid_verify_tok=valid_verify_tok,
            active_tokens=plan.num_active_reqs + new_budget,
            expected_emitted_tokens=exp_emitted,
            full_expected_emitted_tokens=plan.full_expected_emitted_tokens,
            predicted_step_ms=pred_ms,
            full_predicted_step_ms=plan.full_predicted_step_ms,
            expected_tokens_per_ms=exp_emitted / max(pred_ms, 1e-9),
            full_expected_tokens_per_ms=plan.full_expected_tokens_per_ms,
        )


__all__ = [
    "AdaptiveVerifyControllerV3",
    "AdaptiveVerifyPlanV3",
    "DEFAULT_BATCH_BUCKETS_V3",
    "DSPARK_NUM_DRAFTS",
    "DSPARK_VERIFY_BLOCK",
    "FP8_E4M3_DTYPE",
    "FP8_E4M3_MAX",
    "ICIWireSavingsV3",
    "INT8_WIRE_MAX",
    "OVERHEAD_EMA_ALPHA",
    "STALL_FACTOR",
    "StepCostTableV3",
    "VALID_ICI_WIRE_MODES",
    "allocate_draft_budget_v3",
    "apply_trimmed_verify_rejection",
    "budget_to_min_survival_v3",
    "build_in_graph_verify_mask",
    "choose_draft_budget_v3",
    "compute_draft_survival",
    "compute_dspark_draft_confidences",
    "dequant_sum_fp8_e4m3_v3",
    "dequant_sum_int8_v3",
    "estimate_ici_wire_savings_v3",
    "ici_lowbit_psum_v3",
    "is_residual_rejection_v3",
    "make_ici_lowbit_psum_fn",
    "predicted_step_ms_v3",
    "rowquant_fp8_e4m3_v3",
    "rowquant_int8_v3",
    "survival_probabilities_np",
    "verify_greedy_trimmed_v3",
    "verify_gumbel_trimmed_v3",
]
