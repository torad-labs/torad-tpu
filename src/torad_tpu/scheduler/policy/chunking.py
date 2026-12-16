# cython: annotation_typing=False
"""Plan prefill work using committed prefix progress, quadratic depth scaling, and decode latency headroom."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import chain
from math import inf, isfinite, sqrt
from threading import Lock
from typing import Any, Literal, Sequence

__all__ = [
    "DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR",
    "DEFAULT_ROOFLINE_QUAD_MS_PER_TOKEN_SQ",
    "DEFAULT_ROOFLINE_QUAD_ONSET_TOKENS",
    "DEPTH_TIER_DEEP_TOKENS",
    "DEPTH_TIER_MEDIUM_TOKENS",
    "DEPTH_TIER_SHALLOW_TOKENS",
    "FULL_CHUNK_DECODE_CONCURRENCY_MAX",
    "LOW_DECODE_CONCURRENCY_MAX",
    "PrefillCandidate",
    "PrefillDispatchPlanV3",
    "QuadraticPrefillCostModel",
    "RooflineChunkedPrefillPlannerV3",
    "SOLO_WARM_PREFILL_BUCKETS",
    "V5P_DEFAULT_LINEAR_MS_PER_TOKEN",
    "V5P_DEFAULT_OVERHEAD_MS",
    "V5P_DEFAULT_QUAD_MS_PER_TOKEN_SQ",
    "WARM_PREFILL_CHUNK_BUCKETS",
    "align_chunk_to_warm_bucket",
    "compute_dynamic_prefill_chunk_budget",
    "context_depth_chunk_cap",
    "estimate_fallback_prefix_position",
    "smooth_chunk_budget_to_bucket",
]

_QOS_RANK = {"interactive": 0, "standard": 1, "background": 2}
_EMA_ALPHA = 0.2

# Warm hardware prefill buckets (ascending) and context-depth policy defaults calibrated for
# Inkling 2 Small on 4-chip Cloud TPU v5p-8 (8 global paged-attention + 40 SWA layers, 48 MoE layers).
WARM_PREFILL_CHUNK_BUCKETS: tuple[int, ...] = (16, 64, 128, 256, 512, 1024, 2048)
SOLO_WARM_PREFILL_BUCKETS: tuple[int, ...] = (16, 64, 256, 512, 1024, 2048, 4096)
DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR: float = 0.75

DEPTH_TIER_SHALLOW_TOKENS: int = 32_768
DEPTH_TIER_MEDIUM_TOKENS: int = 98_304
DEPTH_TIER_DEEP_TOKENS: int = 196_608
FULL_CHUNK_DECODE_CONCURRENCY_MAX: int = 4
LOW_DECODE_CONCURRENCY_MAX: int = 12

# Principled v5p-8 SGLang quadratic attention defaults:
#   Runtime(L + dL) - Runtime(L) + c0 = c0 + c1 * dL + c2 * dL * (L + dL / 2)
# Yields ~137ms for (L=0, dL=2048) and ~538ms for (L=280K, dL=2048), matching live :18104 traces.
V5P_DEFAULT_OVERHEAD_MS: float = 2.0
V5P_DEFAULT_LINEAR_MS_PER_TOKEN: float = 0.065
V5P_DEFAULT_QUAD_MS_PER_TOKEN_SQ: float = 7.0e-7

# RooflineChunkedPrefillPlannerV3 quadratic surcharge above shallow SWA/4-page onset so shallow
# prefixes (<= 4096) preserve exact roofline linear calibration while deep 32K..295K prefills scale.
DEFAULT_ROOFLINE_QUAD_MS_PER_TOKEN_SQ: float = 5.5e-7
DEFAULT_ROOFLINE_QUAD_ONSET_TOKENS: int = 4096
_MAX_QUAD_MS_PER_TOKEN_SQ: float = 5.0e-5


def _normalize_buckets(buckets: Sequence[int]) -> tuple[int, ...]:
    result = tuple(sorted(set(int(b) for b in buckets)))
    if not result or result[0] <= 0:
        raise ValueError("prefill buckets must be nonempty and positive")
    return result


def align_chunk_to_warm_bucket(
    tokens: float,
    *,
    warm_buckets: Sequence[int] = WARM_PREFILL_CHUNK_BUCKETS,
    mode: Literal["floor", "ceil", "nearest"] = "floor",
) -> int:
    """Snap a positive token budget to an already-warmed hardware prefill bucket."""
    ordered = _normalize_buckets(warm_buckets)
    val = float(tokens)
    if not isfinite(val) or val <= float(ordered[0]):
        return ordered[0]
    if val >= float(ordered[-1]):
        return ordered[-1]
    if mode == "floor":
        idx = bisect_right(ordered, val) - 1
        return ordered[max(0, idx)]
    if mode == "ceil":
        idx = bisect_left(ordered, val)
        return ordered[min(len(ordered) - 1, idx)]
    if mode == "nearest":
        idx = bisect_left(ordered, val)
        hi = ordered[idx]
        lo = ordered[idx - 1]
        # Tie-break downward to protect ITL headroom.
        return lo if (val - lo) <= (hi - val) else hi
    raise ValueError(f"unsupported bucket alignment mode: {mode!r}")


def context_depth_chunk_cap(
    prefix_pos: int,
    *,
    active_decode_count: int = 1,
    has_active_decode: bool = True,
    warm_buckets: Sequence[int] = WARM_PREFILL_CHUNK_BUCKETS,
) -> int:
    """Return the warm hardware chunk ceiling for context depth `prefix_pos` on v5p-8.

    Inkling 2 Small has only 8 global paged-attention layers (+ 40 O(1) SWA layers) and 48
    weight-streamed MoE layers, so clamping to `Q=512` at low decode concurrency (`<= 4`)
    cuts MoE + far-KV prefill throughput ~2.4x without meaningfully helping ITL (`Q=2048`
    is ~270-335 ms across 0..280K).

    - Idle decode (`has_active_decode=False`): full largest warm bucket (`ordered[-1]`).
    - Low active decode (`1 <= dec <= 4`): full `2048` across all depths (`bq=4096` far path).
    - Moderate active decode (`5 <= dec <= 12`):
        * `L < 98,304`:          up to `2048`
        * `98,304 <= L < 196,608`: up to `1024`
        * `L >= 196,608`:        up to `512`
    - Heavy active decode (`dec > 12`):
        * `L < 32,768`:          up to `2048`
        * `32,768 <= L < 98,304`: up to `1024`
        * `98,304 <= L < 196,608`: up to `512`
        * `L >= 196,608`:        up to `256`
    """
    ordered = _normalize_buckets(warm_buckets)
    if not has_active_decode:
        return ordered[-1]
    pos = max(0, int(prefix_pos))
    dec = max(0, int(active_decode_count))
    if dec <= FULL_CHUNK_DECODE_CONCURRENCY_MAX:
        raw_cap = 2048
    elif dec <= LOW_DECODE_CONCURRENCY_MAX:
        if pos < DEPTH_TIER_MEDIUM_TOKENS:
            raw_cap = 2048
        elif pos < DEPTH_TIER_DEEP_TOKENS:
            raw_cap = 1024
        else:
            raw_cap = 512
    else:
        if pos < DEPTH_TIER_SHALLOW_TOKENS:
            raw_cap = 2048
        elif pos < DEPTH_TIER_MEDIUM_TOKENS:
            raw_cap = 1024
        elif pos < DEPTH_TIER_DEEP_TOKENS:
            raw_cap = 512
        else:
            raw_cap = 256
    return align_chunk_to_warm_bucket(raw_cap, warm_buckets=ordered, mode="floor")


def smooth_chunk_budget_to_bucket(
    target_budget: int,
    previous_budget: int | None,
    *,
    warm_buckets: Sequence[int] = WARM_PREFILL_CHUNK_BUCKETS,
    smooth_factor: float = DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR,
    max_budget: int | None = None,
) -> int:
    """Blend `target_budget` with `previous_budget` using `smooth_factor` and snap to a warm bucket.

    `blended = smooth_factor * target + (1 - smooth_factor) * previous`.
    Always returns an exact member of `warm_buckets`, never exceeds `max_budget` (when supplied),
    steps smoothly through intermediate warm buckets on multi-tier jumps, and transitions cleanly
    across single-tier boundaries without deadlocking.
    """
    sf = float(smooth_factor)
    if not isfinite(sf) or not (0.0 <= sf <= 1.0):
        raise ValueError(f"smooth_factor must be in [0, 1], got {smooth_factor}")
    ordered = _normalize_buckets(warm_buckets)
    upper = (
        align_chunk_to_warm_bucket(max_budget, warm_buckets=ordered, mode="floor")
        if max_budget is not None
        else ordered[-1]
    )
    target = min(upper, align_chunk_to_warm_bucket(target_budget, warm_buckets=ordered, mode="floor"))
    if previous_budget is None or int(previous_budget) <= 0 or sf >= 1.0:
        return target

    prev_b = min(upper, align_chunk_to_warm_bucket(previous_budget, warm_buckets=ordered, mode="floor"))
    if prev_b == target or sf <= 0.0:
        return prev_b

    blended = sf * float(target) + (1.0 - sf) * float(prev_b)
    if target < prev_b:
        cand = align_chunk_to_warm_bucket(blended, warm_buckets=ordered, mode="floor")
        return max(target, min(prev_b, upper, cand))

    # Ramping up (`target > prev_b`): advance through intermediate buckets cleanly without jumping
    # past an intermediate warm bucket or getting stuck below the next adjacent bucket.
    b_lo = align_chunk_to_warm_bucket(blended, warm_buckets=ordered, mode="floor")
    if b_lo > prev_b:
        return min(target, upper, b_lo)
    next_idx = bisect_right(ordered, prev_b)
    if next_idx < len(ordered):
        b_hi = min(target, upper, ordered[next_idx])
        if b_hi > prev_b and blended >= 0.5 * float(prev_b + b_hi):
            return b_hi
    return prev_b


def estimate_fallback_prefix_position(
    remaining_tokens: int,
    *,
    active_decode_count: int = 1,
    max_context: int = 294_912,
) -> int:
    """Fallback estimate of current prefix position `L` when caller omits `prefix_positions`.

    At low decode concurrency (`<= 4`), assumes a fresh prompt (`L = 0`) so unannotated callers
    retain full `2048`-token prefill throughput. Under heavy concurrent decode (`> 4` active
    streams), estimates the expected midpoint depth `min(max_context, remaining_tokens // 2)` so
    deep unannotated prefills still clamp smoothly to protect active decode ITL.
    """
    rem = max(0, int(remaining_tokens))
    dec = max(0, int(active_decode_count))
    if dec <= FULL_CHUNK_DECODE_CONCURRENCY_MAX:
        return 0
    return min(max(0, int(max_context)), rem // 2)


class QuadraticPrefillCostModel:
    """SGLang-style quadratic prefill runtime model calibrated online from observed chunk latencies.

    Models cumulative prefix runtime `Runtime(L) = c1 * L + 0.5 * c2 * L^2`, so a chunk of `dL`
    tokens starting at prefix position `L` takes:

        T(L, dL, B) = c0 + B * [Runtime(L_eff + dL) - Runtime(L_eff)]
                    = c0 + B * (c1 * dL + c2 * dL * (L_eff + 0.5 * dL))

    Solving `T(L, dL, 1) <= B_ITL` yields the largest warm chunk bucket whose execution fits
    inside the active decode ITL headroom.
    """

    def __init__(
        self,
        *,
        overhead_ms: float = V5P_DEFAULT_OVERHEAD_MS,
        linear_ms_per_token: float = V5P_DEFAULT_LINEAR_MS_PER_TOKEN,
        quad_ms_per_token_sq: float = V5P_DEFAULT_QUAD_MS_PER_TOKEN_SQ,
        quad_onset_tokens: int = 0,
        ema_alpha: float = _EMA_ALPHA,
        itl_slo_ms: float = 250.0,
        smooth_factor: float = DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR,
        warm_buckets: Sequence[int] = WARM_PREFILL_CHUNK_BUCKETS,
    ) -> None:
        if not isfinite(overhead_ms) or overhead_ms < 0.0:
            raise ValueError(f"overhead_ms must be nonnegative and finite, got {overhead_ms}")
        if not isfinite(linear_ms_per_token) or linear_ms_per_token <= 0.0:
            raise ValueError(
                f"linear_ms_per_token must be positive and finite, got {linear_ms_per_token}"
            )
        if not isfinite(quad_ms_per_token_sq) or quad_ms_per_token_sq < 0.0:
            raise ValueError(
                f"quad_ms_per_token_sq must be nonnegative and finite, got {quad_ms_per_token_sq}"
            )
        if int(quad_onset_tokens) < 0:
            raise ValueError(f"quad_onset_tokens must be >= 0, got {quad_onset_tokens}")
        if not isfinite(ema_alpha) or not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        if not isfinite(itl_slo_ms) or itl_slo_ms <= 0.0:
            raise ValueError(f"itl_slo_ms must be positive and finite, got {itl_slo_ms}")
        if not isfinite(smooth_factor) or not (0.0 <= smooth_factor <= 1.0):
            raise ValueError(f"smooth_factor must be in [0, 1], got {smooth_factor}")

        self._overhead_ms: float = float(overhead_ms)
        self._linear_ms_per_token: float = float(linear_ms_per_token)
        self._quad_ms_per_token_sq: float = float(quad_ms_per_token_sq)
        self._quad_onset_tokens: int = int(quad_onset_tokens)
        self._ema_alpha: float = float(ema_alpha)
        self._itl_slo_ms: float = float(itl_slo_ms)
        self._smooth_factor: float = float(smooth_factor)
        self._warm_buckets: tuple[int, ...] = _normalize_buckets(warm_buckets)
        self._lock = Lock()
        self._shallow_observations: int = 0
        self._deep_observations: int = 0
        self._last_recommended_bucket: int | None = None

    @property
    def overhead_ms(self) -> float:
        with self._lock:
            return self._overhead_ms

    @property
    def linear_ms_per_token(self) -> float:
        with self._lock:
            return self._linear_ms_per_token

    @property
    def quad_ms_per_token_sq(self) -> float:
        with self._lock:
            return self._quad_ms_per_token_sq

    def _effective_prefix(self, prefix_pos: int) -> float:
        return float(max(0, int(prefix_pos) - self._quad_onset_tokens))

    def cumulative_runtime_ms(self, seq_len: int) -> float:
        """Cumulative attention + FFN runtime `Runtime(L) = c1 * L + 0.5 * c2 * L^2`."""
        with self._lock:
            eff_l = self._effective_prefix(seq_len)
            return self._linear_ms_per_token * eff_l + 0.5 * self._quad_ms_per_token_sq * eff_l * eff_l

    def _predict_locked(self, prefix_pos: int, chunk_tokens: int, batch_size: int = 1) -> float:
        q = max(0, int(chunk_tokens))
        b = max(1, int(batch_size))
        if q == 0:
            return 0.0
        eff_l = self._effective_prefix(prefix_pos)
        delta_runtime = (
            self._linear_ms_per_token * float(q)
            + self._quad_ms_per_token_sq * float(q) * (eff_l + 0.5 * float(q))
        )
        return self._overhead_ms + float(b) * delta_runtime

    def predict_chunk_ms(self, prefix_pos: int, chunk_tokens: int, batch_size: int = 1) -> float:
        """Predict wall-clock ms for prefilling `chunk_tokens` starting at `prefix_pos`."""
        with self._lock:
            return self._predict_locked(prefix_pos, chunk_tokens, batch_size)

    def observe(
        self,
        padded_q_bucket: int,
        batch_size: int,
        elapsed_ms: float,
        *,
        prefix_pos: int = 0,
    ) -> None:
        """Calibrate linear (`c1`) and quadratic (`c2`) coefficients from measured chunk latency."""
        q = int(padded_q_bucket)
        b = int(batch_size)
        ms = float(elapsed_ms)
        pos = int(prefix_pos)
        if q <= 0 or b <= 0 or not isfinite(ms) or ms <= 0.0 or pos < 0:
            raise ValueError("observe requires positive shape, positive finite elapsed_ms, and prefix_pos >= 0")

        shallow_cutoff = max(self._quad_onset_tokens, 4096)
        with self._lock:
            eff_l = self._effective_prefix(pos)
            denom_lin = float(b * q)
            if pos <= shallow_cutoff:
                quad_part = self._quad_ms_per_token_sq * denom_lin * (eff_l + 0.5 * float(q))
                implied_c1 = max(1e-4, (ms - self._overhead_ms - quad_part) / denom_lin)
                if self._shallow_observations == 0:
                    self._linear_ms_per_token = (
                        self._linear_ms_per_token + 0.5 * (implied_c1 - self._linear_ms_per_token)
                    )
                else:
                    self._linear_ms_per_token += self._ema_alpha * (implied_c1 - self._linear_ms_per_token)
                self._shallow_observations += 1
            else:
                area = denom_lin * (eff_l + 0.5 * float(q))
                base_ms = self._overhead_ms + self._linear_ms_per_token * denom_lin
                residual_ms = max(0.0, ms - base_ms)
                implied_c2 = min(_MAX_QUAD_MS_PER_TOKEN_SQ, residual_ms / max(1.0, area))
                alpha = 0.5 if self._deep_observations == 0 else self._ema_alpha
                self._quad_ms_per_token_sq += alpha * (implied_c2 - self._quad_ms_per_token_sq)
                if ms < base_ms:
                    implied_c1 = max(1e-4, (ms - self._overhead_ms) / denom_lin)
                    self._linear_ms_per_token += (0.5 * self._ema_alpha) * (
                        implied_c1 - self._linear_ms_per_token
                    )
                self._deep_observations += 1

    def max_chunk_tokens_for_budget(
        self,
        prefix_pos: int,
        budget_ms: float,
        *,
        batch_size: int = 1,
        warm_buckets: Sequence[int] | None = None,
    ) -> int:
        """Solve `Runtime(L + dL) - Runtime(L) + c0 <= budget_ms` and align down to a warm bucket."""
        ordered = _normalize_buckets(warm_buckets) if warm_buckets is not None else self._warm_buckets
        b = max(1, int(batch_size))
        avail_ms = float(budget_ms)
        if not isfinite(avail_ms):
            return ordered[-1]

        with self._lock:
            net_ms = (avail_ms - self._overhead_ms) / float(b)
            if net_ms <= 0.0:
                return ordered[0]
            eff_l = self._effective_prefix(prefix_pos)
            c1 = self._linear_ms_per_token
            c2 = self._quad_ms_per_token_sq
            if c2 <= 1e-15:
                dl_max = net_ms / c1
            else:
                # 0.5 * c2 * dL^2 + (c1 + c2 * L_eff) * dL - net_ms = 0
                lin_term = c1 + c2 * eff_l
                disc = lin_term * lin_term + 2.0 * c2 * net_ms
                dl_max = (-lin_term + sqrt(max(0.0, disc))) / c2

            chosen = align_chunk_to_warm_bucket(dl_max, warm_buckets=ordered, mode="floor")
            # Verify against exact discrete prediction in case of rounding near bucket edge.
            idx = bisect_left(ordered, chosen)
            while idx > 0 and self._predict_locked(prefix_pos, ordered[idx], b) > avail_ms + 1e-9:
                idx -= 1
            return ordered[idx]

    @staticmethod
    def estimated_decode_step_ms(active_decode_count: int) -> float:
        """Principled v5p-8 decode step latency estimate from active decode batch concurrency."""
        dec = max(0, int(active_decode_count))
        if dec <= 0:
            return 0.0
        return 22.0 + 7.0 * float(dec)

    def recommend_chunk_bucket(
        self,
        prefix_pos: int,
        *,
        has_active_decode: bool,
        active_decode_count: int = 1,
        max_budget: int = 2048,
        itl_slo_ms: float | None = None,
        decode_step_ms: float | None = None,
        previous_budget: int | None = None,
        smooth_factor: float | None = None,
        warm_buckets: Sequence[int] | None = None,
        use_stateful_smoothing: bool = False,
    ) -> int:
        """Select a smooth, warm-bucket chunk size combining depth tiers and calibrated quadratic ITL."""
        ordered = _normalize_buckets(warm_buckets) if warm_buckets is not None else self._warm_buckets
        upper = align_chunk_to_warm_bucket(max_budget, warm_buckets=ordered, mode="floor")
        if not has_active_decode:
            if use_stateful_smoothing:
                with self._lock:
                    self._last_recommended_bucket = upper
            return upper

        tier_cap = context_depth_chunk_cap(
            prefix_pos,
            active_decode_count=active_decode_count,
            has_active_decode=True,
            warm_buckets=ordered,
        )
        slo = self._itl_slo_ms if itl_slo_ms is None else float(itl_slo_ms)
        dec_ms = (
            self.estimated_decode_step_ms(active_decode_count)
            if decode_step_ms is None
            else max(0.0, float(decode_step_ms))
        )
        headroom_ms = max(0.0, slo - dec_ms)
        quad_cap = self.max_chunk_tokens_for_budget(
            prefix_pos, headroom_ms, batch_size=1, warm_buckets=ordered
        )
        target = min(upper, tier_cap, quad_cap)
        sf = self._smooth_factor if smooth_factor is None else float(smooth_factor)

        if use_stateful_smoothing:
            with self._lock:
                prev = self._last_recommended_bucket if previous_budget is None else previous_budget
                chosen = smooth_chunk_budget_to_bucket(
                    target, prev, warm_buckets=ordered, smooth_factor=sf, max_budget=upper
                )
                self._last_recommended_bucket = chosen
                return chosen

        return smooth_chunk_budget_to_bucket(
            target, previous_budget, warm_buckets=ordered, smooth_factor=sf, max_budget=upper
        )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "overhead_ms": self._overhead_ms,
                "linear_ms_per_token": self._linear_ms_per_token,
                "quad_ms_per_token_sq": self._quad_ms_per_token_sq,
                "shallow_observations": self._shallow_observations,
                "deep_observations": self._deep_observations,
                "last_recommended_bucket": self._last_recommended_bucket,
                "smooth_factor": self._smooth_factor,
            }


def compute_dynamic_prefill_chunk_budget(
    prefix_pos: int,
    *,
    has_active_decode: bool,
    active_decode_count: int = 1,
    base_budget: int = 2048,
    previous_budget: int | None = None,
    smooth_factor: float = DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR,
    itl_budget_ms: float | None = None,
    decode_step_ms: float | None = None,
    cost_model: QuadraticPrefillCostModel | None = None,
    warm_buckets: Sequence[int] = WARM_PREFILL_CHUNK_BUCKETS,
) -> int:
    """Compute a warm-bucket prefill token budget respecting context depth, quadratic ITL, and smoothing."""
    ordered = _normalize_buckets(warm_buckets)
    upper = align_chunk_to_warm_bucket(base_budget, warm_buckets=ordered, mode="floor")
    if not has_active_decode:
        return upper

    tier_cap = context_depth_chunk_cap(
        prefix_pos,
        active_decode_count=active_decode_count,
        has_active_decode=True,
        warm_buckets=ordered,
    )
    target = min(upper, tier_cap)

    if cost_model is not None or itl_budget_ms is not None or decode_step_ms is not None:
        model = cost_model if cost_model is not None else QuadraticPrefillCostModel(warm_buckets=ordered)
        if itl_budget_ms is not None:
            headroom_ms = max(0.0, float(itl_budget_ms) - max(0.0, float(decode_step_ms or 0.0)))
            quad_cap = model.max_chunk_tokens_for_budget(
                prefix_pos, headroom_ms, batch_size=1, warm_buckets=ordered
            )
            target = min(target, quad_cap)
        else:
            quad_target = model.recommend_chunk_bucket(
                prefix_pos,
                has_active_decode=True,
                active_decode_count=active_decode_count,
                max_budget=upper,
                decode_step_ms=decode_step_ms,
                warm_buckets=ordered,
            )
            target = min(target, quad_target)

    return smooth_chunk_budget_to_bucket(
        target,
        previous_budget,
        warm_buckets=ordered,
        smooth_factor=smooth_factor,
        max_budget=upper,
    )


@dataclass(frozen=True)
class PrefillCandidate:
    """Queued prompt with chained full-page hashes and one-based snapshot targets."""

    session_id: str
    tenant_id: str
    total_tokens: int
    prefill_pos: int
    page_hashes: tuple[bytes, ...]
    snapshot_target_pages: frozenset[int] = frozenset()
    qos_tier: Literal["interactive", "standard", "background"] = "standard"
    enqueued_at: float = 0.0


@dataclass(frozen=True)
class PrefillDispatchPlanV3:
    """One dispatch; chunk lengths are valid tokens and the Q bucket is per row."""

    mode: Literal["solo_chunk", "coalesced_batch", "idle_hold"]
    session_ids: tuple[str, ...]
    chunk_tokens_per_session: tuple[int, ...]
    padded_q_bucket: int
    estimated_ms: float
    held_followers: tuple[str, ...]
    landed_on_branch_boundary: bool
    reason: str


@dataclass(frozen=True)
class _Flight:
    leader_id: str
    page: int
    boundary_hash: bytes


class RooflineChunkedPrefillPlannerV3:
    """Choose an already-warmed prefill shape for one scheduler iteration.

    Pass the full queue, including held followers, and advance `prefill_pos`
    only after the pages and boundary snapshot are committed. The scheduler owns
    cache lookup and attachment: refresh follower positions from the cache
    before dispatching their slices.
    """

    def __init__(
        self,
        *,
        page_size: int = 1024,
        buckets: Sequence[int] = SOLO_WARM_PREFILL_BUCKETS,
        coalesced_q_buckets: Sequence[int] = (256, 512),
        coalesced_batch_size: int = 4,
        prefill_tokens_per_ms: float = 8.5,
        dispatch_overhead_ms: float = 1.8,
        itl_slo_ms: float = 250.0,
        min_shared_pages_for_singleflight: int = 2,
        quad_ms_per_token_sq: float = DEFAULT_ROOFLINE_QUAD_MS_PER_TOKEN_SQ,
        quad_onset_tokens: int = DEFAULT_ROOFLINE_QUAD_ONSET_TOKENS,
        smooth_factor: float = DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR,
        enable_dynamic_depth_clamping: bool = True,
    ) -> None:
        if min(page_size, coalesced_batch_size, min_shared_pages_for_singleflight) <= 0:
            raise ValueError("page size, batch size, and shared-page minimum must be positive")
        if not isfinite(prefill_tokens_per_ms) or prefill_tokens_per_ms <= 0:
            raise ValueError("prefill throughput must be positive and finite")
        if not isfinite(dispatch_overhead_ms) or dispatch_overhead_ms < 0:
            raise ValueError("dispatch overhead must be nonnegative and finite")
        if not isfinite(itl_slo_ms) or itl_slo_ms <= 0:
            raise ValueError("ITL SLO must be positive and finite")
        if not isfinite(quad_ms_per_token_sq) or quad_ms_per_token_sq < 0:
            raise ValueError("quadratic attention slope must be nonnegative and finite")
        if int(quad_onset_tokens) < 0:
            raise ValueError("quadratic onset tokens must be nonnegative")
        if not isfinite(smooth_factor) or not (0.0 <= smooth_factor <= 1.0):
            raise ValueError("smooth_factor must be in [0, 1]")

        self._page_size = page_size
        self._buckets = _normalize_buckets(buckets)
        self._coalesced_buckets = _normalize_buckets(coalesced_q_buckets)
        self._batch_size = coalesced_batch_size
        self._tokens_per_ms = prefill_tokens_per_ms
        self._overhead_ms = dispatch_overhead_ms
        self._itl_slo_ms = itl_slo_ms
        self._min_shared_pages = min_shared_pages_for_singleflight
        self._quad_ms_per_token_sq = float(quad_ms_per_token_sq)
        self._quad_onset_tokens = int(quad_onset_tokens)
        self._smooth_factor = float(smooth_factor)
        self._enable_dynamic_depth_clamping = bool(enable_dynamic_depth_clamping)
        self._quad_observations = 0
        self._last_dynamic_bucket: int | None = None
        self._lock = Lock()
        self._latency_ms: dict[tuple[int, int], float] = {}
        self._flights: dict[str, _Flight] = {}
        self._committed: dict[str, tuple[int, bytes]] = {}
        self._stats = dict(
            plans_issued=0,
            coalesced_batches=0,
            singleflight_holds=0,
            branch_boundary_landings=0,
            itl_clamped_chunks=0,
        )

    def observe_prefill_latency(
        self,
        padded_q_bucket: int,
        batch_size: int,
        elapsed_ms: float,
        *,
        prefix_pos: int | None = None,
    ) -> None:
        """Calibrate one shape separately, updating the quadratic depth slope when `prefix_pos` is deep."""
        if padded_q_bucket <= 0 or batch_size <= 0 or not isfinite(elapsed_ms) or elapsed_ms <= 0:
            raise ValueError("observe a positive shape and positive finite elapsed time")
        if prefix_pos is not None and int(prefix_pos) < 0:
            raise ValueError("prefix_pos must be nonnegative")
        key = (batch_size, padded_q_bucket)
        with self._lock:
            if prefix_pos is None or int(prefix_pos) <= self._quad_onset_tokens:
                previous = self._latency_ms.get(key, elapsed_ms)
                self._latency_ms[key] = previous + _EMA_ALPHA * (elapsed_ms - previous)
                return

            eff_l = float(int(prefix_pos) - self._quad_onset_tokens)
            base_ms = self._estimate_base_ms(padded_q_bucket, batch_size)
            area = float(batch_size * padded_q_bucket) * (eff_l + 0.5 * float(padded_q_bucket))
            residual_ms = max(0.0, float(elapsed_ms) - base_ms)
            implied_c2 = min(_MAX_QUAD_MS_PER_TOKEN_SQ, residual_ms / max(1.0, area))
            alpha = 0.5 if self._quad_observations == 0 else _EMA_ALPHA
            self._quad_ms_per_token_sq += alpha * (implied_c2 - self._quad_ms_per_token_sq)
            self._quad_observations += 1

    def _estimate_base_ms(self, padded_q_bucket: int, batch_size: int) -> float:
        measured = self._latency_ms.get((batch_size, padded_q_bucket))
        if measured is not None:
            return measured
        return self._overhead_ms + padded_q_bucket * batch_size / self._tokens_per_ms

    def _estimate_ms(self, padded_q_bucket: int, batch_size: int, prefix_pos: int = 0) -> float:
        base = self._estimate_base_ms(padded_q_bucket, batch_size)
        if prefix_pos <= self._quad_onset_tokens or self._quad_ms_per_token_sq <= 0.0:
            return base
        eff_l = float(prefix_pos - self._quad_onset_tokens)
        quad_ms = (
            self._quad_ms_per_token_sq
            * float(batch_size * padded_q_bucket)
            * (eff_l + 0.5 * float(padded_q_bucket))
        )
        return base + quad_ms

    def estimate_prefill_ms(
        self,
        padded_q_bucket: int,
        batch_size: int = 1,
        *,
        prefix_pos: int = 0,
    ) -> float:
        with self._lock:
            return self._estimate_ms(padded_q_bucket, batch_size, prefix_pos=int(prefix_pos))

    def recommend_dynamic_chunk_budget(
        self,
        prefix_pos: int,
        *,
        has_active_decode: bool,
        active_decode_count: int = 1,
        active_decode_step_ms: float | None = None,
        max_budget: int | None = None,
        warm_buckets: Sequence[int] | None = None,
        smooth: bool = True,
    ) -> int:
        """Recommend a warm chunk bucket using this planner's calibrated quadratic model and smoothing."""
        ordered = _normalize_buckets(warm_buckets) if warm_buckets is not None else self._buckets
        upper = (
            align_chunk_to_warm_bucket(max_budget, warm_buckets=ordered, mode="floor")
            if max_budget is not None
            else ordered[-1]
        )
        if not has_active_decode:
            with self._lock:
                self._last_dynamic_bucket = upper
            return upper

        with self._lock:
            tier_cap = (
                context_depth_chunk_cap(
                    prefix_pos,
                    active_decode_count=active_decode_count,
                    has_active_decode=True,
                    warm_buckets=ordered,
                )
                if self._enable_dynamic_depth_clamping
                else ordered[-1]
            )
            dec_ms = (
                QuadraticPrefillCostModel.estimated_decode_step_ms(active_decode_count)
                if active_decode_step_ms is None
                else max(0.0, float(active_decode_step_ms))
            )
            headroom = max(self._estimate_ms(ordered[0], 1, prefix_pos), self._itl_slo_ms - dec_ms)
            fitting = [q for q in ordered if q <= upper and self._estimate_ms(q, 1, prefix_pos) <= headroom]
            quad_cap = fitting[-1] if fitting else ordered[0]
            target = min(upper, tier_cap, quad_cap)
            if smooth and self._last_dynamic_bucket is not None:
                chosen = smooth_chunk_budget_to_bucket(
                    target,
                    self._last_dynamic_bucket,
                    warm_buckets=ordered,
                    smooth_factor=self._smooth_factor,
                    max_budget=min(upper, quad_cap),
                )
            else:
                chosen = target
            self._last_dynamic_bucket = chosen
            return chosen

    def quadratic_model_stats(self) -> dict[str, Any]:
        """Return quadratic runtime calibration telemetry without altering `stats()` keys."""
        with self._lock:
            return {
                "quad_ms_per_token_sq": self._quad_ms_per_token_sq,
                "quad_onset_tokens": self._quad_onset_tokens,
                "quad_observations": self._quad_observations,
                "smooth_factor": self._smooth_factor,
                "last_dynamic_bucket": self._last_dynamic_bucket,
            }

    def _shared_pages(self, leader: PrefillCandidate, follower: PrefillCandidate) -> int:
        if leader.tenant_id != follower.tenant_id:
            return 0
        first_uncomputed = max(leader.prefill_pos, follower.prefill_pos) // self._page_size
        for candidate in (leader, follower):
            committed = self._committed.get(candidate.session_id)
            if committed is not None:
                first_uncomputed = max(first_uncomputed, committed[0])
        required = first_uncomputed + self._min_shared_pages
        limit = min(
            len(leader.page_hashes), len(follower.page_hashes),
            leader.total_tokens // self._page_size, follower.total_tokens // self._page_size,
        )
        if required > limit:
            return 0

        shared = 0
        while shared < limit and leader.page_hashes[shared] == follower.page_hashes[shared]:
            shared += 1
        return shared if shared >= required else 0

    def _still_waiting(self, candidate: PrefillCandidate, page: int, boundary_hash: bytes) -> bool:
        return (
            candidate.prefill_pos < page * self._page_size <= candidate.total_tokens
            and len(candidate.page_hashes) >= page
            and candidate.page_hashes[page - 1] == boundary_hash
        )

    def _find_flights(
        self, candidates: Sequence[PrefillCandidate], pending: list[PrefillCandidate],
    ) -> dict[str, set[int]]:
        by_id = {candidate.session_id: candidate for candidate in candidates}
        self._committed = {
            sid: (page, digest)
            for sid, (page, digest) in self._committed.items()
            if sid in by_id and self._still_waiting(by_id[sid], page, digest)
        }
        flights: dict[str, _Flight] = {}
        targets: dict[str, set[int]] = {}
        for sid, flight in self._flights.items():
            follower, leader = by_id.get(sid), by_id.get(flight.leader_id)
            if (
                follower is None or leader is None
                or leader.tenant_id != follower.tenant_id
                or not self._still_waiting(follower, flight.page, flight.boundary_hash)
                or len(leader.page_hashes) < flight.page
                or leader.page_hashes[flight.page - 1] != flight.boundary_hash
            ):
                continue
            # Keep the election even when only the last page remains. When it
            # commits, remember the boundary until followers attach it so the
            # same cold-looking followers cannot elect a second producer.
            if leader.prefill_pos >= flight.page * self._page_size:
                self._committed[sid] = (flight.page, flight.boundary_hash)
            else:
                flights[sid] = flight
                targets.setdefault(leader.session_id, set()).add(flight.page)

        election_order = sorted(
            pending,
            key=lambda c: (c.session_id not in targets, _QOS_RANK[c.qos_tier], -c.prefill_pos),
        )
        for i, leader in enumerate(election_order):
            if leader.session_id in flights:
                continue
            for j in range(i + 1, len(election_order)):
                follower = election_order[j]
                sid = follower.session_id
                if sid in flights or sid in targets:
                    continue
                page = self._shared_pages(leader, follower)
                if page:
                    flights[sid] = _Flight(leader.session_id, page, leader.page_hashes[page - 1])
                    targets.setdefault(leader.session_id, set()).add(page)
        self._flights = flights
        return targets

    def _slice(
        self, candidate: PrefillCandidate, max_tokens: int, shared_targets: dict[str, set[int]],
    ) -> tuple[int, bool]:
        start = candidate.prefill_pos
        end = min(start + max_tokens, candidate.total_tokens)
        landing = min(
            (
                p * self._page_size
                for p in chain(candidate.snapshot_target_pages, shared_targets.get(candidate.session_id, ()))
                if start < p * self._page_size <= end
            ),
            default=None,
        )
        return (end - start, False) if landing is None else (landing - start, True)

    def _batch(
        self, eligible: list[PrefillCandidate], headroom: float, held: tuple[str, ...],
        shared_targets: dict[str, set[int]],
    ) -> PrefillDispatchPlanV3 | None:
        max_q = self._coalesced_buckets[-1]
        short = [c for c in eligible if c.total_tokens - c.prefill_pos <= max_q][:self._batch_size]
        slices = [self._slice(c, max_q, shared_targets) for c in short]
        for count in range(len(short), 1, -1):
            chunks = tuple(n for n, _ in slices[:count])
            max_chunk = max(chunks)
            max_pos = max(c.prefill_pos for c in short[:count])
            for q in self._coalesced_buckets:
                if q >= max_chunk:
                    elapsed = self._estimate_ms(q, count, prefix_pos=max_pos)
                    if elapsed <= headroom:
                        return PrefillDispatchPlanV3(
                            "coalesced_batch", tuple(c.session_id for c in short[:count]),
                            chunks, q, elapsed, held, any(landed for _, landed in slices[:count]),
                            "packed short suffixes",
                        )
        return None

    def _solo(
        self, candidate: PrefillCandidate, headroom: float, held: tuple[str, ...],
        shared_targets: dict[str, set[int]], active_decode_sessions: int = 0,
    ) -> PrefillDispatchPlanV3:
        buckets = self._buckets
        pos = candidate.prefill_pos
        if headroom < inf:
            # Reserve at least the smallest shape's time for progress.
            budget = max(headroom, self._estimate_ms(buckets[0], 1, prefix_pos=pos))
            buckets = tuple(q for q in buckets if self._estimate_ms(q, 1, prefix_pos=pos) <= budget)
            if self._enable_dynamic_depth_clamping:
                depth_cap = context_depth_chunk_cap(
                    pos,
                    active_decode_count=active_decode_sessions,
                    has_active_decode=True,
                    warm_buckets=buckets,
                )
                buckets = tuple(q for q in buckets if q <= depth_cap) or (buckets[0],)

        ideal, landed = self._slice(candidate, self._buckets[-1], shared_targets)
        chunk = min(ideal, buckets[-1])
        q = buckets[bisect_left(buckets, chunk)]
        self._last_dynamic_bucket = q
        clamped = q < self._buckets[bisect_left(self._buckets, ideal)]
        if clamped:
            self._stats["itl_clamped_chunks"] += 1
        return PrefillDispatchPlanV3(
            "solo_chunk", (candidate.session_id,), (chunk,), q, self._estimate_ms(q, 1, prefix_pos=pos), held,
            landed and chunk == ideal,
            "decode headroom limited the chunk" if clamped else "highest-priority prefill",
        )

    def plan_next_step(
        self,
        candidates: Sequence[PrefillCandidate],
        *,
        active_decode_sessions: int = 0,
        active_decode_step_ms: float = 14.0,
    ) -> PrefillDispatchPlanV3:
        pending = sorted(
            (c for c in candidates if c.prefill_pos < c.total_tokens),
            key=lambda c: (_QOS_RANK[c.qos_tier], c.enqueued_at),
        )
        headroom = self._itl_slo_ms - active_decode_step_ms if active_decode_sessions > 0 else inf
        with self._lock:
            shared_targets = self._find_flights(candidates, pending)
            held = tuple(c.session_id for c in pending if c.session_id in self._flights)
            eligible = [c for c in pending if c.session_id not in self._flights]
            if not eligible:
                plan = PrefillDispatchPlanV3(
                    "idle_hold", (), (), 0, 0.0, held, False, "no eligible prefill",
                )
            else:
                batched = self._batch(eligible, headroom, held, shared_targets)
                plan = (
                    batched
                    if batched is not None
                    else self._solo(
                        eligible[0],
                        headroom,
                        held,
                        shared_targets,
                        active_decode_sessions=active_decode_sessions,
                    )
                )

            self._stats["plans_issued"] += 1
            self._stats["coalesced_batches"] += int(plan.mode == "coalesced_batch")
            self._stats["singleflight_holds"] += len(held)
            self._stats["branch_boundary_landings"] += int(plan.landed_on_branch_boundary)
            return plan

    def stats(self) -> dict[str, Any]:
        """Return a snapshot; singleflight holds count followers per plan."""
        with self._lock:
            return dict(self._stats)
