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

from models.inkling2_small.spec import (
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
FP8_E4M3_DTYPE = jnp.float8_e4m3fn
FP8_E4M3_MAX: float = 448.0
INT8_WIRE_MAX: float = 127.0
VALID_ICI_WIRE_MODES: tuple[str, ...] = ("bf16", "fp8_e4m3", "int8", "auto")

DSPARK_NUM_DRAFTS: int = 7
DSPARK_VERIFY_BLOCK: int = 1 + DSPARK_NUM_DRAFTS  # 8
DEFAULT_BATCH_BUCKETS_V3: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32)

OVERHEAD_EMA_ALPHA: float = 0.05
STALL_FACTOR: float = 4.0
LOG2E: float = 1.4426950408889634
NEG_INF: float = -1.0e30


# ---------------------------------------------------------------------------
# 1. FP8 E4M3 & INT8 Per-Row ICI All-Reduce Wire for v3
# ---------------------------------------------------------------------------
def _resolve_axis_size(axis_name: str | None) -> int:
    """Return static collective axis size, or `1` when `axis_name` is `None` or unbound."""
    if axis_name is None:
        return 1
    try:
        return int(jax.lax.axis_size(axis_name))
    except (NameError, ValueError, KeyError):
        return 1


def _safe_row_scale(
    amax: jax.Array,
    qmax: float,
    row_finite: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute `(scale_f32, inv_scale_f32, usable)` with zero/non-finite/subnormal row protection.

    Mirrors `vllm_torchtpu/kernels/fp8_wire.py` `row_scale`, additionally guarding:
      1. Backends where `jnp.max` lowers to IEEE `maxNum` (ignoring single-lane `NaN`s) via
         explicit `row_finite = jnp.all(jnp.isfinite(xf), axis=-1, keepdims=True)`.
      2. Subnormal rows whose reciprocal `1 / scale` would overflow `float32`.
    Any row with `amax == 0`, any non-finite lane (`NaN` or `+-Inf`), or overflowing `1 / scale`
    gets `usable = False`, `scale = 0.0`, and `inv_scale = 0.0` so the caller zeros the row whole.
    """
    raw_scale = amax.astype(jnp.float32) / jnp.float32(qmax)
    cand_usable = jnp.isfinite(raw_scale) & (raw_scale > jnp.float32(0.0))
    if row_finite is not None:
        cand_usable = cand_usable & row_finite
    safe_denom = jnp.where(cand_usable, raw_scale, jnp.float32(1.0))
    raw_sinv = jnp.where(cand_usable, jnp.float32(1.0) / safe_denom, jnp.float32(0.0))
    usable = cand_usable & jnp.isfinite(raw_sinv)
    scale = jnp.where(usable, raw_scale, jnp.float32(0.0))
    sinv = jnp.where(usable, raw_sinv, jnp.float32(0.0))
    return scale, sinv, usable


def rowquant_fp8_e4m3_v3(x_bf16: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-row dynamic `float8_e4m3fn` quantization with zero & non-finite row safety.

    Args:
        x_bf16: `(..., D)` activation tensor (`bfloat16` or `float32`).

    Returns:
        `(x_fp8, row_scale_f32)` where `x_fp8` has shape `(..., D)` (`float8_e4m3fn`) and
        `row_scale_f32` has shape `(..., 1)` (`float32`).
    """
    if x_bf16.ndim < 1:
        raise ValueError(f"Expected >=1D tensor for rowquant_fp8_e4m3_v3, got shape {x_bf16.shape}")
    xf = x_bf16.astype(jnp.float32)
    row_finite = jnp.all(jnp.isfinite(xf), axis=-1, keepdims=True)
    clean_in = jnp.where(row_finite, xf, jnp.float32(0.0))
    amax = jnp.max(jnp.abs(clean_in), axis=-1, keepdims=True)
    scale, sinv, usable = _safe_row_scale(amax, FP8_E4M3_MAX, row_finite=row_finite)
    clean_xf = jnp.where(usable, clean_in, jnp.float32(0.0))
    scaled = jnp.clip(clean_xf * sinv, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    x_fp8 = jnp.where(usable, scaled, jnp.float32(0.0)).astype(FP8_E4M3_DTYPE)
    return x_fp8, scale


def dequant_sum_fp8_e4m3_v3(
    gathered_fp8: jax.Array,
    gathered_scale_f32: jax.Array,
) -> jax.Array:
    """Dequantize gathered `(C, ..., D) float8_e4m3fn` in FP32 and sum across shards to `bfloat16`."""
    if gathered_fp8.ndim < 2:
        raise ValueError(
            f"Expected >=2D (num_shards, ..., D) gathered_fp8, got shape {gathered_fp8.shape}"
        )
    sc = gathered_scale_f32.astype(jnp.float32)
    if sc.ndim == gathered_fp8.ndim - 1:
        sc = sc[..., None]
    elif sc.ndim != gathered_fp8.ndim:
        raise ValueError(
            f"Incompatible gathered_scale_f32 shape {gathered_scale_f32.shape} for {gathered_fp8.shape}"
        )
    deq_f32 = gathered_fp8.astype(jnp.float32) * sc
    return jnp.sum(deq_f32, axis=0).astype(jnp.bfloat16)


def rowquant_int8_v3(x_bf16: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-row symmetric `int8` (`[-127, 127]`) quantization with zero & non-finite row safety.

    Args:
        x_bf16: `(..., D)` activation tensor (`bfloat16` or `float32`).

    Returns:
        `(x_i8, row_scale_f32)` where `x_i8` has shape `(..., D)` (`int8`) and
        `row_scale_f32` has shape `(..., 1)` (`float32`).
    """
    if x_bf16.ndim < 1:
        raise ValueError(f"Expected >=1D tensor for rowquant_int8_v3, got shape {x_bf16.shape}")
    xf = x_bf16.astype(jnp.float32)
    row_finite = jnp.all(jnp.isfinite(xf), axis=-1, keepdims=True)
    clean_in = jnp.where(row_finite, xf, jnp.float32(0.0))
    amax = jnp.max(jnp.abs(clean_in), axis=-1, keepdims=True)
    scale, sinv, usable = _safe_row_scale(amax, INT8_WIRE_MAX, row_finite=row_finite)
    clean_xf = jnp.where(usable, clean_in, jnp.float32(0.0))
    q_f32 = jnp.clip(jnp.round(clean_xf * sinv), -INT8_WIRE_MAX, INT8_WIRE_MAX)
    x_i8 = jnp.where(usable, q_f32, jnp.float32(0.0)).astype(jnp.int8)
    return x_i8, scale


def dequant_sum_int8_v3(
    gathered_i8: jax.Array,
    gathered_scale_f32: jax.Array,
) -> jax.Array:
    """Dequantize gathered `(C, ..., D) int8` in FP32 and sum across shards to `bfloat16`."""
    if gathered_i8.ndim < 2:
        raise ValueError(
            f"Expected >=2D (num_shards, ..., D) gathered_i8, got shape {gathered_i8.shape}"
        )
    sc = gathered_scale_f32.astype(jnp.float32)
    if sc.ndim == gathered_i8.ndim - 1:
        sc = sc[..., None]
    elif sc.ndim != gathered_i8.ndim:
        raise ValueError(
            f"Incompatible gathered_scale_f32 shape {gathered_scale_f32.shape} for {gathered_i8.shape}"
        )
    # Every int8 in [-127, 127] converts bit-exactly through bf16 -> f32 on TPU MXU/VPU
    deq_f32 = gathered_i8.astype(jnp.bfloat16).astype(jnp.float32) * sc
    return jnp.sum(deq_f32, axis=0).astype(jnp.bfloat16)


def ici_lowbit_psum_v3(
    x_bf16: jax.Array,
    *,
    axis_name: str | None = "tp",
    mode: str = "auto",
    min_tokens_for_lowbit: int = 32,
) -> jax.Array:
    """Drop-in replacement for `jax.lax.psum(x_bf16, axis_name="tp")` with FP8/INT8 ICI wire.

    Modes:
      - `"bf16"`: native `jax.lax.psum(x_bf16, axis_name=axis_name)`.
      - `"fp8_e4m3"`: safe per-row dynamic `float8_e4m3fn` quantization + single fused
        `jax.lax.all_gather` of `(x_fp8, row_scale_f32)` + FP32 dequantize & cross-shard sum -> BF16.
      - `"int8"`: symmetric per-row `int8` (`[-127, 127]`) quantization + `all_gather` + FP32 sum.
      - `"auto"`: uses `"bf16"` when total tokens `T < min_tokens_for_lowbit`, and `"fp8_e4m3"`
        when `T >= min_tokens_for_lowbit`.

    Gracefully returns `x_bf16` (as `bfloat16`) when `axis_name` is `None`, unbound, or size `1`.
    """
    if mode not in VALID_ICI_WIRE_MODES:
        raise ValueError(f"Unsupported ICI wire mode={mode!r}; expected one of {VALID_ICI_WIRE_MODES}")
    if min_tokens_for_lowbit < 0:
        raise ValueError(f"min_tokens_for_lowbit must be >= 0, got {min_tokens_for_lowbit}")
    if x_bf16.ndim < 1:
        raise ValueError(f"Expected >=1D activation tensor, got shape {x_bf16.shape}")

    x_in = x_bf16 if x_bf16.dtype == jnp.bfloat16 else x_bf16.astype(jnp.bfloat16)
    axis_size = _resolve_axis_size(axis_name)
    if axis_size <= 1 or x_in.size == 0:
        return x_in

    assert axis_name is not None
    orig_shape = x_in.shape
    hidden_dim = orig_shape[-1]
    total_tokens = int(x_in.size // hidden_dim)

    effective_mode = mode
    if effective_mode == "auto":
        effective_mode = "bf16" if total_tokens < min_tokens_for_lowbit else "fp8_e4m3"

    if effective_mode == "bf16":
        return jax.lax.psum(x_in, axis_name=axis_name)

    x_2d = x_in.reshape(total_tokens, hidden_dim)
    if effective_mode == "fp8_e4m3":
        x_fp8, row_scale_f32 = rowquant_fp8_e4m3_v3(x_2d)
        gathered_fp8, gathered_scale_f32 = jax.lax.all_gather(
            (x_fp8, row_scale_f32),
            axis_name=axis_name,
            axis=0,
            tiled=False,
        )
        out_2d = dequant_sum_fp8_e4m3_v3(gathered_fp8, gathered_scale_f32)
        return out_2d.reshape(orig_shape)

    # effective_mode == "int8"
    x_i8, row_scale_f32 = rowquant_int8_v3(x_2d)
    gathered_i8, gathered_scale_f32 = jax.lax.all_gather(
        (x_i8, row_scale_f32),
        axis_name=axis_name,
        axis=0,
        tiled=False,
    )
    out_2d = dequant_sum_int8_v3(gathered_i8, gathered_scale_f32)
    return out_2d.reshape(orig_shape)


def make_ici_lowbit_psum_fn(
    *,
    axis_name: str | None = "tp",
    mode: str = "auto",
    min_tokens_for_lowbit: int = 32,
) -> Callable[[jax.Array], jax.Array]:
    """Bind `(axis_name, mode, min_tokens_for_lowbit)` into a 1-arg `collective_psum_fn`."""
    if mode not in VALID_ICI_WIRE_MODES:
        raise ValueError(f"Unsupported ICI wire mode={mode!r}; expected one of {VALID_ICI_WIRE_MODES}")
    return functools.partial(
        ici_lowbit_psum_v3,
        axis_name=axis_name,
        mode=mode,
        min_tokens_for_lowbit=min_tokens_for_lowbit,
    )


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
def compute_dspark_draft_confidences(
    draft_logits: jax.Array,
    *,
    temps: jax.Array | float | None = None,
    axis_name: str | None = None,
    metric: str = "top1_prob",
) -> jax.Array:
    """Compute DSpark per-step draft acceptance confidences from logits `(..., V)` -> `(...) float32`.

    Crucially, confidence at step `j` reads ONLY `draft_logits[..., j, :]` (determined by context
    and `d_{0..j-1}`) and NEVER inspects the sampled token `d_j`. Conditioning verify trimming on
    `draft_logits` therefore leaves `q_j(d_j)` completely unbiased at every untrimmed step!

    Args:
        draft_logits: `(B, K, V)` or `(B, V)` unsharded or TP-vocab-sharded draft logits.
        temps:        Optional scalar or `(B,)` sampling temperatures. Greedy steps (`temps is None`
                      or `temps <= 1e-5`) evaluate calibrated logits at `T_eff = 1.0`; stochastic
                      steps evaluate temperature-scaled `draft_logits / T_eff`.
        axis_name:    Optional collective axis (e.g. `"tp"`) when `V` is sharded across TP chips.
        metric:       `"top1_prob"` (`max(softmax(logits / T_eff))`, default) or `"top2_margin"`
                      (`p_top1 - p_top2`, supported on unsharded logits).

    Returns:
        `draft_conf`: `float32` tensor of shape `draft_logits.shape[:-1]` (`(B, 7)` for 7-step DSpark)
        with values strictly in `[0.0, 1.0]`.
    """
    if draft_logits.ndim < 2:
        raise ValueError(
            f"Expected >=2D draft_logits `(..., V)`, got shape {draft_logits.shape}"
        )
    if metric not in ("top1_prob", "top2_margin"):
        raise ValueError(f"Unsupported confidence metric={metric!r}; expected 'top1_prob' or 'top2_margin'")

    logits_f32 = draft_logits.astype(jnp.float32)
    if temps is not None:
        t_arr = jnp.asarray(temps, dtype=jnp.float32)
        is_greedy = t_arr <= jnp.float32(1e-5)
        t_eff = jnp.where(is_greedy, jnp.float32(1.0), jnp.clip(t_arr, 0.05, 100.0))
        while t_eff.ndim < logits_f32.ndim:
            t_eff = t_eff[..., None]
        scaled = logits_f32 / t_eff
    else:
        scaled = logits_f32

    valid_v = jnp.isfinite(scaled) & (scaled > jnp.float32(NEG_INF * 0.5))
    masked = jnp.where(valid_v, scaled, jnp.float32(NEG_INF))
    axis_size = _resolve_axis_size(axis_name)

    m_loc = jnp.max(masked, axis=-1)
    any_loc = jnp.any(valid_v, axis=-1)
    if axis_size > 1:
        assert axis_name is not None
        m_glob = jax.lax.pmax(m_loc, axis_name=axis_name)
        any_valid = jax.lax.pmax(any_loc.astype(jnp.int32), axis_name=axis_name).astype(jnp.bool_)
    else:
        m_glob = m_loc
        any_valid = any_loc

    safe_m = jnp.where(any_valid, m_glob, jnp.float32(0.0))
    exp_loc = jnp.where(
        valid_v,
        jnp.exp2((masked - safe_m[..., None]) * jnp.float32(LOG2E)),
        jnp.float32(0.0),
    )
    z_loc = jnp.sum(exp_loc, axis=-1)
    z_glob = jax.lax.psum(z_loc, axis_name=axis_name) if axis_size > 1 else z_loc
    # Since max_v(masked - m_glob) == 0 => max_v exp_loc == 1.0, max(softmax) == 1.0 / z_glob!
    p_top1 = jnp.where(
        any_valid & (z_glob > jnp.float32(0.0)),
        jnp.float32(1.0) / jnp.maximum(z_glob, jnp.float32(1.0)),
        jnp.float32(0.0),
    )

    if metric == "top1_prob":
        return jnp.clip(p_top1, 0.0, 1.0)

    # metric == "top2_margin": p_(1) - p_(2)
    if axis_size > 1:
        assert axis_name is not None
        k_loc = min(2, masked.shape[-1])
        top2_loc, _ = jax.lax.top_k(masked, k_loc)
        gathered_top = jax.lax.all_gather(top2_loc, axis_name=axis_name, axis=-1, tiled=True)
        top2_vals, _ = jax.lax.top_k(gathered_top, min(2, gathered_top.shape[-1]))
    else:
        top2_vals, _ = jax.lax.top_k(masked, min(2, masked.shape[-1]))

    if top2_vals.shape[-1] < 2:
        return jnp.clip(p_top1, 0.0, 1.0)

    second_val = top2_vals[..., 1]
    second_valid = second_val > jnp.float32(NEG_INF * 0.5)
    p_top2 = jnp.where(
        any_valid & second_valid & (z_glob > jnp.float32(0.0)),
        jnp.exp2((second_val - safe_m) * jnp.float32(LOG2E)) / jnp.maximum(z_glob, jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    return jnp.clip(p_top1 - p_top2, 0.0, 1.0)


def compute_draft_survival(draft_conf: jax.Array) -> jax.Array:
    """Compute running cumulative survival `jnp.cumprod(draft_conf, axis=-1)` in `[0.0, 1.0]`."""
    clean = jnp.where(
        jnp.isfinite(draft_conf),
        jnp.clip(draft_conf.astype(jnp.float32), 0.0, 1.0),
        jnp.float32(0.0),
    )
    return jnp.cumprod(clean, axis=-1)


def build_in_graph_verify_mask(
    valid_batch: jax.Array,
    draft_conf: jax.Array,
    *,
    min_survival: jax.Array | float = 0.0,
    max_drafts: jax.Array | int | None = None,
) -> jax.Array:
    """Build static-shape prefix-monotonic `valid_verify_tok: (B, K + 1) bool` (`(B, 8)` for `K = 7`).

    Invariants:
      1. `valid_verify_tok[b, 0]` (anchor/bonus slot) is ALWAYS `valid_batch[b]`.
      2. Draft slot `j + 1` (`j in 0..K-1`) is valid iff
         `valid_batch[b] & (survival[b, j] >= min_survival) & (j < max_drafts[b])` (prefix-monotonic).
    """
    if draft_conf.ndim != 2:
        raise ValueError(f"Expected 2D (B, K) draft_conf, got shape {draft_conf.shape}")
    bsz, num_drafts = draft_conf.shape
    vb = valid_batch.astype(jnp.bool_)
    if vb.shape != (bsz,):
        raise ValueError(f"Expected valid_batch shape ({bsz},), got {vb.shape}")

    survival = compute_draft_survival(draft_conf)  # (B, K) f32, monotonically non-increasing
    min_s = jnp.asarray(min_survival, dtype=jnp.float32)
    if min_s.ndim == 1 and min_s.shape == (bsz,):
        min_s = min_s[:, None]

    j_idx = jnp.arange(num_drafts, dtype=jnp.int32)[None, :]  # (1, K)
    if max_drafts is None:
        within_max = jnp.ones((bsz, num_drafts), dtype=jnp.bool_)
    else:
        md = jnp.asarray(max_drafts, dtype=jnp.int32)
        if md.ndim == 0:
            within_max = j_idx < md
        elif md.shape == (bsz,):
            within_max = j_idx < md[:, None]
        else:
            raise ValueError(f"Expected scalar or ({bsz},) max_drafts, got shape {md.shape}")

    raw_draft_valid = vb[:, None] & (survival >= min_s) & within_max
    # Enforce strict prefix monotonicity even if caller supplied per-position min_survival
    draft_valid = jnp.cumprod(raw_draft_valid.astype(jnp.int32), axis=-1).astype(jnp.bool_)
    return jnp.concatenate([vb[:, None], draft_valid], axis=-1)


def apply_trimmed_verify_rejection(
    matches: jax.Array,
    valid_verify_tok: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Force trimmed draft slots `~valid_verify_tok[:, j+1]` to `matches[:, j] = False`.

    Returns:
        `(gated_matches, n_accepts)` where:
          - `gated_matches`: `(B, K) bool` with trimmed slots unconditionally rejected.
          - `n_accepts`:     `(B,) int32` in `[1 .. K + 1]` (`1 + accepted_drafts` for valid batch
                             rows, `1` for padded rows, matching `live_tpu_v3_runner.py`), stopping
                             cleanly at or before the first trimmed slot `t_first` so neither
                             replacement sampling (`index = n_accepts - 1 < t_first`) nor KV/conv
                             scatter (`j < n_accepts <= t_first`) ever reads a trimmed slot!
    """
    if matches.ndim != 2:
        raise ValueError(f"Expected 2D (B, K) matches, got shape {matches.shape}")
    bsz, num_drafts = matches.shape
    if valid_verify_tok.shape != (bsz, num_drafts + 1):
        raise ValueError(
            f"Expected valid_verify_tok shape ({bsz}, {num_drafts + 1}), got {valid_verify_tok.shape}"
        )

    vvt = valid_verify_tok.astype(jnp.bool_)
    valid_batch = vvt[:, 0]
    gated_matches = matches.astype(jnp.bool_) & valid_batch[:, None] & vvt[:, 1:]
    prefix_ok = jnp.cumprod(gated_matches.astype(jnp.int32), axis=-1).astype(jnp.bool_)
    accepted_drafts = jnp.sum(prefix_ok.astype(jnp.int32), axis=-1)  # (B,) in [0..K]
    n_accepts = jnp.where(valid_batch, jnp.int32(1) + accepted_drafts, jnp.int32(1))
    return gated_matches, n_accepts


def is_residual_rejection_v3(
    accepted_drafts: jax.Array,
    valid_verify_tok: jax.Array,
) -> jax.Array:
    """Return `(B,) bool`: `True` iff stop at `accepted_drafts` was a genuine verified rejection.

    In stochastic Leviathan verification:
      - If `accepted_drafts < K` AND `valid_verify_tok[b, accepted_drafts + 1]` is `True`, draft
        `d_k` was tested against `p_k` and rejected -> sample replacement from `max(0, p_k - q_k)`.
      - Otherwise (`accepted_drafts == K`, OR slot `accepted_drafts + 1` was trimmed so `d_k` was
        accepted with probability 0 before verification), zero mass at position `k` was emitted via
        draft acceptance -> sample replacement/bonus token directly from `p_k`!
    """
    bsz, q_len = valid_verify_tok.shape
    num_drafts = q_len - 1
    if accepted_drafts.shape != (bsz,):
        raise ValueError(f"Expected ({bsz},) accepted_drafts, got {accepted_drafts.shape}")
    b_idx = jnp.arange(bsz, dtype=jnp.int32)
    next_slot = jnp.minimum(accepted_drafts + jnp.int32(1), jnp.int32(num_drafts))
    slot_was_verified = valid_verify_tok.astype(jnp.bool_)[b_idx, next_slot]
    return (accepted_drafts < jnp.int32(num_drafts)) & slot_was_verified & valid_verify_tok[:, 0]


def verify_greedy_trimmed_v3(
    greedy_target_ids: jax.Array,
    draft_ids: jax.Array,
    valid_verify_tok: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Lossless greedy verification with trimmed tail protection.

    Even when `greedy_target_ids[:, t_first:]` contains arbitrary garbage at trimmed slots,
    `n_accepts <= t_first` ensures `accepted_drafts = n_accepts - 1 < t_first`, so emitted tokens
    `[draft_ids[:, :accepted_drafts], greedy_target_ids[b, accepted_drafts]]` read ONLY untrimmed,
    exact target slots!

    Returns:
        `(emitted_ids, n_accepts, gated_matches)` of shapes `((B, K + 1), (B,), (B, K))`.
    """
    bsz, num_drafts = draft_ids.shape
    if greedy_target_ids.shape != (bsz, num_drafts + 1):
        raise ValueError(
            f"Expected greedy_target_ids shape ({bsz}, {num_drafts + 1}), got {greedy_target_ids.shape}"
        )
    raw_matches = greedy_target_ids[:, :num_drafts] == draft_ids
    gated_matches, n_accepts = apply_trimmed_verify_rejection(raw_matches, valid_verify_tok)
    accepted_drafts = jnp.where(valid_verify_tok[:, 0], n_accepts - jnp.int32(1), jnp.int32(0))
    b_idx = jnp.arange(bsz, dtype=jnp.int32)
    replacement_tok = greedy_target_ids[b_idx, accepted_drafts]
    emitted = jnp.concatenate(
        [draft_ids.astype(jnp.int32), jnp.zeros((bsz, 1), dtype=jnp.int32)],
        axis=-1,
    )
    emitted = emitted.at[b_idx, accepted_drafts].set(replacement_tok.astype(jnp.int32))
    return emitted, n_accepts, gated_matches


def verify_gumbel_trimmed_v3(
    target_logits: jax.Array,
    draft_ids: jax.Array,
    q_draft_probs: jax.Array,
    q_probs: jax.Array,
    valid_verify_tok: jax.Array,
    *,
    temps: jax.Array,
    rng_key: jax.Array,
    greedy_target_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Lossless Gumbel-max + Leviathan stochastic verification with trimmed tail protection.

    Uses `apply_trimmed_verify_rejection` + `is_residual_rejection_v3` so:
      1. Trimmed tail slots (`~valid_verify_tok[:, j+1]`, where MoE was skipped and `target_logits`
         at slots `>= t_first` may be arbitrary/corrupted) NEVER affect `n_accepts` or `emitted_ids`.
      2. Genuine rejections sample from `max(0, p_k - q_k)` via Gumbel-max, while stops caused by
         trimming sample directly from `p_k` via Gumbel-max — yielding exact 0-TVD target marginals!

    Returns:
        `(emitted_ids, n_accepts, gated_matches)` of shapes `((B, K + 1), (B,), (B, K))`.
    """
    bsz, num_drafts = draft_ids.shape
    vocab_size = target_logits.shape[-1]
    if target_logits.shape != (bsz, num_drafts + 1, vocab_size):
        raise ValueError(
            f"Expected target_logits shape ({bsz}, {num_drafts + 1}, {vocab_size}), got {target_logits.shape}"
        )
    if q_probs.shape != (bsz, num_drafts, vocab_size):
        raise ValueError(
            f"Expected q_probs shape ({bsz}, {num_drafts}, {vocab_size}), got {q_probs.shape}"
        )
    if q_draft_probs.shape != (bsz, num_drafts):
        raise ValueError(
            f"Expected q_draft_probs shape ({bsz}, {num_drafts}), got {q_draft_probs.shape}"
        )

    b_idx = jnp.arange(bsz, dtype=jnp.int32)
    j_idx = jnp.arange(num_drafts, dtype=jnp.int32)[None, :]
    t_arr = jnp.asarray(temps, dtype=jnp.float32)
    is_greedy = t_arr <= jnp.float32(1e-5)
    safe_t = jnp.where(is_greedy, jnp.float32(1.0), t_arr)[:, None, None]

    # Sanitize non-finite entries in trimmed target_logits slots so softmax never propagates NaN
    logits_f32 = target_logits.astype(jnp.float32)
    valid_v = jnp.isfinite(logits_f32) & (logits_f32 > jnp.float32(NEG_INF * 0.5))
    scaled = jnp.where(valid_v, logits_f32 / safe_t, jnp.float32(NEG_INF))
    any_v = jnp.any(valid_v, axis=-1, keepdims=True)
    m_max = jnp.where(any_v, jnp.max(scaled, axis=-1, keepdims=True), jnp.float32(0.0))
    exp_v = jnp.where(valid_v, jnp.exp2((scaled - m_max) * jnp.float32(LOG2E)), jnp.float32(0.0))
    p_all = exp_v / jnp.maximum(jnp.sum(exp_v, axis=-1, keepdims=True), jnp.float32(1e-12))

    if greedy_target_ids is None:
        greedy_ids = jnp.argmax(
            jnp.where(valid_v, logits_f32, jnp.float32(NEG_INF)),
            axis=-1,
        ).astype(jnp.int32)
    else:
        greedy_ids = greedy_target_ids.astype(jnp.int32)

    safe_draft = jnp.clip(draft_ids, 0, vocab_size - 1)
    p_draft = p_all[b_idx[:, None], j_idx, safe_draft]
    acc_prob = jnp.minimum(jnp.float32(1.0), p_draft / jnp.maximum(q_draft_probs.astype(jnp.float32), jnp.float32(1e-12)))

    k_acc, k_res = jax.random.split(rng_key, 2)
    u_acc = jax.random.uniform(k_acc, (bsz, num_drafts), dtype=jnp.float32)
    matches_stoch = u_acc < acc_prob
    matches_greedy = greedy_ids[:, :num_drafts] == draft_ids
    raw_matches = jnp.where(is_greedy[:, None], matches_greedy, matches_stoch)

    gated_matches, n_accepts = apply_trimmed_verify_rejection(raw_matches, valid_verify_tok)
    accepted_drafts = jnp.where(valid_verify_tok[:, 0], n_accepts - jnp.int32(1), jnp.int32(0))

    use_residual = is_residual_rejection_v3(accepted_drafts, valid_verify_tok)
    p_k = p_all[b_idx, accepted_drafts, :]
    q_k = q_probs[b_idx, jnp.minimum(accepted_drafts, num_drafts - 1), :].astype(jnp.float32)
    p_res = jnp.where(use_residual[:, None], jnp.maximum(jnp.float32(0.0), p_k - q_k), p_k)
    res_mass = jnp.sum(p_res, axis=-1, keepdims=True)
    p_final = jnp.where(res_mass > jnp.float32(1e-12), p_res, p_k)

    u_res = jax.random.uniform(
        k_res,
        p_final.shape,
        dtype=jnp.float32,
        minval=1e-7,
        maxval=1.0 - 1e-7,
    )
    gumbel = -jnp.log(-jnp.log(u_res))
    scores = jnp.where(
        p_final > jnp.float32(0.0),
        jnp.log(jnp.maximum(p_final, jnp.float32(1e-30))) + gumbel,
        jnp.float32(NEG_INF),
    )
    sampled_tok = jnp.argmax(scores, axis=-1).astype(jnp.int32)
    final_tok = jnp.where(is_greedy, greedy_ids[b_idx, accepted_drafts], sampled_tok)

    emitted = jnp.concatenate(
        [draft_ids.astype(jnp.int32), jnp.zeros((bsz, 1), dtype=jnp.int32)],
        axis=-1,
    )
    emitted = emitted.at[b_idx, accepted_drafts].set(final_tok)
    return emitted, n_accepts, gated_matches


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
