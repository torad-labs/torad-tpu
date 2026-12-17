# cython: annotation_typing=False
"""Quest + HiSparse + DuoAttention sparse Far-page selection for v3 global attention layers.

Quest (MIT Han Lab, ICML 2024) picks the pages a query actually attends to *before*
streaming them from HBM, using only per-page channel-wise bounding boxes (`AABB` min/max)
of the keys. HiSparse (LMSYS + Alibaba Tair, 2026) exploits high temporal top-k overlap
(80-90% across adjacent decode steps) to maintain sticky hot-page working sets while
keeping critical retrieval layers and short contexts (`L < 65,536`) exact/dense.
DuoAttention (ICLR 2025) pre-classifies each attention head as *retrieval* (needs far
pages) or *streaming* (needs only attention sinks + the local window).

Key algebraic identity for TPU v5p MXU lowering:
For every coordinate `d` with `k_lo[d] <= k_hi[d]`:

    max(q_d * k_lo[d], q_d * k_hi[d]) = max(q_d, 0) * k_hi[d] + min(q_d, 0) * k_lo[d]

Summing over `d` turns the 5D elementwise broadcast `(B, H, Q*G, P, D)` into a single
MXU-friendly batched matmul `[q_pos, q_neg] @ [k_hi, k_lo]^T` with inner dimension `2*D`
(`256 = 2` v5p MXU tiles), eliminating ~128x temporary activation memory and executing
with zero Python loops and zero NaNs on masked/unfilled pages.

Public API
----------
Bounds lifecycle:
    `alloc_quest_page_bounds_v3` -> `QuestPageBoundsV3` pytree
    `compute_page_k_bounds_v3`   -> exact (k_min, k_max) for one page (float or quantized input)
    `update_quest_page_bounds_scatter_v3` -> running min/max scatter as tokens are written
    `dequantize_kv_pages_v3`     -> v3 page dequant (int8 / int4 / bf16 native)

Selection & HiSparse / Critical-Layer Bypass:
    `score_quest_far_pages_v3`              -> MXU-vectorized AABB upper bound per (B, H, P)
    `select_quest_topk_block_tables_v3`     -> (B, K_eff) or (B, H, K_eff) block tables
    `compute_page_jaccard_overlap_v3`       -> vectorized temporal Jaccard overlap on page tables
    `build_hisparse_hot_page_mask_v3`       -> vectorized sticky hot-page membership mask
    `select_hisparse_quest_block_tables_v3` -> JAX-traceable HiSparse + critical-layer dense bypass
    `effective_far_pages_v3`                -> DuoAttention clamp of num_far_pages
    `calibrate_duo_attention_heads_v3`      -> retrieval/streaming head masks from calibration

Reference:
    `quest_sparse_far_attention_ref_v3` -> exact softmax attention over selected pages
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from torad_tpu.kernels.defaults import HEAD_DIM, KV_HEADS_PER_CHIP

QUEST_SINK_SCORE = jnp.float32(1e30)
QUEST_NEG_INF = jnp.float32(-1e30)
NEGATIVE_INF_F32 = -1e30
POSITIVE_INF_F32 = 1e30
DEFAULT_MIN_SPARSE_PAGES = 64  # 64 * 1024 = 65,536 tokens

__all__ = [
    "DEFAULT_MIN_SPARSE_PAGES",
    "DuoAttentionCalibrationV3",
    "NEGATIVE_INF_F32",
    "POSITIVE_INF_F32",
    "QUEST_NEG_INF",
    "QUEST_SINK_SCORE",
    "QuestPageBoundsV3",
    "alloc_quest_page_bounds_v3",
    "build_hisparse_hot_page_mask_v3",
    "calibrate_duo_attention_heads_v3",
    "compute_page_jaccard_overlap_v3",
    "compute_page_k_bounds_v3",
    "dequantize_kv_pages_v3",
    "effective_far_pages_v3",
    "quest_sparse_far_attention_ref_v3",
    "score_quest_far_pages_v3",
    "select_hisparse_quest_block_tables_v3",
    "select_quest_topk_block_tables_v3",
    "update_quest_page_bounds_scatter_v3",
]


class QuestPageBoundsV3(NamedTuple):
    """Per-page key bounding boxes, one entry per global layer.

    Attributes:
        k_min: `(num_global_layers, page_pool_size, num_kv_heads, head_dim)`, typically
            `bfloat16`. `+inf` in every coordinate marks a never-written page.
        k_max: same shape as `k_min`; `-inf` marks a never-written page.
    """

    k_min: jax.Array
    k_max: jax.Array


class DuoAttentionCalibrationV3(NamedTuple):
    """Result of offline DuoAttention head calibration."""

    far_mass: jax.Array  # (num_heads,) float32 — mean attention mass outside sink+near window
    retrieval_mask: jax.Array  # (num_heads,) bool — True = retrieval head (keep Far pages)
    streaming_mask: jax.Array  # (num_heads,) bool — True = streaming head (sink+near only)


# ---------------------------------------------------------------------------
# Bounds lifecycle
# ---------------------------------------------------------------------------
def alloc_quest_page_bounds_v3(
    num_global_layers: int,
    page_pool_size: int,
    num_kv_heads: int = KV_HEADS_PER_CHIP,
    head_dim: int = HEAD_DIM,
    dtype: DTypeLike = jnp.bfloat16,
) -> QuestPageBoundsV3:
    """Allocate empty bounds (`+inf`/`-inf`) with `num_global_layers` slots."""
    k_min = jnp.full((num_global_layers, page_pool_size, num_kv_heads, head_dim), jnp.inf, dtype=dtype)
    k_max = jnp.full((num_global_layers, page_pool_size, num_kv_heads, head_dim), -jnp.inf, dtype=dtype)
    return QuestPageBoundsV3(k_min=k_min, k_max=k_max)


def _page_token_scales(scales: jax.Array, values_shape: tuple[int, ...]) -> jax.Array:
    """Per-token f32 scales `(..., P)` for page values `(..., P, D)`.

    The layout is read from how `scales` lines up with the values, never from a dimension's size:
    per-token scales are exactly `values_shape[:-1]`; the v3 aligned layout `(..., R, P)` has one
    extra row axis before `P` and keeps the active scale in row 0.
    """
    lead, p_len = tuple(values_shape[:-2]), values_shape[-2]
    if tuple(scales.shape) == tuple(values_shape[:-1]):
        return scales.astype(jnp.float32)
    if (
        scales.ndim == len(values_shape)
        and tuple(scales.shape[:-2]) == lead
        and scales.shape[-2] * scales.shape[-1] == p_len
    ):
        return scales.reshape(*lead, p_len).astype(jnp.float32)
    if scales.ndim == len(values_shape) and tuple(scales.shape[:-2]) == lead and scales.shape[-1] == p_len:
        return scales[..., 0, :].astype(jnp.float32)
    raise ValueError(
        f"Scales {tuple(scales.shape)} fit neither per-token {tuple(values_shape[:-1])} "
        f"nor row-aligned (..., R, {p_len}) for values {tuple(values_shape)}"
    )


def dequantize_kv_pages_v3(k_q: jax.Array, k_scales: jax.Array | None = None) -> jax.Array:
    """Dequantize v3 pages `(..., P, D)` to f32: `int8`/`int4` -> `k_q * k_scale`, float dtypes passthrough.

    `k_scales` is per-token `(..., P)` or v3 row-aligned `(..., R, P)` (row 0 active).
    """
    if jnp.issubdtype(k_q.dtype, jnp.floating):
        return k_q.astype(jnp.float32)
    if k_scales is None:
        raise ValueError("Integer-quantized pages require k_scales")
    sc = _page_token_scales(k_scales, tuple(k_q.shape))
    return k_q.astype(jnp.float32) * sc[..., None]


def compute_page_k_bounds_v3(
    k_page: jax.Array,
    k_scales: jax.Array | None = None,
    *,
    dtype: DTypeLike = jnp.bfloat16,
) -> tuple[jax.Array, jax.Array]:
    """Exact bounding box for one page of keys.

    Args:
        k_page: `(num_pages, num_kv_heads, page_size, head_dim)` keys in ANY coordinate
            basis (RoPE or FWHT-rotated), either float or integer-quantized.
        k_scales: per-token scales for integer `k_page`, `(num_pages, num_kv_heads, page_size)`
            or v3 8-row aligned `(num_pages, num_kv_heads, 8, page_size)`; f32/bf16 row 0 is active.
        dtype: stored dtype of the returned bounds (`bfloat16` in production).

    Returns:
        `(k_min, k_max)`, each `(num_pages, num_kv_heads, head_dim)`.
    """
    k = dequantize_kv_pages_v3(k_page, k_scales)
    k_min = jnp.min(k, axis=-2)
    k_max = jnp.max(k, axis=-2)
    return k_min.astype(dtype), k_max.astype(dtype)


def update_quest_page_bounds_scatter_v3(
    bounds: QuestPageBoundsV3,
    layer_idx,
    k_new: jax.Array,
    write_phys: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    k_scale: jax.Array | None = None,
) -> QuestPageBoundsV3:
    """Merge newly written tokens into the running bounds (associative min/max scatter).

    Args:
        bounds: current bounds (pytree); a single global layer is updated in place.
        layer_idx: global layer index into `bounds.k_min[layer_idx]`.
        k_new: `(..., num_kv_heads, head_dim)` keys (float, or integer when `k_scale` given).
        write_phys: `(...)` int32 physical page id per token; `<= 0` is the dummy page and is ignored.
        valid_mask: optional `(...)` bool; False tokens are ignored.
        k_scale: optional per-token scale, shape exactly `k_new.shape[:-1]` (one per token and head).

    Notes:
        Running min/max accumulates from `+inf`/`-inf`. Callers that recycle a physical page
        must reset its row to `+inf`/`-inf` themselves (pages are pool slots; the pool manager
        owns lifetime). Dummy page `0`, out-of-range page IDs, non-finite keys, and masked
        tokens never touch the bounds.
    """
    if k_scale is None:
        k = k_new.astype(jnp.float32)
    elif tuple(k_scale.shape) == tuple(k_new.shape[:-1]):
        k = k_new.astype(jnp.float32) * k_scale.astype(jnp.float32)[..., None]
    else:
        raise ValueError(f"k_scale {tuple(k_scale.shape)} must be per-token {tuple(k_new.shape[:-1])}")
    flat = k.reshape(-1, k.shape[-2], k.shape[-1])
    phys = jnp.reshape(jnp.asarray(write_phys, dtype=jnp.int32), -1)
    pool_sz = int(bounds.k_min.shape[1])
    valid = jnp.ones(phys.shape, dtype=bool) if valid_mask is None else jnp.reshape(valid_mask, -1).astype(bool)
    valid = valid & (phys > 0) & (phys < pool_sz)
    valid_elem = valid[:, None, None] & jnp.isfinite(flat)
    safe_phys = jnp.where(valid, phys, jnp.int32(pool_sz))
    kmin_tok = jnp.where(valid_elem, flat, jnp.float32(jnp.inf))
    kmax_tok = jnp.where(valid_elem, flat, jnp.float32(-jnp.inf))
    cur_min = bounds.k_min[layer_idx].astype(jnp.float32)
    cur_max = bounds.k_max[layer_idx].astype(jnp.float32)
    # .at[].min/.max with mode="drop" safely ignores invalid/dummy entries and collapses duplicate indices.
    new_min = cur_min.at[safe_phys].min(kmin_tok, mode="drop")
    new_max = cur_max.at[safe_phys].max(kmax_tok, mode="drop")
    k_min = bounds.k_min.at[layer_idx].set(new_min.astype(bounds.k_min.dtype))
    k_max = bounds.k_max.at[layer_idx].set(new_max.astype(bounds.k_max.dtype))
    return QuestPageBoundsV3(k_min=k_min, k_max=k_max)


# ---------------------------------------------------------------------------
# GQA-aware MXU-vectorized AABB upper-bound page scorer
# ---------------------------------------------------------------------------
def score_quest_far_pages_v3(
    q: jax.Array,
    k_min: jax.Array,
    k_max: jax.Array,
    block_tables: jax.Array,
    num_far_pages: jax.Array,
    *,
    always_keep_sink_pages: int = 1,
    q_positions: jax.Array | None = None,
    page_size: int = 1024,
    hot_page_mask: jax.Array | None = None,
    hot_page_boost: float = 0.0,
) -> jax.Array:
    """MXU-vectorized Quest AABB upper-bound score per `(batch, kv_head, page)`.

    Args:
        q: `(B, Q_len, H, G, D)` — `G` GQA groups per kv head share each head's score
            (`Q_len * G` queries are max-aggregated, so DSpark verify Q_len=8 is covered).
        k_min, k_max: `(page_pool_size, H, D)` bounds for ONE global layer, any basis
            (RoPE or FWHT), float or bfloat16.
        block_tables: `(B, max_pages)` int32 logical->physical far-page map; `0` = dummy.
        num_far_pages: `(B,)` int — number of valid far pages per sequence.
        always_keep_sink_pages: first this many valid far pages score `+1e30` so they are kept.
        q_positions: optional `(B,)` or `(B, Q_len)` int32 query token positions; when provided,
            any page starting after `min(q_positions[b])` is strictly causally masked to `-1e30`.
        page_size: tokens per KV page (used with `q_positions` causal masking).
        hot_page_mask: optional `(B, max_pages)` or `(B, H, max_pages)` bool mask for HiSparse
            sticky hot pages receiving `hot_page_boost`.
        hot_page_boost: additive score bonus applied to valid pages marked in `hot_page_mask`.

    Returns:
        `(B, H, max_pages)` float32 with zero NaNs. `-1e30` marks invalid, unfilled, dummy, or
        causally future pages; sink pages score `+1e30`. Score is
        `max_{q} sum_d max(q_d*kmin_d, q_d*kmax_d)` — an exact upper bound on the max true logit.
    """
    bsz, q_len, h_kv, groups, head_dim = q.shape
    max_pages = block_tables.shape[1]
    page_pool = k_min.shape[0]

    # (B, H, Q*G, D); sanitize non-finite padded query lanes so 0 * inf / NaN cannot propagate.
    q32 = q.transpose(0, 2, 1, 3, 4).reshape(bsz, h_kv, q_len * groups, head_dim).astype(jnp.float32)
    q32 = jnp.where(jnp.isfinite(q32), q32, jnp.float32(0.0))

    phys = jnp.clip(block_tables.astype(jnp.int32), 0, page_pool - 1)
    kmin_raw = k_min[phys].transpose(0, 2, 1, 3).astype(jnp.float32)  # (B, H, P, D)
    kmax_raw = k_max[phys].transpose(0, 2, 1, 3).astype(jnp.float32)

    # Unfilled (+inf/-inf), NaN, or inverted bounds never produce NaNs and are masked out below.
    bounds_valid = jnp.all(
        jnp.isfinite(kmin_raw) & jnp.isfinite(kmax_raw) & (kmin_raw <= kmax_raw),
        axis=-1,
    )  # (B, H, P)
    kmin_safe = jnp.where(jnp.isfinite(kmin_raw), kmin_raw, jnp.float32(0.0))
    kmax_safe = jnp.where(jnp.isfinite(kmax_raw), kmax_raw, jnp.float32(0.0))
    k_lo = jnp.minimum(kmin_safe, kmax_safe)
    k_hi = jnp.maximum(kmin_safe, kmax_safe)

    # Exact AABB upper bound via MXU matmul (eliminates 5D (B, H, Q*G, P, D) broadcast tensor):
    #   sum_d max(q_d * k_lo_d, q_d * k_hi_d) = sum_d (q_pos_d * k_hi_d + q_neg_d * k_lo_d)
    q_pos = jnp.maximum(q32, jnp.float32(0.0))
    q_neg = jnp.minimum(q32, jnp.float32(0.0))
    q_cat = jnp.concatenate([q_pos, q_neg], axis=-1)  # (B, H, Q*G, 2*D)
    k_cat = jnp.concatenate([k_hi, k_lo], axis=-1)    # (B, H, P, 2*D)
    ub = jnp.einsum(
        "bhgd,bhpd->bhgp",
        q_cat,
        k_cat,
        precision=jax.lax.Precision.HIGHEST,
    )
    ub = jnp.max(ub, axis=2)  # (B, H, P)

    if hot_page_mask is not None and hot_page_boost != 0.0:
        hm = jnp.asarray(hot_page_mask, dtype=bool)
        if hm.ndim == 2:
            hm = hm[:, None, :]
        ub = ub + jnp.where(hm, jnp.float32(hot_page_boost), jnp.float32(0.0))

    page_idx = jnp.arange(max_pages, dtype=jnp.int32)[None, :]
    n_far = jnp.clip(num_far_pages.astype(jnp.int32), 0, max_pages)[:, None]
    in_far = page_idx < n_far  # (B, P)

    if q_positions is not None:
        q_pos_arr = jnp.asarray(q_positions, dtype=jnp.int32)
        q_min = jnp.min(q_pos_arr, axis=-1) if q_pos_arr.ndim >= 2 else q_pos_arr
        causal_ok = (page_idx * jnp.int32(page_size)) <= q_min[:, None]
        in_far = in_far & causal_ok

    valid_bhp = (in_far & (block_tables > 0))[:, None, :] & bounds_valid
    sink_bhp = ((page_idx < jnp.int32(always_keep_sink_pages)) & in_far)[:, None, :] & bounds_valid
    scores = jnp.where(sink_bhp, jnp.float32(QUEST_SINK_SCORE), ub)
    scores = jnp.where(valid_bhp | sink_bhp, scores, jnp.float32(QUEST_NEG_INF))
    return jnp.where(jnp.isfinite(scores), scores, jnp.float32(QUEST_NEG_INF))


def _gather_block_table(block_tables: jax.Array, idx: jax.Array) -> jax.Array:
    """Gather `(B, ..., K)` logical->physical maps with per-head support."""
    if idx.ndim == 2:
        return jnp.take_along_axis(block_tables, idx, axis=1)
    bt = jnp.broadcast_to(block_tables[:, None, :], (block_tables.shape[0], idx.shape[1], block_tables.shape[1]))
    return jnp.take_along_axis(bt, idx, axis=2)


def select_quest_topk_block_tables_v3(
    ub_scores: jax.Array,
    block_tables: jax.Array,
    *,
    top_k_pages: int,
    num_far_pages: jax.Array | None = None,
    per_kv_head: bool = False,
    always_keep_sink_pages: int = 1,
    retrieval_head_mask: jax.Array | None = None,
) -> jax.Array:
    """Select the top-K critical far pages and return a compact block table.

    Args:
        ub_scores: `(B, H, max_pages)` from `score_quest_far_pages_v3` (sinks boosted to +1e30).
        block_tables: `(B, max_pages)` int32 logical->physical map (`0` = dummy).
        top_k_pages: requested pages (clamped to `max_pages`).
        num_far_pages: unused for shapes; accepted for call-site symmetry. Reserved.
        per_kv_head: False (default) -> unified across kv heads via max (drops straight into
            `blockspec_far_splitk_pallas`'s `(B, K)` block table with zero kernel changes);
            True -> `(B, H, K)` per head.
        always_keep_sink_pages: pages `< this` are always kept first.
        retrieval_head_mask: optional `(H,)` bool — False = streaming head. When ALL heads are
            streaming, `effective` pages clamp to `always_keep_sink_pages` and the remaining
            entries are the dummy page `0` (pair with `effective_far_pages_v3`).
        Sink pages get score +1e30 so they survive `top_k`; selected pages are returned in
        ascending page order. Invalid, unfilled, causally masked, or dummy selections
        materialize cleanly as page `0`.
    """
    _ = num_far_pages  # scores already encode validity; kept for signature symmetry
    bsz, h_kv, max_pages = ub_scores.shape
    _ = (bsz, h_kv)
    k = max(1, min(int(top_k_pages), max_pages))
    per_head = per_kv_head

    clean_scores = jnp.where(jnp.isfinite(ub_scores), ub_scores, jnp.float32(QUEST_NEG_INF))
    s = clean_scores if per_head else jnp.max(clean_scores, axis=1)  # (B[, H], P)

    # Effective pages per row: retrieval heads get K, streaming heads keep only sinks.
    if retrieval_head_mask is not None:
        if per_head:
            eff = jnp.where(retrieval_head_mask, k, always_keep_sink_pages)  # (H,)
        else:
            eff = jnp.where(jnp.any(retrieval_head_mask), k, always_keep_sink_pages)  # scalar
    else:
        eff = jnp.int32(k)

    vals, idx = jax.lax.top_k(s, k)  # score order, (B[, H], K)
    phys = _gather_block_table(block_tables, idx)

    rank = jnp.arange(k, dtype=jnp.int32)
    keep = (rank < eff[..., None]) if (per_head and retrieval_head_mask is not None) else (rank < eff)
    valid_score = vals > (jnp.float32(QUEST_NEG_INF) * jnp.float32(0.5))
    valid_sel = keep & (phys > 0) & valid_score
    phys = jnp.where(valid_sel, phys, jnp.int32(0))

    # Stable ascending page order for all kept valid pages first, followed by trailing 0 pads.
    sort_key = jnp.where(valid_sel, idx, idx + jnp.int32(max_pages + 1))
    order = jnp.argsort(sort_key, axis=-1)
    phys = jnp.take_along_axis(phys, order, axis=-1)
    return jnp.where(phys > 0, phys, jnp.int32(0))


def compute_page_jaccard_overlap_v3(
    prev_block_tables: jax.Array,
    curr_block_tables: jax.Array,
) -> jax.Array:
    """Vectorized JAX-traceable Jaccard overlap `|A ∩ B| / |A ∪ B|` across `(..., K)` page tables.

    Ignores dummy/padded entries (`<= 0`) and deduplicates repeated positive page IDs with zero
    Python loops and zero NaNs (returns `0.0` when both sets are empty).
    """
    prev = jnp.asarray(prev_block_tables, dtype=jnp.int32)
    curr = jnp.asarray(curr_block_tables, dtype=jnp.int32)
    k_prev = prev.shape[-1]
    k_curr = curr.shape[-1]

    # Self-dedup masks so even repeated physical IDs compute exact set cardinality.
    prev_idx = jnp.arange(k_prev, dtype=jnp.int32)
    curr_idx = jnp.arange(k_curr, dtype=jnp.int32)
    prev_first = (jnp.argmax(prev[..., :, None] == prev[..., None, :], axis=-1) == prev_idx) & (prev > 0)
    curr_first = (jnp.argmax(curr[..., :, None] == curr[..., None, :], axis=-1) == curr_idx) & (curr > 0)

    in_curr = jnp.any((prev[..., :, None] == curr[..., None, :]) & (curr[..., None, :] > 0), axis=-1)
    inter = jnp.sum(prev_first & in_curr, axis=-1).astype(jnp.float32)
    n_prev = jnp.sum(prev_first, axis=-1).astype(jnp.float32)
    n_curr = jnp.sum(curr_first, axis=-1).astype(jnp.float32)
    union = n_prev + n_curr - inter
    return jnp.where(union > 0.0, inter / jnp.maximum(union, jnp.float32(1.0)), jnp.float32(0.0))


def build_hisparse_hot_page_mask_v3(
    block_tables: jax.Array,
    sticky_hot_pages: jax.Array,
) -> jax.Array:
    """Vectorized `(B, max_pages)` bool mask of physical pages present in `sticky_hot_pages`."""
    bt = jnp.asarray(block_tables, dtype=jnp.int32)
    hot = jnp.asarray(sticky_hot_pages, dtype=jnp.int32)
    if hot.ndim == 1:
        hot = jnp.broadcast_to(hot[None, :], (bt.shape[0], hot.shape[0]))
    match = (bt[:, :, None] == hot[:, None, :]) & (bt[:, :, None] > 0) & (hot[:, None, :] > 0)
    return jnp.any(match, axis=-1)


def select_hisparse_quest_block_tables_v3(
    q: jax.Array,
    k_min: jax.Array,
    k_max: jax.Array,
    block_tables: jax.Array,
    num_far_pages: jax.Array,
    *,
    top_k_pages: int,
    q_positions: jax.Array | None = None,
    page_size: int = 1024,
    always_keep_sink_pages: int = 1,
    min_sparse_pages: int = DEFAULT_MIN_SPARSE_PAGES,
    is_critical_layer: bool | jax.Array = False,
    layer_idx: int | jax.Array | None = None,
    critical_layer_mask: jax.Array | None = None,
    retrieval_head_mask: jax.Array | None = None,
    sticky_hot_pages: jax.Array | None = None,
    sticky_active: bool | jax.Array = False,
    sticky_hot_boost: float = 1e6,
    preserve_full_width: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """JAX-traceable HiSparse + Quest selector with causal masking & critical-layer dense bypass.

    Executes with zero Python loops and zero NaNs, lowering cleanly to XLA/Pallas:
      * Static `is_critical_layer=True` or `max_pages <= top_k_pages` or `max_pages < min_sparse_pages`
        returns the dense `block_tables` immediately with zero scoring overhead.
      * Traced `is_critical_layer` / `critical_layer_mask[layer_idx]` or per-sequence
        `num_far_pages < min_sparse_pages` (`L < 65,536` by default) bypasses sparse pruning
        dynamically via `jnp.where` when `preserve_full_width=True`, keeping static XLA shapes
        across critical and non-critical layers.
      * When `sticky_hot_pages` and `sticky_active` are supplied, HiSparse sticky hot pages
        receive `sticky_hot_boost` while sink pages (`+1e30`) and masked/unfilled pages (`-1e30`)
        retain strict priority invariants.

    Returns:
        `(selected_block_tables, effective_num_far_pages)` where `selected_block_tables` is
        `(B, max_pages)` if `preserve_full_width=True` (or dense bypass) else `(B, top_k_pages)`,
        and `effective_num_far_pages` is `(B,)` int32.
    """
    bt = jnp.asarray(block_tables, dtype=jnp.int32)
    max_pages = int(bt.shape[1])
    base_nfar = effective_far_pages_v3(
        num_far_pages,
        retrieval_head_mask,
        always_keep_sink_pages=always_keep_sink_pages,
    )
    if q_positions is not None:
        q_pos_arr = jnp.asarray(q_positions, dtype=jnp.int32)
        q_min = jnp.min(q_pos_arr, axis=-1) if q_pos_arr.ndim >= 2 else q_pos_arr
        causal_cap = jnp.maximum(jnp.int32(0), (q_min // jnp.int32(page_size)) + jnp.int32(1))
        base_nfar = jnp.minimum(base_nfar, causal_cap)
    base_nfar = jnp.minimum(base_nfar, jnp.int32(max_pages))
    page_idx = jnp.arange(max_pages, dtype=jnp.int32)[None, :]
    dense_bt = jnp.where((page_idx < base_nfar[:, None]) & (bt > 0), bt, jnp.int32(0))

    static_dense = (
        (isinstance(is_critical_layer, bool) and is_critical_layer)
        or int(top_k_pages) <= 0
        or max_pages <= int(top_k_pages)
        or max_pages < int(min_sparse_pages)
    )
    if static_dense:
        return dense_bt, base_nfar

    crit_flag = jnp.asarray(is_critical_layer, dtype=bool)
    if critical_layer_mask is not None and layer_idx is not None:
        crit_mask = jnp.asarray(critical_layer_mask, dtype=bool)
        crit_flag = crit_flag | crit_mask[jnp.asarray(layer_idx, dtype=jnp.int32)]

    hot_mask: jax.Array | None = None
    if sticky_hot_pages is not None:
        raw_hot = build_hisparse_hot_page_mask_v3(bt, sticky_hot_pages)
        act = jnp.asarray(sticky_active, dtype=bool)
        hot_mask = raw_hot & (act[:, None] if act.ndim == 1 else act)

    ub = score_quest_far_pages_v3(
        q,
        k_min,
        k_max,
        bt,
        base_nfar,
        always_keep_sink_pages=always_keep_sink_pages,
        q_positions=q_positions,
        page_size=page_size,
        hot_page_mask=hot_mask,
        hot_page_boost=(sticky_hot_boost if hot_mask is not None else 0.0),
    )
    k = max(1, min(int(top_k_pages), max_pages))
    sparse_bt = select_quest_topk_block_tables_v3(
        ub,
        bt,
        top_k_pages=k,
        always_keep_sink_pages=always_keep_sink_pages,
        retrieval_head_mask=retrieval_head_mask,
    )
    sparse_nfar = jnp.sum(sparse_bt > 0, axis=-1).astype(jnp.int32)

    if not preserve_full_width:
        return sparse_bt, sparse_nfar

    dense_row = crit_flag | (base_nfar < jnp.int32(min_sparse_pages))
    if dense_row.ndim == 0:
        dense_row = jnp.broadcast_to(dense_row, (bt.shape[0],))
    pad_w = max_pages - k
    sparse_full = jnp.pad(sparse_bt, ((0, 0), (0, pad_w))) if pad_w > 0 else sparse_bt
    out_bt = jnp.where(dense_row[:, None], dense_bt, sparse_full)
    out_nfar = jnp.where(dense_row, base_nfar, sparse_nfar)
    return out_bt, out_nfar


def effective_far_pages_v3(
    num_far_pages: jax.Array,
    retrieval_head_mask: jax.Array | None = None,
    *,
    always_keep_sink_pages: int = 1,
) -> jax.Array:
    """DuoAttention clamp: all-streaming layers keep only the sink page far pages."""
    n = jnp.clip(num_far_pages.astype(jnp.int32), 0, None)
    if retrieval_head_mask is None:
        return n
    all_streaming = ~jnp.any(retrieval_head_mask)
    return jnp.where(all_streaming, jnp.minimum(n, jnp.int32(always_keep_sink_pages)), n)


def calibrate_duo_attention_heads_v3(
    attn_weights_or_qkv,
    *,
    sink_tokens: int = 1024,
    near_tokens: int = 2048,
    threshold: float = 0.5,
) -> DuoAttentionCalibrationV3:
    """Classify retrieval vs streaming heads from calibration attention patterns.

    Accepts either:
      * attention weights: `(B, H, L)`, `(B, H, Q, L)` or `(H, L)` (softmaxed over `L`), or
      * a `(q, k, v)` tuple with `q: (B, Q, H, D)`, `k/v: (B, L, H, D)` token-major
        (as produced by the v3 trunk); scores are computed softmax(`q @ k^T / sqrt(D)`).

    For every head, attention mass on the *far* region `[sink_tokens, L - near_tokens)` is
    measured (mean over batch and query positions). A head is a **retrieval** head when its
    far mass is `>= threshold`, else **streaming**.
    """
    if isinstance(attn_weights_or_qkv, (tuple, list)):
        q, k, _v = attn_weights_or_qkv
        head_dim = q.shape[-1]
        scale = 1.0 / (head_dim**0.5)
        scores = jnp.einsum("bqhd,blhd->bhql", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
        q_len = scores.shape[-2]
        if q_len > 1:  # causal decode/prefill: query i sees keys <= L - q_len + i
            L = scores.shape[-1]
            i = jnp.arange(q_len)[:, None]
            j = jnp.arange(L)[None, :]
            causal = j <= (L - q_len + i)
            scores = jnp.where(causal[None, None, :, :], scores, jnp.float32(NEGATIVE_INF_F32))
        w = jax.nn.softmax(scores, axis=-1)
    else:
        w = jnp.asarray(attn_weights_or_qkv)
        if w.ndim == 2:  # (H, L)
            w = w[None]
        w = w.astype(jnp.float32)

    if w.ndim == 3:  # (B, H, L) -> (B, H, 1, L)
        w = w[:, :, None, :]
    seq_len = w.shape[-1]
    far = jnp.zeros(seq_len, dtype=bool)
    far = far.at[sink_tokens : max(sink_tokens, seq_len - near_tokens)].set(True)
    far_f = far.astype(jnp.float32)
    far_mass = jnp.sum(w * far_f, axis=-1) / jnp.maximum(jnp.sum(w, axis=-1), 1e-6)  # (B, H, Q)
    far_mass = jnp.mean(far_mass, axis=(0, 2))  # (H,)
    retrieval = far_mass >= threshold
    return DuoAttentionCalibrationV3(
        far_mass=far_mass,
        retrieval_mask=retrieval,
        streaming_mask=~retrieval,
    )


# ---------------------------------------------------------------------------
# Reference sparse far attention
# ---------------------------------------------------------------------------
def quest_sparse_far_attention_ref_v3(
    q: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    block_tables: jax.Array,
    num_far_pages: jax.Array,
    k_min: jax.Array,
    k_max: jax.Array,
    *,
    k_scales: jax.Array | None = None,
    v_scales: jax.Array | None = None,
    top_k_pages: int | None = 8,
    always_keep_sink_pages: int = 1,
    per_kv_head: bool = False,
    retrieval_head_mask: jax.Array | None = None,
    scale: float | None = None,
) -> jax.Array:
    """Exact softmax attention over the Quest-selected far pages (reference, not a kernel).

    `k_pages`/`v_pages` are `(num_pages, H, page_size, D)`, float or integer-quantized with
    `k_scales`/`v_scales`. `k_min`/`k_max` are `(page_pool_size, H, D)` bounds *for the same layer*.
    `top_k_pages=None` attends to all valid far pages (full attention baseline).
    Returns `(B, Q_len, H, G, D)` float32 with zero Python loops.
    """
    bsz, q_len, h_kv, groups, head_dim = q.shape
    scale = scale if scale is not None else 1.0 / (head_dim**0.5)
    k = dequantize_kv_pages_v3(k_pages, k_scales)
    v = dequantize_kv_pages_v3(v_pages, v_scales)
    q32 = q.astype(jnp.float32)
    max_pages = int(block_tables.shape[1])

    if top_k_pages is None:
        block_sel = block_tables
        n_far = jnp.clip(num_far_pages.astype(jnp.int32), 0, max_pages)
    else:
        sel_scores = score_quest_far_pages_v3(
            q,
            k_min,
            k_max,
            block_tables,
            num_far_pages,
            always_keep_sink_pages=always_keep_sink_pages,
        )
        block_sel = select_quest_topk_block_tables_v3(
            sel_scores,
            block_tables,
            top_k_pages=top_k_pages,
            per_kv_head=per_kv_head,
            always_keep_sink_pages=always_keep_sink_pages,
            retrieval_head_mask=retrieval_head_mask,
        )
        n_far = jnp.full((bsz,), block_sel.shape[-1], dtype=jnp.int32)

    # Gather selected pages with zero Python loops: (B, H, K*S, D)
    if block_sel.ndim == 2:
        phys = jnp.clip(block_sel, 0, k.shape[0] - 1)  # (B, K)
        k_sel = k[phys].transpose(0, 2, 1, 3, 4).reshape(bsz, h_kv, -1, head_dim)
        v_sel = v[phys].transpose(0, 2, 1, 3, 4).reshape(bsz, h_kv, -1, head_dim)
    else:  # per-head (B, H, K)
        phys = jnp.clip(block_sel, 0, k.shape[0] - 1)
        h_idx = jnp.arange(h_kv, dtype=jnp.int32)[None, :, None]
        k_sel = k[phys, h_idx].reshape(bsz, h_kv, -1, head_dim)
        v_sel = v[phys, h_idx].reshape(bsz, h_kv, -1, head_dim)

    qh = q32.transpose(0, 2, 1, 3, 4).reshape(bsz, h_kv, q_len * groups, head_dim)
    logits = jnp.einsum("bhqd,bhkd->bhqk", qh, k_sel) * scale

    page_size = k.shape[2]
    if top_k_pages is None:
        # Mask invalid far pages in the full path.
        valid_page = jnp.arange(max_pages, dtype=jnp.int32)[None, :] < n_far[:, None]
        valid_tok_mask = jnp.broadcast_to(
            valid_page[:, :, None], (bsz, max_pages, page_size)
        ).reshape(bsz, 1, 1, -1)
    else:
        # Mask trailing dummy page-0 slots emitted when num_far_pages < top_k_pages or streaming-clamped.
        valid_page = block_sel > 0
        if valid_page.ndim == 2:
            valid_tok_mask = jnp.broadcast_to(
                valid_page[:, :, None], (bsz, block_sel.shape[-1], page_size)
            ).reshape(bsz, 1, 1, -1)
        else:
            valid_tok_mask = jnp.broadcast_to(
                valid_page[:, :, :, None], (bsz, h_kv, block_sel.shape[-1], page_size)
            ).reshape(bsz, h_kv, 1, -1)

    logits = jnp.where(valid_tok_mask, logits, jnp.float32(NEGATIVE_INF_F32))
    probs = jnp.where(valid_tok_mask, jax.nn.softmax(logits, axis=-1), jnp.float32(0.0))
    out = jnp.einsum("bhqk,bhkd->bhqd", probs, v_sel)
    return out.reshape(bsz, h_kv, q_len, groups, head_dim).transpose(0, 2, 1, 3, 4)
