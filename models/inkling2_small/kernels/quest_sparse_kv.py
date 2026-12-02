"""Quest + DuoAttention sparse Far-page selection for v3 global attention layers.

Quest (MIT Han Lab, ICML 2024) picks the pages a query actually attends to *before*
streaming them from HBM, using only per-page channel-wise bounding boxes of the keys.
DuoAttention (ICLR 2025) pre-classifies each attention head as *retrieval* (needs far
pages) or *streaming* (needs only attention sinks + the local window), so a layer whose
heads are all streaming needs no Far pages at all.

Key observation for the v3 hybrid KV cache: the Far keys are stored in FWHT-rotated
(or raw RoPE) coordinates. The 128-dim Walsh-Hadamard transform is orthogonal, so for
`k_rot = k @ H` we have `<q, k> = <q @ H, k @ H>` — Quest's exact upper bound can be
evaluated directly in whichever basis the keys are stored, no un-rotation needed:

    ub(q, page) = sum_d max(q_d * k_min[d], q_d * k_max[d])  >=  max_{t in page} <q, k_t>

The bound holds coordinate-wise because `max` distributes over the two cases of the sign
of `q_d`: `max(q*k_min, q*k_max) >= q*k` for every `k` in `[k_min, k_max]`.

Metadata cost: 2 x 2 bytes x head_dim x page (bf16 k_min/k_max) = `8 KiB/page/kv-head`,
i.e. `0.39%` of a 2 MiB INT4 page — the Quest paper's `0.38%` overhead.

Public API
----------
Bounds lifecycle:
    `alloc_quest_page_bounds_v3` -> `QuestPageBoundsV3` pytree
    `compute_page_k_bounds_v3`   -> exact (k_min, k_max) for one page (float or quantized input)
    `update_quest_page_bounds_scatter_v3` -> running min/max scatter as tokens are written
    `dequantize_kv_pages_v3`     -> v3 page dequant (int8 / int4 / bf16 native)

Selection:
    `score_quest_far_pages_v3`       -> Quest upper bound per (batch, kv head, page)
    `select_quest_topk_block_tables_v3` -> (B, K_eff) or (B, H, K_eff) block tables
    `effective_far_pages_v3`         -> DuoAttention clamp of num_far_pages
    `calibrate_duo_attention_heads_v3` -> retrieval/streaming head masks from calibration

Reference:
    `quest_sparse_far_attention_ref_v3` -> exact softmax attention over selected pages
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from models.inkling2_small.spec import HEAD_DIM, KV_HEADS_PER_CHIP

QUEST_SINK_SCORE = jnp.float32(1e30)
QUEST_NEG_INF = jnp.float32(-1e30)
NEGATIVE_INF_F32 = -1e30
POSITIVE_INF_F32 = 1e30

__all__ = [
    "DuoAttentionCalibrationV3",
    "QuestPageBoundsV3",
    "alloc_quest_page_bounds_v3",
    "calibrate_duo_attention_heads_v3",
    "compute_page_k_bounds_v3",
    "dequantize_kv_pages_v3",
    "effective_far_pages_v3",
    "quest_sparse_far_attention_ref_v3",
    "score_quest_far_pages_v3",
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
    dtype: jnp.dtype = jnp.bfloat16,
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
    dtype: jnp.dtype = jnp.bfloat16,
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
        owns lifetime). Dummy page `0` and masked tokens never touch the bounds.
    """
    if k_scale is None:
        k = k_new.astype(jnp.float32)
    elif tuple(k_scale.shape) == tuple(k_new.shape[:-1]):
        k = k_new.astype(jnp.float32) * k_scale.astype(jnp.float32)[..., None]
    else:
        raise ValueError(f"k_scale {tuple(k_scale.shape)} must be per-token {tuple(k_new.shape[:-1])}")
    flat = k.reshape(-1, k.shape[-2], k.shape[-1])
    phys = jnp.reshape(jnp.asarray(write_phys, dtype=jnp.int32), -1)
    valid = jnp.ones(phys.shape, dtype=bool) if valid_mask is None else jnp.reshape(valid_mask, -1).astype(bool)
    valid = valid & (phys > 0)
    kmin_tok = jnp.where(valid[:, None, None], flat, jnp.float32(jnp.inf))
    kmax_tok = jnp.where(valid[:, None, None], flat, jnp.float32(-jnp.inf))
    cur_min = bounds.k_min[layer_idx].astype(jnp.float32)
    cur_max = bounds.k_max[layer_idx].astype(jnp.float32)
    # .at[].min/.max reduces duplicate indices, so tokens sharing a page collapse correctly.
    new_min = cur_min.at[phys].min(kmin_tok)
    new_max = cur_max.at[phys].max(kmax_tok)
    k_min = bounds.k_min.at[layer_idx].set(new_min.astype(bounds.k_min.dtype))
    k_max = bounds.k_max.at[layer_idx].set(new_max.astype(bounds.k_max.dtype))
    return QuestPageBoundsV3(k_min=k_min, k_max=k_max)

# ---------------------------------------------------------------------------
# GQA-aware upper-bound page scorer
# ---------------------------------------------------------------------------
def score_quest_far_pages_v3(
    q: jax.Array,
    k_min: jax.Array,
    k_max: jax.Array,
    block_tables: jax.Array,
    num_far_pages: jax.Array,
    *,
    always_keep_sink_pages: int = 1,
) -> jax.Array:
    """Quest upper-bound score per `(batch, kv_head, page)`.

    Args:
        q: `(B, Q_len, H, G, D)` — `G` GQA groups per kv head share each head's score
            (`Q_len * G` queries are max-aggregated, so DSpark verify Q_len=8 is covered).
        k_min, k_max: `(page_pool_size, H, D)` bounds for ONE global layer, any basis
            (RoPE or FWHT), float or bfloat16.
        block_tables: `(B, max_pages)` int32 logical->physical far-page map; `0` = dummy.
        num_far_pages: `(B,)` int — number of valid far pages per sequence.
        always_keep_sink_pages: first this many pages score `+1e30` so they are always selected.

    Returns:
        `(B, H, max_pages)` float32. `-1e30` marks invalid pages (`p >= num_far_pages[b]`
        or `phys <= 0`); sink pages score `+1e30`. Score is
        `max_{q} sum_d max(q_d*kmin_d, q_d*kmax_d)` — an upper bound on the max true logit.
    """
    bsz, q_len, h_kv, groups, head_dim = q.shape
    max_pages = block_tables.shape[1]
    page_pool = k_min.shape[0]

    # (B, H, Q*G, D)
    q32 = q.transpose(0, 2, 1, 3, 4).reshape(bsz, h_kv, q_len * groups, head_dim).astype(jnp.float32)

    phys = jnp.clip(block_tables, 0, page_pool - 1)
    kmin = k_min[phys].transpose(0, 2, 1, 3).astype(jnp.float32)  # (B, H, P, D)
    kmax = k_max[phys].transpose(0, 2, 1, 3).astype(jnp.float32)
    # A never-written page carries +/-inf bounds; clamp so it scores a finite value and lets
    # the validity mask (not NaN roulette) decide.
    kmin = jnp.where(jnp.isfinite(kmin), kmin, jnp.float32(0.0))
    kmax = jnp.where(jnp.isfinite(kmax), kmax, jnp.float32(0.0))

    # ub[b,h,g,p] = sum_d max(q[b,h,g,d]*kmin[b,h,p,d], q[b,h,g,d]*kmax[b,h,p,d])
    prod_lo = jnp.maximum(
        q32[:, :, :, None, :] * kmin[:, :, None, :, :],
        q32[:, :, :, None, :] * kmax[:, :, None, :, :],
    )
    ub = jnp.sum(prod_lo, axis=-1)  # (B, H, Q*G, P)
    ub = jnp.max(ub, axis=2)  # (B, H, P)

    page_idx = jnp.arange(max_pages, dtype=jnp.int32)[None, :]
    n_far = jnp.clip(num_far_pages.astype(jnp.int32), 0, max_pages)[:, None]
    valid = (page_idx < n_far) & (block_tables > 0)  # (B, P): one row per sequence, shared by its heads
    sink = page_idx < always_keep_sink_pages
    scores = jnp.where(sink[:, None, :], jnp.float32(QUEST_SINK_SCORE), ub)
    scores = jnp.where((valid | sink)[:, None, :], scores, jnp.float32(QUEST_NEG_INF))
    return scores


def _gather_block_table(block_tables, idx):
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
        per_kv_head: False (default) → unified across kv heads via max (drops straight into
            `blockspec_far_splitk_pallas`'s `(B, K)` block table with zero kernel changes);
            True → `(B, H, K)` per head.
        always_keep_sink_pages: pages `< this` are always kept first.
        retrieval_head_mask: optional `(H,)` bool — False = streaming head. When ALL heads are
            streaming, `effective` pages clamp to `always_keep_sink_pages` and the remaining
            entries are the dummy page `0` (pair with `effective_far_pages_v3`).
        Sink pages get score +1e30 so they survive `top_k`; selected pages are returned in
        ascending page order. Invalid/dummy selections materialize as page `0`.
    """
    _ = num_far_pages  # scores already encode validity; kept for signature symmetry
    bsz, h_kv, max_pages = ub_scores.shape
    k = max(1, min(int(top_k_pages), max_pages))
    per_head = per_kv_head

    s = ub_scores if per_head else jnp.max(ub_scores, axis=1)  # (B[, H], P)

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
    valid_sel = keep & (phys > 0)
    phys = jnp.where(valid_sel, phys, jnp.int32(0))

    # Stable ascending page order for all kept valid pages first, followed by trailing 0 pads.
    sort_key = jnp.where(valid_sel, idx, idx + jnp.int32(max_pages + 1))
    order = jnp.argsort(sort_key, axis=-1)
    phys = jnp.take_along_axis(phys, order, axis=-1)
    return jnp.where(phys > 0, phys, jnp.int32(0))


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
    `k_scales`/`v_scales`. `k_min`/`k_max` are `(max_pages, H, D)` bounds *for the same layer*.
    `top_k_pages=None` attends to all valid far pages (full attention baseline).
    Returns `(B, Q_len, H, G, D)` float32.
    """
    bsz, q_len, h_kv, groups, head_dim = q.shape
    scale = scale if scale is not None else 1.0 / (head_dim**0.5)
    k = dequantize_kv_pages_v3(k_pages, k_scales)
    v = dequantize_kv_pages_v3(v_pages, v_scales)
    q32 = q.astype(jnp.float32)

    if top_k_pages is None:
        max_pages = block_tables.shape[1]
        top_k = max_pages
        sel_scores = score_quest_far_pages_v3(
            q, k_min, k_max, block_tables, num_far_pages,
            always_keep_sink_pages=always_keep_sink_pages,
        )
        block_sel = block_tables
        n_far = jnp.clip(num_far_pages.astype(jnp.int32), 0, max_pages)
    else:
        sel_scores = score_quest_far_pages_v3(
            q, k_min, k_max, block_tables, num_far_pages,
            always_keep_sink_pages=always_keep_sink_pages,
        )
        block_sel = select_quest_topk_block_tables_v3(
            sel_scores, block_tables,
            top_k_pages=top_k_pages,
            per_kv_head=per_kv_head,
            always_keep_sink_pages=always_keep_sink_pages,
            retrieval_head_mask=retrieval_head_mask,
        )
        n_far = jnp.full((bsz,), block_sel.shape[1], dtype=jnp.int32)

    # Gather selected pages: (B, K, H, S, D) -> (B, H, K*S, D)
    if block_sel.ndim == 2:
        phys = jnp.clip(block_sel, 0, k.shape[0] - 1)  # (B, K)
        k_sel = k[phys].transpose(0, 2, 1, 3, 4).reshape(bsz, h_kv, -1, head_dim)
        v_sel = v[phys].transpose(0, 2, 1, 3, 4).reshape(bsz, h_kv, -1, head_dim)
    else:  # per-head (B, H, K)
        phys = jnp.clip(block_sel, 0, k.shape[0] - 1)
        k_sel = jnp.stack([k[phys[:, h]] for h in range(h_kv)], axis=1)  # (B,H,K,S,D)
        k_sel = k_sel.reshape(bsz, h_kv, -1, head_dim)
        v_sel = jnp.stack([v[phys[:, h]] for h in range(h_kv)], axis=1)
        v_sel = v_sel.reshape(bsz, h_kv, -1, head_dim)

    qh = q32.transpose(0, 2, 1, 3, 4).reshape(bsz, h_kv, q_len * groups, head_dim)
    logits = jnp.einsum("bhqd,bhkd->bhqk", qh, k_sel) * scale

    if top_k_pages is None:
        # mask invalid far pages in the full path
        page_size = k.shape[2]
        valid_page = jnp.arange(k.shape[0])[None, :] < n_far[:, None]  # (B, K)
        valid_tok = jnp.broadcast_to(
            valid_page[:, :, None], (bsz, valid_page.shape[1], page_size)
        ).reshape(bsz, -1)
        logits = jnp.where(valid_tok[:, None, None, :], logits, jnp.float32(-1e30))

    probs = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("bhqk,bhkd->bhqd", probs, v_sel)
    return out.reshape(bsz, h_kv, q_len, groups, head_dim).transpose(0, 2, 1, 3, 4)
