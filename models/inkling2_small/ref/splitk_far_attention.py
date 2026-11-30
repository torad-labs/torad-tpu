"""Pure-JAX reference & Split-K heuristic for Inkling 2 Small Long-Context Global Decode.

Complements `models/inkling2_small/ref/rel_paged_attention.py` and
`models/inkling2_small/ref/far_and_prefill_attention.py` with FlashDecoding Split-K over
far pages (`kv_pos <= seq_len - 1 - 1024`, zero relative bias), ported from
`torad-llama.cpp/ggml/src/ggml-cuda/fattn-rel-decode.cuh` (`fattn_rel_decode_parts` +
partial merge) to TPU v5p MegaCore (TP=4: 12 Q / 2 KV heads, gqa=6, D=128, page_size=128).

Provides:
  1. `choose_num_splits`: TPU v5p MegaCore Split-K heuristic picking a power of 2 in
     `{1, 2, 4, 8, 16}` so low-batch long-context decode saturates both TensorCores and
     full 2,765 GB/s HBM3 bandwidth without over-splitting tiny contexts.
  2. `far_paged_decode_splitk_ref`: exact pure-JAX FP32 reference for per-split far-page
     attention `(out_parts (B, H_q, num_splits, D), lse_parts (B, H_q, num_splits))`.
  3. `splitk_merge_gate_sink_ref`: numerically stable multi-split FlashDecoding LSE merge
     (zero `logaddexp`, zero `-inf` NaN) + Inkling 2 gated attention sink.
  4. `global_splitk_paged_decode_ref`: end-to-end Split-K reference matching
     `global_paged_decode_attention_ref`.
  5. `/maxkernel` entry points `computation` and `get_inputs` for long-context decode.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.ref.far_and_prefill_attention import (
    global_paged_decode_attention_ref,
)
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    apply_gate_sink,
    gather_paged_kv_for_seq,
    prepare_rel_proj_rev_padded,
    rel_paged_decode_attention_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)

ALLOWED_NUM_SPLITS = (1, 2, 4, 8, 16)
DEFAULT_TARGET_PROGRAMS = 32
DEFAULT_MIN_PAGES_PER_SPLIT = 16


def choose_num_splits(
    batch_size: int,
    max_seq_len: int,
    h_kv: int = KV_HEADS_PER_CHIP,
    *,
    target_programs: int = DEFAULT_TARGET_PROGRAMS,
    min_pages_per_split: int = DEFAULT_MIN_PAGES_PER_SPLIT,
    max_splits: int = 16,
) -> int:
    """Pick Split-K factor (power of 2 in `{1, 2, 4, 8, 16}`) for TPU v5p MegaCore decode.

    Balances two constraints on a single TPU v5p chip (2 TensorCores, 2,765 GB/s HBM3):
      - Concurrency: aim for up to `target_programs` (default 32) parallel grid tiles across
        `(B, H_kv, num_splits)` so low-batch long-context decode (e.g. `B=1, ctx=32K-128K`
        or `B=4, ctx=16K-64K`) keeps both TensorCores and all HBM3 channels saturated.
      - DMA amortization: keep at least `min_pages_per_split` (default 16 pages = 2048
        tokens = 1 MiB KV/head) per split so double-buffered async KV DMAs amortize split
        launch and partial-merge overhead, avoiding over-splitting tiny contexts.

    Examples (h_kv=2):
      - `B=1, ctx <= 4096`  -> 1
      - `B=1, ctx = 8192`   -> 2
      - `B=1, ctx = 16384`  -> 4
      - `B=1, ctx = 32768`  -> 8
      - `B=1, ctx = 65536`  -> 16
      - `B=1, ctx = 131072` -> 16
      - `B=4, ctx = 16384`  -> 4
      - `B=4, ctx = 65536`  -> 4
      - `B=32, any ctx`     -> 1
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if h_kv <= 0:
        raise ValueError(f"h_kv must be positive, got {h_kv}")
    if max_splits not in ALLOWED_NUM_SPLITS:
        raise ValueError(f"max_splits must be in {ALLOWED_NUM_SPLITS}, got {max_splits}")
    if min_pages_per_split <= 0 or target_programs <= 0:
        raise ValueError("min_pages_per_split and target_programs must be positive")

    far_tokens = max(0, int(max_seq_len) - REL_EXTENT)
    max_far_pages = (far_tokens + PAGE_SIZE - 1) // PAGE_SIZE
    if max_far_pages < 2 * min_pages_per_split:
        return 1

    base_programs = batch_size * h_kv
    splits_for_concurrency = target_programs // base_programs
    splits_for_pages = max_far_pages // min_pages_per_split
    raw = min(max_splits, splits_for_concurrency, splits_for_pages)
    if raw <= 1:
        return 1

    # Floor to nearest power of 2 in ALLOWED_NUM_SPLITS
    return 1 << (raw.bit_length() - 1)


def far_paged_decode_splitk_ref(
    q: jax.Array,               # (B, H_q, D) bf16
    k_cache: jax.Array,         # (num_pages, H_kv, page_size, D) bf16
    v_cache: jax.Array,         # (num_pages, H_kv, page_size, D) bf16
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    num_splits: int,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact pure-JAX FP32 reference for Split-K far-context paged decode (`dist >= 1024`).

    Partitions `[0, num_far_pages)` evenly across `split_idx in 0..num_splits-1`:
      - `pages_per_split = (num_far_pages + num_splits - 1) // num_splits`
      - `p_start = min(split_idx * pages_per_split, num_far_pages)`
      - `p_end = min(split_idx * pages_per_split + pages_per_split, num_far_pages)`

    Empty splits (`p_start >= p_end`, e.g., short sequences or `seq_len <= 1024`) emit
    `out_part = 0.0` and `lse_part = -inf`.

    Returns:
      `(out_parts_f32 (B, H_q, num_splits, D), lse_parts_f32 (B, H_q, num_splits))`.
    """
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    b_sz, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    page_size = k_cache.shape[2]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    max_len = block_tables.shape[1] * page_size
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)

    batch_outs = []
    batch_lses = []
    for b in range(b_sz):
        k_seq, v_seq = gather_paged_kv_for_seq(k_cache, v_cache, block_tables[b])
        k_rep = jnp.repeat(k_seq, gqa, axis=1).astype(jnp.float32)  # (max_len, H_q, D)
        v_rep = jnp.repeat(v_seq, gqa, axis=1).astype(jnp.float32)  # (max_len, H_q, D)

        q_b = q[b].astype(jnp.float32)
        logits_all = jnp.einsum("hd,shd->hs", q_b, k_rep) * sm_scale  # (H_q, max_len)

        seq_len = seq_lens[b]
        far_end = seq_len - 1 - REL_EXTENT
        num_far_tokens = jnp.maximum(jnp.int32(0), seq_len - REL_EXTENT)
        num_far_pages = (num_far_tokens + page_size - 1) // page_size
        pages_per_split = (num_far_pages + num_splits - 1) // num_splits

        split_outs = []
        split_lses = []
        for s in range(num_splits):
            p_start_raw = s * pages_per_split
            p_end = jnp.minimum(p_start_raw + pages_per_split, num_far_pages)
            p_start = jnp.minimum(p_start_raw, p_end)
            has_part = p_start < p_end

            tok_start = p_start * page_size
            tok_end_excl = jnp.minimum(p_end * page_size, far_end + 1)
            valid = has_part & (kv_positions >= tok_start) & (kv_positions < tok_end_excl)

            logits = jnp.where(valid[None, :], logits_all, -1e30)
            m = jnp.max(logits, axis=-1)
            exp_l = jnp.where(valid[None, :], jnp.exp(logits - m[:, None]), 0.0)
            denom = jnp.sum(exp_l, axis=-1)
            safe_denom = jnp.where(has_part, denom, 1.0)
            lse_s = jnp.where(has_part, m + jnp.log(safe_denom), -jnp.inf)
            probs = jnp.where(has_part, exp_l / safe_denom[:, None], 0.0)
            out_s = jnp.einsum("hs,shd->hd", probs, v_rep)

            split_outs.append(out_s)
            split_lses.append(lse_s)

        batch_outs.append(jnp.stack(split_outs, axis=1))  # (H_q, num_splits, D)
        batch_lses.append(jnp.stack(split_lses, axis=1))  # (H_q, num_splits)

    return jnp.stack(batch_outs, axis=0), jnp.stack(batch_lses, axis=0)


def splitk_merge_gate_sink_ref(
    out_near: jax.Array,    # (B, H_q, D) f32
    lse_near: jax.Array,    # (B, H_q) f32
    out_parts: jax.Array,   # (B, H_q, num_splits, D) f32
    lse_parts: jax.Array,   # (B, H_q, num_splits) f32 (-inf or <= -1e20 for empty splits)
    gate: jax.Array,        # (B, H_q, D) bf16
    sinks: jax.Array,       # (B, H_q) f32
) -> jax.Array:
    """Exact pure-JAX FP32 Split-K FlashDecoding LSE merge + Inkling 2 gated attention sink.

    Avoids `jnp.logaddexp` and handles any subset (including all) empty far splits without NaN.
    Returns gated `bf16` output `(B, H_q, D)`.
    """
    out_near_f32 = out_near.astype(jnp.float32)
    lse_near_f32 = lse_near.astype(jnp.float32)
    out_parts_f32 = out_parts.astype(jnp.float32)
    lse_parts_f32 = lse_parts.astype(jnp.float32)

    valid = lse_parts_f32 > -1e20  # False for both -inf and -1e30 sentinel values
    lse_parts_safe = jnp.where(valid, lse_parts_f32, lse_near_f32[..., None])

    m_far = jnp.max(lse_parts_safe, axis=-1)
    m_all = jnp.maximum(lse_near_f32, m_far)

    w_near = jnp.exp(lse_near_f32 - m_all)  # (B, H_q)
    w_parts = jnp.where(valid, jnp.exp(lse_parts_safe - m_all[..., None]), 0.0)  # (B, H_q, S)

    denom = w_near + jnp.sum(w_parts, axis=-1)  # (B, H_q)
    num_far = jnp.sum(
        jnp.where(valid[..., None], out_parts_f32 * w_parts[..., None], 0.0),
        axis=2,
    )
    merged_out = (out_near_f32 * w_near[..., None] + num_far) / denom[..., None]
    merged_lse = m_all + jnp.log(denom)

    return apply_gate_sink(merged_out, gate, merged_lse, sinks)


def global_splitk_paged_decode_ref(
    q: jax.Array,               # (B, H_q, D) bf16
    r: jax.Array,               # (B, H_q, d_rel) bf16
    rel_logits_proj: jax.Array, # (d_rel, 1024) bf16
    k_cache: jax.Array,         # (num_pages, H_kv, page_size, D) bf16
    v_cache: jax.Array,         # (num_pages, H_kv, page_size, D) bf16
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    gate: jax.Array,            # (B, H_q, D) bf16
    sinks: jax.Array,           # (B, H_q) f32
    *,
    num_splits: int | None = None,
    scale: float | None = None,
) -> jax.Array:
    """End-to-end Split-K pure-JAX reference for global-layer paged decode + gate_sink."""
    b_sz = q.shape[0]
    h_kv = k_cache.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits(b_sz, block_tables.shape[1] * k_cache.shape[2], h_kv=h_kv)

    out_near, lse_near = rel_paged_decode_attention_ref(
        q,
        r,
        rel_logits_proj,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        gate,
        sinks,
        is_local=True,
        apply_sink=False,
        scale=scale,
    )
    out_parts, lse_parts = far_paged_decode_splitk_ref(
        q,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        num_splits=num_splits,
        scale=scale,
    )
    return splitk_merge_gate_sink_ref(out_near, lse_near, out_parts, lse_parts, gate, sinks)


# ---------------------------------------------------------------------------
# Standard MaxKernel entry points (4-chip TPU v5p per-chip TP=4: 12Q / 2KV)
# ---------------------------------------------------------------------------
def computation(
    q, r, rel_logits_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks
):
    """Default MaxKernel entrypoint: exact global-layer paged decode + gate_sink."""
    return global_paged_decode_attention_ref(
        q, r, rel_logits_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks
    )


def get_inputs(batch_size: int = 1, max_pages: int = 256, seed: int = 0):
    """Realistic 4-chip TPU v5p low-batch long-context global decode inputs (B=1, 32K ctx)."""
    rng = np.random.default_rng(seed)
    num_pages = batch_size * max_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(batch_size, max_pages),
        jnp.int32,
    )
    # Default long-context sequence lengths near full max_pages capacity
    low = max(1, (max_pages * PAGE_SIZE) // 2)
    seq_lens = jnp.asarray(
        rng.integers(low, max_pages * PAGE_SIZE + 1, size=(batch_size,)), jnp.int32
    )
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(batch_size, Q_HEADS_PER_CHIP)), jnp.float32
    )
    return (q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks)


__all__ = [
    "ALLOWED_NUM_SPLITS",
    "DEFAULT_MIN_PAGES_PER_SPLIT",
    "DEFAULT_TARGET_PROGRAMS",
    "PAGE_SIZE",
    "choose_num_splits",
    "computation",
    "far_paged_decode_splitk_ref",
    "get_inputs",
    "global_paged_decode_attention_ref",
    "global_splitk_paged_decode_ref",
    "prepare_rel_proj_rev_padded",
    "splitk_merge_gate_sink_ref",
]
