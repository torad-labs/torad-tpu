"""Tests for `v3_quest_sparse_kv.py` — Quest + DuoAttention sparse far-page selection.

Covers:
  1. Quest upper-bound guarantee (`score_quest_far_pages_v3` >= max true logit per page)
     in both RoPE and FWHT-rotated bases, float32 and bfloat16 bounds, plain and quantized keys.
  2. Bounds alloc/scatter lifecycle (`alloc_quest_page_bounds_v3`,
     `update_quest_page_bounds_scatter_v3`), dummy-page/invalid-token handling, int8/int4 dequant.
  3. Synthetic 64-page (65,536-token) needle-in-a-haystack: Q_len=1 decode and Q_len=8 DSpark
     verify with 4:1 GQA; needle page recovered every seed with top_k=8; cosine similarity
     vs full 64-page attention > 0.999.
  4. Drop-in (B, K_eff) block tables for `blockspec_far_splitk_pallas` (per_kv_head=False),
     per-head (B, H, K_eff) mode, sink pinning (always_keep_sink_pages=1), and the
     DuoAttention all-streaming-heads clamp to the sink page.
  5. `calibrate_duo_attention_heads_v3` on synthetic retrieval/streaming attention patterns.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models.inkling2_small.kernels.v3_fwht_kv_and_mixed_step import fwht_rotate_128
from models.inkling2_small.kernels.v3_quest_sparse_kv import (
    alloc_quest_page_bounds_v3,
    calibrate_duo_attention_heads_v3,
    compute_page_k_bounds_v3,
    dequantize_kv_pages_v3,
    effective_far_pages_v3,
    quest_sparse_far_attention_ref_v3,
    score_quest_far_pages_v3,
    select_quest_topk_block_tables_v3,
    update_quest_page_bounds_scatter_v3,
)

HEAD_DIM = 128
H_KV = 2
GROUPS = 4  # 4 query heads per kv head (v3 TPU codebase layout)


def _rand(key, shape, dtype=jnp.float32):
    return jax.random.normal(key, shape, dtype=dtype)


def _cosine(a, b):
    a32, b32 = a.reshape(-1).astype(jnp.float32), b.reshape(-1).astype(jnp.float32)
    return float(jnp.dot(a32, b32) / (jnp.linalg.norm(a32) * jnp.linalg.norm(b32) + 1e-30))


# ---------------------------------------------------------------------------
# 1. Bounds: upper-bound guarantee in both bases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("basis", ["rope", "fwht"])
def test_quest_upper_bound_holds_per_page(basis):
    key = jax.random.PRNGKey(0)
    num_pages, page_size = 5, 64
    k = _rand(jax.random.fold_in(key, 1), (num_pages, H_KV, page_size, HEAD_DIM))
    q = _rand(jax.random.fold_in(key, 2), (2, 3, H_KV, GROUPS, HEAD_DIM))
    if basis == "fwht":
        k = fwht_rotate_128(k, dtype=jnp.float32)
        q = fwht_rotate_128(q, dtype=jnp.float32)

    k_min, k_max = compute_page_k_bounds_v3(k, dtype=jnp.float32)
    block_tables = jnp.arange(num_pages, dtype=jnp.int32)[None, :].repeat(2, axis=0)
    num_far = jnp.array([num_pages, num_pages], dtype=jnp.int32)
    scores = score_quest_far_pages_v3(q, k_min, k_max, block_tables, num_far)

    # True max logit per page: max over all (query, group, head) pairs of <q, k>.
    q32 = q.astype(jnp.float32)
    for p in range(num_pages):
        logits = jnp.einsum("bqhgd,hsd->bqhgs", q32, k[p].astype(jnp.float32))
        true_max = logits.max(axis=3).max(axis=2).max(axis=-1).max(axis=-1)  # (B? no) -> see below
        # einsum output (B,Q,H,G,S): reduce over Q, G, S -> (B, H)
        true_max = logits.max(axis=(1, 3, 4))  # (B, H)
        assert jnp.all(scores[:, :, p] >= true_max - 1e-5), (
            f"page {p}: bound violated by {float(jnp.min(scores[:, :, p] - true_max))}"
        )


def test_quest_bound_bf16_storage_within_tolerance():
    key = jax.random.PRNGKey(3)
    k = _rand(key, (4, H_KV, 32, HEAD_DIM))
    k_min, k_max = compute_page_k_bounds_v3(k)  # bf16 out
    q = _rand(jax.random.fold_in(key, 1), (1, 1, H_KV, GROUPS, HEAD_DIM))
    block_tables = jnp.arange(4, dtype=jnp.int32)[None, :]
    scores = score_quest_far_pages_v3(q, k_min, k_max, block_tables, jnp.array([4], jnp.int32))
    q32 = q.astype(jnp.float32)
    for p in range(4):
        logits = jnp.einsum("bqhgd,hsd->bqhgs", q32, k[p].astype(jnp.float32))
        true_max = float(logits.max())
        assert float(scores[0, 0, p]) >= true_max - 0.02 * abs(true_max) - 1e-3


def test_bounds_from_quantized_pages():
    key = jax.random.PRNGKey(7)
    k = _rand(key, (3, H_KV, 64, HEAD_DIM))
    # INT8 round-trip
    k_sc = jnp.maximum(jnp.max(jnp.abs(k), axis=-1) / 127.0, 1e-12)
    k_q8 = jnp.clip(jnp.rint(k / k_sc[..., None]), -127, 127).astype(jnp.int8)
    k_min8, k_max8 = compute_page_k_bounds_v3(k_q8, k_sc)
    deq8 = dequantize_kv_pages_v3(k_q8, k_sc)
    np.testing.assert_allclose(k_min8.astype(np.float32), deq8.min(axis=2), rtol=1e-2, atol=1e-2)  # bf16 bounds
    np.testing.assert_allclose(k_max8.astype(np.float32), deq8.max(axis=2), rtol=1e-2, atol=1e-2)
    # INT8 with v3 8-row page scales (row 0 active)
    k_sc8 = jnp.zeros((3, H_KV, 8, 64), dtype=jnp.bfloat16).at[:, :, 0, :].set(k_sc.astype(jnp.bfloat16))
    deq_sc8 = dequantize_kv_pages_v3(k_q8, k_sc8)
    np.testing.assert_allclose(deq_sc8, deq8, atol=1e-2, rtol=1e-2)
    # INT4 (native dtype if present)
    int4 = getattr(jnp, "int4", jnp.int8)
    k_sc4 = jnp.maximum(jnp.max(jnp.abs(k), axis=-1) / 7.0, 1e-12)
    k_q4 = jnp.clip(jnp.rint(k / k_sc4[..., None]), -7, 7).astype(int4)
    k_min4, k_max4 = compute_page_k_bounds_v3(k_q4, k_sc4)
    deq4 = dequantize_kv_pages_v3(k_q4, k_sc4)
    np.testing.assert_allclose(k_min4.astype(np.float32), deq4.min(axis=2), rtol=1e-2, atol=1e-2)


def test_update_quest_page_bounds_scatter_merges_and_ignores():
    bounds = alloc_quest_page_bounds_v3(1, 4, H_KV, HEAD_DIM)
    k1 = jnp.zeros((2, H_KV, HEAD_DIM), dtype=jnp.bfloat16).at[:, :, 0].set(5.0)
    k2 = jnp.zeros((1, H_KV, HEAD_DIM), dtype=jnp.bfloat16).at[:, :, 0].set(-3.0)
    bounds = update_quest_page_bounds_scatter_v3(
        bounds, 0, k1, jnp.array([1, 1], dtype=jnp.int32), jnp.array([True, True])
    )
    bounds = update_quest_page_bounds_scatter_v3(
        bounds, 0, k2, jnp.array([1], dtype=jnp.int32), jnp.array([True])
    )
    # dummy page 0 and masked tokens are ignored
    bounds = update_quest_page_bounds_scatter_v3(
        bounds, 0, k2 * 100, jnp.array([0], dtype=jnp.int32), jnp.array([True])
    )
    bounds = update_quest_page_bounds_scatter_v3(
        bounds, 0, k2 * -100, jnp.array([1], dtype=jnp.int32), jnp.array([False])
    )
    mn = bounds.k_min[0].astype(jnp.float32)
    mx = bounds.k_max[0].astype(jnp.float32)
    assert float(mn[1, 0, 0]) == -3.0 and float(mx[1, 0, 0]) == 5.0
    assert bool(jnp.isinf(mn[2]).all()) and bool(jnp.isinf(mx[2]).all())  # untouched page still +/-inf


def test_bounds_are_jit_safe():
    bounds = alloc_quest_page_bounds_v3(1, 4, H_KV, HEAD_DIM)
    k = _rand(jax.random.PRNGKey(0), (5, H_KV, HEAD_DIM))
    out = jax.jit(
        lambda b, kk: update_quest_page_bounds_scatter_v3(
            b, 0, kk, jnp.array([1, 2, 0, 0, 3], dtype=jnp.int32), jnp.array([True] * 5)
        )
    )(bounds, k)
    assert out.k_min.shape == bounds.k_min.shape


# ---------------------------------------------------------------------------
# 2. Needle in a 64-page haystack
# ---------------------------------------------------------------------------
def _make_haystack(seed, needle_page, needle_pos, q_len):
    """64 pages x 1024 tokens. All tokens share an outlier channel (dim 0 ~ N(3, 0.3));
    the needle token spikes it to 16.0 so the query `q = 16 * e_0` attends almost entirely
    to it, and Quest's bound ranks the needle page first."""
    key = jax.random.PRNGKey(seed)
    num_pages, page_size = 64, 1024
    k = 0.3 * jax.random.normal(jax.random.fold_in(key, 1), (num_pages, H_KV, page_size, HEAD_DIM))
    k = k.at[:, :, :, 0].set(3.0 + 0.3 * jax.random.normal(jax.random.fold_in(key, 2), (num_pages, H_KV, page_size)))
    needle = jnp.zeros((HEAD_DIM,), dtype=jnp.float32).at[0].set(16.0)
    k = k.at[needle_page, :, needle_pos, :].set(needle)
    v = jax.random.normal(jax.random.fold_in(key, 3), (num_pages, H_KV, page_size, HEAD_DIM))
    q = jnp.broadcast_to(needle.reshape(1, 1, 1, 1, HEAD_DIM), (1, q_len, H_KV, GROUPS, HEAD_DIM))
    return k, v, q


@pytest.mark.parametrize("q_len", [1, 8])
@pytest.mark.parametrize("seed_needle", [(0, 3), (1, 27), (2, 41)])
def test_needle_recall_64_pages(seed_needle, q_len):
    seed, needle_page = seed_needle
    k, v, q = _make_haystack(seed, needle_page, 512, q_len)
    k_min, k_max = compute_page_k_bounds_v3(k, dtype=jnp.float32)
    block_tables = jnp.arange(64, dtype=jnp.int32)[None, :]
    num_far = jnp.array([64], dtype=jnp.int32)

    scores = score_quest_far_pages_v3(q, k_min, k_max, block_tables, num_far)
    sel = select_quest_topk_block_tables_v3(
        scores, block_tables, top_k_pages=8, always_keep_sink_pages=1
    )
    assert needle_page in set(int(p) for p in sel[0]), (
        f"needle page {needle_page} missing from top-8: {sel[0].tolist()}"
    )

    sparse = quest_sparse_far_attention_ref_v3(
        q, k, v, block_tables, num_far, k_min, k_max, top_k_pages=8, always_keep_sink_pages=1
    )
    full = quest_sparse_far_attention_ref_v3(
        q, k, v, block_tables, num_far, k_min, k_max, top_k_pages=None
    )
    cos = _cosine(sparse, full)
    assert cos > 0.999, f"cosine similarity {cos} (q_len={q_len})"


def test_needle_recall_across_seeds():
    hits, total = 0, 0
    for seed in range(8):
        for needle_page in (0, 17, 33, 63):
            k, v, q = _make_haystack(seed, needle_page, 13, 1)
            k_min, k_max = compute_page_k_bounds_v3(k, dtype=jnp.float32)
            block_tables = jnp.arange(64, dtype=jnp.int32)[None, :]
            num_far = jnp.array([64], dtype=jnp.int32)
            scores = score_quest_far_pages_v3(q, k_min, k_max, block_tables, num_far)
            sel = select_quest_topk_block_tables_v3(scores, block_tables, top_k_pages=8)
            hits += int(needle_page in [int(p) for p in sel[0]])
            total += 1
    assert hits == total, f"needle recall {hits}/{total}"


# ---------------------------------------------------------------------------
# 3. Drop-in block tables, sink pinning, DuoAttention clamp
# ---------------------------------------------------------------------------
def test_dropin_block_table_unified_shape():
    key = jax.random.PRNGKey(5)
    k = _rand(key, (16, H_KV, 128, HEAD_DIM))
    k_min, k_max = compute_page_k_bounds_v3(k, dtype=jnp.float32)
    block_tables = jnp.arange(16, dtype=jnp.int32)[None].repeat(2, axis=0)
    num_far = jnp.array([16, 16], dtype=jnp.int32)
    q = _rand(jax.random.fold_in(key, 1), (2, 1, H_KV, GROUPS, HEAD_DIM))
    scores = score_quest_far_pages_v3(q, k_min, k_max, block_tables, num_far)
    sel = select_quest_topk_block_tables_v3(scores, block_tables, top_k_pages=8)
    assert sel.shape == (2, 8)
    assert sel.dtype == jnp.int32


def test_per_head_block_table_shape():
    key = jax.random.PRNGKey(6)
    k = _rand(key, (16, H_KV, 128, HEAD_DIM))
    k_min, k_max = compute_page_k_bounds_v3(k, dtype=jnp.float32)
    block_tables = jnp.arange(16, dtype=jnp.int32)[None]
    num_far = jnp.array([16], dtype=jnp.int32)
    q = _rand(jax.random.fold_in(key, 1), (1, 1, H_KV, GROUPS, HEAD_DIM))
    scores = score_quest_far_pages_v3(q, k_min, k_max, block_tables, num_far)
    sel = select_quest_topk_block_tables_v3(scores, block_tables, top_k_pages=8, per_kv_head=True)
    assert sel.shape == (1, H_KV, 8)


def test_sink_page_always_selected():
    key = jax.random.PRNGKey(9)
    k = _rand(key, (16, H_KV, 128, HEAD_DIM))
    k_min, k_max = compute_page_k_bounds_v3(k, dtype=jnp.float32)
    # non-trivial mapping logical -> physical so the sink is not trivially page 0
    block_tables = jnp.arange(16, dtype=jnp.int32)[None] + 3  # phys 3..18
    num_far = jnp.array([16], dtype=jnp.int32)
    q = _rand(jax.random.fold_in(key, 1), (1, 1, H_KV, GROUPS, HEAD_DIM))
    scores = score_quest_far_pages_v3(q, k_min, k_max, block_tables, num_far)
    sel = select_quest_topk_block_tables_v3(scores, block_tables, top_k_pages=8, always_keep_sink_pages=1)
    assert 3 in [int(p) for p in sel[0]]  # logical page 0 -> phys 3, always kept


def test_all_streaming_heads_clamp_far_pages():
    key = jax.random.PRNGKey(11)
    k = _rand(key, (16, H_KV, 128, HEAD_DIM))
    k_min, k_max = compute_page_k_bounds_v3(k, dtype=jnp.float32)
    block_tables = (jnp.arange(16, dtype=jnp.int32) + 1)[None]  # phys 1..16, phys 0 free for dummies
    num_far = jnp.array([16], dtype=jnp.int32)
    q = _rand(jax.random.fold_in(key, 1), (1, 1, H_KV, GROUPS, HEAD_DIM))
    scores = score_quest_far_pages_v3(q, k_min, k_max, block_tables, num_far)

    streaming = jnp.array([False, False])  # no local KV head is a retrieval head
    eff = effective_far_pages_v3(num_far, streaming, always_keep_sink_pages=1)
    assert int(eff[0]) == 1
    sel = select_quest_topk_block_tables_v3(
        scores, block_tables, top_k_pages=8, retrieval_head_mask=streaming, always_keep_sink_pages=1
    )
    assert int(sel[0, 0]) == 1  # sink page (phys 1) kept
    assert bool(jnp.all(sel[0, 1:] == 0))  # everything else dummy page 0

    retrieval = jnp.array([True, False])  # one retrieval head -> no clamp
    eff = effective_far_pages_v3(num_far, retrieval, always_keep_sink_pages=1)
    assert int(eff[0]) == 16
    per_head = select_quest_topk_block_tables_v3(
        scores, block_tables, top_k_pages=8, per_kv_head=True, retrieval_head_mask=streaming
    )
    assert int(per_head[0, 0, 0]) == 1  # sink kept first for streaming head
    assert bool(jnp.all(per_head[0, 0, 1:] == 0))


def test_calibrate_duo_attention_heads():
    sink, near = 1024, 2048
    seq = 8192
    w = jnp.zeros((2, 4, seq), dtype=jnp.float32)
    w = w.at[:, 2, sink + 10].set(1.0)  # retrieval head 2: far mass
    w = w.at[:, 3, sink + 20].set(1.0)  # retrieval head 3: far mass
    w = w.at[:, 0, 5].set(0.9).at[:, 0, seq - 10].set(0.1)  # streaming head 0 (sink + near)
    w = w.at[:, 1, 7].set(0.5).at[:, 1, seq - 3].set(0.5)  # streaming head 1
    cal = calibrate_duo_attention_heads_v3(w, sink_tokens=sink, near_tokens=near, threshold=0.5)
    assert cal.retrieval_mask.tolist() == [False, False, True, True]
    assert cal.streaming_mask.tolist() == [True, True, False, False]
    assert float(cal.far_mass[2]) == pytest.approx(1.0)


def test_calibrate_duo_attention_qkv_path():
    q = jax.random.normal(jax.random.PRNGKey(0), (1, 1, H_KV, HEAD_DIM), dtype=jnp.float32)
    kv = jax.random.normal(jax.random.PRNGKey(1), (1, 3000, H_KV, HEAD_DIM), dtype=jnp.float32)
    out = calibrate_duo_attention_heads_v3((q, kv, kv), sink_tokens=1024, near_tokens=1024, threshold=0.5)
    assert out.retrieval_mask.shape == (H_KV,)
    assert bool((out.retrieval_mask | out.streaming_mask).all())


def test_invalid_pages_and_dummy_zeros_masked():
    key = jax.random.PRNGKey(17)
    k = _rand(key, (8, H_KV, 32, HEAD_DIM))
    k_min, k_max = compute_page_k_bounds_v3(k, dtype=jnp.float32)
    block_tables = jnp.array([[5, 0, 3, 0, 0, 0, 0, 0]], dtype=jnp.int32)  # phys 0 = dummy
    num_far = jnp.array([2], dtype=jnp.int32)  # only 2 logical pages valid
    q = _rand(jax.random.fold_in(key, 1), (1, 1, H_KV, GROUPS, HEAD_DIM))
    scores = score_quest_far_pages_v3(q, k_min, k_max, block_tables, num_far)
    assert float(scores[0, 0, 0]) > 0  # sink page 0 boosted
    assert float(scores[0, 0, 1]) == pytest.approx(-1e30, rel=1e-6)  # dummy phys 0 masked
    assert float(scores[0, 0, 2]) == pytest.approx(-1e30, rel=1e-6)  # p >= num_far masked
