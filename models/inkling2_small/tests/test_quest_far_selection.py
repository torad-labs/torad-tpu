"""Quest sparse Far-KV end to end: real top-K selection feeding the global attention.

`select_layer_quest_block_tables_v3` picks `K` of a row's Far pages; `global_paged_attention_v3`
attends exactly those (via `far_block_tables`) plus the Near tail read from the logical table and the
current tokens. The result must equal dense attention over that same key set, for a batch that mixes
rows with more Far pages than `K`, with at most `K`, and with none.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models.inkling2_small.kernels.attention import (
    BLOCKSPEC_PAGE_SIZE,
    global_num_far_pages_v3,
    global_paged_attention_v3,
)
from models.inkling2_small.kernels.quest_sparse_kv import (
    QUEST_NEG_INF,
    QUEST_SINK_SCORE,
    QuestPageBoundsV3,
    alloc_quest_page_bounds_v3,
    compute_page_k_bounds_v3,
    dequantize_kv_pages_v3,
    score_quest_far_pages_v3,
    update_quest_page_bounds_scatter_v3,
)
from models.inkling2_small.serving.quest_and_h2d_bridge import select_layer_quest_block_tables_v3

H_Q, H_KV, HD, D_REL = 12, 2, 128, 16
P = BLOCKSPEC_PAGE_SIZE
TOP_K = 2
MAX_PAGES = 8


def _dense_attention_ref(q, r, sinks, rel_w, k_f32, v_f32, q_pos, k_pos):
    """Exact FP32 causal reference with bounded relative bias & sinks; `k_pos < 0` marks excluded keys."""
    _, _, h_q, hd = q.shape
    g_ratio = h_q // k_f32.shape[2]
    k_rep = jnp.repeat(k_f32, g_ratio, axis=2)
    v_rep = jnp.repeat(v_f32, g_ratio, axis=2)
    rel_tab = jnp.pad(
        jnp.einsum("bqhr,dr->bqhd", r.astype(jnp.float32), rel_w.astype(jnp.float32)),
        ((0, 0), (0, 0), (0, 0), (0, 1)),
    )
    dist = q_pos[:, :, None] - k_pos[:, None, :]
    valid = (k_pos[:, None, :] >= 0) & (dist >= 0)
    rel_idx = jnp.where(valid & (dist < 1024), dist, 1024)
    rb = jnp.take_along_axis(rel_tab, rel_idx[:, :, None, :], axis=-1)
    logits = jnp.einsum("bqhd,bkhd->bqhk", q.astype(jnp.float32), k_rep) / math.sqrt(hd) + rb
    logits = jnp.where(valid[:, :, None, :], logits, -1e30)
    s_f32 = sinks.astype(jnp.float32)
    m = jnp.maximum(jnp.max(logits, axis=-1), s_f32)
    probs = jnp.where(valid[:, :, None, :], jnp.exp(logits - m[..., None]), 0.0)
    l_sum = jnp.sum(probs, axis=-1) + jnp.exp(s_f32 - m)
    return jnp.einsum("bqhk,bkhd->bqhd", probs, v_rep) / jnp.maximum(l_sum[..., None], 1e-12)


def _expected_far_pages(q_row, k_min, k_max, bt_row, nfar: int) -> list[int]:
    """Independent Quest ranking: the sink page 0, then the other Far pages by upper-bound score."""
    if nfar <= TOP_K:
        return list(range(nfar))
    q_len = q_row.shape[0]
    q_rows = (
        np.asarray(q_row, np.float32)
        .reshape(q_len, H_KV, H_Q // H_KV, HD)
        .transpose(1, 0, 2, 3)
        .reshape(H_KV, -1, HD)
    )
    scores = []
    for j in range(1, nfar):
        phys = int(bt_row[j])
        ub = np.maximum(q_rows * k_min[phys][:, None, :], q_rows * k_max[phys][:, None, :]).sum(-1)
        scores.append(ub.max())
    best = np.argsort(-np.asarray(scores), kind="stable")[: TOP_K - 1]
    return sorted([0] + [1 + int(i) for i in best])


@pytest.mark.parametrize("q_len", [1, 8])
def test_quest_far_selection_matches_dense_reference_on_mixed_batch(q_len: int):
    rng = np.random.default_rng(700 + q_len)
    # Decode rows sit on a page's last slot (q % 1024 == 1023) and verify rows anchor at 1017..1022,
    # where a Far count taken from the sequence length instead of the earliest query drops a page
    # from both stages or attends it in both.
    q0 = np.array([7167, 5000, 3071, 1500] if q_len == 1 else [7161, 4116, 3070, 900], dtype=np.int32)
    bsz = len(q0)
    q_pos = q0[:, None] + np.arange(q_len, dtype=np.int32)[None, :]
    nfar = np.asarray(global_num_far_pages_v3(jnp.asarray(q0)))
    assert nfar.max() > TOP_K and nfar.min() == 0 and ((nfar > 0) & (nfar <= TOP_K)).any()

    # Logical pages map to scattered physical pages; page 0 is the dummy.
    n_pages = (q0 + P - 1) // P
    num_phys = 1 + int(n_pages.sum())
    perm = iter(rng.permutation(np.arange(1, num_phys)))
    bt = np.zeros((bsz, MAX_PAGES), dtype=np.int32)
    for b in range(bsz):
        for j in range(n_pages[b]):
            bt[b, j] = next(perm)

    # Each page's values lean to its own sign, so a page dropped or attended twice moves the output.
    k_i8 = rng.integers(-90, 91, size=(num_phys, H_KV, P, HD), dtype=np.int8)
    sign = rng.choice([-1.0, 1.0], size=(num_phys, 1, 1, 1))
    v_i8 = np.clip(rng.normal(60.0 * sign, 25.0, size=(num_phys, H_KV, P, HD)), -127, 127).astype(np.int8)
    ks = jnp.asarray(rng.uniform(0.004, 0.012, size=(num_phys, H_KV, P)), jnp.bfloat16)
    vs = jnp.asarray(rng.uniform(0.004, 0.012, size=(num_phys, H_KV, P)), jnp.bfloat16)
    ks8 = jnp.broadcast_to(ks[:, :, None, :], (num_phys, H_KV, 8, P))
    vs8 = jnp.broadcast_to(vs[:, :, None, :], (num_phys, H_KV, 8, P))
    k_pages, v_pages = jnp.asarray(k_i8), jnp.asarray(v_i8)

    k_min, k_max = compute_page_k_bounds_v3(k_pages, ks8, dtype=jnp.float32)  # (num_phys, H_kv, D)
    bounds = QuestPageBoundsV3(k_min=k_min[None], k_max=k_max[None])

    q = jnp.asarray(rng.normal(0.0, 0.3, (bsz, q_len, H_Q, HD)), jnp.bfloat16)
    r = jnp.asarray(rng.normal(0.0, 0.2, (bsz, q_len, H_Q, D_REL)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0.0, 0.4, (bsz, q_len, H_Q)), jnp.bfloat16)
    rel_w = jnp.asarray(rng.normal(0.0, 0.1, (1024, D_REL)), jnp.bfloat16)
    k_new = jnp.asarray(rng.normal(0.0, 0.3, (bsz, q_len, H_KV, HD)), jnp.bfloat16)
    v_new = jnp.asarray(rng.normal(0.0, 0.3, (bsz, q_len, H_KV, HD)), jnp.bfloat16)

    bt_far = select_layer_quest_block_tables_v3(
        q, bounds, 0, jnp.asarray(bt), jnp.asarray(q_pos), top_k_pages=TOP_K, page_size=P
    )
    bt_far_np = np.asarray(bt_far)
    assert bt_far_np.shape == (bsz, TOP_K)

    selected: list[list[int]] = []
    for b in range(bsz):
        logical_of = {int(p): j for j, p in enumerate(bt[b]) if p > 0}
        n_sel = min(int(nfar[b]), TOP_K)
        sel = [logical_of[int(p)] for p in bt_far_np[b, :n_sel]]
        assert all(j < nfar[b] for j in sel), f"row {b} selected a page the attention reads as Near: {sel}"
        assert sel == _expected_far_pages(
            np.asarray(q[b]), np.asarray(k_min), np.asarray(k_max), bt[b], int(nfar[b])
        ), f"row {b}: {sel}"
        selected.append(sel)

    got = global_paged_attention_v3(
        q, r, sinks, rel_w, k_pages, v_pages, ks8, vs8,
        jnp.asarray(bt), jnp.asarray(q_pos), jnp.asarray(q_pos[:, -1] + 1),
        k_new=k_new, v_new=v_new, num_splits=4, use_pallas=False, far_block_tables=bt_far,
    ).astype(jnp.float32)

    # Dense keys: the selected Far pages, the Near tail `[nfar * P, q0)`, then the current tokens.
    k_deq = np.asarray(dequantize_kv_pages_v3(k_pages, ks)).transpose(0, 2, 1, 3)  # (phys, P, H_kv, D)
    v_deq = np.asarray(dequantize_kv_pages_v3(v_pages, vs)).transpose(0, 2, 1, 3)
    k_ctx = np.zeros((bsz, MAX_PAGES * P, H_KV, HD), np.float32)
    v_ctx = np.zeros_like(k_ctx)
    pos_quest = np.full((bsz, MAX_PAGES * P), -1, np.int32)
    pos_all_far = np.full((bsz, MAX_PAGES * P), -1, np.int32)
    for b in range(bsz):
        for j in range(n_pages[b]):
            span = slice(j * P, (j + 1) * P)
            k_ctx[b, span] = k_deq[bt[b, j]]
            v_ctx[b, span] = v_deq[bt[b, j]]
            pos = j * P + np.arange(P, dtype=np.int32)
            near = (pos >= nfar[b] * P) & (pos < q0[b])
            pos_quest[b, span] = np.where(near | (j in selected[b]), pos, -1)
            pos_all_far[b, span] = np.where(near | (j < nfar[b]), pos, -1)
    k_all = jnp.concatenate([jnp.asarray(k_ctx), k_new.astype(jnp.float32)], axis=1)
    v_all = jnp.concatenate([jnp.asarray(v_ctx), v_new.astype(jnp.float32)], axis=1)
    qp = jnp.asarray(q_pos)
    ref = _dense_attention_ref(q, r, sinks, rel_w, k_all, v_all, qp, jnp.concatenate([jnp.asarray(pos_quest), qp], 1))
    ref_dense = _dense_attention_ref(
        q, r, sinks, rel_w, k_all, v_all, qp, jnp.concatenate([jnp.asarray(pos_all_far), qp], 1)
    )

    max_diff = float(jnp.max(jnp.abs(got - ref)))
    assert max_diff < 1e-2, f"Quest attention differs from dense attention over its own key set: {max_diff}"
    # The selection really dropped Far pages in the rows with more than K of them.
    compacted = nfar > TOP_K
    assert float(jnp.max(jnp.abs(ref - ref_dense)[compacted])) > 5e-2
    assert float(jnp.max(jnp.abs(ref - ref_dense)[~compacted])) == 0.0


def test_quest_scores_mask_each_row_by_its_own_far_count():
    """With `B == H_kv == 2` a `(B, P)` mask once broadcast onto the head axis, mixing rows' limits."""
    rng = np.random.default_rng(705)
    num_phys = 9
    k_min = jnp.asarray(rng.normal(-1.0, 0.1, (num_phys, H_KV, HD)), jnp.float32)
    k_max = k_min + 2.0
    bt = jnp.asarray([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=jnp.int32)
    nfar = jnp.asarray([4, 1], dtype=jnp.int32)
    q = jnp.asarray(rng.normal(0.0, 1.0, (2, 1, H_KV, H_Q // H_KV, HD)), jnp.float32)
    scores = np.asarray(score_quest_far_pages_v3(q, k_min, k_max, bt, nfar))  # (B, H, P)
    assert np.all(scores[0] > float(QUEST_NEG_INF))            # row 0: every page is Far
    assert np.all(scores[1, :, 0] == float(QUEST_SINK_SCORE))  # row 1: only its sink page
    assert np.all(scores[1, :, 1:] == float(QUEST_NEG_INF))


def test_quest_bounds_take_per_token_scales_for_an_eight_token_write():
    """A verify-8 write passes `(8, H_kv)` per-token scales, which once read as the 8-row page layout."""
    rng = np.random.default_rng(710)
    k_q = jnp.asarray(rng.integers(-127, 128, size=(8, H_KV, HD), dtype=np.int8))
    k_sc = jnp.asarray(rng.uniform(0.001, 0.05, size=(8, H_KV)), jnp.float32)
    phys = jnp.asarray([3, 3, 3, 3, 3, 4, 4, 4], dtype=jnp.int32)
    bounds = alloc_quest_page_bounds_v3(1, 6, H_KV, HD, dtype=jnp.float32)
    bounds = update_quest_page_bounds_scatter_v3(bounds, 0, k_q, phys, k_scale=k_sc)

    k_f = np.asarray(k_q, np.float32) * np.asarray(k_sc)[..., None]
    np.testing.assert_array_equal(np.asarray(bounds.k_min[0, 3]), k_f[:5].min(axis=0))
    np.testing.assert_array_equal(np.asarray(bounds.k_max[0, 3]), k_f[:5].max(axis=0))
    np.testing.assert_array_equal(np.asarray(bounds.k_min[0, 4]), k_f[5:].min(axis=0))
    np.testing.assert_array_equal(np.asarray(bounds.k_max[0, 4]), k_f[5:].max(axis=0))

    # Pages with 8 KV heads: per-token `(N, 8, P)` scales are per token, not a row-aligned layout.
    k_pg = jnp.asarray(rng.integers(-127, 128, size=(3, 8, 64, 16), dtype=np.int8))
    sc_pg = jnp.asarray(rng.uniform(0.001, 0.05, size=(3, 8, 64)), jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(dequantize_kv_pages_v3(k_pg, sc_pg)),
        np.asarray(k_pg, np.float32) * np.asarray(sc_pg)[..., None],
    )
    # A layout that lines up with neither is refused rather than guessed.
    with pytest.raises(ValueError):
        update_quest_page_bounds_scatter_v3(bounds, 0, k_q, phys, k_scale=k_sc[:, :1])
    with pytest.raises(ValueError):
        dequantize_kv_pages_v3(k_pg, sc_pg[:, :, :32])
