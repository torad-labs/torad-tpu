"""L4 tests: HiSparse temporal Quest calibration, MXU AABB kernel, Hybrid-INT4 planner & CLI flags."""

from __future__ import annotations

from pathlib import Path
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models.inkling2_small.kernels import quest_sparse_kv as qk
from models.inkling2_small.kernels.fwht_kv import fwht_rotate_128
from models.inkling2_small.serving import adaptive_kv_quant_precision_router as kv_router_mod
from models.inkling2_small.serving import cli as cli_mod
from models.inkling2_small.serving import quest_page_budget_calibrator as qcal_mod
from models.inkling2_small.serving.scheduler import compute_v3_hbm_kv_budget


# ---------------------------------------------------------------------------
# 1. HiSparse Temporal Working-Set & Calibrated Quest Budget
# ---------------------------------------------------------------------------
def test_hisparse_temporal_jaccard_and_sticky_hot_page_promotion():
    cal = qcal_mod.QuestPageBudgetCalibrator()
    assert qcal_mod.QuestPageBudgetCalibrator is qcal_mod.AdaptiveQuestBudgetCalibratorV3

    # Step 1 establishes baseline top-k set (no prior step -> overlap is None, not sticky yet).
    s1 = cal.observe_temporal_topk("sess-code-1", [0, 10, 20, 30, 40, 50, 60, 70])
    assert s1.step_count == 1
    assert s1.temporal_jaccard_overlap is None
    assert s1.sticky_promoted is False
    assert s1.sticky_hot_pages == ()

    # Step 2 shares 7/9 pages -> Jaccard = 7/9 = 0.7778 >= 0.75 -> sticky promoted!
    s2 = cal.observe_temporal_topk("sess-code-1", [0, 10, 20, 30, 40, 50, 60, 80])
    assert s2.temporal_jaccard_overlap == pytest.approx(7.0 / 9.0)
    assert s2.sticky_promoted is True
    assert s2.sticky_hit_streak == 1
    assert set(s2.sticky_hot_pages) == {0, 10, 20, 30, 40, 50, 60}

    # Step 3 shares 8/8 pages -> Jaccard = 1.0 -> sticky streak increments and persistent pages rank first.
    s3 = cal.observe_temporal_topk("sess-code-1", [0, 10, 20, 30, 40, 50, 60, 80])
    assert s3.temporal_jaccard_overlap == pytest.approx(1.0)
    assert s3.sticky_promoted is True
    assert s3.sticky_hit_streak == 2
    # Page 80 has streak 2 while {0,10,20,30,40,50,60} have streak 3 -> 80 ranks last.
    assert s3.sticky_hot_pages[-1] == 80

    decision = cal.recommend_budget(
        "sess-code-1",
        total_committed_pages=256,
        context_tokens=262_144,
        active_batch=4,
        layer_idx=0,
    )
    assert decision.mode == "quest_sparse"
    assert decision.effective_top_k_pages == 64
    assert decision.sticky_promoted is True
    assert decision.reason == "hisparse_sticky_hot_set"
    assert decision.temporal_jaccard_overlap == pytest.approx(1.0)
    assert set(decision.sticky_hot_pages) == {0, 10, 20, 30, 40, 50, 60, 80}

    # Step 4 topic shift -> low Jaccard (2 / 14 = 0.1428 < 0.75) clears sticky hot set immediately.
    s4 = cal.observe_temporal_topk("sess-code-1", [0, 10, 101, 102, 103, 104, 105, 106])
    assert s4.temporal_jaccard_overlap == pytest.approx(2.0 / 14.0)
    assert s4.sticky_promoted is False
    assert s4.sticky_hit_streak == 0
    assert s4.sticky_hot_pages == ()

    dec_shifted = cal.recommend_budget(
        "sess-code-1",
        total_committed_pages=256,
        context_tokens=262_144,
        active_batch=4,
        layer_idx=0,
    )
    assert dec_shifted.mode == "quest_sparse"
    assert dec_shifted.sticky_promoted is False
    assert dec_shifted.sticky_hot_pages == ()
    assert dec_shifted.reason == "compiled_sparse_budget"


def test_hisparse_dense_fallback_for_critical_layers_and_short_context():
    cal = qcal_mod.QuestPageBudgetCalibrator()

    # L < 65,536 tokens automatically falls back to dense attention.
    short_dec = cal.recommend_budget(
        "sess-short",
        total_committed_pages=63,
        context_tokens=65_535,
        active_batch=16,
        layer_idx=0,
    )
    assert short_dec.mode == "full_attention"
    assert short_dec.reason == "below_min_context_tokens"
    assert short_dec.pages_skipped == 0

    # At L == 65,536 on a non-critical layer, Quest sparse activates.
    long_non_crit = cal.recommend_budget(
        "sess-long",
        total_committed_pages=64,
        context_tokens=65_536,
        active_batch=4,
        layer_idx=0,
    )
    assert long_non_crit.mode == "quest_sparse"
    assert long_non_crit.effective_top_k_pages == 16

    # Default critical retrieval global layers (2, 3, 4) fall back to exact dense attention.
    for crit_layer in qcal_mod.DEFAULT_CRITICAL_RETRIEVAL_GLOBAL_LAYERS:
        dec = cal.recommend_budget(
            "sess-long",
            total_committed_pages=256,
            context_tokens=262_144,
            active_batch=24,
            layer_idx=crit_layer,
        )
        assert dec.mode == "full_attention"
        assert dec.reason == "critical_retrieval_layer_dense_fallback"

    # Explicit is_critical_layer=True also forces dense fallback on any layer.
    explicit_crit = cal.recommend_budget(
        "sess-long",
        total_committed_pages=256,
        context_tokens=262_144,
        active_batch=24,
        layer_idx=0,
        is_critical_layer=True,
    )
    assert explicit_crit.mode == "full_attention"
    assert explicit_crit.reason == "critical_retrieval_layer_dense_fallback"

    hs = cal.hisparse_stats()
    assert hs["short_context_dense_fallbacks"] == 1
    assert hs["critical_layer_dense_fallbacks"] == len(qcal_mod.DEFAULT_CRITICAL_RETRIEVAL_GLOBAL_LAYERS) + 1


def test_hisparse_itl_squeeze_budget_scaling_under_high_concurrency_load():
    cal = qcal_mod.QuestPageBudgetCalibrator()

    # Below B=12 (B=8, L=256K): standard 0.25 ratio -> 64 pages (4x reduction).
    dec_b8 = cal.recommend_budget(
        "agent-1",
        total_committed_pages=256,
        context_tokens=262_144,
        active_batch=8,
        layer_idx=1,
    )
    assert dec_b8.mode == "quest_sparse"
    assert dec_b8.effective_top_k_pages == 64
    assert dec_b8.itl_squeezed is False

    # High concurrency B=16, L=256K (>= 131,072): ITL squeeze tightens 64 -> 32 pages (8x bandwidth cut!).
    dec_b16 = cal.recommend_budget(
        "agent-1",
        total_committed_pages=256,
        context_tokens=262_144,
        active_batch=16,
        layer_idx=1,
    )
    assert dec_b16.mode == "quest_sparse"
    assert dec_b16.effective_top_k_pages == 32
    assert dec_b16.itl_squeezed is True
    assert dec_b16.hbm_bandwidth_savings_ratio == pytest.approx(224.0 / 256.0)
    assert dec_b16.reason == "itl_squeeze_sparse_budget"

    # High concurrency B=16, L=128K (128 pages): 32 -> 16 pages (8x bandwidth cut!).
    dec_128k = cal.recommend_budget(
        "agent-2",
        total_committed_pages=128,
        context_tokens=131_072,
        active_batch=16,
        layer_idx=5,
    )
    assert dec_128k.mode == "quest_sparse"
    assert dec_128k.effective_top_k_pages == 16
    assert dec_128k.itl_squeezed is True

    # Below L=131,072 (e.g. 96K = 96 pages) at B=16: ITL squeeze does NOT trigger.
    dec_96k = cal.recommend_budget(
        "agent-3",
        total_committed_pages=96,
        context_tokens=98_304,
        active_batch=16,
        layer_idx=5,
    )
    assert dec_96k.mode == "quest_sparse"
    assert dec_96k.effective_top_k_pages == 32
    assert dec_96k.itl_squeezed is False

    # Degraded recall overrides ITL squeeze so coherence is never sacrificed.
    cal.observe_step_recall_proxy("agent-low-recall", topk_score_mass_coverage=0.55)
    dec_degraded = cal.recommend_budget(
        "agent-low-recall",
        total_committed_pages=256,
        context_tokens=262_144,
        active_batch=24,
        layer_idx=1,
    )
    assert dec_degraded.itl_squeezed is False
    assert dec_degraded.effective_top_k_pages > 64

    # Combined sticky hot-set + ITL squeeze across 25 concurrent 250K-300K sessions.
    for i in range(25):
        sid = f"claude-agent-{i}"
        base_pages = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36]
        cal.observe_temporal_topk(sid, base_pages)
        cal.observe_temporal_topk(sid, base_pages[:-1] + [40])  # Jaccard 9/11 = 0.818 >= 0.75
        dec = cal.recommend_budget(
            sid,
            total_committed_pages=256,
            context_tokens=262_144,
            active_batch=25,
            layer_idx=6,
        )
        assert dec.mode == "quest_sparse"
        assert dec.effective_top_k_pages == 32
        assert dec.sticky_promoted is True
        assert dec.itl_squeezed is True
        assert dec.reason == "hisparse_sticky_itl_squeeze"

    stats = cal.stats()
    assert stats["quest_sparse_decisions"] >= 28
    assert "hisparse" in stats
    assert stats["hisparse"]["sticky_hot_set_promotions"] >= 25
    assert stats["hisparse"]["itl_squeeze_decisions"] >= 27
    assert stats["hisparse"]["average_temporal_jaccard_overlap"] > 0.75


def test_hisparse_calibrator_input_validation():
    cal = qcal_mod.QuestPageBudgetCalibrator()
    with pytest.raises(ValueError):
        cal.observe_temporal_topk("s", [-1, 2])
    with pytest.raises(ValueError):
        cal.observe_temporal_topk("s", [True, 2])
    with pytest.raises(ValueError):
        cal.recommend_budget("s", total_committed_pages=64, active_batch=0)
    with pytest.raises(ValueError):
        cal.recommend_budget("s", total_committed_pages=64, context_tokens=-1)
    with pytest.raises(ValueError):
        cal.recommend_budget("s", total_committed_pages=64, layer_idx=-1)


# ---------------------------------------------------------------------------
# 2. Vectorized MXU AABB Scoring, Causal Masking, Zero-NaN & Critical Bypass
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("basis", ["rope", "fwht"])
@pytest.mark.parametrize("q_len", [1, 8])
def test_mxu_aabb_scoring_matches_naive_5d_reference_exact(basis: str, q_len: int):
    key = jax.random.PRNGKey(2026 + q_len)
    bsz, h_kv, groups, head_dim = 4, 2, 6, 128
    pool_sz, max_pages = 40, 32
    k = jax.random.normal(jax.random.fold_in(key, 1), (pool_sz, h_kv, 32, head_dim), dtype=jnp.float32)
    q = jax.random.normal(jax.random.fold_in(key, 2), (bsz, q_len, h_kv, groups, head_dim), dtype=jnp.float32)
    if basis == "fwht":
        k = fwht_rotate_128(k, dtype=jnp.float32)
        q = fwht_rotate_128(q, dtype=jnp.float32)
    k_min, k_max = qk.compute_page_k_bounds_v3(k, dtype=jnp.float32)
    bt = jnp.broadcast_to(jnp.arange(1, max_pages + 1, dtype=jnp.int32)[None, :], (bsz, max_pages))
    nfar = jnp.array([max_pages, 16, 4, 1], dtype=jnp.int32)

    got = jax.jit(qk.score_quest_far_pages_v3)(q, k_min, k_max, bt, nfar)

    # Naive 5D reference
    q32 = q.transpose(0, 2, 1, 3, 4).reshape(bsz, h_kv, q_len * groups, head_dim)
    kmin_g = k_min[bt].transpose(0, 2, 1, 3)
    kmax_g = k_max[bt].transpose(0, 2, 1, 3)
    ref_ub = jnp.max(
        jnp.sum(
            jnp.maximum(
                q32[:, :, :, None, :] * kmin_g[:, :, None, :, :],
                q32[:, :, :, None, :] * kmax_g[:, :, None, :, :],
            ),
            axis=-1,
        ),
        axis=2,
    )
    for b in range(bsz):
        nf = int(nfar[b])
        assert float(got[b, 0, 0]) == pytest.approx(float(qk.QUEST_SINK_SCORE))
        if nf > 1:
            np.testing.assert_allclose(
                np.asarray(got[b, :, 1:nf]),
                np.asarray(ref_ub[b, :, 1:nf]),
                rtol=1e-5,
                atol=1e-4,
            )
        if nf < max_pages:
            assert np.all(np.asarray(got[b, :, nf:]) == float(qk.QUEST_NEG_INF))


def test_aabb_scoring_zero_nans_on_unfilled_and_corrupted_pages_and_causal_masking():
    bsz, q_len, h_kv, groups, head_dim = 3, 4, 2, 6, 128
    pool_sz, max_pages = 20, 12

    bounds = qk.alloc_quest_page_bounds_v3(1, pool_sz, h_kv, head_dim, dtype=jnp.float32)
    # Write ONLY pages 1..6 with negative keys (dot products with +1 query are negative!).
    # Pages 7..19 remain unfilled (+inf / -inf) and MUST NOT outscore written negative pages or emit NaN!
    k_neg = jnp.full((6, h_kv, head_dim), -2.0, dtype=jnp.float32)
    bounds = qk.update_quest_page_bounds_scatter_v3(
        bounds, 0, k_neg, jnp.arange(1, 7, dtype=jnp.int32)
    )
    # Inject a NaN on masked token into scatter — must be ignored cleanly.
    k_nan = jnp.full((1, h_kv, head_dim), jnp.nan, dtype=jnp.float32)
    bounds = qk.update_quest_page_bounds_scatter_v3(
        bounds, 0, k_nan, jnp.array([2], dtype=jnp.int32), valid_mask=jnp.array([False])
    )
    assert bool(jnp.all(jnp.isfinite(bounds.k_min[0, 1:7])))

    q = jnp.ones((bsz, q_len, h_kv, groups, head_dim), dtype=jnp.float32)
    # Inject NaN into padded query row 2 — must produce zero NaNs.
    q = q.at[2, 0, 0, 0, 0].set(jnp.nan)
    bt = jnp.broadcast_to(jnp.arange(1, max_pages + 1, dtype=jnp.int32)[None, :], (bsz, max_pages))
    nfar = jnp.array([10, 10, 10], dtype=jnp.int32)
    # Row 0: at token 3072 -> pages 0..3 causally visible, pages >= 4 strictly future!
    # Row 1: at token 9000 -> pages 0..8 visible, pages 6..8 unfilled (+inf/-inf) -> masked!
    # Row 2: padded slot with q_pos = -1 -> ALL pages causally masked!
    q_pos = jnp.array(
        [
            [3072, 3073, 3074, 3075],
            [9000, 9001, 9002, 9003],
            [-1, -1, -1, -1],
        ],
        dtype=jnp.int32,
    )

    scores = jax.jit(
        lambda qq, mn, mx, b, nf, qp: qk.score_quest_far_pages_v3(
            qq, mn, mx, b, nf, q_positions=qp, page_size=1024
        )
    )(q, bounds.k_min[0], bounds.k_max[0], bt, nfar, q_pos)

    assert bool(jnp.all(jnp.isfinite(scores))), "NaN/Inf leaked from score_quest_far_pages_v3!"
    # Row 0: pages 0..3 valid (page 0 sink = +1e30, pages 1..3 = -256.0), pages >= 4 masked (-1e30)
    assert float(scores[0, 0, 0]) == pytest.approx(float(qk.QUEST_SINK_SCORE))
    assert np.allclose(np.asarray(scores[0, :, 1:4]), -256.0, atol=1e-3)
    assert np.all(np.asarray(scores[0, :, 4:]) == float(qk.QUEST_NEG_INF))
    # Row 1: pages 1..5 valid (-256.0); pages 6..11 unfilled (+inf/-inf) MUST be masked (-1e30)!
    assert np.allclose(np.asarray(scores[1, :, 1:6]), -256.0, atol=1e-3)
    assert np.all(np.asarray(scores[1, :, 6:]) == float(qk.QUEST_NEG_INF))
    # Row 2: padded slot (q_pos < 0) -> every page masked to -1e30!
    assert np.all(np.asarray(scores[2]) == float(qk.QUEST_NEG_INF))

    # Top-K selector MUST NOT leak causally masked or unfilled pages into physical block table!
    sel = jax.jit(lambda s, b: qk.select_quest_topk_block_tables_v3(s, b, top_k_pages=8))(scores, bt)
    assert sel[0].tolist() == [1, 2, 3, 4, 0, 0, 0, 0]
    assert sel[1].tolist() == [1, 2, 3, 4, 5, 6, 0, 0]
    assert sel[2].tolist() == [0, 0, 0, 0, 0, 0, 0, 0]


def test_hisparse_selector_critical_layer_bypass_sticky_boost_and_jit_scan_lowering():
    key = jax.random.PRNGKey(99)
    num_layers, pool_sz, max_pages = 8, 128, 96
    bsz, q_len, h_kv, groups, head_dim = 2, 2, 2, 6, 128

    k_min = jax.random.normal(jax.random.fold_in(key, 1), (num_layers, pool_sz, h_kv, head_dim), dtype=jnp.bfloat16) - 0.5
    k_max = k_min + jnp.bfloat16(1.0)
    q = jax.random.normal(jax.random.fold_in(key, 2), (bsz, q_len, h_kv, groups, head_dim), dtype=jnp.float32)

    bt = jnp.broadcast_to(jnp.arange(1, max_pages + 1, dtype=jnp.int32)[None, :], (bsz, max_pages))
    # Row 0: 80 pages (81,920 tokens >= 65,536 -> sparse on non-critical layers).
    # Row 1: 40 pages (40,960 tokens < 65,536 -> dense bypass even on non-critical layers!).
    nfar = jnp.array([80, 40], dtype=jnp.int32)
    q_pos = jnp.array([[85_000, 85_001], [45_000, 45_001]], dtype=jnp.int32)
    crit_mask = jnp.array([False, False, True, True, True, False, False, False], dtype=bool)
    sticky_pages = jnp.array([[10, 20, 30, 0], [10, 20, 0, 0]], dtype=jnp.int32)
    sticky_active = jnp.array([True, False], dtype=bool)

    @jax.jit
    def _scan_all_layers(q_in, mn_all, mx_all, bt_in, nf_in, qp_in, cmask, hot, hact):
        def _step(carry, layer_i):
            sel_bt, eff_nf = qk.select_hisparse_quest_block_tables_v3(
                q_in,
                mn_all[layer_i],
                mx_all[layer_i],
                bt_in,
                nf_in,
                top_k_pages=16,
                q_positions=qp_in,
                page_size=1024,
                min_sparse_pages=64,
                layer_idx=layer_i,
                critical_layer_mask=cmask,
                sticky_hot_pages=hot,
                sticky_active=hact,
                preserve_full_width=True,
            )
            return carry, (sel_bt, eff_nf)

        _, outs = jax.lax.scan(_step, None, jnp.arange(num_layers, dtype=jnp.int32))
        return outs

    all_bt, all_nf = _scan_all_layers(q, k_min, k_max, bt, nfar, q_pos, crit_mask, sticky_pages, sticky_active)
    assert all_bt.shape == (num_layers, bsz, max_pages)
    assert all_nf.shape == (num_layers, bsz)

    for l_idx in range(num_layers):
        if l_idx in (2, 3, 4):
            # Critical layers bypass sparse pruning for BOTH rows!
            assert int(all_nf[l_idx, 0]) == 80
            assert int(all_nf[l_idx, 1]) == 40
            np.testing.assert_array_equal(np.asarray(all_bt[l_idx, 0, :80]), np.arange(1, 81, dtype=np.int32))
            assert np.all(np.asarray(all_bt[l_idx, 0, 80:]) == 0)
        else:
            # Non-critical layers: row 0 (>= 64 pages) pruned to 16 with sticky hot pages kept!
            assert int(all_nf[l_idx, 0]) == 16
            sel_row0 = set(int(p) for p in all_bt[l_idx, 0, :16])
            assert {1, 10, 20, 30}.issubset(sel_row0)  # sink (phys 1) + promoted sticky hot pages
            assert np.all(np.asarray(all_bt[l_idx, 0, 16:]) == 0)
            # Row 1 (< 64 pages = L < 65,536) stays 100% dense!
            assert int(all_nf[l_idx, 1]) == 40
            np.testing.assert_array_equal(np.asarray(all_bt[l_idx, 1, :40]), np.arange(1, 41, dtype=np.int32))

    # Vectorized JAX Jaccard overlap check (handles duplicates, zeros, empty sets, zero NaNs).
    prev_bt = jnp.array([[1, 2, 3, 4, 0, 0], [0, 0, 0, 0, 0, 0], [5, 5, 6, 0, 0, 0]], dtype=jnp.int32)
    curr_bt = jnp.array([[1, 2, 3, 5, 0, 0], [0, 0, 0, 0, 0, 0], [5, 6, 6, 0, 0, 0]], dtype=jnp.int32)
    jacc = jax.jit(qk.compute_page_jaccard_overlap_v3)(prev_bt, curr_bt)
    assert bool(jnp.all(jnp.isfinite(jacc)))
    np.testing.assert_allclose(np.asarray(jacc), np.array([3.0 / 5.0, 0.0, 1.0], dtype=np.float32), atol=1e-6)

    # Per-head reference attention (zero Python loops, correct (B, H, K) multi-head gather).
    k_pg = jax.random.normal(jax.random.fold_in(key, 3), (16, h_kv, 8, head_dim), dtype=jnp.float32)
    v_pg = jax.random.normal(jax.random.fold_in(key, 4), (16, h_kv, 8, head_dim), dtype=jnp.float32)
    mn_p, mx_p = qk.compute_page_k_bounds_v3(k_pg, dtype=jnp.float32)
    bt_s = jnp.broadcast_to(jnp.arange(1, 9, dtype=jnp.int32)[None, :], (bsz, 8))
    out_ph = jax.jit(
        lambda qq: qk.quest_sparse_far_attention_ref_v3(
            qq, k_pg, v_pg, bt_s, jnp.array([8, 8], dtype=jnp.int32), mn_p, mx_p,
            top_k_pages=4, per_kv_head=True,
        )
    )(q)
    assert out_ph.shape == (bsz, q_len, h_kv, groups, head_dim)
    assert bool(jnp.all(jnp.isfinite(out_ph)))


# ---------------------------------------------------------------------------
# 3. Hybrid-INT4 HBM Page-Pool Capacity Projection & Hysteresis Quality Guard
# ---------------------------------------------------------------------------
def test_project_global_pages_matches_v5p_hbm_budget_and_quantifies_hybrid_int4_gain():
    # Exact match against `compute_v3_hbm_kv_budget` on a 95.73 GiB v5p-8 chip (54.2 GiB weights).
    class _MockV5PDevice:
        def memory_stats(self):
            return {"bytes_limit": int(95.73 * 1024**3), "bytes_in_use": int(54.2 * 1024**3)}

    devs = [_MockV5PDevice()] * 4
    b_int8 = compute_v3_hbm_kv_budget(devs, max_slots=32, has_dspark=True, kv_dtype_bytes=1.0, include_hybrid_near_ring=False)
    b_hyb = compute_v3_hbm_kv_budget(devs, max_slots=32, has_dspark=True, kv_dtype_bytes=0.5, include_hybrid_near_ring=True)
    b_int4 = compute_v3_hbm_kv_budget(devs, max_slots=32, has_dspark=True, kv_dtype_bytes=0.5, include_hybrid_near_ring=False)

    avail_base = int(b_int8["available_kv_bytes"])
    caps = kv_router_mod.compare_kv_mode_capacities(avail_base, max_slots=32, has_dspark=True)

    assert caps["int8"].bytes_per_page == b_int8["bytes_per_page"] == 5_308_416
    assert caps["hybrid_int4"].bytes_per_page == b_hyb["bytes_per_page"] == 3_211_264
    assert caps["hybrid_int4"].hybrid_near_ring_bytes == 281_419_776
    assert caps["int8"].projected_pages == b_int8["recommended_pages"]
    assert caps["hybrid_int4"].projected_pages == b_hyb["recommended_pages"]
    assert caps["int4"].projected_pages == b_int4["recommended_pages"]

    # Hybrid-INT4 saves ~39.5% bytes/page and delivers >1.6x resident pages & concurrent 256K sessions!
    hyb = caps["hybrid_int4"]
    assert 0.38 <= hyb.bytes_saved_per_page_ratio <= 0.45
    assert hyb.page_gain > 0
    assert hyb.page_gain_ratio > 1.60
    assert hyb.max_concurrent_sessions_at_context > hyb.baseline_concurrent_sessions_at_context
    assert hyb.projected_tokens == hyb.projected_pages * 1024

    # Router convenience method & optional Quest bounds accounting (8 KiB/page).
    router = kv_router_mod.HybridKVPrecisionRouterV3()
    proj_router = router.project_global_pages(avail_base, "hybrid_int4", include_quest_bounds=True)
    assert proj_router.bytes_per_page == hyb.bytes_per_page + 8192

    # Invalid mode or negative budget rejected cleanly.
    with pytest.raises(ValueError, match="Unsupported kv_mode"):
        kv_router_mod.project_global_pages(avail_base, "fp8")
    with pytest.raises(ValueError):
        kv_router_mod.project_global_pages(-1, "hybrid_int4")


def test_quality_guard_hysteresis_deadband_and_initial_canary_gate():
    # Distinct trip (< 0.992 or KL > 0.03) vs recovery (>= 0.996 and KL <= 0.015) deadband!
    router = kv_router_mod.HybridKVPrecisionRouterV3(
        min_ab_cosine_similarity=0.992,
        max_ab_kl_divergence=0.03,
        recover_ab_cosine_similarity=0.996,
        recover_ab_kl_divergence=0.015,
        trip_consecutive_failures=2,
        recovery_consecutive_passes=3,
    )

    # Deadband sample (0.994, 0.02) keeps closed circuit closed.
    assert router.record_quality_canary(0.994, 0.02) is True
    # Single finite failure increments streak to 1 without tripping (requires 2 consecutive).
    assert router.record_quality_canary(0.985, 0.04) is True
    assert router.quality_guard_state().current_failure_streak == 1
    # Second consecutive finite failure trips circuit open!
    assert router.record_quality_canary(0.985, 0.04) is False
    st = router.quality_guard_state()
    assert st.circuit_open is True
    assert st.total_trips == 1

    # Deadband samples (0.994, 0.02) CANNOT recover open circuit (prevents chattering!).
    for _ in range(5):
        assert router.record_quality_canary(0.994, 0.02) is False
    assert router.quality_guard_state().current_passing_streak == 0
    assert router.select_precision(prompt_tokens=200_000, free_hbm_ratio=0.10).reason == "quality_canary_circuit_open"

    # Strict recovery requires 3 consecutive samples >= 0.996 and KL <= 0.015.
    assert router.record_quality_canary(0.997, 0.010) is False
    assert router.record_quality_canary(0.998, 0.010) is False
    assert router.record_quality_canary(0.997, 0.012) is True
    st_rec = router.quality_guard_state()
    assert st_rec.circuit_open is False
    assert st_rec.total_recoveries == 1

    # Non-finite telemetry ALWAYS fails closed immediately even with trip_consecutive_failures=2.
    assert router.record_quality_canary(float("nan"), 0.01) is False
    assert router.quality_guard_state().circuit_open is True
    assert router.quality_guard_state().last_cosine_similarity is None

    # Optional initial canary warmup gate starts closed until 2 passing samples arrive.
    gated = kv_router_mod.HybridKVPrecisionRouterV3(
        require_initial_canary_pass=True,
        recovery_consecutive_passes=2,
    )
    assert gated.select_precision(prompt_tokens=200_000, free_hbm_ratio=0.10).kv_mode == "int8"
    assert gated.record_quality_canary(0.996, 0.01) is False
    assert gated.record_quality_canary(0.996, 0.01) is True
    assert gated.select_precision(prompt_tokens=200_000, free_hbm_ratio=0.10).kv_mode == "hybrid_int4"


# ---------------------------------------------------------------------------
# 4. CLI Production Flags, Auto KV Mode & Cython Compatibility
# ---------------------------------------------------------------------------
def test_cli_kv_modes_and_new_production_flags_and_env_overrides():
    # Default stays strictly compatible with permanent fast-path invariants.
    default_cfg = cli_mod.parse_server_args(["--model", "gs://bucket/m.gguf"], environ={})
    assert default_cfg.kv_mode == "int8"
    assert default_cfg.compact_snapshots is False
    assert default_cfg.hicache_write_through is True
    assert default_cfg.quest_min_context_tokens == 65_536

    # Explicit kv modes (case/whitespace normalized) + 'auto' resolution.
    for mode in ("int8", "int4", "hybrid_int4", " HYBRID_INT4 "):
        cfg = cli_mod.parse_server_args(["--model", "m.gguf", "--kv-mode", mode], environ={})
        assert cfg.kv_mode == mode.strip().lower()

    # --kv-mode auto selects hybrid_int4 for high-concurrency long-context, int8 for small batch/context.
    cfg_auto_hi = cli_mod.parse_server_args(
        ["--model", "m.gguf", "--kv-mode", "auto", "--max-batch-size", "24", "--max-context", "327680"],
        environ={},
    )
    assert cfg_auto_hi.kv_mode == "hybrid_int4"
    cfg_auto_lo = cli_mod.parse_server_args(
        ["--model", "m.gguf", "--kv-mode", "auto", "--max-batch-size", "4", "--max-context", "327680"],
        environ={},
    )
    assert cfg_auto_lo.kv_mode == "int8"

    # BooleanOptionalAction flags and env fallbacks.
    cfg_flags = cli_mod.parse_server_args(
        [
            "--model", "m.gguf",
            "--compact-snapshots",
            "--no-hicache-write-through",
            "--quest-min-context-tokens", "98304",
        ],
        environ={},
    )
    assert cfg_flags.compact_snapshots is True
    assert cfg_flags.hicache_write_through is False
    assert cfg_flags.quest_min_context_tokens == 98_304

    cfg_env = cli_mod.parse_server_args(
        ["--model", "m.gguf"],
        environ={
            "TORAD_TPU_KV_MODE": "hybrid_int4",
            "TORAD_TPU_COMPACT_SNAPSHOTS": "1",
            "TORAD_TPU_HICACHE_WRITE_THROUGH": "false",
            "TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS": "131072",
        },
    )
    assert cfg_env.kv_mode == "hybrid_int4"
    assert cfg_env.compact_snapshots is True
    assert cfg_env.hicache_write_through is False
    assert cfg_env.quest_min_context_tokens == 131_072

    # CLI flag overrides env var cleanly.
    cfg_override = cli_mod.parse_server_args(
        ["--model", "m.gguf", "--no-compact-snapshots", "--hicache-write-through"],
        environ={
            "TORAD_TPU_COMPACT_SNAPSHOTS": "1",
            "TORAD_TPU_HICACHE_WRITE_THROUGH": "0",
        },
    )
    assert cfg_override.compact_snapshots is False
    assert cfg_override.hicache_write_through is True

    # Invalid values rejected cleanly.
    with pytest.raises(ValueError, match="--quest-min-context-tokens"):
        cli_mod.parse_server_args(["--quest-min-context-tokens", "-1"], environ={})
    with pytest.raises(ValueError, match="TORAD_TPU_COMPACT_SNAPSHOTS"):
        cli_mod.parse_server_args([], environ={"TORAD_TPU_COMPACT_SNAPSHOTS": "maybe"})
    with pytest.raises(ValueError, match="Unsupported --kv-mode"):
        cli_mod.parse_server_args(["--kv-mode", "bogus_mode"], environ={})


def test_cli_main_syncs_env_and_forwards_optional_server_kwargs(monkeypatch):
    import os
    from models.inkling2_small.serving import http_app as http_mod

    captured: dict[str, object] = {}

    def _fake_run_v3(
        *,
        model_source,
        kv_mode,
        compact_snapshots=False,
        hicache_write_through=True,
        quest_min_context_tokens=65536,
        **_kw,
    ):
        captured["model_source"] = model_source
        captured["kv_mode"] = kv_mode
        captured["compact_snapshots"] = compact_snapshots
        captured["hicache_write_through"] = hicache_write_through
        captured["quest_min_context_tokens"] = quest_min_context_tokens
        captured["env_compact"] = os.environ.get("TORAD_TPU_COMPACT_SNAPSHOTS")
        captured["env_hicache"] = os.environ.get("TORAD_TPU_HICACHE_WRITE_THROUGH")
        captured["env_quest_min"] = os.environ.get("TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS")
        return 0

    monkeypatch.setattr(http_mod, "run_v3_gguf_server", _fake_run_v3)
    rc = cli_mod.main(
        [
            "--model", "gs://bucket/inkling2.gguf",
            "--kv-mode", "hybrid_int4",
            "--compact-snapshots",
            "--no-hicache-write-through",
            "--quest-min-context-tokens", "81920",
        ]
    )
    assert rc == 0
    assert captured == {
        "model_source": "gs://bucket/inkling2.gguf",
        "kv_mode": "hybrid_int4",
        "compact_snapshots": True,
        "hicache_write_through": False,
        "quest_min_context_tokens": 81_920,
        "env_compact": "1",
        "env_hicache": "0",
        "env_quest_min": "81920",
    }


def test_all_l4_modules_preserve_cython_directive_and_translate_cleanly(tmp_path: Path):
    modules = (qcal_mod, qk, kv_router_mod, cli_mod)
    for mod in modules:
        src = Path(mod.__file__)
        first_line = src.read_text(encoding="utf-8").splitlines()[0]
        assert first_line == "# cython: annotation_typing=False", f"Missing directive in {src}"

    pytest.importorskip("Cython")
    from Cython.Build import cythonize

    staged: list[Path] = []
    for mod in modules:
        src = Path(mod.__file__)
        dst = tmp_path / src.name
        shutil.copyfile(src, dst)
        staged.append(dst)

    cythonize(
        [str(p) for p in staged],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    for dst in staged:
        assert dst.with_suffix(".c").stat().st_size > 0
