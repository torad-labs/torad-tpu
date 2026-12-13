"""Unit & CPU-interpret tests for M2 tooling, M3 Leviathan oracle, and Phase 4 Q1-Q3 ablations."""

from __future__ import annotations

import math
import re

import jax.numpy as jnp
import numpy as np
import pytest

from torad_tpu.kernels.attention.dispatch import quantize_kv_tokens
from torad_tpu.kernels.quantization.kv import (
    fwht_rotate_128,
    quantize_kv_fwht_native_int4_v3,
)
from torad_tpu.kernels.moe.w4a8 import quantize_w4a8_jax
from torad_tpu.models.inkling2_small.config import GLOBAL_LAYER_IDS
from benchmarks.eval_m3_acceptance_oracle import (
    _build_remote_m3_tpu_script,
    compute_leviathan_oracle_from_logits,
    compute_leviathan_oracle_from_probs,
    compute_leviathan_oracle_sparse_draft,
    logits_to_probs_np,
    monte_carlo_leviathan_acceptance,
    run_cpu_interpret_seam_invariance,
)
from benchmarks.eval_q1_q3_ablations import (
    CRITICAL_GLOBAL_LAYERS,
    _build_remote_q1_q3_tpu_script,
    compute_kl_divergence_np,
    compute_q1_quest_vs_centroid_np,
    compute_q2_hbm_budget,
    compute_q3_hbm_capacity,
    round_bf16_outward_np,
)
from benchmarks.profile_m2_100k_xprof import (
    _build_remote_m2_script,
    collect_repo_dependencies,
    extract_json_payload,
)


# ---------------------------------------------------------------------------
# 1. M3 Leviathan Expected-Acceptance Oracle Math & Invariants
# ---------------------------------------------------------------------------
def test_leviathan_oracle_closed_form_identities() -> None:
    rng = np.random.default_rng(0)
    k_steps, vocab = 7, 32

    # (a) Identical distributions -> alpha == 1, E[accept] == K, E[emitted] == K + 1
    logits = rng.normal(0.0, 2.0, (3, k_steps, vocab))
    p = logits_to_probs_np(logits, temperature=0.8)
    same = compute_leviathan_oracle_from_probs(p, p)
    np.testing.assert_allclose(same.alpha, 1.0, atol=1e-12)
    np.testing.assert_allclose(same.expected_accepted_drafts, float(k_steps), atol=1e-12)
    np.testing.assert_allclose(same.expected_emitted_tokens, float(k_steps + 1), atol=1e-12)

    # (b) Disjoint supports -> alpha == 0, E[accept] == 0, E[emitted] == 1
    p_disj = np.zeros((k_steps, vocab), dtype=np.float64)
    q_disj = np.zeros((k_steps, vocab), dtype=np.float64)
    p_disj[:, : vocab // 2] = 2.0 / vocab
    q_disj[:, vocab // 2 :] = 2.0 / vocab
    disj = compute_leviathan_oracle_from_probs(p_disj, q_disj)
    np.testing.assert_allclose(disj.alpha, 0.0, atol=1e-12)
    assert disj.mean_expected_accepted_drafts == pytest.approx(0.0, abs=1e-12)
    assert disj.mean_expected_emitted_tokens == pytest.approx(1.0, abs=1e-12)

    # (c) Uniform overlap c -> exact geometric sum c * (1 - c^K) / (1 - c)
    c = 0.75
    p_c = np.zeros((k_steps, 4), dtype=np.float64)
    q_c = np.zeros((k_steps, 4), dtype=np.float64)
    p_c[:, 0], p_c[:, 1] = c, 1.0 - c
    q_c[:, 0], q_c[:, 2] = c, 1.0 - c
    res_c = compute_leviathan_oracle_from_probs(p_c, q_c)
    expected_geom = c * (1.0 - c**k_steps) / (1.0 - c)
    np.testing.assert_allclose(res_c.alpha, c, atol=1e-12)
    assert res_c.mean_expected_accepted_drafts == pytest.approx(expected_geom, abs=1e-12)


def test_leviathan_oracle_matches_monte_carlo_rejection_sampling() -> None:
    rng = np.random.default_rng(7)
    k_steps, vocab = 7, 48
    t_logits = rng.normal(0.0, 2.2, (k_steps, vocab))
    d_logits = t_logits + rng.normal(0.0, 0.65, (k_steps, vocab))
    p = logits_to_probs_np(t_logits, temperature=0.8)
    q = logits_to_probs_np(d_logits, temperature=0.8)

    analytic = compute_leviathan_oracle_from_probs(p, q).mean_expected_accepted_drafts
    mc = monte_carlo_leviathan_acceptance(p, q, n_trials=40000, seed=42)
    assert abs(analytic - mc) < 0.035, f"Analytic E[accept]={analytic:.4f} vs MC={mc:.4f}"


def test_leviathan_oracle_temperature_top_p_top64_and_c8_proxy_gap() -> None:
    rng = np.random.default_rng(13)
    k_steps, vocab = 7, 256
    t_logits = rng.normal(0.0, 2.0, (2, k_steps, vocab))
    d_logits = t_logits + rng.normal(0.0, 0.5, (2, k_steps, vocab))

    # Greedy matches exact prefix-match count
    g_res = compute_leviathan_oracle_from_logits(t_logits, d_logits, temperature=0.0, draft_top_k=64)
    t_arg = np.argmax(t_logits, axis=-1)
    d_arg = np.argmax(d_logits, axis=-1)
    expected_prefix = np.sum(np.cumprod((t_arg == d_arg).astype(np.float64), axis=-1), axis=-1)
    np.testing.assert_allclose(g_res.expected_accepted_drafts, expected_prefix, atol=1e-12)

    # Sparse Top-64 candidate oracle matches dense draft_top_k=64 oracle to machine precision
    dense_res = compute_leviathan_oracle_from_logits(
        t_logits, d_logits, temperature=0.8, top_p=0.95, draft_top_k=64, target_top_k=None
    )
    p_full = logits_to_probs_np(t_logits, temperature=0.8, top_p=0.95, top_k=None)
    q_full64 = logits_to_probs_np(d_logits, temperature=0.8, top_p=0.95, top_k=64)
    # Extract the top-64 ids and their probabilities from d_logits
    idx64 = np.argsort(-d_logits, axis=-1)[..., :64]
    qp64 = np.take_along_axis(q_full64, idx64, axis=-1)
    sparse_res = compute_leviathan_oracle_sparse_draft(p_full, idx64, qp64)
    np.testing.assert_allclose(sparse_res.alpha, dense_res.alpha, atol=1e-12)
    np.testing.assert_allclose(
        sparse_res.expected_accepted_drafts, dense_res.expected_accepted_drafts, atol=1e-12
    )

    # C8 contrast: a confident-but-wrong drafter has high top1 proxy (~6.5) but ~0 Leviathan acceptance
    p_sharp = np.zeros((k_steps, 16), dtype=np.float64)
    q_wrong = np.zeros((k_steps, 16), dtype=np.float64)
    p_sharp[:, 0] = 0.99
    p_sharp[:, 1:] = 0.01 / 15.0
    q_wrong[:, 1] = 0.99
    q_wrong[:, 2:] = 0.01 / 14.0
    c8_res = compute_leviathan_oracle_from_probs(p_sharp, q_wrong)
    assert c8_res.mean_expected_accepted_drafts < 0.02
    assert float(np.sum(c8_res.naive_top1_proxy)) > 6.5


def test_m3_batch_seam_invariance_cpu_interpret_b1_vs_b8_cold_and_resumed() -> None:
    """Prove B=1 vs B=8 invariance (cold & resumed) across trunk + DSpark + SWA Pallas/XLA seam."""
    res = run_cpu_interpret_seam_invariance(draft_k=7, vocab_eval=256, seed=123)
    for mode in ("cold", "resumed"):
        m = res[mode]
        assert m["swa_ring_k_bit_exact"] is True, f"{mode}: SWA ring K Pallas vs XLA mismatch"
        assert m["swa_ring_v_bit_exact"] is True, f"{mode}: SWA ring V Pallas vs XLA mismatch"
        assert m["target_logits_max_abs"] < 1e-3, f"{mode}: target_logits_max_abs={m['target_logits_max_abs']}"
        assert m["draft_logits_max_abs"] < 1e-3, f"{mode}: draft_logits_max_abs={m['draft_logits_max_abs']}"
        assert m["greedy_delta_e_accept"] < 1e-3, f"{mode}: greedy gap={m['greedy_delta_e_accept']}"
        assert m["stoch_top64_delta_e_accept"] < 1e-3, f"{mode}: stoch gap={m['stoch_top64_delta_e_accept']}"


# ---------------------------------------------------------------------------
# 2. Phase 4 (Q1-Q3) Ablation Invariants
# ---------------------------------------------------------------------------
def test_q1_outward_bf16_bounds_zero_upper_bound_violations() -> None:
    rng = np.random.default_rng(101)
    # Include positive, negative, tiny subnormals, and exact zero values
    vals = rng.normal(0.0, 2.5, (16, 128)).astype(np.float32)
    lo_f32 = vals - np.abs(rng.normal(0.0, 0.5, (16, 128)).astype(np.float32))
    hi_f32 = vals + np.abs(rng.normal(0.0, 0.5, (16, 128)).astype(np.float32))
    lo_f32[0, 0], hi_f32[0, 0] = 0.0, 0.0
    lo_f32[0, 1], hi_f32[0, 1] = -1e-40, 1e-40

    lo_out, hi_out = round_bf16_outward_np(lo_f32, hi_f32)
    assert np.all(lo_out <= lo_f32), "Outward bf16 lower bound exceeded true float32 minimum!"
    assert np.all(hi_out >= hi_f32), "Outward bf16 upper bound fell below true float32 maximum!"


def test_q1_quest_box_vs_centroid_at_page_size_1024() -> None:
    res = compute_q1_quest_vs_centroid_np(
        num_pages=64,
        page_size=1024,
        head_dim=128,
        top_k_pages=8,
        topic_shift_tau=0.5,
        n_queries=6,
        seed=42,
    )
    assert res["outward_ub_violations"] == 0
    assert res["median_box_overstatement_ratio"] > 2.0
    assert res["passes_098_gate_box"] is False
    assert res["centroid_recall"] >= res["box_outward_recall"]


def test_q2_hbm_budget_and_w4a8_group_size_kl_ordering() -> None:
    hbm = compute_q2_hbm_budget()
    assert hbm["delta_raw_gib_per_chip"] == pytest.approx(1.8984, abs=1e-3)
    assert hbm["delta_tp4_pad8_gib_per_chip"] == pytest.approx(2.5312, abs=1e-3)
    assert hbm["projected_peak_raw_gib"] > 94.5
    assert hbm["headroom_consumed_raw_pct"] > 60.0

    # Verify KL divergence properties
    rng = np.random.default_rng(202)
    ref = rng.normal(0.0, 2.0, (16, 128))
    self_kl = compute_kl_divergence_np(ref, ref)
    assert self_kl["kl_mean"] == pytest.approx(0.0, abs=1e-12)
    assert self_kl["top1_agreement"] == pytest.approx(1.0, abs=1e-12)

    # Real `quantize_w4a8_jax`: G=32 has strictly lower weight reconstruction error than G=96
    w = jnp.asarray(rng.normal(0.0, 0.05, (4, 576, 256)), dtype=jnp.float32)
    # Inject sparse channel outliers like real MoE down-proj weights
    mask = jnp.asarray(rng.random(w.shape) < 0.02, dtype=jnp.float32)
    w = w * (1.0 + 4.0 * mask)

    def _rec_err(g: int) -> float:
        wi4, sc = quantize_w4a8_jax(w, group_size=g, mse_clip_search=True)
        ng = 576 // g
        rec = (wi4.astype(jnp.float32).reshape(4, ng, g, 256) * sc.astype(jnp.float32)[:, :, None, :]).reshape(w.shape)
        return float(jnp.linalg.norm(rec - w) / jnp.linalg.norm(w))

    err96 = _rec_err(96)
    err32 = _rec_err(32)
    assert err32 < err96, f"Expected G=32 err ({err32:.5f}) < G=96 err ({err96:.5f})"


def test_q3_hbm_capacity_and_mixed_kv_precision_ordering() -> None:
    cap = compute_q3_hbm_capacity(baseline_int8_pages=3136)
    mixed = cap["policies"]["mixed_int8_11_17_plus_6x_int4"]
    all4 = cap["policies"]["all_int4_or_fwht_int4"]
    assert mixed["capacity_gain_raw_data"] == pytest.approx(1.6, abs=1e-4)
    assert abs(mixed["resident_pages_raw_scaled"] - 5018) <= 2
    assert mixed["capacity_gain_with_scales_and_dspark"] == pytest.approx(1.4211, abs=1e-3)
    assert all4["capacity_gain_raw_data"] == pytest.approx(2.0, abs=1e-4)

    # Compact 8-global-layer KV precision ordering using real `quantize_kv_tokens` & `fwht_kv`
    rng = np.random.default_rng(303)
    seq_len, q_len, h_q, h_kv, d_dim = 512, 8, 12, 2, 128
    g_ratio = h_q // h_kv
    scale = 1.0 / math.sqrt(d_dim)

    q = jnp.asarray(rng.normal(0.0, 0.5, (q_len, h_kv, g_ratio, d_dim)), dtype=jnp.float32)
    k_base = rng.normal(0.0, 0.4, (len(GLOBAL_LAYER_IDS), seq_len, h_kv, d_dim)).astype(np.float32)
    v_base = rng.normal(0.0, 0.4, (len(GLOBAL_LAYER_IDS), seq_len, h_kv, d_dim)).astype(np.float32)
    # Strong channel outliers on critical layers 11 & 17
    for idx, gid in enumerate(GLOBAL_LAYER_IDS):
        mult = 6.5 if gid in CRITICAL_GLOBAL_LAYERS else 2.5
        k_base[idx, :, :, [3, 19, 47, 83]] *= mult
        v_base[idx, :, :, [3, 19, 47, 83]] *= (0.7 * mult)

    def _layer_out(k_l: jnp.ndarray, v_l: jnp.ndarray, mode: str) -> jnp.ndarray:
        if mode == "bf16":
            kd, vd = k_l.astype(jnp.bfloat16).astype(jnp.float32), v_l.astype(jnp.bfloat16).astype(jnp.float32)
        elif mode in ("int8", "int4"):
            dt = jnp.int8 if mode == "int8" else jnp.int4
            kq, ks, vq, vs = quantize_kv_tokens(k_l.astype(jnp.bfloat16), v_l.astype(jnp.bfloat16), dtype=dt)
            kd = kq.astype(jnp.float32) * ks.astype(jnp.float32)[..., None]
            vd = vq.astype(jnp.float32) * vs.astype(jnp.float32)[..., None]
        elif mode == "fwht_int4":
            ki4, vi4, ks, vs = quantize_kv_fwht_native_int4_v3(
                k_l.astype(jnp.bfloat16), v_l.astype(jnp.bfloat16), rotate_k=True, rotate_v=True, mse_clip_search=True
            )
            kd = fwht_rotate_128(ki4.astype(jnp.float32) * ks.astype(jnp.float32)[..., None], dtype=jnp.float32)
            vd = fwht_rotate_128(vi4.astype(jnp.float32) * vs.astype(jnp.float32)[..., None], dtype=jnp.float32)
        else:
            raise ValueError(mode)
        lg = jnp.einsum("qhgd,lhd->qhgl", q, kd) * scale
        pr = jnp.exp(lg - jnp.max(lg, axis=-1, keepdims=True))
        pr = pr / jnp.sum(pr, axis=-1, keepdims=True)
        return jnp.einsum("qhgl,lhd->qhgd", pr, vd)

    def _policy_err(rule) -> float:
        errs = []
        for idx, gid in enumerate(GLOBAL_LAYER_IDS):
            kl, vl = jnp.asarray(k_base[idx]), jnp.asarray(v_base[idx])
            ref = _layer_out(kl, vl, "bf16")
            got = _layer_out(kl, vl, rule(gid))
            errs.append(float(jnp.linalg.norm(got - ref) / jnp.linalg.norm(ref)))
        return float(np.mean(errs))

    e_int8 = _policy_err(lambda _g: "int8")
    e_int4 = _policy_err(lambda _g: "int4")
    e_fwht = _policy_err(lambda _g: "fwht_int4")
    e_mix_i4 = _policy_err(lambda g: "int8" if g in CRITICAL_GLOBAL_LAYERS else "int4")
    e_mix_fw = _policy_err(lambda g: "int8" if g in CRITICAL_GLOBAL_LAYERS else "fwht_int4")

    assert e_int8 < e_mix_fw < e_mix_i4 < e_int4, (
        f"Expected error order int8 ({e_int8:.4f}) < mix_fwht ({e_mix_fw:.4f}) "
        f"< mix_int4 ({e_mix_i4:.4f}) < all_int4 ({e_int4:.4f})"
    )
    assert e_fwht < e_int4, f"Expected FWHT-int4 ({e_fwht:.4f}) < unrotated int4 ({e_int4:.4f})"


# ---------------------------------------------------------------------------
# 3. Remote :8300 Script Hygiene & Sanitizer Compatibility
# ---------------------------------------------------------------------------
def test_remote_profile_imports_with_only_the_submitted_sources(tmp_path) -> None:
    import subprocess
    import sys

    for name, source in collect_repo_dependencies().items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    probe = """
import sys
sys.path.insert(0, sys.argv[1])
from torad_tpu.kernels.attention.dispatch import chunked_prefill_attention_v3, quantize_kv_tokens
import torad_tpu.kernels.attention.quest
from torad_tpu.kernels.moe.w4a8 import quantize_w4a8_jax
from torad_tpu.kernels.quantization.kv import fwht_rotate_128
"""
    subprocess.run([sys.executable, "-I", "-c", probe, str(tmp_path)], cwd=tmp_path, check=True)


def test_remote_tpu_scripts_compile_and_pass_server_sanitizer() -> None:
    forbidden = (r"os\.system\s*\(", r"subprocess\.", r"os\.popen\s*\(")
    scripts_to_check = [
        ("m2_b1", _build_remote_m2_script("b1_verify8_100k")),
        ("m2_b12", _build_remote_m2_script("b12_verify8_mixed_nfar")),
        ("m2_q2048", _build_remote_m2_script("q2048_prefill_100k")),
        ("m3", _build_remote_m3_tpu_script()),
        ("q1q3", _build_remote_q1_q3_tpu_script()),
    ]
    for name, src in scripts_to_check:
        compile(src, f"<{name}>", "exec")
        for pat in forbidden:
            assert re.search(pat, src) is None, f"Forbidden pattern {pat!r} found in {name}"

    sample = 'noise\nM2_JSON_BEGIN\n{"ok": 1, "arr": [2, 3]}\nM2_JSON_END\ntrailer'
    assert extract_json_payload(sample) == {"ok": 1, "arr": [2, 3]}
