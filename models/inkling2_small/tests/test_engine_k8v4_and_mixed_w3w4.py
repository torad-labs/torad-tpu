# cython: annotation_typing=False
"""End-to-end 4-device tests for `k8v4_for` KV, `MixedW3W4TP4ExpertWeights`, sharded checkpoint, & parity gate."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models.inkling2_small.kernels.attention import (
    BLOCKSPEC_PAGE_SIZE,
    chunked_prefill_attention_v3,
    long_ctx_far_prefill_pallas,
)
from models.inkling2_small.kernels.fwht_kv import (
    dequant_v_for_fwht_int4_v3,
    fwht_rotate_128,
    quantize_kv_k8v4_for_v3,
)
from models.inkling2_small.kernels.moe_mixed_w3w4 import (
    MixedW3W4TP4ExpertWeights,
    convert_w4a8_tp4_stack_to_mixed_w3w4,
    moe_tp4_mixed_w3w4_stacked_forward,
)
from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8TP4ExpertWeights,
    moe_tp4_w4a8_forward,
    pad_w4a8_scales_to_8,
)
from models.inkling2_small.loader.sharded_checkpoint import (
    load_sharded_checkpoint,
    save_sharded_checkpoint,
)
from models.inkling2_small.serving.engine import LiveTPUv3Engine
from scripts.convert_mixed_w3w4_moe import (
    convert_inkling2_weights_to_mixed_w3w4,
    convert_sharded_checkpoint,
)
from scripts.eval_k8v4_w3w4_parity import (
    build_tiny_4chip_tp4_v3_bundle,
    collect_teacher_forced_logits_v3,
    compute_logit_parity_metrics,
    evaluate_parity_gate,
    measure_dspark_acceptance_v3,
)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.dot(af, bf) / max(np.linalg.norm(af) * np.linalg.norm(bf), 1e-12))


# ---------------------------------------------------------------------------
# 1. Chunked Prefill `k8v4_for` (Far + Near + Current + Pallas Interpret)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("q_len", [64, 192])
def test_chunked_prefill_k8v4_for_far_and_near_parity(q_len: int):
    rng = np.random.default_rng(101 + q_len)
    h_q, h_kv, head_dim, page_size = 12, 2, 128, BLOCKSPEC_PAGE_SIZE
    num_prior_pages = 3  # page 0 = Far, page 1 & page 2[:256] = Near (start_pos = 2304)
    start_pos = 2 * page_size + 256

    # Build outlier-rich K/V for 3 prior pages + current chunk
    k_prior = rng.normal(0.0, 0.5, size=(num_prior_pages, page_size, h_kv, head_dim)).astype(np.float32)
    v_prior = rng.normal(0.0, 0.4, size=(num_prior_pages, page_size, h_kv, head_dim)).astype(np.float32)
    # Inject strong per-page DC bias + channel outlier so FoR mean FMA is genuinely exercised!
    v_prior += rng.normal(0.0, 1.5, size=(num_prior_pages, 1, h_kv, head_dim)).astype(np.float32)
    v_prior[:, :, :, 7] += 4.0

    # Quantize each page into k8v4_for pools (pool size 4, page 0 dummy sink, physical pages 1,2,3)
    k_pages = np.zeros((4, h_kv, page_size, head_dim), dtype=np.int8)
    v_pages = np.zeros((4, h_kv, page_size, head_dim), dtype=np.int8)
    k_scales = np.zeros((4, h_kv, 8, page_size), dtype=np.float32)
    v_scales = np.zeros((4, h_kv, 8, page_size), dtype=np.float32)
    v_means = np.zeros((4, h_kv, 8, head_dim), dtype=np.float32)

    k_dq_pages = np.zeros((4, h_kv, page_size, head_dim), dtype=np.float32)
    v_dq_pages = np.zeros((4, h_kv, page_size, head_dim), dtype=np.float32)

    for p in range(num_prior_pages):
        phys = p + 1
        kq, ks, vq, vs, vm = quantize_kv_k8v4_for_v3(
            jnp.asarray(k_prior[p], dtype=jnp.bfloat16),
            jnp.asarray(v_prior[p], dtype=jnp.bfloat16),
            compute_page_mean=True,
            page_size=page_size,
            mse_clip_search=True,
        )
        # kq: (P, H_kv, D) -> (H_kv, P, D)
        k_pages[phys] = np.asarray(kq.transpose(1, 0, 2), dtype=np.int8)
        v_pages[phys] = np.asarray(vq.transpose(1, 0, 2), dtype=np.int8)
        k_scales[phys] = np.broadcast_to(np.asarray(ks.transpose(1, 0), dtype=np.float32)[:, None, :], (h_kv, 8, page_size))
        v_scales[phys] = np.broadcast_to(np.asarray(vs.transpose(1, 0), dtype=np.float32)[:, None, :], (h_kv, 8, page_size))
        # vm: (1, H_kv, D)
        vm_hd = np.asarray(vm[0], dtype=np.float32)
        v_means[phys] = np.broadcast_to(vm_hd[:, None, :], (h_kv, 8, head_dim))

        # Exact dequantized K & V for ground-truth BF16 attention reference
        k_dq = (kq.astype(jnp.bfloat16) * ks.astype(jnp.bfloat16)[..., None]).transpose(1, 0, 2)
        v_dq = dequant_v_for_fwht_int4_v3(vq, vs, jnp.broadcast_to(vm, (page_size, h_kv, head_dim))).transpose(1, 0, 2)
        k_dq_pages[phys] = np.asarray(k_dq, dtype=np.float32)
        v_dq_pages[phys] = np.asarray(v_dq, dtype=np.float32)

    q = jnp.asarray(rng.normal(0.0, 0.4, size=(q_len, h_q, head_dim)), dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0.0, 0.2, size=(q_len, h_q, 16)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(-1.0, 0.3, size=(q_len, h_q)), dtype=jnp.bfloat16)
    rel_bias_w = jnp.asarray(rng.normal(0.0, 0.05, size=(1024, 16)), dtype=jnp.bfloat16)
    k_chunk = jnp.asarray(rng.normal(0.0, 0.5, size=(q_len, h_kv, head_dim)), dtype=jnp.bfloat16)
    v_chunk = jnp.asarray(rng.normal(0.0, 0.5, size=(q_len, h_kv, head_dim)), dtype=jnp.bfloat16)
    bt = jnp.asarray([1, 2, 3, 0], dtype=jnp.int32)

    out_k8v4 = chunked_prefill_attention_v3(
        q, r, sinks, rel_bias_w, k_chunk, v_chunk,
        jnp.asarray(k_pages, dtype=jnp.int8),
        jnp.asarray(v_pages, dtype=jnp.int4),
        jnp.asarray(k_scales, dtype=jnp.bfloat16),
        jnp.asarray(v_scales, dtype=jnp.bfloat16),
        bt,
        start_pos,
        is_swa=False,
        use_pallas=False,
        v_means_rot=jnp.asarray(v_means, dtype=jnp.bfloat16),
        v_is_fwht_rotated=True,
    )

    # Exact dequantized BF16 reference (unit scales, no FoR/FWHT)
    ones_sc = jnp.ones((4, h_kv, 8, page_size), dtype=jnp.bfloat16)
    out_ref = chunked_prefill_attention_v3(
        q, r, sinks, rel_bias_w, k_chunk, v_chunk,
        jnp.asarray(k_dq_pages, dtype=jnp.bfloat16),
        jnp.asarray(v_dq_pages, dtype=jnp.bfloat16),
        ones_sc,
        ones_sc,
        bt,
        start_pos,
        is_swa=False,
        use_pallas=False,
    )

    out_np = np.asarray(out_k8v4, dtype=np.float32)
    ref_np = np.asarray(out_ref, dtype=np.float32)
    assert np.all(np.isfinite(out_np))
    assert _cosine_sim(out_np, ref_np) > 0.9999
    # 1 BF16 ULP at magnitude ~4.0 (from injected +4.0 outlier channel) is 0.03125
    assert float(np.max(np.abs(out_np - ref_np))) <= 0.04


def test_long_ctx_far_prefill_pallas_for_interpret_parity():
    """Verify `long_ctx_far_prefill_pallas(..., v_means_rot=...)` Pallas interpret matches XLA ref."""
    rng = np.random.default_rng(109)
    h_kv, q_grp, head_dim, page_size = 2, 128, 128, BLOCKSPEC_PAGE_SIZE
    q_h = jnp.asarray(rng.normal(0.0, 0.3, size=(h_kv, q_grp, head_dim)), dtype=jnp.bfloat16)
    kp = jnp.asarray(rng.integers(-60, 61, size=(2, h_kv, page_size, head_dim)), dtype=jnp.int8)
    vp = jnp.asarray(rng.integers(-7, 8, size=(2, h_kv, page_size, head_dim)), dtype=jnp.int4)
    ks = jnp.asarray(np.broadcast_to(rng.uniform(0.01, 0.05, size=(2, h_kv, 1, page_size)), (2, h_kv, 8, page_size)), dtype=jnp.bfloat16)
    vs = jnp.asarray(np.broadcast_to(rng.uniform(0.05, 0.2, size=(2, h_kv, 1, page_size)), (2, h_kv, 8, page_size)), dtype=jnp.bfloat16)
    vm = jnp.asarray(np.broadcast_to(rng.normal(0.0, 1.2, size=(2, h_kv, 1, head_dim)), (2, h_kv, 8, head_dim)), dtype=jnp.bfloat16)
    bt = jnp.asarray([1, 0], dtype=jnp.int32)

    out_ref, lse_ref = long_ctx_far_prefill_pallas(
        q_h, kp, vp, ks, vs, bt, jnp.int32(1), use_pallas=False, v_means_rot=vm
    )
    out_pallas, lse_pallas = long_ctx_far_prefill_pallas(
        q_h, kp, vp, ks, vs, bt, jnp.int32(1), use_pallas=True, v_means_rot=vm, interpret=True
    )
    np.testing.assert_allclose(np.asarray(out_pallas), np.asarray(out_ref), atol=1.5e-2, rtol=1.5e-2)
    np.testing.assert_allclose(np.asarray(lse_pallas), np.asarray(lse_ref), atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 2. Stacked Multi-Layer `MixedW3W4TP4ExpertWeights` Inside `lax.scan`
# ---------------------------------------------------------------------------
def test_stacked_mixed_w3w4_boundary_and_middle_forward():
    rng = np.random.default_rng(202)
    num_layers, n_exp, k_dim, i_loc, g_w4 = 6, 8, 384, 192, 96
    e_hot = 4

    w4_stack = W4A8TP4ExpertWeights(
        w_gu_i4=jnp.asarray(rng.integers(-6, 7, size=(num_layers, n_exp, k_dim, 2 * i_loc)), dtype=jnp.int4),
        w_gu_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.005, 0.02, size=(num_layers, n_exp, k_dim // g_w4, 2 * i_loc)), dtype=jnp.bfloat16)
        ),
        w_dn_i4=jnp.asarray(rng.integers(-6, 7, size=(num_layers, n_exp, i_loc, k_dim)), dtype=jnp.int4),
        w_dn_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.005, 0.02, size=(num_layers, n_exp, i_loc // g_w4, k_dim)), dtype=jnp.bfloat16)
        ),
    )
    # Identity permutation so expert indices match 1:1 with w4_stack for exact comparison
    mixed, perms = convert_w4a8_tp4_stack_to_mixed_w3w4(
        w4_stack,
        boundary_layers=(0, 5),
        e_hot=e_hot,
        routing_counts=None,
        group_size_w4=g_w4,
    )
    assert isinstance(mixed, MixedW3W4TP4ExpertWeights)
    assert perms.shape == (num_layers, n_exp)
    assert mixed.w4_boundary.w_gu_i4.shape == (2, n_exp, k_dim, 2 * i_loc)
    assert mixed.w4_hot.w_gu_i4.shape == (4, e_hot, k_dim, 2 * i_loc)
    assert mixed.w3_cold.w_gu_u8.shape == (4, n_exp - e_hot, 3 * k_dim // 8, 2 * i_loc)

    x = jnp.asarray(rng.normal(0.0, 0.5, size=(4, k_dim)), dtype=jnp.bfloat16)
    hot_ids = jnp.asarray([[0, 1, 2, 3]] * 4, dtype=jnp.int32)
    mix_ids = jnp.asarray([[0, 1, 4, 5], [2, 3, 6, 7], [0, 4, 5, 6], [1, 2, 3, 7]], dtype=jnp.int32)
    rw = jnp.full((4, 4), 0.25, dtype=jnp.bfloat16)

    @jax.jit
    def _scan_layers(ids):
        def _step(_, li):
            y = moe_tp4_mixed_w3w4_stacked_forward(
                x, ids, rw, mixed, layer_idx=li, group_size_w4=g_w4, axis_name=None, use_pallas=False
            )
            return None, y
        _, ys = jax.lax.scan(_step, None, jnp.arange(num_layers, dtype=jnp.int32))
        return ys

    ys_hot = _scan_layers(hot_ids)
    ys_mix = _scan_layers(mix_ids)

    # Boundary layers (0, 5) must be bit-exact to W4A8 even on mixed routes!
    for li in (0, 5):
        ref = moe_tp4_w4a8_forward(x, mix_ids, rw, w4_stack, layer_idx=li, group_size=g_w4, axis_name=None, use_pallas=False)
        np.testing.assert_array_equal(np.asarray(ys_mix[li]), np.asarray(ref))

    # Middle layers (1..4) on hot-only routes must match W4A8 to within 1 BF16 ULP!
    for li in (1, 2, 3, 4):
        ref_h = moe_tp4_w4a8_forward(x, hot_ids, rw, w4_stack, layer_idx=li, group_size=g_w4, axis_name=None, use_pallas=False)
        np.testing.assert_allclose(
            np.asarray(ys_hot[li], dtype=np.float32),
            np.asarray(ref_h, dtype=np.float32),
            atol=1e-4,
            rtol=1e-2,
        )
        ref_m = moe_tp4_w4a8_forward(x, mix_ids, rw, w4_stack, layer_idx=li, group_size=g_w4, axis_name=None, use_pallas=False)
        assert _cosine_sim(np.asarray(ys_mix[li]), np.asarray(ref_m)) > 0.96

    # M=1 `return_padded8=True` contract across both boundary and middle branches
    x1 = x[:1]
    y1_b = moe_tp4_mixed_w3w4_stacked_forward(
        x1, mix_ids[:1], rw[:1], mixed, layer_idx=jnp.int32(0), group_size_w4=g_w4,
        axis_name=None, use_pallas=False, return_padded8=True,
    )
    y1_m = moe_tp4_mixed_w3w4_stacked_forward(
        x1, mix_ids[:1], rw[:1], mixed, layer_idx=jnp.int32(2), group_size_w4=g_w4,
        axis_name=None, use_pallas=False, return_padded8=True,
    )
    assert y1_b.shape == (8, k_dim)
    assert y1_m.shape == (8, k_dim)
    assert np.all(np.isfinite(np.asarray(y1_m, dtype=np.float32)))


# ---------------------------------------------------------------------------
# 3. End-to-End 4-Device `LiveTPUv3Engine` (`k8v4_for` + `MixedW3W4` + DSpark)
# ---------------------------------------------------------------------------
def test_live_tpu_v3_engine_k8v4_for_and_mixed_w3w4_e2e():
    import gc

    if len(jax.devices()) < 4:
        pytest.skip("Requires 4 JAX host CPU devices (--xla_force_host_platform_device_count=4)")

    weights_w4, dspark_w = build_tiny_4chip_tp4_v3_bundle(
        seed=303, num_blocks=1, e_total=8, i_loc=64, group_size=64, with_dspark=True
    )
    rng = np.random.default_rng(304)
    routing_counts = rng.zipf(1.5, size=(6, 8)).astype(np.float64)
    weights_mix, _, perm_sha = convert_inkling2_weights_to_mixed_w3w4(
        weights_w4,
        e_hot=4,
        boundary_layers=(0, 5),
        routing_counts=routing_counts,
    )
    assert len(perm_sha) == 64

    # 1) Collect baseline teacher-forced logits first (chunk_size=64 keeps CPU vmap RAM tiny
    #    while spanning > 1024 tokens so Far + Near global pages are both exercised!), then free RAM.
    eval_seq = [int(x) for x in rng.integers(1, 500, size=(1080,))]
    eng_base = LiveTPUv3Engine(
        weights_w4,
        dspark_weights=None,
        max_context=2048,
        max_slots=2,
        global_kv_pages=4,
        global_kv_mode="int8",
        enable_prefix_cache=False,
    )
    base_lg, tgt = collect_teacher_forced_logits_v3(eng_base, [eval_seq], chunk_size=64)
    del eng_base, weights_w4
    gc.collect()

    def _prefill_chunked(eng: LiveTPUv3Engine, sid: str, toks: list[int], max_chunk: int = 128) -> int:
        eng.begin_prefill(sid, toks)
        while True:
            _, tok_out = eng.prefill_one_chunk(sid, temperature=0.0, max_chunk_tokens=max_chunk)
            if tok_out is not None:
                return int(tok_out)

    # 2) Run Mixed W3/W4 + k8v4_for engine with DSpark & prefix cache
    eng_cand = LiveTPUv3Engine(
        weights_mix,
        dspark_weights=dspark_w,
        max_context=4096,
        max_slots=2,
        global_kv_pages=6,
        global_kv_mode="k8v4_for",
        dspark_ctx_len=64,
        enable_prefix_cache=True,
    )

    assert eng_cand.global_kv_mode == "k8v4_for"
    assert eng_cand.gkv.k_pages.dtype == jnp.int8
    assert eng_cand.gkv.v_pages.dtype == jnp.int4
    assert eng_cand.gkv.v_means_rot is not None
    assert eng_cand.gkv.v_means_rot.shape == (4, 1, 7, 2, 8, 128)

    # Multi-page prompt > 2048 tokens: Page 0 = Far k8v4_for, Page 1 + 12 tail = Near k8v4_for!
    prefix_2048 = [int(x) for x in rng.integers(1, 500, size=(2 * BLOCKSPEC_PAGE_SIZE,))]
    prompt = prefix_2048 + [5, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 71]

    t_cand = _prefill_chunked(eng_cand, "s1", prompt)
    assert 0 <= t_cand < weights_mix.unpadded_vocab_size

    # Verify non-zero FoR page means were written into physical pages of session s1
    vm_np = np.asarray(eng_cand.gkv.v_means_rot, dtype=np.float32)
    assert np.all(np.isfinite(vm_np))
    assert float(np.max(np.abs(vm_np))) > 0.0

    # Plain decode + DSpark speculative verify step on `k8v4_for` + `MixedW3W4`
    t_plain = eng_cand.decode_step_plain(["s1"], [t_cand], temperatures=[0.0])[0]
    assert 0 <= t_plain < weights_mix.unpadded_vocab_size
    em = eng_cand.decode_step_dspark(["s1"], [t_plain], temperatures=[0.0])[0]
    assert 1 <= len(em) <= 8
    eng_cand.close_session("s1")

    # DSpark acceptance canary runs cleanly on `k8v4_for` + `MixedW3W4`
    ds_cand = measure_dspark_acceptance_v3(eng_cand, [eval_seq[:32]], decode_steps=2)
    assert ds_cand["steps"] == 2.0 and ds_cand["mean_emitted"] >= 1.0

    # Warm prefix-cache hit on `k8v4_for` must match cold `k8v4_for`!
    prompt_b = prefix_2048 + [12, 18, 24, 30]
    t_warm = _prefill_chunked(eng_cand, "s2-warm", prompt_b)
    pc_stats = eng_cand.prefix_cache_stats()
    assert pc_stats["hits"] >= 1 and pc_stats["matched_tokens"] == 2 * BLOCKSPEC_PAGE_SIZE
    eng_cand.close_session("s2-warm")
    del eng_cand, dspark_w
    gc.collect()

    eng_cand_cold = LiveTPUv3Engine(
        weights_mix,
        dspark_weights=None,
        max_context=4096,
        max_slots=2,
        global_kv_pages=6,
        global_kv_mode="k8v4_for",
        enable_prefix_cache=False,
    )
    t_cold = _prefill_chunked(eng_cand_cold, "s2-cold", prompt_b)
    assert t_warm == t_cold
    eng_cand_cold.close_session("s2-cold")

    # Teacher-forced full-vocab parity check between W4+int8 and MixedW3W4+k8v4_for
    cand_lg, _ = collect_teacher_forced_logits_v3(eng_cand_cold, [eval_seq], chunk_size=64)
    metrics = compute_logit_parity_metrics(base_lg, cand_lg, target_ids=tgt)
    assert metrics["logit_cosine"] > 0.90
    assert np.isfinite(metrics["kl_div"]) and np.isfinite(metrics["ppl_delta_pct"])
    del eng_cand_cold, weights_mix
    gc.collect()


# ---------------------------------------------------------------------------
# 4. Sharded Checkpoint Export -> Offline Mixed W3/W4 Conversion -> Reload
# ---------------------------------------------------------------------------
def test_sharded_checkpoint_mixed_w3w4_convert_and_reload_roundtrip(tmp_path: Path):
    import gc

    if len(jax.devices()) < 4:
        pytest.skip("Requires 4 JAX host CPU devices (--xla_force_host_platform_device_count=4)")

    weights_w4, dspark_w = build_tiny_4chip_tp4_v3_bundle(
        seed=404, num_blocks=1, e_total=8, i_loc=64, group_size=64, with_dspark=True
    )
    src_dir = tmp_path / "ckpt_w4"
    dst_dir = tmp_path / "ckpt_mixed_w3w4"
    rc_path = tmp_path / "routing_counts.npy"
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text('{"version": "1.0"}\n', encoding="utf-8")

    rng = np.random.default_rng(405)
    np.save(rc_path, rng.zipf(1.4, size=(6, 8)).astype(np.float64))

    save_sharded_checkpoint(weights_w4, str(src_dir), dspark_weights=dspark_w, tokenizer_path=tok_path)
    del weights_w4, dspark_w
    gc.collect()

    rep = convert_sharded_checkpoint(
        str(src_dir),
        str(dst_dir),
        e_hot=4,
        boundary_layers=(0, 5),
        routing_counts_path=str(rc_path),
    )
    assert rep["mode"] == "convert_sharded_checkpoint"
    assert rep["e_hot_middle"] == 4
    assert rep["boundary_layers"] == [0, 5]
    assert rep["net_saved_gib_4chips"] > 0.0
    assert (dst_dir / "tokenizer.json").is_file()

    manifest = json.loads((dst_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["moe_sharding"] == "mixed_w3w4_tp4"
    assert manifest["expert_permutation_sha256"] == rep["expert_permutation_sha256"]

    reloaded_w, reloaded_ds, _, _ = load_sharded_checkpoint(str(dst_dir), load_dspark=True)
    assert isinstance(reloaded_w.moe, MixedW3W4TP4ExpertWeights)
    assert reloaded_ds is not None
    assert reloaded_w.moe.w4_boundary.w_gu_i4.shape == (4, 2, 8, 4608, 128)
    assert reloaded_w.moe.w4_hot.w_gu_i4.shape == (4, 4, 4, 4608, 128)
    assert reloaded_w.moe.w3_cold.w_gu_u8.shape == (4, 4, 4, 3 * 4608 // 8, 128)

    # Boot a real LiveTPUv3Engine straight from the reloaded Mixed W3/W4 checkpoint + k8v4_for!
    eng = LiveTPUv3Engine(
        reloaded_w,
        dspark_weights=reloaded_ds,
        max_context=2048,
        max_slots=2,
        global_kv_pages=4,
        global_kv_mode="k8v4_for",
        dspark_ctx_len=64,
        enable_prefix_cache=False,
    )
    tok = eng.prefill("ckpt-s1", [10, 20, 30, 40, 50, 60, 70, 80], temperature=0.0)
    assert 0 <= tok < reloaded_w.unpadded_vocab_size
    eng.close_session("ckpt-s1")
    del eng, reloaded_w, reloaded_ds
    gc.collect()


# ---------------------------------------------------------------------------
# 5. Parity Eval Gate Metrics & Hard Pass/Fail Logic
# ---------------------------------------------------------------------------
def test_parity_eval_gate_metrics_and_pass_fail():
    rng = np.random.default_rng(505)
    base_lg = rng.normal(0.0, 3.0, size=(64, 512)).astype(np.float32)
    tgt = np.argmax(base_lg, axis=-1)

    # Near-identical candidate clears strict `k8v4_only` gate
    clean_lg = base_lg + rng.normal(0.0, 0.01, size=base_lg.shape).astype(np.float32)
    m_clean = compute_logit_parity_metrics(base_lg, clean_lg, target_ids=tgt)
    m_clean["needle_parity"] = 1.0
    m_clean["dspark_alpha_drop"] = 0.002
    v_clean = evaluate_parity_gate(m_clean, profile="k8v4_only")
    assert v_clean["passed"] is True
    assert v_clean["failures"] == []

    # Degraded candidate must fail loudly with every violated check named
    bad_lg = base_lg + rng.normal(0.0, 1.5, size=base_lg.shape).astype(np.float32)
    m_bad = compute_logit_parity_metrics(base_lg, bad_lg, target_ids=tgt)
    m_bad["needle_parity"] = 0.75
    m_bad["dspark_alpha_drop"] = 0.05
    v_bad = evaluate_parity_gate(m_bad, profile="combined")
    assert v_bad["passed"] is False
    joined = " | ".join(v_bad["failures"])
    assert "kl_div" in joined
    assert "top1_match" in joined
    assert "logit_cosine" in joined
    assert "needle_parity" in joined
    assert "dspark_alpha_drop" in joined
