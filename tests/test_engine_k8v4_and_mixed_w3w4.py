# cython: annotation_typing=False
"""End-to-end 4-device tests for `k8v4_for` KV, `MixedW3W4TP4ExpertWeights`, sharded checkpoint, & parity gate."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from torad_tpu.kernels.attention.dispatch import (
    BLOCKSPEC_PAGE_SIZE,
    chunked_prefill_attention_v3,
    long_ctx_far_prefill_pallas,
)
from torad_tpu.kernels.quantization.kv import (
    dequant_v_for_fwht_int4_v3,
    fwht_rotate_128,
    quantize_kv_k8v4_for_v3,
)
from torad_tpu.kernels.moe.mixed import (
    MixedW3W4TP4ExpertWeights,
    convert_w4a8_tp4_stack_to_mixed_w3w4,
    moe_tp4_mixed_w3w4_stacked_forward,
)
from torad_tpu.kernels.moe.w4a8 import (
    W4A8TP4ExpertWeights,
    moe_tp4_w4a8_forward,
    pad_w4a8_scales_to_8,
)
from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import (
    load_sharded_checkpoint,
    save_sharded_checkpoint,
)
from torad_tpu.engine.executor import LiveTPUv3Engine
from tools.convert_mixed_w3w4_moe import (
    convert_inkling2_weights_to_mixed_w3w4,
    convert_sharded_checkpoint,
)
from benchmarks.eval_k8v4_w3w4_parity import (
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
@pytest.mark.parametrize(("mode", "key_dtype", "value_dtype"), [
    ("int8", jnp.int8, jnp.int8),
    ("int4", jnp.int4, jnp.int4),
    ("hybrid_int4", jnp.int4, jnp.int4),
    ("k8v4_for", jnp.int8, jnp.int4),
])
def test_empty_resident_state_has_one_shard_per_chip_and_no_valid_positions(mode, key_dtype, value_dtype):
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from torad_tpu.engine.buffers import ResidentLayout

    devices = jax.devices()
    sharding = NamedSharding(Mesh(np.array(devices), ("tp",)), PartitionSpec("tp"))
    draft = mode == "k8v4_for"
    layout = ResidentLayout(
        pages=3, slots=2, global_layers=1, swa_layers=1, layers=2, post_conv_channels=256,
        kv_mode=mode, quest=not draft, draft_ring=64 if draft else None,
    )
    pool, slots, drafter = layout.allocate(devices, sharding)
    for array in jax.tree.leaves((pool, slots, drafter)):
        assert array.sharding.is_equivalent_to(sharding, array.ndim)
        assert array.shape[0] == len(devices)
        assert all(shard.data.shape[0] == 1 for shard in array.addressable_shards)
    assert pool.k_pages.dtype == key_dtype and pool.v_pages.dtype == value_dtype
    assert pool.k_pages.shape == pool.v_pages.shape == (len(devices), 1, 3, 2, 1024, 128)
    assert pool.k_scales.shape == pool.v_scales.shape == (len(devices), 1, 3, 2, 8, 128)
    assert not np.asarray(pool.k_pages, dtype=np.int8).any()
    assert not np.asarray(pool.v_pages, dtype=np.int8).any()
    assert np.all(np.asarray(slots.swa_ring_pos) == -1)
    assert slots.conv_attn_post.shape == (len(devices), 2, 2, 3, 256)
    if mode == "hybrid_int4":
        assert pool.near_k_ring.dtype == pool.near_v_ring.dtype == jnp.int8
        assert np.all(np.asarray(pool.near_ring_pos) == -1)
    else:
        assert pool.near_k_ring is pool.near_v_ring is pool.near_ring_pos is None
    if draft:
        assert pool.quest_k_min is pool.quest_k_max is None
        assert not np.asarray(pool.v_means_rot).any()
        assert drafter.ctx_pos_swa.shape == (len(devices), 2, 64)
        assert np.all(np.asarray(drafter.ctx_pos_swa) == -1)
        assert drafter.k_pages_glob.dtype == drafter.v_pages_glob.dtype == jnp.int8
    else:
        assert drafter is pool.v_means_rot is None
        assert np.isposinf(np.asarray(pool.quest_k_min, dtype=np.float32)).all()
        assert np.isneginf(np.asarray(pool.quest_k_max, dtype=np.float32)).all()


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
    jax.clear_caches()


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
    jax.clear_caches()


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


# ---------------------------------------------------------------------------
# 6. Targeted Regression Tests for Review Findings (#2-#32)
# ---------------------------------------------------------------------------
def test_cli_and_server_share_kv_modes():
    from torad_tpu.cli import KV_MODES
    from torad_tpu.api.app import V3_DIRECT_GGUF_KV_MODES

    assert V3_DIRECT_GGUF_KV_MODES == KV_MODES
    assert "k8v4_for" in V3_DIRECT_GGUF_KV_MODES


def test_k8v4_for_tier2_scrubber_nvme_and_disagg_preserve_means_and_reject_format_mismatch(tmp_path):
    import ml_dtypes
    from torad_tpu.fleet.handoff import (
        DisaggKVHandoffEndpointV3,
        decode_kv_page_wire,
        encode_kv_page_wire,
    )
    from torad_tpu.cache.paging.checksums import KVPageIntegrityScrubberV3
    from torad_tpu.cache.offload.nvme import NVMeKVTierV3
    from torad_tpu.cache.prefix.pages import BoundarySnapshot, compute_page_hashes
    from torad_tpu.cache.paging.transfer import pack_host_pages_for_batch_restore
    from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
    from torad_tpu.cache.offload.tiers import KVPage, TieredKVManagerV3

    rng = np.random.default_rng(606)
    ps = 8
    k = rng.integers(-100, 100, size=(1, 1, 2, ps, 8), dtype=np.int8)
    v = rng.integers(-7, 8, size=(1, 1, 2, ps, 8)).astype(ml_dtypes.int4)
    ks = rng.uniform(0.1, 1.0, size=(1, 1, 2, ps)).astype(ml_dtypes.bfloat16)
    vs = rng.uniform(0.1, 1.0, size=(1, 1, 2, ps)).astype(ml_dtypes.bfloat16)
    vm = rng.uniform(-2.0, 2.0, size=(1, 1, 2, 8)).astype(ml_dtypes.bfloat16)
    h = compute_page_hashes(list(range(ps)), page_size=ps)[0]

    # 1) Tier-2 host pool stores and restores v_means_rot bit-exact; scrubber catches mean corruption
    tier = TieredKVManagerV3(
        num_chips=1, num_layers=1, num_kv_heads=2, head_dim=8, page_size=ps,
        kv_dtype="int8", kv_mode="k8v4_for", fwht_rotated=True,
        max_hbm_pages=4, max_host_pages=4, use_pinned_host=False,
    )
    try:
        raw_page = KVPage(k=k, v=v, k_scales=ks, v_scales=vs, v_means_rot=vm)
        norm_page = tier.normalize_page(raw_page)
        assert norm_page.kv_mode == "k8v4_for" and norm_page.fwht_rotated is True
        assert norm_page.v.dtype == np.uint8 and norm_page.v.shape[-1] == 4
        assert np.array_equal(norm_page.v_means_rot.view(np.uint16), vm.view(np.uint16))

        tier.insert_page(h, norm_page)
        tier.demote_to_host(h)
        restored = tier.get_page(h)
        assert restored is not None and restored.v_means_rot is not None
        assert np.array_equal(restored.v_means_rot.view(np.uint16), vm.view(np.uint16))

        scrubber = KVPageIntegrityScrubberV3()
        scrubber.register_page(h, restored.k, restored.v, restored.k_scales, restored.v_scales, restored.v_means_rot)
        assert scrubber.verify_page(h, restored.k, restored.v, restored.k_scales, restored.v_scales, restored.v_means_rot).ok
        bad_vm = (vm.astype(np.float32) + 1.0).astype(ml_dtypes.bfloat16)
        bad_res = scrubber.verify_page(h, restored.k, restored.v, restored.k_scales, restored.v_scales, bad_vm)
        assert not bad_res.ok and bad_res.reason == "crc_mismatch"

        # Batch restore packer unpacks V back to int4 and carries v_means_rot; rejects missing mean
        _, packed_tup = pack_host_pages_for_batch_restore(
            [restored], [1], is_int4_mode=False, is_v_int4=True, require_v_means_rot=True, batch_cap=2
        )
        assert len(packed_tup) == 5
        assert packed_tup[0].dtype == np.int8 and str(packed_tup[1].dtype) == "int4"
        with pytest.raises(ValueError, match="v_means_rot"):
            pack_host_pages_for_batch_restore(
                [KVPage(k=restored.k, v=restored.v, k_scales=restored.k_scales, v_scales=restored.v_scales)],
                [1], is_int4_mode=False, is_v_int4=True, require_v_means_rot=True, batch_cap=2,
            )

        # 2) NVMe tier serializes v_means_rot and refuses cross-mode int8 restore
        nvme_dir = tmp_path / "nvme_k8v4"
        with NVMeKVTierV3(nvme_dir, kv_mode="k8v4_for", fwht_rotated=True) as nvme_k8v4:
            nvme_k8v4.put_page(h, restored)
            got = nvme_k8v4.get_page(h)
            assert got is not None and got[0].v_means_rot is not None
            assert np.array_equal(got[0].v_means_rot.view(np.uint16), vm.view(np.uint16))
        with NVMeKVTierV3(nvme_dir, kv_mode="int8", fwht_rotated=False) as nvme_int8:
            assert nvme_int8.get_page(h) is None
            assert nvme_int8.stats()["format_mismatches"] == 1

        # 3) Disagg wire frame + replica handoff preserves v_means_rot and rejects int8 replica
        wire = encode_kv_page_wire(h, restored)
        dec_h, dec_p = decode_kv_page_wire(wire)
        assert dec_h == h and dec_p.kv_mode == "k8v4_for" and dec_p.v_means_rot is not None
        assert np.array_equal(dec_p.v_means_rot.view(np.uint16), vm.view(np.uint16))

        src_pc = TurnAwarePrefixCacheV3(page_size=ps)
        src_ep = DisaggKVHandoffEndpointV3("src-k8v4", tier, src_pc)
        tokens = list(range(ps))
        phys = tier.promote_pages_to_hbm([h])[h]
        src_pc.commit_completed_turn(
            tokens, [phys],
            boundary_snapshot=BoundarySnapshot(conv_state=(np.zeros((2, 2), dtype=np.float32),), boundary_tokens=ps),
            release_caller_pins=True,
        )
        bundle = src_ep.export_handoff_bundle("s1", tokens)

        dst_tier_int8 = TieredKVManagerV3(
            num_chips=1, num_layers=1, num_kv_heads=2, head_dim=8, page_size=ps,
            kv_dtype="int8", kv_mode="int8", fwht_rotated=False,
            max_hbm_pages=4, max_host_pages=4, use_pinned_host=False,
        )
        dst_tier_k8v4 = TieredKVManagerV3(
            num_chips=1, num_layers=1, num_kv_heads=2, head_dim=8, page_size=ps,
            kv_dtype="int8", kv_mode="k8v4_for", fwht_rotated=True,
            max_hbm_pages=4, max_host_pages=4, use_pinned_host=False,
        )
        try:
            dst_int8 = DisaggKVHandoffEndpointV3("dst-int8", dst_tier_int8, TurnAwarePrefixCacheV3(page_size=ps))
            with pytest.raises(ValueError, match="format mismatch"):
                dst_int8.filter_missing_page_hashes([h], source_kv_format=tier.kv_descriptor)
            with pytest.raises(ValueError, match="format mismatch"):
                dst_int8.import_handoff_bundle(bundle)

            dst_k8v4 = DisaggKVHandoffEndpointV3("dst-k8v4", dst_tier_k8v4, TurnAwarePrefixCacheV3(page_size=ps))
            dst_k8v4.import_handoff_bundle(bundle)
            imp = dst_tier_k8v4.get_page(h)
            assert imp is not None and imp.v_means_rot is not None
            assert np.array_equal(imp.v_means_rot.view(np.uint16), vm.view(np.uint16))
        finally:
            dst_tier_int8.close()
            dst_tier_k8v4.close()
    finally:
        tier.close()


def test_k8v4_for_causal_reference_and_non_page_multiple_descending_pages():
    """Verify #8 (causal V FoR invariance to suffix) and #17 (descending page IDs never overwrite sum)."""
    import gc

    if len(jax.devices()) < 4:
        pytest.skip("Requires 4 JAX host CPU devices (--xla_force_host_platform_device_count=4)")

    weights_w4, dspark_w = build_tiny_4chip_tp4_v3_bundle(
        seed=707, num_blocks=1, e_total=8, i_loc=64, group_size=64, with_dspark=True
    )
    eng = LiveTPUv3Engine(
        weights_w4,
        dspark_weights=dspark_w,
        max_context=4096,
        max_slots=2,
        global_kv_pages=6,
        global_kv_mode="k8v4_for",
        dspark_ctx_len=64,
        enable_prefix_cache=True,
    )
    try:
        # #8: Prefilling [a, b, c, d] vs [a, b, c, d, suffix...] must leave page 0's FoR mean & V[0] identical!
        base_toks = [11, 22, 33, 44]
        ext_toks = base_toks + [55, 66, 77, 88, 99, 101, 111, 121]
        eng.prefill("short", base_toks, temperature=0.0)
        p_short = eng.sessions["short"].page_table[0]
        vm_short = np.asarray(eng.gkv.v_means_rot[:, :, p_short, :, 0, :], dtype=np.float32).copy()
        v0_short = np.asarray(eng.gkv.v_pages[:, :, p_short, :, :4, :], dtype=np.int32).copy()
        eng.close_session("short", commit_turn=False)

        eng.prefill("long", ext_toks, temperature=0.0)
        p_long = eng.sessions["long"].page_table[0]
        vm_long = np.asarray(eng.gkv.v_means_rot[:, :, p_long, :, 0, :], dtype=np.float32).copy()
        v0_long = np.asarray(eng.gkv.v_pages[:, :, p_long, :, :4, :], dtype=np.int32).copy()
        assert np.array_equal(vm_short, vm_long)
        assert np.array_equal(v0_short, v0_long)

        # #7: Subpage tail capture & restore carries v_means_rot AND DSpark leaves!
        sess_l = eng.sessions["long"]
        end_snap = eng.capture_slot_boundary(sess_l.slot_id, boundary_tokens=len(ext_toks))
        tail_snap = eng.capture_subpage_tail(p_long, ext_toks, end_snap)
        assert tail_snap.v_means_rot is not None
        assert tail_snap.dspark_k_tail is not None
        assert eng.boundary_dspark_compatible(end_snap, tail_snap) is True
        # Missing v_means_rot on tail must fail compatibility check and restore
        bad_tail = type(tail_snap)(
            k_tail=tail_snap.k_tail, v_tail=tail_snap.v_tail,
            k_sc_tail=tail_snap.k_sc_tail, v_sc_tail=tail_snap.v_sc_tail,
            tail_tokens=tail_snap.tail_tokens, total_tokens=tail_snap.total_tokens,
            boundary_snapshot=end_snap,
            dspark_k_tail=tail_snap.dspark_k_tail, dspark_v_tail=tail_snap.dspark_v_tail,
            dspark_k_sc_tail=tail_snap.dspark_k_sc_tail, dspark_v_sc_tail=tail_snap.dspark_v_sc_tail,
            v_means_rot=None,
        )
        assert eng.boundary_dspark_compatible(end_snap, bad_tail) is False
        with pytest.raises(ValueError, match="v_means_rot"):
            eng.restore_subpage_tail(p_long, bad_tail)
        eng.close_session("long", commit_turn=False)

        # #17: Non-page-multiple prefill (1536 tokens) opening descending page IDs [2, 1] must NOT overwrite page 3!
        from torad_tpu.models.inkling2_small.forward import (
            _compute_k8v4_for_segment_means,
            _scatter_k8v4_for_segment_means,
        )

        g_vm_pool = jnp.zeros((1, 6, 2, 8, 128), dtype=jnp.bfloat16).at[:, 3].set(jnp.bfloat16(7.5))
        rng17 = np.random.default_rng(1717)
        v_1536 = jnp.asarray(rng17.normal(0.5, 1.0, size=(1, 1536, 2, 128)), dtype=jnp.bfloat16)
        abs_1536 = np.arange(1536, dtype=np.int32)
        pages_desc = np.array([2, 1], dtype=np.int32)
        w_phys_1536 = jnp.asarray(pages_desc[abs_1536 // BLOCKSPEC_PAGE_SIZE][None, :], dtype=jnp.int32)
        w_off_1536 = jnp.asarray((abs_1536 % BLOCKSPEC_PAGE_SIZE)[None, :], dtype=jnp.int32)
        qpos_1536 = jnp.asarray(abs_1536[None, :], dtype=jnp.int32)
        bt_1536 = jnp.asarray([[2, 1, 0, 0]], dtype=jnp.int32)
        mask_1536 = jnp.ones((1, 1536), dtype=jnp.bool_)

        vm_tok_1536, gvm_upd_1536 = _compute_k8v4_for_segment_means(
            g_vm_pool[0], v_1536, w_phys_1536, w_off_1536, qpos_1536, bt_1536, mask_1536
        )
        g_vm_after = _scatter_k8v4_for_segment_means(
            g_vm_pool, gvm_upd_1536[None, ...], w_phys_1536, w_off_1536, mask_1536
        )
        assert np.all(np.asarray(g_vm_after[:, 3], dtype=np.float32) == 7.5), (
            "Non-page-multiple 1536-token prefill corrupted page 2+1=3!"
        )
        # Page 2 and Page 1 must each receive their own independent causal FoR mean (non-zero, distinct)
        vm_p2 = np.asarray(g_vm_after[0, 2, :, 0, :], dtype=np.float32)
        vm_p1 = np.asarray(g_vm_after[0, 1, :, 0, :], dtype=np.float32)
        assert np.any(vm_p2 != 0.0) and np.any(vm_p1 != 0.0) and not np.array_equal(vm_p2, vm_p1)
        assert np.array_equal(np.asarray(vm_tok_1536[0, 0], dtype=np.float32), vm_p2)
        assert np.array_equal(np.asarray(vm_tok_1536[0, 1024], dtype=np.float32), vm_p1)
    finally:
        del eng, weights_w4, dspark_w
        gc.collect()
        jax.clear_caches()


def test_converter_streaming_canonical_digest_calib_schema_and_down_hessian_guards(tmp_path):
    """Verify #5 (chunked streaming), #19 (shard-local down Hessian + labels), #20 (calib schema), #31 (canonical digest)."""
    import gc
    from torad_tpu.kernels.moe.placement import (
        IDENTITY_EXPERT_PERMUTATION_SHA256,
        compute_expert_permutation_sha256,
    )
    from tools.convert_mixed_w3w4_moe import load_calib_archive, load_routing_counts

    if len(jax.devices()) < 4:
        pytest.skip("Requires 4 JAX host CPU devices (--xla_force_host_platform_device_count=4)")

    # #20: Empty / unrecognized calibration archive raises loudly; benchmark schema is accepted
    bad_npz = tmp_path / "bad_calib.npz"
    np.savez(bad_npz, unrelated=np.ones((2, 2)))
    with pytest.raises(ValueError, match="no recognized layer calibration keys"):
        load_calib_archive(bad_npz)

    rng = np.random.default_rng(808)
    bench_npz = tmp_path / "bench_calib.npz"
    rc_arr = rng.zipf(1.4, size=(6, 8)).astype(np.float64)
    h_in_small = np.broadcast_to(np.eye(64, dtype=np.float32)[None, :, :], (6, 64, 64)).copy()
    h_mid_arr = np.broadcast_to(np.eye(64, dtype=np.float32)[None, None, :, :], (6, 4, 64, 64)).copy()
    np.savez(bench_npz, calib_rc=rc_arr, calib_hess=h_in_small, calib_hess_mid=h_mid_arr)

    loaded_rc = load_routing_counts(bench_npz)
    assert np.array_equal(loaded_rc, rc_arr)
    h_in, _, h_mid, _ = load_calib_archive(bench_npz)
    assert len(h_in) == 6 and len(h_mid) == 6 and h_mid[1].shape == (4, 64, 64)

    # Compact calibration archive for full d_model=4608 conversion (1 middle layer, <1 MiB on disk)
    conv_calib_npz = tmp_path / "conv_calib.npz"
    x_cal_4 = rng.normal(0.0, 0.25, size=(8, 4608)).astype(np.float32)
    np.savez(conv_calib_npz, x_calib_4=x_cal_4, calib_hess_mid=h_mid_arr)

    # #5, #19, #28, #31: Streaming checkpoint conversion with tiny chunk threshold exercises chunked I/O,
    # shard-local down calibration, canonical identity digest, and tokenizer packaging.
    weights_w4, _ = build_tiny_4chip_tp4_v3_bundle(
        seed=809, num_blocks=1, e_total=8, i_loc=64, group_size=64, with_dspark=False
    )
    src_dir = tmp_path / "src_w4"
    dst_dir = tmp_path / "dst_mixed"
    tok = tmp_path / "tokenizer.json"
    tok.write_text('{"model": "custom-test"}\n', encoding="utf-8")
    save_sharded_checkpoint(
        weights_w4, str(src_dir), tokenizer_path=tok, bundle_threshold_bytes=1024, max_chunk_bytes=2 * 1024 * 1024
    )

    # Ambiguous single-shard (64, 64) h_mid on 4 chips must be rejected (#19)
    bad_mid_npz = tmp_path / "ambig_mid.npz"
    np.savez(bad_mid_npz, h_mid_4=np.eye(64, dtype=np.float32))
    with pytest.raises(ValueError, match="incompatible/ambiguous"):
        convert_sharded_checkpoint(
            str(src_dir),
            str(tmp_path / "dst_bad"),
            e_hot=4,
            boundary_layers=(0, 1, 2, 3, 5),
            calib_hessians_path=str(bad_mid_npz),
        )

    # Unpermuted identity order must produce canonical "identity" digest (#31)
    rep_id = convert_sharded_checkpoint(
        str(src_dir),
        str(dst_dir),
        e_hot=4,
        boundary_layers=(0, 1, 2, 3, 5),
        calib_hessians_path=str(conv_calib_npz),
        bundle_threshold_bytes=1024,
        max_chunk_bytes=2 * 1024 * 1024,
    )
    assert rep_id["expert_permutation_sha256"] == IDENTITY_EXPERT_PERMUTATION_SHA256
    assert rep_id["gate_up_gptq_calibrated"] is True
    assert rep_id["down_gptq_calibrated"] is True
    assert rep_id["calibration_mode"] == "full_gate_up_and_down_gptq"
    assert (dst_dir / "tokenizer.json").read_text(encoding="utf-8") == '{"model": "custom-test"}\n'

    reloaded_w, _, _, _ = load_sharded_checkpoint(
        str(dst_dir),
        load_dspark=False,
        verify_sha256=True,
        expected_expert_permutation_sha256=IDENTITY_EXPERT_PERMUTATION_SHA256,
    )
    assert isinstance(reloaded_w.moe, MixedW3W4TP4ExpertWeights)
    # Non-identity permutation matches compute_expert_permutation_sha256
    _, perms_mem, sha_mem = convert_inkling2_weights_to_mixed_w3w4(
        weights_w4, e_hot=4, boundary_layers=(0, 5), routing_counts=rc_arr
    )
    assert sha_mem == compute_expert_permutation_sha256(perms_mem)
    del weights_w4, reloaded_w
    gc.collect()


def test_eval_parity_gate_completeness_profile_validation_streaming_and_bench_helpers():
    """Verify #11, #13, #15, #16, #21, #23."""
    from benchmarks.bench_real_world_k8v4_w3w4_tpu import (
        compare_needle_results,
        compute_run_cache_fingerprint,
        score_candidate_arms,
        score_needle_bindings,
    )
    from benchmarks.eval_k8v4_w3w4_parity import (
        LogitParityAccumulator,
        validate_profile_candidate_config,
    )

    # #15: combined profile rejects missing --cand-ckpt or non-k8v4_for mode
    with pytest.raises(ValueError, match="explicit Mixed W3/W4"):
        validate_profile_candidate_config(
            profile="combined", base_ckpt="gs://b", cand_ckpt=None, cand_kv_mode="k8v4_for"
        )
    with pytest.raises(ValueError, match="k8v4_for"):
        validate_profile_candidate_config(
            profile="combined", base_ckpt="gs://b", cand_ckpt="gs://c", cand_kv_mode="int8"
        )

    # #21: Streaming LogitParityAccumulator matches monolithic metrics identically across chunks
    rng = np.random.default_rng(909)
    b_lg = rng.normal(0.0, 2.0, size=(80, 128)).astype(np.float32)
    c_lg = b_lg + rng.normal(0.0, 0.02, size=b_lg.shape).astype(np.float32)
    tgt = np.argmax(b_lg, axis=-1)
    m_full = compute_logit_parity_metrics(b_lg, c_lg, target_ids=tgt)
    acc = LogitParityAccumulator(sub_batch=17)
    for s0 in range(0, 80, 25):
        acc.update(b_lg[s0 : s0 + 25], c_lg[s0 : s0 + 25], target_ids=tgt[s0 : s0 + 25])
    m_stream = acc.finalize()
    for k in ("kl_div", "top1_match", "top5_overlap", "logit_cosine", "ppl_delta_pct"):
        assert np.isclose(m_full[k], m_stream[k], rtol=1e-6, atol=1e-8), k

    # #16: Missing needle_parity or dspark_alpha_drop must fail complete verdict
    v_incomplete = evaluate_parity_gate(m_full, profile="combined")
    assert v_incomplete["passed"] is False and v_incomplete["complete"] is False
    assert set(v_incomplete["missing_checks"]) == {"needle_parity", "dspark_alpha_drop"}

    # #13: Exact key/value binding rejects wrong-key swap and bare substrings; zero baseline is uninformative
    pairs = [("ALPHA_UUID", "val-a"), ("BETA_SHA", "val-b")]
    swapped = "ALPHA_UUID = val-b\nBETA_SHA = val-a\n"
    assert score_needle_bindings(swapped, pairs) == {"ALPHA_UUID": False, "BETA_SHA": False}
    bare = "The secrets are val-a and val-b."
    assert score_needle_bindings(bare, pairs) == {"ALPHA_UUID": False, "BETA_SHA": False}
    exact = "ALPHA_UUID = val-a\nBETA_SHA = val-b\n"
    assert score_needle_bindings(exact, pairs) == {"ALPHA_UUID": True, "BETA_SHA": True}

    zero_cmp = compare_needle_results(
        {"128000": {"score": 0, "total": 5}},
        {"128000": {"score": 0, "total": 5}},
    )
    assert zero_cmp["status"] == "uninformative_zero_baseline"
    assert zero_cmp["overall_needle_parity"] is None
    assert zero_cmp["all_needle_depths_passed"] is False

    # #11 & #23: Cache fingerprint changes on token mutation; score_candidate_arms rejects target mismatch
    fp1 = compute_run_cache_fingerprint(
        ckpt_uri="gs://x", ckpt_manifest_bytes=b"{}", expert_permutation_sha256="identity",
        config={"a": 1}, parity_prompts={4096: [1, 2, 3]}, needle_prompts={}, coding_prompts={},
    )
    fp2 = compute_run_cache_fingerprint(
        ckpt_uri="gs://x", ckpt_manifest_bytes=b"{}", expert_permutation_sha256="identity",
        config={"a": 1}, parity_prompts={4096: [1, 2, 4]}, needle_prompts={}, coding_prompts={},
    )
    assert fp1 != fp2

    arm_base = {
        "depth_logits": {4096: b_lg, 393216: b_lg},
        "depth_targets": {4096: tgt, 393216: tgt},
        "batch_decode_logits": {"shared_prefix_b2": b_lg[:16]},
        "batch_decode_targets": {"shared_prefix_b2": tgt[:16]},
        "needles": {"128000": {"score": 5, "total": 5}},
        "overall_dspark_alpha": 0.7,
    }
    arm_bad_tgt = {**arm_base, "depth_targets": {4096: tgt, 393216: (tgt + 1) % 128}}
    with pytest.raises(ValueError, match="Target token IDs mismatch"):
        score_candidate_arms(arm_base, arm_bad_tgt, p_depths=[4096, 393216], profile="k8v4_only")

    # Deep depth degradation fails passed_strict even if shallow depth is identical (#23)
    arm_bad_deep = {
        **arm_base,
        "depth_logits": {4096: b_lg, 393216: b_lg + rng.normal(0.0, 2.0, size=b_lg.shape).astype(np.float32)},
    }
    res_deep = score_candidate_arms(arm_base, arm_bad_deep, p_depths=[4096, 393216], profile="k8v4_only")
    assert res_deep["per_depth_verdicts"]["4096"]["passed"] is True
    assert res_deep["per_depth_verdicts"]["393216"]["passed"] is False
    assert res_deep["verdict"]["all_depths_passed"] is False
    assert res_deep["verdict"]["passed_strict"] is False

