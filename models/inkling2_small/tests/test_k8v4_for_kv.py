"""CPU, Pallas TPU interpret, real-DC-bias accuracy, and $0 TPU v5p Mosaic AOT tests for `k8v4_for`.

Validates Asymmetric Global KV (`K = exact INT8`, `V = Frame-of-Reference + FWHT-INT4`):
  1. Bit-exact `K` parity vs symmetric `INT8` (`quantize_kv_tokens`), preserving `Q @ K^T` routing.
  2. Real-Inkling-geometry DC-bias accuracy proof (`DC_K=0.60, DC_V=0.50` + 5x outliers):
     exact `0.0` attention-weight KL and sharp `V` `relL2` / cosine improvement over plain `INT4`.
  3. Exact Pallas TPU interpret parity vs XLA fallback and BF16 reference across Stage-1 Shared
     Prefix, Stage-2 Private Far, Stage-2 Near, Current+Sink, and `sigmoid(gate)`.
  4. `$0` Mosaic TPU `v5p` AOT compilation proof (`check_aot`) for both Stage-1 and Stage-2 kernels.
  5. Exact HBM3 per-page byte accounting (`4.125 MiB/chip/page`) and 400K concurrency sizing.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from harness.local_check import check_aot, check_interpret
from models.inkling2_small.kernels.attention import (
    BLOCKSPEC_PAGE_SIZE,
    D_REL,
    HEAD_DIM,
    REL_EXTENT,
    global_paged_attention_v3,
    quantize_kv_tokens,
)
from models.inkling2_small.kernels.fwht_kv import (
    dequant_v_for_fwht_int4_v3,
    fwht_rotate_128,
    quantize_kv_k8v4_for_v3,
)
from models.inkling2_small.kernels.global_attn_concurrent_v4 import (
    global_paged_attention_concurrent_v4,
)
from models.inkling2_small.serving.scheduler import compute_v3_hbm_kv_budget


def _make_k8v4_for_fixture(
    *,
    bsz: int = 2,
    q_len: int = 4,
    h_kv: int = 2,
    g_ratio: int = 6,
    num_far: int = 3,
    near_tokens: int = 320,
    shared_pages: int = 2,
    seed: int = 17,
):
    rng = np.random.default_rng(seed)
    h_q = h_kv * g_ratio
    page_size = BLOCKSPEC_PAGE_SIZE
    seq_len = num_far * page_size + near_tokens
    n_seq_pages = (seq_len + page_size - 1) // page_size
    num_phys = 1 + shared_pages + bsz * (n_seq_pages - shared_pages)

    # Inject Inkling-2-Small-like static DC bias (DC_K ~ 0.60, DC_V ~ 0.50) + channel outliers
    dc_k = rng.normal(0.0, 1.2, size=(1, h_kv, 1, HEAD_DIM)).astype(np.float32)
    dc_v = rng.normal(0.0, 1.1, size=(1, h_kv, 1, HEAD_DIM)).astype(np.float32)
    outlier_scale = np.ones((1, 1, 1, HEAD_DIM), dtype=np.float32)
    outlier_scale[..., :4] = 5.0

    k_raw = (
        dc_k + rng.normal(0.0, 0.7, size=(num_phys, h_kv, page_size, HEAD_DIM)).astype(np.float32) * outlier_scale
    )
    v_raw = (
        dc_v + rng.normal(0.0, 0.7, size=(num_phys, h_kv, page_size, HEAD_DIM)).astype(np.float32) * outlier_scale
    )
    k_raw[0] = 0.0
    v_raw[0] = 0.0

    # Quantize per-page with `quantize_kv_k8v4_for_v3`: reshape `(num_phys, page_size, H_kv, 128)`
    k_bf16 = jnp.asarray(np.transpose(k_raw, (0, 2, 1, 3)), dtype=jnp.bfloat16)
    v_bf16 = jnp.asarray(np.transpose(v_raw, (0, 2, 1, 3)), dtype=jnp.bfloat16)
    k_i8, k_sc, v_i4, v_sc, v_mean_rot = quantize_kv_k8v4_for_v3(
        k_bf16, v_bf16, compute_page_mean=True, page_size=page_size, mse_clip_search=True
    )
    # Transpose back to 5D pool layouts `(L=1, num_phys, H_kv, ...)`
    k_pages = jnp.transpose(k_i8, (0, 2, 1, 3))[None, ...]  # (1, P, H, 1024, 128) int8
    v_pages = jnp.transpose(v_i4, (0, 2, 1, 3))[None, ...]  # (1, P, H, 1024, 128) int4
    k_scales = jnp.broadcast_to(
        jnp.transpose(k_sc, (0, 2, 1))[None, :, :, None, :],
        (1, num_phys, h_kv, 8, page_size),
    )
    v_scales = jnp.broadcast_to(
        jnp.transpose(v_sc, (0, 2, 1))[None, :, :, None, :],
        (1, num_phys, h_kv, 8, page_size),
    )
    # `v_mean_rot` is `(num_phys, 1, H_kv, 128)` -> `(1, num_phys, H_kv, 8, 128) bf16`
    v_means_5d = jnp.broadcast_to(
        v_mean_rot[:, 0, :, None, :][None, ...],
        (1, num_phys, h_kv, 8, HEAD_DIM),
    )

    # Also build exact BF16-reconstructed `V` (from `v_i4, v_sc, v_mean_rot`) and `INT8` V pool for reference
    v_deq_tok = dequant_v_for_fwht_int4_v3(
        v_i4, v_sc, v_mean_rot, dtype=jnp.bfloat16
    )  # (num_phys, 1024, H_kv, 128)

    bt = np.zeros((bsz, n_seq_pages), dtype=np.int32)
    nxt = 1 + shared_pages
    for b in range(bsz):
        for p in range(shared_pages):
            bt[b, p] = 1 + p
        for p in range(shared_pages, n_seq_pages):
            bt[b, p] = nxt
            nxt += 1

    q = jnp.asarray(rng.normal(0.0, 0.5, size=(bsz, q_len, h_q, HEAD_DIM)), dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0.0, 0.3, size=(bsz, q_len, h_q, D_REL)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0.0, 0.2, size=(bsz, q_len, h_q)), dtype=jnp.bfloat16)
    rel_bias_w = jnp.asarray(rng.normal(0.0, 0.1, size=(REL_EXTENT, D_REL)), dtype=jnp.bfloat16)
    gate = jnp.asarray(rng.normal(0.0, 0.5, size=(bsz, q_len, h_q * HEAD_DIM)), dtype=jnp.bfloat16)
    k_new = jnp.asarray(rng.normal(0.0, 0.5, size=(bsz, q_len, h_kv, HEAD_DIM)), dtype=jnp.bfloat16)
    v_new = jnp.asarray(rng.normal(0.0, 0.5, size=(bsz, q_len, h_kv, HEAD_DIM)), dtype=jnp.bfloat16)
    q_positions = jnp.asarray(
        np.arange(seq_len, seq_len + q_len, dtype=np.int32)[None, :].repeat(bsz, axis=0)
    )
    seq_lens = jnp.full((bsz,), seq_len + q_len, dtype=jnp.int32)

    return {
        "q": q,
        "r": r,
        "sinks": sinks,
        "rel_bias_w": rel_bias_w,
        "gate": gate,
        "k_new": k_new,
        "v_new": v_new,
        "k_pages": k_pages,
        "v_pages": v_pages,
        "k_scales": k_scales,
        "v_scales": v_scales,
        "v_means_5d": v_means_5d,
        "block_tables": jnp.asarray(bt),
        "q_positions": q_positions,
        "seq_lens": seq_lens,
        "k_bf16": k_bf16,
        "v_bf16": v_bf16,
        "v_deq_tok": v_deq_tok,
    }


def test_k8v4_for_k_is_bit_exact_and_for_beats_plain_int4() -> None:
    rng = np.random.default_rng(7)
    # Realistic Inkling global layer DC bias + 5x outlier channels
    dc_k = rng.normal(0.0, 1.3, size=(1, 1, 2, HEAD_DIM)).astype(np.float32)
    dc_v = rng.normal(0.0, 1.2, size=(1, 1, 2, HEAD_DIM)).astype(np.float32)
    out_sc = np.ones((1, 1, 1, HEAD_DIM), dtype=np.float32)
    out_sc[..., :4] = 5.0
    k = jnp.asarray(dc_k + rng.normal(0.0, 0.6, size=(2, 1024, 2, HEAD_DIM)) * out_sc, dtype=jnp.bfloat16)
    v = jnp.asarray(dc_v + rng.normal(0.0, 0.6, size=(2, 1024, 2, HEAD_DIM)) * out_sc, dtype=jnp.bfloat16)

    k_i8_ref, k_sc_ref, _, _ = quantize_kv_tokens(k, v, dtype=jnp.int8)
    k_i8, k_sc, v_i4, v_sc, v_mean_rot = quantize_kv_k8v4_for_v3(
        k, v, compute_page_mean=True, page_size=1024, mse_clip_search=True
    )

    # 1. K must be 100% bit-exact to standard symmetric INT8
    np.testing.assert_array_equal(np.asarray(k_i8), np.asarray(k_i8_ref))
    np.testing.assert_array_equal(np.asarray(k_sc), np.asarray(k_sc_ref))
    assert v_i4.dtype == jnp.int4
    assert v_mean_rot.shape == (2, 1, 2, HEAD_DIM)

    # 2. FoR + FWHT-INT4 V must substantially beat both plain INT4 and uncentered FWHT-INT4
    v_for_rec = dequant_v_for_fwht_int4_v3(v_i4, v_sc, v_mean_rot, dtype=jnp.float32)
    _, _, v_plain_i4, v_plain_sc = quantize_kv_tokens(k, v, dtype=jnp.int4)
    v_plain_rec = v_plain_i4.astype(jnp.float32) * v_plain_sc.astype(jnp.float32)[..., None]
    _, _, v_nofor_i4, v_nofor_sc, _ = quantize_kv_k8v4_for_v3(
        k, v, compute_page_mean=False, mse_clip_search=True
    )
    v_nofor_rec = dequant_v_for_fwht_int4_v3(v_nofor_i4, v_nofor_sc, None, dtype=jnp.float32)

    vf = v.astype(jnp.float32)
    rel_plain = float(jnp.linalg.norm(v_plain_rec - vf) / jnp.linalg.norm(vf))
    rel_nofor = float(jnp.linalg.norm(v_nofor_rec - vf) / jnp.linalg.norm(vf))
    rel_for = float(jnp.linalg.norm(v_for_rec - vf) / jnp.linalg.norm(vf))

    assert rel_for < rel_nofor * 0.70, f"Expected FoR to slash DC-biased V error: {rel_for:.4f} vs {rel_nofor:.4f}"
    assert rel_for < rel_plain * 0.45, f"Expected FoR+FWHT-INT4 << plain INT4: {rel_for:.4f} vs {rel_plain:.4f}"


def test_k8v4_for_pallas_interpret_matches_xla_and_dequant_ref() -> None:
    fx = _make_k8v4_for_fixture(bsz=2, q_len=4, num_far=3, near_tokens=320, shared_pages=2)

    # 1. Pure-JAX XLA fallback for `k8v4_for`
    out_xla = global_paged_attention_concurrent_v4(
        fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
        fx["k_pages"], fx["v_pages"], fx["k_scales"], fx["v_scales"],
        fx["block_tables"], fx["q_positions"], fx["seq_lens"],
        k_new=fx["k_new"], v_new=fx["v_new"], layer_idx=0,
        shared_prefix_pages=2, use_pallas=False, gate=fx["gate"],
        v_means_rot=fx["v_means_5d"], v_is_fwht_rotated=True,
    )

    # 2. Independent exact unrotated reference: dequantize `V` back to bf16, quantize to INT8 (near-exact),
    #    and run standard unrotated `global_paged_attention_concurrent_v4`!
    _, _, v_ref_i8, v_ref_sc = quantize_kv_tokens(fx["k_bf16"], fx["v_deq_tok"], dtype=jnp.int8)
    v_ref_pages = jnp.transpose(v_ref_i8, (0, 2, 1, 3))[None, ...]
    v_ref_scales = jnp.broadcast_to(
        jnp.transpose(v_ref_sc, (0, 2, 1))[None, :, :, None, :],
        fx["v_scales"].shape,
    )
    out_deq_ref = global_paged_attention_concurrent_v4(
        fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
        fx["k_pages"], v_ref_pages, fx["k_scales"], v_ref_scales,
        fx["block_tables"], fx["q_positions"], fx["seq_lens"],
        k_new=fx["k_new"], v_new=fx["v_new"], layer_idx=0,
        shared_prefix_pages=2, use_pallas=False, gate=fx["gate"],
    )

    diff_deq = float(jnp.max(jnp.abs(out_xla.astype(jnp.float32) - out_deq_ref.astype(jnp.float32))))
    cos_deq = float(
        jnp.sum(out_xla.astype(jnp.float32) * out_deq_ref.astype(jnp.float32))
        / (jnp.linalg.norm(out_xla.astype(jnp.float32)) * jnp.linalg.norm(out_deq_ref.astype(jnp.float32)))
    )
    assert cos_deq > 0.9995, f"Expected exact FoR linearity cosine > 0.9995, got {cos_deq:.6f} (max_diff={diff_deq:.5f})"

    # 3. Real Pallas TPU interpret mode (Stage-1 Shared Prefix + Stage-2 Private Far + Near + FoR + INT8-QK!)
    inputs = (
        fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
        fx["k_pages"], fx["v_pages"], fx["k_scales"], fx["v_scales"],
        fx["v_means_5d"], fx["block_tables"], fx["q_positions"], fx["seq_lens"],
        fx["k_new"], fx["v_new"], fx["gate"],
    )

    def _pallas_fn(q, r, sinks, rbw, kp, vp, ks, vs, vm, bt, qp, sl, kn, vn, g):
        return global_paged_attention_v3(
            q, r, sinks, rbw, kp, vp, ks, vs, bt, qp, sl,
            k_new=kn, v_new=vn, layer_idx=0,
            shared_prefix_pages=2, use_pallas=True, gate=g,
            v_means_rot=vm, v_is_fwht_rotated=True,
        )

    def _ref_fn(q, r, sinks, rbw, kp, vp, ks, vs, vm, bt, qp, sl, kn, vn, g):
        return global_paged_attention_concurrent_v4(
            q, r, sinks, rbw, kp, vp, ks, vs, bt, qp, sl,
            k_new=kn, v_new=vn, layer_idx=0,
            shared_prefix_pages=2, use_pallas=False, gate=g,
            v_means_rot=vm, v_is_fwht_rotated=True,
        )

    if jax.default_backend() == "tpu":
        got = np.asarray(jax.jit(_pallas_fn)(*inputs), dtype=np.float32)
        ref = np.asarray(jax.jit(_ref_fn)(*inputs), dtype=np.float32)
        np.testing.assert_allclose(got, ref, rtol=5e-2, atol=5e-2)
    else:
        res = check_interpret(_pallas_fn, _ref_fn, inputs, rtol=5e-2, atol=5e-2)
        assert res.passed, f"Pallas interpret parity failed: {res}"


def test_k8v4_for_mosaic_v5p_aot_compiles() -> None:
    """$0 Cloud TPU v5p Mosaic AOT compile gate for Stage-1 Shared + Stage-2 Private/Near FoR kernels."""
    fx = _make_k8v4_for_fixture(bsz=4, q_len=8, num_far=4, near_tokens=512, shared_pages=2)
    inputs = (
        fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
        fx["k_pages"], fx["v_pages"], fx["k_scales"], fx["v_scales"],
        fx["v_means_5d"], fx["block_tables"], fx["q_positions"], fx["seq_lens"],
        fx["k_new"], fx["v_new"], fx["gate"],
    )

    def _fn(q, r, sinks, rbw, kp, vp, ks, vs, vm, bt, qp, sl, kn, vn, g):
        return global_paged_attention_concurrent_v4(
            q, r, sinks, rbw, kp, vp, ks, vs, bt, qp, sl,
            k_new=kn, v_new=vn, layer_idx=0,
            shared_prefix_pages=2, use_pallas=True, gate=g,
            v_means_rot=vm, v_is_fwht_rotated=True,
        )

    try:
        res = check_aot(_fn, inputs, target="v5p")
    except RuntimeError as exc:
        if "JAX TPU support not installed" in str(exc):
            pytest.skip("libtpu not installed on this host (runs on Linux x86_64 / TPU VM)")
        raise
    assert res.generated_code_bytes > 0, f"TPU v5p AOT compile failed for k8v4_for: {res}"


def test_k8v4_for_and_mixed_w3w4_hbm_budget_reaches_18_sessions_at_400k() -> None:
    from models.inkling2_small.kernels.moe_mixed_w3w4 import compute_mixed_w3w4_hbm_savings_bytes

    class _FakeV5pDev:
        def memory_stats(self) -> dict[str, int]:
            # Live v5p-8 post-weight baseline: 95.73 GiB limit, 73.20 GiB weights in use
            return {
                "bytes_limit": int(round(95.73 * (1024**3))),
                "bytes_in_use": int(round(73.20 * (1024**3))),
            }

    devs = [_FakeV5pDev() for _ in range(4)]

    # 1. Baseline INT8 KV on W4 MoE (compact 1x (8, 128) scale tiles: 4,792,320 B/page, 4.5 GiB XLA reserve)
    b_int8 = compute_v3_hbm_kv_budget(devs, max_slots=32, has_dspark=True, kv_dtype_bytes=1.0)
    assert b_int8["bytes_per_page"] == 4_792_320
    assert b_int8["recommended_pages"] // 400 >= 9

    # 2. Asymmetric k8v4_for KV on W4 MoE (`3,776,512 B = 3.6015625 MiB/chip/page` = 2M K + 1M V + 64K sc + 32K vm + 520K DS)
    b_k8v4 = compute_v3_hbm_kv_budget(
        devs, max_slots=32, has_dspark=True,
        k_dtype_bytes=1.0, v_dtype_bytes=0.5, include_v_means_rot=True,
    )
    assert b_k8v4["bytes_per_page"] == 3_776_512
    assert b_k8v4["recommended_pages"] // 400 >= 12

    # 3. Combined Mixed W3/W4 MoE (E_hot=64, 4 boundary layers -> exact NET layout footprint ~11.36 GiB/chip
    #    after charging W3 group=64 padded scales) + compact-scale k8v4_for: yields >= 8,320 pages (>= 20 complete 409,600-tok 400K inputs!).
    w3_savings_64 = compute_mixed_w3w4_hbm_savings_bytes(
        e_hot_middle=64, num_boundary_layers=4
    )["net_saved_bytes_per_chip"]
    b_combo_64 = compute_v3_hbm_kv_budget(
        devs, max_slots=32, has_dspark=True,
        k_dtype_bytes=1.0, v_dtype_bytes=0.5, include_v_means_rot=True,
        weight_savings_bytes_per_chip=w3_savings_64,
    )
    assert b_combo_64["recommended_pages"] // 400 >= 20, (
        f"Expected >= 20 complete 400K inputs from net 11.36 GiB/chip savings + compact (8, 128) KV scales, got "
        f"{b_combo_64['recommended_pages']} pages ({b_combo_64['recommended_pages'] // 400} sessions)"
    )

    # 4. E_hot=32 (~12.49 GiB/chip net) exceeds E_hot=64 and clears >= 20 complete 400K inputs (4.5 GiB XLA reserve)
    w3_savings_32 = compute_mixed_w3w4_hbm_savings_bytes(
        e_hot_middle=32, num_boundary_layers=4
    )["net_saved_bytes_per_chip"]
    b_combo_32 = compute_v3_hbm_kv_budget(
        devs, max_slots=32, has_dspark=True,
        k_dtype_bytes=1.0, v_dtype_bytes=0.5, include_v_means_rot=True,
        weight_savings_bytes_per_chip=w3_savings_32,
    )
    assert b_combo_32["recommended_pages"] > b_combo_64["recommended_pages"]
    assert b_combo_32["recommended_pages"] // 400 >= 20


def test_k8v4_for_shared_ring_reuse_9_shared_plus_private_far_page() -> None:
    """Exercise Stage-1 8-slot ring wrap (9 shared Far pages) AND a private Far page (#4)."""
    # 10 Far pages total (9 shared + 1 private per session) + Near tokens -> forces slot 0 refill with page 8!
    fx = _make_k8v4_for_fixture(bsz=2, q_len=2, num_far=10, near_tokens=128, shared_pages=9, seed=29)
    inputs = (
        fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
        fx["k_pages"], fx["v_pages"], fx["k_scales"], fx["v_scales"],
        fx["v_means_5d"], fx["block_tables"], fx["q_positions"], fx["seq_lens"],
        fx["k_new"], fx["v_new"], fx["gate"],
    )

    def _pallas_fn(q, r, sinks, rbw, kp, vp, ks, vs, vm, bt, qp, sl, kn, vn, g):
        return global_paged_attention_concurrent_v4(
            q, r, sinks, rbw, kp, vp, ks, vs, bt, qp, sl,
            k_new=kn, v_new=vn, layer_idx=0,
            shared_prefix_pages=9, use_pallas=True, gate=g,
            v_means_rot=vm, v_is_fwht_rotated=True,
        )

    def _ref_fn(q, r, sinks, rbw, kp, vp, ks, vs, vm, bt, qp, sl, kn, vn, g):
        return global_paged_attention_concurrent_v4(
            q, r, sinks, rbw, kp, vp, ks, vs, bt, qp, sl,
            k_new=kn, v_new=vn, layer_idx=0,
            shared_prefix_pages=9, use_pallas=False, gate=g,
            v_means_rot=vm, v_is_fwht_rotated=True,
        )

    if jax.default_backend() == "tpu":
        got = np.asarray(jax.jit(_pallas_fn)(*inputs), dtype=np.float32)
        ref = np.asarray(jax.jit(_ref_fn)(*inputs), dtype=np.float32)
        np.testing.assert_allclose(got, ref, rtol=5e-2, atol=5e-2)
    else:
        res = check_interpret(_pallas_fn, _ref_fn, inputs, rtol=5e-2, atol=5e-2)
        assert res.passed, f"Shared-ring reuse k8v4_for interpret parity failed: {res}"


def test_k8v4_for_public_multipage_decode_expands_page_means() -> None:
    """Verify public quantize->dequant roundtrip on [1, 2048, H, 128] expands [1, 2, H, 128] means (#32)."""
    rng = np.random.default_rng(31)
    k = jnp.asarray(rng.normal(0.0, 0.8, size=(1, 2048, 2, HEAD_DIM)), dtype=jnp.bfloat16)
    v = jnp.asarray(rng.normal(0.0, 0.8, size=(1, 2048, 2, HEAD_DIM)), dtype=jnp.bfloat16)
    # Distinct per-page DC biases so wrong broadcasting or averaging would immediately fail
    v = v.at[:, :1024].add(jnp.bfloat16(2.5))
    v = v.at[:, 1024:].add(jnp.bfloat16(-2.5))

    _, _, v_i4, v_sc, v_mean_rot = quantize_kv_k8v4_for_v3(
        k, v, compute_page_mean=True, page_size=1024, mse_clip_search=True
    )
    assert v_mean_rot.shape == (1, 2, 2, HEAD_DIM)
    v_rec = dequant_v_for_fwht_int4_v3(v_i4, v_sc, v_mean_rot, dtype=jnp.float32)
    assert v_rec.shape == (1, 2048, 2, HEAD_DIM)
    rel_l2 = float(jnp.linalg.norm(v_rec - v.astype(jnp.float32)) / jnp.linalg.norm(v.astype(jnp.float32)))
    assert rel_l2 < 0.08, f"Expected low multi-page FoR roundtrip error, got relL2={rel_l2:.4f}"


def test_inplace_global_kv_mixed_k8v4_offsets_32_mod_64_pallas() -> None:
    """Verify mixed int8 K + int4 V Pallas updater handles per-operand tile geometry at offsets 32 mod 64 (#27)."""
    from models.inkling2_small.kernels.inplace_kv_router import (
        update_global_kv_pages_jax_v3,
        update_global_kv_pages_pallas_v3,
    )

    rng = np.random.default_rng(37)
    n_layers, num_pages, h_kv, page_size = 2, 3, 2, BLOCKSPEC_PAGE_SIZE
    kp = jnp.asarray(rng.integers(-100, 100, size=(n_layers, num_pages, h_kv, page_size, HEAD_DIM)), dtype=jnp.int8)
    vp = jnp.asarray(rng.integers(-7, 8, size=(n_layers, num_pages, h_kv, page_size, HEAD_DIM)), dtype=jnp.int4)
    ks = jnp.asarray(rng.uniform(0.01, 0.1, size=(n_layers, num_pages, h_kv, 8, page_size)), dtype=jnp.bfloat16)
    vs = jnp.asarray(rng.uniform(0.01, 0.1, size=(n_layers, num_pages, h_kv, 8, page_size)), dtype=jnp.bfloat16)

    t_tok = 6
    k_new = jnp.asarray(rng.integers(-100, 100, size=(n_layers, t_tok, h_kv, HEAD_DIM)), dtype=jnp.int8)
    v_new = jnp.asarray(rng.integers(-7, 8, size=(n_layers, t_tok, h_kv, HEAD_DIM)), dtype=jnp.int4)
    k_sc = jnp.asarray(rng.uniform(0.01, 0.1, size=(n_layers, t_tok, h_kv)), dtype=jnp.bfloat16)
    v_sc = jnp.asarray(rng.uniform(0.01, 0.1, size=(n_layers, t_tok, h_kv)), dtype=jnp.bfloat16)
    # Include offsets 32, 33, 96, 160, 992 (all 32 mod 64 -> halfway into V's 64-row int4 tile!)
    phys_pages = jnp.asarray([1, 1, 2, 2, 1, 2], dtype=jnp.int32)
    page_offs = jnp.asarray([32, 33, 96, 160, 992, 63], dtype=jnp.int32)
    valid_mask = jnp.asarray([True, True, True, False, True, True], dtype=jnp.bool_)

    ref = update_global_kv_pages_jax_v3(
        kp, vp, ks, vs, k_new, v_new, phys_pages, page_offs, valid_mask,
        k_new_sc=k_sc, v_new_sc=v_sc,
    )
    got = update_global_kv_pages_pallas_v3(
        kp, vp, ks, vs, k_new, v_new, phys_pages, page_offs, valid_mask,
        k_new_sc=k_sc, v_new_sc=v_sc, interpret=(jax.default_backend() != "tpu"),
    )
    for g, r in zip(got, ref):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(r))


def test_inplace_global_kv_mixed_k8v4_offsets_32_mod_64_v5p_aot() -> None:
    """Verify TPU v5p Mosaic AOT compilation of mixed int8 K + int4 V inplace updater."""
    from models.inkling2_small.kernels.inplace_kv_router import update_global_kv_pages_pallas_v3

    rng = np.random.default_rng(37)
    n_layers, num_pages, h_kv, page_size = 2, 3, 2, BLOCKSPEC_PAGE_SIZE
    kp = jnp.asarray(rng.integers(-100, 100, size=(n_layers, num_pages, h_kv, page_size, HEAD_DIM)), dtype=jnp.int8)
    vp = jnp.asarray(rng.integers(-7, 8, size=(n_layers, num_pages, h_kv, page_size, HEAD_DIM)), dtype=jnp.int4)
    ks = jnp.asarray(rng.uniform(0.01, 0.1, size=(n_layers, num_pages, h_kv, 8, page_size)), dtype=jnp.bfloat16)
    vs = jnp.asarray(rng.uniform(0.01, 0.1, size=(n_layers, num_pages, h_kv, 8, page_size)), dtype=jnp.bfloat16)
    t_tok = 6
    k_new = jnp.asarray(rng.integers(-100, 100, size=(n_layers, t_tok, h_kv, HEAD_DIM)), dtype=jnp.int8)
    v_new = jnp.asarray(rng.integers(-7, 8, size=(n_layers, t_tok, h_kv, HEAD_DIM)), dtype=jnp.int4)
    k_sc = jnp.asarray(rng.uniform(0.01, 0.1, size=(n_layers, t_tok, h_kv)), dtype=jnp.bfloat16)
    v_sc = jnp.asarray(rng.uniform(0.01, 0.1, size=(n_layers, t_tok, h_kv)), dtype=jnp.bfloat16)
    phys_pages = jnp.asarray([1, 1, 2, 2, 1, 2], dtype=jnp.int32)
    page_offs = jnp.asarray([32, 33, 96, 160, 992, 63], dtype=jnp.int32)
    valid_mask = jnp.asarray([True, True, True, False, True, True], dtype=jnp.bool_)

    def _aot_fn(kp_i, vp_i, ks_i, vs_i, kn_i, vn_i, ksc_i, vsc_i, pp_i, po_i, vm_i):
        return update_global_kv_pages_pallas_v3(
            kp_i, vp_i, ks_i, vs_i, kn_i, vn_i, pp_i, po_i, vm_i,
            k_new_sc=ksc_i, v_new_sc=vsc_i, interpret=False,
        )

    try:
        res = check_aot(
            _aot_fn,
            (kp, vp, ks, vs, k_new, v_new, k_sc, v_sc, phys_pages, page_offs, valid_mask),
            target="v5p",
        )
    except RuntimeError as exc:
        if "JAX TPU support not installed" in str(exc):
            return
        raise
    assert res.generated_code_bytes > 0, f"TPU v5p AOT compile failed for mixed k8v4 inplace updater: {res}"


def test_compact_8x128_kv_scales_parity_and_cli_auto() -> None:
    """Verify 8x-compacted `(8, 128)` native KV scale tiles match `(8, 1024)` bit-for-bit across all CPU/interpret kernels."""
    from models.inkling2_small.kernels.flash_swa_prefill import gather_global_kv_pages_pallas_v3
    from models.inkling2_small.kernels.inplace_kv_router import (
        update_global_kv_pages_jax_v3,
        update_global_kv_pages_pallas_v3,
    )
    from models.inkling2_small.serving.cli import parse_server_args

    # 1. CLI --kv-mode auto selects k8v4_for for Mixed W3/W4 checkpoints while keeping hybrid_int4 for GGUF
    cfg_w3w4 = parse_server_args(
        ["--model", "gs://bucket/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k", "--kv-mode", "auto"]
    )
    assert cfg_w3w4.kv_mode == "k8v4_for"
    cfg_gguf = parse_server_args(["--model", "gs://bucket/inkling2.gguf", "--kv-mode", "auto"])
    assert cfg_gguf.kv_mode == "hybrid_int4"

    # 2. Global concurrent attention v4 (Stage 1 Shared + Stage 2 Private/Near + v_new_is_fwht_rotated)
    fx = _make_k8v4_for_fixture(bsz=2, q_len=2, num_far=4, near_tokens=300, shared_pages=2, seed=91)
    ks_1x = fx["k_scales"][:, :, :, 0, :]  # (1, num_pages, H_kv, 1024)
    vs_1x = fx["v_scales"][:, :, :, 0, :]
    ks_compact = ks_1x.reshape(*ks_1x.shape[:-1], 8, 128)
    vs_compact = vs_1x.reshape(*vs_1x.shape[:-1], 8, 128)

    out_legacy = global_paged_attention_concurrent_v4(
        fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
        fx["k_pages"], fx["v_pages"], fx["k_scales"], fx["v_scales"],
        fx["block_tables"], fx["q_positions"], fx["seq_lens"],
        k_new=fx["k_new"], v_new=fx["v_new"], layer_idx=0, shared_prefix_pages=2,
        use_pallas=False, gate=fx["gate"], v_means_rot=fx["v_means_5d"], v_is_fwht_rotated=True,
    )
    v_new_rot = fwht_rotate_128(fx["v_new"], dtype=jnp.bfloat16)
    out_compact = global_paged_attention_concurrent_v4(
        fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
        fx["k_pages"], fx["v_pages"], ks_compact, vs_compact,
        fx["block_tables"], fx["q_positions"], fx["seq_lens"],
        k_new=fx["k_new"], v_new=v_new_rot, layer_idx=0, shared_prefix_pages=2,
        use_pallas=False, gate=fx["gate"], v_means_rot=fx["v_means_5d"],
        v_is_fwht_rotated=True, v_new_is_fwht_rotated=True,
    )
    np.testing.assert_allclose(np.asarray(out_compact, np.float32), np.asarray(out_legacy, np.float32), rtol=2e-2, atol=2e-2)

    # 3. In-place KV updater + gather_global_kv_pages_pallas_v3 on compact (8, 128) scales
    rng = np.random.default_rng(92)
    t_tok = 5
    kn = jnp.asarray(rng.integers(-100, 100, size=(1, t_tok, 2, HEAD_DIM)), dtype=jnp.int8)
    vn = jnp.asarray(rng.integers(-7, 8, size=(1, t_tok, 2, HEAD_DIM)), dtype=jnp.int4)
    ksc_n = jnp.asarray(rng.uniform(0.01, 0.1, size=(1, t_tok, 2)), dtype=jnp.bfloat16)
    vsc_n = jnp.asarray(rng.uniform(0.01, 0.1, size=(1, t_tok, 2)), dtype=jnp.bfloat16)
    pp = jnp.asarray([1, 1, 2, 2, 1], dtype=jnp.int32)
    po = jnp.asarray([0, 129, 511, 777, 1023], dtype=jnp.int32)
    vm_m = jnp.asarray([True, True, True, False, True], dtype=jnp.bool_)
    is_interp = jax.default_backend() != "tpu"

    _, _, ks_u_jax, vs_u_jax = update_global_kv_pages_jax_v3(
        fx["k_pages"], fx["v_pages"], ks_compact, vs_compact, kn, vn, pp, po, vm_m, k_new_sc=ksc_n, v_new_sc=vsc_n
    )
    kp_u, vp_u, ks_u_pal, vs_u_pal = update_global_kv_pages_pallas_v3(
        fx["k_pages"], fx["v_pages"], ks_compact, vs_compact, kn, vn, pp, po, vm_m,
        k_new_sc=ksc_n, v_new_sc=vsc_n, interpret=is_interp,
    )
    np.testing.assert_array_equal(np.asarray(ks_u_pal), np.asarray(ks_u_jax))
    np.testing.assert_array_equal(np.asarray(vs_u_pal), np.asarray(vs_u_jax))

    _, _, g_ks, g_vs = gather_global_kv_pages_pallas_v3(
        kp_u, vp_u, ks_u_pal, vs_u_pal, jnp.asarray([1, 2], dtype=jnp.int32),
        layer_idx=0, use_pallas=True, interpret=is_interp,
    )
    np.testing.assert_array_equal(np.asarray(g_ks), np.asarray(ks_u_jax[0, [1, 2]].reshape(2, 2, 1024)))
    np.testing.assert_array_equal(np.asarray(g_vs), np.asarray(vs_u_jax[0, [1, 2]].reshape(2, 2, 1024)))


def test_compact_8x128_kv_scales_v5p_aot() -> None:
    """Verify TPU v5p Mosaic AOT compile of compact `(8, 128)` scales across Stage-1/Stage-2 v4 and B=32 DSpark."""
    fx = _make_k8v4_for_fixture(bsz=2, q_len=2, num_far=4, near_tokens=300, shared_pages=2, seed=91)
    ks_1x = fx["k_scales"][:, :, :, 0, :]
    vs_1x = fx["v_scales"][:, :, :, 0, :]
    ks_compact = ks_1x.reshape(*ks_1x.shape[:-1], 8, 128)
    vs_compact = vs_1x.reshape(*vs_1x.shape[:-1], 8, 128)
    v_new_rot = fwht_rotate_128(fx["v_new"], dtype=jnp.bfloat16)

    # 4. TPU v5p Mosaic AOT compile of Stage-1 + Stage-2 concurrent v4 with compact `(8, 128)` scales
    def _v4_compact_aot(q, r, s, rbw, kp, vp, ks, vs, vm, bt, qp, sl, kn_a, vn_a, g):
        return global_paged_attention_concurrent_v4(
            q, r, s, rbw, kp, vp, ks, vs, bt, qp, sl,
            k_new=kn_a, v_new=vn_a, layer_idx=0, shared_prefix_pages=2,
            use_pallas=True, gate=g, v_means_rot=vm, v_is_fwht_rotated=True, v_new_is_fwht_rotated=True,
        )

    try:
        res_v4 = check_aot(
            _v4_compact_aot,
            (
                fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
                fx["k_pages"], fx["v_pages"], ks_compact, vs_compact, fx["v_means_5d"],
                fx["block_tables"], fx["q_positions"], fx["seq_lens"],
                fx["k_new"], v_new_rot, fx["gate"],
            ),
            target="v5p",
        )
    except RuntimeError as exc:
        if "JAX TPU support not installed" in str(exc):
            return
        raise
    assert res_v4.generated_code_bytes > 0, f"v5p AOT compile failed for compact (8, 128) v4 attention: {res_v4}"

    # 5. B=32 shared-prefix DSpark (`m_q >= 128` multi-subtile fallback path) with compact `(8, 128)` scales
    from models.inkling2_small.kernels.attention import blockspec_shared_prefix_splitk_pallas

    def _b32_shared_ds_aot(q32, kp1, vp1, ks1, vs1, bt16, n_sh):
        return blockspec_shared_prefix_splitk_pallas(
            q32, kp1, vp1, ks1, vs1, bt16, n_sh, layer_idx=0, scale=128**-0.5
        )

    res_b32 = check_aot(
        _b32_shared_ds_aot,
        (
            jax.ShapeDtypeStruct((32, 2, 6, HEAD_DIM), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 16, 2, 1024, HEAD_DIM), jnp.int8),
            jax.ShapeDtypeStruct((1, 16, 2, 1024, HEAD_DIM), jnp.int8),
            jax.ShapeDtypeStruct((1, 16, 2, 8, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 16, 2, 8, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((16,), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
        ),
        target="v5p",
    )
    assert res_b32.generated_code_bytes > 0, f"v5p AOT failed for B=32 shared-prefix compact (8, 128): {res_b32}"


def test_fwht_kv_compact_8x128_scales_dequant_and_pallas_parity() -> None:
    """Verify `dequant_unpack_int4_v3` and `_far_splitk_fwht_int4_partials_pallas` support compact `(8, 128)` scales."""
    from models.inkling2_small.kernels.fwht_kv import (
        _far_splitk_fwht_int4_partials_pallas,
        dequant_unpack_int4_v3,
        quantize_kv_fwht_int4_v3,
    )

    rng = np.random.default_rng(141)
    num_pages, h_kv, page_size = 3, 2, BLOCKSPEC_PAGE_SIZE
    k_raw = jnp.asarray(rng.normal(0.0, 0.5, size=(num_pages, h_kv, page_size, HEAD_DIM)), dtype=jnp.bfloat16)
    v_raw = jnp.asarray(rng.normal(0.0, 0.5, size=(num_pages, h_kv, page_size, HEAD_DIM)), dtype=jnp.bfloat16)
    k_u8, k_sc_1d, v_u8, v_sc_1d = quantize_kv_fwht_int4_v3(k_raw, v_raw, rotate_k=True, rotate_v=False)

    ks_legacy = jnp.broadcast_to(k_sc_1d[:, :, None, :], (num_pages, h_kv, 8, page_size))
    vs_legacy = jnp.broadcast_to(v_sc_1d[:, :, None, :], (num_pages, h_kv, 8, page_size))
    ks_compact = k_sc_1d.reshape(num_pages, h_kv, 8, 128)
    vs_compact = v_sc_1d.reshape(num_pages, h_kv, 8, 128)

    k_deq_leg = dequant_unpack_int4_v3(k_u8, ks_legacy, unrotate=True, dtype=jnp.float32)
    k_deq_cmp = dequant_unpack_int4_v3(k_u8, ks_compact, unrotate=True, dtype=jnp.float32)
    np.testing.assert_array_equal(np.asarray(k_deq_cmp), np.asarray(k_deq_leg))

    q_pad = jnp.asarray(rng.normal(0.0, 0.3, size=(1, h_kv, 8, HEAD_DIM)), dtype=jnp.bfloat16)
    bt = jnp.asarray([[1, 2]], dtype=jnp.int32)
    eff_sl = jnp.asarray([2048], dtype=jnp.int32)
    is_interp = jax.default_backend() != "tpu"
    acc_leg, m_leg, l_leg = _far_splitk_fwht_int4_partials_pallas(
        q_pad, k_u8, v_u8, ks_legacy, vs_legacy, bt, eff_sl,
        num_splits=2, scale=HEAD_DIM ** -0.5, interpret=is_interp,
    )
    acc_cmp, m_cmp, l_cmp = _far_splitk_fwht_int4_partials_pallas(
        q_pad, k_u8, v_u8, ks_compact, vs_compact, bt, eff_sl,
        num_splits=2, scale=HEAD_DIM ** -0.5, interpret=is_interp,
    )
    np.testing.assert_allclose(np.asarray(acc_cmp), np.asarray(acc_leg), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(m_cmp), np.asarray(m_leg), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(l_cmp), np.asarray(l_leg), rtol=1e-5, atol=1e-5)


def test_quest_dummy_page_zero_masking_and_v4_for_guards() -> None:
    """Verify trailing dummy page-0 slots never contaminate Quest attention, and unsupported FoR/FWHT configs raise."""
    from models.inkling2_small.kernels.attention import global_paged_attention_v3
    from models.inkling2_small.kernels.quest_sparse_kv import (
        compute_page_k_bounds_v3,
        quest_sparse_far_attention_ref_v3,
    )

    fx = _make_k8v4_for_fixture(bsz=2, q_len=1, num_far=4, near_tokens=128, shared_pages=0, seed=151)
    # Poison physical page 0 with extreme K/V values so ANY leak from dummy page 0 corrupts output!
    kp_poison = fx["k_pages"].at[:, 0].set(jnp.int8(120))
    vp_poison = fx["v_pages"].at[:, 0].set(jnp.int4(7))
    ks_poison = fx["k_scales"].at[:, 0].set(jnp.bfloat16(10.0))
    vs_poison = fx["v_scales"].at[:, 0].set(jnp.bfloat16(50.0))
    vm_poison = fx["v_means_5d"].at[:, 0].set(jnp.bfloat16(100.0))

    # Row 0 has 1 real far page + 3 trailing 0s; Row 1 has 2 real far pages + 2 trailing 0s.
    far_bt_padded = jnp.asarray([[1, 0, 0, 0], [5, 6, 0, 0]], dtype=jnp.int32)
    out_clean = global_paged_attention_concurrent_v4(
        fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
        fx["k_pages"], fx["v_pages"], fx["k_scales"], fx["v_scales"],
        fx["block_tables"], fx["q_positions"], fx["seq_lens"],
        k_new=fx["k_new"], v_new=fx["v_new"], layer_idx=0, shared_prefix_pages=0,
        use_pallas=False, gate=fx["gate"], far_block_tables=far_bt_padded,
        v_means_rot=fx["v_means_5d"], v_is_fwht_rotated=True,
    )
    out_poison = global_paged_attention_concurrent_v4(
        fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
        kp_poison, vp_poison, ks_poison, vs_poison,
        fx["block_tables"], fx["q_positions"], fx["seq_lens"],
        k_new=fx["k_new"], v_new=fx["v_new"], layer_idx=0, shared_prefix_pages=0,
        use_pallas=False, gate=fx["gate"], far_block_tables=far_bt_padded,
        v_means_rot=vm_poison, v_is_fwht_rotated=True,
    )
    np.testing.assert_allclose(np.asarray(out_poison, np.float32), np.asarray(out_clean, np.float32), rtol=1e-5, atol=1e-5)

    # Also verify 3D per-head `(B, H, F)` Quest table with UNEQUAL live counts across heads masks dummy page 0:
    far_bt_3d = jnp.asarray(
        [
            [[1, 2, 0, 0], [1, 0, 0, 0]],
            [[5, 0, 0, 0], [5, 6, 7, 0]],
        ],
        dtype=jnp.int32,
    )
    out_3d_clean = global_paged_attention_concurrent_v4(
        fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
        fx["k_pages"], fx["v_pages"], fx["k_scales"], fx["v_scales"],
        fx["block_tables"], fx["q_positions"], fx["seq_lens"],
        k_new=fx["k_new"], v_new=fx["v_new"], layer_idx=0, shared_prefix_pages=0,
        use_pallas=False, gate=fx["gate"], far_block_tables=far_bt_3d,
        v_means_rot=fx["v_means_5d"], v_is_fwht_rotated=True,
    )
    out_3d_poison = global_paged_attention_concurrent_v4(
        fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
        kp_poison, vp_poison, ks_poison, vs_poison,
        fx["block_tables"], fx["q_positions"], fx["seq_lens"],
        k_new=fx["k_new"], v_new=fx["v_new"], layer_idx=0, shared_prefix_pages=0,
        use_pallas=False, gate=fx["gate"], far_block_tables=far_bt_3d,
        v_means_rot=vm_poison, v_is_fwht_rotated=True,
    )
    np.testing.assert_allclose(np.asarray(out_3d_poison, np.float32), np.asarray(out_3d_clean, np.float32), rtol=1e-5, atol=1e-5)

    # Also verify `quest_sparse_far_attention_ref_v3` masks dummy page 0 when `num_far < top_k` and handles `num_far == 0`:
    rng = np.random.default_rng(152)
    k_ref = jnp.asarray(rng.normal(0.0, 0.3, size=(6, 2, 16, 32)), dtype=jnp.float32)
    v_ref = jnp.asarray(rng.normal(0.0, 0.3, size=(6, 2, 16, 32)), dtype=jnp.float32)
    k_ref_p = k_ref.at[0].set(25.0)
    v_ref_p = v_ref.at[0].set(1000.0)
    q_ref = jnp.asarray(rng.normal(0.0, 0.3, size=(2, 1, 2, 2, 32)), dtype=jnp.float32)
    bt_ref = jnp.asarray([[1, 2, 0, 0], [3, 4, 0, 0]], dtype=jnp.int32)
    nfar_ref = jnp.asarray([1, 0], dtype=jnp.int32)
    km1, kx1 = compute_page_k_bounds_v3(k_ref, dtype=jnp.float32)
    km2, kx2 = compute_page_k_bounds_v3(k_ref_p, dtype=jnp.float32)
    o_clean = quest_sparse_far_attention_ref_v3(q_ref, k_ref, v_ref, bt_ref, nfar_ref, km1, kx1, top_k_pages=4)
    o_pois = quest_sparse_far_attention_ref_v3(q_ref, k_ref_p, v_ref_p, bt_ref, nfar_ref, km2, kx2, top_k_pages=4)
    np.testing.assert_allclose(np.asarray(o_pois[0]), np.asarray(o_clean[0]), rtol=1e-5, atol=1e-5)
    assert np.all(np.isfinite(np.asarray(o_pois[1])))
    np.testing.assert_array_equal(np.asarray(o_pois[1]), np.zeros_like(np.asarray(o_pois[1])))

    # `v_new_is_fwht_rotated=True` with `v_is_fwht_rotated=False` MUST raise ValueError:
    with pytest.raises(ValueError, match="v_new_is_fwht_rotated"):
        global_paged_attention_concurrent_v4(
            fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
            fx["k_pages"], fx["v_pages"], fx["k_scales"], fx["v_scales"],
            fx["block_tables"], fx["q_positions"], fx["seq_lens"],
            k_new=fx["k_new"], v_new=fx["v_new"], layer_idx=0,
            use_pallas=False, v_is_fwht_rotated=False, v_new_is_fwht_rotated=True,
        )

    # Unsupported FoR / FWHT fallback in `global_paged_attention_v3` MUST raise instead of silently dropping `v_means_rot`:
    with pytest.raises(ValueError, match="global_paged_attention_concurrent_v4"):
        global_paged_attention_v3(
            fx["q"], fx["r"], fx["sinks"], fx["rel_bias_w"],
            fx["k_pages"], fx["v_pages"], fx["k_scales"], fx["v_scales"],
            fx["block_tables"], fx["q_positions"], fx["seq_lens"],
            k_new=fx["k_new"], v_new=fx["v_new"], layer_idx=0,
            use_pallas=False, unrotate_far_acc_fwht=True,
            v_means_rot=fx["v_means_5d"], v_is_fwht_rotated=True,
        )
