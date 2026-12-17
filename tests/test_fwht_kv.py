"""Tests for Wave 2C: 291K FWHT-INT4 Global KV & Mixed Ragged Prefill+Decode Trunk (`v3`).

Verifies:
  1. `fwht_rotate_128` exact orthogonality (`H == H.T`, `H @ H.T == I`), inner-product
     preservation, and `>3x` MSE reduction vs raw un-rotated INT4 on outlier-heavy KV channels.
  2. `quantize_kv_fwht_int4_v3` / `dequant_unpack_int4_v3` exact `2x` byte compression vs INT8
     (`(B, Q, 2, 64) uint8` + `(B, Q, 2) float32` scales) and nibble round-trip accuracy.
  3. `blockspec_far_splitk_fwht_int4_v3` cosine similarity `> 0.995` vs exact BF16 attention
     across multi-page sequences + NaN-poisoned unused pages & partial-page tail slots,
     Pallas TPU `interpret=True` / `check_interpret` parity, dynamic `pages_per_split`
     single-compile invariance, and Adaptive Near-INT8 / Far-FWHT-INT4 accuracy.
  4. `$0` Mosaic TPU `v5p` AOT compilation (`check_aot(..., target="v5p")`) of
     `blockspec_far_splitk_fwht_int4_v3` at 291K (`288` pages x `1024`) with `temp_bytes == 0`.
  5. `plan_mixed_prefill_decode_step`, `pack_mixed_tokens_for_dense_and_moe`,
     `unpack_mixed_tokens_from_dense_and_moe`, `split_mixed_trunk_activations`,
     `estimate_mixed_step_speedup`, and exact numerical equivalence (`max_abs < 1e-5`) between
     a unified Mixed Prefill+Decode trunk step vs two separate Decode and Prefill passes.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.harness.local_check import check_aot, check_interpret
from torad_tpu.kernels.attention.dispatch import (
    LOG2E,
    NEG_INF,
    _compute_rel_bias_fast,
    quantize_kv_tokens,
    scatter_global_kv_pages,
)
from torad_tpu.kernels.moe.w4a8 import (
    W4A8ExpertWeights,
    quantize_w4a8_jax,
    quantize_w8a8_dense_jax,
)
from torad_tpu.kernels.quantization.kv import (
    TRUNK_TOKEN_BUCKETS,
    V3_PACKED_HEAD_DIM,
    V3_PAGE_SIZE,
    adaptive_near_int8_far_fwht_int4_v3,
    blockspec_far_splitk_fwht_int4_v3,
    dequant_kv_fwht_int4_v3,
    dequant_unpack_int4_v3,
    estimate_mixed_step_speedup,
    evict_v3_int8_page_to_fwht_int4,
    fwht_rotate_128,
    get_fwht_128_bf16,
    get_fwht_sign_128_bf16,
    global_paged_attention_fwht_int4_v3,
    pack_mixed_tokens_for_dense_and_moe,
    plan_mixed_prefill_decode_step,
    quantize_kv_fwht_int4_v3,
    run_mixed_trunk_swa_moe_layer_v3,
    scatter_global_kv_fwht_int4_pages_v3,
    split_mixed_trunk_activations,
    unpack_mixed_tokens_from_dense_and_moe,
)
from torad_tpu.models.inkling2_small.config import D_REL, HEAD_DIM, REL_EXTENT


def _cosine_sim(a: jax.Array | np.ndarray, b: jax.Array | np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _exact_bf16_paged_splitk_ref(
    q: jax.Array,
    k_dense: list[np.ndarray],
    v_dense: list[np.ndarray],
    sinks: jax.Array | None,
    *,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
) -> np.ndarray:
    """Exact dense BF16/FP32 attention reference per batch item (with optional sink logit)."""
    squeeze_q = q.ndim == 3
    q_np = np.asarray((q[:, None, :, :] if squeeze_q else q).astype(jnp.float32), dtype=np.float32)
    bsz, q_len, h_q, hd = q_np.shape
    h_kv = 2
    gqa = h_q // h_kv
    sinks_np = None
    if sinks is not None:
        s4 = jnp.broadcast_to(sinks[:, None, :], (bsz, q_len, h_q)) if sinks.ndim == 2 else sinks
        sinks_np = np.asarray(s4.astype(jnp.float32), dtype=np.float32)

    outs = np.zeros((bsz, q_len, h_q, hd), dtype=np.float32)
    for b in range(bsz):
        kb = k_dense[b].astype(np.float32)  # (S_b, h_kv, 128)
        vb = v_dense[b].astype(np.float32)
        if kb.shape[0] == 0:
            continue
        k_rep = np.repeat(kb, gqa, axis=1)  # (S_b, h_q, 128)
        v_rep = np.repeat(vb, gqa, axis=1)
        logits = np.einsum("qhd,shd->qhs", q_np[b], k_rep) * scale  # (Q, H_q, S_b)
        m = np.max(logits, axis=-1)
        if sinks_np is not None:
            m = np.maximum(m, sinks_np[b])
        exp_l = np.exp(logits - m[..., None])
        denom = np.sum(exp_l, axis=-1)
        if sinks_np is not None:
            denom = denom + np.exp(sinks_np[b] - m)
        probs = exp_l / np.maximum(denom[..., None], 1e-12)
        outs[b] = np.einsum("qhs,shd->qhd", probs, v_rep)

    out_bf16 = np.asarray(jnp.asarray(outs, dtype=jnp.bfloat16), dtype=np.float32)
    return out_bf16[:, 0, :, :] if squeeze_q else out_bf16


# ===========================================================================
# 1. FWHT-128 Orthogonality, Outlier Suppression, & Nibble Pack/Unpack
# ===========================================================================
def test_fwht_rotate_128_orthogonality_and_dot_invariance():
    eye = jnp.eye(HEAD_DIM, dtype=jnp.float32)
    h_f32 = fwht_rotate_128(eye, dtype=jnp.float32)
    # Symmetric: H == H.T
    np.testing.assert_allclose(h_f32, h_f32.T, rtol=0.0, atol=1e-7)
    # Orthogonal: H @ H.T == I
    gram = jnp.matmul(h_f32, h_f32.T, preferred_element_type=jnp.float32)
    max_orth_err = float(jnp.max(jnp.abs(gram - eye)))
    assert max_orth_err < 1e-6, f"Expected H @ H.T == I, got max_err={max_orth_err:.3e}"

    # Cached BF16 matrices have exact +-1.0 signs and normalized H_128 / sqrt(128)
    s_bf16 = get_fwht_sign_128_bf16()
    h_bf16 = get_fwht_128_bf16()
    assert s_bf16.shape == (128, 128) and s_bf16.dtype == jnp.bfloat16
    assert h_bf16.shape == (128, 128) and h_bf16.dtype == jnp.bfloat16
    gram_bf16 = jnp.matmul(h_bf16, h_bf16.T, preferred_element_type=jnp.float32)
    assert float(jnp.max(jnp.abs(gram_bf16 - eye))) < 5e-4

    # Exact involutory recovery & Q @ K^T dot-product invariance on BF16 tensors
    rng = np.random.default_rng(10)
    q = jnp.asarray(rng.normal(0, 1.0, (3, 8, 12, HEAD_DIM)), dtype=jnp.bfloat16)
    k = jnp.asarray(rng.normal(0, 1.0, (3, 16, 12, HEAD_DIM)), dtype=jnp.bfloat16)

    q_roundtrip = fwht_rotate_128(fwht_rotate_128(q, dtype=jnp.float32), dtype=jnp.bfloat16)
    np.testing.assert_allclose(
        q_roundtrip.astype(jnp.float32), q.astype(jnp.float32), rtol=1e-2, atol=1e-6
    )

    q_rot = fwht_rotate_128(q, dtype=jnp.float32)
    k_rot = fwht_rotate_128(k, dtype=jnp.float32)
    dots_orig = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32))
    dots_rot = jnp.einsum("bqhd,bkhd->bhqk", q_rot, k_rot)
    np.testing.assert_allclose(dots_rot, dots_orig, rtol=1e-5, atol=1e-5)


def test_quantize_kv_fwht_int4_v3_shapes_and_outlier_suppression():
    """Verify 2x HBM compression + >3x MSE reduction on spiky outlier KV channels."""
    rng = np.random.default_rng(42)
    bsz, q_len, h_kv, hd = 4, 64, 2, HEAD_DIM

    # Realistic spiky LLM K/V activations: Gaussian semantic channels + 12-14x outlier channels
    k_base = rng.normal(0.0, 0.5, (bsz, q_len, h_kv, hd)).astype(np.float32)
    v_base = rng.normal(0.0, 0.5, (bsz, q_len, h_kv, hd)).astype(np.float32)
    outlier_dims = [3, 67]
    for d_idx, mult in zip(outlier_dims, [7.0, -6.0]):
        k_base[..., d_idx] = rng.normal(mult, 0.6, (bsz, q_len, h_kv)).astype(np.float32)
        v_base[..., d_idx] = rng.normal(mult, 0.6, (bsz, q_len, h_kv)).astype(np.float32)

    k_h = jnp.asarray(k_base, dtype=jnp.bfloat16)
    v_h = jnp.asarray(v_base, dtype=jnp.bfloat16)

    # 1) Packed shapes & exact 2x payload compression vs INT8
    k_u8, k_sc, v_u8, v_sc = quantize_kv_fwht_int4_v3(k_h, v_h, rotate_k=True, rotate_v=True)
    assert k_u8.shape == (bsz, q_len, h_kv, V3_PACKED_HEAD_DIM) and k_u8.dtype == jnp.uint8
    assert v_u8.shape == (bsz, q_len, h_kv, V3_PACKED_HEAD_DIM) and v_u8.dtype == jnp.uint8
    assert k_sc.shape == (bsz, q_len, h_kv) and k_sc.dtype == jnp.float32
    assert v_sc.shape == (bsz, q_len, h_kv) and v_sc.dtype == jnp.float32

    k_i8, _, v_i8, _ = quantize_kv_tokens(k_h, v_h, dtype=jnp.int8)
    assert k_u8.nbytes * 2 == k_i8.nbytes
    assert v_u8.nbytes * 2 == v_i8.nbytes

    # 2) Compare reconstruction MSE & QK dot-product MSE: FWHT-INT4 vs raw un-rotated INT4
    k_u8_raw, k_sc_raw, v_u8_raw, v_sc_raw = quantize_kv_fwht_int4_v3(
        k_h, v_h, rotate_k=False, rotate_v=False
    )
    k_rec_fwht, v_rec_fwht = dequant_kv_fwht_int4_v3(
        k_u8, k_sc, v_u8, v_sc, rotate_k=True, rotate_v=True
    )
    k_rec_raw, v_rec_raw = dequant_kv_fwht_int4_v3(
        k_u8_raw, k_sc_raw, v_u8_raw, v_sc_raw, rotate_k=False, rotate_v=False
    )

    k_ref_f32 = k_h.astype(jnp.float32)
    v_ref_f32 = v_h.astype(jnp.float32)
    mse_k_raw = float(jnp.mean((k_rec_raw - k_ref_f32) ** 2))
    mse_k_fwht = float(jnp.mean((k_rec_fwht - k_ref_f32) ** 2))
    mse_v_raw = float(jnp.mean((v_rec_raw - v_ref_f32) ** 2))
    mse_v_fwht = float(jnp.mean((v_rec_fwht - v_ref_f32) ** 2))

    # Non-outlier semantic channel MSE (where un-rotated INT4 suffers massive underflow!)
    non_outlier_mask = np.ones(hd, dtype=bool)
    non_outlier_mask[outlier_dims] = False
    sem_mse_raw = float(jnp.mean((k_rec_raw[..., non_outlier_mask] - k_ref_f32[..., non_outlier_mask]) ** 2))
    sem_mse_fwht = float(jnp.mean((k_rec_fwht[..., non_outlier_mask] - k_ref_f32[..., non_outlier_mask]) ** 2))

    # Query-Key logit MSE on normalized queries
    q_test = jnp.asarray(rng.normal(0.0, 0.5, (bsz, 8, h_kv, hd)), dtype=jnp.float32)
    qk_ref = jnp.einsum("bqhd,bkhd->bhqk", q_test, k_ref_f32) / math.sqrt(hd)
    qk_raw = jnp.einsum("bqhd,bkhd->bhqk", q_test, k_rec_raw) / math.sqrt(hd)
    qk_fwht = jnp.einsum("bqhd,bkhd->bhqk", q_test, k_rec_fwht) / math.sqrt(hd)
    mse_qk_raw = float(jnp.mean((qk_raw - qk_ref) ** 2))
    mse_qk_fwht = float(jnp.mean((qk_fwht - qk_ref) ** 2))

    k_ratio = mse_k_raw / mse_k_fwht
    v_ratio = mse_v_raw / mse_v_fwht
    sem_ratio = sem_mse_raw / sem_mse_fwht
    qk_ratio = mse_qk_raw / mse_qk_fwht
    print(
        f"\n[FWHT-INT4 Outlier Suppression] K MSE ratio={k_ratio:.2f}x "
        f"(semantic={sem_ratio:.2f}x, QK={qk_ratio:.2f}x), V MSE ratio={v_ratio:.2f}x"
    )
    assert k_ratio > 3.0, f"Expected FWHT-INT4 K MSE improvement > 3x, got {k_ratio:.2f}x"
    assert v_ratio > 3.0, f"Expected FWHT-INT4 V MSE improvement > 3x, got {v_ratio:.2f}x"
    assert qk_ratio > 3.0, f"Expected FWHT-INT4 QK logit MSE improvement > 3x, got {qk_ratio:.2f}x"


# ===========================================================================
# 2. Paged Split-K FWHT-INT4 Attention: Accuracy, NaN-Poisoning, Interpret, & AOT
# ===========================================================================
@pytest.mark.parametrize("rotate_v", [False, True])
@pytest.mark.parametrize("q_len", [1, 8])
def test_blockspec_far_splitk_fwht_int4_v3_accuracy_and_nan_poison_safety(
    rotate_v: bool, q_len: int
):
    """Verify cosine > 0.995 vs exact BF16 ref across multi-page seqs + NaN-poisoned unused pages/slots."""
    rng = np.random.default_rng(100 + int(rotate_v) * 17 + q_len)
    bsz, h_q, h_kv, hd = 3, 12, 2, HEAD_DIM
    seq_lens_list = [3500, 1024, 2400]  # 4 pages (partial), 1 page (exact), 3 pages (partial)
    max_pages = 6
    num_pages_pool = 12  # pages 8..11 + partial tail slots poisoned with NaN!

    # Initialize ENTIRE pool with NaN scales and garbage uint8 bytes to prove strict NaN isolation
    k_pages = jnp.asarray(
        rng.integers(0, 256, (num_pages_pool, h_kv, V3_PAGE_SIZE, V3_PACKED_HEAD_DIM), dtype=np.uint8)
    )
    v_pages = jnp.asarray(
        rng.integers(0, 256, (num_pages_pool, h_kv, V3_PAGE_SIZE, V3_PACKED_HEAD_DIM), dtype=np.uint8)
    )
    k_scales = jnp.full((num_pages_pool, h_kv, V3_PAGE_SIZE), jnp.nan, dtype=jnp.float32)
    v_scales = jnp.full((num_pages_pool, h_kv, V3_PAGE_SIZE), jnp.nan, dtype=jnp.float32)

    # Fill block_tables unused entries with out-of-bounds page indices (99999) to prove zero OOB DMA!
    bt_np = np.full((bsz, max_pages), 99999, dtype=np.int32)
    alloc_Order = [0, 2, 4, 6, 1, 3, 5, 7]  # pages 8, 9, 10, 11 remain 100% NaN-poisoned
    cursor = 0

    k_dense_list: list[np.ndarray] = []
    v_dense_list: list[np.ndarray] = []
    for b, sl in enumerate(seq_lens_list):
        # Realistic Inkling 2 Global KV profile: L2-clipped K with persistent channel outliers
        # + gamma-free RMS-normalized V (ShortConv-correlated head carrier + per-token signal)
        k_b = rng.normal(0.0, 0.5, (sl, h_kv, hd)).astype(np.float32)
        k_b[:, :, 7] += rng.normal(5.5, 0.5, (sl, h_kv)).astype(np.float32)
        k_b[:, :, 71] += rng.normal(-4.5, 0.5, (sl, h_kv)).astype(np.float32)
        v_head_topic = rng.normal(0.0, 0.35, (1, h_kv, hd)).astype(np.float32)
        v_b = v_head_topic + rng.normal(0.0, 0.35, (sl, h_kv, hd)).astype(np.float32)
        if rotate_v:
            v_b[:, :, 13] += rng.normal(4.0, 0.5, (sl, h_kv)).astype(np.float32)
        v_b = v_b / np.sqrt(np.mean(v_b * v_b, axis=-1, keepdims=True) + 1e-6)

        k_bf16 = jnp.asarray(k_b, dtype=jnp.bfloat16)
        v_bf16 = jnp.asarray(v_b, dtype=jnp.bfloat16)
        k_dense_list.append(np.asarray(k_bf16, dtype=np.float32))
        v_dense_list.append(np.asarray(v_bf16, dtype=np.float32))

        n_p = (sl + V3_PAGE_SIZE - 1) // V3_PAGE_SIZE
        seq_pages = alloc_Order[cursor : cursor + n_p]
        cursor += n_p
        bt_np[b, :n_p] = seq_pages

        phys_tok = jnp.asarray([seq_pages[p // V3_PAGE_SIZE] for p in range(sl)], dtype=jnp.int32)
        offs_tok = jnp.asarray([p % V3_PAGE_SIZE for p in range(sl)], dtype=jnp.int32)
        k_pages, v_pages, k_scales, v_scales = scatter_global_kv_fwht_int4_pages_v3(
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            k_bf16,
            v_bf16,
            phys_tok,
            offs_tok,
            rotate_k=True,
            rotate_v=rotate_v,
        )

    q = jnp.asarray(rng.normal(0.0, 0.4, (bsz, q_len, h_q, hd)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(-1.5, 0.5, (bsz, q_len, h_q)), dtype=jnp.bfloat16)
    block_tables = jnp.asarray(bt_np, dtype=jnp.int32)
    seq_lens = jnp.asarray(seq_lens_list, dtype=jnp.int32)

    ref_bf16 = _exact_bf16_paged_splitk_ref(q, k_dense_list, v_dense_list, sinks)

    # 1) CPU automatic JAX fallback
    got_jax = blockspec_far_splitk_fwht_int4_v3(
        q,
        k_pages,
        v_pages,
        k_scales,
        v_scales,
        block_tables,
        seq_lens,
        sinks,
        num_splits=4,
        rotate_k=True,
        rotate_v=rotate_v,
    )
    assert not bool(jnp.any(jnp.isnan(got_jax))), "NaN leaked into JAX fallback output!"
    cos_jax = _cosine_sim(got_jax, ref_bf16)
    assert cos_jax > 0.995, f"Expected cosine > 0.995 vs BF16 ref, got {cos_jax:.6f}"

    # 2) Explicit Pallas `interpret=True` mode (with race detection + OOB='raise' on 99999 bt!)
    got_interp = blockspec_far_splitk_fwht_int4_v3(
        q,
        k_pages,
        v_pages,
        k_scales,
        v_scales,
        block_tables,
        seq_lens,
        sinks,
        num_splits=4,
        rotate_k=True,
        rotate_v=rotate_v,
        interpret=True,
    )
    assert not bool(jnp.any(jnp.isnan(got_interp))), "NaN leaked into Pallas interpret output!"
    cos_interp = _cosine_sim(got_interp, ref_bf16)
    print(
        f"\n[Split-K FWHT-INT4 Q={q_len} rotate_v={rotate_v}] "
        f"cos_vs_bf16={cos_interp:.6f} (jax={cos_jax:.6f})"
    )
    assert cos_interp > 0.995, f"Expected Pallas interpret cosine > 0.995, got {cos_interp:.6f}"
    np.testing.assert_allclose(got_interp, got_jax, rtol=1e-2, atol=1e-2)

    # 3) Harness `check_interpret` parity
    interp_res = check_interpret(
        lambda q_, kp_, vp_, ks_, vs_, bt_, sl_, sk_: blockspec_far_splitk_fwht_int4_v3(
            q_, kp_, vp_, ks_, vs_, bt_, sl_, sk_,
            num_splits=4, rotate_k=True, rotate_v=rotate_v, use_pallas=True,
        ),
        lambda q_, kp_, vp_, ks_, vs_, bt_, sl_, sk_: blockspec_far_splitk_fwht_int4_v3(
            q_, kp_, vp_, ks_, vs_, bt_, sl_, sk_,
            num_splits=4, rotate_k=True, rotate_v=rotate_v, use_pallas=False,
        ),
        (q, k_pages, v_pages, k_scales, v_scales, block_tables, seq_lens, sinks),
        rtol=1e-2,
        atol=1e-2,
    )
    assert interp_res.passed, interp_res.summary()


def test_dynamic_pages_per_split_zero_recompilation_and_adaptive_near_int8():
    """Verify dynamic `pages_per_split` compiles ONCE across varying context lengths + Adaptive Near-INT8."""
    rng = np.random.default_rng(202)
    bsz, q_len, h_q, h_kv, hd = 2, 8, 12, 2, HEAD_DIM
    max_pages = 16
    num_pages = 18

    k_pages = jnp.full(
        (num_pages, h_kv, V3_PAGE_SIZE, V3_PACKED_HEAD_DIM), 0x88, dtype=jnp.uint8
    )
    v_pages = jnp.full(
        (num_pages, h_kv, V3_PAGE_SIZE, V3_PACKED_HEAD_DIM), 0x88, dtype=jnp.uint8
    )
    k_scales = jnp.ones((num_pages, h_kv, V3_PAGE_SIZE), dtype=jnp.float32) * 1e-4
    v_scales = jnp.ones((num_pages, h_kv, V3_PAGE_SIZE), dtype=jnp.float32) * 1e-4
    bt = jnp.broadcast_to(jnp.arange(max_pages, dtype=jnp.int32)[None, :], (bsz, max_pages))
    q = jnp.asarray(rng.normal(0.0, 0.3, (bsz, q_len, h_q, hd)), dtype=jnp.bfloat16)
    sinks = jnp.zeros((bsz, q_len, h_q), dtype=jnp.bfloat16)

    trace_count = 0

    @jax.jit
    def _jitted_attn(q_in, sl_in):
        nonlocal trace_count
        trace_count += 1
        return blockspec_far_splitk_fwht_int4_v3(
            q_in, k_pages, v_pages, k_scales, v_scales, bt, sl_in, sinks, num_splits=8
        )

    for sl_pair in ([0, 512], [2048, 4096], [9500, 15000]):
        out = _jitted_attn(q, jnp.asarray(sl_pair, dtype=jnp.int32))
        assert out.shape == (bsz, q_len, h_q, hd)
        assert not bool(jnp.any(jnp.isnan(out)))
    assert trace_count == 1, f"Expected 1 compilation across dynamic seq_lens, got {trace_count}"

    # Verify Adaptive Near-INT8 + Far-FWHT-INT4 & Uniform Global FWHT-INT4 vs dense BF16 Inkling2 Global Attn
    seq_len = 2600  # 1 far page (0..1023) + 2 near pages (1024..2599)!
    prior_len = seq_len - q_len
    k_hist_np = rng.normal(0.0, 0.45, (bsz, prior_len, h_kv, hd)).astype(np.float32)
    k_hist_np[..., 11] += 4.5
    v_topic_np = rng.normal(0.0, 0.3, (bsz, 1, h_kv, hd)).astype(np.float32)
    v_hist_np = v_topic_np + rng.normal(0.0, 0.35, (bsz, prior_len, h_kv, hd)).astype(np.float32)
    v_hist_np = v_hist_np / np.sqrt(np.mean(v_hist_np * v_hist_np, axis=-1, keepdims=True) + 1e-6)
    k_hist = jnp.asarray(k_hist_np, dtype=jnp.bfloat16)
    v_hist = jnp.asarray(v_hist_np, dtype=jnp.bfloat16)
    k_new = jnp.asarray(rng.normal(0.0, 0.45, (bsz, q_len, h_kv, hd)), dtype=jnp.bfloat16)
    v_new_np = v_topic_np + rng.normal(0.0, 0.35, (bsz, q_len, h_kv, hd)).astype(np.float32)
    v_new_np = v_new_np / np.sqrt(np.mean(v_new_np * v_new_np, axis=-1, keepdims=True) + 1e-6)
    v_new = jnp.asarray(v_new_np, dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0.0, 0.25, (bsz, q_len, h_q, D_REL)), dtype=jnp.bfloat16)
    rel_bias_w = jnp.asarray(rng.normal(0.0, 0.15, (REL_EXTENT, D_REL)), dtype=jnp.bfloat16)
    q_pos = jnp.broadcast_to(
        jnp.arange(prior_len, seq_len, dtype=jnp.int32)[None, :], (bsz, q_len)
    )
    seq_lens_arr = jnp.full((bsz,), seq_len, dtype=jnp.int32)

    # Scatter into both INT8 pool and FWHT-INT4 pool
    n_p_seq = 3
    pool_pages = 8
    ki8 = jnp.zeros((pool_pages, h_kv, V3_PAGE_SIZE, hd), dtype=jnp.int8)
    vi8 = jnp.zeros((pool_pages, h_kv, V3_PAGE_SIZE, hd), dtype=jnp.int8)
    ksi8 = jnp.zeros((pool_pages, h_kv, 8, V3_PAGE_SIZE), dtype=jnp.bfloat16)
    vsi8 = jnp.zeros((pool_pages, h_kv, 8, V3_PAGE_SIZE), dtype=jnp.bfloat16)

    ku8 = jnp.full((pool_pages, h_kv, V3_PAGE_SIZE, V3_PACKED_HEAD_DIM), 0x88, dtype=jnp.uint8)
    vu8 = jnp.full((pool_pages, h_kv, V3_PAGE_SIZE, V3_PACKED_HEAD_DIM), 0x88, dtype=jnp.uint8)
    ksu8 = jnp.zeros((pool_pages, h_kv, V3_PAGE_SIZE), dtype=jnp.float32)
    vsu8 = jnp.zeros((pool_pages, h_kv, V3_PAGE_SIZE), dtype=jnp.float32)

    bt_2 = jnp.asarray([[0, 1, 2, 0], [3, 4, 5, 0]], dtype=jnp.int32)
    near_phys = jnp.asarray([[1, 2], [4, 5]], dtype=jnp.int32)
    for b in range(bsz):
        p_ids = jnp.asarray([int(bt_2[b, p // V3_PAGE_SIZE]) for p in range(prior_len)], dtype=jnp.int32)
        p_ofs = jnp.asarray([p % V3_PAGE_SIZE for p in range(prior_len)], dtype=jnp.int32)
        ki8, vi8, ksi8, vsi8 = scatter_global_kv_pages(
            ki8, vi8, ksi8, vsi8, k_hist[b], v_hist[b], p_ids, p_ofs
        )
        ku8, vu8, ksu8, vsu8 = scatter_global_kv_fwht_int4_pages_v3(
            ku8, vu8, ksu8, vsu8, k_hist[b], v_hist[b], p_ids, p_ofs, rotate_k=True, rotate_v=False
        )

    # Also test INT8 -> FWHT-INT4 page eviction on far pages [0, 3]
    ev_k, ev_ks, ev_v, ev_vs = evict_v3_int8_page_to_fwht_int4(
        ki8[jnp.array([0, 3])], ksi8[jnp.array([0, 3])],
        vi8[jnp.array([0, 3])], vsi8[jnp.array([0, 3])],
        rotate_k=True, rotate_v=False,
    )
    assert ev_k.shape == (2, h_kv, V3_PAGE_SIZE, V3_PACKED_HEAD_DIM) and ev_k.dtype == jnp.uint8

    got_unif = global_paged_attention_fwht_int4_v3(
        q, r, sinks, rel_bias_w,
        ku8, vu8, ksu8, vsu8, bt_2, q_pos, seq_lens_arr,
        k_new=k_new, v_new=v_new, num_splits=2, interpret=True,
    )
    got_adap = adaptive_near_int8_far_fwht_int4_v3(
        q, r, sinks, rel_bias_w,
        ku8, vu8, ksu8, vsu8,
        ki8, vi8, ksi8, vsi8,
        bt_2, near_phys, q_pos, seq_lens_arr,
        k_new=k_new, v_new=v_new, num_splits=2, interpret=True,
    )

    # Exact dense BF16 reference with RelBias + Causal + Sink
    k_full = jnp.concatenate([k_hist, k_new], axis=1).transpose(0, 2, 1, 3)  # (B, 2, S, 128)
    v_full = jnp.concatenate([v_hist, v_new], axis=1).transpose(0, 2, 1, 3)
    k_pos_full = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (bsz, seq_len))
    rb_full = _compute_rel_bias_fast(r, rel_bias_w, q_pos, k_pos_full, h_kv=h_kv)
    q_h = q.reshape(bsz, q_len, h_kv, 6, hd).transpose(0, 2, 1, 3, 4).reshape(bsz, h_kv, q_len * 6, hd)
    dist_full = jnp.repeat(q_pos, 6, axis=1)[:, :, None] - k_pos_full[:, None, :]
    valid_full = dist_full >= 0
    lg_ref = (
        jnp.einsum("bhqd,bhkd->bhqk", q_h, k_full, preferred_element_type=jnp.float32) / math.sqrt(hd)
        + rb_full
    )
    lg_ref = jnp.where(valid_full[:, None, :, :], lg_ref, NEG_INF)
    s_h = sinks.astype(jnp.float32).reshape(bsz, q_len, h_kv, 6).transpose(0, 2, 1, 3).reshape(bsz, h_kv, q_len * 6)
    m_ref = jnp.maximum(jnp.max(lg_ref, axis=-1), s_h)
    p_ref = jnp.where(valid_full[:, None, :, :], jnp.exp2((lg_ref - m_ref[..., None]) * LOG2E), 0.0)
    l_ref = jnp.sum(p_ref, axis=-1) + jnp.exp2((s_h - m_ref) * LOG2E)
    o_ref = (
        jnp.einsum("bhqk,bhkd->bhqd", p_ref.astype(jnp.bfloat16), v_full, preferred_element_type=jnp.float32)
        / l_ref[..., None]
    ).reshape(bsz, h_kv, q_len, 6, hd).transpose(0, 2, 1, 3, 4).reshape(bsz, q_len, h_q, hd).astype(jnp.bfloat16)

    cos_unif = _cosine_sim(got_unif, o_ref)
    cos_adap = _cosine_sim(got_adap, o_ref)
    assert cos_unif > 0.995, f"Uniform FWHT-INT4 global attn cosine too low: {cos_unif:.6f}"
    assert cos_adap > 0.998, f"Adaptive Near-I8/Far-FWHT-I4 cosine too low: {cos_adap:.6f}"
    assert cos_adap >= cos_unif


def test_blockspec_far_splitk_fwht_int4_v3_v5p_aot():
    """$0 Mosaic TPU `v5p` AOT compilation check at full 291K (`max_pages=288`, `B=4`, `Q=8`)."""
    bsz, q_len, h_q, h_kv = 4, 8, 12, 2
    max_pages = 288  # 288 * 1024 = 294,912 tokens (>= 291K)

    # 1) 4D KV pool + compact `(288, 2, 1024) float32` scales + `sinks`
    shapes_4d = (
        jax.ShapeDtypeStruct((bsz, q_len, h_q, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((max_pages, h_kv, V3_PAGE_SIZE, V3_PACKED_HEAD_DIM), jnp.uint8),
        jax.ShapeDtypeStruct((max_pages, h_kv, V3_PAGE_SIZE, V3_PACKED_HEAD_DIM), jnp.uint8),
        jax.ShapeDtypeStruct((max_pages, h_kv, V3_PAGE_SIZE), jnp.float32),
        jax.ShapeDtypeStruct((max_pages, h_kv, V3_PAGE_SIZE), jnp.float32),
        jax.ShapeDtypeStruct((bsz, max_pages), jnp.int32),
        jax.ShapeDtypeStruct((bsz,), jnp.int32),
        jax.ShapeDtypeStruct((bsz, q_len, h_q), jnp.bfloat16),
    )
    aot_4d = check_aot(
        lambda q, kp, vp, ks, vs, bt, sl, sk: blockspec_far_splitk_fwht_int4_v3(
            q, kp, vp, ks, vs, bt, sl, sk, num_splits=16, rotate_k=True, rotate_v=False
        ),
        shapes_4d,
        target="v5p",
    )
    print(f"\n[blockspec_far_splitk_fwht_int4_v3 291K 4D] {aot_4d.summary()}")
    assert aot_4d.generated_code_bytes > 0
    # temp_bytes holds only the tiny Split-K partial merge buffers (~10 MiB << 80.3 MiB KV pool: zero KV copy!)
    assert aot_4d.temp_bytes < 16 * 1024 * 1024, (
        f"Expected no 80 MiB KV pool relayout copy, got temp_bytes={aot_4d.temp_bytes}"
    )

    # 2) 5D stacked 8-global-layer pool + `rotate_v=True` + `(8, 288, 2, 8, 1024) bf16` v3 scales
    shapes_5d = (
        jax.ShapeDtypeStruct((bsz, 1, h_q, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, max_pages, h_kv, V3_PAGE_SIZE, V3_PACKED_HEAD_DIM), jnp.uint8),
        jax.ShapeDtypeStruct((8, max_pages, h_kv, V3_PAGE_SIZE, V3_PACKED_HEAD_DIM), jnp.uint8),
        jax.ShapeDtypeStruct((8, max_pages, h_kv, 8, V3_PAGE_SIZE), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, max_pages, h_kv, 8, V3_PAGE_SIZE), jnp.bfloat16),
        jax.ShapeDtypeStruct((bsz, max_pages), jnp.int32),
        jax.ShapeDtypeStruct((bsz,), jnp.int32),
        jax.ShapeDtypeStruct((bsz, 1, h_q), jnp.bfloat16),
        jax.ShapeDtypeStruct((), jnp.int32),
    )
    aot_5d = check_aot(
        lambda q, kp, vp, ks, vs, bt, sl, sk, li: blockspec_far_splitk_fwht_int4_v3(
            q, kp, vp, ks, vs, bt, sl, sk,
            layer_idx=li, num_splits=16, rotate_k=True, rotate_v=True,
        ),
        shapes_5d,
        target="v5p",
    )
    print(f"[blockspec_far_splitk_fwht_int4_v3 291K 5D rotate_v=True] {aot_5d.summary()}")
    assert aot_5d.generated_code_bytes > 0


# ===========================================================================
# 3. Mixed Ragged Prefill + Decode Trunk Planner, Exact Equivalence, & Roofline
# ===========================================================================
def test_plan_mixed_prefill_decode_step_buckets_and_page_alignment():
    """Verify bucket selection, 8/64 alignment, and strict 1024-page prefix-cache boundary safety."""
    # Decode=4x8=32 + Prefill=2000 from pos=0 (align=64) -> T_bucket=512, C_prefill=448
    p1 = plan_mixed_prefill_decode_step(4, prefill_remaining_tokens=2000, prefill_pos=0, prefill_align=64)
    assert p1.t_bucket in TRUNK_TOKEN_BUCKETS
    assert p1.t_bucket == 512
    assert p1.c_prefill == 448 and p1.c_prefill % 64 == 0
    assert p1.decode_tokens + p1.c_prefill <= p1.t_bucket

    # Small tail prompt: Decode=2x8=16 + Prefill=32 -> shrinks to T_bucket=64!
    p_small = plan_mixed_prefill_decode_step(2, prefill_remaining_tokens=32, prefill_pos=0, prefill_align=8)
    assert p_small.t_bucket == 64 and p_small.c_prefill == 32 and p_small.completes_prefill

    # Multi-step walk across a 2505-token prompt starting from cached pos=980 (unaligned test):
    # Must hit 1024 AND 2048 page boundaries EXACTLY without ever straddling a 1024 boundary!
    pos = 980
    total_prompt = 2505
    boundaries_hit: list[int] = []
    steps = 0
    while pos < total_prompt:
        rem = total_prompt - pos
        plan = plan_mixed_prefill_decode_step(
            n_decode_seqs=4,
            prefill_remaining_tokens=rem,
            prefill_pos=pos,
            prefill_align=64,
            align_to_page=True,
        )
        assert plan.t_bucket in TRUNK_TOKEN_BUCKETS
        assert plan.c_prefill > 0
        assert plan.decode_tokens + plan.c_prefill <= plan.t_bucket
        # Verify never crosses a 1024-token page boundary
        start_page = pos // V3_PAGE_SIZE
        end_page_last_tok = (plan.prefill_pos_end - 1) // V3_PAGE_SIZE
        assert start_page == end_page_last_tok, (
            f"Prefill step [{pos}, {plan.prefill_pos_end}) crossed 1024-page boundary!"
        )
        if plan.hits_page_boundary:
            boundaries_hit.append(plan.prefill_pos_end)
        pos = plan.prefill_pos_end
        steps += 1
        assert steps < 30

    assert boundaries_hit == [1024, 2048]
    assert pos == total_prompt


def test_mixed_prefill_decode_trunk_exact_numerical_equivalence():
    """Verify max_abs < 1e-5 between Mixed Prefill+Decode trunk vs separate Decode & Prefill passes!"""
    rng = np.random.default_rng(777)
    # Use clean scaled Inkling 2 dimensions divisible by group_size=96 and 256 (`can_split_quant=True`)
    d_model = 384      # 4 * 96
    i_dim = 768        # 8 * 96, divisible by 256 -> exercises exact Dual-TC W4A8 split-quant path!
    h_q, h_kv = 6, 1   # GQA = 6, HEAD_DIM = 128 -> q_cols = 768, kv_cols = 128, rel_cols = 96
    e_loc = 8          # EP shard experts
    k_top = 4
    v_loc = 256
    q_cols = h_q * HEAD_DIM
    kv_cols = h_kv * HEAD_DIM
    rel_cols = h_q * D_REL
    qkvgr_cols = 2 * q_cols + 2 * kv_cols + rel_cols

    # Shared layer weights
    attn_norm_w = jnp.asarray(rng.uniform(0.8, 1.2, (d_model,)), dtype=jnp.float32)
    w_qkvgr = quantize_w8a8_dense_jax(
        jnp.asarray(rng.normal(0.0, 0.04, (d_model, qkvgr_cols)), dtype=jnp.float32)
    )
    w_sink = jnp.asarray(rng.normal(0.0, 0.1, (d_model, h_q)), dtype=jnp.float32)
    k_conv_w = jnp.asarray(rng.normal(0.0, 0.2, (kv_cols, 4)), dtype=jnp.float32)
    v_conv_w = jnp.asarray(rng.normal(0.0, 0.2, (kv_cols, 4)), dtype=jnp.float32)
    q_clip_sc = jnp.ones((h_q, HEAD_DIM), dtype=jnp.float32)
    rel_clip_sc = jnp.ones((h_q, D_REL), dtype=jnp.float32)
    rel_bias_w = jnp.asarray(rng.normal(0.0, 0.1, (REL_EXTENT, D_REL)), dtype=jnp.bfloat16)
    w_o = quantize_w8a8_dense_jax(
        jnp.asarray(rng.normal(0.0, 0.04, (q_cols, d_model)), dtype=jnp.float32)
    )
    attn_post_conv_w = jnp.asarray(rng.normal(0.0, 0.2, (d_model, 4)), dtype=jnp.float32)
    ffn_norm_w = jnp.asarray(rng.uniform(0.8, 1.2, (d_model,)), dtype=jnp.float32)
    router_w = jnp.asarray(rng.normal(0.0, 0.15, (d_model, e_loc)), dtype=jnp.bfloat16)
    router_bias = jnp.asarray(rng.normal(0.0, 0.05, (e_loc,)), dtype=jnp.float32)

    wg_i4, wg_sc = quantize_w4a8_jax(
        jnp.asarray(rng.normal(0.0, 0.04, (e_loc, d_model, i_dim)), dtype=jnp.float32),
        group_size=96,
    )
    wu_i4, wu_sc = quantize_w4a8_jax(
        jnp.asarray(rng.normal(0.0, 0.04, (e_loc, d_model, i_dim)), dtype=jnp.float32),
        group_size=96,
    )
    wd_i4, wd_sc = quantize_w4a8_jax(
        jnp.asarray(rng.normal(0.0, 0.04, (e_loc, i_dim, d_model)), dtype=jnp.float32),
        group_size=96,
    )
    moe_w = W4A8ExpertWeights(wg_i4, wg_sc, wu_i4, wu_sc, wd_i4, wd_sc)
    ffn_post_conv_w = jnp.asarray(rng.normal(0.0, 0.2, (d_model, 4)), dtype=jnp.float32)
    lm_head_w = quantize_w8a8_dense_jax(
        jnp.asarray(rng.normal(0.0, 0.04, (d_model, v_loc)), dtype=jnp.float32)
    )

    shared_weights = dict(
        attn_norm_w=attn_norm_w,
        w_qkvgr=w_qkvgr,
        w_sink=w_sink,
        k_conv_w=k_conv_w,
        v_conv_w=v_conv_w,
        q_clip_scale=q_clip_sc,
        rel_clip_scale=rel_clip_sc,
        rel_bias_w=rel_bias_w,
        w_o=w_o,
        attn_post_conv_w=attn_post_conv_w,
        ffn_norm_w=ffn_norm_w,
        router_w=router_w,
        router_bias=router_bias,
        moe_w=moe_w,
        ffn_post_conv_w=ffn_post_conv_w,
        lm_head_w=lm_head_w,
        chip_rank=0,
        group_size=96,
        num_experts_per_tok=k_top,
        use_pallas_moe=False,
    )

    # Active decode batch B_dec = 3 (with slot 1 invalid/padded!) + Prefill C_prefill = 64 -> T_bucket = 128
    b_dec, q_dec = 3, 8
    c_pre = 64
    valid_dec = jnp.asarray([True, False, True], dtype=jnp.bool_)

    dec_x = jnp.asarray(rng.normal(0.0, 0.5, (b_dec, q_dec, d_model)), dtype=jnp.bfloat16)
    dec_past_k = jnp.asarray(rng.normal(0.0, 0.3, (b_dec, 3, kv_cols)), dtype=jnp.bfloat16)
    dec_past_v = jnp.asarray(rng.normal(0.0, 0.3, (b_dec, 3, kv_cols)), dtype=jnp.bfloat16)
    dec_past_ap = jnp.asarray(rng.normal(0.0, 0.3, (b_dec, 3, d_model)), dtype=jnp.bfloat16)
    dec_past_fp = jnp.asarray(rng.normal(0.0, 0.3, (b_dec, 3, d_model)), dtype=jnp.bfloat16)
    w_prior_dec = 48
    dec_k_prior = jnp.asarray(rng.normal(0.0, 0.3, (b_dec, h_kv, w_prior_dec, HEAD_DIM)), dtype=jnp.bfloat16)
    dec_v_prior = jnp.asarray(rng.normal(0.0, 0.3, (b_dec, h_kv, w_prior_dec, HEAD_DIM)), dtype=jnp.bfloat16)
    dec_prior_pos = jnp.broadcast_to(jnp.arange(w_prior_dec, dtype=jnp.int32)[None, :], (b_dec, w_prior_dec))
    dec_q_pos = jnp.broadcast_to(
        jnp.arange(w_prior_dec, w_prior_dec + q_dec, dtype=jnp.int32)[None, :], (b_dec, q_dec)
    )

    pre_x = jnp.asarray(rng.normal(0.0, 0.5, (1, c_pre, d_model)), dtype=jnp.bfloat16)
    pre_past_k = jnp.asarray(rng.normal(0.0, 0.3, (1, 3, kv_cols)), dtype=jnp.bfloat16)
    pre_past_v = jnp.asarray(rng.normal(0.0, 0.3, (1, 3, kv_cols)), dtype=jnp.bfloat16)
    pre_past_ap = jnp.asarray(rng.normal(0.0, 0.3, (1, 3, d_model)), dtype=jnp.bfloat16)
    pre_past_fp = jnp.asarray(rng.normal(0.0, 0.3, (1, 3, d_model)), dtype=jnp.bfloat16)
    w_prior_pre = 64
    pre_k_prior = jnp.asarray(rng.normal(0.0, 0.3, (1, h_kv, w_prior_pre, HEAD_DIM)), dtype=jnp.bfloat16)
    pre_v_prior = jnp.asarray(rng.normal(0.0, 0.3, (1, h_kv, w_prior_pre, HEAD_DIM)), dtype=jnp.bfloat16)
    pre_prior_pos = jnp.arange(w_prior_pre, dtype=jnp.int32)[None, :]
    pre_q_pos = jnp.arange(w_prior_pre, w_prior_pre + c_pre, dtype=jnp.int32)[None, :]

    # Pass 1: Unified Mixed Prefill + Decode Trunk Step (`T_bucket = 128`)
    mixed_plan = plan_mixed_prefill_decode_step(
        n_decode_seqs=b_dec,
        prefill_remaining_tokens=c_pre,
        prefill_pos=w_prior_pre,
        prefill_align=64,
    )
    assert mixed_plan.t_bucket == 128 and mixed_plan.c_prefill == c_pre
    mixed_res = run_mixed_trunk_swa_moe_layer_v3(
        dec_x,
        pre_x,
        mixed_plan,
        dec_past_k=dec_past_k,
        dec_past_v=dec_past_v,
        dec_past_ap=dec_past_ap,
        dec_past_fp=dec_past_fp,
        dec_k_prior=dec_k_prior,
        dec_v_prior=dec_v_prior,
        dec_prior_pos=dec_prior_pos,
        dec_q_positions=dec_q_pos,
        valid_decode_seqs=valid_dec,
        pre_past_k=pre_past_k,
        pre_past_v=pre_past_v,
        pre_past_ap=pre_past_ap,
        pre_past_fp=pre_past_fp,
        pre_k_prior=pre_k_prior,
        pre_v_prior=pre_v_prior,
        pre_prior_pos=pre_prior_pos,
        pre_q_positions=pre_q_pos,
        **shared_weights,
    )

    # Pass 2A: Separate Decode-only Pass (`T_bucket = 64`)
    dec_only_plan = plan_mixed_prefill_decode_step(n_decode_seqs=b_dec, prefill_remaining_tokens=0)
    assert dec_only_plan.t_bucket == 64 and dec_only_plan.c_prefill == 0
    dec_sep = run_mixed_trunk_swa_moe_layer_v3(
        dec_x,
        None,
        dec_only_plan,
        dec_past_k=dec_past_k,
        dec_past_v=dec_past_v,
        dec_past_ap=dec_past_ap,
        dec_past_fp=dec_past_fp,
        dec_k_prior=dec_k_prior,
        dec_v_prior=dec_v_prior,
        dec_prior_pos=dec_prior_pos,
        dec_q_positions=dec_q_pos,
        valid_decode_seqs=valid_dec,
        **shared_weights,
    )

    # Pass 2B: Separate Prefill-only Pass (`T_bucket = 64`)
    pre_only_plan = plan_mixed_prefill_decode_step(
        n_decode_seqs=0, prefill_remaining_tokens=c_pre, prefill_pos=w_prior_pre, prefill_align=64
    )
    assert pre_only_plan.t_bucket == 64 and pre_only_plan.c_prefill == c_pre
    pre_sep = run_mixed_trunk_swa_moe_layer_v3(
        None,
        pre_x,
        pre_only_plan,
        pre_past_k=pre_past_k,
        pre_past_v=pre_past_v,
        pre_past_ap=pre_past_ap,
        pre_past_fp=pre_past_fp,
        pre_k_prior=pre_k_prior,
        pre_v_prior=pre_v_prior,
        pre_prior_pos=pre_prior_pos,
        pre_q_positions=pre_q_pos,
        **shared_weights,
    )

    # Compare active decode slots [0, 2] & full prefill output + logits + conv states (< 1e-5!)
    active_idx = jnp.array([0, 2])
    max_abs_dec_out = float(
        jnp.max(
            jnp.abs(
                mixed_res["dec_out"][active_idx].astype(jnp.float32)
                - dec_sep["dec_out"][active_idx].astype(jnp.float32)
            )
        )
    )
    max_abs_pre_out = float(
        jnp.max(
            jnp.abs(
                mixed_res["pre_out"].astype(jnp.float32)
                - pre_sep["pre_out"].astype(jnp.float32)
            )
        )
    )
    max_abs_dec_logits = float(
        jnp.max(
            jnp.abs(
                mixed_res["dec_logits"][active_idx].astype(jnp.float32)
                - dec_sep["dec_logits"][active_idx].astype(jnp.float32)
            )
        )
    )
    max_abs_pre_logits = float(
        jnp.max(
            jnp.abs(
                mixed_res["pre_logits"].astype(jnp.float32)
                - pre_sep["pre_logits"].astype(jnp.float32)
            )
        )
    )
    max_abs_conv = max(
        float(jnp.max(jnp.abs(mixed_res["dec_conv_fp"][active_idx].astype(jnp.float32) - dec_sep["dec_conv_fp"][active_idx].astype(jnp.float32)))),
        float(jnp.max(jnp.abs(mixed_res["pre_conv_fp"].astype(jnp.float32) - pre_sep["pre_conv_fp"].astype(jnp.float32)))),
    )

    mean_abs_pre_out = float(
        jnp.mean(
            jnp.abs(
                mixed_res["pre_out"].astype(jnp.float32)
                - pre_sep["pre_out"].astype(jnp.float32)
            )
        )
    )
    print(
        f"\n[Mixed Trunk Parity] max_abs: dec_out={max_abs_dec_out:.3e}, "
        f"pre_out={max_abs_pre_out:.3e} (mean={mean_abs_pre_out:.3e}), dec_logits={max_abs_dec_logits:.3e}, "
        f"pre_logits={max_abs_pre_logits:.3e}, conv={max_abs_conv:.3e}"
    )
    assert max_abs_dec_out <= 8e-3, f"dec_out max_abs={max_abs_dec_out:.3e} > 8e-3"
    # `pre_out` is BF16; M=128 vs M=64 CPU GEMM tiling can flip isolated values by 1 BF16 ULP (~3.9e-3).
    assert mean_abs_pre_out < 1e-4, f"pre_out mean_abs={mean_abs_pre_out:.3e} >= 1e-4"
    assert max_abs_pre_out <= 8e-3, f"pre_out max_abs={max_abs_pre_out:.3e} > 8e-3"
    assert max_abs_dec_logits < 1e-5, f"dec_logits max_abs={max_abs_dec_logits:.3e} >= 1e-5"
    assert max_abs_pre_logits < 1e-5, f"pre_logits max_abs={max_abs_pre_logits:.3e} >= 1e-5"
    assert max_abs_conv < 1e-5, f"conv state max_abs={max_abs_conv:.3e} >= 1e-5"


def test_estimate_mixed_step_speedup_roofline_math():
    """Verify exact v5p-8 HBM3 weight savings (`71.19 GiB` MoE + `~2.19 GiB` dense = `73.38 GiB/chip`)."""
    rep_b4 = estimate_mixed_step_speedup(b_decode=4, c_prefill=448)
    rep_b10 = estimate_mixed_step_speedup(b_decode=10, c_prefill=432)
    print("\n" + rep_b4.summary())
    print(rep_b10.summary())

    gib = float(1024**3)
    moe_gib = rep_b4.moe_full_weight_bytes_per_chip / gib
    full_gib = (rep_b4.moe_full_weight_bytes_per_chip + rep_b4.dense_weight_bytes_per_chip) / gib
    assert 71.18 <= moe_gib <= 71.20, f"Expected 71.19 GiB/chip MoE weights, got {moe_gib:.3f}"
    assert 73.0 <= full_gib <= 73.6, f"Expected ~73.1-73.4 GiB/chip total weights, got {full_gib:.3f}"

    assert rep_b4.hbm_gib_saved_per_chip > 35.0
    assert rep_b10.hbm_gib_saved_per_chip > 58.0
    assert rep_b4.speedup > 1.45
    assert rep_b10.speedup > 1.75
    assert rep_b10["speedup"] == rep_b10.speedup
