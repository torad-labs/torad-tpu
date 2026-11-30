"""$0 verification tests for FWHT-Rotated INT4 KV & Adaptive Near/Far Attention on TPU v5p."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.kv_fwht_int4_attention import (
    adaptive_near_int8_far_fwht_int4_decode_pallas,
    adaptive_near_int8_far_k8v4_decode_pallas,
    far_paged_decode_fwht_int4_pallas,
    far_paged_decode_k8v4_pallas,
    global_paged_decode_fwht_int4_pallas,
    rel_paged_near_decode_fwht_int4_pallas,
)
from models.inkling2_small.kernels.splitk_far_attention import (
    splitk_merge_gate_sink_pallas,
)
from models.inkling2_small.ref.kv_fwht_int4_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT4_KV_BYTES_PER_HEAD_TOKEN,
    INT4_KV_COMPRESSION_RATIO,
    INT4_PACKED_ROWS,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
    K8V4_KV_BYTES_PER_HEAD_TOKEN,
    K8V4_KV_COMPRESSION_RATIO,
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    adaptive_near_int8_far_fwht_int4_decode_ref,
    adaptive_near_int8_far_k8v4_decode_ref,
    computation,
    evict_int8_page_to_fwht_int4,
    evict_v_int8_page_to_fwht_int4,
    far_paged_decode_fwht_int4_splitk_ref,
    far_paged_decode_k8v4_splitk_ref,
    fwht_rotate,
    get_inputs,
    global_paged_decode_fwht_int4_ref,
    hadamard_matrix,
    pack_tensor_int4,
    prepare_rel_proj_rev_padded,
    quantize_pack_kv_int4,
    rel_paged_decode_fwht_int4_ref,
    scatter_page_kv_int4,
    unpack_int4_nibbles_ref,
    unpack_kv_int4_ref,
)
from models.inkling2_small.ref.kv_int8_attention import quantize_kv_int8
from models.inkling2_small.ref.rel_paged_attention import rel_paged_decode_attention_ref
from models.inkling2_small.spec import (
    D_REL,
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    LOCAL_LAYER_IDS,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
    plan_v5p4_memory,
)

EDGE_SEQ_LENS = [1, 73, 128, 1024, 1025, 1153, 1600, 2300]


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


def _snr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    r = ref.astype(np.float64)
    e = r - approx.astype(np.float64)
    return float(10.0 * np.log10(np.sum(r * r) / max(np.sum(e * e), 1e-30)))


def _attn_prep_fwht_butterfly_np(x: np.ndarray) -> np.ndarray:
    """Exact numpy simulation of `attn_prep_fwht<N>` from `attn-prep.cu` lines 13-47."""
    y = x.astype(np.float64).copy()
    n = y.shape[-1]
    y *= 1.0 / np.sqrt(float(n))
    h = 1
    while h < n:
        for i in range(0, n, 2 * h):
            lo = y[..., i : i + h].copy()
            hi = y[..., i + h : i + 2 * h].copy()
            y[..., i : i + h] = lo + hi
            y[..., i + h : i + 2 * h] = lo - hi
        h *= 2
    return y


def _poison_unused_scales(
    scales: jax.Array,
    block_tables_np: np.ndarray,
    seq_lens_list: list[int],
    *,
    far_only: bool = False,
) -> jax.Array:
    """Inject NaNs into every scale slot outside valid token positions."""
    sc_np = np.asarray(scales, dtype=np.float32).copy()
    max_pages = block_tables_np.shape[1]
    for b, sl in enumerate(seq_lens_list):
        limit = (sl - 1 - REL_EXTENT) if far_only else (sl - 1)
        for p_idx in range(max_pages):
            phys = int(block_tables_np[b, p_idx])
            start_tok = p_idx * PAGE_SIZE
            for off in range(PAGE_SIZE):
                if start_tok + off > limit:
                    sc_np[phys, :, off] = np.nan
    return jnp.asarray(sc_np, dtype=jnp.float32)


def _make_decode_case_all_formats(
    seq_lens_list: list[int],
    max_pages: int = 20,
    seed: int = 42,
    *,
    rotate_k: bool = True,
    rotate_v: bool = True,
    poison_unused: bool = False,
):
    rng = np.random.default_rng(seed)
    b_sz = len(seq_lens_list)
    num_pages = b_sz * max_pages
    q = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    r = jnp.asarray(rng.normal(0, 0.3, size=(b_sz, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16)
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    k_i8, k_sc_i8, v_i8, v_sc_i8 = quantize_kv_int8(k_bf16, v_bf16)
    k_i4, k_sc_i4, v_i4, v_sc_i4 = quantize_pack_kv_int4(
        k_bf16, v_bf16, rotate_k=rotate_k, rotate_v=rotate_v
    )

    block_tables_np = rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages)
    if poison_unused:
        k_sc_i8 = _poison_unused_scales(k_sc_i8, block_tables_np, seq_lens_list)
        v_sc_i8 = _poison_unused_scales(v_sc_i8, block_tables_np, seq_lens_list)
        k_sc_i4 = _poison_unused_scales(k_sc_i4, block_tables_np, seq_lens_list)
        v_sc_i4 = _poison_unused_scales(v_sc_i4, block_tables_np, seq_lens_list)

    block_tables = jnp.asarray(block_tables_np, jnp.int32)
    seq_lens = jnp.asarray(seq_lens_list, jnp.int32)
    gate = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)
    return {
        "q": q,
        "r": r,
        "rel_proj": rel_proj,
        "k_bf16": k_bf16,
        "v_bf16": v_bf16,
        "k_i8": k_i8,
        "k_sc_i8": k_sc_i8,
        "v_i8": v_i8,
        "v_sc_i8": v_sc_i8,
        "k_i4": k_i4,
        "k_sc_i4": k_sc_i4,
        "v_i4": v_i4,
        "v_sc_i4": v_sc_i4,
        "block_tables": block_tables,
        "block_tables_np": block_tables_np,
        "seq_lens": seq_lens,
        "gate": gate,
        "sinks": sinks,
    }


# ===========================================================================
# 1. Hadamard Orthogonality, Packing/Scatter/Eviction, & FWHT Outlier Ablation
# ===========================================================================
def test_hadamard_orthogonality_and_attn_prep_butterfly_parity():
    """Verify H_128 symmetry, orthogonality (H @ H^T == I), and exact attn-prep.cu match."""
    h = np.asarray(hadamard_matrix(HEAD_DIM, dtype=jnp.float32), dtype=np.float64)
    assert h.shape == (HEAD_DIM, HEAD_DIM)
    # Exact symmetry: H == H^T
    assert np.array_equal(h, h.T), "H_128 must be exactly symmetric"
    # Exact magnitude: every entry is +- 1/sqrt(128)
    expected_mag = 1.0 / np.sqrt(float(HEAD_DIM))
    assert np.allclose(np.abs(h), expected_mag, rtol=1e-6, atol=1e-7)
    # Exact orthogonality: H @ H^T == I
    hht = h @ h.T
    orth_err = float(np.max(np.abs(hht - np.eye(HEAD_DIM))))
    assert orth_err < 1e-6, f"H @ H^T diverged from I: max_abs={orth_err:.3e}"

    # Match exact iterative butterfly of attn_prep_fwht<128> in attn-prep.cu
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.5, size=(16, HEAD_DIM)).astype(np.float32)
    y_mat = np.asarray(fwht_rotate(jnp.asarray(x), dtype=jnp.float32), dtype=np.float64)
    y_but = _attn_prep_fwht_butterfly_np(x)
    but_err = float(np.max(np.abs(y_mat - y_but)))
    assert but_err < 1e-5, f"H_128 matmul diverged from attn_prep_fwht butterfly: {but_err:.3e}"

    # Verify exact inner-product and attention-output invariance
    q = jnp.asarray(rng.normal(0.0, 1.0, size=(8, HEAD_DIM)), jnp.float32)
    k = jnp.asarray(rng.normal(0.0, 1.0, size=(64, HEAD_DIM)), jnp.float32)
    v = jnp.asarray(rng.normal(0.0, 1.0, size=(64, HEAD_DIM)), jnp.float32)
    q_rot = fwht_rotate(q)
    k_rot = fwht_rotate(k)
    v_rot = fwht_rotate(v)

    qk_err = float(jnp.max(jnp.abs(q @ k.T - q_rot @ k_rot.T)))
    probs = jax.nn.softmax(q @ k.T / np.sqrt(HEAD_DIM), axis=-1)
    pv_err = float(jnp.max(jnp.abs(probs @ v - fwht_rotate(probs @ v_rot))))
    assert qk_err < 1e-4 and pv_err < 1e-5
    print(
        f"\n[H_128 orthogonality] ||H@H^T - I||_inf={orth_err:.2e} | "
        f"attn_prep_fwht butterfly err={but_err:.2e} | "
        f"Q@K^T inv={qk_err:.2e} | P@V inv={pv_err:.2e}"
    )


def test_pack_unpack_scatter_and_evict_int4():
    """Verify 4-bit packing layout, bit-exact single-token RMW scatter, and INT8->INT4 eviction."""
    rng = np.random.default_rng(19)
    num_pages = 8
    k_raw = rng.normal(0.0, 0.9, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)).astype(
        np.float32
    )
    v_raw = rng.normal(0.0, 0.7, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)).astype(
        np.float32
    )
    # Zero and tiny subnormal edge tokens
    k_raw[0, 0, 0, :] = 0.0
    v_raw[0, 1, 64, :] = 0.0
    k_raw[1, 0, 127, :] = 1e-44

    k_bf16 = jnp.asarray(k_raw, jnp.bfloat16)
    v_bf16 = jnp.asarray(v_raw, jnp.bfloat16)
    k_i4, k_sc, v_i4, v_sc = quantize_pack_kv_int4(k_bf16, v_bf16, rotate_k=True, rotate_v=True)

    assert k_i4.shape == (num_pages, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM)
    assert v_i4.shape == (num_pages, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM)
    assert k_i4.dtype == jnp.uint32 and v_i4.dtype == jnp.uint32
    assert k_sc.shape == (num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE)
    assert not bool(jnp.any(jnp.isnan(k_sc))) and not bool(jnp.any(jnp.isnan(v_sc)))

    # Signed nibbles stay strictly in [-7, 7]; zero tokens decode to exact 0 with scale 1.0
    k_nib = unpack_int4_nibbles_ref(k_i4)
    v_nib = unpack_int4_nibbles_ref(v_i4)
    assert int(jnp.min(k_nib)) >= -7 and int(jnp.max(k_nib)) <= 7
    assert int(jnp.min(v_nib)) >= -7 and int(jnp.max(v_nib)) <= 7
    assert float(k_sc[0, 0, 0]) == 1.0 and int(jnp.max(jnp.abs(k_nib[0, 0, 0]))) == 0
    assert float(v_sc[0, 1, 64]) == 1.0 and int(jnp.max(jnp.abs(v_nib[0, 1, 64]))) == 0

    # Verify bit-exact single-token scatter across bands/nibbles/sublanes
    positions_list = [0, 7, 8, 63, 64, 71, 120, 127]
    b_sz = len(positions_list)
    bt = jnp.arange(b_sz, dtype=jnp.int32)[:, None]  # (8, 1) -> distinct physical page per seq
    positions = jnp.asarray(positions_list, dtype=jnp.int32)
    k_tok = jnp.asarray(rng.normal(0.0, 1.1, size=(b_sz, KV_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    v_tok = jnp.asarray(rng.normal(0.0, 1.1, size=(b_sz, KV_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)

    # Path A: scatter single token directly into packed INT4 cache
    kc_a, ks_a, vc_a, vs_a = scatter_page_kv_int4(
        k_i4, k_sc, v_i4, v_sc, k_tok, v_tok, bt, positions, rotate_k=True, rotate_v=True
    )
    # Path B: update full BF16 pages at the same positions and repack from scratch
    k_bf16_upd = k_bf16
    v_bf16_upd = v_bf16
    for b, pos in enumerate(positions_list):
        k_bf16_upd = k_bf16_upd.at[b, :, pos, :].set(k_tok[b])
        v_bf16_upd = v_bf16_upd.at[b, :, pos, :].set(v_tok[b])
    kc_b, ks_b, vc_b, vs_b = quantize_pack_kv_int4(
        k_bf16_upd, v_bf16_upd, rotate_k=True, rotate_v=True
    )
    assert np.array_equal(np.asarray(kc_a), np.asarray(kc_b)), "Single-token K scatter bit mismatch"
    assert np.array_equal(np.asarray(ks_a), np.asarray(ks_b)), "Single-token K scale mismatch"
    assert np.array_equal(np.asarray(vc_a), np.asarray(vc_b)), "Single-token V scatter bit mismatch"
    assert np.array_equal(np.asarray(vs_a), np.asarray(vs_b)), "Single-token V scale mismatch"

    # Verify full-page BF16 scatter + pre-packed evicted page scatter
    k_i8, k_sc_i8, v_i8, v_sc_i8 = quantize_kv_int8(k_bf16, v_bf16)
    ev_ki4, ev_ksc, ev_vi4, ev_vsc = evict_int8_page_to_fwht_int4(
        k_i8[:2], k_sc_i8[:2], v_i8[:2], v_sc_i8[:2], rotate_k=True, rotate_v=True
    )
    dst_pages = jnp.asarray([5, 3], dtype=jnp.int32)
    kc_ev, ks_ev, vc_ev, vs_ev = scatter_page_kv_int4(
        jnp.zeros_like(k_i4),
        jnp.ones_like(k_sc),
        jnp.zeros_like(v_i4),
        jnp.ones_like(v_sc),
        ev_ki4,
        ev_vi4,
        k_new_scales=ev_ksc,
        v_new_scales=ev_vsc,
        phys_pages=dst_pages,
    )
    assert np.array_equal(np.asarray(kc_ev[5]), np.asarray(ev_ki4[0]))
    assert np.array_equal(np.asarray(vc_ev[3]), np.asarray(ev_vi4[1]))
    assert np.array_equal(np.asarray(ks_ev[5]), np.asarray(ev_ksc[0]))

    # Evicted INT8->FWHT-INT4 quality matches direct BF16->FWHT-INT4 closely (<0.15 dB delta)
    k_deq_direct, v_deq_direct = unpack_kv_int4_ref(
        k_i4[:2], k_sc[:2], v_i4[:2], v_sc[:2], rotate_k=True, rotate_v=True
    )
    k_deq_evict, v_deq_evict = unpack_kv_int4_ref(
        ev_ki4, ev_ksc, ev_vi4, ev_vsc, rotate_k=True, rotate_v=True
    )
    k_evict_cos = _cosine_similarity(np.asarray(k_deq_direct), np.asarray(k_deq_evict))
    v_evict_cos = _cosine_similarity(np.asarray(v_deq_direct), np.asarray(v_deq_evict))
    k_snr_delta = abs(
        _snr_db(np.asarray(k_bf16[:2], dtype=np.float32), np.asarray(k_deq_direct))
        - _snr_db(np.asarray(k_bf16[:2], dtype=np.float32), np.asarray(k_deq_evict))
    )
    assert k_evict_cos > 0.995 and v_evict_cos > 0.995
    assert k_snr_delta < 0.15, f"INT8->FWHT-INT4 eviction SNR delta too large: {k_snr_delta:.3f} dB"
    print(
        f"\n[pack/unpack/scatter/evict INT4] bit-exact RMW scatter + eviction PASS "
        f"(evict_cos K={k_evict_cos:.5f}, V={v_evict_cos:.5f}, SNR delta={k_snr_delta:.3f} dB)"
    )


def test_fwht_vs_naive_int4_outlier_ablation_and_needle_retrieval():
    """Prove FWHT dramatically improves 10x channel-outlier INT4 KV cosine & needle top-1."""
    rng = np.random.default_rng(2026)

    # -----------------------------------------------------------------------
    # Part A: 10x channel-outlier K/V reconstruction + global attention cosine
    # -----------------------------------------------------------------------
    seq_lens_list = [1500, 1792, 2048, 2300]
    b_sz = len(seq_lens_list)
    max_pages = 18
    num_pages = b_sz * max_pages

    # Construct 10x channel-outlier K & V (4 outlier channels scaled 10x, 124 normal channels)
    k_raw = rng.normal(0.0, 0.5, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM))
    v_raw = rng.normal(0.0, 0.5, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM))
    k_raw[..., :4] *= 10.0
    v_raw[..., :4] *= 10.0
    # Apply Inkling 2 L2-clip on K (22.6274) and RMSNorm on V
    k_norms = np.linalg.norm(k_raw, axis=-1, keepdims=True)
    k_raw = k_raw * np.minimum(1.0, 22.627417 / np.maximum(k_norms, 1e-6))
    v_raw = v_raw / np.sqrt(np.mean(v_raw**2, axis=-1, keepdims=True) + 1e-6)

    k_bf16 = jnp.asarray(k_raw, jnp.bfloat16)
    v_bf16 = jnp.asarray(v_raw, jnp.bfloat16)

    # Queries carry semantic energy across all 128 channels (not just the 4 outlier channels)
    q = jnp.asarray(rng.normal(0.0, 0.6, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    r = jnp.asarray(rng.normal(0.0, 0.3, size=(b_sz, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16)
    rel_proj = jnp.asarray(rng.normal(0.0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages), jnp.int32
    )
    seq_lens = jnp.asarray(seq_lens_list, jnp.int32)
    gate = jnp.asarray(rng.normal(0.0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0.0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)

    # Quantize: Naive INT4 vs FWHT INT4 vs INT8/K8V4
    k_naive, ks_naive, v_naive, vs_naive = quantize_pack_kv_int4(
        k_bf16, v_bf16, rotate_k=False, rotate_v=False
    )
    k_fwht, ks_fwht, v_fwht, vs_fwht = quantize_pack_kv_int4(
        k_bf16, v_bf16, rotate_k=True, rotate_v=True
    )
    k_i8, ks_i8, v_i8, vs_i8 = quantize_kv_int8(k_bf16, v_bf16)

    k_deq_naive, v_deq_naive = unpack_kv_int4_ref(
        k_naive, ks_naive, v_naive, vs_naive, rotate_k=False, rotate_v=False
    )
    k_deq_fwht, v_deq_fwht = unpack_kv_int4_ref(
        k_fwht, ks_fwht, v_fwht, vs_fwht, rotate_k=True, rotate_v=True
    )

    k_ref_np = np.asarray(k_bf16, dtype=np.float32)
    v_ref_np = np.asarray(v_bf16, dtype=np.float32)
    k_cos_naive = _cosine_similarity(k_ref_np, np.asarray(k_deq_naive))
    k_cos_fwht = _cosine_similarity(k_ref_np, np.asarray(k_deq_fwht))
    v_cos_naive = _cosine_similarity(v_ref_np, np.asarray(v_deq_naive))
    v_cos_fwht = _cosine_similarity(v_ref_np, np.asarray(v_deq_fwht))
    k_snr_naive = _snr_db(k_ref_np, np.asarray(k_deq_naive))
    k_snr_fwht = _snr_db(k_ref_np, np.asarray(k_deq_fwht))
    v_snr_naive = _snr_db(v_ref_np, np.asarray(v_deq_naive))
    v_snr_fwht = _snr_db(v_ref_np, np.asarray(v_deq_fwht))

    # Measure non-outlier semantic channels (dims 4..127) where naive INT4 gets crushed!
    k_sem_cos_naive = _cosine_similarity(k_ref_np[..., 4:], np.asarray(k_deq_naive)[..., 4:])
    k_sem_cos_fwht = _cosine_similarity(k_ref_np[..., 4:], np.asarray(k_deq_fwht)[..., 4:])
    v_sem_cos_naive = _cosine_similarity(v_ref_np[..., 4:], np.asarray(v_deq_naive)[..., 4:])
    v_sem_cos_fwht = _cosine_similarity(v_ref_np[..., 4:], np.asarray(v_deq_fwht)[..., 4:])

    # Full global attention output comparison vs BF16
    ref_bf16 = np.asarray(
        rel_paged_decode_attention_ref(
            q, r, rel_proj, k_bf16, v_bf16, block_tables, seq_lens, gate, sinks,
            is_local=False, apply_sink=True,
        ),
        dtype=np.float32,
    )
    out_naive = np.asarray(
        global_paged_decode_fwht_int4_ref(
            q, r, rel_proj, k_naive, ks_naive, v_naive, vs_naive, block_tables, seq_lens,
            gate, sinks, rotate_k=False, rotate_v=False,
        ),
        dtype=np.float32,
    )
    out_fwht = np.asarray(
        global_paged_decode_fwht_int4_ref(
            q, r, rel_proj, k_fwht, ks_fwht, v_fwht, vs_fwht, block_tables, seq_lens,
            gate, sinks, rotate_k=True, rotate_v=True,
        ),
        dtype=np.float32,
    )
    out_adaptive = np.asarray(
        adaptive_near_int8_far_fwht_int4_decode_ref(
            q, r, rel_proj, k_i8, ks_i8, v_i8, vs_i8, k_fwht, ks_fwht, v_fwht, vs_fwht,
            block_tables, seq_lens, gate, sinks, num_splits=2, rotate_k=True, rotate_v=True,
        ),
        dtype=np.float32,
    )
    out_k8v4 = np.asarray(
        adaptive_near_int8_far_k8v4_decode_ref(
            q, r, rel_proj, k_i8, ks_i8, v_i8, vs_i8, k_i8, ks_i8, v_fwht, vs_fwht,
            block_tables, seq_lens, gate, sinks, num_splits=2, rotate_k=False, rotate_v=True,
        ),
        dtype=np.float32,
    )

    attn_cos_naive = _cosine_similarity(ref_bf16, out_naive)
    attn_cos_fwht = _cosine_similarity(ref_bf16, out_fwht)
    attn_cos_adaptive = _cosine_similarity(ref_bf16, out_adaptive)
    attn_cos_k8v4 = _cosine_similarity(ref_bf16, out_k8v4)

    # Assert dramatic FWHT improvements over unrotated naive INT4
    assert k_snr_fwht > k_snr_naive + 4.0, f"Expected FWHT K SNR >> naive ({k_snr_fwht:.2f} vs {k_snr_naive:.2f})"
    assert v_snr_fwht > v_snr_naive + 4.0, f"Expected FWHT V SNR >> naive ({v_snr_fwht:.2f} vs {v_snr_naive:.2f})"
    assert k_cos_fwht > k_cos_naive + 0.02
    assert k_sem_cos_fwht > 0.97 and k_sem_cos_fwht > k_sem_cos_naive + 0.10, (
        f"Expected FWHT semantic-channel K cos >> naive ({k_sem_cos_fwht:.4f} vs {k_sem_cos_naive:.4f})"
    )
    assert (1.0 - k_sem_cos_naive) / max(1.0 - k_sem_cos_fwht, 1e-9) > 5.0
    assert attn_cos_fwht > 0.99 and attn_cos_fwht > attn_cos_naive + 0.04
    assert (1.0 - attn_cos_naive) / max(1.0 - attn_cos_fwht, 1e-9) > 5.0
    assert attn_cos_adaptive > attn_cos_fwht
    assert attn_cos_k8v4 > 0.995

    # -----------------------------------------------------------------------
    # Part B: Far-context Needle-in-a-Haystack Top-1 Attention Accuracy
    # -----------------------------------------------------------------------
    # 16 pages = 2048 tokens; needles placed in far context [0, 1024).
    # Realistic Inkling 2 L2-clipped key distribution with 4 persistent channel
    # outliers (~9.0 magnitude, well within QK_L2_CLIP_THRESHOLD=22.6274) that
    # widen the naive INT4 quantization deadzone and crush semantic channels unless
    # spread uniformly across all 128 dims via Sylvester H_128.
    n_trials = 64
    haystack_pages = 16
    haystack_len = haystack_pages * PAGE_SIZE
    normal_std = 0.25
    k_hay = rng.normal(0.0, normal_std, size=(haystack_pages, 1, PAGE_SIZE, HEAD_DIM)).astype(
        np.float32
    )
    outlier_bias = np.array([9.0, -8.5, 8.0, -9.0], dtype=np.float32)
    k_hay[..., :4] += outlier_bias
    k_hay_norms = np.linalg.norm(k_hay, axis=-1, keepdims=True)
    k_hay = k_hay * np.minimum(1.0, 22.627417 / np.maximum(k_hay_norms, 1e-6))

    needle_positions = rng.integers(0, haystack_len - REL_EXTENT, size=(n_trials,))
    queries_np = np.zeros((n_trials, HEAD_DIM), dtype=np.float32)
    k_hay_flat = k_hay.reshape(haystack_len, HEAD_DIM)

    for t in range(n_trials):
        pos = int(needle_positions[t])
        sig = rng.normal(0.0, 1.0, size=(HEAD_DIM - 4,)).astype(np.float32)
        sig /= np.linalg.norm(sig)
        k_hay_flat[pos, 4:] += 1.8 * sig
        queries_np[t, 4:] = sig
        queries_np[t, :4] = rng.normal(0.0, normal_std, size=(4,)).astype(np.float32)

    k_hay_paged = jnp.asarray(k_hay_flat.reshape(haystack_pages, 1, PAGE_SIZE, HEAD_DIM), jnp.bfloat16)
    k_hay_naive, ks_hay_naive = pack_tensor_int4(k_hay_paged, rotate=False)
    k_hay_fwht, ks_hay_fwht = pack_tensor_int4(k_hay_paged, rotate=True)
    k_hay_i8, ks_hay_i8, _, _ = quantize_kv_int8(k_hay_paged, k_hay_paged)

    k_rec_bf16 = np.asarray(k_hay_paged, dtype=np.float32).reshape(haystack_len, HEAD_DIM)
    k_rec_naive = np.asarray(
        unpack_kv_int4_ref(
            k_hay_naive, ks_hay_naive, k_hay_naive, ks_hay_naive, rotate_k=False, rotate_v=False
        )[0],
        dtype=np.float32,
    ).reshape(haystack_len, HEAD_DIM)
    k_rec_fwht = np.asarray(
        unpack_kv_int4_ref(
            k_hay_fwht, ks_hay_fwht, k_hay_fwht, ks_hay_fwht, rotate_k=True, rotate_v=True
        )[0],
        dtype=np.float32,
    ).reshape(haystack_len, HEAD_DIM)
    k_rec_i8 = np.asarray(
        k_hay_i8.astype(jnp.float32) * ks_hay_i8[..., None], dtype=np.float32
    ).reshape(haystack_len, HEAD_DIM)

    def _top1_acc(k_mat: np.ndarray) -> float:
        scores = queries_np @ k_mat.T  # (n_trials, haystack_len)
        top1 = np.argmax(scores, axis=-1)
        return float(np.mean(top1 == needle_positions))

    acc_bf16 = _top1_acc(k_rec_bf16)
    acc_naive = _top1_acc(k_rec_naive)
    acc_fwht = _top1_acc(k_rec_fwht)
    acc_k8v4 = _top1_acc(k_rec_i8)

    assert acc_bf16 >= 0.98, f"Expected BF16 needle baseline >=98%, got {acc_bf16:.1%}"
    assert acc_k8v4 >= 0.98, f"Expected K8V4 needle accuracy >=98%, got {acc_k8v4:.1%}"
    assert acc_fwht >= 0.90, f"Expected FWHT-INT4 needle accuracy >=90%, got {acc_fwht:.1%}"
    assert acc_fwht > acc_naive + 0.40, (
        f"Expected FWHT-INT4 to dramatically beat naive INT4 on 10x-outlier needles: "
        f"FWHT={acc_fwht:.1%} vs Naive={acc_naive:.1%}"
    )

    print("\n=== FWHT-INT4 vs Naive Unrotated INT4 Ablation (10x Channel Outliers) ===")
    print(
        f"  K recon:    Naive cos={k_cos_naive:.5f} (SNR={k_snr_naive:.2f} dB, sem_cos={k_sem_cos_naive:.4f}) -> "
        f"FWHT cos={k_cos_fwht:.5f} (SNR={k_snr_fwht:.2f} dB, sem_cos={k_sem_cos_fwht:.4f})"
    )
    print(
        f"  V recon:    Naive cos={v_cos_naive:.5f} (SNR={v_snr_naive:.2f} dB, sem_cos={v_sem_cos_naive:.4f}) -> "
        f"FWHT cos={v_cos_fwht:.5f} (SNR={v_snr_fwht:.2f} dB, sem_cos={v_sem_cos_fwht:.4f})"
    )
    print(
        f"  Global Attn vs BF16 cos: Naive-INT4={attn_cos_naive:.5f} | FWHT-INT4={attn_cos_fwht:.5f} | "
        f"Adaptive-I8/FWHT-I4={attn_cos_adaptive:.5f} | K8V4={attn_cos_k8v4:.5f}"
    )
    print(
        f"  Needle Top-1 (2048 haystack, 64 trials): BF16={acc_bf16:.1%} | "
        f"Naive-INT4={acc_naive:.1%} -> FWHT-INT4={acc_fwht:.1%} | K8V4={acc_k8v4:.1%}"
    )


# ===========================================================================
# 2. Exact Pallas TPU Interpret Parity (detect_races=True, OOB=raise, NaN-poisoned)
# ===========================================================================
@pytest.mark.parametrize(
    ("rotate_k", "rotate_v"),
    [(True, True), (False, False)],
    ids=["fwht", "unrotated"],
)
def test_rel_paged_near_decode_fwht_int4_interpret_parity(rotate_k: bool, rotate_v: bool):
    """Verify full FWHT-INT4 near-window (1024) kernel (apply_sink=True & False, NaN-poisoned)."""
    c = _make_decode_case_all_formats(
        EDGE_SEQ_LENS,
        max_pages=20,
        seed=111 + int(rotate_k),
        rotate_k=rotate_k,
        rotate_v=rotate_v,
        poison_unused=True,
    )
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(c["rel_proj"])

    # 1) SWA mode (apply_sink=True)
    def pallas_swa(q_, r_, proj_, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_):
        return rel_paged_near_decode_fwht_int4_pallas(
            q_, r_, proj_, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_,
            apply_sink=True, rotate_k=rotate_k, rotate_v=rotate_v,
        )

    def ref_swa(q_, r_, _proj, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_):
        return rel_paged_decode_fwht_int4_ref(
            q_, r_, c["rel_proj"], ki_, ks_, vi_, vs_, bt_, sl_, g_, s_,
            is_local=True, apply_sink=True, rotate_k=rotate_k, rotate_v=rotate_v,
        )

    res_swa = check_interpret(
        pallas_swa,
        ref_swa,
        (
            c["q"], c["r"], rel_proj_rev_pad,
            c["k_i4"], c["k_sc_i4"], c["v_i4"], c["v_sc_i4"],
            c["block_tables"], c["seq_lens"], c["gate"], c["sinks"],
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_swa.passed, res_swa.summary()

    # 2) Global-near mode (apply_sink=False)
    ref_out, ref_lse = rel_paged_decode_fwht_int4_ref(
        c["q"], c["r"], c["rel_proj"],
        c["k_i4"], c["k_sc_i4"], c["v_i4"], c["v_sc_i4"],
        c["block_tables"], c["seq_lens"],
        is_local=True, apply_sink=False, rotate_k=rotate_k, rotate_v=rotate_v,
    )
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out, got_lse = rel_paged_near_decode_fwht_int4_pallas(
                c["q"], c["r"], rel_proj_rev_pad,
                c["k_i4"], c["k_sc_i4"], c["v_i4"], c["v_sc_i4"],
                c["block_tables"], c["seq_lens"],
                apply_sink=False, rotate_k=rotate_k, rotate_v=rotate_v,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    got_out_np = np.asarray(got_out, dtype=np.float32)
    ref_out_np = np.asarray(ref_out, dtype=np.float32)
    got_lse_np = np.asarray(got_lse, dtype=np.float32)
    ref_lse_np = np.asarray(ref_lse, dtype=np.float32)
    assert not np.any(np.isnan(got_out_np)) and not np.any(np.isnan(got_lse_np))
    assert np.allclose(got_out_np, ref_out_np, rtol=2e-2, atol=2e-2)
    assert np.allclose(got_lse_np, ref_lse_np, rtol=2e-2, atol=2e-2)
    print(
        f"\n[near FWHT-INT4 rot=({rotate_k},{rotate_v})] SWA: {res_swa.summary()} | "
        f"LSE-mode out_max={np.max(np.abs(got_out_np - ref_out_np)):.3e}, "
        f"lse_max={np.max(np.abs(got_lse_np - ref_lse_np)):.3e}"
    )


@pytest.mark.parametrize("num_splits", [1, 4], ids=["s1", "s4"])
def test_far_paged_decode_fwht_int4_interpret_parity(num_splits: int):
    """Verify Split-K FWHT-INT4 far kernel (S=1, 4; public + packed; NaN-poisoned; empty splits)."""
    c = _make_decode_case_all_formats(
        EDGE_SEQ_LENS, max_pages=20, seed=210 + num_splits,
        rotate_k=True, rotate_v=True, poison_unused=True,
    )
    # Also poison near-window slots in far scales to confirm far kernel never reads dist < 1024
    k_sc_far = _poison_unused_scales(
        c["k_sc_i4"], c["block_tables_np"], EDGE_SEQ_LENS, far_only=True
    )
    v_sc_far = _poison_unused_scales(
        c["v_sc_i4"], c["block_tables_np"], EDGE_SEQ_LENS, far_only=True
    )

    ref_out, ref_lse = far_paged_decode_fwht_int4_splitk_ref(
        c["q"], c["k_i4"], k_sc_far, c["v_i4"], v_sc_far,
        c["block_tables"], c["seq_lens"],
        num_splits=num_splits, rotate_k=True, rotate_v=True,
    )
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out, got_lse = far_paged_decode_fwht_int4_pallas(
                c["q"], c["k_i4"], k_sc_far, c["v_i4"], v_sc_far,
                c["block_tables"], c["seq_lens"],
                num_splits=num_splits, rotate_k=True, rotate_v=True, return_packed=False,
            )
            got_out_p, got_lse_p = far_paged_decode_fwht_int4_pallas(
                c["q"], c["k_i4"], k_sc_far, c["v_i4"], v_sc_far,
                c["block_tables"], c["seq_lens"],
                num_splits=num_splits, rotate_k=True, rotate_v=True, return_packed=True,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    got_out_np = np.asarray(got_out, dtype=np.float32)
    ref_out_np = np.asarray(ref_out, dtype=np.float32)
    got_lse_np = np.asarray(got_lse, dtype=np.float32)
    ref_lse_np = np.asarray(ref_lse, dtype=np.float32)

    assert got_out_np.shape == (len(EDGE_SEQ_LENS), Q_HEADS_PER_CHIP, num_splits, HEAD_DIM)
    assert got_lse_np.shape == (len(EDGE_SEQ_LENS), Q_HEADS_PER_CHIP, num_splits)
    assert got_out_p.shape == (len(EDGE_SEQ_LENS), KV_HEADS_PER_CHIP, num_splits, 8, HEAD_DIM)
    assert got_lse_p.shape == (len(EDGE_SEQ_LENS), KV_HEADS_PER_CHIP, num_splits, 8, HEAD_DIM)
    assert not np.any(np.isnan(got_out_np)) and not np.any(np.isnan(got_lse_np))

    # Empty splits: exact 0.0 out & -inf LSE
    empty_mask = np.isneginf(ref_lse_np)
    assert np.any(empty_mask), "Expected empty splits (seq_len <= 1024 or short far tail)"
    assert np.all(np.isneginf(got_lse_np[empty_mask]))
    assert np.all(got_out_np[empty_mask] == 0.0)

    active_mask = ~empty_mask
    assert np.any(active_mask)
    out_diff = np.abs(got_out_np[active_mask] - ref_out_np[active_mask])
    lse_diff = np.abs(got_lse_np[active_mask] - ref_lse_np[active_mask])
    assert np.allclose(got_out_np[active_mask], ref_out_np[active_mask], rtol=2e-2, atol=2e-2)
    assert np.allclose(got_lse_np[active_mask], ref_lse_np[active_mask], rtol=2e-2, atol=2e-2)

    # Also verify pure-INT4 global decode (near INT4 + far INT4 + splitk_merge_gate_sink)
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(c["rel_proj"])
    res_glob = check_interpret(
        functools.partial(global_paged_decode_fwht_int4_pallas, num_splits=num_splits),
        lambda q_, r_, _p, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_: global_paged_decode_fwht_int4_ref(
            q_, r_, c["rel_proj"], ki_, ks_, vi_, vs_, bt_, sl_, g_, s_,
        ),
        (
            c["q"], c["r"], rel_proj_rev_pad,
            c["k_i4"], c["k_sc_i4"], c["v_i4"], c["v_sc_i4"],
            c["block_tables"], c["seq_lens"], c["gate"], c["sinks"],
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_glob.passed, res_glob.summary()
    print(
        f"\n[far FWHT-INT4 S={num_splits}] PASS | active={int(active_mask.sum())}, "
        f"empty={int(empty_mask.sum())} | out_max={out_diff.max():.3e}, "
        f"lse_max={lse_diff.max():.3e} | pure-INT4 global: {res_glob.summary()}"
    )


@pytest.mark.parametrize("num_splits", [1, 4], ids=["s1", "s4"])
def test_far_paged_decode_k8v4_interpret_parity(num_splits: int):
    """Verify Split-K mixed INT8-K + FWHT-INT4-V far kernel & adaptive K8V4 global decode."""
    c = _make_decode_case_all_formats(
        EDGE_SEQ_LENS, max_pages=20, seed=310 + num_splits,
        rotate_k=False, rotate_v=True, poison_unused=True,
    )
    k_sc_far = _poison_unused_scales(
        c["k_sc_i8"], c["block_tables_np"], EDGE_SEQ_LENS, far_only=True
    )
    v_sc_far = _poison_unused_scales(
        c["v_sc_i4"], c["block_tables_np"], EDGE_SEQ_LENS, far_only=True
    )

    ref_out, ref_lse = far_paged_decode_k8v4_splitk_ref(
        c["q"], c["k_i8"], k_sc_far, c["v_i4"], v_sc_far,
        c["block_tables"], c["seq_lens"],
        num_splits=num_splits, rotate_k=False, rotate_v=True,
    )
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out, got_lse = far_paged_decode_k8v4_pallas(
                c["q"], c["k_i8"], k_sc_far, c["v_i4"], v_sc_far,
                c["block_tables"], c["seq_lens"],
                num_splits=num_splits, rotate_k=False, rotate_v=True, return_packed=False,
            )
            got_out_p, got_lse_p = far_paged_decode_k8v4_pallas(
                c["q"], c["k_i8"], k_sc_far, c["v_i4"], v_sc_far,
                c["block_tables"], c["seq_lens"],
                num_splits=num_splits, rotate_k=False, rotate_v=True, return_packed=True,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    got_out_np = np.asarray(got_out, dtype=np.float32)
    ref_out_np = np.asarray(ref_out, dtype=np.float32)
    got_lse_np = np.asarray(got_lse, dtype=np.float32)
    ref_lse_np = np.asarray(ref_lse, dtype=np.float32)
    assert got_out_p.shape == (len(EDGE_SEQ_LENS), KV_HEADS_PER_CHIP, num_splits, 8, HEAD_DIM)
    assert got_lse_p.shape == (len(EDGE_SEQ_LENS), KV_HEADS_PER_CHIP, num_splits, 8, HEAD_DIM)
    assert not np.any(np.isnan(got_out_np)) and not np.any(np.isnan(got_lse_np))

    empty_mask = np.isneginf(ref_lse_np)
    assert np.all(np.isneginf(got_lse_np[empty_mask]))
    assert np.all(got_out_np[empty_mask] == 0.0)

    active_mask = ~empty_mask
    out_diff = np.abs(got_out_np[active_mask] - ref_out_np[active_mask])
    lse_diff = np.abs(got_lse_np[active_mask] - ref_lse_np[active_mask])
    assert np.allclose(got_out_np[active_mask], ref_out_np[active_mask], rtol=2e-2, atol=2e-2)
    assert np.allclose(got_lse_np[active_mask], ref_lse_np[active_mask], rtol=2e-2, atol=2e-2)

    # End-to-end adaptive Near-INT8 / Far-K8V4 via evict_v_int8_page_to_fwht_int4
    v_ev_i4, v_ev_sc = evict_v_int8_page_to_fwht_int4(c["v_i8"], c["v_sc_i8"], rotate_v=True)
    v_ev_sc = _poison_unused_scales(v_ev_sc, c["block_tables_np"], EDGE_SEQ_LENS, far_only=True)
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(c["rel_proj"])
    res_k8v4 = check_interpret(
        functools.partial(adaptive_near_int8_far_k8v4_decode_pallas, num_splits=num_splits),
        lambda q_, r_, _p, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_, bt_, sl_, g_, s_: (
            adaptive_near_int8_far_k8v4_decode_ref(
                q_, r_, c["rel_proj"], kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_,
                bt_, sl_, g_, s_, num_splits=num_splits,
            )
        ),
        (
            c["q"], c["r"], rel_proj_rev_pad,
            c["k_i8"], c["k_sc_i8"], c["v_i8"], c["v_sc_i8"],
            c["k_i8"], k_sc_far, v_ev_i4, v_ev_sc,
            c["block_tables"], c["seq_lens"], c["gate"], c["sinks"],
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_k8v4.passed, res_k8v4.summary()
    print(
        f"\n[far K8V4 S={num_splits}] PASS | out_max={out_diff.max():.3e}, "
        f"lse_max={lse_diff.max():.3e} | adaptive K8V4 e2e: {res_k8v4.summary()}"
    )


def test_adaptive_near_int8_far_fwht_int4_end_to_end_eviction_and_maxkernel():
    """Verify Lever #4 end-to-end eviction (compact INT8 near ring + FWHT-INT4 far pool) + /maxkernel."""
    rng = np.random.default_rng(404)
    seq_lens_list = EDGE_SEQ_LENS
    b_sz = len(seq_lens_list)
    max_pages = 20

    # Generate full BF16 ground truth per sequence (logical pages 0..max_pages-1)
    q = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    r = jnp.asarray(rng.normal(0, 0.3, size=(b_sz, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16)
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)
    gate = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)

    k_logical_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(b_sz, max_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_logical_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(b_sz, max_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    # Initial ingestion into INT8
    k_all_i8, k_all_sc, v_all_i8, v_all_sc = quantize_kv_int8(k_logical_bf16, v_logical_bf16)

    # Compact Lever #4 near INT8 pool: ONLY 10 physical pages per sequence (NOT max_pages!)
    # Separate far FWHT-INT4 pool: populated ONLY by evict_int8_page_to_fwht_int4!
    near_pool_pages = b_sz * 10
    far_pool_pages = b_sz * max_pages
    near_perm = rng.permutation(near_pool_pages).astype(np.int32)
    far_perm = rng.permutation(far_pool_pages).astype(np.int32)

    k_near_i8_np = np.zeros((near_pool_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), dtype=np.int8)
    v_near_i8_np = np.zeros((near_pool_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), dtype=np.int8)
    # Initialize ALL near & far scales to NaN so any accidental out-of-window read triggers NaN!
    k_near_sc_np = np.full((near_pool_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)
    v_near_sc_np = np.full((near_pool_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)

    k_far_i4_np = np.zeros((far_pool_pages, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), dtype=np.uint32)
    v_far_i4_np = np.zeros((far_pool_pages, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), dtype=np.uint32)
    k_far_sc_np = np.full((far_pool_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)
    v_far_sc_np = np.full((far_pool_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)

    bt_near_np = np.zeros((b_sz, max_pages), dtype=np.int32)
    bt_far_np = np.zeros((b_sz, max_pages), dtype=np.int32)
    near_cursor = 0
    far_cursor = 0

    for b, sl in enumerate(seq_lens_list):
        q_pos = sl - 1
        q_page = q_pos // PAGE_SIZE
        win_start = max(0, q_pos - (REL_EXTENT - 1))
        near_p_lo = max(0, q_page - 8)
        for lp in range(near_p_lo, q_page + 1):
            phys = int(near_perm[near_cursor])
            near_cursor += 1
            bt_near_np[b, lp] = phys
            k_near_i8_np[phys] = np.asarray(k_all_i8[b, lp])
            v_near_i8_np[phys] = np.asarray(v_all_i8[b, lp])
            # Only populate scales for valid tokens in the near window (leave out-of-window NaN!)
            for off in range(PAGE_SIZE):
                pos = lp * PAGE_SIZE + off
                if win_start <= pos <= q_pos:
                    k_near_sc_np[phys, :, off] = np.asarray(k_all_sc[b, lp, :, off])
                    v_near_sc_np[phys, :, off] = np.asarray(v_all_sc[b, lp, :, off])

        far_tokens = max(0, sl - REL_EXTENT)
        num_far_pages = (far_tokens + PAGE_SIZE - 1) // PAGE_SIZE
        far_limit = sl - 1 - REL_EXTENT
        for lp in range(num_far_pages):
            phys = int(far_perm[far_cursor])
            far_cursor += 1
            bt_far_np[b, lp] = phys
            # Live Lever #4 eviction: INT8 page -> FWHT-INT4 page!
            ek, eks, ev, evs = evict_int8_page_to_fwht_int4(
                k_all_i8[b, lp], k_all_sc[b, lp], v_all_i8[b, lp], v_all_sc[b, lp],
                rotate_k=True, rotate_v=True,
            )
            k_far_i4_np[phys] = np.asarray(ek)
            v_far_i4_np[phys] = np.asarray(ev)
            for off in range(PAGE_SIZE):
                pos = lp * PAGE_SIZE + off
                if pos <= far_limit:
                    k_far_sc_np[phys, :, off] = np.asarray(eks[:, off])
                    v_far_sc_np[phys, :, off] = np.asarray(evs[:, off])

    k_near_i8 = jnp.asarray(k_near_i8_np, jnp.int8)
    k_near_sc = jnp.asarray(k_near_sc_np, jnp.float32)
    v_near_i8 = jnp.asarray(v_near_i8_np, jnp.int8)
    v_near_sc = jnp.asarray(v_near_sc_np, jnp.float32)
    k_far_i4 = jnp.asarray(k_far_i4_np, jnp.uint32)
    k_far_sc = jnp.asarray(k_far_sc_np, jnp.float32)
    v_far_i4 = jnp.asarray(v_far_i4_np, jnp.uint32)
    v_far_sc = jnp.asarray(v_far_sc_np, jnp.float32)
    bt_near = jnp.asarray(bt_near_np, jnp.int32)
    bt_far = jnp.asarray(bt_far_np, jnp.int32)
    seq_lens = jnp.asarray(seq_lens_list, jnp.int32)

    for num_splits in (1, 4):
        res = check_interpret(
            functools.partial(
                adaptive_near_int8_far_fwht_int4_decode_pallas,
                block_tables_far=bt_far,
                num_splits=num_splits,
            ),
            lambda q_, r_, _p, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_, btn_, sl_, g_, s_: (
                adaptive_near_int8_far_fwht_int4_decode_ref(
                    q_, r_, rel_proj, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_,
                    btn_, sl_, g_, s_, block_tables_far=bt_far, num_splits=num_splits,
                )
            ),
            (
                q, r, rel_proj_rev_pad,
                k_near_i8, k_near_sc, v_near_i8, v_near_sc,
                k_far_i4, k_far_sc, v_far_i4, v_far_sc,
                bt_near, seq_lens, gate, sinks,
            ),
            rtol=2e-2,
            atol=2e-2,
            detect_races=True,
            out_of_bounds_reads="raise",
        )
        assert res.passed, res.summary()
        print(f"\n[Lever #4 adaptive eviction e2e S={num_splits}] " + res.summary())

    # Verify /maxkernel entry points (`computation` and `get_inputs`)
    mk_inputs = get_inputs(batch_size=4, max_pages=16, seed=88)
    res_mk = check_interpret(
        adaptive_near_int8_far_fwht_int4_decode_pallas,
        computation,
        mk_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_mk.passed, res_mk.summary()
    print("[/maxkernel adaptive entrypoint] " + res_mk.summary())


# ===========================================================================
# 3. Full 291K Claude Code TPU v5p AOT Compilation & Roofline Speedup Report
# ===========================================================================
@pytest.mark.parametrize(
    ("b_sz", "ctx_len", "max_pages", "num_splits"),
    [
        (1, 294_912, 2560, 16),   # Single 291K+ Claude Code session: 1x2x16 = 32 parallel programs
        (16, 294_912, 2560, 2),   # 16 concurrent 291K+ sessions: 16x2x2 = 64 parallel programs
    ],
    ids=["B1_ctx291K_S16", "B16_ctx291K_S2"],
)
def test_aot_v5p_291k_claude_code_adaptive_int4_and_k8v4_roofline(
    b_sz: int, ctx_len: int, max_pages: int, num_splits: int
):
    """Real Mosaic TPU v5p AOT at 291K (max_pages=2560) for Adaptive FWHT-INT4, K8V4 & SWA INT4."""
    # Compact Lever #4 INT8 near ring buffer (10 pages/seq) + full 2560-page/seq far pool
    num_near_pages = b_sz * 10
    num_far_pages = b_sz * max_pages

    q_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    r_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16)
    proj_rev_s = jax.ShapeDtypeStruct((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16)

    k_near_i8_s = jax.ShapeDtypeStruct((num_near_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    k_near_sc_s = jax.ShapeDtypeStruct((num_near_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    v_near_i8_s = jax.ShapeDtypeStruct((num_near_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    v_near_sc_s = jax.ShapeDtypeStruct((num_near_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)

    k_far_i4_s = jax.ShapeDtypeStruct((num_far_pages, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32)
    k_far_sc_s = jax.ShapeDtypeStruct((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    v_far_i4_s = jax.ShapeDtypeStruct((num_far_pages, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32)
    v_far_sc_s = jax.ShapeDtypeStruct((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)

    k_far_i8_s = jax.ShapeDtypeStruct((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)

    bt_s = jax.ShapeDtypeStruct((b_sz, max_pages), jnp.int32)
    sl_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
    gate_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    sinks_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)

    # 1. Standalone Split-K FWHT-INT4 Far kernel (packed -> splitk_merge_gate_sink_pallas)
    aot_far_i4 = check_aot(
        functools.partial(
            far_paged_decode_fwht_int4_pallas, num_splits=num_splits, return_packed=True
        ),
        (q_s, k_far_i4_s, k_far_sc_s, v_far_i4_s, v_far_sc_s, bt_s, sl_s),
        target="v5p",
    )
    assert aot_far_i4.generated_code_bytes > 0

    # Verify ZERO HBM layout padding on (num_far_pages, H_kv, 16, 128) u32 + (num_far_pages, H_kv, 128) f32!
    expected_i4_kv_bytes = (
        num_far_pages * KV_HEADS_PER_CHIP * PAGE_SIZE * INT4_KV_BYTES_PER_HEAD_TOKEN
    )
    assert aot_far_i4.argument_bytes - expected_i4_kv_bytes < 512 * 1024, (
        f"Unexpected HBM padding in FWHT-INT4 KV pool: args={aot_far_i4.argument_bytes}, "
        f"expected_kv={expected_i4_kv_bytes}"
    )

    # 2. Full Lever #4 Adaptive Near-INT8 / Far-FWHT-INT4 Global Decode (3 kernels)
    aot_adaptive_i4 = check_aot(
        functools.partial(
            adaptive_near_int8_far_fwht_int4_decode_pallas, num_splits=num_splits
        ),
        (
            q_s, r_s, proj_rev_s,
            k_near_i8_s, k_near_sc_s, v_near_i8_s, v_near_sc_s,
            k_far_i4_s, k_far_sc_s, v_far_i4_s, v_far_sc_s,
            bt_s, sl_s, gate_s, sinks_s,
        ),
        target="v5p",
    )
    assert aot_adaptive_i4.generated_code_bytes > 0

    # 3. Standalone Split-K K8V4 Far kernel (packed) + ZERO HBM padding verification
    aot_far_k8v4 = check_aot(
        functools.partial(
            far_paged_decode_k8v4_pallas, num_splits=num_splits, return_packed=True
        ),
        (q_s, k_far_i8_s, k_far_sc_s, v_far_i4_s, v_far_sc_s, bt_s, sl_s),
        target="v5p",
    )
    assert aot_far_k8v4.generated_code_bytes > 0
    expected_k8v4_kv_bytes = (
        num_far_pages * KV_HEADS_PER_CHIP * PAGE_SIZE * K8V4_KV_BYTES_PER_HEAD_TOKEN
    )
    assert aot_far_k8v4.argument_bytes - expected_k8v4_kv_bytes < 512 * 1024, (
        f"Unexpected HBM padding in K8V4 KV pool: args={aot_far_k8v4.argument_bytes}, "
        f"expected_kv={expected_k8v4_kv_bytes}"
    )

    # 4. Full Adaptive Near-INT8 / Far-K8V4 Global Decode (3 kernels)
    aot_adaptive_k8v4 = check_aot(
        functools.partial(
            adaptive_near_int8_far_k8v4_decode_pallas, num_splits=num_splits
        ),
        (
            q_s, r_s, proj_rev_s,
            k_near_i8_s, k_near_sc_s, v_near_i8_s, v_near_sc_s,
            k_far_i8_s, k_far_sc_s, v_far_i4_s, v_far_sc_s,
            bt_s, sl_s, gate_s, sinks_s,
        ),
        target="v5p",
    )
    assert aot_adaptive_k8v4.generated_code_bytes > 0

    # 5. Pure FWHT-INT4 Near SWA kernel (1024 window)
    k_swa_i4_s = jax.ShapeDtypeStruct((num_near_pages, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32)
    v_swa_i4_s = jax.ShapeDtypeStruct((num_near_pages, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32)
    aot_near_i4 = check_aot(
        functools.partial(rel_paged_near_decode_fwht_int4_pallas, apply_sink=True),
        (q_s, r_s, proj_rev_s, k_swa_i4_s, k_near_sc_s, v_swa_i4_s, v_near_sc_s, bt_s, sl_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_near_i4.generated_code_bytes > 0

    # -----------------------------------------------------------------------
    # 291K Roofline Analysis (1 chip TPU v5p, 2,765 GB/s HBM3, 8 global layers)
    # -----------------------------------------------------------------------
    num_global_layers = len(GLOBAL_LAYER_IDS)  # 8
    num_local_layers = len(LOCAL_LAYER_IDS)    # 40
    far_tokens = ctx_len - REL_EXTENT
    partial_rw_bytes = 2 * b_sz * KV_HEADS_PER_CHIP * num_splits * (8 * HEAD_DIM * 4) * 2

    flops_1l = b_sz * Q_HEADS_PER_CHIP * (4 * ctx_len * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    bytes_bf16_1l = b_sz * KV_HEADS_PER_CHIP * ctx_len * BF16_KV_BYTES_PER_HEAD_TOKEN
    bytes_int8_1l = b_sz * KV_HEADS_PER_CHIP * ctx_len * INT8_KV_BYTES_PER_HEAD_TOKEN
    bytes_k8v4_1l = (
        b_sz * KV_HEADS_PER_CHIP * (
            REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN
            + far_tokens * K8V4_KV_BYTES_PER_HEAD_TOKEN
        )
        + partial_rw_bytes
    )
    bytes_adaptive_i4_1l = (
        b_sz * KV_HEADS_PER_CHIP * (
            REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN
            + far_tokens * INT4_KV_BYTES_PER_HEAD_TOKEN
        )
        + partial_rw_bytes
    )
    bytes_pure_i4_1l = b_sz * KV_HEADS_PER_CHIP * ctx_len * INT4_KV_BYTES_PER_HEAD_TOKEN

    roof_bf16_8l = roofline_report(num_global_layers * flops_1l, num_global_layers * bytes_bf16_1l, target="v5p")
    roof_int8_8l = roofline_report(num_global_layers * flops_1l, num_global_layers * bytes_int8_1l, target="v5p")
    roof_k8v4_8l = roofline_report(num_global_layers * flops_1l, num_global_layers * bytes_k8v4_1l, target="v5p")
    roof_adapt_8l = roofline_report(num_global_layers * flops_1l, num_global_layers * bytes_adaptive_i4_1l, target="v5p")
    roof_pure_i4_8l = roofline_report(num_global_layers * flops_1l, num_global_layers * bytes_pure_i4_1l, target="v5p")

    # Verify exact 3.765x pure KV compression & bandwidth speedup
    assert abs(INT4_KV_COMPRESSION_RATIO - 512.0 / 136.0) < 1e-9
    assert abs(roof_bf16_8l.floor_us / roof_pure_i4_8l.floor_us - INT4_KV_COMPRESSION_RATIO) < 1e-3
    assert abs(K8V4_KV_COMPRESSION_RATIO - 2.56) < 1e-9

    # Per-291K-session HBM3 footprint & concurrent session count on 4x v5p
    gib = 1024**3
    sess_global_i4_gib = (num_global_layers * KV_HEADS_PER_CHIP * ctx_len * INT4_KV_BYTES_PER_HEAD_TOKEN) / gib
    sess_local_i8_gib = (num_local_layers * KV_HEADS_PER_CHIP * REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN) / gib
    sess_total_adapt_gib = (
        num_global_layers * KV_HEADS_PER_CHIP * (
            REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN + far_tokens * INT4_KV_BYTES_PER_HEAD_TOKEN
        )
        + num_local_layers * KV_HEADS_PER_CHIP * REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN
    ) / gib
    sess_total_k8v4_gib = (
        num_global_layers * KV_HEADS_PER_CHIP * (
            REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN + far_tokens * K8V4_KV_BYTES_PER_HEAD_TOKEN
        )
        + num_local_layers * KV_HEADS_PER_CHIP * REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN
    ) / gib
    mem_plan = plan_v5p4_memory()
    conc_sessions_i4 = int(mem_plan.free_hbm_gib_per_chip // sess_total_adapt_gib)
    conc_sessions_k8v4 = int(mem_plan.free_hbm_gib_per_chip // sess_total_k8v4_gib)

    print(
        f"\n=== TPU v5p 291K Claude Code AOT & Roofline: B={b_sz}, ctx={ctx_len} "
        f"(max_pages={max_pages}), S={num_splits} ==="
    )
    print(f"  far_fwht_int4 (packed):   {aot_far_i4.summary()}")
    print(f"  adaptive near-i8/far-i4:  {aot_adaptive_i4.summary()}")
    print(f"  far_k8v4 (packed):        {aot_far_k8v4.summary()}")
    print(f"  adaptive near-i8/far-k8v4:{aot_adaptive_k8v4.summary()}")
    print(f"  near_swa_fwht_int4:       {aot_near_i4.summary()}")
    print(
        f"  8-global-layer decode floor @ ctx={ctx_len} (B={b_sz}, 1x v5p 2765 GB/s):\n"
        f"    BF16:                    {roof_bf16_8l.floor_us / 1e3:.3f} ms ({roof_bf16_8l.summary()})\n"
        f"    INT8:                    {roof_int8_8l.floor_us / 1e3:.3f} ms ({roof_bf16_8l.floor_us / roof_int8_8l.floor_us:.3f}x)\n"
        f"    Adaptive Near-I8/K8V4:   {roof_k8v4_8l.floor_us / 1e3:.3f} ms ({roof_bf16_8l.floor_us / roof_k8v4_8l.floor_us:.3f}x)\n"
        f"    Adaptive Near-I8/FWHT-4: {roof_adapt_8l.floor_us / 1e3:.3f} ms ({roof_bf16_8l.floor_us / roof_adapt_8l.floor_us:.3f}x)\n"
        f"    Pure FWHT-INT4:          {roof_pure_i4_8l.floor_us / 1e3:.3f} ms ({roof_bf16_8l.floor_us / roof_pure_i4_8l.floor_us:.3f}x exact)"
    )
    print(
        f"  291K Session HBM3/chip (free={mem_plan.free_hbm_gib_per_chip:.2f} GiB/chip):\n"
        f"    FWHT-INT4 global={sess_global_i4_gib:.3f} GiB + 40x SWA INT8={sess_local_i8_gib:.3f} GiB "
        f"-> total={sess_total_adapt_gib:.3f} GiB/chip (~{conc_sessions_i4} concurrent sessions)\n"
        f"    K8V4 total={sess_total_k8v4_gib:.3f} GiB/chip (~{conc_sessions_k8v4} concurrent sessions)"
    )
