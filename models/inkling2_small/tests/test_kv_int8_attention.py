"""$0 verification tests for 8-Bit Quantized KV Cache Decode Attention on TPU v5p."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.kv_int8_attention import (
    far_paged_decode_int8_pallas,
    global_paged_decode_int8_pallas,
    rel_paged_near_decode_int8_pallas,
)
from models.inkling2_small.ref.kv_int8_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_COMPRESSION_RATIO,
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    computation,
    dequantize_kv_int8,
    far_paged_decode_int8_ref,
    get_global_inputs,
    get_inputs,
    global_computation,
    global_paged_decode_int8_ref,
    prepare_rel_proj_rev_padded,
    quantize_kv_int8,
    rel_paged_decode_int8_ref,
    scatter_kv_pages_int8,
)
from models.inkling2_small.ref.rel_paged_attention import (
    rel_paged_decode_attention_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
    plan_v5p4_memory,
)

EDGE_SEQ_LENS = [1, 73, 128, 1024, 1025, 1600, 2300]


def _make_decode_case_bf16_and_int8(
    seq_lens_list: list[int],
    max_pages: int = 20,
    seed: int = 42,
    poison_unused_scales: bool = False,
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
    k_i8, k_scales, v_i8, v_scales = quantize_kv_int8(k_bf16, v_bf16)

    block_tables_np = rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages)
    if poison_unused_scales:
        # Inject NaNs into scale slots >= seq_len to prove masked tokens never leak NaN
        ks_np = np.asarray(k_scales).copy()
        vs_np = np.asarray(v_scales).copy()
        for b, sl in enumerate(seq_lens_list):
            for p_idx in range(max_pages):
                phys = block_tables_np[b, p_idx]
                start_tok = p_idx * PAGE_SIZE
                for off in range(PAGE_SIZE):
                    if start_tok + off >= sl:
                        ks_np[phys, :, off] = np.nan
                        vs_np[phys, :, off] = np.nan
        k_scales = jnp.asarray(ks_np, jnp.float32)
        v_scales = jnp.asarray(vs_np, jnp.float32)

    block_tables = jnp.asarray(block_tables_np, jnp.int32)
    seq_lens = jnp.asarray(seq_lens_list, jnp.int32)
    gate = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)
    return (
        q,
        r,
        rel_proj,
        k_bf16,
        v_bf16,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    )


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


# ---------------------------------------------------------------------------
# 1. Quantization & Paged Scatter Helpers
# ---------------------------------------------------------------------------
def test_quantize_and_scatter_kv_pages_int8():
    """Verify symmetric per-token INT8 quantization (incl. zeros/subnormals) and paged scatter."""
    rng = np.random.default_rng(11)
    b_sz = 6
    max_pages = 16
    num_pages = b_sz * max_pages

    k_new = np.asarray(rng.normal(0, 1.2, size=(b_sz, KV_HEADS_PER_CHIP, HEAD_DIM)), dtype=np.float32)
    v_new = np.asarray(rng.normal(0, 0.8, size=(b_sz, KV_HEADS_PER_CHIP, HEAD_DIM)), dtype=np.float32)
    # Edge rows: exact zero vector and tiny subnormal vector
    k_new[0, 0, :] = 0.0
    v_new[1, 1, :] = 0.0
    k_new[2, 0, :] = 1e-44

    k_new_bf16 = jnp.asarray(k_new, jnp.bfloat16)
    v_new_bf16 = jnp.asarray(v_new, jnp.bfloat16)

    k_i8, k_sc, v_i8, v_sc = quantize_kv_int8(k_new_bf16, v_new_bf16)
    assert k_i8.dtype == jnp.int8 and v_i8.dtype == jnp.int8
    assert k_sc.dtype == jnp.float32 and v_sc.dtype == jnp.float32
    assert k_sc.shape == (b_sz, KV_HEADS_PER_CHIP)
    assert not bool(jnp.any(jnp.isnan(k_sc))) and not bool(jnp.any(jnp.isnan(v_sc)))
    # Zero rows clamp scale to 1.0 and quantize to exact 0
    assert float(k_sc[0, 0]) == 1.0 and int(jnp.max(jnp.abs(k_i8[0, 0]))) == 0
    assert float(v_sc[1, 1]) == 1.0 and int(jnp.max(jnp.abs(v_i8[1, 1]))) == 0
    # Range strictly in [-127, 127] (never -128)
    assert int(jnp.min(k_i8)) >= -127 and int(jnp.max(k_i8)) <= 127
    assert int(jnp.min(v_i8)) >= -127 and int(jnp.max(v_i8)) <= 127

    # Reconstruction quality
    k_deq, v_deq = dequantize_kv_int8(k_i8, k_sc, v_i8, v_sc)
    assert _cosine_similarity(np.asarray(k_new_bf16), np.asarray(k_deq)) > 0.9999
    assert _cosine_similarity(np.asarray(v_new_bf16), np.asarray(v_deq)) > 0.9999

    # Test paged scatter across page boundaries (0, 127, 128, 1023, 1024, 1599)
    k_cache_i8 = jnp.zeros((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), dtype=jnp.int8)
    k_scales = jnp.ones((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), dtype=jnp.float32)
    v_cache_i8 = jnp.zeros((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), dtype=jnp.int8)
    v_scales = jnp.ones((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), dtype=jnp.float32)
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages), jnp.int32
    )
    positions = jnp.asarray([0, 127, 128, 1023, 1024, 1599], dtype=jnp.int32)

    # Path A: inline quantize from bf16
    kc_a, ks_a, vc_a, vs_a = scatter_kv_pages_int8(
        k_cache_i8, k_scales, v_cache_i8, v_scales, k_new_bf16, v_new_bf16, block_tables, positions
    )
    # Path B: pre-quantized int8 + scales
    kc_b, ks_b, vc_b, vs_b = scatter_kv_pages_int8(
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        k_i8,
        v_i8,
        block_tables,
        positions,
        k_new_scale=k_sc,
        v_new_scale=v_sc,
    )
    assert np.array_equal(np.asarray(kc_a), np.asarray(kc_b))
    assert np.array_equal(np.asarray(ks_a), np.asarray(ks_b))
    assert np.array_equal(np.asarray(vc_a), np.asarray(vc_b))
    assert np.array_equal(np.asarray(vs_a), np.asarray(vs_b))

    for b in range(b_sz):
        pos = int(positions[b])
        phys = int(block_tables[b, pos // PAGE_SIZE])
        off = pos % PAGE_SIZE
        assert np.array_equal(np.asarray(kc_a[phys, :, off, :]), np.asarray(k_i8[b]))
        assert np.array_equal(np.asarray(ks_a[phys, :, off]), np.asarray(k_sc[b]))
        assert np.array_equal(np.asarray(vc_a[phys, :, off, :]), np.asarray(v_i8[b]))
        assert np.array_equal(np.asarray(vs_a[phys, :, off]), np.asarray(v_sc[b]))


# ---------------------------------------------------------------------------
# 2. Exact Pallas TPU Interpret Parity (detect_races=True, OOB=raise)
# ---------------------------------------------------------------------------
def test_sliding_window_int8_interpret_parity_all_edge_boundaries():
    """Verify local sliding-window (1024) INT8 Pallas kernel across all edge seq_lens."""
    (
        q,
        r,
        rel_proj,
        _k_bf16,
        _v_bf16,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    ) = _make_decode_case_bf16_and_int8(
        EDGE_SEQ_LENS, max_pages=20, seed=101, poison_unused_scales=True
    )
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)

    def pallas_local(q_, r_, proj_rev_, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_):
        return rel_paged_near_decode_int8_pallas(
            q_, r_, proj_rev_, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_, apply_sink=True
        )

    def ref_local(q_, r_, _proj_rev, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_):
        return rel_paged_decode_int8_ref(
            q_,
            r_,
            rel_proj,
            ki_,
            ks_,
            vi_,
            vs_,
            bt_,
            sl_,
            g_,
            s_,
            is_local=True,
            apply_sink=True,
        )

    res = check_interpret(
        pallas_local,
        ref_local,
        (
            q,
            r,
            rel_proj_rev_pad,
            k_i8,
            k_scales,
            v_i8,
            v_scales,
            block_tables,
            seq_lens,
            gate,
            sinks,
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print("\n[local INT8 sliding-window] " + res.summary())


def test_far_and_global_int8_interpret_parity_all_edge_boundaries():
    """Verify standalone far INT8 + fused global INT8 Pallas kernels across all edge seq_lens."""
    (
        q,
        r,
        rel_proj,
        _k_bf16,
        _v_bf16,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    ) = _make_decode_case_bf16_and_int8(
        EDGE_SEQ_LENS, max_pages=20, seed=202, poison_unused_scales=True
    )
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)

    # 1) Standalone far INT8 kernel (zero-DMA fast path for seq_len <= 1024)
    ref_out, ref_lse = far_paged_decode_int8_ref(
        q, k_i8, k_scales, v_i8, v_scales, block_tables, seq_lens
    )
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out, got_lse = far_paged_decode_int8_pallas(
                q, k_i8, k_scales, v_i8, v_scales, block_tables, seq_lens
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    got_out_np = np.asarray(got_out, dtype=np.float32)
    ref_out_np = np.asarray(ref_out, dtype=np.float32)
    got_lse_np = np.asarray(got_lse, dtype=np.float32)
    ref_lse_np = np.asarray(ref_lse, dtype=np.float32)

    assert not np.any(np.isnan(got_out_np)), "NaN in far INT8 output"
    assert not np.any(np.isnan(got_lse_np)), "NaN in far INT8 LSE"

    no_far = np.asarray(EDGE_SEQ_LENS) <= REL_EXTENT
    assert np.all(got_out_np[no_far] == 0.0)
    assert np.all(np.isneginf(got_lse_np[no_far]))
    assert np.all(np.isneginf(ref_lse_np[no_far]))

    has_far = ~no_far
    far_out_diff = np.abs(got_out_np[has_far] - ref_out_np[has_far])
    far_lse_diff = np.abs(got_lse_np[has_far] - ref_lse_np[has_far])
    assert np.allclose(got_out_np[has_far], ref_out_np[has_far], rtol=2e-2, atol=2e-2)
    assert np.allclose(got_lse_np[has_far], ref_lse_np[has_far], rtol=2e-2, atol=2e-2)
    print(
        f"\n[far INT8 standalone] PASS | out max_abs={far_out_diff.max():.3e}, "
        f"lse max_abs={far_lse_diff.max():.3e}"
    )

    # 2) Full global INT8 fused near + far LSE merge + gate_sink
    def pallas_global(q_, r_, proj_rev_, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_):
        return global_paged_decode_int8_pallas(
            q_, r_, proj_rev_, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_
        )

    def ref_global(q_, r_, _proj_rev, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_):
        return global_paged_decode_int8_ref(
            q_, r_, rel_proj, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_
        )

    res = check_interpret(
        pallas_global,
        ref_global,
        (
            q,
            r,
            rel_proj_rev_pad,
            k_i8,
            k_scales,
            v_i8,
            v_scales,
            block_tables,
            seq_lens,
            gate,
            sinks,
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print("[global INT8 fused] " + res.summary())


def test_scatter_then_decode_end_to_end_step():
    """Simulate a live decode step: scatter_kv_pages_int8 followed by local & global decode."""
    seq_lens_list = [1, 128, 1024, 1600]
    (
        q,
        r,
        rel_proj,
        _k_bf16,
        _v_bf16,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    ) = _make_decode_case_bf16_and_int8(seq_lens_list, max_pages=16, seed=303)

    rng = np.random.default_rng(304)
    k_new = jnp.asarray(
        rng.normal(0, 0.7, size=(len(seq_lens_list), KV_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    v_new = jnp.asarray(
        rng.normal(0, 0.7, size=(len(seq_lens_list), KV_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    positions = seq_lens - 1
    k_i8, k_scales, v_i8, v_scales = scatter_kv_pages_int8(
        k_i8, k_scales, v_i8, v_scales, k_new, v_new, block_tables, positions
    )

    res_local = check_interpret(
        functools.partial(rel_paged_near_decode_int8_pallas, apply_sink=True),
        functools.partial(rel_paged_decode_int8_ref, is_local=True, apply_sink=True),
        (q, r, rel_proj, k_i8, k_scales, v_i8, v_scales, block_tables, seq_lens, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_local.passed, res_local.summary()

    res_global = check_interpret(
        global_paged_decode_int8_pallas,
        global_paged_decode_int8_ref,
        (q, r, rel_proj, k_i8, k_scales, v_i8, v_scales, block_tables, seq_lens, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_global.passed, res_global.summary()
    print("\n[scatter->local INT8]  " + res_local.summary())
    print("[scatter->global INT8] " + res_global.summary())


def test_maxkernel_entrypoints_int8():
    """Verify /maxkernel entrypoints (computation/get_inputs & global) match Pallas kernels."""
    local_inputs = get_inputs(batch_size=4, max_pages=10, seed=55)
    res_l = check_interpret(
        functools.partial(rel_paged_near_decode_int8_pallas, apply_sink=True),
        computation,
        local_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_l.passed, res_l.summary()

    global_inputs = get_global_inputs(batch_size=4, max_pages=12, seed=66)
    res_g = check_interpret(
        global_paged_decode_int8_pallas,
        global_computation,
        global_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_g.passed, res_g.summary()
    print("\n[maxkernel local INT8]  " + res_l.summary())
    print("[maxkernel global INT8] " + res_g.summary())


# ---------------------------------------------------------------------------
# 3. INT8 KV vs Full BF16 Attention Accuracy (+ FP8_E4M3FN Comparison)
# ---------------------------------------------------------------------------
def test_int8_vs_bf16_attention_accuracy_and_fp8_comparison():
    """Compare INT8 KV Pallas decode vs full BF16 attention ref (cosine > 0.999) + FP8 check."""
    (
        q,
        r,
        rel_proj,
        k_bf16,
        v_bf16,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    ) = _make_decode_case_bf16_and_int8(EDGE_SEQ_LENS, max_pages=20, seed=777)
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)

    # Full BF16 references
    ref_bf16_local = rel_paged_decode_attention_ref(
        q, r, rel_proj, k_bf16, v_bf16, block_tables, seq_lens, gate, sinks,
        is_local=True, apply_sink=True,
    )
    ref_bf16_global = rel_paged_decode_attention_ref(
        q, r, rel_proj, k_bf16, v_bf16, block_tables, seq_lens, gate, sinks,
        is_local=False, apply_sink=True,
    )

    # Pallas INT8 kernels in interpret mode
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_i8_local = rel_paged_near_decode_int8_pallas(
                q,
                r,
                rel_proj_rev_pad,
                k_i8,
                k_scales,
                v_i8,
                v_scales,
                block_tables,
                seq_lens,
                gate,
                sinks,
                apply_sink=True,
            )
            got_i8_global = global_paged_decode_int8_pallas(
                q,
                r,
                rel_proj_rev_pad,
                k_i8,
                k_scales,
                v_i8,
                v_scales,
                block_tables,
                seq_lens,
                gate,
                sinks,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    for label, got, ref in [
        ("local_1024", got_i8_local, ref_bf16_local),
        ("global", got_i8_global, ref_bf16_global),
    ]:
        g_np = np.asarray(got, dtype=np.float32)
        r_np = np.asarray(ref, dtype=np.float32)
        diff = np.abs(g_np - r_np)
        cos = _cosine_similarity(g_np, r_np)
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        assert cos > 0.999, f"{label} INT8 vs BF16 cosine {cos:.6f} <= 0.999"
        print(
            f"\n[INT8 vs BF16 {label:10s}] cos={cos:.6f} | "
            f"max_abs={max_abs:.4e} | mean_abs={mean_abs:.4e}"
        )

    # Compare INT8 vs float8_e4m3fn KV reconstruction SNR on K cache slice
    sample = k_bf16[:16].astype(jnp.float32)
    sample_i8 = dequantize_kv_int8(k_i8[:16], k_scales[:16], v_i8[:16], v_scales[:16])[0]
    sample_fp8 = sample.astype(jnp.float8_e4m3fn).astype(jnp.float32)
    snr_i8 = float(10.0 * jnp.log10(jnp.sum(sample**2) / jnp.sum((sample - sample_i8) ** 2)))
    snr_fp8 = float(10.0 * jnp.log10(jnp.sum(sample**2) / jnp.sum((sample - sample_fp8) ** 2)))
    assert snr_i8 > snr_fp8 + 8.0, f"Expected INT8 SNR ({snr_i8:.2f} dB) >> FP8 ({snr_fp8:.2f} dB)"
    print(
        f"[KV SNR comparison] symmetric INT8={snr_i8:.2f} dB vs FP8_E4M3FN={snr_fp8:.2f} dB "
        f"(+{snr_i8 - snr_fp8:.2f} dB advantage for INT8 on v5p)"
    )

    # Also check realistic Inkling 2 Small K/V statistics:
    # K L2-clipped to 22.6274 (16*sqrt(2)) with channel outliers; V RMSNormed to RMS=1.0
    rng = np.random.default_rng(888)
    k_real = rng.normal(0.0, 1.0, size=(len(EDGE_SEQ_LENS) * 20, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM))
    k_real[..., :4] *= 5.0  # channel outliers typical of transformer keys
    k_norms = np.linalg.norm(k_real, axis=-1, keepdims=True)
    k_real = k_real * np.minimum(1.0, 22.627417 / np.maximum(k_norms, 1e-6))
    v_real = rng.normal(0.0, 1.0, size=(len(EDGE_SEQ_LENS) * 20, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM))
    v_real = v_real / np.sqrt(np.mean(v_real**2, axis=-1, keepdims=True) + 1e-6)
    k_real_bf16 = jnp.asarray(k_real, jnp.bfloat16)
    v_real_bf16 = jnp.asarray(v_real, jnp.bfloat16)
    kr_i8, kr_sc, vr_i8, vr_sc = quantize_kv_int8(k_real_bf16, v_real_bf16)

    ref_real_glob = rel_paged_decode_attention_ref(
        q, r, rel_proj, k_real_bf16, v_real_bf16, block_tables, seq_lens, gate, sinks,
        is_local=False, apply_sink=True,
    )
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_real_glob = global_paged_decode_int8_pallas(
                q, r, rel_proj_rev_pad, kr_i8, kr_sc, vr_i8, vr_sc, block_tables, seq_lens, gate, sinks
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    real_diff = np.abs(np.asarray(got_real_glob, dtype=np.float32) - np.asarray(ref_real_glob, dtype=np.float32))
    real_cos = _cosine_similarity(np.asarray(got_real_glob), np.asarray(ref_real_glob))
    assert real_cos > 0.999, f"Inkling-dist global INT8 vs BF16 cosine {real_cos:.6f} <= 0.999"
    print(
        f"[INT8 vs BF16 Inkling-dist global] cos={real_cos:.6f} | "
        f"max_abs={float(real_diff.max()):.4e} | mean_abs={float(real_diff.mean()):.4e}"
    )


# ---------------------------------------------------------------------------
# 4. Full TP=4 TPU v5p AOT Compilation & Roofline Speedup / KV Capacity
# ---------------------------------------------------------------------------
def test_aot_v5p_full_inkling2_small_int8_shapes_and_roofline():
    """AOT-compile local, far standalone, far fused, and global INT8 kernels on TPU v5p (B=32)."""
    b_sz = 32
    max_pages = 64
    num_pages = 2048
    far_tokens = 3072
    total_tokens = 4096

    q_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    r_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16)
    proj_rev_s = jax.ShapeDtypeStruct((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16)
    ki_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    ks_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    vi_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    vs_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    bt_s = jax.ShapeDtypeStruct((b_sz, max_pages), jnp.int32)
    sl_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
    out_near_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.float32)
    lse_near_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)
    gate_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    sinks_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)

    aot_local = check_aot(
        functools.partial(rel_paged_near_decode_int8_pallas, apply_sink=True),
        (q_s, r_s, proj_rev_s, ki_s, ks_s, vi_s, vs_s, bt_s, sl_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_local.generated_code_bytes > 0
    # Temp HBM holds only tiny GQA 6->8 wrapper padding (~852 KB), zero KV/scale copies
    assert aot_local.temp_bytes <= 1024 * 1024, f"Unexpected temp in local INT8: {aot_local.temp_bytes} B"

    aot_near_lse = check_aot(
        functools.partial(rel_paged_near_decode_int8_pallas, apply_sink=False),
        (q_s, r_s, proj_rev_s, ki_s, ks_s, vi_s, vs_s, bt_s, sl_s),
        target="v5p",
    )
    assert aot_near_lse.generated_code_bytes > 0
    assert aot_near_lse.temp_bytes <= 1200 * 1024

    aot_far = check_aot(
        far_paged_decode_int8_pallas,
        (q_s, ki_s, ks_s, vi_s, vs_s, bt_s, sl_s),
        target="v5p",
    )
    assert aot_far.generated_code_bytes > 0
    assert aot_far.temp_bytes <= 1024 * 1024

    def far_fused_fn(q_, ki_, ks_, vi_, vs_, bt_, sl_, on_, ln_, g_, s_):
        return far_paged_decode_int8_pallas(
            q_, ki_, ks_, vi_, vs_, bt_, sl_, out_near=on_, lse_near=ln_, gate=g_, sinks=s_
        )

    aot_far_fused = check_aot(
        far_fused_fn,
        (q_s, ki_s, ks_s, vi_s, vs_s, bt_s, sl_s, out_near_s, lse_near_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_far_fused.generated_code_bytes > 0
    assert aot_far_fused.temp_bytes <= 1280 * 1024

    aot_global = check_aot(
        global_paged_decode_int8_pallas,
        (q_s, r_s, proj_rev_s, ki_s, ks_s, vi_s, vs_s, bt_s, sl_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_global.generated_code_bytes > 0
    assert aot_global.temp_bytes <= 1024 * 1024

    # Verify zero HBM padding on INT8 KV + FP32 scale buffers in AOT argument_bytes!
    # 2048 pages * 2 KV heads * 128 tokens * 264 B (K+V int8 + K+V f32 scales) = 138,412,032 B
    expected_kv_hbm = num_pages * KV_HEADS_PER_CHIP * PAGE_SIZE * INT8_KV_BYTES_PER_HEAD_TOKEN
    bf16_kv_hbm = num_pages * KV_HEADS_PER_CHIP * PAGE_SIZE * BF16_KV_BYTES_PER_HEAD_TOKEN
    # aot_far args = expected_kv_hbm + q + bt + sl (all tiny < 200 KB)
    assert aot_far.argument_bytes - expected_kv_hbm < 256 * 1024, (
        f"Unexpected HBM padding on INT8 KV/scales: args={aot_far.argument_bytes}, "
        f"expected_kv={expected_kv_hbm}"
    )

    # Roofline comparison: BF16 vs INT8 on 1 TPU v5p chip (B=32, 12Q/2KV, 2765 GB/s HBM3)
    local_flops = b_sz * Q_HEADS_PER_CHIP * (4 * REL_EXTENT * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    local_bytes_bf16 = b_sz * KV_HEADS_PER_CHIP * REL_EXTENT * BF16_KV_BYTES_PER_HEAD_TOKEN
    local_bytes_int8 = b_sz * KV_HEADS_PER_CHIP * REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN
    roof_local_bf16 = roofline_report(local_flops, local_bytes_bf16, target="v5p")
    roof_local_int8 = roofline_report(local_flops, local_bytes_int8, target="v5p")

    far_flops = b_sz * Q_HEADS_PER_CHIP * (4 * far_tokens * HEAD_DIM)
    far_bytes_bf16 = b_sz * KV_HEADS_PER_CHIP * far_tokens * BF16_KV_BYTES_PER_HEAD_TOKEN
    far_bytes_int8 = b_sz * KV_HEADS_PER_CHIP * far_tokens * INT8_KV_BYTES_PER_HEAD_TOKEN
    roof_far_bf16 = roofline_report(far_flops, far_bytes_bf16, target="v5p")
    roof_far_int8 = roofline_report(far_flops, far_bytes_int8, target="v5p")

    glob_flops = b_sz * Q_HEADS_PER_CHIP * (4 * total_tokens * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    glob_bytes_bf16 = b_sz * KV_HEADS_PER_CHIP * total_tokens * BF16_KV_BYTES_PER_HEAD_TOKEN
    glob_bytes_int8 = b_sz * KV_HEADS_PER_CHIP * total_tokens * INT8_KV_BYTES_PER_HEAD_TOKEN
    roof_glob_bf16 = roofline_report(glob_flops, glob_bytes_bf16, target="v5p")
    roof_glob_int8 = roofline_report(glob_flops, glob_bytes_int8, target="v5p")

    mem_plan = plan_v5p4_memory(gate_up_bpw=3.5, down_bpw=5.0)
    bf16_cluster_gib = mem_plan.free_hbm_gib_cluster
    int8_equiv_cluster_gib = bf16_cluster_gib * INT8_KV_COMPRESSION_RATIO

    assert abs(roof_local_bf16.floor_us / roof_local_int8.floor_us - INT8_KV_COMPRESSION_RATIO) < 1e-3
    assert abs(roof_glob_bf16.floor_us / roof_glob_int8.floor_us - INT8_KV_COMPRESSION_RATIO) < 1e-3

    print("\n--- TPU v5p AOT Compilation (B=32, 12Q/2KV, D=128, 2048 pages) ---")
    print("[local INT8 sink]    " + aot_local.summary())
    print("[near INT8 lse]      " + aot_near_lse.summary())
    print("[far INT8 standalone]" + aot_far.summary())
    print("[far INT8 fused]     " + aot_far_fused.summary())
    print("[global INT8 full]   " + aot_global.summary())
    print(
        f"[KV HBM pool 2048p]  BF16={bf16_kv_hbm / 1e6:.2f} MB -> "
        f"INT8+scales={expected_kv_hbm / 1e6:.2f} MB ({INT8_KV_COMPRESSION_RATIO:.3f}x smaller)"
    )
    print("--- Roofline Speedup (1x TPU v5p, 2765 GB/s HBM3, B=32) ---")
    print(
        f"[local @1024]  BF16={roof_local_bf16.floor_us:.2f} us -> INT8={roof_local_int8.floor_us:.2f} us "
        f"({roof_local_bf16.floor_us / roof_local_int8.floor_us:.3f}x) | {roof_local_int8.summary()}"
    )
    print(
        f"[far   @3072]  BF16={roof_far_bf16.floor_us:.2f} us -> INT8={roof_far_int8.floor_us:.2f} us "
        f"({roof_far_bf16.floor_us / roof_far_int8.floor_us:.3f}x) | {roof_far_int8.summary()}"
    )
    print(
        f"[global @4096] BF16={roof_glob_bf16.floor_us:.2f} us -> INT8={roof_glob_int8.floor_us:.2f} us "
        f"({roof_glob_bf16.floor_us / roof_glob_int8.floor_us:.3f}x) | {roof_glob_int8.summary()}"
    )
    print(
        f"[4-chip v5p-8 KV capacity] BF16={bf16_cluster_gib:.1f} GiB -> "
        f"INT8 effective={int8_equiv_cluster_gib:.1f} GiB ({INT8_KV_COMPRESSION_RATIO:.3f}x)"
    )


def test_aot_v5p_fp8_e4m3fn_feasibility_probe():
    """Verify float8_e4m3fn compiles on v5p AOT too, confirming why INT8 is chosen instead."""

    def _fp8_probe_kernel(q_ref, k_hbm, out_ref, k_vmem, k_sem):
        pltpu.make_async_copy(k_hbm.at[0, 0, :, :], k_vmem.at[0], k_sem.at[0]).start()
        pltpu.make_async_copy(k_hbm.at[0, 0, :, :], k_vmem.at[0], k_sem.at[0]).wait()
        s = jax.lax.dot_general(
            q_ref[...],
            k_vmem[0].astype(jnp.bfloat16),
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        out_ref[...] = s.astype(jnp.bfloat16)

    def _run_fp8(q, k_fp8):
        return pl.pallas_call(
            _fp8_probe_kernel,
            out_shape=jax.ShapeDtypeStruct((8, 128), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(1,),
                in_specs=[
                    pl.BlockSpec((8, 128), lambda _: (0, 0)),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec((8, 128), lambda _: (0, 0)),
                scratch_shapes=[
                    pltpu.VMEM((2, 128, 128), jnp.float8_e4m3fn),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(q, k_fp8)

    aot_fp8 = check_aot(
        _run_fp8,
        (
            jax.ShapeDtypeStruct((8, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((16, 2, 128, 128), jnp.float8_e4m3fn),
        ),
        target="v5p",
    )
    assert aot_fp8.generated_code_bytes > 0
    print("\n[fp8_e4m3fn v5p probe] " + aot_fp8.summary())
