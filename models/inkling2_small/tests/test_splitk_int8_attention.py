"""$0 verification tests for 291K+ INT8 Split-K Global Decode & O(1) SWA Ring Decode on TPU v5p."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.splitk_int8_attention import (
    ALLOWED_NUM_SPLITS_LONG_CTX,
    RING_PAGES,
    choose_num_splits_long_ctx,
    far_paged_decode_splitk_int8_pallas,
    global_splitk_paged_decode_int8_pallas,
    rel_paged_near_ring_decode_int8_pallas,
    scatter_swa_ring_kv_int8,
    splitk_merge_gate_sink_pallas,
)
from models.inkling2_small.ref.kv_int8_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_COMPRESSION_RATIO,
    dequantize_kv_int8,
    global_paged_decode_int8_ref,
    quantize_kv_int8,
)
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    apply_gate_sink,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.ref.splitk_int8_attention import (
    computation,
    far_paged_decode_splitk_int8_ref,
    get_inputs,
    get_swa_ring_inputs,
    global_splitk_paged_decode_int8_ref,
    rel_paged_near_ring_decode_int8_ref,
    swa_ring_computation,
)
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

MIXED_SEQ_LENS = [1, 512, 1024, 1025, 1153, 1600, 2300, 4096]
SWA_RING_SEQ_LENS = [1, 73, 128, 1024, 1025, 1152, 1153, 291000]


def _make_int8_decode_case(
    seq_lens_list: list[int],
    max_pages: int = 32,
    seed: int = 42,
    poison_unused_scales: bool = True,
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
        ks_np = np.asarray(k_scales).copy()
        vs_np = np.asarray(v_scales).copy()
        for b, sl in enumerate(seq_lens_list):
            for p_idx in range(max_pages):
                phys = block_tables_np[b, p_idx]
                start_tok = p_idx * PAGE_SIZE
                if start_tok >= sl:
                    ks_np[phys, :, :] = np.nan
                    vs_np[phys, :, :] = np.nan
                elif start_tok + PAGE_SIZE > sl:
                    off = sl - start_tok
                    ks_np[phys, :, off:] = np.nan
                    vs_np[phys, :, off:] = np.nan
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
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    )


def _flat_unrolled_window_attention_ref(
    q_b: jax.Array,             # (H_q, D) bf16
    r_b: jax.Array,             # (H_q, d_rel) bf16
    rel_proj: jax.Array,        # (d_rel, 1024) bf16
    k_win_f32: jax.Array,       # (W, H_kv, D) f32, ordered chronologically [window_start .. q_pos]
    v_win_f32: jax.Array,       # (W, H_kv, D) f32
    gate_b: jax.Array,          # (H_q, D) bf16
    sinks_b: jax.Array,         # (H_q,) f32
    *,
    apply_sink: bool = True,
):
    """Independent flat unrolled FP32 reference over the exact active window (zero ring math!)."""
    h_q, d = q_b.shape
    w_len, h_kv, _ = k_win_f32.shape
    gqa = h_q // h_kv
    sm_scale = 1.0 / math.sqrt(d)

    k_rep = jnp.repeat(k_win_f32, gqa, axis=1)  # (W, H_q, D)
    v_rep = jnp.repeat(v_win_f32, gqa, axis=1)  # (W, H_q, D)
    logits = jnp.einsum("hd,shd->hs", q_b.astype(jnp.float32), k_rep) * sm_scale

    # Token i in [0 .. W-1] is at distance (W - 1 - i) from the decode query token
    dists = jnp.arange(w_len - 1, -1, -1, dtype=jnp.int32)
    bias_table = jnp.dot(r_b.astype(jnp.float32), rel_proj.astype(jnp.float32))  # (H_q, 1024)
    logits = logits + bias_table[:, dists]

    m = jnp.max(logits, axis=-1)
    exp_l = jnp.exp(logits - m[:, None])
    denom = jnp.sum(exp_l, axis=-1)
    lse = m + jnp.log(denom)
    probs = exp_l / denom[:, None]
    out_f32 = jnp.einsum("hs,shd->hd", probs, v_rep)

    if apply_sink:
        return apply_gate_sink(
            out_f32[None, ...], gate_b[None, ...], lse[None, ...], sinks_b[None, ...]
        )[0]
    return out_f32, lse


# ---------------------------------------------------------------------------
# 1. Long-Context Split-K Heuristic (`choose_num_splits_long_ctx`)
# ---------------------------------------------------------------------------
def test_choose_num_splits_long_ctx_heuristic_v5p():
    """Verify Split-K heuristic extends cleanly up to S=32 for 291K-512K contexts on v5p."""
    # Short contexts must never over-split
    for b in (1, 2, 4, 8, 16, 32):
        for ctx in (1, 512, 1024, 4096, 8192):
            s = choose_num_splits_long_ctx(b, ctx, h_kv=KV_HEADS_PER_CHIP)
            assert s == 1, f"Over-split at B={b}, ctx={ctx}: got {s}"

    # B=1 scaling through 16K -> 512K (reaches S=32 at 262K-512K incl. 291K!)
    assert choose_num_splits_long_ctx(1, 16384, h_kv=2) == 2
    assert choose_num_splits_long_ctx(1, 32768, h_kv=2) == 4
    assert choose_num_splits_long_ctx(1, 65536, h_kv=2) == 8
    assert choose_num_splits_long_ctx(1, 131072, h_kv=2) == 16
    assert choose_num_splits_long_ctx(1, 291000, h_kv=2) == 32
    assert choose_num_splits_long_ctx(1, 294912, h_kv=2) == 32
    assert choose_num_splits_long_ctx(1, 524288, h_kv=2) == 32

    # 291K-512K batch scaling targets 64 parallel programs (32 per v5p TensorCore)
    assert choose_num_splits_long_ctx(2, 294912, h_kv=2) == 16
    assert choose_num_splits_long_ctx(4, 294912, h_kv=2) == 8
    assert choose_num_splits_long_ctx(8, 294912, h_kv=2) == 4
    assert choose_num_splits_long_ctx(16, 294912, h_kv=2) == 2
    assert choose_num_splits_long_ctx(16, 524288, h_kv=2) == 2
    assert choose_num_splits_long_ctx(32, 294912, h_kv=2) == 1
    assert choose_num_splits_long_ctx(64, 524288, h_kv=2) == 1

    for b in (1, 2, 3, 4, 6, 8, 12, 16, 32, 64):
        for ctx in (100, 1024, 8192, 32768, 131072, 291000, 294912, 524288):
            s = choose_num_splits_long_ctx(b, ctx, h_kv=2)
            assert s in ALLOWED_NUM_SPLITS_LONG_CTX


# ---------------------------------------------------------------------------
# 2. Standalone INT8 Split-K Far Paged Decode Interpret Parity (NaN-Poisoned)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_splits", [1, 2, 4, 8], ids=["s1", "s2", "s4", "s8"])
def test_far_paged_decode_splitk_int8_interpret_parity(num_splits: int):
    """Verify public + packed INT8 Split-K far decode with NaN-poisoned unused scales."""
    (
        q,
        _r,
        _rel_proj,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        seq_lens,
        _gate,
        _sinks,
    ) = _make_int8_decode_case(
        MIXED_SEQ_LENS, max_pages=32, seed=100 + num_splits, poison_unused_scales=True
    )

    ref_out, ref_lse = far_paged_decode_splitk_int8_ref(
        q, k_i8, k_scales, v_i8, v_scales, block_tables, seq_lens, num_splits=num_splits
    )

    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out, got_lse = far_paged_decode_splitk_int8_pallas(
                q,
                k_i8,
                k_scales,
                v_i8,
                v_scales,
                block_tables,
                seq_lens,
                num_splits=num_splits,
                return_packed=False,
            )
            got_out_p, got_lse_p = far_paged_decode_splitk_int8_pallas(
                q,
                k_i8,
                k_scales,
                v_i8,
                v_scales,
                block_tables,
                seq_lens,
                num_splits=num_splits,
                return_packed=True,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    # Packed shape check & bit-exact consistency with public unpacked output
    b_sz = len(MIXED_SEQ_LENS)
    gqa = Q_HEADS_PER_CHIP // KV_HEADS_PER_CHIP
    assert got_out_p.shape == (b_sz, KV_HEADS_PER_CHIP, num_splits, 8, HEAD_DIM)
    assert got_lse_p.shape == (b_sz, KV_HEADS_PER_CHIP, num_splits, 8, HEAD_DIM)
    unpacked_out = jnp.transpose(got_out_p[:, :, :, :gqa, :], (0, 1, 3, 2, 4)).reshape(
        b_sz, Q_HEADS_PER_CHIP, num_splits, HEAD_DIM
    )
    unpacked_lse = jnp.transpose(got_lse_p[:, :, :, :gqa, 0], (0, 1, 3, 2)).reshape(
        b_sz, Q_HEADS_PER_CHIP, num_splits
    )
    assert np.array_equal(np.asarray(got_out), np.asarray(unpacked_out))
    assert np.array_equal(np.asarray(got_lse), np.asarray(unpacked_lse))

    got_out_np = np.asarray(got_out, dtype=np.float32)
    ref_out_np = np.asarray(ref_out, dtype=np.float32)
    got_lse_np = np.asarray(got_lse, dtype=np.float32)
    ref_lse_np = np.asarray(ref_lse, dtype=np.float32)

    assert not np.any(np.isnan(got_out_np)), "NaN leaked into INT8 Split-K out_part!"
    assert not np.any(np.isnan(got_lse_np)), "NaN leaked into INT8 Split-K lse_part!"

    empty_mask = np.isneginf(ref_lse_np)
    assert np.any(empty_mask), "Expected empty splits in mixed seq_lens test"
    assert np.all(np.isneginf(got_lse_np[empty_mask]))
    assert np.all(got_out_np[empty_mask] == 0.0)

    active_mask = ~empty_mask
    assert np.any(active_mask), "Expected active splits in mixed seq_lens test"
    out_diff = np.abs(got_out_np[active_mask] - ref_out_np[active_mask])
    lse_diff = np.abs(got_lse_np[active_mask] - ref_lse_np[active_mask])
    assert np.allclose(got_out_np[active_mask], ref_out_np[active_mask], rtol=2e-2, atol=2e-2)
    assert np.allclose(got_lse_np[active_mask], ref_lse_np[active_mask], rtol=2e-2, atol=2e-2)
    print(
        f"\n[far_splitk_int8 S={num_splits}] PASS | active={int(active_mask.sum())}, "
        f"empty={int(empty_mask.sum())} | "
        f"out max_abs={out_diff.max():.3e}, lse max_abs={lse_diff.max():.3e}"
    )


# ---------------------------------------------------------------------------
# 3. End-to-End Global INT8 Split-K Decode Parity vs Monolithic Reference
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_splits", [1, 2, 4, 8], ids=["s1", "s2", "s4", "s8"])
def test_global_splitk_paged_decode_int8_interpret_parity(num_splits: int):
    """Verify full global_splitk_paged_decode_int8_pallas vs monolithic global INT8 ref."""
    (
        q,
        r,
        rel_proj,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    ) = _make_int8_decode_case(
        MIXED_SEQ_LENS, max_pages=32, seed=300 + num_splits, poison_unused_scales=True
    )
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)

    ref_dense = global_paged_decode_int8_ref(
        q, r, rel_proj, k_i8, k_scales, v_i8, v_scales, block_tables, seq_lens, gate, sinks
    )
    ref_splitk = global_splitk_paged_decode_int8_ref(
        q,
        r,
        rel_proj,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
        num_splits=num_splits,
    )
    ref_diff = np.abs(
        np.asarray(ref_dense, dtype=np.float32) - np.asarray(ref_splitk, dtype=np.float32)
    )
    assert np.allclose(
        np.asarray(ref_dense, dtype=np.float32),
        np.asarray(ref_splitk, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
    ), f"Split-K INT8 ref diverged from dense INT8 ref: max_abs={ref_diff.max():.3e}"

    def pallas_global_splitk(q_, r_, proj_rev_, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_):
        return global_splitk_paged_decode_int8_pallas(
            q_, r_, proj_rev_, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_, num_splits=num_splits
        )

    def ref_global_dense(q_, r_, _proj_rev, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_):
        return global_paged_decode_int8_ref(
            q_, r_, rel_proj, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_
        )

    res = check_interpret(
        pallas_global_splitk,
        ref_global_dense,
        (q, r, rel_proj_rev_pad, k_i8, k_scales, v_i8, v_scales, block_tables, seq_lens, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(
        f"\n[global_splitk_int8 S={num_splits}] "
        + res.summary()
        + f" (ref_vs_dense max_abs={ref_diff.max():.3e})"
    )


def test_global_splitk_int8_raw_rel_proj_auto_splits_and_maxkernel_entrypoints():
    """Verify raw (16, 1024) rel_proj, auto num_splits=None, and /maxkernel entrypoints."""
    inputs = get_inputs(batch_size=1, max_pages=24, seed=77)
    res_g = check_interpret(
        global_splitk_paged_decode_int8_pallas,
        computation,
        inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_g.passed, res_g.summary()

    swa_inputs = get_swa_ring_inputs(batch_size=4, ring_pages=RING_PAGES, seed=88)
    res_s = check_interpret(
        functools.partial(rel_paged_near_ring_decode_int8_pallas, apply_sink=True),
        swa_ring_computation,
        swa_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_s.passed, res_s.summary()
    print("\n[maxkernel global_splitk_int8] " + res_g.summary())
    print("[maxkernel swa_ring_int8]      " + res_s.summary())


# ---------------------------------------------------------------------------
# 4. O(1)-Memory SWA Ring-Buffer INT8 Scatter + Decode Parity up to seq_len=291,000!
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ring_pages", [9, 12, 16], ids=["ring9", "ring12", "ring16"])
def test_swa_ring_scatter_and_decode_int8_interpret_parity_291k(ring_pages: int):
    """Verify O(1) SWA ring scatter + decode at [1, 73, 128, 1024, 1025, 1152, 1153, 291000].

    Tests BOTH:
      (A) Completely NaN-poisoned unused/outside-window ring slots (zero NaN leakage).
      (B) Live streaming wrap-around at seq_len=291,000 with non-zero stale KV sitting in
          older wrapped slots of the same physical ring pages (zero stale-token leakage).
      (C) Exact parity against BOTH `rel_paged_near_ring_decode_int8_ref` AND a completely
          independent flat unrolled reference over the exact active window tokens.
    """
    rng = np.random.default_rng(500 + ring_pages)
    b_sz = len(SWA_RING_SEQ_LENS)
    num_pages = b_sz * ring_pages

    q = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    r = jnp.asarray(rng.normal(0, 0.3, size=(b_sz, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16)
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)
    gate = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)

    swa_block_tables_np = rng.permutation(num_pages).astype(np.int32).reshape(b_sz, ring_pages)
    swa_block_tables = jnp.asarray(swa_block_tables_np, jnp.int32)
    seq_lens = jnp.asarray(SWA_RING_SEQ_LENS, jnp.int32)

    # Start with random int8 payload AND 100% NaN-poisoned scales in every slot!
    k_cache_np = rng.integers(-127, 128, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), dtype=np.int8)
    v_cache_np = rng.integers(-127, 128, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), dtype=np.int8)
    k_scales_np = np.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)
    v_scales_np = np.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)

    # Generate exact chronological logical window tokens [window_start .. q_pos] for each seq,
    # quantize them, and populate the ring buffer (leaving ALL outside-window slots NaN!).
    unrolled_k_f32: list[jax.Array] = []
    unrolled_v_f32: list[jax.Array] = []
    last_k_bf16 = []
    last_v_bf16 = []

    for b, sl in enumerate(SWA_RING_SEQ_LENS):
        q_pos = sl - 1
        win_start = max(0, q_pos - (REL_EXTENT - 1))
        win_len = q_pos - win_start + 1  # min(sl, 1024)

        k_win_bf16 = jnp.asarray(
            rng.normal(0, 0.5, size=(win_len, KV_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
        )
        v_win_bf16 = jnp.asarray(
            rng.normal(0, 0.5, size=(win_len, KV_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
        )
        # Transpose to (H_kv, W, D) for per-token quantize, then back to (W, H_kv, D)
        kw_i8, kw_sc, vw_i8, vw_sc = quantize_kv_int8(k_win_bf16, v_win_bf16)
        kw_f32, vw_f32 = dequantize_kv_int8(kw_i8, kw_sc, vw_i8, vw_sc)
        unrolled_k_f32.append(kw_f32)
        unrolled_v_f32.append(vw_f32)
        last_k_bf16.append(k_win_bf16[-1])
        last_v_bf16.append(v_win_bf16[-1])

        # Write tokens [win_start .. q_pos - 1] into ring slots (leave final token q_pos
        # to be written by `scatter_swa_ring_kv_int8` right below!)
        kw_i8_np = np.asarray(kw_i8)
        kw_sc_np = np.asarray(kw_sc)
        vw_i8_np = np.asarray(vw_i8)
        vw_sc_np = np.asarray(vw_sc)
        for i in range(win_len - 1):
            pos = win_start + i
            ring_slot = (pos // PAGE_SIZE) % ring_pages
            phys = swa_block_tables_np[b, ring_slot]
            off = pos % PAGE_SIZE
            k_cache_np[phys, :, off, :] = kw_i8_np[i]
            k_scales_np[phys, :, off] = kw_sc_np[i]
            v_cache_np[phys, :, off, :] = vw_i8_np[i]
            v_scales_np[phys, :, off] = vw_sc_np[i]

    k_cache_i8 = jnp.asarray(k_cache_np, jnp.int8)
    k_scales = jnp.asarray(k_scales_np, jnp.float32)
    v_cache_i8 = jnp.asarray(v_cache_np, jnp.int8)
    v_scales = jnp.asarray(v_scales_np, jnp.float32)

    # Scatter the current decode token at positions = seq_lens - 1 (incl. pos = 290,999!)
    k_new_bf16 = jnp.stack(last_k_bf16, axis=0)  # (B, H_kv, D) bf16
    v_new_bf16 = jnp.stack(last_v_bf16, axis=0)
    positions = seq_lens - 1
    k_cache_i8, k_scales, v_cache_i8, v_scales = scatter_swa_ring_kv_int8(
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        k_new_bf16,
        v_new_bf16,
        swa_block_tables,
        positions,
    )

    # Verify pre-quantized scatter path matches inline-quantize path bit-for-bit
    kn_i8, kn_sc, vn_i8, vn_sc = quantize_kv_int8(k_new_bf16, v_new_bf16)
    kc_b, ks_b, vc_b, vs_b = scatter_swa_ring_kv_int8(
        jnp.asarray(k_cache_np, jnp.int8),
        jnp.asarray(k_scales_np, jnp.float32),
        jnp.asarray(v_cache_np, jnp.int8),
        jnp.asarray(v_scales_np, jnp.float32),
        kn_i8,
        vn_i8,
        swa_block_tables,
        positions,
        k_new_scale=kn_sc,
        v_new_scale=vn_sc,
    )
    assert np.array_equal(np.asarray(k_cache_i8), np.asarray(kc_b))
    assert np.array_equal(np.asarray(v_cache_i8), np.asarray(vc_b))
    assert np.array_equal(np.asarray(k_scales), np.asarray(ks_b), equal_nan=True)
    assert np.array_equal(np.asarray(v_scales), np.asarray(vs_b), equal_nan=True)

    # Independent unrolled ground truth over ONLY the active logical window tokens
    unrolled_sink_ref = jnp.stack(
        [
            _flat_unrolled_window_attention_ref(
                q[b], r[b], rel_proj, unrolled_k_f32[b], unrolled_v_f32[b], gate[b], sinks[b],
                apply_sink=True,
            )
            for b in range(b_sz)
        ],
        axis=0,
    )
    unrolled_lse_pairs = [
        _flat_unrolled_window_attention_ref(
            q[b], r[b], rel_proj, unrolled_k_f32[b], unrolled_v_f32[b], gate[b], sinks[b],
            apply_sink=False,
        )
        for b in range(b_sz)
    ]
    unrolled_out_ref = jnp.stack([p[0] for p in unrolled_lse_pairs], axis=0)
    unrolled_lse_ref = jnp.stack([p[1] for p in unrolled_lse_pairs], axis=0)

    # (A) Verify Pallas SWA Ring Decode (apply_sink=True) vs BOTH ring ref AND unrolled ref!
    res_ring = check_interpret(
        functools.partial(rel_paged_near_ring_decode_int8_pallas, apply_sink=True),
        functools.partial(rel_paged_near_ring_decode_int8_ref, apply_sink=True),
        (q, r, rel_proj, k_cache_i8, k_scales, v_cache_i8, v_scales, swa_block_tables, seq_lens, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_ring.passed, res_ring.summary()

    res_unrolled = check_interpret(
        functools.partial(rel_paged_near_ring_decode_int8_pallas, apply_sink=True),
        lambda *_: unrolled_sink_ref,
        (q, r, rel_proj_rev_pad, k_cache_i8, k_scales, v_cache_i8, v_scales, swa_block_tables, seq_lens, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_unrolled.passed, res_unrolled.summary()

    # Also verify apply_sink=False (out_near_f32, lse_near_f32) vs unrolled ref
    res_lse = check_interpret(
        functools.partial(rel_paged_near_ring_decode_int8_pallas, apply_sink=False),
        lambda *_: (unrolled_out_ref, unrolled_lse_ref),
        (q, r, rel_proj_rev_pad, k_cache_i8, k_scales, v_cache_i8, v_scales, swa_block_tables, seq_lens),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_lse.passed, res_lse.summary()

    # (B) Live streaming wrap-around stress test at seq_len=291,000: overwrite ALL previously
    # NaN outside-window slots with huge finite stale KV (10x magnitude!) from older pages,
    # proving stale wrapped tokens in the same physical ring page NEVER contaminate attention!
    if ring_pages == RING_PAGES:
        k_stale_np = np.asarray(k_cache_i8).copy()
        v_stale_np = np.asarray(v_cache_i8).copy()
        ks_stale_np = np.asarray(k_scales).copy()
        vs_stale_np = np.asarray(v_scales).copy()
        nan_mask = np.isnan(ks_stale_np)
        ks_stale_np[nan_mask] = 5.0
        vs_stale_np[nan_mask] = 5.0
        # Inject large positive stale keys/values in all masked slots
        k_stale_np = np.where(nan_mask[..., None], np.int8(120), k_stale_np)
        v_stale_np = np.where(nan_mask[..., None], np.int8(120), v_stale_np)

        res_stale = check_interpret(
            functools.partial(rel_paged_near_ring_decode_int8_pallas, apply_sink=True),
            lambda *_: unrolled_sink_ref,
            (
                q,
                r,
                rel_proj_rev_pad,
                jnp.asarray(k_stale_np, jnp.int8),
                jnp.asarray(ks_stale_np, jnp.float32),
                jnp.asarray(v_stale_np, jnp.int8),
                jnp.asarray(vs_stale_np, jnp.float32),
                swa_block_tables,
                seq_lens,
                gate,
                sinks,
            ),
            rtol=2e-2,
            atol=2e-2,
            detect_races=True,
            out_of_bounds_reads="raise",
        )
        assert res_stale.passed, res_stale.summary()

        # Verify exact O(1) memory math across all 40 Inkling 2 Small SWA layers!
        swa_bytes_per_seq_chip = (
            len(LOCAL_LAYER_IDS) * RING_PAGES * PAGE_SIZE * KV_HEADS_PER_CHIP * INT8_KV_BYTES_PER_HEAD_TOKEN
        )
        assert swa_bytes_per_seq_chip == 24_330_240
        print(
            f"\n[SWA ring=9 stale-wraparound @291K] {res_stale.summary()} | "
            f"O(1) 40-layer SWA KV/chip/seq = {swa_bytes_per_seq_chip / 1e6:.2f} MB"
        )

    print(
        f"\n[SWA ring={ring_pages:2d} NaN-poisoned @291K] vs_unrolled: {res_unrolled.summary()} | "
        f"lse_mode: {res_lse.summary()}"
    )


# ---------------------------------------------------------------------------
# 5. Real Mosaic TPU v5p AOT Compilation at 291K-512K Shapes + SMEM + Roofline
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("b_sz", "ctx_len", "max_pages", "num_splits", "expect_auto_match"),
    [
        (1, 294_912, 2560, 16, False),   # Explicit S=16 check requested at 291K+ (2560p)
        (1, 294_912, 2560, 32, True),    # Auto S=32 at B=1, 291K+ (64 parallel programs)
        (4, 294_912, 2560, 8, True),     # Auto S=8  at B=4, 291K+ (64 parallel programs)
        (16, 294_912, 2560, 2, True),    # Auto S=2  at B=16, 291K+ (64 parallel programs)
        (16, 524_288, 4096, 2, True),    # Auto S=2  at B=16, 512K  (64 parallel programs)
        (64, 524_288, 4096, 1, True),    # SMEM stress: 64*4096*4B = 1 MiB would OOM full-SMEM!
    ],
    ids=[
        "B1_291K_2560p_S16",
        "B1_291K_2560p_S32",
        "B4_291K_2560p_S8",
        "B16_291K_2560p_S2",
        "B16_512K_4096p_S2",
        "B64_512K_4096p_S1_SMEM_stress",
    ],
)
def test_aot_v5p_291k_512k_splitk_int8_smem_and_roofline(
    b_sz: int,
    ctx_len: int,
    max_pages: int,
    num_splits: int,
    expect_auto_match: bool,
):
    """Verify real Mosaic v5p AOT at 291K-512K shapes (zero SMEM overflow) & v5p roofline."""
    if expect_auto_match:
        assert choose_num_splits_long_ctx(b_sz, ctx_len, h_kv=KV_HEADS_PER_CHIP) == num_splits

    # Pool size matching real per-chip KV allocation (fits HBM3 for B=1..16; symbolic pool for B=64)
    num_pages = min(b_sz * max_pages, 65_536)

    q_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    r_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16)
    proj_rev_s = jax.ShapeDtypeStruct((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16)
    ki_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    ks_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    vi_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    vs_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    bt_s = jax.ShapeDtypeStruct((b_sz, max_pages), jnp.int32)
    sl_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
    gate_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    sinks_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)

    # 1. Split-K Far INT8 (packed native 4096 B tiles)
    far_packed_fn = functools.partial(
        far_paged_decode_splitk_int8_pallas, num_splits=num_splits, return_packed=True
    )
    aot_far_packed = check_aot(
        far_packed_fn, (q_s, ki_s, ks_s, vi_s, vs_s, bt_s, sl_s), target="v5p"
    )
    assert aot_far_packed.generated_code_bytes > 0

    # 2. Split-K Far INT8 (public unpacked API)
    far_public_fn = functools.partial(
        far_paged_decode_splitk_int8_pallas, num_splits=num_splits, return_packed=False
    )
    aot_far_public = check_aot(
        far_public_fn, (q_s, ki_s, ks_s, vi_s, vs_s, bt_s, sl_s), target="v5p"
    )
    assert aot_far_public.generated_code_bytes > 0

    # 3. Existing packed Split-K Merge + Gate Sink (MUST have temp = 0 B!)
    tile_f32_s = jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, 8, HEAD_DIM), jnp.float32)
    tile_bf16_s = jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, 8, HEAD_DIM), jnp.bfloat16)
    parts_f32_s = jax.ShapeDtypeStruct(
        (b_sz, KV_HEADS_PER_CHIP, num_splits, 8, HEAD_DIM), jnp.float32
    )
    aot_merge = check_aot(
        functools.partial(splitk_merge_gate_sink_pallas, return_packed=True),
        (tile_f32_s, tile_f32_s, parts_f32_s, parts_f32_s, tile_bf16_s, tile_f32_s),
        target="v5p",
    )
    assert aot_merge.generated_code_bytes > 0
    assert aot_merge.temp_bytes == 0, f"Expected 0 B temp in packed merge, got {aot_merge.temp_bytes}"

    # 4. End-to-End 3-Kernel Global INT8 Split-K Decode
    global_fn = functools.partial(global_splitk_paged_decode_int8_pallas, num_splits=num_splits)
    aot_global = check_aot(
        global_fn,
        (q_s, r_s, proj_rev_s, ki_s, ks_s, vi_s, vs_s, bt_s, sl_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_global.generated_code_bytes > 0

    # Per-chip SMEM usage is strictly O(max_pages): 1 row = max_pages * 4 B + seq_lens (B * 4 B)
    smem_bt_row_kb = (max_pages * 4 + b_sz * 4) / 1024.0
    full_bt_kb = (b_sz * max_pages * 4) / 1024.0

    # TPU v5p Roofline (INT8+scales vs BF16) at ctx_len
    total_kv_int8 = b_sz * KV_HEADS_PER_CHIP * ctx_len * INT8_KV_BYTES_PER_HEAD_TOKEN
    total_kv_bf16 = b_sz * KV_HEADS_PER_CHIP * ctx_len * BF16_KV_BYTES_PER_HEAD_TOKEN
    partial_rw_bytes = 2 * b_sz * KV_HEADS_PER_CHIP * num_splits * (8 * HEAD_DIM * 4) * 2
    bt_row_bytes = b_sz * KV_HEADS_PER_CHIP * (num_splits + 1) * (max_pages * 4)
    global_flops = b_sz * Q_HEADS_PER_CHIP * (4 * ctx_len * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    roof_int8 = roofline_report(
        global_flops, total_kv_int8 + partial_rw_bytes + bt_row_bytes, target="v5p"
    )
    roof_bf16 = roofline_report(global_flops, total_kv_bf16 + partial_rw_bytes, target="v5p")
    eight_layer_int8_ms = (len(GLOBAL_LAYER_IDS) * roof_int8.floor_us) / 1000.0
    eight_layer_bf16_ms = (len(GLOBAL_LAYER_IDS) * roof_bf16.floor_us) / 1000.0

    print(
        f"\n=== TPU v5p 291K+ INT8 Split-K AOT: B={b_sz}, ctx={ctx_len} ({max_pages}p), S={num_splits} ==="
    )
    print(f"  SMEM per program:    {smem_bt_row_kb:.1f} KiB (vs {full_bt_kb:.1f} KiB full block_tables)")
    print(f"  far_splitk (packed): {aot_far_packed.summary()}")
    print(f"  far_splitk (public): {aot_far_public.summary()}")
    print(f"  merge_gate_sink:     {aot_merge.summary()}")
    print(f"  global_splitk (e2e): {aot_global.summary()}")
    print(
        f"  1 global layer v5p:  INT8={roof_int8.floor_us:.2f} us vs BF16={roof_bf16.floor_us:.2f} us "
        f"({roof_bf16.floor_us / roof_int8.floor_us:.3f}x)"
    )
    print(
        f"  8 global layers v5p: INT8={eight_layer_int8_ms:.3f} ms vs BF16={eight_layer_bf16_ms:.3f} ms "
        f"| {roof_int8.summary()}"
    )


def test_291k_claude_code_full_48layer_roofline_and_hbm3_budget():
    """Report exact 291,000-token Claude Code 48-layer v5p roofline & 4-chip HBM3 KV budget."""
    ctx_291k = 291_000
    mem_plan = plan_v5p4_memory(gate_up_bpw=3.5, down_bpw=4.5)
    print(f"\n=== Inkling 2 Small 291,000-Token Claude Code Session on 4x TPU v5p (v5p-8) ===")
    print(mem_plan.summary())

    for b_sz in (1, 4, 16):
        s = choose_num_splits_long_ctx(b_sz, ctx_291k, h_kv=KV_HEADS_PER_CHIP)
        # Global layer (8 layers)
        glob_kv_int8 = b_sz * KV_HEADS_PER_CHIP * ctx_291k * INT8_KV_BYTES_PER_HEAD_TOKEN
        glob_kv_bf16 = b_sz * KV_HEADS_PER_CHIP * ctx_291k * BF16_KV_BYTES_PER_HEAD_TOKEN
        partial_rw = 2 * b_sz * KV_HEADS_PER_CHIP * s * (8 * HEAD_DIM * 4) * 2
        glob_flops = b_sz * Q_HEADS_PER_CHIP * (4 * ctx_291k * HEAD_DIM + 2 * D_REL * REL_EXTENT)
        roof_g_int8 = roofline_report(glob_flops, glob_kv_int8 + partial_rw, target="v5p")
        roof_g_bf16 = roofline_report(glob_flops, glob_kv_bf16 + partial_rw, target="v5p")

        # SWA Ring layer (40 layers, O(1) 9-page ring buffer = 1,024 active tokens read)
        swa_read_int8 = b_sz * KV_HEADS_PER_CHIP * REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN
        swa_flops = b_sz * Q_HEADS_PER_CHIP * (4 * REL_EXTENT * HEAD_DIM + 2 * D_REL * REL_EXTENT)
        roof_swa = roofline_report(swa_flops, swa_read_int8, target="v5p")

        glob_8_ms = len(GLOBAL_LAYER_IDS) * roof_g_int8.floor_us / 1000.0
        glob_8_bf16_ms = len(GLOBAL_LAYER_IDS) * roof_g_bf16.floor_us / 1000.0
        swa_40_ms = len(LOCAL_LAYER_IDS) * roof_swa.floor_us / 1000.0
        total_48_ms = glob_8_ms + swa_40_ms

        # HBM3 KV footprint per chip (8 global layers + 40 O(1) SWA ring layers)
        glob_pages = (ctx_291k + PAGE_SIZE - 1) // PAGE_SIZE  # 2,274 pages
        glob_hbm_bytes = (
            len(GLOBAL_LAYER_IDS) * b_sz * glob_pages * PAGE_SIZE * KV_HEADS_PER_CHIP * INT8_KV_BYTES_PER_HEAD_TOKEN
        )
        swa_hbm_bytes = (
            len(LOCAL_LAYER_IDS) * b_sz * RING_PAGES * PAGE_SIZE * KV_HEADS_PER_CHIP * INT8_KV_BYTES_PER_HEAD_TOKEN
        )
        swa_no_ring_bytes = (
            len(LOCAL_LAYER_IDS) * b_sz * glob_pages * PAGE_SIZE * KV_HEADS_PER_CHIP * INT8_KV_BYTES_PER_HEAD_TOKEN
        )
        total_kv_gib = (glob_hbm_bytes + swa_hbm_bytes) / (1024**3)

        assert roof_g_bf16.floor_us / roof_g_int8.floor_us > 1.90
        assert total_kv_gib < mem_plan.free_hbm_gib_per_chip, (
            f"B={b_sz} @ 291K KV {total_kv_gib:.2f} GiB exceeds free HBM3/chip "
            f"{mem_plan.free_hbm_gib_per_chip:.2f} GiB"
        )
        print(
            f"  [B={b_sz:2d}, S={s:2d}] 1-global={roof_g_int8.floor_us:6.2f} us | "
            f"8-global={glob_8_ms:.3f} ms (BF16={glob_8_bf16_ms:.3f} ms) | "
            f"40-SWA={swa_40_ms:.3f} ms | 48-layer={total_48_ms:.3f} ms | "
            f"KV/chip={total_kv_gib:.2f} GiB (SWA ring={swa_hbm_bytes / 1e6:.1f} MB vs "
            f"unringed={swa_no_ring_bytes / 1e9:.2f} GB)"
        )


# ---------------------------------------------------------------------------
# 6. Real Mosaic TPU v5p AOT Compilation for O(1) SWA Ring Decode & Scatter
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("b_sz", "ring_pages"),
    [(1, 9), (4, 9), (16, 9), (32, 9), (16, 16)],
    ids=["B1_r9", "B4_r9", "B16_r9", "B32_r9", "B16_r16"],
)
def test_aot_v5p_swa_ring_decode_int8_and_scatter(b_sz: int, ring_pages: int):
    """AOT-compile O(1) SWA ring-buffer INT8 decode (sink + lse) and scatter on TPU v5p."""
    num_pages = b_sz * ring_pages
    q_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    r_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16)
    proj_rev_s = jax.ShapeDtypeStruct((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16)
    ki_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    ks_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    vi_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    vs_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    bt_s = jax.ShapeDtypeStruct((b_sz, ring_pages), jnp.int32)
    sl_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
    gate_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    sinks_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)
    kn_s = jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    vn_s = jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)

    aot_sink = check_aot(
        functools.partial(rel_paged_near_ring_decode_int8_pallas, apply_sink=True),
        (q_s, r_s, proj_rev_s, ki_s, ks_s, vi_s, vs_s, bt_s, sl_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_sink.generated_code_bytes > 0

    aot_lse = check_aot(
        functools.partial(rel_paged_near_ring_decode_int8_pallas, apply_sink=False),
        (q_s, r_s, proj_rev_s, ki_s, ks_s, vi_s, vs_s, bt_s, sl_s),
        target="v5p",
    )
    assert aot_lse.generated_code_bytes > 0

    aot_scatter = check_aot(
        scatter_swa_ring_kv_int8,
        (ki_s, ks_s, vi_s, vs_s, kn_s, vn_s, bt_s, sl_s),
        target="v5p",
    )
    assert aot_scatter.generated_code_bytes > 0

    # Verify zero padding on O(1) ring KV pool
    expected_kv_hbm = num_pages * KV_HEADS_PER_CHIP * PAGE_SIZE * INT8_KV_BYTES_PER_HEAD_TOKEN
    assert aot_lse.argument_bytes - expected_kv_hbm < 512 * 1024
    print(
        f"\n[SWA ring AOT B={b_sz:2d}, r={ring_pages:2d}] "
        f"sink: {aot_sink.summary()} | scatter: code={aot_scatter.generated_code_bytes} B"
    )
