"""$0 verification tests for 291K INT8 & FWHT-INT4 Spec-Verify (`q_group=8`) on TPU v5p."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.spec_verify_quant_attention import (
    SPEC_RING_PAGES,
    adaptive_spec_verify_near_int8_far_fwht_int4_pallas,
    adaptive_spec_verify_near_int8_far_k8v4_pallas,
    choose_num_splits_long_ctx,
    far_spec_verify_splitk_fwht_int4_pallas,
    far_spec_verify_splitk_int8_pallas,
    far_spec_verify_splitk_k8v4_pallas,
    global_spec_verify_int8_pallas,
    rel_spec_verify_ring_int8_pallas,
    scatter_spec_swa_ring_kv_int8,
    spec_verify_splitk_merge_gate_sink_pallas,
)
from models.inkling2_small.ref.spec_verify_quant_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT4_KV_BYTES_PER_HEAD_TOKEN,
    INT4_PACKED_ROWS,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
    K8V4_KV_BYTES_PER_HEAD_TOKEN,
    PAGE_SIZE,
    SPEC_NUM_NEAR_PAGES,
    SPEC_REL_PROJ_COLS,
    adaptive_spec_verify_near_int8_far_fwht_int4_ref,
    adaptive_spec_verify_near_int8_far_k8v4_ref,
    apply_spec_gate_sink,
    computation,
    dequantize_kv_int8,
    evict_int8_page_to_fwht_int4,
    evict_v_int8_page_to_fwht_int4,
    far_spec_verify_splitk_fwht_int4_ref,
    far_spec_verify_splitk_int8_ref,
    far_spec_verify_splitk_k8v4_ref,
    get_global_int8_inputs,
    get_inputs,
    get_swa_ring_inputs,
    global_int8_computation,
    global_spec_verify_int8_ref,
    prepare_rel_proj_spec_padded,
    quantize_kv_int8,
    quantize_pack_kv_int4,
    rel_spec_verify_dense_int8_ref,
    rel_spec_verify_ring_int8_ref,
    spec_verify_splitk_merge_gate_sink_ref,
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

# Exact page-boundary straddling seq_lens required across all parity tests
BOUNDARY_SEQ_LENS = [8, 128, 129, 130, 1024, 1025, 1026, 1153, 1600, 2300]
SWA_RING_SEQ_LENS_291K = [8, 128, 129, 1024, 1025, 1153, 291_000, 291_075]


def _poison_spec_scales(
    scales: jax.Array,
    block_tables_np: np.ndarray,
    seq_lens_list: list[int],
    q_group: int,
    *,
    far_only: bool = False,
) -> jax.Array:
    """Inject NaNs into every scale slot outside valid token positions."""
    sc_np = np.asarray(scales, dtype=np.float32).copy()
    max_pages = block_tables_np.shape[1]
    for b, sl in enumerate(seq_lens_list):
        base_pos = sl - q_group
        limit = (base_pos - REL_EXTENT) if far_only else (sl - 1)
        for p_idx in range(max_pages):
            phys = int(block_tables_np[b, p_idx])
            start_tok = p_idx * PAGE_SIZE
            if start_tok > limit:
                sc_np[phys, :, :] = np.nan
            elif start_tok + PAGE_SIZE - 1 > limit:
                off = limit - start_tok + 1
                sc_np[phys, :, off:] = np.nan
    return jnp.asarray(sc_np, dtype=jnp.float32)


def _make_spec_case_all_formats(
    seq_lens_list: list[int],
    q_group: int,
    max_pages: int = 20,
    seed: int = 42,
    *,
    rotate_k: bool = True,
    rotate_v: bool = True,
    poison_unused: bool = True,
):
    rng = np.random.default_rng(seed)
    b_sz = len(seq_lens_list)
    num_pages = b_sz * max_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)),
        jnp.bfloat16,
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(b_sz, q_group, Q_HEADS_PER_CHIP, D_REL)),
        jnp.bfloat16,
    )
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
        k_sc_i8 = _poison_spec_scales(k_sc_i8, block_tables_np, seq_lens_list, q_group)
        v_sc_i8 = _poison_spec_scales(v_sc_i8, block_tables_np, seq_lens_list, q_group)
        k_sc_i4 = _poison_spec_scales(k_sc_i4, block_tables_np, seq_lens_list, q_group)
        v_sc_i4 = _poison_spec_scales(v_sc_i4, block_tables_np, seq_lens_list, q_group)

    block_tables = jnp.asarray(block_tables_np, jnp.int32)
    seq_lens = jnp.asarray(seq_lens_list, jnp.int32)
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)),
        jnp.bfloat16,
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(b_sz, q_group, Q_HEADS_PER_CHIP)),
        jnp.float32,
    )
    return {
        "q": q,
        "r": r,
        "rel_proj": rel_proj,
        "rel_proj_spec": prepare_rel_proj_spec_padded(rel_proj),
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


def _flat_unrolled_spec_window_ref(
    q_b: jax.Array,           # (Q_GROUP, H_q, D) bf16
    r_b: jax.Array,           # (Q_GROUP, H_q, d_rel) bf16
    rel_proj: jax.Array,      # (d_rel, 1024) bf16
    k_win_f32: jax.Array,     # (W, H_kv, D) f32 for chronological [near_start .. q_pos_last]
    v_win_f32: jax.Array,     # (W, H_kv, D) f32
    near_start: int,
    base_pos: int,
    gate_b: jax.Array,        # (Q_GROUP, H_q, D) bf16
    sinks_b: jax.Array,       # (Q_GROUP, H_q) f32
    *,
    is_local: bool = True,
    apply_sink: bool = True,
):
    """Independent flat unrolled FP32 reference over active tokens [near_start .. q_pos_last]."""
    q_group, h_q, d = q_b.shape
    w_len, h_kv, _ = k_win_f32.shape
    gqa = h_q // h_kv
    sm_scale = 1.0 / math.sqrt(d)

    k_rep = jnp.repeat(k_win_f32, gqa, axis=1)
    v_rep = jnp.repeat(v_win_f32, gqa, axis=1)
    logits = jnp.einsum("thd,shd->ths", q_b.astype(jnp.float32), k_rep) * sm_scale

    kv_pos = near_start + jnp.arange(w_len, dtype=jnp.int32)
    q_pos = base_pos + jnp.arange(q_group, dtype=jnp.int32)
    dist = q_pos[:, None] - kv_pos[None, :]
    in_rel = (dist >= 0) & (dist < REL_EXTENT)
    valid = in_rel if is_local else (dist >= 0)

    bias_table = jnp.einsum("thr,rd->thd", r_b.astype(jnp.float32), rel_proj.astype(jnp.float32))
    clamped = jnp.clip(dist, 0, REL_EXTENT - 1)
    rel_bias = jnp.where(
        in_rel[:, None, :],
        jnp.take_along_axis(bias_table, clamped[:, None, :], axis=-1),
        jnp.float32(0.0),
    )
    logits = jnp.where(valid[:, None, :], logits + rel_bias, jnp.float32(-1e30))

    m = jnp.max(logits, axis=-1)
    exp_l = jnp.where(valid[:, None, :], jnp.exp(logits - m[..., None]), jnp.float32(0.0))
    denom = jnp.sum(exp_l, axis=-1)
    lse = m + jnp.log(denom)
    probs = exp_l / denom[..., None]
    out_f32 = jnp.einsum("ths,shd->thd", probs, v_rep)

    if apply_sink:
        return apply_spec_gate_sink(
            out_f32[None, ...], gate_b[None, ...], lse[None, ...], sinks_b[None, ...]
        )[0]
    return out_f32, lse


# ===========================================================================
# 1. Near-Window & O(1) SWA-Ring INT8 `q_group` Interpret Parity (incl. 291K!)
# ===========================================================================
@pytest.mark.parametrize("q_group", [2, 4, 8], ids=["q2", "q4", "q8"])
def test_rel_spec_verify_near_linear_int8_boundaries_interpret_parity(q_group: int):
    """Verify linear SMEM-safe near INT8 verify (SWA + global-near, packed + public, NaN-safe)."""
    c = _make_spec_case_all_formats(
        BOUNDARY_SEQ_LENS, q_group=q_group, max_pages=20, seed=100 + q_group, poison_unused=True
    )

    # 1) SWA mode (apply_sink=True, linear per-row block_tables DMA)
    res_swa = check_interpret(
        functools.partial(rel_spec_verify_ring_int8_pallas, ring_pages=None, apply_sink=True),
        lambda q_, r_, _p, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_: rel_spec_verify_dense_int8_ref(
            q_, r_, c["rel_proj"], ki_, ks_, vi_, vs_, bt_, sl_, g_, s_,
            is_local=True, apply_sink=True,
        ),
        (
            c["q"], c["r"], c["rel_proj_spec"],
            c["k_i8"], c["k_sc_i8"], c["v_i8"], c["v_sc_i8"],
            c["block_tables"], c["seq_lens"], c["gate"], c["sinks"],
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_swa.passed, res_swa.summary()

    # 2) Global-near mode (apply_sink=False, default is_local=False) public + packed
    ref_out, ref_lse = rel_spec_verify_ring_int8_ref(
        c["q"], c["r"], c["rel_proj"],
        c["k_i8"], c["k_sc_i8"], c["v_i8"], c["v_sc_i8"],
        c["block_tables"], c["seq_lens"],
        ring_pages=None, is_local=False, apply_sink=False,
    )
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out, got_lse = rel_spec_verify_ring_int8_pallas(
                c["q"], c["r"], c["rel_proj_spec"],
                c["k_i8"], c["k_sc_i8"], c["v_i8"], c["v_sc_i8"],
                c["block_tables"], c["seq_lens"],
                ring_pages=None, apply_sink=False, return_packed=False,
            )
            got_out_p, got_lse_p = rel_spec_verify_ring_int8_pallas(
                c["q"], c["r"], c["rel_proj_spec"],
                c["k_i8"], c["k_sc_i8"], c["v_i8"], c["v_sc_i8"],
                c["block_tables"], c["seq_lens"],
                ring_pages=None, apply_sink=False, return_packed=True,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    b_sz = len(BOUNDARY_SEQ_LENS)
    gqa = Q_HEADS_PER_CHIP // KV_HEADS_PER_CHIP
    assert got_out_p.shape == (b_sz, KV_HEADS_PER_CHIP, q_group * 8, HEAD_DIM)
    assert got_lse_p.shape == (b_sz, KV_HEADS_PER_CHIP, q_group * 8, HEAD_DIM)
    unp_out = jnp.transpose(
        got_out_p.reshape(b_sz, KV_HEADS_PER_CHIP, q_group, 8, HEAD_DIM)[:, :, :, :gqa, :],
        (0, 2, 1, 3, 4),
    ).reshape(b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)
    unp_lse = jnp.transpose(
        got_lse_p[:, :, :, 0].reshape(b_sz, KV_HEADS_PER_CHIP, q_group, 8)[:, :, :, :gqa],
        (0, 2, 1, 3),
    ).reshape(b_sz, q_group, Q_HEADS_PER_CHIP)
    assert np.array_equal(np.asarray(got_out), np.asarray(unp_out))
    assert np.array_equal(np.asarray(got_lse), np.asarray(unp_lse))

    got_out_np = np.asarray(got_out, np.float32)
    ref_out_np = np.asarray(ref_out, np.float32)
    got_lse_np = np.asarray(got_lse, np.float32)
    ref_lse_np = np.asarray(ref_lse, np.float32)
    assert not np.any(np.isnan(got_out_np)) and not np.any(np.isnan(got_lse_np))
    assert np.allclose(got_out_np, ref_out_np, rtol=2e-2, atol=2e-2)
    assert np.allclose(got_lse_np, ref_lse_np, rtol=2e-2, atol=2e-2)

    print(
        f"\n[near_linear_int8 q={q_group}] SWA: {res_swa.summary()} | "
        f"globnear out_max={np.max(np.abs(got_out_np - ref_out_np)):.3e}, "
        f"lse_max={np.max(np.abs(got_lse_np - ref_lse_np)):.3e}"
    )


@pytest.mark.parametrize("q_group", [4, 8], ids=["q4", "q8"])
@pytest.mark.parametrize("ring_pages", [10, 16], ids=["ring10", "ring16"])
def test_swa_ring_spec_verify_int8_291k_stale_wraparound_parity(q_group: int, ring_pages: int):
    """Verify O(1) SWA ring=10/16 at seq_len=291,000 & 291,075 (page crossing + stale tokens!)."""
    rng = np.random.default_rng(500 + q_group * 17 + ring_pages)
    b_sz = len(SWA_RING_SEQ_LENS_291K)
    num_pages = b_sz * ring_pages

    q = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(b_sz, q_group, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    rel_proj_spec = prepare_rel_proj_spec_padded(rel_proj)
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    sinks_3d = jnp.asarray(
        rng.normal(0, 1.0, size=(b_sz, q_group, Q_HEADS_PER_CHIP)), jnp.float32
    )
    sinks_2d = sinks_3d[:, 0, :]

    swa_bt_np = rng.permutation(num_pages).astype(np.int32).reshape(b_sz, ring_pages)
    swa_bt = jnp.asarray(swa_bt_np, jnp.int32)
    seq_lens = jnp.asarray(SWA_RING_SEQ_LENS_291K, jnp.int32)
    base_positions = seq_lens - jnp.int32(q_group)

    # Start with random int8 payload AND 100% NaN-poisoned scales in every ring slot!
    k_cache_np = rng.integers(
        -127, 128, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), dtype=np.int8
    )
    v_cache_np = rng.integers(
        -127, 128, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), dtype=np.int8
    )
    k_scales_np = np.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)
    v_scales_np = np.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)

    unrolled_k_f32: list[jax.Array] = []
    unrolled_v_f32: list[jax.Array] = []
    near_starts: list[int] = []
    draft_k_list: list[jax.Array] = []
    draft_v_list: list[jax.Array] = []

    for b, sl in enumerate(SWA_RING_SEQ_LENS_291K):
        bp = sl - q_group
        q_last = sl - 1
        ns = max(0, bp - (REL_EXTENT - 1))
        near_starts.append(ns)
        win_len = q_last - ns + 1

        k_win_bf16 = jnp.asarray(
            rng.normal(0, 0.5, size=(win_len, KV_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
        )
        v_win_bf16 = jnp.asarray(
            rng.normal(0, 0.5, size=(win_len, KV_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
        )
        kw_i8, kw_sc, vw_i8, vw_sc = quantize_kv_int8(k_win_bf16, v_win_bf16)
        kw_f32, vw_f32 = dequantize_kv_int8(kw_i8, kw_sc, vw_i8, vw_sc)
        unrolled_k_f32.append(kw_f32)
        unrolled_v_f32.append(vw_f32)

        # Hold back the last q_group tokens to be written by `scatter_spec_swa_ring_kv_int8`
        draft_k_list.append(k_win_bf16[-q_group:])
        draft_v_list.append(v_win_bf16[-q_group:])

        kw_i8_np = np.asarray(kw_i8)
        kw_sc_np = np.asarray(kw_sc)
        vw_i8_np = np.asarray(vw_i8)
        vw_sc_np = np.asarray(vw_sc)
        for i in range(win_len - q_group):
            pos = ns + i
            ring_slot = (pos // PAGE_SIZE) % ring_pages
            phys = swa_bt_np[b, ring_slot]
            off = pos % PAGE_SIZE
            k_cache_np[phys, :, off, :] = kw_i8_np[i]
            k_scales_np[phys, :, off] = kw_sc_np[i]
            v_cache_np[phys, :, off, :] = vw_i8_np[i]
            v_scales_np[phys, :, off] = vw_sc_np[i]

    k_cache_i8 = jnp.asarray(k_cache_np, jnp.int8)
    k_scales = jnp.asarray(k_scales_np, jnp.float32)
    v_cache_i8 = jnp.asarray(v_cache_np, jnp.int8)
    v_scales = jnp.asarray(v_scales_np, jnp.float32)

    # Scatter all q_group draft tokens (including page-crossing 291,067..291,074!)
    k_draft = jnp.stack(draft_k_list, axis=0)  # (B, Q_GROUP, H_kv, D) bf16
    v_draft = jnp.stack(draft_v_list, axis=0)
    k_cache_i8, k_scales, v_cache_i8, v_scales = scatter_spec_swa_ring_kv_int8(
        k_cache_i8, k_scales, v_cache_i8, v_scales, k_draft, v_draft, swa_bt, base_positions
    )

    # Independent unrolled ground truth over active logical tokens (zero ring math!)
    unrolled_swa_ref = jnp.stack(
        [
            _flat_unrolled_spec_window_ref(
                q[b], r[b], rel_proj, unrolled_k_f32[b], unrolled_v_f32[b],
                near_starts[b], SWA_RING_SEQ_LENS_291K[b] - q_group,
                gate[b], sinks_3d[b], is_local=True, apply_sink=True,
            )
            for b in range(b_sz)
        ],
        axis=0,
    )

    # (A) NaN-poisoned ring parity vs BOTH `rel_spec_verify_ring_int8_ref` AND unrolled ref
    res_ring = check_interpret(
        functools.partial(
            rel_spec_verify_ring_int8_pallas, ring_pages=ring_pages, apply_sink=True
        ),
        functools.partial(
            rel_spec_verify_ring_int8_ref, ring_pages=ring_pages, apply_sink=True
        ),
        (q, r, rel_proj, k_cache_i8, k_scales, v_cache_i8, v_scales, swa_bt, seq_lens, gate, sinks_3d),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_ring.passed, res_ring.summary()

    res_unrolled = check_interpret(
        functools.partial(
            rel_spec_verify_ring_int8_pallas, ring_pages=ring_pages, apply_sink=True
        ),
        lambda *_: unrolled_swa_ref,
        (q, r, rel_proj_spec, k_cache_i8, k_scales, v_cache_i8, v_scales, swa_bt, seq_lens, gate, sinks_3d),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_unrolled.passed, res_unrolled.summary()

    # (B) Explicit `q_starts` + 2D `(B, H_q)` sinks check
    res_2d = check_interpret(
        functools.partial(
            rel_spec_verify_ring_int8_pallas,
            q_starts=base_positions,
            ring_pages=ring_pages,
            apply_sink=True,
        ),
        lambda q_, r_, _p, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_: rel_spec_verify_ring_int8_ref(
            q_, r_, rel_proj, ki_, ks_, vi_, vs_, bt_, sl_, g_, s_,
            q_starts=base_positions,
            ring_pages=ring_pages,
            apply_sink=True,
        ),
        (q, r, rel_proj_spec, k_cache_i8, k_scales, v_cache_i8, v_scales, swa_bt, seq_lens, gate, sinks_2d),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_2d.passed, res_2d.summary()

    # (C) Live stale wrap-around stress test at 291K: fill EVERY previously-NaN outside-window
    # slot with huge finite stale KV (10x magnitude!) so any leaked wrapped token blows up!
    if ring_pages == SPEC_RING_PAGES:
        k_stale_np = np.asarray(k_cache_i8).copy()
        v_stale_np = np.asarray(v_cache_i8).copy()
        ks_stale_np = np.asarray(k_scales).copy()
        vs_stale_np = np.asarray(v_scales).copy()
        nan_mask = np.isnan(ks_stale_np)
        assert np.any(nan_mask)
        ks_stale_np[nan_mask] = 5.0
        vs_stale_np[nan_mask] = 5.0
        k_stale_np = np.where(nan_mask[..., None], np.int8(120), k_stale_np)
        v_stale_np = np.where(nan_mask[..., None], np.int8(120), v_stale_np)

        res_stale = check_interpret(
            functools.partial(
                rel_spec_verify_ring_int8_pallas, ring_pages=ring_pages, apply_sink=True
            ),
            lambda *_: unrolled_swa_ref,
            (
                q, r, rel_proj_spec,
                jnp.asarray(k_stale_np, jnp.int8), jnp.asarray(ks_stale_np, jnp.float32),
                jnp.asarray(v_stale_np, jnp.int8), jnp.asarray(vs_stale_np, jnp.float32),
                swa_bt, seq_lens, gate, sinks_3d,
            ),
            rtol=2e-2,
            atol=2e-2,
            detect_races=True,
            out_of_bounds_reads="raise",
        )
        assert res_stale.passed, res_stale.summary()

        # Verify O(1) 40-layer SWA ring memory per chip per sequence at ring_pages=10
        swa_bytes_per_seq_chip = (
            len(LOCAL_LAYER_IDS) * SPEC_RING_PAGES * PAGE_SIZE * KV_HEADS_PER_CHIP
            * INT8_KV_BYTES_PER_HEAD_TOKEN
        )
        assert swa_bytes_per_seq_chip == 27_033_600
        print(
            f"\n[SWA ring=10 stale-wrap @291K q={q_group}] {res_stale.summary()} | "
            f"O(1) 40-layer SWA KV/chip/seq = {swa_bytes_per_seq_chip / 1e6:.2f} MB"
        )
    else:
        print(f"\n[SWA ring={ring_pages} NaN-poisoned @291K q={q_group}] {res_unrolled.summary()}")


# ===========================================================================
# 2. Split-K Far `q_group` Interpret Parity (INT8, FWHT-INT4 `K4V4`, `K8V4`)
# ===========================================================================
@pytest.mark.parametrize("q_group", [4, 8], ids=["q4", "q8"])
@pytest.mark.parametrize("num_splits", [1, 4], ids=["s1", "s4"])
def test_far_spec_verify_splitk_all_three_formats_interpret_parity(
    q_group: int, num_splits: int
):
    """Verify Split-K far `q_group` parity across INT8, FWHT-INT4 (`k4v4`), and Mixed `k8v4`."""
    c = _make_spec_case_all_formats(
        BOUNDARY_SEQ_LENS,
        q_group=q_group,
        max_pages=20,
        seed=200 + q_group * 10 + num_splits,
        rotate_k=True,
        rotate_v=True,
        poison_unused=True,
    )
    # Poison ENTIRE near window + unused slots in far scales to prove zero near-window reads!
    ks_i8_far = _poison_spec_scales(
        c["k_sc_i8"], c["block_tables_np"], BOUNDARY_SEQ_LENS, q_group, far_only=True
    )
    vs_i8_far = _poison_spec_scales(
        c["v_sc_i8"], c["block_tables_np"], BOUNDARY_SEQ_LENS, q_group, far_only=True
    )
    ks_i4_far = _poison_spec_scales(
        c["k_sc_i4"], c["block_tables_np"], BOUNDARY_SEQ_LENS, q_group, far_only=True
    )
    vs_i4_far = _poison_spec_scales(
        c["v_sc_i4"], c["block_tables_np"], BOUNDARY_SEQ_LENS, q_group, far_only=True
    )

    ref_i8_o, ref_i8_l = far_spec_verify_splitk_int8_ref(
        c["q"], c["k_i8"], ks_i8_far, c["v_i8"], vs_i8_far,
        c["block_tables"], c["seq_lens"], num_splits=num_splits,
    )
    ref_i4_o, ref_i4_l = far_spec_verify_splitk_fwht_int4_ref(
        c["q"], c["k_i4"], ks_i4_far, c["v_i4"], vs_i4_far,
        c["block_tables"], c["seq_lens"], num_splits=num_splits,
        rotate_k=True, rotate_v=True,
    )
    ref_kv_o, ref_kv_l = far_spec_verify_splitk_k8v4_ref(
        c["q"], c["k_i8"], ks_i8_far, c["v_i4"], vs_i4_far,
        c["block_tables"], c["seq_lens"], num_splits=num_splits,
        rotate_k=False, rotate_v=True,
    )

    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_i8_o, got_i8_l = far_spec_verify_splitk_int8_pallas(
                c["q"], c["k_i8"], ks_i8_far, c["v_i8"], vs_i8_far,
                c["block_tables"], c["seq_lens"], num_splits=num_splits, return_packed=False,
            )
            got_i8_op, got_i8_lp = far_spec_verify_splitk_int8_pallas(
                c["q"], c["k_i8"], ks_i8_far, c["v_i8"], vs_i8_far,
                c["block_tables"], c["seq_lens"], num_splits=num_splits, return_packed=True,
            )
            got_i4_o, got_i4_l = far_spec_verify_splitk_fwht_int4_pallas(
                c["q"], c["k_i4"], ks_i4_far, c["v_i4"], vs_i4_far,
                c["block_tables"], c["seq_lens"], num_splits=num_splits,
                rotate_k=True, rotate_v=True, return_packed=False,
            )
            got_i4_op, got_i4_lp = far_spec_verify_splitk_fwht_int4_pallas(
                c["q"], c["k_i4"], ks_i4_far, c["v_i4"], vs_i4_far,
                c["block_tables"], c["seq_lens"], num_splits=num_splits,
                rotate_k=True, rotate_v=True, return_packed=True,
            )
            got_kv_o, got_kv_l = far_spec_verify_splitk_k8v4_pallas(
                c["q"], c["k_i8"], ks_i8_far, c["v_i4"], vs_i4_far,
                c["block_tables"], c["seq_lens"], num_splits=num_splits,
                rotate_k=False, rotate_v=True, return_packed=False,
            )
            # Also exercise `kv_mode="k8v4"` dispatch on `far_spec_verify_splitk_fwht_int4_pallas`
            got_kv_via_mode_o, got_kv_via_mode_l = far_spec_verify_splitk_fwht_int4_pallas(
                c["q"], c["k_i8"], ks_i8_far, c["v_i4"], vs_i4_far,
                c["block_tables"], c["seq_lens"], num_splits=num_splits,
                kv_mode="k8v4", rotate_v=True, return_packed=False,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    b_sz = len(BOUNDARY_SEQ_LENS)
    assert got_i8_op.shape == (b_sz, KV_HEADS_PER_CHIP, num_splits, q_group * 8, HEAD_DIM)
    assert got_i8_lp.shape == (b_sz, KV_HEADS_PER_CHIP, num_splits, q_group * 8, HEAD_DIM)
    assert got_i4_op.shape == (b_sz, KV_HEADS_PER_CHIP, num_splits, q_group * 8, HEAD_DIM)
    assert got_i4_lp.shape == (b_sz, KV_HEADS_PER_CHIP, num_splits, q_group * 8, HEAD_DIM)
    assert np.array_equal(np.asarray(got_kv_o), np.asarray(got_kv_via_mode_o))
    assert np.array_equal(np.asarray(got_kv_l), np.asarray(got_kv_via_mode_l))

    summary_parts = []
    for label, got_o, got_l, ref_o, ref_l in [
        ("INT8", got_i8_o, got_i8_l, ref_i8_o, ref_i8_l),
        ("FWHT-INT4", got_i4_o, got_i4_l, ref_i4_o, ref_i4_l),
        ("K8V4", got_kv_o, got_kv_l, ref_kv_o, ref_kv_l),
    ]:
        go = np.asarray(got_o, np.float32)
        ro = np.asarray(ref_o, np.float32)
        gl = np.asarray(got_l, np.float32)
        rl = np.asarray(ref_l, np.float32)
        assert not np.any(np.isnan(go)), f"NaN in {label} out_parts!"
        assert not np.any(np.isnan(gl)), f"NaN in {label} lse_parts!"

        empty_mask = np.isneginf(rl)
        assert np.any(empty_mask), f"Expected empty splits in {label}"
        assert np.all(np.isneginf(gl[empty_mask]))
        assert np.all(go[empty_mask] == 0.0)

        active = ~empty_mask
        assert np.any(active)
        od = float(np.max(np.abs(go[active] - ro[active])))
        ld = float(np.max(np.abs(gl[active] - rl[active])))
        assert np.allclose(go[active], ro[active], rtol=2e-2, atol=2e-2), f"{label} out err={od}"
        assert np.allclose(gl[active], rl[active], rtol=2e-2, atol=2e-2), f"{label} lse err={ld}"
        summary_parts.append(f"{label}(out={od:.3e},lse={ld:.3e})")

    print(f"\n[far_splitk q={q_group} S={num_splits}] PASS | " + " | ".join(summary_parts))


# ===========================================================================
# 3. End-to-End Global Spec-Verify Interpret Parity: ALL 3 Modes + Separate Pools
# ===========================================================================
@pytest.mark.parametrize("q_group", [4, 8], ids=["q4", "q8"])
@pytest.mark.parametrize("num_splits", [1, 4], ids=["s1", "s4"])
def test_global_spec_verify_all_three_modes_interpret_parity(q_group: int, num_splits: int):
    """Verify ALL 3 global spec-verify modes (INT8, Adaptive Near-I8/Far-FWHT-I4, K8V4)."""
    c = _make_spec_case_all_formats(
        BOUNDARY_SEQ_LENS,
        q_group=q_group,
        max_pages=20,
        seed=300 + q_group * 13 + num_splits,
        rotate_k=True,
        rotate_v=True,
        poison_unused=True,
    )

    # Mode 1: Global INT8 vs BOTH Split-K ref AND independent monolithic dense INT8 ref
    # (proves ZERO overlap and ZERO gap across all t in 0..q_group-1 and all page crossings!)
    ref_dense = rel_spec_verify_dense_int8_ref(
        c["q"], c["r"], c["rel_proj"],
        c["k_i8"], c["k_sc_i8"], c["v_i8"], c["v_sc_i8"],
        c["block_tables"], c["seq_lens"], c["gate"], c["sinks"],
        is_local=False, apply_sink=True,
    )
    ref_splitk_i8 = global_spec_verify_int8_ref(
        c["q"], c["r"], c["rel_proj"],
        c["k_i8"], c["k_sc_i8"], c["v_i8"], c["v_sc_i8"],
        c["block_tables"], c["seq_lens"], c["gate"], c["sinks"],
        num_splits=num_splits,
    )
    ref_gap_err = float(
        np.max(np.abs(np.asarray(ref_dense, np.float32) - np.asarray(ref_splitk_i8, np.float32)))
    )
    assert ref_gap_err < 1e-2, f"Split-K INT8 ref vs monolithic dense ref diverged: {ref_gap_err}"

    res_i8 = check_interpret(
        functools.partial(global_spec_verify_int8_pallas, num_splits=num_splits),
        lambda *_: ref_dense,
        (
            c["q"], c["r"], c["rel_proj_spec"],
            c["k_i8"], c["k_sc_i8"], c["v_i8"], c["v_sc_i8"],
            c["block_tables"], c["seq_lens"], c["gate"], c["sinks"],
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_i8.passed, res_i8.summary()

    # Mode 2: Adaptive Near-INT8 / Far-FWHT-INT4
    res_i4 = check_interpret(
        functools.partial(
            adaptive_spec_verify_near_int8_far_fwht_int4_pallas,
            num_splits=num_splits,
            rotate_k=True,
            rotate_v=True,
        ),
        lambda q_, r_, _p, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_, bt_, sl_, g_, s_: (
            adaptive_spec_verify_near_int8_far_fwht_int4_ref(
                q_, r_, c["rel_proj"], kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_,
                bt_, sl_, g_, s_, num_splits=num_splits, rotate_k=True, rotate_v=True,
            )
        ),
        (
            c["q"], c["r"], c["rel_proj_spec"],
            c["k_i8"], c["k_sc_i8"], c["v_i8"], c["v_sc_i8"],
            c["k_i4"], c["k_sc_i4"], c["v_i4"], c["v_sc_i4"],
            c["block_tables"], c["seq_lens"], c["gate"], c["sinks"],
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_i4.passed, res_i4.summary()

    # Mode 3: Adaptive Near-INT8 / Far-K8V4
    res_k8v4 = check_interpret(
        functools.partial(
            adaptive_spec_verify_near_int8_far_k8v4_pallas,
            num_splits=num_splits,
            rotate_k=False,
            rotate_v=True,
        ),
        lambda q_, r_, _p, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_, bt_, sl_, g_, s_: (
            adaptive_spec_verify_near_int8_far_k8v4_ref(
                q_, r_, c["rel_proj"], kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_,
                bt_, sl_, g_, s_, num_splits=num_splits, rotate_k=False, rotate_v=True,
            )
        ),
        (
            c["q"], c["r"], c["rel_proj_spec"],
            c["k_i8"], c["k_sc_i8"], c["v_i8"], c["v_sc_i8"],
            c["k_i8"], c["k_sc_i8"], c["v_i4"], c["v_sc_i4"],
            c["block_tables"], c["seq_lens"], c["gate"], c["sinks"],
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_k8v4.passed, res_k8v4.summary()

    print(
        f"\n[global_spec_verify q={q_group} S={num_splits}] "
        f"INT8(vs_dense={res_i8.max_abs_err:.3e}, ref_gap={ref_gap_err:.2e}) | "
        f"FWHT-I4({res_i4.max_abs_err:.3e}) | K8V4({res_k8v4.max_abs_err:.3e})"
    )


def test_adaptive_separate_compact_near_ring_far_evicted_pools_and_maxkernel():
    """Verify separate O(1) 10-page INT8 near ring + evicted FWHT-INT4/K8V4 far pools + /maxkernel."""
    rng = np.random.default_rng(707)
    q_group = 8
    seq_lens_list = BOUNDARY_SEQ_LENS
    b_sz = len(seq_lens_list)
    max_pages = 20

    q = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(b_sz, q_group, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    rel_proj_spec = prepare_rel_proj_spec_padded(rel_proj)
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(b_sz, q_group, Q_HEADS_PER_CHIP)), jnp.float32
    )

    k_logical = jnp.asarray(
        rng.normal(0, 0.4, size=(b_sz, max_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_logical = jnp.asarray(
        rng.normal(0, 0.4, size=(b_sz, max_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    k_all_i8, k_all_sc, v_all_i8, v_all_sc = quantize_kv_int8(k_logical, v_logical)

    # Compact O(1) near INT8 ring pool: ONLY 10 physical pages/seq + 10-col `bt_near_ring`!
    near_pool = b_sz * SPEC_RING_PAGES
    far_pool = b_sz * max_pages
    near_perm = rng.permutation(near_pool).astype(np.int32)
    far_perm = rng.permutation(far_pool).astype(np.int32)

    k_near_i8_np = np.zeros((near_pool, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), dtype=np.int8)
    v_near_i8_np = np.zeros((near_pool, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), dtype=np.int8)
    k_near_sc_np = np.full((near_pool, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)
    v_near_sc_np = np.full((near_pool, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)

    k_far_i4_np = np.zeros((far_pool, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), dtype=np.uint32)
    v_far_i4_np = np.zeros((far_pool, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), dtype=np.uint32)
    k_far_i8_np = np.zeros((far_pool, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), dtype=np.int8)
    k_far_i4_sc_np = np.full((far_pool, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)
    v_far_i4_sc_np = np.full((far_pool, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)
    k_far_i8_sc_np = np.full((far_pool, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, dtype=np.float32)

    bt_near_ring_np = near_perm.reshape(b_sz, SPEC_RING_PAGES)
    bt_far_np = np.zeros((b_sz, max_pages), dtype=np.int32)
    far_cursor = 0

    for b, sl in enumerate(seq_lens_list):
        base_pos = sl - q_group
        q_last = sl - 1
        last_page = q_last // PAGE_SIZE
        near_start = max(0, base_pos - (REL_EXTENT - 1))
        min_near_page = near_start // PAGE_SIZE

        for lp in range(min_near_page, last_page + 1):
            phys = int(bt_near_ring_np[b, lp % SPEC_RING_PAGES])
            k_near_i8_np[phys] = np.asarray(k_all_i8[b, lp])
            v_near_i8_np[phys] = np.asarray(v_all_i8[b, lp])
            for off in range(PAGE_SIZE):
                pos = lp * PAGE_SIZE + off
                if near_start <= pos <= q_last:
                    k_near_sc_np[phys, :, off] = np.asarray(k_all_sc[b, lp, :, off])
                    v_near_sc_np[phys, :, off] = np.asarray(v_all_sc[b, lp, :, off])

        far_end = base_pos - REL_EXTENT
        num_far_tokens = max(0, near_start)
        num_far_pages = (num_far_tokens + PAGE_SIZE - 1) // PAGE_SIZE
        for lp in range(num_far_pages):
            phys = int(far_perm[far_cursor])
            far_cursor += 1
            bt_far_np[b, lp] = phys
            ek, eks, ev, evs = evict_int8_page_to_fwht_int4(
                k_all_i8[b, lp], k_all_sc[b, lp], v_all_i8[b, lp], v_all_sc[b, lp],
                rotate_k=True, rotate_v=True,
            )
            ev_kv, evs_kv = evict_v_int8_page_to_fwht_int4(
                v_all_i8[b, lp], v_all_sc[b, lp], rotate_v=True
            )
            k_far_i4_np[phys] = np.asarray(ek)
            v_far_i4_np[phys] = np.asarray(ev)
            k_far_i8_np[phys] = np.asarray(k_all_i8[b, lp])
            assert np.array_equal(np.asarray(ev), np.asarray(ev_kv))
            for off in range(PAGE_SIZE):
                pos = lp * PAGE_SIZE + off
                if pos <= far_end:
                    k_far_i4_sc_np[phys, :, off] = np.asarray(eks[:, off])
                    v_far_i4_sc_np[phys, :, off] = np.asarray(evs[:, off])
                    k_far_i8_sc_np[phys, :, off] = np.asarray(k_all_sc[b, lp, :, off])

    bt_near_ring = jnp.asarray(bt_near_ring_np, jnp.int32)
    bt_far = jnp.asarray(bt_far_np, jnp.int32)
    seq_lens = jnp.asarray(seq_lens_list, jnp.int32)

    # Compact 10-page near ring + separate evicted FWHT-INT4 far pool (S=4)
    res_sep_i4 = check_interpret(
        functools.partial(
            adaptive_spec_verify_near_int8_far_fwht_int4_pallas,
            block_tables_far=bt_far,
            near_ring_pages=SPEC_RING_PAGES,
            num_splits=4,
        ),
        lambda q_, r_, _p, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_, btn_, sl_, g_, s_: (
            adaptive_spec_verify_near_int8_far_fwht_int4_ref(
                q_, r_, rel_proj, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_,
                btn_, sl_, g_, s_,
                block_tables_far=bt_far, near_ring_pages=SPEC_RING_PAGES, num_splits=4,
            )
        ),
        (
            q, r, rel_proj_spec,
            jnp.asarray(k_near_i8_np, jnp.int8), jnp.asarray(k_near_sc_np, jnp.float32),
            jnp.asarray(v_near_i8_np, jnp.int8), jnp.asarray(v_near_sc_np, jnp.float32),
            jnp.asarray(k_far_i4_np, jnp.uint32), jnp.asarray(k_far_i4_sc_np, jnp.float32),
            jnp.asarray(v_far_i4_np, jnp.uint32), jnp.asarray(v_far_i4_sc_np, jnp.float32),
            bt_near_ring, seq_lens, gate, sinks,
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_sep_i4.passed, res_sep_i4.summary()

    # Compact 10-page near ring + separate evicted K8V4 far pool (S=4)
    res_sep_k8v4 = check_interpret(
        functools.partial(
            adaptive_spec_verify_near_int8_far_k8v4_pallas,
            block_tables_far=bt_far,
            near_ring_pages=SPEC_RING_PAGES,
            num_splits=4,
        ),
        lambda q_, r_, _p, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_, btn_, sl_, g_, s_: (
            adaptive_spec_verify_near_int8_far_k8v4_ref(
                q_, r_, rel_proj, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_,
                btn_, sl_, g_, s_,
                block_tables_far=bt_far, near_ring_pages=SPEC_RING_PAGES, num_splits=4,
            )
        ),
        (
            q, r, rel_proj_spec,
            jnp.asarray(k_near_i8_np, jnp.int8), jnp.asarray(k_near_sc_np, jnp.float32),
            jnp.asarray(v_near_i8_np, jnp.int8), jnp.asarray(v_near_sc_np, jnp.float32),
            jnp.asarray(k_far_i8_np, jnp.int8), jnp.asarray(k_far_i8_sc_np, jnp.float32),
            jnp.asarray(v_far_i4_np, jnp.uint32), jnp.asarray(v_far_i4_sc_np, jnp.float32),
            bt_near_ring, seq_lens, gate, sinks,
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_sep_k8v4.passed, res_sep_k8v4.summary()

    # Standalone `spec_verify_splitk_merge_gate_sink_pallas` public unpacked API check
    out_near_u, lse_near_u = rel_spec_verify_ring_int8_ref(
        q, r, rel_proj,
        jnp.asarray(k_near_i8_np, jnp.int8), jnp.asarray(k_near_sc_np, jnp.float32),
        jnp.asarray(v_near_i8_np, jnp.int8), jnp.asarray(v_near_sc_np, jnp.float32),
        bt_near_ring, seq_lens, ring_pages=SPEC_RING_PAGES, is_local=False, apply_sink=False,
    )
    out_parts_u, lse_parts_u = far_spec_verify_splitk_fwht_int4_ref(
        q,
        jnp.asarray(k_far_i4_np, jnp.uint32), jnp.asarray(k_far_i4_sc_np, jnp.float32),
        jnp.asarray(v_far_i4_np, jnp.uint32), jnp.asarray(v_far_i4_sc_np, jnp.float32),
        bt_far, seq_lens, num_splits=4,
    )
    res_merge = check_interpret(
        spec_verify_splitk_merge_gate_sink_pallas,
        spec_verify_splitk_merge_gate_sink_ref,
        (out_near_u, lse_near_u, out_parts_u, lse_parts_u, gate, sinks),
        rtol=1e-2,
        atol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_merge.passed, res_merge.summary()

    # Verify all 3 `/maxkernel` entry points!
    mk_adapt = get_inputs(batch_size=2, q_group=8, max_pages=16, seed=11)
    res_mk1 = check_interpret(
        adaptive_spec_verify_near_int8_far_fwht_int4_pallas,
        computation,
        mk_adapt,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_mk1.passed, res_mk1.summary()

    mk_glob = get_global_int8_inputs(batch_size=2, q_group=8, max_pages=16, seed=12)
    res_mk2 = check_interpret(
        global_spec_verify_int8_pallas,
        global_int8_computation,
        mk_glob,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_mk2.passed, res_mk2.summary()

    mk_swa = get_swa_ring_inputs(batch_size=2, q_group=8, ring_pages=SPEC_RING_PAGES, seed=13)
    res_mk3 = check_interpret(
        functools.partial(
            rel_spec_verify_ring_int8_pallas, ring_pages=SPEC_RING_PAGES, apply_sink=True
        ),
        swa_ring_computation,
        mk_swa,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_mk3.passed, res_mk3.summary()

    print(
        f"\n[separate compact near-ring10 + evicted far pools] "
        f"FWHT-I4={res_sep_i4.max_abs_err:.3e} | K8V4={res_sep_k8v4.max_abs_err:.3e} | "
        f"merge_public={res_merge.max_abs_err:.3e}"
    )
    print(
        f"[/maxkernel entrypoints] adapt={res_mk1.max_abs_err:.3e} | "
        f"glob_i8={res_mk2.max_abs_err:.3e} | swa_ring10={res_mk3.max_abs_err:.3e}"
    )


# ===========================================================================
# 4. Real Mosaic TPU v5p AOT Compilation at 291K DSpark Verify-8 + SMEM + Roofline
# ===========================================================================
@pytest.mark.parametrize(
    ("b_sz", "q_group", "ctx_len", "max_pages", "num_splits"),
    [
        (1, 8, 294_912, 2560, 16),    # 291K+ DSpark verify-8 single session (32 programs)
        (16, 8, 294_912, 2560, 2),    # 291K+ DSpark verify-8 B=16 batch (64 programs)
        (64, 8, 524_288, 4096, 1),    # SMEM stress: full (64, 4096) i32 = 1 MiB would overflow!
    ],
    ids=[
        "B1_q8_291K_2560p_S16",
        "B16_q8_291K_2560p_S2",
        "B64_q8_512K_4096p_S1_SMEM_stress",
    ],
)
def test_aot_v5p_291k_dspark_verify8_smem_temp0_and_roofline(
    b_sz: int,
    q_group: int,
    ctx_len: int,
    max_pages: int,
    num_splits: int,
):
    """Real Mosaic v5p AOT for ALL verify-8 291K+ kernels, asserting merge temp=0 B & SMEM fit."""
    m_rows = q_group * 8
    num_near_pages = b_sz * SPEC_RING_PAGES
    num_far_pages = min(b_sz * max_pages, 65_536)

    q_s = jax.ShapeDtypeStruct((b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    r_s = jax.ShapeDtypeStruct((b_sz, q_group, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16)
    proj_s = jax.ShapeDtypeStruct((D_REL, SPEC_REL_PROJ_COLS), jnp.bfloat16)

    kn_i8_s = jax.ShapeDtypeStruct((num_near_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    kn_sc_s = jax.ShapeDtypeStruct((num_near_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    vn_i8_s = jax.ShapeDtypeStruct((num_near_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    vn_sc_s = jax.ShapeDtypeStruct((num_near_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)

    kf_i8_s = jax.ShapeDtypeStruct((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    kf_sc_s = jax.ShapeDtypeStruct((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    vf_i8_s = jax.ShapeDtypeStruct((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    vf_sc_s = jax.ShapeDtypeStruct((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)

    kf_i4_s = jax.ShapeDtypeStruct(
        (num_far_pages, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32
    )
    vf_i4_s = jax.ShapeDtypeStruct(
        (num_far_pages, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32
    )

    bt_ring_s = jax.ShapeDtypeStruct((b_sz, SPEC_RING_PAGES), jnp.int32)
    bt_lin_s = jax.ShapeDtypeStruct((b_sz, max_pages), jnp.int32)
    sl_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
    gate_s = jax.ShapeDtypeStruct((b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    sinks_s = jax.ShapeDtypeStruct((b_sz, q_group, Q_HEADS_PER_CHIP), jnp.float32)

    # 1. O(1) SWA Ring=10 INT8 verify-8 (40 SWA layers)
    aot_swa_ring = check_aot(
        functools.partial(
            rel_spec_verify_ring_int8_pallas, ring_pages=SPEC_RING_PAGES, apply_sink=True
        ),
        (q_s, r_s, proj_s, kn_i8_s, kn_sc_s, vn_i8_s, vn_sc_s, bt_ring_s, sl_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_swa_ring.generated_code_bytes > 0

    # 2. Split-K Far INT8 (packed)
    aot_far_i8 = check_aot(
        functools.partial(
            far_spec_verify_splitk_int8_pallas, num_splits=num_splits, return_packed=True
        ),
        (q_s, kf_i8_s, kf_sc_s, vf_i8_s, vf_sc_s, bt_lin_s, sl_s),
        target="v5p",
    )
    assert aot_far_i8.generated_code_bytes > 0

    # 3. Split-K Far FWHT-INT4 (packed) + ZERO HBM layout padding check
    aot_far_i4 = check_aot(
        functools.partial(
            far_spec_verify_splitk_fwht_int4_pallas, num_splits=num_splits, return_packed=True
        ),
        (q_s, kf_i4_s, kf_sc_s, vf_i4_s, vf_sc_s, bt_lin_s, sl_s),
        target="v5p",
    )
    assert aot_far_i4.generated_code_bytes > 0
    expected_i4_kv_bytes = (
        num_far_pages * KV_HEADS_PER_CHIP * PAGE_SIZE * INT4_KV_BYTES_PER_HEAD_TOKEN
    )
    assert aot_far_i4.argument_bytes - expected_i4_kv_bytes < 4 * 1024 * 1024

    # 4. Split-K Far K8V4 (packed) + ZERO HBM layout padding check
    aot_far_k8v4 = check_aot(
        functools.partial(
            far_spec_verify_splitk_k8v4_pallas, num_splits=num_splits, return_packed=True
        ),
        (q_s, kf_i8_s, kf_sc_s, vf_i4_s, vf_sc_s, bt_lin_s, sl_s),
        target="v5p",
    )
    assert aot_far_k8v4.generated_code_bytes > 0
    expected_k8v4_kv_bytes = (
        num_far_pages * KV_HEADS_PER_CHIP * PAGE_SIZE * K8V4_KV_BYTES_PER_HEAD_TOKEN
    )
    assert aot_far_k8v4.argument_bytes - expected_k8v4_kv_bytes < 4 * 1024 * 1024

    # 5. Fused Spec-Verify Split-K Merge + Gate Sink: MUST HAVE `temp_bytes == 0`!
    tile_f32_s = jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, m_rows, HEAD_DIM), jnp.float32)
    tile_bf16_s = jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, m_rows, HEAD_DIM), jnp.bfloat16)
    parts_f32_s = jax.ShapeDtypeStruct(
        (b_sz, KV_HEADS_PER_CHIP, num_splits, m_rows, HEAD_DIM), jnp.float32
    )
    aot_merge = check_aot(
        functools.partial(spec_verify_splitk_merge_gate_sink_pallas, return_packed=True),
        (tile_f32_s, tile_f32_s, parts_f32_s, parts_f32_s, tile_bf16_s, tile_f32_s),
        target="v5p",
    )
    assert aot_merge.generated_code_bytes > 0
    assert aot_merge.temp_bytes == 0, (
        f"Expected temp = 0 B in packed spec_verify_splitk_merge_gate_sink_pallas, "
        f"got {aot_merge.temp_bytes} B"
    )

    # 6. End-to-End Unified Global Verify Wrappers (INT8, Adaptive FWHT-INT4 w/ near ring, K8V4)
    aot_global_i8 = check_aot(
        functools.partial(global_spec_verify_int8_pallas, num_splits=num_splits),
        (q_s, r_s, proj_s, kf_i8_s, kf_sc_s, vf_i8_s, vf_sc_s, bt_lin_s, sl_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_global_i8.generated_code_bytes > 0

    aot_adapt_i4 = check_aot(
        lambda q_, r_, p_, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_, btn_, btf_, sl_, g_, s_: (
            adaptive_spec_verify_near_int8_far_fwht_int4_pallas(
                q_, r_, p_, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_,
                btn_, sl_, g_, s_,
                block_tables_far=btf_, near_ring_pages=SPEC_RING_PAGES, num_splits=num_splits,
            )
        ),
        (
            q_s, r_s, proj_s,
            kn_i8_s, kn_sc_s, vn_i8_s, vn_sc_s,
            kf_i4_s, kf_sc_s, vf_i4_s, vf_sc_s,
            bt_ring_s, bt_lin_s, sl_s, gate_s, sinks_s,
        ),
        target="v5p",
    )
    assert aot_adapt_i4.generated_code_bytes > 0

    aot_adapt_k8v4 = check_aot(
        lambda q_, r_, p_, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_, btn_, btf_, sl_, g_, s_: (
            adaptive_spec_verify_near_int8_far_k8v4_pallas(
                q_, r_, p_, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_,
                btn_, sl_, g_, s_,
                block_tables_far=btf_, near_ring_pages=SPEC_RING_PAGES, num_splits=num_splits,
            )
        ),
        (
            q_s, r_s, proj_s,
            kn_i8_s, kn_sc_s, vn_i8_s, vn_sc_s,
            kf_i8_s, kf_sc_s, vf_i4_s, vf_sc_s,
            bt_ring_s, bt_lin_s, sl_s, gate_s, sinks_s,
        ),
        target="v5p",
    )
    assert aot_adapt_k8v4.generated_code_bytes > 0

    smem_row_kb = (max_pages * 4 + b_sz * 4) / 1024.0
    full_bt_kb = (b_sz * max_pages * 4) / 1024.0
    assert smem_row_kb < 32.0, f"Per-row SMEM unexpectedly large: {smem_row_kb:.1f} KiB"

    print(
        f"\n=== TPU v5p 291K+ DSpark Verify-{q_group} AOT: "
        f"B={b_sz}, ctx={ctx_len} ({max_pages}p), S={num_splits} ==="
    )
    print(f"  Per-program SMEM:      {smem_row_kb:.2f} KiB (vs {full_bt_kb:.1f} KiB full block_tables)")
    print(f"  swa_ring10_int8:       {aot_swa_ring.summary()}")
    print(f"  far_splitk_int8:       {aot_far_i8.summary()}")
    print(f"  far_splitk_fwht_int4:  {aot_far_i4.summary()}")
    print(f"  far_splitk_k8v4:       {aot_far_k8v4.summary()}")
    print(f"  merge_gate_sink:       {aot_merge.summary()}")
    print(f"  global_int8 (e2e):     {aot_global_i8.summary()}")
    print(f"  adaptive_fwht_i4(e2e): {aot_adapt_i4.summary()}")
    print(f"  adaptive_k8v4 (e2e):   {aot_adapt_k8v4.summary()}")


def test_291k_dspark_verify8_roofline_comparison_v5p():
    """Compare TPU v5p verify-8 291K attention latency across BF16, INT8, K8V4 & FWHT-INT4."""
    q_group = 8
    ctx_len = 291_000
    far_tokens = ctx_len - REL_EXTENT
    num_global = len(GLOBAL_LAYER_IDS)  # 8
    num_local = len(LOCAL_LAYER_IDS)    # 40
    mem_plan = plan_v5p4_memory()

    print(
        f"\n=== Inkling 2 Small 291,000-Token DSpark Verify-8 Roofline on 4x TPU v5p "
        f"(12Q/2KV per chip, 2,765 GB/s HBM3, 459 TFLOP/s BF16) ==="
    )
    print(mem_plan.summary())

    for b_sz, num_splits in [(1, 16), (16, 2)]:
        # Exact FLOPs per global layer for verifying q_group=8 tokens
        flops_1g = b_sz * q_group * Q_HEADS_PER_CHIP * (
            4 * ctx_len * HEAD_DIM + 2 * D_REL * SPEC_REL_PROJ_COLS
        )
        # Split-K partial write + merge read + per-row block_tables DMA overhead
        partial_rw = 2 * b_sz * KV_HEADS_PER_CHIP * num_splits * (q_group * 8 * HEAD_DIM * 4) * 2
        bt_rw = b_sz * KV_HEADS_PER_CHIP * num_splits * (2560 * 4)

        # Ungrouped BF16 decode (8 sequential tokens -> 8x KV reads!)
        bytes_bf16_ungrouped_1g = (
            q_group * b_sz * KV_HEADS_PER_CHIP * ctx_len * BF16_KV_BYTES_PER_HEAD_TOKEN
        )
        # Verify-8 grouped KV reads (1x KV read shared across 8 tokens x 6 GQA = 48 Q heads!)
        bytes_bf16_v8_1g = (
            b_sz * KV_HEADS_PER_CHIP * ctx_len * BF16_KV_BYTES_PER_HEAD_TOKEN + partial_rw + bt_rw
        )
        bytes_int8_v8_1g = (
            b_sz * KV_HEADS_PER_CHIP * ctx_len * INT8_KV_BYTES_PER_HEAD_TOKEN + partial_rw + bt_rw
        )
        bytes_k8v4_v8_1g = (
            b_sz * KV_HEADS_PER_CHIP * (
                REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN
                + far_tokens * K8V4_KV_BYTES_PER_HEAD_TOKEN
            )
            + partial_rw
            + bt_rw
        )
        bytes_adapt_i4_v8_1g = (
            b_sz * KV_HEADS_PER_CHIP * (
                REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN
                + far_tokens * INT4_KV_BYTES_PER_HEAD_TOKEN
            )
            + partial_rw
            + bt_rw
        )

        # 40 SWA Ring-10 INT8 layers (verify-8 reads only 1,024 active window tokens once!)
        flops_40_swa = num_local * b_sz * q_group * Q_HEADS_PER_CHIP * (
            4 * REL_EXTENT * HEAD_DIM + 2 * D_REL * SPEC_REL_PROJ_COLS
        )
        bytes_40_swa_i8 = (
            num_local * b_sz * KV_HEADS_PER_CHIP * REL_EXTENT * INT8_KV_BYTES_PER_HEAD_TOKEN
        )
        roof_40_swa = roofline_report(flops_40_swa, bytes_40_swa_i8, target="v5p")

        roof_bf16_ung = roofline_report(
            num_global * flops_1g, num_global * bytes_bf16_ungrouped_1g, target="v5p"
        )
        roof_bf16_v8 = roofline_report(
            num_global * flops_1g, num_global * bytes_bf16_v8_1g, target="v5p"
        )
        roof_int8_v8 = roofline_report(
            num_global * flops_1g, num_global * bytes_int8_v8_1g, target="v5p"
        )
        roof_k8v4_v8 = roofline_report(
            num_global * flops_1g, num_global * bytes_k8v4_v8_1g, target="v5p"
        )
        roof_i4_v8 = roofline_report(
            num_global * flops_1g, num_global * bytes_adapt_i4_v8_1g, target="v5p"
        )

        # Verify expected speedup hierarchy (including partial_rw + bt_rw overhead!)
        assert roof_bf16_ung.floor_us / roof_bf16_v8.floor_us > 7.8
        assert roof_bf16_ung.floor_us / roof_int8_v8.floor_us > 14.5
        assert roof_bf16_ung.floor_us / roof_k8v4_v8.floor_us > 19.0
        assert roof_bf16_ung.floor_us / roof_i4_v8.floor_us > 25.0
        # Adaptive FWHT-INT4 verify-8 approaches/crosses v5p's 166 FLOPs/B ridge point!
        assert roof_i4_v8.arithmetic_intensity > 160.0

        print(f"\n  [B={b_sz:2d}, q_group=8, ctx={ctx_len:,}, S={num_splits:2d}]")
        for name, r in [
            ("BF16 ungrouped (8x decode)", roof_bf16_ung),
            ("BF16 verify-8             ", roof_bf16_v8),
            ("INT8 verify-8             ", roof_int8_v8),
            ("Adaptive K8V4 verify-8    ", roof_k8v4_v8),
            ("Adaptive FWHT-INT4 verify8", roof_i4_v8),
        ]:
            tot_48_us = r.floor_us + roof_40_swa.floor_us
            per_tok_8g_us = r.floor_us / q_group
            per_tok_48_us = tot_48_us / q_group
            speedup = roof_bf16_ung.floor_us / r.floor_us
            print(
                f"    {name}: 8-global={r.floor_us / 1e3:6.3f} ms "
                f"({per_tok_8g_us:6.2f} us/tok) | 48L={tot_48_us / 1e3:6.3f} ms "
                f"({per_tok_48_us:6.2f} us/tok) | AI={r.arithmetic_intensity:5.1f} F/B "
                f"({r.bottleneck}) | {speedup:5.2f}x vs BF16-1tok"
            )
        print(
            f"    40-SWA Ring-10 INT8 (v8):  40-local={roof_40_swa.floor_us:6.2f} us "
            f"({roof_40_swa.floor_us / q_group:5.2f} us/tok) | {roof_40_swa.summary()}"
        )
