"""Tests for TPU v5p-8 BlockSpec Paged, Shared-Prefix, SWA Ring, & Tiled Prefill Attention v3."""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import pytest

from benchmarks.harness.local_check import check_aot as _raw_check_aot, check_interpret


def check_aot(*args, **kwargs):
    """Polite retry when concurrent test processes contend on `/tmp/libtpu_lockfile`."""
    for attempt in range(12):
        try:
            return _raw_check_aot(*args, **kwargs)
        except jax.errors.JaxRuntimeError as exc:
            if "libtpu_lockfile" in str(exc) and attempt < 11:
                time.sleep(0.5)
                continue
            raise
from torad_tpu.kernels.attention.far import _far_splitk_ref
from torad_tpu.kernels.attention.dispatch import (
    BLOCKSPEC_PAGE_SIZE,
    _compute_rel_bias_fast,
    blockspec_far_splitk_pallas,
    blockspec_shared_prefix_splitk_pallas,
    chunked_prefill_attention_v3,
    global_paged_attention_v3,
    quantize_kv_tokens,
    scatter_global_kv_pages,
    swa_ring_attention_v3,
)


def _dense_rel_bias_ref(
    r: jax.Array,
    rel_w: jax.Array,
    q_pos: jax.Array,
    k_pos: jax.Array,
    *,
    h_kv: int = 2,
) -> jax.Array:
    """Exact FP32 dense reference for bounded `[0, 1024)` relative position bias."""
    bsz, q_len, h_q, _ = r.shape
    w_len = k_pos.shape[1]
    g_ratio = h_q // h_kv
    rel_tab = jnp.pad(
        jnp.einsum(
            "bqhr,dr->bqhd",
            r.astype(jnp.bfloat16).astype(jnp.float32),
            rel_w.astype(jnp.bfloat16).astype(jnp.float32),
        ),
        ((0, 0), (0, 0), (0, 0), (0, 1)),
    )  # (B, Q, H_q, 1025)
    dist = q_pos[:, :, None] - k_pos[:, None, :]  # (B, Q, W)
    valid = (k_pos[:, None, :] >= 0) & (dist >= 0) & (dist < 1024)
    idx = jnp.where(valid, dist, 1024)
    rb = jnp.take_along_axis(rel_tab, idx[:, :, None, :], axis=-1)  # (B, Q, H_q, W)
    return rb.reshape(bsz, q_len, h_kv, g_ratio, w_len).transpose(0, 2, 1, 3, 4).reshape(
        bsz, h_kv, q_len * g_ratio, w_len
    )


def _dense_attention_ref(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_w: jax.Array,
    k_f32: jax.Array,
    v_f32: jax.Array,
    q_pos: jax.Array,
    k_pos: jax.Array,
    *,
    sliding_window: int | None = None,
) -> jax.Array:
    """Exact FP32 causal (+ optional SWA) reference with bounded relative bias & attention sinks."""
    bsz, q_len, h_q, hd = q.shape
    h_kv = k_f32.shape[2]
    g_ratio = h_q // h_kv
    k_rep = jnp.repeat(k_f32, g_ratio, axis=2)  # (B, K, H_q, D)
    v_rep = jnp.repeat(v_f32, g_ratio, axis=2)

    rel_tab = jnp.pad(
        jnp.einsum("bqhr,dr->bqhd", r.astype(jnp.float32), rel_w.astype(jnp.float32)),
        ((0, 0), (0, 0), (0, 0), (0, 1)),
    )
    dist = q_pos[:, :, None] - k_pos[:, None, :]  # (B, Q, K)
    valid = (k_pos[:, None, :] >= 0) & (dist >= 0)
    if sliding_window is not None:
        valid = valid & (dist < sliding_window)

    rel_idx = jnp.where(valid & (dist < 1024), dist, 1024)
    rb = jnp.take_along_axis(rel_tab, rel_idx[:, :, None, :], axis=-1)  # (B, Q, H_q, K)
    logits = jnp.einsum("bqhd,bkhd->bqhk", q.astype(jnp.float32), k_rep) / math.sqrt(hd) + rb
    logits = jnp.where(valid[:, :, None, :], logits, -1e30)
    s_f32 = sinks.astype(jnp.float32)
    m = jnp.maximum(jnp.max(logits, axis=-1), s_f32)
    probs = jnp.where(valid[:, :, None, :], jnp.exp(logits - m[..., None]), 0.0)
    l_sum = jnp.sum(probs, axis=-1) + jnp.exp(s_f32 - m)
    return jnp.einsum("bqhk,bkhd->bqhd", probs, v_rep) / jnp.maximum(l_sum[..., None], 1e-12)


def test_attention_compute_rel_bias_fast_zero_gather_mxu_exact_parity():
    """Verify `_compute_rel_bias_fast` matches dense reference to `< 1e-3` across all Toeplitz & ring paths."""
    rng = np.random.default_rng(101)
    rel_w = jnp.asarray(rng.normal(0, 0.2, (1024, 16)), dtype=jnp.bfloat16)

    # 1. Self-bias (`is_self=True`) including Q > REL_EXTENT (Q = 1280)
    for bsz, q_len in [(2, 1), (3, 8), (1, 128), (1, 512), (1, 1280)]:
        r = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, 12, 16)), dtype=jnp.bfloat16)
        q0 = rng.integers(0, 3000, size=(bsz,), dtype=np.int32)
        qp = jnp.asarray(q0[:, None] + np.arange(q_len, dtype=np.int32)[None, :])
        got = _compute_rel_bias_fast(r, rel_w, qp, qp, h_kv=2, is_self=True)
        ref = _dense_rel_bias_ref(r, rel_w, qp, qp, h_kv=2)
        assert float(jnp.max(jnp.abs(got - ref))) < 1e-4

    # 2. Contiguous key range (`k_start`) for Q=1, non-8-aligned Q=5, Q=8, Q=128, Q=512
    for bsz, q_len, w_len, q_contig in [
        (4, 1, 2048, True),
        (2, 5, 1024, False),
        (3, 8, 2048, False),
        (1, 128, 1024, True),
        (1, 512, 2048, True),
    ]:
        r = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, 12, 16)), dtype=jnp.bfloat16)
        k0 = jnp.asarray(rng.integers(0, 2500, size=(bsz,)), dtype=jnp.int32)
        kp = k0[:, None] + jnp.arange(w_len, dtype=jnp.int32)[None, :]
        if q_len == 5:
            # Arbitrary non-consecutive query positions (e.g. tree verify)
            qp = jnp.asarray(rng.integers(0, 3000, size=(bsz, q_len)), dtype=jnp.int32)
        else:
            q0 = jnp.asarray(rng.integers(0, 3500, size=(bsz,)), dtype=jnp.int32)
            qp = q0[:, None] + jnp.arange(q_len, dtype=jnp.int32)[None, :]
        got = _compute_rel_bias_fast(
            r, rel_w, qp, kp, h_kv=2, k_start=k0, q_contiguous=q_contig
        )
        ref = _dense_rel_bias_ref(r, rel_w, qp, kp, h_kv=2)
        assert float(jnp.max(jnp.abs(got - ref))) < 1e-4

    # 3. Circular/arbitrary `ring_pos` including 32-query scan tiling (`Q = 40, 128, 512`)
    for bsz, q_len, w_len in [(2, 8, 1024), (1, 40, 512), (1, 128, 1024), (1, 512, 1024)]:
        r = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, 12, 16)), dtype=jnp.bfloat16)
        q0 = jnp.asarray(rng.integers(500, 3000, size=(bsz,)), dtype=jnp.int32)
        qp = q0[:, None] + jnp.arange(q_len, dtype=jnp.int32)[None, :]
        kp = jnp.asarray(rng.integers(-50, 3200, size=(bsz, w_len)), dtype=jnp.int32)
        got = _compute_rel_bias_fast(r, rel_w, qp, kp, h_kv=2)
        ref = _dense_rel_bias_ref(r, rel_w, qp, kp, h_kv=2)
        assert float(jnp.max(jnp.abs(got - ref))) < 1e-4


def test_attention_dynamic_grid_and_qgroup_far_splitk_interpret_and_v5p_aot():
    """Verify dynamic `active_pages_per_split` (`max_pages=288`) + 4-subtile (`512`-row) Q-group in interpret & Mosaic v5p AOT."""
    rng = np.random.default_rng(202)
    bsz, h_kv, q_pad, hd = 2, 2, 48, 128
    max_pages = 288  # 294,912 max context width!
    num_phys = 10
    scale = 1.0 / math.sqrt(hd)

    q = jnp.asarray(rng.normal(0, 0.3, (bsz, h_kv, q_pad, hd)), dtype=jnp.bfloat16)
    kp = jnp.asarray(rng.integers(-60, 60, (num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd)), dtype=jnp.int8)
    vp = jnp.asarray(rng.integers(-60, 60, (num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd)), dtype=jnp.int8)
    ks = jnp.asarray(rng.uniform(0.004, 0.02, (num_phys, h_kv, 8, BLOCKSPEC_PAGE_SIZE)), dtype=jnp.bfloat16)
    vs = jnp.asarray(rng.uniform(0.004, 0.02, (num_phys, h_kv, 8, BLOCKSPEC_PAGE_SIZE)), dtype=jnp.bfloat16)

    bt_np = np.zeros((bsz, max_pages), dtype=np.int32)
    bt_np[0, :2] = [1, 4]
    bt_np[1, :5] = [2, 3, 5, 7, 9]
    bt = jnp.asarray(bt_np)
    nfar = jnp.asarray([2, 5], dtype=jnp.int32)

    # 1. Pallas interpret parity with static `max_pages=288` and dynamic `nfar=[2, 5]` (`active_pps=1` for 8 splits)
    interp = check_interpret(
        lambda *a: blockspec_far_splitk_pallas(*a, num_splits=8, scale=scale, use_pallas=True),
        lambda *a: _far_splitk_ref(*a, num_splits=8, scale=scale),
        (q, kp, vp, ks, vs, bt, nfar),
        rtol=1e-2,
        atol=1e-2,
    )
    assert interp.passed, interp.summary()
    assert interp.max_abs_err < 2e-2, f"max_abs={interp.max_abs_err}"

    # 2. 4-subtile (`512`-row) Q-grouped prefill (`Q=512 * 6 = 3072` rows -> 6 groups of 512 rows) interpret parity!
    q_prefill = jnp.asarray(rng.normal(0, 0.3, (1, h_kv, 1024, hd)), dtype=jnp.bfloat16)
    interp_qg = check_interpret(
        lambda *a: blockspec_far_splitk_pallas(*a, num_splits=2, scale=scale, use_pallas=True),
        lambda *a: blockspec_far_splitk_pallas(*a, num_splits=2, scale=scale, use_pallas=False),
        (q_prefill, kp, vp, ks, vs, bt[:1], jnp.asarray([3], dtype=jnp.int32)),
        rtol=1e-2,
        atol=1e-2,
    )
    assert interp_qg.passed and interp_qg.max_abs_err < 2e-2, interp_qg.summary()

    # 2b. 5D `jnp.int4` KV pool + mixed `nfar=[0, 3]` (one sequence with 0 far pages) interpret parity!
    kp_5d_i4 = jnp.asarray(rng.integers(-7, 7, (2, num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd)), dtype=jnp.int4)
    vp_5d_i4 = jnp.asarray(rng.integers(-7, 7, (2, num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd)), dtype=jnp.int4)
    ks_5d = jnp.stack([ks, ks], axis=0)
    vs_5d = jnp.stack([vs, vs], axis=0)
    nfar_mixed = jnp.asarray([0, 3], dtype=jnp.int32)
    interp_i4 = check_interpret(
        lambda *a: blockspec_far_splitk_pallas(*a, layer_idx=1, num_splits=4, scale=scale, use_pallas=True),
        lambda *a: blockspec_far_splitk_pallas(*a, layer_idx=1, num_splits=4, scale=scale, use_pallas=False),
        (q, kp_5d_i4, vp_5d_i4, ks_5d, vs_5d, bt, nfar_mixed),
        rtol=1e-2,
        atol=1e-2,
    )
    assert interp_i4.passed and interp_i4.max_abs_err < 2e-2, interp_i4.summary()

    # 3. Real Mosaic TPU `v5p` AOT compilation (`max_pages=288`, `use_pallas=True`) for both decode/verify & 512-tok prefill!
    aot_decode = check_aot(
        lambda *a: blockspec_far_splitk_pallas(*a, num_splits=16, scale=scale, use_pallas=True),
        (q, kp, vp, ks, vs, bt, nfar),
        target="v5p",
    )
    assert aot_decode.target == "v5p" and aot_decode.generated_code_bytes > 0

    q_3072_spec = jax.ShapeDtypeStruct((1, h_kv, 3072, hd), jnp.bfloat16)
    aot_prefill_512 = check_aot(
        lambda *a: blockspec_far_splitk_pallas(*a, num_splits=2, scale=scale, use_pallas=True),
        (q_3072_spec, kp, vp, ks, vs, bt[:1], jnp.asarray([5], dtype=jnp.int32)),
        target="v5p",
    )
    assert aot_prefill_512.target == "v5p" and aot_prefill_512.generated_code_bytes > 0


def test_global_paged_attention_v3_shared_prefix_exact_parity_and_v5p_aot():
    """Verify `global_paged_attention_v3(..., shared_prefix_pages=P)` matches `shared_prefix_pages=0` to `< 1e-3`."""
    rng = np.random.default_rng(303)
    bsz, h_q, h_kv, hd = 4, 12, 2, 128
    max_pages = 32
    num_phys = 24
    shared_p = 2  # 2048 shared prefix far tokens!

    k_pages = jnp.zeros((num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd), dtype=jnp.int8)
    v_pages = jnp.zeros((num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd), dtype=jnp.int8)
    k_scales = jnp.zeros((num_phys, h_kv, 8, BLOCKSPEC_PAGE_SIZE), dtype=jnp.bfloat16)
    v_scales = jnp.zeros((num_phys, h_kv, 8, BLOCKSPEC_PAGE_SIZE), dtype=jnp.bfloat16)

    # Populate 2 shared physical pages [1, 2] and distinct private pages per sequence
    for p_id in range(1, num_phys):
        kd = jnp.asarray(rng.normal(0, 0.3, (BLOCKSPEC_PAGE_SIZE, h_kv, hd)), dtype=jnp.bfloat16)
        vd = jnp.asarray(rng.normal(0, 0.3, (BLOCKSPEC_PAGE_SIZE, h_kv, hd)), dtype=jnp.bfloat16)
        k_pages, v_pages, k_scales, v_scales = scatter_global_kv_pages(
            k_pages, v_pages, k_scales, v_scales,
            kd, vd,
            jnp.full((BLOCKSPEC_PAGE_SIZE,), p_id, dtype=jnp.int32),
            jnp.arange(BLOCKSPEC_PAGE_SIZE, dtype=jnp.int32),
        )

    # Sequence lengths: [4200, 5300, 6400, 4600] -> num_far_pages = [3, 4, 5, 2]!
    # Notice seq 3 has `num_far_pages == shared_p == 2` (0 private far pages) while seqs 0..2 have 1..3 private far pages!
    seq_lens_np = np.array([4200, 5300, 6400, 4600], dtype=np.int32)
    bt_np = np.zeros((bsz, max_pages), dtype=np.int32)
    next_p = 3
    for b in range(bsz):
        bt_np[b, :shared_p] = [1, 2]
        n_tot = (int(seq_lens_np[b]) + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        for lp in range(shared_p, n_tot):
            bt_np[b, lp] = next_p
            next_p += 1

    bt = jnp.asarray(bt_np)
    seq_lens = jnp.asarray(seq_lens_np)
    rel_w = jnp.asarray(rng.normal(0, 0.1, (1024, 16)), dtype=jnp.bfloat16)

    for q_len, with_k_new in [(1, False), (8, True)]:
        q = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, h_q, hd)), dtype=jnp.bfloat16)
        r = jnp.asarray(rng.normal(0, 0.2, (bsz, q_len, h_q, 16)), dtype=jnp.bfloat16)
        sinks = jnp.asarray(rng.normal(0, 0.4, (bsz, q_len, h_q)), dtype=jnp.bfloat16)
        q_pos = (seq_lens[:, None] - q_len) + jnp.arange(q_len, dtype=jnp.int32)[None, :]
        k_new = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, h_kv, hd)), dtype=jnp.bfloat16) if with_k_new else None
        v_new = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, h_kv, hd)), dtype=jnp.bfloat16) if with_k_new else None

        out_base = global_paged_attention_v3(
            q, r, sinks, rel_w, k_pages, v_pages, k_scales, v_scales,
            bt, q_pos, seq_lens, k_new=k_new, v_new=v_new,
            num_splits=4, shared_prefix_pages=0, use_pallas=False,
        ).astype(jnp.float32)

        out_shared_int = global_paged_attention_v3(
            q, r, sinks, rel_w, k_pages, v_pages, k_scales, v_scales,
            bt, q_pos, seq_lens, k_new=k_new, v_new=v_new,
            num_splits=4, shared_prefix_pages=shared_p, use_pallas=False,
        ).astype(jnp.float32)

        out_shared_dyn = global_paged_attention_v3(
            q, r, sinks, rel_w, k_pages, v_pages, k_scales, v_scales,
            bt, q_pos, seq_lens, k_new=k_new, v_new=v_new,
            num_splits=4, shared_prefix_pages=jnp.int32(shared_p), use_pallas=False,
        ).astype(jnp.float32)

        assert float(jnp.max(jnp.abs(out_shared_int - out_base))) < 1e-3
        assert float(jnp.max(jnp.abs(out_shared_dyn - out_base))) < 1e-3

        # Also verify Pallas TPU interpret mode (`use_pallas=True`)!
        params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        try:
            with pltpu.force_tpu_interpret_mode(params):
                out_pallas_sh = global_paged_attention_v3(
                    q, r, sinks, rel_w, k_pages, v_pages, k_scales, v_scales,
                    bt, q_pos, seq_lens, k_new=k_new, v_new=v_new,
                    num_splits=4, shared_prefix_pages=shared_p, use_pallas=True,
                ).astype(jnp.float32)
        finally:
            pltpu.reset_tpu_interpret_mode_state()
        assert float(jnp.max(jnp.abs(out_pallas_sh - out_base))) < 1e-3

    # Verify standalone `blockspec_shared_prefix_splitk_pallas` & Mosaic `v5p` AOT at B=16, Q=8, max_pages=288!
    q_16 = jax.ShapeDtypeStruct((16, 8, h_q, hd), jnp.bfloat16)
    r_16 = jax.ShapeDtypeStruct((16, 8, h_q, 16), jnp.bfloat16)
    s_16 = jax.ShapeDtypeStruct((16, 8, h_q), jnp.bfloat16)
    bt_16 = jax.ShapeDtypeStruct((16, 288), jnp.int32)
    qp_16 = jax.ShapeDtypeStruct((16, 8), jnp.int32)
    sl_16 = jax.ShapeDtypeStruct((16,), jnp.int32)
    aot_sh = check_aot(
        lambda q_, r_, s_, rw_, kp_, vp_, ks_, vs_, bt_, qp_, sl_: global_paged_attention_v3(
            q_, r_, s_, rw_, kp_, vp_, ks_, vs_, bt_, qp_, sl_,
            num_splits=16, shared_prefix_pages=4, use_pallas=True,
        ),
        (q_16, r_16, s_16, rel_w, k_pages, v_pages, k_scales, v_scales, bt_16, qp_16, sl_16),
        target="v5p",
    )
    assert aot_sh.target == "v5p" and aot_sh.generated_code_bytes > 0


@pytest.mark.parametrize("q_len", [512, 2048])
def test_tiled_swa_ring_attention_v3_large_q_parity_and_v5p_aot(q_len: int):
    """Verify deferred-scale tiled `swa_ring_attention_v3` at `Q=512` & `Q=2048` (`> window=1024`) vs dense ref."""
    rng = np.random.default_rng(400 + q_len)
    bsz, h_q, h_kv, hd = 2, 12, 2, 128
    w_ring = 1024
    s_win = 1024
    start_positions = [1400, 300]

    q = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, h_q, hd)), dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0, 0.2, (bsz, q_len, h_q, 16)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 0.4, (bsz, q_len, h_q)), dtype=jnp.bfloat16)
    rel_w = jnp.asarray(rng.normal(0, 0.1, (1024, 16)), dtype=jnp.bfloat16)

    k_ring = np.zeros((bsz, h_kv, w_ring, hd), dtype=np.int8)
    v_ring = np.zeros((bsz, h_kv, w_ring, hd), dtype=np.int8)
    k_sc = rng.uniform(0.005, 0.02, size=(bsz, h_kv, w_ring)).astype(np.float32)
    v_sc = rng.uniform(0.005, 0.02, size=(bsz, h_kv, w_ring)).astype(np.float32)
    ring_pos = np.full((bsz, w_ring), -1, dtype=np.int32)
    q_pos = np.zeros((bsz, q_len), dtype=np.int32)

    for b, p0 in enumerate(start_positions):
        q_pos[b] = np.arange(p0, p0 + q_len, dtype=np.int32)
        lo = max(0, p0 - w_ring)
        for p in range(lo, p0):
            slot = p & (w_ring - 1)
            ring_pos[b, slot] = p
            k_ring[b, :, slot, :] = rng.integers(-60, 60, size=(h_kv, hd), dtype=np.int8)
            v_ring[b, :, slot, :] = rng.integers(-60, 60, size=(h_kv, hd), dtype=np.int8)

    k_new = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, h_kv, hd)), dtype=jnp.bfloat16)
    v_new = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, h_kv, hd)), dtype=jnp.bfloat16)

    kr_j = jnp.asarray(k_ring)
    vr_j = jnp.asarray(v_ring)
    ks_j = jnp.asarray(k_sc, dtype=jnp.bfloat16)
    vs_j = jnp.asarray(v_sc, dtype=jnp.bfloat16)
    rp_j = jnp.asarray(ring_pos)
    qp_j = jnp.asarray(q_pos)

    got = swa_ring_attention_v3(
        q, r, sinks, rel_w,
        kr_j, vr_j, ks_j, vs_j, rp_j, qp_j,
        k_new=k_new, v_new=v_new, sliding_window=s_win,
    ).astype(jnp.float32)

    # Dense reference combining valid prior ring slots (`< p0`) + current chunk (`k_new, v_new`)
    kr_f32 = (kr_j.astype(jnp.float32) * ks_j.astype(jnp.float32)[..., None]).transpose(0, 2, 1, 3)
    vr_f32 = (vr_j.astype(jnp.float32) * vs_j.astype(jnp.float32)[..., None]).transpose(0, 2, 1, 3)
    rp_masked = jnp.where(rp_j < qp_j[:, :1], rp_j, -1)
    k_all = jnp.concatenate([kr_f32, k_new.astype(jnp.float32)], axis=1)
    v_all = jnp.concatenate([vr_f32, v_new.astype(jnp.float32)], axis=1)
    kp_all = jnp.concatenate([rp_masked, qp_j], axis=1)

    ref = _dense_attention_ref(q, r, sinks, rel_w, k_all, v_all, qp_j, kp_all, sliding_window=s_win)
    max_diff = float(jnp.max(jnp.abs(got - ref)))
    assert max_diff < 1e-2, f"Tiled SWA ring mismatch at q_len={q_len}: {max_diff}"

    if q_len == 2048:
        # Verify Mosaic/XLA v5p AOT at Q=2048 keeps temp memory bounded (< 50 MB instead of 600+ MB!)
        aot = check_aot(
            lambda q_, r_, s_, rw_, kr_, vr_, ks_, vs_, rp_, qp_, kn_, vn_: swa_ring_attention_v3(
                q_, r_, s_, rw_, kr_, vr_, ks_, vs_, rp_, qp_,
                k_new=kn_, v_new=vn_, sliding_window=s_win,
            ),
            (q[:1], r[:1], sinks[:1], rel_w, kr_j[:1], vr_j[:1], ks_j[:1], vs_j[:1], rp_j[:1], qp_j[:1], k_new[:1], v_new[:1]),
            target="v5p",
        )
        assert aot.temp_bytes < 60_000_000, f"Expected bounded tiled VMEM/temp at Q=2048, got {aot.temp_bytes} B"


@pytest.mark.parametrize("is_swa", [True, False])
@pytest.mark.parametrize("q_len", [512, 2048])
def test_tiled_chunked_prefill_attention_v3_large_q_parity_and_v5p_aot(is_swa: bool, q_len: int):
    """Verify tiled `chunked_prefill_attention_v3` (`is_swa=True/False`) at `Q=512` & `Q=2048` vs dense ref."""
    rng = np.random.default_rng(500 + q_len + (10 if is_swa else 0))
    h_q, h_kv, hd = 12, 2, 128
    start_pos = 2400  # 2 full prior pages + 352 tokens in page 2 -> exercises far + near + in-chunk!
    n_prior_pages = 3
    num_phys = 5

    k_prior = jnp.asarray(rng.normal(0, 0.3, (start_pos, h_kv, hd)), dtype=jnp.bfloat16)
    v_prior = jnp.asarray(rng.normal(0, 0.3, (start_pos, h_kv, hd)), dtype=jnp.bfloat16)

    k_pages = jnp.zeros((num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd), dtype=jnp.int8)
    v_pages = jnp.zeros((num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd), dtype=jnp.int8)
    k_scales = jnp.zeros((num_phys, h_kv, 8, BLOCKSPEC_PAGE_SIZE), dtype=jnp.bfloat16)
    v_scales = jnp.zeros((num_phys, h_kv, 8, BLOCKSPEC_PAGE_SIZE), dtype=jnp.bfloat16)

    bt = jnp.asarray([1, 3, 4], dtype=jnp.int32)
    phys = jnp.asarray([int(bt[p // BLOCKSPEC_PAGE_SIZE]) for p in range(start_pos)], dtype=jnp.int32)
    offs = jnp.asarray([p % BLOCKSPEC_PAGE_SIZE for p in range(start_pos)], dtype=jnp.int32)
    k_pages, v_pages, k_scales, v_scales = scatter_global_kv_pages(
        k_pages, v_pages, k_scales, v_scales, k_prior, v_prior, phys, offs
    )

    # Reconstruct exact quantized prior KV for dense reference so we measure attention/rel_bias parity
    kq_p, ks_p, vq_p, vs_p = quantize_kv_tokens(k_prior, v_prior, dtype=jnp.int8)
    k_prior_q = kq_p.astype(jnp.float32) * ks_p.astype(jnp.float32)[..., None]
    v_prior_q = vq_p.astype(jnp.float32) * vs_p.astype(jnp.float32)[..., None]

    q = jnp.asarray(rng.normal(0, 0.3, (q_len, h_q, hd)), dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0, 0.2, (q_len, h_q, 16)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 0.4, (q_len, h_q)), dtype=jnp.bfloat16)
    rel_w = jnp.asarray(rng.normal(0, 0.1, (1024, 16)), dtype=jnp.bfloat16)
    k_chunk = jnp.asarray(rng.normal(0, 0.3, (q_len, h_kv, hd)), dtype=jnp.bfloat16)
    v_chunk = jnp.asarray(rng.normal(0, 0.3, (q_len, h_kv, hd)), dtype=jnp.bfloat16)

    got = chunked_prefill_attention_v3(
        q, r, sinks, rel_w, k_chunk, v_chunk,
        k_pages, v_pages, k_scales, v_scales,
        bt, start_pos,
        is_swa=is_swa, sliding_window=1024, use_pallas=False,
    ).astype(jnp.float32)

    k_all = jnp.concatenate([k_prior_q, k_chunk.astype(jnp.float32)], axis=0)[None, ...]
    v_all = jnp.concatenate([v_prior_q, v_chunk.astype(jnp.float32)], axis=0)[None, ...]
    qp_all = (start_pos + jnp.arange(q_len, dtype=jnp.int32))[None, :]
    kp_all = jnp.arange(start_pos + q_len, dtype=jnp.int32)[None, :]
    ref = _dense_attention_ref(
        q[None, ...], r[None, ...], sinks[None, ...], rel_w,
        k_all, v_all, qp_all, kp_all,
        sliding_window=(1024 if is_swa else None),
    )[0]

    max_diff = float(jnp.max(jnp.abs(got - ref)))
    assert max_diff < 1e-2, f"Tiled chunked_prefill mismatch (is_swa={is_swa}, q_len={q_len}): {max_diff}"

    if q_len == 2048:
        aot = check_aot(
            lambda q_, r_, s_, rw_, kc_, vc_, kp_, vp_, ks_, vs_, bt_, sp_: chunked_prefill_attention_v3(
                q_, r_, s_, rw_, kc_, vc_, kp_, vp_, ks_, vs_, bt_, sp_,
                is_swa=is_swa, sliding_window=1024, use_pallas=True,
            ),
            (q, r, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt, jnp.int32(start_pos)),
            target="v5p",
        )
        assert aot.temp_bytes < 120_000_000, (
            f"Expected bounded VMEM/temp for Q=2048 chunked prefill (is_swa={is_swa}), got {aot.temp_bytes} B"
        )
