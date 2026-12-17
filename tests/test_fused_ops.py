"""Verification suite for VMEM-Fused v3 Operations (`src/torad_tpu/kernels/primitives/fused.py`).

Tests:
  1. `attn_res_mix_norm_v3`:
       - Zero-concat pure-JAX jaxpr check (no `(9, ...)` concat, no `blocks_normed` f32 cast) & parity.
       - Pallas TPU interpret parity (`detect_races=True`, `out_of_bounds_reads="raise"`) across
         aligned/unaligned token counts, `n_blocks in {0, 3, 8}`, `Q_m in {1, 3}`, with/without
         `norm_weight`, and both static & dynamic (`lax.scan`-traced) `has_attn_res`.
       - Mosaic `v5p` AOT compile at full Inkling 2 Small `D=4608, B=24, Q=8` (`Q_m=1` & `Q_m=3`).
  2. Free 64-Col Mega-GEMM Sink & Dynamic-Conv Packers / Splitters:
       - `pack_swa_qkvgrs_np` / `split_swa_qkvgrs` (`3776 + 12 -> 3840`)
       - `pack_glob_qgrs_np` / `split_glob_qgrs` (`3264 + 12 -> 3328`)
       - `pack_glob_kv_dyn_np` / `split_glob_kv_dyn` (`256 + 8 -> 384`)
       - Exact 128-lane alignment, bit-exact base W8A8 slices, and `max_abs < 5e-3` on sinks/dyn_conv.
  3. Fused DSpark RMSNorm + Full-Lane `pltpu.roll` NeoX RoPE & INT8 Context KV Two-Way Attention:
       - `dspark_rms_rope_v3` & `dspark_qk_rms_rope_v3`: CPU zero-concat view + Pallas `pltpu.roll`
         interpret parity (`< 1e-3`) vs `live_tpu_v3_runner.py` + `v5p` AOT compile.
       - `quantize_dspark_ctx_kv_i8` & `dspark_two_way_attn_v3`: BF16 exact parity (including empty
         `pos=0` context), INT8 deferred-1D-scale accuracy, and `v5p` AOT compile (BF16 & INT8).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.harness.local_check import check_aot, check_interpret
from torad_tpu.kernels.moe.w4a8 import W8A8DenseWeight, w8a8_dense_linear
from torad_tpu.kernels.primitives.fused import (
    DSPARK_ROPE_FREQ_BASE,
    GLOB_KV_DYN_PADDED_COLS,
    GLOB_QGRS_PADDED_COLS,
    LOG2E,
    NEG_INF,
    SWA_QKVGRS_PADDED_COLS,
    attn_res_mix_norm_v3,
    dspark_qk_rms_rope_v3,
    dspark_rms_rope_v3,
    dspark_two_way_attn_v3,
    pack_glob_kv_dyn_np,
    pack_glob_qgrs_np,
    pack_swa_qkvgrs_np,
    post_conv_res_q8_pallas_v3,
    quantize_dspark_ctx_kv_i8,
    split_glob_kv_dyn,
    split_glob_qgrs,
    split_swa_qkvgrs,
)
from torad_tpu.models.inkling2_small.numerics import _short_conv_1d
from torad_tpu.models.inkling2_small.config import HEAD_DIM, HIDDEN_SIZE, RMS_NORM_EPS


# ---------------------------------------------------------------------------
# Exact Reference Formulas from `src/torad_tpu/models/inkling2_small/numerics.py`
# ---------------------------------------------------------------------------
def _runner_rms_norm_ref(
    x: jax.Array, weight: jax.Array | None = None, eps: float = RMS_NORM_EPS
) -> jax.Array:
    xf = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    return y.astype(jnp.bfloat16)


def _runner_attn_res_mix_norm_ref(
    blocks_normed: jax.Array,
    n_blocks: jax.Array | int,
    cur: jax.Array,
    query: jax.Array,
    norm_weight: jax.Array | None = None,
    *,
    has_attn_res: jax.Array | bool | None = None,
    eps: float = RMS_NORM_EPS,
    squeeze_single: bool = False,
) -> jax.Array:
    """Exact unfused `_attn_res_mix` + `has_attn_res` + `_rms_norm` from `live_tpu_v3_runner.py`."""
    q_2d = query[None, :] if query.ndim == 1 else query
    q_m = q_2d.shape[0]
    cur_norm = _runner_rms_norm_ref(cur, None, eps).astype(jnp.float32)
    all_states = jnp.concatenate(
        [blocks_normed.astype(jnp.float32), cur_norm[None, ...]], axis=0
    )
    inv_sqrt_d = 1.0 / math.sqrt(float(cur.shape[-1]))
    scores = jnp.einsum("sbqd,md->msbq", all_states, q_2d.astype(jnp.float32)) * inv_sqrt_d
    n_stack = blocks_normed.shape[0]
    slot_ids = jnp.arange(n_stack + 1, dtype=jnp.int32)
    valid_slots = (slot_ids < jnp.asarray(n_blocks, dtype=jnp.int32)) | (slot_ids == n_stack)
    scores = jnp.where(valid_slots[None, :, None, None], scores, NEG_INF)
    weights = jax.nn.softmax(scores, axis=1)
    mixed = jnp.einsum("msbq,sbqd->mbqd", weights, all_states).astype(jnp.bfloat16)

    if has_attn_res is not None:
        mixed = jnp.where(jnp.asarray(has_attn_res), mixed, jnp.broadcast_to(cur[None, ...], mixed.shape))

    if norm_weight is not None:
        if norm_weight.ndim == 1:
            out = _runner_rms_norm_ref(mixed, norm_weight, eps)
        else:
            out = jnp.stack(
                [_runner_rms_norm_ref(mixed[m], norm_weight[m], eps) for m in range(q_m)],
                axis=0,
            )
    else:
        out = mixed.astype(jnp.bfloat16)

    return out[0] if squeeze_single else out


def _runner_rope_neox_ref(
    x: jax.Array, positions: jax.Array, freq_base: float = DSPARK_ROPE_FREQ_BASE
) -> jax.Array:
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (freq_base ** (jnp.arange(0, half, dtype=jnp.float32) * (2.0 / d)))
    angles = positions.astype(jnp.float32)[..., None, None] * inv_freq
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)
    xf = x.astype(jnp.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return jnp.concatenate([y1, y2], axis=-1).astype(jnp.bfloat16)


def _runner_dspark_two_way_attn_ref(
    q: jax.Array,
    k_blk: jax.Array,
    v_blk: jax.Array,
    k_ctx_l: jax.Array,
    v_ctx_l: jax.Array,
    ctx_valid: jax.Array,
) -> jax.Array:
    """Exact inline 2-way online-softmax DSpark attention from `live_tpu_v3_runner.py` L1498-1549."""
    bsz, block, h_q, head_dim = q.shape
    h_kv = k_blk.shape[2]
    gqa = h_q // h_kv
    scale = 1.0 / math.sqrt(head_dim)
    q_h = (
        q.reshape(bsz, block, h_kv, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, block * gqa, head_dim)
        .astype(jnp.bfloat16)
    )
    logits_ctx = (
        jnp.einsum("bhqd,bhkd->bhqk", q_h, k_ctx_l.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        * scale
    )
    logits_ctx = jnp.where(ctx_valid[:, None, None, :], logits_ctx, NEG_INF)
    m_ctx = jnp.max(logits_ctx, axis=-1)
    p_ctx = jnp.where(
        ctx_valid[:, None, None, :],
        jnp.exp2((logits_ctx - m_ctx[..., None]) * LOG2E),
        0.0,
    )
    l_ctx = jnp.sum(p_ctx, axis=-1)
    acc_ctx = jnp.einsum(
        "bhqk,bhkd->bhqd", p_ctx.astype(jnp.bfloat16), v_ctx_l.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )

    k_blk_t = k_blk.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
    v_blk_t = v_blk.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
    logits_blk = (
        jnp.einsum("bhqd,bhkd->bhqk", q_h, k_blk_t, preferred_element_type=jnp.float32)
        * scale
    )
    m_blk = jnp.max(logits_blk, axis=-1)
    p_blk = jnp.exp2((logits_blk - m_blk[..., None]) * LOG2E)
    l_blk = jnp.sum(p_blk, axis=-1)
    acc_blk = jnp.einsum(
        "bhqk,bhkd->bhqd", p_blk.astype(jnp.bfloat16), v_blk_t,
        preferred_element_type=jnp.float32,
    )

    m_all = jnp.maximum(m_ctx, m_blk)
    w_ctx = jnp.exp2((m_ctx - m_all) * LOG2E)
    w_blk = jnp.exp2((m_blk - m_all) * LOG2E)
    l_all = l_ctx * w_ctx + l_blk * w_blk
    a_out = (acc_ctx * w_ctx[..., None] + acc_blk * w_blk[..., None]) / jnp.maximum(l_all[..., None], 1e-12)
    return (
        a_out.reshape(bsz, h_kv, block, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, block, h_q, head_dim)
        .astype(jnp.bfloat16)
    )


def _make_attn_res_case(
    bsz: int,
    q_len: int,
    d: int,
    q_m: int,
    seed: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    raw_blocks = jnp.asarray(rng.normal(0, 0.8, (8, bsz, q_len, d)), dtype=jnp.bfloat16)
    blocks_normed = _runner_rms_norm_ref(raw_blocks, None, RMS_NORM_EPS)
    cur = jnp.asarray(rng.normal(0, 0.9, (bsz, q_len, d)), dtype=jnp.bfloat16)
    query = jnp.asarray(rng.normal(0, 0.2, (q_m, d)), dtype=jnp.float32)
    norm_w = jnp.asarray(rng.uniform(0.5, 1.5, (q_m, d) if q_m > 1 else (d,)), dtype=jnp.float32)
    return blocks_normed, cur, query, norm_w


# ===========================================================================
# 1. Tests for `attn_res_mix_norm_v3`
# ===========================================================================
def test_attn_res_mix_norm_v5p_aot():
    """Full Inkling 2 Small shape (`B=24, Q=8, D=4608`) Mosaic `v5p` AOT compile for `Q_m=1` & `Q_m=3`."""
    bsz, q_len, d = 24, 8, HIDDEN_SIZE

    # 1) Q_m = 1 (SWA attn with dynamic `has_attn_res` + `norm_weight`, `squeeze_single=True`)
    shapes_q1 = (
        jax.ShapeDtypeStruct((8, bsz, q_len, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((bsz, q_len, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, d), jnp.float32),
        jax.ShapeDtypeStruct((d,), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.bool_),
    )
    aot_q1 = check_aot(
        lambda b, nb, c, q, nw, har: attn_res_mix_norm_v3(
            b, nb, c, q, nw, has_attn_res=har, squeeze_single=True, use_pallas=True
        ),
        shapes_q1,
        target="v5p",
    )
    print(f"\n[attn_res_mix_norm_v3 Q_m=1 D=4608] {aot_q1.summary()}")
    assert aot_q1.generated_code_bytes > 0
    assert aot_q1.temp_bytes == 0

    # 2) Q_m = 1 without dynamic bool (`has_attn_res=None`, e.g. FFN & output norm) -> exact 0 B temp!
    aot_q1_static = check_aot(
        lambda b, nb, c, q, nw: attn_res_mix_norm_v3(
            b, nb, c, q, nw, squeeze_single=True, use_pallas=True
        ),
        shapes_q1[:5],
        target="v5p",
    )
    print(f"[attn_res_mix_norm_v3 Q_m=1 static D=4608] {aot_q1_static.summary()}")
    assert aot_q1_static.generated_code_bytes > 0
    assert aot_q1_static.temp_bytes == 0

    # 3) Q_m = 3 (Global Q/K/V 3-branch mix + per-branch RMSNorm `(3, 4608)`)
    shapes_q3 = (
        jax.ShapeDtypeStruct((8, bsz, q_len, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((bsz, q_len, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((3, d), jnp.float32),
        jax.ShapeDtypeStruct((3, d), jnp.float32),
    )
    aot_q3 = check_aot(
        lambda b, nb, c, q, nw: attn_res_mix_norm_v3(b, nb, c, q, nw, use_pallas=True),
        shapes_q3,
        target="v5p",
    )
    print(f"[attn_res_mix_norm_v3 Q_m=3 D=4608] {aot_q3.summary()}")
    assert aot_q3.generated_code_bytes > 0
    assert aot_q3.temp_bytes == 0


def test_attn_res_zero_concat_jax_no_9x_buffer_and_parity():
    """Verify zero-concat JAX path never materializes `(9, B, Q, D)` or casts `blocks_normed` to f32."""
    blocks_n, cur, query_3, norm_w_3 = _make_attn_res_case(bsz=2, q_len=8, d=512, q_m=3, seed=7)
    jaxpr = jax.make_jaxpr(
        lambda b, nb, c, q, nw: attn_res_mix_norm_v3(
            b, nb, c, q, nw, use_pallas=False
        )
    )(blocks_n, jnp.int32(5), cur, query_3, norm_w_3)

    for eqn in jaxpr.eqns:
        for out_v in eqn.outvars:
            aval_shape = getattr(out_v.aval, "shape", ())
            aval_dtype = getattr(out_v.aval, "dtype", None)
            assert aval_shape != (9, 2, 8, 512) and aval_shape != (9, 16, 512), (
                f"Unexpected 9-way concat buffer materialized: {eqn}"
            )
            assert not (aval_shape in ((8, 2, 8, 512), (8, 16, 512)) and aval_dtype == jnp.float32), (
                f"Unexpected f32 copy of blocks_normed materialized: {eqn}"
            )

    for n_blks in (0, 1, 4, 8):
        got = attn_res_mix_norm_v3(blocks_n, n_blks, cur, query_3, norm_w_3, use_pallas=False)
        ref = _runner_attn_res_mix_norm_ref(blocks_n, n_blks, cur, query_3, norm_w_3)
        np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("bsz,q_len", [(1, 1), (2, 7), (2, 8), (3, 8)])
@pytest.mark.parametrize("q_m,apply_norm", [(1, True), (1, False), (3, True), (3, False)])
@pytest.mark.parametrize("n_blocks", [0, 3, 8])
def test_attn_res_mix_norm_pallas_interpret_parity(bsz, q_len, q_m, apply_norm, n_blocks):
    """Pallas TPU interpret parity (`detect_races=True`, `OOB=raise`) vs `live_tpu_v3_runner.py`."""
    blocks_n, cur, query, norm_w = _make_attn_res_case(
        bsz=bsz, q_len=q_len, d=512, q_m=q_m, seed=bsz * 31 + q_len * 7 + q_m + n_blocks
    )
    nb_arr = jnp.int32(n_blocks)
    squeeze = q_m == 1 and apply_norm

    def _pallas(b, nb, c, q, nw):
        return attn_res_mix_norm_v3(
            b, nb, c, q, nw if apply_norm else None, squeeze_single=squeeze, use_pallas=True
        )

    def _ref(b, nb, c, q, nw):
        return _runner_attn_res_mix_norm_ref(
            b, nb, c, q, nw if apply_norm else None, squeeze_single=squeeze
        )

    res = check_interpret(
        _pallas,
        _ref,
        (blocks_n, nb_arr, cur, query, norm_w),
        rtol=1e-2,
        atol=1e-2,
    )
    assert res.passed, res.summary()


@pytest.mark.parametrize("has_ar_val", [False, True])
def test_attn_res_has_attn_res_static_and_dynamic_scan_parity(has_ar_val):
    """Verify both static Python `bool` and dynamic `jax.Array` `has_attn_res` (SWA layer 0 skip)."""
    blocks_n, cur, query_1, norm_w_1 = _make_attn_res_case(bsz=2, q_len=8, d=512, q_m=1, seed=99)
    nb = jnp.int32(4)

    ref = _runner_attn_res_mix_norm_ref(
        blocks_n, nb, cur, query_1, norm_w_1, has_attn_res=has_ar_val, squeeze_single=True
    )
    got_jax_static = attn_res_mix_norm_v3(
        blocks_n, nb, cur, query_1, norm_w_1,
        has_attn_res=has_ar_val, squeeze_single=True, use_pallas=False,
    )
    got_jax_dyn = attn_res_mix_norm_v3(
        blocks_n, nb, cur, query_1, norm_w_1,
        has_attn_res=jnp.bool_(has_ar_val), squeeze_single=True, use_pallas=False,
    )
    np.testing.assert_allclose(got_jax_static, ref, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(got_jax_dyn, ref, rtol=1e-2, atol=1e-2)

    # Pallas interpret check for BOTH static False/True and dynamic traced `has_attn_res`
    res_static = check_interpret(
        lambda b, n, c, q, nw: attn_res_mix_norm_v3(
            b, n, c, q, nw, has_attn_res=has_ar_val, squeeze_single=True, use_pallas=True
        ),
        lambda b, n, c, q, nw: _runner_attn_res_mix_norm_ref(
            b, n, c, q, nw, has_attn_res=has_ar_val, squeeze_single=True
        ),
        (blocks_n, nb, cur, query_1, norm_w_1),
        rtol=1e-2,
        atol=1e-2,
    )
    assert res_static.passed, res_static.summary()

    res_dyn = check_interpret(
        lambda b, n, c, q, nw, har: attn_res_mix_norm_v3(
            b, n, c, q, nw, has_attn_res=har, squeeze_single=True, use_pallas=True
        ),
        lambda b, n, c, q, nw, har: _runner_attn_res_mix_norm_ref(
            b, n, c, q, nw, has_attn_res=har, squeeze_single=True
        ),
        (blocks_n, nb, cur, query_1, norm_w_1, jnp.bool_(has_ar_val)),
        rtol=1e-2,
        atol=1e-2,
    )
    assert res_dyn.passed, res_dyn.summary()


# ===========================================================================
# 2. Tests for 64-Col Mega-GEMM Sink & Dynamic-Conv Packers / Splitters
# ===========================================================================
def test_mega_gemm_swa_qkvgrs_pack_and_split_accuracy():
    rng = np.random.default_rng(101)
    d = HIDDEN_SIZE  # 4608
    w_q = rng.normal(0, 0.015, (d, 1536)).astype(np.float32)
    w_g = rng.normal(0, 0.015, (d, 1536)).astype(np.float32)
    w_k = rng.normal(0, 0.015, (d, 256)).astype(np.float32)
    w_v = rng.normal(0, 0.015, (d, 256)).astype(np.float32)
    w_r = rng.normal(0, 0.015, (d, 192)).astype(np.float32)
    w_sink = rng.normal(0, 0.002, (d, 12)).astype(np.float32)

    wi8, wsc = pack_swa_qkvgrs_np(w_q, w_g, w_k, w_v, w_r, w_sink)
    assert wi8.shape == (d, SWA_QKVGRS_PADDED_COLS) == (4608, 3840)
    assert wi8.dtype == np.int8
    assert wsc.shape == (3840,) and wsc.dtype == np.float32
    assert wi8.shape[-1] % 128 == 0

    # Verify 2-arg (w_qkvgr, w_sink) & stacked (2, D, ...) forms give bit-for-bit identical arrays
    w_qkvgr = np.concatenate([w_q, w_g, w_k, w_v, w_r], axis=1)
    wi8_2, wsc_2 = pack_swa_qkvgrs_np(w_qkvgr, w_sink)
    np.testing.assert_array_equal(wi8, wi8_2)
    np.testing.assert_array_equal(wsc, wsc_2)
    wi8_st, wsc_st = pack_swa_qkvgrs_np(
        np.stack([w_qkvgr, w_qkvgr]), np.stack([w_sink, w_sink])
    )
    assert wi8_st.shape == (2, 4608, 3840) and wsc_st.shape == (2, 3840)
    np.testing.assert_array_equal(wi8_st[0], wi8)

    inp = _runner_rms_norm_ref(
        jnp.asarray(rng.normal(0, 1.0, (2, 8, d)), dtype=jnp.bfloat16),
        jnp.asarray(rng.uniform(0.6, 1.2, (d,)), dtype=jnp.float32),
    )
    out = w8a8_dense_linear(inp, W8A8DenseWeight(jnp.asarray(wi8), jnp.asarray(wsc)))
    q_p, g_p, k_p, v_p, r_p, sinks = split_swa_qkvgrs(out)
    assert (q_p.shape, g_p.shape, k_p.shape, v_p.shape, r_p.shape, sinks.shape) == (
        (2, 8, 1536), (2, 8, 1536), (2, 8, 256), (2, 8, 256), (2, 8, 192), (2, 8, 12),
    )

    # Base 3776 cols must match unfused W8A8 bit-for-bit!
    unfused_out = w8a8_dense_linear(
        inp, W8A8DenseWeight(jnp.asarray(wi8[:, :3776]), jnp.asarray(wsc[:3776]))
    )
    np.testing.assert_array_equal(q_p, unfused_out[..., 0:1536])
    np.testing.assert_array_equal(g_p, unfused_out[..., 1536:3072])
    np.testing.assert_array_equal(k_p, unfused_out[..., 3072:3328])
    np.testing.assert_array_equal(v_p, unfused_out[..., 3328:3584])
    np.testing.assert_array_equal(r_p, unfused_out[..., 3584:3776])

    # Sinks must match FP32 dot to < 5e-3 max_abs & > 0.9999 cosine
    ref_sinks = jnp.dot(inp.astype(jnp.float32), jnp.asarray(w_sink)).astype(jnp.bfloat16)
    diff = np.abs(np.asarray(sinks, np.float32) - np.asarray(ref_sinks, np.float32))
    cos = float(
        jnp.sum(sinks.astype(jnp.float32) * ref_sinks.astype(jnp.float32))
        / (jnp.linalg.norm(sinks.astype(jnp.float32)) * jnp.linalg.norm(ref_sinks.astype(jnp.float32)))
    )
    assert float(diff.max()) < 5e-3, f"SWA sinks max_abs={diff.max():.5f} >= 5e-3"
    assert cos > 0.9999, f"SWA sinks cos={cos:.6f}"


def test_mega_gemm_glob_qgrs_and_kv_dyn_pack_and_split_accuracy():
    rng = np.random.default_rng(202)
    d = HIDDEN_SIZE
    w_q = rng.normal(0, 0.015, (d, 1536)).astype(np.float32)
    w_g = rng.normal(0, 0.015, (d, 1536)).astype(np.float32)
    w_r = rng.normal(0, 0.015, (d, 192)).astype(np.float32)
    w_sink = rng.normal(0, 0.002, (d, 12)).astype(np.float32)
    w_k = rng.normal(0, 0.015, (d, 256)).astype(np.float32)
    k_conv_proj = rng.normal(0, 0.002, (d, 8)).astype(np.float32)

    qgrs_i8, qgrs_sc = pack_glob_qgrs_np(w_q, w_g, w_r, w_sink)
    assert qgrs_i8.shape == (d, GLOB_QGRS_PADDED_COLS) == (4608, 3328)
    assert qgrs_sc.shape == (3328,) and qgrs_i8.shape[-1] % 128 == 0

    kvd_i8, kvd_sc = pack_glob_kv_dyn_np(w_k, k_conv_proj)
    assert kvd_i8.shape == (d, GLOB_KV_DYN_PADDED_COLS) == (4608, 384)
    assert kvd_sc.shape == (384,) and kvd_i8.shape[-1] % 128 == 0

    inp = _runner_rms_norm_ref(
        jnp.asarray(rng.normal(0, 1.0, (2, 8, d)), dtype=jnp.bfloat16),
        jnp.asarray(rng.uniform(0.6, 1.2, (d,)), dtype=jnp.float32),
    )

    out_qgrs = w8a8_dense_linear(inp, W8A8DenseWeight(jnp.asarray(qgrs_i8), jnp.asarray(qgrs_sc)))
    q_p, g_p, r_p, sinks = split_glob_qgrs(out_qgrs)
    assert (q_p.shape, g_p.shape, r_p.shape, sinks.shape) == (
        (2, 8, 1536), (2, 8, 1536), (2, 8, 192), (2, 8, 12),
    )
    ref_sinks = jnp.dot(inp.astype(jnp.float32), jnp.asarray(w_sink)).astype(jnp.bfloat16)
    sinks_err = float(jnp.max(jnp.abs(sinks.astype(jnp.float32) - ref_sinks.astype(jnp.float32))))
    sinks_cos = float(
        jnp.sum(sinks.astype(jnp.float32) * ref_sinks.astype(jnp.float32))
        / (jnp.linalg.norm(sinks.astype(jnp.float32)) * jnp.linalg.norm(ref_sinks.astype(jnp.float32)))
    )
    assert sinks_err < 5e-3, f"Global sinks max_abs={sinks_err:.5f} >= 5e-3"
    assert sinks_cos > 0.9999, f"Global sinks cos={sinks_cos:.6f}"

    out_kvd = w8a8_dense_linear(inp, W8A8DenseWeight(jnp.asarray(kvd_i8), jnp.asarray(kvd_sc)))
    k_p, k_dyn = split_glob_kv_dyn(out_kvd)
    assert k_p.shape == (2, 8, 256)
    assert k_dyn.shape == (2, 8, 2, 4)

    unfused_k = w8a8_dense_linear(
        inp, W8A8DenseWeight(jnp.asarray(kvd_i8[:, :256]), jnp.asarray(kvd_sc[:256]))
    )
    np.testing.assert_array_equal(k_p, unfused_k)

    ref_dyn = jnp.dot(inp.astype(jnp.float32), jnp.asarray(k_conv_proj)).reshape(2, 8, 2, 4).astype(jnp.bfloat16)
    dyn_err = float(jnp.max(jnp.abs(k_dyn.astype(jnp.float32) - ref_dyn.astype(jnp.float32))))
    dyn_cos = float(
        jnp.sum(k_dyn.astype(jnp.float32) * ref_dyn.astype(jnp.float32))
        / (jnp.linalg.norm(k_dyn.astype(jnp.float32)) * jnp.linalg.norm(ref_dyn.astype(jnp.float32)))
    )
    assert dyn_err < 5e-3, f"Global kv_dyn max_abs={dyn_err:.5f} >= 5e-3"
    assert dyn_cos > 0.9999, f"Global kv_dyn cos={dyn_cos:.6f}"


# ===========================================================================
# 3. Tests for `dspark_rms_rope_v3` & `dspark_two_way_attn_v3`
# ===========================================================================
@pytest.mark.parametrize(
    "shape,pos_vals",
    [
        ((2, 8, 12, HEAD_DIM), [[0, 1, 2, 3, 4, 5, 6, 7], [291000, 291001, 291002, 291003, 291004, 291005, 291006, 291007]]),
        ((2, 8, 2, HEAD_DIM), [[1020, 1021, 1022, 1023, 1024, 1025, 1026, 1027], [7, 8, 9, 10, 11, 12, 13, 14]]),
        ((3, 1, 2, HEAD_DIM), [[0], [1024], [291000]]),
        ((11, 2, HEAD_DIM), list(range(500, 511))),
    ],
)
def test_dspark_rms_rope_v3_jax_and_pallas_parity(shape, pos_vals):
    """Exact `< 1e-3` parity of both CPU zero-concat and Pallas `pltpu.roll` vs `_rope_neox(_rms_norm)`."""
    rng = np.random.default_rng(303 + len(shape))
    x = jnp.asarray(rng.normal(0, 0.8, shape), dtype=jnp.bfloat16)
    nw = jnp.asarray(rng.uniform(0.5, 1.5, (HEAD_DIM,)), dtype=jnp.float32)
    pos = jnp.asarray(pos_vals, dtype=jnp.int32)

    ref = _runner_rope_neox_ref(_runner_rms_norm_ref(x, nw, RMS_NORM_EPS), pos, DSPARK_ROPE_FREQ_BASE)
    got_jax = dspark_rms_rope_v3(x, nw, pos, use_pallas=False)
    max_jax_err = float(jnp.max(jnp.abs(got_jax.astype(jnp.float32) - ref.astype(jnp.float32))))
    assert max_jax_err < 1e-3, f"CPU zero-concat RoPE max_abs={max_jax_err}"

    res = check_interpret(
        lambda xi, wi, pi: dspark_rms_rope_v3(xi, wi, pi, use_pallas=True),
        lambda xi, wi, pi: _runner_rope_neox_ref(_runner_rms_norm_ref(xi, wi, RMS_NORM_EPS), pi, DSPARK_ROPE_FREQ_BASE),
        (x, nw, pos),
        rtol=1e-3,
        atol=1e-3,
    )
    assert res.passed and res.max_abs_err < 1e-3, res.summary()


def test_dspark_qk_rms_rope_and_v5p_aot():
    """Verify paired Q+K helper & `v5p` AOT compilation of `dspark_rms_rope_v3`."""
    rng = np.random.default_rng(404)
    q = jnp.asarray(rng.normal(0, 0.7, (2, 8, 12, HEAD_DIM)), dtype=jnp.bfloat16)
    k = jnp.asarray(rng.normal(0, 0.7, (2, 8, 2, HEAD_DIM)), dtype=jnp.bfloat16)
    qw = jnp.asarray(rng.uniform(0.7, 1.3, (HEAD_DIM,)), dtype=jnp.float32)
    kw = jnp.asarray(rng.uniform(0.7, 1.3, (HEAD_DIM,)), dtype=jnp.float32)
    pos = jnp.asarray([[100 + i for i in range(8)], [50000 + i for i in range(8)]], dtype=jnp.int32)

    res_qk = check_interpret(
        lambda qi, ki, qwi, kwi, pi: dspark_qk_rms_rope_v3(qi, ki, qwi, kwi, pi, use_pallas=True),
        lambda qi, ki, qwi, kwi, pi: (
            _runner_rope_neox_ref(_runner_rms_norm_ref(qi, qwi, RMS_NORM_EPS), pi, DSPARK_ROPE_FREQ_BASE),
            _runner_rope_neox_ref(_runner_rms_norm_ref(ki, kwi, RMS_NORM_EPS), pi, DSPARK_ROPE_FREQ_BASE),
        ),
        (q, k, qw, kw, pos),
        rtol=1e-3,
        atol=1e-3,
    )
    assert res_qk.passed and res_qk.max_abs_err < 1e-3, res_qk.summary()

    # AOT on TPU v5p for single-tensor `dspark_rms_rope_v3` (both H=12 Q and H=2 K at B=24, Q=8)
    for h_heads in (12, 2):
        aot = check_aot(
            lambda xi, wi, pi: dspark_rms_rope_v3(xi, wi, pi, use_pallas=True),
            (
                jax.ShapeDtypeStruct((24, 8, h_heads, HEAD_DIM), jnp.bfloat16),
                jax.ShapeDtypeStruct((HEAD_DIM,), jnp.float32),
                jax.ShapeDtypeStruct((24, 8), jnp.int32),
            ),
            target="v5p",
        )
        print(f"\n[dspark_rms_rope_v3 H={h_heads} B=24 Q=8] {aot.summary()}")
        assert aot.generated_code_bytes > 0
        assert aot.temp_bytes < 4 * 1024**2

    aot_qk = check_aot(
        lambda qi, ki, qwi, kwi, pi: dspark_qk_rms_rope_v3(qi, ki, qwi, kwi, pi, use_pallas=True),
        (
            jax.ShapeDtypeStruct((24, 8, 12, HEAD_DIM), jnp.bfloat16),
            jax.ShapeDtypeStruct((24, 8, 2, HEAD_DIM), jnp.bfloat16),
            jax.ShapeDtypeStruct((HEAD_DIM,), jnp.float32),
            jax.ShapeDtypeStruct((HEAD_DIM,), jnp.float32),
            jax.ShapeDtypeStruct((24, 8), jnp.int32),
        ),
        target="v5p",
    )
    print(f"[dspark_qk_rms_rope_v3 Hq=12 Hkv=2 B=24 Q=8] {aot_qk.summary()}")
    assert aot_qk.generated_code_bytes > 0
    assert aot_qk.temp_bytes < 4 * 1024**2


@pytest.mark.parametrize("empty_ctx_first_batch", [False, True])
def test_dspark_two_way_attn_v3_bf16_and_int8_parity_and_aot(empty_ctx_first_batch):
    """Verify exact BF16 parity, INT8 deferred-1D-scale accuracy, and `v5p` AOT compile."""
    rng = np.random.default_rng(505 + int(empty_ctx_first_batch))
    bsz, block, h_q, h_kv, ctx_len = 2, 8, 12, 2, 256
    q = jnp.asarray(rng.normal(0, 0.5, (bsz, block, h_q, HEAD_DIM)), dtype=jnp.bfloat16)
    k_blk = jnp.asarray(rng.normal(0, 0.5, (bsz, block, h_kv, HEAD_DIM)), dtype=jnp.bfloat16)
    v_blk = jnp.asarray(rng.normal(0, 0.5, (bsz, block, h_kv, HEAD_DIM)), dtype=jnp.bfloat16)
    k_ctx = jnp.asarray(rng.normal(0, 0.5, (bsz, h_kv, ctx_len, HEAD_DIM)), dtype=jnp.bfloat16)
    v_ctx = jnp.asarray(rng.normal(0, 0.5, (bsz, h_kv, ctx_len, HEAD_DIM)), dtype=jnp.bfloat16)

    valid_np = rng.random((bsz, ctx_len)) < 0.75
    if empty_ctx_first_batch:
        valid_np[0, :] = False  # Anchor pos == 0 edge case: zero valid context tokens!
    ctx_valid = jnp.asarray(valid_np, dtype=jnp.bool_)

    # 1. BF16 exact parity against `live_tpu_v3_runner.py`
    ref_bf16 = _runner_dspark_two_way_attn_ref(q, k_blk, v_blk, k_ctx, v_ctx, ctx_valid)
    got_bf16 = dspark_two_way_attn_v3(q, k_blk, v_blk, k_ctx, v_ctx, ctx_valid)
    np.testing.assert_allclose(got_bf16, ref_bf16, rtol=1e-3, atol=1e-3)

    got_flat = dspark_two_way_attn_v3(q, k_blk, v_blk, k_ctx, v_ctx, ctx_valid, flatten_heads=True)
    assert got_flat.shape == (bsz, block, h_q * HEAD_DIM)
    np.testing.assert_array_equal(got_flat, got_bf16.reshape(bsz, block, h_q * HEAD_DIM))

    # 2. INT8 context KV quantization + deferred 1D scale multiplication
    k_i8, k_sc, v_i8, v_sc = quantize_dspark_ctx_kv_i8(k_ctx, v_ctx)
    assert k_i8.dtype == jnp.int8 and v_i8.dtype == jnp.int8
    assert k_sc.dtype == jnp.bfloat16 and v_sc.dtype == jnp.bfloat16
    assert k_i8.shape == k_ctx.shape and k_sc.shape == (bsz, h_kv, ctx_len)
    assert k_i8.nbytes * 2 == k_ctx.nbytes

    got_i8 = dspark_two_way_attn_v3(
        q, k_blk, v_blk, k_i8, v_i8, ctx_valid, k_ctx_sc=k_sc, v_ctx_sc=v_sc
    )
    i8_diff = np.abs(np.asarray(got_i8, np.float32) - np.asarray(ref_bf16, np.float32))
    i8_cos = float(
        jnp.sum(got_i8.astype(jnp.float32) * ref_bf16.astype(jnp.float32))
        / (jnp.linalg.norm(got_i8.astype(jnp.float32)) * jnp.linalg.norm(ref_bf16.astype(jnp.float32)))
    )
    assert float(i8_diff.max()) < 6e-3, f"INT8 ctx KV max_abs={i8_diff.max():.5f}"
    assert i8_cos > 0.9998, f"INT8 ctx KV cos={i8_cos:.6f}"

    # 3. `v5p` AOT compile (run once on the non-empty parametrization to keep suite crisp)
    if not empty_ctx_first_batch:
        b_aot, swa_ctx, glob_ctx = 24, 1024, 4096
        aot_bf16 = check_aot(
            lambda qi, kb, vb, kc, vc, cv: dspark_two_way_attn_v3(
                qi, kb, vb, kc, vc, cv, flatten_heads=True
            ),
            (
                jax.ShapeDtypeStruct((b_aot, 8, 12, HEAD_DIM), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_aot, 8, 2, HEAD_DIM), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_aot, 8, 2, HEAD_DIM), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_aot, 2, swa_ctx, HEAD_DIM), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_aot, 2, swa_ctx, HEAD_DIM), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_aot, swa_ctx), jnp.bool_),
            ),
            target="v5p",
        )
        aot_i8 = check_aot(
            lambda qi, kb, vb, kc, vc, cv, ks, vs: dspark_two_way_attn_v3(
                qi, kb, vb, kc, vc, cv, k_ctx_sc=ks, v_ctx_sc=vs, flatten_heads=True
            ),
            (
                jax.ShapeDtypeStruct((b_aot, 8, 12, HEAD_DIM), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_aot, 8, 2, HEAD_DIM), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_aot, 8, 2, HEAD_DIM), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_aot, 2, glob_ctx, HEAD_DIM), jnp.int8),
                jax.ShapeDtypeStruct((b_aot, 2, glob_ctx, HEAD_DIM), jnp.int8),
                jax.ShapeDtypeStruct((b_aot, glob_ctx), jnp.bool_),
                jax.ShapeDtypeStruct((b_aot, 2, glob_ctx), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_aot, 2, glob_ctx), jnp.bfloat16),
            ),
            target="v5p",
        )
        print(f"\n[dspark_two_way_attn_v3 BF16 ctx=1024] {aot_bf16.summary()}")
        print(f"[dspark_two_way_attn_v3 INT8 ctx=4096] {aot_i8.summary()}")
        assert aot_bf16.generated_code_bytes > 0
        assert aot_i8.generated_code_bytes > 0


# ===========================================================================
# 4. Tests for `post_conv_res_q8_pallas_v3` (Wave D-3: Q=8 Verify-8 PostConv + Residual)
# ===========================================================================
def _runner_post_conv_res_q8_ref(
    res: jax.Array,
    x: jax.Array,
    past_all_8: jax.Array,
    w_all: jax.Array,
    *,
    layer_idx: jax.Array | int,
    w_idx: jax.Array | int,
    add_residual: bool = True,
    return_past_out: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Exact unfused `_short_conv_1d` + residual add reference from `engine.py`."""
    past_3 = past_all_8[layer_idx, :, 0:3, :]  # (B, 3, D) bf16
    w_static = w_all[w_idx]                    # (8, D) f32 (rows 0..3 active)
    conv_bf16, x_win = _short_conv_1d(x, past_3, w_static, None)
    if add_residual:
        cur_out = (res.astype(jnp.float32) + conv_bf16.astype(jnp.float32)).astype(jnp.bfloat16)
    else:
        cur_out = conv_bf16
    if return_past_out:
        past_next_3 = x_win[:, 8:11, :]  # (B, 3, D) = [x5, x6, x7]
        past_out = jnp.pad(past_next_3, ((0, 0), (0, 5), (0, 0)))
        return cur_out, past_out
    return cur_out


def _make_post_conv_q8_case(
    bsz: int,
    d_dim: int,
    *,
    l_all: int = 6,
    l_w: int = 5,
    seed: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    res = jnp.asarray(rng.normal(0.0, 1.1, (bsz, 8, d_dim)), dtype=jnp.bfloat16)
    x = jnp.asarray(rng.normal(0.0, 0.9, (bsz, 8, d_dim)), dtype=jnp.bfloat16)

    # Populate padding rows 3..7 of past_all_8 and rows 4..7 of w_all with sentinel garbage
    # so any out-of-range row/tap leakage immediately fails parity!
    past_np = rng.normal(0.0, 0.8, (l_all, bsz, 8, d_dim)).astype(np.float32)
    past_np[:, :, 3:8, :] = 1234.0
    past_all_8 = jnp.asarray(past_np, dtype=jnp.bfloat16)

    w_np = rng.normal(0.0, 0.35, (l_w, 8, d_dim)).astype(np.float32)
    w_np[:, 4:8, :] = -999.0
    w_all = jnp.asarray(w_np, dtype=jnp.float32)
    return res, x, past_all_8, w_all


@pytest.mark.parametrize("bsz", [1, 2, 4, 24])
@pytest.mark.parametrize("d_dim", [256, 4608])
@pytest.mark.parametrize("add_residual", [True, False])
@pytest.mark.parametrize("return_past_out", [True, False])
def test_post_conv_res_q8_pallas_v3_interpret_parity(
    bsz: int,
    d_dim: int,
    add_residual: bool,
    return_past_out: bool,
):
    """Bit-exact Pallas TPU interpret parity (`detect_races=True`, `OOB=raise`) vs `_short_conv_1d`."""
    seed = 700 + bsz * 31 + d_dim + int(add_residual) * 3 + int(return_past_out) * 7
    res, x, past_all_8, w_all = _make_post_conv_q8_case(bsz, d_dim, seed=seed)
    if not add_residual:
        # Sentinel residual proves `res` is never read or leaked when `add_residual=False`!
        res = jnp.full_like(res, jnp.bfloat16(9999.0))
    layer_idx = 3
    w_idx = 2

    # JIT the reference so both ref and Pallas interpret run under identical XLA FP32 FMA rules
    # (matching production `@jax.jit` / `shard_map` execution -> bit-exact `max_abs_err == 0.0`!).
    ref_jit = jax.jit(
        lambda r, xi, pa, wa: _runner_post_conv_res_q8_ref(
            r,
            xi,
            pa,
            wa,
            layer_idx=layer_idx,
            w_idx=w_idx,
            add_residual=add_residual,
            return_past_out=return_past_out,
        )
    )

    result = check_interpret(
        lambda r, xi, pa, wa: post_conv_res_q8_pallas_v3(
            r,
            xi,
            pa,
            wa,
            layer_idx=layer_idx,
            w_idx=w_idx,
            add_residual=add_residual,
            return_past_out=return_past_out,
        ),
        ref_jit,
        (res, x, past_all_8, w_all),
        rtol=0.0,
        atol=0.0,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert result.passed and result.max_abs_err == 0.0, result.summary()


@pytest.mark.parametrize("d_dim", [128, 512, 1152])
def test_post_conv_res_q8_pallas_v3_dynamic_indices_and_tiling(d_dim: int):
    """Verify traced `jax.Array` `layer_idx`/`w_idx`, `bc in {128, 512, 1152}`, and zero-pad rows."""
    res, x, past_all_8, w_all = _make_post_conv_q8_case(bsz=2, d_dim=d_dim, seed=900 + d_dim)
    il = jnp.int32(4)
    wi = jnp.int32(3)

    @jax.jit
    def _run_kernel(r, xi, pa, wa, il_i, wi_i):
        return post_conv_res_q8_pallas_v3(
            r,
            xi,
            pa,
            wa,
            layer_idx=il_i,
            w_idx=wi_i,
            add_residual=True,
            return_past_out=True,
        )

    @jax.jit
    def _run_ref(r, xi, pa, wa, il_i, wi_i):
        return _runner_post_conv_res_q8_ref(
            r,
            xi,
            pa,
            wa,
            layer_idx=il_i,
            w_idx=wi_i,
            add_residual=True,
            return_past_out=True,
        )

    result = check_interpret(
        _run_kernel,
        _run_ref,
        (res, x, past_all_8, w_all, il, wi),
        rtol=0.0,
        atol=0.0,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert result.passed and result.max_abs_err == 0.0, result.summary()


def test_post_conv_res_q8_pallas_v5p_aot():
    """Mosaic `v5p` AOT compile check at `B=1` & `B=24`, `Q=8`, `D=4608` (`temp_bytes == 0`)."""
    d_dim = HIDDEN_SIZE
    for bsz in (1, 24):
        for add_residual in (True, False):
            for return_past_out in (False, True):
                aot = check_aot(
                    lambda r, xi, pa, wa, il, wi, ar=add_residual, rp=return_past_out: post_conv_res_q8_pallas_v3(
                        r,
                        xi,
                        pa,
                        wa,
                        layer_idx=il,
                        w_idx=wi,
                        add_residual=ar,
                        return_past_out=rp,
                    ),
                    (
                        jax.ShapeDtypeStruct((bsz, 8, d_dim), jnp.bfloat16),
                        jax.ShapeDtypeStruct((bsz, 8, d_dim), jnp.bfloat16),
                        jax.ShapeDtypeStruct((48, bsz, 8, d_dim), jnp.bfloat16),
                        jax.ShapeDtypeStruct((40, 8, d_dim), jnp.float32),
                        jax.ShapeDtypeStruct((), jnp.int32),
                        jax.ShapeDtypeStruct((), jnp.int32),
                    ),
                    target="v5p",
                )
                print(
                    f"\n[post_conv_res_q8_pallas_v3 B={bsz} D={d_dim} "
                    f"add={add_residual} past={return_past_out}] {aot.summary()}"
                )
                assert aot.generated_code_bytes > 0
                assert aot.temp_bytes == 0
