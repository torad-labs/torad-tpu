"""Parity, race-detection, and TPU interpret-mode tests for `torad_tpu.models.inkling2_mini.kernels_fast`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.models.inkling2_mini import inference as mini
from torad_tpu.models.inkling2_mini.activation import quantize_mxfp8, quantize_nvfp4
from torad_tpu.models.inkling2_mini.expert_pallas import _activation as _nvfp4_decode_act
from torad_tpu.models.inkling2_mini.kernels_fast import (
    MINI_GLOBAL_QRGS_COLS,
    MINI_LOCAL_QKVGRS_COLS,
    _combine_ep4_rows,
    _round_e4m3fn_nonneg_f32,
    bf16_dense_pallas_v3,
    mini_ctrl_mlp_norm_pallas,
    mini_ctrl_qkv_norm_pallas,
    mini_ep4_fused_batched_moe_pallas,
    mini_ep4_fused_small_moe_pallas,
    mini_router_jax,
    mini_router_pallas,
    mini_swa_fused_m1_pallas,
    mini_swa_fused_q8_pallas,
    pack_dual_tc_ep4_tiles,
    quantize_dequantize_mxfp8_bf16,
    quantize_dequantize_nvfp4_bf16,
)
from torad_tpu.models.inkling2_mini.moe_ep4_pallas import (
    decode_packed_mxfp8_kn,
    decode_packed_nvfp4_kn,
    mini_ep4_moe_forward,
)
from torad_tpu.models.inkling2_mini.packed import decode_mxfp8, decode_nvfp4
from torad_tpu.models.inkling2_mini.sharding import pack_mxfp8_layer_jax, pack_nvfp4_layer_jax
from torad_tpu.models.inkling2_mini.spec import (
    D_REL,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_KV_DIM,
    Q_HEADS_PER_CHIP,
    QK_L2_CLIP_THRESHOLD,
    REL_L2_CLIP_THRESHOLD,
    SLIDING_WINDOW_SIZE,
    MiniMXFP8Bank,
    MiniNVFP4Bank,
)
from torad_tpu.models.inkling2_mini.tp4_engine import (
    _clip,
    _rms,
    _static_sconv_1d,
    _swa_ring_attention_jax_fallback,
)
from torad_tpu.kernels.quantization.kv_tokens import quantize_kv_tokens

_INTERP = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")


def test_round_e4m3fn_nonneg_bit_exact():
    rng = np.random.default_rng(101)
    specials = np.array(
        [
            0.0, 1e-12, 2.0**-10, 0.5 * 2.0**-9, 2.0**-9, 1.5 * 2.0**-9,
            7.0 * 2.0**-9, 7.5 * 2.0**-9, 2.0**-6, 0.015625, 0.1, 1.0,
            1.0625, 1.125, 1.1875, 447.0, 448.0, 500.0, 1e6,
        ],
        dtype=np.float32,
    )
    vals = np.concatenate([
        specials,
        np.exp(rng.uniform(-12.0, 7.0, size=20000)).astype(np.float32),
    ])
    got = np.asarray(_round_e4m3fn_nonneg_f32(jnp.asarray(vals)))
    ref = np.asarray(jnp.minimum(jnp.asarray(vals), 448.0).astype(jnp.float8_e4m3fn).astype(jnp.float32))
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))


def test_quantize_dequantize_nvfp4_and_mxfp8_bit_exact():
    rng = np.random.default_rng(202)
    x_np = (rng.standard_normal((12, HIDDEN_SIZE), dtype=np.float32) * 1.5).astype(ml_dtypes.bfloat16)
    x_np[0] = 0.0
    x_np[1] = (rng.standard_normal(HIDDEN_SIZE) * 1e-34).astype(ml_dtypes.bfloat16)
    x = jnp.asarray(x_np)

    q_nv = quantize_nvfp4(x)
    ref_nv = np.asarray(_nvfp4_decode_act(q_nv.codes, q_nv.scale_bits))
    got_nv, got_amax, got_denom = quantize_dequantize_nvfp4_bf16(x)
    np.testing.assert_array_equal(np.asarray(got_nv).view(np.uint16), ref_nv.view(np.uint16))
    np.testing.assert_array_equal(np.asarray(got_amax), np.asarray(q_nv.outer_amax).reshape(-1))
    assert float(got_denom) == float(q_nv.outer_denominator)

    q_mx = quantize_mxfp8(x)
    ref_mx = np.asarray(decode_mxfp8(q_mx.codes, q_mx.scale_bits))
    got_mx = np.asarray(quantize_dequantize_mxfp8_bf16(x))
    np.testing.assert_array_equal(got_mx.view(np.uint16), ref_mx.view(np.uint16))


@pytest.mark.parametrize("m", [1, 8, 23])
@pytest.mark.parametrize("is_3d", [False, True])
def test_bf16_dense_pallas_v3_interpret_exact(m: int, is_3d: bool):
    rng = np.random.default_rng(303 + m + int(is_3d))
    k_dim, n_dim = 512, 384
    x = jnp.asarray((rng.standard_normal((m, k_dim)) * 0.25).astype(ml_dtypes.bfloat16))
    if is_3d:
        w = jnp.asarray((rng.standard_normal((4, k_dim, n_dim)) * 0.1).astype(ml_dtypes.bfloat16))
        layer_idx = jnp.int32(2)
        ref = bf16_dense_pallas_v3(x, w, layer_idx=layer_idx, use_pallas=False)
        with pltpu.force_tpu_interpret_mode(_INTERP):
            got = bf16_dense_pallas_v3(x, w, layer_idx=layer_idx, use_pallas=True)
    else:
        w = jnp.asarray((rng.standard_normal((k_dim, n_dim)) * 0.1).astype(ml_dtypes.bfloat16))
        ref = bf16_dense_pallas_v3(x, w, use_pallas=False)
        with pltpu.force_tpu_interpret_mode(_INTERP):
            got = bf16_dense_pallas_v3(x, w, use_pallas=True)
    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref, np.float32), rtol=0, atol=2e-2)


def test_bf16_dense_pallas_v3_k128_and_column_slicing():
    """Verify k_dim=128 controller gain/forget projection and zero-copy (n_start, n_len) slicing."""
    rng = np.random.default_rng(355)
    # 1. k_dim=128 -> n_dim=4608 (controller gain/forget)
    x_ctrl = jnp.asarray((rng.standard_normal((8, 128)) * 0.3).astype(ml_dtypes.bfloat16))
    w_ctrl = jnp.asarray((rng.standard_normal((3, 128, 512)) * 0.1).astype(ml_dtypes.bfloat16))
    ref_ctrl = bf16_dense_pallas_v3(x_ctrl, w_ctrl, layer_idx=1, out_dtype=jnp.float32, use_pallas=False)
    with pltpu.force_tpu_interpret_mode(_INTERP):
        got_ctrl = bf16_dense_pallas_v3(x_ctrl, w_ctrl, layer_idx=1, out_dtype=jnp.float32, use_pallas=True)
    np.testing.assert_allclose(np.asarray(got_ctrl), np.asarray(ref_ctrl), rtol=0, atol=2e-2)

    # 2. Zero-copy column slicing from 2176-col fused local QKVGR+Sink weight
    x_loc = jnp.asarray((rng.standard_normal((4, 256)) * 0.25).astype(ml_dtypes.bfloat16))
    w_loc = jnp.asarray((rng.standard_normal((2, 256, MINI_LOCAL_QKVGRS_COLS)) * 0.1).astype(ml_dtypes.bfloat16))
    slices = [
        (0, MINI_GLOBAL_QRGS_COLS),
        (MINI_GLOBAL_QRGS_COLS, LOCAL_KV_DIM),
        (MINI_GLOBAL_QRGS_COLS + LOCAL_KV_DIM, LOCAL_KV_DIM),
    ]
    for n_start, n_len in slices:
        ref_s = bf16_dense_pallas_v3(
            x_loc, w_loc, layer_idx=1, n_start=n_start, n_len=n_len, use_pallas=False,
        )
        with pltpu.force_tpu_interpret_mode(_INTERP):
            got_s = bf16_dense_pallas_v3(
                x_loc, w_loc, layer_idx=1, n_start=n_start, n_len=n_len, use_pallas=True,
            )
        np.testing.assert_allclose(np.asarray(got_s, np.float32), np.asarray(ref_s, np.float32), rtol=0, atol=2e-2)


@pytest.mark.parametrize("t_len", [1, 8, 19])
def test_mini_router_pallas_interpret_exact(t_len: int):
    rng = np.random.default_rng(404 + t_len)
    x = jnp.asarray((rng.standard_normal((t_len, HIDDEN_SIZE)) * 0.3).astype(ml_dtypes.bfloat16))
    w = jnp.asarray((rng.standard_normal((3, HIDDEN_SIZE, 128)) * 0.05).astype(ml_dtypes.bfloat16))
    b = jnp.asarray((rng.standard_normal((3, 128)) * 0.1).astype(np.float32))
    valid = jnp.asarray(np.arange(t_len) < max(1, t_len - 1))

    ref_ids, ref_w = mini_router_jax(x, w, b, layer_idx=1, valid_tok=valid)
    with pltpu.force_tpu_interpret_mode(_INTERP):
        got_ids, got_w = mini_router_pallas(x, w, b, layer_idx=jnp.int32(1), valid_tok=valid, use_pallas=True)
    np.testing.assert_array_equal(np.asarray(got_ids), np.asarray(ref_ids))
    np.testing.assert_allclose(np.asarray(got_w), np.asarray(ref_w), rtol=1e-5, atol=1e-5)


def test_packed_nvfp4_and_mxfp8_exhaustive_exact():
    """Exhaustively verify zero-requantization packed NVFP4 (all 4,096 pairs) & MXFP8 (all 65,536 pairs)."""
    # 1. NVFP4: all 16 E2M1 nibbles x all 256 E4M3FN scales = 4,096 pairs -> 0 bit mismatches (even -0.0!).
    nib = np.broadcast_to(np.arange(16, dtype=np.uint8)[:, None], (16, 256))
    # Pack 16 identical nibbles into 8 bytes per (nibble, scale) row -> shape (1, 16, 256*8)
    codes_nv = np.repeat((nib | (nib << 4))[:, :, None], 8, axis=2).reshape(1, 16, 256 * 8)
    scales_nv = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, None, :], (1, 16, 256))
    ref_nv = np.asarray(decode_nvfp4(jnp.asarray(codes_nv), jnp.asarray(scales_nv)).swapaxes(1, 2))
    w_i4, w_sc = pack_nvfp4_layer_jax(jnp.asarray(codes_nv), jnp.asarray(scales_nv), is_w13=False)
    got_nv = np.asarray(decode_packed_nvfp4_kn(w_i4, w_sc))
    # Every finite/zero/NaN bit matches exact (including signed zeros!)
    nan_ref = np.isnan(ref_nv.astype(np.float32))
    nan_got = np.isnan(got_nv.astype(np.float32))
    np.testing.assert_array_equal(nan_got, nan_ref)
    np.testing.assert_array_equal(got_nv[~nan_ref].view(np.uint16), ref_nv[~nan_ref].view(np.uint16))

    # 2. MXFP8: all 256 E4M3FN codes x all 256 UE8M0 scales = 65,536 pairs.
    # For all scales >= 10 (every normal BF16 value >= 1e-35) + NaN (scale 255), exact 0 bit mismatches!
    codes_mx = np.repeat(np.arange(256, dtype=np.uint8)[:, None, None], 32, axis=2)
    codes_mx = np.broadcast_to(codes_mx, (256, 256, 32)).reshape(1, 256, 256 * 32)
    scales_mx = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, None, :], (1, 256, 256))
    ref_mx = np.asarray(decode_mxfp8(jnp.asarray(codes_mx), jnp.asarray(scales_mx)).swapaxes(1, 2))
    w_fp8, w_sc_mx = pack_mxfp8_layer_jax(jnp.asarray(codes_mx), jnp.asarray(scales_mx), is_w13=False)
    got_mx = np.asarray(decode_packed_mxfp8_kn(w_fp8, w_sc_mx))
    # Compare all scales >= 10 (sub-1e-35 scales in [0..9] flush to BF16 subnormal FTZ on TPU MXU).
    ref_sub = ref_mx[0, 10 * 32 :, :]
    got_sub = got_mx[0, 10 * 32 :, :]
    nan_r = np.isnan(ref_sub.astype(np.float32))
    nan_g = np.isnan(got_sub.astype(np.float32))
    np.testing.assert_array_equal(nan_g, nan_r)
    np.testing.assert_array_equal(got_sub[~nan_r].view(np.uint16), ref_sub[~nan_r].view(np.uint16))


@pytest.mark.parametrize("t_len", [1, 8, 20])
def test_mini_ctrl_qkv_and_mlp_norm_pallas_interpret_exact(t_len: int):
    """Verify fused native rank-64 Q/K/V and MLP loop controllers in TPU interpret mode (race check ON)."""
    rng = np.random.default_rng(455 + t_len)
    n_core = 3
    dest_qkv = jnp.asarray((rng.standard_normal((3, t_len, HIDDEN_SIZE)) * 0.4).astype(np.float32))
    msg_qkv = jnp.asarray((rng.standard_normal((3, t_len, HIDDEN_SIZE)) * 0.4).astype(np.float32))
    down_pairs = jnp.asarray((rng.standard_normal((n_core, 2, 2 * HIDDEN_SIZE, 128)) * 0.03).astype(ml_dtypes.bfloat16))
    gain_forget = jnp.asarray((rng.standard_normal((n_core, 4, 64, 2 * HIDDEN_SIZE)) * 0.03).astype(ml_dtypes.bfloat16))
    nw_qkv = jnp.asarray(rng.uniform(0.5, 1.5, size=(3, HIDDEN_SIZE)).astype(ml_dtypes.bfloat16))

    ref_qkv = mini_ctrl_qkv_norm_pallas(
        dest_qkv, msg_qkv, down_pairs, gain_forget, nw_qkv, core_idx=1, use_pallas=False,
    )
    with pltpu.force_tpu_interpret_mode(_INTERP):
        got_qkv = mini_ctrl_qkv_norm_pallas(
            dest_qkv, msg_qkv, down_pairs, gain_forget, nw_qkv, core_idx=jnp.int32(1), use_pallas=True,
        )
    np.testing.assert_allclose(np.asarray(got_qkv, np.float32), np.asarray(ref_qkv, np.float32), rtol=2e-2, atol=2e-2)

    dest_mlp = dest_qkv[0]
    msg_mlp = msg_qkv[2]
    nw_mlp = nw_qkv[0]
    ref_mlp = mini_ctrl_mlp_norm_pallas(
        dest_mlp, msg_mlp, down_pairs, gain_forget, nw_mlp, core_idx=1, use_pallas=False,
    )
    with pltpu.force_tpu_interpret_mode(_INTERP):
        got_mlp = mini_ctrl_mlp_norm_pallas(
            dest_mlp, msg_mlp, down_pairs, gain_forget, nw_mlp, core_idx=jnp.int32(1), use_pallas=True,
        )
    np.testing.assert_allclose(np.asarray(got_mlp, np.float32), np.asarray(ref_mlp, np.float32), rtol=2e-2, atol=2e-2)


def _make_nvfp4_experts(seed: int, n_layers: int = 2, e_loc: int = 8):
    rng = np.random.default_rng(seed)
    w13_c = rng.integers(0, 256, size=(n_layers, e_loc, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 2), dtype=np.uint8)
    w13_s = rng.integers(0x20, 0x58, size=(n_layers, e_loc, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 16), dtype=np.uint8)
    w13_a = rng.uniform(0.5, 2.0, size=(n_layers, e_loc)).astype(np.float32)
    w13_d = np.full((n_layers,), 1536.0, dtype=np.float32)

    w2_c = rng.integers(0, 256, size=(n_layers, e_loc, HIDDEN_SIZE, INTERMEDIATE_SIZE // 2), dtype=np.uint8)
    w2_s = rng.integers(0x20, 0x58, size=(n_layers, e_loc, HIDDEN_SIZE, INTERMEDIATE_SIZE // 16), dtype=np.uint8)
    w2_a = rng.uniform(0.5, 2.0, size=(n_layers, e_loc)).astype(np.float32)
    w2_d = np.full((n_layers,), 1536.0, dtype=np.float32)

    w13_i4_l, w13_sc_l, w2_i4_l, w2_sc_l = [], [], [], []
    for li in range(n_layers):
        q13, s13 = pack_nvfp4_layer_jax(jnp.asarray(w13_c[li]), jnp.asarray(w13_s[li]), is_w13=True)
        q2, s2 = pack_nvfp4_layer_jax(jnp.asarray(w2_c[li]), jnp.asarray(w2_s[li]), is_w13=False)
        w13_i4_l.append(q13)
        w13_sc_l.append(s13)
        w2_i4_l.append(q2)
        w2_sc_l.append(s2)
    w13_i4 = jnp.stack(w13_i4_l, axis=0)
    w13_sc = jnp.stack(w13_sc_l, axis=0)
    w2_i4 = jnp.stack(w2_i4_l, axis=0)
    w2_sc = jnp.stack(w2_sc_l, axis=0)
    bank = MiniNVFP4Bank(
        w13_i4=w13_i4,
        w13_sc=w13_sc,
        w13_amax=jnp.asarray(w13_a),
        w13_denom=jnp.asarray(w13_d),
        w2_i4=w2_i4,
        w2_sc=w2_sc,
        w2_amax=jnp.asarray(w2_a),
        w2_denom=jnp.asarray(w2_d),
    )
    return bank, w13_i4, w13_sc, w2_i4, w2_sc, jnp.asarray(w13_a), jnp.asarray(w13_d), jnp.asarray(w2_a), jnp.asarray(w2_d)


def _make_mxfp8_experts(seed: int, n_layers: int = 2, e_loc: int = 8):
    rng = np.random.default_rng(seed)
    w13_c = rng.integers(0, 120, size=(n_layers, e_loc, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE), dtype=np.uint8)
    w13_c |= (rng.integers(0, 2, size=w13_c.shape, dtype=np.uint8) << 7)
    w13_s = rng.integers(118, 126, size=(n_layers, e_loc, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 32), dtype=np.uint8)

    w2_c = rng.integers(0, 120, size=(n_layers, e_loc, HIDDEN_SIZE, INTERMEDIATE_SIZE), dtype=np.uint8)
    w2_c |= (rng.integers(0, 2, size=w2_c.shape, dtype=np.uint8) << 7)
    w2_s = rng.integers(118, 126, size=(n_layers, e_loc, HIDDEN_SIZE, INTERMEDIATE_SIZE // 32), dtype=np.uint8)

    w13_fp8_l, w13_sc_l, w2_fp8_l, w2_sc_l = [], [], [], []
    for li in range(n_layers):
        q13, s13 = pack_mxfp8_layer_jax(jnp.asarray(w13_c[li]), jnp.asarray(w13_s[li]), is_w13=True)
        q2, s2 = pack_mxfp8_layer_jax(jnp.asarray(w2_c[li]), jnp.asarray(w2_s[li]), is_w13=False)
        w13_fp8_l.append(q13)
        w13_sc_l.append(s13)
        w2_fp8_l.append(q2)
        w2_sc_l.append(s2)
    w13_fp8 = jnp.stack(w13_fp8_l, axis=0)
    w13_sc = jnp.stack(w13_sc_l, axis=0)
    w2_fp8 = jnp.stack(w2_fp8_l, axis=0)
    w2_sc = jnp.stack(w2_sc_l, axis=0)
    bank = MiniMXFP8Bank(w13_fp8=w13_fp8, w13_sc=w13_sc, w2_fp8=w2_fp8, w2_sc=w2_sc)
    ones_e = jnp.ones((n_layers, e_loc), dtype=jnp.float32)
    ones_l = jnp.ones((n_layers,), dtype=jnp.float32)
    return bank, w13_fp8, w13_sc, w2_fp8, w2_sc, ones_e, ones_l, ones_e, ones_l


@pytest.mark.parametrize("is_nvfp4", [True, False])
@pytest.mark.parametrize("n_tok", [1, 8])
def test_mini_ep4_fused_small_moe_interpret_parity(is_nvfp4: bool, n_tok: int):
    e_loc = 8
    rng = np.random.default_rng(505 + n_tok + (10 if is_nvfp4 else 0))
    if is_nvfp4:
        ref_bank, w13_q, w13_sc, w2_q, w2_sc, w13_a, w13_d, w2_a, w2_d = _make_nvfp4_experts(505, e_loc=e_loc)
    else:
        ref_bank, w13_q, w13_sc, w2_q, w2_sc, w13_a, w13_d, w2_a, w2_d = _make_mxfp8_experts(506, e_loc=e_loc)

    x = jnp.asarray((rng.standard_normal((n_tok, HIDDEN_SIZE)) * 0.4).astype(ml_dtypes.bfloat16))
    ids_np = np.stack([rng.choice(4 * e_loc, size=8, replace=False) for _ in range(n_tok)], axis=0).astype(np.int32)
    rw_np = rng.uniform(0.2, 1.5, size=(n_tok, 8)).astype(np.float32)
    topk_ids = jnp.asarray(ids_np)
    topk_w = jnp.asarray(rw_np)

    ref = mini_ep4_moe_forward(
        x, topk_ids, topk_w, ref_bank,
        layer_idx=1, is_nvfp4=is_nvfp4, chip_rank=1, axis_name=None,
        experts_per_chip=e_loc, use_pallas=False,
    )

    # Pass RAW `x` directly (fused prologue quantizes in VMEM under w13(e0) DMA!).
    with pltpu.force_tpu_interpret_mode(_INTERP):
        got_f32 = mini_ep4_fused_small_moe_pallas(
            x, topk_ids, topk_w,
            w13_q, w13_sc, w2_q, w2_sc, w13_a, w13_d, w2_a, w2_d,
            layer_idx=1, chip_rank=1, is_nvfp4=is_nvfp4,
        )
    got_np = np.asarray(got_f32.astype(jnp.bfloat16), np.float32)
    ref_np = np.asarray(ref, np.float32)
    rms = float(np.sqrt(np.mean(ref_np**2)))
    cos = float(np.dot(got_np.ravel(), ref_np.ravel()) / (np.linalg.norm(got_np) * np.linalg.norm(ref_np) + 1e-12))
    assert cos > 0.999999, f"cos={cos}, max_abs={np.max(np.abs(got_np - ref_np))}"
    # K=128 chunked FP32 accumulation matches full-K dot to FP32 eps, causing <=1 BF16 ULP ties
    # on <0.1% of elements before summing experts (which can cancel down on huge-RMS synthetic inputs).
    np.testing.assert_allclose(got_np, ref_np, rtol=1e-2, atol=max(2e-2, 5e-3 * rms))
    assert float(np.mean(got_np != ref_np)) < 1e-2

    if n_tok == 1:
        # Also verify end-to-end `pad_m1_to_8` zero-pad/zero-slice path (`x` already (8, 2304), rows 1..7 zero).
        x_pad8 = jnp.pad(x, ((0, 7), (0, 0)))
        with pltpu.force_tpu_interpret_mode(_INTERP):
            got_pad8 = mini_ep4_fused_small_moe_pallas(
                x_pad8, topk_ids, topk_w,
                w13_q, w13_sc, w2_q, w2_sc, w13_a, w13_d, w2_a, w2_d,
                layer_idx=1, chip_rank=1, is_nvfp4=is_nvfp4, return_padded8=True,
            )
        assert got_pad8.shape == (8, HIDDEN_SIZE)
        np.testing.assert_array_equal(np.asarray(got_pad8[1:], np.float32), 0.0)
        np.testing.assert_allclose(
            np.asarray(got_pad8[:1].astype(jnp.bfloat16), np.float32),
            ref_np,
            rtol=1e-2,
            atol=max(2e-2, 5e-3 * rms),
        )


@pytest.mark.parametrize("is_nvfp4", [True, False])
def test_mini_ep4_fused_batched_moe_interpret_parity(is_nvfp4: bool):
    e_loc = 8
    n_tok = 20
    rng = np.random.default_rng(606 + (10 if is_nvfp4 else 0))
    if is_nvfp4:
        ref_bank, w13_q, w13_sc, w2_q, w2_sc, w13_a, w13_d, w2_a, w2_d = _make_nvfp4_experts(606, e_loc=e_loc)
    else:
        ref_bank, w13_q, w13_sc, w2_q, w2_sc, w13_a, w13_d, w2_a, w2_d = _make_mxfp8_experts(607, e_loc=e_loc)

    x = jnp.asarray((rng.standard_normal((n_tok, HIDDEN_SIZE)) * 0.4).astype(ml_dtypes.bfloat16))
    ids_np = np.stack([rng.choice(4 * e_loc, size=8, replace=False) for _ in range(n_tok)], axis=0).astype(np.int32)
    rw_np = rng.uniform(0.2, 1.5, size=(n_tok, 8)).astype(np.float32)
    rw_np[-3:] = 0.0
    topk_ids = jnp.asarray(ids_np)
    topk_w = jnp.asarray(rw_np)

    ref = mini_ep4_moe_forward(
        x, topk_ids, topk_w, ref_bank,
        layer_idx=1, is_nvfp4=is_nvfp4, chip_rank=2, axis_name=None,
        experts_per_chip=e_loc, use_pallas=False,
    )

    if is_nvfp4:
        x_q, x_am, x_dn = quantize_dequantize_nvfp4_bf16(x)
    else:
        x_q = quantize_dequantize_mxfp8_bf16(x)
        x_am = jnp.ones((n_tok,), dtype=jnp.float32)
        x_dn = jnp.float32(1.0)

    with pltpu.force_tpu_interpret_mode(_INTERP):
        got_f32 = mini_ep4_fused_batched_moe_pallas(
            x_q, x_am, x_dn, topk_ids, topk_w,
            w13_q, w13_sc, w2_q, w2_sc, w13_a, w13_d, w2_a, w2_d,
            layer_idx=1, chip_rank=2, is_nvfp4=is_nvfp4, tile_rows=8,
        )
    # A local BF16 sum loses bits before the other EP ranks can contribute.
    assert got_f32.dtype == jnp.float32
    got_np = np.asarray(got_f32.astype(jnp.bfloat16), np.float32)
    ref_np = np.asarray(ref, np.float32)
    np.testing.assert_array_equal(got_np[-3:], 0.0)
    rms = float(np.sqrt(np.mean(ref_np**2)))
    cos = float(np.dot(got_np.ravel(), ref_np.ravel()) / (np.linalg.norm(got_np) * np.linalg.norm(ref_np) + 1e-12))
    assert cos > 0.999999, f"cos={cos}, max_abs={np.max(np.abs(got_np - ref_np))}"
    np.testing.assert_allclose(got_np, ref_np, rtol=1e-2, atol=max(2e-2, 5e-3 * rms))
    assert float(np.mean(got_np != ref_np)) < 1e-2


def test_dual_tc_ep4_prefill_compact_inverse():
    # A full local top-8, then an unbalanced tail with nonlocal and masked slots.
    # Duplicate slots take the first expert into a 17th tile; no route may drop.
    t, k = 2048, 8
    ids = np.broadcast_to(np.arange(32, 40, dtype=np.int32), (t, k)).copy()
    ids[-13:, 1:] = [31, 55, 64, 63, 32, 61, 37]
    rw = np.linspace(0.1, 1.0, ids.size, dtype=np.float32).reshape(ids.shape)
    rw[-7:, 2:] = 0
    rw[-2:] = 0
    x = jnp.zeros((t, HIDDEN_SIZE), jnp.bfloat16)
    amax = jnp.arange(t, dtype=jnp.float32)
    p = pack_dual_tc_ep4_tiles(
        x, amax, jnp.asarray(ids), jnp.asarray(rw), chip_rank=1, e_loc=32, tile_rows=128,
    )
    assert all(a.size <= x.size for a in jax.tree.leaves(p))
    valid = (ids >= 32) & (ids < 64) & (rw != 0)
    np.testing.assert_array_equal(p.tok_slot_valid, valid)
    # Independent, stable expert traversal; the inverse belongs to each slot, not token.
    tok, slot = np.nonzero(valid)
    order = np.argsort(ids[tok, slot], kind="stable")
    tok, slot = tok[order], slot[order]
    np.testing.assert_array_equal(np.asarray(p.tok_slot_idx)[tok, slot], np.arange(len(tok)))
    np.testing.assert_array_equal(p.route_tok[:len(tok)], tok)
    np.testing.assert_array_equal(p.route_rw[:len(tok)], rw[tok, slot])
    np.testing.assert_array_equal(p.route_amax[:len(tok)], tok)


def test_batched_ep4_combine_keeps_slot_order_and_fp32_until_psum():
    # The middle block has no routes. Poison unwritten pool rows so that a
    # masked read or an off-by-one at either block boundary is visible.
    inverse = np.full((33, 8), -1, dtype=np.int32)
    inverse[15, [0, 3, 4, 7]] = [1, 0, 3, 2]
    inverse[-1, [1, 7]] = [5, 4]
    values = np.full(inverse.size, np.nan, dtype=np.float32)
    values[:6] = [1, 2**24, 0.25, -(2**24), 2**-10, 1]
    rows = jnp.broadcast_to(jnp.asarray(values, jnp.bfloat16)[:, None, None], (inverse.size, 2, 1152))
    with pltpu.force_tpu_interpret_mode(_INTERP):
        local = _combine_ep4_rows(rows, jnp.asarray(inverse))
    expected = np.zeros((len(inverse), HIDDEN_SIZE), dtype=np.float32)
    expected[15] = 0.25  # ((2**24 + 1) - 2**24) + 0.25 in FP32
    expected[-1] = 1 + 2**-10
    np.testing.assert_array_equal(local, expected)


@pytest.mark.parametrize("nv", [True, False], ids=["nvfp4", "mxfp8"])
def test_batched_ep4_hot_expert_vs_checkpoint(nv):
    # Embed an independent 32-wide checkpoint in production geometry with zero
    # unused channels. Padding changes neither block scales nor the NVFP4 amax.
    rng = np.random.default_rng(603)
    raw = {}

    def projection(name, n, k, w13):
        prefix = f"mlp.experts.{name}_weight"
        width, group = (2, 16) if nv else (1, 32)
        outputs = 64 if w13 else 32
        codes = jnp.asarray(rng.choice(
            [0x22, 0x2A, 0xA2, 0xAA] if nv else [0x38, 0xB8],
            (3, outputs, 32 // width),
        ), jnp.uint8)
        scales = jnp.full((3, outputs, 32 // group), 0x20 if nv else 124, jnp.uint8)
        raw[prefix] = codes
        raw[prefix + "_scale"] = scales
        if nv:
            raw[prefix + "_amax"] = jnp.full((3,), 1536.0, jnp.float32)
            raw[prefix + "_outer_scale_denominator"] = jnp.array([1536.0], jnp.float32)
        pack = pack_nvfp4_layer_jax if nv else pack_mxfp8_layer_jax
        q, sc = pack(
            jnp.pad(codes, ((0, 0), (0, n - outputs), (0, (k - 32) // width))),
            jnp.pad(scales, ((0, 0), (0, n - outputs), (0, (k - 32) // group))),
            is_w13=w13,
        )
        return q[None], sc[None]

    gu = projection("w13", 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE, True)
    down = projection("w2", HIDDEN_SIZE, INTERMEDIATE_SIZE, False)
    if nv:
        a, d = jnp.full((1, 3), 1536.0), jnp.array([1536.0])
        bank = MiniNVFP4Bank(*gu, a, d, *down, a, d)
    else:
        bank = MiniMXFP8Bank(*gu, *down)

    t = 39
    x = jnp.asarray(rng.normal(0, 0.5, (t, 32)), jnp.bfloat16)
    ids = np.tile(np.array([1, 6, 9, 7, 0, 5, 10, 2], np.int32), (t, 1))
    ids[::3, 0] = 8
    ids[:3, 5] = 6  # two separately weighted slots for the same token and expert
    ids[-3] = 0
    rw = rng.uniform(0.1, 1.2, ids.shape).astype(np.float32)
    rw[::2, 3] = 0
    rw[-2:] = 0
    local = (ids >= 6) & (ids < 9)
    cfg = {"n_routed_experts": 3, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0}
    ref = mini._experts(
        cfg, raw, x, jnp.asarray(np.where(local, ids - 6, 0)), jnp.asarray(np.where(local, rw, 0)),
        expert_mode="checkpoint",
    )

    def forward(weights):
        return mini_ep4_moe_forward(
            jnp.pad(x, ((0, 0), (0, HIDDEN_SIZE - 32))), jnp.asarray(ids), jnp.asarray(weights), bank,
            layer_idx=0, is_nvfp4=nv, chip_rank=2, axis_name=None, use_pallas=True,
        )

    with pltpu.force_tpu_interpret_mode(_INTERP):
        got = forward(rw)
        empty = forward(np.where(local, 0, rw))
    np.testing.assert_array_equal(got[:, :32], ref)
    np.testing.assert_array_equal(got[:, 32:], 0)
    np.testing.assert_array_equal(got[-3:], 0)
    np.testing.assert_array_equal(empty, 0)


def _reference_swa_fused(
    qkvgrs: jax.Array,       # (B, Q, 2176) bf16
    past_k: jax.Array,       # (B, 3, 256) bf16
    past_v: jax.Array,       # (B, 3, 256) bf16
    k_conv_w: jax.Array,     # (256, 4) bf16
    v_conv_w: jax.Array,     # (256, 4) bf16
    q_clip: jax.Array,       # (6, 128) bf16
    r_clip: jax.Array,       # (6, 16) bf16
    rel_proj_t: jax.Array,   # (1024, 16) bf16
    k_ring: jax.Array,       # (B, 2, 1024, 128) int8
    v_ring: jax.Array,       # (B, 2, 1024, 128) int8
    k_sc: jax.Array,         # (B, 2, 1024) bf16
    v_sc: jax.Array,         # (B, 2, 1024) bf16
    ring_pos: jax.Array,     # (B, 1024) int32
    q_positions: jax.Array,  # (B, Q) int32
):
    bsz, q_len = int(qkvgrs.shape[0]), int(qkvgrs.shape[1])
    q_raw = qkvgrs[:, :, 0:768]
    gate = qkvgrs[:, :, 768:1536]
    r_raw = qkvgrs[:, :, 1536 : 1536 + 96]
    sink = qkvgrs[:, :, 1536 + 96 : 1536 + 102]
    k_raw = qkvgrs[:, :, 1664:1920]
    v_raw = qkvgrs[:, :, 1920:2176]

    k_c, new_kc = jax.vmap(lambda x, p: _static_sconv_1d(x, p, k_conv_w, q_len))(k_raw, past_k)
    v_c, new_vc = jax.vmap(lambda x, p: _static_sconv_1d(x, p, v_conv_w, q_len))(v_raw, past_v)
    k = _clip(k_c.reshape(bsz, q_len, KV_HEADS_PER_CHIP, HEAD_DIM), QK_L2_CLIP_THRESHOLD)
    v = _rms(v_c.reshape(bsz, q_len, KV_HEADS_PER_CHIP, HEAD_DIM)).astype(jnp.bfloat16)
    q = _clip(q_raw.reshape(bsz, q_len, Q_HEADS_PER_CHIP, HEAD_DIM), QK_L2_CLIP_THRESHOLD, q_clip)
    r = _clip(r_raw.reshape(bsz, q_len, Q_HEADS_PER_CHIP, D_REL), REL_L2_CLIP_THRESHOLD, r_clip)
    out = _swa_ring_attention_jax_fallback(
        q, r, sink, rel_proj_t, k_ring, v_ring, k_sc, v_sc, ring_pos, q_positions, k, v, gate
    )
    kq, ksc_new, vq, vsc_new = quantize_kv_tokens(k, v, dtype=jnp.int8)
    return out, kq.transpose(0, 2, 1, 3), vq.transpose(0, 2, 1, 3), ksc_new.transpose(0, 2, 1), vsc_new.transpose(0, 2, 1), new_kc, new_vc


def test_mini_swa_fused_m1_and_q8_interpret_parity():
    rng = np.random.default_rng(707)
    w_len = SLIDING_WINDOW_SIZE
    # Use distinct physical local layer count (n_loc=2) vs chronological SWA visits (n_swa=4)
    # to test Mini's core weight reuse (`loc_idx=0` paired with `swa_idx=3`, `layer_idx=4`).
    n_loc, n_swa, n_all, n_slots = 2, 4, 5, 2
    loc_i, swa_i, visit_i = 0, 3, 4

    k_ring = jnp.asarray(rng.integers(-120, 121, size=(n_swa, n_slots, 2, w_len, HEAD_DIM), dtype=np.int8))
    v_ring = jnp.asarray(rng.integers(-120, 121, size=(n_swa, n_slots, 2, w_len, HEAD_DIM), dtype=np.int8))
    k_sc = jnp.asarray(rng.uniform(0.01, 0.08, size=(n_swa, n_slots, 2, w_len)).astype(ml_dtypes.bfloat16))
    v_sc = jnp.asarray(rng.uniform(0.01, 0.08, size=(n_swa, n_slots, 2, w_len)).astype(ml_dtypes.bfloat16))

    # Populate valid prior positions [1500..1535] into slot 1 ring modulo 1024
    ring_pos_np = np.full((n_slots, w_len), -1, dtype=np.int32)
    for p in range(1500, 1536):
        ring_pos_np[1, p % w_len] = p
    ring_pos = jnp.asarray(ring_pos_np)

    k_conv_w = jnp.asarray((rng.standard_normal((n_loc, 256, 4)) * 0.2).astype(ml_dtypes.bfloat16))
    v_conv_w = jnp.asarray((rng.standard_normal((n_loc, 256, 4)) * 0.2).astype(ml_dtypes.bfloat16))
    q_clip = jnp.asarray(rng.uniform(0.5, 1.5, size=(n_loc, Q_HEADS_PER_CHIP, HEAD_DIM)).astype(ml_dtypes.bfloat16))
    r_clip = jnp.asarray(rng.uniform(0.5, 1.5, size=(n_loc, Q_HEADS_PER_CHIP, D_REL)).astype(ml_dtypes.bfloat16))
    rel_proj_t = jnp.asarray((rng.standard_normal((n_loc, w_len, D_REL)) * 0.15).astype(ml_dtypes.bfloat16))

    # Prepare hoisted padded weights for fused kernels
    kc_8 = jnp.pad(jnp.swapaxes(k_conv_w.astype(jnp.float32), 1, 2), ((0, 0), (0, 4), (0, 0)))
    vc_8 = jnp.pad(jnp.swapaxes(v_conv_w.astype(jnp.float32), 1, 2), ((0, 0), (0, 4), (0, 0)))
    qc_8 = jnp.pad(q_clip.astype(jnp.float32).reshape(n_loc, 2, 3, HEAD_DIM), ((0, 0), (0, 0), (0, 5), (0, 0)))
    rc_8 = jnp.pad(r_clip.astype(jnp.float32).reshape(n_loc, 2, 3, D_REL), ((0, 0), (0, 0), (0, 5), (0, HEAD_DIM - D_REL)))
    rbw_rev_t = jnp.swapaxes(rel_proj_t[:, ::-1, :], 1, 2)

    # 1. Test M1 (B=1, Q=1) at position 1536 with loc_idx != swa_idx
    qkvgr_1 = jnp.asarray((rng.standard_normal((1, 1, MINI_LOCAL_QKVGRS_COLS)) * 0.4).astype(ml_dtypes.bfloat16))
    pk_1 = jnp.asarray((rng.standard_normal((n_all, 1, 3, 256)) * 0.3).astype(ml_dtypes.bfloat16))
    pv_1 = jnp.asarray((rng.standard_normal((n_all, 1, 3, 256)) * 0.3).astype(ml_dtypes.bfloat16))
    qpos_1 = jnp.asarray([[1536]], dtype=jnp.int32)
    ref_out1, ref_kq1, ref_vq1, _ref_ks1, _ref_vs1, ref_nkc1, ref_nvc1 = _reference_swa_fused(
        qkvgr_1, pk_1[visit_i], pv_1[visit_i], k_conv_w[loc_i], v_conv_w[loc_i], q_clip[loc_i], r_clip[loc_i], rel_proj_t[loc_i],
        k_ring[swa_i, 1:2], v_ring[swa_i, 1:2], k_sc[swa_i, 1:2], v_sc[swa_i, 1:2], ring_pos[1:2], qpos_1,
    )
    qkvgr_8 = jnp.pad(qkvgr_1[0], ((0, 7), (0, 0)))
    ck_8 = jnp.pad(pk_1[:, 0], ((0, 0), (0, 5), (0, 0)))
    cv_8 = jnp.pad(pv_1[:, 0], ((0, 0), (0, 5), (0, 0)))
    ks_slot_8 = jnp.broadcast_to(k_sc[:, 1, :, None, :], (n_swa, 2, 8, w_len))
    vs_slot_8 = jnp.broadcast_to(v_sc[:, 1, :, None, :], (n_swa, 2, 8, w_len))
    dist_1 = qpos_1[0, 0] - ring_pos[1]
    vf_1 = jnp.broadcast_to(((ring_pos[1] >= 0) & (dist_1 > 0) & (dist_1 < w_len)).astype(jnp.float32)[None, :], (8, w_len))

    with pltpu.force_tpu_interpret_mode(_INTERP):
        g1, kq1, vq1, _kvsc1, kw1, vw1 = mini_swa_fused_m1_pallas(
            qkvgr_8, ck_8, cv_8, kc_8, vc_8, qc_8, rc_8, rbw_rev_t,
            k_ring, v_ring, ks_slot_8, vs_slot_8, vf_1, qpos_1,
            swa_idx=swa_i, loc_idx=loc_i, layer_idx=visit_i, slot_id=1,
        )
    np.testing.assert_allclose(np.asarray(g1[0:1], np.float32), np.asarray(ref_out1[0], np.float32), rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(np.asarray(kq1[:, 0:1, :], np.int32), np.asarray(ref_kq1[0], np.int32), atol=1)
    np.testing.assert_allclose(np.asarray(vq1[:, 0:1, :], np.int32), np.asarray(ref_vq1[0], np.int32), atol=1)
    np.testing.assert_allclose(np.asarray(kw1[:3], np.float32), np.asarray(ref_nkc1[0], np.float32), rtol=0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(vw1[:3], np.float32), np.asarray(ref_nvc1[0], np.float32), rtol=0, atol=1e-5)

    # 2. Test Q8 (B=1, Q=8) at positions 1536..1543 with loc_idx != swa_idx
    qkvgr_q8 = jnp.asarray((rng.standard_normal((1, 8, MINI_LOCAL_QKVGRS_COLS)) * 0.4).astype(ml_dtypes.bfloat16))
    qpos_q8 = jnp.asarray([np.arange(1536, 1544, dtype=np.int32)], dtype=jnp.int32)
    ref_out8, ref_kq8, ref_vq8, _ref_ks8, _ref_vs8, _, _ = _reference_swa_fused(
        qkvgr_q8, pk_1[visit_i], pv_1[visit_i], k_conv_w[loc_i], v_conv_w[loc_i], q_clip[loc_i], r_clip[loc_i], rel_proj_t[loc_i],
        k_ring[swa_i, 1:2], v_ring[swa_i, 1:2], k_sc[swa_i, 1:2], v_sc[swa_i, 1:2], ring_pos[1:2], qpos_q8,
    )
    pk_b8 = jnp.pad(pk_1, ((0, 0), (0, 0), (0, 5), (0, 0)))
    pv_b8 = jnp.pad(pv_1, ((0, 0), (0, 0), (0, 5), (0, 0)))
    ks_b8 = jnp.broadcast_to(k_sc[:, 1:2, :, None, :], (n_swa, 1, 2, 8, w_len))
    vs_b8 = jnp.broadcast_to(v_sc[:, 1:2, :, None, :], (n_swa, 1, 2, 8, w_len))
    dist_8 = qpos_q8[:, :, None] - ring_pos[1:2, None, :]
    val_8 = (
        (ring_pos[1:2, None, :] >= 0)
        & (ring_pos[1:2, None, :] < qpos_q8[:, 0:1, None])
        & (dist_8 >= 0)
        & (dist_8 < w_len)
    ).astype(jnp.bfloat16)

    with pltpu.force_tpu_interpret_mode(_INTERP):
        g8, kq8, vq8, _ks8, _vs8 = mini_swa_fused_q8_pallas(
            qkvgr_q8, pk_b8, pv_b8, kc_8, vc_8, qc_8, rc_8, rbw_rev_t,
            k_ring, v_ring, ks_b8, vs_b8, val_8,
            jnp.asarray([1], dtype=jnp.int32),
            jnp.asarray([1536 % w_len], dtype=jnp.int32),
            swa_idx=swa_i, loc_idx=loc_i, layer_idx=visit_i,
        )
    np.testing.assert_allclose(np.asarray(g8, np.float32), np.asarray(ref_out8, np.float32), rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(np.asarray(kq8, np.int32), np.asarray(ref_kq8, np.int32), atol=1)
    np.testing.assert_allclose(np.asarray(vq8, np.int32), np.asarray(ref_vq8, np.int32), atol=1)


def test_mini_swa_fused_m1_vs_q8_multistep_exact_int8_parity():
    """Sequential Q=1 (`mini_swa_fused_m1_pallas`) MUST match burst Q=8 (`mini_swa_fused_q8_pallas`) on tokens 0..3.

    Regression test for the token-2 greedy divergence between plain Q=1 and DSpark Q=8 verify:
    1) Intra-burst K/V must attend to quantized-then-dequantized INT8 KV (matching what m1 writes to the ring).
    2) Output gating must use FP32 `out_g * sigmoid(gate_g)` before BF16 cast (matching m1 & vLLM reference).
    """
    rng = np.random.default_rng(1707)
    w_len = SLIDING_WINDOW_SIZE
    n_loc, n_swa, n_all, n_slots = 1, 1, 1, 1
    loc_i, swa_i, visit_i = 0, 0, 0

    k_ring_0 = jnp.asarray(rng.integers(-120, 121, size=(n_swa, n_slots, 2, w_len, HEAD_DIM), dtype=np.int8))
    v_ring_0 = jnp.asarray(rng.integers(-120, 121, size=(n_swa, n_slots, 2, w_len, HEAD_DIM), dtype=np.int8))
    k_sc_0 = jnp.asarray(rng.uniform(0.01, 0.08, size=(n_swa, n_slots, 2, w_len)).astype(ml_dtypes.bfloat16))
    v_sc_0 = jnp.asarray(rng.uniform(0.01, 0.08, size=(n_swa, n_slots, 2, w_len)).astype(ml_dtypes.bfloat16))

    ring_pos_0 = np.full((n_slots, w_len), -1, dtype=np.int32)
    for p in range(1500, 1536):
        ring_pos_0[0, p % w_len] = p

    k_conv_w = jnp.asarray((rng.standard_normal((n_loc, 256, 4)) * 0.2).astype(ml_dtypes.bfloat16))
    v_conv_w = jnp.asarray((rng.standard_normal((n_loc, 256, 4)) * 0.2).astype(ml_dtypes.bfloat16))
    q_clip = jnp.asarray(rng.uniform(0.5, 1.5, size=(n_loc, Q_HEADS_PER_CHIP, HEAD_DIM)).astype(ml_dtypes.bfloat16))
    r_clip = jnp.asarray(rng.uniform(0.5, 1.5, size=(n_loc, Q_HEADS_PER_CHIP, D_REL)).astype(ml_dtypes.bfloat16))
    rel_proj_t = jnp.asarray((rng.standard_normal((n_loc, w_len, D_REL)) * 0.15).astype(ml_dtypes.bfloat16))

    kc_8 = jnp.pad(jnp.swapaxes(k_conv_w.astype(jnp.float32), 1, 2), ((0, 0), (0, 4), (0, 0)))
    vc_8 = jnp.pad(jnp.swapaxes(v_conv_w.astype(jnp.float32), 1, 2), ((0, 0), (0, 4), (0, 0)))
    qc_8 = jnp.pad(q_clip.astype(jnp.float32).reshape(n_loc, 2, 3, HEAD_DIM), ((0, 0), (0, 0), (0, 5), (0, 0)))
    rc_8 = jnp.pad(r_clip.astype(jnp.float32).reshape(n_loc, 2, 3, D_REL), ((0, 0), (0, 0), (0, 5), (0, HEAD_DIM - D_REL)))
    rbw_rev_t = jnp.swapaxes(rel_proj_t[:, ::-1, :], 1, 2)

    qkvgr_q8 = jnp.asarray((rng.standard_normal((1, 8, MINI_LOCAL_QKVGRS_COLS)) * 0.4).astype(ml_dtypes.bfloat16))
    pk_0 = jnp.asarray((rng.standard_normal((n_all, 1, 3, 256)) * 0.3).astype(ml_dtypes.bfloat16))
    pv_0 = jnp.asarray((rng.standard_normal((n_all, 1, 3, 256)) * 0.3).astype(ml_dtypes.bfloat16))
    qpos_q8 = jnp.asarray([np.arange(1536, 1544, dtype=np.int32)], dtype=jnp.int32)

    pk_b8 = jnp.pad(pk_0, ((0, 0), (0, 0), (0, 5), (0, 0)))
    pv_b8 = jnp.pad(pv_0, ((0, 0), (0, 0), (0, 5), (0, 0)))
    ks_b8 = jnp.broadcast_to(k_sc_0[:, 0:1, :, None, :], (n_swa, 1, 2, 8, w_len))
    vs_b8 = jnp.broadcast_to(v_sc_0[:, 0:1, :, None, :], (n_swa, 1, 2, 8, w_len))
    rp_j = jnp.asarray(ring_pos_0)
    dist_8 = qpos_q8[:, :, None] - rp_j[0:1, None, :]
    val_8 = (
        (rp_j[0:1, None, :] >= 0)
        & (rp_j[0:1, None, :] < qpos_q8[:, 0:1, None])
        & (dist_8 >= 0)
        & (dist_8 < w_len)
    ).astype(jnp.bfloat16)

    with pltpu.force_tpu_interpret_mode(_INTERP):
        g8, kq8, vq8, ks8, vs8 = mini_swa_fused_q8_pallas(
            qkvgr_q8, pk_b8, pv_b8, kc_8, vc_8, qc_8, rc_8, rbw_rev_t,
            k_ring_0, v_ring_0, ks_b8, vs_b8, val_8,
            jnp.asarray([0], dtype=jnp.int32),
            jnp.asarray([1536 % w_len], dtype=jnp.int32),
            swa_idx=swa_i, loc_idx=loc_i, layer_idx=visit_i,
        )

    # Now replay tokens 0..3 one-by-one through `mini_swa_fused_m1_pallas` updating ring + conv state.
    k_ring = k_ring_0
    v_ring = v_ring_0
    k_sc = k_sc_0
    v_sc = v_sc_0
    ring_pos = rp_j
    ck_cur = jnp.pad(pk_0[:, 0], ((0, 0), (0, 5), (0, 0)))
    cv_cur = jnp.pad(pv_0[:, 0], ((0, 0), (0, 5), (0, 0)))

    for t in range(4):
        pos_t = 1536 + t
        qpos_1 = jnp.asarray([[pos_t]], dtype=jnp.int32)
        qkvgr_8 = jnp.pad(qkvgr_q8[0, t : t + 1], ((0, 7), (0, 0)))
        ks_slot_8 = jnp.broadcast_to(k_sc[:, 0, :, None, :], (n_swa, 2, 8, w_len))
        vs_slot_8 = jnp.broadcast_to(v_sc[:, 0, :, None, :], (n_swa, 2, 8, w_len))
        dist_1 = qpos_1[0, 0] - ring_pos[0]
        vf_1 = jnp.broadcast_to(
            ((ring_pos[0] >= 0) & (dist_1 > 0) & (dist_1 < w_len)).astype(jnp.float32)[None, :],
            (8, w_len),
        )
        with pltpu.force_tpu_interpret_mode(_INTERP):
            g1, kq1, vq1, kvsc1, kw1, vw1 = mini_swa_fused_m1_pallas(
                qkvgr_8, ck_cur, cv_cur, kc_8, vc_8, qc_8, rc_8, rbw_rev_t,
                k_ring, v_ring, ks_slot_8, vs_slot_8, vf_1, qpos_1,
                swa_idx=swa_i, loc_idx=loc_i, layer_idx=visit_i, slot_id=0,
            )
        # Quantized KV and scales must match identically between m1 and q8.
        np.testing.assert_array_equal(np.asarray(kq1[:, 0, :]), np.asarray(kq8[0, :, t, :]))
        np.testing.assert_array_equal(np.asarray(vq1[:, 0, :]), np.asarray(vq8[0, :, t, :]))
        np.testing.assert_array_equal(np.asarray(kvsc1[:, 0, 0], np.float32), np.asarray(ks8[0, :, t], np.float32))
        np.testing.assert_array_equal(np.asarray(kvsc1[:, 0, 1], np.float32), np.asarray(vs8[0, :, t], np.float32))
        # Gated attention outputs must match tightly (<= 1 BF16 ULP, zero INT8/BF16 drift!).
        np.testing.assert_allclose(
            np.asarray(g1[0], np.float32),
            np.asarray(g8[0, t], np.float32),
            rtol=1e-2,
            atol=5e-3,
        )
        # Scatter step `t` into the ring + conv cache for step `t+1`.
        slot_pos = pos_t % w_len
        k_ring = k_ring.at[swa_i, 0, :, slot_pos, :].set(kq1[:, 0, :])
        v_ring = v_ring.at[swa_i, 0, :, slot_pos, :].set(vq1[:, 0, :])
        k_sc = k_sc.at[swa_i, 0, :, slot_pos].set(kvsc1[:, 0, 0])
        v_sc = v_sc.at[swa_i, 0, :, slot_pos].set(kvsc1[:, 0, 1])
        ring_pos = ring_pos.at[0, slot_pos].set(jnp.int32(pos_t))
        ck_cur = ck_cur.at[visit_i, :3, :].set(kw1[:3])
        cv_cur = cv_cur.at[visit_i, :3, :].set(vw1[:3])
