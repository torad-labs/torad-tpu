"""Verification suite for v3 W4A8 MoE TPU v5p-8 optimizations:
  1. Zero dynamic float scatter-add via `pack_ep_ragged_tiles_with_inv` at all `n_tok > 16`,
  2. Native `G=128` (`W4A8_G128`) support with 8-sublane-padded group scales (`pad_scales_to_8=True`),
  3. Paired Dual-TensorCore fused VMEM quantization (`return_split_quantized_i8=True`, `num_nt=2` GU + `num_nt=4` Down),
  4. Vectorized MSE-optimal clip search (`mse_clip_search=True`) in `quantize_w4a8_jax`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from benchmarks.harness.local_check import check_aot, check_interpret
from torad_tpu.kernels.moe import w4a8 as moe_mod
from torad_tpu.kernels.moe import w4a8_pallas as device_kernels
from torad_tpu.kernels.moe.w4a8 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8_G128,
    W4A8_TILE_ROWS,
    W4A8ExpertWeights,
    W4A8TP4ExpertWeights,
    choose_moe_max_tiles,
    dynamic_quantize_activations_i8,
    moe_ep4_w4a8_forward,
    moe_tp4_w4a8_forward,
    moe_tp4_w4a8_ref,
    pack_ep_ragged_tiles,
    pack_ep_ragged_tiles_with_inv,
    pack_tp4_gu_weights_jax,
    pad_w4a8_scales_to_8,
    quantize_w4a8_jax,
    w4a16_moe_tp4_small_dedup_pallas,
    w4a8_moe_down_rw_pallas,
    w4a8_moe_down_rw_ref,
    w4a8_moe_gate_up_situ_pallas,
    w4a8_moe_gate_up_situ_ref,
    w4a8_moe_tp4_dedup_in_vmem_pallas,
    w4a8_padded_num_groups,
)


def _cosine_sim(a: jax.Array, b: jax.Array) -> float:
    af = np.asarray(a, dtype=np.float32).ravel()
    bf = np.asarray(b, dtype=np.float32).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def test_pack_ep_ragged_tiles_with_inv_exact_gather_and_nan_immunity():
    """Verify 6-tuple backward compat, exact 1-to-1 inverse slot gather, & NaN immunity on inactive tiles."""
    rng = np.random.default_rng(101)
    n_tok, k_top, d_dim, e_loc = 40, 8, 128, 16
    x = jnp.asarray(rng.normal(0.0, 0.5, (n_tok, d_dim)), dtype=jnp.bfloat16)
    x_i8, x_sc = dynamic_quantize_activations_i8(x)

    # Include non-local experts, duplicate experts within a token, and zero-weight padded rows
    topk_ids = jnp.asarray(rng.integers(0, e_loc * 4, (n_tok, k_top)), dtype=jnp.int32)
    topk_w_np = rng.uniform(0.05, 1.0, (n_tok, k_top)).astype(np.float32)
    topk_w_np[-3:, :] = 0.0  # padded batch slots
    topk_w = jnp.asarray(topk_w_np)
    max_tiles = choose_moe_max_tiles(n_tok, k_top, e_loc)

    out6 = pack_ep_ragged_tiles(
        x_i8, x_sc, topk_ids, topk_w, chip_rank=1, experts_per_chip=e_loc, max_tiles=max_tiles
    )
    assert len(out6) == 6

    out8 = pack_ep_ragged_tiles_with_inv(
        x_i8, x_sc, topk_ids, topk_w, chip_rank=1, experts_per_chip=e_loc, max_tiles=max_tiles
    )
    assert len(out8) == 8
    for a, b in zip(out6, out8[:6]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    _, _, tile_rw, _, tile_tok_idx, tile_valid, tok_slot_idx, tok_slot_valid = out8
    assert tok_slot_idx.shape == (n_tok, k_top) and tok_slot_idx.dtype == jnp.int32
    assert tok_slot_valid.shape == (n_tok, k_top) and tok_slot_valid.dtype == jnp.bool_

    # Synthesize per-slot outputs and poison ALL invalid/unwritten Pallas tile rows with NaN/Inf!
    valid_np = np.asarray(tile_valid)
    y_np = rng.normal(0.0, 1.0, (max_tiles, W4A8_TILE_ROWS, d_dim)).astype(np.float32)
    y_np[~valid_np] = np.nan
    y_tiles = jnp.asarray(y_np, dtype=jnp.bfloat16)

    # Old reference reduction (over valid slots only)
    ref = np.zeros((n_tok, d_dim), dtype=np.float32)
    tok_np = np.asarray(tile_tok_idx)
    y_bf16_np = np.asarray(y_tiles, dtype=np.float32)
    for s in range(max_tiles):
        for r in range(W4A8_TILE_ROWS):
            if valid_np[s, r]:
                ref[tok_np[s, r]] += y_bf16_np[s, r]

    # New zero-scatter inverse-slot gather-reduce
    y_masked = jnp.where(tile_valid[:, :, None], y_tiles, jnp.bfloat16(0.0)).reshape(
        max_tiles * W4A8_TILE_ROWS, d_dim
    )
    y_tok_k = jnp.where(
        tok_slot_valid[:, :, None],
        y_masked[tok_slot_idx].astype(jnp.float32),
        jnp.float32(0.0),
    )
    got = np.asarray(jnp.sum(y_tok_k, axis=1, dtype=jnp.float32))

    assert not np.any(np.isnan(got)), "NaN leaked from inactive Pallas tiles into reduced output!"
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(got[-3:], 0.0)


@pytest.mark.parametrize("group_size", [W4A8_DEFAULT_GROUP_SIZE, W4A8_G128])
def test_split_quantized_gu_and_down_interpret_parity_3d_and_4d(group_size: int):
    """Verify `check_interpret` parity for paired `return_split_quantized_i8=True` GU + 3D-scale Down."""
    rng = np.random.default_rng(202 + group_size)
    # K=768, I=768, D=768: I%256==0, (I//2)=384 divisible by BOTH 96 (4*96) and 128 (3*128),
    # and for G=128 has n_groups=6 (6%8 != 0 -> padded to 8 via pad_scales_to_8=True!).
    s_tiles, e_loc, k_dim, i_dim, d_dim = 6, 4, 768, 768, 768
    assert w4a8_padded_num_groups(k_dim, group_size) == 8

    x = jnp.asarray(rng.normal(0.0, 0.5, (s_tiles, W4A8_TILE_ROWS, k_dim)), dtype=jnp.bfloat16)
    x_i8, x_sc = dynamic_quantize_activations_i8(x)
    tile_rw = jnp.asarray(rng.uniform(0.1, 1.0, (s_tiles, W4A8_TILE_ROWS)), dtype=jnp.float32)
    exp_ids = jnp.asarray(rng.integers(0, e_loc, (s_tiles,)), dtype=jnp.int32)

    wg_f = jnp.asarray(rng.normal(0.0, 0.05, (2, e_loc, k_dim, i_dim)), dtype=jnp.float32)
    wu_f = jnp.asarray(rng.normal(0.0, 0.05, (2, e_loc, k_dim, i_dim)), dtype=jnp.float32)
    wd_f = jnp.asarray(rng.normal(0.0, 0.05, (2, e_loc, i_dim, d_dim)), dtype=jnp.float32)

    wg_i4, wg_sc = quantize_w4a8_jax(wg_f, group_size=group_size, pad_scales_to_8=True)
    wu_i4, wu_sc = quantize_w4a8_jax(wu_f, group_size=group_size, pad_scales_to_8=True)
    wd_i4, wd_sc = quantize_w4a8_jax(wd_f, group_size=group_size, pad_scales_to_8=True)
    assert wg_sc.shape[-2] % 8 == 0 and wd_sc.shape[-2] % 8 == 0

    # 1. 4D stacked weights (layer_idx=1) split-quantized GU + Down in Pallas TPU interpret mode
    gu_res = check_interpret(
        lambda xi, xs, ei, wgi, wgs, wui, wus: w4a8_moe_gate_up_situ_pallas(
            xi, xs, ei, wgi, wgs, wui, wus,
            layer_idx=1,
            group_size=group_size,
            return_split_quantized_i8=True,
            use_pallas=True,
        ),
        lambda xi, xs, ei, wgi, wgs, wui, wus: w4a8_moe_gate_up_situ_ref(
            xi, xs, ei, wgi[1], wgs[1], wui[1], wus[1],
            group_size=group_size,
            return_split_quantized_i8=True,
        ),
        (x_i8, x_sc, exp_ids, wg_i4, wg_sc, wu_i4, wu_sc),
        rtol=1e-2,
        atol=1.0,
    )
    assert gu_res.passed, gu_res.summary()

    h_i8, h_sc_2 = w4a8_moe_gate_up_situ_ref(
        x_i8, x_sc, exp_ids, wg_i4[1], wg_sc[1], wu_i4[1], wu_sc[1],
        group_size=group_size,
        return_split_quantized_i8=True,
    )
    assert h_sc_2.shape == (s_tiles, 2, W4A8_TILE_ROWS)
    h_sc_rw = h_sc_2 * tile_rw[:, None, :]

    dn_res = check_interpret(
        lambda hi, hsr, ei, wdi, wds: w4a8_moe_down_rw_pallas(
            hi, hsr, ei, wdi, wds,
            layer_idx=1,
            group_size=group_size,
            use_pallas=True,
        ),
        lambda hi, hsr, ei, wdi, wds: w4a8_moe_down_rw_ref(
            hi, hsr, ei, wdi[1], wds[1],
            group_size=group_size,
        ),
        (h_i8, h_sc_rw, exp_ids, wd_i4, wd_sc),
        rtol=1e-2,
        atol=2e-2,
    )
    assert dn_res.passed, dn_res.summary()


@pytest.mark.parametrize("group_size", [W4A8_DEFAULT_GROUP_SIZE, W4A8_G128])
@pytest.mark.parametrize("n_tok", [1, 8, 24, 64])
def test_moe_ep4_w4a8_forward_interpret_parity_all_token_regimes(group_size: int, n_tok: int):
    """Verify `check_interpret` & `cos > 0.999` across `n_tok in (1, 8, 24, 64)` for G=96 and G=128."""
    rng = np.random.default_rng(1000 + group_size * 10 + n_tok)
    e_total, e_loc = 16, 4
    k_dim, i_dim, d_dim = 768, 768, 768
    k_top = 4

    wg_f = jnp.asarray(rng.normal(0.0, 0.05, (e_loc, k_dim, i_dim)), dtype=jnp.float32)
    wu_f = jnp.asarray(rng.normal(0.0, 0.05, (e_loc, k_dim, i_dim)), dtype=jnp.float32)
    wd_f = jnp.asarray(rng.normal(0.0, 0.05, (e_loc, i_dim, d_dim)), dtype=jnp.float32)

    wg_i4, wg_sc = quantize_w4a8_jax(wg_f, group_size=group_size, pad_scales_to_8=True)
    wu_i4, wu_sc = quantize_w4a8_jax(wu_f, group_size=group_size, pad_scales_to_8=True)
    wd_i4, wd_sc = quantize_w4a8_jax(wd_f, group_size=group_size, pad_scales_to_8=True)
    weights = W4A8ExpertWeights(
        w_gate_i4=wg_i4, w_gate_sc=wg_sc,
        w_up_i4=wu_i4, w_up_sc=wu_sc,
        w_down_i4=wd_i4, w_down_sc=wd_sc,
    )

    x = jnp.asarray(rng.normal(0.0, 0.4, (n_tok, k_dim)), dtype=jnp.bfloat16)
    topk_ids = jnp.asarray(rng.integers(0, e_total, (n_tok, k_top)), dtype=jnp.int32)
    # Force at least half of assignments onto local rank=0 so active tiles > 0 even at n_tok=1
    topk_ids = topk_ids.at[:, 0].set(jnp.arange(n_tok, dtype=jnp.int32) % e_loc)
    topk_w = jnp.asarray(rng.uniform(0.1, 1.0, (n_tok, k_top)), dtype=jnp.float32)

    def _pallas_fn(x_in, ids_in, w_in, wts):
        return moe_ep4_w4a8_forward(
            x_in, ids_in, w_in, wts,
            chip_rank=0,
            group_size=group_size,
            axis_name=None,
            use_pallas=True,
        )

    def _ref_fn(x_in, ids_in, w_in, wts):
        return moe_ep4_w4a8_forward(
            x_in, ids_in, w_in, wts,
            chip_rank=0,
            group_size=group_size,
            axis_name=None,
            use_pallas=False,
        )

    interp = check_interpret(
        _pallas_fn,
        _ref_fn,
        (x, topk_ids, topk_w, weights),
        rtol=2e-2,
        atol=2e-2,
    )
    assert interp.passed, f"G={group_size}, n_tok={n_tok}: {interp.summary()}"

    ref_out = _ref_fn(x, topk_ids, topk_w, weights)
    with jax.experimental.pallas.tpu.force_tpu_interpret_mode():
        got_out = _pallas_fn(x, topk_ids, topk_w, weights)
    jax.experimental.pallas.tpu.reset_tpu_interpret_mode_state()

    cos = _cosine_sim(got_out, ref_out)
    assert cos > 0.999, f"Cosine parity too low for G={group_size}, n_tok={n_tok}: {cos}"

    # Verify HLO for n_tok > 16 contains ZERO 2D (..., d_dim) float scatter-add!
    if n_tok > 16:
        hlo = jax.jit(_ref_fn).lower(x, topk_ids, topk_w, weights).as_text("hlo")
        for line in hlo.splitlines():
            if "scatter(" in line:
                assert f",{d_dim}]" not in line, f"Unexpected 2D D-dim scatter in HLO: {line}"


@pytest.mark.parametrize("group_size", [W4A8_DEFAULT_GROUP_SIZE, W4A8_G128])
def test_v5p_aot_real_inkling2_shapes_3d_and_4d(group_size: int):
    """AOT-compile (`target='v5p'`) real Inkling 2 shapes `(K=4608, I=2304, D=4608, E_loc=4)`."""
    k_dim, i_dim, d_dim, e_loc, num_layers = 4608, 2304, 4608, 4, 2
    s_tiles = 64  # B=1 verify-8 bucket (previously forced num_nt=1; now num_nt=2 GU + num_nt=4 Down!)
    k_groups_pad = w4a8_padded_num_groups(k_dim, group_size)
    i_groups_pad = w4a8_padded_num_groups(i_dim, group_size)

    # 1. Paired Dual-TC split-quantized GU (`num_nt=2, eff_bn=1152`) on 4D stacked weights
    gu_aot = check_aot(
        lambda xi, xs, ei, li, wgi, wgs, wui, wus: w4a8_moe_gate_up_situ_pallas(
            xi, xs, ei, wgi, wgs, wui, wus,
            layer_idx=li,
            group_size=group_size,
            return_split_quantized_i8=True,
            use_pallas=True,
        ),
        (
            jax.ShapeDtypeStruct((s_tiles, W4A8_TILE_ROWS, k_dim), jnp.int8),
            jax.ShapeDtypeStruct((s_tiles, W4A8_TILE_ROWS), jnp.float32),
            jax.ShapeDtypeStruct((s_tiles,), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((num_layers, e_loc, k_dim, i_dim), jnp.int4),
            jax.ShapeDtypeStruct((num_layers, e_loc, k_groups_pad, i_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_layers, e_loc, k_dim, i_dim), jnp.int4),
            jax.ShapeDtypeStruct((num_layers, e_loc, k_groups_pad, i_dim), jnp.bfloat16),
        ),
        target="v5p",
    )
    assert gu_aot.generated_code_bytes > 0

    # 2. Paired Dual-TC Down (`num_nt=4, num_kt=2, eff_bk=1152, eff_bn=1152`) on 4D stacked weights
    dn_aot = check_aot(
        lambda hi, hsr, ei, li, wdi, wds: w4a8_moe_down_rw_pallas(
            hi, hsr, ei, wdi, wds,
            layer_idx=li,
            group_size=group_size,
            use_pallas=True,
        ),
        (
            jax.ShapeDtypeStruct((s_tiles, W4A8_TILE_ROWS, i_dim), jnp.int8),
            jax.ShapeDtypeStruct((s_tiles, 2, W4A8_TILE_ROWS), jnp.float32),
            jax.ShapeDtypeStruct((s_tiles,), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((num_layers, e_loc, i_dim, d_dim), jnp.int4),
            jax.ShapeDtypeStruct((num_layers, e_loc, i_groups_pad, d_dim), jnp.bfloat16),
        ),
        target="v5p",
    )
    assert dn_aot.generated_code_bytes > 0

    # 3. Full `moe_ep4_w4a8_forward` across decode (1), verify-8 (8, 24), and prefill/batch (64) on 3D & 4D weights
    w3d = W4A8ExpertWeights(
        w_gate_i4=jax.ShapeDtypeStruct((e_loc, k_dim, i_dim), jnp.int4),
        w_gate_sc=jax.ShapeDtypeStruct((e_loc, k_groups_pad, i_dim), jnp.bfloat16),
        w_up_i4=jax.ShapeDtypeStruct((e_loc, k_dim, i_dim), jnp.int4),
        w_up_sc=jax.ShapeDtypeStruct((e_loc, k_groups_pad, i_dim), jnp.bfloat16),
        w_down_i4=jax.ShapeDtypeStruct((e_loc, i_dim, d_dim), jnp.int4),
        w_down_sc=jax.ShapeDtypeStruct((e_loc, i_groups_pad, d_dim), jnp.bfloat16),
    )
    w4d = W4A8ExpertWeights(
        w_gate_i4=jax.ShapeDtypeStruct((num_layers, e_loc, k_dim, i_dim), jnp.int4),
        w_gate_sc=jax.ShapeDtypeStruct((num_layers, e_loc, k_groups_pad, i_dim), jnp.bfloat16),
        w_up_i4=jax.ShapeDtypeStruct((num_layers, e_loc, k_dim, i_dim), jnp.int4),
        w_up_sc=jax.ShapeDtypeStruct((num_layers, e_loc, k_groups_pad, i_dim), jnp.bfloat16),
        w_down_i4=jax.ShapeDtypeStruct((num_layers, e_loc, i_dim, d_dim), jnp.int4),
        w_down_sc=jax.ShapeDtypeStruct((num_layers, e_loc, i_groups_pad, d_dim), jnp.bfloat16),
    )

    for n_tok in (1, 8, 24, 64):
        aot_3d = check_aot(
            lambda x_in, ids_in, rw_in, wts: moe_ep4_w4a8_forward(
                x_in, ids_in, rw_in, wts,
                chip_rank=0,
                group_size=group_size,
                axis_name=None,
                use_pallas=True,
            ),
            (
                jax.ShapeDtypeStruct((n_tok, k_dim), jnp.bfloat16),
                jax.ShapeDtypeStruct((n_tok, 8), jnp.int32),
                jax.ShapeDtypeStruct((n_tok, 8), jnp.float32),
                w3d,
            ),
            target="v5p",
        )
        assert aot_3d.generated_code_bytes > 0

    aot_4d = check_aot(
        lambda x_in, ids_in, rw_in, l_in, wts: moe_ep4_w4a8_forward(
            x_in, ids_in, rw_in, wts,
            chip_rank=0,
            layer_idx=l_in,
            group_size=group_size,
            axis_name=None,
            use_pallas=True,
        ),
        (
            jax.ShapeDtypeStruct((24, k_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((24, 8), jnp.int32),
            jax.ShapeDtypeStruct((24, 8), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.int32),
            w4d,
        ),
        target="v5p",
    )
    assert aot_4d.generated_code_bytes > 0


@pytest.mark.parametrize("group_size", [W4A8_DEFAULT_GROUP_SIZE, W4A8_G128])
def test_mse_clip_search_improves_heavy_tailed_w4a8_reconstruction(group_size: int):
    """Verify `mse_clip_search=True` strictly improves MSE & matmul cosine vs naive `amax/7`."""
    rng = np.random.default_rng(777 + group_size)
    k_dim, n_dim = 1536, 512
    n_groups = k_dim // group_size

    # Heavy-tailed Laplace + sparse outlier mixture (typical of abliterated LLM MoE weights)
    base = rng.laplace(0.0, 0.03, (2, k_dim, n_dim)).astype(np.float32)
    outliers = (rng.random((2, k_dim, n_dim)) < 0.01).astype(np.float32) * rng.normal(
        0.0, 0.14, (2, k_dim, n_dim)
    ).astype(np.float32)
    w = jnp.asarray(base + outliers, dtype=jnp.float32)

    q_naive, sc_naive = quantize_w4a8_jax(
        w, group_size=group_size, mse_clip_search=False, pad_scales_to_8=True
    )
    q_mse, sc_mse = quantize_w4a8_jax(
        w, group_size=group_size, mse_clip_search=True, pad_scales_to_8=True
    )
    assert sc_mse.shape[-2] == w4a8_padded_num_groups(k_dim, group_size)
    assert np.all(np.asarray(sc_mse[:, n_groups:, :], dtype=np.float32) == 0.0)

    def _dequant_err_per_group(q_i4: jax.Array, sc_bf16: jax.Array) -> np.ndarray:
        qf = q_i4.astype(jnp.float32).reshape(2, n_groups, group_size, n_dim)
        sf = sc_bf16[:, :n_groups, :].astype(jnp.float32)[:, :, None, :]
        wf = w.reshape(2, n_groups, group_size, n_dim)
        diff = wf - qf * sf
        return np.asarray(jnp.sum(diff * diff, axis=2))

    err_naive = _dequant_err_per_group(q_naive, sc_naive)
    err_mse = _dequant_err_per_group(q_mse, sc_mse)

    # Every single (expert, group, col) has <= L2 error than naive amax/7, and mean MSE drops significantly!
    assert np.all(err_mse <= err_naive + 1e-7)
    ratio = float(np.sum(err_mse) / np.sum(err_naive))
    assert ratio < 0.88, f"Expected >12% MSE reduction on heavy-tailed Laplace weights, got ratio={ratio:.4f}"

    # Verify downstream matmul cosine also improves
    x = jnp.asarray(rng.normal(0.0, 0.5, (32, k_dim)), dtype=jnp.float32)
    y_ref = jnp.dot(x, w[0])
    y_naive = jnp.dot(
        x,
        (
            q_naive[0].astype(jnp.float32).reshape(n_groups, group_size, n_dim)
            * sc_naive[0, :n_groups, :][:, None, :].astype(jnp.float32)
        ).reshape(k_dim, n_dim),
    )
    y_mse = jnp.dot(
        x,
        (
            q_mse[0].astype(jnp.float32).reshape(n_groups, group_size, n_dim)
            * sc_mse[0, :n_groups, :][:, None, :].astype(jnp.float32)
        ).reshape(k_dim, n_dim),
    )
    assert _cosine_sim(y_mse, y_ref) > _cosine_sim(y_naive, y_ref)
    assert pad_w4a8_scales_to_8(sc_mse).shape == sc_mse.shape


def _make_tp4_weights(
    rng: np.random.Generator,
    *,
    n_experts: int,
    k_dim: int = 384,
    i_loc: int = 192,
    d_dim: int = 256,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    num_layers: int | None = None,
) -> W4A8TP4ExpertWeights:
    lead = (num_layers, n_experts) if num_layers is not None else (n_experts,)
    wg_f = jnp.asarray(rng.normal(0.0, 0.05, lead + (k_dim, i_loc)), dtype=jnp.float32)
    wu_f = jnp.asarray(rng.normal(0.0, 0.05, lead + (k_dim, i_loc)), dtype=jnp.float32)
    wd_f = jnp.asarray(rng.normal(0.0, 0.05, lead + (i_loc, d_dim)), dtype=jnp.float32)

    wg_i4, wg_sc = quantize_w4a8_jax(wg_f, group_size=group_size, pad_scales_to_8=True)
    wu_i4, wu_sc = quantize_w4a8_jax(wu_f, group_size=group_size, pad_scales_to_8=True)
    wd_i4, wd_sc = quantize_w4a8_jax(wd_f, group_size=group_size, pad_scales_to_8=True)
    return W4A8TP4ExpertWeights(
        w_gu_i4=pack_tp4_gu_weights_jax(wg_i4, wu_i4),
        w_gu_sc=pack_tp4_gu_weights_jax(wg_sc, wu_sc),
        w_dn_i4=wd_i4,
        w_dn_sc=wd_sc,
    )


@pytest.mark.parametrize("n_tok", [1, 2, 4, 8])
@pytest.mark.parametrize("is_4d", [False, True])
def test_tp4_small_dedup_smem_interpret_parity_token_counts(n_tok: int, is_4d: bool):
    """Verify in-kernel SMEM route dedup parity across `n_tok in (1, 2, 4, 8)` on 3D & 4D weights."""
    rng = np.random.default_rng(3000 + n_tok * 17 + int(is_4d))
    n_experts, k_dim, i_loc, d_dim, k_top = 24, 384, 192, 256, 8
    weights = _make_tp4_weights(
        rng,
        n_experts=n_experts,
        k_dim=k_dim,
        i_loc=i_loc,
        d_dim=d_dim,
        num_layers=2 if is_4d else None,
    )
    layer_idx = 1 if is_4d else None

    x = jnp.asarray(rng.normal(0.0, 0.5, (n_tok, k_dim)), dtype=jnp.bfloat16)
    topk_ids = jnp.asarray(rng.integers(0, n_experts, (n_tok, k_top)), dtype=jnp.int32)
    topk_w = jnp.asarray(rng.uniform(0.05, 0.8, (n_tok, k_top)), dtype=jnp.float32)

    interp = check_interpret(
        lambda x_in, ids_in, rw_in, wts: w4a16_moe_tp4_small_dedup_pallas(
            x_in, ids_in, rw_in, wts, layer_idx=layer_idx, group_size=W4A8_DEFAULT_GROUP_SIZE
        ),
        lambda x_in, ids_in, rw_in, wts: moe_tp4_w4a8_ref(
            x_in,
            ids_in,
            rw_in,
            wts,
            layer_idx=layer_idx,
            group_size=W4A8_DEFAULT_GROUP_SIZE,
            axis_name=None,
            w4a16=False,
        ),
        (x, topk_ids, topk_w, weights),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert interp.passed, f"n_tok={n_tok}, is_4d={is_4d}: {interp.summary()}"


@pytest.mark.parametrize(
    "case_name",
    [
        "heavy_collisions_and_intra_token_dups",
        "n_uniq_0_invalid_and_zero_weights",
        "n_uniq_1_odd_tc0_only",
        "n_uniq_5_odd_gt_1",
        "n_uniq_64_all_distinct",
        "non_pow2_k_top_6",
    ],
)
def test_tp4_small_dedup_smem_interpret_edge_cases(case_name: str):
    """Verify SMEM dedup edge cases: collisions/intra-token dups, n_uniq=0, 1 (odd), 5 (odd), 64 (all distinct), k_top=6."""
    rng = np.random.default_rng(4000 + sum(ord(c) for c in case_name))
    n_experts, k_dim, i_loc, d_dim = 72, 384, 192, 256
    n_tok = 4 if case_name == "non_pow2_k_top_6" else 8
    k_top = 6 if case_name == "non_pow2_k_top_6" else 8
    weights = _make_tp4_weights(rng, n_experts=n_experts, k_dim=k_dim, i_loc=i_loc, d_dim=d_dim)
    x = jnp.asarray(rng.normal(0.0, 0.5, (n_tok, k_dim)), dtype=jnp.bfloat16)

    if case_name == "heavy_collisions_and_intra_token_dups":
        # All 8 tokens share only 3 experts (2, 7, 15) WITH duplicate expert IDs within each token
        # plus mixed invalid IDs (-1, n_experts) and zero/negative weights!
        ids_np = np.array(
            [
                [2, 2, 7, 15, -1, 7, 2, 72],
                [7, 7, 7, 2, 15, 15, 0, -5],
                [15, 2, 2, 2, 7, 7, 15, 15],
                [2, 7, 15, 2, 7, 15, 2, 7],
                [2, 2, 2, 2, 2, 2, 2, 2],
                [7, 15, 7, 15, 7, 15, 7, 15],
                [15, 15, 2, 2, -1, 72, 7, 7],
                [2, 7, 15, 15, 7, 2, 2, 7],
            ],
            dtype=np.int32,
        )
        rw_np = rng.uniform(0.05, 0.5, (n_tok, k_top)).astype(np.float32)
        rw_np[1, 6] = 0.0   # valid id=0 masked out by zero weight
        rw_np[0, 3] = -0.2  # valid id=15 masked out by negative weight
    elif case_name == "n_uniq_0_invalid_and_zero_weights":
        ids_np = np.full((n_tok, k_top), -1, dtype=np.int32)
        ids_np[0, 0] = n_experts
        ids_np[1, 1] = 5
        ids_np[2, 2] = 10
        rw_np = np.zeros((n_tok, k_top), dtype=np.float32)
        rw_np[0, 0] = 0.5    # out-of-range eid == n_experts
        rw_np[0, 1] = 0.5    # negative eid == -1
        rw_np[1, 1] = 0.0    # valid eid, zero weight
        rw_np[2, 2] = -0.3   # valid eid, negative weight
    elif case_name == "n_uniq_1_odd_tc0_only":
        # Exactly 1 unique valid expert (id=37) -> TC 0 runs 1 step, TC 1 runs 0 steps!
        ids_np = np.full((n_tok, k_top), -1, dtype=np.int32)
        rw_np = np.zeros((n_tok, k_top), dtype=np.float32)
        ids_np[:, 0] = 37
        rw_np[:, 0] = rng.uniform(0.1, 0.9, (n_tok,)).astype(np.float32)
        # Also test duplicate entry for expert 37 on token 3
        ids_np[3, 4] = 37
        rw_np[3, 4] = 0.25
    elif case_name == "n_uniq_5_odd_gt_1":
        # Exactly 5 unique experts (TC 0 gets 3 steps: slots 0,2,4; TC 1 gets 2 steps: slots 1,3)
        pool = np.array([3, 19, 41, 58, 71], dtype=np.int32)
        ids_np = pool[rng.integers(0, len(pool), (n_tok, k_top))]
        # Guarantee all 5 experts appear with positive weight
        ids_np[0, :5] = pool
        rw_np = rng.uniform(0.05, 0.5, (n_tok, k_top)).astype(np.float32)
    elif case_name == "non_pow2_k_top_6":
        ids_np = rng.integers(0, 12, (n_tok, k_top)).astype(np.int32)
        rw_np = rng.uniform(0.05, 0.5, (n_tok, k_top)).astype(np.float32)
    else:  # n_uniq_64_all_distinct
        ids_np = np.arange(n_tok * k_top, dtype=np.int32).reshape(n_tok, k_top) + 3
        rw_np = rng.uniform(0.05, 0.5, (n_tok, k_top)).astype(np.float32)

    topk_ids = jnp.asarray(ids_np, dtype=jnp.int32)
    topk_w = jnp.asarray(rw_np, dtype=jnp.float32)

    def _pallas_fn(x_in, ids_in, rw_in, wts):
        if case_name == "n_uniq_5_odd_gt_1":
            return moe_tp4_w4a8_forward(
                x_in, ids_in, rw_in, wts,
                group_size=W4A8_DEFAULT_GROUP_SIZE,
                axis_name=None,
                use_pallas=True,
            )
        return w4a16_moe_tp4_small_dedup_pallas(
            x_in, ids_in, rw_in, wts, group_size=W4A8_DEFAULT_GROUP_SIZE
        )

    def _ref_fn(x_in, ids_in, rw_in, wts):
        return moe_tp4_w4a8_ref(
            x_in,
            ids_in,
            rw_in,
            wts,
            group_size=W4A8_DEFAULT_GROUP_SIZE,
            axis_name=None,
            w4a16=False,
        )

    interp = check_interpret(
        _pallas_fn,
        _ref_fn,
        (x, topk_ids, topk_w, weights),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert interp.passed, f"{case_name}: {interp.summary()}"

    ref_out = _ref_fn(x, topk_ids, topk_w, weights)
    params = jax.experimental.pallas.tpu.InterpretParams(
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    try:
        with jax.experimental.pallas.tpu.force_tpu_interpret_mode(params):
            got_out = _pallas_fn(x, topk_ids, topk_w, weights)
    finally:
        jax.experimental.pallas.tpu.reset_tpu_interpret_mode_state()

    if case_name == "n_uniq_0_invalid_and_zero_weights":
        np.testing.assert_array_equal(np.asarray(got_out, dtype=np.float32), 0.0)
    else:
        cos = _cosine_sim(got_out, ref_out)
        assert cos > 0.999, f"{case_name}: cosine similarity too low: {cos}"


def test_tp4_small_dedup_smem_tpu_lowering_no_xla_sort():
    """Verify Mosaic TPU lowering on real Inkling 2 TP=4 shapes emits ZERO XLA sort/scatter/broadcast."""
    e_total, k_dim, i_loc, d_dim, num_layers = 384, 4608, 576, 4608, 2
    two_i = 2 * i_loc
    k_groups_pad = w4a8_padded_num_groups(k_dim, W4A8_DEFAULT_GROUP_SIZE)
    i_groups_pad = w4a8_padded_num_groups(i_loc, W4A8_DEFAULT_GROUP_SIZE)

    w4d = W4A8TP4ExpertWeights(
        w_gu_i4=jax.ShapeDtypeStruct((num_layers, e_total, k_dim, two_i), jnp.int4),
        w_gu_sc=jax.ShapeDtypeStruct((num_layers, e_total, k_groups_pad, two_i), jnp.bfloat16),
        w_dn_i4=jax.ShapeDtypeStruct((num_layers, e_total, i_loc, d_dim), jnp.int4),
        w_dn_sc=jax.ShapeDtypeStruct((num_layers, e_total, i_groups_pad, d_dim), jnp.bfloat16),
    )

    def _fn(x_in, ids_in, rw_in, l_in, wts):
        return w4a16_moe_tp4_small_dedup_pallas(
            x_in, ids_in, rw_in, wts, layer_idx=l_in, group_size=W4A8_DEFAULT_GROUP_SIZE
        )

    abstract_inputs = (
        jax.ShapeDtypeStruct((8, k_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, 8), jnp.int32),
        jax.ShapeDtypeStruct((8, 8), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.int32),
        w4d,
    )
    hlo = jax.jit(_fn).trace(*abstract_inputs).lower(lowering_platforms=("tpu",)).as_text("hlo")
    assert 'custom_call_target="tpu_custom_call"' in hlo
    for line in hlo.splitlines():
        assert "sort(" not in line, f"Unexpected XLA sort in TP4 small dedup HLO: {line}"
        assert "scatter(" not in line, f"Unexpected XLA scatter in TP4 small dedup HLO: {line}"
        assert "f32[64,8,8]" not in line and "pred[64,8,8]" not in line, (
            f"Unexpected 3D broadcast match tensor in TP4 small dedup HLO: {line}"
        )


def test_v5p_aot_tp4_small_dedup_smem_real_inkling2_shapes():
    """AOT-compile (`target='v5p'`) in-kernel SMEM dedup on real Inkling 2 TP=4 3D & 4D shapes."""
    e_total, k_dim, i_loc, d_dim, num_layers = 384, 4608, 576, 4608, 2
    two_i = 2 * i_loc
    k_groups_pad = w4a8_padded_num_groups(k_dim, W4A8_DEFAULT_GROUP_SIZE)
    i_groups_pad = w4a8_padded_num_groups(i_loc, W4A8_DEFAULT_GROUP_SIZE)

    w3d = W4A8TP4ExpertWeights(
        w_gu_i4=jax.ShapeDtypeStruct((e_total, k_dim, two_i), jnp.int4),
        w_gu_sc=jax.ShapeDtypeStruct((e_total, k_groups_pad, two_i), jnp.bfloat16),
        w_dn_i4=jax.ShapeDtypeStruct((e_total, i_loc, d_dim), jnp.int4),
        w_dn_sc=jax.ShapeDtypeStruct((e_total, i_groups_pad, d_dim), jnp.bfloat16),
    )
    w4d = W4A8TP4ExpertWeights(
        w_gu_i4=jax.ShapeDtypeStruct((num_layers, e_total, k_dim, two_i), jnp.int4),
        w_gu_sc=jax.ShapeDtypeStruct((num_layers, e_total, k_groups_pad, two_i), jnp.bfloat16),
        w_dn_i4=jax.ShapeDtypeStruct((num_layers, e_total, i_loc, d_dim), jnp.int4),
        w_dn_sc=jax.ShapeDtypeStruct((num_layers, e_total, i_groups_pad, d_dim), jnp.bfloat16),
    )

    aot_3d = check_aot(
        lambda x_in, ids_in, rw_in, wts: w4a16_moe_tp4_small_dedup_pallas(
            x_in, ids_in, rw_in, wts, group_size=W4A8_DEFAULT_GROUP_SIZE
        ),
        (
            jax.ShapeDtypeStruct((8, k_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, 8), jnp.int32),
            jax.ShapeDtypeStruct((8, 8), jnp.float32),
            w3d,
        ),
        target="v5p",
    )
    assert aot_3d.generated_code_bytes > 0

    aot_4d = check_aot(
        lambda x_in, ids_in, rw_in, l_in, wts: w4a16_moe_tp4_small_dedup_pallas(
            x_in, ids_in, rw_in, wts, layer_idx=l_in, group_size=W4A8_DEFAULT_GROUP_SIZE
        ),
        (
            jax.ShapeDtypeStruct((8, k_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, 8), jnp.int32),
            jax.ShapeDtypeStruct((8, 8), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.int32),
            w4d,
        ),
        target="v5p",
    )
    assert aot_4d.generated_code_bytes > 0


@pytest.mark.parametrize("n_dim", [256, 384, 512])
def test_w8a8_dense_pallas_v3_small_n_dual_tc_and_parity(n_dim: int):
    """Verify Global KV (`256`/`384`) and DSpark ctx KV (`512`) hit Dual-TC Pallas W8A8 with exact parity."""
    from torad_tpu.kernels.moe.w4a8 import (
        W8A8DenseWeight,
        quantize_w8a8_dense_jax,
        w8a8_dense_linear,
        w8a8_dense_pallas_v3,
    )

    bk, bn = device_kernels._select_w8a8_dense_tiles(4608, n_dim)
    assert 4608 % bk == 0 and n_dim % bn == 0
    assert (n_dim // bn) >= 2, f"Expected Dual-TC nn>=2 for n_dim={n_dim}, got bn={bn}"

    k_dim, n_layers = 512, 3
    key = jax.random.PRNGKey(100 + n_dim)
    k1, k2 = jax.random.split(key)
    x = jax.random.normal(k1, (1, 8, k_dim), dtype=jnp.bfloat16)
    ws = [
        quantize_w8a8_dense_jax(
            jax.random.normal(jax.random.fold_in(k2, l), (k_dim, n_dim), dtype=jnp.bfloat16) * 0.25
        )
        for l in range(n_layers)
    ]
    w_i8 = jnp.stack([w.w_i8 for w in ws], axis=0)
    w_sc = jnp.stack([w.w_sc for w in ws], axis=0)

    layer_idx = 1
    ref = w8a8_dense_linear(x, W8A8DenseWeight(w_i8[layer_idx], w_sc[layer_idx]))
    try:
        with jax.experimental.pallas.tpu.force_tpu_interpret_mode():
            got = w8a8_dense_pallas_v3(x, w_i8, w_sc, layer_idx=jnp.int32(layer_idx), use_pallas=True)
    finally:
        jax.experimental.pallas.tpu.reset_tpu_interpret_mode_state()
    np.testing.assert_allclose(
        np.asarray(got, dtype=np.float32),
        np.asarray(ref, dtype=np.float32),
        atol=1e-2,
        rtol=1e-2,
    )


def _run_dedup_interpret(
    x, topk_ids, topk_w, weights, *, layer_idx=None, group_size=W4A8_DEFAULT_GROUP_SIZE, prologue_quant=False
):
    # Jitted like production: XLA folds `/ 127.0` in the public quantizer into a reciprocal multiply,
    # which eager op-by-op execution does not, so only the jitted program is the one to compare against.
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            fn = jax.jit(
                lambda xi, ii, ri, wi, li: w4a8_moe_tp4_dedup_in_vmem_pallas(
                    xi, ii, ri, wi, layer_idx=li, group_size=group_size, prologue_quant=prologue_quant
                )
            )
            return np.asarray(fn(x, topk_ids, topk_w, weights, layer_idx), dtype=np.float32)
    finally:
        pltpu.reset_tpu_interpret_mode_state()


def _dedup_case(case: str):
    """Routing/shape cases that stress the prologue-quantized kernel's packing, tail and masking."""
    rng = np.random.default_rng(9100 + sum(ord(c) for c in case))
    dims = dict(n_experts=24, k_dim=384, i_loc=192, d_dim=256)
    n_tok, k_top, num_layers, layer_idx = 24, 8, None, None
    if case == "t64_masked_tail_4d":
        n_tok, num_layers, layer_idx = 64, 2, 0
    elif case == "t96_4d_layer1":
        n_tok, num_layers, layer_idx = 96, 2, 1
    elif case == "t128_unpacked_cnt":  # 1024 routes: `cnt` no longer fits the 10-bit field
        n_tok = 128
    elif case == "all_to_one_expert":
        n_tok = 48
    elif case in ("masked_blocks_zero_rows", "masked_blocks_live_x", "all_masked"):
        n_tok = 40
    elif case == "real_gu_split_and_packed_tail":  # I_loc = 576 -> two_i = 1152 -> (640, 512) chunks, tail 64
        n_tok = 40
        dims = dict(n_experts=12, k_dim=768, i_loc=576, d_dim=1536)
    weights = _make_tp4_weights(rng, num_layers=num_layers, **dims)
    x = jnp.asarray(rng.normal(0.0, 0.4, (n_tok, dims["k_dim"])), dtype=jnp.bfloat16)
    ids = rng.integers(-1, dims["n_experts"], (n_tok, k_top)).astype(np.int32)
    rw = rng.uniform(0.05, 1.0, (n_tok, k_top)).astype(np.float32)
    if case == "all_to_one_expert":
        ids[:] = -1
        rw[:] = 0.0
        ids[:, 0], rw[:, 0] = 13, rng.uniform(0.1, 0.9, n_tok)
        ids[:12, 3], rw[:12, 3] = 13, rng.uniform(0.1, 0.5, 12)
    if case == "t64_masked_tail_4d":
        ids[-2:], rw[-2:] = -1, 0.0
    if case in ("masked_blocks_zero_rows", "masked_blocks_live_x"):
        # Whole `b_t = 8` output blocks 1 and 2 (tokens 8..23) and token 33 carry no valid route.
        for rows in (slice(8, 24), slice(33, 34)):
            ids[rows], rw[rows] = -1, 0.0
        if case == "masked_blocks_zero_rows":  # padded verify slots: all-zero activations
            x = x.at[8:24].set(0.0).at[33].set(0.0)
    if case == "all_masked":
        ids[:], rw[:] = -1, 0.0
    return weights, x, jnp.asarray(ids), jnp.asarray(rw), layer_idx


@pytest.mark.parametrize(
    "case",
    [
        "t64_masked_tail_4d",
        "t96_4d_layer1",
        "t128_unpacked_cnt",
        "all_to_one_expert",
        "real_gu_split_and_packed_tail",
        "masked_blocks_zero_rows",
        "masked_blocks_live_x",
        "all_masked",
    ],
)
def test_tp4_dedup_prologue_quant_matches_xla_quant_kernel_and_ref(case: str):
    """The opt-in prologue-quantized kernel must agree with the default XLA-quantized kernel and the reference.

    Inputs are unmodified random bf16 (exact INT8 rounding ties occur naturally), so any difference in
    quantization arithmetic between the two kernels would show up here.
    """
    weights, x, ids, rw, layer_idx = _dedup_case(case)
    ref = np.asarray(
        moe_tp4_w4a8_ref(x, ids, rw, weights, layer_idx=layer_idx, axis_name=None, w4a16=False),
        dtype=np.float32,
    )

    got = _run_dedup_interpret(x, ids, rw, weights, layer_idx=layer_idx, prologue_quant=True)
    np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-2, err_msg=f"{case}: vs reference")

    legacy = _run_dedup_interpret(x, ids, rw, weights, layer_idx=layer_idx)
    np.testing.assert_allclose(got, legacy, rtol=1e-2, atol=1e-3, err_msg=f"{case}: vs XLA-quantized kernel")

    ids_np = np.asarray(ids)
    n_exp = weights.w_gu_i4.shape[1 if weights.w_gu_i4.ndim == 4 else 0]
    dead_rows = ~np.any((ids_np >= 0) & (ids_np < n_exp) & (np.asarray(rw) > 0.0), axis=1)
    if dead_rows.any():
        np.testing.assert_array_equal(got[dead_rows], 0.0)


def test_tp4_dedup_prologue_quant_group_size_128_matches_ref():
    """`G=128` takes the `lcm(G, 128)` slice fallback and single-group chunks."""
    rng = np.random.default_rng(9300)
    n_tok = 24
    weights = _make_tp4_weights(rng, n_experts=16, k_dim=512, i_loc=256, d_dim=256, group_size=W4A8_G128)
    x = jnp.asarray(rng.normal(0.0, 0.4, (n_tok, 512)), dtype=jnp.bfloat16)
    ids = jnp.asarray(rng.integers(-1, 16, (n_tok, 8)), dtype=jnp.int32)
    rw = jnp.asarray(rng.uniform(0.05, 1.0, (n_tok, 8)), dtype=jnp.float32)
    ref = np.asarray(
        moe_tp4_w4a8_ref(x, ids, rw, weights, group_size=W4A8_G128, axis_name=None, w4a16=False),
        dtype=np.float32,
    )
    got = _run_dedup_interpret(x, ids, rw, weights, group_size=W4A8_G128, prologue_quant=True)
    np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    ("n_tok", "n_experts", "k_top", "opt_in", "expect_prologue"),
    [
        (9, 24, 8, True, True),
        (64, 24, 8, True, True),
        (128, 24, 8, True, True),
        (64, 24, 8, False, False),  # the kernel-level default never reaches the opt-in variant
        (128, 24, 8, False, False),
        (129, 24, 8, True, False),  # `bm = 16` regime was not measured: keeps the XLA-quantized kernel
        (256, 24, 8, True, False),
        (64, 1100, 8, True, False),  # expert id does not fit the 10-bit field
        (128, 24, 32, True, False),  # 4096 routes: route position does not fit the 12-bit field
    ],
)
def test_tp4_dedup_prologue_quant_dispatch_boundaries(monkeypatch, n_tok, n_experts, k_top, opt_in, expect_prologue):
    calls: list[int] = []
    real = device_kernels._w4a8_moe_tp4_dedup_in_vmem_prologue_quant_pallas

    def _spy(x, *a, **kw):
        calls.append(int(x.shape[0]))
        return real(x, *a, **kw)

    monkeypatch.setattr(device_kernels, "_w4a8_moe_tp4_dedup_in_vmem_prologue_quant_pallas", _spy)
    k_dim, i_loc, d_dim = 384, 192, 256
    w = W4A8TP4ExpertWeights(
        jax.ShapeDtypeStruct((n_experts, k_dim, 2 * i_loc), jnp.int4),
        jax.ShapeDtypeStruct((n_experts, 8, 2 * i_loc), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_experts, i_loc, d_dim), jnp.int4),
        jax.ShapeDtypeStruct((n_experts, 8, d_dim), jnp.bfloat16),
    )
    out = jax.eval_shape(
        lambda xi, ii, ri, wi: w4a8_moe_tp4_dedup_in_vmem_pallas(xi, ii, ri, wi, prologue_quant=opt_in),
        jax.ShapeDtypeStruct((n_tok, k_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_tok, k_top), jnp.int32),
        jax.ShapeDtypeStruct((n_tok, k_top), jnp.float32),
        w,
    )
    assert out.shape == (n_tok, d_dim)
    assert calls == ([n_tok] if expect_prologue else [])


def _tp4_weight_specs(*, n_layers, n_experts, k_dim, i_loc, d_dim, group_size=W4A8_DEFAULT_GROUP_SIZE):
    lead = () if n_layers is None else (n_layers,)
    gu_rows = -(-(k_dim // group_size) // 8) * 8
    dn_rows = -(-(i_loc // group_size) // 8) * 8
    return W4A8TP4ExpertWeights(
        jax.ShapeDtypeStruct(lead + (n_experts, k_dim, 2 * i_loc), jnp.int4),
        jax.ShapeDtypeStruct(lead + (n_experts, gu_rows, 2 * i_loc), jnp.bfloat16),
        jax.ShapeDtypeStruct(lead + (n_experts, i_loc, d_dim), jnp.int4),
        jax.ShapeDtypeStruct(lead + (n_experts, dn_rows, d_dim), jnp.bfloat16),
    )


_PRODUCTION_TP4 = dict(n_layers=2, n_experts=384, k_dim=4608, i_loc=576, d_dim=4608)


def _forward_reaches_prologue_candidate(monkeypatch, n_tok, *, k_top=8, group_size=W4A8_DEFAULT_GROUP_SIZE, **dims):
    """Trace the serving dispatch `moe_tp4_w4a8_forward` and report whether the candidate kernel was traced."""
    calls: list[int] = []
    real = device_kernels._w4a8_moe_tp4_dedup_in_vmem_prologue_quant_pallas

    def _spy(x, *a, **kw):
        calls.append(int(x.shape[0]))
        return real(x, *a, **kw)

    monkeypatch.setattr(device_kernels, "_w4a8_moe_tp4_dedup_in_vmem_prologue_quant_pallas", _spy)
    dims = {**_PRODUCTION_TP4, **dims}
    n_layers = dims["n_layers"]
    out = jax.eval_shape(
        lambda xi, ii, ri, li, wi: moe_mod.moe_tp4_w4a8_forward(
            xi, ii, ri, wi, layer_idx=li, group_size=group_size, axis_name=None, use_pallas=True
        ),
        jax.ShapeDtypeStruct((n_tok, dims["k_dim"]), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_tok, k_top), jnp.int32),
        jax.ShapeDtypeStruct((n_tok, k_top), jnp.float32),
        None if n_layers is None else jax.ShapeDtypeStruct((), jnp.int32),
        _tp4_weight_specs(group_size=group_size, **dims),
    )
    assert out.shape == (n_tok, dims["d_dim"])
    return calls == [n_tok]


@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize(
    ("n_tok", "overrides", "tested"),
    [
        (64, {}, True),
        (96, {}, True),
        (128, {}, True),
        (129, {}, False),  # `bm = 16` regime: the T=129 control stays on the XLA-quantized kernel
        (72, {}, False),  # inside the kernel's range but never measured
        (64, dict(n_experts=24), False),
        (64, dict(i_loc=384), False),  # the engine-test / draft-sized layout
        (64, dict(n_layers=None), False),  # 3D weights
        (64, dict(k_top=4), False),
    ],
)
def test_serving_dispatch_reaches_prologue_candidate_only_when_opted_in_on_tested_shapes(
    monkeypatch, n_tok, overrides, tested, opt_in
):
    monkeypatch.setattr(moe_mod, "_PROLOGUE_QUANT_OPT_IN", opt_in, raising=False)
    reached = _forward_reaches_prologue_candidate(monkeypatch, n_tok, **overrides)
    assert reached == (opt_in and tested)


def test_serving_dispatch_with_flag_lowers_a_different_single_mosaic_program(monkeypatch):
    def _hlo(opt_in: bool) -> str:
        monkeypatch.setattr(moe_mod, "_PROLOGUE_QUANT_OPT_IN", opt_in, raising=False)
        return (
            jax.jit(lambda xi, ii, ri, li, wi: moe_mod.moe_tp4_w4a8_forward(
                xi, ii, ri, wi, layer_idx=li, axis_name=None, use_pallas=True
            ))
            .trace(
                jax.ShapeDtypeStruct((64, 4608), jnp.bfloat16),
                jax.ShapeDtypeStruct((64, 8), jnp.int32),
                jax.ShapeDtypeStruct((64, 8), jnp.float32),
                jax.ShapeDtypeStruct((), jnp.int32),
                _tp4_weight_specs(**_PRODUCTION_TP4),
            )
            .lower(lowering_platforms=("tpu",))
            .as_text("hlo")
        )

    off, on = _hlo(False), _hlo(True)
    assert off.count('custom_call_target="tpu_custom_call"') == 1
    assert on.count('custom_call_target="tpu_custom_call"') == 1
    assert on != off


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, True), ("", True), ("1", True), (" 1 ", True), ("yes", True), ("0", False), ("false", False), ("off", False), ("no", False)],
)
def test_prologue_quant_opt_in_is_read_from_the_environment_once(value, expected):
    env = {} if value is None else {moe_mod._PROLOGUE_QUANT_ENV: value}
    assert moe_mod._prologue_quant_opt_in_from_env(env) is expected


@pytest.mark.parametrize("prologue_quant", [False, True])
@pytest.mark.parametrize("n_tok", [64, 96, 128, 144])
def test_tp4_dedup_in_vmem_real_inkling2_shapes_lower_to_mosaic(n_tok: int, prologue_quant: bool):
    """Real `K=4608, I_loc=576, D=4608, E=384` 4D shapes trace and lower to a single Mosaic custom call."""
    w4d_real = W4A8TP4ExpertWeights(
        jax.ShapeDtypeStruct((2, 384, 4608, 1152), jnp.int4),
        jax.ShapeDtypeStruct((2, 384, 48, 1152), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 384, 576, 4608), jnp.int4),
        jax.ShapeDtypeStruct((2, 384, 8, 4608), jnp.bfloat16),
    )
    hlo = (
        jax.jit(lambda xi, ii, ri, li, wi: w4a8_moe_tp4_dedup_in_vmem_pallas(
            xi, ii, ri, wi, layer_idx=li, prologue_quant=prologue_quant
        ))
        .trace(
            jax.ShapeDtypeStruct((n_tok, 4608), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tok, 8), jnp.int32),
            jax.ShapeDtypeStruct((n_tok, 8), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.int32),
            w4d_real,
        )
        .lower(lowering_platforms=("tpu",))
        .as_text("hlo")
    )
    assert hlo.count('custom_call_target="tpu_custom_call"') == 1


@pytest.mark.parametrize(("g_blk", "k_dim", "q_bn"), [(64, 768, 768), (96, 768, 384), (128, 384, 128)])
def test_tp4_prologue_quantization_matches_dynamic_quantize_activations_i8(g_blk: int, k_dim: int, q_bn: int):
    """In-kernel prologue quantization is code-for-code equal to `dynamic_quantize_activations_i8`.

    The data is tie-rich on purpose: many elements are exactly `absmax / 2` (and `absmax / 4`, ...), where
    `|x| * 127 / absmax = k + 0.5` and a one-ulp scale difference flips the INT8 code.
    """
    from jax.experimental import pallas as pl

    rng = np.random.default_rng(9200 + g_blk + q_bn)
    n_valid = g_blk - 5
    x_np = rng.normal(0.0, 0.4, (g_blk, k_dim)).astype(np.float32)
    x_np[3] = 0.0  # all-zero row: scale 0, codes 0
    x_np[n_valid:] = 0.0  # padded tail rows
    x_np[7, 11] *= 40.0  # one dominant element
    for r in range(g_blk):  # plant exact ties relative to each row's bf16 absmax
        if r == 3 or r >= n_valid:
            continue
        am = float(jnp.asarray(np.abs(x_np[r]).max(), dtype=jnp.bfloat16))
        for j, frac in enumerate((0.5, 0.25, 0.75, 0.125)):
            x_np[r, (13 * j + r) % k_dim] = am * frac * (1 if (r + j) % 2 == 0 else -1)
    x = jnp.asarray(x_np, dtype=jnp.bfloat16)
    want_i8, want_sc = (np.asarray(a) for a in jax.jit(dynamic_quantize_activations_i8)(x))

    def _kernel(xr, oi8, osc):
        device_kernels._tp4_quantize_prologue_vmem(xr, oi8, osc, bm=8, g_blk=g_blk, q_bn=q_bn, n_q_chunks=k_dim // q_bn)

    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=False)):
            got_i8, got_sc = pl.pallas_call(
                _kernel,
                out_shape=[
                    jax.ShapeDtypeStruct((g_blk, k_dim), jnp.int8),
                    jax.ShapeDtypeStruct((8, 128), jnp.float32),
                ],
            )(x)
    finally:
        pltpu.reset_tpu_interpret_mode_state()
    got_i8, got_sc = np.asarray(got_i8), np.asarray(got_sc)

    # Scales: every one of the 8 rows holds the per-token scale in lane order; lanes past `g_blk` are 0.
    assert np.all(got_sc[:, g_blk:] == 0.0)
    for r in range(8):
        np.testing.assert_array_equal(got_sc[r, :g_blk], want_sc.astype(np.float32))
    assert got_sc[0, 3] == 0.0 and np.all(got_i8[3] == 0) and np.all(got_i8[n_valid:] == 0)
    np.testing.assert_array_equal(got_i8, want_i8)


def test_moe_dedup_bench_runner_rejects_mismatched_outputs():
    """The on-device runner's parity gate must reject wrong values, bad masked rows and non-finite output."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_moe_dedup_prologue_quant.py"
    spec = importlib.util.spec_from_file_location("bench_moe_dedup_prologue_quant", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    rng = np.random.default_rng(1)
    old = rng.normal(0.0, 0.1, (16, 32)).astype(np.float32)
    old[4] = 0.0
    assert bench.check_parity(old, old.copy(), [4], 1e-2, 1e-2)["ok"]

    wrong = old.copy()
    wrong[2, 3] += 0.5
    assert not bench.check_parity(old, wrong, [4], 1e-2, 1e-2)["ok"]

    leaked = old.copy()
    leaked[4, 0] = 1e-6  # tiny, within tolerance, but a masked row must be exactly zero
    assert not bench.check_parity(old, leaked, [4], 1e-2, 1e-2)["ok"]

    nan = old.copy()
    nan[0, 0] = np.nan
    assert not bench.check_parity(old, nan, [4], 1e-2, 1e-2)["ok"]
    assert not bench.check_parity(old, old[:8], [], 1e-2, 1e-2)["ok"]


def test_fast_pack_tp4_tiles_with_inv_parity_and_runs():
    """Verify fast single-key TP4 packer matches ragged tile counts, run tables, and inverse scatter."""
    rng = np.random.default_rng(7)
    n_tok, k_dim, k_top, n_experts, tile_rows = 128, 128, 8, 32, 32
    x_i8 = jnp.asarray(rng.integers(-100, 100, (n_tok, k_dim)), dtype=jnp.int8)
    x_sc = jnp.asarray(rng.uniform(0.01, 0.2, (n_tok,)), dtype=jnp.float32)
    ids = rng.integers(0, n_experts, (n_tok, k_top), dtype=np.int32)
    wts = rng.uniform(0.05, 0.5, (n_tok, k_top)).astype(np.float32)
    # Mask last 19 tokens (padded tail) to verify zero-leak invalid-route handling
    ids[109:, :] = -1
    wts[109:, :] = 0.0
    ids_j, wts_j = jnp.asarray(ids), jnp.asarray(wts)
    max_tiles = moe_mod.choose_moe_max_tiles(n_tok, k_top, n_experts, tile_rows=tile_rows)

    tx, txs, trw, te, na, ue, ut0, uc, nr, tsi, tsv = moe_mod.fast_pack_tp4_tiles_with_inv(
        x_i8, x_sc, ids_j, wts_j, n_experts=n_experts, max_tiles=max_tiles, tile_rows=tile_rows
    )
    # 1. Reconstruct x * rw per token via inverse map (exact equality with sum(x * rw) over valid routes)
    vals = (tx.astype(jnp.float32) * txs[:, :, None] * trw[:, :, None]).reshape(max_tiles * tile_rows, k_dim)
    got = jnp.sum(jnp.where(tsv[:, :, None], vals[tsi], 0.0), axis=1)
    want = jnp.sum(
        jnp.where(
            (ids_j >= 0)[:, :, None],
            (x_i8.astype(jnp.float32) * x_sc[:, None])[:, None, :] * wts_j[:, :, None],
            0.0,
        ),
        axis=1,
    )
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)
    assert np.all(np.asarray(got[109:]) == 0.0)

    # 2. Verify expert run table (u_eid, u_t0, u_cnt, n_runs) tiles cover exact active tile range [0..na)
    n_runs_i = int(nr)
    n_act_i = int(na)
    assert int(jnp.sum(uc[:n_runs_i])) == n_act_i
    te_np = np.asarray(te)
    for r in range(n_runs_i):
        e = int(ue[r])
        t0 = int(ut0[r])
        c = int(uc[r])
        assert c >= 1
        assert np.all(te_np[t0 : t0 + c] == e)

    # 3. All-masked edge case -> n_runs == 0, n_act == 0, all outputs zero
    _, _, _, _, na0, _, _, _, nr0, _, tsv0 = moe_mod.fast_pack_tp4_tiles_with_inv(
        x_i8, x_sc, jnp.full_like(ids_j, -1), jnp.zeros_like(wts_j),
        n_experts=n_experts, max_tiles=max_tiles, tile_rows=tile_rows,
    )
    assert int(na0) == 0 and int(nr0) == 0 and not bool(jnp.any(tsv0))
