"""CPU parity, Pallas race-checked interpret, and 4-chip TPU v5p-8 AOT verification for
`src/torad_tpu/kernels/collectives/overlap.py`.

Run with:
    JAX_PLATFORMS=cpu pytest tests/test_ici_overlap.py -q
"""

from __future__ import annotations

import os
import subprocess
import sys

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import topologies
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from benchmarks.harness.local_check import check_aot
from torad_tpu.kernels.moe.w4a8 import (
    W8A8DenseWeight,
    quantize_w8a8_dense_jax,
    w8a8_dense_linear,
)
from torad_tpu.kernels.collectives.overlap import (
    ag_w8a8_matmul_ref,
    choose_ag_w8a8_block_sizes,
    depthwise_short_conv_1d,
    pallas_ag_w8a8_matmul_sharded,
    pallas_ag_w8a8_matmul_v3,
    prepack_w8a8_for_pipelined_scatter,
    psum_scatter_depthwise_conv_allgather_v3,
    shard_post_conv_state,
    shard_post_conv_weights,
    short_conv_sharding_report,
    w8a8_psum_scatter_depthwise_conv_allgather_v3,
    w8a8_row_parallel_overlapped_psum_v3,
)
from torad_tpu.models.inkling2_small.numerics import _short_conv_1d
from torad_tpu.models.inkling2_small.config import HIDDEN_SIZE, V5P_NUM_CHIPS


# ---------------------------------------------------------------------------
# 1. `w8a8_row_parallel_overlapped_psum_v3` Parity Across B in {1, 8, 24}, Q in {1, 8, 512}
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def wo_tp4_weights() -> tuple[jax.Array, jax.Array]:
    """4 TP shards of Inkling 2 Small row-parallel `w_o` (`(4, 1536, 4608)` int8 + `(4, 4608)` f32)."""
    rng = np.random.default_rng(2026)
    k_shard = 1536
    n_out = HIDDEN_SIZE  # 4608
    wi_list = []
    ws_list = []
    for _ in range(V5P_NUM_CHIPS):
        w_f32 = jnp.asarray(rng.normal(0.0, 0.04, (k_shard, n_out)), dtype=jnp.float32)
        wq = quantize_w8a8_dense_jax(w_f32)
        wi_list.append(wq.w_i8)
        ws_list.append(wq.w_sc)
    return jnp.stack(wi_list, axis=0), jnp.stack(ws_list, axis=0)


@pytest.mark.parametrize("num_chunks", [2, 4])
@pytest.mark.parametrize("bsz", [1, 8, 24])
@pytest.mark.parametrize("q_len", [1, 8, 512])
def test_w8a8_row_parallel_overlapped_psum_v3_parity(
    wo_tp4_weights: tuple[jax.Array, jax.Array],
    num_chunks: int,
    bsz: int,
    q_len: int,
):
    """Bit-exact (`max_abs == 0.0`, `< 1e-5`) parity vs monolithic `w8a8_dense_linear` + `lax.psum`."""
    # Keep total token footprint bounded on B=24, Q=512 (~75 MB transient across 4 shards, fast <0.3s)
    rng = np.random.default_rng(1000 + num_chunks * 100 + bsz * 10 + (q_len % 97))
    k_shard = 1536
    w_i8_tp, w_sc_tp = wo_tp4_weights

    x_tp = jnp.asarray(
        rng.normal(0.0, 0.5, (V5P_NUM_CHIPS, bsz, q_len, k_shard)),
        dtype=jnp.bfloat16,
    )
    # Include an all-zero row when bsz > 1 to verify zero-row scale safety (`inv_sc == 0`)
    if bsz > 1:
        x_tp = x_tp.at[:, -1, 0, :].set(jnp.bfloat16(0.0))

    @jax.jit
    def _run_ref(xs, wi, ws):
        return jax.vmap(
            lambda x_c, wi_c, ws_c: lax.psum(
                w8a8_dense_linear(x_c, W8A8DenseWeight(wi_c, ws_c)),
                axis_name="tp",
            ),
            axis_name="tp",
        )(xs, wi, ws)

    @jax.jit
    def _run_overlapped(xs, wi, ws):
        return jax.vmap(
            lambda x_c, wi_c, ws_c: w8a8_row_parallel_overlapped_psum_v3(
                x_c,
                W8A8DenseWeight(wi_c, ws_c),
                axis_name="tp",
                num_chunks=num_chunks,
            ),
            axis_name="tp",
        )(xs, wi, ws)

    ref_out = _run_ref(x_tp, w_i8_tp, w_sc_tp)
    got_out = _run_overlapped(x_tp, w_i8_tp, w_sc_tp)

    assert got_out.shape == (V5P_NUM_CHIPS, bsz, q_len, HIDDEN_SIZE)
    assert got_out.dtype == jnp.bfloat16
    max_abs = float(jnp.max(jnp.abs(got_out.astype(jnp.float32) - ref_out.astype(jnp.float32))))
    assert max_abs < 1e-5, f"Mismatch for B={bsz}, Q={q_len}, chunks={num_chunks}: max_abs={max_abs}"
    np.testing.assert_array_equal(np.asarray(got_out), np.asarray(ref_out))


@pytest.mark.parametrize("num_chunks", [1, 2, 4])
def test_w8a8_row_parallel_overlapped_scatter_and_prepack_parity(
    wo_tp4_weights: tuple[jax.Array, jax.Array],
    num_chunks: int,
):
    """Verify `scatter_output=True` (both unpermuted and offline `prepacked_scatter=True`) matches `psum`."""
    rng = np.random.default_rng(314 + num_chunks)
    w_i8_tp, w_sc_tp = wo_tp4_weights
    x_tp = jnp.asarray(rng.normal(0.0, 0.5, (V5P_NUM_CHIPS, 4, 8, 1536)), dtype=jnp.bfloat16)

    ref_full = jax.vmap(
        lambda x_c, wi_c, ws_c: lax.psum(
            w8a8_dense_linear(x_c, W8A8DenseWeight(wi_c, ws_c)),
            axis_name="tp",
        ),
        axis_name="tp",
    )(x_tp, w_i8_tp, w_sc_tp)[0]

    scat_raw = jax.vmap(
        lambda x_c, wi_c, ws_c: w8a8_row_parallel_overlapped_psum_v3(
            x_c,
            W8A8DenseWeight(wi_c, ws_c),
            axis_name="tp",
            num_chunks=num_chunks,
            scatter_output=True,
            tp_size=V5P_NUM_CHIPS,
        ),
        axis_name="tp",
    )(x_tp, w_i8_tp, w_sc_tp)
    assert scat_raw.shape == (V5P_NUM_CHIPS, 4, 8, HIDDEN_SIZE // V5P_NUM_CHIPS)
    gathered_raw = jnp.concatenate([scat_raw[r] for r in range(V5P_NUM_CHIPS)], axis=-1)
    np.testing.assert_array_equal(np.asarray(gathered_raw), np.asarray(ref_full))

    # Offline prepacked weights avoid any runtime column gather in HBM
    packed = [
        prepack_w8a8_for_pipelined_scatter(
            W8A8DenseWeight(w_i8_tp[r], w_sc_tp[r]),
            tp_size=V5P_NUM_CHIPS,
            num_chunks=num_chunks,
        )
        for r in range(V5P_NUM_CHIPS)
    ]
    p_i8 = jnp.stack([p.w_i8 for p in packed], axis=0)
    p_sc = jnp.stack([p.w_sc for p in packed], axis=0)
    scat_pre = jax.vmap(
        lambda x_c, wi_c, ws_c: w8a8_row_parallel_overlapped_psum_v3(
            x_c,
            W8A8DenseWeight(wi_c, ws_c),
            axis_name="tp",
            num_chunks=num_chunks,
            scatter_output=True,
            prepacked_scatter=True,
            tp_size=V5P_NUM_CHIPS,
        ),
        axis_name="tp",
    )(x_tp, p_i8, p_sc)
    gathered_pre = jnp.concatenate([scat_pre[r] for r in range(V5P_NUM_CHIPS)], axis=-1)
    np.testing.assert_array_equal(np.asarray(gathered_pre), np.asarray(ref_full))


# ---------------------------------------------------------------------------
# 2. `psum_scatter_depthwise_conv_allgather_v3` Exact FP32 & BF16 Parity + 4x HBM/VPU Proof
# ---------------------------------------------------------------------------
def _short_conv_1d_fp32_ref(
    x_in: jax.Array,
    past: jax.Array,
    w_static: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Pure FP32 reference for depthwise `K=4` ShortConv (zero BF16 rounding)."""
    return depthwise_short_conv_1d(x_in, past, w_static, None, preserve_fp32=True)


@pytest.mark.parametrize("bsz,q_len", [(1, 1), (1, 8), (8, 1), (8, 8), (24, 8), (1, 512), (8, 512)])
def test_psum_scatter_depthwise_conv_allgather_v3_exact_fp32_and_bf16_parity(bsz: int, q_len: int):
    """Prove `max_abs == 0.0` in FP32 and `< 1e-5` (bit-exact `0.0`) in BF16 vs `psum` + `_short_conv_1d`."""
    rng = np.random.default_rng(500 + bsz * 17 + q_len)
    x_loc_f32 = jnp.asarray(
        rng.normal(0.0, 0.5, (V5P_NUM_CHIPS, bsz, q_len, HIDDEN_SIZE)),
        dtype=jnp.float32,
    )
    past_f32 = jnp.asarray(rng.normal(0.0, 0.5, (bsz, 3, HIDDEN_SIZE)), dtype=jnp.float32)
    w_static = jnp.asarray(rng.normal(0.0, 0.25, (HIDDEN_SIZE, 4)), dtype=jnp.float32)

    past_sharded_f32 = shard_post_conv_state(past_f32, tp_size=V5P_NUM_CHIPS)
    w_sharded = shard_post_conv_weights(w_static, tp_size=V5P_NUM_CHIPS)
    assert past_sharded_f32.shape == (V5P_NUM_CHIPS, bsz, 3, 1152)
    assert w_sharded.shape == (V5P_NUM_CHIPS, 1152, 4)
    # Per-chip HBM bytes is 4x smaller (and 4-chip cluster bytes equals 1x unsharded instead of 4x replicated!)
    assert past_sharded_f32[0].nbytes == past_f32.nbytes // V5P_NUM_CHIPS
    assert past_sharded_f32.nbytes == (past_f32.nbytes * V5P_NUM_CHIPS) // V5P_NUM_CHIPS

    # --- A) Exact FP32 parity (`max_abs == 0.0` on exact dyadic floats; `<= 2` FMA ULPs on Gaussian) ---
    x_dyadic = jnp.asarray(
        rng.integers(-8, 9, (V5P_NUM_CHIPS, bsz, q_len, HIDDEN_SIZE)), dtype=jnp.float32
    ) * jnp.float32(0.25)
    past_dyadic = jnp.asarray(
        rng.integers(-8, 9, (bsz, 3, HIDDEN_SIZE)), dtype=jnp.float32
    ) * jnp.float32(0.25)
    w_dyadic = jnp.asarray(
        rng.integers(-4, 5, (HIDDEN_SIZE, 4)), dtype=jnp.float32
    ) * jnp.float32(0.25)
    past_dyadic_shd = shard_post_conv_state(past_dyadic, tp_size=V5P_NUM_CHIPS)
    w_dyadic_shd = shard_post_conv_weights(w_dyadic, tp_size=V5P_NUM_CHIPS)

    @jax.jit
    def _ref_fp32(xl, pf, wf):
        def _body(x_c):
            s = lax.psum(x_c, axis_name="tp")
            return _short_conv_1d_fp32_ref(s, pf, wf)

        return jax.vmap(_body, axis_name="tp")(xl)

    @jax.jit
    def _got_fp32(xl, ps, ws):
        return jax.vmap(
            lambda x_c, p_c, w_c: psum_scatter_depthwise_conv_allgather_v3(
                x_c, p_c, w_c, axis_name="tp", tp_size=V5P_NUM_CHIPS, preserve_fp32=True
            ),
            axis_name="tp",
        )(xl, ps, ws)

    ref_dy_o, ref_dy_w = _ref_fp32(x_dyadic, past_dyadic, w_dyadic)
    got_dy_o, got_dy_w = _got_fp32(x_dyadic, past_dyadic_shd, w_dyadic_shd)
    assert float(jnp.max(jnp.abs(got_dy_o - ref_dy_o))) == 0.0
    got_dy_w_full = jnp.concatenate([got_dy_w[r] for r in range(V5P_NUM_CHIPS)], axis=-1)
    assert float(jnp.max(jnp.abs(got_dy_w_full - ref_dy_w[0]))) == 0.0

    ref_o_f32, ref_w_f32 = _ref_fp32(x_loc_f32, past_f32, w_static)
    got_o_f32, got_w_f32 = _got_fp32(x_loc_f32, past_sharded_f32, w_sharded)
    max_abs_f32 = float(jnp.max(jnp.abs(got_o_f32 - ref_o_f32)))
    assert max_abs_f32 < 5e-7, f"Expected <= 2 FP32 FMA ULPs, got max_abs={max_abs_f32}"
    got_w_f32_full = jnp.concatenate([got_w_f32[r] for r in range(V5P_NUM_CHIPS)], axis=-1)
    assert float(jnp.max(jnp.abs(got_w_f32_full - ref_w_f32[0]))) == 0.0

    # --- B) Production BF16 parity against `live_tpu_v3_runner._short_conv_1d` (`max_abs == 0.0 < 1e-5`) ---
    x_loc_bf16 = x_loc_f32.astype(jnp.bfloat16)
    past_bf16 = past_f32.astype(jnp.bfloat16)
    past_sharded_bf16 = shard_post_conv_state(past_bf16, tp_size=V5P_NUM_CHIPS)

    @jax.jit
    def _ref_bf16(xl):
        def _body(x_c):
            s = lax.psum(x_c, axis_name="tp")
            return _short_conv_1d(s, past_bf16, w_static, None)

        return jax.vmap(_body, axis_name="tp")(xl)

    @jax.jit
    def _got_bf16_sharded(xl, ps, ws):
        return jax.vmap(
            lambda x_c, p_c, w_c: psum_scatter_depthwise_conv_allgather_v3(
                x_c, p_c, w_c, axis_name="tp", tp_size=V5P_NUM_CHIPS
            ),
            axis_name="tp",
        )(xl, ps, ws)

    ref_o_bf16, ref_w_bf16 = _ref_bf16(x_loc_bf16)
    got_o_bf16, got_w_bf16 = _got_bf16_sharded(x_loc_bf16, past_sharded_bf16, w_sharded)

    assert got_o_bf16.shape == (V5P_NUM_CHIPS, bsz, q_len, HIDDEN_SIZE)
    assert got_w_bf16.shape == (V5P_NUM_CHIPS, bsz, 3 + q_len, 1152)
    max_abs_bf16 = float(
        jnp.max(jnp.abs(got_o_bf16.astype(jnp.float32) - ref_o_bf16.astype(jnp.float32)))
    )
    assert max_abs_bf16 < 1e-5

    got_w_bf16_full = jnp.concatenate([got_w_bf16[r] for r in range(V5P_NUM_CHIPS)], axis=-1)
    np.testing.assert_array_equal(np.asarray(got_w_bf16_full), np.asarray(ref_w_bf16[0]))


def test_psum_scatter_conv_dspark_verify8_rollback_and_fused_wo_wrapper(
    wo_tp4_weights: tuple[jax.Array, jax.Array],
):
    """Verify DSpark verify-8 (`Q=8`) partial-accept state rollback + subsequent `Q=1` step & fused `w_o`."""
    rng = np.random.default_rng(909)
    bsz = 4
    w_i8_tp, w_sc_tp = wo_tp4_weights
    gated_8 = jnp.asarray(rng.normal(0.0, 0.5, (V5P_NUM_CHIPS, bsz, 8, 1536)), dtype=jnp.bfloat16)
    gated_1 = jnp.asarray(rng.normal(0.0, 0.5, (V5P_NUM_CHIPS, bsz, 1, 1536)), dtype=jnp.bfloat16)
    past_rep = jnp.asarray(rng.normal(0.0, 0.5, (bsz, 3, HIDDEN_SIZE)), dtype=jnp.bfloat16)
    w_static = jnp.asarray(rng.normal(0.0, 0.25, (HIDDEN_SIZE, 4)), dtype=jnp.float32)

    past_shd = shard_post_conv_state(past_rep, tp_size=V5P_NUM_CHIPS)
    w_shd = shard_post_conv_weights(w_static, tp_size=V5P_NUM_CHIPS)

    # Also test auto-slicing when replicated `past_rep` and `w_static` are passed directly!
    out_auto, win_auto = jax.vmap(
        lambda g_c, wi_c, ws_c: w8a8_psum_scatter_depthwise_conv_allgather_v3(
            g_c, W8A8DenseWeight(wi_c, ws_c), past_rep, w_static, axis_name="tp"
        ),
        axis_name="tp",
    )(gated_8, w_i8_tp, w_sc_tp)

    out_shd, win_shd = jax.vmap(
        lambda g_c, wi_c, ws_c, p_c, wc_c: w8a8_psum_scatter_depthwise_conv_allgather_v3(
            g_c, W8A8DenseWeight(wi_c, ws_c), p_c, wc_c, axis_name="tp", num_chunks=2
        ),
        axis_name="tp",
    )(gated_8, w_i8_tp, w_sc_tp, past_shd, w_shd)

    ref_o8, ref_win8 = jax.vmap(
        lambda g_c, wi_c, ws_c: _short_conv_1d(
            lax.psum(w8a8_dense_linear(g_c, W8A8DenseWeight(wi_c, ws_c)), axis_name="tp"),
            past_rep,
            w_static,
            None,
        ),
        axis_name="tp",
    )(gated_8, w_i8_tp, w_sc_tp)

    np.testing.assert_array_equal(np.asarray(out_auto), np.asarray(ref_o8))
    np.testing.assert_array_equal(np.asarray(out_shd), np.asarray(ref_o8))
    np.testing.assert_array_equal(np.asarray(win_auto), np.asarray(win_shd))

    # Simulate variable per-row DSpark accept counts `n_accepts in [1..8]` (`win[:, n_acc : n_acc + 3, :]`)
    n_accepts = jnp.array([1, 4, 7, 8], dtype=jnp.int32)
    offsets = n_accepts[:, None] + jnp.arange(3, dtype=jnp.int32)[None, :]
    b_idx = jnp.arange(bsz, dtype=jnp.int32)[:, None]

    next_past_rep = ref_win8[0][b_idx, offsets, :]           # (B, 3, 4608)
    next_past_shd = win_shd[:, b_idx, offsets, :]            # (4, B, 3, 1152)

    out1_shd, _ = jax.vmap(
        lambda g_c, wi_c, ws_c, p_c, wc_c: w8a8_psum_scatter_depthwise_conv_allgather_v3(
            g_c, W8A8DenseWeight(wi_c, ws_c), p_c, wc_c, axis_name="tp"
        ),
        axis_name="tp",
    )(gated_1, w_i8_tp, w_sc_tp, next_past_shd, w_shd)

    out1_ref, _ = jax.vmap(
        lambda g_c, wi_c, ws_c: _short_conv_1d(
            lax.psum(w8a8_dense_linear(g_c, W8A8DenseWeight(wi_c, ws_c)), axis_name="tp"),
            next_past_rep,
            w_static,
            None,
        ),
        axis_name="tp",
    )(gated_1, w_i8_tp, w_sc_tp)

    np.testing.assert_array_equal(np.asarray(out1_shd), np.asarray(out1_ref))


def test_short_conv_sharding_report_exact_4x_hbm_and_vpu_savings():
    """Verify exact 4.0x HBM3 state (`~540 MiB -> ~135 MiB/chip`) and 4.0x VPU FLOP reduction."""
    rep_213 = short_conv_sharding_report(slot_table_size=213, batch_size=24, q_len=8)
    assert rep_213.sharded_channels_per_chip == 1152
    assert rep_213.state_reduction_ratio == 4.0
    assert rep_213.vpu_reduction_ratio == 4.0
    assert 539.0 <= rep_213.replicated_state_mib_per_chip <= 540.0
    assert 134.7 <= rep_213.sharded_state_mib_per_chip <= 135.0
    assert rep_213.replicated_step_hbm_bytes_per_chip == 4 * rep_213.sharded_step_hbm_bytes_per_chip
    assert "4.0x" in rep_213.summary()

    # Verify `has_tp_axis=True` slices an existing `(C=4, L=2, S=4, 3, 4608)` replicated state -> `(4, 2, 4, 3, 1152)`
    base_state = jnp.arange(2 * 4 * 3 * HIDDEN_SIZE, dtype=jnp.float32).reshape(2, 4, 3, HIDDEN_SIZE)
    rep_4chip = jnp.broadcast_to(base_state[None, ...], (V5P_NUM_CHIPS, 2, 4, 3, HIDDEN_SIZE))
    shd_from_rep = shard_post_conv_state(rep_4chip, tp_size=V5P_NUM_CHIPS, has_tp_axis=True)
    shd_from_raw = shard_post_conv_state(base_state, tp_size=V5P_NUM_CHIPS, has_tp_axis=False)
    assert shd_from_rep.shape == (V5P_NUM_CHIPS, 2, 4, 3, 1152)
    np.testing.assert_array_equal(np.asarray(shd_from_rep), np.asarray(shd_from_raw))


# ---------------------------------------------------------------------------
# 3. `pallas_ag_w8a8_matmul_v3` Parity (CPU `vmap` + 4-Device Pallas `InterpretParams(detect_races=True)`)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "m_per_chip,k_dim,n_loc",
    [
        (1, 512, 384),        # Global M = 4 < 32 (small-M fallback)
        (4, 512, 384),        # Global M = 16 < 32 (small-M fallback)
        (8, 1536, 1152),      # Global M = 32 (threshold)
        (16, 4608, 3776),     # Global M = 64, SWA w_qkvgr (N_loc=3776 non-128-multiple!)
        (48, 4608, 3264),     # Global M = 192, Global w_qgr (N_loc=3264 non-256-multiple!)
        (128, 1536, 1152),    # Global M = 512
    ],
)
def test_pallas_ag_w8a8_matmul_v3_vmap_parity(m_per_chip: int, k_dim: int, n_loc: int):
    """Verify exact parity of `pallas_ag_w8a8_matmul_v3` vs `lax.all_gather` + `w8a8_dense_linear`."""
    rng = np.random.default_rng(700 + m_per_chip + n_loc)
    x_tp = jnp.asarray(
        rng.normal(0.0, 0.5, (V5P_NUM_CHIPS, m_per_chip, k_dim)),
        dtype=jnp.bfloat16,
    )
    wi_list = []
    ws_list = []
    for _ in range(V5P_NUM_CHIPS):
        wq = quantize_w8a8_dense_jax(
            jnp.asarray(rng.normal(0.0, 0.04, (k_dim, n_loc)), dtype=jnp.float32)
        )
        wi_list.append(wq.w_i8)
        ws_list.append(wq.w_sc)
    wi_tp = jnp.stack(wi_list, axis=0)
    ws_tp = jnp.stack(ws_list, axis=0)

    got = jax.jit(
        jax.vmap(
            lambda xs, wi, ws: pallas_ag_w8a8_matmul_v3(
                xs, W8A8DenseWeight(wi, ws), axis_name="tp", tp_size=V5P_NUM_CHIPS
            ),
            axis_name="tp",
        )
    )(x_tp, wi_tp, ws_tp)

    ref = jax.jit(
        jax.vmap(
            lambda xs, wi, ws: w8a8_dense_linear(
                lax.all_gather(xs, axis_name="tp", axis=0, tiled=True),
                W8A8DenseWeight(wi, ws),
            ),
            axis_name="tp",
        )
    )(x_tp, wi_tp, ws_tp)

    assert got.shape == (V5P_NUM_CHIPS, V5P_NUM_CHIPS * m_per_chip, n_loc)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    # Also verify 3D `(B_per_chip, Q, K)` input support when `m_per_chip % 2 == 0`
    if m_per_chip % 2 == 0:
        x_3d = x_tp.reshape(V5P_NUM_CHIPS, m_per_chip // 2, 2, k_dim)
        got_3d = jax.jit(
            jax.vmap(
                lambda xs, wi, ws: pallas_ag_w8a8_matmul_v3(
                    xs, W8A8DenseWeight(wi, ws), axis_name="tp", tp_size=V5P_NUM_CHIPS
                ),
                axis_name="tp",
            )
        )(x_3d, wi_tp, ws_tp)
        assert got_3d.shape == (V5P_NUM_CHIPS, V5P_NUM_CHIPS * (m_per_chip // 2), 2, n_loc)
        np.testing.assert_array_equal(
            np.asarray(got_3d.reshape(got.shape)), np.asarray(ref)
        )


def test_pallas_ag_w8a8_ring_kernel_4cpu_race_checked_interpret():
    """Execute the ACTUAL `_pallas_ag_w8a8_ring_kernel` across 4 virtual devices with `detect_races=True`.

    Tests:
      - `M = 32` (`m_per_chip=8`, padded to 64), `M = 64`, `M = 192` (`m_per_chip=48`, crosses half-boundary),
        and `M = 256` (`m_per_chip=64`, unpadded exact),
      - Non-128-multiple `N_loc = 320` (`320 = 2.5 * 128 -> padded to 384`),
      - Multi-tile K-loop (`bk = 128`, `grid_k = 3`, double-buffered local DMA prefetch),
      - Back-to-back two-layer invocation reusing `collective_id=0` (verifying `double_barrier=True`
        prevents inter-call barrier races under `detect_races=True`!).
    """
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    script = """
import jax, jax.numpy as jnp, numpy as np
from jax import lax
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, PartitionSpec as P
from torad_tpu.kernels.moe.w4a8 import W8A8DenseWeight, quantize_w8a8_dense_jax, w8a8_dense_linear
from torad_tpu.kernels.collectives.overlap import pallas_ag_w8a8_matmul_sharded, pallas_ag_w8a8_matmul_v3

assert len(jax.devices()) == 4
mesh = Mesh(np.array(jax.devices()), ("tp",))
rng = np.random.default_rng(1234)

for m_total, k_dim, n_total in [(32, 384, 1280), (64, 384, 1024), (192, 384, 1024), (256, 384, 1536)]:
    x = jnp.asarray(rng.normal(0.0, 0.5, (m_total, k_dim)), dtype=jnp.bfloat16)
    wq1 = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0.0, 0.05, (k_dim, n_total)), dtype=jnp.float32))
    wq2 = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0.0, 0.05, (k_dim, n_total)), dtype=jnp.float32))

    # Back-to-back calls reusing collective_id=0 inside a single jit(shard_map)
    def _two_calls_pallas(xs, wi1, ws1, wi2, ws2):
        y1 = pallas_ag_w8a8_matmul_v3(
            xs, W8A8DenseWeight(wi1, ws1), axis_name="tp", tp_size=4,
            collective_id=0, bn=128, bk=128, use_pallas=True,
            interpret=pltpu.InterpretParams(detect_races=True),
        )
        y2 = pallas_ag_w8a8_matmul_v3(
            xs, W8A8DenseWeight(wi2, ws2), axis_name="tp", tp_size=4,
            collective_id=0, bn=128, bk=128, use_pallas=True,
            interpret=pltpu.InterpretParams(detect_races=True),
        )
        return y1, y2

    def _two_calls_ref(xs, wi1, ws1, wi2, ws2):
        xg = lax.all_gather(xs, "tp", axis=0, tiled=True)
        return (
            w8a8_dense_linear(xg, W8A8DenseWeight(wi1, ws1)),
            w8a8_dense_linear(xg, W8A8DenseWeight(wi2, ws2)),
        )

    y1_got, y2_got = jax.jit(jax.shard_map(
        _two_calls_pallas, mesh=mesh,
        in_specs=(P("tp", None), P(None, "tp"), P("tp"), P(None, "tp"), P("tp")),
        out_specs=(P(None, "tp"), P(None, "tp")),
        check_vma=False,
    ))(x, wq1.w_i8, wq1.w_sc, wq2.w_i8, wq2.w_sc)

    y1_ref, y2_ref = jax.jit(jax.shard_map(
        _two_calls_ref, mesh=mesh,
        in_specs=(P("tp", None), P(None, "tp"), P("tp"), P(None, "tp"), P("tp")),
        out_specs=(P(None, "tp"), P(None, "tp")),
        check_vma=False,
    ))(x, wq1.w_i8, wq1.w_sc, wq2.w_i8, wq2.w_sc)

    np.testing.assert_array_equal(np.asarray(y1_got), np.asarray(y1_ref))
    np.testing.assert_array_equal(np.asarray(y2_got), np.asarray(y2_ref))

# Also verify pallas_ag_w8a8_matmul_sharded mesh wrapper directly
x_s = jnp.asarray(rng.normal(0.0, 0.5, (64, 256)), dtype=jnp.bfloat16)
wq_s = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0.0, 0.05, (256, 512)), dtype=jnp.float32))
y_sharded = jax.jit(
    lambda xa, wi, ws: pallas_ag_w8a8_matmul_sharded(
        xa, wi, ws, mesh, axis_name="tp", bn=128, bk=128,
        use_pallas=True, interpret=pltpu.InterpretParams(detect_races=True),
    )
)(x_s, wq_s.w_i8, wq_s.w_sc)
y_s_ref = w8a8_dense_linear(x_s, wq_s)
np.testing.assert_array_equal(np.asarray(y_sharded), np.asarray(y_s_ref))
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    # This child always needs four devices, even when the parent shard pins one.
    flags = [flag for flag in env.get("XLA_FLAGS", "").split()
             if not flag.startswith("--xla_force_host_platform_device_count=")]
    env["XLA_FLAGS"] = " ".join([*flags, "--xla_force_host_platform_device_count=4"])
    env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"4-CPU Pallas race-checked interpret failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# 4. `$0` Single-Chip & 4-Chip TPU `v5p:2x2x1` Mosaic / XLA AOT Compilation Gate
# ---------------------------------------------------------------------------
def test_v5p_single_and_4chip_aot_compilation_and_async_hlo_overlap():
    """Verify $0 TPU `v5p` single-chip + 4-chip `v5p:2x2x1` AOT compilation & HLO async collectives."""
    try:
        topo = topologies.get_topology_desc(
            platform="tpu",
            topology_name="v5p:2x2x1",
            chips_per_host_bounds=(2, 2, 1),
            num_slices=1,
        )
    except jax.errors.JaxRuntimeError as exc:
        if "libtpu_lockfile" in str(exc):
            pytest.skip(f"libtpu_lockfile held by concurrent sibling test process: {exc}")
        raise

    # 4a. Single-chip AOT check via `benchmarks.harness.local_check.check_aot(..., target="v5p")`
    aot_single = check_aot(
        lambda x_in, wi_in, ws_in, p_in, wc_in: w8a8_psum_scatter_depthwise_conv_allgather_v3(
            x_in, W8A8DenseWeight(wi_in, ws_in), p_in, wc_in, axis_name=None, tp_size=1
        ),
        (
            jax.ShapeDtypeStruct((8, 8, 1536), jnp.bfloat16),
            jax.ShapeDtypeStruct((1536, HIDDEN_SIZE), jnp.int8),
            jax.ShapeDtypeStruct((HIDDEN_SIZE,), jnp.float32),
            jax.ShapeDtypeStruct((8, 3, HIDDEN_SIZE), jnp.bfloat16),
            jax.ShapeDtypeStruct((HIDDEN_SIZE, 4), jnp.float32),
        ),
        target="v5p",
    )
    assert aot_single.generated_code_bytes > 0

    mesh = Mesh(np.asarray(topo.devices), ("tp",))

    # 4b. 4-chip `v5p:2x2x1` AOT of `w8a8_row_parallel_overlapped_psum_v3(num_chunks=4)`:
    #     Verify XLA emits 4 distinct async `all-reduce-start` ops (NOT collapsed into 1 blocking AR)!
    def _overlapped_wo_shard(x_s, wi_s, ws_s):
        return w8a8_row_parallel_overlapped_psum_v3(
            x_s[0], W8A8DenseWeight(wi_s[0], ws_s[0]), axis_name="tp", num_chunks=4
        )[None, ...]

    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn_wo = jax.jit(
            jax.shard_map(
                _overlapped_wo_shard,
                mesh=mesh.abstract_mesh,
                in_specs=(P("tp"), P("tp"), P("tp")),
                out_specs=P("tp"),
                check_vma=False,
            ),
            in_shardings=(
                NamedSharding(mesh, P("tp")),
                NamedSharding(mesh, P("tp")),
                NamedSharding(mesh, P("tp")),
            ),
            out_shardings=NamedSharding(mesh, P("tp")),
        )
        comp_wo = (
            fn_wo.trace(
                jax.ShapeDtypeStruct((4, 24, 8, 1536), jnp.bfloat16),
                jax.ShapeDtypeStruct((4, 1536, HIDDEN_SIZE), jnp.int8),
                jax.ShapeDtypeStruct((4, HIDDEN_SIZE), jnp.float32),
            )
            .lower(lowering_platforms=("tpu",))
            .compile()
        )
        assert comp_wo.memory_analysis().generated_code_size_in_bytes > 0
        hlo_wo = comp_wo.as_text()
        ar_count = hlo_wo.count("all-reduce(") + hlo_wo.count("all-reduce-start(")
        assert ar_count >= 4, (
            f"Expected >= 4 unmerged 1152-col all-reduce ops in v5p HLO, got {ar_count}"
        )
        assert "bf16[24,8,1152]" in hlo_wo

    # 4c. 4-chip `v5p:2x2x1` AOT of `psum_scatter_depthwise_conv_allgather_v3`
    def _ps_conv_ag_shard(x_s, p_s, wc_s):
        o, w = psum_scatter_depthwise_conv_allgather_v3(
            x_s[0], p_s[0], wc_s[0], axis_name="tp", tp_size=4
        )
        return o[None, ...], w[None, ...]

    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn_ps = jax.jit(
            jax.shard_map(
                _ps_conv_ag_shard,
                mesh=mesh.abstract_mesh,
                in_specs=(P("tp"), P("tp"), P("tp")),
                out_specs=(P("tp"), P("tp")),
                check_vma=False,
            ),
            in_shardings=(
                NamedSharding(mesh, P("tp")),
                NamedSharding(mesh, P("tp")),
                NamedSharding(mesh, P("tp")),
            ),
            out_shardings=(NamedSharding(mesh, P("tp")), NamedSharding(mesh, P("tp"))),
        )
        comp_ps = (
            fn_ps.trace(
                jax.ShapeDtypeStruct((4, 24, 8, HIDDEN_SIZE), jnp.bfloat16),
                jax.ShapeDtypeStruct((4, 24, 3, 1152), jnp.bfloat16),
                jax.ShapeDtypeStruct((4, 1152, 4), jnp.float32),
            )
            .lower(lowering_platforms=("tpu",))
            .compile()
        )
        assert comp_ps.memory_analysis().generated_code_size_in_bytes > 0
        hlo_ps = comp_ps.as_text()
        assert ("reduce_scatter" in hlo_ps or "reduce-scatter" in hlo_ps) and "all-gather" in hlo_ps
        assert "bf16[24,8,1152]" in hlo_ps

    # 4d. 4-chip `v5p:2x2x1` Mosaic AOT of `pallas_ag_w8a8_matmul_sharded` (M=32 & SWA w_qkvgr N_loc=3776)
    for m_global, k_dim, n_global in [(32, 1536, 4608), (256, 4608, 4 * 3776)]:
        with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
            fn_ag = jax.jit(
                lambda xa, wi, ws: pallas_ag_w8a8_matmul_sharded(
                    xa, wi, ws, mesh.abstract_mesh, axis_name="tp"
                ),
                in_shardings=(
                    NamedSharding(mesh, P("tp", None)),
                    NamedSharding(mesh, P(None, "tp")),
                    NamedSharding(mesh, P("tp")),
                ),
                out_shardings=NamedSharding(mesh, P(None, "tp")),
            )
            comp_ag = (
                fn_ag.trace(
                    jax.ShapeDtypeStruct((m_global, k_dim), jnp.bfloat16),
                    jax.ShapeDtypeStruct((k_dim, n_global), jnp.int8),
                    jax.ShapeDtypeStruct((n_global,), jnp.float32),
                )
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            assert comp_ag.memory_analysis().generated_code_size_in_bytes > 0


def test_choose_ag_w8a8_block_sizes_and_ref_helpers():
    """Verify VMEM-bounded block-size selection and single-device ref path."""
    bn, bk = choose_ag_w8a8_block_sizes(64, 4608, 3840)
    assert bn % 128 == 0 and 3840 % bn == 0
    assert bk % 128 == 0 and 4608 % bk == 0

    # Large M=4096 (`m_pad=1024`) still selects valid 128-aligned tiles within VMEM budget
    bn_lg, bk_lg = choose_ag_w8a8_block_sizes(1024, 4608, 4608)
    assert bn_lg % 128 == 0 and 4608 % bn_lg == 0
    assert bk_lg % 128 == 0 and 4608 % bk_lg == 0

    rng = np.random.default_rng(77)
    x = jnp.asarray(rng.normal(0.0, 0.5, (8, 256)), dtype=jnp.bfloat16)
    wq = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0.0, 0.05, (256, 384)), dtype=jnp.float32))
    np.testing.assert_array_equal(
        np.asarray(ag_w8a8_matmul_ref(x, wq, axis_name=None)),
        np.asarray(w8a8_dense_linear(x, wq)),
    )
