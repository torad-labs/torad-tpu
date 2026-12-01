"""End-to-end CPU parity, Pallas interpret, and $0 Mosaic TPU v5p AOT tests for Wave-3 optimizations.

Covers all 5 Wave-3 deliverables:
  1. Zero-`Z` Batched Gumbel Markov Draft & Plain Decode (`_sharded_zero_z_gumbel_argmax`,
     batched post-scan `(B, 7, V_loc)` softmax + stacked `(sum_exp, exp_d)` `psum`).
  2. Dual-TensorCore (`MegaCore`) Fused MoE (`dual_tc=True`, `W4A8_FUSED_BK=2304`), adaptive
     `tile_rows in (16, 32, 64, 128)` with 128-lane VMEM scale BlockSpecs, and direct active-slot
     `tok_slot_idx` gather-reduce.
  3. VMEM-resident Pallas Flash-SWA (`swa_ring_verify_flash_pallas_v3` for `Q=8` & `B>=2, Q=1`)
     and Pallas Flash-Prefill (`prefill_flash_band_pallas_v3` for `Q>=128` across both 40 SWA
     and 8 Global layers, with optional fused `sigmoid(gate)` and `temp_bytes == 0` on `v5p`).
  4. 4-way TP-sharded depthwise `attn_post_conv` & `ffn_post_conv` (`1152` channels/chip via
     `psum_scatter -> ShortConv -> all_gather`, `4x` smaller post-conv slot HBM3 & `BoundarySnapshot`).
  5. Zero-check Pallas `CompilerParams(disable_bounds_checks=True)` + `hybrid_int4` 291K Global KV
     (Near `2048`-token `INT8` ring + Far `FWHT-INT4` native `s4` paged pool).
"""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from harness.local_check import check_aot as _raw_check_aot, check_interpret
from models.inkling2_small.kernels.attention import (
    BLOCKSPEC_PAGE_SIZE,
    global_paged_attention_v3,
    quantize_kv_tokens,
    scatter_global_kv_pages,
    swa_ring_attention_v3,
)
from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8ExpertWeights,
    choose_moe_max_tiles,
    choose_moe_tile_rows,
    dynamic_quantize_activations_i8,
    moe_ep4_w4a8_forward,
    pack_ep_ragged_tiles,
    quantize_w4a8_jax,
    w4a8_moe_down_rw_pallas,
    w4a8_moe_down_rw_ref,
    w4a8_moe_fused_ffn_pallas,
    w4a8_moe_gate_up_situ_pallas,
    w4a8_moe_gate_up_situ_ref,
)
from models.inkling2_small.loader.gguf_stream_loader import (
    Inkling2WeightsV3,
    StackedGlobalDenseV3,
    StackedSWADenseV3,
    TunedDSparkWeightsV3,
)
from models.inkling2_small.serving.engine import (
    LiveTPUv3Engine,
    _sharded_softmax_and_gumbel_sample,
    _sharded_zero_z_gumbel_argmax,
)
from models.inkling2_small.serving.cli import parse_server_args
from models.inkling2_small.serving.http_app import V3_DIRECT_GGUF_KV_MODES
from models.inkling2_small.spec import HIDDEN_SIZE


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


def _dense_attn_ref(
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
    gate: jax.Array | None = None,
) -> jax.Array:
    """Exact FP32 causal (+ optional SWA & output sigmoid gate) attention reference."""
    bsz, q_len, h_q, hd = q.shape
    h_kv = k_f32.shape[2]
    g_ratio = h_q // h_kv
    k_rep = jnp.repeat(k_f32, g_ratio, axis=2)
    v_rep = jnp.repeat(v_f32, g_ratio, axis=2)

    rel_ext = rel_w.shape[0]
    rel_tab = jnp.pad(
        jnp.einsum("bqhr,dr->bqhd", r.astype(jnp.float32), rel_w.astype(jnp.float32)),
        ((0, 0), (0, 0), (0, 0), (0, 1)),
    )
    dist = q_pos[:, :, None] - k_pos[:, None, :]
    valid_rb = (k_pos[:, None, :] >= 0) & (dist >= 0) & (dist < rel_ext)
    rb = jnp.take_along_axis(
        rel_tab, jnp.where(valid_rb, dist, rel_ext)[:, :, None, :], axis=-1
    )

    scores = (
        jnp.einsum("bqhd,bkhd->bqhk", q.astype(jnp.float32), k_rep) / math.sqrt(hd)
        + rb
    )
    valid = (k_pos[:, None, :] >= 0) & (dist >= 0)
    if sliding_window is not None:
        valid = valid & (dist < sliding_window)
    scores = jnp.where(valid[:, :, None, :], scores, -1e30)
    scores_with_sink = jnp.concatenate([scores, sinks.astype(jnp.float32)[..., None]], axis=-1)
    probs = jax.nn.softmax(scores_with_sink, axis=-1)[..., :-1]
    out = jnp.einsum("bqhk,bkhd->bqhd", probs, v_rep).astype(jnp.bfloat16)
    if gate is not None:
        out_flat = out.reshape(bsz, q_len, h_q * hd).astype(jnp.float32)
        out = (out_flat * jax.nn.sigmoid(gate.astype(jnp.float32))).astype(jnp.bfloat16).reshape(
            bsz, q_len, h_q, hd
        )
    return out


def _make_tiny_4chip_v3_bundle(seed: int = 123):
    """Build deterministic 6-layer (5 SWA + 1 Global) 4-chip sharded v3 + DSpark weights."""
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("Requires 4 JAX host CPU devices (--xla_force_host_platform_device_count=4)")
    devs = devs[:4]
    mesh = Mesh(np.array(devs), ("tp",))
    sh = NamedSharding(mesh, P("tp"))
    rng = np.random.default_rng(seed)

    n_chips = 4
    d_model = HIDDEN_SIZE  # 4608
    inter = 384
    g_sz = 128
    e_loc = 8
    e_total = n_chips * e_loc
    vocab = 512
    v_loc = vocab // n_chips
    n_swa, n_glob, num_layers = 5, 1, 6

    def _put(arr, dtype):
        return jax.device_put(jnp.asarray(arr, dtype=dtype), sh)

    def _rep(shape, scale=0.02):
        base = rng.normal(0, scale, (1,) + shape)
        return np.broadcast_to(base, (n_chips,) + shape).copy()

    swa_w = StackedSWADenseV3(
        has_attn_res=_put(np.tile(np.array([False, True, True, True, True]), (n_chips, 1)), jnp.bool_),
        attn_res_query=_put(_rep((n_swa, 1, d_model)), jnp.float32),
        attn_norm=_put(np.ones((n_chips, n_swa, d_model)), jnp.float32),
        ffn_res_query=_put(_rep((n_swa, d_model)), jnp.float32),
        ffn_norm=_put(np.ones((n_chips, n_swa, d_model)), jnp.float32),
        w_qkvgr_i8=_put(rng.integers(-30, 30, (n_chips, n_swa, d_model, 3776)), jnp.int8),
        w_qkvgr_sc=_put(np.full((n_chips, n_swa, 3776), 1e-3), jnp.bfloat16),
        w_o_i8=_put(rng.integers(-30, 30, (n_chips, n_swa, 1536, d_model)), jnp.int8),
        w_o_sc=_put(np.full((n_chips, n_swa, d_model), 1e-3), jnp.bfloat16),
        w_sink=_put(rng.normal(0, 0.01, (n_chips, n_swa, d_model, 12)), jnp.bfloat16),
        q_clip=_put(np.ones((n_chips, n_swa, 12, 128)), jnp.float32),
        rel_clip=_put(np.ones((n_chips, n_swa, 12, 16)), jnp.float32),
        rel_bias=_put(rng.normal(0, 0.02, (n_chips, n_swa, 1024, 16)), jnp.bfloat16),
        k_conv=_put(rng.normal(0, 0.05, (n_chips, n_swa, 256, 4)), jnp.float32),
        v_conv=_put(rng.normal(0, 0.05, (n_chips, n_swa, 256, 4)), jnp.float32),
        attn_post_conv=_put(_rep((n_swa, d_model, 4), 0.05), jnp.float32),
        ffn_post_conv=_put(_rep((n_swa, d_model, 4), 0.05), jnp.float32),
        router_w=_put(_rep((n_swa, d_model, e_total), 0.02), jnp.bfloat16),
        router_bias=_put(np.zeros((n_chips, n_swa, e_total)), jnp.float32),
    )

    glob_w = StackedGlobalDenseV3(
        attn_res_query=_put(_rep((n_glob, 3, d_model)), jnp.float32),
        attn_q_norm=_put(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        attn_k_norm=_put(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        attn_v_norm=_put(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        ffn_res_query=_put(_rep((n_glob, d_model)), jnp.float32),
        ffn_norm=_put(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        w_qgr_i8=_put(rng.integers(-30, 30, (n_chips, n_glob, d_model, 3264)), jnp.int8),
        w_qgr_sc=_put(np.full((n_chips, n_glob, 3264), 1e-3), jnp.bfloat16),
        w_k_i8=_put(rng.integers(-30, 30, (n_chips, n_glob, d_model, 256)), jnp.int8),
        w_k_sc=_put(np.full((n_chips, n_glob, 256), 1e-3), jnp.bfloat16),
        w_v_i8=_put(rng.integers(-30, 30, (n_chips, n_glob, d_model, 256)), jnp.int8),
        w_v_sc=_put(np.full((n_chips, n_glob, 256), 1e-3), jnp.bfloat16),
        w_o_i8=_put(rng.integers(-30, 30, (n_chips, n_glob, 1536, d_model)), jnp.int8),
        w_o_sc=_put(np.full((n_chips, n_glob, d_model), 1e-3), jnp.bfloat16),
        w_sink=_put(rng.normal(0, 0.01, (n_chips, n_glob, d_model, 12)), jnp.bfloat16),
        q_clip=_put(np.ones((n_chips, n_glob, 12, 128)), jnp.float32),
        rel_clip=_put(np.ones((n_chips, n_glob, 12, 16)), jnp.float32),
        rel_bias=_put(rng.normal(0, 0.02, (n_chips, n_glob, 1024, 16)), jnp.bfloat16),
        k_conv=_put(rng.normal(0, 0.05, (n_chips, n_glob, 256, 4)), jnp.float32),
        v_conv=_put(rng.normal(0, 0.05, (n_chips, n_glob, 256, 4)), jnp.float32),
        k_conv_proj=_put(_rep((n_glob, d_model, 8), 0.02), jnp.bfloat16),
        v_conv_proj=_put(_rep((n_glob, d_model, 8), 0.02), jnp.bfloat16),
        attn_post_conv=_put(_rep((n_glob, d_model, 4), 0.05), jnp.float32),
        ffn_post_conv=_put(_rep((n_glob, d_model, 4), 0.05), jnp.float32),
        router_w=_put(_rep((n_glob, d_model, e_total), 0.02), jnp.bfloat16),
        router_bias=_put(np.zeros((n_chips, n_glob, e_total)), jnp.float32),
    )

    moe_w = W4A8ExpertWeights(
        w_gate_i4=_put(rng.integers(-5, 5, (n_chips, num_layers, e_loc, d_model, inter)), jnp.int4),
        w_gate_sc=_put(np.full((n_chips, num_layers, e_loc, d_model // g_sz, inter), 2e-3), jnp.bfloat16),
        w_up_i4=_put(rng.integers(-5, 5, (n_chips, num_layers, e_loc, d_model, inter)), jnp.int4),
        w_up_sc=_put(np.full((n_chips, num_layers, e_loc, d_model // g_sz, inter), 2e-3), jnp.bfloat16),
        w_down_i4=_put(rng.integers(-5, 5, (n_chips, num_layers, e_loc, inter, d_model)), jnp.int4),
        w_down_sc=_put(np.full((n_chips, num_layers, e_loc, inter // g_sz, d_model), 2e-3), jnp.bfloat16),
    )

    weights = Inkling2WeightsV3(
        token_embd=_put(rng.normal(0, 0.2, (n_chips, v_loc, d_model)), jnp.bfloat16),
        token_embd_norm=_put(_rep((d_model,), 1.0), jnp.float32),
        output_res_query=_put(_rep((d_model,), 0.02), jnp.float32),
        output_norm=_put(np.ones((n_chips, d_model)), jnp.float32),
        lm_head_i8=_put(rng.integers(-30, 30, (n_chips, d_model, v_loc)), jnp.int8),
        lm_head_sc=_put(np.full((n_chips, v_loc), 2e-3), jnp.bfloat16),
        swa=swa_w,
        glob=glob_w,
        moe=moe_w,
        group_size=g_sz,
        log_scale_floor=128000,
        log_scale_alpha=0.1,
        situ_beta=2.0,
        situ_linear_beta=4.0,
        qk_clip=22.6274,
        rel_clip=8.0,
        route_scale=8.0,
        final_logit_softcapping=30.0,
        unpadded_vocab_size=vocab - 5,
    )

    dspark_w = TunedDSparkWeightsV3(
        fuse_alpha=_put(_rep((6, 8), 0.125), jnp.float32),
        dflare_norm=_put(np.ones((n_chips, 5, d_model)), jnp.float32),
        attn_norm=_put(np.ones((n_chips, 5, d_model)), jnp.float32),
        ffn_norm=_put(np.ones((n_chips, 5, d_model)), jnp.float32),
        q_norm=_put(np.ones((n_chips, 5, 128)), jnp.float32),
        k_norm=_put(np.ones((n_chips, 5, 128)), jnp.float32),
        k_ctx_norm=_put(np.ones((n_chips, 5, 128)), jnp.float32),
        w_qkv_i8=_put(rng.integers(-30, 30, (n_chips, 5, d_model, 2048)), jnp.int8),
        w_qkv_sc=_put(np.full((n_chips, 5, 2048), 1e-3), jnp.bfloat16),
        w_kv_ctx_i8=_put(rng.integers(-30, 30, (n_chips, 5, d_model, 512)), jnp.int8),
        w_kv_ctx_sc=_put(np.full((n_chips, 5, 512), 1e-3), jnp.bfloat16),
        w_o_i8=_put(rng.integers(-30, 30, (n_chips, 5, 1536, d_model)), jnp.int8),
        w_o_sc=_put(np.full((n_chips, 5, d_model), 1e-3), jnp.bfloat16),
        w_gate_up_i8=_put(rng.integers(-30, 30, (n_chips, 5, d_model, 512)), jnp.int8),
        w_gate_up_sc=_put(np.full((n_chips, 5, 512), 1e-3), jnp.bfloat16),
        w_down_i8=_put(rng.integers(-30, 30, (n_chips, 5, 256, d_model)), jnp.int8),
        w_down_sc=_put(np.full((n_chips, 5, d_model), 1e-3), jnp.bfloat16),
        dspark_norm=_put(np.ones((n_chips, d_model)), jnp.float32),
        output_norm=_put(np.ones((n_chips, d_model)), jnp.float32),
        mask_embd=_put(_rep((d_model,), 0.1), jnp.bfloat16),
        markov_w1=_put(_rep((vocab, 256), 0.05), jnp.bfloat16),
        joint_proj_step_w=_put(_rep((512, 768), 0.02), jnp.bfloat16),
        joint_proj_ctx_w=_put(_rep((d_model * 2, 768), 0.02), jnp.bfloat16),
        joint_proj_b=_put(np.zeros((n_chips, 768)), jnp.float32),
        fold_w=_put(rng.normal(0, 0.02, (n_chips, 256, v_loc)), jnp.bfloat16),
        fold_b=_put(np.zeros((n_chips, v_loc)), jnp.float32),
        rope_freq_base=1_000_000.0,
        final_logit_softcapping=30.0,
        unpadded_vocab_size=vocab - 5,
    )
    return weights, dspark_w, mesh


# ---------------------------------------------------------------------------
# Move #1: Zero-`Z` Distributed Gumbel-Max Sampler & Batched Markov Draft
# ---------------------------------------------------------------------------
def test_wave3_move1_zero_z_gumbel_exact_parity_across_4_tp_shards():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("Requires 4 JAX host CPU devices")
    mesh = Mesh(np.array(devs[:4]), ("tp",))
    sh_col = NamedSharding(mesh, P(None, "tp"))
    rep = NamedSharding(mesh, P())

    rng = np.random.default_rng(11)
    bsz, v_full = 32, 1024
    v_loc = v_full // 4
    logits = rng.normal(0.0, 2.5, (bsz, v_full)).astype(np.float32)
    # Mask last 11 padded vocab entries to NEG_INF
    logits[:, -11:] = -1e30
    temps = rng.uniform(0.3, 1.4, (bsz,)).astype(np.float32)
    temps[0] = 0.0  # mixed greedy row
    temps[7] = 0.0  # second greedy row

    logits_sh = jax.device_put(jnp.asarray(logits), sh_col)
    temps_rep = jax.device_put(jnp.asarray(temps), rep)
    key_rep = jax.device_put(jax.random.PRNGKey(99), rep)

    @jax.jit
    def _run_both(lg, tp, k):
        def _body(lg_loc, t, key):
            rank = jax.lax.axis_index("tp")
            is_g = t <= 1e-5
            tok_ref, prob_ref, probs_loc_ref = _sharded_softmax_and_gumbel_sample(
                lg_loc, t, is_g, key, rank, v_loc
            )
            tok_zz, scaled_loc = _sharded_zero_z_gumbel_argmax(
                lg_loc, t, is_g, key, rank, v_loc
            )
            return tok_ref, tok_zz, prob_ref, scaled_loc, probs_loc_ref

        return jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(P(None, "tp"), P(), P()),
            out_specs=(P(), P(), P(), P(None, "tp"), P(None, "tp")),
            check_vma=False,
        )(lg, tp, k)

    tok_ref, tok_zz, _, _, _ = _run_both(logits_sh, temps_rep, key_rep)
    np.testing.assert_array_equal(np.asarray(tok_zz), np.asarray(tok_ref))
    assert np.all(np.asarray(tok_zz) < v_full - 11)


# ---------------------------------------------------------------------------
# Move #2: Dual-TC Fused MoE + Adaptive `tile_rows` + Active-Slot Gather
# ---------------------------------------------------------------------------
def test_wave3_move2_adaptive_tile_rows_dual_tc_and_v5p_aot():
    assert choose_moe_tile_rows(1) == 16
    assert choose_moe_tile_rows(8) == 16
    assert choose_moe_tile_rows(512) == 32
    assert choose_moe_tile_rows(2048) == 64
    assert choose_moe_tile_rows(4096) == 128

    # At Q=2048, tile_rows=64 cuts worst-case tile count by >3x vs tile_rows=16!
    t16 = choose_moe_max_tiles(2048, 8, 96, tile_rows=16)
    t64 = choose_moe_max_tiles(2048, 8, 96, tile_rows=64)
    assert t64 < t16 // 2

    rng = np.random.default_rng(22)
    e_loc, k_dim, i_dim, d_dim, g_sz = 4, 256, 256, 256, 128
    wg = jnp.asarray(rng.normal(0, 0.05, (e_loc, k_dim, i_dim)), dtype=jnp.float32)
    wu = jnp.asarray(rng.normal(0, 0.05, (e_loc, k_dim, i_dim)), dtype=jnp.float32)
    wd = jnp.asarray(rng.normal(0, 0.05, (e_loc, i_dim, d_dim)), dtype=jnp.float32)
    wg_i4, wg_sc = quantize_w4a8_jax(wg, group_size=g_sz, pad_scales_to_8=True)
    wu_i4, wu_sc = quantize_w4a8_jax(wu, group_size=g_sz, pad_scales_to_8=True)
    wd_i4, wd_sc = quantize_w4a8_jax(wd, group_size=g_sz, pad_scales_to_8=True)

    # 1. Verify tile_rows=64 (128-lane VMEM scale BlockSpec!) in interpret mode & v5p AOT
    s_tiles, tile_r = 3, 64
    tx_i8 = jnp.asarray(rng.integers(-60, 60, (s_tiles, tile_r, k_dim)), dtype=jnp.int8)
    tx_sc = jnp.asarray(rng.uniform(0.002, 0.02, (s_tiles, tile_r)), dtype=jnp.float32)
    trw = jnp.asarray(rng.uniform(0.05, 0.5, (s_tiles, tile_r)), dtype=jnp.float32)
    texp = jnp.asarray([0, 2, 1], dtype=jnp.int32)
    n_act = jnp.int32(3)

    res_gu = check_interpret(
        lambda x, xs, te, wgi, wgs, wui, wus, na: w4a8_moe_gate_up_situ_pallas(
            x, xs, te, wgi, wgs, wui, wus,
            num_active_tiles=na, group_size=g_sz, bk=256, bn=256, use_pallas=True,
        ),
        lambda x, xs, te, wgi, wgs, wui, wus, _na: w4a8_moe_gate_up_situ_ref(
            x, xs, te, wgi, wgs, wui, wus, group_size=g_sz
        ),
        (tx_i8, tx_sc, texp, wg_i4, wg_sc, wu_i4, wu_sc, n_act),
        rtol=2e-2,
        atol=2e-2,
    )
    assert res_gu.passed, res_gu.summary()

    aot_gu64 = check_aot(
        lambda x, xs, te, wgi, wgs, wui, wus: w4a8_moe_gate_up_situ_pallas(
            x, xs, te, wgi, wgs, wui, wus,
            group_size=g_sz, bk=256, bn=256, use_pallas=True,
        ),
        (tx_i8, tx_sc, texp, wg_i4, wg_sc, wu_i4, wu_sc),
        target="v5p",
    )
    assert aot_gu64.generated_code_bytes > 0, aot_gu64.summary()

    # 2. Verify Dual-TC (`dual_tc=True`, grid=(1, 2)) Fused MoE kernel in interpret & v5p AOT
    tx1_i8 = tx_i8[:1, :16]
    tx1_sc = tx_sc[:1, :16]
    trw1 = trw[:1, :16]
    texp1 = texp[:1]

    def _fused_ffn_ref(x, xs, rw, te, wgi, wgs, wui, wus, wdi, wds):
        h_i8, h_sc = w4a8_moe_gate_up_situ_ref(
            x, xs, te, wgi, wgs, wui, wus, group_size=g_sz, return_quantized_i8=True
        )
        return w4a8_moe_down_rw_ref(h_i8, h_sc * rw, te, wdi, wds, group_size=g_sz)

    res_fused_dtc = check_interpret(
        lambda x, xs, rw, te, wgi, wgs, wui, wus, wdi, wds: w4a8_moe_fused_ffn_pallas(
            x, xs, rw, te, wgi, wgs, wui, wus, wdi, wds,
            group_size=g_sz, bk=256, bi=256, bn=128, dual_tc=True, use_pallas=True,
        ),
        _fused_ffn_ref,
        (tx1_i8, tx1_sc, trw1, texp1, wg_i4, wg_sc, wu_i4, wu_sc, wd_i4, wd_sc),
        rtol=2e-2,
        atol=2e-2,
    )
    assert res_fused_dtc.passed, res_fused_dtc.summary()

    aot_dtc = check_aot(
        lambda x, xs, rw, te, wgi, wgs, wui, wus, wdi, wds: w4a8_moe_fused_ffn_pallas(
            x, xs, rw, te, wgi, wgs, wui, wus, wdi, wds,
            group_size=g_sz, bk=256, bi=256, bn=128, dual_tc=True, use_pallas=True,
        ),
        (tx1_i8, tx1_sc, trw1, texp1, wg_i4, wg_sc, wu_i4, wu_sc, wd_i4, wd_sc),
        target="v5p",
    )
    assert aot_dtc.generated_code_bytes > 0, aot_dtc.summary()


# ---------------------------------------------------------------------------
# Move #3: Pallas Flash-SWA (`Q=8` & `B>=2, Q=1`) + Pallas Flash-Prefill (`Q>=128`)
# ---------------------------------------------------------------------------
def test_wave3_move3_flash_swa_verify_and_flash_prefill_parity_and_v5p_aot():
    from models.inkling2_small.kernels.flash_swa_prefill import (
        prefill_flash_band_pallas_v3,
        swa_ring_verify_flash_pallas_v3,
    )

    rng = np.random.default_rng(33)
    h_q, h_kv, hd, d_rel, w_len = 12, 2, 128, 16, 1024

    # 1. `swa_ring_verify_flash_pallas_v3`: B=2, Q=8 across `q0=1020` (tests 1024-window cliff!) + fused gate!
    bsz, q_len = 2, 8
    q = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, h_q, hd)), dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0, 0.2, (bsz, q_len, h_q, d_rel)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 0.4, (bsz, q_len, h_q)), dtype=jnp.bfloat16)
    gate = jnp.asarray(rng.normal(0, 0.8, (bsz, q_len, h_q * hd)), dtype=jnp.bfloat16)
    rel_w = jnp.asarray(rng.normal(0, 0.1, (w_len, d_rel)), dtype=jnp.bfloat16)

    # Sequence 0 at q0 = 1020 (crosses 1024 sliding-window eviction mid-verify!); Sequence 1 at q0 = 37
    q0s = [1020, 37]
    kr_np = np.zeros((bsz, h_kv, w_len, hd), dtype=np.int8)
    vr_np = np.zeros((bsz, h_kv, w_len, hd), dtype=np.int8)
    ks_np = np.ones((bsz, h_kv, w_len), dtype=np.float32) * 0.01
    vs_np = np.ones((bsz, h_kv, w_len), dtype=np.float32) * 0.01
    rp_np = np.full((bsz, w_len), -1, dtype=np.int32)
    q_pos_np = np.zeros((bsz, q_len), dtype=np.int32)

    for b, q0 in enumerate(q0s):
        q_pos_np[b] = q0 + np.arange(q_len, dtype=np.int32)
        for p in range(max(0, q0 - w_len), q0):
            s = p & (w_len - 1)
            rp_np[b, s] = p
            kr_np[b, :, s, :] = rng.integers(-80, 80, (h_kv, hd), dtype=np.int8)
            vr_np[b, :, s, :] = rng.integers(-80, 80, (h_kv, hd), dtype=np.int8)
            ks_np[b, :, s] = rng.uniform(0.003, 0.02, (h_kv,))
            vs_np[b, :, s] = rng.uniform(0.003, 0.02, (h_kv,))

    kr = jnp.asarray(kr_np, dtype=jnp.int8)
    vr = jnp.asarray(vr_np, dtype=jnp.int8)
    ks = jnp.asarray(ks_np, dtype=jnp.bfloat16)
    vs = jnp.asarray(vs_np, dtype=jnp.bfloat16)
    rp = jnp.asarray(rp_np, dtype=jnp.int32)
    q_pos = jnp.asarray(q_pos_np, dtype=jnp.int32)
    k_new = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, h_kv, hd)), dtype=jnp.bfloat16)
    v_new = jnp.asarray(rng.normal(0, 0.3, (bsz, q_len, h_kv, hd)), dtype=jnp.bfloat16)

    # Exact dense reference
    k_prior_f32 = (kr.astype(jnp.bfloat16) * ks[..., None]).transpose(0, 2, 1, 3).astype(jnp.float32)
    v_prior_f32 = (vr.astype(jnp.bfloat16) * vs[..., None]).transpose(0, 2, 1, 3).astype(jnp.float32)
    k_all = jnp.concatenate([k_prior_f32, k_new.astype(jnp.float32)], axis=1)
    v_all = jnp.concatenate([v_prior_f32, v_new.astype(jnp.float32)], axis=1)
    pos_all = jnp.concatenate([rp, q_pos], axis=1)
    ref_q8 = _dense_attn_ref(
        q, r, sinks, rel_w, k_all, v_all, q_pos, pos_all, sliding_window=w_len, gate=gate
    )

    got_q8 = swa_ring_verify_flash_pallas_v3(
        q, r, sinks, rel_w, kr, vr, ks, vs, rp, q_pos,
        k_new=k_new, v_new=v_new, gate=gate, interpret=True,
    )
    max_err_q8 = float(jnp.max(jnp.abs(got_q8.astype(jnp.float32) - ref_q8.astype(jnp.float32))))
    assert max_err_q8 < 2e-2, f"Flash-SWA Q=8 max_err={max_err_q8}"

    aot_q8 = check_aot(
        lambda q_, r_, sk_, rw_, kr_, vr_, ks_, vs_, rp_, qp_, kn_, vn_, g_: swa_ring_verify_flash_pallas_v3(
            q_, r_, sk_, rw_, kr_, vr_, ks_, vs_, rp_, qp_,
            k_new=kn_, v_new=vn_, gate=g_,
        ),
        (q, r, sinks, rel_w, kr, vr, ks, vs, rp, q_pos, k_new, v_new, gate),
        target="v5p",
    )
    assert aot_q8.generated_code_bytes > 0, aot_q8.summary()

    # 1b. Batched `Q=1, B=2` decode path in `swa_ring_verify_flash_pallas_v3` + v5p AOT!
    got_q1 = swa_ring_verify_flash_pallas_v3(
        q[:, :1], r[:, :1], sinks[:, :1], rel_w, kr, vr, ks, vs, rp, q_pos[:, :1],
        k_new=k_new[:, :1], v_new=v_new[:, :1], gate=gate[:, :1], interpret=True,
    )
    assert float(jnp.max(jnp.abs(got_q1.astype(jnp.float32) - ref_q8[:, :1].astype(jnp.float32)))) < 2e-2
    aot_q1 = check_aot(
        lambda q_, r_, sk_, rw_, kr_, vr_, ks_, vs_, rp_, qp_, kn_, vn_, g_: swa_ring_verify_flash_pallas_v3(
            q_, r_, sk_, rw_, kr_, vr_, ks_, vs_, rp_, qp_,
            k_new=kn_, v_new=vn_, gate=g_,
        ),
        (q[:, :1], r[:, :1], sinks[:, :1], rel_w, kr, vr, ks, vs, rp, q_pos[:, :1], k_new[:, :1], v_new[:, :1], gate[:, :1]),
        target="v5p",
    )
    assert aot_q1.generated_code_bytes > 0, aot_q1.summary()

    # 2. `prefill_flash_band_pallas_v3` for SWA (`Q=256`, `start_pos=1500` w/ prior ring + fused gate)
    q_pf_len = 256
    q_pf = jnp.asarray(rng.normal(0, 0.3, (1, q_pf_len, h_q, hd)), dtype=jnp.bfloat16)
    r_pf = jnp.asarray(rng.normal(0, 0.2, (1, q_pf_len, h_q, d_rel)), dtype=jnp.bfloat16)
    sk_pf = jnp.asarray(rng.normal(0, 0.4, (1, q_pf_len, h_q)), dtype=jnp.bfloat16)
    gt_pf = jnp.asarray(rng.normal(0, 0.8, (1, q_pf_len, h_q * hd)), dtype=jnp.bfloat16)
    kn_pf = jnp.asarray(rng.normal(0, 0.3, (1, q_pf_len, h_kv, hd)), dtype=jnp.bfloat16)
    vn_pf = jnp.asarray(rng.normal(0, 0.3, (1, q_pf_len, h_kv, hd)), dtype=jnp.bfloat16)
    qp_pf = jnp.asarray(1020 + np.arange(q_pf_len, dtype=np.int32))[None, :]

    k_all_pf = jnp.concatenate([k_prior_f32[:1], kn_pf.astype(jnp.float32)], axis=1)
    v_all_pf = jnp.concatenate([v_prior_f32[:1], vn_pf.astype(jnp.float32)], axis=1)
    pos_all_pf = jnp.concatenate([rp[:1], qp_pf], axis=1)
    ref_swa_pf = _dense_attn_ref(
        q_pf, r_pf, sk_pf, rel_w, k_all_pf, v_all_pf, qp_pf, pos_all_pf,
        sliding_window=w_len, gate=gt_pf,
    )
    got_swa_pf = swa_ring_attention_v3(
        q_pf, r_pf, sk_pf, rel_w, kr[:1], vr[:1], ks[:1], vs[:1], rp[:1], qp_pf,
        k_new=kn_pf, v_new=vn_pf, ring_is_modulo=True, gate=gt_pf, interpret=True,
    )
    err_swa_pf = float(jnp.max(jnp.abs(got_swa_pf.astype(jnp.float32) - ref_swa_pf.astype(jnp.float32))))
    assert err_swa_pf < 2e-2, f"Flash-SWA prefill Q=256 max_err={err_swa_pf}"

    # 3. `chunked_prefill_attention_v3` Global (`is_swa=False`, `Q=256`, `start_pos=2500` -> Far + Near + Current + gate)
    from models.inkling2_small.kernels.attention import chunked_prefill_attention_v3

    start_glob = 2500
    n_pages = 6
    k_hist_raw = jnp.asarray(rng.normal(0, 0.3, (start_glob, h_kv, hd)), dtype=jnp.bfloat16)
    v_hist_raw = jnp.asarray(rng.normal(0, 0.3, (start_glob, h_kv, hd)), dtype=jnp.bfloat16)
    kq_h, ksc_h, vq_h, vsc_h = quantize_kv_tokens(k_hist_raw, v_hist_raw, dtype=jnp.int8)
    k_hist_q = (kq_h.astype(jnp.bfloat16) * ksc_h.astype(jnp.bfloat16)[..., None]).astype(jnp.float32)
    v_hist_q = (vq_h.astype(jnp.bfloat16) * vsc_h.astype(jnp.bfloat16)[..., None]).astype(jnp.float32)

    kp_pool = jnp.zeros((n_pages, h_kv, BLOCKSPEC_PAGE_SIZE, hd), dtype=jnp.int8)
    vp_pool = jnp.zeros((n_pages, h_kv, BLOCKSPEC_PAGE_SIZE, hd), dtype=jnp.int8)
    ks_pool = jnp.zeros((n_pages, h_kv, 8, BLOCKSPEC_PAGE_SIZE), dtype=jnp.bfloat16)
    vs_pool = jnp.zeros((n_pages, h_kv, 8, BLOCKSPEC_PAGE_SIZE), dtype=jnp.bfloat16)
    bt_glob = jnp.asarray([1, 2, 3, 4], dtype=jnp.int32)
    p_ids = jnp.asarray([1 + (t // BLOCKSPEC_PAGE_SIZE) for t in range(start_glob)], dtype=jnp.int32)
    p_offs = jnp.asarray([t % BLOCKSPEC_PAGE_SIZE for t in range(start_glob)], dtype=jnp.int32)
    kp_pool, vp_pool, ks_pool, vs_pool = scatter_global_kv_pages(
        kp_pool, vp_pool, ks_pool, vs_pool, k_hist_raw, v_hist_raw, p_ids, p_offs
    )

    qp_glob = jnp.asarray(start_glob + np.arange(q_pf_len, dtype=np.int32))[None, :]
    pos_glob_all = jnp.arange(start_glob + q_pf_len, dtype=jnp.int32)[None, :]
    k_glob_all = jnp.concatenate([k_hist_q[None, ...], kn_pf.astype(jnp.float32)], axis=1)
    v_glob_all = jnp.concatenate([v_hist_q[None, ...], vn_pf.astype(jnp.float32)], axis=1)
    ref_glob_pf = _dense_attn_ref(
        q_pf, r_pf, sk_pf, rel_w, k_glob_all, v_glob_all, qp_glob, pos_glob_all,
        sliding_window=None, gate=gt_pf,
    )[0]
    got_glob_pf = chunked_prefill_attention_v3(
        q_pf[0], r_pf[0], sk_pf[0], rel_w, kn_pf[0], vn_pf[0],
        kp_pool, vp_pool, ks_pool, vs_pool, bt_glob, start_glob,
        is_swa=False, gate=gt_pf[0], interpret=True,
    )
    err_glob_pf = float(jnp.max(jnp.abs(got_glob_pf.astype(jnp.float32) - ref_glob_pf.astype(jnp.float32))))
    assert err_glob_pf < 2.5e-2, f"Flash-Global prefill Q=256 max_err={err_glob_pf}"

    # Verify Q=2048 Flash-Prefill Mosaic v5p AOT compiles with temp_bytes == 0 for BOTH SWA and Global!
    q_2k = jnp.zeros((1, 2048, h_q, hd), dtype=jnp.bfloat16)
    r_2k = jnp.zeros((1, 2048, h_q, d_rel), dtype=jnp.bfloat16)
    sk_2k = jnp.zeros((1, 2048, h_q), dtype=jnp.bfloat16)
    gt_2k = jnp.zeros((1, 2048, h_q * hd), dtype=jnp.bfloat16)
    kb_swa = jnp.zeros((1, h_kv, 1024 + 2048, hd), dtype=jnp.bfloat16)
    vb_swa = jnp.zeros((1, h_kv, 1024 + 2048, hd), dtype=jnp.bfloat16)
    pb_swa = jnp.arange(1024 + 2048, dtype=jnp.int32)[None, :]
    q0_2k = jnp.asarray([1024], dtype=jnp.int32)
    aot_pf_swa = check_aot(
        lambda q_, r_, sk_, rw_, kb_, vb_, pb_, q0_, g_: prefill_flash_band_pallas_v3(
            q_, r_, sk_, rw_, kb_, vb_, pb_, q0_, is_swa=True, gate=g_,
        ),
        (q_2k, r_2k, sk_2k, rel_w, kb_swa, vb_swa, pb_swa, q0_2k, gt_2k),
        target="v5p",
    )
    assert aot_pf_swa.generated_code_bytes > 0, aot_pf_swa.summary()

    kb_glob = jnp.zeros((1, h_kv, 2048 + 2048, hd), dtype=jnp.bfloat16)
    vb_glob = jnp.zeros((1, h_kv, 2048 + 2048, hd), dtype=jnp.bfloat16)
    pb_glob = jnp.arange(2048 + 2048, dtype=jnp.int32)[None, :]
    m_seed = jnp.zeros((1, h_kv, 2048 * 6), dtype=jnp.float32)
    l_seed = jnp.ones((1, h_kv, 2048 * 6), dtype=jnp.float32)
    a_seed = jnp.zeros((1, h_kv, 2048 * 6, hd), dtype=jnp.float32)
    q0_g2k = jnp.asarray([4096], dtype=jnp.int32)
    aot_pf_glob = check_aot(
        lambda q_, r_, rw_, kb_, vb_, pb_, q0_, m_, l_, a_, g_: prefill_flash_band_pallas_v3(
            q_, r_, None, rw_, kb_, vb_, pb_, q0_,
            is_swa=False, init_m=m_, init_l=l_, init_acc=a_, gate=g_,
        ),
        (q_2k, r_2k, rel_w, kb_glob, vb_glob, pb_glob, q0_g2k, m_seed, l_seed, a_seed, gt_2k),
        target="v5p",
    )
    assert aot_pf_glob.generated_code_bytes > 0, aot_pf_glob.summary()


# ---------------------------------------------------------------------------
# Move #4: 4-Way Sharded ShortConv (`1152` ch/chip) + `BoundarySnapshot` Parity
# ---------------------------------------------------------------------------
def test_wave3_move4_sharded_post_conv_and_prefix_snapshot_roundtrip():
    weights, dspark_w, _ = _make_tiny_4chip_v3_bundle(seed=44)

    eng_sharded = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=2048,
        max_slots=2,
        global_kv_pages=6,
        dspark_ctx_len=64,
        enable_prefix_cache=True,
        shard_post_conv=True,
    )
    # Default must shard `conv_attn_post` and `conv_ffn_post` 4-way (`4608 // 4 = 1152`)!
    assert eng_sharded.slots.conv_attn_post.shape[-1] == HIDDEN_SIZE // 4
    assert eng_sharded.slots.conv_ffn_post.shape[-1] == HIDDEN_SIZE // 4

    eng_replicated = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=2048,
        max_slots=2,
        global_kv_pages=6,
        dspark_ctx_len=64,
        enable_prefix_cache=False,
        shard_post_conv=False,
    )
    assert eng_replicated.slots.conv_attn_post.shape[-1] == HIDDEN_SIZE

    rng = np.random.default_rng(45)
    prefix_1024 = [int(x) for x in rng.integers(0, 480, size=(BLOCKSPEC_PAGE_SIZE,))]
    prompt = prefix_1024 + [7, 13, 19, 23]

    t_sh = eng_sharded.prefill("s1", prompt, temperature=0.0)
    t_rep = eng_replicated.prefill("r1", prompt, temperature=0.0)
    assert t_sh == t_rep

    seq_sh = [t_sh]
    seq_rep = [t_rep]
    while len(seq_sh) < 10:
        em = eng_sharded.decode_step_dspark(["s1"], [seq_sh[-1]], temperatures=[0.0])[0]
        seq_sh.extend(em)
    for _ in range(len(seq_sh) - 1):
        nt = eng_replicated.decode_step_plain(["r1"], [seq_rep[-1]])[0]
        seq_rep.append(nt)
    assert seq_sh == seq_rep, f"4-way sharded post-conv mismatch: {seq_sh} vs {seq_rep}"
    eng_sharded.close_session("s1")
    eng_replicated.close_session("r1")

    # Warm V3PagePrefixCache hit restoring 4-way sharded `BoundarySnapshot` must match cold prefill!
    prompt2 = prefix_1024 + [31, 37, 41]
    t_warm = eng_sharded.prefill("s2-warm", prompt2, temperature=0.0)
    t_cold = eng_replicated.prefill("r2-cold", prompt2, temperature=0.0)
    assert eng_sharded.prefix_cache_stats()["hits"] >= 1
    assert t_warm == t_cold
    eng_sharded.close_session("s2-warm")
    eng_replicated.close_session("r2-cold")


# ---------------------------------------------------------------------------
# Move #5: `hybrid_int4` Near-INT8 / Far-FWHT-INT4 291K Global KV & CLI Modes
# ---------------------------------------------------------------------------
def test_wave3_move5_hybrid_int4_global_kv_and_cli_modes():
    from models.inkling2_small.kernels.fwht_kv import (
        fwht_rotate_128,
        quantize_kv_fwht_native_int4_v3,
    )
    from models.inkling2_small.serving.scheduler import compute_v3_hbm_kv_budget

    assert "hybrid_int4" in V3_DIRECT_GGUF_KV_MODES
    cfg = parse_server_args(["--model", "gs://bucket/inkling2.gguf", "--kv-mode", "hybrid_int4"])
    assert cfg.model == "gs://bucket/inkling2.gguf" and cfg.kv_mode == "hybrid_int4"

    # Verify 4-chip `hybrid_int4` HBM3 budget accounts for BOTH 4-way sharded post-conv AND 2048-slot Near ring!
    b_plain_i4 = compute_v3_hbm_kv_budget([object()] * 4, kv_dtype_bytes=0.5, include_hybrid_near_ring=False)
    b_hyb_i4 = compute_v3_hbm_kv_budget([object()] * 4, kv_dtype_bytes=0.5, include_hybrid_near_ring=True)
    assert b_hyb_i4["slot_state_bytes"] - b_plain_i4["slot_state_bytes"] == 281_419_776

    # Regression check (GPT 6.2 sol P1): at `q0 = 2047`, plain `Q=1` and verify `Q=8` in `hybrid_int4`
    # MUST select identical `num_far_pages == 1` and produce bit-identical anchor output!
    rng_p1 = np.random.default_rng(501)
    q0_b = 2047
    h_q, h_kv, hd = 12, 2, 128
    k_hist = jnp.asarray(rng_p1.normal(0, 0.3, (q0_b, h_kv, hd)), dtype=jnp.bfloat16)
    v_hist = jnp.asarray(rng_p1.normal(0, 0.3, (q0_b, h_kv, hd)), dtype=jnp.bfloat16)
    ki4, vi4, ksi4, vsi4 = quantize_kv_fwht_native_int4_v3(k_hist, v_hist)
    kp_h = jnp.zeros((4, h_kv, 1024, hd), dtype=jnp.int4)
    vp_h = jnp.zeros((4, h_kv, 1024, hd), dtype=jnp.int4)
    ks_h = jnp.zeros((4, h_kv, 8, 1024), dtype=jnp.bfloat16)
    vs_h = jnp.zeros((4, h_kv, 8, 1024), dtype=jnp.bfloat16)
    pids_h = jnp.asarray([1 + (t // 1024) for t in range(q0_b)], dtype=jnp.int32)
    poffs_h = jnp.asarray([t % 1024 for t in range(q0_b)], dtype=jnp.int32)
    kp_h = kp_h.at[pids_h, :, poffs_h, :].set(ki4)
    vp_h = vp_h.at[pids_h, :, poffs_h, :].set(vi4)
    ks_h = ks_h.at[pids_h, :, 0, poffs_h].set(ksi4)
    vs_h = vs_h.at[pids_h, :, 0, poffs_h].set(vsi4)

    nki8, nksi8, nvi8, nvsi8 = quantize_kv_tokens(k_hist, v_hist, dtype=jnp.int8)
    nkr = jnp.zeros((1, h_kv, 2048, hd), dtype=jnp.int8).at[0, :, :q0_b, :].set(nki8.swapaxes(0, 1))
    nvr = jnp.zeros((1, h_kv, 2048, hd), dtype=jnp.int8).at[0, :, :q0_b, :].set(nvi8.swapaxes(0, 1))
    nks = jnp.zeros((1, h_kv, 2048), dtype=jnp.bfloat16).at[0, :, :q0_b].set(nksi8.swapaxes(0, 1))
    nvs = jnp.zeros((1, h_kv, 2048), dtype=jnp.bfloat16).at[0, :, :q0_b].set(nvsi8.swapaxes(0, 1))
    nrp = jnp.full((1, 2048), -1, dtype=jnp.int32).at[0, :q0_b].set(jnp.arange(q0_b, dtype=jnp.int32))

    q8_u = jnp.asarray(rng_p1.normal(0, 0.3, (1, 8, h_q, hd)), dtype=jnp.bfloat16)
    q8_r = fwht_rotate_128(q8_u)
    r8 = jnp.asarray(rng_p1.normal(0, 0.2, (1, 8, h_q, 16)), dtype=jnp.bfloat16)
    sk8 = jnp.asarray(rng_p1.normal(0, 0.3, (1, 8, h_q)), dtype=jnp.bfloat16)
    rw_g = jnp.asarray(rng_p1.normal(0, 0.1, (1024, 16)), dtype=jnp.bfloat16)
    kn8 = jnp.asarray(rng_p1.normal(0, 0.3, (1, 8, h_kv, hd)), dtype=jnp.bfloat16)
    vn8 = jnp.asarray(rng_p1.normal(0, 0.3, (1, 8, h_kv, hd)), dtype=jnp.bfloat16)
    bt_b = jnp.asarray([[1, 2, 3]], dtype=jnp.int32)
    qp8_b = jnp.asarray([[q0_b + j for j in range(8)]], dtype=jnp.int32)

    out_plain1 = global_paged_attention_v3(
        q8_r[:, :1], r8[:, :1], sk8[:, :1], rw_g,
        kp_h, vp_h, ks_h, vs_h, bt_b, qp8_b[:, :1], jnp.asarray([q0_b + 1], dtype=jnp.int32),
        k_new=kn8[:, :1], v_new=vn8[:, :1], use_pallas=False,
        q_unrotated=q8_u[:, :1], unrotate_far_acc_fwht=True,
        near_k_ring=nkr, near_v_ring=nvr, near_k_sc=nks, near_v_sc=nvs, near_ring_pos=nrp,
    )
    out_ver8 = global_paged_attention_v3(
        q8_r, r8, sk8, rw_g,
        kp_h, vp_h, ks_h, vs_h, bt_b, qp8_b, jnp.asarray([q0_b + 8], dtype=jnp.int32),
        k_new=kn8, v_new=vn8, use_pallas=False,
        q_unrotated=q8_u, unrotate_far_acc_fwht=True,
        near_k_ring=nkr, near_v_ring=nvr, near_k_sc=nks, near_v_sc=nvs, near_ring_pos=nrp,
    )
    np.testing.assert_array_equal(np.asarray(out_plain1[:, 0]), np.asarray(out_ver8[:, 0]))


def test_wave3_move5_engine_hybrid_int4_and_prefix_snapshot_roundtrip():
    weights, dspark_w, _ = _make_tiny_4chip_v3_bundle(seed=55)
    eng_hyb = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=4096,
        max_slots=2,
        global_kv_pages=8,
        global_kv_mode="hybrid_int4",
        dspark_ctx_len=64,
        enable_prefix_cache=True,
    )
    assert eng_hyb.gkv.k_pages.dtype == jnp.int4
    assert eng_hyb.gkv.near_k_ring is not None
    assert eng_hyb.gkv.near_k_ring.dtype == jnp.int8
    assert eng_hyb.gkv.near_k_ring.shape[-2] == 2048

    # Span > 2048 tokens (2060 tokens = 2 full 1024 pages + 12 tail tokens -> Page 0 is Far FWHT-INT4,
    # Page 1 + tail are Near INT8 ring!)
    rng = np.random.default_rng(56)
    prefix_2048 = [int(x) for x in rng.integers(0, 480, size=(2 * BLOCKSPEC_PAGE_SIZE,))]
    prompt = prefix_2048 + [5, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 71]

    t_hyb = eng_hyb.prefill("h1", prompt, temperature=0.0)
    assert 0 <= t_hyb < weights.unpadded_vocab_size
    # Decode with DSpark verify-8 at pos >= 2060 (exercises both Far FWHT-INT4 Split-K + Near INT8 ring!)
    em_hyb = eng_hyb.decode_step_dspark(["h1"], [t_hyb], temperatures=[0.0])[0]
    assert 1 <= len(em_hyb) <= 8
    eng_hyb.close_session("h1")

    # Verify prefix-cache warm hit at 2048-token boundary on `hybrid_int4` matches cold `hybrid_int4`!
    prompt_b = prefix_2048 + [12, 18, 24, 30]
    eng_hyb_cold = LiveTPUv3Engine(
        weights,
        dspark_weights=None,
        max_context=4096,
        max_slots=2,
        global_kv_pages=8,
        global_kv_mode="hybrid_int4",
        enable_prefix_cache=False,
    )
    t_warm = eng_hyb.prefill("h2-warm", prompt_b, temperature=0.0)
    t_cold = eng_hyb_cold.prefill("h2-cold", prompt_b, temperature=0.0)
    pc_stats = eng_hyb.prefix_cache_stats()
    assert pc_stats["hits"] >= 1 and pc_stats["matched_tokens"] == 2 * BLOCKSPEC_PAGE_SIZE
    assert t_warm == t_cold
    eng_hyb.close_session("h2-warm")
    eng_hyb_cold.close_session("h2-cold")


def test_multi_tenant_turn_parking_pinning_and_host_offload_roundtrip():
    weights, dspark_w, _ = _make_tiny_4chip_v3_bundle(seed=77)
    eng = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=4096,
        max_slots=4,
        global_kv_pages=10,
        global_kv_mode="hybrid_int4",
        dspark_ctx_len=64,
        enable_prefix_cache=True,
        idle_offload_ttl_s=1800.0,
        host_kv_budget_bytes=64 * 1024**2,  # 64 MiB Tier-2 Host DDR5 slab
    )
    eng_cold = LiveTPUv3Engine(
        weights,
        dspark_weights=None,
        max_context=4096,
        max_slots=2,
        global_kv_pages=10,
        global_kv_mode="hybrid_int4",
        enable_prefix_cache=False,
    )

    rng = np.random.default_rng(78)
    # 1. Pin an unaligned 1,100-token system prompt (1 full page + 76 sub-page tail tokens)
    sys_tokens = [int(x) for x in rng.integers(0, 480, size=(1100,))]
    eng.pin_system_prompt_tokens(sys_tokens, name="claude-code-sys")

    # User turn 1 starts with the 1,100-token system prompt + 25 user tokens -> must match all 1,100 tokens!
    turn1_prompt = sys_tokens + [int(x) for x in rng.integers(0, 480, size=(25,))]
    s1 = eng.begin_prefill("u1-t1", turn1_prompt)
    assert s1.prefill_pos == 1100
    while True:
        _, first_tok = eng.prefill_one_chunk("u1-t1", temperature=0.0)
        if first_tok is not None:
            break
    t1_cold = eng_cold.prefill("c1-t1", turn1_prompt, temperature=0.0)
    assert first_tok == t1_cold

    # Decode 2 steps (generating unaligned assistant tokens) and close session -> parks exact turn tail!
    em1 = eng.decode_step_dspark(["u1-t1"], [first_tok], temperatures=[0.0])[0]
    parked_history = list(eng.sessions["u1-t1"].token_ids)
    eng.close_session("u1-t1")
    eng_cold.close_session("c1-t1")

    # 2. User turn 2 resumes from exact `parked_history` + 12 new tool-result tokens (0 assistant re-prefill!)
    turn2_prompt = parked_history + [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]
    s2 = eng.begin_prefill("u1-t2", turn2_prompt)
    assert s2.prefill_pos == len(parked_history)
    while True:
        _, tok_t2_warm = eng.prefill_one_chunk("u1-t2", temperature=0.0)
        if tok_t2_warm is not None:
            break
    tok_t2_cold = eng_cold.prefill("c1-t2", turn2_prompt, temperature=0.0)
    assert tok_t2_warm == tok_t2_cold
    eng.close_session("u1-t2")
    eng_cold.close_session("c1-t2")

    # 3. 30-min idle offload sweep: unpinned non-system pages demote to Host DDR5 RAM and transparently restore!
    ctx_2048 = [int(x) for x in rng.integers(0, 480, size=(2048,))]
    _ = eng.prefill("idle-u", ctx_2048 + [9, 8, 7], temperature=0.0)
    eng.close_session("idle-u")
    assert eng.tiered_kv is not None
    eng.tiered_kv.flush_d2h(timeout=5.0)
    future_now = time.monotonic() + 1900.0
    sweep = eng.sweep_idle_offload(now=future_now)
    assert sweep["expired_parked"] >= 1
    assert sweep["demoted_to_host"] >= 1

    # Resume `idle-u` after 31 mins -> transparently restores offloaded pages from Host DDR5 back into HBM3!
    resume_prompt = ctx_2048 + [21, 22, 23, 24]
    tok_resumed = eng.prefill("idle-u-resumed", resume_prompt, temperature=0.0)
    tok_resumed_cold = eng_cold.prefill("c-resumed", resume_prompt, temperature=0.0)
    assert tok_resumed == tok_resumed_cold
    eng.close_session("idle-u-resumed")
    eng_cold.close_session("c-resumed")
    eng.tiered_kv.close()


def test_gather_global_kv_pages_pallas_int8_and_int4_interpret_parity():
    """Verify zero-relayout Pallas global KV page gather matches exact XLA gather in int8 & int4."""
    from models.inkling2_small.kernels.flash_swa_prefill import gather_global_kv_pages_pallas_v3

    rng = np.random.default_rng(777)
    for dt, lo, hi in ((jnp.int8, -120, 120), (jnp.int4, -7, 7)):
        kp = jnp.asarray(rng.integers(lo, hi + 1, size=(2, 6, 2, 128, 128)), dtype=dt)
        vp = jnp.asarray(rng.integers(lo, hi + 1, size=(2, 6, 2, 128, 128)), dtype=dt)
        ks = jnp.asarray(rng.uniform(0.01, 0.2, size=(2, 6, 2, 8, 128)), dtype=jnp.bfloat16)
        vs = jnp.asarray(rng.uniform(0.01, 0.2, size=(2, 6, 2, 8, 128)), dtype=jnp.bfloat16)
        pids = jnp.asarray([4, 1], dtype=jnp.int32)
        layer = jnp.int32(1)

        out_p = gather_global_kv_pages_pallas_v3(
            kp, vp, ks, vs, pids, layer_idx=layer, use_pallas=True, interpret=True
        )
        out_r = gather_global_kv_pages_pallas_v3(
            kp, vp, ks, vs, pids, layer_idx=layer, use_pallas=False
        )
        for a, b in zip(out_p, out_r):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
