"""4-chip TP=4/EP=4 parity, TPU interpret, and $0 virtual v5p-8 Mosaic AOT tests for Inkling 2 Mini."""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from benchmarks.harness.local_check import check_aot
from torad_tpu.models.inkling2_mini import inference as mini
from torad_tpu.models.inkling2_mini.moe_ep4_pallas import (
    _mxfp8_bf16_bits,
    mini_ep4_moe_forward,
    mxfp8_batched_expert_projection,
    nvfp4_batched_expert_projection,
    prepare_mxfp8_weights_for_pallas,
    prepare_nvfp4_weights_for_pallas,
)
from torad_tpu.models.inkling2_mini.packed import decode_mxfp8
from torad_tpu.models.inkling2_mini.sharding import (
    mini_tp4_kv_specs,
    mini_tp4_weight_specs,
    pack_mxfp8_layer_jax,
    pack_nvfp4_layer_jax,
    pack_weights_tp4,
)
from torad_tpu.models.inkling2_mini.spec import (
    CONTROLLER_GATE_RANK,
    CORE_END,
    CORE_START,
    D_REL,
    EXPERTS_PER_CHIP,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    LOCAL_PHYSICAL_LAYERS,
    MINI_GLOBAL_KV_DYN_COLS,
    MINI_GLOBAL_QRGS_COLS,
    MINI_LOCAL_QKVGRS_COLS,
    MXFP8_W2_GROUPS_PAD8,
    MXFP8_W2_GROUPS_PAD32,
    MXFP8_W13_GROUPS,
    MXFP8_W13_GROUPS_PAD32,
    NUM_GLOBAL_VISITS,
    NUM_LOCAL_VISITS,
    NUM_MXFP8_LAYERS,
    NUM_NVFP4_LAYERS,
    NUM_PHYSICAL_LAYERS,
    NUM_VISITS,
    NVFP4_W2_GROUPS,
    NVFP4_W2_GROUPS_PAD32,
    NVFP4_W2_K_WORK_PACKED,
    NVFP4_W13_GROUPS,
    NVFP4_W13_GROUPS_PAD32,
    NVFP4_W13_K_PACKED,
    PAGE_SIZE,
    REL_EXTENT,
    SLIDING_WINDOW_SIZE,
    VOCAB_SIZE,
    MiniControllerWeights,
    MiniGlobalAttentionWeights,
    MiniLocalAttentionWeights,
    MiniMXFP8Bank,
    MiniNVFP4Bank,
    MiniTP4KVCache,
    MiniTP4Weights,
)
from torad_tpu.models.inkling2_mini.tp4_engine import (
    MiniTP4Engine,
    _mini_tp4_decode_body,
    _mini_tp4_prefill_body,
    _run_48_visits_scanned,
    _run_48_visits_unrolled,
)


def _require_4_devices() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("Requires >=4 JAX devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]), ("tp",))


def _require_v5p8_topology():
    try:
        return topologies.get_topology_desc(
            platform="tpu",
            topology_name="v5p:2x2x1",
            chips_per_host_bounds=(2, 2, 1),
            num_slices=1,
        )
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        pytest.skip(f"Virtual TPU v5p-8 AOT requires libtpu topology support: {exc}")


def _check_v5p_aot_or_skip(fn, shapes):
    _require_v5p8_topology()
    return check_aot(fn, shapes, target="v5p")


# ---------------------------------------------------------------------------
# 1. Exhaustive Bit-Exact MXFP8 VPU Decoder Test (All 65,536 Pairs)
# ---------------------------------------------------------------------------
def test_mxfp8_vpu_bit_exact_all_65536_pairs():
    codes = jnp.broadcast_to(jnp.arange(256, dtype=jnp.int32)[:, None], (256, 256))
    scales = jnp.broadcast_to(jnp.arange(256, dtype=jnp.int32)[None, :], (256, 256))
    got_bits = np.asarray(jax.jit(_mxfp8_bf16_bits)(codes, scales), dtype=np.uint16)

    # Compare against packed.decode_mxfp8 by building 256 rows x 256 blocks of 32 identical bytes.
    codes_u8 = np.broadcast_to(np.arange(256, dtype=np.uint8)[:, None, None], (256, 256, 32)).reshape(256, 256 * 32)
    scales_u8 = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :], (256, 256))
    ref_bf16 = np.asarray(decode_mxfp8(jnp.asarray(codes_u8), jnp.asarray(scales_u8)))
    ref_bits = ref_bf16.reshape(256, 256, 32)[:, :, 0].view(np.uint16)

    np.testing.assert_array_equal(got_bits, ref_bits)


# ---------------------------------------------------------------------------
# 2. Dual-TC Batched NVFP4 & MXFP8 Pallas Interpret Parity Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("k_real", "is_w2"), [(2304, False), (1152, True)], ids=["w13", "w2"])
def test_nvfp4_batched_pallas_interpret_parity(k_real: int, is_w2: bool):
    rng = np.random.default_rng(101 + k_real)
    n_layers, e_loc, n_tiles, tile_rows = 2, 4, 4, 8
    raw_codes = rng.integers(0, 256, size=(n_layers, e_loc, 2304, k_real // 2), dtype=np.uint8)
    raw_scales = rng.choice(np.array([0x28, 0x30, 0x38, 0x40], dtype=np.uint8), size=(n_layers, e_loc, 2304, k_real // 16))
    w_codes, w_scales = prepare_nvfp4_weights_for_pallas(jnp.asarray(raw_codes), jnp.asarray(raw_scales), is_w2=is_w2)
    w_amax = jnp.asarray(rng.uniform(0.1, 0.5, size=(n_layers, e_loc)), jnp.float32)
    w_denom = jnp.array([2688.0, 2048.0], jnp.float32)

    # Active tiles: [0, 1, 2] with tile 0 & 1 hitting SAME expert (tests VMEM reuse!) and tile 3 inactive.
    tile_x = jnp.asarray(rng.uniform(-1.0, 1.0, size=(n_tiles, tile_rows, k_real)), jnp.bfloat16)
    tile_x_amax = jnp.asarray(rng.uniform(0.2, 2.0, size=(n_tiles, tile_rows)), jnp.float32)
    exp_ids = jnp.array([2, 2, 0, 1], jnp.int32)
    n_active = jnp.int32(3)
    layer_idx = jnp.int32(1)
    x_denom = jnp.float32(1536.0)

    ref = jax.jit(
        lambda: nvfp4_batched_expert_projection(
            tile_x, tile_x_amax, x_denom, exp_ids, n_active,
            w_codes, w_scales, w_amax, w_denom, layer_idx, use_pallas=False,
        )
    )()

    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got = jax.jit(
                lambda: nvfp4_batched_expert_projection(
                    tile_x, tile_x_amax, x_denom, exp_ids, n_active,
                    w_codes, w_scales, w_amax, w_denom, layer_idx, use_pallas=True,
                )
            )()
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    # Compare active tiles [0:3] closely (exact MXU dot matches BF16 within 1 ULP on CPU).
    got_f = np.asarray(got[:3], np.float32)
    ref_f = np.asarray(ref[:3], np.float32)
    np.testing.assert_allclose(got_f, ref_f, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize(("k_real", "is_w2"), [(2304, False), (1152, True)], ids=["w13", "w2"])
def test_mxfp8_batched_pallas_interpret_parity(k_real: int, is_w2: bool):
    rng = np.random.default_rng(202 + k_real)
    n_layers, e_loc, n_tiles, tile_rows = 2, 4, 4, 8
    raw_vals = rng.integers(-6, 7, size=(n_layers, e_loc, 2304, k_real)).astype(np.float32) * 0.25
    raw_codes = raw_vals.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    raw_scales = rng.choice(np.array([125, 126, 127, 128], dtype=np.uint8), size=(n_layers, e_loc, 2304, k_real // 32))
    w_codes, w_scales = prepare_mxfp8_weights_for_pallas(jnp.asarray(raw_codes), jnp.asarray(raw_scales), is_w2=is_w2)

    tile_x = jnp.asarray(rng.uniform(-1.0, 1.0, size=(n_tiles, tile_rows, k_real)), jnp.bfloat16)
    exp_ids = jnp.array([1, 1, 3, 0], jnp.int32)
    n_active = jnp.int32(3)
    layer_idx = jnp.int32(1)

    ref = jax.jit(
        lambda: mxfp8_batched_expert_projection(
            tile_x, exp_ids, n_active, w_codes, w_scales, layer_idx, use_pallas=False,
        )
    )()

    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got = jax.jit(
                lambda: mxfp8_batched_expert_projection(
                    tile_x, exp_ids, n_active, w_codes, w_scales, layer_idx, use_pallas=True,
                )
            )()
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    got_f = np.asarray(got[:3], np.float32)
    ref_f = np.asarray(ref[:3], np.float32)
    np.testing.assert_allclose(got_f, ref_f, rtol=1e-2, atol=1e-3)


# ---------------------------------------------------------------------------
# 3. 4-Chip EP=4 MoE Parity vs Single-Device Checkpoint Reference
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("is_nvfp4", [True, False], ids=["nvfp4", "mxfp8"])
@pytest.mark.parametrize("n_tok", [1, 8, 16])
def test_mini_ep4_moe_4chip_parity_vs_single_device(is_nvfp4: bool, n_tok: int):
    mesh = _require_4_devices()
    rng = np.random.default_rng(303 + n_tok + int(is_nvfp4))
    n_experts = 16  # 4 per chip across 4 EP devices

    if is_nvfp4:
        w13_c = rng.integers(0, 256, size=(n_experts, 2304, 1152), dtype=np.uint8)
        w13_s = rng.choice(np.array([0x30, 0x38, 0x40], dtype=np.uint8), size=(n_experts, 2304, 144))
        w13_a = rng.uniform(0.1, 0.4, size=(n_experts,)).astype(np.float32)
        w13_d = np.array([2688.0], np.float32)
        w2_c = rng.integers(0, 256, size=(n_experts, 2304, 576), dtype=np.uint8)
        w2_s = rng.choice(np.array([0x30, 0x38, 0x40], dtype=np.uint8), size=(n_experts, 2304, 72))
        w2_a = rng.uniform(0.1, 0.4, size=(n_experts,)).astype(np.float32)
        w2_d = np.array([2688.0], np.float32)
        w_ref = {
            "mlp.experts.w13_weight": jnp.asarray(w13_c),
            "mlp.experts.w13_weight_scale": jnp.asarray(w13_s),
            "mlp.experts.w13_weight_amax": jnp.asarray(w13_a),
            "mlp.experts.w13_weight_outer_scale_denominator": jnp.asarray(w13_d),
            "mlp.experts.w2_weight": jnp.asarray(w2_c),
            "mlp.experts.w2_weight_scale": jnp.asarray(w2_s),
            "mlp.experts.w2_weight_amax": jnp.asarray(w2_a),
            "mlp.experts.w2_weight_outer_scale_denominator": jnp.asarray(w2_d),
        }
        w13_i4, w13_sc = pack_nvfp4_layer_jax(jnp.asarray(w13_c), jnp.asarray(w13_s), is_w13=True)
        w2_i4, w2_sc = pack_nvfp4_layer_jax(jnp.asarray(w2_c), jnp.asarray(w2_s), is_w13=False)
        sh4 = NamedSharding(mesh, P(None, "tp", None, None))
        bank = MiniNVFP4Bank(
            w13_i4=jax.device_put(w13_i4[None], sh4),
            w13_sc=jax.device_put(w13_sc[None], sh4),
            w13_amax=jax.device_put(jnp.asarray(w13_a)[None], NamedSharding(mesh, P(None, "tp"))),
            w13_denom=jax.device_put(jnp.asarray(w13_d), NamedSharding(mesh, P())),
            w2_i4=jax.device_put(w2_i4[None], sh4),
            w2_sc=jax.device_put(w2_sc[None], sh4),
            w2_amax=jax.device_put(jnp.asarray(w2_a)[None], NamedSharding(mesh, P(None, "tp"))),
            w2_denom=jax.device_put(jnp.asarray(w2_d), NamedSharding(mesh, P())),
        )
        bank_spec = MiniNVFP4Bank(
            P(None, "tp", None, None), P(None, "tp", None, None), P(None, "tp"), P(),
            P(None, "tp", None, None), P(None, "tp", None, None), P(None, "tp"), P(),
        )
    else:
        w13_v = rng.integers(-6, 7, size=(n_experts, 2304, 2304)).astype(np.float32) * 0.25
        w13_c = w13_v.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
        w13_s = rng.choice(np.array([124, 125, 126], dtype=np.uint8), size=(n_experts, 2304, 72))
        w2_v = rng.integers(-6, 7, size=(n_experts, 2304, 1152)).astype(np.float32) * 0.25
        w2_c = w2_v.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
        w2_s = rng.choice(np.array([124, 125, 126], dtype=np.uint8), size=(n_experts, 2304, 36))
        w_ref = {
            "mlp.experts.w13_weight": jnp.asarray(w13_c),
            "mlp.experts.w13_weight_scale": jnp.asarray(w13_s),
            "mlp.experts.w2_weight": jnp.asarray(w2_c),
            "mlp.experts.w2_weight_scale": jnp.asarray(w2_s),
        }
        w13_fp8, w13_sc = pack_mxfp8_layer_jax(jnp.asarray(w13_c), jnp.asarray(w13_s), is_w13=True)
        w2_fp8, w2_sc = pack_mxfp8_layer_jax(jnp.asarray(w2_c), jnp.asarray(w2_s), is_w13=False)
        sh4 = NamedSharding(mesh, P(None, "tp", None, None))
        bank = MiniMXFP8Bank(
            w13_fp8=jax.device_put(w13_fp8[None], sh4),
            w13_sc=jax.device_put(w13_sc[None], sh4),
            w2_fp8=jax.device_put(w2_fp8[None], sh4),
            w2_sc=jax.device_put(w2_sc[None], sh4),
        )
        bank_spec = MiniMXFP8Bank(
            P(None, "tp", None, None), P(None, "tp", None, None),
            P(None, "tp", None, None), P(None, "tp", None, None),
        )

    x = jnp.asarray(rng.normal(0, 0.5, size=(n_tok, 2304)), jnp.bfloat16)
    ids = np.stack([rng.choice(n_experts, size=8, replace=False) for _ in range(n_tok)], axis=0).astype(np.int32)
    rw = rng.uniform(0.1, 1.5, size=(n_tok, 8)).astype(np.float32)

    cfg = {"n_routed_experts": n_experts, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0}
    ref = jax.jit(lambda: mini._experts(cfg, w_ref, x, jnp.asarray(ids), jnp.asarray(rw), expert_mode="checkpoint"))()

    def _ep4_fn(x_in, ids_in, rw_in, b_in):
        return mini_ep4_moe_forward(
            x_in, ids_in, rw_in, b_in,
            layer_idx=0, is_nvfp4=is_nvfp4, chip_rank=jax.lax.axis_index("tp"),
            axis_name="tp", use_pallas=False,
        )

    got = jax.jit(
        jax.shard_map(
            _ep4_fn, mesh=mesh, in_specs=(P(), P(), P(), bank_spec), out_specs=P(), check_vma=False,
        )
    )(x, jnp.asarray(ids), jnp.asarray(rw), bank)

    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref, np.float32), rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# 4. Full 24-Layer / 48-Visit 4-Chip TP=4/EP=4 Engine Parity vs Single-Device
# ---------------------------------------------------------------------------
def _make_synthetic_48visit_checkpoint(seed: int = 404, *, n_experts: int = 8, vocab: int = 128):
    """Build a full 24-physical-layer (48-visit) Mini checkpoint with real H=2304/24Q/8KV geometry."""
    rng = np.random.default_rng(seed)

    def bf(*shape, scale=0.03):
        return (rng.standard_normal(shape, dtype=np.float32) * scale).astype(ml_dtypes.bfloat16)

    def f32(*shape, scale=0.05):
        return rng.standard_normal(shape, dtype=np.float32) * scale

    cfg = {
        "model_type": "inkling2_loop_text",
        "model_max_length": 4096,
        "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": NUM_PHYSICAL_LAYERS,
        "vocab_size": vocab,
        "unpadded_vocab_size": vocab,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": HEAD_DIM,
        "d_rel": D_REL,
        "rel_extent": REL_EXTENT,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-6,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "local_layer_ids": list(LOCAL_PHYSICAL_LAYERS),
        "sliding_window_size": SLIDING_WINDOW_SIZE,
        "n_layers_per_attn_res_block": 6,
        "n_routed_experts": n_experts,
        "num_experts_per_tok": 8,
        "intermediate_size": INTERMEDIATE_SIZE,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "final_logit_softcapping": 30.0,
        "loop_config": {"core_start": CORE_START, "core_end": CORE_END, "num_passes": 3, "gate_rank": 64, "is_varloop": False},
    }

    w: dict[str, np.ndarray] = {
        "model.llm.embed.weight": bf(vocab, HIDDEN_SIZE, scale=0.2),
        "model.llm.embed_norm.weight": bf(HIDDEN_SIZE, scale=0.5),
        "model.llm.norm.weight": bf(HIDDEN_SIZE, scale=0.5),
        "model.llm.unembed.weight": bf(vocab, HIDDEN_SIZE, scale=0.04),
        "model.llm.attn_res.output_query": f32(HIDDEN_SIZE),
        "model.llm.middle_cycle_cross_pass_queries": f32(2 * (CORE_END - CORE_START), HIDDEN_SIZE),
        "model.llm.middle_cycle_cross_pass_kv_queries": f32(2 * (CORE_END - CORE_START), HIDDEN_SIZE),
    }

    # Share tiny random expert templates across layers with distinct per-layer amax/scales to keep test RAM light.
    nv_w13_c = rng.integers(0, 256, size=(n_experts, 2304, 1152), dtype=np.uint8)
    nv_w13_s = rng.choice(np.array([0x30, 0x38], dtype=np.uint8), size=(n_experts, 2304, 144))
    nv_w2_c = rng.integers(0, 256, size=(n_experts, 2304, 576), dtype=np.uint8)
    nv_w2_s = rng.choice(np.array([0x30, 0x38], dtype=np.uint8), size=(n_experts, 2304, 72))

    mx_w13_c = (rng.integers(-4, 5, size=(n_experts, 2304, 2304)).astype(np.float32) * 0.25).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    mx_w13_s = np.full((n_experts, 2304, 72), 120, dtype=np.uint8)
    mx_w2_c = (rng.integers(-4, 5, size=(n_experts, 2304, 1152)).astype(np.float32) * 0.25).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    mx_w2_s = np.full((n_experts, 2304, 36), 120, dtype=np.uint8)

    for i in range(NUM_PHYSICAL_LAYERS):
        is_local = i in LOCAL_PHYSICAL_LAYERS
        if i > 0:
            w[f"model.llm.attn_res.attn_queries.{i - 1}"] = f32(HIDDEN_SIZE) if is_local else f32(3, HIDDEN_SIZE)
        w[f"model.llm.attn_res.mlp_queries.{i}"] = f32(HIDDEN_SIZE)

        p = f"model.llm.layers.{i}."
        w[p + "attn_sconv.weight"] = bf(HIDDEN_SIZE, 1, 4, scale=0.1)
        w[p + "mlp_sconv.weight"] = bf(HIDDEN_SIZE, 1, 4, scale=0.1)
        w[p + "mlp_norm.weight"] = bf(HIDDEN_SIZE, scale=0.5)
        w[p + "mlp.gate.weight"] = bf(n_experts, HIDDEN_SIZE, scale=0.05)
        w[p + "mlp.gate.bias"] = f32(n_experts, scale=0.05)

        w[p + "attn.wq_du.weight"] = bf(3072, HIDDEN_SIZE)
        w[p + "attn.wk_dv.weight"] = bf(1024, HIDDEN_SIZE)
        w[p + "attn.wv_dv.weight"] = bf(1024, HIDDEN_SIZE)
        w[p + "attn.wr_du.weight"] = bf(384, HIDDEN_SIZE)
        w[p + "attn.gate_attn.weight"] = bf(3072, HIDDEN_SIZE)
        w[p + "attn.attn_sink_proj.weight"] = bf(24, HIDDEN_SIZE)
        w[p + "attn.wo_ud.weight"] = bf(HIDDEN_SIZE, 3072)
        w[p + "attn.q_l2_clip.scale"] = bf(24, 128, scale=0.5)
        w[p + "attn.rel_l2_clip.scale"] = bf(24, 16, scale=0.5)
        w[p + "attn.rel_logits_proj.proj"] = bf(16, 1024, scale=0.05)

        if is_local:
            w[p + "attn_norm.weight"] = bf(HIDDEN_SIZE, scale=0.5)
            w[p + "attn.k_sconv.weight"] = bf(1024, 1, 4, scale=0.1)
            w[p + "attn.v_sconv.weight"] = bf(1024, 1, 4, scale=0.1)
        else:
            w[p + "q_input_norm.weight"] = bf(HIDDEN_SIZE, scale=0.5)
            w[p + "k_input_norm.weight"] = bf(HIDDEN_SIZE, scale=0.5)
            w[p + "v_input_norm.weight"] = bf(HIDDEN_SIZE, scale=0.5)
            w[p + "attn.k_sconv.static_w"] = bf(4, 1024, scale=0.1)
            w[p + "attn.k_sconv.weight_proj"] = bf(32, HIDDEN_SIZE, scale=0.03)
            w[p + "attn.v_sconv.static_w"] = bf(4, 1024, scale=0.1)
            w[p + "attn.v_sconv.weight_proj"] = bf(32, HIDDEN_SIZE, scale=0.03)

        if CORE_START <= i < CORE_END:
            for s in ("attn", "k", "v", "mlp"):
                w[f"{p}controllers.{s}.down_weight"] = bf(64, 2 * HIDDEN_SIZE, scale=0.02)
                w[f"{p}controllers.{s}.gain_weight"] = bf(HIDDEN_SIZE, 64, scale=0.02)
                w[f"{p}controllers.{s}.forget_weight"] = bf(HIDDEN_SIZE, 64, scale=0.02)

        if i < NUM_NVFP4_LAYERS:
            w[p + "mlp.experts.w13_weight"] = nv_w13_c
            w[p + "mlp.experts.w13_weight_scale"] = nv_w13_s
            w[p + "mlp.experts.w13_weight_amax"] = rng.uniform(0.05, 0.2, size=(n_experts,)).astype(np.float32)
            w[p + "mlp.experts.w13_weight_outer_scale_denominator"] = np.array([2688.0], np.float32)
            w[p + "mlp.experts.w2_weight"] = nv_w2_c
            w[p + "mlp.experts.w2_weight_scale"] = nv_w2_s
            w[p + "mlp.experts.w2_weight_amax"] = rng.uniform(0.05, 0.2, size=(n_experts,)).astype(np.float32)
            w[p + "mlp.experts.w2_weight_outer_scale_denominator"] = np.array([2688.0], np.float32)
        else:
            w[p + "mlp.experts.w13_weight"] = mx_w13_c
            w[p + "mlp.experts.w13_weight_scale"] = mx_w13_s
            w[p + "mlp.experts.w2_weight"] = mx_w2_c
            w[p + "mlp.experts.w2_weight_scale"] = mx_w2_s

    return cfg, w


def test_mini_tp4_full_48visit_parity_and_fork_and_batch_decode():
    mesh = _require_4_devices()
    cfg, raw_np = _make_synthetic_48visit_checkpoint(seed=404, n_experts=8, vocab=128)
    cpu0 = jax.devices()[0]
    raw_jax = {k: jax.device_put(v, cpu0) for k, v in raw_np.items()}

    # 1. Single-device fixed checkpoint reference.
    ref_model = mini.MiniModel(cfg, raw_jax, expert_mode="checkpoint")
    prefix = [3, 17, 42, 99, 5, 81, 12, 64, 7, 111, 23, 55, 88, 19, 31, 70, 9, 44, 61, 102]
    branch_a = [14, 28, 77, 51]
    branch_b = [90, 33, 66]

    ref_cache = ref_model.init_cache(64)
    ref_logits_prefix, ref_snap = ref_model.prefill(prefix, ref_cache)
    ref_logits_a, ref_cache_a = ref_model.prefill(branch_a, ref_snap)
    ref_logits_b, ref_cache_b = ref_model.prefill(branch_b, ref_snap)
    ref_logits_a_next, _ = ref_model.prefill([11], ref_cache_a)
    ref_logits_b_next, _ = ref_model.prefill([22], ref_cache_b)

    # 2. 4-chip TP=4/EP=4 compiled engine (BF16 KV).
    tp4_weights = pack_weights_tp4(raw_np, mesh)
    engine = MiniTP4Engine(
        mesh, tp4_weights, max_slots=8, num_phys_pages=16, max_pages_per_seq=4, kv_mode="bf16", use_pallas=False,
    )
    slot_a = engine.allocate_slot()
    tp4_logits_prefix = engine.prefill(slot_a, prefix, return_logits=True, max_chunk=32)
    slot_b = engine.fork_slot(slot_a)

    # Branch A via prefill, Branch B via Q=3 verify decode step!
    tp4_logits_a = engine.prefill(slot_a, branch_a, return_logits=True, max_chunk=16)
    tp4_logits_b_all = engine.decode_step([slot_b], [branch_b], return_logits=True)
    tp4_logits_b = tp4_logits_b_all[0, -1]

    # Batched B=2, Q=1 decode step on both branches simultaneously!
    tp4_batch_next = engine.decode_step([slot_a, slot_b], [[11], [22]], return_logits=True)

    for label, got, want in (
        ("prefix(20->bucket32)", tp4_logits_prefix, ref_logits_prefix),
        ("branch_a(prefill)", tp4_logits_a, ref_logits_a),
        ("branch_b(fork+verify3)", tp4_logits_b, ref_logits_b),
        ("batch_decode_a", tp4_batch_next[0, 0], ref_logits_a_next),
        ("batch_decode_b", tp4_batch_next[1, 0], ref_logits_b_next),
    ):
        g = np.asarray(got, np.float32)
        w = np.asarray(want, np.float32)
        cos = float(np.dot(g, w) / (np.linalg.norm(g) * np.linalg.norm(w) + 1e-12))
        max_abs = float(np.max(np.abs(g - w)))
        assert cos > 0.9999, f"{label}: cosine={cos:.6f}, max_abs={max_abs:.4e}"
        assert max_abs < 0.05, f"{label}: cosine={cos:.6f}, max_abs={max_abs:.4e}"
        assert int(np.argmax(g)) == int(np.argmax(w)), f"{label}: argmax mismatch"

    # 3. Verify `MiniTP4ModelAdapter` (greedy decode + fork/free slot lifecycle) and `kv_mode="int8"`.
    from torad_tpu.models.inkling2_mini.tp4_engine import MiniTP4ModelAdapter

    int8_engine = MiniTP4Engine(
        mesh, tp4_weights, max_slots=4, num_phys_pages=16, max_pages_per_seq=4, kv_mode="int8", use_pallas=False,
    )
    adapter = MiniTP4ModelAdapter(int8_engine)
    snap = adapter.init_cache(64)
    _, snap = adapter.prefill(prefix, snap)
    branch = adapter.fork_cache(snap)
    logits_i8, branch = adapter.prefill(branch_a, branch)
    next_tok, branch = adapter.decode_greedy(11, branch)
    adapter.free_cache(branch)
    adapter.free_cache(snap)
    g_i8 = np.asarray(logits_i8, np.float32)
    w_a = np.asarray(ref_logits_a, np.float32)
    cos_i8 = float(np.dot(g_i8, w_a) / (np.linalg.norm(g_i8) * np.linalg.norm(w_a) + 1e-12))
    assert cos_i8 > 0.999, f"int8 KV adapter parity: cosine={cos_i8:.6f}"
    assert next_tok == int(np.argmax(np.asarray(ref_logits_a_next, np.float32)))


def test_run_48_visits_unrolled_matches_scanned_bit_exact():
    """Verify `_run_48_visits_unrolled` produces identical states, KV, convs, and DSpark taps as `_run_48_visits_scanned`."""
    rng = np.random.default_rng(499)
    x0 = jnp.asarray((rng.standard_normal((2, 16)) * 0.25).astype(ml_dtypes.bfloat16))
    b0 = jnp.zeros((4, 2, 16), dtype=jnp.bfloat16)

    def _loc(cx, cb, bank, phys_l, loc_i, swa_v, vis, pblk, is_bs, is_v0, *, is_controlled, is_nvfp4):
        tag = jnp.float32(0.01 * (phys_l + 1) + 0.001 * (loc_i + 1) + 0.0001 * (swa_v + 1) + (0.05 if is_nvfp4 else -0.03))
        if bank is not None:
            tag = tag + jnp.mean(bank.astype(jnp.float32)) * jnp.float32(0.1)
        nx = (cx.astype(jnp.float32) * jnp.float32(0.95) + tag).astype(jnp.bfloat16)
        if isinstance(is_bs, bool):
            nb = cb.at[pblk].set(cx) if is_bs else cb
        else:
            nb = jnp.where(is_bs, cb.at[pblk].set(cx), cb)
        s = (nx, nx + jnp.bfloat16(1), nx + jnp.bfloat16(2), nx + jnp.bfloat16(3))
        c = (
            jnp.full((1,), vis, jnp.int32),
            jnp.full((1,), phys_l, jnp.int32),
            jnp.full((1,), swa_v, jnp.int32),
            jnp.full((1,), int(is_controlled), jnp.int32),
        )
        return (nx, nb), s + c

    def _glb(cx, cb, bank, phys_l, glob_i, gv_i, vis, pblk, *, is_controlled, is_nvfp4):
        tag = jnp.float32(0.02 * (phys_l + 1) + 0.002 * (glob_i + 1) + 0.0002 * (gv_i + 1) + (0.04 if is_nvfp4 else -0.02))
        if bank is not None:
            tag = tag + jnp.mean(bank.astype(jnp.float32)) * jnp.float32(0.1)
        nx = (cx.astype(jnp.float32) * jnp.float32(0.93) + tag).astype(jnp.bfloat16)
        g = (nx, nx + jnp.bfloat16(4), nx + jnp.bfloat16(5), nx + jnp.bfloat16(6))
        c = (
            jnp.full((1,), vis, jnp.int32),
            jnp.full((1,), phys_l, jnp.int32),
            jnp.full((1,), gv_i, jnp.int32),
            jnp.full((1,), int(is_controlled), jnp.int32),
        )
        return nx, g + c

    ref = jax.jit(lambda: _run_48_visits_scanned(x0, b0, _loc, _glb, collect_taps=True))()
    got = jax.jit(lambda: _run_48_visits_unrolled(x0, b0, _loc, _glb, collect_taps=True))()
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(ref), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ---------------------------------------------------------------------------
# 5. $0 Virtual Cloud TPU v5p-8 Mosaic AOT Compile Gate (Full Production Dims!)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("mode", "k_real", "n_tiles", "tile_rows", "is_w2"),
    [
        ("nvfp4", 2304, 8, 8, False),
        ("nvfp4", 1152, 8, 8, True),
        ("nvfp4", 2304, 160, 64, False),
        ("nvfp4", 1152, 160, 64, True),
        ("mxfp8", 2304, 8, 8, False),
        ("mxfp8", 1152, 8, 8, True),
        ("mxfp8", 2304, 160, 64, False),
        ("mxfp8", 1152, 160, 64, True),
    ],
)
def test_mini_ep4_moe_kernels_v5p_mosaic_aot_production_dims(
    mode: str, k_real: int, n_tiles: int, tile_rows: int, is_w2: bool,
):
    """$0 TPU v5p Mosaic AOT gate for Mini NVFP4 & MXFP8 Dual-TC EP=4 MoE kernels at full production shapes."""
    if mode == "nvfp4":
        n_layers = NUM_NVFP4_LAYERS
        k_packed = NVFP4_W2_K_WORK_PACKED if is_w2 else NVFP4_W13_K_PACKED
        g_pad = NVFP4_W2_GROUPS_PAD32 if is_w2 else NVFP4_W13_GROUPS_PAD32
        shapes = (
            jax.ShapeDtypeStruct((n_tiles, tile_rows, k_real), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, tile_rows), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.float32),
            jax.ShapeDtypeStruct((n_tiles,), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((n_layers, EXPERTS_PER_CHIP, 2304, k_packed), jnp.uint8),
            jax.ShapeDtypeStruct((n_layers, EXPERTS_PER_CHIP, g_pad, 2304), jnp.uint8),
            jax.ShapeDtypeStruct((n_layers, EXPERTS_PER_CHIP), jnp.float32),
            jax.ShapeDtypeStruct((n_layers,), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        fn = lambda *a: nvfp4_batched_expert_projection(*a, use_pallas=True)
    else:
        n_layers = NUM_MXFP8_LAYERS
        g_pad = MXFP8_W2_GROUPS_PAD32 if is_w2 else MXFP8_W13_GROUPS_PAD32
        shapes = (
            jax.ShapeDtypeStruct((n_tiles, tile_rows, k_real), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles,), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((n_layers, EXPERTS_PER_CHIP, 2304, k_real), jnp.uint8),
            jax.ShapeDtypeStruct((n_layers, EXPERTS_PER_CHIP, g_pad, 2304), jnp.uint8),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        fn = lambda *a: mxfp8_batched_expert_projection(*a, use_pallas=True)

    res = _check_v5p_aot_or_skip(fn, shapes)
    assert res.generated_code_bytes > 0, f"v5p AOT failed for {mode} K={k_real} S={n_tiles} TR={tile_rows}: {res}"


@pytest.mark.parametrize(
    ("kind", "shape_args", "kv_dtype"),
    [
        ("prefill", (1024,), jnp.int8),
        ("prefill", (2048,), jnp.int8),
        ("prefill", (2048,), jnp.bfloat16),
        ("decode", (1, 1), jnp.int8),
        ("decode", (1, 1), jnp.bfloat16),
        ("decode", (1, 8), jnp.int8),
        ("decode", (1, 8), jnp.bfloat16),
        ("decode", (32, 1), jnp.int8),
    ],
    ids=[
        "prefill_1024_i8",
        "prefill_2048_i8",
        "prefill_2048_bf16",
        "decode_b1_q1_i8",
        "decode_b1_q1_bf16",
        "verify_b1_q8_i8",
        "verify_b1_q8_bf16",
        "decode_b32_q1_i8",
    ],
)
def test_mini_tp4_full_48visit_v5p8_aot_production_dims(
    kind: str, shape_args: tuple[int, ...], kv_dtype: Any,
):
    """$0 4-chip Cloud TPU v5p-8 Mosaic/XLA AOT compile of the FULL 48-visit Mini engine at production shapes."""
    topo = _require_v5p8_topology()
    mesh = Mesh(np.asarray(topo.devices[:4]), ("tp",))
    w_specs = mini_tp4_weight_specs()
    kv_specs = mini_tp4_kv_specs()

    def sds(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype)

    # Full production Mini 4-chip global abstract shapes (E=128, V=201024, 432 pages = 442K ctx, 32 slots).
    w_abs = MiniTP4Weights(
        embed=sds((VOCAB_SIZE, HIDDEN_SIZE), jnp.bfloat16),
        embed_norm=sds((HIDDEN_SIZE,), jnp.bfloat16),
        final_norm=sds((HIDDEN_SIZE,), jnp.bfloat16),
        unembed=sds((VOCAB_SIZE, HIDDEN_SIZE), jnp.bfloat16),
        output_query=sds((HIDDEN_SIZE,), jnp.float32),
        local_attn_queries=sds((20, HIDDEN_SIZE), jnp.float32),
        global_attn_queries=sds((4, 3, HIDDEN_SIZE), jnp.float32),
        mlp_queries=sds((NUM_PHYSICAL_LAYERS, HIDDEN_SIZE), jnp.float32),
        attn_sconv=sds((NUM_PHYSICAL_LAYERS, HIDDEN_SIZE, 4), jnp.bfloat16),
        mlp_sconv=sds((NUM_PHYSICAL_LAYERS, HIDDEN_SIZE, 4), jnp.bfloat16),
        attn_sconv_8=sds((NUM_PHYSICAL_LAYERS, 8, HIDDEN_SIZE), jnp.float32),
        mlp_sconv_8=sds((NUM_PHYSICAL_LAYERS, 8, HIDDEN_SIZE), jnp.float32),
        mlp_norm=sds((NUM_PHYSICAL_LAYERS, HIDDEN_SIZE), jnp.bfloat16),
        router_w=sds((NUM_PHYSICAL_LAYERS, HIDDEN_SIZE, 128), jnp.bfloat16),
        router_b=sds((NUM_PHYSICAL_LAYERS, 128), jnp.float32),
        local_attn=MiniLocalAttentionWeights(
            attn_norm=sds((20, HIDDEN_SIZE), jnp.bfloat16),
            qkvgr_gs=sds((20, 4, HIDDEN_SIZE, MINI_LOCAL_QKVGRS_COLS), jnp.bfloat16),
            wo=sds((20, 3072, HIDDEN_SIZE), jnp.bfloat16),
            q_clip_scale=sds((20, 24, 128), jnp.bfloat16),
            r_clip_scale=sds((20, 24, 16), jnp.bfloat16),
            q_clip_8=sds((20, 8, 8, 128), jnp.float32),
            r_clip_8=sds((20, 8, 8, 128), jnp.float32),
            rel_proj_t=sds((20, 1024, 16), jnp.bfloat16),
            rel_bias_rev_t=sds((20, 16, 1024), jnp.bfloat16),
            k_sconv=sds((20, 1024, 4), jnp.bfloat16),
            v_sconv=sds((20, 1024, 4), jnp.bfloat16),
            k_sconv_8=sds((20, 8, 1024), jnp.float32),
            v_sconv_8=sds((20, 8, 1024), jnp.float32),
        ),
        global_attn=MiniGlobalAttentionWeights(
            q_norm=sds((4, HIDDEN_SIZE), jnp.bfloat16),
            k_norm=sds((4, HIDDEN_SIZE), jnp.bfloat16),
            v_norm=sds((4, HIDDEN_SIZE), jnp.bfloat16),
            qrg_s=sds((4, 4, HIDDEN_SIZE, MINI_GLOBAL_QRGS_COLS), jnp.bfloat16),
            k_wd=sds((4, 4, HIDDEN_SIZE, MINI_GLOBAL_KV_DYN_COLS), jnp.bfloat16),
            v_wd=sds((4, 4, HIDDEN_SIZE, MINI_GLOBAL_KV_DYN_COLS), jnp.bfloat16),
            wo=sds((4, 3072, HIDDEN_SIZE), jnp.bfloat16),
            q_clip_scale=sds((4, 24, 128), jnp.bfloat16),
            r_clip_scale=sds((4, 24, 16), jnp.bfloat16),
            rel_proj_t=sds((4, 1024, 16), jnp.bfloat16),
            k_static_w=sds((4, 4, 1024), jnp.bfloat16),
            v_static_w=sds((4, 4, 1024), jnp.bfloat16),
        ),
        controllers=MiniControllerWeights(
            msg_queries=sds((12, 4, HIDDEN_SIZE), jnp.float32),
            down_pairs=sds((12, 2, 2 * HIDDEN_SIZE, 128), jnp.bfloat16),
            gain_forget=sds((12, 4, CONTROLLER_GATE_RANK, 2 * HIDDEN_SIZE), jnp.bfloat16),
        ),
        nvfp4=MiniNVFP4Bank(
            w13_i4=sds((NUM_NVFP4_LAYERS, 128, HIDDEN_SIZE, 2 * INTERMEDIATE_SIZE), jnp.int4),
            w13_sc=sds((NUM_NVFP4_LAYERS, 128, NVFP4_W13_GROUPS, 2 * INTERMEDIATE_SIZE), jnp.bfloat16),
            w13_amax=sds((NUM_NVFP4_LAYERS, 128), jnp.float32),
            w13_denom=sds((NUM_NVFP4_LAYERS,), jnp.float32),
            w2_i4=sds((NUM_NVFP4_LAYERS, 128, INTERMEDIATE_SIZE, HIDDEN_SIZE), jnp.int4),
            w2_sc=sds((NUM_NVFP4_LAYERS, 128, NVFP4_W2_GROUPS, HIDDEN_SIZE), jnp.bfloat16),
            w2_amax=sds((NUM_NVFP4_LAYERS, 128), jnp.float32),
            w2_denom=sds((NUM_NVFP4_LAYERS,), jnp.float32),
        ),
        mxfp8=MiniMXFP8Bank(
            w13_fp8=sds((NUM_MXFP8_LAYERS, 128, HIDDEN_SIZE, 2 * INTERMEDIATE_SIZE), jnp.float8_e4m3fn),
            w13_sc=sds((NUM_MXFP8_LAYERS, 128, MXFP8_W13_GROUPS, 2 * INTERMEDIATE_SIZE), jnp.bfloat16),
            w2_fp8=sds((NUM_MXFP8_LAYERS, 128, INTERMEDIATE_SIZE, HIDDEN_SIZE), jnp.float8_e4m3fn),
            w2_sc=sds((NUM_MXFP8_LAYERS, 128, MXFP8_W2_GROUPS_PAD8, HIDDEN_SIZE), jnp.bfloat16),
        ),
    )

    max_slots, num_phys, max_pages = 32, 448, 432
    kv_abs = MiniTP4KVCache(
        k_pages=sds((NUM_GLOBAL_VISITS, num_phys, 8, PAGE_SIZE, HEAD_DIM), kv_dtype),
        v_pages=sds((NUM_GLOBAL_VISITS, num_phys, 8, PAGE_SIZE, HEAD_DIM), kv_dtype),
        k_scales=sds((NUM_GLOBAL_VISITS, num_phys, 8, 8, 128), jnp.bfloat16),
        v_scales=sds((NUM_GLOBAL_VISITS, num_phys, 8, 8, 128), jnp.bfloat16),
        swa_k_ring=sds((NUM_LOCAL_VISITS, max_slots, 8, SLIDING_WINDOW_SIZE, HEAD_DIM), kv_dtype),
        swa_v_ring=sds((NUM_LOCAL_VISITS, max_slots, 8, SLIDING_WINDOW_SIZE, HEAD_DIM), kv_dtype),
        swa_k_sc=sds((NUM_LOCAL_VISITS, max_slots, 8, SLIDING_WINDOW_SIZE), jnp.bfloat16),
        swa_v_sc=sds((NUM_LOCAL_VISITS, max_slots, 8, SLIDING_WINDOW_SIZE), jnp.bfloat16),
        swa_ring_pos=sds((max_slots, SLIDING_WINDOW_SIZE), jnp.int32),
        k_conv=sds((NUM_VISITS, max_slots, 4, 1024), jnp.bfloat16),
        v_conv=sds((NUM_VISITS, max_slots, 4, 1024), jnp.bfloat16),
        attn_conv=sds((NUM_VISITS, max_slots, 4, HIDDEN_SIZE), jnp.bfloat16),
        mlp_conv=sds((NUM_VISITS, max_slots, 4, HIDDEN_SIZE), jnp.bfloat16),
    )

    def _to_sharding(spec_tree):
        return jax.tree_util.tree_map(lambda p: NamedSharding(mesh, p), spec_tree)

    w_sh = _to_sharding(w_specs)
    kv_sh = _to_sharding(kv_specs)
    rep_sh = NamedSharding(mesh, P())

    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        if kind == "prefill":
            (t_len,) = shape_args
            fn = jax.jit(
                jax.shard_map(
                    functools.partial(_mini_tp4_prefill_body, use_pallas=True, return_logits=True),
                    mesh=mesh,
                    in_specs=(w_specs, kv_specs, P(), P(), P(), P(), P()),
                    out_specs=(P(), kv_specs),
                    check_vma=False,
                ),
                in_shardings=(w_sh, kv_sh, rep_sh, rep_sh, rep_sh, rep_sh, rep_sh),
                out_shardings=(rep_sh, kv_sh),
                donate_argnums=(1,),
            )
            args = (
                w_abs, kv_abs,
                sds((t_len,), jnp.int32), sds((), jnp.int32), sds((), jnp.int32),
                sds((), jnp.int32), sds((max_pages,), jnp.int32),
            )
        else:
            bsz, q_len = shape_args
            fn = jax.jit(
                jax.shard_map(
                    functools.partial(_mini_tp4_decode_body, use_pallas=True, return_logits=False),
                    mesh=mesh,
                    in_specs=(w_specs, kv_specs, P(), P(), P(), P(), P(), P(), P()),
                    out_specs=(P(), kv_specs),
                    check_vma=False,
                ),
                in_shardings=(w_sh, kv_sh, rep_sh, rep_sh, rep_sh, rep_sh, rep_sh, rep_sh, rep_sh),
                out_shardings=(rep_sh, kv_sh),
                donate_argnums=(1,),
            )
            args = (
                w_abs, kv_abs,
                sds((bsz, q_len), jnp.int32), sds((bsz,), jnp.int32),
                sds((bsz, q_len), jnp.int32), sds((bsz,), jnp.int32),
                sds((bsz, max_pages), jnp.int32), sds((bsz, q_len), jnp.bool_),
                sds((), jnp.int32),
            )

        compiled = fn.trace(*args).lower(lowering_platforms=("tpu",)).compile()
        mem = compiled.memory_analysis()
        assert int(mem.generated_code_size_in_bytes) > 0
        print(
            f"[v5p-8 AOT {kind} {shape_args}] code={mem.generated_code_size_in_bytes:,} B, "
            f"temp={mem.temp_size_in_bytes / (1024**2):.2f} MiB, "
            f"args={mem.argument_size_in_bytes / (1024**3):.2f} GiB",
            flush=True,
        )


def test_mini_dspark_3layer_mtp_4chip():
    """Verify Mini's 3-layer DSpark MTP drafter on 4 devices (reusing Small DSpark kernels)."""
    from torad_tpu.models.inkling2_mini.dspark_mtp import (
        MiniDSparkWeights,
        dspark_draft_block_tp4,
        dspark_project_context_kv_tp4,
        mini_dspark_weight_specs,
    )
    from torad_tpu.models.inkling2_mini.spec import MTP_MARKOV_RANK, MTP_NUM_LAYERS

    mesh = _require_4_devices()
    rng = np.random.default_rng(505)
    vocab = 128

    def bf(*shape, scale=0.04):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32) * scale, jnp.bfloat16)

    specs = mini_dspark_weight_specs()

    def put(arr, sp):
        return jax.device_put(arr, NamedSharding(mesh, sp))

    ds = MiniDSparkWeights(
        input_norm=put(bf(MTP_NUM_LAYERS, HIDDEN_SIZE, scale=0.5), specs.input_norm),
        post_attn_norm=put(bf(MTP_NUM_LAYERS, HIDDEN_SIZE, scale=0.5), specs.post_attn_norm),
        dflare_norm=put(bf(MTP_NUM_LAYERS, HIDDEN_SIZE, scale=0.5), specs.dflare_norm),
        qkv_proj=put(bf(MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 1280), specs.qkv_proj),
        kv_ctx_proj=put(bf(MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 512), specs.kv_ctx_proj),
        o_proj=put(bf(MTP_NUM_LAYERS, 3072, HIDDEN_SIZE), specs.o_proj),
        q_norm=put(bf(MTP_NUM_LAYERS, HEAD_DIM, scale=0.5), specs.q_norm),
        k_norm=put(bf(MTP_NUM_LAYERS, HEAD_DIM, scale=0.5), specs.k_norm),
        k_norm_ctx=put(bf(MTP_NUM_LAYERS, HEAD_DIM, scale=0.5), specs.k_norm_ctx),
        gate_up_proj=put(bf(MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 4608), specs.gate_up_proj),
        down_proj=put(bf(MTP_NUM_LAYERS, 9216, HIDDEN_SIZE), specs.down_proj),
        final_norm=put(bf(HIDDEN_SIZE, scale=0.5), specs.final_norm),
        fuse_alpha=put(jnp.full((4, 4), 0.25, jnp.float32), specs.fuse_alpha),
        mask_embed=put(bf(HIDDEN_SIZE), specs.mask_embed),
        markov_dflare_norm=put(bf(HIDDEN_SIZE, scale=0.5), specs.markov_dflare_norm),
        markov_w1=put(bf(vocab, MTP_MARKOV_RANK), specs.markov_w1),
        rnn_proj_w=put(bf(2 * MTP_MARKOV_RANK + 2 * HIDDEN_SIZE, 3 * MTP_MARKOV_RANK), specs.rnn_proj_w),
        rnn_proj_b=put(jnp.zeros((3 * MTP_MARKOV_RANK,), jnp.float32), specs.rnn_proj_b),
        fold_weight=put(bf(MTP_MARKOV_RANK, vocab), specs.fold_weight),
        fold_bias=put(bf(vocab), specs.fold_bias),
    )
    embed = put(bf(vocab, HIDDEN_SIZE, scale=0.2), P("tp", None))
    embed_norm = put(bf(HIDDEN_SIZE, scale=0.5), P())
    unembed = put(bf(vocab, HIDDEN_SIZE, scale=0.05), P("tp", None))

    bsz, ctx_len = 2, 16
    target_feats = bf(bsz, ctx_len, 4, HIDDEN_SIZE)
    ctx_pos = jnp.broadcast_to(jnp.arange(ctx_len, dtype=jnp.int32)[None, :], (bsz, ctx_len))
    anchor_toks = jnp.array([3, 19], jnp.int32)
    anchor_pos = jnp.array([ctx_len, ctx_len], jnp.int32)
    anchor_feats = target_feats[:, -1, :, :]
    ctx_valid = jnp.ones((bsz, ctx_len), jnp.bool_)

    def _run_draft(d, emb, en, unemb, tf, cp, at, ap, af, cv):
        ck, cv_arr = dspark_project_context_kv_tp4(d, tf, cp)
        ck = ck.transpose(0, 1, 3, 2, 4)  # (3, B, 2, ctx_len, 128)
        cv_arr = cv_arr.transpose(0, 1, 3, 2, 4)
        return dspark_draft_block_tp4(
            d, emb, en, unemb, at, ap, af, ck, cv_arr, cv, use_pallas=False,
        )

    drafted = jax.jit(
        jax.shard_map(
            _run_draft,
            mesh=mesh,
            in_specs=(specs, P("tp", None), P(), P("tp", None), P(), P(), P(), P(), P(), P()),
            out_specs=P(),
            check_vma=False,
        )
    )(ds, embed, embed_norm, unembed, target_feats, ctx_pos, anchor_toks, anchor_pos, anchor_feats, ctx_valid)

    assert drafted.shape == (bsz, 7)
    assert drafted.dtype == jnp.int32
    assert int(jnp.min(drafted)) >= 0 and int(jnp.max(drafted)) < vocab


def test_mini_dspark_3layer_mtp_v5p8_aot():
    """$0 virtual 4-chip v5p-8 AOT compile of Mini's 3-layer DSpark drafter at full production vocab (201024)."""
    from torad_tpu.models.inkling2_mini.dspark_mtp import (
        MiniDSparkWeights,
        dspark_draft_block_tp4,
        mini_dspark_weight_specs,
    )
    from torad_tpu.models.inkling2_mini.spec import MTP_MARKOV_RANK, MTP_NUM_LAYERS

    specs = mini_dspark_weight_specs()
    topo = _require_v5p8_topology()
    tpu_mesh = Mesh(np.asarray(topo.devices[:4]), ("tp",))

    def sds(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype)

    ds_abs = MiniDSparkWeights(
        input_norm=sds((MTP_NUM_LAYERS, HIDDEN_SIZE), jnp.bfloat16),
        post_attn_norm=sds((MTP_NUM_LAYERS, HIDDEN_SIZE), jnp.bfloat16),
        dflare_norm=sds((MTP_NUM_LAYERS, HIDDEN_SIZE), jnp.bfloat16),
        qkv_proj=sds((MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 1280), jnp.bfloat16),
        kv_ctx_proj=sds((MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 512), jnp.bfloat16),
        o_proj=sds((MTP_NUM_LAYERS, 3072, HIDDEN_SIZE), jnp.bfloat16),
        q_norm=sds((MTP_NUM_LAYERS, HEAD_DIM), jnp.bfloat16),
        k_norm=sds((MTP_NUM_LAYERS, HEAD_DIM), jnp.bfloat16),
        k_norm_ctx=sds((MTP_NUM_LAYERS, HEAD_DIM), jnp.bfloat16),
        gate_up_proj=sds((MTP_NUM_LAYERS, 4, HIDDEN_SIZE, 4608), jnp.bfloat16),
        down_proj=sds((MTP_NUM_LAYERS, 9216, HIDDEN_SIZE), jnp.bfloat16),
        final_norm=sds((HIDDEN_SIZE,), jnp.bfloat16),
        fuse_alpha=sds((4, 4), jnp.float32),
        mask_embed=sds((HIDDEN_SIZE,), jnp.bfloat16),
        markov_dflare_norm=sds((HIDDEN_SIZE,), jnp.bfloat16),
        markov_w1=sds((VOCAB_SIZE, MTP_MARKOV_RANK), jnp.bfloat16),
        rnn_proj_w=sds((2 * MTP_MARKOV_RANK + 2 * HIDDEN_SIZE, 3 * MTP_MARKOV_RANK), jnp.bfloat16),
        rnn_proj_b=sds((3 * MTP_MARKOV_RANK,), jnp.float32),
        fold_weight=sds((MTP_MARKOV_RANK, VOCAB_SIZE), jnp.bfloat16),
        fold_bias=sds((VOCAB_SIZE,), jnp.bfloat16),
    )
    ds_sh = jax.tree_util.tree_map(lambda sp: NamedSharding(tpu_mesh, sp), specs)
    sh_v = NamedSharding(tpu_mesh, P("tp", None))
    sh_kv = NamedSharding(tpu_mesh, P(None, None, "tp", None, None))
    rep = NamedSharding(tpu_mesh, P())
    with jax.sharding.use_abstract_mesh(tpu_mesh.abstract_mesh):
        fn = jax.jit(
            jax.shard_map(
                functools.partial(dspark_draft_block_tp4, use_pallas=True),
                mesh=tpu_mesh,
                in_specs=(specs, P("tp", None), P(), P("tp", None), P(), P(), P(), P(None, None, "tp", None, None), P(None, None, "tp", None, None), P()),
                out_specs=P(),
                check_vma=False,
            ),
            in_shardings=(ds_sh, sh_v, rep, sh_v, rep, rep, rep, sh_kv, sh_kv, rep),
            out_shardings=rep,
        )
        compiled = fn.trace(
            ds_abs,
            sds((VOCAB_SIZE, HIDDEN_SIZE), jnp.bfloat16),
            sds((HIDDEN_SIZE,), jnp.bfloat16),
            sds((VOCAB_SIZE, HIDDEN_SIZE), jnp.bfloat16),
            sds((8,), jnp.int32),
            sds((8,), jnp.int32),
            sds((8, 4, HIDDEN_SIZE), jnp.bfloat16),
            sds((MTP_NUM_LAYERS, 8, 8, 1024, HEAD_DIM), jnp.bfloat16),
            sds((MTP_NUM_LAYERS, 8, 8, 1024, HEAD_DIM), jnp.bfloat16),
            sds((8, 1024), jnp.bool_),
        ).lower(lowering_platforms=("tpu",)).compile()
        assert int(compiled.memory_analysis().generated_code_size_in_bytes) > 0
