"""$0 verification tests for Fused INT8 Attention Mega-GEMM & Full 48-Layer Inkling 2 Small v2 Model.

Covers:
  1. `qkv_mega_int8_pallas` interpret parity (`detect_races=True`, `OOB=raise`, `max_abs <= 1e-3`
     vs INT8 ref and `cos > 0.9999` vs separate BF16 projections) + Mosaic `v5p` AOT asserting
     `temp_bytes == 0` for local (`4608 -> 3840`), global Q (`4608 -> 3328`), and global KV+dyn
     (`4608 -> 384`) at `M=16`, plus `attn_prologue_aligned_pallas` parity & AOT savings.
  2. Multi-layer 6-layer and 12-layer full-model interpret parity (`inkling2_model_decode_pallas`
     vs `inkling2_model_decode_ref`), crossing 6-layer Block AttnRes commits AND global layers
     5 & 11, verifying logits + `final_logit_softcapping=30.0` + `return_taps=True` (including
     direct `dspark.mix_rmsnorm` handoff!) across `int8_splitk`, `adaptive_fwht_int4`, and
     `adaptive_k8v4` global KV modes.
  3. 4-chip virtual TPU `v5p:2x2x1` `shard_map` AOT verification of `make_v5p4_sharded_decode_step`
     (TP=4 / EP=4 collectives: `jax.lax.psum` + vocab `jax.lax.all_gather` + `return_taps=True`).
  4. Real Mosaic `v5p` AOT compile of a full-scale v2 compressed decoder layer (`D=4608, I=2304,
     12Q/2KV, 96E, 8 slots, B=16, max_pages=2560` -> 291K!) for local SWA ring, global
     `int8_splitk`, and global `adaptive_fwht_int4`, with exact `code`/`temp`/`args` savings vs
     v1 `decoder_layer.py`, PLUS full `full_model_291k_v5p8_roofline()` table at `B=1,4,16,32`.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import topologies
from jax.sharding import Mesh

from harness import check_aot, check_interpret
from models.inkling2_small.decoder_layer import (
    inkling2_decode_layer_pallas as inkling2_v1_decode_layer_pallas,
    make_abstract_layer_state as make_abstract_v1_layer_state,
    make_abstract_layer_weights as make_abstract_v1_layer_weights,
)
from models.inkling2_small.dspark import DSPARK_TARGET_LAYER_IDS, mix_rmsnorm
from models.inkling2_small.kernels.attn_prologue import attn_prologue_decode_pallas
from models.inkling2_small.kernels.fused_qkv_mega_gemm import (
    GLOBAL_KV_DYN_PADDED_COLS,
    GLOBAL_Q_MEGA_PADDED_COLS,
    LOCAL_QKV_MEGA_PADDED_COLS,
    attn_prologue_aligned_pallas,
    pack_global_kv_dyn_mega_int8,
    pack_qkv_mega_int8,
    prepare_aligned_prologue_weights,
    qkv_mega_int8_pallas,
    qkv_mega_int8_ref,
    split_global_kv_dyn_mega,
    split_global_q_mega,
    split_local_qkv_mega,
)
from models.inkling2_small.model import (
    FINAL_LOGIT_SOFTCAPPING,
    Inkling2Model,
    Inkling2ModelConfig,
    default_global_layer_ids,
    default_target_layer_ids,
    full_model_291k_v5p8_roofline,
    inkling2_model_decode_pallas,
    inkling2_model_decode_ref,
    inkling2_v2_decode_layer_pallas,
    make_abstract_model_state,
    make_abstract_model_weights,
    make_abstract_v2_layer_state,
    make_abstract_v2_layer_weights,
    make_random_model_state,
    make_random_model_weights,
    make_v5p4_sharded_decode_step,
)
from models.inkling2_small.ref.attn_prologue import (
    attn_prologue_decode_ref,
    get_inputs as get_prologue_inputs,
)
from models.inkling2_small.ref.block_attn_res import MAX_ATTN_RES_STACK
from models.inkling2_small.ref.kv_int8_attention import dequantize_kv_int8
from models.inkling2_small.spec import (
    D_REL,
    EXPERTS_PER_CHIP,
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    Q_HEADS_PER_CHIP,
    SCONV_KERNEL_SIZE,
)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / max(denom, 1e-12))


# ---------------------------------------------------------------------------
# 1. Fused INT8 Attention Mega-GEMM + Zero-Temp Aligned Prologue
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("batch_size", [1, 7, 16])
@pytest.mark.parametrize("is_local", [True, False], ids=["local_6in1", "global_4in1_plus_kv"])
def test_qkv_mega_int8_interpret_parity_and_bf16_cosine(batch_size: int, is_local: bool):
    """Verify `qkv_mega_int8_pallas` interpret parity (max_abs <= 1e-3) & cos > 0.9999 vs BF16."""
    rng = np.random.default_rng(42 + batch_size * 7 + int(is_local))
    d = 1024  # multiple of 512 (exercises bk=512, num_kt=2 in interpret mode quickly)
    h_q, h_kv = Q_HEADS_PER_CHIP, KV_HEADS_PER_CHIP

    x_q = jnp.asarray(rng.normal(0.0, 0.5, size=(batch_size, d)), dtype=jnp.bfloat16)
    w_q = rng.normal(0.0, 0.02, size=(d, h_q * HEAD_DIM)).astype(np.float32)
    w_r = rng.normal(0.0, 0.02, size=(d, h_q * D_REL)).astype(np.float32)
    w_gate = rng.normal(0.0, 0.02, size=(d, h_q * HEAD_DIM)).astype(np.float32)
    w_sink = rng.normal(0.0, 0.05, size=(d, h_q)).astype(np.float32)
    w_k = rng.normal(0.0, 0.02, size=(d, h_kv * HEAD_DIM)).astype(np.float32)
    w_v = rng.normal(0.0, 0.02, size=(d, h_kv * HEAD_DIM)).astype(np.float32)

    def _bf16_dot(x_, w_):
        return jnp.dot(x_, jnp.asarray(w_, dtype=jnp.bfloat16), preferred_element_type=jnp.float32)

    if is_local:
        packed = pack_qkv_mega_int8(w_q, w_r, w_gate, w_sink, w_k, w_v)
        assert packed.w_i8.shape == (d, LOCAL_QKV_MEGA_PADDED_COLS)
        assert packed.scales.shape == (LOCAL_QKV_MEGA_PADDED_COLS,)

        def _ref(x_, wi8_, sc_):
            return split_local_qkv_mega(qkv_mega_int8_ref(x_, wi8_, sc_), h_q=h_q, h_kv=h_kv)

        def _pal(x_, wi8_, sc_):
            return split_local_qkv_mega(qkv_mega_int8_pallas(x_, wi8_, sc_), h_q=h_q, h_kv=h_kv)

        res = check_interpret(
            _pal,
            _ref,
            (x_q, packed.w_i8, packed.scales),
            atol=1e-3,
            rtol=1e-2,
            detect_races=True,
            out_of_bounds_reads="raise",
        )
        assert res.passed, res.summary()
        assert res.max_abs_err <= 1e-3, f"Expected max_abs <= 1e-3, got {res.max_abs_err}"

        # Verify cosine > 0.9999 against 6 separate BF16 projections
        got = _ref(x_q, packed.w_i8, packed.scales)
        sep_bf16 = (
            _bf16_dot(x_q, w_q).astype(jnp.bfloat16).reshape(batch_size, h_q, HEAD_DIM),
            _bf16_dot(x_q, w_r).astype(jnp.bfloat16).reshape(batch_size, h_q, D_REL),
            _bf16_dot(x_q, w_gate).astype(jnp.bfloat16).reshape(batch_size, h_q, HEAD_DIM),
            _bf16_dot(x_q, w_sink),
            _bf16_dot(x_q, w_k).astype(jnp.bfloat16).reshape(batch_size, h_kv, HEAD_DIM),
            _bf16_dot(x_q, w_v).astype(jnp.bfloat16).reshape(batch_size, h_kv, HEAD_DIM),
        )
        names = ("q", "r", "gate", "sinks", "k", "v")
        cosines = {
            name: _cosine_similarity(np.asarray(g, dtype=np.float32), np.asarray(s, dtype=np.float32))
            for name, g, s in zip(names, got, sep_bf16)
        }
        min_cos = min(cosines.values())
        print(
            f"\n[MegaQKV LOCAL B={batch_size:2d} (6->1, {d}->3840)] {res.summary()} | "
            f"vs BF16 min_cos={min_cos:.6f} { {k: round(v, 6) for k, v in cosines.items()} }"
        )
        assert min_cos > 0.9999, f"Expected cos > 0.9999 vs BF16, got {cosines}"
    else:
        x_k = jnp.asarray(rng.normal(0.0, 0.5, size=(batch_size, d)), dtype=jnp.bfloat16)
        w_dk = rng.normal(0.0, 0.05, size=(d, h_kv * SCONV_KERNEL_SIZE)).astype(np.float32)

        packed_q = pack_qkv_mega_int8(w_q, w_r, w_gate, w_sink)
        packed_k = pack_global_kv_dyn_mega_int8(w_k, w_dk)
        assert packed_q.w_i8.shape == (d, GLOBAL_Q_MEGA_PADDED_COLS)
        assert packed_k.w_i8.shape == (d, GLOBAL_KV_DYN_PADDED_COLS)

        def _ref_g(xq_, wq8_, sq_, xk_, wk8_, sk_):
            q_parts = split_global_q_mega(qkv_mega_int8_ref(xq_, wq8_, sq_), h_q=h_q)
            k_parts = split_global_kv_dyn_mega(qkv_mega_int8_ref(xk_, wk8_, sk_), h_kv=h_kv)
            return q_parts + k_parts

        def _pal_g(xq_, wq8_, sq_, xk_, wk8_, sk_):
            q_parts = split_global_q_mega(qkv_mega_int8_pallas(xq_, wq8_, sq_), h_q=h_q)
            k_parts = split_global_kv_dyn_mega(qkv_mega_int8_pallas(xk_, wk8_, sk_), h_kv=h_kv)
            return q_parts + k_parts

        res = check_interpret(
            _pal_g,
            _ref_g,
            (x_q, packed_q.w_i8, packed_q.scales, x_k, packed_k.w_i8, packed_k.scales),
            atol=1e-3,
            rtol=1e-2,
            detect_races=True,
            out_of_bounds_reads="raise",
        )
        assert res.passed, res.summary()
        assert res.max_abs_err <= 1e-3, f"Expected max_abs <= 1e-3, got {res.max_abs_err}"

        got = _ref_g(x_q, packed_q.w_i8, packed_q.scales, x_k, packed_k.w_i8, packed_k.scales)
        sep_bf16 = (
            _bf16_dot(x_q, w_q).astype(jnp.bfloat16).reshape(batch_size, h_q, HEAD_DIM),
            _bf16_dot(x_q, w_r).astype(jnp.bfloat16).reshape(batch_size, h_q, D_REL),
            _bf16_dot(x_q, w_gate).astype(jnp.bfloat16).reshape(batch_size, h_q, HEAD_DIM),
            _bf16_dot(x_q, w_sink),
            _bf16_dot(x_k, w_k).astype(jnp.bfloat16).reshape(batch_size, h_kv, HEAD_DIM),
            _bf16_dot(x_k, w_dk).astype(jnp.bfloat16).reshape(batch_size, h_kv, SCONV_KERNEL_SIZE),
        )
        names = ("q", "r", "gate", "sinks", "k", "dk")
        cosines = {
            name: _cosine_similarity(np.asarray(g, dtype=np.float32), np.asarray(s, dtype=np.float32))
            for name, g, s in zip(names, got, sep_bf16)
        }
        min_cos = min(cosines.values())
        print(
            f"\n[MegaQKV GLOBAL B={batch_size:2d} (4->1 & 2->1, {d}->3328/384)] {res.summary()} | "
            f"vs BF16 min_cos={min_cos:.6f}"
        )
        assert min_cos > 0.9999, f"Expected cos > 0.9999 vs BF16, got {cosines}"


@pytest.mark.parametrize(
    "label,n_fused",
    [
        ("local_6in1_3840", LOCAL_QKV_MEGA_PADDED_COLS),
        ("global_q_4in1_3328", GLOBAL_Q_MEGA_PADDED_COLS),
        ("global_kv_dyn_2in1_384", GLOBAL_KV_DYN_PADDED_COLS),
    ],
)
def test_qkv_mega_int8_v5p_aot_zero_temp(label: str, n_fused: int):
    """Assert `temp_bytes == 0` on real TPU `v5p` AOT for local (3840) & global (3328, 384) at M=16."""
    s = jax.ShapeDtypeStruct
    shapes = (
        s((16, HIDDEN_SIZE), jnp.bfloat16),
        s((HIDDEN_SIZE, n_fused), jnp.int8),
        s((n_fused,), jnp.float32),
    )
    aot = check_aot(qkv_mega_int8_pallas, shapes, target="v5p")
    print(f"\n[MegaQKV v5p AOT {label:<24s} (M=16, 4608->{n_fused})] {aot.summary()}")
    assert aot.generated_code_bytes > 0
    assert aot.temp_bytes == 0, f"Expected temp_bytes == 0 for {label}, got {aot.temp_bytes}"


@pytest.mark.parametrize("dynamic,has_tau", [(False, False), (True, True)], ids=["local_static", "global_dynamic"])
def test_attn_prologue_aligned_interpret_and_v5p_aot(dynamic: bool, has_tau: bool):
    """Verify `attn_prologue_aligned_pallas` parity + lower AOT temp vs `attn_prologue_decode_pallas`."""
    inputs = get_prologue_inputs(batch_size=16, seed=19 + int(dynamic))
    q, r, k, v, sk, sv, wk, wv, dk, dv, qs, rs, pos = inputs
    aligned = prepare_aligned_prologue_weights(wk, wv, qs, rs)
    assert aligned.wk_aligned.shape == (8, HEAD_DIM) and aligned.wk_aligned.dtype == jnp.float32
    assert aligned.q_scale_aligned.shape == (16, HEAD_DIM) and aligned.q_scale_aligned.dtype == jnp.float32
    assert aligned.r_scale_aligned.shape == (16, D_REL) and aligned.r_scale_aligned.dtype == jnp.float32

    dk_eff = dk if dynamic else None
    dv_eff = dv if dynamic else None

    res = check_interpret(
        lambda q_, r_, k_, v_, sk_, sv_, pos_: attn_prologue_aligned_pallas(
            q_, r_, k_, v_, sk_, sv_,
            aligned.wk_aligned, aligned.wv_aligned, dk_eff, dv_eff,
            aligned.q_scale_aligned, aligned.r_scale_aligned, pos_,
            has_tau=has_tau,
        ),
        lambda q_, r_, k_, v_, sk_, sv_, pos_: attn_prologue_decode_ref(
            q_, r_, k_, v_, sk_, sv_, wk, wv, dk_eff, dv_eff, qs, rs, pos_, has_tau=has_tau
        ),
        (q, r, k, v, sk, sv, pos),
        atol=2e-2,
        rtol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()

    # AOT comparison at B=16 on TPU v5p
    s = jax.ShapeDtypeStruct
    b = 16
    if not dynamic:
        aot_orig = check_aot(
            lambda q_, r_, k_, v_, sk_, sv_, wk_, wv_, qs_, rs_, p_: attn_prologue_decode_pallas(
                q_, r_, k_, v_, sk_, sv_, wk_, wv_, None, None, qs_, rs_, p_, has_tau=False
            ),
            (
                s((b, 12, 128), jnp.bfloat16), s((b, 12, 16), jnp.bfloat16),
                s((b, 2, 128), jnp.bfloat16), s((b, 2, 128), jnp.bfloat16),
                s((3, b, 2, 128), jnp.bfloat16), s((3, b, 2, 128), jnp.bfloat16),
                s((4, 2, 128), jnp.bfloat16), s((4, 2, 128), jnp.bfloat16),
                s((12, 128), jnp.bfloat16), s((12, 16), jnp.bfloat16),
                s((b,), jnp.int32),
            ),
            target="v5p",
        )
        aot_aligned = check_aot(
            lambda q_, r_, k_, v_, sk_, sv_, wk_, wv_, qs_, rs_, p_: attn_prologue_aligned_pallas(
                q_, r_, k_, v_, sk_, sv_, wk_, wv_, None, None, qs_, rs_, p_, has_tau=False
            ),
            (
                s((b, 12, 128), jnp.bfloat16), s((b, 12, 16), jnp.bfloat16),
                s((b, 2, 128), jnp.bfloat16), s((b, 2, 128), jnp.bfloat16),
                s((3, b, 2, 128), jnp.bfloat16), s((3, b, 2, 128), jnp.bfloat16),
                s((8, 128), jnp.float32), s((8, 128), jnp.float32),
                s((16, 128), jnp.float32), s((16, 16), jnp.float32),
                s((b,), jnp.int32),
            ),
            target="v5p",
        )
        print(
            f"\n[AttnPrologue Aligned local] {res.summary()}\n"
            f"  orig:    {aot_orig.summary()}\n"
            f"  aligned: {aot_aligned.summary()}"
        )
        assert aot_aligned.temp_bytes < aot_orig.temp_bytes
        assert aot_aligned.generated_code_bytes < aot_orig.generated_code_bytes
    else:
        aot_aligned = check_aot(
            lambda q_, r_, k_, v_, sk_, sv_, wk_, wv_, dk_, dv_, qs_, rs_, p_: attn_prologue_aligned_pallas(
                q_, r_, k_, v_, sk_, sv_, wk_, wv_, dk_, dv_, qs_, rs_, p_, has_tau=True
            ),
            (
                s((b, 12, 128), jnp.bfloat16), s((b, 12, 16), jnp.bfloat16),
                s((b, 2, 128), jnp.bfloat16), s((b, 2, 128), jnp.bfloat16),
                s((3, b, 2, 128), jnp.bfloat16), s((3, b, 2, 128), jnp.bfloat16),
                s((8, 128), jnp.float32), s((8, 128), jnp.float32),
                s((b, 2, 4), jnp.float32), s((b, 2, 4), jnp.float32),
                s((16, 128), jnp.float32), s((16, 16), jnp.float32),
                s((b,), jnp.int32),
            ),
            target="v5p",
        )
        print(f"\n[AttnPrologue Aligned global] {res.summary()} | {aot_aligned.summary()}")
        assert aot_aligned.generated_code_bytes > 0


# ---------------------------------------------------------------------------
# 2. Multi-layer 6-layer & 12-layer Full-Model Interpret Parity + Taps + Softcap
# ---------------------------------------------------------------------------
def test_default_48layer_config_matches_inkling2_small_spec():
    """Confirm 48L defaults match config.json, GLOBAL_LAYER_IDS, and DSPARK_TARGET_LAYER_IDS."""
    cfg = Inkling2ModelConfig()
    assert cfg.num_layers == NUM_LAYERS == 48
    assert cfg.hidden_size == 4608
    assert cfg.intermediate_size == 2304
    assert cfg.q_heads_per_chip == 12
    assert cfg.kv_heads_per_chip == 2
    assert cfg.experts_per_chip == 96
    assert cfg.vocab_per_chip == 50256
    assert cfg.vocab_pad_per_chip == 50304
    assert cfg.final_logit_softcapping == 30.0
    assert cfg.resolved_global_layer_ids == GLOBAL_LAYER_IDS == (5, 11, 17, 23, 29, 35, 41, 47)
    assert cfg.resolved_target_layer_ids == DSPARK_TARGET_LAYER_IDS == (5, 11, 17, 23, 29, 35, 41, 48)
    assert default_global_layer_ids(12) == (5, 11)
    assert default_target_layer_ids(12) == (5, 12)
    assert default_global_layer_ids(6) == (5,)
    assert default_target_layer_ids(6) == (6,)


@pytest.mark.parametrize(
    "num_layers,global_kv_mode",
    [
        (6, "int8_splitk"),
        (6, "adaptive_fwht_int4"),
        (6, "adaptive_k8v4"),
        (12, "int8_splitk"),
        (12, "adaptive_fwht_int4"),
    ],
    ids=[
        "6L_int8_splitk",
        "6L_adaptive_fwht_int4",
        "6L_adaptive_k8v4",
        "12L_int8_splitk",
        "12L_adaptive_fwht_int4",
    ],
)
def test_full_model_multilayer_interpret_parity_taps_and_softcap(
    num_layers: int,
    global_kv_mode: str,
):
    """End-to-end 6L & 12L full-model parity crossing Block AttnRes commits & global layers 5, 11."""
    # Non-128-aligned vocab_per_chip=200 (padded to 256) mirrors exact 50256 -> 50304 TP=4 LM head!
    cfg = Inkling2ModelConfig(
        hidden_size=512,
        intermediate_size=256,
        num_layers=num_layers,
        num_q_heads=Q_HEADS_PER_CHIP * 4,       # 48 total -> 12/chip (exact GQA=6!)
        num_kv_heads=KV_HEADS_PER_CHIP * 4,     # 8 total  -> 2/chip
        n_routed_experts=16,                    # 4 local experts/chip
        num_experts_per_tok=4,
        vocab_size=800,                         # 200/chip -> padded to 256 in INT8 LM head!
        tp_size=4,
        global_kv_mode=global_kv_mode,
        # Capture explicit block-end global taps + final norm output
        target_layer_ids=(5, num_layers) if num_layers == 6 else (5, 11, num_layers),
    )
    # Crosses: short (<1024, near-only), >1024 (active near+far Split-K), >1152 (SWA ring wrap!)
    seq_lens = [64, 1285]
    b_sz = len(seq_lens)
    max_pages = 12  # 1,536 tokens -> exercises near+far merge & SWA ring modulo wrap

    seed = 700 + num_layers * 13 + GLOBAL_KV_MODES_IDX[global_kv_mode]
    weights = make_random_model_weights(cfg, use_aligned_prologue=True, seed=seed)
    state = make_random_model_state(cfg, seq_lens, max_pages=max_pages, seed=seed + 50)
    token_ids = jnp.asarray([17, 193], dtype=jnp.int32)

    model = Inkling2Model(cfg)
    ref_fn = functools.partial(
        model.decode_ref,
        ep_rank=1,
        vocab_offset=0,
        moe_num_slots=cfg.experts_per_chip,
        num_splits=2,
        return_taps=True,
    )
    pal_fn = functools.partial(
        model.decode_pallas,
        ep_rank=1,
        vocab_offset=0,
        moe_num_slots=cfg.experts_per_chip,
        num_splits=2,
        return_taps=True,
    )

    # Run pure-JAX ref and ONE Pallas TPU interpret pass (detect_races=True, OOB=raise)
    ref_out = ref_fn(token_ids, weights, state)

    from jax.experimental.pallas import tpu as pltpu

    try:
        with pltpu.force_tpu_interpret_mode(
            pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        ):
            pal_out = pal_fn(token_ids, weights, state)
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    logits_diff = float(jnp.max(jnp.abs(pal_out.logits - ref_out.logits)))
    logits_cos = _cosine_similarity(np.asarray(pal_out.logits), np.asarray(ref_out.logits))
    assert pal_out.taps is not None and ref_out.taps is not None
    taps_diff = float(
        jnp.max(jnp.abs(pal_out.taps.astype(jnp.float32) - ref_out.taps.astype(jnp.float32)))
    )
    taps_cos = _cosine_similarity(
        np.asarray(pal_out.taps, dtype=np.float32),
        np.asarray(ref_out.taps, dtype=np.float32),
    )

    # Verify every layer's dequantized KV cache & all 4 rolling sconv states in floating-point space
    max_kv_deq_diff = 0.0
    max_sconv_diff = 0.0
    for l_idx, (ps, rs) in enumerate(zip(pal_out.state.layers, ref_out.state.layers)):
        pk, pv = dequantize_kv_int8(ps.k_cache_i8, ps.k_scales, ps.v_cache_i8, ps.v_scales)
        rk, rv = dequantize_kv_int8(rs.k_cache_i8, rs.k_scales, rs.v_cache_i8, rs.v_scales)
        max_kv_deq_diff = max(
            max_kv_deq_diff,
            float(jnp.max(jnp.abs(pk - rk))),
            float(jnp.max(jnp.abs(pv - rv))),
        )
        for p_cs, r_cs in (
            (ps.conv_state_k, rs.conv_state_k),
            (ps.conv_state_v, rs.conv_state_v),
            (ps.attn_sconv_state, rs.attn_sconv_state),
            (ps.mlp_sconv_state, rs.mlp_sconv_state),
        ):
            max_sconv_diff = max(
                max_sconv_diff,
                float(jnp.max(jnp.abs(p_cs.astype(jnp.float32) - r_cs.astype(jnp.float32)))),
            )
        assert bool(jnp.array_equal(ps.block_tables, rs.block_tables)), f"layer {l_idx} block_tables"
        assert bool(jnp.array_equal(ps.seq_lens, rs.seq_lens)), f"layer {l_idx} seq_lens"
        if ps.k_far_i4 is not None:
            assert bool(jnp.array_equal(ps.k_far_i4, rs.k_far_i4))
        if ps.v_far_i4 is not None:
            assert bool(jnp.array_equal(ps.v_far_i4, rs.v_far_i4))

    print(
        f"\n[FullModel {num_layers:2d}L {global_kv_mode:<18s}] PASS | "
        f"logits max_abs={logits_diff:.3e} cos={logits_cos:.6f} | "
        f"taps {pal_out.taps.shape} max_abs={taps_diff:.3e} cos={taps_cos:.6f} | "
        f"kv_deq max_abs={max_kv_deq_diff:.3e} | sconv max_abs={max_sconv_diff:.3e}"
    )

    # Shape, dtype, softcap, parity & DSpark mix_rmsnorm handoff assertions
    assert pal_out.logits.shape == (b_sz, cfg.vocab_per_chip)
    assert pal_out.logits.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(pal_out.logits))) <= FINAL_LOGIT_SOFTCAPPING + 1e-5
    assert pal_out.taps.shape == (b_sz, len(cfg.resolved_target_layer_ids), cfg.hidden_size)
    assert pal_out.taps.dtype == jnp.bfloat16
    assert logits_diff < 8e-2, f"High logits max_abs: {logits_diff}"
    assert logits_cos > 0.9998, f"Low logits cosine: {logits_cos}"
    assert taps_diff < 8e-2, f"High taps max_abs: {taps_diff}"
    assert taps_cos > 0.9998, f"Low taps cosine: {taps_cos}"
    assert max_kv_deq_diff < 8e-2, f"High dequantized KV diff: {max_kv_deq_diff}"
    assert max_sconv_diff < 8e-2, f"High sconv state diff: {max_sconv_diff}"

    # Verify taps plug directly into DSpark's `mix_rmsnorm`
    n_taps = pal_out.taps.shape[1]
    alpha = jax.nn.softmax(jnp.linspace(-0.5, 0.5, n_taps, dtype=jnp.float32))
    dflare_w = jnp.ones((cfg.hidden_size,), dtype=jnp.bfloat16)
    mixed = mix_rmsnorm(pal_out.taps, alpha, dflare_w)
    assert mixed.shape == (b_sz, cfg.hidden_size)
    assert mixed.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(mixed)))


GLOBAL_KV_MODES_IDX = {
    "int8_splitk": 0,
    "adaptive_fwht_int4": 1,
    "adaptive_k8v4": 2,
}


def test_final_logit_softcapping_exact_saturation():
    """Verify `final_logit_softcapping=30.0 * tanh(logits / 30.0)` clips huge pre-cap logits."""
    cfg = Inkling2ModelConfig(
        hidden_size=512,
        intermediate_size=256,
        num_layers=1,
        num_q_heads=Q_HEADS_PER_CHIP,
        num_kv_heads=KV_HEADS_PER_CHIP,
        n_routed_experts=8,
        num_experts_per_tok=4,
        vocab_size=128,
        tp_size=1,
        global_layer_ids=(),
        final_logit_softcapping=30.0,
    )
    weights = make_random_model_weights(cfg, seed=909)
    # Amplify LM-head scales by 200x so uncapped logits reach ~+/-1000
    huge_lm = weights.lm_head_int8._replace(scales=weights.lm_head_int8.scales * jnp.float32(200.0))
    weights_huge = weights._replace(lm_head_int8=huge_lm)
    state = make_random_model_state(cfg, [32, 64], seed=910)
    toks = jnp.array([3, 41], dtype=jnp.int32)

    cfg_uncapped = Inkling2ModelConfig(**{**cfg.__dict__, "final_logit_softcapping": 0.0})
    uncapped = inkling2_model_decode_ref(toks, weights_huge, state, config=cfg_uncapped).logits
    capped = inkling2_model_decode_ref(toks, weights_huge, state, config=cfg).logits

    assert float(jnp.max(jnp.abs(uncapped))) > 100.0
    expected = jnp.float32(30.0) * jnp.tanh(uncapped / jnp.float32(30.0))
    np.testing.assert_allclose(np.asarray(capped), np.asarray(expected), rtol=1e-5, atol=1e-5)
    assert float(jnp.max(jnp.abs(capped))) <= 30.0 + 1e-6


# ---------------------------------------------------------------------------
# 3. 4-Chip Virtual TPU v5p:2x2x1 `shard_map` AOT Verification
# ---------------------------------------------------------------------------
def test_v5p4_sharded_decode_step_4chip_aot():
    """Real 4-chip TPU `v5p:2x2x1` Mosaic/XLA AOT compile of `make_v5p4_sharded_decode_step`."""
    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="v5p:2x2x1",
        chips_per_host_bounds=(2, 2, 1),
        num_slices=1,
    )
    mesh = Mesh(np.asarray(topo.devices[:4]), ("tp",))

    # Full production dimensions (D=4608, I=2304, 48Q/8KV, 384E, V=201024) on 6 layers (1 full block!)
    cfg = Inkling2ModelConfig(
        num_layers=6,
        global_kv_mode="int8_splitk",
    )
    b_sz = 16
    w_global = make_abstract_model_weights(cfg, use_aligned_prologue=True, tp_scale_sharded=4)
    s_global = make_abstract_model_state(
        cfg, batch_size=b_sz, max_pages=2560, tp_scale_sharded=4
    )
    toks_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)

    sharded_step = make_v5p4_sharded_decode_step(
        mesh,
        cfg,
        w_global,
        s_global,
        axis_name="tp",
        use_pallas=True,
        return_taps=True,
        moe_num_slots=NUM_EXPERTS_PER_TOK,
        gather_logits=True,
    )

    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        compiled = (
            jax.jit(sharded_step)
            .trace(toks_s, w_global, s_global)
            .lower(lowering_platforms=("tpu",))
            .compile()
        )
    mem = compiled.memory_analysis()
    print(
        f"\n[4-Chip TPU v5p-8 (v5p:2x2x1) 6L Full-Scale Sharded Decode AOT (B=16, 291K, TP=4/EP=4)] "
        f"code={mem.generated_code_size_in_bytes} B, temp={mem.temp_size_in_bytes} B, "
        f"args={mem.argument_size_in_bytes} B, out={mem.output_size_in_bytes} B"
    )
    assert mem.generated_code_size_in_bytes > 0


# ---------------------------------------------------------------------------
# 4. Full-Scale 291K v2 Compressed Layer AOT vs v1 + 48-Layer 291K Roofline
# ---------------------------------------------------------------------------
def test_full_scale_v2_vs_v1_291k_v5p_aot_and_roofline():
    """Full-scale TPU v5p AOT (D=4608, I=2304, 12Q/2KV, 96E, 8 slots, B=16, max_pages=2560 -> 291K)."""
    b_sz = 16
    n_stack = MAX_ATTN_RES_STACK  # 8 completed blocks (worst-case layers 42..47)
    max_pages = 2560              # 2560 * 128 = 327,680 tokens (>= 291K!)

    stack_s = jax.ShapeDtypeStruct((n_stack, b_sz, HIDDEN_SIZE), jnp.bfloat16)
    last_s = jax.ShapeDtypeStruct((b_sz, HIDDEN_SIZE), jnp.bfloat16)

    # --- v1 Baseline (5.0-bpw down + BF16 separate dense + BF16 KV @ 2560 pages) ---
    v1_local_w = make_abstract_v1_layer_weights(is_local=True)
    v1_local_s = make_abstract_v1_layer_state(
        batch_size=b_sz, max_pages=max_pages, num_pages=b_sz * max_pages
    )
    v1_local_aot = check_aot(
        functools.partial(
            inkling2_v1_decode_layer_pallas,
            layer_idx=1,
            is_local=True,
            ep_rank=0,
            moe_num_slots=NUM_EXPERTS_PER_TOK,
        ),
        (stack_s, last_s, v1_local_w, v1_local_s),
        target="v5p",
    )

    v1_global_w = make_abstract_v1_layer_weights(is_local=False)
    v1_global_s = make_abstract_v1_layer_state(
        batch_size=b_sz, max_pages=max_pages, num_pages=b_sz * max_pages
    )
    v1_global_aot = check_aot(
        functools.partial(
            inkling2_v1_decode_layer_pallas,
            layer_idx=5,
            is_local=False,
            ep_rank=0,
            moe_num_slots=NUM_EXPERTS_PER_TOK,
        ),
        (stack_s, last_s, v1_global_w, v1_global_s),
        target="v5p",
    )

    # --- v2 Compressed Local SWA Ring (4.5-bpw down + INT8 Mega-GEMM + O(1) 9-page INT8 ring!) ---
    v2_local_w = make_abstract_v2_layer_weights(is_local=True, use_aligned_prologue=True)
    v2_local_s = make_abstract_v2_layer_state(batch_size=b_sz, is_local=True)
    v2_local_aot = check_aot(
        functools.partial(
            inkling2_v2_decode_layer_pallas,
            layer_idx=1,
            is_local=True,
            ep_rank=0,
            moe_num_slots=NUM_EXPERTS_PER_TOK,
        ),
        (stack_s, last_s, v2_local_w, v2_local_s),
        target="v5p",
    )

    # --- v2 Compressed Global `int8_splitk` (max_pages=2560 -> 291K!) ---
    v2_global_w = make_abstract_v2_layer_weights(is_local=False, use_aligned_prologue=True)
    v2_glob_i8_s = make_abstract_v2_layer_state(
        batch_size=b_sz, is_local=False, global_kv_mode="int8_splitk", max_pages=max_pages
    )
    v2_glob_i8_aot = check_aot(
        functools.partial(
            inkling2_v2_decode_layer_pallas,
            layer_idx=5,
            is_local=False,
            global_kv_mode="int8_splitk",
            ep_rank=0,
            moe_num_slots=NUM_EXPERTS_PER_TOK,
        ),
        (stack_s, last_s, v2_global_w, v2_glob_i8_s),
        target="v5p",
    )

    # --- v2 Compressed Global `adaptive_fwht_int4` (max_pages=2560 -> 291K!) ---
    v2_glob_i4_s = make_abstract_v2_layer_state(
        batch_size=b_sz, is_local=False, global_kv_mode="adaptive_fwht_int4", max_pages=max_pages
    )
    v2_glob_i4_aot = check_aot(
        functools.partial(
            inkling2_v2_decode_layer_pallas,
            layer_idx=5,
            is_local=False,
            global_kv_mode="adaptive_fwht_int4",
            ep_rank=0,
            moe_num_slots=NUM_EXPERTS_PER_TOK,
        ),
        (stack_s, last_s, v2_global_w, v2_glob_i4_s),
        target="v5p",
    )

    rows = [
        ("v1 LOCAL  (BF16/5.0b, 2560p)", v1_local_aot, v1_local_aot),
        ("v2 LOCAL  (SWA-Ring 9p/4.5b)", v2_local_aot, v1_local_aot),
        ("v1 GLOBAL (BF16/5.0b, 2560p)", v1_global_aot, v1_global_aot),
        ("v2 GLOBAL (int8_splitk, 291K)", v2_glob_i8_aot, v1_global_aot),
        ("v2 GLOBAL (adapt_fwht_int4)", v2_glob_i4_aot, v1_global_aot),
    ]
    print("\n=== Full-Scale Single-Layer TPU v5p AOT Comparison (D=4608, I=2304, 12Q/2KV, 96E, 8 slots, B=16, 291K) ===")
    print(f"  {'Variant':<30s} | {'Code (KiB)':>10s} | {'Temp (MiB)':>10s} | {'Args (GiB)':>10s} | {'Args Saving':>11s}")
    print("  " + "-" * 83)
    for name, aot, ref_aot in rows:
        saving = ref_aot.argument_bytes / max(aot.argument_bytes, 1)
        print(
            f"  {name:<30s} | {aot.generated_code_bytes / 1024:10.1f} | "
            f"{aot.temp_bytes / (1024**2):10.2f} | {aot.argument_bytes / (1024**3):10.3f} | "
            f"{saving:10.2f}x"
        )
        assert aot.generated_code_bytes > 0

    # Strict compression savings assertions vs v1
    assert v2_local_aot.argument_bytes < v1_local_aot.argument_bytes * 0.40
    assert v2_glob_i8_aot.argument_bytes < v1_global_aot.argument_bytes * 0.72
    assert v2_glob_i4_aot.argument_bytes < v2_glob_i8_aot.argument_bytes * 0.80

    # Full 48-layer + LM-head + ICI 291K roofline table
    report = full_model_291k_v5p8_roofline(ctx_len=291_000, batch_sizes=(1, 4, 16, 32))
    print("\n" + report.summary())

    # Sanity checks on roofline physics
    for row in report.rows:
        assert row.v2_int8.launches_saved_vs_v1 == 240
        assert row.v2_int8.speedup_vs_v1 > 1.35
        assert row.v2_k8v4.speedup_vs_v1 > row.v2_int8.speedup_vs_v1
        assert row.v2_fwht_int4.speedup_vs_v1 > row.v2_k8v4.speedup_vs_v1
        assert row.v2_fwht_int4.max_concurrent_sessions >= 40
    # At B=16 and B=32 @ 291K, v2 Adaptive FWHT-INT4 achieves ~1.89-1.97x speedup vs v1 & fits in HBM3!
    row_b16 = next(r for r in report.rows if r.batch_size == 16)
    row_b32 = next(r for r in report.rows if r.batch_size == 32)
    assert not row_b16.v1_bf16.fits_batch_in_hbm3
    assert row_b16.v2_int8.fits_batch_in_hbm3
    assert row_b16.v2_k8v4.fits_batch_in_hbm3
    assert row_b16.v2_fwht_int4.fits_batch_in_hbm3
    assert row_b16.v2_fwht_int4.speedup_vs_v1 > 1.85
    assert row_b32.v2_fwht_int4.fits_batch_in_hbm3
    assert row_b32.v2_fwht_int4.speedup_vs_v1 > 1.95
