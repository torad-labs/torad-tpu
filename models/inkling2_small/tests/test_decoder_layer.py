"""Tests for Inkling 2 Small static layer_sconv + end-to-end single-layer decode harness on TPU v5p:
  1. `layer_sconv_decode_pallas` interpret parity (B=1, 7, 16, with/without residual, pos=0,1,2,100),
     5-step rolling conv_state check, and full `v5p` AOT compile (B=32, D=4608, asserting temp_bytes == 0).
  2. Exact Inkling 2 MoE router math + EP=4 4-chip sharded sum == unsharded dense reference.
  3. End-to-end single-layer parity (`inkling2_decode_layer_pallas` vs `inkling2_decode_layer_ref`,
     `detect_races=True`, `out_of_bounds_reads="raise"`) for:
       - Sliding-window layers (`is_local=True`: layer 0, mid-block layer 1, block-commit layer 6)
       - Global layer (`is_local=False`, layer 5, `seq_lens` crossing both 1024 and 8192!)
  4. Full-scale Inkling 2 Small per-chip TPU `v5p` AOT compile (`D=4608, I=2304, 12Q/2KV,
     96 experts/chip, 8 active slots, B=16, N_STACK=8`) for local & global layers +
     48-layer `v5p-8` latency & tok/s roofline budget.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.decoder_layer import (
    format_v5p8_roofline_summary,
    inkling2_decode_layer_pallas,
    inkling2_decode_layer_ref,
    inkling2_moe_route,
    layer_roofline_budget,
    make_abstract_layer_state,
    make_abstract_layer_weights,
    make_random_layer_state,
    make_random_layer_weights,
    pack_local_moe_slots,
)
from models.inkling2_small.kernels.layer_sconv import layer_sconv_decode_pallas
from models.inkling2_small.ref.block_attn_res import MAX_ATTN_RES_STACK
from models.inkling2_small.ref.layer_sconv import (
    get_inputs as get_layer_sconv_inputs,
    layer_sconv_decode_ref,
)
from models.inkling2_small.ref.moe_3bit_gate_up_situ import moe_3bit_gate_up_situ_ref
from models.inkling2_small.ref.moe_4bit_down import moe_4bit_down_ref
from models.inkling2_small.spec import (
    EXPERTS_PER_CHIP,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    Q_HEADS_PER_CHIP,
    ROUTE_SCALE,
    SCONV_KERNEL_SIZE,
)


# ---------------------------------------------------------------------------
# 1. Static layer_sconv kernel tests (interpret parity + v5p AOT temp == 0)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("batch_size", [1, 7, 16])
@pytest.mark.parametrize("has_residual", [False, True])
def test_layer_sconv_interpret_parity(batch_size: int, has_residual: bool):
    """Exact parity under Pallas TPU interpret mode (detect_races=True) incl. pos=0,1,2,100."""
    x, conv_state, weight, _, residual = get_layer_sconv_inputs(
        batch_size=batch_size,
        hidden_size=512,
        w=SCONV_KERNEL_SIZE,
        seed=batch_size * 13 + int(has_residual),
    )
    # Explicitly test pos=0, 1, 2 (masked taps with non-zero conv_state) and pos=100 (full history)
    edge_pos = jnp.array([0, 1, 2, 100, 3, 50, 1024], dtype=jnp.int32)
    positions = edge_pos[jnp.arange(batch_size) % edge_pos.shape[0]]

    def _ref(x_, cs_, w_, pos_, res_):
        return layer_sconv_decode_ref(
            x_, cs_, w_, pos_, residual=res_ if has_residual else None
        )

    def _pallas(x_, cs_, w_, pos_, res_):
        return layer_sconv_decode_pallas(
            x_, cs_, w_, pos_, residual=res_ if has_residual else None
        )

    res = check_interpret(
        _pallas,
        _ref,
        (x, conv_state, weight, positions, residual),
        atol=1e-2,
        rtol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    print(f"\n[LayerSconv B={batch_size} res={has_residual}] {res.summary()}")
    assert res.passed, res.summary()


def test_layer_sconv_multistep_rolling_state():
    """Verify 5 consecutive decode steps from pos=0 update conv_state bit-identically."""
    b_sz = 4
    x0, cs0, weight, _, residual = get_layer_sconv_inputs(
        batch_size=b_sz, hidden_size=512, seed=77
    )
    cs_ref = cs0
    cs_pal = cs0

    for step in range(5):
        pos = jnp.full((b_sz,), step, dtype=jnp.int32)
        x_step = (x0.astype(jnp.float32) + jnp.float32(0.15 * step)).astype(jnp.bfloat16)

        def _ref(x_, cs_):
            return layer_sconv_decode_ref(x_, cs_, weight, pos, residual=residual)

        def _pal(x_, cs_):
            return layer_sconv_decode_pallas(x_, cs_, weight, pos, residual=residual)

        res = check_interpret(
            _pal, _ref, (x_step, cs_ref), atol=1e-2, rtol=1e-2, detect_races=True
        )
        assert res.passed, f"Step {step} failed: {res.summary()}"
        _, cs_ref = _ref(x_step, cs_ref)
        with pltpu.force_tpu_interpret_mode():
            _, cs_pal = _pal(x_step, cs_pal)
        pltpu.reset_tpu_interpret_mode_state()

    assert jnp.array_equal(cs_ref, cs_pal)


@pytest.mark.parametrize("has_residual", [False, True], ids=["no_res", "fused_res"])
def test_layer_sconv_v5p_aot_zero_temp(has_residual: bool):
    """Full Inkling 2 Small shape (B=32, D=4608, W=4) v5p AOT compile with temp_bytes == 0."""
    b_sz = 32
    d = HIDDEN_SIZE
    w = SCONV_KERNEL_SIZE

    shapes = (
        jax.ShapeDtypeStruct((b_sz, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((w - 1, b_sz, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((w, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz,), jnp.int32),
        jax.ShapeDtypeStruct((b_sz, d), jnp.bfloat16),
    )

    def _kernel(x_, cs_, w_, pos_, res_):
        return layer_sconv_decode_pallas(
            x_, cs_, w_, pos_, residual=res_ if has_residual else None
        )

    aot = check_aot(_kernel, shapes, target="v5p")
    print(f"\n[LayerSconv v5p AOT res={has_residual}] {aot.summary()}")
    assert aot.generated_code_bytes > 0
    assert aot.temp_bytes == 0, f"Expected temp_bytes == 0, got {aot.temp_bytes}"

    # HBM3 bytes: x + cs(3) + w + [res] + out + new_cs(3) + pos
    n_bd = 9 if has_residual else 8
    hbm_bytes = (n_bd * b_sz * d + w * d) * 2 + b_sz * 4
    flops = b_sz * d * (2 * w + (4 if has_residual else 3))
    roof = roofline_report(flops, hbm_bytes, target="v5p")
    print(f"[LayerSconv roofline B=32, D=4608, res={has_residual}] {roof.summary()}")


# ---------------------------------------------------------------------------
# 2. Exact Inkling 2 MoE Router + EP=4 sharding equivalence
# ---------------------------------------------------------------------------
def test_moe_router_and_ep4_sharding_exact():
    """Verify bias-assisted sigmoid top-k + unbiased log-sigmoid renorm + EP=4 exact sum."""
    rng = np.random.default_rng(11)
    b_sz, d, inter = 6, 512, 256
    e_total = 16
    ep_size = 4
    e_local = e_total // ep_size
    top_k = 4

    x = jnp.asarray(rng.normal(0.0, 0.5, size=(b_sz, d)), dtype=jnp.bfloat16)
    router_w = jnp.asarray(rng.normal(0.0, 0.08, size=(d, e_total)), dtype=jnp.bfloat16)
    # Large bias so selection genuinely differs from raw logits
    router_bias = jnp.asarray(rng.normal(0.0, 0.5, size=(e_total,)), dtype=jnp.float32)

    top_ids, top_weights = inkling2_moe_route(
        x, router_w, router_bias, top_k=top_k, route_scale=ROUTE_SCALE
    )
    # Renormalized weights must sum exactly to ROUTE_SCALE (8.0) per token
    np.testing.assert_allclose(
        np.asarray(jnp.sum(top_weights, axis=-1)), ROUTE_SCALE, rtol=1e-5, atol=1e-5
    )

    # Independent check against explicit sigmoid / sum(sigmoid) * route_scale
    logits_np = np.asarray(jnp.dot(x, router_w, preferred_element_type=jnp.float32))
    sig_np = 1.0 / (1.0 + np.exp(-logits_np))
    sel_np = sig_np + np.asarray(router_bias)[None, :]
    exp_ids = np.argsort(-sel_np, axis=-1)[:, :top_k]
    exp_sig = np.take_along_axis(sig_np, exp_ids, axis=-1)
    exp_w = (exp_sig / np.sum(exp_sig, axis=-1, keepdims=True)) * ROUTE_SCALE
    np.testing.assert_array_equal(np.asarray(top_ids), exp_ids)
    np.testing.assert_allclose(np.asarray(top_weights), exp_w, rtol=1e-5, atol=1e-5)

    # Full unsharded weights vs EP=4 sharded sum
    w_full = make_random_layer_weights(
        hidden_size=d, intermediate_size=inter, h_q=12, h_kv=2,
        e_total=e_total, e_local=e_total, is_local=True, seed=22,
    )
    sx_full, eids_full, sw_full = pack_local_moe_slots(
        x, top_ids, top_weights, e_local=e_total, ep_rank=0, num_slots=e_total
    )
    h_full = moe_3bit_gate_up_situ_ref(
        sx_full,
        w_full.gate_3bit.lo2, w_full.gate_3bit.hi1, w_full.gate_3bit.scales,
        w_full.up_3bit.lo2, w_full.up_3bit.hi1, w_full.up_3bit.scales,
        eids_full,
    )
    y_full = jnp.sum(
        moe_4bit_down_ref(
            h_full, w_full.down_4bit.q4, w_full.down_4bit.scales, eids_full, sw_full
        )[:, :b_sz, :].astype(jnp.float32),
        axis=0,
    ).astype(jnp.bfloat16)

    ep_sum = jnp.zeros((b_sz, d), dtype=jnp.float32)
    for rank in range(ep_size):
        sl = slice(rank * e_local, (rank + 1) * e_local)
        sx_r, eids_r, sw_r = pack_local_moe_slots(
            x, top_ids, top_weights, e_local=e_local, ep_rank=rank, num_slots=e_local
        )
        h_r = moe_3bit_gate_up_situ_ref(
            sx_r,
            w_full.gate_3bit.lo2[sl], w_full.gate_3bit.hi1[sl], w_full.gate_3bit.scales[sl],
            w_full.up_3bit.lo2[sl], w_full.up_3bit.hi1[sl], w_full.up_3bit.scales[sl],
            eids_r,
        )
        y_r = jnp.sum(
            moe_4bit_down_ref(
                h_r, w_full.down_4bit.q4[sl], w_full.down_4bit.scales[sl], eids_r, sw_r
            )[:, :b_sz, :].astype(jnp.float32),
            axis=0,
        ).astype(jnp.bfloat16)
        ep_sum = ep_sum + y_r.astype(jnp.float32)

    np.testing.assert_allclose(
        np.asarray(ep_sum.astype(jnp.bfloat16), dtype=np.float32),
        np.asarray(y_full, dtype=np.float32),
        rtol=1.5e-2,
        atol=1.5e-2,
    )


# ---------------------------------------------------------------------------
# 3. End-to-end single-layer parity tests (local & global under interpret mode)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "layer_idx,n_stack",
    [
        (0, 0),  # First layer: N_STACK=0 -> commits initial block to N_STACK=1
        (1, 2),  # Mid-block local layer: N_STACK=2 -> N_STACK=2, fused residual into last
        (6, 1),  # 6-layer block boundary: N_STACK=1 -> commits last onto stack (N_STACK=2)
    ],
    ids=["layer0_init", "layer1_midblock", "layer6_block_commit"],
)
def test_decoder_layer_local_interpret_parity(layer_idx: int, n_stack: int):
    """End-to-end sliding-window layer parity (`detect_races=True`, `OOB=raise`)."""
    d, inter = 512, 256
    h_q, h_kv = Q_HEADS_PER_CHIP, KV_HEADS_PER_CHIP  # real 12Q / 2KV GQA 6:1
    e_total, e_local = 32, 8
    # Exercises pos=0, pos=1 (partial conv history), exact 128 boundary, and >1024 window cutoff
    seq_lens = [1, 2, 128, 1025]
    b_sz = len(seq_lens)

    rng = np.random.default_rng(100 + layer_idx)
    stack = jnp.asarray(rng.normal(0.0, 0.5, size=(n_stack, b_sz, d)), dtype=jnp.bfloat16)
    last = jnp.asarray(rng.normal(0.0, 0.5, size=(b_sz, d)), dtype=jnp.bfloat16)
    weights = make_random_layer_weights(
        hidden_size=d, intermediate_size=inter, h_q=h_q, h_kv=h_kv,
        e_total=e_total, e_local=e_local, is_local=True, seed=200 + layer_idx,
    )
    state = make_random_layer_state(
        seq_lens, hidden_size=d, h_kv=h_kv, max_pages=10, seed=300 + layer_idx
    )

    ref_fn = functools.partial(
        inkling2_decode_layer_ref, layer_idx=layer_idx, is_local=True, ep_rank=1
    )
    pal_fn = functools.partial(
        inkling2_decode_layer_pallas, layer_idx=layer_idx, is_local=True, ep_rank=1
    )

    res = check_interpret(
        pal_fn,
        ref_fn,
        (stack, last, weights, state),
        atol=2.5e-2,
        rtol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    print(f"\n[DecoderLayer LOCAL layer_idx={layer_idx} n_stack={n_stack}] {res.summary()}")
    assert res.passed, res.summary()

    # Verify block commit semantics on stack depth
    new_stack, new_last, new_state = ref_fn(stack, last, weights, state)
    expected_stack = n_stack + (1 if layer_idx % 6 == 0 else 0)
    assert new_stack.shape == (expected_stack, b_sz, d)
    assert new_last.shape == (b_sz, d)
    assert new_state.k_cache.shape == state.k_cache.shape


def test_decoder_layer_global_interpret_parity_crossing_1024_and_8192():
    """End-to-end global layer (`is_local=False`, layer 5) crossing seq_len 1024 & 8192."""
    d, inter = 512, 256
    h_q, h_kv = Q_HEADS_PER_CHIP, KV_HEADS_PER_CHIP  # real 12Q / 2KV GQA 6:1
    e_total, e_local = 32, 8
    # Sequence 0: short (<1024, no far keys, tau=1.0)
    # Sequence 1: crosses 1024 (active near+far LSE merge, tau=1.0)
    # Sequence 2: crosses 8192 (active near+far LSE merge AND active log-scaling tau > 1.0!)
    seq_lens = [64, 1025, 8193]
    b_sz = len(seq_lens)
    n_stack = 2

    rng = np.random.default_rng(505)
    stack = jnp.asarray(rng.normal(0.0, 0.5, size=(n_stack, b_sz, d)), dtype=jnp.bfloat16)
    last = jnp.asarray(rng.normal(0.0, 0.5, size=(b_sz, d)), dtype=jnp.bfloat16)
    weights = make_random_layer_weights(
        hidden_size=d, intermediate_size=inter, h_q=h_q, h_kv=h_kv,
        e_total=e_total, e_local=e_local, is_local=False, seed=506,
    )
    state = make_random_layer_state(
        seq_lens, hidden_size=d, h_kv=h_kv, max_pages=65, seed=507
    )

    ref_fn = functools.partial(
        inkling2_decode_layer_ref, layer_idx=5, is_local=False, ep_rank=2
    )
    pal_fn = functools.partial(
        inkling2_decode_layer_pallas, layer_idx=5, is_local=False, ep_rank=2
    )

    res = check_interpret(
        pal_fn,
        ref_fn,
        (stack, last, weights, state),
        atol=2.5e-2,
        rtol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    print(f"\n[DecoderLayer GLOBAL layer_idx=5 seq_lens={seq_lens}] {res.summary()}")
    assert res.passed, res.summary()


# ---------------------------------------------------------------------------
# 4. Full-scale Inkling 2 Small per-chip TPU v5p AOT compile + 48-layer roofline
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "layer_idx,is_local",
    [(1, True), (5, False)],
    ids=["local_swa_layer", "global_full_layer"],
)
def test_decoder_layer_full_scale_v5p_aot_and_roofline(layer_idx: int, is_local: bool):
    """Full-scale per-chip TPU v5p AOT compile (D=4608, I=2304, 12Q/2KV, 96 exp, 8 slots, B=16)."""
    b_sz = 16
    n_stack = MAX_ATTN_RES_STACK  # 8 completed blocks (worst-case layer 43..47)
    max_pages = 16                # 2048-token paged KV table for AOT compile

    stack_s = jax.ShapeDtypeStruct((n_stack, b_sz, HIDDEN_SIZE), jnp.bfloat16)
    last_s = jax.ShapeDtypeStruct((b_sz, HIDDEN_SIZE), jnp.bfloat16)
    weights_s = make_abstract_layer_weights(
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        h_q=Q_HEADS_PER_CHIP,
        h_kv=KV_HEADS_PER_CHIP,
        e_total=N_ROUTED_EXPERTS,
        e_local=EXPERTS_PER_CHIP,
        is_local=is_local,
    )
    state_s = make_abstract_layer_state(
        batch_size=b_sz,
        hidden_size=HIDDEN_SIZE,
        h_kv=KV_HEADS_PER_CHIP,
        max_pages=max_pages,
        num_pages=b_sz * max_pages,
    )

    layer_fn = functools.partial(
        inkling2_decode_layer_pallas,
        layer_idx=layer_idx,
        is_local=is_local,
        ep_rank=0,
        top_k=NUM_EXPERTS_PER_TOK,
        moe_num_slots=NUM_EXPERTS_PER_TOK,  # 8 active expert slots
    )

    aot = check_aot(layer_fn, (stack_s, last_s, weights_s, state_s), target="v5p")
    kind = "LOCAL" if is_local else "GLOBAL"
    print(f"\n[Full-Scale Inkling2 Small v5p AOT ({kind}, B=16, 96 exp/chip, 8 slots)] {aot.summary()}")
    assert aot.generated_code_bytes > 0

    if not is_local:
        # Print complete 48-layer v5p-8 roofline budget once at the end of AOT suite
        budget_b16 = layer_roofline_budget(batch_size=16, ctx_len=4096)
        assert budget_b16.total_48l_floor_ms > 0.0
        assert budget_b16.tok_s_aggregate_ceiling > 1000.0
        print("\n" + format_v5p8_roofline_summary(ctx_len=4096))
