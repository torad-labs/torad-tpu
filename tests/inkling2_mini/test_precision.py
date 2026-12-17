"""Rounding and reduction boundaries of the Transformers 5.27.1 eager model."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ml_dtypes import bfloat16

from torad_tpu.models.inkling2_mini import inference as mini


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_layernorm_multiplies_in_fp32_before_rounding(dtype):
    # Embeddings arrive in BF16, residual mixes in FP32. Both use BF16 gamma.
    x = jnp.array([[1., 2.]], dtype)
    gamma = jnp.array([1 + 1 / 256, 41 / 32], jnp.float32)
    y = mini._norm(x, gamma)
    assert y.dtype == jnp.bfloat16
    inv_rms = 1 / math.sqrt(2.5 + 1e-6)
    # The first gamma rounds to one. Rounding normalized x before the
    # second gamma would cross a BF16 midpoint in the opposite direction.
    np.testing.assert_array_equal(y, [[bfloat16(inv_rms), bfloat16(2 * inv_rms * 41 / 32)]])


def test_linear_accumulates_before_rounding_and_preserves_fp32():
    x = jnp.ones((1, 3), jnp.bfloat16)
    w = jnp.array([[256, 1, 0], [256, 1, -256]], jnp.bfloat16)
    out = mini._linear(x, w)
    assert out.dtype == jnp.bfloat16
    np.testing.assert_array_equal(out, [[256, 1]])
    full = mini._linear(x.astype(jnp.float32), w.astype(jnp.float32))
    assert full.dtype == jnp.float32
    np.testing.assert_array_equal(full, [[257, 1]])


@pytest.mark.parametrize("width", [2304, 1152])
def test_singleton_and_prefill_projections_preserve_bf16_rounding(width):
    # Even the largest possible partial sum fits in 24 bits. An integer
    # product is therefore an independent oracle for the FP32 accumulation.
    rng = np.random.default_rng(42)
    rows = rng.integers(-63, 64, (32, width), dtype=np.int32)
    weights = rng.integers(-63, 64, (128, width), dtype=np.int32)
    expected = (rows @ weights.T).astype(bfloat16).astype(np.float32)
    x, w = jnp.asarray(rows, jnp.bfloat16), jnp.asarray(weights, jnp.bfloat16)

    @mini._jit
    def project(x, w):
        return mini._linear(x, w).astype(jnp.float32)

    np.testing.assert_array_equal(project(x, w), expected)
    np.testing.assert_array_equal(project(x[:1], w), expected[:1])


@pytest.mark.parametrize("dtype, expected", [(jnp.bfloat16, 1.671875), (jnp.float32, 5 / 3)])
def test_probability_is_rounded_to_value_dtype_before_pv(dtype, expected):
    # Two equal logits and a zero sink: BF16(1/3) * 5 rounds up, BF16(5/3) down.
    q = jnp.zeros((1, 1, 1), dtype)
    k = jnp.zeros((2, 1, 1), dtype)
    v = jnp.array([[[5]], [[0]]], dtype)
    out = mini._attend(q, k, v, q, q[..., 0], jnp.array([[1, 0]]), 2)
    assert out.dtype == dtype
    np.testing.assert_allclose(out.astype(jnp.float32), [[[expected]]], rtol=1e-7)


def test_attention_rounds_qk_and_scaled_score_before_relative_bias():
    # BF16(257) = 256 and BF16(256 / sqrt(2)) = 181, exactly cancelling the bias.
    q = jnp.array([[[256, 1]]], jnp.bfloat16)
    k = v = jnp.ones_like(q)
    profile = jnp.array([[[-181]]], jnp.bfloat16)
    attend = mini._jit(mini._attend)
    out = attend(q, k, v, profile, jnp.zeros((1, 1), q.dtype), jnp.array([[0]]), 1)
    np.testing.assert_array_equal(out, [[[0.5, 0.5]]])


def test_q_scale_rounds_to_model_dtype_before_fp32_clipping_and_log_scale():
    # 1 + 1/256 rounds to 1 as a learned BF16 coefficient. Unlike a
    # coefficient, the position factor is applied at full precision.
    x = jnp.array([[[1, 3]]], jnp.bfloat16)
    scale = jnp.full((1, 2), 1 + 1 / 256, jnp.float32)
    tau = jnp.array([[[1 + 1 / 256]]])
    q = mini._clip(x, 4., scale, tau)
    assert q.dtype == x.dtype
    np.testing.assert_array_equal(q, [[[1, 3.015625]]])

    # Clipping just below the midpoint rounds to one before applying tau.
    clipped = mini._clip(jnp.array([[[2]]], x.dtype), 1 + 1 / 256, scale[:, :1], tau)
    np.testing.assert_array_equal(clipped, [[[1]]])


def test_static_taps_cancel_before_adding_identity():
    x = jnp.ones((1, 1), jnp.bfloat16)
    taps = jnp.array([[[2**26, -(2**26), 0, 0]]], jnp.float32)
    y, _ = mini._convolve(x, jnp.ones((3, 1), x.dtype), taps)
    assert y.dtype == x.dtype
    np.testing.assert_array_equal(y, [[bfloat16(1 / math.sqrt(5))]])


def test_dynamic_taps_are_added_before_multiplying_the_sample():
    x = jnp.array([[3]], jnp.bfloat16)
    static = jnp.array([[1 - 2**24], [0], [0], [0]], jnp.float32)
    dynamic = jnp.array([[[2**24, 0, 0, 0]]], jnp.bfloat16)
    y, _ = mini._convolve(x, jnp.zeros((3, 1), x.dtype), static, dynamic)
    # Tap sum is one; multiplying the terms separately loses a unit in FP32.
    assert y.dtype == x.dtype
    np.testing.assert_array_equal(y, [[2]])


def test_depth_mix_keeps_final_partial_block_and_ignores_unfilled_slots():
    states = jnp.array([[[1]], [[-1]], [[1]]], jnp.bfloat16)
    y = mini._mix(states, jnp.zeros(1), count=1)
    assert y.dtype == jnp.float32
    np.testing.assert_allclose(y, [[[1 / math.sqrt(1 + 1e-6)]]], rtol=1e-7)


def test_controller_rounds_down_projection_but_not_gate_weights():
    x = jnp.ones((1, 2), jnp.float32)
    w = {
        "controllers.k.down_weight": jnp.array([[1, 1 / 256, 0, 0]], jnp.float32),
        "controllers.k.gain_weight": jnp.array([[0.2501], [0.5]]),
        "controllers.k.forget_weight": jnp.array([[0.1251], [0.25]]),
    }
    # The down projection is halfway between adjacent BF16 values and rounds to 1.
    y = mini._control(x, x, w, "k")
    assert y.dtype == jnp.float32
    expected = 1 - np.tanh([0.1251, 0.25]) + np.tanh([0.2501, 0.5])
    np.testing.assert_allclose(y, expected[None], rtol=2e-7)


def test_messages_use_both_normalized_states_and_each_query():
    # Orthogonal states with unequal raw magnitudes. Each query should
    # independently choose its mixture, not inherit the larger raw norm.
    bank = jnp.array([[[3., 0.]], [[0., 4.]]], jnp.bfloat16)
    queries = jnp.array([[0., 0.], [1., 0.], [0., 1.], [-1., 1.]])
    messages = mini._messages(bank, queries)
    lengths = np.array([3., 4.])
    values = lengths / np.sqrt(lengths**2 / 2 + 1e-6)
    mass = np.exp(np.asarray(queries) * values / math.sqrt(2))
    expected = values * mass / mass.sum(axis=1, keepdims=True)
    assert messages.dtype == jnp.float32
    np.testing.assert_allclose(messages[:, 0], expected, rtol=1e-6)


def test_message_controller_is_exact_in_single_and_multi_step_scans():
    rng = np.random.default_rng(73)

    def values(*shape):
        return jnp.asarray(rng.normal(0, 0.125, shape), jnp.float32)

    width, rank = 2304, 64
    w = {
        "controllers.k.down_weight": values(rank, 2 * width).astype(jnp.bfloat16),
        "controllers.k.gain_weight": values(width, rank),
        "controllers.k.forget_weight": values(width, rank),
    }
    x, bank = values(4, width), values(4, 2, width).astype(jnp.bfloat16)
    queries = values(4, width)

    @mini._jit
    def scan(x, bank, queries, w):
        def step(_, inputs):
            token, pair = inputs
            messages = mini._messages(pair[:, None], queries)
            controlled = mini._control(token[None], messages[1], w, "k")
            return None, (messages[:, 0], controlled[0])

        return jax.lax.scan(step, None, (x, bank))[1]

    messages, controlled = scan(x, bank, queries, w)
    assert messages.dtype == jnp.float32
    for i in range(len(x)):
        single, output = scan(x[i:i + 1], bank[i:i + 1], queries, w)
        np.testing.assert_array_equal(messages[i], single[0])
        np.testing.assert_array_equal(controlled[i], output[0])


def test_router_preserves_sub_bf16_score_differences():
    x = jnp.ones((1, 2), jnp.bfloat16)
    w = {"mlp.gate.weight": jnp.array([[1., 0], [1., 1 / 1024]]), "mlp.gate.bias": jnp.zeros(2)}
    ids, weights = mini._router({"num_experts_per_tok": 2, "route_scale": 8.}, w, x)
    scores = 1 / (1 + np.exp(-np.array([1., 1 + 1 / 1024])))
    np.testing.assert_array_equal(ids, np.argsort(-scores)[None])
    assert weights.dtype == jnp.float32
    np.testing.assert_allclose(weights, [scores[::-1] / scores.sum() * 8], rtol=2e-7)


def test_nvfp4_amax_rounds_at_inference_not_in_storage():
    base = "mlp.experts.w2_weight"
    amax = 0.2416560798883438
    w = {
        base: jnp.full((1, 1, 8), 0x02, jnp.uint8),  # low nibble +1
        base + "_scale": jnp.full((1, 1, 1), 0x6B, jnp.uint8),  # E4M3 88
        base + "_amax": jnp.array([amax], jnp.float32),
        base + "_outer_scale_denominator": jnp.array([2688.]),
    }
    x = jnp.eye(1, 16, dtype=jnp.bfloat16)
    out = mini._expert_linear(x, w, "w2", 0)
    expected = bfloat16(float(bfloat16(amax)) * 88 / 2688)
    assert expected != bfloat16(amax * 88 / 2688)
    np.testing.assert_array_equal(out, [[expected]])
    assert out.dtype == jnp.bfloat16


def test_expert_projects_rows_with_interleaved_rounded_gate_and_up():
    # Two nonzero MXFP8 pairs, with a halfway dot on the first gate.
    w13 = np.zeros((1, 64, 32), np.float32)
    w13[0, :4, :2] = [[1, 1 / 256], [2, 0], [0, -1], [0, 3]]
    w2 = np.zeros((1, 32, 32), np.float32)
    w2[0, :3, :2] = [[1, 0], [0, 1], [1, 1]]
    w = {}
    for name, matrix in (("w13", w13), ("w2", w2)):
        base = f"mlp.experts.{name}_weight"
        w[base] = jax.lax.bitcast_convert_type(jnp.array(matrix, jnp.float8_e4m3fn), jnp.uint8)
        w[base + "_scale"] = jnp.full(matrix.shape[:2] + (1,), 127, jnp.uint8)

    def activation(gate, up):
        return float(bfloat16(4 * math.tanh(gate / 4) / (1 + math.exp(-gate)) * 25 * math.tanh(up / 25)))

    first, second = activation(1, 2), activation(-1, 3)
    cfg = {"mlp_gate_softcap": 4., "mlp_up_softcap": 25.}
    x = jnp.zeros((2, 32), jnp.bfloat16).at[0, :2].set(1).at[1, 1].set(1)
    y = mini._project_expert(cfg, w, 0, x)
    assert y.dtype == jnp.bfloat16
    np.testing.assert_array_equal(y[:, :3], [[first, second, bfloat16(first + second)], [0, second, second]])


def test_combine_weights_in_expert_id_order_and_rounds_only_the_total():
    # Router order loses the small term in channel 0. BF16 sums lose both ones in channel 1.
    ids = jnp.array([[0, 2, 1]])
    weights = jnp.array([[1., 2., 1.]])
    projected = jnp.array([[[2**26, 256], [1, 0.5], [-(2**26), 1]]], jnp.bfloat16)
    out = mini._combine(projected, ids, weights)
    assert out.dtype == projected.dtype
    np.testing.assert_array_equal(out, [[2, 258]])


def test_head_rounds_before_fp32_softcap():
    x = jnp.ones((1, 2), jnp.bfloat16)
    head = jnp.array([[256, 1]], x.dtype)
    readout = mini._jit(mini._readout)
    y = readout(x, jnp.empty((0, 1, 2), x.dtype), jnp.zeros(2), jnp.ones(2), head, 256.)
    assert y.dtype == jnp.float32
    # Keep the known dot products as runtime operands so the device, not
    # host constant folding, evaluates the same FP32 tanh as the model.
    @jax.jit
    def softcap(logits, cap):
        return cap * jnp.tanh(logits / cap)

    rounded = softcap(jnp.array([256.], jnp.float32), 256.)
    unrounded = softcap(jnp.array([257.], jnp.float32), 256.)
    np.testing.assert_array_equal(y, rounded)
    assert not np.array_equal(y, unrounded)
