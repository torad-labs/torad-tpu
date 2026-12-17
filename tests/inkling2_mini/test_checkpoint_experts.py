"""CPU algebra for Mini's checkpoint experts, without constructing a model."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ml_dtypes import bfloat16, float8_e4m3fn

from torad_tpu.models.inkling2_mini import inference as mini
from torad_tpu.models.inkling2_mini.activation import quantize_mxfp8, quantize_nvfp4
from torad_tpu.models.inkling2_mini.packed import decode_mxfp8, decode_nvfp4


@pytest.mark.parametrize("projection", ["w13", "w2"])
def test_nvfp4_keeps_fp32_amax_until_after_the_dot(projection):
    # E2M1 +1, E4M3 88 and a unit input. Rounding this expert's amax
    # before multiplying by 88 changes the final BF16 result.
    base = f"mlp.experts.{projection}_weight"
    amax = np.float32(0.2416560798883438)
    # A second FP32 amax puts the two algebraically equivalent scale
    # formulas on opposite sides of a BF16 rounding boundary.
    edge = np.float32(0.050453878939151764)
    w = {
        base: jnp.full((3, 1, 8), 0x02, jnp.uint8),
        base + "_scale": jnp.full((3, 1, 1), 0x6B, jnp.uint8),
        base + "_amax": jnp.array([1.0, amax, edge], jnp.float32),
        base + "_outer_scale_denominator": jnp.array([2688.0], jnp.float32),
    }
    x = quantize_nvfp4(jnp.eye(1, 16, dtype=jnp.bfloat16))
    actual = mini._checkpoint_linear(x, w, projection, 1)
    expected = bfloat16(amax * 88 / 2688)
    assert expected != bfloat16(float(bfloat16(amax)) * 88 / 2688)
    assert actual.dtype == jnp.bfloat16
    np.testing.assert_array_equal(actual, [[expected]])

    dx, dw = np.float32(1536), np.float32(2688)
    alpha = edge * (np.float32(1) / (dx * dw))
    expected = bfloat16((dx * 88) * alpha)
    separate = (np.float32(1) / dx) * (edge / dw)
    assert expected != bfloat16((dx * 88) * separate)
    np.testing.assert_array_equal(mini._checkpoint_linear(x, w, projection, 2), [[expected]])


def _bank(rng, name, outputs, inputs, nv):
    base = f"mlp.experts.{name}_weight"
    shape = (5, outputs)
    if nv:
        return {
            base: jnp.asarray(rng.integers(256, size=(*shape, inputs // 2), dtype=np.uint8)),
            base + "_scale": jnp.asarray(rng.integers(96, 112, (*shape, inputs // 16), dtype=np.uint8)),
            base + "_amax": jnp.array([0.16, 0.24165608, 0.19, 0.11, 0.21], jnp.float32),
            base + "_outer_scale_denominator": jnp.array([2688.0 if name == "w13" else 2048.0]),
        }
    values = rng.integers(-8, 9, (*shape, inputs)) / 4
    return {
        base: jnp.asarray(values.astype(float8_e4m3fn).view(np.uint8)),
        base + "_scale": jnp.asarray(rng.integers(123, 125, (*shape, inputs // 32), dtype=np.uint8)),
    }


def _reference(x, w, name, expert, nv):
    """Use the real formats, but a dense host contraction and explicit rounding."""
    base = f"mlp.experts.{name}_weight"
    q = (quantize_nvfp4 if nv else quantize_mxfp8)(x)
    decode = decode_nvfp4 if nv else decode_mxfp8
    lhs = np.asarray(decode(q.codes, q.scale_bits), np.float32)
    rhs = np.asarray(decode(w[base][expert], w[base + "_scale"][expert]), np.float32)
    dot = lhs @ rhs.T
    if nv:
        ax = np.max(np.abs(np.asarray(x, np.float32)), axis=-1, keepdims=True)
        aw = np.asarray(w[base + "_amax"])[expert]
        dw = np.asarray(w[base + "_outer_scale_denominator"])[0]
        dot *= (ax * aw) * (np.float32(1) / (np.float32(1536) * dw))
    return dot.astype(bfloat16)


@pytest.mark.parametrize("nv", [True, False], ids=["nvfp4", "mxfp8"])
def test_selected_matrix_preserves_output_order_and_full_contraction(nv):
    rng = np.random.default_rng(31)
    w = _bank(rng, "w13", 2304, 64, nv)
    x = jnp.asarray(rng.normal(size=(3, 64)), jnp.float32)
    quantize = quantize_nvfp4 if nv else quantize_mxfp8

    @jax.jit
    def run(rows, bank, expert):
        return mini._checkpoint_linear(quantize(rows), bank, "w13", expert)

    actual = run(x, w, 3)
    assert actual.dtype == jnp.bfloat16
    np.testing.assert_array_equal(actual, _reference(x, w, "w13", 3, nv))


@pytest.mark.parametrize("nv", [True, False], ids=["nvfp4", "mxfp8"])
def test_grouped_and_serial_experts_match_independent_selected_routes(nv):
    rng = np.random.default_rng(82)
    cfg = {"n_routed_experts": 5, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0}
    w = _bank(rng, "w13", 128, 96, nv) | _bank(rng, "w2", 96, 64, nv)
    x = jnp.asarray(rng.normal(size=(4, 96)), jnp.bfloat16).at[-1].set(0)
    ids = np.array([[1, 3, 1], [4, 1, 2], [3, 4, 1], [4, 4, 4]], np.int32)
    # Distinct FP32 gammas must remain attached to their original slots,
    # even when two routes share the same (token, expert) W13 input.
    weights = np.array([[0.3197, 1.1329, 0.5474], [0.253, 0.497, 0.25],
                        [0.5143, 0.1281, 0.3576], [0.25, 0.25, 0.5]], np.float32)

    @jax.jit
    def run(bank, rows, choices, scores):
        return mini._experts(cfg, bank, rows, choices, scores, expert_mode="checkpoint")

    grouped = run(w, x, ids, weights)
    serial = jnp.concatenate([run(w, row[None], i[None], s[None])
                              for row, i, s in zip(x, ids, weights, strict=True)])
    routes = np.empty((*ids.shape, x.shape[-1]), np.float32)
    for expert in np.unique(ids):
        tokens, slots = np.where(ids == expert)
        pair = _reference(x[tokens], w, "w13", expert, nv).astype(np.float32)
        gate, up = pair[:, ::2], pair[:, 1::2]
        act = 4 * np.tanh(gate / 4) / (1 + np.exp(-gate)) * (25 * np.tanh(up / 25))
        weighted = act * weights[tokens, slots, None]
        routes[tokens, slots] = _reference(weighted.astype(bfloat16), w, "w2", expert, nv)
    expected = (routes[:, 0] + routes[:, 1]) + routes[:, 2]
    assert grouped.dtype == serial.dtype == jnp.bfloat16
    np.testing.assert_array_equal(grouped, expected.astype(bfloat16))
    np.testing.assert_array_equal(serial, grouped)


@pytest.mark.parametrize("nv", [True, False], ids=["nvfp4", "mxfp8"])
def test_wide_checkpoint_preserves_weighted_slots_and_causal_history(nv, monkeypatch):
    rng = np.random.default_rng(730)
    cfg = {"n_routed_experts": 5, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0}
    w = _bank(rng, "w13", 128, 96, nv) | _bank(rng, "w2", 96, 64, nv)
    x = jnp.asarray(rng.normal(size=(1024, 96)), jnp.bfloat16)
    ids = rng.integers(1, 5, (1024, 3), dtype=np.int32)
    ids[:, 0] = 2  # Includes repeated slots with unequal FP32 gammas.
    weights = rng.uniform(0.01, 1, size=ids.shape).astype(np.float32)
    taps = jnp.asarray(rng.normal(size=(96, 1, 4)), jnp.bfloat16)
    history = jnp.asarray(rng.normal(size=(3, 96)), jnp.bfloat16)
    dot = mini._checkpoint_dot

    def bounded(rows, *args):
        assert len(rows.codes) == 128
        return dot(rows, *args)

    monkeypatch.setattr(mini, "_checkpoint_dot", bounded)

    @jax.jit
    def run(bank, rows, choices, scores, past):
        y = mini._experts(cfg, bank, rows, choices, scores, expert_mode="checkpoint")
        z, past = mini._convolve(y, past, taps)
        return y, z, past

    past = history
    expected = []
    for start in range(0, len(x), 128):
        tile = slice(start, start + 128)
        y, z, past = run(w, x[tile], ids[tile], weights[tile], past)
        expected.append((y, z))
    raw, convolved, final = run(w, x, ids, weights, history)
    for actual, parts in zip((raw, convolved), zip(*expected, strict=True), strict=True):
        np.testing.assert_array_equal(actual, np.concatenate(parts))
    np.testing.assert_array_equal(final, past)


def test_checkpoint_combine_sums_already_weighted_rows_in_router_order():
    # An expert-id sort that cancels the large terms first would return 1.
    rows = jnp.array([[[2**26, 256], [1, 1], [-(2**26), 1]]], jnp.bfloat16)
    out = mini._combine(rows)
    assert out.dtype == jnp.bfloat16
    np.testing.assert_array_equal(out, [[0, 258]])


def test_checkpoint_router_normalizes_selected_log_sigmoids_in_fp32():
    # Saturated sigmoids all round to zero; bias still orders the slots.
    logits = jnp.array([[-100., -101., -102., -103., -104., -105., -106., -107.]])
    bias = jnp.arange(8, dtype=jnp.float32)
    ids, weights = mini._route(logits, bias, 8, 2., expert_mode="checkpoint")
    np.testing.assert_array_equal(ids, [np.arange(7, -1, -1)])
    assert weights.dtype == jnp.float32
    shifted = np.exp(np.arange(-7, 1, dtype=np.float32))
    a, b, c, d, e, f, g, h = shifted
    total = ((a + c) + (b + d)) + ((e + g) + (f + h))
    expected = 2 * np.exp(np.arange(-107, -99, dtype=np.float32) - (-100 + np.log(total)))
    np.testing.assert_allclose(weights[0], expected, rtol=2e-6)
