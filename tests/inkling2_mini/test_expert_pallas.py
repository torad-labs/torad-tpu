"""Single-route and grouped Mini checkpoint projections on the real packed geometries."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.extend import core
from ml_dtypes import bfloat16, float8_e4m3fn

from torad_tpu.models.inkling2_mini import expert_pallas
from torad_tpu.models.inkling2_mini import inference as mini


def _pallas_shapes(graph):
    for eqn in graph.eqns:
        if eqn.primitive.name == "pallas_call":
            yield eqn.outvars[0].aval.shape
    for child in core.subjaxprs(graph):
        yield from _pallas_shapes(child)


def test_frame_words_include_scale_sign_subnormals_and_signed_zero():
    # Each E4M3FN scale, including both zeros and NaNs, with every E2M1 code.
    pairs = jnp.arange(8, dtype=jnp.uint8) * 34 + 16
    codes = jnp.tile(pairs, (1, 256))
    scales = jnp.arange(256, dtype=jnp.uint8)[None, :]
    actual = jax.jit(expert_pallas._activation)(codes, scales)
    expected = mini.decode_nvfp4(codes, scales)
    np.testing.assert_array_equal(actual.view(jnp.uint16), expected.view(jnp.uint16))


@pytest.mark.parametrize(("name", "width"), [("w13", 2304), ("w2", 1152)])
def test_single_routed_checkpoint(name, width):
    # Low-even +1, -1 with endpoints +1536 and -1536; block 1 has S = 2^-9.
    xc = np.full((1, width // 2), 0xA2, np.uint8)
    xs = np.full((1, width // 16), 0x38, np.uint8)
    xc[0, [0, -1]] = [0x07, 0xF0]
    xs[0, [0, 1, -1]] = [0x78, 0x01, 0x78]
    x = mini.QuantizedActivations(xc, xs, np.ones((1, 1), np.float32), np.float32(1536))

    rng = np.random.default_rng(73)
    codes = rng.integers(256, size=(2, 2304, width // 2), dtype=np.uint8)
    scales = rng.choice(np.array([0x60, 0x68], np.uint8), size=(2, 2304, width // 16))
    # Five one-tap rows: isolate both K endpoints, both subnormal operands
    # and a negative zero scale. W13 row 0 is gate 0, row -1 the last up.
    rows = [0, 1, 2, 3, -1]
    codes[1, rows] = 0
    codes[1, rows, [0, 8, 16, 16, -1]] = [2, 2, 2, 2, 0x20]
    scales[1, rows, [0, 1, 2, 2, -1]] = [0x68, 0x38, 0x81, 0x80, 0x6B]
    base = f"mlp.experts.{name}_weight"
    bank = {
        base: codes,
        base + "_scale": scales,
        base + "_amax": np.array([0.24165608, 0.050453878939151764], np.float32),
        base + "_outer_scale_denominator": np.array([2688.0], np.float32),
    }

    @jax.jit
    def project(q, w, expert):
        return mini._checkpoint_linear(q, w, name, expert)

    # Placement chooses the executable at lowering. The singleton stages a
    # TPU alternative, but committed CPU inputs must run without interpretation.
    device = jax.devices("cpu")[0]
    args = jax.device_put((x, bank, np.int32(1)), device)
    trace = project.trace(*args)
    assert list(_pallas_shapes(trace.jaxpr.jaxpr)) == [(1, 2304)]
    reference = trace.lower().compile()
    group = jax.tree.map(lambda a: jnp.repeat(a, 2, 0) if a.ndim else a, args[0])
    assert not list(_pallas_shapes(project.trace(group, *args[1:]).jaxpr.jaxpr))

    # Change all eight operands on the same compiled projection.
    y = mini.quantize_nvfp4(jnp.asarray(rng.uniform(-2, 2, (1, width)), jnp.bfloat16))
    y = y._replace(outer_denominator=jnp.float32(2048))
    other = bank | {base + "_outer_scale_denominator": np.array([1536.0], np.float32)}

    def operands(q, w, e):
        return (
            q.codes, q.scale_bits, q.outer_amax.reshape(1), q.outer_denominator.reshape(1),
            w[base][e], w[base + "_scale"][e], w[base + "_amax"][e].reshape(1),
            w[base + "_outer_scale_denominator"],
        )

    first = operands(*args)
    second = jax.device_put((y, other, np.int32(0)), device)
    with pltpu.force_tpu_interpret_mode():
        run = jax.jit(expert_pallas.nvfp4_projection).lower(*first).compile()

        def check(case):
            actual = run(*operands(*case))
            expected = reference(*case)
            assert expected.device == device and actual.dtype == jnp.bfloat16
            bits = np.asarray(actual).view(np.uint16)
            np.testing.assert_array_equal(bits, np.asarray(expected).view(np.uint16))
            return bits

        bits = check(args)
        check(second)
        # Rounding amax early changes the first word. Dividing the
        # two outer scales separately changes the last by one ULP.
        np.testing.assert_array_equal(bits[0, rows], [0x3A9D, 0x2DD2, 0xADD2, 0, 0xBAD9])
        for i in (2, 6):
            zero = run(*first[:i], jnp.zeros_like(first[i]), *first[i + 1:])
            np.testing.assert_array_equal(np.asarray(zero).view(np.uint16), bits & 0x8000)


def test_only_wide_checkpoint_stages_grouped_nvfp4():
    def buf(*shape):
        return jax.ShapeDtypeStruct(shape, jnp.uint8)

    cfg = {"n_routed_experts": 128, "mlp_gate_softcap": 4., "mlp_up_softcap": 25.}
    w = {}
    for name, k in (("w13", 2304), ("w2", 1152)):
        base = f"mlp.experts.{name}_weight"
        w[base] = buf(128, 2304, k // 2)
        w[base + "_scale"] = buf(128, 2304, k // 16)
        w[base + "_amax"] = jax.ShapeDtypeStruct((128,), jnp.float32)
        w[base + "_outer_scale_denominator"] = jax.ShapeDtypeStruct((1,), jnp.float32)

    def staged(t, shared):
        def run(bank, x, ids, gamma):
            return mini._experts(cfg, bank, x, ids, gamma, expert_mode="checkpoint",
                                 grouped_pallas=shared)

        graph = jax.make_jaxpr(run)(w, jax.ShapeDtypeStruct((t, 2304), jnp.bfloat16),
                                   jax.ShapeDtypeStruct((t, 8), jnp.int32),
                                   jax.ShapeDtypeStruct((t, 8), jnp.float32)).jaxpr

        return list(_pallas_shapes(graph))

    assert staged(1024, True) == [(128, 2304), (128, 2304)]
    assert staged(1024, False) == []
    assert staged(128, True) == []
    assert staged(128, False) == []
    assert staged(1, True) == staged(1, False) == [(1, 2304), (1, 2304)]


def _decode(codes, scales):
    # Independent host E2M1 table; the checkpoint stores the even column low.
    positive = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    levels = np.concatenate((positive, -positive))
    pairs = np.stack((codes & 15, codes >> 4), axis=-1)
    s = scales.view(float8_e4m3fn).astype(np.float32)
    return (levels[pairs].reshape(*s.shape, 16) * s[..., None]).reshape(len(codes), -1)


@pytest.mark.parametrize("width", [2304, 1152], ids=["w13", "w2"])
def test_full_group_projection_uses_each_rows_outer_factors(width):
    rng = np.random.default_rng(73)
    m, n = 128, 2304

    def packed(rows):
        # Magnitudes <= 6 and multiples of 1/8: every dot partial sum
        # fits FP32 exactly, independent of NumPy vs MXU accumulation order.
        codes = rng.integers(256, size=(rows, width // 2), dtype=np.uint8)
        scales = rng.choice(np.array([0x28, 0x30, 0x38], np.uint8), (rows, width // 16))
        return codes, scales

    xc, xs = packed(m)
    wc, ws = packed(n)
    ax = rng.uniform(0.125, 3.0, (m, 1)).astype(np.float32)
    aw = np.array([0.050453878939151764], np.float32)
    dw = np.array([2688.], np.float32)
    # One-tap edge: forming two separate outer quotients changes one BF16 word.
    xc[0], wc[0] = 0, 0
    xc[0, 0], xs[0, 0], wc[0, 0], ws[0, 0] = 7, 0x78, 2, 0x6B
    ax[0], ax[1] = 1, 0
    dot = _decode(xc, xs) @ _decode(wc, ws).T
    per_row = rng.uniform(1024, 2048, m).astype(np.float32)
    per_row[0] = 1536
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            run = jax.jit(expert_pallas.nvfp4_projection)
            for dx in (np.float32(1536), per_row):
                denom = dx.reshape(-1, 1) * dw
                alpha = (ax * aw) * (np.float32(1) / denom)
                expected = (dot * alpha).astype(bfloat16)
                actual = run(xc, xs, ax, dx, wc, ws, aw, dw)
                assert actual.shape == (m, n) and actual.dtype == jnp.bfloat16
                np.testing.assert_array_equal(np.asarray(actual).view(np.uint16), expected.view(np.uint16))
                q = mini.QuantizedActivations(xc, xs, ax, dx)
                cpu = jax.jit(mini._checkpoint_dot)(q, wc, ws, aw[0], dw[0])
                np.testing.assert_array_equal(np.asarray(cpu).view(np.uint16), expected.view(np.uint16))
    finally:
        pltpu.reset_tpu_interpret_mode_state()
