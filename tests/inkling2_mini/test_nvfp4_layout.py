"""Lossless NVFP4 model staging and full-width expert projections."""

import jax.numpy as jnp
import numpy as np
import pytest

from torad_tpu.models.inkling2_mini import inference as mini


@pytest.mark.parametrize("name", ["w13", "w2"])
def test_paired_rows_preserve_codes_scales_and_bf16_projections(name):
    # Real output geometry, just two input blocks and two experts.
    rng = np.random.default_rng(42)
    base = f"mlp.experts.{name}_weight"
    packed = rng.integers(256, size=(2, 2304, 16), dtype=np.uint8)
    scales = rng.integers(1, 127, size=(2, 2304, 2), dtype=np.uint8)
    raw = {
        base: jnp.asarray(packed),
        base + "_scale": jnp.asarray(scales),
        base + "_amax": jnp.array([0.24165608, 1.75]),
        base + "_outer_scale_denominator": jnp.array([2688.0]),
    }
    staged = raw.copy()
    p, s = mini._pair_nvfp4(raw[base], raw[base + "_scale"], name)
    staged[base], staged[base + "_scale"] = p, s
    assert p.shape == (2, 1280, 32) and s.shape == (2, 2, 1280, 2)
    p, s = np.asarray(p), np.asarray(s)
    assert not p[:, 1152:].any() and not s[:, :, 1152:].any()
    for side in range(2):
        rows = slice(side, None, 2) if name == "w13" else slice(side * 1152, (side + 1) * 1152)
        codes = (p[:, :1152] >> (4 * side)) & 15
        restored = codes[..., ::2] | (codes[..., 1::2] << 4)
        np.testing.assert_array_equal(restored, packed[:, rows])
        np.testing.assert_array_equal(s[:, side, :1152], scales[:, rows])

    project = mini._jit(lambda x, w, e: mini._expert_linear(x, w, name, e))
    x = jnp.asarray(rng.normal(size=(4, 32)), jnp.bfloat16)
    for rows, expert in ((x[:1], 1), (x, 0)):
        expected = project(rows, raw, expert)
        result = project(rows, staged, expert)
        assert result.dtype == jnp.bfloat16
        np.testing.assert_array_equal(result, expected)


def test_model_stages_physical_banks_once_and_reuses_them():
    from tests.inkling2_mini.test_inference import _mini

    toy = _mini()
    weights = toy.weights.copy()
    base = "model.llm.layers.6.mlp.experts."
    keys = [base + name + "_weight" for name in ("w13", "w2")]
    for key, columns in zip(keys, (2304, 1152), strict=True):
        weights[key] = jnp.zeros((1, 2304, columns // 2), jnp.uint8)
        weights[key + "_scale"] = jnp.zeros((1, 2304, columns // 16), jnp.uint8)
    model = mini.MiniModel(toy.config, weights)
    again = mini.MiniModel(toy.config, model.weights)
    for key in keys:
        assert weights[key].shape[1] == 1280
        assert weights[key + "_scale"].shape[1:3] == (2, 1280)
        local = key.removeprefix("model.llm.layers.6.")
        assert weights[key] is model._layers[6][local] is again._layers[6][local]
    for owner in (0, 20):
        key = f"model.llm.layers.{owner}.mlp.experts.w13_weight"
        assert weights[key] is toy.weights[key]
