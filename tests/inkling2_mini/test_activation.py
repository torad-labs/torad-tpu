"""Independent numeric and byte expectations for Mini's two activation formats."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from torad_tpu.models.inkling2_mini import activation
from torad_tpu.models.inkling2_mini.activation import (
    QuantizedActivations,
    quantize_mxfp8,
    quantize_nvfp4,
)

_FP4 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# All positive finite E4M3FN codes, including the subnormals and exponent 15.
_FP8 = tuple(
    i / 512 if i < 8 else math.ldexp(1 + (i % 8) / 8, i // 8 - 7)
    for i in range(127)
)


def _nearest(levels, x):
    # Search the actual codebook; even code wins an equal-distance comparison.
    if x >= levels[-1]:
        return len(levels) - 1
    return min(range(len(levels)), key=lambda i: (abs(levels[i] - x), i % 2))


def _capped_ratio(numerator, denominator):
    if denominator == 0:
        return np.finfo(np.float32).max
    with np.errstate(over="ignore"):
        return min(np.float32(numerator) / denominator, np.finfo(np.float32).max)


def _pair_sum(xs):
    if len(xs) == 1:
        return xs[0]
    half = len(xs) // 2
    return _pair_sum(xs[:half]) + _pair_sum(xs[half:])


def _nv_block(block, amax):
    # Keep every operation in FP32, including the constants. The decoder
    # used to quantize values and the multiplier used to score them differ.
    amax = np.float32(amax)
    encoder = _capped_ratio(1536, amax)
    decoder = np.float32(1) / encoder
    outer = amax * np.float32(1 / 1536)
    block = np.asarray(block, np.float32)

    def candidate(target):
        scale = max(abs(block)) * (encoder * np.float32(1 / target))
        sf = _nearest(_FP8, float(scale))
        step = np.float32(_FP8[sf])
        inv = _capped_ratio(1, step * decoder)
        codes, errors = [], []
        for x in block:
            q = _nearest(_FP4, float(abs(x) * inv))
            reconstructed = (np.float32(_FP4[q]) * step) * outer
            errors.append(abs(reconstructed - abs(x)))
            codes.append(q + 8 * int(np.signbit(x)))
        return _pair_sum(errors), sf, [lo + 16 * hi for lo, hi in zip(codes[::2], codes[1::2], strict=True)]

    with np.errstate(over="ignore", under="ignore"):
        return min(candidate(6), candidate(4), key=lambda c: c[0])[1:]


def _mx_block(block):
    # Round the multiplication in FP32 *before* taking the ceiling.
    raw = max(abs(block)) * np.float32(1 / 448)
    exp = max(-127, math.ceil(math.log2(float(raw)))) if raw else -127
    codes = [
        _nearest(_FP8, math.ldexp(abs(float(x)), -exp)) + 128 * int(np.signbit(x))
        for x in block
    ]
    return exp + 127, codes


def _check_nv_rows(x, out):
    x = np.asarray(x, np.float32)
    peaks = np.max(abs(x), axis=-1, keepdims=True)
    np.testing.assert_array_equal(out.outer_amax, peaks)
    np.testing.assert_array_equal(out.outer_denominator, 1536)
    np.testing.assert_array_equal(out.outer_scale, peaks * np.float32(1 / 1536))
    for idx in np.ndindex(x.shape[:-1]):
        expected = [_nv_block(b, peaks[idx + (0,)]) for b in x[idx].reshape(-1, 16)]
        np.testing.assert_array_equal(out.scale_bits[idx], [s for s, _ in expected])
        np.testing.assert_array_equal(out.codes[idx].reshape(-1, 8), [c for _, c in expected])


def test_nvfp4_reconstruction_exact_at_all_codes_and_rounding_boundaries():
    levels = np.array(_FP4, np.float32)
    mid = (levels[:-1] + levels[1:]) / 2
    samples = np.concatenate((levels, np.nextafter(mid, 0), mid, np.nextafter(mid, np.float32(6))))
    codes = np.array([_nearest(_FP4, float(x)) for x in samples], np.uint8)
    np.testing.assert_array_equal(activation._e2m1_magnitude(jnp.asarray(samples)), codes)
    actual = jax.jit(activation._e2m1_level)(codes)
    np.testing.assert_array_equal(actual.view(jnp.uint32), levels[codes].view(np.uint32))


@pytest.mark.parametrize("rows, width", [(8, 1152), (32, 2304), (128, 1152), (128, 2304), (1024, 2304)])
def test_nvfp4_grouped_activation_without_codebook_gathers(rows, width):
    # Check the actual W2 group and W13 tile dimensions without allocating banks.
    aval = jax.ShapeDtypeStruct((rows, width), jnp.bfloat16)
    graph = jax.make_jaxpr(quantize_nvfp4)(aval).jaxpr
    assert not any(e.primitive.name == "gather" and e.invars[0].aval.shape == (8,)
                   for e in graph.eqns)


def test_nvfp4_mini_activation_uses_headroom_for_map_to_four():
    x = jnp.array([6, 4.5] + [0] * 14, jnp.bfloat16)
    out = jax.jit(quantize_nvfp4)(x)
    np.testing.assert_array_equal(out.outer_scale, [6 / 1536])
    np.testing.assert_array_equal(out.scale_bits, [_FP8.index(384)])
    np.testing.assert_array_equal(out.codes, [0x56] + [0] * 7)
    _check_nv_rows(x, out)


def test_nvfp4_all_signed_codes_low_even_and_midpoints():
    # The last block fixes the outer multiplier to one. Repeated ones keep
    # map-to-6 preferable in the midpoint block (scale 1, not 1.5).
    levels = [*_FP4, *(-x for x in _FP4)]
    ties = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6] + [1] * 8
    row = levels + ties + [1536] * 16
    out = jax.jit(quantize_nvfp4)(jnp.array(row, jnp.bfloat16))
    assert isinstance(out, QuantizedActivations)
    assert out.codes.dtype == out.scale_bits.dtype == jnp.uint8
    assert out.outer_scale.dtype == jnp.float32
    np.testing.assert_array_equal(out.outer_scale, [1])
    np.testing.assert_array_equal(out.scale_bits, [0x38, 0x38, 0x78])
    np.testing.assert_array_equal(out.codes[:8], [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE])
    np.testing.assert_array_equal(out.codes[8:12], [0x20, 0x42, 0x64, 0x76])
    np.testing.assert_array_equal(out.codes[-8:], [0x77] * 8)


def test_nvfp4_rounded_candidates_mae_and_prefer_six_on_tie():
    blocks = [
        [6, 0.75, 2.25, 4.5],  # Exact only with map-to-4.
        [6, 0.5, 1, 2],  # Exact only with map-to-6.
        [6, 1.5, 3],  # Both exact, but different byte encodings.
        [6.375],  # Rounding 1.0625 down to 1 makes 1.625 win.
        [6.375, 1, 1],  # MAE favors 1 here; MSE would select 1.625.
        [7.125, 1.25, 1.25],  # 1.1875 rounds up to even.
        [6 / 1024],  # Map-to-6 rounds to zero; map-to-4 to 2^-9.
        [1 / 256, -1 / 256],  # Both candidate scales underflow.
        [6.25, 0.75],  # Independent 1/4 gives 1.5625; using base*1.5 rounds up.
        [1536, -1536],  # Both exact, scale 256 wins the tie.
    ]
    x = np.array([b + [0] * (16 - len(b)) for b in blocks], np.float32)
    out = jax.jit(quantize_nvfp4)(x.ravel())
    np.testing.assert_array_equal(out.scale_bits, [60, 56, 56, 61, 56, 58, 1, 0, 60, 120])
    assert out.codes[7 * 8] == 0xF7  # Nonzero payload, decoded value zero.
    _check_nv_rows(x.ravel(), out)


def test_nvfp4_pairwise_fp32_errors_not_sequential():
    # Four tiny advantages for map-to-4 vanish if added separately after
    # the leading errors (sum 2); a balanced reduction retains them.
    above = np.nextafter(np.float32(0.625), np.float32(1))
    block = [3.5] * 4 + [above] * 4 + [6] + [0] * 7
    x = np.array(block + [1536] * 16, np.float32)
    out = jax.jit(quantize_nvfp4)(x)
    np.testing.assert_array_equal(out.scale_bits, [60, 120])
    _check_nv_rows(x, out)


def test_nvfp4_independent_token_scales_and_zero_blocks():
    x = np.random.default_rng(31).normal(size=(2, 3, 64)).astype(np.float32)
    x[0, 0] = 0
    x[1, 1, 16:32] = 0
    x[1] *= 128
    out = jax.jit(quantize_nvfp4)(x)
    assert out.codes.shape == (2, 3, 32)
    assert out.scale_bits.shape == (2, 3, 4)
    _check_nv_rows(x, out)


def test_nvfp4_extreme_rows_keep_nonzero_codes_and_finite_scales():
    f32 = np.finfo(np.float32)
    peaks = np.array([2**-120, -f32.tiny, 2**-116, 2**-115, f32.max, 7], np.float32)
    x = peaks[:, None] * np.array([1, 0.75, -0.5, 0.25] * 4, np.float32)
    x[0, 1:] = 0
    out = jax.jit(quantize_nvfp4)(x)
    assert out.scale_bits[0, 0] == 99
    assert np.isfinite(out.outer_scale).all()
    _check_nv_rows(x, out)


def test_mxfp8_nearest_even_signed_zero_and_smallest_values():
    x = [0.0, -0.0, 2**-10, 3 * 2**-10, -(2**-9), 1.0625, 1.1875, -1.3125, 448]
    out = jax.jit(quantize_mxfp8)(jnp.array(x + [0] * (64 - len(x)), jnp.bfloat16))
    assert isinstance(out, QuantizedActivations)
    assert out.codes.dtype == out.scale_bits.dtype == jnp.uint8
    assert out.outer_scale.dtype == jnp.float32
    np.testing.assert_array_equal(out.outer_scale, [1])
    np.testing.assert_array_equal(out.scale_bits, [127, 0])
    np.testing.assert_array_equal(out.codes[:9], [0, 128, 0, 2, 129, 56, 58, 186, 126])
    np.testing.assert_array_equal(out.codes[9:], 0)


def test_mxfp8_subnormal_product_rounds_before_exponent_selection():
    peaks = np.array([0x04600000, 0x04600001, 0x04600002], np.uint32).view(np.float32)
    x = np.repeat(peaks[:, None], 32, axis=1)
    out = jax.jit(quantize_mxfp8)(x)
    np.testing.assert_array_equal(out.scale_bits[:, 0], [0, 0, 1])
    np.testing.assert_array_equal(out.codes[:, 0], [126, 126, 118])


def test_mxfp8_power_boundaries_and_extremes():
    # A rounded FP32 log2 can miss a one-ULP change above a power of two.
    bounds = np.ldexp(np.float32(448), [-127, -90, 0, 100]).astype(np.float32)
    peaks = np.stack([np.nextafter(bounds, 0), bounds, np.nextafter(bounds, np.float32(np.inf))])
    peaks = np.vstack([peaks, [0, np.finfo(np.float32).tiny, 1, np.finfo(np.float32).max]])
    x = peaks.astype(np.float32)[..., None] * np.linspace(-1, 1, 32, dtype=np.float32)
    out = jax.jit(quantize_mxfp8)(x.reshape(4, -1))
    expected = [_mx_block(b) for b in x.reshape(-1, 32)]
    np.testing.assert_array_equal(out.scale_bits, np.array([s for s, _ in expected]).reshape(4, 4))
    np.testing.assert_array_equal(out.codes, np.array([c for _, c in expected]).reshape(4, -1))
    np.testing.assert_array_equal(out.outer_scale, np.ones((4, 1)))


@pytest.mark.parametrize("quantize,width", [(quantize_nvfp4, 16), (quantize_mxfp8, 32)])
def test_no_implicit_padding_or_cross_row_blocks(quantize, width):
    with pytest.raises(ValueError, match=str(width)):
        quantize(jnp.zeros((2, width // 2)))
