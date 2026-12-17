"""CPU format checks against numeric products, not the decoder's bit operations."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from torad_tpu.models.inkling2_mini.activation import quantize_mxfp8, quantize_nvfp4
from torad_tpu.models.inkling2_mini.packed import decode_mxfp8, decode_nvfp4


def _nv_product(codes, scales):
    # Enumerate bytes in numeric order: the even column varies fastest.
    levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    levels += [-x for x in levels]
    pairs = np.array([(even, odd) for odd in levels for even in levels])
    values = pairs[codes].reshape(*codes.shape[:-1], codes.shape[-1] * 2)
    mult = scales.view(ml_dtypes.float8_e4m3fn).astype(np.float64)
    return values * mult.repeat(16, axis=-1)


def _mx_product(codes, scales):
    values = codes.view(ml_dtypes.float8_e4m3fn).astype(np.float64)
    mult = scales.view(ml_dtypes.float8_e8m0fnu).astype(np.float64)
    return values * mult.repeat(32, axis=-1)


def _assert_bits(actual, expected):
    assert actual.dtype == jnp.bfloat16
    # Every finite product fits exactly in float64, including 2**-136.
    # Round just once to BF16; the format layer specifies a canonical quiet NaN.
    with np.errstate(over="ignore", invalid="ignore"):
        bits = expected.astype(ml_dtypes.bfloat16).view(np.uint16)
    bits[np.isnan(expected)] = 0x7FC0
    np.testing.assert_array_equal(np.asarray(actual).view(np.uint16), bits)


@pytest.mark.parametrize(
    "decode,product,block_bytes",
    [(decode_nvfp4, _nv_product, 8), (decode_mxfp8, _mx_product, 32)],
)
def test_every_payload_byte_against_every_scale_byte(decode, product, block_bytes):
    # Includes all 256 low/high nibble combinations in both positions for NV;
    # MX covers BF16 underflow ties, subnormals, signed infinities and NaNs.
    byte = np.arange(256, dtype=np.uint8)
    codes = np.tile(byte, (256, 1))
    scales = np.repeat(byte[:, None], 256 // block_bytes, axis=1)
    _assert_bits(jax.jit(decode)(codes, scales), product(codes, scales))


@pytest.mark.parametrize(
    "decode,product,block_bytes,unit",
    [(decode_nvfp4, _nv_product, 8, 56), (decode_mxfp8, _mx_product, 32, 127)],
)
def test_independent_groups_in_source_row_order(decode, product, block_bytes, unit):
    # Distinct scales straddling 1 across batches, experts, odd rows and groups.
    rng = np.random.default_rng(42)
    scales = rng.permutation(np.arange(unit - 30, unit + 30, dtype=np.uint8))
    scales = scales.reshape(2, 2, 3, 5)
    codes = rng.integers(256, size=(2, 2, 3, 5 * block_bytes), dtype=np.uint8)
    raw_codes, raw_scales = codes.copy(), scales.copy()
    _assert_bits(decode(codes, scales), product(raw_codes, raw_scales))
    np.testing.assert_array_equal(codes, raw_codes)
    np.testing.assert_array_equal(scales, raw_scales)


@pytest.mark.parametrize("shape", [(3, 2304), (1152,)], ids=["w13", "w2"])
@pytest.mark.parametrize(
    "encode,decode,inner_factor",
    [(quantize_nvfp4, decode_nvfp4, 256), (quantize_mxfp8, decode_mxfp8, 1)],
)
def test_real_width_encoder_outputs_without_outer_scale(shape, encode, decode, inner_factor):
    # Exactly representable blocks. Every row peaks at 6, so NV activations
    # use an outer scale of 6/1536 = 1/256. The decoder omits this factor.
    levels = np.array([0.0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    blocks = np.broadcast_to(np.r_[levels, -levels], (*shape[:-1], shape[-1] // 16, 16))
    blocks = np.random.default_rng(7).permuted(blocks, axis=-1)
    x = np.ldexp(blocks, -(np.arange(shape[-1] // 16) % 5)[:, None]).reshape(shape)
    encoded = encode(x)
    inner = decode(encoded.codes, encoded.scale_bits)
    _assert_bits(inner, x * inner_factor)
    restored = np.asarray(inner, np.float32) * np.asarray(encoded.outer_scale)
    np.testing.assert_array_equal(restored.view(np.uint32), x.view(np.uint32))


@pytest.mark.parametrize("decode,width", [(decode_nvfp4, 8), (decode_mxfp8, 32)])
def test_byte_planes_must_match_per_row(decode, width):
    codes = np.zeros((2, width), np.uint8)
    scales = np.zeros((2, 1), np.uint8)
    with pytest.raises(ValueError):
        decode(codes, scales[:1])  # no broadcasting
    with pytest.raises(ValueError):
        decode(codes[:, :-1], scales)  # no implicit padding
    with pytest.raises(TypeError):
        decode(codes.astype(np.int8), scales)
    with pytest.raises(TypeError):
        decode(codes, scales.astype(np.float32))
