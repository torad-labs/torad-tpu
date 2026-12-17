"""Rowwise activation encoders for Inkling-2-Mini's expert inputs.

Recipes: hf_quant_config.json at ed40e7da625f594fc9c4990f5f66be24873c22d7.
The config does not give an activation denominator. Use Mini's row quantizers:
vLLM ab18334a4f60, vllm/models/inkling2/nvidia/ops/{nvfp4,mxfp8}.py and
SGLang 48177212585e, python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh.
The model supplies finite BF16; FP32 inputs are also accepted without a BF16
round trip. Nonfinite inputs are outside this contract. No weights are encoded.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class QuantizedActivations(NamedTuple):
    """JAX PyTree for finite inputs shaped (*rows, K), in input-column order.

    codes: uint8 (*rows, K/2) low-even E2M1 pairs for NVFP4, or uint8
        (*rows, K) E4M3FN bytes for MXFP8.
    scale_bits: uint8 (*rows, K/block_size), E4M3FN for NVFP4 (16 columns)
        or UE8M0 for MXFP8 (32 columns, multiplier 2**(byte - 127)).
    outer_amax: FP32 (*rows, 1), the token's absolute maximum for NVFP4,
        ones for MXFP8. outer_denominator: scalar FP32, 1536 or 1.
    Decode each element as value * block_multiplier * outer_scale. The
    separate numerator and denominator preserve even tiny row maxima when
    computing the quotient first would underflow.
    """

    codes: jax.Array
    scale_bits: jax.Array
    outer_amax: jax.Array
    outer_denominator: jax.Array

    @property
    def outer_scale(self) -> jax.Array:
        # Mini multiplies by the rounded FP32 reciprocal, not a direct divide.
        bits = _product_bits(self.outer_amax.view(jnp.int32), 1.0 / self.outer_denominator)
        return bits.view(jnp.float32)


def _blocks(x, width):
    x = jnp.asarray(x, jnp.float32)
    if not x.ndim or not x.shape[-1] or x.shape[-1] % width:
        raise ValueError(f"Expected a positive last dimension divisible by {width}")
    return x.reshape(*x.shape[:-1], x.shape[-1] // width, width)


def _scaled_magnitude(bits, shift):
    # JAX ldexp flushes subnormal *inputs*. Their magnitude is the integer
    # significand times 2^-149; lift it before applying the block/row shift.
    subnormal = bits < (1 << 23)
    x = jnp.where(subnormal, bits.astype(jnp.float32), bits.view(jnp.float32))
    return jnp.ldexp(x, shift - jnp.where(subnormal, 149, 0))


def _product_bits(bits, multiplier):
    """Positive FP32 scale product, including the subnormal exponent range."""
    product = bits.view(jnp.float32) * multiplier
    # XLA can flush subnormals. In units of 2^-126, subnormals are integer
    # multiples of 2^-23. Round in those units before inspecting the exponent.
    lifted = _scaled_magnitude(bits, 126) * multiplier
    significand = jnp.rint(lifted * (1 << 23)).astype(jnp.int32)
    return jnp.where(lifted < 1, significand, product.view(jnp.int32))


def _e2m1_magnitude(x):
    # At a midpoint choose the even code, saturating at 7 (magnitude 6).
    return (
        (x > 0.25).astype(jnp.uint8)
        + (x >= 0.75)
        + (x > 1.25)
        + (x >= 1.75)
        + (x > 2.5)
        + (x >= 3.5)
        + (x > 5)
    )


def _e2m1_level(code):
    """Exact nonnegative E2M1 levels, without an indexed load per coefficient."""
    q = code.astype(jnp.float32)
    # Half steps through 2, unit steps to 4, then the final jump to 6.
    return jnp.where(code == 7, 6.0, jnp.maximum(q * 0.5, q - 2.0))


def quantize_nvfp4(x: jax.Array) -> QuantizedActivations:
    """Encode finite (*rows, K) activations with 1x16 Four Over Six MAE.

    All-zero rows have zero outer multiplier. Zero blocks have zero scale
    and preserve signed zeros. If a nonzero block's scale rounds to zero,
    its payload follows the capped FP32 reciprocal and decodes to zero.
    """
    blocks = _blocks(x, 16)
    bits = jnp.abs(blocks).view(jnp.int32)
    row_bits = jnp.max(bits, axis=(-2, -1))[..., None]
    denominator = jnp.float32(1536)
    # The smallest nonzero block scale is 2^-9. If the row decoder times
    # that scale can be subnormal, work in units of 2^-126 throughout the
    # row, moving BOTH reciprocal caps with the units. Otherwise use FP32
    # directly. Normalizing without those caps changes tiny rows' codes.
    lift = row_bits.view(jnp.float32) < (1536 * 2.0**-117)
    shift = jnp.where(lift, 126, 0)
    magnitude = _scaled_magnitude(bits, shift[..., None])
    peaks = jnp.max(magnitude, axis=-1)
    amax = jnp.max(peaks, axis=-1, keepdims=True)
    cap = jnp.finfo(jnp.float32).max * jnp.where(lift, 2.0**-126, 1.0)

    def round_tiny(value, lifted):
        return jnp.where(lifted, jnp.rint(value * (1 << 23)) * 2.0**-23, value)

    encode = jnp.minimum(denominator / amax, cap)
    decode = round_tiny(1.0 / encode, lift)
    outer = round_tiny(amax * jnp.float32(1 / 1536), lift)

    def candidate(reciprocal):
        # The two scale products are independent, not base and base * 1.5.
        scale = peaks * (encode * jnp.float32(reciprocal))
        rounded = jnp.minimum(scale, 448.0).astype(jnp.float8_e4m3fn)
        sf = rounded.astype(jnp.float32)
        step = round_tiny(sf * decode, lift)
        inverse = jnp.minimum(1.0 / step, cap)
        scaled = magnitude * inverse[..., None]
        # A subnormal input in an otherwise normal row can survive a zero
        # block scale: the capped reciprocal is FLT_MAX, not zero.
        tiny_zero = (bits < (1 << 23)) & (sf[..., None] == 0)
        scaled = jnp.where(tiny_zero, bits * (float(jnp.finfo(jnp.float32).max) * 2**-149), scaled)
        q = _e2m1_magnitude(scaled)
        reconstructed = round_tiny((_e2m1_level(q) * sf[..., None]) * outer[..., None], lift[..., None])
        error = jnp.abs(reconstructed - magnitude)
        # Adjacent pairs, then quads, octets and the full block, as in Mini.
        for _ in range(4):
            error = error[..., ::2] + error[..., 1::2]
        return error[..., 0], rounded.view(jnp.uint8), q

    err6, scale6, q6 = candidate(1 / 6)
    err4, scale4, q4 = candidate(1 / 4)
    use4 = err4 < err6
    scales = jnp.where(use4, scale4, scale6)
    codes = jnp.where(use4[..., None], q4, q6) | (jnp.signbit(blocks).astype(jnp.uint8) << 3)
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    return QuantizedActivations(
        packed.reshape(*blocks.shape[:-2], blocks.shape[-2] * 8),
        scales,
        row_bits.view(jnp.float32),
        denominator,
    )


def quantize_mxfp8(x: jax.Array) -> QuantizedActivations:
    """Encode finite (*rows, K) activations with independent 1x32 scales.

    Zero blocks use UE8M0 byte 0 (2^-127), with signed E4M3FN zero values.
    """
    blocks = _blocks(x, 32)
    bits = jnp.abs(blocks).view(jnp.int32)
    peaks = jnp.max(bits, axis=-1)
    # Round peak * FP32(1/448) first, then round that result UP to UE8M0.
    raw = _product_bits(peaks, jnp.float32(1 / 448))
    exponent = (raw + 0x7FFFFF) >> 23
    scale = jnp.where(raw <= 0x400000, 0, exponent)
    magnitude = _scaled_magnitude(bits, 127 - scale[..., None])
    values = jnp.minimum(magnitude, 448.0).astype(jnp.float8_e4m3fn)
    codes = values.view(jnp.uint8) | (jnp.signbit(blocks).astype(jnp.uint8) << 7)
    return QuantizedActivations(
        codes.reshape(*blocks.shape[:-2], blocks.shape[-2] * 32),
        scale.astype(jnp.uint8),
        jnp.ones((*blocks.shape[:-2], 1), jnp.float32),
        jnp.float32(1),
    )
