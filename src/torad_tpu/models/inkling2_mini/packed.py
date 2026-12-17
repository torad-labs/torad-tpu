"""Block-scaled BF16 operands from Mini's original weight or activation bytes.

Only the last axis is packed. Leading axes (including interleaved W13 rows
or ordinary W2 rows) stay in source order. FP32 outer factors belong to the
caller. Invalid encodings produce the canonical BF16 quiet NaN (0x7fc0).
"""

import jax
import jax.numpy as jnp


def _planes(codes, scale_bits, block_bytes):
    codes, scale_bits = jnp.asarray(codes), jnp.asarray(scale_bits)
    if codes.dtype != jnp.uint8 or scale_bits.dtype != jnp.uint8:
        raise TypeError("Expected uint8 code and scale planes")
    if (
        not scale_bits.ndim
        or not scale_bits.shape[-1]
        or codes.shape != (*scale_bits.shape[:-1], scale_bits.shape[-1] * block_bytes)
    ):
        raise ValueError(f"Expected one scale per {block_bytes} code bytes in each row")
    return codes, scale_bits


def _signed_bf16(magnitude, negative, nan):
    bits = magnitude.astype(jnp.uint16) | (negative.astype(jnp.uint16) << 15)
    return jnp.where(nan, 0x7FC0, bits).view(jnp.bfloat16)


def decode_nvfp4(codes: jax.Array, scale_bits: jax.Array) -> jax.Array:
    """Decode low-even E2M1 (*rows, K/2) with E4M3FN scales (*rows, K/16)."""
    codes, scale_bits = _planes(codes, scale_bits, 8)
    pairs = jnp.stack((codes & 15, codes >> 4), axis=-1)
    q = pairs.reshape(*scale_bits.shape, 16)
    mag = q & 7
    scale_bits = scale_bits[..., None]
    scale = (scale_bits & 127).view(jnp.float8_e4m3fn).astype(jnp.bfloat16)

    # Two exact frames of reference: codes 1,2,4,6 shift S/2 by 0,1,2,3;
    # codes 3,5,7 shift 3S/2 by 0,1,2. Nonzero finite products are normal.
    half = scale * jnp.bfloat16(0.5)
    three_halves = scale * jnp.bfloat16(1.5)
    use_three = (mag >= 3) & ((mag & 1) != 0)
    base = jnp.where(use_three, three_halves, half)
    shift = (mag >> 1) - use_three.astype(jnp.uint8)
    bits = base.view(jnp.uint16) + (shift.astype(jnp.uint16) << 7)
    bits = jnp.where((mag == 0) | (scale == 0), 0, bits)
    negative = (q >= 8) ^ (scale_bits >= 128)
    result = _signed_bf16(bits, negative, (scale_bits & 127) == 127)
    return result.reshape(*codes.shape[:-1], codes.shape[-1] * 2)


def decode_mxfp8(codes: jax.Array, scale_bits: jax.Array) -> jax.Array:
    """Decode E4M3FN (*rows, K) with UE8M0 scales (*rows, K/32).

    Scale 0 means 2**-127, not zero; 255 means NaN. Round underflow to
    nearest-even (including signed zero) and overflow to signed infinity.
    """
    codes, scale_bits = _planes(codes, scale_bits, 32)
    q = codes.reshape(*scale_bits.shape, 32)
    scale_bits = scale_bits[..., None]
    # Widening normalizes E4M3FN subnormals exactly. Adjust the BF16 biased
    # exponent in signed arithmetic: even valid inputs can cross both limits.
    value = (q & 127).view(jnp.float8_e4m3fn).astype(jnp.bfloat16)
    bits = value.view(jnp.uint16).astype(jnp.int32)
    exponent = (bits >> 7) + scale_bits.astype(jnp.int32) - 127
    fraction = bits & 127
    normal = jnp.minimum((exponent << 7) | fraction, 0x7F80)

    # Below the normal range, shift the hidden bit into the fraction. Add
    # half a discarded unit minus one, plus the retained low bit for ties.
    # The smallest nonzero product is 2**-136, at most ten shifts.
    shift = jnp.clip(1 - exponent, 1, 10)
    significand = 128 | fraction
    bias = (1 << (shift - 1)) - 1 + ((significand >> shift) & 1)
    subnormal = (significand + bias) >> shift
    magnitude = jnp.where(exponent <= 0, subnormal, normal)
    magnitude = jnp.where(bits == 0, 0, magnitude)
    nan = ((q & 127) == 127) | (scale_bits == 255)
    return _signed_bf16(magnitude, q >= 128, nan).reshape(codes.shape)
