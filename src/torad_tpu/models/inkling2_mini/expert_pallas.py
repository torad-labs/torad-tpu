"""Selected-expert Mini NVFP4 projection on TPU, in original checkpoint order."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_BLOCK_N = 1152
_STRIP_N = 384


def _bases(scale):
    """Exact BF16 frames for |S|/2 and 3|S|/2. Carry the sign in the first."""
    magnitude = scale & 127
    exponent, fraction = magnitude >> 3, magnitude & 7
    # Bias conversion for half the scale: 127 - 7 - 1. E4M3 subnormals
    # have S = fraction / 512, still normal in FP32 and BF16.
    bits = ((exponent + 119) << 23) | (fraction << 20)
    normal = lax.bitcast_convert_type(bits, jnp.float32)
    subnormal = fraction.astype(jnp.float32) * jnp.float32(2.0**-10)
    half = jnp.where(exponent == 0, subnormal, normal)
    triple = jnp.float32(3) * half
    a = lax.bitcast_convert_type(half, jnp.int32) >> 16
    b = lax.bitcast_convert_type(triple, jnp.int32) >> 16
    return jnp.where(magnitude == 127, 0x7FC0, a | ((scale & 128) << 8)), b


def _word(code, half, triple):
    # E2M1 magnitudes 3, 5, 7 use the triple frame; each exponent step
    # adds 128 to the BF16 word. Restore the sign even for a zero product.
    m = code & 7
    use_triple = (m >= 3) & ((m & 1) != 0)
    raw = jnp.where(use_triple, triple - 128, half) + ((m >> 1) << 7)
    magnitude = jnp.where((m == 0) | (half == 0), 0, raw)
    return magnitude | ((code & 8) << 12)


def _pairs(packed, signed_half, triple):
    # Apply the scale sign to both BF16 words, including signed zero.
    half = signed_half & 0x7FFF
    low = _word(packed & 15, half, triple)
    high = _word(packed >> 4, half, triple)
    sign = signed_half & 0x8000
    pairs = (low | (high << 16)) ^ (sign | (sign << 16))
    return jnp.where(half == 0x7FC0, 0x7FC07FC0, pairs)


def _activation(codes, scale_bits):
    # Expand one pair of frames per eight bytes, shared by both nibbles.
    a, b = _bases(scale_bits.astype(jnp.int32))
    frames = jnp.repeat(a | (b << 16), 8, axis=1)
    half, triple = frames & 0xFFFF, frames >> 16
    pairs = _pairs(codes.astype(jnp.int32), half, triple)
    return lax.bitcast_convert_type(pairs, jnp.bfloat16).reshape(len(codes), -1)


def _kernel(x_ref, codes_ref, scales_ref, out_ref, staged_ref, wt_ref):
    """Fill a VMEM weight tile across ordered strips; never split the K dot."""
    strip = pl.program_id(1)
    dst = pl.dslice(strip * _STRIP_N, _STRIP_N)
    groups = staged_ref.shape[0]
    chunks, tail = divmod(groups, 32)

    # Widen at aligned uint8 boundaries before reading 16 int32 groups at a time.
    def stage(i, _):
        rows = pl.dslice(i * 32, 32)
        staged_ref[rows, :] = scales_ref[rows, :].astype(jnp.int32)

    lax.fori_loop(0, chunks, stage, None)
    if tail:
        start = 32 * chunks
        staged_ref[start:groups, :] = scales_ref[start:groups, :].astype(jnp.int32)

    def decode_panel(t, _):
        # Transpose just 128 packed bytes per row, not their BF16 expansion.
        packed = codes_ref[:, pl.dslice(t * 128, 128)]
        codes = lax.transpose(packed.astype(jnp.int32), (1, 0))
        a, b = _bases(staged_ref[pl.dslice(t * 16, 16), :])
        for r in range(16):
            p = codes[8 * r : 8 * r + 8, :]
            half = jnp.broadcast_to(a[r : r + 1, :], p.shape)
            triple = jnp.broadcast_to(b[r : r + 1, :], p.shape)
            # TPU bitcast splits on the penultimate axis, low (even K) first.
            values = pltpu.bitcast(_pairs(p, half, triple), jnp.bfloat16)
            wt_ref[pl.dslice(256 * t + 16 * r, 16), dst] = values

    lax.fori_loop(0, wt_ref.shape[0] // 256, decode_panel, None)

    @pl.when(strip == _BLOCK_N // _STRIP_N - 1)
    def finish():
        out_ref[...] = lax.dot(
            x_ref[...], wt_ref[:x_ref.shape[1], :],
            precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32,
        )


def nvfp4_projection(
    activation_codes,
    activation_scale_bits,
    activation_amax,
    activation_denominator,
    weight_codes,
    weight_scale_bits,
    weight_amax,
    weight_denominator,
):
    """Project a singleton or a 128-row group against one 2304-row expert.

    The ordered strips build the same weight block for every activation row.
    Activation maxima are per row and the denominator may be shared. Expert
    factors are scalar. Scale only the completed FP32 accumulators.
    """
    m = len(activation_codes)
    n, packed = weight_codes.shape
    k = packed * 2
    k_work = ((k + 255) // 256) * 256
    groups = k_work // 16
    strips = _BLOCK_N // _STRIP_N
    activation = _activation(activation_codes, activation_scale_bits)
    scales = lax.transpose(weight_scale_bits, (1, 0))
    # Complete the last packed panel only. The MXU sees the original K.
    if k_work != k:
        weight_codes = jnp.pad(weight_codes, ((0, 0), (0, k_work // 2 - packed)))
        scales = jnp.pad(scales, ((0, groups - k // 16), (0, 0)))

    vmem = pltpu.MemorySpace.VMEM
    accumulated = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        grid=(n // _BLOCK_N, strips),
        in_specs=(
            pl.BlockSpec((m, k), lambda i, j: (0, 0), memory_space=vmem),
            pl.BlockSpec((_STRIP_N, k_work // 2), lambda i, j: (i * strips + j, 0), memory_space=vmem),
            pl.BlockSpec((groups, _STRIP_N), lambda i, j: (0, i * strips + j), memory_space=vmem),
        ),
        out_specs=pl.BlockSpec((m, _BLOCK_N), lambda i, j: (0, i), memory_space=vmem),
        scratch_shapes=(
            pltpu.VMEM((groups, _STRIP_N), jnp.int32),
            pltpu.VMEM((k_work, _BLOCK_N), jnp.bfloat16),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
    )(activation, weight_codes, scales)

    # Keep each source FP32 rounding boundary, including reciprocal before multiply.
    if m > 1:
        activation_amax = jnp.reshape(activation_amax, (m, 1))
        activation_denominator = jnp.reshape(activation_denominator, (-1, 1))
    accumulated = lax.optimization_barrier(accumulated)
    maxima = lax.optimization_barrier(activation_amax * weight_amax)
    denom = lax.optimization_barrier(activation_denominator * weight_denominator)
    reciprocal = lax.optimization_barrier(jnp.float32(1) / denom)
    alpha = lax.optimization_barrier(maxima * reciprocal)
    scaled = lax.optimization_barrier(accumulated * alpha)
    return scaled.astype(jnp.bfloat16)
