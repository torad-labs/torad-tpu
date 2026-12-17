"""Batched 4-chip EP=4 Pallas MoE kernels for Inkling 2 Mini (NVFP4 layers 0..19 & MXFP8 layers 20..23).

Preserves the official checkpoint's original packed NVFP4 (E2M1 + E4M3FN 1x16 + FP32 amax/denom)
and MXFP8 (E4M3FN + UE8M0 1x32) weights and exact activation arithmetic (Four Over Six MAE for
NVFP4, UE8M0 for MXFP8) with zero requantization.

Production dispatch uses the packed kernels in `kernels_fast`: the small kernel
deduplicates experts in SMEM, while batched routing sorts only metadata and
moves local rows by DMA. The pure-JAX reference uses `pack_mini_ep4_tiles`
independently of both. All paths sum weighted W2 outputs in FP32 before the
final BF16 conversion.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.models.inkling2_mini.expert_pallas import _bases as _nvfp4_bases
from torad_tpu.models.inkling2_mini.expert_pallas import _pairs as _nvfp4_pairs
from torad_tpu.models.inkling2_mini.kernels_fast import (
    mini_ep4_fused_batched_moe_pallas,
    mini_ep4_fused_router_small_moe_pallas,
    mini_ep4_fused_small_moe_pallas,
    quantize_dequantize_mxfp8_bf16,
    quantize_dequantize_nvfp4_bf16,
)
from torad_tpu.models.inkling2_mini.packed import decode_mxfp8, decode_nvfp4
from torad_tpu.models.inkling2_mini.spec import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
    MXFP8_W2_GROUPS_PAD32,
    MXFP8_W13_GROUPS_PAD32,
    NVFP4_W2_GROUPS_PAD32,
    NVFP4_W2_K_WORK_PACKED,
    NVFP4_W13_GROUPS_PAD32,
)

_BLOCK_N = 1152
_STRIP_N = 384
_NUM_STRIPS = _BLOCK_N // _STRIP_N  # 3

MINI_MOE_TILE_BUCKETS: tuple[int, ...] = (
    8, 16, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 224, 256, 288, 320,
)


def _is_tpu_interpret_active() -> bool:
    try:
        from jax._src import config as jax_config

        return jax_config.pallas_tpu_interpret_mode_context_manager.value is not None
    except (AttributeError, ImportError):
        return False


def _should_use_pallas(use_pallas: bool | None) -> bool:
    if use_pallas is not None:
        return bool(use_pallas)
    if jax.default_backend() == "tpu":
        return True
    try:
        ad = jax.sharding.get_abstract_mesh().abstract_device
        if ad is not None and "TPU" in str(getattr(ad, "device_kind", "")).upper():
            return True
    except (AttributeError, RuntimeError):
        return _is_tpu_interpret_active()
    return _is_tpu_interpret_active()


def _mosaic_cparams(dimension_semantics: tuple[str, ...]) -> pltpu.CompilerParams:
    is_interp = _is_tpu_interpret_active()
    try:
        return pltpu.CompilerParams(
            dimension_semantics=dimension_semantics,
            disable_bounds_checks=(not is_interp),
        )
    except TypeError:
        return pltpu.CompilerParams(dimension_semantics=dimension_semantics)


def choose_mini_tile_rows(n_tokens: int) -> int:
    """Choose MXU-aligned ragged-tile row height for Mini's E_loc=32 experts/chip."""
    if n_tokens <= 8:
        return 8
    if n_tokens <= 128:
        return 16
    if n_tokens <= 384:
        return 32
    return 64


def choose_mini_max_tiles(
    n_tokens: int,
    k_top: int = 8,
    experts_per_chip: int | None = None,
    *,
    tile_rows: int | None = None,
) -> int:
    """Exact worst-case tile count upper bound so zero local routes are ever dropped."""
    tr = choose_mini_tile_rows(n_tokens) if tile_rows is None else int(tile_rows)
    if tr < 8 or tr % 8 != 0:
        raise ValueError(f"tile_rows={tr} must be >= 8 and divisible by 8")
    n_assign = n_tokens * k_top
    need = min(n_assign, experts_per_chip + n_assign // tr)
    for b in MINI_MOE_TILE_BUCKETS:
        if b >= need:
            return b
    return ((need + 31) // 32) * 32


# ---------------------------------------------------------------------------
# Weight Pre-Packing Helpers (Zero Requantization, Pre-Transposed Pad32 Scales)
# ---------------------------------------------------------------------------
def prepare_nvfp4_weights_for_pallas(
    codes: jax.Array,
    scales: jax.Array,
    *,
    is_w2: bool,
) -> tuple[jax.Array, jax.Array]:
    """Pre-transpose NVFP4 scales and pad K_work / groups to TPU DMA multiples.

    Input:
      - codes: `(..., 2304, 1152)` (w13) or `(..., 2304, 576)` (w2) uint8
      - scales: `(..., 2304, 144)` (w13) or `(..., 2304, 72)` (w2) uint8
    Output:
      - codes_out: `(..., 2304, 1152)` or `(..., 2304, 640)` uint8
      - scales_out: `(..., 160, 2304)` or `(..., 96, 2304)` uint8
    """
    target_k = NVFP4_W2_K_WORK_PACKED if is_w2 else codes.shape[-1]
    target_g = NVFP4_W2_GROUPS_PAD32 if is_w2 else NVFP4_W13_GROUPS_PAD32
    pad_k = target_k - codes.shape[-1]
    if pad_k > 0:
        codes = jnp.pad(codes, [(0, 0)] * (codes.ndim - 1) + [(0, pad_k)])
    scales_t = jnp.swapaxes(scales, -2, -1)
    pad_g = target_g - scales_t.shape[-2]
    if pad_g > 0:
        scales_t = jnp.pad(scales_t, [(0, 0)] * (scales_t.ndim - 2) + [(0, pad_g), (0, 0)])
    return codes, scales_t


def prepare_mxfp8_weights_for_pallas(
    codes: jax.Array,
    scales: jax.Array,
    *,
    is_w2: bool,
) -> tuple[jax.Array, jax.Array]:
    """Pre-transpose MXFP8 scales and pad groups to TPU 32-row DMA multiples.

    Input:
      - codes: `(..., 2304, 2304)` (w13) or `(..., 2304, 1152)` (w2) uint8
      - scales: `(..., 2304, 72)` (w13) or `(..., 2304, 36)` (w2) uint8
    Output:
      - codes_out: unchanged `(..., 2304, K)` uint8
      - scales_out: `(..., 96, 2304)` (w13) or `(..., 64, 2304)` (w2) uint8
    """
    target_g = MXFP8_W2_GROUPS_PAD32 if is_w2 else MXFP8_W13_GROUPS_PAD32
    scales_t = jnp.swapaxes(scales, -2, -1)
    pad_g = target_g - scales_t.shape[-2]
    if pad_g > 0:
        scales_t = jnp.pad(scales_t, [(0, 0)] * (scales_t.ndim - 2) + [(0, pad_g), (0, 0)])
    return codes, scales_t


# ---------------------------------------------------------------------------
# Bit-Exact VPU Integer MXFP8 Decoder (E4M3FN + UE8M0 -> 16-bit BF16 Word)
# ---------------------------------------------------------------------------
def _mxfp8_bf16_bits(code: jax.Array, scale: jax.Array) -> jax.Array:
    """Bit-exact decode of int32 E4M3FN `code` (0..255) and UE8M0 `scale` (0..255) -> uint16 BF16 bits in int32.

    Matches `torad_tpu.models.inkling2_mini.packed.decode_mxfp8` for all 65,536 (code, scale) pairs,
    including E4M3FN subnormals, UE8M0 underflow round-to-nearest-even, overflow to inf,
    signed zeros, and canonical quiet NaN (`0x7FC0`).
    """
    mag_code = code & 127
    exp4 = mag_code >> 3
    man3 = mag_code & 7
    # Subnormal E4M3FN: man3 * 2^-9 -> exact normal FP32/BF16 (or 0 when man3 == 0).
    sub_f32 = man3.astype(jnp.float32) * jnp.float32(2.0**-9)
    sub_bf16 = lax.bitcast_convert_type(sub_f32, jnp.int32) >> 16
    norm_bf16 = ((exp4 + 120) << 7) | (man3 << 4)
    raw_bf16 = jnp.where(exp4 == 0, sub_bf16, norm_bf16)

    exponent = (raw_bf16 >> 7) + scale - 127
    fraction = raw_bf16 & 127
    normal = jnp.minimum((exponent << 7) | fraction, 0x7F80)

    shift = jnp.clip(1 - exponent, 1, 10)
    significand = 128 | fraction
    bias = (1 << (shift - 1)) - 1 + ((significand >> shift) & 1)
    subnormal = (significand + bias) >> shift
    magnitude = jnp.where(exponent <= 0, subnormal, normal)
    magnitude = jnp.where(raw_bf16 == 0, 0, magnitude)

    signed = magnitude | ((code & 128) << 8)
    is_nan = (mag_code == 127) | (scale == 255)
    return jnp.where(is_nan, 0x7FC0, signed)


# ---------------------------------------------------------------------------
# Pure-JAX Zero-Sync EP=4 Ragged-Tile Packer
# ---------------------------------------------------------------------------
class PackedMiniTiles(NamedTuple):
    tile_x: jax.Array          # (S, TR, K) bf16
    tile_x_amax: jax.Array     # (S, TR) float32 (ones for MXFP8)
    tile_rw: jax.Array         # (S, TR) float32
    tile_exp_ids: jax.Array    # (S,) int32 (monotonically non-decreasing local expert IDs)
    tile_valid: jax.Array      # (S, TR) bool
    n_active_tiles: jax.Array  # () int32
    tok_slot_idx: jax.Array    # (T, K_top) int32
    tok_slot_valid: jax.Array  # (T, K_top) bool


def pack_mini_ep4_tiles(
    x_bf16: jax.Array,
    x_amax: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    chip_rank: jax.Array | int,
    experts_per_chip: int | None = None,
    max_tiles: int,
    tile_rows: int,
) -> PackedMiniTiles:
    """Pack tokens routed to local experts `[chip_rank*E_loc, (chip_rank+1)*E_loc)` into `(S, TR, K)` tiles.

    Zero host sync; skips padded/zero-weight routes; preserves exact per-slot FP32 route weights
    and produces a bijective inverse map `(tok_slot_idx, tok_slot_valid)` for scatter-free combine.
    """
    n_tok = int(x_bf16.shape[0])
    k_top = int(topk_ids.shape[1])
    n_assign = n_tok * k_top

    flat_tok = jnp.repeat(jnp.arange(n_tok, dtype=jnp.int32), k_top)
    flat_exp = topk_ids.reshape(-1).astype(jnp.int32)
    flat_rw = topk_weights.reshape(-1).astype(jnp.float32)

    exp_lo = jnp.asarray(chip_rank, dtype=jnp.int32) * experts_per_chip
    exp_hi = exp_lo + experts_per_chip
    # Zero route weight produces exact zero W2 input (0 * act = 0 -> quantizes to 0).
    is_local = (flat_rw != 0.0) & (flat_exp >= exp_lo) & (flat_exp < exp_hi)
    local_exp = jnp.where(is_local, flat_exp - exp_lo, experts_per_chip)

    order = jnp.argsort(local_exp, stable=True)
    sorted_exp = local_exp[order]
    sorted_tok = flat_tok[order]
    sorted_rw = flat_rw[order]
    sorted_valid = sorted_exp < experts_per_chip

    counts = jnp.zeros((experts_per_chip + 1,), dtype=jnp.int32).at[sorted_exp].add(
        sorted_valid.astype(jnp.int32)
    )
    exp_counts = counts[:experts_per_chip]
    exp_tiles = (exp_counts + tile_rows - 1) // tile_rows
    n_active_tiles = jnp.minimum(jnp.sum(exp_tiles), jnp.int32(max_tiles))
    exp_tile_start = jnp.cumsum(exp_tiles) - exp_tiles
    exp_assign_start = jnp.cumsum(exp_counts) - exp_counts

    safe_exp = jnp.minimum(sorted_exp, experts_per_chip - 1)
    rank_in_exp = jnp.arange(n_assign, dtype=jnp.int32) - exp_assign_start[safe_exp]
    tile_idx = exp_tile_start[safe_exp] + (rank_in_exp // tile_rows)
    row_in_tile = rank_in_exp % tile_rows

    keep = sorted_valid & (tile_idx < max_tiles)
    flat_dst = jnp.where(keep, tile_idx * tile_rows + row_in_tile, max_tiles * tile_rows)

    buf_slots = max_tiles * tile_rows + 1
    dst_tok = jnp.full((buf_slots,), n_tok, dtype=jnp.int32).at[flat_dst].set(
        jnp.where(keep, sorted_tok, n_tok)
    )[:-1]
    dst_rw = jnp.zeros((buf_slots,), dtype=jnp.float32).at[flat_dst].set(
        jnp.where(keep, sorted_rw, 0.0)
    )[:-1]
    dst_valid = jnp.zeros((buf_slots,), dtype=jnp.bool_).at[flat_dst].set(keep)[:-1]

    tile_exp_ids = jnp.zeros((max_tiles + 1,), dtype=jnp.int32).at[
        jnp.where(keep, tile_idx, max_tiles)
    ].set(safe_exp)[:-1]

    tile_tok_idx = dst_tok.reshape(max_tiles, tile_rows)
    tile_valid = dst_valid.reshape(max_tiles, tile_rows)
    tile_rw = dst_rw.reshape(max_tiles, tile_rows)

    safe_tok_idx = jnp.minimum(tile_tok_idx, max(n_tok - 1, 0))
    tile_x = jnp.where(tile_valid[:, :, None], x_bf16[safe_tok_idx], jnp.bfloat16(0))
    tile_x_amax = jnp.where(tile_valid, x_amax[safe_tok_idx], jnp.float32(0.0))

    inv_raw = (
        jnp.full((n_assign,), -1, dtype=jnp.int32)
        .at[order]
        .set(jnp.where(keep, flat_dst, jnp.int32(-1)))
        .reshape(n_tok, k_top)
    )
    tok_slot_valid = inv_raw >= 0
    tok_slot_idx = jnp.maximum(inv_raw, 0)
    return PackedMiniTiles(
        tile_x=tile_x,
        tile_x_amax=tile_x_amax,
        tile_rw=tile_rw,
        tile_exp_ids=tile_exp_ids,
        tile_valid=tile_valid,
        n_active_tiles=n_active_tiles,
        tok_slot_idx=tok_slot_idx,
        tok_slot_valid=tok_slot_valid,
    )


# ---------------------------------------------------------------------------
# Dual-TC Batched NVFP4 Pallas Kernel (Layers 0..19)
# ---------------------------------------------------------------------------
def _nvfp4_batched_kernel_body(
    # Scalar prefetch (SMEM)
    exp_ids_ref,
    layer_idx_ref,
    n_active_ref,
    # HBM refs (MemorySpace.HBM / ANY)
    x_hbm,          # (S, TR, K) bf16
    alpha_hbm,      # (S, TR, 128) f32
    w_codes_hbm,    # (L, E_loc, 2304, K_work // 2) uint8
    w_scales_hbm,   # (L, E_loc, G_pad32, 2304) uint8
    out_hbm,        # (S, TR, 2304) bf16
    # Scratch (VMEM / SMEM / DMA semaphores)
    x_vmem,         # (TR, K) bf16
    alpha_vmem,     # (TR, 128) f32
    codes_vmem,     # (_STRIP_N, K_work // 2) uint8
    scales_vmem,    # (G_pad32, _STRIP_N) uint8
    staged_vmem,    # (G_pad32, _STRIP_N) int32
    wt_vmem,        # (K_work, _BLOCK_N) bf16
    out_vmem,       # (TR, _BLOCK_N) bf16
    prev_exp_smem,  # (1,) int32 SMEM
    sem,            # DMA semaphore (4,)
    *,
    k_real: int,
    k_work: int,
    g_pad32: int,
):
    tc_id = pl.program_id(0)
    tile_idx = pl.program_id(1)
    n_active = n_active_ref[0]

    @pl.when(tile_idx == 0)
    def _init_prev():
        prev_exp_smem[0] = jnp.int32(-1)

    @pl.when(tile_idx < n_active)
    def _run_active_tile():
        layer = layer_idx_ref[0]
        exp = exp_ids_ref[tile_idx]
        n_base = tc_id * _BLOCK_N

        # Start async HBM -> VMEM load for tile activations and row outer scales.
        rx = pltpu.make_async_copy(x_hbm.at[tile_idx], x_vmem, sem.at[0])
        ra = pltpu.make_async_copy(alpha_hbm.at[tile_idx], alpha_vmem, sem.at[1])
        rx.start()
        ra.start()

        # Reload and decode expert weights ONLY when expert changes from previous tile.
        need_weights = exp != prev_exp_smem[0]

        @pl.when(need_weights)
        def _load_and_decode_weights():
            prev_exp_smem[0] = exp
            chunks = g_pad32 // 32
            for strip in range(_NUM_STRIPS):
                n_off = n_base + strip * _STRIP_N
                rc = pltpu.make_async_copy(
                    w_codes_hbm.at[layer, exp, pl.ds(n_off, _STRIP_N), :],
                    codes_vmem,
                    sem.at[2],
                )
                rs = pltpu.make_async_copy(
                    w_scales_hbm.at[layer, exp, :, pl.ds(n_off, _STRIP_N)],
                    scales_vmem,
                    sem.at[3],
                )
                rc.start()
                rs.start()
                rs.wait()
                # Widen uint8 scales in exact 32-row aligned TPU chunks (zero unaligned tail).
                for c in range(chunks):
                    rows = pl.ds(c * 32, 32)
                    staged_vmem[rows, :] = scales_vmem[rows, :].astype(jnp.int32)

                rc.wait()
                dst = pl.ds(strip * _STRIP_N, _STRIP_N)

                def _decode_panel(t, _, dst=dst):
                    packed = codes_vmem[:, pl.ds(t * 128, 128)]
                    codes = lax.transpose(packed.astype(jnp.int32), (1, 0))
                    a, b = _nvfp4_bases(staged_vmem[pl.ds(t * 16, 16), :])
                    for r in range(16):
                        p = codes[8 * r : 8 * r + 8, :]
                        half = jnp.broadcast_to(a[r : r + 1, :], p.shape)
                        triple = jnp.broadcast_to(b[r : r + 1, :], p.shape)
                        values = pltpu.bitcast(_nvfp4_pairs(p, half, triple), jnp.bfloat16)
                        wt_vmem[pl.ds(256 * t + 16 * r, 16), dst] = values

                lax.fori_loop(0, k_work // 256, _decode_panel, None)

        rx.wait()
        ra.wait()

        acc = lax.dot(
            x_vmem[...],
            wt_vmem[:k_real, :],
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
        alpha_tile = alpha_vmem[...]  # (TR, 128) f32, constant across cols
        # Multiply each 128-col strip by alpha_tile without cross-lane broadcast permutes.
        for c_blk in range(_BLOCK_N // 128):
            c0 = c_blk * 128
            out_vmem[:, pl.ds(c0, 128)] = (acc[:, c0 : c0 + 128] * alpha_tile).astype(jnp.bfloat16)

        wo = pltpu.make_async_copy(
            out_vmem,
            out_hbm.at[tile_idx, :, pl.ds(n_base, _BLOCK_N)],
            sem.at[0],
        )
        wo.start()
        wo.wait()


def nvfp4_batched_expert_projection(
    tile_x: jax.Array,         # (S, TR, K) bf16 (exact NVFP4-decoded activations)
    tile_x_amax: jax.Array,    # (S, TR) f32
    x_denom: jax.Array,        # () f32
    tile_exp_ids: jax.Array,   # (S,) int32
    n_active_tiles: jax.Array, # () int32
    w_codes: jax.Array,        # (L, E_loc, 2304, K_work // 2) uint8
    w_scales: jax.Array,       # (L, E_loc, G_pad32, 2304) uint8
    w_amax: jax.Array,         # (L, E_loc) f32
    w_denom: jax.Array,        # (L,) f32
    layer_idx: jax.Array | int,
    *,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Batched NVFP4 expert projection for all active ragged tiles -> `(S, TR, 2304)` bf16."""
    n_tiles, tile_rows, k_real = tile_x.shape
    k_work = w_codes.shape[-1] * 2
    g_pad32 = w_scales.shape[-2]
    layer_i = jnp.asarray(layer_idx, dtype=jnp.int32)
    exp_ids = tile_exp_ids.astype(jnp.int32)
    n_active = jnp.asarray(n_active_tiles, dtype=jnp.int32)

    # Exact FP32 outer scale: (x_amax * w_amax) * (1.0 / (x_denom * w_denom)).
    w_amax_tile = w_amax[layer_i, exp_ids]  # (S,)
    w_denom_l = w_denom[layer_i]            # ()
    denom = lax.optimization_barrier(jnp.asarray(x_denom, jnp.float32) * w_denom_l)
    recip = lax.optimization_barrier(jnp.float32(1.0) / denom)
    maxima = lax.optimization_barrier(tile_x_amax.astype(jnp.float32) * w_amax_tile[:, None])
    alpha = lax.optimization_barrier(maxima * recip)  # (S, TR) f32

    if not _should_use_pallas(use_pallas):
        return _nvfp4_batched_expert_jax(
            tile_x, alpha, exp_ids, n_active, w_codes, w_scales, layer_i, k_real=k_real
        )

    alpha_128 = jnp.broadcast_to(alpha[:, :, None], (n_tiles, tile_rows, 128))
    kernel = functools.partial(
        _nvfp4_batched_kernel_body,
        k_real=k_real,
        k_work=k_work,
        g_pad32=g_pad32,
    )
    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(2, n_tiles),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((tile_rows, k_real), jnp.bfloat16),
                pltpu.VMEM((tile_rows, 128), jnp.float32),
                pltpu.VMEM((_STRIP_N, k_work // 2), jnp.uint8),
                pltpu.VMEM((g_pad32, _STRIP_N), jnp.uint8),
                pltpu.VMEM((g_pad32, _STRIP_N), jnp.int32),
                pltpu.VMEM((k_work, _BLOCK_N), jnp.bfloat16),
                pltpu.VMEM((tile_rows, _BLOCK_N), jnp.bfloat16),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.SemaphoreType.DMA((4,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((n_tiles, tile_rows, 2 * _BLOCK_N), jnp.bfloat16),
        compiler_params=_mosaic_cparams(("parallel", "arbitrary")),
    )(
        exp_ids,
        layer_i.reshape(1),
        n_active.reshape(1),
        tile_x.astype(jnp.bfloat16),
        alpha_128,
        w_codes,
        w_scales,
    )
    return out


def _nvfp4_batched_expert_jax(
    tile_x: jax.Array,
    alpha: jax.Array,
    exp_ids: jax.Array,
    n_active: jax.Array,
    w_codes: jax.Array,
    w_scales: jax.Array,
    layer_i: jax.Array,
    *,
    k_real: int,
) -> jax.Array:
    """Bit-exact pure-JAX CPU fallback for `nvfp4_batched_expert_projection`."""
    n_tiles = tile_x.shape[0]
    g_real = k_real // 16
    k_packed = k_real // 2
    codes_l = w_codes[layer_i]    # (E_loc, 2304, K_work//2)
    scales_l = w_scales[layer_i]  # (E_loc, G_pad32, 2304)

    def _run_one(i, inputs):
        x_t, a_t, e_t = inputs

        def _compute():
            c_e = codes_l[e_t, :, :k_packed]
            s_e = jnp.swapaxes(scales_l[e_t, :g_real, :], 0, 1)  # (2304, g_real)
            w_bf16 = decode_nvfp4(c_e, s_e)  # (2304, k_real)
            acc = lax.dot_general(
                x_t, w_bf16, (((1,), (1,)), ((), ())),
                precision=lax.Precision.DEFAULT,
                preferred_element_type=jnp.float32,
            )
            return (acc * a_t[:, None]).astype(jnp.bfloat16)

        return lax.cond(
            i < n_active,
            _compute,
            lambda: jnp.zeros((x_t.shape[0], codes_l.shape[1]), jnp.bfloat16),
        )

    return jax.vmap(_run_one)(jnp.arange(n_tiles, dtype=jnp.int32), (tile_x, alpha, exp_ids))


# ---------------------------------------------------------------------------
# Dual-TC Batched MXFP8 Pallas Kernel (Layers 20..23)
# ---------------------------------------------------------------------------
def _mxfp8_batched_kernel_body(
    # Scalar prefetch (SMEM)
    exp_ids_ref,
    layer_idx_ref,
    n_active_ref,
    # HBM refs
    x_hbm,          # (S, TR, K) bf16
    w_codes_hbm,    # (L, E_loc, 2304, K) uint8
    w_scales_hbm,   # (L, E_loc, G_pad32, 2304) uint8
    out_hbm,        # (S, TR, 2304) bf16
    # Scratch
    x_vmem,         # (TR, K) bf16
    codes_vmem,     # (_STRIP_N, K) uint8
    scales_vmem,    # (G_pad32, _STRIP_N) uint8
    staged_vmem,    # (G_pad32, _STRIP_N) int32
    wt_vmem,        # (K, _BLOCK_N) bf16
    out_vmem,       # (TR, _BLOCK_N) bf16
    prev_exp_smem,  # (1,) int32 SMEM
    sem,            # DMA semaphore (4,)
    *,
    k_real: int,
    g_pad32: int,
):
    tc_id = pl.program_id(0)
    tile_idx = pl.program_id(1)
    n_active = n_active_ref[0]

    @pl.when(tile_idx == 0)
    def _init_prev():
        prev_exp_smem[0] = jnp.int32(-1)

    @pl.when(tile_idx < n_active)
    def _run_active_tile():
        layer = layer_idx_ref[0]
        exp = exp_ids_ref[tile_idx]
        n_base = tc_id * _BLOCK_N

        rx = pltpu.make_async_copy(x_hbm.at[tile_idx], x_vmem, sem.at[0])
        rx.start()

        need_weights = exp != prev_exp_smem[0]

        @pl.when(need_weights)
        def _load_and_decode_weights():
            prev_exp_smem[0] = exp
            chunks = g_pad32 // 32
            for strip in range(_NUM_STRIPS):
                n_off = n_base + strip * _STRIP_N
                rc = pltpu.make_async_copy(
                    w_codes_hbm.at[layer, exp, pl.ds(n_off, _STRIP_N), :],
                    codes_vmem,
                    sem.at[2],
                )
                rs = pltpu.make_async_copy(
                    w_scales_hbm.at[layer, exp, :, pl.ds(n_off, _STRIP_N)],
                    scales_vmem,
                    sem.at[3],
                )
                rc.start()
                rs.start()
                rs.wait()
                for c in range(chunks):
                    rows = pl.ds(c * 32, 32)
                    staged_vmem[rows, :] = scales_vmem[rows, :].astype(jnp.int32)

                rc.wait()
                dst = pl.ds(strip * _STRIP_N, _STRIP_N)

                # Decode 256-row K superpanels (8 aligned scale rows per read) + optional 128-row tail.
                n_256 = k_real // 256

                def _decode_256(t, _, dst=dst):
                    sc_8 = staged_vmem[pl.ds(t * 8, 8), :]  # (8, 384) int32 (8-sublane aligned)
                    for sub in range(2):
                        packed = codes_vmem[:, pl.ds(t * 256 + sub * 128, 128)]
                        codes = lax.transpose(packed.astype(jnp.int32), (1, 0))  # (128, 384)
                        for g in range(4):
                            c_grp = codes[32 * g : 32 * g + 32, :]
                            sc = jnp.broadcast_to(sc_8[4 * sub + g : 4 * sub + g + 1, :], c_grp.shape)
                            bf_bits = _mxfp8_bf16_bits(c_grp, sc)
                            wt_vmem[pl.ds(256 * t + 128 * sub + 32 * g, 32), dst] = (
                                lax.bitcast_convert_type(bf_bits << 16, jnp.float32).astype(
                                    jnp.bfloat16
                                )
                            )

                lax.fori_loop(0, n_256, _decode_256, None)
                if k_real % 256 != 0:
                    sc_tail = staged_vmem[pl.ds(n_256 * 8, 8), :]  # (8, 384) aligned read, use [0:4]
                    packed = codes_vmem[:, pl.ds(n_256 * 256, 128)]
                    codes = lax.transpose(packed.astype(jnp.int32), (1, 0))
                    for g in range(4):
                        c_grp = codes[32 * g : 32 * g + 32, :]
                        sc = jnp.broadcast_to(sc_tail[g : g + 1, :], c_grp.shape)
                        bf_bits = _mxfp8_bf16_bits(c_grp, sc)
                        wt_vmem[pl.ds(256 * n_256 + 32 * g, 32), dst] = (
                            lax.bitcast_convert_type(bf_bits << 16, jnp.float32).astype(
                                jnp.bfloat16
                            )
                        )

        rx.wait()
        acc = lax.dot(
            x_vmem[...],
            wt_vmem[...],
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
        out_vmem[...] = acc.astype(jnp.bfloat16)

        wo = pltpu.make_async_copy(
            out_vmem,
            out_hbm.at[tile_idx, :, pl.ds(n_base, _BLOCK_N)],
            sem.at[0],
        )
        wo.start()
        wo.wait()


def mxfp8_batched_expert_projection(
    tile_x: jax.Array,         # (S, TR, K) bf16 (exact MXFP8-decoded activations)
    tile_exp_ids: jax.Array,   # (S,) int32
    n_active_tiles: jax.Array, # () int32
    w_codes: jax.Array,        # (L, E_loc, 2304, K) uint8
    w_scales: jax.Array,       # (L, E_loc, G_pad32, 2304) uint8
    layer_idx: jax.Array | int,
    *,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Batched MXFP8 expert projection for all active ragged tiles -> `(S, TR, 2304)` bf16."""
    n_tiles, tile_rows, k_real = tile_x.shape
    g_pad32 = w_scales.shape[-2]
    layer_i = jnp.asarray(layer_idx, dtype=jnp.int32)
    exp_ids = tile_exp_ids.astype(jnp.int32)
    n_active = jnp.asarray(n_active_tiles, dtype=jnp.int32)

    if not _should_use_pallas(use_pallas):
        return _mxfp8_batched_expert_jax(
            tile_x, exp_ids, n_active, w_codes, w_scales, layer_i, k_real=k_real
        )

    kernel = functools.partial(_mxfp8_batched_kernel_body, k_real=k_real, g_pad32=g_pad32)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(2, n_tiles),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((tile_rows, k_real), jnp.bfloat16),
                pltpu.VMEM((_STRIP_N, k_real), jnp.uint8),
                pltpu.VMEM((g_pad32, _STRIP_N), jnp.uint8),
                pltpu.VMEM((g_pad32, _STRIP_N), jnp.int32),
                pltpu.VMEM((k_real, _BLOCK_N), jnp.bfloat16),
                pltpu.VMEM((tile_rows, _BLOCK_N), jnp.bfloat16),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.SemaphoreType.DMA((4,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((n_tiles, tile_rows, 2 * _BLOCK_N), jnp.bfloat16),
        compiler_params=_mosaic_cparams(("parallel", "arbitrary")),
    )(
        exp_ids,
        layer_i.reshape(1),
        n_active.reshape(1),
        tile_x.astype(jnp.bfloat16),
        w_codes,
        w_scales,
    )


def _mxfp8_batched_expert_jax(
    tile_x: jax.Array,
    exp_ids: jax.Array,
    n_active: jax.Array,
    w_codes: jax.Array,
    w_scales: jax.Array,
    layer_i: jax.Array,
    *,
    k_real: int,
) -> jax.Array:
    """Bit-exact pure-JAX CPU fallback for `mxfp8_batched_expert_projection`."""
    n_tiles = tile_x.shape[0]
    g_real = k_real // 32
    codes_l = w_codes[layer_i]
    scales_l = w_scales[layer_i]

    def _run_one(i, inputs):
        x_t, e_t = inputs

        def _compute():
            c_e = codes_l[e_t]
            s_e = jnp.swapaxes(scales_l[e_t, :g_real, :], 0, 1)
            w_bf16 = decode_mxfp8(c_e, s_e)
            acc = lax.dot_general(
                x_t, w_bf16, (((1,), (1,)), ((), ())),
                precision=lax.Precision.DEFAULT,
                preferred_element_type=jnp.float32,
            )
            return acc.astype(jnp.bfloat16)

        return lax.cond(
            i < n_active,
            _compute,
            lambda: jnp.zeros((x_t.shape[0], codes_l.shape[1]), jnp.bfloat16),
        )

    return jax.vmap(_run_one)(jnp.arange(n_tiles, dtype=jnp.int32), (tile_x, exp_ids))


# ---------------------------------------------------------------------------
# Complete EP=4 MoE Forward (NVFP4 layers 0..19 & MXFP8 layers 20..23)
# ---------------------------------------------------------------------------
def _round_bf16(x: jax.Array) -> jax.Array:
    return x.astype(jnp.bfloat16)


def decode_packed_nvfp4_kn(w_i4: jax.Array, w_sc: jax.Array) -> jax.Array:
    """Bit-exact decode of packed `(..., K, N) int4` raw E2M1 + `(..., K//16, N) bf16` (`64*sc`) -> `bf16`."""
    q_u8 = lax.bitcast_convert_type(w_i4.astype(jnp.int8), jnp.uint8)
    e2m1_s6 = lax.bitcast_convert_type(
        (q_u8 << jnp.uint8(2)) & jnp.uint8(0x9C), jnp.float8_e4m3fn
    ).astype(jnp.float32)
    e2m1_g = e2m1_s6.reshape(*w_i4.shape[:-2], w_sc.shape[-2], 16, w_i4.shape[-1])
    return _round_bf16(e2m1_g * w_sc.astype(jnp.float32)[..., None, :]).reshape(w_i4.shape)


def decode_packed_mxfp8_kn(w_fp8: jax.Array, w_sc: jax.Array) -> jax.Array:
    """Exact decode of packed `(..., K, N) float8_e4m3fn` + `(..., G_pad8, N) bf16` UE8M0 scales -> `bf16`."""
    g_real = int(w_fp8.shape[-2]) // 32
    wf = w_fp8.astype(jnp.float32).reshape(*w_fp8.shape[:-2], g_real, 32, w_fp8.shape[-1])
    sc = w_sc[..., :g_real, :].astype(jnp.float32)[..., None, :]
    return _round_bf16(wf * sc).reshape(w_fp8.shape)


def _packed_bank_ep4_moe_jax(
    x_bf16: jax.Array,       # (T, 2304) bf16 (pre-quantized+decoded W13 input)
    x_amax: jax.Array,       # (T,) f32 (ones for MXFP8)
    x_denom: jax.Array,      # () f32
    topk_ids: jax.Array,     # (T, 8) int32
    topk_weights: jax.Array, # (T, 8) f32
    bank,                    # MiniNVFP4Bank or MiniMXFP8Bank (packed native banks)
    *,
    layer_idx: jax.Array | int,
    is_nvfp4: bool,
    chip_rank: jax.Array | int,
    eff_e_loc: int,
    tile_rows: int,
    max_tiles: int,
    gate_softcap: float,
    up_softcap: float,
) -> jax.Array:
    """Bit-exact pure-JAX CPU fallback for packed native NVFP4/MXFP8 EP=4 MoE -> `(T, 2304)` f32 local sum."""
    n_tok = int(x_bf16.shape[0])
    k_top = int(topk_ids.shape[1])
    layer_i = jnp.asarray(layer_idx, dtype=jnp.int32)
    packed = pack_mini_ep4_tiles(
        x_bf16,
        x_amax,
        topk_ids,
        topk_weights,
        chip_rank=chip_rank,
        experts_per_chip=eff_e_loc,
        max_tiles=max_tiles,
        tile_rows=tile_rows,
    )
    n_tiles = int(packed.tile_x.shape[0])

    if is_nvfp4:
        w13_q_l = bank.w13_i4[layer_i]
        w13_sc_l = bank.w13_sc[layer_i]
        w2_q_l = bank.w2_i4[layer_i]
        w2_sc_l = bank.w2_sc[layer_i]
        w13_a_l = bank.w13_amax[layer_i].astype(jnp.float32)
        w2_a_l = bank.w2_amax[layer_i].astype(jnp.float32)
        recip13 = jnp.float32(1.0) / (jnp.asarray(x_denom, jnp.float32) * bank.w13_denom[layer_i].astype(jnp.float32))
        recip2 = jnp.float32(1.0) / (jnp.float32(1536.0) * bank.w2_denom[layer_i].astype(jnp.float32))
    else:
        w13_q_l = bank.w13_fp8[layer_i]
        w13_sc_l = bank.w13_sc[layer_i]
        w2_q_l = bank.w2_fp8[layer_i]
        w2_sc_l = bank.w2_sc[layer_i]
        w13_a_l = jnp.ones((eff_e_loc,), dtype=jnp.float32)
        w2_a_l = jnp.ones((eff_e_loc,), dtype=jnp.float32)
        recip13 = jnp.float32(1.0)
        recip2 = jnp.float32(1.0)

    def _run_tile(i, inputs):
        xt, xat, rwt, vt, et = inputs

        def _compute():
            if is_nvfp4:
                w13_e = decode_packed_nvfp4_kn(w13_q_l[et], w13_sc_l[et])
                w2_e = decode_packed_nvfp4_kn(w2_q_l[et], w2_sc_l[et])
            else:
                w13_e = decode_packed_mxfp8_kn(w13_q_l[et], w13_sc_l[et])
                w2_e = decode_packed_mxfp8_kn(w2_q_l[et], w2_sc_l[et])
            acc13 = lax.dot_general(
                xt,
                w13_e,
                (((1,), (0,)), ((), ())),
                precision=lax.Precision.DEFAULT,
                preferred_element_type=jnp.float32,
            )
            if is_nvfp4:
                a13 = (xat.astype(jnp.float32) * w13_a_l[et]) * recip13
                pair = _round_bf16(acc13 * a13[:, None]).astype(jnp.float32)
            else:
                pair = _round_bf16(acc13).astype(jnp.float32)
            gate = pair[:, :INTERMEDIATE_SIZE]
            up = pair[:, INTERMEDIATE_SIZE:]
            act = (
                jnp.float32(gate_softcap) * jnp.tanh(gate / jnp.float32(gate_softcap)) * jax.nn.sigmoid(gate)
            ) * (jnp.float32(up_softcap) * jnp.tanh(up / jnp.float32(up_softcap)))
            w_bf16 = _round_bf16(act * rwt[:, None])
            w_bf16 = jnp.where(vt[:, None], w_bf16, jnp.bfloat16(0))
            if is_nvfp4:
                act_q, act_amax, _ = quantize_dequantize_nvfp4_bf16(w_bf16)
                acc2 = lax.dot_general(
                    act_q,
                    w2_e,
                    (((1,), (0,)), ((), ())),
                    precision=lax.Precision.DEFAULT,
                    preferred_element_type=jnp.float32,
                )
                a2 = (act_amax.astype(jnp.float32) * w2_a_l[et]) * recip2
                return _round_bf16(acc2 * a2[:, None])
            act_q = quantize_dequantize_mxfp8_bf16(w_bf16)
            acc2 = lax.dot_general(
                act_q,
                w2_e,
                (((1,), (0,)), ((), ())),
                precision=lax.Precision.DEFAULT,
                preferred_element_type=jnp.float32,
            )
            return _round_bf16(acc2)

        return lax.cond(
            i < packed.n_active_tiles,
            _compute,
            lambda: jnp.zeros((tile_rows, HIDDEN_SIZE), dtype=jnp.bfloat16),
        )

    y_tiles = jax.vmap(_run_tile)(
        jnp.arange(n_tiles, dtype=jnp.int32),
        (packed.tile_x, packed.tile_x_amax, packed.tile_rw, packed.tile_valid, packed.tile_exp_ids),
    )
    y_flat = y_tiles.reshape(n_tiles * tile_rows, HIDDEN_SIZE)
    gathered = y_flat[packed.tok_slot_idx].astype(jnp.float32)
    gathered = jnp.where(packed.tok_slot_valid[..., None], gathered, jnp.float32(0.0))
    return lax.fori_loop(
        0,
        k_top,
        lambda k, acc: acc + gathered[:, k, :],
        jnp.zeros((n_tok, HIDDEN_SIZE), dtype=jnp.float32),
    )


def psum_f32_to_bf16(partial: jax.Array, *, axis_name: str) -> jax.Array:
    """Combine FP32 WO or expert partials, then round once for ShortConv."""
    total = lax.psum(partial, axis_name=axis_name)
    # A cast alone lets TPU XLA narrow the collective itself, even with
    # excess precision disabled. Round in FP32; the storage cast is exact.
    return lax.reduce_precision(total, exponent_bits=8, mantissa_bits=7).astype(jnp.bfloat16)


def mini_ep4_moe_forward(
    x: jax.Array,                 # (T, 2304) or pre-padded (8, 2304) bf16
    topk_ids: jax.Array,          # (T, 8) int32
    topk_weights: jax.Array,      # (T, 8) f32
    bank,                         # MiniNVFP4Bank or MiniMXFP8Bank (packed native banks)
    *,
    layer_idx: jax.Array | int,
    is_nvfp4: bool,
    chip_rank: jax.Array | int,
    axis_name: str | None = "tp",
    experts_per_chip: int | None = None,
    tile_rows: int | None = None,
    max_tiles: int | None = None,
    gate_softcap: float = MLP_GATE_SOFTCAP,
    up_softcap: float = MLP_UP_SOFTCAP,
    return_padded8: bool = False,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Full EP=4 Mini MoE forward preserving exact official NVFP4/MXFP8 weights and activation math.

    Uses native packed `int4` NVFP4 (`4.97 MiB/expert`, 3.21x smaller than BF16) and `float8_e4m3fn`
    MXFP8 (`8.47 MiB/expert`, 1.88x smaller) weights unpacked in VMEM:
      - `1 <= T <= 8` on TPU: single-kernel `mini_ep4_fused_small_moe_pallas` with fused prologue
        activation quantization hidden under `w13(e0)` DMA (zero external XLA quant launch!).
      - `T > 8` on TPU: `mini_ep4_fused_batched_moe_pallas` with Dual-TC balanced tiles + VMEM reuse.
      - CPU: exact pure-JAX fallback (`_packed_bank_ep4_moe_jax`).
    """
    n_tok = int(topk_ids.shape[0])
    k_top = int(topk_ids.shape[1])
    w13_q = bank.w13_i4 if is_nvfp4 else bank.w13_fp8
    w2_q = bank.w2_i4 if is_nvfp4 else bank.w2_fp8
    eff_e_loc = int(w13_q.shape[1]) if experts_per_chip is None else int(experts_per_chip)

    if _should_use_pallas(use_pallas):
        n_layers = int(w13_q.shape[0])
        if is_nvfp4:
            w13_amax = bank.w13_amax
            w13_denom = bank.w13_denom
            w2_amax = bank.w2_amax
            w2_denom = bank.w2_denom
        else:
            w13_amax = jnp.ones((n_layers, eff_e_loc), dtype=jnp.float32)
            w13_denom = jnp.ones((n_layers,), dtype=jnp.float32)
            w2_amax = jnp.ones((n_layers, eff_e_loc), dtype=jnp.float32)
            w2_denom = jnp.ones((n_layers,), dtype=jnp.float32)

        if n_tok <= 8:
            # Fused prologue quantizes raw `x` in VMEM under `w13(e0)` DMA (eliminates 48 XLA quant launches!).
            local_sum = mini_ep4_fused_small_moe_pallas(
                x,
                topk_ids,
                topk_weights,
                w13_q,
                bank.w13_sc,
                w2_q,
                bank.w2_sc,
                w13_amax,
                w13_denom,
                w2_amax,
                w2_denom,
                layer_idx=layer_idx,
                chip_rank=chip_rank,
                is_nvfp4=is_nvfp4,
                gate_softcap=gate_softcap,
                up_softcap=up_softcap,
                return_padded8=return_padded8,
            )
        else:
            # Match the BF16 materialization at the small kernel's VMEM boundary.
            # Don't let XLA fuse through the incoming norm's cast into the quantizer.
            x = lax.optimization_barrier(x)
            if is_nvfp4:
                x_bf16, x_amax, x_denom = quantize_dequantize_nvfp4_bf16(x)
                x_amax = x_amax.reshape(n_tok)
            else:
                x_bf16 = quantize_dequantize_mxfp8_bf16(x)
                x_amax = jnp.ones((n_tok,), dtype=jnp.float32)
                x_denom = jnp.float32(1.0)
            local_sum = mini_ep4_fused_batched_moe_pallas(
                x_bf16,
                x_amax,
                x_denom,
                topk_ids,
                topk_weights,
                w13_q,
                bank.w13_sc,
                w2_q,
                bank.w2_sc,
                w13_amax,
                w13_denom,
                w2_amax,
                w2_denom,
                layer_idx=layer_idx,
                chip_rank=chip_rank,
                is_nvfp4=is_nvfp4,
                tile_rows=tile_rows,
                gate_softcap=gate_softcap,
                up_softcap=up_softcap,
            )
    else:
        x_use = x[:n_tok] if int(x.shape[0]) != n_tok else x
        if is_nvfp4:
            x_bf16, x_amax, x_denom = quantize_dequantize_nvfp4_bf16(x_use)
            x_amax = x_amax.reshape(n_tok)
        else:
            x_bf16 = quantize_dequantize_mxfp8_bf16(x_use)
            x_amax = jnp.ones((n_tok,), dtype=jnp.float32)
            x_denom = jnp.float32(1.0)
        eff_tr = choose_mini_tile_rows(n_tok) if tile_rows is None else int(tile_rows)
        eff_max_tiles = (
            choose_mini_max_tiles(n_tok, k_top, eff_e_loc, tile_rows=eff_tr)
            if max_tiles is None
            else int(max_tiles)
        )
        local_sum = _packed_bank_ep4_moe_jax(
            x_bf16,
            x_amax,
            x_denom,
            topk_ids,
            topk_weights,
            bank,
            layer_idx=layer_idx,
            is_nvfp4=is_nvfp4,
            chip_rank=chip_rank,
            eff_e_loc=eff_e_loc,
            tile_rows=eff_tr,
            max_tiles=eff_max_tiles,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
        )
        if return_padded8 and n_tok < 8:
            local_sum = jnp.pad(local_sum, ((0, 8 - n_tok), (0, 0)))

    if axis_name is None:
        return _round_bf16(local_sum)
    return psum_f32_to_bf16(local_sum, axis_name=axis_name)


def mini_ep4_router_moe_forward(
    x: jax.Array,                 # (T, 2304) or pre-padded (8, 2304) bf16
    router_w: jax.Array,          # (24, 2304, 128) bf16
    router_b_8: jax.Array,        # (24, 8, 128) f32
    valid_tok_8: jax.Array,       # (8,) int32
    bank,                         # MiniNVFP4Bank or MiniMXFP8Bank
    *,
    router_layer_idx: jax.Array | int,
    moe_layer_idx: jax.Array | int,
    is_nvfp4: bool,
    chip_rank: jax.Array | int,
    n_tok: int,
    axis_name: str | None = "tp",
    gate_softcap: float = MLP_GATE_SOFTCAP,
    up_softcap: float = MLP_UP_SOFTCAP,
    return_padded8: bool = False,
    return_f32: bool = False,
    recip_pair: jax.Array | None = None,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Fused Router + EP=4 MoE for `1 <= n_tok <= 8` (`B=1` decode/verify)."""
    w13_q = bank.w13_i4 if is_nvfp4 else bank.w13_fp8
    w2_q = bank.w2_i4 if is_nvfp4 else bank.w2_fp8
    n_layers = int(w13_q.shape[0])
    eff_e_loc = int(w13_q.shape[1])
    if is_nvfp4:
        w13_amax, w13_denom = bank.w13_amax, bank.w13_denom
        w2_amax, w2_denom = bank.w2_amax, bank.w2_denom
    else:
        w13_amax = jnp.ones((n_layers, eff_e_loc), dtype=jnp.float32)
        w13_denom = jnp.ones((n_layers,), dtype=jnp.float32)
        w2_amax = jnp.ones((n_layers, eff_e_loc), dtype=jnp.float32)
        w2_denom = jnp.ones((n_layers,), dtype=jnp.float32)

    local_sum = mini_ep4_fused_router_small_moe_pallas(
        x,
        router_w,
        router_b_8,
        valid_tok_8,
        w13_q,
        bank.w13_sc,
        w2_q,
        bank.w2_sc,
        w13_amax,
        w13_denom,
        w2_amax,
        w2_denom,
        router_layer_idx=router_layer_idx,
        moe_layer_idx=moe_layer_idx,
        chip_rank=chip_rank,
        is_nvfp4=is_nvfp4,
        n_tok=n_tok,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
        return_padded8=return_padded8,
        recip_pair=recip_pair,
    )
    if axis_name is None:
        return local_sum if return_f32 else _round_bf16(local_sum)
    if return_f32:
        return lax.psum(local_sum, axis_name=axis_name)
    return psum_f32_to_bf16(local_sum, axis_name=axis_name)
