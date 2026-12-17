# cython: annotation_typing=False
"""Fused Mixed W3/W4 + 3-to-4 Native Odd-INT4 Pallas TPU v5p Kernels.

Addresses every microarchitectural bottleneck identified in Gate A/B latency forensics:

1. **3-to-4 Native Odd-INT4 Packing (`0.375 B/weight`, zero padding, ~30x fewer unpack ops)**:
   - Every W3 midpoint code `2*q - 7 in {-7, -5, -3, -1, +1, +3, +5, +7}` is an odd signed
     4-bit integer whose LSB (bit 0) is ALWAYS `1`.
   - On TPU `v5p`, `(8, N) uint32` bitcasts zero-cost (`temp_bytes=0`) via `pltpu.bitcast(..., jnp.int4)`
     to `(64, N) int4` with little-endian vertical nibbles (row `8*s + k` at bits `4*k..4*k+3`).
   - Four native INT4 words `(U, V, W, Z)` pack losslessly into three `uint32` words `(A, B, C)`
     by storing `Z`'s three meaningful bits `(bits 1, 2, 3)` in the free bit-0 slots of `A, B, C`:
       `M = 0x11111111`
       `U = A | M;  V = B | M;  W = C | M`
       `Z = M | ((A & M) << 1) | ((B & M) << 2) | ((C & M) << 3)`
   - Then `pltpu.bitcast(..., jnp.int4).astype(jnp.int8)` uses TPU `v5p`'s native hardware
     `int4 -> int8` widening (~2.5 VPU ops per `(64, 128)` block vs ~76 ops in bitplane unpack).
   - Layouts (exact `0.375 B/weight`, 100% `(8, 128)` VREG-aligned, zero padding):
     - `w_gu_u32`: `(..., K * 3 // 32, 2*I_loc) uint32` (at 594B: `(432, 1152) uint32`, K-superblocks of 256)
     - `w_dn_u32`: `(..., I_loc // 8, D * 3 // 4) uint32` (at 594B: `(72, 3456) uint32`, N-blocks of 512)

2. **Single Fused Hot-W4 + Cold-W3 MoE Engine (No Second MoE Pipeline!)**:
   - `1 <= T <= 8` (`T=1` plain decode & `T=8` DSpark verify-8): `mixed_w3w4_moe_tp4_small_dedup_pallas`
     uses W4's exact SMEM direct-table deduplication (zero XLA sort, zero gather/scatter matmuls,
     zero dummy W4 expert-0 loads at `T=1`), quantizes both unrotated and H64-rotated `(8, K)`
     inputs in VMEM under the first weight DMA, executes Hot W4 then Cold W3 in ONE kernel
     (prefetching `cold[0]` before the last hot expert finishes), and accumulates into ONE
     shared `(8, D) f32` VMEM accumulator.
   - `9 <= T <= 256` (`T=32, 64, 160` batched decode & `B=17` concurrent):
     `mixed_w3w4_moe_tp4_dedup_in_vmem_pallas` uses ONE single `lax.sort` over all routes (since
     hot IDs `[0..e_hot-1]` naturally sort before cold IDs `[e_hot..e_hot+e_cold-1]`), ONE kernel
     launch, ONE shared `acc_out_vmem`, `512/640` GU column splits, and 3-to-4 Odd-INT4 cold decode.
   - `T > 256` (`T=2048` chunked prefill): `w3a8_odd4_moe_tp4_prefill_pipelined_pallas` matches
     `moe_w4a8.py`'s exact prefill schedule — 3-slot async weight DMA ring, double-buffered
     `x_buf`/`y_buf` tile I/O, `512/640` GU column split, 3-to-4 Odd-INT4 decode, and spread-index
     BF16-masked gather (eliminating the 10,220-way row-0 HBM gather bank-conflict hotspot).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.kernels.moe.w3_layout import (
    _ODD4_LSB_MASK_U32,
    W3_GROUP_SIZE,
    W3_INV_SQRT_64,
    W3A8TP4Odd4ColdExpertWeights,
    _vmem_block_fwht_64_bf16,
    block_fwht_64_last,
    choose_w3_cold_max_tiles,
    get_h64_sign_bf16,
)
from torad_tpu.kernels.moe.w4a8_layout import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8TP4ExpertWeights,
    dynamic_quantize_activations_i8,
    fast_pack_tp4_tiles_with_inv,
)
from torad_tpu.kernels.moe.w4a8_pallas import (
    _fused_interpret_mesh_ctx,
    _is_tpu_interpret_mode,
    _tp4_accum_dn_w4a8_chunk,
    _tp4_accum_gu_w4a8_colsplit_streamed,
    _tp4_accum_gu_w4a8_colsplit_streamed_pair,
    _tp4_quantize_vmem_i8,
    _tp4_situ_from_packed_gu,
    _tp4_situ_from_packed_gu_vmem,
)
from torad_tpu.kernels.attention.common import _has_abstract_tpu_mesh
from torad_tpu.kernels.defaults import MLP_GATE_SOFTCAP, MLP_UP_SOFTCAP


def _decode_odd4_3_to_4_i8(
    a_u32: jax.Array,
    b_u32: jax.Array,
    c_u32: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Decode three `(8, W) uint32` VREG tiles into four `(64, W) int8` tiles via native `int4 -> int8`."""
    m = jnp.uint32(_ODD4_LSB_MASK_U32)
    u = a_u32 | m
    v = b_u32 | m
    w = c_u32 | m
    z = (
        m
        | ((a_u32 & m) << jnp.uint32(1))
        | ((b_u32 & m) << jnp.uint32(2))
        | ((c_u32 & m) << jnp.uint32(3))
    )
    return (
        pltpu.bitcast(u, jnp.int4).astype(jnp.int8),
        pltpu.bitcast(v, jnp.int4).astype(jnp.int8),
        pltpu.bitcast(w, jnp.int4).astype(jnp.int8),
        pltpu.bitcast(z, jnp.int4).astype(jnp.int8),
    )


# ---------------------------------------------------------------------------
# 2. Spill-Free Odd-INT4 Gate+Up & Down Pallas Inner Accumulators
# ---------------------------------------------------------------------------
def _tp4_accum_gu_odd4_colsplit_streamed(
    x_i8_vmem: Any,        # (bm, K) int8 in VMEM (or register array when is_x_reg=True)
    w_gu_u32_ref: Any,     # (K*3//32, two_i) uint32 in VMEM
    w_gus_ref: Any,        # (pad8(K//g_gu), two_i) bf16 in VMEM (g_gu in {64, 128})
    *,
    bm: int,
    k_dim: int,
    gu_col_chunks: tuple[tuple[int, int], ...],
    is_x_reg: bool = False,
    cold_gu_group_size: int | None = None,
    acc_gu_vmem: Any = None,
) -> jax.Array | None:
    """Spill-free 1-at-a-time streamed 3-to-4 Odd-INT4 Gate+Up dot.

    When `acc_gu_vmem` is provided (prefill `bm >= 32`), flips to a column-chunk outer loop
    and writes each finished `(bm, c_width)` chunk directly into VMEM scratch so at most ONE
    accumulator chunk (`<= 24` VREGs at `bm=64, c_width=384`) is live in VREGs at a time.
    """
    n_sb = k_dim // 256
    sc_rows = int(w_gus_ref.shape[-2])
    if cold_gu_group_size is not None:
        if int(cold_gu_group_size) not in (64, 128):
            raise ValueError(f"Expected cold_gu_group_size in {{64, 128}}, got {cold_gu_group_size}")
        use_g128 = (int(cold_gu_group_size) == 128)
    else:
        use_g128 = (k_dim % 128 == 0) and (sc_rows <= ((k_dim // 128 + 7) // 8) * 8) and (
            ((k_dim // 64 + 7) // 8) * 8 > sc_rows
        )
    m = jnp.uint32(_ODD4_LSB_MASK_U32)
    if acc_gu_vmem is not None:
        for c_start, c_width in gu_col_chunks:
            acc = jnp.zeros((bm, c_width), dtype=jnp.float32)
            for sb in range(n_sb):
                x_sb = (
                    x_i8_vmem[:, sb * 256 : (sb + 1) * 256]
                    if is_x_reg
                    else x_i8_vmem[:, pl.ds(sb * 256, 256)]
                )
                r0 = sb * 24
                if use_g128:
                    g_base = sb * 2
                    x01 = x_sb[:, 0:128]
                    x23 = x_sb[:, 128:256]
                    ab_u32 = w_gu_u32_ref[pl.ds(r0, 16), pl.ds(c_start, c_width)]
                    c_u32 = w_gu_u32_ref[pl.ds(r0 + 16, 8), pl.ds(c_start, c_width)]
                    w01 = pltpu.bitcast(ab_u32 | m, jnp.int4).astype(jnp.int8)
                    acc = acc + jax.lax.dot(
                        x01, w01, preferred_element_type=jnp.int32
                    ).astype(jnp.float32) * w_gus_ref[g_base : g_base + 1, pl.ds(c_start, c_width)].astype(jnp.float32)
                    z_u32 = (
                        m
                        | ((ab_u32[0:8, :] & m) << jnp.uint32(1))
                        | ((ab_u32[8:16, :] & m) << jnp.uint32(2))
                        | ((c_u32 & m) << jnp.uint32(3))
                    )
                    cz_u32 = jnp.concatenate([c_u32 | m, z_u32], axis=0)
                    w23 = pltpu.bitcast(cz_u32, jnp.int4).astype(jnp.int8)
                    acc = acc + jax.lax.dot(
                        x23, w23, preferred_element_type=jnp.int32
                    ).astype(jnp.float32) * w_gus_ref[g_base + 1 : g_base + 2, pl.ds(c_start, c_width)].astype(jnp.float32)
                else:
                    g_base = sb * 4
                    x0 = x_sb[:, 0:64]
                    x1 = x_sb[:, 64:128]
                    x2 = x_sb[:, 128:192]
                    x3 = x_sb[:, 192:256]
                    a_u32 = w_gu_u32_ref[pl.ds(r0, 8), pl.ds(c_start, c_width)]
                    z_u32 = m | ((a_u32 & m) << jnp.uint32(1))
                    w0 = pltpu.bitcast(a_u32 | m, jnp.int4).astype(jnp.int8)
                    acc = acc + jax.lax.dot(
                        x0, w0, preferred_element_type=jnp.int32
                    ).astype(jnp.float32) * w_gus_ref[g_base : g_base + 1, pl.ds(c_start, c_width)].astype(jnp.float32)

                    b_u32 = w_gu_u32_ref[pl.ds(r0 + 8, 8), pl.ds(c_start, c_width)]
                    z_u32 = z_u32 | ((b_u32 & m) << jnp.uint32(2))
                    w1 = pltpu.bitcast(b_u32 | m, jnp.int4).astype(jnp.int8)
                    acc = acc + jax.lax.dot(
                        x1, w1, preferred_element_type=jnp.int32
                    ).astype(jnp.float32) * w_gus_ref[g_base + 1 : g_base + 2, pl.ds(c_start, c_width)].astype(jnp.float32)

                    c_u32 = w_gu_u32_ref[pl.ds(r0 + 16, 8), pl.ds(c_start, c_width)]
                    z_u32 = z_u32 | ((c_u32 & m) << jnp.uint32(3))
                    w2 = pltpu.bitcast(c_u32 | m, jnp.int4).astype(jnp.int8)
                    acc = acc + jax.lax.dot(
                        x2, w2, preferred_element_type=jnp.int32
                    ).astype(jnp.float32) * w_gus_ref[g_base + 2 : g_base + 3, pl.ds(c_start, c_width)].astype(jnp.float32)

                    w3 = pltpu.bitcast(z_u32, jnp.int4).astype(jnp.int8)
                    acc = acc + jax.lax.dot(
                        x3, w3, preferred_element_type=jnp.int32
                    ).astype(jnp.float32) * w_gus_ref[g_base + 3 : g_base + 4, pl.ds(c_start, c_width)].astype(jnp.float32)
            acc_gu_vmem[:, pl.ds(c_start, c_width)] = acc
        return None

    acc_cols: list[jax.Array] = [
        jnp.zeros((bm, c_width), dtype=jnp.float32) for _, c_width in gu_col_chunks
    ]
    for sb in range(n_sb):
        x_sb = (
            x_i8_vmem[:, sb * 256 : (sb + 1) * 256]
            if is_x_reg
            else x_i8_vmem[:, pl.ds(sb * 256, 256)]
        )
        r0 = sb * 24
        if use_g128:
            g_base = sb * 2
            x01 = x_sb[:, 0:128]
            x23 = x_sb[:, 128:256]
            for idx, (c_start, c_width) in enumerate(gu_col_chunks):
                acc = acc_cols[idx]
                ab_u32 = w_gu_u32_ref[pl.ds(r0, 16), pl.ds(c_start, c_width)]
                c_u32 = w_gu_u32_ref[pl.ds(r0 + 16, 8), pl.ds(c_start, c_width)]
                w01 = pltpu.bitcast(ab_u32 | m, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x01, w01, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base : g_base + 1, pl.ds(c_start, c_width)].astype(jnp.float32)
                z_u32 = (
                    m
                    | ((ab_u32[0:8, :] & m) << jnp.uint32(1))
                    | ((ab_u32[8:16, :] & m) << jnp.uint32(2))
                    | ((c_u32 & m) << jnp.uint32(3))
                )
                cz_u32 = jnp.concatenate([c_u32 | m, z_u32], axis=0)
                w23 = pltpu.bitcast(cz_u32, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x23, w23, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base + 1 : g_base + 2, pl.ds(c_start, c_width)].astype(jnp.float32)
                acc_cols[idx] = acc
        else:
            g_base = sb * 4
            x0 = x_sb[:, 0:64]
            x1 = x_sb[:, 64:128]
            x2 = x_sb[:, 128:192]
            x3 = x_sb[:, 192:256]
            for idx, (c_start, c_width) in enumerate(gu_col_chunks):
                acc = acc_cols[idx]
                a_u32 = w_gu_u32_ref[pl.ds(r0, 8), pl.ds(c_start, c_width)]
                z_u32 = m | ((a_u32 & m) << jnp.uint32(1))
                w0 = pltpu.bitcast(a_u32 | m, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x0, w0, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base : g_base + 1, pl.ds(c_start, c_width)].astype(jnp.float32)

                b_u32 = w_gu_u32_ref[pl.ds(r0 + 8, 8), pl.ds(c_start, c_width)]
                z_u32 = z_u32 | ((b_u32 & m) << jnp.uint32(2))
                w1 = pltpu.bitcast(b_u32 | m, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x1, w1, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base + 1 : g_base + 2, pl.ds(c_start, c_width)].astype(jnp.float32)

                c_u32 = w_gu_u32_ref[pl.ds(r0 + 16, 8), pl.ds(c_start, c_width)]
                z_u32 = z_u32 | ((c_u32 & m) << jnp.uint32(3))
                w2 = pltpu.bitcast(c_u32 | m, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x2, w2, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base + 2 : g_base + 3, pl.ds(c_start, c_width)].astype(jnp.float32)

                w3 = pltpu.bitcast(z_u32, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x3, w3, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base + 3 : g_base + 4, pl.ds(c_start, c_width)].astype(jnp.float32)
                acc_cols[idx] = acc
    return acc_cols[0] if len(acc_cols) == 1 else jnp.concatenate(acc_cols, axis=1)


def _tp4_accum_gu_odd4_colsplit_streamed_pair(
    x0_vmem: Any,
    x1_vmem: Any,
    w_gu_u32_ref: Any,
    w_gus_ref: Any,
    *,
    bm: int,
    k_dim: int,
    gu_col_chunks: tuple[tuple[int, int], ...],
    cold_gu_group_size: int | None = None,
    acc_gu_pair_vmem: Any,
) -> None:
    """2-tile paired (`2 * bm = 64` rows) 3-to-4 Odd-INT4 Gate+Up dot (`2x` MXU M-density, `0.5x` weight unpacks)."""
    n_sb = k_dim // 256
    sc_rows = int(w_gus_ref.shape[-2])
    if cold_gu_group_size is not None:
        if int(cold_gu_group_size) not in (64, 128):
            raise ValueError(f"Expected cold_gu_group_size in {{64, 128}}, got {cold_gu_group_size}")
        use_g128 = int(cold_gu_group_size) == 128
    else:
        use_g128 = (k_dim % 128 == 0) and (sc_rows <= ((k_dim // 128 + 7) // 8) * 8) and (
            ((k_dim // 64 + 7) // 8) * 8 > sc_rows
        )
    m = jnp.uint32(_ODD4_LSB_MASK_U32)
    for c_start, c_width in gu_col_chunks:
        acc = jnp.zeros((2 * bm, c_width), dtype=jnp.float32)
        for sb in range(n_sb):
            x_sb = jnp.concatenate(
                [x0_vmem[:, pl.ds(sb * 256, 256)], x1_vmem[:, pl.ds(sb * 256, 256)]],
                axis=0,
            )
            r0 = sb * 24
            if use_g128:
                g_base = sb * 2
                x01 = x_sb[:, 0:128]
                x23 = x_sb[:, 128:256]
                ab_u32 = w_gu_u32_ref[pl.ds(r0, 16), pl.ds(c_start, c_width)]
                c_u32 = w_gu_u32_ref[pl.ds(r0 + 16, 8), pl.ds(c_start, c_width)]
                w01 = pltpu.bitcast(ab_u32 | m, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x01, w01, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base : g_base + 1, pl.ds(c_start, c_width)].astype(jnp.float32)
                z_u32 = (
                    m
                    | ((ab_u32[0:8, :] & m) << jnp.uint32(1))
                    | ((ab_u32[8:16, :] & m) << jnp.uint32(2))
                    | ((c_u32 & m) << jnp.uint32(3))
                )
                cz_u32 = jnp.concatenate([c_u32 | m, z_u32], axis=0)
                w23 = pltpu.bitcast(cz_u32, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x23, w23, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base + 1 : g_base + 2, pl.ds(c_start, c_width)].astype(jnp.float32)
            else:
                g_base = sb * 4
                x0 = x_sb[:, 0:64]
                x1 = x_sb[:, 64:128]
                x2 = x_sb[:, 128:192]
                x3 = x_sb[:, 192:256]
                a_u32 = w_gu_u32_ref[pl.ds(r0, 8), pl.ds(c_start, c_width)]
                z_u32 = m | ((a_u32 & m) << jnp.uint32(1))
                w0 = pltpu.bitcast(a_u32 | m, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x0, w0, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base : g_base + 1, pl.ds(c_start, c_width)].astype(jnp.float32)

                b_u32 = w_gu_u32_ref[pl.ds(r0 + 8, 8), pl.ds(c_start, c_width)]
                z_u32 = z_u32 | ((b_u32 & m) << jnp.uint32(2))
                w1 = pltpu.bitcast(b_u32 | m, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x1, w1, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base + 1 : g_base + 2, pl.ds(c_start, c_width)].astype(jnp.float32)

                c_u32 = w_gu_u32_ref[pl.ds(r0 + 16, 8), pl.ds(c_start, c_width)]
                z_u32 = z_u32 | ((c_u32 & m) << jnp.uint32(3))
                w2 = pltpu.bitcast(c_u32 | m, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x2, w2, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base + 2 : g_base + 3, pl.ds(c_start, c_width)].astype(jnp.float32)

                w3 = pltpu.bitcast(z_u32, jnp.int4).astype(jnp.int8)
                acc = acc + jax.lax.dot(
                    x3, w3, preferred_element_type=jnp.int32
                ).astype(jnp.float32) * w_gus_ref[g_base + 3 : g_base + 4, pl.ds(c_start, c_width)].astype(jnp.float32)
        acc_gu_pair_vmem[:, pl.ds(c_start, c_width)] = acc


def _decode_odd4_dn_block512_i8(abc_u32: jax.Array) -> jax.Array:
    """Decode one `(8, 384) uint32` Odd-INT4 tile into `(64, 512) int8` in 2 bitcasts."""
    m = jnp.uint32(_ODD4_LSB_MASK_U32)
    w012 = pltpu.bitcast(abc_u32 | m, jnp.int4).astype(jnp.int8)
    z_u32 = (
        m
        | ((abc_u32[:, 0:128] & m) << jnp.uint32(1))
        | ((abc_u32[:, 128:256] & m) << jnp.uint32(2))
        | ((abc_u32[:, 256:384] & m) << jnp.uint32(3))
    )
    w3 = pltpu.bitcast(z_u32, jnp.int4).astype(jnp.int8)
    return jnp.concatenate([w012, w3], axis=1)


def _tp4_accum_dn_odd4_chunks(
    hi8: jax.Array,        # (bm, I_loc) int8 in VREG
    w_dn_u32_ref: Any,     # (I_loc // 8, D * 3 // 4) uint32 in VMEM
    w_dns_ref: Any,        # (pad8(I_loc // 64), D) bf16 in VMEM
    *,
    bm: int,
    block512_start: int,
    n_blocks512: int,      # 1 -> 512 cols (8 VREG w), 2 -> 1024 cols (16 VREG w at bm=8)
    n_groups_i: int,
) -> jax.Array:
    """Wide single-dot 3-to-4 Odd-INT4 Down projection (`512` or `1024` cols/dot; cuts 324 -> 45 dots)."""
    c_out = block512_start * 512
    c_width = n_blocks512 * 512
    c_u32 = block512_start * 384
    u32_width = n_blocks512 * 384
    acc = jnp.zeros((bm, c_width), dtype=jnp.float32)
    for g in range(n_groups_i):
        m_g = hi8[:, g * 64 : (g + 1) * 64]
        r0 = g * 8
        ws = w_dns_ref[g : g + 1, pl.ds(c_out, c_width)].astype(jnp.float32)
        raw_u32 = w_dn_u32_ref[pl.ds(r0, 8), pl.ds(c_u32, u32_width)]
        if n_blocks512 == 1:
            w_chunk = _decode_odd4_dn_block512_i8(raw_u32)
        else:
            parts = [
                _decode_odd4_dn_block512_i8(raw_u32[:, b_i * 384 : (b_i + 1) * 384])
                for b_i in range(n_blocks512)
            ]
            w_chunk = jnp.concatenate(parts, axis=1)
        acc = acc + jax.lax.dot(m_g, w_chunk, preferred_element_type=jnp.int32).astype(jnp.float32) * ws
    return acc


def _tp4_accum_dn_odd4_chunk512(
    hi8: jax.Array,
    w_dn_u32_ref: Any,
    w_dns_ref: Any,
    *,
    bm: int,
    block512_start: int,
    n_groups_i: int,
) -> jax.Array:
    """512-col wrapper around `_tp4_accum_dn_odd4_chunks`."""
    return _tp4_accum_dn_odd4_chunks(
        hi8,
        w_dn_u32_ref,
        w_dns_ref,
        bm=bm,
        block512_start=block512_start,
        n_blocks512=1,
        n_groups_i=n_groups_i,
    )


def _tp4_accum_dn_odd4_chunk512_pair(
    hi8_pair: jax.Array,
    w_dn_u32_ref: Any,
    w_dns_ref: Any,
    srw_pair: jax.Array,
    y_pair_slot: Any,
    *,
    bm: int,
    block512_start: int,
    n_groups_i: int,
) -> None:
    """Spill-free 2-tile paired (`2 * bm = 64` rows) 3-to-4 Odd-INT4 Down block512 (`256`-col split, `<= 46` VREGs)."""
    c_out = block512_start * 512
    c_u32 = block512_start * 384
    m = jnp.uint32(_ODD4_LSB_MASK_U32)

    acc_l = jnp.zeros((2 * bm, 256), dtype=jnp.float32)
    for g in range(n_groups_i):
        m_g = hi8_pair[:, g * 64 : (g + 1) * 64]
        r0 = g * 8
        ab_u32 = w_dn_u32_ref[pl.ds(r0, 8), pl.ds(c_u32, 256)]
        w_l = pltpu.bitcast(ab_u32 | m, jnp.int4).astype(jnp.int8)
        ws_l = w_dns_ref[g : g + 1, pl.ds(c_out, 256)].astype(jnp.float32)
        acc_l = acc_l + jax.lax.dot(m_g, w_l, preferred_element_type=jnp.int32).astype(jnp.float32) * ws_l
    y_l = (acc_l * srw_pair).astype(jnp.bfloat16)
    y_pair_slot.at[0][:, pl.ds(c_out, 256)] = y_l[0:bm, :]
    y_pair_slot.at[1][:, pl.ds(c_out, 256)] = y_l[bm : 2 * bm, :]

    acc_r = jnp.zeros((2 * bm, 256), dtype=jnp.float32)
    for g in range(n_groups_i):
        m_g = hi8_pair[:, g * 64 : (g + 1) * 64]
        r0 = g * 8
        abc_u32 = w_dn_u32_ref[pl.ds(r0, 8), pl.ds(c_u32, 384)]
        c_u32_part = abc_u32[:, 256:384]
        z_u32 = (
            m
            | ((abc_u32[:, 0:128] & m) << jnp.uint32(1))
            | ((abc_u32[:, 128:256] & m) << jnp.uint32(2))
            | ((c_u32_part & m) << jnp.uint32(3))
        )
        w_r = pltpu.bitcast(jnp.concatenate([c_u32_part | m, z_u32], axis=1), jnp.int4).astype(jnp.int8)
        ws_r = w_dns_ref[g : g + 1, pl.ds(c_out + 256, 256)].astype(jnp.float32)
        acc_r = acc_r + jax.lax.dot(m_g, w_r, preferred_element_type=jnp.int32).astype(jnp.float32) * ws_r
    y_r = (acc_r * srw_pair).astype(jnp.bfloat16)
    y_pair_slot.at[0][:, pl.ds(c_out + 256, 256)] = y_r[0:bm, :]
    y_pair_slot.at[1][:, pl.ds(c_out + 256, 256)] = y_r[bm : 2 * bm, :]


def _build_dn_odd4_plan(d_dim: int, bm: int) -> tuple[tuple[int, int], ...]:
    """Select `(block512_start, n_blocks512)` schedule (`1024`-wide at `bm=8`, `512`-wide at `bm>=16`)."""
    n_blk512 = d_dim // 512
    if bm <= 8 and n_blk512 >= 2:
        plan: list[tuple[int, int]] = []
        b = 0
        while b + 2 <= n_blk512:
            plan.append((b, 2))
            b += 2
        if b < n_blk512:
            plan.append((b, 1))
        return tuple(plan)
    return tuple((b, 1) for b in range(n_blk512))


def _vmem_quantize_prologue_hot_cold(
    xr_bf16: Any,            # (g_blk, k_dim) bf16 in VMEM
    h64_v: jax.Array,        # (64, 64) bf16 in VREG
    xr_hot_i8_vmem: Any,     # (g_blk, k_dim) int8 in VMEM
    x_hot_sc_row_vmem: Any,  # (bm, 128) f32 in VMEM
    xr_cold_i8_vmem: Any,    # (g_blk, k_dim) int8 in VMEM
    x_cold_sc_row_vmem: Any, # (bm, 128) f32 in VMEM
    n_cold_v: jax.Array,
    *,
    bm: int,
    g_blk: int,
    k_dim: int,
    q_bn: int,
) -> None:
    """Quantize unrotated `xr_bf16` (and H64-rotated `xr_bf16` when `n_cold_v > 0`) in VMEM under DMAs."""
    n_q_chunks = k_dim // q_bn
    hot_strips: list[jax.Array] = []
    for s_idx in range(g_blk // 32):
        r0 = s_idx * 32
        blk0 = xr_bf16[pl.ds(r0, 32), pl.ds(0, q_bn)].astype(jnp.float32)
        amax_h = jnp.max(jnp.abs(blk0), axis=-1, keepdims=True)
        for qc in range(1, n_q_chunks):
            blk = xr_bf16[pl.ds(r0, 32), pl.ds(qc * q_bn, q_bn)].astype(jnp.float32)
            amax_h = jnp.maximum(amax_h, jnp.max(jnp.abs(blk), axis=-1, keepdims=True))
        sc_h = jnp.where(amax_h > jnp.float32(0.0), amax_h * jnp.float32(1.0 / 127.0), jnp.float32(0.0))
        inv_h = jnp.where(
            sc_h > jnp.float32(0.0), jnp.float32(1.0) / jnp.maximum(sc_h, jnp.float32(1e-12)), jnp.float32(0.0)
        )
        for qc in range(n_q_chunks):
            c0 = qc * q_bn
            blk = xr_bf16[pl.ds(r0, 32), pl.ds(c0, q_bn)].astype(jnp.float32)
            xr_hot_i8_vmem[pl.ds(r0, 32), pl.ds(c0, q_bn)] = jnp.clip(
                jnp.rint(blk * inv_h), jnp.float32(-127.0), jnp.float32(127.0)
            ).astype(jnp.int8)
        hot_strips.append(jnp.broadcast_to(sc_h, (32, 128)))
    if g_blk < 128:
        hot_strips.append(jnp.zeros((128 - g_blk, 128), dtype=jnp.float32))
    sc_hot_128 = hot_strips[0] if len(hot_strips) == 1 else jnp.concatenate(hot_strips, axis=0)
    x_hot_sc_row_vmem[...] = jnp.transpose(sc_hot_128, (1, 0))[:bm, :]

    @pl.when(n_cold_v > jnp.int32(0))
    def _do_cold_prologue():
        n_g64_per_q = q_bn // 64
        cold_strips: list[jax.Array] = []
        for s_idx in range(g_blk // 32):
            r0 = s_idx * 32
            rot_chunks: list[jax.Array] = []
            amax_c = jnp.zeros((32, 1), dtype=jnp.float32)
            for qc in range(n_q_chunks):
                c0 = qc * q_bn
                raw_q = xr_bf16[pl.ds(r0, 32), pl.ds(c0, q_bn)]
                sub_r = [
                    (
                        jax.lax.dot(
                            raw_q[:, g_i * 64 : (g_i + 1) * 64],
                            h64_v,
                            preferred_element_type=jnp.float32,
                        )
                        * jnp.float32(W3_INV_SQRT_64)
                    ).astype(jnp.bfloat16).astype(jnp.float32)
                    for g_i in range(n_g64_per_q)
                ]
                rot_q = sub_r[0] if len(sub_r) == 1 else jnp.concatenate(sub_r, axis=1)
                amax_c = jnp.maximum(amax_c, jnp.max(jnp.abs(rot_q), axis=-1, keepdims=True))
                rot_chunks.append(rot_q)
            sc_c = jnp.where(amax_c > jnp.float32(0.0), amax_c * jnp.float32(1.0 / 127.0), jnp.float32(0.0))
            inv_c = jnp.where(
                sc_c > jnp.float32(0.0), jnp.float32(1.0) / jnp.maximum(sc_c, jnp.float32(1e-12)), jnp.float32(0.0)
            )
            for qc in range(n_q_chunks):
                c0 = qc * q_bn
                xr_cold_i8_vmem[pl.ds(r0, 32), pl.ds(c0, q_bn)] = jnp.clip(
                    jnp.rint(rot_chunks[qc] * inv_c), jnp.float32(-127.0), jnp.float32(127.0)
                ).astype(jnp.int8)
            cold_strips.append(jnp.broadcast_to(sc_c, (32, 128)))
        if g_blk < 128:
            cold_strips.append(jnp.zeros((128 - g_blk, 128), dtype=jnp.float32))
        sc_cold_128 = cold_strips[0] if len(cold_strips) == 1 else jnp.concatenate(cold_strips, axis=0)
        x_cold_sc_row_vmem[...] = jnp.transpose(sc_cold_128, (1, 0))[:bm, :]


# ---------------------------------------------------------------------------
# 3. Kernel 1: Fused Hot-W4 + Cold-Odd4 Small-Dedup (`1 <= T <= 8`, Decode & Verify-8!)
# ---------------------------------------------------------------------------
def mixed_w3w4_moe_tp4_small_dedup_pallas(
    x_bf16: jax.Array,                      # (n_tok, K) bf16, 1 <= n_tok <= 8
    topk_ids: jax.Array,                    # (n_tok, K_top) int32 (global expert IDs [0..e_hot+e_cold-1] or -1)
    topk_weights: jax.Array,                # (n_tok, K_top) f32/bf16
    w4_hot: W4A8TP4ExpertWeights,
    w3_cold: W3A8TP4Odd4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    group_size_w4: int = W4A8_DEFAULT_GROUP_SIZE,
    cold_gu_group_size: int | None = None,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    x_padded8: jax.Array | None = None,
    return_padded8: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """Single Dual-TC fused Hot-W4 + Cold-Odd4 SMEM-dedup kernel for `1 <= T <= 8` (`T=1` & `T=8` verify!).

    Replaces two separate MoE pipelines with W4's exact direct-accumulation schedule:
      - Zero XLA sort, zero 64-row padding, zero MXU gather/scatter, zero dummy W4 expert 0 at `T=1`.
      - Quantizes both `x` and `x @ H_64` in VMEM under the first weight DMA.
      - Runs Hot W4 experts then Cold Odd-INT4 experts in one kernel, prefetching `cold[0]` before
        the last hot expert finishes, into ONE shared `(8, D) f32` accumulator and ONE TP `psum`.
    """
    is_4d = w4_hot.w_gu_i4.ndim == 4
    h_gu_i4, h_gu_sc, h_dn_i4, h_dn_sc = w4_hot
    c_gu_u32, c_gu_sc, c_dn_u32, c_dn_sc = w3_cold

    e_hot = int(h_gu_i4.shape[1] if is_4d else h_gu_i4.shape[0])
    e_cold = int(c_gu_u32.shape[1] if is_4d else c_gu_u32.shape[0])
    e_tot = e_hot + e_cold
    k_dim = int(h_gu_i4.shape[-2])
    two_i = int(h_gu_i4.shape[-1])
    i_loc = int(h_dn_i4.shape[-2])
    d_dim = int(h_dn_i4.shape[-1])
    h_gu_sc_rows = int(h_gu_sc.shape[-2])
    h_dn_sc_rows = int(h_dn_sc.shape[-2])
    c_gu_sc_rows = int(c_gu_sc.shape[-2])
    c_dn_sc_rows = int(c_dn_sc.shape[-2])
    k_gu_u32_rows = int(c_gu_u32.shape[-2])
    k_dn_u32_rows = int(c_dn_u32.shape[-2])
    d_dn_u32_cols = int(c_dn_u32.shape[-1])

    n_groups_i_w4 = i_loc // group_size_w4
    n_groups_i_w3 = i_loc // W3_GROUP_SIZE
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols

    n_tok = int(x_bf16.shape[0])
    k_top = int(topk_ids.shape[1])
    if n_tok < 1 or n_tok > 8:
        raise ValueError(f"mixed_w3w4_moe_tp4_small_dedup_pallas expects 1 <= n_tok <= 8, got {n_tok}")
    n_routes = n_tok * k_top
    if n_routes == 0:
        out_z = jnp.zeros((8 if return_padded8 else n_tok, d_dim), dtype=jnp.bfloat16)
        return jax.lax.psum(out_z, axis_name=axis_name) if axis_name is not None else out_z

    pad_t = 8 - n_tok
    if x_padded8 is not None and int(x_padded8.shape[0]) == 8:
        x8_hot = x_padded8.astype(jnp.bfloat16)
    else:
        x_bf = x_bf16.astype(jnp.bfloat16)
        x8_hot = jnp.pad(x_bf, ((0, pad_t), (0, 0))) if pad_t > 0 else x_bf
    n_groups_k_w3 = k_dim // W3_GROUP_SIZE

    dn_sub_w4 = 1152 if (d_dim % 1152 == 0) else (512 if (d_dim % 512 == 0) else d_dim)
    n_dn_sub_w4 = d_dim // dn_sub_w4
    dn_odd4_plan = _build_dn_odd4_plan(d_dim, 8)
    gu_col_chunks = ((0, 512), (512, 640)) if two_i == 1152 else ((0, two_i),)
    x_gu_slice_w4 = (
        384
        if (k_dim % 384 == 0 and 384 % group_size_w4 == 0)
        else (256 if (k_dim % 256 == 0 and 256 % group_size_w4 == 0) else k_dim)
    )

    m_hot = max(2, ((min(n_routes, e_hot) + 1) // 2) * 2)
    m_cold = max(2, ((min(n_routes, e_cold) + 1) // 2) * 2)
    k_is_pow2 = (k_top & (k_top - 1)) == 0
    k_shift = k_top.bit_length() - 1

    raw_ids_flat = topk_ids.astype(jnp.int32).reshape(-1)
    raw_rw_flat = topk_weights.astype(jnp.float32).reshape(-1)
    l_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    h64_bf16 = get_h64_sign_bf16()
    is_interp = bool(interpret) or _is_tpu_interpret_mode(False)

    def _kfn_fused_small(
        raw_ids_s,
        raw_rw_s,
        ly_s,
        xr_hot,
        h64_ref,
        h_gu_hbm,
        h_gus_hbm,
        h_dn_hbm,
        h_dns_hbm,
        c_gu_hbm,
        c_gus_hbm,
        c_dn_hbm,
        c_dns_hbm,
        orf,
        # Scratch VMEM (hot + cold double-buffered weight rings + tiny activations + shared acc)
        h_gu_vmem,
        h_gus_vmem,
        h_dn_vmem,
        h_dns_vmem,
        c_gu_vmem,
        c_gus_vmem,
        c_dn_vmem,
        c_dns_vmem,
        x_i8_hot_vmem,
        x_sc_hot_vmem,
        x_i8_cold_vmem,
        x_sc_cold_vmem,
        acc_out_vmem,
        # Scratch SMEM
        slot_map_s,
        u_hot_exp_s,
        u_hot_rw_s,
        u_cold_exp_s,
        u_cold_rw_s,
        counts_s,
        # Semaphores
        sem_h_gu_w,
        sem_h_gu_s,
        sem_h_dn_w,
        sem_h_dn_s,
        sem_c_gu_w,
        sem_c_gu_s,
        sem_c_dn_w,
        sem_c_dn_s,
    ):
        tc = pl.program_id(0)
        l_idx = ly_s[0]
        h64_v = h64_ref[...]

        # 1. Single O(E_tot + n_routes) SMEM direct-table dedup splitting hot [0..e_hot-1] vs cold [e_hot..e_tot-1]
        def _init_map(i, _):
            slot_map_s[i] = jnp.int32(-1)
            return None

        jax.lax.fori_loop(jnp.int32(0), jnp.int32(e_tot), _init_map, None)
        counts_s[0] = jnp.int32(0)  # n_hot_uniq
        counts_s[1] = jnp.int32(0)  # n_cold_uniq

        def _dedup_route(idx, _):
            tok = (idx >> jnp.int32(k_shift)) if k_is_pow2 else jax.lax.div(idx, jnp.int32(k_top))
            eid = raw_ids_s[idx]
            rw = raw_rw_s[idx]
            is_valid = (eid >= jnp.int32(0)) & (eid < jnp.int32(e_tot)) & (rw > jnp.float32(0.0))

            @pl.when(is_valid)
            def _handle():
                is_hot = eid < jnp.int32(e_hot)
                slot = slot_map_s[eid]
                is_new = slot < jnp.int32(0)

                @pl.when(is_hot)
                def _do_hot():
                    cur = counts_s[0]

                    @pl.when(is_new)
                    def _alloc_h():
                        slot_map_s[eid] = cur
                        u_hot_exp_s[cur] = eid
                        for r in range(8):
                            u_hot_rw_s[cur, r] = jnp.float32(0.0)
                        counts_s[0] = cur + jnp.int32(1)

                    eff = jnp.where(is_new, cur, slot)
                    u_hot_rw_s[eff, tok] = u_hot_rw_s[eff, tok] + rw

                @pl.when(~is_hot)
                def _do_cold():
                    cur = counts_s[1]

                    @pl.when(is_new)
                    def _alloc_c():
                        slot_map_s[eid] = cur
                        u_cold_exp_s[cur] = eid - jnp.int32(e_hot)
                        for r in range(8):
                            u_cold_rw_s[cur, r] = jnp.float32(0.0)
                        counts_s[1] = cur + jnp.int32(1)

                    eff = jnp.where(is_new, cur, slot)
                    u_cold_rw_s[eff, tok] = u_cold_rw_s[eff, tok] + rw

            return None

        jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_routes), _dedup_route, None)
        n_hot = counts_s[0]
        n_cold = counts_s[1]
        my_hot = (n_hot + jnp.int32(1) - tc) >> jnp.int32(1)
        my_cold = (n_cold + jnp.int32(1) - tc) >> jnp.int32(1)
        has_any = (my_hot > jnp.int32(0)) | (my_cold > jnp.int32(0))

        def _h_gu_src(eid):
            return (h_gu_hbm.at[l_idx, eid], h_gus_hbm.at[l_idx, eid]) if is_4d else (h_gu_hbm.at[eid], h_gus_hbm.at[eid])

        def _h_dn_src(eid):
            return (h_dn_hbm.at[l_idx, eid], h_dns_hbm.at[l_idx, eid]) if is_4d else (h_dn_hbm.at[eid], h_dns_hbm.at[eid])

        def _c_gu_src(eid):
            return (c_gu_hbm.at[l_idx, eid], c_gus_hbm.at[l_idx, eid]) if is_4d else (c_gu_hbm.at[eid], c_gus_hbm.at[eid])

        def _c_dn_src(eid):
            return (c_dn_hbm.at[l_idx, eid], c_dns_hbm.at[l_idx, eid]) if is_4d else (c_dn_hbm.at[eid], c_dns_hbm.at[eid])

        def _start_h_gu(sl, eid):
            ws, ss = _h_gu_src(eid)
            pltpu.make_async_copy(ws, h_gu_vmem.at[sl], sem_h_gu_w.at[sl]).start()
            pltpu.make_async_copy(ss, h_gus_vmem.at[sl], sem_h_gu_s.at[sl]).start()

        def _wait_h_gu(sl, eid):
            ws, ss = _h_gu_src(eid)
            pltpu.make_async_copy(ws, h_gu_vmem.at[sl], sem_h_gu_w.at[sl]).wait()
            pltpu.make_async_copy(ss, h_gus_vmem.at[sl], sem_h_gu_s.at[sl]).wait()

        def _start_h_dn(sl, eid):
            ws, ss = _h_dn_src(eid)
            pltpu.make_async_copy(ws, h_dn_vmem.at[sl], sem_h_dn_w.at[sl]).start()
            pltpu.make_async_copy(ss, h_dns_vmem.at[sl], sem_h_dn_s.at[sl]).start()

        def _wait_h_dn(sl, eid):
            ws, ss = _h_dn_src(eid)
            pltpu.make_async_copy(ws, h_dn_vmem.at[sl], sem_h_dn_w.at[sl]).wait()
            pltpu.make_async_copy(ss, h_dns_vmem.at[sl], sem_h_dn_s.at[sl]).wait()

        def _start_c_gu(sl, eid):
            ws, ss = _c_gu_src(eid)
            pltpu.make_async_copy(ws, c_gu_vmem.at[sl], sem_c_gu_w.at[sl]).start()
            pltpu.make_async_copy(ss, c_gus_vmem.at[sl], sem_c_gu_s.at[sl]).start()

        def _wait_c_gu(sl, eid):
            ws, ss = _c_gu_src(eid)
            pltpu.make_async_copy(ws, c_gu_vmem.at[sl], sem_c_gu_w.at[sl]).wait()
            pltpu.make_async_copy(ss, c_gus_vmem.at[sl], sem_c_gu_s.at[sl]).wait()

        def _start_c_dn(sl, eid):
            ws, ss = _c_dn_src(eid)
            pltpu.make_async_copy(ws, c_dn_vmem.at[sl], sem_c_dn_w.at[sl]).start()
            pltpu.make_async_copy(ss, c_dns_vmem.at[sl], sem_c_dn_s.at[sl]).start()

        def _wait_c_dn(sl, eid):
            ws, ss = _c_dn_src(eid)
            pltpu.make_async_copy(ws, c_dn_vmem.at[sl], sem_c_dn_w.at[sl]).wait()
            pltpu.make_async_copy(ss, c_dns_vmem.at[sl], sem_c_dn_s.at[sl]).wait()

        @pl.when(has_any)
        def _run_active():
            # Saturation prologue: queue GU+DN for slots 0 & 1 BEFORE input quantization / zeroing!
            @pl.when(my_hot > jnp.int32(0))
            def _kick_h0():
                eh0 = u_hot_exp_s[tc]
                _start_h_gu(0, eh0)
                _start_h_dn(0, eh0)

                @pl.when(my_hot > jnp.int32(1))
                def _kick_h1():
                    eh1 = u_hot_exp_s[jnp.int32(2) + tc]
                    _start_h_gu(1, eh1)
                    _start_h_dn(1, eh1)

            @pl.when((my_hot == jnp.int32(0)) & (my_cold > jnp.int32(0)))
            def _kick_c0():
                ec0 = u_cold_exp_s[tc]
                _start_c_gu(0, ec0)
                _start_c_dn(0, ec0)

                @pl.when(my_cold > jnp.int32(1))
                def _kick_c1():
                    ec1 = u_cold_exp_s[jnp.int32(2) + tc]
                    _start_c_gu(1, ec1)
                    _start_c_dn(1, ec1)

            @pl.when(my_hot > jnp.int32(0))
            def _q_hot():
                xh_i8, xh_sc = _tp4_quantize_vmem_i8(xr_hot[...].astype(jnp.float32))
                x_i8_hot_vmem[...] = xh_i8
                x_sc_hot_vmem[...] = xh_sc

            @pl.when(my_cold > jnp.int32(0))
            def _q_cold():
                x_rot_f32 = _vmem_block_fwht_64_bf16(
                    xr_hot[...].astype(jnp.float32), h64_v, n_groups_i=n_groups_k_w3
                )
                xc_i8, xc_sc = _tp4_quantize_vmem_i8(x_rot_f32)
                x_i8_cold_vmem[...] = xc_i8
                x_sc_cold_vmem[...] = xc_sc

            acc_out_vmem[...] = jnp.zeros((8, d_dim), dtype=jnp.float32)

            # Phase A: Hot W4 experts (spill-free VMEM streaming + 2-slot GU/DN ring + early cold[0..1] prefetch)
            @pl.when(my_hot > jnp.int32(0))
            def _run_hot_loop():
                def _hot_step(st, _):
                    u_idx = st * jnp.int32(2) + tc
                    eid = u_hot_exp_s[u_idx]
                    sl = st & jnp.int32(1)
                    has_next2 = (st + jnp.int32(2)) < my_hot
                    next2_u = jnp.minimum((st + jnp.int32(2)) * jnp.int32(2) + tc, jnp.int32(m_hot - 1))
                    x_sc_reg = x_sc_hot_vmem[...]

                    # Zero-bubble handoff: queue cold[0..1] GU+DN before last hot expert's compute!
                    @pl.when((st + jnp.int32(1) == my_hot) & (my_cold > jnp.int32(0)))
                    def _pref_c0_early():
                        ec0 = u_cold_exp_s[tc]
                        _start_c_gu(0, ec0)
                        _start_c_dn(0, ec0)

                        @pl.when(my_cold > jnp.int32(1))
                        def _pref_c1_early():
                            ec1 = u_cold_exp_s[jnp.int32(2) + tc]
                            _start_c_gu(1, ec1)
                            _start_c_dn(1, ec1)

                    _wait_h_gu(sl, eid)
                    acc_gu = _tp4_accum_gu_w4a8_colsplit_streamed(
                        x_i8_hot_vmem,
                        h_gu_vmem.at[sl],
                        h_gus_vmem.at[sl],
                        bm=8,
                        k_dim=k_dim,
                        group_size=group_size_w4,
                        x_gu_slice=x_gu_slice_w4,
                        gu_col_chunks=gu_col_chunks,
                    )

                    @pl.when(has_next2)
                    def _pref_h_gu():
                        _start_h_gu(sl, u_hot_exp_s[next2_u])

                    hf = _tp4_situ_from_packed_gu(
                        acc_gu * x_sc_reg,
                        bm=8,
                        main_cols=main_cols,
                        tail_cols=tail_cols,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                    )
                    hi8, hsc = _tp4_quantize_vmem_i8(hf)
                    row_rw = jnp.stack([u_hot_rw_s[u_idx, r] for r in range(8)], axis=0)[:, None]
                    srw = hsc * row_rw

                    _wait_h_dn(sl, eid)
                    for sub in range(n_dn_sub_w4):
                        c0 = sub * dn_sub_w4
                        dc = _tp4_accum_dn_w4a8_chunk(
                            hi8,
                            h_dn_vmem.at[sl],
                            h_dns_vmem.at[sl],
                            bm=8,
                            col_start=c0,
                            col_width=dn_sub_w4,
                            n_groups_i=n_groups_i_w4,
                            group_size=group_size_w4,
                        )
                        acc_out_vmem[:, pl.ds(c0, dn_sub_w4)] = (
                            acc_out_vmem[:, pl.ds(c0, dn_sub_w4)] + dc * srw
                        )

                    @pl.when(has_next2)
                    def _pref_h_dn():
                        _start_h_dn(sl, u_hot_exp_s[next2_u])

                    return None

                jax.lax.fori_loop(jnp.int32(0), my_hot, _hot_step, None)

            # Phase B: Cold Odd-INT4 W3 experts (spill-free VMEM streaming + wide 1024-col DN dots!)
            @pl.when(my_cold > jnp.int32(0))
            def _run_cold_loop():
                def _cold_step(st, _):
                    u_idx = st * jnp.int32(2) + tc
                    eid = u_cold_exp_s[u_idx]
                    sl = st & jnp.int32(1)
                    has_next2 = (st + jnp.int32(2)) < my_cold
                    next2_u = jnp.minimum((st + jnp.int32(2)) * jnp.int32(2) + tc, jnp.int32(m_cold - 1))
                    x_sc_reg = x_sc_cold_vmem[...]

                    _wait_c_gu(sl, eid)
                    acc_gu = _tp4_accum_gu_odd4_colsplit_streamed(
                        x_i8_cold_vmem,
                        c_gu_vmem.at[sl],
                        c_gus_vmem.at[sl],
                        bm=8,
                        k_dim=k_dim,
                        gu_col_chunks=gu_col_chunks,
                        is_x_reg=False,
                        cold_gu_group_size=cold_gu_group_size,
                    )

                    @pl.when(has_next2)
                    def _pref_c_gu():
                        _start_c_gu(sl, u_cold_exp_s[next2_u])

                    hf = _tp4_situ_from_packed_gu(
                        acc_gu * x_sc_reg,
                        bm=8,
                        main_cols=main_cols,
                        tail_cols=tail_cols,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                    )
                    hf_rot = _vmem_block_fwht_64_bf16(hf, h64_v, n_groups_i=n_groups_i_w3)
                    hi8, hsc = _tp4_quantize_vmem_i8(hf_rot)
                    row_rw = jnp.stack([u_cold_rw_s[u_idx, r] for r in range(8)], axis=0)[:, None]
                    srw = hsc * row_rw

                    _wait_c_dn(sl, eid)
                    for b_start, n_b512 in dn_odd4_plan:
                        c0 = b_start * 512
                        cw = n_b512 * 512
                        dc = _tp4_accum_dn_odd4_chunks(
                            hi8,
                            c_dn_vmem.at[sl],
                            c_dns_vmem.at[sl],
                            bm=8,
                            block512_start=b_start,
                            n_blocks512=n_b512,
                            n_groups_i=n_groups_i_w3,
                        )
                        acc_out_vmem[:, pl.ds(c0, cw)] = acc_out_vmem[:, pl.ds(c0, cw)] + dc * srw

                    @pl.when(has_next2)
                    def _pref_c_dn():
                        _start_c_dn(sl, u_cold_exp_s[next2_u])

                    return None

                jax.lax.fori_loop(jnp.int32(0), my_cold, _cold_step, None)

            orf[0] = acc_out_vmem[...]

        @pl.when(~has_any)
        def _run_empty():
            orf[0] = jnp.zeros((8, d_dim), dtype=jnp.float32)

    cparams_kw: dict[str, Any] = {
        "dimension_semantics": ("parallel",),
        "disable_bounds_checks": (not is_interp),
        "disable_semaphore_checks": (not is_interp),
    }
    if not is_interp:
        cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

    est_uniq_s = max(
        1,
        min(e_tot, n_routes, int(round(e_tot * (1.0 - ((e_tot - 1.0) / max(1, e_tot)) ** n_routes)))),
    )
    avg_exp_bytes_s = int(
        0.6 * ((k_dim * two_i // 2) + (h_gu_sc_rows * two_i * 2) + (i_loc * d_dim // 2) + (h_dn_sc_rows * d_dim * 2))
        + 0.4 * ((k_gu_u32_rows * two_i * 4) + (c_gu_sc_rows * two_i * 2) + (k_dn_u32_rows * d_dn_u32_cols * 4) + (c_dn_sc_rows * d_dim * 2))
    )
    cost_est_small = pl.CostEstimate(
        flops=int(16 * est_uniq_s * (k_dim * two_i + i_loc * d_dim)),
        transcendentals=int(24 * est_uniq_s * i_loc),
        bytes_accessed=int(est_uniq_s * avg_exp_bytes_s + 8 * k_dim * 2 + 16 * d_dim * 4),
    )

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    with _fused_interpret_mesh_ctx():
        y2 = pl.pallas_call(
            _kfn_fused_small,
            out_shape=jax.ShapeDtypeStruct((2, 8, d_dim), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(2,),
                in_specs=[
                    pl.BlockSpec((8, k_dim), lambda tc, *_: (0, 0)),
                    pl.BlockSpec((64, 64), lambda tc, *_: (0, 0)),
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                ],
                out_specs=pl.BlockSpec((1, 8, d_dim), lambda tc, *_: (tc, 0, 0)),
                scratch_shapes=[
                    pltpu.VMEM((2, k_dim, two_i), jnp.int4),
                    pltpu.VMEM((2, h_gu_sc_rows, two_i), h_gu_sc.dtype),
                    pltpu.VMEM((2, i_loc, d_dim), jnp.int4),
                    pltpu.VMEM((2, h_dn_sc_rows, d_dim), h_dn_sc.dtype),
                    pltpu.VMEM((2, k_gu_u32_rows, two_i), jnp.uint32),
                    pltpu.VMEM((2, c_gu_sc_rows, two_i), c_gu_sc.dtype),
                    pltpu.VMEM((2, k_dn_u32_rows, d_dn_u32_cols), jnp.uint32),
                    pltpu.VMEM((2, c_dn_sc_rows, d_dim), c_dn_sc.dtype),
                    pltpu.VMEM((8, k_dim), jnp.int8),
                    pltpu.VMEM((8, 1), jnp.float32),
                    pltpu.VMEM((8, k_dim), jnp.int8),
                    pltpu.VMEM((8, 1), jnp.float32),
                    pltpu.VMEM((8, d_dim), jnp.float32),
                    pltpu.SMEM((e_tot,), jnp.int32),
                    pltpu.SMEM((m_hot,), jnp.int32),
                    pltpu.SMEM((m_hot, 8), jnp.float32),
                    pltpu.SMEM((m_cold,), jnp.int32),
                    pltpu.SMEM((m_cold, 8), jnp.float32),
                    pltpu.SMEM((2,), jnp.int32),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(**cparams_kw),
            cost_estimate=cost_est_small,
            interpret=is_interp,
            name="inkling2_v5p_mixed_w3w4_odd4_small_dedup_tp4",
        )(
            raw_ids_flat,
            raw_rw_flat,
            l_arr,
            x8_hot,
            h64_bf16,
            h_gu_i4,
            h_gu_sc,
            h_dn_i4,
            h_dn_sc,
            c_gu_u32,
            c_gu_sc,
            c_dn_u32,
            c_dn_sc,
        )

    out_8 = (y2[0] + y2[1]).astype(jnp.bfloat16)
    out_loc = out_8 if (return_padded8 or pad_t == 0) else out_8[:n_tok]
    if axis_name is not None:
        return jax.lax.psum(out_loc, axis_name=axis_name)
    return out_loc


# ---------------------------------------------------------------------------
# 4. Kernel 2: Fused Hot-W4 + Cold-Odd4 Dedup-in-VMEM (`9 <= T <= 256`, Batched Decode!)
# ---------------------------------------------------------------------------
def mixed_w3w4_moe_tp4_dedup_in_vmem_pallas(
    x_bf16: jax.Array,                      # (n_tok, K) bf16, 1 <= n_tok <= 256
    topk_ids: jax.Array,                    # (n_tok, K_top) int32 (global IDs [0..e_hot+e_cold-1] or -1)
    topk_weights: jax.Array,                # (n_tok, K_top) f32/bf16
    w4_hot: W4A8TP4ExpertWeights,
    w3_cold: W3A8TP4Odd4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    group_size_w4: int = W4A8_DEFAULT_GROUP_SIZE,
    cold_gu_group_size: int | None = None,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    x_padded8: jax.Array | None = None,
    return_padded8: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """Single Dual-TC fused Hot-W4 + Cold-Odd4 dedup-in-VMEM kernel for `9 <= T <= 256` (`T=32, 64, 160`!).

    Uses ONE `jax.lax.sort` over all routes (hot IDs `[0..e_hot-1]` naturally precede cold IDs
    `[e_hot..e_tot-1]`), ONE kernel launch, ONE shared `acc_out_vmem`, `512/640` GU column split,
    and 3-to-4 Odd-INT4 cold decode.
    """
    is_4d = w4_hot.w_gu_i4.ndim == 4
    h_gu_i4, h_gu_sc, h_dn_i4, h_dn_sc = w4_hot
    c_gu_u32, c_gu_sc, c_dn_u32, c_dn_sc = w3_cold

    e_hot = int(h_gu_i4.shape[1] if is_4d else h_gu_i4.shape[0])
    e_cold = int(c_gu_u32.shape[1] if is_4d else c_gu_u32.shape[0])
    e_tot = e_hot + e_cold
    k_dim = int(h_gu_i4.shape[-2])
    two_i = int(h_gu_i4.shape[-1])
    i_loc = int(h_dn_i4.shape[-2])
    d_dim = int(h_dn_i4.shape[-1])
    h_gu_sc_rows = int(h_gu_sc.shape[-2])
    h_dn_sc_rows = int(h_dn_sc.shape[-2])
    c_gu_sc_rows = int(c_gu_sc.shape[-2])
    c_dn_sc_rows = int(c_dn_sc.shape[-2])
    k_gu_u32_rows = int(c_gu_u32.shape[-2])
    k_dn_u32_rows = int(c_dn_u32.shape[-2])
    d_dn_u32_cols = int(c_dn_u32.shape[-1])

    n_groups_i_w4 = i_loc // group_size_w4
    n_groups_i_w3 = i_loc // W3_GROUP_SIZE
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols

    n_tok = int(x_bf16.shape[0])
    k_top = int(topk_ids.shape[1])
    if n_tok < 1 or n_tok > 256:
        raise ValueError(
            f"mixed_w3w4_moe_tp4_dedup_in_vmem_pallas expects 1 <= n_tok <= 256, got {n_tok}"
        )
    if return_padded8:
        raise ValueError(
            "return_padded8 is only supported by mixed_w3w4_moe_tp4_small_dedup_pallas (n_tok <= 8)"
        )
    _ = x_padded8
    n_routes = n_tok * k_top
    if n_routes > 0xFFFF or e_tot > 0x3FFF:
        raise ValueError(
            f"Route packing limit exceeded in mixed_w3w4_moe_tp4_dedup_in_vmem_pallas: "
            f"n_routes={n_routes} (max 65535), e_tot={e_tot} (max 16383)"
        )
    if n_routes == 0:
        return jnp.zeros((n_tok, d_dim), dtype=jnp.bfloat16)

    m_routes = max(1, n_routes)
    k_is_pow2 = (k_top & (k_top - 1)) == 0
    k_shift = k_top.bit_length() - 1

    if n_tok <= 128:
        bm, bm_shift, b_t, bt_shift = 8, 3, 8, 3
        t_pad = ((n_tok + 7) // 8) * 8
        n_t_blks = t_pad // 8
        g_blk0 = max(64, ((n_tok + 31) // 32) * 32)
        g_blk1 = 0
        g_pad = g_blk0
        n_g_blks = 1
    else:
        bm, bm_shift, b_t, bt_shift = 16, 4, 16, 4
        t_pad = ((n_tok + 15) // 16) * 16
        n_t_blks = t_pad // 16
        g_blk0 = 128
        g_blk1 = max(64, ((n_tok - 128 + 31) // 32) * 32)
        g_pad = 128 + g_blk1
        n_g_blks = 2

    use_prologue_quant = n_tok <= 128
    x_bf = x_bf16.astype(jnp.bfloat16)
    if use_prologue_quant:
        x_bf_pad = jnp.pad(x_bf, ((0, g_pad - n_tok), (0, 0))) if g_pad > n_tok else x_bf
        x_hot_i8_pad = x_cold_i8_pad = x_hot_sc_pad = x_cold_sc_pad = None
    else:
        x_bf_pad = None
        x_hot_i8, x_hot_sc = dynamic_quantize_activations_i8(x_bf)
        x_rot_bf = block_fwht_64_last(x_bf, dtype=jnp.bfloat16)
        x_cold_i8, x_cold_sc = dynamic_quantize_activations_i8(x_rot_bf)
        x_hot_i8_pad = jnp.pad(x_hot_i8, ((0, g_pad - n_tok), (0, 0))) if g_pad > n_tok else x_hot_i8
        x_cold_i8_pad = jnp.pad(x_cold_i8, ((0, g_pad - n_tok), (0, 0))) if g_pad > n_tok else x_cold_i8
        x_hot_sc_f32 = x_hot_sc.astype(jnp.float32)
        x_cold_sc_f32 = x_cold_sc.astype(jnp.float32)
        x_hot_sc_pad = jnp.pad(x_hot_sc_f32, (0, g_pad - n_tok)) if g_pad > n_tok else x_hot_sc_f32
        x_cold_sc_pad = jnp.pad(x_cold_sc_f32, (0, g_pad - n_tok)) if g_pad > n_tok else x_cold_sc_f32

    # 2. ONE single-key XLA CSR sort over ALL routes (`[0..e_hot-1]` naturally precede `[e_hot..e_tot-1]`!)
    raw_ids_flat = topk_ids.astype(jnp.int32).reshape(-1)
    raw_rw_flat = topk_weights.astype(jnp.float32).reshape(-1)
    valid_r = (raw_ids_flat >= jnp.int32(0)) & (raw_ids_flat < jnp.int32(e_tot)) & (raw_rw_flat > jnp.float32(0.0))
    flat_eid = jnp.where(valid_r, raw_ids_flat, jnp.int32(e_tot))
    flat_rw = jnp.where(valid_r, raw_rw_flat, jnp.float32(0.0))
    route_idx = jnp.arange(m_routes, dtype=jnp.int32)
    sort_key = (flat_eid << jnp.int32(16)) | route_idx

    sorted_key, sorted_rw = jax.lax.sort([sort_key, flat_rw], dimension=0, is_stable=False, num_keys=1)
    sorted_eid = sorted_key >> jnp.int32(16)
    sorted_ridx = sorted_key & jnp.int32(0xFFFF)
    sorted_tok_raw = (sorted_ridx >> jnp.int32(k_shift)) if k_is_pow2 else jax.lax.div(sorted_ridx, jnp.int32(k_top))
    is_valid_s = sorted_eid < jnp.int32(e_tot)
    sorted_tok = jnp.where(is_valid_s, sorted_tok_raw, jnp.int32(-1))

    max_uniq = max(2, ((min(m_routes, e_tot) + 1) // 2) * 2)
    total_valid = jnp.sum(is_valid_s.astype(jnp.int32))
    is_new = is_valid_s & jnp.concatenate(
        [jnp.ones((1,), dtype=jnp.bool_), sorted_eid[1:] != sorted_eid[:-1]], axis=0
    )
    u_pos = jnp.cumsum(is_new.astype(jnp.int32)) - jnp.int32(1)
    n_tot_uniq = jnp.sum(is_new.astype(jnp.int32))
    n_hot_uniq = jnp.sum((is_new & (sorted_eid < jnp.int32(e_hot))).astype(jnp.int32))

    exp_buf = (
        jnp.zeros((max_uniq + 1,), dtype=jnp.int32)
        .at[jnp.where(is_new, u_pos, jnp.int32(max_uniq))]
        .set(jnp.where(is_new, sorted_eid, jnp.int32(0)))
    )
    u_exp = exp_buf[:max_uniq]
    start_init = jnp.broadcast_to(total_valid, (max_uniq + 2,))
    start_buf = start_init.at[jnp.where(is_new, u_pos, jnp.int32(max_uniq + 1))].set(route_idx)
    u_start = start_buf[:max_uniq]
    u_cnt = start_buf[1 : max_uniq + 1] - u_start

    eff_l = jnp.int32(0) if layer_idx is None else jnp.asarray(layer_idx, dtype=jnp.int32).reshape(())
    meta = jnp.stack([eff_l, n_hot_uniq, n_tot_uniq], axis=0)
    h64_bf16 = get_h64_sign_bf16()

    if bm == 8:
        x_bn_cands = [1536, 1152, 768, 512, 384, 256, 128]
        dn_w4_cands = [1152, 768, 512, 384, 256, 128]
    else:
        x_bn_cands = [768, 512, 384, 256, 128]
        dn_w4_cands = [768, 1152, 512, 384, 256, 128]
    x_bn = next((c for c in x_bn_cands if k_dim % c == 0), k_dim)
    n_x_chunks = k_dim // x_bn
    q_bn = next((c for c in (768, 512, 384, 256, 128, 64) if k_dim % c == 0 and c % 64 == 0), k_dim)
    dn_sub_w4 = next((c for c in dn_w4_cands if d_dim % c == 0), d_dim)
    n_dn_sub_w4 = d_dim // dn_sub_w4
    dn_odd4_plan = _build_dn_odd4_plan(d_dim, bm)
    gu_col_chunks = ((0, 512), (512, 640)) if two_i == 1152 else ((0, two_i),)
    x_gu_slice_w4 = (
        384
        if (k_dim % 384 == 0 and 384 % group_size_w4 == 0)
        else (256 if (k_dim % 256 == 0 and 256 % group_size_w4 == 0) else k_dim)
    )
    n_w_slots = 3

    est_uniq_d = max(
        1,
        min(e_tot, m_routes, int(round(e_tot * (1.0 - ((e_tot - 1.0) / max(1, e_tot)) ** m_routes)))),
    )
    est_rows_d = max(est_uniq_d, (m_routes + bm - 1) // bm) * bm
    avg_exp_bytes_d = int(
        0.6 * ((k_dim * two_i // 2) + (h_gu_sc_rows * two_i * 2) + (i_loc * d_dim // 2) + (h_dn_sc_rows * d_dim * 2))
        + 0.4 * ((k_gu_u32_rows * two_i * 4) + (c_gu_sc_rows * two_i * 2) + (k_dn_u32_rows * d_dn_u32_cols * 4) + (c_dn_sc_rows * d_dim * 2))
    )
    cost_est_dedup = pl.CostEstimate(
        flops=int(
            6 * g_pad * k_dim
            + 2 * est_rows_d * (g_pad * k_dim + k_dim * two_i + i_loc * d_dim + 2 * b_t * d_dim)
        ),
        transcendentals=int(3 * est_rows_d * i_loc),
        bytes_accessed=int(est_uniq_d * avg_exp_bytes_d + g_pad * k_dim * 2 + 2 * t_pad * d_dim * 4),
    )

    is_interp = bool(interpret) or _is_tpu_interpret_mode(False)

    def _run_dedup_body(
        u_exp_s,
        u_start_s,
        u_cnt_s,
        sorted_tok_s,
        sorted_rw_s,
        x_hot_sc_s,
        x_cold_sc_s,
        meta_s,
        xr_bf16_in,
        xr_hot_i8_in,
        xr_cold_i8_in,
        h64_ref,
        h_gu_hbm,
        h_gus_hbm,
        h_dn_hbm,
        h_dns_hbm,
        c_gu_hbm,
        c_gus_hbm,
        c_dn_hbm,
        c_dns_hbm,
        orf,
        h_gu_vmem,
        h_gus_vmem,
        h_dn_vmem,
        h_dns_vmem,
        c_gu_vmem,
        c_gus_vmem,
        c_dn_vmem,
        c_dns_vmem,
        xr_hot_i8_scr,
        x_hot_sc_row_scr,
        xr_cold_i8_scr,
        x_cold_sc_row_scr,
        sub_x_i8_vmem,
        y_hi_vmem,
        y_lo_vmem,
        acc_out_vmem,
        act_tb_s,
        sem_h_gu_w,
        sem_h_gu_s,
        sem_h_dn_w,
        sem_h_dn_s,
        sem_c_gu_w,
        sem_c_gu_s,
        sem_c_dn_w,
        sem_c_dn_s,
    ):
        tc = pl.program_id(0)
        l_idx = meta_s[0]
        n_hot_v = meta_s[1]
        n_tot_v = meta_s[2]
        n_cold_v = n_tot_v - n_hot_v
        my_hot = (n_hot_v + jnp.int32(1) - tc) >> jnp.int32(1)
        my_cold = (n_cold_v + jnp.int32(1) - tc) >> jnp.int32(1)
        has_any = (my_hot > jnp.int32(0)) | (my_cold > jnp.int32(0))
        h64_v = h64_ref[...]

        def _h_gu_src(eid):
            return (h_gu_hbm.at[l_idx, eid], h_gus_hbm.at[l_idx, eid]) if is_4d else (h_gu_hbm.at[eid], h_gus_hbm.at[eid])

        def _h_dn_src(eid):
            return (h_dn_hbm.at[l_idx, eid], h_dns_hbm.at[l_idx, eid]) if is_4d else (h_dn_hbm.at[eid], h_dns_hbm.at[eid])

        def _c_gu_src(eid):
            return (c_gu_hbm.at[l_idx, eid], c_gus_hbm.at[l_idx, eid]) if is_4d else (c_gu_hbm.at[eid], c_gus_hbm.at[eid])

        def _c_dn_src(eid):
            return (c_dn_hbm.at[l_idx, eid], c_dns_hbm.at[l_idx, eid]) if is_4d else (c_dn_hbm.at[eid], c_dns_hbm.at[eid])

        def _start_h_gu(sl, eid):
            ws, ss = _h_gu_src(eid)
            pltpu.make_async_copy(ws, h_gu_vmem.at[sl], sem_h_gu_w.at[sl]).start()
            pltpu.make_async_copy(ss, h_gus_vmem.at[sl], sem_h_gu_s.at[sl]).start()

        def _wait_h_gu(sl, eid):
            ws, ss = _h_gu_src(eid)
            pltpu.make_async_copy(ws, h_gu_vmem.at[sl], sem_h_gu_w.at[sl]).wait()
            pltpu.make_async_copy(ss, h_gus_vmem.at[sl], sem_h_gu_s.at[sl]).wait()

        def _start_h_dn(sl, eid):
            ws, ss = _h_dn_src(eid)
            pltpu.make_async_copy(ws, h_dn_vmem.at[sl], sem_h_dn_w.at[sl]).start()
            pltpu.make_async_copy(ss, h_dns_vmem.at[sl], sem_h_dn_s.at[sl]).start()

        def _wait_h_dn(sl, eid):
            ws, ss = _h_dn_src(eid)
            pltpu.make_async_copy(ws, h_dn_vmem.at[sl], sem_h_dn_w.at[sl]).wait()
            pltpu.make_async_copy(ss, h_dns_vmem.at[sl], sem_h_dn_s.at[sl]).wait()

        def _start_c_gu(sl, eid):
            ws, ss = _c_gu_src(eid)
            pltpu.make_async_copy(ws, c_gu_vmem.at[sl], sem_c_gu_w.at[sl]).start()
            pltpu.make_async_copy(ss, c_gus_vmem.at[sl], sem_c_gu_s.at[sl]).start()

        def _wait_c_gu(sl, eid):
            ws, ss = _c_gu_src(eid)
            pltpu.make_async_copy(ws, c_gu_vmem.at[sl], sem_c_gu_w.at[sl]).wait()
            pltpu.make_async_copy(ss, c_gus_vmem.at[sl], sem_c_gu_s.at[sl]).wait()

        def _start_c_dn(sl, eid):
            ws, ss = _c_dn_src(eid)
            pltpu.make_async_copy(ws, c_dn_vmem.at[sl], sem_c_dn_w.at[sl]).start()
            pltpu.make_async_copy(ss, c_dns_vmem.at[sl], sem_c_dn_s.at[sl]).start()

        def _wait_c_dn(sl, eid):
            ws, ss = _c_dn_src(eid)
            pltpu.make_async_copy(ws, c_dn_vmem.at[sl], sem_c_dn_w.at[sl]).wait()
            pltpu.make_async_copy(ss, c_dns_vmem.at[sl], sem_c_dn_s.at[sl]).wait()

        def _gather_subtile(base, rem_cnt, xr_i8_src, x_sc_smem, x_sc_row_vmem):
            tok_list = []
            rw_list = []
            xsc_list = []
            blk_mask = jnp.int32(0)
            n_act_tb = jnp.int32(0)
            for r in range(bm):
                in_c = jnp.int32(r) < rem_cnt
                r_idx = jnp.where(in_c, base + jnp.int32(r), jnp.int32(0))
                tok_raw = sorted_tok_s[r_idx]
                tok_valid = in_c & (tok_raw >= jnp.int32(0))
                tok_r = jnp.where(tok_valid, tok_raw, jnp.int32(-1))
                tok_safe = jnp.where(tok_valid, tok_raw, jnp.int32(0))
                rw_r = jnp.where(tok_valid, sorted_rw_s[r_idx], jnp.float32(0.0))

                tb_r = tok_safe >> jnp.int32(bt_shift)
                bit = jnp.where(tok_valid, jnp.int32(1) << tb_r, jnp.int32(0))
                is_new_tb = tok_valid & ((blk_mask & bit) == jnp.int32(0))
                dst_tb = jnp.where(is_new_tb, n_act_tb, jnp.int32(bm))
                act_tb_s[dst_tb] = tb_r
                n_act_tb = n_act_tb + jnp.where(is_new_tb, jnp.int32(1), jnp.int32(0))
                blk_mask = blk_mask | bit

                tok_list.append(tok_r)
                rw_list.append(rw_r)
                if not use_prologue_quant:
                    xsc_list.append(jnp.where(tok_valid, x_sc_smem[tok_safe], jnp.float32(0.0)))

            tok_vec_1d = jnp.stack(tok_list, axis=0)
            tok_col_2d = tok_vec_1d[:, None]
            tok_row_2d = jnp.broadcast_to(tok_vec_1d[None, :], (b_t, bm))
            if use_prologue_quant:
                lane_mask = tok_col_2d == jax.lax.broadcasted_iota(jnp.int32, (bm, 128), 1)
                row_xsc = jnp.sum(
                    jnp.where(lane_mask, x_sc_row_vmem[...], jnp.float32(0.0)), axis=1, keepdims=True
                )
            else:
                row_xsc = jnp.stack(xsc_list, axis=0)[:, None]
            row_rw = jnp.stack(rw_list, axis=0)[:, None]

            g_blk_0 = jnp.where(
                tok_col_2d == jax.lax.broadcasted_iota(jnp.int32, (bm, g_blk0), 1),
                jnp.int32(1),
                jnp.int32(0),
            ).astype(jnp.int8)
            if n_g_blks == 2:
                g_blk_1 = jnp.where(
                    tok_col_2d == (jnp.int32(128) + jax.lax.broadcasted_iota(jnp.int32, (bm, g_blk1), 1)),
                    jnp.int32(1),
                    jnp.int32(0),
                ).astype(jnp.int8)

            for xc in range(n_x_chunks):
                xc0 = xc * x_bn
                if n_g_blks == 1:
                    acc_x = jax.lax.dot(g_blk_0, xr_i8_src[:, pl.ds(xc0, x_bn)], preferred_element_type=jnp.int32)
                else:
                    acc_x = jax.lax.dot(
                        g_blk_0, xr_i8_src[pl.ds(0, 128), pl.ds(xc0, x_bn)], preferred_element_type=jnp.int32
                    ) + jax.lax.dot(
                        g_blk_1, xr_i8_src[pl.ds(128, g_blk1), pl.ds(xc0, x_bn)], preferred_element_type=jnp.int32
                    )
                sub_x_i8_vmem[:, pl.ds(xc0, x_bn)] = acc_x.astype(jnp.int8)
            return tok_row_2d, row_xsc, row_rw, n_act_tb

        def _scatter_y_hilo(tok_row_2d, n_act_tb):
            def _sc_body(act_i, _):
                tb = act_tb_s[act_i]
                t0 = tb << jnp.int32(bt_shift)
                s_bf16 = jnp.where(
                    (t0 + jax.lax.broadcasted_iota(jnp.int32, (b_t, bm), 0)) == tok_row_2d,
                    jnp.bfloat16(1.0),
                    jnp.bfloat16(0.0),
                )
                for sub in range(n_dn_sub_w4):
                    c0 = sub * dn_sub_w4
                    yh = y_hi_vmem[:, pl.ds(c0, dn_sub_w4)]
                    yl = y_lo_vmem[:, pl.ds(c0, dn_sub_w4)]
                    delta = jax.lax.dot(s_bf16, yh, preferred_element_type=jnp.float32) + jax.lax.dot(
                        s_bf16, yl, preferred_element_type=jnp.float32
                    )
                    acc_out_vmem[tb, :, pl.ds(c0, dn_sub_w4)] = (
                        acc_out_vmem[tb, :, pl.ds(c0, dn_sub_w4)] + delta
                    )
                return None

            jax.lax.fori_loop(jnp.int32(0), n_act_tb, _sc_body, None)

        @pl.when(has_any)
        def _run_active():
            # Queue first 3 hot (or 3 cold) expert DMAs BEFORE prologue quantization & output zeroing!
            @pl.when(my_hot > jnp.int32(0))
            def _kick_h():
                for p_i in range(n_w_slots):

                    @pl.when(jnp.int32(p_i) < my_hot)
                    def _kh(p_i=p_i):
                        eh = u_exp_s[jnp.int32(2 * p_i) + tc]
                        _start_h_gu(jnp.int32(p_i), eh)
                        _start_h_dn(jnp.int32(p_i), eh)

            @pl.when((my_hot == jnp.int32(0)) & (my_cold > jnp.int32(0)))
            def _kick_c():
                for p_i in range(n_w_slots):

                    @pl.when(jnp.int32(p_i) < my_cold)
                    def _kc(p_i=p_i):
                        ec = u_exp_s[n_hot_v + jnp.int32(2 * p_i) + tc] - jnp.int32(e_hot)
                        _start_c_gu(jnp.int32(p_i), ec)
                        _start_c_dn(jnp.int32(p_i), ec)

            if use_prologue_quant:
                _vmem_quantize_prologue_hot_cold(
                    xr_bf16_in,
                    h64_v,
                    xr_hot_i8_scr,
                    x_hot_sc_row_scr,
                    xr_cold_i8_scr,
                    x_cold_sc_row_scr,
                    n_cold_v,
                    bm=bm,
                    g_blk=g_pad,
                    k_dim=k_dim,
                    q_bn=q_bn,
                )

            def _zero_tb(tb, _):
                z_out = jnp.zeros((b_t, dn_sub_w4), dtype=jnp.float32)
                for sub in range(n_dn_sub_w4):
                    acc_out_vmem[tb, :, pl.ds(sub * dn_sub_w4, dn_sub_w4)] = z_out
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_t_blks), _zero_tb, None)

            xr_hot_use = xr_hot_i8_scr if use_prologue_quant else xr_hot_i8_in
            xr_cold_use = xr_cold_i8_scr if use_prologue_quant else xr_cold_i8_in

            # Phase A: Hot W4 experts (3-slot ring + early cold[0..2] prefetch)
            @pl.when(my_hot > jnp.int32(0))
            def _hot_phase():
                def _hot_step(st, sl):
                    u_idx = st * jnp.int32(2) + tc
                    eid = u_exp_s[u_idx]
                    e_start = u_start_s[u_idx]
                    e_cnt = u_cnt_s[u_idx]
                    n_sub = jnp.maximum((e_cnt + jnp.int32(bm - 1)) >> jnp.int32(bm_shift), jnp.int32(1))
                    has_next_w = (st + jnp.int32(n_w_slots)) < my_hot
                    next_u = jnp.minimum((st + jnp.int32(n_w_slots)) * jnp.int32(2) + tc, jnp.int32(max_uniq - 1))

                    _wait_h_gu(sl, eid)

                    def _sub_h(sub_idx, _):
                        row_off = sub_idx << jnp.int32(bm_shift)
                        is_last = sub_idx == (n_sub - jnp.int32(1))
                        tok_row_2d, row_xsc, row_rw, n_act_tb = _gather_subtile(
                            e_start + row_off, e_cnt - row_off, xr_hot_use, x_hot_sc_s, x_hot_sc_row_scr
                        )
                        acc_gu = _tp4_accum_gu_w4a8_colsplit_streamed(
                            sub_x_i8_vmem,
                            h_gu_vmem.at[sl],
                            h_gus_vmem.at[sl],
                            bm=bm,
                            k_dim=k_dim,
                            group_size=group_size_w4,
                            x_gu_slice=x_gu_slice_w4,
                            gu_col_chunks=gu_col_chunks,
                        )
                        hf = _tp4_situ_from_packed_gu(
                            acc_gu * row_xsc,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )

                        @pl.when(is_last & has_next_w)
                        def _ph_gu():
                            _start_h_gu(sl, u_exp_s[next_u])

                        # Overlap cold[0..2] prefetch during the last hot expert!
                        @pl.when(is_last & (st + jnp.int32(1) == my_hot) & (my_cold > jnp.int32(0)))
                        def _pc_early():
                            for p_i in range(n_w_slots):

                                @pl.when(jnp.int32(p_i) < my_cold)
                                def _pc_k(p_i=p_i):
                                    ec = u_exp_s[n_hot_v + jnp.int32(2 * p_i) + tc] - jnp.int32(e_hot)
                                    _start_c_gu(jnp.int32(p_i), ec)
                                    _start_c_dn(jnp.int32(p_i), ec)

                        hi8, hsc = _tp4_quantize_vmem_i8(hf)
                        srw = hsc * row_rw

                        @pl.when(sub_idx == jnp.int32(0))
                        def _wh_dn():
                            _wait_h_dn(sl, eid)

                        for sub in range(n_dn_sub_w4):
                            c0 = sub * dn_sub_w4
                            y_sub = (
                                _tp4_accum_dn_w4a8_chunk(
                                    hi8,
                                    h_dn_vmem.at[sl],
                                    h_dns_vmem.at[sl],
                                    bm=bm,
                                    col_start=c0,
                                    col_width=dn_sub_w4,
                                    n_groups_i=n_groups_i_w4,
                                    group_size=group_size_w4,
                                )
                                * srw
                            )
                            y_hi = y_sub.astype(jnp.bfloat16)
                            y_lo = (y_sub - y_hi.astype(jnp.float32)).astype(jnp.bfloat16)
                            y_hi_vmem[:, pl.ds(c0, dn_sub_w4)] = y_hi
                            y_lo_vmem[:, pl.ds(c0, dn_sub_w4)] = y_lo

                        @pl.when(is_last & has_next_w)
                        def _ph_dn():
                            _start_h_dn(sl, u_exp_s[next_u])

                        _scatter_y_hilo(tok_row_2d, n_act_tb)
                        return None

                    jax.lax.fori_loop(jnp.int32(0), n_sub, _sub_h, None)
                    return jnp.where(sl == jnp.int32(n_w_slots - 1), jnp.int32(0), sl + jnp.int32(1))

                jax.lax.fori_loop(jnp.int32(0), my_hot, _hot_step, jnp.int32(0))

            # Phase B: Cold Odd-INT4 W3 experts (3-slot ring + wide 1024/512 DN dots!)
            @pl.when(my_cold > jnp.int32(0))
            def _cold_phase():
                def _cold_step(st, sl):
                    u_idx = n_hot_v + st * jnp.int32(2) + tc
                    eid = u_exp_s[u_idx] - jnp.int32(e_hot)
                    e_start = u_start_s[u_idx]
                    e_cnt = u_cnt_s[u_idx]
                    n_sub = jnp.maximum((e_cnt + jnp.int32(bm - 1)) >> jnp.int32(bm_shift), jnp.int32(1))
                    has_next_w = (st + jnp.int32(n_w_slots)) < my_cold
                    next_u = jnp.minimum(
                        n_hot_v + (st + jnp.int32(n_w_slots)) * jnp.int32(2) + tc, jnp.int32(max_uniq - 1)
                    )

                    _wait_c_gu(sl, eid)

                    def _sub_c(sub_idx, _):
                        row_off = sub_idx << jnp.int32(bm_shift)
                        is_last = sub_idx == (n_sub - jnp.int32(1))
                        tok_row_2d, row_xsc, row_rw, n_act_tb = _gather_subtile(
                            e_start + row_off, e_cnt - row_off, xr_cold_use, x_cold_sc_s, x_cold_sc_row_scr
                        )
                        acc_gu = _tp4_accum_gu_odd4_colsplit_streamed(
                            sub_x_i8_vmem,
                            c_gu_vmem.at[sl],
                            c_gus_vmem.at[sl],
                            bm=bm,
                            k_dim=k_dim,
                            gu_col_chunks=gu_col_chunks,
                            is_x_reg=False,
                            cold_gu_group_size=cold_gu_group_size,
                        )
                        hf = _tp4_situ_from_packed_gu(
                            acc_gu * row_xsc,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )

                        @pl.when(is_last & has_next_w)
                        def _pc_gu():
                            _start_c_gu(sl, u_exp_s[next_u] - jnp.int32(e_hot))

                        hf_rot = _vmem_block_fwht_64_bf16(hf, h64_v, n_groups_i=n_groups_i_w3)
                        hi8, hsc = _tp4_quantize_vmem_i8(hf_rot)
                        srw = hsc * row_rw

                        @pl.when(sub_idx == jnp.int32(0))
                        def _wc_dn():
                            _wait_c_dn(sl, eid)

                        for b_start, n_b512 in dn_odd4_plan:
                            c0 = b_start * 512
                            cw = n_b512 * 512
                            y_sub = (
                                _tp4_accum_dn_odd4_chunks(
                                    hi8,
                                    c_dn_vmem.at[sl],
                                    c_dns_vmem.at[sl],
                                    bm=bm,
                                    block512_start=b_start,
                                    n_blocks512=n_b512,
                                    n_groups_i=n_groups_i_w3,
                                )
                                * srw
                            )
                            y_hi = y_sub.astype(jnp.bfloat16)
                            y_lo = (y_sub - y_hi.astype(jnp.float32)).astype(jnp.bfloat16)
                            y_hi_vmem[:, pl.ds(c0, cw)] = y_hi
                            y_lo_vmem[:, pl.ds(c0, cw)] = y_lo

                        @pl.when(is_last & has_next_w)
                        def _pc_dn():
                            _start_c_dn(sl, u_exp_s[next_u] - jnp.int32(e_hot))

                        _scatter_y_hilo(tok_row_2d, n_act_tb)
                        return None

                    jax.lax.fori_loop(jnp.int32(0), n_sub, _sub_c, None)
                    return jnp.where(sl == jnp.int32(n_w_slots - 1), jnp.int32(0), sl + jnp.int32(1))

                jax.lax.fori_loop(jnp.int32(0), my_cold, _cold_step, jnp.int32(0))

            def _flush_tb(tb, _):
                for sub in range(n_dn_sub_w4):
                    c0 = sub * dn_sub_w4
                    orf[0, tb, :, pl.ds(c0, dn_sub_w4)] = acc_out_vmem[tb, :, pl.ds(c0, dn_sub_w4)]
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_t_blks), _flush_tb, None)

        @pl.when(~has_any)
        def _run_empty():
            def _empty_tb(tb, _):
                z_out = jnp.zeros((b_t, dn_sub_w4), dtype=jnp.float32)
                for sub in range(n_dn_sub_w4):
                    orf[0, tb, :, pl.ds(sub * dn_sub_w4, dn_sub_w4)] = z_out
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_t_blks), _empty_tb, None)

    cparams_kw: dict[str, Any] = {
        "dimension_semantics": ("parallel",),
        "disable_bounds_checks": (not is_interp),
        "disable_semaphore_checks": (not is_interp),
    }
    if not is_interp:
        cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    common_ring_scratch = [
        pltpu.VMEM((n_w_slots, k_dim, two_i), jnp.int4),
        pltpu.VMEM((n_w_slots, h_gu_sc_rows, two_i), h_gu_sc.dtype),
        pltpu.VMEM((n_w_slots, i_loc, d_dim), jnp.int4),
        pltpu.VMEM((n_w_slots, h_dn_sc_rows, d_dim), h_dn_sc.dtype),
        pltpu.VMEM((n_w_slots, k_gu_u32_rows, two_i), jnp.uint32),
        pltpu.VMEM((n_w_slots, c_gu_sc_rows, two_i), c_gu_sc.dtype),
        pltpu.VMEM((n_w_slots, k_dn_u32_rows, d_dn_u32_cols), jnp.uint32),
        pltpu.VMEM((n_w_slots, c_dn_sc_rows, d_dim), c_dn_sc.dtype),
    ]
    common_tail_scratch = [
        pltpu.VMEM((bm, k_dim), jnp.int8),
        pltpu.VMEM((bm, d_dim), jnp.bfloat16),
        pltpu.VMEM((bm, d_dim), jnp.bfloat16),
        pltpu.VMEM((n_t_blks, b_t, d_dim), jnp.float32),
        pltpu.SMEM((bm + 1,), jnp.int32),
        pltpu.SemaphoreType.DMA((n_w_slots,)),
        pltpu.SemaphoreType.DMA((n_w_slots,)),
        pltpu.SemaphoreType.DMA((n_w_slots,)),
        pltpu.SemaphoreType.DMA((n_w_slots,)),
        pltpu.SemaphoreType.DMA((n_w_slots,)),
        pltpu.SemaphoreType.DMA((n_w_slots,)),
        pltpu.SemaphoreType.DMA((n_w_slots,)),
        pltpu.SemaphoreType.DMA((n_w_slots,)),
    ]

    if use_prologue_quant:
        def _kfn_pq(
            u_exp_s, u_start_s, u_cnt_s, sorted_tok_s, sorted_rw_s, meta_s,
            xr_bf16, h64_ref,
            h_gu_hbm, h_gus_hbm, h_dn_hbm, h_dns_hbm,
            c_gu_hbm, c_gus_hbm, c_dn_hbm, c_dns_hbm,
            orf,
            h_gu_vmem, h_gus_vmem, h_dn_vmem, h_dns_vmem,
            c_gu_vmem, c_gus_vmem, c_dn_vmem, c_dns_vmem,
            xr_hot_i8_scr, x_hot_sc_row_scr, xr_cold_i8_scr, x_cold_sc_row_scr,
            sub_x_i8_vmem, y_hi_vmem, y_lo_vmem, acc_out_vmem, act_tb_s,
            sem_h_gu_w, sem_h_gu_s, sem_h_dn_w, sem_h_dn_s,
            sem_c_gu_w, sem_c_gu_s, sem_c_dn_w, sem_c_dn_s,
        ):
            _run_dedup_body(
                u_exp_s, u_start_s, u_cnt_s, sorted_tok_s, sorted_rw_s, None, None, meta_s,
                xr_bf16, None, None, h64_ref,
                h_gu_hbm, h_gus_hbm, h_dn_hbm, h_dns_hbm,
                c_gu_hbm, c_gus_hbm, c_dn_hbm, c_dns_hbm,
                orf,
                h_gu_vmem, h_gus_vmem, h_dn_vmem, h_dns_vmem,
                c_gu_vmem, c_gus_vmem, c_dn_vmem, c_dns_vmem,
                xr_hot_i8_scr, x_hot_sc_row_scr, xr_cold_i8_scr, x_cold_sc_row_scr,
                sub_x_i8_vmem, y_hi_vmem, y_lo_vmem, acc_out_vmem, act_tb_s,
                sem_h_gu_w, sem_h_gu_s, sem_h_dn_w, sem_h_dn_s,
                sem_c_gu_w, sem_c_gu_s, sem_c_dn_w, sem_c_dn_s,
            )

        with _fused_interpret_mesh_ctx():
            y2_4d = pl.pallas_call(
                _kfn_pq,
                out_shape=jax.ShapeDtypeStruct((2, n_t_blks, b_t, d_dim), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=6,
                    grid=(2,),
                    in_specs=[
                        pl.BlockSpec((g_pad, k_dim), lambda tc, *_: (0, 0)),
                        pl.BlockSpec((64, 64), lambda tc, *_: (0, 0)),
                        hbm, hbm, hbm, hbm, hbm, hbm, hbm, hbm,
                    ],
                    out_specs=pl.BlockSpec((1, n_t_blks, b_t, d_dim), lambda tc, *_: (tc, 0, 0, 0)),
                    scratch_shapes=(
                        common_ring_scratch
                        + [
                            pltpu.VMEM((g_pad, k_dim), jnp.int8),
                            pltpu.VMEM((bm, 128), jnp.float32),
                            pltpu.VMEM((g_pad, k_dim), jnp.int8),
                            pltpu.VMEM((bm, 128), jnp.float32),
                        ]
                        + common_tail_scratch
                    ),
                ),
                compiler_params=pltpu.CompilerParams(**cparams_kw),
                cost_estimate=cost_est_dedup,
                interpret=is_interp,
                name="inkling2_v5p_mixed_w3w4_odd4_dedup_vmem_pq_tp4",
            )(
                u_exp, u_start, u_cnt, sorted_tok, sorted_rw, meta,
                x_bf_pad, h64_bf16,
                h_gu_i4, h_gu_sc, h_dn_i4, h_dn_sc,
                c_gu_u32, c_gu_sc, c_dn_u32, c_dn_sc,
            )
    else:
        def _kfn_xlaq(
            u_exp_s, u_start_s, u_cnt_s, sorted_tok_s, sorted_rw_s, x_hot_sc_s, x_cold_sc_s, meta_s,
            xr_hot_i8, xr_cold_i8, h64_ref,
            h_gu_hbm, h_gus_hbm, h_dn_hbm, h_dns_hbm,
            c_gu_hbm, c_gus_hbm, c_dn_hbm, c_dns_hbm,
            orf,
            h_gu_vmem, h_gus_vmem, h_dn_vmem, h_dns_vmem,
            c_gu_vmem, c_gus_vmem, c_dn_vmem, c_dns_vmem,
            sub_x_i8_vmem, y_hi_vmem, y_lo_vmem, acc_out_vmem, act_tb_s,
            sem_h_gu_w, sem_h_gu_s, sem_h_dn_w, sem_h_dn_s,
            sem_c_gu_w, sem_c_gu_s, sem_c_dn_w, sem_c_dn_s,
        ):
            _run_dedup_body(
                u_exp_s, u_start_s, u_cnt_s, sorted_tok_s, sorted_rw_s, x_hot_sc_s, x_cold_sc_s, meta_s,
                None, xr_hot_i8, xr_cold_i8, h64_ref,
                h_gu_hbm, h_gus_hbm, h_dn_hbm, h_dns_hbm,
                c_gu_hbm, c_gus_hbm, c_dn_hbm, c_dns_hbm,
                orf,
                h_gu_vmem, h_gus_vmem, h_dn_vmem, h_dns_vmem,
                c_gu_vmem, c_gus_vmem, c_dn_vmem, c_dns_vmem,
                None, None, None, None,
                sub_x_i8_vmem, y_hi_vmem, y_lo_vmem, acc_out_vmem, act_tb_s,
                sem_h_gu_w, sem_h_gu_s, sem_h_dn_w, sem_h_dn_s,
                sem_c_gu_w, sem_c_gu_s, sem_c_dn_w, sem_c_dn_s,
            )

        with _fused_interpret_mesh_ctx():
            y2_4d = pl.pallas_call(
                _kfn_xlaq,
                out_shape=jax.ShapeDtypeStruct((2, n_t_blks, b_t, d_dim), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=8,
                    grid=(2,),
                    in_specs=[
                        pl.BlockSpec((g_pad, k_dim), lambda tc, *_: (0, 0)),
                        pl.BlockSpec((g_pad, k_dim), lambda tc, *_: (0, 0)),
                        pl.BlockSpec((64, 64), lambda tc, *_: (0, 0)),
                        hbm, hbm, hbm, hbm, hbm, hbm, hbm, hbm,
                    ],
                    out_specs=pl.BlockSpec((1, n_t_blks, b_t, d_dim), lambda tc, *_: (tc, 0, 0, 0)),
                    scratch_shapes=common_ring_scratch + common_tail_scratch,
                ),
                compiler_params=pltpu.CompilerParams(**cparams_kw),
                cost_estimate=cost_est_dedup,
                interpret=is_interp,
                name="inkling2_v5p_mixed_w3w4_odd4_dedup_vmem_tp4",
            )(
                u_exp, u_start, u_cnt, sorted_tok, sorted_rw, x_hot_sc_pad, x_cold_sc_pad, meta,
                x_hot_i8_pad, x_cold_i8_pad, h64_bf16,
                h_gu_i4, h_gu_sc, h_dn_i4, h_dn_sc,
                c_gu_u32, c_gu_sc, c_dn_u32, c_dn_sc,
            )

    y2 = y2_4d.reshape(2, t_pad, d_dim)
    out_loc = (y2[0] + y2[1])[:n_tok].astype(jnp.bfloat16)
    if axis_name is not None:
        return jax.lax.psum(out_loc, axis_name=axis_name)
    return out_loc


# ---------------------------------------------------------------------------
# 5. Kernel 3: 3-Slot Double-Buffered Odd-INT4 Prefill (`T > 256`, `T=2048`!)
# ---------------------------------------------------------------------------
def w3a8_odd4_moe_tp4_prefill_pipelined_pallas(
    x_bf16: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    weights: W3A8TP4Odd4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    cold_gu_group_size: int | None = None,
    max_tiles: int | None = None,
    tile_rows: int = 32,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    n_w_slots: int = 3,
    interpret: bool = False,
) -> jax.Array:
    """Dual-TC 3-slot double-buffered Odd-INT4 prefill kernel matching `moe_w4a8.py`'s exact schedule.

    Fixes all 4 prefill defects:
      1. 3-to-4 Odd-INT4 decode (~30x fewer unpack ops) + 512/640 GU column split.
      2. 3-slot async weight DMA ring (`n_w_slots = 3`).
      3. Double-buffered `x_buf`/`xsc_buf`/`rw_buf` and `y_buf` tile I/O (zero sync tile waits!).
      4. Preserves `fast_pack_tp4_tiles_with_inv`'s spread invalid indices and masks in BF16 BEFORE
         FP32 accumulation (eliminating the 10,220-way row-0 HBM gather bank-conflict hotspot!).
    """
    is_4d = weights.w_gu_u32.ndim == 4
    w_gu_u32, w_gu_sc, w_dn_u32, w_dn_sc = weights
    e_cold = int(w_gu_u32.shape[1] if is_4d else w_gu_u32.shape[0])
    k_gu_u32_rows = int(w_gu_u32.shape[-2])
    two_i = int(w_gu_u32.shape[-1])
    k_dim = k_gu_u32_rows * 32 // 3
    k_dn_u32_rows = int(w_dn_u32.shape[-2])
    d_dn_u32_cols = int(w_dn_u32.shape[-1])
    i_loc = k_dn_u32_rows * 8
    d_dim = d_dn_u32_cols * 4 // 3
    gu_sc_rows = int(w_gu_sc.shape[-2])
    dn_sc_rows = int(w_dn_sc.shape[-2])
    n_groups_i = i_loc // W3_GROUP_SIZE
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    n_dn_blk512 = d_dim // 512
    gu_col_chunks = ((0, 512), (512, 640)) if two_i == 1152 else ((0, two_i),)

    n_tok = int(x_bf16.shape[0])
    k_top = int(topk_ids.shape[1])
    if n_tok * k_top > 0xFFFF:
        raise ValueError(
            f"w3a8_odd4_moe_tp4_prefill_pipelined_pallas requires n_tok * k_top <= 65535, "
            f"got {n_tok} * {k_top} = {n_tok * k_top}"
        )
    bm = int(tile_rows)
    if bm % 8 != 0:
        raise ValueError(f"Expected tile_rows % 8 == 0, got {bm}")

    worst_tiles = choose_w3_cold_max_tiles(n_tok, k_top, e_cold, tile_rows=bm)
    eff_max_tiles = max(worst_tiles, int(max_tiles)) if max_tiles is not None else worst_tiles

    # 1. Online Block-64 Hadamard rotation + INT8 quant + spread-index tile packing
    x_rot = block_fwht_64_last(x_bf16.astype(jnp.bfloat16), dtype=jnp.bfloat16)
    x_i8, x_sc = dynamic_quantize_activations_i8(x_rot)

    valid_cold = (
        (topk_ids >= jnp.int32(0))
        & (topk_ids < jnp.int32(e_cold))
        & (topk_weights.astype(jnp.float32) > jnp.float32(0.0))
    )
    cold_ids = jnp.where(valid_cold, topk_ids.astype(jnp.int32), jnp.int32(-1))
    cold_rw = jnp.where(valid_cold, topk_weights.astype(jnp.bfloat16), jnp.bfloat16(0.0))

    (
        tile_x_i8,
        tile_x_sc,
        tile_rw_f32,
        _tile_exp_ids,
        n_tiles_arr,
        u_eid,
        u_t0,
        u_cnt,
        n_runs_arr,
        tok_slot_idx,
        tok_slot_valid,
    ) = fast_pack_tp4_tiles_with_inv(
        x_i8,
        x_sc,
        cold_ids,
        cold_rw.astype(jnp.float32),
        n_experts=e_cold,
        max_tiles=eff_max_tiles,
        tile_rows=bm,
    )

    cap = int(u_eid.shape[0])
    ly_i32 = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32).reshape(())
    meta = jnp.concatenate([u_eid, u_t0, u_cnt, jnp.stack([n_runs_arr.astype(jnp.int32), ly_i32])])
    h64_bf16 = get_h64_sign_bf16()
    xsc_hbm = tile_x_sc.astype(jnp.float32)[:, :, None] + jnp.zeros((1, 1, 128), dtype=jnp.float32)
    rw_hbm = tile_rw_f32.astype(jnp.float32)[:, :, None] + jnp.zeros((1, 1, 128), dtype=jnp.float32)
    is_interp = bool(interpret) or _is_tpu_interpret_mode(False)

    def _kfn_prefill(
        meta_s,
        h64_ref,
        x_hbm,
        xsc_h,
        rw_h,
        wgu_h,
        wgusc_h,
        wdn_h,
        wdnsc_h,
        y_hbm,
        wgu_ring,
        wgusc_ring,
        wdn_ring,
        wdnsc_ring,
        x_buf,
        xsc_buf,
        rw_buf,
        y_buf,
        gu_w_sem,
        gu_s_sem,
        dn_w_sem,
        dn_s_sem,
        x_sem,
        xsc_sem,
        rw_sem,
        yt_sem,
    ):
        tc = pl.program_id(0)
        total_runs = meta_s[3 * cap]
        ly = meta_s[3 * cap + 1]
        my_steps = (total_runs + jnp.int32(1) - tc) >> jnp.int32(1)
        h64_v = h64_ref[...]

        def _eid_at(st):
            return meta_s[(st << jnp.int32(1)) + tc]

        def _t0_at(st):
            return meta_s[cap + (st << jnp.int32(1)) + tc]

        def _cnt_at(st):
            return meta_s[2 * cap + (st << jnp.int32(1)) + tc]

        def _start_gu(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(wgu_h.at[idx], wgu_ring.at[sl], gu_w_sem.at[sl]).start()
            pltpu.make_async_copy(wgusc_h.at[idx], wgusc_ring.at[sl], gu_s_sem.at[sl]).start()

        def _wait_gu(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(wgu_h.at[idx], wgu_ring.at[sl], gu_w_sem.at[sl]).wait()
            pltpu.make_async_copy(wgusc_h.at[idx], wgusc_ring.at[sl], gu_s_sem.at[sl]).wait()

        def _start_dn(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(wdn_h.at[idx], wdn_ring.at[sl], dn_w_sem.at[sl]).start()
            pltpu.make_async_copy(wdnsc_h.at[idx], wdnsc_ring.at[sl], dn_s_sem.at[sl]).start()

        def _wait_dn(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(wdn_h.at[idx], wdn_ring.at[sl], dn_w_sem.at[sl]).wait()
            pltpu.make_async_copy(wdnsc_h.at[idx], wdnsc_ring.at[sl], dn_s_sem.at[sl]).wait()

        def _start_xt(buf, ti):
            pltpu.make_async_copy(x_hbm.at[ti], x_buf.at[buf], x_sem.at[buf]).start()
            pltpu.make_async_copy(xsc_h.at[ti], xsc_buf.at[buf], xsc_sem.at[buf]).start()
            pltpu.make_async_copy(rw_h.at[ti], rw_buf.at[buf], rw_sem.at[buf]).start()

        def _wait_xt(buf, ti):
            pltpu.make_async_copy(x_hbm.at[ti], x_buf.at[buf], x_sem.at[buf]).wait()
            pltpu.make_async_copy(xsc_h.at[ti], xsc_buf.at[buf], xsc_sem.at[buf]).wait()
            pltpu.make_async_copy(rw_h.at[ti], rw_buf.at[buf], rw_sem.at[buf]).wait()

        def _start_yt(buf, ti):
            pltpu.make_async_copy(y_buf.at[buf], y_hbm.at[ti], yt_sem.at[buf]).start()

        def _wait_yt(buf, ti):
            pltpu.make_async_copy(y_buf.at[buf], y_hbm.at[ti], yt_sem.at[buf]).wait()

        @pl.when(my_steps > jnp.int32(0))
        def _run():
            for p_i in range(n_w_slots):

                @pl.when(jnp.int32(p_i) < my_steps)
                def _pref(p_i=p_i):
                    e0 = _eid_at(jnp.int32(p_i))
                    _start_gu(jnp.int32(p_i), e0)
                    _start_dn(jnp.int32(p_i), e0)

            def _step_body(st, carry):
                sl, y_prev_ti, y_prev_buf = carry
                eid = _eid_at(st)
                t0 = _t0_at(st)
                cnt = _cnt_at(st)

                _start_xt(jnp.int32(0), t0)
                _wait_gu(sl, eid)

                def _tile_body(ti_off, t_carry):
                    cur_xbuf, yp_ti, yp_buf, dn_waited = t_carry
                    ti = t0 + ti_off
                    nxt_xbuf = jnp.int32(1) - cur_xbuf

                    @pl.when(ti_off + jnp.int32(1) < cnt)
                    def _pref_nxt_x():
                        _start_xt(nxt_xbuf, ti + jnp.int32(1))

                    _wait_xt(cur_xbuf, ti)
                    acc_gu = _tp4_accum_gu_odd4_colsplit_streamed(
                        x_buf.at[cur_xbuf],
                        wgu_ring.at[sl],
                        wgusc_ring.at[sl],
                        bm=bm,
                        k_dim=k_dim,
                        gu_col_chunks=gu_col_chunks,
                        is_x_reg=False,
                        cold_gu_group_size=cold_gu_group_size,
                    )
                    row_xsc = xsc_buf.at[cur_xbuf][:, 0:1]
                    row_rw = rw_buf.at[cur_xbuf][:, 0:1]
                    hf = _tp4_situ_from_packed_gu(
                        acc_gu * row_xsc,
                        bm=bm,
                        main_cols=main_cols,
                        tail_cols=tail_cols,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                    )
                    hf_rot = _vmem_block_fwht_64_bf16(hf, h64_v, n_groups_i=n_groups_i)
                    hi8, hsc = _tp4_quantize_vmem_i8(hf_rot)
                    srw = hsc * row_rw

                    @pl.when(dn_waited == jnp.int32(0))
                    def _wdn():
                        _wait_dn(sl, eid)

                    cur_ybuf = jnp.int32(1) - yp_buf
                    for b512 in range(n_dn_blk512):
                        c0 = b512 * 512
                        dc = _tp4_accum_dn_odd4_chunk512(
                            hi8,
                            wdn_ring.at[sl],
                            wdnsc_ring.at[sl],
                            bm=bm,
                            block512_start=b512,
                            n_groups_i=n_groups_i,
                        )
                        y_buf.at[cur_ybuf][:, pl.ds(c0, 512)] = (dc * srw).astype(jnp.bfloat16)

                    @pl.when(yp_ti >= jnp.int32(0))
                    def _wyp():
                        _wait_yt(yp_buf, yp_ti)

                    _start_yt(cur_ybuf, ti)
                    return (nxt_xbuf, ti, cur_ybuf, jnp.int32(1))

                _, y_prev_ti, y_prev_buf, _ = jax.lax.fori_loop(
                    jnp.int32(0), cnt, _tile_body, (jnp.int32(0), y_prev_ti, y_prev_buf, jnp.int32(0))
                )

                @pl.when(st + jnp.int32(n_w_slots) < my_steps)
                def _pref_w():
                    e_nxt = _eid_at(st + jnp.int32(n_w_slots))
                    _start_gu(sl, e_nxt)
                    _start_dn(sl, e_nxt)

                next_sl = jnp.where(sl == jnp.int32(n_w_slots - 1), jnp.int32(0), sl + jnp.int32(1))
                return (next_sl, y_prev_ti, y_prev_buf)

            _, last_ti, last_buf = jax.lax.fori_loop(
                jnp.int32(0), my_steps, _step_body, (jnp.int32(0), jnp.int32(-1), jnp.int32(0))
            )

            @pl.when(last_ti >= jnp.int32(0))
            def _wlast():
                _wait_yt(last_buf, last_ti)

    cparams_kw: dict[str, Any] = {
        "dimension_semantics": ("parallel",),
        "disable_bounds_checks": (not is_interp),
        "disable_semaphore_checks": (not is_interp),
    }
    if not is_interp:
        cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    with _fused_interpret_mesh_ctx():
        tile_out = pl.pallas_call(
            _kfn_prefill,
            out_shape=jax.ShapeDtypeStruct((eff_max_tiles, bm, d_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(2,),
                in_specs=[
                    pl.BlockSpec((64, 64), lambda tc, *_: (0, 0)),
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                ],
                out_specs=hbm,
                scratch_shapes=[
                    pltpu.VMEM((n_w_slots, k_gu_u32_rows, two_i), jnp.uint32),
                    pltpu.VMEM((n_w_slots, gu_sc_rows, two_i), w_gu_sc.dtype),
                    pltpu.VMEM((n_w_slots, k_dn_u32_rows, d_dn_u32_cols), jnp.uint32),
                    pltpu.VMEM((n_w_slots, dn_sc_rows, d_dim), w_dn_sc.dtype),
                    pltpu.VMEM((2, bm, k_dim), jnp.int8),
                    pltpu.VMEM((2, bm, 128), jnp.float32),
                    pltpu.VMEM((2, bm, 128), jnp.float32),
                    pltpu.VMEM((2, bm, d_dim), jnp.bfloat16),
                    pltpu.SemaphoreType.DMA((n_w_slots,)),
                    pltpu.SemaphoreType.DMA((n_w_slots,)),
                    pltpu.SemaphoreType.DMA((n_w_slots,)),
                    pltpu.SemaphoreType.DMA((n_w_slots,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(**cparams_kw),
            interpret=is_interp,
            name="inkling2_v5p_w3a8_odd4_prefill_pipelined_tp4",
        )(
            meta,
            h64_bf16,
            tile_x_i8,
            xsc_hbm,
            rw_hbm,
            w_gu_u32,
            w_gu_sc,
            w_dn_u32,
            w_dn_sc,
        )

    # Preserve spread invalid indices within initialized active tile storage and mask in BF16 BEFORE FP32 sum!
    flat_out = tile_out.reshape(eff_max_tiles * bm, d_dim)
    active_slots = jnp.maximum(n_tiles_arr * jnp.int32(bm), jnp.int32(1))
    spread_idx = jnp.where(
        tok_slot_valid,
        tok_slot_idx,
        jnp.arange(n_tok * k_top, dtype=jnp.int32).reshape(n_tok, k_top) % active_slots,
    )
    gathered_bf16 = jnp.where(tok_slot_valid[:, :, None], flat_out[spread_idx], jnp.bfloat16(0.0))
    out_loc = jnp.sum(gathered_bf16.astype(jnp.float32), axis=1).astype(jnp.bfloat16)
    if axis_name is not None:
        return jax.lax.psum(out_loc, axis_name=axis_name)
    return out_loc


# ---------------------------------------------------------------------------
# 5b. Kernel 3b: Single Fused Hot-W4 + Cold-Odd4 Prefill (`T > 256`, `T=2048`!)
# ---------------------------------------------------------------------------
def _fast_pack_mixed_tp4_tiles_with_inv(
    x_hot_i8: jax.Array,      # (n_tok, K) int8
    x_hot_sc: jax.Array,      # (n_tok,) f32
    x_cold_i8: jax.Array,     # (n_tok, K) int8
    x_cold_sc: jax.Array,     # (n_tok,) f32
    topk_ids: jax.Array,      # (n_tok, K_top) int32 in [0..e_hot+e_cold-1] or -1
    topk_weights: jax.Array,  # (n_tok, K_top) f32
    *,
    e_hot: int,
    e_cold: int,
    max_tiles: int,
    tile_rows: int,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Single radix sort + single HBM gather packing BOTH Hot-W4 (`x_hot`) & Cold-W3 (`x_cold`) tiles."""
    n_tok, k_dim = int(x_hot_i8.shape[0]), int(x_hot_i8.shape[1])
    k_top = int(topk_ids.shape[1])
    n_assign = n_tok * k_top
    e_tot = e_hot + e_cold
    if n_assign > 0xFFFFF or e_tot > 0x3FF:
        raise ValueError(
            f"_fast_pack_mixed_tp4_tiles_with_inv packing limit exceeded: "
            f"n_assign={n_assign} (max 1048575), e_tot={e_tot} (max 1023)"
        )

    raw_exp = topk_ids.astype(jnp.int32).reshape(-1)
    raw_rw = topk_weights.astype(jnp.float32).reshape(-1)
    valid = (raw_rw > 0.0) & (raw_exp >= 0) & (raw_exp < e_tot)
    eff_exp = jnp.where(valid, raw_exp, jnp.int32(e_tot))
    route_idx = jnp.arange(n_assign, dtype=jnp.int32)
    sort_key = (eff_exp << jnp.int32(20)) | route_idx
    sorted_key, sorted_rw = jax.lax.sort(
        [sort_key, jnp.where(valid, raw_rw, jnp.float32(0.0))],
        dimension=0,
        is_stable=False,
        num_keys=1,
    )
    sorted_exp = sorted_key >> jnp.int32(20)
    order = sorted_key & jnp.int32(0xFFFFF)
    sorted_tok = order // jnp.int32(k_top)
    sorted_valid = sorted_exp < jnp.int32(e_tot)

    exp_counts = (
        jnp.zeros((e_tot,), dtype=jnp.int32)
        .at[jnp.where(sorted_valid, sorted_exp, jnp.int32(e_tot))]
        .add(jnp.int32(1), mode="drop")
    )
    exp_tiles = (exp_counts + tile_rows - 1) // tile_rows
    exp_tile_start = jnp.cumsum(exp_tiles) - exp_tiles
    exp_assign_start = jnp.cumsum(exp_counts) - exp_counts
    n_tiles_tot = jnp.sum(exp_tiles, dtype=jnp.int32)

    safe_exp = jnp.minimum(sorted_exp, e_tot - 1)
    rank_in_exp = route_idx - exp_assign_start[safe_exp]
    tile_idx = exp_tile_start[safe_exp] + (rank_in_exp // tile_rows)
    row_in_tile = rank_in_exp % tile_rows

    keep = sorted_valid & (tile_idx < max_tiles)
    total_slots = max_tiles * tile_rows
    flat_dst = jnp.where(keep, tile_idx * tile_rows + row_in_tile, jnp.int32(total_slots))

    # Spread unused slots across distinct rows `0..2*n_tok-1` (eliminating single-sink HBM
    # bank conflict) and zero `dst_xsc` / `dst_rw` on unused rows so padded rows contribute exact 0.
    sorted_tok_both = sorted_tok + jnp.where(sorted_exp >= jnp.int32(e_hot), jnp.int32(n_tok), jnp.int32(0))
    spread_src = jnp.arange(total_slots, dtype=jnp.int32) % jnp.int32(max(1, 2 * n_tok))
    dst_tok = spread_src.at[flat_dst].set(sorted_tok_both, mode="drop")
    dst_rw = (
        jnp.zeros((total_slots,), dtype=jnp.float32)
        .at[flat_dst]
        .set(sorted_rw, mode="drop")
    )

    active_e_mask = exp_counts > 0
    n_hot_runs = jnp.sum((exp_counts[:e_hot] > 0).astype(jnp.int32))
    n_runs = jnp.sum(active_e_mask.astype(jnp.int32))
    run_pos = jnp.cumsum(active_e_mask.astype(jnp.int32)) - 1
    dst_run = jnp.where(active_e_mask, run_pos, jnp.int32(e_tot))
    e_arange = jnp.arange(e_tot, dtype=jnp.int32)
    u_eid = jnp.zeros((e_tot,), dtype=jnp.int32).at[dst_run].set(e_arange, mode="drop")
    u_t0 = jnp.zeros((e_tot,), dtype=jnp.int32).at[dst_run].set(exp_tile_start, mode="drop")
    u_cnt = jnp.zeros((e_tot,), dtype=jnp.int32).at[dst_run].set(exp_tiles, mode="drop")

    x_both_i8 = jnp.concatenate([x_hot_i8, x_cold_i8], axis=0)
    x_both_sc = jnp.concatenate([x_hot_sc, x_cold_sc], axis=0)
    dst_xsc = (
        jnp.zeros((total_slots,), dtype=jnp.float32)
        .at[flat_dst]
        .set(x_both_sc[sorted_tok_both], mode="drop")
    )
    if k_dim % 4 == 0 and n_tok > 0:
        x_both_u32 = jax.lax.bitcast_convert_type(
            x_both_i8.reshape(2 * n_tok, k_dim // 4, 4), jnp.uint32
        )
        tile_x_i8 = jax.lax.bitcast_convert_type(
            x_both_u32[dst_tok], jnp.int8
        ).reshape(max_tiles, tile_rows, k_dim)
    else:
        tile_x_i8 = x_both_i8[dst_tok].reshape(max_tiles, tile_rows, k_dim)
    tile_x_sc = dst_xsc.reshape(max_tiles, tile_rows)
    tile_rw = dst_rw.reshape(max_tiles, tile_rows)

    inv_raw = (
        jnp.full((n_assign,), -1, dtype=jnp.int32)
        .at[order]
        .set(jnp.where(keep, flat_dst, jnp.int32(-1)))
        .reshape(n_tok, k_top)
    )
    tok_slot_valid = inv_raw >= 0
    active_slots = jnp.maximum(n_tiles_tot * jnp.int32(tile_rows), jnp.int32(1))
    spread_idx = (jnp.arange(n_assign, dtype=jnp.int32).reshape(n_tok, k_top)) % active_slots
    tok_slot_idx = jnp.where(tok_slot_valid, inv_raw, spread_idx)

    return (
        tile_x_i8,
        tile_x_sc,
        tile_rw,
        n_tiles_tot,
        u_eid,
        u_t0,
        u_cnt,
        n_hot_runs,
        n_runs,
        tok_slot_idx,
        tok_slot_valid,
    )


def mixed_w3w4_odd4_moe_tp4_prefill_pallas(
    x_bf16: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    w4_hot: W4A8TP4ExpertWeights,
    w3_cold: W3A8TP4Odd4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    group_size_w4: int = W4A8_DEFAULT_GROUP_SIZE,
    cold_gu_group_size: int | None = None,
    max_tiles: int | None = None,
    tile_rows: int = 32,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    x_padded8: jax.Array | None = None,
    return_padded8: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """Single Dual-TC fused Hot-W4 + Cold-Odd4 prefill kernel (`T > 256`, `T=2048`!).

    Eliminates the entire duplicate prefill MoE pipeline:
      - ONE radix sort over all `e_hot + e_cold` experts.
      - ONE HBM tile gather (`[x_hot_i8, x_cold_i8]` concatenated) and ONE HBM gather-reduce.
      - ONE Dual-TC Pallas launch with 2-slot Hot W4 ring + 3-slot Cold Odd-INT4 ring,
        overlapping `cold[0..2]` prefetch under the last hot expert!
    """
    if return_padded8:
        raise ValueError(
            "return_padded8 is only supported by mixed_w3w4_moe_tp4_small_dedup_pallas (n_tok <= 8)"
        )
    _ = x_padded8
    is_4d = w4_hot.w_gu_i4.ndim == 4
    h_gu_i4, h_gu_sc, h_dn_i4, h_dn_sc = w4_hot
    c_gu_u32, c_gu_sc, c_dn_u32, c_dn_sc = w3_cold

    e_hot = int(h_gu_i4.shape[1] if is_4d else h_gu_i4.shape[0])
    e_cold = int(c_gu_u32.shape[1] if is_4d else c_gu_u32.shape[0])
    e_tot = e_hot + e_cold
    k_dim = int(h_gu_i4.shape[-2])
    two_i = int(h_gu_i4.shape[-1])
    i_loc = int(h_dn_i4.shape[-2])
    d_dim = int(h_dn_i4.shape[-1])
    h_gu_sc_rows = int(h_gu_sc.shape[-2])
    h_dn_sc_rows = int(h_dn_sc.shape[-2])
    c_gu_sc_rows = int(c_gu_sc.shape[-2])
    c_dn_sc_rows = int(c_dn_sc.shape[-2])
    k_gu_u32_rows = int(c_gu_u32.shape[-2])
    k_dn_u32_rows = int(c_dn_u32.shape[-2])
    d_dn_u32_cols = int(c_dn_u32.shape[-1])

    n_groups_i_w4 = i_loc // group_size_w4
    n_groups_i_w3 = i_loc // W3_GROUP_SIZE
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    n_tok = int(x_bf16.shape[0])
    k_top = int(topk_ids.shape[1])
    bm = int(tile_rows)
    n_dn_blk512 = d_dim // 512
    dn_sub_w4 = (
        384
        if (bm >= 64 and d_dim % 384 == 0)
        else (768 if (d_dim % 768 == 0) else (512 if (d_dim % 512 == 0) else d_dim))
    )
    n_dn_sub_w4 = d_dim // dn_sub_w4
    gu_col_chunks = (
        ((0, 384), (384, 384), (768, 384))
        if (bm >= 32 and two_i == 1152)
        else (((0, 512), (512, 640)) if two_i == 1152 else ((0, two_i),))
    )
    x_gu_slice_w4 = 384 if (k_dim % 384 == 0 and 384 % group_size_w4 == 0) else (256 if k_dim % 256 == 0 else k_dim)

    worst_tiles = choose_w3_cold_max_tiles(n_tok, k_top, e_tot, tile_rows=bm)
    eff_max_tiles = max(worst_tiles, int(max_tiles)) if max_tiles is not None else worst_tiles

    x_bf = x_bf16.astype(jnp.bfloat16)
    x_hot_i8, x_hot_sc = dynamic_quantize_activations_i8(x_bf)
    x_rot = block_fwht_64_last(x_bf, dtype=jnp.bfloat16)
    x_cold_i8, x_cold_sc = dynamic_quantize_activations_i8(x_rot)

    is_interp = bool(interpret) or _is_tpu_interpret_mode(False)
    # Zero-`tile_x_i8` In-VMEM-Gather path (`0 B` extra HBM across 44 unrolled layers, keeping
    # essential `(1, 4096)` program scratch `< 1.0 GiB` within the `6.13 GiB` HBM budget!) upgraded
    # with 3-slot weight prefetch rings, 1536-col 3-strip VMEM gather, and 2-tile paired `M=64` MXU.
    use_vmem_gather = (
        (not is_interp)
        and (jax.default_backend() == "tpu" or _has_abstract_tpu_mesh())
        and (bm == 32)
        and (n_tok % 8 == 0)
        and (8 <= n_tok <= 4096)
        and (k_dim % 512 == 0)
        and (two_i == 1152)
        and (d_dim % 512 == 0)
        and (k_dim % 256 == 0)
        and (k_dim % x_gu_slice_w4 == 0)
        and (n_tok * k_top <= 0xFFFFF)
        and (e_tot <= 0x3FF)
    )
    if use_vmem_gather:
        n_assign = n_tok * k_top
        raw_exp = topk_ids.astype(jnp.int32).reshape(-1)
        raw_rw = topk_weights.astype(jnp.float32).reshape(-1)
        valid = (raw_rw > 0.0) & (raw_exp >= 0) & (raw_exp < e_tot)
        eff_exp = jnp.where(valid, raw_exp, jnp.int32(e_tot))
        route_idx = jnp.arange(n_assign, dtype=jnp.int32)
        sort_key = (eff_exp << jnp.int32(20)) | route_idx
        sorted_key, sorted_rw = jax.lax.sort(
            [sort_key, jnp.where(valid, raw_rw, jnp.float32(0.0))],
            dimension=0,
            is_stable=False,
            num_keys=1,
        )
        sorted_exp = sorted_key >> jnp.int32(20)
        order = sorted_key & jnp.int32(0xFFFFF)
        sorted_tok = order // jnp.int32(k_top)
        sorted_valid = sorted_exp < jnp.int32(e_tot)
        exp_counts = jnp.bincount(
            jnp.where(sorted_valid, sorted_exp, jnp.int32(e_tot)), length=e_tot
        )
        exp_tiles = (exp_counts + bm - 1) // bm
        exp_tile_start = jnp.cumsum(exp_tiles) - exp_tiles
        exp_assign_start = jnp.cumsum(exp_counts) - exp_counts
        n_tiles_tot = jnp.sum(exp_tiles, dtype=jnp.int32)

        safe_exp = jnp.minimum(sorted_exp, e_tot - 1)
        rank_in_exp = route_idx - exp_assign_start[safe_exp]
        tile_idx = exp_tile_start[safe_exp] + (rank_in_exp // bm)
        row_in_tile = rank_in_exp % bm
        keep = sorted_valid & (tile_idx < eff_max_tiles)
        total_slots = eff_max_tiles * bm
        flat_dst = jnp.where(keep, tile_idx * bm + row_in_tile, jnp.int32(total_slots))

        active_e_mask = exp_counts > 0
        n_hot_runs = jnp.sum((exp_counts[:e_hot] > 0).astype(jnp.int32))
        n_runs = jnp.sum(active_e_mask.astype(jnp.int32))
        run_pos = jnp.cumsum(active_e_mask.astype(jnp.int32)) - 1
        dst_run = jnp.where(active_e_mask, run_pos, jnp.int32(e_tot))
        e_arange = jnp.arange(e_tot, dtype=jnp.int32)
        u_eid = jnp.zeros((e_tot,), dtype=jnp.int32).at[dst_run].set(e_arange, mode="drop")
        u_t0 = jnp.zeros((e_tot,), dtype=jnp.int32).at[dst_run].set(exp_tile_start, mode="drop")
        u_tcnt = jnp.zeros((e_tot,), dtype=jnp.int32).at[dst_run].set(exp_tiles, mode="drop")
        u_r0 = jnp.zeros((e_tot,), dtype=jnp.int32).at[dst_run].set(exp_assign_start, mode="drop")
        u_rcnt = jnp.zeros((e_tot,), dtype=jnp.int32).at[dst_run].set(exp_counts, mode="drop")

        inv_raw = (
            jnp.full((n_assign,), -1, dtype=jnp.int32)
            .at[order]
            .set(jnp.where(keep, flat_dst, jnp.int32(-1)))
            .reshape(n_tok, k_top)
        )
        tok_slot_valid = inv_raw >= 0
        active_slots = jnp.maximum(n_tiles_tot * jnp.int32(bm), jnp.int32(1))
        spread_idx = (jnp.arange(n_assign, dtype=jnp.int32).reshape(n_tok, k_top)) % active_slots
        tok_slot_idx = jnp.where(tok_slot_valid, inv_raw, spread_idx)

        cap = e_tot
        ly_i32 = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32).reshape(())
        meta_vg = jnp.concatenate(
            [
                u_eid,
                u_t0,
                u_tcnt,
                u_r0,
                u_rcnt,
                jnp.stack([n_hot_runs.astype(jnp.int32), n_runs.astype(jnp.int32), ly_i32]),
            ]
        )
        h64_bf16 = get_h64_sign_bf16()
        x_hot_3d = x_hot_i8.reshape(n_tok // 8, 8, k_dim)
        x_cold_3d = x_cold_i8.reshape(n_tok // 8, 8, k_dim)
        # Keep VMEM comfortably under 48 MiB at T=4096 so XLA's 16 MiB gather_offload_async_start fits in 64 - 48 = 16 MiB!
        n_h_slots_vg = 2 if n_tok > 2048 else 3
        n_c_slots_vg = 2 if n_tok > 2048 else 3
        c_strip_vg = 1536 if (k_dim % 1536 == 0) else 512
        n_k_strips = k_dim // c_strip_vg
        gu_col_chunks_vg_pair = ((0, 256), (256, 256), (512, 256), (768, 256), (1024, 128))
        dn_vg_pair_w4 = 256
        n_dn_vg_pair_w4 = d_dim // dn_vg_pair_w4

        def _kfn_fused_prefill_vg(
            meta_s,
            sorted_tok_s,
            sorted_rw_s,
            x_hot_sc_s,
            x_cold_sc_s,
            h64_ref,
            x_hot_hbm,
            x_cold_hbm,
            h_gu_h,
            h_gus_h,
            h_dn_h,
            h_dns_h,
            c_gu_h,
            c_gus_h,
            c_dn_h,
            c_dns_h,
            y_hbm,
            h_gu_ring,
            h_gus_ring,
            h_dn_ring,
            h_dns_ring,
            c_gu_ring,
            c_gus_ring,
            c_dn_ring,
            c_dns_ring,
            x_shared_vmem,
            x_pair_vmem,
            y_pair_buf,
            y_rem_buf,
            acc_gu_pair_vmem,
            y_state_s,
            h_gu_w_sem,
            h_gu_s_sem,
            h_dn_w_sem,
            h_dn_s_sem,
            c_gu_w_sem,
            c_gu_s_sem,
            c_dn_w_sem,
            c_dn_s_sem,
            x_sh_sem,
            yt2_sem,
            yt1_sem,
        ):
            tc = pl.program_id(0)
            n_hot_v = meta_s[5 * cap]
            n_tot_v = meta_s[5 * cap + 1]
            ly = meta_s[5 * cap + 2]
            n_cold_v = n_tot_v - n_hot_v
            my_hot = (n_hot_v + jnp.int32(1) - tc) >> jnp.int32(1)
            my_cold = (n_cold_v + jnp.int32(1) - tc) >> jnp.int32(1)
            h64_v = h64_ref[...]

            def _h_eid(st):
                return meta_s[(st << jnp.int32(1)) + tc]

            def _h_t0(st):
                return meta_s[cap + (st << jnp.int32(1)) + tc]

            def _h_tcnt(st):
                return meta_s[2 * cap + (st << jnp.int32(1)) + tc]

            def _h_r0(st):
                return meta_s[3 * cap + (st << jnp.int32(1)) + tc]

            def _h_rcnt(st):
                return meta_s[4 * cap + (st << jnp.int32(1)) + tc]

            def _c_eid(st):
                return meta_s[n_hot_v + (st << jnp.int32(1)) + tc] - jnp.int32(e_hot)

            def _c_t0(st):
                return meta_s[cap + n_hot_v + (st << jnp.int32(1)) + tc]

            def _c_tcnt(st):
                return meta_s[2 * cap + n_hot_v + (st << jnp.int32(1)) + tc]

            def _c_r0(st):
                return meta_s[3 * cap + n_hot_v + (st << jnp.int32(1)) + tc]

            def _c_rcnt(st):
                return meta_s[4 * cap + n_hot_v + (st << jnp.int32(1)) + tc]

            def _start_h_gu(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(h_gu_h.at[idx], h_gu_ring.at[sl], h_gu_w_sem.at[sl]).start()
                pltpu.make_async_copy(h_gus_h.at[idx], h_gus_ring.at[sl], h_gu_s_sem.at[sl]).start()

            def _wait_h_gu(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(h_gu_h.at[idx], h_gu_ring.at[sl], h_gu_w_sem.at[sl]).wait()
                pltpu.make_async_copy(h_gus_h.at[idx], h_gus_ring.at[sl], h_gu_s_sem.at[sl]).wait()

            def _start_h_dn(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(h_dn_h.at[idx], h_dn_ring.at[sl], h_dn_w_sem.at[sl]).start()
                pltpu.make_async_copy(h_dns_h.at[idx], h_dns_ring.at[sl], h_dn_s_sem.at[sl]).start()

            def _wait_h_dn(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(h_dn_h.at[idx], h_dn_ring.at[sl], h_dn_w_sem.at[sl]).wait()
                pltpu.make_async_copy(h_dns_h.at[idx], h_dns_ring.at[sl], h_dn_s_sem.at[sl]).wait()

            def _start_c_gu(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(c_gu_h.at[idx], c_gu_ring.at[sl], c_gu_w_sem.at[sl]).start()
                pltpu.make_async_copy(c_gus_h.at[idx], c_gus_ring.at[sl], c_gu_s_sem.at[sl]).start()

            def _wait_c_gu(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(c_gu_h.at[idx], c_gu_ring.at[sl], c_gu_w_sem.at[sl]).wait()
                pltpu.make_async_copy(c_gus_h.at[idx], c_gus_ring.at[sl], c_gu_s_sem.at[sl]).wait()

            def _start_c_dn(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(c_dn_h.at[idx], c_dn_ring.at[sl], c_dn_w_sem.at[sl]).start()
                pltpu.make_async_copy(c_dns_h.at[idx], c_dns_ring.at[sl], c_dn_s_sem.at[sl]).start()

            def _wait_c_dn(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(c_dn_h.at[idx], c_dn_ring.at[sl], c_dn_w_sem.at[sl]).wait()
                pltpu.make_async_copy(c_dns_h.at[idx], c_dns_ring.at[sl], c_dn_s_sem.at[sl]).wait()

            def _start_yt2(buf, ti):
                pltpu.make_async_copy(y_pair_buf.at[buf], y_hbm.at[pl.ds(ti, 2)], yt2_sem.at[buf]).start()

            def _wait_yt2(buf, ti):
                pltpu.make_async_copy(y_pair_buf.at[buf], y_hbm.at[pl.ds(ti, 2)], yt2_sem.at[buf]).wait()

            def _start_yt1(buf, ti):
                pltpu.make_async_copy(y_rem_buf.at[buf], y_hbm.at[ti], yt1_sem.at[buf]).start()

            def _wait_yt1(buf, ti):
                pltpu.make_async_copy(y_rem_buf.at[buf], y_hbm.at[ti], yt1_sem.at[buf]).wait()

            sub_iota_i8 = jax.lax.broadcasted_iota(jnp.int32, (8, c_strip_vg), 0)
            sub_masks_i8 = [sub_iota_i8 == jnp.int32(r) for r in range(8)]

            def _gather_vmem_tile(r_base, rem_cnt, x_sc_s, dst_x_vmem):
                xsc_list = []
                rw_list = []
                for rb in range(4):
                    blks = []
                    shifts = []
                    for r in range(8):
                        rr = rb * 8 + r
                        in_c = jnp.int32(rr) < rem_cnt
                        r_idx = jnp.where(in_c, r_base + jnp.int32(rr), jnp.int32(0))
                        tok = jnp.where(in_c, sorted_tok_s[r_idx], jnp.int32(0))
                        blks.append(tok >> jnp.int32(3))
                        lane_r = tok & jnp.int32(7)
                        shifts.append((jnp.int32(r) - lane_r) & jnp.int32(7))
                        xsc_list.append(jnp.where(in_c, x_sc_s[tok], jnp.float32(0.0)))
                        rw_list.append(jnp.where(in_c, sorted_rw_s[r_idx], jnp.float32(0.0)))
                    for c_i in range(n_k_strips):
                        c0 = c_i * c_strip_vg
                        acc = pltpu.roll(
                            x_shared_vmem[blks[0], :, pl.ds(c0, c_strip_vg)], shifts[0], axis=0
                        )
                        for r in range(1, 8):
                            v8 = x_shared_vmem[blks[r], :, pl.ds(c0, c_strip_vg)]
                            v_rot = pltpu.roll(v8, shifts[r], axis=0)
                            acc = jnp.where(sub_masks_i8[r], v_rot, acc)
                        dst_x_vmem[pl.ds(rb * 8, 8), pl.ds(c0, c_strip_vg)] = acc
                return jnp.stack(xsc_list, axis=0)[:, None], jnp.stack(rw_list, axis=0)[:, None]

            @pl.when(my_hot > jnp.int32(0))
            def _pref_h_init_vg():
                pltpu.make_async_copy(x_hot_hbm, x_shared_vmem, x_sh_sem).start()
                for p_i in range(n_h_slots_vg):

                    @pl.when(jnp.int32(p_i) < my_hot)
                    def _ph(p_i=p_i):
                        e0 = _h_eid(jnp.int32(p_i))
                        _start_h_gu(jnp.int32(p_i), e0)
                        _start_h_dn(jnp.int32(p_i), e0)

                pltpu.make_async_copy(x_hot_hbm, x_shared_vmem, x_sh_sem).wait()

            @pl.when((my_hot == jnp.int32(0)) & (my_cold > jnp.int32(0)))
            def _pref_c_init_vg():
                for p_i in range(n_c_slots_vg):

                    @pl.when(jnp.int32(p_i) < my_cold)
                    def _pc(p_i=p_i):
                        e0 = _c_eid(jnp.int32(p_i))
                        _start_c_gu(jnp.int32(p_i), e0)
                        _start_c_dn(jnp.int32(p_i), e0)

            y_state_s[0] = jnp.int32(-1)
            y_state_s[1] = jnp.int32(0)
            y_state_s[2] = jnp.int32(-1)
            y_state_s[3] = jnp.int32(0)

            @pl.when(my_hot > jnp.int32(0))
            def _run_hot_vg():
                def _h_step(st, carry):
                    sl, yp2_ti, yp2_buf, yp1_ti, yp1_buf = carry
                    eid = _h_eid(st)
                    t0 = _h_t0(st)
                    tcnt = _h_tcnt(st)
                    r0 = _h_r0(st)
                    rcnt = _h_rcnt(st)
                    n_pairs = tcnt >> jnp.int32(1)
                    has_rem = (tcnt & jnp.int32(1)) != jnp.int32(0)
                    ti_rem = t0 + (n_pairs << jnp.int32(1))
                    row_rem = (n_pairs << jnp.int32(1)) * jnp.int32(bm)
                    _wait_h_gu(sl, eid)

                    @pl.when((st + jnp.int32(1) == my_hot) & (my_cold > jnp.int32(0)))
                    def _pref_cold_early():
                        for p_i in range(n_c_slots_vg):

                            @pl.when(jnp.int32(p_i) < my_cold)
                            def _pc_e(p_i=p_i):
                                ec = _c_eid(jnp.int32(p_i))
                                _start_c_gu(jnp.int32(p_i), ec)
                                _start_c_dn(jnp.int32(p_i), ec)

                    def _h_pair(p_idx, p_carry):
                        p_yp2_ti, p_yp2_buf, dn_waited = p_carry
                        ti = t0 + (p_idx << jnp.int32(1))
                        row_off0 = (p_idx << jnp.int32(1)) * jnp.int32(bm)
                        row_off1 = row_off0 + jnp.int32(bm)
                        xsc_0, rw_0 = _gather_vmem_tile(r0 + row_off0, rcnt - row_off0, x_hot_sc_s, x_pair_vmem.at[0])
                        xsc_1, rw_1 = _gather_vmem_tile(r0 + row_off1, rcnt - row_off1, x_hot_sc_s, x_pair_vmem.at[1])
                        _tp4_accum_gu_w4a8_colsplit_streamed_pair(
                            x_pair_vmem.at[0],
                            x_pair_vmem.at[1],
                            h_gu_ring.at[sl],
                            h_gus_ring.at[sl],
                            bm=bm,
                            k_dim=k_dim,
                            group_size=group_size_w4,
                            x_gu_slice=x_gu_slice_w4,
                            gu_col_chunks=gu_col_chunks_vg_pair,
                            acc_gu_pair_vmem=acc_gu_pair_vmem,
                        )
                        hf_0 = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(0, bm)],
                            xsc_0,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hi8_0, hsc_0 = _tp4_quantize_vmem_i8(hf_0)
                        srw_0 = hsc_0 * rw_0

                        hf_1 = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(bm, bm)],
                            xsc_1,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hi8_1, hsc_1 = _tp4_quantize_vmem_i8(hf_1)
                        srw_1 = hsc_1 * rw_1

                        hi8_pair = jnp.concatenate([hi8_0, hi8_1], axis=0)
                        srw_pair = jnp.concatenate([srw_0, srw_1], axis=0)

                        @pl.when(dn_waited == jnp.int32(0))
                        def _wdn_hp():
                            _wait_h_dn(sl, eid)

                        cur_y2buf = jnp.int32(1) - p_yp2_buf
                        for sub in range(n_dn_vg_pair_w4):
                            c0 = sub * dn_vg_pair_w4
                            dc = _tp4_accum_dn_w4a8_chunk(
                                hi8_pair,
                                h_dn_ring.at[sl],
                                h_dns_ring.at[sl],
                                bm=2 * bm,
                                col_start=c0,
                                col_width=dn_vg_pair_w4,
                                n_groups_i=n_groups_i_w4,
                                group_size=group_size_w4,
                            )
                            yc = (dc * srw_pair).astype(jnp.bfloat16)
                            y_pair_buf.at[cur_y2buf, 0][:, pl.ds(c0, dn_vg_pair_w4)] = yc[0:bm, :]
                            y_pair_buf.at[cur_y2buf, 1][:, pl.ds(c0, dn_vg_pair_w4)] = yc[bm : 2 * bm, :]

                        @pl.when(p_yp2_ti >= jnp.int32(0))
                        def _wyp2():
                            _wait_yt2(p_yp2_buf, p_yp2_ti)

                        _start_yt2(cur_y2buf, ti)
                        return (ti, cur_y2buf, jnp.int32(1))

                    yp2_ti, yp2_buf, dn_waited = jax.lax.fori_loop(
                        jnp.int32(0), n_pairs, _h_pair, (yp2_ti, yp2_buf, jnp.int32(0))
                    )

                    @pl.when(has_rem)
                    def _h_rem():
                        row_xsc, row_rw = _gather_vmem_tile(r0 + row_rem, rcnt - row_rem, x_hot_sc_s, x_pair_vmem.at[0])
                        _tp4_accum_gu_w4a8_colsplit_streamed(
                            x_pair_vmem.at[0],
                            h_gu_ring.at[sl],
                            h_gus_ring.at[sl],
                            bm=bm,
                            k_dim=k_dim,
                            group_size=group_size_w4,
                            x_gu_slice=x_gu_slice_w4,
                            gu_col_chunks=gu_col_chunks,
                            acc_gu_vmem=acc_gu_pair_vmem.at[pl.ds(0, bm)],
                        )
                        hf = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(0, bm)],
                            row_xsc,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hi8, hsc = _tp4_quantize_vmem_i8(hf)
                        srw = hsc * row_rw

                        @pl.when(dn_waited == jnp.int32(0))
                        def _wdn_hr():
                            _wait_h_dn(sl, eid)

                        cur_y1buf = jnp.int32(1) - yp1_buf
                        for sub in range(n_dn_sub_w4):
                            c0 = sub * dn_sub_w4
                            dc = _tp4_accum_dn_w4a8_chunk(
                                hi8,
                                h_dn_ring.at[sl],
                                h_dns_ring.at[sl],
                                bm=bm,
                                col_start=c0,
                                col_width=dn_sub_w4,
                                n_groups_i=n_groups_i_w4,
                                group_size=group_size_w4,
                            )
                            y_rem_buf.at[cur_y1buf][:, pl.ds(c0, dn_sub_w4)] = (dc * srw).astype(jnp.bfloat16)

                        @pl.when(yp1_ti >= jnp.int32(0))
                        def _wyp1():
                            _wait_yt1(yp1_buf, yp1_ti)

                        _start_yt1(cur_y1buf, ti_rem)

                    @pl.when((~has_rem) & (dn_waited == jnp.int32(0)))
                    def _wdn_he():
                        _wait_h_dn(sl, eid)

                    next_yp1_ti = jnp.where(has_rem, ti_rem, yp1_ti)
                    next_yp1_buf = jnp.where(has_rem, jnp.int32(1) - yp1_buf, yp1_buf)

                    @pl.when(st + jnp.int32(n_h_slots_vg) < my_hot)
                    def _pref_h_nxt():
                        e_nxt = _h_eid(st + jnp.int32(n_h_slots_vg))
                        _start_h_gu(sl, e_nxt)
                        _start_h_dn(sl, e_nxt)

                    next_sl = jnp.where(sl == jnp.int32(n_h_slots_vg - 1), jnp.int32(0), sl + jnp.int32(1))
                    return (next_sl, yp2_ti, yp2_buf, next_yp1_ti, next_yp1_buf)

                _, out_ti2, out_buf2, out_ti1, out_buf1 = jax.lax.fori_loop(
                    jnp.int32(0),
                    my_hot,
                    _h_step,
                    (jnp.int32(0), y_state_s[0], y_state_s[1], y_state_s[2], y_state_s[3]),
                )
                y_state_s[0] = out_ti2
                y_state_s[1] = out_buf2
                y_state_s[2] = out_ti1
                y_state_s[3] = out_buf1

            @pl.when(my_cold > jnp.int32(0))
            def _run_cold_vg():
                pltpu.make_async_copy(x_cold_hbm, x_shared_vmem, x_sh_sem).start()
                pltpu.make_async_copy(x_cold_hbm, x_shared_vmem, x_sh_sem).wait()

                def _c_step(st, carry):
                    sl, yp2_ti, yp2_buf, yp1_ti, yp1_buf = carry
                    eid = _c_eid(st)
                    t0 = _c_t0(st)
                    tcnt = _c_tcnt(st)
                    r0 = _c_r0(st)
                    rcnt = _c_rcnt(st)
                    n_pairs = tcnt >> jnp.int32(1)
                    has_rem = (tcnt & jnp.int32(1)) != jnp.int32(0)
                    ti_rem = t0 + (n_pairs << jnp.int32(1))
                    row_rem = (n_pairs << jnp.int32(1)) * jnp.int32(bm)
                    _wait_c_gu(sl, eid)

                    def _c_pair(p_idx, p_carry):
                        p_yp2_ti, p_yp2_buf, dn_waited = p_carry
                        ti = t0 + (p_idx << jnp.int32(1))
                        row_off0 = (p_idx << jnp.int32(1)) * jnp.int32(bm)
                        row_off1 = row_off0 + jnp.int32(bm)
                        xsc_0, rw_0 = _gather_vmem_tile(r0 + row_off0, rcnt - row_off0, x_cold_sc_s, x_pair_vmem.at[0])
                        xsc_1, rw_1 = _gather_vmem_tile(r0 + row_off1, rcnt - row_off1, x_cold_sc_s, x_pair_vmem.at[1])
                        _tp4_accum_gu_odd4_colsplit_streamed_pair(
                            x_pair_vmem.at[0],
                            x_pair_vmem.at[1],
                            c_gu_ring.at[sl],
                            c_gus_ring.at[sl],
                            bm=bm,
                            k_dim=k_dim,
                            gu_col_chunks=gu_col_chunks_vg_pair,
                            cold_gu_group_size=cold_gu_group_size,
                            acc_gu_pair_vmem=acc_gu_pair_vmem,
                        )
                        hf_0 = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(0, bm)],
                            xsc_0,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hf_rot_0 = _vmem_block_fwht_64_bf16(hf_0, h64_v, n_groups_i=n_groups_i_w3)
                        hi8_0, hsc_0 = _tp4_quantize_vmem_i8(hf_rot_0)
                        srw_0 = hsc_0 * rw_0

                        hf_1 = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(bm, bm)],
                            xsc_1,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hf_rot_1 = _vmem_block_fwht_64_bf16(hf_1, h64_v, n_groups_i=n_groups_i_w3)
                        hi8_1, hsc_1 = _tp4_quantize_vmem_i8(hf_rot_1)
                        srw_1 = hsc_1 * rw_1

                        hi8_pair = jnp.concatenate([hi8_0, hi8_1], axis=0)
                        srw_pair = jnp.concatenate([srw_0, srw_1], axis=0)

                        @pl.when(dn_waited == jnp.int32(0))
                        def _wdn_cp():
                            _wait_c_dn(sl, eid)

                        cur_y2buf = jnp.int32(1) - p_yp2_buf
                        for b512 in range(n_dn_blk512):
                            _tp4_accum_dn_odd4_chunk512_pair(
                                hi8_pair,
                                c_dn_ring.at[sl],
                                c_dns_ring.at[sl],
                                srw_pair,
                                y_pair_buf.at[cur_y2buf],
                                bm=bm,
                                block512_start=b512,
                                n_groups_i=n_groups_i_w3,
                            )

                        @pl.when(p_yp2_ti >= jnp.int32(0))
                        def _wyp2():
                            _wait_yt2(p_yp2_buf, p_yp2_ti)

                        _start_yt2(cur_y2buf, ti)
                        return (ti, cur_y2buf, jnp.int32(1))

                    yp2_ti, yp2_buf, dn_waited = jax.lax.fori_loop(
                        jnp.int32(0), n_pairs, _c_pair, (yp2_ti, yp2_buf, jnp.int32(0))
                    )

                    @pl.when(has_rem)
                    def _c_rem():
                        row_xsc, row_rw = _gather_vmem_tile(r0 + row_rem, rcnt - row_rem, x_cold_sc_s, x_pair_vmem.at[0])
                        _tp4_accum_gu_odd4_colsplit_streamed(
                            x_pair_vmem.at[0],
                            c_gu_ring.at[sl],
                            c_gus_ring.at[sl],
                            bm=bm,
                            k_dim=k_dim,
                            gu_col_chunks=gu_col_chunks,
                            is_x_reg=False,
                            cold_gu_group_size=cold_gu_group_size,
                            acc_gu_vmem=acc_gu_pair_vmem.at[pl.ds(0, bm)],
                        )
                        hf = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(0, bm)],
                            row_xsc,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hf_rot = _vmem_block_fwht_64_bf16(hf, h64_v, n_groups_i=n_groups_i_w3)
                        hi8, hsc = _tp4_quantize_vmem_i8(hf_rot)
                        srw = hsc * row_rw

                        @pl.when(dn_waited == jnp.int32(0))
                        def _wdn_cr():
                            _wait_c_dn(sl, eid)

                        cur_y1buf = jnp.int32(1) - yp1_buf
                        for b512 in range(n_dn_blk512):
                            c0 = b512 * 512
                            dc = _tp4_accum_dn_odd4_chunk512(
                                hi8,
                                c_dn_ring.at[sl],
                                c_dns_ring.at[sl],
                                bm=bm,
                                block512_start=b512,
                                n_groups_i=n_groups_i_w3,
                            )
                            y_rem_buf.at[cur_y1buf][:, pl.ds(c0, 512)] = (dc * srw).astype(jnp.bfloat16)

                        @pl.when(yp1_ti >= jnp.int32(0))
                        def _wyp1():
                            _wait_yt1(yp1_buf, yp1_ti)

                        _start_yt1(cur_y1buf, ti_rem)

                    @pl.when((~has_rem) & (dn_waited == jnp.int32(0)))
                    def _wdn_ce():
                        _wait_c_dn(sl, eid)

                    next_yp1_ti = jnp.where(has_rem, ti_rem, yp1_ti)
                    next_yp1_buf = jnp.where(has_rem, jnp.int32(1) - yp1_buf, yp1_buf)

                    @pl.when(st + jnp.int32(n_c_slots_vg) < my_cold)
                    def _pref_c_nxt():
                        e_nxt = _c_eid(st + jnp.int32(n_c_slots_vg))
                        _start_c_gu(sl, e_nxt)
                        _start_c_dn(sl, e_nxt)

                    next_sl = jnp.where(sl == jnp.int32(n_c_slots_vg - 1), jnp.int32(0), sl + jnp.int32(1))
                    return (next_sl, yp2_ti, yp2_buf, next_yp1_ti, next_yp1_buf)

                _, out_ti2, out_buf2, out_ti1, out_buf1 = jax.lax.fori_loop(
                    jnp.int32(0),
                    my_cold,
                    _c_step,
                    (jnp.int32(0), y_state_s[0], y_state_s[1], y_state_s[2], y_state_s[3]),
                )
                y_state_s[0] = out_ti2
                y_state_s[1] = out_buf2
                y_state_s[2] = out_ti1
                y_state_s[3] = out_buf1

            last_ti2 = y_state_s[0]
            last_buf2 = y_state_s[1]
            last_ti1 = y_state_s[2]
            last_buf1 = y_state_s[3]

            @pl.when(last_ti2 >= jnp.int32(0))
            def _wlast2():
                _wait_yt2(last_buf2, last_ti2)

            @pl.when(last_ti1 >= jnp.int32(0))
            def _wlast1():
                _wait_yt1(last_buf1, last_ti1)

        est_rows_vg = n_tok * k_top
        avg_exp_bytes_vg = int(
            0.6 * ((k_dim * two_i // 2) + (h_gu_sc_rows * two_i * 2) + (i_loc * d_dim // 2) + (h_dn_sc_rows * d_dim * 2))
            + 0.4 * ((k_gu_u32_rows * two_i * 4) + (c_gu_sc_rows * two_i * 2) + (k_dn_u32_rows * d_dn_u32_cols * 4) + (c_dn_sc_rows * d_dim * 2))
        )
        cost_est_vg = pl.CostEstimate(
            flops=int(2 * est_rows_vg * (k_dim * two_i + i_loc * d_dim)),
            transcendentals=int(3 * est_rows_vg * i_loc),
            bytes_accessed=int(e_tot * avg_exp_bytes_vg + 2 * n_tok * k_dim + est_rows_vg * d_dim * 2),
        )
        hbm_vg = pl.BlockSpec(memory_space=pltpu.HBM)
        with _fused_interpret_mesh_ctx():
            tile_out = pl.pallas_call(
                _kfn_fused_prefill_vg,
                out_shape=jax.ShapeDtypeStruct((eff_max_tiles, bm, d_dim), jnp.bfloat16),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=5,
                    grid=(2,),
                    in_specs=[pl.BlockSpec((64, 64), lambda tc, *_: (0, 0))] + [hbm_vg] * 10,
                    out_specs=hbm_vg,
                    scratch_shapes=[
                        pltpu.VMEM((n_h_slots_vg, k_dim, two_i), jnp.int4),
                        pltpu.VMEM((n_h_slots_vg, h_gu_sc_rows, two_i), h_gu_sc.dtype),
                        pltpu.VMEM((n_h_slots_vg, i_loc, d_dim), jnp.int4),
                        pltpu.VMEM((n_h_slots_vg, h_dn_sc_rows, d_dim), h_dn_sc.dtype),
                        pltpu.VMEM((n_c_slots_vg, k_gu_u32_rows, two_i), jnp.uint32),
                        pltpu.VMEM((n_c_slots_vg, c_gu_sc_rows, two_i), c_gu_sc.dtype),
                        pltpu.VMEM((n_c_slots_vg, k_dn_u32_rows, d_dn_u32_cols), jnp.uint32),
                        pltpu.VMEM((n_c_slots_vg, c_dn_sc_rows, d_dim), c_dn_sc.dtype),
                        pltpu.VMEM((n_tok // 8, 8, k_dim), jnp.int8),
                        pltpu.VMEM((2, bm, k_dim), jnp.int8),
                        pltpu.VMEM((2, 2, bm, d_dim), jnp.bfloat16),
                        pltpu.VMEM((2, bm, d_dim), jnp.bfloat16),
                        pltpu.VMEM((2 * bm, two_i), jnp.float32),
                        pltpu.SMEM((4,), jnp.int32),
                        pltpu.SemaphoreType.DMA((n_h_slots_vg,)),
                        pltpu.SemaphoreType.DMA((n_h_slots_vg,)),
                        pltpu.SemaphoreType.DMA((n_h_slots_vg,)),
                        pltpu.SemaphoreType.DMA((n_h_slots_vg,)),
                        pltpu.SemaphoreType.DMA((n_c_slots_vg,)),
                        pltpu.SemaphoreType.DMA((n_c_slots_vg,)),
                        pltpu.SemaphoreType.DMA((n_c_slots_vg,)),
                        pltpu.SemaphoreType.DMA((n_c_slots_vg,)),
                        pltpu.SemaphoreType.DMA(()),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((2,)),
                    ],
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel",),
                    disable_bounds_checks=True,
                    disable_semaphore_checks=True,
                    vmem_limit_bytes=48 * 1024 * 1024,
                ),
                cost_estimate=cost_est_vg,
                interpret=False,
                name="inkling2_v5p_mixed_w3w4_odd4_prefill_vmem_gather_tp4",
            )(
                meta_vg,
                sorted_tok,
                sorted_rw,
                x_hot_sc,
                x_cold_sc,
                h64_bf16,
                x_hot_3d,
                x_cold_3d,
                h_gu_i4,
                h_gu_sc,
                h_dn_i4,
                h_dn_sc,
                c_gu_u32,
                c_gu_sc,
                c_dn_u32,
                c_dn_sc,
            )

        flat_out = tile_out.reshape(eff_max_tiles * bm, d_dim)
        gathered_bf16 = jnp.where(tok_slot_valid[:, :, None], flat_out[tok_slot_idx], jnp.bfloat16(0.0))
        out_loc = jnp.sum(gathered_bf16.astype(jnp.float32), axis=1).astype(jnp.bfloat16)
        if axis_name is not None:
            return jax.lax.psum(out_loc, axis_name=axis_name)
        return out_loc

    (
        tile_x_i8,
        tile_x_sc,
        tile_rw_f32,
        _n_tiles_tot,
        u_eid,
        u_t0,
        u_cnt,
        n_hot_runs,
        n_runs,
        tok_slot_idx,
        tok_slot_valid,
    ) = _fast_pack_mixed_tp4_tiles_with_inv(
        x_hot_i8,
        x_hot_sc,
        x_cold_i8,
        x_cold_sc,
        topk_ids,
        topk_weights.astype(jnp.float32),
        e_hot=e_hot,
        e_cold=e_cold,
        max_tiles=eff_max_tiles,
        tile_rows=bm,
    )

    cap = int(u_eid.shape[0])
    ly_i32 = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32).reshape(())
    meta = jnp.concatenate(
        [u_eid, u_t0, u_cnt, jnp.stack([n_hot_runs.astype(jnp.int32), n_runs.astype(jnp.int32), ly_i32])]
    )
    h64_bf16 = get_h64_sign_bf16()
    n_h_slots = 3
    n_c_slots = 3
    use_pair_2x = (
        (bm == 32)
        and (two_i == 1152)
        and (d_dim % 512 == 0)
        and (k_dim % 256 == 0)
        and (k_dim % x_gu_slice_w4 == 0)
    )
    if use_pair_2x:
        gu_col_chunks_pair = ((0, 256), (256, 256), (512, 256), (768, 256), (1024, 128))
        dn_pair_w4 = 256
        n_dn_pair_w4 = d_dim // dn_pair_w4
        sc_rw_hbm = jnp.broadcast_to(
            jnp.concatenate([tile_x_sc.astype(jnp.float32), tile_rw_f32.astype(jnp.float32)], axis=1)[:, :, None],
            (eff_max_tiles, 2 * bm, 128),
        )

        def _kfn_fused_prefill_pair(
            meta_s,
            h64_ref,
            x_hbm,
            sc_rw_h,
            h_gu_h,
            h_gus_h,
            h_dn_h,
            h_dns_h,
            c_gu_h,
            c_gus_h,
            c_dn_h,
            c_dns_h,
            y_hbm,
            # Scratch VMEM
            h_gu_ring,
            h_gus_ring,
            h_dn_ring,
            h_dns_ring,
            c_gu_ring,
            c_gus_ring,
            c_dn_ring,
            c_dns_ring,
            x_pair_buf,
            sc_rw_pair_buf,
            y_pair_buf,
            x_rem_buf,
            sc_rw_rem_buf,
            y_rem_buf,
            acc_gu_pair_vmem,
            y_state_s,
            # Semaphores
            h_gu_w_sem,
            h_gu_s_sem,
            h_dn_w_sem,
            h_dn_s_sem,
            c_gu_w_sem,
            c_gu_s_sem,
            c_dn_w_sem,
            c_dn_s_sem,
            x2_sem,
            sc2_sem,
            yt2_sem,
            x1_sem,
            sc1_sem,
            yt1_sem,
        ):
            tc = pl.program_id(0)
            n_hot_v = meta_s[3 * cap]
            n_tot_v = meta_s[3 * cap + 1]
            ly = meta_s[3 * cap + 2]
            n_cold_v = n_tot_v - n_hot_v
            my_hot = (n_hot_v + jnp.int32(1) - tc) >> jnp.int32(1)
            my_cold = (n_cold_v + jnp.int32(1) - tc) >> jnp.int32(1)
            h64_v = h64_ref[...]

            def _h_eid(st):
                return meta_s[(st << jnp.int32(1)) + tc]

            def _h_t0(st):
                return meta_s[cap + (st << jnp.int32(1)) + tc]

            def _h_cnt(st):
                return meta_s[2 * cap + (st << jnp.int32(1)) + tc]

            def _c_eid(st):
                return meta_s[n_hot_v + (st << jnp.int32(1)) + tc] - jnp.int32(e_hot)

            def _c_t0(st):
                return meta_s[cap + n_hot_v + (st << jnp.int32(1)) + tc]

            def _c_cnt(st):
                return meta_s[2 * cap + n_hot_v + (st << jnp.int32(1)) + tc]

            def _start_h_gu(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(h_gu_h.at[idx], h_gu_ring.at[sl], h_gu_w_sem.at[sl]).start()
                pltpu.make_async_copy(h_gus_h.at[idx], h_gus_ring.at[sl], h_gu_s_sem.at[sl]).start()

            def _wait_h_gu(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(h_gu_h.at[idx], h_gu_ring.at[sl], h_gu_w_sem.at[sl]).wait()
                pltpu.make_async_copy(h_gus_h.at[idx], h_gus_ring.at[sl], h_gu_s_sem.at[sl]).wait()

            def _start_h_dn(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(h_dn_h.at[idx], h_dn_ring.at[sl], h_dn_w_sem.at[sl]).start()
                pltpu.make_async_copy(h_dns_h.at[idx], h_dns_ring.at[sl], h_dn_s_sem.at[sl]).start()

            def _wait_h_dn(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(h_dn_h.at[idx], h_dn_ring.at[sl], h_dn_w_sem.at[sl]).wait()
                pltpu.make_async_copy(h_dns_h.at[idx], h_dns_ring.at[sl], h_dn_s_sem.at[sl]).wait()

            def _start_c_gu(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(c_gu_h.at[idx], c_gu_ring.at[sl], c_gu_w_sem.at[sl]).start()
                pltpu.make_async_copy(c_gus_h.at[idx], c_gus_ring.at[sl], c_gu_s_sem.at[sl]).start()

            def _wait_c_gu(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(c_gu_h.at[idx], c_gu_ring.at[sl], c_gu_w_sem.at[sl]).wait()
                pltpu.make_async_copy(c_gus_h.at[idx], c_gus_ring.at[sl], c_gu_s_sem.at[sl]).wait()

            def _start_c_dn(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(c_dn_h.at[idx], c_dn_ring.at[sl], c_dn_w_sem.at[sl]).start()
                pltpu.make_async_copy(c_dns_h.at[idx], c_dns_ring.at[sl], c_dn_s_sem.at[sl]).start()

            def _wait_c_dn(sl, eid):
                idx = (ly, eid) if is_4d else (eid,)
                pltpu.make_async_copy(c_dn_h.at[idx], c_dn_ring.at[sl], c_dn_w_sem.at[sl]).wait()
                pltpu.make_async_copy(c_dns_h.at[idx], c_dns_ring.at[sl], c_dn_s_sem.at[sl]).wait()

            def _start_xt2(buf, ti):
                pltpu.make_async_copy(x_hbm.at[pl.ds(ti, 2)], x_pair_buf.at[buf], x2_sem.at[buf]).start()
                pltpu.make_async_copy(sc_rw_h.at[pl.ds(ti, 2)], sc_rw_pair_buf.at[buf], sc2_sem.at[buf]).start()

            def _wait_xt2(buf, ti):
                pltpu.make_async_copy(x_hbm.at[pl.ds(ti, 2)], x_pair_buf.at[buf], x2_sem.at[buf]).wait()
                pltpu.make_async_copy(sc_rw_h.at[pl.ds(ti, 2)], sc_rw_pair_buf.at[buf], sc2_sem.at[buf]).wait()

            def _start_yt2(buf, ti):
                pltpu.make_async_copy(y_pair_buf.at[buf], y_hbm.at[pl.ds(ti, 2)], yt2_sem.at[buf]).start()

            def _wait_yt2(buf, ti):
                pltpu.make_async_copy(y_pair_buf.at[buf], y_hbm.at[pl.ds(ti, 2)], yt2_sem.at[buf]).wait()

            def _start_xt1(ti):
                pltpu.make_async_copy(x_hbm.at[ti], x_rem_buf, x1_sem).start()
                pltpu.make_async_copy(sc_rw_h.at[ti], sc_rw_rem_buf, sc1_sem).start()

            def _wait_xt1(ti):
                pltpu.make_async_copy(x_hbm.at[ti], x_rem_buf, x1_sem).wait()
                pltpu.make_async_copy(sc_rw_h.at[ti], sc_rw_rem_buf, sc1_sem).wait()

            def _start_yt1(buf, ti):
                pltpu.make_async_copy(y_rem_buf.at[buf], y_hbm.at[ti], yt1_sem.at[buf]).start()

            def _wait_yt1(buf, ti):
                pltpu.make_async_copy(y_rem_buf.at[buf], y_hbm.at[ti], yt1_sem.at[buf]).wait()

            @pl.when(my_hot > jnp.int32(0))
            def _pref_h_init():
                for p_i in range(n_h_slots):

                    @pl.when(jnp.int32(p_i) < my_hot)
                    def _ph(p_i=p_i):
                        e0 = _h_eid(jnp.int32(p_i))
                        _start_h_gu(jnp.int32(p_i), e0)
                        _start_h_dn(jnp.int32(p_i), e0)

            @pl.when((my_hot == jnp.int32(0)) & (my_cold > jnp.int32(0)))
            def _pref_c_init():
                for p_i in range(n_c_slots):

                    @pl.when(jnp.int32(p_i) < my_cold)
                    def _pc(p_i=p_i):
                        e0 = _c_eid(jnp.int32(p_i))
                        _start_c_gu(jnp.int32(p_i), e0)
                        _start_c_dn(jnp.int32(p_i), e0)

            y_state_s[0] = jnp.int32(-1)
            y_state_s[1] = jnp.int32(0)
            y_state_s[2] = jnp.int32(-1)
            y_state_s[3] = jnp.int32(0)

            # Phase A: Hot W4 experts (3-slot weight ring + 2-tile M=64 paired MXU!)
            @pl.when(my_hot > jnp.int32(0))
            def _run_hot_phase():
                def _h_step(st, carry):
                    sl, yp2_ti, yp2_buf, yp1_ti, yp1_buf = carry
                    eid = _h_eid(st)
                    t0 = _h_t0(st)
                    cnt = _h_cnt(st)
                    n_pairs = cnt >> jnp.int32(1)
                    has_rem = (cnt & jnp.int32(1)) != jnp.int32(0)
                    ti_rem = t0 + (n_pairs << jnp.int32(1))

                    @pl.when(n_pairs > jnp.int32(0))
                    def _kick_hp0():
                        _start_xt2(jnp.int32(0), t0)

                    @pl.when((n_pairs == jnp.int32(0)) & has_rem)
                    def _kick_hr0():
                        _start_xt1(ti_rem)

                    _wait_h_gu(sl, eid)

                    @pl.when((st + jnp.int32(1) == my_hot) & (my_cold > jnp.int32(0)))
                    def _pref_cold_early():
                        for p_i in range(n_c_slots):

                            @pl.when(jnp.int32(p_i) < my_cold)
                            def _pc_e(p_i=p_i):
                                ec = _c_eid(jnp.int32(p_i))
                                _start_c_gu(jnp.int32(p_i), ec)
                                _start_c_dn(jnp.int32(p_i), ec)

                    def _h_pair(p_idx, p_carry):
                        cur_xbuf, p_yp2_ti, p_yp2_buf, dn_waited = p_carry
                        ti = t0 + (p_idx << jnp.int32(1))
                        nxt_xbuf = jnp.int32(1) - cur_xbuf

                        @pl.when(p_idx + jnp.int32(1) < n_pairs)
                        def _px2():
                            _start_xt2(nxt_xbuf, ti + jnp.int32(2))

                        @pl.when((p_idx + jnp.int32(1) == n_pairs) & has_rem)
                        def _pxr():
                            _start_xt1(ti_rem)

                        _wait_xt2(cur_xbuf, ti)
                        _tp4_accum_gu_w4a8_colsplit_streamed_pair(
                            x_pair_buf.at[cur_xbuf, 0],
                            x_pair_buf.at[cur_xbuf, 1],
                            h_gu_ring.at[sl],
                            h_gus_ring.at[sl],
                            bm=bm,
                            k_dim=k_dim,
                            group_size=group_size_w4,
                            x_gu_slice=x_gu_slice_w4,
                            gu_col_chunks=gu_col_chunks_pair,
                            acc_gu_pair_vmem=acc_gu_pair_vmem,
                        )
                        xsc_0 = sc_rw_pair_buf.at[cur_xbuf, 0][pl.ds(0, bm), 0:1]
                        rw_0 = sc_rw_pair_buf.at[cur_xbuf, 0][pl.ds(bm, bm), 0:1]
                        hf_0 = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(0, bm)],
                            xsc_0,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hi8_0, hsc_0 = _tp4_quantize_vmem_i8(hf_0)
                        srw_0 = hsc_0 * rw_0

                        xsc_1 = sc_rw_pair_buf.at[cur_xbuf, 1][pl.ds(0, bm), 0:1]
                        rw_1 = sc_rw_pair_buf.at[cur_xbuf, 1][pl.ds(bm, bm), 0:1]
                        hf_1 = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(bm, bm)],
                            xsc_1,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hi8_1, hsc_1 = _tp4_quantize_vmem_i8(hf_1)
                        srw_1 = hsc_1 * rw_1

                        hi8_pair = jnp.concatenate([hi8_0, hi8_1], axis=0)
                        srw_pair = jnp.concatenate([srw_0, srw_1], axis=0)

                        @pl.when(dn_waited == jnp.int32(0))
                        def _wdn_hp():
                            _wait_h_dn(sl, eid)

                        cur_y2buf = jnp.int32(1) - p_yp2_buf
                        for sub in range(n_dn_pair_w4):
                            c0 = sub * dn_pair_w4
                            dc = _tp4_accum_dn_w4a8_chunk(
                                hi8_pair,
                                h_dn_ring.at[sl],
                                h_dns_ring.at[sl],
                                bm=2 * bm,
                                col_start=c0,
                                col_width=dn_pair_w4,
                                n_groups_i=n_groups_i_w4,
                                group_size=group_size_w4,
                            )
                            yc = (dc * srw_pair).astype(jnp.bfloat16)
                            y_pair_buf.at[cur_y2buf, 0][:, pl.ds(c0, dn_pair_w4)] = yc[0:bm, :]
                            y_pair_buf.at[cur_y2buf, 1][:, pl.ds(c0, dn_pair_w4)] = yc[bm : 2 * bm, :]

                        @pl.when(p_yp2_ti >= jnp.int32(0))
                        def _wyp2():
                            _wait_yt2(p_yp2_buf, p_yp2_ti)

                        _start_yt2(cur_y2buf, ti)
                        return (nxt_xbuf, ti, cur_y2buf, jnp.int32(1))

                    _, yp2_ti, yp2_buf, dn_waited = jax.lax.fori_loop(
                        jnp.int32(0), n_pairs, _h_pair, (jnp.int32(0), yp2_ti, yp2_buf, jnp.int32(0))
                    )

                    @pl.when(has_rem)
                    def _h_rem():
                        _wait_xt1(ti_rem)
                        _tp4_accum_gu_w4a8_colsplit_streamed(
                            x_rem_buf,
                            h_gu_ring.at[sl],
                            h_gus_ring.at[sl],
                            bm=bm,
                            k_dim=k_dim,
                            group_size=group_size_w4,
                            x_gu_slice=x_gu_slice_w4,
                            gu_col_chunks=gu_col_chunks,
                            acc_gu_vmem=acc_gu_pair_vmem.at[pl.ds(0, bm)],
                        )
                        row_xsc = sc_rw_rem_buf[pl.ds(0, bm), 0:1]
                        row_rw = sc_rw_rem_buf[pl.ds(bm, bm), 0:1]
                        hf = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(0, bm)],
                            row_xsc,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hi8, hsc = _tp4_quantize_vmem_i8(hf)
                        srw = hsc * row_rw

                        @pl.when(dn_waited == jnp.int32(0))
                        def _wdn_hr():
                            _wait_h_dn(sl, eid)

                        cur_y1buf = jnp.int32(1) - yp1_buf
                        for sub in range(n_dn_sub_w4):
                            c0 = sub * dn_sub_w4
                            dc = _tp4_accum_dn_w4a8_chunk(
                                hi8,
                                h_dn_ring.at[sl],
                                h_dns_ring.at[sl],
                                bm=bm,
                                col_start=c0,
                                col_width=dn_sub_w4,
                                n_groups_i=n_groups_i_w4,
                                group_size=group_size_w4,
                            )
                            y_rem_buf.at[cur_y1buf][:, pl.ds(c0, dn_sub_w4)] = (dc * srw).astype(jnp.bfloat16)

                        @pl.when(yp1_ti >= jnp.int32(0))
                        def _wyp1():
                            _wait_yt1(yp1_buf, yp1_ti)

                        _start_yt1(cur_y1buf, ti_rem)

                    next_yp1_ti = jnp.where(has_rem, ti_rem, yp1_ti)
                    next_yp1_buf = jnp.where(has_rem, jnp.int32(1) - yp1_buf, yp1_buf)

                    @pl.when(st + jnp.int32(n_h_slots) < my_hot)
                    def _pref_h_nxt():
                        e_nxt = _h_eid(st + jnp.int32(n_h_slots))
                        _start_h_gu(sl, e_nxt)
                        _start_h_dn(sl, e_nxt)

                    next_sl = jnp.where(sl == jnp.int32(n_h_slots - 1), jnp.int32(0), sl + jnp.int32(1))
                    return (next_sl, yp2_ti, yp2_buf, next_yp1_ti, next_yp1_buf)

                _, out_ti2, out_buf2, out_ti1, out_buf1 = jax.lax.fori_loop(
                    jnp.int32(0),
                    my_hot,
                    _h_step,
                    (jnp.int32(0), y_state_s[0], y_state_s[1], y_state_s[2], y_state_s[3]),
                )
                y_state_s[0] = out_ti2
                y_state_s[1] = out_buf2
                y_state_s[2] = out_ti1
                y_state_s[3] = out_buf1

            # Phase B: Cold Odd-INT4 experts (3-slot weight ring + 2-tile M=64 paired MXU!)
            @pl.when(my_cold > jnp.int32(0))
            def _run_cold_phase():
                def _c_step(st, carry):
                    sl, yp2_ti, yp2_buf, yp1_ti, yp1_buf = carry
                    eid = _c_eid(st)
                    t0 = _c_t0(st)
                    cnt = _c_cnt(st)
                    n_pairs = cnt >> jnp.int32(1)
                    has_rem = (cnt & jnp.int32(1)) != jnp.int32(0)
                    ti_rem = t0 + (n_pairs << jnp.int32(1))

                    @pl.when(n_pairs > jnp.int32(0))
                    def _kick_cp0():
                        _start_xt2(jnp.int32(0), t0)

                    @pl.when((n_pairs == jnp.int32(0)) & has_rem)
                    def _kick_cr0():
                        _start_xt1(ti_rem)

                    _wait_c_gu(sl, eid)

                    def _c_pair(p_idx, p_carry):
                        cur_xbuf, p_yp2_ti, p_yp2_buf, dn_waited = p_carry
                        ti = t0 + (p_idx << jnp.int32(1))
                        nxt_xbuf = jnp.int32(1) - cur_xbuf

                        @pl.when(p_idx + jnp.int32(1) < n_pairs)
                        def _px2():
                            _start_xt2(nxt_xbuf, ti + jnp.int32(2))

                        @pl.when((p_idx + jnp.int32(1) == n_pairs) & has_rem)
                        def _pxr():
                            _start_xt1(ti_rem)

                        _wait_xt2(cur_xbuf, ti)
                        _tp4_accum_gu_odd4_colsplit_streamed_pair(
                            x_pair_buf.at[cur_xbuf, 0],
                            x_pair_buf.at[cur_xbuf, 1],
                            c_gu_ring.at[sl],
                            c_gus_ring.at[sl],
                            bm=bm,
                            k_dim=k_dim,
                            gu_col_chunks=gu_col_chunks_pair,
                            cold_gu_group_size=cold_gu_group_size,
                            acc_gu_pair_vmem=acc_gu_pair_vmem,
                        )
                        xsc_0 = sc_rw_pair_buf.at[cur_xbuf, 0][pl.ds(0, bm), 0:1]
                        rw_0 = sc_rw_pair_buf.at[cur_xbuf, 0][pl.ds(bm, bm), 0:1]
                        hf_0 = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(0, bm)],
                            xsc_0,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hf_rot_0 = _vmem_block_fwht_64_bf16(hf_0, h64_v, n_groups_i=n_groups_i_w3)
                        hi8_0, hsc_0 = _tp4_quantize_vmem_i8(hf_rot_0)
                        srw_0 = hsc_0 * rw_0

                        xsc_1 = sc_rw_pair_buf.at[cur_xbuf, 1][pl.ds(0, bm), 0:1]
                        rw_1 = sc_rw_pair_buf.at[cur_xbuf, 1][pl.ds(bm, bm), 0:1]
                        hf_1 = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(bm, bm)],
                            xsc_1,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hf_rot_1 = _vmem_block_fwht_64_bf16(hf_1, h64_v, n_groups_i=n_groups_i_w3)
                        hi8_1, hsc_1 = _tp4_quantize_vmem_i8(hf_rot_1)
                        srw_1 = hsc_1 * rw_1

                        hi8_pair = jnp.concatenate([hi8_0, hi8_1], axis=0)
                        srw_pair = jnp.concatenate([srw_0, srw_1], axis=0)

                        @pl.when(dn_waited == jnp.int32(0))
                        def _wdn_cp():
                            _wait_c_dn(sl, eid)

                        cur_y2buf = jnp.int32(1) - p_yp2_buf
                        for b512 in range(n_dn_blk512):
                            _tp4_accum_dn_odd4_chunk512_pair(
                                hi8_pair,
                                c_dn_ring.at[sl],
                                c_dns_ring.at[sl],
                                srw_pair,
                                y_pair_buf.at[cur_y2buf],
                                bm=bm,
                                block512_start=b512,
                                n_groups_i=n_groups_i_w3,
                            )

                        @pl.when(p_yp2_ti >= jnp.int32(0))
                        def _wyp2():
                            _wait_yt2(p_yp2_buf, p_yp2_ti)

                        _start_yt2(cur_y2buf, ti)
                        return (nxt_xbuf, ti, cur_y2buf, jnp.int32(1))

                    _, yp2_ti, yp2_buf, dn_waited = jax.lax.fori_loop(
                        jnp.int32(0), n_pairs, _c_pair, (jnp.int32(0), yp2_ti, yp2_buf, jnp.int32(0))
                    )

                    @pl.when(has_rem)
                    def _c_rem():
                        _wait_xt1(ti_rem)
                        _tp4_accum_gu_odd4_colsplit_streamed(
                            x_rem_buf,
                            c_gu_ring.at[sl],
                            c_gus_ring.at[sl],
                            bm=bm,
                            k_dim=k_dim,
                            gu_col_chunks=gu_col_chunks,
                            is_x_reg=False,
                            cold_gu_group_size=cold_gu_group_size,
                            acc_gu_vmem=acc_gu_pair_vmem.at[pl.ds(0, bm)],
                        )
                        row_xsc = sc_rw_rem_buf[pl.ds(0, bm), 0:1]
                        row_rw = sc_rw_rem_buf[pl.ds(bm, bm), 0:1]
                        hf = _tp4_situ_from_packed_gu_vmem(
                            acc_gu_pair_vmem.at[pl.ds(0, bm)],
                            row_xsc,
                            bm=bm,
                            main_cols=main_cols,
                            tail_cols=tail_cols,
                            situ_beta=situ_beta,
                            situ_linear_beta=situ_linear_beta,
                        )
                        hf_rot = _vmem_block_fwht_64_bf16(hf, h64_v, n_groups_i=n_groups_i_w3)
                        hi8, hsc = _tp4_quantize_vmem_i8(hf_rot)
                        srw = hsc * row_rw

                        @pl.when(dn_waited == jnp.int32(0))
                        def _wdn_cr():
                            _wait_c_dn(sl, eid)

                        cur_y1buf = jnp.int32(1) - yp1_buf
                        for b512 in range(n_dn_blk512):
                            c0 = b512 * 512
                            dc = _tp4_accum_dn_odd4_chunk512(
                                hi8,
                                c_dn_ring.at[sl],
                                c_dns_ring.at[sl],
                                bm=bm,
                                block512_start=b512,
                                n_groups_i=n_groups_i_w3,
                            )
                            y_rem_buf.at[cur_y1buf][:, pl.ds(c0, 512)] = (dc * srw).astype(jnp.bfloat16)

                        @pl.when(yp1_ti >= jnp.int32(0))
                        def _wyp1():
                            _wait_yt1(yp1_buf, yp1_ti)

                        _start_yt1(cur_y1buf, ti_rem)

                    next_yp1_ti = jnp.where(has_rem, ti_rem, yp1_ti)
                    next_yp1_buf = jnp.where(has_rem, jnp.int32(1) - yp1_buf, yp1_buf)

                    @pl.when(st + jnp.int32(n_c_slots) < my_cold)
                    def _pref_c_nxt():
                        e_nxt = _c_eid(st + jnp.int32(n_c_slots))
                        _start_c_gu(sl, e_nxt)
                        _start_c_dn(sl, e_nxt)

                    next_sl = jnp.where(sl == jnp.int32(n_c_slots - 1), jnp.int32(0), sl + jnp.int32(1))
                    return (next_sl, yp2_ti, yp2_buf, next_yp1_ti, next_yp1_buf)

                _, out_ti2, out_buf2, out_ti1, out_buf1 = jax.lax.fori_loop(
                    jnp.int32(0),
                    my_cold,
                    _c_step,
                    (jnp.int32(0), y_state_s[0], y_state_s[1], y_state_s[2], y_state_s[3]),
                )
                y_state_s[0] = out_ti2
                y_state_s[1] = out_buf2
                y_state_s[2] = out_ti1
                y_state_s[3] = out_buf1

            last_ti2 = y_state_s[0]
            last_buf2 = y_state_s[1]
            last_ti1 = y_state_s[2]
            last_buf1 = y_state_s[3]

            @pl.when(last_ti2 >= jnp.int32(0))
            def _wlast2():
                _wait_yt2(last_buf2, last_ti2)

            @pl.when(last_ti1 >= jnp.int32(0))
            def _wlast1():
                _wait_yt1(last_buf1, last_ti1)

        cparams_pair: dict[str, Any] = {
            "dimension_semantics": ("parallel",),
            "disable_bounds_checks": (not is_interp),
            "disable_semaphore_checks": (not is_interp),
        }
        if not is_interp:
            cparams_pair["vmem_limit_bytes"] = 48 * 1024 * 1024
        est_rows_pair = n_tok * k_top
        avg_exp_bytes_pair = int(
            0.6 * ((k_dim * two_i // 2) + (h_gu_sc_rows * two_i * 2) + (i_loc * d_dim // 2) + (h_dn_sc_rows * d_dim * 2))
            + 0.4 * ((k_gu_u32_rows * two_i * 4) + (c_gu_sc_rows * two_i * 2) + (k_dn_u32_rows * d_dn_u32_cols * 4) + (c_dn_sc_rows * d_dim * 2))
        )
        cost_est_pair = pl.CostEstimate(
            flops=int(2 * est_rows_pair * (k_dim * two_i + i_loc * d_dim)),
            transcendentals=int(3 * est_rows_pair * i_loc),
            bytes_accessed=int(e_tot * avg_exp_bytes_pair + est_rows_pair * (k_dim + d_dim * 2)),
        )
        hbm_p = pl.BlockSpec(memory_space=pltpu.HBM)
        with _fused_interpret_mesh_ctx():
            tile_out = pl.pallas_call(
                _kfn_fused_prefill_pair,
                out_shape=jax.ShapeDtypeStruct((eff_max_tiles, bm, d_dim), jnp.bfloat16),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(2,),
                    in_specs=[pl.BlockSpec((64, 64), lambda tc, *_: (0, 0))] + [hbm_p] * 10,
                    out_specs=hbm_p,
                    scratch_shapes=[
                        pltpu.VMEM((n_h_slots, k_dim, two_i), jnp.int4),
                        pltpu.VMEM((n_h_slots, h_gu_sc_rows, two_i), h_gu_sc.dtype),
                        pltpu.VMEM((n_h_slots, i_loc, d_dim), jnp.int4),
                        pltpu.VMEM((n_h_slots, h_dn_sc_rows, d_dim), h_dn_sc.dtype),
                        pltpu.VMEM((n_c_slots, k_gu_u32_rows, two_i), jnp.uint32),
                        pltpu.VMEM((n_c_slots, c_gu_sc_rows, two_i), c_gu_sc.dtype),
                        pltpu.VMEM((n_c_slots, k_dn_u32_rows, d_dn_u32_cols), jnp.uint32),
                        pltpu.VMEM((n_c_slots, c_dn_sc_rows, d_dim), c_dn_sc.dtype),
                        pltpu.VMEM((2, 2, bm, k_dim), jnp.int8),
                        pltpu.VMEM((2, 2, 2 * bm, 128), jnp.float32),
                        pltpu.VMEM((2, 2, bm, d_dim), jnp.bfloat16),
                        pltpu.VMEM((bm, k_dim), jnp.int8),
                        pltpu.VMEM((2 * bm, 128), jnp.float32),
                        pltpu.VMEM((2, bm, d_dim), jnp.bfloat16),
                        pltpu.VMEM((2 * bm, two_i), jnp.float32),
                        pltpu.SMEM((4,), jnp.int32),
                        pltpu.SemaphoreType.DMA((n_h_slots,)),
                        pltpu.SemaphoreType.DMA((n_h_slots,)),
                        pltpu.SemaphoreType.DMA((n_h_slots,)),
                        pltpu.SemaphoreType.DMA((n_h_slots,)),
                        pltpu.SemaphoreType.DMA((n_c_slots,)),
                        pltpu.SemaphoreType.DMA((n_c_slots,)),
                        pltpu.SemaphoreType.DMA((n_c_slots,)),
                        pltpu.SemaphoreType.DMA((n_c_slots,)),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA(()),
                        pltpu.SemaphoreType.DMA(()),
                        pltpu.SemaphoreType.DMA((2,)),
                    ],
                ),
                compiler_params=pltpu.CompilerParams(**cparams_pair),
                cost_estimate=cost_est_pair,
                interpret=is_interp,
                name="inkling2_v5p_mixed_w3w4_odd4_prefill_pair_tp4",
            )(
                meta,
                h64_bf16,
                tile_x_i8,
                sc_rw_hbm,
                h_gu_i4,
                h_gu_sc,
                h_dn_i4,
                h_dn_sc,
                c_gu_u32,
                c_gu_sc,
                c_dn_u32,
                c_dn_sc,
            )
        flat_out = tile_out.reshape(eff_max_tiles * bm, d_dim)
        gathered_bf16 = jnp.where(tok_slot_valid[:, :, None], flat_out[tok_slot_idx], jnp.bfloat16(0.0))
        out_loc = jnp.sum(gathered_bf16.astype(jnp.float32), axis=1).astype(jnp.bfloat16)
        if axis_name is not None:
            return jax.lax.psum(out_loc, axis_name=axis_name)
        return out_loc

    xsc_hbm = tile_x_sc.astype(jnp.float32)[:, :, None] + jnp.zeros((1, 1, 128), dtype=jnp.float32)
    rw_hbm = tile_rw_f32.astype(jnp.float32)[:, :, None] + jnp.zeros((1, 1, 128), dtype=jnp.float32)

    def _kfn_fused_prefill(
        meta_s,
        h64_ref,
        x_hbm,
        xsc_h,
        rw_h,
        h_gu_h,
        h_gus_h,
        h_dn_h,
        h_dns_h,
        c_gu_h,
        c_gus_h,
        c_dn_h,
        c_dns_h,
        y_hbm,
        # Scratch VMEM
        h_gu_ring,
        h_gus_ring,
        h_dn_ring,
        h_dns_ring,
        c_gu_ring,
        c_gus_ring,
        c_dn_ring,
        c_dns_ring,
        x_buf,
        xsc_buf,
        rw_buf,
        y_buf,
        acc_gu_vmem,
        y_state_s,
        # Semaphores
        h_gu_w_sem,
        h_gu_s_sem,
        h_dn_w_sem,
        h_dn_s_sem,
        c_gu_w_sem,
        c_gu_s_sem,
        c_dn_w_sem,
        c_dn_s_sem,
        x_sem,
        xsc_sem,
        rw_sem,
        yt_sem,
    ):
        tc = pl.program_id(0)
        n_hot_v = meta_s[3 * cap]
        n_tot_v = meta_s[3 * cap + 1]
        ly = meta_s[3 * cap + 2]
        n_cold_v = n_tot_v - n_hot_v
        my_hot = (n_hot_v + jnp.int32(1) - tc) >> jnp.int32(1)
        my_cold = (n_cold_v + jnp.int32(1) - tc) >> jnp.int32(1)
        h64_v = h64_ref[...]

        def _h_eid(st):
            return meta_s[(st << jnp.int32(1)) + tc]

        def _h_t0(st):
            return meta_s[cap + (st << jnp.int32(1)) + tc]

        def _h_cnt(st):
            return meta_s[2 * cap + (st << jnp.int32(1)) + tc]

        def _c_eid(st):
            return meta_s[n_hot_v + (st << jnp.int32(1)) + tc] - jnp.int32(e_hot)

        def _c_t0(st):
            return meta_s[cap + n_hot_v + (st << jnp.int32(1)) + tc]

        def _c_cnt(st):
            return meta_s[2 * cap + n_hot_v + (st << jnp.int32(1)) + tc]

        def _start_h_gu(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(h_gu_h.at[idx], h_gu_ring.at[sl], h_gu_w_sem.at[sl]).start()
            pltpu.make_async_copy(h_gus_h.at[idx], h_gus_ring.at[sl], h_gu_s_sem.at[sl]).start()

        def _wait_h_gu(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(h_gu_h.at[idx], h_gu_ring.at[sl], h_gu_w_sem.at[sl]).wait()
            pltpu.make_async_copy(h_gus_h.at[idx], h_gus_ring.at[sl], h_gu_s_sem.at[sl]).wait()

        def _start_h_dn(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(h_dn_h.at[idx], h_dn_ring.at[sl], h_dn_w_sem.at[sl]).start()
            pltpu.make_async_copy(h_dns_h.at[idx], h_dns_ring.at[sl], h_dn_s_sem.at[sl]).start()

        def _wait_h_dn(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(h_dn_h.at[idx], h_dn_ring.at[sl], h_dn_w_sem.at[sl]).wait()
            pltpu.make_async_copy(h_dns_h.at[idx], h_dns_ring.at[sl], h_dn_s_sem.at[sl]).wait()

        def _start_c_gu(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(c_gu_h.at[idx], c_gu_ring.at[sl], c_gu_w_sem.at[sl]).start()
            pltpu.make_async_copy(c_gus_h.at[idx], c_gus_ring.at[sl], c_gu_s_sem.at[sl]).start()

        def _wait_c_gu(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(c_gu_h.at[idx], c_gu_ring.at[sl], c_gu_w_sem.at[sl]).wait()
            pltpu.make_async_copy(c_gus_h.at[idx], c_gus_ring.at[sl], c_gu_s_sem.at[sl]).wait()

        def _start_c_dn(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(c_dn_h.at[idx], c_dn_ring.at[sl], c_dn_w_sem.at[sl]).start()
            pltpu.make_async_copy(c_dns_h.at[idx], c_dns_ring.at[sl], c_dn_s_sem.at[sl]).start()

        def _wait_c_dn(sl, eid):
            idx = (ly, eid) if is_4d else (eid,)
            pltpu.make_async_copy(c_dn_h.at[idx], c_dn_ring.at[sl], c_dn_w_sem.at[sl]).wait()
            pltpu.make_async_copy(c_dns_h.at[idx], c_dns_ring.at[sl], c_dn_s_sem.at[sl]).wait()

        def _start_xt(buf, ti):
            pltpu.make_async_copy(x_hbm.at[ti], x_buf.at[buf], x_sem.at[buf]).start()
            pltpu.make_async_copy(xsc_h.at[ti], xsc_buf.at[buf], xsc_sem.at[buf]).start()
            pltpu.make_async_copy(rw_h.at[ti], rw_buf.at[buf], rw_sem.at[buf]).start()

        def _wait_xt(buf, ti):
            pltpu.make_async_copy(x_hbm.at[ti], x_buf.at[buf], x_sem.at[buf]).wait()
            pltpu.make_async_copy(xsc_h.at[ti], xsc_buf.at[buf], xsc_sem.at[buf]).wait()
            pltpu.make_async_copy(rw_h.at[ti], rw_buf.at[buf], rw_sem.at[buf]).wait()

        def _start_yt(buf, ti):
            pltpu.make_async_copy(y_buf.at[buf], y_hbm.at[ti], yt_sem.at[buf]).start()

        def _wait_yt(buf, ti):
            pltpu.make_async_copy(y_buf.at[buf], y_hbm.at[ti], yt_sem.at[buf]).wait()

        # Pre-kick first 3 hot experts (or first 3 cold experts if no hot experts)
        @pl.when(my_hot > jnp.int32(0))
        def _pref_h_init():
            for p_i in range(n_h_slots):

                @pl.when(jnp.int32(p_i) < my_hot)
                def _ph(p_i=p_i):
                    e0 = _h_eid(jnp.int32(p_i))
                    _start_h_gu(jnp.int32(p_i), e0)
                    _start_h_dn(jnp.int32(p_i), e0)

        @pl.when((my_hot == jnp.int32(0)) & (my_cold > jnp.int32(0)))
        def _pref_c_init():
            for p_i in range(n_c_slots):

                @pl.when(jnp.int32(p_i) < my_cold)
                def _pc(p_i=p_i):
                    e0 = _c_eid(jnp.int32(p_i))
                    _start_c_gu(jnp.int32(p_i), e0)
                    _start_c_dn(jnp.int32(p_i), e0)

        y_state_s[0] = jnp.int32(-1)
        y_state_s[1] = jnp.int32(0)

        # Phase A: Hot W4 experts (3-slot weight ring!)
        @pl.when(my_hot > jnp.int32(0))
        def _run_hot_phase():
            def _h_step(st, carry):
                sl, y_prev_ti, y_prev_buf = carry
                eid = _h_eid(st)
                t0 = _h_t0(st)
                cnt = _h_cnt(st)

                _start_xt(jnp.int32(0), t0)
                _wait_h_gu(sl, eid)

                # Zero-bubble handoff: prefetch cold[0..n_c_slots-1] while computing last hot expert!
                @pl.when((st + jnp.int32(1) == my_hot) & (my_cold > jnp.int32(0)))
                def _pref_cold_early():
                    for p_i in range(n_c_slots):

                        @pl.when(jnp.int32(p_i) < my_cold)
                        def _pc_e(p_i=p_i):
                            ec = _c_eid(jnp.int32(p_i))
                            _start_c_gu(jnp.int32(p_i), ec)
                            _start_c_dn(jnp.int32(p_i), ec)

                def _h_tile(ti_off, t_carry):
                    cur_xbuf, yp_ti, yp_buf, dn_waited = t_carry
                    ti = t0 + ti_off
                    nxt_xbuf = jnp.int32(1) - cur_xbuf

                    @pl.when(ti_off + jnp.int32(1) < cnt)
                    def _px():
                        _start_xt(nxt_xbuf, ti + jnp.int32(1))

                    _wait_xt(cur_xbuf, ti)
                    _tp4_accum_gu_w4a8_colsplit_streamed(
                        x_buf.at[cur_xbuf],
                        h_gu_ring.at[sl],
                        h_gus_ring.at[sl],
                        bm=bm,
                        k_dim=k_dim,
                        group_size=group_size_w4,
                        x_gu_slice=x_gu_slice_w4,
                        gu_col_chunks=gu_col_chunks,
                        acc_gu_vmem=acc_gu_vmem,
                    )
                    row_xsc = xsc_buf.at[cur_xbuf][:, 0:1]
                    row_rw = rw_buf.at[cur_xbuf][:, 0:1]
                    hf = _tp4_situ_from_packed_gu_vmem(
                        acc_gu_vmem,
                        row_xsc,
                        bm=bm,
                        main_cols=main_cols,
                        tail_cols=tail_cols,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                    )
                    hi8, hsc = _tp4_quantize_vmem_i8(hf)
                    srw = hsc * row_rw

                    @pl.when(dn_waited == jnp.int32(0))
                    def _wdn():
                        _wait_h_dn(sl, eid)

                    cur_ybuf = jnp.int32(1) - yp_buf
                    for sub in range(n_dn_sub_w4):
                        c0 = sub * dn_sub_w4
                        dc = _tp4_accum_dn_w4a8_chunk(
                            hi8,
                            h_dn_ring.at[sl],
                            h_dns_ring.at[sl],
                            bm=bm,
                            col_start=c0,
                            col_width=dn_sub_w4,
                            n_groups_i=n_groups_i_w4,
                            group_size=group_size_w4,
                        )
                        y_buf.at[cur_ybuf][:, pl.ds(c0, dn_sub_w4)] = (dc * srw).astype(jnp.bfloat16)

                    @pl.when(yp_ti >= jnp.int32(0))
                    def _wyp():
                        _wait_yt(yp_buf, yp_ti)

                    _start_yt(cur_ybuf, ti)
                    return (nxt_xbuf, ti, cur_ybuf, jnp.int32(1))

                _, y_prev_ti, y_prev_buf, _ = jax.lax.fori_loop(
                    jnp.int32(0), cnt, _h_tile, (jnp.int32(0), y_prev_ti, y_prev_buf, jnp.int32(0))
                )

                @pl.when(st + jnp.int32(n_h_slots) < my_hot)
                def _pref_h_nxt():
                    e_nxt = _h_eid(st + jnp.int32(n_h_slots))
                    _start_h_gu(sl, e_nxt)
                    _start_h_dn(sl, e_nxt)

                next_sl = jnp.where(sl == jnp.int32(n_h_slots - 1), jnp.int32(0), sl + jnp.int32(1))
                return (next_sl, y_prev_ti, y_prev_buf)

            _, out_ti, out_buf = jax.lax.fori_loop(
                jnp.int32(0), my_hot, _h_step, (jnp.int32(0), y_state_s[0], y_state_s[1])
            )
            y_state_s[0] = out_ti
            y_state_s[1] = out_buf

        # Phase B: Cold Odd-INT4 experts
        @pl.when(my_cold > jnp.int32(0))
        def _run_cold_phase():
            def _c_step(st, carry):
                sl, yp_ti_in, yp_buf_in = carry
                eid = _c_eid(st)
                t0 = _c_t0(st)
                cnt = _c_cnt(st)

                _start_xt(jnp.int32(0), t0)
                _wait_c_gu(sl, eid)

                def _c_tile(ti_off, t_carry):
                    cur_xbuf, yp_ti, yp_buf, dn_waited = t_carry
                    ti = t0 + ti_off
                    nxt_xbuf = jnp.int32(1) - cur_xbuf

                    @pl.when(ti_off + jnp.int32(1) < cnt)
                    def _px():
                        _start_xt(nxt_xbuf, ti + jnp.int32(1))

                    _wait_xt(cur_xbuf, ti)
                    _tp4_accum_gu_odd4_colsplit_streamed(
                        x_buf.at[cur_xbuf],
                        c_gu_ring.at[sl],
                        c_gus_ring.at[sl],
                        bm=bm,
                        k_dim=k_dim,
                        gu_col_chunks=gu_col_chunks,
                        is_x_reg=False,
                        cold_gu_group_size=cold_gu_group_size,
                        acc_gu_vmem=acc_gu_vmem,
                    )
                    row_xsc = xsc_buf.at[cur_xbuf][:, 0:1]
                    row_rw = rw_buf.at[cur_xbuf][:, 0:1]
                    hf = _tp4_situ_from_packed_gu_vmem(
                        acc_gu_vmem,
                        row_xsc,
                        bm=bm,
                        main_cols=main_cols,
                        tail_cols=tail_cols,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                    )
                    hf_rot = _vmem_block_fwht_64_bf16(hf, h64_v, n_groups_i=n_groups_i_w3)
                    hi8, hsc = _tp4_quantize_vmem_i8(hf_rot)
                    srw = hsc * row_rw

                    @pl.when(dn_waited == jnp.int32(0))
                    def _wdn():
                        _wait_c_dn(sl, eid)

                    cur_ybuf = jnp.int32(1) - yp_buf
                    for b512 in range(n_dn_blk512):
                        c0 = b512 * 512
                        dc = _tp4_accum_dn_odd4_chunk512(
                            hi8,
                            c_dn_ring.at[sl],
                            c_dns_ring.at[sl],
                            bm=bm,
                            block512_start=b512,
                            n_groups_i=n_groups_i_w3,
                        )
                        y_buf.at[cur_ybuf][:, pl.ds(c0, 512)] = (dc * srw).astype(jnp.bfloat16)

                    @pl.when(yp_ti >= jnp.int32(0))
                    def _wyp():
                        _wait_yt(yp_buf, yp_ti)

                    _start_yt(cur_ybuf, ti)
                    return (nxt_xbuf, ti, cur_ybuf, jnp.int32(1))

                _, yp_ti_out, yp_buf_out, _ = jax.lax.fori_loop(
                    jnp.int32(0), cnt, _c_tile, (jnp.int32(0), yp_ti_in, yp_buf_in, jnp.int32(0))
                )

                @pl.when(st + jnp.int32(n_c_slots) < my_cold)
                def _pref_c_nxt():
                    e_nxt = _c_eid(st + jnp.int32(n_c_slots))
                    _start_c_gu(sl, e_nxt)
                    _start_c_dn(sl, e_nxt)

                next_sl = jnp.where(sl == jnp.int32(n_c_slots - 1), jnp.int32(0), sl + jnp.int32(1))
                return (next_sl, yp_ti_out, yp_buf_out)

            _, out_ti, out_buf = jax.lax.fori_loop(
                jnp.int32(0), my_cold, _c_step, (jnp.int32(0), y_state_s[0], y_state_s[1])
            )
            y_state_s[0] = out_ti
            y_state_s[1] = out_buf

        last_ti = y_state_s[0]
        last_buf = y_state_s[1]

        @pl.when(last_ti >= jnp.int32(0))
        def _wlast():
            _wait_yt(last_buf, last_ti)

    cparams_kw: dict[str, Any] = {
        "dimension_semantics": ("parallel",),
        "disable_bounds_checks": (not is_interp),
        "disable_semaphore_checks": (not is_interp),
    }
    if not is_interp:
        cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

    est_rows_pf = n_tok * k_top
    avg_exp_bytes_pf = int(
        0.6 * ((k_dim * two_i // 2) + (h_gu_sc_rows * two_i * 2) + (i_loc * d_dim // 2) + (h_dn_sc_rows * d_dim * 2))
        + 0.4 * ((k_gu_u32_rows * two_i * 4) + (c_gu_sc_rows * two_i * 2) + (k_dn_u32_rows * d_dn_u32_cols * 4) + (c_dn_sc_rows * d_dim * 2))
    )
    cost_est_pf = pl.CostEstimate(
        flops=int(2 * est_rows_pf * (k_dim * two_i + i_loc * d_dim)),
        transcendentals=int(3 * est_rows_pf * i_loc),
        bytes_accessed=int(e_tot * avg_exp_bytes_pf + est_rows_pf * (k_dim + d_dim * 2)),
    )

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    with _fused_interpret_mesh_ctx():
        tile_out = pl.pallas_call(
            _kfn_fused_prefill,
            out_shape=jax.ShapeDtypeStruct((eff_max_tiles, bm, d_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(2,),
                in_specs=[
                    pl.BlockSpec((64, 64), lambda tc, *_: (0, 0)),
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                    hbm,
                ],
                out_specs=hbm,
                scratch_shapes=[
                    pltpu.VMEM((n_h_slots, k_dim, two_i), jnp.int4),
                    pltpu.VMEM((n_h_slots, h_gu_sc_rows, two_i), h_gu_sc.dtype),
                    pltpu.VMEM((n_h_slots, i_loc, d_dim), jnp.int4),
                    pltpu.VMEM((n_h_slots, h_dn_sc_rows, d_dim), h_dn_sc.dtype),
                    pltpu.VMEM((n_c_slots, k_gu_u32_rows, two_i), jnp.uint32),
                    pltpu.VMEM((n_c_slots, c_gu_sc_rows, two_i), c_gu_sc.dtype),
                    pltpu.VMEM((n_c_slots, k_dn_u32_rows, d_dn_u32_cols), jnp.uint32),
                    pltpu.VMEM((n_c_slots, c_dn_sc_rows, d_dim), c_dn_sc.dtype),
                    pltpu.VMEM((2, bm, k_dim), jnp.int8),
                    pltpu.VMEM((2, bm, 128), jnp.float32),
                    pltpu.VMEM((2, bm, 128), jnp.float32),
                    pltpu.VMEM((2, bm, d_dim), jnp.bfloat16),
                    pltpu.VMEM((bm, two_i), jnp.float32),
                    pltpu.SMEM((2,), jnp.int32),
                    pltpu.SemaphoreType.DMA((n_h_slots,)),
                    pltpu.SemaphoreType.DMA((n_h_slots,)),
                    pltpu.SemaphoreType.DMA((n_h_slots,)),
                    pltpu.SemaphoreType.DMA((n_h_slots,)),
                    pltpu.SemaphoreType.DMA((n_c_slots,)),
                    pltpu.SemaphoreType.DMA((n_c_slots,)),
                    pltpu.SemaphoreType.DMA((n_c_slots,)),
                    pltpu.SemaphoreType.DMA((n_c_slots,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(**cparams_kw),
            cost_estimate=cost_est_pf,
            interpret=is_interp,
            name="inkling2_v5p_mixed_w3w4_odd4_prefill_fused_tp4",
        )(
            meta,
            h64_bf16,
            tile_x_i8,
            xsc_hbm,
            rw_hbm,
            h_gu_i4,
            h_gu_sc,
            h_dn_i4,
            h_dn_sc,
            c_gu_u32,
            c_gu_sc,
            c_dn_u32,
            c_dn_sc,
        )

    flat_out = tile_out.reshape(eff_max_tiles * bm, d_dim)
    out_f32 = jnp.zeros((n_tok, d_dim), dtype=jnp.float32)
    for k_i in range(k_top):
        v_k = tok_slot_valid[:, k_i : k_i + 1]
        g_k = jnp.where(v_k, flat_out[tok_slot_idx[:, k_i]], jnp.bfloat16(0.0))
        out_f32 = out_f32 + g_k.astype(jnp.float32)
    out_loc = out_f32.astype(jnp.bfloat16)
    if axis_name is not None:
        return jax.lax.psum(out_loc, axis_name=axis_name)
    return out_loc
