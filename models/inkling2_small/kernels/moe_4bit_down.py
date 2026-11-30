"""Pallas TPU v5p kernel: Pipelined HBM3 4-bit MoE Down Projection + Fused Router Scaling.

Designed for 4-chip TPU v5p (`v5p-8`, 95 GiB HBM3/chip, 2,765 GB/s/chip, 128x128 MXU):
  - Handles Inkling 2 Small `ffn_down_exps` (`K = 2304 = 9 * 256`, `N = 4608 = 18 * 256`)
    with zero K padding and exact 4096 B TPU hardware tiles (`q4: 32xbn u32`, `scales: 16xbn bf16`).
  - `PrefetchScalarGridSpec` with grid `(num_slots, num_nt, num_kp)` gives Mosaic automatic
    double-buffered HBM3 -> VMEM DMA pipelining over all 9 K-tiles (`temp = 0 B`).
  - Branchless VPU 4-bit shift+mask unpacks 8 contiguous K-rows per step (1 shift + 1 mask,
    zero LUT gathers, zero hi-bit merge).
  - Fuses per-token `router_weights` scaling directly into the FP32 epilogue on the final
    K-step (zero extra HBM3 pass).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.ref.moe_4bit_down import K_TILE


def _unpack_tile_4bit_vmem(
    q4_32: jax.Array,      # (32, bn) uint32 (4 bands x 8 sublanes; 8 nibbles per u32)
    scales_16: jax.Array,  # (16, bn) bfloat16 (G = 16 -> 2 chunks per scale group)
) -> jax.Array:
    """Branchless VPU unpack of one (256, bn) 4-bit weight tile directly in VMEM."""
    bn = scales_16.shape[1]
    chunks = []
    for band in range(4):
        q_band = q4_32[band * 8 : (band + 1) * 8, :]  # (8, bn) uint32
        for g_in_band in range(4):
            g = band * 4 + g_in_band
            scale_g = jnp.broadcast_to(scales_16[g : g + 1, :], (8, bn))
            for sub in range(2):
                j = g_in_band * 2 + sub
                q_u = (q_band >> jnp.uint32(4 * j)) & jnp.uint32(0xF)
                q_s = q_u.astype(jnp.int32) - jnp.int32(8)
                chunks.append(q_s.astype(jnp.bfloat16) * scale_g)
    return jnp.concatenate(chunks, axis=0)  # (256, bn) bfloat16


def _moe_4bit_down_kernel(
    expert_ids_smem,
    router_w_smem,
    x_ref,          # (M, 256) bf16
    q4_ref,         # (32, bn) u32
    sc_ref,         # (16, bn) bf16
    out_ref,        # (M, bn) bf16
    acc_ref,        # VMEM scratch (M, bn) f32
    *,
    num_kp: int,
    m_rows: int,
    has_router_weights: bool,
):
    del expert_ids_smem  # consumed by index_map in SMEM
    s = pl.program_id(0)
    kp = pl.program_id(2)

    x_tile = x_ref[...]   # (M, 256) bf16
    w_tile = _unpack_tile_4bit_vmem(q4_ref[...], sc_ref[...])  # (256, bn) bf16
    d_out = jnp.dot(x_tile, w_tile, preferred_element_type=jnp.float32)

    # Avoid zero-init materialization on kp == 0
    acc = jnp.where(kp == 0, d_out, acc_ref[...] + d_out)
    acc_ref[...] = acc

    @pl.when(kp == num_kp - 1)
    def _epilogue():
        if has_router_weights:
            rw_col = jnp.concatenate(
                [jnp.broadcast_to(router_w_smem[s, mi], (1, 1)) for mi in range(m_rows)],
                axis=0,
            )  # (M, 1) f32 — avoids tpu.reshape
            out_ref[...] = (acc * rw_col).astype(jnp.bfloat16)
        else:
            out_ref[...] = acc.astype(jnp.bfloat16)


def moe_4bit_down_pallas(
    x: jax.Array,                             # (num_slots, M, K) bfloat16
    down_q4: jax.Array,                       # (E, K // 256, 32, N) uint32
    down_scales: jax.Array,                   # (E, K // 256, 16, N) bfloat16
    expert_ids: jax.Array,                    # (num_slots,) int32
    router_weights: jax.Array | None = None,  # (num_slots, M) float32/bfloat16
    *,
    bn: int = 256,
) -> jax.Array:
    """Launch double-buffered Pallas TPU v5p kernel for 4-bit MoE Down + fused router scaling."""
    num_slots, m, k = x.shape
    n = down_scales.shape[-1]
    if k % K_TILE != 0:
        raise ValueError(f"K={k} must be a multiple of {K_TILE}")
    if m % 16 != 0:
        raise ValueError(f"M={m} must be a multiple of 16 for bf16 TPU tiling")
    if n % bn != 0 or bn % 128 != 0:
        raise ValueError(f"N={n} must be divisible by bn={bn} (multiple of 128)")

    num_kp = k // K_TILE
    num_nt = n // bn
    has_router_weights = router_weights is not None
    rw_f32 = (
        router_weights.astype(jnp.float32)
        if has_router_weights
        else jnp.ones((num_slots, m), dtype=jnp.float32)
    )

    def _w_index(s, nt, kp, expert_ids_smem, _rw_smem):
        return (expert_ids_smem[s], kp, 0, nt)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(num_slots, num_nt, num_kp),
        in_specs=[
            pl.BlockSpec((None, m, K_TILE), lambda s, nt, kp, *_: (s, 0, kp)),
            pl.BlockSpec((None, None, 32, bn), _w_index),
            pl.BlockSpec((None, None, 16, bn), _w_index),
        ],
        out_specs=pl.BlockSpec((None, m, bn), lambda s, nt, kp, *_: (s, 0, nt)),
        scratch_shapes=[
            pltpu.VMEM((m, bn), jnp.float32),
        ],
    )

    kernel_fn = functools.partial(
        _moe_4bit_down_kernel,
        num_kp=num_kp,
        m_rows=m,
        has_router_weights=has_router_weights,
    )

    return pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((num_slots, m, n), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
        ),
        name="inkling2_v5p_moe_4bit_down",
    )(
        expert_ids.astype(jnp.int32),
        rw_f32,
        x,
        down_q4,
        down_scales,
    )
