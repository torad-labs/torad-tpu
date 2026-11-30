"""Pallas TPU v5p kernel: Pipelined HBM3 3-bit MoE Gate+Up + Fused Softcapped SiTU.

Designed for 4-chip TPU v5p (`v5p-8`, 95 GiB HBM3/chip, 2,765 GB/s/chip, 128x128 MXU):
  - All 96 experts/chip/layer live permanently in HBM3 (zero host offload needed).
  - `PrefetchScalarGridSpec` with grid `(num_slots, num_nt, num_kp)` gives Mosaic automatic
    double-buffered HBM3 -> VMEM DMA pipelining over 512-row K super-tiles.
  - Every tile (`lo2`: 32xbn u32, `hi1`: 16xbn u32, `scales`: 16xbn bf16) aligns strictly to
    TPU's 4096-byte hardware tile boundary.
  - Branchless VPU shift+mask unpacks 8 contiguous K-rows per step (zero LUT gathers).
  - Fused Inkling 2 Softcapped SiTU writes directly to `out_ref` on the last K-step
    (zero HBM round-trip for unactivated gate/up intermediates).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.ref.moe_3bit_gate_up_situ import K_SUB_TILE, K_SUPER_TILE
from models.inkling2_small.spec import MLP_GATE_SOFTCAP, MLP_UP_SOFTCAP


def _unpack_group_3bit_vmem(
    lo_a: jax.Array,       # (8, bn) uint32 (p = 0..15)
    lo_b: jax.Array,       # (8, bn) uint32 (p = 16..31)
    hi1_8: jax.Array,      # (8, bn) uint32
    g: int,
) -> jax.Array:
    """Branchless VPU unpack of one (32, bn) unscaled signed 3-bit K-group in VMEM."""
    chunks = []
    for sub in range(4):
        p = g * 4 + sub
        if p < 16:
            lo = (lo_a >> jnp.uint32(2 * p)) & jnp.uint32(3)
        else:
            lo = (lo_b >> jnp.uint32(2 * (p - 16))) & jnp.uint32(3)
        hi = (hi1_8 >> jnp.uint32(p)) & jnp.uint32(1)
        q_signed = (lo | (hi << jnp.uint32(2))).astype(jnp.int32) - jnp.int32(4)
        chunks.append(q_signed.astype(jnp.bfloat16))
    return jnp.concatenate(chunks, axis=0)  # (32, bn) bfloat16


def _dot_subtile_3bit_vmem(
    x_sub: jax.Array,      # (M, 256) bfloat16
    lo2_16: jax.Array,     # (16, bn) uint32 (rows 0:8 -> p=0..15, rows 8:16 -> p=16..31)
    hi1_8: jax.Array,      # (8, bn) uint32
    scales_8: jax.Array,   # (8, bn) bfloat16
) -> jax.Array:
    """Unpack and dot one (256, bn) 3-bit subtile with post-dot FP32 K-group scaling."""
    lo_a = lo2_16[:8, :]
    lo_b = lo2_16[8:, :]
    acc = None
    for g in range(8):
        q_g = _unpack_group_3bit_vmem(lo_a, lo_b, hi1_8, g)   # (32, bn) bfloat16
        x_g = x_sub[:, g * 32 : (g + 1) * 32]                 # (M, 32) bfloat16
        scale_g = scales_8[g : g + 1, :].astype(jnp.float32)  # (1, bn) float32
        partial = jnp.dot(x_g, q_g, preferred_element_type=jnp.float32) * scale_g
        acc = partial if acc is None else (acc + partial)
    return acc


def _unpack_subtile_3bit_vmem(
    lo2_16: jax.Array,     # (16, bn) uint32 (rows 0:8 -> p=0..15, rows 8:16 -> p=16..31)
    hi1_8: jax.Array,      # (8, bn) uint32
    scales_8: jax.Array,   # (8, bn) bfloat16
) -> jax.Array:
    """Branchless VPU unpack of one (256, bn) 3-bit weight tile directly in VMEM."""
    lo_a = lo2_16[:8, :]
    lo_b = lo2_16[8:, :]
    bn = scales_8.shape[1]
    chunks = []
    for g in range(8):
        scale_g = jnp.broadcast_to(scales_8[g : g + 1, :], (8, bn))
        for sub in range(4):
            p = g * 4 + sub
            if p < 16:
                lo = (lo_a >> jnp.uint32(2 * p)) & jnp.uint32(3)
            else:
                lo = (lo_b >> jnp.uint32(2 * (p - 16))) & jnp.uint32(3)
            hi = (hi1_8 >> jnp.uint32(p)) & jnp.uint32(1)
            q_signed = (lo | (hi << jnp.uint32(2))).astype(jnp.int32) - jnp.int32(4)
            chunks.append(q_signed.astype(jnp.bfloat16) * scale_g)
    return jnp.concatenate(chunks, axis=0)  # (256, bn) bfloat16


def _moe_3bit_gate_up_situ_kernel(
    expert_ids_smem,
    x_ref,          # (M, 512) bf16
    g_lo2_ref,      # (32, bn) u32
    g_hi1_ref,      # (16, bn) u32
    g_sc_ref,       # (16, bn) bf16
    u_lo2_ref,      # (32, bn) u32
    u_hi1_ref,      # (16, bn) u32
    u_sc_ref,       # (16, bn) bf16
    out_ref,        # (M, bn) bf16
    acc_g_ref,      # VMEM scratch (M, bn) f32
    acc_u_ref,      # VMEM scratch (M, bn) f32
    *,
    num_kp: int,
    gate_cap: float,
    up_cap: float,
):
    del expert_ids_smem  # consumed by index_map in SMEM
    kp = pl.program_id(2)

    x_tile = x_ref[...]  # (M, 512) bf16
    x0 = x_tile[:, :K_SUB_TILE]
    x1 = x_tile[:, K_SUB_TILE:]

    g_lo2 = g_lo2_ref[...]
    g_hi1 = g_hi1_ref[...]
    g_sc = g_sc_ref[...]
    u_lo2 = u_lo2_ref[...]
    u_hi1 = u_hi1_ref[...]
    u_sc = u_sc_ref[...]

    dg = _dot_subtile_3bit_vmem(
        x0, g_lo2[:16, :], g_hi1[:8, :], g_sc[:8, :]
    ) + _dot_subtile_3bit_vmem(
        x1, g_lo2[16:, :], g_hi1[8:, :], g_sc[8:, :]
    )

    du = _dot_subtile_3bit_vmem(
        x0, u_lo2[:16, :], u_hi1[:8, :], u_sc[:8, :]
    ) + _dot_subtile_3bit_vmem(
        x1, u_lo2[16:, :], u_hi1[8:, :], u_sc[8:, :]
    )

    # Avoid zero-init materialization on kp == 0 (rule P-7)
    acc_g = jnp.where(kp == 0, dg, acc_g_ref[...] + dg)
    acc_u = jnp.where(kp == 0, du, acc_u_ref[...] + du)
    acc_g_ref[...] = acc_g
    acc_u_ref[...] = acc_u

    # Fused Inkling 2 Softcapped SiTU written directly to out_ref on the final K step
    @pl.when(kp == num_kp - 1)
    def _epilogue():
        sig = jax.nn.sigmoid(acc_g)
        g_cap = gate_cap * jnp.tanh(acc_g / gate_cap)
        u_cap = up_cap * jnp.tanh(acc_u / up_cap)
        out_ref[...] = ((g_cap * sig) * u_cap).astype(jnp.bfloat16)


def moe_3bit_gate_up_situ_pallas(
    x: jax.Array,             # (num_slots, M, K) bfloat16
    gate_lo2: jax.Array,      # (E, K // 512, 32, N) uint32
    gate_hi1: jax.Array,      # (E, K // 512, 16, N) uint32
    gate_scales: jax.Array,   # (E, K // 512, 16, N) bfloat16
    up_lo2: jax.Array,        # (E, K // 512, 32, N) uint32
    up_hi1: jax.Array,        # (E, K // 512, 16, N) uint32
    up_scales: jax.Array,     # (E, K // 512, 16, N) bfloat16
    expert_ids: jax.Array,    # (num_slots,) int32
    *,
    bn: int = 256,
    gate_cap: float = MLP_GATE_SOFTCAP,
    up_cap: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Launch double-buffered Pallas TPU v5p kernel for 3-bit MoE Gate+Up + Softcapped SiTU."""
    num_slots, m, k = x.shape
    n = gate_scales.shape[-1]
    if k % K_SUPER_TILE != 0:
        raise ValueError(f"K={k} must be a multiple of {K_SUPER_TILE}")
    if m % 16 != 0:
        raise ValueError(f"M={m} must be a multiple of 16 for bf16 TPU tiling")
    if n % bn != 0 or bn % 128 != 0:
        raise ValueError(f"N={n} must be divisible by bn={bn} (multiple of 128)")

    num_kp = k // K_SUPER_TILE
    num_nt = n // bn

    def _w_index(s, nt, kp, expert_ids_smem):
        return (expert_ids_smem[s], kp, 0, nt)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(num_slots, num_nt, num_kp),
        in_specs=[
            pl.BlockSpec((None, m, K_SUPER_TILE), lambda s, nt, kp, _: (s, 0, kp)),
            pl.BlockSpec((None, None, 32, bn), _w_index),
            pl.BlockSpec((None, None, 16, bn), _w_index),
            pl.BlockSpec((None, None, 16, bn), _w_index),
            pl.BlockSpec((None, None, 32, bn), _w_index),
            pl.BlockSpec((None, None, 16, bn), _w_index),
            pl.BlockSpec((None, None, 16, bn), _w_index),
        ],
        out_specs=pl.BlockSpec((None, m, bn), lambda s, nt, kp, _: (s, 0, nt)),
        scratch_shapes=[
            pltpu.VMEM((m, bn), jnp.float32),
            pltpu.VMEM((m, bn), jnp.float32),
        ],
    )

    kernel_fn = functools.partial(
        _moe_3bit_gate_up_situ_kernel,
        num_kp=num_kp,
        gate_cap=gate_cap,
        up_cap=up_cap,
    )

    return pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((num_slots, m, n), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
        ),
        name="inkling2_v5p_moe_3bit_gate_up_situ",
    )(
        expert_ids,
        x,
        gate_lo2, gate_hi1, gate_scales,
        up_lo2, up_hi1, up_scales,
    )
