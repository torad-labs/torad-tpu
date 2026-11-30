"""Pallas TPU v5p kernels: Ragged / Narrow-Tile Verify-8 MoE Expert Banks (`GGML_OP_MOE_EXPERT_BANKS` port).

Ported from `torad-llama.cpp` commits `d145c6940` & `ba657ab32` natively to 4-chip Cloud TPU `v5p-8`
(EP=4: 96 local experts/chip/layer, `D = 4608`, `I = 2304`, 3.50-bpw 3-bit Gate+Up + Softcapped SiTU,
4.50-bpw `G=32` 4-bit Down + fused FP32 router weights).

Why Ragged Micro-Tile Expert Banks matter for DSpark `verify-8` (`T = 8..256` tokens):
  - Under DSpark depth 7 (`verify-8`) at `B = 16..32` (`T = 128..256` tokens), each token activates
    `top_k = 8` of 384 experts -> each EP=4 chip receives `256..512` token-expert pairs distributed
    unevenly across local experts (Zipfian skew: many empty experts, many 1..4-token singletons,
    and a handful of hot experts with `> 16` tokens).
  - Padding every expert to a dense batch `M = ceil(T / 16) * 16` wastes up to `8x..16x` MXU compute,
    while running empty experts wastes 15.27 MB of HBM3 weight reads per empty expert.
  - This module implements:
      1. `pack_ragged_expert_banks`: 100% static-shape, XLA-friendly pure-JAX dispatcher that filters
         local EP shard experts, groups tokens by expert, and packs them into `max_tiles` fixed-size
         micro-tiles of `tile_m = 16` rows (exact `(16, 128)` bf16 TPU tile alignment). Empty experts
         emit ZERO tiles; singletons emit 1 tile with zero-padded trailing rows; hot experts (`> 16`
         tokens) cleanly spill into multiple `tile_m`-row tiles.
      2. `moe_ragged_3bit_gate_up_situ_pallas`: Pallas TPU `v5p` kernel with `grid = (max_tiles, num_nt)`
         and double-buffered `pltpu.make_async_copy` gated completely inside
         `@pl.when(tile_active_smem[t] != 0)`. Inactive trailing padding tiles execute **ZERO HBM3 DMAs
         and ZERO MXU/VPU ops**, writing deterministic zeros to `out_ref` (`temp = 0 B` on `v5p` AOT!).
      3. `moe_ragged_4bit_down_g32_pallas`: Same zero-DMA-skip double-buffered ragged Pallas kernel for
         exact 4.50-bpw `G=32` Down (`q4` + packed `scales_u32` unpacked via 32-bit shifts/bitcasts) +
         fused FP32 `tile_router_weights` epilogue (`temp = 0 B` with 1D flat `rw` or `rw=None`!).
      4. `moe_ragged_verify_ep4_pallas` & `moe_ragged_verify_ep4_ref`: Full end-to-end EP=4 verify-8
         MoE pipeline (`pack -> 3-bit gate+up+SiTU -> 4.5-bit down+rw -> FP32 scatter-add -> optional
         INT8 ICI all-reduce wire`).
      5. `v5p8_vs_rtx_pro_6000_roofline_report`: Quantitative 4x TPU `v5p-8` vs 4x RTX PRO 6000 PCIe
         roofline comparison incorporating real routing locality (`102/147 = 0.694x`), INT8 ICI wire,
         ragged zero-DMA micro-tile banks, and DSpark Claude Code acceptance (`E[k] = 4.5..5.5 / 7`).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from harness.roofline import roofline_report
from models.inkling2_small.kernels.compressed_weights import _unpack_tile_4bit_g32_vmem

DSPARK_BLOCK_SIZE = 8
DSPARK_NUM_LAYERS = 5
from models.inkling2_small.kernels.ici_int8_collective import (
    ici_wire_bandwidth_report,
    int8_all_reduce_wire,
)
from models.inkling2_small.kernels.moe_3bit_gate_up_situ import _unpack_subtile_3bit_vmem
from models.inkling2_small.ref.compressed_weights import (
    G32_GROUPS_PER_TILE,
    K_TILE,
    KV_BYTES_PER_HEAD_TOKEN,
    SCALE_PAIR_BLOCK_N,
    unpack_4bit_g32_tpu_ref,
)
from models.inkling2_small.ref.moe_3bit_gate_up_situ import (
    K_SUB_TILE,
    K_SUPER_TILE,
    softcapped_situ,
    unpack_3bit_tpu_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    EXPERTS_PER_CHIP,
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
    SCONV_KERNEL_SIZE,
    V5P_HBM_GB_S_PER_CHIP,
    V5P_NUM_CHIPS,
    VOCAB_SIZE,
)

# Real routing locality measured in torad-llama.cpp at B=23 (102 real vs 147 uniform i.i.d.)
MEASURED_ROUTING_LOCALITY = 102.0 / 147.0


# ---------------------------------------------------------------------------
# 1. Static-Shape Pure-JAX Ragged Micro-Tile Dispatcher
# ---------------------------------------------------------------------------
class RaggedExpertBanks(NamedTuple):
    """Static-shape micro-tiled EP-local MoE dispatch payload for TPU v5p."""

    tile_x: jax.Array               # (max_tiles, tile_m, K) bfloat16
    tile_expert_ids: jax.Array      # (max_tiles,) int32, clamped to [0..experts_per_chip-1]
    tile_active: jax.Array          # (max_tiles,) int32, 1 = active tile, 0 = inactive padding tile
    tile_token_indices: jax.Array   # (max_tiles, tile_m) int32, destination token row in [0..T-1]
    tile_router_weights: jax.Array  # (max_tiles, tile_m) float32, 0.0 on padded rows & inactive tiles
    num_active_tiles: jax.Array     # () int32, true count of emitted tiles before max_tiles cap
    tile_row_valid: jax.Array       # (max_tiles, tile_m) bool, exact mask of populated token rows


def recommended_max_tiles(
    num_tokens: int,
    *,
    top_k: int = NUM_EXPERTS_PER_TOK,
    experts_per_chip: int = EXPERTS_PER_CHIP,
    tile_m: int = 16,
    exact_lossless: bool = True,
) -> int:
    """Return a clean static XLA bucket `max_tiles` (multiple of 16) for `num_tokens`.

    When `exact_lossless=True`, returns the worst-case upper bound across all possible routing
    patterns so zero token-expert pairs can ever be dropped:
      `upper = min(num_tokens * top_k, experts_per_chip + (num_tokens * top_k) // tile_m)`.
    """
    n_pairs = num_tokens * top_k
    if exact_lossless:
        # Each expert with c_e >= 1 tokens needs ceil(c_e / tile_m) <= 1 + (c_e - 1) // tile_m tiles.
        # Summing over <= experts_per_chip active experts gives <= experts_per_chip + n_pairs // tile_m.
        upper = min(n_pairs, experts_per_chip + (n_pairs // tile_m))
    else:
        # Typical EP=4 balanced share with 1.35x Zipfian headroom
        ep_pairs = max(1, (n_pairs + V5P_NUM_CHIPS - 1) // V5P_NUM_CHIPS)
        upper = min(experts_per_chip + (ep_pairs // tile_m), int(math.ceil(ep_pairs * 1.35)))
    return max(16, ((upper + 15) // 16) * 16)


def pack_ragged_expert_banks(
    x_bf16: jax.Array,             # (T, K) bfloat16
    topk_ids: jax.Array,           # (T, top_k) int32 (global expert IDs)
    topk_weights: jax.Array,       # (T, top_k) float32/bfloat16
    *,
    ep_rank: int | jax.Array,
    experts_per_chip: int = EXPERTS_PER_CHIP,
    max_tiles: int,
    tile_m: int = 16,
) -> RaggedExpertBanks:
    """Pack EP-local token-expert assignments into static `(max_tiles, tile_m, K)` micro-tiles.

    100% static-shape and XLA/JIT-friendly (works with tracer `ep_rank = jax.lax.axis_index(...)`):
      - Filters global `topk_ids` to `[ep_rank * experts_per_chip .. (ep_rank + 1) * experts_per_chip)`.
      - Empty local experts emit ZERO tiles.
      - Singleton / light experts (`1..tile_m` tokens) occupy 1 tile with zeroed trailing rows.
      - Hot experts (`> tile_m` tokens) cleanly spill into `ceil(count / tile_m)` consecutive tiles.
      - Trailing slots `[num_active_tiles .. max_tiles - 1]` have `tile_active = 0`, safe clamped
        `tile_expert_ids = 0`, `tile_router_weights = 0.0`, and `tile_x = 0.0`.
    """
    if x_bf16.ndim != 2:
        raise ValueError(f"Expected 2D x_bf16 (T, K), got shape {x_bf16.shape}")
    if topk_ids.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError(
            f"Expected 2D topk_ids and topk_weights (T, top_k), "
            f"got {topk_ids.shape} and {topk_weights.shape}"
        )
    num_tokens, k_dim = x_bf16.shape
    if topk_ids.shape != topk_weights.shape or topk_ids.shape[0] != num_tokens:
        raise ValueError(
            f"Shape mismatch: x={x_bf16.shape}, topk_ids={topk_ids.shape}, topk_weights={topk_weights.shape}"
        )
    if experts_per_chip <= 0:
        raise ValueError(f"experts_per_chip must be positive, got {experts_per_chip}")
    if max_tiles <= 0:
        raise ValueError(f"max_tiles must be positive, got {max_tiles}")
    if tile_m <= 0 or tile_m % 16 != 0:
        raise ValueError(f"tile_m={tile_m} must be a positive multiple of 16 for bf16 TPU tiling")

    top_k = topk_ids.shape[1]
    n_pairs = num_tokens * top_k
    x_in = x_bf16 if x_bf16.dtype == jnp.bfloat16 else x_bf16.astype(jnp.bfloat16)

    # 1. Flatten all (token, slot) assignments without jnp.repeat / take_along_axis
    tok_ids_2d = jnp.broadcast_to(
        jnp.arange(num_tokens, dtype=jnp.int32)[:, None], (num_tokens, top_k)
    )
    flat_tok = tok_ids_2d.reshape(-1)                           # (N_pairs,) int32
    flat_gid = topk_ids.astype(jnp.int32).reshape(-1)           # (N_pairs,) int32
    flat_w = topk_weights.astype(jnp.float32).reshape(-1)       # (N_pairs,) f32

    # 2. Filter to local EP shard [ep_start, ep_start + E_loc)
    e_loc = experts_per_chip
    ep_start = jnp.asarray(ep_rank, dtype=jnp.int32) * jnp.int32(e_loc)
    in_local = (flat_gid >= ep_start) & (flat_gid < ep_start + jnp.int32(e_loc))
    # Sentinel E_loc for non-local entries sorts strictly after all valid local experts [0..E_loc-1]
    local_eid = jnp.where(in_local, flat_gid - ep_start, jnp.int32(e_loc))

    # 3. Per-expert token counts and micro-tile prefix sums
    counts_ext = jnp.zeros((e_loc + 1,), dtype=jnp.int32).at[local_eid].add(
        in_local.astype(jnp.int32)
    )
    counts = counts_ext[:e_loc]                                 # (E_loc,) int32
    tiles_per_expert = (counts + jnp.int32(tile_m - 1)) // jnp.int32(tile_m)
    tile_ends = jnp.cumsum(tiles_per_expert)                    # (E_loc,) int32
    tile_starts = tile_ends - tiles_per_expert                  # (E_loc,) int32
    num_active_tiles = tile_ends[-1]                            # () int32

    # 4. Map each output tile index t in 0..max_tiles-1 to owning local expert & active bit
    t_idx = jnp.arange(max_tiles, dtype=jnp.int32)
    tile_active_bool = t_idx < num_active_tiles
    tile_active = tile_active_bool.astype(jnp.int32)
    raw_eid = jnp.searchsorted(tile_ends, t_idx, side="right").astype(jnp.int32)
    tile_expert_ids = jnp.where(
        tile_active_bool,
        jnp.minimum(raw_eid, jnp.int32(e_loc - 1)),
        jnp.int32(0),
    )

    # 5. Stable sort pairs by local_eid so every local expert's tokens are contiguous
    order = jnp.argsort(local_eid, stable=True)
    sorted_eid = local_eid[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]
    sorted_valid = in_local[order]

    # Within-expert position -> exact (dst_tile, dst_row)
    pair_starts = jnp.cumsum(counts) - counts                   # (E_loc,) int32
    safe_sorted_eid = jnp.minimum(sorted_eid, jnp.int32(e_loc - 1))
    pos_in_expert = jnp.arange(n_pairs, dtype=jnp.int32) - pair_starts[safe_sorted_eid]
    dst_tile = tile_starts[safe_sorted_eid] + (pos_in_expert // jnp.int32(tile_m))
    dst_row = pos_in_expert % jnp.int32(tile_m)

    # Guard against max_tiles cap & non-local pairs via a throwaway sentinel slot at total_slots
    total_slots = max_tiles * tile_m
    keep = sorted_valid & (dst_tile < jnp.int32(max_tiles))
    flat_dst = jnp.where(keep, dst_tile * jnp.int32(tile_m) + dst_row, jnp.int32(total_slots))

    tok_buf = jnp.zeros((total_slots + 1,), dtype=jnp.int32).at[flat_dst].set(sorted_tok)
    w_buf = jnp.zeros((total_slots + 1,), dtype=jnp.float32).at[flat_dst].set(sorted_w)
    valid_buf = jnp.zeros((total_slots + 1,), dtype=jnp.bool_).at[flat_dst].set(keep)

    tile_token_indices = tok_buf[:total_slots].reshape(max_tiles, tile_m)
    tile_router_weights = w_buf[:total_slots].reshape(max_tiles, tile_m)
    tile_row_valid = valid_buf[:total_slots].reshape(max_tiles, tile_m)

    # Zero padded rows & inactive tiles cleanly
    tile_router_weights = jnp.where(tile_row_valid, tile_router_weights, jnp.float32(0.0))
    tile_x = jnp.where(
        tile_row_valid[:, :, None],
        x_in[tile_token_indices],
        jnp.bfloat16(0.0),
    )

    return RaggedExpertBanks(
        tile_x=tile_x,
        tile_expert_ids=tile_expert_ids,
        tile_active=tile_active,
        tile_token_indices=tile_token_indices,
        tile_router_weights=tile_router_weights,
        num_active_tiles=num_active_tiles,
        tile_row_valid=tile_row_valid,
    )


# ---------------------------------------------------------------------------
# 2. Zero-DMA-Skip Ragged 3-Bit Gate+Up + Fused Softcapped SiTU (Pallas TPU v5p)
# ---------------------------------------------------------------------------
def _moe_ragged_3bit_gate_up_situ_kernel(
    # SMEM scalar prefetch (2)
    tile_expert_ids_smem,  # (max_tiles,) int32
    tile_active_smem,      # (max_tiles,) int32
    # HBM inputs (7) — zero HBM DMAs executed when tile_active_smem[t] == 0!
    x_hbm,                 # (max_tiles, tile_m, K) bf16
    g_lo2_hbm,             # (E, num_kp, 32, N) u32
    g_hi1_hbm,             # (E, num_kp, 16, N) u32
    g_sc_hbm,              # (E, num_kp, 16, N) bf16
    u_lo2_hbm,             # (E, num_kp, 32, N) u32
    u_hi1_hbm,             # (E, num_kp, 16, N) u32
    u_sc_hbm,              # (E, num_kp, 16, N) bf16
    # VMEM BlockSpec output (1)
    out_ref,               # (tile_m, bn) bf16
    # Scratch double-buffered VMEM + DMA semaphores
    x_vmem,                # (2, tile_m, 512) bf16
    g_lo2_vmem,            # (2, 32, bn) u32
    g_hi1_vmem,            # (2, 16, bn) u32
    g_sc_vmem,             # (2, 16, bn) bf16
    u_lo2_vmem,            # (2, 32, bn) u32
    u_hi1_vmem,            # (2, 16, bn) u32
    u_sc_vmem,             # (2, 16, bn) bf16
    x_sems,                # DMA semaphore (2,)
    glo_sems,              # DMA semaphore (2,)
    ghi_sems,              # DMA semaphore (2,)
    gsc_sems,              # DMA semaphore (2,)
    ulo_sems,              # DMA semaphore (2,)
    uhi_sems,              # DMA semaphore (2,)
    usc_sems,              # DMA semaphore (2,)
    *,
    num_kp: int,
    tile_m: int,
    bn: int,
    gate_cap: float,
    up_cap: float,
):
    t = pl.program_id(0)
    nt = pl.program_id(1)
    is_active = tile_active_smem[t] != jnp.int32(0)
    eid = tile_expert_ids_smem[t]
    n0 = nt * bn

    def _start_k_dma(kp):
        slot = kp & 1
        k0 = kp * K_SUPER_TILE
        pltpu.make_async_copy(
            x_hbm.at[t, :, pl.ds(k0, K_SUPER_TILE)], x_vmem.at[slot], x_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            g_lo2_hbm.at[eid, kp, :, pl.ds(n0, bn)], g_lo2_vmem.at[slot], glo_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            g_hi1_hbm.at[eid, kp, :, pl.ds(n0, bn)], g_hi1_vmem.at[slot], ghi_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            g_sc_hbm.at[eid, kp, :, pl.ds(n0, bn)], g_sc_vmem.at[slot], gsc_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            u_lo2_hbm.at[eid, kp, :, pl.ds(n0, bn)], u_lo2_vmem.at[slot], ulo_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            u_hi1_hbm.at[eid, kp, :, pl.ds(n0, bn)], u_hi1_vmem.at[slot], uhi_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            u_sc_hbm.at[eid, kp, :, pl.ds(n0, bn)], u_sc_vmem.at[slot], usc_sems.at[slot]
        ).start()

    def _wait_k_dma(kp):
        slot = kp & 1
        k0 = kp * K_SUPER_TILE
        pltpu.make_async_copy(
            x_hbm.at[t, :, pl.ds(k0, K_SUPER_TILE)], x_vmem.at[slot], x_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            g_lo2_hbm.at[eid, kp, :, pl.ds(n0, bn)], g_lo2_vmem.at[slot], glo_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            g_hi1_hbm.at[eid, kp, :, pl.ds(n0, bn)], g_hi1_vmem.at[slot], ghi_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            g_sc_hbm.at[eid, kp, :, pl.ds(n0, bn)], g_sc_vmem.at[slot], gsc_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            u_lo2_hbm.at[eid, kp, :, pl.ds(n0, bn)], u_lo2_vmem.at[slot], ulo_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            u_hi1_hbm.at[eid, kp, :, pl.ds(n0, bn)], u_hi1_vmem.at[slot], uhi_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            u_sc_hbm.at[eid, kp, :, pl.ds(n0, bn)], u_sc_vmem.at[slot], usc_sems.at[slot]
        ).wait()

    @pl.when(is_active)
    def _run_active():
        _start_k_dma(jnp.int32(0))

        def k_body(kp, state):
            acc_g, acc_u = state

            @pl.when(kp + 1 < num_kp)
            def _prefetch_next():
                _start_k_dma(kp + 1)

            _wait_k_dma(kp)
            slot = kp & 1
            x_tile = x_vmem[slot]
            x0 = x_tile[:, :K_SUB_TILE]
            x1 = x_tile[:, K_SUB_TILE:]

            g_lo2 = g_lo2_vmem[slot]
            g_hi1 = g_hi1_vmem[slot]
            g_sc = g_sc_vmem[slot]
            u_lo2 = u_lo2_vmem[slot]
            u_hi1 = u_hi1_vmem[slot]
            u_sc = u_sc_vmem[slot]

            w_g0 = _unpack_subtile_3bit_vmem(g_lo2[:16, :], g_hi1[:8, :], g_sc[:8, :])
            w_g1 = _unpack_subtile_3bit_vmem(g_lo2[16:, :], g_hi1[8:, :], g_sc[8:, :])
            dg = jnp.dot(x0, w_g0, preferred_element_type=jnp.float32) + jnp.dot(
                x1, w_g1, preferred_element_type=jnp.float32
            )

            w_u0 = _unpack_subtile_3bit_vmem(u_lo2[:16, :], u_hi1[:8, :], u_sc[:8, :])
            w_u1 = _unpack_subtile_3bit_vmem(u_lo2[16:, :], u_hi1[8:, :], u_sc[8:, :])
            du = jnp.dot(x0, w_u0, preferred_element_type=jnp.float32) + jnp.dot(
                x1, w_u1, preferred_element_type=jnp.float32
            )
            return (acc_g + dg, acc_u + du)

        init_zero = jnp.zeros((tile_m, bn), dtype=jnp.float32)
        acc_g, acc_u = jax.lax.fori_loop(0, num_kp, k_body, (init_zero, init_zero))

        # Fused Inkling 2 Softcapped SiTU (sigmoid on raw gate BEFORE tanh softcap)
        sig = jax.nn.sigmoid(acc_g)
        g_cap = gate_cap * jnp.tanh(acc_g / gate_cap)
        u_cap = up_cap * jnp.tanh(acc_u / up_cap)
        out_ref[...] = ((g_cap * sig) * u_cap).astype(jnp.bfloat16)

    @pl.when(~is_active)
    def _skip_inactive():
        out_ref[...] = jnp.zeros((tile_m, bn), dtype=jnp.bfloat16)


def moe_ragged_3bit_gate_up_situ_pallas(
    tile_x: jax.Array,           # (max_tiles, tile_m, K) bfloat16
    gate_lo2: jax.Array,         # (E, K // 512, 32, N) uint32
    gate_hi1: jax.Array,         # (E, K // 512, 16, N) uint32
    gate_scales: jax.Array,      # (E, K // 512, 16, N) bfloat16
    up_lo2: jax.Array,           # (E, K // 512, 32, N) uint32
    up_hi1: jax.Array,           # (E, K // 512, 16, N) uint32
    up_scales: jax.Array,        # (E, K // 512, 16, N) bfloat16
    tile_expert_ids: jax.Array,  # (max_tiles,) int32
    tile_active: jax.Array,      # (max_tiles,) int32 (1 = active, 0 = skip zero-DMA)
    *,
    bn: int = 256,
    gate_cap: float = MLP_GATE_SOFTCAP,
    up_cap: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Launch zero-DMA-skip double-buffered Pallas TPU v5p ragged 3-bit Gate+Up + Softcapped SiTU."""
    max_tiles, tile_m, k = tile_x.shape
    num_experts, q_kp, _, n = gate_lo2.shape
    if k % K_SUPER_TILE != 0:
        raise ValueError(f"K={k} must be a multiple of {K_SUPER_TILE}")
    if tile_m % 16 != 0:
        raise ValueError(f"tile_m={tile_m} must be a multiple of 16 for bf16 TPU tiling")
    if n % bn != 0 or bn % 128 != 0:
        raise ValueError(f"N={n} must be divisible by bn={bn} (multiple of 128)")
    num_kp = k // K_SUPER_TILE
    if q_kp != num_kp:
        raise ValueError(f"gate_lo2 num_kp={q_kp} != K // {K_SUPER_TILE} ({num_kp})")
    if tile_expert_ids.shape != (max_tiles,) or tile_active.shape != (max_tiles,):
        raise ValueError(
            f"Expected tile_expert_ids and tile_active shape ({max_tiles},), "
            f"got {tile_expert_ids.shape} and {tile_active.shape}"
        )

    num_nt = n // bn
    x_bf16 = tile_x if tile_x.dtype == jnp.bfloat16 else tile_x.astype(jnp.bfloat16)
    eids_i32 = (
        tile_expert_ids if tile_expert_ids.dtype == jnp.int32 else tile_expert_ids.astype(jnp.int32)
    )
    active_i32 = tile_active if tile_active.dtype == jnp.int32 else tile_active.astype(jnp.int32)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(max_tiles, num_nt),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 7,
        out_specs=pl.BlockSpec((None, tile_m, bn), lambda t, nt, *_: (t, 0, nt)),
        scratch_shapes=[
            pltpu.VMEM((2, tile_m, K_SUPER_TILE), jnp.bfloat16),
            pltpu.VMEM((2, 32, bn), jnp.uint32),
            pltpu.VMEM((2, 16, bn), jnp.uint32),
            pltpu.VMEM((2, 16, bn), jnp.bfloat16),
            pltpu.VMEM((2, 32, bn), jnp.uint32),
            pltpu.VMEM((2, 16, bn), jnp.uint32),
            pltpu.VMEM((2, 16, bn), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )

    kernel_fn = functools.partial(
        _moe_ragged_3bit_gate_up_situ_kernel,
        num_kp=num_kp,
        tile_m=tile_m,
        bn=bn,
        gate_cap=gate_cap,
        up_cap=up_cap,
    )

    return pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((max_tiles, tile_m, n), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name="inkling2_v5p_moe_ragged_3bit_gate_up_situ",
    )(
        eids_i32,
        active_i32,
        x_bf16,
        gate_lo2,
        gate_hi1,
        gate_scales,
        up_lo2,
        up_hi1,
        up_scales,
    )


def moe_ragged_3bit_gate_up_situ_ref(
    tile_x: jax.Array,
    gate_lo2: jax.Array,
    gate_hi1: jax.Array,
    gate_scales: jax.Array,
    up_lo2: jax.Array,
    up_hi1: jax.Array,
    up_scales: jax.Array,
    tile_expert_ids: jax.Array,
    tile_active: jax.Array,
    *,
    gate_cap: float = MLP_GATE_SOFTCAP,
    up_cap: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Pure-JAX reference for ragged 3-bit Gate+Up + Softcapped SiTU (zero on inactive tiles)."""
    max_tiles = tile_x.shape[0]
    outputs = []
    for t in range(max_tiles):
        eid = tile_expert_ids[t]
        w_g = unpack_3bit_tpu_ref(gate_lo2[eid], gate_hi1[eid], gate_scales[eid])
        w_u = unpack_3bit_tpu_ref(up_lo2[eid], up_hi1[eid], up_scales[eid])
        g_out = jnp.dot(tile_x[t], w_g, preferred_element_type=jnp.float32)
        u_out = jnp.dot(tile_x[t], w_u, preferred_element_type=jnp.float32)
        situ = softcapped_situ(g_out, u_out, gate_cap=gate_cap, up_cap=up_cap)
        outputs.append(jnp.where(tile_active[t] != jnp.int32(0), situ, jnp.bfloat16(0.0)))
    return jnp.stack(outputs, axis=0)


# ---------------------------------------------------------------------------
# 3. Zero-DMA-Skip Ragged 4.50-bpw G=32 Down + Fused Router Weights (Pallas TPU v5p)
# ---------------------------------------------------------------------------
def _moe_ragged_4bit_down_g32_body(
    tile_expert_ids_smem,  # (max_tiles,) int32
    tile_active_smem,      # (max_tiles,) int32
    rw_flat_smem,          # (max_tiles * tile_m,) f32 or None
    x_hbm,                 # (max_tiles, tile_m, K) bf16
    q4_hbm,                # (E, num_kp, 32, N) u32
    sc_u32_hbm,            # (E, num_kp, 8, N // 2) u32
    out_ref,               # (tile_m, bn) bf16
    x_vmem,                # (2, tile_m, 256) bf16
    q4_vmem,               # (2, 32, bn) u32
    sc_vmem,               # (2, 8, bn // 2) u32
    x_sems,                # DMA semaphore (2,)
    q4_sems,               # DMA semaphore (2,)
    sc_sems,               # DMA semaphore (2,)
    *,
    num_kp: int,
    tile_m: int,
    bn: int,
):
    t = pl.program_id(0)
    nt = pl.program_id(1)
    is_active = tile_active_smem[t] != jnp.int32(0)
    eid = tile_expert_ids_smem[t]
    n0 = nt * bn
    half_bn = bn // 2
    n0_half = nt * half_bn

    def _start_k_dma(kp):
        slot = kp & 1
        k0 = kp * K_TILE
        pltpu.make_async_copy(
            x_hbm.at[t, :, pl.ds(k0, K_TILE)], x_vmem.at[slot], x_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            q4_hbm.at[eid, kp, :, pl.ds(n0, bn)], q4_vmem.at[slot], q4_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            sc_u32_hbm.at[eid, kp, :, pl.ds(n0_half, half_bn)],
            sc_vmem.at[slot],
            sc_sems.at[slot],
        ).start()

    def _wait_k_dma(kp):
        slot = kp & 1
        k0 = kp * K_TILE
        pltpu.make_async_copy(
            x_hbm.at[t, :, pl.ds(k0, K_TILE)], x_vmem.at[slot], x_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            q4_hbm.at[eid, kp, :, pl.ds(n0, bn)], q4_vmem.at[slot], q4_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            sc_u32_hbm.at[eid, kp, :, pl.ds(n0_half, half_bn)],
            sc_vmem.at[slot],
            sc_sems.at[slot],
        ).wait()

    @pl.when(is_active)
    def _run_active():
        _start_k_dma(jnp.int32(0))

        def k_body(kp, acc):
            @pl.when(kp + 1 < num_kp)
            def _prefetch_next():
                _start_k_dma(kp + 1)

            _wait_k_dma(kp)
            slot = kp & 1
            w_tile = _unpack_tile_4bit_g32_vmem(q4_vmem[slot], sc_vmem[slot])
            return acc + jnp.dot(x_vmem[slot], w_tile, preferred_element_type=jnp.float32)

        acc_final = jax.lax.fori_loop(
            0, num_kp, k_body, jnp.zeros((tile_m, bn), dtype=jnp.float32)
        )
        if rw_flat_smem is not None:
            base = t * tile_m
            rw_col = jnp.concatenate(
                [jnp.broadcast_to(rw_flat_smem[base + r], (1, 1)) for r in range(tile_m)],
                axis=0,
            )  # (tile_m, 1) f32 — avoids tpu.reshape
            out_ref[...] = (acc_final * rw_col).astype(jnp.bfloat16)
        else:
            out_ref[...] = acc_final.astype(jnp.bfloat16)

    @pl.when(~is_active)
    def _skip_inactive():
        out_ref[...] = jnp.zeros((tile_m, bn), dtype=jnp.bfloat16)


def _moe_ragged_4bit_down_g32_kernel_rw(
    tile_expert_ids_smem,
    tile_active_smem,
    rw_flat_smem,
    x_hbm,
    q4_hbm,
    sc_u32_hbm,
    out_ref,
    x_vmem,
    q4_vmem,
    sc_vmem,
    x_sems,
    q4_sems,
    sc_sems,
    *,
    num_kp: int,
    tile_m: int,
    bn: int,
):
    _moe_ragged_4bit_down_g32_body(
        tile_expert_ids_smem,
        tile_active_smem,
        rw_flat_smem,
        x_hbm,
        q4_hbm,
        sc_u32_hbm,
        out_ref,
        x_vmem,
        q4_vmem,
        sc_vmem,
        x_sems,
        q4_sems,
        sc_sems,
        num_kp=num_kp,
        tile_m=tile_m,
        bn=bn,
    )


def _moe_ragged_4bit_down_g32_kernel_norw(
    tile_expert_ids_smem,
    tile_active_smem,
    x_hbm,
    q4_hbm,
    sc_u32_hbm,
    out_ref,
    x_vmem,
    q4_vmem,
    sc_vmem,
    x_sems,
    q4_sems,
    sc_sems,
    *,
    num_kp: int,
    tile_m: int,
    bn: int,
):
    _moe_ragged_4bit_down_g32_body(
        tile_expert_ids_smem,
        tile_active_smem,
        None,
        x_hbm,
        q4_hbm,
        sc_u32_hbm,
        out_ref,
        x_vmem,
        q4_vmem,
        sc_vmem,
        x_sems,
        q4_sems,
        sc_sems,
        num_kp=num_kp,
        tile_m=tile_m,
        bn=bn,
    )


def moe_ragged_4bit_down_g32_pallas(
    tile_x: jax.Array,                               # (max_tiles, tile_m, K) bfloat16
    down_q4: jax.Array,                              # (E, K // 256, 32, N) uint32
    down_scales_u32: jax.Array,                      # (E, K // 256, 8, N // 2) uint32
    tile_expert_ids: jax.Array,                      # (max_tiles,) int32
    tile_active: jax.Array,                          # (max_tiles,) int32
    tile_router_weights: jax.Array | None = None,    # (max_tiles * tile_m,) or (max_tiles, tile_m) f32
    *,
    bn: int = 256,
) -> jax.Array:
    """Launch zero-DMA-skip double-buffered Pallas TPU v5p ragged 4.50-bpw G=32 MoE Down kernel.

    Accepts `tile_router_weights` as either:
      - 1D flat `(max_tiles * tile_m,)` `float32`: compiles with exact `temp_bytes == 0` on `v5p`
        (avoids XLA 128-lane padding of 2D `(max_tiles, 16)` in SMEM!).
      - 2D `(max_tiles, tile_m)` `float32`/`bfloat16`: auto-flattened to 1D for compact SMEM.
      - `None`: omits router weight multiply (`temp_bytes == 0`).
    """
    max_tiles, tile_m, k = tile_x.shape
    num_experts, q_kp, q_rows, n = down_q4.shape
    if k % K_TILE != 0:
        raise ValueError(f"K={k} must be a multiple of {K_TILE}")
    if tile_m % 16 != 0:
        raise ValueError(f"tile_m={tile_m} must be a multiple of 16 for bf16 TPU tiling")
    if n % bn != 0 or bn % SCALE_PAIR_BLOCK_N != 0:
        raise ValueError(
            f"N={n} must be divisible by bn={bn} (multiple of {SCALE_PAIR_BLOCK_N} "
            "for exact 4096 B packed u32 scale tiles)"
        )
    num_kp = k // K_TILE
    if q_kp != num_kp or q_rows != 32:
        raise ValueError(
            f"down_q4 shape {down_q4.shape} does not match (E, {num_kp}, 32, {n})"
        )
    expected_sc = (num_experts, num_kp, G32_GROUPS_PER_TILE, n // 2)
    if down_scales_u32.shape != expected_sc:
        raise ValueError(
            f"down_scales_u32 shape {down_scales_u32.shape} != expected {expected_sc}"
        )
    if tile_expert_ids.shape != (max_tiles,) or tile_active.shape != (max_tiles,):
        raise ValueError(
            f"Expected tile_expert_ids and tile_active shape ({max_tiles},), "
            f"got {tile_expert_ids.shape} and {tile_active.shape}"
        )

    num_nt = n // bn
    x_bf16 = tile_x if tile_x.dtype == jnp.bfloat16 else tile_x.astype(jnp.bfloat16)
    eids_i32 = (
        tile_expert_ids if tile_expert_ids.dtype == jnp.int32 else tile_expert_ids.astype(jnp.int32)
    )
    active_i32 = tile_active if tile_active.dtype == jnp.int32 else tile_active.astype(jnp.int32)

    if tile_router_weights is not None:
        if tile_router_weights.shape == (max_tiles * tile_m,):
            rw_flat = (
                tile_router_weights
                if tile_router_weights.dtype == jnp.float32
                else tile_router_weights.astype(jnp.float32)
            )
        elif tile_router_weights.shape == (max_tiles, tile_m):
            rw_flat = tile_router_weights.astype(jnp.float32).reshape(max_tiles * tile_m)
        else:
            raise ValueError(
                f"Expected tile_router_weights shape ({max_tiles}, {tile_m}) or "
                f"({max_tiles * tile_m},), got {tile_router_weights.shape}"
            )
        num_sp = 3
        kernel_fn = functools.partial(
            _moe_ragged_4bit_down_g32_kernel_rw,
            num_kp=num_kp,
            tile_m=tile_m,
            bn=bn,
        )
        call_args = (eids_i32, active_i32, rw_flat, x_bf16, down_q4, down_scales_u32)
    else:
        num_sp = 2
        kernel_fn = functools.partial(
            _moe_ragged_4bit_down_g32_kernel_norw,
            num_kp=num_kp,
            tile_m=tile_m,
            bn=bn,
        )
        call_args = (eids_i32, active_i32, x_bf16, down_q4, down_scales_u32)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=num_sp,
        grid=(max_tiles, num_nt),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
        out_specs=pl.BlockSpec((None, tile_m, bn), lambda t, nt, *_: (t, 0, nt)),
        scratch_shapes=[
            pltpu.VMEM((2, tile_m, K_TILE), jnp.bfloat16),
            pltpu.VMEM((2, 32, bn), jnp.uint32),
            pltpu.VMEM((2, G32_GROUPS_PER_TILE, bn // 2), jnp.uint32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )

    return pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((max_tiles, tile_m, n), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name="inkling2_v5p_moe_ragged_4bit_down_g32",
    )(*call_args)


def moe_ragged_4bit_down_g32_ref(
    tile_x: jax.Array,
    down_q4: jax.Array,
    down_scales_u32: jax.Array,
    tile_expert_ids: jax.Array,
    tile_active: jax.Array,
    tile_router_weights: jax.Array | None = None,
) -> jax.Array:
    """Pure-JAX reference for ragged 4.50-bpw G=32 Down + optional router weights."""
    max_tiles, tile_m, _ = tile_x.shape
    rw_2d = None
    if tile_router_weights is not None:
        rw_2d = tile_router_weights.astype(jnp.float32).reshape(max_tiles, tile_m)
    outputs = []
    for t in range(max_tiles):
        eid = tile_expert_ids[t]
        w_down = unpack_4bit_g32_tpu_ref(down_q4[eid], down_scales_u32[eid])
        out = jnp.dot(tile_x[t], w_down, preferred_element_type=jnp.float32)
        if rw_2d is not None:
            out = out * rw_2d[t, :, None]
        out_bf16 = out.astype(jnp.bfloat16)
        outputs.append(jnp.where(tile_active[t] != jnp.int32(0), out_bf16, jnp.bfloat16(0.0)))
    return jnp.stack(outputs, axis=0)


# ---------------------------------------------------------------------------
# 4. End-to-End Verify-8 EP=4 MoE Pipeline (`pallas`, `ref`, & Dense Unsharded)
# ---------------------------------------------------------------------------
def scatter_add_ragged_expert_banks(
    tile_out: jax.Array,                 # (max_tiles, tile_m, D) bf16
    tile_token_indices: jax.Array,       # (max_tiles, tile_m) int32
    tile_active: jax.Array,              # (max_tiles,) int32
    num_tokens: int,
    *,
    tile_row_valid: jax.Array | None = None,
) -> jax.Array:
    """FP32 scatter-add micro-tile expert outputs back into `(T, D)` bfloat16."""
    d_dim = tile_out.shape[-1]
    valid = tile_active[:, None] != jnp.int32(0)
    if tile_row_valid is not None:
        valid = valid & tile_row_valid
    vals = jnp.where(valid[:, :, None], tile_out.astype(jnp.float32), jnp.float32(0.0)).reshape(
        -1, d_dim
    )
    dst = jnp.where(valid, tile_token_indices, jnp.int32(num_tokens)).reshape(-1)
    acc = jnp.zeros((num_tokens + 1, d_dim), dtype=jnp.float32).at[dst].add(vals)
    return acc[:num_tokens].astype(jnp.bfloat16)


def moe_ragged_verify_ep4_pallas(
    x_bf16: jax.Array,                   # (T, K) bf16
    topk_ids: jax.Array,                 # (T, top_k) int32 (global expert IDs)
    topk_weights: jax.Array,             # (T, top_k) f32
    gate_lo2: jax.Array,                 # (E_loc, K // 512, 32, I) u32
    gate_hi1: jax.Array,                 # (E_loc, K // 512, 16, I) u32
    gate_scales: jax.Array,              # (E_loc, K // 512, 16, I) bf16
    up_lo2: jax.Array,                   # (E_loc, K // 512, 32, I) u32
    up_hi1: jax.Array,                   # (E_loc, K // 512, 16, I) u32
    up_scales: jax.Array,                # (E_loc, K // 512, 16, I) bf16
    down_q4: jax.Array,                  # (E_loc, I // 256, 32, K) u32
    down_scales_u32: jax.Array,          # (E_loc, I // 256, 8, K // 2) u32
    *,
    ep_rank: int | jax.Array = 0,
    max_tiles: int | None = None,
    tile_m: int = 16,
    bn_gate_up: int = 256,
    bn_down: int = 256,
    gate_cap: float = MLP_GATE_SOFTCAP,
    up_cap: float = MLP_UP_SOFTCAP,
    collective_fn: Callable[[jax.Array], jax.Array] | None = None,
    use_int8_wire: bool = False,
    all_gather_fn: Callable[[jax.Array], jax.Array] | None = None,
    axis_name: str | None = None,
    num_chips: int = V5P_NUM_CHIPS,
) -> jax.Array:
    """Full EP=4 verify-8 MoE (`1..256` tokens) using ragged zero-DMA Pallas TPU v5p kernels.

    Pipeline:
      1. `pack_ragged_expert_banks` -> static `(max_tiles, tile_m, K)` micro-tiles.
      2. `moe_ragged_3bit_gate_up_situ_pallas` -> `(max_tiles, tile_m, I)` bf16 (zero-DMA skip).
      3. `moe_ragged_4bit_down_g32_pallas` -> `(max_tiles, tile_m, K)` bf16 (fused FP32 `rw`).
      4. `scatter_add_ragged_expert_banks` -> FP32 accumulate back into `(T, K)` bf16.
      5. Optional `collective_fn` OR `int8_all_reduce_wire` across EP=4 chips.
    """
    num_tokens = x_bf16.shape[0]
    top_k = topk_ids.shape[1]
    e_loc = gate_lo2.shape[0]
    if max_tiles is None:
        max_tiles = recommended_max_tiles(
            num_tokens, top_k=top_k, experts_per_chip=e_loc, tile_m=tile_m, exact_lossless=True
        )

    banks = pack_ragged_expert_banks(
        x_bf16,
        topk_ids,
        topk_weights,
        ep_rank=ep_rank,
        experts_per_chip=e_loc,
        max_tiles=max_tiles,
        tile_m=tile_m,
    )
    mid = moe_ragged_3bit_gate_up_situ_pallas(
        banks.tile_x,
        gate_lo2,
        gate_hi1,
        gate_scales,
        up_lo2,
        up_hi1,
        up_scales,
        banks.tile_expert_ids,
        banks.tile_active,
        bn=bn_gate_up,
        gate_cap=gate_cap,
        up_cap=up_cap,
    )
    down = moe_ragged_4bit_down_g32_pallas(
        mid,
        down_q4,
        down_scales_u32,
        banks.tile_expert_ids,
        banks.tile_active,
        banks.tile_router_weights.reshape(-1),
        bn=bn_down,
    )
    partial = scatter_add_ragged_expert_banks(
        down,
        banks.tile_token_indices,
        banks.tile_active,
        num_tokens,
        tile_row_valid=banks.tile_row_valid,
    )

    if collective_fn is not None:
        return collective_fn(partial)
    if use_int8_wire:
        return int8_all_reduce_wire(
            partial,
            all_gather_fn=all_gather_fn,
            num_chips=num_chips,
            axis_name=axis_name,
            use_pallas=True,
        )
    return partial


def moe_ragged_verify_ep4_ref(
    x_bf16: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    gate_lo2: jax.Array,
    gate_hi1: jax.Array,
    gate_scales: jax.Array,
    up_lo2: jax.Array,
    up_hi1: jax.Array,
    up_scales: jax.Array,
    down_q4: jax.Array,
    down_scales_u32: jax.Array,
    *,
    ep_rank: int | jax.Array = 0,
    max_tiles: int | None = None,
    tile_m: int = 16,
    gate_cap: float = MLP_GATE_SOFTCAP,
    up_cap: float = MLP_UP_SOFTCAP,
    collective_fn: Callable[[jax.Array], jax.Array] | None = None,
    use_int8_wire: bool = False,
    all_gather_fn: Callable[[jax.Array], jax.Array] | None = None,
    axis_name: str | None = None,
    num_chips: int = V5P_NUM_CHIPS,
) -> jax.Array:
    """Pure-JAX reference mirroring `moe_ragged_verify_ep4_pallas` identically."""
    num_tokens = x_bf16.shape[0]
    top_k = topk_ids.shape[1]
    e_loc = gate_lo2.shape[0]
    if max_tiles is None:
        max_tiles = recommended_max_tiles(
            num_tokens, top_k=top_k, experts_per_chip=e_loc, tile_m=tile_m, exact_lossless=True
        )

    banks = pack_ragged_expert_banks(
        x_bf16,
        topk_ids,
        topk_weights,
        ep_rank=ep_rank,
        experts_per_chip=e_loc,
        max_tiles=max_tiles,
        tile_m=tile_m,
    )
    mid = moe_ragged_3bit_gate_up_situ_ref(
        banks.tile_x,
        gate_lo2,
        gate_hi1,
        gate_scales,
        up_lo2,
        up_hi1,
        up_scales,
        banks.tile_expert_ids,
        banks.tile_active,
        gate_cap=gate_cap,
        up_cap=up_cap,
    )
    down = moe_ragged_4bit_down_g32_ref(
        mid,
        down_q4,
        down_scales_u32,
        banks.tile_expert_ids,
        banks.tile_active,
        banks.tile_router_weights,
    )
    partial = scatter_add_ragged_expert_banks(
        down,
        banks.tile_token_indices,
        banks.tile_active,
        num_tokens,
        tile_row_valid=banks.tile_row_valid,
    )
    if collective_fn is not None:
        return collective_fn(partial)
    if use_int8_wire:
        return int8_all_reduce_wire(
            partial,
            all_gather_fn=all_gather_fn,
            num_chips=num_chips,
            axis_name=axis_name,
            use_pallas=False,
        )
    return partial


def moe_dense_unsharded_ref(
    x_bf16: jax.Array,               # (T, K) bf16
    topk_ids: jax.Array,             # (T, top_k) int32 (global expert IDs in [0..E_total-1])
    topk_weights: jax.Array,         # (T, top_k) f32
    gate_lo2_all: jax.Array,         # (E_total, K // 512, 32, I) u32
    gate_hi1_all: jax.Array,         # (E_total, K // 512, 16, I) u32
    gate_scales_all: jax.Array,      # (E_total, K // 512, 16, I) bf16
    up_lo2_all: jax.Array,           # (E_total, K // 512, 32, I) u32
    up_hi1_all: jax.Array,           # (E_total, K // 512, 16, I) u32
    up_scales_all: jax.Array,        # (E_total, K // 512, 16, I) bf16
    down_q4_all: jax.Array,          # (E_total, I // 256, 32, K) u32
    down_scales_u32_all: jax.Array,  # (E_total, I // 256, 8, K // 2) u32
    *,
    gate_cap: float = MLP_GATE_SOFTCAP,
    up_cap: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Ground-truth dense unsharded MoE reference across ALL global experts (zero EP/tile packing)."""
    num_tokens, k_dim = x_bf16.shape
    e_total = gate_lo2_all.shape[0]
    x_in = x_bf16.astype(jnp.bfloat16)
    eids = topk_ids.astype(jnp.int32)
    weights = topk_weights.astype(jnp.float32)

    acc = jnp.zeros((num_tokens, k_dim), dtype=jnp.float32)
    for e in range(e_total):
        match = eids == jnp.int32(e)  # (T, top_k)
        tok_w = jnp.sum(jnp.where(match, weights, jnp.float32(0.0)), axis=-1)  # (T,) f32
        w_g = unpack_3bit_tpu_ref(gate_lo2_all[e], gate_hi1_all[e], gate_scales_all[e])
        w_u = unpack_3bit_tpu_ref(up_lo2_all[e], up_hi1_all[e], up_scales_all[e])
        w_d = unpack_4bit_g32_tpu_ref(down_q4_all[e], down_scales_u32_all[e])
        g_out = jnp.dot(x_in, w_g, preferred_element_type=jnp.float32)
        u_out = jnp.dot(x_in, w_u, preferred_element_type=jnp.float32)
        h = softcapped_situ(g_out, u_out, gate_cap=gate_cap, up_cap=up_cap)
        d_out = jnp.dot(h, w_d, preferred_element_type=jnp.float32)
        # Match quantized bf16 per-expert down output before FP32 combine across experts
        weighted = (d_out * tok_w[:, None]).astype(jnp.bfloat16).astype(jnp.float32)
        acc = acc + jnp.where(jnp.any(match, axis=-1)[:, None], weighted, jnp.float32(0.0))
    return acc.astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# 5. 4x TPU v5p-8 vs 4x RTX PRO 6000 PCIe Roofline Comparison
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class V5P8VsRTXBatchRow:
    """Single batch-size comparison: 4x TPU v5p-8 (Ragged MoE + INT8 ICI + DSpark) vs 4x RTX PRO 6000."""

    batch_size: int
    verify_tokens: int
    ctx_len: int
    uniform_experts_per_chip: float
    real_experts_per_chip: float
    active_tiles_per_chip: float
    empty_experts_skipped_per_chip: float
    moe_dense_padded_ms: float
    moe_ragged_ms: float
    moe_ragged_speedup: float
    ici_bf16_payload_mb: float
    ici_int8_payload_mb: float
    ici_bf16_ms: float
    ici_int8_ms: float
    v5p_plain_step_ms: float
    v5p_draft_ms: float
    v5p_verify_ms: float
    v5p_cycle_ms: float
    v5p_plain_tok_s_user_roof: float
    v5p_dspark_ek45_tok_s_user_roof: float
    v5p_dspark_ek55_tok_s_user_roof: float
    v5p_dspark_ek45_tok_s_user_est65: float
    v5p_dspark_ek55_tok_s_user_est65: float
    v5p_dspark_ek55_agg_tok_s_est65: float
    rtx_pro_6000_ref_label: str


@dataclass(frozen=True)
class V5P8VsRTXRooflineReport:
    """Full 4x TPU v5p-8 vs 4x RTX PRO 6000 PCIe comparison table for Inkling 2 Small."""

    ctx_len: int
    kv_mode: str
    routing_locality: float
    hbm_efficiency_est: float
    rows: tuple[V5P8VsRTXBatchRow, ...]

    def summary(self) -> str:
        lines = [
            f"=== 4x TPU v5p-8 (Ragged Verify-8 MoE + INT8 ICI Wire + DSpark) vs 4x RTX PRO 6000 PCIe @ ctx={self.ctx_len:,} ({self.kv_mode} KV) ===",
            f"  4x TPU v5p-8       : 380 GiB HBM3 | 11.06 TB/s agg (2,765 GB/s/chip) | 1.84 PFLOP/s BF16 | ~900 GB/s 3D torus ICI",
            f"  4x RTX PRO 6000    : 384 GiB GDDR7 | 7.17 TB/s agg (1,792 GB/s/GPU)  | PCIe Gen5 x16 (~128 GB/s bidir) | fork ref: >200 tok/s @ B=1, ~45 tok/s/u @ B=23",
            f"  Routing locality   : {self.routing_locality:.3f}x (102/147 real vs uniform i.i.d.) | INT8 ICI wire: 1.998x smaller payload | Est. sustained eff={self.hbm_efficiency_est * 100:.0f}%",
            "",
            f"  {'Batch':>5s} | {'T_ver':>5s} | {'Exp/ch':>6s} | {'Skip':>6s} | {'Tiles':>6s} | "
            f"{'MoE Rag':>7s} | {'ICI i8':>6s} | {'Cycle':>6s} | "
            f"{'v5p E=4.5':>9s} | {'v5p E=5.5':>9s} | {'Agg(65%)':>9s} | {'4x RTX PRO 6000':<18s}",
            f"  {'':>5s} | {'(8*B)':>5s} | {'(real)':>6s} | {'(0DMA)':>6s} | {'(m=16)':>6s} | "
            f"{'vs Pad':>7s} | {'MB/st':>6s} | {'ms':>6s} | "
            f"{'65% / rf':>9s} | {'65% / rf':>9s} | {'tok/s':>9s} | {'PCIe ref':<18s}",
            "  " + "-" * 121,
        ]
        for r in self.rows:
            lines.append(
                f"  B={r.batch_size:<3d} | {r.verify_tokens:5d} | {r.real_experts_per_chip:6.1f} | "
                f"{r.empty_experts_skipped_per_chip:6.0f} | {r.active_tiles_per_chip:6.1f} | "
                f"{r.moe_ragged_speedup:6.2f}x | {r.ici_int8_payload_mb:6.1f} | {r.v5p_cycle_ms:6.2f} | "
                f"{r.v5p_dspark_ek45_tok_s_user_est65:4.0f}/{r.v5p_dspark_ek45_tok_s_user_roof:4.0f} | "
                f"{r.v5p_dspark_ek55_tok_s_user_est65:4.0f}/{r.v5p_dspark_ek55_tok_s_user_roof:4.0f} | "
                f"{r.v5p_dspark_ek55_agg_tok_s_est65:9.0f} | {r.rtx_pro_6000_ref_label:<18s}"
            )
        return "\n".join(lines)


def expected_real_experts_per_chip(
    num_tokens: int,
    *,
    e_total: int = N_ROUTED_EXPERTS,
    top_k: int = NUM_EXPERTS_PER_TOK,
    num_chips: int = V5P_NUM_CHIPS,
    routing_locality: float = MEASURED_ROUTING_LOCALITY,
) -> tuple[float, float]:
    """Return `(uniform_per_chip, real_per_chip)` expected active experts for `num_tokens`."""
    p_miss = (1.0 - top_k / float(e_total)) ** num_tokens
    e_uniform = e_total * (1.0 - p_miss)
    if num_tokens <= 1:
        e_real = float(top_k)
    else:
        e_real = min(float(e_total), max(float(top_k), e_uniform * routing_locality))
    return e_uniform / float(num_chips), e_real / float(num_chips)


def _estimate_ragged_active_tiles_per_chip(
    num_tokens: int,
    real_experts_per_chip: float,
    *,
    top_k: int = NUM_EXPERTS_PER_TOK,
    num_chips: int = V5P_NUM_CHIPS,
    tile_m: int = 16,
) -> float:
    """Estimate active `tile_m`-row micro-tiles/chip including Zipfian hot-expert multi-tile spills."""
    pairs_per_chip = (num_tokens * top_k) / float(num_chips)
    avg_tok_per_exp = pairs_per_chip / max(real_experts_per_chip, 1e-6)
    # Zipfian hot-expert tail: beyond avg ~2 tok/expert, a growing fraction exceeds tile_m=16
    spill_factor = 1.0 + max(0.0, (avg_tok_per_exp - 2.0) / (2.25 * tile_m))
    tiles = real_experts_per_chip * spill_factor
    min_tiles = pairs_per_chip / float(tile_m)
    return max(tiles, min_tiles)


def _estimate_v5p8_step_breakdown(
    batch_size: int,
    q_group: int,
    *,
    ctx_len: int,
    kv_bytes_per_head_tok: int,
    routing_locality: float = MEASURED_ROUTING_LOCALITY,
    tile_m: int = 16,
    ici_base_us: float = 4.5,
) -> dict[str, float]:
    """Roofline breakdown (ms) for 48-layer Inkling 2 Small on 4x TPU v5p-8 with ragged MoE & INT8 ICI."""
    b = batch_size
    n_tok = b * q_group
    d = HIDDEN_SIZE
    inter = INTERMEDIATE_SIZE
    hq = Q_HEADS_PER_CHIP
    hkv = KV_HEADS_PER_CHIP
    hd = HEAD_DIM
    d_rel = D_REL
    w = SCONV_KERNEL_SIZE
    v_loc = VOCAB_SIZE // V5P_NUM_CHIPS
    n_global = len(GLOBAL_LAYER_IDS)
    n_local = NUM_LAYERS - n_global

    def _us(flops: float, nbytes: float) -> float:
        return roofline_report(int(flops), int(nbytes), target="v5p").floor_us

    # 1. Block AttnRes + Dense INT8 Mega-GEMM + Prologue + SConv + Router
    avg_n_stack = 4.5
    ar_1 = _us(
        n_tok * ((avg_n_stack + 1.0) * 6 * d + 4 * d),
        ((avg_n_stack + 2.0) * n_tok * d + 2 * d) * 2,
    )
    dense_cols = 2 * hq * hd + hq * hd + 2 * hkv * hd + hq * d_rel
    dense_out = 2 * hq * hd + d + 2 * hkv * hd + hq * d_rel
    dense_params = d * dense_cols
    dense_local_us = _us(
        2 * n_tok * dense_params,
        (dense_params * 1 + dense_out * 4) + n_tok * (d * 3 + dense_cols) * 2,
    )
    dense_global_us = _us(
        2 * n_tok * (dense_params + d * 2 * hkv * w),
        (dense_params * 1 + dense_out * 4) + n_tok * (d * 3 + dense_cols) * 2 + d * 2 * hkv * w,
    )
    prol_us = _us(
        n_tok * (hq * (4 * hd + 4 * d_rel) + hkv * hd * (2 * (3 * w + 5))),
        (2 * n_tok * hq * (hd + d_rel) + 4 * n_tok * hkv * hd + 4 * (w - 1) * b * hkv * hd) * 2,
    )
    sconv_us = 2.0 * _us(
        n_tok * d * (2 * w + 4),
        (3 * n_tok * d + 6 * b * d + w * d) * 2,
    )
    router_us = _us(2 * n_tok * d * N_ROUTED_EXPERTS, d * N_ROUTED_EXPERTS * 2 + n_tok * (d * 2 + N_ROUTED_EXPERTS * 4))

    # 2. Paged Attention (KV read ONCE across q_group verify tokens!)
    near_len = min(ctx_len, REL_EXTENT)
    attn_local_us = _us(
        n_tok * hq * (4 * near_len * hd + 2 * d_rel * near_len),
        b * hkv * near_len * kv_bytes_per_head_tok + n_tok * hq * hd * 4,
    )
    attn_global_us = _us(
        n_tok * hq * (4 * ctx_len * hd + 2 * d_rel * near_len),
        b * hkv * ctx_len * kv_bytes_per_head_tok + n_tok * hq * hd * 4,
    )

    # 3. MoE: Ragged zero-DMA tile_m=16 banks (real locality) vs Dense padded (uniform experts, M=ceil(T/16)*16)
    uni_exp, real_exp = expected_real_experts_per_chip(n_tok, routing_locality=routing_locality)
    active_tiles = _estimate_ragged_active_tiles_per_chip(n_tok, real_exp, tile_m=tile_m)
    gu_w_bytes = 2 * d * inter * 3.5 / 8.0
    dn_w_bytes = inter * d * 4.5 / 8.0

    # Ragged zero-DMA micro-tile MoE (each active tile runs tight tile_m=16 rows; empty experts skipped)
    rag_gu_us = _us(
        active_tiles * 2 * (2 * tile_m * d * inter),
        active_tiles * (gu_w_bytes + (tile_m * d + tile_m * inter) * 2),
    )
    rag_dn_us = _us(
        active_tiles * 2 * tile_m * inter * d,
        active_tiles * (dn_w_bytes + (tile_m * inter + tile_m * d) * 2 + tile_m * 4),
    )
    moe_ragged_layer_us = rag_gu_us + rag_dn_us

    # Dense padded baseline (no ragged micro-tiling: uniform experts x dense M = ceil(T/16)*16)
    dense_m = max(16, ((n_tok + 15) // 16) * 16)
    pad_gu_us = _us(
        uni_exp * 2 * (2 * dense_m * d * inter),
        uni_exp * (gu_w_bytes + (dense_m * d + dense_m * inter) * 2),
    )
    pad_dn_us = _us(
        uni_exp * 2 * dense_m * inter * d,
        uni_exp * (dn_w_bytes + (dense_m * inter + dense_m * d) * 2 + dense_m * 4),
    )
    moe_dense_layer_us = pad_gu_us + pad_dn_us

    # 4. LM Head (TP=4 INT8)
    lm_us = _us(2 * n_tok * d * v_loc, d * v_loc * 1 + v_loc * 4 + n_tok * (d * 2 + v_loc * 4))

    # 5. 96 Layer Collectives: BF16 2-round ring AR vs INT8 1-round wire (+ quant/dequant VMEM pass)
    ici_rep = ici_wire_bandwidth_report(n_tok, hidden_size=d, num_chips=V5P_NUM_CHIPS)
    # 2x2 torus ICI effective link bandwidth (~450 GB/s unidirectional / ~900 GB/s bidir per chip)
    ici_bw_b_s = 450.0 * 1e9
    bf16_wire_us_op = (ici_base_us * 1.4) + (1.5 * ici_rep.bf16_payload_bytes_per_op / ici_bw_b_s) * 1e6
    # Quant + Dequant_sum HBM3 overhead (both single-pass Pallas, temp=0 B)
    qd_hbm_us_op = (
        (n_tok * d * 2 + n_tok * d * 1 + 4 * n_tok * d * 1 + n_tok * d * 2)
        / (V5P_HBM_GB_S_PER_CHIP * 1e9)
        * 1e6
    )
    # 1-round torus all_gather of INT8+f32 payload (3 * int8_op split across 2 torus axes)
    int8_wire_us_op = (
        ici_base_us
        + (1.5 * ici_rep.int8_payload_bytes_per_op / ici_bw_b_s) * 1e6
        + qd_hbm_us_op
    )
    ici_bf16_ms = (NUM_LAYERS * 2 * bf16_wire_us_op) / 1000.0
    ici_int8_ms = (NUM_LAYERS * 2 * int8_wire_us_op) / 1000.0

    local_us = 2 * ar_1 + dense_local_us + prol_us + attn_local_us + sconv_us + router_us + moe_ragged_layer_us
    global_us = 4 * ar_1 + dense_global_us + prol_us + attn_global_us + sconv_us + router_us + moe_ragged_layer_us
    step_ms = (n_local * local_us + n_global * global_us + lm_us) / 1000.0 + ici_int8_ms

    return {
        "step_ms": step_ms,
        "uni_exp": uni_exp,
        "real_exp": real_exp,
        "active_tiles": active_tiles,
        "moe_ragged_ms": (NUM_LAYERS * moe_ragged_layer_us) / 1000.0,
        "moe_dense_ms": (NUM_LAYERS * moe_dense_layer_us) / 1000.0,
        "ici_bf16_payload_mb": ici_rep.bf16_step_payload_mb,
        "ici_int8_payload_mb": ici_rep.int8_step_payload_mb,
        "ici_bf16_ms": ici_bf16_ms,
        "ici_int8_ms": ici_int8_ms,
    }


def _estimate_dspark_draft_v5p8_ms(
    batch_size: int,
    *,
    ctx_len: int,
    kv_bytes_per_head_tok: int,
    config: Any = None,
    ici_base_us: float = 4.5,
) -> float:
    """Estimate 5-layer DSpark draft + 7-step Markov head latency (ms) on 4x TPU v5p-8 (INT8 dense)."""
    if config is None:
        from models.inkling2_small.dspark import DSparkConfig

        config = DSparkConfig()
    b = batch_size
    n_tok = b * config.block_size
    n_spec = config.num_speculative_tokens
    d = config.hidden_size
    hq = config.q_heads_per_chip(V5P_NUM_CHIPS)
    hkv = config.kv_heads_per_chip(V5P_NUM_CHIPS)
    hd = config.head_dim
    i_loc = config.intermediate_per_chip(V5P_NUM_CHIPS)
    v_loc = config.vocab_per_chip(V5P_NUM_CHIPS)
    rank = config.markov_rank

    def _us(flops: float, nbytes: float) -> float:
        return roofline_report(int(flops), int(nbytes), target="v5p").floor_us

    # 1. Context KV precompute for ~5 newly committed tokens
    ctx_toks = b * 5
    kv_ctx_params = d * (2 * hkv * hd)
    ctx_kv_us = DSPARK_NUM_LAYERS * _us(
        2 * ctx_toks * kv_ctx_params,
        kv_ctx_params + ctx_toks * (config.num_taps * d + d + 2 * hkv * hd) * 2,
    )
    # 2. 5 dense INT8 layers (QKV + O + Gate + Up + Down) + bidirectional block attention
    layer_params = d * (hq * hd + 2 * hkv * hd) + (hq * hd) * d + d * (2 * i_loc) + i_loc * d
    layer_dense_us = _us(
        2 * n_tok * layer_params,
        layer_params + n_tok * (4 * d + hq * hd + 2 * hkv * hd + 3 * i_loc) * 2,
    )
    local_kv = min(ctx_len + config.block_size, config.sliding_window_size + config.block_size)
    attn_loc_us = _us(
        n_tok * hq * 4 * local_kv * hd,
        b * hkv * local_kv * kv_bytes_per_head_tok + n_tok * hq * hd * 4,
    )
    attn_glob_us = _us(
        n_tok * hq * 4 * (ctx_len + config.block_size) * hd,
        b * hkv * (ctx_len + config.block_size) * kv_bytes_per_head_tok + n_tok * hq * hd * 4,
    )
    # 3. Base LM head + Markov 7-step recurrence + 10 layer ICI ops
    n_mask = b * n_spec
    base_lm_us = _us(2 * n_mask * d * v_loc, d * v_loc + v_loc * 4 + n_mask * (d + v_loc) * 2)
    step_params = (2 * rank) * (3 * rank) + rank * v_loc
    markov_us = n_spec * _us(
        2 * b * step_params + b * v_loc * 6,
        step_params * 2 + b * (2 * rank + 3 * rank + 3 * v_loc) * 2,
    )
    ici_us = (DSPARK_NUM_LAYERS * 2 + n_spec) * ici_base_us
    return (
        ctx_kv_us
        + DSPARK_NUM_LAYERS * layer_dense_us
        + 4 * attn_loc_us
        + attn_glob_us
        + base_lm_us
        + markov_us
        + ici_us
    ) / 1000.0


def v5p8_vs_rtx_pro_6000_roofline_report(
    *,
    ctx_len: int = 8_192,
    batch_sizes: tuple[int, ...] = (1, 4, 16, 23, 32),
    kv_mode: str = "int8",
    routing_locality: float = MEASURED_ROUTING_LOCALITY,
    hbm_efficiency_est: float = 0.65,
) -> V5P8VsRTXRooflineReport:
    """Compare 4x TPU `v5p-8` (Ragged Verify-8 MoE + INT8 ICI + DSpark) vs 4x RTX PRO 6000 PCIe."""
    if kv_mode not in KV_BYTES_PER_HEAD_TOKEN:
        raise ValueError(
            f"Unknown kv_mode={kv_mode!r}; expected one of {sorted(KV_BYTES_PER_HEAD_TOKEN)}"
        )
    kv_b = KV_BYTES_PER_HEAD_TOKEN[kv_mode]
    rtx_refs = {
        1: ">200 tok/s (B=1)",
        4: "~120-150 tok/s/u",
        16: "~55-65 tok/s/u",
        23: "~45 tok/s/u (~1035)",
        32: "~33-38 tok/s/u",
    }

    rows: list[V5P8VsRTXBatchRow] = []
    for b in batch_sizes:
        plain = _estimate_v5p8_step_breakdown(
            b, 1, ctx_len=ctx_len, kv_bytes_per_head_tok=kv_b, routing_locality=routing_locality
        )
        ver = _estimate_v5p8_step_breakdown(
            b,
            DSPARK_BLOCK_SIZE,
            ctx_len=ctx_len,
            kv_bytes_per_head_tok=kv_b,
            routing_locality=routing_locality,
        )
        draft_ms = _estimate_dspark_draft_v5p8_ms(b, ctx_len=ctx_len, kv_bytes_per_head_tok=kv_b)
        cycle_ms = draft_ms + ver["step_ms"]

        # Expected committed tokens/cycle = 1 + E[k] (bonus token + accepted drafts out of 7)
        tok_u_ek45_roof = (1.0 + 4.5) * 1000.0 / cycle_ms
        tok_u_ek55_roof = (1.0 + 5.5) * 1000.0 / cycle_ms
        tok_u_ek45_est = tok_u_ek45_roof * hbm_efficiency_est
        tok_u_ek55_est = tok_u_ek55_roof * hbm_efficiency_est

        rows.append(
            V5P8VsRTXBatchRow(
                batch_size=b,
                verify_tokens=b * DSPARK_BLOCK_SIZE,
                ctx_len=ctx_len,
                uniform_experts_per_chip=ver["uni_exp"],
                real_experts_per_chip=ver["real_exp"],
                active_tiles_per_chip=ver["active_tiles"],
                empty_experts_skipped_per_chip=max(0.0, EXPERTS_PER_CHIP - ver["real_exp"]),
                moe_dense_padded_ms=ver["moe_dense_ms"],
                moe_ragged_ms=ver["moe_ragged_ms"],
                moe_ragged_speedup=ver["moe_dense_ms"] / max(ver["moe_ragged_ms"], 1e-6),
                ici_bf16_payload_mb=ver["ici_bf16_payload_mb"],
                ici_int8_payload_mb=ver["ici_int8_payload_mb"],
                ici_bf16_ms=ver["ici_bf16_ms"],
                ici_int8_ms=ver["ici_int8_ms"],
                v5p_plain_step_ms=plain["step_ms"],
                v5p_draft_ms=draft_ms,
                v5p_verify_ms=ver["step_ms"],
                v5p_cycle_ms=cycle_ms,
                v5p_plain_tok_s_user_roof=1000.0 / plain["step_ms"],
                v5p_dspark_ek45_tok_s_user_roof=tok_u_ek45_roof,
                v5p_dspark_ek55_tok_s_user_roof=tok_u_ek55_roof,
                v5p_dspark_ek45_tok_s_user_est65=tok_u_ek45_est,
                v5p_dspark_ek55_tok_s_user_est65=tok_u_ek55_est,
                v5p_dspark_ek55_agg_tok_s_est65=tok_u_ek55_est * b,
                rtx_pro_6000_ref_label=rtx_refs.get(b, "n/a"),
            )
        )

    return V5P8VsRTXRooflineReport(
        ctx_len=ctx_len,
        kv_mode=kv_mode,
        routing_locality=routing_locality,
        hbm_efficiency_est=hbm_efficiency_est,
        rows=tuple(rows),
    )


__all__ = [
    "MEASURED_ROUTING_LOCALITY",
    "RaggedExpertBanks",
    "V5P8VsRTXBatchRow",
    "V5P8VsRTXRooflineReport",
    "expected_real_experts_per_chip",
    "moe_dense_unsharded_ref",
    "moe_ragged_3bit_gate_up_situ_pallas",
    "moe_ragged_3bit_gate_up_situ_ref",
    "moe_ragged_4bit_down_g32_pallas",
    "moe_ragged_4bit_down_g32_ref",
    "moe_ragged_verify_ep4_pallas",
    "moe_ragged_verify_ep4_ref",
    "pack_ragged_expert_banks",
    "recommended_max_tiles",
    "scatter_add_ragged_expert_banks",
    "v5p8_vs_rtx_pro_6000_roofline_report",
]
