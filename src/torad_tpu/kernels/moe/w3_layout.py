# cython: annotation_typing=False
"""W3 cold-bank contracts and layouts shared by every W3/W4 MoE kernel family.

Owns what the mixed dispatcher, the bit-plane kernels and the Odd-INT4 kernels all agree on, so
none of them has to import another to share it:

  - Layout constants (`W3_GROUP_SIZE = 64`, `W3_BLOCK_HADAMARD = 64`, 8-level midpoint codes).
  - Exact block-64 Walsh-Hadamard primitives (`H_64 = S_64 / 8`, exact in BF16 and FP32), both the
    host/XLA form (`block_fwht_64_last`) and the in-VMEM form (`_vmem_block_fwht_64_bf16`).
  - The exact `0.375 B/elem` TPU bit-plane 3-bit pack / unpack (`p_lo0`, `p_lo1`, `p_hi` tiles).
  - The weight containers (`W3A8TP4ColdExpertWeights`, `MixedW3W4TP4LayerWeights`,
    `MixedW3W4TP4ExpertWeights`) that every kernel consumes.
  - `choose_w3_cold_max_tiles`, the exact cold-tile capacity so a legal prefill never drops a route.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
import numpy as np

from torad_tpu.kernels.moe.w4a8_layout import W4A8TP4ExpertWeights

W3_BLOCK_HADAMARD: int = 64
W3_GROUP_SIZE: int = 64
W3_INV_SQRT_64: float = 0.125  # Exact 2^-3 in binary FP32 & BF16!
W3_MIDPOINT_MAX: float = 7.0

__all__ = [
    "MixedW3W4TP4ExpertWeights",
    "MixedW3W4TP4LayerWeights",
    "W3A8TP4ColdExpertWeights",
    "W3A8TP4Odd4ColdExpertWeights",
    "W3_BLOCK_HADAMARD",
    "W3_GROUP_SIZE",
    "W3_INV_SQRT_64",
    "W3_MIDPOINT_MAX",
    "block_fwht_64_axis0_np",
    "block_fwht_64_last",
    "choose_w3_cold_max_tiles",
    "get_h64_sign_bf16",
    "pack_w3_bitplane_jax",
    "pack_w3_bitplane_np",
    "pack_w3_odd4_k256_jax",
    "pack_w3_odd4_n512_jax",
    "transcode_w3_bitplane_to_odd4_u32_jax",
    "unpack_w3_bitplane_block64_i8",
    "unpack_w3_bitplane_i8",
]


# ---------------------------------------------------------------------------
# 1. Exact 64-Dim Orthogonal Block Walsh-Hadamard Transform (`H_64 = S_64 / 8`)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=4)
def _sylvester_hadamard_sign_np(n: int = W3_BLOCK_HADAMARD) -> np.ndarray:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    h.setflags(write=False)
    return h


_H64_SIGN_F32_NP: np.ndarray = _sylvester_hadamard_sign_np(W3_BLOCK_HADAMARD).astype(np.float32)
_H64_NORM_F64_NP: np.ndarray = _sylvester_hadamard_sign_np(W3_BLOCK_HADAMARD) * W3_INV_SQRT_64


def get_h64_sign_bf16() -> jax.Array:
    """Cached `(64, 64) bfloat16` exact `+-1.0` Sylvester Hadamard sign matrix."""
    return jnp.asarray(_H64_SIGN_F32_NP, dtype=jnp.bfloat16)


def block_fwht_64_last(x: jax.Array, *, dtype: DTypeLike | None = None) -> jax.Array:
    """Apply exact block-diagonal 64-dim Walsh-Hadamard transform along the last axis (`K % 64 == 0`)."""
    k_dim = int(x.shape[-1])
    if k_dim % W3_BLOCK_HADAMARD != 0:
        raise ValueError(f"block_fwht_64_last requires last dim % 64 == 0, got {x.shape}")
    out_dt = x.dtype if dtype is None else dtype
    n_blk = k_dim // W3_BLOCK_HADAMARD
    x_blk = x.reshape(*x.shape[:-1], n_blk, W3_BLOCK_HADAMARD)
    s = get_h64_sign_bf16() if x.dtype == jnp.bfloat16 else jnp.asarray(_H64_SIGN_F32_NP, dtype=jnp.float32)
    y = (
        jax.lax.dot_general(
            x_blk if x.dtype == jnp.bfloat16 else x_blk.astype(jnp.float32),
            s,
            dimension_numbers=(((x_blk.ndim - 1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=None if x.dtype == jnp.bfloat16 else jax.lax.Precision.HIGHEST,
        )
        * jnp.float32(W3_INV_SQRT_64)
    )
    return y.reshape(x.shape).astype(out_dt)


def block_fwht_64_axis0_np(w: np.ndarray) -> np.ndarray:
    """Apply exact orthogonal block-diagonal `H_64` along axis 0 of `(K, N)` in float64."""
    k_dim, n_dim = w.shape
    if k_dim % W3_BLOCK_HADAMARD != 0:
        raise ValueError(f"Expected K % 64 == 0, got {w.shape}")
    n_blk = k_dim // W3_BLOCK_HADAMARD
    w_blk = np.asarray(w, dtype=np.float64).reshape(n_blk, W3_BLOCK_HADAMARD, n_dim)
    # H_64 is symmetric orthogonal: H_64 @ W_blk
    rot = np.einsum("ij,bjn->bin", _H64_NORM_F64_NP, w_blk, optimize=True)
    return rot.reshape(k_dim, n_dim)


# ---------------------------------------------------------------------------
# 2. Exact `0.375 B/elem` TPU Bit-Plane 3-Bit Pack / Unpack (8-Level Midpoint)
# ---------------------------------------------------------------------------
def pack_w3_bitplane_np(q_codes: np.ndarray) -> np.ndarray:
    """Pack `(K, N)` 3-bit codes `q in [0..7]` (`K % 64 == 0`) into `(3 * K // 8, N) uint8`.

    Each 64-row block packs into 24 `uint8` rows (`3 x 8` TPU sublanes, exact `0.375 B/elem`):
      - rows `[0..7]`  (`p_lo0`): low 2 bits of rows `[s, s+8, s+16, s+24]`
      - rows `[8..15]` (`p_lo1`): low 2 bits of rows `[s+32, s+40, s+48, s+56]`
      - rows `[16..23]` (`p_hi`): bit 2 (MSB) of all 8 rows `[s + 8*j for j in 0..7]`
    """
    q = np.asarray(q_codes, dtype=np.uint8)
    if q.ndim != 2 or q.shape[0] % W3_GROUP_SIZE != 0:
        raise ValueError(f"Expected 2D (K, N) with K % 64 == 0, got {q.shape}")
    if np.any(q > 7):
        raise ValueError("3-bit codes must lie in [0, 7]")
    k_dim, n_dim = q.shape
    n_blk = k_dim // W3_GROUP_SIZE
    qb = q.reshape(n_blk, 8, 8, n_dim)  # (n_blk, j=0..7, s=0..7, N)
    lo0 = (
        (qb[:, 0] & 3)
        | ((qb[:, 1] & 3) << 2)
        | ((qb[:, 2] & 3) << 4)
        | ((qb[:, 3] & 3) << 6)
    )
    lo1 = (
        (qb[:, 4] & 3)
        | ((qb[:, 5] & 3) << 2)
        | ((qb[:, 6] & 3) << 4)
        | ((qb[:, 7] & 3) << 6)
    )
    hi = np.zeros((n_blk, 8, n_dim), dtype=np.uint8)
    for j in range(8):
        hi |= ((qb[:, j] >> 2) & 1) << j
    packed = np.concatenate([lo0, lo1, hi], axis=1)  # (n_blk, 24, N)
    return packed.reshape(n_blk * 24, n_dim)


def pack_w3_bitplane_jax(q_codes: jax.Array) -> jax.Array:
    """Pack `(..., K, N)` 3-bit codes `q in [0..7]` (`K % 64 == 0`) into `(..., 3 * K // 8, N) uint8`."""
    q = jnp.asarray(q_codes, dtype=jnp.uint8)
    k_dim = int(q.shape[-2])
    n_dim = int(q.shape[-1])
    if k_dim % W3_GROUP_SIZE != 0:
        raise ValueError(f"Expected K % 64 == 0, got {q.shape}")
    n_blk = k_dim // W3_GROUP_SIZE
    lead = q.shape[:-2]
    qb = q.reshape(*lead, n_blk, 8, 8, n_dim)
    u3 = jnp.uint8(3)
    u1 = jnp.uint8(1)
    lo0 = (
        (qb[..., 0, :, :] & u3)
        | ((qb[..., 1, :, :] & u3) << jnp.uint8(2))
        | ((qb[..., 2, :, :] & u3) << jnp.uint8(4))
        | ((qb[..., 3, :, :] & u3) << jnp.uint8(6))
    )
    lo1 = (
        (qb[..., 4, :, :] & u3)
        | ((qb[..., 5, :, :] & u3) << jnp.uint8(2))
        | ((qb[..., 6, :, :] & u3) << jnp.uint8(4))
        | ((qb[..., 7, :, :] & u3) << jnp.uint8(6))
    )
    hi = jnp.zeros(lo0.shape, dtype=jnp.uint8)
    for j in range(8):
        hi = hi | (((qb[..., j, :, :] >> jnp.uint8(2)) & u1) << jnp.uint8(j))
    packed = jnp.concatenate([lo0, lo1, hi], axis=-2)
    return packed.reshape(*lead, n_blk * 24, n_dim)


def unpack_w3_bitplane_block64_i8(packed_24: jax.Array) -> jax.Array:
    """Unpack one `(24, N) uint8` bit-plane block into `(64, N) int8` midpoint values `{-7,-5,-3,-1,+1,+3,+5,+7}`.

    Uses strictly 8-sublane int32 VPU bitwise ops (TPU v5p Mosaic native vector<i32>) then casts to int8 for MXU.
    """
    lo0 = packed_24[0:8, :].astype(jnp.int32)
    lo1 = packed_24[8:16, :].astype(jnp.int32)
    hi = packed_24[16:24, :].astype(jnp.int32)
    c3 = jnp.int32(3)
    c1 = jnp.int32(1)
    c2 = jnp.int32(2)
    c7 = jnp.int32(7)
    tiles = []
    for j in range(4):
        q = ((lo0 >> jnp.int32(2 * j)) & c3) | (((hi >> jnp.int32(j)) & c1) << c2)
        tiles.append(((q << c1) - c7).astype(jnp.int8))
    for j in range(4):
        q = ((lo1 >> jnp.int32(2 * j)) & c3) | (((hi >> jnp.int32(j + 4)) & c1) << c2)
        tiles.append(((q << c1) - c7).astype(jnp.int8))
    return jnp.concatenate(tiles, axis=0)


def unpack_w3_bitplane_i8(packed: jax.Array) -> jax.Array:
    """Unpack `(..., 3 * K // 8, N) uint8` into `(..., K, N) int8` midpoint values `{-7..+7}`."""
    k_pack = int(packed.shape[-2])
    n_dim = int(packed.shape[-1])
    if k_pack % 24 != 0:
        raise ValueError(f"Expected packed K dim % 24 == 0, got {packed.shape}")
    n_blk = k_pack // 24
    lead = packed.shape[:-2]
    pb = packed.reshape(*lead, n_blk, 24, n_dim)
    lo0 = pb[..., 0:8, :]
    lo1 = pb[..., 8:16, :]
    hi = pb[..., 16:24, :]
    u3 = jnp.uint8(3)
    u1 = jnp.uint8(1)
    tiles = []
    for j in range(4):
        q = ((lo0 >> jnp.uint8(2 * j)) & u3) | (((hi >> jnp.uint8(j)) & u1) << jnp.uint8(2))
        tiles.append((q.astype(jnp.int8) << jnp.int8(1)) - jnp.int8(7))
    for j in range(4):
        q = ((lo1 >> jnp.uint8(2 * j)) & u3) | (((hi >> jnp.uint8(j + 4)) & u1) << jnp.uint8(2))
        tiles.append((q.astype(jnp.int8) << jnp.int8(1)) - jnp.int8(7))
    return jnp.concatenate(tiles, axis=-2).reshape(*lead, n_blk * 64, n_dim)


# ---------------------------------------------------------------------------
# 3. In-VMEM Block-64 Hadamard Rotation & Exact Cold-Tile Capacity
# ---------------------------------------------------------------------------
def _vmem_block_fwht_64_bf16(
    hf_f32: jax.Array,   # (bm, I_loc) f32
    h64_bf16: jax.Array, # (64, 64) bf16
    *,
    n_groups_i: int,
) -> jax.Array:
    """In-VMEM Block-64 Walsh-Hadamard rotation on `(bm, I_loc)` SiTU activations -> `(bm, I_loc)` f32."""
    hf_bf16 = hf_f32.astype(jnp.bfloat16)
    rot_chunks = []
    for g in range(n_groups_i):
        m_g = hf_bf16[:, g * W3_GROUP_SIZE : (g + 1) * W3_GROUP_SIZE]
        r_g = (
            jax.lax.dot(m_g, h64_bf16, preferred_element_type=jnp.float32)
            * jnp.float32(W3_INV_SQRT_64)
        )
        rot_chunks.append(r_g)
    return jnp.concatenate(rot_chunks, axis=1)


def choose_w3_cold_max_tiles(
    n_tok: int,
    k_top: int,
    e_cold: int,
    *,
    tile_rows: int,
) -> int:
    """Exact worst-case tile capacity so a legal prefill NEVER drops any cold expert route.

    With `R = n_tok * k_top` total routes distributed across up to `e_cold` experts in tiles of
    height `bm = tile_rows`, the maximum number of non-empty tiles is bounded by:
      `min(R, floor((R - 1) / bm) + e_cold)` (or `R` when `R <= e_cold`).
    Every expert can waste at most `bm - 1` pad rows, so `ceil(R / bm) + e_cold` is strictly
    sufficient for EVERY adversarial routing distribution (fixes Astra finding #1).
    """
    r_tot = max(1, int(n_tok) * int(k_top))
    bm = max(1, int(tile_rows))
    ec = max(1, int(e_cold))
    worst = ((r_tot + bm - 1) // bm) + ec
    return max(1, min(r_tot, worst))


# ---------------------------------------------------------------------------
# 4. Mixed W3/W4 TP=4 Weight Containers
# ---------------------------------------------------------------------------
class W3A8TP4ColdExpertWeights(NamedTuple):
    """Per-chip (TP=4) packed `W3` Hadamard+GPTQ cold-expert weights (`0.375 B/elem`)."""

    w_gu_u8: jax.Array  # ([L,] E_cold, 3 * K // 8, 2 * I_loc) uint8
    w_gu_sc: jax.Array  # ([L,] E_cold, pad8(K // 64), 2 * I_loc) bf16
    w_dn_u8: jax.Array  # ([L,] E_cold, 3 * I_loc // 8, D) uint8
    w_dn_sc: jax.Array  # ([L,] E_cold, pad8(I_loc // 64), D) bf16


class W3A8TP4Odd4ColdExpertWeights(NamedTuple):
    """3-to-4 native Odd-INT4 packed cold expert weights (`0.375 B/weight`, zero padding).

    - `w_gu_u32`: `(..., K * 3 // 32, 2*I_loc) uint32` — packs 4 consecutive 64-row groups (256 rows)
      into 24 `uint32` rows (`3 x 8` sublanes) along axis -2.
    - `w_gu_sc`:  `(..., pad8(K // 64), 2*I_loc) bfloat16`
    - `w_dn_u32`: `(..., I_loc // 8, D * 3 // 4) uint32` — packs 4 consecutive 128-col blocks (512 cols)
      into 384 `uint32` cols (`3 x 128` lanes) along axis -1.
    - `w_dn_sc`:  `(..., pad8(I_loc // 64), D) bfloat16`
    """

    w_gu_u32: jax.Array
    w_gu_sc: jax.Array
    w_dn_u32: jax.Array
    w_dn_sc: jax.Array


class MixedW3W4TP4LayerWeights(NamedTuple):
    """Per-layer Mixed W3/W4 TP=4 MoE weights: `0..e_hot-1` in `W4`, `e_hot..E-1` in `W3`."""

    e_hot: int
    w4_hot: W4A8TP4ExpertWeights        # (E_hot, ...) native INT4
    w3_cold: W3A8TP4ColdExpertWeights | None  # (E_cold, ...) packed 3-bit Hadamard+GPTQ (None on boundary layers)


class MixedW3W4TP4ExpertWeights(NamedTuple):
    """Stacked multi-layer Mixed W3/W4 TP=4 MoE weights for `LiveTPUv3Engine` `lax.scan`.

    Every field is a pure `jax.Array` (or NamedTuple of `jax.Array`s) with leading chip axis `C`
    when sharded across TPU chips via `jax.shard_map(..., in_specs=P("tp"))`, so JAX pytree
    sharding and `lax.scan` over traced `layer_idx` work identically to `W4A8TP4ExpertWeights`:
      - `w4_boundary`: `([C,] L_b, E_total, ...)` full-W4 bank for boundary layers (e.g. `0, 1, 46, 47`)
      - `w4_hot`:      `([C,] L_m, E_hot, ...)` exact-W4 hot-expert bank for middle layers
      - `w3_cold`:     `([C,] L_m, E_cold, ...)` packed 3-bit Hadamard+GPTQ cold-expert bank
      - `layer_is_boundary`: `([C,] L) bool` selecting `w4_boundary` vs `(w4_hot, w3_cold)`
      - `layer_bank_idx`:    `([C,] L) int32` indexing `0..L_b-1` (boundary) or `0..L_m-1` (middle)
    """

    w4_boundary: W4A8TP4ExpertWeights
    w4_hot: W4A8TP4ExpertWeights
    w3_cold: W3A8TP4ColdExpertWeights | W3A8TP4Odd4ColdExpertWeights
    layer_is_boundary: jax.Array
    layer_bank_idx: jax.Array


_ODD4_LSB_MASK_U32: int = 0x11111111
_ODD4_HI3_MASK_U32: int = 0xEEEEEEEE


# ---------------------------------------------------------------------------
# Exact 3-to-4 Odd-INT4 packing
# ---------------------------------------------------------------------------
def _odd_i8_to_vreg_words_jax(w_i8: jax.Array) -> jax.Array:
    """Pack `(..., K, N)` odd signed int8 `{-7,-5,-3,-1,+1,+3,+5,+7}` into `(..., K // 8, N) uint32`."""
    k_dim = int(w_i8.shape[-2])
    n_dim = int(w_i8.shape[-1])
    if k_dim % 8 != 0:
        raise ValueError(f"Expected K % 8 == 0, got {w_i8.shape}")
    nib = (w_i8.astype(jnp.int32) & jnp.int32(0xF)).astype(jnp.uint32)
    lead = w_i8.shape[:-2]
    nb = nib.reshape(*lead, k_dim // 8, 8, n_dim)
    out = jnp.zeros((*lead, k_dim // 8, n_dim), dtype=jnp.uint32)
    for k in range(8):
        out = out | (nb[..., k, :] << jnp.uint32(4 * k))
    return out


def pack_w3_odd4_k256_jax(w_i8: jax.Array) -> jax.Array:
    """Pack `(..., K, N)` odd signed int8 (`K % 256 == 0`) into `(..., K * 3 // 32, N) uint32`."""
    k_dim = int(w_i8.shape[-2])
    n_dim = int(w_i8.shape[-1])
    if k_dim % 256 != 0:
        raise ValueError(f"pack_w3_odd4_k256_jax requires K % 256 == 0, got {w_i8.shape}")
    words = _odd_i8_to_vreg_words_jax(w_i8)  # (..., K // 8, N) u32
    lead = w_i8.shape[:-2]
    n_sb = k_dim // 256
    wb = words.reshape(*lead, n_sb, 4, 8, n_dim)
    u, v, w, z = wb[..., 0, :, :], wb[..., 1, :, :], wb[..., 2, :, :], wb[..., 3, :, :]
    m = jnp.uint32(_ODD4_LSB_MASK_U32)
    hi3 = jnp.uint32(_ODD4_HI3_MASK_U32)
    a = (u & hi3) | ((z >> jnp.uint32(1)) & m)
    b = (v & hi3) | ((z >> jnp.uint32(2)) & m)
    c = (w & hi3) | ((z >> jnp.uint32(3)) & m)
    packed = jnp.concatenate([a, b, c], axis=-2)  # (..., n_sb, 24, N)
    return packed.reshape(*lead, n_sb * 24, n_dim)


def pack_w3_odd4_n512_jax(w_i8: jax.Array) -> jax.Array:
    """Pack `(..., K, N)` odd signed int8 (`K % 64 == 0, N % 512 == 0`) into `(..., K // 8, N * 3 // 4) uint32`."""
    k_dim = int(w_i8.shape[-2])
    n_dim = int(w_i8.shape[-1])
    if k_dim % 64 != 0 or n_dim % 512 != 0:
        raise ValueError(f"pack_w3_odd4_n512_jax requires K % 64 == 0 and N % 512 == 0, got {w_i8.shape}")
    words = _odd_i8_to_vreg_words_jax(w_i8)  # (..., K // 8, N) u32
    lead = w_i8.shape[:-2]
    n_sb = n_dim // 512
    wb = words.reshape(*lead, k_dim // 8, n_sb, 4, 128)
    u, v, w, z = wb[..., 0, :], wb[..., 1, :], wb[..., 2, :], wb[..., 3, :]
    m = jnp.uint32(_ODD4_LSB_MASK_U32)
    hi3 = jnp.uint32(_ODD4_HI3_MASK_U32)
    a = (u & hi3) | ((z >> jnp.uint32(1)) & m)
    b = (v & hi3) | ((z >> jnp.uint32(2)) & m)
    c = (w & hi3) | ((z >> jnp.uint32(3)) & m)
    packed = jnp.concatenate([a, b, c], axis=-1)  # (..., K // 8, n_sb, 384)
    return packed.reshape(*lead, k_dim // 8, n_sb * 384)


def transcode_w3_bitplane_to_odd4_u32_jax(
    w3_cold: W3A8TP4ColdExpertWeights,
) -> W3A8TP4Odd4ColdExpertWeights:
    """Losslessly transcode legacy `bitplane_u8` cold bank into `odd4_u32` (exact bit identity!)."""
    w_gu_i8 = unpack_w3_bitplane_i8(w3_cold.w_gu_u8)
    w_dn_i8 = unpack_w3_bitplane_i8(w3_cold.w_dn_u8)
    return W3A8TP4Odd4ColdExpertWeights(
        w_gu_u32=pack_w3_odd4_k256_jax(w_gu_i8),
        w_gu_sc=w3_cold.w_gu_sc,
        w_dn_u32=pack_w3_odd4_n512_jax(w_dn_i8),
        w_dn_sc=w3_cold.w_dn_sc,
    )
