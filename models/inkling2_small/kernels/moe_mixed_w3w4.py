# cython: annotation_typing=False
"""Mixed W3/W4 TP=4 MoE Kernels (Block-Hadamard + Block-GPTQ/CPTQ + HIGGS Shape-Gain) for TPU v5p-8.

Designed to free ~13.0–14.4 GiB/chip (~52–57 GiB across 4 chips) of HBM3 on Cloud TPU v5p-8
so simultaneous unique 400K sessions double from 8 -> 17–19 (paired with `K=INT8, V=FoR+FWHT-INT4`),
while keeping base cosine parity near lossless (`> 0.996`):

  1. **Hot/Cold + Boundary Layer Protection (`MixedW3W4TP4ExpertWeights`)**:
     - Boundary layers (e.g. first 2 + last 2 of 48 layers) stay 100% native `W4`.
     - Middle layers keep the top `E_hot` (e.g. `64 / 384`) hottest coding/tool experts in exact
       unchanged `W4` (covering ~60–75% of token routes bit-exact to the base W4 checkpoint) and
       compress the remaining `E_cold = 384 - E_hot` cold experts into `W3`.
     - Expert permutation (`plan_hot_cold_expert_permutation`) is folded into `router_w` / `router_b`
       at export time so `e < E_hot` routes straight to the `W4` bank and `e >= E_hot` routes to
       `e - E_hot` in the `W3` bank with zero runtime lookup indirection.

  2. **Exact `0.375 B/elem` TPU-Native 3-Bit Bit-Plane Layout (`W3_GROUP_SIZE = 64`)**:
     - Both Inkling 2 Small TP=4 dimensions (`K = 4608 = 72 * 64`, `I_loc = 576 = 9 * 64`) divide
       cleanly by `64`, and `64` rows at 3 bits/elem pack into `24` `uint8` rows = `3 x (8, N)`
       exact TPU v5p sublane tiles (`p_lo0`, `p_lo1`, `p_hi`) with zero padding and zero cross-lane
       shuffles during VPU unpack.
     - Uses **8-level symmetric midpoint codes** `w_i8 = 2 * q - 7 in {-7, -5, -3, -1, +1, +3, +5, +7}`
       (q in `0..7`): uses all 8 levels symmetrically around 0 with zero zero-point storage, feeds
       the native 918-TOPS TPU v5p `INT8 x INT8 -> INT32` MXU, and gives ~23% lower Gaussian MSE
       than 7-level `[-3..+3]`.

  3. **Block-Hadamard (`B_h = 64`) + Block-GPTQ/CPTQ + HIGGS Shape-Gain Calibration**:
     - `1 / sqrt(64) = 0.125 = 2^-3` is exact in both BF16 and FP32 (zero irrational rounding).
     - `quantize_w3_hadamard_gptq` rotates `W` and calibration Hessian `H = X^T X / N` by block
       `H_64`, runs 6-point MSE clip search + exact least-squares shape-gain scale
       (`sc* = dot(w, q) / dot(q, q)`), and applies block-Cholesky GPTQ error compensation across
       remaining unquantized `64`-row blocks.
"""

from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np

from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8TP4ExpertWeights,
    _choose_tp4_tile_rows,
    _is_tpu_backend,
    _is_tpu_interpret_mode,
    choose_moe_max_tiles,
    dynamic_quantize_activations_i8,
    fast_pack_tp4_tiles_with_inv,
    moe_tp4_w4a8_forward,
    pack_tp4_gu_weights_jax,
    pad_w4a8_scales_to_8,
    situ_activation,
)
from models.inkling2_small.spec import (
    HIDDEN_SIZE,
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
)

W3_BLOCK_HADAMARD: int = 64
W3_GROUP_SIZE: int = 64
W3_INV_SQRT_64: float = 0.125  # Exact 2^-3 in binary FP32 & BF16!
W3_MIDPOINT_MAX: float = 7.0
W3_MSE_CLIP_FACTORS: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85, 0.80, 0.75)
DEFAULT_W3_BOUNDARY_LAYERS: tuple[int, ...] = (0, 1, 46, 47)
DEFAULT_W4_HOT_EXPERTS: int = 64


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


def block_fwht_64_last(x: jax.Array, *, dtype: jnp.dtype | None = None) -> jax.Array:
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
# 3. Offline Block-Hadamard + Block-GPTQ/CPTQ + HIGGS Shape-Gain Quantizer
# ---------------------------------------------------------------------------
def _quantize_block64_midpoint_higgs_np(
    w_blk: np.ndarray,
    clip_factors: Sequence[float] = W3_MSE_CLIP_FACTORS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize `(64, N)` float64 block to 8-level midpoint codes `0..7` + optimal least-squares scale.

    Returns `(q_codes_u8 (64, N), scale_f64 (N,), w_deq_f64 (64, N))`.
    """
    n_dim = w_blk.shape[1]
    absmax = np.max(np.abs(w_blk), axis=0)  # (N,)
    base_sc = np.maximum(absmax / W3_MIDPOINT_MAX, 1e-12)

    best_err = np.full((n_dim,), np.inf, dtype=np.float64)
    best_q = np.zeros_like(w_blk, dtype=np.uint8)
    best_sc = base_sc.copy()

    for c in clip_factors:
        sc_try = np.maximum(base_sc * float(c), 1e-12)
        # Nearest 8-level midpoint `2*q - 7 in {-7,-5,-3,-1,+1,+3,+5,+7}`:
        # q = clip(floor((w / sc + 8) / 2), 0, 7)
        q_code = np.clip(np.floor((w_blk / sc_try[None, :] + 8.0) * 0.5), 0.0, 7.0).astype(np.uint8)
        q_mid = (q_code.astype(np.float64) * 2.0) - 7.0  # {-7, -5, ..., +7}
        # HIGGS exact least-squares optimal shape-gain scale per output column:
        num = np.sum(w_blk * q_mid, axis=0)
        den = np.maximum(np.sum(q_mid * q_mid, axis=0), 1e-12)
        sc_opt = np.maximum(num / den, 1e-12)
        err = np.sum(np.square(w_blk - q_mid * sc_opt[None, :]), axis=0)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_q = np.where(better[None, :], q_code, best_q)
        best_sc = np.where(better, sc_opt, best_sc)

    best_mid = (best_q.astype(np.float64) * 2.0) - 7.0
    # Match bf16 runtime scale precision before GPTQ residual feedback!
    sc_bf16_f64 = np.asarray(jnp.asarray(best_sc, dtype=jnp.bfloat16), dtype=np.float64)
    return best_q, sc_bf16_f64, best_mid * sc_bf16_f64[None, :]


def compute_w3_gptq_u_inv_np(
    *,
    hessian: np.ndarray | None = None,
    x_calib: np.ndarray | None = None,
    damp_ratio: float = 0.01,
) -> np.ndarray | None:
    """Compute rotated-frame upper-triangular Cholesky factor `U` of `H_rot^{-1}` once per distinct Gram."""
    if hessian is None and x_calib is None:
        return None
    if hessian is not None:
        h_raw = np.asarray(hessian, dtype=np.float64)
        k_dim = int(h_raw.shape[0])
        if h_raw.shape != (k_dim, k_dim) or k_dim % W3_GROUP_SIZE != 0:
            raise ValueError(f"Expected square (K, K) Hessian with K % 64 == 0, got {h_raw.shape}")
        # Rotate both axes by block-diagonal H_64: H_rot = H_64 @ H @ H_64^T
        h_tmp = block_fwht_64_axis0_np(h_raw)
        h_rot = block_fwht_64_axis0_np(h_tmp.T).T
    else:
        assert x_calib is not None
        x_c = np.asarray(x_calib, dtype=np.float64)
        k_dim = int(x_c.shape[-1])
        if x_c.ndim != 2 or k_dim % W3_GROUP_SIZE != 0:
            raise ValueError(f"Expected 2D (N_tok, K) x_calib with K % 64 == 0, got {x_c.shape}")
        x_rot = block_fwht_64_axis0_np(x_c.T).T  # (N_tok, K)
        h_rot = (x_rot.T @ x_rot) / max(1, x_rot.shape[0])

    diag_mean = float(np.mean(np.diag(h_rot)))
    damp = max(1e-8, float(damp_ratio) * max(diag_mean, 1e-8))
    h_damped = 0.5 * (h_rot + h_rot.T) + damp * np.eye(k_dim, dtype=np.float64)
    # Try Cholesky with adaptive damping ratchet for numerical robustness
    for mult in (1.0, 4.0, 16.0, 64.0):
        try:
            l_chol = np.linalg.cholesky(h_damped)
            l_inv = np.linalg.solve(l_chol, np.eye(k_dim, dtype=np.float64))
            h_inv = l_inv.T @ l_inv
            # Upper triangular U such that H_inv = U^T U (standard GPTQ compensation matrix)
            return np.linalg.cholesky(0.5 * (h_inv + h_inv.T)).T
        except np.linalg.LinAlgError:
            h_damped = h_damped + (damp * mult) * np.eye(k_dim, dtype=np.float64)
    return None


def quantize_w3_hadamard_gptq_np(
    w: np.ndarray,
    *,
    hessian: np.ndarray | None = None,
    x_calib: np.ndarray | None = None,
    u_inv: np.ndarray | None = None,
    damp_ratio: float = 0.01,
    clip_factors: Sequence[float] = W3_MSE_CLIP_FACTORS,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `(K, N)` weight via Block-64 Hadamard + Block-GPTQ/CPTQ + HIGGS Shape-Gain W3.

    When `hessian` (`(K, K)` in unrotated input space), `x_calib` (`(N_tok, K)`), or a precomputed
    rotated-frame Cholesky factor `u_inv` is provided, performs exact 64-row block-Cholesky GPTQ
    error compensation across subsequent blocks (matching QGRE's rotated-frame block-GPTQ/CPTQ algorithm).

    Returns:
      - `packed_u8`: `(3 * K // 8, N) uint8` bit-plane 3-bit weight (`0.375 B/elem`)
      - `scales_bf16`: `(K // 64, N)` float32 (cast to `jnp.bfloat16` by caller)
    """
    w_f64 = np.asarray(w, dtype=np.float64)
    if w_f64.ndim != 2 or w_f64.shape[0] % W3_GROUP_SIZE != 0:
        raise ValueError(f"Expected 2D (K, N) with K % 64 == 0, got {w_f64.shape}")
    k_dim, n_dim = w_f64.shape
    n_blk = k_dim // W3_GROUP_SIZE

    w_rot = block_fwht_64_axis0_np(w_f64).copy()

    # Reuse precomputed rotated-frame upper Cholesky factor `U` of `H_rot^{-1}` if supplied
    if u_inv is None and (hessian is not None or x_calib is not None):
        u_inv = compute_w3_gptq_u_inv_np(
            hessian=hessian, x_calib=x_calib, damp_ratio=damp_ratio
        )

    q_all = np.zeros((k_dim, n_dim), dtype=np.uint8)
    sc_all = np.zeros((n_blk, n_dim), dtype=np.float32)

    for bi in range(n_blk):
        r0 = bi * W3_GROUP_SIZE
        r1 = r0 + W3_GROUP_SIZE
        w_b = w_rot[r0:r1, :]
        q_b, sc_b, w_q = _quantize_block64_midpoint_higgs_np(w_b, clip_factors=clip_factors)
        q_all[r0:r1, :] = q_b
        sc_all[bi, :] = sc_b.astype(np.float32)

        if u_inv is not None and r1 < k_dim:
            err = w_b - w_q  # (64, N)
            u_bb = u_inv[r0:r1, r0:r1]  # upper triangular (64, 64)
            u_rest = u_inv[r0:r1, r1:]  # (64, K - r1)
            # Block-GPTQ exact solve: E_scaled = (U_bb^T)^{-1} @ U_bb^{-1} @ err -> via two solves
            # Minimizing ||(W - W_q)^T X||_F^2:
            #   W_rest -= U_rest^T @ solve(U_bb^T, solve(U_bb, err))  [wait: H_inv = U^T U,
            #   Schur complement update is H_inv[rest, blk] @ H_inv[blk, blk]^{-1} @ err
            #   Since H_inv = U^T U with upper-tri U:
            #     H_inv[blk, blk] = U_bb^T U_bb  (top-left block of U^T U!)
            #     H_inv[rest, blk] = U_rest^T U_bb
            #   Therefore H_inv[rest, blk] @ H_inv[blk, blk]^{-1} = U_rest^T @ (U_bb^T)^{-1}!]
            try:
                # Solve U_bb^T @ z = err  =>  delta = U_rest^T @ z
                z = np.linalg.solve(u_bb.T, err)
                w_rot[r1:, :] -= u_rest.T @ z
            except np.linalg.LinAlgError:
                pass

    return pack_w3_bitplane_np(q_all), sc_all


def precompute_gptq_block64_schur_np(
    hessian: np.ndarray,
    *,
    damp_ratio: float = 0.01,
) -> np.ndarray:
    """Precompute per-block Schur compensation matrices `(n_blk, K, 64) float32` ONCE per layer.

    Rotates `hessian (K, K)` into block-64 Hadamard space (`H_rot = H_64 @ H @ H_64^T`),
    computes the upper-triangular Cholesky `U` of `H_rot^{-1}`, and packs
    `M[bi, (bi+1)*64:, :] = solve(U_bb, U_rest).T` (zeros above `(bi+1)*64`) so TPU-vectorized
    Block-GPTQ applies exact error compensation across all cold experts in one MXU matmul/block.
    """
    h_raw = np.asarray(hessian, dtype=np.float64)
    k_dim = int(h_raw.shape[0])
    if h_raw.shape != (k_dim, k_dim) or k_dim % W3_GROUP_SIZE != 0:
        raise ValueError(f"Expected square (K, K) Hessian with K % 64 == 0, got {h_raw.shape}")
    n_blk = k_dim // W3_GROUP_SIZE

    h_tmp = block_fwht_64_axis0_np(h_raw)
    h_rot = block_fwht_64_axis0_np(h_tmp.T).T
    diag_mean = float(np.mean(np.diag(h_rot)))
    damp = max(1e-8, float(damp_ratio) * max(diag_mean, 1e-8))
    h_damped = 0.5 * (h_rot + h_rot.T) + damp * np.eye(k_dim, dtype=np.float64)

    u_inv: np.ndarray | None = None
    for mult in (1.0, 4.0, 16.0, 64.0, 256.0):
        try:
            l_chol = np.linalg.cholesky(h_damped)
            l_inv = np.linalg.solve(l_chol, np.eye(k_dim, dtype=np.float64))
            h_inv = l_inv.T @ l_inv
            u_inv = np.linalg.cholesky(0.5 * (h_inv + h_inv.T)).T
            break
        except np.linalg.LinAlgError:
            h_damped = h_damped + (damp * mult) * np.eye(k_dim, dtype=np.float64)

    m_all = np.zeros((n_blk, k_dim, W3_GROUP_SIZE), dtype=np.float32)
    if u_inv is None:
        return m_all
    for bi in range(n_blk - 1):
        r0 = bi * W3_GROUP_SIZE
        r1 = r0 + W3_GROUP_SIZE
        u_bb = u_inv[r0:r1, r0:r1]
        u_rest = u_inv[r0:r1, r1:]
        try:
            # U_rest^T @ (U_bb^T)^{-1} = (U_bb^{-1} @ U_rest)^T
            m_all[bi, r1:, :] = np.linalg.solve(u_bb, u_rest).T.astype(np.float32)
        except np.linalg.LinAlgError:
            pass
    return m_all


def quantize_w3_bank_jax(
    w_bank: jax.Array,
    *,
    schur_mats: jax.Array | None = None,
    clip_factors: Sequence[float] = W3_MSE_CLIP_FACTORS,
) -> tuple[jax.Array, jax.Array]:
    """TPU-vectorized Block-64 Hadamard + Block-GPTQ + HIGGS Shape-Gain W3 quantizer on `(E, K, N)`.

    Matches `quantize_w3_hadamard_gptq_np` mathematically while running across all experts in parallel
    on TPU MXUs (~100x faster than scalar NumPy expert loops). Returns:
      - `packed_u8`: `(E, 3 * K // 8, N) uint8`
      - `scales_bf16`: `(E, pad8(K // 64), N) bfloat16`
    """
    e_cnt, k_dim, n_dim = int(w_bank.shape[0]), int(w_bank.shape[1]), int(w_bank.shape[2])
    if k_dim % W3_GROUP_SIZE != 0:
        raise ValueError(f"Expected K % 64 == 0, got {w_bank.shape}")
    n_blk = k_dim // W3_GROUP_SIZE

    # Exact Block-64 Hadamard along axis 1 (K)
    h64 = jnp.asarray(_H64_SIGN_F32_NP, dtype=jnp.float32) * jnp.float32(W3_INV_SQRT_64)
    w_rot0 = jnp.einsum(
        "ij,ebjn->ebin",
        h64,
        w_bank.astype(jnp.float32).reshape(e_cnt, n_blk, W3_GROUP_SIZE, n_dim),
        preferred_element_type=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
    ).reshape(e_cnt, k_dim, n_dim)

    factors = jnp.asarray(clip_factors, dtype=jnp.float32)  # (F,)

    def _quant_blk(w_b: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        # w_b: (E, 64, N) f32
        absmax = jnp.max(jnp.abs(w_b), axis=1)  # (E, N)
        base_sc = jnp.maximum(absmax / jnp.float32(W3_MIDPOINT_MAX), jnp.float32(1e-12))

        def _eval_factor(c_f):
            sc_try = jnp.maximum(base_sc * c_f, jnp.float32(1e-12))  # (E, N)
            q_code = jnp.clip(
                jnp.floor((w_b / sc_try[:, None, :] + jnp.float32(8.0)) * jnp.float32(0.5)),
                jnp.float32(0.0),
                jnp.float32(7.0),
            )
            q_mid = q_code * jnp.float32(2.0) - jnp.float32(7.0)
            num = jnp.sum(w_b * q_mid, axis=1)
            den = jnp.maximum(jnp.sum(q_mid * q_mid, axis=1), jnp.float32(1e-12))
            sc_opt = jnp.maximum(num / den, jnp.float32(1e-12))
            err = jnp.sum(jnp.square(w_b - q_mid * sc_opt[:, None, :]), axis=1)  # (E, N)
            return err, q_code.astype(jnp.uint8), sc_opt

        errs, qs, scs = jax.vmap(_eval_factor)(factors)  # (F, E, N), (F, E, 64, N), (F, E, N)
        best = jnp.argmin(errs, axis=0)  # (E, N)
        best_sc = jnp.take_along_axis(scs, best[None, :, :], axis=0)[0]
        best_q = jnp.take_along_axis(qs, best[None, :, None, :], axis=0)[0]  # (E, 64, N) uint8
        sc_bf16 = best_sc.astype(jnp.bfloat16)
        w_q = (best_q.astype(jnp.float32) * jnp.float32(2.0) - jnp.float32(7.0)) * sc_bf16.astype(jnp.float32)[:, None, :]
        return best_q, sc_bf16, w_q

    if schur_mats is None:
        # Pure Block-Hadamard + HIGGS (independent across blocks -> single vmap!)
        w_blks = w_rot0.reshape(e_cnt, n_blk, W3_GROUP_SIZE, n_dim).transpose(1, 0, 2, 3)
        q_blks, sc_blks, _ = jax.vmap(_quant_blk)(w_blks)  # (n_blk, E, 64, N), (n_blk, E, N)
        q_all = q_blks.transpose(1, 0, 2, 3).reshape(e_cnt, k_dim, n_dim)
        sc_all = sc_blks.transpose(1, 0, 2)  # (E, n_blk, N) bf16
    else:
        # Sequential Block-64 Cholesky GPTQ compensation via `lax.scan`
        m_arr = jnp.asarray(schur_mats, dtype=jnp.float32)  # (n_blk, K, 64)

        def _scan_blk(w_cur, inp):
            bi, m_bi = inp
            w_b = jax.lax.dynamic_slice(w_cur, (0, bi * W3_GROUP_SIZE, 0), (e_cnt, W3_GROUP_SIZE, n_dim))
            q_b, sc_b, w_q = _quant_blk(w_b)
            err = w_b - w_q  # (E, 64, N)
            delta = jnp.einsum(
                "kd,edn->ekn",
                m_bi,
                err,
                preferred_element_type=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
            )
            return w_cur - delta, (q_b, sc_b)

        _, (q_blks, sc_blks) = jax.lax.scan(
            _scan_blk,
            w_rot0,
            (jnp.arange(n_blk, dtype=jnp.int32), m_arr),
        )
        q_all = q_blks.transpose(1, 0, 2, 3).reshape(e_cnt, k_dim, n_dim)
        sc_all = sc_blks.transpose(1, 0, 2)  # (E, n_blk, N) bf16

    return pack_w3_bitplane_jax(q_all), pad_w4a8_scales_to_8(sc_all)


# ---------------------------------------------------------------------------
# 4. Mixed W3/W4 TP=4 Weight Containers & Export Hot/Cold Permutation
# ---------------------------------------------------------------------------
class W3A8TP4ColdExpertWeights(NamedTuple):
    """Per-chip (TP=4) packed `W3` Hadamard+GPTQ cold-expert weights (`0.375 B/elem`)."""

    w_gu_u8: jax.Array  # ([L,] E_cold, 3 * K // 8, 2 * I_loc) uint8
    w_gu_sc: jax.Array  # ([L,] E_cold, pad8(K // 64), 2 * I_loc) bf16
    w_dn_u8: jax.Array  # ([L,] E_cold, 3 * I_loc // 8, D) uint8
    w_dn_sc: jax.Array  # ([L,] E_cold, pad8(I_loc // 64), D) bf16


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
    w3_cold: W3A8TP4ColdExpertWeights
    layer_is_boundary: jax.Array
    layer_bank_idx: jax.Array


def plan_hot_cold_expert_permutation(
    activation_counts: np.ndarray,
    *,
    e_hot: int = DEFAULT_W4_HOT_EXPERTS,
) -> tuple[np.ndarray, float]:
    """Compute stable descending-frequency expert permutation placing top `e_hot` experts first.

    Returns `(perm (E_total,) int32, hot_route_coverage_fraction)`.
    """
    counts = np.asarray(activation_counts, dtype=np.float64).reshape(-1)
    n_exp = counts.shape[0]
    k_hot = max(0, min(int(e_hot), n_exp))
    # Stable descending argsort
    perm = np.argsort(-counts, kind="mergesort").astype(np.int32)
    total = float(np.sum(counts))
    cov = float(np.sum(counts[perm[:k_hot]]) / total) if total > 0.0 else (k_hot / max(1, n_exp))
    return perm, cov


def compute_mixed_w3w4_hbm_savings_bytes(
    *,
    num_layers: int = 48,
    num_experts: int = 384,
    k_dim: int = HIDDEN_SIZE,
    i_loc: int = 576,
    e_hot_middle: int = DEFAULT_W4_HOT_EXPERTS,
    num_boundary_layers: int = len(DEFAULT_W3_BOUNDARY_LAYERS),
    w4_group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    w3_group_size: int = W3_GROUP_SIZE,
) -> dict[str, Any]:
    """Compute exact per-chip and 4-chip HBM3 savings of Mixed W3/W4 TP=4 MoE vs pure W4."""
    n_mid = max(0, int(num_layers) - int(num_boundary_layers))
    e_cold = max(0, int(num_experts) - int(e_hot_middle))
    # Weight matrix elements per expert per chip: w_gu (K * 2 * I_loc) + w_dn (I_loc * K) = 3 * K * I_loc
    elems_per_expert = 3 * int(k_dim) * int(i_loc)
    w4_data_per_expert = elems_per_expert // 2  # 0.500 B/elem
    w3_data_per_expert = (elems_per_expert * 3) // 8  # 0.375 B/elem
    # Scale bytes per expert per chip (bf16 = 2 B, padded to multiple of 8 groups)
    w4_gu_g = ((int(k_dim) // int(w4_group_size) + 7) // 8) * 8
    w4_dn_g = ((int(i_loc) // int(w4_group_size) + 7) // 8) * 8
    w3_gu_g = ((int(k_dim) // int(w3_group_size) + 7) // 8) * 8
    w3_dn_g = ((int(i_loc) // int(w3_group_size) + 7) // 8) * 8
    w4_sc_per_expert = (w4_gu_g * 2 * int(i_loc) + w4_dn_g * int(k_dim)) * 2
    w3_sc_per_expert = (w3_gu_g * 2 * int(i_loc) + w3_dn_g * int(k_dim)) * 2

    delta_per_cold_expert = (w4_data_per_expert + w4_sc_per_expert) - (w3_data_per_expert + w3_sc_per_expert)
    total_cold_experts = n_mid * e_cold
    net_saved_per_chip = total_cold_experts * delta_per_cold_expert
    total_w4_per_chip = int(num_layers) * int(num_experts) * (w4_data_per_expert + w4_sc_per_expert)
    w3_fraction = total_cold_experts / max(1, int(num_layers) * int(num_experts))
    return {
        "w3_fraction": w3_fraction,
        "w4_total_gib_per_chip": total_w4_per_chip / (1024**3),
        "net_saved_bytes_per_chip": net_saved_per_chip,
        "net_saved_gib_per_chip": net_saved_per_chip / (1024**3),
        "net_saved_gib_4chips": (4 * net_saved_per_chip) / (1024**3),
        "avg_bits_per_weight": 4.0 * (1.0 - w3_fraction) + 3.0 * w3_fraction,
    }


def quantize_tp4_cold_experts_w3_hadamard_gptq(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    h_in: np.ndarray | None = None,
    x_calib: np.ndarray | None = None,
    h_mid: np.ndarray | None = None,
    mid_calib: np.ndarray | None = None,
    u_inv_in: np.ndarray | None = None,
    u_inv_mid: np.ndarray | None = None,
    damp_ratio: float = 0.01,
) -> W3A8TP4ColdExpertWeights:
    """Quantize a bank of `E_cold` TP=4 cold experts `(E_cold, K, I_loc)` / `(E_cold, I_loc, D)` to W3."""
    e_cold, k_dim, i_loc = w_gate.shape
    d_dim = w_down.shape[-1]
    w_gu_list = []
    w_gu_sc_list = []
    w_dn_list = []
    w_dn_sc_list = []

    for name, arr in (("h_in", h_in), ("x_calib", x_calib), ("h_mid", h_mid), ("mid_calib", mid_calib)):
        if arr is not None and np.asarray(arr).ndim == 3 and int(np.asarray(arr).shape[0]) != e_cold:
            raise ValueError(
                f"Expected 3D {name} leading dim == e_cold ({e_cold}), got {np.asarray(arr).shape}"
            )

    # Factor any shared 2D Gram matrix ONCE across all cold experts in this bank
    shared_in = (
        (h_in is not None or x_calib is not None)
        and (h_in is None or np.asarray(h_in).ndim == 2)
        and (x_calib is None or np.asarray(x_calib).ndim == 2)
    )
    shared_mid = (
        (h_mid is not None or mid_calib is not None)
        and (h_mid is None or np.asarray(h_mid).ndim == 2)
        and (mid_calib is None or np.asarray(mid_calib).ndim == 2)
    )
    eff_u_in_shared = (
        u_inv_in
        if u_inv_in is not None
        else (compute_w3_gptq_u_inv_np(hessian=h_in, x_calib=x_calib, damp_ratio=damp_ratio) if shared_in else None)
    )
    eff_u_mid_shared = (
        u_inv_mid
        if u_inv_mid is not None
        else (compute_w3_gptq_u_inv_np(hessian=h_mid, x_calib=mid_calib, damp_ratio=damp_ratio) if shared_mid else None)
    )

    for e in range(e_cold):
        # Match TP4 packed Gate+Up layout (`pack_tp4_gu_weights_jax` column ordering)
        w_gu_e = np.asarray(
            pack_tp4_gu_weights_jax(jnp.asarray(w_gate[e]), jnp.asarray(w_up[e])),
            dtype=np.float64,
        )  # (K, 2 * I_loc)
        if eff_u_in_shared is not None:
            gu_u8, gu_sc = quantize_w3_hadamard_gptq_np(w_gu_e, u_inv=eff_u_in_shared, damp_ratio=damp_ratio)
        else:
            h_e = h_in[e] if (h_in is not None and h_in.ndim == 3) else h_in
            x_e = x_calib[e] if (x_calib is not None and x_calib.ndim == 3) else x_calib
            gu_u8, gu_sc = quantize_w3_hadamard_gptq_np(
                w_gu_e, hessian=h_e, x_calib=x_e, damp_ratio=damp_ratio
            )
        if eff_u_mid_shared is not None:
            dn_u8, dn_sc = quantize_w3_hadamard_gptq_np(
                np.asarray(w_down[e], dtype=np.float64), u_inv=eff_u_mid_shared, damp_ratio=damp_ratio
            )
        else:
            hm_e = h_mid[e] if (h_mid is not None and h_mid.ndim == 3) else h_mid
            mc_e = mid_calib[e] if (mid_calib is not None and mid_calib.ndim == 3) else mid_calib
            dn_u8, dn_sc = quantize_w3_hadamard_gptq_np(
                np.asarray(w_down[e], dtype=np.float64), hessian=hm_e, x_calib=mc_e, damp_ratio=damp_ratio
            )
        w_gu_list.append(gu_u8)
        w_gu_sc_list.append(gu_sc)
        w_dn_list.append(dn_u8)
        w_dn_sc_list.append(dn_sc)

    gu_sc_arr = pad_w4a8_scales_to_8(jnp.asarray(np.stack(w_gu_sc_list, axis=0), dtype=jnp.bfloat16))
    dn_sc_arr = pad_w4a8_scales_to_8(jnp.asarray(np.stack(w_dn_sc_list, axis=0), dtype=jnp.bfloat16))
    return W3A8TP4ColdExpertWeights(
        w_gu_u8=jnp.asarray(np.stack(w_gu_list, axis=0), dtype=jnp.uint8),
        w_gu_sc=gu_sc_arr,
        w_dn_u8=jnp.asarray(np.stack(w_dn_list, axis=0), dtype=jnp.uint8),
        w_dn_sc=dn_sc_arr,
    )


def dequantize_w4a8_tp4_gu_dn_np(
    w_gu_i4: np.ndarray | jax.Array,
    w_gu_sc: np.ndarray | jax.Array,
    w_dn_i4: np.ndarray | jax.Array,
    w_dn_sc: np.ndarray | jax.Array,
    *,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize one layer of TP=4 `W4A8` weights `(E, K, 2*I_loc)` & `(E, I_loc, D)` to float32."""
    gu_i4 = np.asarray(w_gu_i4, dtype=np.float32)
    gu_sc = np.asarray(w_gu_sc, dtype=np.float32)
    dn_i4 = np.asarray(w_dn_i4, dtype=np.float32)
    dn_sc = np.asarray(w_dn_sc, dtype=np.float32)

    e_cnt, k_dim, n_gu = gu_i4.shape
    i_loc = dn_i4.shape[1]
    d_dim = dn_i4.shape[2]
    n_g_gu = k_dim // int(group_size)
    n_g_dn = i_loc // int(group_size)
    if k_dim % int(group_size) != 0 or i_loc % int(group_size) != 0:
        raise ValueError(
            f"W4 group_size={group_size} must divide K={k_dim} and I_loc={i_loc}"
        )

    w_gu = (
        gu_i4.reshape(e_cnt, n_g_gu, int(group_size), n_gu)
        * gu_sc[:, :n_g_gu, None, :]
    ).reshape(e_cnt, k_dim, n_gu)
    w_dn = (
        dn_i4.reshape(e_cnt, n_g_dn, int(group_size), d_dim)
        * dn_sc[:, :n_g_dn, None, :]
    ).reshape(e_cnt, i_loc, d_dim)
    return w_gu, w_dn


def _gather_cold_calib_by_source_ids(
    arr: np.ndarray | None,
    cold_ids_np: np.ndarray,
    num_experts: int,
    name: str,
) -> np.ndarray | None:
    """Gather rank-3 expert-indexed calibration stats using the same source expert IDs as cold weights."""
    if arr is None:
        return None
    a = np.asarray(arr)
    if a.ndim == 3:
        if int(a.shape[0]) != int(num_experts):
            raise ValueError(
                f"Expected rank-3 {name} leading dim == num_experts ({num_experts}), got {a.shape}"
            )
        return a[cold_ids_np]
    return a


def quantize_tp4_cold_experts_w3_from_gu_dn(
    w_gu: np.ndarray,
    w_dn: np.ndarray,
    *,
    h_in: np.ndarray | None = None,
    x_calib: np.ndarray | None = None,
    h_mid: np.ndarray | None = None,
    mid_calib: np.ndarray | None = None,
    u_inv_in: np.ndarray | None = None,
    u_inv_mid: np.ndarray | None = None,
    damp_ratio: float = 0.01,
) -> W3A8TP4ColdExpertWeights:
    """Quantize `(E_cold, K, 2*I_loc)` packed Gate+Up and `(E_cold, I_loc, D)` Down to W3."""
    e_cold = int(w_gu.shape[0])
    w_gu_list = []
    w_gu_sc_list = []
    w_dn_list = []
    w_dn_sc_list = []

    for name, arr in (("h_in", h_in), ("x_calib", x_calib), ("h_mid", h_mid), ("mid_calib", mid_calib)):
        if arr is not None and np.asarray(arr).ndim == 3 and int(np.asarray(arr).shape[0]) != e_cold:
            raise ValueError(
                f"Expected 3D {name} leading dim == e_cold ({e_cold}), got {np.asarray(arr).shape}"
            )

    shared_in = (
        (h_in is not None or x_calib is not None)
        and (h_in is None or np.asarray(h_in).ndim == 2)
        and (x_calib is None or np.asarray(x_calib).ndim == 2)
    )
    shared_mid = (
        (h_mid is not None or mid_calib is not None)
        and (h_mid is None or np.asarray(h_mid).ndim == 2)
        and (mid_calib is None or np.asarray(mid_calib).ndim == 2)
    )
    eff_u_in_shared = (
        u_inv_in
        if u_inv_in is not None
        else (compute_w3_gptq_u_inv_np(hessian=h_in, x_calib=x_calib, damp_ratio=damp_ratio) if shared_in else None)
    )
    eff_u_mid_shared = (
        u_inv_mid
        if u_inv_mid is not None
        else (compute_w3_gptq_u_inv_np(hessian=h_mid, x_calib=mid_calib, damp_ratio=damp_ratio) if shared_mid else None)
    )

    for e in range(e_cold):
        if eff_u_in_shared is not None:
            gu_u8, gu_sc = quantize_w3_hadamard_gptq_np(
                np.asarray(w_gu[e], dtype=np.float64), u_inv=eff_u_in_shared, damp_ratio=damp_ratio
            )
        else:
            h_e = h_in[e] if (h_in is not None and h_in.ndim == 3) else h_in
            x_e = x_calib[e] if (x_calib is not None and x_calib.ndim == 3) else x_calib
            gu_u8, gu_sc = quantize_w3_hadamard_gptq_np(
                np.asarray(w_gu[e], dtype=np.float64), hessian=h_e, x_calib=x_e, damp_ratio=damp_ratio
            )
        if eff_u_mid_shared is not None:
            dn_u8, dn_sc = quantize_w3_hadamard_gptq_np(
                np.asarray(w_dn[e], dtype=np.float64), u_inv=eff_u_mid_shared, damp_ratio=damp_ratio
            )
        else:
            hm_e = h_mid[e] if (h_mid is not None and h_mid.ndim == 3) else h_mid
            mc_e = mid_calib[e] if (mid_calib is not None and mid_calib.ndim == 3) else mid_calib
            dn_u8, dn_sc = quantize_w3_hadamard_gptq_np(
                np.asarray(w_dn[e], dtype=np.float64), hessian=hm_e, x_calib=mc_e, damp_ratio=damp_ratio
            )
        w_gu_list.append(gu_u8)
        w_gu_sc_list.append(gu_sc)
        w_dn_list.append(dn_u8)
        w_dn_sc_list.append(dn_sc)

    gu_sc_arr = pad_w4a8_scales_to_8(jnp.asarray(np.stack(w_gu_sc_list, axis=0), dtype=jnp.bfloat16))
    dn_sc_arr = pad_w4a8_scales_to_8(jnp.asarray(np.stack(w_dn_sc_list, axis=0), dtype=jnp.bfloat16))
    return W3A8TP4ColdExpertWeights(
        w_gu_u8=jnp.asarray(np.stack(w_gu_list, axis=0), dtype=jnp.uint8),
        w_gu_sc=gu_sc_arr,
        w_dn_u8=jnp.asarray(np.stack(w_dn_list, axis=0), dtype=jnp.uint8),
        w_dn_sc=dn_sc_arr,
    )


def convert_w4a8_tp4_stack_to_mixed_w3w4(
    w4_stack: W4A8TP4ExpertWeights,
    *,
    boundary_layers: Sequence[int] = DEFAULT_W3_BOUNDARY_LAYERS,
    e_hot: int = DEFAULT_W4_HOT_EXPERTS,
    routing_counts: np.ndarray | None = None,
    group_size_w4: int = W4A8_DEFAULT_GROUP_SIZE,
    h_in_by_layer: dict[int, np.ndarray] | None = None,
    x_calib_by_layer: dict[int, np.ndarray] | None = None,
    h_mid_by_layer: dict[int, np.ndarray] | None = None,
    mid_calib_by_layer: dict[int, np.ndarray] | None = None,
    u_inv_in_by_layer: dict[int, np.ndarray | None] | None = None,
    u_inv_mid_by_layer: dict[int, np.ndarray | None] | None = None,
    damp_ratio: float = 0.01,
) -> tuple[MixedW3W4TP4ExpertWeights, np.ndarray]:
    """Convert one chip's stacked `(L, E, ...)` `W4A8TP4ExpertWeights` into `MixedW3W4TP4ExpertWeights`.

    Returns `(mixed_weights, perms_L_E)` where `perms_L_E[l]` is the expert permutation applied to
    layer `l` (identity on boundary layers; descending hot->cold permutation on middle layers), so
    the caller can permute `router_w` / `router_b` identically.
    """
    num_layers = int(w4_stack.w_gu_i4.shape[0])
    num_experts = int(w4_stack.w_gu_i4.shape[1])
    k_hot = int(e_hot)
    if k_hot <= 0 or k_hot >= num_experts:
        raise ValueError(f"e_hot must be in 1..{num_experts - 1}, got {k_hot}")

    b_set = {int(l) for l in boundary_layers if 0 <= int(l) < num_layers}
    if not b_set or len(b_set) >= num_layers:
        raise ValueError(
            f"Need at least 1 boundary layer and 1 middle layer for L={num_layers}; got boundary_layers={sorted(b_set)}"
        )

    b_layers = [l for l in range(num_layers) if l in b_set]
    m_layers = [l for l in range(num_layers) if l not in b_set]

    layer_is_boundary = np.zeros((num_layers,), dtype=np.bool_)
    layer_bank_idx = np.zeros((num_layers,), dtype=np.int32)
    perms = np.broadcast_to(np.arange(num_experts, dtype=np.int32)[None, :], (num_layers, num_experts)).copy()

    for idx_b, l in enumerate(b_layers):
        layer_is_boundary[l] = True
        layer_bank_idx[l] = idx_b
    for idx_m, l in enumerate(m_layers):
        layer_is_boundary[l] = False
        layer_bank_idx[l] = idx_m

    # Boundary layers: zero modification, slice directly from W4 stack
    b_idx_arr = jnp.asarray(b_layers, dtype=jnp.int32)
    w4_boundary = W4A8TP4ExpertWeights(
        w_gu_i4=w4_stack.w_gu_i4[b_idx_arr],
        w_gu_sc=w4_stack.w_gu_sc[b_idx_arr],
        w_dn_i4=w4_stack.w_dn_i4[b_idx_arr],
        w_dn_sc=w4_stack.w_dn_sc[b_idx_arr],
    )

    hot_gu_i4, hot_gu_sc, hot_dn_i4, hot_dn_sc = [], [], [], []
    cold_gu_u8, cold_gu_sc, cold_dn_u8, cold_dn_sc = [], [], [], []

    for l in m_layers:
        if routing_counts is not None:
            perm, _ = plan_hot_cold_expert_permutation(routing_counts[l], e_hot=k_hot)
        else:
            perm = np.arange(num_experts, dtype=np.int32)
        perms[l] = perm
        hot_ids = jnp.asarray(perm[:k_hot], dtype=jnp.int32)
        cold_ids_np = np.asarray(perm[k_hot:], dtype=np.int32)
        cold_ids = jnp.asarray(cold_ids_np, dtype=jnp.int32)

        hot_gu_i4.append(w4_stack.w_gu_i4[l, hot_ids])
        hot_gu_sc.append(w4_stack.w_gu_sc[l, hot_ids])
        hot_dn_i4.append(w4_stack.w_dn_i4[l, hot_ids])
        hot_dn_sc.append(w4_stack.w_dn_sc[l, hot_ids])

        w_gu_cold_f32, w_dn_cold_f32 = dequantize_w4a8_tp4_gu_dn_np(
            w4_stack.w_gu_i4[l, cold_ids],
            w4_stack.w_gu_sc[l, cold_ids],
            w4_stack.w_dn_i4[l, cold_ids],
            w4_stack.w_dn_sc[l, cold_ids],
            group_size=group_size_w4,
        )
        h_in_l = _gather_cold_calib_by_source_ids(
            (h_in_by_layer.get(l) if h_in_by_layer else None), cold_ids_np, num_experts, f"h_in[{l}]"
        )
        x_cal_l = _gather_cold_calib_by_source_ids(
            (x_calib_by_layer.get(l) if x_calib_by_layer else None), cold_ids_np, num_experts, f"x_calib[{l}]"
        )
        h_mid_l = _gather_cold_calib_by_source_ids(
            (h_mid_by_layer.get(l) if h_mid_by_layer else None), cold_ids_np, num_experts, f"h_mid[{l}]"
        )
        mid_cal_l = _gather_cold_calib_by_source_ids(
            (mid_calib_by_layer.get(l) if mid_calib_by_layer else None), cold_ids_np, num_experts, f"mid_calib[{l}]"
        )
        w3_l = quantize_tp4_cold_experts_w3_from_gu_dn(
            w_gu_cold_f32,
            w_dn_cold_f32,
            h_in=h_in_l,
            x_calib=x_cal_l,
            h_mid=h_mid_l,
            mid_calib=mid_cal_l,
            u_inv_in=(u_inv_in_by_layer.get(l) if u_inv_in_by_layer else None),
            u_inv_mid=(u_inv_mid_by_layer.get(l) if u_inv_mid_by_layer else None),
            damp_ratio=damp_ratio,
        )
        cold_gu_u8.append(w3_l.w_gu_u8)
        cold_gu_sc.append(w3_l.w_gu_sc)
        cold_dn_u8.append(w3_l.w_dn_u8)
        cold_dn_sc.append(w3_l.w_dn_sc)

    w4_hot = W4A8TP4ExpertWeights(
        w_gu_i4=jnp.stack(hot_gu_i4, axis=0),
        w_gu_sc=jnp.stack(hot_gu_sc, axis=0),
        w_dn_i4=jnp.stack(hot_dn_i4, axis=0),
        w_dn_sc=jnp.stack(hot_dn_sc, axis=0),
    )
    w3_cold = W3A8TP4ColdExpertWeights(
        w_gu_u8=jnp.stack(cold_gu_u8, axis=0),
        w_gu_sc=jnp.stack(cold_gu_sc, axis=0),
        w_dn_u8=jnp.stack(cold_dn_u8, axis=0),
        w_dn_sc=jnp.stack(cold_dn_sc, axis=0),
    )
    mixed = MixedW3W4TP4ExpertWeights(
        w4_boundary=w4_boundary,
        w4_hot=w4_hot,
        w3_cold=w3_cold,
        layer_is_boundary=jnp.asarray(layer_is_boundary, dtype=jnp.bool_),
        layer_bank_idx=jnp.asarray(layer_bank_idx, dtype=jnp.int32),
    )
    return mixed, perms


# ---------------------------------------------------------------------------
# 5. Reference & TPU v5p Mosaic Pallas Kernels for W3A8 Hadamard Cold Bank
# ---------------------------------------------------------------------------
def _unpack_tp4_gu_cols_ref(gu_out: jax.Array, i_loc: int) -> tuple[jax.Array, jax.Array]:
    """Invert `pack_tp4_gu_weights_jax` column packing on `(..., 2 * I_loc)`."""
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    if tail_cols == 0:
        return gu_out[..., :i_loc], gu_out[..., i_loc:]
    g_main = gu_out[..., :main_cols]
    u_main = gu_out[..., main_cols : 2 * main_cols]
    g_tail = gu_out[..., 2 * main_cols : 2 * main_cols + tail_cols]
    u_tail = gu_out[..., 2 * main_cols + tail_cols :]
    return jnp.concatenate([g_main, g_tail], axis=-1), jnp.concatenate([u_main, u_tail], axis=-1)


def w3a8_moe_tp4_ref(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    weights: W3A8TP4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    axis_name: str | None = None,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Exact pure-JAX reference for `W3A8` Block-64 Hadamard TP=4 cold-expert bank."""
    is_4d = weights.w_gu_u8.ndim == 4
    if is_4d:
        li = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32)
        w_gu_u8 = weights.w_gu_u8[li]
        w_gu_sc = weights.w_gu_sc[li]
        w_dn_u8 = weights.w_dn_u8[li]
        w_dn_sc = weights.w_dn_sc[li]
    else:
        w_gu_u8 = weights.w_gu_u8
        w_gu_sc = weights.w_gu_sc
        w_dn_u8 = weights.w_dn_u8
        w_dn_sc = weights.w_dn_sc

    n_tok, k_dim = x.shape
    e_cold = int(w_gu_u8.shape[0])
    n_gu = int(w_gu_u8.shape[-1])
    i_loc = n_gu // 2
    d_dim = int(w_dn_u8.shape[-1])
    n_g_gu = k_dim // W3_GROUP_SIZE
    n_g_dn = i_loc // W3_GROUP_SIZE

    x_rot = block_fwht_64_last(x, dtype=jnp.bfloat16)
    x_i8, x_sc = dynamic_quantize_activations_i8(x_rot)  # (T, K) int8, (T,) f32

    w_gu_i8 = unpack_w3_bitplane_i8(w_gu_u8)  # (E_cold, K, 2*I_loc) int8
    w_dn_i8 = unpack_w3_bitplane_i8(w_dn_u8)  # (E_cold, I_loc, D) int8

    valid_route = (topk_ids >= 0) & (topk_ids < e_cold)
    safe_ids = jnp.where(valid_route, topk_ids, 0)
    safe_rw = jnp.where(valid_route, topk_weights.astype(jnp.float32), 0.0)

    def _one_token(xi8_t, xsc_t, ids_t, rw_t):
        def _one_slot(e_id, rw_e):
            # Gate+Up in rotated K space with group=64 scales
            wg = w_gu_i8[e_id].reshape(n_g_gu, W3_GROUP_SIZE, n_gu)
            wsc = w_gu_sc[e_id, :n_g_gu, :].astype(jnp.float32)
            xg = xi8_t.reshape(n_g_gu, W3_GROUP_SIZE)
            dots = jnp.einsum("gk,gkn->gn", xg.astype(jnp.int32), wg.astype(jnp.int32)).astype(jnp.float32)
            gu_f32 = jnp.sum(dots * wsc, axis=0) * xsc_t  # (2*I_loc,)
            g_f32, u_f32 = _unpack_tp4_gu_cols_ref(gu_f32, i_loc)
            mid_bf16 = situ_activation(g_f32, u_f32, beta=situ_beta, linear_beta=situ_linear_beta)
            # Rotate intermediate activation by H_64 in FP32 and quantize/round matching deployed Pallas arithmetic
            mid_rot_f32 = block_fwht_64_last(mid_bf16[None, :], dtype=jnp.float32)
            mid_am = jnp.max(jnp.abs(mid_rot_f32), axis=-1, keepdims=True)
            mid_sc = jnp.maximum(mid_am * jnp.float32(1.0 / 127.0), jnp.float32(1e-12))
            mi8 = jnp.clip(
                jnp.rint(mid_rot_f32 / mid_sc), jnp.float32(-127.0), jnp.float32(127.0)
            ).astype(jnp.int8)
            wd = w_dn_i8[e_id].reshape(n_g_dn, W3_GROUP_SIZE, d_dim)
            dsc = w_dn_sc[e_id, :n_g_dn, :].astype(jnp.float32)
            mg = mi8[0].reshape(n_g_dn, W3_GROUP_SIZE)
            dn_dots = jnp.einsum("gk,gkd->gd", mg.astype(jnp.int32), wd.astype(jnp.int32)).astype(jnp.float32)
            dn_acc = jnp.sum(dn_dots * dsc, axis=0)
            route_bf16 = (dn_acc * (mid_sc[0, 0] * rw_e)).astype(jnp.bfloat16)
            return route_bf16.astype(jnp.float32)

        outs = jax.vmap(_one_slot)(ids_t, rw_t)
        return jnp.sum(outs, axis=0).astype(jnp.bfloat16)

    has_cold = jnp.any(valid_route)
    out_loc = jax.lax.cond(
        has_cold,
        lambda _: jax.vmap(_one_token)(x_i8, x_sc, safe_ids, safe_rw),
        lambda _: jnp.zeros((n_tok, d_dim), dtype=jnp.bfloat16),
        None,
    )
    if axis_name is not None:
        return jax.lax.psum(out_loc, axis_name=axis_name)
    return out_loc


def w3a8_moe_tp4_pallas(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    weights: W3A8TP4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    max_tiles: int | None = None,
    tile_rows: int | None = None,
    axis_name: str | None = None,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    interpret: bool = False,
) -> jax.Array:
    """TPU v5p Mosaic Pallas `W3A8` Block-64 Hadamard MoE kernel (`0.375 B/elem` bit-plane unpack).

    Executes fused Gate+Up (`W3 -> int8` bit-plane unpack -> `INT8xINT8->INT32` MXU) -> SiTU ->
    in-VMEM `H_64` block-Hadamard -> dynamic INT8 quant -> Down (`W3 -> int8` -> `INT8xINT8->INT32`
    MXU) -> router-weight scale across deduplicated cold-expert tiles.
    """
    is_4d = weights.w_gu_u8.ndim == 4
    if is_4d:
        li = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32)
        w_gu_u8_3d = weights.w_gu_u8[li]
        w_gu_sc_3d = weights.w_gu_sc[li]
        w_dn_u8_3d = weights.w_dn_u8[li]
        w_dn_sc_3d = weights.w_dn_sc[li]
    else:
        w_gu_u8_3d = weights.w_gu_u8
        w_gu_sc_3d = weights.w_gu_sc
        w_dn_u8_3d = weights.w_dn_u8
        w_dn_sc_3d = weights.w_dn_sc

    n_tok, k_dim = int(x.shape[0]), int(x.shape[1])
    e_cold = int(w_gu_u8_3d.shape[0])
    n_gu = int(w_gu_u8_3d.shape[-1])
    i_loc = n_gu // 2
    d_dim = int(w_dn_u8_3d.shape[-1])
    n_g_gu = k_dim // W3_GROUP_SIZE
    n_g_dn = i_loc // W3_GROUP_SIZE
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    bm = int(tile_rows) if tile_rows is not None else _choose_tp4_tile_rows(n_tok)
    if bm % 8 != 0:
        bm = ((bm + 7) // 8) * 8

    # 1. Determine active cold routes and worst-case tile capacity from cold tile height `bm` & `e_cold`
    k_top = int(topk_ids.shape[1])
    valid_cold = (topk_ids >= 0) & (topk_ids < e_cold) & (topk_weights.astype(jnp.float32) > 0.0)
    worst_tiles = choose_moe_max_tiles(n_tok, k_top, e_cold, tile_rows=bm)
    eff_max_tiles = worst_tiles if max_tiles is None else max(int(max_tiles), worst_tiles)

    def _run_cold_bank(_):
        # Online Block-64 Hadamard rotation on token input + per-token INT8 quantization
        x_rot = block_fwht_64_last(x, dtype=jnp.bfloat16)
        x_i8, x_sc = dynamic_quantize_activations_i8(x_rot)  # (T, K) int8, (T,) f32

        # Pack active cold-expert token tiles (masking out hot/invalid expert IDs)
        cold_ids = jnp.where(valid_cold, topk_ids, jnp.int32(-1))
        cold_w = jnp.where(valid_cold, topk_weights.astype(jnp.float32), jnp.float32(0.0))

        (
            tile_x_i8,
            tile_x_sc,
            tile_rw_f32,
            tile_exp_ids,
            n_tiles_arr,
            _u_eid,
            _u_t0,
            _u_cnt,
            _n_runs,
            tok_slot_idx,
            tok_slot_valid,
        ) = fast_pack_tp4_tiles_with_inv(
            x_i8,
            x_sc,
            cold_ids,
            cold_w,
            n_experts=e_cold,
            max_tiles=eff_max_tiles,
            tile_rows=bm,
        )

        h64_bf16 = get_h64_sign_bf16()
        bn_dn = 512 if (d_dim % 512 == 0) else (256 if (d_dim % 256 == 0) else 128)
        n_dn_chunks = d_dim // bn_dn
        k_gu_packed = n_g_gu * 24
        k_dn_packed = n_g_dn * 24
        gu_sc_rows = int(w_gu_sc_3d.shape[-2])
        dn_sc_rows = int(w_dn_sc_3d.shape[-2])

        tile_x_sc_vmem = jnp.broadcast_to(tile_x_sc.astype(jnp.float32)[:, :, None], (eff_max_tiles, bm, 128))
        tile_rw_vmem = jnp.broadcast_to(tile_rw_f32.astype(jnp.float32)[:, :, None], (eff_max_tiles, bm, 128))

        def _w3_moe_kernel(
            exp_smem,
            ntiles_smem,
            x_ref,        # (1, bm, K) int8
            xsc_ref,      # (1, bm, 128) f32
            rw_ref,       # (1, bm, 128) f32
            wgu_ref,      # (1, k_gu_packed, 2*I_loc) uint8
            wgusc_ref,    # (1, gu_sc_rows, 2*I_loc) bf16
            wdn_ref,      # (1, k_dn_packed, D) uint8
            wdnsc_ref,    # (1, dn_sc_rows, D) bf16
            h64_ref,      # (64, 64) bf16
            out_ref,      # (1, bm, D) bf16
        ):
            t = pl.program_id(0)
            n_active = ntiles_smem[0]

            @pl.when(t < n_active)
            def _run_tile():
                xsc_col = xsc_ref[0, :, :1]  # (bm, 1) f32
                rw_col = rw_ref[0, :, :1]    # (bm, 1) f32
                gu_acc = jnp.zeros((bm, n_gu), dtype=jnp.float32)

                # 1. Stream W3 Gate+Up across 64-row groups (bit-plane unpack -> INT8xINT8 MXU -> group scale)
                for g in range(n_g_gu):
                    x_g = x_ref[0, :, pl.ds(g * W3_GROUP_SIZE, W3_GROUP_SIZE)]  # (bm, 64) int8
                    p_g = wgu_ref[0, pl.ds(g * 24, 24), :]  # (24, 2*I_loc) uint8
                    w_g = unpack_w3_bitplane_block64_i8(p_g)  # (64, 2*I_loc) int8
                    dot_g = jax.lax.dot_general(
                        x_g,
                        w_g,
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.int32,
                    ).astype(jnp.float32)
                    sc_blk = wgusc_ref[0, pl.ds((g // 8) * 8, 8), :].astype(jnp.float32)
                    row_gu = jax.lax.broadcasted_iota(jnp.int32, (8, n_gu), 0)
                    sc_g = jnp.sum(jnp.where(row_gu == (g % 8), sc_blk, jnp.float32(0.0)), axis=0, keepdims=True)
                    gu_acc = gu_acc + dot_g * sc_g

                gu_acc = gu_acc * xsc_col

                # 2. Exact SiTU activation on packed TP4 Gate+Up columns
                if tail_cols == 0:
                    g_f32 = gu_acc[:, :i_loc]
                    u_f32 = gu_acc[:, i_loc:]
                else:
                    g_f32 = jnp.concatenate(
                        [gu_acc[:, :main_cols], gu_acc[:, 2 * main_cols : 2 * main_cols + tail_cols]],
                        axis=1,
                    )
                    u_f32 = jnp.concatenate(
                        [gu_acc[:, main_cols : 2 * main_cols], gu_acc[:, 2 * main_cols + tail_cols :]],
                        axis=1,
                    )
                mid_bf16 = situ_activation(g_f32, u_f32, beta=situ_beta, linear_beta=situ_linear_beta)

                # 3. In-VMEM Block-64 Hadamard rotation on `mid_bf16` (`I_loc = n_g_dn * 64`) + INT8 quant
                h64 = h64_ref[...]  # (64, 64) bf16
                rot_chunks = []
                for g in range(n_g_dn):
                    m_g = mid_bf16[:, g * W3_GROUP_SIZE : (g + 1) * W3_GROUP_SIZE]  # (bm, 64) bf16
                    r_g = (
                        jax.lax.dot_general(
                            m_g,
                            h64,
                            dimension_numbers=(((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        * jnp.float32(W3_INV_SQRT_64)
                    )
                    rot_chunks.append(r_g)
                mid_rot_f32 = jnp.concatenate(rot_chunks, axis=1)  # (bm, I_loc) f32
                mid_am = jnp.max(jnp.abs(mid_rot_f32), axis=1, keepdims=True)
                mid_sc = jnp.maximum(mid_am * jnp.float32(1.0 / 127.0), jnp.float32(1e-12))
                mid_i8 = jnp.clip(
                    jnp.rint(mid_rot_f32 / mid_sc), jnp.float32(-127.0), jnp.float32(127.0)
                ).astype(jnp.int8)

                # 4. Stream W3 Down across `D` column chunks (`bn_dn`) & `64`-row groups + router weight
                scale_row = mid_sc * rw_col  # (bm, 1) f32
                for ci in range(n_dn_chunks):
                    c0 = ci * bn_dn
                    dn_acc = jnp.zeros((bm, bn_dn), dtype=jnp.float32)
                    for g in range(n_g_dn):
                        m_g = mid_i8[:, g * W3_GROUP_SIZE : (g + 1) * W3_GROUP_SIZE]  # (bm, 64) int8
                        p_g = wdn_ref[0, pl.ds(g * 24, 24), pl.ds(c0, bn_dn)]  # (24, bn_dn) uint8
                        w_g = unpack_w3_bitplane_block64_i8(p_g)  # (64, bn_dn) int8
                        dot_g = jax.lax.dot_general(
                            m_g,
                            w_g,
                            dimension_numbers=(((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.int32,
                        ).astype(jnp.float32)
                        sc_row = wdnsc_ref[0, pl.ds((g // 8) * 8, 8), pl.ds(c0, bn_dn)].astype(jnp.float32)
                        row_i = jax.lax.broadcasted_iota(jnp.int32, (8, bn_dn), 0)
                        sc_g = jnp.sum(jnp.where(row_i == (g % 8), sc_row, jnp.float32(0.0)), axis=0, keepdims=True)
                        dn_acc = dn_acc + dot_g * sc_g
                    out_ref[0, :, pl.ds(c0, bn_dn)] = (dn_acc * scale_row).astype(jnp.bfloat16)

        eff_interp = bool(interpret) or _is_tpu_interpret_mode(False)
        safe_exp = jnp.clip(tile_exp_ids, 0, max(0, e_cold - 1)).astype(jnp.int32)
        n_act_grid = jnp.minimum(jnp.maximum(n_tiles_arr, jnp.int32(1)), jnp.int32(eff_max_tiles))
        ntiles_1 = n_act_grid.reshape((1,))

        in_specs = [
            pl.BlockSpec((1, bm, k_dim), lambda t, exp, nt: (t, 0, 0)),
            pl.BlockSpec((1, bm, 128), lambda t, exp, nt: (t, 0, 0)),
            pl.BlockSpec((1, bm, 128), lambda t, exp, nt: (t, 0, 0)),
            pl.BlockSpec((1, k_gu_packed, n_gu), lambda t, exp, nt: (exp[t], 0, 0)),
            pl.BlockSpec((1, gu_sc_rows, n_gu), lambda t, exp, nt: (exp[t], 0, 0)),
            pl.BlockSpec((1, k_dn_packed, d_dim), lambda t, exp, nt: (exp[t], 0, 0)),
            pl.BlockSpec((1, dn_sc_rows, d_dim), lambda t, exp, nt: (exp[t], 0, 0)),
            pl.BlockSpec((64, 64), lambda t, exp, nt: (0, 0)),
        ]
        out_spec = pl.BlockSpec((1, bm, d_dim), lambda t, exp, nt: (t, 0, 0))
        tile_out = pl.pallas_call(
            _w3_moe_kernel,
            out_shape=jax.ShapeDtypeStruct((eff_max_tiles, bm, d_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(n_act_grid,),
                in_specs=in_specs,
                out_specs=out_spec,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=(not eff_interp),
            ),
            interpret=eff_interp,
            name="inkling2_v5p_w3a8_hadamard_moe_tp4",
        )(
            safe_exp,
            ntiles_1,
            tile_x_i8,
            tile_x_sc_vmem,
            tile_rw_vmem,
            w_gu_u8_3d,
            w_gu_sc_3d,
            w_dn_u8_3d,
            w_dn_sc_3d,
            h64_bf16,
        )

        # Scatter-reduce active tile outputs back to `(T, D)` (keep invalid gathers inside initialized active tiles)
        flat_out = tile_out.reshape(eff_max_tiles * bm, d_dim).astype(jnp.float32)
        active_slots = jnp.maximum(n_act_grid * jnp.int32(bm), jnp.int32(1))
        safe_slot_idx = jnp.where(
            tok_slot_valid,
            tok_slot_idx,
            (jnp.arange(n_tok * k_top, dtype=jnp.int32).reshape(n_tok, k_top)) % active_slots,
        )
        gathered = jnp.where(tok_slot_valid[:, :, None], flat_out[safe_slot_idx], jnp.float32(0.0))
        return jnp.sum(gathered, axis=1).astype(jnp.bfloat16)

    out_loc = jax.lax.cond(
        jnp.any(valid_cold),
        _run_cold_bank,
        lambda _: jnp.zeros((n_tok, d_dim), dtype=jnp.bfloat16),
        None,
    )
    if axis_name is not None:
        return jax.lax.psum(out_loc, axis_name=axis_name)
    return out_loc


def _should_use_fast_w3(use_fast_w3: bool | None) -> bool:
    if use_fast_w3 is not None:
        return bool(use_fast_w3)
    import os

    return os.environ.get("TORAD_W3A8_FAST_PALLAS", "1") != "0"


def moe_tp4_mixed_w3w4_forward(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    layer_weights: MixedW3W4TP4LayerWeights,
    *,
    group_size_w4: int = W4A8_DEFAULT_GROUP_SIZE,
    cold_gu_group_size: int | None = None,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    use_pallas: bool | None = None,
    use_fast_w3: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Unified Mixed W3/W4 TP=4 MoE forward: exact W4 on hot experts + W3 Hadamard on cold experts.

    Executes at most ONE `psum` across `axis_name` after summing hot + cold partial outputs.
    """
    e_hot = int(layer_weights.e_hot)
    if layer_weights.w3_cold is None:
        return moe_tp4_w4a8_forward(
            x,
            topk_ids,
            topk_weights,
            layer_weights.w4_hot,
            group_size=group_size_w4,
            axis_name=axis_name,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_pallas=use_pallas,
        )

    eff_pallas = (_is_tpu_backend() or bool(interpret) or _is_tpu_interpret_mode(False)) if use_pallas is None else bool(use_pallas)
    if hasattr(layer_weights.w3_cold, "w_gu_u32"):
        from models.inkling2_small.kernels.w3a8_odd4_fused_pallas import (
            mixed_w3w4_odd4_tp4_forward,
        )

        return mixed_w3w4_odd4_tp4_forward(
            x,
            topk_ids,
            topk_weights,
            layer_weights.w4_hot,
            layer_weights.w3_cold,
            layer_idx=None,
            group_size_w4=group_size_w4,
            cold_gu_group_size=cold_gu_group_size,
            axis_name=axis_name,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            interpret=(bool(interpret) or not eff_pallas),
        )

    is_hot = (topk_ids >= 0) & (topk_ids < e_hot)
    is_cold = topk_ids >= e_hot
    hot_ids = jnp.where(is_hot, topk_ids, jnp.int32(-1))
    hot_w = jnp.where(is_hot, topk_weights, jnp.asarray(0.0, dtype=topk_weights.dtype))
    cold_ids = jnp.where(is_cold, topk_ids - jnp.int32(e_hot), jnp.int32(-1))
    cold_w = jnp.where(is_cold, topk_weights, jnp.asarray(0.0, dtype=topk_weights.dtype))

    out_hot = moe_tp4_w4a8_forward(
        x,
        hot_ids,
        hot_w,
        layer_weights.w4_hot,
        group_size=group_size_w4,
        axis_name=None,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        use_pallas=use_pallas,
    )

    has_cold = jnp.any(is_cold & (topk_weights.astype(jnp.float32) > 0.0))

    def _add_cold(_):
        if eff_pallas:
            if _should_use_fast_w3(use_fast_w3):
                from models.inkling2_small.kernels.w3a8_moe_fast_pallas import w3a8_moe_tp4_fast_forward

                out_cold = w3a8_moe_tp4_fast_forward(
                    x,
                    cold_ids,
                    cold_w,
                    layer_weights.w3_cold,
                    axis_name=None,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                    use_pallas=True,
                    interpret=interpret,
                )
            else:
                out_cold = w3a8_moe_tp4_pallas(
                    x,
                    cold_ids,
                    cold_w,
                    layer_weights.w3_cold,
                    axis_name=None,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                    interpret=interpret,
                )
        else:
            out_cold = w3a8_moe_tp4_ref(
                x,
                cold_ids,
                cold_w,
                layer_weights.w3_cold,
                axis_name=None,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
            )
        return (out_hot.astype(jnp.float32) + out_cold.astype(jnp.float32)).astype(jnp.bfloat16)

    out_loc = jax.lax.cond(has_cold, _add_cold, lambda _: out_hot, None)
    if axis_name is not None:
        return jax.lax.psum(out_loc, axis_name=axis_name)
    return out_loc


def moe_tp4_mixed_w3w4_stacked_forward(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    weights: MixedW3W4TP4ExpertWeights,
    *,
    layer_idx: jax.Array | int,
    group_size_w4: int = W4A8_DEFAULT_GROUP_SIZE,
    cold_gu_group_size: int | None = None,
    max_tiles: int | None = None,
    tile_rows: int | None = None,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    use_pallas: bool | None = None,
    use_fast_w3: bool | None = None,
    x_padded8: jax.Array | None = None,
    return_padded8: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """Stacked 48-layer Mixed W3/W4 TP=4 MoE forward for traced `layer_idx` inside `lax.scan`.

    Boundary layers (`weights.layer_is_boundary[layer_idx] == True`) run pure `W4A8` with zero
    W3 overhead; middle layers split `topk_ids` at `e_hot = weights.w4_hot.w_gu_i4.shape[1]`
    into exact `W4` hot experts + `W3` Hadamard+GPTQ cold experts with a single TP `psum`.
    """
    li = jnp.asarray(layer_idx, dtype=jnp.int32)
    is_boundary = weights.layer_is_boundary[li]
    b_idx = weights.layer_bank_idx[li]
    e_hot = int(weights.w4_hot.w_gu_i4.shape[1])
    n_tok = int(x.shape[0])

    eff_pallas = (
        (_is_tpu_backend() or bool(interpret) or _is_tpu_interpret_mode(False))
        if use_pallas is None
        else bool(use_pallas)
    )

    def _run_boundary(_):
        return moe_tp4_w4a8_forward(
            x,
            topk_ids,
            topk_weights,
            weights.w4_boundary,
            layer_idx=b_idx,
            group_size=group_size_w4,
            max_tiles=max_tiles,
            tile_rows=tile_rows,
            axis_name=axis_name,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_pallas=use_pallas,
            x_padded8=x_padded8,
            return_padded8=return_padded8,
        )

    def _run_middle(_):
        if hasattr(weights.w3_cold, "w_gu_u32"):
            from models.inkling2_small.kernels.w3a8_odd4_fused_pallas import (
                mixed_w3w4_odd4_tp4_forward,
            )

            out_loc = mixed_w3w4_odd4_tp4_forward(
                x,
                topk_ids,
                topk_weights,
                weights.w4_hot,
                weights.w3_cold,
                layer_idx=b_idx,
                group_size_w4=group_size_w4,
                cold_gu_group_size=cold_gu_group_size,
                max_tiles=max_tiles,
                tile_rows=(32 if tile_rows is None else int(tile_rows)),
                axis_name=None,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                x_padded8=x_padded8,
                return_padded8=(bool(return_padded8) and n_tok == 1),
                interpret=(bool(interpret) or not eff_pallas),
            )
            if axis_name is not None:
                return jax.lax.psum(out_loc, axis_name=axis_name)
            return out_loc

        is_hot = (topk_ids >= 0) & (topk_ids < e_hot)
        is_cold = topk_ids >= e_hot
        hot_ids = jnp.where(is_hot, topk_ids, jnp.int32(-1))
        hot_w = jnp.where(is_hot, topk_weights, jnp.asarray(0.0, dtype=topk_weights.dtype))
        cold_ids = jnp.where(is_cold, topk_ids - jnp.int32(e_hot), jnp.int32(-1))
        cold_w = jnp.where(is_cold, topk_weights, jnp.asarray(0.0, dtype=topk_weights.dtype))

        out_hot = moe_tp4_w4a8_forward(
            x,
            hot_ids,
            hot_w,
            weights.w4_hot,
            layer_idx=b_idx,
            group_size=group_size_w4,
            max_tiles=max_tiles,
            tile_rows=tile_rows,
            axis_name=None,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_pallas=use_pallas,
            x_padded8=x_padded8,
            return_padded8=False,
        )

        has_cold = jnp.any(is_cold & (topk_weights.astype(jnp.float32) > 0.0))

        def _add_cold(_):
            if eff_pallas:
                if _should_use_fast_w3(use_fast_w3):
                    from models.inkling2_small.kernels.w3a8_moe_fast_pallas import w3a8_moe_tp4_fast_forward

                    out_cold = w3a8_moe_tp4_fast_forward(
                        x,
                        cold_ids,
                        cold_w,
                        weights.w3_cold,
                        layer_idx=b_idx,
                        max_tiles=max_tiles,
                        tile_rows=tile_rows,
                        axis_name=None,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        use_pallas=True,
                        interpret=interpret,
                    )
                else:
                    out_cold = w3a8_moe_tp4_pallas(
                        x,
                        cold_ids,
                        cold_w,
                        weights.w3_cold,
                        layer_idx=b_idx,
                        max_tiles=max_tiles,
                        tile_rows=tile_rows,
                        axis_name=None,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        interpret=interpret,
                    )
            else:
                out_cold = w3a8_moe_tp4_ref(
                    x,
                    cold_ids,
                    cold_w,
                    weights.w3_cold,
                    layer_idx=b_idx,
                    axis_name=None,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                )
            return (out_hot.astype(jnp.float32) + out_cold.astype(jnp.float32)).astype(jnp.bfloat16)

        out_loc = jax.lax.cond(has_cold, _add_cold, lambda _: out_hot, None)
        if return_padded8 and n_tok == 1:
            out_loc = jnp.pad(out_loc, ((0, 7), (0, 0)))
        if axis_name is not None:
            return jax.lax.psum(out_loc, axis_name=axis_name)
        return out_loc

    return jax.lax.cond(is_boundary, _run_boundary, _run_middle, None)


__all__ = [
    "DEFAULT_W3_BOUNDARY_LAYERS",
    "DEFAULT_W4_HOT_EXPERTS",
    "MixedW3W4TP4ExpertWeights",
    "MixedW3W4TP4LayerWeights",
    "W3A8TP4ColdExpertWeights",
    "W3_BLOCK_HADAMARD",
    "W3_GROUP_SIZE",
    "W3_INV_SQRT_64",
    "W3_MIDPOINT_MAX",
    "block_fwht_64_axis0_np",
    "block_fwht_64_last",
    "compute_mixed_w3w4_hbm_savings_bytes",
    "compute_w3_gptq_u_inv_np",
    "convert_w4a8_tp4_stack_to_mixed_w3w4",
    "dequantize_w4a8_tp4_gu_dn_np",
    "get_h64_sign_bf16",
    "moe_tp4_mixed_w3w4_forward",
    "moe_tp4_mixed_w3w4_stacked_forward",
    "pack_w3_bitplane_jax",
    "pack_w3_bitplane_np",
    "plan_hot_cold_expert_permutation",
    "precompute_gptq_block64_schur_np",
    "quantize_tp4_cold_experts_w3_from_gu_dn",
    "quantize_tp4_cold_experts_w3_hadamard_gptq",
    "quantize_w3_bank_jax",
    "quantize_w3_hadamard_gptq_np",
    "unpack_w3_bitplane_block64_i8",
    "unpack_w3_bitplane_i8",
    "w3a8_moe_tp4_pallas",
    "w3a8_moe_tp4_ref",
]
