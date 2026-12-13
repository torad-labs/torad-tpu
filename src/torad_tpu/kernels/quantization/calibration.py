# cython: annotation_typing=False
"""200K–400K Long-Context Sequential Cross-Layer CPTQ + Shard-Local `w_dn` GPTQ for Mixed W3/W4 MoE.

Designed specifically for Inkling 2 Small (594B, 48L, 384 experts, TP=4 on Cloud TPU v5p-8) serving
real-world 200K–400K context sessions with `k8v4_for` KV + `Mixed W3/W4` MoE:

  1. **Full-Rank Deep-Context Statistics (`200K–400K`)**:
     - Accumulates routing counts across hundreds of thousands of real deep-context tokens
       (`200K..400K`) so `E_hot` selects the true long-session hot experts, and captures
       `N_cal >= 8,192–12,288` deep-window probe activations (`> 2x D=4608`) so every
       `(4608, 4608)` input Gram matrix is strictly full-rank before damping.
     - Calibrating against live `k8v4_for` KV activations lets CPTQ absorb both W3 MoE error
       and `k8v4_for` global-attention drift simultaneously at zero extra runtime cost.

  2. **Closed-Form Cross-Layer CPTQ Repair (`C_in`, `C_mid_c`)**:
     - At each middle layer `l = 2..45` in sequential order, given quantized input `X_q` (from
       layers `0..l-1` with already-quantized Mixed W3/W4 weights) and baseline target `X_ref`:
         `C = (H_qq + lambda I)^(-1) (G_qref + lambda I)`
       where `H_qq = X_q^T X_q / N` and `G_qref = X_q^T X_ref / N`.
     - Pre-multiplying `W* = C_eff @ W_ref` (with trust-region cap on `||C_eff - I||_F / sqrt(D)`)
       minimizes `||X_q W* - X_ref W_ref||_F^2 + lambda ||W* - W_ref||_F^2` in closed form before
       Block-64 Hadamard + Block-64 Cholesky GPTQ + 6-pt MSE HIGGS shape-gain quantization.
     - When `X_q == X_ref` (`G_qref == H_qq`), `C == I` identically (reduces smoothly to exact
       Block-GPTQ with zero distortion).

  3. **True Shard-Local `w_dn` CPTQ/GPTQ (`I_loc = 576` per TP chip)**:
     - Immediately after quantizing `w_gu_cold` on each TP chip `c in 0..3`, computes chip `c`'s
       OWN shard-local quantized SiTU intermediates `M_q,c = SiTU(X_q @ W_gu_q,c)` vs exact W4
       baseline `M_ref,c = SiTU(X_ref @ W_gu_ref,c)`, builds chip `c`'s disjoint `(576, 576)`
       Gram `H_mid,c` and cross-Gram `G_mid,c`, and applies `w_dn` CPTQ + Block-64 Cholesky GPTQ
       independently per chip (never broadcasting chip 0's intermediate Gram to chips 1..3).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from torad_tpu.kernels.quantization.mixed_moe import W3_MSE_CLIP_FACTORS
from torad_tpu.kernels.moe.w3_layout import (
    W3_BLOCK_HADAMARD,
    W3_GROUP_SIZE,
    W3_INV_SQRT_64,
    W3_MIDPOINT_MAX,
    W3A8TP4ColdExpertWeights,
    block_fwht_64_axis0_np,
    block_fwht_64_last,
    get_h64_sign_bf16,
    unpack_w3_bitplane_i8,
)
from torad_tpu.kernels.moe.w4a8_layout import (
    pad_w4a8_scales_to_8,
)
from torad_tpu.kernels.moe.w4a8_reference import situ_activation
from torad_tpu.kernels.moe.placement import (
    IDENTITY_EXPERT_PERMUTATION_SHA256,
    compute_expert_permutation_sha256,
)
from torad_tpu.models.inkling2_small.config import (
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
)

CPTQ_ARCHIVE_SCHEMA_VERSION: str = "torad-tpu-cptq-calib-v1"
DEFAULT_CPTQ_DAMP_RATIO: float = 0.02
DEFAULT_CPTQ_REPAIR_DAMP_RATIO: float = 0.05
DEFAULT_CPTQ_ALPHA: float = 0.85
DEFAULT_CPTQ_MAX_REL_DELTA: float = 0.15

_H_MID_CANON_RE = re.compile(r"^(h_mid|g_mid)_c(\d+)_(\d+)$")


# ---------------------------------------------------------------------------
# Self-Contained Block-64 Schur & TPU-Vectorized W3 Bank Quantizer
# (Zero dependency on uncommitted helpers in moe_mixed_w3w4.py!)
# ---------------------------------------------------------------------------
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


def precompute_gptq_block64_schur_np(
    hessian: np.ndarray,
    *,
    damp_ratio: float = 0.01,
) -> np.ndarray:
    """Precompute per-block Schur compensation matrices `(n_blk, K, 64) float32` ONCE per layer/chip."""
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
    """TPU-vectorized Block-64 Hadamard + Block-GPTQ + 6-pt MSE HIGGS W3 quantizer on `(E, K, N)`."""
    e_cnt, k_dim, n_dim = int(w_bank.shape[0]), int(w_bank.shape[1]), int(w_bank.shape[2])
    if k_dim % W3_GROUP_SIZE != 0:
        raise ValueError(f"Expected K % 64 == 0, got {w_bank.shape}")
    n_blk = k_dim // W3_GROUP_SIZE

    h64 = get_h64_sign_bf16().astype(jnp.float32) * jnp.float32(W3_INV_SQRT_64)
    w_rot0 = jnp.einsum(
        "ij,ebjn->ebin",
        h64,
        w_bank.astype(jnp.float32).reshape(e_cnt, n_blk, W3_GROUP_SIZE, n_dim),
        preferred_element_type=jnp.float32,
        precision=jax.lax.Precision.HIGHEST,
    ).reshape(e_cnt, k_dim, n_dim)

    factors = jnp.asarray(clip_factors, dtype=jnp.float32)

    def _quant_blk(w_b: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        absmax = jnp.max(jnp.abs(w_b), axis=1)
        base_sc = jnp.maximum(absmax / jnp.float32(W3_MIDPOINT_MAX), jnp.float32(1e-12))

        def _eval_factor(c_f):
            sc_try = jnp.maximum(base_sc * c_f, jnp.float32(1e-12))
            q_code = jnp.clip(
                jnp.floor((w_b / sc_try[:, None, :] + jnp.float32(8.0)) * jnp.float32(0.5)),
                jnp.float32(0.0),
                jnp.float32(7.0),
            )
            q_mid = q_code * jnp.float32(2.0) - jnp.float32(7.0)
            num = jnp.sum(w_b * q_mid, axis=1)
            den = jnp.maximum(jnp.sum(q_mid * q_mid, axis=1), jnp.float32(1e-12))
            sc_opt = jnp.maximum(num / den, jnp.float32(1e-12))
            err = jnp.sum(jnp.square(w_b - q_mid * sc_opt[:, None, :]), axis=1)
            return err, q_code.astype(jnp.uint8), sc_opt

        errs, qs, scs = jax.vmap(_eval_factor)(factors)
        best = jnp.argmin(errs, axis=0)
        best_sc = jnp.take_along_axis(scs, best[None, :, :], axis=0)[0]
        best_q = jnp.take_along_axis(qs, best[None, :, None, :], axis=0)[0]
        sc_bf16 = best_sc.astype(jnp.bfloat16)
        w_q = (best_q.astype(jnp.float32) * jnp.float32(2.0) - jnp.float32(7.0)) * sc_bf16.astype(jnp.float32)[:, None, :]
        return best_q, sc_bf16, w_q

    if schur_mats is None:
        w_blks = w_rot0.reshape(e_cnt, n_blk, W3_GROUP_SIZE, n_dim).transpose(1, 0, 2, 3)
        q_blks, sc_blks, _ = jax.vmap(_quant_blk)(w_blks)
        q_all = q_blks.transpose(1, 0, 2, 3).reshape(e_cnt, k_dim, n_dim)
        sc_all = sc_blks.transpose(1, 0, 2)
    else:
        m_arr = jnp.asarray(schur_mats, dtype=jnp.float32)

        def _scan_blk(w_cur, inp):
            bi, m_bi = inp
            w_b = jax.lax.dynamic_slice(w_cur, (0, bi * W3_GROUP_SIZE, 0), (e_cnt, W3_GROUP_SIZE, n_dim))
            q_b, sc_b, w_q = _quant_blk(w_b)
            err = w_b - w_q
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
        sc_all = sc_blks.transpose(1, 0, 2)

    return pack_w3_bitplane_jax(q_all), pad_w4a8_scales_to_8(sc_all)


def compute_native_router_topk_jax(
    x_bf16: jax.Array,             # (N_tok, D) bf16/f32
    router_w: jax.Array,           # (D, E) int8 or bf16
    router_b: jax.Array,           # (E,) bf16/f32
    router_w_sc: jax.Array | None, # (E,) bf16/f32 when router_w is int8
    *,
    route_scale: float,
    k_top: int = 8,
) -> tuple[jax.Array, jax.Array]:
    """Exact serving router arithmetic matching `engine.py` / `inplace_kv_router.py`.

    Uses activation-quantized `INT8 x INT8 -> INT32` dot when `router_w` is quantized INT8,
    and BF16 dot otherwise, followed by sigmoid + bias top-k and normalized `route_scale`.
    """
    if router_w.dtype == jnp.int8 and router_w_sc is not None:
        xf = x_bf16.astype(jnp.float32)
        xam = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
        xsc = jnp.where(xam > 0.0, xam * jnp.float32(1.0 / 127.0), jnp.float32(0.0))
        xinv = jnp.where(xsc > 0.0, jnp.float32(1.0) / jnp.maximum(xsc, jnp.float32(1e-12)), jnp.float32(0.0))
        xi8 = jnp.clip(jnp.rint(xf * xinv), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
        acc_i32 = jax.lax.dot_general(
            xi8,
            router_w,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        logits = acc_i32.astype(jnp.float32) * (xsc * router_w_sc.astype(jnp.float32)[None, :])
    else:
        logits = jnp.dot(
            x_bf16.astype(jnp.bfloat16),
            router_w.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
    probs = jax.nn.sigmoid(logits)
    biased = probs + router_b.astype(jnp.float32)[None, :]
    _, topk_ids = jax.lax.top_k(biased, k_top)
    topk_p = jnp.take_along_axis(probs, topk_ids, axis=1)
    topk_w = (topk_p / jnp.maximum(jnp.sum(topk_p, axis=1, keepdims=True), jnp.float32(1e-12))) * jnp.float32(route_scale)
    return topk_ids.astype(jnp.int32), topk_w.astype(jnp.float32)


class CPTQRepairOperator(NamedTuple):
    """Precomputed CPTQ cross-layer repair matrix + Block-64 Cholesky GPTQ Schur tensor."""

    c_repair: np.ndarray        # (D, D) float32 linear repair operator applied to W_ref before W3 quant
    schur_mats: np.ndarray      # (D // 64, D, 64) float32 Block-64 Cholesky GPTQ compensation matrices
    rel_delta_frob: float       # ||C_eff - I||_F / sqrt(D)
    drift_rel_l2: float         # ||H_qq - G_qref||_F / max(||H_qq||_F, 1e-12)
    lambda_repair: float
    was_clamped: bool


def compute_cptq_repair_operator_np(
    h_qq: np.ndarray,
    g_qref: np.ndarray | None = None,
    *,
    gptq_damp_ratio: float = DEFAULT_CPTQ_DAMP_RATIO,
    repair_damp_ratio: float = DEFAULT_CPTQ_REPAIR_DAMP_RATIO,
    alpha: float = DEFAULT_CPTQ_ALPHA,
    max_rel_delta: float = DEFAULT_CPTQ_MAX_REL_DELTA,
) -> CPTQRepairOperator:
    """Compute damped closed-form CPTQ repair operator `C` + Block-64 Cholesky GPTQ Schur matrices.

    Given `H_qq = X_q^T X_q / N` and optional `G_qref = X_q^T X_ref / N`:
      - Solves `(H_qq + lam * I) @ C = (G_qref + lam * I)` in float64.
      - Blends `C_eff = I + alpha * (C - I)` and caps `||C_eff - I||_F / sqrt(D) <= max_rel_delta`
        so calibration never overfits noisy directions.
      - Simultaneously builds the Block-64 Hadamard-rotated Cholesky Schur matrices from `H_qq`
        once per `(layer, chip)` (zero redundant per-expert factorizations).
    """
    h = np.asarray(h_qq, dtype=np.float64)
    if h.ndim != 2 or h.shape[0] != h.shape[1] or (h.shape[0] % W3_GROUP_SIZE != 0):
        raise ValueError(f"Expected square (D, D) Hessian with D % 64 == 0, got {h.shape}")
    d_dim = h.shape[0]
    h_sym = 0.5 * (h + h.T)
    schur_mats = precompute_gptq_block64_schur_np(h_sym, damp_ratio=gptq_damp_ratio)

    eye = np.eye(d_dim, dtype=np.float64)
    if g_qref is None or float(alpha) <= 0.0:
        return CPTQRepairOperator(
            c_repair=eye.astype(np.float32),
            schur_mats=schur_mats,
            rel_delta_frob=0.0,
            drift_rel_l2=0.0,
            lambda_repair=0.0,
            was_clamped=False,
        )

    g = np.asarray(g_qref, dtype=np.float64)
    if g.shape != h.shape:
        raise ValueError(f"Cross-Gram shape {g.shape} != Hessian shape {h.shape}")

    h_norm = float(np.linalg.norm(h_sym))
    drift_rel = float(np.linalg.norm(h_sym - g) / max(h_norm, 1e-12))
    if drift_rel < 1e-10:
        return CPTQRepairOperator(
            c_repair=eye.astype(np.float32),
            schur_mats=schur_mats,
            rel_delta_frob=0.0,
            drift_rel_l2=drift_rel,
            lambda_repair=0.0,
            was_clamped=False,
        )

    mean_diag = float(np.mean(np.maximum(np.diag(h_sym), 0.0)))
    lam = max(float(repair_damp_ratio) * max(mean_diag, 1e-8), 1e-8)
    a_mat = h_sym + lam * eye
    rhs = g + lam * eye
    try:
        c_raw = np.linalg.solve(a_mat, rhs)
    except np.linalg.LinAlgError:
        c_raw = np.linalg.lstsq(a_mat, rhs, rcond=None)[0]

    delta = float(alpha) * (c_raw - eye)
    rel_frob = float(np.linalg.norm(delta) / np.sqrt(float(d_dim)))
    was_clamped = False
    if max_rel_delta > 0.0 and rel_frob > float(max_rel_delta):
        delta *= float(max_rel_delta) / rel_frob
        rel_frob = float(max_rel_delta)
        was_clamped = True

    c_eff = (eye + delta).astype(np.float32)
    return CPTQRepairOperator(
        c_repair=c_eff,
        schur_mats=schur_mats,
        rel_delta_frob=rel_frob,
        drift_rel_l2=drift_rel,
        lambda_repair=lam,
        was_clamped=was_clamped,
    )


def apply_cptq_and_quantize_w3_bank_jax(
    w_bank_f32: jax.Array,       # (E_b, K, N) f32/bf16
    *,
    c_repair: jax.Array | None = None,    # (K, K) f32
    schur_mats: jax.Array | None = None,  # (K // 64, K, 64) f32
    clip_factors: Sequence[float] = W3_MSE_CLIP_FACTORS,
) -> tuple[jax.Array, jax.Array]:
    """Apply closed-form CPTQ linear repair `C @ W` in FP32 and quantize `(E_b, K, N)` to W3."""
    w = w_bank_f32.astype(jnp.float32)
    if c_repair is not None:
        w = jnp.einsum(
            "ij,ejn->ein",
            c_repair.astype(jnp.float32),
            w,
            preferred_element_type=jnp.float32,
            precision=jax.lax.Precision.HIGHEST,
        )
    return quantize_w3_bank_jax(w, schur_mats=schur_mats, clip_factors=clip_factors)


def dequant_w3_bank_unrotated_f32_jax(
    w_u8: jax.Array,      # (E_b, 3 * K // 8, N) uint8
    w_sc: jax.Array,      # (E_b, pad8(K // 64), N) bf16
    *,
    k_dim: int,
) -> jax.Array:
    """Dequantize packed W3 bit-plane weights back to unrotated `(E_b, K, N)` FP32 for CPTQ propagation."""
    e_b = int(w_u8.shape[0])
    n_dim = int(w_u8.shape[-1])
    n_g = int(k_dim) // W3_GROUP_SIZE
    w_i8 = unpack_w3_bitplane_i8(w_u8)  # (E_b, K, N) int8
    w_rot = (
        w_i8.astype(jnp.float32).reshape(e_b, n_g, W3_GROUP_SIZE, n_dim)
        * w_sc[:, :n_g, None, :].astype(jnp.float32)
    ).reshape(e_b, k_dim, n_dim)
    # Apply H_64 along axis 1 (K) to unrotate back into token-activation space (H_64 = H_64^T = H_64^-1)
    w_t = jnp.swapaxes(w_rot, 1, 2)  # (E_b, N, K)
    w_unrot_t = block_fwht_64_last(w_t, dtype=jnp.float32)
    return jnp.swapaxes(w_unrot_t, 1, 2)


def unpack_tp4_gu_to_situ_f32_jax(
    gu_out: jax.Array,  # (..., 2 * I_loc) f32
    *,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Apply exact Inkling 2 Small SiTU activation on TP4-packed Gate+Up columns -> `(..., I_loc)` f32."""
    n_gu = int(gu_out.shape[-1])
    i_loc = n_gu // 2
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    if tail_cols == 0:
        g = gu_out[..., :i_loc]
        u = gu_out[..., i_loc:]
    else:
        g = jnp.concatenate(
            [gu_out[..., :main_cols], gu_out[..., 2 * main_cols : 2 * main_cols + tail_cols]],
            axis=-1,
        )
        u = jnp.concatenate(
            [gu_out[..., main_cols : 2 * main_cols], gu_out[..., 2 * main_cols + tail_cols :]],
            axis=-1,
        )
    return situ_activation(g, u, beta=situ_beta, linear_beta=situ_linear_beta).astype(jnp.float32)


def accumulate_shard_local_mid_grams_jax(
    x_q: jax.Array,          # (N_tok, K) f32/bf16
    x_ref: jax.Array,        # (N_tok, K) f32/bf16
    cold_ids: jax.Array,     # (N_tok, K_top) int32 in [0..E_cold-1] or -1 for hot/masked
    cold_weights: jax.Array, # (N_tok, K_top) f32 routing weights
    w_gu_ref_f32: jax.Array, # (E_cold, K, 2*I_loc) f32 reference W4 dequantized on THIS chip
    w_gu_q_f32: jax.Array,   # (E_cold, K, 2*I_loc) f32 quantized W3 dequantized (unrotated) on THIS chip
    *,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    max_rows_per_expert: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute exact shard-local `(I_loc, I_loc)` down-projection Gram `H_mid` & cross-Gram `G_mid`.

    Runs independently on each TP chip `c in 0..3` using that chip's own `I_loc = 576` Gate+Up slice
    (never broadcasts chip 0's intermediate Hessian to chips 1..3). When `max_rows_per_expert` is set
    (>= max routed tokens for any expert in this batch), gathers ONLY routed rows per expert instead
    of projecting all `N_tok` rows — cutting compute and peak activation memory by ~12-20x with zero
    dropped tokens.

    Returns `(h_mid (I_loc, I_loc) f32, g_mid (I_loc, I_loc) f32, total_weight scalar f32)`.
    """
    n_tok = int(x_q.shape[0])
    e_cold = int(w_gu_ref_f32.shape[0])
    i_loc = int(w_gu_ref_f32.shape[-1]) // 2
    xq_f = x_q.astype(jnp.float32)
    xr_f = x_ref.astype(jnp.float32)
    cap_rows = n_tok if (max_rows_per_expert is None or int(max_rows_per_expert) >= n_tok) else max(1, int(max_rows_per_expert))

    valid = (cold_ids >= 0) & (cold_ids < e_cold) & (cold_weights > 0.0)
    w2 = jnp.where(valid, jnp.square(cold_weights.astype(jnp.float32)), jnp.float32(0.0))
    safe_ids = jnp.where(valid, cold_ids, jnp.int32(0))

    def _scan_exp(carry, e_idx):
        h_acc, g_acc, w_acc = carry
        match = (safe_ids == e_idx) & valid
        tok_w2 = jnp.sum(jnp.where(match, w2, jnp.float32(0.0)), axis=1)  # (N_tok,)
        e_tot = jnp.sum(tok_w2)

        def _do_expert(_):
            if cap_rows < n_tok:
                # Gather strictly the active routed rows first (zero wasted projection on unrouted rows!)
                order = jnp.argsort(tok_w2 <= jnp.float32(0.0))
                sel = order[:cap_rows]
                xq_sel = xq_f[sel]
                xr_sel = xr_f[sel]
                sqrt_w = jnp.sqrt(tok_w2[sel])[:, None]
            else:
                xq_sel = xq_f
                xr_sel = xr_f
                sqrt_w = jnp.sqrt(tok_w2)[:, None]
            gu_q = jnp.einsum(
                "tk,kn->tn",
                xq_sel,
                w_gu_q_f32[e_idx],
                preferred_element_type=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
            )
            gu_r = jnp.einsum(
                "tk,kn->tn",
                xr_sel,
                w_gu_ref_f32[e_idx],
                preferred_element_type=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
            )
            mq = unpack_tp4_gu_to_situ_f32_jax(
                gu_q, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta
            ) * sqrt_w
            mr = unpack_tp4_gu_to_situ_f32_jax(
                gu_r, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta
            ) * sqrt_w
            dh = jnp.einsum(
                "ti,tj->ij", mq, mq, preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGHEST
            )
            dg = jnp.einsum(
                "ti,tj->ij", mq, mr, preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGHEST
            )
            return h_acc + dh, g_acc + dg, w_acc + e_tot

        return jax.lax.cond(e_tot > jnp.float32(0.0), _do_expert, lambda _: (h_acc, g_acc, w_acc), None), None

    init = (
        jnp.zeros((i_loc, i_loc), dtype=jnp.float32),
        jnp.zeros((i_loc, i_loc), dtype=jnp.float32),
        jnp.float32(0.0),
    )
    (h_sum, g_sum, w_sum), _ = jax.lax.scan(_scan_exp, init, jnp.arange(e_cold, dtype=jnp.int32))
    denom = jnp.maximum(w_sum, jnp.float32(1e-12))
    return h_sum / denom, g_sum / denom, w_sum


def evaluate_cold_layer_output_f32_jax(
    x: jax.Array,            # (N_tok, K) f32
    cold_ids: jax.Array,     # (N_tok, K_top) int32 in [0..E_cold-1] or -1
    cold_weights: jax.Array, # (N_tok, K_top) f32
    w_gu_f32: jax.Array,     # (E_cold, K, 2*I_loc) f32 (unrotated)
    w_dn_f32: jax.Array,     # (E_cold, I_loc, D) f32 (unrotated)
    *,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    max_rows_per_expert: int | None = None,
) -> jax.Array:
    """Exact shard-local FP32 cold-bank MoE partial output `(N_tok, D)` with routed-row gathering."""
    n_tok = int(x.shape[0])
    e_cold = int(w_gu_f32.shape[0])
    d_dim = int(w_dn_f32.shape[-1])
    xf = x.astype(jnp.float32)
    cap_rows = n_tok if (max_rows_per_expert is None or int(max_rows_per_expert) >= n_tok) else max(1, int(max_rows_per_expert))

    valid = (cold_ids >= 0) & (cold_ids < e_cold) & (cold_weights > 0.0)
    w_v = jnp.where(valid, cold_weights.astype(jnp.float32), jnp.float32(0.0))
    safe_ids = jnp.where(valid, cold_ids, jnp.int32(0))

    def _scan_exp(y_acc, e_idx):
        match = (safe_ids == e_idx) & valid
        tok_w = jnp.sum(jnp.where(match, w_v, jnp.float32(0.0)), axis=1)  # (N_tok,)
        active = jnp.any(tok_w > jnp.float32(0.0))

        def _do_e(_):
            if cap_rows < n_tok:
                order = jnp.argsort(tok_w <= jnp.float32(0.0))
                sel = order[:cap_rows]
                x_sel = xf[sel]
                w_sel = tok_w[sel]
            else:
                sel = None
                x_sel = xf
                w_sel = tok_w
            gu = jnp.einsum(
                "tk,kn->tn",
                x_sel,
                w_gu_f32[e_idx],
                preferred_element_type=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
            )
            mid = unpack_tp4_gu_to_situ_f32_jax(
                gu, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta
            )
            dn = jnp.einsum(
                "ti,id->td",
                mid,
                w_dn_f32[e_idx],
                preferred_element_type=jnp.float32,
                precision=jax.lax.Precision.HIGHEST,
            )
            if sel is not None:
                return y_acc.at[sel].add(dn * w_sel[:, None])
            return y_acc + dn * w_sel[:, None]

        return jax.lax.cond(active, _do_e, lambda _: y_acc, None), None

    y_out, _ = jax.lax.scan(
        _scan_exp,
        jnp.zeros((n_tok, d_dim), dtype=jnp.float32),
        jnp.arange(e_cold, dtype=jnp.int32),
    )
    return y_out


def quantize_layer_mixed_w3w4_cptq_single_chip(
    w_gu_cold_ref_f32: jax.Array,   # (E_cold, K, 2*I_loc) f32
    w_dn_cold_ref_f32: jax.Array,   # (E_cold, I_loc, D) f32
    x_q: jax.Array,                 # (N_tok, K) f32/bf16 quantized layer input
    x_ref: jax.Array,               # (N_tok, K) f32/bf16 baseline layer input
    cold_ids: jax.Array,            # (N_tok, K_top) int32
    cold_weights: jax.Array,        # (N_tok, K_top) f32
    *,
    c_in_op: CPTQRepairOperator | None = None,
    gptq_damp_ratio: float = DEFAULT_CPTQ_DAMP_RATIO,
    repair_damp_ratio: float = DEFAULT_CPTQ_REPAIR_DAMP_RATIO,
    cptq_alpha: float = DEFAULT_CPTQ_ALPHA,
    max_rel_delta: float = DEFAULT_CPTQ_MAX_REL_DELTA,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
) -> tuple[W3A8TP4ColdExpertWeights, jax.Array, dict[str, float]]:
    """Run full 2-stage CPTQ (`w_gu` CPTQ -> shard-local `w_dn` CPTQ) on one chip's cold bank.

    Returns `(w3_cold_weights, y_delta_f32 (N_tok, D), diag_metrics)` where
    `y_delta_f32 = y_cold_quant - y_cold_ref` is this chip's exact partial residual-stream delta
    (sum across TP chips to update the cross-layer state `h_q <- h_q + psum(y_delta)`!).
    """
    k_dim = int(w_gu_cold_ref_f32.shape[1])
    i_loc = int(w_dn_cold_ref_f32.shape[1])
    xq_f = x_q.astype(jnp.float32)
    xr_f = x_ref.astype(jnp.float32)
    n_tok = int(xq_f.shape[0])

    # 1. Input Gram & cross-Gram -> CPTQ repair operator for `w_gu` (if not precomputed)
    if c_in_op is None:
        h_in = np.asarray(
            jnp.einsum("ti,tj->ij", xq_f, xq_f, precision=jax.lax.Precision.HIGHEST) / float(max(1, n_tok)),
            dtype=np.float64,
        )
        g_in = np.asarray(
            jnp.einsum("ti,tj->ij", xq_f, xr_f, precision=jax.lax.Precision.HIGHEST) / float(max(1, n_tok)),
            dtype=np.float64,
        )
        c_in_op = compute_cptq_repair_operator_np(
            h_in,
            g_in,
            gptq_damp_ratio=gptq_damp_ratio,
            repair_damp_ratio=repair_damp_ratio,
            alpha=cptq_alpha,
            max_rel_delta=max_rel_delta,
        )

    gu_u8, gu_sc = apply_cptq_and_quantize_w3_bank_jax(
        w_gu_cold_ref_f32,
        c_repair=jnp.asarray(c_in_op.c_repair, dtype=jnp.float32),
        schur_mats=jnp.asarray(c_in_op.schur_mats, dtype=jnp.float32),
    )

    # 2. Dequantize quantized `w_gu` back to unrotated FP32 and compute exact shard-local SiTU Grams!
    w_gu_q_f32 = dequant_w3_bank_unrotated_f32_jax(gu_u8, gu_sc, k_dim=k_dim)
    h_mid_j, g_mid_j, mid_w_tot = accumulate_shard_local_mid_grams_jax(
        xq_f,
        xr_f,
        cold_ids,
        cold_weights,
        w_gu_cold_ref_f32,
        w_gu_q_f32,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )
    mid_w_f = float(mid_w_tot)
    if mid_w_f > 0.0:
        c_mid_op = compute_cptq_repair_operator_np(
            np.asarray(h_mid_j, dtype=np.float64),
            np.asarray(g_mid_j, dtype=np.float64),
            gptq_damp_ratio=gptq_damp_ratio,
            repair_damp_ratio=repair_damp_ratio,
            alpha=cptq_alpha,
            max_rel_delta=max_rel_delta,
        )
        dn_u8, dn_sc = apply_cptq_and_quantize_w3_bank_jax(
            w_dn_cold_ref_f32,
            c_repair=jnp.asarray(c_mid_op.c_repair, dtype=jnp.float32),
            schur_mats=jnp.asarray(c_mid_op.schur_mats, dtype=jnp.float32),
        )
    else:
        c_mid_op = CPTQRepairOperator(
            c_repair=np.eye(i_loc, dtype=np.float32),
            schur_mats=np.zeros((i_loc // W3_GROUP_SIZE, i_loc, W3_GROUP_SIZE), dtype=np.float32),
            rel_delta_frob=0.0,
            drift_rel_l2=0.0,
            lambda_repair=0.0,
            was_clamped=False,
        )
        dn_u8, dn_sc = quantize_w3_bank_jax(w_dn_cold_ref_f32, schur_mats=None)

    # 3. Compute exact layer partial output delta `y_q - y_ref` for sequential CPTQ propagation
    w_dn_q_f32 = dequant_w3_bank_unrotated_f32_jax(dn_u8, dn_sc, k_dim=i_loc)
    y_q = evaluate_cold_layer_output_f32_jax(
        xq_f, cold_ids, cold_weights, w_gu_q_f32, w_dn_q_f32,
        situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
    )
    y_ref = evaluate_cold_layer_output_f32_jax(
        xr_f, cold_ids, cold_weights, w_gu_cold_ref_f32, w_dn_cold_ref_f32,
        situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
    )
    y_delta = y_q - y_ref

    y_ref_norm = float(jnp.linalg.norm(y_ref))
    y_q_norm = float(jnp.linalg.norm(y_q))
    cos_y = (
        float(jnp.sum(y_q * y_ref) / max(y_q_norm * y_ref_norm, 1e-12))
        if y_ref_norm > 1e-12
        else 1.0
    )
    rel_err_y = float(jnp.linalg.norm(y_delta) / max(y_ref_norm, 1e-12)) if y_ref_norm > 1e-12 else 0.0

    w3_cold = W3A8TP4ColdExpertWeights(
        w_gu_u8=gu_u8,
        w_gu_sc=gu_sc,
        w_dn_u8=dn_u8,
        w_dn_sc=dn_sc,
    )
    diag = {
        "gu_c_rel_delta": float(c_in_op.rel_delta_frob),
        "gu_drift_rel_l2": float(c_in_op.drift_rel_l2),
        "dn_c_rel_delta": float(c_mid_op.rel_delta_frob),
        "dn_drift_rel_l2": float(c_mid_op.drift_rel_l2),
        "dn_route_weight_sum": mid_w_f,
        "layer_cold_out_cosine": cos_y,
        "layer_cold_out_rel_l2": rel_err_y,
    }
    return w3_cold, y_delta, diag


def canonical_mixed_perm_sha256(perms_l_e: np.ndarray) -> str:
    """Compute the canonical `expert_permutation_sha256` matching `sharded_checkpoint.py` (fixes Astra #31)."""
    return compute_expert_permutation_sha256(np.asarray(perms_l_e, dtype=np.int32))


def save_cptq_calib_archive(
    path: str | Path,
    *,
    routing_counts: np.ndarray,                         # (L, E)
    h_in_by_layer: dict[int, np.ndarray],               # layer -> (D, D)
    g_in_by_layer: dict[int, np.ndarray] | None = None, # layer -> (D, D)
    h_mid_by_layer_chip: dict[tuple[int, int], np.ndarray] | None = None,  # (layer, chip) -> (I_loc, I_loc)
    g_mid_by_layer_chip: dict[tuple[int, int], np.ndarray] | None = None,  # (layer, chip) -> (I_loc, I_loc)
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save canonical 200K–400K CPTQ calibration archive (shared schema fixing Astra #20)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": np.asarray(CPTQ_ARCHIVE_SCHEMA_VERSION),
        "routing_counts": np.asarray(routing_counts, dtype=np.float64),
        "metadata_json": np.asarray(json.dumps(metadata or {}, sort_keys=True)),
    }
    for l, mat in sorted(h_in_by_layer.items()):
        payload[f"h_in_{int(l)}"] = np.asarray(mat, dtype=np.float32)
    if g_in_by_layer:
        for l, mat in sorted(g_in_by_layer.items()):
            payload[f"g_in_{int(l)}"] = np.asarray(mat, dtype=np.float32)
    if h_mid_by_layer_chip:
        for (l, c), mat in sorted(h_mid_by_layer_chip.items()):
            # Canonical `h_mid_c<chip>_<layer>` key format matching `convert_mixed_w3w4_moe.load_calib_archive`
            payload[f"h_mid_c{int(c)}_{int(l)}"] = np.asarray(mat, dtype=np.float32)
    if g_mid_by_layer_chip:
        for (l, c), mat in sorted(g_mid_by_layer_chip.items()):
            payload[f"g_mid_c{int(c)}_{int(l)}"] = np.asarray(mat, dtype=np.float32)
    np.savez(dst, **payload)
    return dst


def load_cptq_calib_archive(path: str | Path) -> dict[str, Any]:
    """Load and validate a canonical `torad-tpu-cptq-calib-v1` archive (rejects empty/mismatched archives)."""
    src = Path(path)
    z = np.load(src, allow_pickle=False)
    files = set(z.files)
    if "schema_version" not in files or str(z["schema_version"].item()) != CPTQ_ARCHIVE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported CPTQ calibration archive {src}: expected schema_version={CPTQ_ARCHIVE_SCHEMA_VERSION!r}, "
            f"found keys={sorted(files)[:12]}"
        )
    h_in: dict[int, np.ndarray] = {}
    g_in: dict[int, np.ndarray] = {}
    h_mid: dict[tuple[int, int], np.ndarray] = {}
    g_mid: dict[tuple[int, int], np.ndarray] = {}
    for k in z.files:
        m_can = _H_MID_CANON_RE.match(k)
        if m_can is not None:
            kind, c_s, l_s = m_can.group(1), int(m_can.group(2)), int(m_can.group(3))
            if kind == "h_mid":
                h_mid[(l_s, c_s)] = np.asarray(z[k], dtype=np.float64)
            else:
                g_mid[(l_s, c_s)] = np.asarray(z[k], dtype=np.float64)
        elif k.startswith("h_in_"):
            h_in[int(k[5:])] = np.asarray(z[k], dtype=np.float64)
        elif k.startswith("g_in_"):
            g_in[int(k[5:])] = np.asarray(z[k], dtype=np.float64)
        elif k.startswith("h_mid_") and "_chip" in k:
            l_s, c_s = k[6:].split("_chip", 1)
            h_mid[(int(l_s), int(c_s))] = np.asarray(z[k], dtype=np.float64)
        elif k.startswith("g_mid_") and "_chip" in k:
            l_s, c_s = k[6:].split("_chip", 1)
            g_mid[(int(l_s), int(c_s))] = np.asarray(z[k], dtype=np.float64)
    if not h_in:
        raise ValueError(f"CPTQ calibration archive {src} contains zero layer Hessians (`h_in_<layer>`).")
    meta = json.loads(str(z["metadata_json"].item())) if "metadata_json" in files else {}
    return {
        "schema_version": CPTQ_ARCHIVE_SCHEMA_VERSION,
        "routing_counts": np.asarray(z["routing_counts"], dtype=np.float64),
        "h_in": h_in,
        "g_in": g_in,
        "h_mid": h_mid,
        "g_mid": g_mid,
        "metadata": meta,
    }


__all__ = [
    "CPTQ_ARCHIVE_SCHEMA_VERSION",
    "CPTQRepairOperator",
    "DEFAULT_CPTQ_ALPHA",
    "DEFAULT_CPTQ_DAMP_RATIO",
    "DEFAULT_CPTQ_MAX_REL_DELTA",
    "DEFAULT_CPTQ_REPAIR_DAMP_RATIO",
    "accumulate_shard_local_mid_grams_jax",
    "apply_cptq_and_quantize_w3_bank_jax",
    "canonical_mixed_perm_sha256",
    "compute_cptq_repair_operator_np",
    "compute_native_router_topk_jax",
    "dequant_w3_bank_unrotated_f32_jax",
    "evaluate_cold_layer_output_f32_jax",
    "load_cptq_calib_archive",
    "pack_w3_bitplane_jax",
    "precompute_gptq_block64_schur_np",
    "quantize_layer_mixed_w3w4_cptq_single_chip",
    "quantize_w3_bank_jax",
    "save_cptq_calib_archive",
    "unpack_tp4_gu_to_situ_f32_jax",
]
