#!/usr/bin/env python3
"""M3: Leviathan Expected-Acceptance Oracle & B=1 vs B=8 Batch-Seam Invariance Harness.

Implements M3 from `.claude/plans/serving-kernel-improvement-plan.md` (lines 35-38):
  1. Exact Leviathan speculative expected-acceptance oracle:
       alpha_j = sum_v min(p_j(v), q_j(v))
       S_k     = prod_{j=1..k} alpha_j
       E[accept_drafts]  = sum_{k=1..K} S_k
       E[emitted_tokens] = 1 + E[accept_drafts]
     supporting greedy (T<=1e-5), stochastic temperature scaling, nucleus `top_p`
     (exclusive CDF matching `engine.py:2874-2877`), and DSpark Top-64 candidate
     truncation (`q_64` verified against exact full-vocab `p`), as well as sparse
     Top-64 `(q_ids, q_probs)` inputs.

  2. Batch-seam invariance harness (`B=1` vs `B=8`, `cold` vs `resumed` state) across
     the real Inkling 2 Small trunk + Tuned DSpark kernels:
       - `swa_fused_q8_pallas_v3` (`B=1` vs `B=8`)
       - `update_swa_ring_v3` (`B=1` Pallas vs `B=8` XLA/Pallas)
       - `global_paged_attention_v3` (`B=1` dual-TC far Split-K vs `B=8` batch-parallel)
       - `post_conv_res_q8_pallas_v3` (`B=1` vs `B=8`)
       - `router_matmul_sigmoid_topk_pallas_v3` (`T=8` vs `T=64`)
       - `moe_tp4_w4a8_forward` (`T=8` `w4a16_moe_tp4_small_dedup_pallas` vs
         `T=64` `w4a8_moe_tp4_dedup_in_vmem_pallas`)
       - Tuned DSpark 5-layer (`w8a8_dense_pallas_v3`, `dspark_qk_rms_rope_v3`,
         `dspark_two_way_attn_v3`, `dspark_paged_two_way_attn_v3`, 7-step Markov head)
     Runs either on the live TPU v5p server (`127.0.0.1:8300`, default) or locally on
     a TPU VM (`--local`), and exposes pure-NumPy/CPU-interpret helpers for pytest.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Exact Leviathan Speculative Expected-Acceptance Oracle (Pure NumPy)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LeviathanOracleResult:
    """Teacher-forced Leviathan expected-acceptance oracle breakdown."""

    alpha: np.ndarray                    # (..., K) per-step overlap sum_v min(p_j(v), q_j(v))
    survival: np.ndarray                 # (..., K) cumulative prefix survival prod_{i<=j} alpha_i
    expected_accepted_drafts: np.ndarray # (...,)   sum_{k=1..K} survival_k in [0, K]
    expected_emitted_tokens: np.ndarray  # (...,)   1 + expected_accepted_drafts in [1, K+1]
    naive_top1_proxy: np.ndarray         # (..., K) C8 buggy proxy: cumprod(max_v q_j(v))

    @property
    def mean_alpha(self) -> list[float]:
        axes = tuple(range(self.alpha.ndim - 1))
        vals = np.mean(self.alpha, axis=axes) if axes else self.alpha
        return [float(x) for x in vals]

    @property
    def mean_survival(self) -> list[float]:
        axes = tuple(range(self.survival.ndim - 1))
        vals = np.mean(self.survival, axis=axes) if axes else self.survival
        return [float(x) for x in vals]

    @property
    def mean_expected_accepted_drafts(self) -> float:
        return float(np.mean(self.expected_accepted_drafts))

    @property
    def mean_expected_emitted_tokens(self) -> float:
        return float(np.mean(self.expected_emitted_tokens))

    def to_summary_dict(self) -> dict[str, Any]:
        axes = tuple(range(self.naive_top1_proxy.ndim - 1))
        naive_mean = (
            np.mean(np.sum(self.naive_top1_proxy, axis=-1))
            if axes
            else float(np.sum(self.naive_top1_proxy))
        )
        return {
            "draft_depth_k": int(self.alpha.shape[-1]),
            "mean_alpha": [round(x, 6) for x in self.mean_alpha],
            "mean_survival": [round(x, 6) for x in self.mean_survival],
            "mean_expected_accepted_drafts": round(self.mean_expected_accepted_drafts, 6),
            "mean_expected_emitted_tokens": round(self.mean_expected_emitted_tokens, 6),
            "naive_top1_expected_drafts_proxy": round(float(naive_mean), 6),
        }


def logits_to_probs_np(
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int | None = None,
) -> np.ndarray:
    """Convert raw logits `(..., V)` to exact sampling probabilities `(..., V)` float64.

    Matches Inkling 2 Small serving semantics (`engine.py:2862-2890`):
      - `temperature <= 1e-5`: exact greedy one-hot at first argmax.
      - `top_k is not None`: keeps the `top_k` highest logits before softmax/top-p.
      - `0 < top_p < 1`: nucleus filter using exclusive CDF `< top_p` (always keeping rank 0),
        then renormalizes strictly to sum 1.0.
    """
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D logits, got shape {arr.shape}")
    orig_shape = arr.shape
    vocab = orig_shape[-1]
    flat = arr.reshape(-1, vocab)
    n_rows = flat.shape[0]

    # Replace non-finite entries with -inf so they never win argmax or softmax.
    finite = np.isfinite(flat)
    safe = np.where(finite, flat, -np.inf)

    if temperature <= 1e-5:
        out = np.zeros_like(flat, dtype=np.float64)
        winners = np.argmax(safe, axis=-1)
        out[np.arange(n_rows), winners] = 1.0
        return out.reshape(orig_shape)

    t = float(temperature)
    if top_k is not None and 0 < int(top_k) < vocab:
        k = int(top_k)
        # Partition top-k indices descending
        part = np.argpartition(-safe, kth=k - 1, axis=-1)[:, :k]
        vals = np.take_along_axis(safe, part, axis=-1)
        order = np.argsort(-vals, axis=-1)
        idx_sorted = np.take_along_axis(part, order, axis=-1)
        val_sorted = np.take_along_axis(vals, order, axis=-1)
        v_max = val_sorted[:, :1]
        scaled = np.where(np.isfinite(val_sorted), (val_sorted - v_max) / t, -np.inf)
        p_s = np.where(np.isfinite(scaled), np.exp(scaled), 0.0)
        p_s /= np.maximum(np.sum(p_s, axis=-1, keepdims=True), 1e-30)
        if 0.0 < top_p < 1.0:
            cdf_excl = np.cumsum(p_s, axis=-1) - p_s
            keep = (cdf_excl < float(top_p)) | (np.arange(k)[None, :] == 0)
            p_s = np.where(keep, p_s, 0.0)
            p_s /= np.maximum(np.sum(p_s, axis=-1, keepdims=True), 1e-30)
        out = np.zeros_like(flat, dtype=np.float64)
        np.put_along_axis(out, idx_sorted, p_s, axis=-1)
        return out.reshape(orig_shape)

    v_max = np.max(safe, axis=-1, keepdims=True)
    scaled = np.where(np.isfinite(safe), (safe - v_max) / t, -np.inf)
    probs = np.where(np.isfinite(scaled), np.exp(scaled), 0.0)
    probs /= np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-30)

    if 0.0 < top_p < 1.0:
        order = np.argsort(-probs, axis=-1)
        p_s = np.take_along_axis(probs, order, axis=-1)
        cdf_excl = np.cumsum(p_s, axis=-1) - p_s
        keep = (cdf_excl < float(top_p)) | (np.arange(vocab)[None, :] == 0)
        p_s = np.where(keep, p_s, 0.0)
        p_s /= np.maximum(np.sum(p_s, axis=-1, keepdims=True), 1e-30)
        out = np.zeros_like(flat, dtype=np.float64)
        np.put_along_axis(out, order, p_s, axis=-1)
        return out.reshape(orig_shape)

    return probs.reshape(orig_shape)


def compute_leviathan_oracle_from_probs(
    p_target: np.ndarray,
    q_draft: np.ndarray,
) -> LeviathanOracleResult:
    """Compute exact Leviathan acceptance survival & E[accept] from `(..., K, V)` distributions."""
    p = np.asarray(p_target, dtype=np.float64)
    q = np.asarray(q_draft, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(f"Target shape {p.shape} != draft shape {q.shape}")
    if p.ndim < 2:
        raise ValueError(f"Expected (..., K, V) probability tensors, got shape {p.shape}")

    p = np.clip(p, 0.0, 1.0)
    q = np.clip(q, 0.0, 1.0)
    p = p / np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-30)
    q = q / np.maximum(np.sum(q, axis=-1, keepdims=True), 1e-30)

    alpha = np.clip(np.sum(np.minimum(p, q), axis=-1), 0.0, 1.0)  # (..., K)
    survival = np.cumprod(alpha, axis=-1)                          # (..., K)
    expected_drafts = np.sum(survival, axis=-1)                    # (...,)
    expected_emitted = 1.0 + expected_drafts
    q_top1 = np.max(q, axis=-1)
    naive_proxy = np.cumprod(np.clip(q_top1, 0.0, 1.0), axis=-1)
    return LeviathanOracleResult(
        alpha=alpha,
        survival=survival,
        expected_accepted_drafts=expected_drafts,
        expected_emitted_tokens=expected_emitted,
        naive_top1_proxy=naive_proxy,
    )


def compute_leviathan_oracle_from_logits(
    target_logits: np.ndarray,
    draft_logits: np.ndarray,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    draft_top_k: int | None = 64,
    target_top_k: int | None = None,
) -> LeviathanOracleResult:
    """Compute exact Leviathan acceptance oracle from raw `(..., K, V)` target & draft logits."""
    p = logits_to_probs_np(
        target_logits, temperature=temperature, top_p=top_p, top_k=target_top_k
    )
    q = logits_to_probs_np(
        draft_logits, temperature=temperature, top_p=top_p, top_k=draft_top_k
    )
    return compute_leviathan_oracle_from_probs(p, q)


def compute_leviathan_oracle_sparse_draft(
    target_probs: np.ndarray,
    draft_cand_ids: np.ndarray,
    draft_cand_probs: np.ndarray,
) -> LeviathanOracleResult:
    """Exact Leviathan oracle when draft support is sparse Top-K (`q(v) = 0` outside `draft_cand_ids`).

    Matches DSpark's Top-64 candidate proposal (`engine.py:2804-2890`, `3119-3183`):
      alpha_j = sum_{c in Top64} min(p_j(id_c), q_j(id_c))
    because any token outside Top-64 has `q_j(v) = 0`, contributing `min(p_j(v), 0) = 0`.
    """
    p = np.asarray(target_probs, dtype=np.float64)
    ids = np.asarray(draft_cand_ids, dtype=np.int64)
    qp = np.asarray(draft_cand_probs, dtype=np.float64)
    if p.shape[:-1] != ids.shape[:-1] or ids.shape != qp.shape:
        raise ValueError(
            f"Incompatible shapes: target_probs={p.shape}, ids={ids.shape}, qp={qp.shape}"
        )
    p = np.clip(p, 0.0, 1.0)
    p = p / np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-30)
    qp = np.clip(qp, 0.0, 1.0)
    qp = qp / np.maximum(np.sum(qp, axis=-1, keepdims=True), 1e-30)

    p_at_cand = np.take_along_axis(p, ids, axis=-1)
    # Deduplicate candidate IDs per row if any padded duplicates exist
    k_cand = ids.shape[-1]
    flat_ids = ids.reshape(-1, k_cand)
    flat_qp = qp.reshape(-1, k_cand)
    flat_pc = p_at_cand.reshape(-1, k_cand)
    alpha_flat = np.zeros(flat_ids.shape[0], dtype=np.float64)
    top1_flat = np.zeros(flat_ids.shape[0], dtype=np.float64)
    for r in range(flat_ids.shape[0]):
        seen: dict[int, float] = {}
        p_map: dict[int, float] = {}
        for c in range(k_cand):
            tid = int(flat_ids[r, c])
            seen[tid] = seen.get(tid, 0.0) + float(flat_qp[r, c])
            p_map[tid] = float(flat_pc[r, c])
        alpha_flat[r] = sum(min(p_map[t], qv) for t, qv in seen.items())
        top1_flat[r] = max(seen.values()) if seen else 0.0

    alpha = np.clip(alpha_flat.reshape(p.shape[:-1]), 0.0, 1.0)
    survival = np.cumprod(alpha, axis=-1)
    expected_drafts = np.sum(survival, axis=-1)
    naive_proxy = np.cumprod(np.clip(top1_flat.reshape(p.shape[:-1]), 0.0, 1.0), axis=-1)
    return LeviathanOracleResult(
        alpha=alpha,
        survival=survival,
        expected_accepted_drafts=expected_drafts,
        expected_emitted_tokens=1.0 + expected_drafts,
        naive_top1_proxy=naive_proxy,
    )


def monte_carlo_leviathan_acceptance(
    p_target: np.ndarray,
    q_draft: np.ndarray,
    *,
    n_trials: int = 20000,
    seed: int = 0,
) -> float:
    """Direct Monte Carlo simulation of Leviathan sequential accept/reject for one `(K, V)` step."""
    p = np.asarray(p_target, dtype=np.float64)
    q = np.asarray(q_draft, dtype=np.float64)
    assert p.ndim == 2 and p.shape == q.shape
    k_steps, vocab = p.shape
    rng = np.random.default_rng(seed)
    accepted = np.zeros(n_trials, dtype=np.int32)
    alive = np.ones(n_trials, dtype=bool)
    for j in range(k_steps):
        qj = q[j] / np.maximum(q[j].sum(), 1e-30)
        pj = p[j] / np.maximum(p[j].sum(), 1e-30)
        draws = rng.choice(vocab, size=n_trials, p=qj)
        ratio = np.minimum(1.0, pj[draws] / np.maximum(qj[draws], 1e-30))
        u = rng.random(n_trials)
        ok = alive & (u < ratio)
        accepted += ok.astype(np.int32)
        alive = ok
        if not np.any(alive):
            break
    return float(np.mean(accepted))


# ---------------------------------------------------------------------------
# 2. TPU v5p Batch-Seam Invariance Harness (B=1 vs B=8, Cold vs Resumed)
# ---------------------------------------------------------------------------
def _build_remote_m3_tpu_script(
    *,
    draft_k: int = 7,
    vocab_eval: int = 4096,
    n_transcripts: int = 4,
    seed: int = 2026,
    barrier_pre_moe: bool = False,
) -> str:
    """Build standalone TPU v5p M3 seam-invariance script using exact production kernels."""
    return f'''
import os
os.environ.setdefault(
    "LIBTPU_INIT_ARGS",
    "--xla_tpu_enable_latency_hiding_scheduler=true "
    "--xla_tpu_enable_async_collective_fusion=true "
    "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true "
    "--xla_tpu_enable_async_collective_fusion_multiple_steps=true "
    "--xla_enable_async_all_reduce=true "
    "--xla_tpu_megacore_fusion_allow_ags=true "
    "--xla_tpu_enable_data_parallel_all_reduce_opt=true",
)

import json
import math
import time
import numpy as np
import jax
import jax.numpy as jnp

from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    Q_HEADS_PER_CHIP,
    QK_L2_CLIP_THRESHOLD,
    REL_EXTENT,
    REL_L2_CLIP_THRESHOLD,
    RMS_NORM_EPS,
    ROUTE_SCALE,
    SLIDING_WINDOW_SIZE,
)
from models.inkling2_small.kernels.attention import (
    BLOCKSPEC_PAGE_SIZE,
    global_paged_attention_v3,
)
from models.inkling2_small.kernels.flash_swa_prefill import (
    build_swa_q8_ring_mask_v3,
    swa_fused_q8_pallas_v3,
)
from models.inkling2_small.kernels.fused_ops import (
    dspark_paged_two_way_attn_v3,
    dspark_qk_rms_rope_v3,
    dspark_two_way_attn_v3,
    post_conv_res_q8_pallas_v3,
)
from models.inkling2_small.kernels.inplace_kv_router import (
    router_matmul_sigmoid_topk_pallas_v3,
    update_swa_ring_jax_v3,
    update_swa_ring_pallas_v3,
)
from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8TP4ExpertWeights,
    moe_tp4_w4a8_forward,
    quantize_w8a8_dense_jax,
    w8a8_dense_linear,
    w8a8_dense_pallas_v3,
)

DEV0 = jax.devices()[0]
DRAFT_K = {int(draft_k)}
Q_LEN = DRAFT_K + 1  # 8
VOCAB_EVAL = {int(vocab_eval)}
N_TRANSCRIPTS = {int(n_transcripts)}
SEED = {int(seed)}
BARRIER_PRE_MOE = {bool(barrier_pre_moe)!r}

H_Q = Q_HEADS_PER_CHIP       # 12
H_KV = KV_HEADS_PER_CHIP     # 2
D = HEAD_DIM                 # 128
H_DIM = HIDDEN_SIZE          # 4608
I_LOC = INTERMEDIATE_SIZE // 4  # 576
G_MOE = W4A8_DEFAULT_GROUP_SIZE # 96
P_SZ = BLOCKSPEC_PAGE_SIZE   # 1024
SWA_W = SLIDING_WINDOW_SIZE  # 1024


def _rms_norm(x, w=None, eps=RMS_NORM_EPS):
    xf = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv
    if w is not None:
        y = y * w.astype(jnp.float32)
    return y.astype(jnp.bfloat16)


def _logits_to_probs_np(logits, *, temperature=1.0, top_p=1.0, top_k=None):
    arr = np.asarray(logits, dtype=np.float64)
    shape = arr.shape
    v = shape[-1]
    flat = arr.reshape(-1, v)
    safe = np.where(np.isfinite(flat), flat, -np.inf)
    if temperature <= 1e-5:
        out = np.zeros_like(flat)
        out[np.arange(flat.shape[0]), np.argmax(safe, axis=-1)] = 1.0
        return out.reshape(shape)
    t = float(temperature)
    if top_k is not None and 0 < int(top_k) < v:
        k = int(top_k)
        part = np.argpartition(-safe, kth=k - 1, axis=-1)[:, :k]
        vals = np.take_along_axis(safe, part, axis=-1)
        order = np.argsort(-vals, axis=-1)
        idx_s = np.take_along_axis(part, order, axis=-1)
        val_s = np.take_along_axis(vals, order, axis=-1)
        sc = np.where(np.isfinite(val_s), (val_s - val_s[:, :1]) / t, -np.inf)
        ps = np.where(np.isfinite(sc), np.exp(sc), 0.0)
        ps /= np.maximum(ps.sum(axis=-1, keepdims=True), 1e-30)
        if 0.0 < top_p < 1.0:
            cdf_e = np.cumsum(ps, axis=-1) - ps
            keep = (cdf_e < top_p) | (np.arange(k)[None, :] == 0)
            ps = np.where(keep, ps, 0.0)
            ps /= np.maximum(ps.sum(axis=-1, keepdims=True), 1e-30)
        out = np.zeros_like(flat)
        np.put_along_axis(out, idx_s, ps, axis=-1)
        return out.reshape(shape)
    sc = np.where(np.isfinite(safe), (safe - np.max(safe, axis=-1, keepdims=True)) / t, -np.inf)
    pr = np.where(np.isfinite(sc), np.exp(sc), 0.0)
    pr /= np.maximum(pr.sum(axis=-1, keepdims=True), 1e-30)
    if 0.0 < top_p < 1.0:
        order = np.argsort(-pr, axis=-1)
        ps = np.take_along_axis(pr, order, axis=-1)
        cdf_e = np.cumsum(ps, axis=-1) - ps
        keep = (cdf_e < top_p) | (np.arange(v)[None, :] == 0)
        ps = np.where(keep, ps, 0.0)
        ps /= np.maximum(ps.sum(axis=-1, keepdims=True), 1e-30)
        out = np.zeros_like(flat)
        np.put_along_axis(out, order, ps, axis=-1)
        return out.reshape(shape)
    return pr.reshape(shape)


def _oracle_from_logits(t_logits, d_logits, *, temperature, top_p, draft_top_k):
    p = _logits_to_probs_np(t_logits, temperature=temperature, top_p=top_p, top_k=None)
    q = _logits_to_probs_np(d_logits, temperature=temperature, top_p=top_p, top_k=draft_top_k)
    alpha = np.clip(np.sum(np.minimum(p, q), axis=-1), 0.0, 1.0)
    surv = np.cumprod(alpha, axis=-1)
    e_acc = np.sum(surv, axis=-1)
    q_top1_surv = np.cumprod(np.max(q, axis=-1), axis=-1)
    return {{
        "alpha": [round(float(x), 6) for x in alpha],
        "survival": [round(float(x), 6) for x in surv],
        "expected_accepted_drafts": float(e_acc),
        "expected_emitted_tokens": float(1.0 + e_acc),
        "naive_top1_proxy_drafts": float(np.sum(q_top1_surv)),
    }}


# --- Deterministic synthetic production-shaped weights on TPU v5p ---
rng = np.random.default_rng(SEED)
k_rng = jax.random.PRNGKey(SEED)
ks = jax.random.split(k_rng, 16)

# Trunk SWA + Global + MoE + LM Head weights
w_qkvgr = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0, 0.02, (H_DIM, 3840)), dtype=jnp.float32))
w_o_swa = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0, 0.02, (1536, H_DIM)), dtype=jnp.float32))
w_q_glob = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0, 0.02, (H_DIM, 1536)), dtype=jnp.float32))
w_kv_glob = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0, 0.02, (H_DIM, 512)), dtype=jnp.float32))
w_o_glob = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0, 0.02, (1536, H_DIM)), dtype=jnp.float32))

k_conv_swa = jax.device_put(jnp.asarray(rng.normal(0, 0.1, (1, 8, 256)), dtype=jnp.float32), DEV0)
v_conv_swa = jax.device_put(jnp.asarray(rng.normal(0, 0.1, (1, 8, 256)), dtype=jnp.float32), DEV0)
q_clip_swa = jax.device_put(jnp.ones((1, 2, 8, D), dtype=jnp.float32), DEV0)
rel_clip_swa = jax.device_put(jnp.ones((1, 2, 8, D), dtype=jnp.float32), DEV0)
rel_rev_t_swa = jax.device_put(jnp.asarray(rng.normal(0, 0.05, (1, D_REL, SWA_W)), dtype=jnp.bfloat16), DEV0)
rel_w_glob = jax.device_put(jnp.asarray(rng.normal(0, 0.05, (REL_EXTENT, D_REL)), dtype=jnp.bfloat16), DEV0)
post_conv_w = jax.device_put(jnp.asarray(rng.normal(0, 0.1, (2, 8, H_DIM)), dtype=jnp.float32), DEV0)

router_w = jax.device_put(jnp.asarray(rng.normal(0, 0.03, (1, H_DIM, N_ROUTED_EXPERTS)), dtype=jnp.bfloat16), DEV0)
router_b = jax.device_put(jnp.asarray(rng.normal(0, 0.02, (1, N_ROUTED_EXPERTS)), dtype=jnp.float32), DEV0)

gu_i4 = jax.device_put(jax.random.randint(ks[0], (N_ROUTED_EXPERTS, H_DIM, 2 * I_LOC), -7, 8, dtype=jnp.int32).astype(jnp.int4), DEV0)
gu_sc = jax.device_put(jax.random.uniform(ks[1], (N_ROUTED_EXPERTS, H_DIM // G_MOE, 2 * I_LOC), minval=0.004, maxval=0.015, dtype=jnp.bfloat16), DEV0)
dn_i4 = jax.device_put(jax.random.randint(ks[2], (N_ROUTED_EXPERTS, I_LOC, H_DIM), -7, 8, dtype=jnp.int32).astype(jnp.int4), DEV0)
dn_sc_raw = jax.random.uniform(ks[3], (N_ROUTED_EXPERTS, I_LOC // G_MOE, H_DIM), minval=0.004, maxval=0.015, dtype=jnp.bfloat16)
dn_sc = jax.device_put(jnp.pad(dn_sc_raw, ((0, 0), (0, 2), (0, 0))), DEV0)
moe_w = W4A8TP4ExpertWeights(w_gu_i4=gu_i4, w_gu_sc=gu_sc, w_dn_i4=dn_i4, w_dn_sc=dn_sc)

# Structured peaked LM head so synthetic logits have realistic entropy (H ~ 2-3 nats at T=0.8)
lm_w_f32 = jnp.asarray(rng.normal(0, 0.08, (H_DIM, VOCAB_EVAL)), dtype=jnp.float32)
lm_head_w = quantize_w8a8_dense_jax(lm_w_f32)

# Tuned DSpark 2-layer (1 local SWA + 1 global paged) + 7-step Markov head weights
ds_qkv_w_list = [quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0, 0.02, (H_DIM, 2048)), dtype=jnp.float32)) for _ in range(2)]
ds_qkv_i8 = jax.device_put(jnp.stack([w.w_i8 for w in ds_qkv_w_list], axis=0), DEV0)
ds_qkv_sc = jax.device_put(jnp.stack([w.w_sc for w in ds_qkv_w_list], axis=0), DEV0)
ds_o_w_list = [quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0, 0.02, (1536, H_DIM)), dtype=jnp.float32)) for _ in range(2)]
ds_o_i8 = jax.device_put(jnp.stack([w.w_i8 for w in ds_o_w_list], axis=0), DEV0)
ds_o_sc = jax.device_put(jnp.stack([w.w_sc for w in ds_o_w_list], axis=0), DEV0)
ds_qn = jax.device_put(jnp.ones((2, D), dtype=jnp.float32), DEV0)
ds_kn = jax.device_put(jnp.ones((2, D), dtype=jnp.float32), DEV0)
ds_mask_embd = jax.device_put(jnp.asarray(rng.normal(0, 0.25, (H_DIM,)), dtype=jnp.bfloat16), DEV0)
ds_joint_ctx_w = jax.device_put(jnp.asarray(rng.normal(0, 0.02, (2 * H_DIM, 768)), dtype=jnp.bfloat16), DEV0)
ds_joint_step_w = jax.device_put(jnp.asarray(rng.normal(0, 0.03, (512, 768)), dtype=jnp.bfloat16), DEV0)
ds_joint_b = jax.device_put(jnp.zeros((768,), dtype=jnp.float32), DEV0)
ds_markov_w1 = jax.device_put(jnp.asarray(rng.normal(0, 0.05, (VOCAB_EVAL, 256)), dtype=jnp.bfloat16), DEV0)
ds_fold_w = jax.device_put(jnp.asarray(rng.normal(0, 0.04, (256, VOCAB_EVAL)), dtype=jnp.bfloat16), DEV0)
ds_fold_b = jax.device_put(jnp.zeros((VOCAB_EVAL,), dtype=jnp.float32), DEV0)
tok_embd = jax.device_put(jnp.asarray(rng.normal(0, 0.35, (VOCAB_EVAL, H_DIM)), dtype=jnp.bfloat16), DEV0)

# Shared KV pools & slot tables (10 slots, 48 global pages -> supports B=1 & B=8 cleanly!)
MAX_SLOTS = 10
NUM_PAGES = 48
g_kp = jax.device_put(jnp.asarray(rng.integers(-64, 64, (NUM_PAGES, H_KV, P_SZ, D), dtype=np.int8)), DEV0)
g_vp = jax.device_put(jnp.asarray(rng.integers(-64, 64, (NUM_PAGES, H_KV, P_SZ, D), dtype=np.int8)), DEV0)
g_ks = jax.device_put(jnp.full((NUM_PAGES, H_KV, 8, P_SZ), 0.015, dtype=jnp.bfloat16), DEV0)
g_vs = jax.device_put(jnp.full((NUM_PAGES, H_KV, 8, P_SZ), 0.015, dtype=jnp.bfloat16), DEV0)

ds_kp = jax.device_put(jnp.asarray(rng.integers(-64, 64, (NUM_PAGES, H_KV, P_SZ, D), dtype=np.int8)), DEV0)
ds_vp = jax.device_put(jnp.asarray(rng.integers(-64, 64, (NUM_PAGES, H_KV, P_SZ, D), dtype=np.int8)), DEV0)
ds_ks = jax.device_put(jnp.full((NUM_PAGES, H_KV, 8, P_SZ), 0.015, dtype=jnp.bfloat16), DEV0)
ds_vs = jax.device_put(jnp.full((NUM_PAGES, H_KV, 8, P_SZ), 0.015, dtype=jnp.bfloat16), DEV0)

swa_kr = jax.device_put(jnp.asarray(rng.integers(-64, 64, (1, MAX_SLOTS, H_KV, SWA_W, D), dtype=np.int8)), DEV0)
swa_vr = jax.device_put(jnp.asarray(rng.integers(-64, 64, (1, MAX_SLOTS, H_KV, SWA_W, D), dtype=np.int8)), DEV0)
swa_ks = jax.device_put(jnp.full((1, MAX_SLOTS, H_KV, SWA_W), 0.015, dtype=jnp.bfloat16), DEV0)
swa_vs = jax.device_put(jnp.full((1, MAX_SLOTS, H_KV, SWA_W), 0.015, dtype=jnp.bfloat16), DEV0)

ds_k_swa = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (1, MAX_SLOTS, H_KV, SWA_W, D)), dtype=jnp.bfloat16), DEV0)
ds_v_swa = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (1, MAX_SLOTS, H_KV, SWA_W, D)), dtype=jnp.bfloat16), DEV0)


def _make_batch_inputs(bsz: int, *, resumed: bool, transcript_seed: int):
    r_tr = np.random.default_rng(transcript_seed)
    # Row 0 is ALWAYS identical between B=1 and B=8!
    tok0 = r_tr.integers(0, VOCAB_EVAL, size=(Q_LEN,), dtype=np.int32)
    past_k0 = r_tr.normal(0, 0.2, (1, 1, 8, 256)).astype(np.float32) if resumed else np.zeros((1, 1, 8, 256), dtype=np.float32)
    past_v0 = r_tr.normal(0, 0.2, (1, 1, 8, 256)).astype(np.float32) if resumed else np.zeros((1, 1, 8, 256), dtype=np.float32)
    past_pc0 = r_tr.normal(0, 0.2, (2, 1, 8, H_DIM)).astype(np.float32) if resumed else np.zeros((2, 1, 8, H_DIM), dtype=np.float32)
    f_rnn0 = r_tr.normal(0, 0.2, (1, H_DIM)).astype(np.float32) if resumed else np.zeros((1, H_DIM), dtype=np.float32)

    toks = np.zeros((bsz, Q_LEN), dtype=np.int32)
    toks[0] = tok0
    slot_ids = np.arange(1, bsz + 1, dtype=np.int32)  # slot 1 for row 0 in BOTH B=1 and B=8!
    start_pos = np.zeros((bsz,), dtype=np.int32)
    start_pos[0] = 4200 if resumed else 0  # resumed: 3 far pages + 1128 near tokens

    bt = np.zeros((bsz, 16), dtype=np.int32)
    bt[0, :6] = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)

    ring_pos = np.full((bsz, SWA_W), -1, dtype=np.int32)
    ds_ctx_pos = np.full((bsz, SWA_W), -1, dtype=np.int32)
    if resumed:
        # Row 0 has full wrapped SWA history [4200-1024 .. 4199]
        p_arr = np.arange(4200 - SWA_W, 4200, dtype=np.int32)
        ring_pos[0, p_arr % SWA_W] = p_arr
        ds_ctx_pos[0] = p_arr

    past_k = np.zeros((1, bsz, 8, 256), dtype=np.float32)
    past_v = np.zeros((1, bsz, 8, 256), dtype=np.float32)
    past_pc = np.zeros((2, bsz, 8, H_DIM), dtype=np.float32)
    f_rnn = np.zeros((bsz, H_DIM), dtype=np.float32)
    past_k[:, 0] = past_k0[:, 0]
    past_v[:, 0] = past_v0[:, 0]
    past_pc[:, 0] = past_pc0[:, 0]
    f_rnn[0] = f_rnn0[0]

    # Rows 1..bsz-1 carry DISTINCT transcripts, lengths (including cold/short rows!), and states!
    r_other = np.random.default_rng(transcript_seed + 999)
    other_starts = [0, 1500, 3200, 6144, 256, 5120, 0]
    for b in range(1, bsz):
        toks[b] = r_other.integers(0, VOCAB_EVAL, size=(Q_LEN,), dtype=np.int32)
        sp = other_starts[(b - 1) % len(other_starts)] if resumed else (0 if b % 2 == 1 else 128)
        start_pos[b] = sp
        bt[b, :8] = np.array([((b * 5 + p) % (NUM_PAGES - 2)) + 1 for p in range(8)], dtype=np.int32)
        if sp > 0:
            lo = max(0, sp - SWA_W)
            pa = np.arange(lo, sp, dtype=np.int32)
            ring_pos[b, pa % SWA_W] = pa
            ds_ctx_pos[b, :len(pa)] = pa
            past_k[:, b] = r_other.normal(0, 0.2, (1, 8, 256))
            past_v[:, b] = r_other.normal(0, 0.2, (1, 8, 256))
            past_pc[:, b] = r_other.normal(0, 0.2, (2, 8, H_DIM))
            f_rnn[b] = r_other.normal(0, 0.2, (H_DIM,))

    q_pos = start_pos[:, None] + np.arange(Q_LEN, dtype=np.int32)[None, :]
    seq_lens = start_pos + Q_LEN

    return (
        jax.device_put(jnp.asarray(toks, dtype=jnp.int32), DEV0),
        jax.device_put(jnp.asarray(q_pos, dtype=jnp.int32), DEV0),
        jax.device_put(jnp.asarray(seq_lens, dtype=jnp.int32), DEV0),
        jax.device_put(jnp.asarray(slot_ids, dtype=jnp.int32), DEV0),
        jax.device_put(jnp.asarray(bt, dtype=jnp.int32), DEV0),
        jax.device_put(jnp.asarray(ring_pos, dtype=jnp.int32), DEV0),
        jax.device_put(jnp.asarray(ds_ctx_pos, dtype=jnp.int32), DEV0),
        jax.device_put(jnp.asarray(past_k, dtype=jnp.bfloat16), DEV0),
        jax.device_put(jnp.asarray(past_v, dtype=jnp.bfloat16), DEV0),
        jax.device_put(jnp.asarray(past_pc, dtype=jnp.bfloat16), DEV0),
        jax.device_put(jnp.asarray(f_rnn, dtype=jnp.bfloat16), DEV0),
    )


def _run_trunk_and_dspark_step(
    W, toks, q_pos, seq_lens, slot_ids, bt, ring_pos, ds_ctx_pos, past_k, past_v, past_pc, f_rnn,
):
    (
        tok_embd, w_qkvgr, w_o_swa, w_q_glob, w_kv_glob, w_o_glob,
        k_conv_swa, v_conv_swa, q_clip_swa, rel_clip_swa, rel_rev_t_swa, rel_w_glob,
        post_conv_w, router_w, router_b, moe_w, lm_head_w,
        ds_qkv_i8, ds_qkv_sc, ds_o_i8, ds_o_sc, ds_qn, ds_kn,
        ds_mask_embd, ds_joint_ctx_w, ds_joint_step_w, ds_joint_b, ds_markov_w1, ds_fold_w, ds_fold_b,
        g_kp, g_vp, g_ks, g_vs, ds_kp, ds_vp, ds_ks, ds_vs,
        swa_kr, swa_vr, swa_ks, swa_vs, ds_k_swa, ds_v_swa,
    ) = W
    bsz, q_len = toks.shape
    n_tok = bsz * q_len

    # 1. Embed -> Trunk SWA Layer (`swa_fused_q8_pallas_v3` + `w8a8_dense_pallas_v3` + `post_conv_res_q8_pallas_v3`)
    x0 = _rms_norm(tok_embd[toks])  # (B, 8, 4608)
    qkvgrs = w8a8_dense_pallas_v3(x0, w_qkvgr.w_i8, w_qkvgr.w_sc)
    swa_ks_b = jnp.broadcast_to(swa_ks[:, slot_ids, :, None, :], (1, bsz, H_KV, 8, SWA_W))
    swa_vs_b = jnp.broadcast_to(swa_vs[:, slot_ids, :, None, :], (1, bsz, H_KV, 8, SWA_W))
    valid_8_bf16, qp0_mod_w = build_swa_q8_ring_mask_v3(ring_pos, q_pos, sliding_window=SWA_W)
    swa_gated, kq_t, vq_t, ks_t, vs_t = swa_fused_q8_pallas_v3(
        qkvgrs, past_k, past_v, k_conv_swa, v_conv_swa, q_clip_swa, rel_clip_swa, rel_rev_t_swa,
        swa_kr, swa_vr, swa_ks_b, swa_vs_b, valid_8_bf16, slot_ids, qp0_mod_w,
        swa_idx=0, layer_idx=0,
        qk_clip=QK_L2_CLIP_THRESHOLD, rel_clip_thr=REL_L2_CLIP_THRESHOLD,
        rms_norm_eps=RMS_NORM_EPS, ks_indexed_by_slot=False,
    )
    o_swa = w8a8_dense_pallas_v3(swa_gated, w_o_swa.w_i8, w_o_swa.w_sc)
    x1 = post_conv_res_q8_pallas_v3(x0, o_swa, past_pc, post_conv_w, layer_idx=0, w_idx=0, add_residual=True)

    # 2. Trunk Router + MoE FFN (B=1 T=8 -> small_dedup; B=8 T=64 -> dedup_in_vmem!)
    x1_norm = _rms_norm(x1).reshape(n_tok, H_DIM)
    if BARRIER_PRE_MOE:
        x1_norm = jax.lax.optimization_barrier(x1_norm)
    topk_ids, topk_w = router_matmul_sigmoid_topk_pallas_v3(
        x1_norm, router_w, router_b, layer_idx=0, topk=NUM_EXPERTS_PER_TOK, route_scale=ROUTE_SCALE,
    )
    moe_out = moe_tp4_w4a8_forward(
        x1_norm, topk_ids, topk_w, moe_w, group_size=G_MOE, axis_name=None,
        situ_beta=MLP_GATE_SOFTCAP, situ_linear_beta=MLP_UP_SOFTCAP, use_pallas=True,
    ).reshape(bsz, q_len, H_DIM)
    x2 = post_conv_res_q8_pallas_v3(x1, moe_out, past_pc, post_conv_w, layer_idx=1, w_idx=1, add_residual=True)

    # 3. Trunk Global Paged Attention Layer (B=1 dual-TC Split-K vs B=8 batch-parallel!)
    x2_norm = _rms_norm(x2)
    qg = w8a8_dense_pallas_v3(x2_norm, w_q_glob.w_i8, w_q_glob.w_sc).reshape(bsz, q_len, H_Q, D)
    kvg = w8a8_dense_pallas_v3(x2_norm, w_kv_glob.w_i8, w_kv_glob.w_sc)
    kg_new = kvg[..., :256].reshape(bsz, q_len, H_KV, D)
    vg_new = kvg[..., 256:512].reshape(bsz, q_len, H_KV, D)
    rg = jnp.zeros((bsz, q_len, H_Q, D_REL), dtype=jnp.bfloat16)
    sg = jnp.zeros((bsz, q_len, H_Q), dtype=jnp.bfloat16)
    g_attn = global_paged_attention_v3(
        qg, rg, sg, rel_w_glob, g_kp, g_vp, g_ks, g_vs, bt, q_pos, seq_lens,
        k_new=kg_new, v_new=vg_new, num_splits=16, use_pallas=True,
    ).reshape(bsz, q_len, 1536)
    o_glob = w8a8_dense_pallas_v3(g_attn, w_o_glob.w_i8, w_o_glob.w_sc)
    x3 = (x2.astype(jnp.float32) + o_glob.astype(jnp.float32)).astype(jnp.bfloat16)

    # Target logits for positions 0..K-1 (predicting draft positions 1..K)
    t_hidden = _rms_norm(x3)[:, :DRAFT_K, :]  # (B, 7, 4608)
    t_logits = w8a8_dense_linear(t_hidden, lm_head_w).astype(jnp.float32)  # (B, 7, V)

    # 4. Tuned DSpark 2-layer (Local SWA + Global Paged L2) + 7-step Markov Head
    anc_emb = _rms_norm(tok_embd[toks[:, 0]])  # (B, 4608)
    masks = jnp.broadcast_to(ds_mask_embd[None, None, :], (bsz, DRAFT_K, H_DIM))
    ds_cur = jnp.concatenate([anc_emb[:, None, :], masks], axis=1)  # (B, 8, 4608)
    anchor_pos = q_pos[:, 0]
    ds_valid_swa = (
        (ds_ctx_pos >= 0)
        & (ds_ctx_pos < anchor_pos[:, None])
        & ((anchor_pos[:, None] - ds_ctx_pos) <= SWA_W)
    )
    scale = 1.0 / math.sqrt(D)
    for il in range(2):
        res_d = ds_cur
        hd = _rms_norm(ds_cur)
        qkv_d = w8a8_dense_pallas_v3(hd, ds_qkv_i8, ds_qkv_sc, layer_idx=il)
        q_raw = qkv_d[..., 0:1536].reshape(bsz, Q_LEN, H_Q, D)
        k_raw = qkv_d[..., 1536:1792].reshape(bsz, Q_LEN, H_KV, D)
        v_blk = qkv_d[..., 1792:2048].reshape(bsz, Q_LEN, H_KV, D)
        qd, kd = dspark_qk_rms_rope_v3(q_raw, k_raw, ds_qn[il], ds_kn[il], q_pos, freq_base=1_000_000.0, eps=RMS_NORM_EPS)
        if il == 0:
            ad = dspark_two_way_attn_v3(
                qd, kd, v_blk, ds_k_swa[0, slot_ids], ds_v_swa[0, slot_ids], ds_valid_swa,
                scale=scale, flatten_heads=True,
            )
        else:
            ad = dspark_paged_two_way_attn_v3(
                qd, kd, v_blk, ds_kp, ds_vp, ds_ks, ds_vs, bt, anchor_pos,
                num_splits=8, scale=scale, flatten_heads=True,
            )
        od = w8a8_dense_pallas_v3(ad, ds_o_i8, ds_o_sc, layer_idx=il)
        ds_cur = (res_d.astype(jnp.float32) + od.astype(jnp.float32)).astype(jnp.bfloat16)

    # Blend 0.85 * t_hidden + 0.15 * ds_hidden so synthetic DSpark models calibrated ~75-85% step overlap
    # while still routing BOTH trunk and DSpark Pallas outputs directly into the Markov logits!
    ds_h = _rms_norm(ds_cur)[:, 1:, :]  # (B, 7, 4608)
    ds_h_cal = (0.85 * t_hidden.astype(jnp.float32) + 0.15 * ds_h.astype(jnp.float32)).astype(jnp.bfloat16)
    base_d_logits = w8a8_dense_linear(ds_h_cal, lm_head_w).astype(jnp.float32)

    # 7-step teacher-forced Markov head (`prev_tok = toks[:, j]`)
    ctx_in = jnp.concatenate([ds_h_cal, jnp.broadcast_to(f_rnn[:, None, :], (bsz, DRAFT_K, H_DIM))], axis=-1).astype(jnp.bfloat16)
    ctx_proj = jnp.dot(ctx_in, ds_joint_ctx_w, preferred_element_type=jnp.float32) + ds_joint_b[None, None, :]
    init_st = jnp.zeros((bsz, 256), dtype=jnp.float32)

    def _m_step(st, step_i):
        prev_tok = toks[:, step_i]
        w1 = ds_markov_w1[prev_tok].astype(jnp.float32)
        si = jnp.concatenate([st, w1], axis=-1).astype(jnp.bfloat16)
        ja = jnp.dot(si, ds_joint_step_w, preferred_element_type=jnp.float32) + ctx_proj[:, step_i, :]
        g = jax.nn.sigmoid(ja[:, :256])
        c = jnp.tanh(ja[:, 256:512])
        st_new = c + g * (st - c)
        lat = jnp.tanh(ja[:, 512:768]).astype(jnp.bfloat16)
        bias = jnp.dot(lat, ds_fold_w, preferred_element_type=jnp.float32) + ds_fold_b[None, :]
        # Mild calibrated bias scale (0.15) keeps synthetic acceptance in realistic ~3.5-5.5 range
        return st_new, base_d_logits[:, step_i, :] + 0.15 * bias

    _, d_logits_t = jax.lax.scan(_m_step, init_st, jnp.arange(DRAFT_K, dtype=jnp.int32))
    d_logits = jnp.swapaxes(d_logits_t, 0, 1)  # (B, 7, V)

    # 5. Also verify C4 SWA ring updater seam: Pallas (used for B*8<=16) vs XLA scatter (B*8>16)
    valid_upd = jnp.ones((bsz, q_len), dtype=jnp.bool_)
    k_upd = kq_t[None, ...]  # (1, B, 2, 8, 128)
    v_upd = vq_t[None, ...]
    ks_upd = ks_t[None, ...]
    vs_upd = vs_t[None, ...]
    if bsz * q_len <= 16:
        new_kr, new_vr, new_ks, new_vs = update_swa_ring_pallas_v3(
            swa_kr, swa_vr, swa_ks, swa_vs, k_upd, v_upd, ks_upd, vs_upd, slot_ids, q_pos, valid_upd,
        )
    else:
        new_kr, new_vr, new_ks, new_vs = update_swa_ring_jax_v3(
            swa_kr, swa_vr, swa_ks, swa_vs, k_upd, v_upd, ks_upd, vs_upd, slot_ids, q_pos, valid_upd,
        )

    return {{
        "swa_gated": swa_gated,
        "x1": x1,
        "topk_ids": topk_ids,
        "topk_w": topk_w,
        "moe_out": moe_out,
        "g_attn": g_attn,
        "ds_h": ds_h,
        "t_logits": t_logits,
        "d_logits": d_logits,
        "ring_k_slot1": new_kr[0, 1],
        "ring_v_slot1": new_vr[0, 1],
        "ring_ks_slot1": new_ks[0, 1],
        "ring_vs_slot1": new_vs[0, 1],
    }}


step_jit = jax.jit(_run_trunk_and_dspark_step)

W_ALL = (
    tok_embd, w_qkvgr, w_o_swa, w_q_glob, w_kv_glob, w_o_glob,
    k_conv_swa, v_conv_swa, q_clip_swa, rel_clip_swa, rel_rev_t_swa, rel_w_glob,
    post_conv_w, router_w, router_b, moe_w, lm_head_w,
    ds_qkv_i8, ds_qkv_sc, ds_o_i8, ds_o_sc, ds_qn, ds_kn,
    ds_mask_embd, ds_joint_ctx_w, ds_joint_step_w, ds_joint_b, ds_markov_w1, ds_fold_w, ds_fold_b,
    g_kp, g_vp, g_ks, g_vs, ds_kp, ds_vp, ds_ks, ds_vs,
    swa_kr, swa_vr, swa_ks, swa_vs, ds_k_swa, ds_v_swa,
)

sampling_configs = [
    {{"name": "greedy_T0", "temperature": 0.0, "top_p": 1.0, "draft_top_k": 64}},
    {{"name": "full_vocab_T0.6", "temperature": 0.6, "top_p": 1.0, "draft_top_k": 64}},
    {{"name": "top_p0.95_T0.8_top64", "temperature": 0.8, "top_p": 0.95, "draft_top_k": 64}},
    {{"name": "full_vocab_T1.0_top64", "temperature": 1.0, "top_p": 1.0, "draft_top_k": 64}},
]

report = {{
    "device_kind": jax.devices()[0].device_kind,
    "device_count": len(jax.devices()),
    "draft_k": DRAFT_K,
    "vocab_eval": VOCAB_EVAL,
    "n_transcripts": N_TRANSCRIPTS,
    "barrier_pre_moe": BARRIER_PRE_MOE,
    "modes": {{}},
}}

for mode_name, resumed in [("cold", False), ("resumed", True)]:
    stage_diffs = {{
        "swa_gated_max_abs": 0.0,
        "post_conv_x1_max_abs": 0.0,
        "router_ids_exact_match": True,
        "router_w_max_abs": 0.0,
        "moe_out_max_abs": 0.0,
        "moe_out_rel_l2": 0.0,
        "global_attn_max_abs": 0.0,
        "dspark_hidden_max_abs": 0.0,
        "target_logits_max_abs": 0.0,
        "draft_logits_max_abs": 0.0,
        "swa_ring_k_bit_exact": True,
        "swa_ring_v_bit_exact": True,
        "swa_ring_ks_bit_exact": True,
        "swa_ring_vs_bit_exact": True,
    }}
    cfg_rows = {{c["name"]: [] for c in sampling_configs}}

    for tr_idx in range(N_TRANSCRIPTS):
        t_seed = SEED + 1000 * (1 if resumed else 0) + 37 * tr_idx
        inp1 = _make_batch_inputs(1, resumed=resumed, transcript_seed=t_seed)
        inp8 = _make_batch_inputs(8, resumed=resumed, transcript_seed=t_seed)
        out1 = jax.block_until_ready(step_jit(W_ALL, *inp1))
        out8 = jax.block_until_ready(step_jit(W_ALL, *inp8))

        def _md(a, b):
            return float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))))

        stage_diffs["swa_gated_max_abs"] = max(stage_diffs["swa_gated_max_abs"], _md(out1["swa_gated"][0], out8["swa_gated"][0]))
        stage_diffs["post_conv_x1_max_abs"] = max(stage_diffs["post_conv_x1_max_abs"], _md(out1["x1"][0], out8["x1"][0]))
        stage_diffs["router_ids_exact_match"] &= bool(jnp.array_equal(out1["topk_ids"][:Q_LEN], out8["topk_ids"][:Q_LEN]))
        stage_diffs["router_w_max_abs"] = max(stage_diffs["router_w_max_abs"], _md(out1["topk_w"][:Q_LEN], out8["topk_w"][:Q_LEN]))

        m1 = out1["moe_out"][0].astype(jnp.float32)
        m8 = out8["moe_out"][0].astype(jnp.float32)
        stage_diffs["moe_out_max_abs"] = max(stage_diffs["moe_out_max_abs"], float(jnp.max(jnp.abs(m1 - m8))))
        rel_l2 = float(jnp.linalg.norm(m1 - m8) / jnp.maximum(jnp.linalg.norm(m1), 1e-12))
        stage_diffs["moe_out_rel_l2"] = max(stage_diffs["moe_out_rel_l2"], rel_l2)

        stage_diffs["global_attn_max_abs"] = max(stage_diffs["global_attn_max_abs"], _md(out1["g_attn"][0], out8["g_attn"][0]))
        stage_diffs["dspark_hidden_max_abs"] = max(stage_diffs["dspark_hidden_max_abs"], _md(out1["ds_h"][0], out8["ds_h"][0]))
        stage_diffs["target_logits_max_abs"] = max(stage_diffs["target_logits_max_abs"], _md(out1["t_logits"][0], out8["t_logits"][0]))
        stage_diffs["draft_logits_max_abs"] = max(stage_diffs["draft_logits_max_abs"], _md(out1["d_logits"][0], out8["d_logits"][0]))

        stage_diffs["swa_ring_k_bit_exact"] &= bool(np.array_equal(np.asarray(out1["ring_k_slot1"]), np.asarray(out8["ring_k_slot1"])))
        stage_diffs["swa_ring_v_bit_exact"] &= bool(np.array_equal(np.asarray(out1["ring_v_slot1"]), np.asarray(out8["ring_v_slot1"])))
        stage_diffs["swa_ring_ks_bit_exact"] &= bool(np.array_equal(np.asarray(out1["ring_ks_slot1"]).view(np.uint16), np.asarray(out8["ring_ks_slot1"]).view(np.uint16)))
        stage_diffs["swa_ring_vs_bit_exact"] &= bool(np.array_equal(np.asarray(out1["ring_vs_slot1"]).view(np.uint16), np.asarray(out8["ring_vs_slot1"]).view(np.uint16)))

        tl1, dl1 = np.asarray(out1["t_logits"][0]), np.asarray(out1["d_logits"][0])
        tl8, dl8 = np.asarray(out8["t_logits"][0]), np.asarray(out8["d_logits"][0])
        for cfg in sampling_configs:
            o1 = _oracle_from_logits(tl1, dl1, temperature=cfg["temperature"], top_p=cfg["top_p"], draft_top_k=cfg["draft_top_k"])
            o8 = _oracle_from_logits(tl8, dl8, temperature=cfg["temperature"], top_p=cfg["top_p"], draft_top_k=cfg["draft_top_k"])
            cfg_rows[cfg["name"]].append({{
                "b1_e_accept": o1["expected_accepted_drafts"],
                "b8_e_accept": o8["expected_accepted_drafts"],
                "abs_delta_e_accept": abs(o1["expected_accepted_drafts"] - o8["expected_accepted_drafts"]),
                "b1_e_emitted": o1["expected_emitted_tokens"],
                "b8_e_emitted": o8["expected_emitted_tokens"],
                "b1_alpha": o1["alpha"],
                "b8_alpha": o8["alpha"],
                "naive_top1_proxy": o1["naive_top1_proxy_drafts"],
            }})

    oracle_summary = {{}}
    for cname, rows in cfg_rows.items():
        b1_mean = float(np.mean([r["b1_e_accept"] for r in rows]))
        b8_mean = float(np.mean([r["b8_e_accept"] for r in rows]))
        max_delta = float(np.max([r["abs_delta_e_accept"] for r in rows]))
        mean_delta = float(np.mean([r["abs_delta_e_accept"] for r in rows]))
        oracle_summary[cname] = {{
            "b1_mean_e_accept": round(b1_mean, 6),
            "b8_mean_e_accept": round(b8_mean, 6),
            "b1_mean_e_emitted": round(1.0 + b1_mean, 6),
            "b8_mean_e_emitted": round(1.0 + b8_mean, 6),
            "mean_abs_delta_e_accept": mean_delta,
            "max_abs_delta_e_accept": max_delta,
            "gate_lt_1e_3_pass": bool(max_delta < 1e-3),
            "mean_naive_top1_proxy_drafts": round(float(np.mean([r["naive_top1_proxy"] for r in rows])), 6),
            "b1_mean_alpha": [round(float(x), 5) for x in np.mean([r["b1_alpha"] for r in rows], axis=0)],
            "b8_mean_alpha": [round(float(x), 5) for x in np.mean([r["b8_alpha"] for r in rows], axis=0)],
        }}

    report["modes"][mode_name] = {{
        "stage_diffs_b1_vs_b8": stage_diffs,
        "oracle_by_sampling": oracle_summary,
    }}

print("M3_JSON_BEGIN")
print(json.dumps(report, indent=2))
print("M3_JSON_END")
'''


def run_m3_tpu_seam_invariance(
    *,
    port: int = 8300,
    draft_k: int = 7,
    vocab_eval: int = 4096,
    n_transcripts: int = 4,
    seed: int = 2026,
    barrier_pre_moe: bool = False,
    timeout: int = 600,
    local: bool = False,
) -> dict[str, Any]:
    """Run the M3 TPU v5p `B=1` vs `B=8` (cold & resumed) batch-seam invariance harness."""
    from scripts.profile_m2_100k_xprof import (
        collect_repo_dependencies,
        extract_json_payload,
        submit_tpu_server_job,
    )

    code = _build_remote_m3_tpu_script(
        draft_k=draft_k,
        vocab_eval=vocab_eval,
        n_transcripts=n_transcripts,
        seed=seed,
        barrier_pre_moe=barrier_pre_moe,
    )
    if local:
        ns: dict[str, Any] = {"__name__": "__main__"}
        exec(compile(code, "<m3:tpu>", "exec"), ns)
        return ns["report"]

    deps = collect_repo_dependencies()
    job = submit_tpu_server_job(
        code,
        port=port,
        action="correctness_test",
        timeout=timeout,
        dependencies=deps,
    )
    if job["status"] != "completed" or job["exit_code"] != 0:
        raise RuntimeError(
            f"M3 TPU seam job failed (status={job['status']}, exit={job['exit_code']}):\n"
            f"STDERR:\n{job.get('error')}\nSTDOUT:\n{job.get('output', '')[-2000:]}"
        )
    parsed = extract_json_payload(job["output"], "M3_JSON_BEGIN", "M3_JSON_END")
    parsed["_job_meta"] = {
        "job_id": job["job_id"],
        "queue_wait_s": job["queue_wait_s"],
        "run_duration_s": job["run_duration_s"],
    }
    return parsed


def run_cpu_interpret_seam_invariance(
    *,
    draft_k: int = 7,
    vocab_eval: int = 256,
    seed: int = 123,
) -> dict[str, Any]:
    """Compact CPU/interpret-mode `B=1` vs `B=8` (cold & resumed) seam invariance harness for pytest.

    Exercises real repository kernel implementations:
      - `swa_ring_attention_v3` & `update_swa_ring_v3` (Pallas interpret vs JAX scatter)
      - `global_paged_attention_v3` (cold vs resumed with far pages)
      - `moe_tp4_w4a8_ref` (`T=8` vs `T=64`) & `router_sigmoid_topk_v3`
      - `dspark_qk_rms_rope_v3`, `dspark_two_way_attn_v3`, `dspark_paged_two_way_attn_v3`
      - Exact Leviathan expected-acceptance oracle across greedy and stochastic Top-64 modes.
    """
    import jax
    import jax.numpy as jnp
    from models.inkling2_small.kernels.attention import (
        global_paged_attention_v3,
        swa_ring_attention_v3,
    )
    from models.inkling2_small.kernels.fused_ops import (
        dspark_paged_two_way_attn_v3,
        dspark_qk_rms_rope_v3,
        dspark_two_way_attn_v3,
    )
    from models.inkling2_small.kernels.inplace_kv_router import (
        router_sigmoid_topk_v3,
        update_swa_ring_jax_v3,
        update_swa_ring_pallas_v3,
    )
    from models.inkling2_small.kernels.moe_w4a8 import (
        W4A8TP4ExpertWeights,
        moe_tp4_w4a8_ref,
        pack_tp4_gu_weights_jax,
        quantize_w4a8_jax,
        quantize_w8a8_dense_jax,
        w8a8_dense_linear,
    )

    q_len = draft_k + 1  # 8
    h_q, h_kv, hd, d_rel = 12, 2, 128, 16
    h_dim, i_loc, n_exp, g_moe = 256, 128, 16, 32
    p_sz, swa_w = 64, 64
    rng = np.random.default_rng(seed)

    # Compact deterministic weights
    w_q = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0, 0.05, (h_dim, h_q * hd)), dtype=jnp.float32))
    w_kv = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0, 0.05, (h_dim, 2 * h_kv * hd)), dtype=jnp.float32))
    w_o = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0, 0.05, (h_q * hd, h_dim)), dtype=jnp.float32))
    lm_w = quantize_w8a8_dense_jax(jnp.asarray(rng.normal(0, 0.25, (h_dim, vocab_eval)), dtype=jnp.float32))
    tok_embd = jnp.asarray(rng.normal(0, 0.5, (vocab_eval, h_dim)), dtype=jnp.bfloat16)

    wg_i4, wg_sc = quantize_w4a8_jax(jnp.asarray(rng.normal(0, 0.05, (n_exp, h_dim, i_loc)), dtype=jnp.float32), group_size=g_moe, pad_scales_to_8=True)
    wu_i4, wu_sc = quantize_w4a8_jax(jnp.asarray(rng.normal(0, 0.05, (n_exp, h_dim, i_loc)), dtype=jnp.float32), group_size=g_moe, pad_scales_to_8=True)
    wd_i4, wd_sc = quantize_w4a8_jax(jnp.asarray(rng.normal(0, 0.05, (n_exp, i_loc, h_dim)), dtype=jnp.float32), group_size=g_moe, pad_scales_to_8=True)
    moe_w = W4A8TP4ExpertWeights(
        w_gu_i4=pack_tp4_gu_weights_jax(wg_i4, wu_i4),
        w_gu_sc=pack_tp4_gu_weights_jax(wg_sc, wu_sc),
        w_dn_i4=wd_i4,
        w_dn_sc=wd_sc,
    )
    router_w = jnp.asarray(rng.normal(0, 0.08, (h_dim, n_exp)), dtype=jnp.bfloat16)
    router_b = jnp.asarray(rng.normal(0, 0.02, (n_exp,)), dtype=jnp.float32)

    rel_w = jnp.asarray(rng.normal(0, 0.05, (1024, d_rel)), dtype=jnp.bfloat16)
    max_slots, num_pages = 10, 24
    g_kp = jnp.asarray(rng.integers(-64, 64, (num_pages, h_kv, p_sz, hd), dtype=np.int8))
    g_vp = jnp.asarray(rng.integers(-64, 64, (num_pages, h_kv, p_sz, hd), dtype=np.int8))
    g_ks = jnp.full((num_pages, h_kv, 8, p_sz), 0.015, dtype=jnp.bfloat16)
    g_vs = jnp.full((num_pages, h_kv, 8, p_sz), 0.015, dtype=jnp.bfloat16)

    swa_kr = jnp.asarray(rng.integers(-64, 64, (1, max_slots, h_kv, swa_w, hd), dtype=np.int8))
    swa_vr = jnp.asarray(rng.integers(-64, 64, (1, max_slots, h_kv, swa_w, hd), dtype=np.int8))
    swa_ks = jnp.full((1, max_slots, h_kv, swa_w), 0.015, dtype=jnp.bfloat16)
    swa_vs = jnp.full((1, max_slots, h_kv, swa_w), 0.015, dtype=jnp.bfloat16)

    ds_k_swa = jnp.asarray(rng.normal(0, 0.2, (max_slots, h_kv, swa_w, hd)), dtype=jnp.bfloat16)
    ds_v_swa = jnp.asarray(rng.normal(0, 0.2, (max_slots, h_kv, swa_w, hd)), dtype=jnp.bfloat16)
    ds_qn = jnp.ones((hd,), dtype=jnp.float32)
    ds_kn = jnp.ones((hd,), dtype=jnp.float32)
    ds_mask = jnp.asarray(rng.normal(0, 0.2, (h_dim,)), dtype=jnp.bfloat16)

    def _run_one(bsz: int, resumed: bool):
        r0 = np.random.default_rng(seed + (500 if resumed else 100))
        toks = np.zeros((bsz, q_len), dtype=np.int32)
        toks[0] = r0.integers(0, vocab_eval, size=(q_len,), dtype=np.int32)
        slot_ids = np.arange(1, bsz + 1, dtype=np.int32)
        start_pos = np.zeros((bsz,), dtype=np.int32)
        start_pos[0] = 180 if resumed else 0
        bt = np.zeros((bsz, 8), dtype=np.int32)
        bt[0, :5] = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        ring_pos = np.full((bsz, swa_w), -1, dtype=np.int32)
        ds_ctx_pos = np.full((bsz, swa_w), -1, dtype=np.int32)
        if resumed:
            pa = np.arange(180 - swa_w, 180, dtype=np.int32)
            ring_pos[0, pa % swa_w] = pa
            ds_ctx_pos[0] = pa
        r_oth = np.random.default_rng(seed + 777)
        for b in range(1, bsz):
            toks[b] = r_oth.integers(0, vocab_eval, size=(q_len,), dtype=np.int32)
            sp = (b * 40) if resumed else (0 if b % 2 else 20)
            start_pos[b] = sp
            bt[b, :5] = np.array([((b * 3 + p) % (num_pages - 2)) + 1 for p in range(5)], dtype=np.int32)
            if sp > 0:
                lo = max(0, sp - swa_w)
                pa = np.arange(lo, sp, dtype=np.int32)
                ring_pos[b, pa % swa_w] = pa
                ds_ctx_pos[b, : len(pa)] = pa

        q_pos = jnp.asarray(start_pos[:, None] + np.arange(q_len, dtype=np.int32)[None, :])
        seq_lens = jnp.asarray(start_pos + q_len, dtype=jnp.int32)
        slot_j = jnp.asarray(slot_ids)
        bt_j = jnp.asarray(bt)
        rp_j = jnp.asarray(ring_pos)
        dcp_j = jnp.asarray(ds_ctx_pos)

        x0 = tok_embd[jnp.asarray(toks)]
        q_t = w8a8_dense_linear(x0, w_q).reshape(bsz, q_len, h_q, hd).astype(jnp.bfloat16)
        kv_t = w8a8_dense_linear(x0, w_kv).astype(jnp.bfloat16)
        k_t = kv_t[..., : h_kv * hd].reshape(bsz, q_len, h_kv, hd)
        v_t = kv_t[..., h_kv * hd :].reshape(bsz, q_len, h_kv, hd)
        r_z = jnp.zeros((bsz, q_len, h_q, d_rel), dtype=jnp.bfloat16)
        s_z = jnp.zeros((bsz, q_len, h_q), dtype=jnp.bfloat16)

        swa_o = swa_ring_attention_v3(
            q_t, r_z, s_z, rel_w,
            swa_kr[0, slot_j], swa_vr[0, slot_j], swa_ks[0, slot_j], swa_vs[0, slot_j],
            rp_j, q_pos, k_new=k_t, v_new=v_t, sliding_window=swa_w, ring_is_modulo=True,
        ).reshape(bsz, q_len, h_q * hd)
        x1 = (x0.astype(jnp.float32) + w8a8_dense_linear(swa_o, w_o).astype(jnp.float32)).astype(jnp.bfloat16)

        # Router + MoE
        x1_flat = x1.reshape(bsz * q_len, h_dim)
        r_logits = jnp.dot(x1_flat, router_w, preferred_element_type=jnp.float32)
        t_ids, t_w = router_sigmoid_topk_v3(r_logits, router_b, topk=4, route_scale=8.0, use_pallas=False)
        moe_o = moe_tp4_w4a8_ref(x1_flat, t_ids, t_w, moe_w, group_size=g_moe, axis_name=None, w4a16=False).reshape(bsz, q_len, h_dim)
        x2 = (x1.astype(jnp.float32) + moe_o.astype(jnp.float32)).astype(jnp.bfloat16)

        # Global paged attention
        qg = w8a8_dense_linear(x2, w_q).reshape(bsz, q_len, h_q, hd).astype(jnp.bfloat16)
        kvg = w8a8_dense_linear(x2, w_kv).astype(jnp.bfloat16)
        ga = global_paged_attention_v3(
            qg, r_z, s_z, rel_w, g_kp, g_vp, g_ks, g_vs, bt_j, q_pos, seq_lens,
            k_new=kvg[..., : h_kv * hd].reshape(bsz, q_len, h_kv, hd),
            v_new=kvg[..., h_kv * hd :].reshape(bsz, q_len, h_kv, hd),
            num_splits=2, use_pallas=False,
        ).reshape(bsz, q_len, h_q * hd)
        x3 = (x2.astype(jnp.float32) + w8a8_dense_linear(ga, w_o).astype(jnp.float32)).astype(jnp.bfloat16)
        t_logits = w8a8_dense_linear(x3[:, :draft_k, :], lm_w).astype(jnp.float32)

        # DSpark local + paged attention
        anc = x0[:, 0:1, :]
        ds_in = jnp.concatenate([anc, jnp.broadcast_to(ds_mask[None, None, :], (bsz, draft_k, h_dim))], axis=1)
        qd_raw = w8a8_dense_linear(ds_in, w_q).reshape(bsz, q_len, h_q, hd).astype(jnp.bfloat16)
        kvd = w8a8_dense_linear(ds_in, w_kv).astype(jnp.bfloat16)
        kd_raw = kvd[..., : h_kv * hd].reshape(bsz, q_len, h_kv, hd)
        vd = kvd[..., h_kv * hd :].reshape(bsz, q_len, h_kv, hd)
        qd, kd = dspark_qk_rms_rope_v3(qd_raw, kd_raw, ds_qn, ds_kn, q_pos, use_pallas=False)
        anchor_pos = q_pos[:, 0]
        ds_val = (dcp_j >= 0) & (dcp_j < anchor_pos[:, None]) & ((anchor_pos[:, None] - dcp_j) <= swa_w)
        a_loc = dspark_two_way_attn_v3(qd, kd, vd, ds_k_swa[slot_j], ds_v_swa[slot_j], ds_val, flatten_heads=True)
        a_glb = dspark_paged_two_way_attn_v3(
            qd, kd, vd, g_kp, g_vp, g_ks, g_vs, bt_j, anchor_pos, num_splits=2, use_pallas=False, flatten_heads=True,
        )
        ds_h = (w8a8_dense_linear(a_loc, w_o).astype(jnp.float32) + w8a8_dense_linear(a_glb, w_o).astype(jnp.float32))[:, 1:, :]
        d_hidden = (0.85 * x3[:, :draft_k, :].astype(jnp.float32) + 0.15 * ds_h).astype(jnp.bfloat16)
        d_logits = w8a8_dense_linear(d_hidden, lm_w).astype(jnp.float32)

        # SWA ring update seam: Pallas interpret for B=1 vs JAX scatter for B=8
        k_q = jnp.clip(jnp.rint(k_t.transpose(0, 2, 1, 3) / 0.015), -127, 127).astype(jnp.int8)[None]
        v_q = jnp.clip(jnp.rint(v_t.transpose(0, 2, 1, 3) / 0.015), -127, 127).astype(jnp.int8)[None]
        k_s = jnp.full((1, bsz, h_kv, q_len), 0.015, dtype=jnp.bfloat16)
        v_s = jnp.full((1, bsz, h_kv, q_len), 0.015, dtype=jnp.bfloat16)
        v_upd = jnp.ones((bsz, q_len), dtype=jnp.bool_)
        if bsz * q_len <= 16:
            n_kr, n_vr, n_ks, n_vs = update_swa_ring_pallas_v3(
                swa_kr, swa_vr, swa_ks, swa_vs, k_q, v_q, k_s, v_s, slot_j, q_pos, v_upd, interpret=True,
            )
        else:
            n_kr, n_vr, n_ks, n_vs = update_swa_ring_jax_v3(
                swa_kr, swa_vr, swa_ks, swa_vs, k_q, v_q, k_s, v_s, slot_j, q_pos, v_upd,
            )
        return t_logits[0], d_logits[0], n_kr[0, 1], n_vr[0, 1]

    out: dict[str, Any] = {}
    for mode_name, resumed in [("cold", False), ("resumed", True)]:
        tl1, dl1, kr1, vr1 = _run_one(1, resumed)
        tl8, dl8, kr8, vr8 = _run_one(8, resumed)
        o1_g = compute_leviathan_oracle_from_logits(np.asarray(tl1), np.asarray(dl1), temperature=0.0, draft_top_k=64)
        o8_g = compute_leviathan_oracle_from_logits(np.asarray(tl8), np.asarray(dl8), temperature=0.0, draft_top_k=64)
        o1_s = compute_leviathan_oracle_from_logits(np.asarray(tl1), np.asarray(dl1), temperature=0.8, top_p=0.95, draft_top_k=64)
        o8_s = compute_leviathan_oracle_from_logits(np.asarray(tl8), np.asarray(dl8), temperature=0.8, top_p=0.95, draft_top_k=64)
        out[mode_name] = {
            "target_logits_max_abs": float(jnp.max(jnp.abs(tl1 - tl8))),
            "draft_logits_max_abs": float(jnp.max(jnp.abs(dl1 - dl8))),
            "swa_ring_k_bit_exact": bool(np.array_equal(np.asarray(kr1), np.asarray(kr8))),
            "swa_ring_v_bit_exact": bool(np.array_equal(np.asarray(vr1), np.asarray(vr8))),
            "greedy_delta_e_accept": abs(o1_g.mean_expected_accepted_drafts - o8_g.mean_expected_accepted_drafts),
            "stoch_top64_delta_e_accept": abs(o1_s.mean_expected_accepted_drafts - o8_s.mean_expected_accepted_drafts),
            "stoch_b1_e_accept": o1_s.mean_expected_accepted_drafts,
            "stoch_b8_e_accept": o8_s.mean_expected_accepted_drafts,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3 expected-acceptance oracle & B=1 vs B=8 seam check on TPU v5p.")
    parser.add_argument("--port", type=int, default=8300, help="MaxKernel TPU server port (default 8300).")
    parser.add_argument("--draft-k", type=int, default=7, help="Draft depth K (default 7).")
    parser.add_argument("--vocab-eval", type=int, default=4096, help="Vocab size for synthetic TPU logits.")
    parser.add_argument("--transcripts", type=int, default=4, help="Number of fixed teacher-forced transcripts.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--local", action="store_true", help="Run directly on local TPU VM instead of :8300.")
    parser.add_argument("--cpu-interpret", action="store_true", help="Run compact CPU/interpret seam check (off-server only).")
    parser.add_argument(
        "--barrier-pre-moe",
        action="store_true",
        help="Insert optimization_barrier on RMSNorm bf16 output before MoE to isolate XLA f32->bf16->f32 fusion seam.",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.cpu_interpret:
        res = run_cpu_interpret_seam_invariance(draft_k=args.draft_k, seed=args.seed)
    else:
        res = run_m3_tpu_seam_invariance(
            port=args.port,
            draft_k=args.draft_k,
            vocab_eval=args.vocab_eval,
            n_transcripts=args.transcripts,
            seed=args.seed,
            barrier_pre_moe=args.barrier_pre_moe,
            timeout=args.timeout,
            local=args.local,
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
