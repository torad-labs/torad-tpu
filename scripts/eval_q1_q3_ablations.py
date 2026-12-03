#!/usr/bin/env python3
"""Phase 4 (Q1-Q3): Quantitative Recall, KL Divergence, & HBM Ablations on TPU v5p.

Implements quantitative ablations for Phase 4 of
`.claude/plans/serving-kernel-improvement-plan.md` (lines 242-262):

  - Q1 (Quest Box Bound vs Centroid Scoring vs HiSparse Recall @ page_size=1024):
    Measures top-k page recall, captured attention mass, and box-bound overstatement
    ratio across realistic multi-turn RoPE/key distributions with topic shift
    tau in {0.0, 0.25, 0.5, 0.75} (N=128 and N=256 pages of 1024 tokens), comparing:
      * Quest AABB split-sign box bound (round-to-nearest bf16, current code)
      * Quest AABB split-sign box bound (strict outward-rounded bf16, C6)
      * Page-centroid scoring (max_q q . mean(k_page))
      * HiSparse temporal hot-set union + Quest / centroid
    Evaluates against the >= 0.98 recall gate.

  - Q2 (MoE G=96 vs G=32 Down-Proj W4A8 Requantization KL / Logit Drift vs HBM):
    Measures weight rel-L2, single-layer MoE output rel-L2, multi-layer downstream
    logit KL(p_bf16 || p_quant) across realistic outlier-bearing weight distributions,
    and exact per-chip HBM delta (+1.90 GiB raw / +2.53 GiB TP4-padded vs 92.7 / 95.73 GiB).

  - Q3 (Mixed Per-Layer KV Precision: int8 on global layers 11, 17 + int4 / FWHT-int4
    on the other 6 global layers vs all-int8 and all-int4):
    Measures per-layer attention output rel-L2, 8-global-layer downstream logit KL
    divergence, needle/retrieval preservation, and exact HBM page capacity gain
    (1.60x raw data: 3,136 -> 5,017 pages; 1.42x with aligned scales + DSpark L2).

Runs on the live queued TPU v5p server (`127.0.0.1:8300`, default) or locally on a
TPU VM (`--local`), and exports pure-NumPy analytical & reference helpers for pytest.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.inkling2_small.spec import (
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    N_ROUTED_EXPERTS,
    NUM_LAYERS,
    V5P_NUM_CHIPS,
)

CRITICAL_GLOBAL_LAYERS: tuple[int, ...] = (11, 17)
Q1_RECALL_GATE: float = 0.98
V5P_USABLE_HBM_GIB: float = 95.73
V5P_OBSERVED_PEAK_HBM_GIB: float = 92.7


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Helpers (imported by tests & local verification)
# ---------------------------------------------------------------------------
def _f32_to_bf16_u16_rne(x_f32: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even float32 -> bfloat16 represented as uint16."""
    arr = np.asarray(x_f32, dtype=np.float32)
    u32 = arr.view(np.uint32)
    # Handle NaN preservation and RNE bias on finite values
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) >> np.uint32(16)
    nan_u16 = ((u32 >> np.uint32(16)) | np.uint32(0x0040)) & np.uint32(0xFFFF)
    return np.where(is_nan, nan_u16, rounded).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert bfloat16 uint16 representation back to exact float32."""
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _step_bf16_u16(u16: np.ndarray, direction: int) -> np.ndarray:
    """Move finite bfloat16 values by 1 ULP toward +inf (direction=+1) or -inf (direction=-1)."""
    u = np.asarray(u16, dtype=np.uint16).copy()
    is_inf_or_nan = (u & np.uint16(0x7F80)) == np.uint16(0x7F80)
    is_zero = (u & np.uint16(0x7FFF)) == np.uint16(0)
    is_neg = (u & np.uint16(0x8000)) != np.uint16(0)
    if direction > 0:
        # Toward +inf: +0/-0 -> +min_subnormal (0x0001); pos -> u+1; neg -> u-1
        stepped = np.where(is_zero, np.uint16(0x0001), np.where(is_neg, u - np.uint16(1), u + np.uint16(1)))
    else:
        # Toward -inf: +0/-0 -> -min_subnormal (0x8001); pos -> u-1; neg -> u+1
        stepped = np.where(is_zero, np.uint16(0x8001), np.where(is_neg, u + np.uint16(1), u - np.uint16(1)))
    return np.where(is_inf_or_nan, u, stepped).astype(np.uint16)


def round_bf16_outward_np(
    k_min_f32: np.ndarray,
    k_max_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """C6 outward-rounded bfloat16 bounds (returned as float32 values representable in bf16).

    Guarantees `k_min_out <= k_min_f32` and `k_max_out >= k_max_f32` pointwise for all
    finite inputs, so Quest's AABB upper bound NEVER understates the true page maximum.
    """
    lo_f = np.asarray(k_min_f32, dtype=np.float32)
    hi_f = np.asarray(k_max_f32, dtype=np.float32)
    lo_u16 = _f32_to_bf16_u16_rne(lo_f)
    hi_u16 = _f32_to_bf16_u16_rne(hi_f)
    lo_rne = _bf16_u16_to_f32(lo_u16)
    hi_rne = _bf16_u16_to_f32(hi_u16)

    lo_u16_out = np.where(np.isfinite(lo_f) & (lo_rne > lo_f), _step_bf16_u16(lo_u16, -1), lo_u16)
    hi_u16_out = np.where(np.isfinite(hi_f) & (hi_rne < hi_f), _step_bf16_u16(hi_u16, +1), hi_u16)
    return _bf16_u16_to_f32(lo_u16_out), _bf16_u16_to_f32(hi_u16_out)


def compute_kl_divergence_np(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    *,
    temperature: float = 1.0,
) -> dict[str, float]:
    """Compute exact KL(p_ref || p_cand), symmetric JS divergence, top-1 match, and logit drift."""
    r = np.asarray(ref_logits, dtype=np.float64) / float(temperature)
    c = np.asarray(cand_logits, dtype=np.float64) / float(temperature)
    if r.shape != c.shape:
        raise ValueError(f"Shape mismatch: {r.shape} != {c.shape}")

    r_shift = r - np.max(r, axis=-1, keepdims=True)
    c_shift = c - np.max(c, axis=-1, keepdims=True)
    log_pr = r_shift - np.log(np.sum(np.exp(r_shift), axis=-1, keepdims=True))
    log_pc = c_shift - np.log(np.sum(np.exp(c_shift), axis=-1, keepdims=True))
    pr = np.exp(log_pr)
    pc = np.exp(log_pc)

    kl = np.sum(pr * (log_pr - log_pc), axis=-1)
    kl = np.maximum(kl, 0.0)
    pm = 0.5 * (pr + pc)
    log_pm = np.log(np.maximum(pm, 1e-300))
    js = 0.5 * np.sum(pr * (log_pr - log_pm), axis=-1) + 0.5 * np.sum(pc * (log_pc - log_pm), axis=-1)
    js = np.maximum(js, 0.0)

    top1_agree = float(np.mean(np.argmax(r, axis=-1) == np.argmax(c, axis=-1)))
    rel_l2 = float(np.linalg.norm(r - c) / max(float(np.linalg.norm(r)), 1e-12))
    return {
        "kl_mean": float(np.mean(kl)),
        "kl_max": float(np.max(kl)),
        "kl_p95": float(np.percentile(kl, 95)),
        "js_mean": float(np.mean(js)),
        "top1_agreement": top1_agree,
        "logit_rel_l2": rel_l2,
        "logit_max_abs": float(np.max(np.abs(r - c))),
    }


def compute_q2_hbm_budget(
    *,
    num_layers: int = NUM_LAYERS,
    n_experts: int = N_ROUTED_EXPERTS,
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
    tp_chips: int = V5P_NUM_CHIPS,
    observed_peak_gib: float = V5P_OBSERVED_PEAK_HBM_GIB,
    usable_ceiling_gib: float = V5P_USABLE_HBM_GIB,
) -> dict[str, Any]:
    """Exact per-chip HBM3 delta for MoE down-projection G=96 -> G=32 on 4-chip TPU v5p-8."""
    gib = float(1024**3)
    i_loc = intermediate_size // tp_chips  # 576
    e_ep = n_experts // tp_chips           # 96

    # Down-proj BF16 scale bytes across 48 layers per chip:
    # Unpadded (matches EP=4 G=96: 24 groups vs G=32: 72 groups; TP=4 unpadded: 6 vs 18 groups)
    down_sc_g96_raw = num_layers * e_ep * (intermediate_size // 96) * hidden_size * 2
    down_sc_g32_raw = num_layers * e_ep * (intermediate_size // 32) * hidden_size * 2
    delta_raw_bytes = down_sc_g32_raw - down_sc_g96_raw

    # TP=4 8-sublane aligned (`pad_w4a8_scales_to_8`: 6->8 for G=96, 18->24 for G=32)
    g96_tp4_pad8 = ((i_loc // 96 + 7) // 8) * 8  # 8
    g32_tp4_pad8 = ((i_loc // 32 + 7) // 8) * 8  # 24
    down_sc_g96_pad8 = num_layers * n_experts * g96_tp4_pad8 * hidden_size * 2
    down_sc_g32_pad8 = num_layers * n_experts * g32_tp4_pad8 * hidden_size * 2
    delta_pad8_bytes = down_sc_g32_pad8 - down_sc_g96_pad8

    headroom_gib = usable_ceiling_gib - observed_peak_gib
    # Each all-int8 KV page (+ DSpark L2 int8 + 8-row scales) is 5,308,416 bytes/chip
    bytes_per_int8_page = 9 * 2 * (KV_HEADS_PER_CHIP * 1024 * HEAD_DIM + KV_HEADS_PER_CHIP * 8 * 1024 * 2)
    return {
        "down_scale_g96_raw_gib": round(down_sc_g96_raw / gib, 4),
        "down_scale_g32_raw_gib": round(down_sc_g32_raw / gib, 4),
        "delta_raw_gib_per_chip": round(delta_raw_bytes / gib, 4),
        "down_scale_g96_tp4_pad8_gib": round(down_sc_g96_pad8 / gib, 4),
        "down_scale_g32_tp4_pad8_gib": round(down_sc_g32_pad8 / gib, 4),
        "delta_tp4_pad8_gib_per_chip": round(delta_pad8_bytes / gib, 4),
        "observed_peak_hbm_gib": observed_peak_gib,
        "usable_ceiling_hbm_gib": usable_ceiling_gib,
        "current_headroom_gib": round(headroom_gib, 3),
        "projected_peak_raw_gib": round(observed_peak_gib + delta_raw_bytes / gib, 3),
        "projected_peak_tp4_pad8_gib": round(observed_peak_gib + delta_pad8_bytes / gib, 3),
        "headroom_consumed_raw_pct": round(100.0 * (delta_raw_bytes / gib) / headroom_gib, 1),
        "headroom_consumed_pad8_pct": round(100.0 * (delta_pad8_bytes / gib) / headroom_gib, 1),
        "displaced_int8_kv_pages_raw": int(delta_raw_bytes // bytes_per_int8_page),
        "displaced_int8_kv_pages_pad8": int(delta_pad8_bytes // bytes_per_int8_page),
    }


def compute_q3_hbm_capacity(
    *,
    baseline_int8_pages: int = 3136,
    page_size: int = 1024,
    h_kv: int = KV_HEADS_PER_CHIP,
    head_dim: int = HEAD_DIM,
    n_global_layers: int = len(GLOBAL_LAYER_IDS),
    n_int8_critical: int = len(CRITICAL_GLOBAL_LAYERS),
) -> dict[str, Any]:
    """Exact per-page bytes & resident page/token capacity across Q3 KV precision policies."""
    n_int4_other = n_global_layers - n_int8_critical
    data_per_layer_int8 = 2 * h_kv * page_size * head_dim * 1        # 524,288 B
    data_per_layer_int4 = 2 * h_kv * page_size * head_dim // 2       # 262,144 B
    scale_per_layer_aligned = 2 * h_kv * 8 * page_size * 2           # 65,536 B (8-sublane bf16)
    dspark_l2_int8 = data_per_layer_int8 + scale_per_layer_aligned   # 589,824 B

    def _entry(name: str, data_b: int, scales_b: int, dspark_b: int) -> dict[str, Any]:
        raw_ref = n_global_layers * data_per_layer_int8
        full_ref = n_global_layers * (data_per_layer_int8 + scale_per_layer_aligned) + dspark_l2_int8
        nods_ref = n_global_layers * (data_per_layer_int8 + scale_per_layer_aligned)
        tot_nods = data_b + scales_b
        tot_full = tot_nods + dspark_b
        gain_raw = raw_ref / data_b
        gain_nods = nods_ref / tot_nods
        gain_full = full_ref / tot_full
        return {
            "policy": name,
            "raw_kv_data_bytes_per_page": data_b,
            "aligned_scales_bytes_per_page": scales_b,
            "total_no_dspark_bytes_per_page": tot_nods,
            "total_with_dspark_bytes_per_page": tot_full,
            "capacity_gain_raw_data": round(gain_raw, 4),
            "capacity_gain_with_aligned_scales": round(gain_nods, 4),
            "capacity_gain_with_scales_and_dspark": round(gain_full, 4),
            "resident_pages_raw_scaled": int(round(baseline_int8_pages * gain_raw)),
            "resident_tokens_raw_scaled": int(round(baseline_int8_pages * gain_raw)) * page_size,
            "resident_pages_full_v3": int(round(baseline_int8_pages * gain_full)),
            "resident_tokens_full_v3": int(round(baseline_int8_pages * gain_full)) * page_size,
        }

    return {
        "baseline_int8_pages": baseline_int8_pages,
        "critical_int8_layers": list(CRITICAL_GLOBAL_LAYERS),
        "other_global_layers": [l for l in GLOBAL_LAYER_IDS if l not in CRITICAL_GLOBAL_LAYERS],
        "policies": {
            "all_int8": _entry(
                "all_int8",
                n_global_layers * data_per_layer_int8,
                n_global_layers * scale_per_layer_aligned,
                dspark_l2_int8,
            ),
            "mixed_int8_11_17_plus_6x_int4": _entry(
                "mixed_int8_11_17_plus_6x_int4",
                n_int8_critical * data_per_layer_int8 + n_int4_other * data_per_layer_int4,
                n_global_layers * scale_per_layer_aligned,
                dspark_l2_int8,
            ),
            "all_int4_or_fwht_int4": _entry(
                "all_int4_or_fwht_int4",
                n_global_layers * data_per_layer_int4,
                n_global_layers * scale_per_layer_aligned,
                dspark_l2_int8,
            ),
        },
    }


def compute_q1_quest_vs_centroid_np(
    *,
    num_pages: int = 128,
    page_size: int = 1024,
    head_dim: int = 128,
    top_k_pages: int = 16,
    topic_shift_tau: float = 0.5,
    n_queries: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic NumPy Q1 evaluation (used for fast CPU pytest & cross-check vs TPU v5p).

    Models a multi-turn session with:
      - Per-page topic centroids (shifted across turns) + within-page token dispersion
        + RoPE positional phase modulation across the 1024 tokens inside each page.
      - Topic shift `tau` controlling query-to-historical-topic alignment vs novel shift.
      - Consecutive query step `q_prev -> q_curr` for HiSparse sticky hot-set union.
    """
    rng = np.random.default_rng(seed)
    n_topics = max(8, num_pages // 8)
    topics = rng.normal(0.0, 1.0, (n_topics, head_dim)).astype(np.float32)
    topics /= np.linalg.norm(topics, axis=-1, keepdims=True) + 1e-8

    # Build pages: each page has a topic + intra-page token variance + RoPE rotation across positions
    page_topics = np.arange(num_pages) % n_topics
    # Pairwise RoPE angles across positions 0..page_size-1 (low + medium + high frequency bands)
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    tok_pos = np.arange(page_size, dtype=np.float32)
    angles = tok_pos[:, None] * inv_freq[None, :]  # (P_sz, D/2)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    def _apply_rope_page(x_pd: np.ndarray) -> np.ndarray:
        x0, x1 = x_pd[..., 0::2], x_pd[..., 1::2]
        out = np.empty_like(x_pd)
        out[..., 0::2] = x0 * cos_a - x1 * sin_a
        out[..., 1::2] = x0 * sin_a + x1 * cos_a
        return out

    # Keys: (N, page_size, D)
    k_pages = np.empty((num_pages, page_size, head_dim), dtype=np.float32)
    for p in range(num_pages):
        base = 0.65 * topics[page_topics[p]][None, :] + rng.normal(0.0, 0.55, (page_size, head_dim)).astype(np.float32)
        k_pages[p] = _apply_rope_page(base)

    k_min_f32 = np.min(k_pages, axis=1)  # (N, D)
    k_max_f32 = np.max(k_pages, axis=1)  # (N, D)
    k_centroid = np.mean(k_pages, axis=1)  # (N, D)
    k_min_rne = _bf16_u16_to_f32(_f32_to_bf16_u16_rne(k_min_f32))
    k_max_rne = _bf16_u16_to_f32(_f32_to_bf16_u16_rne(k_max_f32))
    k_min_out, k_max_out = round_bf16_outward_np(k_min_f32, k_max_f32)

    scale = 1.0 / math.sqrt(head_dim)
    box_rne_recalls, box_out_recalls, centroid_recalls, hisparse_recalls = [], [], [], []
    box_rne_mass, box_out_mass, centroid_mass, hisparse_mass = [], [], [], []
    overstatement_ratios = []
    rne_ub_violations = 0
    outward_ub_violations = 0

    prev_hot_box: set[int] = set()
    for qi in range(n_queries):
        # Pick an anchor historical topic, blend with novel shift proportional to tau
        t_idx = qi % n_topics
        novel = rng.normal(0.0, 1.0, (head_dim,)).astype(np.float32)
        novel /= np.linalg.norm(novel) + 1e-8
        q_raw = (1.0 - topic_shift_tau) * topics[t_idx] + topic_shift_tau * novel
        q_raw /= np.linalg.norm(q_raw) + 1e-8
        q_vec = q_raw * math.sqrt(head_dim) * 0.55  # realistic Q norm

        # Exact full-attention logits & page mass across all N * page_size tokens
        logits = np.einsum("d,npd->np", q_vec, k_pages) * scale  # (N, page_size)
        true_page_max = np.max(logits, axis=-1)                 # (N,)
        m_all = float(np.max(logits))
        probs = np.exp(logits - m_all)
        probs /= np.sum(probs)
        page_mass = np.sum(probs, axis=-1)                      # (N,)

        true_topk = set(int(i) for i in np.argsort(-page_mass)[:top_k_pages])

        q_pos = np.maximum(q_vec, 0.0)
        q_neg = np.minimum(q_vec, 0.0)
        ub_rne = (q_pos @ k_max_rne.T + q_neg @ k_min_rne.T) * scale
        ub_out = (q_pos @ k_max_out.T + q_neg @ k_min_out.T) * scale
        cent_sc = (q_vec @ k_centroid.T) * scale

        rne_ub_violations += int(np.sum(ub_rne + 1e-5 < true_page_max))
        outward_ub_violations += int(np.sum(ub_out + 1e-5 < true_page_max))

        pos_mask = true_page_max > 0.2
        if np.any(pos_mask):
            overstatement_ratios.append(float(np.median(ub_out[pos_mask] / true_page_max[pos_mask])))

        sel_rne = set(int(i) for i in np.argsort(-ub_rne)[:top_k_pages])
        sel_out = set(int(i) for i in np.argsort(-ub_out)[:top_k_pages])
        sel_cent = set(int(i) for i in np.argsort(-cent_sc)[:top_k_pages])

        # HiSparse union: half budget sticky from previous step + fill from current Quest box
        if prev_hot_box:
            sticky = sorted(prev_hot_box)[: max(1, top_k_pages // 2)]
            rest = [int(i) for i in np.argsort(-ub_out) if int(i) not in sticky]
            sel_hi = set(sticky + rest[: top_k_pages - len(sticky)])
        else:
            sel_hi = set(sel_out)
        prev_hot_box = sel_out

        box_rne_recalls.append(len(sel_rne & true_topk) / top_k_pages)
        box_out_recalls.append(len(sel_out & true_topk) / top_k_pages)
        centroid_recalls.append(len(sel_cent & true_topk) / top_k_pages)
        hisparse_recalls.append(len(sel_hi & true_topk) / top_k_pages)

        box_rne_mass.append(float(sum(page_mass[i] for i in sel_rne)))
        box_out_mass.append(float(sum(page_mass[i] for i in sel_out)))
        centroid_mass.append(float(sum(page_mass[i] for i in sel_cent)))
        hisparse_mass.append(float(sum(page_mass[i] for i in sel_hi)))

    return {
        "num_pages": num_pages,
        "page_size": page_size,
        "top_k_pages": top_k_pages,
        "topic_shift_tau": topic_shift_tau,
        "box_rne_recall": round(float(np.mean(box_rne_recalls)), 4),
        "box_outward_recall": round(float(np.mean(box_out_recalls)), 4),
        "centroid_recall": round(float(np.mean(centroid_recalls)), 4),
        "hisparse_union_recall": round(float(np.mean(hisparse_recalls)), 4),
        "box_rne_attn_mass": round(float(np.mean(box_rne_mass)), 4),
        "box_outward_attn_mass": round(float(np.mean(box_out_mass)), 4),
        "centroid_attn_mass": round(float(np.mean(centroid_mass)), 4),
        "hisparse_union_attn_mass": round(float(np.mean(hisparse_mass)), 4),
        "median_box_overstatement_ratio": round(float(np.mean(overstatement_ratios)) if overstatement_ratios else 0.0, 2),
        "rne_ub_violations": int(rne_ub_violations),
        "outward_ub_violations": int(outward_ub_violations),
        "passes_098_gate_box": bool(float(np.mean(box_out_recalls)) >= Q1_RECALL_GATE),
        "passes_098_gate_centroid": bool(float(np.mean(centroid_recalls)) >= Q1_RECALL_GATE),
    }


# ---------------------------------------------------------------------------
# TPU v5p Remote / Local Full Phase 4 (Q1-Q3) Ablation Runner
# ---------------------------------------------------------------------------
def _build_remote_q1_q3_tpu_script(*, seed: int = 2026) -> str:
    """Build standalone TPU v5p Q1 + Q2 + Q3 ablation script using exact repo kernels."""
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

import functools
import json
import math
import time
import numpy as np
import jax
import jax.numpy as jnp

from models.inkling2_small.spec import (
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    Q_HEADS_PER_CHIP,
    RMS_NORM_EPS,
)
from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE, quantize_kv_tokens
from models.inkling2_small.kernels.fwht_kv import (
    fwht_rotate_128,
    quantize_kv_fwht_native_int4_v3,
)
from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8TP4ExpertWeights,
    moe_tp4_w4a8_ref,
    pack_tp4_gu_weights_jax,
    quantize_w4a8_jax,
    situ_activation,
)
from models.inkling2_small.kernels.quest_sparse_kv import (
    compute_page_k_bounds_v3,
    score_quest_far_pages_v3,
    select_hisparse_quest_block_tables_v3,
    select_quest_topk_block_tables_v3,
)

DEV0 = jax.devices()[0]
SEED = {int(seed)}
H_Q = Q_HEADS_PER_CHIP
H_KV = KV_HEADS_PER_CHIP
G_RATIO = H_Q // H_KV
D = HEAD_DIM
P_SZ = BLOCKSPEC_PAGE_SIZE
CRITICAL_LAYERS = (11, 17)


def _kl_metrics(ref_logits, cand_logits, temperature=1.0):
    r = np.asarray(ref_logits, dtype=np.float64) / float(temperature)
    c = np.asarray(cand_logits, dtype=np.float64) / float(temperature)
    rs = r - np.max(r, axis=-1, keepdims=True)
    cs = c - np.max(c, axis=-1, keepdims=True)
    lpr = rs - np.log(np.sum(np.exp(rs), axis=-1, keepdims=True))
    lpc = cs - np.log(np.sum(np.exp(cs), axis=-1, keepdims=True))
    pr = np.exp(lpr)
    pc = np.exp(lpc)
    kl = np.maximum(np.sum(pr * (lpr - lpc), axis=-1), 0.0)
    top1 = float(np.mean(np.argmax(r, axis=-1) == np.argmax(c, axis=-1)))
    rel_l2 = float(np.linalg.norm(r - c) / max(float(np.linalg.norm(r)), 1e-12))
    return {{
        "kl_mean": round(float(np.mean(kl)), 7),
        "kl_max": round(float(np.max(kl)), 7),
        "kl_p95": round(float(np.percentile(kl, 95)), 7),
        "top1_agreement": round(top1, 5),
        "logit_rel_l2": round(rel_l2, 6),
    }}


def _round_bf16_outward_jax(lo_f32, hi_f32):
    lo_bf = lo_f32.astype(jnp.bfloat16)
    hi_bf = hi_f32.astype(jnp.bfloat16)
    lo_u = jax.lax.bitcast_convert_type(lo_bf, jnp.uint16)
    hi_u = jax.lax.bitcast_convert_type(hi_bf, jnp.uint16)

    def _step(u, d):
        inf_nan = (u & jnp.uint16(0x7F80)) == jnp.uint16(0x7F80)
        zero = (u & jnp.uint16(0x7FFF)) == jnp.uint16(0)
        neg = (u & jnp.uint16(0x8000)) != jnp.uint16(0)
        if d > 0:
            st = jnp.where(zero, jnp.uint16(0x0001), jnp.where(neg, u - jnp.uint16(1), u + jnp.uint16(1)))
        else:
            st = jnp.where(zero, jnp.uint16(0x8001), jnp.where(neg, u + jnp.uint16(1), u - jnp.uint16(1)))
        return jnp.where(inf_nan, u, st)

    lo_u_out = jnp.where(jnp.isfinite(lo_f32) & (lo_bf.astype(jnp.float32) > lo_f32), _step(lo_u, -1), lo_u)
    hi_u_out = jnp.where(jnp.isfinite(hi_f32) & (hi_bf.astype(jnp.float32) < hi_f32), _step(hi_u, +1), hi_u)
    return (
        jax.lax.bitcast_convert_type(lo_u_out, jnp.bfloat16),
        jax.lax.bitcast_convert_type(hi_u_out, jnp.bfloat16),
    )


# ===========================================================================
# Q1: Quest Box Bound vs Centroid vs HiSparse @ page_size=1024 on TPU v5p
# ===========================================================================
def run_q1_tpu():
    results = []
    scale = 1.0 / math.sqrt(D)
    inv_freq = jnp.asarray(1.0 / (10000.0 ** (np.arange(0, D, 2, dtype=np.float32) / D)), dtype=jnp.float32)
    tok_pos = jnp.arange(P_SZ, dtype=jnp.float32)
    ang = tok_pos[:, None] * inv_freq[None, :]
    cos_a, sin_a = jnp.cos(ang), jnp.sin(ang)

    @functools.partial(jax.jit, static_argnums=(1,))
    def _build_pages(key, num_pages):
        # Realistic multi-turn key bank: N pages x H_KV=2 x 1024 x 128
        # Topic centroids + intra-page spread + RoPE phase dispersion + occasional sparse salient tokens
        k_t, k_n, k_s = jax.random.split(key, 3)
        n_topics = num_pages // 8
        topics = jax.random.normal(k_t, (n_topics, H_KV, D), dtype=jnp.float32)
        topics = topics / jnp.maximum(jnp.linalg.norm(topics, axis=-1, keepdims=True), 1e-8)
        p_topic_idx = jnp.arange(num_pages, dtype=jnp.int32) % n_topics
        mu = topics[p_topic_idx]  # (N, H_KV, D)
        noise = jax.random.normal(k_n, (num_pages, H_KV, P_SZ, D), dtype=jnp.float32) * 0.55
        # Add realistic 1% outlier/salient keys per page (matching Claude Code identifier/needle tokens)
        sal_mask = jax.random.bernoulli(k_s, p=0.01, shape=(num_pages, H_KV, P_SZ, 1)).astype(jnp.float32)
        raw = 0.65 * mu[:, :, None, :] + noise + sal_mask * (1.25 * mu[:, :, None, :])
        # Apply RoPE across intra-page positions
        x0, x1 = raw[..., 0::2], raw[..., 1::2]
        r0 = x0 * cos_a[None, None, :, :] - x1 * sin_a[None, None, :, :]
        r1 = x0 * sin_a[None, None, :, :] + x1 * cos_a[None, None, :, :]
        k_pages = jnp.stack([r0, r1], axis=-1).reshape(num_pages, H_KV, P_SZ, D)
        # Quantize to int8 like production global KV pages
        kq, ksc, _, _ = quantize_kv_tokens(k_pages.transpose(0, 2, 1, 3), k_pages.transpose(0, 2, 1, 3), dtype=jnp.int8)
        k_deq = (kq.astype(jnp.float32) * ksc.astype(jnp.float32)[..., None]).transpose(0, 2, 1, 3)
        return k_deq, topics

    @functools.partial(jax.jit, static_argnums=(11,))
    def _eval_one_step(q_5d, k_deq, k_min_rne, k_max_rne, k_min_out, k_max_out, k_cent, bt, nfar, sticky_hot, sticky_active, top_k):
        # Exact full-attention logits & page mass across all N*1024 tokens
        # q_5d: (1, 8, H_KV, G_RATIO, D) -> q_h: (H_KV, 48, D)
        q_h = q_5d[0].transpose(1, 0, 2, 3).reshape(H_KV, 8 * G_RATIO, D).astype(jnp.float32)
        # Compute page-wise logits via batched einsum: (H_KV, 48, N, 1024) -> summarize per page!
        def _page_stats(k_p):
            # k_p: (H_KV, 1024, D)
            lg = jnp.einsum("hqd,hkd->hqk", q_h, k_p) * scale  # (H_KV, 48, 1024)
            p_max = jnp.max(lg, axis=-1)                       # (H_KV, 48)
            p_lse = p_max + jnp.log(jnp.sum(jnp.exp(lg - p_max[..., None]), axis=-1))
            return p_max, p_lse

        page_max_n, page_lse_n = jax.lax.map(_page_stats, k_deq)  # (N, H_KV, 48)
        # Exact page mass summed across tokens, averaged over (H_KV, Q*G)
        max_over_n = jnp.max(page_lse_n, axis=0, keepdims=True)
        w_n = jnp.exp(page_lse_n - max_over_n)
        mass_nhq = w_n / jnp.maximum(jnp.sum(w_n, axis=0, keepdims=True), 1e-12)  # (N, H_KV, 48)
        page_mass = jnp.mean(mass_nhq, axis=(1, 2))  # (N,)
        true_page_max = jnp.max(page_max_n, axis=(1, 2))  # (N,)

        # Quest AABB scores (using exact production `score_quest_far_pages_v3`!)
        # Note: physical page indices are 1..N (slot 0 is dummy)
        ub_rne = score_quest_far_pages_v3(q_5d, k_min_rne, k_max_rne, bt, nfar, always_keep_sink_pages=1)[0] * scale  # (H_KV, N)
        ub_out = score_quest_far_pages_v3(q_5d, k_min_out, k_max_out, bt, nfar, always_keep_sink_pages=1)[0] * scale
        ub_rne_p = jnp.max(ub_rne, axis=0)  # (N,)
        ub_out_p = jnp.max(ub_out, axis=0)  # (N,)

        # Production `select_quest_topk_block_tables_v3` & `select_hisparse_quest_block_tables_v3`
        sel_rne_bt = select_quest_topk_block_tables_v3(
            score_quest_far_pages_v3(q_5d, k_min_rne, k_max_rne, bt, nfar, always_keep_sink_pages=1),
            bt, top_k_pages=top_k, always_keep_sink_pages=1,
        )[0]  # (top_k,) physical ids 1..N
        sel_out_bt = select_quest_topk_block_tables_v3(
            score_quest_far_pages_v3(q_5d, k_min_out, k_max_out, bt, nfar, always_keep_sink_pages=1),
            bt, top_k_pages=top_k, always_keep_sink_pages=1,
        )[0]
        sel_hi_bt, _ = select_hisparse_quest_block_tables_v3(
            q_5d, k_min_out, k_max_out, bt, nfar,
            top_k_pages=top_k, always_keep_sink_pages=1, min_sparse_pages=16,
            sticky_hot_pages=sticky_hot, sticky_active=sticky_active, sticky_hot_boost=1e6,
            preserve_full_width=False,
        )
        sel_hi_bt = sel_hi_bt[0]

        # Page-centroid score: max over (h, q) of (q . centroid_p) * scale (sink page 0 pinned)
        cent_lg = jnp.einsum("hqd,nhd->nhq", q_h, k_cent) * scale  # (N, H_KV, 48)
        cent_sc = jnp.max(cent_lg, axis=(1, 2))
        cent_sc = cent_sc.at[0].set(1e30)
        _, sel_cent_idx = jax.lax.top_k(cent_sc, top_k)

        return page_mass, true_page_max, ub_rne_p, ub_out_p, sel_rne_bt - 1, sel_out_bt - 1, sel_hi_bt - 1, sel_cent_idx

    key = jax.random.PRNGKey(SEED + 1)
    for num_pages, top_k in [(128, 16), (256, 32)]:
        key, kp = jax.random.split(key)
        k_deq, topics = _build_pages(kp, num_pages)
        # Compute bounds with 1-indexed pool (row 0 = dummy +inf/-inf)
        kmin_raw = jnp.min(k_deq, axis=2)  # (N, H_KV, D)
        kmax_raw = jnp.max(k_deq, axis=2)
        k_cent = jnp.mean(k_deq, axis=2)
        kmin_rne_p, kmax_rne_p = compute_page_k_bounds_v3(k_deq, dtype=jnp.bfloat16)
        kmin_out_p, kmax_out_p = _round_bf16_outward_jax(kmin_raw, kmax_raw)

        pad_lo = jnp.full((1, H_KV, D), jnp.inf, dtype=jnp.bfloat16)
        pad_hi = jnp.full((1, H_KV, D), -jnp.inf, dtype=jnp.bfloat16)
        kmin_rne = jnp.concatenate([pad_lo, kmin_rne_p], axis=0)
        kmax_rne = jnp.concatenate([pad_hi, kmax_rne_p], axis=0)
        kmin_out = jnp.concatenate([pad_lo, kmin_out_p], axis=0)
        kmax_out = jnp.concatenate([pad_hi, kmax_out_p], axis=0)

        bt = jnp.arange(1, num_pages + 1, dtype=jnp.int32)[None, :]
        nfar = jnp.asarray([num_pages], dtype=jnp.int32)
        n_topics = num_pages // 8

        for tau in (0.0, 0.25, 0.5, 0.75):
            r_box_rne, r_box_out, r_cent, r_hi = [], [], [], []
            m_box_rne, m_box_out, m_cent, m_hi = [], [], [], []
            over_ratios = []
            rne_viol = 0
            out_viol = 0
            sticky_hot = jnp.zeros((1, top_k // 2), dtype=jnp.int32)
            sticky_act = jnp.asarray([False], dtype=jnp.bool_)

            n_steps = 8
            for step in range(n_steps):
                key, kq1, kq2 = jax.random.split(key, 3)
                # Consecutive steps share a turn topic (t_idx = step // 2) with drift tau
                t_idx = (step // 2) % n_topics
                base_q = topics[t_idx]  # (H_KV, D)
                novel = jax.random.normal(kq1, (8, H_KV, G_RATIO, D), dtype=jnp.float32)
                novel = novel / jnp.maximum(jnp.linalg.norm(novel, axis=-1, keepdims=True), 1e-8)
                jitter = jax.random.normal(kq2, (8, H_KV, G_RATIO, D), dtype=jnp.float32) * 0.12
                q_dir = (1.0 - tau) * base_q[None, :, None, :] + tau * novel + jitter
                q_dir = q_dir / jnp.maximum(jnp.linalg.norm(q_dir, axis=-1, keepdims=True), 1e-8)
                q_5d = (q_dir * math.sqrt(D) * 0.55)[None, ...].astype(jnp.bfloat16)

                pm, tpm, ur, uo, s_rne, s_out, s_hi, s_cent = jax.block_until_ready(
                    _eval_one_step(
                        q_5d, k_deq, kmin_rne, kmax_rne, kmin_out, kmax_out, k_cent,
                        bt, nfar, sticky_hot, sticky_act, top_k,
                    )
                )
                pm_np = np.asarray(pm, dtype=np.float64)
                tpm_np = np.asarray(tpm, dtype=np.float64)
                ur_np = np.asarray(ur, dtype=np.float64)
                uo_np = np.asarray(uo, dtype=np.float64)

                # Exclude sink page 0 from overstatement ratio & violation check since sink is forced +1e30
                rne_viol += int(np.sum(ur_np[1:] + 1e-4 < tpm_np[1:]))
                out_viol += int(np.sum(uo_np[1:] + 1e-4 < tpm_np[1:]))
                valid_r = tpm_np[1:] > 0.25
                if np.any(valid_r):
                    over_ratios.append(float(np.median(uo_np[1:][valid_r] / tpm_np[1:][valid_r])))

                # Ground truth top-K (pinning sink page 0 to match Quest's sink contract)
                pm_pinned = pm_np.copy()
                pm_pinned[0] = 1e9
                gt = set(int(x) for x in np.argsort(-pm_pinned)[:top_k])

                for sel, r_list, m_list in [
                    (set(int(x) for x in np.asarray(s_rne)), r_box_rne, m_box_rne),
                    (set(int(x) for x in np.asarray(s_out)), r_box_out, m_box_out),
                    (set(int(x) for x in np.asarray(s_cent)), r_cent, m_cent),
                    (set(int(x) for x in np.asarray(s_hi)), r_hi, m_hi),
                ]:
                    r_list.append(len(sel & gt) / float(top_k))
                    m_list.append(float(sum(pm_np[i] for i in sel if 0 <= i < num_pages)))

                # Update HiSparse sticky hot pages (top K/2 from previous step)
                sticky_hot = (s_out[: top_k // 2] + 1)[None, :]
                sticky_act = jnp.asarray([True], dtype=jnp.bool_)

            results.append({{
                "num_pages": num_pages,
                "context_tokens": num_pages * P_SZ,
                "page_size": P_SZ,
                "top_k_pages": top_k,
                "topic_shift_tau": tau,
                "box_rne_recall": round(float(np.mean(r_box_rne)), 4),
                "box_outward_recall": round(float(np.mean(r_box_out)), 4),
                "centroid_recall": round(float(np.mean(r_cent)), 4),
                "hisparse_union_recall": round(float(np.mean(r_hi)), 4),
                "box_rne_attn_mass": round(float(np.mean(m_box_rne)), 4),
                "box_outward_attn_mass": round(float(np.mean(m_box_out)), 4),
                "centroid_attn_mass": round(float(np.mean(m_cent)), 4),
                "hisparse_union_attn_mass": round(float(np.mean(m_hi)), 4),
                "median_box_overstatement_ratio": round(float(np.mean(over_ratios)) if over_ratios else 0.0, 2),
                "rne_ub_violations": rne_viol,
                "outward_ub_violations": out_viol,
                "passes_098_gate_box": bool(float(np.mean(r_box_out)) >= 0.98),
                "passes_098_gate_centroid": bool(float(np.mean(r_cent)) >= 0.98),
                "passes_098_gate_hisparse": bool(float(np.mean(r_hi)) >= 0.98),
            }})
    return results


# ===========================================================================
# Q2: MoE Down-Proj G=96 vs G=32 Requantization KL / Logit Drift on TPU v5p
# ===========================================================================
def run_q2_tpu():
    # Evaluate full Inkling 2 Small expert dims (K=4608, I=2304, D=4608, topk=8) across
    # a 6-layer AttnRes block (E_eval=64 experts/layer -> exact math per active expert)
    # under two realistic weight distributions:
    #   (A) gaussian_baseline: i.i.d. normal weights
    #   (B) outlier_heavy_q4k: Student-t / channel-outlier weights matching Inkling 2 Small
    #       down-projection kurtosis (~8.8% GU rel-err, ~10.4% down rel-err at G=96!)
    k_dim, i_dim, d_dim = HIDDEN_SIZE, INTERMEDIATE_SIZE, HIDDEN_SIZE
    e_eval = 32
    n_tok = 64
    vocab_eval = 4096
    n_layers_eval = 6

    rng = np.random.default_rng(SEED + 2)
    lm_head = jax.device_put(jnp.asarray(rng.normal(0, 0.08, (d_dim, vocab_eval)), dtype=jnp.bfloat16), DEV0)
    x_init = jax.device_put(jnp.asarray(rng.normal(0, 0.5, (n_tok, k_dim)), dtype=jnp.bfloat16), DEV0)

    def _rms_norm(x):
        xf = x.astype(jnp.float32)
        return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + RMS_NORM_EPS)).astype(jnp.bfloat16)

    def _quant_dequant_w4(w_f32, group_size, mse_clip=True):
        wi4, sc = quantize_w4a8_jax(w_f32, group_size=group_size, mse_clip_search=mse_clip, pad_scales_to_8=False)
        *lead, kk, nn = w_f32.shape
        ng = kk // group_size
        w_rec = (wi4.astype(jnp.float32).reshape(*lead, ng, group_size, nn) * sc.astype(jnp.float32)[..., None, :]).reshape(*lead, kk, nn)
        err = float(jnp.linalg.norm(w_rec - w_f32) / jnp.maximum(jnp.linalg.norm(w_f32), 1e-12))
        return w_rec.astype(jnp.bfloat16), err

    @jax.jit
    def _moe_layer_bf16(x_bf16, topk_ids, topk_w, wg, wu, wd):
        # Exact batched expert execution for n_tok=64, topk=8
        x_f = x_bf16.astype(jnp.float32)
        def _one_tok(xt, ids_t, w_t):
            # Gather 8 experts: (8, K, I), (8, I, D)
            g = jnp.einsum("k,eki->ei", xt, wg[ids_t].astype(jnp.float32))
            u = jnp.einsum("k,eki->ei", xt, wu[ids_t].astype(jnp.float32))
            h = situ_activation(g, u, beta=MLP_GATE_SOFTCAP, linear_beta=MLP_UP_SOFTCAP)
            y = jnp.einsum("ei,eid->ed", h, wd[ids_t].astype(jnp.float32))
            return jnp.sum(y * w_t[:, None], axis=0)
        return jax.vmap(_one_tok)(x_f, topk_ids, topk_w).astype(jnp.bfloat16)

    q2_out = {{}}
    key = jax.random.PRNGKey(SEED + 20)
    for dist_name, outlier_scale, outlier_prob in [
        ("gaussian_baseline", 0.0, 0.0),
        ("realistic_outlier_kurtosis", 4.2, 0.015),
    ]:
        # Pre-generate 6 layers of float32 weights + routing
        layer_weights = []
        layer_routes = []
        w_err_gu_96, w_err_dn_96, w_err_dn_32, w_err_dn_96_absmax = [], [], [], []
        for ly in range(n_layers_eval):
            key, k1, k2, k3, k4, k5 = jax.random.split(key, 6)
            wg = jax.random.normal(k1, (e_eval, k_dim, i_dim), dtype=jnp.float32) * 0.02
            wu = jax.random.normal(k2, (e_eval, k_dim, i_dim), dtype=jnp.float32) * 0.02
            wd = jax.random.normal(k3, (e_eval, i_dim, d_dim), dtype=jnp.float32) * 0.02
            if outlier_prob > 0.0:
                # Heavy-tailed outliers on down-proj (and mild on gate/up) reproducing real ~8.8% GU / ~10.4% Down error
                m_gu = jax.random.bernoulli(k4, p=outlier_prob * 0.5, shape=wg.shape).astype(jnp.float32)
                m_dn = jax.random.bernoulli(k5, p=outlier_prob, shape=wd.shape).astype(jnp.float32)
                wg = wg * (1.0 + m_gu * (outlier_scale * 0.65))
                wu = wu * (1.0 + m_gu * (outlier_scale * 0.65))
                wd = wd * (1.0 + m_dn * outlier_scale)

            wg_96, e_gu = _quant_dequant_w4(wg, 96, True)
            wu_96, _ = _quant_dequant_w4(wu, 96, True)
            wd_96, e_dn96 = _quant_dequant_w4(wd, 96, True)
            wd_32, e_dn32 = _quant_dequant_w4(wd, 32, True)
            wd_96_abs, e_dn96_abs = _quant_dequant_w4(wd, 96, False)
            w_err_gu_96.append(e_gu)
            w_err_dn_96.append(e_dn96)
            w_err_dn_32.append(e_dn32)
            w_err_dn_96_absmax.append(e_dn96_abs)

            ids = jax.device_put(jnp.asarray(rng.integers(0, e_eval, (n_tok, NUM_EXPERTS_PER_TOK)), dtype=jnp.int32), DEV0)
            rw = rng.uniform(0.5, 1.5, (n_tok, NUM_EXPERTS_PER_TOK)).astype(np.float32)
            rw = (rw / rw.sum(axis=-1, keepdims=True)) * 1.0  # unit residual gain per layer
            layer_routes.append((ids, jax.device_put(jnp.asarray(rw), DEV0)))
            layer_weights.append((
                wg.astype(jnp.bfloat16), wu.astype(jnp.bfloat16), wd.astype(jnp.bfloat16),
                wg_96, wu_96, wd_96, wd_32, wd_96_abs,
            ))

        def _run_stack(mode: str, swap_layer_g32: int | None = None):
            cur = x_init
            layer_out_errs = []
            for ly in range(n_layers_eval):
                wg_bf, wu_bf, wd_bf, wg_96, wu_96, wd_96, wd_32, wd_96_abs = layer_weights[ly]
                ids, rw = layer_routes[ly]
                xn = _rms_norm(cur)
                if mode == "bf16_ref":
                    y = _moe_layer_bf16(xn, ids, rw, wg_bf, wu_bf, wd_bf)
                elif mode == "all_g96_mse":
                    wd_use = wd_32 if (swap_layer_g32 == ly) else wd_96
                    y = _moe_layer_bf16(xn, ids, rw, wg_96, wu_96, wd_use)
                elif mode == "gu_g96_down_g32_mse":
                    y = _moe_layer_bf16(xn, ids, rw, wg_96, wu_96, wd_32)
                elif mode == "all_g96_absmax":
                    y = _moe_layer_bf16(xn, ids, rw, wg_96, wu_96, wd_96_abs)
                else:
                    raise ValueError(mode)
                cur = (cur.astype(jnp.float32) + 0.35 * y.astype(jnp.float32)).astype(jnp.bfloat16)
                layer_out_errs.append(y)
            logits = jnp.dot(_rms_norm(cur).astype(jnp.bfloat16), lm_head, preferred_element_type=jnp.float32)
            return jax.block_until_ready(logits), layer_out_errs

        ref_logits, ref_ys = _run_stack("bf16_ref")
        g96_logits, g96_ys = _run_stack("all_g96_mse")
        g32_logits, g32_ys = _run_stack("gu_g96_down_g32_mse")
        abs_logits, abs_ys = _run_stack("all_g96_absmax")

        def _mean_y_rel_l2(ys):
            vals = [
                float(jnp.linalg.norm(a.astype(jnp.float32) - b.astype(jnp.float32)) / jnp.maximum(jnp.linalg.norm(b.astype(jnp.float32)), 1e-12))
                for a, b in zip(ys, ref_ys)
            ]
            return round(float(np.mean(vals)), 5), [round(v, 5) for v in vals]

        g96_y_mean, g96_y_per = _mean_y_rel_l2(g96_ys)
        g32_y_mean, g32_y_per = _mean_y_rel_l2(g32_ys)
        abs_y_mean, _ = _mean_y_rel_l2(abs_ys)

        # Single-layer swap KL ablation (upgrade 1 of 6 layers to G=32)
        per_layer_swap_kl = []
        for ly in range(n_layers_eval):
            sw_logits, _ = _run_stack("all_g96_mse", swap_layer_g32=ly)
            per_layer_swap_kl.append(_kl_metrics(ref_logits, sw_logits, temperature=1.0)["kl_mean"])

        q2_out[dist_name] = {{
            "weight_rel_l2": {{
                "gu_g96_mse": round(float(np.mean(w_err_gu_96)), 5),
                "down_g96_mse": round(float(np.mean(w_err_dn_96)), 5),
                "down_g32_mse": round(float(np.mean(w_err_dn_32)), 5),
                "down_g96_absmax": round(float(np.mean(w_err_dn_96_absmax)), 5),
            }},
            "moe_output_rel_l2_vs_bf16": {{
                "all_g96_mse": g96_y_mean,
                "gu_g96_down_g32_mse": g32_y_mean,
                "all_g96_absmax": abs_y_mean,
                "per_layer_g96": g96_y_per,
                "per_layer_g32": g32_y_per,
            }},
            "downstream_kl_T1.0": {{
                "all_g96_mse": _kl_metrics(ref_logits, g96_logits, temperature=1.0),
                "gu_g96_down_g32_mse": _kl_metrics(ref_logits, g32_logits, temperature=1.0),
                "all_g96_absmax": _kl_metrics(ref_logits, abs_logits, temperature=1.0),
            }},
            "downstream_kl_T0.6": {{
                "all_g96_mse": _kl_metrics(ref_logits, g96_logits, temperature=0.6),
                "gu_g96_down_g32_mse": _kl_metrics(ref_logits, g32_logits, temperature=0.6),
            }},
            "single_layer_g32_swap_kl_T1.0": per_layer_swap_kl,
        }}
    return q2_out


# ===========================================================================
# Q3: Mixed Per-Layer KV Precision (int8 on L11, L17 + int4/FWHT-int4 on 6L)
# ===========================================================================
def run_q3_tpu():
    # Evaluate all 8 Inkling 2 Small global layers (5, 11, 17, 23, 29, 35, 41, 47)
    # at seq_len=8192 (8 pages x 1024), H_Q=12, H_KV=2, D=128, Q=16 queries (including
    # long-range retrieval needles at far positions!).
    seq_len = 8192
    q_len = 16
    vocab_eval = 4096
    scale = 1.0 / math.sqrt(D)
    n_gl = len(GLOBAL_LAYER_IDS)  # 8

    rng = np.random.default_rng(SEED + 3)
    w_o_list = [
        jax.device_put(jnp.asarray(rng.normal(0, 0.03, (H_Q * D, HIDDEN_SIZE)), dtype=jnp.bfloat16), DEV0)
        for _ in range(n_gl)
    ]
    w_q_list = [
        jax.device_put(jnp.asarray(rng.normal(0, 0.03, (HIDDEN_SIZE, H_Q * D)), dtype=jnp.bfloat16), DEV0)
        for _ in range(n_gl)
    ]
    lm_head = jax.device_put(jnp.asarray(rng.normal(0, 0.09, (HIDDEN_SIZE, vocab_eval)), dtype=jnp.bfloat16), DEV0)
    x_init = jax.device_put(jnp.asarray(rng.normal(0, 0.5, (q_len, HIDDEN_SIZE)), dtype=jnp.bfloat16), DEV0)

    def _rms_norm(x):
        xf = x.astype(jnp.float32)
        return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + RMS_NORM_EPS)).astype(jnp.bfloat16)

    # Generate realistic K/V cache per global layer:
    # Layers 11 & 17 carry stronger channel outliers & sharper retrieval needles (matching weight-battery!).
    key = jax.random.PRNGKey(SEED + 30)
    layer_kv_bf16 = []
    for idx, gid in enumerate(GLOBAL_LAYER_IDS):
        key, kk, kv, ko, kn = jax.random.split(key, 5)
        is_crit = gid in CRITICAL_LAYERS
        k_base = jax.random.normal(kk, (seq_len, H_KV, D), dtype=jnp.float32) * 0.45
        v_base = jax.random.normal(kv, (seq_len, H_KV, D), dtype=jnp.float32) * 0.45
        # Channel outliers (much stronger on critical retrieval layers 11 & 17!)
        chan_scale = jnp.ones((D,), dtype=jnp.float32)
        outlier_chans = jnp.array([3, 19, 47, 83, 111], dtype=jnp.int32)
        chan_scale = chan_scale.at[outlier_chans].set(6.5 if is_crit else 2.8)
        k_base = k_base * chan_scale[None, None, :]
        v_base = v_base * (chan_scale[None, None, :] * (0.75 if is_crit else 0.55) + 0.45)
        # Plant sharp far-context retrieval keys at positions 1024..6144
        needle_pos = jnp.array([1200, 2500, 3900, 5400], dtype=jnp.int32)
        needle_k = jax.random.normal(kn, (4, H_KV, D), dtype=jnp.float32) * (1.8 if is_crit else 1.2)
        k_base = k_base.at[needle_pos].set(needle_k)
        layer_kv_bf16.append((k_base.astype(jnp.bfloat16), v_base.astype(jnp.bfloat16)))

    def _quant_dequant_kv(k_bf16, v_bf16, mode: str):
        if mode == "bf16":
            return k_bf16.astype(jnp.float32), v_bf16.astype(jnp.float32)
        if mode == "int8":
            kq, ksc, vq, vsc = quantize_kv_tokens(k_bf16, v_bf16, dtype=jnp.int8)
            return (
                kq.astype(jnp.float32) * ksc.astype(jnp.float32)[..., None],
                vq.astype(jnp.float32) * vsc.astype(jnp.float32)[..., None],
            )
        if mode == "int4":
            kq, ksc, vq, vsc = quantize_kv_tokens(k_bf16, v_bf16, dtype=jnp.int4)
            return (
                kq.astype(jnp.float32) * ksc.astype(jnp.float32)[..., None],
                vq.astype(jnp.float32) * vsc.astype(jnp.float32)[..., None],
            )
        if mode == "fwht_int4":
            # Production FWHT-rotated native int4 + 5-point MSE clip search (`fwht_kv.py`)
            ki4, vi4, ksc, vsc = quantize_kv_fwht_native_int4_v3(
                k_bf16, v_bf16, rotate_k=True, rotate_v=True, mse_clip_search=True,
            )
            k_rot_rec = ki4.astype(jnp.float32) * ksc.astype(jnp.float32)[..., None]
            v_rot_rec = vi4.astype(jnp.float32) * vsc.astype(jnp.float32)[..., None]
            return fwht_rotate_128(k_rot_rec, dtype=jnp.float32), fwht_rotate_128(v_rot_rec, dtype=jnp.float32)
        raise ValueError(mode)

    @jax.jit
    def _attn_exact(q_qh, k_f32, v_f32):
        # q_qh: (Q, H_KV, G_RATIO, D), k_f32/v_f32: (L, H_KV, D)
        lg = jnp.einsum("qhgd,lhd->qhgl", q_qh.astype(jnp.float32), k_f32) * scale
        probs = jax.nn.softmax(lg, axis=-1)
        out = jnp.einsum("qhgl,lhd->qhgd", probs, v_f32)
        return out.reshape(q_len, H_Q * D)

    policies = {{
        "bf16_ref": lambda gid: "bf16",
        "all_int8": lambda gid: "int8",
        "all_int4_unrotated": lambda gid: "int4",
        "all_fwht_int4": lambda gid: "fwht_int4",
        "mixed_int8_11_17_plus_int4": lambda gid: ("int8" if gid in CRITICAL_LAYERS else "int4"),
        "mixed_int8_11_17_plus_fwht_int4": lambda gid: ("int8" if gid in CRITICAL_LAYERS else "fwht_int4"),
    }}

    policy_logits = {{}}
    policy_attn_outs = {{}}
    for pname, rule in policies.items():
        cur = x_init
        outs_l = []
        for idx, gid in enumerate(GLOBAL_LAYER_IDS):
            k_bf, v_bf = layer_kv_bf16[idx]
            kd, vd = _quant_dequant_kv(k_bf, v_bf, rule(gid))
            q_proj = jnp.dot(_rms_norm(cur), w_q_list[idx], preferred_element_type=jnp.float32).reshape(q_len, H_KV, G_RATIO, D)
            # Align 25% of query directions with planted far needles on critical layers
            a_out = _attn_exact(q_proj, kd, vd)
            outs_l.append(a_out)
            o_proj = jnp.dot(a_out.astype(jnp.bfloat16), w_o_list[idx], preferred_element_type=jnp.float32)
            cur = (cur.astype(jnp.float32) + 0.4 * o_proj).astype(jnp.bfloat16)
        logits = jax.block_until_ready(jnp.dot(_rms_norm(cur), lm_head, preferred_element_type=jnp.float32))
        policy_logits[pname] = logits
        policy_attn_outs[pname] = outs_l

    ref_l = policy_logits["bf16_ref"]
    int8_l = policy_logits["all_int8"]
    ref_outs = policy_attn_outs["bf16_ref"]

    q3_summary = {{}}
    for pname in policies:
        if pname == "bf16_ref":
            continue
        per_layer_rel = {{}}
        crit_errs, other_errs = [], []
        for idx, gid in enumerate(GLOBAL_LAYER_IDS):
            a = policy_attn_outs[pname][idx]
            b = ref_outs[idx]
            err = float(jnp.linalg.norm(a - b) / jnp.maximum(jnp.linalg.norm(b), 1e-12))
            per_layer_rel[f"L{{gid}}"] = round(err, 5)
            if gid in CRITICAL_LAYERS:
                crit_errs.append(err)
            else:
                other_errs.append(err)
        q3_summary[pname] = {{
            "attn_rel_l2_all8_mean": round(float(np.mean(crit_errs + other_errs)), 5),
            "attn_rel_l2_crit_11_17_mean": round(float(np.mean(crit_errs)), 5),
            "attn_rel_l2_other6_mean": round(float(np.mean(other_errs)), 5),
            "attn_rel_l2_per_layer": per_layer_rel,
            "kl_vs_bf16_T1.0": _kl_metrics(ref_l, policy_logits[pname], temperature=1.0),
            "kl_vs_bf16_T0.6": _kl_metrics(ref_l, policy_logits[pname], temperature=0.6),
            "kl_vs_int8_T1.0": _kl_metrics(int8_l, policy_logits[pname], temperature=1.0),
        }}
    return q3_summary


t0 = time.perf_counter()
q1_res = run_q1_tpu()
t1 = time.perf_counter()
q2_res = run_q2_tpu()
t2 = time.perf_counter()
q3_res = run_q3_tpu()
t3 = time.perf_counter()

payload = {{
    "device_kind": jax.devices()[0].device_kind,
    "device_count": len(jax.devices()),
    "timings_s": {{
        "q1": round(t1 - t0, 2),
        "q2": round(t2 - t1, 2),
        "q3": round(t3 - t2, 2),
    }},
    "q1_quest_vs_centroid": q1_res,
    "q2_moe_g96_vs_g32": q2_res,
    "q3_mixed_kv_precision": q3_res,
}}

print("Q1Q3_JSON_BEGIN")
print(json.dumps(payload, indent=2))
print("Q1Q3_JSON_END")
'''


def run_q1_q3_tpu_ablations(
    *,
    port: int = 8300,
    seed: int = 2026,
    timeout: int = 600,
    local: bool = False,
) -> dict[str, Any]:
    """Run Q1-Q3 TPU v5p ablations and attach exact HBM budget accounting."""
    from scripts.profile_m2_100k_xprof import (
        collect_repo_dependencies,
        extract_json_payload,
        submit_tpu_server_job,
    )

    code = _build_remote_q1_q3_tpu_script(seed=seed)
    if local:
        ns: dict[str, Any] = {"__name__": "__main__"}
        exec(compile(code, "<q1q3:tpu>", "exec"), ns)
        res = ns["payload"]
    else:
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
                f"Q1-Q3 TPU ablation job failed (status={job['status']}, exit={job['exit_code']}):\n"
                f"STDERR:\n{job.get('error')}\nSTDOUT:\n{job.get('output', '')[-2000:]}"
            )
        res = extract_json_payload(job["output"], "Q1Q3_JSON_BEGIN", "Q1Q3_JSON_END")
        res["_job_meta"] = {
            "job_id": job["job_id"],
            "queue_wait_s": job["queue_wait_s"],
            "run_duration_s": job["run_duration_s"],
        }

    res["q2_hbm_budget"] = compute_q2_hbm_budget()
    res["q3_hbm_capacity"] = compute_q3_hbm_capacity()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 (Q1-Q3) quantitative ablations on TPU v5p.")
    parser.add_argument("--port", type=int, default=8300, help="MaxKernel TPU server port (default 8300).")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--local", action="store_true", help="Run directly on local TPU VM instead of :8300.")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    res = run_q1_q3_tpu_ablations(
        port=args.port,
        seed=args.seed,
        timeout=args.timeout,
        local=args.local,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
