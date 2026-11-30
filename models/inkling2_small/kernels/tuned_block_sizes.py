"""TPU v5p hardware hyperparameter search spaces, XLA flag presets, and tuned lookup table.

Pre-validated for Inkling 2 Small on 4-chip Cloud TPU `v5p-8` (380 GiB HBM3,
2,765 GB/s/chip, 459 BF16 TFLOP/s/chip, 128x128 MXU, 64 MiB VMEM/core, 1 MiB SMEM):

  - `TunedKernelEntry`: typed record for one tuned `(kernel, tpu_version, batch_bucket, ctx_bucket)`
    configuration with optional measured latency/bandwidth/roofline telemetry.
  - `SEARCH_SPACES`: explicit hardware hyperparameter search spaces across all 10 hot
    Inkling 2 Small Pallas kernels (MoE 3-bit/4.5-bit, INT8 dense linear, Block AttnRes,
    291K INT8 Split-K, Adaptive FWHT-INT4/K8V4, 291K Shared-Prefix INT8, DSpark Verify-8,
    291K Chunked Prefill INT8, and 5-layer DSpark bidirectional RoPE attention).
  - `XLA_FLAG_PRESETS`: `LIBTPU_INIT_ARGS` compiler flag presets for 4-chip `v5p-8` ICI
    collective overlap and scoped VMEM tuning.
  - `DEFAULT_V5P_CONFIGS`, `get_tuned_config`, `save_tuned_table`, `load_tuned_table`:
    nearest-bucket lookup and atomic JSON persistence.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from models.inkling2_small.spec import (
    D_REL,
    EXPERTS_PER_CHIP,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    NUM_EXPERTS_PER_TOK,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Paths
# ---------------------------------------------------------------------------
VALID_TUNING_SOURCES: tuple[str, ...] = (
    "analytical_default",
    "aot_pruned",
    "v5p_measured",
)
_SOURCE_PRIORITY: dict[str, int] = {
    "v5p_measured": 0,
    "aot_pruned": 1,
    "analytical_default": 2,
}

DEFAULT_TUNED_TABLE_PATH = Path(__file__).resolve().with_name("tuned_block_sizes.json")

# Canonical 291K+ Claude Code context constants (page_size = 128)
CTX_291K_ALIGNED = 294_912        # 2,304 active pages (>= 291,000 tokens)
MAX_PAGES_291K = 2560             # 327,680 max tokens allocated in page table
PREFIX_262K = 262_144             # 2,048 shared repo prefix pages
SUFFIX_4K = 4_096                 # 32 private suffix pages per session
LM_HEAD_VOCAB_PER_CHIP = 50_304   # TP=4 vocab shard padded to 128-lane multiple
DSPARK_BLOCK_SIZE = 8
PAGE_SIZE = 128
SPEC_RING_PAGES = 10

# Canonical v3 Real-Silicon W4A8 MoE & 1024-token BlockSpec Paged Attention constants
W4A8_GROUP_SIZE = 96
W4A8_TILE_ROWS = 16
BLOCKSPEC_V3_PAGE_SIZE = 1024
BLOCKSPEC_V3_MAX_PAGES_291K = CTX_291K_ALIGNED // BLOCKSPEC_V3_PAGE_SIZE  # 288 pages @ 1024 tok/page


# ---------------------------------------------------------------------------
# Tuned Kernel Entry Dataclass
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TunedKernelEntry:
    """Single hardware-tuned kernel configuration entry for a `(kernel, tpu, B, ctx)` bucket."""

    kernel: str
    tpu_version: str
    batch_bucket: int
    ctx_bucket: int
    params: dict[str, Any]
    median_us: float | None = None
    p95_us: float | None = None
    achieved_gb_s: float | None = None
    roofline_pct: float | None = None
    source: str = "analytical_default"

    def __post_init__(self) -> None:
        if self.source not in VALID_TUNING_SOURCES:
            raise ValueError(
                f"Invalid source {self.source!r}; expected one of {VALID_TUNING_SOURCES}"
            )
        if self.batch_bucket <= 0:
            raise ValueError(f"batch_bucket must be positive, got {self.batch_bucket}")
        if self.ctx_bucket < 0:
            raise ValueError(f"ctx_bucket must be non-negative, got {self.ctx_bucket}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel": self.kernel,
            "tpu_version": self.tpu_version,
            "batch_bucket": int(self.batch_bucket),
            "ctx_bucket": int(self.ctx_bucket),
            "params": dict(self.params),
            "median_us": None if self.median_us is None else float(self.median_us),
            "p95_us": None if self.p95_us is None else float(self.p95_us),
            "achieved_gb_s": None if self.achieved_gb_s is None else float(self.achieved_gb_s),
            "roofline_pct": None if self.roofline_pct is None else float(self.roofline_pct),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TunedKernelEntry:
        return cls(
            kernel=str(raw["kernel"]),
            tpu_version=str(raw["tpu_version"]),
            batch_bucket=int(raw["batch_bucket"]),
            ctx_bucket=int(raw["ctx_bucket"]),
            params=dict(raw["params"]),
            median_us=None if raw.get("median_us") is None else float(raw["median_us"]),
            p95_us=None if raw.get("p95_us") is None else float(raw["p95_us"]),
            achieved_gb_s=(
                None if raw.get("achieved_gb_s") is None else float(raw["achieved_gb_s"])
            ),
            roofline_pct=(
                None if raw.get("roofline_pct") is None else float(raw["roofline_pct"])
            ),
            source=str(raw.get("source", "analytical_default")),
        )


# ---------------------------------------------------------------------------
# XLA Compiler Flag Presets (`LIBTPU_INIT_ARGS`) for 4-Chip TPU v5p-8 ICI Overlap
# ---------------------------------------------------------------------------
_LHS_ASYNC_BASE = (
    "--xla_tpu_enable_latency_hiding_scheduler=true "
    "--xla_tpu_enable_async_collective_fusion=true "
    "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true "
    "--xla_tpu_enable_async_collective_fusion_multiple_steps=true"
)

RECOMMENDED_V5P_LIBTPU_ARGS: str = (
    f"{_LHS_ASYNC_BASE} "
    "--xla_tpu_megacore_fusion_allow_ags=true "
    "--xla_tpu_enable_data_parallel_all_reduce_opt=true "
    "--xla_tpu_scoped_vmem_limit_kib=61440"
)

XLA_FLAG_PRESETS: dict[str, str] = {
    "baseline": "",
    "lhs_async_collectives": _LHS_ASYNC_BASE,
    "megacore_aggressive": (
        f"{_LHS_ASYNC_BASE} "
        "--xla_tpu_megacore_fusion_allow_ags=true "
        "--xla_tpu_enable_data_parallel_all_reduce_opt=true"
    ),
    "vmem_48m": f"{_LHS_ASYNC_BASE} --xla_tpu_scoped_vmem_limit_kib=49152",
    "vmem_60m": f"{_LHS_ASYNC_BASE} --xla_tpu_scoped_vmem_limit_kib=61440",
    "megacore_vmem60m": RECOMMENDED_V5P_LIBTPU_ARGS,
}

XLA_FLAG_PRESET_DESCRIPTIONS: dict[str, str] = {
    "baseline": "Default XLA/libtpu flags (control baseline).",
    "lhs_async_collectives": (
        "Enable Latency Hiding Scheduler + multi-step async collective fusion to overlap "
        "4-chip v5p-8 ICI AllReduce with attention/MoE compute."
    ),
    "megacore_aggressive": (
        "LHS + async collective fusion + MegaCore AllGather fusion and data-parallel "
        "AllReduce optimization for dual-TensorCore v5p chips."
    ),
    "vmem_48m": (
        "LHS + async collectives with 48 MiB (49,152 KiB) scoped VMEM cap to avoid "
        "aggressive HBM spills while keeping double-buffered DMAs resident."
    ),
    "vmem_60m": (
        "LHS + async collectives with 60 MiB (61,440 KiB) scoped VMEM ceiling to "
        "maximize double/triple DMA buffering across 64 MiB v5p VMEM."
    ),
    "megacore_vmem60m": (
        "Production 4-chip v5p-8 preset: LHS + multi-step async collective fusion + "
        "MegaCore AllGather/AllReduce optimization + 60 MiB (61,440 KiB) scoped VMEM ceiling."
    ),
}


# ---------------------------------------------------------------------------
# Hardware Hyperparameter Search Spaces (All 10 Hot Inkling 2 Small Kernels)
# ---------------------------------------------------------------------------
DENSE_INT8_PROJECTIONS: dict[str, tuple[int, int]] = {
    "q_gate": (HIDDEN_SIZE, Q_HEADS_PER_CHIP * HEAD_DIM),   # 4608 -> 1536
    "o_proj": (Q_HEADS_PER_CHIP * HEAD_DIM, HIDDEN_SIZE),   # 1536 -> 4608
    "lm_head": (HIDDEN_SIZE, LM_HEAD_VOCAB_PER_CHIP),       # 4608 -> 50304
}


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _build_search_spaces() -> dict[str, dict[str, Any]]:
    # 1. MoE 3-bit Gate+Up+SiTU (K=4608, N=2304, 96E, 8 slots)
    moe3_cands = tuple(
        {
            "bn": bn,
            "m_bucket": m_bucket,
            "batch_bucket": m_bucket,
            "ctx_bucket": 0,
            "variant_key": "moe_3bit_gate_up_situ",
        }
        for m_bucket in (16, 32, 64)
        for bn in (128, 256, 512)
    )

    # 2. MoE 4.5-bpw Down (G=32 packed u32 scales; K=2304, N=4608, 96E, 8 slots)
    moe4_cands = tuple(
        {
            "bn": bn,
            "m_bucket": m_bucket,
            "batch_bucket": m_bucket,
            "ctx_bucket": 0,
            "variant_key": "moe_4bit_down_g32",
        }
        for m_bucket in (16, 32, 64)
        for bn in (256, 512)
    )

    # 3. Dense INT8 Linear (Q/Gate 4608->1536, O 1536->4608, LM 4608->50304)
    dense_cands = tuple(
        {
            "proj": proj,
            "k": k,
            "n": n,
            "bn": bn,
            "bk": bk,
            "bm": bm,
            "batch_bucket": 32,
            "ctx_bucket": 0,
            "variant_key": f"dense_int8_linear:{proj}",
        }
        for proj, (k, n) in DENSE_INT8_PROJECTIONS.items()
        for bm in (16, 32)
        for bk in (256, 512)
        for bn in (128, 256, 512)
    )

    # 4. Block AttnRes (T=32, N_STACK=8, D=4608, fused addend + RMSNorm)
    attn_res_cands = tuple(
        {
            "bt": bt,
            "batch_bucket": 32,
            "ctx_bucket": 0,
            "variant_key": "block_attn_res",
        }
        for bt in (16, 32)
    )

    # 5. 291K Global INT8 Split-K Decode Attention (B in 1,4,16 @ ctx=294,912 / 2560p)
    splitk_i8_cands = tuple(
        {
            "batch_size": b_sz,
            "num_splits": s,
            "ctx_len": CTX_291K_ALIGNED,
            "max_pages": MAX_PAGES_291K,
            "batch_bucket": b_sz,
            "ctx_bucket": CTX_291K_ALIGNED,
            "variant_key": "splitk_int8_attention",
        }
        for b_sz in (1, 4, 16)
        for s in (1, 2, 4, 8, 16, 32)
    )

    # 6. 291K Adaptive Near-INT8 / Far-FWHT-INT4 & K8V4 Global Decode Attention
    fwht_cands = tuple(
        {
            "kv_mode": kv_mode,
            "batch_size": b_sz,
            "num_splits": s,
            "ctx_len": CTX_291K_ALIGNED,
            "max_pages": MAX_PAGES_291K,
            "batch_bucket": b_sz,
            "ctx_bucket": CTX_291K_ALIGNED,
            "variant_key": f"kv_fwht_int4_attention:{kv_mode}",
        }
        for kv_mode in ("fwht_int4", "k8v4")
        for b_sz in (1, 4, 16)
        for s in (1, 2, 4, 8, 16, 32)
    )

    # 7. 291K Shared-Prefix INT8 Two-Pass Decode (B=16/32, prefix=262,144, suffix=4,096)
    shared_prefix_cands = tuple(
        {
            "batch_size": b_sz,
            "batch_tile": bt,
            "prefix_len": PREFIX_262K,
            "suffix_len": SUFFIX_4K,
            "batch_bucket": b_sz,
            "ctx_bucket": PREFIX_262K,
            "variant_key": "shared_prefix_int8_attention",
        }
        for b_sz in (16, 32)
        for bt in (8, 16, 32)
    )

    # 8. DSpark Spec-Verify Quant Attention @ 291K (q_group in 4,8 x kv_mode x num_splits)
    spec_verify_cands = tuple(
        {
            "kv_mode": kv_mode,
            "q_group": q_group,
            "num_splits": s,
            "batch_size": 1,
            "ctx_len": CTX_291K_ALIGNED,
            "max_pages": MAX_PAGES_291K,
            "batch_bucket": 1,
            "ctx_bucket": CTX_291K_ALIGNED,
            "variant_key": f"spec_verify_quant_attention:{kv_mode}:q{q_group}",
        }
        for kv_mode in ("int8", "fwht_int4", "k8v4")
        for q_group in (4, 8)
        for s in (1, 2, 4, 8, 16)
    )

    # 9. 291K Chunked Prefill INT8 Attention (chunk_size in 512..4096, global & local SWA ring)
    chunked_prefill_cands = tuple(
        {
            "chunk_size": cs,
            "is_local": is_local,
            "ring_pages": (_next_pow2(9 + cs // PAGE_SIZE) if is_local else None),
            "batch_size": 1,
            "ctx_len": CTX_291K_ALIGNED,
            "max_pages": MAX_PAGES_291K,
            "batch_bucket": cs,
            "ctx_bucket": CTX_291K_ALIGNED,
            "variant_key": (
                "chunked_prefill_int8_attention:local"
                if is_local
                else "chunked_prefill_int8_attention:global"
            ),
        }
        for is_local in (False, True)
        for cs in (512, 1024, 2048, 4096)
    )

    # 10. 5-Layer DSpark Bidirectional RoPE Attention @ 291K (global Split-K & local ring)
    dspark_global_cands = tuple(
        {
            "layer_type": "global",
            "is_local": False,
            "batch_size": b_sz,
            "num_splits": s,
            "ring_pages": None,
            "ctx_len": CTX_291K_ALIGNED,
            "max_pages": MAX_PAGES_291K,
            "batch_bucket": b_sz,
            "ctx_bucket": CTX_291K_ALIGNED,
            "variant_key": "dspark_attention:global",
        }
        for b_sz in (1, 16)
        for s in (1, 2, 4, 8, 16)
    )
    dspark_local_cands = tuple(
        {
            "layer_type": "local",
            "is_local": True,
            "batch_size": b_sz,
            "num_splits": None,
            "ring_pages": rp,
            "ctx_len": CTX_291K_ALIGNED,
            "max_pages": rp,
            "batch_bucket": b_sz,
            "ctx_bucket": CTX_291K_ALIGNED,
            "variant_key": "dspark_attention:local",
        }
        for b_sz in (1, 16)
        for rp in (10, 16)
    )
    dspark_cands = dspark_global_cands + dspark_local_cands

    # 11. Live v3 Native INT4 W4A8 MoE Gate+Up+SiTU (G=96, K=4608, I=2304, 96E/chip)
    w4a8_gu_cands = tuple(
        {
            "bk": bk,
            "bn": bn,
            "s_tiles": s_tiles,
            "group_size": W4A8_GROUP_SIZE,
            "batch_bucket": s_tiles,
            "ctx_bucket": 0,
            "variant_key": "w4a8_moe_gate_up_situ",
        }
        for s_tiles in (8, 32, 64)
        for bk in (768, 1536)
        for bn in (1152, 2304)
    )

    # 12. Live v3 Native INT4 W4A8 MoE Down+RouterWeight (G=96, I=2304, D=4608, 96E/chip)
    w4a8_dn_cands = tuple(
        {
            "bk": bk,
            "bn": bn,
            "s_tiles": s_tiles,
            "group_size": W4A8_GROUP_SIZE,
            "batch_bucket": s_tiles,
            "ctx_bucket": 0,
            "variant_key": "w4a8_moe_down_rw",
        }
        for s_tiles in (8, 32, 64)
        for bk in (768, 1152)
        for bn in (1152, 2304, 4608)
    )

    # 13. Live v3 291K BlockSpec Far-Page Split-K Attention (page_size=1024, max_pages=288)
    blockspec_v3_cands = tuple(
        {
            "num_splits": s,
            "batch_size": b_sz,
            "q_pad": q_pad,
            "max_pages": BLOCKSPEC_V3_MAX_PAGES_291K,
            "page_size": BLOCKSPEC_V3_PAGE_SIZE,
            "ctx_len": CTX_291K_ALIGNED,
            "batch_bucket": b_sz,
            "ctx_bucket": CTX_291K_ALIGNED,
            "variant_key": f"blockspec_far_splitk_v3:qpad{q_pad}",
        }
        for q_pad in (8, 48)
        for b_sz in (1, 8, 24)
        for s in (4, 8, 16)
    )

    return {
        "moe_3bit_gate_up_situ": {
            "description": (
                "3.5-bpw MoE Gate+Up+SiTU (K=4608, N=2304, 96E/chip, 8 active slots)"
            ),
            "kernel_module": "models.inkling2_small.kernels.moe_3bit_gate_up_situ",
            "kernel_fn": "moe_3bit_gate_up_situ_pallas",
            "axes": {
                "bn": (128, 256, 512),
                "m_bucket": (16, 32, 64),
            },
            "fixed": {
                "k": HIDDEN_SIZE,
                "n": INTERMEDIATE_SIZE,
                "num_experts": EXPERTS_PER_CHIP,
                "num_slots": NUM_EXPERTS_PER_TOK,
            },
            "candidates": moe3_cands,
            "est_live_sec_per_candidate": 2.5,
        },
        "moe_4bit_down_g32": {
            "description": (
                "4.5-bpw G=32 MoE Down+RouterScale (K=2304, N=4608, 96E/chip, 8 active slots)"
            ),
            "kernel_module": "models.inkling2_small.kernels.compressed_weights",
            "kernel_fn": "moe_4bit_down_g32_pallas",
            "axes": {
                "bn": (256, 512),
                "m_bucket": (16, 32, 64),
            },
            "fixed": {
                "k": INTERMEDIATE_SIZE,
                "n": HIDDEN_SIZE,
                "num_experts": EXPERTS_PER_CHIP,
                "num_slots": NUM_EXPERTS_PER_TOK,
            },
            "candidates": moe4_cands,
            "est_live_sec_per_candidate": 2.5,
        },
        "dense_int8_linear": {
            "description": (
                "Per-output-channel symmetric INT8 Dense Linear "
                "(Q/Gate 4608->1536, O 1536->4608, LM 4608->50304)"
            ),
            "kernel_module": "models.inkling2_small.kernels.compressed_weights",
            "kernel_fn": "dense_int8_linear_pallas",
            "axes": {
                "proj": ("q_gate", "o_proj", "lm_head"),
                "bn": (128, 256, 512),
                "bk": (256, 512),
                "bm": (16, 32),
            },
            "fixed": {
                "m": 32,
                "projections": dict(DENSE_INT8_PROJECTIONS),
                "out_dtype": "bfloat16",
            },
            "candidates": dense_cands,
            "est_live_sec_per_candidate": 1.8,
        },
        "block_attn_res": {
            "description": (
                "Single-pass VMEM Block AttnRes + fused addend + RMSNorm "
                "(T=32, N_STACK=8, D=4608)"
            ),
            "kernel_module": "models.inkling2_small.kernels.block_attn_res",
            "kernel_fn": "block_attn_res_pallas",
            "axes": {
                "bt": (16, 32),
            },
            "fixed": {
                "num_tokens": 32,
                "n_stack": 8,
                "hidden_size": HIDDEN_SIZE,
                "has_addend": True,
                "apply_norm": True,
            },
            "candidates": attn_res_cands,
            "est_live_sec_per_candidate": 2.0,
        },
        "splitk_int8_attention": {
            "description": (
                "291K Global INT8 Split-K Paged Decode Attention "
                "(12Q/2KV, ctx=294,912, 2560p, SMEM-safe per-row page tables)"
            ),
            "kernel_module": "models.inkling2_small.kernels.splitk_int8_attention",
            "kernel_fn": "global_splitk_paged_decode_int8_pallas",
            "axes": {
                "batch_size": (1, 4, 16),
                "num_splits": (1, 2, 4, 8, 16, 32),
            },
            "fixed": {
                "ctx_len": CTX_291K_ALIGNED,
                "max_pages": MAX_PAGES_291K,
                "h_q": Q_HEADS_PER_CHIP,
                "h_kv": KV_HEADS_PER_CHIP,
                "head_dim": HEAD_DIM,
                "d_rel": D_REL,
            },
            "candidates": splitk_i8_cands,
            "est_live_sec_per_candidate": 3.5,
        },
        "kv_fwht_int4_attention": {
            "description": (
                "291K Adaptive Near-INT8 / Far-FWHT-INT4 & K8V4 Global Decode Attention "
                "(12Q/2KV, ctx=294,912, 2560p)"
            ),
            "kernel_module": "models.inkling2_small.kernels.kv_fwht_int4_attention",
            "kernel_fn": "adaptive_near_int8_far_fwht_int4_decode_pallas",
            "axes": {
                "kv_mode": ("fwht_int4", "k8v4"),
                "batch_size": (1, 4, 16),
                "num_splits": (1, 2, 4, 8, 16, 32),
            },
            "fixed": {
                "ctx_len": CTX_291K_ALIGNED,
                "max_pages": MAX_PAGES_291K,
                "near_pages_per_seq": 10,
                "h_q": Q_HEADS_PER_CHIP,
                "h_kv": KV_HEADS_PER_CHIP,
                "head_dim": HEAD_DIM,
                "d_rel": D_REL,
            },
            "candidates": fwht_cands,
            "est_live_sec_per_candidate": 3.5,
        },
        "shared_prefix_int8_attention": {
            "description": (
                "291K Shared-Prefix INT8 Two-Pass Decode Attention "
                "(B=16/32, shared prefix=262,144 + 4,096 private suffix)"
            ),
            "kernel_module": "models.inkling2_small.kernels.shared_prefix_int8_attention",
            "kernel_fn": "shared_prefix_paged_decode_int8_pallas",
            "axes": {
                "batch_size": (16, 32),
                "batch_tile": (8, 16, 32),
            },
            "fixed": {
                "prefix_len": PREFIX_262K,
                "suffix_len": SUFFIX_4K,
                "max_prefix_pages": PREFIX_262K // PAGE_SIZE,
                "max_suffix_pages": SUFFIX_4K // PAGE_SIZE,
                "is_local": False,
                "h_q": Q_HEADS_PER_CHIP,
                "h_kv": KV_HEADS_PER_CHIP,
                "head_dim": HEAD_DIM,
                "d_rel": D_REL,
            },
            "candidates": shared_prefix_cands,
            "est_live_sec_per_candidate": 3.0,
        },
        "spec_verify_quant_attention": {
            "description": (
                "DSpark Spec-Verify Quantized Attention @ 291K "
                "(q_group in 4,8 x int8/fwht_int4/k8v4 x Split-K)"
            ),
            "kernel_module": "models.inkling2_small.kernels.spec_verify_quant_attention",
            "kernel_fn": "global_spec_verify_int8_pallas",
            "axes": {
                "kv_mode": ("int8", "fwht_int4", "k8v4"),
                "q_group": (4, 8),
                "num_splits": (1, 2, 4, 8, 16),
            },
            "fixed": {
                "batch_size": 1,
                "ctx_len": CTX_291K_ALIGNED,
                "max_pages": MAX_PAGES_291K,
                "near_ring_pages": SPEC_RING_PAGES,
                "h_q": Q_HEADS_PER_CHIP,
                "h_kv": KV_HEADS_PER_CHIP,
                "head_dim": HEAD_DIM,
                "d_rel": D_REL,
            },
            "candidates": spec_verify_cands,
            "est_live_sec_per_candidate": 3.2,
        },
        "chunked_prefill_int8_attention": {
            "description": (
                "291K Chunked Paged INT8 Relative-Bias Prefill FlashAttention "
                "(chunk_size in 512..4096, global & O(1) SWA ring)"
            ),
            "kernel_module": "models.inkling2_small.kernels.chunked_prefill_int8_attention",
            "kernel_fn": "rel_chunked_prefill_int8_pallas",
            "axes": {
                "chunk_size": (512, 1024, 2048, 4096),
                "is_local": (False, True),
            },
            "fixed": {
                "batch_size": 1,
                "ctx_len": CTX_291K_ALIGNED,
                "max_pages": MAX_PAGES_291K,
                "h_q": Q_HEADS_PER_CHIP,
                "h_kv": KV_HEADS_PER_CHIP,
                "head_dim": HEAD_DIM,
                "d_rel": D_REL,
            },
            "candidates": chunked_prefill_cands,
            "est_live_sec_per_candidate": 3.5,
        },
        "dspark_attention": {
            "description": (
                "5-Layer DSpark Bidirectional RoPE Attention @ 291K "
                "(Global Layer 2 Split-K & Local SWA Layers 0,1,3,4 Ring)"
            ),
            "kernel_module": "models.inkling2_small.kernels.dspark_attention",
            "kernel_fn": "dspark_block_decode_pallas",
            "axes": {
                "layer_type": ("global", "local"),
                "batch_size": (1, 16),
                "num_splits": (1, 2, 4, 8, 16),
                "ring_pages": (10, 16),
            },
            "fixed": {
                "ctx_len": CTX_291K_ALIGNED,
                "max_pages": MAX_PAGES_291K,
                "block_size": DSPARK_BLOCK_SIZE,
                "h_q": Q_HEADS_PER_CHIP,
                "h_kv": KV_HEADS_PER_CHIP,
                "head_dim": HEAD_DIM,
                "sliding_window_size": REL_EXTENT,
            },
            "candidates": dspark_cands,
            "est_live_sec_per_candidate": 3.0,
        },
        "w4a8_moe_gate_up_situ": {
            "description": (
                "v3 Native INT4 W4A8 MoE Gate+Up+SiTU "
                "(G=96, K=4608, I=2304, 96E/chip, s_tiles in 8..64)"
            ),
            "kernel_module": "models.inkling2_small.kernels.moe_w4a8_int4",
            "kernel_fn": "w4a8_moe_gate_up_situ_pallas",
            "axes": {
                "bk": (768, 1536),
                "bn": (1152, 2304),
                "s_tiles": (8, 32, 64),
            },
            "fixed": {
                "k": HIDDEN_SIZE,
                "i": INTERMEDIATE_SIZE,
                "group_size": W4A8_GROUP_SIZE,
                "tile_rows": W4A8_TILE_ROWS,
                "num_experts": EXPERTS_PER_CHIP,
            },
            "candidates": w4a8_gu_cands,
            "est_live_sec_per_candidate": 2.0,
        },
        "w4a8_moe_down_rw": {
            "description": (
                "v3 Native INT4 W4A8 MoE Down+RouterWeight "
                "(G=96, I=2304, D=4608, 96E/chip, s_tiles in 8..64)"
            ),
            "kernel_module": "models.inkling2_small.kernels.moe_w4a8_int4",
            "kernel_fn": "w4a8_moe_down_rw_pallas",
            "axes": {
                "bk": (768, 1152),
                "bn": (1152, 2304, 4608),
                "s_tiles": (8, 32, 64),
            },
            "fixed": {
                "i": INTERMEDIATE_SIZE,
                "d": HIDDEN_SIZE,
                "group_size": W4A8_GROUP_SIZE,
                "tile_rows": W4A8_TILE_ROWS,
                "num_experts": EXPERTS_PER_CHIP,
            },
            "candidates": w4a8_dn_cands,
            "est_live_sec_per_candidate": 2.0,
        },
        "blockspec_far_splitk_v3": {
            "description": (
                "v3 291K BlockSpec Far-Page Split-K Attention "
                "(page_size=1024, max_pages=288, q_pad in 8/48, B in 1/8/24)"
            ),
            "kernel_module": "models.inkling2_small.kernels.blockspec_paged_attention",
            "kernel_fn": "blockspec_far_splitk_pallas",
            "axes": {
                "num_splits": (4, 8, 16),
                "batch_size": (1, 8, 24),
                "q_pad": (8, 48),
            },
            "fixed": {
                "ctx_len": CTX_291K_ALIGNED,
                "max_pages": BLOCKSPEC_V3_MAX_PAGES_291K,
                "page_size": BLOCKSPEC_V3_PAGE_SIZE,
                "h_q": Q_HEADS_PER_CHIP,
                "h_kv": KV_HEADS_PER_CHIP,
                "head_dim": HEAD_DIM,
            },
            "candidates": blockspec_v3_cands,
            "est_live_sec_per_candidate": 2.2,
        },
    }


SEARCH_SPACES: dict[str, dict[str, Any]] = _build_search_spaces()

# Friendly CLI aliases -> canonical SEARCH_SPACES keys
KERNEL_ALIASES: dict[str, str] = {
    "moe_3bit": "moe_3bit_gate_up_situ",
    "moe_3bit_gate_up": "moe_3bit_gate_up_situ",
    "moe_4bit_g32": "moe_4bit_down_g32",
    "moe_4bit": "moe_4bit_down_g32",
    "dense_int8": "dense_int8_linear",
    "attn_res": "block_attn_res",
    "splitk_int8": "splitk_int8_attention",
    "kv_fwht_int4": "kv_fwht_int4_attention",
    "fwht_int4": "kv_fwht_int4_attention",
    "shared_prefix": "shared_prefix_int8_attention",
    "shared_prefix_int8": "shared_prefix_int8_attention",
    "spec_verify": "spec_verify_quant_attention",
    "spec_verify_quant": "spec_verify_quant_attention",
    "chunked_prefill": "chunked_prefill_int8_attention",
    "chunked_prefill_int8": "chunked_prefill_int8_attention",
    "dspark": "dspark_attention",
    "w4a8_gate_up": "w4a8_moe_gate_up_situ",
    "w4a8_moe_gate_up": "w4a8_moe_gate_up_situ",
    "w4a8_down": "w4a8_moe_down_rw",
    "w4a8_moe_down": "w4a8_moe_down_rw",
    "blockspec_splitk": "blockspec_far_splitk_v3",
    "blockspec_far_splitk": "blockspec_far_splitk_v3",
}


def resolve_kernel_names(names: Sequence[str] | None = None) -> tuple[str, ...]:
    """Resolve canonical kernel names (supporting short aliases); None returns all kernels."""
    if not names:
        return tuple(SEARCH_SPACES.keys())
    resolved: list[str] = []
    seen: set[str] = set()
    for raw in names:
        key = raw.strip()
        if not key:
            continue
        canon = KERNEL_ALIASES.get(key, key)
        if canon not in SEARCH_SPACES:
            raise KeyError(
                f"Unknown kernel {raw!r}; choose from {sorted(SEARCH_SPACES)} "
                f"(or aliases {sorted(KERNEL_ALIASES)})"
            )
        if canon not in seen:
            resolved.append(canon)
            seen.add(canon)
    return tuple(resolved)


def iter_search_candidates(
    kernels: Sequence[str] | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield `(kernel_name, candidate_dict)` across selected search spaces."""
    for kernel in resolve_kernel_names(kernels):
        for cand in SEARCH_SPACES[kernel]["candidates"]:
            yield kernel, dict(cand)


def count_search_candidates(kernels: Sequence[str] | None = None) -> int:
    """Count total hyperparameter candidates across selected search spaces."""
    return sum(len(SEARCH_SPACES[k]["candidates"]) for k in resolve_kernel_names(kernels))


def estimate_live_sweep_seconds(
    kernels: Sequence[str] | None = None,
    *,
    valid_counts: Mapping[str, int] | None = None,
    include_xprof_overhead: bool = True,
) -> float:
    """Estimate live TPU v5p-8 sweep wall-clock seconds (compile + parity + 50 timed iters)."""
    total = 0.0
    for k in resolve_kernel_names(kernels):
        space = SEARCH_SPACES[k]
        n_cands = (
            int(valid_counts[k])
            if (valid_counts is not None and k in valid_counts)
            else len(space["candidates"])
        )
        total += n_cands * float(space["est_live_sec_per_candidate"])
        if include_xprof_overhead and n_cands > 0:
            total += 3.0  # top-2 winner XProf capture per kernel
    return total


# ---------------------------------------------------------------------------
# Analytical TPU v5p Default Lookup Table
# ---------------------------------------------------------------------------
DEFAULT_V5P_CONFIGS: tuple[TunedKernelEntry, ...] = (
    # MoE 3-bit Gate+Up+SiTU (N=2304 -> bn=256 divides evenly, 9 N-tiles; bn=512 invalid)
    TunedKernelEntry(
        kernel="moe_3bit_gate_up_situ",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=0,
        params={"bn": 256, "m_bucket": 16},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="moe_3bit_gate_up_situ",
        tpu_version="v5p",
        batch_bucket=32,
        ctx_bucket=0,
        params={"bn": 256, "m_bucket": 32},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="moe_3bit_gate_up_situ",
        tpu_version="v5p",
        batch_bucket=64,
        ctx_bucket=0,
        params={"bn": 256, "m_bucket": 64},
        source="analytical_default",
    ),
    # MoE 4.5-bpw G=32 Down (N=4608 -> bn=256/512 both align to 4096 B u32 scale tiles)
    TunedKernelEntry(
        kernel="moe_4bit_down_g32",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=0,
        params={"bn": 256, "m_bucket": 16},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="moe_4bit_down_g32",
        tpu_version="v5p",
        batch_bucket=32,
        ctx_bucket=0,
        params={"bn": 256, "m_bucket": 32},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="moe_4bit_down_g32",
        tpu_version="v5p",
        batch_bucket=64,
        ctx_bucket=0,
        params={"bn": 512, "m_bucket": 64},
        source="analytical_default",
    ),
    # Dense INT8 Linear (base default + per-projection defaults)
    TunedKernelEntry(
        kernel="dense_int8_linear",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=0,
        params={"bm": 16, "bn": 256, "bk": 512},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="dense_int8_linear",
        tpu_version="v5p",
        batch_bucket=32,
        ctx_bucket=0,
        params={"bm": 32, "bn": 256, "bk": 512},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="dense_int8_linear:q_gate",
        tpu_version="v5p",
        batch_bucket=32,
        ctx_bucket=0,
        params={"bm": 32, "bn": 256, "bk": 512},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="dense_int8_linear:o_proj",
        tpu_version="v5p",
        batch_bucket=32,
        ctx_bucket=0,
        params={"bm": 32, "bn": 256, "bk": 512},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="dense_int8_linear:lm_head",
        tpu_version="v5p",
        batch_bucket=32,
        ctx_bucket=0,
        params={"bm": 32, "bn": 128, "bk": 512},
        source="analytical_default",
    ),
    # Block AttnRes (T=32, N_STACK=8, D=4608)
    TunedKernelEntry(
        kernel="block_attn_res",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=0,
        params={"bt": 16},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="block_attn_res",
        tpu_version="v5p",
        batch_bucket=32,
        ctx_bucket=0,
        params={"bt": 16},
        source="analytical_default",
    ),
    # 291K Global INT8 Split-K Decode (targets 64 programs = 32/TensorCore)
    TunedKernelEntry(
        kernel="splitk_int8_attention",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 32},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="splitk_int8_attention",
        tpu_version="v5p",
        batch_bucket=4,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 8},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="splitk_int8_attention",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 2},
        source="analytical_default",
    ),
    # 291K Adaptive Near-INT8 / Far-FWHT-INT4 & K8V4 Global Decode
    TunedKernelEntry(
        kernel="kv_fwht_int4_attention",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16, "kv_mode": "fwht_int4"},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="kv_fwht_int4_attention",
        tpu_version="v5p",
        batch_bucket=4,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 8, "kv_mode": "fwht_int4"},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="kv_fwht_int4_attention",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 2, "kv_mode": "fwht_int4"},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="kv_fwht_int4_attention:fwht_int4",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="kv_fwht_int4_attention:fwht_int4",
        tpu_version="v5p",
        batch_bucket=4,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 8},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="kv_fwht_int4_attention:fwht_int4",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 2},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="kv_fwht_int4_attention:k8v4",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="kv_fwht_int4_attention:k8v4",
        tpu_version="v5p",
        batch_bucket=4,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 8},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="kv_fwht_int4_attention:k8v4",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 2},
        source="analytical_default",
    ),
    # 291K Shared-Prefix INT8 Decode (batch_tile=16 -> 16*8 = 128 rows = full MXU!)
    TunedKernelEntry(
        kernel="shared_prefix_int8_attention",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=PREFIX_262K,
        params={"batch_tile": 16},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="shared_prefix_int8_attention",
        tpu_version="v5p",
        batch_bucket=32,
        ctx_bucket=PREFIX_262K,
        params={"batch_tile": 16},
        source="analytical_default",
    ),
    # DSpark Spec-Verify Quantized Attention @ 291K
    TunedKernelEntry(
        kernel="spec_verify_quant_attention",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16, "q_group": 8, "kv_mode": "fwht_int4"},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="spec_verify_quant_attention:int8:q8",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16, "q_group": 8, "kv_mode": "int8"},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="spec_verify_quant_attention:fwht_int4:q8",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16, "q_group": 8, "kv_mode": "fwht_int4"},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="spec_verify_quant_attention:k8v4:q8",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16, "q_group": 8, "kv_mode": "k8v4"},
        source="analytical_default",
    ),
    # 291K Chunked Prefill INT8 Attention
    TunedKernelEntry(
        kernel="chunked_prefill_int8_attention",
        tpu_version="v5p",
        batch_bucket=2048,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"chunk_size": 2048, "is_local": False, "ring_pages": None},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="chunked_prefill_int8_attention:global",
        tpu_version="v5p",
        batch_bucket=2048,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"chunk_size": 2048, "is_local": False, "ring_pages": None},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="chunked_prefill_int8_attention:local",
        tpu_version="v5p",
        batch_bucket=2048,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"chunk_size": 2048, "is_local": True, "ring_pages": 32},
        source="analytical_default",
    ),
    # 5-Layer DSpark Bidirectional RoPE Attention @ 291K
    TunedKernelEntry(
        kernel="dspark_attention",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16, "ring_pages": 16},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="dspark_attention",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 2, "ring_pages": 16},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="dspark_attention:global",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="dspark_attention:global",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 2},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="dspark_attention:local",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"ring_pages": 16},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="dspark_attention:local",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"ring_pages": 16},
        source="analytical_default",
    ),
    # Real-Silicon v5p-8 Measured v3 Direct-GGUF Kernels (native jnp.int4 W4A8 + BlockSpec 291K)
    TunedKernelEntry(
        kernel="moe_w4a8_gate_up_situ",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=0,
        params={"group_size": 96, "bk": 1536, "bn": 2304, "tile_rows": 16, "dynamic_grid": True},
        achieved_gb_s=2268.9,
        roofline_pct=82.1,
        source="v5p_measured",
    ),
    TunedKernelEntry(
        kernel="moe_w4a8_down_rw",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=0,
        params={"group_size": 96, "bk": 768, "bn": 4608, "tile_rows": 16, "dynamic_grid": True},
        achieved_gb_s=2042.5,
        roofline_pct=73.9,
        source="v5p_measured",
    ),
    TunedKernelEntry(
        kernel="w8a8_dense_linear",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=0,
        params={"dtype": "int8", "accum_dtype": "int32"},
        median_us=11.4,
        achieved_gb_s=1855.7,
        roofline_pct=67.1,
        source="v5p_measured",
    ),
    TunedKernelEntry(
        kernel="blockspec_paged_attention",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"page_size": 1024, "num_splits": 16, "kv_dtype": "int8", "rel_bias_mode": "rank16_packed128"},
        median_us=213.0,
        source="v5p_measured",
    ),
    TunedKernelEntry(
        kernel="swa_ring_attention_v3",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=1024,
        params={"ring_size": 2048, "sliding_window": 1024, "rel_bias_mode": "rank16_packed128"},
        median_us=39.8,
        source="v5p_measured",
    ),
    # Live v3 Autotuned Search-Space Defaults (W4A8 MoE Gate+Up+SiTU, W4A8 Down+RW, BlockSpec Split-K)
    TunedKernelEntry(
        kernel="w4a8_moe_gate_up_situ",
        tpu_version="v5p",
        batch_bucket=8,
        ctx_bucket=0,
        params={"bk": 1536, "bn": 1152, "s_tiles": 8, "group_size": 96},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="w4a8_moe_gate_up_situ",
        tpu_version="v5p",
        batch_bucket=32,
        ctx_bucket=0,
        params={"bk": 1536, "bn": 1152, "s_tiles": 32, "group_size": 96},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="w4a8_moe_gate_up_situ",
        tpu_version="v5p",
        batch_bucket=64,
        ctx_bucket=0,
        params={"bk": 1536, "bn": 2304, "s_tiles": 64, "group_size": 96},
        median_us=311.95,
        achieved_gb_s=2268.9,
        roofline_pct=82.1,
        source="v5p_measured",
    ),
    TunedKernelEntry(
        kernel="w4a8_moe_down_rw",
        tpu_version="v5p",
        batch_bucket=8,
        ctx_bucket=0,
        params={"bk": 768, "bn": 1152, "s_tiles": 8, "group_size": 96},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="w4a8_moe_down_rw",
        tpu_version="v5p",
        batch_bucket=32,
        ctx_bucket=0,
        params={"bk": 768, "bn": 1152, "s_tiles": 32, "group_size": 96},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="w4a8_moe_down_rw",
        tpu_version="v5p",
        batch_bucket=64,
        ctx_bucket=0,
        params={"bk": 768, "bn": 4608, "s_tiles": 64, "group_size": 96},
        median_us=173.27,
        achieved_gb_s=2042.5,
        roofline_pct=73.9,
        source="v5p_measured",
    ),
    TunedKernelEntry(
        kernel="blockspec_far_splitk_v3",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16, "q_pad": 48, "page_size": 1024},
        median_us=211.78,
        source="v5p_measured",
    ),
    TunedKernelEntry(
        kernel="blockspec_far_splitk_v3",
        tpu_version="v5p",
        batch_bucket=8,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 8, "q_pad": 48, "page_size": 1024},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="blockspec_far_splitk_v3",
        tpu_version="v5p",
        batch_bucket=24,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 4, "q_pad": 48, "page_size": 1024},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="blockspec_far_splitk_v3:qpad8",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16, "q_pad": 8, "page_size": 1024},
        median_us=195.18,
        source="v5p_measured",
    ),
    TunedKernelEntry(
        kernel="blockspec_far_splitk_v3:qpad8",
        tpu_version="v5p",
        batch_bucket=8,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 8, "q_pad": 8, "page_size": 1024},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="blockspec_far_splitk_v3:qpad8",
        tpu_version="v5p",
        batch_bucket=24,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 4, "q_pad": 8, "page_size": 1024},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="blockspec_far_splitk_v3:qpad48",
        tpu_version="v5p",
        batch_bucket=1,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 16, "q_pad": 48, "page_size": 1024},
        median_us=211.78,
        source="v5p_measured",
    ),
    TunedKernelEntry(
        kernel="blockspec_far_splitk_v3:qpad48",
        tpu_version="v5p",
        batch_bucket=8,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 8, "q_pad": 48, "page_size": 1024},
        source="analytical_default",
    ),
    TunedKernelEntry(
        kernel="blockspec_far_splitk_v3:qpad48",
        tpu_version="v5p",
        batch_bucket=24,
        ctx_bucket=CTX_291K_ALIGNED,
        params={"num_splits": 4, "q_pad": 48, "page_size": 1024},
        source="analytical_default",
    ),
)


# ---------------------------------------------------------------------------
# Nearest-Bucket Lookup & Atomic JSON Persistence API
# ---------------------------------------------------------------------------
def _normalize_table(
    table: Sequence[TunedKernelEntry] | Mapping[str, Any] | None,
) -> tuple[TunedKernelEntry, ...]:
    if table is None:
        return DEFAULT_V5P_CONFIGS
    if isinstance(table, Mapping):
        if "entries" in table and isinstance(table["entries"], Sequence):
            return tuple(
                e if isinstance(e, TunedKernelEntry) else TunedKernelEntry.from_dict(e)
                for e in table["entries"]
            )
        entries: list[TunedKernelEntry] = []
        for v in table.values():
            if isinstance(v, TunedKernelEntry):
                entries.append(v)
            elif isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                for item in v:
                    entries.append(
                        item
                        if isinstance(item, TunedKernelEntry)
                        else TunedKernelEntry.from_dict(item)
                    )
        return tuple(entries)
    return tuple(
        e if isinstance(e, TunedKernelEntry) else TunedKernelEntry.from_dict(e)
        for e in table
    )


def _bucket_distance(
    entry: TunedKernelEntry,
    *,
    batch_size: int,
    ctx_len: int,
) -> tuple[float, float, int, int, int]:
    """Compute log-normalized nearest-bucket distance with deterministic tie-breaking.

    - Context-independent kernels (`ctx_bucket == 0`) incur zero context distance so they
      match strictly by `batch_bucket`.
    - Measured entries beat analytical defaults on exact bucket ties.
    """
    b_q = max(1, int(batch_size))
    b_e = max(1, int(entry.batch_bucket))
    log_b = abs(math.log2(b_q) - math.log2(b_e))

    if entry.ctx_bucket == 0:
        log_ctx = 0.0
        abs_ctx = 0
    else:
        c_q = max(1, int(ctx_len))
        c_e = max(1, int(entry.ctx_bucket))
        log_ctx = abs(math.log2(c_q) - math.log2(c_e))
        abs_ctx = abs(c_q - c_e)

    abs_b = abs(b_q - b_e)
    src_prio = _SOURCE_PRIORITY.get(entry.source, 99)
    return (round(log_ctx + log_b, 9), round(log_b, 9), abs_b, abs_ctx, src_prio)


def get_tuned_config(
    kernel: str,
    *,
    batch_size: int = 16,
    ctx_len: int = 291_000,
    tpu_version: str = "v5p",
    table: Sequence[TunedKernelEntry] | Mapping[str, Any] | None = None,
) -> TunedKernelEntry:
    """Look up the nearest-bucket tuned kernel entry for `(kernel, batch_size, ctx_len, tpu_version)`.

    Supports canonical kernel names, short aliases (`KERNEL_ALIASES`), and variant keys
    such as `"dense_int8_linear:lm_head"` or `"dspark_attention:global"`.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if ctx_len < 0:
        raise ValueError(f"ctx_len must be non-negative, got {ctx_len}")

    entries = _normalize_table(table)
    target_tpu = tpu_version.lower()
    canon_kernel = KERNEL_ALIASES.get(kernel, kernel)

    candidates = [
        e
        for e in entries
        if (e.kernel == kernel or e.kernel == canon_kernel)
        and e.tpu_version.lower() == target_tpu
    ]
    if not candidates:
        available = sorted({(e.kernel, e.tpu_version) for e in entries})
        raise KeyError(
            f"No tuned entry found for kernel={kernel!r}, tpu_version={tpu_version!r}. "
            f"Available: {available[:12]} ({len(available)} total)"
        )

    return min(
        candidates,
        key=lambda e: _bucket_distance(e, batch_size=batch_size, ctx_len=ctx_len),
    )


def save_tuned_table(
    table: Sequence[TunedKernelEntry] | Mapping[str, Any],
    path: str | os.PathLike[str],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write a tuned kernel lookup table to JSON (temp file + fsync + os.replace)."""
    entries = _normalize_table(table)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "entries": [e.to_dict() for e in entries],
    }
    if metadata is not None:
        payload["metadata"] = dict(metadata)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=str(dest.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return dest


def load_tuned_table(path: str | os.PathLike[str]) -> tuple[TunedKernelEntry, ...]:
    """Load a tuned kernel lookup table from JSON produced by `save_tuned_table`."""
    src = Path(path)
    raw = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and "entries" in raw:
        raw_entries = raw["entries"]
    elif isinstance(raw, list):
        raw_entries = raw
    else:
        raise ValueError(f"Unsupported tuned table JSON structure in {src}")
    return tuple(TunedKernelEntry.from_dict(item) for item in raw_entries)


__all__ = [
    "BLOCKSPEC_V3_MAX_PAGES_291K",
    "BLOCKSPEC_V3_PAGE_SIZE",
    "CTX_291K_ALIGNED",
    "DEFAULT_TUNED_TABLE_PATH",
    "DEFAULT_V5P_CONFIGS",
    "DENSE_INT8_PROJECTIONS",
    "DSPARK_BLOCK_SIZE",
    "KERNEL_ALIASES",
    "LM_HEAD_VOCAB_PER_CHIP",
    "MAX_PAGES_291K",
    "PAGE_SIZE",
    "PREFIX_262K",
    "RECOMMENDED_V5P_LIBTPU_ARGS",
    "SEARCH_SPACES",
    "SPEC_RING_PAGES",
    "SUFFIX_4K",
    "TunedKernelEntry",
    "VALID_TUNING_SOURCES",
    "W4A8_GROUP_SIZE",
    "W4A8_TILE_ROWS",
    "XLA_FLAG_PRESETS",
    "XLA_FLAG_PRESET_DESCRIPTIONS",
    "count_search_candidates",
    "estimate_live_sweep_seconds",
    "get_tuned_config",
    "iter_search_candidates",
    "load_tuned_table",
    "resolve_kernel_names",
    "save_tuned_table",
]
