#!/usr/bin/env python3
"""Turnkey TPU v5p-8 Hardware Hyperparameter Search, $0 AOT Pruning & XLA Flag Sweep.

Orchestrates all 3 stages of hardware optimization for Inkling 2 Small on 4-chip TPU `v5p-8`:

  Stage 1 (`--dry-run-aot`, $0 local CPU):
    Compiles every candidate in `SEARCH_SPACES` through real Mosaic TPU `v5p` AOT
    (`harness.check_aot(..., target="v5p")`), cleanly pruning VMEM/SMEM OOM, invalid tile
    divisibility, or unsupported Mosaic shapes before a single paid TPU minute is spent.
    Records `(code_bytes, temp_bytes, roofline_us)` per valid candidate and optionally emits
    a pruned-candidates manifest (`--out-json`).

  Stage 2 (`--run-live`, rented `v5p-8` VM):
    Iterates ONLY over AOT-valid candidates, verifies numerical parity (`max_abs < tol`)
    against the exact pure-JAX reference before timing, runs warmup + 50 timed iterations
    with `jax.block_until_ready`, computes median/p95 us, achieved HBM3 GB/s, and % of
    `2,765 GB/s` v5p roofline, optionally captures XProf traces (`--xprof-dir`) for the
    top-2 fastest winners per bucket, and atomically writes the winning lookup table to
    `models/inkling2_small/kernels/tuned_block_sizes.json` (`--out-table`).

  Stage 3 (`--sweep-xla-flags`, live 4-chip `v5p-8` VM):
    Runs isolated subprocess benchmarks across all `XLA_FLAG_PRESETS` (`LIBTPU_INIT_ARGS`)
    on a live 4-chip `v5p-8` Inkling 2 Small decoder layer (`shard_map` + `lax.psum`) and
    selects the fastest compiler flag preset.

  Inspection (`--list-spaces`, $0 local):
    Prints all 10 kernel search spaces, candidate counts, all 5 `XLA_FLAG_PRESETS`, and
    estimated live `v5p-8` sweep runtime.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# Ensure repo root is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.inkling2_small.kernels.tuned_block_sizes import (
    BLOCKSPEC_V3_MAX_PAGES_291K,
    BLOCKSPEC_V3_PAGE_SIZE,
    CTX_291K_ALIGNED,
    DEFAULT_TUNED_TABLE_PATH,
    DSPARK_BLOCK_SIZE,
    MAX_PAGES_291K,
    PAGE_SIZE,
    PREFIX_262K,
    SEARCH_SPACES,
    SPEC_RING_PAGES,
    SUFFIX_4K,
    TunedKernelEntry,
    W4A8_GROUP_SIZE,
    W4A8_TILE_ROWS,
    XLA_FLAG_PRESETS,
    XLA_FLAG_PRESET_DESCRIPTIONS,
    count_search_candidates,
    estimate_live_sweep_seconds,
    iter_search_candidates,
    resolve_kernel_names,
    save_tuned_table,
)
from models.inkling2_small.spec import (
    D_REL,
    EXPERTS_PER_CHIP,
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
    V5P_HBM_GB_S_PER_CHIP,
    V5P_NUM_CHIPS,
)

# HBM3 KV bytes/token/KV-head (K+V combined, D=128)
_KV_BYTES_PER_HEAD_TOK: dict[str, int] = {
    "bf16": 512,
    "int8": 264,
    "k8v4": 200,
    "fwht_int4": 136,
}

# Sentinel prefix for structured JSON returned by --_xla-worker subprocesses
_XLA_WORKER_MARKER = "__V5P_AUTOTUNE_XLA_RESULT__="


# ---------------------------------------------------------------------------
# Result Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AOTCandidateResult:
    """Result of $0 Mosaic TPU v5p AOT pruning for one hyperparameter candidate."""

    kernel: str
    variant_key: str
    batch_bucket: int
    ctx_bucket: int
    params: dict[str, Any]
    valid: bool
    code_bytes: int | None
    temp_bytes: int | None
    argument_bytes: int | None
    output_bytes: int | None
    roofline_us: float
    hbm_bytes: int
    flops: int
    compile_sec: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel": self.kernel,
            "variant_key": self.variant_key,
            "batch_bucket": int(self.batch_bucket),
            "ctx_bucket": int(self.ctx_bucket),
            "params": dict(self.params),
            "valid": bool(self.valid),
            "code_bytes": self.code_bytes,
            "temp_bytes": self.temp_bytes,
            "argument_bytes": self.argument_bytes,
            "output_bytes": self.output_bytes,
            "roofline_us": float(self.roofline_us),
            "hbm_bytes": int(self.hbm_bytes),
            "flops": int(self.flops),
            "compile_sec": float(self.compile_sec),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> AOTCandidateResult:
        return cls(
            kernel=str(raw["kernel"]),
            variant_key=str(raw["variant_key"]),
            batch_bucket=int(raw["batch_bucket"]),
            ctx_bucket=int(raw["ctx_bucket"]),
            params=dict(raw["params"]),
            valid=bool(raw["valid"]),
            code_bytes=None if raw.get("code_bytes") is None else int(raw["code_bytes"]),
            temp_bytes=None if raw.get("temp_bytes") is None else int(raw["temp_bytes"]),
            argument_bytes=(
                None if raw.get("argument_bytes") is None else int(raw["argument_bytes"])
            ),
            output_bytes=None if raw.get("output_bytes") is None else int(raw["output_bytes"]),
            roofline_us=float(raw["roofline_us"]),
            hbm_bytes=int(raw["hbm_bytes"]),
            flops=int(raw["flops"]),
            compile_sec=float(raw.get("compile_sec", 0.0)),
            error=None if raw.get("error") is None else str(raw["error"]),
        )


@dataclass(frozen=True)
class LiveCandidateResult:
    """Measured live TPU v5p-8 benchmark result for one AOT-valid candidate."""

    kernel: str
    variant_key: str
    batch_bucket: int
    ctx_bucket: int
    params: dict[str, Any]
    parity_max_abs: float
    parity_passed: bool
    median_us: float
    p95_us: float
    achieved_gb_s: float
    roofline_us: float
    roofline_pct: float
    hbm_bytes: int
    flops: int


@dataclass(frozen=True)
class XLAPresetResult:
    """Isolated subprocess benchmark result for one `LIBTPU_INIT_ARGS` preset."""

    preset: str
    flags: str
    backend: str
    num_devices: int
    local_median_us: float
    global_median_us: float
    projected_48l_ms: float
    tok_per_s_user: float
    agg_tok_per_s: float
    ok: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "flags": self.flags,
            "backend": self.backend,
            "num_devices": self.num_devices,
            "local_median_us": self.local_median_us,
            "global_median_us": self.global_median_us,
            "projected_48l_ms": self.projected_48l_ms,
            "tok_per_s_user": self.tok_per_s_user,
            "agg_tok_per_s": self.agg_tok_per_s,
            "ok": self.ok,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Roofline FLOPs & HBM3 Byte Accounting (Per-Chip TPU v5p, 2,765 GB/s HBM3)
# ---------------------------------------------------------------------------
def compute_candidate_roofline(kernel: str, cand: Mapping[str, Any]) -> tuple[int, int, float]:
    """Return `(hbm_bytes, flops, roofline_floor_us)` on 1x TPU v5p for a candidate."""
    from harness.roofline import roofline_report

    if kernel == "moe_3bit_gate_up_situ":
        slots = NUM_EXPERTS_PER_TOK
        m = int(cand["m_bucket"])
        k, n = HIDDEN_SIZE, INTERMEDIATE_SIZE
        w_bytes = int(2 * k * n * 3.5 / 8.0)
        act_bytes = (m * k + m * n) * 2
        hbm_bytes = slots * (w_bytes + act_bytes)
        flops = slots * 2 * (2 * m * k * n)
    elif kernel == "moe_4bit_down_g32":
        slots = NUM_EXPERTS_PER_TOK
        m = int(cand["m_bucket"])
        k, n = INTERMEDIATE_SIZE, HIDDEN_SIZE
        w_bytes = int(k * n * 4.5 / 8.0)
        act_bytes = (m * k + m * n) * 2 + m * 4
        hbm_bytes = slots * (w_bytes + act_bytes)
        flops = slots * (2 * m * k * n)
    elif kernel == "dense_int8_linear":
        m = int(SEARCH_SPACES["dense_int8_linear"]["fixed"]["m"])
        k, n = int(cand["k"]), int(cand["n"])
        hbm_bytes = k * n * 1 + n * 4 + (m * k + m * n) * 2
        flops = 2 * m * k * n
    elif kernel == "block_attn_res":
        t = int(SEARCH_SPACES["block_attn_res"]["fixed"]["num_tokens"])
        n_stack = int(SEARCH_SPACES["block_attn_res"]["fixed"]["n_stack"])
        d = HIDDEN_SIZE
        hbm_bytes = (n_stack + 3) * t * d * 2 + 2 * d * 2
        flops = t * ((n_stack + 1) * 6 * d + 4 * d)
    elif kernel == "splitk_int8_attention":
        b = int(cand["batch_size"])
        s = int(cand["num_splits"])
        ctx = int(cand["ctx_len"])
        max_p = int(cand["max_pages"])
        kv_bytes = b * KV_HEADS_PER_CHIP * ctx * _KV_BYTES_PER_HEAD_TOK["int8"]
        partial_rw = 2 * b * KV_HEADS_PER_CHIP * s * (8 * HEAD_DIM * 4) * 2
        bt_row = b * KV_HEADS_PER_CHIP * (s + 1) * (max_p * 4)
        qo_bytes = b * Q_HEADS_PER_CHIP * (3 * HEAD_DIM + D_REL) * 2
        hbm_bytes = kv_bytes + partial_rw + bt_row + qo_bytes
        flops = b * Q_HEADS_PER_CHIP * (4 * ctx * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    elif kernel == "kv_fwht_int4_attention":
        b = int(cand["batch_size"])
        s = int(cand["num_splits"])
        ctx = int(cand["ctx_len"])
        mode = str(cand["kv_mode"])
        near_bytes = b * KV_HEADS_PER_CHIP * REL_EXTENT * _KV_BYTES_PER_HEAD_TOK["int8"]
        far_bytes = b * KV_HEADS_PER_CHIP * max(0, ctx - REL_EXTENT) * _KV_BYTES_PER_HEAD_TOK[mode]
        partial_rw = 2 * b * KV_HEADS_PER_CHIP * s * (8 * HEAD_DIM * 4) * 2
        qo_bytes = b * Q_HEADS_PER_CHIP * (3 * HEAD_DIM + D_REL) * 2
        hbm_bytes = near_bytes + far_bytes + partial_rw + qo_bytes
        flops = b * Q_HEADS_PER_CHIP * (4 * ctx * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    elif kernel == "shared_prefix_int8_attention":
        b = int(cand["batch_size"])
        bt = max(1, int(cand["batch_tile"]))
        plen = int(cand["prefix_len"])
        slen = int(cand["suffix_len"])
        num_b_tiles = (b + bt - 1) // bt
        prefix_bytes = num_b_tiles * KV_HEADS_PER_CHIP * plen * _KV_BYTES_PER_HEAD_TOK["int8"]
        suffix_bytes = b * KV_HEADS_PER_CHIP * slen * _KV_BYTES_PER_HEAD_TOK["int8"]
        qo_bytes = b * Q_HEADS_PER_CHIP * (3 * HEAD_DIM * 2 + D_REL * 2 + 2 * HEAD_DIM * 4)
        hbm_bytes = prefix_bytes + suffix_bytes + qo_bytes
        flops = b * Q_HEADS_PER_CHIP * (4 * (plen + slen) * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    elif kernel == "spec_verify_quant_attention":
        b = int(cand["batch_size"])
        qg = int(cand["q_group"])
        s = int(cand["num_splits"])
        ctx = int(cand["ctx_len"])
        max_p = int(cand["max_pages"])
        mode = str(cand["kv_mode"])
        near_bytes = b * KV_HEADS_PER_CHIP * (REL_EXTENT + qg) * _KV_BYTES_PER_HEAD_TOK["int8"]
        far_bytes = b * KV_HEADS_PER_CHIP * max(0, ctx - REL_EXTENT) * _KV_BYTES_PER_HEAD_TOK[mode]
        partial_rw = 2 * b * KV_HEADS_PER_CHIP * s * (qg * 8 * HEAD_DIM * 4) * 2
        bt_row = b * KV_HEADS_PER_CHIP * (s + 1) * (max_p * 4)
        qo_bytes = b * qg * Q_HEADS_PER_CHIP * (3 * HEAD_DIM + D_REL) * 2
        hbm_bytes = near_bytes + far_bytes + partial_rw + bt_row + qo_bytes
        flops = b * qg * Q_HEADS_PER_CHIP * (4 * ctx * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    elif kernel == "chunked_prefill_int8_attention":
        b = int(cand["batch_size"])
        cs = int(cand["chunk_size"])
        ctx = int(cand["ctx_len"])
        is_local = bool(cand["is_local"])
        num_qb = cs // PAGE_SIZE
        qo_bytes = b * Q_HEADS_PER_CHIP * cs * (3 * HEAD_DIM + D_REL) * 2
        if is_local:
            kv_toks = REL_EXTENT + PAGE_SIZE
            kv_bytes = b * num_qb * KV_HEADS_PER_CHIP * kv_toks * _KV_BYTES_PER_HEAD_TOK["int8"]
            flops = b * Q_HEADS_PER_CHIP * cs * (4 * REL_EXTENT * HEAD_DIM + 2 * D_REL * REL_EXTENT)
        else:
            kv_bytes = b * num_qb * KV_HEADS_PER_CHIP * ctx * _KV_BYTES_PER_HEAD_TOK["int8"]
            flops = b * Q_HEADS_PER_CHIP * cs * (4 * ctx * HEAD_DIM + 2 * D_REL * REL_EXTENT)
        hbm_bytes = kv_bytes + qo_bytes
    elif kernel == "dspark_attention":
        b = int(cand["batch_size"])
        is_local = bool(cand["is_local"])
        ctx = int(cand["ctx_len"])
        max_p = int(cand["max_pages"])
        qo_bytes = 2 * b * DSPARK_BLOCK_SIZE * Q_HEADS_PER_CHIP * HEAD_DIM * 2
        if is_local:
            local_toks = REL_EXTENT + DSPARK_BLOCK_SIZE
            kv_bytes = b * KV_HEADS_PER_CHIP * local_toks * _KV_BYTES_PER_HEAD_TOK["bf16"]
            hbm_bytes = kv_bytes + qo_bytes
            flops = b * DSPARK_BLOCK_SIZE * Q_HEADS_PER_CHIP * 4 * local_toks * HEAD_DIM
        else:
            s = int(cand["num_splits"])
            q_rows = DSPARK_BLOCK_SIZE * (Q_HEADS_PER_CHIP // KV_HEADS_PER_CHIP)  # 48
            kv_bytes = b * KV_HEADS_PER_CHIP * ctx * _KV_BYTES_PER_HEAD_TOK["bf16"]
            partial_rw = 2 * b * KV_HEADS_PER_CHIP * s * (q_rows * HEAD_DIM * 4) * 2
            bt_row = b * KV_HEADS_PER_CHIP * s * (max_p * 4)
            hbm_bytes = kv_bytes + partial_rw + bt_row + qo_bytes
            flops = b * DSPARK_BLOCK_SIZE * Q_HEADS_PER_CHIP * 4 * ctx * HEAD_DIM
    elif kernel == "w4a8_moe_gate_up_situ":
        s_tiles = int(cand["s_tiles"])
        g_sz = int(cand.get("group_size", W4A8_GROUP_SIZE))
        k, i_dim = HIDDEN_SIZE, INTERMEDIATE_SIZE
        w_bytes = s_tiles * k * i_dim  # 2x int4 (0.5 B/elem) for gate + up
        sc_bytes = s_tiles * 2 * (k // g_sz) * i_dim * 2  # 2x bf16 group scales
        act_bytes = s_tiles * W4A8_TILE_ROWS * (k + 4 + i_dim * 2)
        hbm_bytes = w_bytes + sc_bytes + act_bytes
        flops = s_tiles * 2 * (2 * W4A8_TILE_ROWS * k * i_dim)
    elif kernel == "w4a8_moe_down_rw":
        s_tiles = int(cand["s_tiles"])
        g_sz = int(cand.get("group_size", W4A8_GROUP_SIZE))
        i_dim, d_dim = INTERMEDIATE_SIZE, HIDDEN_SIZE
        w_bytes = (s_tiles * i_dim * d_dim) // 2  # int4 (0.5 B/elem)
        sc_bytes = s_tiles * (i_dim // g_sz) * d_dim * 2  # bf16 group scales
        act_bytes = s_tiles * W4A8_TILE_ROWS * (i_dim + 4 + d_dim * 2)
        hbm_bytes = w_bytes + sc_bytes + act_bytes
        flops = s_tiles * (2 * W4A8_TILE_ROWS * i_dim * d_dim)
    elif kernel == "blockspec_far_splitk_v3":
        b = int(cand["batch_size"])
        s = int(cand["num_splits"])
        q_pad = int(cand["q_pad"])
        max_p = int(cand.get("max_pages", BLOCKSPEC_V3_MAX_PAGES_291K))
        page_sz = int(cand.get("page_size", BLOCKSPEC_V3_PAGE_SIZE))
        kv_page_bytes = page_sz * HEAD_DIM  # int8 K or V page
        sc_page_bytes = 8 * page_sz * 2     # (8, page_size) bf16 aligned scale tile
        kv_bytes = b * KV_HEADS_PER_CHIP * max_p * (2 * kv_page_bytes + 2 * sc_page_bytes)
        q_bytes = b * KV_HEADS_PER_CHIP * q_pad * HEAD_DIM * 2
        partial_rw = 2 * b * s * KV_HEADS_PER_CHIP * (q_pad * HEAD_DIM + 2 * q_pad * 128) * 4
        hbm_bytes = kv_bytes + q_bytes + partial_rw
        flops = b * KV_HEADS_PER_CHIP * max_p * (4 * q_pad * page_sz * HEAD_DIM)
    else:
        raise KeyError(f"Unknown kernel {kernel!r}")

    roof = roofline_report(flops, hbm_bytes, target="v5p")
    return int(hbm_bytes), int(flops), float(roof.floor_us)


def _extract_tunable_params(kernel: str, cand: Mapping[str, Any]) -> dict[str, Any]:
    """Return ONLY the clean tunable parameters for a candidate (stripping metadata keys)."""
    if kernel in ("moe_3bit_gate_up_situ", "moe_4bit_down_g32"):
        return {"bn": int(cand["bn"]), "m_bucket": int(cand["m_bucket"])}
    if kernel == "dense_int8_linear":
        return {
            "proj": str(cand["proj"]),
            "bm": int(cand["bm"]),
            "bn": int(cand["bn"]),
            "bk": int(cand["bk"]),
        }
    if kernel == "block_attn_res":
        return {"bt": int(cand["bt"])}
    if kernel == "splitk_int8_attention":
        return {"num_splits": int(cand["num_splits"])}
    if kernel == "kv_fwht_int4_attention":
        return {"num_splits": int(cand["num_splits"]), "kv_mode": str(cand["kv_mode"])}
    if kernel == "shared_prefix_int8_attention":
        return {"batch_tile": int(cand["batch_tile"])}
    if kernel == "spec_verify_quant_attention":
        return {
            "num_splits": int(cand["num_splits"]),
            "q_group": int(cand["q_group"]),
            "kv_mode": str(cand["kv_mode"]),
        }
    if kernel == "chunked_prefill_int8_attention":
        return {
            "chunk_size": int(cand["chunk_size"]),
            "is_local": bool(cand["is_local"]),
            "ring_pages": cand["ring_pages"],
        }
    if kernel == "dspark_attention":
        if bool(cand["is_local"]):
            return {"layer_type": "local", "ring_pages": int(cand["ring_pages"])}
        return {"layer_type": "global", "num_splits": int(cand["num_splits"])}
    if kernel in ("w4a8_moe_gate_up_situ", "w4a8_moe_down_rw"):
        return {
            "bk": int(cand["bk"]),
            "bn": int(cand["bn"]),
            "s_tiles": int(cand["s_tiles"]),
            "group_size": int(cand.get("group_size", W4A8_GROUP_SIZE)),
        }
    if kernel == "blockspec_far_splitk_v3":
        return {
            "num_splits": int(cand["num_splits"]),
            "q_pad": int(cand["q_pad"]),
            "page_size": int(cand.get("page_size", BLOCKSPEC_V3_PAGE_SIZE)),
        }
    raise KeyError(f"Unknown kernel {kernel!r}")


# ---------------------------------------------------------------------------
# Stage 1: $0 Mosaic TPU v5p AOT Candidate Builders & Pruning
# ---------------------------------------------------------------------------
def build_aot_kernel_and_shapes(
    kernel: str, cand: Mapping[str, Any]
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Build exact `(kernel_fn, abstract_ShapeDtypeStruct_tuple)` for Mosaic v5p AOT."""
    import jax
    import jax.numpy as jnp

    s = jax.ShapeDtypeStruct

    if kernel == "moe_3bit_gate_up_situ":
        from models.inkling2_small.kernels.moe_3bit_gate_up_situ import (
            moe_3bit_gate_up_situ_pallas,
        )
        from models.inkling2_small.ref.moe_3bit_gate_up_situ import K_SUPER_TILE

        slots = NUM_EXPERTS_PER_TOK
        m = int(cand["m_bucket"])
        k, n, e = HIDDEN_SIZE, INTERMEDIATE_SIZE, EXPERTS_PER_CHIP
        num_kp = k // K_SUPER_TILE
        shapes = (
            s((slots, m, k), jnp.bfloat16),
            s((e, num_kp, 32, n), jnp.uint32),
            s((e, num_kp, 16, n), jnp.uint32),
            s((e, num_kp, 16, n), jnp.bfloat16),
            s((e, num_kp, 32, n), jnp.uint32),
            s((e, num_kp, 16, n), jnp.uint32),
            s((e, num_kp, 16, n), jnp.bfloat16),
            s((slots,), jnp.int32),
        )
        fn = functools.partial(moe_3bit_gate_up_situ_pallas, bn=int(cand["bn"]))
        return fn, shapes

    if kernel == "moe_4bit_down_g32":
        from models.inkling2_small.kernels.compressed_weights import (
            moe_4bit_down_g32_pallas,
        )
        from models.inkling2_small.ref.compressed_weights import (
            G32_GROUPS_PER_TILE,
            K_TILE,
        )

        slots = NUM_EXPERTS_PER_TOK
        m = int(cand["m_bucket"])
        k, n, e = INTERMEDIATE_SIZE, HIDDEN_SIZE, EXPERTS_PER_CHIP
        num_kp = k // K_TILE
        shapes = (
            s((slots, m, k), jnp.bfloat16),
            s((e, num_kp, 32, n), jnp.uint32),
            s((e, num_kp, G32_GROUPS_PER_TILE, n // 2), jnp.uint32),
            s((slots,), jnp.int32),
            s((slots, m), jnp.float32),
        )
        fn = functools.partial(moe_4bit_down_g32_pallas, bn=int(cand["bn"]))
        return fn, shapes

    if kernel == "dense_int8_linear":
        from models.inkling2_small.kernels.compressed_weights import (
            dense_int8_linear_pallas,
        )

        m = int(SEARCH_SPACES["dense_int8_linear"]["fixed"]["m"])
        k, n = int(cand["k"]), int(cand["n"])
        shapes = (
            s((m, k), jnp.bfloat16),
            s((k, n), jnp.int8),
            s((n,), jnp.float32),
        )
        fn = functools.partial(
            dense_int8_linear_pallas,
            bm=int(cand["bm"]),
            bn=int(cand["bn"]),
            bk=int(cand["bk"]),
            out_dtype=jnp.bfloat16,
        )
        return fn, shapes

    if kernel == "block_attn_res":
        from models.inkling2_small.kernels.block_attn_res import block_attn_res_pallas

        t = int(SEARCH_SPACES["block_attn_res"]["fixed"]["num_tokens"])
        n_stack = int(SEARCH_SPACES["block_attn_res"]["fixed"]["n_stack"])
        d = HIDDEN_SIZE
        bt = int(cand["bt"])
        shapes = (
            s((n_stack, t, d), jnp.bfloat16),
            s((t, d), jnp.bfloat16),
            s((d,), jnp.bfloat16),
            s((t, d), jnp.bfloat16),
            s((d,), jnp.bfloat16),
        )
        fn = lambda st_, l_, q_, a_, w_, _bt=bt: block_attn_res_pallas(
            st_, l_, q_, addend=a_, norm_w=w_, bt=_bt
        )
        return fn, shapes

    if kernel == "splitk_int8_attention":
        from models.inkling2_small.kernels.splitk_int8_attention import (
            global_splitk_paged_decode_int8_pallas,
        )
        from models.inkling2_small.ref.rel_paged_attention import REL_PROJ_ALIGNED_COLS

        b = int(cand["batch_size"])
        max_p = int(cand["max_pages"])
        num_p = min(b * max_p, 65_536)
        shapes = (
            s((b, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16),
            s((b, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16),
            s((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
            s((b, max_p), jnp.int32),
            s((b,), jnp.int32),
            s((b, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16),
            s((b, Q_HEADS_PER_CHIP), jnp.float32),
        )
        fn = functools.partial(
            global_splitk_paged_decode_int8_pallas, num_splits=int(cand["num_splits"])
        )
        return fn, shapes

    if kernel == "kv_fwht_int4_attention":
        from models.inkling2_small.kernels.kv_fwht_int4_attention import (
            adaptive_near_int8_far_fwht_int4_decode_pallas,
            adaptive_near_int8_far_k8v4_decode_pallas,
        )
        from models.inkling2_small.ref.kv_fwht_int4_attention import INT4_PACKED_ROWS
        from models.inkling2_small.ref.rel_paged_attention import REL_PROJ_ALIGNED_COLS

        b = int(cand["batch_size"])
        max_p = int(cand["max_pages"])
        num_near_p = b * 10
        num_far_p = min(b * max_p, 65_536)
        mode = str(cand["kv_mode"])

        k_far_s = (
            s((num_far_p, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32)
            if mode == "fwht_int4"
            else s((num_far_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
        )
        shapes = (
            s((b, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16),
            s((b, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16),
            s((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16),
            s((num_near_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8),
            s((num_near_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
            s((num_near_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8),
            s((num_near_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
            k_far_s,
            s((num_far_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
            s((num_far_p, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32),
            s((num_far_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
            s((b, max_p), jnp.int32),
            s((b, max_p), jnp.int32),
            s((b,), jnp.int32),
            s((b, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16),
            s((b, Q_HEADS_PER_CHIP), jnp.float32),
        )
        target_fn = (
            adaptive_near_int8_far_fwht_int4_decode_pallas
            if mode == "fwht_int4"
            else adaptive_near_int8_far_k8v4_decode_pallas
        )
        num_splits = int(cand["num_splits"])

        def _fwht_adaptive(
            q_, r_, p_, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_, btn_, btf_, sl_, g_, sk_,
            _fn=target_fn, _ns=num_splits,
        ):
            return _fn(
                q_, r_, p_, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_,
                btn_, sl_, g_, sk_,
                block_tables_far=btf_,
                num_splits=_ns,
            )

        return _fwht_adaptive, shapes

    if kernel == "shared_prefix_int8_attention":
        from models.inkling2_small.kernels.shared_prefix_int8_attention import (
            shared_prefix_paged_decode_int8_pallas,
        )
        from models.inkling2_small.ref.rel_grouped_and_prefix_attention import (
            PREFIX_REL_PROJ_COLS,
        )

        b = int(cand["batch_size"])
        max_pre_p = int(cand["prefix_len"]) // PAGE_SIZE
        max_suf_p = int(cand["suffix_len"]) // PAGE_SIZE
        num_p = max_pre_p + b * max_suf_p
        shapes = (
            s((b, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16),
            s((b, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16),
            s((D_REL, PREFIX_REL_PROJ_COLS), jnp.bfloat16),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
            s((max_pre_p,), jnp.int32),
            s((b, max_suf_p), jnp.int32),
            s((b,), jnp.int32),
            s((), jnp.int32),
            s((b, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16),
            s((b, Q_HEADS_PER_CHIP), jnp.float32),
        )
        fn = functools.partial(
            shared_prefix_paged_decode_int8_pallas,
            is_local=False,
            apply_sink=True,
            batch_tile=int(cand["batch_tile"]),
        )
        return fn, shapes

    if kernel == "spec_verify_quant_attention":
        from models.inkling2_small.kernels.spec_verify_quant_attention import (
            INT4_PACKED_ROWS,
            SPEC_REL_PROJ_COLS,
            adaptive_spec_verify_near_int8_far_fwht_int4_pallas,
            adaptive_spec_verify_near_int8_far_k8v4_pallas,
            global_spec_verify_int8_pallas,
        )

        b = int(cand["batch_size"])
        qg = int(cand["q_group"])
        max_p = int(cand["max_pages"])
        num_far_p = min(b * max_p, 65_536)
        num_splits = int(cand["num_splits"])
        mode = str(cand["kv_mode"])

        q_s = s((b, qg, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
        r_s = s((b, qg, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16)
        proj_s = s((D_REL, SPEC_REL_PROJ_COLS), jnp.bfloat16)
        gate_s = s((b, qg, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
        sinks_s = s((b, qg, Q_HEADS_PER_CHIP), jnp.float32)
        bt_far_s = s((b, max_p), jnp.int32)
        sl_s = s((b,), jnp.int32)

        if mode == "int8":
            shapes = (
                q_s,
                r_s,
                proj_s,
                s((num_far_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8),
                s((num_far_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
                s((num_far_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8),
                s((num_far_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
                bt_far_s,
                sl_s,
                gate_s,
                sinks_s,
            )
            fn = functools.partial(global_spec_verify_int8_pallas, num_splits=num_splits)
            return fn, shapes

        num_near_p = b * SPEC_RING_PAGES
        bt_near_s = s((b, SPEC_RING_PAGES), jnp.int32)
        kn_i8_s = s((num_near_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
        kn_sc_s = s((num_near_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
        vn_i8_s = s((num_near_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
        vn_sc_s = s((num_near_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
        kf_sc_s = s((num_far_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
        vf_i4_s = s((num_far_p, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32)
        vf_sc_s = s((num_far_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)

        if mode == "fwht_int4":
            kf_s = s((num_far_p, KV_HEADS_PER_CHIP, INT4_PACKED_ROWS, HEAD_DIM), jnp.uint32)
            target_fn = adaptive_spec_verify_near_int8_far_fwht_int4_pallas
        else:
            kf_s = s((num_far_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
            target_fn = adaptive_spec_verify_near_int8_far_k8v4_pallas

        shapes = (
            q_s,
            r_s,
            proj_s,
            kn_i8_s,
            kn_sc_s,
            vn_i8_s,
            vn_sc_s,
            kf_s,
            kf_sc_s,
            vf_i4_s,
            vf_sc_s,
            bt_near_s,
            bt_far_s,
            sl_s,
            gate_s,
            sinks_s,
        )

        def _spec_adaptive(
            q_, r_, p_, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_, btn_, btf_, sl_, g_, sk_,
            _fn=target_fn, _ns=num_splits,
        ):
            return _fn(
                q_, r_, p_, kn_, kns_, vn_, vns_, kf_, kfs_, vf_, vfs_,
                btn_, sl_, g_, sk_,
                block_tables_far=btf_,
                near_ring_pages=SPEC_RING_PAGES,
                num_splits=_ns,
            )

        return _spec_adaptive, shapes

    if kernel == "chunked_prefill_int8_attention":
        from models.inkling2_small.kernels.chunked_prefill_int8_attention import (
            PREFILL_REL_PROJ_COLS,
            rel_chunked_prefill_int8_pallas,
        )

        b = int(cand["batch_size"])
        t_q = int(cand["chunk_size"])
        is_local = bool(cand["is_local"])
        ring_pages = cand["ring_pages"]
        max_p = int(ring_pages) if (is_local and ring_pages is not None) else int(cand["max_pages"])
        num_p = b * max_p
        shapes = (
            s((b, Q_HEADS_PER_CHIP, t_q, HEAD_DIM), jnp.bfloat16),
            s((b, Q_HEADS_PER_CHIP, t_q, D_REL), jnp.bfloat16),
            s((D_REL, PREFILL_REL_PROJ_COLS), jnp.bfloat16),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32),
            s((b, max_p), jnp.int32),
            s((b,), jnp.int32),
            s((b, Q_HEADS_PER_CHIP, t_q, HEAD_DIM), jnp.bfloat16),
            s((b, Q_HEADS_PER_CHIP), jnp.float32),
        )
        fn = functools.partial(
            rel_chunked_prefill_int8_pallas,
            is_local=is_local,
            ring_pages=ring_pages,
        )
        return fn, shapes

    if kernel == "dspark_attention":
        from models.inkling2_small.kernels.dspark_attention import (
            dspark_block_decode_pallas,
        )

        b = int(cand["batch_size"])
        is_local = bool(cand["is_local"])
        if is_local:
            rp = int(cand["ring_pages"])
            max_p = rp
            num_p = b * rp
            fn = functools.partial(dspark_block_decode_pallas, is_local=True, ring_pages=rp)
        else:
            max_p = int(cand["max_pages"])
            num_p = min(b * max_p, 65_536)
            fn = functools.partial(
                dspark_block_decode_pallas,
                is_local=False,
                num_splits=int(cand["num_splits"]),
            )
        shapes = (
            s((b, DSPARK_BLOCK_SIZE, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16),
            s((num_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16),
            s((b, max_p), jnp.int32),
            s((b,), jnp.int32),
        )
        return fn, shapes

    if kernel == "w4a8_moe_gate_up_situ":
        from models.inkling2_small.kernels.moe_w4a8_int4 import (
            w4a8_moe_gate_up_situ_pallas,
        )

        s_tiles = int(cand["s_tiles"])
        bk = int(cand["bk"])
        bn = int(cand["bn"])
        g_sz = int(cand.get("group_size", W4A8_GROUP_SIZE))
        k_dim, i_dim, e_loc = HIDDEN_SIZE, INTERMEDIATE_SIZE, EXPERTS_PER_CHIP
        if k_dim % bk != 0 or (bk // g_sz) % 8 != 0 or bk % g_sz != 0:
            raise ValueError(
                f"Invalid bk={bk} for K={k_dim}, group_size={g_sz}: "
                "requires K % bk == 0 and (bk // group_size) % 8 == 0"
            )
        if i_dim % bn != 0 or bn % 128 != 0:
            raise ValueError(
                f"Invalid bn={bn} for I={i_dim}: requires I % bn == 0 and bn % 128 == 0"
            )
        n_groups = k_dim // g_sz
        shapes = (
            s((s_tiles, W4A8_TILE_ROWS, k_dim), jnp.int8),
            s((s_tiles, W4A8_TILE_ROWS), jnp.float32),
            s((s_tiles,), jnp.int32),
            s((e_loc, k_dim, i_dim), jnp.int4),
            s((e_loc, n_groups, i_dim), jnp.bfloat16),
            s((e_loc, k_dim, i_dim), jnp.int4),
            s((e_loc, n_groups, i_dim), jnp.bfloat16),
        )
        fn = functools.partial(
            w4a8_moe_gate_up_situ_pallas,
            group_size=g_sz,
            bk=bk,
            bn=bn,
            use_pallas=True,
        )
        return fn, shapes

    if kernel == "w4a8_moe_down_rw":
        from models.inkling2_small.kernels.moe_w4a8_int4 import (
            w4a8_moe_down_rw_pallas,
        )

        s_tiles = int(cand["s_tiles"])
        bk = int(cand["bk"])
        bn = int(cand["bn"])
        g_sz = int(cand.get("group_size", W4A8_GROUP_SIZE))
        i_dim, d_dim, e_loc = INTERMEDIATE_SIZE, HIDDEN_SIZE, EXPERTS_PER_CHIP
        if i_dim % bk != 0 or (bk // g_sz) % 8 != 0 or bk % g_sz != 0:
            raise ValueError(
                f"Invalid bk={bk} for I={i_dim}, group_size={g_sz}: "
                "requires I % bk == 0 and (bk // group_size) % 8 == 0"
            )
        if d_dim % bn != 0 or bn % 128 != 0:
            raise ValueError(
                f"Invalid bn={bn} for D={d_dim}: requires D % bn == 0 and bn % 128 == 0"
            )
        n_groups = i_dim // g_sz
        shapes = (
            s((s_tiles, W4A8_TILE_ROWS, i_dim), jnp.int8),
            s((s_tiles, W4A8_TILE_ROWS), jnp.float32),
            s((s_tiles,), jnp.int32),
            s((e_loc, i_dim, d_dim), jnp.int4),
            s((e_loc, n_groups, d_dim), jnp.bfloat16),
        )
        fn = functools.partial(
            w4a8_moe_down_rw_pallas,
            group_size=g_sz,
            bk=bk,
            bn=bn,
            use_pallas=True,
        )
        return fn, shapes

    if kernel == "blockspec_far_splitk_v3":
        from models.inkling2_small.kernels.blockspec_paged_attention import (
            blockspec_far_splitk_pallas,
        )

        b = int(cand["batch_size"])
        q_pad = int(cand["q_pad"])
        num_splits = int(cand["num_splits"])
        max_p = int(cand.get("max_pages", BLOCKSPEC_V3_MAX_PAGES_291K))
        page_sz = int(cand.get("page_size", BLOCKSPEC_V3_PAGE_SIZE))
        num_p = min(b * max_p, 65_536)
        shapes = (
            s((b, KV_HEADS_PER_CHIP, q_pad, HEAD_DIM), jnp.bfloat16),
            s((num_p, KV_HEADS_PER_CHIP, page_sz, HEAD_DIM), jnp.int8),
            s((num_p, KV_HEADS_PER_CHIP, page_sz, HEAD_DIM), jnp.int8),
            s((num_p, KV_HEADS_PER_CHIP, 8, page_sz), jnp.bfloat16),
            s((num_p, KV_HEADS_PER_CHIP, 8, page_sz), jnp.bfloat16),
            s((b, max_p), jnp.int32),
            s((b,), jnp.int32),
        )
        fn = functools.partial(
            blockspec_far_splitk_pallas,
            num_splits=num_splits,
            use_pallas=True,
        )
        return fn, shapes

    raise KeyError(f"Unsupported kernel {kernel!r}")


def _is_host_libtpu_lock_error(exc: BaseException) -> bool:
    msg = str(exc)
    return "libtpu_lockfile" in msg or "libtpu multi-process lockfile" in msg


def prune_candidate_aot(
    kernel: str,
    cand: Mapping[str, Any],
    *,
    target: str = "v5p",
) -> AOTCandidateResult:
    """Run real Mosaic `v5p` AOT compile for one candidate and capture metrics or prune reason."""
    from harness.local_check import check_aot

    hbm_bytes, flops, roof_us = compute_candidate_roofline(kernel, cand)
    params = _extract_tunable_params(kernel, cand)
    variant_key = str(cand.get("variant_key", kernel))
    batch_bucket = int(cand["batch_bucket"])
    ctx_bucket = int(cand["ctx_bucket"])

    t0 = time.perf_counter()
    try:
        fn, shapes = build_aot_kernel_and_shapes(kernel, cand)
        aot = check_aot(fn, shapes, target=target)
        elapsed = time.perf_counter() - t0
        return AOTCandidateResult(
            kernel=kernel,
            variant_key=variant_key,
            batch_bucket=batch_bucket,
            ctx_bucket=ctx_bucket,
            params=params,
            valid=True,
            code_bytes=int(aot.generated_code_bytes),
            temp_bytes=int(aot.temp_bytes),
            argument_bytes=int(aot.argument_bytes),
            output_bytes=int(aot.output_bytes),
            roofline_us=roof_us,
            hbm_bytes=hbm_bytes,
            flops=flops,
            compile_sec=elapsed,
            error=None,
        )
    except Exception as exc:
        if _is_host_libtpu_lock_error(exc):
            raise RuntimeError(
                "libtpu multi-process lockfile is held by another local process; "
                "wait for the other JAX/pytest process to finish before running AOT pruning."
            ) from exc
        elapsed = time.perf_counter() - t0
        err_line = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
        return AOTCandidateResult(
            kernel=kernel,
            variant_key=variant_key,
            batch_bucket=batch_bucket,
            ctx_bucket=ctx_bucket,
            params=params,
            valid=False,
            code_bytes=None,
            temp_bytes=None,
            argument_bytes=None,
            output_bytes=None,
            roofline_us=roof_us,
            hbm_bytes=hbm_bytes,
            flops=flops,
            compile_sec=elapsed,
            error=err_line,
        )


def _atomic_write_json(payload: Mapping[str, Any], path: str | os.PathLike[str]) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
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


def format_params_compact(params: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def run_aot_pruning(
    kernels: Sequence[str] | None = None,
    *,
    target: str = "v5p",
    out_json: str | os.PathLike[str] | None = None,
    verbose: bool = True,
) -> list[AOTCandidateResult]:
    """Run $0 Mosaic `v5p` AOT pruning over all candidates in the selected search spaces."""
    selected = resolve_kernel_names(kernels)
    results: list[AOTCandidateResult] = []
    t_start = time.perf_counter()

    if verbose:
        total = count_search_candidates(selected)
        print(
            f"=== Stage 1: $0 Mosaic TPU {target} AOT Pruning "
            f"({len(selected)} kernel spaces, {total} total candidates) ==="
        )

    for kernel, cand in iter_search_candidates(selected):
        res = prune_candidate_aot(kernel, cand, target=target)
        results.append(res)
        if verbose:
            p_str = format_params_compact(res.params)
            if res.valid:
                print(
                    f"  [VALID ] {res.variant_key:<38s} B={res.batch_bucket:<4d} "
                    f"ctx={res.ctx_bucket:<7d} | {p_str:<38s} | "
                    f"code={res.code_bytes:>7d} B | temp={res.temp_bytes:>8d} B | "
                    f"roof={res.roofline_us:7.2f} us ({res.compile_sec:.2f}s)"
                )
            else:
                print(
                    f"  [PRUNED] {res.variant_key:<38s} B={res.batch_bucket:<4d} "
                    f"ctx={res.ctx_bucket:<7d} | {p_str:<38s} | {res.error}"
                )

    elapsed_total = time.perf_counter() - t_start
    valid_res = [r for r in results if r.valid]
    pruned_res = [r for r in results if not r.valid]

    valid_by_kernel: dict[str, int] = {k: 0 for k in selected}
    pruned_by_kernel: dict[str, int] = {k: 0 for k in selected}
    for r in results:
        if r.valid:
            valid_by_kernel[r.kernel] += 1
        else:
            pruned_by_kernel[r.kernel] += 1

    est_live_s = estimate_live_sweep_seconds(selected, valid_counts=valid_by_kernel)

    if verbose:
        print("\n=== $0 Mosaic AOT Pruning Summary ===")
        for k in selected:
            tot_k = valid_by_kernel[k] + pruned_by_kernel[k]
            print(
                f"  {k:<32s}: {valid_by_kernel[k]:3d}/{tot_k:<3d} VALID "
                f"({pruned_by_kernel[k]:2d} pruned)"
            )
        print(
            f"  TOTAL: {len(valid_res)}/{len(results)} VALID, {len(pruned_res)} PRUNED "
            f"(compiled in {elapsed_total:.1f}s @ $0 | est live v5p-8 sweep: "
            f"{est_live_s / 60.0:.1f} min)"
        )

    if out_json is not None:
        manifest = {
            "schema_version": 1,
            "target": target,
            "kernels": list(selected),
            "summary": {
                "total_candidates": len(results),
                "valid_candidates": len(valid_res),
                "pruned_candidates": len(pruned_res),
                "valid_by_kernel": valid_by_kernel,
                "pruned_by_kernel": pruned_by_kernel,
                "compile_wall_sec": round(elapsed_total, 2),
                "estimated_live_v5p8_sweep_sec": round(est_live_s, 1),
            },
            "valid": [r.to_dict() for r in valid_res],
            "pruned": [r.to_dict() for r in pruned_res],
        }
        dest = _atomic_write_json(manifest, out_json)
        if verbose:
            print(f"  Wrote pruned-candidates manifest -> {dest}")

    return results


# ---------------------------------------------------------------------------
# Stage 2: Live TPU v5p-8 Hardware Sweep (Parity Gate + Timing + XProf)
# ---------------------------------------------------------------------------
def _block_tree(tree: Any) -> None:
    import jax

    jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
        tree,
    )


def _verify_candidate_parity_live(kernel: str, cand: Mapping[str, Any]) -> tuple[bool, float]:
    """Verify numerical parity against exact pure-JAX reference on a compact live shape."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    tol = 3e-2

    if kernel == "moe_3bit_gate_up_situ":
        from models.inkling2_small.kernels.moe_3bit_gate_up_situ import (
            moe_3bit_gate_up_situ_pallas,
        )
        from models.inkling2_small.ref.moe_3bit_gate_up_situ import (
            get_inputs,
            moe_3bit_gate_up_situ_ref,
        )

        bn = int(cand["bn"])
        m = int(cand["m_bucket"])
        k_small = 1024
        n_small = max(bn, 512)
        inputs = get_inputs(num_slots=2, m=m, k=k_small, n=n_small, num_experts=4)
        got = jax.jit(functools.partial(moe_3bit_gate_up_situ_pallas, bn=bn))(*inputs)
        ref = moe_3bit_gate_up_situ_ref(*inputs)
        tol = 5e-2
    elif kernel == "moe_4bit_down_g32":
        from models.inkling2_small.kernels.compressed_weights import (
            moe_4bit_down_g32_pallas,
        )
        from models.inkling2_small.ref.compressed_weights import (
            get_moe_4bit_down_g32_inputs,
            moe_4bit_down_g32_ref,
        )

        bn = int(cand["bn"])
        m = int(cand["m_bucket"])
        inputs = get_moe_4bit_down_g32_inputs(num_slots=2, m=m, k=512, n=max(bn, 512), num_experts=4)
        got = jax.jit(functools.partial(moe_4bit_down_g32_pallas, bn=bn))(*inputs)
        ref = moe_4bit_down_g32_ref(*inputs)
        tol = 5e-2
    elif kernel == "dense_int8_linear":
        from models.inkling2_small.kernels.compressed_weights import (
            dense_int8_linear_pallas,
        )
        from models.inkling2_small.ref.compressed_weights import (
            dense_int8_linear_ref,
            get_dense_int8_linear_inputs,
        )

        bm, bn, bk = int(cand["bm"]), int(cand["bn"]), int(cand["bk"])
        inputs = get_dense_int8_linear_inputs(m=32, k=max(bk, 512), n=max(bn, 512))
        got = jax.jit(
            functools.partial(dense_int8_linear_pallas, bm=bm, bn=bn, bk=bk, out_dtype=jnp.bfloat16)
        )(*inputs)
        ref = dense_int8_linear_ref(*inputs, out_dtype=jnp.bfloat16)
        tol = 3e-2
    elif kernel == "block_attn_res":
        from models.inkling2_small.kernels.block_attn_res import block_attn_res_pallas
        from models.inkling2_small.ref.block_attn_res import (
            block_attn_res_ref,
            get_inputs,
        )

        bt = int(cand["bt"])
        inputs = get_inputs(num_tokens=32, n_stack=8, hidden_size=HIDDEN_SIZE)
        got = jax.jit(lambda st, l, q, a, w: block_attn_res_pallas(st, l, q, addend=a, norm_w=w, bt=bt))(
            *inputs
        )
        ref = block_attn_res_ref(inputs[0], inputs[1], inputs[2], addend=inputs[3], norm_w=inputs[4])
        tol = 2e-2
    elif kernel == "splitk_int8_attention":
        from models.inkling2_small.kernels.splitk_int8_attention import (
            global_splitk_paged_decode_int8_pallas,
        )
        from models.inkling2_small.ref.splitk_int8_attention import (
            get_inputs,
            global_splitk_paged_decode_int8_ref,
        )

        b = min(int(cand["batch_size"]), 4)
        s = int(cand["num_splits"])
        inputs = get_inputs(batch_size=b, max_pages=24, seed=11)
        got = jax.jit(functools.partial(global_splitk_paged_decode_int8_pallas, num_splits=s))(
            *inputs
        )
        ref = global_splitk_paged_decode_int8_ref(*inputs, num_splits=s)
        tol = 2e-2
    elif kernel == "kv_fwht_int4_attention":
        from models.inkling2_small.kernels.kv_fwht_int4_attention import (
            adaptive_near_int8_far_fwht_int4_decode_pallas,
            adaptive_near_int8_far_k8v4_decode_pallas,
        )
        from models.inkling2_small.ref.kv_fwht_int4_attention import (
            adaptive_near_int8_far_fwht_int4_decode_ref,
            adaptive_near_int8_far_k8v4_decode_ref,
            get_inputs,
            quantize_kv_int8,
            quantize_pack_kv_int4,
        )

        b = min(int(cand["batch_size"]), 4)
        s = int(cand["num_splits"])
        mode = str(cand["kv_mode"])
        if mode == "fwht_int4":
            inputs = get_inputs(batch_size=b, max_pages=24, seed=12)
            got = jax.jit(
                functools.partial(adaptive_near_int8_far_fwht_int4_decode_pallas, num_splits=s)
            )(*inputs)
            ref = adaptive_near_int8_far_fwht_int4_decode_ref(*inputs, num_splits=s)
        else:
            # Build compact K8V4 inputs matching signature
            rng = np.random.default_rng(13)
            max_p = 24
            num_p = b * max_p
            q = jnp.asarray(rng.normal(0, 0.5, (b, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
            r = jnp.asarray(rng.normal(0, 0.3, (b, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16)
            rp = jnp.asarray(rng.normal(0, 0.2, (D_REL, REL_EXTENT)), jnp.bfloat16)
            kb = jnp.asarray(rng.normal(0, 0.4, (num_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)), jnp.bfloat16)
            vb = jnp.asarray(rng.normal(0, 0.4, (num_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)), jnp.bfloat16)
            ki8, ksc, vi8, vsc = quantize_kv_int8(kb, vb)
            _, _, vi4, v4sc = quantize_pack_kv_int4(kb, vb, rotate_k=False, rotate_v=True)
            bt = jnp.asarray(rng.permutation(num_p).astype(np.int32).reshape(b, max_p), jnp.int32)
            sl = jnp.asarray(rng.integers(1500, max_p * PAGE_SIZE + 1, (b,)), jnp.int32)
            gate = jnp.asarray(rng.normal(0, 0.5, (b, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
            sinks = jnp.asarray(rng.normal(0, 1.0, (b, Q_HEADS_PER_CHIP)), jnp.float32)
            inputs = (q, r, rp, ki8, ksc, vi8, vsc, ki8, ksc, vi4, v4sc, bt, sl, gate, sinks)
            got = jax.jit(
                functools.partial(adaptive_near_int8_far_k8v4_decode_pallas, num_splits=s)
            )(*inputs)
            ref = adaptive_near_int8_far_k8v4_decode_ref(*inputs, num_splits=s)
        tol = 3e-2
    elif kernel == "shared_prefix_int8_attention":
        from models.inkling2_small.kernels.shared_prefix_int8_attention import (
            shared_prefix_paged_decode_int8_pallas,
        )
        from models.inkling2_small.ref.shared_prefix_int8_attention import (
            get_inputs,
            shared_prefix_paged_decode_int8_ref,
        )

        bt_val = int(cand["batch_tile"])
        inputs = get_inputs(batch_size=16, prefix_len=1536, max_suffix_pages=4, seed=14)
        got = jax.jit(
            functools.partial(
                shared_prefix_paged_decode_int8_pallas,
                is_local=False,
                apply_sink=True,
                batch_tile=bt_val,
            )
        )(*inputs)
        ref = shared_prefix_paged_decode_int8_ref(*inputs, is_local=False, apply_sink=True)
        tol = 2e-2
    elif kernel == "spec_verify_quant_attention":
        from models.inkling2_small.kernels.spec_verify_quant_attention import (
            adaptive_spec_verify_near_int8_far_fwht_int4_pallas,
            adaptive_spec_verify_near_int8_far_k8v4_pallas,
            global_spec_verify_int8_pallas,
        )
        from models.inkling2_small.ref.spec_verify_quant_attention import (
            adaptive_spec_verify_near_int8_far_fwht_int4_ref,
            adaptive_spec_verify_near_int8_far_k8v4_ref,
            get_global_int8_inputs,
            get_inputs,
            global_spec_verify_int8_ref,
            quantize_kv_int8,
            quantize_pack_kv_int4,
        )

        qg = int(cand["q_group"])
        s = int(cand["num_splits"])
        mode = str(cand["kv_mode"])
        if mode == "int8":
            inputs = get_global_int8_inputs(batch_size=1, q_group=qg, max_pages=24, seed=15)
            got = jax.jit(functools.partial(global_spec_verify_int8_pallas, num_splits=s))(*inputs)
            ref = global_spec_verify_int8_ref(*inputs, num_splits=s)
        elif mode == "fwht_int4":
            inputs = get_inputs(batch_size=1, q_group=qg, max_pages=24, seed=16)
            got = jax.jit(
                functools.partial(
                    adaptive_spec_verify_near_int8_far_fwht_int4_pallas, num_splits=s
                )
            )(*inputs)
            ref = adaptive_spec_verify_near_int8_far_fwht_int4_ref(*inputs, num_splits=s)
        else:
            rng = np.random.default_rng(17)
            max_p = 24
            q = jnp.asarray(rng.normal(0, 0.5, (1, qg, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
            r = jnp.asarray(rng.normal(0, 0.3, (1, qg, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16)
            rp = jnp.asarray(rng.normal(0, 0.2, (D_REL, REL_EXTENT)), jnp.bfloat16)
            kb = jnp.asarray(rng.normal(0, 0.4, (max_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)), jnp.bfloat16)
            vb = jnp.asarray(rng.normal(0, 0.4, (max_p, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)), jnp.bfloat16)
            ki8, ksc, vi8, vsc = quantize_kv_int8(kb, vb)
            _, _, vi4, v4sc = quantize_pack_kv_int4(kb, vb, rotate_k=False, rotate_v=True)
            bt = jnp.asarray(rng.permutation(max_p).astype(np.int32).reshape(1, max_p), jnp.int32)
            sl = jnp.asarray([2500], jnp.int32)
            gate = jnp.asarray(rng.normal(0, 0.5, (1, qg, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
            sinks = jnp.asarray(rng.normal(0, 1.0, (1, qg, Q_HEADS_PER_CHIP)), jnp.float32)
            inputs = (q, r, rp, ki8, ksc, vi8, vsc, ki8, ksc, vi4, v4sc, bt, sl, gate, sinks)
            got = jax.jit(
                functools.partial(adaptive_spec_verify_near_int8_far_k8v4_pallas, num_splits=s)
            )(*inputs)
            ref = adaptive_spec_verify_near_int8_far_k8v4_ref(*inputs, num_splits=s)
        tol = 3e-2
    elif kernel == "chunked_prefill_int8_attention":
        from models.inkling2_small.kernels.chunked_prefill_int8_attention import (
            rel_chunked_prefill_int8_pallas,
        )
        from models.inkling2_small.ref.chunked_prefill_int8_attention import (
            get_inputs,
            rel_chunked_prefill_int8_ref,
        )

        is_local = bool(cand["is_local"])
        inputs = get_inputs(batch_size=1, chunk_len=256, prefix_len=1150, max_pages=16, seed=18)
        got = jax.jit(functools.partial(rel_chunked_prefill_int8_pallas, is_local=is_local))(*inputs)
        ref = rel_chunked_prefill_int8_ref(*inputs, is_local=is_local)
        tol = 2e-2
    elif kernel == "dspark_attention":
        from models.inkling2_small.kernels.dspark_attention import (
            dspark_block_decode_pallas,
        )
        from models.inkling2_small.ref.dspark_attention import (
            dspark_block_decode_ref,
            get_global_inputs,
            get_inputs,
        )

        is_local = bool(cand["is_local"])
        if is_local:
            rp = int(cand["ring_pages"])
            inputs = get_inputs(batch_size=2, ring_pages=rp, seed=19)
            got = jax.jit(
                functools.partial(dspark_block_decode_pallas, is_local=True, ring_pages=rp)
            )(*inputs)
            ref = dspark_block_decode_ref(*inputs, is_local=True, ring_pages=rp)
        else:
            s = int(cand["num_splits"])
            inputs = get_global_inputs(batch_size=2, max_pages=24, seed=20)
            got = jax.jit(
                functools.partial(dspark_block_decode_pallas, is_local=False, num_splits=s)
            )(*inputs)
            ref = dspark_block_decode_ref(*inputs, is_local=False)
        tol = 2e-2
    elif kernel == "w4a8_moe_gate_up_situ":
        from models.inkling2_small.kernels.moe_w4a8_int4 import (
            dynamic_quantize_activations_i8,
            quantize_w4a8_jax,
            w4a8_moe_gate_up_situ_pallas,
            w4a8_moe_gate_up_situ_ref,
        )

        rng = np.random.default_rng(21)
        s_small, e_small = 2, 4
        bk, bn = int(cand["bk"]), int(cand["bn"])
        g_sz = int(cand.get("group_size", W4A8_GROUP_SIZE))
        x_f = jnp.asarray(rng.normal(0, 0.5, (s_small, W4A8_TILE_ROWS, HIDDEN_SIZE)), jnp.bfloat16)
        x_i8, x_sc = dynamic_quantize_activations_i8(x_f)
        wg_f = jnp.asarray(
            rng.normal(0, 0.05, (e_small, HIDDEN_SIZE, INTERMEDIATE_SIZE)), jnp.bfloat16
        )
        wu_f = jnp.asarray(
            rng.normal(0, 0.05, (e_small, HIDDEN_SIZE, INTERMEDIATE_SIZE)), jnp.bfloat16
        )
        wg_i4, wg_sc = quantize_w4a8_jax(wg_f, group_size=g_sz)
        wu_i4, wu_sc = quantize_w4a8_jax(wu_f, group_size=g_sz)
        exp_ids = jnp.array([0, 2], dtype=jnp.int32)
        got = jax.jit(
            functools.partial(w4a8_moe_gate_up_situ_pallas, group_size=g_sz, bk=bk, bn=bn)
        )(x_i8, x_sc, exp_ids, wg_i4, wg_sc, wu_i4, wu_sc)
        ref = w4a8_moe_gate_up_situ_ref(
            x_i8, x_sc, exp_ids, wg_i4, wg_sc, wu_i4, wu_sc, group_size=g_sz
        )
        tol = 5e-2
    elif kernel == "w4a8_moe_down_rw":
        from models.inkling2_small.kernels.moe_w4a8_int4 import (
            dynamic_quantize_activations_i8,
            quantize_w4a8_jax,
            w4a8_moe_down_rw_pallas,
            w4a8_moe_down_rw_ref,
        )

        rng = np.random.default_rng(22)
        s_small, e_small = 2, 4
        bk, bn = int(cand["bk"]), int(cand["bn"])
        g_sz = int(cand.get("group_size", W4A8_GROUP_SIZE))
        h_f = jnp.asarray(
            rng.normal(0, 0.5, (s_small, W4A8_TILE_ROWS, INTERMEDIATE_SIZE)), jnp.bfloat16
        )
        h_i8, h_sc = dynamic_quantize_activations_i8(h_f)
        h_sc_rw = h_sc * jnp.float32(0.25)
        wd_f = jnp.asarray(
            rng.normal(0, 0.05, (e_small, INTERMEDIATE_SIZE, HIDDEN_SIZE)), jnp.bfloat16
        )
        wd_i4, wd_sc = quantize_w4a8_jax(wd_f, group_size=g_sz)
        exp_ids = jnp.array([1, 3], dtype=jnp.int32)
        got = jax.jit(
            functools.partial(w4a8_moe_down_rw_pallas, group_size=g_sz, bk=bk, bn=bn)
        )(h_i8, h_sc_rw, exp_ids, wd_i4, wd_sc)
        ref = w4a8_moe_down_rw_ref(h_i8, h_sc_rw, exp_ids, wd_i4, wd_sc, group_size=g_sz)
        tol = 5e-2
    elif kernel == "blockspec_far_splitk_v3":
        from models.inkling2_small.kernels.blockspec_paged_attention import (
            LOG2E,
            _far_splitk_ref,
            blockspec_far_splitk_pallas,
            quantize_kv_tokens,
        )

        rng = np.random.default_rng(23)
        b_small = min(int(cand["batch_size"]), 4)
        s = int(cand["num_splits"])
        q_pad = int(cand["q_pad"])
        page_sz = int(cand.get("page_size", BLOCKSPEC_V3_PAGE_SIZE))
        max_p_small = 16
        num_p_small = b_small * max_p_small
        scale_val = 1.0 / (HEAD_DIM**0.5)
        q_pad_arr = jnp.asarray(
            rng.normal(0, 0.4, (b_small, KV_HEADS_PER_CHIP, q_pad, HEAD_DIM)), jnp.bfloat16
        )
        k_raw = jnp.asarray(
            rng.normal(0, 0.4, (num_p_small, page_sz, KV_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
        )
        v_raw = jnp.asarray(
            rng.normal(0, 0.4, (num_p_small, page_sz, KV_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
        )
        kq, ksc_1d, vq, vsc_1d = quantize_kv_tokens(k_raw, v_raw, dtype=jnp.int8)
        k_pages = jnp.transpose(kq, (0, 2, 1, 3))
        v_pages = jnp.transpose(vq, (0, 2, 1, 3))
        k_scales = jnp.zeros((num_p_small, KV_HEADS_PER_CHIP, 8, page_sz), dtype=jnp.bfloat16).at[
            :, :, 0, :
        ].set(jnp.transpose(ksc_1d, (0, 2, 1)))
        v_scales = jnp.zeros((num_p_small, KV_HEADS_PER_CHIP, 8, page_sz), dtype=jnp.bfloat16).at[
            :, :, 0, :
        ].set(jnp.transpose(vsc_1d, (0, 2, 1)))
        bt = jnp.arange(num_p_small, dtype=jnp.int32).reshape(b_small, max_p_small)
        nfar = jnp.full((b_small,), max_p_small, dtype=jnp.int32)

        def _merge_splitk(acc_s, m_s, l_s):
            mf = jnp.max(m_s, axis=1)
            ws = jnp.exp2((m_s - mf[:, None, :, :]) * LOG2E)
            lf = jnp.sum(l_s * ws, axis=1)
            af = jnp.sum(acc_s * ws[..., None], axis=1)
            return af / jnp.maximum(lf[..., None], 1e-12)

        got_parts = jax.jit(
            functools.partial(blockspec_far_splitk_pallas, num_splits=s, scale=scale_val)
        )(q_pad_arr, k_pages, v_pages, k_scales, v_scales, bt, nfar)
        ref_parts = _far_splitk_ref(
            q_pad_arr, k_pages, v_pages, k_scales, v_scales, bt, nfar, num_splits=s, scale=scale_val
        )
        got = _merge_splitk(*got_parts)
        ref = _merge_splitk(*ref_parts)
        tol = 2e-2
    else:
        raise KeyError(f"Unknown kernel {kernel!r}")

    _block_tree(got)
    got_leaves = jax.tree_util.tree_leaves(got)
    ref_leaves = jax.tree_util.tree_leaves(ref)
    max_abs = 0.0
    for g_leaf, r_leaf in zip(got_leaves, ref_leaves):
        g_np = np.asarray(g_leaf, dtype=np.float32)
        r_np = np.asarray(r_leaf, dtype=np.float32)
        if not np.all(np.isfinite(g_np)):
            return False, float("inf")
        if g_np.size:
            max_abs = max(max_abs, float(np.max(np.abs(g_np - r_np))))
    return (max_abs < tol), max_abs


def _materialize_live_inputs(
    kernel: str,
    cand: Mapping[str, Any],
    cache: dict[tuple[Any, ...], tuple[Any, ...]],
) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """Build real device tensors matching the exact 291K AOT shapes, cached per shape key."""
    import jax
    import jax.numpy as jnp

    fn, shapes = build_aot_kernel_and_shapes(kernel, cand)
    if jax.default_backend() != "tpu" and kernel in (
        "w4a8_moe_gate_up_situ",
        "w4a8_moe_down_rw",
        "blockspec_far_splitk_v3",
    ):
        fn = functools.partial(fn, use_pallas=False)

    shape_key = (
        kernel,
        cand.get("variant_key"),
        tuple((tuple(sh.shape), str(sh.dtype)) for sh in shapes),
    )
    if shape_key in cache:
        return fn, cache[shape_key]

    # Track pool capacities for in-bounds page-table generation (near vs far pools)
    pool_4d_sizes = [sh.shape[0] for sh in shapes if len(sh.shape) == 4]
    bt_2d_seen = 0

    key = jax.random.PRNGKey(2026)
    arrays: list[Any] = []
    for idx, sh in enumerate(shapes):
        key, sub = jax.random.split(key)
        dt = sh.dtype
        if dt == jnp.bfloat16:
            arr = jax.random.normal(sub, sh.shape, dtype=jnp.float32).astype(jnp.bfloat16) * jnp.bfloat16(0.2)
        elif dt == jnp.float32:
            arr = jnp.full(sh.shape, 0.05, dtype=jnp.float32)
        elif dt == jnp.int8:
            arr = jax.random.randint(sub, sh.shape, -64, 64, dtype=jnp.int8)
        elif dt == jnp.int4:
            arr = jax.random.randint(sub, sh.shape, -7, 8, dtype=jnp.int8).astype(jnp.int4)
        elif dt == jnp.uint32:
            arr = jax.random.randint(sub, sh.shape, 0, 1 << 30, dtype=jnp.uint32)
        elif dt == jnp.int32:
            # Realistic valid indices / sequence lengths / page tables
            if sh.shape == ():
                arr = jnp.asarray(PREFIX_262K, dtype=jnp.int32)
            elif kernel in (
                "moe_3bit_gate_up_situ",
                "moe_4bit_down_g32",
                "w4a8_moe_gate_up_situ",
                "w4a8_moe_down_rw",
            ):
                arr = jnp.arange(sh.shape[0], dtype=jnp.int32) % EXPERTS_PER_CHIP
            elif len(sh.shape) == 2:
                # Page table (B, cols) -> valid physical pages within matching pool
                b_rows, cols = sh.shape
                if kernel == "shared_prefix_int8_attention":
                    pre_pages = PREFIX_262K // PAGE_SIZE
                    max_pool = pool_4d_sizes[0] if pool_4d_sizes else (pre_pages + b_rows * cols)
                    arr = (
                        pre_pages + jnp.arange(b_rows * cols, dtype=jnp.int32).reshape(b_rows, cols)
                    ) % max_pool
                elif kernel == "blockspec_far_splitk_v3":
                    pool_lim = shapes[1].shape[0]
                    arr = (jnp.arange(b_rows * cols, dtype=jnp.int32).reshape(b_rows, cols)) % max(
                        1, pool_lim
                    )
                elif kernel in ("kv_fwht_int4_attention", "spec_verify_quant_attention") and len(pool_4d_sizes) >= 4:
                    # First 2D block_table indexes near pool (pool_4d_sizes[0]); second indexes far pool (pool_4d_sizes[2])
                    pool_lim = pool_4d_sizes[0] if bt_2d_seen == 0 else pool_4d_sizes[2]
                    arr = (jnp.arange(b_rows * cols, dtype=jnp.int32).reshape(b_rows, cols)) % max(
                        1, pool_lim
                    )
                else:
                    pool_lim = pool_4d_sizes[0] if pool_4d_sizes else (b_rows * cols)
                    arr = (jnp.arange(b_rows * cols, dtype=jnp.int32).reshape(b_rows, cols)) % max(
                        1, pool_lim
                    )
                bt_2d_seen += 1
            elif kernel == "shared_prefix_int8_attention" and sh.shape[0] == PREFIX_262K // PAGE_SIZE:
                arr = jnp.arange(sh.shape[0], dtype=jnp.int32)
            elif kernel == "chunked_prefill_int8_attention":
                arr = jnp.full(
                    sh.shape, max(0, CTX_291K_ALIGNED - int(cand["chunk_size"])), dtype=jnp.int32
                )
            elif kernel == "dspark_attention":
                arr = jnp.full(sh.shape, CTX_291K_ALIGNED - DSPARK_BLOCK_SIZE, dtype=jnp.int32)
            elif kernel == "blockspec_far_splitk_v3":
                max_p_val = int(cand.get("max_pages", BLOCKSPEC_V3_MAX_PAGES_291K))
                arr = jnp.full(sh.shape, max(1, max_p_val - 2), dtype=jnp.int32)
            else:
                ctx_val = int(cand.get("ctx_len", PREFIX_262K + SUFFIX_4K))
                arr = jnp.full(sh.shape, ctx_val, dtype=jnp.int32)
        else:
            arr = jnp.zeros(sh.shape, dtype=dt)
        arrays.append(arr)

    args = tuple(arrays)
    _block_tree(args)
    cache[shape_key] = args
    return fn, args


def run_live_sweep(
    kernels: Sequence[str] | None = None,
    *,
    pruned_manifest: str | os.PathLike[str] | None = None,
    out_table: str | os.PathLike[str] = DEFAULT_TUNED_TABLE_PATH,
    warmup: int = 5,
    iters: int = 50,
    xprof_dir: str | None = None,
    allow_cpu: bool = False,
) -> int:
    """Stage 2: Run live TPU v5p-8 sweep over AOT-valid candidates + parity + XProf."""
    import jax
    import numpy as np

    backend = jax.default_backend()
    if backend != "tpu" and not allow_cpu:
        print(
            "No live TPU attached (backend=cpu). Run --dry-run-aot for $0 Mosaic v5p pruning, "
            "or pass --allow-cpu for a CPU smoke run."
        )
        return 1

    selected = resolve_kernel_names(kernels)
    valid_specs: list[tuple[str, dict[str, Any]]] = []

    if pruned_manifest is not None:
        raw = json.loads(Path(pruned_manifest).read_text(encoding="utf-8"))
        valid_lookup = {
            (
                r["kernel"],
                r["variant_key"],
                int(r["batch_bucket"]),
                int(r["ctx_bucket"]),
                json.dumps(r["params"], sort_keys=True),
            )
            for r in raw.get("valid", [])
        }
        for k, cand in iter_search_candidates(selected):
            key = (
                k,
                str(cand.get("variant_key", k)),
                int(cand["batch_bucket"]),
                int(cand["ctx_bucket"]),
                json.dumps(_extract_tunable_params(k, cand), sort_keys=True),
            )
            if key in valid_lookup:
                valid_specs.append((k, cand))
        print(
            f"=== Stage 2: Live TPU v5p-8 Sweep (loaded {len(valid_specs)} AOT-valid candidates "
            f"from {pruned_manifest}) ==="
        )
    else:
        print("=== Stage 2: Running inline AOT filter before live TPU v5p-8 sweep ===")
        aot_results = run_aot_pruning(selected, target="v5p", verbose=True)
        for (k, cand), aot_res in zip(iter_search_candidates(selected), aot_results):
            if aot_res.valid:
                valid_specs.append((k, cand))

    if not valid_specs:
        print("No valid candidates to benchmark.")
        return 1

    input_cache: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    live_results: list[tuple[LiveCandidateResult, Callable[..., Any], tuple[Any, ...]]] = []

    for k, cand in valid_specs:
        params = _extract_tunable_params(k, cand)
        vkey = str(cand.get("variant_key", k))
        hbm_bytes, flops, roof_us = compute_candidate_roofline(k, cand)

        # 1. Numerical parity gate BEFORE timing
        parity_ok, max_abs = _verify_candidate_parity_live(k, cand)
        if not parity_ok:
            print(
                f"  [PARITY FAIL] {vkey} ({format_params_compact(params)}) | "
                f"max_abs={max_abs:.3e} — skipping timing!"
            )
            continue

        # 2. Warmup + timed iterations on full 291K TPU v5p workload
        fn, args = _materialize_live_inputs(k, cand, input_cache)
        jitted = jax.jit(fn)
        for _ in range(warmup):
            _block_tree(jitted(*args))

        times_us = np.empty(iters, dtype=np.float64)
        for i in range(iters):
            t0 = time.perf_counter()
            out = jitted(*args)
            _block_tree(out)
            times_us[i] = (time.perf_counter() - t0) * 1e6

        med_us = float(np.median(times_us))
        p95_us = float(np.percentile(times_us, 95))
        achieved_gb_s = (hbm_bytes / (med_us * 1e-6)) / 1e9 if med_us > 0 else 0.0
        roof_pct = (achieved_gb_s / V5P_HBM_GB_S_PER_CHIP) * 100.0
        res = LiveCandidateResult(
            kernel=k,
            variant_key=vkey,
            batch_bucket=int(cand["batch_bucket"]),
            ctx_bucket=int(cand["ctx_bucket"]),
            params=params,
            parity_max_abs=max_abs,
            parity_passed=True,
            median_us=med_us,
            p95_us=p95_us,
            achieved_gb_s=achieved_gb_s,
            roofline_us=roof_us,
            roofline_pct=roof_pct,
            hbm_bytes=hbm_bytes,
            flops=flops,
        )
        live_results.append((res, jitted, args))
        print(
            f"  [LIVE] {vkey:<36s} B={res.batch_bucket:<4d} | {format_params_compact(params):<34s} | "
            f"parity={max_abs:.2e} | med={med_us:8.2f} us | p95={p95_us:8.2f} us | "
            f"{achieved_gb_s:7.1f} GB/s ({roof_pct:5.1f}% of 2765 GB/s)"
        )

    # Group by (variant_key, batch_bucket, ctx_bucket) to pick winners + XProf top-2
    buckets: dict[
        tuple[str, int, int], list[tuple[LiveCandidateResult, Callable[..., Any], tuple[Any, ...]]]
    ] = {}
    for item in live_results:
        r = item[0]
        bkey = (r.variant_key, r.batch_bucket, r.ctx_bucket)
        buckets.setdefault(bkey, []).append(item)

    winners: list[TunedKernelEntry] = []
    print("\n=== Stage 2 Winners (Fastest Measured TPU v5p-8 Configs) ===")
    for (vkey, b_buck, c_buck), items in sorted(buckets.items()):
        ranked = sorted(items, key=lambda it: it[0].median_us)
        best = ranked[0][0]
        entry = TunedKernelEntry(
            kernel=vkey,
            tpu_version="v5p",
            batch_bucket=b_buck,
            ctx_bucket=c_buck,
            params=dict(best.params),
            median_us=best.median_us,
            p95_us=best.p95_us,
            achieved_gb_s=best.achieved_gb_s,
            roofline_pct=best.roofline_pct,
            source="v5p_measured",
        )
        winners.append(entry)
        print(
            f"  WINNER {vkey:<36s} (B={b_buck}, ctx={c_buck}) -> {format_params_compact(best.params)} | "
            f"med={best.median_us:.2f} us | {best.achieved_gb_s:.1f} GB/s ({best.roofline_pct:.1f}%)"
        )

        # Capture XProf traces for top-2 winners in each bucket when --xprof-dir is set
        if xprof_dir:
            for rank_idx, (cand_res, jitted_fn, cand_args) in enumerate(ranked[:2], start=1):
                safe_name = (
                    f"{vkey.replace(':', '_')}_B{b_buck}_rank{rank_idx}_"
                    f"{'_'.join(f'{pk}{pv}' for pk, pv in cand_res.params.items())}"
                )
                trace_path = os.path.join(xprof_dir, safe_name)
                os.makedirs(trace_path, exist_ok=True)
                with jax.profiler.trace(trace_path):
                    for _ in range(min(5, iters)):
                        _block_tree(jitted_fn(*cand_args))

    dest = save_tuned_table(
        winners,
        out_table,
        metadata={
            "backend": backend,
            "num_devices": len(jax.devices()),
            "warmup": warmup,
            "iters": iters,
            "xprof_dir": xprof_dir,
        },
    )
    print(f"\n  Saved {len(winners)} winning tuned configs -> {dest}")
    return 0


# ---------------------------------------------------------------------------
# Stage 3: Isolated Subprocess 4-Chip `LIBTPU_INIT_ARGS` Compiler Flag Sweep
# ---------------------------------------------------------------------------
def _run_xla_worker(
    *,
    preset: str,
    batch_size: int,
    ctx_len: int,
    warmup: int,
    iters: int,
    single_chip: bool,
    allow_cpu: bool,
) -> int:
    """Internal subprocess worker executed with `LIBTPU_INIT_ARGS` already set in env."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from models.inkling2_small.decoder_layer import (
        expected_active_experts_per_chip,
        inkling2_decode_layer_pallas,
        make_random_layer_state,
        make_random_layer_weights,
    )

    backend = jax.default_backend()
    devices = jax.devices()
    if backend != "tpu" and not allow_cpu:
        payload = XLAPresetResult(
            preset=preset,
            flags=os.environ.get("LIBTPU_INIT_ARGS", ""),
            backend=backend,
            num_devices=len(devices),
            local_median_us=0.0,
            global_median_us=0.0,
            projected_48l_ms=0.0,
            tok_per_s_user=0.0,
            agg_tok_per_s=0.0,
            ok=False,
            error="No live TPU attached (backend=cpu)",
        )
        print(_XLA_WORKER_MARKER + json.dumps(payload.to_dict()))
        return 1

    slots = max(1, min(int(round(expected_active_experts_per_chip(batch_size))), EXPERTS_PER_CHIP))
    use_4chip = (not single_chip) and (backend == "tpu") and (len(devices) >= V5P_NUM_CHIPS)
    n_stack = 4
    max_pages = max(1, (ctx_len + PAGE_SIZE - 1) // PAGE_SIZE)
    seq_lens = [ctx_len] * batch_size

    med_by_kind: dict[str, float] = {}
    for kind, layer_idx, is_local in [("local", 1, True), ("global", 5, False)]:
        rng = np.random.default_rng(5000 + layer_idx)
        stack = jnp.asarray(rng.normal(0.0, 0.5, (n_stack, batch_size, HIDDEN_SIZE)), jnp.bfloat16)
        last = jnp.asarray(rng.normal(0.0, 0.5, (batch_size, HIDDEN_SIZE)), jnp.bfloat16)
        weights = make_random_layer_weights(
            hidden_size=HIDDEN_SIZE,
            intermediate_size=INTERMEDIATE_SIZE,
            h_q=Q_HEADS_PER_CHIP,
            h_kv=KV_HEADS_PER_CHIP,
            e_total=N_ROUTED_EXPERTS,
            e_local=EXPERTS_PER_CHIP,
            is_local=is_local,
            seed=6000 + layer_idx,
        )
        state = make_random_layer_state(
            seq_lens,
            hidden_size=HIDDEN_SIZE,
            h_kv=KV_HEADS_PER_CHIP,
            max_pages=max_pages,
            seed=7000 + layer_idx,
        )

        if use_4chip:
            from jax.sharding import Mesh, PartitionSpec as P

            mesh = Mesh(np.asarray(devices[:V5P_NUM_CHIPS]), ("tp",))

            def _sharded_step(s_, l_, w_, st_, _li=layer_idx, _loc=is_local):
                return inkling2_decode_layer_pallas(
                    s_,
                    l_,
                    w_,
                    st_,
                    layer_idx=_li,
                    is_local=_loc,
                    ep_rank=jax.lax.axis_index("tp"),
                    moe_num_slots=slots,
                    collective_fn=lambda t: jax.lax.psum(t, axis_name="tp"),
                )

            fn = jax.shard_map(
                _sharded_step,
                mesh=mesh,
                in_specs=(P(), P(), P(), P()),
                out_specs=(P(), P(), P()),
                check_vma=False,
            )
        else:
            fn = functools.partial(
                inkling2_decode_layer_pallas,
                layer_idx=layer_idx,
                is_local=is_local,
                ep_rank=0,
                moe_num_slots=slots,
            )

        jitted = jax.jit(fn)
        for _ in range(warmup):
            _block_tree(jitted(stack, last, weights, state))

        times = np.empty(iters, dtype=np.float64)
        for i in range(iters):
            t0 = time.perf_counter()
            out = jitted(stack, last, weights, state)
            _block_tree(out)
            times[i] = (time.perf_counter() - t0) * 1e6
        med_by_kind[kind] = float(np.median(times))

    n_global = len(GLOBAL_LAYER_IDS)
    n_local = NUM_LAYERS - n_global
    step_ms = (n_local * med_by_kind["local"] + n_global * med_by_kind["global"]) / 1000.0
    tok_user = 1000.0 / step_ms if step_ms > 0 else 0.0
    payload = XLAPresetResult(
        preset=preset,
        flags=os.environ.get("LIBTPU_INIT_ARGS", ""),
        backend=backend,
        num_devices=len(devices),
        local_median_us=med_by_kind["local"],
        global_median_us=med_by_kind["global"],
        projected_48l_ms=step_ms,
        tok_per_s_user=tok_user,
        agg_tok_per_s=tok_user * batch_size,
        ok=True,
        error=None,
    )
    print(_XLA_WORKER_MARKER + json.dumps(payload.to_dict()))
    return 0


def run_xla_flag_sweep(
    *,
    presets: Sequence[str] | None = None,
    batch_size: int = 16,
    ctx_len: int = 4096,
    warmup: int = 5,
    iters: int = 50,
    single_chip: bool = False,
    allow_cpu: bool = False,
    out_xla_json: str | os.PathLike[str] | None = None,
) -> int:
    """Stage 3: Sweep `XLA_FLAG_PRESETS` in isolated subprocesses and pick fastest flags."""
    preset_names = tuple(presets) if presets else tuple(XLA_FLAG_PRESETS.keys())
    for name in preset_names:
        if name not in XLA_FLAG_PRESETS:
            raise KeyError(
                f"Unknown XLA flag preset {name!r}; choose from {sorted(XLA_FLAG_PRESETS)}"
            )

    print(
        f"=== Stage 3: Isolated Subprocess 4-Chip TPU v5p-8 LIBTPU_INIT_ARGS Sweep "
        f"({len(preset_names)} presets, B={batch_size}, ctx={ctx_len}) ==="
    )
    results: list[XLAPresetResult] = []
    script_path = str(Path(__file__).resolve())

    for name in preset_names:
        flags = XLA_FLAG_PRESETS[name]
        env = os.environ.copy()
        if flags:
            env["LIBTPU_INIT_ARGS"] = flags
        else:
            env.pop("LIBTPU_INIT_ARGS", None)

        cmd = [
            sys.executable,
            script_path,
            "--_xla-worker",
            "--_xla-preset",
            name,
            "--batch-size",
            str(batch_size),
            "--ctx-len",
            str(ctx_len),
            "--warmup",
            str(warmup),
            "--iters",
            str(iters),
        ]
        if single_chip:
            cmd.append("--single-chip")
        if allow_cpu:
            cmd.append("--allow-cpu")

        print(f"  Running preset={name:<22s} | LIBTPU_INIT_ARGS={flags or '<default>'}")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)

        parsed: XLAPresetResult | None = None
        for line in proc.stdout.splitlines():
            if line.startswith(_XLA_WORKER_MARKER):
                raw = json.loads(line[len(_XLA_WORKER_MARKER) :])
                parsed = XLAPresetResult(**raw)
                break

        if parsed is None:
            err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["unknown error"]
            parsed = XLAPresetResult(
                preset=name,
                flags=flags,
                backend="unknown",
                num_devices=0,
                local_median_us=0.0,
                global_median_us=0.0,
                projected_48l_ms=0.0,
                tok_per_s_user=0.0,
                agg_tok_per_s=0.0,
                ok=False,
                error=f"exit={proc.returncode}: {err_tail[0]}",
            )
        results.append(parsed)
        if parsed.ok:
            print(
                f"    -> local={parsed.local_median_us:7.2f} us | "
                f"global={parsed.global_median_us:7.2f} us | "
                f"48L={parsed.projected_48l_ms:6.2f} ms "
                f"({parsed.tok_per_s_user:5.1f} tok/s/user, {parsed.agg_tok_per_s:6.1f} agg)"
            )
        else:
            print(f"    -> FAILED: {parsed.error}")

    ok_results = [r for r in results if r.ok]
    if not ok_results:
        print("\n  No XLA flag presets succeeded (attach a live v5p-8 VM or pass --allow-cpu).")
        return 1

    ranked = sorted(ok_results, key=lambda r: r.projected_48l_ms)
    base = next((r for r in ok_results if r.preset == "baseline"), ranked[0])
    winner = ranked[0]

    print("\n=== Stage 3 Ranking (Fastest 4-Chip TPU v5p-8 LIBTPU_INIT_ARGS) ===")
    for rank, r in enumerate(ranked, start=1):
        speedup = (base.projected_48l_ms / r.projected_48l_ms) if r.projected_48l_ms > 0 else 1.0
        print(
            f"  #{rank} {r.preset:<22s} | 48L={r.projected_48l_ms:6.2f} ms | "
            f"{speedup:5.3f}x vs baseline | {r.tok_per_s_user:5.1f} tok/s/user"
        )
    print(f"\n  WINNING PRESET: {winner.preset}")
    print(f'  export LIBTPU_INIT_ARGS="{winner.flags}"')

    if out_xla_json is not None:
        _atomic_write_json(
            {
                "schema_version": 1,
                "winner": winner.to_dict(),
                "results": [r.to_dict() for r in results],
            },
            out_xla_json,
        )
        print(f"  Wrote XLA flag sweep results -> {out_xla_json}")
    return 0


# ---------------------------------------------------------------------------
# Inspection: `--list-spaces` ($0 local)
# ---------------------------------------------------------------------------
def print_search_spaces(kernels: Sequence[str] | None = None) -> int:
    selected = resolve_kernel_names(kernels)
    total_cands = count_search_candidates(selected)
    est_stage2_s = estimate_live_sweep_seconds(selected)
    est_stage3_s = len(XLA_FLAG_PRESETS) * 20.0  # ~20s per isolated subprocess compile + 50 iters

    print(
        f"=== Inkling 2 Small TPU v5p-8 Autotuning Search Spaces "
        f"({len(selected)} kernels, {total_cands} candidates) ==="
    )
    for k in selected:
        space = SEARCH_SPACES[k]
        axes_str = ", ".join(f"{ax}={list(vals)}" for ax, vals in space["axes"].items())
        n_cands = len(space["candidates"])
        est_k_s = estimate_live_sweep_seconds([k])
        print(f"  {k:<32s} | {n_cands:3d} cands | ~{est_k_s:5.1f}s live | {axes_str}")
        print(f"      {space['description']}")

    print(f"\n=== Stage 3: 4-Chip TPU v5p-8 XLA Flag Presets ({len(XLA_FLAG_PRESETS)} presets) ===")
    for name, flags in XLA_FLAG_PRESETS.items():
        desc = XLA_FLAG_PRESET_DESCRIPTIONS.get(name, "")
        print(f"  {name:<22s} | {flags or '<default XLA>'}")
        if desc:
            print(f"      {desc}")

    print("\n=== Estimated Live TPU v5p-8 Sweep Runtime (after $0 AOT pruning) ===")
    print(
        f"  Stage 2 (all {total_cands} candidates + parity + top-2 XProf): "
        f"~{est_stage2_s / 60.0:.1f} min ({est_stage2_s:.0f}s)"
    )
    print(
        f"  Stage 3 ({len(XLA_FLAG_PRESETS)} isolated 4-chip LIBTPU_INIT_ARGS presets): "
        f"~{est_stage3_s / 60.0:.1f} min ({est_stage3_s:.0f}s)"
    )
    print(
        f"  Combined End-to-End Hardware Sweep: "
        f"~{(est_stage2_s + est_stage3_s) / 60.0:.1f} min"
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "TPU v5p-8 hardware hyperparameter autotuner & XLA compiler flag sweeper "
            "for Inkling 2 Small ($0 Mosaic AOT pruning -> live v5p-8 sweep -> XLA flags)."
        )
    )
    parser.add_argument(
        "--list-spaces",
        action="store_true",
        help="List all search spaces, candidate counts, XLA presets, and estimated v5p-8 runtime.",
    )
    parser.add_argument(
        "--dry-run-aot",
        action="store_true",
        help="Stage 1 ($0 local): prune candidates through real Mosaic TPU v5p AOT compilation.",
    )
    parser.add_argument(
        "--run-live",
        action="store_true",
        help="Stage 2 (live v5p-8): parity-verify, benchmark AOT-valid configs, and save winners.",
    )
    parser.add_argument(
        "--sweep-xla-flags",
        action="store_true",
        help="Stage 3 (live 4-chip v5p-8): sweep XLA_FLAG_PRESETS in isolated subprocesses.",
    )
    parser.add_argument(
        "--kernels",
        type=str,
        default=None,
        help="Comma-separated kernel names or aliases (default: all 13 v2+v3 kernels).",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="v5p",
        help="Virtual TPU AOT target for --dry-run-aot (default: v5p).",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional output path for Stage 1 pruned-candidates manifest JSON.",
    )
    parser.add_argument(
        "--pruned-manifest",
        type=str,
        default=None,
        help="Optional Stage 1 manifest JSON to feed into --run-live (skips inline AOT).",
    )
    parser.add_argument(
        "--out-table",
        type=str,
        default=str(DEFAULT_TUNED_TABLE_PATH),
        help=f"Output path for Stage 2 winning lookup table JSON (default: {DEFAULT_TUNED_TABLE_PATH}).",
    )
    parser.add_argument(
        "--out-xla-json",
        type=str,
        default=None,
        help="Optional output path for Stage 3 XLA flag sweep JSON.",
    )
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default: 5).")
    parser.add_argument("--iters", type=int, default=50, help="Timed iterations (default: 50).")
    parser.add_argument(
        "--xprof-dir",
        type=str,
        default=None,
        help="Optional directory to capture XProf traces for top-2 winners per bucket.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for --sweep-xla-flags (default: 16).",
    )
    parser.add_argument(
        "--ctx-len",
        type=int,
        default=4096,
        help="Context length for --sweep-xla-flags (default: 4096).",
    )
    parser.add_argument(
        "--single-chip",
        action="store_true",
        help="Force 1-chip isolated mode in --sweep-xla-flags even on multi-chip TPU.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running --run-live or --sweep-xla-flags on CPU for smoke testing.",
    )
    # Hidden internal flags for Stage 3 subprocess isolation
    parser.add_argument("--_xla-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_xla-preset", type=str, default="baseline", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args._xla_worker:
        return _run_xla_worker(
            preset=args._xla_preset,
            batch_size=args.batch_size,
            ctx_len=args.ctx_len,
            warmup=args.warmup,
            iters=args.iters,
            single_chip=args.single_chip,
            allow_cpu=args.allow_cpu,
        )

    if not any([args.list_spaces, args.dry_run_aot, args.run_live, args.sweep_xla_flags]):
        parser.print_help()
        return 0

    kernel_list = [k.strip() for k in args.kernels.split(",")] if args.kernels else None
    rc = 0

    if args.list_spaces:
        rc |= print_search_spaces(kernel_list)

    if args.dry_run_aot:
        run_aot_pruning(
            kernel_list,
            target=args.target,
            out_json=args.out_json,
            verbose=True,
        )

    if args.run_live:
        rc |= run_live_sweep(
            kernel_list,
            pruned_manifest=args.pruned_manifest,
            out_table=args.out_table,
            warmup=args.warmup,
            iters=args.iters,
            xprof_dir=args.xprof_dir,
            allow_cpu=args.allow_cpu,
        )

    if args.sweep_xla_flags:
        rc |= run_xla_flag_sweep(
            batch_size=args.batch_size,
            ctx_len=args.ctx_len,
            warmup=args.warmup,
            iters=args.iters,
            single_chip=args.single_chip,
            allow_cpu=args.allow_cpu,
            out_xla_json=args.out_xla_json,
        )

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
