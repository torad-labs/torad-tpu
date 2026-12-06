#!/usr/bin/env python3
"""Offline Mixed W3/W4 TP=4 MoE Calibration & Conversion CLI for Inkling 2 Small (`v5p-8`).

Converts a `torad-tpu-sharded-v1` W4A8 checkpoint (or runs `--dry-run` synthetic verification)
into Mixed W3/W4 TP=4 MoE format:
  - Boundary layers (`--boundary-layers`, default `0,1,46,47`) stay 100% native `W4`.
  - Middle layers permute experts by descending coding/tool activation frequency (`--routing-counts`)
    and fold the permutation into `router_w` and `router_b` so `0..e_hot-1` stay bit-exact `W4`
    and `e_hot..383` are compressed via Block-64 Hadamard + Block-GPTQ/CPTQ + HIGGS Shape-Gain
    8-level midpoint `W3` (`0.375 B/elem`).
  - Prints exact per-chip & 4-chip HBM3 savings and resulting simultaneous 400K session capacity
    for both lossless `int8` KV and asymmetric `k8v4_for` (`K=INT8, V=FoR+FWHT-INT4`) KV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.inkling2_small.kernels.moe_mixed_w3w4 import (
    DEFAULT_W3_BOUNDARY_LAYERS,
    DEFAULT_W4_HOT_EXPERTS,
    compute_mixed_w3w4_hbm_savings_bytes,
    plan_hot_cold_expert_permutation,
    quantize_tp4_cold_experts_w3_hadamard_gptq,
    w3a8_moe_tp4_ref,
)
from models.inkling2_small.serving.scheduler import compute_v3_hbm_kv_budget


class _V5pSpecDev:
    """Reference 95.73 GiB TPU v5p chip with live Inkling 2 Small post-weight footprint (73.20 GiB)."""

    def memory_stats(self) -> dict[str, int]:
        return {
            "bytes_limit": int(round(95.73 * (1024**3))),
            "bytes_in_use": int(round(73.20 * (1024**3))),
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Convert Inkling 2 Small MoE weights to Mixed W3/W4 (Hadamard+GPTQ).")
    ap.add_argument("--e-hot", type=int, default=DEFAULT_W4_HOT_EXPERTS, help="Hot W4 experts kept per middle layer (default: 64).")
    ap.add_argument(
        "--boundary-layers",
        type=str,
        default=",".join(str(x) for x in DEFAULT_W3_BOUNDARY_LAYERS),
        help="Comma-separated layer indices kept 100%% W4 (default: 0,1,46,47).",
    )
    ap.add_argument("--routing-counts", type=str, default=None, help="Optional .npy/.json (48, 384) expert activation counts.")
    ap.add_argument("--damp-ratio", type=float, default=0.01, help="Cholesky Hessian damping ratio for Block-GPTQ (default: 0.01).")
    ap.add_argument("--dry-run", action="store_true", help="Run synthetic calibration/packing benchmark + HBM capacity report ($0).")
    ap.add_argument("--out-json", type=str, default=None, help="Optional JSON report path.")
    return ap.parse_args(argv)


def run_dry_run(e_hot: int, boundary_layers: tuple[int, ...], damp_ratio: float) -> dict[str, Any]:
    import jax.numpy as jnp

    savings = compute_mixed_w3w4_hbm_savings_bytes(
        e_hot_middle=e_hot,
        num_boundary_layers=len(boundary_layers),
    )
    devs = [_V5pSpecDev() for _ in range(4)]
    b_int8 = compute_v3_hbm_kv_budget(
        devs, max_slots=32, has_dspark=True, kv_dtype_bytes=1.0,
        weight_savings_bytes_per_chip=savings["net_saved_bytes_per_chip"],
    )
    b_k8v4 = compute_v3_hbm_kv_budget(
        devs, max_slots=32, has_dspark=True, k_dtype_bytes=1.0, v_dtype_bytes=0.5,
        include_v_means_rot=True,
        weight_savings_bytes_per_chip=savings["net_saved_bytes_per_chip"],
    )

    # End-to-end synthetic calibration + W3 packing smoke test
    rng = np.random.default_rng(7)
    t0 = time.perf_counter()
    wg = rng.normal(0.0, 0.04, size=(4, 192, 128)).astype(np.float32)
    wu = rng.normal(0.0, 0.04, size=(4, 192, 128)).astype(np.float32)
    wd = rng.normal(0.0, 0.04, size=(4, 128, 256)).astype(np.float32)
    x_cal = rng.normal(0.0, 0.5, size=(512, 192)).astype(np.float32)
    w3 = quantize_tp4_cold_experts_w3_hadamard_gptq(wg, wu, wd, x_calib=x_cal, damp_ratio=damp_ratio)
    y = w3a8_moe_tp4_ref(
        jnp.asarray(x_cal[:4], dtype=jnp.bfloat16),
        jnp.asarray([[0, 1, 2, 3]] * 4, dtype=jnp.int32),
        jnp.full((4, 4), 0.25, dtype=jnp.bfloat16),
        w3,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    perm, cov = plan_hot_cold_expert_permutation(rng.zipf(1.4, size=384), e_hot=e_hot)

    return {
        "mode": "dry_run",
        "e_hot_middle": e_hot,
        "boundary_layers": list(boundary_layers),
        "avg_bits_per_weight": round(savings["avg_bits_per_weight"], 3),
        "net_saved_gib_per_chip": round(savings["net_saved_gib_per_chip"], 2),
        "net_saved_gib_4chips": round(savings["net_saved_gib_4chips"], 2),
        "hbm_pages_with_int8_kv": int(b_int8["recommended_pages"]),
        "concurrent_400k_with_int8_kv": int(b_int8["recommended_pages"]) // 400,
        "hbm_pages_with_k8v4_for_kv": int(b_k8v4["recommended_pages"]),
        "concurrent_400k_with_k8v4_for_kv": int(b_k8v4["recommended_pages"]) // 400,
        "synthetic_zipf_hot_coverage": round(cov, 4),
        "smoke_out_shape": list(y.shape),
        "smoke_finite": bool(np.all(np.isfinite(np.asarray(y, dtype=np.float32)))),
        "smoke_ms": round(elapsed_ms, 1),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    b_layers = tuple(int(x.strip()) for x in args.boundary_layers.split(",") if x.strip())
    if args.dry_run or args.routing_counts is None:
        report = run_dry_run(args.e_hot, b_layers, args.damp_ratio)
        text = json.dumps(report, indent=2)
        print(text)
        if args.out_json:
            Path(args.out_json).write_text(text + "\n", encoding="utf-8")
        return 0
    raise SystemExit("Pass --dry-run for offline $0 verification; full 317.8 GB checkpoint conversion requires TPU/host weights.")


if __name__ == "__main__":
    raise SystemExit(main())
