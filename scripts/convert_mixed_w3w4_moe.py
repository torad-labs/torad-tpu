#!/usr/bin/env python3
"""Offline Mixed W3/W4 TP=4 MoE Calibration & Conversion CLI for Inkling 2 Small (`v5p-8`).

Converts a `torad-tpu-sharded-v1` TP=4 W4A8 checkpoint (`--src-ckpt` -> `--dst-ckpt`), or runs
`--dry-run` synthetic verification at `$0`, into Mixed W3/W4 TP=4 MoE format:
  - Boundary layers (`--boundary-layers`, default `0,1,46,47`) stay 100% native `W4`.
  - Middle layers permute experts by descending coding/tool activation frequency (`--routing-counts`)
    and fold the permutation into `swa`/`glob` `router_w`, `router_bias` (and optional `router_w_sc`)
    so `0..e_hot-1` stay bit-exact `W4` and `e_hot..E-1` are compressed via Block-64 Hadamard +
    Block-GPTQ/CPTQ + HIGGS Shape-Gain 8-level midpoint `W3` (`0.375 B/elem`).
  - Prints exact per-chip & 4-chip HBM3 savings and resulting simultaneous 400K session capacity
    for both lossless `int8` KV and asymmetric `k8v4_for` (`K=INT8, V=FoR+FWHT-INT4`) KV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.inkling2_small.kernels.moe_mixed_w3w4 import (
    DEFAULT_W3_BOUNDARY_LAYERS,
    DEFAULT_W4_HOT_EXPERTS,
    MixedW3W4TP4ExpertWeights,
    W3A8TP4ColdExpertWeights,
    compute_mixed_w3w4_hbm_savings_bytes,
    convert_w4a8_tp4_stack_to_mixed_w3w4,
    plan_hot_cold_expert_permutation,
    quantize_tp4_cold_experts_w3_hadamard_gptq,
    w3a8_moe_tp4_ref,
)
from models.inkling2_small.kernels.moe_w4a8 import W4A8TP4ExpertWeights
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
    ap.add_argument("--src-ckpt", type=str, default=None, help="Source torad-tpu-sharded-v1 TP4 W4A8 checkpoint dir or gs:// URI.")
    ap.add_argument("--dst-ckpt", type=str, default=None, help="Destination Mixed W3/W4 torad-tpu-sharded-v1 dir or gs:// URI.")
    ap.add_argument("--e-hot", type=int, default=DEFAULT_W4_HOT_EXPERTS, help="Hot W4 experts kept per middle layer (default: 64).")
    ap.add_argument(
        "--boundary-layers",
        type=str,
        default=",".join(str(x) for x in DEFAULT_W3_BOUNDARY_LAYERS),
        help="Comma-separated layer indices kept 100%% W4 (default: 0,1,46,47).",
    )
    ap.add_argument("--routing-counts", type=str, default=None, help="Optional .npy/.json (L, E) expert activation counts.")
    ap.add_argument("--calib-hessians", type=str, default=None, help="Optional .npz mapping 'h_in_<layer>' / 'x_calib_<layer>' for GPTQ/CPTQ.")
    ap.add_argument("--damp-ratio", type=float, default=0.01, help="Cholesky Hessian damping ratio for Block-GPTQ (default: 0.01).")
    ap.add_argument("--dry-run", action="store_true", help="Run synthetic calibration/packing benchmark + HBM capacity report ($0).")
    ap.add_argument("--out-json", type=str, default=None, help="Optional JSON report path.")
    return ap.parse_args(argv)


def load_routing_counts(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        arr = data["counts"] if isinstance(data, dict) and "counts" in data else data
        return np.asarray(arr, dtype=np.float64)
    return np.asarray(np.load(p), dtype=np.float64)


def load_calib_archive(path: str | Path) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    h_in: dict[int, np.ndarray] = {}
    x_cal: dict[int, np.ndarray] = {}
    h_mid: dict[int, np.ndarray] = {}
    mid_cal: dict[int, np.ndarray] = {}
    with np.load(path) as z:
        for k in z.files:
            if k.startswith("h_in_"):
                h_in[int(k[5:])] = np.asarray(z[k], dtype=np.float64)
            elif k.startswith("x_calib_"):
                x_cal[int(k[8:])] = np.asarray(z[k], dtype=np.float64)
            elif k.startswith("h_mid_"):
                h_mid[int(k[6:])] = np.asarray(z[k], dtype=np.float64)
            elif k.startswith("mid_calib_"):
                mid_cal[int(k[10:])] = np.asarray(z[k], dtype=np.float64)
    return h_in, x_cal, h_mid, mid_cal


def permute_inkling2_routers_v3(weights: Any, perms_l_e: np.ndarray, *, sharding: Any = None) -> Any:
    """Fold per-layer expert permutations `(L, E)` into stacked SWA and Global router weights/biases."""
    import jax
    import jax.numpy as jnp

    num_layers, num_experts = perms_l_e.shape
    if num_layers % 6 != 0:
        raise ValueError(f"Expected num_layers divisible by 6 (5 SWA + 1 Global per block), got {num_layers}")
    num_blocks = num_layers // 6
    swa_layers = [blk * 6 + sub for blk in range(num_blocks) for sub in range(5)]
    glob_layers = [blk * 6 + 5 for blk in range(num_blocks)]

    def _permute_stack(arr: jax.Array, layer_ids: Sequence[int]) -> jax.Array:
        arr_np = np.asarray(arr)
        out_np = np.empty_like(arr_np)
        for out_i, l_id in enumerate(layer_ids):
            p = perms_l_e[l_id]
            out_np[:, out_i] = np.take(arr_np[:, out_i], p, axis=-1)
        out_j = jnp.asarray(out_np, dtype=arr.dtype)
        return jax.device_put(out_j, sharding) if sharding is not None else out_j

    swa_rw = _permute_stack(weights.swa.router_w, swa_layers)
    swa_rb = _permute_stack(weights.swa.router_bias, swa_layers)
    swa_rsc = (
        _permute_stack(weights.swa.router_w_sc, swa_layers)
        if getattr(weights.swa, "router_w_sc", None) is not None
        else None
    )

    glob_rw = _permute_stack(weights.glob.router_w, glob_layers)
    glob_rb = _permute_stack(weights.glob.router_bias, glob_layers)
    glob_rsc = (
        _permute_stack(weights.glob.router_w_sc, glob_layers)
        if getattr(weights.glob, "router_w_sc", None) is not None
        else None
    )

    return weights._replace(
        swa=weights.swa._replace(router_w=swa_rw, router_bias=swa_rb, router_w_sc=swa_rsc),
        glob=weights.glob._replace(router_w=glob_rw, router_bias=glob_rb, router_w_sc=glob_rsc),
    )


def convert_inkling2_weights_to_mixed_w3w4(
    weights: Any,
    *,
    e_hot: int = DEFAULT_W4_HOT_EXPERTS,
    boundary_layers: Sequence[int] = DEFAULT_W3_BOUNDARY_LAYERS,
    routing_counts: np.ndarray | None = None,
    h_in_by_layer: dict[int, np.ndarray] | None = None,
    x_calib_by_layer: dict[int, np.ndarray] | None = None,
    h_mid_by_layer: dict[int, np.ndarray] | None = None,
    mid_calib_by_layer: dict[int, np.ndarray] | None = None,
    damp_ratio: float = 0.01,
    devices: Sequence[Any] | None = None,
) -> tuple[Any, np.ndarray, str]:
    """Convert a 4-chip sharded `Inkling2WeightsV3` (`W4A8TP4ExpertWeights`) into Mixed `W3/W4`.

    Returns `(mixed_weights_v3, perms_L_E, expert_permutation_sha256)`.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    if not isinstance(weights.moe, W4A8TP4ExpertWeights):
        raise TypeError(f"Expected W4A8TP4ExpertWeights, got {type(weights.moe).__name__}")

    num_chips = int(weights.moe.w_gu_i4.shape[0])
    devs = list(devices) if devices is not None else list(jax.devices()[:num_chips])
    mesh = Mesh(np.array(devs), ("tp",))
    sharding_tp = NamedSharding(mesh, P("tp"))

    per_chip_mixed: list[MixedW3W4TP4ExpertWeights] = []
    perms_ref: np.ndarray | None = None
    for c in range(num_chips):
        w4_chip = W4A8TP4ExpertWeights(
            w_gu_i4=weights.moe.w_gu_i4[c],
            w_gu_sc=weights.moe.w_gu_sc[c],
            w_dn_i4=weights.moe.w_dn_i4[c],
            w_dn_sc=weights.moe.w_dn_sc[c],
        )
        m_chip, perms_c = convert_w4a8_tp4_stack_to_mixed_w3w4(
            w4_chip,
            boundary_layers=boundary_layers,
            e_hot=e_hot,
            routing_counts=routing_counts,
            group_size_w4=int(weights.group_size),
            h_in_by_layer=h_in_by_layer,
            x_calib_by_layer=x_calib_by_layer,
            h_mid_by_layer=h_mid_by_layer,
            mid_calib_by_layer=mid_calib_by_layer,
            damp_ratio=damp_ratio,
        )
        per_chip_mixed.append(m_chip)
        if perms_ref is None:
            perms_ref = perms_c

    assert perms_ref is not None

    def _shard_stack(get_leaf) -> jax.Array:
        per_dev = [jax.device_put(get_leaf(per_chip_mixed[c])[None, ...], devs[c]) for c in range(num_chips)]
        shape = (num_chips,) + tuple(int(d) for d in get_leaf(per_chip_mixed[0]).shape)
        return jax.make_array_from_single_device_arrays(shape, sharding_tp, per_dev)

    mixed_moe = MixedW3W4TP4ExpertWeights(
        w4_boundary=W4A8TP4ExpertWeights(
            w_gu_i4=_shard_stack(lambda m: m.w4_boundary.w_gu_i4),
            w_gu_sc=_shard_stack(lambda m: m.w4_boundary.w_gu_sc),
            w_dn_i4=_shard_stack(lambda m: m.w4_boundary.w_dn_i4),
            w_dn_sc=_shard_stack(lambda m: m.w4_boundary.w_dn_sc),
        ),
        w4_hot=W4A8TP4ExpertWeights(
            w_gu_i4=_shard_stack(lambda m: m.w4_hot.w_gu_i4),
            w_gu_sc=_shard_stack(lambda m: m.w4_hot.w_gu_sc),
            w_dn_i4=_shard_stack(lambda m: m.w4_hot.w_dn_i4),
            w_dn_sc=_shard_stack(lambda m: m.w4_hot.w_dn_sc),
        ),
        w3_cold=W3A8TP4ColdExpertWeights(
            w_gu_u8=_shard_stack(lambda m: m.w3_cold.w_gu_u8),
            w_gu_sc=_shard_stack(lambda m: m.w3_cold.w_gu_sc),
            w_dn_u8=_shard_stack(lambda m: m.w3_cold.w_dn_u8),
            w_dn_sc=_shard_stack(lambda m: m.w3_cold.w_dn_sc),
        ),
        layer_is_boundary=_shard_stack(lambda m: m.layer_is_boundary),
        layer_bank_idx=_shard_stack(lambda m: m.layer_bank_idx),
    )

    perm_sha = hashlib.sha256(np.ascontiguousarray(perms_ref, dtype=np.int32).tobytes()).hexdigest()
    permuted = permute_inkling2_routers_v3(weights, perms_ref, sharding=sharding_tp)
    out_weights = permuted._replace(moe=mixed_moe, expert_permutation_sha256=perm_sha)
    return out_weights, perms_ref, perm_sha


def convert_sharded_checkpoint(
    src_ckpt: str,
    dst_ckpt: str,
    *,
    e_hot: int = DEFAULT_W4_HOT_EXPERTS,
    boundary_layers: Sequence[int] = DEFAULT_W3_BOUNDARY_LAYERS,
    routing_counts_path: str | None = None,
    calib_hessians_path: str | None = None,
    damp_ratio: float = 0.01,
) -> dict[str, Any]:
    """Load a `torad-tpu-sharded-v1` W4A8 TP4 checkpoint, convert to Mixed W3/W4, and save."""
    from models.inkling2_small.loader.sharded_checkpoint import (
        TOKENIZER_FILENAME,
        load_sharded_checkpoint,
        save_sharded_checkpoint,
    )

    t0 = time.perf_counter()
    weights, dspark_w, loaded_tok_path, _load_rep = load_sharded_checkpoint(src_ckpt, load_dspark=True)
    rc = load_routing_counts(routing_counts_path) if routing_counts_path else None
    if calib_hessians_path:
        h_in, x_cal, h_mid, mid_cal = load_calib_archive(calib_hessians_path)
    else:
        h_in = x_cal = h_mid = mid_cal = None

    mixed_w, perms, perm_sha = convert_inkling2_weights_to_mixed_w3w4(
        weights,
        e_hot=e_hot,
        boundary_layers=boundary_layers,
        routing_counts=rc,
        h_in_by_layer=h_in,
        x_calib_by_layer=x_cal,
        h_mid_by_layer=h_mid,
        mid_calib_by_layer=mid_cal,
        damp_ratio=damp_ratio,
    )

    tok_path: Path | None = loaded_tok_path
    src_local = Path(src_ckpt)
    if tok_path is None and src_local.is_dir() and (src_local / TOKENIZER_FILENAME).is_file():
        tok_path = src_local / TOKENIZER_FILENAME

    save_rep = save_sharded_checkpoint(
        mixed_w,
        dst_ckpt,
        dspark_weights=dspark_w,
        tokenizer_path=tok_path,
        source_main=src_ckpt,
        source_dspark=None,
        expert_permutation_sha256=perm_sha,
    )
    elapsed_s = time.perf_counter() - t0
    num_layers = int(mixed_w.moe.layer_is_boundary.shape[1])
    num_experts = int(mixed_w.moe.w4_boundary.w_gu_i4.shape[2])
    k_dim = int(mixed_w.moe.w4_boundary.w_gu_i4.shape[3])
    i_loc = int(mixed_w.moe.w4_boundary.w_dn_i4.shape[3])
    savings = compute_mixed_w3w4_hbm_savings_bytes(
        num_layers=num_layers,
        num_experts=num_experts,
        k_dim=k_dim,
        i_loc=i_loc,
        e_hot_middle=e_hot,
        num_boundary_layers=int(np.sum(np.asarray(mixed_w.moe.layer_is_boundary[0]))),
        w4_group_size=int(mixed_w.group_size),
    )
    return {
        "mode": "convert_sharded_checkpoint",
        "src_ckpt": src_ckpt,
        "dst_ckpt": dst_ckpt,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "e_hot_middle": e_hot,
        "boundary_layers": sorted(int(x) for x in boundary_layers if 0 <= int(x) < num_layers),
        "expert_permutation_sha256": perm_sha,
        "avg_bits_per_weight": round(savings["avg_bits_per_weight"], 3),
        "net_saved_gib_per_chip": round(savings["net_saved_gib_per_chip"], 4),
        "net_saved_gib_4chips": round(savings["net_saved_gib_4chips"], 4),
        "saved_total_bytes": int(save_rep.total_bytes),
        "saved_num_objects": int(save_rep.num_objects),
        "elapsed_s": round(elapsed_s, 2),
        "perms_shape": list(perms.shape),
    }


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
    if args.src_ckpt and args.dst_ckpt:
        report = convert_sharded_checkpoint(
            args.src_ckpt,
            args.dst_ckpt,
            e_hot=args.e_hot,
            boundary_layers=b_layers,
            routing_counts_path=args.routing_counts,
            calib_hessians_path=args.calib_hessians,
            damp_ratio=args.damp_ratio,
        )
    elif args.dry_run or (args.src_ckpt is None and args.dst_ckpt is None):
        report = run_dry_run(args.e_hot, b_layers, args.damp_ratio)
    else:
        raise SystemExit("Provide both --src-ckpt and --dst-ckpt for sharded conversion, or --dry-run.")

    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
