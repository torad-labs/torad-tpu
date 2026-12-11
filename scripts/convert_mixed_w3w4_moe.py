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
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

import ml_dtypes
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.inkling2_small.kernels.moe_mixed_w3w4 import (
    DEFAULT_W3_BOUNDARY_LAYERS,
    DEFAULT_W4_HOT_EXPERTS,
    MixedW3W4TP4ExpertWeights,
    W3A8TP4ColdExpertWeights,
    W3_GROUP_SIZE,
    compute_mixed_w3w4_hbm_savings_bytes,
    compute_w3_gptq_u_inv_np,
    convert_w4a8_tp4_stack_to_mixed_w3w4,
    dequantize_w4a8_tp4_gu_dn_np,
    plan_hot_cold_expert_permutation,
    quantize_tp4_cold_experts_w3_hadamard_gptq,
    quantize_w3_hadamard_gptq_np,
    w3a8_moe_tp4_ref,
)
from models.inkling2_small.kernels.moe_w4a8 import W4A8TP4ExpertWeights
from models.inkling2_small.serving.moe_expert_load_tracker import (
    compute_expert_permutation_sha256,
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
    if p.suffix.lower() == ".npz":
        with np.load(p) as z:
            for key in ("calib_rc", "routing_counts", "counts"):
                if key in z.files:
                    return np.asarray(z[key], dtype=np.float64)
            raise ValueError(
                f"Routing counts archive {str(p)!r} has none of ('calib_rc', 'routing_counts', 'counts'); "
                f"found keys: {sorted(z.files)}"
            )
    return np.asarray(np.load(p), dtype=np.float64)


_CHIP_LAYER_KEY_RE = re.compile(r"^(h_mid|mid_calib)_c(\d+)_(\d+)$")


def load_calib_archive(
    path: str | Path,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Load calibration statistics from per-layer (`h_in_<l>`, `h_mid_c<c>_<l>`) or stacked benchmark `.npz`."""
    h_in: dict[int, np.ndarray] = {}
    x_cal: dict[int, np.ndarray] = {}
    h_mid: dict[int, np.ndarray] = {}
    mid_cal: dict[int, np.ndarray] = {}
    h_mid_chips: dict[int, dict[int, np.ndarray]] = {}
    mid_cal_chips: dict[int, dict[int, np.ndarray]] = {}

    with np.load(path) as z:
        files = list(z.files)
        for k in files:
            m_chip = _CHIP_LAYER_KEY_RE.match(k)
            if m_chip is not None:
                kind, c_s, l_s = m_chip.group(1), int(m_chip.group(2)), int(m_chip.group(3))
                target = h_mid_chips if kind == "h_mid" else mid_cal_chips
                target.setdefault(l_s, {})[c_s] = np.asarray(z[k], dtype=np.float64)
            elif k.startswith("h_in_"):
                h_in[int(k[5:])] = np.asarray(z[k], dtype=np.float64)
            elif k.startswith("x_calib_"):
                x_cal[int(k[8:])] = np.asarray(z[k], dtype=np.float64)
            elif k.startswith("h_mid_"):
                h_mid[int(k[6:])] = np.asarray(z[k], dtype=np.float64)
            elif k.startswith("mid_calib_"):
                mid_cal[int(k[10:])] = np.asarray(z[k], dtype=np.float64)
            elif k == "calib_hess":
                arr = np.asarray(z[k], dtype=np.float64)
                if arr.ndim != 3:
                    raise ValueError(f"Expected stacked calib_hess of shape (L, D, D), got {arr.shape}")
                for l_idx in range(arr.shape[0]):
                    h_in.setdefault(l_idx, arr[l_idx])
            elif k == "calib_hess_mid":
                arr = np.asarray(z[k], dtype=np.float64)
                if arr.ndim not in (3, 4):
                    raise ValueError(
                        f"Expected stacked calib_hess_mid of shape (L, C, I_loc, I_loc) or (L, I_full, I_full), "
                        f"got {arr.shape}"
                    )
                for l_idx in range(arr.shape[0]):
                    h_mid.setdefault(l_idx, arr[l_idx])

    for target_map, by_chip in ((h_mid, h_mid_chips), (mid_cal, mid_cal_chips)):
        for l_idx, chip_dict in by_chip.items():
            chip_ids = sorted(chip_dict)
            if chip_ids != list(range(len(chip_ids))):
                raise ValueError(
                    f"Incomplete per-chip down calibration for layer {l_idx}: got chips {chip_ids}"
                )
            target_map[l_idx] = np.stack([chip_dict[c] for c in chip_ids], axis=0)

    if not (h_in or x_cal or h_mid or mid_cal):
        raise ValueError(
            f"Calibration archive {str(path)!r} contained no recognized layer calibration keys "
            f"(found: {sorted(files)}). Expected 'h_in_<layer>', 'x_calib_<layer>', 'h_mid_c<chip>_<layer>', "
            f"'h_mid_<layer>', 'mid_calib_<layer>', 'calib_hess', or 'calib_hess_mid'."
        )
    return h_in, x_cal, h_mid, mid_cal


def _resolve_chip_down_calib(
    h_mid_by_layer: dict[int, np.ndarray] | None,
    mid_calib_by_layer: dict[int, np.ndarray] | None,
    *,
    chip_idx: int,
    num_chips: int,
    i_loc: int,
    num_experts: int,
) -> tuple[dict[int, np.ndarray] | None, dict[int, np.ndarray] | None]:
    """Slice shard-local down-projection calibration for `chip_idx`; reject ambiguous unsharded stats."""
    i_full = num_chips * i_loc
    c0, c1 = chip_idx * i_loc, (chip_idx + 1) * i_loc

    out_h: dict[int, np.ndarray] | None = None
    if h_mid_by_layer:
        out_h = {}
        for l_idx, raw in h_mid_by_layer.items():
            a = np.asarray(raw, dtype=np.float64)
            if a.ndim == 3 and a.shape == (num_chips, i_loc, i_loc):
                out_h[l_idx] = a[chip_idx]
            elif a.ndim == 4 and a.shape == (num_chips, num_experts, i_loc, i_loc):
                out_h[l_idx] = a[chip_idx]
            elif a.ndim == 2 and a.shape == (i_full, i_full):
                out_h[l_idx] = a[c0:c1, c0:c1]
            elif a.ndim == 3 and a.shape == (num_experts, i_full, i_full):
                out_h[l_idx] = a[:, c0:c1, c0:c1]
            elif num_chips == 1 and a.ndim == 2 and a.shape == (i_loc, i_loc):
                out_h[l_idx] = a
            elif num_chips == 1 and a.ndim == 3 and a.shape == (num_experts, i_loc, i_loc):
                out_h[l_idx] = a
            else:
                raise ValueError(
                    f"Layer {l_idx} h_mid has incompatible/ambiguous shape {a.shape} for num_chips={num_chips}, "
                    f"i_loc={i_loc}, num_experts={num_experts}. Provide shard-local (num_chips, I_loc, I_loc) / "
                    f"h_mid_c<chip>_<layer> or full ({i_full}, {i_full}) statistics."
                )

    out_m: dict[int, np.ndarray] | None = None
    if mid_calib_by_layer:
        out_m = {}
        for l_idx, raw in mid_calib_by_layer.items():
            a = np.asarray(raw, dtype=np.float64)
            if a.ndim == 3 and a.shape[0] == num_chips and a.shape[2] == i_loc:
                out_m[l_idx] = a[chip_idx]
            elif a.ndim == 4 and a.shape[0] == num_chips and a.shape[1] == num_experts and a.shape[3] == i_loc:
                out_m[l_idx] = a[chip_idx]
            elif a.ndim == 2 and a.shape[1] == i_full:
                out_m[l_idx] = a[:, c0:c1]
            elif a.ndim == 3 and a.shape[0] == num_experts and a.shape[2] == i_full:
                out_m[l_idx] = a[:, :, c0:c1]
            elif num_chips == 1 and a.ndim == 2 and a.shape[1] == i_loc:
                out_m[l_idx] = a
            elif num_chips == 1 and a.ndim == 3 and a.shape[0] == num_experts and a.shape[2] == i_loc:
                out_m[l_idx] = a
            else:
                raise ValueError(
                    f"Layer {l_idx} mid_calib has incompatible/ambiguous shape {a.shape} for num_chips={num_chips}, "
                    f"i_loc={i_loc}. Provide shard-local (num_chips, N, I_loc) or full (N, {i_full}) activations."
                )

    return out_h, out_m


def _precompute_shared_u_inv_in_by_layer(
    middle_layers: Sequence[int],
    h_in_by_layer: dict[int, np.ndarray] | None,
    x_calib_by_layer: dict[int, np.ndarray] | None,
    *,
    damp_ratio: float,
) -> dict[int, np.ndarray | None]:
    """Factor each distinct shared 2D layer-input Gram ONCE across all TP chips and cold experts."""
    out: dict[int, np.ndarray | None] = {}
    if not h_in_by_layer and not x_calib_by_layer:
        return out
    for l_idx in middle_layers:
        h_l = h_in_by_layer.get(l_idx) if h_in_by_layer else None
        x_l = x_calib_by_layer.get(l_idx) if x_calib_by_layer else None
        if h_l is None and x_l is None:
            continue
        is_shared = (h_l is None or np.asarray(h_l).ndim == 2) and (x_l is None or np.asarray(x_l).ndim == 2)
        if is_shared:
            out[l_idx] = compute_w3_gptq_u_inv_np(hessian=h_l, x_calib=x_l, damp_ratio=damp_ratio)
    return out


def _calibration_status_summary(
    middle_layers: Sequence[int],
    h_in_by_layer: dict[int, np.ndarray] | None,
    x_calib_by_layer: dict[int, np.ndarray] | None,
    h_mid_by_layer: dict[int, np.ndarray] | None,
    mid_calib_by_layer: dict[int, np.ndarray] | None,
) -> dict[str, Any]:
    n_mid = len(middle_layers)
    gu_layers = sum(
        1
        for l_idx in middle_layers
        if (h_in_by_layer and l_idx in h_in_by_layer) or (x_calib_by_layer and l_idx in x_calib_by_layer)
    )
    dn_layers = sum(
        1
        for l_idx in middle_layers
        if (h_mid_by_layer and l_idx in h_mid_by_layer) or (mid_calib_by_layer and l_idx in mid_calib_by_layer)
    )
    gu_cal = gu_layers > 0
    dn_cal = dn_layers > 0
    if gu_cal and dn_cal:
        mode = "full_gate_up_and_down_gptq"
    elif gu_cal:
        mode = "gate_up_only_gptq_down_uncalibrated"
    elif dn_cal:
        mode = "down_only_gptq_gate_up_uncalibrated"
    else:
        mode = "uncalibrated_rtn"
    return {
        "gate_up_gptq_calibrated": gu_cal,
        "down_gptq_calibrated": dn_cal,
        "gate_up_calibrated_layers": gu_layers,
        "down_calibrated_layers": dn_layers,
        "middle_layers_total": n_mid,
        "calibration_mode": mode,
    }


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
    release_source: bool = False,
) -> tuple[Any, np.ndarray, str]:
    """Convert a 4-chip sharded `Inkling2WeightsV3` (`W4A8TP4ExpertWeights`) into Mixed `W3/W4`.

    Returns `(mixed_weights_v3, perms_L_E, expert_permutation_sha256)`.
    """
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    if not isinstance(weights.moe, W4A8TP4ExpertWeights):
        raise TypeError(f"Expected W4A8TP4ExpertWeights, got {type(weights.moe).__name__}")

    num_chips = int(weights.moe.w_gu_i4.shape[0])
    num_layers = int(weights.moe.w_gu_i4.shape[1])
    num_experts = int(weights.moe.w_gu_i4.shape[2])
    i_loc = int(weights.moe.w_dn_i4.shape[3])
    devs = list(devices) if devices is not None else list(jax.devices()[:num_chips])
    mesh = Mesh(np.array(devs), ("tp",))
    sharding_tp = NamedSharding(mesh, P("tp"))

    b_set = {int(x) for x in boundary_layers if 0 <= int(x) < num_layers}
    middle_layers = [l_idx for l_idx in range(num_layers) if l_idx not in b_set]
    u_inv_in_by_layer = _precompute_shared_u_inv_in_by_layer(
        middle_layers, h_in_by_layer, x_calib_by_layer, damp_ratio=damp_ratio
    )
    # Validate per-chip down calibration upfront before doing any work.
    chip_down_calibs = [
        _resolve_chip_down_calib(
            h_mid_by_layer,
            mid_calib_by_layer,
            chip_idx=c,
            num_chips=num_chips,
            i_loc=i_loc,
            num_experts=num_experts,
        )
        for c in range(num_chips)
    ]

    per_chip_mixed: list[MixedW3W4TP4ExpertWeights] = []
    perms_ref: np.ndarray | None = None
    for c in range(num_chips):
        w4_chip = W4A8TP4ExpertWeights(
            w_gu_i4=weights.moe.w_gu_i4[c],
            w_gu_sc=weights.moe.w_gu_sc[c],
            w_dn_i4=weights.moe.w_dn_i4[c],
            w_dn_sc=weights.moe.w_dn_sc[c],
        )
        h_mid_c, mid_cal_c = chip_down_calibs[c]
        m_chip, perms_c = convert_w4a8_tp4_stack_to_mixed_w3w4(
            w4_chip,
            boundary_layers=boundary_layers,
            e_hot=e_hot,
            routing_counts=routing_counts,
            group_size_w4=int(weights.group_size),
            h_in_by_layer=h_in_by_layer,
            x_calib_by_layer=x_calib_by_layer,
            h_mid_by_layer=h_mid_c,
            mid_calib_by_layer=mid_cal_c,
            u_inv_in_by_layer=u_inv_in_by_layer,
            damp_ratio=damp_ratio,
        )
        # Keep converted shards in host NumPy until source MoE is optionally released.
        per_chip_mixed.append(jax.tree.map(np.asarray, m_chip))
        del w4_chip, m_chip
        if perms_ref is None:
            perms_ref = perms_c

    assert perms_ref is not None
    if release_source:
        for leaf in jax.tree.leaves(weights.moe):
            if hasattr(leaf, "delete"):
                try:
                    leaf.delete()
                except Exception:
                    pass
        gc.collect()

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

    perm_sha = compute_expert_permutation_sha256(perms_ref)
    permuted = permute_inkling2_routers_v3(weights, perms_ref, sharding=sharding_tp)
    out_weights = permuted._replace(moe=mixed_moe, expert_permutation_sha256=perm_sha)
    return out_weights, perms_ref, perm_sha


def _unpack_int4_u8_np(packed_u8: np.ndarray, orig_last: int) -> np.ndarray:
    """Bit-exact NumPy inverse of `sharded_checkpoint.pack_int4_to_u8_jax`."""
    lo = (packed_u8 << np.uint8(4)).view(np.int8) >> np.int8(4)
    hi = packed_u8.view(np.int8) >> np.int8(4)
    out_shape = packed_u8.shape[:-1] + (packed_u8.shape[-1] * 2,)
    unpacked = np.stack([lo, hi], axis=-1).reshape(out_shape)
    if unpacked.shape[-1] != orig_last:
        unpacked = unpacked[..., :orig_last]
    return unpacked


def _pad_scales_to_8_np(sc_bf16: np.ndarray) -> np.ndarray:
    n_groups = sc_bf16.shape[-2]
    rem = n_groups % 8
    if rem == 0:
        return sc_bf16
    pad_spec = [(0, 0)] * (sc_bf16.ndim - 2) + [(0, 8 - rem), (0, 0)]
    return np.pad(sc_bf16, pad_spec)


def _quantize_cold_layer_np(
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy host-RAM W3 quantization for one middle layer's cold experts (0 TPU HBM)."""
    e_cold = int(w_gu.shape[0])
    if e_cold == 0:
        k_dim, n_gu = int(w_gu.shape[1]), int(w_gu.shape[2])
        i_loc, d_dim = int(w_dn.shape[1]), int(w_dn.shape[2])
        gu_g = ((k_dim // W3_GROUP_SIZE + 7) // 8) * 8
        dn_g = ((i_loc // W3_GROUP_SIZE + 7) // 8) * 8
        return (
            np.zeros((0, (k_dim * 3) // 8, n_gu), dtype=np.uint8),
            np.zeros((0, gu_g, n_gu), dtype=np.uint16),
            np.zeros((0, (i_loc * 3) // 8, d_dim), dtype=np.uint8),
            np.zeros((0, dn_g, d_dim), dtype=np.uint16),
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
    eff_u_in = (
        u_inv_in
        if u_inv_in is not None
        else (compute_w3_gptq_u_inv_np(hessian=h_in, x_calib=x_calib, damp_ratio=damp_ratio) if shared_in else None)
    )
    eff_u_mid = (
        u_inv_mid
        if u_inv_mid is not None
        else (compute_w3_gptq_u_inv_np(hessian=h_mid, x_calib=mid_calib, damp_ratio=damp_ratio) if shared_mid else None)
    )

    gu_u8_list = []
    gu_sc_list = []
    dn_u8_list = []
    dn_sc_list = []
    for e in range(e_cold):
        if eff_u_in is not None:
            gu_u8, gu_sc = quantize_w3_hadamard_gptq_np(
                np.asarray(w_gu[e], dtype=np.float64), u_inv=eff_u_in, damp_ratio=damp_ratio
            )
        else:
            h_e = h_in[e] if (h_in is not None and h_in.ndim == 3) else h_in
            x_e = x_calib[e] if (x_calib is not None and x_calib.ndim == 3) else x_calib
            gu_u8, gu_sc = quantize_w3_hadamard_gptq_np(
                np.asarray(w_gu[e], dtype=np.float64), hessian=h_e, x_calib=x_e, damp_ratio=damp_ratio
            )
        if eff_u_mid is not None:
            dn_u8, dn_sc = quantize_w3_hadamard_gptq_np(
                np.asarray(w_dn[e], dtype=np.float64), u_inv=eff_u_mid, damp_ratio=damp_ratio
            )
        else:
            hm_e = h_mid[e] if (h_mid is not None and h_mid.ndim == 3) else h_mid
            mc_e = mid_calib[e] if (mid_calib is not None and mid_calib.ndim == 3) else mid_calib
            dn_u8, dn_sc = quantize_w3_hadamard_gptq_np(
                np.asarray(w_dn[e], dtype=np.float64), hessian=hm_e, x_calib=mc_e, damp_ratio=damp_ratio
            )
        gu_u8_list.append(gu_u8)
        gu_sc_list.append(gu_sc)
        dn_u8_list.append(dn_u8)
        dn_sc_list.append(dn_sc)

    gu_sc_bf16 = _pad_scales_to_8_np(np.stack(gu_sc_list, axis=0).astype(ml_dtypes.bfloat16))
    dn_sc_bf16 = _pad_scales_to_8_np(np.stack(dn_sc_list, axis=0).astype(ml_dtypes.bfloat16))
    return (
        np.ascontiguousarray(np.stack(gu_u8_list, axis=0), dtype=np.uint8),
        np.ascontiguousarray(gu_sc_bf16.view(np.uint16)),
        np.ascontiguousarray(np.stack(dn_u8_list, axis=0), dtype=np.uint8),
        np.ascontiguousarray(dn_sc_bf16.view(np.uint16)),
    )


def convert_sharded_checkpoint(
    src_ckpt: str,
    dst_ckpt: str,
    *,
    e_hot: int = DEFAULT_W4_HOT_EXPERTS,
    boundary_layers: Sequence[int] = DEFAULT_W3_BOUNDARY_LAYERS,
    routing_counts_path: str | None = None,
    calib_hessians_path: str | None = None,
    damp_ratio: float = 0.01,
    bundle_threshold_bytes: int | None = None,
    max_chunk_bytes: int | None = None,
) -> dict[str, Any]:
    """Stream-convert a `torad-tpu-sharded-v1` TP4 W4A8 checkpoint to Mixed W3/W4 with bounded memory.

    Reads and converts one MoE layer per chip at a time on host CPU without holding either full
    source or destination model in TPU HBM, fetches and packages remote or local tokenizers, and
    writes `manifest.json` last.
    """
    from models.inkling2_small.loader.sharded_checkpoint import (
        BUNDLE_ALIGN_BYTES,
        CHECKPOINT_FORMAT_VERSION,
        DEFAULT_BUNDLE_THRESHOLD_BYTES,
        DEFAULT_MAX_CHUNK_BYTES,
        LAYOUT_VERSION,
        MANIFEST_FILENAME,
        QUANTIZER_REVISION,
        TOKENIZER_FILENAME,
        _choose_axis0_slices,
        _is_remote_prefix,
        _packed_byte_shape_and_size,
        _raw_bytes_to_host_np,
        _read_object_bytes,
        _read_small_object,
        _write_object,
    )

    t0 = time.perf_counter()
    eff_bundle_thr = DEFAULT_BUNDLE_THRESHOLD_BYTES if bundle_threshold_bytes is None else int(bundle_threshold_bytes)
    eff_max_chunk = DEFAULT_MAX_CHUNK_BYTES if max_chunk_bytes is None else int(max_chunk_bytes)

    src_manifest = json.loads(_read_small_object(src_ckpt, MANIFEST_FILENAME).decode("utf-8"))
    fmt = src_manifest.get("format_version")
    if fmt != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Incompatible source format_version={fmt!r}; expected {CHECKPOINT_FORMAT_VERSION!r}")
    if str(src_manifest.get("moe_sharding")) != "tp4":
        raise ValueError(
            f"Expected source moe_sharding='tp4' for Mixed W3/W4 conversion, got {src_manifest.get('moe_sharding')!r}"
        )
    num_chips = int(src_manifest["num_chips"])
    ms = dict(src_manifest["main_scalars"])
    group_size_w4 = int(ms["group_size"])

    tensors_by_name: dict[str, dict[str, Any]] = {t["name"]: t for t in src_manifest["tensors"]}
    moe_src_names = ("main.moe.w_gu_i4", "main.moe.w_gu_sc", "main.moe.w_dn_i4", "main.moe.w_dn_sc")
    for req_name in moe_src_names:
        if req_name not in tensors_by_name or not tensors_by_name[req_name].get("present", True):
            raise ValueError(f"Source checkpoint missing required W4 TP4 MoE tensor {req_name!r}")

    gu_i4_desc = tensors_by_name["main.moe.w_gu_i4"]
    dn_i4_desc = tensors_by_name["main.moe.w_dn_i4"]
    gu_sc_desc = tensors_by_name["main.moe.w_gu_sc"]
    dn_sc_desc = tensors_by_name["main.moe.w_dn_sc"]

    num_layers, num_experts, k_dim, n_gu = (int(x) for x in gu_i4_desc["per_chip_shape"])
    _, _, i_loc, d_dim = (int(x) for x in dn_i4_desc["per_chip_shape"])
    if num_layers % 6 != 0:
        raise ValueError(f"Expected num_layers divisible by 6, got {num_layers}")
    num_blocks = num_layers // 6
    swa_layers = [blk * 6 + sub for blk in range(num_blocks) for sub in range(5)]
    glob_layers = [blk * 6 + 5 for blk in range(num_blocks)]

    rc = load_routing_counts(routing_counts_path) if routing_counts_path else None
    if calib_hessians_path:
        h_in, x_cal, h_mid, mid_cal = load_calib_archive(calib_hessians_path)
    else:
        h_in = x_cal = h_mid = mid_cal = None

    b_set = {int(x) for x in boundary_layers if 0 <= int(x) < num_layers}
    boundary_idx = [l_idx for l_idx in range(num_layers) if l_idx in b_set]
    middle_idx = [l_idx for l_idx in range(num_layers) if l_idx not in b_set]
    k_hot = max(0, min(int(e_hot), num_experts))
    e_cold = num_experts - k_hot

    perms = np.zeros((num_layers, num_experts), dtype=np.int32)
    layer_is_boundary_np = np.zeros((num_layers,), dtype=np.bool_)
    layer_bank_idx_np = np.zeros((num_layers,), dtype=np.int32)
    b_pos = 0
    m_pos = 0
    for l_idx in range(num_layers):
        if l_idx in b_set:
            perms[l_idx] = np.arange(num_experts, dtype=np.int32)
            layer_is_boundary_np[l_idx] = True
            layer_bank_idx_np[l_idx] = b_pos
            b_pos += 1
        else:
            if rc is not None:
                p_l, _ = plan_hot_cold_expert_permutation(rc[l_idx], e_hot=k_hot)
            else:
                p_l = np.arange(num_experts, dtype=np.int32)
            perms[l_idx] = p_l
            layer_is_boundary_np[l_idx] = False
            layer_bank_idx_np[l_idx] = m_pos
            m_pos += 1

    perm_sha = compute_expert_permutation_sha256(perms)
    u_inv_in_by_layer = _precompute_shared_u_inv_in_by_layer(
        middle_idx, h_in, x_cal, damp_ratio=damp_ratio
    )
    chip_down_calibs = [
        _resolve_chip_down_calib(
            h_mid,
            mid_cal,
            chip_idx=c,
            num_chips=num_chips,
            i_loc=i_loc,
            num_experts=num_experts,
        )
        for c in range(num_chips)
    ]
    calib_summary = _calibration_status_summary(middle_idx, h_in, x_cal, h_mid, mid_cal)

    total_bytes = 0
    num_objects = 0

    # Package source tokenizer (works for local dirs, gs://, and https:// sources).
    has_tokenizer = False
    if src_manifest.get("has_tokenizer"):
        tok_rel = str(src_manifest.get("tokenizer_path") or TOKENIZER_FILENAME)
        tok_bytes = _read_small_object(src_ckpt, tok_rel)
        total_bytes += _write_object(dst_ckpt, TOKENIZER_FILENAME, tok_bytes, content_type="application/json")
        num_objects += 1
        has_tokenizer = True
    elif not _is_remote_prefix(src_ckpt):
        src_tok = Path(src_ckpt) / TOKENIZER_FILENAME
        if src_tok.is_file():
            tok_bytes = src_tok.read_bytes()
            total_bytes += _write_object(dst_ckpt, TOKENIZER_FILENAME, tok_bytes, content_type="application/json")
            num_objects += 1
            has_tokenizer = True

    router_layer_map: dict[str, list[int]] = {
        "main.swa.router_w": swa_layers,
        "main.swa.router_bias": swa_layers,
        "main.swa.router_w_sc": swa_layers,
        "main.glob.router_w": glob_layers,
        "main.glob.router_bias": glob_layers,
        "main.glob.router_w_sc": glob_layers,
    }

    def _permute_router_np(arr: np.ndarray, layer_ids: Sequence[int], lo: int) -> np.ndarray:
        out = np.empty_like(arr)
        for rel_i in range(arr.shape[0]):
            out[rel_i] = np.take(arr[rel_i], perms[layer_ids[lo + rel_i]], axis=-1)
        return np.ascontiguousarray(out)

    def _write_obj_and_meta(rel_path: str, buf: bytes | bytearray | memoryview | np.ndarray) -> tuple[int, str]:
        nonlocal total_bytes, num_objects
        mv = memoryview(buf).cast("B")
        digest = hashlib.sha256(mv).hexdigest()
        written = _write_object(dst_ckpt, rel_path, mv)
        total_bytes += written
        num_objects += 1
        return written, digest

    # Destination tensor metadata & per-chip bundle accumulators.
    dst_bundle_bufs: list[bytearray] = [bytearray() for _ in range(num_chips)]
    dst_bundle_entries: list[dict[str, Any]] = []
    dst_chunked_entries: list[dict[str, Any]] = []
    dst_null_entries: list[dict[str, Any]] = []

    def _append_bundle_slice(c: int, data: bytes | bytearray | memoryview | np.ndarray) -> int:
        buf = dst_bundle_bufs[c]
        pad = (-len(buf)) % BUNDLE_ALIGN_BYTES
        if pad:
            buf.extend(b"\x00" * pad)
        off = len(buf)
        buf.extend(memoryview(data).cast("B"))
        return off

    # 1) Copy & permute non-MoE chunked tensors one chunk at a time (bounded RAM).
    for desc in src_manifest["tensors"]:
        name = str(desc["name"])
        if name.startswith("main.moe."):
            continue
        if not desc.get("present", True):
            dst_null_entries.append({"name": name, "present": False})
            continue
        if desc["storage"] != "chunked":
            continue
        dtype_name = str(desc["dtype"])
        new_chunks: list[dict[str, Any]] = []
        r_layers = router_layer_map.get(name)
        for ch in desc["chunks"]:
            lo, hi = int(ch["start"]), int(ch["end"])
            slice_shape = tuple(int(x) for x in ch["slice_shape"])
            new_objs: list[dict[str, Any]] = []
            for obj in ch["objects"]:
                raw = _read_object_bytes(src_ckpt, str(obj["path"]), int(obj["nbytes"]))
                if r_layers is not None:
                    arr_np = _raw_bytes_to_host_np(raw, slice_shape, dtype_name)
                    perm_np = _permute_router_np(arr_np, r_layers, lo)
                    written, digest = _write_obj_and_meta(str(obj["path"]), perm_np)
                    del arr_np, perm_np
                else:
                    written, digest = _write_obj_and_meta(str(obj["path"]), raw)
                del raw
                new_objs.append({"chip": int(obj["chip"]), "path": str(obj["path"]), "nbytes": written, "sha256": digest})
            new_chunks.append(
                {
                    "start": lo,
                    "end": hi,
                    "slice_shape": list(slice_shape),
                    "nbytes_per_chip": int(ch["nbytes_per_chip"]),
                    "objects": new_objs,
                }
            )
        dst_chunked_entries.append(
            {
                "name": name,
                "present": True,
                "storage": "chunked",
                "per_chip_shape": list(desc["per_chip_shape"]),
                "dtype": dtype_name,
                "storage_encoding": str(desc["storage_encoding"]),
                "nbytes_per_chip": int(desc["nbytes_per_chip"]),
                "chunks": new_chunks,
            }
        )

    # 2) Prepare Mixed W3/W4 bank descriptors & chunk plans.
    gu_sc_rows = int(gu_sc_desc["per_chip_shape"][2])
    dn_sc_rows = int(dn_sc_desc["per_chip_shape"][2])
    w3_gu_packed_k = (k_dim * 3) // 8
    w3_dn_packed_k = (i_loc * 3) // 8
    w3_gu_sc_rows = ((k_dim // W3_GROUP_SIZE + 7) // 8) * 8
    w3_dn_sc_rows = ((i_loc // W3_GROUP_SIZE + 7) // 8) * 8

    moe_bank_specs: list[tuple[str, tuple[int, ...], str]] = [
        ("main.moe.w4_boundary.w_gu_i4", (len(boundary_idx), num_experts, k_dim, n_gu), "int4"),
        ("main.moe.w4_boundary.w_gu_sc", (len(boundary_idx), num_experts, gu_sc_rows, n_gu), "bfloat16"),
        ("main.moe.w4_boundary.w_dn_i4", (len(boundary_idx), num_experts, i_loc, d_dim), "int4"),
        ("main.moe.w4_boundary.w_dn_sc", (len(boundary_idx), num_experts, dn_sc_rows, d_dim), "bfloat16"),
        ("main.moe.w4_hot.w_gu_i4", (len(middle_idx), k_hot, k_dim, n_gu), "int4"),
        ("main.moe.w4_hot.w_gu_sc", (len(middle_idx), k_hot, gu_sc_rows, n_gu), "bfloat16"),
        ("main.moe.w4_hot.w_dn_i4", (len(middle_idx), k_hot, i_loc, d_dim), "int4"),
        ("main.moe.w4_hot.w_dn_sc", (len(middle_idx), k_hot, dn_sc_rows, d_dim), "bfloat16"),
        ("main.moe.w3_cold.w_gu_u8", (len(middle_idx), e_cold, w3_gu_packed_k, n_gu), "uint8"),
        ("main.moe.w3_cold.w_gu_sc", (len(middle_idx), e_cold, w3_gu_sc_rows, n_gu), "bfloat16"),
        ("main.moe.w3_cold.w_dn_u8", (len(middle_idx), e_cold, w3_dn_packed_k, d_dim), "uint8"),
        ("main.moe.w3_cold.w_dn_sc", (len(middle_idx), e_cold, w3_dn_sc_rows, d_dim), "bfloat16"),
    ]

    moe_meta_by_name: dict[str, dict[str, Any]] = {}
    moe_slices_by_name: dict[str, list[tuple[int, int]]] = {}
    for name, per_chip_shape, dt_name in moe_bank_specs:
        _, nbytes_pc, enc = _packed_byte_shape_and_size(per_chip_shape, dt_name)
        if nbytes_pc <= eff_bundle_thr or len(per_chip_shape) == 0 or per_chip_shape[0] == 0:
            moe_meta_by_name[name] = {
                "name": name,
                "present": True,
                "storage": "bundle",
                "per_chip_shape": list(per_chip_shape),
                "dtype": dt_name,
                "storage_encoding": enc,
                "nbytes_per_chip": nbytes_pc,
                "offsets_by_chip": [0] * num_chips,
            }
            moe_slices_by_name[name] = []
        else:
            slices = _choose_axis0_slices(per_chip_shape, nbytes_pc, eff_max_chunk)
            chunks_meta = []
            for lo, hi in slices:
                sl_shape = (hi - lo,) + per_chip_shape[1:]
                _, sl_nbytes, _ = _packed_byte_shape_and_size(sl_shape, dt_name)
                chunks_meta.append(
                    {
                        "start": lo,
                        "end": hi,
                        "slice_shape": list(sl_shape),
                        "nbytes_per_chip": sl_nbytes,
                        "objects": [None] * num_chips,
                    }
                )
            moe_meta_by_name[name] = {
                "name": name,
                "present": True,
                "storage": "chunked",
                "per_chip_shape": list(per_chip_shape),
                "dtype": dt_name,
                "storage_encoding": enc,
                "nbytes_per_chip": nbytes_pc,
                "chunks": chunks_meta,
            }
            moe_slices_by_name[name] = slices

    # Record non-MoE bundle metadata shells (filled chip-by-chip below).
    non_moe_bundle_descs = [
        d for d in src_manifest["tensors"]
        if d.get("present", True) and d["storage"] == "bundle" and not str(d["name"]).startswith("main.moe.")
    ]
    non_moe_bundle_out: list[dict[str, Any]] = [
        {
            "name": str(d["name"]),
            "present": True,
            "storage": "bundle",
            "per_chip_shape": list(d["per_chip_shape"]),
            "dtype": str(d["dtype"]),
            "storage_encoding": str(d["storage_encoding"]),
            "nbytes_per_chip": int(d["nbytes_per_chip"]),
            "offsets_by_chip": [0] * num_chips,
        }
        for d in non_moe_bundle_descs
    ]

    lib_desc_meta = {
        "name": "main.moe.layer_is_boundary",
        "present": True,
        "storage": "bundle",
        "per_chip_shape": [num_layers],
        "dtype": "bool",
        "storage_encoding": "raw",
        "nbytes_per_chip": int(layer_is_boundary_np.nbytes),
        "offsets_by_chip": [0] * num_chips,
    }
    lbi_desc_meta = {
        "name": "main.moe.layer_bank_idx",
        "present": True,
        "storage": "bundle",
        "per_chip_shape": [num_layers],
        "dtype": "int32",
        "storage_encoding": "raw",
        "nbytes_per_chip": int(layer_bank_idx_np.nbytes),
        "offsets_by_chip": [0] * num_chips,
    }

    src_bundle_by_chip = {int(b["chip"]): b for b in src_manifest["bundle_files"]}

    # 3) Stream ONE chip at a time, ONE MoE layer at a time (bounded host RAM, 0 TPU HBM).
    for c in range(num_chips):
        b_info = src_bundle_by_chip[c]
        src_bundle_raw = _read_object_bytes(src_ckpt, str(b_info["path"]), int(b_info["nbytes"]))

        # Copy & permute non-MoE bundled tensors for chip `c`.
        for src_d, dst_d in zip(non_moe_bundle_descs, non_moe_bundle_out):
            t_name = str(src_d["name"])
            off = int(src_d["offsets_by_chip"][c])
            nb = int(src_d["nbytes_per_chip"])
            sl_mv = memoryview(src_bundle_raw)[off : off + nb]
            r_layers = router_layer_map.get(t_name)
            if r_layers is not None:
                shape_t = tuple(int(x) for x in src_d["per_chip_shape"])
                arr_np = _raw_bytes_to_host_np(sl_mv, shape_t, str(src_d["dtype"]))
                perm_np = _permute_router_np(arr_np, r_layers, 0)
                dst_d["offsets_by_chip"][c] = _append_bundle_slice(c, perm_np)
                del arr_np, perm_np
            else:
                dst_d["offsets_by_chip"][c] = _append_bundle_slice(c, sl_mv)
            sl_mv.release()

        lib_desc_meta["offsets_by_chip"][c] = _append_bundle_slice(c, layer_is_boundary_np)
        lbi_desc_meta["offsets_by_chip"][c] = _append_bundle_slice(c, layer_bank_idx_np)

        # Single-chunk LRU cache per source MoE tensor for chip `c`.
        src_chunk_cache: dict[str, tuple[int, int, np.ndarray]] = {}

        def _get_src_moe_layer(desc: dict[str, Any], l_idx: int) -> np.ndarray:
            t_name = str(desc["name"])
            dt_name = str(desc["dtype"])
            if desc["storage"] == "bundle":
                cached = src_chunk_cache.get(t_name)
                if cached is None:
                    off = int(desc["offsets_by_chip"][c])
                    nb = int(desc["nbytes_per_chip"])
                    shape_t = tuple(int(x) for x in desc["per_chip_shape"])
                    arr_full = _raw_bytes_to_host_np(
                        memoryview(src_bundle_raw)[off : off + nb], shape_t, dt_name
                    )
                    cached = (0, shape_t[0], arr_full)
                    src_chunk_cache[t_name] = cached
                return cached[2][l_idx]
            cached = src_chunk_cache.get(t_name)
            if cached is not None and cached[0] <= l_idx < cached[1]:
                return cached[2][l_idx - cached[0]]
            # Evict previous chunk before reading the next chunk.
            src_chunk_cache.pop(t_name, None)
            for ch in desc["chunks"]:
                lo, hi = int(ch["start"]), int(ch["end"])
                if lo <= l_idx < hi:
                    obj = next(o for o in ch["objects"] if int(o["chip"]) == c)
                    raw_ch = _read_object_bytes(src_ckpt, str(obj["path"]), int(obj["nbytes"]))
                    sl_shape = tuple(int(x) for x in ch["slice_shape"])
                    arr_ch = _raw_bytes_to_host_np(raw_ch, sl_shape, dt_name).copy()
                    del raw_ch
                    src_chunk_cache[t_name] = (lo, hi, arr_ch)
                    return arr_ch[l_idx - lo]
            raise IndexError(f"Layer {l_idx} not found in source chunks for {t_name}")

        # Per-tensor bounded chunk/bundle accumulators for chip `c`.
        chunk_acc: dict[str, list[np.ndarray]] = {name: [] for name, _, _ in moe_bank_specs}
        chunk_idx_ptr: dict[str, int] = {name: 0 for name, _, _ in moe_bank_specs}

        def _emit_moe_layer(name: str, layer_arr: np.ndarray) -> None:
            meta = moe_meta_by_name[name]
            acc = chunk_acc[name]
            acc.append(np.ascontiguousarray(layer_arr))
            if meta["storage"] == "chunked":
                slices = moe_slices_by_name[name]
                ci = chunk_idx_ptr[name]
                lo, hi = slices[ci]
                if len(acc) == (hi - lo):
                    stacked = np.ascontiguousarray(np.stack(acc, axis=0))
                    acc.clear()
                    safe_name = name.replace(".", "_")
                    rel_obj = f"chip{c}/{safe_name}_s{lo:04d}_{hi:04d}.bin"
                    written, digest = _write_obj_and_meta(rel_obj, stacked)
                    meta["chunks"][ci]["objects"][c] = {
                        "chip": c,
                        "path": rel_obj,
                        "nbytes": written,
                        "sha256": digest,
                    }
                    del stacked
                    chunk_idx_ptr[name] = ci + 1

        h_mid_c, mid_cal_c = chip_down_calibs[c]
        for l_idx in range(num_layers):
            gu_i4_l = _get_src_moe_layer(gu_i4_desc, l_idx)
            gu_sc_l = _get_src_moe_layer(gu_sc_desc, l_idx)
            dn_i4_l = _get_src_moe_layer(dn_i4_desc, l_idx)
            dn_sc_l = _get_src_moe_layer(dn_sc_desc, l_idx)

            if l_idx in b_set:
                _emit_moe_layer("main.moe.w4_boundary.w_gu_i4", gu_i4_l)
                _emit_moe_layer("main.moe.w4_boundary.w_gu_sc", gu_sc_l)
                _emit_moe_layer("main.moe.w4_boundary.w_dn_i4", dn_i4_l)
                _emit_moe_layer("main.moe.w4_boundary.w_dn_sc", dn_sc_l)
            else:
                perm_l = perms[l_idx]
                hot_ids = perm_l[:k_hot]
                cold_ids = perm_l[k_hot:]
                # Hot W4 experts: gather directly on packed bytes along expert axis 0 (bit-exact!).
                _emit_moe_layer("main.moe.w4_hot.w_gu_i4", gu_i4_l[hot_ids])
                _emit_moe_layer("main.moe.w4_hot.w_gu_sc", gu_sc_l[hot_ids])
                _emit_moe_layer("main.moe.w4_hot.w_dn_i4", dn_i4_l[hot_ids])
                _emit_moe_layer("main.moe.w4_hot.w_dn_sc", dn_sc_l[hot_ids])

                # Cold W3 experts: unpack only this layer's cold experts, dequantize, and W3-quantize!
                if e_cold > 0:
                    cold_gu_i8 = _unpack_int4_u8_np(gu_i4_l[cold_ids], n_gu)
                    cold_dn_i8 = _unpack_int4_u8_np(dn_i4_l[cold_ids], d_dim)
                    cold_gu_sc = gu_sc_l[cold_ids].view(ml_dtypes.bfloat16)
                    cold_dn_sc = dn_sc_l[cold_ids].view(ml_dtypes.bfloat16)
                    w_gu_f, w_dn_f = dequantize_w4a8_tp4_gu_dn_np(
                        cold_gu_i8, cold_gu_sc, cold_dn_i8, cold_dn_sc, group_size=group_size_w4
                    )
                    del cold_gu_i8, cold_dn_i8, cold_gu_sc, cold_dn_sc
                else:
                    w_gu_f = np.zeros((0, k_dim, n_gu), dtype=np.float32)
                    w_dn_f = np.zeros((0, i_loc, d_dim), dtype=np.float32)

                def _sel_rank3(d_map: dict[int, np.ndarray] | None) -> np.ndarray | None:
                    if not d_map or l_idx not in d_map:
                        return None
                    arr = np.asarray(d_map[l_idx], dtype=np.float64)
                    return arr[cold_ids] if arr.ndim == 3 else arr

                w3_gu_u8, w3_gu_sc, w3_dn_u8, w3_dn_sc = _quantize_cold_layer_np(
                    w_gu_f,
                    w_dn_f,
                    h_in=_sel_rank3(h_in),
                    x_calib=_sel_rank3(x_cal),
                    h_mid=_sel_rank3(h_mid_c),
                    mid_calib=_sel_rank3(mid_cal_c),
                    u_inv_in=u_inv_in_by_layer.get(l_idx),
                    damp_ratio=damp_ratio,
                )
                del w_gu_f, w_dn_f
                _emit_moe_layer("main.moe.w3_cold.w_gu_u8", w3_gu_u8)
                _emit_moe_layer("main.moe.w3_cold.w_gu_sc", w3_gu_sc)
                _emit_moe_layer("main.moe.w3_cold.w_dn_u8", w3_dn_u8)
                _emit_moe_layer("main.moe.w3_cold.w_dn_sc", w3_dn_sc)
                del w3_gu_u8, w3_gu_sc, w3_dn_u8, w3_dn_sc

        # Flush any bundled Mixed W3/W4 bank tensors for chip `c`.
        for name, per_chip_shape, dt_name in moe_bank_specs:
            meta = moe_meta_by_name[name]
            if meta["storage"] == "bundle":
                acc = chunk_acc[name]
                if acc:
                    stacked = np.ascontiguousarray(np.stack(acc, axis=0))
                    acc.clear()
                else:
                    storage_shape, _, _ = _packed_byte_shape_and_size(per_chip_shape, dt_name)
                    dt_map = {"int4": np.uint8, "uint8": np.uint8, "bfloat16": np.uint16}
                    stacked = np.zeros(storage_shape, dtype=dt_map[dt_name])
                meta["offsets_by_chip"][c] = _append_bundle_slice(c, stacked)
                del stacked

        src_chunk_cache.clear()
        src_bundle_raw = b""
        gc.collect()

    # 4) Write per-chip `bundle.bin` objects and finalize `manifest.json` LAST.
    bundle_files: list[dict[str, Any]] = []
    for c in range(num_chips):
        rel_obj = f"chip{c}/bundle.bin"
        written, digest = _write_obj_and_meta(rel_obj, dst_bundle_bufs[c])
        bundle_files.append({"chip": c, "path": rel_obj, "nbytes": written, "sha256": digest})
        dst_bundle_bufs[c].clear()

    for name, _, _ in moe_bank_specs:
        meta = moe_meta_by_name[name]
        if meta["storage"] == "bundle":
            dst_bundle_entries.append(meta)
        else:
            dst_chunked_entries.append(meta)
    dst_bundle_entries.extend(non_moe_bundle_out)
    dst_bundle_entries.extend([lib_desc_meta, lbi_desc_meta])

    ms["expert_permutation_sha256"] = perm_sha
    dst_manifest: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "layout_version": LAYOUT_VERSION,
        "quantizer_revision": QUANTIZER_REVISION,
        "expert_permutation_sha256": perm_sha,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_chips": num_chips,
        "moe_sharding": "mixed_w3w4_tp4",
        "has_dspark": bool(src_manifest.get("has_dspark", False)),
        "has_tokenizer": has_tokenizer,
        "tokenizer_path": TOKENIZER_FILENAME if has_tokenizer else None,
        "source_main": src_ckpt,
        "source_dspark": src_manifest.get("source_dspark"),
        "total_weight_bytes": total_bytes,
        "bundle_files": bundle_files,
        "main_scalars": ms,
        "dspark_scalars": src_manifest.get("dspark_scalars"),
        "tensors": dst_bundle_entries + dst_chunked_entries + dst_null_entries,
        "calibration_summary": calib_summary,
    }
    manifest_bytes = json.dumps(dst_manifest, indent=2, sort_keys=True).encode("utf-8")
    total_bytes += _write_object(dst_ckpt, MANIFEST_FILENAME, manifest_bytes, content_type="application/json")
    num_objects += 1

    elapsed_s = time.perf_counter() - t0
    savings = compute_mixed_w3w4_hbm_savings_bytes(
        num_layers=num_layers,
        num_experts=num_experts,
        k_dim=k_dim,
        i_loc=i_loc,
        e_hot_middle=k_hot,
        num_boundary_layers=len(boundary_idx),
        w4_group_size=group_size_w4,
    )
    return {
        "mode": "convert_sharded_checkpoint",
        "src_ckpt": src_ckpt,
        "dst_ckpt": dst_ckpt,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "e_hot_middle": k_hot,
        "boundary_layers": boundary_idx,
        "expert_permutation_sha256": perm_sha,
        "has_tokenizer": has_tokenizer,
        **calib_summary,
        "avg_bits_per_weight": round(savings["avg_bits_per_weight"], 3),
        "net_saved_gib_per_chip": round(savings["net_saved_gib_per_chip"], 4),
        "net_saved_gib_4chips": round(savings["net_saved_gib_4chips"], 4),
        "saved_total_bytes": int(total_bytes),
        "saved_num_objects": int(num_objects),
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
