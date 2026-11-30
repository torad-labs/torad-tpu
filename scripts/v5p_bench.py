#!/usr/bin/env python3
"""Turnkey Cloud TPU v5p-8 readiness, MaxKernel registration, and benchmark runner for Inkling 2 Small.

Modes:
  --check-env     Inspect live JAX devices, TPU chip count / HBM3 capacity, and MaxKernel
                  `tpu_config.json` registration status.
  --register      Register an ALREADY-CREATED Cloud TPU VM with MaxKernel via
                  `tpu_client.py --add_tpu` (never creates or bills a VM).
  --bench-kernels Benchmark all Inkling 2 Small Pallas TPU v5p kernels with warmup,
                  median/p95 latency, achieved GB/s, % of v5p HBM3 roofline, and optional
                  `--xprof-dir` trace capture.
  --bench-layer   Benchmark the full Inkling 2 Small single-layer decode harness (local SWA
                  + global full-attention), automatically using 4-chip `shard_map` with
                  `lax.psum` when 4 TPU v5p chips are present (or `--single-chip`).
  --dry-run       $0 local CPU summary: environment status, 48-layer TPU v5p-8 HBM3 memory
                  & latency/tok/s roofline budget, and per-kernel MaxKernel command plan
                  for every `models/inkling2_small/ref/*.py` reference op.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# Ensure repo root is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np

from harness.roofline import roofline_report
from models.inkling2_small.decoder_layer import (
    expected_active_experts_per_chip,
    format_v5p8_roofline_summary,
    inkling2_decode_layer_pallas,
    layer_roofline_budget,
    make_random_layer_state,
    make_random_layer_weights,
)
from models.inkling2_small.kernels.attn_prologue import attn_prologue_decode_pallas
from models.inkling2_small.kernels.block_attn_res import block_attn_res_pallas
from models.inkling2_small.kernels.layer_sconv import layer_sconv_decode_pallas
from models.inkling2_small.kernels.moe_3bit_gate_up_situ import (
    moe_3bit_gate_up_situ_pallas,
)
from models.inkling2_small.kernels.moe_4bit_down import moe_4bit_down_pallas
from models.inkling2_small.kernels.rel_paged_attention import (
    rel_paged_near_decode_pallas,
)
from models.inkling2_small.ref import (
    attn_prologue as ref_attn_prologue,
    block_attn_res as ref_block_attn_res,
    layer_sconv as ref_layer_sconv,
    moe_3bit_gate_up_situ as ref_moe_3bit,
    moe_4bit_down as ref_moe_4bit,
    rel_paged_attention as ref_rel_paged,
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
    SCONV_KERNEL_SIZE,
    V5P_HBM_GB_S_PER_CHIP,
    V5P_HBM_GIB_PER_CHIP,
    V5P_NUM_CHIPS,
)

MAXKERNEL_DIR = Path.home() / ".local/share/accelerator-agents/maxkernel/claude-code"
MAXKERNEL_TPU_CLIENT = MAXKERNEL_DIR / "tools/tpu_client.py"
MAXKERNEL_TPU_CONFIG = MAXKERNEL_DIR / "tpu_config.json"
MAXKERNEL_PYTHON = Path.home() / "maxkernel_venv/bin/python"
REF_DIR = REPO_ROOT / "models/inkling2_small/ref"


# ---------------------------------------------------------------------------
# 1. Environment & MaxKernel registration inspection
# ---------------------------------------------------------------------------
def inspect_environment(tpu_config_path: Path = MAXKERNEL_TPU_CONFIG) -> dict[str, Any]:
    """Inspect active JAX backend, TPU chip count, HBM3 stats, and MaxKernel config."""
    devices = jax.devices()
    backend = jax.default_backend()
    device_kinds = sorted({getattr(d, "device_kind", str(d)) for d in devices})
    is_tpu = backend == "tpu"

    hbm_gib_per_chip: float | None = None
    if is_tpu and devices:
        try:
            stats = devices[0].memory_stats()
            if stats and "bytes_limit" in stats:
                hbm_gib_per_chip = float(stats["bytes_limit"]) / (1024**3)
        except Exception:
            hbm_gib_per_chip = None

    registered_tpus: list[dict[str, Any]] = []
    config_exists = tpu_config_path.exists()
    config_error: str | None = None
    if config_exists:
        try:
            raw = json.loads(tpu_config_path.read_text())
            if isinstance(raw, dict) and isinstance(raw.get("tpus"), list):
                registered_tpus = raw["tpus"]
            elif isinstance(raw, dict) and raw:
                registered_tpus = [raw]
            elif isinstance(raw, list):
                registered_tpus = raw
        except Exception as exc:
            config_error = str(exc)

    return {
        "jax_version": jax.__version__,
        "backend": backend,
        "is_tpu": is_tpu,
        "num_devices": len(devices),
        "device_kinds": device_kinds,
        "hbm_gib_per_chip": hbm_gib_per_chip,
        "tpu_client_exists": MAXKERNEL_TPU_CLIENT.exists(),
        "tpu_config_path": str(tpu_config_path),
        "tpu_config_exists": config_exists,
        "tpu_config_error": config_error,
        "registered_tpus": registered_tpus,
    }


def print_env_report(info: dict[str, Any]) -> None:
    print("=== TPU v5p Environment & MaxKernel Readiness ===")
    print(f"  JAX version        : {info['jax_version']}")
    print(f"  Active backend     : {info['backend']} ({info['num_devices']} device(s))")
    print(f"  Device kind(s)     : {', '.join(info['device_kinds'])}")
    if info["is_tpu"]:
        hbm = info["hbm_gib_per_chip"]
        if hbm is not None:
            print(
                f"  Live HBM/device    : {hbm:.1f} GiB "
                f"({hbm * info['num_devices']:.1f} GiB cluster)"
            )
        ready_4chip = info["num_devices"] >= V5P_NUM_CHIPS
        print(
            f"  v5p-8 4-chip ready : {'YES' if ready_4chip else 'PARTIAL'} "
            f"(target={V5P_NUM_CHIPS} chips x {V5P_HBM_GIB_PER_CHIP:.0f} GiB = "
            f"{V5P_NUM_CHIPS * V5P_HBM_GIB_PER_CHIP:.0f} GiB HBM3)"
        )
    else:
        print(
            f"  Live TPU attached  : NO (CPU-only host; target is v5p-8 = "
            f"{V5P_NUM_CHIPS} chips x {V5P_HBM_GIB_PER_CHIP:.0f} GiB = "
            f"{V5P_NUM_CHIPS * V5P_HBM_GIB_PER_CHIP:.0f} GiB HBM3)"
        )

    print(
        f"  MaxKernel client   : {'FOUND' if info['tpu_client_exists'] else 'MISSING'} "
        f"({MAXKERNEL_TPU_CLIENT})"
    )
    if info["tpu_config_error"]:
        print(f"  MaxKernel config   : ERROR reading {info['tpu_config_path']}: {info['tpu_config_error']}")
    elif not info["tpu_config_exists"]:
        print(f"  MaxKernel config   : NOT REGISTERED ({info['tpu_config_path']} not found)")
    else:
        tpus = info["registered_tpus"]
        print(f"  MaxKernel config   : {len(tpus)} TPU entry(ies) in {info['tpu_config_path']}")
        for idx, entry in enumerate(tpus):
            name = entry.get("tpu_name", entry.get("mode", "unknown"))
            zone = entry.get("zone", "-")
            proj = entry.get("project", "-")
            ver = entry.get("tpu_version", "unverified")
            verified = entry.get("tpu_spec_verified", False)
            print(f"    [{idx}] name={name} zone={zone} project={proj} version={ver} verified={verified}")


# ---------------------------------------------------------------------------
# 2. MaxKernel TPU VM registration (never creates or bills a VM!)
# ---------------------------------------------------------------------------
def build_register_command(tpu_name: str, zone: str, project: str) -> list[str]:
    payload = json.dumps({"tpu_name": tpu_name, "zone": zone, "project": project})
    python_bin = str(MAXKERNEL_PYTHON if MAXKERNEL_PYTHON.exists() else Path(sys.executable))
    return [python_bin, str(MAXKERNEL_TPU_CLIENT), "--add_tpu", payload]


def run_register(
    tpu_name: str,
    zone: str,
    project: str,
    *,
    print_only: bool = False,
) -> int:
    cmd = build_register_command(tpu_name, zone, project)
    quoted = " ".join(f"'{c}'" if ("{" in c or " " in c) else c for c in cmd)
    print("=== MaxKernel Cloud TPU Registration (attaches to existing VM; zero VM creation) ===")
    print(f"  Command:\n    {quoted}")
    if print_only:
        print("  [--print-only/--dry-run] Command not executed.")
        return 0
    if not MAXKERNEL_TPU_CLIENT.exists():
        print(f"  ERROR: MaxKernel tpu_client.py not found at {MAXKERNEL_TPU_CLIENT}", file=sys.stderr)
        return 1
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


# ---------------------------------------------------------------------------
# 3. Timing & XProf utilities
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BenchStats:
    name: str
    median_us: float
    p95_us: float
    hbm_bytes: int
    flops: int
    roofline_floor_us: float
    achieved_gb_s: float
    pct_roofline: float

    def row(self) -> str:
        return (
            f"  {self.name:<32s} | med={self.median_us:8.2f} us | p95={self.p95_us:8.2f} us | "
            f"{self.achieved_gb_s:7.1f} GB/s | floor={self.roofline_floor_us:6.2f} us | "
            f"{self.pct_roofline:5.1f}% v5p"
        )


def _block_tree(tree: Any) -> None:
    jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
        tree,
    )


def benchmark_fn(
    name: str,
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    hbm_bytes: int,
    flops: int,
    warmup: int = 5,
    iters: int = 50,
    xprof_dir: str | None = None,
) -> BenchStats:
    """JIT-compile, warmup, benchmark, and optionally capture an XProf trace."""
    jitted = jax.jit(fn)
    for _ in range(warmup):
        _block_tree(jitted(*args))

    if xprof_dir:
        trace_path = os.path.join(xprof_dir, name.replace(" ", "_").replace("/", "_"))
        os.makedirs(trace_path, exist_ok=True)
        with jax.profiler.trace(trace_path):
            for _ in range(min(5, iters)):
                _block_tree(jitted(*args))

    times_us = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        out = jitted(*args)
        _block_tree(out)
        times_us[i] = (time.perf_counter() - t0) * 1e6

    med_us = float(np.median(times_us))
    p95_us = float(np.percentile(times_us, 95))
    roof = roofline_report(flops, hbm_bytes, target="v5p")
    achieved_gb_s = (hbm_bytes / (med_us * 1e-6)) / 1e9 if med_us > 0 else 0.0
    pct_roof = (roof.floor_us / med_us) * 100.0 if med_us > 0 else 0.0
    return BenchStats(
        name=name,
        median_us=med_us,
        p95_us=p95_us,
        hbm_bytes=hbm_bytes,
        flops=flops,
        roofline_floor_us=roof.floor_us,
        achieved_gb_s=achieved_gb_s,
        pct_roofline=pct_roof,
    )


# ---------------------------------------------------------------------------
# 4. Individual Pallas kernel benchmark suite (real TPU v5p)
# ---------------------------------------------------------------------------
def run_kernel_benchmarks(
    *,
    warmup: int = 5,
    iters: int = 50,
    xprof_dir: str | None = None,
    allow_cpu: bool = False,
) -> int:
    if jax.default_backend() != "tpu" and not allow_cpu:
        print(
            "No TPU attached (backend=cpu). Pass --dry-run for $0 roofline & command plan, "
            "or --allow-cpu to smoke-run on CPU."
        )
        return 1

    print(
        f"=== Inkling 2 Small Pallas Kernel Benchmarks "
        f"(backend={jax.default_backend()}, warmup={warmup}, iters={iters}) ==="
    )
    results: list[BenchStats] = []

    # 1. Block AttnRes (T=32, N_STACK=8, D=4608, fused addend + RMSNorm)
    t_ar = 32
    n_stack = ref_block_attn_res.MAX_ATTN_RES_STACK
    ar_in = ref_block_attn_res.get_inputs(num_tokens=t_ar, n_stack=n_stack, hidden_size=HIDDEN_SIZE)
    ar_bytes = (n_stack + 3) * t_ar * HIDDEN_SIZE * 2 + 2 * HIDDEN_SIZE * 2
    ar_flops = t_ar * ((n_stack + 1) * 6 * HIDDEN_SIZE + 4 * HIDDEN_SIZE)
    results.append(
        benchmark_fn(
            "block_attn_res (T=32,S=8)",
            lambda s, l, q, a, w: block_attn_res_pallas(s, l, q, addend=a, norm_w=w),
            ar_in,
            hbm_bytes=ar_bytes,
            flops=ar_flops,
            warmup=warmup,
            iters=iters,
            xprof_dir=xprof_dir,
        )
    )

    # 2. Attention Prologue (B=32, 12Q/2KV, D=128, d_rel=16, W=4, global has_tau=True)
    b_p = 32
    prol_in = ref_attn_prologue.get_inputs(batch_size=b_p)
    prol_bytes = (
        2 * b_p * Q_HEADS_PER_CHIP * (HEAD_DIM + D_REL) * 2
        + 4 * b_p * KV_HEADS_PER_CHIP * HEAD_DIM * 2
        + 4 * (SCONV_KERNEL_SIZE - 1) * b_p * KV_HEADS_PER_CHIP * HEAD_DIM * 2
        + 2 * SCONV_KERNEL_SIZE * KV_HEADS_PER_CHIP * HEAD_DIM * 2
        + 2 * b_p * KV_HEADS_PER_CHIP * SCONV_KERNEL_SIZE * 2
        + Q_HEADS_PER_CHIP * (HEAD_DIM + D_REL) * 2
        + b_p * 4
    )
    prol_flops = b_p * (
        Q_HEADS_PER_CHIP * (4 * HEAD_DIM + 4 * D_REL)
        + KV_HEADS_PER_CHIP * HEAD_DIM * (2 * (3 * SCONV_KERNEL_SIZE + 5))
    )
    results.append(
        benchmark_fn(
            "attn_prologue (B=32,global)",
            functools.partial(attn_prologue_decode_pallas, has_tau=True),
            prol_in,
            hbm_bytes=prol_bytes,
            flops=prol_flops,
            warmup=warmup,
            iters=iters,
            xprof_dir=xprof_dir,
        )
    )

    # 3. Relative-Bias Paged Near Decode Attention (B=32, 12Q/2KV, full 1024 window)
    b_a = 32
    q, r, rel_proj, kc, vc, bt, _, gate, sinks = ref_rel_paged.get_inputs(
        batch_size=b_a, max_pages=16
    )
    seq_lens_full = jnp.full((b_a,), 16 * ref_rel_paged.PAGE_SIZE, dtype=jnp.int32)
    rel_proj_rev = ref_rel_paged.prepare_rel_proj_rev_padded(rel_proj)
    attn_bytes = b_a * KV_HEADS_PER_CHIP * REL_EXTENT * HEAD_DIM * 2 * 2
    attn_flops = b_a * Q_HEADS_PER_CHIP * (4 * REL_EXTENT * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    results.append(
        benchmark_fn(
            "rel_paged_near (B=32,win=1024)",
            functools.partial(rel_paged_near_decode_pallas, apply_sink=True),
            (q, r, rel_proj_rev, kc, vc, bt, seq_lens_full, gate, sinks),
            hbm_bytes=attn_bytes,
            flops=attn_flops,
            warmup=warmup,
            iters=iters,
            xprof_dir=xprof_dir,
        )
    )

    # 4. Static layer_sconv + fused residual (B=32, D=4608, W=4)
    b_s = 32
    sc_in = ref_layer_sconv.get_inputs(batch_size=b_s, hidden_size=HIDDEN_SIZE)
    sc_bytes = (9 * b_s * HIDDEN_SIZE + SCONV_KERNEL_SIZE * HIDDEN_SIZE) * 2 + b_s * 4
    sc_flops = b_s * HIDDEN_SIZE * (2 * SCONV_KERNEL_SIZE + 4)
    results.append(
        benchmark_fn(
            "layer_sconv (B=32,D=4608,res)",
            lambda x_, cs_, w_, pos_, res_: layer_sconv_decode_pallas(
                x_, cs_, w_, pos_, residual=res_
            ),
            sc_in,
            hbm_bytes=sc_bytes,
            flops=sc_flops,
            warmup=warmup,
            iters=iters,
            xprof_dir=xprof_dir,
        )
    )

    # 5. MoE 3-bit Gate+Up+SiTU (K=4608, N=2304, E=96, 8 slots, M=16)
    gu_slots, gu_m = NUM_EXPERTS_PER_TOK, 16
    gu_in = ref_moe_3bit.get_inputs(
        num_slots=gu_slots, m=gu_m, k=HIDDEN_SIZE, n=INTERMEDIATE_SIZE, num_experts=EXPERTS_PER_CHIP
    )
    gu_bytes = gu_slots * (
        int(2 * HIDDEN_SIZE * INTERMEDIATE_SIZE * 3.5 / 8)
        + (gu_m * HIDDEN_SIZE + gu_m * INTERMEDIATE_SIZE) * 2
    )
    gu_flops = gu_slots * 2 * (2 * gu_m * HIDDEN_SIZE * INTERMEDIATE_SIZE)
    results.append(
        benchmark_fn(
            "moe_3bit_gate_up_situ (8x16)",
            functools.partial(moe_3bit_gate_up_situ_pallas, bn=256),
            gu_in,
            hbm_bytes=gu_bytes,
            flops=gu_flops,
            warmup=warmup,
            iters=iters,
            xprof_dir=xprof_dir,
        )
    )

    # 6. MoE 4-bit Down+RouterScale (K=2304, N=4608, E=96, 8 slots, M=16)
    dn_in = ref_moe_4bit.get_inputs(
        num_slots=gu_slots, m=gu_m, k=INTERMEDIATE_SIZE, n=HIDDEN_SIZE, num_experts=EXPERTS_PER_CHIP
    )
    dn_bytes = gu_slots * (
        int(INTERMEDIATE_SIZE * HIDDEN_SIZE * 5.0 / 8)
        + (gu_m * INTERMEDIATE_SIZE + gu_m * HIDDEN_SIZE) * 2
        + gu_m * 4
    )
    dn_flops = gu_slots * 2 * gu_m * INTERMEDIATE_SIZE * HIDDEN_SIZE
    results.append(
        benchmark_fn(
            "moe_4bit_down (8x16)",
            functools.partial(moe_4bit_down_pallas, bn=256),
            dn_in,
            hbm_bytes=dn_bytes,
            flops=dn_flops,
            warmup=warmup,
            iters=iters,
            xprof_dir=xprof_dir,
        )
    )

    for r_stat in results:
        print(r_stat.row())
    return 0


# ---------------------------------------------------------------------------
# 5. Full single-layer decode benchmark (1-chip or 4-chip v5p-8 shard_map)
# ---------------------------------------------------------------------------
def run_layer_benchmark(
    *,
    batch_size: int = 16,
    ctx_len: int = 4096,
    moe_slots: int | None = None,
    single_chip: bool = False,
    warmup: int = 5,
    iters: int = 50,
    xprof_dir: str | None = None,
    allow_cpu: bool = False,
) -> int:
    if jax.default_backend() != "tpu" and not allow_cpu:
        print(
            "No TPU attached (backend=cpu). Pass --dry-run for $0 48-layer roofline budget, "
            "or --allow-cpu to smoke-run on CPU."
        )
        return 1

    slots = (
        int(round(expected_active_experts_per_chip(batch_size)))
        if moe_slots is None
        else moe_slots
    )
    slots = max(1, min(slots, EXPERTS_PER_CHIP))
    devices = jax.devices()
    use_4chip = (not single_chip) and (jax.default_backend() == "tpu") and (len(devices) >= V5P_NUM_CHIPS)

    budget = layer_roofline_budget(
        batch_size=batch_size, ctx_len=ctx_len, active_experts_per_chip=float(slots)
    )
    mode_str = "4-chip TP=4/EP=4 shard_map" if use_4chip else "1-chip per-shard"
    print(
        f"=== Inkling 2 Small Full Decoder Layer Benchmark "
        f"({mode_str}, B={batch_size}, ctx={ctx_len}, slots={slots}) ==="
    )

    n_stack = 4  # representative mid-depth stack
    max_pages = max(1, (ctx_len + ref_rel_paged.PAGE_SIZE - 1) // ref_rel_paged.PAGE_SIZE)
    seq_lens = [ctx_len] * batch_size

    stats_by_kind: dict[str, BenchStats] = {}
    for kind, layer_idx, is_local in [("local", 1, True), ("global", 5, False)]:
        rng = np.random.default_rng(1000 + layer_idx)
        stack = jnp.asarray(rng.normal(0.0, 0.5, size=(n_stack, batch_size, HIDDEN_SIZE)), jnp.bfloat16)
        last = jnp.asarray(rng.normal(0.0, 0.5, size=(batch_size, HIDDEN_SIZE)), jnp.bfloat16)
        weights = make_random_layer_weights(
            hidden_size=HIDDEN_SIZE,
            intermediate_size=INTERMEDIATE_SIZE,
            h_q=Q_HEADS_PER_CHIP,
            h_kv=KV_HEADS_PER_CHIP,
            e_total=N_ROUTED_EXPERTS,
            e_local=EXPERTS_PER_CHIP,
            is_local=is_local,
            seed=2000 + layer_idx,
        )
        state = make_random_layer_state(
            seq_lens, hidden_size=HIDDEN_SIZE, h_kv=KV_HEADS_PER_CHIP, max_pages=max_pages, seed=3000 + layer_idx
        )

        if use_4chip:
            from jax.experimental.shard_map import shard_map
            from jax.sharding import Mesh, PartitionSpec as P

            mesh = Mesh(np.asarray(devices[:V5P_NUM_CHIPS]), ("tp",))

            def _sharded_step(s_, l_, w_, st_):
                return inkling2_decode_layer_pallas(
                    s_,
                    l_,
                    w_,
                    st_,
                    layer_idx=layer_idx,
                    is_local=is_local,
                    ep_rank=jax.lax.axis_index("tp"),
                    moe_num_slots=slots,
                    collective_fn=lambda t: jax.lax.psum(t, axis_name="tp"),
                )

            # Replicate inputs across 4 chips (each chip holds its own shard of weights/state in production;
            # here replicated weights/state measure exact 4-chip compute + ICI AllReduce latency).
            fn = shard_map(
                _sharded_step,
                mesh=mesh,
                in_specs=(P(), P(), P(), P()),
                out_specs=(P(), P(), P()),
                check_rep=False,
            )
        else:
            fn = functools.partial(
                inkling2_decode_layer_pallas,
                layer_idx=layer_idx,
                is_local=is_local,
                ep_rank=0,
                moe_num_slots=slots,
            )

        hbm_bytes = budget.local_layer_hbm_bytes if is_local else budget.global_layer_hbm_bytes
        # Approximate FLOPs (memory-bound for decode)
        flops = int(hbm_bytes * 20)
        stat = benchmark_fn(
            f"decoder_layer_{kind} (B={batch_size})",
            fn,
            (stack, last, weights, state),
            hbm_bytes=hbm_bytes,
            flops=flops,
            warmup=warmup,
            iters=iters,
            xprof_dir=xprof_dir,
        )
        stats_by_kind[kind] = stat
        print(stat.row())

    n_global = len(GLOBAL_LAYER_IDS)
    n_local = NUM_LAYERS - n_global
    step_ms = (
        n_local * stats_by_kind["local"].median_us
        + n_global * stats_by_kind["global"].median_us
    ) / 1000.0
    tok_user = 1000.0 / step_ms
    tok_agg = tok_user * batch_size
    print(
        f"\n  Projected 48-layer decode step: {step_ms:.2f} ms "
        f"({tok_user:.1f} tok/s/user | {tok_agg:.1f} agg tok/s) "
        f"vs theoretical floor {budget.total_48l_floor_ms:.2f} ms "
        f"({budget.total_48l_floor_ms / step_ms * 100.0:.1f}% of HBM3 ceiling)"
    )
    return 0


# ---------------------------------------------------------------------------
# 6. $0 Dry-run summary: roofline budget + MaxKernel command plan for ref/*.py
# ---------------------------------------------------------------------------
def discover_ref_modules() -> list[tuple[Path, bool, bool]]:
    """Discover every ref/*.py under models/inkling2_small/ref and verify MaxKernel entrypoints."""
    discovered: list[tuple[Path, bool, bool]] = []
    for path in sorted(REF_DIR.glob("*.py")):
        if path.name == "__init__.py":
            continue
        mod_name = f"models.inkling2_small.ref.{path.stem}"
        mod = importlib.import_module(mod_name)
        has_comp = callable(getattr(mod, "computation", None))
        has_inputs = callable(getattr(mod, "get_inputs", None))
        discovered.append((path, has_comp, has_inputs))
    return discovered


def run_dry_run(*, ctx_len: int = 4096) -> int:
    info = inspect_environment()
    print_env_report(info)
    print()
    print(format_v5p8_roofline_summary(ctx_len=ctx_len))
    print()

    refs = discover_ref_modules()
    print(f"=== MaxKernel TPU v5p Command Plan ({len(refs)} reference ops in models/inkling2_small/ref/) ===")
    py = str(MAXKERNEL_PYTHON)
    for path, has_comp, has_inputs in refs:
        rel = path.relative_to(REPO_ROOT)
        status = "READY (computation + get_inputs)" if (has_comp and has_inputs) else "MISSING ENTRYPOINT"
        print(f"  - {str(rel):<52s} [{status}]")
        if has_comp and has_inputs:
            print(
                f"      /maxkernel {path}  # target=v5p, optimize & XProf on registered v5p-8 VM"
            )

    print("\n=== Turnkey Cloud TPU v5p-8 Bring-Up Sequence (run once VM is created) ===")
    print("  1. Register your existing v5p-8 VM with MaxKernel (zero VM creation/billing):")
    print(
        f"     {py} {REPO_ROOT / 'scripts/v5p_bench.py'} \\\n"
        "       --register --tpu-name <v5p-vm-name> --zone <zone> --project <gcp-project>"
    )
    print("  2. Verify live 4-chip TPU v5p environment on the VM:")
    print(f"     {py} {REPO_ROOT / 'scripts/v5p_bench.py'} --check-env")
    print("  3. Benchmark all Inkling 2 Small Pallas kernels + capture XProf traces:")
    print(
        f"     {py} {REPO_ROOT / 'scripts/v5p_bench.py'} "
        "--bench-kernels --xprof-dir /tmp/inkling2_xprof/kernels"
    )
    print("  4. Benchmark full 4-chip TP=4/EP=4 decoder layer (local + global) at B=16 & B=32:")
    print(
        f"     {py} {REPO_ROOT / 'scripts/v5p_bench.py'} "
        "--bench-layer --batch-size 16 --ctx-len 4096 --xprof-dir /tmp/inkling2_xprof/layer_b16"
    )
    print(
        f"     {py} {REPO_ROOT / 'scripts/v5p_bench.py'} "
        "--bench-layer --batch-size 32 --ctx-len 4096 --xprof-dir /tmp/inkling2_xprof/layer_b32"
    )
    return 0


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cloud TPU v5p-8 readiness, MaxKernel registration, and benchmark runner for Inkling 2 Small."
    )
    parser.add_argument("--check-env", action="store_true", help="Check JAX devices, HBM3, and MaxKernel tpu_config.json.")
    parser.add_argument("--register", action="store_true", help="Register an existing Cloud TPU VM via MaxKernel tpu_client.py --add_tpu.")
    parser.add_argument("--tpu-name", type=str, default=None, help="Existing Cloud TPU VM name (for --register).")
    parser.add_argument("--zone", type=str, default=None, help="GCP zone of existing TPU VM (for --register).")
    parser.add_argument("--project", type=str, default=None, help="GCP project of existing TPU VM (for --register).")
    parser.add_argument("--print-only", action="store_true", help="Print --register command without running it.")
    parser.add_argument("--bench-kernels", action="store_true", help="Benchmark all Inkling 2 Small Pallas kernels.")
    parser.add_argument("--bench-layer", action="store_true", help="Benchmark full Inkling 2 Small decode layer (local + global).")
    parser.add_argument("--batch-size", type=int, default=16, help="Decode batch size for --bench-layer (default: 16).")
    parser.add_argument("--ctx-len", type=int, default=4096, help="Context length for --bench-layer and --dry-run (default: 4096).")
    parser.add_argument("--moe-slots", type=int, default=None, help="Active MoE expert slots/chip for --bench-layer (default: coupon-collector expectation).")
    parser.add_argument("--single-chip", action="store_true", help="Force 1-chip isolated measurement on --bench-layer even when >=4 TPU chips exist.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default: 5).")
    parser.add_argument("--iters", type=int, default=50, help="Timed iterations (default: 50).")
    parser.add_argument("--xprof-dir", type=str, default=None, help="Optional directory to capture XProf traces.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow running --bench-kernels / --bench-layer on CPU for smoke testing.")
    parser.add_argument("--dry-run", action="store_true", help="Run $0 locally on CPU: env status, 48-layer v5p roofline budget, and MaxKernel plan.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not any([args.check_env, args.register, args.bench_kernels, args.bench_layer, args.dry_run]):
        parser.print_help()
        return 0

    rc = 0
    if args.dry_run:
        rc |= run_dry_run(ctx_len=args.ctx_len)
        if args.register:
            if not (args.tpu_name and args.zone and args.project):
                parser.error("--register requires --tpu-name, --zone, and --project")
            rc |= run_register(args.tpu_name, args.zone, args.project, print_only=True)
        return rc

    if args.check_env:
        print_env_report(inspect_environment())

    if args.register:
        if not (args.tpu_name and args.zone and args.project):
            parser.error("--register requires --tpu-name, --zone, and --project")
        rc |= run_register(args.tpu_name, args.zone, args.project, print_only=args.print_only)

    if args.bench_kernels:
        rc |= run_kernel_benchmarks(
            warmup=args.warmup,
            iters=args.iters,
            xprof_dir=args.xprof_dir,
            allow_cpu=args.allow_cpu,
        )

    if args.bench_layer:
        rc |= run_layer_benchmark(
            batch_size=args.batch_size,
            ctx_len=args.ctx_len,
            moe_slots=args.moe_slots,
            single_chip=args.single_chip,
            warmup=args.warmup,
            iters=args.iters,
            xprof_dir=args.xprof_dir,
            allow_cpu=args.allow_cpu,
        )

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
