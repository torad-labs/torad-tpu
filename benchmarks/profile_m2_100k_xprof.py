#!/usr/bin/env python3
"""M2: Three 100K-Context XProf Traces & Kernel Benchmarks on Cloud TPU v5p.

Measures and captures real XProf (.xplane.pb) traces for the three M2 regimes
from `.claude/plans/serving-kernel-improvement-plan.md` (lines 28-34):

  1. `b1_verify8_100k`:
     `B=1` verify-8 (`q_len=8`, `H_q=12, H_kv=2, D=128, page_size=1024`) at 100K context
     (`start_pos=99716`, `global_num_far_pages_v3=96`, plus standalone far Split-K at
     `nfar=97` comparing dual-TC `num_splits=16` vs single-TC `num_splits=1`), alongside
     `swa_fused_q8_pallas_v3`, `w4a16_moe_tp4_small_dedup_pallas` (`T=8`), and
     `post_conv_res_q8_pallas_v3`.

  2. `b12_verify8_mixed_nfar`:
     `12`-row verify-8 batch (`B=12, q_len=8, T=96`) with mixed `nfar`:
     `[0, 12, 0, 45, 97, 8, 64, 0, 31, 97, 4, 50]` (sum=408, 3 zero-far rows, max=97),
     directly comparing mixed-`nfar` vs uniform-max `[97]*12` vs `shared_prefix_pages=32`,
     plus `w4a8_moe_tp4_dedup_in_vmem_pallas` at `T=96` (vs `w4a8_moe_tp4_in_vmem_pallas`),
     `swa_fused_q8_pallas_v3`, and `post_conv_res_q8_pallas_v3`.

  3. `q2048_prefill_100k`:
     `Q=2048` chunked prefill at 100K context (`start_pos=99716`, `nfar=96`), directly
     comparing `n_valid_tokens=636` vs `n_valid_tokens=2048` (and `n_valid_tokens=None`)
     across standalone `blockspec_far_splitk_pallas`, full `chunked_prefill_attention_v3`
     (global + SWA), and `moe_tp4_w4a8_forward(T=2048)`, with bit-equality checks on
     valid rows `[0:636]` and separate XProf traces for both `n_valid=636` and `2048`.

Execution modes:
  - Remote queued mode (default): submits isolated jobs to the live MaxKernel TPU v5p
    server on `127.0.0.1:8300` (FIFO queue, safe alongside sibling sessions), uploading
    exact repository kernel files via `code_request.dependencies` so zero inlining drift
    occurs and zero `jax` import runs locally on `torad-server`.
  - Local TPU VM mode (`--local`): runs the exact same benchmark + XProf capture directly
    on a Cloud TPU v5p host.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import sys
import tarfile
import time
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent

# Runtime modules uploaded to the isolated :8300 runner. Package `__init__.py` files are added
# automatically; the runner imports them as `torad_tpu.*`, so each is uploaded at its import path.
KERNEL_DEPENDENCY_PATHS: tuple[str, ...] = (
    "src/torad_tpu/models/inkling2_small/config.py",
    "src/torad_tpu/config/context.py",
    "src/torad_tpu/kernels/attention/common.py",
    "src/torad_tpu/kernels/attention/far.py",
    "src/torad_tpu/kernels/attention/long_context.py",
    "src/torad_tpu/kernels/attention/near.py",
    "src/torad_tpu/kernels/attention/swa_decode.py",
    "src/torad_tpu/kernels/attention/dispatch.py",
    "src/torad_tpu/kernels/attention/fwht_int4.py",
    "src/torad_tpu/kernels/attention/paged.py",
    "src/torad_tpu/kernels/attention/sliding_window.py",
    "src/torad_tpu/kernels/attention/quest.py",
    "src/torad_tpu/kernels/primitives/fused.py",
    "src/torad_tpu/kernels/primitives/router.py",
    "src/torad_tpu/kernels/quantization/kv_layout.py",
    "src/torad_tpu/kernels/quantization/kv_tokens.py",
    "src/torad_tpu/kernels/quantization/fwht.py",
    "src/torad_tpu/kernels/quantization/kv.py",
    "src/torad_tpu/kernels/quantization/kv_fwht_int4.py",
    "src/torad_tpu/kernels/attention/fwht_int4.py",
    "src/torad_tpu/kernels/primitives/mixed_trunk.py",
    "src/torad_tpu/kernels/collectives/overlap.py",
    "src/torad_tpu/kernels/moe/w4a8.py",
    "src/torad_tpu/kernels/moe/sparsecore.py",
)

M2_MIXED_NFAR: tuple[int, ...] = (0, 12, 0, 45, 97, 8, 64, 0, 31, 97, 4, 50)
M2_START_POS_100K: int = 99716
M2_NFAR_100K: int = 97
M2_Q_PREFILL: int = 2048
M2_N_VALID_SHORT: int = 636


def collect_repo_dependencies(
    repo_root: Path = REPO_ROOT,
    rel_paths: tuple[str, ...] = KERNEL_DEPENDENCY_PATHS,
) -> dict[str, str]:
    """Load exact source files as a `{import_path: text}` map for `:8300` submission.

    Keys are relative to `src/`, so `src/torad_tpu/x.py` is uploaded as `torad_tpu/x.py` and
    imports as `torad_tpu.x` on the runner, with every parent package `__init__.py` included.
    """
    src_root = repo_root / "src"
    files: dict[str, Path] = {}
    for rel in rel_paths:
        fpath = repo_root / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"Required dependency missing: {fpath}")
        import_path = fpath.relative_to(src_root)
        files[import_path.as_posix()] = fpath
        for package in import_path.parents:
            init = src_root / package / "__init__.py"
            if package.parts and init.is_file():
                files[init.relative_to(src_root).as_posix()] = init
    return {key: path.read_text(encoding="utf-8") for key, path in sorted(files.items())}


def submit_tpu_server_job(
    code: str,
    *,
    port: int = 8300,
    action: str = "profile",
    timeout: int = 600,
    poll_interval: float = 2.0,
    dependencies: dict[str, str] | None = None,
    trace_out_dir: Path | None = None,
) -> dict[str, Any]:
    """Submit a job through the FIFO queue on `127.0.0.1:<port>` and wait for completion."""
    base_url = f"http://127.0.0.1:{port}"
    code_req: dict[str, Any] = {"code": code, "timeout": max(int(timeout), 180)}
    if dependencies:
        code_req["dependencies"] = dependencies
    payload = json.dumps({"action": action, "code_request": code_req}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/submit",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        sub = json.loads(resp.read().decode("utf-8"))
    job_id = sub["job_id"]

    start_wait = time.time()
    max_wait = max(int(timeout), 180) + 1200
    last_status = None
    while True:
        with urllib.request.urlopen(f"{base_url}/job/{job_id}", timeout=30) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        status = info.get("status")
        if status != last_status:
            print(
                f"[tpu:{port}] job={job_id} status={status} qpos={info.get('queue_position', 0)}",
                file=sys.stderr,
                flush=True,
            )
            last_status = status
        if status in ("completed", "failed", "cancelled"):
            res = info.get("result") or {}
            trace_b64 = res.get("trace_tar_b64")
            extracted_files: list[str] = []
            if trace_b64 and trace_out_dir is not None:
                trace_out_dir.mkdir(parents=True, exist_ok=True)
                raw = base64.b64decode(trace_b64)
                with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
                    for member in tar.getmembers():
                        if member.isfile():
                            extracted_files.append(member.name)
                    tar.extractall(path=trace_out_dir)
            return {
                "job_id": job_id,
                "status": status,
                "exit_code": res.get("exit_code", 1),
                "output": res.get("output", ""),
                "error": res.get("error"),
                "queue_wait_s": (
                    (info["started_at"] - info["created_at"])
                    if info.get("started_at") and info.get("created_at")
                    else None
                ),
                "run_duration_s": (
                    (info["completed_at"] - info["started_at"])
                    if info.get("completed_at") and info.get("started_at")
                    else None
                ),
                "extracted_traces": extracted_files,
            }
        if time.time() - start_wait > max_wait:
            raise TimeoutError(f"Timed out waiting for TPU job {job_id} on port {port}")
        time.sleep(poll_interval)


def _build_remote_m2_script(regime: str, *, iters: int = 30, trace_iters: int = 5) -> str:
    """Build the self-contained TPU runner script for one M2 regime."""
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

import glob
import json
import math
import pathlib
import shutil
import tempfile
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
try:
    from jax.shard_map import shard_map
except ImportError:
    from jax.experimental.shard_map import shard_map

from torad_tpu.models.inkling2_small.config import (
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
    SLIDING_WINDOW_SIZE,
    V5P_HBM_GB_S_PER_CHIP,
)
from torad_tpu.kernels.attention.dispatch import (
    BLOCKSPEC_PAGE_SIZE,
    blockspec_far_splitk_pallas,
    chunked_prefill_attention_v3,
    global_num_far_pages_v3,
    global_paged_attention_v3,
)
from torad_tpu.kernels.attention.sliding_window import (
    build_swa_q8_ring_mask_v3,
    swa_fused_q8_pallas_v3,
)
from torad_tpu.kernels.primitives.fused import post_conv_res_q8_pallas_v3
from torad_tpu.kernels.moe.w4a8 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8TP4ExpertWeights,
    moe_tp4_w4a8_forward,
    pack_tp4_gu_weights_jax,
    quantize_w4a8_jax,
    w4a16_moe_tp4_small_dedup_pallas,
    w4a8_moe_tp4_dedup_in_vmem_pallas,
    w4a8_moe_tp4_in_vmem_pallas,
)

REGIME = {regime!r}
ITERS = {int(iters)}
TRACE_ITERS = {int(trace_iters)}
DEV0 = jax.devices()[0]
ALL_DEVS = jax.devices()
H_Q = Q_HEADS_PER_CHIP      # 12
H_KV = KV_HEADS_PER_CHIP    # 2
D = HEAD_DIM                # 128
P_SZ = BLOCKSPEC_PAGE_SIZE  # 1024
I_LOC = INTERMEDIATE_SIZE // 4  # 576
G_MOE = W4A8_DEFAULT_GROUP_SIZE # 96
MIXED_NFAR = {list(M2_MIXED_NFAR)!r}
START_POS_100K = {M2_START_POS_100K}
NFAR_100K = {M2_NFAR_100K}


def _block(tree):
    jax.block_until_ready(tree)
    return tree


def _bench(fn, args, *, warmup=5, iters=ITERS):
    out = _block(fn(*args))
    for _ in range(max(1, warmup - 1)):
        _block(fn(*args))
    times_us = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _block(fn(*args))
        t1 = time.perf_counter()
        times_us.append((t1 - t0) * 1e6)
    arr = np.asarray(times_us, dtype=np.float64)
    return {{
        "median_us": float(np.median(arr)),
        "mean_us": float(np.mean(arr)),
        "min_us": float(np.min(arr)),
        "p90_us": float(np.percentile(arr, 90)),
        "std_us": float(np.std(arr)),
        "iters": int(iters),
    }}, out


def _bench_on_device(jfn, args, *, tag="k", reps=5):
    """Measure exact hardware on-device `/device:TPU:0` execution time via XProf `XLA Modules`.

    Eliminates both host-TPU dispatch/sync latency (~135 us) and XLA LICM loop-hoisting
    artifacts by reading the TPU device plane directly from `.xplane.pb`.
    """
    _block(jfn(*args))
    tmp_dir = tempfile.mkdtemp(prefix=f"mk_m2_micro_{{tag}}_")
    try:
        with jax.profiler.trace(tmp_dir):
            for _ in range(reps):
                _block(jfn(*args))
        matches = sorted(glob.glob(os.path.join(tmp_dir, "**", "*.xplane.pb"), recursive=True))
        if not matches:
            return {{"on_device_median_us": 0.0, "on_device_mean_us": 0.0, "xprof_micro_error": "no xplane"}}
        from xprof import profile_data
        pd = profile_data.ProfileData.from_file(matches[0])
        durs_us = []
        for plane in pd.planes:
            if "/device:TPU:0" not in plane.name:
                continue
            for line in plane.lines:
                if line.name == "XLA Modules":
                    for ev in line.events:
                        durs_us.append(float(ev.duration_ns) / 1000.0)
        if not durs_us:
            return {{"on_device_median_us": 0.0, "on_device_mean_us": 0.0, "xprof_micro_error": "no XLA Modules events"}}
        arr = np.asarray(durs_us, dtype=np.float64)
        return {{
            "on_device_median_us": round(float(np.median(arr)), 2),
            "on_device_mean_us": round(float(np.mean(arr)), 2),
            "on_device_min_us": round(float(np.min(arr)), 2),
            "on_device_reps": int(len(arr)),
        }}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _summarize_xplane(trace_dir: str) -> dict:
    matches = sorted(glob.glob(os.path.join(trace_dir, "**", "*.xplane.pb"), recursive=True))
    if not matches:
        return {{"error": f"No .xplane.pb in {{trace_dir}}"}}
    xp_path = matches[0]
    summary = {{"xplane_file": os.path.basename(xp_path), "xplane_bytes": os.path.getsize(xp_path)}}

    try:
        from xprof.convert import raw_to_tool_data
        data, _ = raw_to_tool_data.xspace_to_tool_data([xp_path], "overview_page", {{}})
        if isinstance(data, bytes):
            data = data.decode("utf-8")
        parsed = json.loads(data)
        ov = {{}}
        if isinstance(parsed, list):
            for sec in parsed:
                if isinstance(sec, dict) and isinstance(sec.get("p"), dict):
                    ov.update(sec["p"])
        elif isinstance(parsed, dict) and isinstance(parsed.get("p"), dict):
            ov.update(parsed["p"])
        keep_keys = [
            "mxu_utilization_percent",
            "hbm_utilization_percent",
            "memory_bw_utilization_percent",
            "flop_rate_utilization_relative_to_roofline",
            "memory_bw_utilization_relative_to_hw_limit",
            "device_duty_cycle_percent",
            "device_type",
            "device_core_count",
            "steptime_ms_average",
            "remark_text",
        ]
        summary["overview_page"] = {{k: ov[k] for k in keep_keys if k in ov}}
        if not summary["overview_page"]:
            summary["overview_page_raw_keys"] = sorted(list(ov.keys()))[:40]
    except Exception as e:
        summary["overview_page_error"] = str(e)

    try:
        from xprof import profile_data
        pd = profile_data.ProfileData.from_file(xp_path)
        tpu0_ops = {{}}
        tpu0_modules = {{}}
        tpu0_lines = []
        for plane in pd.planes:
            pname = plane.name
            if "/device:TPU:0" not in pname:
                continue
            for line in plane.lines:
                lname = line.name
                tpu0_lines.append((lname, sum(1 for _ in line.events)))
                if lname in ("XLA Ops", "XLA Modules", "Steps", "Framework Ops"):
                    bucket = tpu0_ops if lname == "XLA Ops" else tpu0_modules
                    for ev in line.events:
                        rec = bucket.setdefault(ev.name, [0, 0.0])
                        rec[0] += 1
                        rec[1] += float(ev.duration_ns) / 1000.0
        total_ops_us = sum(v[1] for v in tpu0_ops.values()) or 1.0
        top_ops = sorted(
            [
                {{
                    "name": k,
                    "count": v[0],
                    "total_us": round(v[1], 2),
                    "mean_us": round(v[1] / max(1, v[0]), 2),
                    "pct": round(100.0 * v[1] / total_ops_us, 2),
                }}
                for k, v in tpu0_ops.items()
            ],
            key=lambda r: r["total_us"],
            reverse=True,
        )[:25]
        top_mods = sorted(
            [
                {{
                    "name": k,
                    "count": v[0],
                    "total_us": round(v[1], 2),
                    "mean_us": round(v[1] / max(1, v[0]), 2),
                }}
                for k, v in tpu0_modules.items()
            ],
            key=lambda r: r["total_us"],
            reverse=True,
        )[:15]
        summary["tpu0_lines"] = tpu0_lines
        summary["tpu0_xla_ops_total_us"] = round(total_ops_us, 2)
        summary["tpu0_top_ops"] = top_ops
        summary["tpu0_top_modules"] = top_mods
    except Exception as e:
        summary["profile_data_error"] = str(e)

    return summary


def _capture_xprof(tag: str, fn, args, *, trace_iters: int = TRACE_ITERS):
    tdir = os.path.join(os.getcwd(), f"xprof_{{tag}}")
    os.makedirs(tdir, exist_ok=True)
    _block(fn(*args))
    with jax.profiler.trace(tdir):
        for _ in range(trace_iters):
            _block(fn(*args))
    return _summarize_xplane(tdir)


def _make_global_kv_pool(num_pages: int = 112):
    rng = np.random.default_rng(101)
    k_pages = jax.device_put(
        jnp.asarray(rng.integers(-64, 64, (num_pages, H_KV, P_SZ, D), dtype=np.int8)), DEV0
    )
    v_pages = jax.device_put(
        jnp.asarray(rng.integers(-64, 64, (num_pages, H_KV, P_SZ, D), dtype=np.int8)), DEV0
    )
    k_scales = jax.device_put(
        jnp.full((num_pages, H_KV, 8, P_SZ), 0.015, dtype=jnp.bfloat16), DEV0
    )
    v_scales = jax.device_put(
        jnp.full((num_pages, H_KV, 8, P_SZ), 0.015, dtype=jnp.bfloat16), DEV0
    )
    return k_pages, v_pages, k_scales, v_scales


def _make_tp4_moe_weights():
    # Fast deterministic int4 + bf16 scale init on TPU (zero huge host float32 allocation).
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(202), 4)
    gu_i4 = jax.device_put(
        jax.random.randint(k1, (N_ROUTED_EXPERTS, HIDDEN_SIZE, 2 * I_LOC), -7, 8, dtype=jnp.int32).astype(jnp.int4),
        DEV0,
    )
    gu_sc = jax.device_put(
        jax.random.uniform(k2, (N_ROUTED_EXPERTS, HIDDEN_SIZE // G_MOE, 2 * I_LOC), minval=0.005, maxval=0.02, dtype=jnp.bfloat16),
        DEV0,
    )
    dn_i4 = jax.device_put(
        jax.random.randint(k3, (N_ROUTED_EXPERTS, I_LOC, HIDDEN_SIZE), -7, 8, dtype=jnp.int32).astype(jnp.int4),
        DEV0,
    )
    # I_LOC // G_MOE = 576 // 96 = 6 -> pad to 8 sublanes as required by TP4 Pallas MoE!
    dn_sc_raw = jax.random.uniform(k4, (N_ROUTED_EXPERTS, I_LOC // G_MOE, HIDDEN_SIZE), minval=0.005, maxval=0.02, dtype=jnp.bfloat16)
    dn_sc = jax.device_put(jnp.pad(dn_sc_raw, ((0, 0), (0, 2), (0, 0))), DEV0)
    return W4A8TP4ExpertWeights(w_gu_i4=gu_i4, w_gu_sc=gu_sc, w_dn_i4=dn_i4, w_dn_sc=dn_sc)


def _make_realistic_topk(n_tok: int, seed: int = 303):
    # Power-law / Zipf-like expert routing (matches ~298 unique experts at T=96, 8 routes/tok).
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, N_ROUTED_EXPERTS + 1, dtype=np.float64)
    probs = ranks ** (-0.35)
    probs /= probs.sum()
    ids = np.zeros((n_tok, NUM_EXPERTS_PER_TOK), dtype=np.int32)
    for t in range(n_tok):
        ids[t] = rng.choice(N_ROUTED_EXPERTS, size=NUM_EXPERTS_PER_TOK, replace=False, p=probs)
    w = rng.uniform(0.5, 1.5, size=(n_tok, NUM_EXPERTS_PER_TOK)).astype(np.float32)
    w = (w / w.sum(axis=-1, keepdims=True)) * 8.0
    uniq = int(len(np.unique(ids)))
    return jax.device_put(jnp.asarray(ids), DEV0), jax.device_put(jnp.asarray(w), DEV0), uniq


def _make_swa_and_postconv_inputs(bsz: int):
    rng = np.random.default_rng(404 + bsz)
    max_slots = max(16, bsz + 2)
    qkvgrs = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (bsz, 8, 3840)), dtype=jnp.bfloat16), DEV0)
    past_k = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (1, bsz, 8, 256)), dtype=jnp.bfloat16), DEV0)
    past_v = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (1, bsz, 8, 256)), dtype=jnp.bfloat16), DEV0)
    k_conv = jax.device_put(jnp.asarray(rng.normal(0, 0.1, (1, 8, 256)), dtype=jnp.float32), DEV0)
    v_conv = jax.device_put(jnp.asarray(rng.normal(0, 0.1, (1, 8, 256)), dtype=jnp.float32), DEV0)
    q_clip = jax.device_put(jnp.ones((1, 2, 8, D), dtype=jnp.float32), DEV0)
    rel_clip = jax.device_put(jnp.ones((1, 2, 8, D), dtype=jnp.float32), DEV0)
    rel_rev_t = jax.device_put(jnp.asarray(rng.normal(0, 0.05, (1, D_REL, SLIDING_WINDOW_SIZE)), dtype=jnp.bfloat16), DEV0)
    swa_kr = jax.device_put(jnp.asarray(rng.integers(-64, 64, (1, max_slots, H_KV, SLIDING_WINDOW_SIZE, D), dtype=np.int8)), DEV0)
    swa_vr = jax.device_put(jnp.asarray(rng.integers(-64, 64, (1, max_slots, H_KV, SLIDING_WINDOW_SIZE, D), dtype=np.int8)), DEV0)
    swa_ks = jax.device_put(jnp.full((1, bsz, H_KV, 8, SLIDING_WINDOW_SIZE), 0.015, dtype=jnp.bfloat16), DEV0)
    swa_vs = jax.device_put(jnp.full((1, bsz, H_KV, 8, SLIDING_WINDOW_SIZE), 0.015, dtype=jnp.bfloat16), DEV0)
    slot_ids = jax.device_put(jnp.arange(1, bsz + 1, dtype=jnp.int32), DEV0)
    ring_pos = jax.device_put(
        jnp.broadcast_to(jnp.arange(START_POS_100K - SLIDING_WINDOW_SIZE, START_POS_100K, dtype=jnp.int32)[None, :], (bsz, SLIDING_WINDOW_SIZE)),
        DEV0,
    )
    q_pos = jax.device_put(
        jnp.broadcast_to((START_POS_100K + jnp.arange(8, dtype=jnp.int32))[None, :], (bsz, 8)),
        DEV0,
    )
    valid_8_bf16, qp0_mod_w = build_swa_q8_ring_mask_v3(ring_pos, q_pos, sliding_window=SLIDING_WINDOW_SIZE)
    res_pc = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (bsz, 8, HIDDEN_SIZE)), dtype=jnp.bfloat16), DEV0)
    x_pc = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (bsz, 8, HIDDEN_SIZE)), dtype=jnp.bfloat16), DEV0)
    past_pc = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (1, bsz, 8, HIDDEN_SIZE)), dtype=jnp.bfloat16), DEV0)
    w_pc = jax.device_put(jnp.asarray(rng.normal(0, 0.1, (1, 8, HIDDEN_SIZE)), dtype=jnp.float32), DEV0)
    return (
        (qkvgrs, past_k, past_v, k_conv, v_conv, q_clip, rel_clip, rel_rev_t,
         swa_kr, swa_vr, swa_ks, swa_vs, valid_8_bf16, slot_ids, qp0_mod_w),
        (res_pc, x_pc, past_pc, w_pc),
    )


def _measure_tp4_allreduce(n_tok: int):
    mesh = Mesh(np.array(ALL_DEVS), ("tp",))
    sh = NamedSharding(mesh, P("tp", None, None))
    x = jax.device_put(jnp.ones((len(ALL_DEVS), n_tok, HIDDEN_SIZE), dtype=jnp.bfloat16), sh)

    @jax.jit
    def _ar(arr):
        def _body(local):
            return jax.lax.psum(local[0], axis_name="tp")[None, ...]
        return shard_map(_body, mesh=mesh, in_specs=P("tp", None, None), out_specs=P("tp", None, None))(arr)

    stats, _ = _bench(_ar, (x,), warmup=5, iters=ITERS)
    dev_ar = _bench_on_device(_ar, (x,), tag=f"ar_{{n_tok}}")
    return {{**stats, **dev_ar}}


def _far_page_bytes_per_page_int8():
    # K + V int8 pages + (8, 1024) bf16 K/V scales across H_KV=2 heads
    return H_KV * (2 * P_SZ * D * 1 + 2 * 8 * P_SZ * 2)


def _moe_expert_bytes_per_chip():
    # Per chip TP=4: w_gu_i4 (4608, 1152) @ 0.5B + w_dn_i4 (576, 4608) @ 0.5B + bf16 scales
    gu_w = HIDDEN_SIZE * (2 * I_LOC) // 2
    dn_w = I_LOC * HIDDEN_SIZE // 2
    gu_sc = (HIDDEN_SIZE // G_MOE) * (2 * I_LOC) * 2
    dn_sc = 8 * HIDDEN_SIZE * 2
    return gu_w + dn_w + gu_sc + dn_sc


def run_b1_verify8_100k():
    k_pages, v_pages, k_scales, v_scales = _make_global_kv_pool(112)
    moe_w = _make_tp4_moe_weights()
    swa_args, pc_args = _make_swa_and_postconv_inputs(1)

    rng = np.random.default_rng(1)
    q_pad = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (1, H_KV, 48, D)), dtype=jnp.bfloat16), DEV0)
    bt_1 = jax.device_put(jnp.arange(1, 105, dtype=jnp.int32)[None, :], DEV0)
    nfar_97 = jax.device_put(jnp.asarray([NFAR_100K], dtype=jnp.int32), DEV0)

    q_full = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (1, 8, H_Q, D)), dtype=jnp.bfloat16), DEV0)
    r_full = jax.device_put(jnp.asarray(rng.normal(0, 0.1, (1, 8, H_Q, D_REL)), dtype=jnp.bfloat16), DEV0)
    sinks = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (1, 8, H_Q)), dtype=jnp.bfloat16), DEV0)
    rel_w = jax.device_put(jnp.asarray(rng.normal(0, 0.05, (REL_EXTENT, D_REL)), dtype=jnp.bfloat16), DEV0)
    gate = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (1, 8, H_Q * D)), dtype=jnp.bfloat16), DEV0)
    q_pos = jax.device_put((START_POS_100K + jnp.arange(8, dtype=jnp.int32))[None, :], DEV0)
    seq_lens = jax.device_put(jnp.asarray([START_POS_100K + 8], dtype=jnp.int32), DEV0)
    k_new = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (1, 8, H_KV, D)), dtype=jnp.bfloat16), DEV0)
    v_new = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (1, 8, H_KV, D)), dtype=jnp.bfloat16), DEV0)

    x_moe = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (8, HIDDEN_SIZE)), dtype=jnp.bfloat16), DEV0)
    topk_ids, topk_w, uniq_exp = _make_realistic_topk(8, seed=11)

    @jax.jit
    def far_s16(q_, kp, vp, ks, vs, bt, nf):
        with jax.named_scope("m2_b1_far_splitk_s16"):
            return blockspec_far_splitk_pallas(q_, kp, vp, ks, vs, bt, nf, num_splits=16, use_pallas=True)

    @jax.jit
    def far_s1(q_, kp, vp, ks, vs, bt, nf):
        with jax.named_scope("m2_b1_far_splitk_s1"):
            return blockspec_far_splitk_pallas(q_, kp, vp, ks, vs, bt, nf, num_splits=1, use_pallas=True)

    @jax.jit
    def glob_full(qf, rf, sk, rw, kp, vp, ks, vs, bt, qp, sl, kn, vn, g):
        with jax.named_scope("m2_b1_global_paged_attn"):
            return global_paged_attention_v3(
                qf, rf, sk, rw, kp, vp, ks, vs, bt, qp, sl,
                k_new=kn, v_new=vn, num_splits=16, use_pallas=True, gate=g,
            )

    @jax.jit
    def swa_q8(*a):
        with jax.named_scope("m2_b1_swa_fused_q8"):
            return swa_fused_q8_pallas_v3(
                *a, swa_idx=0, layer_idx=0,
                qk_clip=QK_L2_CLIP_THRESHOLD, rel_clip_thr=REL_L2_CLIP_THRESHOLD,
                rms_norm_eps=RMS_NORM_EPS, ks_indexed_by_slot=False,
            )

    @jax.jit
    def moe_t8(x_, ids_, w_, mw_):
        with jax.named_scope("m2_b1_moe_small_dedup_t8"):
            return w4a16_moe_tp4_small_dedup_pallas(
                x_, ids_, w_, mw_, group_size=G_MOE,
                situ_beta=MLP_GATE_SOFTCAP, situ_linear_beta=MLP_UP_SOFTCAP,
            )

    @jax.jit
    def postconv_q8(r_, x_, p_, w_):
        with jax.named_scope("m2_b1_post_conv_res_q8"):
            return post_conv_res_q8_pallas_v3(r_, x_, p_, w_, layer_idx=0, w_idx=0, add_residual=True)

    @jax.jit
    def combined_step(qf, rf, sk, rw, kp, vp, ks, vs, bt, qp, sl, kn, vn, g, x_m, ids_m, w_m, mw, swa_a, pc_a):
        with jax.named_scope("m2_b1_global_paged_attn"):
            go = global_paged_attention_v3(
                qf, rf, sk, rw, kp, vp, ks, vs, bt, qp, sl,
                k_new=kn, v_new=vn, num_splits=16, use_pallas=True, gate=g,
            )
        with jax.named_scope("m2_b1_swa_fused_q8"):
            so = swa_fused_q8_pallas_v3(
                *swa_a, swa_idx=0, layer_idx=0,
                qk_clip=QK_L2_CLIP_THRESHOLD, rel_clip_thr=REL_L2_CLIP_THRESHOLD,
                rms_norm_eps=RMS_NORM_EPS, ks_indexed_by_slot=False,
            )[0]
        with jax.named_scope("m2_b1_moe_small_dedup_t8"):
            mo = w4a16_moe_tp4_small_dedup_pallas(
                x_m, ids_m, w_m, mw, group_size=G_MOE,
                situ_beta=MLP_GATE_SOFTCAP, situ_linear_beta=MLP_UP_SOFTCAP,
            )
        with jax.named_scope("m2_b1_post_conv_res_q8"):
            po = post_conv_res_q8_pallas_v3(pc_a[0], pc_a[1], pc_a[2], pc_a[3], layer_idx=0, w_idx=0, add_residual=True)
        return go, so, mo, po

    t_far_s16, _ = _bench(far_s16, (q_pad, k_pages, v_pages, k_scales, v_scales, bt_1, nfar_97))
    t_far_s1, _ = _bench(far_s1, (q_pad, k_pages, v_pages, k_scales, v_scales, bt_1, nfar_97))
    dev_far_s16 = _bench_on_device(far_s16, (q_pad, k_pages, v_pages, k_scales, v_scales, bt_1, nfar_97), tag="b1_s16")
    dev_far_s1 = _bench_on_device(far_s1, (q_pad, k_pages, v_pages, k_scales, v_scales, bt_1, nfar_97), tag="b1_s1")
    t_glob, _ = _bench(glob_full, (q_full, r_full, sinks, rel_w, k_pages, v_pages, k_scales, v_scales, bt_1, q_pos, seq_lens, k_new, v_new, gate))
    dev_glob = _bench_on_device(glob_full, (q_full, r_full, sinks, rel_w, k_pages, v_pages, k_scales, v_scales, bt_1, q_pos, seq_lens, k_new, v_new, gate), tag="b1_glob")
    t_swa, _ = _bench(swa_q8, swa_args)
    dev_swa = _bench_on_device(swa_q8, swa_args, tag="b1_swa")
    t_moe, _ = _bench(moe_t8, (x_moe, topk_ids, topk_w, moe_w))
    dev_moe = _bench_on_device(moe_t8, (x_moe, topk_ids, topk_w, moe_w), tag="b1_moe")
    t_pc, _ = _bench(postconv_q8, pc_args)
    dev_pc = _bench_on_device(postconv_q8, pc_args, tag="b1_pc")
    t_ar = _measure_tp4_allreduce(8)

    xprof = _capture_xprof(
        "b1_verify8_100k",
        combined_step,
        (q_full, r_full, sinks, rel_w, k_pages, v_pages, k_scales, v_scales, bt_1, q_pos, seq_lens, k_new, v_new, gate, x_moe, topk_ids, topk_w, moe_w, swa_args, pc_args),
    )

    far_bytes = NFAR_100K * _far_page_bytes_per_page_int8()
    far_us_s16 = max(dev_far_s16["on_device_median_us"], 1e-3)
    far_us_s1 = max(dev_far_s1["on_device_median_us"], 1e-3)
    far_bw_s16 = (far_bytes / 1e9) / (far_us_s16 / 1e6)
    far_bw_s1 = (far_bytes / 1e9) / (far_us_s1 / 1e6)
    moe_bytes = uniq_exp * _moe_expert_bytes_per_chip()
    moe_us = max(dev_moe["on_device_median_us"], 1e-3)
    moe_bw = (moe_bytes / 1e9) / (moe_us / 1e6)

    return {{
        "regime": "b1_verify8_100k",
        "device_kind": ALL_DEVS[0].device_kind,
        "device_count": len(ALL_DEVS),
        "start_pos": START_POS_100K,
        "global_num_far_pages_at_start_pos": int(global_num_far_pages_v3(jnp.int32(START_POS_100K))),
        "standalone_far_nfar": NFAR_100K,
        "far_page_bytes_int8": _far_page_bytes_per_page_int8(),
        "far_total_bytes_97p": far_bytes,
        "far_splitk_s16_dual_tc": {{
            **t_far_s16,
            **dev_far_s16,
            "us_per_far_page": round(far_us_s16 / NFAR_100K, 3),
            "hbm_gb_s": round(far_bw_s16, 1),
            "hbm_pct_peak": round(100.0 * far_bw_s16 / V5P_HBM_GB_S_PER_CHIP, 1),
        }},
        "far_splitk_s1_single_tc": {{
            **t_far_s1,
            **dev_far_s1,
            "us_per_far_page": round(far_us_s1 / NFAR_100K, 3),
            "hbm_gb_s": round(far_bw_s1, 1),
            "hbm_pct_peak": round(100.0 * far_bw_s1 / V5P_HBM_GB_S_PER_CHIP, 1),
        }},
        "dual_tc_speedup_s16_vs_s1": round(far_us_s1 / far_us_s16, 3),
        "global_paged_attention_v3": {{**t_glob, **dev_glob}},
        "swa_fused_q8_pallas_v3": {{**t_swa, **dev_swa}},
        "moe_small_dedup_t8": {{
            **t_moe,
            **dev_moe,
            "unique_experts": uniq_exp,
            "expert_bytes_per_chip": _moe_expert_bytes_per_chip(),
            "active_weight_mb": round(moe_bytes / 1e6, 2),
            "hbm_gb_s": round(moe_bw, 1),
            "hbm_pct_peak": round(100.0 * moe_bw / V5P_HBM_GB_S_PER_CHIP, 1),
        }},
        "post_conv_res_q8_pallas_v3": {{**t_pc, **dev_pc}},
        "tp4_allreduce_t8": t_ar,
        "xprof": xprof,
    }}


def run_b12_verify8_mixed_nfar():
    bsz = 12
    q_len = 8
    n_tok = bsz * q_len  # 96
    k_pages, v_pages, k_scales, v_scales = _make_global_kv_pool(112)
    moe_w = _make_tp4_moe_weights()
    swa_args, pc_args = _make_swa_and_postconv_inputs(bsz)

    rng = np.random.default_rng(2)
    q_pad = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (bsz, H_KV, 48, D)), dtype=jnp.bfloat16), DEV0)
    # Shared prefix in first 32 pages across non-zero rows; private pages thereafter.
    bt_np = np.zeros((bsz, 104), dtype=np.int32)
    for b, nf in enumerate(MIXED_NFAR):
        for p in range(104):
            bt_np[b, p] = (p % 100) + 1
    bt = jax.device_put(jnp.asarray(bt_np), DEV0)
    nfar_mixed = jax.device_put(jnp.asarray(MIXED_NFAR, dtype=jnp.int32), DEV0)
    nfar_max = jax.device_put(jnp.full((bsz,), max(MIXED_NFAR), dtype=jnp.int32), DEV0)

    # Build q_positions matching MIXED_NFAR exactly via global_num_far_pages_v3(q_pos_min):
    # nfar = (q_pos_min - 1023) // 1024 -> q_pos_min = nfar * 1024 + 1280 for nfar > 0, else 512.
    q_pos_start = np.array([nf * P_SZ + 1280 if nf > 0 else 512 for nf in MIXED_NFAR], dtype=np.int32)
    q_pos = jax.device_put(jnp.asarray(q_pos_start[:, None] + np.arange(q_len, dtype=np.int32)[None, :]), DEV0)
    seq_lens = jax.device_put(jnp.asarray(q_pos_start + q_len, dtype=jnp.int32), DEV0)
    q_full = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (bsz, q_len, H_Q, D)), dtype=jnp.bfloat16), DEV0)
    r_full = jax.device_put(jnp.asarray(rng.normal(0, 0.1, (bsz, q_len, H_Q, D_REL)), dtype=jnp.bfloat16), DEV0)
    sinks = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (bsz, q_len, H_Q)), dtype=jnp.bfloat16), DEV0)
    rel_w = jax.device_put(jnp.asarray(rng.normal(0, 0.05, (REL_EXTENT, D_REL)), dtype=jnp.bfloat16), DEV0)
    gate = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (bsz, q_len, H_Q * D)), dtype=jnp.bfloat16), DEV0)
    k_new = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (bsz, q_len, H_KV, D)), dtype=jnp.bfloat16), DEV0)
    v_new = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (bsz, q_len, H_KV, D)), dtype=jnp.bfloat16), DEV0)

    x_moe = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (n_tok, HIDDEN_SIZE)), dtype=jnp.bfloat16), DEV0)
    topk_ids, topk_w, uniq_exp = _make_realistic_topk(n_tok, seed=22)

    @jax.jit
    def far_only(q_, kp, vp, ks, vs, bt_, nf_):
        with jax.named_scope("m2_b12_far_splitk"):
            return blockspec_far_splitk_pallas(q_, kp, vp, ks, vs, bt_, nf_, num_splits=16, use_pallas=True)

    @jax.jit
    def glob_mixed_nosp(qf, rf, sk, rw, kp, vp, ks, vs, bt_, qp, sl, kn, vn, g):
        with jax.named_scope("m2_b12_global_paged_mixed"):
            return global_paged_attention_v3(
                qf, rf, sk, rw, kp, vp, ks, vs, bt_, qp, sl,
                k_new=kn, v_new=vn, num_splits=16, shared_prefix_pages=0, use_pallas=True, gate=g,
            )

    @jax.jit
    def glob_mixed_sp32(qf, rf, sk, rw, kp, vp, ks, vs, bt_, qp, sl, kn, vn, g):
        with jax.named_scope("m2_b12_global_paged_sp32"):
            return global_paged_attention_v3(
                qf, rf, sk, rw, kp, vp, ks, vs, bt_, qp, sl,
                k_new=kn, v_new=vn, num_splits=16, shared_prefix_pages=32, use_pallas=True, gate=g,
            )

    @jax.jit
    def moe_dedup(x_, ids_, w_, mw_):
        with jax.named_scope("m2_b12_moe_dedup_in_vmem_t96"):
            return w4a8_moe_tp4_dedup_in_vmem_pallas(
                x_, ids_, w_, mw_, group_size=G_MOE,
                situ_beta=MLP_GATE_SOFTCAP, situ_linear_beta=MLP_UP_SOFTCAP,
            )

    @jax.jit
    def swa_q8(*a):
        with jax.named_scope("m2_b12_swa_fused_q8"):
            return swa_fused_q8_pallas_v3(
                *a, swa_idx=0, layer_idx=0,
                qk_clip=QK_L2_CLIP_THRESHOLD, rel_clip_thr=REL_L2_CLIP_THRESHOLD,
                rms_norm_eps=RMS_NORM_EPS, ks_indexed_by_slot=False,
            )

    @jax.jit
    def postconv_q8(r_, x_, p_, w_):
        with jax.named_scope("m2_b12_post_conv_res_q8"):
            return post_conv_res_q8_pallas_v3(r_, x_, p_, w_, layer_idx=0, w_idx=0, add_residual=True)

    @jax.jit
    def combined_b12(qf, rf, sk, rw, kp, vp, ks, vs, bt_, qp, sl, kn, vn, g, x_m, ids_m, w_m, mw, swa_a, pc_a):
        with jax.named_scope("m2_b12_global_paged_mixed"):
            go = global_paged_attention_v3(
                qf, rf, sk, rw, kp, vp, ks, vs, bt_, qp, sl,
                k_new=kn, v_new=vn, num_splits=16, shared_prefix_pages=0, use_pallas=True, gate=g,
            )
        with jax.named_scope("m2_b12_swa_fused_q8"):
            so = swa_fused_q8_pallas_v3(
                *swa_a, swa_idx=0, layer_idx=0,
                qk_clip=QK_L2_CLIP_THRESHOLD, rel_clip_thr=REL_L2_CLIP_THRESHOLD,
                rms_norm_eps=RMS_NORM_EPS, ks_indexed_by_slot=False,
            )[0]
        with jax.named_scope("m2_b12_moe_dedup_in_vmem_t96"):
            mo = w4a8_moe_tp4_dedup_in_vmem_pallas(
                x_m, ids_m, w_m, mw, group_size=G_MOE,
                situ_beta=MLP_GATE_SOFTCAP, situ_linear_beta=MLP_UP_SOFTCAP,
            )
        with jax.named_scope("m2_b12_post_conv_res_q8"):
            po = post_conv_res_q8_pallas_v3(pc_a[0], pc_a[1], pc_a[2], pc_a[3], layer_idx=0, w_idx=0, add_residual=True)
        return go, so, mo, po

    t_far_mixed, _ = _bench(far_only, (q_pad, k_pages, v_pages, k_scales, v_scales, bt, nfar_mixed))
    t_far_max, _ = _bench(far_only, (q_pad, k_pages, v_pages, k_scales, v_scales, bt, nfar_max))
    dev_far_mixed = _bench_on_device(far_only, (q_pad, k_pages, v_pages, k_scales, v_scales, bt, nfar_mixed), tag="b12_fm")
    dev_far_max = _bench_on_device(far_only, (q_pad, k_pages, v_pages, k_scales, v_scales, bt, nfar_max), tag="b12_fmax")
    t_glob_mixed, out_nosp = _bench(glob_mixed_nosp, (q_full, r_full, sinks, rel_w, k_pages, v_pages, k_scales, v_scales, bt, q_pos, seq_lens, k_new, v_new, gate))
    t_glob_sp32, out_sp32 = _bench(glob_mixed_sp32, (q_full, r_full, sinks, rel_w, k_pages, v_pages, k_scales, v_scales, bt, q_pos, seq_lens, k_new, v_new, gate))
    dev_glob_mixed = _bench_on_device(glob_mixed_nosp, (q_full, r_full, sinks, rel_w, k_pages, v_pages, k_scales, v_scales, bt, q_pos, seq_lens, k_new, v_new, gate), tag="b12_gm")
    dev_glob_sp32 = _bench_on_device(glob_mixed_sp32, (q_full, r_full, sinks, rel_w, k_pages, v_pages, k_scales, v_scales, bt, q_pos, seq_lens, k_new, v_new, gate), tag="b12_gsp")
    t_moe_dedup, _ = _bench(moe_dedup, (x_moe, topk_ids, topk_w, moe_w))
    dev_moe_dedup = _bench_on_device(moe_dedup, (x_moe, topk_ids, topk_w, moe_w), tag="b12_moe")
    t_swa, _ = _bench(swa_q8, swa_args)
    dev_swa = _bench_on_device(swa_q8, swa_args, tag="b12_swa")
    t_pc, _ = _bench(postconv_q8, pc_args)
    dev_pc = _bench_on_device(postconv_q8, pc_args, tag="b12_pc")
    t_ar = _measure_tp4_allreduce(n_tok)

    # Pre-dedup legacy in-vmem baseline comparison (K1 sizing check)
    t_moe_old = None
    try:
        from torad_tpu.kernels.moe.w4a8 import (
            choose_moe_max_tiles,
            dynamic_quantize_activations_i8,
            pack_ep_ragged_tiles_with_inv,
        )
        @jax.jit
        def _moe_old_jit(x_, ids_, w_, mw_):
            x_i8, x_sc = dynamic_quantize_activations_i8(x_)
            mt = choose_moe_max_tiles(n_tok, NUM_EXPERTS_PER_TOK, N_ROUTED_EXPERTS, tile_rows=16)
            tx, tsc, trw, texp, tti, tv, _, _ = pack_ep_ragged_tiles_with_inv(
                x_i8, x_sc, ids_, w_,
                chip_rank=0, experts_per_chip=N_ROUTED_EXPERTS, tile_rows=16, max_tiles=mt,
            )
            n_act = jnp.sum(jnp.any(tv, axis=1).astype(jnp.int32))
            return w4a8_moe_tp4_in_vmem_pallas(
                tx, tsc, trw, texp, tti, n_tok, mw_,
                num_active_tiles=n_act, group_size=G_MOE,
                situ_beta=MLP_GATE_SOFTCAP, situ_linear_beta=MLP_UP_SOFTCAP,
            )
        t_moe_old_host, _ = _bench(_moe_old_jit, (x_moe, topk_ids, topk_w, moe_w))
        t_moe_old_dev = _bench_on_device(_moe_old_jit, (x_moe, topk_ids, topk_w, moe_w), tag="b12_moe_old")
        t_moe_old = {{
            **t_moe_old_host,
            **t_moe_old_dev,
            "dedup_speedup_vs_legacy": round(
                t_moe_old_dev["on_device_median_us"] / max(dev_moe_dedup["on_device_median_us"], 1e-3), 3
            ),
            "projected_48L_ms": round(48.0 * t_moe_old_dev["on_device_median_us"] / 1000.0, 2),
        }}
    except Exception as e:
        t_moe_old = {{"error": str(e)}}

    xprof = _capture_xprof(
        "b12_verify8_mixed_nfar",
        combined_b12,
        (q_full, r_full, sinks, rel_w, k_pages, v_pages, k_scales, v_scales, bt, q_pos, seq_lens, k_new, v_new, gate, x_moe, topk_ids, topk_w, moe_w, swa_args, pc_args),
    )

    sum_mixed = sum(MIXED_NFAR)
    sum_max = bsz * max(MIXED_NFAR)
    pb = _far_page_bytes_per_page_int8()
    mixed_us = max(dev_far_mixed["on_device_median_us"], 1e-3)
    max_us = max(dev_far_max["on_device_median_us"], 1e-3)
    mixed_bw = (sum_mixed * pb / 1e9) / (mixed_us / 1e6)
    max_bw = (sum_max * pb / 1e9) / (max_us / 1e6)
    moe_bytes = uniq_exp * _moe_expert_bytes_per_chip()
    moe_us = max(dev_moe_dedup["on_device_median_us"], 1e-3)
    moe_bw = (moe_bytes / 1e9) / (moe_us / 1e6)
    sp32_max_diff = float(jnp.max(jnp.abs(out_nosp.astype(jnp.float32) - out_sp32.astype(jnp.float32))))

    return {{
        "regime": "b12_verify8_mixed_nfar",
        "device_kind": ALL_DEVS[0].device_kind,
        "device_count": len(ALL_DEVS),
        "batch_size": bsz,
        "q_len": q_len,
        "n_tok": n_tok,
        "mixed_nfar": MIXED_NFAR,
        "sum_mixed_pages": sum_mixed,
        "sum_max_pages": sum_max,
        "live_fraction_vs_max": round(sum_mixed / sum_max, 4),
        "zero_far_rows": int(sum(1 for x in MIXED_NFAR if x == 0)),
        "far_splitk_mixed": {{
            **t_far_mixed,
            **dev_far_mixed,
            "us_per_live_page": round(mixed_us / sum_mixed, 3),
            "hbm_gb_s": round(mixed_bw, 1),
            "hbm_pct_peak": round(100.0 * mixed_bw / V5P_HBM_GB_S_PER_CHIP, 1),
        }},
        "far_splitk_uniform_max_97": {{
            **t_far_max,
            **dev_far_max,
            "us_per_live_page": round(max_us / sum_max, 3),
            "hbm_gb_s": round(max_bw, 1),
            "hbm_pct_peak": round(100.0 * max_bw / V5P_HBM_GB_S_PER_CHIP, 1),
        }},
        "mixed_vs_max_time_ratio": round(mixed_us / max_us, 4),
        "global_paged_mixed_sp0": {{**t_glob_mixed, **dev_glob_mixed}},
        "global_paged_mixed_sp32": {{
            **t_glob_sp32,
            **dev_glob_sp32,
            "max_abs_diff_vs_sp0": sp32_max_diff,
            "sp32_speedup_vs_sp0": round(dev_glob_mixed["on_device_median_us"] / max(dev_glob_sp32["on_device_median_us"], 1e-3), 3),
        }},
        "moe_dedup_in_vmem_t96": {{
            **t_moe_dedup,
            **dev_moe_dedup,
            "unique_experts": uniq_exp,
            "active_weight_mb": round(moe_bytes / 1e6, 2),
            "hbm_gb_s": round(moe_bw, 1),
            "hbm_pct_peak": round(100.0 * moe_bw / V5P_HBM_GB_S_PER_CHIP, 1),
            "projected_48L_ms": round(48.0 * moe_us / 1000.0, 2),
        }},
        "moe_legacy_in_vmem_t96": t_moe_old,
        "swa_fused_q8_pallas_v3": {{**t_swa, **dev_swa}},
        "post_conv_res_q8_pallas_v3": {{**t_pc, **dev_pc}},
        "tp4_allreduce_t96": t_ar,
        "xprof": xprof,
    }}


def run_q2048_prefill_100k():
    q_len = {M2_Q_PREFILL}
    n_valid_short = {M2_N_VALID_SHORT}
    g_ratio = H_Q // H_KV  # 6
    k_pages, v_pages, k_scales, v_scales = _make_global_kv_pool(112)
    moe_w = _make_tp4_moe_weights()

    rng = np.random.default_rng(3)
    q_3d = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (q_len, H_Q, D)), dtype=jnp.bfloat16), DEV0)
    r_3d = jax.device_put(jnp.asarray(rng.normal(0, 0.1, (q_len, H_Q, D_REL)), dtype=jnp.bfloat16), DEV0)
    sinks = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (q_len, H_Q)), dtype=jnp.bfloat16), DEV0)
    rel_w = jax.device_put(jnp.asarray(rng.normal(0, 0.05, (REL_EXTENT, D_REL)), dtype=jnp.bfloat16), DEV0)
    k_chunk = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (q_len, H_KV, D)), dtype=jnp.bfloat16), DEV0)
    v_chunk = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (q_len, H_KV, D)), dtype=jnp.bfloat16), DEV0)
    gate = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (q_len, H_Q * D)), dtype=jnp.bfloat16), DEV0)
    bt_1d = jax.device_put(jnp.arange(1, 105, dtype=jnp.int32), DEV0)
    start_pos = jax.device_put(jnp.int32(START_POS_100K), DEV0)
    nfar_val = int(global_num_far_pages_v3(start_pos))  # 96

    q_far_h = q_3d.reshape(q_len, H_KV, g_ratio, D).transpose(1, 0, 2, 3).reshape(1, H_KV, q_len * g_ratio, D)
    bt_2d = bt_1d[None, :]
    nfar_1d = jax.device_put(jnp.asarray([nfar_val], dtype=jnp.int32), DEV0)

    @jax.jit
    def far_prefill_with_nv(qf, kp, vp, ks, vs, bt_, nf_, nv_rows):
        with jax.named_scope("m2_q2048_far_splitk"):
            return blockspec_far_splitk_pallas(
                qf, kp, vp, ks, vs, bt_, nf_, num_splits=1, use_pallas=True, n_valid_q_rows=nv_rows,
            )

    @jax.jit
    def far_prefill_none(qf, kp, vp, ks, vs, bt_, nf_):
        with jax.named_scope("m2_q2048_far_splitk_none"):
            return blockspec_far_splitk_pallas(
                qf, kp, vp, ks, vs, bt_, nf_, num_splits=1, use_pallas=True, n_valid_q_rows=None,
            )

    @jax.jit
    def glob_prefill_nv(q_, r_, sk_, rw_, kc_, vc_, kp, vp, ks, vs, bt_, sp_, g_, nv_):
        with jax.named_scope("m2_q2048_global_chunked_prefill"):
            return chunked_prefill_attention_v3(
                q_, r_, sk_, rw_, kc_, vc_, kp, vp, ks, vs, bt_, sp_,
                is_swa=False, use_pallas=True, gate=g_, n_valid_tokens=nv_,
            )

    @jax.jit
    def glob_prefill_none(q_, r_, sk_, rw_, kc_, vc_, kp, vp, ks, vs, bt_, sp_, g_):
        with jax.named_scope("m2_q2048_global_chunked_prefill_none"):
            return chunked_prefill_attention_v3(
                q_, r_, sk_, rw_, kc_, vc_, kp, vp, ks, vs, bt_, sp_,
                is_swa=False, use_pallas=True, gate=g_, n_valid_tokens=None,
            )

    @jax.jit
    def swa_prefill_nv(q_, r_, sk_, rw_, kc_, vc_, kp, vp, ks, vs, bt_, sp_, g_, nv_):
        with jax.named_scope("m2_q2048_swa_chunked_prefill"):
            return chunked_prefill_attention_v3(
                q_, r_, sk_, rw_, kc_, vc_, kp, vp, ks, vs, bt_, sp_,
                is_swa=True, use_pallas=True, gate=g_, n_valid_tokens=nv_,
            )

    x_moe = jax.device_put(jnp.asarray(rng.normal(0, 0.2, (q_len, HIDDEN_SIZE)), dtype=jnp.bfloat16), DEV0)
    ids_full, w_full, uniq_full = _make_realistic_topk(q_len, seed=33)
    mask_636 = jnp.arange(q_len, dtype=jnp.int32) < n_valid_short
    ids_636 = jnp.where(mask_636[:, None], ids_full, jnp.int32(-1))
    w_636 = jnp.where(mask_636[:, None], w_full, jnp.float32(0.0))
    x_636 = jnp.where(mask_636[:, None], x_moe, jnp.bfloat16(0.0))

    from torad_tpu.kernels.moe.w4a8 import (
        choose_moe_max_tiles,
        dynamic_quantize_activations_i8,
        pack_ep_ragged_tiles_with_inv,
        w4a8_moe_tp4_batched_pallas,
    )

    def _moe_prefill_batched_xla_reduce(x_, ids_, w_, mw_):
        x_i8, x_sc = dynamic_quantize_activations_i8(x_)
        eff_tr = 64
        eff_mt = choose_moe_max_tiles(q_len, NUM_EXPERTS_PER_TOK, N_ROUTED_EXPERTS, tile_rows=eff_tr)
        tx, tsc, trw, texp, _tti, tv, tsi, tsv = pack_ep_ragged_tiles_with_inv(
            x_i8, x_sc, ids_, w_,
            chip_rank=0, experts_per_chip=N_ROUTED_EXPERTS, max_tiles=eff_mt, tile_rows=eff_tr,
        )
        n_act = jnp.sum(jnp.any(tv, axis=1).astype(jnp.int32))
        y_tiles = w4a8_moe_tp4_batched_pallas(
            tx, tsc, trw, texp, mw_,
            num_active_tiles=n_act, group_size=G_MOE,
            situ_beta=MLP_GATE_SOFTCAP, situ_linear_beta=MLP_UP_SOFTCAP,
        )
        y_flat = y_tiles.reshape(eff_mt * eff_tr, HIDDEN_SIZE)
        y_tok_k = jnp.where(tsv[:, :, None], y_flat[tsi].astype(jnp.float32), jnp.float32(0.0))
        return jnp.sum(y_tok_k, axis=1, dtype=jnp.float32).astype(jnp.bfloat16)

    @jax.jit
    def moe_prefill(x_, ids_, w_, mw_):
        with jax.named_scope("m2_q2048_moe_batched"):
            return _moe_prefill_batched_xla_reduce(x_, ids_, w_, mw_)

    # Probe whether SparseCore top-8 gather-reduce lowers on this JAX/libtpu build
    sparsecore_probe = "ok"
    try:
        @jax.jit
        def _sc_probe(x_, ids_, w_, mw_):
            return moe_tp4_w4a8_forward(
                x_, ids_, w_, mw_, group_size=G_MOE, axis_name=None,
                situ_beta=MLP_GATE_SOFTCAP, situ_linear_beta=MLP_UP_SOFTCAP, use_pallas=True,
            )
        _block(_sc_probe(x_636, ids_636, w_636, moe_w))
    except Exception as e:
        sparsecore_probe = f"{{type(e).__name__}}: {{str(e).splitlines()[0]}}"

    nv_636 = jax.device_put(jnp.int32(n_valid_short), DEV0)
    nv_2048 = jax.device_put(jnp.int32(q_len), DEV0)
    nv_rows_636 = jax.device_put(jnp.asarray([n_valid_short * g_ratio], dtype=jnp.int32), DEV0)
    nv_rows_2048 = jax.device_put(jnp.asarray([q_len * g_ratio], dtype=jnp.int32), DEV0)

    t_far_636, _ = _bench(far_prefill_with_nv, (q_far_h, k_pages, v_pages, k_scales, v_scales, bt_2d, nfar_1d, nv_rows_636))
    t_far_2048, _ = _bench(far_prefill_with_nv, (q_far_h, k_pages, v_pages, k_scales, v_scales, bt_2d, nfar_1d, nv_rows_2048))
    t_far_none, _ = _bench(far_prefill_none, (q_far_h, k_pages, v_pages, k_scales, v_scales, bt_2d, nfar_1d))
    dev_far_636 = _bench_on_device(far_prefill_with_nv, (q_far_h, k_pages, v_pages, k_scales, v_scales, bt_2d, nfar_1d, nv_rows_636), tag="far636")
    dev_far_2048 = _bench_on_device(far_prefill_with_nv, (q_far_h, k_pages, v_pages, k_scales, v_scales, bt_2d, nfar_1d, nv_rows_2048), tag="far2048")

    t_glob_636, out_636 = _bench(glob_prefill_nv, (q_3d, r_3d, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt_1d, start_pos, gate, nv_636))
    t_glob_2048, out_2048 = _bench(glob_prefill_nv, (q_3d, r_3d, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt_1d, start_pos, gate, nv_2048))
    t_glob_none, out_none = _bench(glob_prefill_none, (q_3d, r_3d, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt_1d, start_pos, gate))
    dev_glob_636 = _bench_on_device(glob_prefill_nv, (q_3d, r_3d, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt_1d, start_pos, gate, nv_636), tag="glob636")
    dev_glob_2048 = _bench_on_device(glob_prefill_nv, (q_3d, r_3d, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt_1d, start_pos, gate, nv_2048), tag="glob2048")

    t_swa_636, _ = _bench(swa_prefill_nv, (q_3d, r_3d, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt_1d, start_pos, gate, nv_636))
    t_swa_2048, _ = _bench(swa_prefill_nv, (q_3d, r_3d, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt_1d, start_pos, gate, nv_2048))
    dev_swa_636 = _bench_on_device(swa_prefill_nv, (q_3d, r_3d, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt_1d, start_pos, gate, nv_636), tag="swa636")
    dev_swa_2048 = _bench_on_device(swa_prefill_nv, (q_3d, r_3d, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt_1d, start_pos, gate, nv_2048), tag="swa2048")

    t_moe_636, _ = _bench(moe_prefill, (x_636, ids_636, w_636, moe_w))
    t_moe_2048, _ = _bench(moe_prefill, (x_moe, ids_full, w_full, moe_w))
    dev_moe_636 = _bench_on_device(moe_prefill, (x_636, ids_636, w_636, moe_w), tag="moe636")
    dev_moe_2048 = _bench_on_device(moe_prefill, (x_moe, ids_full, w_full, moe_w), tag="moe2048")
    t_ar = _measure_tp4_allreduce(q_len)

    # K2 numerical invariance check: valid rows [0:636] bit-equal, padded tail finite!
    valid_diff_vs_2048 = float(jnp.max(jnp.abs(out_636[:n_valid_short].astype(jnp.float32) - out_2048[:n_valid_short].astype(jnp.float32))))
    valid_diff_vs_none = float(jnp.max(jnp.abs(out_636[:n_valid_short].astype(jnp.float32) - out_none[:n_valid_short].astype(jnp.float32))))
    bit_equal_636_vs_2048 = bool(np.array_equal(
        np.asarray(out_636[:n_valid_short]).view(np.uint16),
        np.asarray(out_2048[:n_valid_short]).view(np.uint16),
    ))
    padded_tail_finite = bool(jnp.all(jnp.isfinite(out_636[n_valid_short:])))

    @jax.jit
    def combined_prefill_step(q_, r_, sk_, rw_, kc_, vc_, kp, vp, ks, vs, bt_, sp_, g_, nv_, xm, im, wm, mw):
        with jax.named_scope("m2_q2048_global_chunked_prefill"):
            go = chunked_prefill_attention_v3(
                q_, r_, sk_, rw_, kc_, vc_, kp, vp, ks, vs, bt_, sp_,
                is_swa=False, use_pallas=True, gate=g_, n_valid_tokens=nv_,
            )
        with jax.named_scope("m2_q2048_swa_chunked_prefill"):
            so = chunked_prefill_attention_v3(
                q_, r_, sk_, rw_, kc_, vc_, kp, vp, ks, vs, bt_, sp_,
                is_swa=True, use_pallas=True, gate=g_, n_valid_tokens=nv_,
            )
        with jax.named_scope("m2_q2048_moe_batched"):
            mo = _moe_prefill_batched_xla_reduce(xm, im, wm, mw)
        return go, so, mo

    xprof_636 = _capture_xprof(
        "q2048_prefill_nv636",
        combined_prefill_step,
        (q_3d, r_3d, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt_1d, start_pos, gate, nv_636, x_636, ids_636, w_636, moe_w),
    )
    xprof_2048 = _capture_xprof(
        "q2048_prefill_nv2048",
        combined_prefill_step,
        (q_3d, r_3d, sinks, rel_w, k_chunk, v_chunk, k_pages, v_pages, k_scales, v_scales, bt_1d, start_pos, gate, nv_2048, x_moe, ids_full, w_full, moe_w),
    )

    return {{
        "regime": "q2048_prefill_100k",
        "device_kind": ALL_DEVS[0].device_kind,
        "device_count": len(ALL_DEVS),
        "q_len": q_len,
        "start_pos": START_POS_100K,
        "nfar": nfar_val,
        "n_valid_short": n_valid_short,
        "active_far_query_groups_636": (n_valid_short * g_ratio + 511) // 512,
        "total_far_query_groups_2048": (q_len * g_ratio + 511) // 512,
        "sparsecore_top8_probe_jax011": sparsecore_probe,
        "far_splitk_nv636": {{**t_far_636, **dev_far_636}},
        "far_splitk_nv2048": {{**t_far_2048, **dev_far_2048}},
        "far_splitk_none": t_far_none,
        "far_speedup_636_vs_2048": round(dev_far_2048["on_device_median_us"] / max(dev_far_636["on_device_median_us"], 1e-3), 3),
        "global_prefill_nv636": {{**t_glob_636, **dev_glob_636}},
        "global_prefill_nv2048": {{**t_glob_2048, **dev_glob_2048}},
        "global_prefill_none": t_glob_none,
        "global_prefill_speedup_636_vs_2048": round(dev_glob_2048["on_device_median_us"] / max(dev_glob_636["on_device_median_us"], 1e-3), 3),
        "global_prefill_8L_saved_ms": round(8.0 * (dev_glob_2048["on_device_median_us"] - dev_glob_636["on_device_median_us"]) / 1000.0, 2),
        "swa_prefill_nv636": {{**t_swa_636, **dev_swa_636}},
        "swa_prefill_nv2048": {{**t_swa_2048, **dev_swa_2048}},
        "swa_prefill_speedup_636_vs_2048": round(dev_swa_2048["on_device_median_us"] / max(dev_swa_636["on_device_median_us"], 1e-3), 3),
        "moe_prefill_nv636": {{**t_moe_636, **dev_moe_636}},
        "moe_prefill_nv2048": {{**t_moe_2048, **dev_moe_2048}},
        "moe_prefill_speedup_636_vs_2048": round(dev_moe_2048["on_device_median_us"] / max(dev_moe_636["on_device_median_us"], 1e-3), 3),
        "tp4_allreduce_t2048": t_ar,
        "k2_parity": {{
            "valid_max_abs_diff_vs_2048": valid_diff_vs_2048,
            "valid_max_abs_diff_vs_none": valid_diff_vs_none,
            "bit_equal_636_vs_2048": bit_equal_636_vs_2048,
            "padded_tail_finite": padded_tail_finite,
        }},
        "xprof_nv636": xprof_636,
        "xprof_nv2048": xprof_2048,
    }}


if REGIME == "b1_verify8_100k":
    res = run_b1_verify8_100k()
elif REGIME == "b12_verify8_mixed_nfar":
    res = run_b12_verify8_mixed_nfar()
elif REGIME == "q2048_prefill_100k":
    res = run_q2048_prefill_100k()
else:
    raise ValueError(f"Unknown regime: {{REGIME}}")

print("M2_JSON_BEGIN")
print(json.dumps(res, indent=2))
print("M2_JSON_END")
'''


def extract_json_payload(stdout: str, begin_marker: str = "M2_JSON_BEGIN", end_marker: str = "M2_JSON_END") -> dict[str, Any]:
    """Parse structured JSON emitted between markers in TPU stdout."""
    i0 = stdout.find(begin_marker)
    i1 = stdout.find(end_marker)
    if i0 == -1 or i1 == -1 or i1 <= i0:
        raise ValueError(f"Markers {begin_marker}..{end_marker} not found in stdout:\n{stdout[-2000:]}")
    raw = stdout[i0 + len(begin_marker) : i1].strip()
    return json.loads(raw)


def run_m2_suite(
    *,
    regimes: tuple[str, ...] = ("b1_verify8_100k", "b12_verify8_mixed_nfar", "q2048_prefill_100k"),
    port: int = 8300,
    iters: int = 30,
    trace_iters: int = 5,
    timeout: int = 600,
    local: bool = False,
    trace_out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all requested M2 regimes locally on a TPU VM or remotely via `:8300`."""
    deps = None if local else collect_repo_dependencies()
    results: dict[str, Any] = {}
    for regime in regimes:
        code = _build_remote_m2_script(regime, iters=iters, trace_iters=trace_iters)
        if local:
            ns: dict[str, Any] = {"__name__": "__main__"}
            exec(compile(code, f"<m2:{regime}>", "exec"), ns)
            results[regime] = ns["res"]
        else:
            r_trace_dir = (trace_out_dir / regime) if trace_out_dir is not None else None
            job = submit_tpu_server_job(
                code,
                port=port,
                action="profile",
                timeout=timeout,
                dependencies=deps,
                trace_out_dir=r_trace_dir,
            )
            if job["status"] != "completed" or job["exit_code"] != 0:
                raise RuntimeError(
                    f"M2 regime {regime!r} failed (status={job['status']}, exit={job['exit_code']}):\n"
                    f"STDERR:\n{job.get('error')}\nSTDOUT:\n{job.get('output', '')[-2000:]}"
                )
            parsed = extract_json_payload(job["output"])
            parsed["_job_meta"] = {
                "job_id": job["job_id"],
                "queue_wait_s": job["queue_wait_s"],
                "run_duration_s": job["run_duration_s"],
                "extracted_traces": job["extracted_traces"],
            }
            results[regime] = parsed
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M2 100K-context XProf benchmarks on TPU v5p.")
    parser.add_argument(
        "--regime",
        choices=["all", "b1_verify8_100k", "b12_verify8_mixed_nfar", "q2048_prefill_100k"],
        default="all",
    )
    parser.add_argument("--port", type=int, default=8300, help="MaxKernel TPU server port (default 8300).")
    parser.add_argument("--iters", type=int, default=30, help="Timed steady-state iterations per kernel.")
    parser.add_argument("--trace-iters", type=int, default=5, help="Iterations captured inside jax.profiler.trace.")
    parser.add_argument("--timeout", type=int, default=600, help="Per-regime TPU server timeout in seconds.")
    parser.add_argument("--local", action="store_true", help="Run directly on a local TPU VM instead of :8300.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save full JSON output.")
    parser.add_argument("--trace-dir", type=Path, default=None, help="Optional dir to extract downloaded .xplane.pb.")
    args = parser.parse_args()

    regimes = (
        ("b1_verify8_100k", "b12_verify8_mixed_nfar", "q2048_prefill_100k")
        if args.regime == "all"
        else (args.regime,)
    )
    results = run_m2_suite(
        regimes=regimes,
        port=args.port,
        iters=args.iters,
        trace_iters=args.trace_iters,
        timeout=args.timeout,
        local=args.local,
        trace_out_dir=args.trace_dir,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
