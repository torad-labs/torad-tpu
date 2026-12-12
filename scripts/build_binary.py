#!/usr/bin/env python3
"""Source-free Linux x86_64 binary packager for Inkling 2 Small (`torad-tpu-serve`).

Produces a 100% source-free deployment bundle under `<out_dir>/torad-tpu-serve/`
(and `<out_dir>/torad-tpu-serve-linux-x86_64.tar.gz` + `SHA256SUMS` ready for Cloudflare R2)
containing **ZERO `.py`, ZERO `.c`, and ZERO `.pyc` files**:

  1. Cython native ELF `.so` compilation (`Cython.Build.cythonize` + `gcc -O3 -shared -fPIC` +
     `strip --strip-unneeded`) of the entire Inkling 2 Small runtime: spec, Pallas kernels,
     streaming GGUF loader, and serving stack (including compiled package `__init__.so` markers).
  2. Native stripped ELF launcher `torad-tpu-serve` embedding `libpython3.12` via `PyConfig` +
     `Py_InitializeFromConfig`, baking the production TPU `v5p-8` `LIBTPU_INIT_ARGS`, resolving
     `VIRTUAL_ENV/pyvenv.cfg` portably across Ubuntu 22.04/24.04 TPU VMs, bundling
     `lib/libpython3.12.so.1.0` via `$ORIGIN/lib`, and invoking
     `models.inkling2_small.serving.cli.main(sys.argv[1:])`.
  3. Deterministic `.tar.gz` archive + `SHA256SUMS` + Cloudflare R2 (`packs.torad.ai`) manifest.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time
from typing import Any, Sequence
import urllib.request
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Cython module target inventory (clean single-path runtime only)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModuleTarget:
    dotted_name: str
    rel_out_path: str
    source_path: Path | None = None
    generated_source: str | None = None


def _resolve_build_git_sha(repo_root: Path) -> str:
    env_sha = os.environ.get("TORAD_TPU_BUILD_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short=7", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _baked_package_init_source(repo_root: Path, git_sha: str) -> str:
    src = (repo_root / "models/inkling2_small/__init__.py").read_text(encoding="utf-8")
    return src.replace('__build_sha__ = "source"', f'__build_sha__ = "{git_sha}"', 1)


def _collect_module_targets(repo_root: Path, *, git_sha: str | None = None) -> list[ModuleTarget]:
    """Collect every production runtime module to compile into stripped ELF `.so` files."""
    resolved_sha = git_sha or _resolve_build_git_sha(repo_root)
    pkg_inits = [
        ModuleTarget("models.__init__", "models/__init__", generated_source='"""Compiled package."""\n'),
        ModuleTarget(
            "models.inkling2_small.__init__",
            "models/inkling2_small/__init__",
            source_path=repo_root / "models/inkling2_small/__init__.py",
            generated_source=_baked_package_init_source(repo_root, resolved_sha),
        ),
        ModuleTarget(
            "models.inkling2_small.kernels.__init__",
            "models/inkling2_small/kernels/__init__",
            source_path=repo_root / "models/inkling2_small/kernels/__init__.py",
        ),
        ModuleTarget(
            "models.inkling2_small.loader.__init__",
            "models/inkling2_small/loader/__init__",
            source_path=repo_root / "models/inkling2_small/loader/__init__.py",
        ),
        ModuleTarget(
            "models.inkling2_small.serving.__init__",
            "models/inkling2_small/serving/__init__",
            source_path=repo_root / "models/inkling2_small/serving/__init__.py",
        ),
        ModuleTarget(
            "models.inkling2_small.vision.__init__",
            "models/inkling2_small/vision/__init__",
            source_path=repo_root / "models/inkling2_small/vision/__init__.py",
        ),
    ]

    runtime_modules = (
        "models/inkling2_small/spec.py",
        # Pallas TPU v5p kernels
        "models/inkling2_small/kernels/attention.py",
        "models/inkling2_small/kernels/cptq_long_context.py",
        "models/inkling2_small/kernels/flash_swa_prefill.py",
        "models/inkling2_small/kernels/fused_ops.py",
        "models/inkling2_small/kernels/fwht_kv.py",
        "models/inkling2_small/kernels/global_attn_concurrent_v4.py",
        "models/inkling2_small/kernels/ici_overlap.py",
        "models/inkling2_small/kernels/inplace_kv_router.py",
        "models/inkling2_small/kernels/moe_mixed_w3w4.py",
        "models/inkling2_small/kernels/moe_w4a8.py",
        "models/inkling2_small/kernels/quest_sparse_kv.py",
        "models/inkling2_small/kernels/sparsecore_moe.py",
        "models/inkling2_small/kernels/w3a8_moe_fast_pallas.py",
        "models/inkling2_small/kernels/w3a8_odd4_fused_pallas.py",
        # Zero-disk streaming GGUF, mmproj & pre-quantized sharded checkpoint loaders
        "models/inkling2_small/loader/ggml_dequant.py",
        "models/inkling2_small/loader/gguf_stream_loader.py",
        "models/inkling2_small/loader/mmproj_loader.py",
        "models/inkling2_small/loader/safetensors_stream_loader.py",
        "models/inkling2_small/loader/sharded_checkpoint.py",
        # Inkling2v vision encoder & PDF multimodal extractor
        "models/inkling2_small/vision/inkling2v.py",
        # Serving runtime
        "models/inkling2_small/serving/adaptive_chunked_prefill_planner.py",
        "models/inkling2_small/serving/adaptive_compile_warmup_prioritizer.py",
        "models/inkling2_small/serving/adaptive_kv_controller.py",
        "models/inkling2_small/serving/adaptive_kv_quant_precision_router.py",
        "models/inkling2_small/serving/adaptive_spec.py",
        "models/inkling2_small/serving/adaptive_sse_frame_coalescer.py",
        "models/inkling2_small/serving/admission.py",
        "models/inkling2_small/serving/agent_loop_circuit_breaker.py",
        "models/inkling2_small/serving/anthropic_count_tokens_endpoint.py",
        "models/inkling2_small/serving/anthropic_document_citations_bridge.py",
        "models/inkling2_small/serving/anthropic_message_batches_bridge.py",
        "models/inkling2_small/serving/anthropic_prompt_cache_breakpoints.py",
        "models/inkling2_small/serving/async_decode_pipeline.py",
        "models/inkling2_small/serving/background_warmer.py",
        "models/inkling2_small/serving/batch_sampling_entropy_governor.py",
        "models/inkling2_small/serving/batched_prefill_driver.py",
        "models/inkling2_small/serving/canary_rollout_step_controller.py",
        "models/inkling2_small/serving/canary_shadow_gate.py",
        "models/inkling2_small/serving/chat_format.py",
        "models/inkling2_small/serving/cli.py",
        "models/inkling2_small/serving/client_disconnect_reclaimer.py",
        "models/inkling2_small/serving/compact_snapshot_and_autopin.py",
        "models/inkling2_small/serving/compaction_guard.py",
        "models/inkling2_small/serving/compile_cache_manifest.py",
        "models/inkling2_small/serving/config.py",
        "models/inkling2_small/serving/context_chunk_dedup.py",
        "models/inkling2_small/serving/conversation_compaction_advisor.py",
        "models/inkling2_small/serving/deterministic_replay_verifier.py",
        "models/inkling2_small/serving/disagg_kv_handoff.py",
        "models/inkling2_small/serving/dspark_calibration_monitor.py",
        "models/inkling2_small/serving/engine.py",
        "models/inkling2_small/serving/fair_batch_prefill.py",
        "models/inkling2_small/serving/fleet_capacity_cli_runner.py",
        "models/inkling2_small/serving/fleet_capacity_replay_simulator.py",
        "models/inkling2_small/serving/fleet_kv_aware_router_bridge.py",
        "models/inkling2_small/serving/fleet_ops_cli.py",
        "models/inkling2_small/serving/fleet_proxy_gateway.py",
        "models/inkling2_small/serving/flight_recorder.py",
        "models/inkling2_small/serving/full_stack_benchmark_suite.py",
        "models/inkling2_small/serving/gateway_hedged_handoff_e2e.py",
        "models/inkling2_small/serving/gcs_r2_model_pack_cache.py",
        "models/inkling2_small/serving/gguf_checkpoint_integrity.py",
        "models/inkling2_small/serving/hang_watchdog.py",
        "models/inkling2_small/serving/http_app.py",
        "models/inkling2_small/serving/ici_link_straggler_detector.py",
        "models/inkling2_small/serving/kv_ab_evaluator.py",
        "models/inkling2_small/serving/kv_cache_topology_inspector.py",
        "models/inkling2_small/serving/kv_fragmentation_defrag.py",
        "models/inkling2_small/serving/kv_nvme_compaction_gc.py",
        "models/inkling2_small/serving/kv_page_checksum_scrubber.py",
        "models/inkling2_small/serving/live_preemption.py",
        "models/inkling2_small/serving/live_slo_autotune_loop.py",
        "models/inkling2_small/serving/logit_bias_and_token_mask_compiler.py",
        "models/inkling2_small/serving/logprobs_calibration_streamer.py",
        "models/inkling2_small/serving/memory_pressure_governor.py",
        "models/inkling2_small/serving/moe_expert_load_tracker.py",
        "models/inkling2_small/serving/multi_replica_kv_directory.py",
        "models/inkling2_small/serving/multi_source_draft_arbitrator.py",
        "models/inkling2_small/serving/multi_tenant_quota_ledger.py",
        "models/inkling2_small/serving/multi_turn_session_affinity_predictor.py",
        "models/inkling2_small/serving/multi_wave_e2e_harness.py",
        "models/inkling2_small/serving/numerical_canary.py",
        "models/inkling2_small/serving/nvme_kv_tier.py",
        "models/inkling2_small/serving/offline_batch_idle_filler.py",
        "models/inkling2_small/serving/openai_legacy_completions_fim_bridge.py",
        "models/inkling2_small/serving/openai_responses_stateful_bridge.py",
        "models/inkling2_small/serving/parallel_fork_beam_planner.py",
        "models/inkling2_small/serving/prefill_ici.py",
        "models/inkling2_small/serving/prefill_storm_guard.py",
        "models/inkling2_small/serving/prefix_cache.py",
        "models/inkling2_small/serving/prefix_cache_hot_key_replication_advisor.py",
        "models/inkling2_small/serving/prefix_fleet_router.py",
        "models/inkling2_small/serving/prefix_warmup_replayer.py",
        "models/inkling2_small/serving/proactive_compaction_cache.py",
        "models/inkling2_small/serving/prometheus_fleet_exporter.py",
        "models/inkling2_small/serving/prompt_cache_savings_reporter.py",
        "models/inkling2_small/serving/prompt_lookup_drafter.py",
        "models/inkling2_small/serving/protocol_message_canonicalizer.py",
        "models/inkling2_small/serving/qgre_backend_contract_v1.py",
        "models/inkling2_small/serving/quest_and_h2d_bridge.py",
        "models/inkling2_small/serving/quest_page_budget_calibrator.py",
        "models/inkling2_small/serving/qos_aging_admission_queue.py",
        "models/inkling2_small/serving/radix_subpage_cache.py",
        "models/inkling2_small/serving/repo_span_drafter.py",
        "models/inkling2_small/serving/request_admission_token_estimator.py",
        "models/inkling2_small/serving/request_deadline_and_timeout_budget.py",
        "models/inkling2_small/serving/request_hedging_circuit_breaker.py",
        "models/inkling2_small/serving/request_idempotency_deduplicator.py",
        "models/inkling2_small/serving/response_format_and_json_healer.py",
        "models/inkling2_small/serving/rolling_upgrade_orchestrator.py",
        "models/inkling2_small/serving/scan_pipeline.py",
        "models/inkling2_small/serving/scheduler.py",
        "models/inkling2_small/serving/session_checkpoint_bundle.py",
        "models/inkling2_small/serving/session_parking.py",
        "models/inkling2_small/serving/slo_telemetry.py",
        "models/inkling2_small/serving/spec_depth_autotuner.py",
        "models/inkling2_small/serving/speculative_tool_prefetch.py",
        "models/inkling2_small/serving/spot_fleet_autoscaler.py",
        "models/inkling2_small/serving/spot_preemption_live_evacuator.py",
        "models/inkling2_small/serving/sse_anthropic_thinking_signature_codec.py",
        "models/inkling2_small/serving/sse_responses_event_streamer.py",
        "models/inkling2_small/serving/startup.py",
        "models/inkling2_small/serving/streaming_backpressure_mux.py",
        "models/inkling2_small/serving/streaming_stop_sequence_holdback.py",
        "models/inkling2_small/serving/structured_json_schema_sampler.py",
        "models/inkling2_small/serving/structured_tool_grammar.py",
        "models/inkling2_small/serving/tenant_qos_shaper.py",
        "models/inkling2_small/serving/tenant_rate_limit_headers_and_token_bucket.py",
        "models/inkling2_small/serving/tiered_kv_manager.py",
        "models/inkling2_small/serving/token_budget_reasoning_governor.py",
        "models/inkling2_small/serving/tool_call_schema_healer.py",
        "models/inkling2_small/serving/tool_choice_and_parallel_calls_governor.py",
        "models/inkling2_small/serving/tree_spec_bridge.py",
        "models/inkling2_small/serving/turn_continuity.py",
        "models/inkling2_small/serving/utf8_byte_piece_and_surrogate_healer.py",
        "models/inkling2_small/serving/w3c_traceparent_and_genai_spans.py",
        "models/inkling2_small/serving/warmup_planner.py",
        "models/inkling2_small/serving/waves_11_17_e2e_integration.py",
        "models/inkling2_small/serving/waves_16_18_e2e_harness.py",
        "models/inkling2_small/serving/waves_19_20_e2e_harness.py",
        "models/inkling2_small/serving/waves_21_spot_and_protocol_e2e.py",
        "models/inkling2_small/serving/waves_22_23_e2e_harness.py",
        "models/inkling2_small/serving/waves_24_e2e_harness.py",
        "models/inkling2_small/serving/waves_25_e2e_harness.py",
        "models/inkling2_small/serving/waves_26_e2e_harness.py",
        "models/inkling2_small/serving/waves_27_e2e_harness.py",
    )

    targets = list(pkg_inits)
    for rel_py in runtime_modules:
        src_p = repo_root / rel_py
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing runtime module source: {src_p}")
        rel_out = rel_py[:-3]
        dotted = rel_out.replace("/", ".")
        targets.append(ModuleTarget(dotted, rel_out, source_path=src_p))
    return targets


# ---------------------------------------------------------------------------
# 2. Cython -> gcc -O3 -> strip native ELF `.so`
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _compile_one_c_to_so(
    c_file: str,
    so_path: Path,
    include_dir: str,
    opt_flag: str,
) -> tuple[str, int]:
    so_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "gcc",
            opt_flag,
            "-shared",
            "-fPIC",
            f"-I{include_dir}",
            c_file,
            "-o",
            str(so_path),
        ],
        check=True,
    )
    subprocess.run(["strip", "--strip-unneeded", str(so_path)], check=True)
    return str(so_path), so_path.stat().st_size


def compile_cython_modules(
    targets: Sequence[ModuleTarget],
    lib_so_dir: Path,
    *,
    jobs: int = 4,
    opt_flag: str = "-O3",
) -> dict[str, dict[str, Any]]:
    from Cython.Compiler import Options as cython_options

    cython_options.docstrings = False

    include_dir = sysconfig.get_config_var("INCLUDEPY")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if not include_dir or not ext_suffix:
        raise RuntimeError("Could not determine Python INCLUDEPY / EXT_SUFFIX from sysconfig.")

    lib_so_dir.mkdir(parents=True, exist_ok=True)
    compiled_info: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="torad_tpu_cython_") as staging:
        stage_root = Path(staging)
        src_stage = stage_root / "src"
        c_build_dir = stage_root / "build_c"
        src_stage.mkdir(parents=True, exist_ok=True)
        c_build_dir.mkdir(parents=True, exist_ok=True)

        directives = {
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        }
        so_outputs: dict[str, Path] = {}
        staged_targets: list[tuple[str, Path]] = []

        for tgt in targets:
            staged_py = src_stage / (tgt.rel_out_path + ".py")
            staged_py.parent.mkdir(parents=True, exist_ok=True)
            if tgt.generated_source is not None:
                staged_py.write_text(tgt.generated_source, encoding="utf-8")
            else:
                assert tgt.source_path is not None
                staged_py.write_bytes(tgt.source_path.read_bytes())

            staged_targets.append((tgt.dotted_name, staged_py))
            so_outputs[tgt.dotted_name] = lib_so_dir / (tgt.rel_out_path + ext_suffix)

        try:
            from Cython.Build import cythonize
            from setuptools import Extension

            ext_specs = [Extension(name, [str(spy)]) for name, spy in staged_targets]
            cythonized = cythonize(
                ext_specs,
                compiler_directives=directives,
                build_dir=str(c_build_dir),
                nthreads=1,
                quiet=True,
            )
            tasks = [
                (ext_obj.name, ext_obj.sources[0], so_outputs[ext_obj.name])
                for ext_obj in cythonized
            ]
        except ImportError:
            from Cython.Compiler.Main import CompilationOptions, compile_single

            tasks = []
            for name, spy in staged_targets:
                c_out = c_build_dir / (name.replace(".", "/") + ".c")
                c_out.parent.mkdir(parents=True, exist_ok=True)
                copts = CompilationOptions(
                    language_level=3,
                    output_file=str(c_out),
                    compiler_directives=directives,
                )
                res = compile_single(str(spy), copts, full_module_name=name)
                if res.num_errors > 0:
                    raise RuntimeError(f"Cython compilation failed for {name} ({res.num_errors} errors)")
                tasks.append((name, str(c_out), so_outputs[name]))

        max_workers = max(1, min(int(jobs), os.cpu_count() or 2))
        if max_workers == 1:
            for name, c_src, so_out in tasks:
                _, sz = _compile_one_c_to_so(c_src, so_out, include_dir, opt_flag)
                compiled_info[name] = {
                    "path": str(so_out.relative_to(lib_so_dir.parent)),
                    "bytes": sz,
                    "sha256": _sha256_file(so_out),
                }
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                fut_map = {
                    pool.submit(_compile_one_c_to_so, c_src, so_out, include_dir, opt_flag): (name, so_out)
                    for name, c_src, so_out in tasks
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    name, so_out = fut_map[fut]
                    _, sz = fut.result()
                    compiled_info[name] = {
                        "path": str(so_out.relative_to(lib_so_dir.parent)),
                        "bytes": sz,
                        "sha256": _sha256_file(so_out),
                    }

    return compiled_info


# ---------------------------------------------------------------------------
# 3. Portable Native Stripped ELF Launcher (`torad-tpu-serve`)
# ---------------------------------------------------------------------------
DEFAULT_V5P_LIBTPU_INIT_ARGS: str = (
    "--xla_tpu_enable_latency_hiding_scheduler=true "
    "--xla_tpu_enable_async_collective_fusion=true "
    "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true "
    "--xla_tpu_enable_async_collective_fusion_multiple_steps=true "
    "--xla_enable_async_all_reduce=true "
    "--xla_tpu_megacore_fusion_allow_ags=true "
    "--xla_tpu_enable_data_parallel_all_reduce_opt=true"
)

_LAUNCHER_C_TEMPLATE = r'''
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <ctype.h>
#include <libgen.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

#ifndef DEFAULT_PYTHON_HOME
#error "DEFAULT_PYTHON_HOME must be defined"
#endif

#ifndef DEFAULT_SITE_PACKAGES
#error "DEFAULT_SITE_PACKAGES must be defined"
#endif

#ifndef DEFAULT_V5P_LIBTPU_INIT_ARGS
#define DEFAULT_V5P_LIBTPU_INIT_ARGS \
    "--xla_tpu_enable_latency_hiding_scheduler=true " \
    "--xla_tpu_enable_async_collective_fusion=true " \
    "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true " \
    "--xla_tpu_enable_async_collective_fusion_multiple_steps=true " \
    "--xla_enable_async_all_reduce=true " \
    "--xla_tpu_megacore_fusion_allow_ags=true " \
    "--xla_tpu_enable_data_parallel_all_reduce_opt=true"
#endif

static int resolve_pyhome_from_venv(const char *venv, char *out, size_t out_sz) {
    if (!venv || venv[0] == '\0') return 0;
    char cfg_path[PATH_MAX];
    snprintf(cfg_path, sizeof(cfg_path), "%s/pyvenv.cfg", venv);
    FILE *fp = fopen(cfg_path, "r");
    if (!fp) return 0;
    char line[PATH_MAX];
    int found = 0;
    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p && isspace((unsigned char)*p)) ++p;
        if (strncmp(p, "home", 4) != 0) continue;
        p += 4;
        while (*p && isspace((unsigned char)*p)) ++p;
        if (*p != '=') continue;
        ++p;
        while (*p && isspace((unsigned char)*p)) ++p;
        size_t n = strlen(p);
        while (n > 0 && (p[n - 1] == '\n' || p[n - 1] == '\r' || isspace((unsigned char)p[n - 1]))) {
            p[--n] = '\0';
        }
        while (n > 1 && p[n - 1] == '/') p[--n] = '\0';
        if (n > 4 && strcmp(p + n - 4, "/bin") == 0) {
            p[n - 4] = '\0';
            n -= 4;
        }
        if (n > 0 && access(p, R_OK | X_OK) == 0) {
            snprintf(out, out_sz, "%s", p);
            found = 1;
            break;
        }
    }
    fclose(fp);
    return found;
}

static int is_truthy_env(const char *name) {
    const char *val = getenv(name);
    if (!val || val[0] == '\0') return 0;
    if (strcmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
        strcasecmp(val, "no") == 0 || strcasecmp(val, "off") == 0) {
        return 0;
    }
    return 1;
}

static int append_sys_path(PyObject *sys_path, const char *path_utf8, int prepend) {
    if (!path_utf8 || path_utf8[0] == '\0') return 0;
    PyObject *p = PyUnicode_DecodeFSDefault(path_utf8);
    if (!p) return -1;
    int rc = prepend ? PyList_Insert(sys_path, 0, p) : PyList_Append(sys_path, p);
    Py_DECREF(p);
    return rc;
}

static int add_site_dir(PyObject *site_mod, PyObject *sys_path, const char *path_utf8) {
    if (!path_utf8 || path_utf8[0] == '\0') return 0;
    if (access(path_utf8, R_OK | X_OK) != 0) return 0;
    if (site_mod) {
        PyObject *res = PyObject_CallMethod(site_mod, "addsitedir", "s", path_utf8);
        if (!res) return -1;
        Py_DECREF(res);
        return 0;
    }
    return append_sys_path(sys_path, path_utf8, 0);
}

int main(int argc, char **argv) {
#ifdef SIGPIPE
    signal(SIGPIPE, SIG_IGN);
#endif
    char exe_buf[PATH_MAX];
    ssize_t exe_len = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (exe_len <= 0) {
        fprintf(stderr, "torad-tpu-serve: failed to resolve /proc/self/exe\n");
        return 1;
    }
    exe_buf[exe_len] = '\0';

    char dir_copy[PATH_MAX];
    snprintf(dir_copy, sizeof(dir_copy), "%s", exe_buf);
    char *exe_dir = dirname(dir_copy);

    char lib_so_dir[PATH_MAX];
    snprintf(lib_so_dir, sizeof(lib_so_dir), "%s/lib_so", exe_dir);

    setenv("TORAD_TPU_BUNDLE_DIR", exe_dir, 1);
    const char *preset_env = getenv("TORAD_TPU_XLA_PRESET");
    if (!is_truthy_env("TORAD_TPU_DISABLE_DEFAULT_XLA_FLAGS") &&
        (!preset_env || preset_env[0] == '\0')) {
        setenv("LIBTPU_INIT_ARGS", DEFAULT_V5P_LIBTPU_INIT_ARGS, 0);
    }

    PyConfig config;
    PyConfig_InitIsolatedConfig(&config);
    config.install_signal_handlers = 1;
    config.parse_argv = 0;
    config.safe_path = 1;
    config.write_bytecode = 0;

    char venv_pyhome[PATH_MAX];
    const char *py_home = getenv("TORAD_TPU_PYTHON_HOME");
    if (!py_home || py_home[0] == '\0') {
        const char *venv_env = getenv("VIRTUAL_ENV");
        if (resolve_pyhome_from_venv(venv_env, venv_pyhome, sizeof(venv_pyhome))) {
            py_home = venv_pyhome;
        } else if (access(DEFAULT_PYTHON_HOME, R_OK | X_OK) == 0) {
            py_home = DEFAULT_PYTHON_HOME;
        } else {
            py_home = "/usr";
        }
    }

    PyStatus status = PyConfig_SetBytesString(&config, &config.home, py_home);
    if (PyStatus_Exception(status)) { PyConfig_Clear(&config); Py_ExitStatusException(status); }
    status = PyConfig_SetBytesString(&config, &config.program_name, exe_buf);
    if (PyStatus_Exception(status)) { PyConfig_Clear(&config); Py_ExitStatusException(status); }
    status = PyConfig_SetBytesArgv(&config, argc, argv);
    if (PyStatus_Exception(status)) { PyConfig_Clear(&config); Py_ExitStatusException(status); }
    status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) { Py_ExitStatusException(status); }

    int exit_code = 0;
    PyObject *sys_path = PySys_GetObject("path");
    if (!sys_path) {
        fprintf(stderr, "torad-tpu-serve: failed to obtain sys.path\n");
        Py_FinalizeEx();
        return 1;
    }

    if (append_sys_path(sys_path, lib_so_dir, 1) != 0) {
        PyErr_Print();
        Py_FinalizeEx();
        return 1;
    }

    PyObject *site_mod = PyImport_ImportModule("site");
    if (!site_mod) PyErr_Clear();

    const char *env_site = getenv("TORAD_TPU_SITE_PACKAGES");
    if (env_site && env_site[0] != '\0') {
        if (add_site_dir(site_mod, sys_path, env_site) != 0) {
            Py_XDECREF(site_mod); PyErr_Print(); Py_FinalizeEx(); return 1;
        }
    }
    const char *venv = getenv("VIRTUAL_ENV");
    if (venv && venv[0] != '\0') {
        char venv_site[PATH_MAX];
        snprintf(venv_site, sizeof(venv_site), "%s/lib/python%d.%d/site-packages",
                 venv, PY_MAJOR_VERSION, PY_MINOR_VERSION);
        if (add_site_dir(site_mod, sys_path, venv_site) != 0) {
            Py_XDECREF(site_mod); PyErr_Print(); Py_FinalizeEx(); return 1;
        }
    }
    if (add_site_dir(site_mod, sys_path, DEFAULT_SITE_PACKAGES) != 0) {
        Py_XDECREF(site_mod); PyErr_Print(); Py_FinalizeEx(); return 1;
    }
    Py_XDECREF(site_mod);

    PyObject *mod = PyImport_ImportModule("models.inkling2_small.serving.cli");
    if (!mod) { PyErr_Print(); Py_FinalizeEx(); return 1; }

    PyObject *main_fn = PyObject_GetAttrString(mod, "main");
    Py_DECREF(mod);
    if (!main_fn || !PyCallable_Check(main_fn)) {
        Py_XDECREF(main_fn);
        fprintf(stderr, "torad-tpu-serve: cli.main is missing or not callable\n");
        Py_FinalizeEx();
        return 1;
    }

    PyObject *py_argv = PyList_New(argc > 1 ? argc - 1 : 0);
    if (!py_argv) { Py_DECREF(main_fn); PyErr_Print(); Py_FinalizeEx(); return 1; }
    for (int i = 1; i < argc; ++i) {
        PyObject *arg_str = PyUnicode_DecodeFSDefault(argv[i]);
        if (!arg_str) { Py_DECREF(py_argv); Py_DECREF(main_fn); PyErr_Print(); Py_FinalizeEx(); return 1; }
        PyList_SET_ITEM(py_argv, i - 1, arg_str);
    }

    PyObject *ret = PyObject_CallOneArg(main_fn, py_argv);
    Py_DECREF(py_argv);
    Py_DECREF(main_fn);

    if (!ret) {
        if (PyErr_ExceptionMatches(PyExc_SystemExit)) {
            PyObject *et = NULL, *ev = NULL, *etb = NULL;
            PyErr_Fetch(&et, &ev, &etb);
            PyErr_NormalizeException(&et, &ev, &etb);
            if (ev) {
                PyObject *code_obj = PyObject_GetAttrString(ev, "code");
                if (code_obj) {
                    if (PyLong_Check(code_obj)) {
                        exit_code = (int)PyLong_AsLong(code_obj);
                    } else if (code_obj == Py_None) {
                        exit_code = 0;
                    } else {
                        PyObject *msg_str = PyObject_Str(code_obj);
                        if (msg_str) {
                            const char *msg_utf8 = PyUnicode_AsUTF8(msg_str);
                            if (msg_utf8) fprintf(stderr, "%s\n", msg_utf8);
                            Py_DECREF(msg_str);
                        } else {
                            PyErr_Clear();
                        }
                        exit_code = 1;
                    }
                    Py_DECREF(code_obj);
                } else {
                    PyErr_Clear();
                    exit_code = 1;
                }
            }
            Py_XDECREF(et); Py_XDECREF(ev); Py_XDECREF(etb);
        } else {
            PyErr_Print();
            exit_code = 1;
        }
    } else {
        if (PyLong_Check(ret)) exit_code = (int)PyLong_AsLong(ret);
        Py_DECREF(ret);
    }

    if (Py_FinalizeEx() < 0) return 120;
    return exit_code;
}
'''


def build_native_launcher(bundle_dir: Path) -> Path:
    include_dir = sysconfig.get_config_var("INCLUDEPY")
    lib_dir = sysconfig.get_config_var("LIBDIR")
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    libs = shlex.split(sysconfig.get_config_var("LIBS") or "")
    syslibs = shlex.split(sysconfig.get_config_var("SYSLIBS") or "")
    python_home = sys.base_prefix
    site_packages = sysconfig.get_path("platlib") or sysconfig.get_path("purelib")

    if not include_dir or not lib_dir or not site_packages:
        raise RuntimeError("Incomplete Python sysconfig for embedding libpython.")

    bin_path = bundle_dir / "torad-tpu-serve"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="torad_tpu_launcher_") as td:
        c_path = Path(td) / "launcher.c"
        c_path.write_text(_LAUNCHER_C_TEMPLATE, encoding="utf-8")

        cmd = [
            "gcc",
            "-O2",
            f"-I{include_dir}",
            f'-DDEFAULT_PYTHON_HOME="{python_home}"',
            f'-DDEFAULT_SITE_PACKAGES="{site_packages}"',
            f'-DDEFAULT_V5P_LIBTPU_INIT_ARGS="{DEFAULT_V5P_LIBTPU_INIT_ARGS}"',
            str(c_path),
            f"-L{lib_dir}",
            f"-lpython{py_ver}",
            "-Wl,-rpath,$ORIGIN/lib",
            f"-Wl,-rpath,{lib_dir}",
            *libs,
            *syslibs,
            "-o",
            str(bin_path),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run(["strip", str(bin_path)], check=True)

    ldlibrary = sysconfig.get_config_var("LDLIBRARY") or f"libpython{py_ver}.so.1.0"
    instsoname = sysconfig.get_config_var("INSTSONAME") or f"libpython{py_ver}.so.1.0"
    libpl = sysconfig.get_config_var("LIBPL")
    multiarch = sysconfig.get_config_var("MULTIARCH")
    search_dirs = [Path(lib_dir)]
    if multiarch:
        search_dirs.append(Path(lib_dir) / multiarch)
        search_dirs.append(Path("/usr/lib") / multiarch)
    if libpl:
        search_dirs.append(Path(libpl))
    copied_libpython = False
    for sdir in dict.fromkeys(search_dirs):
        for cand_name in dict.fromkeys((f"libpython{py_ver}.so.1.0", instsoname, ldlibrary)):
            src_lib = sdir / cand_name
            if src_lib.is_file():
                dst_lib_dir = bundle_dir / "lib"
                dst_lib_dir.mkdir(parents=True, exist_ok=True)
                target_name = instsoname if instsoname.endswith((".so", ".so.1.0")) else src_lib.name
                dst_lib = dst_lib_dir / target_name
                dst_lib.write_bytes(src_lib.read_bytes())
                os.chmod(dst_lib, 0o755)
                copied_libpython = True
                break
        if copied_libpython:
            break
    if not copied_libpython:
        raise RuntimeError(f"Failed to locate shared libpython{py_ver} in {search_dirs}")

    os.chmod(bin_path, 0o755)
    return bin_path


# ---------------------------------------------------------------------------
# 4. Verification, Tarball, SHA256SUMS & Cloudflare R2 Manifest
# ---------------------------------------------------------------------------
# Cloud TPU v5p VM base images run Ubuntu 22.04.2 LTS (glibc 2.35).
MAX_TPU_VM_GLIBC_VERSION: tuple[int, int] = (2, 35)
_GLIBC_VER_RE = re.compile(rb"GLIBC_(\d+)\.(\d+)(?:\.(\d+))?\x00")
_MANYLINUX_TAG_RE = re.compile(r"manylinux_(\d+)_(\d+)_x86_64")


def _verify_elf64_x86_64(path: Path) -> None:
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"\x7fELF" or raw[4] != 2 or int.from_bytes(raw[18:20], "little") != 62:
        raise RuntimeError(f"Expected 64-bit x86_64 ELF binary: {path}")
    _verify_elf_max_glibc(raw, str(path))


def _verify_elf_max_glibc(
    raw: bytes,
    label: str,
    max_glibc: tuple[int, int] = MAX_TPU_VM_GLIBC_VERSION,
) -> None:
    versions = sorted({(int(maj), int(mn)) for maj, mn, _ in _GLIBC_VER_RE.findall(raw)})
    if not versions:
        return
    highest = versions[-1]
    if highest > max_glibc:
        raise RuntimeError(
            f"GLIBC compatibility check FAILED for {label}: requires GLIBC_{highest[0]}.{highest[1]}, "
            f"exceeding Cloud TPU VM Ubuntu 22.04 limit GLIBC_{max_glibc[0]}.{max_glibc[1]}. "
            "Build using portable CPython (`uv python install 3.12`) or inside an Ubuntu 22.04 environment."
        )


def _verify_source_free_bundle(bundle_dir: Path) -> None:
    for ext in ("*.py", "*.c", "*.pyc"):
        bad = sorted(bundle_dir.rglob(ext))
        if bad:
            raise RuntimeError(f"Source-free check FAILED: found {ext} in bundle: {bad}")
    _verify_elf64_x86_64(bundle_dir / "torad-tpu-serve")
    libpython_files = sorted((bundle_dir / "lib").glob("libpython*.so*")) if (bundle_dir / "lib").is_dir() else []
    if not libpython_files:
        raise RuntimeError(f"Missing bundled libpython shared library under {bundle_dir / 'lib'}")
    for lp in libpython_files:
        _verify_elf64_x86_64(lp)
    so_files = sorted(bundle_dir.rglob("*.so"))
    if not so_files:
        raise RuntimeError(f"No compiled .so modules found under {bundle_dir}")
    for so_f in so_files:
        _verify_elf64_x86_64(so_f)
    wheels_dir = bundle_dir / "wheels"
    if wheels_dir.is_dir():
        for whl in sorted(wheels_dir.glob("*.whl")):
            with zipfile.ZipFile(whl, "r") as zf:
                for zn in zf.namelist():
                    if zn.endswith(".so") or ".so." in zn:
                        wraw = zf.read(zn)
                        if wraw[:4] == b"\x7fELF":
                            _verify_elf_max_glibc(wraw, f"{whl.name}:{zn}")


def pack_tarball_and_checksums(bundle_dir: Path, out_dir: Path) -> tuple[Path, str, Path]:
    tar_path = out_dir / "torad-tpu-serve-linux-x86_64.tar.gz"
    with tar_path.open("wb") as raw_out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz_out:
            with tarfile.open(mode="w", fileobj=gz_out) as tf:
                for item in sorted(bundle_dir.rglob("*")):
                    arcname = Path(bundle_dir.name) / item.relative_to(bundle_dir)
                    info = tf.gettarinfo(str(item), arcname=str(arcname))
                    info.uid = 0
                    info.gid = 0
                    info.uname = "root"
                    info.gname = "root"
                    info.mtime = 0
                    if item.is_dir():
                        info.mode = stat.S_IFDIR | 0o755
                        tf.addfile(info)
                    elif item.is_file():
                        if item == bundle_dir / "torad-tpu-serve" or item.suffix == ".so" or ".so." in item.name:
                            info.mode = stat.S_IFREG | 0o755
                        else:
                            info.mode = stat.S_IFREG | 0o644
                        with item.open("rb") as f:
                            tf.addfile(info, f)
                    else:
                        tf.addfile(info)

    tar_sha = _sha256_file(tar_path)
    bin_sha = _sha256_file(bundle_dir / "torad-tpu-serve")
    sums_path = out_dir / "SHA256SUMS"
    sums_path.write_text(
        f"{tar_sha}  {tar_path.name}\n{bin_sha}  {bundle_dir.name}/torad-tpu-serve\n",
        encoding="utf-8",
    )
    return tar_path, tar_sha, sums_path


def _download_pypi_linux_x86_64_wheel(pkg_name: str, wheels_dir: Path, py_nodot: str) -> Path | None:
    """Fallback direct PyPI JSON resolver for `manylinux*x86_64` wheels when `pip` is absent in `uv` venvs."""
    api_url = f"https://pypi.org/pypi/{pkg_name}/json"
    req = urllib.request.Request(api_url, headers={"User-Agent": "torad-tpu-build/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    urls = meta.get("urls") or []
    best: dict[str, Any] | None = None
    for entry in urls:
        if entry.get("packagetype") != "bdist_wheel" or entry.get("yanked"):
            continue
        fn = str(entry.get("filename", ""))
        if "manylinux" not in fn or "x86_64" not in fn:
            continue
        ml_tags = [(int(a), int(b)) for a, b in _MANYLINUX_TAG_RE.findall(fn)]
        if ml_tags and min(ml_tags) > MAX_TPU_VM_GLIBC_VERSION:
            continue
        if f"cp{py_nodot}-" in fn or "abi3-" in fn or "py3-none-" in fn:
            best = entry
            break
    if best is None:
        return None
    dst = wheels_dir / str(best["filename"])
    wreq = urllib.request.Request(str(best["url"]), headers={"User-Agent": "torad-tpu-build/1.0"})
    with urllib.request.urlopen(wreq, timeout=60) as wresp:
        data = wresp.read()
    exp_sha = (best.get("digests") or {}).get("sha256")
    if exp_sha and hashlib.sha256(data).hexdigest() != exp_sha:
        raise RuntimeError(f"Wheel SHA-256 mismatch for {dst.name}")
    dst.write_bytes(data)
    return dst


REQUIRED_MULTIMODAL_WHEEL_PACKAGES: tuple[str, ...] = ("Pillow", "pypdfium2")


def _has_linux_x86_64_wheel(wheels_dir: Path, pkg_name: str) -> bool:
    prefix = f"{pkg_name.lower()}-"
    for whl in wheels_dir.glob("*.whl"):
        low = whl.name.lower()
        if not low.startswith(prefix):
            continue
        if ("x86_64" in low or "py3-none-any" in low) and whl.stat().st_size > 0:
            return True
    return False


def bundle_multimodal_wheels(
    bundle_dir: Path,
    *,
    allow_missing_wheels: bool = False,
) -> list[dict[str, Any]]:
    """Bundle Linux x86_64 `Pillow` and `pypdfium2` wheels into `<bundle_dir>/wheels/` for offline Spot VMs."""
    wheels_dir = bundle_dir / "wheels"
    wheels_dir.mkdir(parents=True, exist_ok=True)
    py_nodot = f"{sys.version_info.major}{sys.version_info.minor}"

    prebuilt_dir = os.environ.get("TORAD_PREBUILT_WHEELS_DIR", "").strip()
    if prebuilt_dir and Path(prebuilt_dir).is_dir():
        for whl in sorted(Path(prebuilt_dir).glob("*.whl")):
            shutil.copy2(whl, wheels_dir / whl.name)

    is_linux_x86_64 = platform.system() == "Linux" and platform.machine() == "x86_64"
    if is_linux_x86_64 and any(
        not _has_linux_x86_64_wheel(wheels_dir, pkg) for pkg in REQUIRED_MULTIMODAL_WHEEL_PACKAGES
    ):
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    "--only-binary=:all:",
                    "--no-deps",
                    "--timeout",
                    "5",
                    "--retries",
                    "1",
                    "-d",
                    str(wheels_dir),
                    "Pillow>=10.4",
                    "pypdfium2>=4.30",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception:
            pass

    fetch_errors: dict[str, str] = {}
    for pkg in REQUIRED_MULTIMODAL_WHEEL_PACKAGES:
        if _has_linux_x86_64_wheel(wheels_dir, pkg):
            continue
        try:
            got = _download_pypi_linux_x86_64_wheel(pkg, wheels_dir, py_nodot)
            if got is None:
                fetch_errors[pkg] = f"no matching manylinux x86_64 wheel found for cp{py_nodot}"
        except Exception as exc:
            fetch_errors[pkg] = str(exc)

    missing_pkgs = [
        pkg for pkg in REQUIRED_MULTIMODAL_WHEEL_PACKAGES
        if not _has_linux_x86_64_wheel(wheels_dir, pkg)
    ]
    if missing_pkgs:
        detail = ", ".join(f"{p} ({fetch_errors.get(p, 'missing')})" for p in missing_pkgs)
        if not allow_missing_wheels:
            raise RuntimeError(
                f"Failed to bundle mandatory Linux x86_64 multimodal wheels: {detail}. "
                "Pass --allow-missing-wheels only for offline non-release tests."
            )
        print(
            f"[build_binary] Warning: missing multimodal wheel(s) allowed via allow_missing_wheels=True: {detail}",
            file=sys.stderr,
        )

    info: list[dict[str, Any]] = []
    for whl in sorted(wheels_dir.glob("*.whl")):
        info.append(
            {
                "filename": whl.name,
                "bytes": whl.stat().st_size,
                "sha256": _sha256_file(whl),
            }
        )
    if not info:
        try:
            wheels_dir.rmdir()
        except OSError:
            pass
    return info


def build_bundle(
    out_dir: str | Path,
    *,
    skip_tarball: bool = False,
    jobs: int = 4,
    r2_bucket: str = "rig-packs",
    allow_missing_wheels: bool = False,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    out_path = Path(out_dir).resolve()
    bundle_dir = out_path / "torad-tpu-serve"
    lib_so_dir = bundle_dir / "lib_so"
    out_path.mkdir(parents=True, exist_ok=True)
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    from models.inkling2_small import __version__ as pkg_version

    git_sha = _resolve_build_git_sha(REPO_ROOT)
    t0 = time.perf_counter()
    targets = _collect_module_targets(REPO_ROOT, git_sha=git_sha)
    compiled_sos = compile_cython_modules(targets, lib_so_dir, jobs=jobs, opt_flag="-O3")
    t_cython = time.perf_counter() - t0

    t1 = time.perf_counter()
    launcher_path = build_native_launcher(bundle_dir)
    t_launcher = time.perf_counter() - t1

    bundled_wheels = bundle_multimodal_wheels(bundle_dir, allow_missing_wheels=allow_missing_wheels)

    _verify_source_free_bundle(bundle_dir)

    tar_path: Path | None = None
    tar_sha: str | None = None
    sums_path: Path | None = None
    if not skip_tarball:
        tar_path, tar_sha, sums_path = pack_tarball_and_checksums(bundle_dir, out_path)

    r2_key = "releases/torad-tpu-serve/torad-tpu-serve-linux-x86_64.tar.gz"
    manifest: dict[str, Any] = {
        "version": pkg_version,
        "git_sha": git_sha,
        "bundle_dir": str(bundle_dir),
        "arch": "linux-x86_64",
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "py_files_count": 0,
        "c_files_count": 0,
        "launcher": {
            "path": "torad-tpu-serve",
            "bytes": launcher_path.stat().st_size,
            "sha256": _sha256_file(launcher_path),
            "default_libtpu_init_args": DEFAULT_V5P_LIBTPU_INIT_ARGS,
        },
        "compiled_so_count": len(compiled_sos),
        "compiled_so_total_bytes": sum(v["bytes"] for v in compiled_sos.values()),
        "compiled_so_modules": compiled_sos,
        "bundled_wheels": bundled_wheels,
        "tarball": (
            {
                "path": str(tar_path),
                "bytes": tar_path.stat().st_size,
                "sha256": tar_sha,
                "checksums_file": str(sums_path),
            }
            if tar_path is not None
            else None
        ),
        "r2_deploy": {
            "bucket": r2_bucket,
            "object_key": r2_key,
            "public_url": f"https://packs.torad.ai/{r2_key}",
            "upload_command": (
                f"rclone copyto {tar_path} rig-r2:{r2_bucket}/{r2_key}"
                if tar_path is not None
                else None
            ),
            "start_command": (
                "export VIRTUAL_ENV=~/tpu_venv; "
                "export TORAD_TPU_PYTHON_HOME=\"$(\"$VIRTUAL_ENV/bin/python\" -I -c 'import sys; print(sys.base_prefix)')\"; "
                'LD_LIBRARY_PATH="$TORAD_TPU_PYTHON_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" '
                "./torad-tpu-serve --host 127.0.0.1 --port 8090 "
                "--model https://models.torad.ai/models/inkling2/inkling-2-small/uncensored-71d34fecf8/tpu-v5p-w4a8"
            ),
        },
        "timings_sec": {
            "cython_gcc_strip": round(t_cython, 2),
            "launcher_gcc_strip": round(t_launcher, 2),
            "total": round(time.perf_counter() - t_start, 2),
        },
    }

    manifest_json = json.dumps(manifest, indent=2) + "\n"
    (out_path / "r2_deploy_manifest.json").write_text(manifest_json, encoding="utf-8")
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build source-free Linux x86_64 binary bundle for Inkling 2 Small (torad-tpu-serve)."
    )
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "dist"))
    parser.add_argument("--skip-tarball", action="store_true")
    parser.add_argument("--allow-missing-wheels", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--r2-bucket", default="rig-packs")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = parse_args(argv)
    info = build_bundle(
        ns.out_dir,
        skip_tarball=bool(ns.skip_tarball),
        jobs=int(ns.jobs),
        r2_bucket=str(ns.r2_bucket),
        allow_missing_wheels=bool(ns.allow_missing_wheels),
    )
    print("=== Built source-free Linux x86_64 bundle ===")
    print(f"  Bundle dir:     {info['bundle_dir']}")
    print(f"  .py / .c files: {info['py_files_count']} / {info['c_files_count']}")
    print(f"  Compiled .so:   {info['compiled_so_count']} modules ({info['compiled_so_total_bytes']:,} B)")
    if info["tarball"]:
        print(f"  Tarball:        {info['tarball']['path']} ({info['tarball']['bytes']:,} B, sha256={info['tarball']['sha256']})")
    print(f"  Timings (sec):  {info['timings_sec']}")
    print(f"  Public URL:     {info['r2_deploy']['public_url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
