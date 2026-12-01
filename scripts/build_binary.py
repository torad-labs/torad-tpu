#!/usr/bin/env python3
"""Source-free Linux x86_64 binary packager for Inkling 2 Small (`torad-tpu-serve`).

Produces a 100% source-free deployment bundle under `<out_dir>/torad-tpu-serve/`
(and `<out_dir>/torad-tpu-serve-linux-x86_64.tar.gz` + `SHA256SUMS` ready for Cloudflare R2)
containing **ZERO `.py` and ZERO `.c` files**:

  1. Cython native ELF `.so` compilation (`Cython.Build.cythonize` + `gcc -O3 -shared -fPIC` +
     `strip --strip-unneeded`) of the serving runtime, model spec, KV manager, tokenizer adapter,
     CLI server, and (in full mode) v2 GGUF compressed packer — including compiled
     `__init__.cpython-312-x86_64-linux-gnu.so` package markers so zero `.py` files exist.
  2. Opaque TPU `v5p` Pallas kernel export via `jax.export.export(..., platforms=("tpu",))`
     targeting virtual `v5p:1x1x1` topology -> `.jexp` StableHLO/Mosaic binary blobs under
     `exported_v5p/` (verified via `jax.export.deserialize`) + compiled `.jexp` bridge `.so`s
     so **ZERO Pallas `.py` kernel source** ships in the bundle.
  3. Native stripped ELF launcher `torad-tpu-serve` embedding `libpython3.12` via `PyConfig` +
     `Py_InitializeFromConfig`, isolating `sys.path` to `<exe_dir>/lib_so` + site-packages and
     invoking `models.inkling2_small.serving.server_cli.main(sys.argv[1:])`.
  4. Deterministic `.tar.gz` archive + `SHA256SUMS` + Cloudflare R2 deploy manifest.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Source-free `.jexp` kernel bridge generator (ZERO Pallas source shipped!)
# ---------------------------------------------------------------------------
_KERNELS_INIT_BRIDGE_SRC = '''"""Compiled opaque `.jexp` TPU v5p kernel loader (zero Pallas source)."""

import os
from pathlib import Path

_CACHE = {}


def _resolve_exported_dir():
    env_dir = os.environ.get("TORAD_TPU_EXPORTED_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p
    bundle_dir = os.environ.get("TORAD_TPU_BUNDLE_DIR")
    if bundle_dir:
        p = Path(bundle_dir) / "exported_v5p"
        if p.is_dir():
            return p
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "exported_v5p"
        if cand.is_dir():
            return cand
    return None


def make_exported_kernel(kernel_name):
    def _invoke(*args, **kwargs):
        from jax import export as jexport

        exp = _CACHE.get(kernel_name)
        if exp is None:
            exp_dir = _resolve_exported_dir()
            if exp_dir is None:
                raise RuntimeError(
                    f"Exported TPU v5p kernel directory not found for {kernel_name!r}; "
                    "pass --exported-dir or keep exported_v5p/ alongside torad-tpu-serve."
                )
            blob_path = exp_dir / f"{kernel_name}.jexp"
            if not blob_path.is_file():
                raise FileNotFoundError(f"Missing exported TPU v5p blob: {blob_path}")
            exp = jexport.deserialize(blob_path.read_bytes())
            _CACHE[kernel_name] = exp
        return exp.call(*args)

    _invoke.__name__ = kernel_name
    _invoke.__qualname__ = kernel_name
    _invoke.exported_kernel_name = kernel_name
    return _invoke
'''

_KERNEL_BRIDGE_SPECS: dict[str, list[tuple[str, str]]] = {
    "models.inkling2_small.kernels.compressed_weights": [
        ("dense_int8_linear_pallas", "dense_int8_linear"),
        ("moe_4bit_down_g32_pallas", "moe_4bit_down_g32"),
    ],
    "models.inkling2_small.kernels.moe_3bit_gate_up_situ": [
        ("moe_3bit_gate_up_situ_pallas", "moe_3bit_gate_up_situ"),
    ],
    "models.inkling2_small.kernels.block_attn_res": [
        ("block_attn_res_pallas", "block_attn_res"),
    ],
    "models.inkling2_small.kernels.layer_sconv": [
        ("layer_sconv_decode_pallas", "layer_sconv"),
    ],
    "models.inkling2_small.kernels.chunked_prefill_int8_attention": [
        ("rel_chunked_prefill_int8_pallas", "rel_chunked_prefill_int8"),
    ],
    "models.inkling2_small.kernels.kv_fwht_int4_attention": [
        ("adaptive_near_int8_far_fwht_int4_decode_pallas", "adaptive_near_int8_far_fwht_int4_decode"),
    ],
    "models.inkling2_small.kernels.shared_prefix_int8_attention": [
        ("shared_prefix_paged_decode_int8_pallas", "shared_prefix_paged_decode_int8"),
    ],
    "models.inkling2_small.kernels.splitk_int8_attention": [
        ("global_splitk_paged_decode_int8_pallas", "global_splitk_paged_decode_int8"),
        ("rel_paged_near_ring_decode_int8_pallas", "rel_paged_near_ring_decode_int8"),
    ],
}


def _render_kernel_bridge_module(symbols: Sequence[tuple[str, str]]) -> str:
    lines = [
        '"""Source-free compiled `.jexp` TPU v5p kernel binding."""',
        "from models.inkling2_small.kernels import make_exported_kernel",
        "",
    ]
    all_names = []
    for fn_name, blob_name in symbols:
        lines.append(f"{fn_name} = make_exported_kernel({blob_name!r})")
        all_names.append(fn_name)
    lines.append(f"__all__ = {all_names!r}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Cython module compilation -> stripped native ELF `.so`
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModuleTarget:
    dotted_name: str      # e.g. "models.inkling2_small.serving.server_cli"
    rel_out_path: str     # e.g. "models/inkling2_small/serving/server_cli" (without EXT_SUFFIX)
    source_path: Path | None = None
    generated_source: str | None = None


def _collect_module_targets(repo_root: Path, *, quick: bool) -> list[ModuleTarget]:
    """Build the ordered list of modules to compile into stripped `.so` shared objects."""
    targets: list[ModuleTarget] = [
        # Compiled package `__init__` markers (ZERO `.py` files anywhere in bundle!)
        ModuleTarget("models.__init__", "models/__init__", generated_source='"""Compiled package."""\n'),
        ModuleTarget(
            "models.inkling2_small.__init__",
            "models/inkling2_small/__init__",
            source_path=repo_root / "models/inkling2_small/__init__.py",
        ),
        ModuleTarget(
            "models.inkling2_small.ref.__init__",
            "models/inkling2_small/ref/__init__",
            source_path=repo_root / "models/inkling2_small/ref/__init__.py",
        ),
        ModuleTarget(
            "models.inkling2_small.serving.__init__",
            "models/inkling2_small/serving/__init__",
            source_path=repo_root / "models/inkling2_small/serving/__init__.py",
        ),
        ModuleTarget(
            "models.inkling2_small.kernels.__init__",
            "models/inkling2_small/kernels/__init__",
            generated_source=_KERNELS_INIT_BRIDGE_SRC,
        ),
        # Core spec + minimal ref constants used by kv_session_manager
        ModuleTarget(
            "models.inkling2_small.spec",
            "models/inkling2_small/spec",
            source_path=repo_root / "models/inkling2_small/spec.py",
        ),
        ModuleTarget(
            "models.inkling2_small.ref.rel_paged_attention",
            "models/inkling2_small/ref/rel_paged_attention",
            source_path=repo_root / "models/inkling2_small/ref/rel_paged_attention.py",
        ),
        ModuleTarget(
            "models.inkling2_small.ref.kv_int8_attention",
            "models/inkling2_small/ref/kv_int8_attention",
            source_path=repo_root / "models/inkling2_small/ref/kv_int8_attention.py",
        ),
        ModuleTarget(
            "models.inkling2_small.ref.far_and_prefill_attention",
            "models/inkling2_small/ref/far_and_prefill_attention",
            source_path=repo_root / "models/inkling2_small/ref/far_and_prefill_attention.py",
        ),
        ModuleTarget(
            "models.inkling2_small.ref.splitk_far_attention",
            "models/inkling2_small/ref/splitk_far_attention",
            source_path=repo_root / "models/inkling2_small/ref/splitk_far_attention.py",
        ),
        ModuleTarget(
            "models.inkling2_small.ref.kv_fwht_int4_attention",
            "models/inkling2_small/ref/kv_fwht_int4_attention",
            source_path=repo_root / "models/inkling2_small/ref/kv_fwht_int4_attention.py",
        ),
        # Serving runtime modules
        ModuleTarget(
            "models.inkling2_small.serving.kv_session_manager",
            "models/inkling2_small/serving/kv_session_manager",
            source_path=repo_root / "models/inkling2_small/serving/kv_session_manager.py",
        ),
        ModuleTarget(
            "models.inkling2_small.serving.prefix_bundle",
            "models/inkling2_small/serving/prefix_bundle",
            source_path=repo_root / "models/inkling2_small/serving/prefix_bundle.py",
        ),
        ModuleTarget(
            "models.inkling2_small.serving.async_bucketer",
            "models/inkling2_small/serving/async_bucketer",
            source_path=repo_root / "models/inkling2_small/serving/async_bucketer.py",
        ),
        ModuleTarget(
            "models.inkling2_small.serving.tokenizer_adapter",
            "models/inkling2_small/serving/tokenizer_adapter",
            source_path=repo_root / "models/inkling2_small/serving/tokenizer_adapter.py",
        ),
        ModuleTarget(
            "models.inkling2_small.serving.engine",
            "models/inkling2_small/serving/engine",
            source_path=repo_root / "models/inkling2_small/serving/engine.py",
        ),
        # Direct-GGUF v3 4-chip TPU v5p-8 runtime (W4A8 MoE + BlockSpec 291K + Tuned DSpark)
        ModuleTarget(
            "models.inkling2_small.kernels.moe_w4a8_int4",
            "models/inkling2_small/kernels/moe_w4a8_int4",
            source_path=repo_root / "models/inkling2_small/kernels/moe_w4a8_int4.py",
        ),
        ModuleTarget(
            "models.inkling2_small.kernels.blockspec_paged_attention",
            "models/inkling2_small/kernels/blockspec_paged_attention",
            source_path=repo_root / "models/inkling2_small/kernels/blockspec_paged_attention.py",
        ),
        ModuleTarget(
            "models.inkling2_small.packer.__init__",
            "models/inkling2_small/packer/__init__",
            generated_source='"""Compiled packer package."""\n' if quick else None,
            source_path=None if quick else (repo_root / "models/inkling2_small/packer/__init__.py"),
        ),
        ModuleTarget(
            "models.inkling2_small.packer.ggml_dequant",
            "models/inkling2_small/packer/ggml_dequant",
            source_path=repo_root / "models/inkling2_small/packer/ggml_dequant.py",
        ),
        ModuleTarget(
            "models.inkling2_small.packer.r2_stream_v3_loader",
            "models/inkling2_small/packer/r2_stream_v3_loader",
            source_path=repo_root / "models/inkling2_small/packer/r2_stream_v3_loader.py",
        ),
        ModuleTarget(
            "models.inkling2_small.serving.inkling2_chat_format",
            "models/inkling2_small/serving/inkling2_chat_format",
            source_path=repo_root / "models/inkling2_small/serving/inkling2_chat_format.py",
        ),
        ModuleTarget(
            "models.inkling2_small.serving.v3_prefix_cache",
            "models/inkling2_small/serving/v3_prefix_cache",
            source_path=repo_root / "models/inkling2_small/serving/v3_prefix_cache.py",
        ),
        ModuleTarget(
            "models.inkling2_small.serving.live_tpu_v3_runner",
            "models/inkling2_small/serving/live_tpu_v3_runner",
            source_path=repo_root / "models/inkling2_small/serving/live_tpu_v3_runner.py",
        ),
        ModuleTarget(
            "models.inkling2_small.serving.v3_http_app",
            "models/inkling2_small/serving/v3_http_app",
            source_path=repo_root / "models/inkling2_small/serving/v3_http_app.py",
        ),
        ModuleTarget(
            "models.inkling2_small.serving.server_cli",
            "models/inkling2_small/serving/server_cli",
            source_path=repo_root / "models/inkling2_small/serving/server_cli.py",
        ),
    ]

    # Conditionally include tuned lookup table & live v3 fused/ICI/scheduler modules when present
    optional_v3_targets = (
        (
            "models.inkling2_small.kernels.tuned_block_sizes",
            "models/inkling2_small/kernels/tuned_block_sizes",
            repo_root / "models/inkling2_small/kernels/tuned_block_sizes.py",
        ),
        (
            "models.inkling2_small.kernels.v3_fused_ops",
            "models/inkling2_small/kernels/v3_fused_ops",
            repo_root / "models/inkling2_small/kernels/v3_fused_ops.py",
        ),
        (
            "models.inkling2_small.serving.v3_prefill_and_ici",
            "models/inkling2_small/serving/v3_prefill_and_ici",
            repo_root / "models/inkling2_small/serving/v3_prefill_and_ici.py",
        ),
        (
            "models.inkling2_small.serving.v3_async_scheduler",
            "models/inkling2_small/serving/v3_async_scheduler",
            repo_root / "models/inkling2_small/serving/v3_async_scheduler.py",
        ),
        (
            "models.inkling2_small.kernels.v3_inplace_kv_and_router",
            "models/inkling2_small/kernels/v3_inplace_kv_and_router",
            repo_root / "models/inkling2_small/kernels/v3_inplace_kv_and_router.py",
        ),
        (
            "models.inkling2_small.serving.v3_adaptive_spec_and_wire",
            "models/inkling2_small/serving/v3_adaptive_spec_and_wire",
            repo_root / "models/inkling2_small/serving/v3_adaptive_spec_and_wire.py",
        ),
        (
            "models.inkling2_small.kernels.v3_fwht_kv_and_mixed_step",
            "models/inkling2_small/kernels/v3_fwht_kv_and_mixed_step",
            repo_root / "models/inkling2_small/kernels/v3_fwht_kv_and_mixed_step.py",
        ),
        (
            "models.inkling2_small.kernels.v3_sparsecore_moe",
            "models/inkling2_small/kernels/v3_sparsecore_moe",
            repo_root / "models/inkling2_small/kernels/v3_sparsecore_moe.py",
        ),
        (
            "models.inkling2_small.serving.v3_scan_pipeline_and_async_snap",
            "models/inkling2_small/serving/v3_scan_pipeline_and_async_snap",
            repo_root / "models/inkling2_small/serving/v3_scan_pipeline_and_async_snap.py",
        ),
        (
            "models.inkling2_small.kernels.v3_ici_collective_overlap",
            "models/inkling2_small/kernels/v3_ici_collective_overlap",
            repo_root / "models/inkling2_small/kernels/v3_ici_collective_overlap.py",
        ),
        (
            "models.inkling2_small.kernels.v3_flash_swa_and_prefill",
            "models/inkling2_small/kernels/v3_flash_swa_and_prefill",
            repo_root / "models/inkling2_small/kernels/v3_flash_swa_and_prefill.py",
        ),
        (
            "models.inkling2_small.serving.v3_long_context_admission",
            "models/inkling2_small/serving/v3_long_context_admission",
            repo_root / "models/inkling2_small/serving/v3_long_context_admission.py",
        ),
        (
            "models.inkling2_small.serving.v3_session_parking",
            "models/inkling2_small/serving/v3_session_parking",
            repo_root / "models/inkling2_small/serving/v3_session_parking.py",
        ),
        (
            "models.inkling2_small.serving.v3_tiered_kv_manager",
            "models/inkling2_small/serving/v3_tiered_kv_manager",
            repo_root / "models/inkling2_small/serving/v3_tiered_kv_manager.py",
        ),
        (
            "models.inkling2_small.serving.v3_fair_batch_prefill",
            "models/inkling2_small/serving/v3_fair_batch_prefill",
            repo_root / "models/inkling2_small/serving/v3_fair_batch_prefill.py",
        ),
        (
            "models.inkling2_small.kernels.v3_quest_sparse_kv",
            "models/inkling2_small/kernels/v3_quest_sparse_kv",
            repo_root / "models/inkling2_small/kernels/v3_quest_sparse_kv.py",
        ),
    )
    for dotted, rel_out, src_p in optional_v3_targets:
        if src_p.is_file():
            targets.append(ModuleTarget(dotted, rel_out, source_path=src_p))

    # Source-free `.jexp` kernel bridge modules (no Pallas `.py` source!)
    for mod_name, symbols in _KERNEL_BRIDGE_SPECS.items():
        rel_out = mod_name.replace(".", "/")
        targets.append(
            ModuleTarget(
                dotted_name=mod_name,
                rel_out_path=rel_out,
                generated_source=_render_kernel_bridge_module(symbols),
            )
        )

    if not quick:
        # Full release bundle also includes compiled v2 GGUF compressed packer & its deps
        extra_paths = [
            ("harness.__init__", "harness/__init__", repo_root / "harness/__init__.py"),
            ("harness.roofline", "harness/roofline", repo_root / "harness/roofline.py"),
            ("harness.local_check", "harness/local_check", repo_root / "harness/local_check.py"),
            (
                "models.inkling2_small.ref.compressed_weights",
                "models/inkling2_small/ref/compressed_weights",
                repo_root / "models/inkling2_small/ref/compressed_weights.py",
            ),
            (
                "models.inkling2_small.ref.moe_3bit_gate_up_situ",
                "models/inkling2_small/ref/moe_3bit_gate_up_situ",
                repo_root / "models/inkling2_small/ref/moe_3bit_gate_up_situ.py",
            ),
            (
                "models.inkling2_small.ref.moe_4bit_down",
                "models/inkling2_small/ref/moe_4bit_down",
                repo_root / "models/inkling2_small/ref/moe_4bit_down.py",
            ),
            (
                "models.inkling2_small.packer.gguf_to_tpu_v5p",
                "models/inkling2_small/packer/gguf_to_tpu_v5p",
                repo_root / "models/inkling2_small/packer/gguf_to_tpu_v5p.py",
            ),
            (
                "models.inkling2_small.packer.v2_compressed_packer",
                "models/inkling2_small/packer/v2_compressed_packer",
                repo_root / "models/inkling2_small/packer/v2_compressed_packer.py",
            ),
        ]
        for dotted, rel_out, src_p in extra_paths:
            targets.append(ModuleTarget(dotted, rel_out, source_path=src_p))

    return targets


def _compile_one_c_to_so(
    c_file: str,
    so_path: Path,
    include_dir: str,
    opt_flag: str,
) -> tuple[str, int]:
    """Compile one Cython-generated `.c` file into a stripped ELF `.so`."""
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
    jobs: int = 2,
    opt_flag: str = "-O3",
) -> dict[str, dict[str, Any]]:
    """Cythonize + gcc-compile + strip all targets into `lib_so_dir` using temp staging."""
    from Cython.Build import cythonize
    from Cython.Compiler import Options as cython_options
    from setuptools import Extension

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

        ext_specs: list[Extension] = []
        so_outputs: dict[str, Path] = {}

        for tgt in targets:
            # Stage a copy of every source inside temp dir so repo is never dirtied with .c files
            staged_py = src_stage / (tgt.rel_out_path + ".py")
            staged_py.parent.mkdir(parents=True, exist_ok=True)
            if tgt.generated_source is not None:
                staged_py.write_text(tgt.generated_source, encoding="utf-8")
            else:
                assert tgt.source_path is not None
                if not tgt.source_path.is_file():
                    raise FileNotFoundError(f"Missing Python module source: {tgt.source_path}")
                staged_py.write_bytes(tgt.source_path.read_bytes())

            ext_specs.append(Extension(tgt.dotted_name, [str(staged_py)]))
            so_outputs[tgt.dotted_name] = lib_so_dir / (tgt.rel_out_path + ext_suffix)

        # Keep Cython single-process (fast < 2s) and bound gcc concurrency to `jobs` (1..2)
        cythonized = cythonize(
            ext_specs,
            compiler_directives={
                "language_level": "3",
                "annotation_typing": False,
                "binding": True,
                "embedsignature": False,
            },
            build_dir=str(c_build_dir),
            nthreads=1,
            quiet=True,
        )

        # Compile generated C files to stripped ELF .so (caller controls concurrency via --jobs)
        max_workers = max(1, min(int(jobs), os.cpu_count() or 2))
        tasks = [
            (ext_obj.name, ext_obj.sources[0], so_outputs[ext_obj.name])
            for ext_obj in cythonized
        ]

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
                    pool.submit(_compile_one_c_to_so, c_src, so_out, include_dir, opt_flag): (
                        name,
                        so_out,
                    )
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
# 3. Opaque TPU `v5p` Kernel Export (`jax.export`) -> `.jexp` binaries
# ---------------------------------------------------------------------------
def export_v5p_pallas_kernels(
    exported_dir: Path,
    *,
    quick: bool = False,
) -> dict[str, Any]:
    """Export key Pallas TPU `v5p` kernels to opaque binary `.jexp` files via `jax.export`."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import export as jexport
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from models.inkling2_small.kernels.block_attn_res import block_attn_res_pallas
    from models.inkling2_small.kernels.compressed_weights import (
        dense_int8_linear_pallas,
        moe_4bit_down_g32_pallas,
    )
    from models.inkling2_small.kernels.layer_sconv import layer_sconv_decode_pallas
    from models.inkling2_small.kernels.moe_3bit_gate_up_situ import (
        moe_3bit_gate_up_situ_pallas,
    )

    exported_dir.mkdir(parents=True, exist_ok=True)

    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="v5p:1x1x1",
        chips_per_host_bounds=(1, 1, 1),
        num_slices=1,
    )
    mesh = Mesh(np.asarray(topo.devices[:1]), ("d",))
    hbm_sharding = NamedSharding(mesh, P())
    disabled_checks = (jexport.DisabledSafetyCheck.custom_call("tpu_custom_call"),)

    # Exact Inkling 2 Small TP=4 / EP=4 per-chip TPU v5p kernel specs
    all_specs: list[tuple[str, Callable[..., Any], tuple[jax.ShapeDtypeStruct, ...]]] = [
        (
            "dense_int8_linear",
            lambda x, w_i8, scales: dense_int8_linear_pallas(
                x, w_i8, scales, bm=16, bn=256, bk=512
            ),
            (
                jax.ShapeDtypeStruct((16, 4608), jnp.bfloat16),
                jax.ShapeDtypeStruct((4608, 1536), jnp.int8),
                jax.ShapeDtypeStruct((1536,), jnp.float32),
            ),
        ),
        (
            "moe_3bit_gate_up_situ",
            lambda x, g_lo2, g_hi1, g_sc, u_lo2, u_hi1, u_sc, eids: moe_3bit_gate_up_situ_pallas(
                x, g_lo2, g_hi1, g_sc, u_lo2, u_hi1, u_sc, eids, bn=256
            ),
            (
                jax.ShapeDtypeStruct((8, 16, 4608), jnp.bfloat16),
                jax.ShapeDtypeStruct((96, 9, 32, 2304), jnp.uint32),
                jax.ShapeDtypeStruct((96, 9, 16, 2304), jnp.uint32),
                jax.ShapeDtypeStruct((96, 9, 16, 2304), jnp.bfloat16),
                jax.ShapeDtypeStruct((96, 9, 32, 2304), jnp.uint32),
                jax.ShapeDtypeStruct((96, 9, 16, 2304), jnp.uint32),
                jax.ShapeDtypeStruct((96, 9, 16, 2304), jnp.bfloat16),
                jax.ShapeDtypeStruct((8,), jnp.int32),
            ),
        ),
        (
            "moe_4bit_down_g32",
            lambda x, q4, sc_u32, eids, rw: moe_4bit_down_g32_pallas(
                x, q4, sc_u32, eids, rw, bn=256
            ),
            (
                jax.ShapeDtypeStruct((8, 16, 2304), jnp.bfloat16),
                jax.ShapeDtypeStruct((96, 9, 32, 4608), jnp.uint32),
                jax.ShapeDtypeStruct((96, 9, 8, 2304), jnp.uint32),
                jax.ShapeDtypeStruct((8,), jnp.int32),
                jax.ShapeDtypeStruct((8, 16), jnp.float32),
            ),
        ),
        (
            "block_attn_res",
            lambda stack, last, q, norm_w: block_attn_res_pallas(
                stack, last, q, norm_w=norm_w, bt=16
            ),
            (
                jax.ShapeDtypeStruct((8, 16, 4608), jnp.bfloat16),
                jax.ShapeDtypeStruct((16, 4608), jnp.bfloat16),
                jax.ShapeDtypeStruct((4608,), jnp.float32),
                jax.ShapeDtypeStruct((4608,), jnp.float32),
            ),
        ),
        (
            "layer_sconv",
            lambda x, state, w, pos, res: layer_sconv_decode_pallas(
                x, state, w, pos, residual=res, bb=16
            ),
            (
                jax.ShapeDtypeStruct((16, 4608), jnp.bfloat16),
                jax.ShapeDtypeStruct((3, 16, 4608), jnp.bfloat16),
                jax.ShapeDtypeStruct((4, 4608), jnp.float32),
                jax.ShapeDtypeStruct((16,), jnp.int32),
                jax.ShapeDtypeStruct((16, 4608), jnp.bfloat16),
            ),
        ),
    ]

    selected = all_specs[:2] if quick else all_specs
    kernels_meta: dict[str, Any] = {}

    for name, fn, input_shapes in selected:
        in_sh = tuple(hbm_sharding for _ in input_shapes)
        jfn = jax.jit(fn, in_shardings=in_sh, out_shardings=hbm_sharding)
        with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
            exported = jexport.export(
                jfn,
                platforms=("tpu",),
                disabled_checks=disabled_checks,
            )(*input_shapes)

        blob = exported.serialize()
        # Verify opaque binary round-trip deserialization immediately
        roundtrip = jexport.deserialize(blob)
        if tuple(roundtrip.platforms) != ("tpu",):
            raise RuntimeError(
                f"Exported kernel {name!r} platforms={roundtrip.platforms} != ('tpu',)"
            )

        out_path = exported_dir / f"{name}.jexp"
        out_path.write_bytes(blob)
        kernels_meta[name] = {
            "file": out_path.name,
            "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "platforms": list(roundtrip.platforms),
            "in_shapes": [f"{s.dtype}{list(s.shape)}" for s in input_shapes],
            "out_shapes": [f"{a.dtype}{list(a.shape)}" for a in roundtrip.out_avals],
        }

    manifest = {
        "target": "v5p",
        "topology": "v5p:1x1x1",
        "device_kind": str(topo.devices[0].device_kind),
        "jax_version": str(jax.__version__),
        "kernels": kernels_meta,
    }
    (exported_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------------
# 4. Native Stripped ELF Launcher (`torad-tpu-serve`)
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

/* Resolve base Python home from VIRTUAL_ENV/pyvenv.cfg ("home = .../bin" -> parent). */
static int resolve_pyhome_from_venv(const char *venv, char *out, size_t out_sz) {
    if (!venv || venv[0] == '\0') {
        return 0;
    }
    char cfg_path[PATH_MAX];
    snprintf(cfg_path, sizeof(cfg_path), "%s/pyvenv.cfg", venv);
    FILE *fp = fopen(cfg_path, "r");
    if (!fp) {
        return 0;
    }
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
        /* Strip trailing "/bin" or "/bin/" to yield Python prefix */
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
    if (!val || val[0] == '\0') {
        return 0;
    }
    if (strcmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
        strcasecmp(val, "no") == 0 || strcasecmp(val, "off") == 0) {
        return 0;
    }
    return 1;
}

static int append_sys_path(PyObject *sys_path, const char *path_utf8, int prepend) {
    if (!path_utf8 || path_utf8[0] == '\0') {
        return 0;
    }
    PyObject *p = PyUnicode_DecodeFSDefault(path_utf8);
    if (!p) {
        return -1;
    }
    int rc = prepend ? PyList_Insert(sys_path, 0, p) : PyList_Append(sys_path, p);
    Py_DECREF(p);
    return rc;
}

int main(int argc, char **argv) {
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

    char exported_dir[PATH_MAX];
    snprintf(exported_dir, sizeof(exported_dir), "%s/exported_v5p", exe_dir);

    setenv("TORAD_TPU_BUNDLE_DIR", exe_dir, 1);
    if (!getenv("TORAD_TPU_EXPORTED_DIR") && access(exported_dir, R_OK | X_OK) == 0) {
        setenv("TORAD_TPU_EXPORTED_DIR", exported_dir, 0);
    }

    /* Bake production 4-chip TPU v5p-8 XLA flags before Python/libtpu init unless
       user supplied LIBTPU_INIT_ARGS (overwrite=0) or opted out via env var. */
    if (!is_truthy_env("TORAD_TPU_DISABLE_DEFAULT_XLA_FLAGS")) {
        setenv("LIBTPU_INIT_ARGS", DEFAULT_V5P_LIBTPU_INIT_ARGS, 0);
    }

    PyConfig config;
    PyConfig_InitIsolatedConfig(&config);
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
    if (PyStatus_Exception(status)) {
        PyConfig_Clear(&config);
        Py_ExitStatusException(status);
    }

    status = PyConfig_SetBytesString(&config, &config.program_name, exe_buf);
    if (PyStatus_Exception(status)) {
        PyConfig_Clear(&config);
        Py_ExitStatusException(status);
    }

    status = PyConfig_SetBytesArgv(&config, argc, argv);
    if (PyStatus_Exception(status)) {
        PyConfig_Clear(&config);
        Py_ExitStatusException(status);
    }

    status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) {
        Py_ExitStatusException(status);
    }

    int exit_code = 0;
    PyObject *sys_path = PySys_GetObject("path"); /* borrowed */
    if (!sys_path) {
        fprintf(stderr, "torad-tpu-serve: failed to obtain sys.path\n");
        Py_FinalizeEx();
        return 1;
    }

    /* Prepend bundle's compiled source-free lib_so directory */
    if (append_sys_path(sys_path, lib_so_dir, 1) != 0) {
        PyErr_Print();
        Py_FinalizeEx();
        return 1;
    }

    /* Append runtime site-packages (explicit env override, active venv, or build venv) */
    const char *env_site = getenv("TORAD_TPU_SITE_PACKAGES");
    if (env_site && env_site[0] != '\0') {
        append_sys_path(sys_path, env_site, 0);
    }
    const char *venv = getenv("VIRTUAL_ENV");
    if (venv && venv[0] != '\0') {
        char venv_site[PATH_MAX];
        snprintf(venv_site, sizeof(venv_site), "%s/lib/python%d.%d/site-packages",
                 venv, PY_MAJOR_VERSION, PY_MINOR_VERSION);
        append_sys_path(sys_path, venv_site, 0);
    }
    append_sys_path(sys_path, DEFAULT_SITE_PACKAGES, 0);

    PyObject *mod = PyImport_ImportModule("models.inkling2_small.serving.server_cli");
    if (!mod) {
        PyErr_Print();
        Py_FinalizeEx();
        return 1;
    }

    PyObject *main_fn = PyObject_GetAttrString(mod, "main");
    Py_DECREF(mod);
    if (!main_fn || !PyCallable_Check(main_fn)) {
        Py_XDECREF(main_fn);
        fprintf(stderr, "torad-tpu-serve: server_cli.main is missing or not callable\n");
        Py_FinalizeEx();
        return 1;
    }

    PyObject *py_argv = PyList_New(argc > 1 ? argc - 1 : 0);
    if (!py_argv) {
        Py_DECREF(main_fn);
        PyErr_Print();
        Py_FinalizeEx();
        return 1;
    }
    for (int i = 1; i < argc; ++i) {
        PyObject *arg_str = PyUnicode_DecodeFSDefault(argv[i]);
        if (!arg_str) {
            Py_DECREF(py_argv);
            Py_DECREF(main_fn);
            PyErr_Print();
            Py_FinalizeEx();
            return 1;
        }
        PyList_SET_ITEM(py_argv, i - 1, arg_str);
    }

    PyObject *ret = PyObject_CallOneArg(main_fn, py_argv);
    Py_DECREF(py_argv);
    Py_DECREF(main_fn);

    if (!ret) {
        if (PyErr_ExceptionMatches(PyExc_SystemExit)) {
            PyObject *exc_type = NULL, *exc_val = NULL, *exc_tb = NULL;
            PyErr_Fetch(&exc_type, &exc_val, &exc_tb);
            PyErr_NormalizeException(&exc_type, &exc_val, &exc_tb);
            if (exc_val) {
                PyObject *code_obj = PyObject_GetAttrString(exc_val, "code");
                if (code_obj) {
                    if (PyLong_Check(code_obj)) {
                        exit_code = (int)PyLong_AsLong(code_obj);
                    } else if (code_obj == Py_None) {
                        exit_code = 0;
                    } else {
                        exit_code = 1;
                    }
                    Py_DECREF(code_obj);
                }
            }
            Py_XDECREF(exc_type);
            Py_XDECREF(exc_val);
            Py_XDECREF(exc_tb);
        } else {
            PyErr_Print();
            exit_code = 1;
        }
    } else {
        if (PyLong_Check(ret)) {
            exit_code = (int)PyLong_AsLong(ret);
        }
        Py_DECREF(ret);
    }

    if (Py_FinalizeEx() < 0) {
        return 120;
    }
    return exit_code;
}
'''


def build_native_launcher(bundle_dir: Path) -> Path:
    """Compile and strip the native x86_64 ELF launcher `torad-tpu-serve`."""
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

    # Bundle libpython shared library alongside launcher ($ORIGIN/lib) for Ubuntu 22.04/24.04 portability
    ldlibrary = sysconfig.get_config_var("LDLIBRARY") or f"libpython{py_ver}.so.1.0"
    instsoname = sysconfig.get_config_var("INSTSONAME") or ldlibrary
    for cand_name in dict.fromkeys((instsoname, ldlibrary, f"libpython{py_ver}.so.1.0")):
        src_lib = Path(lib_dir) / cand_name
        if src_lib.is_file():
            dst_lib_dir = bundle_dir / "lib"
            dst_lib_dir.mkdir(parents=True, exist_ok=True)
            dst_lib = dst_lib_dir / src_lib.name
            dst_lib.write_bytes(src_lib.read_bytes())
            os.chmod(dst_lib, 0o755)
            break

    os.chmod(bin_path, 0o755)
    return bin_path


# ---------------------------------------------------------------------------
# 5. Verification, Tarball, SHA256SUMS & R2 Deploy Manifest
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


def _verify_elf64_x86_64(path: Path) -> None:
    raw = path.read_bytes()[:20]
    if len(raw) < 20 or raw[:4] != b"\x7fELF":
        raise RuntimeError(f"File is not a valid ELF binary: {path}")
    if raw[4] != 2:  # ELFCLASS64
        raise RuntimeError(f"Expected 64-bit ELF (ELFCLASS64) for {path}, got class={raw[4]}")
    e_machine = int.from_bytes(raw[18:20], "little")
    if e_machine != 62:  # EM_X86_64
        raise RuntimeError(f"Expected x86_64 ELF (EM_X86_64=62) for {path}, got machine={e_machine}")


def _verify_source_free_bundle(bundle_dir: Path) -> None:
    py_files = sorted(bundle_dir.rglob("*.py"))
    c_files = sorted(bundle_dir.rglob("*.c"))
    pyc_files = sorted(bundle_dir.rglob("*.pyc"))
    if py_files:
        raise RuntimeError(f"Source-free check FAILED: found .py files in bundle: {py_files}")
    if c_files:
        raise RuntimeError(f"Source-free check FAILED: found .c files in bundle: {c_files}")
    if pyc_files:
        raise RuntimeError(f"Source-free check FAILED: found .pyc files in bundle: {pyc_files}")

    launcher = bundle_dir / "torad-tpu-serve"
    _verify_elf64_x86_64(launcher)
    so_files = sorted(bundle_dir.rglob("*.so"))
    if not so_files:
        raise RuntimeError(f"No compiled .so modules found under {bundle_dir}")
    for so_f in so_files:
        _verify_elf64_x86_64(so_f)


def pack_tarball_and_checksums(
    bundle_dir: Path,
    out_dir: Path,
) -> tuple[Path, str, Path]:
    """Create deterministic `torad-tpu-serve-linux-x86_64.tar.gz` and `SHA256SUMS`."""
    tar_path = out_dir / "torad-tpu-serve-linux-x86_64.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for item in sorted(bundle_dir.rglob("*")):
            arcname = Path(bundle_dir.name) / item.relative_to(bundle_dir)
            info = tf.gettarinfo(str(item), arcname=str(arcname))
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            if item.is_file():
                if item == bundle_dir / "torad-tpu-serve":
                    info.mode = stat.S_IFREG | 0o755
                with item.open("rb") as f:
                    tf.addfile(info, f)
            else:
                tf.addfile(info)

    tar_sha = _sha256_file(tar_path)
    bin_sha = _sha256_file(bundle_dir / "torad-tpu-serve")
    sums_path = out_dir / "SHA256SUMS"
    sums_path.write_text(
        f"{tar_sha}  {tar_path.name}\n"
        f"{bin_sha}  {bundle_dir.name}/torad-tpu-serve\n",
        encoding="utf-8",
    )
    return tar_path, tar_sha, sums_path


def build_bundle(
    out_dir: str | Path,
    *,
    quick: bool = False,
    skip_tarball: bool = False,
    jobs: int = 2,
    r2_bucket: str = "torad-tpu-releases",
) -> dict[str, Any]:
    """Build the complete source-free Linux x86_64 binary bundle and return build metadata."""
    t_start = time.perf_counter()
    out_path = Path(out_dir).resolve()
    bundle_dir = out_path / "torad-tpu-serve"
    lib_so_dir = bundle_dir / "lib_so"
    exported_dir = bundle_dir / "exported_v5p"
    out_path.mkdir(parents=True, exist_ok=True)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cython native ELF `.so` compilation
    t0 = time.perf_counter()
    targets = _collect_module_targets(REPO_ROOT, quick=quick)
    compiled_sos = compile_cython_modules(targets, lib_so_dir, jobs=jobs, opt_flag="-O3")
    t_cython = time.perf_counter() - t0

    # 2. Opaque TPU `v5p` Pallas kernel export (`jax.export` -> `.jexp`)
    t1 = time.perf_counter()
    export_manifest = export_v5p_pallas_kernels(exported_dir, quick=quick)
    t_export = time.perf_counter() - t1

    # 3. Native stripped ELF launcher (`torad-tpu-serve`)
    t2 = time.perf_counter()
    launcher_path = build_native_launcher(bundle_dir)
    t_launcher = time.perf_counter() - t2

    # 4. Strict source-free & ELF64 x86_64 verification
    _verify_source_free_bundle(bundle_dir)

    tar_path: Path | None = None
    tar_sha: str | None = None
    sums_path: Path | None = None
    if not skip_tarball:
        tar_path, tar_sha, sums_path = pack_tarball_and_checksums(bundle_dir, out_path)

    total_so_bytes = sum(v["bytes"] for v in compiled_sos.values())
    total_jexp_bytes = sum(v["bytes"] for v in export_manifest["kernels"].values())
    launcher_bytes = launcher_path.stat().st_size

    r2_key = "releases/torad-tpu-serve/torad-tpu-serve-linux-x86_64.tar.gz"
    r2_upload_cmd = (
        f"rclone copyto {tar_path if tar_path else out_path / 'torad-tpu-serve-linux-x86_64.tar.gz'} "
        f"rig-r2:{r2_bucket}/{r2_key}"
    )
    start_cmd = (
        "VIRTUAL_ENV=~/tpu_venv ./torad-tpu-serve --host 127.0.0.1 --port 8090 "
        "--model https://packs.torad.ai/packs/afb72c67dad0c1c34424de631a9290595b6d1db55e346c001fc38db3efc59e2d.gguf "
        "--dspark https://packs.torad.ai/packs/6b33335f190d39ffb57ce04a13ffeb11c6b162dfb55f0bfec037aab1ff27e7fa.gguf "
        "--kv-mode int8 --max-context 294912 --max-batch-size 32"
    )

    deploy_manifest: dict[str, Any] = {
        "bundle_dir": str(bundle_dir),
        "mode": "quick" if quick else "full",
        "arch": "linux-x86_64",
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "py_files_count": 0,
        "c_files_count": 0,
        "launcher": {
            "path": "torad-tpu-serve",
            "bytes": launcher_bytes,
            "sha256": _sha256_file(launcher_path),
            "default_libtpu_init_args": DEFAULT_V5P_LIBTPU_INIT_ARGS,
        },
        "compiled_so_count": len(compiled_sos),
        "compiled_so_total_bytes": total_so_bytes,
        "compiled_so_modules": compiled_sos,
        "exported_v5p": export_manifest,
        "exported_v5p_total_bytes": total_jexp_bytes,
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
            "upload_command": r2_upload_cmd,
            "realinfer_lead_start_command": start_cmd,
        },
        "timings_sec": {
            "cython_gcc_strip": round(t_cython, 2),
            "jax_export_v5p": round(t_export, 2),
            "launcher_gcc_strip": round(t_launcher, 2),
            "total": round(time.perf_counter() - t_start, 2),
        },
    }

    manifest_json = json.dumps(deploy_manifest, indent=2) + "\n"
    (bundle_dir / "r2_deploy_manifest.json").write_text(manifest_json, encoding="utf-8")
    (out_path / "r2_deploy_manifest.json").write_text(manifest_json, encoding="utf-8")
    return deploy_manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build source-free Linux x86_64 binary bundle for Inkling 2 Small (torad-tpu-serve)."
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "dist"),
        help="Output directory for dist/torad-tpu-serve and release tarball (default ./dist).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast CI/test mode: serving .so modules + native ELF + 2 representative .jexp TPU v5p blobs.",
    )
    parser.add_argument(
        "--skip-tarball",
        action="store_true",
        help="Skip creating torad-tpu-serve-linux-x86_64.tar.gz and SHA256SUMS.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=2,
        help="Max concurrent gcc compilations (1 or 2, default 2).",
    )
    parser.add_argument(
        "--r2-bucket",
        default="torad-tpu-releases",
        help="Cloudflare R2 bucket name printed in the deploy manifest.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = parse_args(argv)
    info = build_bundle(
        ns.out_dir,
        quick=bool(ns.quick),
        skip_tarball=bool(ns.skip_tarball),
        jobs=int(ns.jobs),
        r2_bucket=str(ns.r2_bucket),
    )
    print(f"=== Built source-free Linux x86_64 bundle ({info['mode']}) ===")
    print(f"  Bundle dir:       {info['bundle_dir']}")
    print(f"  .py / .c files:   {info['py_files_count']} / {info['c_files_count']}")
    print(f"  ELF launcher:     {info['launcher']['bytes']:,} B  (sha256={info['launcher']['sha256'][:16]}...)")
    print(
        f"  Compiled .so:     {info['compiled_so_count']} modules, "
        f"{info['compiled_so_total_bytes']:,} B total"
    )
    print(
        f"  Exported .jexp:   {len(info['exported_v5p']['kernels'])} TPU v5p kernels, "
        f"{info['exported_v5p_total_bytes']:,} B total"
    )
    for kname, kmeta in info["exported_v5p"]["kernels"].items():
        print(f"    - {kname}.jexp: {kmeta['bytes']:,} B (platforms={kmeta['platforms']})")
    if info["tarball"]:
        print(
            f"  Tarball:          {info['tarball']['path']} "
            f"({info['tarball']['bytes']:,} B, sha256={info['tarball']['sha256']})"
        )
        print(f"  SHA256SUMS:       {info['tarball']['checksums_file']}")
    print(f"  Timings (sec):    {info['timings_sec']}")
    print(f"  R2 upload cmd:    {info['r2_deploy']['upload_command']}")
    print(f"  Start cmd:        {info['r2_deploy']['realinfer_lead_start_command']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
