"""Run the same CPU serving suites locally and in CI, without initializing JAX here."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
from zlib import crc32

ROOT = Path(__file__).resolve().parents[1]
SOAK = ("test_concurrent_serving_soak_e2e.py",)
FAST = ("test_permanent_fast_path_invariants.py",)
TP4 = (*FAST, "test_k5_expert_chip_balance.py", "test_safetensors_stream_loader.py", "test_tree_spec_bridge.py")
TP4_EXECUTION = (
    "test_engine_k8v4_and_mixed_w3w4.py",
    "test_flash_swa_and_optimizations.py",
    "test_h2_hbm_unstarve_and_pin_bounds.py",
    "test_k6_plain_fold_and_c7_guards.py",
    "test_shared_decode_programs.py",
)
ODD4 = ("test_w3a8_odd4_fused.py",)
CPU_ONLY = "not aot and not 4chip_v5p_hlo and not tpu_lowering"


def run(files: list[str] | tuple[str, ...], *, devices: int = 1, selection: str | None = None) -> None:
    # JAX reads these at initialization, so each device topology needs its own process.
    flags = [f"--xla_force_host_platform_device_count={devices}"]
    if platform.machine().lower() in {"x86_64", "amd64"}:
        # jaxlib 0.12.1 can abort lowering BF16 broadcasts on AVX2-only runners.
        flags.append("--xla_cpu_max_isa=AVX")
    command = [sys.executable, "-m", "pytest", "-q", "--capture=sys"]
    if selection:
        command.extend(["-k", selection])
    command.extend(f"tests/{name}" for name in files)
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS=" ".join(flags), MALLOC_ARENA_MAX="2")
    print(f"CPU: {len(files)} files, {devices} device(s), starting with {files[0]}", flush=True)
    subprocess.run(command, env=env, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("all", "fast", "soak", "tp4", "odd4", "serving"),
                        nargs="?", default="all")
    suite = parser.parse_args().suite
    if suite == "fast":
        run(FAST, devices=4)
    if suite in ("all", "soak"):
        run(SOAK)
    if suite in ("all", "tp4"):
        run(TP4, devices=4)
        run(TP4_EXECUTION, devices=4, selection=CPU_ONLY)
    if suite in ("all", "odd4"):
        run(ODD4, devices=4, selection=CPU_ONLY)
    if suite in ("all", "serving"):
        separate = {*SOAK, *TP4, *TP4_EXECUTION, *ODD4, "test_real_silicon_stack.py"}
        # Release cached executables between shards. Adding a test file need not move its peers.
        shards: list[list[str]] = [[], [], [], []]
        for path in sorted((ROOT / "tests").rglob("test_*.py")):
            name = path.relative_to(ROOT / "tests").as_posix()
            if name not in separate:
                shards[crc32(name.encode()) % len(shards)].append(name)
        for files in shards:
            if files:
                run(files, selection=CPU_ONLY)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
