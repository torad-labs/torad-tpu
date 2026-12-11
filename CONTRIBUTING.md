# Contributing to `torad-tpu`

Thanks for your interest in contributing to `torad-tpu`!

## Development Setup

We target **Python 3.12** and **JAX `0.12.1`**.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev,build]"
```

## Running Tests Locally (CPU / Pallas Interpret Mode)

Every serving, loader, and kernel parity test runs without TPU hardware using JAX CPU + Pallas `interpret=True`.

```bash
# Permanent fast-path & invariant gate
JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_max_isa=AVX" \
  pytest -q models/inkling2_small/tests/test_permanent_fast_path_invariants.py

# 4-device CPU TP4/EP4 loader & Odd-INT4 tests
JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_max_isa=AVX" \
  pytest -q models/inkling2_small/tests/test_safetensors_stream_loader.py \
            models/inkling2_small/tests/test_w3a8_odd4_fused.py \
            -k "not aot and not 4chip_v5p_hlo and not tpu_lowering"

# Full CPU suite (matches GitHub Actions Serving CI)
JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_max_isa=AVX" \
  pytest -q models/inkling2_small/tests/ \
  --ignore=models/inkling2_small/tests/test_real_silicon_stack.py \
  -k "not aot and not 4chip_v5p_hlo and not tpu_lowering"
```

> **Why `--xla_cpu_max_isa=AVX`?** On x86_64 AVX2-only CPUs (including GitHub Actions runners), `jaxlib 0.12.1` LLVM can abort on `v8bf16` broadcasts (`LLVM ERROR: Cannot select: v8bf16 = X86ISD::VBROADCAST`). Passing `--xla_cpu_max_isa=AVX` avoids that LLVM bug without affecting numerical behavior.

### Cython Compile Check

If you touch `models/inkling2_small/` or `scripts/build_binary.py`, confirm Cython compiles cleanly (matching `Serving CI`):

```bash
cython -3 -X annotation_typing=False --fast-fail \
  models/inkling2_small/spec.py \
  models/inkling2_small/kernels/*.py \
  models/inkling2_small/vision/*.py \
  models/inkling2_small/loader/*.py \
  models/inkling2_small/serving/*.py \
  scripts/build_binary.py
```

## Engineering Bar

- **No silent fallbacks to generic XLA** on reachable serving shapes: `test_permanent_fast_path_invariants.py` enforces zero live XLA compilation under `_exec_lock` and fused Pallas dispatch across decode and prefill buckets.
- **No greedy-only kernel/serving benchmarks**: report real-silicon TPU `v5p-8` numbers at `temperature=1.0, top_p=1.0` with exact hardware, commit SHA, and checkpoint provenance.
- **Ubuntu 22.04 binary compatibility**: changes to `scripts/build_binary.py` or bundled wheels must preserve `GLIBC <= 2.35` on Linux `x86_64`.

## Pull Requests

1. Open an issue first for major kernel or protocol changes so we can align on design.
2. Keep PRs focused and include targeted unit/interpret parity tests.
3. Ensure `.github/workflows/serving-ci.yml` passes cleanly on your branch.
4. All contributions are licensed under the [Apache License 2.0](LICENSE).
