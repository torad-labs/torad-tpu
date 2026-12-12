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

Run the same seven CPU partitions as [Serving CI](.github/workflows/serving-ci.yml) from the checkout root:

```bash
python -m tools.check_cpu
```

For a focused run, choose one suite:

| Argument | Coverage |
| --- | --- |
| `fast` | Permanent serving and kernel invariants |
| `soak` | Concurrent HTTP serving |
| `tp4` | Four-device CPU loader, expert routing and tree speculation |
| `odd4` | Four-device Odd-INT4 fusion and checkpoints |
| `serving` | Remaining host and interpret tests in four separate processes |

For example, after changing a shape or dispatch path:

```bash
python -m tools.check_cpu fast
```

[The runner](tools/check_cpu.py) sets the JAX device count and the x86-only AVX limit before
starting each interpreter. The limit avoids a BF16 broadcast failure on AVX2-only CPUs in
jaxlib 0.12.1. TPU AOT, lowering and [physical-device tests](tests/test_real_silicon_stack.py)
are separate; passing this command does not establish TPU performance.

### Cython Compile Check

If you touch `src/torad_tpu/` or `tools/build_binary.py`, confirm Cython compiles cleanly (matching `Serving CI`):

```bash
stage_dir="$(mktemp -d)"
cp -R src "$stage_dir/"
find "$stage_dir/src/torad_tpu" -name '*.py' -print0 |
  xargs -0 cython -3 -X annotation_typing=False,binding=True,embedsignature=False --fast-fail
```

## Engineering Bar

- **No silent fallbacks to generic XLA** on reachable serving shapes: `test_permanent_fast_path_invariants.py` enforces zero live XLA compilation under `_exec_lock` and fused Pallas dispatch across decode and prefill buckets.
- **No greedy-only kernel/serving benchmarks**: report real-silicon TPU `v5p-8` numbers at `temperature=1.0, top_p=1.0` with exact hardware, commit SHA, and checkpoint provenance.
- **Ubuntu 22.04 binary compatibility**: changes to `tools/build_binary.py` or bundled wheels must preserve `GLIBC <= 2.35` on Linux `x86_64`.

## Pull Requests

1. Open an issue first for major kernel or protocol changes so we can align on design.
2. Keep PRs focused and include targeted unit/interpret parity tests.
3. Ensure `.github/workflows/serving-ci.yml` passes cleanly on your branch.
4. All contributions are licensed under the [Apache License 2.0](LICENSE).
