# torad-tpu

Inkling 2 Small + Tuned DSpark serving engine for 4-chip Cloud TPU `v5p-8` (`torad-tpu-serve`).

## Fast iteration vs. end-to-end serving claims

- **Daily kernel & serving iteration:** Ship small, focused changes. Use targeted TPU silicon kernel
  benchmarks, numerical parity checks, XProf traces, `pytest` invariants (including
  `tests/test_permanent_fast_path_invariants.py`), `mypy`, and direct source runs on the TPU
  (`scripts/serve.py`). Do not rebuild the full Cython release bundle or launch a 31-seat Claude
  Code storm on every edit.
- **End-to-end serving acceptance (milestones, releases, and serving-throughput claims):** Only
  real Claude Code coding sessions against Inkling 2 Small on `v5p-8` via
  `benchmarks/replay_work_load_seatd.py` with at least 200,000 input tokens per request (including
  cached context) and real tool calls count as end-to-end serving acceptance. Never claim a
  microbenchmark, CPU suite, short prompt, or direct HTTP replay as end-to-end acceptance. Report
  single-session and concurrent results separately (per-stream decode vs. aggregate throughput),
  and report **not verified** when that live run was not performed.

## Engine changes

Preserve the [serving contract](docs/serving-contract.md) when changing runtime, kernels, scheduling or release builds: no live XLA compilation under the execution lock, no generic fallback for reachable shapes, on-device speculation, fair decode under heavy prefill, nonblocking HTTP, production v5p flags and Ubuntu 22.04 ABI compatibility.
