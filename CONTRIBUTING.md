# Contributing to `torad-tpu`

Start with the [ownership map](docs/architecture.md#where-to-make-a-change) for the module to edit.
For a serving issue, [trace one Claude Code turn](docs/architecture.md#trace-a-decode-change)
from request settings through page reservation, packing and delivery. The [live acceptance
procedure](#long-context-claude-code-acceptance) is separate from building the package.

## Development Setup

We target **Python 3.12** and **JAX `0.12.1`**.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev,build]"
```

## Long-context Claude Code acceptance

The only workload for testing or benchmarking this project is a live Claude Code session doing
multi-turn coding work on the target TPU. The minimum is **200,000 input tokens per request**,
not a maximum window, a fleet average, or the length after several turns. Do not use a smaller
trial, synthetic HTTP traffic, CPU tests, or kernel timings instead. If the real workload is
unavailable, record **not verified**.

Use a trusted local checkout with Claude Code, seatd, and a verified Splice route to an authorized
Inkling 2 Small TPU endpoint. Keep the client and credentials off the TPU VM. The checkout's
source and recent Git context are input to the model; use only code approved for that endpoint.
Set `TORAD_TPU_TOKENIZER` to the matching local tokenizer file, `INKLING_SELECTOR` to the configured
Splice model selector, and `TPU_URL` to its server URL. Do not use private session transcripts.

Run the [same client](benchmarks/replay_work_load_seatd.py) once alone and once at the deployment's
concurrency. For example:

```bash
python -m benchmarks.replay_work_load_seatd --model "$INKLING_SELECTOR" --server-url "$TPU_URL" --concurrency 1
```

```bash
python -m benchmarks.replay_work_load_seatd --model "$INKLING_SELECTOR" --server-url "$TPU_URL" --concurrency 31
```

Use an isolated endpoint. The runner reconciles client input against the exact change in
`prompt_cache_savings.total_prompt_tokens` from completed requests. A cache lookup is not
credit: only `cached_read_tokens` counts as reuse. Other traffic can invalidate that comparison.

The runner seeds each session with approximately 220,000 locally counted tokens from the repository.
The measured turns use real Claude Code clients and Read calls. The seed is not a measured turn.
The client reports fresh input, cache reads and cache creation; their sum must clear the floor
on every request. Missing usage, compaction, a missing successful Read result in any turn or a failed lane invalidates
the run. A plan preview is not a result.

Compare the same checkpoint, KV mode, speculative depth, hardware and workload across revisions.
State the exact revision and the number of active decodes. The report's server throughput is
aggregate over elapsed time. Do not compare it with a single client's peak or label it a
per-session rate. If client decode timing is unavailable, mark that metric unverified.

## Build and static analysis

Hosted CI can build and analyze code without user logins. It cannot certify a live Claude Code run.

### Checking runtime contracts

Run from the repository root after installing the dev dependencies. The [type-check scope](pyproject.toml)
covers the JAX-free settings, API, scheduling and device boundaries. The [conformance examples](tests/typing/runtime_contracts.py)
check the production engine and scheduler against their protocols and all four HTTP adapters against
`GenerationHandler`. This is not a whole-repository type check.

```bash
python -m mypy
```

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
- **No substitute acceptance evidence**: report actual client sampling settings and tool outcomes alongside throughput.
- **Ubuntu 22.04 binary compatibility**: changes to `tools/build_binary.py` or bundled wheels must preserve `GLIBC <= 2.35` on Linux `x86_64`.

## Pull Requests

1. Open an issue first for major kernel or protocol changes so we can align on design.
2. Keep PRs focused. State the long-context Claude Code result or explicitly mark it unverified.
3. Ensure `.github/workflows/serving-ci.yml` passes cleanly on your branch.
4. All contributions are licensed under the [Apache License 2.0](LICENSE).
