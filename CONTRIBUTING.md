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

For end-to-end serving acceptance claims (milestones, releases, and serving-throughput numbers),
the qualifying workload is a live Claude Code session doing multi-turn coding work on the target
TPU with at least **200,000 input tokens per request** (not a maximum window, a fleet average, or
the length after several turns). Targeted TPU kernel benchmarks, parity checks, XProf profiles,
and unit/invariant tests are encouraged for daily iteration, but they never substitute for live
end-to-end acceptance; if the live run was not performed, record **not verified**.

Use an **isolated** four-chip v5p-8 TPU server and a trusted local checkout with native Claude Code and
seatd. Set `TORAD_TPU_MIN_MESSAGE_INPUT_TOKENS=200000` on that server before startup. The Messages
adapter counts the fully rendered input before submission, including cache hits, tool follow-ups and
compacted requests. In isolation, live NaN/Inf detection remains active but the server submits
neither synthetic numerical probes nor system-prefix prefills. Ordinary deployments default to no
floor. Never run the client on a rented VM.

Use `--public-transcripts` for fresh clients. [Public input selection](benchmarks/public_transcripts.py)
uses the NVIDIA Claude Code harness subset of [Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). These public tasks were performed by
Qwen models. They are quoted reference data, not prior responses by the measured model.
No archived HTTP body is sent. Only new Claude Code turns and completed tools count. A token-limit stop fails the turn.

The public cache defaults to `~/.cache/torad-replay-inputs` (override with `--public-cache`).
Place the release's `tokenizer.json` there and the two [published input selections](scripts/claude_code_replay_inputs/README.md)
under `cc-pairs-20261204/pairs/` and `cc-pairs-20261204-supplement/pairs/`. Install Gitleaks on
the client. The runner checks file digests against the repository manifests, uses only the
message array of one continuous prefix per client, ends after real tool results, and excludes
secret-scan findings. It counts the quoted data with the expected tokenizer, leaving headroom
for tool work. Acceptance still requires the server's count and the actual client usage.

Use a clean, trusted checkout without private files. Set `CLAUDE_CONFIG_DIR` to an already
trusted local benchmark profile with the required safeguards and no private instructions or
memory. The runner uses that profile for both seatd clients and transcript lookup; if unset,
it uses `~/.claude`. Public inputs do not isolate automatically loaded client context.
Public transcripts are untrusted; fresh clients expose only Read. The first user turn includes the public transcript, not
instructions to execute its commands. The runner requires the complete attachment in the
native client record. Claude Code retains its own new history. Reports contain provenance,
not transcript contents.

Alternatively, replace `--public-transcripts` with one `--approved-session UUID` per client
to fork distinct, purpose-built histories approved for this endpoint and checkout.
**Never select personal conversations, production sessions or private coding histories.**

Use an authorized loopback tunnel (`TPU_URL`) to the isolated server. Configure its dedicated API key
in `TORAD_TPU_API_KEY` on the server and trusted client, never in command arguments. The local runner
uses that key for metrics and passes it to the native client through seatd's private spawn input.
The isolated server only accepts Messages generation. The target and drafter must come from
one manifest with SHA-256 digests for every weight shard and bundle. The loader verifies these
before serving. A separately loaded drafter is not eligible. Supply the exact deployed model ID,
build SHA, and SHA-256 digests of the raw checkpoint manifest and tokenizer JSON from the
intended release, independently of the endpoint under measurement. The default expected KV mode is `k8v4_for`; use `--kv-mode` to specify a
different intended mode. The expected draft policy is K=7 through padded batch 16 and K=4 above it.

For a native bundle, use the build manifest's `native_source_sha256` as `--expected-build`.
It identifies the named Python modules staged for Cython, including generated version metadata.
The isolated server reports that embedded digest regardless of environment overrides. The Git
revision is a display label; the separate tarball SHA-256 identifies the entire archive.

For a wheel, record its full SHA-256 on the build host and pass that digest as `--expected-build`.
On the server, hash the transferred wheel before installing it and set `TORAD_TPU_BUILD_SHA`
to that independently computed digest. Install outside the checkout so source files cannot
shadow the wheel. Install the [TPU runtime](README.md) separately; the wheel's generic JAX
dependency does not provide libtpu.

```bash
python -m benchmarks.replay_work_load_seatd --server-url "$TPU_URL" --model "$MODEL_ID" \
  --expected-build "$BUILD_SHA" --manifest-sha256 "$MANIFEST_SHA256" \
  --tokenizer-sha256 "$TOKENIZER_SHA256" \
  --public-transcripts
```

For a separate concurrent run, add `--concurrency 31`. Each client gets a distinct transcript.
Start and finish on an idle server. Accounting begins before
the first client launches. Unexpected startup requests or attempts under the floor invalidate
the run. The request count and digest of completed message IDs must match the clients. The runner
uses the server's initial clock reading to exclude prior completions from latency statistics.
The scorecard compares completed prompt tokens, confirmed prefix reuse and DSpark counters
across this window only. It also checks each call's effective temperature and top-p against
the expected workload (both 1.0 unless specified with `--expected-temperature` and
`--expected-top-p`). Those options describe the expected client behavior; they do not alter it.
It reports requested clients separately from the peak number of rows emitting in one device step.
At least two client rows must emit together to establish overlap; a request for 31 clients is not
proof that 31 decoded simultaneously. No history text or transcript paths go into the report.

Use the saved JSON before scheduling a new run. `scorecard.server_streams` records individual
decode rates. The `telemetry` timeline uses seconds relative to the pre-workload sample at zero;
negative times cover client startup. Difference cumulative token, step, occupancy and cache
counts between successful samples. Queue depths and active sessions are instantaneous, and
`mean_step_ms` is a lifetime mean, not an interval latency.

Compare the same checkpoint, KV mode, speculative depth, hardware and workload across revisions.
State the exact revision and the number of active decodes. The report separates:
- **Server decode per API stream:** output tokens after the first, divided by scheduler decode
  seconds. Single-token responses require no decode and are excluded from rates. Each tool
  round trip can start a new stream.
  The report shows output length with each rate and gives the median and peak across calls.
  Missing or mismatched timings, or a client with no timed decode, prevent a pass.
- **Aggregate throughput:** server decode tokens divided by elapsed workload time, including
  prefill and tool waits. Neither measure is the speed at which the client displays text.

## Build and static analysis

Hosted CI can build and analyze code without user logins. It cannot certify a live Claude Code run.

### Checking runtime contracts

Run from the repository root after installing the dev dependencies. The [type-check scope](pyproject.toml)
covers settings, startup, background warmup, API, scheduling and device boundaries. The [conformance examples](tests/typing/runtime_contracts.py)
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
