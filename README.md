# torad-tpu

[![Serving CI](https://github.com/torad-labs/torad-tpu/actions/workflows/serving-ci.yml/badge.svg)](https://github.com/torad-labs/torad-tpu/actions/workflows/serving-ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![TPU v5p-8](https://img.shields.io/badge/TPU-v5p--8%20(4--chip)-orange.svg)](docs/quickstart-tpu-v5p.md)

**High-throughput Pallas TPU `v5p-8` inference engine for Inkling 2 Small** — featuring Mixed W3/W4 Odd-INT4 MoE kernels, asymmetric `k8v4_for` 400K global KV cache, on-device 5-layer Tuned DSpark speculative decoding, 3-tier KV offload (HBM3 -> DDR5 -> NVMe), Inkling2v vision/PDF support, and OpenAI + Anthropic HTTP serving (`torad-tpu-serve`).

## Highlights

- **400K multi-tenant capacity on a single `v5p-8`**: Mixed W3/W4 Odd-INT4 (`E_hot=64`) + `k8v4_for` cuts model HBM from `73.99` to **`62.63 GiB/chip`** (`-45.44 GiB` across 4 chips), expanding HBM3 global KV from `7` to **`17` resident 400K sessions (`2.43x`)** plus Tier-2 DDR5 offload.
- **Real multi-turn coding fleet speed (`c=32`, up to `392K` context)**: `128/128` turns (`0` errors), **`2.53 s`** cached TTFT p50, **`191.4 tok/s`** per-stream decode p50, **`3.88 tok/step`** DSpark acceptance, `99.18%` cached-turn hit rate, `100%` valid tool calls.
- **Zero-setup public artifacts**: Prebuilt Ubuntu 22.04+ `x86_64` `torad-tpu-serve` binary and pre-quantized stock non-abliterated Mixed W3/W4 checkpoints hosted over HTTPS on `models.torad.ai` (no auth or quantization required).
- **Drop-in OpenAI & Anthropic APIs**: `/v1/chat/completions` and `/v1/messages` (JSON + SSE) with reasoning/thinking blocks, tool calling, vision/PDF inputs, and zero live XLA recompiles during serving.

## Start Serving in 3 Minutes

Target hardware: **4-chip Cloud TPU `v5p-8`** (`Ubuntu 22.04+ x86_64`, Python `3.12`, `jax[tpu]==0.12.1`). Full walkthrough in [docs/quickstart-tpu-v5p.md](docs/quickstart-tpu-v5p.md).

```bash
# 1. Create Python 3.12 TPU runtime venv
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 ~/tpu_venv
uv pip install --python ~/tpu_venv/bin/python \
  "jax[tpu]==0.12.1" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html \
  numpy ml_dtypes tokenizers fastapi uvicorn httpx anyio Pillow pypdfium2

# 2. Download & verify prebuilt torad-tpu-serve binary (5e0783a, GLIBC <= 2.35)
curl -fsSL -o torad-tpu-serve-5e0783a-linux-x86_64.tar.gz \
  https://models.torad.ai/releases/torad-tpu-serve/torad-tpu-serve-5e0783a-linux-x86_64.tar.gz
echo "5aca96df00b0c2fff65f78bde5b6897ed9d1102d2aeb7bf3967862496537e35c  torad-tpu-serve-5e0783a-linux-x86_64.tar.gz" | sha256sum -c -
mkdir -p ~/torad-serve && tar -xzf torad-tpu-serve-5e0783a-linux-x86_64.tar.gz -C ~/torad-serve

# 3. Serve the public non-abliterated Mixed W3/W4 checkpoint (DSpark, tokenizer & mmproj auto-loaded)
sudo -n sysctl -w vm.max_map_count=4194304 >/dev/null 2>&1 || true
VIRTUAL_ENV=~/tpu_venv ~/torad-serve/torad-tpu-serve/torad-tpu-serve \
  --host 127.0.0.1 --port 8090 --model-id Inkling-2-Small \
  --model "https://models.torad.ai/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k-20261210" \
  --kv-mode k8v4_for --max-context 442368 --max-batch-size 32 --draft-depth 7
```

Query via OpenAI or Anthropic clients:

```bash
curl -fsS http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Inkling-2-Small","messages":[{"role":"user","content":"What does a TPU MXU do?"}],"temperature":1.0,"top_p":1.0}'
```

## Hardware & Requirements

| Requirement | Specification |
|---|---|
| **Accelerator** | 4-chip Cloud TPU `v5p-8` (`TP=4 / EP=4`, `95.73 GiB HBM3/chip`) |
| **OS / Architecture** | Linux `x86_64`, Ubuntu 22.04+ (`GLIBC >= 2.35`) |
| **Runtime** | Python `3.12`, `jax[tpu]==0.12.1` |
| **Model HBM3 Footprint** | `62.64 GiB/chip` (`Mixed W3/W4 Odd-INT4`) / `73.99 GiB/chip` (`W4A8`) |
| **Host RAM (Tier-2 KV)** | `448 GiB` standard `v5p-8` VM (`--host-kv-gb 224`, auto-clamped to free RAM) |

## Verified Real-Silicon Performance (`v5p-8`, `jax 0.12.1`)

### 1. Long-Context Agentic Coding Fleet (`200K–380K` Context, Mixed W3/W4 Odd-INT4 + `k8v4_for`)

Measured on 4-chip Cloud TPU `v5p-8` (`2026-12-08`, commit `2f517a2`, `max_context=442,368`, `kv_mode=k8v4_for`, Tuned DSpark `depth=7`) on full multi-turn tool-use coding sessions (identically-shaped Odd-INT4 checkpoint; see [c=23 report](reports/agentic-fleet-200k-380k-odd4-k8v4-c23.json), [c=32 report](reports/agentic-fleet-200k-380k-odd4-k8v4-c32.json)):

| Concurrent Agents | Completed Turns | Max Context | Cached TTFT p50 (p95) | Per-Stream Decode p50 (p10) | Cached-Turn Hit Rate | DSpark Accepted / Step | Valid Tool Calls |
|---|---|---|---|---|---|---|---|
| **`c=23`** | `92 / 92` (`0` err) | `392,239 tok` | **`2.46 s`** (`6.24 s`) | **`180.5 tok/s`** (`125.0`) | **`99.15%`** | **`3.79 tok/step`** | `97 / 97` (`100%`) |
| **`c=32`** | `128 / 128` (`0` err) | `392,176 tok` | **`2.53 s`** (`5.96 s`) | **`191.4 tok/s`** (`118.0`) | **`99.18%`** | **`3.88 tok/step`** | `140 / 140` (`100%`) |

- **HBM3 capacity & 400K parity ([Gate B report](reports/gate_b_p1_odd4_400k_20261206.json))**: `62.63 GiB/chip` model HBM (`-45.44 GiB` vs `W4A8`), `6,912` global KV pages (`17` resident 400K sessions = `2.43x`), `top1_match = 96.56%`, `ppl_delta = -0.026%`, `kl_div = 0.0216` across `4K–393K`, prefill `7,406 tok/s` (`131K`) / `6,551 tok/s` (`393K`).
- **Odd-INT4 (`odd4_u32`) fused MoE kernel speed ([Gate A report](reports/gate_a_odd4_m1_m6_v5p8_20261207.json))**: `0.1844 ms` (`n_tok=8`), `0.2778 ms` (`n_tok=32`), `0.4153 ms` (`n_tok=64`), `0.6509 ms` (`n_tok=160`), `3.7669 ms` (`n_tok=2048`) — within `1.05x–1.14x` of `W4` (`1.48x–2.91x` faster than bitplane W3, `min_normal_cosine = 0.999949`).

### 2. Kernel & Single-Step Decode Reference (`W4A8 + int8`, `T=1.0, top_p=1.0`, NO Greedy)

Measured on 4-chip Cloud TPU `v5p-8` (`2026-11-30`, compiled `.so` build; full log in [BENCHMARK_FINDINGS.md](BENCHMARK_FINDINGS.md)). These are single-step/microbenchmark timings on `W4A8 + int8`, not completed multi-turn coding sessions:

| Workload (`T=1.0, top_p=1.0`) | Measured Throughput | Step Latency |
|---|---|---|
| **`B=1` Plain Decode (`ctx=128`, no spec dec)** | **`202.5 tok/s`** on-TPU / **`177.8 tok/s`** wall | `4.94 ms` TPU / `5.62 ms` wall |
| **`B=1` Plain Decode (`ctx=16K / 64K / 250K`)** | **`174.7 / 167.2 / 143.3 tok/s`** | `5.72 / 5.98 / 6.98 ms` |
| **`B=1` Tuned DSpark (`depth=7`, `T=1.0`)** | **`385.5 tok/s`** @ E[k]=5 \| **`462.6 tok/s`** @ E[k]=6 | `12.97 ms/step` |
| **`B=24` Tuned DSpark (`depth=7`, `T=1.0`)** | **`73.6 tok/s/user`** \| **`1,767.3 tok/s` agg** @ E[k]=5 | `67.90 ms/step` |
| **`Q=2048` Chunked Prefill (`ctx=0`)** | **`8,497.6 tok/s`** | `241.01 ms` |

The MoE prologue quantizer is **ON by default** across silicon-verified TP=4 shapes (`T in {24, 32, 48, 64, 96, 128}`, bit-exact `max_abs_diff = 0.0`; set `TORAD_TPU_MOE_PROLOGUE_QUANT=0` to disable). See [moe-prologue-v5p-20261204.json](reports/moe-prologue-v5p-20261204.json) and [coding-turns-v5p-20261204](reports/coding-turns-v5p-20261204/README.md).

## Public Prebuilt Binary & Pre-Quantized Checkpoints

- **Prebuilt `torad-tpu-serve` binary (`5e0783a`, Ubuntu 22.04 `GLIBC 2.35`)**:
  - `https://models.torad.ai/releases/torad-tpu-serve/torad-tpu-serve-5e0783a-linux-x86_64.tar.gz` (`sha256: 5aca96df00b0c2fff65f78bde5b6897ed9d1102d2aeb7bf3967862496537e35c`)
  - Latest alias: `https://models.torad.ai/releases/torad-tpu-serve/torad-tpu-serve-linux-x86_64.tar.gz`
- **Stock non-abliterated Mixed W3/W4 Odd-INT4 (`251.16 GiB`, `62.64 GiB/chip` HBM)**:
  - `https://models.torad.ai/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k-20261210`
  - Built from `thinkingmachines/Inkling-2-Small-MXFP8@14f2cb29a5` with native stock `mtp.safetensors` DSpark + stock `mmproj-f7f518e8ebe3b2c1.gguf` (verified live on `v5p-8`: `57.4 s` GCS load, `62.85 GiB/chip`, `3.00 tok/step` stock DSpark sanity decode).
- **Uncensored W4A8 (`uncensored-71d34fecf8`)**:
  - `https://models.torad.ai/models/inkling2/inkling-2-small/uncensored-71d34fecf8/tpu-v5p-w4a8`

## Documentation

| Guide | What it covers |
|---|---|
| [Quickstart (Cloud TPU `v5p-8`)](docs/quickstart-tpu-v5p.md) | VM creation, venv setup, binary install, launch flags, client examples, troubleshooting |
| [Client Examples & Claude Code](examples/README.md) | Claude Code `/v1/messages` setup, OpenAI streaming + tools, Anthropic thinking + vision/PDF |
| [Docker & Systemd Deployment](deploy/Dockerfile.tpu) | Multi-stage Ubuntu 22.04 `Dockerfile.tpu`, `install_tpu_vm.sh` one-liner, and systemd service |
| [Architecture Overview](docs/architecture.md) | Odd-INT4 MoE, `k8v4_for` KV, on-device 5L DSpark, scheduler & 3-tier KV cache |
| [Quantization Pipeline](docs/quantization.md) | Stage 1 (`MXFP8` -> `W4A8`) + Stage 2 (`200K–400K` CPTQ -> Mixed W3/W4) |
| [API & CLI Reference](docs/api.md) | OpenAI/Anthropic endpoints, auth, `/health`, `/metrics`, CLI flags & env vars |
| [Scripts Guide](scripts/README.md) | Map of core user tools, long-context fleet benchmarks, and kernel ablation scripts |
| [Benchmark Findings](BENCHMARK_FINDINGS.md) | Full real-silicon `v5p-8` tables, Gate A/B parity, and historical Wave A/B/C log |
| [Contributing](CONTRIBUTING.md) | Local CPU/interpret test commands, kernel parity rules, PR checklist |
| [Security Policy](SECURITY.md) | Private vulnerability reporting |

## Development & Source Commands

The installable runtime lives under [src/torad_tpu](src/torad_tpu). Start with the
[architecture map](docs/architecture.md#where-to-make-a-change) or the [test guide](CONTRIBUTING.md).
Fleet operations now run from the checkout with `python -m tools.fleet`, not the server binary.

```bash
# Install editable with dev & build tools
uv pip install -e ".[dev,build]"

# Run the CPU fast-path tests (omit the AVX flag on Arm)
JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_max_isa=AVX" pytest -q tests/test_permanent_fast_path_invariants.py

# Serve directly from source with the same flags and defaults as torad-tpu-serve
python -u scripts/serve.py \
  --host 127.0.0.1 --port 8090 \
  --model "https://models.torad.ai/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k-20261210" \
  --kv-mode k8v4_for --max-context 442368 --max-batch-size 32 --draft-depth 7

# Build source-free Linux x86_64 bundle (0 .py / .c / .pyc files; build on Ubuntu 22.04 for GLIBC <= 2.35)
JAX_PLATFORMS=cpu python tools/build_binary.py --out-dir dist --jobs 8
```

For real multi-turn coding replays, see [scripts/claude_code_replay_inputs/README.md](scripts/claude_code_replay_inputs/README.md).

## Citation

If you use `torad-tpu`, its Odd-INT4 (`odd4_u32`) Pallas MoE kernels, or the 200K–400K CPTQ / `k8v4_for` serving stack in your work:

```bibtex
@software{torad_tpu_2026,
  title   = {torad-tpu: Pallas TPU v5p-8 Inference Engine for Inkling 2 Small},
  author  = {{Torad Labs}},
  year    = {2026},
  url     = {https://github.com/torad-labs/torad-tpu},
  license = {Apache-2.0}
}
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
