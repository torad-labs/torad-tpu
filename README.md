# torad-tpu

High-throughput Pallas TPU `v5p` inference engine, Tuned 5L DSpark speculative drafter (configurable depth `0..15`, default `7`), Mixed W3/W4 Odd-INT4 MoE + asymmetric `k8v4_for` global KV (`409.6K` advertised / `442K` physical context), zero-disk streaming GGUF/Safetensors/sharded checkpoint loader, 30-min Host DDR5 KV auto-offload, OpenAI (`/v1/chat/completions`) + Anthropic (`/v1/messages`) continuous-batching HTTP server with Inkling2v vision/PDF support, and source-free Linux `x86_64` binary packager (`torad-tpu-serve`) for **Inkling 2 Small** on **4-chip Cloud TPU `v5p-8`** (TP=4 / EP=4).

## Verified Real-Silicon Performance (`v5p-8`, `jax 0.12.1`)

### 1. Long-Context Agentic Coding Fleet (`200K–380K` Context, Mixed W3/W4 Odd-INT4 + `k8v4_for`)

Measured on 4-chip Cloud TPU `v5p-8` (`2026-12-08`, commit `2f517a2`, `max_context=442,368`, `kv_mode=k8v4_for`, Tuned DSpark `depth=7`) on full multi-turn tool-use coding sessions (identically-shaped Odd-INT4 checkpoint; see [c=23 report](reports/agentic-fleet-200k-380k-odd4-k8v4-c23.json), [c=32 report](reports/agentic-fleet-200k-380k-odd4-k8v4-c32.json)):

| Concurrent Agents | Completed Turns | Max Context | Cached TTFT p50 (p95) | Per-Stream Decode p50 (p10) | Cached-Turn Hit Rate | DSpark Accepted / Step | Valid Tool Calls |
|---|---|---|---|---|---|---|---|
| **`c=23`** | `92 / 92` (`0` err) | `392,239 tok` | **`2.46 s`** (`6.24 s`) | **`180.5 tok/s`** (`125.0`) | **`99.15%`** | **`3.79 tok/step`** | `97 / 97` (`100%`) |
| **`c=32`** | `128 / 128` (`0` err) | `392,176 tok` | **`2.53 s`** (`5.96 s`) | **`191.4 tok/s`** (`118.0`) | **`99.18%`** | **`3.88 tok/step`** | `140 / 140` (`100%`) |

- **HBM3 capacity (`2.43x` resident 400K sessions, [Gate B report](reports/gate_b_p1_odd4_400k_20261206.json))**: Mixed W3/W4 Odd-INT4 (`E_hot=64`, boundary layers `0,1,46,47`) + `k8v4_for` KV cuts model HBM from `73.99` to **`62.63 GiB/chip`** (`-45.44 GiB` across 4 chips), expanding the HBM3 global KV pool from `3,136` to **`6,912` pages** (`7 -> 17` concurrent resident 400K sessions at `91.56 / 95.73 GiB/chip`, plus Tier-2 Host DDR5 KV offload). Across `4K–393K` (2,560 eval positions), `top1_match = 96.56%`, `ppl_delta = -0.026%`, `kl_div = 0.0216`, and prefill runs at `7,406 tok/s` (`131K`) / `6,551 tok/s` (`393K`).
- **Odd-INT4 (`odd4_u32`) fused MoE kernel speed ([Gate A report](reports/gate_a_odd4_m1_m6_v5p8_20261207.json))**: `0.1844 ms` (`n_tok=8`), `0.2778 ms` (`n_tok=32`), `0.4153 ms` (`n_tok=64`), `0.6509 ms` (`n_tok=160`), and `3.7669 ms` (`n_tok=2048`) — within `1.05x–1.14x` of W4 latency (`1.48x–2.91x` faster than bitplane W3, `2.94x–8.62x` faster than legacy, `min_normal_cosine = 0.999949`).

### 2. Kernel & Single-Step Decode Reference (`W4A8 + int8`, `T=1.0, top_p=1.0`, NO Greedy)

Measured on 4-chip Cloud TPU `v5p-8` (`2026-11-30`, compiled `.so` build; see [BENCHMARK_FINDINGS.md](BENCHMARK_FINDINGS.md)). These are kernel/step timings on `W4A8 + int8`, not completed multi-turn coding sessions:

| Workload (`T=1.0, top_p=1.0`) | Measured Throughput | Step Latency |
|---|---|---|
| **`B=1` Plain Decode (`ctx=128`, no spec dec)** | **`202.5 tok/s`** on-TPU / **`177.8 tok/s`** wall | `4.94 ms` TPU / `5.62 ms` wall |
| **`B=1` Plain Decode (`ctx=16K / 64K / 250K`)** | **`174.7 / 167.2 / 143.3 tok/s`** | `5.72 / 5.98 / 6.98 ms` |
| **`B=1` Tuned DSpark (`depth=7`, `T=1.0`)** | **`385.5 tok/s`** @ E[k]=5 \| **`462.6 tok/s`** @ E[k]=6 | `12.97 ms/step` |
| **`B=24` Tuned DSpark (`depth=7`, `T=1.0`)** | **`73.6 tok/s/user`** \| **`1,767.3 tok/s` agg** @ E[k]=5 | `67.90 ms/step` |
| **`Q=2048` Chunked Prefill (`ctx=0`)** | **`8,497.6 tok/s`** | `241.01 ms` |

The MoE prologue quantizer is **ON by default** across all silicon-verified TP=4 shapes (`T in {24, 32, 48, 64, 96, 128}`, bit-exact `max_abs_diff = 0.0`; set `TORAD_TPU_MOE_PROLOGUE_QUANT=0` to disable). See the [silicon comparison](reports/moe-prologue-v5p-20261204.json) and the [Dec 4–5 coding-turn results](reports/coding-turns-v5p-20261204/README.md).

## Public Prebuilt Binary & Pre-Quantized Checkpoints (`models.torad.ai`)

No credentials or quantization required — both the prebuilt Ubuntu 22.04+ `x86_64` binary (`GLIBC <= 2.35`, commit `5e0783a`) and pre-quantized 4-chip sharded checkpoints (including bundled DSpark drafter, `tokenizer.json`, and content-addressed `mmproj` vision projector) are served over HTTPS:

- **Prebuilt `torad-tpu-serve` binary (`5e0783a`)**:
  - `https://models.torad.ai/releases/torad-tpu-serve/torad-tpu-serve-5e0783a-linux-x86_64.tar.gz` (`sha256: 5aca96df00b0c2fff65f78bde5b6897ed9d1102d2aeb7bf3967862496537e35c`)
  - Latest alias: `https://models.torad.ai/releases/torad-tpu-serve/torad-tpu-serve-linux-x86_64.tar.gz` (also mirrored on `https://packs.torad.ai/releases/torad-tpu-serve/`)
- **Stock non-abliterated Mixed W3/W4 Odd-INT4 checkpoint (`251.16 GiB`, `62.64 GiB/chip` HBM)**:
  - `https://models.torad.ai/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k-20261210`
  - Source: `thinkingmachines/Inkling-2-Small-MXFP8@14f2cb29a5` + native stock `mtp.safetensors` DSpark + stock `mmproj-f7f518e8ebe3b2c1.gguf`. Verified live on `v5p-8` (`57.4s` load from co-located GCS, `62.85 / 95.73 GiB/chip` HBM with `k8v4_for`, `3.00 tok/step` stock DSpark sanity decode).
- **Uncensored W4A8 checkpoint (`uncensored-71d34fecf8`)**:
  - `https://models.torad.ai/models/inkling2/inkling-2-small/uncensored-71d34fecf8/tpu-v5p-w4a8`

## Repository Structure

```text
torad-tpu/
├── BENCHMARK_FINDINGS.md                # Real-silicon TPU v5p-8 benchmark log (Nov 30 – Dec 10)
├── LICENSE                              # Apache License 2.0
├── harness/                             # Local verification helpers (interpret parity, AOT, roofline)
├── models/
│   └── inkling2_small/
│       ├── spec.py                      # Exact 48L Inkling 2 Small dims & TPU v5p-8 constants
│       ├── kernels/
│       │   ├── attention.py             # BlockSpec 400K Far Split-K, SWA Ring, Dual-TC Fused SWA M=1
│       │   ├── cptq_long_context.py     # 200K–400K cross-layer CPTQ/GPTQ calibration & export
│       │   ├── flash_swa_prefill.py     # VMEM Flash-Prefill & SWA Verify Flash kernels
│       │   ├── fused_ops.py             # VMEM AttnRes+RMSNorm, Dual-TC PostConv+Res M=1, DSpark RoPE
│       │   ├── fwht_kv.py               # Native INT4 FWHT & k8v4_for asymmetric KV quantization kernels
│       │   ├── global_attn_concurrent_v4.py # Concurrent global paged attention (INT8 / k8v4_for / INT4)
│       │   ├── ici_overlap.py           # TP ICI collective helpers
│       │   ├── inplace_kv_router.py     # Aliased in-place KV/ShortConv updates & native INT8 48L Router
│       │   ├── moe_mixed_w3w4.py        # Mixed Hot-W4 / Cold-W3 MoE routing & permutation
│       │   ├── moe_w4a8.py              # W4A8 MoE Gate+Up+SiTU / Down / Fused FFN & 1-sort Dedup
│       │   ├── w3a8_odd4_fused_pallas.py # 3-to-4 Odd-INT4 fused Hot-W4/Cold-W3 Pallas MoE kernels
│       │   ├── quest_sparse_kv.py       # Quest & DuoAttention sparse far-KV scoring
│       │   └── sparsecore_moe.py        # 4x SparseCore MoE gather-reduce (`n_tok >= 512`)
│       ├── loader/
│       │   ├── ggml_dequant.py          # Bit-exact GGML Q3_K/Q4_K/Q6_K/Q8_0 dequantizers
│       │   ├── gguf_stream_loader.py    # Zero-disk GCS/HTTPS/local streaming GGUF -> TPU HBM3 loader
│       │   ├── mmproj_loader.py         # Stock & abliterated Inkling2v mmproj GGUF loader (SHA-256 verified)
│       │   ├── safetensors_stream_loader.py # Streaming MXFP8/BF16 safetensors + mtp.safetensors -> TPU W4A8
│       │   └── sharded_checkpoint.py    # Pre-quantized 4-chip W4A8 / Mixed W3/W4 saver & parallel loader
│       ├── vision/
│       │   └── inkling2v.py             # Inkling2v vision encoder & PDF multimodal extractor
│       ├── serving/
│       │   ├── engine.py                # 4-chip TPU v5p-8 engine (plain + fused DSpark depth 0..15)
│       │   ├── scheduler.py             # Zero-bubble async scheduler (SRTF, PrefillStormGuard, VTC)
│       │   ├── http_app.py              # OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` FastAPI app
│       │   ├── cli.py                   # `torad-tpu-serve` CLI entrypoint & env config
│       │   └── ...                      # Prefix cache, Tier-2 DDR5 KV offload, warmup planner, telemetry
│       └── tests/                       # 180 unit + parity test suites (3,528 tests passing in Serving CI)
├── reports/                             # Real-silicon TPU v5p-8 Gate A/B, export, and fleet JSON reports
└── scripts/
    ├── serve.py                         # Source-tree 4-chip TPU v5p-8 server entrypoint
    ├── build_binary.py                  # Source-free Linux x86_64 Cython + ELF tarball packager
    ├── quantize_safetensors_to_tpu.py   # Stage 1: HF Safetensors (`--stock` or uncensored) -> TPU W4A8
    ├── calibrate_and_export_mixed_w3w4_cptq.py # Stage 2: 200K–400K CPTQ -> Mixed W3/W4 Odd-INT4
    └── benchmark.py                     # Concurrent long-context serving benchmark
```

## Quick Commands

Environment: Python 3.12, `jax[tpu]==0.12.1`, `numpy`, `ml_dtypes`, `tokenizers`, `fastapi`, `uvicorn`, `httpx`, `anyio`, `Pillow`, `pypdfium2` (`Cython` for binary builds).

```bash
# 1. Run prebuilt binary (`5e0783a`) against the public non-abliterated Mixed W3/W4 checkpoint
curl -fsSL -o torad-tpu-serve-5e0783a-linux-x86_64.tar.gz \
  https://models.torad.ai/releases/torad-tpu-serve/torad-tpu-serve-5e0783a-linux-x86_64.tar.gz
mkdir -p ~/torad-serve && tar -xzf torad-tpu-serve-5e0783a-linux-x86_64.tar.gz -C ~/torad-serve
sudo -n sysctl -w vm.max_map_count=4194304 >/dev/null 2>&1 || true

export CHECKPOINT="https://models.torad.ai/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k-20261210"
VIRTUAL_ENV=~/tpu_venv ~/torad-serve/torad-tpu-serve/torad-tpu-serve \
  --host 127.0.0.1 --port 8090 --model-id Inkling-2-Small \
  --model "$CHECKPOINT" --kv-mode k8v4_for --max-context 442368 --max-batch-size 32 --draft-depth 7

# 2. Or run directly from source
python -u scripts/serve.py \
  --host 127.0.0.1 --port 8090 --checkpoint-url "$CHECKPOINT" \
  --max-context 442368 --max-batch-size 32 --host-kv-gb 224 --kv-dtype k8v4_for \
  --default-temperature 1.0 --default-top-p 1.0 --draft-depth 7 --no-bench

# 3. Build 100% source-free Linux x86_64 binary bundle (0 .py / .c / .pyc files, GLIBC <= 2.35 on Ubuntu 22.04)
JAX_PLATFORMS=cpu python scripts/build_binary.py --out-dir dist --r2-bucket rig-packs --jobs 16

# 4. Run CPU/interpret unit test suite
JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_max_isa=AVX" pytest -q models/inkling2_small/tests/ \
  --ignore=models/inkling2_small/tests/test_real_silicon_stack.py
```

For real multi-turn coding replays, use [the pinned public inputs](scripts/claude_code_replay_inputs/README.md).
Each client needs a distinct cold history and its actual next turn. The matrix measures queued clients as
well as resident ones, records the peak resident count, and skips a tier it cannot fill. It never pads prompts.

```bash
python scripts/serve.py --bench-matrix --bench-modes dspark --max-context 442368 --host-kv-gb 224 \
  --max-batch-size 32 --draft-depth 7 --kv-dtype k8v4_for --bench-output-tokens 256 \
  --checkpoint-url "$CHECKPOINT" --bench-lengths 200000 280000 380000 --bench-batches 8 23 \
  --bench-traces "$PAIRS"/pairs/*.json "$SUPPLEMENT"/pairs/*.json --bench-out /tmp/coding-matrix.json
```
