# torad-tpu

High-throughput Pallas TPU `v5p` inference engine, Tuned 5L DSpark speculative drafter (configurable depth `0..15`, default `7`), zero-disk streaming GGUF loader, 291K-context multi-tenant continuous-batching HTTP server (OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`), 30-min Host DDR5 KV auto-offload, and source-free Linux `x86_64` binary packager (`torad-tpu-serve`) for **Inkling 2 Small** on **4-chip Cloud TPU `v5p-8`** (TP=4 / EP=4).

## Verified Real-Silicon Performance (`T=1.0, top_p=1.0`, NO Greedy)

Measured on 4-chip Cloud TPU `v5p-8` (`jax 0.12.1`, `libtpu 0.0.53.2`) running the compiled source-free `.so` build described in [BENCHMARK_FINDINGS.md](BENCHMARK_FINDINGS.md). These are kernel and decode results, not timings for completed concurrent coding turns:

| Workload (`T=1.0, top_p=1.0`) | Measured Throughput | Step Latency |
|---|---|---|
| **`B=1` Plain Decode (`ctx=128`, no spec dec)** | **`202.5 tok/s`** on-TPU / **`177.8 tok/s`** wall | `4.94 ms` TPU / `5.62 ms` wall |
| **`B=1` Plain Decode (`ctx=16K / 64K / 250K`)** | **`174.7 / 167.2 / 143.3 tok/s`** | `5.72 / 5.98 / 6.98 ms` |
| **`B=1` Tuned DSpark (`depth=7`, `T=1.0`)** | **`385.5 tok/s`** @ E[k]=5 \| **`462.6 tok/s`** @ E[k]=6 | `12.97 ms/step` |
| **`B=24` Tuned DSpark (`depth=7`, `T=1.0`)** | **`73.6 tok/s/user`** \| **`1,767.3 tok/s` agg** @ E[k]=5 | `67.90 ms/step` |
| **`Q=2048` Chunked Prefill (`ctx=0`)** | **`8,497.6 tok/s`** | `241.01 ms` |

The newer MoE prologue quantizer is **off by default**. `TORAD_TPU_MOE_PROLOGUE_QUANT=1` at process start
opts in for the measured 4D TP4 shapes (64, 96 or 128 tokens); other shapes use the existing kernel.
See the [silicon comparison](reports/moe-prologue-v5p-20261204.json) and the separate
[long coding-turn results](reports/coding-turns-v5p-20261204/README.md).

## Repository Structure

```text
torad-tpu/
├── BENCHMARK_FINDINGS.md                # Real-silicon TPU v5p-8 sweep & benchmark log
├── harness/                             # Local verification helpers (interpret parity, AOT, roofline)
├── models/
│   └── inkling2_small/
│       ├── spec.py                      # Exact 48L Inkling 2 Small dims & TPU v5p-8 constants
│       ├── kernels/
│       │   ├── attention.py             # BlockSpec 291K Far Split-K, SWA Ring, Dual-TC Fused SWA M=1
│       │   ├── flash_swa_prefill.py     # VMEM Flash-Prefill & SWA Verify Flash kernels
│       │   ├── fused_ops.py             # VMEM AttnRes+RMSNorm, Dual-TC PostConv+Res M=1, DSpark RoPE
│       │   ├── fwht_kv.py               # Native INT4 FWHT KV quantization & mixed-precision kernels
│       │   ├── ici_overlap.py           # TP ICI collective helpers
│       │   ├── inplace_kv_router.py     # Aliased in-place KV/ShortConv updates & VMEM-fused Router
│       │   ├── moe_w4a8.py              # W4A8 MoE Gate+Up+SiTU / Down / Fused FFN & 1-sort Dedup
│       │   ├── quest_sparse_kv.py       # Quest & DuoAttention sparse far-KV scoring
│       │   └── sparsecore_moe.py        # 4x SparseCore MoE gather-reduce (`n_tok >= 512`)
│       ├── loader/
│       │   ├── ggml_dequant.py          # Bit-exact GGML Q3_K/Q4_K/Q6_K/Q8_0 dequantizers
│       │   ├── gguf_stream_loader.py    # Zero-disk GCS/HTTPS/local streaming GGUF -> TPU HBM3 loader
│       │   └── sharded_checkpoint.py    # Pre-quantized 4-chip W4A8/W8A8 GCS saver & parallel-stream loader
│       ├── serving/
│       │   ├── engine.py                # 4-chip TPU v5p-8 engine (plain + fused DSpark depth 0..15)
│       │   ├── scheduler.py             # Zero-bubble async scheduler (SRTF, 4:1 pacing, VTC, off-thread detok)
│       │   ├── http_app.py              # OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` FastAPI app
│       │   ├── cli.py                   # `torad-tpu-serve` CLI entrypoint & env config
│       │   ├── batched_prefill_driver.py # Coalesced multi-session `(B=4, Q∈{256,512})` prefill driver
│       │   ├── chat_format.py           # Inkling 2 prompt renderer & incremental reasoning/tool parser
│       │   ├── prefix_cache.py          # SHA-256 1024-token page prefix cache (leaf-first LRU)
│       │   ├── quest_and_h2d_bridge.py  # Batched H2D page restore (`_cap=16`) & Quest/DuoAttention KV bridge
│       │   ├── session_parking.py       # Multi-turn sub-page tail snapshots & pinned system prompts
│       │   ├── tiered_kv_manager.py     # 30-min idle Host DDR5 KV auto-offload & transparent restore
│       │   ├── turn_continuity.py       # Zero-waste multi-turn BPE prefix continuity & cached token alignment
│       │   ├── fair_batch_prefill.py    # VTC multi-tenant fairness & ragged batch prefill packing
│       │   ├── admission.py             # Prefix-aware long-context KV page admission control
│       │   ├── adaptive_spec.py         # Confidence-gated adaptive speculative verification
│       │   ├── prefill_ici.py           # Stdlib-only `LIBTPU_INIT_ARGS` bootstrap & padded prefill helpers
│       │   └── scan_pipeline.py         # Adaptive `outer_unroll` policy & async boundary snapshotter
│       └── tests/                       # 25 focused unit + real-silicon test suites
└── scripts/
    ├── serve.py                         # Production 4-chip TPU v5p-8 server entrypoint
    ├── build_binary.py                  # Source-free Linux x86_64 Cython + ELF tarball packager
    ├── benchmark.py                     # Concurrent 250K–291K Messages serving benchmark
    └── claude_code_workload.py          # Reproducible 250K+ coding-history fixtures
```

## Quick Commands

Environment: Python 3.12, `jax==0.12.1`, `libtpu==0.0.53.2`, `fastapi`, `uvicorn`, `tokenizers`, `Cython`.

```bash
# 1. Run test suite (CPU/interpret unit tests)
JAX_PLATFORMS=cpu pytest -q models/inkling2_small/tests/ --ignore=models/inkling2_small/tests/test_real_silicon_stack.py

# 2. Run the public pre-quantized checkpoint (it includes DSpark and the tokenizer).
export CHECKPOINT=https://models.torad.ai/models/inkling2/inkling-2-small/uncensored-71d34fecf8/tpu-v5p-w4a8
python -u scripts/serve.py \
  --host 127.0.0.1 --port 8090 --checkpoint-url "$CHECKPOINT" \
  --max-context 442368 --max-batch-size 32 --host-kv-gb 224 --kv-dtype int8 \
  --default-temperature 1.0 --default-top-p 1.0 --draft-depth 7 --no-bench

# 3. Build 100% source-free Linux x86_64 binary bundle (0 .py / .c / .pyc files)
JAX_PLATFORMS=cpu python scripts/build_binary.py --out-dir dist --r2-bucket rig-packs --jobs 16

# 4. Alternatively, run the bundle built above. A published bundle can predate the HTTP loader fix.
# Use the same Python library and standard library as the TPU environment. In uv-managed
# CPython, modules such as math are built into that library, not provided as separate .so files.
export VIRTUAL_ENV=~/tpu_venv
export TORAD_TPU_PYTHON_HOME="$("$VIRTUAL_ENV/bin/python" -I -c 'import sys; print(sys.base_prefix)')"
LD_LIBRARY_PATH="$TORAD_TPU_PYTHON_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" dist/torad-tpu-serve/torad-tpu-serve \
  --host 127.0.0.1 --port 8090 --model "$CHECKPOINT" --host-kv-gb 224

# 5. Smoke-test streaming with generated standard-library source (not a real coding replay)
python scripts/serve.py --bench-matrix --bench-out /tmp/live_matrix.json
```

For real multi-turn coding replays, use [the pinned public inputs](scripts/claude_code_replay_inputs/README.md).
Each client needs a distinct cold history and its actual next turn. The matrix measures queued clients as
well as resident ones, records the peak resident count, and skips a tier it cannot fill. It never pads prompts.

```bash
python scripts/serve.py --bench-matrix --bench-modes dspark --max-context 442368 --host-kv-gb 224 \
  --max-batch-size 32 --draft-depth 7 --kv-dtype int8 --bench-output-tokens 256 \
  --checkpoint-url "$CHECKPOINT" --bench-lengths 200000 280000 380000 --bench-batches 8 23 \
  --bench-traces "$PAIRS"/pairs/*.json "$SUPPLEMENT"/pairs/*.json --bench-out /tmp/coding-matrix.json
```
