# torad-tpu

Custom Pallas TPU `v5p` kernel suite, DSpark speculative drafter, v2 compressed GGUF weight packer, 291K+ active-only continuous-batching HTTP server, source-free Linux `x86_64` release binary (`torad-tpu-serve`), hyperparameter autotuner, and `$0` verification harness for **Inkling 2 Small** on **4-chip TPU `v5p-8`** (TP=4 / EP=4).

## Layout

```text
torad-tpu/
├── harness/                         # $0 local verification (interpret mode, Mosaic AOT, roofline)
├── models/
│   └── inkling2_small/
│       ├── spec.py                  # Exact dims + 4-chip TPU v5p-8 HBM3 budget
│       ├── decoder_layer.py         # Single-layer decode parity + roofline
│       ├── model.py                 # Full 48-layer TP=4/EP=4 shard_map model + fused QKV Mega-GEMM
│       ├── dspark.py                # 5-layer DSpark drafter, Markov head & mtp.safetensors loader
│       ├── spec_decode.py           # Bit-exact 8-token sconv/KV heterogeneous rollback
│       ├── ref/                     # Pure-JAX references + /maxkernel (computation/get_inputs)
│       ├── kernels/                 # 57 exported Pallas TPU v5p kernels:
│       │                            #   - MoE 3.5b Gate+Up+SiTU, 4.5b G=32 Down, INT8 Dense & QKV Mega-GEMM
│       │                            #   - Zero-DMA ragged tile_m=16 verify-8 MoE banks & INT8 ICI wire AR
│       │                            #   - Block AttnRes, Attn Prologue, Static Layer SConv
│       │                            #   - 291K+ INT8 / FWHT-INT4 / K8V4 Split-K, SWA Ring, Chunked Prefill
│       │                            #   - Shared-Prefix INT8, 291K Quantized Spec-Verify, DSpark BiDir RoPE
│       │                            #   - Tuned block sizes registry (`tuned_block_sizes.py`)
│       ├── packer/                  # v1 & v2 compressed streaming GGUF -> 4-chip v5p safetensors packer
│       ├── serving/                 # Continuous-batching engine, Radix prefix cache, Host-RAM swapper,
│       │                            # 4-part SHA-256 291K prefix bundles, pow2 XLA bucketer, Rust BPE
│       │                            # tokenizer adapter, and configurable FastAPI/Uvicorn `server_cli`
│       └── tests/                   # 25 test suites (race-checked interpret parity + Mosaic v5p AOT)
└── scripts/
    ├── build_binary.py              # Source-free Linux x86_64 Cython + `.jexp` ELF tarball packager
    ├── v5p_autotune.py              # 152-config AOT-pruned TPU v5p hyperparameter + XLA/ICI flag sweeper
    └── v5p_bench.py                 # Cloud TPU v5p-8 readiness, MaxKernel registration & bench CLI
```

## Quick Commands

Python environment (`/home/marcos/maxkernel_venv`, `jax==0.11.0`, `libtpu==0.0.47`, `Cython`, `fastapi`, `uvicorn`, `tokenizers`, `safetensors`, `xprof`):

```bash
# 1. Run full $0 local verification suite (430+ tests)
~/maxkernel_venv/bin/pytest -v -s

# 2. Build 100% source-free Linux x86_64 release tarball (0 .py / .c / .pyc files)
~/maxkernel_venv/bin/python scripts/build_binary.py --out-dir dist --jobs 4

# 3. Run direct-GGUF v3 server on 4-chip TPU v5p-8 (reads local .gguf OR https:// URL directly — zero pre-pack!)
./dist/torad-tpu-serve/torad-tpu-serve \
  --host 172.17.0.1 \
  --port 8090 \
  --max-context 294912 \
  --max-batch-size 32 \
  --global-kv-pages 1280 \
  --kv-mode int8 \
  --model /mnt/weights/Inkling-2-Small-abliterated-Q3_K_M.gguf \
  --dspark /mnt/weights/dspark_tuned.gguf \
  --tokenizer /mnt/weights/tokenizer.json

# (Also supports v2 pre-packed shard directories and --mock CPU smoke mode; all flags accept TORAD_TPU_* env vars.)

# 4. Pack real GGUF into 4-chip v2 compressed TPU v5p shards (4.5-bpw MoE Down + INT8 Dense)
~/maxkernel_venv/bin/python -m models.inkling2_small.packer.v2_compressed_packer \
  /path/to/Inkling-2-Small-abliterated-e4853745-Q3_K_M-imatrix.gguf \
  /path/to/v5p_v2_shards --num-chips 4 --verify

# 5. Live TPU v5p-8 hyperparameter + 4-chip ICI flag autotuning (~9.7 min)
~/maxkernel_venv/bin/python scripts/v5p_autotune.py --run-live
~/maxkernel_venv/bin/python scripts/v5p_autotune.py --sweep-xla-flags
```

## Measure Claude Code serving at 250K+ context

Run on a dedicated four-device v5p-8. The benchmark invokes the production streaming
`/v1/messages` handler, tokenizer, scheduler and real weights in process; it does not start a
listener or send requests to an external endpoint.

```bash
~/maxkernel_venv/bin/python scripts/serve_live_v3_tpu.py --bench-matrix --bench-out /tmp/live_v3_matrix.json
```

The default cold histories are **at least 250,000 and 291,000 rendered tokens**, with **1 and 4
simultaneous clients**. Each workspace has a different first page and a sequence of Read tool
calls with actual Python standard-library source as results. Histories end at a whole tool
result; JSON records the exact input size. The next turn appends an assistant tool call and
a new result, not an identical replay. These are reproducible coding fixtures, not customer traces.

For workload-specific measurements, supply **sanitized local** JSON files, one independent
session per client. Each file has `cold` and `followup` keys containing Anthropic Messages
request bodies. The follow-up must extend the original messages, and both must reach 250,000
tokens with this model's tokenizer. No padding, truncation or duplication of captures occurs.
Only timings, counts and stop reasons go in the report. Never include credentials or HTTP headers.

```bash
~/maxkernel_venv/bin/python scripts/serve_live_v3_tpu.py --bench-matrix --bench-traces session-a.json session-b.json --bench-batches 1 2 --bench-out /tmp/live_v3_captures.json
```

- **User latency:** TTFT starts at simultaneous arrival and ends at the first nonempty text,
  thinking or tool output. It includes rendering, tokenization, admission, prefill and
  scheduling, but not network/TLS. `stream_gap_p95_ms` measures gaps between visible stream
  events. Separately, `scheduler_itl_p95_ms` times each emitted token at the scheduler and
  `decode_tok_s_per_stream` excludes time before its first token. Time to completion is recorded
  per request. End-to-end throughput is actual API output tokens divided by cohort wall time.
- **Cache and sampling:** each plain/DSpark trial starts with an empty prefix cache, then
  serves the follow-up wave without clearing it. `matched_prefix_tokens` is observed reuse
  across the wave, not the theoretical shared prefix. Sampling follows serving defaults
  (or the capture's settings); EOS/tool stops apply. `--bench-output-tokens` defaults to 256.
- **Capacity:** `--bench-batches` means clients, not guaranteed resident batches. At 1,280
  1,024-token pages and a 256-token output budget, at most five independent 250K or four
  291K contexts fit. Use `--bench-batches 1 4 8` to measure queueing under overload. The
  report distinguishes a conservative uniform-length capacity estimate from observed peak
  resident sessions. A request that cannot fit by itself is reported, never shortened.
- **Compilation:** both first-use latency and compile-or-load time are retained. If either
  wave compiles, the cold/follow-up pair runs once more with fresh KV state and the existing
  executable cache. Only waves without compilation get a steady-state throughput number.
