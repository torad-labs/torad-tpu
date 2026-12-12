# Architecture Overview

`torad-tpu` is a JAX + Pallas TPU serving engine purpose-built for **Inkling 2 Small** (48-layer hybrid SWA/Global + ShortConv + Attention-Residual MoE with 384 experts, top-8 routing, `D=4608`, `I=2304`, `V=201,024`) on a **4-chip Cloud TPU `v5p-8`** (`TP=4 / EP=4`, `95.73 GiB HBM3/chip`, `64 MiB VMEM/TensorCore`, `4` SparseCores/chip).

## High-Level Dataflow

```text
OpenAI (/v1/chat/completions) / Anthropic (/v1/messages)
        │  (off-loop tokenization, vision/PDF Inkling2v encoding, prefix-cache lookup)
        ▼
AsyncLiveTPUv3Scheduler (SRTF prefill + PrefillStormGuard + 1-step async lookahead)
        │  (zero live XLA compiles under _exec_lock; background shape warmer)
        ▼
LiveTPUv3Engine (4-chip TPU v5p-8, TP=4 / EP=4, native bf16 ICI all-reduce)
  ├── 40 Sliding-Window Attention layers  ──► swa_fused_q8_pallas_v3 / swa_ring_verify_flash_pallas_v3
  ├──  8 Global Paged Attention layers    ──► global_paged_attention_concurrent_v4 (INT8 / k8v4_for / INT4)
  ├── 48 MoE FFN layers (384 experts)     ──► Native INT8 Router + Odd-INT4 Hot-W4/Cold-W3 Pallas MoE
  ├──  5-Layer Tuned DSpark Drafter       ──► On-device draft K(B) -> verify K(B)+1 -> accept -> scatter
  └──  3-Tier KV Hierarchy                ──► HBM3 (6,912 pages) <-> Host DDR5 (224 GiB) <-> Optional NVMe
```

## Startup

The source launcher and packaged CLI use [one parser](../models/inkling2_small/serving/cli.py)
and a validated [ServerConfig](../models/inkling2_small/serving/config.py).
[Startup](../models/inkling2_small/serving/startup.py) sets TPU flags before importing JAX,
loads the model and vision projection before sizing KV, warms the engine, and starts the HTTP service.
Source benchmarks reuse that runtime rather than constructing another engine.

## Core Subsystems

### 1. Mixed W3/W4 Odd-INT4 (`odd4_u32`) MoE Kernels
- **Hot/Cold expert split (`E_hot=64`, boundary layers `0, 1, 46, 47` kept W4)**: 200K–400K long-context CPTQ/GPTQ calibration ([cptq_long_context.py](../models/inkling2_small/kernels/cptq_long_context.py)) permutes the 64 hottest experts per middle layer into full `W4` (`~60.6%` of all routed tokens) and packs the remaining 320 cold experts into 3-bit **Odd-INT4 (`odd4_u32`)** weights ([w3a8_odd4_fused_pallas.py](../models/inkling2_small/kernels/w3a8_odd4_fused_pallas.py)).
- **HBM3 savings**: Drops model footprint from `73.99 GiB/chip` (`W4A8`) to **`62.63 GiB/chip`** (`-45.44 GiB` across 4 chips) while staying within `1.05x–1.14x` of pure `W4` kernel latency (`1.48x–2.91x` faster than bitplane W3).
- **Routing & prefill**: All 48 MoE routers run as a single fused native `INT8` Pallas kernel ([inplace_kv_router.py](../models/inkling2_small/kernels/inplace_kv_router.py)); prefill (`n_tok >= 512`) uses 4x SparseCore gather-reduce ([sparsecore_moe.py](../models/inkling2_small/kernels/sparsecore_moe.py)).

### 2. Asymmetric Global KV (`k8v4_for`) & Concurrent Paged Attention
- Global attention layers store keys at **INT8** and values at **Frame-of-Reference + Fast Walsh-Hadamard Transform INT4 (`k8v4_for`)** ([fwht_kv.py](../models/inkling2_small/kernels/fwht_kv.py)), keeping an exact BF16 near window while shrinking far pages.
- Combined with Mixed W3/W4 weights, HBM3 global KV capacity jumps from `3,136` to **`6,912` 1024-token pages** (`7 -> 17` concurrent resident 400K sessions at `91.56 / 95.73 GiB/chip`).
- Decode and speculative verify dispatch `global_paged_attention_concurrent_v4` ([global_attn_concurrent_v4.py](../models/inkling2_small/kernels/global_attn_concurrent_v4.py)) with Stage-2 `INT8-QK + BF16-PV`, adaptive `w256`/`w512` chunks, and sanitized-index bounds-check elision.

### 3. On-Device 5-Layer Tuned DSpark Speculative Decoding
- All 5 DSpark drafter layers run inside the same fused XLA step as target verification: `w8a8_dense_pallas_v3`, VMEM RoPE (`dspark_qk_rms_rope_v3`), two-way online/paged attention, and batched Zero-Z Gumbel Markov sampling over the full 201K vocabulary.
- Batch-adaptive draft depths (`{1:7, 2:7, 4:7, 8:7, 16:7, 32:4}`) plus `AdaptiveVerifyControllerV3` dynamically trim low-confidence tail tokens; stop tokens are clamped on-device before KV/ShortConv/DSpark scatter with zero host-TPU syncs.

### 4. Scheduler, Prefix Cache & 3-Tier KV Offload
- **Zero live compilation**: [warmup_planner.py](../models/inkling2_small/serving/warmup_planner.py) declares every reachable prefill/commit/decode shape. Foreground boot compiles only 7 core shapes; live traffic pads into warm shapes while [background_warmer.py](../models/inkling2_small/serving/background_warmer.py) finishes the rest.
- **Anti-starvation (`PrefillStormGuard`)**: Heavy cold-prefill bursts cap prefill share (`0.45` backlog / `0.25` steady), guarantee `>= 2` decode steps between heavy prefill slices, and keep streaming sessions smooth (`icl_p95 ~ 31–33 ms` at `c=23–32`).
- **3-tier KV lifecycle**: Leaf-first SHA-256 1024-token page prefix cache in HBM3, asynchronous write-through & 30-minute idle offload to Host DDR5 (`--host-kv-gb`, default `224 GiB`), and optional Tier-3 NVMe spill (`--kv-disk-cache-dir`).

### 5. Source-Free Binary Packaging (`torad-tpu-serve`)
- [scripts/build_binary.py](../scripts/build_binary.py) compiles the runtime modules via Cython + `gcc -O3 -shared -fPIC` + `strip`, embeds `libpython3.12` in a native ELF launcher with baked `v5p` `LIBTPU_INIT_ARGS`, bundles `GLIBC <= 2.35` wheels, and emits deterministic tarballs + `SHA256SUMS`.
