# Inkling 2 Small on Cloud TPU v5p-8 (`torad-tpu`) — Benchmark Spec & Real-Silicon Findings

## 1. Production 400K Mixed W3/W4 Odd-INT4 + `k8v4_for` Results (Dec 6–10, 2026)

All production measurements run on **4-chip Cloud TPU `v5p-8`** (`TP=4 / EP=4`, `95.73 GiB HBM3/chip` @ `2,765 GB/s/chip`, `jax 0.12.1`, `libtpu 0.0.53.x`) with physical `max_context = 442,368` (`409,600` advertised + `32K` compaction headroom), asymmetric global KV (`k8v4_for`: INT8 keys + Frame-of-Reference FWHT-INT4 values), and Tuned 5L DSpark speculative decoding (`depth=7`, adaptive verify):

### 1.1 Concurrent 200K–380K Agentic Coding Fleet (`c=23` & `c=32`, Dec 8, Commit `2f517a2`)

Measured on multi-turn tool-use coding sessions against the Odd-INT4 Mixed W3/W4 + `k8v4_for` checkpoint ([c=23 JSON](reports/agentic-fleet-200k-380k-odd4-k8v4-c23.json), [c=23 metrics](reports/agentic-fleet-200k-380k-odd4-k8v4-c23-metrics.json), [c=32 JSON](reports/agentic-fleet-200k-380k-odd4-k8v4-c32.json), [c=32 metrics](reports/agentic-fleet-200k-380k-odd4-k8v4-c32-metrics.json)):

| Metric | `c=23` Fleet | `c=32` Fleet |
|---|---|---|
| **Completed / Error Turns** | `92 / 92` (`0` errors) | `128 / 128` (`0` errors) |
| **Max Session Context** | `392,239 tok` | `392,176 tok` |
| **Total Wall Time** | `496.1 s` | `673.1 s` |
| **Cached-Turn TTFT p50 / p95** | **`2.46 s`** / `6.24 s` | **`2.53 s`** / `5.96 s` |
| **Cold-Turn TTFT p50 / p95** | `179.9 s` / `408.3 s` | `285.5 s` / `574.3 s` |
| **Prefix Cache Hit Rate (cached turns / all)** | **`99.15%`** / `89.63%` | **`99.18%`** / `90.13%` |
| **Per-Stream Decode p50 / p10** | **`180.5 tok/s`** / `125.0 tok/s` | **`191.4 tok/s`** / `118.0 tok/s` |
| **Active Aggregate Decode / Prefill** | `195.8 tok/s` / `5,585.2 tok/s` | `190.2 tok/s` / `5,442.3 tok/s` |
| **Inter-Chunk Latency p95** | `30.9 ms` | `33.0 ms` |
| **Tuned DSpark Mean Accepted** | **`3.79 tok/step`** (`4,218` steps) | **`3.88 tok/step`** (`9,260` steps) |
| **Valid Tool Calls / Empty Replies** | `97 / 97` (`100%`) / `0` | `140 / 140` (`100%`) / `0` |

### 1.2 HBM3 Capacity & 400K Logit Parity (Gate B, Dec 6, [gate_b_p1_odd4_400k_20261206.json](reports/gate_b_p1_odd4_400k_20261206.json))

| Configuration | Model HBM / Chip | Global KV Pages (1024 tok) | Concurrent Resident 400K Sessions (HBM3) | Prefill (`131K` / `393K`) |
|---|---|---|---|---|
| **Baseline `W4A8 + int8`** | `73.99 GiB` | `3,136` | `7` | `8,214` / `7,197 tok/s` |
| **`W4A8 + k8v4_for`** | `74.54 GiB` | `3,904` | `9` | `8,224` / `7,191 tok/s` |
| **Production `Mixed W3/W4 Odd-INT4 + k8v4_for`** | **`62.63 GiB`** (`-45.44 GiB` total) | **`6,912`** | **`17`** (`2.43x`, `91.56 / 95.73 GiB`) | `7,406` / `6,551 tok/s` |

- **Overall `4K–393K` parity vs `W4A8 + int8` (2,560 eval positions)**: `top1_match = 96.56%`, `ppl_delta = -0.026%` (`2.3865 -> 2.3859`), `kl_div = 0.0216`, `logit_cosine = 0.9889`.

### 1.3 Odd-INT4 (`odd4_u32`) Fused Hot-W4 / Cold-W3 MoE Kernel Speed (Gate A M1–M6, Dec 7, [gate_a_odd4_m1_m6_v5p8_20261207.json](reports/gate_a_odd4_m1_m6_v5p8_20261207.json))

Hardware parity vs legacy reference: `min_normal_cosine = 0.999949`, `min_cancellation_cosine = 0.998851` (`gate_a_passed: true`).

| `n_tok` | `W4` Reference | Legacy Mixed W3/W4 | Bitplane W3/W4 | **Odd-INT4 Fused (`odd4_u32`)** | vs W4 | Speedup vs Bitplane / Legacy |
|---|---|---|---|---|---|---|
| `1` | `0.1891 ms` | `1.0359 ms` | `0.1931 ms` | **`0.2093 ms`** | `1.107x` | `0.92x` / `4.95x` |
| `8` | `0.1712 ms` | `1.3738 ms` | `0.2727 ms` | **`0.1844 ms`** | `1.077x` | **`1.48x`** / **`7.45x`** |
| `32` | `0.2637 ms` | `2.3936 ms` | `0.7382 ms` | **`0.2778 ms`** | `1.053x` | **`2.66x`** / **`8.62x`** |
| `64` | `0.3957 ms` | `3.3689 ms` | `1.1887 ms` | **`0.4153 ms`** | `1.050x` | **`2.86x`** / **`8.11x`** |
| `160` | `0.5819 ms` | `4.6501 ms` | `1.8927 ms` | **`0.6509 ms`** | `1.119x` | **`2.91x`** / **`7.14x`** |
| `2048` | `3.2956 ms` | `11.0685 ms` | `8.3633 ms` | **`3.7669 ms`** | `1.143x` | **`2.22x`** / **`2.94x`** |

### 1.4 Stock Non-Abliterated `Inkling-2-Small-MXFP8` Export & Live Check (Dec 10, Commit `5e0783a`)

- **Public checkpoint (`models.torad.ai`)**: `https://models.torad.ai/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k-20261210` (`251.16 GiB`, `351` objects; `62.64 GiB/chip` model HBM, `mean_hot_route_coverage = 0.606`, native stock `mtp.safetensors` DSpark + content-addressed stock `mmproj-f7f518e8ebe3b2c1.gguf`).
  - **Stock checkpoint export report**: [cptq_p1_odd4_400k_stock_official_14f2cb29a5_20261210.json](reports/cptq_p1_odd4_400k_stock_official_14f2cb29a5_20261210.json).
- **Live TPU `v5p-8` sanity check**: loaded `268.99 GB` in `57.4 s` (`4,688 MB/s` from co-located GCS), initialized `LiveTPUv3Engine` (`kv_mode=k8v4_for`, `chip0_HBM = 62.85 / 95.73 GiB`), verified bundled stock `mmproj` SHA-256 (`f7f518e8ebe3b2c1...`), and ran 16 fused speculative decode steps at `3.00 tok/step`. (A separate `c=23`/`c=32` fleet benchmark on the stock checkpoint has not yet been run; the fleet numbers in Section 1.1 are from the identically-shaped abliterated Odd-INT4 checkpoint.)

---

## 2. Historical W4A8 + INT8 Microbenchmark Specification & Wave A/B/C Baseline (Nov 30, 2026)

Non-greedy stochastic microbenchmarks (`temperature=1.0, top_p=1.0`, Thinking Machines' recommended sampling for Inkling 2 Small) measured on 4-chip Cloud TPU `v5p-8` (`TP=4 / EP=4`, `95 GiB HBM3/chip`, `2` TensorCores/chip, `64 MiB VMEM/TC`, `1 MiB SMEM/TC`, `4` SparseCores/chip, `4,800 Gbps` 3D-torus ICI) with `W4A8 + int8` KV up to `291K` context:

- **Primary serving microbenchmark suite** (reported in **tok/s**, never greedy):
  1. `B=1` plain decode (`no spec dec`) at `ctx = 128, 16K, 64K, 200K, 256K`
  2. `B=1` Tuned DSpark (`T=1.0, top_p=1.0`) steady-state emitted `tok/s` and `E[k]` on real 48L weights
  3. `B=24` Tuned DSpark (`T=1.0, top_p=1.0`) per-user & aggregate `tok/s` (note: synthetic all-ones `lm_head` benchmarks MUST pass `enable_adaptive_verify=False`, otherwise `conf = 1/V = 5e-6` artificially trims `Q=8 -> 1`)
  4. `Q=2048` chunked prefill `tok/s` at `ctx = 0, 16K, 64K, 250K` (synchronous via `jax.block_until_ready(eng.gkv.k_pages)`)
  5. Cold vs warm `V3PagePrefixCache` TTFT on multi-turn agentic prompts
- **Public HTTPS Sharded Checkpoints (`models.torad.ai`)**:
  - Stock non-abliterated Mixed W3/W4 Odd-INT4: `https://models.torad.ai/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k-20261210`
  - Uncensored W4A8: `https://models.torad.ai/models/inkling2/inkling-2-small/uncensored-71d34fecf8/tpu-v5p-w4a8`

### 2.1 Verified Real-Silicon TPU `v5p-8` Hyperparameter Sweep Winners (Banked ON by Default, Commit `a0ac672`)

Every change below was measured directly on 4-chip Cloud TPU `v5p-8` (`jax 0.12.1`, `libtpu 0.0.53.2`) and banked into defaults with zero env-flag sprawl:

| Subsystem / Knob | Previous Default | Real-Silicon Winner (Banked) | Measured Impact on `v5p-8` |
|---|---|---|---|
| **W4A8 MoE Gate+Up & Down Tiles** (`moe_w4a8.py`) | `gu_bk=1536, dn_bn=1152` | **`gu_bk=2304, dn_bn=2304`** (`split_q2`, exact 2 TC) | **`-8.78 ms`** on `B=24` (`58.13 -> 49.35 ms`), **`-73.98 ms`** on `Q=2048` prefill (`423.14 -> 349.16 ms`) |
| **W4A8 MoE Fused FFN Gate & Tiles** (`moe_w4a8.py`, `engine.py`) | `n_tok <= 16`, `bk=768, bi=768, bn=2304` | **`n_tok == 1` ONLY**, **`bk=1536, bi=2304, bn=2304`** | **`-3.93 ms`** on `B=1` verify-8, **`-7.22 ms`** on `B=2` verify-8, faster `B=1` plain (`215.1 -> 210.6 us`) |
| **4-Chip `W_o` & MoE ICI Wire + Chunking** (`engine.py`) | `ici_wire_mode="auto"` (`fp8_e4m3`), `chunks=2/4` | **Native `bf16` `lax.psum`, `num_chunks=1`** across all `M=1..2048` | **`-2.64 ms`** on `B=24` (`295.8 -> 259.2 us/L`), **`-12.6 ms`** on `Q=2048` prefill (`695.8 -> 489.6 us/L`), zero FP8 wire error |
| **XLA VMEM / `LIBTPU_INIT_ARGS`** (`prefill_ici.py`) | `megacore_vmem60m` (`--xla_tpu_scoped_vmem_limit_kib=61440`) | **`megacore_ag_dp_full`** (no `61440` scoped cap -> leaves 64 MiB VMEM unstarved for XLA MSA!) | **`-1.24 ms` per 6L (`~10 ms` across 48L)** on `B=24` (`16.011 -> 14.769 ms/6L`), faster `B=1` plain & DSpark |
| **Donated In-Place KV Updates** (`inplace_kv_router.py`, `engine.py`) | `tr=8` (halted at `Q>=32` on `int8`), Pallas for all `Q` | Physical TPU tile height **`tr=32` (`int8`) / `64` (`int4`)**; Pallas for GKV `n_tok<=256` & SWA `n_tok<=16`, XLA bulk scatter above | Fixed `BoundsCheck` hardware halt; keeps `1.3-1.8x` Pallas win on `B=1` while saving **`-2.0 ms`** on `B=24` & **`-49.0 ms`** on `Q=2048` prefill |
| **4x SparseCore MoE Gather-Reduce** (`moe_w4a8.py`, `sparsecore_moe.py`) | TensorCore VPU gather at all `n_tok` | **SparseCore gated at `n_tok >= 512`** (`0.0000` max diff) | **`+1.38 ms`** at `Q=512`, **`+7.46 ms`** at `Q=2048` across 48L (TC stays faster at `T=192` by `4.0 ms`) |
| **Decode Outer Scan Unroll & Page Buckets** (`scan_pipeline.py`, `engine.py`) | `outer_unroll=2`, `PAGE_BUCKETS=(16,32,64,128,256,288)` | **`outer_unroll=8`** on `B<8` decode, `outer_unroll=1` on `B>=8`/prefill + persistent JAX compile cache | Recovered `+12%` `B=1` regression (`while.162`); **`0` mid-session recompiles** across full context |
| **Packed 64-Col Mega-GEMMs + Single-MXU DSpark Commit** (`engine.py`) | 64 extra FP32 `w_sink`/`conv_proj` GEMMs + `301 MB` `taps.astype(f32)` copy | Packed `(3840, 3328, 384)` Mega-GEMMs + 1 BF16->FP32 MXU `fuse_alpha` matmul | `B=1` plain jumped `68.8 -> 78.6 tok/s` (`+14.2%`, `10.95 ms` on-TPU, `0.005 ms` exposed ICI!) |
| **Zero-Relayout Global KV Page Gather** (`flash_swa_prefill.py`, `attention.py`) | XLA `k_pages[layer_idx][p]` propagated `{4,2,3,1,0}` transpose across full 5D KV pool | **`gather_global_kv_pages_pallas_v3`** Mosaic DMA matching `BlockSpec` `(1,1,1,1024,128)` / `(1,1,1,8,1024)` | Eliminated `14.25 GiB` `k/v_pages` + `1.78 GiB` `k/v_scales` full-pool HBM copies (`104.57G` OOM -> **`90.98G / 95.73G`** at full `3,648` pages!) |

### 2.2 Verified Wave A/B/C + Compiled Source-Free Binary Numbers (2026-11-30, `W4A8 + int8`, `T=1.0, top_p=1.0`, NO Greedy)

Measured on 4-chip Cloud TPU `v5p-8` (`jax 0.12.1`, `libtpu 0.0.53.2`) running directly from the compiled source-free ELF `.so` bundle (`torad-tpu-serve`, `0` `.py`/`.c` files), with all optimizations ON by default:

| Workload (`T=1.0, top_p=1.0`) | Pre-Wave-C Baseline | Wave A/B/C + Binary (Banked Defaults) | Gain |
|---|---|---|---|
| **`B=1` Plain Decode `ctx=128`** (NO spec dec) | `9.16 ms` wall (`109.2 tok/s`) / `8.45 ms` TPU (`118.3 tok/s`) | **`4.94 ms` on-TPU (`202.5 tok/s`)** / **`5.62 ms` wall (`177.8 tok/s`)** | **`+71.2%` TPU / `+62.8%` wall** |
| **`B=1` Plain Decode `ctx=16K / 64K / 250K`** | — | **`5.72 / 5.98 / 6.98 ms`** (**`174.7 / 167.2 / 143.3 tok/s`**) | Sub-`7 ms` at `250K` ctx |
| **`B=1` DSpark (`depth=7`, `T=1.0`)** | `~24.0 ms` (`~208 tok/s` @ E[k]=5) | **`12.97 ms/step`** (**`385.5 tok/s`** @ E[k]=5 \| **`462.6 tok/s`** @ E[k]=6) | **`~1.85x` faster** |
| **`B=24` DSpark (`depth=7`, `T=1.0`)** | `~105+ ms` (`~1,140 tok/s` agg @ E[k]=5) | **`67.90 ms/step`** (**`73.6 tok/s/user`** \| **`1,767.3 tok/s` agg** @ E[k]=5) | **`+55%` agg throughput** |
| **`Q=2048` Chunked Prefill (`ctx=0`)** | `349.2 ms` (`5,865 tok/s`) | **`241.01 ms`** (**`8,497.6 tok/s`**) | **`+44.9%` prefill speed** |

#### Key Banked Default Wins in Wave A/B/C (plus Dec 6–10 Follow-Ups)
- **VMEM-fused Native INT8 Router (`router_matmul_sigmoid_topk_pallas_v3`)**: `x @ router_w + sigmoid + bias + 8-pass top-8 + norm` in 1 Pallas kernel (`0.293 ms` across 48L, quantized once at TPU load time).
- **End-to-End Dual-TC Fused SWA M=1 (`swa_fused_m1_pallas_v3`)**: fuses SWA prologue + K/V ShortConv + Q/K/R L2-clip + V RMSNorm + INT8 KV quant/dequant + 5D direct ring DMA + `pltpu.roll` rel_bias + sigmoid gate across all 40 SWA layers in **`0.121 ms`** (`3.03 us/L`).
- **Dual-TC Fused Post-Conv + Residual (`post_conv_res_m1_pallas_v3`)**: bit-exact (`0.000000` err) across all 96 post-convs for `B=1, Q=1` (`0.167 ms` total).
- **1-Sort Prefix-Sum MoE Dedup (`w4a16_moe_tp4_small_dedup_pallas`)**: replaces 2nd argsort with `cumsum` + sentinel scatter (`96x -> 48x %sort` on DSpark verify).
- **Concurrent Global Paged Attention (`global_paged_attention_concurrent_v4`)**: Stage-2 `INT8-QK + BF16-PV` with adaptive `w256`/`w512` chunks, exact BF16 Stage-1/Near, and sanitized-index bounds-check elision across `int8`, `k8v4_for`, and `int4` pools.
- **Pre-Packed 4-Chip Sharded Checkpoints (`torad-tpu-sharded-v1`)**: cuts `11.1 min` cold GGUF quantization boot down to **`~57 s`** from co-located GCS (`4.7 GB/s`) with bundled DSpark, tokenizer, and content-addressed `mmproj`.
