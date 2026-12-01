# Inkling 2 Small on Cloud TPU v5p-8 (`torad-tpu`) — Benchmark Spec & Real-Silicon Findings

## 1. Canonical Production Benchmark Specification (No Greedy!)

All production benchmarks and regressions are judged on **non-greedy stochastic serving (`temperature=1.0, top_p=1.0`)** (Thinking Machines' recommended sampling for Inkling 2 Small) with exact full-vocab Leviathan speculative decoding (`Tuned 5L DSpark`, `Q=8`), across **up to 291K context** (`max_context=294,912`, `page_size=1024`, `PAGE_BUCKETS=(288,)` — zero mid-session recompilations):

- **Hardware**: 4-chip Cloud TPU `v5p-8` (`TP=4 / EP=4`, `95 GiB HBM3/chip` @ `2,765 GB/s/chip`, `2` TensorCores/chip, `64 MiB VMEM/TC`, `1 MiB SMEM/TC`, `cmem=0`, `4` SparseCores/chip @ `64` subcores / `512 KiB VMEM/subcore`, `4,800 Gbps` 3D-torus ICI).
- **Primary serving metrics** (reported in **tok/s**, never greedy):
  1. `B=1` plain decode (`no spec dec`) at `ctx = 128, 16K, 64K, 200K, 256K`
  2. `B=1` Tuned DSpark (`T=1.0, top_p=1.0`) steady-state emitted `tok/s` and `E[k]` on real abliterated 48L weights
  3. `B=24` Tuned DSpark (`T=1.0, top_p=1.0`) per-user & aggregate `tok/s` (note: synthetic all-ones `lm_head` benchmarks MUST pass `enable_adaptive_verify=False`, otherwise `conf = 1/V = 5e-6` artificially trims `Q=8 -> 1`!)
  4. `Q=2048` chunked prefill `tok/s` at `ctx = 0, 16K, 64K, 250K` (synchronous via `jax.block_until_ready(eng.gkv.k_pages)`)
  5. Cold vs warm `V3PagePrefixCache` TTFT on multi-turn agentic prompts
- **Co-located `us-central1` GCS Weight Mirror** (accessed via GCE VM metadata service-account token, zero personal credentials):
  - Main 48L (`283,538,490,336 B`): `gs://torad-rig-weights-us-central1/inkling2-small/inkling2-small-abliterated-Q3_K_M-imatrix.gguf`
  - Tuned 5L DSpark (`4,593,446,496 B`): `gs://torad-rig-weights-us-central1/inkling2-small/dspark_tuned.gguf`
  - Tokenizer (`26,178,678 B`): `gs://torad-rig-weights-us-central1/inkling2-small/tokenizer.json`

---

## 2. Verified Real-Silicon TPU `v5p-8` Hyperparameter Sweep Winners (Banked ON by Default, Commit `a0ac672`)

Every change below was measured directly on 4-chip Cloud TPU `v5p-8` (`jax 0.12.1`, `libtpu 0.0.53.2`) and banked into defaults with zero env-flag sprawl:

| Subsystem / Knob | Previous Default | Real-Silicon Winner (Banked) | Measured Impact on `v5p-8` |
|---|---|---|---|
| **W4A8 MoE Gate+Up & Down Tiles** (`moe_w4a8.py`) | `gu_bk=1536, dn_bn=1152` | **`gu_bk=2304, dn_bn=2304`** (`split_q2`, exact 2 TC) | **`-8.78 ms`** on `B=24` (`58.13 -> 49.35 ms`), **`-73.98 ms`** on `Q=2048` prefill (`423.14 -> 349.16 ms`) |
| **W4A8 MoE Fused FFN Gate & Tiles** (`moe_w4a8.py`, `engine.py`) | `n_tok <= 16`, `bk=768, bi=768, bn=2304` | **`n_tok == 1` ONLY**, **`bk=1536, bi=2304, bn=2304`** | **`-3.93 ms`** on `B=1` verify-8, **`-7.22 ms`** on `B=2` verify-8, faster `B=1` plain (`215.1 -> 210.6 us`) |
| **4-Chip `W_o` & MoE ICI Wire + Chunking** (`engine.py`) | `ici_wire_mode="auto"` (`fp8_e4m3`), `chunks=2/4` | **Native `bf16` `lax.psum`, `num_chunks=1`** across all `M=1..2048` | **`-2.64 ms`** on `B=24` (`295.8 -> 259.2 us/L`), **`-12.6 ms`** on `Q=2048` prefill (`695.8 -> 489.6 us/L`), zero FP8 wire error |
| **XLA VMEM / `LIBTPU_INIT_ARGS`** (`prefill_ici.py`) | `megacore_vmem60m` (`--xla_tpu_scoped_vmem_limit_kib=61440`) | **`megacore_ag_dp_full`** (no `61440` scoped cap -> leaves 64 MiB VMEM unstarved for XLA MSA!) | **`-1.24 ms` per 6L (`~10 ms` across 48L)** on `B=24` (`16.011 -> 14.769 ms/6L`), faster `B=1` plain & DSpark |
| **Donated In-Place KV Updates** (`inplace_kv_router.py`, `engine.py`) | `tr=8` (halted at `Q>=32` on `int8`), Pallas for all `Q` | Physical TPU tile height **`tr=32` (`int8`) / `64` (`int4`)**; Pallas for GKV `n_tok<=256` & SWA `n_tok<=16`, XLA bulk scatter above | Fixed `BoundsCheck` hardware halt; keeps `1.3-1.8x` Pallas win on `B=1` while saving **`-2.0 ms`** on `B=24` & **`-49.0 ms`** on `Q=2048` prefill |
| **4x SparseCore MoE Gather-Reduce** (`moe_w4a8.py`, `sparsecore_moe.py`) | TensorCore VPU gather at all `n_tok` | **SparseCore gated at `n_tok >= 512`** (`0.0000` max diff) | **`+1.38 ms`** at `Q=512`, **`+7.46 ms`** at `Q=2048` across 48L (TC stays faster at `T=192` by `4.0 ms`) |
| **Decode Outer Scan Unroll & Page Buckets** (`scan_pipeline.py`, `engine.py`) | `outer_unroll=2`, `PAGE_BUCKETS=(16,32,64,128,256,288)` | **`outer_unroll=8`** on `B<8` decode, `outer_unroll=1` on `B>=8`/prefill, **`PAGE_BUCKETS=(288,)`** + persistent JAX compile cache | Recovered `+12%` `B=1` regression (`while.162`); **`0` mid-session recompiles** across `0 -> 291K` |
| **Packed 64-Col Mega-GEMMs + Single-MXU DSpark Commit** (`engine.py`) | 64 extra FP32 `w_sink`/`conv_proj` GEMMs + `301 MB` `taps.astype(f32)` copy | Packed `(3840, 3328, 384)` Mega-GEMMs + 1 BF16->FP32 MXU `fuse_alpha` matmul | `B=1` plain jumped `68.8 -> 78.6 tok/s` (`+14.2%`, `10.95 ms` on-TPU, `0.005 ms` exposed ICI!) |
| **Zero-Relayout Global KV Page Gather** (`flash_swa_prefill.py`, `attention.py`) | XLA `k_pages[layer_idx][p]` propagated `{4,2,3,1,0}` transpose across full 5D KV pool | **`gather_global_kv_pages_pallas_v3`** Mosaic DMA matching `BlockSpec` `(1,1,1,1024,128)` / `(1,1,1,8,1024)` | Eliminated `14.25 GiB` `k/v_pages` + `1.78 GiB` `k/v_scales` full-pool HBM copies (`104.57G` OOM -> **`90.98G / 95.73G`** at full `3,648` pages!) |

---

## 3. Verified Wave A/B/C + Compiled Source-Free Binary Numbers (2026-11-30, `T=1.0, top_p=1.0`, NO Greedy)

Measured on 4-chip Cloud TPU `v5p-8` (`jax 0.12.1`, `libtpu 0.0.53.2`) running directly from the compiled source-free ELF `.so` bundle (`torad-tpu-serve`, `0` `.py`/`.c` files), with all optimizations ON by default:

| Workload (`T=1.0, top_p=1.0`) | Pre-Wave-C Baseline | Wave A/B/C + Binary (Banked Defaults) | Gain |
|---|---|---|---|
| **`B=1` Plain Decode `ctx=128`** (NO spec dec) | `9.16 ms` wall (`109.2 tok/s`) / `8.45 ms` TPU (`118.3 tok/s`) | **`4.94 ms` on-TPU (`202.5 tok/s`)** / **`5.62 ms` wall (`177.8 tok/s`)** | **`+71.2%` TPU / `+62.8%` wall** |
| **`B=1` Plain Decode `ctx=16K / 64K / 250K`** | — | **`5.72 / 5.98 / 6.98 ms`** (**`174.7 / 167.2 / 143.3 tok/s`**) | Sub-`7 ms` at `250K` ctx |
| **`B=1` DSpark (`depth=7`, `T=1.0`)** | `~24.0 ms` (`~208 tok/s` @ E[k]=5) | **`12.97 ms/step`** (**`385.5 tok/s`** @ E[k]=5 \| **`462.6 tok/s`** @ E[k]=6) | **`~1.85x` faster** |
| **`B=24` DSpark (`depth=7`, `T=1.0`)** | `~105+ ms` (`~1,140 tok/s` agg @ E[k]=5) | **`67.90 ms/step`** (**`73.6 tok/s/user`** \| **`1,767.3 tok/s` agg** @ E[k]=5) | **`+55%` agg throughput** |
| **`Q=2048` Chunked Prefill (`ctx=0`)** | `349.2 ms` (`5,865 tok/s`) | **`241.01 ms`** (**`8,497.6 tok/s`**) | **`+44.9%` prefill speed** |

### Key Banked Default Wins in Wave A/B/C
- **VMEM-fused Router (`router_matmul_sigmoid_topk_pallas_v3`)**: `x @ router_w + sigmoid + bias + 8-pass top-8 + norm` in 1 Pallas kernel (eliminates `384x iota_reduce_fusion`, `0.293 ms` across 48L).
- **End-to-End Dual-TC Fused SWA M=1 (`swa_fused_m1_pallas_v3`)**: fuses SWA prologue + K/V ShortConv + Q/K/R L2-clip + V RMSNorm + INT8 KV quant/dequant + 5D direct ring DMA + `pltpu.roll` rel_bias + sigmoid gate across all 40 SWA layers in **`0.121 ms`** (`3.03 us/L`).
- **Dual-TC Fused Post-Conv + Residual (`post_conv_res_m1_pallas_v3`)**: bit-exact (`0.000000` err) across all 96 post-convs for `B=1, Q=1` (`0.167 ms` total).
- **1-Sort Prefix-Sum MoE Dedup (`w4a16_moe_tp4_small_dedup_pallas`)**: replaces 2nd argsort with `cumsum` + sentinel scatter (`96x -> 48x %sort` on DSpark verify).
- **Adaptive `outer_unroll` (`choose_v3_scan_unroll`)**: `outer_unroll=8` for small-batch decode (`B < 8`), `outer_unroll=1` for prefill & `B >= 8` (beats `u8` on `B=24` and cuts warmup compile `5.7x`).
- **Production `LIBTPU_INIT_ARGS` (`megacore_ag_dp_full`)**: full unstarved 64 MiB VMEM + LHS + async collective fusion + MegaCore AG/DP fusion, protected from `jax 0.12.1`'s import-time auto-flag via PEP 562 lazy `serving/__init__.py`.
- **Configurable `--draft-depth <0..15>`** (`TORAD_TPU_DRAFT_DEPTH`, default `7`) & **`--max-context`** (`294912` default) & **`BATCH_BUCKETS=(1..64)`**.
- **20–30+ Concurrent Session Hardening**: SRTF prefill priority with starvation guard, `4:1` active decode pacing, off-loop `asyncio.to_thread` tokenization, `prompt_tokens_details.cached_tokens`, and strict `>= max_context` 400 guard.

---

## 4. Next-Wave Targets (Post-Cleanup Push to `225+ tok/s` Plain Wall)

1. **`B=1` Plain wall `225+ tok/s` (`<= 4.4 ms`)**: 1-step async host-TPU pipeline (`-0.68 ms` host sync), fuse remaining Global layer prologue (`w_qgr` + `w_k` + `w_v` + dynamic ShortConv), eliminate remaining `constant_dynamic-update-slice` glue (`0.36 ms`).
2. **`B=1` DSpark `450–500 tok/s` & `B=24` DSpark `2,200+ tok/s`**: fuse `lm_head` softmax/temp pass (flagged in XProf trace), fuse `Q=8` SWA verify prologue, sweep `BlockSpec` `num_splits` & `m/l` stats packing at `64K/200K/280K`.
3. **Pre-Packed 4-Chip W4A8 Shards in GCS**: store pre-packed 4-chip `W4A8` TPU shards (`~289 GB`, `~$5.90/mo` in `us-central1` GCS) to cut `11.1 min` cold boot (`Q3_K_M -> W4A8`) down to `~35–60s` with bit-identical weights.
