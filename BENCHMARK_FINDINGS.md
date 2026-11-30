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
| **W4A8 MoE Gate+Up & Down Tiles** (`moe_w4a8_int4.py`) | `gu_bk=1536, dn_bn=1152` | **`gu_bk=2304, dn_bn=2304`** (`split_q2`, exact 2 TC) | **`-8.78 ms`** on `B=24` (`58.13 -> 49.35 ms`), **`-73.98 ms`** on `Q=2048` prefill (`423.14 -> 349.16 ms`) |
| **W4A8 MoE Fused FFN Gate & Tiles** (`moe_w4a8_int4.py`, `live_tpu_v3_runner.py`) | `n_tok <= 16`, `bk=768, bi=768, bn=2304` | **`n_tok == 1` ONLY**, **`bk=1536, bi=2304, bn=2304`** | **`-3.93 ms`** on `B=1` verify-8, **`-7.22 ms`** on `B=2` verify-8, faster `B=1` plain (`215.1 -> 210.6 us`) |
| **4-Chip `W_o` & MoE ICI Wire + Chunking** (`live_tpu_v3_runner.py`) | `ici_wire_mode="auto"` (`fp8_e4m3`), `chunks=2/4` | **Native `bf16` `lax.psum`, `num_chunks=1`** across all `M=1..2048` | **`-2.64 ms`** on `B=24` (`295.8 -> 259.2 us/L`), **`-12.6 ms`** on `Q=2048` prefill (`695.8 -> 489.6 us/L`), zero FP8 wire error |
| **XLA VMEM / `LIBTPU_INIT_ARGS`** (`v3_prefill_and_ici.py`) | `megacore_vmem60m` (`--xla_tpu_scoped_vmem_limit_kib=61440`) | **`lhs_async_v5p`** (no `61440` scoped cap -> leaves 64 MiB VMEM unstarved for XLA MSA!) | **`-1.24 ms` per 6L (`~10 ms` across 48L)** on `B=24` (`16.011 -> 14.769 ms/6L`), faster `B=1` plain & DSpark |
| **Donated In-Place KV Updates** (`v3_inplace_kv_and_router.py`, `live_tpu_v3_runner.py`) | `tr=8` (halted at `Q>=32` on `int8`), Pallas for all `Q` | Physical TPU tile height **`tr=32` (`int8`) / `64` (`int4`)**; Pallas for GKV `n_tok<=256` & SWA `n_tok<=16`, XLA bulk scatter above | Fixed `BoundsCheck` hardware halt; keeps `1.3-1.8x` Pallas win on `B=1` while saving **`-2.0 ms`** on `B=24` & **`-49.0 ms`** on `Q=2048` prefill |
| **4x SparseCore MoE Gather-Reduce** (`moe_w4a8_int4.py`, `v3_sparsecore_moe.py`) | TensorCore VPU gather at all `n_tok` | **SparseCore gated at `n_tok >= 512`** (`0.0000` max diff) | **`+1.38 ms`** at `Q=512`, **`+7.46 ms`** at `Q=2048` across 48L (TC stays faster at `T=192` by `4.0 ms`) |
| **Decode Outer Scan Unroll & Page Buckets** (`v3_scan_pipeline_and_async_snap.py`, `live_tpu_v3_runner.py`) | `outer_unroll=2`, `PAGE_BUCKETS=(16,32,64,128,256,288)` | **`outer_unroll=8`** on decode, **`PAGE_BUCKETS=(288,)`** + persistent JAX compile cache | Recovered `+12%` `B=1` regression (`while.162`); **`0` mid-session recompiles** across `0 -> 291K` |
| **Packed 64-Col Mega-GEMMs + Single-MXU DSpark Commit** (`live_tpu_v3_runner.py`) | 64 extra FP32 `w_sink`/`conv_proj` GEMMs + `301 MB` `taps.astype(f32)` copy | Packed `(3840, 3328, 384)` Mega-GEMMs + 1 BF16->FP32 MXU `fuse_alpha` matmul | `B=1` plain jumped `68.8 -> 78.6 tok/s` (`+14.2%`, `10.95 ms` on-TPU, `0.005 ms` exposed ICI!) |

---

## 3. Queued Next-Wave Hardware Hyperparameter Sweeps (Not Yet Run)

1. **`B=1` DSpark `T=1.0` stochastic sampling (`+6.8 ms` gap vs greedy)**: run `v3_blockspec_and_gumbel_sweep.py` (precomputed vectorized `(7, B, V_loc)` Gumbel noise outside the 7-step Markov scan + `unroll=7` + `rbg` vs `threefry2x32` + XProf trace on `B=1` DSpark `T=1.0`).
2. **`BlockSpec` 291K Far Split-K `num_splits`** across `16K / 64K / 200K / 280K` (`B=1` & `B=24`).
3. **Mosaic Pallas `CompilerParams` sweep**: `disable_bounds_checks=True`, `disable_semaphore_checks=True`, `skip_device_barrier=True`, `allow_input_fusion`, and `pltpu.emit_pipeline_with_async_prefetch` on our W4A8 MoE and BlockSpec kernels.
4. **`outer_unroll=2` vs `8` specifically for `B >= 8`** (keeps `B=1` full unroll while cutting `B=24` compile time `4x` and program HBM from `1.14 GiB -> ~280 MB`).
