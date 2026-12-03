# M2: Three 100K-Context XProf Traces on Cloud TPU v5p

- **Commit**: `34c9b52` (`main`)
- **Hardware**: 4-chip Cloud TPU `v5p-8` (`TPU v5`, 4 MegaCore devices, 2 TensorCores/chip, 2,765 GB/s HBM3/chip), `JAX 0.11.0`, `V5P_PRODUCTION_LIBTPU_FLAGS` (`lhs_async_v5p`)
- **Runner**: [profile_m2_100k_xprof.py](file:///home/marcos/Documents/dev/infra/torad-tpu/.claude/worktrees/neon-g4-m2-m3-q-ablate-b8bac6/scripts/profile_m2_100k_xprof.py) (submitted via `:8300` FIFO queue with exact repo kernel modules; all on-device timings read directly from `/device:TPU:0` `XLA Modules` / `XLA Ops` in `.xplane.pb` so host-TPU dispatch overhead of ~120–170 µs is completely separated from silicon time)

---

## Executive Summary & Phase 2 Sizing Findings

1. **Regime 1 (`B=1` verify-8 at 100K, `start_pos=99716`, `96–97` far pages)**:
   - A combined `B=1` verify-8 layer step (Global 100K + SWA + MoE `T=8` + PostConv) executes in **`338.18 µs` on-device** (`60.6%` duty cycle):
     - `w4a16_moe_tp4_small_dedup_pallas` (`55` unique experts, `229.11 MB`): **`99.47 µs` in-trace** (`119.88 µs` standalone XLA module = **`1,911–2,303 GB/s`, `69–83%` of HBM3 peak**).
     - `blockspec_far_splitk_pallas` (`96` far pages in combined trace, `num_splits=16`): **`98.16 µs` on-device** (`119.70 µs` standalone for `97` pages = **`478 GB/s`, `17.3%` of peak**, `1.23 µs/page`).
     - **Surprise finding on `num_splits=16` vs `num_splits=1` at `B=1, nfar=97`**: standalone `num_splits=1` (`99.32 µs` on-device, `576 GB/s`, `1.02 µs/page`) actually **beat** `num_splits=16` (`119.70 µs` on-device, `0.83x` ratio) because `num_splits=16` runs `16` split output writebacks + merge overhead over `97` pages (`~6` pages/split), whereas `num_splits=2` or `4` would split across the 2 TensorCores with 4–8× less split-K writeback/merge overhead!
     - `swa_fused_q8_pallas_v3` (`B=1, Q=8`): **`3.17 µs` in-trace** (`20.73 µs` standalone module).
     - `global_paged_attention_v3` near-tail XLA rel-bias + copies (`%rev.2`, `%reshape.38/39`, `%slice.32`, `%copy.96`, `%v3_gather_global_kv_pages`): accounts for **`~114 µs`** on top of the `98 µs` far Split-K kernel (`225.78 µs` total standalone on-device) because `global_near_subpage_pallas_v3` only activates for `q_len == 1`, not `q_len == 8`.

2. **Regime 2 (`B=12` verify-8 mixed `nfar`, `T=96`)**:
   - Mixed `nfar = [0, 12, 0, 45, 97, 8, 64, 0, 31, 97, 4, 50]` (`408` live far pages vs `1,164` uniform-max = `35.05%` live, `3` zero-far padded rows).
   - Combined `B=12` layer step: **`1,631.09 µs` (`1.63 ms`) on-device** (`88.3%` duty cycle):
     - **`w4a8_moe_tp4_dedup_in_vmem_pallas` (`T=96`, `308` unique experts, `1,283.0 MB`)**: **`752.63 µs` in-trace** (`779.74 µs` standalone = **`1,645–1,705 GB/s`, `59.5–61.7%` of peak**, projecting **`36.1–37.4 ms` / 48L** vs `22.3 ms` pure-HBM roofline). Matches `w4a8_moe_tp4_in_vmem_pallas` (`766.99 µs` standalone, `0.984x`) when `T=96` has average ~2.5 routes/unique expert (leaving ~25–35% bandwidth headroom to hit the K1 `>= 85%` target).
     - **K3 Mixed-`nfar` vs Uniform-Max measurement**:
       - `far_splitk_mixed` (`408` live pages): **`555.76 µs` standalone on-device** (`506.00 µs` in combined trace = `433–476 GB/s`, `1.24–1.36 µs/live page`).
       - `far_splitk_uniform_max_97` (`1,164` live pages): **`1,157.78 µs` standalone on-device** (`593 GB/s`, `0.995 µs/live page`).
       - **Time ratio = `0.480x` for `0.351x` of the live pages (`1.37x` excess cost per live page!)**. Why? Mosaic assigns `grid[0] = 12` contiguously across the 2 TensorCores: **TC0 gets rows `0..5` (`sum = 162` pages)** while **TC1 gets rows `6..11` (`sum = 246` pages — `1.52x` heavier than TC0!)**, plus empty `(b, s)` split slots still pay prologue/output-write overhead. Simply balancing rows by `sum(nfar)` across the 2 TensorCores (`204` vs `204` pages) cuts peak TC load by `1.21x` before adding a megablox worklist!
     - **Shared-prefix interaction with small non-zero rows (`sp32` vs `sp0`)**: Because row 10 has `nfar = 4`, `min_positive = 4` clamps `n_shared = clip(32, 0, 4) = 4`. Launching a second shared-prefix Split-K kernel for only `4` pages slowed `global_paged_attention_v3` from `830.36 µs -> 864.29 µs` (`0.961x`, `+33.9 µs` overhead), though numerically parity held (`max_abs_diff = 6.1e-5`). Gate `shared_prefix_pages` with a minimum floor (e.g., `n_shared >= 16`)!
     - **Near-tail XLA overhead at `B=12, q_len=8`**: `global_paged_attention_v3` totals `830.36 µs` on-device vs `506.00 µs` for far Split-K -> **`~324 µs/layer` (`2.6 ms` / 8 global layers)** goes to XLA near-tail rel-bias `%while.1` (`28.4 µs`), `%reshape.39/40` (`45.7 µs`), `%v3_gather_global_kv_pages` (`19.0 µs`), and copies!

3. **Regime 3 (`Q=2048` chunked prefill at 100K, `start_pos=99716`, `nfar=96`): `n_valid_tokens=636` vs `2048`**:
   - **K2 Bit-Exact Verification**: `valid_max_abs_diff_vs_2048 = 0.0`, `valid_max_abs_diff_vs_none = 0.0`, `bit_equal_636_vs_2048 = True`, `padded_tail_finite = True`.
   - **Global `chunked_prefill_attention_v3`**: **`4,089.91 µs` (`nv=636`) vs `6,426.52 µs` (`nv=2048`)** on-device -> **`1.571x` faster (`-2.34 ms/layer` = `-18.69 ms` saved across 8 global layers)**!
   - **SWA `chunked_prefill_attention_v3`**: **`1,898.59 µs` (`nv=636`) vs `3,592.92 µs` (`nv=2048`)** on-device -> **`1.892x` faster (`-1.69 ms/layer` = `-67.77 ms` saved across 40 SWA layers)**!
   - **CRITICAL XPROF DISCOVERY — Why Far Split-K at `nv=636` (`8/24` groups) is `1.49x` faster instead of `3.0x` faster**:
     - Standalone `blockspec_far_splitk_pallas`: **`3,647.84 µs` (`nv=636`) vs `5,440.22 µs` (`nv=2048`)** on-device (`1.491x` speedup; in-trace `%branch_1_fun.2`: `3,650.66 µs` vs `5,467.49 µs`).
     - At `nv=2048`, `24` active 512-row query groups split evenly across 2 TensorCores (`12` on TC0, `12` on TC1 -> `5,440 / 12 = 453.3 µs` per active group).
     - At `nv=636`, the `8` active query groups are **contiguous indices `0..7`**, which Mosaic maps **100% onto TC0 (`0..11`) while TC1 (`12..23`) receives 0 active groups and sits completely idle!** (`8 × 453.3 µs = 3,627 µs` vs measured `3,648 µs` — exact to `0.6%`!).
     - **Immediate K2 follow-up win**: Stride/interleave active query groups across `tc = 0, 1` (`grid=(2, n_qg // 2, ...)`, mapping `(tc, g) -> 2*g + tc`) so `nv=636` runs `4` groups per TC -> **`~1.82 ms/layer` (`3.0x` speedup, another `-14.6 ms` saved across 8 global layers!)**.
   - **Prefill MoE (`T=2048`) & JAX 0.11.0 SparseCore finding**:
     - On JAX `0.11.0`, `sparsecore_moe_gather_reduce_top8_v3(..., use_sparsecore=True)` fails to lower with `ValueError: DMA source/destination/semaphore arguments must be Refs.` (affecting `moe_tp4_w4a8_forward` for `n_tok >= 512`).
     - With `w4a8_moe_tp4_batched_pallas` + XLA gather-reduce, the Pallas MoE custom-call itself drops from `1,531.55 µs` (`nv=2048`) to `1,378.13 µs` (`nv=636`), because `636 × 8 = 5,088` routes already activate all `384` experts, while XLA `%gather_fusion.9` (`bf16[16384, 4608]`) actually increased from `421.83 µs` to `708.48 µs` due to dummy `-1` sentinel index contention (`4,250.54 µs` vs `3,766.70 µs` total on-device).

---

## Regime 1: `B=1` Verify-8 at 100K Context (`start_pos=99716`, `nfar=96/97`)

- **XProf Trace**: `xprof_b1_verify8_100k/.../t1v-n-43c9ba64-w-0.xplane.pb` (`655 KB`, `jit_combined_step` mean = **`338.18 µs`**, device duty cycle **`60.6%`**)

| Kernel / Operation | Host Median (µs) | On-Device XProf Median (µs) | Achieved HBM3 BW (GB/s) | % of 2,765 GB/s Peak | Notes |
|---|---:|---:|---:|---:|---|
| `blockspec_far_splitk_pallas` (`nfar=97, S=16`, dual-TC) | 282.3 | **119.70** (`98.16` in-trace @ `nfar=96`) | 478.0 (`577` in-trace) | 17.3% (`20.9%`) | `1.23 µs/far page` standalone |
| `blockspec_far_splitk_pallas` (`nfar=97, S=1`, single-TC) | 270.3 | **99.32** | 576.0 | 20.8% | `1.02 µs/far page`; beats `S=16` (`0.83x`) at 100K |
| `global_paged_attention_v3` (`start_pos=99716, nfar=96`) | 343.4 | **225.78** | — | — | Far `98 µs` + Near-tail XLA rel-bias/gather `~114 µs` |
| `swa_fused_q8_pallas_v3` (`B=1, Q=8`) | 190.3 | **20.73** (`3.17` in-trace) | — | — | Dual-TC VMEM-fused ring + conv + gate |
| `w4a16_moe_tp4_small_dedup_pallas` (`T=8`, `55` uniq exp) | 230.8 | **119.88** (`99.47` in-trace) | **1,911.2** (`2,303` in-trace) | **69.1%** (`83.3%`) | `229.11 MB` active weights; near roofline |
| `post_conv_res_q8_pallas_v3` (`B=1, Q=8, D=4608`) | 130.8 | **19.86** | — | — | Fused 4-tap depthwise conv + residual |
| 4-chip TP=4 `lax.psum` AllReduce (`T=8, D=4608` bf16) | 277.2 | **61.29** | — | — | Per-collective ICI floor (`43.2 µs` min) |

### Top `/device:TPU:0` XLA Ops (`jit_combined_step`, 5 steady-state steps, `338.18 µs`/step)

| Op | Kind | Mean (µs / step) | Role |
|---|---|---:|---|
| `%m2_b1_moe_small_dedup_t8.1` | `tpu_custom_call` | **99.47** | `w4a16_moe_tp4_small_dedup_pallas` (`55` unique experts) |
| `%branch_1_fun.2` *(inside `%branch_1_fun.3` `111.77 µs`)* | `tpu_custom_call` | **98.16** | `blockspec_far_splitk_pallas` (`96` far pages, `S=16`) |
| `%rev.2` + `%reshape.38/39` + `%slice.32` + `%copy.96` | XLA near-tail | **~16.0** | Near-tail Toeplitz rel-bias layout & shift |
| `%inkling2_v5p_swa_fused_q8_v3.1` | `tpu_custom_call` | **3.17** | Fused SWA verify-8 Pallas kernel |
| `%v3_gather_global_kv_pages.1` | `tpu_custom_call` | **3.03** | Gather 2 near global KV pages |
| `%fusion.11` + `%select_reduce_fusion` + near softmax | XLA fusions | **~12.0** | Near 2048-token attention & far/near merge |

---

## Regime 2: `B=12` Verify-8 Mixed `nfar` (`T=96`)

- **Mixed `nfar`**: `[0, 12, 0, 45, 97, 8, 64, 0, 31, 97, 4, 50]` (`408` live far pages, `3` zero-far rows, `35.05%` of `1,164` uniform-max pages; TC0 sum = `162` pages, TC1 sum = `246` pages).
- **XProf Trace**: `xprof_b12_verify8_mixed_nfar/.../t1v-n-43c9ba64-w-0.xplane.pb` (`891 KB`, `jit_combined_b12` mean = **`1,631.09 µs`**, device duty cycle **`88.3%`**)

| Kernel / Operation | Host Median (µs) | On-Device XProf Median (µs) | Achieved HBM3 BW (GB/s) | % of 2,765 GB/s Peak | Notes |
|---|---:|---:|---:|---:|---|
| `blockspec_far_splitk_pallas` (`mixed nfar`, `408` live pg) | 719.9 | **555.76** (`506.00` in-trace) | 433.0 (`475.6` in-trace) | 15.7% (`17.2%`) | `1.36 µs/live page` (`0.480x` of uniform-max) |
| `blockspec_far_splitk_pallas` (`uniform [97]*12`, `1,164` pg) | 1,326.9 | **1,157.78** | 593.0 | 21.4% | `0.995 µs/live page` |
| `global_paged_attention_v3` (`mixed, sp=0`) | 958.2 | **830.36** | — | — | Far `506 µs` + Near XLA tail `~324 µs` |
| `global_paged_attention_v3` (`mixed, sp=32 -> eff 4`) | 992.3 | **864.29** | — | — | `0.961x` vs `sp=0` (`max_abs_diff = 6.1e-5`); row 10 clamps `n_shared=4` |
| `w4a8_moe_tp4_dedup_in_vmem_pallas` (`T=96, 308` uniq exp) | 900.5 | **779.74** (`752.63` in-trace) | **1,645.4** (`1,705` in-trace) | **59.5%** (`61.7%`) | `1,283.0 MB`; projects `36.1–37.4 ms` / 48L |
| `w4a8_moe_tp4_in_vmem_pallas` (legacy packer, `T=96`) | 893.2 | **766.99** | 1,672.8 | 60.5% | `0.984x` vs dedup at `T=96` (`36.8 ms` / 48L) |
| `swa_fused_q8_pallas_v3` (`B=12, Q=8`) | 212.2 | **43.24** (`21.99` in-trace) | — | — | Scales `6.9x` over `B=1` for `12x` rows |
| `post_conv_res_q8_pallas_v3` (`B=12, Q=8, D=4608`) | 142.9 | **28.58** (`6.76` in-trace) | — | — | Negligible (`0.4%` of step) |
| 4-chip TP=4 `lax.psum` AllReduce (`T=96, D=4608` bf16) | 265.6 | **67.28** | — | — | `+6 µs` over `T=8` (`55.9 µs` min) |

### Top `/device:TPU:0` XLA Ops (`jit_combined_b12`, 5 steady-state steps, `1,631.09 µs`/step)

| Op | Kind | Mean (µs / step) | Share of Step | Role |
|---|---|---:|---:|---|
| `%m2_b12_moe_dedup_in_vmem_t96.1` | `tpu_custom_call` | **752.63** | 46.1% | `w4a8_moe_tp4_dedup_in_vmem_pallas` (`T=96`, `308` experts) |
| `%branch_1_fun.2` *(inside `%branch_1_fun.3` `538.73 µs`)* | `tpu_custom_call` | **506.00** | 31.0% | `blockspec_far_splitk_pallas` (mixed `nfar`, TC1 imbalanced) |
| `%while.1` + `%reshape.39/40` + `%slice.29` + `%copy.*` | XLA near rel-bias | **~160** | 9.8% | `B=12` near-tail Toeplitz rel-bias & layout copies |
| `%inkling2_v5p_swa_fused_q8_v3.1` | `tpu_custom_call` | **21.99** | 1.3% | Fused SWA verify-8 Pallas (`B=12`) |
| `%v3_gather_global_kv_pages.1` | `tpu_custom_call` | **19.01** | 1.2% | Gather `24` near global pages (`12 × 2`) |
| `%fusion.65` + `%fusion.7` + near softmax | XLA near attn | **~50** | 3.1% | `B=12` near-2048 attention matmuls & softmax |

---

## Regime 3: `Q=2048` Chunked Prefill at 100K (`start_pos=99716`, `nfar=96`)

- **XProf Traces**:
  - `n_valid_tokens=636`: `jit_combined_prefill_step` = **`9,882.68 µs`** (`9.88 ms`, duty cycle **`97.8%`**)
  - `n_valid_tokens=2048`: `jit_combined_prefill_step` = **`13,738.88 µs`** (`13.74 ms`, duty cycle **`98.5%`**)
- **K2 Numerical Verification**:
  - `max_abs_diff(out_636[:636], out_2048[:636]) = 0.0` (**bit-identical**, `bit_equal_636_vs_2048 = True`)
  - `max_abs_diff(out_636[:636], out_none[:636]) = 0.0`
  - `all(isfinite(out_636[636:])) = True`

| Kernel / Operation | `n_valid=636` Host (µs) | `n_valid=636` On-Device (µs) | `n_valid=2048` Host (µs) | `n_valid=2048` On-Device (µs) | On-Device Speedup (`636` vs `2048`) | Layer-Stack Savings |
|---|---:|---:|---:|---:|---:|---|
| `blockspec_far_splitk_pallas` (`96` far pg, `S=1`) | 3,820.8 | **3,647.84** | 5,615.9 | **5,440.22** | **1.491x** | `-14.34 ms` / 8 global layers *(TC1 idle!)* |
| `chunked_prefill_attention_v3` (Global `is_swa=False`) | 4,225.1 | **4,089.91** | 6,559.2 | **6,426.52** | **1.571x** | **`-18.69 ms`** / 8 global layers |
| `chunked_prefill_attention_v3` (SWA `is_swa=True`) | 2,033.5 | **1,898.59** | 3,722.2 | **3,592.92** | **1.892x** | **`-67.77 ms`** / 40 SWA layers |
| `w4a8_moe_tp4_batched_pallas` + XLA reduce (`T=2048`) | 4,381.0 | **4,250.54** (`1,378` kernel) | 3,891.8 | **3,766.70** (`1,532` kernel) | `0.886x` *(kernel `1.11x`)* | Dummy-sentinel `-1` gather hotspot (`+287 µs`) |
| 4-chip TP=4 `lax.psum` AllReduce (`T=2048, D=4608`) | 456.9 | **249.59** | 456.9 | **249.59** | `1.00x` | `12.0 ms` / 48L (96 collectives = `24.0 ms`) |

### XProf Op Breakdown Comparison (`Q=2048` Prefill: `n_valid=636` vs `n_valid=2048`)

| Op | `nv=636` Mean (µs) | `nv=2048` Mean (µs) | Delta (µs) | Explanation |
|---|---:|---:|---:|---|
| `%branch_1_fun.2` (`blockspec_far_splitk_pallas`) | **3,650.66** | **5,467.49** | `-1,816.83` | `8/24` active groups all land on TC0 (`0..11`), TC1 (`12..23`) idle! |
| `%v3_gather_global_kv_pages.17` (SWA tiled scan) | **1,770.35** | **3,423.03** | `-1,652.68` | `lax.cond(q_off < n_valid)` cleanly skips padded SWA tiles (`1.93x`) |
| `%m2_q2048_moe_batched.1` (`w4a8_moe_tp4_batched_pallas`) | **1,378.13** | **1,531.55** | `-153.42` | `636×8=5,088` routes already touch ~384/384 experts (weight-BW bound) |
| `%cond.45.clone` / `%v3_prefill_flash_glob_qt128.1` | **387.93** | **926.61** (`726.6` flash) | `-538.68` | Flash near+chunk Pallas skips padded 128-token tiles (`2.39x`) |
| `%gather_fusion.9` (`bf16[16384,4608]` MoE reduce) | **708.48** | **421.83** | `+286.65` | Masked `-1` routes collide on sentinel slot 0 in XLA gather |
| `%gather_fusion.7` (`s8[40960,4608]` tile packer) | **485.35** | **485.31** | `~0` | Fixed `max_tiles=640` static pack buffer |

---

## Actionable Recommendations Sized Directly from M2

1. **K2 Follow-Up (Highest-ROI 10-line fix)**: Interleave the `n_qg = 24` query groups in `blockspec_far_splitk_pallas` across the 2 TensorCores (`grid = (2, n_qg // 2, ...)` or stride by 2) so partial-chunk prefill (`n_valid=636`, `8` active groups) runs `4` groups/TC instead of `8` on TC0 + `0` on TC1 — cutting 100K far prefill from **`3.65 ms -> ~1.83 ms/layer` (`-14.6 ms` across 8 global layers)**.
2. **K3 (Mixed `nfar` TC Balancing + Shared-Prefix Floor)**:
   - Greedy-balance batch rows by `sum(nfar)` across the 2 TensorCores (`162 vs 246` -> `204 vs 204` on this mix = `-17%` far time immediately), then add a worklist to skip `nfar == 0` rows without launching empty split-K tiles.
   - Add a `min_shared_prefix_pages` floor (e.g., `>= 16`) so a single short row (`nfar=4`) doesn't trigger a second Split-K launch that costs `+34 µs` net overhead.
   - Re-tune `B=1` `num_splits` from `16` down to `2` or `4` at `nfar <= 128` (`num_splits=1` already beat `S=16` by `20 µs` at `nfar=97`).
3. **Global Near-Tail Pallas for `q_len = 8`**: Extending `global_near_subpage_pallas_v3` from `q_len == 1` to `q_len <= 8` targets **`~114 µs/layer` at `B=1`** (`0.9 ms` / 8L) and **`~324 µs/layer` at `B=12`** (`2.6 ms` / 8L).
4. **JAX `0.11.0` SparseCore Prefill Bug**: Fix or guard `sparsecore_moe_gather_reduce_top8_v3` (`ValueError: DMA source/destination/semaphore arguments must be Refs.`) when `n_tok >= 512` on JAX `0.11.0`, and avoid sentinel-slot-0 contention in XLA gather-reduce for masked prefill tokens.
