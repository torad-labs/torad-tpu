# Phase 4 (`Q1–Q3`): Quantitative Recall, KL Divergence, & HBM Ablations on TPU v5p

- **Commit**: `34c9b52` (`main`)
- **Hardware**: 4-chip Cloud TPU `v5p-8` (`TPU v5`, `95.73 GiB/chip` usable HBM3, `2,765 GB/s/chip`), `JAX 0.11.0`
- **Runner**: [eval_q1_q3_ablations.py](file:///home/marcos/Documents/dev/infra/torad-tpu/.claude/worktrees/neon-g4-m2-m3-q-ablate-b8bac6/scripts/eval_q1_q3_ablations.py) (job `job_1796282265163_182d1c`, runtime `105.5s`: Q1 `12.6s`, Q2 `69.7s`, Q3 `14.2s`)

---

## Executive Decision Matrix

| Item | Question | TPU v5p Result | Recommendation |
|---|---|---|---|
| **Q1** | Enable Quest sparse Far-KV (`page_size=1024`)? | Box bound overstates true page max by **`7.16–7.22×`**. Top-K recall at `tau=0.5`: Box **`0.191–0.195`**, HiSparse **`0.188–0.215`**, Centroid **`0.438–0.648`**. **0 / 8 regimes clear `>= 0.98` gate.** | **KEEP QUEST OFF.** Neither AABB box bounds (RNE or outward bf16), HiSparse sticky union, nor page centroids approach `0.98` recall at 1024-token pages. |
| **Q2** | Upgrade MoE down-proj from `G=96` to `G=32`? | Cuts 6L logit KL by `16.7–22.2%` (`T=1.0`) / `22.0–27.1%` (`T=0.6`), **but costs `+1.90 GiB/chip` raw (`+2.53 GiB/chip` TP4 8-sublane padded)**, pushing peak HBM from `92.70 -> 94.60 / 95.23 GiB` (`62.7–83.5%` of remaining `3.03 GiB` headroom; evicts `384–512` KV pages). | **KEEP `G=96 + mse_clip_search=True` across all 48L.** Blanket `G=32` risks XLA OOM (`0.50 GiB` margin TP4-padded). Only consider targeted `G=32` on top `4–8` outlier layers if real-weight KL flags them. |
| **Q3** | Mixed per-layer KV (`int8` on L11, L17 + `int4`/`FWHT-int4` on other 6 global layers)? | Protecting L11 & L17 in `int8` cuts downstream KL by **`9.3×` (`0.00581 -> 0.000625`, unrotated)** and **`5.0×` (`0.00236 -> 0.000474`, FWHT)** while giving **`1.60×` raw KV data (`3,136 -> 5,018` pages) / `1.42×` full v3 (`4,456` pages)** — at the cost of **2 pool stacks**. Single-pool `all_fwht_int4` already cuts `int4` KL by `2.47×` (`0.00236`) with **`1.65×` full v3 capacity (`5,184` pages)**. | **KEEP `all_int8` default today.** If HBM KV capacity becomes the bottleneck, benchmark the existing single-pool `hybrid_int4` (`FWHT-int4` far + `int8` near, `1.65×` capacity) on real weights FIRST before building a dual-pool stack for mixed L11/17 `int8`. |

---

## Q1: Quest Box Bound vs Page-Centroid vs HiSparse Recall (`page_size=1024`)

Evaluated on TPU v5p using the production `compute_page_k_bounds_v3`, `score_quest_far_pages_v3`, `select_quest_topk_block_tables_v3`, and `select_hisparse_quest_block_tables_v3` kernels against exact full-attention softmax page mass across `H_q=12, H_kv=2, D=128, Q=8` (verify-8 grouped queries) with multi-turn topic centroids, intra-page RoPE dispersion, and 1% sparse salient tokens. Outward bf16 rounding (C6) verified `0` upper-bound violations across every regime.

| Context (`N` pages × 1024) | Top-K Budget | Topic Shift $\tau$ | Box RNE Recall | Box Outward Recall (C6) | Centroid Recall | HiSparse Union Recall | Median Box Overstatement | Passes `>= 0.98` Gate? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 131K (`128` pages) | 16 | `0.00` | 0.2891 | 0.2891 | 0.7266 | 0.2500 | **7.17×** | **NO** (all) |
| 131K (`128` pages) | 16 | `0.25` | 0.2969 | 0.2812 | 0.6797 | 0.2891 | **7.16×** | **NO** (all) |
| 131K (`128` pages) | 16 | **`0.50`** | **0.1953** | **0.1953** | **0.6484** | **0.1875** | **7.18×** | **NO** (all) |
| 131K (`128` pages) | 16 | `0.75` | 0.1875 | 0.1875 | 0.4375 | 0.1562 | **7.18×** | **NO** (all) |
| 262K (`256` pages) | 32 | `0.00` | 0.2422 | 0.2461 | 0.6445 | 0.2227 | **7.22×** | **NO** (all) |
| 262K (`256` pages) | 32 | `0.25` | 0.2148 | 0.2148 | 0.5156 | 0.2148 | **7.22×** | **NO** (all) |
| 262K (`256` pages) | 32 | **`0.50`** | **0.1914** | **0.1914** | **0.4375** | **0.2148** | **7.19×** | **NO** (all) |
| 262K (`256` pages) | 32 | `0.75` | 0.1914 | 0.1914 | 0.2617 | 0.1758 | **7.17×** | **NO** (all) |

### Key Findings (Q1)
- **Why Quest breaks at `page_size=1024`**: Taking channel-wise `[min, max]` over `1,024` tokens inflates the bounding box by $\approx \sqrt{2 \ln(1024)} \approx 3.7\sigma$ per coordinate; summing positive-signed extrema across `128` dimensions produces a **`7.16–7.22×` overstatement** of the true maximum logit on the page. Because every page's AABB box spans nearly the full key envelope, the upper bound ranks pages mostly by box-volume noise rather than true attention mass (`~0.19` recall at $\tau = 0.5$ — barely above the `16/128 = 0.125` random baseline!).
- **Centroid beats Box consistently (`1.4×–3.3×` higher recall)**, confirming the weight-battery observation, yet still falls far short of `0.98` (`0.4375` at 262K, $\tau=0.5$) because a single centroid averages out intra-page needles and RoPE phase spread.
- **HiSparse sticky union** cannot rescue noisy AABB rankings (`0.188–0.215` at $\tau=0.5$); pinning stale noisy box selections lowers recall when topic shifts occur.
- **Recommendation**: **Keep Quest off.** Do not invest in Quest kernel work unless sub-page metadata (`<= 64`-token blocks) is evaluated and clears `>= 0.98` recall on real serving sessions.

---

## Q2: MoE Down-Proj `G=96` vs `G=32` W4A8 Requantization KL vs HBM

### Per-Chip HBM3 Accounting (4-chip TPU `v5p-8`, `95.73 GiB/chip` usable, `92.70 GiB` observed peak)

| Accounting Basis (`48` layers, `384` experts, `I=2304`, `D=4608`, `bf16` scales) | `G=96` Down Scales | `G=32` Down Scales | Delta / Chip | Projected Peak HBM | Share of `3.03 GiB` Headroom | Displaced All-INT8 KV Pages |
|---|---:|---:|---:|---:|---:|---:|
| **Raw unpadded** (`24 -> 72` groups on `I=2304`; `6 -> 18` on `I_loc=576`) | 0.949 GiB | 2.848 GiB | **`+1.898 GiB`** | **94.60 GiB** | **62.7%** | `384` pages (`393K` tok) |
| **TP=4 8-sublane padded** (`pad_w4a8_scales_to_8`: `6->8` vs `18->24` on `I_loc=576`) | 1.266 GiB | 3.797 GiB | **`+2.531 GiB`** | **95.23 GiB** | **83.5%** | `512` pages (`524K` tok) |

### Quantitative TPU v5p Requantization & Downstream Logit KL Ablation (6-Layer Block, `K=4608, I=2304, D=4608, topk=8`)

| Weight Regime | Quant Config | Weight Rel-L2 (GU / Down) | 6L MoE Out Rel-L2 vs BF16 | `KL(p_bf16 \|\| p)` @ `T=1.0` | `KL` @ `T=0.6` | Top-1 Match | Logit Rel-L2 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gaussian** *(matches 10.4% down err)* | `all_g96_absmax` | 10.42% / 11.34% | 0.2177 | 0.1731 | — | 64.1% | 0.1243 |
| Gaussian | `all_g96_mse` *(prod)* | 10.42% / 10.42% | 0.2111 | **0.1547** | **0.3164** | 59.4% | 0.1209 |
| Gaussian | `gu_g96_down_g32_mse` | 10.42% / 9.18% | 0.2035 | **0.1288** (`-16.7%`) | **0.2467** (`-22.0%`) | 70.3% | 0.1165 |
| **Heavy-Tailed Outlier Kurtosis** | `all_g96_absmax` | 13.39% / 20.15% | 0.3419 | 0.5015 | — | 45.3% | 0.2261 |
| Heavy-Tailed Outlier Kurtosis | `all_g96_mse` *(prod)* | 13.39% / 18.63% | 0.3263 | **0.4417** | **0.7848** | 53.1% | 0.2172 |
| Heavy-Tailed Outlier Kurtosis | `gu_g96_down_g32_mse` | 13.39% / 13.21% | 0.2860 | **0.3436** (`-22.2%`) | **0.5722** (`-27.1%`) | 62.5% | 0.1906 |

- **Single-layer `G=32` swap sensitivity (`KL` @ `T=1.0`, swapping 1 of 6 layers)**:
  - Gaussian: `0.1547 -> [0.1427, 0.1529, 0.1530, 0.1487, 0.1503, 0.1537]` (`-0.6%` to `-7.7%` per layer).
  - Outlier-heavy: `0.4417 -> [0.4209, 0.4349, 0.4121, 0.4034, 0.4388, 0.4329]` (`-0.7%` to `-8.7%` per layer).
- **Zero-HBM baseline win already active**: `quantize_w4a8_jax(..., mse_clip_search=True)` already reduces `G=96` KL by `10.7–11.9%` vs absmax (`0.1731 -> 0.1547` Gaussian; `0.5015 -> 0.4417` outlier) at **0 bytes** HBM cost.
- **Recommendation**: **Do not blanket-upgrade all 48 layers' down-proj to `G=32`.** Under TP=4 8-sublane alignment (`pad_w4a8_scales_to_8`), `G=32` costs **`+2.53 GiB/chip`** (`95.23 / 95.73 GiB`), leaving only `0.50 GiB` against XLA compilation/scratch OOM and displacing `512` resident KV pages. Keep `G=96 + mse_clip_search=True` globally; if real-checkpoint per-layer KL identifies 4–8 extreme outlier layers, selective per-layer `G=32` would cost only `+0.21–0.42 GiB/chip`.

---

## Q3: Mixed Per-Layer KV Precision (`int8` on Layers `11, 17` + `int4` / `FWHT-int4` on Other 6 Global Layers)

### Exact HBM3 Resident Capacity Accounting (`baseline = 3,136` pages @ `page_size=1024`)

| KV Policy | Raw KV Data / Page | + Aligned 8-Row Scales | + DSpark L2 `int8` | Raw Data Gain (Pages) | Full v3 Gain (Pages) | Pool Stacks |
|---|---:|---:|---:|---:|---:|---:|
| `all_int8` *(production)* | 4.00 MiB | 4.50 MiB | 5.06 MiB | `1.00×` (`3,136` pg / `3.21M` tok) | `1.00×` (`3,136` pg / `3.21M` tok) | 1 |
| `mixed_int8(11,17)+6x_int4` | 2.50 MiB | 3.00 MiB | 3.56 MiB | **`1.60×`** (`5,018` pg / `5.14M` tok) | **`1.42×`** (`4,456` pg / `4.56M` tok) | **2** |
| `all_int4` / `all_fwht_int4` | 2.00 MiB | 2.50 MiB | 3.06 MiB | **`2.00×`** (`6,272` pg / `6.42M` tok) | **`1.65×`** (`5,184` pg / `5.31M` tok) | **1** |

### Quantitative 8-Global-Layer TPU v5p Attention & Logit KL Ablation (`seq_len=8192`, `GLOBAL_LAYER_IDS = (5,11,17,23,29,35,41,47)`)

Global layers `11` and `17` carry `6.5×` channel outliers + sharp far-context retrieval needles (matching weight-battery kurtosis); the other 6 global layers carry `2.8×` channel outliers.

| Policy | Attn Rel-L2 (All 8) | Attn Rel-L2 (Crit L11,17) | Attn Rel-L2 (Other 6) | `KL(p_bf16 \|\| p)` @ `T=1.0` | `KL(p_bf16 \|\| p)` @ `T=0.6` | `KL(p_int8 \|\| p)` @ `T=1.0` | Logit Rel-L2 | Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_int8` *(prod baseline)* | 0.0181 | 0.0264 | 0.0154 | **0.000079** | **0.000090** | 0.000000 | 0.00364 | 100% |
| **`mixed_int8(11,17)+fwht_int4(6)`** | **0.1365** | **0.0275** | **0.1729** | **0.000474** | **0.000911** | **0.000378** | **0.00703** | **100%** |
| `mixed_int8(11,17)+int4(6)` | 0.2056 | 0.0272 | 0.2651 | 0.000625 | 0.000973 | 0.000559 | 0.00890 | 100% |
| `all_fwht_int4` *(1 pool stack)* | 0.1847 | 0.2187 | 0.1733 | 0.002356 | 0.003938 | 0.002158 | 0.01701 | 100% |
| `all_int4_unrotated` | 0.3022 | 0.4093 | 0.2665 | 0.005810 | 0.008153 | 0.005744 | 0.02957 | 100% |

### Key Findings & Recommendation (Q3)
- **Why L11 & L17 dominate quantization error**: Under unrotated `all_int4`, L11 (`0.353`) and L17 (`0.466`) exhibit `1.54×` higher attention rel-L2 than the other 6 global layers (`0.267`). Keeping just those 2 layers in `int8` eliminates **`89%`** of unrotated `all_int4` KL (`0.00581 -> 0.000625`, **`9.3×` lower**) and **`80%`** of `all_fwht_int4` KL (`0.00236 -> 0.000474`, **`5.0×` lower**).
- **FWHT rotation (`fwht_kv.py`) already delivers a `2.47×` KL cut for free on 1 pool stack**: `all_fwht_int4` halves critical-layer attention error (`0.409 -> 0.219`) and cuts KL from `0.00581 -> 0.00236` while providing **`1.65×` full v3 resident page capacity (`5,184` pages)** — strictly MORE capacity than mixed `int8(11,17)+int4(6)` (`1.42×`, `4,456` pages) without requiring two separate KV pool stacks, dual allocators, and dual host/NVMe eviction paths.
- **Recommendation**:
  1. **Keep `all_int8` as default** whenever resident KV capacity (`3,136` pages = `3.21M` tokens) is sufficient.
  2. **First capacity lever (zero dual-pool rewrite)**: Evaluate the existing single-pool `hybrid_int4` (`FWHT-int4` Far + `int8` Near) on real checkpoints (`+65%` capacity, `2.47×` lower KL than raw `int4`).
  3. **Second capacity lever (only if `hybrid_int4` regresses on real L11/L17 retrieval)**: Implement mixed `int8(11,17) + fwht_int4(6)` — our ablation confirms it achieves `< 5×10^-4` nats KL (`5×` closer to `all_int8` than `all_fwht_int4`) while recovering `1.60×` raw / `1.42×` full v3 page capacity.
