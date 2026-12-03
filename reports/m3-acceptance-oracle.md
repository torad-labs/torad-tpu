# M3 Expected-Acceptance Oracle & `B=1` vs `B=8` Batch-Seam Audit (TPU v5p)

**Target Plan Item**: M3 (`serving-kernel-improvement-plan.md`, lines 35–38; constraints C4, C8)  
**Hardware**: Live 4-chip Cloud TPU `v5p-8` (`TPU v5`, `device_count=4`, JAX `0.11.0`, `:8300` queue) + off-server CPU `interpret` (`macbook`)  
**Code & Tests**:
- Harness & Oracle: `scripts/eval_m3_acceptance_oracle.py`
- Unit & Interpret Tests: `models/inkling2_small/tests/test_m3_oracle_and_q_ablations.py` (`9 passed in 24.70s` on `macbook`)
- Repro Artifacts (local scratch): `m3_results.json` (`job_1796281898307_37ef5e`, `326.5s` closure run; reproduced bit-identically in `34.9s` with PyTree-arg weights in `job_1796286467069_dbc93d`) + MoE bisection jobs `job_1796285411991_de4d5e`, `job_1796285616774_e17624`, `job_1796286394223_b6a1f5`, `job_1796286546811_3c3fee`, `job_1796286640959_b71e0c`

---

## 1. Executive Summary & Gate Verdicts

1. **Exact Leviathan Speculative Oracle Implemented & Verified**:
   - `scripts/eval_m3_acceptance_oracle.py` computes the exact per-step Leviathan rejection-sampling survival probabilities $\alpha_j = \sum_{v \in V} \min(p_j(v), q_j(v))$ and expected accepted draft tokens $E[\text{accept}] = \sum_{k=1}^{K} \prod_{j=1}^{k} \alpha_j$ (plus $E[\text{emitted}] = 1 + E[\text{accept}]$), supporting greedy (`T=0`), arbitrary temperature, nucleus `top_p`, and sparse `top_k=64` DSpark candidate truncation (`compute_leviathan_oracle_sparse_draft`).
   - Verified in `test_m3_oracle_and_q_ablations.py` against analytical identities, `40,000`-trial Monte Carlo Leviathan rejection sampling (within $3\sigma$), sparse `top-64` vs dense `V`-vector exact equivalence, and C8 failure modes where naive `argmax`/top-1 draft confidence proxies diverge wildly from true $E[\text{accept}]$.

2. **CPU `interpret` Mode (`B=1` vs `B=8`, cold & resumed) — PASS (`0.0` bit-exact)**:
   - On compact shapes via `run_cpu_interpret_seam_invariance`, target logits, draft logits, `update_swa_ring_pallas_v3(..., interpret=True)` vs `update_swa_ring_jax_v3`, and $|\Delta E[\text{accept}]|$ are all **`0.0` (bit-exact)** (`E[accept] = 3.985187` cold, `4.297832` resumed).
   - **Important**: CPU `interpret` mode falls back to `moe_tp4_w4a8_ref` for both `B=1` and `B=8`, so it cannot observe XLA TPU fusion differences across `n_tok <= 8` vs `n_tok > 8`.

3. **Live TPU v5p (`B=1` vs `B=8`, cold & resumed, production dims `H=4608, H_q=12, H_kv=2, D=128, E=384, I_loc=576, G=96`) — REAL C4 BATCH SEAM DISCOVERED (`FAIL < 1e-3` GATE)**:
   - **Zero (`0.0` bit-exact) batch seam** across every attention, conv, router, SWA-ring, and DSpark kernel:
     - `swa_fused_q8_pallas_v3`: `0.0`
     - `post_conv_res_q8_pallas_v3`: `0.0`
     - `router_matmul_sigmoid_topk_pallas_v3` (top-8 expert IDs & weights): `exact match / 0.0`
     - `update_swa_ring_pallas_v3` (`B*8 <= 16`) vs `update_swa_ring_jax_v3` (`B*8 > 16`): **100% bit-exact** on `K`, `V`, `K_sc`, `V_sc`
     - Tuned DSpark 2-layer (`w8a8_dense_pallas_v3` + `dspark_qk_rms_rope_v3` + `dspark_two_way_attn_v3` + `dspark_paged_two_way_attn_v3`): `0.0`
   - **Real C4 Batch-Path Seam Localized to MoE `T=8 -> T=64` (`RMSNorm -> moe_tp4_w4a8_forward`)**:
     - Inside a JITted transformer step (matching production `models/inkling2_small/serving/engine.py:956-1023`), `B=1` (`T=8`, `w4a16_moe_tp4_small_dedup_pallas`) and `B=8` (`T=64`, `w4a8_moe_tp4_dedup_in_vmem_pallas`) diverge by **`moe_out_max_abs = 1.0` (`rel_l2 = 1.63%`, cold)** and **`0.75` (`rel_l2 = 0.56%`, resumed)** despite **bit-identical** `x1_norm`, `topk_ids`, and `topk_w`.
     - That single-layer MoE seam propagates into `global_paged_attention_v3` (`max_abs = 0.273` cold / `0.0098` resumed), target logits (`0.505` / `0.386`), draft logits (`0.421` / `0.335`), and breaks the M3 $|\Delta E[\text{accept}]| < 10^{-3}$ gate by **227×** (`max |\Delta E[\text{accept}]| = 0.202` cold, `0.227` resumed at `T=0.6`, and a **`1.0`-token greedy argmax flip** in resumed mode!).
   - **Exact Compiler/Kernel Root Cause Isolated & Verified on TPU v5p**:
     - Standalone on TPU v5p, **both** kernels agree with the exact W4A8 reference (`small_dedup` `rel_l2 = 4.1e-10`, standalone `dedup_in_vmem` `rel_l2 = 1.35e-5` = 1 BF16 ULP), and standalone `_tp4_quantize_vmem_i8` vs `dynamic_quantize_activations_i8` is **bit-exact (`0` INT8 diffs)**.
     - Inside `jax.jit`, however, `w4a16_moe_tp4_small_dedup_pallas` (`moe_w4a8.py:3133`) quantizes `x_bf16` **inside Mosaic TPU VMEM** after `bfloat16` materialization, whereas `w4a8_moe_tp4_dedup_in_vmem_pallas` (`moe_w4a8.py:3598`) calls `dynamic_quantize_activations_i8(x_bf16)` **in XLA outside Pallas**. XLA algebraically fuses the preceding FP32 `RMSNorm -> bf16` cast with `dynamic_quantize_activations_i8`'s `bf16 -> f32` cast and chooses different `B=1` vs `B=8` lowering, flipping **`1,187` INT8 activations by `±1`** (`3.22%` of all `8 × 4608` elements, `sc_max_abs = 5.73e-5`) in cold mode (`6` elements / `9.24e-6` in resumed).
     - Inserting `jax.lax.optimization_barrier` on `x1_norm` before MoE immediately drops INT8 quantization diffs to **`0` (`sc_max_abs = 0.0`)** and collapses `B=1` vs `B=8` MoE error by **1,023×** in cold (`rel_l2: 0.01377 -> 1.35e-5`, `max_abs: 0.875 -> 0.03125`) and **933×** in resumed (`rel_l2: 0.00310 -> 3.32e-6`, `max_abs: 0.375 -> 0.00781`).
   - **Recommended Production Fix** (for `moe_w4a8.py` owner): Move `_tp4_quantize_vmem_i8` **inside** `w4a8_moe_tp4_dedup_in_vmem_pallas` (matching `w4a16_moe_tp4_small_dedup_pallas` and `w8a8_dense_pallas_v3`), simultaneously closing the 48-layer `B=1 -> B >= 2` C4 seam and eliminating an external XLA quantize kernel + HBM roundtrip per layer.

---

## 2. Exact Leviathan Oracle Formulation & C8 Proxy Disproof

For draft depth $K$ (default $K=7$, verify window `q_len = K + 1 = 8`), given teacher-forced target next-token distributions $p_1, \dots, p_K \in \Delta^{V-1}$ and draft distributions $q_1, \dots, q_K \in \Delta^{V-1}$ under the exact serving sampler (`temperature`, `top_p`, and optional draft `top_k=64` truncation):

$$\alpha_j = \sum_{v \in V} \min\bigl(p_j(v), q_j(v)\bigr) \in [0, 1], \qquad E[\text{accept}] = \sum_{k=1}^{K} \prod_{j=1}^{k} \alpha_j, \qquad E[\text{emitted}] = 1 + E[\text{accept}]$$

When DSpark emits only a sparse `top_k=64` candidate set $(c_j, q_j)$ per step (`compute_leviathan_oracle_sparse_draft`), the sum collapses to the 64 non-zero draft entries with zero approximation error:
$\alpha_j = \sum_{m=1}^{64} \min\bigl(p_j(c_{j,m}), q_{j,m}\bigr)$ because $q_j(v) = 0 \implies \min(p_j(v), q_j(v)) = 0$ for all $v \notin c_j$.

### Why the C8 Naive Top-1 Draft Confidence Proxy Cannot Substitute for the Oracle

The naive proxy $\sum_{k=1}^K \prod_{j=1}^k \max_v q_j(v)$ only measures draft sharpness and ignores target-draft overlap. On our live TPU v5p synthetic transcripts (`V=4096`, `K=7`):
- **Greedy (`T=0.0`)**: Naive proxy always reports **`7.000`** regardless of target agreement, while true $E[\text{accept}]$ is **`1.250` (cold)** / **`1.000` (resumed)** — a **`+5.75` to `+6.00` token overestimate**.
- **Stochastic (`T=1.0, top_k=64`)**: Naive proxy reports **`0.557` (cold)** / **`0.785` (resumed)** because probability mass is spread across multiple plausible tokens, while true $E[\text{accept}]$ is **`2.454` (cold)** / **`2.129` (resumed)** — a **`2.7×` to `4.4×` underestimate**!
- **Adversarial unit test (`test_m3_oracle_and_q_ablations.py`)**: A sharp miscalibrated drafter (`q(v_0)=0.99`, `p(v_0)=0.00`) scores `6.72` on the naive proxy vs `< 0.02` true $E[\text{accept}]$; a calibrated flat drafter (`p = q = Uniform(64)`) scores `0.016` on the naive proxy vs `7.000` true $E[\text{accept}]$.

---

## 3. Live TPU v5p & CPU Interpret `B=1` vs `B=8` Seam Results

### 3.1 Harness Design (`scripts/eval_m3_acceptance_oracle.py`)

Both `B=1` and `B=8` run the exact same trunk + Tuned DSpark verify-8 step (`q_len = 8`, `K = 7`) on deterministic synthetic weights (`seed=2026`, `4` fixed transcripts per mode) with **row 0 bit-identical** in `B=1` and `B=8` (same token IDs, slot `1`, block table, `start_pos`, wrapped SWA ring positions, and short-conv/DSpark RNN states) while rows `1..7` of `B=8` carry distinct transcripts, mixed context lengths (`0..6144`), and distinct states:
- **Cold mode**: Row 0 starts at `start_pos = 0` with zeroed conv/RNN states (`nfar = 0`).
- **Resumed mode**: Row 0 starts at `start_pos = 4200` (`3` far global pages + `1128` near tokens, wrapped `1024`-slot SWA ring history, non-zero `past_k`, `past_v`, `past_pc`, `f_rnn`).

### 3.2 Stage-by-Stage Diff Table on Live TPU v5p (`B=1` vs `B=8`, Row 0, Max over 4 Transcripts)

| Pipeline Stage / Kernel | `B=1` Dispatch (`T=8`) | `B=8` Dispatch (`T=64`) | Cold Max Diff | Resumed Max Diff | Seam Status |
| :--- | :--- | :--- | ---: | ---: | :--- |
| SWA Attention (`swa_fused_q8_pallas_v3`) | `B=1` Pallas Q8 | `B=8` Pallas Q8 | `0.0` | `0.0` | **BIT-EXACT** |
| Post-Conv + Residual (`post_conv_res_q8_pallas_v3`) | `B=1` Pallas Q8 | `B=8` Pallas Q8 | `0.0` | `0.0` | **BIT-EXACT** |
| Router Top-8 IDs (`router_matmul_sigmoid_topk_pallas_v3`) | `T=8` Pallas | `T=64` Pallas | `100% exact` | `100% exact` | **BIT-EXACT** |
| Router Top-8 Weights (`router_matmul_sigmoid_topk_pallas_v3`) | `T=8` Pallas | `T=64` Pallas | `0.0` | `0.0` | **BIT-EXACT** |
| **MoE FFN (`moe_tp4_w4a8_forward`)** | **`small_dedup` (`T<=8`)** | **`dedup_in_vmem` (`8<T<=256`)** | **`1.0` (`rel_l2=1.63%`)** | **`0.75` (`rel_l2=0.56%`)** | **SEAM FOUND (C4)** |
| Global Paged Attn (`global_paged_attention_v3`) *(downstream of MoE)* | `B=1` Split-K (`S=16`) | `B=8` Batch-Parallel | `0.2734` | `0.00977` | Downstream of MoE |
| DSpark 2L + RoPE + Two-Way/Paged Attn (`dspark_*_v3`) | `B=1` Pallas | `B=8` Pallas | `0.0` | `0.0` | **BIT-EXACT** |
| SWA Ring Update (`K, V, K_sc, V_sc`) | `update_swa_ring_pallas_v3` | `update_swa_ring_jax_v3` | `100% bit-exact` | `100% bit-exact` | **BIT-EXACT** |
| Target Logits (`(7, 4096)` f32) *(downstream of MoE)* | `w8a8_dense_linear` | `w8a8_dense_linear` | `0.5052` | `0.3855` | Downstream of MoE |
| Draft Markov Logits (`(7, 4096)` f32) *(blended w/ target hidden)* | 7-step `lax.scan` | 7-step `lax.scan` | `0.4214` | `0.3348` | Downstream of MoE |

*(Both the initial closure-captured run `job_1796281898307_37ef5e` (`326.5s`) and the PyTree-arg run `job_1796286467069_dbc93d` (`34.9s`) produced identical numbers across every single metric above.)*

### 3.3 Expected-Acceptance Oracle Table (`B=1` vs `B=8`, Live TPU v5p, 4 Transcripts × 4 Sampling Regimes)

| Mode | Sampling Config | `B=1` Mean $E[\text{acc}]$ | `B=8` Mean $E[\text{acc}]$ | Mean $|\Delta E[\text{acc}]|$ | Max $|\Delta E[\text{acc}]|$ | Gate `< 1e-3` | Naive Top-1 Proxy |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| **Cold** | `greedy_T0` (`top_k=64`) | `1.250000` | `1.250000` | `0.000000` | `0.000000` | **PASS** *(step-4 flipped `0.50->0.75` after step-1 stop)* | `7.000000` |
| **Cold** | `full_vocab_T0.6` (`top_k=64`) | `2.343693` | `2.320350` | `0.124300` | `0.201914` | **FAIL (202×)** | `1.525003` |
| **Cold** | `top_p0.95_T0.8_top64` | `2.347602` | `2.315452` | `0.089442` | `0.152909` | **FAIL (153×)** | `1.001137` |
| **Cold** | `full_vocab_T1.0_top64` | `2.453663` | `2.438656` | `0.072169` | `0.114325` | **FAIL (114×)** | `0.557225` |
| **Resumed** | `greedy_T0` (`top_k=64`) | `1.000000` | `1.250000` | `0.250000` | **`1.000000`** | **FAIL (1000×, argmax flip!)** | `7.000000` |
| **Resumed** | `full_vocab_T0.6` (`top_k=64`) | `1.992659` | `1.950499` | `0.072047` | **`0.226779`** | **FAIL (227×)** | `2.182630` |
| **Resumed** | `top_p0.95_T0.8_top64` | `2.015401` | `1.991483` | `0.053250` | `0.137907` | **FAIL (138×)** | `1.482081` |
| **Resumed** | `full_vocab_T1.0_top64` | `2.128621` | `2.135132` | `0.034021` | `0.055020` | **FAIL (55×)** | `0.784832` |

### 3.4 Off-Server CPU `interpret` Baseline (`macbook`, `scripts/eval_m3_acceptance_oracle.py --cpu-interpret`)

| Mode | Target Logits Max Diff | Draft Logits Max Diff | SWA Ring `K`/`V` Pallas vs XLA | Greedy $|\Delta E[\text{acc}]|$ | Stoch `T=0.8, p=0.95, top64` $|\Delta E[\text{acc}]|$ | $E[\text{acc}]$ |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| **Cold** | `0.0` | `0.0` | Bit-exact | `0.0` | `0.0` | `3.985187` |
| **Resumed** | `0.0` | `0.0` | Bit-exact | `0.0` | `0.0` | `4.297832` |

---

## 4. Root-Cause Isolation of the TPU v5p MoE C4 Batch Seam

To distinguish a Pallas kernel arithmetic bug from an XLA compiler fusion bug, we ran five controlled isolation jobs on live TPU v5p (`:8300`) at full production per-chip MoE dimensions (`E=384, K=4608, I_loc=576, D=4608, G=96, K_top=8`):

### 4.1 Standalone Kernel Parity vs Exact W4A8 Reference (TPU v5p)

1. **Quantization parity (`job_1796285411991_de4d5e`)**: Standalone Mosaic TPU `_tp4_quantize_vmem_i8` vs XLA `dynamic_quantize_activations_i8` on `x8 (8, 4608) bf16`: **`i8_exact = True` (`0` diffs out of `36,864`), `sc_max_abs = 0.0`**.
2. **Standalone MoE kernel parity on exact M3 inputs (`job_1796286394223_b6a1f5`, all 4 cold + 4 resumed transcripts)**:
   - `small_dedup (T=8)` vs exact W4A8 ref: `rel_l2 = 4.11e-10 .. 3.06e-5` (at most 1 BF16 ULP from FP32 expert summation order).
   - `dedup_in_vmem (T=8)` vs exact W4A8 ref: `rel_l2 = 2.03e-10 .. 2.66e-5`.
   - `dedup_in_vmem (T=64)` vs exact W4A8 ref: `rel_l2 = 1.64e-9 .. 2.74e-5`.
   - `small_dedup (T=8)` vs `dedup_in_vmem (T=64)` standalone: **`rel_l2 <= 1.36e-5`, `max_abs <= 0.03125`** (1 single BF16 ULP on ~1–2 elements out of `36,864`; **0.0 bit-exact** on cold transcript 1!).
   - Hot-expert multi-subtile stress (`job_1796285616774_e17624`, `max_ecnt = 31`, `20` experts with `n_subtiles = 2`): `small8_vs_dedup64` = **`rel_l2 = 1.04e-7`, `max_abs = 0.000244`**.
   - *(Side finding from `job_1796285411991_de4d5e`: legacy `w4a8_moe_tp4_in_vmem_pallas` at `T=64` had `rel_l2 = 0.00284`, `max_abs = 0.00781` vs ref due to its BF16 single-term scatter, whereas `w4a8_moe_tp4_dedup_in_vmem_pallas`'s 3-term `hi/mid/lo` MXU scatter eliminated that error completely down to `5.16e-9`!)*

### 4.2 Fused `step_jit` Bisection & `optimization_barrier` Proof (`job_1796286546811_3c3fee` & `job_1796286640959_b71e0c`)

On transcript 0 (`cold` & `resumed`), comparing `step_jit` outputs against standalone kernels on the **bit-identical** `(x1_norm, topk_ids, topk_w)` tensors (`x1_norm_max_abs = 0.0`, `ids_eq = True`, `rw_max_abs = 0.0`):

| Comparison (Transcript 0, Row 0 = `8 × 4608`) | Cold `max_abs` | Cold `rel_l2` | Resumed `max_abs` | Resumed `rel_l2` |
| :--- | ---: | ---: | ---: | ---: |
| `step_m1` (`B=1` inside `step_jit`) vs `exact_ref_8` | `9.54e-7` | `4.11e-10` | `2.44e-4` | `1.07e-7` |
| `step_m1` (`B=1` inside `step_jit`) vs standalone `small_dedup` | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** |
| Standalone `dedup_in_vmem (T=64)` vs `exact_ref_8` | `0.03125` | `1.35e-5` | `0.00781` | `3.32e-6` |
| **`step_m8` (`B=8` inside `step_jit`) vs `exact_ref_8`** | **`0.875`** | **`0.01376`** | **`0.375`** | **`0.00310`** |
| **`step_m8` vs standalone `dedup_in_vmem (T=64)`** | **`0.875`** (`83.9% > 1e-2`) | **`0.01376`** | **`0.375`** (`25.9% > 1e-2`) | **`0.00310`** |
| Minimal JIT (`_rms_norm -> router -> moe`) `B=8` vs `step_m8` | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** |
| Minimal JIT `B=1` vs **`optimization_barrier(x1_norm)` `B=8`** | **`0.03125`** | **`1.35e-5` (-1,023×)** | **`0.00781`** | **`3.32e-6` (-933×)** |

Direct inspection of `dynamic_quantize_activations_i8(x1_norm)` inside the minimal JIT vs standalone (`job_1796286640959_b71e0c`):

| Activation Quantization Check (`8 × 4608 = 36,864` elements) | Cold `i8_diff_count` (`max_abs`) | Cold `sc_max_abs` | Resumed `i8_diff_count` (`max_abs`) | Resumed `sc_max_abs` |
| :--- | ---: | ---: | ---: | ---: |
| Fused `B=8` (`_rms_norm -> dynamic_quantize_activations_i8`) vs standalone | **`1,187`** (`±1`, `3.22%`) | **`5.73e-5`** | **`6`** (`±1`) | **`9.24e-6`** |
| Fused `B=1` vs Fused `B=8` (`dynamic_quantize_activations_i8`) | **`1,297`** (`±1`, `3.52%`) | `3.73e-9` | **`79`** (`±1`) | `3.73e-9` |
| **`optimization_barrier(x1_norm)` `B=8` vs standalone** | **`0` (`0`)** | **`0.0`** | **`0` (`0`)** | **`0.0`** |

### 4.3 Why This Occurs & Production Scope

- In `models/inkling2_small/serving/engine.py:956-1023`, every one of the **48 MoE layers** runs `attn_res_mix_norm_v3(...)` (FP32 RMSNorm cast to `bfloat16`) -> `mask_padded_moe_tokens` -> `moe_tp4_w4a8_forward(x_flat, ...)`.
- When `n_tok <= 8` (`B=1` verify-8), `w4a16_moe_tp4_small_dedup_pallas` (`moe_w4a8.py:3133`) ingests `x_bf16` into Pallas and runs `_tp4_quantize_vmem_i8` in VMEM after `bfloat16` rounding.
- When `8 < n_tok <= 256` (`B=2..32` verify-8), `w4a8_moe_tp4_dedup_in_vmem_pallas` (`moe_w4a8.py:3598`) calls `dynamic_quantize_activations_i8(x_bf16)` in XLA outside Pallas. XLA fuses `_rms_norm`'s FP32 arithmetic across the `f32 -> bf16 -> f32` boundary and lowers the fused reduction differently at `B=8` vs `B=1`, producing `±1` INT8 activation flips that amplify through W4A8 Gate/Up/SiTU/Down into `0.56%–1.63%` MoE output drift per layer.
- Across 48 layers in `torad-tpu-serve`, this seam triggers whenever concurrent decode sessions shift a request across the `n_tok <= 8` vs `n_tok > 8` boundary.

---

## 5. Actionable Recommendations

1. **Close the MoE `T=8 -> T=64` C4 seam at the root cause (`models/inkling2_small/kernels/moe_w4a8.py`)**:
   - **Preferred (faster + closes seam)**: Move `_tp4_quantize_vmem_i8` inside `w4a8_moe_tp4_dedup_in_vmem_pallas` (just as `w4a16_moe_tp4_small_dedup_pallas` and `w8a8_dense_pallas_v3` already quantize `x_bf16` in VMEM). This gives identical `bf16 -> VMEM INT8` quantization for all `n_tok <= 256` AND removes the external XLA `dynamic_quantize_activations_i8` kernel + `x_i8`/`x_sc` HBM roundtrip across 48 layers.
   - **Alternative 1-line check**: If keeping external XLA quantization, apply `jax.lax.optimization_barrier(x_bf16.astype(jnp.bfloat16))` before `dynamic_quantize_activations_i8` (reproducible immediately via `scripts/eval_m3_acceptance_oracle.py --barrier-pre-moe`).
2. **Use `scripts/eval_m3_acceptance_oracle.py` as a permanent C4/C8 gate on live TPU v5p**:
   - With PyTree-argument weight passing, the full TPU v5p M3 check (4 transcripts × 2 modes × 4 sampling configs) completes in **`~35s`**.
   - Re-run `scripts/eval_m3_acceptance_oracle.py` after landing the `moe_w4a8.py` quantization fix (and once checkpoint weights are mounted on TPU) to verify `|\Delta E[\text{accept}]| < 10^{-3}` across all regimes.
