# Phase 4 (`Q1–Q3`): TPU v5p Recall, Requantization KL, and Mixed-KV Capacity Ablations

Measured on 4-chip Cloud TPU `v5p-8` (`rig-tpu-b965a8f2`) via [eval_q1_q3_ablations.py](file:///home/marcos/Documents/dev/infra/torad-tpu/scripts/eval_q1_q3_ablations.py).

## 1. `Q1` — Quest Box Bound vs Centroid Recall at `page_size=1024` (`131K–262K` Context)
| Context | `top_k` Pages | Topic Shift $\tau$ | Box Bound Recall (`outward bf16`) | Centroid Recall | `HiSparse` Union Recall | Box Overstatement Ratio | Passes `>= 0.98` Gate? |
|---:|---:|---:|---:|---:|---:|---:|---|
| `131K` (`128p`) | `16` | `0.00` | `0.289` | `0.727` | `0.250` | `7.17×` | **No** |
| `131K` (`128p`) | `16` | `0.25` | `0.281` | `0.680` | `0.289` | `7.16×` | **No** |
| `131K` (`128p`) | `16` | `0.50` | `0.195` | `0.648` | `0.188` | `7.18×` | **No** |
| `131K` (`128p`) | `16` | `0.75` | `0.188` | `0.438` | `0.156` | `7.18×` | **No** |
| `262K` (`256p`) | `32` | `0.00` | `0.246` | `0.645` | `0.223` | `7.22×` | **No** |

- **Verdict (`Q1`)**: **Keep Quest sparse selection off by default on `1024`-token pages.** Outward `bf16` rounding (`C6`) achieves `0` upper-bound violations (`outward_ub_violations = 0`), but `1024`-token AABB bounds overstate page maxima by **`7.16×–7.22×`**. Centroid scoring improves recall by **`2.3×–3.3×`** (`0.65–0.73` vs `0.20–0.29`), confirming future sparse-KV work must score sub-page centroids (`64–128` tokens) to reach `>= 0.98` recall.

## 2. `Q2` — MoE `w_down` `G=96` vs `G=32` W4A8 Requantization KL & HBM Budget
- **Quality (`6`-layer stacked MoE cascade vs `bf16`)**:
  - MSE-fitted `G=96` already beats naive absmax `G=96` (`KL_T1.0` `0.442` vs `0.502` under heavy kurtosis, `0.155` vs `0.173` Gaussian).
  - Shrinking `w_down` group size `G=96 -> G=32` reduces `w_down` weight rel-L2 (`0.186 -> 0.132` kurtotic, `0.104 -> 0.092` Gaussian) and trims downstream `KL_T1.0` (`0.442 -> 0.344`).
- **HBM Cost on `v5p-8`**:
  - Raw scale increase: **`+1.90 GiB/chip`**; with TP=4 `(8, 128)`-aligned scale padding: **`+2.53 GiB/chip`**, consuming **`83.5%`** of the remaining `3.03 GiB` HBM headroom (`92.70 -> 95.23 GiB` out of `95.73 GiB`) and displacing **`512` `int8` KV pages (`524K` tokens)**.
- **Verdict (`Q2`)**: **Keep `G=96` MSE-fitted scales** (`95.23 GiB` leaves `< 0.5 GiB` safety margin for XLA runtime scratch and sacrifices `524K` resident KV tokens).

## 3. `Q3` — Mixed Per-Layer KV Precision (`int8` on Global Layers `11, 17` + `FWHT-int4` on Other 6)
| Policy | Mean Attn Rel-L2 | `KL(p_bf16 \|\| p)` (`T=1.0`) | `KL(p_int8 \|\| p)` (`T=1.0`) | Top-1 Agreement | Full-v3 Resident Pages (`Tokens`) |
|---|---:|---:|---:|---:|---:|
| All `int8` (current default) | `0.027` | `0.00018` | `0.00000` | `100.0%` | `3,136` (`3.21M`) |
| Mixed `int8 (L11, L17)` + plain `int4` | `0.206` | `0.00063` | `0.00056` | `100.0%` | `4,456` (`4.56M`, **`1.42×`**) |
| **Mixed `int8 (L11, L17)` + `FWHT-int4`** | **`0.137`** | **`0.00047`** | **`0.00038`** | **`100.0%`** | **`4,456` (`4.56M`, `1.42×` total / `1.60×` raw KV)** |

- **Verdict (`Q3`)**: **Mixed `int8` (`L11, L17`) + `FWHT-int4` (other 6 global layers)** holds `KL` vs full `int8` to **`3.78 × 10⁻⁴` nats** (`100%` top-1 token agreement, `33%` lower attention error than unrotated `int4`) while adding **`+1,320` HBM pages (`+1.35M` resident tokens)**.
