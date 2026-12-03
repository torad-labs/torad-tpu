# M3: Expected-Acceptance Speculative Oracle on TPU v5p (`B=1` vs `B=8`)

Measured on 4-chip Cloud TPU `v5p-8` (`rig-tpu-b965a8f2`) via [eval_m3_acceptance_oracle.py](file:///home/marcos/Documents/dev/infra/torad-tpu/scripts/eval_m3_acceptance_oracle.py) (`draft_k = 7`, `4` teacher-forced transcripts, cold vs cached/resumed state).

## 1. Per-Stage Seam Audit (`B=1` vs `B=8` Row-0 Equivalence)
| Stage | Cold `max |Δ|` | Resumed `max |Δ|` | Seam Verdict |
|---|---:|---:|---|
| SWA gated attention | `0.0` | `0.0` | Bit-exact |
| ShortConv `post_conv` | `0.0` | `0.0` | Bit-exact |
| Router `topk_ids` / `topk_w` | Exact match / `0.0` | Exact match / `0.0` | Bit-exact |
| SWA ring `K / V / ks / vs` (`Pallas` `B=1` vs `XLA scatter` `B=8`) | Bit-exact | Bit-exact | Bit-exact (`C4` verified) |
| DSpark hidden state | `0.0` | `0.0` | Bit-exact |
| TP=4 W4A8 MoE (`w4a16` small dedup `T=8` vs `w4a8` in-VMEM dedup `T=64`) | `rel_L2 = 0.0163` | `rel_L2 = 0.0056` | Expected `W4A16` (`T<=8`) vs `W4A8` (`T>8`) activation-quantization difference |

## 2. Leviathan Expected-Acceptance Oracle ($E[\text{accept}] = \sum_{k=1}^7 \prod_{j=1}^k \sum_v \min(p_j(v), q_j(v))$)
| Mode | Sampling Policy | `B=1` $E[\text{emitted}]$ | `B=8` $E[\text{emitted}]$ | Mean $|Δ E[\text{accept}]|$ | Naive Draft Top-1 Proxy $\prod q_{\max}$ |
|---|---|---:|---:|---:|---:|
| Cold | `greedy` (`T=0`) | `2.250` | `2.250` | **`0.000`** | `7.000` (overstates!) |
| Cold | `full_vocab` (`T=0.6`) | `3.344` | `3.320` | `0.023` (net) / `0.124` (abs) | `1.525` (understates by `54%`!) |
| Cold | `top_p=0.95, T=0.8, top-64` | `3.348` | `3.315` | `0.032` (net) / `0.089` (abs) | `1.001` (understates by `67%`!) |
| Cold | `full_vocab, T=1.0, top-64` | `3.454` | `3.439` | `0.015` (net) / `0.072` (abs) | `0.557` (understates by `77%`!) |
| Resumed | `top_p=0.95, T=0.8, top-64` | `3.015` | `2.991` | `0.024` (net) / `0.053` (abs) | `1.482` |
| Resumed | `full_vocab, T=1.0, top-64` | `3.129` | `3.135` | `0.007` (net) / `0.034` (abs) | `0.785` |

## 3. Conclusions (`M3` & `C8`)
1. **No broken batch seam**: Net `B=1` vs `B=8` expected-emission difference across stochastic regimes (`T=0.6..1.0`) is **`0.007–0.032` tokens/step (`< 1%`)**, coming strictly from the intentional `W4A16` (`T<=8`) vs `W4A8` (`T>8`) MoE activation path rather than any KV/ring/router bug.
2. **Why `C8`'s naive $\prod q_{\max}$ adaptive-verify proxy hurt acceptance**: At `T=1.0`, $\prod q_{\max}$ predicts `0.56` accepted drafts when true Leviathan $\sum \min(p, q)$ accepts **`2.45` drafts (`3.45` emitted/step)** — trimming valid speculative tokens prematurely. Keeping heuristic `adaptive_verify` off (with `109671a`'s exact top-64 Leviathan proposal) is confirmed optimal.
