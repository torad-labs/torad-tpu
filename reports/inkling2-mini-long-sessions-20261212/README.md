# Inkling 2 Mini: long coding and chat sessions on v5p

December 12, 2026 · one physical v5p chip · one session at a time

## Summary

Reusing a warm session gave the first token in **424 ms for coding** and
**458 ms for chat**. A fresh history on the same warm executable took **163 s**
and **343 s**, respectively. These timings are not interchangeable: the follow-up
consumed 28 new IDs on top of the retained context, not a second long prefill.
The first use of those follow-up shapes also took much longer than the repeat.

The port agreed with independent Transformers inference on **506 of 512**
cached next-token choices (98.83%). Six choices differed. These are fixed-history
comparisons, not evidence that the two models generate identical conversations.

## Metrics

### Batch-one timing

Each row is one synchronized sample. The first sample includes any compilation
incurred; the warm sample repeats the same workload with a new empty cache.
Within each sample, only the follow-up reuses the preceding turn's state.

| Session / turn | Prior IDs | Added IDs | First-use TTFT | Warm TTFT | Warm input tok/s | Warm decode tok/s | Warm decode p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coding, fresh | 0 | 16,384 | 188.61 s | 163.19 s | 100.40 | 24.14 | 41.40 / 41.75 ms |
| Coding, follow-up | 16,640 | 28 | 25.11 s | 0.424 s | 65.97 | 24.13 | 41.43 / 41.68 ms |
| Chat, fresh | 0 | 32,768 | 353.19 s | 342.80 s | 95.59 | 23.38 | 42.77 / 42.95 ms |
| Chat, follow-up | 33,024 | 28 | 10.53 s | 0.458 s | 61.16 | 23.38 | 42.74 / 43.06 ms |

TTFT starts after tokenization, weight loading and empty-cache allocation and
ends when the first predicted token is available on the host. Each turn produced
257 predictions: the first plus 256 further greedy steps, ignoring EOS for
fixed-duration comparisons. First-use fresh decode averaged 8.02 tok/s for
coding and 12.78 tok/s for chat, including first-use stalls. The benchmark ran
coding then chat in one process; these are not separate process cold starts.
Reported cumulative peak device allocations reached 21.06 GiB in coding and
22.65 GiB by chat. No HTTP stack, batching or cross-chip sharding was timed.

### Independent reference

| Measure | Coding | Chat |
|---|---:|---:|
| Identical top choice | 252/256 | 254/256 |
| Differing offsets (zero-based) | 0, 2, 89, 244 | 204, 238 |
| Top-five overlap | 91.95% | 93.36% |
| Mean / minimum logit cosine | 0.996562 / 0.950795 | 0.997035 / 0.935157 |
| Mean / p95 KL, reference → TPU (nats) | 0.010329 / 0.045818 | 0.002973 / 0.014999 |
| Reference / TPU perplexity | 1.7092 / 1.7378 | 1.6377 / 1.6367 |
| Mean hidden cosine over 48 visits | 0.990943 | 0.988554 |
| Mean overlap of eight routed experts | 94.38% | 93.87% |
| Identical eight-expert sets | 66.74% | 67.55% |
| Identical sets in core pass three | 46.16% | 52.44% |

## Findings

- The first router selected the same eight experts for all 512 scored
  positions. Agreement decreased across recurrent passes. The lowest hidden
  cosine in both sessions occurred at visit 41 (physical layer 17): 0.421 in
  coding and 0.380 in chat. The measurements do not isolate the cause of each
  remaining token difference.
- The model retains the official mixed NVFP4/MXFP8 weights without
  requantization. The TPU path rearranges packed NVFP4 codes for projection,
  preserves BF16 rounding where XLA could remove it, and uses FP32 for the
  two-entry cross-pass message reduction. Within a prompt tile, tokens share
  expert work without sharing their cache histories. Internal tile widths are
  not benchmark context lengths.
- These are constructed sessions from public Python sources, not user data.
  The coding review includes tool results, revised instructions and a patch.
  The chat uses a multi-turn Python workshop with manual excerpts. Both
  follow-ups refer to earlier turns. Timing does not grade answer quality.
- No comparable long-session measurement of the earlier revision was taken.
  These numbers establish a baseline, not a measured speedup over the old port.

## Reproduction

Use [the long-session commands](../../scripts/README.md#mini-compare-the-original-checkpoint-and-time-the-jax-port)
with `--case coding` and `--case chat` for the reference and parity stages.
For timing, run the benchmark stage once with `--warm` and no case filter.
The [evaluator](../../scripts/eval_mini.py) constructs identical histories
from Python 3.12.13 and the official tokenizer. The [timing driver](../../scripts/bench_mini.py)
synchronizes on every prediction. After the run, the driver moved preparation
of the next input from the start of a step to the end of the preceding step
to clear a lint finding; the measured model and evaluator hashes are unchanged.

The checkpoint is [Thinking Machines Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7),
revision `ed40e7da625f594fc9c4990f5f66be24873c22d7`. The downloaded shard
matched SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`.
The JAX 0.12.1 / libtpu 0.0.53.3 run used one chip of a four-chip v5p-8.
The CPU reference used Transformers 5.27.1, PyTorch 2.12.0+cpu, BF16 and eager
attention and experts. Both expand expert values for BF16 products; neither
tests native NVIDIA FP4 activation arithmetic.

Transformers advances its own `DynamicCache` over the history in 1,024-token
chunks and scores the late suffix in one forward pass. JAX consumes the same
history then advances one token at a time. A real continuation token seeds the
256 predictions. All 200,058 valid logits, ordered visits and unordered expert
sets are compared. Instrumented parity timing includes trace transfers and
is not used as the serving benchmark. Input digests match across the two
independent environments and the uninstrumented benchmark.

| Raw outputs | Reference metadata | Per-visit comparison | Timings |
|---|---|---|---|
| Coding | [reference](coding/reference.json) | [parity](coding/parity.json) | [benchmark](coding/benchmark.json) |
| Chat | [reference](chat/reference.json) | [parity](chat/parity.json) | [benchmark](chat/benchmark.json) |

## Recommendations

Treat first-use latency, warm fresh-history latency and cached-turn latency as
separate results. The large first-use follow-up delay and the remaining
reference differences preclude a production-equivalence claim. Evaluate
future changes on these same long sessions, not on isolated short prompts.
