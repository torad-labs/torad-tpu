# Inkling 2 Mini on one v5p chip · December 12, 2026

> **Historical diagnostic only.** This is an earlier implementation and a retired
> workload. The current evaluator no longer runs these short cases. Use the
> [long-session results](../inkling2-mini-long-sessions-20261212/README.md) for the current port.

## Summary

The JAX port and an independent Transformers run of the same official weights
picked the same next token at **94 of 96** positions. Both differences were
in prose. Mean logit cosine was **0.994708**, but the minimum was **0.818928**.
The port decoded at **27 tokens/s** at batch one. Prompt processing was nearly
as slow: a warm 1,056-token prompt took **34.92 s** to produce its first token.

These are measurements of the [single-device text implementation](../../models/inkling2_mini/README.md),
not evidence of identical free-running generation or native NVIDIA FP4 arithmetic.

## Metrics

### Next-token agreement

Each case scores 16 consecutive predictions over all 200,058 valid vocabulary
entries. Cosines compare raw logit vectors. KL is reference to JAX, in nats.

| Input | Prompt tokens | Same top token | Mean cosine | Min cosine | Mean KL |
|---|---:|---:|---:|---:|---:|
| Prose | 32 | 14/16 | 0.999376 | 0.998462 | 0.005721 |
| Code | 32 | 16/16 | 0.994557 | 0.959486 | 0.001624 |
| Math | 32 | 16/16 | 0.999603 | 0.997934 | 0.001190 |
| Archive | 128 | 16/16 | 0.981834 | 0.818928 | 0.002896 |
| Archive | 512 | 16/16 | 0.997741 | 0.993690 | 0.001892 |
| Archive | 1,056 | 16/16 | 0.995139 | 0.954499 | 0.002352 |
| **All** | | **94/96** | **0.994708** | **0.818928** | **0.002613** |

The first prediction after prefill matched **6/6** times (mean cosine 0.997691);
subsequent cached predictions matched **88/90** times (0.994509). Mean top-five
overlap was 95.21%. The 95th percentile KL was 0.012447 and the largest absolute
logit difference was 6.5201. Perplexity over these targets was 2.07629 for
Transformers and 2.07561 for JAX (−0.033%). This small sample does not establish
a quality difference.

### Batch-one latency and throughput

| Prompt tokens | First call to first token | Warm time to first token | Warm prefill tok/s | Warm decode ms/token | Warm decode tok/s |
|---:|---:|---:|---:|---:|---:|
| 32 | 23.99 s | 1.05 s | 30.47 | 36.86 | 27.13 |
| 128 | 26.82 s | 4.20 s | 30.45 | 36.84 | 27.15 |
| 512 | 39.74 s | 16.85 s | 30.38 | 37.02 | 27.01 |
| 1,056 | 58.54 s | 34.92 s | 30.24 | 37.04 | 27.00 |

The first call for each shape includes any compilation, not a fresh process
per shape. Warm figures are medians of three runs without tracing. Timing ends
prefill when the first greedy token is available on the host. Decode measures
the next 16 synchronized one-token advances per run, ignoring EOS for timing.
Loading, tokenization, empty-cache allocation and HTTP are excluded. Only the
JAX implementation was timed.

## Findings

**Cosine alone missed both changes in token choice.** A separate run without
tracing reproduced both differences. Each cell below gives probabilities in
the token order shown. Offsets start at zero for the first prefill prediction.

| Prose offset | Tokens | Transformers | JAX |
|---:|---|---:|---:|
| 1 | ` pole` / ` stick` | **37.52%** / 30.03% | 30.63% / **33.31%** |
| 13 | ` way` / ` safe` | **27.90%** / 26.40% | 21.42% / **32.99%** |

The cosines at these positions were 0.998462 and 0.999074. Conversely, at the
lowest cosine (128-token archive, offset 13), both chose ` to`: 99.40% in
Transformers and 99.77% in JAX.

**Internal agreement dropped across the three passes through the same core.**
Across 4,608 visit/position pairs, mean post-layer hidden cosine was 0.992451.
On average 95.36% of the eight routed experts were shared, but the entire
unordered set matched only 72.94% of the time.

| Stage (zero-based visits) | Mean hidden cosine | Min hidden cosine | Expert overlap | Identical sets |
|---|---:|---:|---:|---:|
| Prelude (0–5) | 0.999903 | 0.995721 | 99.26% | 94.10% |
| Core pass 1 (6–17) | 0.998670 | 0.953914 | 98.49% | 88.45% |
| Core pass 2 (18–29) | 0.991024 | 0.606020 | 94.82% | 68.66% |
| Core pass 3 (30–41) | 0.983718 | 0.444260 | 91.36% | 55.21% |
| Coda (42–47) | 0.992879 | 0.591727 | 94.25% | 64.76% |

The lowest hidden cosine occurred in code at visit 41 (physical layer 17).
By visit 47, mean hidden cosine was 0.997439 and the minimum was 0.958997.
These observations locate the largest differences, not their cause.

## Reproduction

- [Official checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7)
  at `ed40e7da625f594fc9c4990f5f66be24873c22d7`. Verified shard SHA-256:
  `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`.
- **Reference:** Transformers 5.27.1, PyTorch 2.12.0+cpu,
  `Inkling2LoopForConditionalGeneration`, BF16, eager attention and experts.
  Transformers independently unpacked the weights and ran a full causal
  forward pass without a cache. No converted GGUF was used.
- **Candidate:** JAX 0.12.1, libtpu 0.0.53.3, chip 0 of a v5p-8. The port kept
  18,889,358,496 text-weight bytes in their original formats, expanding selected
  NVFP4 and MXFP8 experts for BF16 products without requantizing them.
- Follow the [three evaluation commands](../../scripts/README.md#mini-compare-the-original-checkpoint-and-time-the-jax-port).
  [The evaluator](../../scripts/eval_mini.py) feeds a prompt, then 15 fixed
  continuation tokens to the cached model. Both implementations therefore see
  the same history even when their predictions differ. [The timer](../../scripts/bench_mini.py)
  instead feeds back each greedy prediction.
- [Parity by case and visit](parity.json) · [Individual timed samples](benchmark.json) ·
  [Token probabilities](diagnostic.json). The last file is a separate diagnostic:
  replay prose, log128 and code without the visit callback, apply FP64 softmax
  to both sets of logits, and retain the union of the two top-two lists at each
  disagreement and at each case's minimum cosine.

## Recommendations

Before treating the port as equivalent, compare intermediate activations and
router scores on the same prefixes to find where the differences first grow.
Measure free-running continuations separately. For performance, profile prompt
processing first: time to first token grew roughly in proportion to prompt
length. The timings do not identify a hardware bottleneck or predict throughput
for four chips, concurrent requests or longer contexts.
