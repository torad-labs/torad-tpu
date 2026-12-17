# Inkling 2 Mini: native B200 vs one v5p device, 2026-12-13

The checkpoint-mode TPU path agreed with native vLLM on **503 of 512**
next-token choices (98.24%). Mean per-position logit cosine was **0.986290**.
This is one public coding trajectory and its recorded next turn, not a
multi-session or extended-chat result. It is not exact parity.

## Full-vocabulary comparison

| Turn | Input IDs | Context at first target | Top-1 agreement | Mean cosine | Min cosine | Top-5 overlap | Mean KL, nats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 202,179 | 201,923 | 250/256 (97.66%) | 0.985484 | 0.850362 | 73.44% | 0.169167 |
| Cached | 206,155 | 205,899 | 253/256 (98.83%) | 0.987097 | 0.465658 | 80.08% | 0.081580 |

[Full metrics](original.json) · [Disagreements and worst rows](original-outliers.json) ·
[B200 metadata](native/capture.json) · [TPU metadata](original/capture.json)

Both sides scored the same final 256 **recorded** tokens per turn. For each
target, the preceding token's hidden state predicts it. Comparison uses all
200,058 post-cap logits, FP64 reductions, and KL in the native-to-TPU direction.
No generated text enters the history: vLLM sampled and discarded one token
per turn; TPU scoring generated none. These are not free-running matches.

The B200 reused 202,176 tokens (64-token blocks). The TPU forked immutable
state after 201,922 tokens, immediately before the first cold predictor.
Both consumed the actual remaining IDs, including the new tool call and result.

## Findings

- The worst cached cosine (zero-based scoring offset 58) still yielded the
  same top token on both devices, with probability above 99.9% on each.
- Four disagreements had native confidence above 99.9%. At cold offset 20
  the native model gave the recorded token 99.94% probability; the TPU gave
  it approximately 7.35e-9. Near ties cannot explain all differences.
- Target perplexity changed from 1.1263 to 1.2392 cold and 1.2018 to 1.2750
  cached. Full logits alone do not identify the first divergent layer.
  Native hidden states and expert routes were not captured.

### Output head correction after capture

The [native head](https://github.com/vllm-project/vllm/blob/ab18334a4f60da74db7de89fe95594e5ed0cda36/vllm/models/inkling2/configs.py#L219-L220)
retains an FP32 projection. The measured TPU version narrowed it to BF16
before softcapping. Inverting the cap with `30 × atanh(logit / 30)` placed
all 102,429,696 TPU values within 1% of a BF16 step of the grid, versus
about 2% of the native values. Simulating BF16 rounding of the recovered
native projections did not change any of the 512 winners. The correction
in checkpoint mode has not been remeasured on TPU; these figures describe
the saved runs and do not establish that the nine disagreements are fixed.

## Timing and shared attention

The baseline ran on **one** device of a v5p-8, without Small's attention.
Dispatch passed positions 16,384 and 196,608 at 798.86 and 8,987.17 seconds
inside the same 202,179-token prefill (about 22 input tokens/s between
markers). This is not synchronized TTFT or decode throughput. The baseline
captured scores only; neither turn has a greedy timing result.

Mini's optional [adapter](../../models/inkling2_mini/shared_attention.py)
calls Small's existing local Flash and global paged kernels with BF16 KV.
The blockwise path also changes projection shapes and score rounding.
CPU interpretation checked masks and cache updates; the project AOT harness
compiled local and global operators for virtual v5p at capacity 206,410,
including the actual prefill, tail and decode widths. The subsequent physical
run reached the reservation's hard stop before either the timing or scoring
report was written. **There are no shared-path parity, TTFT, generation counts
or sustained decode results.** No speedup is established.

Keep the adapter opt-in. Compare it with both the saved native and unchanged
TPU logits before promoting it. Inspect matched intermediate states for the
confident disagreements before attributing them to any particular operation.
This trial predates the 1,024-row prefill and grouped Pallas projections
now available on the shared path. Its results cannot be attributed to them.

## Subsequent CPU scheduling check

[First-visit scheduling measurements](owner0-schedule.json) use the same
public replay and the 201,922-token snapshot. The recorded expert IDs come
from CPU execution of the first visit through routing with the original
attention arithmetic. They do not come from either GPU or TPU capture.
To isolate grouping, both schedules used those same routes and inexpensive
four-channel test projections. Every run, slot and restored sum was checked
against independent per-slot calculations. Counts are per projection.

| Input to schedule | Old → new projected rows | Old → new expert runs | Median CPU scheduling time |
| --- | ---: | ---: | ---: |
| Cold, 202,179 IDs | 21,710,342 → 3,707,014 | 169,766 → 29,115 | 222.90 → 107.98 ms |
| Reused context, 4,233 additional IDs | 448,149 → 88,725 | 3,543 → 735 | 4.73 → 2.48 ms |

These 12 paired trials exclude compilation and the actual expert matrices.
They measure **scheduling**, not full-model speed. The compute saved depends
on the routes in each visit; these figures cannot be extrapolated to all 48.

## Reproduction

Follow the [paired replay commands](../../scripts/README.md#mini-compare-native-logits-and-time-the-checkpoint-path)
with `--bench-traces` pointing to the first 200k lane of the
[public replay manifest](../../scripts/claude_code_replay_inputs/MANIFEST.json).
Input: [Nebius SWE-rebench trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories)
(CC BY 4.0), revision `ed7fa382d5a6bbdd1524a0fde184f76fc88982e8`,
`python_spring2026/train-00010-of-00037.parquet`, row 163. The rendered pair
contains 63 and 65 messages. Neither history was padded or repeated.

Both devices loaded the official checkpoint at revision
`ed40e7da625f594fc9c4990f5f66be24873c22d7`. The TPU used JAX 0.12.1,
libtpu 0.0.53.3, original NVFP4/MXFP8 expert banks and checkpoint activation
encoding. The reference used the [pinned vLLM exporter](../../scripts/mini_native_reference.py).
The unchanged TPU capture predates the optional blockwise branch.

SHA-256 (large arrays excluded from Git):

```text
65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1  model-00001-of-00001.safetensors
5997562cc3540c6698df39de3c5e9df965c51f44cb4970be28f9cc7a5e8b85d6  t200000-lane00.json
010032016f245f55725ffb94491e2337f19ea03192f5092a68a9aa623e563a55  captured-code-200000.npz
020fab844fb764cc62b91203d539bc812b30480e081532461a218951ddd49b10  baseline inference.py
d46e0c7401ae61923a36943a6eb76314df2a35e62c3ee70d4c3455b5d9182542  native/cold.npz
27c54180753205bcee9b82719ac6dc9cac762bb8d135d4353f51b5ffef3833e6  native/followup.npz
f7afe7ed38da5e9854faa3c210a81e20c70c5f310c67b545179afad484e2bdd2  original/cold.npz
6154ce3f2e14932507e48bf55fb334a95c62b5dd3e5e4fbdef27c3df9de9a85d  original/followup.npz
```
