# Mini packed expert arithmetic — December 13, 2026

## TPU v5p: isolated NVFP4 W13 projection

The winning Pallas trial took **52.320 µs versus 287.724 µs** for the
approved agent-written JAX reference (**5.4993×**). This is a paired,
four-case measurement on the same v5p-8 with JAX 0.11.0 and libtpu 0.0.47.
It is **not** a comparison against Transformers, NVIDIA or the complete
Mini model.

Each call starts with packed activation and weight planes for one routed
expert (2,304 inputs and 2,304 interleaved gate/up outputs). The four cases
cover mixed codes and scales, each maximum zeroed separately, and an
FP32 rounding boundary. Each row below times the same reference again.
“Starting point” is the implementation the worker changed, not the
denominator of the speedup.

| Trial | Starting point | Compiled | Correct | JAX (µs) | Pallas (µs) | Speedup |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 1 | Reference | Yes | 4/4 | 287.899 | 60.553 | 4.7545× |
| 2 | Trial 1 | Yes | 4/4 | 287.631 | 59.207 | 4.8580× |
| 3 | Trial 2 | Yes | 4/4 | 287.695 | 53.590 | 5.3684× |
| 4 | Trial 3 | Yes | 4/4 | 287.748 | 54.542 | 5.2757× |
| 5 | Trial 3 | Yes | 4/4 | 287.724 | 52.320 | 5.4993× |

[Machine-readable timings, case ratios, shapes and settings](w13-v5p.json).
The separate sweep selected 384-row strips for trial 5, at **52.484 µs**.
The winning paired ratio is a geometric mean, not the best of the sweep.
The single mixed-case XProf trace gave trial 5 a *longer* device span
than trial 3 (25.594 vs 24.138 µs). It does not explain the timing win
or establish MXU utilization.

The approved revision uses one rounded reciprocal and preserves the input
weight codes and group boundaries. It has no independent original GPU
oracle. A separate CPU check of the reference matched all 32,256 output
comparisons in eager and compiled JAX, including a case that separates
three plausible FP32 operation orders. That evidence is for the reference,
not the compiled TPU kernel.

## Mini integration on TPU v5p

The [model kernel](../../models/inkling2_mini/expert_pallas.py) adapts the
winning algorithm to the project's JAX 0.12.1 and libtpu 0.0.53.3. It covers
a single routed NVFP4 activation in checkpoint mode. W13 has 2,304 input
columns; W2 uses 1,152. Both return 2,304 BF16 values. The test used
**official layer 6, expert 17 weights** and a controlled activation, not
a prompt or a live session. Both outputs matched the corresponding CPU
and TPU checkpoint projections bit for bit, including zero signs.

| Projection | Reference median (µs) | Integrated median (µs) | Median paired speedup |
| --- | ---: | ---: | ---: |
| W13 (gate/up) | 478.218 | 184.445 | 2.59× |
| W2 (down) | 339.520 | 185.241 | 1.82× |

Each projection was timed for 100 synchronized pairs with alternating
order against Mini's checkpoint implementation, separately from the
standalone MaxKernel comparison. Each speedup is the median of the
paired ratios, not a division of column medians. Neither
speedup measures attention, the complete expert block or token generation.
Grouped prefill, MXFP8 projections and Transformers mode are not accelerated
by this kernel.

### Where floating-point results can differ

- The device decoder matched all 4,096 combinations of an E2M1 nibble and
  an E4M3FN scale byte. All four approved W13 projection cases matched.
  In the mixed case, column 1,442 was one BF16 step different from the
  *old* singleton 128-row JAX implementation. The decoded inputs and alpha
  were identical. Its FP32 dot accumulated to −2,774,027 rather than
  −2,774,026.25, landing on a rounding midpoint. The new singleton and
  actual groups of two and four rows agreed on all 2,304 output words.
- An extra signed-scale stress case, outside the nonnegative scale domain
  of the approved job, differed from the dense reference by one BF16 step
  at column 1,739 (`0x3c0d` vs `0x3c0c`). The packed operands decoded
  identically and the actual grouped and singleton results agreed. This
  is why exact unpacking is not a claim of universal matrix-product parity.

## What the weight check establishes

An independent NumPy interpretation and the JAX decoder agreed bit for bit
on **31,850,496 block-scaled weights** from the
[official release](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7).
These checks used individual expert tensors, not prompts. They do not measure
session latency, model logits, routing parity, or TPU performance.

The sample straddled the format change: physical owners 19 (NVFP4) and
20 (MXFP8), experts 7 and 127, both W13 and W2. For each expert W13 was
2,304 × 2,304 with gate and up rows interleaved; W2 was 2,304 × 1,152.
Only the selected payloads and scales were compared, not the entire release.

| Sample | Count |
| --- | ---: |
| Packed payload bytes | 23,887,872 |
| Scale bytes | 1,492,992 |
| NVFP4 FP32 metadata bytes | 1,032 |
| Differing decoded BF16 or FP32 bits | 0 |

The independent check interpreted the low nibble as the even column,
applied an E4M3FN scale to each consecutive 16 inputs and kept the original
FP32 maxima and denominators separate. For MXFP8 it interpreted E4M3FN codes
with a UE8M0 scale per row per 32 inputs. It did not round expert maxima to
BF16 to reproduce Transformers. A separate round trip of the older NVFP4
row pairing recovered all 4,478,976 sampled payload and scale bytes.

[Format tests](../../models/inkling2_mini/tests/test_packed.py) also cover all
65,536 packed-byte × scale-byte pairs for each format, including signed zero,
subnormals, nonfinite encodings and mixed neighboring groups. Exhaustive
coverage here refers to the mapping of one byte and its scale, not all
possible matrix products. A BF16 operand can represent every finite scaled
NVFP4 code exactly; that does not guarantee an exact dot product or the
same accumulation order as a GPU.

## Activation and inspection checks

The first NVFP4 encoder used the weight denominator for both operands. In a
16-value block containing 6, 4.5 and fourteen zeros, that choice clipped the
second scale candidate and reconstructed 4.5 as 4. With the Mini activation
denominator **1536**, the winning scale is **384** and the packed first byte
is **0x56**, reconstructing both nonzeros exactly. The weight denominator
remains **2688**. This is an activation change, not a change to the weights.

The [encoder tests](../../models/inkling2_mini/tests/test_activation.py)
also exercise reciprocal saturation, the FP32 reduction of absolute errors
and MXFP8 exponent selection after FP32 multiplication. The independent
[NumPy loader](../../models/inkling2_mini/loader.py) now interprets a
reserved UE8M0 scale (255) as NaN, not an exponent of 128.

For the source of these conventions see the
[Mini quantization configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/hf_quant_config.json),
[vLLM NVFP4](https://github.com/vllm-project/vllm/blob/ab18334a4f60da74db7de89fe95594e5ed0cda36/vllm/models/inkling2/nvidia/ops/nvfp4.py),
[vLLM MXFP8](https://github.com/vllm-project/vllm/blob/ab18334a4f60da74db7de89fe95594e5ed0cda36/vllm/models/inkling2/nvidia/ops/mxfp8.py)
and [SGLang routed quantization](https://github.com/sgl-project/sglang/blob/48177212585eeaabca4db7e434c00a9c8a7ae604/python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh).
The checkpoint identifies the activation formats and scale-selection rule,
but does not specify every intermediate rounding boundary.

## Projection arithmetic and known limits

The [opt-in model path](../../models/inkling2_mini/inference.py) retains
the original packed planes for W13 and W2. The FP32 order matters, even
at ordinary magnitudes. With activation maximum 6 and owner 19 expert 63
W2, the combined scale from
[the published product order](https://github.com/vllm-project/vllm/blob/ab18334a4f60da74db7de89fe95594e5ed0cda36/vllm/models/inkling2/nvidia/ops/moe.py#L347-L354)
had bits `0x34f529f3`; multiplying two separately rounded quotients gave
`0x34f529f2`. This is a difference in the scale, not proof of a different
output token. The checkpoint path uses the product of maxima times one
rounded reciprocal of the product of denominators.

For both formats the FP32 routing weight enters
[the capped SwiGLU activation](https://github.com/vllm-project/vllm/blob/ab18334a4f60da74db7de89fe95594e5ed0cda36/vllm/models/inkling2/nvidia/ops/activation.py#L63-L79)
before BF16 rounding and re-encoding for W2. The already-weighted BF16 W2
outputs are summed in FP32 in the original router-slot order. The default
Transformers comparison path retains its previous arithmetic.

**Subnormal limit.** For a synthetic input with only column zero set to
2⁻¹⁰⁴, the JAX CPU backend flushed subnormal FP32 multipliers to zero.
The table uses real owner 19, expert 63 weights. The reference column
assumes gradual underflow, not a measured NVIDIA or TPU result.

| Projection | FP32 multiplier bits | BF16 with gradual underflow | JAX CPU BF16 |
| --- | --- | --- | --- |
| W13 row 443 | `0x0013cc89` | `0x0986` | `0x0000` |
| W2 row 428 | `0x0028dc53` | `0x89fd` | `0x8000` |

Changing the order of the two divisions did not fix these cases. Moving
scales through the dot would change the arithmetic for ordinary inputs.
The CPU result does not establish how either accelerator handles those
multipliers.

The rejected first draft used two quotients and a synthetic activation
denominator of 2688. None of the paired results above use that draft.
No end-to-end session or native GPU parity measurement was made here.

## Focused validation

The integration run passed 69 CPU tests, including the permanent Small
fast-path invariants. Ruff passed for the changed Python files. The
[new tests](../../models/inkling2_mini/tests/test_expert_pallas.py) cover
device selection, both widths, scale/code pairs, zero signs, and rounding
boundaries. On v5p the routed handoff matched the prior checkpoint path.
The device test used the approved standalone JAX computation for W13;
the CPU suite compares full outputs to the project implementation with
additional independent fixed-word checks.

Rig acknowledged destruction after 2.58 hours ($8.56). With the earlier
$0.83 setup session, the two allocations cost $9.39 in total.

Across the initial CPU checks, 47 Mini cases passed: 11 activation, 10 packed
format, 9 loader, 8 checkpoint expert, 6 grouping and 3 default-path algebra
cases. The 11 permanent Small fast-path invariants also passed, including
the three requiring four logical JAX CPU devices. These were targeted runs,
not a pass of the complete repository suite. No short model prompts were used.
