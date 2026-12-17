# Inkling 2 Mini: text inference

Run one plain-text turn on a single JAX device, using the
[official checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7)
directly. No GGUF, TQ4 bake, calibration or conversion through Small's INT4 path is needed.
Install the project and the JAX runtime appropriate for your device. Allow space
for 17.59 GiB of weights plus KV, compiler and temporary memory.

For a long review, supply a local `coding-session.txt` containing the task,
relevant files, edits, tool results and the next question.

```bash
python -m torad_tpu.models.inkling2_mini - --checkpoint --max-new-tokens 1024 < coding-session.txt
```

Use `-` for stdin so long histories don't hit the OS argument-size limit.
A positional string also works. `--checkpoint` selects the checkpoint activation
recipe; omitting both mode flags selects the Transformers comparison.

On a TPU VM, set `JAX_PLATFORMS=tpu` to require TPU placement rather than allow a CPU backend. This path uses a single device, not four-way tensor parallelism.

Pass `--source /path/to/snapshot` to use an existing snapshot instead of reading
the pinned revision from Hugging Face. It needs the config, quantization config,
safetensors index and shard, and `tokenizer.json`. The command uses the official
tokenizer with thinking effort zero and prints the visible answer. The default
`--max-new-tokens 384` also counts protocol and reasoning tokens. Even at effort zero, a short budget can expire before the visible answer starts.

This CLI defaults to the **single-sequence reference** (`--tp4` selects the 4-chip `TP=4 / EP=4` engine instead).
It executes the six-layer prelude once, layers 6–17 three times and the final
six layers once. Weights are shared, but each of the 48 visits gets independent
KV and short-convolution history. During prefill, tokens routed to the same
expert share its projection, then return to their original slots for reduction.
The maximum internal tile is 128 rows on the reference path and 1,024 on
the shared checkpoint path. Neither limits the session length.
Local histories wrap at 1,024; global histories grow with requested capacity.

## 4-Chip Cloud TPU `v5p-8` Serving (`TP=4 / EP=4` + 3-Layer DSpark MTP)

Pass `--model thinkingmachines/Inkling-2-Mini` (or a local Mini snapshot directory) to `torad-tpu-serve` or `scripts/serve.py` to serve Mini on 4-chip `v5p-8` through Small's full HTTP/SSE serving stack (`LiveTPUv3Scheduler`, OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, 1024-token prefix KV reuse, `BackgroundShapeWarmer`, `NumericalCanaryV3`):

```bash
python -u scripts/serve.py \
  --host 127.0.0.1 --port 8090 \
  --model thinkingmachines/Inkling-2-Mini \
  --kv-mode int8 --max-context 442368 --max-batch-size 32 --draft-depth 7
```

- **Zero weight requantization**: [`tp4_engine.py`](tp4_engine.py), [`moe_ep4_pallas.py`](moe_ep4_pallas.py), and [`kernels_fast.py`](kernels_fast.py) keep Mini's official packed NVFP4 (layers 0–19) and MXFP8 (layers 20–23) weights (`E_loc = 32` experts/chip) and published checkpoint activation arithmetic (`Four Over Six` MAE for NVFP4, `UE8M0` for MXFP8).
- **Shared Small Pallas kernels**: Reuses Small's `prefill_flash_band_pallas_v3`, `swa_ring_verify_flash_pallas_v3`, `chunked_prefill_attention_v3`, `global_paged_attention_concurrent_v4`, `attn_res_mix_norm_v3`, `post_conv_res_*_pallas_v3`, and `update_*_v3` in-place HBM updaters across all 48 visits, plus Small's DSpark RoPE, two-way paged attention, and recurrent Markov head inside [`dspark_mtp.py`](dspark_mtp.py) (`mtp.safetensors`).
- **Verification status**: real Claude Code sessions with at least 200,000 input tokens are **not verified**. On December 16 they ran end to end on a physical 4-chip `v5p-8` (one session: 242,790 tokens prefilled in 21.3 s, 264–322 tok/s per stream), but the replay client failed all three c=1 runs and both c=4 attempts, mostly because Mini called `Bash`, a tool the client does not offer. The 4-chip logits match the 1-chip checkpoint and native B200 references at the top token on 97.3–98.8% of 256 positions. Details: [December 15–16 report](../../reports/inkling2-mini-tp4-v5p8-20261215/README.md).

## Shared attention on TPU

`--shared-attention` implies `--checkpoint` on the text CLI. In Python, pass
`expert_mode="checkpoint", shared_attention=True` to `MiniModel`.
The [adapter](shared_attention.py) calls Small's Flash sliding-window prefill,
ring verification and chunked global attention with Mini's 24 query heads,
8 KV heads and 8,192 log-scaling floor. It keeps BF16 KV in a local ring or
a two-page near ring plus sealed global pages. No INT8 or INT4 KV conversion
is involved. Each chronological visit still owns its own history.

A full page groups 8,192 assignments by expert. Each run processes up to
128 rows, carrying each assignment's own route weight. Busy experts take
multiple runs; no rows are dropped. Smaller tails use the reference tile
widths. This lets many tokens reuse a decoded weight tile on the TPU.

The blockwise path changes projection shapes and softmax rounding. It is
opt-in, not a bit-exact substitution. Small's signed-integer MoE kernels do
not implement the checkpoint's nonlinear FP4 codebook and block scales.
Use the [paired replay commands](../../scripts/README.md#mini-compare-native-logits-and-time-the-checkpoint-path)
to compare both paths against native B200 logits. The [202k/206k comparison](../../reports/inkling2-mini-native-20261213/README.md)
covers checkpoint mode **without** shared attention. Neither the initial
shared implementation nor the newer full-page version has a completed
physical TPU comparison.

## Expert precision

Both paths use the original checkpoint. No expert weights get a new codebook,
a fitted scale, or a lower bit width. The difference is **where rounding happens**.
At the output head, checkpoint mode keeps the BF16 operands' FP32 dot result
through logit softcapping, matching the [native Mini configuration](https://github.com/vllm-project/vllm/blob/ab18334a4f60da74db7de89fe95594e5ed0cda36/vllm/models/inkling2/configs.py#L219-L220).
The Transformers comparison rounds the dot to BF16 first.

- The default follows the Transformers comparison: it rounds NVFP4 weight
  maxima to BF16 and folds the outer scale into each BF16 weight before
  contraction. Inputs to the expert projections are not encoded as FP4 or FP8.
- To use the checkpoint activation recipe, construct
  `MiniModel(mini.config, mini.load(), expert_mode="checkpoint")` with a fresh
  load. Do not reuse the weight dictionary staged by the default model. The
  checkpoint path shares each row's activation encoding across its selected
  W13 projections. It applies the route weight inside the gated activation
  before encoding each expert's W2 input. W2 outputs are combined in
  router-slot order.

The [activation encoders](activation.py) implement the recipes in the
[pinned quantization config](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/hf_quant_config.json).
NVFP4 uses a per-row maximum and compares 16-value blocks scaled toward
6 or 4, choosing the lower mean absolute reconstruction error (6 on a tie).
MXFP8 uses 32-value blocks, E4M3FN values and UE8M0 scale bytes.
Quantizing activations is lossy by design. It does not requantize any weights.

The [Mini implementation in vLLM](https://github.com/vllm-project/vllm/blob/ab18334a4f60da74db7de89fe95594e5ed0cda36/vllm/models/inkling2/nvidia/ops/nvfp4.py)
and [SGLang's routed quantizer](https://github.com/sgl-project/sglang/blob/48177212585eeaabca4db7e434c00a9c8a7ae604/python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh)
use **1536 for activations**, not the **2688** stored for weights. This leaves room for
the second candidate: mapping the largest magnitude to 4 needs a block
scale of 384, compared with 256 when mapping it to 6.

For NVFP4 the [decoder](packed.py) reads even input columns from the low
nibble. Each 16-column block has its own E4M3FN scale `S`. Taking `S/2` and
`3S/2` as the two bases, a sign, a zero case and powers of two recover all
16 E2M1 codes. Each finite code times its block scale is exactly representable
in BF16. This does **not** make E2M1 a signed INT4 multiplier.

The checkpoint path accumulates the matrix product in FP32. For NVFP4 it
multiplies the two FP32 maxima, multiplies that product by the rounded FP32
reciprocal of the product of the two denominators, then applies this factor
to the completed dot before rounding to BF16. Forming two quotients and
multiplying them is algebraically equivalent but can round differently.
Rounding weights to BF16 before the contraction, as Transformers does,
is different again. MXFP8 has no NVFP4 outer factor.

The [Pallas path](expert_pallas.py) uses the original packed weights for
both W13 and W2 on TPU. It serves single-row checkpoint projections and
the shared path's 128-row NVFP4 runs. It forms the two
reference bases from each block scale and reconstructs only the current
weight tile in on-chip memory. The matrix unit multiplies BF16 operands
with FP32 accumulation; it does not treat the nibbles as linear INT4.
JAX decodes the activation outside the kernel. Other group widths,
MXFP8, CPU and the Transformers comparison use JAX projections.

The [format checks and TPU projection results](../../reports/inkling2-mini-packed-formats-20261213/README.md)
compare the decoders to independently interpreted weights and the Pallas
W13 projection to the approved JAX reference. These checks do not establish
NVIDIA hardware parity or end-to-end throughput. The [previous single-chip
results](../../reports/inkling2-mini-long-sessions-20261212/README.md)
measured the earlier BF16 comparison path on shorter histories. They do not
validate this arithmetic. For end-to-end evidence use Small's 250k/291k
source histories or 200k/280k/380k public replays, including a follow-up
against the existing KV and convolution state.

## Use the Python interface

```python
from pathlib import Path

from torad_tpu.models.inkling2_mini.inference import MiniModel
from torad_tpu.models.inkling2_mini.loader import MiniCheckpoint
from torad_tpu.models.inkling2_mini.text import generate_text, load_tokenizer

mini = MiniCheckpoint()
model = MiniModel(mini.config, mini.load())
tokenizer = load_tokenizer(mini)
prompt = Path("coding-session.txt").read_text(encoding="utf-8")
print(generate_text(model, tokenizer, prompt,
                    max_new_tokens=1024, eos_token_id=mini.index.config["eos_token_id"]))
```

To reuse a prefix, start with `cache = model.init_cache(capacity)`. Calling
`logits, cache = model.prefill(ids, cache)` advances that state and returns the
next-token logits over the unpadded vocabulary. Pass only new IDs on later
calls. Start a fresh cache for each independent request. For greedy token IDs,
use `model.generate(ids, max_new_tokens=1024, eos_token_id=200006)`.

## Inspect official text weights

Opening the checkpoint reads metadata, not the full shard. To inspect the precision
boundary without loading the whole model:

```python
from torad_tpu.models.inkling2_mini.loader import MiniCheckpoint

mini = MiniCheckpoint()  # Or MiniCheckpoint("/path/to/local/snapshot")
for layer in (19, 20):
    expert = mini.read_expert(layer, expert=0)
    print(layer, expert.gate.shape, expert.up.shape, expert.down.shape)
```

Only this inspection helper decodes selected expert rows to NumPy float32.
For the actual load, choose a device with room for **17.59 GiB** of text payload
plus runtime and layout overhead:

```python
import jax

weights = mini.load(device=jax.devices()[0])
print(weights["model.llm.layers.0.mlp.experts.w13_weight"].shape)
```

The result contains the original 822 text tensors once, not one copy per loop
visit. Keys are the source names. BF16 and F32 tensors retain their dtypes.
Packed U8 and E4M3 data are stored as raw uint8 bytes; consult
`mini.tensors[name].dtype` and `mini.index.quant_groups[name]` for their source
type and projection recipe. Vision and the separate MTP drafter are not loaded.

- Layers 0–19: NVFP4 E2M1, low nibble first, E4M3 scales per 16 inputs,
  multiplied by expert amax divided by the bank's outer denominator.
- Layers 20–23: MXFP8 E4M3, UE8M0 scale per row per 32 input channels.
  The stored scale planes are row-wise despite the 32 × 32 metadata hint.
- The loader retains interleaved gate/up rows in `w13_weight`.
  The default comparison path pairs output rows when constructing the model;
  the checkpoint path consumes the original column pairs.
