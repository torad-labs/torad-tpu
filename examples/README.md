# Client Integration Examples

`torad-tpu-serve` speaks both the **OpenAI Chat Completions API** (`/v1/chat/completions`) and the **Anthropic Messages API** (`/v1/messages`) from the same TPU engine. Both scripts in this folder use `httpx` (already included in `torad-tpu` dependencies) so they run with zero extra packages.

## 1. Claude Code Integration (`/v1/messages`)

Point Claude Code at your local or SSH-tunneled `torad-tpu-serve` instance:

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8090"
export ANTHROPIC_API_KEY="local-tpu"   # or your --api-key secret
claude --model Inkling-2-Small
```

Multi-turn tool loops automatically hit the 1024-token SHA-256 page prefix cache (`~99.2%` cached-turn hit rate, `~2.5 s` cached TTFT p50 up to `392K` context).

## 2. OpenAI Streaming + Tool Calling (`openai_streaming_tools.py`)

Streams native `reasoning_content`, final `content`, and structured `tool_calls` over SSE:

```bash
python examples/openai_streaming_tools.py --base-url http://127.0.0.1:8090
```

Using the official `openai` Python SDK directly:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8090/v1", api_key="local-tpu")
resp = client.chat.completions.create(
    model="Inkling-2-Small",
    messages=[{"role": "user", "content": "Write a JAX function for RMSNorm."}],
    temperature=1.0,
    top_p=1.0,
    stream=True,
)
for chunk in resp:
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
```

## 3. Anthropic Messages Streaming + Vision / PDF (`anthropic_thinking_vision.py`)

Streams `thinking` and `text` blocks over `/v1/messages`, with optional local PNG/JPEG or PDF document attachment (encoded on-TPU by the bundled Inkling2v `mmproj` projector):

```bash
# Text + thinking stream
python examples/anthropic_thinking_vision.py --prompt "Compare systolic arrays vs SIMT warps."

# Attach an image or PDF
python examples/anthropic_thinking_vision.py --file diagram.png --prompt "Summarize this architecture diagram."
python examples/anthropic_thinking_vision.py --file paper.pdf --prompt "List the main kernel speedups reported."
```

## 4. Optional: Mirroring Checkpoints to Same-Region GCS (`~57 s` Cold Boots)

Streaming `251 GiB` directly from `https://models.torad.ai/...` requires zero setup. If you restart TPU VMs frequently, copy the checkpoint once into a GCS bucket in the **same region as your TPU** (e.g. `us-east5`) for `~4.7 GB/s` startup loads and `$0` GCS egress:

```bash
rclone copy --transfers 16 \
  :http,url="https://models.torad.ai/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k-20261210": \
  gs:your-us-east5-bucket/inkling-2-small-odd4   # or mirror via gcloud storage from a VM
```

(Because HTTP directory listing is disabled on R2, inspect `manifest.json` to enumerate the exact 351 object paths when scripting a mirror.)
