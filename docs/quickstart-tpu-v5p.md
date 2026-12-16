# Quickstart: Serving Inkling 2 Small on Cloud TPU `v5p-8`

This guide takes a fresh **4-chip Cloud TPU `v5p-8`** VM (Ubuntu 22.04+ `x86_64`) from zero to a live OpenAI + Anthropic API endpoint serving the pre-quantized non-abliterated **Inkling 2 Small (Mixed W3/W4 Odd-INT4 + `k8v4_for`)** checkpoint in a few minutes.

## 1. Provision a `v5p-8` TPU VM

```bash
gcloud compute tpus tpu-vm create inkling-v5p \
  --zone=us-east5-a \
  --accelerator-type=v5p-8 \
  --version=v2-alpha-tpuv5 \
  --spot
```

SSH into the VM (forwarding port `8090` locally if you want to query from your laptop):

```bash
gcloud compute tpus tpu-vm ssh inkling-v5p --zone=us-east5-a -- -L 8090:127.0.0.1:8090
```

## 2. Create the Python 3.12 TPU runtime environment

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv --python 3.12 ~/tpu_venv
uv pip install --python ~/tpu_venv/bin/python \
  "jax[tpu]==0.12.1" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html \
  numpy ml_dtypes "tokenizers>=0.20,<1.0" fastapi uvicorn httpx anyio Pillow pypdfium2
```

Verify JAX sees all 4 TPU v5p chips:

```bash
~/tpu_venv/bin/python -c "import jax; devs = jax.devices(); print(jax.__version__, len(devs), devs)"
```

## 3. Download and verify `torad-tpu-serve`

```bash
curl -fsSL -o torad-tpu-serve-5e0783a-linux-x86_64.tar.gz \
  https://models.torad.ai/releases/torad-tpu-serve/torad-tpu-serve-5e0783a-linux-x86_64.tar.gz

echo "5aca96df00b0c2fff65f78bde5b6897ed9d1102d2aeb7bf3967862496537e35c  torad-tpu-serve-5e0783a-linux-x86_64.tar.gz" | sha256sum -c -

mkdir -p ~/torad-serve
tar -xzf torad-tpu-serve-5e0783a-linux-x86_64.tar.gz -C ~/torad-serve
```

## 4. Launch the server

Raise `vm.max_map_count` (needed for large mmap/XLA allocations on Cloud TPU VMs) and start `torad-tpu-serve`:

```bash
sudo -n sysctl -w vm.max_map_count=4194304 >/dev/null 2>&1 || true

VIRTUAL_ENV="$HOME/tpu_venv" ~/torad-serve/torad-tpu-serve/torad-tpu-serve \
  --host 127.0.0.1 \
  --port 8090 \
  --model-id Inkling-2-Small \
  --model "https://models.torad.ai/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k-20261210" \
  --kv-mode k8v4_for \
  --max-context 442368 \
  --max-batch-size 32 \
  --draft-depth 7
```

Notes:
- Do **not** pass `--dspark`, `--tokenizer`, or `--mmproj`. The checkpoint's `manifest.json` bundles the native stock `mtp.safetensors` DSpark drafter, stock `tokenizer.json`, and content-addressed stock vision projector (`mmproj-f7f518e8ebe3b2c1.gguf`), and `torad-tpu-serve` verifies its SHA-256 automatically.
- **Faster repeated boots (`~57 s`)**: Streaming `251 GiB` directly over HTTPS works with zero setup; if you restart TPUs frequently in the same region, mirror the checkpoint once to a GCS bucket in that TPU's region (`gs://your-bucket/...`) and pass the `gs://` prefix to `--model` for `~4.7 GB/s` loads and zero GCS egress.
- **External access**: Pass `--host 0.0.0.0 --api-key "<secret>"` if binding outside localhost/SSH tunnel.

## 5. Verify `/health` and send a test request

```bash
curl -fsS http://127.0.0.1:8090/health
```

OpenAI Chat Completions:

```bash
curl -fsS http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Small",
    "messages": [{"role": "user", "content": "Explain what a TPU MXU does in two sentences."}],
    "max_tokens": 256,
    "temperature": 1.0,
    "top_p": 1.0
  }'
```

Anthropic Messages API:

```bash
curl -fsS http://127.0.0.1:8090/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "Inkling-2-Small",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Explain what a TPU MXU does in two sentences."}]
  }'
```

## Troubleshooting

- **Slow startup or OOM on low-RAM VMs**: `--host-kv-gb` defaults to `224` GiB and automatically clamps to available Linux `MemAvailable` minus `48` GiB reserve. Pass `--host-kv-gb 0` to disable Tier-2 Host DDR5 KV offload.
- **No live XLA stalls**: Foreground boot compiles only the 7 essential serving shapes; remaining buckets warm in the background while live requests pad into already-warm shapes.
- **Tearing down Spot/On-Demand TPUs**: Remember to delete your TPU VM (`gcloud compute tpus tpu-vm delete inkling-v5p --zone=us-east5-a`) when done.
