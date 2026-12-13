# HTTP API & CLI Reference

`torad-tpu-serve` exposes OpenAI-compatible and Anthropic-compatible endpoints from the same continuous-batching TPU engine.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Non-blocking liveness, cached HBM usage, `model_id`, `dspark` status (never blocks on `_exec_lock`) |
| `GET` | `/metrics` | Prefill/decode token counters, DSpark avg accepted tokens/step, prefix cache hit rate, active sessions |
| `GET` | `/v1/models` | OpenAI model discovery (includes `context_length` / `advertised_context`) |
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions (JSON + SSE, `reasoning_content`, `content`, `tool_calls`, `reasoning_effort`, image/PDF inputs) |
| `POST` | `/v1/messages` | Anthropic Messages API (JSON + SSE, `thinking`, `text`, `tool_use`, prompt cache breakpoints, image/PDF documents) |
| `POST` | `/v1/messages/count_tokens` | Exact token counting for Anthropic Messages payloads |

### Authentication

When started with `--api-key <SECRET>` (or `TORAD_TPU_API_KEY`), all `/v1/*` routes require either:
- `Authorization: Bearer <SECRET>` (OpenAI clients), or
- `x-api-key: <SECRET>` (Anthropic clients)

`/health` remains accessible for load-balancer / readiness probes.

### Recommended Sampling Defaults

Thinking Machines recommends non-greedy sampling for Inkling 2 Small:
- `temperature: 1.0`, `top_p: 1.0`

The TPU scheduler samples with one random key per batch. Chat, Completions,
Responses and Messages accept an integer `seed` for client compatibility, but the live response reports
`X-Torad-Seed-Supported: false`. A fixed request seed does not reproduce a TPU
generation. An adapter that honors per-request seeds must explicitly declare
`supports_request_seed`; accepting arbitrary submission keywords is not enough.

## Key CLI Flags (`torad-tpu-serve`)

The CLI supports `TORAD_TPU_*` environment overrides (see `src/torad_tpu/cli.py` for the full list):

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--host` | `TORAD_TPU_HOST` | `127.0.0.1` | Bind IP (`0.0.0.0` to expose externally) |
| `--port` | `TORAD_TPU_PORT` | `8090` | TCP listen port |
| `--model` | `TORAD_TPU_MODEL` | — | Local path, `https://`, or `gs://` sharded checkpoint prefix (or `.gguf`) |
| `--model-id` | `TORAD_TPU_MODEL_ID` | `inkling-2-small` | Public model ID returned by `/v1/models` and responses |
| `--kv-mode` | `TORAD_TPU_KV_MODE` | `int8` (auto `k8v4_for` on Mixed W3/W4) | Global KV cache mode: `k8v4_for`, `int8`, `hybrid_int4`, `int4`, or `auto` |
| `--max-context` | `TORAD_TPU_MAX_CONTEXT` | `442368` | Physical max context (`432K`, leaving `32K` compaction headroom above `400K`) |
| `--advertised-context` | `TORAD_TPU_ADVERTISED_CONTEXT` | `409600` (auto) | Context limit reported on `/v1/models` |
| `--max-batch-size` | `TORAD_TPU_MAX_BATCH_SIZE` | `32` | Maximum concurrent active decode slots |
| `--draft-depth` | `TORAD_TPU_DRAFT_DEPTH` | `7` | Tuned DSpark speculative draft depth `K in [0..7]` (`0` disables speculation; batch overrides are 1–7 so the anchor and drafts fit the fused verify kernel) |
| `--host-kv-gb` | `TORAD_TPU_HOST_KV_GB` | `224.0` | Host DDR5 RAM budget (GiB) for Tier-2 KV offload (auto-clamped to free RAM; `0` disables) |
| `--idle-offload-ttl-seconds` | `TORAD_TPU_IDLE_OFFLOAD_TTL_S` | `1800` | Seconds an idle session stays in HBM3 before offloading to Host DDR5 |
| `--kv-disk-cache-dir` | `TORAD_TPU_KV_DISK_CACHE_DIR` | — | Optional NVMe directory for Tier-3 KV spill & warm restart |
| `--mmproj` / `--no-mmproj` | `TORAD_MMPROJ_PATH` | auto from `manifest.json` | Override or disable Inkling2v vision projector loading |
| `--api-key` | `TORAD_TPU_API_KEY` | — | Optional API key required on `/v1/*` routes |
