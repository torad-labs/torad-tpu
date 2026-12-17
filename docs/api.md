# HTTP API & CLI Reference

`torad-tpu-serve` exposes OpenAI-compatible and Anthropic-compatible endpoints from the same continuous-batching TPU engine.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Non-blocking liveness, cached HBM usage, `model_id`, `dspark` status (never blocks on `_exec_lock`) |
| `GET` | `/metrics` | Prefill/decode token counters, DSpark avg accepted tokens/step, prefix cache hit rate, active sessions |
| `GET` | `/v1/models` | OpenAI model discovery (`data[].context_window` reports the advertised limit) |
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions (JSON + SSE, `reasoning_content`, `content`, `tool_calls`, `reasoning_effort`, image/PDF inputs) |
| `POST` | `/v1/messages` | Anthropic Messages API (JSON + SSE, `thinking`, `text`, `tool_use`, prompt cache breakpoints, image/PDF documents) |
| `POST` | `/v1/messages/count_tokens` | Exact token counting for Anthropic Messages payloads |

### Authentication

The CLI and programmatic HTTP launcher use `TORAD_TPU_API_KEY` unless an explicit key is
supplied. With a key configured, all `/v1/*` routes and `/metrics` require either:
- `Authorization: Bearer <SECRET>` (OpenAI clients), or
- `x-api-key: <SECRET>` (Anthropic clients)

`/health` remains accessible for load-balancer / readiness probes.

### Recommended Sampling Defaults

Thinking Machines recommends non-greedy sampling for Inkling 2 Small:
- `temperature: 1.0`, `top_p: 1.0`

The first stochastic token after prefill is sampled from up to 64 candidates per chip.
At `top_p: 1.0`, subsequent full-vocabulary DSpark verification is not subject to that
prefill candidate limit. Matching request parameters do not imply identical sampling support.

The TPU scheduler samples with one random key per batch. Chat, Completions,
Responses and Messages accept an integer `seed` for client compatibility, but the live response reports
`X-Torad-Seed-Supported: false`. A fixed request seed does not reproduce a TPU
generation. An adapter that honors per-request seeds must explicitly declare
`supports_request_seed`; accepting arbitrary submission keywords is not enough.

## Isolated long-context measurement

`TORAD_TPU_MIN_MESSAGE_INPUT_TOKENS` is an HTTP application setting, not a client option.
Its default is `0` (disabled). Set it to `200000` **only on the isolated acceptance server**.
This mode requires an API key and serves generation only through Messages. Other generation
routes (including QGRE), administrative routes (including warm-state import) and the offline
batch worker are not started. Authenticated model discovery remains available. A shorter rendered
`/v1/messages` input receives HTTP 400 before quota reservation or scheduler
submission. Isolated runs do not enqueue extra prefill for automatic prefix pinning or publish
compile caches to shared mirrors. The minimum includes cached tokens. It does not alter the count-tokens endpoint.

On this server, authenticated `/metrics` exposes a process identity, the manifest SHA-256 after
verifying each weight shard and bundle, the loaded tokenizer's SHA-256, device kinds,
build and model IDs, and effective KV and
draft settings under `deployment`. The aggregate request count and digest are in `message_window`.
Pass the initial snapshot's `slo.now` as `slo_since` to exclude earlier completions from rolling
latency statistics without resetting the recorder. On the final scrape, `timings_after` takes
the initial `flight_recorder.total_recorded` sequence number. Only the isolated server returns
`stream_timings`: a hashed request tag, output tokens, device-prefilled and cached tokens,
TTFT, maximum inter-token gap, scheduler phase times, temperature and top-p for retained
completions after that sequence. The report omits tags. Queue, prefill, decode, pause and
parking times are wall time in each scheduler state, not isolated TPU execution time.
Server TTFT includes request body parsing, rendering, tokenization and queue time until the
first output chunk. It does not measure network delivery or client display time.
DSpark occupancy counts committed nonempty rows,
not padded rows. See [Claude Code acceptance](../CONTRIBUTING.md#long-context-claude-code-acceptance).

## Key CLI Flags (`torad-tpu-serve`)

The CLI supports `TORAD_TPU_*` environment overrides (see `src/torad_tpu/cli.py` for the full list):

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--host` | `TORAD_TPU_HOST` | `127.0.0.1` | Bind IP (`0.0.0.0` to expose externally) |
| `--port` | `TORAD_TPU_PORT` | `8090` | TCP listen port |
| `--model` | `TORAD_TPU_MODEL` | — | Local path, `https://`, or `gs://` sharded checkpoint prefix (or `.gguf`) |
| `--model-id` | `TORAD_TPU_MODEL_ID` | `inkling-2-small` | Public model ID returned by `/v1/models` and responses |
| `--kv-mode` | `TORAD_TPU_KV_MODE` | See below | Explicit modes: `k8v4_for`, `int8`, `hybrid_int4`, `int4`. Omitting the flag differs from `auto` for non-mixed models. |
| `--max-context` | `TORAD_TPU_MAX_CONTEXT` | `442368` | Physical max context (`432K`, leaving `32K` compaction headroom above `400K`) |
| `--advertised-context` | `TORAD_TPU_ADVERTISED_CONTEXT` | `0` (automatic) | Advertise the physical window minus 32768 at 327680 tokens or above, otherwise the full window. Positive overrides cannot exceed physical capacity. |
| `--max-batch-size` | `TORAD_TPU_MAX_BATCH_SIZE` | `32` | Maximum concurrent active decode slots |
| `--draft-depth` | `TORAD_TPU_DRAFT_DEPTH` | `7` | Tuned DSpark speculative draft depth `K in [0..7]` (`0` disables speculation; batch overrides are 1–7 so the anchor and drafts fit the fused verify kernel) |
| `--host-kv-gb` | `TORAD_TPU_HOST_KV_GB` | `224.0` | Host DDR5 RAM budget (GiB) for Tier-2 KV offload (auto-clamped to free RAM; `0` disables) |
| `--idle-offload-ttl-seconds` | `TORAD_TPU_IDLE_OFFLOAD_TTL_S` | `1800` | Seconds an idle session stays in HBM3 before offloading to Host DDR5 |
| `--kv-disk-cache-dir` | `TORAD_TPU_KV_DISK_CACHE_DIR` | — | Optional NVMe directory for Tier-3 KV spill & warm restart |
| `--mmproj` | `TORAD_MMPROJ_PATH` | checkpoint projector, then hosted default | Override the vision projector with a local file or URL. |
| `--no-mmproj` | `TORAD_DISABLE_MMPROJ` | off | Disable projector loading even if a source is specified. |
| `--api-key` | `TORAD_TPU_API_KEY` | — | Protects `/v1/*` and `/metrics`. Required for isolated measurement. |

**KV selection.** With no explicit precision, both omitted and `auto` select `int8` below
12 batch slots or 131072 physical context tokens. At or above both thresholds, both select
`k8v4_for` for a recognized mixed W3/W4 checkpoint. For other models, omission keeps
`int8` while `auto` chooses `hybrid_int4`. See [the resolver](../src/torad_tpu/config/cache.py).

**Projector precedence.** Unless disabled, the launcher uses `--mmproj`, then the first set
variable among `TORAD_MMPROJ_PATH`, `TORAD_TPU_MMPROJ`, `TORAD_TPU_MMPROJ_URL` and
`TORAD_MMPROJ_URL`. Without an override it uses the checkpoint's projector when present,
otherwise the default hosted projector.
