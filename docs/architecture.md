# Architecture Overview

`torad-tpu` is a JAX + Pallas TPU serving engine purpose-built for **Inkling 2 Small** (48-layer hybrid SWA/Global + ShortConv + Attention-Residual MoE with 384 experts, top-8 routing, `D=4608`, `I=2304`, `V=201,024`) on a **4-chip Cloud TPU `v5p-8`** (`TP=4 / EP=4`, `95.73 GiB HBM3/chip`, `64 MiB VMEM/TensorCore`, `4` SparseCores/chip).

## High-Level Dataflow

```text
OpenAI (/v1/chat/completions) / Anthropic (/v1/messages)
        │  (off-loop tokenization, vision/PDF Inkling2v encoding, prefix-cache lookup)
        ▼
AsyncLiveTPUv3Scheduler (SRTF prefill + PrefillStormGuard + 1-step async lookahead)
        │  (zero live XLA compiles under _exec_lock; background shape warmer)
        ▼
LiveTPUv3Engine (4-chip TPU v5p-8, TP=4 / EP=4, native bf16 ICI all-reduce)
  ├── 40 Sliding-Window Attention layers  ──► swa_fused_q8_pallas_v3 / swa_ring_verify_flash_pallas_v3
  ├──  8 Global Paged Attention layers    ──► global_paged_attention_concurrent_v4 (INT8 / k8v4_for / INT4)
  ├── 48 MoE FFN layers (384 experts)     ──► Native INT8 Router + Odd-INT4 Hot-W4/Cold-W3 Pallas MoE
  ├──  5-Layer Tuned DSpark Drafter       ──► On-device draft K(B) -> verify K(B)+1 -> accept -> scatter
  └──  3-Tier KV Hierarchy                ──► HBM3 (6,912 pages) <-> Host DDR5 (224 GiB) <-> Optional NVMe
```

## Startup

The source launcher and packaged CLI use [one parser](../src/torad_tpu/cli.py)
and a validated [ServerConfig](../src/torad_tpu/config/server.py). The parser resolves
environment defaults only for omitted numeric and boolean options.
[Startup](../src/torad_tpu/startup.py) sets TPU flags before importing JAX,
loads the model and vision projection before sizing KV, warms the engine, and starts the HTTP service.
The [Claude Code runner](../benchmarks/replay_work_load_seatd.py) drives the running server through
native clients. [Acceptance evidence](../benchmarks/acceptance.py) ties those clients to completed
requests and scheduler measurements. [Historical soak formats](../benchmarks/legacy_soak.py) are
offline only; the live runner does not import them.
`prepare_server` owns the engine and warmer, including failed startup and non-HTTP runs.
`serve_http` owns the scheduler around the server call. The ASGI lifespan owns its
monitors and batch executor; standalone apps also close the runtime they are handed.
[Session shutdown](../src/torad_tpu/engine/sessions/shutdown.py) waits for the dispatch thread,
then drains turn parking, snapshots, write-through mirroring and storage in that order. The engine's
five-second deadline bounds the caller's wait, not each transfer. A timed-out caller gets
`TimeoutError`; a slow writer can still finish before storage closes if the process stays alive.

## Where to make a change

All runtime links below point into the installable [torad_tpu package](../src/torad_tpu).
A request enters a protocol adapter, becomes a generation call, then reaches the scheduler.
Only the engine submits device work and owns the corresponding buffers.

Before allocation, the engine validates the KV layout. The [model loader](../src/torad_tpu/models/inkling2_small/loader/device.py)
can then consume checkpoint buffers during TPU packing. [ResidentLayout](../src/torad_tpu/engine/buffers.py)
allocates the sharded target, session and optional draft state, including the reserved sink page and slot.
The [mirror codec](../src/torad_tpu/cache/offload/mirror.py) translates extracted leaves to host pages and
validates restores. Only the [tier manager](../src/torad_tpu/cache/offload/tiers.py) moves backing storage;
a prefix pin protects the host copy even after its virtual HBM page is reclaimed.

[Page restore](../src/torad_tpu/cache/paging/restore.py) pins resident pages before eviction and publishes
a batch only after the executor has copied both target and draft KV. A prompt can recompute from
the last available prefix; a handoff needs every page. [Session swap](../src/torad_tpu/engine/sessions/swap.py)
captures the slot, restores it or rolls back before unlocking. The scheduler chooses *when* to swap
and retains the original stream and detokenizer. On shutdown it finishes accounting for issued work
without spending the rest of the prefill budget or chaining another decode.

[Generation accounting](../src/torad_tpu/api/generation.py) resolves a branch's work before submitting
its successor. Forked choices share one logical prompt, but device usage includes each physical prefill.

| Change | Owner |
|---|---|
| Startup and defaults | [ServerConfig](../src/torad_tpu/config/server.py) extends [execution settings](../src/torad_tpu/config/engine.py). [KV policy](../src/torad_tpu/config/cache.py), [draft limits](../src/torad_tpu/config/speculation.py) and [platform flags](../src/torad_tpu/config/platform.py) can be imported before JAX. |
| HTTP payloads and events | [App composition](../src/torad_tpu/api/app.py) wires [services](../src/torad_tpu/api/services.py) into [OpenAI](../src/torad_tpu/api/openai) and [Anthropic](../src/torad_tpu/api/anthropic) routes. [Generation](../src/torad_tpu/api/generation.py) owns cancellation, replay, quota and completion accounting; [prompts](../src/torad_tpu/api/prompts.py) owns rendering and admission-time tokenization. |
| Queueing and admission | The [scheduler interface](../src/torad_tpu/scheduler/interface.py) exposes submission and read-only status. The [loop](../src/torad_tpu/scheduler/loop.py) alone changes queues, admits requests and applies [preemption](../src/torad_tpu/scheduler/preemption.py). [Selection](../src/torad_tpu/scheduler/selection.py) combines [page admission](../src/torad_tpu/scheduler/admission.py) and [prefix reuse](../src/torad_tpu/scheduler/prefix.py) before and after a swap. |
| Prefill | The [storm guard](../src/torad_tpu/scheduler/interleave.py) controls when to run. [Scheduler prefill](../src/torad_tpu/scheduler/prefill.py) picks a pass and accounts for each row. [Engine prefill](../src/torad_tpu/engine/prefill.py) plans device slices and packs padded tensors. Single and coalesced rows both wake waiting requests when a synchronous prefix snapshot becomes available. |
| Decode | [Packing](../src/torad_tpu/scheduler/decode.py) filters rows and reserves headroom. [Dispatch](../src/torad_tpu/scheduler/dispatch.py) groups compatible rows and commits each materialized step once. [Delivery](../src/torad_tpu/scheduler/delivery.py) handles per-row stops, cancellation, charging and deferred closes. [Detokenization](../src/torad_tpu/scheduler/detokenizer.py) runs on a separate thread using the [shared stop matcher](../src/torad_tpu/scheduler/tokens.py). |
| Sessions and device state | The [engine contract](../src/torad_tpu/engine/interface.py) separates read-only capacity from mutating reclaims. The [executor](../src/torad_tpu/engine/executor.py) owns donated buffers and compilation dispatch; [runtime types](../src/torad_tpu/engine/runtime_types.py) holds `LiveSession` and lock helpers; [lifecycle](../src/torad_tpu/engine/sessions/lifecycle.py), [tiering](../src/torad_tpu/engine/sessions/tiering.py), [prefill runner](../src/torad_tpu/engine/prefill_runner.py), [decode runner](../src/torad_tpu/engine/decode_runner.py), and [canary probe](../src/torad_tpu/engine/canary_probe.py) isolate session, tier-2 offload, execution, and health responsibilities. [Transfer programs](../src/torad_tpu/engine/sessions/transfers.py) slice slot state before donation, and the [snapshot worker](../src/torad_tpu/engine/sessions/boundary.py) publishes those slices to the host cache. |
| Adding a program shape | Declare it in [shapes](../src/torad_tpu/engine/compilation/shapes.py). The [warmup compiler](../src/torad_tpu/engine/compilation/warmup.py) prepares abstract arguments and pairs prefill and draft commits. Only the executor exercises live buffers at boot. [Inkling programs](../src/torad_tpu/models/inkling2_small/programs.py) build model functions from static settings. The [coordinator](../src/torad_tpu/engine/compilation/coordinator.py) shares compilation and pauses writes during cache snapshots. Warmup and live dispatch key fused executables by the batch’s effective draft depth, not the server maximum. |
| Model math | [Forward](../src/torad_tpu/models/inkling2_small/forward.py), [DSpark](../src/torad_tpu/models/inkling2_small/dspark.py) and [decode](../src/torad_tpu/models/inkling2_small/decode.py) build device programs. Kernels read model-neutral geometry defaults from [kernels/defaults.py](../src/torad_tpu/kernels/defaults.py) without importing `torad_tpu.models.*`. [W4A8 dispatch](../src/torad_tpu/kernels/moe/w4a8.py) selects [Pallas programs](../src/torad_tpu/kernels/moe/w4a8_pallas.py) or [JAX reference math](../src/torad_tpu/kernels/moe/w4a8_reference.py); [weight and tile layouts](../src/torad_tpu/kernels/moe/w4a8_layout.py) do not depend on the device implementations. [Attention routing](../src/torad_tpu/kernels/attention/dispatch.py) uses [backend selection](../src/torad_tpu/kernels/attention/common.py) and [prior-KV reference math](../src/torad_tpu/kernels/attention/prior_reference.py). |
| Mixed W3/W4 experts | [Mixed dispatch](../src/torad_tpu/kernels/moe/mixed.py) routes boundary, hot and cold experts. [Odd4](../src/torad_tpu/kernels/moe/odd4.py) and [bit-plane](../src/torad_tpu/kernels/moe/bitplane.py) choose which [Odd4 kernels](../src/torad_tpu/kernels/moe/odd4_pallas.py) or [bit-plane kernels](../src/torad_tpu/kernels/moe/bitplane_pallas.py) to run. Change [packing](../src/torad_tpu/kernels/moe/w3_layout.py) independently of [offline quantization](../src/torad_tpu/kernels/quantization/mixed_moe.py). |
| Cache capacity | [Pressure policy](../src/torad_tpu/cache/pressure.py) sets memory targets. [Inspection](../src/torad_tpu/cache/prefix/inspection.py) plans reusable prefix boundaries without pinning pages. [Allocation](../src/torad_tpu/cache/paging/allocation.py) accounts for rolling reservations and checks capacity before resetting or publishing new pages. The [turn cache](../src/torad_tpu/cache/prefix/turns.py) matches completed turns and chooses eviction victims. |
| Closing a turn | The [affinity predictor](../src/torad_tpu/engine/sessions/affinity.py) estimates when a tool call will return. Once the [parking worker](../src/torad_tpu/engine/sessions/parking.py) accepts a turn, it owns the slot and page cleanup. [Write-through mirroring](../src/torad_tpu/cache/offload/write_through.py) copies pages to host storage; a failed copy cannot undo a committed turn. |
| Cache format and reuse | [Transcript continuity](../src/torad_tpu/cache/transcript/continuity.py) stores immutable tokens. [Prefix entries](../src/torad_tpu/cache/prefix/entries.py) describe parked state. [Page format](../src/torad_tpu/cache/offload/format.py) is shared by RAM and NVMe. |

[Prefill limits](../src/torad_tpu/config/scheduling.py) resolve the backlog share and whether the
operator fixed the heavy-request cap. Selection can expand the cap for an idle replica only
when the operator did not set it. Dispatch handles row-local failures. If an exception escapes
the scheduling tick, the scheduler stops accepting work and terminates outstanding streams
rather than retrying a tick that may already have donated buffers.

For a kernel change, keep launch choices in attention dispatch. Edit the [global stages](../src/torad_tpu/kernels/attention/global_paths.py),
[sliding-window paths](../src/torad_tpu/kernels/attention/swa_paths.py) or [prefill math](../src/torad_tpu/kernels/attention/prefill_paths.py)
independently. The [isolated profiler](../benchmarks/profile_m2_100k_xprof.py) collects the operator
families it uses from the source tree.

### Trace a decode change

For a Claude Code turn, start at [Messages](../src/torad_tpu/api/anthropic/messages.py).
The [turn adapter](../src/torad_tpu/api/anthropic/turn.py) interprets client options. The
[request lifecycle](../src/torad_tpu/api/generation.py) hands off to the scheduler; it never
chooses a kernel or owns a page.

| Symptom | First decision to inspect | Follow the result |
|---|---|---|
| Unexpected speculative depth | [Depth policy](../src/torad_tpu/config/speculation.py) applies to the **padded decode batch**, not open clients. | [Warm bucket selection](../src/torad_tpu/engine/executor.py) → [compiled program key](../src/torad_tpu/models/inkling2_small/programs.py). Compare `dspark_by_batch` in [metrics](../src/torad_tpu/api/diagnostics.py). |
| A row pauses at a page boundary | [Scheduler budget](../src/torad_tpu/scheduler/decode.py) selects rows and fixes the warm bucket for each speculative group under page pressure. Dispatch reuses that choice even if warmup publishes a smaller bucket. The executor reserves mandatory writes before optional lookahead. | [Allocation](../src/torad_tpu/cache/paging/allocation.py) reports shortages by session. [Preemption](../src/torad_tpu/scheduler/preemption.py) sets those rows aside. |
| Wrong slot, page or sampling parameter | [First-step packing](../src/torad_tpu/engine/decode_batch.py) reads host coordinates, never donated buffers. | [Metadata layout](../src/torad_tpu/models/inkling2_small/metadata.py) also advances chained steps on device. [Warmup](../src/torad_tpu/engine/compilation/warmup.py) and [decode](../src/torad_tpu/models/inkling2_small/decode.py) use that same layout. |
| Timing or token counts disagree | [Dispatch](../src/torad_tpu/scheduler/dispatch.py) commits each step; [delivery](../src/torad_tpu/scheduler/delivery.py) can suppress lookahead after a stop. | [Claude Code usage](../src/torad_tpu/api/anthropic/wire.py) counts returned tokens. Server-wide emissions, tool-turn wall time and per-stream decode rate have different denominators. |

**Logical step vs program width:** a plain refresh can reuse a warm speculative executable.
At depth seven its header has space for eight writes, but the scheduler reserves **one** token,
the host fills **one** write location and the pipeline advances by **one**. The executor alone
submits the packed array and replaces donated buffers. Chained steps reuse device metadata
without a host round trip.

### HTTP request lifetime

[Startup](../src/torad_tpu/startup.py) resolves [HTTP settings](../src/torad_tpu/config/http.py)
before loading weights, so the loader and HTTP app share the same isolation policy. A standalone
app resolves settings at construction if no snapshot is supplied. The replica ID, signing
configuration, body limit and request logging switch stay fixed for that app's lifetime.

[Chat](../src/torad_tpu/api/openai/chat.py), [Completions](../src/torad_tpu/api/openai/completions.py),
[Responses](../src/torad_tpu/api/openai/responses.py) and [Messages](../src/torad_tpu/api/anthropic/messages.py)
own their wire formats. Each passes a `GenerationHandler` to
[handle_generation](../src/torad_tpu/api/generation.py). A handler accepts the JSON object and
a `GenerationCall`, and returns a JSON object or a response. The call carries the tenant, deadlines,
cancellation, quota and replay lease through submission to the scheduler. The dispatcher closes
a whole-body request. For SSE it hands ownership to the [stream response](../src/torad_tpu/api/streaming/response.py)
so even a disconnect before the first frame releases the request. The [route tests](../tests/test_http_app_stabilization_e2e.py)
exercise these boundaries over HTTP.

For Chat and Messages, change request preparation and admission in [chat_turn](../src/torad_tpu/api/openai/chat_turn.py)
or [turn](../src/torad_tpu/api/anthropic/turn.py). Change token delivery and tool finalization in
[chat_completion](../src/torad_tpu/api/openai/chat_completion.py) or [completion](../src/torad_tpu/api/anthropic/completion.py).
The [shared turn logic](../src/torad_tpu/api/streaming/turns.py) owns pending reads, whole-response collection
and transcript reuse. Change event bytes in the [Chat encoder](../src/torad_tpu/api/openai/chat_wire.py)
or the [Messages encoder](../src/torad_tpu/api/anthropic/wire.py).

### What ships

| Task | Entry point | Distribution |
|---|---|---|
| Serve one replica | [CLI](../src/torad_tpu/cli.py) and [startup](../src/torad_tpu/startup.py) | Wheel and native launcher both invoke `torad_tpu.cli:main`. Replica-side [handoff and evacuation](../src/torad_tpu/fleet) ship with it. |
| Verify a change | [Real Claude Code sessions](../benchmarks/replay_work_load_seatd.py) | Checkout only. [Long-context acceptance](../CONTRIBUTING.md#long-context-claude-code-acceptance) runs outside the deployed engine. |
| Run a gateway or fleet operation | [Fleet CLI](../tools/fleet.py), [operations](../tools/fleet_ops) and [gateway rollout policy](../tools/fleet_ops/rollout.py) | Checkout only. Operational commands load their harnesses on demand. |
| Build a release | [Native builder](../tools/build_binary.py), [wheel settings](../pyproject.toml), [deployment recipes](../deploy) | Both builds discover modules below `src/torad_tpu`. No second inventory to edit. |

The [wheel test](../tests/test_public_runtime.py) builds a temporary package and loads its entry point
with checkout tooling unavailable. The [Linux test](../tests/test_native_launcher.py) compiles the real
launcher and observes its flags, signals, arguments and import path inside the embedded interpreter.

## Core Subsystems

### 1. Mixed W3/W4 Odd-INT4 (`odd4_u32`) MoE Kernels
- **Hot/Cold expert split (`E_hot=64`, boundary layers `0, 1, 46, 47` kept W4)**: 200K–400K long-context CPTQ/GPTQ calibration ([kernels/quantization/calibration.py](../src/torad_tpu/kernels/quantization/calibration.py)) permutes the 64 hottest experts per middle layer into full `W4` (`~60.6%` of all routed tokens) and packs the remaining 320 cold experts into 3-bit **Odd-INT4 (`odd4_u32`)** weights ([kernels/moe/odd4.py](../src/torad_tpu/kernels/moe/odd4.py)).
- **HBM3 savings**: Drops model footprint from `73.99 GiB/chip` (`W4A8`) to **`62.63 GiB/chip`** (`-45.44 GiB` across 4 chips) while staying within `1.05x–1.14x` of pure `W4` kernel latency (`1.48x–2.91x` faster than bitplane W3).
- **Routing & prefill**: All 48 MoE routers run as a single fused native `INT8` Pallas kernel ([kernels/primitives/router.py](../src/torad_tpu/kernels/primitives/router.py)); prefill (`n_tok >= 512`) uses 4x SparseCore gather-reduce ([kernels/moe/sparsecore.py](../src/torad_tpu/kernels/moe/sparsecore.py)).

### 2. Asymmetric Global KV (`k8v4_for`) & Concurrent Paged Attention
- Global attention layers store keys at **INT8** and values at **Frame-of-Reference + Fast Walsh-Hadamard Transform INT4 (`k8v4_for`)** ([kernels/quantization/kv.py](../src/torad_tpu/kernels/quantization/kv.py)), keeping an exact BF16 near window while shrinking far pages.
- Combined with Mixed W3/W4 weights, HBM3 global KV capacity jumps from `3,136` to **`6,912` 1024-token pages** (`7 -> 17` concurrent resident 400K sessions at `91.56 / 95.73 GiB/chip`).
- Decode and speculative verify dispatch `global_paged_attention_concurrent_v4` ([kernels/attention/paged.py](../src/torad_tpu/kernels/attention/paged.py)) with Stage-2 `INT8-QK + BF16-PV`, adaptive `w256`/`w512` chunks, and sanitized-index bounds-check elision.

### 3. On-Device 5-Layer Tuned DSpark Speculative Decoding
- All 5 DSpark drafter layers run inside the same fused XLA step as target verification: `w8a8_dense_pallas_v3`, VMEM RoPE (`dspark_qk_rms_rope_v3`), two-way online/paged attention, and batched Zero-Z Gumbel Markov sampling over the full 201K vocabulary.
- Batch-adaptive draft depths (`{1:7, 2:7, 4:7, 8:7, 16:7, 32:4}`) set the maximum; optional adaptive verification can trim low-confidence tail tokens further. Stop tokens are clamped on-device before KV/ShortConv/DSpark scatter with zero host-TPU syncs.

### 4. Scheduler, Prefix Cache & 3-Tier KV Offload
- **Zero live compilation**: [engine/compilation/shapes.py](../src/torad_tpu/engine/compilation/shapes.py) declares every reachable prefill/commit/decode shape. Foreground boot compiles only 7 core shapes; live traffic pads into warm shapes while [engine/compilation/warmer.py](../src/torad_tpu/engine/compilation/warmer.py) finishes the rest.
- **Anti-starvation (`PrefillStormGuard`)**: Heavy cold-prefill bursts cap prefill share (`0.45` backlog / `0.25` steady), guarantee `>= 2` decode steps between heavy prefill slices, and keep streaming sessions smooth (`icl_p95 ~ 31–33 ms` at `c=23–32`).
- **3-tier KV lifecycle**: Leaf-first SHA-256 1024-token page prefix cache in HBM3, asynchronous write-through & 30-minute idle offload to Host DDR5 (`--host-kv-gb`, default `224 GiB`), and optional Tier-3 NVMe spill (`--kv-disk-cache-dir`).

### 5. Source-Free Binary Packaging (`torad-tpu-serve`)
- [tools/build_binary.py](../tools/build_binary.py) compiles the runtime modules via Cython + `gcc -O3 -shared -fPIC` + `strip`, embeds `libpython3.12` in a native ELF launcher with baked `v5p` `LIBTPU_INIT_ARGS`, bundles `GLIBC <= 2.35` wheels, and emits deterministic tarballs + `SHA256SUMS`.
