# Long coding turns on a four-chip v5p-8 — December 4, 2026

**Eight baseline clients finished both turns. There is no matched candidate timing.** The isolated
gateway destroyed the test TPU as idle four minutes after the candidate job was submitted. Nothing here
establishes a coding-turn speedup or justifies changing kernel defaults.

## What completed

[Raw baseline results](baseline-200k-8.json) include the rendered count, time to first token, total
request time, output count and stop reason for every client. Each of the eight input pairs is a distinct
public coding task: an actual tool-result turn followed by that trajectory’s next turn. No recorded tool
was executed. This is a replay of request bodies, not the original private client wire or a test of
whether the model's newly generated patch would pass a project's tests.

| Eight 200K clients, baseline | Cold | Follow-up |
|---|---:|---:|
| Completed turns | 8/8 | 8/8 |
| Wall time, entire wave | 256.72 s | 6.22 s |
| Time to first token, p50 / p95 | 130.97 / 256.59 s | 2.08 / 5.72 s |
| p95 gap between streamed outputs | 10.63 ms | 15.20 ms |
| Output tokens / aggregate output tokens per second | 1,493 / 5.82 | 905 / 145.59 |
| Engine-reported matched prefix tokens | 3,072 | 1,609,017 |
| Peak resident clients | 3 | 8 |
| Measured compile events / failed turns | 0 / 0 | 0 / 0 |

Cold input totaled 1,611,303 rendered tokens; follow-ups totaled 1,621,407. Clients waiting for prefill
count as clients, not residents. Throughput includes waiting for prefill, not just time spent decoding.
One trial per phase, temperature 1, top-p 1, up to 256 new tokens; generations can stop naturally for
tool use. The observed p95 is not a worst-case guarantee for future streams.

Both jobs requested the same four-chip public W4A8 checkpoint, DSpark plan (base depth 7), INT8 KV,
442,368 physical context, up to 32 slots and a 224 GiB host KV budget. The baseline runtime reported
3,264 global pages. Both drivers used the same checksum-verified single whole-shard read option and
the same benchmark scripts. Weight load and planned warmup are outside the wave timer.
The baseline loaded 317.78 GB of tensor data in 427.2 s.

| Requested context and clients | Distinct pairs available | Baseline | Candidate |
|---|---:|---|---|
| 200K × 8 | 23 | Both waves complete | No timing recovered |
| 200K × 23 | 23 | Not run | Included in lost job; no timing recovered |
| 280K × 8 / 23 | 23 | Not run | Not run |
| 380K × 8 | 10 | Not run | Not run |
| 380K × 23 | 10 | Not run; 13 missing | Not run; 13 missing |

All 56 pair file hashes, distinct task IDs, distinct cold histories and actual follow-up extensions
were checked against the [two pinned manifests](../../scripts/claude_code_replay_inputs/README.md).
No lane was repeated or padded to fill a cell.

## What changed, and what was measured separately

- **Compaction.** The server keeps the leading cached history when it must trim, preserves complete
  tool groups and the final request, and rejects an impossible budget. A proactive checkpoint rewrite
  competes on tokens still to prefill, not on raw prompt length. In the [CPU guard comparison](compaction-pages.json),
  an actual public coding trajectory naturally reached 427,707 tokens before the added compaction instruction.
  Both guards fit the resulting 427,722-token request into 425,984 tokens. The old guard shared just
  **1,024** tokens in complete 1,024-token pages with the prior input; the new one shared **424,960**.
  If that prior input is fully parked, this leaves **422,579 vs 560 tokens** to prefill. This compares
  matching token IDs with the production tokenizer; it is **not** observed TPU cache residency, summary
  latency or evidence that a native client now triggers at the right threshold. The other pinned 380K
  trajectory never crossed the reserve and was skipped, not extended. [Reproduction](compaction-prefix-probe.py).
- **Host KV.** At equal occupancy, six CPU reclaim/refill cycles grew live backing from 146.25 to
  511.88 MiB before the fix; afterward it stayed at 146.25 MiB. Retained restore payloads are no longer
  counted as freed memory. The [allocation and RSS measurements](../host-kv-reclaim.md) distinguish
  this reproduced defect from the production RSS rise, whose reduction has not been measured.
- **MoE.** Both tuning rounds completed. The best final sweep configuration was 1.379× on its
  standalone fixture (official retained test: 1.375×). On the integrated TP4-sized kernel on one
  v5p chip, all 16 output cases matched exactly. Eligible timed cases were only **0.8–2.4% faster**
  in batched median latency; T=129 was the unchanged control. [Silicon results](../moe-prologue-v5p-20261204.json).
  The serving switch is opt-in, only for the validated 64/96/128-token shapes. The candidate kit
  included the new extension and set the switch, but no live full-model dispatch observation was recovered.
- **Attention.** Round one measured 1.287× on its fixture. The second candidate compiled on v5p;
  its separate checks-on comparison never ran. The fixture does not qualify gapped positions or
  arbitrary shared-prefix layouts. The candidate is not enabled in serving.
- **Native client.** The observed 500K window at 93% triggered too late for a 442,368-token server.
  Server-side fitting and caching do not change a live client. An effective threshold at or below
  409,600 for both direct launch and model switching has not been demonstrated here. A recorded
  386,288-token compaction reused 24,576 tokens and reprocessed 361,712. A successful summary took
  556.9 seconds and generated 19,475 tokens; a canceled attempt ran about 565 seconds against a
  570-second gateway cap. The interleaved logs do not establish a single 50-minute retry chain.

## Hardware, build identity and lease closure

| Item | Identity |
|---|---|
| Baseline source | `3300688646b56881838f821ea5bab54ffc33381b` |
| Measured baseline archive SHA-256 | `67372fec8097a62c2bf37f2233ceb82ae57cbdf4615ca858d8b350a2d64ad5ce` |
| Staged candidate archive before dispatch overlay | `f44f88f541679b2c08753e323c5ac6a9378bdfb0396f92de150b78e4a6bfce17` |
| Candidate-only MoE extension SHA-256 | `21687c76c9406a26a74c7ff3de7207580b0231202d7cac6698aae61f9bf0be16` |
| Checkpoint manifest SHA-256 | `7322e9e2e32ee0b2cf4f9b559750682b5cc294eb0844183dd19caebe42ad95e5` |
| Runtime | Four v5p chips, JAX/JAXLIB 0.12.1, libtpu 0.0.53.2 |

For reproduction, use `scripts/serve.py`, `scripts/benchmark.py` and
`scripts/claude_code_workload.py` from commit `3bacb85` for **both** module sets, with separate compile
caches. The baseline API needs `load_sharded_checkpoint(..., range_workers_per_chunk=1, verify_sha256=True)`
for this HTTP origin. The candidate-only environment switch was `TORAD_TPU_MOE_PROLOGUE_QUANT=1`.
Lanes 00–07 were used for eight clients; the planned 23-client wave used lanes 00–22 of the same tier.

The baseline result was pulled and verified at **18:55 CT**. The candidate was submitted at **18:55:37**.
At **18:59:41** the Rig gateway recorded `slept … ended (idle 30 min)`; the detached job did not keep
the gateway active. SSH was refused at 19:00:14. No result archive could be collected and no
candidate rows are available. This was not an observed model error or a provider-preemption diagnosis.
Rig then listed the gateway asleep, the box absent and zero active TPU burn. Its closed ledger entry
records $3.3188/hour and **$4.15 estimated**, not an invoice. No second device was acquired, no
extension was made, and the production gateway was not restarted. The loader source commits after
staging must not be mistaken for code already shipped in the measured baseline.

## Local qualification, not a deployment

The [serving CI](../../.github/workflows/serving-ci.yml) Cython check passed. The concurrent serving
soak passed both tests (exit 0). Its separate CPU/interpret selection on the Mac **did not pass**:
3,424 passed, 11 failed, 17 skipped and 33 deselected in 987 seconds (exit 1). A focused run of
the 11 failures from a complete checkout of baseline `3300688`, on the same Mac with the same
dependencies and directory-wide test collection, reproduced all 11 with the same failure signatures:

| Area | Cases | Observed on both revisions |
|---|---:|---|
| Compile manifest and warmup | 2 | Manifest test expected a separate `plain_decode`; the warmup test returned a non-callable executable stub. |
| HTTP deadlines | 2 | Cold request returned 200 rather than the expected 504 in both streaming modes. |
| Four-chip permutation and checkpoint round-trip | 4 | The suite saw one CPU device. EP4 values differed, a GGUF tensor had the wrong width, a sharded load indexed beyond the device list, and the round-trip assertion required four devices. |
| Numerical canaries | 3 | The engine-boundary fixture lacked `_hold_exec_lock`; two forward fixtures lacked `rel_bias`. |

The four permutation/loader cases above then **all passed** on the candidate in 30.90 s with
`XLA_FLAGS=--xla_force_host_platform_device_count=4` set before JAX started. The test process
reported four CPU devices; this isolates a test-topology issue, not a result on TPU silicon.

The focused checkpoint/engine checks passed (49 tests), as did the original CLI/package suite
(8 tests). The new launch-recipe regression failed on the old GGUF example and passed on the
public sharded model with 442,368 physical / 409,600 advertised tokens. These runs overlap;
their counts are not additional full-suite passes.

**Local binary:** runtime source `3bacb85`, Linux x86-64, 145 compiled modules, no Python or C
source files, 47,416,405 bytes. Archive SHA-256:
`355a57110ebcdb659ade78b180b4768084997304b714e87701c995b61dc9b96a`. The Linux executable
started with `--help`. On the test VM the earlier launchers needed the matching Python library
and standard library; mixing CPython builds failed to import `math`. Commit `887e234` corrects
the launch example generated in the **external** release manifest, not the executable.
The archive was not published or installed.

Three offline v5p AOT tests remain **unverified**. The macOS host has no native libtpu wheel;
its Linux x86 emulator could not import the AVX-requiring jaxlib, and the native x86 build host
refused SSH. Those tests neither passed nor produced a kernel comparison.
