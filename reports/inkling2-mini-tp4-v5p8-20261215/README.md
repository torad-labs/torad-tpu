# Inkling 2 Mini on 4-chip Cloud TPU v5p-8 · December 15–16, 2026

**Acceptance status: not verified.** The project counts only real Claude Code
sessions with at least 200,000 input tokens, as judged by
`benchmarks/replay_work_load_seatd.py`. Real sessions now run end to end
against Mini on the 4-chip box, but the client failed every c=1 and c=4 run.

| Item | Status |
| --- | --- |
| Real Claude Code, one session (c=1), ≥200K input | **Not verified.** 3 runs, 3 client FAIL: one completed all turns and failed one of 15 checks; two failed in warmup |
| Real Claude Code, four sessions (c=4), ≥200K input | **Not verified.** 2 attempts, both stopped in warmup; the concurrent turns never ran |
| 4-chip logits vs saved 1-chip checkpoint and native B200 logits | Compared (Dec 16): same top token at 97.3–98.8% of 256 positions |
| 4-chip engine, 202,179 → 206,155 tokens, BF16 and INT8 KV | Measured |
| DSpark vs plain decode at 202,179 tokens | Measured; greedy outputs differ (see Findings) |
| Live HTTP server, 200K–391K tokens, 1 and 4 clients | Measured, 24 of 24 cells (diagnostic) |
| 1-chip `--shared-attention` capture at 202K | **Not run to completion** on silicon, on any date |

Hardware and runtime: 4× TPU v5 (`v5p-8`, Spot, us-central1-a and
europe-west4-b), 95.73 GiB HBM per chip, jax 0.12.1, libtpu 0.0.53.2 (Dec 15)
and 0.0.53.3 (Dec 16). Checkpoint
`thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7`,
main shard SHA-256 `65e60f51…39d1`, official NVFP4 / MXFP8 expert weights, no
requantization.

## Real Claude Code sessions (December 16)

Real Claude Code seats, each given one public coding transcript (NVIDIA
Open-SWE-Traces) and asked to `Read` an assigned source file and review it.
Serving configuration: INT8 KV, DSpark depth 7. All times are Chicago time.
Server numbers come from the server's own per-request records
([all 50 requests](claude_code/server_request_records.json)).

### One session (c=1): 3 runs, none accepted

| Run | Input per request | What the session did | Client verdict |
| --- | --- | --- | --- |
| 1 (1:18 AM) | 242,778–279,214 | 10 requests, 8 `Read`s, 7,038-character review | **FAIL** in warmup: one call to `Bash`, a tool the client does not offer |
| 2 (2:21 AM) | 257,113–272,851 | Warmup and both turns completed, 19,826 output tokens | **FAIL**, 14 of 15 checks pass ([client report](claude_code/c1_run2_client_report.md)) |
| 3 (2:49 AM) | 242,791–275,851 | 13 requests, 9 `Read`s, 8,080-character review | **FAIL** in warmup: three calls to `Bash` |

Run 2 is the only complete one. Its failed check is `metrics_scrape_nonblocking`:
one `/metrics` scrape took 1,063 ms end to end against a 500 ms limit, during
a prefill, measured from Chicago through an SSH tunnel to europe-west4-b. The
client applies that end-to-end limit only when the server does not report its
own processing time. This branch's server did not; `/health` and `/metrics`
now report it (`server_process_ms`, `X-Server-Process-Ms`). Run 3 and the
c=4 attempts used that build, but none reached the check, so whether it now
passes is not verified.

Per-stream server numbers, one session on the box:

| Measure | Run 2 | Run 3 |
| --- | ---: | ---: |
| Cold request | 242,790 tokens prefilled in 21.30 s (11,399 tok/s) | 242,791 in 21.35 s (11,374 tok/s) |
| Cold TTFT | 21.37 s | 21.41 s |
| Cached follow-up TTFT, min / median / max | 537 / 608 / 1,204 ms | 292 / 469 / 1,010 ms |
| Decode per stream, outputs ≥200 tokens, min / median / max | 277.0 / 285.5 / 291.0 tok/s | 263.6 / 287.6 / 322.5 tok/s |

The client's own summary for run 2: server decode per API stream median 346.15,
peak 420.92 tok/s over 4 calls; aggregate 247.1 tok/s across the whole run
including prefill and tool waits; TTFT p50 899.1 ms; DSpark 3.34 tokens per row
including the anchor.

### Four sessions (c=4): 2 attempts, both stopped in warmup

The client warms all four seats first and runs the concurrent turns only if
every warmup passes. Neither attempt got that far, so there is **no c=4
result**: no concurrent-turn per-stream rates and no aggregate throughput.

| Attempt | Why the client stopped |
| --- | --- |
| 1 (2:51 AM) | Seat 2 read its assigned file with a relative path. The `Read` succeeded, but the client compared it to an absolute path and did not count it. This was a client defect; its owner fixed it the same night (`_read_targets`). No seat made a tool error. |
| 2 (2:54 AM) | Seat 1 called `Bash` once. Started before the client fix was on disk. |

What the server recorded while four cold sessions warmed at once (observation
from warmup traffic, not a c=4 result):

| Measure | Attempt 1 | Attempt 2 |
| --- | --- | --- |
| Input per request | 242,778–281,313 | 242,777–302,354 |
| Cold TTFT, four seats in arrival order | 22.8 s, 60.3 s, 113.5 s, 163.3 s | 22.7 s, 48.2 s, 103.0 s, 159.3 s |
| Queue wait before prefill, seats 3 and 4 | 22.8 s, 59.7 s | 22.5 s, 48.1 s |
| Cached follow-up TTFT, min / median / max | 1.13 / 1.56 / 6.52 s | 0.87 / 1.86 / 7.43 s |
| Decode per stream, outputs ≥200 tokens, min / median / max | 57.2 / 76.0 / 139.5 tok/s | 56.1 / 71.0 / 128.6 tok/s |

### What blocks acceptance

- **Mini calls a tool it was not offered.** In three of the five runs, a
  warmup turn above 240K input tokens called `Bash` (one, three and one
  times) although the request offered only `Read`. Each time it got an error
  and returned to `Read`. The client fails any turn with a failed tool
  result. The serving stack classifies such a call as `unknown_tool` but
  still sends it to the client, for Mini and Small alike. Nothing in the
  server prevents it today.
  All five `Bash` calls were read-only searches of the checkout the model
  had been asked to review: four `grep -n` / `grep -rn` and one `cat … | head`.
  In this mode the client offers no search tool (`--tools Read`; its other
  mode offers `Read,Grep,Glob`). An ordinary Claude Code session has `Bash`
  and `Grep`, so the same calls would have succeeded there. The check is
  therefore stricter than everyday use on this point; whether to keep it,
  offer a search tool, or have the server drop calls to unoffered tools is an
  open decision.
- **The scrape-latency check** on the one complete c=1 run, described above.

## How the runs went

- Dec 15, 1:40 PM: first warm server. The replay client's Claude Code seat
  never became ready and the run script destroyed the box. Fixed with a
  Claude Code config that has onboarding completed and the work directory
  trusted; the client path was then rehearsed at no cost with scripted device
  math (a rehearsal is not a result).
- Dec 15, 8:57 PM–Dec 16: GCP refused creates on a billing error until the
  account was fixed.
- Dec 16, 1:07 AM: first real request returned HTTP 500. The box's fresh
  Python environment had resolved `tokenizers` 1.0.0, which no longer has
  `Tokenizer.encode`. Pinned to `>=0.20,<1.0` in the kits, `pyproject.toml`
  and the install line.
- Dec 16: seven nodes were created. Four working boxes were deleted by this
  run's own script, not by GCP: once on a single failed health probe, once on
  a job time limit longer than the box's, once on a shell error after c=1 run
  2, and one more interrupted mid-rent. The script no longer deletes a box on
  exit or on a failed probe. No box was reclaimed or vanished on Dec 16; they
  ran 14–26 minutes under load until the script ended them.

## Engine at 202,179 → 206,155 tokens

One public coding trajectory and its recorded next turn. The cold turn prefills
202,179 tokens; the follow-up reuses 201,922 and adds 4,233. Scored prefill
returns logits for the final 256 positions. Decode is plain, batch one.

| KV | Cold TTFT | Cold prefill | Cold decode | Follow-up TTFT | Follow-up decode | Peak HBM / chip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 84.53 s | 2,391.8 tok/s | 106.00 tok/s | 515.6 ms | 114.61 tok/s | 69.99 GiB |
| INT8 | 86.52 s | 2,336.8 tok/s | 135.52 tok/s | 517.4 ms | 136.87 tok/s | 37.83 GiB |

INT8 against BF16 over the same 256 targets: cold cosine 0.987733, same top
token 251/256, perplexity 1.1972 vs 1.1901; follow-up cosine 0.989701, same
top token 249/256, perplexity 1.2366 vs 1.2167.

[BF16 timing](tp4_bf16/benchmark.json) · [INT8 timing](tp4_int8/benchmark.json) ·
[INT8 vs BF16](parity_tp4_bf16_vs_tp4_int8.json)

## Serving configuration (INT8 KV, 4,096 pages, DSpark depth 7)

Without scored logits, the same 202,179-token prompt:

| Measure | Value |
| --- | ---: |
| Cold prefill | 11,568.0 tok/s (17.48 s TTFT) |
| Cached-prefix TTFT (201,728 tokens reused) | 107.89 ms |
| Plain decode, batch one | 129.89 tok/s |
| DSpark decode, batch one | 255.68 tok/s (1.968×, 2.739 tokens/step) |
| HBM, chip 0 | 24.065 GiB |

[DSpark vs plain](long_202k_plain_vs_dspark_greedy_parity.json)

### Live HTTP server, direct requests

24 cells: 200K, 280K and 391K tokens × 1 and 4 clients × plain and DSpark ×
cold and follow-up. All completed with no compile during a request. These are
direct HTTP requests, so by project rule they are diagnostics, not acceptance.
Per-stream rates are server decode rates; aggregate is output tokens over wall
time, including prefill.

| Input | Clients | Mode | Cold TTFT p50 | Follow-up TTFT p50 | Follow-up decode per stream | Follow-up aggregate |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| 202K | 1 | DSpark | 17.77 s | 636 ms | 306.5 tok/s | 123.2 tok/s |
| 202K | 4 | DSpark | 36.91 s | 646 ms | 88.9–182.8 tok/s | 161.0 tok/s |
| 280K | 1 | DSpark | 25.41 s | 252 ms | 559.5 tok/s | 282.0 tok/s |
| 280K | 4 | DSpark | 52.14 s | 751 ms | 155.5–318.8 tok/s | 187.8 tok/s |
| 391K | 1 | DSpark | 37.98 s | 383 ms | 361.1 tok/s | 167.0 tok/s |
| 391K | 4 | DSpark | 75.41 s | 807 ms | 73.7–179.7 tok/s | 190.4 tok/s |

Each cell is one trial of at most 128 output tokens, so per-stream rates over
so few steps vary widely. [All 24 cells](serving_matrix_int8_200k_380k.json)

## Agreement with the references

The references are the Dec 13 captures on the same token pair
(`ids_sha256` `759fc301…4055` cold, `89a9ece5…c735` follow-up):
[native B200 vLLM and the 1-chip checkpoint path](../inkling2-mini-native-20261213/README.md).

Count of the 256 recorded next tokens each side ranks first:

| Turn | Native B200 | 1-chip TPU (Dec 13) | 4-chip BF16 | 4-chip INT8 |
| --- | ---: | ---: | ---: | ---: |
| Cold | 253 | 249 | 251 | 251 |
| Follow-up | 246 | 243 | 243 | 244 |

Perplexity on those targets: cold 1.1263 (B200), 1.2392 (1-chip), 1.1901
(4-chip BF16), 1.1972 (4-chip INT8); follow-up 1.2018, 1.2750, 1.2167, 1.2366.
Of the nine positions where the 1-chip path disagreed with B200, 4-chip BF16
agrees with B200 at six and INT8 at four.
[Audit](b200_target_and_outlier_audit.json)

The full-vocabulary comparison ran on Dec 16. The 4-chip scored logits
captured on the box on Dec 15 were fetched from the project's bucket,
hash-checked, and compared offline against both saved references over the
same 256 positions:

| Reference | 4-chip arm | Turn | Same top token | Cosine | KL | Perplexity, reference → 4-chip |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 1-chip checkpoint | BF16 | Cold | 97.27% | 0.98688 | 0.2619 | 1.2392 → 1.1901 |
| 1-chip checkpoint | BF16 | Follow-up | 97.27% | 0.98986 | 0.1039 | 1.2750 → 1.2167 |
| 1-chip checkpoint | INT8 | Cold | 97.27% | 0.98619 | 0.1841 | 1.2392 → 1.1972 |
| 1-chip checkpoint | INT8 | Follow-up | 98.83% | 0.99063 | 0.0995 | 1.2750 → 1.2366 |
| Native B200 | BF16 | Cold | 98.05% | 0.98808 | 0.1487 | 1.1263 → 1.1901 |
| Native B200 | BF16 | Follow-up | 98.05% | 0.98739 | 0.1103 | 1.2018 → 1.2167 |
| Native B200 | INT8 | Cold | 98.44% | 0.98713 | 0.1648 | 1.1263 → 1.1972 |
| Native B200 | INT8 | Follow-up | 98.05% | 0.99000 | 0.1470 | 1.2018 → 1.2366 |

No pass threshold was set for this comparison, so these are measurements, not
a verdict. Lowest per-position cosine is 0.559 (INT8 follow-up vs B200); top-5
overlap is 72–82%.
[1-chip vs BF16](parity_1chip_checkpoint_vs_tp4_bf16.json) ·
[1-chip vs INT8](parity_1chip_checkpoint_vs_tp4_int8.json) ·
[B200 vs BF16](parity_native_b200_vs_tp4_bf16.json) ·
[B200 vs INT8](parity_native_b200_vs_tp4_int8.json)

The planned 1-chip `--shared-attention` capture was dropped from the run. That
path has never finished on a physical TPU (the Dec 13 attempt hit its hard
stop), and the saved 1-chip capture uses the reference arithmetic, which is the
stricter comparison.

## Findings

- **Mini calls unoffered tools under long context** (see What blocks
  acceptance). Until the server constrains tool names to the request's tool
  list, or the model stops doing it, a strict tool-use client will fail a
  share of turns.
- **Cold sessions queue behind each other.** With four cold 240K–270K
  sessions arriving together, the third and fourth waited 22–60 s before
  their prefill started and saw first tokens at 103–163 s. Per-stream decode
  with four rows active was 56–140 tok/s against 264–322 tok/s alone.
- **DSpark does not reproduce plain greedy output.** At 202,179 tokens the two
  129-token greedy continuations first differ at token index 2. The cause is
  not identified. Until it is, DSpark's speedup cannot be called lossless.
- **Six boxes vanished 6:52–7:42 after READY on Dec 13–15** with no delete in
  GCP's records. The cause is not established; an earlier explanation
  (Ubuntu automatic updates) was wrong and is withdrawn. It did not recur on
  Dec 16, including on a box where the update timer fired mid-run. Both kits
  now log load, memory, the GCE preemption flag and a journal excerpt if the
  job is killed.
- Server warmup in the matrix run took 802 s, compiling the batch 1, 2 and 4
  shapes. With the published compile cache (133 files, 979 MB, three regional
  buckets) the Dec 16 servers were warm 6–8 minutes after the job started.

## Spend

rig's ledger for this verification (`mini-v5p8-verify`): $25.80 in total, of
which $5.76 on Dec 16 across seven nodes. The pool was empty after the last
teardown at 3:03 AM CT on Dec 16 ($0.00/h).

## Reproduction

The replay client is `benchmarks/replay_work_load_seatd.py --public-transcripts`
with `--concurrency 1` and `--concurrency 4`, two turns each, every turn
requiring a successful `Read` and no failed tool result. The server is
`scripts/serve.py` for Mini with INT8 KV on a 4-chip Spot `v5p-8` rented
through `rig`, reached over a loopback SSH forward.
