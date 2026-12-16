# torad-tpu

Inkling 2 Small + Tuned DSpark serving engine for 4-chip Cloud TPU `v5p-8` (`torad-tpu-serve`).

## Only real long-context Claude Code runs count

Run only real Claude Code coding sessions against Inkling 2 Small on the target TPU, using
`benchmarks/replay_work_load_seatd.py`. Every request, including the first, must have at least
200,000 input tokens including cached context. Exercise real tools across turns: direct HTTP
replays, mock clients, CPU suites, kernel microbenchmarks and short or medium prompts do not
reproduce how the model is used. Do not run them as tests, warmup trials or substitutes.

A passing result requires measured context and completed tool work from the real client. Report
single-session and concurrent results separately, distinguishing per-stream rates from aggregate
throughput. If the client, long context or authorized TPU is unavailable, report **not verified**.

## Engine changes

Preserve the [serving contract](docs/serving-contract.md) when changing runtime, kernels, scheduling or release builds: no live XLA compilation under the execution lock, no generic fallback for reachable shapes, on-device speculation, fair decode under heavy prefill, nonblocking HTTP, production v5p flags and Ubuntu 22.04 ABI compatibility.
