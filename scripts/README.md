# Source commands

Run commands from the repository root. Only [the serving runtime](../src/torad_tpu) ships with the installed server.

## 1. Core User & Deployment Tools

| Script | Purpose |
|---|---|
| [`serve.py`](serve.py) | Source launcher for `torad-tpu-serve`; adds optional real-weight benchmarks. |
| [`build_binary.py`](../tools/build_binary.py) | Compiles all runtime modules via Cython + `gcc -O3` into a source-free Linux `x86_64` (`GLIBC <= 2.35`) `torad-tpu-serve` bundle + tarball + `SHA256SUMS`. |
| [`quantize_safetensors_to_tpu.py`](../tools/quantize_safetensors_to_tpu.py) | **Stage 1 quantizer**: streams Hugging Face `MXFP8`/`BF16` safetensors (`--stock` for official non-abliterated Inkling 2 Small) + `mtp.safetensors` DSpark + `mmproj` into a 4-chip `W4A8` `torad-tpu-sharded-v1` checkpoint. |
| [`calibrate_and_export_mixed_w3w4_cptq.py`](../tools/calibrate_and_export_mixed_w3w4_cptq.py) | **Stage 2 quantizer**: runs 200K–400K multi-turn trajectory CPTQ/GPTQ calibration on `v5p-8` and exports the production `Mixed W3/W4 Odd-INT4` (`odd4_u32`) checkpoint (`62.64 GiB/chip` HBM). |
| [`convert_mixed_w3w4_moe.py`](../tools/convert_mixed_w3w4_moe.py) | Offline/re-export helper converting a `W4A8` checkpoint + saved `.npz` CPTQ calibration archive into `Mixed W3/W4`. |
| [`mirror_tpu_and_nvfp4_to_r2.py`](../tools/mirror_tpu_and_nvfp4_to_r2.py) | Helper for mirroring local `torad-tpu-sharded-v1` checkpoints to an S3/Cloudflare R2 bucket via `rclone` (`manifest.json` uploaded last). |

### Source launch and migration

Use the same `--model` and `--kv-mode` as the [installed server](../README.md#development--source-commands).
Both require a model (or `TORAD_TPU_MODEL`); the source launcher no longer downloads a default GGUF or runs a benchmark implicitly.
Use `--checkpoint-url` to explicitly select the sharded loader. The old `--main-url`, `--tokenizer-url`, `--dspark-url` and `--kv-dtype` flags remain aliases.
For a standalone GGUF, pass `--dspark` explicitly to load the drafter. Sharded checkpoints can supply their own.

Source-only options: `--bench` runs coherence, parity and speed checks before serving;
`--bench-matrix` measures concurrent traffic and exits. Use `--bench-out` for the report path.
`--no-bench` is still accepted. Only the matrix accepts `--no-warmup`: HTTP serving always warms its essential shapes.

### Fleet and capacity tooling

Run [fleet operations](../tools/fleet.py) separately from the server. Use
`python -m tools.fleet --help` to list commands. For example:

```bash
python -m tools.fleet simulate-capacity --preset coding-swarm-16 --json
```

```bash
python -m tools.fleet e2e-check --suite lifecycle
```

The same CLI provides `gateway`, `inspect-incident` and `warm-state-info`.

## 2. Serving & Long-Context Fleet Benchmarks

| Script | Purpose |
|---|---|
| [`benchmark.py`](../benchmarks/benchmark.py) | Concurrent long-context Anthropic `/v1/messages` & OpenAI `/v1/chat/completions` serving benchmark. |
| [`bench_real_world_k8v4_w3w4_tpu.py`](../benchmarks/bench_real_world_k8v4_w3w4_tpu.py) | Gate B 400K 3-arm real-silicon evaluator (`W4A8 + int8` vs `W4A8 + k8v4_for` vs `Mixed W3/W4 Odd-INT4 + k8v4_for`): HBM budgets, KL/top-1/PPL parity across `4K..393K`, and batch decode checks. |
| [`bench_concurrent_17x400k_odd4_tpu.py`](../benchmarks/bench_concurrent_17x400k_odd4_tpu.py) | Multi-session 400K HBM3 capacity & concurrent decode stress test on `v5p-8`. |
| [`replay_work_load_seatd.py`](../benchmarks/replay_work_load_seatd.py) | Multi-turn coding session replay & `soak16` stress harness. |
| [`claude_code_workload.py`](../benchmarks/claude_code_workload.py) | Reproducible 250K–400K multi-turn coding history generator (paired with [`claude_code_replay_inputs/`](claude_code_replay_inputs/README.md)). |

## 3. Kernel Trials & Research Ablations

| Script | Purpose |
|---|---|
| [`gate_a_fast_w3a8_tpu_trial.py`](../benchmarks/gate_a_fast_w3a8_tpu_trial.py) | Gate A 4-chip `v5p-8` Odd-INT4 / fast W3A8 Pallas MoE kernel parity & latency benchmark across `n_tok in {1..2048}`. |
| [`bench_moe_dedup_prologue_quant.py`](../benchmarks/bench_moe_dedup_prologue_quant.py) | Silicon A/B benchmark for VMEM prologue activation quantization in `w4a8_moe_tp4_dedup_in_vmem_pallas`. |
| [`bench_batch_draft_depths_v3.py`](../benchmarks/bench_batch_draft_depths_v3.py) | Batch-bucket (`B=1..32`) speculative draft depth (`K`) sweep harness. |
| [`eval_k8v4_w3w4_parity.py`](../benchmarks/eval_k8v4_w3w4_parity.py) | Standalone numerical parity scorer for `k8v4_for` KV and Mixed W3/W4 checkpoints. |
| [`eval_m3_acceptance_oracle.py`](../benchmarks/eval_m3_acceptance_oracle.py) | DSpark speculative acceptance rate & adaptive-verify threshold evaluator. |
| [`eval_q1_q3_ablations.py`](../benchmarks/eval_q1_q3_ablations.py) | Quantization group-size and Hadamard/GPTQ ablation suite. |
| [`profile_m2_100k_xprof.py`](../benchmarks/profile_m2_100k_xprof.py) | XProf trace capture script for 100K+ context decode & verify steps on `v5p-8`. |
