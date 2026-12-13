# Source commands

Run commands from the repository root. Only [the serving runtime](../src/torad_tpu) ships with the installed server.

## 1. Core User & Deployment Tools

| Script | Purpose |
|---|---|
| [`serve.py`](serve.py) | Source launcher for `torad-tpu-serve`. |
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

The server does not run benchmark prompts. Start the [real Claude Code runner](../benchmarks/replay_work_load_seatd.py)
separately from a trusted local machine. The old `--no-bench` is accepted as a no-op.

### Fleet and capacity tooling

[Fleet operations](../tools/fleet.py) run separately from the server. Capacity estimates and
historical research scripts are not acceptance results.

## 2. Testing and benchmarking

Use only [long-context Claude Code acceptance](../CONTRIBUTING.md#long-context-claude-code-acceptance).
Do not substitute replayed HTTP bodies or microbenchmarks for live sessions with real tool calls.
