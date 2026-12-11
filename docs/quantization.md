# Quantization & Checkpoint Export Pipeline

Most users can serve the pre-quantized checkpoints hosted on `models.torad.ai` directly (see [Quickstart](quickstart-tpu-v5p.md)). Use this guide if you want to quantize your own Inkling 2 Small weights into the 4-chip TPU `v5p-8` `torad-tpu-sharded-v1` format.

## Overview

Conversion runs in two stages on a 4-chip Cloud TPU `v5p-8` and writes directly to a **same-region GCS bucket** (`$0` egress) or local directory:

1. **Stage 1 (`MXFP8` / `BF16` Safetensors -> 4-chip `W4A8` base checkpoint, `~49 min`, `318.5 GB`)**:
   - Streams Hugging Face safetensors layer-by-layer with overlapped prefetch (`fetch ~ 0s` exposed).
   - Quantizes all 48 MoE layers to TP=4 `W4A8` (`group_size=96`), dense projections to `W8A8`, and native `INT8` routers.
   - Converts the native 5-layer `mtp.safetensors` DSpark drafter with FP64-folded BF16 `lm_head`.
   - Downloads, SHA-256 verifies, and bundles `tokenizer.json` and the content-addressed Inkling2v vision projector (`mmproj-<sha16>.gguf`), recording `mmproj_filename` and `mmproj_sha256` in `manifest.json`.
   - Resumable at 2-layer granularity (`resume=True` by default) if a Spot TPU preempts mid-run.

2. **Stage 2 (`W4A8` -> Production `Mixed W3/W4 Odd-INT4` CPTQ checkpoint, `~19 min`, `269.7 GB`)**:
   - Prefills three disjoint 200K–400K multi-turn coding trajectories (`204,800`, `307,200`, `401,408` tokens) on the `W4A8 + int8` teacher engine to measure full-prefix expert routing counts and deep-window calibration activations (`N_cal = 12,288`).
   - Keeps boundary layers (`0, 1, 46, 47`) and the top `E_hot=64` experts per middle layer in `W4`, and applies Block-64 Hadamard + Cholesky GPTQ (`w_gu`) and chip-local SiTU CPTQ/GPTQ (`w_dn`) to pack the 320 cold experts into `odd4_u32`.
   - Preserves bundled DSpark weights, `tokenizer.json`, and `mmproj-<sha16>.gguf` in the exported checkpoint, cutting TPU HBM3 model footprint from `73.99` to **`62.64 GiB/chip`**.

## Stage 1 Command (Stock Non-Abliterated `Inkling-2-Small-MXFP8`)

```bash
export BUCKET="gs://your-regional-bucket"
export BASE_CKPT="$BUCKET/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-w4a8"

~/tpu_venv/bin/python -u scripts/quantize_safetensors_to_tpu.py \
  --stock \
  --dest "$BASE_CKPT" \
  --http-workers 48 \
  --upload-workers 32
```

Use `--source <hf_repo@rev | local_dir | gs://prefix>` (and optional `--dspark-url`, `--mmproj-url`) to convert a custom fine-tune instead of `--stock`.

## Stage 2 Command (`Mixed W3/W4 Odd-INT4` CPTQ)

```bash
export OUT_CKPT="$BUCKET/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k"

~/tpu_venv/bin/python -u scripts/calibrate_and_export_mixed_w3w4_cptq.py \
  --base-ckpt "$BASE_CKPT" \
  --out-ckpt "$OUT_CKPT" \
  --out-calib-archive /tmp/cptq_p1_calib_200k_400k.npz \
  --out-report-json /tmp/cptq_p1_odd4_400k_report.json \
  --depths 204800,307200,401408 \
  --probe-tokens-per-prompt 4096 \
  --e-hot 64 \
  --boundary-layers 0,1,46,47 \
  --gptq-damp-ratio 0.02 \
  --repair-damp-ratio 0.05 \
  --cptq-alpha 0.85 \
  --max-rel-delta 0.15 \
  --w3-format odd4_u32 \
  --skip-replay-pass
```

## Verifying an Exported Checkpoint

Confirm `manifest.json` reports:
- `"moe_sharding": "mixed_w3w4_tp4"`
- `"has_dspark": true`
- `"has_tokenizer": true`
- `"mmproj_filename"` and `"mmproj_sha256"` matching the intended vision projector (for stock Inkling 2 Small: `mmproj-f7f518e8ebe3b2c1.gguf`, SHA-256 `f7f518e8ebe3b2c1fdd7109a22f9cda302cbe429c024ba5850647605438116dc`).
