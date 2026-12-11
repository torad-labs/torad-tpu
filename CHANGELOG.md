# Changelog

All notable changes to `torad-tpu` are documented in this file.

## [0.1.0] - 2026-12-11

Initial public open-source release under the Apache License 2.0.

### Highlights
- **Mixed W3/W4 Odd-INT4 (`odd4_u32`) Pallas MoE kernels** (`E_hot=64` hot W4 + 320 cold W3 experts, boundary layers `0, 1, 46, 47` in W4): `1.05x–1.14x` of W4 latency (`1.48x–2.91x` faster than bitplane W3, `min_normal_cosine = 0.999949`) while cutting TPU model HBM from `73.99` to `62.63 GiB/chip` (`-45.44 GiB` across 4 chips).
- **Asymmetric `k8v4_for` 400K global KV cache**: INT8 keys + FoR/FWHT-INT4 values with concurrent paged attention (`global_paged_attention_concurrent_v4`), expanding HBM3 global KV capacity from `7` to `17` resident 400K sessions (`2.43x`) plus Tier-2 Host DDR5 KV offload.
- **Verified 400K multi-turn coding fleet (`v5p-8`)**: `c=23` (`92/92` turns, `0` errors, `2.46 s` cached TTFT p50, `180.5 tok/s` per-stream decode p50, `3.79 tok/step` DSpark) and `c=32` (`128/128` turns, `0` errors, `2.53 s` cached TTFT p50, `191.4 tok/s` per-stream decode p50, `3.88 tok/step` DSpark).
- **Stock non-abliterated `Inkling-2-Small-MXFP8` support**: Native `mtp.safetensors` DSpark loader, content-addressed Inkling2v `mmproj` SHA-256 verification and `manifest.json` auto-discovery, `--stock` CLI quantization preset, and public pre-quantized checkpoint + prebuilt Ubuntu 22.04 `torad-tpu-serve` binary on `models.torad.ai`.
- **Serving & reliability hardening**: Resolved post-EOS `ignore_eos` async lookahead edge cases, active-decode anti-starvation (`PrefillStormGuard`), zero live XLA compiles under `_exec_lock`, and green GitHub Actions Serving CI (`3,528` tests).
