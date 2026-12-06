# torad-tpu

Inkling 2 Small + Tuned DSpark serving engine for 4-chip Cloud TPU `v5p-8` (`torad-tpu-serve`).

## Performance & Reliability Invariants

Every invariant below is enforced by `models/inkling2_small/tests/test_permanent_fast_path_invariants.py`. Run that suite via `on-mac` or `on-box` whenever changing kernels, drafter, warmup, scheduler, HTTP streaming, CLI defaults, or binary packaging.

- **Zero live XLA compilation under `_exec_lock`**: Every shape live prefill or decode can dispatch is declared in `models/inkling2_small/serving/warmup_planner.py`. Foreground boot compiles only the 7 essential shapes (`(1, 2048)` prefill + commit + vision `(1, 2048)`, `(1, 32)` fused decode with plain fallback folded in via traced `anchor_only`); until background warmup finishes, live requests pad up into already-warm shapes so no request ever compiles while holding `_exec_lock`.
- **Fused Pallas kernels across all reachable decode & prefill shapes**:
  - Batch-adaptive speculative draft depth `DEFAULT_BATCH_DRAFT_DEPTHS = {1: 7, 2: 7, 4: 7, 8: 3, 16: 3, 32: 2}` keeps `B <= 4` in the HBM-bandwidth regime (`K=7`) and `B >= 8` out of MXU compute saturation (`K=3` / `K=2`).
  - Every reachable `(B, K(B) + 1)` target verify shape (`q_len in 2..8`) dispatches `swa_fused_q8_pallas_v3`, `swa_ring_verify_flash_pallas_v3`, `post_conv_res_q8_pallas_v3` (via causal pad-to-8), and TP4 Pallas MoE (`w4a16_moe_tp4_small_dedup_pallas` for `n_tok <= 8`, `w4a8_moe_tp4_dedup_in_vmem_pallas` for `8 < n_tok <= 256`), with zero fallback to generic XLA.
  - Prefill chunks (`16..2048`) propagate `n_valid_tokens` so padded tail query tiles skip SWA, global paged attention, and MoE compute.
- **On-device Tuned DSpark drafter**: All 5 DSpark layers run `w8a8_dense_pallas_v3` + VMEM RoPE (`dspark_qk_rms_rope_v3`) + two-way online/paged attention + recurrent Markov head (`Zero-Z` batched Gumbel on `full_vocab`) inside the single fused target-verify XLA step, clamping stop tokens before KV/ShortConv/DSpark state scatter so completed turns park cleanly with zero host-TPU syncs.
- **Active-decode anti-starvation (`PrefillStormGuard`)**: Heavy cold-prefill backlogs cap prefill at `DEFAULT_BACKLOG_PREFILL_TIME_SHARE = 0.45` (`0.25` steady), enforce `>= 2` decode steps between heavy prefill slices, and dispatch at most `1` prefill pass per active interleave (`max_passes_when_active = 1`) so cold bursts never starve streaming sessions or break async lookahead decode pipelining.
- **Non-blocking HTTP, GC-free token caching, & `v5p` collective flags**:
  - Prompt rendering/tokenization runs off the asyncio event loop, `TurnTranscriptTokenCache` stores immutable `np.int32` arrays (`gc.is_tracked is False`), `/health` reads cached HBM without acquiring `_exec_lock`, and SSE streams set `Cache-Control: no-cache` + `X-Accel-Buffering: no`.
  - Both `ensure_v5p_libtpu_flags()` and the C launcher in `scripts/build_binary.py` bake `V5P_PRODUCTION_LIBTPU_FLAGS` (`lhs_async_v5p` with full unthrottled 64 MiB VMEM) and out-of-the-box production defaults (`kv_mode="int8"`, `max_context=442368`, `advertised_context=409600`, `max_batch_size=32`, `draft_depth=7`, `host_kv_gb=224`, `idle_offload_ttl_s=1800`, prologue-quant MoE ON by default).
- **Ubuntu 22.04 Cloud TPU VM binary compatibility**: Release bundles built by `scripts/build_binary.py` enforce `GLIBC <= 2.35` across the ELF launcher, `libpython`, all Cython `.so` modules, and bundled `wheels/*.whl` (`Pillow`, `pypdfium2`).
