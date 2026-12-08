# Cross-review (max effort): uncommitted Odd-INT4 MoE / compact KV scale tiles / weekend serve fixes

- Reviewer: astra-6-2 (Claude Opus 5.5), 2026-12-07, Chicago time.
- Scope: `git diff HEAD` on `ab16261` (28 files, +1931/-626), plus the untracked
  `models/inkling2_small/tests/test_weekend_inference_fixes.py` and `scripts/bench_concurrent_17x400k_odd4_tpu.py`.
  I read the diff from a snapshot taken at the start of the review. The tree is shared, so later edits by
  the owning session are not covered.
- Method: I read every hunk and traced its callers in the current tree. I ran nothing on TPU and ran no
  pytest (shared-checkout rule), so every TPU claim below comes from reading code and doing the arithmetic.
  Line numbers refer to the working tree at review time.

## Verdict

**No P0.** I found **2 P1s**. One already exists in HEAD but blocks shipping odd4 in the release binary. The
other is a benchmark-harness crash. I also found **10 P2s**, mostly endpoint inconsistencies, robustness gaps
and holes in test coverage. The kernel math, the `(8, 128)` scale-tile plumbing and the thinking-rescue
token substitution all look correct as written.

| # | Sev | Area | Finding |
|---|-----|------|---------|
| 1 | P1 (already in HEAD, blocks shipping) | 1 | `w3a8_odd4_fused_pallas.py` is missing from the Cython release inventory, so the source-free `torad-tpu-serve` binary cannot import the odd4 kernels |
| 2 | P1 (harness only) | 4 | `bench_real_world_k8v4_w3w4_tpu.py`: with lazy W4 loading, a run that resumes from cached arms and converts in memory calls `convert_w4_to_mixed_w3w4_on_tpu_fast(None, ...)` |
| 3 | P2 | 3 | Numeric `effort` values are accepted on `/v1/messages` but turned into strings that map to 0.9; `/v1/chat/completions` drops `0`/`0.0`; count_tokens and batches reject numbers |
| 4 | P2 | 3 | A per-message `output_config.effort` from an older turn overrides the current request's top-level effort |
| 5 | P2 | 3 | String-aware `_find_tool_end_boundary`: one unbalanced quote swallows every later tool call or text block. Stop strings are still matched inside JSON strings |
| 6 | P2 | 3 | The thinking-loop and cliff force-close runs at every effort level, including `max`, and has no telemetry gate |
| 7 | P2 | 1 | `use_g128` auto-detection is ambiguous when `pad8(K/128) == pad8(K/64)` (K ≤ 512) |
| 8 | P2 | 1/2 | Test gaps: the dedup 3-slot ring wrap is never exercised numerically; there is no AOT compile at T=256; the compact-tile Pallas kernels are only AOT-compiled, never compared numerically |
| 9 | P2 | 2 | `mse_clip_search=is_prefill`: decode-written V tokens are now quantized without MSE clip search, with no quality measurement |
| 10 | P2 | 2 | `reserve_xla_gib` cut from 4.5 to 3.5 GiB/chip with no measurement cited (the 20 seats do not need it) |
| 11 | P2 | 4 | `--baseline-cache-sig` reuses cached **arm1 (k8v4_for)** logits from the old kernels, which hides any k8v4_for regression this diff introduces |
| 12 | P2/nit | 4 | Concurrent bench: says 17x but defaults to 20; warm-seat capacity uses 400 pages per seat instead of 401 and is only shown for 1 seat; `ok` ignores the 21st-admission result |

---

## Area 1: Odd-INT4 (`odd4_u32`) Pallas MoE kernels

### Verified correct

- **Wide Down decode** (`w3a8_odd4_fused_pallas.py:289-355`): `_decode_odd4_dn_block512_i8` produces columns
  `[a|b|c|z]`, which matches the old four-accumulator layout exactly (`acc0..acc3`, `ws[:, 0:128]..[384:512]`).
  The 2-block variant concatenates per-384-u32 blocks, which matches `c_u32 = block512_start * 384`.
  `_build_dn_odd4_plan(4608, 8)` gives `(0,2),(2,2),(4,2),(6,2),(8,1)`, which covers all 9 blocks with no
  overlap. bm ≥ 16 stays at 512 wide.
- **GU g=128 path** (`:228-251`): `ab_u32` (16 rows) becomes K rows 0-127 under scale row `2sb`, and
  `[c|m, z]` becomes K rows 128-255 under scale row `2sb+1`. The `z` construction is identical to the g=64
  path. Hoisting the `sb` loop outside the column chunks changes only the order of the floating-point sums
  within a column.
- **Small-dedup 2-slot ring** (`:706-890`): GU and DN for slots 0 and 1 are kicked before quantization.
  Step `st` waits on slot `st&1` and prefetches `st+2` into the same slot after its compute. Starts =
  `min(2,n) + max(0,n-2) = n` = waits, for hot and cold separately. Cold slots 0 and 1 are queued either in
  `_kick_c0` (no hot) or during the last hot step, never both. The semaphore delta is zero on every path.
- **Dedup-in-VMEM 3-slot ring** (`:1365-1590`): the slot is carried through `fori_loop` and wraps 0→1→2→0.
  The kick for slot `p` uses expert `2p+tc`; step `st` consumes slot `st mod 3`; the prefetch of `st+3` is
  issued only after the last sub-tile's GU or DN compute on that slot. Hot and cold use separate buffers and
  semaphores, so the cold `_pc_early` kick cannot race the hot ring. Starts and waits are balanced.
- **Prefill hot ring, 2 to 3 slots** (`:2466-2590`): the carry `(sl, y_prev_ti, y_prev_buf)` is correct and
  the pre-kick and prefetch distances match `n_h_slots`.
- **Prologue quantization** (`:372-453`) matches `dynamic_quantize_activations_i8` and `block_fwht_64_last`.
  The scale is per token (`amax/127`, `rint`, clip ±127). `H64` is the ±1 sign matrix (`moe_mixed_w3w4.py:94`)
  and is scaled once by `W3_INV_SQRT_64`, the same as `_vmem_block_fwht_64_bf16`. Padded rows give scale 0
  and int8 0. For `g_pad ≤ 128`, the transpose to `(bm,128)` lanes followed by the `lane_mask` gather is exact.
  Invalid tokens (`-1`) select nothing and get scale 0.
- **`y_hi`/`y_lo` split scatter**: two bf16 dots give the same result as the old single `(b_t, 2bm)` dot.
- **`x_padded8` / `return_padded8`**: quantization is per row (`_tp4_quantize_vmem_i8`, `moe_w4a8.py:2934`),
  so caller-provided pad rows cannot contaminate row 0. Pad rows have `u_*_rw_s[·, r] = 0`, so they add
  nothing. (Nit: a non-finite value in a pad row would give `NaN·0` in a returned pad row. Today's callers
  pad with zeros.)
- **TP4**: the `psum` placement is unchanged. The new `n_routes == 0` early return now also `psum`s its
  zeros, which is harmless.

### #1 P1 (already in HEAD, blocks shipping): odd4 kernels are not in the release binary

`scripts/build_binary.py:93-107` lists every kernel compiled into the source-free bundle
(`_verify_source_free_bundle`, `:777`). `models/inkling2_small/kernels/w3a8_odd4_fused_pallas.py` is not in
the list: the kernel entries end at `w3a8_moe_fast_pallas.py` (`:107`). Three runtime paths import it:
`loader/sharded_checkpoint.py:858` (`W3A8TP4Odd4ColdExpertWeights`), `kernels/moe_mixed_w3w4.py:1516` and
`serving/engine.py:4065`.
**Failure:** the `torad-tpu-serve` binary hits `ModuleNotFoundError` on the first load of any `*-odd4-*`
checkpoint. This diff makes it more urgent because `cli.resolve_kv_mode("auto")` now picks `k8v4_for`
specifically for odd4 sources (`cli.py:165-196`).
**Fix:** add the module to the inventory. The real cause is that the inventory is maintained by hand, so the
lasting fix is to derive it from `models/**.py` minus an explicit exclude list.

### #7 P2: `use_g128` detection is ambiguous at small K

`w3a8_odd4_fused_pallas.py:214-216` infers g=128 from the scale row count:
`sc_rows ≤ pad8(K/128)` and `pad8(K/64) > sc_rows`. For K = 256 or 512, `pad8(K/128) == pad8(K/64) == 8`, so
a g=128 scale tensor is read as g=64. Scale rows 2-3 (K=256) or 4-7 (K=512) are then taken from zero padding,
which silently zeroes half of each K superblock.
Production K is 4608 (40 rows vs 72), so production is unaffected, and the new test only uses K=768.
**Fix:** carry the group size explicitly. `W3A8TP4Odd4ColdExpertWeights` or the manifest already knows it.

### #8a P2: test gaps in the new rings

- `test_mixed_w3w4_odd4_dedup_in_vmem_interpret_parity` uses 10 experts (4 hot, 6 cold). That gives at most
  2 hot and 3 cold unique experts per core, so `has_next_w = st+3 < my_*` is never true and **the ring-wrap
  prefetch is never executed numerically**. The same happens with small-dedup hot (`has_next2` never true).
  Use ≥ 16 unique experts per class.
- The dedup parity test uses only `n_tok=16`, the prologue path. The `n_tok ∈ 129..256` XLA-quant path is
  covered only by AOT at T=160.
- VMEM estimate for dedup at T=256 with D=K=4608, I_loc=576: 3-slot ring 21.8 MiB, 2 int8 inputs
  double-buffered 4.7 MiB, `acc_out` 4.7 MiB, output block ×2 9.4 MiB, about **40.6 MiB against the 48 MiB
  `vmem_limit_bytes`**. AOT stops at T=160. Add `(256, "dedup")` and `(128, "dedup")` (the boundary of the
  prologue path) to `test_w3a8_odd4_fused_v5p_mosaic_aot_594b_dims`.
- The g=128 test compares g=128 kernel output against g=64 kernel output, not against a reference, and does
  not cover the T>256 prefill kernel.

---

## Area 2: compact `(8, 128)` global KV scale tiles and fast `k8v4_for` decode

### Verified correct

The layout is token `t` → row `t >> 7`, column `t & 127` (a row-major reshape of 1024). I checked every
reader and writer reachable in production:

- **Writers:** `fwht_kv.scatter_global_kv_fwht_int4_pages_v3`, `inplace_kv_router.update_global_kv_pages_jax_v3`
  and `_pallas_v3` (the `sc_target_r`/`sc_in` read-modify-write of the whole tile; the new test covers several
  tokens landing in the same tile on rows 0/1/7), `prefill_ici.scatter_global_kv_masked` and
  `scan_pipeline._scatter_block_global_kv`.
- **Decode / Stage 1 / Stage 2:** `_sc_halves_256` and `_sc_row_256` (`off` is always a multiple of 256, so
  `r0, r0+1` cover `[off, off+256)`), `_stage_half` (whole tile copied when `off == 0`; every page is staged
  starting at half 0), `_near_chunk` (`sub*256`), `global_near_subpage_pallas_v3` (`chunk_k = 128`, row
  `ci & 7` taken by mask and sum, with `where` before `sum` so NaNs are dropped), and `_far_*` split-K scratch
  plus `_vmem_sc_256`. `_FAR_SUB_PAGE_CHUNK = 256` gives rows `2c, 2c+1`.
- **Chunked prefill:** `long_ctx_far_prefill` (`bk_sub` is always a multiple of 128; `attention.py:2137-2142`)
  and the `gather_global_kv_pages_pallas_v3` reshape.
- **Tier 2 / 3 / handoff:** `tiered_kv_manager` packs to 1x by reshape, `nvme_kv_tier.store_scales`,
  `disagg_kv_handoff.encode_kv_page_wire`, the `quest_and_h2d_bridge` batch restore, and the engine's
  extract/restore of `gkv`/`dkv` pages. All round-trip `(..., 1024) ↔ (..., 8, 128)` by reshape, so the bytes
  stored on the host and the wire are unchanged (1x).
- **QuEST** `_page_token_scales`, `evict_v3_int8_page_to_fwht_int4` and `_extract_scale_3d` are handled.
- **DSpark L2** goes through `blockspec_far_splitk_pallas` (updated), the shared-prefix path delegates to it,
  and the tail goes through `gather_global_kv_pages_pallas_v3` (updated).
- Remaining `[..., 0, :]` and `0:1` reads are SWA-ring scales (`attention.py:3547/3830`,
  `flash_swa_prefill.py:285/473/979`), the `page_size < 256` fallback (`attention.py:555`, unreachable at
  1024), `v_means_rot` (still 8-row), or the test-only `fwht_kv` Pallas attention. None of them reads compact
  global tiles in production.
- **`v_new_is_fwht_rotated`:** the decode branch passes `v_new_q = gvq·gvsc + vm`, which is in rotated space,
  and skips both the inverse FWHT and the rotation of `acc_cs`. That is mathematically identical because H is
  orthonormal. The prefill branch (`engine.py:1835-1940`, `if is_prefill:`) uses the long-context path, still
  passes unrotated `dequant_v_for_fwht_int4_v3`, and does not receive the flag. That is consistent. The
  v3→v4 gate (`attention.py:2882-2899`) always routes `k8v4_for` to v4, so the v3 fallthrough, which ignores
  the flag, is unreachable for this mode.
- **`jax.lax.cond(any_open, …)`** (`engine.py:785-793`, `828-835`): when no token opens a page, the fast
  branch returns `(vm_existing, zeros(B,1,2,128))`. That has the same shape and dtype as `_compute_all_segs`
  with `n_segs == 1`, and the scatter becomes a no-op, which equals the old masked drop. Correct.
- **Transcript safety** of the fast path: `v_rot_precomputed` is `fwht(v_h)`, the same input as before.

### 400K byte accounting (independent recomputation)

| Item | Per chip, per page |
|---|---|
| K int8 + V int4 (8 global layers × 2 heads × 1024 × 128 × 1.5 B) | 3,145,728 |
| K+V scales, compact 1x bf16 (was 8x: 524,288) | 65,536 |
| `v_means_rot` (8-row) | 32,768 |
| DSpark L2 int8 + 1x scales (was 589,824) | 532,480 |
| **Total** (was 4,292,608) | **3,776,512** |

- **Hot HBM3:** the old test pins 7,104 pages = 17 seats. At the same available bytes, the compact layout
  alone gives 8,074 pages, rounded down to 8,064, which is **20 × 401 = 8,020 with 44 pages spare** even
  without the reserve cut (#10). The reserve cut brings it to 8,320. Note: **20 seats holds at 409,600
  advertised (401 pages). At 442,368 physical (432 pages) it is 19**, since 20 × 432 = 8,640 > 8,320.
- **Warm DDR5:** `page_bytes_per_chip` × 4 chips = 14,991,360 B per page. 224 GiB gives 16,043 pages,
  **40 seats at 401 pages (3 pages spare)** and 37 at 432 pages. The claim holds, but with no margin. Any
  other parked session or any `clamp_host_kv_gb_to_available_ram` reduction drops it to 39.

### #9 P2: decode V quantization loses the MSE clip search

`engine.py:1830` now sets `mse_clip_search=is_prefill`. Every token written during decode (all model output,
which is half of a long agentic transcript) now gets its FoR-INT4 V scale without the clip search, while
prefilled tokens keep it. That is a deliberate speed trade, but neither the diff nor the reports measure the
quality change on decode-written pages. Measure needle and parity on a transcript dominated by decode before
shipping.

### #10 P2: `reserve_xla_gib` cut from 4.5 to 3.5

`scheduler.py:4559` and `:4724` cut the XLA headroom by 1 GiB per chip, which adds about 284 pages. As shown
above, the 20 seats do not need it, and nothing in the diff measures peak XLA temp at T=2048 prefill plus
B=32 verify with the new 3-slot MoE rings. Keep 4.5 unless there is a silicon peak-HBM measurement.

### #8b P2: compact-tile parity is only proven on the XLA fallback

`test_compact_8x128_kv_scales_parity_aot_and_cli_auto` compares legacy and compact tiles with
`use_pallas=False`. The Pallas Stage 1/2, far split-K, near-subpage and long-context far-prefill kernels on
compact tiles are only AOT-compiled. Add an interpret-mode Pallas parity case, since all of these kernels
support `interpret`.

---

## Area 3: `torad-tpu-serve` weekend fixes

### Verified correct

- **Named effort ladder** `none..max`, plus `ultracode` mapped to `max`, gives the same answer on
  `/v1/messages`, count_tokens and batches. The precedence on all three is: per-message `output_config` >
  `reasoning_effort` > top-level `output_config` (unless thinking is disabled) > `thinking.effort` or
  budget. Thinking `disabled` maps to `none` unless a per-message effort or `reasoning_effort` is given.
- **Thinking rescue** (`scheduler.py:3597-3636`): the substituted `kept[-1]` is the bonus token, which the
  engine has not committed yet. `commit_dspark_materialized` commits `anchor + emitted[:-1]`
  (`engine.py:9668-9672`) and `commit_plain_materialized` commits the input token (`:9467`), so the forced
  `<|end_message|>` becomes both the KV entry and the `token_ids` entry at that position. That is
  **`TurnTranscriptTokenCache` safe**. With a lookahead in flight, `defer_close = has_in_flight`
  (`:3829`) defers to `pending_force_end_thinking`, and `_holds_lookahead_for_thinking_guard` stops further
  chaining until the substitution lands. The synchronous call sites (`:4324`, `:4365`) run without an
  in-flight step. Losing `force_plain_step_once` on a deferred step only lowers draft acceptance; the result
  stays correct because DSpark verifies.
- **Raw control-character escaping** across chunks: the streamed `escaped_piece` and the final
  `_escape_raw_json_string_controls` repair agree. Escape state persists across feeds.
- **Holdback** (`chat_format.py:1056-1075`): each character is scanned exactly once by
  `_find_tool_end_boundary`, so the persisted `_tool_scan_in_str` cannot be applied twice.
- **Loop breaker:** turns containing only `<system-reminder>` (string or blocks) no longer reset the
  human-intervention boundary. `Bash("true")`, `:`, and `sleep [N[smhd]]` repeated twice warn with the
  no-op-wait message. Compound commands are deliberately not matched, so `until [ -e M ]; do sleep 5; done`
  is allowed. The `/v1/messages` reject path appends a trailing system nudge. The effort line is placed
  after the leading system messages (`chat_format.py:186`), so the nudge does not move it.
- **Cython (`annotation_typing=False`)**: the new annotations are plain Python. `deque` is imported
  (`scheduler.py:38`), and `token_budget_reasoning_governor.py` is in the inventory (`build_binary.py:224`).

### #3 P2: numeric `effort` handling differs by endpoint and is wrong on two of them

- `/v1/messages`: `_coerce_explicit_effort` (`http_app.py:1020-1031`) turns numbers into strings, e.g.
  `0` → `"0"` and `0.5` → `"0.5"`. `_format_thinking_effort` then looks up the string in
  `INKLING2_EFFORT_MAP` with a default of 0.9 (`chat_format.py:79-81`). **`output_config: {effort: 0}`
  renders "Thinking effort level: 0.9"**, the opposite of what was asked.
- `/v1/chat/completions` (`http_app.py:4084-4091`): the `or` chain skips falsy values, so
  `reasoning_effort: 0` or `0.0` falls through to the next source or to the default 0.9.
- count_tokens (`_effort`) and batches (`_string`) reject numbers with 400.

**Fix:** pick one contract. Either reject non-strings everywhere, or accept a number clamped to
`[0, 0.99]` and pass it through as a float, which `_format_thinking_effort` already supports in its
`else` branch. Use `is not None` instead of `or`.

### #4 P2: an old per-message effort wins over the current request

All four paths take the last message that carries an `output_config` (`http_app.py:1067`, `:4078`;
`anthropic_count_tokens_endpoint.py:373`; `anthropic_message_batches_bridge.py:154`). Example: top-level
`output_config.effort = "high"`, with messages `[user T1 {output_config: low}, assistant, user T2]`. The
result is **`low`**, taken from turn 1. The new test
`test_per_message_output_config_effort_overrides_request_default` only covers the case where the latest
message has the field.
This also costs speed: the effort line sits at the head of the prompt (`chat_format.py:186`), so an effort
change between turns invalidates the prefix and turn-park cache for the whole 400K transcript.
**Fix:** consider only the final user message, or let top-level `output_config` beat per-message values
from earlier turns.

### #5 P2: string-aware tool-end scanning can't recover from malformed JSON

`_find_tool_end_boundary` (`chat_format.py:1088-1132`) ignores `<|end_message|>`, `<|message_model|>` and
`<|content_*|>` while it thinks it is inside a string. If the model emits one unbalanced `"`, which is
already a malformed-JSON case, every later parallel tool call and any final text is absorbed into the first
tool's `raw` arguments until a stop string. The old `text.find(END_MESSAGE)` recovered at the next tag.
Also, `<|endoftext|>` and `<|content_model_end_sampling|>` are still matched anywhere in the buffer,
including inside JSON strings (`:1033-1037`), so a tool argument that contains those literals still
truncates the stream.
The real distinction is a special token versus literal text, and the scheduler already knows the token ids
(`resolve_tokenizer_special_ids`). Passing a "special token boundary" signal down to the parser would fix
both cases without guessing string state from text.

### #6 P2: force-closing thinking changes behavior at `max` effort

`_thinking_answer_cliff_reserve` (`scheduler.py:3518-3522`) closes thinking when fewer than
`min(2048, max_tokens/8)` tokens remain. Loop detection (`:3610-3622`: period ≤ 64, ≥ 5 repeats, ≥ 40
tokens, checked every 32 thinking tokens) fires at every effort level, including `max`/`xhigh`. Both rules
are reasonable, but they change behavior at the levels this work was meant to leave untouched, and
legitimate repetitive reasoning (tables, enumerations, repeated code lines) can match a period-≤64 pattern
5 times. Count forced closes by reason and effort level in `/metrics` before relying on it.

---

## Area 4: live TPU benchmark harnesses

### #2 P1 (harness only): crash when resuming from cached arms

`bench_real_world_k8v4_w3w4_tpu.py:1967-1984` now loads the W4 baseline lazily (`_ensure_w4_loaded`). When
both arm0 and arm1 are cache hits (the default rerun, or the Spot-preemption resume through
`--arm-cache-gcs`) and `--cptq-ckpt` is empty (the default), the in-memory conversion at `:2285` calls
`convert_w4_to_mixed_w3w4_on_tpu_fast(weights_w4=None, …)` and crashes. That breaks exactly the resume path
the GCS arm cache was added for.
**Fix:** call `w4, _ = _ensure_w4_loaded()` in the `else:` branch before converting.

### #11 P2: `--baseline-cache-sig` reuses k8v4_for results from the old code

`base_sig` (`:2176`) is applied to **both** arm0 (int8 baseline) and arm1 (`k8v4_for_only`). This diff
changes the k8v4_for path itself (compact tiles, rotated `v_new`, decode without MSE clip), so a reused
arm1 reports old-kernel quality as if it were the current code. The target-token check only proves that the
prompts match. Restrict the override to arm0, or include the kernel source hash in the signature.

### #12 P2/nit: `bench_concurrent_17x400k_odd4_tpu.py`

- The file name, docstring, log prefix `[17x400k]` and report key `post_17x400k_decode` say 17, but the
  default is 20 sessions.
- `warm_400k_seats_ddr5 = max_pages // 400` (`:119`) counts 400 pages per seat, while a session that
  crosses page 401 needs 401. It gives the right answer today only because 16,043 // 401 is also 40.
  Only seat 0 is actually offloaded, so "40 warm" is computed, not exercised.
- `ok` (`:337`) does not include `admitted_21st_400k_session_ok`.
- The rest of the script checks out: `need_pages` uses 401 per seat; `idle_offload_ttl_s=1.0` cannot fire
  during prefill because sweeps only run when the script calls them; disjointness checks run before and
  after decode; the H2D restore checks the `restored_pages` delta.

---

## Sign-off by area

- **Area 1 (odd4 kernels):** math, DMA rings and semaphore balance are green. Fix #1 before shipping a
  release binary. #7 and #8a are cleanup.
- **Area 2 (compact tiles + k8v4_for decode):** green for correctness on every production reader and writer
  I traced. The 400K accounting is confirmed at 20 hot (advertised, 401 pages) and 40 warm, each with a few
  pages to spare. #9 and #10 need a measurement, and #8b is a coverage gap.
- **Area 3 (serve fixes):** the named effort ladder and the thinking rescue are green, and the rescue is
  transcript and cache safe. #3, #4 and #5 are worth fixing before Claude Code traffic depends on them.
- **Area 4 (harnesses):** fix #2. The rest is reporting hygiene.
