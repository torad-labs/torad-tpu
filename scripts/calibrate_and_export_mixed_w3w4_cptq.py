#!/usr/bin/env python3
"""200K–400K Real-Replay Cross-Layer CPTQ Calibrator & Streaming Checkpoint Exporter.

Calibrates and exports a production `torad-tpu-sharded-v1` (`moe_sharding="mixed_w3w4_tp4"`)
Inkling 2 Small checkpoint on 4-chip Cloud TPU v5p-8 using real **200K–400K** multi-turn coding /
tool-use trajectories with **TRUE 2-pass real-engine replay** (zero synthetic `dx` heuristics):

  - **Pass 0 (Teacher: `W4A8 + int8 KV`)**:
      Prefills 3 disjoint unrepeated 200K–400K trajectories on the exact baseline `W4A8 + int8 KV`
      engine, collecting:
        1. Full-prefix `(48, 384)` routing counts across ALL ~913K tokens of the 200K–400K prompts
           (not only the tail window) so `E_hot` reflects true long-session expert hotness.
        2. Full-rank deep-window reference MoE inputs `X_ref[48, N_cal, 4608]` (`bf16`, `N_cal = 12,288`
           across ~200K, ~300K, ~395K; strictly `> 2.66 * D=4608`).

  - **Pass 1 (Initial `Mixed W3/W4` GPTQ)**:
      4-chip parallel 1-layer `lax.dynamic_slice_in_dim` conversion (`+0.95 GiB/chip` temp HBM3)
      applying Block-64 Hadamard + Block-64 Cholesky GPTQ to `w_gu` and exact chip-local `(576, 576)`
      SiTU intermediate CPTQ/GPTQ to `w_dn` (using routed-row-only gathering).

  - **Pass 2a (True Candidate Replay: `Mixed W3/W4 + k8v4_for KV`)**:
      Replays the EXACT same 200K–400K prompts through the REAL Pass-1 `Mixed W3/W4 + k8v4_for`
      serving engine (`LiveTPUv3Engine`) to capture TRUE measured candidate inputs `X_q[48, N_cal, 4608]`
      after real Attention-Residual block mixing, real RMSNorm, real ShortConv, real `k8v4_for` KV
      attention drift, real hot W4 + cold W3 MoE, and real activation-quantized INT8 routing.

  - **Pass 2b (Exact Closed-Form Cross-Layer + KV-Drift CPTQ from Clean W4)**:
      Frees Pass-1 weights, reloads clean original `W4A8` weights (zero double quantization, never
      holds two 594B device models alive), solves exact closed-form `C_in` from TRUE `(X_q[l], X_ref[l])`
      and exact chip-local `C_mid_c` from TRUE `(M_q_c, M_ref_c)` independently on all 4 chips,
      saves the canonical `torad-tpu-cptq-calib-v1` archive (`h_mid_c<chip>_<layer>`, compatible
      with `convert_mixed_w3w4_moe.py`), and exports `torad-tpu-sharded-v1` with `dspark_weights`
      and `tokenizer.json`.

Usage on TPU v5p-8:
  python scripts/calibrate_and_export_mixed_w3w4_cptq.py \\
    --base-ckpt gs://torad-rig-weights-us-central1/models/inkling2/inkling-2-small/uncensored-71d34fecf8/tpu-v5p-w4a8 \\
    --out-ckpt gs://torad-rig-weights-us-central1/models/inkling2/inkling-2-small/uncensored-71d34fecf8/tpu-v5p-mixed-w3w4-cptq-400k \\
    --out-calib-archive /tmp/cptq_calib_200k_400k.npz \\
    --e-hot 64 --boundary-layers 0,1,46,47
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
from pathlib import Path
import resource
import sys
import tempfile
import time
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 0. Memory Telemetry Helpers (Host RSS + All-4-Chip TPU HBM3)
# ---------------------------------------------------------------------------
def sample_memory_snapshot(devices: Sequence[Any] | None = None) -> dict[str, Any]:
    """Measure real host RSS/VmHWM and all-chip TPU HBM3 usage (GiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    # On Linux ru_maxrss is in KiB; on macOS it is bytes.
    max_rss_gib = ru.ru_maxrss / (1024.0 * 1024.0) if sys.platform.startswith("linux") else ru.ru_maxrss / (1024.0**3)
    rss_now_gib = max_rss_gib
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    rss_now_gib = float(parts[1]) / (1024.0 * 1024.0)
            elif line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    max_rss_gib = float(parts[1]) / (1024.0 * 1024.0)
    per_chip_used: list[float] = []
    per_chip_peak: list[float] = []
    per_chip_lim: list[float] = []
    if devices is not None:
        for d in devices:
            st = d.memory_stats() or {}
            per_chip_used.append(round(st.get("bytes_in_use", 0) / (1024.0**3), 3))
            per_chip_peak.append(round(st.get("peak_bytes_in_use", 0) / (1024.0**3), 3))
            per_chip_lim.append(round(st.get("bytes_limit", 0) / (1024.0**3), 3))
    return {
        "host_rss_gib": round(rss_now_gib, 2),
        "host_peak_rss_gib": round(max_rss_gib, 2),
        "tpu_hbm_used_gib_per_chip": per_chip_used,
        "tpu_hbm_peak_gib_per_chip": per_chip_peak,
        "tpu_hbm_limit_gib_per_chip": per_chip_lim,
    }


def _pack_i4_jax(arr_i4: Any) -> Any:
    """Pack signed int4 array (last dim even) into exact 0.5 B/elem uint8 on TPU."""
    import jax
    import jax.numpy as jnp

    u = jax.lax.bitcast_convert_type(arr_i4.astype(jnp.int8), jnp.uint8) & jnp.uint8(0x0F)
    u2 = u.reshape(*arr_i4.shape[:-1], int(arr_i4.shape[-1]) // 2, 2)
    return (u2[..., 0] | (u2[..., 1] << jnp.uint8(4))).astype(jnp.uint8)


def _unpack_i4_jax(packed_u8: Any) -> Any:
    """Unpack uint8 nibble pairs back to exact signed int4 (last dim * 2) on TPU."""
    import jax.numpy as jnp

    lo = (packed_u8 & jnp.uint8(0x0F)).astype(jnp.int8)
    lo = jnp.where(lo >= jnp.int8(8), lo - jnp.int8(16), lo)
    hi = ((packed_u8 >> jnp.uint8(4)) & jnp.uint8(0x0F)).astype(jnp.int8)
    hi = jnp.where(hi >= jnp.int8(8), hi - jnp.int8(16), hi)
    return jnp.stack([lo, hi], axis=-1).reshape(*packed_u8.shape[:-1], int(packed_u8.shape[-1]) * 2).astype(jnp.int4)


def _ordered_shards(arr: Any, num_chips: int) -> list[Any]:
    by_idx = {}
    for s in arr.addressable_shards:
        idx0 = s.index[0]
        c = int(idx0.start or 0) if isinstance(idx0, slice) else int(idx0)
        by_idx[c] = s
    return [by_idx[c] for c in range(num_chips)]


# ---------------------------------------------------------------------------
# 1. Real-World 200K–400K Calibration Corpus (Disjoint from Eval Prompts)
# ---------------------------------------------------------------------------
def build_deep_context_calibration_prompts(
    tokenizer: Any,
    *,
    depths: Sequence[int] = (204800, 307200, 401408),
    seed_offset_base: int = 1700,
) -> list[tuple[int, list[int]]]:
    """Build diverse, unrepeated 200K–400K coding/tool-use trajectories for CPTQ calibration.

    Uses chunk offsets strictly disjoint from the held-out evaluation prompts in
    `scripts/bench_real_world_k8v4_w3w4_tpu.py` so calibration never leaks eval tails.
    """
    from scripts.bench_real_world_k8v4_w3w4_tpu import _render_tool_history, build_real_code_chunks

    chunks = build_real_code_chunks()
    questions = [
        "Trace the end-to-end data flow across the modules read above and propose a concrete refactor.",
        "Audit the concurrency, memory ownership, and error-handling paths in the code read above.",
        "Summarize the invariants, edge cases, and failure modes across all files inspected above.",
    ]
    prompts: list[tuple[int, list[int]]] = []
    for i, target_d in enumerate(depths):
        off = (seed_offset_base + i * 389) % max(1, len(chunks))
        toks = _render_tool_history(
            tokenizer,
            chunks,
            int(target_d),
            start_offset=off,
            final_user_question=questions[i % len(questions)],
        )
        prompts.append((int(target_d), toks))
    return prompts


# ---------------------------------------------------------------------------
# 2. True Engine Capture: Full-Prefix Routing Counts + Deep-Window Probes
# ---------------------------------------------------------------------------
def capture_deep_context_cptq_probes_tpu(
    engine: Any,
    prompts: Sequence[tuple[int, list[int]]],
    *,
    probe_tokens_per_prompt: int = 4096,
    prefill_chunk: int = 2048,
    probe_chunk: int = 512,
    collect_full_prefix_routing: bool = True,
) -> dict[str, Any]:
    """Prefill 200K–400K prompts on `engine` and capture real routing counts + deep-window MoE probes.

    Validates that `_target_forward_core` supports `collect_moe_calib` BEFORE running; never passes
    `collect_moe_calib` on chunks that do not need capture. When `collect_full_prefix_routing=True`,
    accumulates `(48, 384)` routing counts across EVERY token of the 200K–400K prompts (deleting the
    per-chunk activation tensor immediately after reading the 73 KiB count array), and retains the
    trailing `probe_tokens_per_prompt` deep-window MoE inputs `X[48, N_cal, 4608]` (`bf16`).
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
    from models.inkling2_small.kernels.moe_w4a8 import choose_moe_max_tiles
    from models.inkling2_small.serving.engine import _target_forward_core
    from models.inkling2_small.spec import N_LAYERS_PER_ATTN_RES_BLOCK, NUM_EXPERTS_PER_TOK

    sig = inspect.signature(_target_forward_core)
    if "collect_moe_calib" not in sig.parameters:
        raise RuntimeError(
            "_target_forward_core does not expose `collect_moe_calib`; cannot capture real-engine "
            "CPTQ activations. Ensure the engine capture hook is present before running calibration."
        )

    w = engine.weights
    num_layers = int(engine.num_layers)
    num_blocks = num_layers // N_LAYERS_PER_ATTN_RES_BLOCK
    v_unpad = int(w.unpadded_vocab_size)
    n_experts = int(w.swa.router_bias.shape[-1])
    pb = int(engine.PAGE_BUCKETS[0])

    fn_cache: dict[tuple[int, str], Any] = {}

    def _get_step_fn(q_len: int, mode: str):
        # mode in ("none", "counts_only", "full"):
        #   - "none": no calib output
        #   - "counts_only": returns ONLY 72 KiB (48, 384) routing counts (avoids 864 MiB/chip activation return!)
        #   - "full": returns (48, q_len, 4608) activations + (48, 384) routing counts
        key = (q_len, mode)
        if key in fn_cache:
            return fn_cache[key]
        want_calib = mode != "none"
        max_tiles = choose_moe_max_tiles(q_len, NUM_EXPERTS_PER_TOK, engine.experts_per_chip)
        n_splits = min(16, max(1, pb))

        def _body(
            token_embd, token_embd_norm, output_res_query, output_norm,
            lm_head_i8, lm_head_sc, swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens,
            write_phys_pages, write_page_offs, valid_tok_mask, n_valid_tokens,
        ):
            v_loc = int(token_embd.shape[1])
            extra_kw = {"collect_moe_calib": True} if want_calib else {}
            out = _target_forward_core(
                token_embd[0], token_embd_norm[0], output_res_query[0], output_norm[0],
                lm_head_i8[0], lm_head_sc[0],
                jax.tree.map(lambda a: a[0], swa_w),
                jax.tree.map(lambda a: a[0], glob_w),
                jax.tree.map(lambda a: a[0], moe_w),
                jax.tree.map(lambda a: a[0], gkv),
                jax.tree.map(lambda a: a[0], slots),
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens,
                write_phys_pages, write_page_offs,
                num_blocks=num_blocks,
                num_layers=num_layers,
                v_loc=v_loc,
                group_size=int(w.group_size),
                log_scale_floor=int(w.log_scale_floor),
                log_scale_alpha=float(w.log_scale_alpha),
                situ_beta=float(w.situ_beta),
                situ_linear_beta=float(w.situ_linear_beta),
                qk_clip=float(w.qk_clip),
                rel_clip_thr=float(w.rel_clip),
                route_scale=float(w.route_scale),
                final_logit_softcapping=float(w.final_logit_softcapping),
                unpadded_vocab_size=v_unpad,
                moe_max_tiles=max_tiles,
                is_prefill=True,
                global_num_splits=n_splits,
                compute_greedy=False,
                compute_topk=False,
                logits_mode="none",
                return_logits_loc=False,
                compute_taps=False,
                update_conv_slots=True,
                update_swa_slots=True,
                valid_tok_mask=valid_tok_mask,
                n_valid_tokens=n_valid_tokens,
                **extra_kw,
            )
            new_gkv = jax.tree.map(lambda a: a[None, ...], out[0])
            new_slots = jax.tree.map(lambda a: a[None, ...], out[1])
            if mode == "full":
                return new_gkv, new_slots, out[12][None, ...], out[13][None, ...]
            if mode == "counts_only":
                return new_gkv, new_slots, out[13][None, ...]
            return new_gkv, new_slots

        in_specs = (P("tp"),) * 11 + (P(),) * 10
        if mode == "full":
            out_specs = (P("tp"), P("tp"), P("tp"), P("tp"))
        elif mode == "counts_only":
            out_specs = (P("tp"), P("tp"), P("tp"))
        else:
            out_specs = (P("tp"), P("tp"))
        fn = jax.jit(
            jax.shard_map(_body, mesh=engine.mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
            donate_argnums=(9, 10),
        )
        fn_cache[key] = fn
        return fn

    counts_acc = np.zeros((num_layers, n_experts), dtype=np.float64)
    total_routing_tokens = 0
    x_chunks_by_layer: list[list[np.ndarray]] = [[] for _ in range(num_layers)]
    depth_records: list[dict[str, Any]] = []

    for p_idx, (target_d, seq_raw) in enumerate(prompts):
        t_p0 = time.perf_counter()
        seq = [int(t) for t in seq_raw]
        n_seq = len(seq)
        n_probe = min(int(probe_tokens_per_prompt), (n_seq // probe_chunk) * probe_chunk)
        n_probe = (n_probe // probe_chunk) * probe_chunk
        prefix_len = n_seq - n_probe
        n_pages_need = (n_seq + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE

        slot_id = engine._free_slots.pop()
        pages = [engine._free_pages.pop() for _ in range(n_pages_need)]
        engine.slots = engine._reset_slot_fn(engine.slots, jnp.int32(slot_id))
        bt_np = np.zeros((1, pb), dtype=np.int32)
        bt_np[0, :n_pages_need] = np.asarray(pages, dtype=np.int32)
        bt_dev = jax.device_put(bt_np, engine._sharding_rep)
        slot_dev = jax.device_put(np.asarray([slot_id], dtype=np.int32), engine._sharding_rep)
        vb_dev = jax.device_put(np.asarray([True], dtype=np.bool_), engine._sharding_rep)

        def _exec_chunk(pos: int, take: int, pad_q: int, mode: str):
            tok_np = np.zeros((1, pad_q), dtype=np.int32)
            tok_np[0, :take] = np.asarray(seq[pos : pos + take], dtype=np.int32)
            qpos_np = np.arange(pos, pos + pad_q, dtype=np.int32)[None, :]
            vtok_np = (np.arange(pad_q, dtype=np.int32) < take)[None, :]
            abs_idx = pos + np.arange(pad_q, dtype=np.int32)
            page_idx = np.clip(abs_idx // BLOCKSPEC_PAGE_SIZE, 0, n_pages_need - 1)
            w_phys = np.where(np.arange(pad_q) < take, np.asarray(pages, dtype=np.int32)[page_idx], 0)[None, :]
            w_off = np.where(np.arange(pad_q) < take, abs_idx % BLOCKSPEC_PAGE_SIZE, 0)[None, :]
            fn = _get_step_fn(pad_q, mode)
            res = fn(
                *engine._w_common,
                engine.gkv,
                engine.slots,
                jax.device_put(tok_np, engine._sharding_rep),
                jax.device_put(qpos_np, engine._sharding_rep),
                slot_dev,
                vb_dev,
                bt_dev,
                jax.device_put(np.asarray([pos + take], dtype=np.int32), engine._sharding_rep),
                jax.device_put(w_phys, engine._sharding_rep),
                jax.device_put(w_off, engine._sharding_rep),
                jax.device_put(vtok_np, engine._sharding_rep),
                jax.device_put(np.asarray([take], dtype=np.int32), engine._sharding_rep),
            )
            if mode == "full":
                engine.gkv, engine.slots, x_shd, rc_shd = res
                rc_0 = np.asarray(rc_shd.addressable_shards[0].data[0], dtype=np.float64)
                x_out = np.asarray(x_shd.addressable_shards[0].data[0])[:, :take, :]
                x_shd.delete()
                rc_shd.delete()
                return x_out, rc_0
            if mode == "counts_only":
                engine.gkv, engine.slots, rc_shd = res
                rc_0 = np.asarray(rc_shd.addressable_shards[0].data[0], dtype=np.float64)
                rc_shd.delete()
                return None, rc_0
            engine.gkv, engine.slots = res
            return None, None

        try:
            # 1. Prefix prefill `[0 .. prefix_len)`: compiled counts_only mode avoids returning 864 MiB/chip activations!
            pos = 0
            pf_mode = "counts_only" if collect_full_prefix_routing else "none"
            while pos < prefix_len:
                take = min(int(prefill_chunk), prefix_len - pos)
                pad_q = int(prefill_chunk) if take >= 1024 else (1024 if take > 512 else 512)
                _, rc_blk = _exec_chunk(pos, take, pad_q, mode=pf_mode)
                if rc_blk is not None:
                    counts_acc += rc_blk
                    total_routing_tokens += take
                pos += take

            # 2. Deep-context probe capture over `[prefix_len .. n_seq)` (200K–400K window!)
            while pos < n_seq:
                take = min(int(probe_chunk), n_seq - pos)
                x_blk, rc_blk = _exec_chunk(pos, take, int(probe_chunk), mode="full")
                assert x_blk is not None and rc_blk is not None
                counts_acc += rc_blk
                total_routing_tokens += take
                for l in range(num_layers):
                    x_chunks_by_layer[l].append(x_blk[l])
                pos += take
        finally:
            engine._free_pages.extend(pages)
            engine._free_slots.append(slot_id)

        depth_records.append(
            {
                "prompt_idx": p_idx,
                "target_depth": int(target_d),
                "actual_tokens": n_seq,
                "probe_start_pos": prefix_len,
                "probe_end_pos": n_seq,
                "probe_tokens": n_probe,
                "full_prefix_routing_collected": bool(collect_full_prefix_routing),
                "elapsed_s": round(time.perf_counter() - t_p0, 1),
            }
        )
        print(
            f"[cptq_capture] Prompt {p_idx + 1}/{len(prompts)} depth={n_seq:,} tok "
            f"(deep window [{prefix_len:,}..{n_seq:,}), {n_probe:,} probe tok, "
            f"routing_tok_cum={total_routing_tokens:,}) done in {depth_records[-1]['elapsed_s']:.1f}s",
            flush=True,
        )

    x_by_layer = [np.concatenate(x_chunks_by_layer[l], axis=0) for l in range(num_layers)]
    del x_chunks_by_layer
    gc.collect()
    return {
        "routing_counts": counts_acc,
        "total_routing_tokens": int(total_routing_tokens),
        "x_by_layer": x_by_layer,
        "n_cal_tokens": int(x_by_layer[0].shape[0]),
        "depth_records": depth_records,
    }


# ---------------------------------------------------------------------------
# 3. 4-Chip CPTQ Quantizer from TRUE Measured `(X_q, X_ref)` Activation Pairs
# ---------------------------------------------------------------------------
def run_cptq_quantize_from_measured_pairs_on_tpu(
    weights: Any,
    routing_counts: np.ndarray,
    x_ref_by_layer: Sequence[np.ndarray],
    x_q_by_layer: Sequence[np.ndarray] | None = None,
    *,
    e_hot: int = 64,
    boundary_layers: Sequence[int] = (0, 1, 46, 47),
    gptq_damp_ratio: float = 0.02,
    repair_damp_ratio: float = 0.05,
    cptq_alpha: float = 0.85,
    max_rel_delta: float = 0.15,
    e_batch: int = 64,
    w3_format: str = "odd4_u32",
    out_calib_archive: str | Path | None = None,
    calib_metadata: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Convert 594B `W4A8TP4ExpertWeights` -> CPTQ-repaired `MixedW3W4TP4ExpertWeights` on 4 TPU chips.

    Uses TRUE measured `(X_q[l], X_ref[l])` activation pairs captured from real engine replay
    (when `x_q_by_layer is None`, runs Pass-1 GPTQ with `X_q == X_ref` and shard-local `w_dn` repair).
      - Uses 1-layer `lax.dynamic_slice_in_dim` (`+0.95 GiB/chip` temp HBM3) on all 4 chips in parallel.
      - Computes candidate routing via exact serving INT8 router arithmetic (`compute_native_router_topk_jax`).
      - Uses routed-row-only gathering (`max_rows_per_expert`) in Stage 2 for 12–20x lower memory & runtime.
      - Frees the 71.5 GiB/chip W4 MoE banks BEFORE uploading the compact 62.6 GiB/chip Mixed W3/W4 banks.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from models.inkling2_small.kernels.cptq_long_context import (
        accumulate_shard_local_mid_grams_jax,
        apply_cptq_and_quantize_w3_bank_jax,
        canonical_mixed_perm_sha256,
        compute_cptq_repair_operator_np,
        compute_native_router_topk_jax,
        dequant_w3_bank_unrotated_f32_jax,
        save_cptq_calib_archive,
    )
    from models.inkling2_small.kernels.moe_mixed_w3w4 import (
        MixedW3W4TP4ExpertWeights,
        W3A8TP4ColdExpertWeights,
        plan_hot_cold_expert_permutation,
        unpack_w3_bitplane_i8,
    )
    from models.inkling2_small.kernels.w3a8_odd4_fused_pallas import (
        W3A8TP4Odd4ColdExpertWeights,
        pack_w3_odd4_k256_jax,
        pack_w3_odd4_n512_jax,
    )
    use_odd4 = str(w3_format).strip().lower() == "odd4_u32"
    if str(w3_format).strip().lower() not in ("odd4_u32", "bitplane_u8"):
        raise ValueError(f"Unsupported w3_format={w3_format!r}; expected 'odd4_u32' or 'bitplane_u8'.")
    from models.inkling2_small.kernels.moe_w4a8 import W4A8TP4ExpertWeights
    from scripts.convert_mixed_w3w4_moe import permute_inkling2_routers_v3

    t0 = time.perf_counter()
    is_pass2_replay = x_q_by_layer is not None
    pass_tag = "cptq_pass2_measured_replay" if is_pass2_replay else "cptq_pass1_gptq_init"

    moe = weights.moe
    assert isinstance(moe, W4A8TP4ExpertWeights)
    num_chips, num_layers, num_experts, k_dim, n_gu = (int(d) for d in moe.w_gu_i4.shape)
    i_loc = int(moe.w_dn_i4.shape[3])
    d_dim = int(moe.w_dn_i4.shape[4])
    gu_sc_w4_rows = int(moe.w_gu_sc.shape[3])
    dn_sc_w4_rows = int(moe.w_dn_sc.shape[3])
    g_w4 = int(weights.group_size)
    n_g_gu = k_dim // g_w4
    n_g_dn = i_loc // g_w4
    e_cold = num_experts - int(e_hot)
    gu_sc_w3_rows = ((k_dim // 64 + 7) // 8) * 8
    dn_sc_w3_rows = ((i_loc // 64 + 7) // 8) * 8

    devs = list(jax.devices()[:num_chips])
    mesh = Mesh(np.array(devs), ("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))
    sh_rep = NamedSharding(mesh, P())

    b_set = {int(l) for l in boundary_layers if 0 <= int(l) < num_layers}
    b_layers = [l for l in range(num_layers) if l in b_set]
    m_layers = [l for l in range(num_layers) if l not in b_set]
    n_bnd, n_mid = len(b_layers), len(m_layers)

    layer_is_boundary = np.zeros((num_layers,), dtype=np.bool_)
    layer_bank_idx = np.zeros((num_layers,), dtype=np.int32)
    perms = np.broadcast_to(np.arange(num_experts, dtype=np.int32)[None, :], (num_layers, num_experts)).copy()
    hot_coverages: list[float] = []

    for i_b, l in enumerate(b_layers):
        layer_is_boundary[l] = True
        layer_bank_idx[l] = i_b
    for i_m, l in enumerate(m_layers):
        layer_is_boundary[l] = False
        layer_bank_idx[l] = i_m
        p_l, cov_l = plan_hot_cold_expert_permutation(routing_counts[l], e_hot=e_hot)
        perms[l] = p_l
        hot_coverages.append(cov_l)

    n_cal = int(x_ref_by_layer[0].shape[0])
    print(
        f"[{pass_tag}] Starting on {n_mid} middle layers "
        f"(e_hot={e_hot}, mean_hot_cov={np.mean(hot_coverages):.3f}, N_cal={n_cal:,})",
        flush=True,
    )

    def _pull_sharded(arr: jax.Array) -> list[np.ndarray]:
        sh = _ordered_shards(arr, num_chips)
        out = [np.array(s.data[0], copy=True) for s in sh]
        arr.delete()
        return out

    @jax.jit
    def _unpack_one_dev(pk_u8):
        return _unpack_i4_jax(pk_u8)

    def _upload_sharded(per_chip_np: list[np.ndarray], dtype: Any) -> jax.Array:
        arrs = []
        for c in range(num_chips):
            with jax.default_device(devs[c]):
                arrs.append(jax.device_put(jnp.asarray(per_chip_np[c][None, ...], dtype=dtype), devs[c]))
        shape = (num_chips,) + tuple(int(d) for d in per_chip_np[0].shape)
        return jax.make_array_from_single_device_arrays(shape, sh_tp, arrs)

    def _upload_i4_from_packed(per_chip_pk: list[np.ndarray]) -> jax.Array:
        arrs = []
        for c in range(num_chips):
            with jax.default_device(devs[c]):
                pk_dev = jax.device_put(jnp.asarray(per_chip_pk[c][None, ...], dtype=jnp.uint8), devs[c])
                u_i4 = _unpack_one_dev(pk_dev)
                jax.block_until_ready(u_i4)
                pk_dev.delete()
                arrs.append(u_i4)
        s0 = per_chip_pk[0].shape
        shape = (num_chips,) + tuple(int(d) for d in s0[:-1]) + (int(s0[-1]) * 2,)
        return jax.make_array_from_single_device_arrays(shape, sh_tp, arrs)

    @jax.jit
    def _slice_layer_tp4(w_i4_5d, w_sc_5d, li):
        def _chip(wi, ws, l_s):
            return (
                jax.lax.dynamic_slice_in_dim(wi[0], l_s, 1, axis=0)[0][None, ...],
                jax.lax.dynamic_slice_in_dim(ws[0], l_s, 1, axis=0)[0][None, ...],
            )

        return jax.shard_map(
            _chip, mesh=mesh, in_specs=(P("tp"), P("tp"), P()), out_specs=(P("tp"), P("tp")), check_vma=False
        )(w_i4_5d, w_sc_5d, li)

    @jax.jit
    def _pack_layer_tp4(w_l_4d, s_l_4d):
        def _chip(wl, sl):
            return _pack_i4_jax(wl[0])[None, ...], sl[0][None, ...]

        return jax.shard_map(
            _chip, mesh=mesh, in_specs=(P("tp"), P("tp")), out_specs=(P("tp"), P("tp")), check_vma=False
        )(w_l_4d, s_l_4d)

    @jax.jit
    def _extract_hot_pack_tp4(w_l_4d, s_l_4d, hids):
        def _chip(wl, sl, hi):
            return _pack_i4_jax(wl[0][hi])[None, ...], sl[0][hi][None, ...]

        return jax.shard_map(
            _chip, mesh=mesh, in_specs=(P("tp"), P("tp"), P()), out_specs=(P("tp"), P("tp")), check_vma=False
        )(w_l_4d, s_l_4d, hids)

    @jax.jit
    def _gram_pair_dev0(xq_f, xr_f):
        n = jnp.float32(max(1, int(xq_f.shape[0])))
        h = jnp.einsum("ti,tj->ij", xq_f, xq_f, preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGHEST) / n
        g = jnp.einsum("ti,tj->ij", xq_f, xr_f, preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGHEST) / n
        return h, g

    @jax.jit
    def _quant_gu_batch_cptq_tp4(w_l_4d, s_l_4d, cids, c_in, schur_in):
        def _chip(wl, sl, ci, cm, sm):
            gu_i4 = wl[0][ci]
            gu_sc = sl[0][ci]
            eb = int(gu_i4.shape[0])
            w_f32 = (
                gu_i4.astype(jnp.float32).reshape(eb, n_g_gu, g_w4, n_gu)
                * gu_sc[:, :n_g_gu, None, :].astype(jnp.float32)
            ).reshape(eb, k_dim, n_gu)
            u8, sc = apply_cptq_and_quantize_w3_bank_jax(w_f32, c_repair=cm, schur_mats=sm)
            return u8[None, ...], sc[None, ...]

        return jax.shard_map(
            _chip,
            mesh=mesh,
            in_specs=(P("tp"), P("tp"), P(), P(), P()),
            out_specs=(P("tp"), P("tp")),
            check_vma=False,
        )(w_l_4d, s_l_4d, cids, c_in, schur_in)

    # Cache routed-row-capped mid-gram JIT by `(eb, cap_rows)` so we project ONLY routed rows!
    mid_gram_fn_cache: dict[tuple[int, int], Any] = {}

    def _get_mid_gram_fn(cap_rows: int):
        key = (int(e_batch), int(cap_rows))
        if key in mid_gram_fn_cache:
            return mid_gram_fn_cache[key]

        @jax.jit
        def _fn(w_l_4d, s_l_4d, cids, gu_u8_b, gu_sc_b, xq_f, xr_f, cold_ids_b, cold_w_b):
            def _chip(wl, sl, ci, u8b, scb, xq, xr, c_ids, c_w):
                gu_i4 = wl[0][ci]
                gu_sc = sl[0][ci]
                eb = int(gu_i4.shape[0])
                w_ref = (
                    gu_i4.astype(jnp.float32).reshape(eb, n_g_gu, g_w4, n_gu)
                    * gu_sc[:, :n_g_gu, None, :].astype(jnp.float32)
                ).reshape(eb, k_dim, n_gu)
                w_q = dequant_w3_bank_unrotated_f32_jax(u8b[0], scb[0], k_dim=k_dim)
                h_m, g_m, w_s = accumulate_shard_local_mid_grams_jax(
                    xq, xr, c_ids, c_w, w_ref, w_q,
                    situ_beta=float(weights.situ_beta),
                    situ_linear_beta=float(weights.situ_linear_beta),
                    max_rows_per_expert=cap_rows,
                )
                return (h_m * w_s)[None, ...], (g_m * w_s)[None, ...], w_s[None]

            return jax.shard_map(
                _chip,
                mesh=mesh,
                in_specs=(P("tp"), P("tp"), P(), P("tp"), P("tp"), P(), P(), P(), P()),
                out_specs=(P("tp"), P("tp"), P("tp")),
                check_vma=False,
            )(w_l_4d, s_l_4d, cids, gu_u8_b, gu_sc_b, xq_f, xr_f, cold_ids_b, cold_w_b)

        mid_gram_fn_cache[key] = _fn
        return _fn

    @jax.jit
    def _transcode_gu_batch_to_odd4_tp4(gu_u8_d):
        def _chip(u8b):
            return pack_w3_odd4_k256_jax(unpack_w3_bitplane_i8(u8b[0]))[None, ...]

        return jax.shard_map(
            _chip, mesh=mesh, in_specs=P("tp"), out_specs=P("tp"), check_vma=False
        )(gu_u8_d)

    @jax.jit
    def _quant_dn_batch_cptq_tp4(w_dn_l, s_dn_l, cids, c_mid_sh, schur_mid_sh):
        def _chip(wdl, sdl, ci, cm, sm):
            dn_i4 = wdl[0][ci]
            dn_sc = sdl[0][ci]
            eb = int(dn_i4.shape[0])
            w_dn_ref = (
                dn_i4.astype(jnp.float32).reshape(eb, n_g_dn, g_w4, d_dim)
                * dn_sc[:, :n_g_dn, None, :].astype(jnp.float32)
            ).reshape(eb, i_loc, d_dim)
            dn_u8, dn_sc_out = apply_cptq_and_quantize_w3_bank_jax(w_dn_ref, c_repair=cm[0], schur_mats=sm[0])
            dn_packed = pack_w3_odd4_n512_jax(unpack_w3_bitplane_i8(dn_u8)) if use_odd4 else dn_u8
            return dn_packed[None, ...], dn_sc_out[None, ...]

        return jax.shard_map(
            _chip,
            mesh=mesh,
            in_specs=(P("tp"), P("tp"), P(), P("tp"), P("tp")),
            out_specs=(P("tp"), P("tp")),
            check_vma=False,
        )(w_dn_l, s_dn_l, cids, c_mid_sh, schur_mid_sh)

    sc_np_dtype = np.asarray(moe.w_gu_sc.addressable_shards[0].data[0, 0, 0, :1, :1]).dtype

    # Stage boundary W4 banks (4 layers)
    b_gu_i4_pk = [np.empty((n_bnd, num_experts, k_dim, n_gu // 2), dtype=np.uint8) for _ in range(num_chips)]
    b_gu_sc_h = [np.empty((n_bnd, num_experts, gu_sc_w4_rows, n_gu), dtype=sc_np_dtype) for _ in range(num_chips)]
    b_dn_i4_pk = [np.empty((n_bnd, num_experts, i_loc, d_dim // 2), dtype=np.uint8) for _ in range(num_chips)]
    b_dn_sc_h = [np.empty((n_bnd, num_experts, dn_sc_w4_rows, d_dim), dtype=sc_np_dtype) for _ in range(num_chips)]
    for i_b, l in enumerate(b_layers):
        li_d = jax.device_put(jnp.int32(l), sh_rep)
        wgl, sgl = _slice_layer_tp4(moe.w_gu_i4, moe.w_gu_sc, li_d)
        pg, sg = _pack_layer_tp4(wgl, sgl)
        wgl.delete(); sgl.delete()
        pgh, sgh = _pull_sharded(pg), _pull_sharded(sg)
        wdl, sdl = _slice_layer_tp4(moe.w_dn_i4, moe.w_dn_sc, li_d)
        pd, sd = _pack_layer_tp4(wdl, sdl)
        wdl.delete(); sdl.delete()
        pdh, sdh = _pull_sharded(pd), _pull_sharded(sd)
        for c in range(num_chips):
            b_gu_i4_pk[c][i_b], b_gu_sc_h[c][i_b] = pgh[c], sgh[c]
            b_dn_i4_pk[c][i_b], b_dn_sc_h[c][i_b] = pdh[c], sdh[c]

    # Compact host staging for finished middle layers
    hot_gu_i4_pk = [np.empty((n_mid, e_hot, k_dim, n_gu // 2), dtype=np.uint8) for _ in range(num_chips)]
    hot_gu_sc_h = [np.empty((n_mid, e_hot, gu_sc_w4_rows, n_gu), dtype=sc_np_dtype) for _ in range(num_chips)]
    if use_odd4:
        cold_gu_h = [np.empty((n_mid, e_cold, k_dim * 3 // 32, n_gu), dtype=np.uint32) for _ in range(num_chips)]
        cold_dn_h = [np.empty((n_mid, e_cold, i_loc // 8, d_dim * 3 // 4), dtype=np.uint32) for _ in range(num_chips)]
    else:
        cold_gu_h = [np.empty((n_mid, e_cold, 3 * k_dim // 8, n_gu), dtype=np.uint8) for _ in range(num_chips)]
        cold_dn_h = [np.empty((n_mid, e_cold, 3 * i_loc // 8, d_dim), dtype=np.uint8) for _ in range(num_chips)]
    cold_gu_sc_h = [np.empty((n_mid, e_cold, gu_sc_w3_rows, n_gu), dtype=sc_np_dtype) for _ in range(num_chips)]
    hot_dn_i4_pk = [np.empty((n_mid, e_hot, i_loc, d_dim // 2), dtype=np.uint8) for _ in range(num_chips)]
    hot_dn_sc_h = [np.empty((n_mid, e_hot, dn_sc_w4_rows, d_dim), dtype=sc_np_dtype) for _ in range(num_chips)]
    cold_dn_sc_h = [np.empty((n_mid, e_cold, dn_sc_w3_rows, d_dim), dtype=sc_np_dtype) for _ in range(num_chips)]

    h_in_archive: dict[int, np.ndarray] = {}
    g_in_archive: dict[int, np.ndarray] = {}
    h_mid_archive: dict[tuple[int, int], np.ndarray] = {}
    g_mid_archive: dict[tuple[int, int], np.ndarray] = {}
    layer_diags: list[dict[str, Any]] = []

    swa_rw_0 = np.asarray(weights.swa.router_w.addressable_shards[0].data[0])
    swa_rb_0 = np.asarray(weights.swa.router_bias.addressable_shards[0].data[0])
    swa_rsc_0 = (
        np.asarray(weights.swa.router_w_sc.addressable_shards[0].data[0])
        if getattr(weights.swa, "router_w_sc", None) is not None
        else None
    )
    glob_rw_0 = np.asarray(weights.glob.router_w.addressable_shards[0].data[0])
    glob_rb_0 = np.asarray(weights.glob.router_bias.addressable_shards[0].data[0])
    glob_rsc_0 = (
        np.asarray(weights.glob.router_w_sc.addressable_shards[0].data[0])
        if getattr(weights.glob, "router_w_sc", None) is not None
        else None
    )

    for m_i, l in enumerate(m_layers):
        t_l = time.perf_counter()
        xr_np = x_ref_by_layer[l].astype(np.float32)
        xq_np = x_q_by_layer[l].astype(np.float32) if x_q_by_layer is not None else xr_np

        # Measure real input activation drift between Pass-1 candidate and baseline teacher
        xr_norm = float(np.linalg.norm(xr_np))
        xq_norm = float(np.linalg.norm(xq_np))
        in_cos = float(np.sum(xq_np * xr_np) / max(xr_norm * xq_norm, 1e-12)) if xr_norm > 1e-12 else 1.0
        in_rel_l2 = float(np.linalg.norm(xq_np - xr_np) / max(xr_norm, 1e-12)) if xr_norm > 1e-12 else 0.0

        with jax.default_device(devs[0]):
            xq_d0 = jax.device_put(jnp.asarray(xq_np, dtype=jnp.float32), devs[0])
            xr_d0 = jax.device_put(jnp.asarray(xr_np, dtype=jnp.float32), devs[0])
            h_in_j, g_in_j = _gram_pair_dev0(xq_d0, xr_d0)
            h_in_np = np.asarray(h_in_j, dtype=np.float64)
            g_in_np = np.asarray(g_in_j, dtype=np.float64)
            h_in_j.delete(); g_in_j.delete()

            # Compute exact native INT8/BF16 router top-8 IDs & weights matching serving (`engine.py`)
            blk_i, sub_i = divmod(l, 6)
            if sub_i < 5:
                si = blk_i * 5 + sub_i
                rw_l = jnp.asarray(swa_rw_0[si])
                rb_l = jnp.asarray(swa_rb_0[si])
                rsc_l = jnp.asarray(swa_rsc_0[si]) if swa_rsc_0 is not None else None
            else:
                rw_l = jnp.asarray(glob_rw_0[blk_i])
                rb_l = jnp.asarray(glob_rb_0[blk_i])
                rsc_l = jnp.asarray(glob_rsc_0[blk_i]) if glob_rsc_0 is not None else None
            topk_ids_orig, topk_w_orig = compute_native_router_topk_jax(
                xq_d0.astype(jnp.bfloat16), rw_l, rb_l, rsc_l, route_scale=float(weights.route_scale)
            )
            topk_ids_np = np.asarray(topk_ids_orig, dtype=np.int32)
            topk_w_np = np.asarray(topk_w_orig, dtype=np.float32)
            xq_d0.delete(); xr_d0.delete()

        inv_perm = np.empty((num_experts,), dtype=np.int32)
        inv_perm[perms[l]] = np.arange(num_experts, dtype=np.int32)
        perm_ids = inv_perm[topk_ids_np]
        cold_ids_full = np.where(perm_ids >= e_hot, perm_ids - e_hot, -1).astype(np.int32)
        cold_w_full = np.where(perm_ids >= e_hot, topk_w_np, 0.0).astype(np.float32)

        h_in_archive[l] = h_in_np.astype(np.float32)
        g_in_archive[l] = g_in_np.astype(np.float32)

        c_in_op = compute_cptq_repair_operator_np(
            h_in_np,
            g_in_np if is_pass2_replay else None,
            gptq_damp_ratio=gptq_damp_ratio,
            repair_damp_ratio=repair_damp_ratio,
            alpha=cptq_alpha,
            max_rel_delta=max_rel_delta,
        )

        li_d = jax.device_put(jnp.int32(l), sh_rep)
        w_gu_l, s_gu_l = _slice_layer_tp4(moe.w_gu_i4, moe.w_gu_sc, li_d)
        w_dn_l, s_dn_l = _slice_layer_tp4(moe.w_dn_i4, moe.w_dn_sc, li_d)

        hot_ids_d = jax.device_put(jnp.asarray(perms[l][:e_hot], dtype=jnp.int32), sh_rep)
        hg_pk, hg_sc = _extract_hot_pack_tp4(w_gu_l, s_gu_l, hot_ids_d)
        hd_pk, hd_sc = _extract_hot_pack_tp4(w_dn_l, s_dn_l, hot_ids_d)
        hg_pk_h, hg_sc_h = _pull_sharded(hg_pk), _pull_sharded(hg_sc)
        hd_pk_h, hd_sc_h = _pull_sharded(hd_pk), _pull_sharded(hd_sc)
        for c in range(num_chips):
            hot_gu_i4_pk[c][m_i], hot_gu_sc_h[c][m_i] = hg_pk_h[c], hg_sc_h[c]
            hot_dn_i4_pk[c][m_i], hot_dn_sc_h[c][m_i] = hd_pk_h[c], hd_sc_h[c]
        hot_ids_d.delete()

        xq_rep = jax.device_put(jnp.asarray(xq_np, dtype=jnp.float32), sh_rep)
        xr_rep = jax.device_put(jnp.asarray(xr_np, dtype=jnp.float32), sh_rep)
        c_in_rep = jax.device_put(jnp.asarray(c_in_op.c_repair, dtype=jnp.float32), sh_rep)
        schur_in_rep = jax.device_put(jnp.asarray(c_in_op.schur_mats, dtype=jnp.float32), sh_rep)

        cold_ids = perms[l][e_hot:]
        h_mid_sum = [np.zeros((i_loc, i_loc), dtype=np.float64) for _ in range(num_chips)]
        g_mid_sum = [np.zeros((i_loc, i_loc), dtype=np.float64) for _ in range(num_chips)]
        w_mid_sum = [0.0 for _ in range(num_chips)]

        for eb0 in range(0, e_cold, e_batch):
            eb1 = min(e_cold, eb0 + e_batch)
            cids_d = jax.device_put(jnp.asarray(cold_ids[eb0:eb1], dtype=jnp.int32), sh_rep)
            c_u8_d, c_sc_d = _quant_gu_batch_cptq_tp4(w_gu_l, s_gu_l, cids_d, c_in_rep, schur_in_rep)

            in_b = (cold_ids_full >= eb0) & (cold_ids_full < eb1)
            b_ids_np = np.where(in_b, cold_ids_full - eb0, -1).astype(np.int32)
            b_w_np = np.where(in_b, cold_w_full, 0.0).astype(np.float32)

            # Exact max routed token count for any expert in this batch -> zero dropped rows, ~12-20x speedup!
            active_e_ids = b_ids_np[b_ids_np >= 0]
            if active_e_ids.size > 0:
                max_routed = int(np.max(np.bincount(active_e_ids, minlength=eb1 - eb0)))
                cap_rows = min(n_cal, max(128, ((max_routed + 255) // 256) * 256))
                b_ids_d = jax.device_put(jnp.asarray(b_ids_np, dtype=jnp.int32), sh_rep)
                b_w_d = jax.device_put(jnp.asarray(b_w_np, dtype=jnp.float32), sh_rep)
                hm_d, gm_d, ws_d = _get_mid_gram_fn(cap_rows)(
                    w_gu_l, s_gu_l, cids_d, c_u8_d, c_sc_d, xq_rep, xr_rep, b_ids_d, b_w_d
                )
                hm_h, gm_h, ws_h = _pull_sharded(hm_d), _pull_sharded(gm_d), _pull_sharded(ws_d)
                for c in range(num_chips):
                    h_mid_sum[c] += hm_h[c].astype(np.float64)
                    g_mid_sum[c] += gm_h[c].astype(np.float64)
                    w_mid_sum[c] += float(ws_h[c])
                b_ids_d.delete(); b_w_d.delete()

            # Immediately pull quantized `w_gu` to host and free device batch (never retain all 5 batches on TPU!)
            if use_odd4:
                c_u32_d = _transcode_gu_batch_to_odd4_tp4(c_u8_d)
                c_u8_d.delete()
                gu_w_h, gu_sc_h = _pull_sharded(c_u32_d), _pull_sharded(c_sc_d)
            else:
                gu_w_h, gu_sc_h = _pull_sharded(c_u8_d), _pull_sharded(c_sc_d)
            for c in range(num_chips):
                cold_gu_h[c][m_i, eb0:eb1] = gu_w_h[c]
                cold_gu_sc_h[c][m_i, eb0:eb1] = gu_sc_h[c]
            cids_d.delete()

        c_in_rep.delete(); schur_in_rep.delete()
        xq_rep.delete(); xr_rep.delete()
        w_gu_l.delete(); s_gu_l.delete()

        # Solve 4 INDEPENDENT shard-local `(576, 576)` CPTQ operators for `w_dn`!
        c_mid_list: list[np.ndarray] = []
        schur_mid_list: list[np.ndarray] = []
        dn_deltas: list[float] = []
        for c in range(num_chips):
            if w_mid_sum[c] > 0.0:
                hm_c = h_mid_sum[c] / w_mid_sum[c]
                gm_c = g_mid_sum[c] / w_mid_sum[c]
                h_mid_archive[(l, c)] = hm_c.astype(np.float32)
                g_mid_archive[(l, c)] = gm_c.astype(np.float32)
                op_c = compute_cptq_repair_operator_np(
                    hm_c,
                    gm_c,
                    gptq_damp_ratio=gptq_damp_ratio,
                    repair_damp_ratio=repair_damp_ratio,
                    alpha=cptq_alpha,
                    max_rel_delta=max_rel_delta,
                )
                c_mid_list.append(op_c.c_repair)
                schur_mid_list.append(op_c.schur_mats)
                dn_deltas.append(op_c.rel_delta_frob)
            else:
                c_mid_list.append(np.eye(i_loc, dtype=np.float32))
                schur_mid_list.append(np.zeros((i_loc // 64, i_loc, 64), dtype=np.float32))
                dn_deltas.append(0.0)

        c_mid_sh = _upload_sharded(c_mid_list, jnp.float32)
        schur_mid_sh = _upload_sharded(schur_mid_list, jnp.float32)

        for eb0 in range(0, e_cold, e_batch):
            eb1 = min(e_cold, eb0 + e_batch)
            cids_d = jax.device_put(jnp.asarray(cold_ids[eb0:eb1], dtype=jnp.int32), sh_rep)
            dn_w_d, dn_sc_d = _quant_dn_batch_cptq_tp4(w_dn_l, s_dn_l, cids_d, c_mid_sh, schur_mid_sh)
            dn_w_h, dn_sc_h = _pull_sharded(dn_w_d), _pull_sharded(dn_sc_d)
            for c in range(num_chips):
                cold_dn_h[c][m_i, eb0:eb1] = dn_w_h[c]
                cold_dn_sc_h[c][m_i, eb0:eb1] = dn_sc_h[c]
            cids_d.delete()

        c_mid_sh.delete(); schur_mid_sh.delete()
        w_dn_l.delete(); s_dn_l.delete()

        diag_l = {
            "layer": int(l),
            "hot_cov": round(float(hot_coverages[m_i]), 4),
            "measured_in_cos": round(in_cos, 6),
            "measured_in_rel_l2": round(in_rel_l2, 6),
            "gu_c_delta": round(float(c_in_op.rel_delta_frob), 5),
            "dn_c_delta_mean": round(float(np.mean(dn_deltas)), 5),
            "elapsed_s": round(time.perf_counter() - t_l, 2),
        }
        layer_diags.append(diag_l)
        if (m_i + 1) % 4 == 0 or (m_i + 1) == n_mid:
            print(
                f"[{pass_tag}] Layer {l:2d} ({m_i + 1:2d}/{n_mid}): "
                f"in_cos={in_cos:.5f}, in_rel_l2={in_rel_l2:.5f}, "
                f"gu_dC={c_in_op.rel_delta_frob:.4f}, dn_dC={np.mean(dn_deltas):.4f}, {diag_l['elapsed_s']:.2f}s",
                flush=True,
            )

    mem_before_free = sample_memory_snapshot(devs)
    # Free old 71.5 GiB/chip W4 MoE banks BEFORE uploading compact 62.6 GiB/chip Mixed W3/W4 banks!
    for arr in (moe.w_gu_i4, moe.w_gu_sc, moe.w_dn_i4, moe.w_dn_sc):
        arr.delete()
    del moe
    gc.collect()

    hot_gu_i4_dev = _upload_i4_from_packed(hot_gu_i4_pk); del hot_gu_i4_pk
    b_gu_i4_dev = _upload_i4_from_packed(b_gu_i4_pk); del b_gu_i4_pk
    cold_gu_dev = _upload_sharded(cold_gu_h, jnp.uint32 if use_odd4 else jnp.uint8); del cold_gu_h
    b_gu_sc_dev = _upload_sharded(b_gu_sc_h, jnp.bfloat16); del b_gu_sc_h
    hot_gu_sc_dev = _upload_sharded(hot_gu_sc_h, jnp.bfloat16); del hot_gu_sc_h
    cold_gu_sc_dev = _upload_sharded(cold_gu_sc_h, jnp.bfloat16); del cold_gu_sc_h

    hot_dn_i4_dev = _upload_i4_from_packed(hot_dn_i4_pk); del hot_dn_i4_pk
    b_dn_i4_dev = _upload_i4_from_packed(b_dn_i4_pk); del b_dn_i4_pk
    cold_dn_dev = _upload_sharded(cold_dn_h, jnp.uint32 if use_odd4 else jnp.uint8); del cold_dn_h
    b_dn_sc_dev = _upload_sharded(b_dn_sc_h, jnp.bfloat16); del b_dn_sc_h
    hot_dn_sc_dev = _upload_sharded(hot_dn_sc_h, jnp.bfloat16); del hot_dn_sc_h
    cold_dn_sc_dev = _upload_sharded(cold_dn_sc_h, jnp.bfloat16); del cold_dn_sc_h
    gc.collect()
    mem_after_upload = sample_memory_snapshot(devs)

    w3_cold_dev: Any = (
        W3A8TP4Odd4ColdExpertWeights(cold_gu_dev, cold_gu_sc_dev, cold_dn_dev, cold_dn_sc_dev)
        if use_odd4
        else W3A8TP4ColdExpertWeights(cold_gu_dev, cold_gu_sc_dev, cold_dn_dev, cold_dn_sc_dev)
    )
    mixed_moe = MixedW3W4TP4ExpertWeights(
        w4_boundary=W4A8TP4ExpertWeights(b_gu_i4_dev, b_gu_sc_dev, b_dn_i4_dev, b_dn_sc_dev),
        w4_hot=W4A8TP4ExpertWeights(hot_gu_i4_dev, hot_gu_sc_dev, hot_dn_i4_dev, hot_dn_sc_dev),
        w3_cold=w3_cold_dev,
        layer_is_boundary=_upload_sharded([layer_is_boundary] * num_chips, jnp.bool_),
        layer_bank_idx=_upload_sharded([layer_bank_idx] * num_chips, jnp.int32),
    )

    perm_sha = canonical_mixed_perm_sha256(perms)
    permuted = permute_inkling2_routers_v3(weights, perms, sharding=sh_tp)
    out_weights = permuted._replace(moe=mixed_moe, expert_permutation_sha256=perm_sha)

    summary = {
        "pass": pass_tag,
        "w3_format": "odd4_u32" if use_odd4 else "bitplane_u8",
        "down_gram_mode": "student_routed_fp32_approx",
        "e_hot": int(e_hot),
        "boundary_layers": b_layers,
        "n_cal_tokens": n_cal,
        "mean_hot_route_coverage": float(np.mean(hot_coverages)),
        "mean_input_cosine_pre_repair": float(np.mean([d["measured_in_cos"] for d in layer_diags])),
        "min_input_cosine_pre_repair": float(np.min([d["measured_in_cos"] for d in layer_diags])),
        "expert_permutation_sha256": perm_sha,
        "convert_elapsed_s": round(time.perf_counter() - t0, 1),
        "memory_before_free": mem_before_free,
        "memory_after_upload": mem_after_upload,
        "layer_diags": layer_diags,
    }
    if out_calib_archive is not None:
        meta = dict(calib_metadata or {})
        meta.update({k: v for k, v in summary.items() if k != "layer_diags"})
        save_cptq_calib_archive(
            out_calib_archive,
            routing_counts=routing_counts,
            h_in_by_layer=h_in_archive,
            g_in_by_layer=g_in_archive,
            h_mid_by_layer_chip=h_mid_archive,
            g_mid_by_layer_chip=g_mid_archive,
            metadata=meta,
        )
        print(f"[{pass_tag}] Saved canonical calibration archive to {out_calib_archive}", flush=True)
    return out_weights, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="200K-400K Real-Replay Cross-Layer CPTQ Calibrator & Checkpoint Exporter.")
    ap.add_argument("--base-ckpt", type=str, required=True, help="Source sharded W4A8 checkpoint URI (GCS or local).")
    ap.add_argument("--out-ckpt", type=str, required=True, help="Destination Mixed W3/W4 sharded checkpoint URI (GCS or local).")
    ap.add_argument("--out-calib-archive", type=str, default="/tmp/cptq_calib_200k_400k.npz")
    ap.add_argument("--out-report-json", type=str, default="/tmp/cptq_200k_400k_export_report.json")
    ap.add_argument("--depths", type=str, default="204800,307200,401408", help="Comma-separated 200K-400K calibration depths.")
    ap.add_argument("--probe-tokens-per-prompt", type=int, default=4096, help="Deep tail probe tokens per prompt (total >= 12288).")
    ap.add_argument("--e-hot", type=int, default=64)
    ap.add_argument("--boundary-layers", type=str, default="0,1,46,47")
    ap.add_argument("--gptq-damp-ratio", type=float, default=0.02)
    ap.add_argument("--repair-damp-ratio", type=float, default=0.05)
    ap.add_argument("--cptq-alpha", type=float, default=0.85)
    ap.add_argument("--max-rel-delta", type=float, default=0.15)
    ap.add_argument("--skip-replay-pass", action="store_true", help="Run Pass-1 GPTQ + shard-local w_dn only (skip Pass-2 real replay).")
    ap.add_argument("--w3-format", type=str, default="odd4_u32", choices=("odd4_u32", "bitplane_u8"), help="Cold W3 weight packing format (default: odd4_u32).")
    args = ap.parse_args(argv)

    from models.inkling2_small.serving.prefill_ici import ensure_v5p_libtpu_flags
    ensure_v5p_libtpu_flags()

    from tokenizers import Tokenizer
    import jax

    from models.inkling2_small.loader.sharded_checkpoint import (
        MANIFEST_FILENAME,
        _read_small_object,
        load_sharded_checkpoint,
        read_checkpoint_mmproj_spec,
        save_sharded_checkpoint,
    )
    from models.inkling2_small.serving.engine import LiveTPUv3Engine
    from scripts.bench_real_world_k8v4_w3w4_tpu import _shutdown_engine_release_hbm

    t_all = time.perf_counter()
    devs = list(jax.devices())
    tok_tmp_dir = Path(tempfile.mkdtemp(prefix="torad_cptq_tok_"))
    tok_local = tok_tmp_dir / "base_tokenizer.json"
    base_manifest_bytes = _read_small_object(args.base_ckpt, MANIFEST_FILENAME)
    base_manifest_sha256 = hashlib.sha256(base_manifest_bytes).hexdigest()
    weights_w4, dspark_w, tok_path, load_rep = load_sharded_checkpoint(
        args.base_ckpt, load_dspark=True, tokenizer_dst=tok_local
    )
    assert tok_path is not None and tok_path.is_file(), "Source tokenizer.json missing!"
    assert dspark_w is not None, "Source DSpark weights missing!"
    base_tok_sha256 = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    tokenizer = Tokenizer.from_file(str(tok_path))
    print(
        f"[cptq_200k_400k] Loaded base W4A8 checkpoint in {load_rep.elapsed_seconds:.1f}s "
        f"(manifest_sha={base_manifest_sha256[:16]}, tok_sha={base_tok_sha256[:16]})",
        flush=True,
    )

    depths = [int(x) for x in args.depths.split(",") if x.strip()]
    prompts = build_deep_context_calibration_prompts(tokenizer, depths=depths)
    max_len = max(len(p) for _, p in prompts)
    max_ctx = ((max_len + 2048) // 1024) * 1024
    need_pages = (max_ctx // 1024) + 16
    b_layers = tuple(int(x) for x in args.boundary_layers.split(",") if x.strip())

    # ---- PASS 0: Teacher capture on TRUE baseline `W4A8 + int8 KV` (full-prefix routing + deep X_ref) ----
    eng_teacher = LiveTPUv3Engine(
        weights_w4,
        dspark_weights=None,
        max_context=max_ctx,
        max_slots=2,
        global_kv_pages=need_pages,
        global_kv_mode="int8",
        enable_prefix_cache=False,
    )
    try:
        cap_ref = capture_deep_context_cptq_probes_tpu(
            eng_teacher,
            prompts,
            probe_tokens_per_prompt=args.probe_tokens_per_prompt,
            collect_full_prefix_routing=True,
        )
    finally:
        _shutdown_engine_release_hbm(eng_teacher)
        del eng_teacher
        gc.collect()
    mem_after_pass0 = sample_memory_snapshot(devs)

    # ---- PASS 1: Initial Mixed W3/W4 (Block-64 Hadamard+GPTQ + shard-local w_dn repair) ----
    weights_p1, p1_summary = run_cptq_quantize_from_measured_pairs_on_tpu(
        weights_w4,
        cap_ref["routing_counts"],
        cap_ref["x_by_layer"],
        x_q_by_layer=None,
        e_hot=args.e_hot,
        boundary_layers=b_layers,
        gptq_damp_ratio=args.gptq_damp_ratio,
        repair_damp_ratio=args.repair_damp_ratio,
        cptq_alpha=args.cptq_alpha,
        max_rel_delta=args.max_rel_delta,
        w3_format=args.w3_format,
        out_calib_archive=(args.out_calib_archive if args.skip_replay_pass else None),
        calib_metadata={
            "base_ckpt": args.base_ckpt,
            "base_manifest_sha256": base_manifest_sha256,
            "tokenizer_sha256": base_tok_sha256,
            "teacher_kv_mode": "int8",
            "total_routing_tokens": cap_ref["total_routing_tokens"],
            "depth_records": cap_ref["depth_records"],
        },
    )
    del weights_w4
    gc.collect()

    if args.skip_replay_pass:
        weights_final = weights_p1
        final_summary = p1_summary
        replay_meta: dict[str, Any] | None = None
    else:
        # ---- PASS 2a: TRUE real-engine candidate replay on `Mixed W3/W4 + k8v4_for KV` ----
        eng_cand = LiveTPUv3Engine(
            weights_p1,
            dspark_weights=None,
            max_context=max_ctx,
            max_slots=2,
            global_kv_pages=need_pages,
            global_kv_mode="k8v4_for",
            enable_prefix_cache=False,
        )
        try:
            cap_q = capture_deep_context_cptq_probes_tpu(
                eng_cand,
                prompts,
                probe_tokens_per_prompt=args.probe_tokens_per_prompt,
                collect_full_prefix_routing=False,
            )
        finally:
            _shutdown_engine_release_hbm(eng_cand)
            del eng_cand
        # Free ALL Pass-1 Mixed W3/W4 device arrays before reloading clean W4!
        jax.tree.map(lambda a: a.delete() if hasattr(a, "delete") else None, weights_p1)
        del weights_p1
        gc.collect()
        mem_after_pass2a = sample_memory_snapshot(devs)

        # ---- PASS 2b: Verify immutable base manifest SHA and reload clean W4 for Pass-2 CPTQ ----
        reload_manifest_sha = hashlib.sha256(_read_small_object(args.base_ckpt, MANIFEST_FILENAME)).hexdigest()
        if reload_manifest_sha != base_manifest_sha256:
            raise RuntimeError(
                f"Base checkpoint manifest mutated between Pass 0 ({base_manifest_sha256[:16]}) "
                f"and Pass 2b ({reload_manifest_sha[:16]}); refusing mismatched reload."
            )
        weights_w4_clean, _, _, load_rep2 = load_sharded_checkpoint(
            args.base_ckpt, load_dspark=False, tokenizer_dst=None
        )
        print(f"[cptq_200k_400k] Reloaded clean base W4 in {load_rep2.elapsed_seconds:.1f}s for Pass-2 CPTQ", flush=True)
        weights_final, final_summary = run_cptq_quantize_from_measured_pairs_on_tpu(
            weights_w4_clean,
            cap_ref["routing_counts"],
            cap_ref["x_by_layer"],
            x_q_by_layer=cap_q["x_by_layer"],
            e_hot=args.e_hot,
            boundary_layers=b_layers,
            gptq_damp_ratio=args.gptq_damp_ratio,
            repair_damp_ratio=args.repair_damp_ratio,
            cptq_alpha=args.cptq_alpha,
            max_rel_delta=args.max_rel_delta,
            w3_format=args.w3_format,
            out_calib_archive=args.out_calib_archive,
            calib_metadata={
                "base_ckpt": args.base_ckpt,
                "base_manifest_sha256": base_manifest_sha256,
                "tokenizer_sha256": base_tok_sha256,
                "teacher_kv_mode": "int8",
                "candidate_replay_kv_mode": "k8v4_for",
                "total_routing_tokens": cap_ref["total_routing_tokens"],
                "depth_records": cap_ref["depth_records"],
                "replay_depth_records": cap_q["depth_records"],
            },
        )
        del weights_w4_clean, cap_q
        gc.collect()
        replay_meta = {
            "pass1_summary": {k: v for k, v in p1_summary.items() if k != "layer_diags"},
            "memory_after_pass2a": mem_after_pass2a,
        }

    del cap_ref
    gc.collect()

    # Preserve any bundled vision projector (e.g. stock non-abliterated mmproj) from base-ckpt
    bundled_mmproj_local: Path | None = None
    bundled_mmproj_src: str | None = None
    base_mm_src, base_mm_sha = read_checkpoint_mmproj_spec(args.base_ckpt)
    if base_mm_src is not None:
        from models.inkling2_small.loader.mmproj_loader import resolve_or_download_mmproj_gguf

        bundled_mmproj_local = resolve_or_download_mmproj_gguf(
            base_mm_src,
            cache_dir=tok_tmp_dir,
            expected_sha256=base_mm_sha,
        )
        bundled_mmproj_src = base_mm_src

    # Export production sharded checkpoint WITH DSpark, tokenizer.json, mmproj & canonical expert_permutation_sha256!
    save_rep = save_sharded_checkpoint(
        weights_final,
        args.out_ckpt,
        dspark_weights=dspark_w,
        tokenizer_path=tok_path,
        mmproj_path=bundled_mmproj_local,
        source_main=args.base_ckpt,
        source_mmproj=bundled_mmproj_src,
        expert_permutation_sha256=final_summary["expert_permutation_sha256"],
    )
    mem_final = sample_memory_snapshot(devs)
    report = {
        "base_ckpt": args.base_ckpt,
        "out_ckpt": args.out_ckpt,
        "out_calib_archive": args.out_calib_archive,
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
        "memory_after_pass0": mem_after_pass0,
        "memory_final": mem_final,
        "replay": replay_meta,
        "conversion": final_summary,
        "save_report": {
            "total_bytes": int(save_rep.total_bytes),
            "elapsed_seconds": round(float(save_rep.elapsed_seconds), 1),
            "expert_permutation_sha256": str(save_rep.expert_permutation_sha256),
        },
    }
    Path(args.out_report_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[cptq_200k_400k] EXPORT COMPLETE -> {args.out_ckpt} "
        f"({save_rep.total_bytes / 1e9:.2f} GB in {save_rep.elapsed_seconds:.1f}s, "
        f"peak_host_rss={mem_final['host_peak_rss_gib']:.1f} GiB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
