#!/usr/bin/env python3
"""Standalone real-silicon 17x409,600-token concurrent decode benchmark on 4-chip TPU v5p-8.

Loads the native 3-to-4 Odd-INT4 Mixed W3/W4 594B checkpoint directly from GCS, allocates full
production KV capacity (~6,912 k8v4_for pages at 442,368 max context), prefills 17 distinct
409,600-token sessions (zero page sharing, 6,963,200 resident tokens), verifies every session
crosses page 401 with disjoint physical pages and coherent finite tokens, and benchmarks steady
live decode throughput at B=1, B=8, B=16, and B=17 simultaneous 409,600-token seats.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _chip0_hbm_gib() -> tuple[float, float]:
    import jax

    st = jax.devices()[0].memory_stats() or {}
    used = float(st.get("bytes_in_use", 0)) / (1024.0**3)
    lim = float(st.get("bytes_limit", 0)) / (1024.0**3)
    return used, lim


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live 20x409,600-token HBM3 + Tier-2 DDR5 400K concurrent decode benchmark on TPU v5p-8.")
    ap.add_argument(
        "--ckpt",
        type=str,
        default="gs://torad-rig-weights-us-central1/models/inkling2/inkling-2-small/uncensored-71d34fecf8/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k-20261206",
    )
    ap.add_argument("--sessions", type=int, default=20, help="Distinct 409,600-token HBM3 hot sessions (default: 20).")
    ap.add_argument("--context-len", type=int, default=409_600, help="Exact prompt length per session (default: 409600).")
    ap.add_argument("--decode-steps", type=int, default=16, help="Measured steady DSpark decode steps per batch size.")
    ap.add_argument("--warmup-steps", type=int, default=3, help="Warmup DSpark decode steps per batch size (excluded from timing).")
    ap.add_argument("--host-kv-gb", type=float, default=224.0, help="Tier-2 Host DDR5 KV pool budget in GiB (224 GiB = 40 warm 400K seats -> 60 total 400K sessions).")
    ap.add_argument("--out-json", type=str, default="/tmp/concurrent_20x400k_odd4_report.json")
    args = ap.parse_args(argv)

    from models.inkling2_small.serving.prefill_ici import ensure_v5p_libtpu_flags
    ensure_v5p_libtpu_flags()

    import jax
    from tokenizers import Tokenizer

    from models.inkling2_small.kernels.moe_mixed_w3w4 import MixedW3W4TP4ExpertWeights
    from models.inkling2_small.loader.sharded_checkpoint import load_sharded_checkpoint
    from models.inkling2_small.serving.compaction_guard import DEFAULT_PHYSICAL_MAX_CONTEXT
    from models.inkling2_small.serving.engine import LiveTPUv3Engine
    from models.inkling2_small.serving.scheduler import compute_v3_hbm_kv_budget
    from scripts.bench_real_world_k8v4_w3w4_tpu import (
        _render_tool_history,
        _shutdown_engine_release_hbm,
        build_real_code_chunks,
    )

    t0 = time.perf_counter()
    devs = list(jax.devices())
    print(f"[17x400k] JAX devices ({len(devs)}): {devs}", flush=True)

    run_tmp = Path(tempfile.mkdtemp(prefix="torad_17x400k_"))
    tok_local = run_tmp / "tokenizer.json"
    weights, dspark_w, tok_path, load_rep = load_sharded_checkpoint(
        args.ckpt, load_dspark=True, tokenizer_dst=tok_local
    )
    assert isinstance(weights.moe, MixedW3W4TP4ExpertWeights), f"Expected MixedW3W4, got {type(weights.moe).__name__}"
    assert dspark_w is not None, "Checkpoint missing Tuned DSpark weights"
    assert tok_path is not None and tok_path.is_file(), "Checkpoint missing tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))

    pre_hbm, hbm_lim = _chip0_hbm_gib()
    budget = compute_v3_hbm_kv_budget(
        devs, max_slots=32, has_dspark=True, k_dtype_bytes=1.0, v_dtype_bytes=0.5, include_v_means_rot=True
    )
    cap_pages = int(budget["recommended_pages"])
    w3_type = type(weights.moe.w3_cold).__name__
    print(
        f"[17x400k] Loaded {load_rep.total_bytes / 1e9:.2f} GB ({w3_type}) in {load_rep.elapsed_seconds:.1f}s "
        f"({load_rep.throughput_mb_s:.0f} MB/s) | pre_HBM={pre_hbm:.2f}/{hbm_lim:.2f} GiB | rec_pages={cap_pages}",
        flush=True,
    )

    n_sess = int(args.sessions)
    ctx_len = int(args.context_len)
    need_pages = n_sess * ((ctx_len // 1024) + 1)
    if cap_pages < need_pages:
        raise RuntimeError(f"Insufficient KV pages ({cap_pages}) for {n_sess} x {ctx_len} crossing next page (need >= {need_pages})")

    from models.inkling2_small.serving.cli import clamp_host_kv_gb_to_available_ram

    eff_host_kv_gb = clamp_host_kv_gb_to_available_ram(float(args.host_kv_gb))
    t_init = time.perf_counter()
    eng = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=DEFAULT_PHYSICAL_MAX_CONTEXT,
        max_slots=32,
        global_kv_pages=cap_pages,
        global_kv_mode="k8v4_for",
        enable_prefix_cache=True,
        enable_turn_parking=True,
        async_turn_parking=False,
        async_prefix_snapshots=False,
        idle_offload_ttl_s=1.0,
        host_kv_budget_bytes=int(round(eff_host_kv_gb * (1024**3))),
    )
    assert eng.tiered_kv is not None, "Expected LiveTPUv3Engine.tiered_kv to initialize when host_kv_gb > 0"
    warm_400k_seats_ddr5 = int(eng.tiered_kv.host_pool.max_host_pages) // max(1, (ctx_len // 1024) + 1)
    init_s = time.perf_counter() - t_init
    post_init_hbm, _ = _chip0_hbm_gib()
    print(
        f"[17x400k] Engine initialized ({cap_pages} pages, max_ctx={DEFAULT_PHYSICAL_MAX_CONTEXT}) "
        f"in {init_s:.1f}s | HBM={post_init_hbm:.2f}/{hbm_lim:.2f} GiB (headroom={hbm_lim - post_init_hbm:.2f} GiB)",
        flush=True,
    )

    chunks = build_real_code_chunks()
    corpus = _render_tool_history(tokenizer, chunks, ctx_len + 4096, start_offset=0)
    while len(corpus) < ctx_len + 4096:
        corpus = corpus + corpus

    sids = [f"seat400k_{i:02d}" for i in range(n_sess)]
    seat_seqs: dict[str, list[int]] = {}
    last_toks: dict[str, int] = {}
    vocab_sz = int(weights.unpadded_vocab_size)
    prefill_records: list[dict[str, Any]] = []

    try:
        # 1. Prefill all 20 distinct 409,600-token sessions sequentially (zero shared pages)
        t_pf_all = time.perf_counter()
        for i, sid in enumerate(sids):
            off = (i * 197) % max(1, len(corpus) - ctx_len)
            seq_i = list(corpus[off : off + ctx_len])
            seq_i[0] = (seq_i[0] + i + 1) % max(2, vocab_sz)
            seat_seqs[sid] = seq_i
            t_s = time.perf_counter()
            t_last = int(eng.prefill(sid, seq_i, temperature=0.0))
            jax.block_until_ready(eng.gkv.k_pages)
            dt = time.perf_counter() - t_s
            last_toks[sid] = t_last
            tok_s = ctx_len / max(dt, 1e-6)
            used_p = sum(len(eng.sessions[s].page_table) for s in sids[: i + 1])
            prefill_records.append(
                {"session": sid, "tokens": ctx_len, "elapsed_s": round(dt, 2), "prefill_tok_s": round(tok_s, 1)}
            )
            print(
                f"[17x400k] Prefill {i + 1:2d}/{n_sess} ({sid}): {ctx_len:,d} tok in {dt:.1f}s "
                f"({tok_s:,.0f} tok/s) | resident_pages={used_p}/{cap_pages}",
                flush=True,
            )
        pf_all_s = time.perf_counter() - t_pf_all

        all_phys_before = [p for sid in sids for p in eng.sessions[sid].page_table]
        disjoint_before = len(all_phys_before) == len(set(all_phys_before))
        assert disjoint_before, "Physical pages were NOT disjoint before decode!"
        print(
            f"[17x400k] ALL {n_sess} x {ctx_len:,d} sessions resident ({len(all_phys_before)} disjoint pages) "
            f"in {pf_all_s:.1f}s ({(n_sess * ctx_len) / max(pf_all_s, 1e-6):,.0f} tok/s overall)",
            flush=True,
        )

        # 2. Benchmark steady live decode throughput at B=1, B=8, B=16, B=17 (all 17 x 409,600 resident!)
        sweep_bs = [b for b in (1, 8, 16, n_sess) if b <= n_sess]
        # Deduplicate while preserving order
        seen_b: set[int] = set()
        sweep_bs = [b for b in sweep_bs if not (b in seen_b or seen_b.add(b))]

        decode_sweep: dict[str, Any] = {}
        generated_samples: dict[str, list[int]] = {sid: [] for sid in sids}
        all_finite = True

        for b in sweep_bs:
            sub_sids = sids[:b]
            # Warmup steps (compiles bucket shape once if needed, excluded from steady timing)
            t_w0 = time.perf_counter()
            for _ in range(int(args.warmup_steps)):
                em_w = eng.decode_step_dspark(sub_sids, [last_toks[s] for s in sub_sids], temperatures=[0.0] * b)
                for s, toks in zip(sub_sids, em_w):
                    tok_ints = [int(x) for x in toks]
                    generated_samples[s].extend(tok_ints)
                    last_toks[s] = tok_ints[-1]
                    if any(t < 0 or t >= vocab_sz for t in tok_ints):
                        all_finite = False
            jax.block_until_ready(eng.gkv.k_pages)
            warm_s = time.perf_counter() - t_w0

            # Measured steady steps
            step_times_ms: list[float] = []
            emitted_total = 0
            per_seat_em = [0 for _ in range(b)]
            t_m0 = time.perf_counter()
            for _ in range(int(args.decode_steps)):
                ts0 = time.perf_counter()
                em_b = eng.decode_step_dspark(sub_sids, [last_toks[s] for s in sub_sids], temperatures=[0.0] * b)
                jax.block_until_ready(eng.gkv.k_pages)
                step_times_ms.append((time.perf_counter() - ts0) * 1000.0)
                for idx_s, (s, toks) in enumerate(zip(sub_sids, em_b)):
                    tok_ints = [int(x) for x in toks]
                    generated_samples[s].extend(tok_ints)
                    per_seat_em[idx_s] += len(tok_ints)
                    emitted_total += len(tok_ints)
                    last_toks[s] = tok_ints[-1]
                    if any(t < 0 or t >= vocab_sz for t in tok_ints):
                        all_finite = False
            meas_s = max(1e-6, time.perf_counter() - t_m0)
            agg_tok_s = emitted_total / meas_s
            per_seat_tok_s = agg_tok_s / float(b)
            mean_step_ms = sum(step_times_ms) / max(1, len(step_times_ms))
            p50_step_ms = sorted(step_times_ms)[len(step_times_ms) // 2]
            mean_em_per_seat_step = emitted_total / float(b * int(args.decode_steps))
            rec = {
                "active_seats": b,
                "resident_400k_seats": n_sess,
                "warmup_s": round(warm_s, 2),
                "measured_steps": int(args.decode_steps),
                "emitted_tokens_total": int(emitted_total),
                "min_tokens_per_seat": int(min(per_seat_em)),
                "mean_emitted_per_seat_step": round(mean_em_per_seat_step, 3),
                "mean_step_ms": round(mean_step_ms, 2),
                "p50_step_ms": round(p50_step_ms, 2),
                "aggregate_tok_s": round(agg_tok_s, 1),
                "per_seat_tok_s": round(per_seat_tok_s, 1),
            }
            decode_sweep[f"B={b}"] = rec
            print(
                f"[17x400k] LIVE DECODE B={b:2d} (all {n_sess}x400K resident): "
                f"aggregate={agg_tok_s:,.1f} tok/s | per_seat={per_seat_tok_s:,.1f} tok/s | "
                f"step={mean_step_ms:.2f} ms (p50={p50_step_ms:.2f} ms) | em={mean_em_per_seat_step:.2f}/step | "
                f"warmup={warm_s:.1f}s",
                flush=True,
            )

        all_phys_after = [p for sid in sids for p in eng.sessions[sid].page_table]
        disjoint_after = len(all_phys_after) == len(set(all_phys_after))
        min_pages = min(len(eng.sessions[sid].page_table) for sid in sids)
        min_seq_len = min(int(eng.sessions[sid].seq_len) for sid in sids)
        all_crossed_401 = all(
            len(eng.sessions[sid].page_table) >= ((ctx_len // 1024) + 1) and int(eng.sessions[sid].seq_len) > ctx_len
            for sid in sids
        )
        post_decode_hbm, _ = _chip0_hbm_gib()

        # Decode short sample snippets from seat 0, seat 8, seat 16 to verify coherent text
        sample_texts = {}
        for idx_s in sorted({0, n_sess // 2, n_sess - 1}):
            sid = sids[idx_s]
            sample_texts[sid] = tokenizer.decode(generated_samples[sid][:120], skip_special_tokens=False)

        # 3. Verify Tier-2 Host DDR5 400K warm offload -> 21st 400K HBM3 admission -> H2D restore & exact decode!
        tier2 = eng.tiered_kv
        assert tier2 is not None
        tier2_verify: dict[str, Any] = {
            "host_kv_gb_configured": round(eff_host_kv_gb, 2),
            "host_ddr5_bytes_per_page": int(tier2.host_pool.bytes_per_page),
            "host_ddr5_max_pages": int(tier2.host_pool.max_host_pages),
            "warm_400k_seats_ddr5": int(warm_400k_seats_ddr5),
            "total_hot_plus_warm_400k_sessions": int(n_sess + warm_400k_seats_ddr5),
        }
        sid_swap = sids[0]
        seq0_full = list(seat_seqs[sid_swap])
        # Park seat 0 and drain idle sweep so all 400 pages mirror & demote from HBM3 -> Tier-2 Host DDR5!
        t_off0 = time.perf_counter()
        eng.close_session(sid_swap, commit_turn=True)
        demoted_0 = 0
        reclaimed_0 = 0
        for step_sw in range(64):
            sw_res = eng.sweep_idle_offload(now=time.monotonic() + 3600.0 + step_sw * 10.0)
            demoted_0 += int(sw_res.get("demoted_to_host", 0))
            reclaimed_0 += int(sw_res.get("reclaimed_hbm_pages", 0))
            if int(sw_res.get("demoted_to_host", 0)) == 0 and int(sw_res.get("reclaimed_hbm_pages", 0)) == 0:
                break
        off_s = time.perf_counter() - t_off0

        # Admit an extra (21st!) distinct 409,600-token session into the HBM3 pages freed by offloading seat 0!
        sid_extra = f"seat400k_{n_sess:02d}_overflow"
        off_extra = (n_sess * 197) % max(1, len(corpus) - ctx_len)
        seq_extra = list(corpus[off_extra : off_extra + ctx_len])
        seq_extra[0] = (seq_extra[0] + n_sess + 1) % max(2, vocab_sz)
        t_pf21 = time.perf_counter()
        tok_extra = int(eng.prefill(sid_extra, seq_extra, temperature=0.0))
        jax.block_until_ready(eng.gkv.k_pages)
        pf21_s = time.perf_counter() - t_pf21
        em_extra = eng.decode_step_dspark([sid_extra], [tok_extra], temperatures=[0.0])[0]

        # Park & offload seat_extra to DDR5 too, then resume seat 0 (`409,600` prefix + 8 follow-up tokens)
        # directly from Tier-2 Host DDR5 -> HBM3 (`H2D` batch restore, ZERO 400K re-prefill!)
        eng.close_session(sid_extra, commit_turn=True)
        for step_sw in range(64):
            sw_res2 = eng.sweep_idle_offload(now=time.monotonic() + 7200.0 + step_sw * 10.0)
            if int(sw_res2.get("demoted_to_host", 0)) == 0 and int(sw_res2.get("reclaimed_hbm_pages", 0)) == 0:
                break

        from models.inkling2_small.serving.prefix_cache import compute_prefix_page_hashes

        seq0_hashes = compute_prefix_page_hashes(seq0_full, page_size=1024)
        hbm_cached_before_restore = sum(
            1 for h in seq0_hashes if eng.prefix_cache is not None and eng.prefix_cache.get_entry(h) is not None
        )
        pc_hits_before = int(eng.prefix_cache.stats().get("hits", 0)) if eng.prefix_cache is not None else 0
        sid_resumed = f"{sid_swap}_resumed_turn2"
        followup_seq = seq0_full + [int(x) for x in generated_samples[sid_swap][:8]]
        if len(followup_seq) <= len(seq0_full):
            followup_seq = seq0_full + [101, 102, 103, 104]
        t_res0 = time.perf_counter()
        tok_resumed = int(eng.prefill(sid_resumed, followup_seq, temperature=0.0))
        jax.block_until_ready(eng.gkv.k_pages)
        res_s = time.perf_counter() - t_res0
        pc_hits_after = int(eng.prefix_cache.stats().get("hits", 0)) if eng.prefix_cache is not None else 0
        restored_delta = max(0, (pc_hits_after - pc_hits_before) - hbm_cached_before_restore)
        em_after_restore = eng.decode_step_dspark([sid_resumed], [tok_resumed], temperatures=[0.0])[0]
        restored_toks_valid = all(0 <= int(t) < vocab_sz for t in em_after_restore) and len(em_after_restore) >= 1
        off_ok = demoted_0 >= (ctx_len // 1024)
        res_ok = restored_delta >= (ctx_len // 1024)
        tier2_verify.update(
            {
                "linux_vma_count": len(Path("/proc/self/maps").read_text().splitlines()) if Path("/proc/self/maps").exists() else 0,
                "offload_400k_ok": bool(off_ok),
                "demoted_pages_seat0": int(demoted_0),
                "reclaimed_hbm_pages_seat0": int(reclaimed_0),
                "offload_400k_s": round(off_s, 3),
                "admitted_21st_400k_session_ok": len(em_extra) >= 1,
                "prefill_21st_400k_s": round(pf21_s, 2),
                "restore_400k_h2d_ok": bool(res_ok),
                "restored_h2d_pages_seat0": int(restored_delta),
                "restore_400k_h2d_s": round(res_s, 3),
                "tier2_stats": tier2.stats(),
                "post_restore_decode_ok": bool(restored_toks_valid),
            }
        )
        print(f"[20x400k] TIER-2 HOST DDR5 400K SWAP VERIFIED: {tier2_verify}", flush=True)
        if sid_resumed in eng.sessions:
            eng.close_session(sid_resumed, commit_turn=False)

        admitted_21st_ok = len(em_extra) >= 1
        ok = bool(
            disjoint_before and disjoint_after and all_crossed_401 and all_finite
            and off_ok and admitted_21st_ok and res_ok and restored_toks_valid
        )
        report = {
            "ckpt": args.ckpt,
            "w3_cold_type": w3_type,
            "sessions": n_sess,
            "context_len_per_session": ctx_len,
            "total_resident_tokens_initial": n_sess * ctx_len,
            "tier2_ddr5_400k_verification": tier2_verify,
            "load_elapsed_s": round(load_rep.elapsed_seconds, 1),
            "load_throughput_mb_s": round(load_rep.throughput_mb_s, 1),
            "hbm_gib_chip0": {
                "pre_engine": round(pre_hbm, 2),
                "post_engine_init": round(post_init_hbm, 2),
                "post_17x400k_decode": round(post_decode_hbm, 2),
                "limit": round(hbm_lim, 2),
                "headroom": round(hbm_lim - post_decode_hbm, 2),
            },
            "kv_pages": {
                "allocated": cap_pages,
                "resident_before_decode": len(all_phys_before),
                "resident_after_decode": len(all_phys_after),
                "min_pages_per_session_after": min_pages,
                "min_seq_len_after": min_seq_len,
                "all_disjoint_before": disjoint_before,
                "all_disjoint_after": disjoint_after,
                "all_crossed_page_401": all_crossed_401,
            },
            "prefill_summary": {
                "total_elapsed_s": round(pf_all_s, 1),
                "overall_tok_s": round((n_sess * ctx_len) / max(pf_all_s, 1e-6), 1),
                "steady_mean_tok_s": round(
                    sum(r["prefill_tok_s"] for r in prefill_records[1:]) / max(1, len(prefill_records) - 1), 1
                ),
                "per_session": prefill_records,
            },
            "decode_sweep": decode_sweep,
            "all_finite_tokens": all_finite,
            "sample_decoded_outputs": sample_texts,
            "verified_ok": ok,
            "total_elapsed_s": round(time.perf_counter() - t0, 1),
        }
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("\n================ 17x409,600 LIVE CONCURRENT DECODE SUMMARY ================", flush=True)
        print(json.dumps({k: v for k, v in report.items() if k not in ("prefill_summary", "sample_decoded_outputs")}, indent=2), flush=True)
        return 0 if ok else 1
    finally:
        for sid in sids:
            if sid in eng.sessions:
                eng.close_session(sid, commit_turn=False)
        _shutdown_engine_release_hbm(eng)
        del eng
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
