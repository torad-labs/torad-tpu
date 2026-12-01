#!/usr/bin/env python3
"""Live 4-Chip TPU v5p-8 Serving Daemon for Abliterated Inkling 2 Small + Tuned DSpark.

Streams the abliterated Inkling 2 Small Q3_K_M GGUF directly from Cloudflare R2 (`packs.torad.ai`)
into 4-chip TPU `v5p-8` HBM3 (zero GGUF disk used!) alongside the Claude-Code-tuned 5-layer
DSpark drafter, runs optional startup coherence + parity + speed verification, and serves OpenAI
(`/v1/chat/completions` JSON + SSE with native `reasoning_content`, `content`, `tool_calls`,
`reasoning_effort`) and Anthropic (`/v1/messages`) endpoints via the shared `http_app`
interleaved scheduler.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, TYPE_CHECKING

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark import CompileMeter, DEFAULT_CLIENTS, DEFAULT_LENGTHS, TokenDelivery, run_serving_matrix
from scripts.claude_code_workload import load_pair, source_pair, stdlib_chunks

if TYPE_CHECKING:
    from tokenizers import Tokenizer
    from models.inkling2_small.serving.engine import LiveTPUv3Engine


# ---------------------------------------------------------------------------
# Startup Coherence, Plain-vs-DSpark Parity, + Real-Weight Speed Benchmark
# ---------------------------------------------------------------------------
def run_startup_coherence_and_bench(
    engine: LiveTPUv3Engine,
    tokenizer: Tokenizer,
    *,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run the startup coherence, greedy parity and single-stream speed checks."""
    from models.inkling2_small.serving.chat_format import Inkling2StreamParser, render_inkling2_prompt
    from models.inkling2_small.serving.http_app import IncrementalTokenizerDecoder
    print("\n=== RUNNING REAL-WEIGHT COHERENCE, PARITY & SPEED BENCHMARK ===", flush=True)
    results: dict[str, Any] = {"prompts": [], "parity": {}, "benchmarks": {}}

    prompts = [
        ("math_reasoning", [{"role": "user", "content": "What is 37 * 43? Show brief steps and final answer."}], "low"),
        ("python_code", [{"role": "user", "content": "Write a concise Python function `quicksort(arr)` using list comprehensions."}], "none"),
    ]

    for label, msgs, effort in prompts:
        p_str = render_inkling2_prompt(msgs, reasoning_effort=effort)
        p_ids = tokenizer.encode(p_str, add_special_tokens=False).ids
        t0 = time.perf_counter()
        tok = engine.prefill(f"bench-{label}", p_ids, temperature=0.0)
        ttft_ms = (time.perf_counter() - t0) * 1e3

        dec = IncrementalTokenizerDecoder(tokenizer)
        parser = Inkling2StreamParser()
        gen_ids = [tok]
        piece, eos = dec.push(tok)
        if piece:
            parser.feed(piece)

        t_dec0 = time.perf_counter()
        steps_before = engine.dspark_steps
        acc_before = engine.dspark_accepted_total
        while not eos and not parser.stopped and len(gen_ids) < 96:
            if engine.dspark_weights is not None:
                emitted = engine.decode_step_dspark([f"bench-{label}"], [gen_ids[-1]])[0]
            else:
                emitted = engine.decode_step_plain([f"bench-{label}"], [gen_ids[-1]])
            for nt in emitted:
                gen_ids.append(nt)
                piece, eos = dec.push(nt)
                if piece:
                    d = parser.feed(piece)
                    if d.stopped:
                        break
                if eos or len(gen_ids) >= 96:
                    break
        rem_p = dec.flush()
        if rem_p:
            parser.feed(rem_p)
        parser.flush()
        t_dec = time.perf_counter() - t_dec0
        steps_used = engine.dspark_steps - steps_before
        acc_used = engine.dspark_accepted_total - acc_before
        avg_acc = (acc_used / steps_used) if steps_used > 0 else 1.0
        toks_per_s = (len(gen_ids) - 1) / max(t_dec, 1e-6)
        engine.close_session(f"bench-{label}")

        out_entry = {
            "label": label,
            "prompt_tokens": len(p_ids),
            "generated_tokens": len(gen_ids),
            "ttft_ms": round(ttft_ms, 1),
            "decode_tok_s": round(toks_per_s, 1),
            "dspark_avg_accept": round(avg_acc, 2),
            "reasoning": "".join(parser.full_reasoning)[:300],
            "content": "".join(parser.full_content)[:500],
        }
        results["prompts"].append(out_entry)
        print(
            f"[coherence:{label}] tok={len(gen_ids)} TTFT={ttft_ms:.1f}ms "
            f"speed={toks_per_s:.1f} tok/s (E[k]={avg_acc:.2f})\n"
            f"  REASONING: {out_entry['reasoning']!r}\n"
            f"  CONTENT:   {out_entry['content']!r}",
            flush=True,
        )

    # Exact greedy continuation parity: plain Q=1 vs fused DSpark Q=8 on the same prompt
    code_prompt = render_inkling2_prompt(
        [{"role": "user", "content": "Implement a complete Red-Black Tree class in Python with insert, delete, search, and in-order traversal."}],
        reasoning_effort="none",
    )
    code_ids = tokenizer.encode(code_prompt, add_special_tokens=False).ids

    tok_p = engine.prefill("spd-plain-1", code_ids, temperature=0.0)
    plain_seq = [tok_p]
    tok_p = engine.decode_step_plain(["spd-plain-1"], [tok_p])[0]  # warmup
    plain_seq.append(tok_p)
    t0 = time.perf_counter()
    for _ in range(48):
        tok_p = engine.decode_step_plain(["spd-plain-1"], [tok_p])[0]
        plain_seq.append(tok_p)
    dt_p1 = time.perf_counter() - t0
    results["benchmarks"]["b1_plain_tok_s"] = round(48.0 / dt_p1, 1)
    results["benchmarks"]["b1_plain_ms_per_step"] = round(dt_p1 * 1e3 / 48.0, 2)
    engine.close_session("spd-plain-1")

    if engine.dspark_weights is not None:
        tok_d = engine.prefill("spd-ds-1", code_ids, temperature=0.0)
        dspark_seq = [tok_d]
        em = engine.decode_step_dspark(["spd-ds-1"], [tok_d])[0]  # warmup
        dspark_seq.extend(em)
        tok_d = em[-1]
        s0, a0 = engine.dspark_steps, engine.dspark_accepted_total
        t0 = time.perf_counter()
        total_em = 0
        for _ in range(25):
            em = engine.decode_step_dspark(["spd-ds-1"], [tok_d])[0]
            dspark_seq.extend(em)
            total_em += len(em)
            tok_d = em[-1]
        dt_d1 = time.perf_counter() - t0
        ek1 = (engine.dspark_accepted_total - a0) / max(engine.dspark_steps - s0, 1)
        results["benchmarks"]["b1_dspark_tok_s"] = round(total_em / dt_d1, 1)
        results["benchmarks"]["b1_dspark_ms_per_step"] = round(dt_d1 * 1e3 / 25.0, 2)
        results["benchmarks"]["b1_dspark_avg_accept"] = round(ek1, 2)
        engine.close_session("spd-ds-1")

        n_cmp = min(len(plain_seq), len(dspark_seq))
        first_diff = next((i for i in range(n_cmp) if plain_seq[i] != dspark_seq[i]), None)
        results["parity"] = {
            "compared_tokens": n_cmp,
            "exact_match": first_diff is None,
            "first_diff_index": first_diff,
        }
        print(f"[parity] plain vs fused DSpark over {n_cmp} tokens: {results['parity']}", flush=True)

    print(f"=== BENCHMARK SUMMARY: {json.dumps(results['benchmarks'])} ===", flush=True)
    if out_json is not None:
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Live 4-Chip TPU v5p-8 Server (Abliterated Inkling 2 Small + Tuned DSpark)")
    p.add_argument("--host", default=os.environ.get("TORAD_TPU_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("TORAD_TPU_PORT", "8090")))
    p.add_argument("--model-id", default=os.environ.get("TORAD_TPU_MODEL_ID", "Inkling-2-Small-abliterated-W4A8-TPU"))
    p.add_argument("--main-url")
    p.add_argument("--dspark-url")
    p.add_argument("--tokenizer-url")
    p.add_argument(
        "--checkpoint-url",
        default=os.environ.get("TORAD_TPU_CHECKPOINT_URL"),
        help="Optional GCS/local pre-quantized 4-chip sharded checkpoint prefix (skips GGUF dequant + tpu_quant).",
    )
    p.add_argument(
        "--export-checkpoint",
        help="Optional GCS/local prefix to export post-tpu_quant 4-chip sharded weights + tokenizer + compile cache.",
    )
    p.add_argument(
        "--verify-export",
        action="store_true",
        help="After --export-checkpoint, drop GGUF weights, reload from the exported checkpoint with SHA-256 + digest parity check, and serve from it.",
    )
    p.add_argument("--max-context", type=int, default=294912)
    p.add_argument("--max-batch-size", type=int, default=32)
    p.add_argument("--global-kv-pages", type=int, default=1280)
    p.add_argument("--kv-dtype", choices=("int8", "int4", "hybrid_int4"), default="int8")
    p.add_argument("--no-dspark", action="store_true")
    p.add_argument(
        "--draft-depth",
        type=int,
        default=int(os.environ.get("TORAD_TPU_DRAFT_DEPTH", "7")),
        help="DSpark speculative draft depth K in [0..15] (0 disables spec dec; default 7 = 8-token verify).",
    )
    p.add_argument(
        "--idle-offload-ttl-seconds",
        type=float,
        default=float(os.environ.get("TORAD_TPU_IDLE_OFFLOAD_TTL_S", "1800")),
        help="Idle seconds in TPU HBM3 before automatically offloading context to Host DDR5 RAM (default 1800 = 30 min; <=0 disables).",
    )
    p.add_argument(
        "--host-kv-gb",
        type=float,
        default=float(os.environ.get("TORAD_TPU_HOST_KV_GB", "128")),
        help="Host DDR5 RAM budget in GiB for Tier-2 offloaded KV pages (default 128 GiB; 0 disables).",
    )
    p.add_argument(
        "--quest-topk-pages",
        type=int,
        default=int(os.environ.get("TORAD_TPU_QUEST_TOPK_PAGES", "0")),
        help="Optional Quest sparse Far-KV top-K 1024-token pages per global layer during decode/verify (0 = dense).",
    )
    bench = p.add_mutually_exclusive_group()
    bench.add_argument("--no-bench", action="store_true")
    bench.add_argument("--bench-matrix", action="store_true",
                       help="Benchmark concurrent 250K+ Messages requests on real weights, write JSON and exit.")
    p.add_argument("--bench-batches", type=int, nargs="+", default=DEFAULT_CLIENTS, metavar="CLIENTS",
                   help="Simultaneous Messages clients, including any waiting for KV capacity (default: 1 4).")
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--bench-lengths", type=int, nargs="+", metavar="MIN_TOKENS",
                        help="Cold coding-history token floors (default: 250000 291000).")
    inputs.add_argument("--bench-traces", type=Path, nargs="+", metavar="PAIR.json",
                        help="Explicit local sanitized cold/followup Messages bodies, one pair per client.")
    p.add_argument("--bench-output-tokens", type=int, default=256, help="Maximum output per request, subject to EOS.")
    p.add_argument("--no-warmup", action="store_true", help="Skip server startup warmup (not matrix warmup).")
    p.add_argument(
        "--compile-cache-dir",
        default=os.environ.get("TORAD_TPU_COMPILE_CACHE_DIR", str(Path.home() / ".cache" / "torad-tpu-jax-cache")),
        help="Persistent JAX XLA compilation cache directory (pass '' or 'none' to disable).",
    )
    p.add_argument("--default-temperature", type=float)
    p.add_argument("--default-top-p", type=float)
    p.add_argument("--bench-out", help="Output JSON; defaults to /tmp/live_v3_{bench,matrix}.json.")
    args = p.parse_args()
    if min(*(args.bench_lengths or DEFAULT_LENGTHS), *args.bench_batches, args.bench_output_tokens) <= 0:
        p.error("benchmark clients, prompt lengths and output budget must be positive")

    from models.inkling2_small.serving.prefill_ici import ensure_v5p_libtpu_flags

    ensure_v5p_libtpu_flags()

    import jax
    import jax.numpy as jnp

    cache_dir_raw = (args.compile_cache_dir or "").strip()
    if cache_dir_raw and cache_dir_raw.lower() != "none":
        cache_path = Path(cache_dir_raw).expanduser()
        cache_path.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(cache_path))
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        print(f"[torad-tpu-v3] Persistent JAX compile cache: {cache_path}", flush=True)
    from tokenizers import Tokenizer
    import uvicorn
    from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
    from models.inkling2_small.loader.gguf_stream_loader import (
        ABLITERATED_MAIN_GGUF_URL, TOKENIZER_JSON_URL, TUNED_DSPARK_GGUF_URL,
        download_file_parallel, load_tuned_dspark_v3, stream_load_inkling2_v3,
    )
    from models.inkling2_small.loader.sharded_checkpoint import (
        compute_weights_digest,
        is_sharded_checkpoint_source,
        load_sharded_checkpoint,
        maybe_restore_compile_cache_from_checkpoint,
        save_sharded_checkpoint,
        upload_compile_cache_to_checkpoint,
    )
    from models.inkling2_small.serving.engine import LiveTPUv3Engine
    from models.inkling2_small.serving.scheduler import (
        recommend_global_kv_pages,
        resolve_stop_token_ids,
    )
    from models.inkling2_small.serving.http_app import (
        LiveTPUv3Scheduler, V3_DEFAULT_TEMPERATURE, V3_DEFAULT_TOP_P, build_v3_app,
    )

    ckpt_src = (args.checkpoint_url or "").strip() or None
    if ckpt_src is None and args.main_url and is_sharded_checkpoint_source(args.main_url):
        ckpt_src = args.main_url
    args.main_url = args.main_url or ABLITERATED_MAIN_GGUF_URL
    args.dspark_url = args.dspark_url or TUNED_DSPARK_GGUF_URL
    args.tokenizer_url = args.tokenizer_url or TOKENIZER_JSON_URL
    if args.default_temperature is None:
        args.default_temperature = V3_DEFAULT_TEMPERATURE
    if args.default_top_p is None:
        args.default_top_p = V3_DEFAULT_TOP_P
    args.bench_out = args.bench_out or ("/tmp/live_v3_matrix.json" if args.bench_matrix else "/tmp/live_v3_bench.json")

    if args.bench_matrix and (len(jax.devices()) != 4 or any(d.platform != "tpu" for d in jax.devices())):
        p.error("the real-weight matrix requires four TPU devices")

    weights_dir = Path(os.environ.get("TORAD_TPU_WEIGHTS_DIR", str(Path.home() / "weights"))).expanduser()
    weights_dir.mkdir(parents=True, exist_ok=True)

    if ckpt_src is not None:
        if cache_dir_raw and cache_dir_raw.lower() != "none":
            maybe_restore_compile_cache_from_checkpoint(ckpt_src, Path(cache_dir_raw).expanduser())
        weights, dspark_w, ckpt_tok_path, _load_rep = load_sharded_checkpoint(
            ckpt_src,
            load_dspark=(not args.no_dspark),
            tokenizer_dst=(weights_dir / "tokenizer.json"),
        )
        if dspark_w is None and not args.no_dspark:
            dspark_w = load_tuned_dspark_v3(args.dspark_url, cache_path=weights_dir / "dspark_tuned.gguf")
        tok_path = ckpt_tok_path or download_file_parallel(args.tokenizer_url, weights_dir / "tokenizer.json", max_workers=8)
        tokenizer = Tokenizer.from_file(str(tok_path))
    else:
        tok_path = download_file_parallel(args.tokenizer_url, weights_dir / "tokenizer.json", max_workers=8)
        tokenizer = Tokenizer.from_file(str(tok_path))

        weights = stream_load_inkling2_v3(args.main_url)
        dspark_w = None if args.no_dspark else load_tuned_dspark_v3(args.dspark_url, cache_path=weights_dir / "dspark_tuned.gguf")

        if args.export_checkpoint:
            ref_digest = compute_weights_digest(weights, dspark_w) if args.verify_export else None
            save_sharded_checkpoint(
                weights,
                args.export_checkpoint,
                dspark_weights=dspark_w,
                tokenizer_path=tok_path,
                source_main=args.main_url,
                source_dspark=(None if args.no_dspark else args.dspark_url),
            )
            if args.verify_export:
                import gc
                for _leaf in jax.tree_util.tree_leaves((weights, dspark_w)):
                    if isinstance(_leaf, jax.Array):
                        _leaf.delete()
                del weights, dspark_w
                gc.collect()
                weights, dspark_w, _, _reload_rep = load_sharded_checkpoint(
                    args.export_checkpoint,
                    load_dspark=(not args.no_dspark),
                    verify_sha256=True,
                )
                reload_digest = compute_weights_digest(weights, dspark_w)
                if reload_digest != ref_digest:
                    raise RuntimeError("Exported checkpoint reload digest mismatch against GGUF-loaded weights!")
                print(
                    f"[ckpt_verify] BIT-EXACT PARITY VERIFIED across {len(reload_digest['leaves'])} leaves "
                    f"(reload={_reload_rep.elapsed_seconds:.1f}s, {_reload_rep.throughput_mb_s:.1f} MB/s)",
                    flush=True,
                )

    kv_dt = jnp.int4 if args.kv_dtype in ("int4", "hybrid_int4") else jnp.int8
    explicit_kv_pages = any(
        a == "--global-kv-pages" or a.startswith("--global-kv-pages=")
        for a in sys.argv[1:]
    )
    if not explicit_kv_pages:
        args.global_kv_pages = recommend_global_kv_pages(
            jax.devices(),
            max_slots=args.max_batch_size,
            has_dspark=(dspark_w is not None),
            kv_dtype_bytes=(0.5 if args.kv_dtype in ("int4", "hybrid_int4") else 1.0),
            fallback_pages=args.global_kv_pages,
            include_hybrid_near_ring=(args.kv_dtype == "hybrid_int4"),
        )
    class MatrixEngine(LiveTPUv3Engine):
        def begin_prefill(self, session_id, prompt_tokens):
            session = super().begin_prefill(session_id, prompt_tokens)
            self.peak_resident = max(self.peak_resident, len(self.sessions))
            return session

        def clear_idle_prefix_cache(self):
            if self.sessions:
                raise RuntimeError("benchmark cache reset requires an idle engine")
            if self.prefix_cache is not None:
                self._free_pages.extend(self.prefix_cache.clear())

    engine_cls = MatrixEngine if args.bench_matrix else LiveTPUv3Engine
    engine = engine_cls(
        weights,
        dspark_weights=dspark_w,
        max_context=args.max_context,
        max_slots=args.max_batch_size,
        global_kv_pages=args.global_kv_pages,
        global_kv_dtype=kv_dt,
        global_kv_mode=args.kv_dtype,
        draft_depth=args.draft_depth,
        idle_offload_ttl_s=(args.idle_offload_ttl_seconds if args.idle_offload_ttl_seconds > 0 else None),
        host_kv_budget_bytes=max(0, int(float(args.host_kv_gb) * (1024**3))),
        stop_token_ids=tuple(sorted(resolve_stop_token_ids(tokenizer))),
        quest_top_k_pages=(args.quest_topk_pages if args.quest_topk_pages > 0 else None),
    )

    if args.bench_matrix:
        from models.inkling2_small.serving.http_app import _anthropic_to_openai_messages
        from models.inkling2_small.serving.chat_format import render_inkling2_prompt

        def count_tokens(body):
            msgs, tools, effort = _anthropic_to_openai_messages(body)
            prompt = render_inkling2_prompt(msgs, tools=tools, reasoning_effort=effort)
            return len(tokenizer.encode(prompt, add_special_tokens=False).ids)

        if args.bench_traces:
            workloads = [("local-captures", lambda lane: load_pair(args.bench_traces[lane]), len(args.bench_traces))]
        else:
            chunks = stdlib_chunks()
            workloads = [(f"stdlib-code-{n}", lambda lane, n=n: source_pair(n, lane, chunks, count_tokens), None)
                         for n in (args.bench_lengths or DEFAULT_LENGTHS)]

        class TimedScheduler(LiveTPUv3Scheduler):
            def _emit_token(self, act, tok_id):
                before = act.emitted_tokens
                super()._emit_token(act, tok_id)
                if act.emitted_tokens > before:
                    delivery.emit(act.req.req_id, time.perf_counter())

        delivery = TokenDelivery()

        @contextmanager
        def open_app(mode):
            scheduler = TimedScheduler(engine, tokenizer, use_dspark=(mode == "dspark"),
                                           max_batch_size=args.max_batch_size)
            try:
                yield build_v3_app(scheduler, tokenizer, model_id=args.model_id, max_context=args.max_context,
                                   default_temperature=args.default_temperature, default_top_p=args.default_top_p)
            finally:
                scheduler.stop()

        meter = CompileMeter()
        listener = meter.observe
        jax.monitoring.register_event_duration_secs_listener(listener)
        try:
            report = asyncio.run(run_serving_matrix(engine, open_app, workloads, count_tokens, args.bench_batches,
                                                    args.bench_output_tokens, meter, BLOCKSPEC_PAGE_SIZE,
                                                    on_row=lambda row: print(json.dumps(row), flush=True),
                                                    delivery=delivery))
        finally:
            jax.monitoring.unregister_event_duration_listener(listener)
        report["runtime"] = {"jax": jax.__version__, "devices": [d.device_kind for d in engine.devices],
                             "kv_dtype": args.kv_dtype, "max_slots": engine.max_slots,
                             "global_kv_pages": engine.global_kv_pages, "max_context": engine.max_context,
                             "dspark_loaded": dspark_w is not None, "default_temperature": args.default_temperature,
                             "default_top_p": args.default_top_p, "max_output_tokens": args.bench_output_tokens}
        Path(args.bench_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Benchmark: {len(report['cases'])} measured cells; {len(report['skipped'])} skipped. {args.bench_out}")
        if report["failures"]:
            raise SystemExit(f"{len(report['failures'])} benchmark waves failed; see the report.")
        if not report["cases"]:
            raise SystemExit("No benchmark workload fits the configuration.")
        return

    if not args.no_warmup:
        engine.warmup_shapes(
            decode_batches=tuple(b for b in (1, 2, 4, 8, 16, 24, 32) if b <= args.max_batch_size),
            include_stochastic=True,
            include_top_p=True,
            include_greedy=True,
            include_shared_prefix=True,
        )
        if args.export_checkpoint and cache_dir_raw and cache_dir_raw.lower() != "none":
            import threading
            _cdir = Path(cache_dir_raw).expanduser()
            _exp = args.export_checkpoint
            threading.Thread(
                target=lambda: upload_compile_cache_to_checkpoint(_cdir, _exp),
                name="upload-compile-cache",
                daemon=True,
            ).start()

    bench_res = None
    if not args.no_bench:
        bench_res = run_startup_coherence_and_bench(engine, tokenizer, out_json=Path(args.bench_out))

    scheduler = LiveTPUv3Scheduler(
        engine,
        tokenizer,
        use_dspark=(not args.no_dspark and args.draft_depth > 0),
        max_batch_size=args.max_batch_size,
    )
    app = build_v3_app(
        scheduler,
        tokenizer,
        model_id=args.model_id,
        max_context=args.max_context,
        boot_bench=bench_res,
        default_temperature=args.default_temperature,
        default_top_p=args.default_top_p,
    )
    print(
        f"[torad-tpu-v3] Listening on http://{args.host}:{args.port} "
        f"(model_id={args.model_id}, default_temp={args.default_temperature}, default_top_p={args.default_top_p})",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
