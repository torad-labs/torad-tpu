#!/usr/bin/env python3
"""Source launcher and optional real-weight benchmarks for torad-tpu-serve."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from typing import Any, TYPE_CHECKING

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.inkling2_small.serving import cli
from models.inkling2_small.serving.startup import ServingRuntime, prepare_server, run_server, serve_http
from scripts.benchmark import CompileMeter, DEFAULT_CLIENTS, DEFAULT_LENGTHS, TokenDelivery, run_serving_matrix
from scripts.claude_code_workload import captured_workloads, source_pair, stdlib_chunks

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



def _run_matrix(runtime: ServingRuntime, args: argparse.Namespace) -> int:
    import jax
    from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
    from models.inkling2_small.serving.http_app import LiveTPUv3Scheduler, build_v3_app

    config = runtime.config
    engine, tokenizer = runtime.engine, runtime.tokenizer
    from models.inkling2_small.serving.http_app import _anthropic_to_openai_messages
    from models.inkling2_small.serving.chat_format import render_inkling2_prompt

    def count_tokens(body):
        msgs, tools, effort = _anthropic_to_openai_messages(body)
        prompt = render_inkling2_prompt(msgs, tools=tools, reasoning_effort=effort)
        return len(tokenizer.encode(prompt, add_special_tokens=False).ids)

    if args.bench_traces:
        workloads = captured_workloads(args.bench_traces, args.bench_lengths, count_tokens)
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
                                       max_batch_size=config.max_batch_size)
        try:
            yield build_v3_app(scheduler, tokenizer, model_id=config.model_id, max_context=config.max_context,
                               default_temperature=config.default_temperature, default_top_p=config.default_top_p,
                       advertised_context=config.advertised_context, vision_encoder=runtime.vision_encoder)
        finally:
            scheduler.stop()

    meter = CompileMeter()
    listener = meter.observe
    jax.monitoring.register_event_duration_secs_listener(listener)
    try:
        report = asyncio.run(run_serving_matrix(engine, open_app, workloads, count_tokens, args.bench_batches,
                                                args.bench_output_tokens, meter, BLOCKSPEC_PAGE_SIZE,
                                                on_row=lambda row: print(json.dumps(row), flush=True),
                                                delivery=delivery, modes=args.bench_modes))
    finally:
        jax.monitoring.unregister_event_duration_listener(listener)
    report["runtime"] = {"jax": jax.__version__, "devices": [d.device_kind for d in engine.devices],
                         "kv_dtype": config.kv_mode, "max_slots": engine.max_slots,
                         "global_kv_pages": engine.global_kv_pages, "max_context": engine.max_context,
                         "dspark_loaded": engine.dspark_weights is not None, "default_temperature": config.default_temperature,
                         "default_top_p": config.default_top_p, "max_output_tokens": args.bench_output_tokens}
    Path(args.bench_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Benchmark: {len(report['cases'])} measured cells; {len(report['skipped'])} skipped. {args.bench_out}")
    if report["failures"]:
        raise SystemExit(f"{len(report['failures'])} benchmark waves failed; see the report.")
    if not report["cases"]:
        raise SystemExit("No benchmark workload fits the configuration.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = cli.build_arg_parser()
    bench = p.add_mutually_exclusive_group()
    bench.add_argument("--no-bench", action="store_true")
    bench.add_argument("--bench", action="store_true", help="Run coherence and speed checks before serving.")
    bench.add_argument("--bench-matrix", action="store_true",
                       help="Benchmark concurrent Messages requests on real weights, write JSON and exit.")
    p.add_argument("--bench-modes", choices=("plain", "dspark"), nargs="+", default=("plain", "dspark"),
                   help="Decode modes to measure; use dspark alone to compare production builds.")
    p.add_argument("--bench-batches", type=int, nargs="+", default=DEFAULT_CLIENTS, metavar="CLIENTS",
                   help="Simultaneous Messages clients, including any waiting for KV capacity (default: 1 4).")
    p.add_argument("--bench-lengths", type=int, nargs="+", metavar="MIN_TOKENS",
                   help="Bin captures by rendered cold input length (no padding); for generated public source, default: 250000 291000.")
    p.add_argument("--bench-traces", type=Path, nargs="+", metavar="PAIR.json",
                   help="Explicit sanitized cold/followup Messages bodies, one independent pair per client in each tier.")
    p.add_argument("--bench-output-tokens", type=int, default=256, help="Maximum output per request, subject to EOS.")
    p.add_argument("--no-warmup", action="store_true", help="Skip planned startup warmup; matrix trials still report compilation separately.")
    p.add_argument("--bench-out", help="Output JSON; defaults to /tmp/live_v3_{bench,matrix}.json.")
    args = p.parse_args(argv)
    config = cli.server_config_from_args(args)
    if args.no_warmup and not args.bench_matrix:
        p.error("--no-warmup is only available for --bench-matrix; serving requires warmed shapes")
    if not args.bench_matrix and not args.bench:
        return run_server(config)
    if min(*(args.bench_lengths or DEFAULT_LENGTHS), *args.bench_batches, args.bench_output_tokens) <= 0:
        p.error("benchmark clients, prompt lengths and output budget must be positive")

    if args.bench_matrix:
        from models.inkling2_small.serving.prefill_ici import ensure_v5p_libtpu_flags
        ensure_v5p_libtpu_flags()
        import jax
        if len(jax.devices()) != 4 or any(d.platform != "tpu" for d in jax.devices()):
            p.error("the real-weight matrix requires four TPU devices")
    args.bench_out = args.bench_out or ("/tmp/live_v3_matrix.json" if args.bench_matrix else "/tmp/live_v3_bench.json")
    # Matrix trials have no serving lifespan to start the background compiler.
    warmup = "none" if args.no_warmup else "all"
    with prepare_server(config, warmup=warmup) as runtime:
        if args.bench_matrix:
            return _run_matrix(runtime, args)
        report = run_startup_coherence_and_bench(runtime.engine, runtime.tokenizer, out_json=Path(args.bench_out))
        return serve_http(runtime, boot_bench=report)


if __name__ == "__main__":
    raise SystemExit(main())
