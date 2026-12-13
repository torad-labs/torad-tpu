"""Optional coherence, parity and real-weight serving benchmarks."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
import time
from typing import Any, TYPE_CHECKING

from torad_tpu.startup import ServingRuntime
from benchmarks.benchmark import CompileMeter, DEFAULT_CLIENTS, DEFAULT_LENGTHS, TokenDelivery, run_serving_matrix
from benchmarks.claude_code_workload import captured_workloads, source_pair, stdlib_chunks

if TYPE_CHECKING:
    from tokenizers import Tokenizer
    from torad_tpu.engine.executor import LiveTPUv3Engine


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
    from torad_tpu.models.inkling2_small.chat import Inkling2StreamParser, render_inkling2_prompt
    from torad_tpu.scheduler.tokens import IncrementalTokenizerDecoder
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



def timed_scheduler(engine, tokenizer, delivery: TokenDelivery, *, use_dspark: bool, max_batch_size: int):
    """Measure delivery at the token boundary, not at coalesced SSE frames."""
    from torad_tpu.scheduler.detokenizer import Detokenizer
    from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler

    class TimedDetokenizer(Detokenizer):
        def _emit_token(self, act, tok_id):
            before = act.emitted_tokens
            super()._emit_token(act, tok_id)
            if act.emitted_tokens > before:
                delivery.emit(act.req.req_id, time.perf_counter())

    return AsyncLiveTPUv3Scheduler(
        engine, tokenizer, use_dspark=use_dspark, max_batch_size=max_batch_size,
        detokenizer_type=TimedDetokenizer,
    )


def run_matrix(runtime: ServingRuntime, args: argparse.Namespace) -> int:
    import jax
    from torad_tpu.kernels.attention.dispatch import BLOCKSPEC_PAGE_SIZE
    from torad_tpu.api.app import build_v3_app
    from torad_tpu.scheduler.policy.offline import OfflineBatchIdleSpoolerV3

    config = runtime.config
    engine, tokenizer = runtime.engine, runtime.tokenizer
    from torad_tpu.api.media import _anthropic_to_openai_messages
    from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt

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

    delivery = TokenDelivery()

    @asynccontextmanager
    async def open_app(mode):
        scheduler = timed_scheduler(
            engine, tokenizer, delivery, use_dspark=mode == "dspark", max_batch_size=config.max_batch_size,
        )
        try:
            # A trial borrows the shared engine but must not consume the serving spool.
            app = build_v3_app(
                scheduler, tokenizer, model_id=config.model_id, max_context=config.max_context,
                default_temperature=config.default_temperature, default_top_p=config.default_top_p,
                advertised_context=config.advertised_context, vision_encoder=runtime.vision_encoder,
                owns_runtime=False, enable_preemption_watcher=False,
                offline_batch_spooler=OfflineBatchIdleSpoolerV3(),
            )
            async with app.router.lifespan_context(app):
                yield app
        finally:
            await asyncio.to_thread(scheduler.stop)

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
