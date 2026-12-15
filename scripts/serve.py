#!/usr/bin/env python3
"""Source launcher and optional real-weight benchmarks for torad-tpu-serve."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.inkling2_small import get_build_sha
from models.inkling2_small.serving import cli
from models.inkling2_small.serving.startup import (
    ServingRuntime,
    prepare_server,
    run_server,
    serve_http,
)
from models.inkling2_small.serving.warmup_planner import (
    BenchmarkWarmupSpec,
    build_benchmark_warmup_spec,
    decode_sampling_mode,
)
from scripts.benchmark import (
    DEFAULT_CLIENTS,
    DEFAULT_LENGTHS,
    CompileMeter,
    TokenDelivery,
    canonical_digest,
    resolve_request_sampling,
    run_serving_matrix,
    write_report_atomic,
)
from scripts.claude_code_workload import (
    captured_workloads,
    load_pair,
    source_pair,
    stdlib_chunks,
)

if TYPE_CHECKING:
    from tokenizers import Tokenizer

    from models.inkling2_small.serving.engine import LiveTPUv3Engine


# ---------------------------------------------------------------------------
# Startup Coherence, Plain-vs-DSpark Parity, + Real-Weight Speed Benchmark
# ---------------------------------------------------------------------------
def compare_greedy_parity(plain_seq, dspark_seq, *, target_tokens, stop_token_ids=()) -> dict[str, Any]:
    """An equal prefix is not parity unless both decoders reach the agreed endpoint."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    stops = set(stop_token_ids)

    def until_stop(tokens):
        for i, token in enumerate(tokens[:target_tokens]):
            if token in stops:
                return tokens[:i + 1], True
        return tokens, False

    plain, plain_eos = until_stop(plain_seq)
    dspark, dspark_eos = until_stop(dspark_seq)
    compared = min(len(plain), len(dspark))
    if not plain_eos and not dspark_eos:
        compared = min(compared, target_tokens)
    diff = next((i for i in range(compared) if plain[i] != dspark[i]), None)
    reason = None
    if plain_eos != dspark_eos or (plain_eos and len(plain) != len(dspark)):
        reason = "eos_mismatch"
    elif diff is not None:
        reason = "token_mismatch"
    elif not plain_eos and compared < target_tokens:
        reason = "premature_truncation"
    return {
        "exact_match": reason is None, "mismatch_reason": reason, "first_diff_index": diff,
        "compared_tokens": compared, "target_tokens": target_tokens,
        "plain_tokens": len(plain), "dspark_tokens": len(dspark),
        "plain_stopped_at_eos": plain_eos, "dspark_stopped_at_eos": dspark_eos,
    }


def run_startup_coherence_and_bench(
    engine: LiveTPUv3Engine,
    tokenizer: Tokenizer,
    *,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run the startup coherence, greedy parity and single-stream speed checks."""
    from models.inkling2_small.serving.chat_format import (
        Inkling2StreamParser,
        render_inkling2_prompt,
    )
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

    parity_target = 50
    stop_ids = set(getattr(engine, "stop_token_ids", ()) or ())
    plain_kwargs: dict[str, Any] = {"force_true_plain": True}
    try:
        inspect.signature(engine.decode_step_plain).bind(["spd-plain-1"], [0], **plain_kwargs)
    except (TypeError, ValueError):
        plain_kwargs = {}

    def timed_continuation(sid, mode):
        seq = [engine.prefill(sid, code_ids, temperature=0.0)]

        def step():
            if mode == "plain":
                emitted = engine.decode_step_plain([sid], [seq[-1]], **plain_kwargs)
            else:
                emitted = engine.decode_step_dspark([sid], [seq[-1]])[0]
            for token in emitted:
                seq.append(token)
                if token in stop_ids or len(seq) >= parity_target:
                    break
            return bool(emitted)

        try:
            if seq[-1] not in stop_ids:
                step()  # Exclude the first dispatch from speed, not from parity.
            initial_len = len(seq)
            s0, a0 = engine.dspark_steps, engine.dspark_accepted_total
            steps = 0
            t0 = time.perf_counter()
            while len(seq) < parity_target and steps < parity_target and seq[-1] not in stop_ids:
                steps += 1
                if not step():
                    break
            elapsed = time.perf_counter() - t0
            stats = results["benchmarks"]
            stats[f"b1_{mode}_tok_s"] = round((len(seq) - initial_len) / elapsed, 1) if steps and elapsed else None
            stats[f"b1_{mode}_ms_per_step"] = round(elapsed * 1e3 / steps, 2) if steps else None
            if mode == "dspark":
                n_steps = engine.dspark_steps - s0
                stats["b1_dspark_avg_accept"] = round((engine.dspark_accepted_total - a0) / n_steps, 2) if n_steps else None
            return seq
        finally:
            engine.close_session(sid)

    plain_seq = timed_continuation("spd-plain-1", "plain")
    if engine.dspark_weights is not None:
        dspark_seq = timed_continuation("spd-ds-1", "dspark")
        results["parity"] = compare_greedy_parity(
            plain_seq, dspark_seq, target_tokens=parity_target, stop_token_ids=stop_ids,
        )
        print(f"[parity] plain vs fused DSpark: {results['parity']}", flush=True)

    print(f"=== BENCHMARK SUMMARY: {json.dumps(results['benchmarks'])} ===", flush=True)
    if out_json is not None:
        write_report_atomic(out_json, results)
    return results


def build_matrix_warmup_spec(args, config) -> BenchmarkWarmupSpec:
    def has_image(content):
        return isinstance(content, list) and any(
            isinstance(block, dict) and (block.get("type") in ("image", "image_url")
                                         or has_image(block.get("content")))
            for block in content
        )

    sampling_modes = []
    include_vision = False
    bodies = (body for path in args.bench_traces for body in load_pair(path)) if args.bench_traces else [{}]
    for body in bodies:
        include_vision |= any(has_image(msg.get("content")) for msg in body.get("messages", ()))
        temp, top_p, _ = resolve_request_sampling(
            body, override_temperature=args.bench_temperature, override_top_p=args.bench_top_p,
        )
        sampling_modes.append(decode_sampling_mode([temp], [top_p]))
    return build_benchmark_warmup_spec(
        bench_batches=args.bench_batches, bench_modes=args.bench_modes, sampling_modes=sampling_modes,
        max_context=config.max_context, max_slots=config.max_batch_size, include_vision=include_vision,
    )


def _run_matrix(runtime: ServingRuntime, args: argparse.Namespace) -> int:
    import jax

    from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
    from models.inkling2_small.serving.chat_format import render_inkling2_prompt
    from models.inkling2_small.serving.http_app import (
        LiveTPUv3Scheduler,
        _anthropic_to_openai_messages,
        _render_multimodal_messages_segment,
        build_v3_app,
    )

    config = runtime.config
    engine, tokenizer = runtime.engine, runtime.tokenizer

    def count_tokens(body):
        msgs, tools, effort = _anthropic_to_openai_messages(body, vision_encoder=runtime.vision_encoder)
        if runtime.vision_encoder is not None and any(isinstance(m.get("content"), list) for m in msgs):
            ids, _ = _render_multimodal_messages_segment(
                msgs, 0, tools=tools, reasoning_effort=effort, vision_encoder=runtime.vision_encoder,
                encode_text_fn=lambda s: list(tokenizer.encode(s, add_special_tokens=False).ids),
            )
            return len(ids)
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
        with ExitStack() as resources:
            scheduler = TimedScheduler(
                engine, tokenizer, use_dspark=(mode == "dspark"), max_batch_size=config.max_batch_size,
                prefer_true_plain=(mode == "plain"),
            )
            resources.callback(scheduler.stop, timeout=30.0)
            app = build_v3_app(
                scheduler, tokenizer, model_id=config.model_id, max_context=config.max_context,
                default_temperature=config.default_temperature, default_top_p=config.default_top_p,
                advertised_context=config.advertised_context, vision_encoder=runtime.vision_encoder,
                enable_preemption_watcher=False, enable_offline_batch_spooler=False, own_runtime=False,
            )
            resources.callback(app.state.close_app_resources)
            yield app

    # Hash artifact references rather than exposing trace paths or signed model URLs in the report.
    model_revision = canonical_digest({
        "model": config.model, "dspark": config.dspark,
        "mmproj": None if config.disable_mmproj else config.mmproj, "tokenizer": config.tokenizer,
        "expert_permutation_sha256": getattr(getattr(engine, "weights", None), "expert_permutation_sha256", None),
        "build_sha": get_build_sha(),
    })
    params = getattr(engine, "compile_cache_static_params", None)
    warmer = runtime.warmer
    bench_spec = getattr(args, "bench_spec", None)
    metadata = {
        "runtime": {
            "jax": jax.__version__, "devices": [d.device_kind for d in engine.devices],
            "kv_dtype": config.kv_mode, "max_slots": engine.max_slots,
            "global_kv_pages": engine.global_kv_pages, "max_context": engine.max_context,
            "dspark_loaded": engine.dspark_weights is not None, "default_temperature": config.default_temperature,
            "default_top_p": config.default_top_p, "max_output_tokens": args.bench_output_tokens,
            "bench_temperature": args.bench_temperature, "bench_top_p": args.bench_top_p,
            "default_bench_temperature": 0.0, "default_bench_top_p": 1.0, "model_revision": model_revision,
            "static_buffer_params": params() if callable(params) else {},
        },
        "warmup": {
            **(runtime.warmup_report or {}), **(warmer.status() if warmer else {}),
            "warmup_spec": bench_spec.to_dict() if bench_spec is not None else None,
        },
        "compile_cache": warmer.publication_status() if warmer else {},
    }
    path = Path(args.bench_out)
    meter = CompileMeter()
    with ExitStack() as listeners:
        duration_listener = meter.observe
        jax.monitoring.register_event_duration_secs_listener(duration_listener)
        listeners.callback(jax.monitoring.unregister_event_duration_listener, duration_listener)
        if hasattr(jax.monitoring, "register_event_listener") and hasattr(jax.monitoring, "unregister_event_listener"):
            event_listener = meter.observe_event
            jax.monitoring.register_event_listener(event_listener)
            listeners.callback(jax.monitoring.unregister_event_listener, event_listener)
        report = asyncio.run(run_serving_matrix(
            engine, open_app, workloads, count_tokens, args.bench_batches, args.bench_output_tokens,
            meter, BLOCKSPEC_PAGE_SIZE, on_row=lambda row: print(json.dumps(row), flush=True),
            delivery=delivery, modes=args.bench_modes, checkpoint_path=path, resume=not args.bench_no_resume,
            default_temperature=0.0, override_temperature=args.bench_temperature,
            default_top_p=1.0, override_top_p=args.bench_top_p, model_revision=model_revision,
            report_metadata=metadata,
        ))
    if warmer:
        warmer.flush_cache_publications(timeout_s=30.0)
        report["warmup"].update(warmer.status())
        report["compile_cache"] = warmer.publication_status()
    write_report_atomic(path, report)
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
    p.add_argument("--bench-temperature", type=float, default=None,
                   help="Explicit sampling temperature for --bench-matrix; when omitted, uses trace temperature if present else 0.0.")
    p.add_argument("--bench-top-p", type=float, default=None,
                   help="Explicit top_p for --bench-matrix; when omitted, uses trace top_p if present else 1.0.")
    p.add_argument("--bench-no-resume", action="store_true",
                   help="Overwrite any existing --bench-out / sidecar checkpoint instead of resuming completed cells.")
    p.add_argument("--bench-output-tokens", type=int, default=256, help="Maximum output per request, subject to EOS.")
    p.add_argument("--no-warmup", action="store_true", help="Skip planned startup warmup; matrix trials still report compilation separately.")
    p.add_argument("--bench-out", help="Output JSON; defaults to /tmp/live_v3_{bench,matrix}.json.")
    args = p.parse_args(argv)
    config = cli.server_config_from_args(args)
    if args.bench_temperature is not None and (not math.isfinite(args.bench_temperature) or args.bench_temperature < 0):
        p.error("--bench-temperature must be finite and non-negative")
    if args.bench_top_p is not None and not 0 < args.bench_top_p <= 1:
        p.error("--bench-top-p must be in (0, 1]")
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
    args.bench_spec = build_matrix_warmup_spec(args, config) if args.bench_matrix and not args.no_warmup else None
    with prepare_server(config, warmup=warmup, warmup_spec=args.bench_spec) as runtime:
        if args.bench_matrix:
            return _run_matrix(runtime, args)
        report = run_startup_coherence_and_bench(runtime.engine, runtime.tokenizer, out_json=Path(args.bench_out))
        if runtime.warmer is not None and hasattr(runtime.warmer, "enqueue_cache_publish"):
            runtime.warmer.enqueue_cache_publish()
        return serve_http(runtime, boot_bench=report)


if __name__ == "__main__":
    raise SystemExit(main())
