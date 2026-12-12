#!/usr/bin/env python3
"""Source launcher and optional real-weight benchmarks for torad-tpu-serve."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT)]

from torad_tpu import cli
from torad_tpu.startup import prepare_server, run_server, serve_http


def main(argv: list[str] | None = None) -> int:
    p = cli.build_arg_parser()
    bench = p.add_mutually_exclusive_group()
    bench.add_argument("--no-bench", action="store_true")
    bench.add_argument("--bench", action="store_true", help="Run coherence and speed checks before serving.")
    bench.add_argument("--bench-matrix", action="store_true",
                       help="Benchmark concurrent Messages requests on real weights, write JSON and exit.")
    p.add_argument("--bench-modes", choices=("plain", "dspark"), nargs="+", default=("plain", "dspark"),
                   help="Decode modes to measure; use dspark alone to compare production builds.")
    p.add_argument("--bench-batches", type=int, nargs="+", default=None, metavar="CLIENTS",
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
    from benchmarks.benchmark import DEFAULT_CLIENTS, DEFAULT_LENGTHS
    from benchmarks.startup import run_matrix, run_startup_coherence_and_bench

    args.bench_batches = args.bench_batches or DEFAULT_CLIENTS
    if min(*(args.bench_lengths or DEFAULT_LENGTHS), *args.bench_batches, args.bench_output_tokens) <= 0:
        p.error("benchmark clients, prompt lengths and output budget must be positive")

    if args.bench_matrix:
        from torad_tpu.config.platform import ensure_v5p_libtpu_flags
        ensure_v5p_libtpu_flags()
        import jax
        if len(jax.devices()) != 4 or any(d.platform != "tpu" for d in jax.devices()):
            p.error("the real-weight matrix requires four TPU devices")
    args.bench_out = args.bench_out or ("/tmp/live_v3_matrix.json" if args.bench_matrix else "/tmp/live_v3_bench.json")
    # Matrix trials have no serving lifespan to start the background compiler.
    warmup = "none" if args.no_warmup else "all"
    with prepare_server(config, warmup=warmup) as runtime:
        if args.bench_matrix:
            return run_matrix(runtime, args)
        report = run_startup_coherence_and_bench(runtime.engine, runtime.tokenizer, out_json=Path(args.bench_out))
        return serve_http(runtime, boot_bench=report)


if __name__ == "__main__":
    raise SystemExit(main())
