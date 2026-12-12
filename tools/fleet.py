# cython: annotation_typing=False
"""Operator commands for the serving fleet and its offline verification tools.

Run from a checkout as `python -m tools.fleet <command>`. These commands are repository tooling:
they are not part of the `torad-tpu-serve` binary, which only serves one replica.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from functools import partial
from math import isfinite
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import urlsplit


OPS_SUBCOMMANDS: tuple[str, ...] = (
    "gateway", "e2e-check", "inspect-incident", "warm-state-info", "simulate-capacity",
)


def is_ops_subcommand(argv: Sequence[str]) -> bool:
    """Identify an operator command without consuming legacy serving flags."""
    return next((arg for arg in argv if arg), None) in OPS_SUBCOMMANDS


class _FleetOpsParser(argparse.ArgumentParser):
    def __init__(self, *args: Any, stdout: TextIO | None = None, stderr: TextIO | None = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._stdout = stdout
        self._stderr = stderr

    def _print_message(self, message: str, file: TextIO | None = None) -> None:
        if file is sys.stdout:
            file = self._stdout
            if file is None:
                file = sys.stdout
        elif (file is sys.stderr or file is None) and self._stderr is not None:
            file = self._stderr
        super()._print_message(message, file)


def _upstream_url(value: str) -> str:
    try:
        url = urlsplit(value)
        _ = url.port
        valid = (
            url.scheme in {"http", "https"} and bool(url.hostname)
            and url.username is None and "?" not in value and "#" not in value
            and not any(char.isspace() for char in value)
        )
    except ValueError:
        valid = False
    if not valid:
        raise argparse.ArgumentTypeError("expected an HTTP(S) base URL without credentials, query, or fragment")
    return value.rstrip("/")


def _replica_spec(value: str) -> tuple[str, str]:
    name, separator, url = value.partition("=")
    if not separator or not name or any(char.isspace() for char in name):
        raise argparse.ArgumentTypeError("expected NAME=URL with a nonempty replica name")
    return name, _upstream_url(url)


def _build_parser(stdout: TextIO | None = None, stderr: TextIO | None = None) -> argparse.ArgumentParser:
    parser_class = partial(_FleetOpsParser, stdout=stdout, stderr=stderr)
    parser = parser_class(prog="python -m tools.fleet", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True, parser_class=parser_class)

    gateway = subcommands.add_parser("gateway", help="Run the multi-replica ASGI gateway")
    gateway.add_argument("--replica", action="append", required=True, type=_replica_spec, metavar="NAME=URL")
    gateway.add_argument("--host", default="0.0.0.0")
    gateway.add_argument("--port", default=8104, type=int)
    gateway.add_argument("--api-key")
    gateway.add_argument("--candidate-url", type=_upstream_url)
    gateway.add_argument("--poll-interval-s", type=float, default=2.0, help="Replica probe interval; 0 disables polling")
    gateway.add_argument("--max-failover-attempts", type=int, default=2)

    e2e = subcommands.add_parser("e2e-check", help="Run the offline CPU serving checks")
    e2e.add_argument(
        "--suite",
        choices=(
            "all", "full", "lifecycle", "fleet", "scorecard", "governance",
            "waves16-18", "waves19-20", "wave21", "waves22-23", "wave24", "wave25", "wave26", "wave27",
        ),
        default="all",
        help="Check suite ('all' runs lifecycle+fleet; 'full' runs every offline suite)",
    )
    e2e.add_argument("--json", action="store_true", help="Write a JSON report instead of Markdown")
    e2e.add_argument("--num-agents", type=int, default=4, help="Simulated agents in the lifecycle suite")

    incident = subcommands.add_parser("inspect-incident", help="Verify the CRC32 and inspect an incident bundle")
    incident.add_argument("bundle_path", type=Path)
    incident.add_argument("--json", action="store_true", help="Write the verified bundle as JSON")

    warm = subcommands.add_parser("warm-state-info", help="Verify a warm-state bundle without updating caches")
    warm.add_argument("bundle_path", type=Path)
    warm.add_argument("--hmac-secret-env", metavar="ENV_VAR", help="Read the HMAC key from this environment variable")

    cap = subcommands.add_parser("simulate-capacity", help="Rank v5p-8 fleet topologies against a trace or preset")
    cap.add_argument(
        "--preset",
        choices=("coding-swarm-16", "mixed-interactive-64", "rag-250k-burst"),
        default="coding-swarm-16",
    )
    cap.add_argument("--trace", type=Path, help="Optional JSONL request trace overriding --preset")
    cap.add_argument("--min-slo", type=float, default=0.95)
    cap.add_argument("--ttft-slo-ms", type=float, default=1500.0)
    cap.add_argument("--itl-slo-ms", type=float, default=250.0)
    cap.add_argument("--anchor-hourly-usd", type=float, default=16.80)
    cap.add_argument("--spot-hourly-usd", type=float, default=5.04)
    cap.add_argument("--seed", type=int, default=42)
    cap.add_argument("--json", action="store_true", help="Write the ranked study as JSON")
    return parser


def build_fleet_ops_parser() -> argparse.ArgumentParser:
    """Construct the parser for the fleet operations command surface."""
    return _build_parser()


def _json_sanitize(value: Any) -> Any:
    if isinstance(value, float):
        return value if isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(v) for v in value]
    return value


def _dumps_strict(value: Any) -> str:
    return json.dumps(_json_sanitize(value), indent=2, allow_nan=False)


def _serve_gateway(args: argparse.Namespace, uvicorn_run_fn: Callable[..., Any] | None) -> int:
    from torad_tpu.fleet.shadow import CanaryShadowGateV3
    from tools.fleet_ops.gateway import build_fleet_gateway_app
    from tools.fleet_ops.prefix import AsyncFleetHealthPollerV3, BoundedLoadConsistentHashRingV3

    urls = dict(args.replica)
    ring = BoundedLoadConsistentHashRingV3()
    canary_gate = CanaryShadowGateV3() if args.candidate_url else None
    app = build_fleet_gateway_app(
        urls, ring=ring, api_key=args.api_key, candidate_url=args.candidate_url,
        canary_gate=canary_gate, max_failover_attempts=args.max_failover_attempts,
    )
    if args.poll_interval_s > 0:
        poller = AsyncFleetHealthPollerV3(ring, urls, poll_interval_s=args.poll_interval_s)
        gateway_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app):
            async with gateway_lifespan(app) as state:
                await poller.start()
                try:
                    yield state
                finally:
                    await poller.stop()

        app.router.lifespan_context = lifespan

    if uvicorn_run_fn is None:
        from uvicorn import run as uvicorn_run_fn

    uvicorn_run_fn(app, host=args.host, port=args.port)
    return 0


def _e2e_check(args: argparse.Namespace, stdout: TextIO) -> int:
    reports = {}
    markdown = []
    if args.suite in {"all", "full", "lifecycle"}:
        from benchmarks.suites.lifecycle import MultiWaveServingHarnessV3, format_e2e_report_markdown

        report = MultiWaveServingHarnessV3().run_full_lifecycle_scenario(num_agents=args.num_agents)
        reports["lifecycle"] = report
        if not args.json:
            markdown.append(format_e2e_report_markdown(report))

    if args.suite in {"all", "full", "fleet"}:
        from benchmarks.suites.handoff import FullFleetControlPlaneHarnessV3, format_fleet_e2e_markdown

        report = FullFleetControlPlaneHarnessV3().run_all_phases()
        reports["fleet"] = report
        if not args.json:
            markdown.append(format_fleet_e2e_markdown(report))

    if args.suite in {"full", "scorecard"}:
        from benchmarks.suites.scorecard import FullStackBenchmarkSuiteV3, format_scorecard_markdown

        report = FullStackBenchmarkSuiteV3().run_scorecard()
        reports["scorecard"] = report
        if not args.json:
            markdown.append(format_scorecard_markdown(report) + "\n")

    if args.suite in {"full", "governance"}:
        from benchmarks.suites.governance import ExtendedFleetGovernanceHarnessV3, format_governance_e2e_markdown

        report = ExtendedFleetGovernanceHarnessV3().run_all_phases()
        reports["governance"] = report
        if not args.json:
            markdown.append(format_governance_e2e_markdown(report))

    if args.suite in {"full", "waves16-18"}:
        from benchmarks.suites.runtime import Waves16To18RuntimeHarnessV3, format_waves_16_18_markdown

        report = Waves16To18RuntimeHarnessV3().run_all_phases()
        reports["waves16-18"] = report
        if not args.json:
            markdown.append(format_waves_16_18_markdown(report))

    if args.suite in {"full", "waves19-20"}:
        from benchmarks.suites.serving import Waves19To20RuntimeHarnessV3, format_waves_19_20_markdown

        report = Waves19To20RuntimeHarnessV3().run_all_phases()
        reports["waves19-20"] = report
        if not args.json:
            markdown.append(format_waves_19_20_markdown(report))

    if args.suite in {"full", "wave21"}:
        from benchmarks.suites.evacuation import Wave21ProtocolAndEvacuationHarnessV3, format_wave_21_markdown

        report = Wave21ProtocolAndEvacuationHarnessV3().run_all_phases()
        reports["wave21"] = report
        if not args.json:
            markdown.append(format_wave_21_markdown(report))

    if args.suite in {"full", "waves22-23"}:
        from benchmarks.suites.protocol import Waves22To23RuntimeHarnessV3, format_waves_22_23_markdown

        report = Waves22To23RuntimeHarnessV3().run_all_phases()
        reports["waves22-23"] = report
        if not args.json:
            markdown.append(format_waves_22_23_markdown(report))

    if args.suite in {"full", "wave24"}:
        from benchmarks.suites.control import Waves24RuntimeHarnessV3, format_wave_24_markdown

        report = Waves24RuntimeHarnessV3.run_all_phases()
        reports["wave24"] = report
        if not args.json:
            markdown.append(format_wave_24_markdown(report))

    if args.suite in {"full", "wave25"}:
        from benchmarks.suites.streaming import Waves25RuntimeHarnessV3, format_wave_25_markdown

        report = Waves25RuntimeHarnessV3.run_all_phases()
        reports["wave25"] = report
        if not args.json:
            markdown.append(format_wave_25_markdown(report))

    if args.suite in {"full", "wave26"}:
        from benchmarks.suites.reliability import Waves26RuntimeHarnessV3, format_wave_26_markdown

        report = Waves26RuntimeHarnessV3.run_all_phases()
        reports["wave26"] = report
        if not args.json:
            markdown.append(format_wave_26_markdown(report))

    if args.suite in {"full", "wave27"}:
        from benchmarks.suites.continuity import Waves27RuntimeHarnessV3, format_wave_27_markdown

        report = Waves27RuntimeHarnessV3.run_all_phases()
        reports["wave27"] = report
        if not args.json:
            markdown.append(format_wave_27_markdown(report))

    passed = all(
        getattr(report, "passed", getattr(report, "all_passed", False))
        for report in reports.values()
    )
    if args.json:
        suites_payload = {
            key: (report.to_dict() if hasattr(report, "to_dict") else asdict(report))
            for key, report in reports.items()
        }
        print(_dumps_strict({"passed": passed, "suites": suites_payload}), file=stdout)
    else:
        stdout.write("\n".join(markdown))
    return 0 if passed else 1


def _inspect_incident(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    from torad_tpu.observability.flight import verify_and_load_incident_bundle

    try:
        bundle = verify_and_load_incident_bundle(args.bundle_path.read_bytes())
        events, anomalies = bundle["events"], bundle["anomalies"]
        redacted = bundle["stats"]["redacted_field_attempts"]
        if not (isinstance(events, list) and isinstance(anomalies, list) and type(redacted) is int and redacted >= 0):
            raise ValueError("invalid incident bundle summary")
        findings = [(item["code"], item["severity"]) for item in anomalies]
        if not all(isinstance(code, str) and isinstance(severity, str) for code, severity in findings):
            raise ValueError("invalid incident bundle anomalies")
    except (OSError, ValueError) as exc:
        print(f"inspect-incident: {exc}", file=stderr)
        return 1
    except (KeyError, TypeError):
        print("inspect-incident: invalid incident bundle summary", file=stderr)
        return 1

    if args.json:
        print(_dumps_strict(bundle), file=stdout)
    else:
        print(f"version: {bundle['version']}\ncrc32_hex: {bundle['crc32_hex']}\n"
              f"events: {len(events)}\nredacted_field_attempts: {redacted}", file=stdout)
        print("anomalies:" if findings else "anomalies: none", file=stdout)
        for code, severity in findings:
            print(f"  - {code!r} ({severity!r})", file=stdout)
    return 0


def _warm_state_info(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    from torad_tpu.engine.sessions.checkpoint import CrossUpgradeWarmStateBundleV3

    try:
        secret = None
        if args.hmac_secret_env is not None:
            value = os.environ.get(args.hmac_secret_env)
            if not value:
                raise PermissionError("HMAC key environment variable is unset or empty")
            secret = os.fsencode(value)
        summary = CrossUpgradeWarmStateBundleV3.inspect_file(
            args.bundle_path, hmac_secret=secret,
        )
    except PermissionError as exc:
        print(f"warm-state-info: {exc}", file=stderr)
        return 3
    except (OSError, ValueError) as exc:
        print(f"warm-state-info: {exc}", file=stderr)
        return 1

    print(f"pins_restored: {summary.pins_restored}\n"
          f"turn_entries_restored: {summary.turn_entries_restored}\n"
          f"tenant_spans_restored: {summary.tenant_spans_restored}\n"
          f"total_tokens_restored: {summary.total_tokens_restored}", file=stdout)
    return 0


def _simulate_capacity(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    from tools.capacity import run_capacity_study

    try:
        study = run_capacity_study(
            preset=args.preset,
            trace_path=args.trace,
            min_slo_attainment=args.min_slo,
            ttft_slo_ms=args.ttft_slo_ms,
            itl_slo_ms=args.itl_slo_ms,
            anchor_hourly_usd=args.anchor_hourly_usd,
            spot_hourly_usd=args.spot_hourly_usd,
            seed=args.seed,
        )
    except (OSError, ValueError) as exc:
        print(f"simulate-capacity: {exc}", file=stderr)
        return 1

    if args.json:
        print(_dumps_strict(study), file=stdout)
    else:
        stdout.write(study["markdown"])
        if not study["markdown"].endswith("\n"):
            stdout.write("\n")
        print(
            f"recommended_config: {study['recommended_config']}\n"
            f"meets_slo_target: {study['meets_slo_target']}",
            file=stdout,
        )
    return 0


def run_fleet_ops_command(
    argv: Sequence[str],
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    uvicorn_run_fn: Callable[..., Any] | None = None,
) -> int:
    """Run a fleet command and return its process exit code."""
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    parser = _build_parser(out, err)
    try:
        first = next((index for index, arg in enumerate(argv) if arg), len(argv))
        args = parser.parse_args(argv[first:])
        if args.command == "gateway":
            if len(dict(args.replica)) != len(args.replica):
                parser.error("--replica names must be unique")
            if not isfinite(args.poll_interval_s) or args.poll_interval_s < 0:
                parser.error("--poll-interval-s must be finite and nonnegative")
            if args.max_failover_attempts < 0:
                parser.error("--max-failover-attempts must be nonnegative")
            if not 0 <= args.port <= 65535:
                parser.error("--port must be in 0..65535")
            if args.api_key == "":
                parser.error("--api-key must not be empty")
        if args.command == "e2e-check" and args.num_agents < 1:
            parser.error("--num-agents must be positive")
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        print(exc.code, file=err)
        return 1

    if args.command == "gateway":
        return _serve_gateway(args, uvicorn_run_fn)
    if args.command == "e2e-check":
        return _e2e_check(args, out)
    if args.command == "inspect-incident":
        return _inspect_incident(args, out, err)
    if args.command == "simulate-capacity":
        return _simulate_capacity(args, out, err)
    return _warm_state_info(args, out, err)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    raise SystemExit(run_fleet_ops_command(sys.argv[1:]))
