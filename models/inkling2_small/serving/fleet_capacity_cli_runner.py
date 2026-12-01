# cython: annotation_typing=False
"""Load or synthesize traces and compare standard v5p-8 fleet topologies."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict
from io import StringIO
import json
import math
from pathlib import Path
import random
from typing import Any

from .fleet_capacity_replay_simulator import (
    DiscreteEventFleetSimulatorV3,
    FleetTopologyConfigV3,
    SimulatedRequestSpec,
    format_simulation_comparison_markdown,
)


WORKLOAD_PRESETS: tuple[str, ...] = ("coding-swarm-16", "mixed-interactive-64", "rag-250k-burst")
_KIB = 1024
_TRACE_FIELDS = ("arrival_ms", "tenant_id", "prefix_key", "prompt_tokens", "cached_prefix_tokens", "output_tokens")


def _coding_swarm(rng: random.Random, duration_s: float) -> list[SimulatedRequestSpec]:
    # Four workspaces, four agents per workspace. The suffix is at most one
    # quarter of the shared prefix, so >=80% of a warm turn is reusable.
    bases = [rng.randint(16, 76) * _KIB for _ in range(4)]
    trace = []
    for agent in range(16):
        repo = agent % len(bases)
        base = bases[repo]
        at = rng.random() * min(0.4, duration_s / 2)
        turn = 0
        while at < duration_s:
            prompt = base + rng.randint(256, base // 4)
            trace.append(SimulatedRequestSpec(
                at * 1_000, f"coding-agent-{agent:02d}", f"shared-repo-{repo}",
                prompt, base if turn else 0, rng.randint(128, 384),
            ))
            # Most turns return from brief tools; occasional builds take longer.
            at += rng.uniform(8, 20) if rng.random() < 0.2 else rng.uniform(2.5, 9.5)
            turn += 1
    return trace


def _mixed_interactive(rng: random.Random, duration_s: float) -> list[SimulatedRequestSpec]:
    trace = []
    for tenant in range(64):
        tool_lane = tenant % 3 == 0
        base = rng.randint(2, 24) * _KIB
        at = rng.random() * min(5.0, duration_s / 2)
        first = True
        while at < duration_s:
            suffix = rng.randint(512, 8 * _KIB) if tool_lane else rng.randint(128, 3 * _KIB)
            trace.append(SimulatedRequestSpec(
                at * 1_000, f"interactive-{tenant:02d}", f"conversation-{tenant:02d}",
                base + suffix, 0 if first else base, rng.randint(64, 256),
            ))
            first = False
            mean_pause = 12.0 if tool_lane else 19.0
            at += max(0.05, rng.expovariate(1.0 / mean_pause))
    return trace


def _rag_burst(rng: random.Random, duration_s: float) -> list[SimulatedRequestSpec]:
    trace = []
    documents: list[int] = []
    burst = 0.0
    while burst < duration_s:
        spread = min(0.25, (duration_s - burst) / 2)
        offsets = sorted(rng.random() * spread for _ in range(rng.randint(6, 10)))
        for offset in offsets:
            # Most documents are cold. On reuse, never claim more than the
            # stable document prefix; each retrieval request adds a new suffix.
            reused = bool(documents) and rng.random() < 0.17
            if reused:
                doc = rng.randrange(len(documents))
            else:
                doc = len(documents)
                documents.append(rng.randint(64, 144) * _KIB)
            base = documents[doc]
            trace.append(SimulatedRequestSpec(
                (burst + offset) * 1_000, f"rag-team-{rng.randrange(5)}", f"document-{doc}",
                base + rng.randint(2 * _KIB, 48 * _KIB), base if reused else 0, rng.randint(64, 192),
            ))
        burst += rng.uniform(9.0, 14.0)
    return trace


def build_preset_trace(preset_name: str, *, seed: int = 42, duration_s: float = 60.0) -> list[SimulatedRequestSpec]:
    """Generate seeded arrivals in the half-open window [0, duration_s)."""
    generators = {
        WORKLOAD_PRESETS[0]: _coding_swarm,
        WORKLOAD_PRESETS[1]: _mixed_interactive,
        WORKLOAD_PRESETS[2]: _rag_burst,
    }
    if preset_name not in generators:
        raise ValueError(f"unknown workload preset; choose from {', '.join(WORKLOAD_PRESETS)}")
    if not math.isfinite(duration_s * 1_000) or duration_s <= 0:
        raise ValueError("duration_s must be positive, finite, and representable in milliseconds")
    trace = generators[preset_name](random.Random(seed), duration_s)
    return sorted(trace, key=lambda request: request.arrival_ms)


def _reject_json_constant(value: str):
    raise ValueError("JSON numbers must be finite")


def _finite_nonnegative(value: Any, field: str) -> float:
    if type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            number = math.inf
        if math.isfinite(number) and number >= 0:
            return number
    raise ValueError(f"{field} must be a finite nonnegative number")


def _identifier(value: Any, field: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        requirement = "a string" if allow_empty else "a nonempty string"
        raise ValueError(f"{field} must be {requirement}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{field} must be valid UTF-8 text") from None
    return value


def _row_request(row: Any) -> SimulatedRequestSpec:
    if not isinstance(row, dict):
        raise ValueError("request must be a JSON object")
    missing = [field for field in _TRACE_FIELDS if field not in row]
    if missing:
        raise ValueError(f"missing required field(s): {', '.join(missing)}")
    arrival = _finite_nonnegative(row["arrival_ms"], "arrival_ms")
    tenant = _identifier(row["tenant_id"], "tenant_id")
    prefix = _identifier(row["prefix_key"], "prefix_key", allow_empty=True)
    for name, minimum in (("prompt_tokens", 0), ("cached_prefix_tokens", 0), ("output_tokens", 1)):
        if type(row[name]) is not int or row[name] < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    prompt, cached, output = (row[name] for name in _TRACE_FIELDS[3:])
    if cached > prompt:
        raise ValueError("cached_prefix_tokens cannot exceed prompt_tokens")
    return SimulatedRequestSpec(arrival, tenant, prefix, prompt, cached, output)


def _parse_lines(lines: Iterable[str | bytes]) -> list[SimulatedRequestSpec]:
    trace = []
    for line_no, raw in enumerate(lines, start=1):
        try:
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            if line.strip():
                trace.append(_row_request(json.loads(line, parse_constant=_reject_json_constant)))
        except UnicodeDecodeError:
            raise ValueError(f"line {line_no}: invalid UTF-8") from None
        except (json.JSONDecodeError, RecursionError):
            raise ValueError(f"line {line_no}: malformed JSON") from None
        except ValueError as exc:
            raise ValueError(f"line {line_no}: {exc}") from None
    return trace


def parse_trace_jsonl(text: str) -> list[SimulatedRequestSpec]:
    """Read JSONL text, keeping its row order and physical line numbers."""
    return _parse_lines(StringIO(text))


def load_trace_jsonl(jsonl_text_or_path: str | Path) -> list[SimulatedRequestSpec]:
    """A Path is opened as a local file; a str is always JSONL text."""
    if isinstance(jsonl_text_or_path, Path):
        with jsonl_text_or_path.open("rb") as stream:
            return _parse_lines(stream)
    return parse_trace_jsonl(jsonl_text_or_path)


def build_default_candidate_topologies(
    *, anchor_hourly_usd: float = 16.80, spot_hourly_usd: float = 5.04,
) -> tuple[FleetTopologyConfigV3, ...]:
    """Use page capacities to represent the INT8 and hybrid INT4 KV layouts."""
    anchor = _finite_nonnegative(anchor_hourly_usd, "anchor_hourly_usd")
    spot = _finite_nonnegative(spot_hourly_usd, "spot_hourly_usd")
    return tuple(
        FleetTopologyConfigV3(
            name, anchor_replicas=anchors, spot_replicas=spots, hbm_kv_pages_per_replica=pages,
            draft_depth=depth, anchor_hourly_usd=anchor, spot_hourly_usd=spot,
        )
        for name, anchors, spots, pages, depth in (
            ("1x-anchor-int8-plain", 1, 0, 1280, 0),
            ("1x-anchor-int4-dspark", 1, 0, 2400, 7),
            ("1x-anchor-2x-spot-int4-dspark", 1, 2, 2400, 7),
            ("3x-anchor-int4-dspark", 3, 0, 2400, 7),
        )
    )


def run_capacity_study(
    *,
    preset: str | None = "coding-swarm-16",
    trace_path: Path | None = None,
    min_slo_attainment: float = 0.95,
    ttft_slo_ms: float = 1500.0,
    itl_slo_ms: float = 250.0,
    anchor_hourly_usd: float = 16.80,
    spot_hourly_usd: float = 5.04,
    seed: int = 42,
) -> dict[str, Any]:
    """Rank four topologies; an explicit file takes precedence over the preset.

    The recommendation is the highest-ranked configuration, with a separate
    SLO verdict. An empty trace has no recommendation, and a cost without
    goodput is JSON null rather than a nonstandard Infinity literal.
    """
    if trace_path is not None:
        trace = load_trace_jsonl(trace_path)
    elif preset is not None:
        trace = build_preset_trace(preset, seed=seed)
    else:
        raise ValueError("a preset or trace path is required")

    simulator = DiscreteEventFleetSimulatorV3(ttft_slo_ms=ttft_slo_ms, itl_slo_ms=itl_slo_ms)
    configs = build_default_candidate_topologies(anchor_hourly_usd=anchor_hourly_usd, spot_hourly_usd=spot_hourly_usd)
    ranked = simulator.rank_configurations(configs, trace, min_slo_attainment=min_slo_attainment)
    reports = [
        {field: None if isinstance(value, float) and not math.isfinite(value) else value
         for field, value in asdict(report).items()}
        for report in ranked
    ]
    best = ranked[0] if trace else None
    return {
        "recommended_config": best.config_name if best is not None else None,
        "meets_slo_target": best is not None and best.slo_attainment_ratio >= min_slo_attainment,
        "trace_request_count": len(trace),
        "ranked_reports": reports,
        "markdown": format_simulation_comparison_markdown(ranked),
    }
