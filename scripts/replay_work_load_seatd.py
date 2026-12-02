#!/usr/bin/env python3
"""Replay work's live TPU serving workload on real Claude Code sessions via seatd.

Reproduces the concurrent workload captured in `perf-snapshot-2026-12-01.zip`
(hot 250K rapid-fire tool loops, parked 220K continuation, cold 8.6K prompt,
68K/50K long coding completions, warm 9K turns, and heavy cold prefill) using
real Claude Code seats connected through Splice's door to `127.0.0.1:8104`,
while continuously scraping `/metrics` & `/health` to expose any kernel,
scheduler, prefill, decode, or host-CPU bottleneck.

Usage:
  # Validate corpus, transcript seeding, snapshot parsing, and seatd plan (no TPU needed)
  python3 scripts/replay_work_load_seatd.py --dry-run

  # Fast 2-minute sanity replay on live :8104
  python3 scripts/replay_work_load_seatd.py --mode quick

  # Full work-scale 250K concurrent replay on live :8104
  python3 scripts/replay_work_load_seatd.py --mode full \
    --snapshot /home/marcos/Downloads/perf-snapshot-2026-12-01.zip
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from typing import Any
import urllib.error
from urllib.parse import urlparse
import urllib.request
import uuid
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.claude_code_workload import stdlib_chunks

DEFAULT_SERVER_URL = "http://127.0.0.1:8104"
DEFAULT_SPLICE_MODEL = "claude-inkling-tpu--Inkling-2-Small-abliterated-W4A8-TPU"
DEFAULT_WORK_LABEL = "tpu-work-replay"
DEFAULT_SEAT_GROUP = ""
DEFAULT_SNAPSHOT_PATH = Path.home() / "Downloads" / "perf-snapshot-2026-12-01.zip"
CLAUDE_VERSION_TAG = "2.1.334"
ALLOWED_READONLY_TOOLS = "Read,Grep,Glob"
DISALLOWED_MUTATING_TOOLS = "Edit,MultiEdit,Write,NotebookEdit,Bash,WebFetch,WebSearch,Task,Agent"
# Match splice.toml [providers.inkling-tpu] context_window so 250K lanes are not auto-compacted at 200K.
TARGET_CONTEXT_WINDOW_TOKENS = 294_912
# Claude Code's base system prompt + tool definitions contribute ~16-18K tokens.
CLAUDE_CODE_OVERHEAD_TOKENS = 17_000
CHARS_PER_TOKEN_EST = 3.7


@dataclass(frozen=True)
class WorkBaseline:
    source: str
    binary_sha: str = "806d5c9"
    decode_tok_s: float = 62.1
    prefill_tok_s: float = 187.6
    dspark_avg_accepted: float = 3.517
    cold_9k_ttft_ms: float = 199_056.0
    parked_220k_ttft_ms: float = 191_995.0
    hot_250k_ttft_p50_ms: float = 1_514.0
    ttft_p50_ms: float = 2_585.9
    ttft_p95_ms: float = 232_245.1
    ttft_max_ms: float = 336_280.7
    tpot_p50_ms: float = 26.1
    max_itl_p95_ms: float = 19_868.3
    max_itl_max_ms: float = 21_148.5
    prefix_hit_rate: float = 0.972
    heavy_admission_deferrals: int = 47_804
    host_only_pages: int = 504
    rss_gb: float = 106.5


@dataclass(frozen=True)
class LaneSpec:
    name: str
    seat_name: str
    role: str  # "hot_burst" | "parked_victim" | "cold_victim" | "mid_decode" | "long_decode" | "warm_short" | "cold_heavy" | "disconnect"
    target_total_tokens: int
    seeded_history_tokens: int
    start_delay_s: float
    turns: int
    inter_turn_pause_s: float
    inline_prompt_tokens: int = 0
    warmup_needed: bool = False
    interrupt_after_s: float | None = None
    expected_output_hint: str = "concise"


@dataclass
class TurnMetric:
    turn_idx: int
    phase: str
    started_at: float
    ended_at: float
    wall_ms: float
    ok: bool
    reply_chars: int = 0
    error: str = ""
    reply_preview: str = ""


@dataclass
class LaneResult:
    name: str
    seat_name: str
    role: str
    session_id: str
    transcript_path: str
    seeded_tokens_est: int
    target_total_tokens: int = 0
    inline_prompt_tokens: int = 0
    expected_turns: int = 0
    warmup_turns: list[TurnMetric] = field(default_factory=list)
    storm_turns: list[TurnMetric] = field(default_factory=list)
    transcript_usage: list[dict[str, Any]] = field(default_factory=list)
    tool_calls_observed: int = 0
    read_tool_calls: int = 0
    failed_tool_results: int = 0
    min_prompt_tokens: int = 0
    max_prompt_tokens: int = 0
    max_uncached_prompt_tokens: int = 0
    total_uncached_input_tokens: int = 0
    compact_boundaries: int = 0
    compact_pre_tokens: int = 0
    total_output_tokens: int = 0
    observed_models: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class MetricsSample:
    ts: float
    elapsed_s: float
    scrape_ms: float
    health_ok: bool
    health_status: int
    metrics: dict[str, Any]
    chip0_hbm_gib: float = 0.0
    metrics_ok: bool = True


def encode_claude_project_dir(work_dir: Path) -> Path:
    """Match Claude Code's ~/.claude/projects/<encoded-cwd> directory naming."""
    slug = re.sub(r"[^A-Za-z0-9-]", "-", str(work_dir.resolve()))
    return Path.home() / ".claude" / "projects" / slug


def parse_work_snapshot(snapshot_path: Path | None) -> WorkBaseline:
    """Extract live baseline metrics from work's perf-snapshot zip if available."""
    if snapshot_path is None or not snapshot_path.is_file():
        return WorkBaseline(source="builtin-dec1-snapshot-defaults")
    try:
        with zipfile.ZipFile(snapshot_path) as zf:
            names = {Path(n).name: n for n in zf.namelist()}
            m1 = json.loads(zf.read(names["metrics-1.json"]).decode("utf-8"))
            m2 = json.loads(zf.read(names["metrics-2.json"]).decode("utf-8"))
            csv_text = zf.read(names["gateway-last20.csv"]).decode("utf-8")
            rows = list(csv.DictReader(io.StringIO(csv_text)))
    except Exception:
        return WorkBaseline(source=f"fallback-defaults (unreadable: {snapshot_path})")

    dt_s = 14.0
    t1 = m1.get("slo", {}).get("now")
    t2 = m2.get("slo", {}).get("now")
    if isinstance(t1, (int, float)) and isinstance(t2, (int, float)) and t2 > t1:
        dt_s = float(t2 - t1)
    dec_tok_s = max(0.0, (m2.get("total_decode_tokens", 0) - m1.get("total_decode_tokens", 0)) / max(1.0, dt_s))
    pref_tok_s = max(0.0, (m2.get("total_prefill_tokens", 0) - m1.get("total_prefill_tokens", 0)) / max(1.0, dt_s))

    cold_ttfts = [float(r["ttft_ms"]) for r in rows if int(r["cached_tokens"]) == 0 and int(r["prompt_tokens"]) >= 4000]
    parked_ttfts = [
        float(r["ttft_ms"])
        for r in rows
        if 180_000 <= int(r["prompt_tokens"]) <= 235_000 and int(r["cached_tokens"]) >= 180_000
    ]
    hot_ttfts = sorted(
        float(r["ttft_ms"])
        for r in rows
        if int(r["prompt_tokens"]) >= 245_000 and int(r["cached_tokens"]) >= 245_000
    )
    slo = m2.get("slo", {})
    pc = m2.get("prefix_cache", {})
    tkv = pc.get("tiered_kv", {})
    sg = m2.get("prefill_storm_guard", {})

    return WorkBaseline(
        source=str(snapshot_path),
        decode_tok_s=round(dec_tok_s, 1),
        prefill_tok_s=round(pref_tok_s, 1),
        dspark_avg_accepted=float(m2.get("dspark_avg_accepted_per_step", 3.517)),
        cold_9k_ttft_ms=max(cold_ttfts) if cold_ttfts else 199_056.0,
        parked_220k_ttft_ms=max(parked_ttfts) if parked_ttfts else 191_995.0,
        hot_250k_ttft_p50_ms=hot_ttfts[len(hot_ttfts) // 2] if hot_ttfts else 1_514.0,
        ttft_p50_ms=float(slo.get("ttft_ms", {}).get("p50", 2_585.9)),
        ttft_p95_ms=float(slo.get("ttft_ms", {}).get("p95", 232_245.1)),
        ttft_max_ms=float(slo.get("ttft_ms", {}).get("max", 336_280.7)),
        tpot_p50_ms=float(slo.get("tpot_ms", {}).get("p50", 26.1)),
        max_itl_p95_ms=float(slo.get("max_itl_ms", {}).get("p95", 19_868.3)),
        max_itl_max_ms=float(slo.get("max_itl_ms", {}).get("max", 21_148.5)),
        prefix_hit_rate=float(pc.get("hit_rate", 0.972)),
        heavy_admission_deferrals=int(sg.get("heavy_admission_deferrals", 47_804)),
        host_only_pages=int(tkv.get("host_only", 504)),
        rss_gb=106.5,
    )


def build_lane_specs(
    mode: str,
    *,
    seat_prefix: str = "torad-tpu-replay",
    hot_turns: int | None = None,
    with_disconnect: bool = False,
    with_cold_heavy: bool = True,
) -> list[LaneSpec]:
    """Construct concurrent Claude Code lanes mirroring work's gateway-last20.csv."""
    if mode == "chaos":
        # Real-world messy chaos scenario:
        #   - 3 steady sessions already generating smoothly (turns 1..4)
        #   - 4 simultaneous compactions burst at t=+12s (2 warm 200K + 2 cold 185K)
        #   - 1 cold 200K-deep resumed session slams in at t=+14s (NEVER pre-warmed!)
        #   - 5 simultaneous subagents spawn together at t=+16s (shared ~74K system prompt + distinct tasks)
        specs = [
            # 3 steady generating sessions (warmed in Phase 1, keep generating through chaos)
            LaneSpec("steady-1", f"{seat_prefix}-steady-1", "steady_gen", 115_000, 41_000, 0.0, hot_turns or 4, 1.0, warmup_needed=True, expected_output_hint="medium"),
            LaneSpec("steady-2", f"{seat_prefix}-steady-2", "steady_gen", 120_000, 46_000, 0.5, hot_turns or 4, 1.0, warmup_needed=True, expected_output_hint="medium"),
            LaneSpec("steady-3", f"{seat_prefix}-steady-3", "steady_gen", 110_000, 36_000, 1.0, hot_turns or 4, 1.0, warmup_needed=True, expected_output_hint="medium"),
            # 4 simultaneous compactions (2 warm + 2 cold deep contexts)
            LaneSpec("compact-1", f"{seat_prefix}-compact-1", "compaction", 205_000, 131_000, 12.0, 1, 0.0, warmup_needed=True, expected_output_hint="long"),
            LaneSpec("compact-2", f"{seat_prefix}-compact-2", "compaction", 195_000, 121_000, 12.0, 1, 0.0, warmup_needed=True, expected_output_hint="long"),
            LaneSpec("compact-3", f"{seat_prefix}-compact-3", "compaction", 185_000, 111_000, 12.2, 1, 0.0, warmup_needed=False, expected_output_hint="long"),
            LaneSpec("compact-4", f"{seat_prefix}-compact-4", "compaction", 180_000, 106_000, 12.4, 1, 0.0, warmup_needed=False, expected_output_hint="long"),
            # 1 cold 200K-deep resumed session (NEVER pre-warmed -> ~148K uncached conversation history / ~220K total!)
            LaneSpec("resume-200k-cold", f"{seat_prefix}-resume-200k-cold", "cold_resume_200k", 220_000, 148_000, 14.0, 1, 0.0, warmup_needed=False, expected_output_hint="medium"),
            # 5 simultaneous subagents bursting together (cold seats sharing ~74K system prompt + distinct slices)
            LaneSpec("subagent-1", f"{seat_prefix}-subagent-1", "subagent", 80_000, 0, 16.0, 1, 0.0, inline_prompt_tokens=4_500, warmup_needed=False, expected_output_hint="short"),
            LaneSpec("subagent-2", f"{seat_prefix}-subagent-2", "subagent", 80_000, 0, 16.0, 1, 0.0, inline_prompt_tokens=4_500, warmup_needed=False, expected_output_hint="short"),
            LaneSpec("subagent-3", f"{seat_prefix}-subagent-3", "subagent", 80_000, 0, 16.0, 1, 0.0, inline_prompt_tokens=4_500, warmup_needed=False, expected_output_hint="short"),
            LaneSpec("subagent-4", f"{seat_prefix}-subagent-4", "subagent", 80_000, 0, 16.0, 1, 0.0, inline_prompt_tokens=4_500, warmup_needed=False, expected_output_hint="short"),
            LaneSpec("subagent-5", f"{seat_prefix}-subagent-5", "subagent", 80_000, 0, 16.0, 1, 0.0, inline_prompt_tokens=4_500, warmup_needed=False, expected_output_hint="short"),
        ]
    elif mode == "quick":
        specs = [
            LaneSpec("hot-100k", f"{seat_prefix}-hot-100k", "hot_burst", 96_000, 22_000, 0.0, hot_turns or 4, 1.0, warmup_needed=True, expected_output_hint="short"),
            LaneSpec("parked-90k", f"{seat_prefix}-parked-90k", "parked_victim", 90_000, 16_000, 3.0, 1, 0.0, inline_prompt_tokens=1_500, warmup_needed=True, expected_output_hint="medium"),
            LaneSpec("mid-82k", f"{seat_prefix}-mid-82k", "mid_decode", 82_000, 8_000, 0.5, 2, 1.0, warmup_needed=True, expected_output_hint="medium"),
            LaneSpec("mid-78k", f"{seat_prefix}-mid-78k", "long_decode", 78_000, 4_000, 1.0, 1, 0.0, warmup_needed=True, expected_output_hint="long"),
            LaneSpec("cold-9k", f"{seat_prefix}-cold-9k", "cold_victim", 83_000, 0, 4.0, 1, 0.0, inline_prompt_tokens=8_600, warmup_needed=False, expected_output_hint="short"),
        ]
        if with_cold_heavy:
            specs.append(
                LaneSpec("cold-heavy", f"{seat_prefix}-cold-heavy", "cold_heavy", 92_000, 0, 6.0, 1, 0.0, inline_prompt_tokens=18_000, warmup_needed=False, expected_output_hint="short")
            )
    else:
        # Calibrated to real Claude Code (~74K base prompt + repo/skill reminders):
        # 176K seeded -> ~250K hot burst, 144K seeded -> ~220K parked victim (matching work's gateway-last20.csv).
        specs = [
            LaneSpec("hot-250k", f"{seat_prefix}-hot-250k", "hot_burst", 250_000, 176_000, 0.0, hot_turns or 8, 1.5, warmup_needed=True, expected_output_hint="short"),
            LaneSpec("parked-220k", f"{seat_prefix}-parked-220k", "parked_victim", 220_000, 144_000, 4.0, 1, 0.0, inline_prompt_tokens=1_850, warmup_needed=True, expected_output_hint="medium"),
            LaneSpec("mid-110k", f"{seat_prefix}-mid-110k", "mid_decode", 110_000, 36_000, 0.5, 2, 1.5, warmup_needed=True, expected_output_hint="medium"),
            LaneSpec("mid-95k", f"{seat_prefix}-mid-95k", "long_decode", 95_000, 21_000, 1.0, 1, 0.0, warmup_needed=True, expected_output_hint="long"),
            LaneSpec("warm-75k", f"{seat_prefix}-warm-75k", "warm_short", 75_000, 2_000, 2.0, 2, 2.0, warmup_needed=True, expected_output_hint="short"),
            LaneSpec("cold-9k", f"{seat_prefix}-cold-9k", "cold_victim", 83_000, 0, 5.0, 1, 0.0, inline_prompt_tokens=8_650, warmup_needed=False, expected_output_hint="short"),
        ]
        if with_cold_heavy:
            specs.append(
                LaneSpec("cold-heavy", f"{seat_prefix}-cold-heavy", "cold_heavy", 112_000, 0, 9.0, 1, 0.0, inline_prompt_tokens=38_000, warmup_needed=False, expected_output_hint="short")
            )
    if with_disconnect:
        specs.append(
            LaneSpec("disconnect", f"{seat_prefix}-disconnect", "disconnect", 22_000, 0, 7.0, 1, 0.0, inline_prompt_tokens=4_000, warmup_needed=False, interrupt_after_s=4.5, expected_output_hint="long")
        )
    return specs


def prepare_sandbox_corpus(sandbox_dir: Path, chunks: list[tuple[str, str]]) -> dict[str, Any]:
    """Write deterministic real Python stdlib files + cold/parked bundles into an isolated temp dir."""
    corpus_dir = sandbox_dir / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    small_files: list[Path] = []
    stride = max(1, len(chunks) // 24)
    for idx in range(24):
        chunk_idx = (idx * stride) % len(chunks)
        label, body = chunks[chunk_idx]
        fpath = corpus_dir / f"module_{idx:02d}.py"
        header = f"# Replay corpus file {idx:02d} (source: {label})\n"
        fpath.write_text(header + body, encoding="utf-8")
        small_files.append(fpath)

    # Large read-target bundles so Claude Code ingests 9K / 38K / 1.85K via real Read tool calls
    # (avoids multi-100KB PTY pastes while hitting exact work prefill token sizes).
    parked_diff = corpus_dir / "parked_diff_1850tok.py"
    parked_diff.write_text(build_inline_code_excerpt(chunks, 1_850, lane_seed=901), encoding="utf-8")

    cold_9k = corpus_dir / "cold_9k_bundle.py"
    cold_9k.write_text(build_inline_code_excerpt(chunks, 8_650, lane_seed=501), encoding="utf-8")

    cold_heavy_parts: list[Path] = []
    for p_idx in range(4):
        part_path = corpus_dir / f"cold_heavy_part_{p_idx}.py"
        part_path.write_text(
            build_inline_code_excerpt(chunks, 9_500, lane_seed=701 + p_idx * 17),
            encoding="utf-8",
        )
        cold_heavy_parts.append(part_path)

    return {
        "corpus_dir": corpus_dir,
        "small_files": small_files,
        "parked_diff": parked_diff,
        "cold_9k": cold_9k,
        "cold_heavy_parts": cold_heavy_parts,
    }


def build_inline_code_excerpt(
    chunks: list[tuple[str, str]],
    target_tokens: int,
    *,
    lane_seed: int,
) -> str:
    """Build a deterministic non-repeating code snippet sized to ~target_tokens."""
    if target_tokens <= 0:
        return ""
    target_chars = int(target_tokens * CHARS_PER_TOKEN_EST)
    start = (lane_seed * 73) % len(chunks)
    parts: list[str] = []
    total_chars = 0
    i = 0
    while total_chars < target_chars:
        label, body = chunks[(start + i) % len(chunks)]
        piece = f"\n--- FILE {i:03d}: {label} (lane={lane_seed}) ---\n{body}"
        parts.append(piece)
        total_chars += len(piece)
        i += 1
    return "".join(parts)[:target_chars]


def write_seeded_claude_transcript(
    transcript_path: Path,
    *,
    session_id: str,
    cwd: Path,
    model_id: str,
    target_history_tokens: int,
    chunks: list[tuple[str, str]],
    corpus_files: list[Path],
    lane_seed: int,
) -> int:
    """Write a schema-valid Claude Code JSONL transcript with realistic Read tool turns.

    Returns the estimated token count written into the seeded transcript.
    """
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    target_chars = max(0, int(target_history_tokens * CHARS_PER_TOKEN_EST))
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    entries: list[dict[str, Any]] = []
    parent_uuid: str | None = None

    def append_entry(entry_type: str, message: dict[str, Any]) -> None:
        nonlocal parent_uuid
        uid = str(uuid.uuid4())
        entries.append(
            {
                "parentUuid": parent_uuid,
                "isSidechain": False,
                "userType": "external",
                "cwd": str(cwd),
                "sessionId": session_id,
                "version": CLAUDE_VERSION_TAG,
                "entrypoint": "cli",
                "type": entry_type,
                "message": message,
                "uuid": uid,
                "timestamp": now_iso,
            }
        )
        parent_uuid = uid

    append_entry(
        "user",
        {
            "role": "user",
            "content": (
                f"You are auditing Python stdlib modules in {corpus_files[0].parent} "
                f"(replay lane {lane_seed}). Read the assigned slices and remember key functions."
            ),
        },
    )

    written_chars = 200
    start = (lane_seed * 131) % len(chunks)
    step = 0
    while written_chars < target_chars:
        # Pack 4 chunks (~8-12 KB) per Read tool_result so 235K tokens takes ~85 turns, not 1000.
        batch_parts: list[str] = []
        for sub in range(4):
            label, body = chunks[(start + step * 4 + sub) % len(chunks)]
            batch_parts.append(f"# [{lane_seed}:{step}:{sub}] {label}\n{body}")
        payload = "\n".join(batch_parts)
        remaining = target_chars - written_chars
        if len(payload) > remaining + 512:
            payload = payload[: max(256, remaining)]
        tid = f"toolu_replay_{lane_seed}_{step:04d}"
        fpath = str(corpus_files[step % len(corpus_files)])
        append_entry(
            "assistant",
            {
                "id": f"msg_replay_{lane_seed}_{step:04d}a",
                "type": "message",
                "role": "assistant",
                "model": model_id,
                "content": [
                    {
                        "type": "tool_use",
                        "id": tid,
                        "name": "Read",
                        "input": {"file_path": fpath, "offset": step * 64 + 1, "limit": 256},
                    }
                ],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 200, "output_tokens": 32},
            },
        )
        append_entry(
            "user",
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tid,
                        "content": payload,
                        "is_error": False,
                    }
                ],
            },
        )
        written_chars += len(payload) + 220
        step += 1

    append_entry(
        "assistant",
        {
            "id": f"msg_replay_{lane_seed}_done",
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Finished reading {step} slices for replay lane {lane_seed}. "
                        "Ready for follow-up questions and targeted file inspections."
                    ),
                }
            ],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": int(written_chars / CHARS_PER_TOKEN_EST), "output_tokens": 24},
        },
    )

    with transcript_path.open("w", encoding="utf-8") as fh:
        for obj in entries:
            fh.write(json.dumps(obj, separators=(",", ":")) + "\n")
    return int(written_chars / CHARS_PER_TOKEN_EST)


def build_seatd_commands(
    spec: LaneSpec,
    *,
    work_dir: Path,
    model_selector: str,
    session_id: str,
    work_label: str,
    seat_group: str = "",
    effort: str = "high",
    resume_seeded: bool = False,
    add_dir: Path | None = None,
    if_absent: bool = True,
) -> tuple[list[str], list[str]]:
    """Build `(declare_cmd, launch_cmd)` for a real Claude Code seat via seatd.

    Uses `seatd declare --if-absent` + `seatd resume --session <id>` for seeded
    transcripts (so seatd passes `--resume <id>` without injecting a conflicting
    `--session-id`, and never collides with another active run), and `seatd declare`
    + `seatd start` for cold lanes. Disables unrelated MCP servers via
    `--strict-mcp-config`, grants read-only access to the sandbox corpus via
    `--add-dir` + `--allowedTools Read,Grep,Glob`, and sets
    `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to match splice.toml's 294,912-token window.
    """
    env_ctx = f"CLAUDE_CODE_MAX_CONTEXT_TOKENS={TARGET_CONTEXT_WINDOW_TOKENS}"
    declare_cmd = [
        "seatd",
        "declare",
        spec.seat_name,
        "--provider",
        "claude",
        "--work-dir",
        str(work_dir),
        "--model",
        model_selector,
        "--effort",
        effort,
        "--work",
        work_label,
        "--env",
        env_ctx,
        "--json",
    ]
    if if_absent:
        declare_cmd.append("--if-absent")
    if seat_group:
        declare_cmd.extend(["--group", seat_group])
    if resume_seeded:
        declare_cmd.extend(["--harness-session", session_id])
    extra_args = [
        "--effort",
        effort,
        "--permission-mode",
        "default",
        "--allowedTools",
        ALLOWED_READONLY_TOOLS,
        "--disallowedTools",
        DISALLOWED_MUTATING_TOOLS,
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
    ]
    if add_dir is not None:
        extra_args.extend(["--add-dir", str(add_dir)])
    declare_cmd.append("--")
    declare_cmd.extend(extra_args)
    if resume_seeded:
        launch_cmd = ["seatd", "resume", spec.seat_name, "--session", session_id, "--json"]
    else:
        launch_cmd = ["seatd", "start", spec.seat_name, "--env", env_ctx, "--json"]
    return declare_cmd, launch_cmd


def _seatd_launch_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(TARGET_CONTEXT_WINDOW_TOKENS)
    return env


def _run_cmd(
    cmd: list[str],
    *,
    input_text: str | None = None,
    timeout: float = 60.0,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )


def _discover_seat_session_id(seat_name: str, launch_stdout: str = "") -> str | None:
    """Resolve the live Claude Code session UUID assigned by seatd."""
    for raw in (launch_stdout or "").splitlines():
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        res = obj.get("result")
        if isinstance(res, dict):
            for key in ("sessionId", "harnessSession", "session"):
                val = res.get(key)
                if isinstance(val, str) and len(val) >= 8 and val != "{session}":
                    return val
    st = _run_cmd(["seatd", "status", seat_name, "--json"], timeout=10.0)
    if st.returncode == 0:
        try:
            payload = json.loads(st.stdout.strip().splitlines()[-1])
            pid = int((payload.get("result", {}).get("process") or {}).get("pid", 0) or 0)
            if pid > 0:
                cmdline_path = Path(f"/proc/{pid}/cmdline")
                if cmdline_path.is_file():
                    args = [a for a in cmdline_path.read_bytes().decode("utf-8", errors="replace").split("\0") if a]
                    for flag in ("--session-id", "--resume"):
                        if flag in args:
                            idx = args.index(flag)
                            if idx + 1 < len(args) and args[idx + 1] != "{session}":
                                return args[idx + 1]
        except Exception:
            pass
    return None


def _normalize_url_origin(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "http").lower()
    host = (parsed.hostname or "").lower()
    if host in ("localhost", "::1"):
        host = "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, host, int(port)


def verify_seatd_routing(
    model_selector: str,
    server_url: str,
    *,
    splice_toml_path: Path | None = None,
) -> tuple[bool, str]:
    """Verify that the Splice provider for `model_selector` routes to the exact `server_url` host:port."""
    sel = model_selector.strip()
    if "--" not in sel:
        return False, f"model selector {sel!r} has no Splice provider prefix ('<provider>--<model>')"
    raw_provider = sel.split("--", 1)[0]
    provider = raw_provider[len("claude-") :] if raw_provider.startswith("claude-") else raw_provider
    cfg_path = splice_toml_path or (Path.home() / ".config" / "splice" / "splice.toml")
    if not cfg_path.is_file():
        return False, f"splice config not found at {cfg_path}"
    try:
        cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"failed to parse {cfg_path}: {exc}"
    providers = cfg.get("providers") or {}
    prov_cfg = providers.get(provider) or providers.get(raw_provider)
    if not isinstance(prov_cfg, dict) or not prov_cfg.get("base_url"):
        return False, f"provider {provider!r} not configured with base_url in {cfg_path}"
    base_url = str(prov_cfg["base_url"])
    if _normalize_url_origin(base_url) != _normalize_url_origin(server_url):
        return (
            False,
            f"routing mismatch: provider {provider!r} base_url={base_url!r} != --server-url={server_url!r}",
        )
    return True, f"provider {provider!r} base_url={base_url} matches {server_url}"


def _http_get_json(url: str, timeout: float = 5.0) -> tuple[int, float, dict[str, Any]]:
    t0 = time.perf_counter()
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return int(resp.status), elapsed_ms, json.loads(raw)
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            body = json.loads(exc.read().decode("utf-8", errors="replace"))
        except Exception:
            body = {"error": str(exc)}
        return int(exc.code), elapsed_ms, body
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return 0, elapsed_ms, {"error": str(exc)}


TERMINAL_STOP_REASONS = ("end_turn", "max_tokens", "stop_sequence")


def _extract_health_fields(
    h_code: int,
    h_body: dict[str, Any],
    m_body: dict[str, Any],
    metrics_ok: bool,
) -> tuple[bool, float]:
    """Evaluate health across both direct TPU `/health` and rig gatekeeper envelopes."""
    upstream = h_body.get("upstream") if isinstance(h_body.get("upstream"), dict) else {}
    h_basic = (
        h_code == 200
        and h_body.get("status") == "ok"
        and h_body.get("ready") is not False
    )

    def _resolve_flag(health_key: str, metrics_section: str) -> bool:
        if health_key in h_body and h_body[health_key] is not None:
            return bool(h_body[health_key])
        if health_key in upstream and upstream[health_key] is not None:
            return bool(upstream[health_key])
        if metrics_ok and isinstance(m_body.get(metrics_section), dict):
            sec = m_body[metrics_section]
            if "healthy" in sec and sec["healthy"] is not None:
                return bool(sec["healthy"])
        # Do not silently pass missing health flags when /metrics also failed.
        return metrics_ok

    wd_ok = _resolve_flag("watchdog_healthy", "hang_watchdog")
    can_ok = _resolve_flag("canary_healthy", "numerical_canary")
    hbm = (
        h_body.get("chip0_hbm_gib")
        if h_body.get("chip0_hbm_gib") is not None
        else upstream.get("chip0_hbm_gib")
    )
    if hbm is None and metrics_ok:
        hbm = m_body.get("chip0_hbm_gib")
    return (h_basic and wd_ok and can_ok), float(hbm or 0.0)


class LiveMetricsPoller:
    """Poll /health and /metrics on a fixed interval without interfering with seats."""

    def __init__(self, server_url: str, interval_s: float = 2.0) -> None:
        self.server_url = server_url.rstrip("/")
        self.interval_s = max(0.5, float(interval_s))
        self.samples: list[MetricsSample] = []
        self._stop = threading.Event()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="tpu-metrics-poller", daemon=True)

    def start(self) -> None:
        self._t0 = time.monotonic()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def sample_once(self) -> MetricsSample:
        h_code, _, h_body = _http_get_json(f"{self.server_url}/health", timeout=5.0)
        h_basic = (
            h_code == 200
            and isinstance(h_body, dict)
            and h_body.get("status") == "ok"
            and h_body.get("ready") is not False
        )
        if h_basic:
            m_code, m_ms, m_body = _http_get_json(f"{self.server_url}/metrics", timeout=10.0)
        else:
            m_code, m_ms, m_body = 0, 0.0, {"error": "skipped: health not ready"}
        metrics_ok = (
            m_code == 200
            and isinstance(m_body, dict)
            and isinstance(m_body.get("total_decode_tokens"), int)
            and isinstance(m_body.get("total_prefill_tokens"), int)
        )
        health_ok, hbm_gib = _extract_health_fields(
            h_code,
            h_body if isinstance(h_body, dict) else {},
            m_body if isinstance(m_body, dict) else {},
            metrics_ok,
        )
        now = time.monotonic()
        sample = MetricsSample(
            ts=time.time(),
            elapsed_s=round(now - self._t0, 2),
            scrape_ms=round(m_ms, 2),
            health_ok=health_ok,
            health_status=h_code,
            metrics=m_body if metrics_ok else {"http_status": m_code, "error": m_body},
            chip0_hbm_gib=hbm_gib,
            metrics_ok=metrics_ok,
        )
        self.samples.append(sample)
        return sample

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception:
                pass
            self._stop.wait(self.interval_s)


def _confirm_startup_dialog_if_present(seat_name: str, screen: str) -> bool:
    """Confirm Claude Code's folder-trust or startup modal if visible on screen."""
    for affirmative in ("Yes, I trust this folder", "Yes, I accept"):
        if affirmative not in screen:
            continue
        lines = screen.splitlines()
        selected_yes = any(("❯" in ln or ">" in ln) and affirmative in ln for ln in lines)
        keys = ["Enter"] if selected_yes else ["Down", "Enter"]
        _run_cmd(["seatd", "send-keys", seat_name, *keys], timeout=10.0)
        return True
    return False


def _sleep_cancelable(seconds: float, cancel_event: threading.Event | None) -> bool:
    """Sleep up to `seconds`; return True if cancelled."""
    if cancel_event is not None:
        return cancel_event.wait(max(0.0, seconds))
    time.sleep(max(0.0, seconds))
    return False


def _wait_seat_ready(
    seat_name: str,
    timeout_s: float = 90.0,
    *,
    cancel_event: threading.Event | None = None,
) -> tuple[bool, str]:
    """Wait for a freshly started Claude Code seat to clear startup dialogs and become idle."""
    deadline = time.monotonic() + float(timeout_s)
    last_confirm = 0.0
    last_state = "unknown"
    last_screen_tail = ""
    while time.monotonic() < deadline:
        if cancel_event is not None and cancel_event.is_set():
            return False, "cancelled"
        st = _run_cmd(["seatd", "status", seat_name, "--json"], timeout=10.0)
        state = "unknown"
        if st.returncode == 0 and st.stdout.strip():
            try:
                payload = json.loads(st.stdout.strip().splitlines()[-1])
                state = str(payload.get("result", {}).get("activity", {}).get("state", ""))
            except Exception:
                state = "unknown"
        last_state = state
        if state == "dead":
            return False, f"seat exited before becoming ready ({last_screen_tail})"

        scr = _run_cmd(["seatd", "read-screen", seat_name], timeout=10.0)
        screen = scr.stdout if scr.returncode == 0 else ""
        non_empty = [ln.strip() for ln in screen.splitlines() if ln.strip()]
        last_screen_tail = " | ".join(non_empty[-3:]) if non_empty else ""

        if "Yes, I trust this folder" in screen or "Yes, I accept" in screen:
            if time.monotonic() - last_confirm >= 2.0:
                if _confirm_startup_dialog_if_present(seat_name, screen):
                    last_confirm = time.monotonic()
            if _sleep_cancelable(0.8, cancel_event):
                return False, "cancelled"
            continue

        if state in ("idle", "waiting") and non_empty:
            return True, state
        if _sleep_cancelable(0.6, cancel_event):
            return False, "cancelled"
    return False, f"timeout waiting for ready (state={last_state}, screen={last_screen_tail})"


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, dict):
                txt = blk.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    return ""


def _parse_seatd_activity_state(stdout: str) -> tuple[str, str]:
    try:
        payload = json.loads(stdout.strip().splitlines()[-1])
        res = payload.get("result") or {}
        # `seatd wait --json` nests status under `result.status`; `seatd status --json` puts it at `result`.
        st = res.get("status") if isinstance(res.get("status"), dict) else res
        state = str((st.get("activity") or {}).get("state") or res.get("matched") or "")
        reply = str((st.get("lastAssistant") or {}).get("text", "") or "")
        return state, reply
    except Exception:
        return "", ""


def _count_completed_assistant_turns(transcript_path: Path) -> int:
    """Count unique live (non-seeded) assistant messages with a terminal stop_reason."""
    if not transcript_path.is_file():
        return 0
    stop_by_mid: dict[str, str] = {}
    for row_idx, ln in enumerate(transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()):
        if '"assistant"' not in ln:
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if obj.get("type") != "assistant":
            continue
        msg = obj.get("message")
        if not isinstance(msg, dict):
            continue
        mid = str(msg.get("id", ""))
        if mid.startswith("msg_replay_"):
            continue
        key = mid or f"row_{row_idx}"
        sr = msg.get("stop_reason")
        if isinstance(sr, str) and sr:
            stop_by_mid[key] = sr
    return sum(1 for sr in stop_by_mid.values() if sr in TERMINAL_STOP_REASONS)


def _inspect_marker_progress(transcript_path: Path, marker: str) -> tuple[bool, bool, bool, bool]:
    """Return `(marker_seen, active_nonterminal_stream, interrupt_recorded, terminal_completed)`.

    - `active_nonterminal_stream`: True only when the latest post-marker assistant
      message has `stop_reason is None` (actively streaming, never a finished `tool_use`).
    - `interrupt_recorded`: True when Claude Code recorded a post-marker user
      interruption entry (e.g. `[Request interrupted by user]`).
    - `terminal_completed`: True when any post-marker assistant message ended with
      a strictly terminal `stop_reason` (`end_turn`/`max_tokens`/`stop_sequence`).
    """
    if not transcript_path.is_file():
        return False, False, False, False
    marker_seen = False
    interrupt_recorded = False
    post_marker_stops: dict[str, str | None] = {}
    latest_mid: str | None = None
    for row_idx, ln in enumerate(transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()):
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        rec_type = obj.get("type")
        msg = obj.get("message")
        if not isinstance(msg, dict):
            continue
        if rec_type == "user":
            txt = _extract_content_text(msg.get("content"))
            if marker in txt:
                marker_seen = True
                interrupt_recorded = False
                post_marker_stops.clear()
                latest_mid = None
            elif marker_seen and "interrupted by user" in txt.lower():
                interrupt_recorded = True
        elif marker_seen and rec_type == "assistant":
            mid = str(msg.get("id", ""))
            if mid.startswith("msg_replay_"):
                continue
            key = mid or f"row_{row_idx}"
            latest_mid = key
            sr = msg.get("stop_reason")
            if key not in post_marker_stops or (isinstance(sr, str) and sr):
                post_marker_stops[key] = str(sr) if (isinstance(sr, str) and sr) else None
    active_nonterminal_stream = latest_mid is not None and post_marker_stops.get(latest_mid) is None
    terminal_completed = any(sr in TERMINAL_STOP_REASONS for sr in post_marker_stops.values())
    return marker_seen, active_nonterminal_stream, interrupt_recorded, terminal_completed


def _has_completed_reply_for_marker(transcript_path: Path, marker: str) -> tuple[bool, bool]:
    marker_seen, _, _, terminal_completed = _inspect_marker_progress(transcript_path, marker)
    return marker_seen, terminal_completed


def _count_compact_boundaries(transcript_path: Path) -> int:
    if not transcript_path.is_file():
        return 0
    count = 0
    for ln in transcript_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "compact_boundary" not in ln:
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if obj.get("type") == "system" and obj.get("subtype") == "compact_boundary":
            count += 1
    return count


def _send_turn_and_wait(
    seat_name: str,
    prompt_text: str,
    *,
    transcript_path: Path,
    phase: str,
    turn_idx: int,
    timeout_s: float = 300.0,
    interrupt_after_s: float | None = None,
    cancel_event: threading.Event | None = None,
    marker_override: str | None = None,
) -> TurnMetric:
    t0 = time.perf_counter()
    started = time.time()
    if cancel_event is not None and cancel_event.is_set():
        return TurnMetric(
            turn_idx=turn_idx,
            phase=phase,
            started_at=started,
            ended_at=time.time(),
            wall_ms=0.0,
            ok=False,
            error="cancelled before send",
        )
    is_compact_cmd = prompt_text.lstrip().startswith("/compact")
    pre_compact_count = _count_compact_boundaries(transcript_path) if is_compact_cmd else 0
    marker = marker_override or f"[replay-turn:{seat_name}:{phase}:{turn_idx}:{uuid.uuid4().hex[:8]}]"
    # Slash commands like `/compact` MUST start at byte 0 on a single line for Claude Code to execute them.
    tagged_prompt = f"{prompt_text.strip()} {marker}" if is_compact_cmd else f"{prompt_text}\n{marker}"
    send = _run_cmd(
        ["seatd", "send-message", seat_name, "--verbatim", "-"],
        input_text=tagged_prompt,
        timeout=30.0,
    )
    if send.returncode != 0:
        return TurnMetric(
            turn_idx=turn_idx,
            phase=phase,
            started_at=started,
            ended_at=time.time(),
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            ok=False,
            error=f"send-message failed ({send.returncode}): {send.stderr.strip() or send.stdout.strip()}",
        )

    if interrupt_after_s is not None and interrupt_after_s > 0:
        w_start = _run_cmd(
            ["seatd", "wait", seat_name, "--until", "working,dead", "--timeout", "20s", "--json"],
            timeout=25.0,
        )
        start_state, _ = _parse_seatd_activity_state(w_start.stdout)
        if w_start.returncode != 0 or start_state != "working":
            return TurnMetric(
                turn_idx=turn_idx,
                phase=phase,
                started_at=started,
                ended_at=time.time(),
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ok=False,
                error=f"disconnect lane did not enter working state (rc={w_start.returncode}, state={start_state})",
            )
        # Wait until the transcript confirms BOTH prompt delivery AND an active non-terminal stream (never a finished tool_use).
        stream_deadline = time.monotonic() + max(15.0, float(interrupt_after_s) * 3.0)
        marker_seen, has_stream, _, already_done = _inspect_marker_progress(transcript_path, marker)
        while not (marker_seen and has_stream) and not already_done and time.monotonic() < stream_deadline:
            if _sleep_cancelable(0.25, cancel_event):
                return TurnMetric(
                    turn_idx=turn_idx,
                    phase=phase,
                    started_at=started,
                    ended_at=time.time(),
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    ok=False,
                    error="cancelled before interrupt",
                )
            marker_seen, has_stream, _, already_done = _inspect_marker_progress(transcript_path, marker)
        if not marker_seen or not has_stream:
            return TurnMetric(
                turn_idx=turn_idx,
                phase=phase,
                started_at=started,
                ended_at=time.time(),
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ok=False,
                error=f"disconnect lane never observed delivered prompt + active non-terminal stream (marker={marker_seen}, stream={has_stream})",
            )
        if _sleep_cancelable(min(float(interrupt_after_s), 2.0), cancel_event):
            return TurnMetric(
                turn_idx=turn_idx,
                phase=phase,
                started_at=started,
                ended_at=time.time(),
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ok=False,
                error="cancelled before interrupt",
            )
        st_pre = _run_cmd(["seatd", "status", seat_name, "--json"], timeout=10.0)
        pre_state, _ = _parse_seatd_activity_state(st_pre.stdout)
        marker_seen, has_stream, _, already_done = _inspect_marker_progress(transcript_path, marker)
        if already_done or pre_state != "working" or not (marker_seen and has_stream):
            return TurnMetric(
                turn_idx=turn_idx,
                phase=phase,
                started_at=started,
                ended_at=time.time(),
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ok=False,
                error=f"turn was not actively streaming at interrupt time (state={pre_state}, marker={marker_seen}, stream={has_stream}, completed={already_done})",
            )
        intr = _run_cmd(["seatd", "interrupt", seat_name], timeout=10.0)
        if intr.returncode != 0:
            return TurnMetric(
                turn_idx=turn_idx,
                phase=phase,
                started_at=started,
                ended_at=time.time(),
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ok=False,
                error=f"seatd interrupt failed ({intr.returncode}): {intr.stderr.strip() or intr.stdout.strip()}",
            )
        w_end = _run_cmd(
            ["seatd", "wait", seat_name, "--until", "idle,waiting,dead", "--timeout", "30s", "--json"],
            timeout=35.0,
        )
        end_state, _ = _parse_seatd_activity_state(w_end.stdout)
        if w_end.returncode != 0 or end_state not in ("idle", "waiting"):
            return TurnMetric(
                turn_idx=turn_idx,
                phase=phase,
                started_at=started,
                ended_at=time.time(),
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ok=False,
                error=f"seat failed to recover to idle after interrupt (rc={w_end.returncode}, state={end_state})",
            )
        _, _, _, done_after = _inspect_marker_progress(transcript_path, marker)
        if done_after:
            return TurnMetric(
                turn_idx=turn_idx,
                phase=phase,
                started_at=started,
                ended_at=time.time(),
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ok=False,
                error="turn reached normal terminal completion despite interrupt",
            )
        return TurnMetric(
            turn_idx=turn_idx,
            phase=phase,
            started_at=started,
            ended_at=time.time(),
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            ok=True,
            reply_preview="[verified mid-stream interrupt]",
        )

    # Wait briefly for the seat to transition into working (skip if turn already completed).
    deadline = time.monotonic() + float(timeout_s)
    if is_compact_cmd:
        done_now = _count_compact_boundaries(transcript_path) > pre_compact_count
    else:
        _, done_now = _has_completed_reply_for_marker(transcript_path, marker)
    if not done_now:
        _run_cmd(
            ["seatd", "wait", seat_name, "--until", "working,dead", "--timeout", "4s", "--json"],
            timeout=10.0,
        )
    reply_text = ""
    state = ""
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return TurnMetric(
                turn_idx=turn_idx,
                phase=phase,
                started_at=started,
                ended_at=time.time(),
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ok=False,
                error="cancelled",
            )
        rem = deadline - time.monotonic()
        if rem <= 0:
            return TurnMetric(
                turn_idx=turn_idx,
                phase=phase,
                started_at=started,
                ended_at=time.time(),
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ok=False,
                error=(
                    "turn timed out waiting for real Claude Code compact_boundary"
                    if is_compact_cmd
                    else "turn timed out waiting for terminal assistant reply"
                ),
            )
        slice_s = max(1, min(15, int(rem)))
        wait = _run_cmd(
            ["seatd", "wait", seat_name, "--until", "idle,dead", "--timeout", f"{slice_s}s", "--json"],
            timeout=slice_s + 15.0,
        )
        if wait.returncode == 0:
            state, reply_text = _parse_seatd_activity_state(wait.stdout)
        elif wait.returncode != 5:  # 5 == WAIT_TIMEOUT on this short slice
            return TurnMetric(
                turn_idx=turn_idx,
                phase=phase,
                started_at=started,
                ended_at=time.time(),
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ok=False,
                error=f"wait error ({wait.returncode}): {wait.stderr.strip() or wait.stdout.strip()}",
            )
        else:
            state = "working"

        if is_compact_cmd:
            compact_done = _count_compact_boundaries(transcript_path) > pre_compact_count
            if state == "dead" or (state == "idle" and compact_done):
                break
        else:
            marker_seen, terminal_done = _has_completed_reply_for_marker(transcript_path, marker)
            if state == "dead" or (state == "idle" and marker_seen and terminal_done):
                break
        if _sleep_cancelable(0.4, cancel_event):
            return TurnMetric(
                turn_idx=turn_idx,
                phase=phase,
                started_at=started,
                ended_at=time.time(),
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                ok=False,
                error="cancelled",
            )

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    ok = state != "dead"
    return TurnMetric(
        turn_idx=turn_idx,
        phase=phase,
        started_at=started,
        ended_at=time.time(),
        wall_ms=wall_ms,
        ok=ok,
        reply_chars=len(reply_text),
        error="" if ok else "seat died during turn",
        reply_preview=reply_text[:160].replace("\n", " "),
    )


def parse_transcript_stats(transcript_path: Path, *, after_iso: str) -> dict[str, Any]:
    """Read deduplicated live API usages, unique tool calls, and failed tool results.

    Claude Code writes multiple JSONL rows with the same `message.id` (e.g. split
    thinking / tool_use / text chunks). We merge by `message.id` so each API call
    and tool_use ID is counted once.
    """
    if not transcript_path.is_file():
        return {
            "usages": [],
            "tool_calls": 0,
            "read_tool_calls": 0,
            "failed_tool_results": 0,
            "min_prompt_tokens": 0,
            "max_prompt_tokens": 0,
            "max_uncached_prompt_tokens": 0,
            "total_uncached_input_tokens": 0,
            "compact_boundaries": 0,
            "compact_pre_tokens": 0,
            "total_output_tokens": 0,
            "observed_models": [],
        }
    merged_msgs: dict[str, dict[str, Any]] = {}
    tool_names_by_id: dict[str, str] = {}
    failed_tool_ids: set[str] = set()
    observed_models: set[str] = set()
    compact_boundaries = 0
    compact_pre_tokens = 0

    for row_idx, ln in enumerate(transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()):
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        ts = str(obj.get("timestamp", ""))
        if ts < after_iso:
            continue
        rec_type = obj.get("type")
        if rec_type == "system" and obj.get("subtype") == "compact_boundary":
            compact_boundaries += 1
            meta = obj.get("compactMetadata")
            if isinstance(meta, dict):
                pre_t = int(meta.get("preTokens", 0) or 0)
                if pre_t > compact_pre_tokens:
                    compact_pre_tokens = pre_t
            continue
        msg = obj.get("message")
        if not isinstance(msg, dict):
            continue
        if rec_type == "user":
            content = msg.get("content")
            if isinstance(content, list):
                for blk_idx, blk in enumerate(content):
                    if isinstance(blk, dict) and blk.get("type") == "tool_result" and blk.get("is_error") is True:
                        tid = str(blk.get("tool_use_id") or f"err_{row_idx}_{blk_idx}")
                        failed_tool_ids.add(tid)
            continue
        if rec_type != "assistant":
            continue
        mid = str(msg.get("id", ""))
        if mid.startswith("msg_replay_"):
            continue
        model_name = msg.get("model")
        if isinstance(model_name, str) and model_name.strip():
            observed_models.add(model_name.strip())
        key = mid or f"row_{row_idx}"
        entry = merged_msgs.get(key)
        if entry is None:
            entry = {
                "message_id": key,
                "timestamp": ts,
                "stop_reason": None,
                "input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "output_tokens": 0,
            }
            merged_msgs[key] = entry
        if ts:
            entry["timestamp"] = ts
        if msg.get("stop_reason") is not None:
            entry["stop_reason"] = msg.get("stop_reason")
        content = msg.get("content")
        if isinstance(content, list):
            for blk_idx, blk in enumerate(content):
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    tid = str(blk.get("id") or f"{key}_tool_{blk_idx}")
                    tool_names_by_id[tid] = str(blk.get("name", ""))
        usage = msg.get("usage")
        if isinstance(usage, dict):
            for ukey in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens"):
                val = int(usage.get(ukey, 0) or 0)
                if val > entry[ukey]:
                    entry[ukey] = val

    usages = list(merged_msgs.values())
    prompt_sizes = [
        u["input_tokens"] + u["cache_read_input_tokens"] + u["cache_creation_input_tokens"]
        for u in usages
    ]
    uncached_sizes = [
        u["input_tokens"] + u["cache_creation_input_tokens"]
        for u in usages
    ]
    min_prompt = min(prompt_sizes, default=0)
    max_prompt = max(prompt_sizes, default=0)
    max_uncached = max(uncached_sizes, default=0)
    total_uncached = sum(uncached_sizes)
    read_calls = sum(1 for name in tool_names_by_id.values() if name == "Read")
    total_output_tokens = sum(u["output_tokens"] for u in usages)
    return {
        "usages": usages,
        "tool_calls": len(tool_names_by_id),
        "read_tool_calls": read_calls,
        "failed_tool_results": len(failed_tool_ids),
        "min_prompt_tokens": min_prompt,
        "max_prompt_tokens": max_prompt,
        "max_uncached_prompt_tokens": max_uncached,
        "total_uncached_input_tokens": total_uncached,
        "compact_boundaries": compact_boundaries,
        "compact_pre_tokens": compact_pre_tokens,
        "total_output_tokens": total_output_tokens,
        "observed_models": sorted(observed_models),
    }


def parse_transcript_usage(transcript_path: Path, *, after_iso: str) -> tuple[list[dict[str, Any]], int]:
    """Compatibility wrapper returning `(deduplicated_usages, unique_tool_calls)`."""
    stats = parse_transcript_stats(transcript_path, after_iso=after_iso)
    return stats["usages"], stats["tool_calls"]


def _prompt_for_lane(
    spec: LaneSpec,
    turn_idx: int,
    corpus: dict[str, Any],
    lane_seed: int,
) -> str:
    """Build a concise user prompt (<1000 chars) that drives real Claude Code Read calls."""
    small_files: list[Path] = corpus["small_files"]
    target_file = small_files[(lane_seed + turn_idx) % len(small_files)]
    if spec.role == "steady_gen":
        return (
            f"Use Read on {target_file} (offset 1, limit 80), then write a ~300-word analysis of its "
            f"control flow, error handling, and edge cases. Turn {turn_idx + 1}."
        )
    if spec.role == "compaction":
        return (
            "/compact Focus on audited modules, key invariants found, open risks, and next exact steps."
        )
    if spec.role == "cold_resume_200k":
        return (
            f"Resuming this cold 200K-deep session: call Read on {target_file} (offset 1, limit 60) "
            f"and reconcile what you just read with the earliest modules in our prior history in ~250 words."
        )
    if spec.role == "subagent":
        parts = corpus["cold_heavy_parts"]
        sub_file = parts[lane_seed % len(parts)]
        return (
            f"Subagent task #{lane_seed}: call Read on {sub_file} (offset 1, limit 600) and report "
            f"the 3 highest-risk failure modes in ~120 words."
        )
    if spec.role == "hot_burst":
        return (
            f"Use the Read tool on {target_file} (offset 1, limit 40). "
            f"Then reply in 2 short sentences (40-70 words) naming one function or class in that file "
            f"and one edge case it handles. Turn {turn_idx + 1}."
        )
    if spec.role == "parked_victim":
        parked_diff: Path = corpus["parked_diff"]
        return (
            f"Use Read on {parked_diff} to inspect this fresh ~{spec.inline_prompt_tokens}-token diff "
            f"against the codebase history you already read, and also check {target_file} (limit 30). "
            f"Write a ~450-word structured review with 4 concrete findings."
        )
    if spec.role == "cold_victim":
        cold_9k: Path = corpus["cold_9k"]
        return (
            f"Cold session audit (~{spec.inline_prompt_tokens} tokens): call Read on the entire file "
            f"{cold_9k} (offset 1, limit 2000). After reading it, answer in ~120 words with the 3 most "
            f"important invariants across the modules inside."
        )
    if spec.role == "cold_heavy":
        parts: list[Path] = corpus["cold_heavy_parts"]
        selected = parts[:2] if spec.inline_prompt_tokens <= 20_000 else parts
        file_list = ", ".join(str(p) for p in selected)
        return (
            f"Heavy cold prefill audit (~{spec.inline_prompt_tokens} tokens): in ONE parallel tool turn, "
            f"call Read (offset 1, limit 2000) on ALL of these files: {file_list}. "
            f"Then summarize the shared architectural patterns across them in ~150 words."
        )
    if spec.role == "long_decode":
        return (
            f"Use Read on {target_file}, then write a thorough ~900-word technical design critique covering "
            f"concurrency, error propagation, edge cases, and a concrete pytest plan. Do not truncate."
        )
    if spec.role == "mid_decode":
        return (
            f"Use Read on {target_file}, then write a ~400-word analysis of state transitions and "
            f"failure modes (turn {turn_idx + 1})."
        )
    if spec.role == "disconnect":
        return (
            "Without calling any tools, write a detailed 1500-word technical deep-dive on "
            "Python asyncio event loops, task cancellation, and backpressure. Start immediately."
        )
    return (
        f"Use Read on {target_file} (offset 1, limit 30) and summarize its purpose in ~100 words "
        f"(turn {turn_idx + 1})."
    )


def _lane_storm_wall_ms(lane_results: list[LaneResult], role: str) -> list[float]:
    return [
        t.wall_ms
        for lr in lane_results
        if lr.role == role
        for t in lr.storm_turns
        if t.ok
    ]


def _metrics_has_counters(metrics: dict[str, Any]) -> bool:
    return (
        isinstance(metrics, dict)
        and isinstance(metrics.get("total_decode_tokens"), int)
        and isinstance(metrics.get("total_prefill_tokens"), int)
    )


def _slo_bucket_count(slo: dict[str, Any], key: str) -> int:
    bucket = slo.get(key)
    if not isinstance(bucket, dict):
        return 0
    if "count" in bucket:
        return int(bucket.get("count", 0) or 0)
    # Fallback for simplified test payloads without explicit `count`.
    if float(bucket.get("max", 0.0) or 0.0) > 0.0 or float(bucket.get("p50", 0.0) or 0.0) > 0.0:
        return 1
    return 0


def _evaluate_workload_fidelity(
    lane_results: list[LaneResult],
    d_pc_hits: int,
    d_pc_matched_tokens: int,
    hit_rate: float,
    *,
    has_pc_hit_counters: bool = True,
) -> tuple[bool, list[str]]:
    """Verify from storm-only deduplicated transcript usage + server counters that intended load actually ran."""
    issues: list[str] = []
    has_seeded_lanes = False
    for lr in lane_results:
        if lr.role == "disconnect":
            if not any(t.ok for t in lr.storm_turns):
                issues.append(f"{lr.name}: disconnect storm turn did not succeed")
            continue
        ok_storm_turns = sum(1 for t in lr.storm_turns if t.ok)
        min_turns = max(1, lr.expected_turns) if lr.expected_turns > 0 else 1
        if ok_storm_turns < min_turns:
            issues.append(f"{lr.name}: completed {ok_storm_turns}/{min_turns} storm turns")
        if lr.failed_tool_results > 0:
            issues.append(f"{lr.name}: {lr.failed_tool_results} failed tool_result(s)")
        if lr.role in ("hot_burst", "parked_victim"):
            has_seeded_lanes = True
            min_reads = max(1, lr.expected_turns) if (lr.role == "hot_burst" and lr.expected_turns > 0) else 1
            if lr.read_tool_calls < min_reads:
                issues.append(f"{lr.name}: read_calls={lr.read_tool_calls} < {min_reads}")
            min_prompt = int(0.60 * lr.target_total_tokens) if lr.target_total_tokens > 0 else 0
            obs_prompt = lr.min_prompt_tokens if lr.min_prompt_tokens > 0 else lr.max_prompt_tokens
            if min_prompt > 0 and obs_prompt < min_prompt:
                issues.append(
                    f"{lr.name}: prompt={obs_prompt:,} < {min_prompt:,} (compacted/unloaded?)"
                )
        elif lr.role == "cold_victim":
            if lr.read_tool_calls < 1:
                issues.append(f"{lr.name}: 0 Read calls (cold 9K bundle not ingested)")
            min_prompt = max(15_000, lr.inline_prompt_tokens + 8_000) if lr.inline_prompt_tokens > 0 else 0
            if min_prompt > 0 and lr.max_prompt_tokens < min_prompt:
                issues.append(f"{lr.name}: max_prompt={lr.max_prompt_tokens:,} < {min_prompt:,}")
        elif lr.role == "cold_heavy":
            min_reads = 2 if lr.inline_prompt_tokens <= 20_000 else 3
            if lr.read_tool_calls < min_reads:
                issues.append(f"{lr.name}: read_calls={lr.read_tool_calls} < {min_reads}")
            min_prompt = lr.inline_prompt_tokens + 8_000 if lr.inline_prompt_tokens > 0 else 0
            if min_prompt > 0 and lr.max_prompt_tokens < min_prompt:
                issues.append(f"{lr.name}: max_prompt={lr.max_prompt_tokens:,} < {min_prompt:,}")
        elif lr.role == "steady_gen":
            has_seeded_lanes = True
            min_reads = max(1, lr.expected_turns) if lr.expected_turns > 0 else 1
            if lr.read_tool_calls < min_reads:
                issues.append(f"{lr.name}: read_calls={lr.read_tool_calls} < {min_reads}")
            min_prompt = int(0.80 * lr.target_total_tokens) if lr.target_total_tokens > 0 else 0
            if min_prompt > 0 and lr.max_prompt_tokens < min_prompt:
                issues.append(f"{lr.name}: max_prompt={lr.max_prompt_tokens:,} < {min_prompt:,}")
            if lr.total_output_tokens < 300:
                issues.append(f"{lr.name}: output_tokens={lr.total_output_tokens} < 300 (no sustained decode)")
        elif lr.role == "compaction":
            if lr.compact_boundaries < 1:
                issues.append(f"{lr.name}: compact_boundaries={lr.compact_boundaries} < 1 (no real /compact ran)")
            min_prompt = int(0.85 * lr.target_total_tokens) if lr.target_total_tokens > 0 else 0
            obs_ctx = max(lr.max_prompt_tokens, lr.compact_pre_tokens)
            if min_prompt > 0 and obs_ctx < min_prompt:
                issues.append(f"{lr.name}: compact_ctx={obs_ctx:,} < {min_prompt:,}")
        elif lr.role == "cold_resume_200k":
            if lr.warmup_turns:
                issues.append(f"{lr.name}: cold_resume_200k unexpectedly ran warmup turns")
            if lr.read_tool_calls < 1:
                issues.append(f"{lr.name}: 0 Read calls")
            min_prompt = max(185_000, int(0.85 * lr.target_total_tokens)) if lr.target_total_tokens > 0 else 185_000
            if lr.max_prompt_tokens < min_prompt:
                issues.append(f"{lr.name}: max_prompt={lr.max_prompt_tokens:,} < {min_prompt:,}")
            min_cold = max(110_000, int(0.80 * lr.seeded_tokens_est)) if lr.seeded_tokens_est > 0 else 110_000
            if lr.max_uncached_prompt_tokens < min_cold:
                issues.append(
                    f"{lr.name}: max_uncached={lr.max_uncached_prompt_tokens:,} < {min_cold:,} (cached instead of cold resume!)"
                )
        elif lr.role == "subagent":
            if lr.read_tool_calls < 1:
                issues.append(f"{lr.name}: 0 Read calls")
            min_sub = max(65_000, int(0.80 * lr.target_total_tokens)) if lr.target_total_tokens > 0 else 65_000
            if lr.max_prompt_tokens < min_sub:
                issues.append(f"{lr.name}: max_prompt={lr.max_prompt_tokens:,} < {min_sub:,}")
            min_sub_uncached = max(2_500, int(0.60 * lr.inline_prompt_tokens)) if lr.inline_prompt_tokens > 0 else 2_500
            if lr.max_uncached_prompt_tokens < min_sub_uncached:
                issues.append(
                    f"{lr.name}: max_uncached={lr.max_uncached_prompt_tokens:,} < {min_sub_uncached:,}"
                )
        elif lr.role in ("mid_decode", "long_decode"):
            has_seeded_lanes = True
            if lr.read_tool_calls < 1:
                issues.append(f"{lr.name}: 0 Read calls")
            min_prompt = int(0.60 * lr.target_total_tokens) if lr.target_total_tokens > 0 else 0
            if min_prompt > 0 and lr.max_prompt_tokens < min_prompt:
                issues.append(f"{lr.name}: max_prompt={lr.max_prompt_tokens:,} < {min_prompt:,}")
            min_out = 200 if lr.role == "mid_decode" else 350
            if lr.total_output_tokens < min_out:
                issues.append(f"{lr.name}: output_tokens={lr.total_output_tokens} < {min_out}")
        elif lr.role == "warm_short":
            has_seeded_lanes = True
            if lr.read_tool_calls < 1:
                issues.append(f"{lr.name}: 0 Read calls")
            min_prompt = int(0.50 * lr.target_total_tokens) if lr.target_total_tokens > 0 else 0
            if min_prompt > 0 and lr.max_prompt_tokens < min_prompt:
                issues.append(f"{lr.name}: max_prompt={lr.max_prompt_tokens:,} < {min_prompt:,}")

    if has_seeded_lanes:
        if has_pc_hit_counters:
            if d_pc_hits <= 0 and d_pc_matched_tokens <= 0:
                issues.append(
                    f"prefix_cache showed 0 new hits during seeded storm (d_hits={d_pc_hits}, d_matched={d_pc_matched_tokens})"
                )
        elif hit_rate < 0.30:
            issues.append(f"prefix_cache hit_rate too low during seeded storm ({hit_rate:.2f})")
    return (len(issues) == 0), issues


def evaluate_scorecard(
    baseline: WorkBaseline,
    start_metrics: dict[str, Any],
    end_metrics: dict[str, Any],
    samples: list[MetricsSample],
    lane_results: list[LaneResult],
    storm_elapsed_s: float,
    *,
    storm_start_ts: float = 0.0,
    routing_verified: bool = True,
    routing_detail: str = "",
) -> dict[str, Any]:
    """Build side-by-side bottleneck scorecard comparing work baseline vs live replay."""
    start_valid = _metrics_has_counters(start_metrics)
    end_valid = _metrics_has_counters(end_metrics)
    d_prefill = (
        max(0, int(end_metrics["total_prefill_tokens"]) - int(start_metrics["total_prefill_tokens"]))
        if (start_valid and end_valid)
        else 0
    )
    d_decode = (
        max(0, int(end_metrics["total_decode_tokens"]) - int(start_metrics["total_decode_tokens"]))
        if (start_valid and end_valid)
        else 0
    )
    d_dspark_steps = (
        max(0, int(end_metrics.get("dspark_steps", 0)) - int(start_metrics.get("dspark_steps", 0)))
        if (start_valid and end_valid)
        else 0
    )
    d_heavy_def = (
        max(
            0,
            int((end_metrics.get("prefill_storm_guard") or {}).get("heavy_admission_deferrals", 0))
            - int((start_metrics.get("prefill_storm_guard") or {}).get("heavy_admission_deferrals", 0)),
        )
        if (start_valid and end_valid)
        else 0
    )
    start_pc = start_metrics.get("prefix_cache") or {}
    end_pc = end_metrics.get("prefix_cache") or {}
    d_pc_hits = max(0, int(end_pc.get("hits", 0) or 0) - int(start_pc.get("hits", 0) or 0)) if (start_valid and end_valid) else 0
    d_pc_matched = max(0, int(end_pc.get("matched_tokens", 0) or 0) - int(start_pc.get("matched_tokens", 0) or 0)) if (start_valid and end_valid) else 0

    eff_s = max(1.0, float(storm_elapsed_s))
    slo = end_metrics.get("slo") or {}
    tkv = end_pc.get("tiered_kv") or {}
    hw = end_metrics.get("hang_watchdog") or {}
    nc = end_metrics.get("numerical_canary") or {}

    storm_samples = [s for s in samples if s.ts > storm_start_ts]
    valid_storm_samples = [s for s in storm_samples if s.metrics_ok and _metrics_has_counters(s.metrics)]
    failed_scrapes = sum(1 for s in storm_samples if not s.metrics_ok)
    scrape_ms = sorted(s.scrape_ms for s in valid_storm_samples) if valid_storm_samples else []
    scrape_p99 = scrape_ms[min(len(scrape_ms) - 1, int(0.99 * len(scrape_ms)))] if scrape_ms else float("inf")
    health_drops = sum(1 for s in samples if not s.health_ok)
    peak_inflight = max((int(s.metrics.get("inflight_requests", 0) or 0) for s in valid_storm_samples), default=0)
    peak_active = max((int(s.metrics.get("active_decode_sessions", 0) or 0) for s in valid_storm_samples), default=0)
    peak_prefill = max((int(s.metrics.get("prefilling_sessions", 0) or 0) for s in valid_storm_samples), default=0)
    peak_hbm_gib = max((float(s.chip0_hbm_gib) for s in samples), default=0.0)
    min_credit_ms = min(
        (float((s.metrics.get("prefill_storm_guard") or {}).get("credit_ms", 0.0) or 0.0) for s in valid_storm_samples),
        default=0.0,
    )

    # Aggregate SLO peaks across ALL post-storm samples (excluding storm_start_sample itself)
    # and distinguish pre-existing warmup stalls from storm-induced stalls.
    start_slo = start_metrics.get("slo") if isinstance(start_metrics.get("slo"), dict) else {}
    slo_window_s = float(start_slo.get("window_s", 300.0) or 300.0)
    pre_storm_itl_max = (
        float((start_slo.get("max_itl_ms") or {}).get("max", 0.0))
        if _slo_bucket_count(start_slo, "max_itl_ms") > 0
        else 0.0
    )
    pre_storm_ttft_p95 = (
        float((start_slo.get("ttft_ms") or {}).get("p95", 0.0))
        if _slo_bucket_count(start_slo, "ttft_ms") > 0
        else 0.0
    )

    slo_pairs: list[tuple[float, dict[str, Any]]] = [
        (s.ts, s.metrics["slo"])
        for s in valid_storm_samples
        if isinstance(s.metrics.get("slo"), dict)
    ]
    if end_valid and isinstance(slo, dict):
        end_ts = max((s.ts for s in valid_storm_samples), default=storm_start_ts + eff_s)
        slo_pairs.append((end_ts, slo))

    ttft_counts = [_slo_bucket_count(s, "ttft_ms") for _, s in slo_pairs]
    itl_counts = [_slo_bucket_count(s, "max_itl_ms") for _, s in slo_pairs]
    has_slo_data = (max(ttft_counts, default=0) > 0) and (max(itl_counts, default=0) > 0)

    ttft_p50 = float((slo.get("ttft_ms") or {}).get("p50", 0.0)) if end_valid else 0.0
    ttft_p95 = max(
        (float((s.get("ttft_ms") or {}).get("p95", 0.0)) for _, s in slo_pairs if _slo_bucket_count(s, "ttft_ms") > 0),
        default=0.0,
    )
    end_ttft_p95 = float((slo.get("ttft_ms") or {}).get("p95", 0.0)) if end_valid else 0.0
    cold_ttft_max = max(
        (float((s.get("cold_ttft_ms") or {}).get("max", 0.0)) for _, s in slo_pairs if _slo_bucket_count(s, "cold_ttft_ms") > 0),
        default=0.0,
    )
    tpot_p50 = float((slo.get("tpot_ms") or {}).get("p50", 0.0)) if end_valid else 0.0
    max_itl_p95 = max(
        (float((s.get("max_itl_ms") or {}).get("p95", 0.0)) for _, s in slo_pairs if _slo_bucket_count(s, "max_itl_ms") > 0),
        default=0.0,
    )
    end_itl_p95 = float((slo.get("max_itl_ms") or {}).get("p95", 0.0)) if end_valid else 0.0
    max_itl_max = max(
        (float((s.get("max_itl_ms") or {}).get("max", 0.0)) for _, s in slo_pairs if _slo_bucket_count(s, "max_itl_ms") > 0),
        default=0.0,
    )
    post_window_itl_max = max(
        (
            float((s.get("max_itl_ms") or {}).get("max", 0.0))
            for ts, s in slo_pairs
            if ts > storm_start_ts + slo_window_s and _slo_bucket_count(s, "max_itl_ms") > 0
        ),
        default=0.0,
    )
    storm_itl_ok = max_itl_max < 3_000.0
    storm_ttft_ok = ttft_p95 < 25_000.0
    dspark_acc = float(end_metrics.get("dspark_avg_accepted_per_step", 0.0)) if end_valid else 0.0
    hit_rate = float(end_pc.get("hit_rate", 0.0)) if end_valid else 0.0

    telemetry_ok = (
        start_valid
        and end_valid
        and len(valid_storm_samples) > 0
        and failed_scrapes == 0
        and has_slo_data
        and d_decode > 0
        and d_prefill > 0
    )

    has_cold_lane = any(lr.role == "cold_victim" for lr in lane_results)
    has_parked_lane = any(lr.role == "parked_victim" for lr in lane_results)
    has_chaos_lanes = any(lr.role in ("steady_gen", "compaction", "cold_resume_200k", "subagent") for lr in lane_results)
    cold_walls = _lane_storm_wall_ms(lane_results, "cold_victim")
    parked_walls = _lane_storm_wall_ms(lane_results, "parked_victim")
    hot_walls = sorted(_lane_storm_wall_ms(lane_results, "hot_burst"))
    steady_walls = _lane_storm_wall_ms(lane_results, "steady_gen")
    compaction_walls = _lane_storm_wall_ms(lane_results, "compaction")
    resume_200k_walls = _lane_storm_wall_ms(lane_results, "cold_resume_200k")
    subagent_walls = _lane_storm_wall_ms(lane_results, "subagent")
    cold_victim_wall_ms = max(cold_walls) if cold_walls else None
    parked_victim_wall_ms = max(parked_walls) if parked_walls else None
    hot_burst_p50_wall_ms = hot_walls[len(hot_walls) // 2] if hot_walls else None

    failed_turns = sum(
        1
        for lr in lane_results
        for t in (lr.warmup_turns + lr.storm_turns)
        if not t.ok
    )
    lane_errors = sum(len(lr.errors) for lr in lane_results)
    total_tool_calls = sum(lr.tool_calls_observed for lr in lane_results)
    fidelity_ok, fidelity_issues = _evaluate_workload_fidelity(
        lane_results,
        d_pc_hits,
        d_pc_matched,
        hit_rate,
        has_pc_hit_counters=("hits" in start_pc and "hits" in end_pc),
    )

    if has_cold_lane:
        cold_ok = cold_victim_wall_ms is not None and cold_victim_wall_ms < 35_000.0
        cold_actual = (
            f"cold_lane_wall={cold_victim_wall_ms:.0f} ms (server cold_max={cold_ttft_max:.0f} ms)"
            if cold_victim_wall_ms is not None
            else "cold_victim lane did not complete"
        )
        cold_target = f"< 35,000 ms E2E turn (work TTFT alone={baseline.cold_9k_ttft_ms:.0f} ms)"
    else:
        cold_ok = telemetry_ok and cold_ttft_max < 25_000.0
        cold_actual = f"cold_max={cold_ttft_max:.0f} ms"
        cold_target = f"< 25,000 ms (work={baseline.cold_9k_ttft_ms:.0f} ms)"

    wd_healthy = end_valid and bool(hw.get("healthy", False))
    nc_healthy = end_valid and bool(nc.get("healthy", False)) and int(nc.get("live_nan_events", 0) or 0) == 0

    checks = [
        {
            "name": "telemetry_valid",
            "ok": telemetry_ok,
            "actual": (
                f"start={start_valid} end={end_valid} valid_samples={len(valid_storm_samples)} "
                f"failed_scrapes={failed_scrapes} slo_populated={has_slo_data} d_tok=+{d_decode}/+{d_prefill}"
            ),
            "target": "valid start/end + >=1 storm sample + 0 failed scrapes + populated SLO",
        },
        {"name": "health_always_200", "ok": len(samples) > 0 and health_drops == 0, "actual": f"{health_drops} drops ({len(samples)} polls)", "target": "0 drops"},
        {"name": "watchdog_and_canary_healthy", "ok": wd_healthy and nc_healthy, "actual": f"wd={hw.get('healthy')} canary={nc.get('healthy')} nans={nc.get('live_nan_events', 0)}", "target": "all true, 0 nans"},
        {"name": "metrics_scrape_nonblocking", "ok": telemetry_ok and scrape_p99 < 500.0, "actual": f"p99={scrape_p99:.1f} ms", "target": "< 500 ms (work blocked >3000 ms)"},
        {
            "name": "workload_fidelity_verified",
            "ok": fidelity_ok,
            "actual": "all lane prompt targets, Read tool calls, and prefix cache hits verified" if fidelity_ok else "; ".join(fidelity_issues),
            "target": "every lane hits intended token scale & Read tool calls",
        },
        {"name": "cold_starvation_eliminated", "ok": cold_ok, "actual": cold_actual, "target": cold_target},
    ]
    if has_parked_lane:
        checks.append(
            {
                "name": "parked_starvation_eliminated",
                "ok": parked_victim_wall_ms is not None and parked_victim_wall_ms < 45_000.0,
                "actual": (
                    f"parked_lane_wall={parked_victim_wall_ms:.0f} ms"
                    if parked_victim_wall_ms is not None
                    else "parked_victim lane did not complete"
                ),
                "target": f"< 45,000 ms E2E turn (work TTFT alone={baseline.parked_220k_ttft_ms:.0f} ms)",
            }
        )
    if has_chaos_lanes:
        sub_max = max(subagent_walls) if subagent_walls else None
        res_max = max(resume_200k_walls) if resume_200k_walls else None
        cmp_max = max(compaction_walls) if compaction_walls else None
        std_max = max(steady_walls) if steady_walls else None
        burst_intervals = [
            (t.started_at, t.ended_at)
            for lr in lane_results
            if lr.role in ("compaction", "cold_resume_200k", "subagent")
            for t in lr.storm_turns
            if t.ok and t.ended_at > t.started_at
        ]
        steady_lanes = [lr for lr in lane_results if lr.role == "steady_gen"]
        # Require at least ONE single MetricsSample `s` inside the TRIPLE INTERSECTION at `s.ts`:
        #   1. `s.ts` is inside >= 1 active burst turn `[b_start, b_end]`,
        #   2. `s.ts` is ALSO inside active storm turns of >= 2 distinct `steady_gen` seats,
        #   3. The server itself simultaneously reports `active_decode_sessions >= 2` and `prefilling_sessions >= 1` in `s`!
        max_steady_at_burst_sample = 0
        triple_intersection_samples = 0
        for s in valid_storm_samples:
            in_any_burst = any(b_start <= s.ts <= b_end for b_start, b_end in burst_intervals)
            if not in_any_burst:
                continue
            active_steady_at_ts = sum(
                1
                for lr in steady_lanes
                if any(
                    t.ok and t.started_at <= s.ts <= t.ended_at
                    for t in lr.storm_turns
                )
            )
            if active_steady_at_ts > max_steady_at_burst_sample:
                max_steady_at_burst_sample = active_steady_at_ts
            srv_sim = (
                int(s.metrics.get("active_decode_sessions", 0) or 0) >= 2
                and int(s.metrics.get("prefilling_sessions", 0) or 0) >= 1
            )
            if active_steady_at_ts >= 2 and srv_sim:
                triple_intersection_samples += 1
        overlap_ok = triple_intersection_samples >= 1
        checks.extend(
            [
                {
                    "name": "chaos_concurrent_overlap_verified",
                    "ok": overlap_ok,
                    "actual": (
                        f"triple_intersection_samples={triple_intersection_samples}, "
                        f"max_steady_active_at_burst_sample={max_steady_at_burst_sample}/3 "
                        f"(peak_dec={peak_active}, peak_pf={peak_prefill})"
                    ),
                    "target": ">= 1 single sample timestamp inside (>=2 active steady turns AND >=1 active burst turn AND server active_decode>=2 & prefilling>=1)",
                },
                {
                    "name": "chaos_steady_sessions_smooth",
                    "ok": bool(steady_walls) and (std_max is not None and std_max < 45_000.0) and tpot_p50 < 45.0,
                    "actual": f"steady_max={std_max:.0f} ms, tpot_p50={tpot_p50:.1f} ms" if std_max is not None else "steady lanes incomplete",
                    "target": "steady turn < 45,000 ms and TPOT p50 < 45 ms during chaos",
                },
                {
                    "name": "chaos_subagents_no_starvation",
                    "ok": len(subagent_walls) >= 5 and (sub_max is not None and sub_max < 45_000.0),
                    "actual": f"{len(subagent_walls)}/5 done, max={sub_max:.0f} ms" if sub_max is not None else "subagents incomplete",
                    "target": "5/5 subagents < 45,000 ms E2E",
                },
                {
                    "name": "chaos_cold_200k_resume_bounded",
                    "ok": res_max is not None and res_max < 120_000.0,
                    "actual": f"resume_200k_wall={res_max:.0f} ms" if res_max is not None else "resume_200k did not complete",
                    "target": "< 120,000 ms E2E (unwarmed 200K cold resume under chaos)",
                },
                {
                    "name": "chaos_4x_compactions_bounded",
                    "ok": len(compaction_walls) >= 4 and (cmp_max is not None and cmp_max < 120_000.0),
                    "actual": f"{len(compaction_walls)}/4 done, max={cmp_max:.0f} ms" if cmp_max is not None else "compactions incomplete",
                    "target": "4/4 compactions < 120,000 ms E2E",
                },
            ]
        )

    # Correlate seats' observed token/request volume with the polled TPU server's counters.
    seat_out_tokens = sum(lr.total_output_tokens for lr in lane_results if lr.role != "disconnect")
    seat_uncached_in = sum(
        lr.total_uncached_input_tokens
        + (lr.compact_pre_tokens if (lr.role == "compaction" and not lr.warmup_turns and lr.total_uncached_input_tokens == 0) else 0)
        for lr in lane_results
        if lr.role != "disconnect"
    )
    seat_api_calls = sum(
        len(lr.transcript_usage) + (lr.compact_boundaries if not lr.transcript_usage else 0)
        for lr in lane_results
        if lr.role != "disconnect"
    )
    has_req_counter = (
        start_valid
        and end_valid
        and isinstance(start_metrics.get("total_requests"), int)
        and isinstance(end_metrics.get("total_requests"), int)
    )
    d_requests = (
        max(0, int(end_metrics["total_requests"]) - int(start_metrics["total_requests"]))
        if has_req_counter
        else None
    )
    corr_issues: list[str] = []
    if not routing_verified:
        corr_issues.append(routing_detail or "seatd/Splice routing does not point to --server-url")
    srv_model = str(end_metrics.get("model_id", "") or "").strip() if end_valid else ""
    seat_models = sorted({m for lr in lane_results for m in lr.observed_models if m})
    if srv_model and seat_models:
        if not any(srv_model in m or m in srv_model for m in seat_models):
            corr_issues.append(f"model mismatch: server={srv_model!r} vs seats={seat_models}")
    if seat_out_tokens > 0 and d_decode < int(0.75 * seat_out_tokens):
        corr_issues.append(f"srv d_decode={d_decode:,} < 0.75*seat_out={seat_out_tokens:,}")
    if seat_uncached_in > 0 and d_prefill < int(0.50 * seat_uncached_in):
        corr_issues.append(f"srv d_prefill={d_prefill:,} < 0.50*seat_uncached={seat_uncached_in:,}")
    if d_requests is not None and seat_api_calls > 0 and d_requests < seat_api_calls:
        corr_issues.append(f"srv d_requests={d_requests} < seat_api_calls={seat_api_calls}")
    checks.append(
        {
            "name": "server_traffic_correlated",
            "ok": telemetry_ok and not corr_issues,
            "actual": (
                f"routing={'ok' if routing_verified else 'MISMATCH'}; "
                f"srv d_dec={d_decode:,} vs seat_out={seat_out_tokens:,}; "
                f"srv d_pf={d_prefill:,} vs seat_uncached={seat_uncached_in:,}"
                + (f"; srv d_req={d_requests} vs seat_calls={seat_api_calls}" if d_requests is not None else "")
                + (f" ({'; '.join(corr_issues)})" if corr_issues else "")
            ),
            "target": "Splice routing matches --server-url and server /metrics deltas account for seats' decode, uncached prefill, and API calls",
        }
    )
    checks.extend(
        [
            {"name": "overall_ttft_p95_bounded", "ok": telemetry_ok and storm_ttft_ok, "actual": f"peak_p95={ttft_p95:.0f} ms, end_p95={end_ttft_p95:.0f} ms" + (f" (pre_storm={pre_storm_ttft_p95:.0f} ms)" if pre_storm_ttft_p95 >= 25_000.0 else ""), "target": f"< 25,000 ms (work={baseline.ttft_p95_ms:.0f} ms)"},
            {"name": "decode_max_itl_no_20s_stall", "ok": telemetry_ok and storm_itl_ok, "actual": f"peak_p95={max_itl_p95:.0f} ms, peak_max={max_itl_max:.0f} ms, end_p95={end_itl_p95:.0f} ms" + (f" (pre_storm_max={pre_storm_itl_max:.0f} ms)" if pre_storm_itl_max >= 3_000.0 else ""), "target": f"< 3,000 ms (work max={baseline.max_itl_max_ms:.0f} ms)"},
            {"name": "no_heavy_deferral_spinloop", "ok": telemetry_ok and d_heavy_def < 200, "actual": f"+{d_heavy_def}", "target": f"< 200 (work={baseline.heavy_admission_deferrals})"},
            {"name": "dspark_active", "ok": telemetry_ok and d_dspark_steps > 0 and dspark_acc >= 2.0, "actual": f"steps=+{d_dspark_steps}, avg={dspark_acc:.2f}", "target": ">= 2.0 tok/step"},
            {"name": "zero_failed_claude_turns", "ok": failed_turns == 0 and lane_errors == 0, "actual": f"{failed_turns} failed turns, {lane_errors} seat errors, {total_tool_calls} tool calls", "target": "0 failed"},
        ]
    )

    return {
        "overall_pass": all(c["ok"] for c in checks),
        "telemetry_ok": telemetry_ok,
        "failed_metrics_scrapes": failed_scrapes,
        "storm_elapsed_s": round(eff_s, 2),
        "delta_prefill_tokens": d_prefill,
        "delta_decode_tokens": d_decode,
        "agg_prefill_tok_s": round(d_prefill / eff_s, 1),
        "agg_decode_tok_s": round(d_decode / eff_s, 1),
        "dspark_steps_delta": d_dspark_steps,
        "dspark_avg_accepted_per_step": round(dspark_acc, 3),
        "prefix_cache_hit_rate": round(hit_rate, 4),
        "prefix_cache_hits_delta": d_pc_hits,
        "prefix_cache_matched_tokens_delta": d_pc_matched,
        "tiered_kv_host_only": int(tkv.get("host_only", 0) or 0),
        "peak_inflight": peak_inflight,
        "peak_active_decode": peak_active,
        "peak_prefilling": peak_prefill,
        "peak_hbm_gib": round(peak_hbm_gib, 2),
        "min_storm_credit_ms": round(min_credit_ms, 1),
        "heavy_admission_deferrals_delta": d_heavy_def,
        "metrics_scrape_p99_ms": round(scrape_p99, 1) if scrape_ms else None,
        "ttft_p50_ms": round(ttft_p50, 1),
        "ttft_p95_ms": round(ttft_p95, 1),
        "cold_ttft_max_ms": round(cold_ttft_max, 1),
        "cold_victim_wall_ms": round(cold_victim_wall_ms, 1) if cold_victim_wall_ms is not None else None,
        "parked_victim_wall_ms": round(parked_victim_wall_ms, 1) if parked_victim_wall_ms is not None else None,
        "hot_burst_p50_wall_ms": round(hot_burst_p50_wall_ms, 1) if hot_burst_p50_wall_ms is not None else None,
        "tpot_p50_ms": round(tpot_p50, 1),
        "max_itl_p95_ms": round(max_itl_p95, 1),
        "max_itl_max_ms": round(max_itl_max, 1),
        "total_tool_calls_observed": total_tool_calls,
        "failed_turns": failed_turns,
        "lane_errors": lane_errors,
        "workload_fidelity_issues": fidelity_issues,
        "checks": checks,
        "work_baseline": asdict(baseline),
    }


def format_markdown_report(scorecard: dict[str, Any], lane_results: list[LaneResult]) -> str:
    b = scorecard["work_baseline"]
    cold_val = (
        f"{scorecard['cold_victim_wall_ms']:.0f} ms turn (srv cold_max={scorecard['cold_ttft_max_ms']:.0f} ms)"
        if scorecard.get("cold_victim_wall_ms") is not None
        else f"{scorecard['cold_ttft_max_ms']:.0f} ms"
    )
    parked_val = (
        f"{scorecard['parked_victim_wall_ms']:.0f} ms turn"
        if scorecard.get("parked_victim_wall_ms") is not None
        else "n/a"
    )
    hot_val = (
        f"{scorecard['hot_burst_p50_wall_ms']:.0f} ms turn"
        if scorecard.get("hot_burst_p50_wall_ms") is not None
        else "n/a"
    )
    scrape_p99_str = (
        f"{scorecard['metrics_scrape_p99_ms']:.1f} ms"
        if scorecard.get("metrics_scrape_p99_ms") is not None
        else "FAILED"
    )
    lines = [
        f"# Work-Load Replay Report (`{'PASS' if scorecard['overall_pass'] else 'FAIL'}`)",
        "",
        f"Baseline source: `{b['source']}` (binary `{b['binary_sha']}`)",
        "",
        "## Before (work `806d5c9`) vs After (live replay)",
        "",
        "| Metric | Work `806d5c9` | Live Replay |",
        "|---|---:|---:|",
        f"| Aggregate decode throughput | `{b['decode_tok_s']} tok/s` | `{scorecard['agg_decode_tok_s']} tok/s` (`+{scorecard['delta_decode_tokens']:,}` tok) |",
        f"| Aggregate prefill throughput | `{b['prefill_tok_s']} tok/s` | `{scorecard['agg_prefill_tok_s']} tok/s` (`+{scorecard['delta_prefill_tokens']:,}` tok) |",
        f"| DSpark avg accepted / step | `{b['dspark_avg_accepted']}` | `{scorecard['dspark_avg_accepted_per_step']}` (`+{scorecard['dspark_steps_delta']:,}` steps) |",
        f"| TTFT p50 / peak p95 | `{b['ttft_p50_ms']:.0f} ms` / `{b['ttft_p95_ms']:.0f} ms` | `{scorecard['ttft_p50_ms']:.0f} ms` / `{scorecard['ttft_p95_ms']:.0f} ms` |",
        f"| Hot 250K lane p50 | `{b['hot_250k_ttft_p50_ms']:.0f} ms TTFT` | `{hot_val}` |",
        f"| Cold 9K victim | `{b['cold_9k_ttft_ms']:.0f} ms TTFT` | `{cold_val}` |",
        f"| Parked 220K victim | `{b['parked_220k_ttft_ms']:.0f} ms TTFT` | `{parked_val}` |",
        f"| TPOT p50 | `{b['tpot_p50_ms']:.1f} ms` | `{scorecard['tpot_p50_ms']:.1f} ms` |",
        f"| Max ITL peak p95 / peak max | `{b['max_itl_p95_ms']:.0f} ms` / `{b['max_itl_max_ms']:.0f} ms` | `{scorecard['max_itl_p95_ms']:.0f} ms` / `{scorecard['max_itl_max_ms']:.0f} ms` |",
        f"| Heavy admission deferrals | `{b['heavy_admission_deferrals']:,}` | `+{scorecard['heavy_admission_deferrals_delta']:,}` (min credit `{scorecard['min_storm_credit_ms']:.1f} ms`) |",
        f"| Prefix cache hit rate | `{b['prefix_hit_rate'] * 100:.1f}%` | `{scorecard['prefix_cache_hit_rate'] * 100:.1f}%` (+{scorecard['prefix_cache_hits_delta']} hits, host_only `{scorecard['tiered_kv_host_only']}`) |",
        f"| `/metrics` scrape p99 | `>3000 ms` | `{scrape_p99_str}` |",
        f"| Peak inflight / decode / prefill / HBM | `11 / 4 / 6 / —` | `{scorecard['peak_inflight']} / {scorecard['peak_active_decode']} / {scorecard['peak_prefilling']} / {scorecard['peak_hbm_gib']:.1f} GiB` |",
        "",
        "## Bottleneck Checks",
        "",
    ]
    for chk in scorecard["checks"]:
        mark = "PASS" if chk["ok"] else "FAIL"
        lines.append(f"- **[{mark}] `{chk['name']}`**: `{chk['actual']}` (target: {chk['target']})")
    lines.extend(["", "## Per-Seat Results", ""])
    for lr in lane_results:
        storm_ms = [t.wall_ms for t in lr.storm_turns]
        storm_ok = sum(1 for t in lr.storm_turns if t.ok)
        lines.append(
            f"- **`{lr.seat_name}`** (`{lr.role}`, seeded `~{lr.seeded_tokens_est:,}` tok, max_prompt `{lr.max_prompt_tokens:,}`): "
            f"`{storm_ok}/{len(lr.storm_turns)}` storm turns ok, wall ms={storm_ms}, "
            f"reads={lr.read_tool_calls}, tools={lr.tool_calls_observed}, api_calls={len(lr.transcript_usage)}"
            + (f", errors={lr.errors}" if lr.errors else "")
        )
    return "\n".join(lines) + "\n"


def cleanup_seatd_seats(seat_names: list[str]) -> None:
    """Stop and undeclare owned seats, isolating timeouts/errors per seat."""
    for seat in seat_names:
        for action in ("stop", "undeclare"):
            try:
                _run_cmd(["seatd", action, seat], timeout=15.0)
            except Exception:
                pass


def _find_conflicting_seats(seat_names: list[str]) -> list[str]:
    conflicts: list[str] = []
    for seat in seat_names:
        try:
            proc = _run_cmd(["seatd", "status", seat, "--json"], timeout=5.0)
        except Exception:
            continue
        if proc.returncode == 0:
            conflicts.append(seat)
    return conflicts


def _run_pool_cancelable(
    max_workers: int,
    fn: Any,
    items: list[Any],
    cancel_event: threading.Event,
) -> None:
    pool = ThreadPoolExecutor(max_workers=max(1, max_workers))
    try:
        futs = [pool.submit(fn, item) for item in items]
        for fut in as_completed(futs):
            fut.result()
    except KeyboardInterrupt:
        cancel_event.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)


def run_replay(args: argparse.Namespace) -> int:
    baseline = parse_work_snapshot(Path(args.snapshot) if args.snapshot else None)
    chunks = stdlib_chunks()
    specs = build_lane_specs(
        args.mode,
        seat_prefix=args.seat_prefix,
        hot_turns=args.hot_turns,
        with_disconnect=args.with_disconnect,
        with_cold_heavy=not args.no_cold_heavy,
    )

    run_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    work_dir = Path(args.work_dir).resolve()
    project_dir = encode_claude_project_dir(work_dir)
    sandbox_dir = Path(tempfile.mkdtemp(prefix=f"torad-tpu-work-replay-{run_tag}-"))
    corpus = prepare_sandbox_corpus(sandbox_dir, chunks)
    small_files: list[Path] = corpus["small_files"]

    created_transcripts: set[Path] = set()
    owned_seats: set[str] = set()
    started_seats: set[str] = set()
    state_lock = threading.Lock()
    lifecycle_cond = threading.Condition(state_lock)
    in_flight_lifecycle = 0
    cancel_event = threading.Event()
    lane_results: dict[str, LaneResult] = {}
    session_ids: dict[str, str] = {}

    for idx, spec in enumerate(specs):
        sid = str(uuid.uuid4())
        session_ids[spec.name] = sid
        tpath = project_dir / f"{sid}.jsonl"
        seeded_est = 0
        if spec.seeded_history_tokens > 0:
            if not args.dry_run:
                seeded_est = write_seeded_claude_transcript(
                    tpath,
                    session_id=sid,
                    cwd=work_dir,
                    model_id=args.model,
                    target_history_tokens=spec.seeded_history_tokens,
                    chunks=chunks,
                    corpus_files=small_files,
                    lane_seed=idx + 1,
                )
                created_transcripts.add(tpath)
            else:
                seeded_est = spec.seeded_history_tokens
        lane_results[spec.name] = LaneResult(
            name=spec.name,
            seat_name=spec.seat_name,
            role=spec.role,
            session_id=sid if spec.seeded_history_tokens > 0 else "",
            transcript_path=str(tpath) if spec.seeded_history_tokens > 0 else "",
            seeded_tokens_est=seeded_est,
            target_total_tokens=spec.target_total_tokens,
            inline_prompt_tokens=spec.inline_prompt_tokens,
            expected_turns=spec.turns,
        )

    if args.dry_run:
        cold9k_lines = len(corpus["cold_9k"].read_text(encoding="utf-8").splitlines())
        heavy0_lines = len(corpus["cold_heavy_parts"][0].read_text(encoding="utf-8").splitlines())
        print(f"[dry-run] Work baseline loaded from: {baseline.source}")
        print(
            f"[dry-run] Sandbox corpus: {len(small_files)} small files + parked_diff + "
            f"cold_9k ({cold9k_lines} lines) + 4x cold_heavy ({heavy0_lines} lines/part) in {sandbox_dir}"
        )
        print(f"[dry-run] Project transcript dir: {project_dir}")
        for idx, spec in enumerate(specs):
            declare_cmd, launch_cmd = build_seatd_commands(
                spec,
                work_dir=work_dir,
                model_selector=args.model,
                session_id=session_ids[spec.name],
                work_label=args.work_label,
                seat_group=args.seat_group,
                effort=args.effort,
                resume_seeded=(spec.seeded_history_tokens > 0),
                add_dir=sandbox_dir,
                if_absent=not args.force_clean_prefix,
            )
            sample_prompt = _prompt_for_lane(spec, 0, corpus, idx + 1)
            print(
                f"  - {spec.seat_name:28s} role={spec.role:14s} target~{spec.target_total_tokens:7,d} "
                f"seeded~{spec.seeded_history_tokens:7,d} inline~{spec.inline_prompt_tokens:6,d} "
                f"turns={spec.turns} delay={spec.start_delay_s}s prompt_chars={len(sample_prompt):,d}"
            )
            print(f"    declare: {' '.join(declare_cmd)}")
            print(f"    launch : {' '.join(launch_cmd)}")
        shutil.rmtree(sandbox_dir, ignore_errors=True)
        return 0

    def _cleanup_temp_files() -> None:
        shutil.rmtree(sandbox_dir, ignore_errors=True)
        with state_lock:
            tpaths = list(created_transcripts)
        for tp in tpaths:
            tp.unlink(missing_ok=True)

    # Preflight check on live server (supports both direct TPU /health and rig gatekeeper)
    h_code, h_ms, h_body = _http_get_json(f"{args.server_url.rstrip('/')}/health", timeout=5.0)
    if h_code != 200 or h_body.get("status") != "ok" or h_body.get("ready") is False:
        print(f"ERROR: {args.server_url}/health not ready (HTTP {h_code}, {h_ms:.0f} ms): {h_body}", file=sys.stderr)
        _cleanup_temp_files()
        return 2

    # Refuse to clobber seats belonging to another concurrent run unless explicitly forced.
    existing_conflicts = _find_conflicting_seats([s.seat_name for s in specs])
    if existing_conflicts:
        if args.force_clean_prefix:
            cleanup_seatd_seats(existing_conflicts)
        else:
            print(
                f"ERROR: seats already exist for prefix '{args.seat_prefix}': {existing_conflicts}. "
                "Use a distinct --seat-prefix or pass --force-clean-prefix.",
                file=sys.stderr,
            )
            _cleanup_temp_files()
            return 2

    routing_ok, routing_detail = verify_seatd_routing(args.model, args.server_url)
    if not routing_ok:
        print(f"ERROR: {routing_detail}", file=sys.stderr)
        _cleanup_temp_files()
        return 2
    print(f"[preflight] Verified seat routing: {routing_detail}")

    poller = LiveMetricsPoller(args.server_url, interval_s=args.poll_interval)
    replay_start_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    def _sig_handler(_signum: int, _frame: Any) -> None:
        cancel_event.set()
        raise KeyboardInterrupt()

    prev_sigterm = signal.signal(signal.SIGTERM, _sig_handler)
    try:
        poller.start()
        start_sample = poller.sample_once()
        if not start_sample.metrics_ok:
            print(
                f"ERROR: preflight /metrics scrape failed on {args.server_url}: {start_sample.metrics}",
                file=sys.stderr,
            )
            return 2
        print(
            f"[preflight] {args.server_url} healthy (scrape={start_sample.scrape_ms:.1f} ms, "
            f"hbm={start_sample.chip0_hbm_gib:.1f} GiB), "
            f"replaying mode={args.mode} across {len(specs)} real Claude Code seats..."
        )

        # Phase 1: Boot all seats and warm up pre-seeded cached lanes so TPU prefix cache + turn parking are hot.
        warm_specs = [s for s in specs if s.warmup_needed]
        print(
            f"[phase 1] Booting {len(specs)} real Claude Code seats "
            f"(warming {len(warm_specs)} seeded lanes, concurrency={args.warmup_concurrency})..."
        )
        launch_env = _seatd_launch_env()

        def _start_seat_if_needed(spec: LaneSpec, lr: LaneResult) -> bool:
            nonlocal in_flight_lifecycle
            with lifecycle_cond:
                if cancel_event.is_set():
                    return False
                if spec.seat_name in started_seats:
                    return True
                in_flight_lifecycle += 1
            try:
                resume_seeded = spec.seeded_history_tokens > 0
                declare_cmd, launch_cmd = build_seatd_commands(
                    spec,
                    work_dir=work_dir,
                    model_selector=args.model,
                    session_id=session_ids[spec.name],
                    work_label=args.work_label,
                    seat_group=args.seat_group,
                    effort=args.effort,
                    resume_seeded=resume_seeded,
                    add_dir=sandbox_dir,
                    if_absent=True,
                )
                d_proc = _run_cmd(declare_cmd, timeout=30.0, env=launch_env)
                if d_proc.returncode != 0:
                    lr.errors.append(f"seatd declare failed: {d_proc.stderr.strip() or d_proc.stdout.strip()}")
                    return False
                with lifecycle_cond:
                    owned_seats.add(spec.seat_name)
                    cancelled_now = cancel_event.is_set()
                if cancelled_now:
                    return False
                l_proc = _run_cmd(launch_cmd, timeout=45.0, env=launch_env)
                if l_proc.returncode != 0:
                    lr.errors.append(f"seatd launch failed: {l_proc.stderr.strip() or l_proc.stdout.strip()}")
                    return False
                with lifecycle_cond:
                    started_seats.add(spec.seat_name)
                    cancelled_after_launch = cancel_event.is_set()
                if cancelled_after_launch:
                    return False
                ok, detail = _wait_seat_ready(spec.seat_name, timeout_s=90.0, cancel_event=cancel_event)
                if not ok:
                    lr.errors.append(f"seat not ready: {detail}")
                    return False
                if not resume_seeded:
                    actual_sid = _discover_seat_session_id(spec.seat_name, l_proc.stdout)
                    if actual_sid:
                        tpath = project_dir / f"{actual_sid}.jsonl"
                        lr.session_id = actual_sid
                        lr.transcript_path = str(tpath)
                        with lifecycle_cond:
                            created_transcripts.add(tpath)
                    else:
                        lr.errors.append("could not resolve seatd session id for cold lane")
                        return False
                return True
            finally:
                with lifecycle_cond:
                    in_flight_lifecycle -= 1
                    if in_flight_lifecycle == 0:
                        lifecycle_cond.notify_all()

        def _prepare_seat(spec_and_idx: tuple[int, LaneSpec]) -> None:
            idx, spec = spec_and_idx
            lr = lane_results[spec.name]
            if cancel_event.is_set() or not _start_seat_if_needed(spec, lr):
                return
            if not spec.warmup_needed:
                print(f"  [ready ] {spec.seat_name}: cold seat booted & idle (0 tokens sent)")
                return
            warm_prompt = (
                f"Confirm you have the prior conversation loaded for lane {idx + 1} by replying in "
                f"one sentence (under 20 words) with the word READY."
            )
            tm = _send_turn_and_wait(
                spec.seat_name,
                warm_prompt,
                transcript_path=Path(lr.transcript_path),
                phase="warmup",
                turn_idx=0,
                timeout_s=args.turn_timeout,
                cancel_event=cancel_event,
            )
            lr.warmup_turns.append(tm)
            print(
                f"  [warmup] {spec.seat_name}: ok={tm.ok} wall={tm.wall_ms:.0f} ms "
                f"chars={tm.reply_chars} {tm.error}"
            )

        _run_pool_cancelable(args.warmup_concurrency, _prepare_seat, list(enumerate(specs)), cancel_event)

        # Phase 2: Synchronized concurrent work-load storm!
        storm_start_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        storm_start_sample = poller.sample_once()
        storm_t0 = time.perf_counter()
        print(f"[phase 2] Launching synchronized concurrent storm across all {len(specs)} real Claude Code seats...")

        def _run_storm_lane(spec_and_idx: tuple[int, LaneSpec]) -> None:
            idx, spec = spec_and_idx
            lr = lane_results[spec.name]
            if cancel_event.is_set() or lr.errors or any(not t.ok for t in lr.warmup_turns):
                return
            if spec.start_delay_s > 0 and _sleep_cancelable(spec.start_delay_s, cancel_event):
                return
            if not _start_seat_if_needed(spec, lr):
                return
            for t_idx in range(spec.turns):
                if cancel_event.is_set():
                    break
                prompt = _prompt_for_lane(spec, t_idx, corpus, idx + 1)
                tm = _send_turn_and_wait(
                    spec.seat_name,
                    prompt,
                    transcript_path=Path(lr.transcript_path),
                    phase="storm",
                    turn_idx=t_idx,
                    timeout_s=args.turn_timeout,
                    interrupt_after_s=spec.interrupt_after_s,
                    cancel_event=cancel_event,
                )
                lr.storm_turns.append(tm)
                print(
                    f"  [storm] {spec.seat_name} turn {t_idx + 1}/{spec.turns}: "
                    f"ok={tm.ok} wall={tm.wall_ms:.0f} ms chars={tm.reply_chars} {tm.error}"
                )
                if not tm.ok:
                    break
                if t_idx + 1 < spec.turns and spec.inter_turn_pause_s > 0:
                    if _sleep_cancelable(spec.inter_turn_pause_s, cancel_event):
                        break

        _run_pool_cancelable(len(specs), _run_storm_lane, list(enumerate(specs)), cancel_event)

        storm_elapsed_s = time.perf_counter() - storm_t0
        end_sample = poller.sample_once()
        poller.stop()

        # Phase 3: Read storm-only deduplicated Claude Code transcript token usage & tool-call counts
        for lr in lane_results.values():
            if lr.transcript_path:
                stats = parse_transcript_stats(Path(lr.transcript_path), after_iso=storm_start_iso)
                lr.transcript_usage = stats["usages"]
                lr.tool_calls_observed = stats["tool_calls"]
                lr.read_tool_calls = stats["read_tool_calls"]
                lr.failed_tool_results = stats["failed_tool_results"]
                lr.min_prompt_tokens = stats["min_prompt_tokens"]
                lr.max_prompt_tokens = stats["max_prompt_tokens"]
                lr.max_uncached_prompt_tokens = stats["max_uncached_prompt_tokens"]
                lr.total_uncached_input_tokens = stats["total_uncached_input_tokens"]
                lr.compact_boundaries = stats["compact_boundaries"]
                lr.compact_pre_tokens = stats["compact_pre_tokens"]
                lr.total_output_tokens = stats["total_output_tokens"]
                lr.observed_models = stats["observed_models"]

        ordered_results = [lane_results[s.name] for s in specs]
        scorecard = evaluate_scorecard(
            baseline,
            storm_start_sample.metrics if storm_start_sample.metrics_ok else {},
            end_sample.metrics if end_sample.metrics_ok else {},
            poller.samples,
            ordered_results,
            storm_elapsed_s,
            storm_start_ts=storm_start_sample.ts,
            routing_verified=routing_ok,
            routing_detail=routing_detail,
        )
        md = format_markdown_report(scorecard, ordered_results)

        report_dir = Path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        json_out = report_dir / f"work-replay-{run_tag}.json"
        md_out = report_dir / f"work-replay-{run_tag}.md"
        json_out.write_text(
            json.dumps(
                {
                    "scorecard": scorecard,
                    "lanes": [asdict(lr) for lr in ordered_results],
                    "samples_count": len(poller.samples),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        md_out.write_text(md, encoding="utf-8")
        print("\n" + md)
        print(f"Reports saved: {md_out} and {json_out}")
        return 0 if scorecard["overall_pass"] else 1
    finally:
        cancel_event.set()
        signal.signal(signal.SIGTERM, prev_sigterm)
        poller.stop()
        if not args.keep_seats:
            # Wait for any in-flight seatd declare/launch to finish registering owned_seats before cleanup.
            with lifecycle_cond:
                deadline_drain = time.monotonic() + 35.0
                while in_flight_lifecycle > 0 and time.monotonic() < deadline_drain:
                    lifecycle_cond.wait(timeout=max(0.1, deadline_drain - time.monotonic()))
                to_clean = sorted(owned_seats)
            cleanup_seatd_seats(to_clean)
            # Re-drain in case anything registered right at the deadline.
            with lifecycle_cond:
                stragglers = sorted(owned_seats.difference(to_clean))
            if stragglers:
                cleanup_seatd_seats(stragglers)
            _cleanup_temp_files()
        else:
            print(f"[keep-seats] Retained seats and sandbox at {sandbox_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Replay work's live TPU workload on real Claude Code sessions via seatd."
    )
    ap.add_argument("--server-url", default=DEFAULT_SERVER_URL, help="TPU server base URL (default: http://127.0.0.1:8104)")
    ap.add_argument("--model", default=DEFAULT_SPLICE_MODEL, help="Splice Claude Code model selector")
    ap.add_argument("--mode", choices=("quick", "full", "chaos"), default="chaos", help="chaos (3 steady + 4 compactions + cold 200K resume + 5 subagents), quick, or full")
    ap.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT_PATH), help="Path to work perf-snapshot zip for baseline comparison")
    ap.add_argument("--work-dir", default=str(REPO_ROOT), help="Trusted working directory for Claude Code seats")
    ap.add_argument("--seat-prefix", default="torad-tpu-replay", help="Prefix for seatd seat names")
    ap.add_argument("--work-label", default=DEFAULT_WORK_LABEL, help="seatd --work label")
    ap.add_argument("--seat-group", default=DEFAULT_SEAT_GROUP, help="seatd --group name")
    ap.add_argument("--effort", default="high", help="Claude Code --effort level (work default: high)")
    ap.add_argument("--hot-turns", type=int, default=None, help="Override rapid-fire turn count for the 250K hot lane")
    ap.add_argument("--warmup-concurrency", type=int, default=2, help="Max concurrent warmup seats in Phase 1")
    ap.add_argument("--poll-interval", type=float, default=2.0, help="/metrics poll interval in seconds")
    ap.add_argument("--turn-timeout", type=float, default=300.0, help="Per-turn timeout in seconds")
    ap.add_argument("--with-disconnect", action="store_true", help="Include a mid-stream seatd interrupt cancel lane")
    ap.add_argument("--no-cold-heavy", action="store_true", help="Skip the cold heavy 38K prefill lane")
    ap.add_argument("--force-clean-prefix", action="store_true", help="Stop/undeclare pre-existing seats with the same --seat-prefix before starting")
    ap.add_argument("--report-dir", default=str(REPO_ROOT / "reports"), help="Directory for JSON + Markdown reports")
    ap.add_argument("--keep-seats", action="store_true", help="Do not stop/undeclare seats or remove temp transcripts")
    ap.add_argument("--dry-run", action="store_true", help="Validate plan, snapshot parsing, and seatd commands without starting seats")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_replay(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
