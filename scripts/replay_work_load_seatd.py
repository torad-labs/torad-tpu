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

  # 16-lane high-effort real multi-turn + 110K-200K cold-fork soak with 0.5s freeze catcher
  python3 scripts/replay_work_load_seatd.py --mode soak16 --soak-minutes 20 --concurrency 16
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from typing import Any, Callable, Sequence
import urllib.error
from urllib.parse import urlparse
import urllib.request
import uuid
import zipfile
import zlib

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
SOAK16_ALLOWED_TOOLS = (
    "Read,Edit,MultiEdit,Write,Glob,Grep,Task,Agent,TodoWrite,"
    "Bash(git status:*),Bash(git diff:*),Bash(git log:*),Bash(git show:*),"
    "Bash(ls:*),Bash(wc:*),Bash(head:*)"
)
SOAK16_DISALLOWED_TOOLS = (
    "WebFetch,WebSearch,NotebookEdit,"
    "Bash(git push:*),Bash(git commit:*),Bash(git reset:*),Bash(git stash:*),"
    "Bash(gh:*),Bash(curl:*),Bash(rm:*),Bash(gcloud:*),Bash(ssh:*)"
)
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
class ColdRotationRecord:
    rotation_idx: int
    session_id: str
    transcript_path: str
    run_nonce: str
    seeded_cold_tokens_est: int
    turn1_prompt_tokens: int = 0
    turn1_cached_tokens: int = 0
    turn1_uncached_tokens: int = 0
    turn1_wall_ms: float = 0.0
    followup_turns_ok: int = 0
    measured_protocol_overhead_tokens: int = 0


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
    edit_or_write_calls: int = 0
    subagent_calls: int = 0
    png_read_calls: int = 0
    pdf_read_calls: int = 0
    thinking_blocks_observed: int = 0
    http_4xx_5xx_errors: int = 0
    failed_tool_results: int = 0
    min_prompt_tokens: int = 0
    max_prompt_tokens: int = 0
    max_uncached_prompt_tokens: int = 0
    total_uncached_input_tokens: int = 0
    compact_boundaries: int = 0
    compact_pre_tokens: int = 0
    total_output_tokens: int = 0
    observed_models: list[str] = field(default_factory=list)
    cold_rotations: list[ColdRotationRecord] = field(default_factory=list)
    multimodal_grounded_terms: list[str] = field(default_factory=list)
    expected_png_canary: str = ""
    expected_pdf_canary: str = ""
    assistant_reply_corpus: str = ""
    all_transcript_paths: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class HealthPollSample:
    ts: float
    elapsed_s: float
    latency_ms: float
    status_code: int
    ok: bool
    active_decode_sessions: int = 0
    prefilling_sessions: int = 0
    pending_requests: int = 0
    inflight_requests: int = 0
    watchdog_healthy: bool = True
    watchdog_stall_seconds: float = 0.0
    scheduler_alive: bool = True


@dataclass
class FreezeIncident:
    ts: float
    elapsed_s: float
    endpoint: str
    latency_ms: float
    status_code: int
    active_decode_sessions: int = 0
    prefilling_sessions: int = 0
    pending_requests: int = 0
    detail: str = ""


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
    health_ms: float = 0.0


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
    concurrency: int = 16,
) -> list[LaneSpec]:
    """Construct concurrent Claude Code lanes mirroring work's gateway-last20.csv or soak16."""
    if mode == "soak16":
        return build_soak16_lane_specs(concurrency=concurrency, seat_prefix=seat_prefix)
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


_DIRECT_ENDPOINT_ACTIVE = False


def _resolve_direct_claude_binary() -> str:
    """Resolve the newest native Claude Code binary under ~/.local/share/claude/versions/."""
    ver_dir = Path.home() / ".local" / "share" / "claude" / "versions"
    if ver_dir.is_dir():
        cands = [p for p in ver_dir.iterdir() if p.is_file() and os.access(p, os.X_OK)]
        if cands:
            cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return str(cands[0])
    return "claude"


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
    permission_mode: str = "auto",
    allowed_tools: str = ALLOWED_READONLY_TOOLS,
    disallowed_tools: str = DISALLOWED_MUTATING_TOOLS,
    direct_endpoint: str | None = None,
) -> tuple[list[str], list[str]]:
    """Build `(declare_cmd, launch_cmd)` for a real Claude Code seat via seatd.

    Uses `seatd declare --if-absent` + `seatd resume --session <id>` for seeded
    transcripts (so seatd passes `--resume <id>` without injecting a conflicting
    `--session-id`, and never collides with another active run), and `seatd declare`
    + `seatd start` for cold lanes. Disables unrelated MCP servers via
    `--strict-mcp-config`, grants read-only access to the sandbox corpus via
    `--add-dir` + `--allowedTools Read,Grep,Glob` (or full isolated clone tools in
    `soak16`), and sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to match splice.toml's
    294,912-token window.
    """
    env_ctx = f"CLAUDE_CODE_MAX_CONTEXT_TOKENS={TARGET_CONTEXT_WINDOW_TOKENS}"
    provider = _resolve_direct_claude_binary() if direct_endpoint else "claude"
    declare_cmd = [
        "seatd",
        "declare",
        spec.seat_name,
        "--provider",
        provider,
        "--work-dir",
        str(work_dir),
        "--effort",
        effort,
        "--work",
        work_label,
        "--env",
        env_ctx,
        "--json",
    ]
    if not direct_endpoint:
        declare_cmd.extend(["--model", model_selector])
    if direct_endpoint:
        ep = direct_endpoint.rstrip("/")
        declare_cmd.extend([
            "--env",
            f"ANTHROPIC_BASE_URL={ep}",
            "--env",
            "ANTHROPIC_AUTH_TOKEN=local-bench",
        ])
    if if_absent:
        declare_cmd.append("--if-absent")
    if seat_group:
        declare_cmd.extend(["--group", seat_group])
    if resume_seeded and not direct_endpoint:
        declare_cmd.extend(["--harness-session", session_id])
    extra_args = [
        "--effort",
        effort,
        "--permission-mode",
        permission_mode,
        "--allowedTools",
        allowed_tools,
        "--disallowedTools",
        disallowed_tools,
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
    ]
    if direct_endpoint:
        extra_args = ["--model", model_selector, *extra_args]
        if resume_seeded:
            extra_args = ["--resume", session_id, *extra_args]
        elif session_id:
            extra_args = ["--session-id", session_id, *extra_args]
    if add_dir is not None:
        extra_args.extend(["--add-dir", str(add_dir)])
    declare_cmd.append("--")
    declare_cmd.extend(extra_args)
    if resume_seeded and not direct_endpoint:
        launch_cmd = ["seatd", "resume", spec.seat_name, "--session", session_id, "--json"]
    else:
        launch_cmd = ["seatd", "start", spec.seat_name, "--env", env_ctx]
        if direct_endpoint:
            ep = direct_endpoint.rstrip("/")
            launch_cmd.extend([
                "--env", f"ANTHROPIC_BASE_URL={ep}",
                "--env", "ANTHROPIC_AUTH_TOKEN=local-bench",
            ])
        launch_cmd.append("--json")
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
    """Poll /health (optionally at 0.5s freeze-catcher cadence) and /metrics without interfering with seats."""

    def __init__(
        self,
        server_url: str,
        interval_s: float = 2.0,
        *,
        health_interval_s: float | None = None,
        freeze_threshold_ms: float = 1000.0,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.interval_s = max(0.5, float(interval_s))
        self.health_interval_s: float | None = (
            max(0.1, float(health_interval_s)) if health_interval_s is not None else None
        )
        self.freeze_threshold_ms = float(freeze_threshold_ms)
        self.samples: list[MetricsSample] = []
        self.health_samples: list[HealthPollSample] = []
        self.freeze_incidents: list[FreezeIncident] = []
        self.http_5xx_count: int = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="tpu-metrics-poller", daemon=True)
        self._health_thread: threading.Thread | None = (
            threading.Thread(target=self._health_loop, name="tpu-freeze-catcher", daemon=True)
            if self.health_interval_s is not None
            else None
        )

    def start(self) -> None:
        self._t0 = time.monotonic()
        self._thread.start()
        if self._health_thread is not None:
            self._health_thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self._health_thread is not None and self._health_thread.is_alive():
            self._health_thread.join(timeout=5.0)

    def _record_health_observation(
        self,
        h_code: int,
        h_ms: float,
        h_body: Any,
        *,
        now_wall: float,
        elapsed_s: float,
    ) -> HealthPollSample:
        body = h_body if isinstance(h_body, dict) else {}
        upstream = body.get("upstream") if isinstance(body.get("upstream"), dict) else {}
        h_basic = h_code == 200 and body.get("status") == "ok" and body.get("ready") is not False
        wd_ok = bool(body.get("watchdog_healthy", upstream.get("watchdog_healthy", True)))
        sched_ok = bool(body.get("scheduler_alive", upstream.get("scheduler_alive", True)))
        can_ok = bool(body.get("canary_healthy", upstream.get("canary_healthy", True)))
        n_act = int(body.get("active_decode_sessions", upstream.get("active_decode_sessions", 0)) or 0)
        n_pf = int(body.get("prefilling_sessions", upstream.get("prefilling_sessions", 0)) or 0)
        n_pend = int(body.get("pending_requests", upstream.get("pending_requests", 0)) or 0)
        inflight = int(body.get("inflight_requests", upstream.get("inflight_requests", 0)) or 0)
        wd_stall = float(body.get("watchdog_stall_seconds", upstream.get("watchdog_stall_seconds", 0.0)) or 0.0)
        hs = HealthPollSample(
            ts=now_wall,
            elapsed_s=round(elapsed_s, 3),
            latency_ms=round(h_ms, 2),
            status_code=h_code,
            ok=(h_basic and wd_ok and sched_ok and can_ok),
            active_decode_sessions=n_act,
            prefilling_sessions=n_pf,
            pending_requests=n_pend,
            inflight_requests=inflight,
            watchdog_healthy=wd_ok,
            watchdog_stall_seconds=wd_stall,
            scheduler_alive=sched_ok,
        )
        with self._lock:
            self.health_samples.append(hs)
            if h_code >= 500 or h_code == 0:
                self.http_5xx_count += 1
            if h_ms >= self.freeze_threshold_ms or h_code >= 500 or h_code == 0:
                self.freeze_incidents.append(
                    FreezeIncident(
                        ts=now_wall,
                        elapsed_s=round(elapsed_s, 3),
                        endpoint="/health",
                        latency_ms=round(h_ms, 2),
                        status_code=h_code,
                        active_decode_sessions=n_act,
                        prefilling_sessions=n_pf,
                        pending_requests=n_pend,
                        detail=str(body.get("error") or body.get("status") or ""),
                    )
                )
        return hs

    def poll_health_once(self) -> HealthPollSample:
        h_code, h_ms, h_body = _http_get_json(f"{self.server_url}/health", timeout=5.0)
        now_mono = time.monotonic()
        return self._record_health_observation(
            h_code,
            h_ms,
            h_body,
            now_wall=time.time(),
            elapsed_s=max(0.0, now_mono - self._t0),
        )

    def sample_once(self) -> MetricsSample:
        h_code, h_ms, h_body = _http_get_json(f"{self.server_url}/health", timeout=5.0)
        now_mono = time.monotonic()
        now_wall = time.time()
        elapsed_s = max(0.0, now_mono - self._t0)
        if self.health_interval_s is None:
            self._record_health_observation(h_code, h_ms, h_body, now_wall=now_wall, elapsed_s=elapsed_s)
        h_basic = (
            h_code == 200
            and isinstance(h_body, dict)
            and h_body.get("status") == "ok"
            and h_body.get("ready") is not False
        )
        if h_basic:
            m_code, m_ms, m_body = _http_get_json(f"{self.server_url}/metrics", timeout=10.0)
            if m_code >= 500 or m_code == 0:
                with self._lock:
                    self.http_5xx_count += 1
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
            health_ms=round(h_ms, 2),
        )
        with self._lock:
            self.samples.append(sample)
        return sample

    def _health_loop(self) -> None:
        assert self.health_interval_s is not None
        while not self._stop.is_set():
            t_tick = time.monotonic()
            try:
                self.poll_health_once()
            except Exception:
                pass
            spent = time.monotonic() - t_tick
            self._stop.wait(max(0.02, self.health_interval_s - spent))

    def _loop(self) -> None:
        while not self._stop.is_set():
            t_tick = time.monotonic()
            try:
                self.sample_once()
            except Exception:
                pass
            spent = time.monotonic() - t_tick
            self._stop.wait(max(0.05, self.interval_s - spent))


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
        if _DIRECT_ENDPOINT_ACTIVE and "❯" in screen and "esc to interrupt" not in screen:
            return True, "prompt_ready"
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
    if _DIRECT_ENDPOINT_ACTIVE:
        single_line = " ".join(ln.strip() for ln in tagged_prompt.splitlines() if ln.strip())
        send = _run_cmd(
            ["seatd", "type", seat_name, single_line],
            timeout=30.0,
        )
        if send.returncode == 0:
            time.sleep(0.4)
            send = _run_cmd(["seatd", "send-keys", seat_name, "Enter"], timeout=10.0)
    else:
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
    turn_mono0 = time.monotonic()
    deadline = turn_mono0 + float(timeout_s)
    hard_deadline = turn_mono0 + (
        max(float(timeout_s), min(float(timeout_s) * 3.0, 900.0))
        if float(timeout_s) >= 30.0
        else float(timeout_s)
    )
    progress_extend_s = min(float(timeout_s), 180.0)

    def _transcript_sig(p: Path) -> tuple[int, int]:
        try:
            st = p.stat()
            return (int(st.st_size), int(st.st_mtime_ns))
        except OSError:
            return (0, 0)

    last_sig = _transcript_sig(transcript_path)
    if is_compact_cmd:
        done_now = _count_compact_boundaries(transcript_path) > pre_compact_count
    else:
        _, done_now = _has_completed_reply_for_marker(transcript_path, marker)
    if not done_now and not _DIRECT_ENDPOINT_ACTIVE:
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
        cur_sig = _transcript_sig(transcript_path)
        now_m = time.monotonic()
        if cur_sig[0] > last_sig[0]:
            last_sig = cur_sig
            deadline = min(hard_deadline, max(deadline, now_m + progress_extend_s))
        rem = deadline - now_m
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
        if _DIRECT_ENDPOINT_ACTIVE:
            st = _run_cmd(["seatd", "status", seat_name, "--json"], timeout=10.0)
            state, reply_text = _parse_seatd_activity_state(st.stdout) if st.returncode == 0 else ("unknown", "")
            if is_compact_cmd:
                compact_done = _count_compact_boundaries(transcript_path) > pre_compact_count
                if state == "dead" or compact_done:
                    if compact_done:
                        state = "idle"
                    break
            else:
                marker_seen, terminal_done = _has_completed_reply_for_marker(transcript_path, marker)
                if state == "dead" or (marker_seen and terminal_done):
                    if marker_seen and terminal_done:
                        state = "idle"
                    break
            if _sleep_cancelable(0.8, cancel_event):
                return TurnMetric(
                    turn_idx=turn_idx,
                    phase=phase,
                    started_at=started,
                    ended_at=time.time(),
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    ok=False,
                    error="cancelled",
                )
            continue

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
            "edit_or_write_calls": 0,
            "subagent_calls": 0,
            "png_read_calls": 0,
            "pdf_read_calls": 0,
            "thinking_blocks": 0,
            "http_4xx_5xx_errors": 0,
            "grounded_terms": [],
            "assistant_text": "",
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
    tool_inputs_by_id: dict[str, dict[str, Any]] = {}
    thinking_msg_ids: set[str] = set()
    assistant_texts_by_mid: dict[str, str] = {}
    http_error_rows = 0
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
        if rec_type in ("error", "api_error"):
            http_error_rows += 1
            continue
        if rec_type == "system":
            if obj.get("subtype") == "compact_boundary":
                compact_boundaries += 1
                meta = obj.get("compactMetadata")
                if isinstance(meta, dict):
                    pre_t = int(meta.get("preTokens", 0) or 0)
                    if pre_t > compact_pre_tokens:
                        compact_pre_tokens = pre_t
            elif obj.get("subtype") in ("api_error", "http_error"):
                http_error_rows += 1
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
        if obj.get("isApiErrorMessage") is True:
            err_txt = _extract_content_text(msg.get("content")).lower()
            if any(tok in err_txt for tok in ("400", "500", "502", "503", "504", "api error", "unsupported modality")):
                http_error_rows += 1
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
            text_chunks: list[str] = []
            for blk_idx, blk in enumerate(content):
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_use":
                    tid = str(blk.get("id") or f"{key}_tool_{blk_idx}")
                    tool_names_by_id[tid] = str(blk.get("name", ""))
                    t_in = blk.get("input")
                    if isinstance(t_in, dict):
                        tool_inputs_by_id[tid] = t_in
                elif btype in ("thinking", "redacted_thinking"):
                    if btype == "redacted_thinking" or str(blk.get("thinking", "")).strip():
                        thinking_msg_ids.add(key)
                elif btype == "text" and isinstance(blk.get("text"), str):
                    text_chunks.append(blk["text"])
            if text_chunks:
                joined = "\n".join(text_chunks)
                if len(joined) > len(assistant_texts_by_mid.get(key, "")):
                    assistant_texts_by_mid[key] = joined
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
    edit_or_write_calls = sum(1 for name in tool_names_by_id.values() if name in ("Edit", "MultiEdit", "Write"))
    subagent_calls = sum(1 for name in tool_names_by_id.values() if name in ("Task", "Agent"))
    png_reads = 0
    pdf_reads = 0
    for tid, tname in tool_names_by_id.items():
        if tname != "Read":
            continue
        tin = tool_inputs_by_id.get(tid) or {}
        fpath_str = str(tin.get("file_path") or tin.get("path") or "").lower()
        if fpath_str.endswith(".png") and tid not in failed_tool_ids:
            png_reads += 1
        elif fpath_str.endswith(".pdf") and tid not in failed_tool_ids:
            pdf_reads += 1
    combined_assistant_text = "\n".join(assistant_texts_by_mid.values())
    combined_assistant_lower = combined_assistant_text.lower()
    grounded_candidates = (
        "1024",
        "1280",
        "dspark",
        "hbm3",
        "ddr5",
        "nvme",
        "blockspec",
        "draft_depth",
        "prefill",
        "750",
    )
    grounded_terms = [term for term in grounded_candidates if term in combined_assistant_lower]
    total_output_tokens = sum(u["output_tokens"] for u in usages)
    return {
        "usages": usages,
        "tool_calls": len(tool_names_by_id),
        "read_tool_calls": read_calls,
        "edit_or_write_calls": edit_or_write_calls,
        "subagent_calls": subagent_calls,
        "png_read_calls": png_reads,
        "pdf_read_calls": pdf_reads,
        "thinking_blocks": len(thinking_msg_ids),
        "http_4xx_5xx_errors": http_error_rows,
        "grounded_terms": grounded_terms,
        "assistant_text": combined_assistant_text,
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
            if not lr.warmup_turns and lr.max_prompt_tokens == 0 and lr.seeded_tokens_est > 0:
                min_prompt = int(0.85 * lr.seeded_tokens_est)
            else:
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
    """Run worker tasks and ALWAYS wait for all threads to exit on any exception (`S5`)."""
    pool = ThreadPoolExecutor(max_workers=max(1, max_workers))
    futs = [pool.submit(fn, item) for item in items]
    try:
        for fut in as_completed(futs):
            fut.result()
    except BaseException:
        cancel_event.set()
        for fut in futs:
            fut.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)


# =============================================================================
# Soak16 Replay Suite: Real 16-Seat Multi-Turn Reasoning + 115K-200K Cold Forks
# =============================================================================

REAL_SOAK16_SOURCE_FILES: tuple[str, ...] = (
    "models/inkling2_small/serving/engine.py",
    "models/inkling2_small/serving/scheduler.py",
    "models/inkling2_small/serving/http_app.py",
    "models/inkling2_small/loader/sharded_checkpoint.py",
    "models/inkling2_small/kernels/moe_w4a8.py",
    "models/inkling2_small/kernels/attention.py",
    "models/inkling2_small/serving/admission.py",
    "models/inkling2_small/serving/turn_continuity.py",
    "models/inkling2_small/serving/prefix_cache.py",
    "models/inkling2_small/serving/prefill_storm_guard.py",
    "models/inkling2_small/serving/tiered_kv_manager.py",
    "models/inkling2_small/serving/session_parking.py",
    "models/inkling2_small/serving/async_decode_pipeline.py",
    "models/inkling2_small/serving/nvme_kv_tier.py",
)

SOAK16_SERVING_COMPACTION_FILES: tuple[str, ...] = (
    "models/inkling2_small/serving/scheduler.py",
    "models/inkling2_small/serving/admission.py",
    "models/inkling2_small/serving/prefill_storm_guard.py",
    "models/inkling2_small/serving/prefix_cache.py",
    "models/inkling2_small/serving/turn_continuity.py",
    "models/inkling2_small/serving/session_parking.py",
    "models/inkling2_small/serving/tiered_kv_manager.py",
    "models/inkling2_small/serving/nvme_kv_tier.py",
    "models/inkling2_small/serving/async_decode_pipeline.py",
    "models/inkling2_small/serving/adaptive_spec.py",
    "models/inkling2_small/serving/spec_depth_autotuner.py",
    "models/inkling2_small/serving/live_preemption.py",
    "models/inkling2_small/serving/disagg_kv_handoff.py",
    "models/inkling2_small/serving/slo_telemetry.py",
    "models/inkling2_small/serving/compile_cache_manifest.py",
    "models/inkling2_small/serving/cli.py",
)

SOAK16_PAGESEDIT_STEPS: tuple[tuple[str, str], ...] = (
    ("models/inkling2_small/serving/scheduler.py", "Interleaved prefill/decode loop and batch slot assembly"),
    ("models/inkling2_small/serving/admission.py", "Age-ordered admission queue and head-of-line skip bounds"),
    ("models/inkling2_small/serving/prefill_storm_guard.py", "Guaranteed prefill share and cold-token debt pacing"),
    ("models/inkling2_small/serving/prefix_cache.py", "Chained page hashing, refcounts, and BoundarySnapshot invariants"),
    ("models/inkling2_small/serving/turn_continuity.py", "Warm multi-turn continuation and sub-page tail resumption"),
    ("models/inkling2_small/serving/session_parking.py", "Async turn parking and idle HBM3 -> DDR5 offload"),
    ("models/inkling2_small/kernels/attention.py", "BlockSpec 1024-token paged Far-KV split-K attention kernel"),
    ("models/inkling2_small/kernels/moe_w4a8.py", "4-chip EP4/TP4 W4A8 MoE dispatch and tile sizing"),
    ("models/inkling2_small/kernels/fused_ops.py", "Fused Tuned DSpark Markov draft and Leviathan verification"),
    ("models/inkling2_small/kernels/flash_swa_prefill.py", "40-layer SWA ring buffer prefill and boundary capture"),
)

SOAK16_FOLLOWUPS: tuple[str, ...] = (
    (
        "Pick this work back up. The checkout may have moved on since we last talked: check "
        "`git status` and `git log -5` first, then re-read the files in our session (`Read` at least "
        "two concrete slices in `models/inkling2_small/`) and carry the engineering analysis forward. "
        "End with a structured summary of concrete invariants and any risks found."
    ),
    (
        "Review everything this session inspected or proposed for correctness bugs: re-read each "
        "relevant file section in `models/inkling2_small/serving/`, look for concurrency, KV-page "
        "refcount, or batch-padding edge cases that were missed, and write concrete `file:line` "
        "fix notes to `AUDIT_NOTES.md`."
    ),
    (
        "Write the pull request description for this work: what changed or was verified, why, and "
        "how it is tested. Read the involved files first so every `file:line` detail is accurate, "
        "then write the full PR writeup to `PR.md`."
    ),
)

_SYNTHETIC_FILLER_PATTERNS: tuple[str, ...] = (
    "lorem ipsum",
    "synthetic_pad",
    "token_filler",
    "xxxx" * 8,
    "aaaa" * 8,
)

# Compact 5x7 uppercase/digit/symbol bitmap font for pure-stdlib crisp PNG technical diagrams.
_FONT_5X7: dict[str, tuple[int, ...]] = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    ":": (0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C),
    "/": (0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10),
    ">": (0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10),
    "<": (0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    "%": (0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13),
}


def count_anthropic_messages_via_server(
    server_url: str,
    messages: list[dict[str, Any]],
    *,
    model_id: str = DEFAULT_SPLICE_MODEL,
    timeout: float = 15.0,
) -> int | None:
    """Count exact Inkling 2 tokens for `messages` via `{server_url}/v1/messages/count_tokens` (`S1`)."""
    url = f"{server_url.rstrip('/')}/v1/messages/count_tokens"
    payload = json.dumps({"model": model_id, "messages": messages}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if int(resp.status) != 200:
                return None
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            val = body.get("input_tokens")
            return int(val) if isinstance(val, int) and val > 0 else None
    except Exception:
        return None


def make_production_token_counter(
    *,
    server_url: str | None = None,
    tokenizer: Any = None,
    model_id: str = DEFAULT_SPLICE_MODEL,
) -> Callable[[list[dict[str, Any]]], int] | None:
    """Return an exact token-counting callable using a local `Tokenizer` or live `/v1/messages/count_tokens`."""
    tok = tokenizer
    if tok is None:
        cand_paths: list[Path] = []
        for env_key in ("TORAD_TPU_TOKENIZER", "INKLING_TEST_TOKENIZER"):
            tok_env = (os.environ.get(env_key) or "").strip()
            if tok_env:
                cand_paths.append(Path(tok_env))
        cand_paths.append(Path.home() / "weights" / "tokenizer.json")
        for cp in cand_paths:
            if cp.is_file():
                try:
                    from tokenizers import Tokenizer

                    tok = Tokenizer.from_file(str(cp))
                    break
                except Exception:
                    pass
    if tok is not None:
        from models.inkling2_small.serving.anthropic_count_tokens_endpoint import normalize_count_tokens_body
        from models.inkling2_small.serving.chat_format import render_inkling2_prompt

        def _local_count(messages: list[dict[str, Any]]) -> int:
            norm_msgs, norm_tools, effort = normalize_count_tokens_body(
                {"model": model_id, "messages": messages}, vision_enabled=False
            )
            prompt = render_inkling2_prompt(norm_msgs, tools=norm_tools, reasoning_effort=effort)
            return len(tok.encode(prompt, add_special_tokens=False).ids)

        return _local_count

    if server_url:
        probe = count_anthropic_messages_via_server(
            server_url, [{"role": "user", "content": "ping"}], model_id=model_id, timeout=5.0
        )
        if probe is not None and probe > 0:
            return lambda msgs: int(
                count_anthropic_messages_via_server(server_url, msgs, model_id=model_id) or 0
            )
    return None


def collect_real_torad_tpu_sources(
    repo_root: Path = REPO_ROOT,
) -> tuple[list[tuple[str, list[str]]], str]:
    """Load real Python source files and genuine git log/diff context from `torad-tpu`."""
    sources: list[tuple[str, list[str]]] = []
    for rel in REAL_SOAK16_SOURCE_FILES:
        fpath = repo_root / rel
        if fpath.is_file():
            lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if lines:
                sources.append((rel, lines))
    if not sources:
        for fpath in sorted(repo_root.rglob("*.py")):
            if ".venv" in fpath.parts or "__pycache__" in fpath.parts:
                continue
            rel = str(fpath.relative_to(repo_root))
            lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if lines:
                sources.append((rel, lines))
            if len(sources) >= 12:
                break
    if not sources:
        raise RuntimeError(f"No real Python source files found under {repo_root}")

    git_context_parts: list[str] = []
    if (repo_root / ".git").exists():
        log_proc = _run_cmd(["git", "-C", str(repo_root), "log", "--oneline", "-25"], timeout=10.0)
        if log_proc.returncode == 0 and log_proc.stdout.strip():
            git_context_parts.append("$ git log --oneline -25\n" + log_proc.stdout.strip())
        diff_proc = _run_cmd(
            ["git", "-C", str(repo_root), "diff", "HEAD~3", "--stat"],
            timeout=10.0,
        )
        if diff_proc.returncode == 0 and diff_proc.stdout.strip():
            git_context_parts.append("$ git diff HEAD~3 --stat\n" + diff_proc.stdout.strip())
        patch_proc = _run_cmd(
            [
                "git",
                "-C",
                str(repo_root),
                "show",
                "--no-color",
                "--unified=3",
                "HEAD",
                "--",
                "models/inkling2_small/serving/",
            ],
            timeout=15.0,
        )
        if patch_proc.returncode == 0 and patch_proc.stdout.strip():
            git_context_parts.append(
                "$ git show HEAD -- models/inkling2_small/serving/\n" + patch_proc.stdout[:28_000]
            )
    return sources, "\n\n".join(git_context_parts)


def _extract_python_symbols(snippet: str, limit: int = 4) -> list[str]:
    found: list[str] = []
    for line in snippet.splitlines():
        s = line.strip()
        if s.startswith("class ") or s.startswith("def ") or s.startswith("async def "):
            sym = s.split("(", 1)[0].split(":", 1)[0].strip()
            found.append(sym)
            if len(found) >= limit:
                break
    return found


def _entries_to_anthropic_messages(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for obj in entries:
        m = obj.get("message")
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role in ("user", "assistant"):
            msgs.append({"role": role, "content": m.get("content", "")})
    return msgs


def build_real_cold_fork_session_jsonl(
    transcript_path: Path,
    *,
    session_id: str,
    cwd: Path,
    repo_root: Path = REPO_ROOT,
    model_id: str = DEFAULT_SPLICE_MODEL,
    target_cold_tokens: int = 140_000,
    run_nonce: str | None = None,
    lane_index: int = 0,
    rotation_index: int = 0,
    count_tokens_fn: Callable[[list[dict[str, Any]]], int] | None = None,
    server_url: str | None = None,
) -> dict[str, Any]:
    """Construct a genuine Claude Code `.jsonl` transcript from real `torad-tpu` sources & git diffs (`S1`, `S8`).

    Guarantees:
      1. ZERO synthetic filler (`stdlib_chunks`, repeated padding, or fake log lines are never used).
      2. Places a unique `run_nonce` header in Turn 0 AND at line 1 of the VERY FIRST `Read`
         `tool_result` so zero conversation-body 1024-token KV pages match across forks (`0` cached
         conversation pages on Turn 1).
      3. Sizes the transcript accurately via `count_tokens_fn` / `/v1/messages/count_tokens` / local
         `Tokenizer` when available so Turn-1 uncached tokens land cleanly inside `[115K, 200K]`.
    """
    if target_cold_tokens < 4_000:
        raise ValueError(f"target_cold_tokens must be >= 4,000, got {target_cold_tokens}")
    nonce = (run_nonce or f"{uuid.uuid4().hex}-{time.time_ns()}").strip()
    if not nonce:
        raise ValueError("run_nonce must be non-empty")

    counter = count_tokens_fn or make_production_token_counter(server_url=server_url, model_id=model_id)
    sources, git_context = collect_real_torad_tpu_sources(repo_root)
    transcript_path.parent.mkdir(parents=True, exist_ok=True)

    # Note: numbered Python code + tool JSON tokenizes at ~2.55 chars/token on Inkling 2 BPE.
    # Use 2.55 as initial char budget, then bracket/trim with exact `counter` when available!
    chars_per_tok = 2.55
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    rot = (lane_index * 3 + rotation_index * 5) % len(sources)
    ordered_sources = sources[rot:] + sources[:rot]

    line_window = 420
    per_file_slices: list[list[tuple[str, int, int, str]]] = []
    for rel_path, file_lines in ordered_sources:
        f_slices: list[tuple[str, int, int, str]] = []
        for start_idx in range(0, len(file_lines), line_window):
            chunk_lines = file_lines[start_idx : start_idx + line_window]
            numbered = "".join(
                f"{start_idx + off + 1:6d}\t{ln}" for off, ln in enumerate(chunk_lines)
            )
            f_slices.append((rel_path, start_idx + 1, len(chunk_lines), numbered))
        per_file_slices.append(f_slices)
    max_depth = max((len(fs) for fs in per_file_slices), default=0)
    slices: list[tuple[str, int, int, str]] = [
        fs[depth_i]
        for depth_i in range(max_depth)
        for fs in per_file_slices
        if depth_i < len(fs)
    ]

    # Append remaining real `.py` files from `models/inkling2_small/` so large targets never repeat.
    core_seen = {rel for rel, _ in ordered_sources}
    for extra_p in sorted((repo_root / "models" / "inkling2_small").rglob("*.py")):
        rel_extra = str(extra_p.relative_to(repo_root))
        if rel_extra in core_seen or "__pycache__" in extra_p.parts:
            continue
        extra_lines = extra_p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        if not extra_lines:
            continue
        numbered_extra = "".join(
            f"{idx + 1:6d}\t{ln}" for idx, ln in enumerate(extra_lines[:800])
        )
        slices.append((rel_extra, 1, min(800, len(extra_lines)), numbered_extra))

    def _assemble_entries(char_budget: int) -> tuple[list[dict[str, Any]], list[str], int, int]:
        entries_loc: list[dict[str, Any]] = []
        parent_uuid: str | None = None

        def append_entry(entry_type: str, message: dict[str, Any]) -> None:
            nonlocal parent_uuid
            uid = str(uuid.uuid4())
            entries_loc.append(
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

        opening_prompt = (
            f"[cold-fork-nonce={nonce} lane={lane_index} rotation={rotation_index}]\n"
            f"Audit the TPU v5p-8 v3 serving stack in {cwd}: inspect `engine.py`, `scheduler.py`, "
            f"`http_app.py`, `sharded_checkpoint.py`, `moe_w4a8.py`, and `attention.py`, plus recent "
            f"git changes, focusing on cold-prefill fairness, batch draft depth K(B), and HTTP latency."
        )
        append_entry("user", {"role": "user", "content": opening_prompt})
        written_chars = len(opening_prompt)
        files_inc: list[str] = []
        files_set: set[str] = set()
        r_turns = 0
        step = 0

        for rel_path, line_offset, line_count, numbered_body in slices:
            if written_chars >= char_budget:
                break
            if step == 0:
                file_payload = (
                    f"     1\t# [torad-tpu cold-fork-nonce: {nonce}] "
                    f"session={session_id} lane={lane_index} rot={rotation_index} source={rel_path}\n"
                    + numbered_body
                )
            else:
                file_payload = numbered_body

            rem_chars = char_budget - written_chars
            if len(file_payload) > rem_chars + 1_024 and r_turns >= 6:
                cut_lines = file_payload[: max(512, rem_chars)].splitlines(keepends=True)
                file_payload = "".join(cut_lines)

            tid = f"toolu_coldfork_{lane_index}_{rotation_index}_{step:04d}"
            target_abs = str(cwd / rel_path)
            syms = _extract_python_symbols(numbered_body)
            sym_note = ", ".join(syms) if syms else Path(rel_path).name
            thinking_text = (
                f"Inspecting `{rel_path}` lines {line_offset}..{line_offset + line_count - 1} "
                f"(nonce={nonce[:12]}) to trace {sym_note} interactions with KV page allocation "
                f"and scheduler step pacing."
            )
            append_entry(
                "assistant",
                {
                    "id": f"msg_replay_coldfork_{lane_index}_{rotation_index}_{step:04d}",
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": [
                        {"type": "thinking", "thinking": thinking_text},
                        {
                            "type": "tool_use",
                            "id": tid,
                            "name": "Read",
                            "input": {
                                "file_path": target_abs,
                                "offset": line_offset,
                                "limit": line_count,
                            },
                        },
                    ],
                    "stop_reason": "tool_use",
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": max(256, int(written_chars / chars_per_tok)),
                        "output_tokens": 64,
                    },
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
                            "content": file_payload,
                            "is_error": False,
                        }
                    ],
                },
            )
            if rel_path not in files_set:
                files_set.add(rel_path)
                files_inc.append(rel_path)
            written_chars += len(thinking_text) + len(file_payload) + 180
            r_turns += 1
            step += 1

            if step == 2 and git_context and written_chars < char_budget:
                git_tid = f"toolu_coldfork_git_{lane_index}_{rotation_index}"
                git_payload = f"# [git-context nonce={nonce}]\n{git_context}"
                append_entry(
                    "assistant",
                    {
                        "id": f"msg_replay_coldfork_git_{lane_index}_{rotation_index}",
                        "type": "message",
                        "role": "assistant",
                        "model": model_id,
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "Checking recent commit history and serving diff stats in this checkout.",
                            },
                            {
                                "type": "tool_use",
                                "id": git_tid,
                                "name": "Bash",
                                "input": {
                                    "command": "git log --oneline -25 && git diff HEAD~3 --stat",
                                    "description": "Inspect recent serving commits and changed files",
                                },
                            },
                        ],
                        "stop_reason": "tool_use",
                        "stop_sequence": None,
                        "usage": {"input_tokens": int(written_chars / chars_per_tok), "output_tokens": 48},
                    },
                )
                append_entry(
                    "user",
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": git_tid,
                                "content": git_payload,
                                "is_error": False,
                            }
                        ],
                    },
                )
                written_chars += len(git_payload) + 180

        summary_text = (
            f"Completed initial code & diff inspection across {len(files_inc)} `torad-tpu` modules "
            f"({', '.join(Path(p).name for p in files_inc[:6])}) under fork `{nonce[:12]}`. "
            f"Key areas mapped: `LiveTPUv3Engine` paged KV & DSpark speculative verify, "
            f"`LiveTPUv3Scheduler` prefill/decode interleaving, `PrefillStormGuardV3` cold-token pacing, "
            f"and `http_app.py` `/health` + `/metrics` paths. Ready for follow-up analysis and edits."
        )
        append_entry(
            "assistant",
            {
                "id": f"msg_replay_coldfork_done_{lane_index}_{rotation_index}",
                "type": "message",
                "role": "assistant",
                "model": model_id,
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "Synthesizing architecture checkpoint before next interactive turn.",
                    },
                    {"type": "text", "text": summary_text},
                ],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": int(written_chars / chars_per_tok), "output_tokens": 96},
            },
        )
        written_chars += len(summary_text)
        return entries_loc, files_inc, r_turns, written_chars

    char_budget = int(target_cold_tokens * chars_per_tok)
    entries, files_included, read_turns, written_chars = _assemble_entries(char_budget)
    exact_tokens: int | None = None

    # When a production token counter (`Tokenizer` or `/v1/messages/count_tokens`) is available,
    # refine `char_budget` so actual tokenized conversation tokens match `target_cold_tokens` (`S1`)!
    if counter is not None:
        for _ in range(4):
            measured = counter(_entries_to_anthropic_messages(entries))
            if measured <= 0:
                break
            exact_tokens = measured
            if abs(measured - target_cold_tokens) <= max(1_000, int(0.015 * target_cold_tokens)):
                break
            ratio = target_cold_tokens / max(1, measured)
            char_budget = max(4_096, int(char_budget * ratio))
            entries, files_included, read_turns, written_chars = _assemble_entries(char_budget)
        if exact_tokens is not None:
            exact_tokens = counter(_entries_to_anthropic_messages(entries))

    serialized_lines = [json.dumps(obj, separators=(",", ":")) for obj in entries]
    raw_jsonl = "\n".join(serialized_lines) + "\n"
    lower_check = raw_jsonl.lower()
    for pat in _SYNTHETIC_FILLER_PATTERNS:
        if pat in lower_check:
            raise AssertionError(f"Synthetic filler pattern {pat!r} detected in cold-fork transcript")
    transcript_path.write_text(raw_jsonl, encoding="utf-8")

    reported_tokens = exact_tokens if (exact_tokens is not None and exact_tokens > 0) else int(written_chars / chars_per_tok)
    return {
        "session_id": session_id,
        "transcript_path": str(transcript_path),
        "run_nonce": nonce,
        "estimated_tokens": reported_tokens,
        "exact_tokens_counted": exact_tokens is not None and exact_tokens > 0,
        "total_chars": written_chars,
        "files_included": files_included,
        "read_turns": read_turns,
    }


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def write_soak16_architecture_png(png_path: Path, *, visual_canary: str | None = None) -> Path:
    """Render a crisp 1200x760 RGB technical architecture diagram PNG with an unforgeable visual canary (`S7`)."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1200, 760
    bg = bytes((248, 250, 252))
    buf = bytearray(bg * (width * height))
    canary_code = (visual_canary or f"V5PIMG-{secrets.token_hex(4).upper()}").strip().upper()

    def fill_rect(x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int]) -> None:
        xa, xb = max(0, x0), min(width, x1)
        ya, yb = max(0, y0), min(height, y1)
        if xa >= xb or ya >= yb:
            return
        row_bytes = bytes(rgb) * (xb - xa)
        span = (xb - xa) * 3
        for y in range(ya, yb):
            off = (y * width + xa) * 3
            buf[off : off + span] = row_bytes

    def draw_box(
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        fill_rgb: tuple[int, int, int],
        border_rgb: tuple[int, int, int],
        border_px: int = 3,
    ) -> None:
        fill_rect(x0, y0, x1, y1, border_rgb)
        fill_rect(x0 + border_px, y0 + border_px, x1 - border_px, y1 - border_px, fill_rgb)

    def draw_text(x: int, y: int, text: str, rgb: tuple[int, int, int], scale: int = 2) -> None:
        cx = x
        for ch in text.upper():
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for row_i, mask in enumerate(glyph):
                for col_i in range(5):
                    if mask & (1 << (4 - col_i)):
                        px = cx + col_i * scale
                        py = y + row_i * scale
                        fill_rect(px, py, px + scale, py + scale, rgb)
            cx += 6 * scale

    def draw_arrow_down(x: int, y0: int, y1: int, rgb: tuple[int, int, int]) -> None:
        fill_rect(x - 2, y0, x + 2, y1 - 8, rgb)
        for dy in range(10):
            half = max(1, 10 - dy)
            fill_rect(x - half, y1 - 10 + dy, x + half, y1 - 9 + dy, rgb)

    def draw_arrow_right(x0: int, x1: int, y: int, rgb: tuple[int, int, int]) -> None:
        fill_rect(x0, y - 2, x1 - 8, y + 2, rgb)
        for dx in range(10):
            half = max(1, 10 - dx)
            fill_rect(x1 - 10 + dx, y - half, x1 - 9 + dx, y + half, rgb)

    navy = (15, 23, 42)
    slate = (51, 65, 85)
    blue_border = (37, 99, 235)
    blue_fill = (219, 234, 254)
    teal_border = (13, 148, 136)
    teal_fill = (204, 251, 241)
    amber_border = (217, 119, 6)
    amber_fill = (254, 243, 199)
    purple_border = (124, 58, 237)
    purple_fill = (237, 233, 254)
    crimson = (185, 28, 28)

    fill_rect(0, 0, width, 74, navy)
    draw_text(36, 22, "TORAD TPU V5P-8 V3 SERVING ARCHITECTURE", (255, 255, 255), scale=3)

    draw_box(40, 95, 1160, 215, blue_fill, blue_border, border_px=3)
    draw_text(64, 114, "HTTP APP + LIVETPUV3SCHEDULER (AGE-ORDERED ADMISSION)", navy, scale=2)
    draw_text(64, 146, "PREFILL_CHUNK=2048  PENDING_MAX_AGE<15S  HEALTH_POLL=0.5S", slate, scale=2)
    draw_text(64, 176, "MAX_CONTEXT=327680  ADVERTISED_CONTEXT=294912  MAX_SLOTS=32", slate, scale=2)

    draw_arrow_down(320, 215, 260, blue_border)
    draw_arrow_down(880, 215, 260, purple_border)

    draw_box(40, 260, 580, 455, teal_fill, teal_border, border_px=3)
    draw_text(62, 280, "PAGED PREFILL + PREFIX CACHE", navy, scale=2)
    draw_text(62, 314, "BLOCKSPEC_PAGE_SIZE=1024", slate, scale=2)
    draw_text(62, 344, "GLOBAL_KV_PAGES=1280+ (INT8)", slate, scale=2)
    draw_text(62, 374, "SWA_40L_RING + SHORTCONV_48L", slate, scale=2)
    draw_text(62, 404, "COLD 120K TTFT < 60S / WARM P95 < 4S", teal_border, scale=2)

    draw_box(620, 260, 1160, 455, purple_fill, purple_border, border_px=3)
    draw_text(642, 280, "TUNED DSPARK 5L + ADAPTIVE K(B)", navy, scale=2)
    draw_text(642, 314, "W4A8 EP4/TP4 384 EXPERTS (TOP-8)", slate, scale=2)
    draw_text(642, 344, "BATCH_DRAFT_DEPTHS: B1=7 B4=5", slate, scale=2)
    draw_text(642, 374, "HIGH BATCH: B8=3 B16=3 B32=2", slate, scale=2)
    draw_text(642, 404, "SUSTAINED BOX DECODE >= 750 TOK/S", purple_border, scale=2)

    draw_arrow_down(310, 455, 500, amber_border)
    draw_arrow_down(890, 455, 500, amber_border)

    draw_box(40, 500, 380, 645, amber_fill, amber_border, border_px=3)
    draw_text(60, 522, "TIER-1 TPU HBM3", navy, scale=2)
    draw_text(60, 556, "4X V5P CHIPS (380 GIB)", slate, scale=2)
    draw_text(60, 588, "REFCOUNT PINNED PAGES", slate, scale=2)

    draw_arrow_right(380, 430, 572, amber_border)

    draw_box(430, 500, 770, 645, amber_fill, amber_border, border_px=3)
    draw_text(450, 522, "TIER-2 HOST DDR5", navy, scale=2)
    draw_text(450, 556, "HOST_KV_GB=128.0 GIB", slate, scale=2)
    draw_text(450, 588, "IDLE_OFFLOAD_TTL=1800S", slate, scale=2)

    draw_arrow_right(770, 820, 572, amber_border)

    draw_box(820, 500, 1160, 645, amber_fill, amber_border, border_px=3)
    draw_text(840, 522, "TIER-3 LOCAL NVME", navy, scale=2)
    draw_text(840, 556, "KV_DISK_GB=256.0 GIB", slate, scale=2)
    draw_text(840, 588, "WARM RESTART MANIFEST", slate, scale=2)

    # Large high-contrast visual-only canary banner (exists ONLY in PNG pixels, never in prompts/files!)
    draw_box(40, 665, 1160, 742, (255, 255, 255), crimson, border_px=4)
    draw_text(68, 692, f"VISUAL CANARY: {canary_code}", crimson, scale=3)

    row_stride = width * 3
    raw_scanlines = bytearray((row_stride + 1) * height)
    for y in range(height):
        dst_off = y * (row_stride + 1)
        raw_scanlines[dst_off] = 0
        src_off = y * row_stride
        raw_scanlines[dst_off + 1 : dst_off + 1 + row_stride] = buf[src_off : src_off + row_stride]

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(raw_scanlines), level=6)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    png_path.write_bytes(png_bytes)
    return png_path


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_soak16_technical_pdf(pdf_path: Path, *, document_canary: str | None = None) -> Path:
    """Write a spec-compliant 3-page technical PDF 1.4 report with an independent per-run canary (`S7`)."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc_canary = (document_canary or f"V5PPDF-{secrets.token_hex(4).upper()}").strip().upper()
    pages_lines: list[list[str]] = [
        [
            "TORAD TPU v5p-8 V3 Paged Serving Architecture Report (Page 1 of 3)",
            "====================================================================",
            "",
            "1. Core Engine & Memory Hierarchy Constants (cross-check vs engine.py & cli.py)",
            "   - Engine Class          : LiveTPUv3Engine (4-chip TPU v5p-8, TP=4 / EP=4)",
            "   - BlockSpec Page Size   : BLOCKSPEC_PAGE_SIZE = 1024 tokens per physical KV page",
            "   - Default Global Pages  : DEFAULT_GLOBAL_KV_PAGES = 1280 pages (auto-sized from free HBM3)",
            "   - Physical Max Context  : DEFAULT_MAX_CONTEXT = 327680 tokens (320 pages * 1024)",
            "   - Advertised Context    : DEFAULT_ADVERTISED_CONTEXT = 294912 tokens (+32K compact headroom)",
            "   - Max Active Slots      : DEFAULT_MAX_BATCH_SIZE = 32 concurrent decode slots",
            "   - Default Draft Depth   : DEFAULT_DRAFT_DEPTH = 7 (adaptive batch_draft_depths at B>=8)",
            "",
            "2. Three-Tier KV Cache & Recurrent Boundary State",
            "   - Tier-1 (TPU HBM3)     : INT8/INT4 paged global KV + 40L SWA ring + 48L ShortConv tails",
            "   - Tier-2 (Host DDR5)    : DEFAULT_HOST_KV_GB = 128.0 GiB, idle_offload_ttl_s = 1800.0 s",
            "   - Tier-3 (Local NVMe)   : DEFAULT_KV_DISK_GB = 256.0 GiB spilled pages & warm manifest",
            "   - Prefix Cache Digest   : Chained SHA-256(parent_hash || int32_le(page_tokens))",
        ],
        [
            "TORAD TPU v5p-8 Batch Draft Depth K(B) Scaling Table (Page 2 of 3)",
            "====================================================================",
            "",
            "Empirical MoE Coupon-Collector Trade-off (8 of 384 experts/token):",
            "Active verify tokens = B * (K + 1). Reducing K at high B lowers expert",
            "weight bandwidth per step and pushes sustained box throughput above 750+ tok/s.",
            "",
            "Batch B | Optimal K | Verify Q=K+1 | Est Step (ms) | E[tok/step] | Box Tok/s",
            "--------+-----------+--------------+---------------+-------------+----------",
            "   B=1  |    K=7    |     Q=8      |     10.2 ms   |    3.52     |  345 tok/s",
            "   B=2  |    K=7    |     Q=8      |     15.8 ms   |    3.50     |  443 tok/s",
            "   B=4  |    K=5    |     Q=6      |     21.4 ms   |    3.12     |  583 tok/s",
            "   B=8  |    K=3    |     Q=4      |     26.4 ms   |    2.48     |  752 tok/s",
            "  B=12  |    K=3    |     Q=4      |     33.5 ms   |    2.48     |  888 tok/s",
            "  B=16  |    K=3    |     Q=4      |     39.8 ms   |    2.46     |  989 tok/s",
            "  B=32  |    K=2    |     Q=3      |     54.2 ms   |    2.05     | 1210 tok/s",
            "",
            "Telemetry key in /metrics: dspark_by_batch (per-bucket steps & accepted tokens).",
        ],
        [
            "TORAD TPU v5p-8 Soak16 SLO & Starvation Gates (Page 3 of 3)",
            "====================================================================",
            "",
            "Hard Production Acceptance Gates under 16-Lane Concurrent Load:",
            "  Gate 1 (Reliability)     : 0 failed seats, 0 HTTP 5xx, 0 server_restarts",
            "  Gate 2 (Freeze Catcher)  : 0.5s /health poll max < 1.0s, p99 < 0.25s",
            "  Gate 3 (XLA Warmup)      : live_compile_stalls == 0 after startup warmup",
            "  Gate 4 (Prefill Fairness): max_current_wait_ms < 15000 ms; 115K-200K cold TTFT < 60.0s;",
            "                             warm (<4K uncached) TTFT p95 < 4.0s, p99 < 10.0s",
            "  Gate 5 (Decode Scaling)  : sustained >= 750 tok/s decode at >= 10 active slots",
            "  Gate 6 (Multimodal)      : PNG + multi-page PDF pixel canaries verified, 0 HTTP 400/500",
            "",
            "Prefill Pacing Parameters (prefill_storm_guard.py & warmup_planner.py):",
            "  - Essential Prefill Chunk : ESSENTIAL_PREFILL_CHUNKS = (2048,)",
            "  - Essential Decode Buckets: ESSENTIAL_DECODE_BUCKETS = (1, 8)",
            "  - Secondary Decode Buckets: (4, 12, 2, 16, 24, 32)",
        ],
    ]

    objects: dict[int, bytes] = {}
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>"

    page_obj_ids: list[int] = []
    next_id = 4
    for p_idx, lines in enumerate(pages_lines):
        page_id = next_id
        stream_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)

        cmds = [
            "0.15 0.35 0.75 RG",
            "1.5 w",
            "36 36 540 720 re S",
            "BT",
            "/F1 9.5 Tf",
            "48 730 Td",
            "14 TL",
        ]
        for l_idx, line in enumerate(lines):
            esc = _pdf_escape(line)
            if l_idx == 0:
                cmds.append(f"({esc}) Tj")
            else:
                cmds.append(f"T* ({esc}) Tj")
        cmds.append(f"T* T* (--- End of Page {p_idx + 1} ---) Tj")
        cmds.append("ET")
        if p_idx == 2:
            # Render the per-run PDF canary strictly as vector pixel rectangles (`re f`), NEVER as a
            # `Tj` text string, so text-only extraction cannot read it — PDFium bitmap rendering +
            # Inkling2v vision encoding is required (`S7`)!
            cmds.extend(
                [
                    "q",
                    "0.72 0.11 0.11 RG",
                    "1.0 1.0 1.0 rg",
                    "2.5 w",
                    "54 120 504 96 re B",
                    "0.72 0.11 0.11 rg",
                ]
            )
            banner_label = f"PDF CANARY: {doc_canary}"
            cx = 63.0
            y_top = 186.0
            cell_w = 2.9
            cell_h = 3.8
            for ch in banner_label.upper():
                glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
                for row_i, mask in enumerate(glyph):
                    py = y_top - (row_i + 1) * cell_h
                    for col_i in range(5):
                        if mask & (1 << (4 - col_i)):
                            px = cx + col_i * cell_w
                            cmds.append(f"{px:.1f} {py:.1f} {cell_w:.1f} {cell_h:.1f} re f")
                cx += 6.0 * cell_w
            cmds.append("Q")
        stream_bytes = ("\n".join(cmds) + "\n").encode("ascii", errors="replace")

        objects[stream_id] = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream"
        )
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {stream_id} 0 R >>"
        ).encode("ascii")

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects[2] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_ids)} >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    max_obj_id = next_id - 1
    for oid in range(1, max_obj_id + 1):
        offsets[oid] = len(out)
        out.extend(f"{oid} 0 obj\n".encode("ascii"))
        out.extend(objects[oid])
        out.extend(b"\nendobj\n")

    xref_offset = len(out)
    out.extend(f"xref\n0 {max_obj_id + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for oid in range(1, max_obj_id + 1):
        out.extend(f"{offsets[oid]:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {max_obj_id + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    pdf_path.write_bytes(bytes(out))
    return pdf_path


def cleanup_disposable_path(target: Path) -> None:
    """Clean up a disposable scratch clone or file via `trash` when available, else `/tmp` rmtree."""
    if not target.exists() and not target.is_symlink():
        return
    trash_bin = shutil.which("trash")
    if trash_bin:
        proc = _run_cmd([trash_bin, str(target)], timeout=20.0)
        if proc.returncode == 0 and not target.exists():
            return
    resolved = str(target.resolve())
    tmp_root = str(Path(tempfile.gettempdir()).resolve())
    if resolved.startswith(tmp_root + os.sep) or resolved.startswith("/tmp/"):
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target, ignore_errors=True)
        else:
            target.unlink(missing_ok=True)


def create_soak16_scratch_clone(
    repo_root: Path,
    clone_dir: Path,
    *,
    include_multimodal_assets: bool = False,
) -> dict[str, Any]:
    """Create an isolated disposable git clone of `torad-tpu` for one soak16 seat."""
    clone_dir.parent.mkdir(parents=True, exist_ok=True)
    if (repo_root / ".git").exists():
        proc = _run_cmd(
            ["git", "clone", "--quiet", "--shared", str(repo_root), str(clone_dir)],
            timeout=60.0,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"git clone --shared failed for {clone_dir}: {proc.stderr.strip() or proc.stdout.strip()}"
            )
    else:
        clone_dir.mkdir(parents=True, exist_ok=True)
        for src in repo_root.rglob("*.py"):
            if ".venv" in src.parts or "__pycache__" in src.parts:
                continue
            rel = src.relative_to(repo_root)
            dst = clone_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    (clone_dir / "docs" / "design").mkdir(parents=True, exist_ok=True)
    kernels_dir = clone_dir / "models" / "inkling2_small" / "kernels"
    ops_link = clone_dir / "models" / "inkling2_small" / "ops"
    if kernels_dir.is_dir() and not ops_link.exists():
        try:
            ops_link.symlink_to("kernels")
        except OSError:
            pass

    info: dict[str, Any] = {"clone_dir": clone_dir}
    if include_multimodal_assets:
        assets_dir = clone_dir / "docs" / "assets"
        png_canary = f"V5PIMG-{secrets.token_hex(4).upper()}"
        pdf_canary = f"V5PPDF-{secrets.token_hex(4).upper()}"
        info["png_canary"] = png_canary
        info["pdf_canary"] = pdf_canary
        info["png_path"] = write_soak16_architecture_png(
            assets_dir / "tpu_v3_serving_architecture.png", visual_canary=png_canary
        )
        info["pdf_path"] = write_soak16_technical_pdf(
            assets_dir / "tpu_v3_batch_scaling_report.pdf", document_canary=pdf_canary
        )
    return info


def build_soak16_lane_specs(
    *,
    concurrency: int = 16,
    seat_prefix: str = "torad-tpu-soak16",
) -> list[LaneSpec]:
    """Build the 16-lane `soak16` schedule: 10 active multi-turn reasoning/decode + 6 heavy cold forks."""
    if concurrency < 2:
        raise ValueError(f"soak16 concurrency must be >= 2, got {concurrency}")
    if concurrency == 16:
        n_active = 10
        n_cold = 6
    else:
        n_cold = max(1, round(concurrency * 6 / 16))
        n_active = max(1, concurrency - n_cold)

    active_templates: list[tuple[str, str, int, float, float, str]] = [
        ("pagesedit-1", "soak_pagesedit", 64_000, 0.0, 0.5, "medium"),
        ("pagesedit-2", "soak_pagesedit", 64_000, 0.4, 0.5, "medium"),
        ("longwrite-1", "soak_longwrite", 72_000, 0.8, 0.5, "long"),
        ("longwrite-2", "soak_longwrite", 72_000, 1.2, 0.5, "long"),
        ("explore-1", "soak_explore", 85_000, 1.6, 0.5, "long"),
        ("review-1", "soak_review", 90_000, 2.0, 0.5, "long"),
        ("compaction-1", "soak_compaction", 145_000, 2.4, 0.4, "medium"),
        ("subagents-1", "soak_subagents", 85_000, 2.8, 0.8, "long"),
        ("multimodal-1", "soak_multimodal", 60_000, 3.2, 0.6, "medium"),
        ("multimodal-2", "soak_multimodal", 60_000, 3.6, 0.6, "medium"),
    ]
    specs: list[LaneSpec] = []
    for idx in range(n_active):
        base_name, role, target_toks, delay_s, pause_s, out_hint = active_templates[idx % len(active_templates)]
        suffix = "" if idx < len(active_templates) else f"-extra{idx + 1}"
        lname = f"{base_name}{suffix}"
        specs.append(
            LaneSpec(
                name=lname,
                seat_name=f"{seat_prefix}-{lname}",
                role=role,
                target_total_tokens=target_toks,
                seeded_history_tokens=0,
                start_delay_s=delay_s,
                turns=10 if role == "soak_pagesedit" else 6,
                inter_turn_pause_s=pause_s,
                warmup_needed=False,
                expected_output_hint=out_hint,
            )
        )

    # Keep cold-fork targets strictly inside [122_000, 152_000] so Turn 1 (+ Claude Code post-<env>
    # skills/instructions + user follow-up prompt) lands cleanly inside [115_000, 200_000] uncached (`S1`)!
    cold_history_targets = (122_000, 128_000, 134_000, 140_000, 146_000, 152_000)
    for c_idx in range(n_cold):
        cold_hist = cold_history_targets[c_idx % len(cold_history_targets)]
        lname = f"cold-fork-{c_idx + 1}"
        specs.append(
            LaneSpec(
                name=lname,
                seat_name=f"{seat_prefix}-{lname}",
                role="soak_cold_fork",
                target_total_tokens=cold_hist + CLAUDE_CODE_OVERHEAD_TOKENS,
                seeded_history_tokens=cold_hist,
                start_delay_s=12.0 + c_idx * 65.0,
                turns=3,  # Turn 1 cold 115K-200K prefill + Turns 2..3 warm follow-ups per rotation
                inter_turn_pause_s=0.5,
                warmup_needed=False,
                expected_output_hint="medium",
            )
        )
    return specs


def soak16_prompt_for_turn(
    spec: LaneSpec,
    turn_idx: int,
    clone_info: dict[str, Any],
    *,
    lane_index: int = 0,
) -> str:
    """Build genuine multi-turn engineering prompts modeled 1:1 on `swarm-harness/scenarios.tsv` + `followups.txt`."""
    clone_dir: Path = clone_info["clone_dir"]
    if spec.role == "soak_cold_fork":
        return SOAK16_FOLLOWUPS[turn_idx % len(SOAK16_FOLLOWUPS)]

    if spec.role == "soak_pagesedit":
        doc_rel = f"docs/design/soak-architecture-notes-{lane_index + 1}.md"
        step_mod, step_topic = SOAK16_PAGESEDIT_STEPS[turn_idx % len(SOAK16_PAGESEDIT_STEPS)]
        if turn_idx == 0:
            return (
                f"Read `{step_mod}` (offset 1, limit 180) in `{clone_dir}`. Then create `{doc_rel}` "
                f"using `Write` with a clear title and Section 1 (~280 words) analyzing {step_topic} "
                f"with exact `file:line` citations."
            )
        if turn_idx < 10:
            return (
                f"Step {turn_idx + 1}/10: Read `{step_mod}` (offset 1, limit 200) and `Read` the tail of "
                f"`{doc_rel}`. Then use `Edit` to append Section {turn_idx + 1} (~280 words) covering "
                f"{step_topic}, citing exact functions and invariants."
            )
        return SOAK16_FOLLOWUPS[(turn_idx - 10) % len(SOAK16_FOLLOWUPS)]

    if spec.role == "soak_longwrite":
        if turn_idx == 0:
            if lane_index % 2 == 0:
                return (
                    "Read `BENCHMARK_FINDINGS.md`, `models/inkling2_small/serving/prefill_storm_guard.py`, "
                    "and `models/inkling2_small/serving/admission.py`. Then write a comprehensive 2,500-word "
                    "technical design document to `docs/design/prefill-fairness-and-batch-scaling.md` in one "
                    "continuous pass covering age-ordered prefill admission, chunked prefill shares alongside "
                    "16 active decode slots, failure modes, and SLO math. Write the full 2,500 words in one go."
                )
            return (
                "Read `README.md`, `models/inkling2_small/serving/spec_depth_autotuner.py`, and "
                "`models/inkling2_small/serving/tiered_kv_manager.py`. Then write a comprehensive 2,500-word "
                "technical design document to `docs/design/adaptive-dspark-and-tiered-kv.md` in one continuous "
                "pass covering adaptive `batch_draft_depths` K(B) for W4A8 MoE expert bandwidth, HBM3/DDR5/NVMe "
                "KV tiering, eviction invariants, and benchmark methodology. Write the full 2,500 words in one go."
            )
        if turn_idx % 2 == 1:
            return (
                "Read `models/inkling2_small/serving/slo_telemetry.py` and the design document you wrote in "
                "`docs/design/`, then write a 2,500-word companion verification & failure-injection specification "
                "to `docs/design/soak-verification-matrix.md` in one continuous pass with concrete equations "
                "and edge-case tables."
            )
        return SOAK16_FOLLOWUPS[(turn_idx // 2) % len(SOAK16_FOLLOWUPS)]

    if spec.role == "soak_explore":
        if turn_idx == 0:
            return (
                "Explain exactly how a `/v1/messages` request flows through `torad-tpu` from HTTP arrival "
                "to speculative decode token emission. Read `models/inkling2_small/serving/http_app.py`, "
                "`models/inkling2_small/serving/scheduler.py`, `models/inkling2_small/serving/admission.py`, "
                "and `models/inkling2_small/serving/turn_continuity.py`, tracing the exact call path and lock "
                "boundaries with `file:line` references. Be thorough."
            )
        return SOAK16_FOLLOWUPS[(turn_idx - 1) % len(SOAK16_FOLLOWUPS)]

    if spec.role == "soak_review":
        if turn_idx == 0:
            return (
                "Act as a senior PR reviewer. Run `git log --oneline -30` and `git diff HEAD~10 --stat` "
                "(or `git show --stat HEAD` if shallow), read the largest changed files under "
                "`models/inkling2_small/serving/` in full sections using `Read`, and write a thorough "
                "architectural & bug review with `file:line` findings to `REVIEW_FINDINGS.md`."
            )
        return SOAK16_FOLLOWUPS[(turn_idx - 1) % len(SOAK16_FOLLOWUPS)]

    if spec.role == "soak_compaction":
        cycle_pos = turn_idx % 7
        if cycle_pos == 6:
            return (
                "/compact Preserve every `models/inkling2_small/serving/*.py` module name read so far, "
                "its exported classes/functions, KV-page invariants, and open concurrency risks."
            )
        b_start = (cycle_pos * 3) % len(SOAK16_SERVING_COMPACTION_FILES)
        batch_files = [
            SOAK16_SERVING_COMPACTION_FILES[(b_start + k) % len(SOAK16_SERVING_COMPACTION_FILES)]
            for k in range(3)
        ]
        joined = ", ".join(f"`{f}`" for f in batch_files)
        return (
            f"Read each of these `models/inkling2_small/serving/` files in full one by one (do not skip): "
            f"{joined}. After reading all three, write a structured inventory of every exported class and "
            f"key function with line numbers and state invariants."
        )

    if spec.role == "soak_subagents":
        trios = (
            (
                "models/inkling2_small/serving/scheduler.py",
                "models/inkling2_small/serving/admission.py",
                "models/inkling2_small/serving/turn_continuity.py",
            ),
            (
                "models/inkling2_small/serving/prefill_storm_guard.py",
                "models/inkling2_small/serving/prefix_cache.py",
                "models/inkling2_small/serving/session_parking.py",
            ),
            (
                "models/inkling2_small/serving/spec_depth_autotuner.py",
                "models/inkling2_small/serving/tiered_kv_manager.py",
                "models/inkling2_small/serving/live_preemption.py",
            ),
        )
        if turn_idx % 2 == 0:
            m1, m2, m3 = trios[(turn_idx // 2) % len(trios)]
            return (
                f"Spawn three subagents in parallel (using the `Agent` or `Task` tool): "
                f"subagent 1 audits `{m1}`, subagent 2 audits `{m2}`, and subagent 3 audits `{m3}`, "
                f"each checking for correctness bugs, starvation risks, and lock/refcount edge cases. "
                f"Synthesize their findings into one ranked report in `SUBAGENT_AUDIT.md`."
            )
        return SOAK16_FOLLOWUPS[(turn_idx // 2) % len(SOAK16_FOLLOWUPS)]

    if spec.role == "soak_multimodal":
        png_p = clone_info.get("png_path", clone_dir / "docs/assets/tpu_v3_serving_architecture.png")
        pdf_p = clone_info.get("pdf_path", clone_dir / "docs/assets/tpu_v3_batch_scaling_report.pdf")
        if turn_idx == 0:
            # Never reveal the canary values in the prompt (`S7`): the model MUST read PNG pixels & PDF page bitmaps!
            return (
                f"Use the native `Read` tool on BOTH `{png_p}` (the architecture diagram PNG) AND `{pdf_p}` "
                f"(all 3 pages of the technical PDF report). In your reply AND in `MULTIMODAL_VERIFICATION.md`, "
                f"quote verbatim BOTH the `VISUAL CANARY` code shown inside the PNG banner AND the "
                f"`PDF CANARY` code rendered inside the bottom visual banner of Page 3 of the PDF, then `Read` "
                f"`models/inkling2_small/serving/cli.py` (offset 1, limit 120) and "
                f"`models/inkling2_small/serving/engine.py` (offset 3540, limit 80) to cross-check "
                f"`BLOCKSPEC_PAGE_SIZE`, `DEFAULT_GLOBAL_KV_PAGES`, `DEFAULT_DRAFT_DEPTH`, and the `(B, K)` table."
            )
        if turn_idx % 2 == 1:
            return (
                f"Re-read `{pdf_p}` (Pages 2 and 3) and `models/inkling2_small/serving/spec_depth_autotuner.py` "
                f"(offset 1, limit 160). Re-confirm the `PDF CANARY` visual banner code in your reply and append a "
                f"quantitative roofline comparison to `MULTIMODAL_VERIFICATION.md`."
            )
        return SOAK16_FOLLOWUPS[(turn_idx // 2) % len(SOAK16_FOLLOWUPS)]

    return SOAK16_FOLLOWUPS[turn_idx % len(SOAK16_FOLLOWUPS)]


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = max(0.0, min(1.0, float(q))) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _extract_live_compile_stalls(
    start_metrics: dict[str, Any],
    end_metrics: dict[str, Any],
    storm_samples: Sequence[MetricsSample],
) -> int:
    """Extract live XLA compile stalls occurring AFTER soak start across server telemetry fields."""
    def _read_cumulative(m: dict[str, Any]) -> int:
        total = 0
        if isinstance(m.get("live_compile_stalls"), (int, float)):
            total = max(total, int(m["live_compile_stalls"]))
        wa = m.get("warmup_auditor")
        if isinstance(wa, dict) and isinstance(wa.get("unexpected_compile_misses"), (int, float)):
            total = max(total, int(wa["unexpected_compile_misses"]))
        wm = m.get("warmup")
        if isinstance(wm, dict) and isinstance(wm.get("live_compile_stalls"), (int, float)):
            total = max(total, int(wm["live_compile_stalls"]))
        return total

    base = _read_cumulative(start_metrics) if isinstance(start_metrics, dict) else 0
    peak = _read_cumulative(end_metrics) if isinstance(end_metrics, dict) else base
    for s in storm_samples:
        if s.metrics_ok and isinstance(s.metrics, dict):
            peak = max(peak, _read_cumulative(s.metrics))
    return max(0, peak - base)


def _detect_server_restarts(
    start_metrics: dict[str, Any],
    storm_samples: Sequence[MetricsSample],
    end_metrics: dict[str, Any],
) -> int:
    """Detect server process restarts via monotonic counter regressions or PID/boot_id changes."""
    restarts = 0
    seq: list[dict[str, Any]] = []
    if _metrics_has_counters(start_metrics):
        seq.append(start_metrics)
    for s in storm_samples:
        if s.metrics_ok and _metrics_has_counters(s.metrics):
            seq.append(s.metrics)
    if _metrics_has_counters(end_metrics):
        seq.append(end_metrics)
    if len(seq) < 2:
        return 0
    prev = seq[0]
    for cur in seq[1:]:
        prev_id = prev.get("boot_id") or prev.get("pid") or prev.get("server_pid")
        cur_id = cur.get("boot_id") or cur.get("pid") or cur.get("server_pid")
        if prev_id is not None and cur_id is not None and prev_id != cur_id:
            restarts += 1
        elif (
            int(cur.get("total_decode_tokens", 0)) < int(prev.get("total_decode_tokens", 0))
            or int(cur.get("total_prefill_tokens", 0)) < int(prev.get("total_prefill_tokens", 0))
        ):
            restarts += 1
        prev = cur
    return restarts


def _extract_pending_max_age_s(
    health_samples: Sequence[HealthPollSample],
    storm_samples: Sequence[MetricsSample],
    end_metrics: dict[str, Any],
) -> tuple[bool, float]:
    """Read actual queue wait from `qos_admission_queue.max_current_wait_ms` (`S3`) + continuous pending span."""
    reported_max_s = 0.0
    saw_queue_metric = False
    all_metrics = [s.metrics for s in storm_samples if s.metrics_ok and isinstance(s.metrics, dict)]
    if isinstance(end_metrics, dict) and end_metrics:
        all_metrics.append(end_metrics)

    for m in all_metrics:
        q_adm = m.get("qos_admission_queue")
        if isinstance(q_adm, dict) and isinstance(q_adm.get("max_current_wait_ms"), (int, float)):
            saw_queue_metric = True
            reported_max_s = max(reported_max_s, float(q_adm["max_current_wait_ms"]) / 1000.0)
        for sec_key in ("prefill_storm_guard", "prefill_planner"):
            sec = m.get(sec_key)
            if isinstance(sec, dict) and isinstance(sec.get("max_current_wait_ms"), (int, float)):
                saw_queue_metric = True
                reported_max_s = max(reported_max_s, float(sec["max_current_wait_ms"]) / 1000.0)

    # Also track any continuous `pending_requests > 0` span on 0.5s `/health` where `popped_total`
    # failed to advance across surrounding `/metrics` snapshots (regardless of `prefilling_sessions`!).
    if len(all_metrics) >= 2:
        for i in range(1, len(storm_samples)):
            s0, s1 = storm_samples[i - 1], storm_samples[i]
            if not (s0.metrics_ok and s1.metrics_ok):
                continue
            q0 = s0.metrics.get("qos_admission_queue") or {}
            q1 = s1.metrics.get("qos_admission_queue") or {}
            popped0 = q0.get("popped_total")
            popped1 = q1.get("popped_total")
            if isinstance(popped0, int) and isinstance(popped1, int) and popped1 == popped0:
                h_between = [h for h in health_samples if s0.ts <= h.ts <= s1.ts]
                if h_between and all(h.pending_requests > 0 for h in h_between):
                    reported_max_s = max(reported_max_s, max(0.0, s1.ts - s0.ts))

    return saw_queue_metric, reported_max_s


def _extract_dspark_by_batch(metrics: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        return {}
    for key in ("dspark_by_batch", "dspark_batch_stats", "batch_draft_stats"):
        val = metrics.get(key)
        if isinstance(val, dict) and val:
            return val
    sa = metrics.get("spec_autotuner")
    if isinstance(sa, dict) and isinstance(sa.get("by_batch"), dict):
        return sa["by_batch"]
    return {}


def _measure_protocol_overhead_tokens(lane_results: Sequence[LaneResult]) -> int:
    """Infer Claude Code's shared system + tool-declaration prefix tokens from fresh active seats (`S1`)."""
    fresh_turn0_prompts: list[int] = []
    fresh_cached_prefixes: list[int] = []
    for lr in lane_results:
        if lr.role == "soak_cold_fork" or not lr.transcript_usage:
            continue
        u0 = lr.transcript_usage[0]
        total0 = int(u0["input_tokens"] + u0["cache_read_input_tokens"] + u0["cache_creation_input_tokens"])
        cached0 = int(u0["cache_read_input_tokens"])
        if 4_000 <= total0 <= 95_000:
            fresh_turn0_prompts.append(total0)
        if 4_000 <= cached0 <= 95_000:
            fresh_cached_prefixes.append(cached0)
    if fresh_cached_prefixes:
        return max(fresh_cached_prefixes)
    if fresh_turn0_prompts:
        return min(fresh_turn0_prompts)
    return CLAUDE_CODE_OVERHEAD_TOKENS


def _evaluate_soak16_workload_and_reasoning_fidelity(
    lane_results: Sequence[LaneResult],
    *,
    d_decode: int,
    d_prefill: int,
    tpot_p50_ms: float,
    max_itl_p95_ms: float,
    has_itl_slo: bool,
) -> tuple[bool, list[str]]:
    """Verify `--effort high` thinking blocks, multi-step additive actions, token correlation & ITL (`S6`)."""
    issues: list[str] = []
    if not lane_results:
        return False, ["no lane results recorded"]

    for lr in lane_results:
        ok_turns = sum(1 for t in lr.storm_turns if t.ok)
        if ok_turns < 1:
            issues.append(f"{lr.name}: 0 completed turns")
            continue
        if lr.thinking_blocks_observed < 1:
            issues.append(f"{lr.name}: thinking_blocks_observed=0 (--effort high reasoning missing)")
        if lr.failed_tool_results > 0:
            issues.append(f"{lr.name}: {lr.failed_tool_results} failed tool_result(s)")

        if lr.role == "soak_pagesedit":
            if ok_turns < 2 or lr.read_tool_calls < 2 or lr.edit_or_write_calls < 2:
                issues.append(
                    f"{lr.name}: additive pagesedit incomplete (turns={ok_turns}, reads={lr.read_tool_calls}, edits={lr.edit_or_write_calls})"
                )
            if lr.total_output_tokens < 400:
                issues.append(f"{lr.name}: output_tokens={lr.total_output_tokens} < 400")
        elif lr.role == "soak_longwrite":
            if lr.read_tool_calls < 1 or lr.edit_or_write_calls < 1 or lr.total_output_tokens < 2_500:
                issues.append(
                    f"{lr.name}: longwrite incomplete (reads={lr.read_tool_calls}, writes={lr.edit_or_write_calls}, out_tok={lr.total_output_tokens} < 2500)"
                )
        elif lr.role in ("soak_explore", "soak_review"):
            if ok_turns < 2 or lr.read_tool_calls < 2 or lr.total_output_tokens < 500:
                issues.append(
                    f"{lr.name}: multi-turn {lr.role} incomplete (turns={ok_turns}, reads={lr.read_tool_calls}, out_tok={lr.total_output_tokens})"
                )
        elif lr.role == "soak_compaction":
            if lr.read_tool_calls < 3 or lr.compact_boundaries < 1:
                issues.append(
                    f"{lr.name}: compaction incomplete (reads={lr.read_tool_calls}, compacts={lr.compact_boundaries})"
                )
            if max(lr.max_prompt_tokens, lr.compact_pre_tokens) < 40_000:
                issues.append(
                    f"{lr.name}: compaction context {max(lr.max_prompt_tokens, lr.compact_pre_tokens):,} < 40,000"
                )
        elif lr.role == "soak_subagents":
            if lr.subagent_calls < 3 or lr.total_output_tokens < 400:
                issues.append(
                    f"{lr.name}: subagents incomplete (subagent_calls={lr.subagent_calls} < 3, out_tok={lr.total_output_tokens})"
                )
        elif lr.role == "soak_multimodal":
            if lr.read_tool_calls < 2 or lr.total_output_tokens < 200:
                issues.append(
                    f"{lr.name}: multimodal multi-step turn incomplete (reads={lr.read_tool_calls} < 2, out_tok={lr.total_output_tokens})"
                )
        elif lr.role == "soak_cold_fork":
            if not any(r.followup_turns_ok >= 1 for r in lr.cold_rotations):
                issues.append(f"{lr.name}: 0 warm additive follow-up turns completed after cold fork")
            if lr.total_output_tokens < 200:
                issues.append(f"{lr.name}: output_tokens={lr.total_output_tokens} < 200")

    seat_out_tokens = sum(lr.total_output_tokens for lr in lane_results)
    seat_uncached_in = sum(lr.total_uncached_input_tokens for lr in lane_results)
    if seat_out_tokens > 0 and d_decode < int(0.75 * seat_out_tokens):
        issues.append(f"server d_decode={d_decode:,} < 0.75*seat_output={seat_out_tokens:,}")
    if seat_uncached_in > 0 and d_prefill < int(0.50 * seat_uncached_in):
        issues.append(f"server d_prefill={d_prefill:,} < 0.50*seat_uncached={seat_uncached_in:,}")

    if not has_itl_slo:
        issues.append("missing max_itl_ms / tpot_ms telemetry in /metrics['slo']")
    else:
        if tpot_p50_ms <= 0.0 or tpot_p50_ms >= 65.0:
            issues.append(f"tpot_p50_ms={tpot_p50_ms:.1f} ms out of (0, 65) ms bound")
        if max_itl_p95_ms >= 2_500.0:
            issues.append(f"decode stall: max_itl_p95_ms={max_itl_p95_ms:.1f} ms >= 2500 ms")

    return len(issues) == 0, issues


def evaluate_soak16_gates(
    *,
    start_metrics: dict[str, Any],
    end_metrics: dict[str, Any],
    metrics_samples: Sequence[MetricsSample],
    health_samples: Sequence[HealthPollSample],
    freeze_incidents: Sequence[FreezeIncident],
    http_5xx_count: int,
    lane_results: Sequence[LaneResult],
    soak_elapsed_s: float,
    soak_start_ts: float = 0.0,
    target_concurrency: int = 16,
    routing_verified: bool = True,
    routing_detail: str = "",
) -> dict[str, Any]:
    """Evaluate all hard `soak16` production acceptance & workload-fidelity gates (`S1`–`S8`)."""
    start_valid = _metrics_has_counters(start_metrics)
    end_valid = _metrics_has_counters(end_metrics)
    storm_m_samples = [s for s in metrics_samples if s.ts > soak_start_ts]
    valid_m_samples = [s for s in storm_m_samples if s.metrics_ok and _metrics_has_counters(s.metrics)]
    storm_h_samples = [h for h in health_samples if h.ts >= soak_start_ts] or list(health_samples)

    eff_s = max(1.0, float(soak_elapsed_s))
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

    # 1. Reliability Gate: 0 failed seats, 0 HTTP 5xx, 0 crashes / restarts
    failed_turns = sum(
        1 for lr in lane_results for t in (lr.warmup_turns + lr.storm_turns) if not t.ok
    )
    failed_seats = sum(1 for lr in lane_results if lr.errors or any(not t.ok for t in lr.storm_turns))
    transcript_http_errs = sum(int(lr.http_4xx_5xx_errors) for lr in lane_results)
    health_5xx = sum(1 for h in storm_h_samples if h.status_code >= 500 or h.status_code == 0)
    total_5xx = max(int(http_5xx_count), health_5xx) + transcript_http_errs
    server_restarts = _detect_server_restarts(start_metrics, valid_m_samples, end_metrics)
    gate1_ok = (
        start_valid
        and end_valid
        and routing_verified
        and failed_seats == 0
        and failed_turns == 0
        and total_5xx == 0
        and server_restarts == 0
        and len(storm_h_samples) > 0
    )

    # 2. Freeze-Catcher Gate: 0.5s /health latency max < 1.0s (1000 ms), p99 < 0.25s (250 ms)
    h_latencies = [h.latency_ms for h in storm_h_samples]
    max_health_ms = max(h_latencies, default=float("inf"))
    p99_health_ms = _percentile(h_latencies, 0.99) if h_latencies else float("inf")
    p50_health_ms = _percentile(h_latencies, 0.50) if h_latencies else float("inf")
    m_latencies = [s.scrape_ms for s in valid_m_samples]
    p99_metrics_ms = _percentile(m_latencies, 0.99) if m_latencies else float("inf")
    gate2_ok = (
        len(h_latencies) > 0
        and max_health_ms < 1000.0
        and p99_health_ms < 250.0
        and len(freeze_incidents) == 0
    )

    # 3. Live XLA Compile Gate: live_compile_stalls == 0
    live_compile_stalls = _extract_live_compile_stalls(start_metrics, end_metrics, valid_m_samples)
    gate3_ok = start_valid and end_valid and live_compile_stalls == 0

    # 4. Cold Prefill Starvation & Warm (<4K uncached) TTFT Gate (`S1`, `S2`, `S3`)
    req_active_concurrency = min(10, max(2, target_concurrency - 2))
    peak_inflight = max(
        max((h.inflight_requests for h in storm_h_samples), default=0),
        max((int(s.metrics.get("inflight_requests", 0) or 0) for s in valid_m_samples), default=0),
        max((h.active_decode_sessions + h.prefilling_sessions for h in storm_h_samples), default=0),
    )
    has_queue_wait_metric, pending_max_age_s = _extract_pending_max_age_s(
        storm_h_samples, valid_m_samples, end_metrics
    )

    slo_snapshots: list[dict[str, Any]] = [
        s.metrics["slo"] for s in valid_m_samples if isinstance(s.metrics.get("slo"), dict)
    ]
    if end_valid and isinstance(end_metrics.get("slo"), dict):
        slo_snapshots.append(end_metrics["slo"])

    # Consume ONLY true uncached-token cohorts from RollingSLORecorderV3 (`S2` — NEVER `cached_ttft_ms`
    # and NEVER whole-turn `turn1_wall_ms`!):
    has_heavy_cold_slo = any(_slo_bucket_count(slo, "heavy_cold_ttft_ms") > 0 for slo in slo_snapshots)
    has_cold_100k_slo = any(_slo_bucket_count(slo, "cold_100k_ttft_ms") > 0 for slo in slo_snapshots)
    has_cold_cohort_slo = has_heavy_cold_slo
    cold_cohort_key = "heavy_cold_ttft_ms+cold_100k_ttft_ms" if has_cold_100k_slo else "heavy_cold_ttft_ms"
    cold_ttft_max_ms = max(
        (
            float((slo.get(ckey) or {}).get("max", 0.0) or 0.0)
            for slo in slo_snapshots
            for ckey in ("heavy_cold_ttft_ms", "cold_100k_ttft_ms")
            if _slo_bucket_count(slo, ckey) > 0
        ),
        default=0.0,
    )

    has_warm_slo = any(_slo_bucket_count(slo, "warm_ttft_ms") > 0 for slo in slo_snapshots)
    warm_ttft_p95_ms = max(
        (
            float((slo.get("warm_ttft_ms") or {}).get("p95", 0.0) or 0.0)
            for slo in slo_snapshots
            if _slo_bucket_count(slo, "warm_ttft_ms") > 0
        ),
        default=0.0,
    )
    warm_ttft_p99_ms = max(
        (
            float((slo.get("warm_ttft_ms") or {}).get("p99", 0.0) or 0.0)
            for slo in slo_snapshots
            if _slo_bucket_count(slo, "warm_ttft_ms") > 0
        ),
        default=0.0,
    )

    has_itl_slo = any(
        _slo_bucket_count(slo, "max_itl_ms") > 0 and _slo_bucket_count(slo, "tpot_ms") > 0
        for slo in slo_snapshots
    )
    tpot_p50_ms = (
        float(((end_metrics.get("slo") or {}).get("tpot_ms") or {}).get("p50", 0.0) or 0.0)
        if end_valid
        else 0.0
    )
    max_itl_p95_ms = max(
        (
            float((slo.get("max_itl_ms") or {}).get("p95", 0.0) or 0.0)
            for slo in slo_snapshots
            if _slo_bucket_count(slo, "max_itl_ms") > 0
        ),
        default=0.0,
    )
    max_itl_max_ms = max(
        (
            float((slo.get("max_itl_ms") or {}).get("max", 0.0) or 0.0)
            for slo in slo_snapshots
            if _slo_bucket_count(slo, "max_itl_ms") > 0
        ),
        default=0.0,
    )

    # Enforce strict [115_000, 200_000] uncached Turn-1 tokens AND 0% conversation cache reuse (`S1`)!
    measured_overhead = _measure_protocol_overhead_tokens(lane_results)
    cold_lanes = [lr for lr in lane_results if lr.role == "soak_cold_fork"]
    cold_rotations_all = [rot for lr in cold_lanes for rot in lr.cold_rotations]
    cold_fidelity_issues: list[str] = []
    if not has_queue_wait_metric:
        cold_fidelity_issues.append("missing qos_admission_queue.max_current_wait_ms in /metrics")
    if not has_cold_cohort_slo:
        cold_fidelity_issues.append("missing heavy_cold_ttft_ms (>=64K uncached) samples in /metrics['slo']")
    if not has_warm_slo:
        cold_fidelity_issues.append("missing warm_ttft_ms (<4096 uncached) samples in /metrics['slo']")
    if not cold_lanes:
        cold_fidelity_issues.append("no soak_cold_fork lanes present")
    for lr in cold_lanes:
        if not lr.cold_rotations:
            cold_fidelity_issues.append(f"{lr.name}: 0 completed cold rotations")
            continue
        for rot in lr.cold_rotations:
            if not (115_000 <= rot.turn1_uncached_tokens <= 200_000):
                cold_fidelity_issues.append(
                    f"{lr.name}[rot={rot.rotation_idx}]: turn1_uncached={rot.turn1_uncached_tokens:,} outside [115,000, 200,000]"
                )
            eff_overhead = (
                rot.measured_protocol_overhead_tokens
                if rot.measured_protocol_overhead_tokens > 0
                else measured_overhead
            )
            conv_cached_tokens = max(0, rot.turn1_cached_tokens - eff_overhead)
            # Strictly 0% conversation-cache reuse beyond the shared system + tool protocol prefix!
            if conv_cached_tokens > 0:
                cold_fidelity_issues.append(
                    f"{lr.name}[rot={rot.rotation_idx}]: nonzero conversation cache reuse "
                    f"({conv_cached_tokens:,} cached conversation tokens beyond protocol header {eff_overhead:,})"
                )

    gate4_ok = (
        peak_inflight >= req_active_concurrency
        and has_queue_wait_metric
        and pending_max_age_s < 15.0
        and has_cold_cohort_slo
        and 0.0 < cold_ttft_max_ms < 60_000.0
        and has_warm_slo
        and warm_ttft_p95_ms < 4_000.0
        and warm_ttft_p99_ms < 10_000.0
        and len(cold_fidelity_issues) == 0
    )

    # 5. Sustained Aggregate Box Decode Scaling Gate (`S4`):
    # Require SUSTAINED decode >= 750 tok/s across intervals where BOTH endpoints and mean 0.5s
    # health occupancy hold `active_decode_sessions >= req_decode_slots`, plus bounded ITL!
    req_decode_slots = min(10, max(2, target_concurrency - 6))
    ordered_m: list[tuple[float, dict[str, Any]]] = []
    if start_valid and int(start_metrics.get("active_decode_sessions", 0) or 0) > 0:
        ordered_m.append((soak_start_ts if soak_start_ts > 0 else 0.0, start_metrics))
    for s in valid_m_samples:
        ordered_m.append((s.ts, s.metrics))
    expected_end_ts = (soak_start_ts + eff_s) if soak_start_ts > 0 else eff_s
    if end_valid and (
        not ordered_m
        or (end_metrics is not ordered_m[-1][1] and expected_end_ts > ordered_m[-1][0] + 0.5)
    ):
        ordered_m.append((expected_end_ts, end_metrics))

    high_batch_rates: list[float] = []
    high_batch_tok_sum = 0
    high_batch_dt_sum = 0.0
    peak_active_decode = max((h.active_decode_sessions for h in storm_h_samples), default=0)
    for idx in range(1, len(ordered_m)):
        t_prev, m_prev = ordered_m[idx - 1]
        t_cur, m_cur = ordered_m[idx]
        dt = t_cur - t_prev
        if dt < 0.5:
            continue
        act_prev = int(m_prev.get("active_decode_sessions", 0) or 0)
        act_cur = int(m_cur.get("active_decode_sessions", 0) or 0)
        peak_active_decode = max(peak_active_decode, act_prev, act_cur)
        h_in_win = [h.active_decode_sessions for h in storm_h_samples if t_prev <= h.ts <= t_cur]
        mean_h_occ = (sum(h_in_win) / len(h_in_win)) if h_in_win else (0.5 * (act_prev + act_cur))
        sustained_occ_ok = (
            min(act_prev, act_cur) >= req_decode_slots
            and mean_h_occ >= float(req_decode_slots)
        )
        if sustained_occ_ok:
            dtok = max(0, int(m_cur.get("total_decode_tokens", 0)) - int(m_prev.get("total_decode_tokens", 0)))
            rate = dtok / dt
            high_batch_rates.append(rate)
            high_batch_tok_sum += dtok
            high_batch_dt_sum += dt

    peak_decode_at_ge10 = max(high_batch_rates, default=0.0)
    sustained_decode_at_ge10 = (high_batch_tok_sum / high_batch_dt_sum) if high_batch_dt_sum > 0 else 0.0
    min_sustained_window_s = min(60.0, max(8.0, 0.25 * eff_s))
    dspark_by_batch = _extract_dspark_by_batch(end_metrics)
    gate5_ok = (
        peak_active_decode >= req_decode_slots
        and len(high_batch_rates) >= 2
        and high_batch_dt_sum >= min_sustained_window_s
        and sustained_decode_at_ge10 >= 750.0
        and has_itl_slo
        and max_itl_p95_ms < 2_500.0
        and max_itl_max_ms < 5_000.0
    )

    # 6. Unforgeable Multimodal Canary Gate (`S7`):
    # Require BOTH per-run random canaries (PNG pixel canary + PDF Page-3 canary) in assistant replies!
    mm_lanes = [lr for lr in lane_results if lr.role == "soak_multimodal"]
    mm_issues: list[str] = []
    if not mm_lanes:
        mm_issues.append("no soak_multimodal lanes ran")
    for lr in mm_lanes:
        if lr.png_read_calls < 1:
            mm_issues.append(f"{lr.name}: png_read_calls={lr.png_read_calls} < 1")
        if lr.pdf_read_calls < 1:
            mm_issues.append(f"{lr.name}: pdf_read_calls={lr.pdf_read_calls} < 1")
        if lr.failed_tool_results > 0:
            mm_issues.append(f"{lr.name}: {lr.failed_tool_results} failed tool_result(s)")
        if lr.http_4xx_5xx_errors > 0:
            mm_issues.append(f"{lr.name}: {lr.http_4xx_5xx_errors} HTTP 4xx/5xx error(s)")
        reply_upper = (lr.assistant_reply_corpus or "").upper()
        if not lr.expected_png_canary:
            mm_issues.append(f"{lr.name}: missing expected_png_canary")
        elif lr.expected_png_canary.upper() not in reply_upper:
            mm_issues.append(
                f"{lr.name}: PNG visual canary {lr.expected_png_canary!r} not reported in assistant output"
            )
        if not lr.expected_pdf_canary:
            mm_issues.append(f"{lr.name}: missing expected_pdf_canary")
        elif lr.expected_pdf_canary.upper() == lr.expected_png_canary.upper():
            mm_issues.append(f"{lr.name}: PNG and PDF canaries must be distinct")
        elif lr.expected_pdf_canary.upper() not in reply_upper:
            mm_issues.append(
                f"{lr.name}: PDF document canary {lr.expected_pdf_canary!r} not reported in assistant output"
            )
    gate6_ok = len(mm_issues) == 0

    # 7. Reasoning, Multi-Step Additive Workload, Server Correlation & Decode Smoothness Gate (`S6`)
    gate7_ok, fidelity_issues = _evaluate_soak16_workload_and_reasoning_fidelity(
        lane_results,
        d_decode=d_decode,
        d_prefill=d_prefill,
        tpot_p50_ms=tpot_p50_ms,
        max_itl_p95_ms=max_itl_p95_ms,
        has_itl_slo=has_itl_slo,
    )

    checks = [
        {
            "name": "gate1_zero_failures_5xx_restarts",
            "ok": gate1_ok,
            "actual": (
                f"failed_seats={failed_seats}, failed_turns={failed_turns}, "
                f"http_5xx={total_5xx}, server_restarts={server_restarts}, routing={'ok' if routing_verified else routing_detail}"
            ),
            "target": "0 failed seats, 0 failed turns, 0 HTTP 5xx, 0 server_restarts",
        },
        {
            "name": "gate2_freeze_catcher_health_latency",
            "ok": gate2_ok,
            "actual": (
                f"polls={len(h_latencies)} (0.5s), p50={p50_health_ms:.1f} ms, "
                f"p99={p99_health_ms:.1f} ms, max={max_health_ms:.1f} ms, freezes={len(freeze_incidents)}"
            ),
            "target": "max /health < 1000 ms (1.0s) and p99 < 250 ms (0.25s)",
        },
        {
            "name": "gate3_zero_live_compile_stalls",
            "ok": gate3_ok,
            "actual": f"live_compile_stalls={live_compile_stalls}",
            "target": "0 cold XLA compiles during serving after warmup",
        },
        {
            "name": "gate4_cold_prefill_and_warm_ttft_bounded",
            "ok": gate4_ok,
            "actual": (
                f"peak_inflight={peak_inflight}, pending_max_age={pending_max_age_s:.2f}s, "
                f"cold_ttft_max={cold_ttft_max_ms / 1000.0:.2f}s ({cold_cohort_key}), "
                f"warm_p95={warm_ttft_p95_ms / 1000.0:.2f}s, warm_p99={warm_ttft_p99_ms / 1000.0:.2f}s"
                + (f", issues={cold_fidelity_issues}" if cold_fidelity_issues else "")
            ),
            "target": (
                f"inflight>={req_active_concurrency}, max_current_wait<15s, 115K-200K cold (0 cached conv pages) "
                f"TTFT<60s, warm (<4K uncached) TTFT p95<4.0s & p99<10.0s"
            ),
        },
        {
            "name": "gate5_aggregate_box_decode_scaling",
            "ok": gate5_ok,
            "actual": (
                f"sustained_at_ge{req_decode_slots}={sustained_decode_at_ge10:.1f} tok/s "
                f"over {high_batch_dt_sum:.1f}s (diag_peak={peak_decode_at_ge10:.1f} tok/s), "
                f"max_itl_p95={max_itl_p95_ms:.0f} ms, max_itl_max={max_itl_max_ms:.0f} ms"
            ),
            "target": (
                f"sustained >= 750.0 tok/s over intervals with endpoints & mean active_decode >= {req_decode_slots}, "
                f"max_itl p95 < 2500 ms & max < 5000 ms"
            ),
        },
        {
            "name": "gate6_multimodal_png_and_pdf_grounded",
            "ok": gate6_ok,
            "actual": (
                f"{len(mm_lanes)} multimodal lanes verified independent PNG pixel + PDF Page-3 random canaries (0 400/500)"
                if gate6_ok
                else "; ".join(mm_issues)
            ),
            "target": "both multimodal lanes report exact per-run PNG visual canary AND PDF document canary with 0 400/500 errors",
        },
        {
            "name": "gate7_workload_and_reasoning_fidelity",
            "ok": gate7_ok,
            "actual": (
                f"all {len(lane_results)} lanes verified thinking blocks, role tool/output minima, server token correlation & TPOT={tpot_p50_ms:.1f} ms"
                if gate7_ok
                else "; ".join(fidelity_issues)
            ),
            "target": "--effort high thinking observed on every lane, additive multi-step actions completed, server deltas correlated",
        },
    ]

    return {
        "mode": "soak16",
        "overall_pass": all(c["ok"] for c in checks),
        "soak_elapsed_s": round(eff_s, 2),
        "delta_prefill_tokens": d_prefill,
        "delta_decode_tokens": d_decode,
        "agg_prefill_tok_s": round(d_prefill / eff_s, 1),
        "agg_decode_tok_s": round(d_decode / eff_s, 1),
        "peak_inflight": peak_inflight,
        "peak_active_decode": peak_active_decode,
        "sustained_high_batch_window_s": round(high_batch_dt_sum, 2),
        "sustained_decode_tok_s_at_ge10": round(sustained_decode_at_ge10, 1),
        "diagnostic_peak_decode_tok_s_at_ge10": round(peak_decode_at_ge10, 1),
        "tpot_p50_ms": round(tpot_p50_ms, 1),
        "max_itl_p95_ms": round(max_itl_p95_ms, 1),
        "max_itl_max_ms": round(max_itl_max_ms, 1),
        "health_polls_count": len(h_latencies),
        "health_latency_p50_ms": round(p50_health_ms, 2) if h_latencies else None,
        "health_latency_p99_ms": round(p99_health_ms, 2) if h_latencies else None,
        "health_latency_max_ms": round(max_health_ms, 2) if h_latencies else None,
        "metrics_latency_p99_ms": round(p99_metrics_ms, 2) if m_latencies else None,
        "freeze_incidents_count": len(freeze_incidents),
        "http_5xx_count": total_5xx,
        "server_restarts": server_restarts,
        "live_compile_stalls": live_compile_stalls,
        "pending_max_age_s": round(pending_max_age_s, 2),
        "cold_ttft_max_ms": round(cold_ttft_max_ms, 1),
        "warm_ttft_p95_ms": round(warm_ttft_p95_ms, 1),
        "warm_ttft_p99_ms": round(warm_ttft_p99_ms, 1),
        "cold_rotations_completed": len(cold_rotations_all),
        "measured_protocol_overhead_tokens": measured_overhead,
        "dspark_avg_accepted_per_step": round(
            float(end_metrics.get("dspark_avg_accepted_per_step", 0.0) or 0.0), 3
        )
        if end_valid
        else 0.0,
        "dspark_by_batch": dspark_by_batch,
        "failed_seats": failed_seats,
        "failed_turns": failed_turns,
        "checks": checks,
    }


def format_soak16_markdown_report(
    scorecard: dict[str, Any],
    lane_results: Sequence[LaneResult],
) -> str:
    verdict = "PASS" if scorecard["overall_pass"] else "FAIL"
    lines = [
        f"# Soak16 Real Claude Code Replay Report (`{verdict}`)",
        "",
        "## Summary Telemetry vs Dec 2 (`18b3e5a`) Baseline",
        "",
        "| Metric | Dec 2 (`18b3e5a`) | Soak16 Live | Hard Gate |",
        "|---|---:|---:|---:|",
        f"| Soak duration | `90 min` | `{scorecard['soak_elapsed_s'] / 60.0:.1f} min` | configurable |",
        f"| Failed seats / HTTP 5xx / restarts | `1x 502` | `{scorecard['failed_seats']} / {scorecard['http_5xx_count']} / {scorecard['server_restarts']}` | `0 / 0 / 0` |",
        f"| `0.5s` `/health` latency p99 / max | `12,000 ms freeze` | `{scorecard['health_latency_p99_ms']} ms / {scorecard['health_latency_max_ms']} ms` | `p99 < 250 ms, max < 1000 ms` |",
        f"| Live XLA compile stalls | `0` | `{scorecard['live_compile_stalls']}` | `== 0` |",
        f"| Admission queue `max_current_wait` | `>600 s` | `{scorecard['pending_max_age_s']:.2f} s` | `< 15.0 s` |",
        f"| `115K–200K` Cold prefill max TTFT | `666-736 s` | `{scorecard['cold_ttft_max_ms'] / 1000.0:.2f} s` (`{scorecard['cold_rotations_completed']}` forks) | `< 60.0 s` |",
        f"| Warm (`<4K` uncached) TTFT p95 / p99 | `6.8 s / 21.7 s` | `{scorecard['warm_ttft_p95_ms'] / 1000.0:.2f} s / {scorecard['warm_ttft_p99_ms'] / 1000.0:.2f} s` | `p95 < 4.0 s, p99 < 10.0 s` |",
        f"| Sustained decode tok/s at `>=10` active slots | `~600 tok/s wall` | **`{scorecard['sustained_decode_tok_s_at_ge10']:.1f} tok/s`** (diag peak `{scorecard['diagnostic_peak_decode_tok_s_at_ge10']:.1f}`) | `sustained >= 750.0 tok/s` |",
        f"| TPOT p50 / Max ITL p95 | `—` | `{scorecard['tpot_p50_ms']:.1f} ms / {scorecard['max_itl_p95_ms']:.0f} ms` | `TPOT < 65 ms, ITL p95 < 2500 ms` |",
        f"| Overall decode / prefill throughput | `283 tok/s` | `{scorecard['agg_decode_tok_s']:.1f} / {scorecard['agg_prefill_tok_s']:.1f} tok/s` | — |",
        "",
        "## Hard Acceptance Gates",
        "",
    ]
    for chk in scorecard["checks"]:
        mark = "PASS" if chk["ok"] else "FAIL"
        lines.append(f"- **[{mark}] `{chk['name']}`**: `{chk['actual']}` *(target: {chk['target']})*")

    lines.extend(["", "## `dspark_by_batch` Telemetry", ""])
    dbb = scorecard.get("dspark_by_batch") or {}
    if dbb:
        lines.append("| Batch Bucket | Telemetry |")
        lines.append("|---:|---|")
        for b_key in sorted(dbb.keys(), key=lambda k: int(str(k)) if str(k).isdigit() else 999):
            lines.append(f"| `{b_key}` | `{json.dumps(dbb[b_key], sort_keys=True)}` |")
    else:
        lines.append("_No per-batch DSpark breakdown reported in `/metrics['dspark_by_batch']`._")

    lines.extend(["", "## Per-Lane Results", ""])
    for lr in lane_results:
        ok_n = sum(1 for t in lr.storm_turns if t.ok)
        extra = ""
        if lr.role == "soak_cold_fork":
            extra = f", cold_rotations={len(lr.cold_rotations)}, max_uncached={lr.max_uncached_prompt_tokens:,}"
        elif lr.role == "soak_multimodal":
            png_hit = bool(lr.expected_png_canary and lr.expected_png_canary.upper() in lr.assistant_reply_corpus.upper())
            pdf_hit = bool(lr.expected_pdf_canary and lr.expected_pdf_canary.upper() in lr.assistant_reply_corpus.upper())
            extra = f", png_reads={lr.png_read_calls} (canary={png_hit}), pdf_reads={lr.pdf_read_calls} (canary={pdf_hit})"
        elif lr.role == "soak_compaction":
            extra = f", compacts={lr.compact_boundaries}, pre_compact_tok={lr.compact_pre_tokens:,}"
        elif lr.role == "soak_subagents":
            extra = f", subagent_calls={lr.subagent_calls}"
        lines.append(
            f"- **`{lr.seat_name}`** (`{lr.role}`): `{ok_n}/{len(lr.storm_turns)}` turns ok, "
            f"out_tok={lr.total_output_tokens:,}, max_prompt={lr.max_prompt_tokens:,}, "
            f"reads={lr.read_tool_calls}, edits={lr.edit_or_write_calls}, thinking={lr.thinking_blocks_observed}"
            f"{extra}" + (f", errors={lr.errors}" if lr.errors else "")
        )
    return "\n".join(lines) + "\n"


def _aggregate_transcript_stats_into_lane(
    lr: LaneResult,
    transcript_paths: Sequence[Path],
    *,
    after_iso: str,
) -> None:
    all_usages: list[dict[str, Any]] = []
    grounded_union: set[str] = set()
    models_union: set[str] = set()
    assistant_chunks: list[str] = []
    min_prompts: list[int] = []
    for tpath in transcript_paths:
        if not tpath.is_file():
            continue
        st = parse_transcript_stats(tpath, after_iso=after_iso)
        all_usages.extend(st["usages"])
        lr.tool_calls_observed += int(st["tool_calls"])
        lr.read_tool_calls += int(st["read_tool_calls"])
        lr.edit_or_write_calls += int(st["edit_or_write_calls"])
        lr.subagent_calls += int(st["subagent_calls"])
        lr.png_read_calls += int(st["png_read_calls"])
        lr.pdf_read_calls += int(st["pdf_read_calls"])
        lr.thinking_blocks_observed += int(st["thinking_blocks"])
        lr.http_4xx_5xx_errors += int(st["http_4xx_5xx_errors"])
        lr.failed_tool_results += int(st["failed_tool_results"])
        if st["min_prompt_tokens"] > 0:
            min_prompts.append(int(st["min_prompt_tokens"]))
        lr.max_prompt_tokens = max(lr.max_prompt_tokens, int(st["max_prompt_tokens"]))
        lr.max_uncached_prompt_tokens = max(
            lr.max_uncached_prompt_tokens, int(st["max_uncached_prompt_tokens"])
        )
        lr.total_uncached_input_tokens += int(st["total_uncached_input_tokens"])
        lr.compact_boundaries += int(st["compact_boundaries"])
        lr.compact_pre_tokens = max(lr.compact_pre_tokens, int(st["compact_pre_tokens"]))
        lr.total_output_tokens += int(st["total_output_tokens"])
        grounded_union.update(st["grounded_terms"])
        models_union.update(st["observed_models"])
        if st.get("assistant_text"):
            assistant_chunks.append(str(st["assistant_text"]))
    lr.transcript_usage = all_usages
    lr.min_prompt_tokens = min(min_prompts, default=0)
    lr.multimodal_grounded_terms = sorted(grounded_union)
    lr.observed_models = sorted(models_union)
    lr.assistant_reply_corpus = "\n".join(assistant_chunks)


def run_soak16_replay(args: argparse.Namespace) -> int:
    """Execute `--mode soak16`: 10 active multi-turn reasoning/decode lanes + 6 rotating 115K-200K cold forks."""
    specs = build_soak16_lane_specs(concurrency=args.concurrency, seat_prefix=args.seat_prefix)
    soak_duration_s = max(30.0, float(args.soak_minutes) * 60.0)
    run_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    repo_root = Path(args.work_dir).resolve()
    scratch_root = Path(tempfile.mkdtemp(prefix=f"torad-tpu-soak16-{run_tag}-"))

    if args.dry_run:
        sample_clone = create_soak16_scratch_clone(
            repo_root, scratch_root / "dryrun-multimodal", include_multimodal_assets=True
        )
        sample_sid = str(uuid.uuid4())
        sample_proj = encode_claude_project_dir(sample_clone["clone_dir"])
        sample_tpath = sample_proj / f"{sample_sid}.jsonl"
        fork_meta = build_real_cold_fork_session_jsonl(
            sample_tpath,
            session_id=sample_sid,
            cwd=sample_clone["clone_dir"],
            repo_root=repo_root,
            model_id=args.model,
            target_cold_tokens=125_000,
            run_nonce=f"dryrun-{run_tag}",
        )
        sample_tpath.unlink(missing_ok=True)
        try:
            sample_proj.rmdir()
        except OSError:
            pass
        print(
            f"[dry-run] soak16 plan: concurrency={len(specs)} "
            f"({sum(1 for s in specs if s.role != 'soak_cold_fork')} active reasoning/decode + "
            f"{sum(1 for s in specs if s.role == 'soak_cold_fork')} heavy cold-fork), "
            f"duration={args.soak_minutes:.1f} min, health_poll=0.5s, metrics_poll=5.0s"
        )
        print(
            f"[dry-run] Verified real cold-fork builder: est_tokens={fork_meta['estimated_tokens']:,} "
            f"(exact_tok={fork_meta['exact_tokens_counted']}), files={len(fork_meta['files_included'])}, "
            f"PNG={sample_clone['png_path'].stat().st_size:,} B, PDF={sample_clone['pdf_path'].stat().st_size:,} B"
        )
        for idx, spec in enumerate(specs):
            is_cold = spec.role == "soak_cold_fork"
            d_cmd, l_cmd = build_seatd_commands(
                spec,
                work_dir=scratch_root / spec.name,
                model_selector=args.model,
                session_id=sample_sid,
                work_label=args.work_label,
                seat_group=args.seat_group,
                effort=args.effort,
                resume_seeded=is_cold,
                permission_mode="auto",
                allowed_tools=SOAK16_ALLOWED_TOOLS,
                disallowed_tools=SOAK16_DISALLOWED_TOOLS,
                direct_endpoint=(args.server_url if getattr(args, "direct_endpoint", False) else None),
            )
            p0 = soak16_prompt_for_turn(spec, 0, sample_clone, lane_index=idx)
            print(
                f"  - {spec.seat_name:34s} role={spec.role:16s} target~{spec.target_total_tokens:7,d} "
                f"cold_seed~{spec.seeded_history_tokens:7,d} delay={spec.start_delay_s:4.1f}s prompt0_chars={len(p0)}"
            )
            if idx in (0, len(specs) - 1):
                print(f"    declare: {' '.join(d_cmd)}")
                print(f"    launch : {' '.join(l_cmd)}")
        cleanup_disposable_path(scratch_root)
        return 0

    created_transcripts: set[Path] = set()
    created_project_dirs: set[Path] = set()
    owned_seats: set[str] = set()
    state_lock = threading.Lock()
    lifecycle_cond = threading.Condition(state_lock)
    in_flight_lifecycle = 0
    cancel_event = threading.Event()
    lane_results: dict[str, LaneResult] = {
        s.name: LaneResult(
            name=s.name,
            seat_name=s.seat_name,
            role=s.role,
            session_id="",
            transcript_path="",
            seeded_tokens_est=s.seeded_history_tokens,
            target_total_tokens=s.target_total_tokens,
            expected_turns=s.turns,
        )
        for s in specs
    }

    def _cleanup_soak16_artifacts() -> None:
        with state_lock:
            tpaths = list(created_transcripts)
            pdirs = list(created_project_dirs)
        for tp in tpaths:
            tp.unlink(missing_ok=True)
        for pd in pdirs:
            try:
                if pd.is_dir() and not any(pd.iterdir()):
                    pd.rmdir()
            except OSError:
                pass
        cleanup_disposable_path(scratch_root)

    h_code, h_ms, h_body = _http_get_json(f"{args.server_url.rstrip('/')}/health", timeout=5.0)
    if h_code != 200 or h_body.get("status") != "ok" or h_body.get("ready") is False:
        print(f"ERROR: {args.server_url}/health not ready (HTTP {h_code}, {h_ms:.0f} ms): {h_body}", file=sys.stderr)
        _cleanup_soak16_artifacts()
        return 2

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
            _cleanup_soak16_artifacts()
            return 2

    if getattr(args, "direct_endpoint", False):
        routing_ok, routing_detail = True, f"direct Anthropic endpoint {args.server_url} (model={args.model})"
    else:
        routing_ok, routing_detail = verify_seatd_routing(args.model, args.server_url)
    if not routing_ok:
        print(f"ERROR: {routing_detail}", file=sys.stderr)
        _cleanup_soak16_artifacts()
        return 2
    print(f"[soak16:preflight] Verified routing: {routing_detail}")

    token_counter = make_production_token_counter(server_url=args.server_url, model_id=args.model)

    clone_infos: dict[str, dict[str, Any]] = {}
    for spec in specs:
        cinfo = create_soak16_scratch_clone(
            repo_root,
            scratch_root / spec.name,
            include_multimodal_assets=(spec.role == "soak_multimodal"),
        )
        clone_infos[spec.name] = cinfo
        if spec.role == "soak_multimodal":
            lane_results[spec.name].expected_png_canary = str(cinfo["png_canary"])
            lane_results[spec.name].expected_pdf_canary = str(cinfo["pdf_canary"])
        with state_lock:
            created_project_dirs.add(encode_claude_project_dir(cinfo["clone_dir"]))

    metrics_interval = float(args.poll_interval) if args.poll_interval != 2.0 else 5.0
    poller = LiveMetricsPoller(
        args.server_url,
        interval_s=metrics_interval,
        health_interval_s=0.5,
        freeze_threshold_ms=1000.0,
    )
    launch_env = _seatd_launch_env()

    def _declare_and_launch_seat_guarded(
        spec: LaneSpec,
        d_cmd: list[str],
        l_cmd: list[str],
        lr: LaneResult,
        *,
        ctx_label: str,
    ) -> subprocess.CompletedProcess[str] | None:
        """Atomically track lifecycle so cancellation NEVER spawns seats after teardown (`S5`)."""
        nonlocal in_flight_lifecycle
        with lifecycle_cond:
            if cancel_event.is_set():
                return None
            in_flight_lifecycle += 1
        try:
            d_proc = _run_cmd(d_cmd, timeout=30.0, env=launch_env)
            if d_proc.returncode != 0:
                lr.errors.append(f"{ctx_label} declare failed: {d_proc.stderr.strip() or d_proc.stdout.strip()}")
                return None
            with lifecycle_cond:
                owned_seats.add(spec.seat_name)
                if cancel_event.is_set():
                    return None
            l_proc = _run_cmd(l_cmd, timeout=45.0, env=launch_env)
            if l_proc.returncode != 0:
                lr.errors.append(f"{ctx_label} launch failed: {l_proc.stderr.strip() or l_proc.stdout.strip()}")
                return None
            if cancel_event.is_set():
                return None
            return l_proc
        finally:
            with lifecycle_cond:
                in_flight_lifecycle -= 1
                if in_flight_lifecycle == 0:
                    lifecycle_cond.notify_all()

    def _sig_handler(_signum: int, _frame: Any) -> None:
        cancel_event.set()
        raise KeyboardInterrupt()

    prev_sigterm = signal.signal(signal.SIGTERM, _sig_handler)
    try:
        poller.start()
        start_sample = poller.sample_once()
        if not start_sample.metrics_ok:
            print(f"ERROR: preflight /metrics failed: {start_sample.metrics}", file=sys.stderr)
            return 2

        soak_start_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        soak_t0 = time.monotonic()
        soak_deadline = soak_t0 + soak_duration_s
        print(
            f"[soak16] Running {len(specs)} concurrent real Claude Code seats (`--effort {args.effort}`) "
            f"for {args.soak_minutes:.1f} min (`0.5s` freeze-catcher + `{metrics_interval:.1f}s` /metrics)..."
        )

        def _boot_fresh_active_seat(spec: LaneSpec, clone_dir: Path, lr: LaneResult) -> Path | None:
            sid = str(uuid.uuid4())
            d_cmd, l_cmd = build_seatd_commands(
                spec,
                work_dir=clone_dir,
                model_selector=args.model,
                session_id=sid,
                work_label=args.work_label,
                seat_group=args.seat_group,
                effort=args.effort,
                resume_seeded=False,
                if_absent=True,
                permission_mode="auto",
                allowed_tools=SOAK16_ALLOWED_TOOLS,
                disallowed_tools=SOAK16_DISALLOWED_TOOLS,
                direct_endpoint=(args.server_url if getattr(args, "direct_endpoint", False) else None),
            )
            l_proc = _declare_and_launch_seat_guarded(spec, d_cmd, l_cmd, lr, ctx_label="active")
            if l_proc is None:
                return None
            ok, detail = _wait_seat_ready(spec.seat_name, timeout_s=90.0, cancel_event=cancel_event)
            if not ok:
                lr.errors.append(f"seat not ready: {detail}")
                return None
            actual_sid = _discover_seat_session_id(spec.seat_name, l_proc.stdout)
            if not actual_sid:
                lr.errors.append("unable to resolve active seat session UUID")
                return None
            proj_dir = encode_claude_project_dir(clone_dir)
            tpath = proj_dir / f"{actual_sid}.jsonl"
            lr.session_id = actual_sid
            lr.transcript_path = str(tpath)
            lr.all_transcript_paths.append(str(tpath))
            with state_lock:
                created_transcripts.add(tpath)
            return tpath

        def _run_active_lane(idx: int, spec: LaneSpec) -> None:
            lr = lane_results[spec.name]
            cinfo = clone_infos[spec.name]
            if spec.start_delay_s > 0 and _sleep_cancelable(spec.start_delay_s, cancel_event):
                return
            tpath = _boot_fresh_active_seat(spec, cinfo["clone_dir"], lr)
            if tpath is None:
                return
            turn_idx = 0
            while not cancel_event.is_set() and time.monotonic() < soak_deadline:
                if turn_idx > 0 and (soak_deadline - time.monotonic()) < 45.0:
                    break
                prompt = soak16_prompt_for_turn(spec, turn_idx, cinfo, lane_index=idx)
                tm = _send_turn_and_wait(
                    spec.seat_name,
                    prompt,
                    transcript_path=tpath,
                    phase="soak16",
                    turn_idx=turn_idx,
                    timeout_s=args.turn_timeout,
                    cancel_event=cancel_event,
                )
                lr.storm_turns.append(tm)
                print(
                    f"  [active:{spec.name}] turn {turn_idx + 1}: ok={tm.ok} "
                    f"wall={tm.wall_ms / 1000.0:.1f}s chars={tm.reply_chars} {tm.error}"
                )
                if not tm.ok:
                    break
                turn_idx += 1
                if spec.inter_turn_pause_s > 0 and time.monotonic() < soak_deadline:
                    if _sleep_cancelable(spec.inter_turn_pause_s, cancel_event):
                        break

        def _run_cold_fork_lane(idx: int, spec: LaneSpec) -> None:
            lr = lane_results[spec.name]
            cinfo = clone_infos[spec.name]
            clone_dir: Path = cinfo["clone_dir"]
            proj_dir = encode_claude_project_dir(clone_dir)
            if spec.start_delay_s > 0 and _sleep_cancelable(spec.start_delay_s, cancel_event):
                return
            rot_idx = 0
            global_turn_idx = 0
            while not cancel_event.is_set() and time.monotonic() < soak_deadline:
                if rot_idx > 0:
                    cleanup_seatd_seats([spec.seat_name])
                if cancel_event.is_set():
                    break
                sid = str(uuid.uuid4())
                nonce = f"soak16-{run_tag}-lane{idx}-rot{rot_idx}-{uuid.uuid4().hex[:10]}"
                tpath = proj_dir / f"{sid}.jsonl"
                rot_start_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
                # Subtract the measured post-`<env>` Claude Code skills/instructions/tools tail
                # (~106K uncached tokens on torad-server, calibrated dynamically from active lanes
                # when observed) so Turn-1 `uncached_tokens` lands cleanly inside `[115K, 200K]`!
                post_env_uncached_est = 106_000
                for cand_lr in lane_results.values():
                    if cand_lr.role != "soak_cold_fork" and cand_lr.transcript_path:
                        tp_cand = Path(cand_lr.transcript_path)
                        if tp_cand.is_file():
                            st_cand = parse_transcript_stats(tp_cand, after_iso=soak_start_iso)
                            if st_cand["usages"]:
                                u_first = st_cand["usages"][0]
                                obs_u = int(u_first["input_tokens"] + u_first["cache_creation_input_tokens"])
                                if 45_000 <= obs_u <= 135_000:
                                    post_env_uncached_est = max(45_000, obs_u - 400)
                                    break
                fork_meta = build_real_cold_fork_session_jsonl(
                    tpath,
                    session_id=sid,
                    cwd=clone_dir,
                    repo_root=repo_root,
                    model_id=args.model,
                    target_cold_tokens=max(20_000, spec.seeded_history_tokens - post_env_uncached_est),
                    run_nonce=nonce,
                    lane_index=idx,
                    rotation_index=rot_idx,
                    count_tokens_fn=token_counter,
                    server_url=args.server_url,
                )
                with state_lock:
                    created_transcripts.add(tpath)
                lr.session_id = sid
                lr.transcript_path = str(tpath)
                lr.all_transcript_paths.append(str(tpath))

                d_cmd, l_cmd = build_seatd_commands(
                    spec,
                    work_dir=clone_dir,
                    model_selector=args.model,
                    session_id=sid,
                    work_label=args.work_label,
                    seat_group=args.seat_group,
                    effort=args.effort,
                    resume_seeded=True,
                    if_absent=False,
                    permission_mode="auto",
                    allowed_tools=SOAK16_ALLOWED_TOOLS,
                    disallowed_tools=SOAK16_DISALLOWED_TOOLS,
                    direct_endpoint=(args.server_url if getattr(args, "direct_endpoint", False) else None),
                )
                l_proc = _declare_and_launch_seat_guarded(
                    spec, d_cmd, l_cmd, lr, ctx_label=f"cold rot {rot_idx}"
                )
                if l_proc is None:
                    break
                ok, detail = _wait_seat_ready(spec.seat_name, timeout_s=90.0, cancel_event=cancel_event)
                if not ok:
                    lr.errors.append(f"cold rot {rot_idx} not ready: {detail}")
                    break

                rot_rec = ColdRotationRecord(
                    rotation_idx=rot_idx,
                    session_id=sid,
                    transcript_path=str(tpath),
                    run_nonce=nonce,
                    seeded_cold_tokens_est=int(fork_meta["estimated_tokens"]),
                )
                rot_failed = False
                for sub_t in range(spec.turns):
                    if cancel_event.is_set() or (sub_t > 0 and time.monotonic() >= soak_deadline):
                        break
                    prompt = soak16_prompt_for_turn(spec, sub_t, cinfo, lane_index=idx)
                    tm = _send_turn_and_wait(
                        spec.seat_name,
                        prompt,
                        transcript_path=tpath,
                        phase=f"cold_rot{rot_idx}",
                        turn_idx=global_turn_idx,
                        timeout_s=args.turn_timeout,
                        cancel_event=cancel_event,
                    )
                    lr.storm_turns.append(tm)
                    global_turn_idx += 1
                    print(
                        f"  [cold:{spec.name}:rot{rot_idx}:t{sub_t + 1}] ok={tm.ok} "
                        f"wall={tm.wall_ms / 1000.0:.1f}s {tm.error}"
                    )
                    if not tm.ok:
                        rot_failed = True
                        break
                    if sub_t == 0:
                        rot_rec.turn1_wall_ms = tm.wall_ms
                        t1_stats = parse_transcript_stats(tpath, after_iso=rot_start_iso)
                        if t1_stats["usages"]:
                            u0 = t1_stats["usages"][0]
                            rot_rec.turn1_cached_tokens = int(u0["cache_read_input_tokens"])
                            rot_rec.turn1_uncached_tokens = int(
                                u0["input_tokens"] + u0["cache_creation_input_tokens"]
                            )
                            rot_rec.turn1_prompt_tokens = (
                                rot_rec.turn1_cached_tokens + rot_rec.turn1_uncached_tokens
                            )
                    else:
                        rot_rec.followup_turns_ok += 1
                lr.cold_rotations.append(rot_rec)
                if rot_failed:
                    break
                rot_idx += 1

        def _dispatch_lane(spec_and_idx: tuple[int, LaneSpec]) -> None:
            idx, spec = spec_and_idx
            if spec.role == "soak_cold_fork":
                _run_cold_fork_lane(idx, spec)
            else:
                _run_active_lane(idx, spec)

        _run_pool_cancelable(len(specs), _dispatch_lane, list(enumerate(specs)), cancel_event)

        soak_elapsed_s = time.monotonic() - soak_t0
        end_sample = poller.sample_once()
        poller.stop()

        for lr in lane_results.values():
            tpaths = [Path(p) for p in lr.all_transcript_paths] if lr.all_transcript_paths else (
                [Path(lr.transcript_path)] if lr.transcript_path else []
            )
            if tpaths:
                _aggregate_transcript_stats_into_lane(lr, tpaths, after_iso=soak_start_iso)

        ordered_results = [lane_results[s.name] for s in specs]
        scorecard = evaluate_soak16_gates(
            start_metrics=start_sample.metrics if start_sample.metrics_ok else {},
            end_metrics=end_sample.metrics if end_sample.metrics_ok else {},
            metrics_samples=poller.samples,
            health_samples=poller.health_samples,
            freeze_incidents=poller.freeze_incidents,
            http_5xx_count=poller.http_5xx_count,
            lane_results=ordered_results,
            soak_elapsed_s=soak_elapsed_s,
            soak_start_ts=start_sample.ts,
            target_concurrency=len(specs),
            routing_verified=routing_ok,
            routing_detail=routing_detail,
        )
        md = format_soak16_markdown_report(scorecard, ordered_results)

        report_dir = Path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        json_out = report_dir / f"soak16-replay-{run_tag}.json"
        md_out = report_dir / f"soak16-replay-{run_tag}.md"
        json_out.write_text(
            json.dumps(
                {
                    "scorecard": scorecard,
                    "lanes": [asdict(lr) for lr in ordered_results],
                    "freeze_incidents": [asdict(fi) for fi in poller.freeze_incidents],
                    "health_polls_count": len(poller.health_samples),
                    "metrics_samples_count": len(poller.samples),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        md_out.write_text(md, encoding="utf-8")
        print("\n" + md)
        print(f"Soak16 reports saved: {md_out} and {json_out}")
        return 0 if scorecard["overall_pass"] else 1
    finally:
        cancel_event.set()
        signal.signal(signal.SIGTERM, prev_sigterm)
        poller.stop()
        if not args.keep_seats:
            with lifecycle_cond:
                deadline_drain = time.monotonic() + 90.0
                while in_flight_lifecycle > 0 and time.monotonic() < deadline_drain:
                    lifecycle_cond.wait(timeout=max(0.1, deadline_drain - time.monotonic()))
                to_clean = sorted(owned_seats)
            cleanup_seatd_seats(to_clean)
            with lifecycle_cond:
                stragglers = sorted(owned_seats.difference(to_clean))
            if stragglers:
                cleanup_seatd_seats(stragglers)
            _cleanup_soak16_artifacts()
        else:
            print(f"[keep-seats] Retained soak16 seats and clones at {scratch_root}")


def run_replay(args: argparse.Namespace) -> int:
    global _DIRECT_ENDPOINT_ACTIVE
    _DIRECT_ENDPOINT_ACTIVE = bool(getattr(args, "direct_endpoint", False))
    if args.mode == "soak16":
        return run_soak16_replay(args)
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
                direct_endpoint=(args.server_url if getattr(args, "direct_endpoint", False) else None),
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

    if getattr(args, "direct_endpoint", False):
        routing_ok, routing_detail = True, f"direct Anthropic endpoint {args.server_url} (model={args.model})"
    else:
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
                    direct_endpoint=(args.server_url if getattr(args, "direct_endpoint", False) else None),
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
                deadline_drain = time.monotonic() + 90.0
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
    ap.add_argument(
        "--mode",
        choices=("quick", "full", "chaos", "soak16"),
        default="chaos",
        help="soak16 (10 active multi-turn + 6 rotating 115K-200K cold forks), chaos, quick, or full",
    )
    ap.add_argument("--soak-minutes", type=float, default=20.0, help="Duration in minutes for --mode soak16 (default: 20, e.g. 15..90)")
    ap.add_argument("--concurrency", type=int, default=16, help="Total concurrent real seatd Claude Code lanes in --mode soak16 (default: 16)")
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
    ap.add_argument("--direct-endpoint", action="store_true", help="Route seats directly to loopback --server-url via seatd --endpoint + ANTHROPIC_BASE_URL (skipping splice.toml)")
    ap.add_argument("--dry-run", action="store_true", help="Validate plan, snapshot parsing, and seatd commands without starting seats")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_replay(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
