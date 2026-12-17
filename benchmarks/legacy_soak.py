"""Offline compatibility for historical soak artifacts, not a workload entry point."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import secrets
import struct
import tomllib
from typing import Any, Sequence
from urllib.parse import urlparse
import zipfile
import zlib

from benchmarks.replay_work_load_seatd import (
    ALLOWED_READONLY_TOOLS,
    DISALLOWED_MUTATING_TOOLS,
    TARGET_CONTEXT_WINDOW_TOKENS,
    FreezeIncident,
    HealthPollSample,
    LaneResult,
    LaneSpec,
    MetricsSample,
    WorkBaseline,
    _metrics_has_counters,
    _slo_bucket_count,
)

DEFAULT_SPLICE_MODEL = "claude-inkling-tpu--Inkling-2-Small-abliterated-W4A8-TPU"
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
# Claude Code's base system prompt + tool definitions contribute ~16-18K tokens.
CLAUDE_CODE_OVERHEAD_TOKENS = 17_000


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
) -> tuple[list[str], list[str]]:
    """Build `(declare_cmd, launch_cmd)` for a real Claude Code seat via seatd.

    Legacy planning uses `seatd declare --if-absent` + `seatd resume --session <id>` for seeded
    transcripts (so seatd passes `--resume <id>` without injecting a conflicting
    `--session-id`, and never collides with another active run), and `seatd declare`
    + `seatd start` for cold lanes. Disables unrelated MCP servers via
    `--strict-mcp-config`, grants read-only access to the sandbox corpus via
    `--add-dir` + `--allowedTools Read,Grep,Glob` (or full isolated clone tools in
    `soak16`), and sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to match splice.toml's
    409,600-token window.
    """
    env_ctx = f"CLAUDE_CODE_MAX_CONTEXT_TOKENS={TARGET_CONTEXT_WINDOW_TOKENS}"
    provider = "claude"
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
    declare_cmd.extend(["--model", model_selector])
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
        permission_mode,
        "--allowedTools",
        allowed_tools,
        "--disallowedTools",
        disallowed_tools,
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
        launch_cmd = ["seatd", "start", spec.seat_name, "--env", env_ctx]
        launch_cmd.append("--json")
    return declare_cmd, launch_cmd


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


SOAK16_SERVING_COMPACTION_FILES: tuple[str, ...] = (
    "src/torad_tpu/scheduler/loop.py",
    "src/torad_tpu/scheduler/admission.py",
    "src/torad_tpu/scheduler/interleave.py",
    "src/torad_tpu/cache/prefix/pages.py",
    "src/torad_tpu/cache/transcript/continuity.py",
    "src/torad_tpu/engine/sessions/parking.py",
    "src/torad_tpu/cache/offload/tiers.py",
    "src/torad_tpu/cache/offload/nvme.py",
    "src/torad_tpu/engine/pipeline.py",
    "src/torad_tpu/engine/speculation/verification.py",
    "src/torad_tpu/engine/speculation/tuning.py",
    "src/torad_tpu/scheduler/preemption.py",
    "src/torad_tpu/fleet/handoff.py",
    "src/torad_tpu/observability/slo.py",
    "src/torad_tpu/engine/compilation/manifest.py",
    "src/torad_tpu/cli.py",
)

SOAK16_PAGESEDIT_STEPS: tuple[tuple[str, str], ...] = (
    ("src/torad_tpu/scheduler/loop.py", "Interleaved prefill/decode loop and batch slot assembly"),
    ("src/torad_tpu/scheduler/admission.py", "Age-ordered admission queue and head-of-line skip bounds"),
    ("src/torad_tpu/scheduler/interleave.py", "Guaranteed prefill share and cold-token debt pacing"),
    ("src/torad_tpu/cache/prefix/pages.py", "Chained page hashing, refcounts, and BoundarySnapshot invariants"),
    ("src/torad_tpu/cache/transcript/continuity.py", "Exact transcript token reuse and suffix encoding"),
    ("src/torad_tpu/engine/sessions/parking.py", "Async turn commit and slot and page reclamation"),
    ("src/torad_tpu/kernels/attention/dispatch.py", "BlockSpec 1024-token paged Far-KV split-K attention kernel"),
    ("src/torad_tpu/kernels/moe/w4a8.py", "4-chip EP4/TP4 W4A8 MoE dispatch and tile sizing"),
    ("src/torad_tpu/kernels/primitives/fused.py", "Fused Tuned DSpark Markov draft and Leviathan verification"),
    ("src/torad_tpu/kernels/attention/sliding_window.py", "40-layer SWA ring buffer prefill and boundary capture"),
)

SOAK16_FOLLOWUPS: tuple[str, ...] = (
    (
        "Pick this work back up. The checkout may have moved on since we last talked: check "
        "`git status` and `git log -5` first, then re-read the files in our session (`Read` at least "
        "two concrete slices in `src/torad_tpu/`) and carry the engineering analysis forward. "
        "End with a structured summary of concrete invariants and any risks found."
    ),
    (
        "Review everything this session inspected or proposed for correctness bugs: re-read each "
        "relevant file section in `src/torad_tpu/`, look for concurrency, KV-page "
        "refcount, or batch-padding edge cases that were missed, and write concrete `file:line` "
        "fix notes to `AUDIT_NOTES.md`."
    ),
    (
        "Write the pull request description for this work: what changed or was verified, why, and "
        "how it is tested. Read the involved files first so every `file:line` detail is accurate, "
        "then write the full PR writeup to `PR.md`."
    ),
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
            "1. Core Engine & Memory Hierarchy Constants (cross-check vs config/cache.py & config/speculation.py)",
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
                    "Read `BENCHMARK_FINDINGS.md`, `src/torad_tpu/scheduler/interleave.py`, "
                    "and `src/torad_tpu/scheduler/admission.py`. Then write a comprehensive 2,500-word "
                    "technical design document to `docs/design/prefill-fairness-and-batch-scaling.md` in one "
                    "continuous pass covering age-ordered prefill admission, chunked prefill shares alongside "
                    "16 active decode slots, failure modes, and SLO math. Write the full 2,500 words in one go."
                )
            return (
                "Read `README.md`, `src/torad_tpu/engine/speculation/tuning.py`, and "
                "`src/torad_tpu/cache/offload/tiers.py`. Then write a comprehensive 2,500-word "
                "technical design document to `docs/design/adaptive-dspark-and-tiered-kv.md` in one continuous "
                "pass covering adaptive `batch_draft_depths` K(B) for W4A8 MoE expert bandwidth, HBM3/DDR5/NVMe "
                "KV tiering, eviction invariants, and benchmark methodology. Write the full 2,500 words in one go."
            )
        if turn_idx % 2 == 1:
            return (
                "Read `src/torad_tpu/observability/slo.py` and the design document you wrote in "
                "`docs/design/`, then write a 2,500-word companion verification & failure-injection specification "
                "to `docs/design/soak-verification-matrix.md` in one continuous pass with concrete equations "
                "and edge-case tables."
            )
        return SOAK16_FOLLOWUPS[(turn_idx // 2) % len(SOAK16_FOLLOWUPS)]

    if spec.role == "soak_explore":
        if turn_idx == 0:
            return (
                "Explain exactly how a `/v1/messages` request flows through `torad-tpu` from HTTP arrival "
                "to speculative decode token emission. Read `src/torad_tpu/api/app.py`, "
                "`src/torad_tpu/scheduler/loop.py`, `src/torad_tpu/scheduler/admission.py`, "
                "and `src/torad_tpu/cache/transcript/continuity.py`, tracing the exact call path and lock "
                "boundaries with `file:line` references. Be thorough."
            )
        return SOAK16_FOLLOWUPS[(turn_idx - 1) % len(SOAK16_FOLLOWUPS)]

    if spec.role == "soak_review":
        if turn_idx == 0:
            return (
                "Act as a senior PR reviewer. Run `git log --oneline -30` and `git diff HEAD~10 --stat` "
                "(or `git show --stat HEAD` if shallow), read the largest changed files under "
                "`src/torad_tpu/` in full sections using `Read`, and write a thorough "
                "architectural & bug review with `file:line` findings to `REVIEW_FINDINGS.md`."
            )
        return SOAK16_FOLLOWUPS[(turn_idx - 1) % len(SOAK16_FOLLOWUPS)]

    if spec.role == "soak_compaction":
        cycle_pos = turn_idx % 7
        if cycle_pos == 6:
            return (
                "/compact Preserve every `src/torad_tpu/**/*.py` module name read so far, "
                "its exported classes/functions, KV-page invariants, and open concurrency risks."
            )
        b_start = (cycle_pos * 3) % len(SOAK16_SERVING_COMPACTION_FILES)
        batch_files = [
            SOAK16_SERVING_COMPACTION_FILES[(b_start + k) % len(SOAK16_SERVING_COMPACTION_FILES)]
            for k in range(3)
        ]
        joined = ", ".join(f"`{f}`" for f in batch_files)
        return (
            f"Read each of these `src/torad_tpu/` files in full one by one (do not skip): "
            f"{joined}. After reading all three, write a structured inventory of every exported class and "
            f"key function with line numbers and state invariants."
        )

    if spec.role == "soak_subagents":
        trios = (
            (
                "src/torad_tpu/scheduler/loop.py",
                "src/torad_tpu/scheduler/admission.py",
                "src/torad_tpu/cache/transcript/continuity.py",
            ),
            (
                "src/torad_tpu/scheduler/interleave.py",
                "src/torad_tpu/cache/prefix/pages.py",
                "src/torad_tpu/engine/sessions/parking.py",
            ),
            (
                "src/torad_tpu/engine/speculation/tuning.py",
                "src/torad_tpu/cache/offload/tiers.py",
                "src/torad_tpu/scheduler/preemption.py",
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
                f"`src/torad_tpu/kernels/quantization/kv_layout.py`, `src/torad_tpu/config/cache.py` "
                f"and `src/torad_tpu/config/speculation.py` to cross-check "
                f"`BLOCKSPEC_PAGE_SIZE`, `DEFAULT_GLOBAL_KV_PAGES`, `DEFAULT_DRAFT_DEPTH`, and the `(B, K)` table."
            )
        if turn_idx % 2 == 1:
            return (
                f"Re-read `{pdf_p}` (Pages 2 and 3) and `src/torad_tpu/engine/speculation/tuning.py` "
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


def evaluate_legacy_chaos_checks(
    lane_results: list[LaneResult],
    valid_storm_samples: list[MetricsSample],
    *,
    steady_walls: list[float],
    compaction_walls: list[float],
    resume_200k_walls: list[float],
    subagent_walls: list[float],
    peak_active: int,
    peak_prefill: int,
    tpot_p50: float,
) -> list[dict[str, Any]]:
    """Offline checks for historical multi-role chaos soak fixtures (not used by native 200K+ runs)."""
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
    max_steady_at_burst_sample = 0
    triple_intersection_samples = 0
    for s in valid_storm_samples:
        in_any_burst = any(b_start <= s.ts <= b_end for b_start, b_end in burst_intervals)
        if not in_any_burst:
            continue
        active_steady_at_ts = sum(
            1
            for lr in steady_lanes
            if any(t.ok and t.started_at <= s.ts <= t.ended_at for t in lr.storm_turns)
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
    return [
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


def evaluate_legacy_lane_fidelity(lr: LaneResult) -> tuple[bool, list[str]]:
    """Offline fidelity rules for historical multi-role soak lanes (unused by native `coding` runs)."""
    issues: list[str] = []
    seeded = False
    if lr.role in ("hot_burst", "parked_victim"):
        seeded = True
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
        seeded = True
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
        seeded = True
        if lr.read_tool_calls < 1:
            issues.append(f"{lr.name}: 0 Read calls")
        min_prompt = int(0.60 * lr.target_total_tokens) if lr.target_total_tokens > 0 else 0
        if min_prompt > 0 and lr.max_prompt_tokens < min_prompt:
            issues.append(f"{lr.name}: max_prompt={lr.max_prompt_tokens:,} < {min_prompt:,}")
        min_out = 200 if lr.role == "mid_decode" else 350
        if lr.total_output_tokens < min_out:
            issues.append(f"{lr.name}: output_tokens={lr.total_output_tokens} < {min_out}")
    elif lr.role == "warm_short":
        seeded = True
        if lr.read_tool_calls < 1:
            issues.append(f"{lr.name}: 0 Read calls")
        min_prompt = int(0.50 * lr.target_total_tokens) if lr.target_total_tokens > 0 else 0
        if min_prompt > 0 and lr.max_prompt_tokens < min_prompt:
            issues.append(f"{lr.name}: max_prompt={lr.max_prompt_tokens:,} < {min_prompt:,}")
    return seeded, issues
