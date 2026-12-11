# cython: annotation_typing=False
"""CLI entrypoint (`torad-tpu-serve`) for 4-chip Cloud TPU v5p-8 serving of Inkling 2 Small.

Serves OpenAI (`/v1/models`, `/v1/chat/completions` JSON + SSE) and Anthropic (`/v1/messages`
JSON + SSE) endpoints plus `/health` and `/metrics`, streaming GGUF weights directly from local
disk, HTTPS (e.g. Cloudflare R2 `packs.torad.ai`), or GCS (`gs://`) into TPU HBM3.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Callable, Mapping, Optional, Sequence, Tuple

from models.inkling2_small import format_version_string
from models.inkling2_small.serving.compaction_guard import (
    DEFAULT_ADVERTISED_CONTEXT,
    DEFAULT_PHYSICAL_MAX_CONTEXT,
    resolve_advertised_context,
)

KV_MODES: Tuple[str, ...] = ("int8", "int4", "hybrid_int4", "k8v4_for")
KV_MODE_CLI_CHOICES: Tuple[str, ...] = ("int8", "int4", "hybrid_int4", "k8v4_for", "auto")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8090
DEFAULT_MAX_CONTEXT = DEFAULT_PHYSICAL_MAX_CONTEXT  # 432 * 1024 = 442,368 (+32K compaction headroom above 400K)
DEFAULT_MAX_BATCH_SIZE = 32
DEFAULT_GLOBAL_KV_PAGES = 1280
DEFAULT_DRAFT_DEPTH = 7
DEFAULT_IDLE_OFFLOAD_TTL_S = 1800.0  # 30 minutes
DEFAULT_HOST_KV_GB = 224.0
DEFAULT_KV_DISK_GB = 256.0
DEFAULT_MODEL_ID = "inkling-2-small"
DEFAULT_COMPACT_SNAPSHOTS = True
DEFAULT_HICACHE_WRITE_THROUGH = True
DEFAULT_QUEST_MIN_CONTEXT_TOKENS = 65_536
DEFAULT_HOST_RAM_RESERVE_GIB = 48.0
_MIN_CLAMPED_HOST_KV_GB = 8.0
_MIN_HOST_RAM_FOR_AUTO_CLAMP_GIB = 64.0

_AUTO_HYBRID_MIN_BATCH = 12
_AUTO_HYBRID_MIN_CONTEXT = 131_072


@dataclass(frozen=True)
class ServerConfig:
    """Resolved CLI + environment configuration for `torad-tpu-serve`."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    model: Optional[str] = None
    tokenizer: Optional[str] = None
    dspark: Optional[str] = None
    draft_depth: int = DEFAULT_DRAFT_DEPTH
    kv_mode: str = "int8"
    max_context: int = DEFAULT_MAX_CONTEXT
    advertised_context: int = DEFAULT_ADVERTISED_CONTEXT
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    global_kv_pages: int = DEFAULT_GLOBAL_KV_PAGES
    system_prefix_file: Optional[str] = None
    api_key: Optional[str] = None
    model_id: str = DEFAULT_MODEL_ID
    log_level: str = "info"
    idle_offload_ttl_s: float = DEFAULT_IDLE_OFFLOAD_TTL_S
    host_kv_gb: float = DEFAULT_HOST_KV_GB
    kv_disk_cache_dir: Optional[str] = None
    kv_disk_gb: float = DEFAULT_KV_DISK_GB
    quest_topk_pages: int = 0
    export_checkpoint: Optional[str] = None
    mmproj: Optional[str] = None
    disable_mmproj: bool = False
    batch_draft_depths: Optional[str] = None
    compact_snapshots: bool = DEFAULT_COMPACT_SNAPSHOTS
    hicache_write_through: bool = DEFAULT_HICACHE_WRITE_THROUGH
    quest_min_context_tokens: int = DEFAULT_QUEST_MIN_CONTEXT_TOKENS


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean value (0/1/true/false/yes/no/on/off), got {raw!r}")


def _read_linux_mem_available_bytes(meminfo_path: str = "/proc/meminfo") -> Optional[int]:
    """Read Linux `MemAvailable` from `/proc/meminfo` in bytes, or return `None` when unavailable."""
    try:
        with open(meminfo_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kib = int(parts[1])
                        if kib > 0:
                            return kib * 1024
    except (OSError, ValueError):
        return None
    return None


def clamp_host_kv_gb_to_available_ram(
    requested_gb: float,
    *,
    mem_available_bytes: int | None = None,
    reserve_gib: float = DEFAULT_HOST_RAM_RESERVE_GIB,
) -> float:
    """Clamp `requested_gb` on large-RAM hosts (`>= 64 GiB` available) to leave `reserve_gib` headroom.

    Reads `/proc/meminfo` `MemAvailable` on Linux when `mem_available_bytes` is `None`. Returns
    `requested_gb` unchanged when disabled (`<= 0`), when `/proc/meminfo` is unavailable, or when
    available RAM is `< 64 GiB` (so 16-32 GB laptops and CI hosts are unaffected).
    """
    req = float(requested_gb)
    if req <= 0.0 or not math.isfinite(req):
        return req
    avail_bytes: Optional[int]
    if mem_available_bytes is None:
        if not sys.platform.startswith("linux"):
            return req
        avail_bytes = _read_linux_mem_available_bytes()
    else:
        avail_bytes = int(mem_available_bytes)
    if avail_bytes is None or avail_bytes <= 0:
        return req
    avail_gib = avail_bytes / float(1024**3)
    if avail_gib < _MIN_HOST_RAM_FOR_AUTO_CLAMP_GIB:
        return req
    raw_cap = max(_MIN_CLAMPED_HOST_KV_GB, avail_gib - float(reserve_gib))
    if req <= raw_cap:
        return req
    clamped = round(raw_cap, 2)
    if clamped >= req:
        return req
    print(
        f"[torad-tpu-serve] Clamping --host-kv-gb from {req:.2f} GiB to {clamped:.2f} GiB "
        f"(MemAvailable={avail_gib:.1f} GiB, reserve={float(reserve_gib):.1f} GiB) to prevent Host RAM OOM.",
        file=sys.stderr,
        flush=True,
    )
    return clamped


def _is_mixed_w3w4_model_source(model: Optional[str]) -> bool:
    if not model:
        return False
    raw = str(model).strip()
    if not raw:
        return False
    low = raw.lower().rstrip("/")
    if low.endswith(".gguf"):
        return False
    if not low.startswith(("http://", "https://", "gs://", "s3://")):
        manifest_path = Path(raw) / "manifest.json"
        if manifest_path.is_file():
            try:
                doc = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(doc, Mapping):
                    return str(doc.get("moe_sharding") or "").strip().lower() == "mixed_w3w4_tp4"
            except Exception:
                pass
    tail = low.rsplit("/", 1)[-1].split("?", 1)[0]
    return any(tok in tail for tok in ("mixed-w3w4", "mixed_w3w4", "w3w4", "odd4"))


def resolve_kv_mode(
    raw_mode: str,
    *,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    max_context: int = DEFAULT_MAX_CONTEXT,
    model: Optional[str] = None,
) -> str:
    """Validate and resolve `--kv-mode` (`int8`, `int4`, `hybrid_int4`, `k8v4_for`, or `auto`).

    When `'auto'` is passed:
      - Selects `'k8v4_for'` for Mixed W3/W4 (`odd4`) long-context serving (`20` hot 400K HBM3
        seats + `40` warm DDR5 400K seats = `60` total 400K sessions on `v5p-8`).
      - Selects `'hybrid_int4'` for GGUF / W4 high-concurrency long-context serving
        (`max_batch_size >= 12` and `max_context >= 131,072`).
      - Selects `'int8'` otherwise.
    """
    norm = str(raw_mode).strip().lower()
    if norm in KV_MODES:
        return norm
    if norm == "auto":
        if int(max_batch_size) >= _AUTO_HYBRID_MIN_BATCH and int(max_context) >= _AUTO_HYBRID_MIN_CONTEXT:
            if _is_mixed_w3w4_model_source(model):
                return "k8v4_for"
            return "hybrid_int4"
        return "int8"
    raise ValueError(
        f"Unsupported --kv-mode={raw_mode!r}; supported modes are {KV_MODES} (or 'auto')."
    )


def build_arg_parser(environ: Optional[Mapping[str, str]] = None) -> argparse.ArgumentParser:
    """Build the configurable CLI parser with `TORAD_TPU_*` environment fallbacks."""
    env = os.environ if environ is None else environ

    parser = argparse.ArgumentParser(
        prog="torad-tpu-serve",
        description=(
            "Inkling 2 Small continuous-batching HTTP server for 4-chip Cloud TPU v5p-8 "
            "(OpenAI /v1/chat/completions + Anthropic /v1/messages)."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {format_version_string()}",
    )
    parser.add_argument(
        "--host",
        default=env.get("TORAD_TPU_HOST") or DEFAULT_HOST,
        help=f"Bind IP address (env TORAD_TPU_HOST, default {DEFAULT_HOST!r}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=_env_int(env, "TORAD_TPU_PORT", DEFAULT_PORT),
        help=f"Bind TCP port (env TORAD_TPU_PORT, default {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--model",
        default=env.get("TORAD_TPU_MODEL") or None,
        help=(
            "Path, HTTPS URL, or gs:// URI to Inkling 2 Small .gguf weights or a pre-quantized "
            "4-chip sharded checkpoint prefix (env TORAD_TPU_MODEL)."
        ),
    )
    parser.add_argument(
        "--tokenizer",
        default=env.get("TORAD_TPU_TOKENIZER") or None,
        help="Path, HTTPS URL, or gs:// URI to tokenizer.json (env TORAD_TPU_TOKENIZER).",
    )
    parser.add_argument(
        "--dspark",
        default=env.get("TORAD_TPU_DSPARK") or None,
        help="Optional path, HTTPS URL, or gs:// URI to Tuned DSpark .gguf drafter (env TORAD_TPU_DSPARK).",
    )
    parser.add_argument(
        "--draft-depth",
        dest="draft_depth",
        type=int,
        default=_env_int(env, "TORAD_TPU_DRAFT_DEPTH", DEFAULT_DRAFT_DEPTH),
        help=(
            f"DSpark speculative draft depth K in [0..15] (0 disables spec dec; "
            f"env TORAD_TPU_DRAFT_DEPTH, default {DEFAULT_DRAFT_DEPTH})."
        ),
    )
    parser.add_argument(
        "--kv-mode",
        dest="kv_mode",
        default=env.get("TORAD_TPU_KV_MODE") or "int8",
        help=(
            f"Global KV cache precision/layout mode {KV_MODES} or 'auto' "
            f"(env TORAD_TPU_KV_MODE, default 'int8'; 'hybrid_int4' saves ~38-45%% KV HBM "
            f"with an exact 2048-token INT8 Near ring + FWHT-INT4 Far pages for ~1.6-1.8x "
            f"more resident pages on v5p-8; 'auto' picks 'hybrid_int4' when "
            f"--max-batch-size >= {_AUTO_HYBRID_MIN_BATCH} and --max-context >= {_AUTO_HYBRID_MIN_CONTEXT})."
        ),
    )
    parser.add_argument(
        "--max-context",
        dest="max_context",
        type=int,
        default=_env_int(env, "TORAD_TPU_MAX_CONTEXT", DEFAULT_MAX_CONTEXT),
        help=(
            f"Physical maximum context window in tokens (env TORAD_TPU_MAX_CONTEXT, "
            f"default {DEFAULT_MAX_CONTEXT} = 432K with +32K compaction headroom above 400K)."
        ),
    )
    parser.add_argument(
        "--advertised-context",
        dest="advertised_context",
        type=int,
        default=_env_int(env, "TORAD_TPU_ADVERTISED_CONTEXT", 0),
        help=(
            f"Context window advertised on /v1/models (env TORAD_TPU_ADVERTISED_CONTEXT, "
            f"default 0 = auto {DEFAULT_ADVERTISED_CONTEXT} when --max-context > {DEFAULT_ADVERTISED_CONTEXT})."
        ),
    )
    parser.add_argument(
        "--max-batch-size",
        dest="max_batch_size",
        type=int,
        default=_env_int(env, "TORAD_TPU_MAX_BATCH_SIZE", DEFAULT_MAX_BATCH_SIZE),
        help=f"Max concurrent active decoding slots (env TORAD_TPU_MAX_BATCH_SIZE, default {DEFAULT_MAX_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--global-kv-pages",
        dest="global_kv_pages",
        type=int,
        default=_env_int(env, "TORAD_TPU_GLOBAL_KV_PAGES", DEFAULT_GLOBAL_KV_PAGES),
        help=(
            "1024-token global KV pages per chip; default 1280 auto-sizes upward from free TPU HBM3 "
            "(env TORAD_TPU_GLOBAL_KV_PAGES)."
        ),
    )
    parser.add_argument(
        "--system-prefix-file",
        dest="system_prefix_file",
        default=env.get("TORAD_TPU_SYSTEM_PREFIX_FILE") or None,
        help="Optional UTF-8 shared system prompt file to prefill & pin in HBM3 at startup.",
    )
    parser.add_argument(
        "--idle-offload-ttl-seconds",
        dest="idle_offload_ttl_s",
        type=float,
        default=_env_float(env, "TORAD_TPU_IDLE_OFFLOAD_TTL_S", DEFAULT_IDLE_OFFLOAD_TTL_S),
        help=(
            "Idle seconds in TPU HBM3 before automatically offloading context to Host DDR5 RAM "
            "(env TORAD_TPU_IDLE_OFFLOAD_TTL_S, default 1800 = 30 min; <=0 disables)."
        ),
    )
    parser.add_argument(
        "--host-kv-gb",
        dest="host_kv_gb",
        type=float,
        default=_env_float(env, "TORAD_TPU_HOST_KV_GB", DEFAULT_HOST_KV_GB),
        help=(
            "Host DDR5 RAM budget in GiB for Tier-2 offloaded KV pages "
            "(env TORAD_TPU_HOST_KV_GB, default 224.0, auto-clamped to available RAM; 0 disables)."
        ),
    )
    parser.add_argument(
        "--kv-disk-cache-dir",
        dest="kv_disk_cache_dir",
        default=env.get("TORAD_TPU_KV_DISK_CACHE_DIR") or None,
        help=(
            "Optional local NVMe directory for Tier-3 spilled KV pages & warm-restart manifest "
            "(env TORAD_TPU_KV_DISK_CACHE_DIR)."
        ),
    )
    parser.add_argument(
        "--kv-disk-gb",
        dest="kv_disk_gb",
        type=float,
        default=_env_float(env, "TORAD_TPU_KV_DISK_GB", DEFAULT_KV_DISK_GB),
        help=(
            f"Max disk budget in GiB for Tier-3 NVMe KV cache "
            f"(env TORAD_TPU_KV_DISK_GB, default {DEFAULT_KV_DISK_GB})."
        ),
    )
    parser.add_argument(
        "--quest-topk-pages",
        dest="quest_topk_pages",
        type=int,
        default=_env_int(env, "TORAD_TPU_QUEST_TOPK_PAGES", 0),
        help=(
            "Optional Quest sparse Far-KV top-K 1024-token pages per global layer during decode/verify "
            "(env TORAD_TPU_QUEST_TOPK_PAGES, default 0 = full dense Far-KV)."
        ),
    )
    parser.add_argument(
        "--quest-min-context-tokens",
        dest="quest_min_context_tokens",
        type=int,
        default=_env_int(env, "TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS", DEFAULT_QUEST_MIN_CONTEXT_TOKENS),
        help=(
            f"Minimum context length in tokens before HiSparse Quest sparse Far-KV activates "
            f"(dense below threshold; env TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS, "
            f"default {DEFAULT_QUEST_MIN_CONTEXT_TOKENS})."
        ),
    )
    parser.add_argument(
        "--compact-snapshots",
        dest="compact_snapshots",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(env, "TORAD_TPU_COMPACT_SNAPSHOTS", DEFAULT_COMPACT_SNAPSHOTS),
        help=(
            "Compress parked boundary snapshots on Host RAM (saves RAM at the cost of CPU "
            "decompression latency on warm turn resume; env TORAD_TPU_COMPACT_SNAPSHOTS, "
            f"default {DEFAULT_COMPACT_SNAPSHOTS})."
        ),
    )
    parser.add_argument(
        "--hicache-write-through",
        dest="hicache_write_through",
        action=argparse.BooleanOptionalAction,
        default=_env_bool(env, "TORAD_TPU_HICACHE_WRITE_THROUGH", DEFAULT_HICACHE_WRITE_THROUGH),
        help=(
            "Asynchronously write-through committed KV pages into Tier-2 Host DDR5 HiCache "
            "so evicted sessions resume without cold prefill (env TORAD_TPU_HICACHE_WRITE_THROUGH, "
            f"default {DEFAULT_HICACHE_WRITE_THROUGH})."
        ),
    )
    parser.add_argument(
        "--export-checkpoint",
        dest="export_checkpoint",
        default=env.get("TORAD_TPU_EXPORT_CHECKPOINT") or None,
        help=(
            "Optional local directory or gs:// prefix to export post-tpu_quant 4-chip sharded "
            "weights + tokenizer + warm compile cache after loading from GGUF "
            "(env TORAD_TPU_EXPORT_CHECKPOINT)."
        ),
    )
    parser.add_argument(
        "--mmproj",
        dest="mmproj",
        default=env.get("TORAD_MMPROJ_PATH") or env.get("TORAD_TPU_MMPROJ") or None,
        help=(
            "Optional path, HTTPS URL, or gs:// URI to Inkling2v mmproj .gguf vision weights "
            "(env TORAD_MMPROJ_PATH; auto-resolves default R2 mmproj unless --no-mmproj is set)."
        ),
    )
    parser.add_argument(
        "--no-mmproj",
        dest="disable_mmproj",
        action="store_true",
        default=(env.get("TORAD_DISABLE_MMPROJ", "").strip().lower() in ("1", "true", "yes", "on")),
        help="Disable loading Inkling2v vision projector weights (env TORAD_DISABLE_MMPROJ=1).",
    )
    parser.add_argument(
        "--batch-draft-depths",
        dest="batch_draft_depths",
        default=env.get("TORAD_TPU_BATCH_DRAFT_DEPTHS") or None,
        help=(
            "Optional comma-separated batch_bucket:draft_k overrides, e.g. "
            "'1:7,2:7,4:7,8:3,16:3,32:2' (env TORAD_TPU_BATCH_DRAFT_DEPTHS)."
        ),
    )
    parser.add_argument(
        "--api-key",
        dest="api_key",
        default=env.get("TORAD_TPU_API_KEY") or None,
        help="Optional bearer / x-api-key required on /v1/* endpoints (env TORAD_TPU_API_KEY).",
    )
    parser.add_argument(
        "--model-id",
        dest="model_id",
        default=env.get("TORAD_TPU_MODEL_ID") or DEFAULT_MODEL_ID,
        help=f"Public model ID returned by /v1/models and responses (default {DEFAULT_MODEL_ID!r}).",
    )
    parser.add_argument(
        "--log-level",
        dest="log_level",
        default=env.get("TORAD_TPU_LOG_LEVEL") or "info",
        choices=("critical", "error", "warning", "info", "debug"),
        help="Uvicorn log level (default 'info').",
    )
    return parser


def parse_server_args(
    argv: Optional[Sequence[str]] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> ServerConfig:
    """Parse CLI arguments + environment overrides into a validated `ServerConfig`."""
    parser = build_arg_parser(environ=environ)
    ns = parser.parse_args(list(argv) if argv is not None else None)
    if ns.port < 0 or ns.port > 65535:
        raise ValueError(f"--port must be in [0, 65535], got {ns.port}")
    if ns.max_context <= 0:
        raise ValueError(f"--max-context must be positive, got {ns.max_context}")
    if ns.advertised_context < 0:
        raise ValueError(f"--advertised-context must be >= 0, got {ns.advertised_context}")
    resolved_advertised = resolve_advertised_context(
        int(ns.max_context),
        int(ns.advertised_context) if int(ns.advertised_context) > 0 else None,
    )
    if ns.max_batch_size <= 0:
        raise ValueError(f"--max-batch-size must be positive, got {ns.max_batch_size}")
    if ns.draft_depth < 0 or ns.draft_depth > 15:
        raise ValueError(f"--draft-depth must be in [0, 15], got {ns.draft_depth}")
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    env_map = os.environ if environ is None else environ
    kv_mode_explicit = bool(env_map.get("TORAD_TPU_KV_MODE")) or any(
        a == "--kv-mode" or a.startswith("--kv-mode=") for a in raw_argv
    )
    eff_kv_arg = (
        "auto"
        if (not kv_mode_explicit and _is_mixed_w3w4_model_source(ns.model))
        else ns.kv_mode
    )
    resolved_kv_mode = resolve_kv_mode(
        eff_kv_arg,
        max_batch_size=int(ns.max_batch_size),
        max_context=int(ns.max_context),
        model=ns.model,
    )

    if int(ns.quest_min_context_tokens) < 0:
        raise ValueError(
            f"--quest-min-context-tokens must be >= 0, got {ns.quest_min_context_tokens}"
        )

    idle_ttl = float(ns.idle_offload_ttl_s)
    if not math.isfinite(idle_ttl):
        raise ValueError(
            f"--idle-offload-ttl-seconds must be finite, got {ns.idle_offload_ttl_s!r}"
        )
    host_kv_gb = float(ns.host_kv_gb)
    if not math.isfinite(host_kv_gb) or host_kv_gb < 0.0:
        raise ValueError(
            f"--host-kv-gb must be a finite number >= 0, got {ns.host_kv_gb!r}"
        )
    kv_disk_gb = float(ns.kv_disk_gb)
    if not math.isfinite(kv_disk_gb) or kv_disk_gb <= 0.0:
        raise ValueError(
            f"--kv-disk-gb must be a finite positive number, got {ns.kv_disk_gb!r}"
        )

    return ServerConfig(
        host=str(ns.host),
        port=int(ns.port),
        model=ns.model,
        tokenizer=ns.tokenizer,
        dspark=ns.dspark,
        draft_depth=int(ns.draft_depth),
        kv_mode=resolved_kv_mode,
        max_context=int(ns.max_context),
        advertised_context=resolved_advertised,
        max_batch_size=int(ns.max_batch_size),
        global_kv_pages=int(ns.global_kv_pages),
        system_prefix_file=ns.system_prefix_file,
        api_key=ns.api_key if ns.api_key else None,
        model_id=str(ns.model_id),
        log_level=str(ns.log_level),
        idle_offload_ttl_s=idle_ttl,
        host_kv_gb=host_kv_gb,
        kv_disk_cache_dir=ns.kv_disk_cache_dir if ns.kv_disk_cache_dir else None,
        kv_disk_gb=max(0.1, kv_disk_gb),
        quest_topk_pages=max(0, int(ns.quest_topk_pages)),
        export_checkpoint=ns.export_checkpoint if ns.export_checkpoint else None,
        mmproj=ns.mmproj if ns.mmproj else None,
        disable_mmproj=bool(ns.disable_mmproj),
        batch_draft_depths=ns.batch_draft_depths if ns.batch_draft_depths else None,
        compact_snapshots=bool(ns.compact_snapshots),
        hicache_write_through=bool(ns.hicache_write_through),
        quest_min_context_tokens=int(ns.quest_min_context_tokens),
    )


def _resolve_multiprocessing_python(
    *,
    environ: Optional[Mapping[str, str]] = None,
    sys_executable: Optional[str] = None,
    is_frozen: Optional[bool] = None,
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Optional[str]:
    """Resolve a real Python interpreter for `multiprocessing.set_executable`.

    When launched via our standalone embedded ELF (`torad-tpu-serve`), `sys.executable`
    points to the ELF binary rather than Python, causing `multiprocessing.resource_tracker`
    to re-exec `torad-tpu-serve -B -I -c ...`. Checks `$VIRTUAL_ENV/bin/python3` (and
    `python`), then `sys.prefix` / `shutil.which("python3")` when frozen, or preserves
    `sys.executable` when already running under a real Python interpreter.
    """
    from pathlib import Path
    import sys

    env = os.environ if environ is None else environ
    exe = sys.executable if sys_executable is None else str(sys_executable)
    exe_name = Path(exe).name.lower() if exe else ""
    frozen = (
        bool(is_frozen)
        if is_frozen is not None
        else (bool(getattr(sys, "frozen", False)) or not exe_name.startswith(("python", "pypy")))
    )
    which = shutil.which if which_fn is None else which_fn

    venv_dir = (env.get("VIRTUAL_ENV") or "").strip()
    if venv_dir:
        for cand_name in ("python3", "python"):
            venv_py = Path(venv_dir) / "bin" / cand_name
            if venv_py.is_file():
                return str(venv_py)

    if not frozen and exe:
        return exe

    if sys_executable is None:
        for prefix_attr in ("prefix", "base_prefix"):
            pref = getattr(sys, prefix_attr, None)
            if pref:
                for cand_name in ("python3", "python"):
                    pref_py = Path(pref) / "bin" / cand_name
                    if pref_py.is_file():
                        return str(pref_py)

    for cand_name in ("python3", "python"):
        found = which(cand_name)
        if found:
            try:
                if exe and Path(found).resolve() == Path(exe).resolve():
                    continue
            except OSError:
                pass
            return str(found)

    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI & native ELF launcher entrypoint for `torad-tpu-serve`."""
    import multiprocessing
    import sys

    # When launched via our embedded ELF binary (`torad-tpu-serve`), `sys.executable` points to
    # the ELF binary rather than `python`, causing `multiprocessing.resource_tracker` to re-exec
    # `torad-tpu-serve -B -I -c ...`. Resolve a real Python interpreter even when VIRTUAL_ENV is unset.
    mp_py = _resolve_multiprocessing_python()
    if mp_py and mp_py != sys.executable:
        multiprocessing.set_executable(mp_py)

    eff_argv = list(sys.argv[1:]) if argv is None else list(argv)
    from models.inkling2_small.serving.fleet_ops_cli import (
        is_ops_subcommand,
        run_fleet_ops_command,
    )

    if is_ops_subcommand(eff_argv):
        return run_fleet_ops_command(eff_argv)

    from models.inkling2_small.serving.prefill_ici import ensure_v5p_libtpu_flags

    ensure_v5p_libtpu_flags()
    config = parse_server_args(argv)
    if not config.model:
        raise ValueError("--model (or TORAD_TPU_MODEL) is required to start torad-tpu-serve.")

    os.environ["TORAD_TPU_COMPACT_SNAPSHOTS"] = "1" if config.compact_snapshots else "0"
    os.environ["TORAD_TPU_HICACHE_WRITE_THROUGH"] = "1" if config.hicache_write_through else "0"
    os.environ["TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS"] = str(config.quest_min_context_tokens)

    import inspect
    from models.inkling2_small.serving.http_app import run_v3_gguf_server

    extra_kw = {}
    sig_params = inspect.signature(run_v3_gguf_server).parameters
    if "mmproj_source" in sig_params:
        extra_kw["mmproj_source"] = config.mmproj
    if "disable_mmproj" in sig_params:
        extra_kw["disable_mmproj"] = config.disable_mmproj
    if "batch_draft_depths" in sig_params:
        extra_kw["batch_draft_depths"] = config.batch_draft_depths
    if "compact_snapshots" in sig_params:
        extra_kw["compact_snapshots"] = config.compact_snapshots
    if "hicache_write_through" in sig_params:
        extra_kw["hicache_write_through"] = config.hicache_write_through
    if "quest_min_context_tokens" in sig_params:
        extra_kw["quest_min_context_tokens"] = config.quest_min_context_tokens

    eff_host_kv_gb = clamp_host_kv_gb_to_available_ram(config.host_kv_gb)

    return run_v3_gguf_server(
        model_source=config.model,
        tokenizer_source=config.tokenizer,
        dspark_source=config.dspark,
        host=config.host,
        port=config.port,
        model_id=config.model_id,
        max_context=config.max_context,
        advertised_context=config.advertised_context,
        max_batch_size=config.max_batch_size,
        global_kv_pages=config.global_kv_pages,
        kv_mode=config.kv_mode,
        api_key=config.api_key,
        log_level=config.log_level,
        draft_depth=config.draft_depth,
        idle_offload_ttl_s=config.idle_offload_ttl_s,
        host_kv_gb=eff_host_kv_gb,
        kv_disk_cache_dir=config.kv_disk_cache_dir,
        kv_disk_gb=config.kv_disk_gb,
        system_prefix_file=config.system_prefix_file,
        quest_topk_pages=config.quest_topk_pages,
        export_checkpoint=config.export_checkpoint,
        **extra_kw,
    )


__all__ = [
    "DEFAULT_ADVERTISED_CONTEXT",
    "DEFAULT_COMPACT_SNAPSHOTS",
    "DEFAULT_DRAFT_DEPTH",
    "DEFAULT_GLOBAL_KV_PAGES",
    "DEFAULT_HICACHE_WRITE_THROUGH",
    "DEFAULT_HOST",
    "DEFAULT_HOST_KV_GB",
    "DEFAULT_IDLE_OFFLOAD_TTL_S",
    "DEFAULT_MAX_BATCH_SIZE",
    "DEFAULT_MAX_CONTEXT",
    "DEFAULT_MODEL_ID",
    "DEFAULT_PORT",
    "DEFAULT_QUEST_MIN_CONTEXT_TOKENS",
    "KV_MODES",
    "KV_MODE_CLI_CHOICES",
    "ServerConfig",
    "build_arg_parser",
    "clamp_host_kv_gb_to_available_ram",
    "main",
    "parse_server_args",
    "resolve_kv_mode",
]


if __name__ == "__main__":
    raise SystemExit(main())
