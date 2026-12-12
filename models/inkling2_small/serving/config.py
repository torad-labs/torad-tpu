# cython: annotation_typing=False
"""Server settings shared by the CLI and programmatic launcher. No JAX imports."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Mapping, Optional, Tuple

from models.inkling2_small.serving.compaction_guard import (
    DEFAULT_ADVERTISED_CONTEXT,
    DEFAULT_PHYSICAL_MAX_CONTEXT,
)

KV_MODES: Tuple[str, ...] = ("int8", "int4", "hybrid_int4", "k8v4_for")
KV_MODE_CLI_CHOICES: Tuple[str, ...] = (*KV_MODES, "auto")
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


DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 1.0
DEFAULT_COMPILE_CACHE_DIR = "~/.cache/torad-tpu-jax-cache"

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
    global_kv_pages: int = 0  # Zero requests automatic sizing; every positive count is explicit.
    system_prefix_file: Optional[str] = None
    api_key: Optional[str] = field(default=None, repr=False)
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
    batch_draft_depths: Mapping[int, int] | None = None
    compact_snapshots: bool = DEFAULT_COMPACT_SNAPSHOTS
    hicache_write_through: bool = DEFAULT_HICACHE_WRITE_THROUGH
    quest_min_context_tokens: int = DEFAULT_QUEST_MIN_CONTEXT_TOKENS
    default_temperature: float = DEFAULT_TEMPERATURE
    default_top_p: float = DEFAULT_TOP_P
    compile_cache_dir: str = DEFAULT_COMPILE_CACHE_DIR
    verify_export: bool = False
    sharded_checkpoint: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.port <= 65535:
            raise ValueError(f"--port must be in [0, 65535], got {self.port}")
        if self.max_context <= 0:
            raise ValueError(f"--max-context must be positive, got {self.max_context}")
        if self.max_batch_size <= 0:
            raise ValueError(f"--max-batch-size must be positive, got {self.max_batch_size}")
        if not 0 <= self.draft_depth <= 15:
            raise ValueError(f"--draft-depth must be in [0, 15], got {self.draft_depth}")
        if self.quest_min_context_tokens < 0:
            raise ValueError(f"--quest-min-context-tokens must be >= 0, got {self.quest_min_context_tokens}")
        if not math.isfinite(self.idle_offload_ttl_s):
            raise ValueError(f"--idle-offload-ttl-seconds must be finite, got {self.idle_offload_ttl_s!r}")
        if not math.isfinite(self.host_kv_gb) or self.host_kv_gb < 0:
            raise ValueError(f"--host-kv-gb must be a finite number >= 0, got {self.host_kv_gb!r}")
        if not math.isfinite(self.kv_disk_gb) or self.kv_disk_gb <= 0:
            raise ValueError(f"--kv-disk-gb must be a finite positive number, got {self.kv_disk_gb!r}")
        if not math.isfinite(self.default_temperature) or self.default_temperature < 0:
            raise ValueError("--default-temperature must be finite and non-negative")
        if not 0 < self.default_top_p <= 1:
            raise ValueError("--default-top-p must be in (0, 1]")
        if self.verify_export and not self.export_checkpoint:
            raise ValueError("--verify-export requires --export-checkpoint")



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
    raw_mode: str | None,
    *,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    max_context: int = DEFAULT_MAX_CONTEXT,
    model: Optional[str] = None,
) -> str:
    """Validate and resolve `--kv-mode` (`int8`, `int4`, `hybrid_int4`, `k8v4_for`, or `auto`).

    When `'auto'` is passed:
      - Selects `'k8v4_for'` for Mixed W3/W4 (`odd4`) long-context serving.
      - Selects `'hybrid_int4'` for GGUF / W4 high-concurrency long-context serving
        (`max_batch_size >= 12` and `max_context >= 131,072`).
      - Selects `'int8'` otherwise.
    """
    norm = raw_mode.strip().lower() if raw_mode is not None else None
    if norm in KV_MODES:
        return norm
    if norm is None or norm == "auto":
        if max_batch_size < _AUTO_HYBRID_MIN_BATCH or max_context < _AUTO_HYBRID_MIN_CONTEXT:
            return "int8"
        if _is_mixed_w3w4_model_source(model):
            return "k8v4_for"
        return "hybrid_int4" if norm == "auto" else "int8"
    raise ValueError(
        f"Unsupported --kv-mode={raw_mode!r}; supported modes are {KV_MODES} (or 'auto')."
    )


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
