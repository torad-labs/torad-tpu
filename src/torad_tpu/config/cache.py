# cython: annotation_typing=False
"""KV format selection, page defaults and host memory budgets."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import sys
from typing import Mapping, Optional, Tuple
from torad_tpu.config.engine import DEFAULT_MAX_BATCH_SIZE, DEFAULT_MAX_CONTEXT
from torad_tpu.config.environment import env_int


KV_MODE_INT8 = "int8"
KV_MODE_INT4 = "int4"
KV_MODE_HYBRID_INT4 = "hybrid_int4"
KV_MODE_K8V4_FOR = "k8v4_for"
KV_MODES = (KV_MODE_INT8, KV_MODE_INT4, KV_MODE_HYBRID_INT4, KV_MODE_K8V4_FOR)
KV_MODE_CLI_CHOICES: Tuple[str, ...] = (*KV_MODES, "auto")
DEFAULT_GLOBAL_KV_PAGES = 1280
DEFAULT_IDLE_OFFLOAD_TTL_S = 1800.0  # 30 minutes
DEFAULT_HOST_KV_GB = 224.0
DEFAULT_KV_DISK_GB = 256.0
DEFAULT_COMPACT_SNAPSHOTS = True
DEFAULT_HICACHE_WRITE_THROUGH = True
DEFAULT_QUEST_MIN_CONTEXT_TOKENS = 65_536
DEFAULT_HOST_RAM_RESERVE_GIB = 48.0
_MIN_CLAMPED_HOST_KV_GB = 8.0
_MIN_HOST_RAM_FOR_AUTO_CLAMP_GIB = 64.0
AUTO_KV_MIN_BATCH = 12
AUTO_KV_MIN_CONTEXT = 131_072


@dataclass(frozen=True, repr=False)
class CacheEnvironment:
    """Lazy cache defaults shared by direct engines and launchers."""

    env: Mapping[str, str]

    @property
    def quest_min_context_tokens(self) -> int:
        return env_int(self.env, "TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS", DEFAULT_QUEST_MIN_CONTEXT_TOKENS)

    @property
    def compact_snapshots(self) -> bool:
        return self.boolean("TORAD_TPU_COMPACT_SNAPSHOTS", DEFAULT_COMPACT_SNAPSHOTS)

    @property
    def hicache_write_through(self) -> bool:
        return self.boolean("TORAD_TPU_HICACHE_WRITE_THROUGH", DEFAULT_HICACHE_WRITE_THROUGH)

    def _mirror_limit(self, name: str, default: int) -> int:
        # These tuning knobs historically ignore malformed overrides.
        try:
            return max(0, env_int(self.env, name, default))
        except ValueError:
            return default

    @property
    def mirror_queue_depth(self) -> int:
        return max(1, self._mirror_limit("TORAD_TPU_HICACHE_WRITE_THROUGH_QUEUE_DEPTH", 32))

    @property
    def mirror_pages_per_close(self) -> int:
        """Zero leaves the device copy in place until eviction rather than delaying decode."""
        return self._mirror_limit("TORAD_TPU_MAX_MIRROR_PAGES_PER_CLOSE", 0)

    @property
    def mirror_pages_per_evict(self) -> int:
        return self._mirror_limit("TORAD_TPU_MAX_MIRROR_PAGES_PER_EVICT", 64)

    def boolean(self, name: str, default: bool) -> bool:
        raw = self.env.get(name)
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



MINI_KV_MODES: tuple[str, ...] = ("int8", "bf16")
_CACHE_CONFIG_LOGGER = logging.getLogger(__name__)


def is_mini_model_source(model_source: str | None) -> bool:
    """Detect whether `--model` points at an Inkling 2 Mini checkpoint (no JAX import)."""
    if not model_source:
        return False
    raw = str(model_source).strip()
    if not raw:
        return False
    low = raw.lower().rstrip("/")
    if low.endswith(".gguf"):
        return False

    if not low.startswith(("http://", "https://", "gs://", "s3://")):
        p = Path(raw).expanduser()
        cfg_candidates: list[Path] = []
        if p.is_dir():
            cfg_candidates.append(p / "config.json")
        elif p.is_file():
            if p.name == "config.json":
                cfg_candidates.append(p)
            elif p.suffix.lower() == ".safetensors":
                cfg_candidates.append(p.parent / "config.json")
        for cfg_path in cfg_candidates:
            if cfg_path.is_file():
                try:
                    doc = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(doc, Mapping):
                        tc = doc.get("text_config")
                        if isinstance(tc, Mapping) and tc.get("model_type") == "inkling2_loop_text":
                            return True
                        return doc.get("model_type") == "inkling2_loop_text"
                except (OSError, ValueError, TypeError):
                    _CACHE_CONFIG_LOGGER.debug("Ignoring unreadable config.json at %s", cfg_path)

    path_no_q = low.split("?", 1)[0].split("@", 1)[0]
    return any(tok in path_no_q for tok in ("inkling-2-mini", "inkling2-mini", "inkling2_mini"))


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

    if is_mini_model_source(model):
        if norm is None or norm == "auto":
            return "int8"
        if norm in MINI_KV_MODES:
            return norm
        raise ValueError(
            f"Unsupported --kv-mode={raw_mode!r} for Inkling 2 Mini; "
            f"supported modes are {MINI_KV_MODES} (or 'auto')."
        )
    if norm in KV_MODES:
        return norm
    if norm is None or norm == "auto":
        if max_batch_size < AUTO_KV_MIN_BATCH or max_context < AUTO_KV_MIN_CONTEXT:
            return "int8"
        if _is_mixed_w3w4_model_source(model):
            return "k8v4_for"
        return "hybrid_int4" if norm == "auto" else "int8"
    raise ValueError(
        f"Unsupported --kv-mode={raw_mode!r}; supported modes are {KV_MODES} (or 'auto')."
    )
