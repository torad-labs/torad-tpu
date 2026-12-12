# cython: annotation_typing=False
"""Server settings shared by the CLI and programmatic launcher. No JAX imports."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Optional

from torad_tpu.config.cache import (
    DEFAULT_COMPACT_SNAPSHOTS,
    DEFAULT_HICACHE_WRITE_THROUGH,
    DEFAULT_HOST_KV_GB,
    DEFAULT_IDLE_OFFLOAD_TTL_S,
    DEFAULT_KV_DISK_GB,
    DEFAULT_QUEST_MIN_CONTEXT_TOKENS,
    resolve_kv_mode,
)
from torad_tpu.config.context import resolve_advertised_context
from torad_tpu.config.engine import EngineConfig

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8090
DEFAULT_MODEL_ID = "inkling-2-small"
DEFAULT_COMPILE_CACHE_DIR = "~/.cache/torad-tpu-jax-cache"


@dataclass(frozen=True)
class ServerConfig(EngineConfig):
    """Resolved CLI + environment configuration for `torad-tpu-serve`."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    model: Optional[str] = None
    tokenizer: Optional[str] = None
    dspark: Optional[str] = None
    kv_mode: str | None = None
    advertised_context: int = 0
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
    compact_snapshots: bool = DEFAULT_COMPACT_SNAPSHOTS
    hicache_write_through: bool = DEFAULT_HICACHE_WRITE_THROUGH
    quest_min_context_tokens: int = DEFAULT_QUEST_MIN_CONTEXT_TOKENS
    compile_cache_dir: str = DEFAULT_COMPILE_CACHE_DIR
    verify_export: bool = False
    sharded_checkpoint: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.advertised_context < 0:
            raise ValueError(f"--advertised-context must be >= 0, got {self.advertised_context}")
        if self.global_kv_pages < 0:
            raise ValueError(f"--global-kv-pages must be >= 0, got {self.global_kv_pages}")
        object.__setattr__(self, "advertised_context",
                           resolve_advertised_context(self.max_context, self.advertised_context))
        object.__setattr__(self, "kv_mode", resolve_kv_mode(
            self.kv_mode, max_batch_size=self.max_batch_size, max_context=self.max_context, model=self.model,
        ))
        if not 0 <= self.port <= 65535:
            raise ValueError(f"--port must be in [0, 65535], got {self.port}")
        if self.quest_min_context_tokens < 0:
            raise ValueError(f"--quest-min-context-tokens must be >= 0, got {self.quest_min_context_tokens}")
        if not math.isfinite(self.idle_offload_ttl_s):
            raise ValueError(f"--idle-offload-ttl-seconds must be finite, got {self.idle_offload_ttl_s!r}")
        if not math.isfinite(self.host_kv_gb) or self.host_kv_gb < 0:
            raise ValueError(f"--host-kv-gb must be a finite number >= 0, got {self.host_kv_gb!r}")
        if not math.isfinite(self.kv_disk_gb) or self.kv_disk_gb <= 0:
            raise ValueError(f"--kv-disk-gb must be a finite positive number, got {self.kv_disk_gb!r}")
        if self.verify_export and not self.export_checkpoint:
            raise ValueError("--verify-export requires --export-checkpoint")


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
