# cython: annotation_typing=False
"""HTTP service settings, resolved once where the app is built. No JAX imports.

Precedence is explicit argument, then environment, then the default defined here. Credentials
never appear in a repr.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from torad_tpu.config.environment import (
    env_flag,
    env_float,
    env_int,
    env_secret,
    env_text,
)

DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024
DEFAULT_SSE_HEARTBEAT_S = 5.0
DEFAULT_BATCH_POLL_INTERVAL_S = 0.15
DEFAULT_AUTOPIN_MIN_TOKENS = 512
DEFAULT_AUTOPIN_MIN_OCCURRENCES = 3
DEFAULT_AUTOPIN_MAX_PINS = 8
DEFAULT_REPLICA_ID = "replica-0"


@dataclass(frozen=True, repr=False)
class HttpEnvironment:
    """Lazy `TORAD_TPU_*` reads: a setting is parsed only when it is asked for."""

    env: Mapping[str, str]

    @property
    def max_body_bytes(self) -> int:
        try:
            return max(1, env_int(self.env, "TORAD_TPU_MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES))
        except ValueError:
            return DEFAULT_MAX_BODY_BYTES

    @property
    def request_log_enabled(self) -> bool:
        return self.env.get("TORAD_TPU_REQUEST_LOG", "1").strip().lower() not in ("0", "false", "off", "no")

    @property
    def sse_heartbeat_s(self) -> float:
        return env_float(self.env, "TORAD_TPU_SSE_HEARTBEAT_S", DEFAULT_SSE_HEARTBEAT_S)

    @property
    def admin_api_key(self) -> str | None:
        return env_secret(self.env, "TORAD_TPU_INTERNAL_ADMIN_KEY")

    @property
    def signing_secret(self) -> str | None:
        return env_secret(self.env, "TORAD_TPU_KV_HANDOFF_SECRET")

    @property
    def batch_spool_dir(self) -> str | None:
        return self.env.get("TORAD_TPU_BATCH_SPOOL_DIR") or None

    @property
    def replica_id(self) -> str | None:
        return env_text(self.env, "TORAD_TPU_REPLICA_ID")

    @property
    def dedup_blocks(self) -> bool:
        return env_flag(self.env, "TORAD_TPU_DEDUP_BLOCKS")

    @property
    def enforce_rate_limits(self) -> bool:
        return env_flag(self.env, "TORAD_TPU_ENFORCE_RATE_LIMITS")

    @property
    def turn_token_cache_max_tokens(self) -> int | None:
        raw = env_text(self.env, "TORAD_TPU_TURN_TOKEN_CACHE_MAX_TOKENS")
        return None if raw is None else env_int(self.env, "TORAD_TPU_TURN_TOKEN_CACHE_MAX_TOKENS", 0)

    @property
    def autopin_min_tokens(self) -> int:
        return env_int(self.env, "TORAD_TPU_AUTOPIN_MIN_TOKENS", DEFAULT_AUTOPIN_MIN_TOKENS)

    @property
    def autopin_min_occurrences(self) -> int:
        return env_int(self.env, "TORAD_TPU_AUTOPIN_MIN_OCCURRENCES", DEFAULT_AUTOPIN_MIN_OCCURRENCES)

    @property
    def autopin_max_pins(self) -> int:
        return env_int(self.env, "TORAD_TPU_AUTOPIN_MAX_PINS", DEFAULT_AUTOPIN_MAX_PINS)


@dataclass(frozen=True)
class HttpSettings:
    """Every setting the HTTP app reads, fixed for the life of the app."""

    api_key: str | None = field(default=None, repr=False)
    admin_api_key: str | None = field(default=None, repr=False)
    # Shared by KV handoff, warm-state bundles and the thinking signature codec.
    signing_secret: str | None = field(default=None, repr=False)
    sse_heartbeat_s: float = DEFAULT_SSE_HEARTBEAT_S
    batch_poll_interval_s: float = DEFAULT_BATCH_POLL_INTERVAL_S
    batch_spool_dir: str | None = None
    replica_id: str = DEFAULT_REPLICA_ID
    dedup_blocks: bool = False
    enforce_rate_limits: bool = False
    # `None` keeps the transcript cache's own limit.
    turn_token_cache_max_tokens: int | None = None
    autopin_min_tokens: int = DEFAULT_AUTOPIN_MIN_TOKENS
    autopin_min_occurrences: int = DEFAULT_AUTOPIN_MIN_OCCURRENCES
    autopin_max_pins: int = DEFAULT_AUTOPIN_MAX_PINS
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    request_log_enabled: bool = True
    min_message_input_tokens: int = 0

    @property
    def handoff_key(self) -> bytes | None:
        return self.signing_secret.encode("utf-8") if self.signing_secret else None

    def __post_init__(self) -> None:
        if self.min_message_input_tokens < 0:
            raise ValueError("TORAD_TPU_MIN_MESSAGE_INPUT_TOKENS must be nonnegative")
        if self.min_message_input_tokens and not self.api_key:
            raise ValueError("Isolated Messages serving requires an API key")
        if not 0 < self.batch_poll_interval_s < float("inf"):
            raise ValueError("batch_poll_interval_s must be finite and positive")
        if not 0 < self.sse_heartbeat_s < float("inf"):
            raise ValueError("sse_heartbeat_s must be finite and positive")


def resolve_http_settings(
    env: Mapping[str, str],
    *,
    model_id: str,
    api_key: str | None = None,
    admin_api_key: str | None = None,
    batch_poll_interval_s: float = DEFAULT_BATCH_POLL_INTERVAL_S,
    sse_heartbeat_s: float | None = None,
) -> HttpSettings:
    """Apply argument-over-environment precedence. Only settings that need `env` read it."""
    http = HttpEnvironment(env)
    if api_key is None:
        api_key = env_secret(env, "TORAD_TPU_API_KEY")
    if admin_api_key is None:
        admin_api_key = http.admin_api_key
    if admin_api_key == api_key:
        # Identical credentials cannot authorize separate trust levels.
        admin_api_key = None
    cache_limit = http.turn_token_cache_max_tokens
    return HttpSettings(
        api_key=api_key,
        admin_api_key=admin_api_key,
        signing_secret=http.signing_secret or api_key or None,
        sse_heartbeat_s=http.sse_heartbeat_s if sse_heartbeat_s is None else float(sse_heartbeat_s),
        batch_poll_interval_s=batch_poll_interval_s,
        batch_spool_dir=http.batch_spool_dir,
        replica_id=http.replica_id or model_id or DEFAULT_REPLICA_ID,
        dedup_blocks=http.dedup_blocks,
        enforce_rate_limits=http.enforce_rate_limits,
        turn_token_cache_max_tokens=None if cache_limit is None else max(1, cache_limit),
        autopin_min_tokens=http.autopin_min_tokens,
        autopin_min_occurrences=http.autopin_min_occurrences,
        autopin_max_pins=http.autopin_max_pins,
        max_body_bytes=http.max_body_bytes,
        min_message_input_tokens=env_int(env, "TORAD_TPU_MIN_MESSAGE_INPUT_TOKENS", 0),
        request_log_enabled=http.request_log_enabled,
    )
