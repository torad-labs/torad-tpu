# cython: annotation_typing=False
"""Cold-prefill limits resolved before the scheduler starts serving requests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from torad_tpu.config.environment import env_float, env_int, env_text

DEFAULT_MAX_PREFILL_TIME_SHARE = 0.25
DEFAULT_BACKLOG_PREFILL_TIME_SHARE = 0.45
DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS = 2


@dataclass(frozen=True, slots=True)
class PrefillLimits:
    backlog_share: float
    heavy_cap: int
    fixed_cap: bool

    @classmethod
    def resolve(
        cls, env: Mapping[str, str], *, backlog_share: float | None, heavy_cap: int | None,
    ) -> PrefillLimits:
        # Legacy environment overrides are best-effort; explicit constructor values are strict.
        if backlog_share is None:
            try:
                share = env_float(env, "TORAD_TPU_BACKLOG_PREFILL_SHARE", DEFAULT_BACKLOG_PREFILL_TIME_SHARE)
            except ValueError:
                share = DEFAULT_BACKLOG_PREFILL_TIME_SHARE
            backlog_share = share if 0.05 < share < 0.95 else DEFAULT_BACKLOG_PREFILL_TIME_SHARE
        else:
            backlog_share = float(backlog_share)
            if not 0 < backlog_share < 1:
                raise ValueError(f"backlog_prefill_time_share must be in (0, 1), got {backlog_share}")

        name = "TORAD_TPU_MAX_CONCURRENT_HEAVY_PREFILLS"
        fixed = heavy_cap is not None or env_text(env, name) is not None
        if heavy_cap is None:
            try:
                heavy_cap = env_int(env, name, DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS)
            except ValueError:
                heavy_cap = DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS
        return cls(backlog_share, max(1, int(heavy_cap)), fixed)
