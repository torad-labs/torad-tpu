# cython: annotation_typing=False
"""Execution limits and sampling defaults."""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Mapping
from torad_tpu.config.context import DEFAULT_PHYSICAL_MAX_CONTEXT
from torad_tpu.config.speculation import DEFAULT_BATCH_DRAFT_DEPTHS, DEFAULT_DRAFT_DEPTH, parse_batch_draft_depths


DEFAULT_MAX_CONTEXT = DEFAULT_PHYSICAL_MAX_CONTEXT  # 432 * 1024 = 442,368 (+32K compaction headroom above 400K)
DEFAULT_MAX_BATCH_SIZE = 32
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 1.0

@dataclass(frozen=True, kw_only=True)
class EngineConfig:
    """Validated execution limits shared by serving and offline launchers."""

    max_context: int = DEFAULT_MAX_CONTEXT
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    draft_depth: int = DEFAULT_DRAFT_DEPTH
    batch_draft_depths: Mapping[int, int] | None = None
    default_temperature: float = DEFAULT_TEMPERATURE
    default_top_p: float = DEFAULT_TOP_P

    def __post_init__(self) -> None:
        if self.max_context <= 0:
            raise ValueError(f"--max-context must be positive, got {self.max_context}")
        if self.max_batch_size <= 0:
            raise ValueError(f"--max-batch-size must be positive, got {self.max_batch_size}")
        if not 0 <= self.draft_depth <= 15:
            raise ValueError(f"--draft-depth must be in [0, 15], got {self.draft_depth}")
        if self.batch_draft_depths is not None:
            depths = parse_batch_draft_depths(self.batch_draft_depths, max_draft_depth=self.draft_depth)
            object.__setattr__(self, "batch_draft_depths", MappingProxyType(depths))
        if not math.isfinite(self.default_temperature) or self.default_temperature < 0:
            raise ValueError("--default-temperature must be finite and non-negative")
        if not 0 < self.default_top_p <= 1:
            raise ValueError("--default-top-p must be in (0, 1]")

    @property
    def effective_draft_depths(self) -> dict[int, int]:
        """An explicit empty table means fixed depth; only omission selects production caps."""
        if self.batch_draft_depths is not None:
            return dict(self.batch_draft_depths)
        return parse_batch_draft_depths(DEFAULT_BATCH_DRAFT_DEPTHS, max_draft_depth=self.draft_depth)
