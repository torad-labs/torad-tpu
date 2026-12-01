"""Executable shapes to compile before and after the serving readiness gate."""

from __future__ import annotations

from dataclasses import dataclass

from models.inkling2_small.serving.batched_prefill_driver import (
    COALESCED_BATCH_SIZE,
    COALESCED_Q_BUCKETS,
)
from models.inkling2_small.serving.prefill_ici import PADDED_PREFILL_BUCKETS


WARMUP_DECODE_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32)
_ESSENTIAL_PREFILL = (256, 512, 2048)
_PREFILL_WITHOUT_LOGITS = (512, 2048)
ESSENTIAL_DECODE_BUCKETS = (1, 4, 8, 12)


@dataclass(frozen=True)
class PrefillShape:
    batch_size: int
    q_len: int
    logits_mode: str


@dataclass(frozen=True)
class DecodeShape:
    batch_size: int
    stochastic_mode: str
    shared_prefix: bool = False
    plain: bool = False


@dataclass(frozen=True)
class WarmupTier:
    prefill: tuple[PrefillShape, ...]
    decode: tuple[DecodeShape, ...]
    slot_page_helpers: bool = False


@dataclass(frozen=True)
class TieredWarmupPlan:
    essential: WarmupTier
    secondary: WarmupTier

    def select(self, tier: str) -> WarmupTier:
        if tier == "essential":
            return self.essential
        if tier == "secondary":
            return self.secondary
        if tier == "all":
            return WarmupTier(
                self.essential.prefill + self.secondary.prefill,
                self.essential.decode + self.secondary.decode,
                slot_page_helpers=True,
            )
        raise ValueError(f"Unknown warmup tier {tier!r}; expected essential, secondary, or all")


def build_tiered_warmup_plan(
    *,
    prefill_chunks: tuple[int, ...] = PADDED_PREFILL_BUCKETS,
    decode_batches: tuple[int, ...] = WARMUP_DECODE_BUCKETS,
    essential_decode_batches: tuple[int, ...] = ESSENTIAL_DECODE_BUCKETS,
    max_context: int | None = None,
    max_slots: int | None = None,
    include_stochastic: bool = True,
    include_top_p: bool = True,
    include_greedy: bool = True,
    include_shared_prefix: bool = True,
    include_batched_prefill: bool | None = None,
) -> TieredWarmupPlan:
    """Restrict warmup by engine capacity and enabled paths; other shapes stay lazy."""
    essential_prefill: list[PrefillShape] = []
    secondary_prefill: list[PrefillShape] = []
    for q in dict.fromkeys(prefill_chunks):
        if max_context is not None and q > max_context:
            continue
        shapes = essential_prefill if q in _ESSENTIAL_PREFILL else secondary_prefill
        shapes.append(PrefillShape(1, q, "last"))
        if q in _PREFILL_WITHOUT_LOGITS:
            shapes.append(PrefillShape(1, q, "none"))

    warm_coalesced = include_shared_prefix if include_batched_prefill is None else include_batched_prefill
    if warm_coalesced and (max_slots is None or max_slots >= COALESCED_BATCH_SIZE):
        secondary_prefill.extend(
            PrefillShape(COALESCED_BATCH_SIZE, q, "last")
            for q in COALESCED_Q_BUCKETS
            if max_context is None or q <= max_context
        )

    essential_decode: list[DecodeShape] = []
    secondary_decode: list[DecodeShape] = []
    for b in dict.fromkeys(decode_batches):
        if max_slots is not None and b > max_slots:
            continue
        if include_stochastic:
            shapes = essential_decode if b in essential_decode_batches else secondary_decode
            shapes.append(DecodeShape(b, "full_vocab"))
            if b == 1:
                shapes.append(DecodeShape(b, "full_vocab", plain=True))
            if include_shared_prefix and b >= 2:
                secondary_decode.append(DecodeShape(b, "full_vocab", shared_prefix=True))
        if include_top_p and (b in essential_decode_batches or b >= 8):
            top_p_shapes = essential_decode if b in essential_decode_batches else secondary_decode
            top_p_shapes.append(DecodeShape(b, "top_p"))
        if include_greedy and b == 1:
            secondary_decode.append(DecodeShape(b, "greedy"))

    return TieredWarmupPlan(
        essential=WarmupTier(tuple(essential_prefill), tuple(essential_decode), slot_page_helpers=True),
        secondary=WarmupTier(tuple(secondary_prefill), tuple(secondary_decode)),
    )
