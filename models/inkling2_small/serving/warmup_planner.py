"""Executable shapes to compile before and after the serving readiness gate."""

from __future__ import annotations

from dataclasses import dataclass

from models.inkling2_small.serving.batched_prefill_driver import (
    COALESCED_BATCH_SIZE,
    COALESCED_Q_BUCKETS,
)
from models.inkling2_small.serving.prefill_ici import PADDED_PREFILL_BUCKETS


WARMUP_DECODE_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32)
_ESSENTIAL_PREFILL = (2048,)
_PREFILL_WITHOUT_LOGITS = (512, 1024, 2048)
ESSENTIAL_DECODE_BUCKETS = (1, 8)
_SECONDARY_PREFILL_PRIORITY = (1024, 512, 256, 64, 16)
_SECONDARY_DECODE_PRIORITY = (4, 12, 2, 16, 24, 32)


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
    eligible_prefill = [
        q for q in dict.fromkeys(prefill_chunks)
        if max_context is None or q <= max_context
    ]
    essential_prefill_qs = {q for q in eligible_prefill if q in _ESSENTIAL_PREFILL}
    if not essential_prefill_qs and eligible_prefill:
        essential_prefill_qs = {max(eligible_prefill)}

    essential_prefill: list[PrefillShape] = []
    secondary_prefill_qs: list[int] = []
    for q in eligible_prefill:
        if q in essential_prefill_qs:
            essential_prefill.append(PrefillShape(1, q, "last"))
            if q in _PREFILL_WITHOUT_LOGITS:
                essential_prefill.append(PrefillShape(1, q, "none"))
        else:
            secondary_prefill_qs.append(q)

    priority_prefill = {q: idx for idx, q in enumerate(_SECONDARY_PREFILL_PRIORITY)}
    secondary_prefill_qs.sort(key=lambda q: (priority_prefill.get(q, len(priority_prefill)), q))
    secondary_prefill: list[PrefillShape] = []
    for q in secondary_prefill_qs:
        secondary_prefill.append(PrefillShape(1, q, "last"))
        if q in _PREFILL_WITHOUT_LOGITS:
            secondary_prefill.append(PrefillShape(1, q, "none"))

    warm_coalesced = include_shared_prefix if include_batched_prefill is None else include_batched_prefill
    if warm_coalesced and (max_slots is None or max_slots >= COALESCED_BATCH_SIZE):
        secondary_prefill.extend(
            PrefillShape(COALESCED_BATCH_SIZE, q, "last")
            for q in COALESCED_Q_BUCKETS
            if max_context is None or q <= max_context
        )

    eligible_decode = [
        b for b in dict.fromkeys(decode_batches)
        if max_slots is None or b <= max_slots
    ]
    essential_decode_set = set(essential_decode_batches)
    priority_decode = {b: idx for idx, b in enumerate(_SECONDARY_DECODE_PRIORITY)}

    essential_decode: list[DecodeShape] = []
    secondary_decode_primary: list[DecodeShape] = []
    secondary_decode_top_p: list[DecodeShape] = []
    secondary_decode_shared: list[DecodeShape] = []
    secondary_decode_tail: list[DecodeShape] = []

    for b in eligible_decode:
        if include_stochastic:
            if b in essential_decode_set:
                essential_decode.append(DecodeShape(b, "full_vocab"))
            else:
                secondary_decode_primary.append(DecodeShape(b, "full_vocab"))
            if b == 1:
                secondary_decode_primary.append(DecodeShape(b, "full_vocab", plain=True))
            if include_shared_prefix and b >= 2:
                secondary_decode_shared.append(DecodeShape(b, "full_vocab", shared_prefix=True))
        if include_top_p and (b in essential_decode_set or b == 1 or b == 4 or b >= 8):
            if not include_stochastic and b in essential_decode_set:
                essential_decode.append(DecodeShape(b, "top_p"))
            else:
                secondary_decode_top_p.append(DecodeShape(b, "top_p"))
        if include_greedy and b == 1:
            secondary_decode_tail.append(DecodeShape(b, "greedy"))

    secondary_decode_primary.sort(
        key=lambda s: (0 if s.plain else 1, priority_decode.get(s.batch_size, len(priority_decode)), s.batch_size)
    )
    secondary_decode_top_p.sort(
        key=lambda s: (0 if s.batch_size in essential_decode_set else 1, priority_decode.get(s.batch_size, len(priority_decode)), s.batch_size)
    )
    secondary_decode = (
        secondary_decode_top_p[:1]
        + secondary_decode_primary
        + secondary_decode_top_p[1:]
        + secondary_decode_shared
        + secondary_decode_tail
    )

    return TieredWarmupPlan(
        essential=WarmupTier(tuple(essential_prefill), tuple(essential_decode), slot_page_helpers=True),
        secondary=WarmupTier(tuple(secondary_prefill), tuple(secondary_decode)),
    )
