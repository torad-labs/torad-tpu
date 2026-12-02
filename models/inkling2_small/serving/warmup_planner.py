"""The program shapes live dispatch can reach, and the warmup that compiles them first.

Dispatch in `engine.py` and warmup both derive program keys from the functions here,
so every shape a request can reach is one warmup compiles before traffic. A shape
decided only at a call site is invisible to warmup and compiles on the scheduler
thread while it holds the engine lock, freezing every session. Put a new dispatch
axis here, or better, find a way to run it in a program that already exists.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass

from models.inkling2_small.serving.batched_prefill_driver import (
    COALESCED_BATCH_SIZE,
    COALESCED_Q_BUCKETS,
)
from models.inkling2_small.serving.prefill_ici import PADDED_PREFILL_BUCKETS


DECODE_BATCH_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
# Greedy rows (temperature <= 1e-5) take the target argmax in both programs, so they
# need no program of their own.
SAMPLING_MODES = ("full_vocab", "top_p")
GREEDY_MAX_TEMPERATURE = 1e-5
FULL_VOCAB_MIN_TOP_P = 1.0 - 1e-6
# Every prefill chunk returns its last token's logits, even when the caller discards
# them: one LM-head row is negligible next to the chunk's forward pass, and a
# logits-free variant would double the prefill programs.
PREFILL_LOGITS_MODE = "last"
# Capacity assumed when the engine's slot count is unknown (the engine's default).
DEFAULT_MAX_SLOTS = 32

ESSENTIAL_PREFILL_CHUNKS = (256, 512, 2048)
ESSENTIAL_DECODE_BUCKETS = (1, 4, 8, 12)


def decode_batch_bucket(n_active: int, buckets: Sequence[int] = DECODE_BATCH_BUCKETS) -> int:
    """The padded batch of the decode program that runs `n_active` rows."""
    return next((b for b in buckets if b >= n_active), ((n_active + 7) // 8) * 8)


def decode_sampling_mode(temperatures: Sequence[float], top_ps: Sequence[float]) -> str:
    """`top_p` only when a sampled row truncates its distribution, else `full_vocab`."""
    truncates = any(
        float(t) > GREEDY_MAX_TEMPERATURE and float(tp) < FULL_VOCAB_MIN_TOP_P
        for t, tp in zip(temperatures, top_ps)
    )
    return "top_p" if truncates else "full_vocab"


def uses_shared_prefix_program(batch_size: int) -> bool:
    """Multi-row programs always carry the shared-prefix attention path.

    With no shared pages it adds an empty partial that merges exactly, so one program
    serves batches with and without a shared prefix. One row has nothing to share.
    """
    return batch_size >= 2


def decode_batch_buckets(
    max_slots: int, buckets: Sequence[int] = DECODE_BATCH_BUCKETS
) -> tuple[int, ...]:
    """Every padded batch that some count of 1..`max_slots` active rows dispatches."""
    return tuple(sorted({decode_batch_bucket(n, buckets) for n in range(1, max(1, int(max_slots)) + 1)}))


def prefill_chunk_buckets(
    max_context: int | None, buckets: Sequence[int] = PADDED_PREFILL_BUCKETS
) -> tuple[int, ...]:
    """Every padded chunk width a prompt of at most `max_context` tokens runs.

    A chunk holds at most `min(max_context, max(buckets))` real tokens and pads to the
    smallest bucket that fits them, which can exceed `max_context`.
    """
    ordered = sorted(set(int(b) for b in buckets))
    longest = ordered[-1] if max_context is None else min(ordered[-1], max(1, int(max_context)))
    return tuple(sorted({ordered[bisect_left(ordered, n)] for n in range(1, longest + 1)}))


def coalesced_q_buckets(max_context: int | None) -> tuple[int, ...]:
    """Query widths of the coalesced multi-session prefill at this context limit."""
    return prefill_chunk_buckets(max_context, COALESCED_Q_BUCKETS)


WARMUP_DECODE_BUCKETS = decode_batch_buckets(DEFAULT_MAX_SLOTS)


@dataclass(frozen=True)
class PrefillShape:
    batch_size: int
    q_len: int
    logits_mode: str


@dataclass(frozen=True)
class DecodeShape:
    """A decode program. `plain` marks the plain kernel run while speculative decode is on.

    `shared_prefix` follows from the batch size (`uses_shared_prefix_program`); any
    value passed in is replaced, so a shape dispatch cannot reach cannot be built.
    """

    batch_size: int
    stochastic_mode: str
    shared_prefix: bool = False
    plain: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "shared_prefix", uses_shared_prefix_program(self.batch_size))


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
    max_context: int | None = None,
    max_slots: int | None = None,
    prefill_chunks: Sequence[int] = PADDED_PREFILL_BUCKETS,
    decode_batches: Sequence[int] | None = None,
    essential_decode_batches: Sequence[int] = ESSENTIAL_DECODE_BUCKETS,
) -> TieredWarmupPlan:
    """Every shape dispatch can reach at this capacity; the essential tier gates readiness.

    `decode_batches` defaults to every bucket `max_slots` active rows can pad to. With
    speculative decode off the engine skips the `plain` shapes, whose primary twins
    already run the plain kernel.
    """
    essential_prefill: list[PrefillShape] = []
    secondary_prefill: list[PrefillShape] = []
    for q in prefill_chunk_buckets(max_context, prefill_chunks):
        tier = essential_prefill if q in ESSENTIAL_PREFILL_CHUNKS else secondary_prefill
        tier.append(PrefillShape(1, q, PREFILL_LOGITS_MODE))
    if max_slots is None or max_slots >= COALESCED_BATCH_SIZE:
        secondary_prefill.extend(
            PrefillShape(COALESCED_BATCH_SIZE, q, PREFILL_LOGITS_MODE)
            for q in coalesced_q_buckets(max_context)
        )

    if decode_batches is None:
        decode_batches = decode_batch_buckets(DEFAULT_MAX_SLOTS if max_slots is None else max_slots)
    essential_decode: list[DecodeShape] = []
    secondary_decode: list[DecodeShape] = []
    fallback_decode: list[DecodeShape] = []
    for b in dict.fromkeys(decode_batches):
        hot = b in essential_decode_batches
        for mode in SAMPLING_MODES:
            (essential_decode if hot else secondary_decode).append(DecodeShape(b, mode))
            # The plain kernel also runs beside speculative decode: for rows too close
            # to the context limit to verify a draft, and for whole batches the draft
            # controller turns speculation off for.
            fallback = DecodeShape(b, mode, plain=True)
            if hot and b == 1 and mode == "full_vocab":
                essential_decode.append(fallback)
            else:
                fallback_decode.append(fallback)

    return TieredWarmupPlan(
        essential=WarmupTier(tuple(essential_prefill), tuple(essential_decode), slot_page_helpers=True),
        secondary=WarmupTier(tuple(secondary_prefill), tuple(secondary_decode + fallback_decode)),
    )
