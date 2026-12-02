"""The program shapes live dispatch can reach, and the warmup that compiles them first.

Dispatch in `engine.py` and warmup both derive program keys from the functions here,
so every shape a request can reach is one warmup compiles before traffic. A shape
decided only at a call site is invisible to warmup and compiles on the scheduler
thread while it holds the engine lock, freezing every session. Put a new dispatch
axis here, or better, find a way to run it in a program that already exists.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os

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

# Boot compiles only the essential tier, so readiness waits for as few programs as
# possible. Until the narrower prefill widths finish compiling in the background, live
# B=1 prefill pads each chunk up to the widest one, which every chunk fits
# (`LiveTPUv3Engine.prefill_one_chunk`).
ESSENTIAL_PREFILL_CHUNKS = (2048,)
ESSENTIAL_DECODE_BUCKETS = (1, 8, 16, 32)
# Background compile order: the widths and batches live traffic reaches most come first.
_SECONDARY_PREFILL_PRIORITY = (1024, 512, 256, 64, 16)
_SECONDARY_DECODE_PRIORITY = (4, 12, 2, 24)
DEFAULT_BATCH_DRAFT_DEPTHS: dict[int, int] = {
    1: 7,
    2: 7,
    4: 7,
    8: 3,
    16: 3,
    32: 2,
}


def parse_batch_draft_depths(
    spec: str | Mapping[int, int] | None = None,
    *,
    max_draft_depth: int = 7,
) -> dict[int, int]:
    """Parse or normalize a padded-batch -> `draft_k` map clamped to `[1, max_draft_depth]`."""
    max_k = int(max_draft_depth)
    if max_k <= 0:
        return {}
    if isinstance(spec, Mapping):
        raw_items = [(int(b), int(k)) for b, k in spec.items()]
    else:
        raw_str = (
            spec.strip()
            if isinstance(spec, str)
            else os.environ.get("TORAD_TPU_BATCH_DRAFT_DEPTHS", "").strip()
        )
        if raw_str:
            raw_items = []
            for part in raw_str.split(","):
                part = part.strip()
                if not part or ":" not in part:
                    continue
                b_s, k_s = part.split(":", 1)
                raw_items.append((int(b_s.strip()), int(k_s.strip())))
        else:
            raw_items = list(DEFAULT_BATCH_DRAFT_DEPTHS.items())
    out: dict[int, int] = {}
    for b_key, k_val in sorted(raw_items):
        if b_key >= 1:
            out[int(b_key)] = max(1, min(int(k_val), max_k))
    return out


def format_batch_draft_depths_spec(table: Mapping[int, int] | None) -> str:
    if not table:
        return ""
    return ",".join(f"{int(b)}:{int(table[b])}" for b in sorted(table))


def resolve_draft_k_for_batch(
    batch_size: int,
    *,
    max_draft_depth: int = 7,
    batch_draft_depths: Mapping[int, int] | None = None,
) -> int:
    """Resolve adaptive speculative `draft_k` for padded batch bucket `batch_size`."""
    max_k = int(max_draft_depth)
    if max_k <= 0:
        return 0
    table = (
        batch_draft_depths
        if batch_draft_depths is not None
        else parse_batch_draft_depths(None, max_draft_depth=max_k)
    )
    if not table:
        return max_k
    b_pad = max(1, int(batch_size))
    if b_pad in table:
        return max(1, min(int(table[b_pad]), max_k))
    ge_keys = [bk for bk in table if bk >= b_pad]
    if ge_keys:
        return max(1, min(int(table[min(ge_keys)]), max_k))
    le_keys = [bk for bk in table if bk <= b_pad]
    if le_keys:
        return max(1, min(int(table[max(le_keys)]), max_k))
    return max_k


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
    has_vision: bool = False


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
    essential_decode_batches: Sequence[int] | None = None,
    include_vision: bool = False,
) -> TieredWarmupPlan:
    """Every shape dispatch can reach at this capacity, split by when it compiles.

    Which shapes exist comes from the dispatch functions above, so once both tiers
    have compiled, live dispatch compiles nothing. The essential tier gates readiness
    and holds the widest reachable B=1 prefill chunk (live B=1 prefill pads up to
    it meanwhile), the full_vocab/top_p programs of `essential_decode_batches` (plus
    the ceiling batch bucket so every `n_active` has an already-warm bucket `>= n_active`
    to pad into), and the `(1, ceiling)` plain fallback programs. The secondary tier
    compiles in the background, most-requested shapes first.

    `decode_batches` defaults to every bucket `max_slots` active rows can pad to. With
    speculative decode off the engine skips the `plain` shapes, whose primary twins
    already run the plain kernel.
    """
    reachable_prefill = prefill_chunk_buckets(max_context, prefill_chunks)
    # The widest reachable width holds every chunk, so B=1 prefill always has a
    # compiled program to pad up to even when 2048 is out of reach.
    essential_qs = {q for q in reachable_prefill if q in ESSENTIAL_PREFILL_CHUNKS} or {reachable_prefill[-1]}
    prefill_rank = {q: i for i, q in enumerate(_SECONDARY_PREFILL_PRIORITY)}
    essential_prefill = [PrefillShape(1, q, PREFILL_LOGITS_MODE) for q in reachable_prefill if q in essential_qs]
    if include_vision:
        essential_prefill.extend(
            PrefillShape(1, q, PREFILL_LOGITS_MODE, has_vision=True)
            for q in reachable_prefill
            if q in essential_qs
        )
    secondary_solo_qs = sorted(
        (q for q in reachable_prefill if q not in essential_qs),
        key=lambda q: (prefill_rank.get(q, len(prefill_rank)), q),
    )
    secondary_prefill = [
        PrefillShape(1, q, PREFILL_LOGITS_MODE)
        for q in secondary_solo_qs
    ]
    if include_vision:
        secondary_prefill.extend(
            PrefillShape(1, q, PREFILL_LOGITS_MODE, has_vision=True)
            for q in secondary_solo_qs
        )
    if max_slots is None or max_slots >= COALESCED_BATCH_SIZE:
        secondary_prefill.extend(
            PrefillShape(COALESCED_BATCH_SIZE, q, PREFILL_LOGITS_MODE)
            for q in coalesced_q_buckets(max_context)
        )

    if decode_batches is None:
        decode_batches = decode_batch_buckets(DEFAULT_MAX_SLOTS if max_slots is None else max_slots)
    batches = list(dict.fromkeys(decode_batches))
    if essential_decode_batches is None:
        hot = set(ESSENTIAL_DECODE_BUCKETS)
        if batches:
            hot.add(batches[-1])
        essential_plain = ({1, batches[-1]} & set(batches)) if batches else set()
    else:
        hot = set(essential_decode_batches)
        essential_plain = set()
    decode_rank = {b: i for i, b in enumerate(_SECONDARY_DECODE_PRIORITY)}

    def background_order(b: int) -> tuple[int, int, int]:
        # Essential batches first, then the most-requested sizes, then by size.
        return (b not in hot, decode_rank.get(b, len(decode_rank)), b)

    essential_decode = [
        DecodeShape(b, mode)
        for b in batches
        if b in hot
        for mode in SAMPLING_MODES
    ] + [
        DecodeShape(b, mode, plain=True)
        for b in batches
        if b in essential_plain
        for mode in SAMPLING_MODES
    ]
    essential_set = set(essential_decode)
    # The plain kernel also runs beside speculative decode: for rows too close to the
    # context limit to verify a draft, and for whole batches the draft controller turns
    # speculation off for. When B=1 plain isn't already in essential, B=1 leads.
    lead_plain = (
        [DecodeShape(1, "full_vocab", plain=True)]
        if (1 in batches and DecodeShape(1, "full_vocab", plain=True) not in essential_set)
        else []
    )
    secondary_decode = (
        lead_plain
        + [
            DecodeShape(b, "full_vocab")
            for b in sorted(batches, key=background_order)
            if DecodeShape(b, "full_vocab") not in essential_set
        ]
        + [
            DecodeShape(b, "top_p")
            for b in sorted(batches, key=background_order)
            if DecodeShape(b, "top_p") not in essential_set
        ]
        + [
            DecodeShape(b, mode, plain=True)
            for b in sorted(batches, key=background_order)
            for mode in SAMPLING_MODES
            if DecodeShape(b, mode, plain=True) not in essential_set
            and DecodeShape(b, mode, plain=True) not in lead_plain
        ]
    )

    return TieredWarmupPlan(
        essential=WarmupTier(tuple(essential_prefill), tuple(essential_decode), slot_page_helpers=True),
        secondary=WarmupTier(tuple(secondary_prefill), tuple(secondary_decode)),
    )
