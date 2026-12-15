# cython: annotation_typing=False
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
from numbers import Integral
import os
from typing import Any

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
ESSENTIAL_DECODE_BUCKETS = (1, 32)
# Background compile order: the widths and batches live traffic reaches most come first.
_SECONDARY_PREFILL_PRIORITY = (1024, 512, 256, 64, 16)
_SECONDARY_DECODE_PRIORITY = (4, 12, 2, 8, 16, 24)
DEFAULT_BATCH_DRAFT_DEPTHS: dict[int, int] = {
    1: 7,
    2: 7,
    4: 7,
    8: 7,
    16: 7,
    32: 4,
}


def parse_batch_draft_depths(
    spec: str | Mapping[int, int] | None = None,
    *,
    max_draft_depth: int = 7,
) -> dict[int, int]:
    """Normalize explicit bucket depths; the global depth caps each bucket."""
    max_k = int(max_draft_depth)
    if max_k <= 0:
        return {}
    if spec is None:
        spec = (os.environ.get("TORAD_TPU_BATCH_DRAFT_DEPTHS")
                or os.environ.get("TORAD_BATCH_DRAFT_DEPTHS") or DEFAULT_BATCH_DRAFT_DEPTHS)
    if isinstance(spec, str) and not spec.strip(" ,\t\n\r"):
        spec = DEFAULT_BATCH_DRAFT_DEPTHS
    if isinstance(spec, str):
        entries = (part.strip() for part in spec.split(","))
        items = (entry.split(":", 1) for entry in entries if entry)
    else:
        items = spec.items()
    out: dict[int, int] = {}
    for item in items:
        try:
            raw_batch, raw_depth = item
            batch, depth = int(raw_batch), int(raw_depth)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid --batch-draft-depths entry; expected batch:depth") from exc
        if batch < 1 or not 1 <= depth <= 15:
            raise ValueError(f"Out-of-range --batch-draft-depths entry {batch}:{depth}")
        out[batch] = min(depth, max_k)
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
    """A decode program. `plain` marks a legacy/explicit standalone plain kernel shape.

    With DSpark enabled, plain-decode fallback is folded into the fused verify program via
    a traced `anchor_only` boolean scalar (K6), so `build_tiered_warmup_plan` emits only
    the primary decode shapes (`plain=False`). When DSpark is off, those primary shapes
    compile `_plain_decode_fns` directly.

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


def reachable_decode_buckets(
    bench_batches: Sequence[int], max_slots: int | None = None,
) -> tuple[int, ...]:
    """Include smaller batches reached as rows of a benchmark cell finish."""
    if not bench_batches or any(
        isinstance(b, bool) or not isinstance(b, Integral) or b <= 0 for b in bench_batches
    ):
        raise ValueError("bench_batches must be non-empty positive integers")
    buckets = decode_batch_buckets(DEFAULT_MAX_SLOTS if max_slots is None else max_slots)
    maximum = max(int(b) for b in bench_batches)
    cap = next((b for b in buckets if b >= maximum), buckets[-1])
    return tuple(b for b in buckets if b <= cap)


@dataclass(frozen=True)
class BenchmarkWarmupSpec:
    decode_batches: tuple[int, ...]
    modes: tuple[str, ...] = ("plain", "dspark")
    sampling_modes: tuple[str, ...] = ("full_vocab",)
    prefill_chunks: tuple[int, ...] = PADDED_PREFILL_BUCKETS
    include_vision: bool = False
    include_coalesced: bool = False
    max_context: int | None = None
    max_slots: int | None = None

    def to_warmup_tier(self) -> WarmupTier:
        return build_benchmark_warmup_plan(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decode_batches": list(self.decode_batches),
            "modes": list(self.modes),
            "sampling_modes": list(self.sampling_modes),
            "prefill_chunks": list(self.prefill_chunks),
            "include_vision": self.include_vision,
            "include_coalesced": self.include_coalesced,
            "max_context": self.max_context,
            "max_slots": self.max_slots,
        }


def build_benchmark_warmup_spec(
    *,
    bench_batches: Sequence[int],
    bench_modes: Sequence[str] = ("plain", "dspark"),
    sampling_modes: Sequence[str] = ("full_vocab",),
    max_context: int | None = None,
    max_slots: int | None = None,
    prefill_chunks: Sequence[int] = PADDED_PREFILL_BUCKETS,
    include_vision: bool = False,
    include_coalesced: bool | None = None,
) -> BenchmarkWarmupSpec:
    def normalize(name, modes, allowed):
        normalized = tuple(dict.fromkeys(str(m).strip().lower() for m in modes))
        if not normalized or not set(normalized).issubset(allowed):
            raise ValueError(f"{name} must be a non-empty subset of {allowed}")
        return normalized

    batches = reachable_decode_buckets(bench_batches, max_slots)
    if include_coalesced is None:
        include_coalesced = max(bench_batches) >= 2 and (
            max_slots is None or max_slots >= COALESCED_BATCH_SIZE
        )
    # Match dispatch padding, including the ceiling bucket for an unaligned context.
    chunks = prefill_chunk_buckets(max_context, prefill_chunks) if prefill_chunks else ()
    return BenchmarkWarmupSpec(
        decode_batches=batches,
        modes=normalize("bench_modes", bench_modes, ("plain", "dspark")),
        sampling_modes=normalize("sampling_modes", sampling_modes, SAMPLING_MODES),
        prefill_chunks=chunks,
        include_vision=include_vision,
        include_coalesced=bool(include_coalesced),
        max_context=max_context,
        max_slots=max_slots,
    )


def build_benchmark_warmup_plan(spec: BenchmarkWarmupSpec) -> WarmupTier:
    """Benchmark plain throughput on Q=1, never on an anchor-only verify step."""
    prefill = [
        PrefillShape(1, q, PREFILL_LOGITS_MODE, has_vision=vision)
        for vision in ((False, True) if spec.include_vision else (False,))
        for q in sorted(spec.prefill_chunks, reverse=True)
    ]
    if spec.include_coalesced:
        prefill.extend(
            PrefillShape(COALESCED_BATCH_SIZE, q, PREFILL_LOGITS_MODE)
            for q in coalesced_q_buckets(spec.max_context)
        )
    decode = tuple(
        DecodeShape(b, sampling, plain=mode == "plain")
        for mode in spec.modes
        for sampling in spec.sampling_modes
        for b in spec.decode_batches
    )
    return WarmupTier(tuple(prefill), decode, slot_page_helpers=True)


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
    it meanwhile) and the full_vocab/top_p decode programs of `essential_decode_batches`
    (plus the ceiling batch bucket so every `n_active` has an already-warm bucket
    `>= n_active` to pad into). The secondary tier compiles in the background,
    most-requested shapes first.

    `decode_batches` defaults to every bucket `max_slots` active rows can pad to. With
    DSpark enabled, plain-decode fallback runs inside the fused decode program via the
    traced `anchor_only` boolean scalar, so no separate `plain=True` programs are emitted.
    With speculative decode off, these primary decode shapes compile `_plain_decode_fns`.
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
    else:
        hot = set(essential_decode_batches)
    decode_rank = {b: i for i, b in enumerate(_SECONDARY_DECODE_PRIORITY)}

    def background_order(b: int) -> tuple[int, int, int]:
        # Essential batches first, then the most-requested sizes, then by size.
        return (b not in hot, decode_rank.get(b, len(decode_rank)), b)

    essential_decode = [
        DecodeShape(b, mode)
        for b in batches
        if b in hot
        for mode in SAMPLING_MODES
    ]
    essential_set = set(essential_decode)
    secondary_decode = (
        [
            DecodeShape(b, "full_vocab")
            for b in sorted(batches, key=background_order)
            if DecodeShape(b, "full_vocab") not in essential_set
        ]
        + [
            DecodeShape(b, "top_p")
            for b in sorted(batches, key=background_order)
            if DecodeShape(b, "top_p") not in essential_set
        ]
    )

    return TieredWarmupPlan(
        essential=WarmupTier(tuple(essential_prefill), tuple(essential_decode), slot_page_helpers=True),
        secondary=WarmupTier(tuple(secondary_prefill), tuple(secondary_decode)),
    )
