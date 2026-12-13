# cython: annotation_typing=False
"""Batch-adaptive draft limits shared by CLI parsing, warmup and live decode."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import os


# A fused verify step fits eight queries including the anchor.
MAX_FUSED_DRAFT_DEPTH = 7
DEFAULT_DRAFT_DEPTH = MAX_FUSED_DRAFT_DEPTH


def validate_draft_depth(depth: int) -> None:
    if not 0 <= depth <= MAX_FUSED_DRAFT_DEPTH:
        raise ValueError(f"--draft-depth must be in [0, {MAX_FUSED_DRAFT_DEPTH}], got {depth}")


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
    max_draft_depth: int = DEFAULT_DRAFT_DEPTH,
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
    items: Iterable[Sequence[int | str]]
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
        if batch < 1 or not 1 <= depth <= MAX_FUSED_DRAFT_DEPTH:
            raise ValueError(
                f"Out-of-range --batch-draft-depths entry {batch}:{depth}; "
                f"expected a positive batch and depth in [1, {MAX_FUSED_DRAFT_DEPTH}]"
            )
        out[batch] = min(depth, max_k)
    return out


def format_batch_draft_depths_spec(table: Mapping[int, int] | None) -> str:
    if not table:
        return ""
    return ",".join(f"{int(b)}:{int(table[b])}" for b in sorted(table))


def resolve_draft_k_for_batch(
    batch_size: int,
    *,
    max_draft_depth: int = DEFAULT_DRAFT_DEPTH,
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
