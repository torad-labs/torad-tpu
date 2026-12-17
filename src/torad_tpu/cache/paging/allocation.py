# cython: annotation_typing=False
"""Host page accounting shared by cache allocation and scheduler admission."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Protocol

from torad_tpu.cache.prefix.pages import V3_PREFIX_PAGE_SIZE

ROLLING_PREFILL_WINDOW_PAGES = 32


class KVPagePoolExhausted(RuntimeError):
    """The requested sessions cannot grow; no partial page table has been published."""

    def __init__(self, session_ids: Sequence[str], message: str | None = None) -> None:
        self.session_ids = tuple(session_ids)
        super().__init__(message or f"Global KV page pool exhausted for {len(self.session_ids)} session(s)")


class Prefilling(Protocol):
    @property
    def prefill_tokens(self) -> Sequence[int] | None: ...

    @property
    def page_table(self) -> Sequence[int]: ...


def compute_rolling_prefill_reserved_pages(
    sessions: Mapping[str, Prefilling] | Iterable[Prefilling] | None,
    page_size: int = V3_PREFIX_PAGE_SIZE,
    window_pages: int = ROLLING_PREFILL_WINDOW_PAGES,
    *,
    exclude_session_id: str | None = None,
    use_rolling_window: bool = True,
) -> int:
    """Reserve unallocated pages, bounded by the rolling window only with offload."""
    if page_size <= 0:
        raise ValueError(f"page_size must be > 0, got {page_size}")
    if window_pages < 0:
        raise ValueError(f"window_pages must be >= 0, got {window_pages}")
    if sessions is None:
        return 0
    entries = sessions.items() if isinstance(sessions, Mapping) else ((None, s) for s in sessions)
    reserved = 0
    for sid, session in entries:
        if exclude_session_id is not None and (
            sid == exclude_session_id or getattr(session, "session_id", None) == exclude_session_id
        ):
            continue
        tokens = getattr(session, "prefill_tokens", None)
        if tokens is None or not len(tokens):
            continue
        table = getattr(session, "page_table", None)
        allocated = len(table) if table is not None else 0
        remaining = max(0, (len(tokens) + page_size - 1) // page_size - allocated)
        reserved += min(remaining, window_pages) if use_rolling_window and window_pages else remaining
    return reserved


def required_pages(total_tokens: int, max_context: int, max_pages_per_seq: int, page_size: int) -> int:
    if total_tokens > max_context:
        raise ValueError(f"Sequence length {total_tokens} exceeds max_context={max_context}")
    need = (total_tokens + page_size - 1) // page_size
    if need > max_pages_per_seq:
        raise ValueError(f"Required pages {need} exceeds max_pages_per_seq={max_pages_per_seq}")
    return need


def grow_page_table(
    session_id: str, table: list[int], free: list[int], *, extra: int, reserved: int,
    reset_page: Callable[[int], None] | None,
) -> None:
    """Commit growth under the execution lock only after capacity and device resets succeed."""
    if len(free) < extra + reserved:
        raise KVPagePoolExhausted([session_id], "Out of global KV pages (Global KV page pool exhausted!)")
    if extra <= 0:
        return
    if reset_page is not None:
        for offset in range(1, extra + 1):
            reset_page(free[-offset])
    table.extend(reversed(free[-extra:]))
    del free[-extra:]
