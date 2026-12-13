# cython: annotation_typing=False
"""Device state of a suspended decode. No stream, scheduling policy or tokenizer lives here."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from torad_tpu.cache.prefix.pages import BoundarySnapshot, compute_page_hashes

if TYPE_CHECKING:
    from torad_tpu.cache.offload.tiers import SessionSwapRecord, TieredKVManagerV3
    from torad_tpu.engine.executor import LiveSession
    from torad_tpu.cache.prefix.entries import SubPageTailSnapshot
    from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3


class SwapEngine(Protocol):
    """Operations on the physical slot, used only while transferring ownership."""

    @property
    def sessions(self) -> Mapping[str, LiveSession]: ...
    @property
    def prefix_cache(self) -> TurnAwarePrefixCacheV3 | None: ...
    @property
    def tiered_kv(self) -> TieredKVManagerV3 | None: ...
    def session_transaction(self) -> AbstractContextManager: ...
    def flush_prefix_snapshots(self) -> None: ...
    def open_session(self, session_id: str) -> LiveSession: ...
    def close_session(self, session_id: str, *, commit_turn: bool) -> None: ...
    def capture_slot_boundary(self, slot_id: int, *, boundary_tokens: int) -> BoundarySnapshot: ...
    def capture_subpage_tail(
        self, tail_phys_page: int, token_ids: tuple[int, ...], boundary_snapshot: BoundarySnapshot,
    ) -> SubPageTailSnapshot: ...
    def mirror_page_to_host_tier(
        self, page_hash: bytes, phys_page: int, *, snapshot: BoundarySnapshot | None, boundary_tokens: int,
    ) -> None: ...
    def release_duplicate_page(self, page: int) -> None: ...
    def materialize_handoff_pages(self, hashes: Sequence[bytes], *, pin_for_session: bool) -> list[int]: ...
    def boundary_dspark_compatible(self, snap: BoundarySnapshot, tail: SubPageTailSnapshot | None) -> bool: ...
    def ensure_pages(self, sess: LiveSession, total_tokens: int) -> None: ...
    def restore_subpage_tail(self, tail_phys_page: int, tail_snapshot: SubPageTailSnapshot) -> None: ...
    def restore_slot_boundary(self, slot_id: int, snapshot: BoundarySnapshot) -> None: ...


def hash_full_pages(committed: Sequence[int], full_pages: int, page_size: int) -> tuple[bytes, ...]:
    return tuple(compute_page_hashes(committed[:full_pages * page_size], page_size=page_size))


def _pin_full_pages(
    engine: SwapEngine, cache: TurnAwarePrefixCacheV3, session: LiveSession,
    hashes: tuple[bytes, ...], boundary: BoundarySnapshot, page_size: int,
) -> None:
    """Keep a paused pin independent of the one released by closing the active slot."""
    parked: list[bytes] = []
    try:
        for i, key in enumerate(hashes):
            parent = hashes[i - 1] if i else None
            page = session.page_table[i]
            if i >= len(session.cached_page_hashes):
                snapshot = boundary if (i + 1) * page_size == len(session.token_ids) else None
                canonical, deduped = cache.insert_or_pin_page(parent, key, page, snapshot=snapshot)
                if deduped and canonical != page:
                    engine.release_duplicate_page(page)
                    session.page_table[i] = canonical
                session.cached_page_hashes.append(key)
            cache.insert_or_pin_page(parent, key, session.page_table[i])
            parked.append(key)
    except Exception:
        cache.release_pages(parked)
        raise


@dataclass
class DecodeImage:
    """The pages and exact recurrent state needed to continue at the next token."""

    session_id: str
    tenant_id: str
    committed_token_ids: tuple[int, ...]
    prompt_token_count: int
    page_hashes: tuple[bytes, ...]
    boundary_snapshot: BoundarySnapshot
    tail_snapshot: SubPageTailSnapshot | None
    swap_record: SessionSwapRecord | None

    def release(self, engine: SwapEngine) -> None:
        if self.swap_record is not None:
            if engine.tiered_kv is not None:
                engine.tiered_kv.complete_swap(self.swap_record)
        elif self.page_hashes and engine.prefix_cache is not None:
            engine.prefix_cache.release_pages(self.page_hashes)

    def restore(self, engine: SwapEngine) -> None:
        """Restore or unwind the new slot before releasing the transaction lock."""
        with getattr(engine, "session_transaction", nullcontext)():
            tier, cache = engine.tiered_kv, engine.prefix_cache
            if self.swap_record is not None:
                if tier is None:
                    raise RuntimeError("KV swap tier is unavailable")
                missing = [h for h in self.page_hashes if cache is None or cache.get_entry(h) is None]
                tier.validate_swap(self.swap_record, missing)
            compatible = getattr(engine, "boundary_dspark_compatible", None)
            if compatible is not None and not compatible(self.boundary_snapshot, self.tail_snapshot):
                raise RuntimeError(f"preempted snapshot for session {self.session_id} is incompatible with active engine KV/DSpark layout")

            session = engine.open_session(self.session_id)
            borrowed = 0
            try:
                if self.page_hashes:
                    if cache is not None:
                        session.page_table = engine.materialize_handoff_pages(self.page_hashes, pin_for_session=True)
                        session.cached_page_hashes = list(self.page_hashes)
                    elif tier is not None and self.swap_record is not None:
                        physical = tier.materialize_swap(self.swap_record)
                        session.page_table = [physical[h] for h in self.page_hashes]
                        borrowed = len(session.page_table)
                    else:
                        raise RuntimeError(f"no backing pages for resumed session {self.session_id}")
                total = len(self.committed_token_ids)
                if self.tail_snapshot is not None:
                    engine.ensure_pages(session, total)
                    engine.restore_subpage_tail(session.page_table[len(self.page_hashes)], self.tail_snapshot)
                engine.restore_slot_boundary(session.slot_id, self.boundary_snapshot)
                session.token_ids = list(self.committed_token_ids)
                session.prompt_token_count = self.prompt_token_count
                session.dspark_pos = total
                session.tenant_id = self.tenant_id
                if borrowed:
                    session.cached_page_hashes = list(self.page_hashes)
            except Exception:
                if borrowed:
                    # Only the private tail belongs to this attempt.
                    session.page_table = session.page_table[borrowed:]
                engine.close_session(self.session_id, commit_turn=False)
                raise
            self.release(engine)


def suspend_decode(engine: SwapEngine, session_id: str, tenant_id: str, page_size: int) -> DecodeImage:
    """Capture before giving back the slot. Closing a partly released slot is not repeatable."""
    with getattr(engine, "session_transaction", nullcontext)():
        flush = getattr(engine, "flush_prefix_snapshots", None)
        if flush is not None:
            flush()
        session = engine.sessions[session_id]
        tokens = tuple(int(t) for t in session.token_ids)
        total = len(tokens)
        full, remainder = divmod(total, page_size)
        boundary = engine.capture_slot_boundary(session.slot_id, boundary_tokens=total)
        tail = engine.capture_subpage_tail(session.page_table[full], tokens, boundary) if remainder else None
        tier, cache = engine.tiered_kv, engine.prefix_cache
        hashes = (
            tuple(cache.compute_page_hashes(list(tokens))[:full])
            if cache is not None else hash_full_pages(tokens, full, page_size)
        )
        record = None
        if tier is not None:
            for i, key in enumerate(hashes):
                end = (i + 1) * page_size
                engine.mirror_page_to_host_tier(
                    key, session.page_table[i], snapshot=boundary if end == total else None, boundary_tokens=end,
                )
            record = tier.swap_out_session(session_id, hashes, snapshot=boundary, boundary_tokens=total, token_count=total)
        elif cache is not None:
            _pin_full_pages(engine, cache, session, hashes, boundary, page_size)
        elif hashes:
            raise RuntimeError(f"no storage for suspended session {session_id}")

        image = DecodeImage(
            session_id, tenant_id, tokens, getattr(session, "prompt_token_count", 0),
            hashes, boundary, tail, record,
        )
        try:
            engine.close_session(session_id, commit_turn=False)
        except Exception:
            image.release(engine)
            raise
        return image
