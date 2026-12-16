# cython: annotation_typing=False
"""Plan a Spot evacuation using committed KV pages and a bounded time budget."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from threading import Lock
from typing import Any


_QOS_WEIGHTS = {"critical": 4.0, "interactive": 2.5, "standard": 1.0}


@dataclass(frozen=True)
class EvacuableSessionCandidate:
    session_id: str
    tenant_id: str
    qos_tier: str
    prompt_tokens: int
    page_hashes: tuple[bytes | str, ...]
    estimated_remaining_decode_ms: float
    is_offline_batch: bool = False


@dataclass(frozen=True)
class EvacuationPlanV3:
    deadline_budget_ms: float
    abort_immediately_session_ids: tuple[str, ...]
    finish_in_place_session_ids: tuple[str, ...]
    evacuate_kv_sessions: tuple[str, ...]
    ordered_unique_page_hashes_to_push: tuple[str, ...]
    export_warm_state_bundle: bool
    target_peer_replica: str | None
    estimated_transfer_ms: float
    estimated_prefill_ms_saved: float


def _duration(name: str, value: float, *, positive: bool = False) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {name}") from exc
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"invalid {name}")
    return value


def _nonnegative_int(name: str, value: int) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _ordered_hashes(hashes: tuple[bytes | str, ...]) -> tuple[str, ...]:
    ordered: dict[str, None] = {}
    for page in hashes:
        if isinstance(page, str):
            try:
                page = bytes.fromhex(page)
            except ValueError as exc:
                raise ValueError("KV page hash must be hexadecimal") from exc
        if not isinstance(page, bytes) or not page:
            raise ValueError("KV page hash must be nonempty bytes or hexadecimal")
        ordered[page.hex()] = None
    return tuple(ordered)


def _choose_peer(
    healthy: Sequence[str], free: Mapping[str, int] | None,
) -> tuple[str | None, int | None]:
    if not healthy:
        return None, None

    def capacity(replica: str) -> int | None:
        # A supplied capacity snapshot is authoritative. Unknown Capacity
        # must not lead to a push merely because the peer's health is good.
        return None if free is None else _nonnegative_int("peer free KV pages", free.get(replica, 0))

    return min(
        ((replica, capacity(replica)) for replica in healthy),
        key=lambda pair: (pair[1] == 0, "anchor" not in pair[0].casefold(), -(pair[1] or 0), pair[0]),
    )


@dataclass(frozen=True)
class _EvacuationItem:
    session_id: str
    prompt_tokens: int
    pages: tuple[str, ...]
    weighted_pages: float


def _pack_pages(
    sessions: Sequence[EvacuableSessionCandidate], transfer_budget_ms: float,
    page_transfer_ms: float, peer_capacity: int | None,
) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    """Greedily fit complete chains, rescoring after each shared-page transfer."""
    remaining = []
    for session in sessions:
        pages = _ordered_hashes(session.page_hashes)
        if pages:
            remaining.append(_EvacuationItem(
                session.session_id, session.prompt_tokens, pages, _QOS_WEIGHTS[session.qos_tier] * len(pages),
            ))

    selected_ids: list[str] = []
    pushed: dict[str, None] = {}  # Insertion order is the wire order; membership deduplicates across sessions.
    saved_logical_pages = 0
    while remaining:
        best_index = -1
        best_rank = None
        best_missing: tuple[str, ...] = ()
        for index, item in enumerate(remaining):
            missing = tuple(page for page in item.pages if page not in pushed)
            total_pages = len(pushed) + len(missing)
            if ((peer_capacity is not None and total_pages > peer_capacity)
                    or total_pages * page_transfer_ms > transfer_budget_ms):
                continue
            # The numerator values a newly restorable session's entire chain;
            # the denominator charges only pages not already on the send list.
            # Prefill cost per page is common to every session.
            rank = (-item.weighted_pages / max(1, len(missing)), -item.weighted_pages,
                    -item.prompt_tokens, item.session_id)
            if best_rank is None or rank < best_rank:
                best_index, best_rank, best_missing = index, rank, missing
        if best_index < 0:
            break
        item = remaining.pop(best_index)
        selected_ids.append(item.session_id)
        pushed.update(dict.fromkeys(best_missing))
        saved_logical_pages += len(item.pages)
    return tuple(selected_ids), tuple(pushed), saved_logical_pages


class SpotPreemptionEvacuatorV3:
    """Plan, but do not cancel requests, read KV, or perform network transfers.

    Finishing streams drain concurrently; reserve the longest, not their sum.
    Page I/O starts after the drain and warm-state allowance. If those two
    allowances alone do not fit serially, no pages are planned: the caller
    starts the local metadata export alongside the drain. Complete chains
    alone count as restored because peer handoff requires all of a turn's KV.
    """

    def __init__(
        self, *, deadline_budget_ms: float = 24_000.0, finish_grace_ms: float = 4_500.0,
        warm_bundle_export_ms: float = 120.0, page_transfer_ms: float = 1.8,
        prefill_toks_per_ms: float = 38.0, page_size: int = 1024,
    ):
        self._deadline = _duration("deadline_budget_ms", deadline_budget_ms)
        self._finish_grace = _duration("finish_grace_ms", finish_grace_ms)
        self._warm_export = _duration("warm_bundle_export_ms", warm_bundle_export_ms)
        if self._warm_export > self._deadline:
            raise ValueError("warm_bundle_export_ms cannot exceed deadline_budget_ms")
        self._page_transfer = _duration("page_transfer_ms", page_transfer_ms, positive=True)
        size = _nonnegative_int("page_size", page_size)
        if size == 0:
            raise ValueError("page_size must be positive")
        self._prefill_per_page = size / _duration("prefill_toks_per_ms", prefill_toks_per_ms, positive=True)
        self._lock = Lock()
        self._totals: dict[str, Any] = {
            "plans_total": 0, "sessions_aborted": 0, "sessions_finishing_in_place": 0,
            "sessions_evacuated": 0, "pages_planned": 0, "estimated_transfer_ms": 0.0,
            "estimated_prefill_ms_saved": 0.0,
        }

    def build_evacuation_plan(
        self, candidates: Sequence[EvacuableSessionCandidate], *,
        healthy_peer_replicas: Sequence[str] = (), peer_free_kv_pages: Mapping[str, int] | None = None,
    ) -> EvacuationPlanV3:
        peer, capacity = _choose_peer(healthy_peer_replicas, peer_free_kv_pages)
        abort = []
        finish = []
        evacuable = []
        seen = set()
        finish_limit = min(self._finish_grace, self._deadline)
        max_finish = 0.0
        for candidate in candidates:
            session_id = candidate.session_id
            if not isinstance(session_id, str) or not session_id or session_id in seen:
                raise ValueError("session IDs must be unique and nonempty")
            seen.add(session_id)
            if candidate.is_offline_batch or candidate.qos_tier == "background":
                abort.append(session_id)
                continue
            if candidate.qos_tier not in _QOS_WEIGHTS:
                raise ValueError("invalid session QoS tier")
            remaining_ms = _duration("estimated_remaining_decode_ms", candidate.estimated_remaining_decode_ms)
            if 0 < remaining_ms <= finish_limit:
                finish.append(session_id)
                max_finish = max(max_finish, remaining_ms)
            elif candidate.page_hashes:
                _nonnegative_int("prompt_tokens", candidate.prompt_tokens)
                evacuable.append(candidate)

        transfer_budget = max(0.0, self._deadline - max_finish - self._warm_export)
        evacuate_ids: tuple[str, ...] = ()
        pages: tuple[str, ...] = ()
        saved_logical_pages = 0
        if peer is not None and capacity != 0 and transfer_budget >= self._page_transfer:
            evacuate_ids, pages, saved_logical_pages = _pack_pages(
                evacuable, transfer_budget, self._page_transfer, capacity,
            )
        transfer_ms = len(pages) * self._page_transfer
        prefill_saved_ms = saved_logical_pages * self._prefill_per_page
        with self._lock:
            self._totals["plans_total"] += 1
            self._totals["sessions_aborted"] += len(abort)
            self._totals["sessions_finishing_in_place"] += len(finish)
            self._totals["sessions_evacuated"] += len(evacuate_ids)
            self._totals["pages_planned"] += len(pages)
            self._totals["estimated_transfer_ms"] += transfer_ms
            self._totals["estimated_prefill_ms_saved"] += prefill_saved_ms
        return EvacuationPlanV3(
            self._deadline, tuple(abort), tuple(finish), evacuate_ids, pages, True,
            peer, transfer_ms, prefill_saved_ms,
        )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return self._totals.copy()
