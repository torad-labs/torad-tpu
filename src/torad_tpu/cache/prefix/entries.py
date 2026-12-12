# cython: annotation_typing=False
"""Partial-page snapshots and parked turn entries shared by memory and disk caches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence
from torad_tpu.cache.prefix.snapshots import CompactBoundarySnapshotV3, decompress_boundary_snapshot
from torad_tpu.cache.prefix.pages import BoundarySnapshot, copy_payload_to_host, estimate_payload_nbytes


@dataclass(frozen=True)
class SubPageTailSnapshot:
    """Host-RAM snapshot of the partial trailing global KV page (`0 < tail_len < page_size`).

    `boundary_snapshot` is the recurrent state at the exact tail position (i.e. at
    `total_tokens`). It supports both the 5-tuple standard `swa_state` and the 10-tuple
    `hybrid_int4` `swa_state` (`swa_*` + `near_*`) layouts.
    """

    k_tail: Any
    v_tail: Any
    k_sc_tail: Any
    v_sc_tail: Any
    tail_tokens: tuple[int, ...]
    total_tokens: int
    boundary_snapshot: BoundarySnapshot | CompactBoundarySnapshotV3
    dspark_k_tail: Any = None
    dspark_v_tail: Any = None
    dspark_k_sc_tail: Any = None
    dspark_v_sc_tail: Any = None
    v_means_rot: Any = None

    def __post_init__(self) -> None:
        tokens = tuple(int(t) for t in self.tail_tokens)
        if not tokens:
            raise ValueError("tail_tokens must be non-empty for a sub-page tail snapshot")
        object.__setattr__(self, "tail_tokens", tokens)
        total = int(self.total_tokens)
        if total < len(tokens):
            raise ValueError(f"total_tokens ({total}) must be >= tail length ({len(tokens)})")
        object.__setattr__(self, "total_tokens", total)
        if not isinstance(self.boundary_snapshot, (BoundarySnapshot, CompactBoundarySnapshotV3)):
            raise TypeError("boundary_snapshot must be a BoundarySnapshot or CompactBoundarySnapshotV3")

    def decompressed(self, *, _memo: Optional[dict[int, BoundarySnapshot]] = None) -> "SubPageTailSnapshot":
        """Return a `SubPageTailSnapshot` whose `boundary_snapshot` is materialized as `BoundarySnapshot`."""
        bs = self.boundary_snapshot
        if isinstance(bs, BoundarySnapshot):
            return self
        if _memo is not None and id(bs) in _memo:
            dec = _memo[id(bs)]
        else:
            dec = decompress_boundary_snapshot(bs)
            if _memo is not None:
                _memo[id(bs)] = dec
        return SubPageTailSnapshot(
            k_tail=self.k_tail,
            v_tail=self.v_tail,
            k_sc_tail=self.k_sc_tail,
            v_sc_tail=self.v_sc_tail,
            tail_tokens=self.tail_tokens,
            total_tokens=self.total_tokens,
            boundary_snapshot=dec,
            dspark_k_tail=self.dspark_k_tail,
            dspark_v_tail=self.dspark_v_tail,
            dspark_k_sc_tail=self.dspark_k_sc_tail,
            dspark_v_sc_tail=self.dspark_v_sc_tail,
            v_means_rot=self.v_means_rot,
        )

    @property
    def tail_len(self) -> int:
        return len(self.tail_tokens)

    @property
    def tail_only_nbytes(self) -> int:
        """Host-RAM bytes of the partial page KV/scales + token tuple, excluding `boundary_snapshot`."""
        return (
            estimate_payload_nbytes(self.k_tail)
            + estimate_payload_nbytes(self.v_tail)
            + estimate_payload_nbytes(self.k_sc_tail)
            + estimate_payload_nbytes(self.v_sc_tail)
            + estimate_payload_nbytes(self.dspark_k_tail)
            + estimate_payload_nbytes(self.dspark_v_tail)
            + estimate_payload_nbytes(self.dspark_k_sc_tail)
            + estimate_payload_nbytes(self.dspark_v_sc_tail)
            + estimate_payload_nbytes(self.v_means_rot)
            + 8 * self.tail_len
        )

    @property
    def nbytes(self) -> int:
        return self.tail_only_nbytes + int(self.boundary_snapshot.nbytes)

    @classmethod
    def from_device(
        cls,
        *,
        k_tail: Any,
        v_tail: Any,
        k_sc_tail: Any,
        v_sc_tail: Any,
        tail_tokens: Sequence[int],
        total_tokens: int,
        boundary_snapshot: BoundarySnapshot,
        dspark_k_tail: Any = None,
        dspark_v_tail: Any = None,
        dspark_k_sc_tail: Any = None,
        dspark_v_sc_tail: Any = None,
        v_means_rot: Any = None,
    ) -> "SubPageTailSnapshot":
        """Copy (possibly device-resident) arrays into detached host RAM and build the snapshot."""
        return cls(
            k_tail=copy_payload_to_host(k_tail),
            v_tail=copy_payload_to_host(v_tail),
            k_sc_tail=copy_payload_to_host(k_sc_tail),
            v_sc_tail=copy_payload_to_host(v_sc_tail),
            tail_tokens=tuple(int(t) for t in tail_tokens),
            total_tokens=total_tokens,
            boundary_snapshot=boundary_snapshot,
            dspark_k_tail=None if dspark_k_tail is None else copy_payload_to_host(dspark_k_tail),
            dspark_v_tail=None if dspark_v_tail is None else copy_payload_to_host(dspark_v_tail),
            dspark_k_sc_tail=None if dspark_k_sc_tail is None else copy_payload_to_host(dspark_k_sc_tail),
            dspark_v_sc_tail=None if dspark_v_sc_tail is None else copy_payload_to_host(dspark_v_sc_tail),
            v_means_rot=None if v_means_rot is None else copy_payload_to_host(v_means_rot),
        )


@dataclass
class ParkedTurnEntry:
    """One parked turn: full-page hashes + sub-page tail + boundary state."""

    key: bytes
    page_hashes: tuple[bytes, ...]
    phys_pages: tuple[int, ...]
    total_tokens: int
    full_pages: int
    tail_tokens: tuple[int, ...]
    tail_len: int
    boundary_snapshot: Optional[BoundarySnapshot]
    aligned_boundary_snapshot: Optional[BoundarySnapshot]
    tail_snapshot: Optional[SubPageTailSnapshot]
    hits: int = 0
    created_at: float = 0.0
    last_access: float = 0.0
    finish_reason: str = "stop"
    tool_think_deadline: float = 0.0

    @property
    def nbytes(self) -> int:
        tail_bs = self.tail_snapshot.boundary_snapshot if self.tail_snapshot is not None else None
        unique_boundaries = {
            id(s): s
            for s in (self.boundary_snapshot, self.aligned_boundary_snapshot, tail_bs)
            if s is not None
        }
        total = sum(int(s.nbytes) for s in unique_boundaries.values())
        if self.tail_snapshot is not None:
            total += self.tail_snapshot.tail_only_nbytes
        return total + 32 * len(self.page_hashes)
