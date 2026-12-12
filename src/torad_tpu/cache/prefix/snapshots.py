# cython: annotation_typing=False
"""Compact snapshots for `BoundarySnapshot` and auto-pin detection.

Two independent pieces live here:

1. `CompactBoundarySnapshotV3` — a host-RAM-friendly, losslessly-decodable
   replacement for `BoundarySnapshot`:

   * SWA and (hybrid_int4) Near rings: occupied-slot compaction. Slots where
     `ring_pos >= 0` on ANY chip (union along the ring axis) are kept; the rest
     are dropped. `occ_idx` (int16) + original width `W` are stored alongside the
     sliced KV / scales / positions. Decompression scatters back into zeroed
     KV/scales and `-1`-filled ring positions — bit-for-bit lossless for the
     occupied slots.
   * `conv_state`: kept losslessly (exact dtype).
   * `dspark_state`: occupied positions only (`ctx_pos >= 0`, up to 1024 SWA /
     4096 global), stored as an exact copy of the occupied slices in the original
     dtype (no requantization), `last_f_rnn` kept exact. `compress -> decompress`
     is bit-exact across `swa_state`, `conv_state` and `dspark_state`.
   * Exposes `.nbytes`, `.boundary_tokens`, `.to_boundary_snapshot()`.
     `compress_boundary_snapshot` is idempotent on an already-compact input.

   Supports both the 5-tuple standard `swa_state`
   `(swa_k_ring, swa_v_ring, swa_k_sc, swa_v_sc, swa_ring_pos)` and the 10-tuple
   `hybrid_int4` `swa_state` with the near ring appended
   `(swa_*, near_k_ring, near_v_ring, near_k_sc, near_v_sc, near_ring_pos)`,
   with or without a leading chip axis `(C, ...)`.

2. `AutoSystemPrefixDetectorV3` — thread-safe detector watching incoming
   `(messages, tools, prompt_tokens, reasoning_effort)` requests. Extracts the
   leading static prefix (tools declaration + leading `system`/`developer`
   messages before the first `user`/`assistant`/`tool` message) plus the
   `_format_thinking_effort(reasoning_effort)` marker (which lands right after
   the leading system messages in a full prompt). When the prefix's token
   count passes `min_prefix_tokens` and the prefix hash reaches
   `min_occurrences`, it emits one `AutoPinCandidate` (until `unmark_pinned`).
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import threading
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt
from torad_tpu.cache.prefix.pages import (
    BoundarySnapshot,
    copy_payload_to_host,
    estimate_payload_nbytes,
)

DEFAULT_MAX_AUTOPIN_TOKENS: int = 16_384
DEFAULT_MAX_TOTAL_PINNED_PAGES: int = 160
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE as DEFAULT_AUTOPIN_PAGE_SIZE

__all__ = [
    "CompactBoundarySnapshotV3",
    "CompactDSparkStateV3",
    "CompactRingV3",
    "AutoPinCandidate",
    "AutoSystemPrefixDetectorV3",
    "AutoSystemPinTracker",
    "DEFAULT_MAX_AUTOPIN_TOKENS",
    "DEFAULT_MAX_TOTAL_PINNED_PAGES",
    "compress_boundary_snapshot",
    "decompress_boundary_snapshot",
]


# ---------------------------------------------------------------------------
# Leaf quantization helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Ring compaction (SWA / Near)
# ---------------------------------------------------------------------------


@dataclass
class CompactRingV3:
    """Occupied-slot compaction of one ring group (SWA or Near)."""

    occ_idx: np.ndarray  # (K,) int16
    width: int           # original ring width W
    k: np.ndarray
    v: np.ndarray
    k_sc: np.ndarray
    v_sc: np.ndarray
    ring_pos: np.ndarray  # compacted positions (same leading dims as original)
    pos_shape: tuple
    k_shape: tuple
    v_shape: tuple
    k_sc_shape: tuple
    v_sc_shape: tuple


def _ring_axis(t: np.ndarray, width: int) -> int:
    # Ring axis is the axis whose size equals the ring width; search from the
    # end (head_dim is 128, never 1024/2048/4096).
    for i in range(t.ndim - 1, -1, -1):
        if t.shape[i] == width:
            return i
    raise ValueError(f"no axis of width {width} in shape {t.shape}")


def _compact_ring(k: Any, v: Any, k_sc: Any, v_sc: Any, ring_pos: Any) -> CompactRingV3:
    pos = np.ascontiguousarray(ring_pos)
    pos_ndim = pos.ndim
    width = pos.shape[-1]
    reduce_axes = tuple(range(pos_ndim - 1))
    mask = (pos >= 0).any(axis=reduce_axes) if reduce_axes else (pos >= 0)
    occ = np.flatnonzero(mask).astype(np.int16)

    k_arr = np.ascontiguousarray(k)
    v_arr = np.ascontiguousarray(v)
    ksc_arr = np.ascontiguousarray(k_sc)
    vsc_arr = np.ascontiguousarray(v_sc)
    occ64 = occ.astype(np.int64)

    return CompactRingV3(
        occ_idx=occ,
        width=int(width),
        k=np.take(k_arr, occ64, axis=k_arr.ndim - 2),
        v=np.take(v_arr, occ64, axis=v_arr.ndim - 2),
        k_sc=np.take(ksc_arr, occ64, axis=ksc_arr.ndim - 1),
        v_sc=np.take(vsc_arr, occ64, axis=vsc_arr.ndim - 1),
        ring_pos=np.take(pos, occ64, axis=pos_ndim - 1),
        pos_shape=tuple(pos.shape),
        k_shape=tuple(k_arr.shape),
        v_shape=tuple(v_arr.shape),
        k_sc_shape=tuple(ksc_arr.shape),
        v_sc_shape=tuple(vsc_arr.shape),
    )


def _decompact_ring(c: CompactRingV3):
    pos_ndim = len(c.pos_shape)
    occ = c.occ_idx.astype(np.int64)

    def scatter(comp: np.ndarray, shape: tuple, fill, *, axis: int):
        out = np.full(shape, fill, dtype=comp.dtype)
        idx = [slice(None)] * len(shape)
        idx[axis] = occ
        out[tuple(idx)] = comp
        return out

    k = scatter(c.k, c.k_shape, 0, axis=len(c.k_shape) - 2)
    v = scatter(c.v, c.v_shape, 0, axis=len(c.v_shape) - 2)
    ksc = scatter(c.k_sc, c.k_sc_shape, 0, axis=len(c.k_sc_shape) - 1)
    vsc = scatter(c.v_sc, c.v_sc_shape, 0, axis=len(c.v_sc_shape) - 1)

    pos_out = np.full(c.pos_shape, -1, dtype=c.ring_pos.dtype)
    idx = [slice(None)] * pos_ndim
    idx[-1] = occ
    pos_out[tuple(idx)] = c.ring_pos
    return k, v, ksc, vsc, pos_out


# ---------------------------------------------------------------------------
# DSpark state
# ---------------------------------------------------------------------------


@dataclass
class CompactDSparkStateV3:
    """Compacted DSpark context KV (occupied positions only, exact dtype) + exact last_f_rnn.

    Stores detached contiguous copies of the occupied ctx slices with no requantization,
    so `compress -> decompress` is bit-exact. Supports both the 4-tensor paged-Layer-2
    layout (`k_glob is None`) and the legacy 7-tensor layout.
    """

    k_swa: np.ndarray
    v_swa: np.ndarray
    pos_swa: np.ndarray          # compacted ctx positions (int32)
    k_glob: Optional[np.ndarray]
    v_glob: Optional[np.ndarray]
    pos_glob: Optional[np.ndarray]
    occ_swa: np.ndarray          # (S,) int16
    occ_glob: Optional[np.ndarray]  # (G,) int16
    last_f_rnn: Any              # exact original dtype
    kv_dtype: Any                # original k/v dtype
    k_swa_shape: tuple
    v_swa_shape: tuple
    k_glob_shape: Optional[tuple]
    v_glob_shape: Optional[tuple]
    pos_swa_shape: tuple
    pos_glob_shape: Optional[tuple]
    swa_width: int
    glob_width: int


def _union_occ(pos: np.ndarray) -> np.ndarray:
    """Occupied ring indices: union across chips/layers of `pos >= 0`."""
    reduce_axes = tuple(range(pos.ndim - 1))
    mask = (pos >= 0).any(axis=reduce_axes) if reduce_axes else (pos >= 0)
    return np.flatnonzero(mask).astype(np.int16)


def _take_ctx(t: np.ndarray, occ: np.ndarray) -> np.ndarray:
    # ctx axis: t is (..., T, head_dim) -> axis = t.ndim - 2
    return np.ascontiguousarray(np.take(t, occ.astype(np.int64), axis=t.ndim - 2))


def _compact_dspark(state) -> CompactDSparkStateV3:
    arrs = tuple(np.ascontiguousarray(x) for x in state)
    if len(arrs) == 4:
        k_swa, v_swa, pos_swa, last_f_rnn = arrs
        occ_swa = _union_occ(pos_swa)
        pos_swa_c = np.ascontiguousarray(np.take(pos_swa, occ_swa.astype(np.int64), axis=pos_swa.ndim - 1))
        return CompactDSparkStateV3(
            k_swa=_take_ctx(k_swa, occ_swa), v_swa=_take_ctx(v_swa, occ_swa),
            pos_swa=pos_swa_c,
            k_glob=None, v_glob=None, pos_glob=None,
            occ_swa=occ_swa,
            occ_glob=None,
            last_f_rnn=copy_payload_to_host(last_f_rnn),
            kv_dtype=k_swa.dtype,
            k_swa_shape=tuple(k_swa.shape),
            v_swa_shape=tuple(v_swa.shape),
            k_glob_shape=None,
            v_glob_shape=None,
            pos_swa_shape=tuple(pos_swa.shape),
            pos_glob_shape=None,
            swa_width=int(pos_swa.shape[-1]),
            glob_width=0,
        )

    k_swa, v_swa, pos_swa, k_glob, v_glob, pos_glob, last_f_rnn = arrs
    occ_swa = _union_occ(pos_swa)
    occ_glob = _union_occ(pos_glob)

    pos_swa_c = np.ascontiguousarray(np.take(pos_swa, occ_swa.astype(np.int64), axis=pos_swa.ndim - 1))
    pos_glob_c = np.ascontiguousarray(np.take(pos_glob, occ_glob.astype(np.int64), axis=pos_glob.ndim - 1))

    return CompactDSparkStateV3(
        k_swa=_take_ctx(k_swa, occ_swa), v_swa=_take_ctx(v_swa, occ_swa),
        pos_swa=pos_swa_c,
        k_glob=_take_ctx(k_glob, occ_glob), v_glob=_take_ctx(v_glob, occ_glob),
        pos_glob=pos_glob_c,
        occ_swa=occ_swa,
        occ_glob=occ_glob,
        last_f_rnn=copy_payload_to_host(last_f_rnn),
        kv_dtype=k_swa.dtype,
        k_swa_shape=tuple(k_swa.shape),
        v_swa_shape=tuple(v_swa.shape),
        k_glob_shape=tuple(k_glob.shape),
        v_glob_shape=tuple(v_glob.shape),
        pos_swa_shape=tuple(pos_swa.shape),
        pos_glob_shape=tuple(pos_glob.shape),
        swa_width=int(pos_swa.shape[-1]),
        glob_width=int(pos_glob.shape[-1]),
    )


def _scatter_ctx(slice_arr, shape, occ):
    out = np.zeros(shape, dtype=slice_arr.dtype)
    idx = [slice(None)] * len(shape)
    axis = len(shape) - 2
    idx[axis] = occ.astype(np.int64)
    out[tuple(idx)] = slice_arr
    return out


def _decompact_dspark(c: CompactDSparkStateV3):
    def full_pos(pos_shape, pos_comp, occ):
        out = np.full(pos_shape, -1, dtype=pos_comp.dtype)
        idx = [slice(None)] * len(pos_shape)
        idx[-1] = occ.astype(np.int64)
        out[tuple(idx)] = pos_comp
        return out

    k_swa = _scatter_ctx(c.k_swa, c.k_swa_shape, c.occ_swa)
    v_swa = _scatter_ctx(c.v_swa, c.v_swa_shape, c.occ_swa)
    pos_swa = full_pos(c.pos_swa_shape, c.pos_swa, c.occ_swa)
    if c.k_glob is None:
        return (k_swa, v_swa, pos_swa, c.last_f_rnn)

    assert c.v_glob is not None
    assert c.k_glob_shape is not None and c.v_glob_shape is not None
    assert c.pos_glob_shape is not None and c.pos_glob is not None and c.occ_glob is not None
    k_glob = _scatter_ctx(c.k_glob, c.k_glob_shape, c.occ_glob)
    v_glob = _scatter_ctx(c.v_glob, c.v_glob_shape, c.occ_glob)
    pos_glob = full_pos(c.pos_glob_shape, c.pos_glob, c.occ_glob)

    return (k_swa, v_swa, pos_swa, k_glob, v_glob, pos_glob, c.last_f_rnn)


# ---------------------------------------------------------------------------
# Public compaction API
# ---------------------------------------------------------------------------


@dataclass
class CompactBoundarySnapshotV3:
    """Compacted recurrent boundary state. See module docstring for layout."""

    swa_state: Any          # tuple[CompactRingV3, ...] (2 groups for hybrid_int4)
    conv_state: Any         # exact original dtype
    dspark_state: Optional[CompactDSparkStateV3]
    boundary_tokens: int
    nbytes: int

    def to_boundary_snapshot(self) -> BoundarySnapshot:
        if self.swa_state is not None:
            rings: list[Any] = []
            for group in self.swa_state:
                k, v, ksc, vsc, pos = _decompact_ring(group)
                rings.extend([k, v, ksc, vsc, pos])
            swa: Any = tuple(rings)
        else:
            swa = None
        conv = tuple(np.asarray(x) for x in self.conv_state) if self.conv_state is not None else None
        dspark = _decompact_dspark(self.dspark_state) if self.dspark_state is not None else None
        return BoundarySnapshot(
            swa_state=swa,
            conv_state=conv,
            dspark_state=dspark,
            boundary_tokens=self.boundary_tokens,
        )


def compress_boundary_snapshot(snap):
    if isinstance(snap, CompactBoundarySnapshotV3):
        return snap
    if not isinstance(snap, BoundarySnapshot):
        raise TypeError(f"expected BoundarySnapshot, got {type(snap).__name__}")

    swa_state = snap.swa_state
    compact_swa = None
    if swa_state is not None:
        swa_t = tuple(swa_state)
        if len(swa_t) == 5:
            groups = [swa_t[0:5]]
        elif len(swa_t) == 10:
            groups = [swa_t[0:5], swa_t[5:10]]
        else:
            raise ValueError(f"swa_state must have 5 or 10 tensors, got {len(swa_t)}")
        compact_swa = tuple(_compact_ring(*g) for g in groups)

    conv = snap.conv_state
    if conv is not None:
        conv = tuple(copy_payload_to_host(x) for x in conv)

    dspark = None
    if snap.dspark_state is not None:
        dspark_t = tuple(snap.dspark_state)
        if len(dspark_t) not in (4, 7):
            raise ValueError(f"dspark_state must have 4 or 7 tensors, got {len(dspark_t)}")
        dspark = _compact_dspark(dspark_t)

    compact = CompactBoundarySnapshotV3(
        swa_state=compact_swa,
        conv_state=conv,
        dspark_state=dspark,
        boundary_tokens=snap.boundary_tokens,
        nbytes=0,
    )
    compact.nbytes = (
        estimate_payload_nbytes(compact.swa_state)
        + estimate_payload_nbytes(compact.conv_state)
        + estimate_payload_nbytes(compact.dspark_state)
    )
    return compact


def decompress_boundary_snapshot(compact) -> BoundarySnapshot:
    if isinstance(compact, BoundarySnapshot):
        return compact
    return compact.to_boundary_snapshot()


# ---------------------------------------------------------------------------
# Auto system-prefix detector
# ---------------------------------------------------------------------------


def _leading_static_messages(messages):
    out = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        if role in ("system", "developer"):
            out.append(msg)
        else:
            break
    return out


def build_prefix_text(
    messages,
    tools: Optional[Sequence[dict]] = None,
    reasoning_effort: Any = None,
) -> str:
    leading = _leading_static_messages(messages)
    return render_inkling2_prompt(leading, tools=tools, reasoning_effort=reasoning_effort)


@dataclass(frozen=True)
class AutoPinCandidate:
    prefix_hash: bytes
    name: str
    token_ids: tuple
    occurrences: int


class AutoSystemPrefixDetectorV3:
    """Thread-safe detector for a shared leading system prefix."""

    def __init__(
        self,
        tokenizer: Any = None,
        *,
        min_prefix_tokens: int = 256,
        min_occurrences: int = 3,
        max_auto_pins: int = 8,
        max_tracked: int = 256,
        max_pin_tokens: int = DEFAULT_MAX_AUTOPIN_TOKENS,
        max_total_pinned_pages: int = DEFAULT_MAX_TOTAL_PINNED_PAGES,
        page_size: int = DEFAULT_AUTOPIN_PAGE_SIZE,
    ) -> None:
        if int(max_pin_tokens) <= 0:
            raise ValueError(f"max_pin_tokens must be > 0, got {max_pin_tokens}")
        if int(max_total_pinned_pages) < 0:
            raise ValueError(f"max_total_pinned_pages must be >= 0, got {max_total_pinned_pages}")
        if int(page_size) <= 0:
            raise ValueError(f"page_size must be > 0, got {page_size}")
        self.tokenizer = tokenizer
        self.min_prefix_tokens = int(min_prefix_tokens)
        self.min_occurrences = int(min_occurrences)
        self.max_auto_pins = int(max_auto_pins)
        self.max_tracked = max(1, int(max_tracked))
        self.max_pin_tokens = int(max_pin_tokens)
        self.max_total_pinned_pages = int(max_total_pinned_pages)
        self.page_size = int(page_size)
        self._counts: "OrderedDict[bytes, int]" = OrderedDict()
        self._prefix_info: "OrderedDict[bytes, tuple]" = OrderedDict()  # hash -> (token_ids, prefix_str)
        self._auto_pinned: set[bytes] = set()
        self._pinned_pages_by_hash: dict[bytes, int] = {}
        self._lock = threading.Lock()

    def _pages_for_tokens(self, token_len: int) -> int:
        if token_len <= 0:
            return 0
        return (int(token_len) + self.page_size - 1) // self.page_size

    def _total_pinned_pages_locked(self) -> int:
        total = 0
        for h in self._auto_pinned:
            pages = self._pinned_pages_by_hash.get(h)
            if pages is None:
                info = self._prefix_info.get(h)
                if info is not None and info[0]:
                    pages = self._pages_for_tokens(len(info[0]))
                else:
                    pages = 1
            total += pages
        return total

    # -- prefix extraction ---------------------------------------------------
    def _prefix_token_ids(
        self, prefix_str: str, prompt_tokens, *, tk: Any = None
    ) -> tuple[int, ...] | None:
        eff_tk = self.tokenizer if tk is None else tk
        if eff_tk is not None:
            try:
                raw = eff_tk.encode(prefix_str, add_special_tokens=False)
            except TypeError:
                raw = eff_tk.encode(prefix_str)
            ids = raw.ids if hasattr(raw, "ids") else raw
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            ids = tuple(int(t) for t in ids)
            capped_ids = ids[: self.max_pin_tokens] if len(ids) > self.max_pin_tokens else ids
            if isinstance(prompt_tokens, (list, tuple)):
                if tuple(int(t) for t in prompt_tokens[: len(capped_ids)]) != capped_ids:
                    raise ValueError("prefix ids are not a prefix of prompt_tokens")
            return capped_ids
        return None

    def _evict_tracked_locked(self) -> None:
        """Bound `_counts` and `_prefix_info` to `max_tracked` via LRU (preferring non-pinned keys)."""
        while len(self._counts) > self.max_tracked:
            victim = None
            for k in self._counts:
                if k not in self._auto_pinned:
                    victim = k
                    break
            if victim is None:
                victim = next(iter(self._counts))
            self._counts.pop(victim, None)
            self._prefix_info.pop(victim, None)

    def observe(
        self,
        messages,
        tools=None,
        prompt_tokens=None,
        reasoning_effort: Any = None,
        *,
        prefix_token_len: Optional[int] = None,
        tokenizer: Any = None,
    ) -> Optional[AutoPinCandidate]:
        """Watch one request; return an `AutoPinCandidate` once thresholds pass.

        Computes prefix text, SHA-256 hash, and (on cache miss only) tokenization outside
        `self._lock` so concurrent requests never serialize on BPE encoding.
        """
        prefix_str = build_prefix_text(messages, tools, reasoning_effort)
        prefix_hash = hashlib.sha256(prefix_str.encode("utf-8")).digest()

        with self._lock:
            if tokenizer is not None:
                self.tokenizer = tokenizer
            tk = self.tokenizer
            cached_info = self._prefix_info.get(prefix_hash)
            if cached_info is not None:
                cached_ids = cached_info[0]
                if len(cached_ids) > self.max_pin_tokens:
                    cached_ids = tuple(cached_ids[: self.max_pin_tokens])
                effective_len = len(cached_ids)
                if effective_len < self.min_prefix_tokens:
                    return None
                count = self._counts.get(prefix_hash, 0) + 1
                self._counts[prefix_hash] = count
                self._counts.move_to_end(prefix_hash)
                self._prefix_info.move_to_end(prefix_hash)
                if count < self.min_occurrences:
                    return None
                if prefix_hash in self._auto_pinned:
                    return None
                if len(self._auto_pinned) >= self.max_auto_pins:
                    return None
                cand_pages = self._pages_for_tokens(effective_len)
                if self._total_pinned_pages_locked() + cand_pages > self.max_total_pinned_pages:
                    return None
                self._auto_pinned.add(prefix_hash)
                self._pinned_pages_by_hash[prefix_hash] = cand_pages
                return AutoPinCandidate(
                    prefix_hash=prefix_hash,
                    name=f"auto-system-{prefix_hash.hex()[:16]}",
                    token_ids=tuple(cached_ids),
                    occurrences=count,
                )

        # Cache miss: tokenize OUTSIDE the lock!
        prefix_ids = self._prefix_token_ids(prefix_str, prompt_tokens, tk=tk)
        if prefix_ids is not None:
            effective_len = len(prefix_ids)
        elif prefix_token_len is not None:
            effective_len = min(int(prefix_token_len), self.max_pin_tokens)
            if isinstance(prompt_tokens, (list, tuple)):
                prefix_ids = tuple(int(t) for t in prompt_tokens[:effective_len])
        elif isinstance(prompt_tokens, int):
            effective_len = min(int(prompt_tokens), self.max_pin_tokens)
        else:
            # cannot determine token count without tokenizer or explicit length
            return None

        if effective_len < self.min_prefix_tokens:
            return None

        resolved_ids = (
            prefix_ids[:effective_len]
            if prefix_ids is not None
            else tuple(range(effective_len))
        )

        with self._lock:
            count = self._counts.get(prefix_hash, 0) + 1
            self._counts[prefix_hash] = count
            self._counts.move_to_end(prefix_hash)
            # The checkpoint exporter needs text only to validate synthetic range IDs.
            self._prefix_info[prefix_hash] = (resolved_ids, prefix_str if prefix_ids is None else None)
            self._prefix_info.move_to_end(prefix_hash)
            self._evict_tracked_locked()
            if prefix_hash not in self._prefix_info or count < self.min_occurrences:
                return None
            if prefix_hash in self._auto_pinned:
                return None
            if len(self._auto_pinned) >= self.max_auto_pins:
                return None
            cached_ids = self._prefix_info[prefix_hash][0]
            if len(cached_ids) > self.max_pin_tokens:
                cached_ids = tuple(cached_ids[: self.max_pin_tokens])
            cand_pages = self._pages_for_tokens(len(cached_ids))
            if self._total_pinned_pages_locked() + cand_pages > self.max_total_pinned_pages:
                return None
            self._auto_pinned.add(prefix_hash)
            self._pinned_pages_by_hash[prefix_hash] = cand_pages
            return AutoPinCandidate(
                prefix_hash=prefix_hash,
                name=f"auto-system-{prefix_hash.hex()[:16]}",
                token_ids=tuple(cached_ids),
                occurrences=count,
            )

    # -- pin management ------------------------------------------------------
    def mark_pinned(self, prefix_hash: bytes, *, num_pages: Optional[int] = None) -> None:
        h = bytes(prefix_hash)
        with self._lock:
            self._auto_pinned.add(h)
            if num_pages is not None and int(num_pages) >= 0:
                self._pinned_pages_by_hash[h] = int(num_pages)

    def unmark_pinned(self, prefix_hash: bytes) -> None:
        h = bytes(prefix_hash)
        with self._lock:
            self._auto_pinned.discard(h)
            self._pinned_pages_by_hash.pop(h, None)

    @property
    def pinned(self) -> frozenset:
        with self._lock:
            return frozenset(self._auto_pinned)

    @property
    def total_pinned_pages(self) -> int:
        with self._lock:
            return self._total_pinned_pages_locked()

    @property
    def occurrences(self) -> dict:
        with self._lock:
            return dict(self._counts)

    def reset(self) -> None:
        with self._lock:
            self._counts.clear()
            self._prefix_info.clear()
            self._auto_pinned.clear()
            self._pinned_pages_by_hash.clear()


AutoSystemPinTracker = AutoSystemPrefixDetectorV3
