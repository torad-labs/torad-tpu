"""Content checksums and budgeted idle verification for host-readable KV pages."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import isfinite
from operator import index
from threading import Lock
import time
from typing import Any
from zlib import crc32

import numpy as np


_PageArrays = (
    tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    | tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]
)
_NormPageArrays = tuple[
    np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None
]
_ArraySchema = tuple[tuple[tuple[int, ...], np.dtype] | None, ...]
_Fingerprint = tuple[int, int, int, int, int, int, bool]


@dataclass(frozen=True)
class PageIntegrityRecord:
    page_hash: bytes
    k_crc32: int
    v_crc32: int
    k_scales_crc32: int
    v_scales_crc32: int
    byte_length: int
    registered_at: float
    last_verified_at: float
    verified_count: int = 0
    v_means_rot_crc32: int = 0


@dataclass(frozen=True)
class ScrubVerificationResult:
    page_hash: bytes
    ok: bool
    reason: str
    quarantined: bool


@dataclass(frozen=True)
class ScrubTickSummaryV3:
    checked_pages: int
    healthy_pages: int
    corrupted_pages: tuple[bytes, ...]
    elapsed_ms: float


def _page_arrays(k, v, k_scales=None, v_scales=None, v_means_rot=None) -> _NormPageArrays:
    return (
        np.asarray(k),
        np.asarray(v),
        None if k_scales is None else np.asarray(k_scales),
        None if v_scales is None else np.asarray(v_scales),
        None if v_means_rot is None else np.asarray(v_means_rot),
    )


def _schema(arrays: _NormPageArrays) -> _ArraySchema:
    return tuple(None if a is None else (a.shape, a.dtype) for a in arrays)


def _array_chunks(array: np.ndarray):
    if array.flags.c_contiguous:
        yield array.reshape(-1)
    else:
        # A strided page can be large: serialize in logical C order without
        # making a second page-sized allocation.
        with np.nditer(
            array, flags=["external_loop", "buffered", "zerosize_ok"],
            op_flags=[["readonly", "contig"]], order="C", buffersize=16_384,
        ) as chunks:
            yield from chunks


def _finite_scales(chunk: np.ndarray) -> bool:
    if chunk.dtype.kind == "u" and chunk.dtype.itemsize == 2:
        # uint16 scales store raw bfloat16 bits. All-ones exponent denotes
        # infinity or NaN regardless of sign, mantissa, and byte order.
        return not bool(np.any((chunk & 0x7F80) == 0x7F80))
    return bool(np.isfinite(chunk).all())


def _fingerprint(arrays: _NormPageArrays) -> _Fingerprint:
    checksums = []
    byte_length = 0
    scales_finite = True
    for slot, array in enumerate(arrays):
        checksum = 0
        if array is not None:
            if array.dtype.kind not in "biuf" and array.dtype.name not in ("bfloat16", "int4"):
                raise TypeError(f"unsupported KV array dtype: {array.dtype}")
            byte_length += array.nbytes
            for chunk in _array_chunks(array):
                # An unsigned byte view also handles non-PEP-3118 dtypes
                # such as ml_dtypes.bfloat16 without copying or casting.
                checksum = crc32(memoryview(chunk.view(np.uint8)), checksum)
                if slot >= 2 and scales_finite:
                    scales_finite = _finite_scales(chunk)
        checksums.append(checksum)
    return (*checksums, byte_length, scales_finite)


def compute_kv_arrays_fingerprint(
    k: np.ndarray,
    v: np.ndarray,
    k_scales: np.ndarray | None = None,
    v_scales: np.ndarray | None = None,
    v_means_rot: np.ndarray | None = None,
) -> tuple[int, ...]:
    """CRC32 each array's raw bytes in logical C order and check scale/mean finiteness."""
    kc, vc, ksc, vsc, vmc, size, finite = _fingerprint(_page_arrays(k, v, k_scales, v_scales, v_means_rot))
    if v_means_rot is None:
        return (kc, vc, ksc, vsc, size, finite)
    return (kc, vc, ksc, vsc, vmc, size, finite)


@dataclass
class _TrackedPage:
    record: PageIntegrityRecord
    schema: _ArraySchema


class KVPageIntegrityScrubberV3:
    """Track trusted baselines without retaining references to page payloads.

    Callers must keep arrays stable while hashing and honor failed verifications
    before reusing a page. Forget a quarantined hash only after its bad backing
    copy has been discarded. Capacity limits apply separately to tracked and
    quarantined pages; if full we drop the next tracked page in scrub order
    or the oldest quarantine record, respectively.
    """

    def __init__(
        self,
        *,
        max_tracked_pages: int = 16_384,
        min_rescrub_interval_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_pages = index(max_tracked_pages)
        if self._max_pages < 1:
            raise ValueError("max_tracked_pages must be positive")
        if not isfinite(min_rescrub_interval_s) or min_rescrub_interval_s < 0:
            raise ValueError("min_rescrub_interval_s must be finite and non-negative")
        self._interval = min_rescrub_interval_s
        self._clock = clock
        self._lock = Lock()
        self._idle_lock = Lock()
        self._pages: OrderedDict[bytes, _TrackedPage] = OrderedDict()
        self._quarantine: OrderedDict[bytes, str] = OrderedDict()
        self._evicting: set[bytes] = set()
        self._registrations = 0
        self._verified = 0
        self._corruptions = 0
        self._read_errors = 0
        self._eviction_errors = 0

    def register_page(
        self,
        page_hash: bytes,
        k: np.ndarray,
        v: np.ndarray,
        k_scales: np.ndarray | None = None,
        v_scales: np.ndarray | None = None,
        v_means_rot: np.ndarray | None = None,
    ) -> PageIntegrityRecord:
        """Set a baseline from a trusted page; a quarantined page cannot be re-enrolled."""
        arrays = _page_arrays(k, v, k_scales, v_scales, v_means_rot)
        kc, vc, ksc, vsc, vmc, size, finite = _fingerprint(arrays)
        if not finite:
            raise ValueError("cannot register a page with non-finite scales")
        schema = _schema(arrays)
        with self._lock:
            if page_hash in self._quarantine or page_hash in self._evicting:
                raise ValueError("cannot register a quarantined page")
            now = self._clock()
            record = PageIntegrityRecord(
                page_hash, kc, vc, ksc, vsc, size, now, now, v_means_rot_crc32=vmc
            )
            self._pages[page_hash] = _TrackedPage(record, schema)
            self._pages.move_to_end(page_hash)
            if len(self._pages) > self._max_pages:
                self._pages.popitem(last=False)
            self._registrations += 1
            return record

    def _unregistered(self, page_hash: bytes) -> ScrubVerificationResult:
        # Called with the registry lock held.
        return ScrubVerificationResult(
            page_hash, False, "unregistered", page_hash in self._quarantine or page_hash in self._evicting
        )

    def _finish_verification(
        self,
        page_hash: bytes,
        entry: _TrackedPage,
        reason: str,
        evict: Callable[[bytes], None] | None,
    ) -> ScrubVerificationResult:
        with self._lock:
            # A fetch can finish after the page it referred to was forgotten
            # or after a new baseline was registered under the same hash.
            if self._pages.get(page_hash) is not entry:
                return self._unregistered(page_hash)
            if reason == "verified":
                entry.record = replace(
                    entry.record, last_verified_at=self._clock(),
                    verified_count=entry.record.verified_count + 1,
                )
                self._verified += 1
                return ScrubVerificationResult(page_hash, True, reason, False)

            del self._pages[page_hash]
            self._quarantine[page_hash] = reason
            if len(self._quarantine) > self._max_pages:
                self._quarantine.popitem(last=False)
            self._corruptions += 1
            if reason == "read_error":
                self._read_errors += 1
            if evict is not None:
                self._evicting.add(page_hash)

        if evict is not None:
            try:
                evict(page_hash)
            except Exception:
                with self._lock:
                    self._eviction_errors += 1
            finally:
                with self._lock:
                    self._evicting.remove(page_hash)
        return ScrubVerificationResult(page_hash, False, reason, True)

    def _verify(
        self,
        page_hash: bytes,
        entry: _TrackedPage,
        arrays: _PageArrays,
        evict: Callable[[bytes], None] | None,
    ) -> ScrubVerificationResult:
        try:
            arrays = _page_arrays(*arrays)
            if _schema(arrays) != entry.schema:
                reason = "shape_or_dtype_mismatch"
            else:
                kc, vc, ksc, vsc, vmc, size, finite = _fingerprint(arrays)
                record = entry.record
                if not finite:
                    reason = "non_finite_scales"
                elif (kc, vc, ksc, vsc, vmc, size) != (
                    record.k_crc32, record.v_crc32, record.k_scales_crc32,
                    record.v_scales_crc32, record.v_means_rot_crc32, record.byte_length,
                ):
                    reason = "crc_mismatch"
                else:
                    reason = "verified"
        except Exception:
            reason = "read_error"
        return self._finish_verification(page_hash, entry, reason, evict)

    def verify_page(
        self,
        page_hash: bytes,
        k: np.ndarray,
        v: np.ndarray,
        k_scales: np.ndarray | None = None,
        v_scales: np.ndarray | None = None,
        v_means_rot: np.ndarray | None = None,
        *,
        on_corrupt_evict_fn: Callable[[bytes], None] | None = None,
    ) -> ScrubVerificationResult:
        """Verify the payload before reuse; report and quarantine unverifiable data."""
        with self._lock:
            entry = self._pages.get(page_hash)
            if entry is None:
                return self._unregistered(page_hash)
        return self._verify(page_hash, entry, (k, v, k_scales, v_scales, v_means_rot), on_corrupt_evict_fn)

    def run_idle_scrub_tick(
        self,
        *,
        max_pages: int = 8,
        max_budget_ms: float = 5.0,
        fetch_page_arrays_fn: Callable[[bytes], _PageArrays | None],
        on_corrupt_evict_fn: Callable[[bytes], None] | None = None,
    ) -> ScrubTickSummaryV3:
        """Walk the persistent ring without starting work after the budget expires.

        The page limit counts fetch attempts, including normal evictions. A
        synchronous fetch/verification already in progress can finish beyond
        the deadline. A concurrent tick does no work.
        """
        max_pages = index(max_pages)
        if max_pages < 0 or not isfinite(max_budget_ms) or max_budget_ms < 0:
            raise ValueError("idle scrub budgets must be finite and non-negative")
        if not self._idle_lock.acquire(blocking=False):
            return ScrubTickSummaryV3(0, 0, (), 0.0)
        try:
            start = self._clock()
            with self._lock:
                scan_limit = len(self._pages)
            checked = healthy = 0
            corrupted = []
            for _ in range(scan_limit):
                now = self._clock()
                if checked >= max_pages or (now - start) * 1000 >= max_budget_ms:
                    break
                with self._lock:
                    if not self._pages:
                        break
                    page_hash, entry = next(iter(self._pages.items()))
                    self._pages.move_to_end(page_hash)
                    if now - entry.record.last_verified_at < self._interval:
                        continue

                checked += 1
                try:
                    arrays = fetch_page_arrays_fn(page_hash)
                except Exception:
                    result = self._finish_verification(page_hash, entry, "read_error", on_corrupt_evict_fn)
                else:
                    if arrays is None:
                        with self._lock:
                            if self._pages.get(page_hash) is entry:
                                del self._pages[page_hash]
                        continue
                    result = self._verify(page_hash, entry, arrays, on_corrupt_evict_fn)
                if result.ok:
                    healthy += 1
                elif result.quarantined and result.reason != "unregistered":
                    corrupted.append(page_hash)
            return ScrubTickSummaryV3(checked, healthy, tuple(corrupted), (self._clock() - start) * 1000)
        finally:
            self._idle_lock.release()

    def forget_page(self, page_hash: bytes) -> None:
        """Remove the baseline or acknowledge a quarantine after discarding the page."""
        with self._lock:
            self._pages.pop(page_hash, None)
            self._quarantine.pop(page_hash, None)

    def is_quarantined(self, page_hash: bytes) -> bool:
        with self._lock:
            return page_hash in self._quarantine or page_hash in self._evicting

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tracked_pages": len(self._pages),
                "quarantined_pages": len(self._quarantine),
                "registrations": self._registrations,
                "successful_verifications": self._verified,
                "corruptions": self._corruptions,
                "read_errors": self._read_errors,
                "eviction_callback_errors": self._eviction_errors,
            }
