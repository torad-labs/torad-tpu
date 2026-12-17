# cython: annotation_typing=False
"""Bounded Bloom advertisements and local donor ranking for peer KV handoff."""

from __future__ import annotations

import base64
import binascii
import math
import struct
import time
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import blake2b
from threading import Lock
from typing import Any, ClassVar


_MAX_ENCODED_BYTES = 65_536
_MAX_BITS = (_MAX_ENCODED_BYTES // 4 * 3) * 8
_MAX_HASHES = 64
_HASH_PAIR = struct.Struct("<QQ")


def _page_bytes(page_hash: bytes | str) -> bytes:
    if isinstance(page_hash, str):
        try:
            page_hash = bytes.fromhex(page_hash)
        except ValueError as exc:
            raise ValueError("page hash must be hexadecimal") from exc
    if not isinstance(page_hash, bytes) or not page_hash:
        raise ValueError("page hash must be nonempty bytes or hexadecimal")
    return page_hash


def _positions(first: int, second: int, bits: int, count: int) -> Iterator[int]:
    position = first % bits
    stride = (second % bits) | 1
    # Coprime stride avoids repeated positions on composite bitset lengths.
    while math.gcd(stride, bits) != 1:
        stride += 2
    for _ in range(count):
        yield position
        position = (position + stride) % bits


def _hash_pair(raw: bytes) -> tuple[int, int]:
    return _HASH_PAIR.unpack(blake2b(raw, digest_size=16, person=b"torad-kv-bloom").digest())


def _finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _bounded_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _decode_bits(encoded: str, size: int) -> bytes:
    if not isinstance(encoded, str) or not 0 < len(encoded) <= _MAX_ENCODED_BYTES:
        raise ValueError("invalid or oversized Bloom bitset encoding")
    try:
        wire = base64.b64decode(encoded, validate=True)
        decoder = zlib.decompressobj()
        # Never materialize more than the validated, advertised bitset size.
        bits = decoder.decompress(wire, size + 1)
    except (ValueError, binascii.Error, zlib.error) as exc:
        raise ValueError("invalid Bloom bitset encoding") from exc
    if len(bits) != size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("Bloom bitset size or framing does not match its header")
    return bits


def _bits_per_page(fpr: float, hashes: int) -> float:
    # Solve (1 - exp(-k*n/m))**k <= fpr for m/n at the integer hash count.
    return -hashes / math.log1p(-(fpr ** (1 / hashes)))


@dataclass(frozen=True)
class ReplicaKVDigestV3:
    replica_id: str
    epoch: int
    page_count: int
    num_bits: int
    num_hashes: int
    tier_mask: str
    created_at: float
    bitset_b64: str
    truncated: bool = False
    _bits: ClassVar[bytes]  # Decoded once; deliberately not part of the wire dataclass.

    def __post_init__(self) -> None:
        if not isinstance(self.replica_id, str) or not self.replica_id.strip() or len(self.replica_id) > 256:
            raise ValueError("replica_id must be a nonempty string of at most 256 characters")
        if not isinstance(self.tier_mask, str) or not self.tier_mask.strip() or len(self.tier_mask) > 64:
            raise ValueError("tier_mask must be a nonempty string of at most 64 characters")
        if type(self.truncated) is not bool:
            raise ValueError("truncated must be a boolean")
        _bounded_int("epoch", self.epoch, 0, 2**64 - 1)
        _bounded_int("page_count", self.page_count, 0, 2**32 - 1)
        _bounded_int("num_bits", self.num_bits, 8, _MAX_BITS)
        _bounded_int("num_hashes", self.num_hashes, 1, min(_MAX_HASHES, self.num_bits))
        stamp = _finite_number("created_at", self.created_at)
        if stamp < 0 or self.num_bits % 8:
            raise ValueError("created_at must be nonnegative and num_bits must be byte-aligned")
        bits = _decode_bits(self.bitset_b64, self.num_bits // 8)
        if bool(self.page_count) != any(bits):
            raise ValueError("Bloom bitset emptiness does not match page_count")
        object.__setattr__(self, "created_at", stamp)
        object.__setattr__(self, "_bits", bits)

    @classmethod
    def from_page_hashes(
        cls, replica_id: str, page_hashes: Iterable[bytes | str], *, epoch: int = 1,
        target_fpr: float = 0.01, max_bytes: int = _MAX_ENCODED_BYTES,
        tier_mask: str = "hbm+ddr5", created_at: float | None = None,
    ) -> ReplicaKVDigestV3:
        """Encode a zlib-framed Bloom filter; default creation time is Unix seconds."""
        limit = min(_bounded_int("max_bytes", max_bytes, 1, 2**63 - 1), _MAX_ENCODED_BYTES)
        fpr = _finite_number("target_fpr", target_fpr)
        if not 0 < fpr < 1:
            raise ValueError("target_fpr must be in (0, 1)")
        # Reserve zlib compressBound overhead before applying the base64 cap.
        wire_limit = limit // 4 * 3
        raw_limit = wire_limit - (wire_limit >> 12) - (wire_limit >> 14) - (wire_limit >> 25) - 13

        # Use a little probability headroom when there is room on the wire.
        preferred_fpr = 0.8 * fpr
        num_hashes = max(1, min(_MAX_HASHES, round(-math.log2(preferred_fpr))))
        minimum = _bits_per_page(fpr, num_hashes)
        capacity = math.floor(raw_limit * 8 / minimum)
        truncated = False
        pages: set[bytes] = set()
        for page_hash in page_hashes:
            raw = _page_bytes(page_hash)
            if raw not in pages and len(pages) >= capacity:
                if not pages:
                    raise ValueError("Bloom digest cannot meet target_fpr within max_bytes")
                truncated = True
                break
            pages.add(raw)

        if pages:
            preferred = math.ceil(_bits_per_page(preferred_fpr, num_hashes) * len(pages) / 8)
            num_bits = 8 * min(raw_limit, max(8, preferred))
            num_hashes = min(num_hashes, num_bits)
        else:
            num_bits, num_hashes = 8, 1
        bits = bytearray(num_bits // 8)
        for raw in pages:
            for position in _positions(*_hash_pair(raw), num_bits, num_hashes):
                bits[position >> 3] |= 1 << (position & 7)
        encoded = base64.b64encode(zlib.compress(bits)).decode("ascii")
        if len(encoded) > limit:
            raise ValueError("Bloom digest exceeds max_bytes")
        return cls(
            replica_id, epoch, len(pages), num_bits, num_hashes, tier_mask,
            time.time() if created_at is None else created_at, encoded, truncated,
        )

    def _contains_pair(self, pair: tuple[int, int]) -> bool:
        if self.page_count == 0:
            return False
        bits = self._bits
        for position in _positions(*pair, self.num_bits, self.num_hashes):
            if not bits[position >> 3] & (1 << (position & 7)):
                return False
        return True

    def might_contain(self, page_hash: bytes | str) -> bool:
        return self._contains_pair(_hash_pair(_page_bytes(page_hash)))

    def estimate_prefix_match_depth(self, ordered_page_hashes: Sequence[bytes | str]) -> int:
        for depth, page_hash in enumerate(ordered_page_hashes):
            if not self.might_contain(page_hash):
                return depth
        return len(ordered_page_hashes)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if not self.truncated:
            del payload["truncated"]  # Preserve the usual v3 wire shape.
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ReplicaKVDigestV3:
        if not isinstance(payload, Mapping):
            raise ValueError("replica KV digest must be a mapping")
        try:
            return cls(**payload)
        except TypeError as exc:
            raise ValueError("invalid replica KV digest fields") from exc


@dataclass(frozen=True)
class PeerKVMatchCandidate:
    replica_id: str
    matched_contiguous_pages: int
    matched_total_pages: int
    digest_age_s: float
    epoch: int


class FleetKVPageDirectoryV3:
    """Rank probable donors; exact page availability is checked by KV handoff.

    Creation timestamps on the wire are wall time, not a remote monotonic
    clock. At ingestion, translate age into the receiving monotonic timeline
    so wall-clock adjustments do not change the TTL of stored digests.
    When injecting a clock, use wall_clock if creation time and elapsed time
    are represented by different clocks.
    """

    def __init__(
        self, *, max_digest_age_s: float = 30.0, clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] | None = None, max_replicas: int = 256,
    ):
        self._max_age = _finite_number("max_digest_age_s", max_digest_age_s)
        if self._max_age < 0:
            raise ValueError("max_digest_age_s must be nonnegative")
        self._max_replicas = _bounded_int("max_replicas", max_replicas, 1, 2**63 - 1)
        self._clock = clock
        self._wall_clock = (time.time if clock is time.monotonic else clock) if wall_clock is None else wall_clock
        self._lock = Lock()
        self._records: dict[str, tuple[ReplicaKVDigestV3, float]] = {}
        self._ingested = 0
        self._stale = 0
        self._evicted = 0

    def ingest_digest(self, digest: ReplicaKVDigestV3) -> bool:
        with self._lock:
            current = self._records.get(digest.replica_id)
            if current is not None and (digest.epoch, digest.created_at) < (current[0].epoch, current[0].created_at):
                self._stale += 1
                return False
            age = max(0.0, self._wall_clock() - digest.created_at)
            self._records[digest.replica_id] = digest, self._clock() - age
            self._ingested += 1
            if len(self._records) > self._max_replicas:
                victim = min(self._records, key=lambda rid: (self._records[rid][1], rid))
                del self._records[victim]
                self._evicted += 1
            return digest.replica_id in self._records

    def remove_replica(self, replica_id: str) -> bool:
        with self._lock:
            return self._records.pop(replica_id, None) is not None

    def rank_donor_replicas(
        self, ordered_page_hashes: Sequence[bytes | str], *, exclude_replicas: Iterable[str] = (),
        healthy_replicas: Iterable[str] | None = None, min_contiguous_pages: int = 1,
    ) -> list[PeerKVMatchCandidate]:
        min_contiguous_pages = _bounded_int("min_contiguous_pages", min_contiguous_pages, 0, 2**63 - 1)
        if len(ordered_page_hashes) < min_contiguous_pages:
            return []
        excludes = set(exclude_replicas)
        healthy = None if healthy_replicas is None else set(healthy_replicas)
        with self._lock:
            now = self._clock()
            records = tuple(self._records.values())

        eligible = []
        for digest, created in records:
            age = max(0.0, now - created)
            if (age <= self._max_age and digest.replica_id not in excludes
                    and (healthy is None or digest.replica_id in healthy)):
                eligible.append((digest, age))
        if not eligible:
            return []

        pairs = [_hash_pair(_page_bytes(page_hash)) for page_hash in ordered_page_hashes]
        candidates = []
        for digest, age in eligible:
            depth = 0
            for pair in pairs:
                if not digest._contains_pair(pair):
                    break
                depth += 1
            if depth < min_contiguous_pages:
                continue
            # The first miss is known; only surviving donors need a tail scan.
            total = depth + sum(digest._contains_pair(pairs[i]) for i in range(depth + 1, len(pairs)))
            candidates.append(PeerKVMatchCandidate(digest.replica_id, depth, total, age, digest.epoch))
        candidates.sort(key=lambda item: (
            -item.matched_contiguous_pages, -item.matched_total_pages, item.digest_age_s, item.replica_id,
        ))
        return candidates

    def stats(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            expired = sum(now - created > self._max_age for _, created in self._records.values())
            return {
                "replicas": len(self._records),
                "active_replicas": len(self._records) - expired,
                "expired_replicas": expired,
                "ingested_total": self._ingested,
                "stale_epochs_ignored": self._stale,
                "replicas_evicted": self._evicted,
            }
