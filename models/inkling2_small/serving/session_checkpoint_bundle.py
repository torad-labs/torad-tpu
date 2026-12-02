"""Token-only warm state for restarts on a compatible tokenizer and chat format.

No KV pages, rendered text, or signing key are serialized. Token IDs are still
sensitive (they can be decoded); HMAC authenticates the bundle, not encrypts it.
Export and restore against the serving caches at the upgrade boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import hmac
from itertools import islice
import json
from numbers import Integral
import os
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile
from typing import Any
import zlib

import numpy as np


MAGIC_WARM_STATE = b"TWSTB3\x00\x01"
_FRAME = struct.Struct(">8sBQI")  # magic, flags, uncompressed body length, CRC32
_U32 = struct.Struct(">I")
_COMPRESSED = 1
_SIGNED = 2
_TAG_SIZE = 32
_MAX_TOKEN_ID = 2**31 - 1
_DEFAULT_MAX_BYTES = 128 * 1024**2


@dataclass(frozen=True)
class PortablePinRecord:
    name: str
    prefix_hash: str
    token_ids: tuple[int, ...]
    occurrences: int


@dataclass(frozen=True)
class PortableTurnContinuityRecord:
    key_hex: str
    token_ids: tuple[int, ...]
    msg_count: int


@dataclass(frozen=True)
class PortableTenantSpanRecord:
    tenant_id: str
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class WarmStateImportSummary:
    pins_restored: int
    turn_entries_restored: int
    tenant_spans_restored: int
    total_tokens_restored: int
    replay_pin_queue: tuple[tuple[str, tuple[int, ...]], ...]


def _pin_name(prefix_hash: str) -> str:
    return f"auto-system-{prefix_hash[:16]}"


def _pin_priority(pin: PortablePinRecord) -> tuple[int, int, str]:
    return (-pin.occurrences, -len(pin.token_ids), pin.prefix_hash)


def _snapshot_pins(detector: Any, limit: int) -> list[PortablePinRecord]:
    if detector is None or limit == 0:
        return []
    with detector._lock:
        records = []
        for digest in detector._auto_pinned:
            info = detector._prefix_info.get(digest)
            if info is None or not info[0]:
                continue
            ids, prefix_text = info
            # Length-only observations fabricate range(length). That shape is
            # ambiguous unless a tokenizer verifies it or the IDs came from a restore.
            if prefix_text is not None and all(t == i for i, t in enumerate(ids)):
                if detector._prefix_token_ids(prefix_text, None) != ids:
                    continue
            key = digest.hex()
            records.append(PortablePinRecord(_pin_name(key), key, ids, detector._counts[digest]))
    return sorted(records, key=_pin_priority)[:limit]


def _recent(mapping: Any, limit: int) -> list:
    """Take the most recent items, in insertion order for replay into an LRU."""
    return list(islice(reversed(mapping), limit))[::-1]


def _snapshot_turns(cache: Any, limit: int) -> list[PortableTurnContinuityRecord]:
    if cache is None or limit == 0:
        return []
    with cache._lock:
        cache._evict_expired_and_over_budget_locked(float(cache._clock()))
        out: list[PortableTurnContinuityRecord] = []
        for digest in _recent(cache._entries, limit):
            entry = cache._entries[digest]
            if bool(getattr(entry, "vision_spans", ())):
                continue
            raw_toks = entry[0]
            tok_tuple = tuple(raw_toks.tolist()) if isinstance(raw_toks, np.ndarray) else tuple(raw_toks)
            out.append(PortableTurnContinuityRecord(digest.hex(), tok_tuple, 0))
        return out


def _snapshot_spans(corpus: Any, limit: int) -> list[PortableTenantSpanRecord]:
    if corpus is None or limit == 0:
        return []
    with corpus._lock:
        return [
            PortableTenantSpanRecord(tenant, tuple(index.entries[cid].tokens.tolist()))
            for tenant in corpus._tenant_lru
            for index in (corpus._tenants[tenant],)
            for cid in _recent(index.lru, limit)
        ]


def _uint(value: Any, label: str, *, minimum: int = 0, maximum: int = sys.maxsize) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"invalid {label}")
    return value


def _digest_hex(value: Any, size: int) -> str:
    if not isinstance(value, str) or len(value) != 2 * size:
        raise ValueError("invalid warm-state digest")
    if any(c not in "0123456789abcdef" for c in value):
        raise ValueError("invalid warm-state digest")
    return value


def _pack_tokens(ids: Any) -> bytes:
    if isinstance(ids, np.ndarray):
        if ids.ndim != 1 or ids.dtype.kind not in ("i", "u"):
            raise ValueError("token ID must be a non-negative 31-bit integer")
        if ids.size == 0:
            return b""
        if int(ids.min()) < 0 or int(ids.max()) > _MAX_TOKEN_ID:
            raise ValueError("token ID must be a non-negative 31-bit integer")
        return np.ascontiguousarray(ids, dtype=">u4").tobytes()
    for token in ids:
        if ((type(token) is not int and (not isinstance(token, Integral) or isinstance(token, bool)))
                or not 0 <= token <= _MAX_TOKEN_ID):
            raise ValueError("token ID must be a non-negative 31-bit integer")
    return struct.pack(f">{len(ids)}I", *ids)


def _checked_body(raw: bytes, secret: bytes | None, limit: int) -> bytes | memoryview:
    if len(raw) < _FRAME.size or not raw.startswith(MAGIC_WARM_STATE):
        raise ValueError("invalid warm-state magic or truncated frame")
    _, flags, size, crc = _FRAME.unpack_from(raw)
    view = memoryview(raw)
    if secret is not None:
        if (not (flags & _SIGNED) or len(raw) < _FRAME.size + _TAG_SIZE
                or not hmac.compare_digest(hmac.digest(secret, view[:-_TAG_SIZE], "sha256"),
                                           raw[-_TAG_SIZE:])):
            raise PermissionError("warm-state HMAC verification failed")
        view = view[:-_TAG_SIZE]
    elif flags & _SIGNED:
        raise PermissionError("warm-state HMAC key required")

    if flags & ~(_COMPRESSED | _SIGNED):
        raise ValueError("invalid warm-state flags")
    if size > limit:
        raise ValueError("warm-state body exceeds the uncompressed size limit")
    payload = view[_FRAME.size:]
    if flags & _COMPRESSED:
        decoder = zlib.decompressobj()
        try:
            body = decoder.decompress(payload, size + 1)
        except zlib.error as exc:
            raise ValueError("invalid compressed warm-state body") from exc
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("invalid or oversized compressed warm-state body")
    else:
        body = payload
    if len(body) != size:
        raise ValueError("warm-state body size mismatch")
    if zlib.crc32(body) != crc:
        raise ValueError("warm-state CRC32 mismatch")
    return body


def _decode_records(body: bytes | memoryview) -> tuple[
    list[PortablePinRecord], list[PortableTurnContinuityRecord], list[PortableTenantSpanRecord]
]:
    # Body = uint32 JSON header size, canonical JSON metadata rows, packed
    # uint32 IDs in row order (pins, turn entries, tenant spans).
    if len(body) < _U32.size:
        raise ValueError("truncated warm-state header")
    (header_size,) = _U32.unpack_from(body)
    offset = _U32.size + header_size
    if offset > len(body):
        raise ValueError("truncated warm-state header")
    try:
        header = json.loads(bytes(body[_U32.size:offset]))
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid warm-state JSON header") from exc
    if not isinstance(header, dict) or set(header) != {"pins", "turns", "spans"}:
        raise ValueError("invalid warm-state header fields")

    def read_rows(section: str, width: int):
        nonlocal offset
        rows = header[section]
        if not isinstance(rows, list):
            raise ValueError("invalid warm-state section")
        for row in rows:
            if not isinstance(row, list) or len(row) != width:
                raise ValueError("invalid warm-state record")
            count = _uint(row[-1], "token count", minimum=1, maximum=(len(body) - offset) // 4)
            ids = struct.unpack_from(f">{count}I", body, offset)
            offset += count * _U32.size
            if max(ids) > _MAX_TOKEN_ID:
                raise ValueError("token ID must be a non-negative 31-bit integer")
            yield row[:-1], ids

    pins = []
    for (name, digest, occurrences), ids in read_rows("pins", 4):
        key = _digest_hex(digest, 32)
        if name != _pin_name(key):
            raise ValueError("invalid warm-state pin name")
        pins.append(PortablePinRecord(name, key, ids, _uint(occurrences, "occurrences", minimum=1)))
    turns = [
        PortableTurnContinuityRecord(_digest_hex(key, 16), ids, _uint(count, "message count"))
        for (key, count), ids in read_rows("turns", 3)
    ]
    spans = []
    for (tenant,), ids in read_rows("spans", 2):
        if not isinstance(tenant, str) or not tenant or tenant != tenant.strip():
            raise ValueError("invalid warm-state tenant ID")
        spans.append(PortableTenantSpanRecord(tenant, ids))
    if offset != len(body):
        raise ValueError("trailing warm-state token data")
    if len({r.prefix_hash for r in pins}) != len(pins) or len({r.key_hex for r in turns}) != len(turns):
        raise ValueError("duplicate warm-state digest")
    return sorted(pins, key=_pin_priority), turns, spans


def _restore_pins(detector: Any, pins: list[PortablePinRecord]) -> list[PortablePinRecord]:
    if detector is None:
        return pins
    restored = []
    with detector._lock:
        for pin in pins:
            digest = bytes.fromhex(pin.prefix_hash)
            if digest not in detector._auto_pinned and len(detector._auto_pinned) >= detector.max_auto_pins:
                continue
            detector._counts[digest] = max(pin.occurrences, detector._counts.get(digest, 0))
            detector._prefix_info[digest] = (pin.token_ids, None)
            detector._auto_pinned.add(digest)
            restored.append(pin)
    return restored


def _tokens_equal(cached_tokens: Any, expected: tuple[int, ...]) -> bool:
    if isinstance(cached_tokens, np.ndarray):
        if int(cached_tokens.shape[0]) != len(expected):
            return False
        return bool(np.array_equal(cached_tokens, np.asarray(expected, dtype=cached_tokens.dtype)))
    return tuple(cached_tokens) == expected


def _restore_turns(cache: Any, turns: list[PortableTurnContinuityRecord]) -> list[PortableTurnContinuityRecord]:
    if cache is None:
        return []
    keyed = [(bytes.fromhex(turn.key_hex), turn) for turn in turns]
    for digest, turn in keyed:
        cache.record_prefix_tokens(digest, turn.token_ids)
    with cache._lock:
        return [
            turn for digest, turn in keyed
            if digest in cache._entries and _tokens_equal(cache._entries[digest][0], turn.token_ids)
        ]


def _restore_spans(corpus: Any, spans: list[PortableTenantSpanRecord]) -> list[PortableTenantSpanRecord]:
    if corpus is None:
        return []
    # Keep the most recent entries if the destination has smaller budgets.
    selected = []
    counts: dict[str, int] = {}
    for span in reversed(spans):
        count = counts.get(span.tenant_id, 0)
        if len(span.token_ids) <= corpus.min_ngram or count >= corpus.max_chunks:
            continue
        if count == 0 and len(counts) >= corpus.max_tenants:
            continue
        counts[span.tenant_id] = count + 1
        selected.append(span)
    with corpus._lock:
        for span in reversed(selected):
            index = corpus._tenant(span.tenant_id)
            # This is already a chunk. Do not synthesize a second overlap-only
            # chunk on replay, which can evict the span we wanted to restore.
            overlap = index.overlap
            if len(span.token_ids) <= index.chunk_size:
                index.overlap = 0
            try:
                corpus.ingest_tokens(span.tenant_id, span.token_ids)
            finally:
                index.overlap = overlap
    return selected


class CrossUpgradeWarmStateBundleV3:
    """Exports and restores serving state independently of the KV ABI."""

    @staticmethod
    def export_bytes(
        *,
        auto_pin_detector: Any = None,
        turn_token_cache: Any = None,
        repo_span_corpus: Any = None,
        max_pins: int = 16,
        max_turn_entries: int = 128,
        max_spans_per_tenant: int = 64,
        hmac_secret: bytes | None = None,
        compress: bool = True,
    ) -> bytes:
        pins = _snapshot_pins(auto_pin_detector, _uint(max_pins, "pin limit"))
        turns = _snapshot_turns(turn_token_cache, _uint(max_turn_entries, "turn limit"))
        spans = _snapshot_spans(repo_span_corpus, _uint(max_spans_per_tenant, "span limit"))
        header = json.dumps(
            {
                "pins": [(p.name, p.prefix_hash, p.occurrences, len(p.token_ids)) for p in pins],
                "turns": [(_digest_hex(t.key_hex, 16), t.msg_count, len(t.token_ids)) for t in turns],
                "spans": [(s.tenant_id, len(s.token_ids)) for s in spans],
            },
            separators=(",", ":"), sort_keys=True,
        ).encode("ascii")
        body = b"".join([
            _U32.pack(len(header)), header,
            *(_pack_tokens(r.token_ids) for group in (pins, turns, spans) for r in group),
        ])
        flags = (_COMPRESSED if compress else 0) | (_SIGNED if hmac_secret is not None else 0)
        raw = _FRAME.pack(MAGIC_WARM_STATE, flags, len(body), zlib.crc32(body))
        raw += zlib.compress(body) if compress else body
        if hmac_secret is not None:
            raw += hmac.digest(hmac_secret, raw, "sha256")
        return raw

    @staticmethod
    def import_bytes(
        raw: bytes,
        *,
        auto_pin_detector: Any = None,
        turn_token_cache: Any = None,
        repo_span_corpus: Any = None,
        hmac_secret: bytes | None = None,
        max_uncompressed_bytes: int = _DEFAULT_MAX_BYTES,
    ) -> WarmStateImportSummary:
        """Fully validate the bundle before updating any destination cache.

        The summary counts queued pins, retained turn entries, and tenant spans
        replayed into the destination index (which may re-chunk larger spans).
        """
        limit = _uint(max_uncompressed_bytes, "uncompressed size limit", maximum=sys.maxsize - 1)
        pins, turns, spans = _decode_records(_checked_body(raw, hmac_secret, limit))
        restored_pins = _restore_pins(auto_pin_detector, pins)
        restored_turns = _restore_turns(turn_token_cache, turns)
        restored_spans = _restore_spans(repo_span_corpus, spans)
        return WarmStateImportSummary(
            pins_restored=len(restored_pins),
            turn_entries_restored=len(restored_turns),
            tenant_spans_restored=len(restored_spans),
            total_tokens_restored=sum(
                len(r.token_ids) for group in (restored_pins, restored_turns, restored_spans) for r in group
            ),
            replay_pin_queue=tuple((p.name, p.token_ids) for p in restored_pins),
        )

    @staticmethod
    def inspect_bytes(
        raw: bytes,
        *,
        hmac_secret: bytes | None = None,
        max_uncompressed_bytes: int = _DEFAULT_MAX_BYTES,
    ) -> WarmStateImportSummary:
        """Validate HMAC, CRC32, and record schemas without mutating any cache."""
        limit = _uint(max_uncompressed_bytes, "uncompressed size limit", maximum=sys.maxsize - 1)
        pins, turns, spans = _decode_records(_checked_body(raw, hmac_secret, limit))
        return WarmStateImportSummary(
            pins_restored=len(pins),
            turn_entries_restored=len(turns),
            tenant_spans_restored=len(spans),
            total_tokens_restored=sum(
                len(r.token_ids) for group in (pins, turns, spans) for r in group
            ),
            replay_pin_queue=tuple((p.name, p.token_ids) for p in pins),
        )

    @classmethod
    def inspect_file(
        cls,
        path: Path | str,
        *,
        hmac_secret: bytes | None = None,
        max_uncompressed_bytes: int = _DEFAULT_MAX_BYTES,
    ) -> WarmStateImportSummary:
        limit = _uint(max_uncompressed_bytes, "uncompressed size limit", maximum=sys.maxsize - 1)
        max_wire_size = limit + (limit >> 12) + (limit >> 14) + (limit >> 25) + 13 + _FRAME.size + _TAG_SIZE
        with Path(path).open("rb") as stream:
            if os.fstat(stream.fileno()).st_size > max_wire_size:
                raise ValueError("warm-state file exceeds the size limit")
            raw = stream.read(min(max_wire_size + 1, sys.maxsize))
        if len(raw) > max_wire_size:
            raise ValueError("warm-state file exceeds the size limit")
        return cls.inspect_bytes(raw, hmac_secret=hmac_secret, max_uncompressed_bytes=limit)

    @classmethod
    def save_file(cls, path: Path | str, **kwargs: Any) -> None:
        """Write a private temporary file beside the destination, then replace it."""
        path = Path(path)
        data = cls.export_bytes(**kwargs)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            try:
                temp.write(data)
                temp.flush()
                os.fsync(temp.fileno())
                temp.close()
                os.replace(temp.name, path)
            finally:
                Path(temp.name).unlink(missing_ok=True)

    @classmethod
    def load_file(
        cls, path: Path | str, *, max_uncompressed_bytes: int = _DEFAULT_MAX_BYTES, **kwargs: Any
    ) -> WarmStateImportSummary:
        limit = _uint(max_uncompressed_bytes, "uncompressed size limit", maximum=sys.maxsize - 1)
        # zlib's compressBound, plus the frame and optional tag.
        max_wire_size = limit + (limit >> 12) + (limit >> 14) + (limit >> 25) + 13 + _FRAME.size + _TAG_SIZE
        with Path(path).open("rb") as stream:
            if os.fstat(stream.fileno()).st_size > max_wire_size:
                raise ValueError("warm-state file exceeds the size limit")
            raw = stream.read(min(max_wire_size + 1, sys.maxsize))
        if len(raw) > max_wire_size:
            raise ValueError("warm-state file exceeds the size limit")
        return cls.import_bytes(raw, max_uncompressed_bytes=limit, **kwargs)
