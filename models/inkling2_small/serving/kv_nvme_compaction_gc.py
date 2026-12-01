"""Orphan collection and CRC-framed slab storage for host NVMe KV pages.

A slab contains MAGIC_KVPACK, then ordered frames (uint16 hash length, hash
bytes, uint64 payload length, uint32 CRC32, raw payload), then a checksummed
JSON offset index and its fixed-size trailer. Integers are little-endian.
The separate slabs/index.json manifest is the publication point: new slabs
are durable before it is replaced, and old files are removed only afterward.
"""

from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import json
from math import isfinite
from operator import index
import os
from pathlib import Path
import re
import stat
from struct import Struct
from tempfile import NamedTemporaryFile
import time
from typing import BinaryIO
from uuid import uuid4
import zlib


MAGIC_KVPACK: bytes = b"TKVPK3\x00\x01"
_FOOTER_MAGIC = b"TKVIDX3\x00"
_HASH_LEN = Struct("<H")
_FRAME = Struct("<QI")
_TRAILER = Struct("<8sQI")
_CHUNK_BYTES = 1024**2
_HEX = re.compile(r"(?:[0-9a-fA-F]{2})+")
_SLAB_NAME = re.compile(r"slab-[a-zA-Z0-9_-]+\.kvpack")
_TIER_TMP = re.compile(r"(?:\.kvp|index\.json)\.tmp[0-9]+\.[0-9]+$")


@dataclass(frozen=True)
class SlabEntryRef:
    slab_name: str
    offset: int
    length: int
    crc32: int


@dataclass(frozen=True)
class OrphanSweepResultV3:
    tmp_files_removed: int
    orphan_kvp_removed: int
    bytes_reclaimed: int


@dataclass(frozen=True)
class SlabCompactionResultV3:
    slab_path: Path | None
    packed_pages: int
    packed_bytes: int
    source_files_removed: int


@dataclass(frozen=True)
class _Source:
    page_hash: str
    path: Path
    entry: SlabEntryRef | None = None


def _hash_key(value: str) -> str:
    if _HEX.fullmatch(value) is None or len(value) > 2 * 65535:
        raise ValueError(f"invalid hexadecimal page hash: {value!r}")
    return value.lower()


def _validate_ref(ref: SlabEntryRef) -> None:
    if _SLAB_NAME.fullmatch(ref.slab_name) is None:
        raise ValueError(f"invalid slab name: {ref.slab_name!r}")
    if (
        index(ref.offset) < len(MAGIC_KVPACK) or index(ref.length) < 0
        or not 0 <= index(ref.crc32) <= 0xFFFFFFFF
    ):
        raise ValueError("invalid slab entry offset, length, or CRC32")


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _read_regular(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"not a regular file: {path}")
        yield stream, metadata


def _identity(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev, metadata.st_ino, metadata.st_size,
        metadata.st_mtime_ns, metadata.st_ctime_ns,
    )


def _unlink_if_unchanged(path: Path, metadata: os.stat_result) -> bool:
    try:
        if _identity(path.lstat()) != _identity(metadata):
            return False
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode("utf-8")


class NVMeKVStorageCompactorV3:
    """Maintain slab files independently of the legacy Tier-3 index.json.

    The caller owns liveness: pause legacy page writers while taking a live
    snapshot and sweeping/compacting its files. Readers must switch to the
    returned refs (or the durable slab index) when reclamation retires a slab.
    target_slab_bytes is a grouping target for callers; one explicitly ordered
    chain is stored in one slab even when larger.
    """

    def __init__(
        self,
        root_dir: Path | str,
        *,
        min_tmp_age_s: float = 60.0,
        target_slab_bytes: int = 64 * 1024**2,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.root_dir = Path(root_dir).absolute()
        self.target_slab_bytes = index(target_slab_bytes)
        if self.target_slab_bytes <= 0:
            raise ValueError("target_slab_bytes must be positive")
        if not isfinite(min_tmp_age_s) or min_tmp_age_s < 0:
            raise ValueError("min_tmp_age_s must be finite and non-negative")
        self._min_tmp_age_s = min_tmp_age_s
        self._clock = clock
        self._slabs = self.root_dir / "slabs"
        self._index_path = self._slabs / "index.json"

    @contextmanager
    def _maintenance(self):
        fd = os.open(
            self.root_dir / ".kvpack.lock",
            os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK,
            0o600,
        )
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("KV storage lock is not a regular file")
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _check_slab_directory(self) -> None:
        if not stat.S_ISDIR(self._slabs.lstat().st_mode):
            raise ValueError("slabs must be a real directory inside the cache root")

    @contextmanager
    def _publish(self, destination: Path):
        with NamedTemporaryFile(
            mode="w+b", prefix=".pkc-", suffix=".tmp", dir=destination.parent, delete=False
        ) as staged:
            try:
                yield staged
                staged.flush()
                os.fsync(staged.fileno())
                os.replace(staged.name, destination)
                _sync_directory(destination.parent)
            finally:
                Path(staged.name).unlink(missing_ok=True)

    def _read_index(self) -> dict[str, SlabEntryRef]:
        try:
            with _read_regular(self._index_path) as (stream, _):
                document = json.load(stream)
        except FileNotFoundError:
            return {}
        if document.get("version") != 1 or not isinstance(document.get("pages"), dict):
            raise ValueError("invalid KV slab index")
        entries = {key: SlabEntryRef(**row) for key, row in document["pages"].items()}
        for key, ref in entries.items():
            if _hash_key(key) != key:
                raise ValueError("non-canonical page hash in KV slab index")
            _validate_ref(ref)
        return entries

    def _publish_index(self, refs: Mapping[str, SlabEntryRef]) -> None:
        with self._publish(self._index_path) as staged:
            staged.write(_json_bytes({
                "version": 1,
                "pages": {key: asdict(ref) for key, ref in refs.items()},
            }))

    def sweep_orphans(self, live_page_hashes_hex: Collection[str]) -> OrphanSweepResultV3:
        """Remove expired staging files and unreferenced hexadecimal KV pages."""
        live = {_hash_key(key) for key in live_page_hashes_hex}
        if not self.root_dir.exists():
            return OrphanSweepResultV3(0, 0, 0)
        tmp_removed = orphan_removed = reclaimed = 0
        with self._maintenance():
            cutoff = self._clock() - self._min_tmp_age_s
            for directory, _, names in os.walk(self.root_dir, followlinks=False):
                for name in names:
                    path = Path(directory) / name
                    staging = name.endswith(".tmp") or _TIER_TMP.search(name) is not None
                    orphan = (
                        path.suffix == ".kvp" and _HEX.fullmatch(path.stem) is not None
                        and path.stem.lower() not in live
                    )
                    if not (staging or orphan):
                        continue
                    try:
                        metadata = path.lstat()
                    except FileNotFoundError:
                        continue
                    if not stat.S_ISREG(metadata.st_mode) or (staging and metadata.st_mtime >= cutoff):
                        continue
                    if _unlink_if_unchanged(path, metadata):
                        tmp_removed += int(staging)
                        orphan_removed += int(orphan)
                        reclaimed += metadata.st_size
        return OrphanSweepResultV3(tmp_removed, orphan_removed, reclaimed)

    def _write_slab(
        self, sources: Sequence[_Source]
    ) -> tuple[Path, dict[str, SlabEntryRef], dict[Path, os.stat_result]]:
        slab = self._slabs / f"slab-{uuid4().hex}.kvpack"
        refs: dict[str, SlabEntryRef] = {}
        source_metadata: dict[Path, os.stat_result] = {}
        with self._publish(slab) as destination:
            destination.write(MAGIC_KVPACK)
            for source in sources:
                ref, metadata = self._write_frame(destination, slab.name, source)
                refs[source.page_hash] = ref
                source_metadata[source.path] = metadata
            footer = _json_bytes({
                key: (ref.offset, ref.length, ref.crc32) for key, ref in refs.items()
            })
            destination.write(footer)
            destination.write(_TRAILER.pack(_FOOTER_MAGIC, len(footer), zlib.crc32(footer)))
        return slab, refs, source_metadata

    @staticmethod
    def _write_frame(
        destination: BinaryIO, slab_name: str, source: _Source
    ) -> tuple[SlabEntryRef, os.stat_result]:
        key = bytes.fromhex(source.page_hash)
        destination.write(_HASH_LEN.pack(len(key)))
        destination.write(key)
        with _read_regular(source.path) as (stream, metadata):
            entry = source.entry
            length = metadata.st_size if entry is None else entry.length
            if entry is not None:
                stream.seek(entry.offset)
            frame_start = destination.tell()
            destination.write(_FRAME.pack(length, 0))
            offset = destination.tell()
            remaining = length
            checksum = 0
            while remaining:
                data = stream.read(min(remaining, _CHUNK_BYTES))
                if not data:
                    raise ValueError(f"truncated payload for {source.page_hash}")
                checksum = zlib.crc32(data, checksum)
                destination.write(data)
                remaining -= len(data)
            if entry is not None and checksum != entry.crc32:
                raise ValueError(f"CRC32 mismatch for {source.page_hash}")
            if _identity(metadata) != _identity(os.fstat(stream.fileno())):
                raise ValueError(f"source changed while packing {source.path}")
            destination.seek(frame_start)
            destination.write(_FRAME.pack(length, checksum))
            destination.seek(offset + length)
        return SlabEntryRef(slab_name, offset, length, checksum), metadata

    def compact_kvp_files_into_slab(
        self,
        ordered_kvp_paths: Sequence[tuple[str, Path]],
        *,
        delete_sources_after_fsync: bool = True,
    ) -> tuple[SlabCompactionResultV3, dict[str, SlabEntryRef]]:
        """Copy an ordered chain, publish its index, then optionally remove its sources."""
        if not ordered_kvp_paths:
            return SlabCompactionResultV3(None, 0, 0, 0), {}

        sources = []
        seen_keys: set[str] = set()
        seen_paths: set[Path] = set()
        root = self.root_dir.resolve()
        for page_hash, path in ordered_kvp_paths:
            key = _hash_key(page_hash)
            path = Path(path)
            if path.is_symlink() or path.suffix != ".kvp":
                raise ValueError(f"source must be a regular .kvp file: {path}")
            path = path.resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"source is outside the cache root: {path}")
            if key in seen_keys or path in seen_paths:
                raise ValueError("duplicate page hash or path in compaction input")
            sources.append(_Source(key, path))
            seen_keys.add(key)
            seen_paths.add(path)

        with self._maintenance():
            self._slabs.mkdir(exist_ok=True)
            self._check_slab_directory()
            _sync_directory(self.root_dir)
            index_refs = self._read_index()
            slab, refs, metadata = self._write_slab(sources)
            self._publish_index(index_refs | refs)
            removed = 0
            if delete_sources_after_fsync:
                changed_dirs = set()
                for path, stamp in metadata.items():
                    if _unlink_if_unchanged(path, stamp):
                        removed += 1
                        changed_dirs.add(path.parent)
                for directory in changed_dirs:
                    _sync_directory(directory)
        return SlabCompactionResultV3(
            slab, len(refs), sum(ref.length for ref in refs.values()), removed
        ), refs

    def read_slab_entry(self, ref: SlabEntryRef) -> bytes:
        """Read one entry directly without walking the slab or loading its footer."""
        _validate_ref(ref)
        self._check_slab_directory()
        with _read_regular(self._slabs / ref.slab_name) as (stream, metadata):
            if stream.read(len(MAGIC_KVPACK)) != MAGIC_KVPACK:
                raise ValueError("invalid or truncated KV slab header")
            if ref.offset + ref.length > metadata.st_size:
                raise ValueError("truncated slab payload")
            stream.seek(ref.offset)
            payload = stream.read(ref.length)
        if len(payload) != ref.length:
            raise ValueError("truncated slab payload")
        if zlib.crc32(payload) != ref.crc32:
            raise ValueError("slab payload CRC32 mismatch")
        return payload

    def _read_footer(self, slab: Path) -> dict[str, SlabEntryRef]:
        with _read_regular(slab) as (stream, metadata):
            if stream.read(len(MAGIC_KVPACK)) != MAGIC_KVPACK:
                raise ValueError(f"invalid slab header: {slab.name}")
            trailer_at = metadata.st_size - _TRAILER.size
            if trailer_at < len(MAGIC_KVPACK):
                raise ValueError(f"truncated slab trailer: {slab.name}")
            stream.seek(trailer_at)
            magic, size, checksum = _TRAILER.unpack(stream.read(_TRAILER.size))
            footer_at = trailer_at - size
            if magic != _FOOTER_MAGIC or footer_at < len(MAGIC_KVPACK):
                raise ValueError(f"invalid slab trailer: {slab.name}")
            stream.seek(footer_at)
            footer = stream.read(size)
            if len(footer) != size or zlib.crc32(footer) != checksum:
                raise ValueError(f"slab footer CRC32 mismatch: {slab.name}")

        refs = {}
        cursor = len(MAGIC_KVPACK)
        for key, row in json.loads(footer).items():
            ref = SlabEntryRef(slab.name, *row)
            _validate_ref(ref)
            frame_size = _HASH_LEN.size + len(key) // 2 + _FRAME.size
            if _hash_key(key) != key or ref.offset != cursor + frame_size:
                raise ValueError(f"invalid slab footer entry: {key!r}")
            cursor = ref.offset + ref.length
            refs[key] = ref
        if cursor != footer_at:
            raise ValueError(f"slab footer does not cover the payload: {slab.name}")
        return refs

    def reclaim_dead_slabs(
        self, live_refs: Mapping[str, SlabEntryRef], *, max_dead_ratio: float = 0.5
    ) -> tuple[list[str], dict[str, SlabEntryRef]]:
        """Rewrite slabs above the dead payload-byte ratio and publish the new index."""
        if not isfinite(max_dead_ratio) or not 0 <= max_dead_ratio <= 1:
            raise ValueError("max_dead_ratio must be in [0, 1]")
        updated: dict[str, SlabEntryRef] = {}
        by_slab: dict[str, dict[str, SlabEntryRef]] = defaultdict(dict)
        for raw_key, ref in live_refs.items():
            key = _hash_key(raw_key)
            _validate_ref(ref)
            if key in updated:
                raise ValueError("duplicate page hash in live slab references")
            updated[key] = ref
            by_slab[ref.slab_name][key] = ref

        removed = []
        if not updated and not self._slabs.exists():
            return removed, updated
        with self._maintenance():
            self._check_slab_directory()
            current = self._read_index()
            slabs = {
                path.name: path for path in self._slabs.iterdir()
                if _SLAB_NAME.fullmatch(path.name) and stat.S_ISREG(path.lstat().st_mode)
            }
            if by_slab.keys() - slabs.keys():
                raise ValueError("live slab references point at missing slabs")

            for name, slab in sorted(slabs.items()):
                retained = by_slab.get(name)
                if not retained:
                    if max_dead_ratio < 1:
                        removed.append(name)
                    continue
                footer = self._read_footer(slab)
                if any(footer.get(key) != ref for key, ref in retained.items()):
                    raise ValueError(f"live slab reference disagrees with footer: {name}")
                total = sum(ref.length for ref in footer.values())
                live = sum(ref.length for ref in retained.values())
                if not total or (total - live) / total <= max_dead_ratio:
                    continue
                _, new_refs, _ = self._write_slab(
                    [_Source(key, slab, ref) for key, ref in footer.items() if key in retained]
                )
                updated.update(new_refs)
                removed.append(name)

            if removed or updated != current:
                self._publish_index(updated)
            for name in removed:
                slabs[name].unlink()
            if removed:
                _sync_directory(self._slabs)
        return removed, updated
