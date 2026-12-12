"""Tier-3 local-NVMe / disk KV slab store + warm-restart manifest for the Inkling 2 Small v3 v5p-8 engine.

Tier-1 is TPU HBM3, Tier-2 is host DDR5 (``TieredKVManagerV3``). This module is Tier-3:
an ``LMCache``/``Mooncake``-style content-addressed store on local NVMe so

  * warm DDR5 pages that outlive ``ttl_warm_s`` can spill to disk instead of being dropped, and
  * a server restart (deploy / Spot preemption / binary upgrade) reloads hot system prefixes
    and parked multi-turn contexts in ``< 2s`` with zero cold prefill.

File format for pages (``*.kvp``)::

    +0   magic b"TKVP3\\x00\\x00\\x00\\x01"  (8 bytes)
    +8   uint32 little-endian header length N
    +12  UTF-8 JSON header (N bytes)
    ...  raw tensor bytes (offsets relative to the tensor region start)
    ...  serialized boundary snapshot (JSON, ``snapshot_len`` bytes) if present
    end  uint32 little-endian zlib crc32 of every preceding byte

JSON payloads (metadata & snapshot payloads) use a small base64-of-raw-bytes encoding
(:func:`_encode_value` / :func:`_decode_value`) — never pickle.
"""

from __future__ import annotations

import base64
import json
import math
import os
import struct
import sys
import threading
import time
import zlib
from collections import deque
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    from torad_tpu.cache.offload.tiers import TieredKVManagerV3

import numpy as np

try:
    import ml_dtypes

    BF16 = ml_dtypes.bfloat16
    _INT4 = ml_dtypes.int4
except ImportError:  # pragma: no cover - ml_dtypes is a hard repo dependency
    BF16 = np.uint16
    _INT4 = np.int8

from torad_tpu.cache.prefix.pages import BoundarySnapshot
from torad_tpu.cache.offload.format import (
    KVPage,
    KV_FORMAT_FIELDS,
    KV_MODE_K8V4_FOR,
    kv_format_from_kwargs,
    pack_int4_nibbles,
    pack_kv_scales_1x,
    unpack_int4_nibbles,
)

MAGIC = b"TKVP3\x00\x00\x01"
MANIFEST_MAGIC = b"TKWM3\x00\x00\x01"
_MAX_HEADER = 16 * 1024 * 1024

__all__ = [
    "MAGIC",
    "MANIFEST_MAGIC",
    "NVMeKVTierV3",
    "WarmRestartCacheManifestV3",
    "save_warm_restart_manifest",
    "load_warm_restart_manifest",
    "restore_into_tiered_and_prefix_cache",
]


# ---------------------------------------------------------------------------
# dtype helpers
# ---------------------------------------------------------------------------


def _is_int4_dtype(dtype) -> bool:
    return "int4" in str(np.dtype(dtype)) or "int4" in str(dtype)


def _dtype_from_name(name: str):
    if name == "bfloat16":
        return BF16
    if name == "int4":
        return _INT4
    return np.dtype(name)


def _dtype_name(dtype) -> str:
    return str(np.dtype(dtype))


def _contiguous(arr) -> np.ndarray:
    a = np.asarray(arr)
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a)
    return a


# ---------------------------------------------------------------------------
# Generic value codec (JSON + base64 blobs; never pickle)
# ---------------------------------------------------------------------------

def _encode_ndarray(arr: np.ndarray) -> dict:
    a = _contiguous(arr)
    return {
        "t": "ndarray",
        "dtype": _dtype_name(a.dtype),
        "shape": list(a.shape),
        "b64": base64.b64encode(a.tobytes()).decode("ascii"),
    }


def _decode_ndarray(node: dict) -> np.ndarray:
    dtype = _dtype_from_name(node["dtype"])
    arr = np.frombuffer(base64.b64decode(node["b64"]), dtype=dtype)
    return arr.reshape(tuple(int(s) for s in node["shape"])).copy()


def _encode_value(obj: Any) -> Any:
    if obj is None:
        return {"t": "none"}
    if isinstance(obj, bool):
        return {"t": "bool", "v": obj}
    if isinstance(obj, int):
        return {"t": "int", "v": obj}
    if isinstance(obj, float):
        return {"t": "float", "v": obj}
    if isinstance(obj, str):
        return {"t": "str", "v": obj}
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return {"t": "bytes", "b64": base64.b64encode(bytes(obj)).decode("ascii")}
    if isinstance(obj, np.ndarray):
        return _encode_ndarray(obj)
    if isinstance(obj, np.generic):
        arr = np.asarray(obj)
        return {"t": "npscalar", **_encode_ndarray(arr.reshape(()))}
    if isinstance(obj, BoundarySnapshot):
        return {
            "t": "boundary_snapshot",
            "boundary_tokens": int(obj.boundary_tokens),
            "swa_state": _encode_value(obj.swa_state),
            "conv_state": _encode_value(obj.conv_state),
            "dspark_state": _encode_value(obj.dspark_state),
        }
    if hasattr(obj, "__dataclass_fields__"):
        # Dataclasses such as SubPageTailSnapshot / ParkedTurnEntry: encode field dict.
        fields = {f: _encode_value(getattr(obj, f)) for f in obj.__dataclass_fields__}
        return {"t": "dataclass", "cls": type(obj).__qualname__, "fields": fields}
    if isinstance(obj, tuple):
        return {"t": "tuple", "items": [_encode_value(x) for x in obj]}
    if isinstance(obj, list):
        return {"t": "list", "items": [_encode_value(x) for x in obj]}
    if isinstance(obj, dict):
        return {"t": "dict", "items": [[_encode_value(k), _encode_value(v)] for k, v in obj.items()]}
    raise TypeError(f"cannot serialize value of type {type(obj).__name__}")


def _decode_value(node: Any) -> Any:
    if not isinstance(node, dict):
        raise ValueError("corrupt payload: expected object node")
    t = node.get("t")
    if t == "none":
        return None
    if t == "bool":
        return bool(node["v"])
    if t == "int":
        return int(node["v"])
    if t == "float":
        return float(node["v"])
    if t == "str":
        return str(node["v"])
    if t == "bytes":
        return base64.b64decode(node["b64"])
    if t == "ndarray":
        return _decode_ndarray(node)
    if t == "npscalar":
        return _decode_ndarray({**node, "shape": []}).reshape(()).item()
    if t == "tuple":
        return tuple(_decode_value(x) for x in node["items"])
    if t == "list":
        return [_decode_value(x) for x in node["items"]]
    if t == "dict":
        return {_decode_value(k): _decode_value(v) for k, v in node["items"]}
    if t == "boundary_snapshot":
        return BoundarySnapshot(
            swa_state=_decode_value(node["swa_state"]),
            conv_state=_decode_value(node["conv_state"]),
            dspark_state=_decode_value(node["dspark_state"]),
            boundary_tokens=int(node["boundary_tokens"]),
        )
    if t == "dataclass":
        cls_name = node.get("cls")
        fields = {k: _decode_value(v) for k, v in node["fields"].items()}
        return _reconstruct_dataclass(cls_name, fields)
    raise ValueError(f"corrupt payload: unknown node type {t!r}")


def _reconstruct_dataclass(cls_name: str, fields: dict) -> Any:
    if cls_name in ("SubPageTailSnapshot",):
        from torad_tpu.cache.prefix.entries import SubPageTailSnapshot

        boundary = fields["boundary_snapshot"]
        return SubPageTailSnapshot(
            k_tail=fields["k_tail"],
            v_tail=fields["v_tail"],
            k_sc_tail=fields["k_sc_tail"],
            v_sc_tail=fields["v_sc_tail"],
            tail_tokens=fields["tail_tokens"],
            total_tokens=int(fields["total_tokens"]),
            boundary_snapshot=boundary,
            dspark_k_tail=fields.get("dspark_k_tail"),
            dspark_v_tail=fields.get("dspark_v_tail"),
            dspark_k_sc_tail=fields.get("dspark_k_sc_tail"),
            dspark_v_sc_tail=fields.get("dspark_v_sc_tail"),
            v_means_rot=fields.get("v_means_rot"),
        )
    # Unknown dataclass: return the field dict (typed consumers will rebuild it).
    return fields


def _json_blob(obj: Any) -> bytes:
    return json.dumps(_encode_value(obj), separators=(",", ":")).encode("utf-8")


def _parse_json_blob(raw: bytes) -> Any:
    return _decode_value(json.loads(raw.decode("utf-8")))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.{threading.get_native_id()}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _write_file(path: Path, header: dict, body: bytes, snapshot: bytes | None) -> int:
    header["snapshot_len"] = len(snapshot) if snapshot else 0
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if snapshot:
        body = body + snapshot
    file_bytes = MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + body
    file_bytes += struct.pack("<I", _crc32(file_bytes))
    _atomic_write(path, file_bytes)
    return len(file_bytes)


def _write_file_size(header: dict, body: bytes, snapshot: bytes | None) -> int:
    """Bytes the file would occupy (used for pre-write capacity checks)."""
    h = dict(header)
    h["snapshot_len"] = len(snapshot) if snapshot else 0
    header_bytes = json.dumps(h, separators=(",", ":")).encode("utf-8")
    body_len = len(body) + (len(snapshot) if snapshot else 0)
    return len(MAGIC) + 4 + len(header_bytes) + body_len + 4


def _read_file(path: Path) -> tuple[dict, bytes, bytes]:
    raw = path.read_bytes()
    if len(raw) < len(MAGIC) + 4 + 4 or raw[: len(MAGIC)] != MAGIC:
        raise ValueError("bad magic")
    (hlen,) = struct.unpack_from("<I", raw, len(MAGIC))
    if hlen > _MAX_HEADER:
        raise ValueError("header too large")
    header_start = len(MAGIC) + 4
    header_end = header_start + hlen
    if len(raw) < header_end + 4:
        raise ValueError("truncated header")
    header = json.loads(raw[header_start:header_end].decode("utf-8"))
    (stored_crc,) = struct.unpack_from("<I", raw, len(raw) - 4)
    if _crc32(raw[:-4]) != stored_crc:
        raise ValueError("crc32 mismatch")
    body_region = raw[header_end:-4]
    snap_len = int(header.get("snapshot_len", 0))
    tensor_len = len(body_region) - snap_len
    if tensor_len < 0:
        raise ValueError("snapshot longer than file")
    return header, body_region[:tensor_len], body_region[tensor_len:]


# ---------------------------------------------------------------------------
# NVMeKVTierV3 — Tier-3 content-addressed disk store
# ---------------------------------------------------------------------------


def _check_hash(page_hash: bytes) -> bytes:
    if not isinstance(page_hash, bytes) or not page_hash:
        raise ValueError("page_hash must be non-empty bytes")
    return page_hash


def _as_boundary_snapshot(snapshot: Any) -> BoundarySnapshot | None:
    if snapshot is None:
        return None
    if isinstance(snapshot, BoundarySnapshot):
        return snapshot
    to_bs = getattr(snapshot, "to_boundary_snapshot", None)
    if callable(to_bs):
        return to_bs()
    raise TypeError(f"snapshot must be a BoundarySnapshot, got {type(snapshot).__name__}")


class NVMeKVTierV3:
    """Thread-safe content-addressed NVMe/disk store for Tier-3 KV pages.

    Pages are addressed by a caller-owned hash (chained SHA-256, same scheme as the
    Tier-2 manager). Files are written atomically (temp file + ``os.replace``) with a
    CRC32 trailer; a truncated or corrupt file is quarantined (unlinked) on read and
    ``None`` is returned rather than raising.
    """

    def __init__(
        self,
        root_dir: str | Path,
        *,
        max_disk_bytes: int = 256 * 1024**3,
        ttl_cold_s: float | None = 86400.0,
        async_workers: int = 2,
        max_pending_writes: int = 256,
        clock: Any = time.monotonic,
        kv_descriptor: dict | None = None,
        kv_mode: str | None = None,
        fwht_rotated: bool = False,
        int4_codec: str = "nibble",
        scale_layout: str = "1x",
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.max_disk_bytes = int(max_disk_bytes)
        if self.max_disk_bytes <= 0:
            raise ValueError("max_disk_bytes must be positive")
        self.ttl_cold_s = None if ttl_cold_s is None else float(ttl_cold_s)
        self._clock = clock
        if kv_descriptor is not None:
            self.kv_descriptor = dict(kv_descriptor)
        else:
            self.kv_descriptor = kv_format_from_kwargs(
                kv_mode, fwht_rotated, int4_codec, scale_layout, kv_dtype_fallback="int8"
            )
        self._lock = threading.RLock()
        # Serialize publication/deletion, not fsync or metadata reads.
        self._publish_lock = threading.Lock()
        self._index: dict[bytes, dict] = {}
        self._disk_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._ttl_evictions = 0
        self._corrupt = 0
        self._async_done = 0
        self._write_errors = 0
        self._format_mismatches = 0
        self._async_cv = threading.Condition()
        self._async_pending = 0
        self._max_pending_writes = int(max_pending_writes)
        if self._max_pending_writes < 1:
            raise ValueError("max_pending_writes must be positive")
        self._pending: deque = deque()
        self._closed = False
        self._load_index()
        self._workers: list[threading.Thread] = []
        for i in range(max(1, int(async_workers))):
            t = threading.Thread(target=self._worker, name=f"nvme-kv-writer-{i}", daemon=True)
            t.start()
            self._workers.append(t)

    def _stamp_page_format(self, page: KVPage) -> None:
        """Validate a page's descriptor against this store and stamp it in place."""
        for fname in KV_FORMAT_FIELDS:
            pval = getattr(page, fname)
            expected = self.kv_descriptor[fname]
            if pval is None:
                setattr(page, fname, expected)
            elif pval != expected:
                raise ValueError(
                    f"KV page {fname} mismatch: store expects {expected!r}, page carries {pval!r}"
                )

    # ------------------------------------------------------------------ paths
    def _path(self, page_hash: bytes) -> Path:
        shard = self.root_dir / page_hash[:1].hex()
        return shard / f"{page_hash.hex()}.kvp"

    # ------------------------------------------------------------------ index
    def _load_index(self) -> None:
        persisted: dict[str, dict] = {}
        idx_path = self.root_dir / "index.json"
        if idx_path.exists():
            try:
                payload = json.loads(idx_path.read_text())
                pages = payload.get("pages", {})
                if isinstance(pages, dict):
                    persisted = pages
            except Exception:
                persisted = {}
        now_mono, now_wall = float(self._clock()), time.time()
        for path in sorted(self.root_dir.rglob("*.kvp")):
            try:
                page_hash = bytes.fromhex(path.stem)
            except ValueError:
                continue
            try:
                header, size, mtime = self._scan_header(path)
            except Exception:
                # Corrupt file found while scanning: quarantine it now.
                self._quarantine(path, page_hash)
                continue
            persisted_for = persisted.get(page_hash.hex(), {})
            # The index can carry a later touch, but can also predate a replacement.
            saved_epochs = [header.get("wall_access_epoch_s")]
            if isinstance(persisted_for, dict):
                saved_epochs.append(persisted_for.get("wall_access_epoch_s"))
            wall_access = max(
                (stamp for stamp in saved_epochs if type(stamp) in (int, float) and math.isfinite(stamp)),
                default=mtime,
            )
            self._index[page_hash] = {
                "bytes": size,
                "last_access": now_mono - max(0.0, now_wall - wall_access),
                "wall_access_epoch_s": wall_access,
                "boundary_tokens": int(header.get("boundary_tokens", 0)),
                "has_snapshot": bool(header.get("snapshot_len", 0)),
            }
            self._disk_bytes += size

    def _scan_header(self, path: Path) -> tuple[dict, int, float]:
        stat = path.stat()
        size = stat.st_size
        with open(path, "rb") as f:
            raw = f.read(min(size, _MAX_HEADER + 16))
        if len(raw) < len(MAGIC) + 8 or raw[: len(MAGIC)] != MAGIC:
            raise ValueError("bad magic")
        (hlen,) = struct.unpack_from("<I", raw, len(MAGIC))
        if hlen > _MAX_HEADER or len(raw) < len(MAGIC) + 4 + hlen:
            raise ValueError("bad header")
        header = json.loads(raw[len(MAGIC) + 4 : len(MAGIC) + 4 + hlen].decode("utf-8"))
        return header, size, stat.st_mtime

    def persist_index(self) -> None:
        with self._lock:
            payload = {
                "version": 1,
                "pages": {
                    h.hex(): dict(entry) for h, entry in self._index.items()
                },
            }
            encoded = json.dumps(payload).encode("utf-8")
        _atomic_write(self.root_dir / "index.json", encoded)

    # ---------------------------------------------------------------- internal
    def _quarantine(self, path: Path, page_hash: bytes | None = None, *, observed=None) -> None:
        with self._publish_lock:
            with self._lock:
                if page_hash is not None and self._index.get(page_hash) is not observed:
                    return  # A writer replaced the file while it was being read.
            try:
                path.unlink(missing_ok=True)
            except OSError:
                return
            with self._lock:
                if page_hash is not None and self._index.get(page_hash) is observed:
                    self._forget_locked(page_hash)
                self._corrupt += 1

    def _touch(self, page_hash: bytes) -> None:
        entry = self._index.get(page_hash)
        if entry is not None:
            entry["last_access"] = float(self._clock())
            entry["wall_access_epoch_s"] = time.time()

    def _forget_locked(self, page_hash: bytes) -> bool:
        entry = self._index.pop(page_hash, None)
        if entry is None:
            return False
        self._disk_bytes -= entry["bytes"]
        return True

    def _build_file(self, page: KVPage, snapshot: BoundarySnapshot | None, boundary_tokens: int):
        norm = page.as_numpy()
        k = _contiguous(norm.k)
        v = _contiguous(norm.v)
        tensors = {}
        header: dict[str, Any] = {"version": 1, "boundary_tokens": int(boundary_tokens)}

        def store_kv(name: str, arr: np.ndarray):
            if _is_int4_dtype(arr.dtype):
                header[f"{name}_dtype"] = "int4"  # logical dtype
                return pack_int4_nibbles(arr)
            header[f"{name}_dtype"] = _dtype_name(arr.dtype)
            return arr

        k = store_kv("k", k)
        v = store_kv("v", v)

        def store_scales(name: str, arr: np.ndarray, kv_ndim: int, page_len: int):
            a = np.asarray(arr)
            if a.ndim == kv_ndim:
                if a.shape[-2] * a.shape[-1] == page_len:
                    a = a.reshape(*a.shape[:-2], page_len)
                else:  # replicated 8x scales -> 1x
                    a = pack_kv_scales_1x(a, verify=False)
            a = _contiguous(a)
            header[f"{name}_dtype"] = _dtype_name(a.dtype)
            return a

        k_sc = store_scales("k_scales", norm.k_scales, k.ndim, int(k.shape[-2]))
        v_sc = store_scales("v_scales", norm.v_scales, v.ndim, int(v.shape[-2]))

        if self.kv_descriptor["kv_mode"] == KV_MODE_K8V4_FOR:
            header["kv_dtype"] = KV_MODE_K8V4_FOR
        else:
            header["kv_dtype"] = "int4" if header["k_dtype"] == "int4" else "int8"
        header["scales_deduped"] = bool(np.asarray(norm.k_scales).ndim == k.ndim)
        header["int4_packed"] = (header["k_dtype"] == "int4") or (header["v_dtype"] == "int4")

        body = bytearray()
        tensor_meta = []
        offset = 0
        tensor_pairs: list[tuple[str, np.ndarray]] = [
            ("k", k),
            ("v", v),
            ("k_scales", k_sc),
            ("v_scales", v_sc),
        ]
        if norm.v_means_rot is not None:
            vm = np.asarray(norm.v_means_rot)
            if vm.ndim == k.ndim and vm.shape[-2] == 8:
                vm = pack_kv_scales_1x(vm, verify=False)
            vm = _contiguous(vm)
            header["v_means_rot_dtype"] = _dtype_name(vm.dtype)
            header["v_means_rot_shape"] = list(vm.shape)
            tensor_pairs.append(("v_means_rot", vm))
        elif self.kv_descriptor["kv_mode"] == KV_MODE_K8V4_FOR:
            raise ValueError("k8v4_for NVMe KV page requires v_means_rot")
        if (
            norm.dspark_k is not None
            and norm.dspark_v is not None
            and norm.dspark_k_scales is not None
            and norm.dspark_v_scales is not None
        ):
            dk = _contiguous(np.asarray(norm.dspark_k, dtype=np.int8))
            dv = _contiguous(np.asarray(norm.dspark_v, dtype=np.int8))
            dks = store_scales("dspark_k_scales", norm.dspark_k_scales, dk.ndim, int(dk.shape[-2]))
            dvs = store_scales("dspark_v_scales", norm.dspark_v_scales, dv.ndim, int(dv.shape[-2]))
            tensor_pairs.extend(
                [
                    ("dspark_k", dk),
                    ("dspark_v", dv),
                    ("dspark_k_scales", dks),
                    ("dspark_v_scales", dvs),
                ]
            )
        for name, arr in tensor_pairs:
            data = arr.tobytes()
            tensor_meta.append(
                {
                    "name": name,
                    "dtype": _dtype_name(arr.dtype),
                    "shape": list(arr.shape),
                    "offset": offset,
                    "nbytes": len(data),
                }
            )
            body += data
            offset += len(data)
        header["k_shape"] = tensor_meta[0]["shape"]
        header["v_shape"] = tensor_meta[1]["shape"]
        header["k_scales_shape"] = tensor_meta[2]["shape"]
        header["v_scales_shape"] = tensor_meta[3]["shape"]
        header["tensors"] = tensor_meta
        snap = _json_blob(snapshot) if snapshot is not None else None
        header["has_snapshot"] = snap is not None
        for fname, fval in self.kv_descriptor.items():
            header[fname] = fval
        header["wall_access_epoch_s"] = int(time.time())
        return header, bytes(body), snap

    def _store_prepared(
        self,
        page_hash: bytes,
        header: dict,
        body: bytes,
        snapshot: bytes | None,
        boundary_tokens: int,
    ) -> int:
        expected_size = _write_file_size(header, body, snapshot)
        if expected_size > self.max_disk_bytes:
            raise ValueError("page exceeds max_disk_bytes")
        path = self._path(page_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_suffix(f".stage-{threading.get_native_id()}")
        try:
            # Workers can write and fsync independently; the index remains available.
            size = _write_file(staged, header, body, snapshot)
            with self._publish_lock:
                with self._lock:
                    old = self._index.get(page_hash)
                    if old is not None and (snapshot is None or old["has_snapshot"]):
                        self._touch(page_hash)
                        return int(old["bytes"])
                    old_bytes = old["bytes"] if old is not None else 0
                    victims: list[bytes] = []
                    projected = self._disk_bytes - old_bytes + size
                    if projected > self.max_disk_bytes:
                        candidates = sorted(
                            (h for h in self._index if h != page_hash),
                            key=lambda h: self._index[h]["last_access"],
                        )
                        for victim in candidates:
                            if projected <= self.max_disk_bytes:
                                break
                            projected -= self._index[victim]["bytes"]
                            victims.append(victim)
                        if projected > self.max_disk_bytes:
                            raise ValueError("page exceeds max_disk_bytes")
                os.replace(staged, path)
                removed_victims: list[bytes] = []
                for victim in victims:
                    with suppress(OSError):
                        self._path(victim).unlink(missing_ok=True)
                        removed_victims.append(victim)
                wall_access = header["wall_access_epoch_s"]
                with self._lock:
                    self._forget_locked(page_hash)
                    for victim in removed_victims:
                        self._forget_locked(victim)
                    self._evictions += len(removed_victims)
                    self._index[page_hash] = {
                        "bytes": size,
                        "last_access": float(self._clock()) - max(0.0, time.time() - wall_access),
                        "wall_access_epoch_s": wall_access,
                        "boundary_tokens": int(boundary_tokens),
                        "has_snapshot": bool(header.get("has_snapshot")),
                    }
                    self._disk_bytes += size
        finally:
            with suppress(OSError):
                staged.unlink(missing_ok=True)
        return size

    # -------------------------------------------------------------------- public
    def put_page(
        self,
        page_hash: bytes,
        page: KVPage,
        *,
        snapshot: BoundarySnapshot | None = None,
        boundary_tokens: int = 0,
    ) -> int:
        """Store ``page`` under ``page_hash``. Returns the stored file size in bytes.

        Deduplicates by hash: if the page is already on disk and no new snapshot
        needs to be attached, the existing file is kept (returns its size). Passing a
        ``snapshot`` when the on-disk copy lacks one rewrites the file with the
        snapshot attached.
        """
        h = _check_hash(page_hash)
        snap = _as_boundary_snapshot(snapshot)
        self._stamp_page_format(page)
        with self._lock:
            existing = self._index.get(h)
            if existing is not None and (snap is None or existing.get("has_snapshot")):
                self._touch(h)
                return int(existing["bytes"])
        header, body, snap_bytes = self._build_file(page, snap, boundary_tokens)
        return self._store_prepared(h, header, body, snap_bytes, boundary_tokens)

    def put_page_async(
        self,
        page_hash: bytes,
        page: KVPage,
        *,
        snapshot: BoundarySnapshot | None = None,
        boundary_tokens: int = 0,
    ) -> int:
        """Enqueue an async write; returns the expected file size in bytes.

        Serialize eagerly (consistent snapshot of the tensor state), then hand the
        bytes to the writer pool. Raises `BufferError` when no write slot is
        available. Use :meth:`flush` to wait for completion.
        """
        h = _check_hash(page_hash)
        self._stamp_page_format(page)
        with self._async_cv:
            if self._closed:
                raise RuntimeError("NVMeKVTierV3 is closed")
            if self._async_pending >= self._max_pending_writes:
                raise BufferError("NVMe KV write queue is full")
            self._async_pending += 1
        enqueued = False
        try:
            snap = _as_boundary_snapshot(snapshot)
            with self._lock:
                existing = self._index.get(h)
                if existing is not None and (snap is None or existing["has_snapshot"]):
                    self._touch(h)
                    return int(existing["bytes"])
            header, body, snap_bytes = self._build_file(page, snap, boundary_tokens)
            size = _write_file_size(header, body, snap_bytes)
            with self._async_cv:
                self._pending.append((h, header, body, snap_bytes, boundary_tokens))
                enqueued = True
                self._async_cv.notify_all()
            return size
        finally:
            if not enqueued:
                with self._async_cv:
                    self._async_pending -= 1
                    self._async_cv.notify_all()

    def _worker(self) -> None:
        while True:
            with self._async_cv:
                while not self._pending:
                    if self._closed and not self._async_pending:
                        return
                    self._async_cv.wait()
                h, header, body, snap_bytes, boundary_tokens = self._pending.popleft()
            failed = False
            try:
                self._store_prepared(h, header, body, snap_bytes, boundary_tokens)
            except Exception as exc:
                failed = True
                if sys.stderr is not None:
                    print(
                        f"[nvme_kv] async write failed for {h.hex()[:16]}: "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
            finally:
                # The reservation includes the serialized buffers, even while writing.
                del header, body, snap_bytes
                with self._async_cv:
                    self._async_pending -= 1
                    self._async_done += 1
                    self._write_errors += int(failed)
                    self._async_cv.notify_all()

    def flush(self, timeout: float | None = None) -> bool:
        """Wait until all queued async writes complete. Returns False on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._async_cv:
            while self._async_pending:
                if deadline is None:
                    self._async_cv.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._async_cv.wait(remaining)
            return True

    def close(self) -> None:
        with self._async_cv:
            self._closed = True
            self._async_cv.notify_all()
        for t in self._workers:
            t.join()
        self.persist_index()

    def __enter__(self) -> "NVMeKVTierV3":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _format_matches(self, header: dict) -> bool:
        for fname in KV_FORMAT_FIELDS:
            if header.get(fname) != self.kv_descriptor[fname]:
                return False
        return True

    def get_page(self, page_hash: bytes):
        """Read a page back. Returns ``(KVPage, boundary_snapshot | None, boundary_tokens)``.

        Returns ``None`` (and quarantines the file) when the file is missing,
        truncated or fails its CRC32 check.
        """
        h = _check_hash(page_hash)
        path = self._path(h)
        with self._lock:
            index_entry = self._index.get(h)
        if index_entry is None and not path.exists():
            with self._lock:
                self._misses += 1
            return None
        try:
            header, tensor_region, snap_bytes = _read_file(path)
        except FileNotFoundError:
            with self._publish_lock, self._lock:
                if self._index.get(h) is index_entry:
                    self._forget_locked(h)
                self._misses += 1
            return None
        except Exception:
            self._quarantine(path, h, observed=index_entry)
            with self._lock:
                self._misses += 1
            return None
        if not self._format_matches(header):
            with self._lock:
                self._format_mismatches += 1
                self._misses += 1
            return None
        tensors = {t["name"]: t for t in header.get("tensors", [])}
        base_names = {"k", "v", "k_scales", "v_scales"}
        dspark_names = {"dspark_k", "dspark_v", "dspark_k_scales", "dspark_v_scales"}
        opt_vm = {"v_means_rot"}
        valid_sets = (
            base_names,
            base_names | opt_vm,
            base_names | dspark_names,
            base_names | dspark_names | opt_vm,
        )
        if set(tensors) not in valid_sets or (
            self.kv_descriptor["kv_mode"] == KV_MODE_K8V4_FOR and "v_means_rot" not in tensors
        ):
            self._quarantine(path, h, observed=index_entry)
            with self._lock:
                self._misses += 1
            return None

        def _restore(name: str) -> np.ndarray:
            t = tensors[name]
            dtype = _dtype_from_name(t["dtype"])
            off, n = int(t["offset"]), int(t["nbytes"])
            return np.frombuffer(tensor_region[off : off + n], dtype=dtype).reshape(tuple(t["shape"])).copy()

        try:
            k = _restore("k")
            v = _restore("v")
            if header.get("k_dtype") == "int4":
                k = unpack_int4_nibbles(k, out_dtype=_INT4)
            if header.get("v_dtype") == "int4":
                v = unpack_int4_nibbles(v, out_dtype=_INT4)
            k_scales = _restore("k_scales")
            v_scales = _restore("v_scales")
            v_means_rot = _restore("v_means_rot") if "v_means_rot" in tensors else None
            has_ds = "dspark_k" in tensors
            dspark_k = _restore("dspark_k") if has_ds else None
            dspark_v = _restore("dspark_v") if has_ds else None
            dspark_k_scales = _restore("dspark_k_scales") if has_ds else None
            dspark_v_scales = _restore("dspark_v_scales") if has_ds else None
            snapshot = _parse_json_blob(snap_bytes) if snap_bytes else None
            snapshot = snapshot if isinstance(snapshot, BoundarySnapshot) else None
        except Exception:
            self._quarantine(path, h, observed=index_entry)
            with self._lock:
                self._misses += 1
            return None

        with self._lock:
            self._touch(h)
            self._hits += 1
        page = KVPage(
            k=k,
            v=v,
            k_scales=k_scales,
            v_scales=v_scales,
            dspark_k=dspark_k,
            dspark_v=dspark_v,
            dspark_k_scales=dspark_k_scales,
            dspark_v_scales=dspark_v_scales,
            v_means_rot=v_means_rot,
            kv_mode=header["kv_mode"],
            fwht_rotated=header["fwht_rotated"],
            int4_codec=header["int4_codec"],
            scale_layout=header["scale_layout"],
        )
        return page, snapshot, int(header.get("boundary_tokens", 0))

    def has_page(self, page_hash: bytes) -> bool:
        with self._lock:
            h = _check_hash(page_hash)
            return h in self._index

    def has_snapshot(self, page_hash: bytes) -> bool:
        """Thread-safe check whether an on-disk page includes a serialized BoundarySnapshot."""
        h = _check_hash(page_hash)
        with self._lock:
            entry = self._index.get(h)
            return bool(entry is not None and entry.get("has_snapshot"))

    def delete_page(self, page_hash: bytes) -> bool:
        h = _check_hash(page_hash)
        with self._publish_lock:
            self._path(h).unlink(missing_ok=True)
            with self._lock:
                return self._forget_locked(h)

    def sweep_ttl(self, now: float | None = None) -> list[bytes]:
        if self.ttl_cold_s is None:
            return []
        now = float(self._clock()) if now is None else float(now)
        with self._publish_lock:
            with self._lock:
                candidates = [h for h, e in self._index.items() if now - e["last_access"] > self.ttl_cold_s]
            removed: list[bytes] = []
            for h in candidates:
                try:
                    self._path(h).unlink(missing_ok=True)
                except OSError:
                    continue
                removed.append(h)
            if removed:
                with self._lock:
                    for h in removed:
                        self._forget_locked(h)
                    self._ttl_evictions += len(removed)
        return removed

    def stats(self) -> dict[str, Any]:
        with self._async_cv:
            async_done, pending, errors = self._async_done, self._async_pending, self._write_errors
        with self._lock:
            return {
                "pages_on_disk": len(self._index),
                "disk_bytes_used": self._disk_bytes,
                "max_disk_bytes": self.max_disk_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "ttl_evictions": self._ttl_evictions,
                "corrupt_files_quarantined": self._corrupt,
                "async_writes_completed": async_done,
                "async_writes_pending": pending,
                "write_errors": errors,
                "format_mismatches": self._format_mismatches,
            }


# ---------------------------------------------------------------------------
# Warm-restart manifest: persist pinned prefixes + parked turns across restarts
# ---------------------------------------------------------------------------

_MANIFEST_MAGIC = b"TKWM3\x00\x00\x01"


def _decompact(snapshot: Any) -> Any:
    """Decompress a CompactBoundarySnapshotV3 to BoundarySnapshot if needed."""
    if snapshot is not None and hasattr(snapshot, "to_boundary_snapshot"):
        return snapshot.to_boundary_snapshot()
    return snapshot


def _enc_snapshot(snapshot: Any):
    if snapshot is None:
        return None
    return _encode_value(_decompact(snapshot))


def _dec_snapshot(node):
    if node is None:
        return None
    return _decode_value(node)


class WarmRestartCacheManifestV3:
    """In-memory view of a warm-restart manifest persisted under ``<root>/warm_manifest/``.

    The manifest records, for every pinned system prefix and every parked turn:
    the token ids, hash chain, optional tail/boundary snapshots, and hit
    counters — everything needed to reconstruct the in-memory state after a
    server restart without re-prefilling. KV page bytes themselves live in the
    :class:`NVMeKVTierV3` store under the same ``root_dir``.
    """

    VERSION = 1

    def __init__(self) -> None:
        self.created_at = time.time()
        self.pinned_prefixes: list[dict] = []
        self.parked_turns: list[dict] = []

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": self.VERSION,
            "created_at": self.created_at,
            "pinned_prefixes": self.pinned_prefixes,
            "parked_turns": self.parked_turns,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WarmRestartCacheManifestV3":
        manifest = cls()
        manifest.created_at = float(data.get("created_at", 0.0))
        manifest.pinned_prefixes = list(data.get("pinned_prefixes", []))
        manifest.parked_turns = list(data.get("parked_turns", []))
        return manifest

    def save(self, root_dir: str | Path) -> int:
        path = Path(root_dir) / "warm_manifest" / "manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), separators=(",", ":")).encode("utf-8")
        framed = (
            _MANIFEST_MAGIC
            + struct.pack("<I", len(payload))
            + payload
            + struct.pack("<I", _crc32(_MANIFEST_MAGIC + struct.pack("<I", len(payload)) + payload))
        )
        _atomic_write(path, framed)
        return len(framed)

    @classmethod
    def load(cls, root_dir: str | Path) -> "WarmRestartCacheManifestV3":
        path = Path(root_dir) / "warm_manifest" / "manifest.json"
        raw = path.read_bytes()
        if raw[: len(_MANIFEST_MAGIC)] != _MANIFEST_MAGIC:
            raise ValueError("not a warm-restart manifest")
        (hlen,) = struct.unpack_from("<I", raw, len(_MANIFEST_MAGIC))
        header_start = len(_MANIFEST_MAGIC) + 4
        if hlen > len(raw) - header_start - 4:
            raise ValueError("bad manifest length")
        (stored_crc,) = struct.unpack_from("<I", raw, len(raw) - 4)
        if _crc32(raw[:-4]) != stored_crc:
            raise ValueError("manifest crc32 mismatch")
        payload = raw[header_start : header_start + hlen]
        return cls.from_dict(json.loads(payload))


def save_warm_restart_manifest(
    root_dir: str | Path,
    *,
    prefix_cache: Any = None,
    tiered_kv: TieredKVManagerV3 | None = None,
    nvme: NVMeKVTierV3 | None = None,
) -> dict[str, int]:
    """Persist pinned prefixes + parked turns (and their KV pages) under ``root_dir``.

    Pages referenced by pinned prefixes / parked turns are copied into the NVMe
    tier (under the same ``root_dir``) when ``tiered_kv`` is provided. Returns a
    small stats dict.
    """
    root = Path(root_dir)
    desc = getattr(tiered_kv, "kv_descriptor", None) if tiered_kv is not None else None
    store = nvme if nvme is not None else (NVMeKVTierV3(root, kv_descriptor=desc) if desc is not None else NVMeKVTierV3(root))
    with (nullcontext(store) if nvme is not None else store):
        return _save_warm_restart_manifest(root, prefix_cache, tiered_kv, store)


def _save_warm_restart_manifest(
    root: Path,
    prefix_cache: Any,
    tiered_kv: TieredKVManagerV3 | None,
    nvme: NVMeKVTierV3,
) -> dict[str, int]:
    manifest = WarmRestartCacheManifestV3()
    stats = {"pinned_prefixes": 0, "parked_turns": 0, "pages_written": 0, "missing_pages": 0}

    seen_pages: set[bytes] = set()

    def stash_page(page_hash: bytes) -> None:
        if page_hash in seen_pages:
            return
        seen_pages.add(page_hash)
        if tiered_kv is None:
            return
        page = tiered_kv.get_page(page_hash)
        if page is None:
            stats["missing_pages"] += 1
            return
        nvme.put_page(page_hash, page)
        stats["pages_written"] += 1

    if prefix_cache is not None:
        for pin in list(getattr(prefix_cache, "_pinned_prefixes", {}).values()):
            hashes = [bytes(h) for h in pin.page_hashes]
            tail_node = _enc_snapshot(getattr(pin, "tail_snapshot", None))
            manifest.pinned_prefixes.append(
                {
                    "name": pin.name,
                    "tokens": [int(t) for t in pin.tokens],
                    "total_tokens": int(pin.total_tokens),
                    "total_pages": int(pin.total_pages),
                    "page_hashes": [h.hex() for h in hashes],
                    "tail_snapshot": tail_node,
                    "hits": int(getattr(pin, "hits", 0)),
                    "created_at": float(getattr(pin, "created_at", 0.0)),
                }
            )
            for h in hashes:
                stash_page(h)
            stats["pinned_prefixes"] += 1

        for entry in list(getattr(prefix_cache, "_parked", {}).values()):
            hashes = [bytes(h) for h in entry.page_hashes]
            boundary = _enc_snapshot(_decompact(getattr(entry, "boundary_snapshot", None)))
            aligned = _enc_snapshot(_decompact(getattr(entry, "aligned_boundary_snapshot", None)))
            tail = _enc_snapshot(getattr(entry, "tail_snapshot", None))
            manifest.parked_turns.append(
                {
                    "turn_key": entry.key.hex(),
                    "page_hashes": [h.hex() for h in hashes],
                    "total_tokens": int(entry.total_tokens),
                    "full_pages": int(entry.full_pages),
                    "tail_tokens": [int(t) for t in entry.tail_tokens],
                    "tail_len": int(entry.tail_len),
                    "phys_pages": [int(p) for p in entry.phys_pages],
                    "boundary_snapshot": boundary,
                    "aligned_boundary_snapshot": aligned,
                    "tail_snapshot": tail,
                    "hits": int(getattr(entry, "hits", 0)),
                    "created_at": float(getattr(entry, "created_at", 0.0)),
                    "last_access": float(getattr(entry, "last_access", 0.0)),
                }
            )
            for h in hashes:
                stash_page(h)
            stats["parked_turns"] += 1

    stats["bytes_written"] = manifest.save(root)
    return stats


def load_warm_restart_manifest(root_dir: str | Path) -> WarmRestartCacheManifestV3:
    return WarmRestartCacheManifestV3.load(root_dir)


def restore_into_tiered_and_prefix_cache(
    root_dir: str | Path,
    *,
    tiered_kv: TieredKVManagerV3 | None = None,
    prefix_cache: Any = None,
    alloc_phys_page_fn: Callable[[], int] | None = None,
) -> dict[str, int]:
    """Reload a persisted warm-restart manifest after a server restart.

    KV pages referenced by the manifest are read from the NVMe tier and loaded
    into ``tiered_kv`` (host tier) when given, and/or into ``prefix_cache``
    (pinned prefixes re-pinned; parked turns re-registered) when given.
    ``alloc_phys_page_fn`` may supply phys page ids for the prefix cache; when
    absent, phys ids come from ``tiered_kv`` insertions or a local counter.
    """
    from torad_tpu.cache.prefix.entries import ParkedTurnEntry

    stats = {
        "tiered_pages": 0,
        "prefix_cache_pages": 0,
        "pinned_prefixes": 0,
        "parked_turns": 0,
        "missing_pages": 0,
    }
    root = Path(root_dir)
    manifest_path = root / "warm_manifest" / "manifest.json"
    if not manifest_path.exists():
        return stats
    manifest = load_warm_restart_manifest(root)

    desc = getattr(tiered_kv, "kv_descriptor", None) if tiered_kv is not None else None
    nvme = NVMeKVTierV3(root, kv_descriptor=desc) if desc is not None else NVMeKVTierV3(root)
    phys_counter = iter(range(1, 2**31))
    phys_of: dict[bytes, int] = {}
    try:
        needed = []
        for coll in (manifest.pinned_prefixes, manifest.parked_turns):
            for rec in coll:
                for h in rec["page_hashes"]:
                    hb = bytes.fromhex(h)
                    if hb not in phys_of:
                        phys_of[hb] = -1  # placeholder
                        needed.append(hb)

        for h in needed:
            got = nvme.get_page(h)
            if got is None:
                stats["missing_pages"] += 1
                continue
            page, _snapshot, boundary_tokens = got
            phys = None
            if tiered_kv is not None:
                phys = int(tiered_kv.insert_page(h, page, boundary_tokens=boundary_tokens))
                stats["tiered_pages"] += 1
            elif alloc_phys_page_fn is not None:
                phys = int(alloc_phys_page_fn())
            if phys is None:
                phys = next(phys_counter)
            phys_of[h] = phys
    finally:
        nvme.close()

    if prefix_cache is not None:
        def _insert_pages(hashes: list[str], aligned_snap) -> list[int]:
            phys_pages: list[int] = []
            parent = None
            for h_hex in hashes:
                h = bytes.fromhex(h_hex)
                phys = phys_of.get(h)
                if phys is None or phys < 0:
                    continue
                snap = aligned_snap if h_hex == hashes[-1] else None
                prefix_cache.insert_or_pin_page(parent, h, phys, snapshot=snap)
                phys_pages.append(phys)
                parent = h
                stats["prefix_cache_pages"] += 1
            return phys_pages

        for rec in manifest.pinned_prefixes:
            hashes = rec["page_hashes"]
            tail = _decode_value(rec["tail_snapshot"]) if rec.get("tail_snapshot") else None
            _insert_pages(hashes, None)
            prefix_cache.pin_prefix(
                rec["tokens"],
                tail_snapshot=tail,
                name=rec.get("name"),
            )
            stats["pinned_prefixes"] += 1

        for rec in manifest.parked_turns:
            hashes = rec["page_hashes"]
            aligned = _dec_snapshot(rec.get("aligned_boundary_snapshot"))
            phys_pages = _insert_pages(hashes, aligned)
            boundary = _dec_snapshot(rec.get("boundary_snapshot"))
            tail = _decode_value(rec["tail_snapshot"]) if rec.get("tail_snapshot") else None
            key = _token_key(rec)
            entry = ParkedTurnEntry(
                key=key,
                page_hashes=tuple(bytes.fromhex(h) for h in hashes),
                phys_pages=tuple(phys_pages),
                total_tokens=int(rec["total_tokens"]),
                full_pages=int(rec["full_pages"]),
                tail_tokens=tuple(int(t) for t in rec["tail_tokens"]),
                tail_len=int(rec["tail_len"]),
                boundary_snapshot=boundary,
                aligned_boundary_snapshot=aligned,
                tail_snapshot=tail,
                hits=int(rec.get("hits", 0)),
                created_at=float(rec.get("created_at", time.time())),
                last_access=float(rec.get("last_access", time.time())),
            )
            with prefix_cache._lock:
                prefix_cache._parked[key] = entry
                prefix_cache._parked_tail_bytes = int(
                    getattr(prefix_cache, "_parked_tail_bytes", 0)
                ) + entry.nbytes
                prefix_cache._pin_hashes_locked(entry.page_hashes, parked=True)
            stats["parked_turns"] += 1

    return stats


def _token_key(rec: dict) -> bytes:
    if "turn_key" in rec:
        key = bytes.fromhex(rec["turn_key"])
        if len(key) != 32:
            raise ValueError("invalid manifest turn key")
        return key

    # Legacy records may have explicit tokens; a subpage-only turn has all
    # its tokens in the tail. Older full-page records lack the full turn key.
    tokens = rec.get("tokens") or (rec.get("tail_tokens") if not rec["page_hashes"] else None)
    if tokens:
        import hashlib

        return hashlib.sha256(np.ascontiguousarray(tokens, dtype="<i4").view(np.uint8)).digest()
    if rec["page_hashes"]:
        return bytes.fromhex(rec["page_hashes"][0])
    raise ValueError("manifest turn has no identity")
