"""Transfer warm KV state between replicas without sending common prefix pages.

This endpoint owns the wire contract, not the network transport. The default
receiver registers physical IDs from its tier manager; callers with a separate
accelerator page allocator must supply a page materializer. Use a confidential,
authenticated transport in production: the optional HMAC authenticates the
bundle, but does not encrypt its tokens or cache data.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import math
import struct
import threading
import time
import uuid
import zlib
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Sequence

import ml_dtypes
import numpy as np

from models.inkling2_small.serving.compact_snapshot_and_autopin import (
    CompactBoundarySnapshotV3,
    CompactDSparkStateV3,
    CompactRingV3,
)
from models.inkling2_small.serving.nvme_kv_tier import _decode_value, _encode_value
from models.inkling2_small.serving.prefix_cache import (
    BoundarySnapshot,
    compute_page_hashes,
    estimate_payload_nbytes,
)
from models.inkling2_small.serving.session_parking import (
    SubPageTailSnapshot,
    TurnAwarePrefixCacheV3,
    _token_hash,
)
from models.inkling2_small.serving.tiered_kv_manager import (
    KVPage,
    KV_MODE_K8V4_FOR,
    TieredKVManagerV3,
    check_kv_format,
    pack_int4_nibbles,
    pack_kv_scales_1x,
    unpack_int4_nibbles,
)

MAGIC_BUNDLE = b"TKHND3\x00\x01"
_MAGIC_PAGE = b"TKVPG3\x00\x01"
_PAGE_HEADER = struct.Struct("<8sBBH")
_U32 = struct.Struct("<I")
_TAG_BYTES = 32
_MAX_PAGE_BYTES = 128 * 1024**2
_MAX_READY_TICKETS = 256
_REASONS = frozenset(("spot_drain", "disagg_prefill", "rebalance"))
_ARRAY_FIELDS = ("k", "v", "k_scales", "v_scales")
_TAIL_FIELDS = ("k_tail", "v_tail", "k_sc_tail", "v_sc_tail")
_DSPARK_TAIL_FIELDS = ("dspark_k_tail", "dspark_v_tail", "dspark_k_sc_tail", "dspark_v_sc_tail")
_INT4 = np.dtype(ml_dtypes.int4)
_BF16 = np.dtype(ml_dtypes.bfloat16)
_KV_DTYPES = {"int8": np.dtype("i1"), "uint8": np.dtype("u1"), "int4": _INT4}


class _CRCError(ValueError):
    pass


def _crc_payload(raw: memoryview, *, minimum: int) -> memoryview:
    if len(raw) < minimum + _U32.size:
        raise ValueError("truncated handoff frame")
    payload = raw[:-_U32.size]
    if zlib.crc32(payload) != _U32.unpack_from(raw, len(payload))[0]:
        raise _CRCError("handoff CRC32 mismatch")
    return payload


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")


def encode_kv_page_wire(page_hash: bytes, page: KVPage, *, compress_level: int = 0) -> bytes:
    """Frame one page, packing logical int4, optional FoR means, and byte-identical scale sublanes."""
    if not isinstance(page_hash, bytes) or not 1 <= len(page_hash) <= 255:
        raise ValueError("page hash must contain 1 to 255 bytes")
    k, v, k_sc, v_sc = (np.asarray(getattr(page, name)) for name in _ARRAY_FIELDS)
    if (
        k.ndim == 0 or v.ndim != k.ndim or k.shape[:-1] != v.shape[:-1]
        or k.dtype.name not in _KV_DTYPES or v.dtype.name not in _KV_DTYPES
        or not all(k.shape) or not all(v.shape)
    ):
        raise ValueError("incompatible K/V page tensors")
    k_shape, v_shape = k.shape, v.shape
    scale_prefix = k_shape[:-1]
    flags = 0
    scales = []
    for flag, sc in ((2, k_sc), (4, v_sc)):
        if sc.dtype != _BF16:
            raise ValueError("KV scales must use bfloat16")
        if sc.ndim == k.ndim and sc.shape[:-2] == scale_prefix[:-1] and sc.shape[-2] * sc.shape[-1] == scale_prefix[-1]:
            sc = sc.reshape(*scale_prefix)
        elif sc.shape == scale_prefix[:-1] + (8,) + scale_prefix[-1:] and sc.ndim == k.ndim:
            # Compare the bits, not bf16 values (NaN payloads and signed zero matter).
            lanes = sc.view(np.uint16)
            if not np.all(lanes == lanes[..., :1, :]):
                raise ValueError("KV scale sublanes are not byte-identical")
            sc = pack_kv_scales_1x(sc, verify=False)
            flags |= flag
        if sc.shape != scale_prefix:
            raise ValueError("incompatible KV scale tensor shape")
        scales.append(sc.astype(_BF16.newbyteorder("<"), copy=False))
    if k.dtype == _INT4:
        if k_shape[-1] % 2:
            raise ValueError("int4 K page width must be even")
        k = pack_int4_nibbles(k)
        k_dtype_name = "int4"
    else:
        k_dtype_name = k.dtype.name
    if v.dtype == _INT4:
        if v_shape[-1] % 2:
            raise ValueError("int4 V page width must be even")
        v = pack_int4_nibbles(v)
        v_dtype_name = "int4"
    else:
        v_dtype_name = v.dtype.name

    tensors: list[np.ndarray] = [k, v, *scales]
    dspark_shape: list[int] | None = None
    if (
        getattr(page, "dspark_k", None) is not None
        and getattr(page, "dspark_v", None) is not None
        and getattr(page, "dspark_k_scales", None) is not None
        and getattr(page, "dspark_v_scales", None) is not None
    ):
        dk = np.ascontiguousarray(np.asarray(page.dspark_k, dtype=np.int8))
        dv = np.ascontiguousarray(np.asarray(page.dspark_v, dtype=np.int8))
        dks = np.asarray(page.dspark_k_scales)
        dvs = np.asarray(page.dspark_v_scales)
        if dks.ndim == dk.ndim:
            if dks.shape[-2] * dks.shape[-1] == dk.shape[-2]:
                dks = dks.reshape(*dks.shape[:-2], dk.shape[-2])
            else:
                dks = pack_kv_scales_1x(dks, verify=False)
        if dvs.ndim == dv.ndim:
            if dvs.shape[-2] * dvs.shape[-1] == dv.shape[-2]:
                dvs = dvs.reshape(*dvs.shape[:-2], dv.shape[-2])
            else:
                dvs = pack_kv_scales_1x(dvs, verify=False)
        if dk.shape != dv.shape or dks.shape != dk.shape[:-1] or dvs.shape != dv.shape[:-1]:
            raise ValueError("incompatible DSpark KV page tensors")
        dks = dks.astype(_BF16.newbyteorder("<"), copy=False)
        dvs = dvs.astype(_BF16.newbyteorder("<"), copy=False)
        tensors.extend([dk, dv, dks, dvs])
        dspark_shape = list(dk.shape)
        flags |= 8

    vm_shape: list[int] | None = None
    raw_vm = getattr(page, "v_means_rot", None)
    if raw_vm is not None:
        vm = np.asarray(raw_vm)
        if vm.ndim == k.ndim and vm.shape[-2] == 8:
            vm = pack_kv_scales_1x(vm, verify=False)
        if vm.dtype != _BF16 or vm.ndim != k.ndim - 1 or not all(vm.shape):
            raise ValueError("incompatible v_means_rot tensor")
        vm = vm.astype(_BF16.newbyteorder("<"), copy=False)
        tensors.append(vm)
        vm_shape = list(vm.shape)
    elif getattr(page, "kv_mode", None) == KV_MODE_K8V4_FOR:
        raise ValueError("k8v4_for KVPage wire encoding requires v_means_rot")

    fmt = page.format_descriptor()
    has_fmt = any(val is not None for val in fmt.values())
    use_extended = (
        k_dtype_name != v_dtype_name
        or k_shape != v_shape
        or vm_shape is not None
        or has_fmt
    )
    if sum(arr.nbytes for arr in tensors) > _MAX_PAGE_BYTES:
        raise ValueError("KV page exceeds wire size limit")
    body = b"".join(arr.tobytes() for arr in tensors)
    if compress_level:
        compressed = zlib.compress(body, 1)
        if len(compressed) < len(body):
            body = compressed
            flags |= 1
    if use_extended:
        flags |= 16
        hdr_obj: dict[str, Any] = {
            "k_dtype": k_dtype_name,
            "v_dtype": v_dtype_name,
            "k_shape": list(k_shape),
            "v_shape": list(v_shape),
        }
        if dspark_shape is not None:
            hdr_obj["dspark_shape"] = dspark_shape
        if vm_shape is not None:
            hdr_obj["v_means_rot_shape"] = vm_shape
        if has_fmt:
            hdr_obj["kv_format"] = fmt
        header = _json_bytes(hdr_obj)
    else:
        header = _json_bytes([k_dtype_name, k_shape, dspark_shape] if dspark_shape is not None else [k_dtype_name, k_shape])
    payload = b"".join((_PAGE_HEADER.pack(_MAGIC_PAGE, flags, len(page_hash), len(header)),
                        page_hash, header, body))
    return payload + _U32.pack(zlib.crc32(payload))


def decode_kv_page_wire(raw: bytes) -> tuple[bytes, KVPage]:
    """Verify the page's CRC and restore its exact logical tensor values."""
    return _decode_page(memoryview(raw))


def _decode_page(
    raw: memoryview, *, expected_shape: tuple[int, ...] | None = None,
    expected_dtype: str | None = None,
    expected_v_dtype: str | None = None,
    expected_dspark_shape: tuple[int, ...] | None = None,
    expected_kv_descriptor: dict[str, Any] | None = None,
) -> tuple[bytes, KVPage]:
    payload = _crc_payload(raw, minimum=_PAGE_HEADER.size)
    magic, flags, hash_len, header_len = _PAGE_HEADER.unpack_from(payload)
    hash_end = _PAGE_HEADER.size + hash_len
    header_end = hash_end + header_len
    if magic != _MAGIC_PAGE or flags & ~31 or not hash_len or header_end > len(payload):
        raise ValueError("invalid KV page header")

    def _valid_dims(dims: Any, label: str) -> tuple[int, ...]:
        if not isinstance(dims, list) or not dims or len(dims) > 8:
            raise ValueError(f"invalid {label} dimensions")
        if any(type(n) is not int or n <= 0 for n in dims):
            raise ValueError(f"invalid {label} dimensions")
        return tuple(dims)

    try:
        parsed = json.loads(bytes(payload[hash_end:header_end]))
        has_dspark = bool(flags & 8)
        is_extended = bool(flags & 16)
        hdr_fmt: dict[str, Any] | None = None
        vm_shape: tuple[int, ...] | None = None
        if is_extended:
            if not isinstance(parsed, dict):
                raise ValueError("invalid extended KV page header")
            k_dtype_name = parsed["k_dtype"]
            v_dtype_name = parsed["v_dtype"]
            k_shape = _valid_dims(parsed["k_shape"], "K page")
            v_shape = _valid_dims(parsed["v_shape"], "V page")
            ds_shape = _valid_dims(parsed["dspark_shape"], "DSpark page") if has_dspark else None
            if "v_means_rot_shape" in parsed:
                vm_shape = _valid_dims(parsed["v_means_rot_shape"], "v_means_rot")
            if "kv_format" in parsed:
                if not isinstance(parsed["kv_format"], dict):
                    raise ValueError("invalid kv_format header")
                hdr_fmt = parsed["kv_format"]
        else:
            if has_dspark:
                k_dtype_name, dims, ds_dims = parsed
            else:
                k_dtype_name, dims = parsed
                ds_dims = None
            v_dtype_name = k_dtype_name
            k_shape = _valid_dims(dims, "page")
            v_shape = k_shape
            ds_shape = _valid_dims(ds_dims, "DSpark page") if has_dspark else None
        k_dtype = _KV_DTYPES[k_dtype_name]
        v_dtype = _KV_DTYPES[v_dtype_name]
        if len(k_shape) != len(v_shape) or k_shape[:-1] != v_shape[:-1]:
            raise ValueError("incompatible K/V page dimensions")
        if k_dtype == _INT4 and k_shape[-1] % 2:
            raise ValueError("invalid int4 K page width")
        if v_dtype == _INT4 and v_shape[-1] % 2:
            raise ValueError("invalid int4 V page width")
        if flags & 6 and len(k_shape) < 3:
            raise ValueError("invalid replicated scale dimensions")
        if vm_shape is not None and len(vm_shape) != len(k_shape) - 1:
            raise ValueError("invalid v_means_rot dimensions")
        eff_expected_v = expected_dtype if expected_v_dtype is None else expected_v_dtype
        if expected_shape is not None:
            exp_k_shape = (
                expected_shape[:-1] + (expected_shape[-1] // 2,)
                if (expected_dtype == "int4" and k_dtype_name == "uint8")
                else expected_shape
            )
            exp_v_shape = (
                expected_shape[:-1] + (expected_shape[-1] // 2,)
                if (eff_expected_v == "int4" and v_dtype_name == "uint8")
                else expected_shape
            )
            if (
                k_shape != exp_k_shape
                or v_shape != exp_v_shape
                or (expected_dtype == "int8" and k_dtype_name != "int8")
                or (expected_dtype == "int4" and k_dtype_name not in ("int4", "uint8"))
                or (eff_expected_v == "int8" and v_dtype_name != "int8")
                or (eff_expected_v == "int4" and v_dtype_name not in ("int4", "uint8"))
            ):
                raise ValueError("KV page is incompatible with the target tier")
        if has_dspark and expected_dspark_shape is not None and ds_shape != expected_dspark_shape:
            raise ValueError("DSpark KV page geometry is incompatible with the target tier")
        if expected_kv_descriptor is not None:
            if hdr_fmt is not None:
                check_kv_format(hdr_fmt, expected_kv_descriptor, what="KV page wire frame")
            elif expected_kv_descriptor["kv_mode"] != "int8" or expected_kv_descriptor["fwht_rotated"]:
                raise ValueError("KV page wire frame missing kv_format descriptor")
            if expected_kv_descriptor["kv_mode"] == KV_MODE_K8V4_FOR:
                if vm_shape is None:
                    raise ValueError("k8v4_for KV page wire frame missing v_means_rot")
                if expected_shape is not None and vm_shape != expected_shape[:-2] + (expected_shape[-1],):
                    raise ValueError("k8v4_for v_means_rot geometry is incompatible with the target tier")
    except (TypeError, KeyError, RecursionError) as exc:
        raise ValueError("invalid KV page metadata") from exc

    k_n = math.prod(k_shape)
    v_n = math.prod(v_shape)
    k_bytes = k_n // 2 if k_dtype == _INT4 else k_n
    v_bytes = v_n // 2 if v_dtype == _INT4 else v_n
    scale_shape = k_shape[:-1]
    scale_bytes = math.prod(scale_shape) * _BF16.itemsize
    base_size = k_bytes + v_bytes + 2 * scale_bytes
    ds_kv_bytes = math.prod(ds_shape) if ds_shape is not None else 0
    ds_scale_shape = ds_shape[:-1] if ds_shape is not None else ()
    ds_scale_bytes = (math.prod(ds_scale_shape) * _BF16.itemsize) if ds_shape is not None else 0
    ds_total_bytes = 2 * (ds_kv_bytes + ds_scale_bytes) if ds_shape is not None else 0
    vm_bytes = (math.prod(vm_shape) * _BF16.itemsize) if vm_shape is not None else 0
    size = base_size + ds_total_bytes + vm_bytes
    if size > _MAX_PAGE_BYTES:
        raise ValueError("KV page exceeds wire size limit")
    body: bytes | memoryview = payload[header_end:]
    if flags & 1:
        reader = zlib.decompressobj()
        try:
            body = reader.decompress(body, size + 1)
        except zlib.error as exc:
            raise ValueError("invalid compressed KV page") from exc
        if not reader.eof or reader.unused_data:
            raise ValueError("invalid compressed KV page length")
    if len(body) != size:
        raise ValueError("invalid KV page length")

    def read_kv(offset: int, nbytes: int, shp: tuple[int, ...], dt: np.dtype):
        packed_shape = shp[:-1] + (shp[-1] // 2,) if dt == _INT4 else shp
        arr = np.frombuffer(body[offset:offset + nbytes], dtype="u1" if dt == _INT4 else dt)
        arr = arr.reshape(packed_shape)
        return unpack_int4_nibbles(arr, out_dtype=_INT4) if dt == _INT4 else arr.copy()

    def read_scale(offset, flag):
        sc = np.frombuffer(body[offset:offset + scale_bytes], dtype=_BF16.newbyteorder("<"))
        sc = sc.reshape(scale_shape).astype(_BF16, copy=True)
        if flags & flag:
            sc = np.broadcast_to(sc[..., None, :], scale_shape[:-1] + (8, scale_shape[-1]))
        return sc

    dk = dv = dks = dvs = None
    if ds_shape is not None:
        dk = np.frombuffer(body[base_size : base_size + ds_kv_bytes], dtype=np.int8).reshape(ds_shape).copy()
        dv = np.frombuffer(
            body[base_size + ds_kv_bytes : base_size + 2 * ds_kv_bytes], dtype=np.int8
        ).reshape(ds_shape).copy()
        ds_sc_off = base_size + 2 * ds_kv_bytes
        dks = np.frombuffer(
            body[ds_sc_off : ds_sc_off + ds_scale_bytes], dtype=_BF16.newbyteorder("<")
        ).reshape(ds_scale_shape).astype(_BF16, copy=True)
        dvs = np.frombuffer(
            body[ds_sc_off + ds_scale_bytes : ds_sc_off + 2 * ds_scale_bytes], dtype=_BF16.newbyteorder("<")
        ).reshape(ds_scale_shape).astype(_BF16, copy=True)

    vm = None
    if vm_shape is not None:
        vm_off = base_size + ds_total_bytes
        vm = np.frombuffer(
            body[vm_off : vm_off + vm_bytes], dtype=_BF16.newbyteorder("<")
        ).reshape(vm_shape).astype(_BF16, copy=True)

    fmt_kw = {
        "kv_mode": hdr_fmt.get("kv_mode") if hdr_fmt else None,
        "fwht_rotated": hdr_fmt.get("fwht_rotated") if hdr_fmt else None,
        "int4_codec": hdr_fmt.get("int4_codec") if hdr_fmt else None,
        "scale_layout": hdr_fmt.get("scale_layout") if hdr_fmt else None,
    }
    return bytes(payload[_PAGE_HEADER.size:hash_end]), KVPage(
        read_kv(0, k_bytes, k_shape, k_dtype),
        read_kv(k_bytes, v_bytes, v_shape, v_dtype),
        read_scale(k_bytes + v_bytes, 2),
        read_scale(k_bytes + v_bytes + scale_bytes, 4),
        dspark_k=dk, dspark_v=dv, dspark_k_scales=dks, dspark_v_scales=dvs,
        v_means_rot=vm,
        **fmt_kw,
    )


_Boundary = BoundarySnapshot | CompactBoundarySnapshotV3


def _encode_boundary(snapshot: _Boundary) -> Any:
    if isinstance(snapshot, BoundarySnapshot):
        return _encode_value(snapshot)
    dspark = snapshot.dspark_state
    return {
        "t": "compact_boundary",
        "tokens": snapshot.boundary_tokens,
        "swa": _encode_value(None if snapshot.swa_state is None else
                             tuple(vars(ring) for ring in snapshot.swa_state)),
        "conv": _encode_value(snapshot.conv_state),
        "dspark": _encode_value(None if dspark is None else {
            **vars(dspark), "kv_dtype": np.dtype(dspark.kv_dtype).name,
        }),
    }


def _decode_boundary(node: dict) -> _Boundary:
    if node["t"] == "boundary_snapshot":
        return _decode_value(node)
    if node["t"] != "compact_boundary":
        raise ValueError("unknown boundary snapshot type")
    swa = _decode_value(node["swa"])
    conv = _decode_value(node["conv"])
    dspark = _decode_value(node["dspark"])
    rings = None if swa is None else tuple(CompactRingV3(**fields) for fields in swa)
    if dspark is not None:
        dspark["kv_dtype"] = np.dtype(dspark["kv_dtype"])
        dspark = CompactDSparkStateV3(**dspark)

    # Compact snapshots contain shapes needed to reconstruct full rings. Bound
    # their expanded sizes before a cache hit can use peer-supplied dimensions.
    expanded_bytes = 0
    for state in (*(rings or ()), *((dspark,) if dspark is not None else ())):
        for field, shape in vars(state).items():
            if not field.endswith("_shape"):
                continue
            if shape is None and state is dspark and field in ("k_glob_shape", "v_glob_shape", "pos_glob_shape"):
                continue
            if not isinstance(shape, tuple) or not shape or len(shape) > 8 or any(
                type(n) is not int or not 0 < n <= _MAX_PAGE_BYTES for n in shape
            ):
                raise ValueError("invalid compact snapshot dimensions")
            name = field[:-6]
            tensor = getattr(state, name, None)
            if name == "pos":
                tensor = state.ring_pos
            if tensor is None:
                tensor = getattr(state, name + "_q")
                itemsize = max(4, dspark.kv_dtype.itemsize)
            else:
                itemsize = tensor.dtype.itemsize
            expanded_bytes += math.prod(shape) * itemsize
    if expanded_bytes > 512 * 1024**2:
        raise ValueError("compact snapshot exceeds expanded size limit")
    nbytes = sum(estimate_payload_nbytes(value) for value in (rings, conv, dspark))
    return CompactBoundarySnapshotV3(rings, conv, dspark, int(node["tokens"]), nbytes)


@dataclass(frozen=True)
class SessionHandoffDescriptor:
    handoff_id: str
    session_id: str
    source_replica_id: str
    reason: str
    tokens: tuple[int, ...]
    page_hashes: tuple[bytes, ...]
    first_token_id: int | None = None
    created_at: float = 0.0


@dataclass(frozen=True)
class _Turn:
    descriptor: SessionHandoffDescriptor
    boundary: _Boundary | None
    aligned: _Boundary | None
    tail: SubPageTailSnapshot | None
    kv_format: dict[str, Any] | None = None


def _metadata(turn: _Turn) -> bytes:
    # The exact boundary and the tail normally share state; put it on the wire once.
    snapshots = []
    references: dict[int, int] = {}

    def add(snapshot):
        if snapshot is None:
            return None
        key = id(snapshot)
        if key not in references:
            references[key] = len(snapshots)
            snapshots.append(_encode_boundary(snapshot))
        return references[key]

    d = turn.descriptor
    boundary = add(turn.boundary)
    aligned = add(turn.aligned)
    tail = turn.tail
    payload_meta: dict[str, Any] = {
        "id": d.handoff_id, "session": d.session_id, "source": d.source_replica_id,
        "reason": d.reason, "tokens": d.tokens, "pages": [h.hex() for h in d.page_hashes],
        "first": d.first_token_id, "created": d.created_at,
        "boundary": boundary, "aligned": aligned,
        "tail": None if tail is None else {
            "boundary": add(tail.boundary_snapshot),
            "arrays": [_encode_value(getattr(tail, name)) for name in _TAIL_FIELDS],
            **(
                {"dspark_arrays": [_encode_value(getattr(tail, name)) for name in _DSPARK_TAIL_FIELDS]}
                if tail.dspark_k_tail is not None
                else {}
            ),
            **(
                {"v_means_rot": _encode_value(tail.v_means_rot)}
                if getattr(tail, "v_means_rot", None) is not None
                else {}
            ),
        },
        "snapshots": snapshots,
    }
    if turn.kv_format is not None:
        payload_meta["kv_format"] = dict(turn.kv_format)
    return _json_bytes(payload_meta)


def _turn_from_metadata(raw: memoryview, page_size: int) -> _Turn:
    try:
        m = json.loads(bytes(raw))
        tokens = tuple(m["tokens"])
        page_hashes = tuple(bytes.fromhex(h) for h in m["pages"])
        first_token = m["first"]
        reason = m["reason"]
        if (
            not tokens or any(type(t) is not int or not 0 <= t <= 2**31 - 1 for t in tokens)
            or page_hashes != tuple(compute_page_hashes(tokens, page_size=page_size))
            or reason not in _REASONS
            or (first_token is not None and (type(first_token) is not int or first_token < 0))
            or not all(isinstance(m[k], str) and m[k] for k in ("id", "session", "source"))
            or not math.isfinite(m["created"])
        ):
            raise ValueError("invalid handoff descriptor or page chain")
        d = SessionHandoffDescriptor(m["id"], m["session"], m["source"], reason,
                                     tokens, page_hashes, first_token, float(m["created"]))
        if len(m["snapshots"]) > 3:
            raise ValueError("too many boundary snapshots")
        snapshots = [_decode_boundary(node) for node in m["snapshots"]]

        def snapshot(ref):
            if ref is None:
                return None
            if type(ref) is not int or not 0 <= ref < len(snapshots):
                raise ValueError("invalid boundary snapshot reference")
            return snapshots[ref]

        boundary, aligned = snapshot(m["boundary"]), snapshot(m["aligned"])
        aligned_len = len(page_hashes) * page_size
        tail = None
        if m["tail"] is not None:
            arrays = tuple(_decode_value(a) for a in m["tail"]["arrays"])
            ds_raw = m["tail"].get("dspark_arrays")
            ds_arrays = tuple(_decode_value(a) for a in ds_raw) if ds_raw is not None else (None, None, None, None)
            vm_raw = m["tail"].get("v_means_rot")
            vm_tail = _decode_value(vm_raw) if vm_raw is not None else None
            tail = SubPageTailSnapshot(
                *arrays,
                tokens[aligned_len:],
                len(tokens),
                snapshot(m["tail"]["boundary"]),
                dspark_k_tail=ds_arrays[0],
                dspark_v_tail=ds_arrays[1],
                dspark_k_sc_tail=ds_arrays[2],
                dspark_v_sc_tail=ds_arrays[3],
                v_means_rot=vm_tail,
            )
        kv_format = m.get("kv_format")
        if kv_format is not None and not isinstance(kv_format, dict):
            raise ValueError("invalid kv_format in handoff metadata")
        turn = _Turn(d, boundary, aligned, tail, kv_format=kv_format)
        _validate_turn(turn, page_size)
        return turn
    except (KeyError, AttributeError, TypeError, OverflowError, RecursionError, IndexError) as exc:
        raise ValueError("invalid handoff metadata") from exc


def _validate_turn(turn: _Turn, page_size: int) -> None:
    tokens = turn.descriptor.tokens
    total = len(tokens)
    aligned_len = len(turn.descriptor.page_hashes) * page_size
    if turn.boundary is not None and turn.boundary.boundary_tokens not in (total, aligned_len):
        raise ValueError("boundary snapshot does not match the turn")
    if turn.aligned is not None and turn.aligned.boundary_tokens != aligned_len:
        raise ValueError("aligned boundary snapshot does not match the page chain")
    if (
        turn.descriptor.reason == "disagg_prefill" and turn.descriptor.first_token_id is not None
        and (turn.boundary is None or turn.boundary.boundary_tokens != total)
    ):
        raise ValueError("decode ticket requires an exact prefill boundary snapshot")
    if total % page_size:
        tail = turn.tail
        if (
            tail is None or tail.total_tokens != total or tail.tail_tokens != tokens[aligned_len:]
            or tail.boundary_snapshot.boundary_tokens != total
            or any(not isinstance(a, np.ndarray) or a.dtype.hasobject or not a.size
                   for a in (getattr(tail, field) for field in _TAIL_FIELDS))
        ):
            raise ValueError("sub-page handoff requires an exact tail snapshot")
    elif turn.tail is not None:
        raise ValueError("page-aligned handoff cannot contain a tail snapshot")


class DisaggKVHandoffEndpointV3:
    """Sender and receiver for a replica's tiered and turn-aware KV caches."""

    def __init__(
        self,
        replica_id: str,
        tiered_kv: TieredKVManagerV3,
        prefix_cache: TurnAwarePrefixCacheV3,
        *,
        hmac_secret: bytes | None = None,
        max_bundle_bytes: int = 512 * 1024**2,
        clock: Callable[[], float] = time.monotonic,
        materialize_pages: Callable[[Sequence[bytes]], Sequence[int]] | None = None,
    ) -> None:
        if not replica_id or max_bundle_bytes <= 0 or tiered_kv.page_size != prefix_cache.page_size:
            raise ValueError("invalid replica ID, bundle size limit, or cache page size")
        self.replica_id = replica_id
        self.tiered_kv = tiered_kv
        self.prefix_cache = prefix_cache
        self.max_bundle_bytes = max_bundle_bytes
        self._hmac_secret = hmac_secret
        self._clock = clock
        self._materialize_pages = materialize_pages
        # Live serving passes a bound engine method. Take that engine's lock
        # before either cache lock, as prefill does, and keep it through commit
        # so freshly allocated physical pages cannot race a second restore.
        engine = getattr(materialize_pages, "__self__", None)
        self._materialize_lock = getattr(engine, "_exec_lock", None) or nullcontext()
        self._lock = threading.RLock()
        self._tier_refs: set[bytes] = set()
        self._sessions: OrderedDict[str, tuple[int, ...]] = OrderedDict()
        self._ready_prefill_tickets: OrderedDict[str, SessionHandoffDescriptor] = OrderedDict()
        self._counts = dict.fromkeys((
            "bundles_exported", "bundles_imported", "pages_exported", "pages_imported",
            "pages_deduped_by_negotiation", "bytes_exported", "bytes_imported",
            "auth_failures", "crc_failures",
        ), 0)

    def remember_session(self, session_id: str, tokens: Sequence[int]) -> None:
        """Associate a client ID and tokens with a parked turn for future drains.

        The parking cache itself stores only full-page hashes and the tail tokens.
        Call this when parking a session if its actual client ID is needed or
        the radix cache may not retain its full token path.
        """
        with self._lock:
            self._sessions[session_id] = tuple(map(int, tokens))
            self._sessions.move_to_end(session_id)
            if len(self._sessions) > max(1, self.prefix_cache.max_parked_turns):
                self._sessions.popitem(last=False)

    def filter_missing_page_hashes(
        self,
        candidate_hashes: Sequence[bytes],
        *,
        source_kv_format: dict[str, Any] | None = None,
    ) -> list[bytes]:
        """Negotiate only absent payloads; rejects mismatched KV formats when negotiated."""
        with self._lock:
            tier, cache = self.tiered_kv, self.prefix_cache
            if source_kv_format is not None:
                check_kv_format(source_kv_format, tier.kv_descriptor, what="KV handoff negotiation")
            missing = []
            for h in dict.fromkeys(candidate_hashes):
                # In the shared physical namespace a matching live page ID is
                # sufficient. A stale prefix index cannot replace a tier payload.
                if h in cache and (self._materialize_pages is not None or tier.phys_page(h) is not None):
                    continue
                if tier.get_page(h) is None:
                    missing.append(h)
            return missing

    def _capture(
        self, session_id: str, tokens: Sequence[int], reason: str, first_token_id: int | None,
    ) -> _Turn:
        if not session_id or reason not in _REASONS:
            raise ValueError("invalid session ID or handoff reason")
        if first_token_id is not None:
            first_token_id = int(first_token_id)
            if first_token_id < 0:
                raise ValueError("first token must be nonnegative")

        cache = self.prefix_cache
        with self._lock, cache._lock:
            cache.expire_parked()
            prompt = tuple(map(int, tokens))
            if not prompt:
                pin_key = cache._pinned_names.get(session_id)
                prompt = self._sessions.get(session_id, ())
                if not prompt and pin_key is not None:
                    prompt = cache._pinned_prefixes[pin_key].tokens
            if not prompt or min(prompt) < 0 or max(prompt) > 2**31 - 1:
                raise ValueError("handoff requires a nonempty sequence of valid token IDs")
            page_hashes = tuple(compute_page_hashes(prompt, page_size=cache.page_size))
            key = _token_hash(prompt)
            entry = cache._parked.get(key)
            if entry is not None:
                boundary, aligned, tail = entry.boundary_snapshot, entry.aligned_boundary_snapshot, entry.tail_snapshot
            else:
                pin = cache._pinned_prefixes.get(key)
                tail = pin.tail_snapshot if pin is not None else None
                last = cache.get_entry(page_hashes[-1]) if page_hashes else None
                aligned = last.snapshot if last is not None else None
                if tail is None and cache._radix is not None and len(prompt) % cache.page_size:
                    match = cache._radix.match_longest_resumable((*prompt, 0))
                    if match.matched_tokens == len(prompt):
                        tail = match.tail_snapshot
                boundary = tail.boundary_snapshot if tail is not None else aligned

        if tail is not None and (boundary is None or boundary.boundary_tokens != len(prompt)):
            if aligned is None:
                aligned = boundary
            boundary = tail.boundary_snapshot
        if boundary is None and len(prompt) % cache.page_size == 0:
            boundary = aligned
        d = SessionHandoffDescriptor(uuid.uuid4().hex, session_id, self.replica_id, reason,
                                     prompt, page_hashes, first_token_id, float(self._clock()))
        turn = _Turn(d, boundary, aligned, tail, kv_format=dict(self.tiered_kv.kv_descriptor))
        _validate_turn(turn, cache.page_size)
        return turn

    def _export(
        self, turn: _Turn, missing: Sequence[bytes] | None, compress_level: int,
    ) -> tuple[bytes, int]:
        hashes = turn.descriptor.page_hashes
        requested = set(hashes if missing is None else missing)
        if not requested.issubset(hashes):
            raise ValueError("negotiated hash is not in the handoff page chain")
        meta = _metadata(turn)
        parts = [MAGIC_BUNDLE, _U32.pack(len(meta)), meta]
        size = sum(map(len, parts)) + _U32.size
        if self._hmac_secret is not None:
            size += _TAG_BYTES
        if size > self.max_bundle_bytes:
            raise ValueError("handoff bundle exceeds size limit")
        for h in hashes:
            if h not in requested:
                continue
            page = self.tiered_kv.get_page(h)
            if page is None:
                raise ValueError(f"missing source KV page {h.hex()}")
            frame = encode_kv_page_wire(h, page, compress_level=compress_level)
            size += _U32.size + len(frame)
            if size > self.max_bundle_bytes:
                raise ValueError("handoff bundle exceeds size limit")
            parts.extend((_U32.pack(len(frame)), frame))

        crc = 0
        tag = None if self._hmac_secret is None else hmac.new(self._hmac_secret, digestmod="sha256")
        for part in parts:
            crc = zlib.crc32(part, crc)
            if tag is not None:
                tag.update(part)
        trailer = _U32.pack(crc)
        parts.append(trailer)
        if tag is not None:
            tag.update(trailer)
            parts.append(tag.digest())
        raw = b"".join(parts)
        sent = len(requested)
        with self._lock:
            self._counts["bundles_exported"] += 1
            self._counts["pages_exported"] += sent
            self._counts["pages_deduped_by_negotiation"] += len(hashes) - sent
            self._counts["bytes_exported"] += len(raw)
        return raw, sent

    def export_handoff_bundle(
        self, session_id: str, tokens: Sequence[int], *,
        missing_hashes_only: Sequence[bytes] | None = None, reason: str = "spot_drain",
        first_token_id: int | None = None, compress_level: int = 0,
    ) -> bytes:
        turn = self._capture(session_id, tokens, reason, first_token_id)
        return self._export(turn, missing_hashes_only, compress_level)[0]

    def export_spot_drain_batch(
        self, max_sessions: int = 16, *,
        target_missing_fn: Callable[[list[bytes]], Sequence[bytes]] | None = None,
    ) -> list[bytes]:
        if max_sessions <= 0:
            return []
        cache = self.prefix_cache
        with self._lock, cache._lock:
            cache.expire_parked()
            parked = sorted(cache._parked.values(),
                            key=lambda e: e.total_tokens * (e.hits + 1), reverse=True)
            by_key = {_token_hash(tokens): (sid, tokens) for sid, tokens in self._sessions.items()}
            needed = {(e.page_hashes, e.total_tokens, e.tail_tokens): e.key for e in parked if e.key not in by_key}
            # Parked metadata does not retain full token IDs. Recover unlabelled
            # paths from the same radix branch points written by commit_completed_turn.
            radix = cache._radix
            if radix is not None and needed:
                with radix._lock:
                    for node in radix._iter_nodes():
                        tail_tokens = node.tail_snapshot.tail_tokens if node.tail_snapshot else ()
                        key = needed.get((node.page_hashes, node.total_tokens, tail_tokens))
                        if key is None:
                            continue
                        edges = []
                        while node.parent is not None:
                            edges.append(node.edge_tokens)
                            node = node.parent
                        tokens = tuple(t for edge in reversed(edges) for t in edge)
                        if _token_hash(tokens) == key:
                            by_key[key] = (key.hex(), tokens)

        bundles = []
        for entry in parked:
            if len(bundles) >= max_sessions:
                break
            known = by_key.get(entry.key)
            if known is None:
                continue
            sid, tokens = known
            turn = self._capture(sid, tokens, "spot_drain", None)
            missing = None if target_missing_fn is None else target_missing_fn(list(turn.descriptor.page_hashes))
            bundles.append(self._export(turn, missing, 0)[0])
        return bundles

    def _read_bundle(self, raw_bundle: bytes) -> tuple[_Turn, dict[bytes, KVPage]]:
        raw = memoryview(raw_bundle)
        if len(raw) > self.max_bundle_bytes:
            raise ValueError("handoff bundle exceeds size limit")
        if self._hmac_secret is not None:
            expected = hmac.digest(self._hmac_secret, raw[:-_TAG_BYTES], "sha256")
            if not hmac.compare_digest(expected, raw[-_TAG_BYTES:]):
                raise PermissionError("handoff bundle HMAC verification failed")
            raw = raw[:-_TAG_BYTES]
        if raw[:len(MAGIC_BUNDLE)] != MAGIC_BUNDLE:
            raise ValueError("invalid handoff bundle magic")
        pos = len(MAGIC_BUNDLE) + _U32.size
        payload = _crc_payload(raw, minimum=pos)
        meta_end = pos + _U32.unpack_from(payload, len(MAGIC_BUNDLE))[0]
        if meta_end > len(payload):
            raise ValueError("truncated handoff metadata")
        turn = _turn_from_metadata(payload[pos:meta_end], self.prefix_cache.page_size)
        tier = self.tiered_kv
        if turn.kv_format is not None:
            check_kv_format(turn.kv_format, tier.kv_descriptor, what="handoff bundle")
        elif tier.kv_descriptor["kv_mode"] != "int8" or tier.kv_descriptor["fwht_rotated"]:
            raise ValueError(
                f"handoff bundle missing kv_format metadata for {tier.kv_descriptor['kv_mode']!r}"
            )
        if (
            tier.kv_descriptor["kv_mode"] == KV_MODE_K8V4_FOR
            and turn.tail is not None
            and getattr(turn.tail, "v_means_rot", None) is None
        ):
            raise ValueError("k8v4_for sub-page handoff tail requires v_means_rot")
        chain = set(turn.descriptor.page_hashes)
        frames = {}
        shape = (tier.num_chips, tier.num_layers, tier.num_kv_heads, tier.page_size, tier.head_dim)
        dspark_shape = (tier.num_chips, 1, tier.num_kv_heads, tier.page_size, tier.head_dim)
        pos = meta_end
        while pos < len(payload):
            if len(payload) - pos < _U32.size:
                raise ValueError("truncated KV page frame length")
            end = pos + _U32.size + _U32.unpack_from(payload, pos)[0]
            if end > len(payload):
                raise ValueError("truncated KV page frame")
            h, page = _decode_page(
                payload[pos + _U32.size:end],
                expected_shape=shape,
                expected_dtype=getattr(tier, "k_dtype", tier.kv_dtype),
                expected_v_dtype=getattr(tier, "v_dtype", tier.kv_dtype),
                expected_dspark_shape=dspark_shape,
                expected_kv_descriptor=tier.kv_descriptor,
            )
            if h not in chain or h in frames:
                raise ValueError("unexpected or duplicate KV page in handoff bundle")
            frames[h] = page
            pos = end
        return turn, frames

    def _release_evicted_refs(self) -> None:
        for h in tuple(self._tier_refs):
            if h not in self.prefix_cache:
                self.tiered_kv.release_page(h)
                self._tier_refs.remove(h)

    def _publish_turn(self, turn: _Turn, phys: list[int]) -> None:
        cache = self.prefix_cache
        tokens, hashes = turn.descriptor.tokens, turn.descriptor.page_hashes
        if len(phys) != len(hashes) or len(set(phys)) != len(phys):
            raise RuntimeError("materializer did not return one physical ID per KV page")
        for h, page_id in zip(hashes, phys, strict=True):
            present = cache.get_entry(h)
            if (page_id < 0 or cache._phys_to_hash.get(page_id, h) != h
                or (present is not None and present.phys_page != page_id)):
                raise RuntimeError("prefix cache and materializer disagree on the KV physical ID")
        if turn.tail is not None:
            # A partial page is restored from the tail snapshot, not this ID.
            phys.append(-1)
        cache.commit_completed_turn(
            tokens, phys, boundary_snapshot=turn.boundary, aligned_boundary_snapshot=turn.aligned,
            tail_snapshot=turn.tail, release_caller_pins=True,
        )
        if _token_hash(tokens) not in cache._parked:
            raise RuntimeError("target parked-turn budget cannot retain the handoff")

    def _install(self, turn: _Turn, frames: dict[bytes, KVPage]) -> int:
        cache, tier = self.prefix_cache, self.tiered_kv
        hashes = turn.descriptor.page_hashes
        materialize = self._materialize_pages
        added = 0
        new_refs = set()
        cache_pins = ()
        tier_pins = []
        try:
            with cache._lock, tier._lock:
                self._release_evicted_refs()
                # Negotiated deltas may go stale. Validate the whole chain
                # before preparing pages or handing IDs to the cache.
                cached = {h for h in hashes if materialize is not None and h in cache}
                resident = cached | {
                    h for h in hashes if h not in cached
                    and (tier.phys_page(h) is not None or tier.get_page(h) is not None)
                }
                if any(h not in resident and h not in frames for h in hashes):
                    raise ValueError("missing target KV page in negotiated handoff")
                if cache.max_parked_turns == 0:
                    raise RuntimeError("target does not retain parked turns")
                if materialize is None and len(hashes) > tier.max_hbm_pages:
                    raise RuntimeError("HBM tier cannot hold the handoff page chain")

                phys = []
                for h in hashes:
                    if h not in resident:
                        tier.insert_page(h, frames[h])
                        added += 1
                    if materialize is None:
                        phys.append(tier.promote_pages_to_hbm((h,))[h])
                        if h not in self._tier_refs:
                            tier.incref_page(h)
                            new_refs.add(h)
                if materialize is None:
                    self._publish_turn(turn, phys)
                    return added
                # Staging can demote earlier inputs to host; pin only after
                # that movement has finished, before releasing the tier lock.
                for h in hashes:
                    if h not in cached and h in tier._entries:
                        tier.incref_page(h)
                        tier_pins.append(h)
                cache_pins = tuple(cached)
                cache._pin_hashes_locked(cache_pins)

            # The materializer may acquire the engine execution lock and call
            # back into both caches. Leases protect resident inputs across this
            # unlocked phase without reversing the engine's lock order.
            phys = list(materialize(hashes))
            with cache._lock:
                self._publish_turn(turn, phys)
            return added
        finally:
            if cache_pins or tier_pins or new_refs:
                with cache._lock, tier._lock:
                    cache._unpin_hashes_locked(cache_pins)
                    for h in tier_pins:
                        tier.release_page(h)
                    for h in new_refs:
                        if h in cache:
                            self._tier_refs.add(h)
                        else:
                            tier.release_page(h)

    def import_handoff_bundle(self, raw_bundle: bytes) -> dict[str, Any]:
        """Authenticate, validate, and install a complete warm turn or prefill."""
        try:
            turn, frames = self._read_bundle(raw_bundle)
        except (PermissionError, _CRCError) as exc:
            with self._lock:
                self._counts["auth_failures" if isinstance(exc, PermissionError) else "crc_failures"] += 1
            raise

        d = turn.descriptor
        engine = getattr(self._materialize_pages, "__self__", None)
        exec_lock = getattr(engine, "_exec_lock", None) or self._materialize_lock
        # A bound engine materializer allocates IDs before the prefix cache
        # owns them. Keep their allocation and publication in one engine epoch.
        with exec_lock, self._lock:
            pages_added = self._install(turn, frames)
            self.remember_session(d.session_id, d.tokens)
            if d.reason == "disagg_prefill" and d.first_token_id is not None:
                self._ready_prefill_tickets[d.handoff_id] = d
                self._ready_prefill_tickets.move_to_end(d.handoff_id)
                if len(self._ready_prefill_tickets) > _MAX_READY_TICKETS:
                    self._ready_prefill_tickets.popitem(last=False)
            self._counts["bundles_imported"] += 1
            self._counts["pages_imported"] += pages_added
            self._counts["bytes_imported"] += len(raw_bundle)
        return {"handoff_id": d.handoff_id, "session_id": d.session_id, "reason": d.reason,
                "pages_imported": pages_added, "pages_total": len(d.page_hashes)}

    def pop_prefill_ticket(self, handoff_id: str) -> SessionHandoffDescriptor | None:
        cache = self.prefix_cache
        with self._lock, cache._lock:
            ticket = self._ready_prefill_tickets.pop(handoff_id, None)
            if ticket is not None:
                cache.expire_parked()
                if _token_hash(ticket.tokens) in cache._parked:
                    return ticket
            return None

    async def ship_session_async(
        self, session_id: str, tokens: Sequence[int], *,
        negotiate_fn: Callable[[list[str]], Awaitable[list[str]]],
        push_bundle_fn: Callable[[bytes], Awaitable[dict[str, Any]]],
        reason: str = "spot_drain", first_token_id: int | None = None,
    ) -> dict[str, Any]:
        started = self._clock()
        turn = await asyncio.to_thread(self._capture, session_id, tokens, reason, first_token_id)
        hashes = turn.descriptor.page_hashes
        missing = await negotiate_fn([h.hex() for h in hashes])
        raw, sent = await asyncio.to_thread(self._export, turn, [bytes.fromhex(h) for h in missing], 0)
        remote = await push_bundle_fn(raw)
        return {
            **remote, "pages_total": len(hashes), "pages_sent": sent,
            "pages_deduped": len(hashes) - sent, "wire_bytes": len(raw),
            "elapsed_ms": (self._clock() - started) * 1000.0,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {**self._counts, "ready_tickets": len(self._ready_prefill_tickets)}
