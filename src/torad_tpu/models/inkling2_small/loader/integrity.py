# cython: annotation_typing=False
"""CPU-only preflight for local GGUF and sharded Inkling checkpoints."""

from __future__ import annotations

import json
import os
import stat
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from torad_tpu.models.inkling2_small.loader.ggml_dequant import ggml_tensor_nbytes
from torad_tpu.models.inkling2_small.config import HEAD_DIM


_MAX_HEADER_BYTES = 64 * 1024 * 1024
_MAX_STRING_BYTES = 16 * 1024 * 1024
_MAX_TABLE_ENTRIES = 100_000
_MAX_ARRAY_ELEMENTS = 2_000_000  # Across the entire header, including nested arrays.
_MAX_ARRAY_DEPTH = 16
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_SCALARS = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
    4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
    10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}


@dataclass(frozen=True)
class GGUFTensorEntry:
    name: str
    dimensions: tuple[int, ...]
    ggml_type: int
    offset: int


@dataclass(frozen=True)
class IntegrityAuditReportV3:
    passed: bool
    artifact_kind: str
    gguf_version: int | None
    tensor_count: int
    metadata: dict[str, Any]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


class _GGUFHeaderReader:
    def __init__(self, stream: BinaryIO, total_file_bytes: int | None):
        if total_file_bytes is not None and (type(total_file_bytes) is not int or total_file_bytes < 0):
            raise ValueError("invalid GGUF file size")
        self.stream = stream
        self.limit = _MAX_HEADER_BYTES if total_file_bytes is None else min(_MAX_HEADER_BYTES, total_file_bytes)
        self.position = 0
        self.array_elements_left = _MAX_ARRAY_ELEMENTS
        self.byte_order = "<"
        self.u64 = struct.Struct("<Q")

    def read(self, size: int) -> bytes:
        if size > self.limit - self.position:
            raise ValueError("truncated GGUF header or header size limit exceeded")
        raw = self.stream.read(size)
        if len(raw) != size:
            # Raw binary streams may return short reads before end of file.
            chunks = bytearray(raw)
            while raw and len(chunks) < size:
                raw = self.stream.read(size - len(chunks))
                chunks.extend(raw)
            if len(chunks) != size:
                raise ValueError("truncated GGUF header")
            raw = bytes(chunks)
        self.position += size
        return raw

    def unpack(self, fmt: str, size: int) -> tuple:
        return struct.unpack(self.byte_order + fmt, self.read(size))

    def string(self) -> str:
        (size,) = self.u64.unpack(self.read(8))
        if size > _MAX_STRING_BYTES:
            raise ValueError("GGUF string exceeds the size limit")
        try:
            return self.read(size).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("invalid UTF-8 in GGUF header") from exc

    def strings(self, count: int) -> list[str]:
        # Every unread string is at least its eight-byte length. Refill only
        # from this known part of the header, never speculatively into weights.
        unpack = self.u64.unpack_from
        wire = self.read(count * 8)
        end = len(wire)
        pos = 0
        values = []
        try:
            for index in range(count):
                if pos + 8 > end:
                    rest = wire[pos:]
                    wire = rest + self.read((count - index) * 8 - len(rest))
                    end = len(wire)
                    pos = 0
                (size,) = unpack(wire, pos)
                start = pos + 8
                pos = start + size
                if pos > end:
                    if size > _MAX_STRING_BYTES:
                        raise ValueError("GGUF string exceeds the size limit")
                    value = wire[start:] + self.read(pos - end)
                    wire = self.read((count - index - 1) * 8)
                    end = len(wire)
                    pos = 0
                else:
                    value = wire[start:pos]
                values.append(value.decode())
        except UnicodeDecodeError as exc:
            raise ValueError("invalid UTF-8 in GGUF header") from exc
        return values

    def value(self, kind: int, depth: int = 0) -> Any:
        if kind in _SCALARS:
            fmt, size = _SCALARS[kind]
            return self.unpack(fmt, size)[0]
        if kind == 8:
            return self.string()
        if kind == 9:
            if depth >= _MAX_ARRAY_DEPTH:
                raise ValueError("GGUF metadata array nesting exceeds the depth limit")
            element_kind, count = self.unpack("IQ", 12)
            if count > self.array_elements_left:
                raise ValueError("GGUF metadata array exceeds the element limit")
            self.array_elements_left -= count
            if element_kind in _SCALARS:
                fmt, size = _SCALARS[element_kind]
                return list(self.unpack(f"{count}{fmt}", count * size))
            if element_kind == 8:
                return self.strings(count)
            if element_kind == 9 and count <= (self.limit - self.position) // 12:
                return [self.value(9, depth + 1) for _ in range(count)]
            raise ValueError("invalid GGUF metadata array element type or length")
        raise ValueError(f"unsupported GGUF metadata type {kind}")


def parse_gguf_header_and_tensor_table(
    stream: BinaryIO, *, total_file_bytes: int | None = None,
) -> tuple[int, dict[str, Any], tuple[GGUFTensorEntry, ...], int]:
    """Read the header and table, leaving the stream at the end of tensor info."""
    reader = _GGUFHeaderReader(stream, total_file_bytes)
    if reader.read(4) != b"GGUF":
        raise ValueError("invalid GGUF magic")
    raw_version = reader.read(4)
    version = struct.unpack("<I", raw_version)[0]
    if version not in (2, 3):
        if raw_version != b"\x00\x00\x00\x03":
            raise ValueError(f"unsupported GGUF version {version}")
        version = 3
        reader.byte_order = ">"
        reader.u64 = struct.Struct(">Q")
    n_tensors, n_kv = reader.unpack("QQ", 16)
    if (n_tensors > _MAX_TABLE_ENTRIES or n_kv > _MAX_TABLE_ENTRIES
            or n_tensors * 33 + n_kv * 14 > reader.limit - reader.position):
        raise ValueError("invalid GGUF tensor or metadata count")

    metadata = {}
    for _ in range(n_kv):
        key = reader.string()
        if not key or key in metadata:
            raise ValueError(f"empty or duplicate GGUF metadata key {key!r}")
        (kind,) = reader.unpack("I", 4)
        metadata[key] = reader.value(kind)
    alignment = metadata.get("general.alignment", 32)
    if type(alignment) is not int or not 0 < alignment <= _MAX_HEADER_BYTES:
        raise ValueError("invalid GGUF general.alignment")

    tensors = []
    for _ in range(n_tensors):
        name = reader.string()
        (n_dims,) = reader.unpack("I", 4)
        if not name or not 1 <= n_dims <= 4:
            raise ValueError(f"invalid GGUF tensor name or dimension count for {name!r}")
        *dims, ggml_type, offset = reader.unpack(f"{n_dims}QIQ", n_dims * 8 + 12)
        if not all(dims):
            raise ValueError(f"zero dimension in GGUF tensor {name!r}")
        tensors.append(GGUFTensorEntry(name, tuple(dims), ggml_type, offset))
    data_start = reader.position + (-reader.position) % alignment
    if n_tensors and total_file_bytes is not None and data_start > total_file_bytes:
        raise ValueError("GGUF data section is outside the file bounds")
    return version, metadata, tuple(tensors), data_start


def audit_scale_array_health(name: str, scales: np.ndarray) -> list[str]:
    """Validate scales with bounded scratch space, including uint16 BF16 bits."""
    if not isinstance(scales, np.ndarray) or not scales.size:
        return [f"{name}: empty or invalid scale array"]
    dtype = scales.dtype
    if dtype.name == "bfloat16":
        scales = scales.view(np.uint16)
        dtype = scales.dtype
    bf16_bits = dtype.kind == "u" and dtype.itemsize == 2
    if not bf16_bits and not (dtype.kind == "f" and dtype.itemsize in (2, 4, 8)):
        return [f"{name}: unsupported scale dtype {dtype}"]

    has_nan = has_inf = has_negative = has_nonzero = False
    for block in np.nditer(scales, flags=["external_loop", "buffered"], buffersize=32768):
        if bf16_bits:
            block = (block.astype(np.uint32) << 16).view(np.float32)
        has_nan = has_nan or bool(np.isnan(block).any())
        has_inf = has_inf or bool(np.isinf(block).any())
        has_negative = has_negative or bool((block < 0).any())
        has_nonzero = has_nonzero or bool(block.any())
    return [
        f"{name}: {problem}"
        for found, problem in (
            (has_nan, "NaN scales"),
            (has_inf, "Inf scales"),
            (has_negative, "negative scales"),
            (not has_nonzero, "all scales are zero"),
        )
        if found
    ]


def _manifest_entries(metadata: dict[str, Any]) -> tuple[list[Any], int | None]:
    """Read both simple shard lists and the exported per-chip bundle/chunk layout."""
    def entries(owner, key):
        value = owner.get(key, [])
        if not isinstance(value, list):
            raise ValueError(f"manifest {key} must be a list")
        return value

    shards = metadata.get("shards", [])
    if isinstance(shards, dict):
        shards = [{"path": path, "size_bytes": size} for path, size in shards.items()]
    if not isinstance(shards, list):
        raise ValueError("manifest shards must be a list or a path-to-size mapping")

    declared = shards + entries(metadata, "bundle_files")
    if "bundle_files" in metadata and "num_chips" in metadata:
        if type(metadata["num_chips"]) is not int or len(metadata["bundle_files"]) != metadata["num_chips"]:
            raise ValueError("manifest bundle_files count does not match num_chips")

    present = 0
    for tensor in entries(metadata, "tensors"):
        if not isinstance(tensor, dict):
            raise ValueError("invalid manifest tensor entry")
        if tensor.get("present") is False:
            continue
        present += 1
        if tensor.get("storage") == "chunked":
            chunks = entries(tensor, "chunks")
            if not chunks:
                raise ValueError("manifest chunked tensor has no chunks")
            for chunk in chunks:
                if not isinstance(chunk, dict) or not entries(chunk, "objects"):
                    raise ValueError("manifest chunk has no shard objects")
                declared.extend(chunk["objects"])
    return declared, present if "tensors" in metadata else None


def _shard_descriptor(entry: Any) -> tuple[str, int | None]:
    if isinstance(entry, str) and entry:
        return entry, None
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not entry["path"]:
        raise ValueError("invalid manifest shard path")
    name = entry["path"]
    size_fields = [entry[key] for key in ("nbytes", "size_bytes", "size", "bytes") if key in entry]
    for size in size_fields:
        if type(size) is not int or size < 0 or size != size_fields[0]:
            raise ValueError(f"{name!r}: invalid manifest shard byte size")
    return name, size_fields[0] if size_fields else None


def _pack_file(root: Path, name: str) -> tuple[Path, int]:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{name!r}: path is outside the checkpoint directory")
    try:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"{name!r}: path is outside the checkpoint directory")
        info = path.stat()
    except FileNotFoundError as exc:
        raise ValueError(f"{name!r}: missing shard") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
        raise ValueError(f"{name!r}: shard is empty or not a regular file")
    return path, info.st_size


class ModelArtifactIntegrityAuditorV3:
    """Check local artifacts before opening any TPU or reading GGUF weights."""

    def __init__(
        self, expected_num_layers: int = 48, expected_num_experts: int | None = None,
        require_Core_tensors: tuple[str, ...] = ("token_embd.weight", "output_norm.weight"),
    ):
        self.expected_num_layers = expected_num_layers
        self.expected_num_experts = expected_num_experts
        self.require_Core_tensors = require_Core_tensors

    def audit_gguf_file(self, path: Path | str) -> IntegrityAuditReportV3:
        try:
            with Path(path).open("rb") as stream:
                file_size = os.fstat(stream.fileno()).st_size
                version, metadata, tensors, data_start = parse_gguf_header_and_tensor_table(
                    stream, total_file_bytes=file_size,
                )
        except (OSError, ValueError) as exc:
            return IntegrityAuditReportV3(False, "gguf", None, 0, {}, (str(exc),), ())

        errors = []
        names = set()
        layers = set()
        alignment = metadata.get("general.alignment", 32)
        max_end = 0
        for tensor in sorted(tensors, key=lambda item: item.offset):
            name = tensor.name
            if name in names:
                errors.append(f"duplicate tensor name {name!r}")
            names.add(name)
            parts = name.split(".", 2)
            if len(parts) == 3 and parts[0] == "blk" and parts[2]:
                layers.add(parts[1])
            if tensor.offset < 0 or tensor.offset % alignment:
                errors.append(f"{name!r}: tensor offset {tensor.offset} is not aligned to {alignment}")
            try:
                size = ggml_tensor_nbytes(tensor.ggml_type, tensor.dimensions[::-1])
            except ValueError as exc:
                errors.append(f"{name!r}: {exc}")
                continue
            end = tensor.offset + size
            if tensor.offset < max_end:
                errors.append(f"{name!r}: tensor payload overlaps a preceding tensor")
            if data_start + end > file_size:
                errors.append(f"{name!r}: tensor payload extends past the file bounds")
            max_end = max(end, max_end)

        errors.extend(f"missing required tensor {name!r}" for name in self.require_Core_tensors if name not in names)
        errors.extend(f"missing tensor for blk.{layer}" for layer in range(self.expected_num_layers)
                      if str(layer) not in layers)
        for key, value in metadata.items():
            field = key.rsplit(".", 1)[-1]
            if field == "block_count":
                expected = self.expected_num_layers
            elif field == "expert_count":
                expected = self.expected_num_experts
            elif field == "head_dim" or key.endswith((".attention.key_length", ".attention.value_length")):
                expected = HEAD_DIM
            else:
                continue
            if expected is not None and (type(value) is not int or value != expected):
                errors.append(f"{key}: expected {expected}, got {value!r}")
        return IntegrityAuditReportV3(not errors, "gguf", version, len(tensors), metadata, tuple(errors), ())

    def audit_sharded_pack_dir(self, directory: Path | str, *, check_scales: bool = True) -> IntegrityAuditReportV3:
        try:
            root = Path(directory).resolve()
            if not root.is_dir():
                raise ValueError("checkpoint directory is missing")
        except (OSError, ValueError, RuntimeError) as exc:
            return IntegrityAuditReportV3(False, "sharded_dir", None, 0, {}, (str(exc),), ())

        errors = []
        warnings = []
        metadata = {}
        declared = []
        tensor_count = None
        manifest = root / "manifest.json"
        if manifest.exists() or manifest.is_symlink():
            try:
                path, size = _pack_file(root, "manifest.json")
                if size > _MAX_MANIFEST_BYTES:
                    raise ValueError("manifest exceeds the size limit")
                with path.open("rb") as stream:
                    raw = stream.read(size + 1)
                if len(raw) != size:
                    raise ValueError("manifest size changed while reading")
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    raise ValueError("manifest must contain a JSON object")
                metadata = payload
                declared, tensor_count = _manifest_entries(metadata)
            except (OSError, ValueError, RuntimeError) as exc:
                errors.append(f"manifest.json: {exc}")

        # When the manifest covers the pack and scale checks are disabled,
        # there is no reason to walk the directory.
        shards = {}
        try:
            if not declared or check_scales:
                for path in root.rglob("*"):
                    if path.suffix.lower() in {".npy", ".npz"} and not path.is_dir():
                        shards[path.relative_to(root).as_posix()] = None
            if declared:
                for entry in declared:
                    try:
                        name, size = _shard_descriptor(entry)
                        if size is not None and shards.get(name) not in (None, size):
                            raise ValueError(f"{name!r}: conflicting manifest shard sizes")
                        if size is not None or name not in shards:
                            shards[name] = size
                    except ValueError as exc:
                        errors.append(str(exc))
        except OSError as exc:
            errors.append(str(exc))

        if not shards:
            errors.append("no checkpoint shard files found")
        scale_files = 0
        for name, expected_size in shards.items():
            try:
                path, size = _pack_file(root, name)
                if expected_size is not None and size != expected_size:
                    errors.append(f"{name!r}: shard size is {size} bytes, expected {expected_size}")
                label = Path(name)
                stem = label.stem.lower()
                if check_scales and label.suffix.lower() == ".npy" and ("scale" in stem or "_sc" in stem):
                    scale_files += 1
                    scales = np.lib.format.open_memmap(path, mode="r")
                    errors.extend(audit_scale_array_health(name, scales))
            except (OSError, ValueError, EOFError, OverflowError, RuntimeError) as exc:
                errors.append(f"{name!r}: {exc}")
        if check_scales and not scale_files:
            warnings.append("no standalone .npy scales found; packed scales were not inspected")
        if tensor_count is None:
            tensor_count = len(shards)
        return IntegrityAuditReportV3(not errors, "sharded_dir", None, tensor_count, metadata,
                                      tuple(errors), tuple(warnings))
