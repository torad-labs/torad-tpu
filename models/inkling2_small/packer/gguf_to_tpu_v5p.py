"""Streaming GGUF v2/v3 -> 4-chip TPU v5p (EP=4, TP=4) weight packer for Inkling 2 Small.

Reads Inkling 2 Small GGUF files (such as `Inkling-2-Small-abliterated-e4853745-Q3_K_M-imatrix.gguf`,
283.5 GB) via zero-copy `mmap`, streams ONE expert at a time through bit-exact GGML dequantization,
and repacks experts + attention/sconv/attn_res/router/norm weights directly into TPU v5p tile
layouts:
  - `moe.gate.{lo2,hi1,scales}` & `moe.up.{lo2,hi1,scales}`: `Packed3BitWeights` (EP=4)
  - `moe.down.{q4,scales}`: `Packed4BitWeights` (EP=4)
  - `attn.{q,k,v,gate,rel,sink,o}_proj`, `attn.{q,rel}_clip`, `attn.{k,v}_conv`,
    `attn.{k,v}_conv_proj`: head-sharded (TP=4)
  - `attn.rel_bias_rev_pad`: transformed via `prepare_rel_proj_rev_padded` (`(16, 1152)` bf16)
  - Norms, post-convs, AttnRes queries, router: replicated (`f32`)

Every GGUF tensor name, GGML inner-first axis order (`[ne0, ne1, ne2]` -> NumPy `(ne2, ne1, ne0)`),
`ffn_gate_up_exps` split (`[:I]` = gate, `[I:2I]` = up), and short-conv tap reversal (`.T[::-1]`)
is verified 1:1 against `torad-llama.cpp/src/models/inkling2.cpp`, `src/llama-graph.cpp`,
`src/llama-arch.cpp`, and `conversion/inkling2.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import re
import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Sequence

import jax.numpy as jnp
import ml_dtypes
import numpy as np
from safetensors.numpy import save_file as safetensors_save_file

from models.inkling2_small.packer.ggml_dequant import (
    BufferLike,
    GGMLType,
    GGML_TYPE_INFO,
    dequantize_tensor,
    expert_slice_byte_range,
    ggml_row_nbytes,
    ggml_tensor_nbytes,
)
from models.inkling2_small.ref.moe_3bit_gate_up_situ import (
    GROUPS_PER_SUPERTILE as MOE3_GROUPS_PER_SUPERTILE,
    K_SUPER_TILE as MOE3_K_SUPER_TILE,
    quantize_pack_3bit_tpu,
)
from models.inkling2_small.ref.moe_4bit_down import (
    GROUPS_PER_TILE as MOE4_GROUPS_PER_TILE,
    K_TILE as MOE4_K_TILE,
    quantize_pack_4bit_tpu,
)
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE as REL_PAGE_SIZE,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.spec import D_REL, REL_EXTENT, V5P_NUM_CHIPS

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32
_SUPPORTED_GGUF_VERSIONS = (2, 3)


class GGUFValueType(IntEnum):
    """GGUF KV metadata value types (`ggml/include/gguf.h`)."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


_SCALAR_STRUCT: dict[GGUFValueType, tuple[str, int]] = {
    GGUFValueType.UINT8: ("B", 1),
    GGUFValueType.INT8: ("b", 1),
    GGUFValueType.UINT16: ("H", 2),
    GGUFValueType.INT16: ("h", 2),
    GGUFValueType.UINT32: ("I", 4),
    GGUFValueType.INT32: ("i", 4),
    GGUFValueType.FLOAT32: ("f", 4),
    GGUFValueType.BOOL: ("B", 1),
    GGUFValueType.UINT64: ("Q", 8),
    GGUFValueType.INT64: ("q", 8),
    GGUFValueType.FLOAT64: ("d", 8),
}

# Fallback (block_elems, block_bytes) for GGML types outside the dequantized set so
# GGUFReader can index arbitrary GGUF headers without failing on unused tensors.
_EXTRA_GGML_BLOCK_SIZES: dict[int, tuple[int, int]] = {
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4
    43: (1, 1),     # F8_E4M3
}


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _ggml_any_nbytes(ggml_type: int, shape: Sequence[int]) -> int:
    if ggml_type in GGML_TYPE_INFO:
        return ggml_tensor_nbytes(GGMLType(ggml_type), shape)
    if ggml_type not in _EXTRA_GGML_BLOCK_SIZES:
        raise ValueError(f"Unknown ggml_type id {ggml_type} in GGUF tensor table")
    block_elems, block_bytes = _EXTRA_GGML_BLOCK_SIZES[ggml_type]
    ne0 = int(shape[-1])
    if ne0 % block_elems != 0:
        raise ValueError(
            f"ne0={ne0} not divisible by block_elems={block_elems} for ggml_type={ggml_type}"
        )
    n_rows = math.prod(int(d) for d in shape[:-1]) if len(shape) > 1 else 1
    return n_rows * (ne0 // block_elems) * block_bytes


def _ggml_type_name(ggml_type: int) -> str:
    if ggml_type in GGML_TYPE_INFO:
        return GGML_TYPE_INFO[GGMLType(ggml_type)].name
    return f"GGML_TYPE_{ggml_type}"


@dataclass(frozen=True)
class GGUFTensorInfo:
    """Metadata and absolute byte location of a tensor inside a GGUF file."""

    name: str
    ggml_dims: tuple[int, ...]  # GGML inner-first [ne0, ne1, ...]
    shape: tuple[int, ...]      # NumPy C-order (..., ne1, ne0)
    ggml_type: int
    offset: int                 # Relative to `data_offset`
    data_offset: int            # Absolute byte offset in file
    nbytes: int


class GGUFReader:
    """Zero-copy `mmap` streaming reader for GGUF v2 and v3 files."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        self.file_size = os.fstat(self._file.fileno()).st_size
        self._mm: mmap.mmap | None = None
        if self.file_size < 24:
            self._file.close()
            raise ValueError(f"File too small ({self.file_size} B) to be a valid GGUF file")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        if hasattr(self._mm, "madvise") and hasattr(mmap, "MADV_SEQUENTIAL"):
            try:
                self._mm.madvise(mmap.MADV_SEQUENTIAL)
            except OSError:
                pass
        self.version: int = 0
        self.alignment: int = GGUF_DEFAULT_ALIGNMENT
        self.data_offset: int = 0
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        try:
            self._parse_header()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> GGUFReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _require_mm(self) -> mmap.mmap:
        if self._mm is None:
            raise ValueError("GGUFReader is closed")
        return self._mm

    def _parse_header(self) -> None:
        mm = self._require_mm()
        if self.file_size < 24:
            raise ValueError(f"File too small ({self.file_size} B) to be a valid GGUF file")
        magic = mm[0:4]
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r}, expected {GGUF_MAGIC!r}")

        version, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, 4)
        if version not in _SUPPORTED_GGUF_VERSIONS:
            raise ValueError(
                f"Unsupported GGUF version {version}; expected one of {_SUPPORTED_GGUF_VERSIONS}"
            )
        self.version = version
        pos = 24

        def read_str(offset: int, *, errors: str = "strict") -> tuple[str, int]:
            (length,) = struct.unpack_from("<Q", mm, offset)
            start = offset + 8
            end = start + length
            return mm[start:end].decode("utf-8", errors=errors), end

        def read_value(vtype: GGUFValueType, offset: int) -> tuple[Any, int]:
            if vtype == GGUFValueType.STRING:
                return read_str(offset, errors="replace")
            if vtype == GGUFValueType.ARRAY:
                elem_type_raw, count = struct.unpack_from("<IQ", mm, offset)
                offset += 12
                elem_type = GGUFValueType(elem_type_raw)
                if elem_type == GGUFValueType.STRING:
                    arr: list[Any] = []
                    for _ in range(count):
                        s, offset = read_str(offset, errors="replace")
                        arr.append(s)
                    return arr, offset
                if elem_type == GGUFValueType.ARRAY:
                    arr = []
                    for _ in range(count):
                        v, offset = read_value(GGUFValueType.ARRAY, offset)
                        arr.append(v)
                    return arr, offset
                fmt_code, elem_size = _SCALAR_STRUCT[elem_type]
                if count == 0:
                    return [], offset
                vals = struct.unpack_from(f"<{count}{fmt_code}", mm, offset)
                offset += count * elem_size
                if elem_type == GGUFValueType.BOOL:
                    return [bool(x) for x in vals], offset
                return list(vals), offset

            fmt_code, size = _SCALAR_STRUCT[vtype]
            (val,) = struct.unpack_from(f"<{fmt_code}", mm, offset)
            if vtype == GGUFValueType.BOOL:
                val = bool(val)
            return val, offset + size

        for _ in range(n_kv):
            key, pos = read_str(pos, errors="strict")
            (vtype_raw,) = struct.unpack_from("<I", mm, pos)
            pos += 4
            val, pos = read_value(GGUFValueType(vtype_raw), pos)
            self.metadata[key] = val

        alignment = int(self.metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid general.alignment={alignment} (must be positive power of 2)")
        self.alignment = alignment

        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name, pos = read_str(pos, errors="strict")
            (n_dims,) = struct.unpack_from("<I", mm, pos)
            pos += 4
            dims = struct.unpack_from(f"<{n_dims}Q", mm, pos)
            pos += 8 * n_dims
            ggml_type, rel_offset = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            raw_tensors.append((name, tuple(int(d) for d in dims), int(ggml_type), int(rel_offset)))

        self.data_offset = _align_up(pos, self.alignment) if n_tensors > 0 else pos

        for name, ggml_dims, ggml_type, rel_offset in raw_tensors:
            np_shape = tuple(reversed(ggml_dims))
            nbytes = _ggml_any_nbytes(ggml_type, np_shape)
            abs_offset = self.data_offset + rel_offset
            if abs_offset + nbytes > self.file_size:
                raise ValueError(
                    f"Tensor {name!r} spans [{abs_offset}, {abs_offset + nbytes}) "
                    f"beyond file size {self.file_size}"
                )
            self.tensors[name] = GGUFTensorInfo(
                name=name,
                ggml_dims=ggml_dims,
                shape=np_shape,
                ggml_type=ggml_type,
                offset=rel_offset,
                data_offset=abs_offset,
                nbytes=nbytes,
            )

    def tensor_view(self, name: str) -> memoryview:
        """Return a zero-copy `memoryview` slice for a tensor's raw bytes.

        Callers should use `with reader.tensor_view(name) as mv:` so the export is
        released before `reader.close()`.
        """
        mm = self._require_mm()
        info = self.tensors[name]
        mv = memoryview(mm)
        try:
            return mv[info.data_offset : info.data_offset + info.nbytes]
        finally:
            mv.release()

    def slice_view(self, name: str, rel_start: int, rel_end: int) -> memoryview:
        """Return a zero-copy `memoryview` slice `[rel_start:rel_end]` inside tensor `name`."""
        mm = self._require_mm()
        info = self.tensors[name]
        if not (0 <= rel_start <= rel_end <= info.nbytes):
            raise ValueError(
                f"Slice [{rel_start}:{rel_end}] out of bounds for {name!r} ({info.nbytes} B)"
            )
        mv = memoryview(mm)
        try:
            return mv[info.data_offset + rel_start : info.data_offset + rel_end]
        finally:
            mv.release()

    def dequantize(self, name: str) -> np.ndarray:
        """Dequantize a full tensor to `np.float32` in NumPy C-order `(..., ne1, ne0)`."""
        info = self.tensors[name]
        with self.tensor_view(name) as mv:
            return dequantize_tensor(mv, info.ggml_type, info.shape)

    def dequantize_rows(self, name: str, row_start: int, row_end: int) -> np.ndarray:
        """Stream-dequantize rows `[row_start:row_end]` of a 2D tensor `(N, K)`."""
        info = self.tensors[name]
        if len(info.shape) != 2:
            raise ValueError(f"Expected 2D tensor for dequantize_rows, got {name!r} {info.shape}")
        n_rows, ne0 = info.shape
        if not (0 <= row_start <= row_end <= n_rows):
            raise ValueError(f"Row slice [{row_start}:{row_end}] out of range [0, {n_rows}]")
        row_bytes = ggml_row_nbytes(info.ggml_type, ne0)
        b0 = row_start * row_bytes
        b1 = row_end * row_bytes
        with self.slice_view(name, b0, b1) as mv:
            return dequantize_tensor(mv, info.ggml_type, (row_end - row_start, ne0))

    def dequantize_expert(
        self,
        name: str,
        expert_idx: int,
        row_start: int = 0,
        row_end: int | None = None,
    ) -> np.ndarray:
        """Stream-dequantize rows `[row_start:row_end]` of ONE expert from a 3D `(E, R, K)` tensor."""
        info = self.tensors[name]
        b0, b1 = expert_slice_byte_range(
            info.ggml_type, info.shape, expert_idx, row_start=row_start, row_end=row_end
        )
        eff_end = info.shape[1] if row_end is None else row_end
        sub_shape = (eff_end - row_start, info.shape[2])
        with self.slice_view(name, b0, b1) as mv:
            return dequantize_tensor(mv, info.ggml_type, sub_shape)


# ---------------------------------------------------------------------------
# Minimal GGUF v2/v3 writer (for tests and synthetic checkpoint generation)
# ---------------------------------------------------------------------------
def _infer_gguf_value_type(value: Any) -> tuple[GGUFValueType, Any]:
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], GGUFValueType):
        return value[0], value[1]
    if isinstance(value, bool):
        return GGUFValueType.BOOL, value
    if isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            return GGUFValueType.UINT32, value
        if -0x80000000 <= value <= 0x7FFFFFFF:
            return GGUFValueType.INT32, value
        return GGUFValueType.INT64, value
    if isinstance(value, float):
        return GGUFValueType.FLOAT32, value
    if isinstance(value, str):
        return GGUFValueType.STRING, value
    if isinstance(value, (list, tuple)):
        return GGUFValueType.ARRAY, list(value)
    raise TypeError(f"Cannot infer GGUFValueType for value of type {type(value).__name__}")


def _encode_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _encode_gguf_value(vtype: GGUFValueType, value: Any) -> bytes:
    if vtype == GGUFValueType.STRING:
        return _encode_gguf_str(str(value))
    if vtype == GGUFValueType.ARRAY:
        items = list(value)
        if len(items) == 0:
            return struct.pack("<IQ", int(GGUFValueType.UINT32), 0)
        elem_type, _ = _infer_gguf_value_type(items[0])
        parts = [struct.pack("<IQ", int(elem_type), len(items))]
        for item in items:
            _, unpacked = _infer_gguf_value_type(item)
            parts.append(_encode_gguf_value(elem_type, unpacked))
        return b"".join(parts)
    fmt_code, _ = _SCALAR_STRUCT[vtype]
    if vtype == GGUFValueType.BOOL:
        return struct.pack("<B", 1 if value else 0)
    return struct.pack(f"<{fmt_code}", value)


def write_minimal_gguf(
    path: str | os.PathLike[str],
    metadata: dict[str, Any],
    tensors: Sequence[tuple[str, Sequence[int], GGMLType | int, BufferLike]],
    *,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
    version: int = 3,
) -> Path:
    """Write a spec-exact GGUF v2/v3 file.

    Args:
        path: Destination `.gguf` path.
        metadata: Mapping of GGUF KV keys to Python values or `(GGUFValueType, value)` pairs.
        tensors: Sequence of `(name, numpy_shape, ggml_type, raw_bytes)` tuples.
            `numpy_shape` is C-order `(..., ne1, ne0)` and is written reversed as GGML
            `[ne0, ne1, ...]`. `raw_bytes` must have exact length `ggml_tensor_nbytes`.
        alignment: Power-of-two tensor data alignment (default 32).
        version: GGUF format version (2 or 3).
    """
    if version not in _SUPPORTED_GGUF_VERSIONS:
        raise ValueError(f"Unsupported GGUF version {version}")
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment={alignment} must be a positive power of 2")

    kv = dict(metadata)
    if alignment != GGUF_DEFAULT_ALIGNMENT and "general.alignment" not in kv:
        kv["general.alignment"] = (GGUFValueType.UINT32, alignment)
    elif "general.alignment" in kv:
        _, alignment_val = _infer_gguf_value_type(kv["general.alignment"])
        alignment = int(alignment_val)

    # Validate tensors and compute aligned relative offsets
    prepared: list[tuple[str, tuple[int, ...], int, memoryview, int]] = []
    rel_offset = 0
    for name, np_shape, gtype, payload in tensors:
        shape_t = tuple(int(d) for d in np_shape)
        ggml_dims = tuple(reversed(shape_t))
        gtype_int = int(gtype)
        expected = _ggml_any_nbytes(gtype_int, shape_t)
        mv = memoryview(payload).cast("B")
        if len(mv) != expected:
            mv.release()
            raise ValueError(
                f"Payload for {name!r} has {len(mv)} B, expected {expected} B "
                f"for {_ggml_type_name(gtype_int)} shape {shape_t}"
            )
        prepared.append((name, ggml_dims, gtype_int, mv, rel_offset))
        rel_offset = _align_up(rel_offset + expected, alignment)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with out_path.open("wb") as f:
            f.write(GGUF_MAGIC)
            f.write(struct.pack("<IQQ", version, len(prepared), len(kv)))

            for key, raw_val in kv.items():
                vtype, val = _infer_gguf_value_type(raw_val)
                f.write(_encode_gguf_str(key))
                f.write(struct.pack("<I", int(vtype)))
                f.write(_encode_gguf_value(vtype, val))

            for name, ggml_dims, gtype_int, _, tensor_off in prepared:
                f.write(_encode_gguf_str(name))
                f.write(struct.pack("<I", len(ggml_dims)))
                f.write(struct.pack(f"<{len(ggml_dims)}Q", *ggml_dims))
                f.write(struct.pack("<IQ", gtype_int, tensor_off))

            if prepared:
                cur = f.tell()
                data_start = _align_up(cur, alignment)
                if data_start > cur:
                    f.write(b"\x00" * (data_start - cur))

                for _, _, _, mv, tensor_off in prepared:
                    target = data_start + tensor_off
                    now = f.tell()
                    if target > now:
                        f.write(b"\x00" * (target - now))
                    f.write(mv)
    finally:
        for _, _, _, mv, _ in prepared:
            mv.release()

    return out_path


# ---------------------------------------------------------------------------
# Inkling 2 Small -> 4-chip TPU v5p (EP=4, TP=4) weight packer
# ---------------------------------------------------------------------------
_BLK_RE = re.compile(r"^blk\.(\d+)\.")


def _to_bf16_np(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=ml_dtypes.bfloat16)


def _to_f32_np(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float32)


def _dtype_label(arr: np.ndarray) -> str:
    if arr.dtype == ml_dtypes.bfloat16:
        return "bfloat16"
    return str(arr.dtype)


def _discover_layers(reader: GGUFReader) -> list[int]:
    ids: set[int] = set()
    for name in reader.tensors:
        m = _BLK_RE.match(name)
        if m:
            ids.add(int(m.group(1)))
    return sorted(ids)


def _infer_layer_dims(reader: GGUFReader, layer_id: int) -> dict[str, Any]:
    """Infer exact dimensions for layer `layer_id` from GGUF tensor shapes."""
    p = f"blk.{layer_id}."

    is_swa = (p + "attn_norm.weight") in reader.tensors
    has_fused_gu = (p + "ffn_gate_up_exps.weight") in reader.tensors
    if has_fused_gu:
        e_total, two_i, hidden = reader.tensors[p + "ffn_gate_up_exps.weight"].shape
        if two_i % 2 != 0:
            raise ValueError(f"Layer {layer_id}: odd gate_up dim {two_i}")
        inter = two_i // 2
    elif (p + "ffn_gate_exps.weight") in reader.tensors:
        e_total, inter, hidden = reader.tensors[p + "ffn_gate_exps.weight"].shape
    else:
        raise KeyError(
            f"Layer {layer_id}: missing both {p}ffn_gate_up_exps.weight and {p}ffn_gate_exps.weight"
        )

    down_shape = reader.tensors[p + "ffn_down_exps.weight"].shape
    if down_shape != (e_total, hidden, inter):
        raise ValueError(
            f"Layer {layer_id}: ffn_down_exps shape {down_shape} != {(e_total, hidden, inter)}"
        )

    # Attention dimensions (optional if a minimal GGUF only contains MoE tensors,
    # though full Inkling 2 GGUFs always include them)
    has_attn = (p + "attn_q.weight") in reader.tensors
    h_q = h_kv = head_dim = d_rel = rel_extent = sconv_w = 0
    if has_attn:
        q_clip_name = p + "attn_q_clip.weight"
        if q_clip_name in reader.tensors:
            h_q, head_dim = reader.tensors[q_clip_name].shape
        else:
            q_rows = reader.tensors[p + "attn_q.weight"].shape[0]
            hc = reader.metadata.get("inkling2.attention.head_count", 48)
            h_q = int(hc[layer_id] if isinstance(hc, list) else hc)
            head_dim = q_rows // h_q

        k_rows = reader.tensors[p + "attn_k.weight"].shape[0]
        if k_rows % head_dim != 0:
            raise ValueError(f"Layer {layer_id}: attn_k rows {k_rows} not divisible by head_dim={head_dim}")
        h_kv = k_rows // head_dim

        rel_bias_name = p + "attn_rel_bias.weight"
        if rel_bias_name in reader.tensors:
            rel_extent, d_rel = reader.tensors[rel_bias_name].shape
        elif (p + "attn_rel_clip.weight") in reader.tensors:
            _, d_rel = reader.tensors[p + "attn_rel_clip.weight"].shape
            rel_extent = REL_EXTENT

        if (p + "attn_k_conv.weight") in reader.tensors:
            sconv_w = reader.tensors[p + "attn_k_conv.weight"].shape[1]

    return {
        "is_swa": is_swa,
        "has_fused_gate_up": has_fused_gu,
        "has_attn": has_attn,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "n_routed_experts": e_total,
        "num_q_heads": h_q,
        "num_kv_heads": h_kv,
        "head_dim": head_dim,
        "d_rel": d_rel,
        "rel_extent": rel_extent,
        "sconv_kernel_size": sconv_w,
    }


def _prepare_rel_bias_rev_pad(rel_bias_gguf: np.ndarray) -> np.ndarray:
    """Convert GGUF `attn_rel_bias.weight` `(rel_extent, d_rel)` -> `(d_rel, rel_extent + 128)` bf16."""
    rel_proj = np.ascontiguousarray(rel_bias_gguf.T, dtype=np.float32)  # (d_rel, rel_extent)
    if rel_proj.shape == (D_REL, REL_EXTENT):
        out = prepare_rel_proj_rev_padded(jnp.asarray(rel_proj, dtype=jnp.float32))
        return np.ascontiguousarray(np.asarray(out), dtype=ml_dtypes.bfloat16)
    rev = np.ascontiguousarray(rel_proj[:, ::-1], dtype=ml_dtypes.bfloat16)
    pad = np.zeros((rel_proj.shape[0], REL_PAGE_SIZE), dtype=ml_dtypes.bfloat16)
    return np.ascontiguousarray(np.concatenate([rev, pad], axis=1))


def _record_tensor_meta(
    meta: dict[str, Any],
    key: str,
    arr: np.ndarray,
    source_name: str,
    source_ggml_type: int,
) -> None:
    meta[key] = {
        "shape": list(arr.shape),
        "dtype": _dtype_label(arr),
        "nbytes": int(arr.nbytes),
        "source": source_name,
        "source_ggml_type": _ggml_type_name(source_ggml_type),
    }


def _pack_global_tensors(
    reader: GGUFReader,
    out_dir: Path,
    num_chips: int,
) -> dict[str, dict[str, Any]]:
    """Stream-pack non-layer global tensors (embeddings, output head, global norms/queries)."""
    global_names = (
        "token_embd.weight",
        "token_embd_norm.weight",
        "output_res_query.weight",
        "output_norm.weight",
        "output.weight",
    )
    present = [n for n in global_names if n in reader.tensors]
    if not present:
        return {}

    replicated: dict[str, tuple[np.ndarray, str, int]] = {}
    for name in ("token_embd_norm.weight", "output_res_query.weight", "output_norm.weight"):
        if name in reader.tensors:
            info = reader.tensors[name]
            replicated[name] = (_to_f32_np(reader.dequantize(name)), name, info.ggml_type)

    results: dict[str, dict[str, Any]] = {}
    for chip in range(num_chips):
        tensors_out: dict[str, np.ndarray] = {}
        tensor_meta: dict[str, Any] = {}

        for key, (arr, src, gtype) in replicated.items():
            tensors_out[key] = arr
            _record_tensor_meta(tensor_meta, key, arr, src, gtype)

        # Vocab-parallel TP sharding for token_embd and output (streams only chip's vocab slice)
        if "token_embd.weight" in reader.tensors:
            info = reader.tensors["token_embd.weight"]
            v_total = info.shape[0]
            if v_total % num_chips == 0:
                v_loc = v_total // num_chips
                w_slice = reader.dequantize_rows("token_embd.weight", chip * v_loc, (chip + 1) * v_loc)
            else:
                w_slice = reader.dequantize("token_embd.weight")
            arr = _to_bf16_np(w_slice)
            tensors_out["token_embd.weight"] = arr
            _record_tensor_meta(tensor_meta, "token_embd.weight", arr, info.name, info.ggml_type)

        if "output.weight" in reader.tensors:
            info = reader.tensors["output.weight"]
            v_total = info.shape[0]
            if v_total % num_chips == 0:
                v_loc = v_total // num_chips
                w_slice = reader.dequantize_rows("output.weight", chip * v_loc, (chip + 1) * v_loc)
            else:
                w_slice = reader.dequantize("output.weight")
            # GGML (V_local, D) -> TPU linear weight (D, V_local)
            arr = _to_bf16_np(w_slice.T)
            tensors_out["output.weight"] = arr
            _record_tensor_meta(tensor_meta, "output.weight", arr, info.name, info.ggml_type)

        chip_dir = out_dir / f"chip_{chip}"
        chip_dir.mkdir(parents=True, exist_ok=True)
        shard_path = chip_dir / "globals.safetensors"
        safetensors_save_file(tensors_out, str(shard_path))
        file_bytes = shard_path.stat().st_size
        results[f"chip_{chip}"] = {
            "path": f"chip_{chip}/globals.safetensors",
            "file_bytes": file_bytes,
            "total_tensor_bytes": sum(int(a.nbytes) for a in tensors_out.values()),
            "tensors": tensor_meta,
        }

    return results


def _collect_layer_non_expert_shards(
    reader: GGUFReader,
    layer_id: int,
    dims: dict[str, Any],
    num_chips: int,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, Any]]]:
    """Dequantize and TP-shard all non-expert tensors for one layer across `num_chips`."""
    p = f"blk.{layer_id}."
    hidden = dims["hidden_size"]
    e_total = dims["n_routed_experts"]
    h_q = dims["num_q_heads"]
    h_kv = dims["num_kv_heads"]
    head_dim = dims["head_dim"]
    d_rel = dims["d_rel"]
    sconv_w = dims["sconv_kernel_size"]

    per_chip_tensors: list[dict[str, np.ndarray]] = [{} for _ in range(num_chips)]
    per_chip_meta: list[dict[str, Any]] = [{} for _ in range(num_chips)]

    def put_replicated(dst_key: str, arr: np.ndarray, src_name: str, src_type: int) -> None:
        arr_c = np.ascontiguousarray(arr)
        for c in range(num_chips):
            per_chip_tensors[c][dst_key] = arr_c
            _record_tensor_meta(per_chip_meta[c], dst_key, arr_c, src_name, src_type)

    def put_sharded(dst_key: str, shards: list[np.ndarray], src_name: str, src_type: int) -> None:
        for c, arr in enumerate(shards):
            arr_c = np.ascontiguousarray(arr)
            per_chip_tensors[c][dst_key] = arr_c
            _record_tensor_meta(per_chip_meta[c], dst_key, arr_c, src_name, src_type)

    # ---- Norms (replicated f32) ----
    for src_suffix, dst_key in (
        ("attn_norm.weight", "attn_norm.weight"),
        ("attn_q_inp_norm.weight", "attn.q_inp_norm.weight"),
        ("attn_k_inp_norm.weight", "attn.k_inp_norm.weight"),
        ("attn_v_inp_norm.weight", "attn.v_inp_norm.weight"),
        ("ffn_norm.weight", "ffn_norm.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            put_replicated(dst_key, _to_f32_np(reader.dequantize(src)), src, info.ggml_type)

    # ---- Block Attention Residual queries (replicated f32) ----
    for src_suffix, dst_key in (
        ("attn_res_query.weight", "attn_res_query.weight"),
        ("ffn_res_query.weight", "ffn_res_query.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            put_replicated(dst_key, _to_f32_np(reader.dequantize(src)), src, info.ggml_type)

    # ---- MoE router (replicated f32; GGML (E, D) -> TPU (D, E)) ----
    router_src = p + "ffn_gate_inp.weight"
    if router_src in reader.tensors:
        info = reader.tensors[router_src]
        w_router = reader.dequantize(router_src)  # (E, D)
        if w_router.shape != (e_total, hidden):
            raise ValueError(
                f"Layer {layer_id}: router shape {w_router.shape} != {(e_total, hidden)}"
            )
        put_replicated("moe.router.weight", _to_f32_np(w_router.T), router_src, info.ggml_type)

    for bias_suffix in ("exp_probs_b.bias", "ffn_exp_probs_b.bias"):
        bias_src = p + bias_suffix
        if bias_src in reader.tensors:
            info = reader.tensors[bias_src]
            put_replicated("moe.router.bias", _to_f32_np(reader.dequantize(bias_src)), bias_src, info.ggml_type)
            break

    # ---- Post-attention & post-FFN short convolutions (replicated f32; GGML (D, W) -> (W, D) lag-0 first) ----
    for src_suffix, dst_key in (
        ("attn_post_conv.weight", "attn.post_conv.weight"),
        ("ffn_post_conv.weight", "ffn_post_conv.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            w_conv = reader.dequantize(src)  # (D, W), oldest tap first
            # Undo `convert_hf_to_gguf` `.flip(0).T` -> (W, D) with lag 0 (current) at index 0
            w_tpu = _to_f32_np(w_conv.T[::-1])
            put_replicated(dst_key, w_tpu, src, info.ggml_type)

    if not dims["has_attn"]:
        return per_chip_tensors, per_chip_meta

    if h_q % num_chips != 0 or h_kv % num_chips != 0:
        raise ValueError(
            f"Layer {layer_id}: H_q={h_q}, H_kv={h_kv} must both be divisible by num_chips={num_chips}"
        )
    h_q_loc = h_q // num_chips
    h_kv_loc = h_kv // num_chips

    # ---- Attention column-parallel Q-head projections: GGML (H_q * dim, D) -> TPU (D, H_q_loc * dim) bf16 ----
    for src_suffix, dst_key, per_head_dim in (
        ("attn_q.weight", "attn.q_proj.weight", head_dim),
        ("attn_gate.weight", "attn.gate_proj.weight", head_dim),
        ("attn_rel.weight", "attn.rel_proj.weight", d_rel),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            w = reader.dequantize(src).reshape(h_q, per_head_dim, hidden)
            shards = [
                _to_bf16_np(
                    w[c * h_q_loc : (c + 1) * h_q_loc].reshape(h_q_loc * per_head_dim, hidden).T
                )
                for c in range(num_chips)
            ]
            put_sharded(dst_key, shards, src, info.ggml_type)

    # ---- Sink projection: GGML (H_q, D) -> TPU (D, H_q_loc) bf16 ----
    sink_src = p + "attn_sink_proj.weight"
    if sink_src in reader.tensors:
        info = reader.tensors[sink_src]
        w = reader.dequantize(sink_src)  # (H_q, D)
        shards = [
            _to_bf16_np(w[c * h_q_loc : (c + 1) * h_q_loc].T) for c in range(num_chips)
        ]
        put_sharded("attn.sink_proj.weight", shards, sink_src, info.ggml_type)

    # ---- Attention row-parallel O projection: GGML (D, H_q * D_h) -> TPU (H_q_loc * D_h, D) bf16 ----
    o_src = p + "attn_output.weight"
    if o_src in reader.tensors:
        info = reader.tensors[o_src]
        w = reader.dequantize(o_src).reshape(hidden, h_q, head_dim)
        shards = [
            _to_bf16_np(
                w[:, c * h_q_loc : (c + 1) * h_q_loc, :].reshape(hidden, h_q_loc * head_dim).T
            )
            for c in range(num_chips)
        ]
        put_sharded("attn.o_proj.weight", shards, o_src, info.ggml_type)

    # ---- Attention K/V projections: GGML (H_kv * D_h, D) -> TPU (D, H_kv_loc * D_h) bf16 ----
    for src_suffix, dst_key in (
        ("attn_k.weight", "attn.k_proj.weight"),
        ("attn_v.weight", "attn.v_proj.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            w = reader.dequantize(src).reshape(h_kv, head_dim, hidden)
            shards = [
                _to_bf16_np(
                    w[c * h_kv_loc : (c + 1) * h_kv_loc].reshape(h_kv_loc * head_dim, hidden).T
                )
                for c in range(num_chips)
            ]
            put_sharded(dst_key, shards, src, info.ggml_type)

    # ---- Q & R L2-clip scales: GGML (H_q, D_h / D_rel) -> TPU (H_q_loc, D_h / D_rel) f32 ----
    for src_suffix, dst_key in (
        ("attn_q_clip.weight", "attn.q_clip.weight"),
        ("attn_rel_clip.weight", "attn.rel_clip.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            w = reader.dequantize(src)
            shards = [
                _to_f32_np(w[c * h_q_loc : (c + 1) * h_q_loc]) for c in range(num_chips)
            ]
            put_sharded(dst_key, shards, src, info.ggml_type)

    # ---- Relative-position bias table -> `prepare_rel_proj_rev_padded` (replicated bf16) ----
    rel_bias_src = p + "attn_rel_bias.weight"
    if rel_bias_src in reader.tensors:
        info = reader.tensors[rel_bias_src]
        w_bias = reader.dequantize(rel_bias_src)  # (rel_extent, d_rel)
        rev_pad = _prepare_rel_bias_rev_pad(w_bias)
        put_replicated("attn.rel_bias_rev_pad", rev_pad, rel_bias_src, info.ggml_type)

    # ---- K & V static short convs: GGML (H_kv * D_h, W) -> TPU (W, H_kv_loc, D_h) f32 (lag-0 first) ----
    for src_suffix, dst_key in (
        ("attn_k_conv.weight", "attn.k_conv.weight"),
        ("attn_v_conv.weight", "attn.v_conv.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            w_conv = reader.dequantize(src)  # (H_kv * D_h, W), oldest tap first
            # Undo `.flip(0).T` -> (W, H_kv, D_h) with lag 0 (current) at index 0
            w_lag0 = w_conv.T[::-1].reshape(sconv_w, h_kv, head_dim)
            shards = [
                _to_f32_np(w_lag0[:, c * h_kv_loc : (c + 1) * h_kv_loc, :])
                for c in range(num_chips)
            ]
            put_sharded(dst_key, shards, src, info.ggml_type)

    # ---- Global-layer dynamic K/V conv tap projections: GGML (H_kv * W, D) -> TPU (D, H_kv_loc * W) bf16 ----
    for src_suffix, dst_key in (
        ("attn_k_conv_proj.weight", "attn.k_conv_proj.weight"),
        ("attn_v_conv_proj.weight", "attn.v_conv_proj.weight"),
    ):
        src = p + src_suffix
        if src in reader.tensors:
            info = reader.tensors[src]
            w = reader.dequantize(src).reshape(h_kv, sconv_w, hidden)
            shards = [
                _to_bf16_np(
                    w[c * h_kv_loc : (c + 1) * h_kv_loc].reshape(h_kv_loc * sconv_w, hidden).T
                )
                for c in range(num_chips)
            ]
            put_sharded(dst_key, shards, src, info.ggml_type)

    return per_chip_tensors, per_chip_meta


def _stream_pack_chip_experts(
    reader: GGUFReader,
    layer_id: int,
    chip: int,
    dims: dict[str, Any],
    num_chips: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Stream ONE expert at a time for `(layer_id, chip)` into TPU 3-bit gate/up & 4-bit down tiles."""
    p = f"blk.{layer_id}."
    hidden = dims["hidden_size"]
    inter = dims["intermediate_size"]
    e_total = dims["n_routed_experts"]
    e_local = e_total // num_chips
    e_start = chip * e_local

    if hidden % MOE3_K_SUPER_TILE != 0 or inter % 128 != 0:
        raise ValueError(
            f"Layer {layer_id}: gate/up (K={hidden}, N={inter}) must satisfy K%512==0 and N%128==0"
        )
    if inter % MOE4_K_TILE != 0 or hidden % 128 != 0:
        raise ValueError(
            f"Layer {layer_id}: down (K={inter}, N={hidden}) must satisfy K%256==0 and N%128==0"
        )

    kp_gu = hidden // MOE3_K_SUPER_TILE
    kp_dn = inter // MOE4_K_TILE

    gate_lo2 = np.empty((e_local, kp_gu, 32, inter), dtype=np.uint32)
    gate_hi1 = np.empty((e_local, kp_gu, 16, inter), dtype=np.uint32)
    gate_scales = np.empty((e_local, kp_gu, MOE3_GROUPS_PER_SUPERTILE, inter), dtype=ml_dtypes.bfloat16)

    up_lo2 = np.empty((e_local, kp_gu, 32, inter), dtype=np.uint32)
    up_hi1 = np.empty((e_local, kp_gu, 16, inter), dtype=np.uint32)
    up_scales = np.empty((e_local, kp_gu, MOE3_GROUPS_PER_SUPERTILE, inter), dtype=ml_dtypes.bfloat16)

    down_q4 = np.empty((e_local, kp_dn, 32, hidden), dtype=np.uint32)
    down_scales = np.empty((e_local, kp_dn, MOE4_GROUPS_PER_TILE, hidden), dtype=ml_dtypes.bfloat16)

    has_fused_gu = dims["has_fused_gate_up"]
    gu_name = p + "ffn_gate_up_exps.weight"
    gate_name = gu_name if has_fused_gu else (p + "ffn_gate_exps.weight")
    up_name = gu_name if has_fused_gu else (p + "ffn_up_exps.weight")
    down_name = p + "ffn_down_exps.weight"

    gate_info = reader.tensors[gate_name]
    up_info = reader.tensors[up_name]
    down_info = reader.tensors[down_name]

    for local_e in range(e_local):
        global_e = e_start + local_e

        # Gate: GGUF rows [0 : inter] of (2*inter, hidden) -> transpose to (hidden, inter)
        w_gate_nk = (
            reader.dequantize_expert(gu_name, global_e, row_start=0, row_end=inter)
            if has_fused_gu
            else reader.dequantize_expert(gate_name, global_e)
        )
        p_gate = quantize_pack_3bit_tpu(np.ascontiguousarray(w_gate_nk.T))
        gate_lo2[local_e] = np.asarray(p_gate.lo2, dtype=np.uint32)
        gate_hi1[local_e] = np.asarray(p_gate.hi1, dtype=np.uint32)
        gate_scales[local_e] = np.asarray(p_gate.scales, dtype=ml_dtypes.bfloat16)
        del w_gate_nk, p_gate

        # Up: GGUF rows [inter : 2*inter] of (2*inter, hidden) -> transpose to (hidden, inter)
        w_up_nk = (
            reader.dequantize_expert(gu_name, global_e, row_start=inter, row_end=2 * inter)
            if has_fused_gu
            else reader.dequantize_expert(up_name, global_e)
        )
        p_up = quantize_pack_3bit_tpu(np.ascontiguousarray(w_up_nk.T))
        up_lo2[local_e] = np.asarray(p_up.lo2, dtype=np.uint32)
        up_hi1[local_e] = np.asarray(p_up.hi1, dtype=np.uint32)
        up_scales[local_e] = np.asarray(p_up.scales, dtype=ml_dtypes.bfloat16)
        del w_up_nk, p_up

        # Down: GGUF (hidden, inter) -> transpose to (inter, hidden)
        w_down_nk = reader.dequantize_expert(down_name, global_e)
        p_down = quantize_pack_4bit_tpu(np.ascontiguousarray(w_down_nk.T))
        down_q4[local_e] = np.asarray(p_down.q4, dtype=np.uint32)
        down_scales[local_e] = np.asarray(p_down.scales, dtype=ml_dtypes.bfloat16)
        del w_down_nk, p_down

    tensors_out = {
        "moe.gate.lo2": gate_lo2,
        "moe.gate.hi1": gate_hi1,
        "moe.gate.scales": gate_scales,
        "moe.up.lo2": up_lo2,
        "moe.up.hi1": up_hi1,
        "moe.up.scales": up_scales,
        "moe.down.q4": down_q4,
        "moe.down.scales": down_scales,
    }
    meta: dict[str, Any] = {}
    for k, src_name, src_type in (
        ("moe.gate.lo2", gate_name, gate_info.ggml_type),
        ("moe.gate.hi1", gate_name, gate_info.ggml_type),
        ("moe.gate.scales", gate_name, gate_info.ggml_type),
        ("moe.up.lo2", up_name, up_info.ggml_type),
        ("moe.up.hi1", up_name, up_info.ggml_type),
        ("moe.up.scales", up_name, up_info.ggml_type),
        ("moe.down.q4", down_name, down_info.ggml_type),
        ("moe.down.scales", down_name, down_info.ggml_type),
    ):
        _record_tensor_meta(meta, k, tensors_out[k], src_name, src_type)

    return tensors_out, meta


def pack_gguf_to_v5p_shards(
    gguf_path: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    num_chips: int = V5P_NUM_CHIPS,
    layers: Sequence[int] | None = None,
    include_globals: bool = True,
) -> dict[str, Any]:
    """Stream-pack an Inkling 2 GGUF checkpoint into per-chip TPU v5p safetensors + manifest.

    Writes:
      - `<out_dir>/chip_{c}/layer_{L:02d}.safetensors` for each chip `c` and layer `L`
      - `<out_dir>/chip_{c}/globals.safetensors` (when global embed/output tensors exist)
      - `<out_dir>/manifest.json` with exact shapes, dtypes, and byte counts.
    """
    if num_chips <= 0:
        raise ValueError(f"num_chips must be positive, got {num_chips}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for c in range(num_chips):
        (out_path / f"chip_{c}").mkdir(parents=True, exist_ok=True)

    with GGUFReader(gguf_path) as reader:
        available_layers = _discover_layers(reader)
        if not available_layers:
            raise ValueError(f"No `blk.<L>.*` layers found in {gguf_path}")

        if layers is None:
            target_layers = available_layers
        else:
            missing = sorted(set(int(x) for x in layers) - set(available_layers))
            if missing:
                raise ValueError(f"Requested layers {missing} not present in {gguf_path}")
            target_layers = sorted(set(int(x) for x in layers))

        first_dims = _infer_layer_dims(reader, target_layers[0])
        if first_dims["n_routed_experts"] % num_chips != 0:
            raise ValueError(
                f"n_routed_experts={first_dims['n_routed_experts']} not divisible by num_chips={num_chips}"
            )

        manifest_shards: dict[str, dict[str, Any]] = {
            f"chip_{c}": {"layers": {}} for c in range(num_chips)
        }
        total_tensor_bytes = 0
        total_file_bytes = 0
        swa_layers: list[int] = []
        global_layers: list[int] = []

        if include_globals:
            global_shards = _pack_global_tensors(reader, out_path, num_chips)
            for chip_key, g_info in global_shards.items():
                manifest_shards[chip_key]["globals"] = g_info
                total_tensor_bytes += g_info["total_tensor_bytes"]
                total_file_bytes += g_info["file_bytes"]

        for layer_id in target_layers:
            dims = _infer_layer_dims(reader, layer_id)
            if dims["is_swa"]:
                swa_layers.append(layer_id)
            else:
                global_layers.append(layer_id)

            non_exp_tensors, non_exp_meta = _collect_layer_non_expert_shards(
                reader, layer_id, dims, num_chips
            )

            for chip in range(num_chips):
                exp_tensors, exp_meta = _stream_pack_chip_experts(
                    reader, layer_id, chip, dims, num_chips
                )
                combined_tensors = {**non_exp_tensors[chip], **exp_tensors}
                combined_meta = {**non_exp_meta[chip], **exp_meta}

                shard_rel = f"chip_{chip}/layer_{layer_id:02d}.safetensors"
                shard_path = out_path / shard_rel
                safetensors_save_file(combined_tensors, str(shard_path))

                file_bytes = shard_path.stat().st_size
                layer_tensor_bytes = sum(int(a.nbytes) for a in combined_tensors.values())
                total_file_bytes += file_bytes
                total_tensor_bytes += layer_tensor_bytes

                manifest_shards[f"chip_{chip}"]["layers"][str(layer_id)] = {
                    "path": shard_rel,
                    "is_swa": bool(dims["is_swa"]),
                    "file_bytes": file_bytes,
                    "total_tensor_bytes": layer_tensor_bytes,
                    "tensors": combined_meta,
                }
                del exp_tensors, combined_tensors

            del non_exp_tensors

        manifest: dict[str, Any] = {
            "format": "inkling2_tpu_v5p_shards_v1",
            "source_gguf": str(Path(gguf_path).name),
            "source_size_bytes": reader.file_size,
            "gguf_version": reader.version,
            "num_chips": num_chips,
            "ep": num_chips,
            "tp": num_chips,
            "layers_packed": target_layers,
            "model_config": {
                "hidden_size": first_dims["hidden_size"],
                "intermediate_size": first_dims["intermediate_size"],
                "n_routed_experts": first_dims["n_routed_experts"],
                "experts_per_chip": first_dims["n_routed_experts"] // num_chips,
                "num_q_heads": first_dims["num_q_heads"],
                "q_heads_per_chip": first_dims["num_q_heads"] // num_chips if first_dims["num_q_heads"] else 0,
                "num_kv_heads": first_dims["num_kv_heads"],
                "kv_heads_per_chip": first_dims["num_kv_heads"] // num_chips if first_dims["num_kv_heads"] else 0,
                "head_dim": first_dims["head_dim"],
                "d_rel": first_dims["d_rel"],
                "rel_extent": first_dims["rel_extent"],
                "sconv_kernel_size": first_dims["sconv_kernel_size"],
                "swa_layers": swa_layers,
                "global_layers": global_layers,
            },
            "total_packed_bytes": total_tensor_bytes,
            "total_shard_file_bytes": total_file_bytes,
            "shards": manifest_shards,
        }

    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _parse_layers_arg(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            out.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stream-pack an Inkling 2 Small GGUF checkpoint into 4-chip TPU v5p shards."
    )
    parser.add_argument("--gguf", required=True, help="Path to input Inkling 2 GGUF file")
    parser.add_argument("--out-dir", required=True, help="Output directory for chip shards + manifest.json")
    parser.add_argument("--num-chips", type=int, default=V5P_NUM_CHIPS, help="Number of TPU v5p chips (EP=TP)")
    parser.add_argument(
        "--layers",
        default=None,
        help="Optional layer subset (e.g. '0,1,5' or '0-5'); defaults to all layers in GGUF",
    )
    parser.add_argument(
        "--no-globals",
        action="store_true",
        help="Skip packing token_embd/output/global norm tensors",
    )
    args = parser.parse_args(argv)
    manifest = pack_gguf_to_v5p_shards(
        args.gguf,
        args.out_dir,
        num_chips=args.num_chips,
        layers=_parse_layers_arg(args.layers),
        include_globals=not args.no_globals,
    )
    print(
        f"Packed {len(manifest['layers_packed'])} layers across {manifest['num_chips']} chips -> "
        f"{args.out_dir} ({manifest['total_shard_file_bytes'] / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
