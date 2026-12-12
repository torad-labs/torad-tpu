"""Bit-exact pure-NumPy GGML tensor dequantizers matching llama.cpp `ggml-quants.c`.

Supported GGML types (verified against `torad-llama.cpp/ggml/include/ggml.h` and
`ggml/src/ggml-common.h`):
  - `F32  (0)`  : 1 elem / 4 B
  - `F16  (1)`  : 1 elem / 2 B
  - `Q8_0 (8)`  : 32 elems / 34 B
  - `Q3_K (11)` : 256 elems / 110 B
  - `Q4_K (12)` : 256 elems / 144 B
  - `Q5_K (13)` : 256 elems / 176 B
  - `Q6_K (14)` : 256 elems / 210 B
  - `BF16 (30)` : 1 elem / 2 B

Shape convention:
  GGML stores dimensions inner-first `[ne0, ne1, ne2, ...]`, where `ne0` is the
  contiguous quantized dimension (in_features / K). This module uses standard NumPy
  C-contiguous shapes `(..., ne1, ne0)` where `shape[-1] == ne0`.
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import NamedTuple, Sequence

import numpy as np

BufferLike = bytes | bytearray | memoryview | np.ndarray


class GGMLType(IntEnum):
    """GGML tensor type IDs from `ggml/include/ggml.h` (`enum ggml_type`)."""

    F32 = 0
    F16 = 1
    Q8_0 = 8
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    BF16 = 30


class GGMLTypeInfo(NamedTuple):
    """Block geometry for a GGML storage format."""

    name: str
    block_elems: int
    block_bytes: int


GGML_TYPE_INFO: dict[GGMLType, GGMLTypeInfo] = {
    GGMLType.F32: GGMLTypeInfo("F32", 1, 4),
    GGMLType.F16: GGMLTypeInfo("F16", 1, 2),
    GGMLType.Q8_0: GGMLTypeInfo("Q8_0", 32, 34),
    GGMLType.Q3_K: GGMLTypeInfo("Q3_K", 256, 110),
    GGMLType.Q4_K: GGMLTypeInfo("Q4_K", 256, 144),
    GGMLType.Q5_K: GGMLTypeInfo("Q5_K", 256, 176),
    GGMLType.Q6_K: GGMLTypeInfo("Q6_K", 256, 210),
    GGMLType.BF16: GGMLTypeInfo("BF16", 1, 2),
}

# Packed little-endian structured dtypes mirroring `ggml/src/ggml-common.h`
_Q8_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (32,))], align=False)
_Q3_K_DTYPE = np.dtype(
    [("hmask", "u1", (32,)), ("qs", "u1", (64,)), ("scales", "u1", (12,)), ("d", "<f2")],
    align=False,
)
_Q4_K_DTYPE = np.dtype(
    [("d", "<f2"), ("dmin", "<f2"), ("scales", "u1", (12,)), ("qs", "u1", (128,))],
    align=False,
)
_Q5_K_DTYPE = np.dtype(
    [
        ("d", "<f2"),
        ("dmin", "<f2"),
        ("scales", "u1", (12,)),
        ("qh", "u1", (32,)),
        ("qs", "u1", (128,)),
    ],
    align=False,
)
_Q6_K_DTYPE = np.dtype(
    [("ql", "u1", (128,)), ("qh", "u1", (64,)), ("scales", "i1", (16,)), ("d", "<f2")],
    align=False,
)

assert _Q8_0_DTYPE.itemsize == 34
assert _Q3_K_DTYPE.itemsize == 110
assert _Q4_K_DTYPE.itemsize == 144
assert _Q5_K_DTYPE.itemsize == 176
assert _Q6_K_DTYPE.itemsize == 210


def _resolve_type(ggml_type: GGMLType | int) -> GGMLType:
    try:
        t = GGMLType(int(ggml_type))
    except ValueError as exc:
        raise ValueError(f"Unsupported ggml_type id: {ggml_type}") from exc
    return t


def ggml_row_nbytes(ggml_type: GGMLType | int, ne0: int) -> int:
    """Return exact byte length of one contiguous GGML row of length `ne0`."""
    t = _resolve_type(ggml_type)
    info = GGML_TYPE_INFO[t]
    if ne0 < 0 or ne0 % info.block_elems != 0:
        raise ValueError(
            f"ne0={ne0} must be a non-negative multiple of {info.block_elems} for {info.name}"
        )
    return (ne0 // info.block_elems) * info.block_bytes


def ggml_tensor_nbytes(ggml_type: GGMLType | int, shape: Sequence[int]) -> int:
    """Return exact byte length for a tensor with NumPy shape `(..., ne0)`."""
    if len(shape) == 0:
        raise ValueError("Tensor shape must have at least 1 dimension")
    ne0 = int(shape[-1])
    n_rows = math.prod(int(d) for d in shape[:-1]) if len(shape) > 1 else 1
    if n_rows < 0:
        raise ValueError(f"Invalid negative dimension in shape {tuple(shape)}")
    return n_rows * ggml_row_nbytes(ggml_type, ne0)


def expert_slice_byte_range(
    ggml_type: GGMLType | int,
    shape: Sequence[int],
    expert_idx: int,
    row_start: int = 0,
    row_end: int | None = None,
) -> tuple[int, int]:
    """Return `(byte_start, byte_end)` for rows `[row_start:row_end]` of one expert.

    Args:
        ggml_type: GGML storage type.
        shape: 3D NumPy shape `(num_experts, rows_per_expert, ne0)` (GGML `[ne0, rows, E]`).
        expert_idx: Index in `[0, num_experts)`.
        row_start: Inclusive starting row within the expert.
        row_end: Exclusive ending row within the expert (defaults to `rows_per_expert`).
    """
    if len(shape) != 3:
        raise ValueError(f"Expected 3D expert tensor shape (E, R, K), got {tuple(shape)}")
    num_experts, rows_per_expert, ne0 = int(shape[0]), int(shape[1]), int(shape[2])
    if not (0 <= expert_idx < num_experts):
        raise IndexError(f"expert_idx={expert_idx} out of range [0, {num_experts})")
    if row_end is None:
        row_end = rows_per_expert
    if not (0 <= row_start <= row_end <= rows_per_expert):
        raise ValueError(
            f"Invalid row slice [{row_start}:{row_end}] for rows_per_expert={rows_per_expert}"
        )
    row_bytes = ggml_row_nbytes(ggml_type, ne0)
    expert_bytes = rows_per_expert * row_bytes
    byte_start = expert_idx * expert_bytes + row_start * row_bytes
    byte_end = expert_idx * expert_bytes + row_end * row_bytes
    return byte_start, byte_end


def _as_byte_view(raw_bytes: BufferLike) -> memoryview:
    return memoryview(raw_bytes).cast("B")


def _unpack_scales_mins_k4(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 12-byte Q4_K / Q5_K scales+mins (`get_scale_min_k4` in `ggml-quants.c`)."""
    sc_lo = scales[:, 0:4] & np.uint8(63)
    mn_lo = scales[:, 4:8] & np.uint8(63)
    sc_hi = (scales[:, 8:12] & np.uint8(0x0F)) | ((scales[:, 0:4] >> np.uint8(6)) << np.uint8(4))
    mn_hi = (scales[:, 8:12] >> np.uint8(4)) | ((scales[:, 4:8] >> np.uint8(6)) << np.uint8(4))
    return np.concatenate([sc_lo, sc_hi], axis=1), np.concatenate([mn_lo, mn_hi], axis=1)


def dequantize_f32(raw_bytes: BufferLike) -> np.ndarray:
    mv = _as_byte_view(raw_bytes)
    if len(mv) % 4 != 0:
        raise ValueError(f"F32 buffer length {len(mv)} is not a multiple of 4")
    return np.array(np.frombuffer(mv, dtype="<f4"), dtype=np.float32, copy=True)


def dequantize_f16(raw_bytes: BufferLike) -> np.ndarray:
    mv = _as_byte_view(raw_bytes)
    if len(mv) % 2 != 0:
        raise ValueError(f"F16 buffer length {len(mv)} is not a multiple of 2")
    return np.frombuffer(mv, dtype="<f2").astype(np.float32)


def dequantize_bf16(raw_bytes: BufferLike) -> np.ndarray:
    mv = _as_byte_view(raw_bytes)
    if len(mv) % 2 != 0:
        raise ValueError(f"BF16 buffer length {len(mv)} is not a multiple of 2")
    u16 = np.frombuffer(mv, dtype="<u2")
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def dequantize_q8_0(raw_bytes: BufferLike) -> np.ndarray:
    """Bit-exact vectorized `dequantize_row_q8_0` (`ggml-quants.c`)."""
    mv = _as_byte_view(raw_bytes)
    if len(mv) % 34 != 0:
        raise ValueError(f"Q8_0 buffer length {len(mv)} is not a multiple of 34")
    nb = len(mv) // 34
    if nb == 0:
        return np.empty((0,), dtype=np.float32)
    blocks = np.frombuffer(mv, dtype=_Q8_0_DTYPE)
    d = blocks["d"].astype(np.float32)  # (nb,)
    qs = blocks["qs"].astype(np.float32)  # (nb, 32)
    return (qs * d[:, None]).reshape(nb * 32)


def dequantize_q3_k(raw_bytes: BufferLike) -> np.ndarray:
    """Bit-exact vectorized `dequantize_row_q3_K` (`ggml-quants.c`)."""
    mv = _as_byte_view(raw_bytes)
    if len(mv) % 110 != 0:
        raise ValueError(f"Q3_K buffer length {len(mv)} is not a multiple of 110")
    nb = len(mv) // 110
    if nb == 0:
        return np.empty((0,), dtype=np.float32)
    blocks = np.frombuffer(mv, dtype=_Q3_K_DTYPE)

    sc_raw = blocks["scales"]  # (nb, 12) uint8
    s0 = (sc_raw[:, 0:4] & np.uint8(0x0F)) | (
        ((sc_raw[:, 8:12] >> np.uint8(0)) & np.uint8(0x03)) << np.uint8(4)
    )
    s1 = (sc_raw[:, 4:8] & np.uint8(0x0F)) | (
        ((sc_raw[:, 8:12] >> np.uint8(2)) & np.uint8(0x03)) << np.uint8(4)
    )
    s2 = ((sc_raw[:, 0:4] >> np.uint8(4)) & np.uint8(0x0F)) | (
        ((sc_raw[:, 8:12] >> np.uint8(4)) & np.uint8(0x03)) << np.uint8(4)
    )
    s3 = ((sc_raw[:, 4:8] >> np.uint8(4)) & np.uint8(0x0F)) | (
        ((sc_raw[:, 8:12] >> np.uint8(6)) & np.uint8(0x03)) << np.uint8(4)
    )
    scales_i32 = np.concatenate([s0, s1, s2, s3], axis=1).astype(np.int32) - 32  # (nb, 16)

    qs = blocks["qs"].reshape(nb, 2, 32)
    hm = blocks["hmask"]  # (nb, 32)

    shifts_q = np.array([0, 2, 4, 6], dtype=np.uint8)[None, None, :, None]
    low2 = (qs[:, :, None, :] >> shifts_q) & np.uint8(3)  # (nb, 2, 4, 32)

    hm_shifts = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.uint8)[None, :, :, None]
    hm_bit = (hm[:, None, None, :] >> hm_shifts) & np.uint8(1)  # (nb, 2, 4, 32)

    q_signed = (low2.astype(np.int32) - np.where(hm_bit != 0, 0, 4)).reshape(nb, 16, 16)

    d_all = blocks["d"].astype(np.float32)  # (nb,)
    dl = d_all[:, None] * scales_i32.astype(np.float32)  # (nb, 16)
    return (dl[:, :, None] * q_signed.astype(np.float32)).reshape(nb * 256)


def dequantize_q4_k(raw_bytes: BufferLike) -> np.ndarray:
    """Bit-exact vectorized `dequantize_row_q4_K` (`ggml-quants.c`)."""
    mv = _as_byte_view(raw_bytes)
    if len(mv) % 144 != 0:
        raise ValueError(f"Q4_K buffer length {len(mv)} is not a multiple of 144")
    nb = len(mv) // 144
    if nb == 0:
        return np.empty((0,), dtype=np.float32)
    blocks = np.frombuffer(mv, dtype=_Q4_K_DTYPE)

    d = blocks["d"].astype(np.float32)
    dmin = blocks["dmin"].astype(np.float32)
    sc, mn = _unpack_scales_mins_k4(blocks["scales"])

    qs = blocks["qs"].reshape(nb, 4, 32)
    q_all = np.stack([qs & np.uint8(0x0F), qs >> np.uint8(4)], axis=2).reshape(nb, 8, 32)

    d_sub = (d[:, None] * sc.astype(np.float32))[:, :, None]
    m_sub = (dmin[:, None] * mn.astype(np.float32))[:, :, None]
    return (d_sub * q_all.astype(np.float32) - m_sub).reshape(nb * 256)


def dequantize_q5_k(raw_bytes: BufferLike) -> np.ndarray:
    """Bit-exact vectorized `dequantize_row_q5_K` (`ggml-quants.c`)."""
    mv = _as_byte_view(raw_bytes)
    if len(mv) % 176 != 0:
        raise ValueError(f"Q5_K buffer length {len(mv)} is not a multiple of 176")
    nb = len(mv) // 176
    if nb == 0:
        return np.empty((0,), dtype=np.float32)
    blocks = np.frombuffer(mv, dtype=_Q5_K_DTYPE)

    d = blocks["d"].astype(np.float32)
    dmin = blocks["dmin"].astype(np.float32)
    sc, mn = _unpack_scales_mins_k4(blocks["scales"])

    ql = blocks["qs"].reshape(nb, 4, 32)
    q_lo4 = np.stack([ql & np.uint8(0x0F), ql >> np.uint8(4)], axis=2).reshape(nb, 8, 32)

    qh = blocks["qh"]  # (nb, 32)
    shifts = np.arange(8, dtype=np.uint8)[None, :, None]
    q_hi1 = ((qh[:, None, :] >> shifts) & np.uint8(1)) << np.uint8(4)
    q5 = (q_lo4 + q_hi1).astype(np.float32)

    d_sub = (d[:, None] * sc.astype(np.float32))[:, :, None]
    m_sub = (dmin[:, None] * mn.astype(np.float32))[:, :, None]
    return (d_sub * q5 - m_sub).reshape(nb * 256)


def dequantize_q6_k(raw_bytes: BufferLike) -> np.ndarray:
    """Bit-exact vectorized `dequantize_row_q6_K` (`ggml-quants.c`)."""
    mv = _as_byte_view(raw_bytes)
    if len(mv) % 210 != 0:
        raise ValueError(f"Q6_K buffer length {len(mv)} is not a multiple of 210")
    nb = len(mv) // 210
    if nb == 0:
        return np.empty((0,), dtype=np.float32)
    blocks = np.frombuffer(mv, dtype=_Q6_K_DTYPE)

    d = blocks["d"].astype(np.float32)  # (nb,)
    ql = blocks["ql"].reshape(nb, 2, 64)
    ql_a = ql[:, :, 0:32]
    ql_b = ql[:, :, 32:64]
    qh = blocks["qh"].reshape(nb, 2, 32)
    scales = blocks["scales"]  # (nb, 16) int8

    q1 = (
        (ql_a & np.uint8(0x0F)) | (((qh >> np.uint8(0)) & np.uint8(3)) << np.uint8(4))
    ).astype(np.int32) - 32
    q2 = (
        (ql_b & np.uint8(0x0F)) | (((qh >> np.uint8(2)) & np.uint8(3)) << np.uint8(4))
    ).astype(np.int32) - 32
    q3 = (
        (ql_a >> np.uint8(4)) | (((qh >> np.uint8(4)) & np.uint8(3)) << np.uint8(4))
    ).astype(np.int32) - 32
    q4 = (
        (ql_b >> np.uint8(4)) | (((qh >> np.uint8(6)) & np.uint8(3)) << np.uint8(4))
    ).astype(np.int32) - 32

    q_all = np.stack([q1, q2, q3, q4], axis=2).reshape(nb, 16, 16)
    ds = (d[:, None] * scales.astype(np.float32))[:, :, None]
    return (ds * q_all.astype(np.float32)).reshape(nb * 256)


_DEQUANT_DISPATCH = {
    GGMLType.F32: dequantize_f32,
    GGMLType.F16: dequantize_f16,
    GGMLType.BF16: dequantize_bf16,
    GGMLType.Q8_0: dequantize_q8_0,
    GGMLType.Q3_K: dequantize_q3_k,
    GGMLType.Q4_K: dequantize_q4_k,
    GGMLType.Q5_K: dequantize_q5_k,
    GGMLType.Q6_K: dequantize_q6_k,
}


def dequantize_tensor(
    raw_bytes: BufferLike,
    ggml_type: GGMLType | int,
    shape: Sequence[int],
) -> np.ndarray:
    """Dequantize a GGML tensor byte buffer into a contiguous `float32` NumPy array.

    Args:
        raw_bytes: Raw tensor payload bytes (or zero-copy `memoryview` slice).
        ggml_type: GGML storage type enum or integer ID.
        shape: Target NumPy shape `(..., ne0)` where `shape[-1]` is the inner GGML dim.
    """
    t = _resolve_type(ggml_type)
    target_shape = tuple(int(d) for d in shape)
    expected_bytes = ggml_tensor_nbytes(t, target_shape)
    mv = _as_byte_view(raw_bytes)
    if len(mv) != expected_bytes:
        raise ValueError(
            f"Byte length mismatch for {t.name} shape {target_shape}: "
            f"got {len(mv)} B, expected {expected_bytes} B"
        )
    flat = _DEQUANT_DISPATCH[t](mv)
    return flat.reshape(target_shape)


def dequantize_expert_slice(
    raw_bytes: BufferLike,
    ggml_type: GGMLType | int,
    shape: Sequence[int],
    expert_idx: int,
    row_start: int = 0,
    row_end: int | None = None,
) -> np.ndarray:
    """Zero-copy stream-dequantize rows `[row_start:row_end]` of ONE expert `(rows, ne0)`.

    When `raw_bytes` is a `memoryview` over a memory-mapped GGUF file, only the pages
    backing the requested single expert slice are touched.
    """
    t = _resolve_type(ggml_type)
    target_shape = tuple(int(d) for d in shape)
    expected_total = ggml_tensor_nbytes(t, target_shape)
    mv = _as_byte_view(raw_bytes)
    if len(mv) != expected_total:
        raise ValueError(
            f"Expert tensor byte length mismatch for {t.name} shape {target_shape}: "
            f"got {len(mv)} B, expected {expected_total} B"
        )
    byte_start, byte_end = expert_slice_byte_range(
        t, target_shape, expert_idx, row_start=row_start, row_end=row_end
    )
    eff_row_end = target_shape[1] if row_end is None else row_end
    sub_shape = (eff_row_end - row_start, target_shape[2])
    with mv[byte_start:byte_end] as sub_mv:
        return dequantize_tensor(sub_mv, t, sub_shape)
