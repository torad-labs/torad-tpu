"""Tests for the Inkling 2 Small streaming GGUF -> 4-chip TPU v5p weight packer.

Covers:
  1. Bit-exact (0 ULP) unit tests for GGML dequantizers (`F32`, `F16`, `BF16`, `Q8_0`,
     `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) against:
       - Independently constructed hand-computed reference blocks exercising edge signs,
         sub-block scales, `hmask`/`qh` high bits, and `dmin` offsets.
       - Direct scalar transliterations of `torad-llama.cpp/ggml/src/ggml-quants.c` over
         random multi-block byte payloads.
  2. Zero-copy single-expert streaming slice (`dequantize_expert_slice`).
  3. GGUF v2 & v3 `write_minimal_gguf` + `GGUFReader` round-trip (custom alignment,
     all KV types, GGML dimension reversal, clean mmap close).
  4. End-to-end synthetic Inkling 2 GGUF (`D=512, I=256, E=8, chips=4`, `Q3_K` gate+up,
     `Q5_K` layer-0 down + `Q4_K` layer-1 down, `BF16` attention, `F32` norms/convs/
     attn_res/router) -> `pack_gguf_to_v5p_shards` -> loads `chip_0` shards via
     `safetensors.flax.load_file` -> feeds packed tensors DIRECTLY into
     `moe_3bit_gate_up_situ_pallas` and `moe_4bit_down_pallas` in Pallas TPU interpret
     mode and asserts numerical match against dequantized FP32 matmuls.
"""

from __future__ import annotations

import functools
import json
import struct
from pathlib import Path

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from safetensors import safe_open
from safetensors.flax import load_file as flax_load_file

from harness import check_interpret
from models.inkling2_small.kernels.moe_3bit_gate_up_situ import (
    moe_3bit_gate_up_situ_pallas,
)
from models.inkling2_small.kernels.moe_4bit_down import moe_4bit_down_pallas
from models.inkling2_small.packer import (
    GGMLType,
    GGUFReader,
    GGUFValueType,
    dequantize_expert_slice,
    dequantize_tensor,
    ggml_tensor_nbytes,
    pack_gguf_to_v5p_shards,
    write_minimal_gguf,
)
from models.inkling2_small.ref.moe_3bit_gate_up_situ import (
    moe_3bit_gate_up_situ_ref,
    softcapped_situ,
)
from models.inkling2_small.ref.moe_4bit_down import moe_4bit_down_ref
from models.inkling2_small.ref.rel_paged_attention import prepare_rel_proj_rev_padded


# ---------------------------------------------------------------------------
# Scalar C-reference transliterations of `torad-llama.cpp/ggml/src/ggml-quants.c`
# ---------------------------------------------------------------------------
def _c_ref_get_scale_min_k4(j: int, q: bytes) -> tuple[int, int]:
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def _c_ref_dequant_q8_0(raw: bytes) -> np.ndarray:
    nb = len(raw) // 34
    out = np.empty(nb * 32, dtype=np.float32)
    for i in range(nb):
        blk = raw[i * 34 : (i + 1) * 34]
        d = np.float32(np.frombuffer(blk[0:2], dtype="<f2")[0])
        qs = np.frombuffer(blk[2:34], dtype=np.int8)
        for j in range(32):
            out[i * 32 + j] = np.float32(qs[j]) * d
    return out


def _c_ref_dequant_q3_k(raw: bytes) -> np.ndarray:
    nb = len(raw) // 110
    out = np.empty(nb * 256, dtype=np.float32)
    kmask1 = 0x03030303
    kmask2 = 0x0F0F0F0F
    for i in range(nb):
        blk = raw[i * 110 : (i + 1) * 110]
        hm = blk[0:32]
        qs = blk[32:96]
        sc_bytes = blk[96:108]
        d_all = np.float32(np.frombuffer(blk[108:110], dtype="<f2")[0])

        a0, a1, tmp = struct.unpack("<III", sc_bytes)
        aux = [
            (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4),
            (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4),
            ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
            ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4),
        ]
        scales = struct.unpack("<16b", struct.pack("<4I", *aux))

        y_idx = i * 256
        m = 1
        is_idx = 0
        q_off = 0
        for _n in range(0, 256, 128):
            shift = 0
            for _j in range(4):
                dl = np.float32(d_all * np.float32(scales[is_idx] - 32))
                is_idx += 1
                for l in range(16):
                    qval = ((qs[q_off + l] >> shift) & 3) - (0 if (hm[l] & m) else 4)
                    out[y_idx] = np.float32(dl * np.float32(qval))
                    y_idx += 1
                dl = np.float32(d_all * np.float32(scales[is_idx] - 32))
                is_idx += 1
                for l in range(16):
                    qval = ((qs[q_off + l + 16] >> shift) & 3) - (0 if (hm[l + 16] & m) else 4)
                    out[y_idx] = np.float32(dl * np.float32(qval))
                    y_idx += 1
                shift += 2
                m <<= 1
            q_off += 32
    return out


def _c_ref_dequant_q4_k(raw: bytes) -> np.ndarray:
    nb = len(raw) // 144
    out = np.empty(nb * 256, dtype=np.float32)
    for i in range(nb):
        blk = raw[i * 144 : (i + 1) * 144]
        d = np.float32(np.frombuffer(blk[0:2], dtype="<f2")[0])
        dmin = np.float32(np.frombuffer(blk[2:4], dtype="<f2")[0])
        scales = blk[4:16]
        qs = blk[16:144]

        y_idx = i * 256
        is_idx = 0
        q_off = 0
        for _j in range(0, 256, 64):
            sc1, m1_q = _c_ref_get_scale_min_k4(is_idx + 0, scales)
            d1 = np.float32(d * np.float32(sc1))
            m1 = np.float32(dmin * np.float32(m1_q))
            sc2, m2_q = _c_ref_get_scale_min_k4(is_idx + 1, scales)
            d2 = np.float32(d * np.float32(sc2))
            m2 = np.float32(dmin * np.float32(m2_q))
            for l in range(32):
                out[y_idx] = np.float32(d1 * np.float32(qs[q_off + l] & 0xF) - m1)
                y_idx += 1
            for l in range(32):
                out[y_idx] = np.float32(d2 * np.float32(qs[q_off + l] >> 4) - m2)
                y_idx += 1
            q_off += 32
            is_idx += 2
    return out


def _c_ref_dequant_q5_k(raw: bytes) -> np.ndarray:
    nb = len(raw) // 176
    out = np.empty(nb * 256, dtype=np.float32)
    for i in range(nb):
        blk = raw[i * 176 : (i + 1) * 176]
        d = np.float32(np.frombuffer(blk[0:2], dtype="<f2")[0])
        dmin = np.float32(np.frombuffer(blk[2:4], dtype="<f2")[0])
        scales = blk[4:16]
        qh = blk[16:48]
        ql = blk[48:176]

        y_idx = i * 256
        is_idx = 0
        q_off = 0
        u1, u2 = 1, 2
        for _j in range(0, 256, 64):
            sc1, m1_q = _c_ref_get_scale_min_k4(is_idx + 0, scales)
            d1 = np.float32(d * np.float32(sc1))
            m1 = np.float32(dmin * np.float32(m1_q))
            sc2, m2_q = _c_ref_get_scale_min_k4(is_idx + 1, scales)
            d2 = np.float32(d * np.float32(sc2))
            m2 = np.float32(dmin * np.float32(m2_q))
            for l in range(32):
                q = (ql[q_off + l] & 0xF) + (16 if (qh[l] & u1) else 0)
                out[y_idx] = np.float32(d1 * np.float32(q) - m1)
                y_idx += 1
            for l in range(32):
                q = (ql[q_off + l] >> 4) + (16 if (qh[l] & u2) else 0)
                out[y_idx] = np.float32(d2 * np.float32(q) - m2)
                y_idx += 1
            q_off += 32
            is_idx += 2
            u1 <<= 2
            u2 <<= 2
    return out


def _c_ref_dequant_q6_k(raw: bytes) -> np.ndarray:
    nb = len(raw) // 210
    out = np.empty(nb * 256, dtype=np.float32)
    for i in range(nb):
        blk = raw[i * 210 : (i + 1) * 210]
        ql = blk[0:128]
        qh = blk[128:192]
        sc = np.frombuffer(blk[192:208], dtype=np.int8)
        d = np.float32(np.frombuffer(blk[208:210], dtype="<f2")[0])

        y_off = i * 256
        ql_off = 0
        qh_off = 0
        sc_off = 0
        for _n in range(0, 256, 128):
            for l in range(32):
                is_idx = l // 16
                q1 = ((ql[ql_off + l + 0] & 0xF) | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[ql_off + l + 32] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[ql_off + l + 0] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32
                out[y_off + l + 0] = np.float32(np.float32(d * np.float32(sc[sc_off + is_idx + 0])) * np.float32(q1))
                out[y_off + l + 32] = np.float32(np.float32(d * np.float32(sc[sc_off + is_idx + 2])) * np.float32(q2))
                out[y_off + l + 64] = np.float32(np.float32(d * np.float32(sc[sc_off + is_idx + 4])) * np.float32(q3))
                out[y_off + l + 96] = np.float32(np.float32(d * np.float32(sc[sc_off + is_idx + 6])) * np.float32(q4))
            y_off += 128
            ql_off += 64
            qh_off += 32
            sc_off += 8
    return out


# ---------------------------------------------------------------------------
# Compact encoders (used to synthesize realistic Q3_K / Q4_K / Q5_K / BF16 GGUF tensors)
# ---------------------------------------------------------------------------
def _encode_bf16(arr: np.ndarray) -> bytes:
    bf = np.ascontiguousarray(arr, dtype=ml_dtypes.bfloat16)
    return bf.view(np.uint16).astype("<u2").tobytes()


def _encode_q3_k(arr: np.ndarray) -> bytes:
    """Encode float32 array (..., K) with K % 256 == 0 into valid Q3_K blocks."""
    x = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 16, 16)
    nb = x.shape[0]
    out = bytearray(nb * 110)

    sub_amax = np.max(np.abs(x), axis=-1)  # (nb, 16)
    sub_scale = sub_amax / 3.0
    blk_max_sc = np.max(sub_scale, axis=-1)  # (nb,)
    d_f16 = np.where(blk_max_sc > 0.0, blk_max_sc / 31.0, 1.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)

    ls_signed = np.clip(np.round(sub_scale / np.maximum(d_f32[:, None], 1e-8)), -32, 31).astype(np.int32)
    ls_u6 = (ls_signed + 32).astype(np.uint8)  # [0, 63]
    dl = d_f32[:, None] * ls_signed.astype(np.float32)

    q_s = np.where(
        np.abs(dl[:, :, None]) > 1e-12,
        np.clip(np.round(x / np.where(np.abs(dl[:, :, None]) > 1e-12, dl[:, :, None], 1.0)), -4, 3),
        0,
    ).astype(np.int32)  # (nb, 16, 16) in [-4, 3]
    q_u3 = (q_s + 4).astype(np.uint8)  # [0, 7]: low2 = q_u3 & 3, hmask = (q_u3 >> 2) & 1

    # Pack per block
    q_2_4_32 = q_u3.reshape(nb, 2, 4, 32)
    hmask = np.zeros((nb, 32), dtype=np.uint8)
    qs = np.zeros((nb, 2, 32), dtype=np.uint8)
    for h in range(2):
        for j in range(4):
            qs[:, h, :] |= (q_2_4_32[:, h, j, :] & np.uint8(3)) << np.uint8(2 * j)
            hmask |= ((q_2_4_32[:, h, j, :] >> np.uint8(2)) & np.uint8(1)) << np.uint8(4 * h + j)

    scales = np.zeros((nb, 12), dtype=np.uint8)
    for j in range(16):
        lv = ls_u6[:, j]
        if j < 8:
            scales[:, j] |= lv & np.uint8(0x0F)
        else:
            scales[:, j - 8] |= (lv & np.uint8(0x0F)) << np.uint8(4)
        scales[:, 8 + (j % 4)] |= (lv >> np.uint8(4)) << np.uint8(2 * (j // 4))

    qs_flat = qs.reshape(nb, 64)
    for i in range(nb):
        off = i * 110
        out[off : off + 32] = hmask[i].tobytes()
        out[off + 32 : off + 96] = qs_flat[i].tobytes()
        out[off + 96 : off + 108] = scales[i].tobytes()
        out[off + 108 : off + 110] = d_f16[i].tobytes()
    return bytes(out)


def _pack_k4_scales_mins(ls: np.ndarray, lm: np.ndarray) -> np.ndarray:
    nb = ls.shape[0]
    scales = np.zeros((nb, 12), dtype=np.uint8)
    for j in range(8):
        if j < 4:
            scales[:, j] = ls[:, j]
            scales[:, j + 4] = lm[:, j]
        else:
            scales[:, j + 4] = (ls[:, j] & np.uint8(0x0F)) | ((lm[:, j] & np.uint8(0x0F)) << np.uint8(4))
            scales[:, j - 4] |= (ls[:, j] >> np.uint8(4)) << np.uint8(6)
            scales[:, j] |= (lm[:, j] >> np.uint8(4)) << np.uint8(6)
    return scales


def _encode_q4_k(arr: np.ndarray) -> bytes:
    """Encode float32 array (..., K) with K % 256 == 0 into valid Q4_K blocks."""
    x = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 8, 32)
    nb = x.shape[0]
    xmin = np.minimum(np.min(x, axis=-1), 0.0)
    xmax = np.max(x, axis=-1)
    mins = -xmin  # >= 0
    sub_scale = (xmax - xmin) / 15.0

    d_f16 = np.where(np.max(sub_scale, axis=-1) > 0, np.max(sub_scale, axis=-1) / 63.0, 1.0).astype("<f2")
    dmin_f16 = np.where(np.max(mins, axis=-1) > 0, np.max(mins, axis=-1) / 63.0, 1.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    dmin_f32 = dmin_f16.astype(np.float32)

    ls = np.clip(np.round(sub_scale / np.maximum(d_f32[:, None], 1e-8)), 0, 63).astype(np.uint8)
    lm = np.clip(np.round(mins / np.maximum(dmin_f32[:, None], 1e-8)), 0, 63).astype(np.uint8)
    d_eff = d_f32[:, None] * ls.astype(np.float32)
    m_eff = dmin_f32[:, None] * lm.astype(np.float32)

    q = np.where(
        d_eff[:, :, None] > 1e-12,
        np.clip(np.round((x + m_eff[:, :, None]) / np.where(d_eff[:, :, None] > 1e-12, d_eff[:, :, None], 1.0)), 0, 15),
        0,
    ).astype(np.uint8)  # (nb, 8, 32)

    scales = _pack_k4_scales_mins(ls, lm)
    q_pairs = q.reshape(nb, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << np.uint8(4))).reshape(nb, 128)

    out = bytearray(nb * 144)
    for i in range(nb):
        off = i * 144
        out[off : off + 2] = d_f16[i].tobytes()
        out[off + 2 : off + 4] = dmin_f16[i].tobytes()
        out[off + 4 : off + 16] = scales[i].tobytes()
        out[off + 16 : off + 144] = qs[i].tobytes()
    return bytes(out)


def _encode_q5_k(arr: np.ndarray) -> bytes:
    """Encode float32 array (..., K) with K % 256 == 0 into valid Q5_K blocks."""
    x = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 8, 32)
    nb = x.shape[0]
    xmin = np.minimum(np.min(x, axis=-1), 0.0)
    xmax = np.max(x, axis=-1)
    mins = -xmin
    sub_scale = (xmax - xmin) / 31.0

    d_f16 = np.where(np.max(sub_scale, axis=-1) > 0, np.max(sub_scale, axis=-1) / 63.0, 1.0).astype("<f2")
    dmin_f16 = np.where(np.max(mins, axis=-1) > 0, np.max(mins, axis=-1) / 63.0, 1.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    dmin_f32 = dmin_f16.astype(np.float32)

    ls = np.clip(np.round(sub_scale / np.maximum(d_f32[:, None], 1e-8)), 0, 63).astype(np.uint8)
    lm = np.clip(np.round(mins / np.maximum(dmin_f32[:, None], 1e-8)), 0, 63).astype(np.uint8)
    d_eff = d_f32[:, None] * ls.astype(np.float32)
    m_eff = dmin_f32[:, None] * lm.astype(np.float32)

    q = np.where(
        d_eff[:, :, None] > 1e-12,
        np.clip(np.round((x + m_eff[:, :, None]) / np.where(d_eff[:, :, None] > 1e-12, d_eff[:, :, None], 1.0)), 0, 31),
        0,
    ).astype(np.uint8)  # (nb, 8, 32)

    scales = _pack_k4_scales_mins(ls, lm)
    q_lo4 = q & np.uint8(0x0F)
    q_hi1 = (q >> np.uint8(4)) & np.uint8(1)
    q_pairs = q_lo4.reshape(nb, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << np.uint8(4))).reshape(nb, 128)
    qh = np.zeros((nb, 32), dtype=np.uint8)
    for s in range(8):
        qh |= q_hi1[:, s, :] << np.uint8(s)

    out = bytearray(nb * 176)
    for i in range(nb):
        off = i * 176
        out[off : off + 2] = d_f16[i].tobytes()
        out[off + 2 : off + 4] = dmin_f16[i].tobytes()
        out[off + 4 : off + 16] = scales[i].tobytes()
        out[off + 16 : off + 48] = qh[i].tobytes()
        out[off + 48 : off + 176] = qs[i].tobytes()
    return bytes(out)


# ---------------------------------------------------------------------------
# 1. Bit-exact dequantization unit tests
# ---------------------------------------------------------------------------
def test_dequant_f32_f16_bf16_exact():
    vals = np.array([0.0, -0.0, 1.0, -1.5, 3.25, -42.5, 1e-3, -1e3], dtype=np.float32)

    # F32
    got_f32 = dequantize_tensor(vals.astype("<f4").tobytes(), GGMLType.F32, (2, 4))
    assert np.array_equal(got_f32, vals.reshape(2, 4))

    # F16
    f16_arr = vals.astype("<f2")
    got_f16 = dequantize_tensor(f16_arr.tobytes(), GGMLType.F16, (2, 4))
    assert np.array_equal(got_f16, f16_arr.astype(np.float32).reshape(2, 4))

    # BF16 (upper 16 bits of IEEE-754 f32)
    bf16_arr = vals.astype(ml_dtypes.bfloat16)
    raw_bf16 = bf16_arr.view(np.uint16).astype("<u2").tobytes()
    got_bf16 = dequantize_tensor(raw_bf16, GGMLType.BF16, (2, 4))
    assert np.array_equal(got_bf16, bf16_arr.astype(np.float32).reshape(2, 4))


def test_dequant_q8_0_hand_and_random_bit_exact():
    # Hand-crafted block: negative d = -0.25, qs = [-128, -1, 0, 1, 127, ...]
    d_f16 = np.float16(-0.25)
    qs = np.array(
        [-128, -64, -1, 0, 1, 64, 127] + list(range(-12, 13)),
        dtype=np.int8,
    )
    raw_hand = d_f16.astype("<f2").tobytes() + qs.tobytes()
    got_hand = dequantize_tensor(raw_hand, GGMLType.Q8_0, (1, 32))
    expected_hand = (qs.astype(np.float32) * np.float32(d_f16)).reshape(1, 32)
    assert np.array_equal(got_hand, expected_hand)

    # Random multi-block bit-exact check against C reference loop
    rng = np.random.default_rng(101)
    nb = 5
    raw = bytearray()
    for _ in range(nb):
        d = np.float16(rng.uniform(-2.0, 2.0))
        q = rng.integers(-128, 128, size=32, dtype=np.int8)
        raw += d.astype("<f2").tobytes() + q.tobytes()
    got = dequantize_tensor(bytes(raw), GGMLType.Q8_0, (nb, 32))
    ref = _c_ref_dequant_q8_0(bytes(raw)).reshape(nb, 32)
    assert np.array_equal(got, ref)


def test_dequant_q3_k_hand_and_random_bit_exact():
    # Hand-crafted block exercising all 16 sub-block scales (negative, zero, positive),
    # all 4 shift positions in qs, and all 8 bit positions in hmask!
    d_all = np.float16(0.5)
    # Signed scales in [-32, 31] -> u6 in [0, 63]
    sc_signed = np.array([-32, -17, -1, 0, 1, 5, 16, 31, -31, -8, -2, 3, 12, 20, 29, 30], dtype=np.int32)
    sc_u6 = (sc_signed + 32).astype(np.uint8)
    sc_bytes = np.zeros(12, dtype=np.uint8)
    for j in range(16):
        lv = int(sc_u6[j])
        if j < 8:
            sc_bytes[j] |= lv & 0xF
        else:
            sc_bytes[j - 8] |= (lv & 0xF) << 4
        sc_bytes[8 + (j % 4)] |= (lv >> 4) << (2 * (j // 4))

    # Construct known signed 3-bit values in [-4, 3] for every position (256,)
    q_expected_s = np.array([((idx * 5 + 3) % 8) - 4 for idx in range(256)], dtype=np.int32)
    q_u3 = (q_expected_s + 4).astype(np.uint8).reshape(2, 4, 32)
    hmask = np.zeros(32, dtype=np.uint8)
    qs = np.zeros((2, 32), dtype=np.uint8)
    for h in range(2):
        for j in range(4):
            qs[h] |= (q_u3[h, j] & 3) << (2 * j)
            hmask |= ((q_u3[h, j] >> 2) & 1) << (4 * h + j)

    raw_hand = hmask.tobytes() + qs.reshape(64).tobytes() + sc_bytes.tobytes() + d_all.astype("<f2").tobytes()
    assert len(raw_hand) == 110

    expected_hand = (
        (np.float32(d_all) * sc_signed.astype(np.float32))[:, None]
        * q_expected_s.reshape(16, 16).astype(np.float32)
    ).reshape(1, 256)
    got_hand = dequantize_tensor(raw_hand, GGMLType.Q3_K, (1, 256))
    assert np.array_equal(got_hand, expected_hand)

    # Random multi-block bit-exact check against C reference loop
    rng = np.random.default_rng(102)
    nb = 4
    raw = bytearray()
    for _ in range(nb):
        raw += rng.integers(0, 256, size=108, dtype=np.uint8).tobytes()
        raw += np.float16(rng.uniform(-1.5, 1.5)).astype("<f2").tobytes()
    got = dequantize_tensor(bytes(raw), GGMLType.Q3_K, (nb, 256))
    ref = _c_ref_dequant_q3_k(bytes(raw)).reshape(nb, 256)
    assert np.array_equal(got, ref)


def test_dequant_q4_k_hand_and_random_bit_exact():
    # Hand-crafted block covering j < 4 and j >= 4 packed 6-bit scales/mins + dmin offset
    d = np.float16(0.25)
    dmin = np.float16(0.125)
    ls = np.array([0, 1, 15, 63, 4, 19, 48, 62], dtype=np.uint8)
    lm = np.array([1, 7, 33, 63, 0, 18, 41, 61], dtype=np.uint8)
    sc_bytes = _pack_k4_scales_mins(ls[None, :], lm[None, :])[0]

    q_vals = np.array([(idx * 7 + 1) % 16 for idx in range(256)], dtype=np.uint8).reshape(4, 2, 32)
    qs = (q_vals[:, 0, :] | (q_vals[:, 1, :] << np.uint8(4))).reshape(128)
    raw_hand = d.astype("<f2").tobytes() + dmin.astype("<f2").tobytes() + sc_bytes.tobytes() + qs.tobytes()
    assert len(raw_hand) == 144

    expected = np.empty((8, 32), dtype=np.float32)
    q_8_32 = q_vals.reshape(8, 32)
    for s in range(8):
        expected[s] = (
            np.float32(np.float32(d) * np.float32(ls[s])) * q_8_32[s].astype(np.float32)
            - np.float32(np.float32(dmin) * np.float32(lm[s]))
        )
    got_hand = dequantize_tensor(raw_hand, GGMLType.Q4_K, (1, 256))
    assert np.array_equal(got_hand, expected.reshape(1, 256))

    # Random multi-block bit-exact check against C reference loop
    rng = np.random.default_rng(103)
    nb = 4
    raw = bytearray()
    for _ in range(nb):
        raw += np.float16(rng.uniform(-1.0, 1.0)).astype("<f2").tobytes()
        raw += np.float16(rng.uniform(-1.0, 1.0)).astype("<f2").tobytes()
        raw += rng.integers(0, 256, size=140, dtype=np.uint8).tobytes()
    got = dequantize_tensor(bytes(raw), GGMLType.Q4_K, (nb, 256))
    ref = _c_ref_dequant_q4_k(bytes(raw)).reshape(nb, 256)
    assert np.array_equal(got, ref)


def test_dequant_q5_k_hand_and_random_bit_exact():
    # Hand-crafted block testing qh high bit (values 0..31) across all 8 sub-blocks + dmin
    d = np.float16(0.125)
    dmin = np.float16(0.5)
    ls = np.array([2, 13, 44, 63, 7, 25, 51, 60], dtype=np.uint8)
    lm = np.array([3, 19, 31, 62, 5, 29, 47, 59], dtype=np.uint8)
    sc_bytes = _pack_k4_scales_mins(ls[None, :], lm[None, :])[0]

    q5_vals = np.array([(idx * 11 + 5) % 32 for idx in range(256)], dtype=np.uint8).reshape(8, 32)
    q_lo4 = (q5_vals & np.uint8(0x0F)).reshape(4, 2, 32)
    qs = (q_lo4[:, 0, :] | (q_lo4[:, 1, :] << np.uint8(4))).reshape(128)
    qh = np.zeros(32, dtype=np.uint8)
    for s in range(8):
        qh |= ((q5_vals[s] >> np.uint8(4)) & np.uint8(1)) << np.uint8(s)

    raw_hand = (
        d.astype("<f2").tobytes()
        + dmin.astype("<f2").tobytes()
        + sc_bytes.tobytes()
        + qh.tobytes()
        + qs.tobytes()
    )
    assert len(raw_hand) == 176

    expected = np.empty((8, 32), dtype=np.float32)
    for s in range(8):
        expected[s] = (
            np.float32(np.float32(d) * np.float32(ls[s])) * q5_vals[s].astype(np.float32)
            - np.float32(np.float32(dmin) * np.float32(lm[s]))
        )
    got_hand = dequantize_tensor(raw_hand, GGMLType.Q5_K, (1, 256))
    assert np.array_equal(got_hand, expected.reshape(1, 256))

    # Random multi-block bit-exact check against C reference loop
    rng = np.random.default_rng(104)
    nb = 4
    raw = bytearray()
    for _ in range(nb):
        raw += np.float16(rng.uniform(-1.0, 1.0)).astype("<f2").tobytes()
        raw += np.float16(rng.uniform(-1.0, 1.0)).astype("<f2").tobytes()
        raw += rng.integers(0, 256, size=172, dtype=np.uint8).tobytes()
    got = dequantize_tensor(bytes(raw), GGMLType.Q5_K, (nb, 256))
    ref = _c_ref_dequant_q5_k(bytes(raw)).reshape(nb, 256)
    assert np.array_equal(got, ref)


def test_dequant_q6_k_hand_and_random_bit_exact():
    # Hand-crafted block covering full signed int8 scales [-128..127] and 6-bit quants [-32..31]
    d = np.float16(0.0625)
    scales = np.array(
        [-128, -64, -17, -1, 0, 1, 15, 127, -100, -33, -5, 2, 19, 42, 88, 120],
        dtype=np.int8,
    )
    q_expected = np.array([((idx * 13 + 7) % 64) - 32 for idx in range(256)], dtype=np.int32)
    q_u6 = (q_expected + 32).astype(np.uint8).reshape(2, 4, 32)  # (2 halves, 4 quarters, 32)

    ql = np.zeros((2, 64), dtype=np.uint8)
    qh = np.zeros((2, 32), dtype=np.uint8)
    for h in range(2):
        q1, q2, q3, q4 = q_u6[h, 0], q_u6[h, 1], q_u6[h, 2], q_u6[h, 3]
        ql[h, 0:32] = (q1 & 0xF) | ((q3 & 0xF) << 4)
        ql[h, 32:64] = (q2 & 0xF) | ((q4 & 0xF) << 4)
        qh[h] = (
            ((q1 >> 4) & 3)
            | (((q2 >> 4) & 3) << 2)
            | (((q3 >> 4) & 3) << 4)
            | (((q4 >> 4) & 3) << 6)
        )

    raw_hand = ql.reshape(128).tobytes() + qh.reshape(64).tobytes() + scales.tobytes() + d.astype("<f2").tobytes()
    assert len(raw_hand) == 210

    expected = (
        (np.float32(d) * scales.astype(np.float32))[:, None]
        * q_expected.reshape(16, 16).astype(np.float32)
    ).reshape(1, 256)
    got_hand = dequantize_tensor(raw_hand, GGMLType.Q6_K, (1, 256))
    assert np.array_equal(got_hand, expected)

    # Random multi-block bit-exact check against C reference loop
    rng = np.random.default_rng(105)
    nb = 4
    raw = bytearray()
    for _ in range(nb):
        raw += rng.integers(0, 256, size=208, dtype=np.uint8).tobytes()
        raw += np.float16(rng.uniform(-1.0, 1.0)).astype("<f2").tobytes()
    got = dequantize_tensor(bytes(raw), GGMLType.Q6_K, (nb, 256))
    ref = _c_ref_dequant_q6_k(bytes(raw)).reshape(nb, 256)
    assert np.array_equal(got, ref)


def test_dequantize_expert_slice_matches_full_tensor():
    """Verify streaming single-expert gate/up slicing is bit-exact against full dequant."""
    rng = np.random.default_rng(202)
    e, inter, k = 4, 32, 512
    w_full = rng.normal(0.0, 0.05, size=(e, 2 * inter, k)).astype(np.float32)
    raw = _encode_q3_k(w_full)
    full_deq = dequantize_tensor(raw, GGMLType.Q3_K, (e, 2 * inter, k))

    for eid in range(e):
        gate = dequantize_expert_slice(raw, GGMLType.Q3_K, (e, 2 * inter, k), eid, 0, inter)
        up = dequantize_expert_slice(raw, GGMLType.Q3_K, (e, 2 * inter, k), eid, inter, 2 * inter)
        both = dequantize_expert_slice(raw, GGMLType.Q3_K, (e, 2 * inter, k), eid)
        assert np.array_equal(gate, full_deq[eid, :inter, :])
        assert np.array_equal(up, full_deq[eid, inter:, :])
        assert np.array_equal(both, full_deq[eid])


# ---------------------------------------------------------------------------
# 2. GGUF v2 & v3 writer + mmap reader round-trip test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("version,alignment", [(2, 32), (3, 64)])
def test_gguf_reader_writer_roundtrip(tmp_path: Path, version: int, alignment: int):
    rng = np.random.default_rng(303 + version)
    t_f32 = rng.normal(0.0, 1.0, size=(3, 8)).astype(np.float32)
    t_q4k = rng.normal(0.0, 0.1, size=(2, 4, 256)).astype(np.float32)
    raw_q4k = _encode_q4_k(t_q4k)

    metadata = {
        "general.architecture": "inkling2",
        "test.u8": (GGUFValueType.UINT8, 255),
        "test.i8": (GGUFValueType.INT8, -42),
        "test.u16": (GGUFValueType.UINT16, 65000),
        "test.i16": (GGUFValueType.INT16, -12345),
        "test.u32": (GGUFValueType.UINT32, 48),
        "test.i32": (GGUFValueType.INT32, -99999),
        "test.u64": (GGUFValueType.UINT64, 1 << 40),
        "test.i64": (GGUFValueType.INT64, -(1 << 40)),
        "test.f32": (GGUFValueType.FLOAT32, 1.25),
        "test.f64": (GGUFValueType.FLOAT64, 3.141592653589793),
        "test.bool": True,
        "test.bool_arr": [True, False, True],
        "test.str_arr": ["alpha", "beta", "gamma"],
    }
    gguf_path = tmp_path / f"test_v{version}.gguf"
    write_minimal_gguf(
        gguf_path,
        metadata,
        [
            ("a.f32", (3, 8), GGMLType.F32, t_f32.astype("<f4").tobytes()),
            ("b.q4k", (2, 4, 256), GGMLType.Q4_K, raw_q4k),
        ],
        alignment=alignment,
        version=version,
    )

    with GGUFReader(gguf_path) as r:
        assert r.version == version
        assert r.alignment == alignment
        assert r.data_offset % alignment == 0
        assert r.metadata["general.architecture"] == "inkling2"
        assert r.metadata["test.u8"] == 255
        assert r.metadata["test.i8"] == -42
        assert r.metadata["test.u64"] == (1 << 40)
        assert r.metadata["test.i64"] == -(1 << 40)
        assert r.metadata["test.bool"] is True
        assert r.metadata["test.bool_arr"] == [True, False, True]
        assert r.metadata["test.str_arr"] == ["alpha", "beta", "gamma"]

        # Verify GGML inner-first dims vs NumPy C-order shape
        assert r.tensors["a.f32"].ggml_dims == (8, 3)
        assert r.tensors["a.f32"].shape == (3, 8)
        assert r.tensors["b.q4k"].ggml_dims == (256, 4, 2)
        assert r.tensors["b.q4k"].shape == (2, 4, 256)
        assert r.tensors["b.q4k"].offset % alignment == 0
        assert r.tensors["b.q4k"].nbytes == ggml_tensor_nbytes(GGMLType.Q4_K, (2, 4, 256))

        assert np.array_equal(r.dequantize("a.f32"), t_f32)
        full_q4 = dequantize_tensor(raw_q4k, GGMLType.Q4_K, (2, 4, 256))
        assert np.array_equal(r.dequantize("b.q4k"), full_q4)
        assert np.array_equal(r.dequantize_expert("b.q4k", 1, 1, 3), full_q4[1, 1:3, :])


# ---------------------------------------------------------------------------
# 3. End-to-end synthetic Inkling 2 GGUF -> TPU v5p shards -> Pallas interpret
# ---------------------------------------------------------------------------
def _build_synthetic_inkling2_gguf(
    path: Path,
    *,
    d: int = 512,
    inter: int = 256,
    num_experts: int = 8,
    h_q: int = 8,
    h_kv: int = 4,
    head_dim: int = 128,
    d_rel: int = 16,
    rel_extent: int = 1024,
    sconv_w: int = 4,
    vocab_size: int = 64,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Synthesize a 2-layer Inkling 2 GGUF (L0=SWA w/ Q5_K down, L1=Global w/ Q4_K down).

    Returns a dict of exact dequantized FP32 tensors (in GGUF NumPy order) for verification.
    """
    rng = np.random.default_rng(seed)
    tensors: list[tuple[str, tuple[int, ...], GGMLType, bytes]] = []
    deq_truth: dict[str, np.ndarray] = {}

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        tensors.append((name, a.shape, GGMLType.F32, a.astype("<f4").tobytes()))
        deq_truth[name] = a

    def add_bf16(name: str, arr: np.ndarray) -> None:
        raw = _encode_bf16(arr)
        tensors.append((name, arr.shape, GGMLType.BF16, raw))
        deq_truth[name] = dequantize_tensor(raw, GGMLType.BF16, arr.shape)

    def add_quant(name: str, arr: np.ndarray, gtype: GGMLType) -> None:
        if gtype == GGMLType.Q3_K:
            raw = _encode_q3_k(arr)
        elif gtype == GGMLType.Q4_K:
            raw = _encode_q4_k(arr)
        elif gtype == GGMLType.Q5_K:
            raw = _encode_q5_k(arr)
        else:
            raise ValueError(gtype)
        tensors.append((name, arr.shape, gtype, raw))
        deq_truth[name] = dequantize_tensor(raw, gtype, arr.shape)

    # Global tensors (inkling2.cpp:186-192)
    add_bf16("token_embd.weight", rng.normal(0, 0.05, size=(vocab_size, d)))
    add_f32("token_embd_norm.weight", np.ones((d,), dtype=np.float32) + 0.05 * rng.normal(size=(d,)))
    add_bf16("output.weight", rng.normal(0, 0.05, size=(vocab_size, d)))
    add_f32("output_norm.weight", np.ones((d,), dtype=np.float32) + 0.05 * rng.normal(size=(d,)))
    add_f32("output_res_query.weight", rng.normal(0, 0.2, size=(d,)))

    for layer_id, is_swa in ((0, True), (1, False)):
        p = f"blk.{layer_id}."
        # Attention projections (BF16)
        add_bf16(p + "attn_q.weight", rng.normal(0, 0.05, size=(h_q * head_dim, d)))
        add_bf16(p + "attn_k.weight", rng.normal(0, 0.05, size=(h_kv * head_dim, d)))
        add_bf16(p + "attn_v.weight", rng.normal(0, 0.05, size=(h_kv * head_dim, d)))
        add_bf16(p + "attn_output.weight", rng.normal(0, 0.05, size=(d, h_q * head_dim)))
        add_bf16(p + "attn_gate.weight", rng.normal(0, 0.05, size=(h_q * head_dim, d)))
        add_bf16(p + "attn_rel.weight", rng.normal(0, 0.05, size=(h_q * d_rel, d)))
        add_bf16(p + "attn_sink_proj.weight", rng.normal(0, 0.05, size=(h_q, d)))

        # Clips, relative bias, and short convolutions (F32, matching conversion/inkling2.py)
        add_f32(p + "attn_q_clip.weight", 1.0 + 0.1 * rng.normal(size=(h_q, head_dim)))
        add_f32(p + "attn_rel_clip.weight", 1.0 + 0.1 * rng.normal(size=(h_q, d_rel)))
        add_f32(p + "attn_rel_bias.weight", rng.normal(0, 0.2, size=(rel_extent, d_rel)))

        add_f32(p + "attn_k_conv.weight", rng.normal(0, 0.3, size=(h_kv * head_dim, sconv_w)))
        add_f32(p + "attn_v_conv.weight", rng.normal(0, 0.3, size=(h_kv * head_dim, sconv_w)))
        add_f32(p + "attn_post_conv.weight", rng.normal(0, 0.3, size=(d, sconv_w)))
        add_f32(p + "ffn_post_conv.weight", rng.normal(0, 0.3, size=(d, sconv_w)))

        if is_swa:
            add_f32(p + "attn_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
        else:
            add_f32(p + "attn_q_inp_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
            add_f32(p + "attn_k_inp_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
            add_f32(p + "attn_v_inp_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
            add_bf16(p + "attn_k_conv_proj.weight", rng.normal(0, 0.05, size=(h_kv * sconv_w, d)))
            add_bf16(p + "attn_v_conv_proj.weight", rng.normal(0, 0.05, size=(h_kv * sconv_w, d)))

        if layer_id > 0:
            add_f32(p + "attn_res_query.weight", rng.normal(0, 0.2, size=(1 if is_swa else 3, d)))
        add_f32(p + "ffn_res_query.weight", rng.normal(0, 0.2, size=(d,)))

        # MoE norm, router, and quantized experts (Q3_K gate+up; Q5_K down on L0, Q4_K down on L1)
        add_f32(p + "ffn_norm.weight", 1.0 + 0.05 * rng.normal(size=(d,)))
        add_f32(p + "ffn_gate_inp.weight", rng.normal(0, 0.05, size=(num_experts, d)))
        add_f32(p + "exp_probs_b.bias", rng.normal(0, 0.01, size=(num_experts,)))

        add_quant(
            p + "ffn_gate_up_exps.weight",
            rng.normal(0, 0.05, size=(num_experts, 2 * inter, d)),
            GGMLType.Q3_K,
        )
        add_quant(
            p + "ffn_down_exps.weight",
            rng.normal(0, 0.05, size=(num_experts, d, inter)),
            GGMLType.Q5_K if layer_id == 0 else GGMLType.Q4_K,
        )

    metadata = {
        "general.architecture": "inkling2",
        "inkling2.block_count": 2,
        "inkling2.embedding_length": d,
        "inkling2.expert_feed_forward_length": inter,
        "inkling2.expert_count": num_experts,
        "inkling2.attention.head_count": h_q,
        "inkling2.attention.head_count_kv": h_kv,
        "inkling2.attention.sliding_window_pattern": [True, False],
    }
    write_minimal_gguf(path, metadata, tensors, alignment=32, version=3)
    return deq_truth


def test_end_to_end_gguf_pack_to_v5p_and_pallas_interpret(tmp_path: Path):
    """Pack a 2-layer synthetic Inkling 2 GGUF -> load chip_0 -> run Pallas MoE kernels."""
    d, inter, num_experts, num_chips = 512, 256, 8, 4
    h_q, h_kv, head_dim, d_rel, sconv_w = 8, 4, 128, 16, 4
    gguf_path = tmp_path / "synthetic_inkling2.gguf"
    out_dir = tmp_path / "v5p_shards"

    deq_truth = _build_synthetic_inkling2_gguf(
        gguf_path,
        d=d,
        inter=inter,
        num_experts=num_experts,
        h_q=h_q,
        h_kv=h_kv,
        head_dim=head_dim,
        d_rel=d_rel,
        sconv_w=sconv_w,
    )

    manifest = pack_gguf_to_v5p_shards(gguf_path, out_dir, num_chips=num_chips)

    # Verify manifest.json persisted and matches returned dict
    manifest_disk = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_disk == manifest
    assert manifest["num_chips"] == num_chips
    assert manifest["layers_packed"] == [0, 1]
    assert manifest["model_config"]["swa_layers"] == [0]
    assert manifest["model_config"]["global_layers"] == [1]
    assert manifest["model_config"]["experts_per_chip"] == 2
    assert manifest["model_config"]["q_heads_per_chip"] == 2
    assert manifest["model_config"]["kv_heads_per_chip"] == 1
    assert manifest["total_packed_bytes"] > 0
    assert manifest["total_shard_file_bytes"] >= manifest["total_packed_bytes"]

    # Verify native BF16 header dtype in safetensors
    c0_l0_path = out_dir / "chip_0" / "layer_00.safetensors"
    with safe_open(str(c0_l0_path), framework="flax") as f:
        assert f.get_slice("moe.gate.scales").get_dtype() == "BF16"
        assert f.get_slice("moe.down.scales").get_dtype() == "BF16"
        assert f.get_slice("moe.gate.lo2").get_dtype() == "U32"
        assert f.get_slice("attn.q_proj.weight").get_dtype() == "BF16"
        assert f.get_slice("moe.router.weight").get_dtype() == "F32"

    # Load all 4 chips for Layer 0 (SWA) and Layer 1 (Global) via Flax loader
    l0_chips = [flax_load_file(str(out_dir / f"chip_{c}" / "layer_00.safetensors")) for c in range(num_chips)]
    l1_chips = [flax_load_file(str(out_dir / f"chip_{c}" / "layer_01.safetensors")) for c in range(num_chips)]
    g_chips = [flax_load_file(str(out_dir / f"chip_{c}" / "globals.safetensors")) for c in range(num_chips)]

    # ---- Verify global TP=4 vocab sharding ----
    embd_cat = np.concatenate([np.asarray(g["token_embd.weight"], dtype=np.float32) for g in g_chips], axis=0)
    np.testing.assert_allclose(embd_cat, deq_truth["token_embd.weight"], atol=1e-6, rtol=0.0)
    out_cat = np.concatenate([np.asarray(g["output.weight"], dtype=np.float32) for g in g_chips], axis=1)
    np.testing.assert_allclose(out_cat, deq_truth["output.weight"].T, atol=1e-6, rtol=0.0)

    # ---- Verify Layer 0 (SWA) & Layer 1 (Global) non-expert transforms & TP=4 sharding ----
    rng = np.random.default_rng(777)
    x_probe = rng.normal(0, 0.5, size=(4, d)).astype(np.float32)

    for layer_id, chips in ((0, l0_chips), (1, l1_chips)):
        p = f"blk.{layer_id}."
        # Column-parallel Q/Gate/R/Sink/K/V
        q_full_ref = x_probe @ deq_truth[p + "attn_q.weight"].T
        q_tp = np.concatenate([x_probe @ np.asarray(c["attn.q_proj.weight"], np.float32) for c in chips], axis=-1)
        np.testing.assert_allclose(q_tp, q_full_ref, atol=1e-5, rtol=1e-5)

        k_full_ref = x_probe @ deq_truth[p + "attn_k.weight"].T
        k_tp = np.concatenate([x_probe @ np.asarray(c["attn.k_proj.weight"], np.float32) for c in chips], axis=-1)
        np.testing.assert_allclose(k_tp, k_full_ref, atol=1e-5, rtol=1e-5)

        # Row-parallel O projection: sum across chips == full matmul
        h_attn = rng.normal(0, 0.5, size=(4, h_q * head_dim)).astype(np.float32)
        o_full_ref = h_attn @ deq_truth[p + "attn_output.weight"].T
        chunk = (h_q // num_chips) * head_dim
        o_tp = sum(
            h_attn[:, c_i * chunk : (c_i + 1) * chunk] @ np.asarray(chips[c_i]["attn.o_proj.weight"], np.float32)
            for c_i in range(num_chips)
        )
        np.testing.assert_allclose(o_tp, o_full_ref, atol=1e-5, rtol=1e-5)

        # Rel bias table transformed via prepare_rel_proj_rev_padded
        expected_rev_pad = np.asarray(
            prepare_rel_proj_rev_padded(jnp.asarray(deq_truth[p + "attn_rel_bias.weight"].T, jnp.float32)),
            dtype=np.float32,
        )
        np.testing.assert_array_equal(
            np.asarray(chips[0]["attn.rel_bias_rev_pad"], dtype=np.float32), expected_rev_pad
        )

        # Short-conv tap reversal (lag-0 first, undoing convert_hf_to_gguf `.flip(0).T`)
        k_conv_cat = np.concatenate([np.asarray(c["attn.k_conv.weight"], np.float32) for c in chips], axis=1)
        expected_k_conv = deq_truth[p + "attn_k_conv.weight"].T[::-1].reshape(sconv_w, h_kv, head_dim)
        np.testing.assert_array_equal(k_conv_cat, expected_k_conv)

        # Replicated router & ffn_res_query across chips
        np.testing.assert_array_equal(
            np.asarray(chips[0]["moe.router.weight"], np.float32),
            deq_truth[p + "ffn_gate_inp.weight"].T,
        )
        np.testing.assert_array_equal(
            np.asarray(chips[0]["moe.router.weight"], np.float32),
            np.asarray(chips[3]["moe.router.weight"], np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(chips[0]["ffn_res_query.weight"], np.float32),
            deq_truth[p + "ffn_res_query.weight"],
        )

    assert "attn_res_query.weight" not in l0_chips[0]
    assert "attn_norm.weight" in l0_chips[0]
    assert l1_chips[0]["attn_res_query.weight"].shape == (3, d)
    assert l1_chips[0]["attn.k_conv_proj.weight"].shape == (d, (h_kv // num_chips) * sconv_w)
    assert "attn.q_inp_norm.weight" in l1_chips[0]

    # ---- Feed packed chip_0 tensors DIRECTLY into Pallas TPU kernels (interpret mode)! ----
    m = 16
    expert_ids = jnp.asarray([0, 1], dtype=jnp.int32)
    num_slots = expert_ids.shape[0]
    x_moe = jnp.asarray(rng.normal(0, 0.5, size=(num_slots, m, d)), dtype=jnp.bfloat16)
    router_w = jnp.asarray(rng.uniform(0.2, 1.5, size=(num_slots, m)), dtype=jnp.float32)

    for layer_id, chips in ((0, l0_chips), (1, l1_chips)):
        p = f"blk.{layer_id}."
        c0 = chips[0]
        assert c0["moe.gate.lo2"].shape == (2, d // 512, 32, inter)
        assert c0["moe.gate.hi1"].shape == (2, d // 512, 16, inter)
        assert c0["moe.gate.scales"].shape == (2, d // 512, 16, inter)
        assert c0["moe.down.q4"].shape == (2, inter // 256, 32, d)
        assert c0["moe.down.scales"].shape == (2, inter // 256, 16, d)

        # 1) 3-bit Gate+Up+SiTU Pallas kernel vs ref (race + OOB checked)
        gu_inputs = (
            x_moe,
            c0["moe.gate.lo2"],
            c0["moe.gate.hi1"],
            c0["moe.gate.scales"],
            c0["moe.up.lo2"],
            c0["moe.up.hi1"],
            c0["moe.up.scales"],
            expert_ids,
        )
        pallas_gu = functools.partial(moe_3bit_gate_up_situ_pallas, bn=128)
        gu_res = check_interpret(
            pallas_gu,
            moe_3bit_gate_up_situ_ref,
            gu_inputs,
            rtol=1e-2,
            atol=1e-2,
            detect_races=True,
            out_of_bounds_reads="raise",
        )
        assert gu_res.passed, gu_res.summary()

        # Run Pallas interpret directly to compare against dequantized FP32 Q3_K matmul!
        params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        try:
            with pltpu.force_tpu_interpret_mode(params):
                h_pallas = pallas_gu(*gu_inputs)
                down_pallas = moe_4bit_down_pallas(
                    h_pallas,
                    c0["moe.down.q4"],
                    c0["moe.down.scales"],
                    expert_ids,
                    router_w,
                    bn=128,
                )
        finally:
            pltpu.reset_tpu_interpret_mode_state()

        # 2) 4-bit Down Pallas kernel vs ref (race + OOB checked)
        dn_inputs = (h_pallas, c0["moe.down.q4"], c0["moe.down.scales"], expert_ids, router_w)
        dn_res = check_interpret(
            functools.partial(moe_4bit_down_pallas, bn=128),
            moe_4bit_down_ref,
            dn_inputs,
            rtol=1e-2,
            atol=1e-2,
            detect_races=True,
            out_of_bounds_reads="raise",
        )
        assert dn_res.passed, dn_res.summary()

        # 3) Compare Pallas outputs directly against dequantized FP32 GGUF matmuls (chip_0 = experts 0, 1)
        gu_deq = deq_truth[p + "ffn_gate_up_exps.weight"]  # (E, 2*I, D)
        dn_deq = deq_truth[p + "ffn_down_exps.weight"]     # (E, D, I)
        x_f32 = np.asarray(x_moe, dtype=np.float32)
        h_pallas_f32 = np.asarray(h_pallas, dtype=np.float32)
        down_pallas_f32 = np.asarray(down_pallas, dtype=np.float32)

        h_fp32_list = []
        down_fp32_list = []
        for s in range(num_slots):
            eid = int(expert_ids[s])  # chip 0 owns global experts 0, 1
            w_g = gu_deq[eid, :inter, :].T       # (D, I)
            w_u = gu_deq[eid, inter:, :].T       # (D, I)
            w_d = dn_deq[eid].T                  # (I, D)
            g_out = x_f32[s] @ w_g
            u_out = x_f32[s] @ w_u
            h_ref = np.asarray(softcapped_situ(jnp.asarray(g_out), jnp.asarray(u_out)), dtype=np.float32)
            h_fp32_list.append(h_ref)
            # Compare down projection on the SAME input `h_pallas_f32[s]` as well as full chain
            d_ref = (h_pallas_f32[s] @ w_d) * np.asarray(router_w[s], dtype=np.float32)[:, None]
            down_fp32_list.append(d_ref)

        h_fp32 = np.stack(h_fp32_list, axis=0)
        down_fp32 = np.stack(down_fp32_list, axis=0)

        cos_gu = float(np.sum(h_pallas_f32 * h_fp32) / (np.linalg.norm(h_pallas_f32) * np.linalg.norm(h_fp32)))
        cos_dn = float(np.sum(down_pallas_f32 * down_fp32) / (np.linalg.norm(down_pallas_f32) * np.linalg.norm(down_fp32)))
        rel_l2_gu = float(np.linalg.norm(h_pallas_f32 - h_fp32) / np.linalg.norm(h_fp32))
        rel_l2_dn = float(np.linalg.norm(down_pallas_f32 - down_fp32) / np.linalg.norm(down_fp32))
        print(
            f"\n[Layer {layer_id} chip_0 E2E] "
            f"3-bit gate+up+SiTU vs FP32 Q3_K: cos={cos_gu:.5f}, rel_l2={rel_l2_gu:.4f} | "
            f"4-bit down vs FP32 {'Q5_K' if layer_id == 0 else 'Q4_K'}: cos={cos_dn:.5f}, rel_l2={rel_l2_dn:.4f}"
        )
        assert cos_gu > 0.975, f"3-bit gate+up cosine too low: {cos_gu}"
        assert cos_dn > 0.994, f"4-bit down cosine too low: {cos_dn}"
        assert rel_l2_gu < 0.24, f"3-bit gate+up rel L2 too high: {rel_l2_gu}"
        assert rel_l2_dn < 0.11, f"4-bit down rel L2 too high: {rel_l2_dn}"

    # ---- Verify chip_3 actually holds global experts [6, 7] (EP=4 assignment check) ----
    c3 = l1_chips[3]
    h_c3 = np.asarray(
        moe_3bit_gate_up_situ_ref(
            x_moe,
            c3["moe.gate.lo2"],
            c3["moe.gate.hi1"],
            c3["moe.gate.scales"],
            c3["moe.up.lo2"],
            c3["moe.up.hi1"],
            c3["moe.up.scales"],
            jnp.asarray([0, 1], dtype=jnp.int32),
        ),
        dtype=np.float32,
    )
    gu_l1 = deq_truth["blk.1.ffn_gate_up_exps.weight"]
    x_f32 = np.asarray(x_moe, dtype=np.float32)
    h_c3_ref = np.stack(
        [
            np.asarray(
                softcapped_situ(
                    jnp.asarray(x_f32[s] @ gu_l1[6 + s, :inter, :].T),
                    jnp.asarray(x_f32[s] @ gu_l1[6 + s, inter:, :].T),
                ),
                dtype=np.float32,
            )
            for s in range(2)
        ],
        axis=0,
    )
    cos_c3 = float(np.sum(h_c3 * h_c3_ref) / (np.linalg.norm(h_c3) * np.linalg.norm(h_c3_ref)))
    assert cos_c3 > 0.975, f"chip_3 EP=4 expert slice mismatch: cos={cos_c3}"


def test_end_to_end_lossless_grid_exact_pallas_match(tmp_path: Path):
    """Exact grid-aligned Q3_K/Q4_K GGUF -> pack -> Pallas interpret matches FP32 to bf16 precision."""
    rng = np.random.default_rng(505)
    d, inter, num_experts, num_chips = 512, 256, 4, 2

    # Construct exact power-of-2 scaled Q3_K and Q4_K blocks whose dequantized values sit
    # EXACTLY on the TPU 3-bit (G=32, [-3..3]) and 4-bit (G=16, [-7..7]) grids (0 requant error!):
    step3 = np.float32(0.03125)  # 2^-5: exact in f16, bf16, f32
    w_gu_int = rng.integers(-3, 4, size=(num_experts, 2 * inter, d), dtype=np.int32)
    w_gu_int[:, :, ::32] = 3  # guarantees amax = 3 * step3 in every TPU 3-bit group -> scale = step3
    w_gu = w_gu_int.astype(np.float32) * step3

    # Exact Q3_K encoding: d = step3, all 16 sub-block scales = +1 (stored as 33)
    nb_gu = w_gu_int.size // 256
    q3_u = (w_gu_int.reshape(nb_gu, 2, 4, 32) + 4).astype(np.uint8)
    hmask = np.zeros((nb_gu, 32), dtype=np.uint8)
    qs3 = np.zeros((nb_gu, 2, 32), dtype=np.uint8)
    for h in range(2):
        for j in range(4):
            qs3[:, h, :] |= (q3_u[:, h, j, :] & np.uint8(3)) << np.uint8(2 * j)
            hmask |= ((q3_u[:, h, j, :] >> np.uint8(2)) & np.uint8(1)) << np.uint8(4 * h + j)
    sc3_12 = np.zeros(12, dtype=np.uint8)
    for j in range(16):
        lv = 33  # signed +1 -> dl = step3 * 1 = step3
        if j < 8:
            sc3_12[j] |= lv & 0xF
        else:
            sc3_12[j - 8] |= (lv & 0xF) << 4
        sc3_12[8 + (j % 4)] |= (lv >> 4) << (2 * (j // 4))
    sc3_bytes = sc3_12.tobytes()
    d3_bytes = np.float16(step3).astype("<f2").tobytes()
    raw_gu = b"".join(
        hmask[i].tobytes() + qs3[i].reshape(64).tobytes() + sc3_bytes + d3_bytes
        for i in range(nb_gu)
    )

    step4 = np.float32(0.015625)  # 2^-6: exact in f16, bf16, f32
    w_dn_int = rng.integers(-7, 8, size=(num_experts, d, inter), dtype=np.int32)
    w_dn_int[:, :, ::16] = 7  # guarantees amax = 7 * step4 in every TPU 4-bit group -> scale = step4
    w_dn = w_dn_int.astype(np.float32) * step4

    # Exact Q4_K encoding: d = step4, ls = 1, dmin = step4, lm = 7, q = w_dn_int + 7 in [0..14]
    nb_dn = w_dn_int.size // 256
    q4_u = (w_dn_int.reshape(nb_dn, 4, 2, 32) + 7).astype(np.uint8)
    qs4 = (q4_u[:, :, 0, :] | (q4_u[:, :, 1, :] << np.uint8(4))).reshape(nb_dn, 128)
    sc4_bytes = _pack_k4_scales_mins(
        np.ones((1, 8), dtype=np.uint8), np.full((1, 8), 7, dtype=np.uint8)
    )[0].tobytes()
    d4_bytes = np.float16(step4).astype("<f2").tobytes()
    raw_dn = b"".join(
        d4_bytes + d4_bytes + sc4_bytes + qs4[i].tobytes() for i in range(nb_dn)
    )

    # Confirm 0.0 ULP exact GGUF dequantization on these grid weights
    deq_gu = dequantize_tensor(raw_gu, GGMLType.Q3_K, w_gu.shape)
    deq_dn = dequantize_tensor(raw_dn, GGMLType.Q4_K, w_dn.shape)
    assert np.array_equal(deq_gu, w_gu)
    assert np.array_equal(deq_dn, w_dn)

    gguf_path = tmp_path / "exact_grid.gguf"
    write_minimal_gguf(
        gguf_path,
        {"general.architecture": "inkling2"},
        [
            ("blk.0.ffn_norm.weight", (d,), GGMLType.F32, np.ones((d,), dtype="<f4").tobytes()),
            ("blk.0.ffn_gate_inp.weight", (num_experts, d), GGMLType.F32, np.zeros((num_experts, d), dtype="<f4").tobytes()),
            ("blk.0.ffn_gate_up_exps.weight", w_gu.shape, GGMLType.Q3_K, raw_gu),
            ("blk.0.ffn_down_exps.weight", w_dn.shape, GGMLType.Q4_K, raw_dn),
        ],
    )

    out_dir = tmp_path / "exact_shards"
    pack_gguf_to_v5p_shards(gguf_path, out_dir, num_chips=num_chips, include_globals=False)
    c0 = flax_load_file(str(out_dir / "chip_0" / "layer_00.safetensors"))

    m = 16
    expert_ids = jnp.asarray([1, 0], dtype=jnp.int32)
    x_moe = jnp.asarray(rng.normal(0, 0.25, size=(2, m, d)), dtype=jnp.bfloat16)
    router_w = jnp.asarray(rng.uniform(0.5, 1.5, size=(2, m)), dtype=jnp.float32)

    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            h_pallas = moe_3bit_gate_up_situ_pallas(
                x_moe,
                c0["moe.gate.lo2"],
                c0["moe.gate.hi1"],
                c0["moe.gate.scales"],
                c0["moe.up.lo2"],
                c0["moe.up.hi1"],
                c0["moe.up.scales"],
                expert_ids,
                bn=128,
            )
            y_pallas = moe_4bit_down_pallas(
                h_pallas,
                c0["moe.down.q4"],
                c0["moe.down.scales"],
                expert_ids,
                router_w,
                bn=128,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    x_f32 = np.asarray(x_moe, dtype=np.float32)
    h_ref = np.stack(
        [
            np.asarray(
                softcapped_situ(
                    jnp.asarray(x_f32[s] @ deq_gu[int(expert_ids[s]), :inter, :].T),
                    jnp.asarray(x_f32[s] @ deq_gu[int(expert_ids[s]), inter:, :].T),
                ),
                dtype=np.float32,
            )
            for s in range(2)
        ],
        axis=0,
    )
    y_ref = np.stack(
        [
            (h_ref[s] @ deq_dn[int(expert_ids[s])].T)
            * np.asarray(router_w[s], dtype=np.float32)[:, None]
            for s in range(2)
        ],
        axis=0,
    )

    h_got = np.asarray(h_pallas, dtype=np.float32)
    y_got = np.asarray(y_pallas, dtype=np.float32)
    cos_h = float(np.sum(h_got * h_ref) / (np.linalg.norm(h_got) * np.linalg.norm(h_ref)))
    cos_y = float(np.sum(y_got * y_ref) / (np.linalg.norm(y_got) * np.linalg.norm(y_ref)))
    max_abs_h = float(np.max(np.abs(h_got - h_ref)))
    max_abs_y = float(np.max(np.abs(y_got - y_ref)))
    print(
        f"\n[Exact Grid E2E] gate+up+SiTU: cos={cos_h:.6f}, max_abs={max_abs_h:.3e} | "
        f"down: cos={cos_y:.6f}, max_abs={max_abs_y:.3e}"
    )
    assert cos_h > 0.99995
    assert cos_y > 0.99995
    assert max_abs_h < 2e-2
    assert max_abs_y < 5e-2


def test_partial_layers_and_separate_gate_up_exps(tmp_path: Path):
    """Verify `layers=[...]` subset packing and separate `ffn_gate_exps`/`ffn_up_exps` support."""
    rng = np.random.default_rng(404)
    d, inter, num_experts = 512, 256, 4
    w_gate = rng.normal(0, 0.05, size=(num_experts, inter, d)).astype(np.float32)
    w_up = rng.normal(0, 0.05, size=(num_experts, inter, d)).astype(np.float32)
    w_down = rng.normal(0, 0.05, size=(num_experts, d, inter)).astype(np.float32)

    gguf_path = tmp_path / "separate_gu.gguf"
    tensors = []
    for lid in (0, 2):
        p = f"blk.{lid}."
        tensors.extend(
            [
                (p + "ffn_norm.weight", (d,), GGMLType.F32, np.ones((d,), dtype="<f4").tobytes()),
                (p + "ffn_gate_inp.weight", (num_experts, d), GGMLType.F32, rng.normal(0, 0.05, size=(num_experts, d)).astype("<f4").tobytes()),
                (p + "ffn_gate_exps.weight", (num_experts, inter, d), GGMLType.Q3_K, _encode_q3_k(w_gate)),
                (p + "ffn_up_exps.weight", (num_experts, inter, d), GGMLType.Q3_K, _encode_q3_k(w_up)),
                (p + "ffn_down_exps.weight", (num_experts, d, inter), GGMLType.Q4_K, _encode_q4_k(w_down)),
            ]
        )
    write_minimal_gguf(gguf_path, {"general.architecture": "inkling2"}, tensors)

    out_dir = tmp_path / "subset_out"
    manifest = pack_gguf_to_v5p_shards(gguf_path, out_dir, num_chips=2, layers=[2], include_globals=False)
    assert manifest["layers_packed"] == [2]
    assert (out_dir / "chip_0" / "layer_02.safetensors").is_file()
    assert not (out_dir / "chip_0" / "layer_00.safetensors").exists()
    assert not (out_dir / "chip_0" / "globals.safetensors").exists()

    shard = flax_load_file(str(out_dir / "chip_0" / "layer_02.safetensors"))
    assert shard["moe.gate.lo2"].shape == (2, 1, 32, inter)
    assert shard["moe.up.lo2"].shape == (2, 1, 32, inter)
    assert shard["moe.down.q4"].shape == (2, 1, 32, d)


def test_cli_entrypoint_packs_layer_range(tmp_path: Path):
    """Verify CLI `main(...)` parses `--layers 0-1` and writes valid shards + manifest."""
    from models.inkling2_small.packer.gguf_to_tpu_v5p import main as packer_cli_main

    gguf_path = tmp_path / "cli_inkling2.gguf"
    out_dir = tmp_path / "cli_shards"
    _build_synthetic_inkling2_gguf(gguf_path, seed=606)

    packer_cli_main(
        [
            "--gguf",
            str(gguf_path),
            "--out-dir",
            str(out_dir),
            "--num-chips",
            "4",
            "--layers",
            "0-1",
            "--no-globals",
        ]
    )
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["layers_packed"] == [0, 1]
    assert manifest["num_chips"] == 4
    for c in range(4):
        assert (out_dir / f"chip_{c}" / "layer_00.safetensors").is_file()
        assert (out_dir / f"chip_{c}" / "layer_01.safetensors").is_file()
        assert not (out_dir / f"chip_{c}" / "globals.safetensors").exists()
