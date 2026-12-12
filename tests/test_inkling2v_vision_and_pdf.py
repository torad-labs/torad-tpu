"""Behavioral & numerical fidelity test suite for Inkling-2 Vision (`inkling2v`),
`mmproj` GGUF loader, multimodal chat token rendering, and hybrid PDF extraction.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import math
from pathlib import Path
import struct
import threading
from typing import Any

import ml_dtypes
import numpy as np
from PIL import Image
import pytest
from scipy.special import erf


# ---------------------------------------------------------------------------
# Helpers: synthetic images, minimal 2-page PDF with text + vector graphics,
# and GGUF v3 binary writer matching `torad-llama.cpp` `ne[0]`-innermost layout
# ---------------------------------------------------------------------------
def _make_png_bytes(arr_hwc: np.ndarray, *, mode: str = "RGB", exif_orientation: int | None = None) -> bytes:
    img = Image.fromarray(arr_hwc, mode=mode)
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = img.getexif()
        exif[0x0112] = exif_orientation  # TIFF Orientation tag
        img.save(buf, format="PNG", exif=exif.tobytes())
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


def _build_two_page_pdf_bytes() -> bytes:
    """Construct a valid, self-contained 2-page PDF 1.4 document with both text & vector shapes."""
    objs: list[bytes] = []

    def _add(body: str) -> int:
        objs.append(body.encode("latin-1"))
        return len(objs)

    font_id = _add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    s1 = (
        "q 0.1 0.4 0.8 rg 36 200 120 60 re f Q "
        "BT /F1 16 Tf 36 150 Td (Page One Architecture Spec) Tj ET"
    )
    c1_id = _add(f"<< /Length {len(s1)} >>\nstream\n{s1}\nendstream")

    s2 = (
        "q 0.8 0.2 0.2 rg 40 180 140 50 re f Q "
        "BT /F1 16 Tf 36 120 Td (Page Two Latency Table) Tj ET"
    )
    c2_id = _add(f"<< /Length {len(s2)} >>\nstream\n{s2}\nendstream")

    pages_id = len(objs) + 3  # reserve after p1, p2
    p1_id = _add(
        f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 288 288] "
        f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {c1_id} 0 R >>"
    )
    p2_id = _add(
        f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 288 288] "
        f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {c2_id} 0 R >>"
    )
    actual_pages_id = _add(f"<< /Type /Pages /Kids [{p1_id} 0 R {p2_id} 0 R] /Count 2 >>")
    assert actual_pages_id == pages_id
    catalog_id = _add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for idx, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("latin-1"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)


def _gguf_pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_gguf_v3(
    path: Path,
    metadata: dict[str, tuple[int, Any]],
    tensors: list[tuple[str, tuple[int, ...], int, np.ndarray]],
    *,
    alignment: int = 32,
) -> None:
    """Write a standard GGUF v3 binary file where `dims_gguf = (ne0, ne1, ...)` (`ne0` innermost).

    Each tensor entry is `(name, dims_gguf, ggml_type, array_c_order)` where
    `array_c_order.shape == tuple(reversed(dims_gguf))`.
    """
    hdr = bytearray()
    hdr.extend(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))

    for k, (vt, val) in metadata.items():
        hdr.extend(_gguf_pack_str(k))
        hdr.extend(struct.pack("<I", vt))
        if vt == 4:  # UINT32
            hdr.extend(struct.pack("<I", int(val)))
        elif vt == 6:  # FLOAT32
            hdr.extend(struct.pack("<f", float(val)))
        elif vt == 7:  # BOOL
            hdr.extend(struct.pack("<?", bool(val)))
        elif vt == 8:  # STRING
            hdr.extend(_gguf_pack_str(str(val)))
        elif vt == 9:  # ARRAY[F32]
            vals = list(val)
            hdr.extend(struct.pack("<IQ", 6, len(vals)))
            hdr.extend(struct.pack(f"<{len(vals)}f", *vals))
        else:
            raise ValueError(f"Unsupported test metadata type: {vt}")

    rel_offsets: list[int] = []
    raw_payloads: list[bytes] = []
    cur_off = 0
    for name, dims_gguf, ggml_type, arr in tensors:
        expected_np_shape = tuple(reversed(dims_gguf))
        assert arr.shape == expected_np_shape, f"{name}: {arr.shape} != {expected_np_shape}"
        if ggml_type == 0:  # F32
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif ggml_type == 1:  # F16
            raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        else:
            raise ValueError(f"Unsupported ggml_type {ggml_type}")
        rel_offsets.append(cur_off)
        raw_payloads.append(raw)
        cur_off = ((cur_off + len(raw) + alignment - 1) // alignment) * alignment

    for (name, dims_gguf, ggml_type, _), roff in zip(tensors, rel_offsets):
        hdr.extend(_gguf_pack_str(name))
        hdr.extend(struct.pack("<I", len(dims_gguf)))
        hdr.extend(struct.pack(f"<{len(dims_gguf)}Q", *dims_gguf))
        hdr.extend(struct.pack("<IQ", ggml_type, roff))

    pad_hdr = ((len(hdr) + alignment - 1) // alignment) * alignment - len(hdr)
    hdr.extend(b"\x00" * pad_hdr)

    with path.open("wb") as f:
        f.write(hdr)
        data_start = len(hdr)
        for roff, raw in zip(rel_offsets, raw_payloads):
            cur = f.tell() - data_start
            if roff > cur:
                f.write(b"\x00" * (roff - cur))
            f.write(raw)


# ---------------------------------------------------------------------------
# Pure NumPy Reference Implementations (matching `torad-llama.cpp` 1:1)
# ---------------------------------------------------------------------------
def _ref_bilinear_pos_embd_np(pos_grid_hwc: np.ndarray, p_y: int, p_x: int) -> np.ndarray:
    h0, w0, dim = pos_grid_hwc.shape
    if (p_y, p_x) == (h0, w0):
        return pos_grid_hwc.copy()
    sy = p_y / float(h0)
    sx = p_x / float(w0)
    out = np.empty((p_y, p_x, dim), dtype=np.float32)
    for iy in range(p_y):
        ys = (iy + 0.5) / sy - 0.5
        y0_raw = math.floor(ys)
        y0 = max(0, min(h0 - 1, y0_raw))
        y1 = max(0, min(h0 - 1, y0_raw + 1))
        dy = max(0.0, min(1.0, ys - float(y0)))
        for ix in range(p_x):
            xs = (ix + 0.5) / sx - 0.5
            x0_raw = math.floor(xs)
            x0 = max(0, min(w0 - 1, x0_raw))
            x1 = max(0, min(w0 - 1, x0_raw + 1))
            dx = max(0.0, min(1.0, xs - float(x0)))
            top = pos_grid_hwc[y0, x0] * (1.0 - dx) + pos_grid_hwc[y0, x1] * dx
            bot = pos_grid_hwc[y1, x0] * (1.0 - dx) + pos_grid_hwc[y1, x1] * dx
            out[iy, ix] = top * (1.0 - dy) + bot * dy
    return out


def _ref_rope_2d_normal_np(
    x_lhd: np.ndarray,
    pos_w: np.ndarray,
    pos_h: np.ndarray,
    theta: float = 10000.0,
) -> np.ndarray:
    seq_len, n_heads, d_head = x_lhd.shape
    half_d = d_head // 2
    out = x_lhd.astype(np.float32).copy()
    for p in range(seq_len):
        pw = float(pos_w[p])
        ph = float(pos_h[p])
        for i in range(half_d // 2):
            omega = theta ** (-2.0 * i / float(half_d))
            ang_w = pw * omega
            cw, sw = math.cos(ang_w), math.sin(ang_w)
            x0 = out[p, :, 2 * i].copy()
            x1 = out[p, :, 2 * i + 1].copy()
            out[p, :, 2 * i] = x0 * cw - x1 * sw
            out[p, :, 2 * i + 1] = x0 * sw + x1 * cw

            ang_h = ph * omega
            ch, sh = math.cos(ang_h), math.sin(ang_h)
            y0 = out[p, :, half_d + 2 * i].copy()
            y1 = out[p, :, half_d + 2 * i + 1].copy()
            out[p, :, half_d + 2 * i] = y0 * ch - y1 * sh
            out[p, :, half_d + 2 * i + 1] = y0 * sh + y1 * ch
    return out


def _ref_ln_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x32 = x.astype(np.float32)
    mean = np.mean(x32, axis=-1, keepdims=True)
    var = np.mean((x32 - mean) ** 2, axis=-1, keepdims=True)
    return (x32 - mean) / np.sqrt(var + eps) * w.astype(np.float32) + b.astype(np.float32)


def _ref_gelu_erf_np(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    return 0.5 * x32 * (1.0 + erf(x32 / math.sqrt(2.0)).astype(np.float32))


def _ggml_mul_mat_from_raw_bytes(
    raw_bytes: bytes,
    ggml_type: int,
    ne0_in: int,
    ne1_out: int,
    x_tokens_in: np.ndarray,
) -> np.ndarray:
    """Exact C++ `ggml_mul_mat(W, x)` semantics from raw GGUF bytes (`ne0` contiguous innermost)."""
    dt = np.float16 if ggml_type == 1 else np.float32
    w_flat = np.frombuffer(raw_bytes, dtype=dt).astype(np.float32)
    assert w_flat.size == ne0_in * ne1_out
    out = np.zeros((x_tokens_in.shape[0], ne1_out), dtype=np.float32)
    for j in range(ne1_out):
        row_j = w_flat[j * ne0_in : (j + 1) * ne0_in]
        out[:, j] = x_tokens_in.astype(np.float32) @ row_j
    return out


def _ref_inkling2v_forward_np(canvas_hwc: np.ndarray, weights_dict: dict[str, Any], cfg: dict[str, Any]) -> np.ndarray:
    p_size = cfg["patch_size"]
    d_model = cfg["embed_dim"]
    n_heads = cfg["num_heads"]
    d_head = d_model // n_heads
    eps = cfg["layer_norm_eps"]
    grid0 = cfg["image_size"] // p_size

    h_pad, w_pad, _ = canvas_hwc.shape
    p_y = h_pad // p_size
    p_x = w_pad // p_size
    n_patches = p_y * p_x

    # OIHW Conv2D patchify (no bias)
    w_patch = weights_dict["v.patch_embd.weight"].astype(np.float32)  # (d_model, 3, p_size, p_size)
    patches = np.zeros((n_patches, d_model), dtype=np.float32)
    chw = np.transpose(canvas_hwc.astype(np.float32), (2, 0, 1))
    for py in range(p_y):
        for px in range(p_x):
            window = chw[:, py * p_size : (py + 1) * p_size, px * p_size : (px + 1) * p_size]
            patches[py * p_x + px] = np.tensordot(w_patch, window, axes=([1, 2, 3], [0, 1, 2]))

    pos_grid = weights_dict["v.position_embd.weight"].astype(np.float32).reshape(grid0, grid0, d_model)
    pos_resized = _ref_bilinear_pos_embd_np(pos_grid, p_y, p_x).reshape(n_patches, d_model)
    patches = patches + pos_resized

    cls_tok = (
        weights_dict["v.class_embd"].astype(np.float32)
        + weights_dict["v.class_position_embd.weight"].astype(np.float32)
    )[None, :]
    x = np.concatenate([cls_tok, patches], axis=0)
    x = _ref_ln_np(x, weights_dict["v.pre_ln.weight"], weights_dict["v.pre_ln.bias"], eps=eps)

    pos_w = np.array([0] + [px + 1 for _py in range(p_y) for px in range(p_x)], dtype=np.int32)
    pos_h = np.array([0] + [py + 1 for py in range(p_y) for _px in range(p_x)], dtype=np.int32)

    seq_len = 1 + n_patches
    scale = 1.0 / math.sqrt(d_head)
    for il in range(cfg["num_layers"]):
        pfx = f"v.blk.{il}."
        u = _ref_ln_np(x, weights_dict[pfx + "ln1.weight"], weights_dict[pfx + "ln1.bias"], eps=eps)
        q = (u @ weights_dict[pfx + "attn_q.weight"].astype(np.float32).T + weights_dict[pfx + "attn_q.bias"]).reshape(
            seq_len, n_heads, d_head
        )
        k = (u @ weights_dict[pfx + "attn_k.weight"].astype(np.float32).T + weights_dict[pfx + "attn_k.bias"]).reshape(
            seq_len, n_heads, d_head
        )
        v = (u @ weights_dict[pfx + "attn_v.weight"].astype(np.float32).T + weights_dict[pfx + "attn_v.bias"]).reshape(
            seq_len, n_heads, d_head
        )
        q = _ref_rope_2d_normal_np(q, pos_w, pos_h, theta=cfg["rope_theta"])
        k = _ref_rope_2d_normal_np(k, pos_w, pos_h, theta=cfg["rope_theta"])

        # Bidirectional SDPA
        qh = np.transpose(q, (1, 0, 2))  # (H, L, D)
        kh = np.transpose(k, (1, 0, 2))
        vh = np.transpose(v, (1, 0, 2))
        scores = np.matmul(qh, np.transpose(kh, (0, 2, 1))) * scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        ctx = np.transpose(np.matmul(probs, vh), (1, 0, 2)).reshape(seq_len, d_model)
        attn_out = ctx @ weights_dict[pfx + "attn_out.weight"].astype(np.float32).T + weights_dict[pfx + "attn_out.bias"]
        x = x + attn_out * weights_dict[pfx + "ls1.weight"].astype(np.float32)

        m = _ref_ln_np(x, weights_dict[pfx + "ln2.weight"], weights_dict[pfx + "ln2.bias"], eps=eps)
        m = m @ weights_dict[pfx + "ffn_up.weight"].astype(np.float32).T + weights_dict[pfx + "ffn_up.bias"]
        m = _ref_gelu_erf_np(m)
        m = m @ weights_dict[pfx + "ffn_down.weight"].astype(np.float32).T + weights_dict[pfx + "ffn_down.bias"]
        x = x + m * weights_dict[pfx + "ls2.weight"].astype(np.float32)

    # Drop CLS (no post_ln!) + 2x2 spatial merge in (y_sub, x_sub) order + bias-free projector
    patch_out = x[1:, :]  # (p_y * p_x, d_model)
    merged = (
        patch_out.reshape(p_y // 2, 2, p_x // 2, 2, d_model)
        .transpose(0, 2, 1, 3, 4)
        .reshape((p_y // 2) * (p_x // 2), 4 * d_model)
    )
    h = _ref_gelu_erf_np(merged @ weights_dict["mm.1.weight"].astype(np.float32).T)
    proj = h @ weights_dict["mm.2.weight"].astype(np.float32).T
    return proj.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Image Preprocessing Tests
# ---------------------------------------------------------------------------
def test_preprocess_small_aligned_and_unaligned_negative_border_padding():
    from torad_tpu.models.inkling2_small.vision import preprocess_inkling2v_image

    # 800x600: ALIGN(800,40)*ALIGN(600,40) = 480,000 <= 6,553,600 -> NO upscaling or resize
    rng = np.random.default_rng(42)
    arr_800x600 = rng.integers(0, 256, size=(600, 800, 3), dtype=np.uint8)
    arr_800x600[0, 0] = [0, 128, 255]
    png_800x600 = _make_png_bytes(arr_800x600)
    prep = preprocess_inkling2v_image(png_800x600)

    assert prep.canvas.shape == (600, 800, 3)
    assert prep.canvas.dtype == np.float32
    assert prep.p_y == 30 and prep.p_x == 40
    assert prep.n_patches == 1200
    assert prep.n_vis == 300
    assert prep.sha256_hex == hashlib.sha256(png_800x600).hexdigest()
    np.testing.assert_allclose(
        prep.canvas[0, 0],
        np.array([-1.0, (128.0 - 127.5) / 127.5, 1.0], dtype=np.float32),
        rtol=0,
        atol=1e-7,
    )

    # 100x70 unaligned -> padded to (80, 120, 3) with exact -128.5 / 127.5 border!
    arr_100x70 = np.full((70, 100, 3), 200, dtype=np.uint8)
    prep_unaligned = preprocess_inkling2v_image(_make_png_bytes(arr_100x70))
    assert prep_unaligned.canvas.shape == (80, 120, 3)
    assert prep_unaligned.p_y == 4 and prep_unaligned.p_x == 6
    assert prep_unaligned.n_patches == 24 and prep_unaligned.n_vis == 6

    expected_pad = np.float32(-128.5) / np.float32(127.5)
    assert float(expected_pad) == pytest.approx(-128.5 / 127.5, abs=1e-7)
    assert not np.isclose(expected_pad, 0.0)
    assert not np.isclose(expected_pad, -1.0)
    np.testing.assert_allclose(prep_unaligned.canvas[70:80, :, :], expected_pad, rtol=0, atol=1e-7)
    np.testing.assert_allclose(prep_unaligned.canvas[:, 100:120, :], expected_pad, rtol=0, atol=1e-7)
    np.testing.assert_allclose(
        prep_unaligned.canvas[:70, :100, :],
        np.float32((200.0 - 127.5) / 127.5),
        rtol=0,
        atol=1e-7,
    )


def test_preprocess_huge_image_preserved_ratio_downscale_and_exif_rgba():
    from torad_tpu.models.inkling2_small.vision import preprocess_inkling2v_image

    # 4000x3000 -> 12,000,000 > 6,553,600 -> floored to multiples of 40 (2920x2200 = 6,424,000 <= 6,553,600)
    arr_huge = np.zeros((3000, 4000, 3), dtype=np.uint8)
    arr_huge[:, :2000, 0] = 255
    arr_huge[:, 2000:, 2] = 255
    prep_huge = preprocess_inkling2v_image(_make_png_bytes(arr_huge))
    h_pad, w_pad, c = prep_huge.canvas.shape
    assert c == 3
    assert h_pad % 40 == 0 and w_pad % 40 == 0
    assert h_pad * w_pad <= 6_553_600
    assert (w_pad, h_pad) == (2920, 2200)
    assert prep_huge.n_vis == (2200 // 40) * (2920 // 40) <= 4096

    # RGBA + EXIF Orientation=6 (stored 100h x 60w -> rotated 90 CW to 60h x 100w -> padded to 80h x 120w)
    rgba = np.zeros((100, 60, 4), dtype=np.uint8)
    rgba[:10, :10] = [250, 10, 20, 128]
    prep_exif = preprocess_inkling2v_image(_make_png_bytes(rgba, mode="RGBA", exif_orientation=6))
    assert prep_exif.canvas.shape == (80, 120, 3)
    assert np.all(np.isfinite(prep_exif.canvas))


# ---------------------------------------------------------------------------
# 2. Half-Pixel Bilinear Position Embedding & 1-Indexed 2D Axial RoPE Tests
# ---------------------------------------------------------------------------
def test_half_pixel_bilinear_position_embedding_interpolation():
    from torad_tpu.models.inkling2_small.vision import interpolate_position_embeddings_2d

    rng = np.random.default_rng(7)
    pos_weight = rng.standard_normal((1024, 1024)).astype(np.float32)
    pos_grid = pos_weight.reshape(32, 32, 1024)

    # Exact identity at 32x32
    same = np.asarray(interpolate_position_embeddings_2d(pos_weight, 32, 32))
    np.testing.assert_allclose(same, pos_weight, rtol=0, atol=1e-7)

    # Downsample (4, 6) and asymmetric upsample (38, 26)
    for py, px in ((4, 6), (38, 26)):
        got = np.asarray(interpolate_position_embeddings_2d(pos_weight, py, px))
        ref = _ref_bilinear_pos_embd_np(pos_grid, py, px).reshape(py * px, 1024)
        assert got.shape == (py * px, 1024)
        np.testing.assert_allclose(got, ref, rtol=5e-6, atol=5e-6)


def test_2d_axial_rope_normal_1_indexed_matches_ggml_reference():
    from torad_tpu.models.inkling2_small.vision import apply_2d_axial_rope

    p_y, p_x = 4, 6
    seq_len = 1 + p_y * p_x
    rng = np.random.default_rng(19)
    x = rng.standard_normal((seq_len, 16, 64)).astype(np.float32)
    pos_w = np.array([0] + [ix + 1 for _iy in range(p_y) for ix in range(p_x)], dtype=np.int32)
    pos_h = np.array([0] + [iy + 1 for iy in range(p_y) for _ix in range(p_x)], dtype=np.int32)

    got = np.asarray(apply_2d_axial_rope(x, pos_w, pos_h, rope_theta=10000.0))
    ref = _ref_rope_2d_normal_np(x, pos_w, pos_h, theta=10000.0)

    # CLS at (0, 0) MUST be exact identity rotation
    np.testing.assert_allclose(got[0], x[0], rtol=0, atol=1e-7)
    # Full tensor matches adjacent-pair (2i, 2i+1) GGML_ROPE_TYPE_NORMAL
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)

    # Sanity: ensure x-only change at patch (x=1,y=0) vs (x=0,y=0) leaves y-half [32:64] invariant
    probe = np.ones((seq_len, 16, 64), dtype=np.float32)
    rot_probe = np.asarray(apply_2d_axial_rope(probe, pos_w, pos_h, rope_theta=10000.0))
    np.testing.assert_allclose(rot_probe[1, :, 32:], rot_probe[2, :, 32:], rtol=0, atol=1e-6)
    assert not np.allclose(rot_probe[1, :, :32], rot_probe[2, :, :32])


# ---------------------------------------------------------------------------
# 3. Full `Inkling2vEncoder` Forward Pass, Bucket Masking & GGUF Round-Trip
# ---------------------------------------------------------------------------
def _build_synthetic_full_shape_gguf(path: Path, *, num_layers: int = 2, use_f16: bool = True) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(1234)
    d_model = 1024
    d_ff = 4096
    proj_dim = 4608
    patch_size = 20
    image_size = 640
    n_merge = 2
    lin_type = 1 if use_f16 else 0

    def _w(shape_np: tuple[int, ...], scale: float = 0.02, f16: bool = True) -> np.ndarray:
        arr = (rng.standard_normal(shape_np) * scale).astype(np.float32)
        return arr.astype(np.float16) if (f16 and use_f16) else arr

    metadata: dict[str, tuple[int, Any]] = {
        "general.architecture": (8, "clip"),
        "general.type": (8, "mmproj"),
        "clip.has_vision_encoder": (7, True),
        "clip.vision.projector_type": (8, "inkling2v"),
        "clip.vision.projection_dim": (4, proj_dim),
        "clip.vision.image_size": (4, image_size),
        "clip.vision.patch_size": (4, patch_size),
        "clip.vision.embedding_length": (4, d_model),
        "clip.vision.feed_forward_length": (4, d_ff),
        "clip.vision.block_count": (4, num_layers),
        "clip.vision.attention.head_count": (4, 16),
        "clip.vision.attention.layer_norm_epsilon": (6, 1e-5),
        "clip.vision.spatial_merge_size": (4, n_merge),
        "clip.vision.image_mean": (9, [0.5, 0.5, 0.5]),
        "clip.vision.image_std": (9, [0.5, 0.5, 0.5]),
    }

    tensors: list[tuple[str, tuple[int, ...], int, np.ndarray]] = []
    wdict: dict[str, np.ndarray] = {}

    def _reg(name: str, dims_gguf: tuple[int, ...], ggml_t: int, arr: np.ndarray) -> None:
        tensors.append((name, dims_gguf, ggml_t, arr))
        wdict[name] = arr

    _reg("v.class_embd", (d_model,), 0, _w((d_model,), 0.05, f16=False))
    _reg("v.class_position_embd.weight", (d_model,), 0, _w((d_model,), 0.05, f16=False))
    _reg("v.patch_embd.weight", (patch_size, patch_size, 3, d_model), lin_type, _w((d_model, 3, patch_size, patch_size), 0.02))
    _reg("v.position_embd.weight", (d_model, 1024), 0, _w((1024, d_model), 0.02, f16=False))
    _reg("v.pre_ln.weight", (d_model,), 0, 1.0 + _w((d_model,), 0.05, f16=False))
    _reg("v.pre_ln.bias", (d_model,), 0, _w((d_model,), 0.02, f16=False))

    for il in range(num_layers):
        p = f"v.blk.{il}."
        _reg(p + "ln1.weight", (d_model,), 0, 1.0 + _w((d_model,), 0.05, f16=False))
        _reg(p + "ln1.bias", (d_model,), 0, _w((d_model,), 0.02, f16=False))
        for an in ("attn_q", "attn_k", "attn_v", "attn_out"):
            _reg(p + f"{an}.weight", (d_model, d_model), lin_type, _w((d_model, d_model), 0.02))
            _reg(p + f"{an}.bias", (d_model,), 0, _w((d_model,), 0.02, f16=False))
        _reg(p + "ls1.weight", (d_model,), 0, np.linspace(0.1, 0.9, d_model, dtype=np.float32))
        _reg(p + "ln2.weight", (d_model,), 0, 1.0 + _w((d_model,), 0.05, f16=False))
        _reg(p + "ln2.bias", (d_model,), 0, _w((d_model,), 0.02, f16=False))
        _reg(p + "ffn_up.weight", (d_model, d_ff), lin_type, _w((d_ff, d_model), 0.02))
        _reg(p + "ffn_up.bias", (d_ff,), 0, _w((d_ff,), 0.02, f16=False))
        _reg(p + "ffn_down.weight", (d_ff, d_model), lin_type, _w((d_model, d_ff), 0.02))
        _reg(p + "ffn_down.bias", (d_model,), 0, _w((d_model,), 0.02, f16=False))
        _reg(p + "ls2.weight", (d_model,), 0, np.linspace(0.2, 0.7, d_model, dtype=np.float32))

    _reg("mm.1.weight", (4096, 4096), lin_type, _w((4096, 4096), 0.015))
    _reg("mm.2.weight", (4096, proj_dim), lin_type, _w((proj_dim, 4096), 0.015))

    _write_gguf_v3(path, metadata, tensors)
    cfg = {
        "patch_size": patch_size,
        "image_size": image_size,
        "embed_dim": d_model,
        "ffn_dim": d_ff,
        "num_heads": 16,
        "num_layers": num_layers,
        "projection_dim": proj_dim,
        "layer_norm_eps": 1e-5,
        "rope_theta": 10000.0,
    }
    return wdict, cfg


def test_full_inkling2v_encoder_matches_numpy_reference_and_bucket_masking(tmp_path: Path):
    from torad_tpu.models.inkling2_small.loader.mmproj_loader import load_inkling2v_weights
    from torad_tpu.models.inkling2_small.vision import Inkling2vEncoder, preprocess_inkling2v_image

    gguf_path = tmp_path / "synthetic_2l_mmproj.gguf"
    wdict, cfg = _build_synthetic_full_shape_gguf(gguf_path, num_layers=2, use_f16=True)

    weights = load_inkling2v_weights(gguf_path, mesh=None)
    encoder = Inkling2vEncoder(weights, mesh=None, max_cache_entries=16)
    encoder.warmup_buckets((64, 256))

    rng = np.random.default_rng(99)
    img_bytes = _make_png_bytes(rng.integers(0, 256, size=(70, 100, 3), dtype=np.uint8))
    prep = preprocess_inkling2v_image(img_bytes)
    ref_f32 = _ref_inkling2v_forward_np(prep.canvas, wdict, cfg)
    ref_bf16 = ref_f32.astype(ml_dtypes.bfloat16)

    # Compare exact unpadded vs bucket=64 vs bucket=256
    unpadded_part = encoder.encode_preprocessed(prep, use_bucket=False)
    bucketed_part = encoder.encode_image_bytes(img_bytes)

    assert bucketed_part.n_vis == 6
    assert bucketed_part.embeddings.shape == (6, 4608)
    assert bucketed_part.embeddings.dtype == ml_dtypes.bfloat16
    assert len(bucketed_part.token_ids) == 6

    # Compare the two shapes to the independent FP32 reference. Different GEMM
    # tilings can round differently, especially near zero where a BF16 ULP shrinks.
    unpadded = unpadded_part.embeddings
    bucketed = bucketed_part.embeddings
    for actual in (unpadded, bucketed):
        np.testing.assert_allclose(actual.astype(np.float32), ref_f32, rtol=4.5e-3, atol=2e-5)
        assert float(np.mean(actual == ref_bf16)) > 0.995
    assert float(np.mean(unpadded == bucketed)) > 0.999

    # Hold the shape fixed so any difference can only come from the padded keys.
    # A positive control exposes the same rows to prove the perturbation matters.
    inputs = encoder._build_host_inputs(prep.canvas, prep.p_y, prep.p_x, 64)
    patches, positions, pos_w, pos_h, valid_len, merge_idx = inputs
    tail = slice(prep.n_patches, None)
    patches[tail] = rng.standard_normal(patches[tail].shape)
    positions[tail] = rng.standard_normal(positions[tail].shape)
    forward = encoder._get_or_create_bucket_fn(64)

    def encode_tail(length: np.int32) -> np.ndarray:
        arrays = (patches, positions, pos_w, pos_h, length, merge_idx)
        result = forward(encoder._device_weights, *(encoder._put_replicated(x) for x in arrays))
        return np.asarray(result)[:prep.n_vis]

    np.testing.assert_array_equal(encode_tail(valid_len).view(np.uint16), bucketed.view(np.uint16))
    assert not np.array_equal(encode_tail(np.int32(len(patches) + 1)), bucketed)

    # Thread-safe concurrent LRU cache hit check
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(encoder.encode_image_bytes, [img_bytes] * 12))
    for r in results:
        assert r.token_ids == bucketed_part.token_ids
        assert np.array_equal(r.embeddings, bucketed_part.embeddings)


def test_gguf_422_tensor_shapes_and_ggml_mul_mat_orientation(tmp_path: Path):
    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint
    from torad_tpu.models.inkling2_small.loader.mmproj_loader import (
        ABLITERATED_MMPROJ_GGUF_URL,
        ABLITERATED_MMPROJ_SHA256_PREFIX,
        load_inkling2v_weights,
        resolve_or_download_mmproj_gguf,
    )

    assert sharded_checkpoint.ABLITERATED_MMPROJ_GGUF_URL == ABLITERATED_MMPROJ_GGUF_URL
    assert ABLITERATED_MMPROJ_SHA256_PREFIX in ABLITERATED_MMPROJ_GGUF_URL

    # Verify full 23-layer 422-tensor count + exact shape & ggml_mul_mat(W, x) equivalence
    # Use miniature dims scaled proportionally ONLY for fast 23L 422-tensor file-size test, AND verify
    # exact asymmetric ggml_mul_mat orientation on every rectangular & square weight!
    rng = np.random.default_rng(777)
    d_m, d_f, d_p = 64, 256, 288
    metadata = {
        "general.architecture": (8, "clip"),
        "general.type": (8, "mmproj"),
        "clip.has_vision_encoder": (7, True),
        "clip.vision.projector_type": (8, "inkling2v"),
        "clip.vision.projection_dim": (4, d_p),
        "clip.vision.image_size": (4, 640),
        "clip.vision.patch_size": (4, 20),
        "clip.vision.embedding_length": (4, d_m),
        "clip.vision.feed_forward_length": (4, d_f),
        "clip.vision.block_count": (4, 23),
        "clip.vision.attention.head_count": (4, 4),
        "clip.vision.attention.layer_norm_epsilon": (6, 1e-5),
        "clip.vision.spatial_merge_size": (4, 2),
    }
    tensors: list[tuple[str, tuple[int, ...], int, np.ndarray]] = []
    tensors.append(("v.class_embd", (d_m,), 0, rng.standard_normal((d_m,)).astype(np.float32)))
    tensors.append(("v.class_position_embd.weight", (d_m,), 0, rng.standard_normal((d_m,)).astype(np.float32)))
    tensors.append(("v.patch_embd.weight", (20, 20, 3, d_m), 1, rng.standard_normal((d_m, 3, 20, 20)).astype(np.float16)))
    tensors.append(("v.position_embd.weight", (d_m, 1024), 0, rng.standard_normal((1024, d_m)).astype(np.float32)))
    tensors.append(("v.pre_ln.weight", (d_m,), 0, np.ones((d_m,), dtype=np.float32)))
    tensors.append(("v.pre_ln.bias", (d_m,), 0, np.zeros((d_m,), dtype=np.float32)))

    for il in range(23):
        p = f"v.blk.{il}."
        tensors.append((p + "ln1.weight", (d_m,), 0, np.ones((d_m,), dtype=np.float32)))
        tensors.append((p + "ln1.bias", (d_m,), 0, np.zeros((d_m,), dtype=np.float32)))
        for an in ("attn_q", "attn_k", "attn_v", "attn_out"):
            tensors.append((p + f"{an}.weight", (d_m, d_m), 1, rng.standard_normal((d_m, d_m)).astype(np.float16)))
            tensors.append((p + f"{an}.bias", (d_m,), 0, np.zeros((d_m,), dtype=np.float32)))
        tensors.append((p + "ls1.weight", (d_m,), 0, np.ones((d_m,), dtype=np.float32)))
        tensors.append((p + "ln2.weight", (d_m,), 0, np.ones((d_m,), dtype=np.float32)))
        tensors.append((p + "ln2.bias", (d_m,), 0, np.zeros((d_m,), dtype=np.float32)))
        tensors.append((p + "ffn_up.weight", (d_m, d_f), 1, rng.standard_normal((d_f, d_m)).astype(np.float16)))
        tensors.append((p + "ffn_up.bias", (d_f,), 0, np.zeros((d_f,), dtype=np.float32)))
        tensors.append((p + "ffn_down.weight", (d_f, d_m), 1, rng.standard_normal((d_m, d_f)).astype(np.float16)))
        tensors.append((p + "ffn_down.bias", (d_m,), 0, np.zeros((d_m,), dtype=np.float32)))
        tensors.append((p + "ls2.weight", (d_m,), 0, np.ones((d_m,), dtype=np.float32)))

    w_mm1 = rng.standard_normal((4 * d_m, 4 * d_m)).astype(np.float16)
    w_mm2 = rng.standard_normal((d_p, 4 * d_m)).astype(np.float16)
    tensors.append(("mm.1.weight", (4 * d_m, 4 * d_m), 1, w_mm1))
    tensors.append(("mm.2.weight", (4 * d_m, d_p), 1, w_mm2))
    assert len(tensors) == 422

    gguf_422 = tmp_path / "mmproj_422.gguf"
    _write_gguf_v3(gguf_422, metadata, tensors)
    w = load_inkling2v_weights(gguf_422, mesh=None)

    assert w.num_layers == 23
    assert w.patch_embd_weight.shape == (d_m, 3, 20, 20)
    assert w.position_embd_weight.shape == (1024, d_m)
    assert w.ffn_up_weight.shape == (23, d_f, d_m)
    assert w.ffn_down_weight.shape == (23, d_m, d_f)
    assert w.mm_1_weight.shape == (4 * d_m, 4 * d_m)
    assert w.mm_2_weight.shape == (d_p, 4 * d_m)

    # Explicit ggml_mul_mat(W, x) equivalence check on square & rectangular weights
    x_m = rng.standard_normal((5, d_m)).astype(np.float32)
    wq0_np = dict((n, a) for n, _, _, a in tensors)["v.blk.0.attn_q.weight"]
    expected_q = _ggml_mul_mat_from_raw_bytes(wq0_np.tobytes(), 1, d_m, d_m, x_m)
    got_q = x_m @ np.asarray(w.attn_q_weight[0], dtype=np.float32).T
    np.testing.assert_allclose(got_q, expected_q, rtol=1e-5, atol=1e-5)
    # Prove transpose bug would fail (non-symmetric W != W.T)
    assert not np.allclose(x_m @ np.asarray(w.attn_q_weight[0], dtype=np.float32), expected_q)

    x_merged = rng.standard_normal((3, 4 * d_m)).astype(np.float32)
    expected_mm2 = _ggml_mul_mat_from_raw_bytes(w_mm2.tobytes(), 1, 4 * d_m, d_p, x_merged)
    got_mm2 = x_merged @ np.asarray(w.mm_2_weight, dtype=np.float32).T
    np.testing.assert_allclose(got_mm2, expected_mm2, rtol=1e-5, atol=1e-5)

    # Atomic HTTP download & cache resolution check
    payload = gguf_422.read_bytes()

    class _Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()

        def do_GET(self):
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                lo_s, hi_s = rng_hdr[len("bytes=") :].split("-")
                lo, hi = int(lo_s), int(hi_s)
                chunk = payload[lo : hi + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        cache_dir = tmp_path / "dl_cache"
        url = f"http://127.0.0.1:{srv.server_port}/test-mmproj.gguf"
        resolved = resolve_or_download_mmproj_gguf(url, cache_dir=cache_dir)
        assert resolved.is_file() and resolved.read_bytes() == payload
        assert not list(cache_dir.glob("*.part"))
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------
# 4. Deterministic Negative Vision Token IDs
# ---------------------------------------------------------------------------
def test_allocate_image_token_span_bounds_determinism_and_disjointness():
    from torad_tpu.models.inkling2_small.vision import (
        DEFAULT_IMAGE_MAX_PIXELS,
        MAX_VISION_NEG_ID,
        MIN_VISION_NEG_ID,
        allocate_image_token_span,
        calc_size_preserved_ratio,
    )

    assert MIN_VISION_NEG_ID == -2_147_483_648
    assert MAX_VISION_NEG_ID == -1024

    sha_hex = hashlib.sha256(b"diagram-alpha").hexdigest()
    sha_raw = hashlib.sha256(b"diagram-alpha").digest()
    span1 = allocate_image_token_span(sha_hex, 256)
    span2 = allocate_image_token_span(sha_raw, 256)
    assert span1 == span2
    assert len(span1) == 256
    # V7: Per-position 256-bit BLAKE2b derivation (non-contiguous, high entropy across tokens)
    assert span1 != list(range(span1[0], span1[0] + 256))
    assert len(set(span1)) >= 255
    for tok in span1:
        assert MIN_VISION_NEG_ID <= tok <= MAX_VISION_NEG_ID
        packed = struct.pack("<i", tok)
        assert struct.unpack("<i", packed)[0] == tok

    # Distinct digests produce collision-free 9-token prefixes and full 4096-token spans
    seen_prefixes: set[tuple[int, ...]] = set()
    for i in range(64):
        d = b"\x00" * 31 + bytes([i])
        sp = allocate_image_token_span(d, 4096)
        assert len(sp) == 4096
        assert all(MIN_VISION_NEG_ID <= t <= MAX_VISION_NEG_ID for t in sp)
        pfx = tuple(sp[:9])
        assert pfx not in seen_prefixes
        seen_prefixes.add(pfx)

    # V3: Extreme aspect ratio (1 x 1_000_000) strictly obeys aligned max_pixels <= 6,553,600 (<= 16,384 patches)
    for extreme_w, extreme_h in ((1, 1_000_000), (1_000_000, 1), (3, 500_000)):
        rw, rh = calc_size_preserved_ratio(extreme_w, extreme_h)
        assert rw >= 40 and rh >= 40
        assert rw % 40 == 0 and rh % 40 == 0
        assert rw * rh <= DEFAULT_IMAGE_MAX_PIXELS
        assert (rw // 20) * (rh // 20) <= 16_384


# ---------------------------------------------------------------------------
# 5. Multimodal Chat Rendering (`chat_format.py`)
# ---------------------------------------------------------------------------
def test_render_inkling_multimodal_tokens_pure_text_user_and_tool_images():
    from torad_tpu.models.inkling2_small.chat import (
        render_inkling2_prompt,
        render_inkling_chat,
        render_inkling_multimodal_tokens,
    )
    from torad_tpu.models.inkling2_small.vision import EncodedVisionPart, allocate_image_token_span

    SPECIALS = [
        "<|message_system|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_image|>",
        "<|content_thinking|>",
        "<|content_xml|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ]
    spec_to_id = {tok: 200000 + i for i, tok in enumerate(SPECIALS)}
    id_to_spec = {v: k for k, v in spec_to_id.items()}

    def _encode_text(s: str) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(s):
            matched = False
            for sp, sid in spec_to_id.items():
                if s.startswith(sp, i):
                    out.append(sid)
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                out.append(ord(s[i]))
                i += 1
        return out

    def _decode_debug(toks: list[int]) -> str:
        pieces: list[str] = []
        for t in toks:
            if t < 0:
                pieces.append(f"[{t}]")
            elif t in id_to_spec:
                pieces.append(id_to_spec[t])
            else:
                pieces.append(chr(t))
        return "".join(pieces)

    # 1. Pure-text equivalence
    pure_msgs = [
        {"role": "system", "content": "You are Inkling."},
        {"role": "user", "content": "Explain paging."},
    ]
    assert render_inkling_chat(pure_msgs) == render_inkling2_prompt(pure_msgs)
    toks_pure, spans_pure = render_inkling_multimodal_tokens(
        pure_msgs, None, True, _encode_text, vision_encoder=None
    )
    assert spans_pure == ()
    assert toks_pure == _encode_text(render_inkling2_prompt(pure_msgs))

    # 2. Multi-image user turn + tool message with text & image
    class _FakeVisionEncoder:
        def encode_image_bytes(self, raw: bytes) -> EncodedVisionPart:
            sha = hashlib.sha256(raw).hexdigest()
            tids = tuple(allocate_image_token_span(sha, 4))
            emb = np.full((4, 4608), len(raw), dtype=ml_dtypes.bfloat16)
            return EncodedVisionPart(sha256_hex=sha, n_vis=4, token_ids=tids, embeddings=emb)

    fake_enc = _FakeVisionEncoder()
    b1 = b"PNG_IMAGE_ONE"
    b2 = b"PNG_IMAGE_TWO_LONGER"
    b2_uri = "data:image/png;base64," + base64.b64encode(b2).decode("ascii")

    mm_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image_bytes", "bytes": b1},
                {"type": "text", "text": "Inspect this screenshot."},
            ],
        },
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "Read", "arguments": {"path": "arch.png"}}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "Read arch.png"},
                {"type": "image_url", "image_url": {"url": b2_uri}},
            ],
        },
    ]

    toks_mm, spans_mm = render_inkling_multimodal_tokens(
        mm_msgs, None, True, _encode_text, vision_encoder=fake_enc
    )
    assert len(spans_mm) == 2
    s0, e0, emb0 = spans_mm[0]
    s1, e1, emb1 = spans_mm[1]
    assert e0 - s0 == 4 and emb0.shape == (4, 4608)
    assert e1 - s1 == 4 and emb1.shape == (4, 4608)
    assert all(t < 0 for t in toks_mm[s0:e0])
    assert all(t < 0 for t in toks_mm[s1:e1])

    decoded = _decode_debug(toks_mm)
    p1_ids = "".join(f"[{t}]" for t in fake_enc.encode_image_bytes(b1).token_ids)
    p2_ids = "".join(f"[{t}]" for t in fake_enc.encode_image_bytes(b2).token_ids)
    assert f"<|message_user|><|content_image|>{p1_ids}<|end_message|><|message_user|><|content_text|>Inspect this screenshot.<|end_message|>" in decoded
    assert f"<|message_tool|>Read<|content_text|>Read arch.png<|end_message|><|message_tool|>Read<|content_image|>{p2_ids}<|end_message|>" in decoded


# ---------------------------------------------------------------------------
# 6. Hybrid PDF Extraction (`extract_pdf_multimodal_parts`)
# ---------------------------------------------------------------------------
def test_extract_pdf_multimodal_parts_two_page_hybrid_and_render_cap():
    from torad_tpu.models.inkling2_small.vision import extract_pdf_multimodal_parts

    pdf_bytes = _build_two_page_pdf_bytes()
    parts = extract_pdf_multimodal_parts(pdf_bytes, max_rendered_pages=8, dpi=150)

    assert len(parts) == 4
    assert parts[0]["type"] == "text"
    assert parts[0]["text"].startswith("[PDF Page 1/2]")
    assert "Page One Architecture Spec" in parts[0]["text"]

    assert parts[1]["type"] == "image_bytes"
    assert parts[1]["media_type"] == "image/png"
    assert parts[1]["sha256"] == hashlib.sha256(parts[1]["bytes"]).hexdigest()
    im1 = Image.open(io.BytesIO(parts[1]["bytes"]))
    assert im1.size[0] >= 500 and im1.size[1] >= 500

    assert parts[2]["type"] == "text"
    assert parts[2]["text"].startswith("[PDF Page 2/2]")
    assert "Page Two Latency Table" in parts[2]["text"]

    assert parts[3]["type"] == "image_bytes"
    assert parts[3]["sha256"] != parts[1]["sha256"]

    # When max_rendered_pages=1, page 2 still gets full text extraction without rendering a 2nd PNG
    capped = extract_pdf_multimodal_parts(pdf_bytes, max_rendered_pages=1, dpi=100)
    img_parts = [p for p in capped if p["type"] == "image_bytes"]
    txt_parts = [p for p in capped if p["type"] == "text"]
    assert len(img_parts) == 1
    assert any("Page Two Latency Table" in p["text"] for p in txt_parts)


# ---------------------------------------------------------------------------
# 7. Mesh Placement, Offline Wheel Unpack & Cython Binary Packager Targets
# ---------------------------------------------------------------------------
def test_mesh_placement_offline_wheel_fallback_and_cythonize_clean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from Cython.Compiler.Main import CompilationOptions, compile_single
    import jax
    from jax.sharding import Mesh

    from torad_tpu.models.inkling2_small.loader.mmproj_loader import load_inkling2v_weights
    import torad_tpu.models.inkling2_small.vision as vmod
    from torad_tpu.models.inkling2_small.vision import Inkling2vEncoder
    from tools.build_binary import REPO_ROOT, _collect_module_targets, _verify_source_free_bundle

    # 1. Verify build_binary module targets & source-free check with .whl present
    targets = _collect_module_targets(REPO_ROOT)
    names = {t.dotted_name for t in targets}
    assert "torad_tpu.models.inkling2_small.__init__" in names
    assert "torad_tpu.models.inkling2_small.vision" in names
    assert "torad_tpu.models.inkling2_small.loader.mmproj_loader" in names

    # Verify Cython translates all our new/updated modules to C cleanly with production directives
    c_out = tmp_path / "cython_c"
    directives = {
        "language_level": "3",
        "annotation_typing": False,
        "binding": True,
        "embedsignature": False,
    }
    for dotted in (
        "torad_tpu.models.inkling2_small.__init__",
        "torad_tpu.models.inkling2_small.vision",
        "torad_tpu.models.inkling2_small.loader.mmproj_loader",
        "torad_tpu.models.inkling2_small.chat",
    ):
        tgt = next(t for t in targets if t.dotted_name == dotted)
        assert tgt.source_path is not None
        staged = tmp_path / "src" / (tgt.rel_out_path + ".py")
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(tgt.source_path.read_bytes())
        c_file = c_out / (tgt.rel_out_path + ".c")
        c_file.parent.mkdir(parents=True, exist_ok=True)
        copts = CompilationOptions(
            language_level=3,
            output_file=str(c_file),
            compiler_directives=directives,
        )
        res = compile_single(str(staged), copts, full_module_name=tgt.dotted_name)
        assert res.num_errors == 0 and c_file.is_file()

    # 2. Verify Mesh sharded placement matches mesh=None
    gguf_path = tmp_path / "mesh_test.gguf"
    _build_synthetic_full_shape_gguf(gguf_path, num_layers=1, use_f16=True)
    mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("tp",))
    w_mesh = load_inkling2v_weights(gguf_path, mesh=mesh)
    w_plain = load_inkling2v_weights(gguf_path, mesh=None)
    enc_mesh = Inkling2vEncoder(w_mesh, mesh=mesh)
    enc_plain = Inkling2vEncoder(w_plain, mesh=None)

    img_bytes = _make_png_bytes(np.full((40, 40, 3), 120, dtype=np.uint8))
    p_mesh = enc_mesh.encode_image_bytes(img_bytes)
    p_plain = enc_plain.encode_image_bytes(img_bytes)
    assert p_mesh.token_ids == p_plain.token_ids
    np.testing.assert_allclose(
        p_mesh.embeddings.astype(np.float32),
        p_plain.embeddings.astype(np.float32),
        rtol=1e-5,
        atol=1e-5,
    )

    # 3. Verify _verify_source_free_bundle permits wheels/*.whl
    fake_elf = bytearray(64)
    fake_elf[:4] = b"\x7fELF"
    fake_elf[4] = 2
    fake_elf[18:20] = (62).to_bytes(2, "little")
    bdir = tmp_path / "bundle_check" / "torad-tpu-serve"
    (bdir / "lib").mkdir(parents=True)
    (bdir / "lib_so").mkdir(parents=True)
    (bdir / "wheels").mkdir(parents=True)
    (bdir / "torad-tpu-serve").write_bytes(bytes(fake_elf))
    (bdir / "lib" / "libpython3.12.so.1.0").write_bytes(bytes(fake_elf))
    (bdir / "lib_so" / "mod.so").write_bytes(bytes(fake_elf))
    import zipfile

    whl_path = bdir / "wheels" / "dummy_offline_pkg-1.0-py3-none-any.whl"
    with zipfile.ZipFile(whl_path, "w") as zf:
        zf.writestr("dummy_offline_pkg/__init__.py", "MARKER = 42\n")
    _verify_source_free_bundle(bdir)

    # Verify offline wheel unpack helper adds wheel contents when initial import fails & pip/uv unavailable
    import builtins

    real_import = builtins.__import__
    blocked_once = {"done": False}

    def _mock_import(name, *args, **kwargs):
        if name == "pypdfium2" and not blocked_once["done"]:
            blocked_once["done"] = True
            raise ImportError("simulated fresh Spot VM missing pypdfium2")
        return real_import(name, *args, **kwargs)

    unpack_dir = tmp_path / "wheel_unpack"
    monkeypatch.setenv("TORAD_TPU_BUNDLE_DIR", str(bdir))
    monkeypatch.setenv("TORAD_TPU_WHEEL_CACHE_DIR", str(unpack_dir))
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "nonexistent_venv"))
    monkeypatch.setattr(vmod, "_DEPS_READY", False)
    monkeypatch.setattr(builtins, "__import__", _mock_import)
    vmod.ensure_multimodal_runtime_deps()
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert blocked_once["done"] is True
    assert vmod._DEPS_READY is True
    import dummy_offline_pkg  # type: ignore[import-not-found]

    assert dummy_offline_pkg.MARKER == 42

