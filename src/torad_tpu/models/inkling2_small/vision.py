"""Native JAX/TPU implementation of the Inkling-2 Vision (`inkling2v`) ViT encoder,
2x2 spatial patch merger, 2-layer projector, deterministic negative token allocator,
and hybrid PDF text + rendered-page multimodal extractor.

Matches `torad-llama.cpp` (`tools/mtmd/models/inkling2v.cpp`, `mtmd-image.cpp`,
`mtmd-graph.cpp`, `mtmd-subcontext.cpp`) equation-for-equation.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import importlib
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Optional, Sequence
import zipfile

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import ml_dtypes
import numpy as np

from torad_tpu.models.inkling2_small.loader.mmproj_loader import Inkling2vWeights

MIN_VISION_NEG_ID: int = -2_147_483_648
MAX_VISION_NEG_ID: int = -1024

DEFAULT_PATCH_SIZE: int = 20
DEFAULT_SPATIAL_MERGE_SIZE: int = 2
DEFAULT_IMAGE_ALIGN: int = DEFAULT_PATCH_SIZE * DEFAULT_SPATIAL_MERGE_SIZE  # 40 px
DEFAULT_IMAGE_MIN_PIXELS: int = DEFAULT_IMAGE_ALIGN * DEFAULT_IMAGE_ALIGN   # 1,600 px
DEFAULT_IMAGE_MAX_PIXELS: int = 4096 * DEFAULT_IMAGE_MIN_PIXELS             # 6,553,600 px
DEFAULT_PATCH_BUCKETS: tuple[int, ...] = (256, 1024, 4096, 8192, 16384)

_DEPS_LOCK = threading.Lock()
_DEPS_READY = False
# Native PDFium (`libpdfium.so` via ctypes) forbids concurrent calls across threads
# even on independent PdfDocument instances; serialize all PDFium access here.
_PDFIUM_LOCK = threading.Lock()


def ensure_multimodal_runtime_deps() -> None:
    """Ensure `PIL` (`Pillow`) and `pypdfium2` are importable at runtime.

    On fresh Spot TPU VMs where only the `torad-tpu-serve` tarball is updated, installs or
    atomically unpacks offline wheels bundled under `$TORAD_TPU_BUNDLE_DIR/wheels/*.whl`
    with zero network access.
    """
    global _DEPS_READY
    if _DEPS_READY:
        return
    with _DEPS_LOCK:
        if _DEPS_READY:
            return
        try:
            import PIL.Image  # noqa: F401
            import PIL.ImageOps  # noqa: F401
            import pypdfium2  # noqa: F401

            _DEPS_READY = True
            return
        except ImportError:
            pass

        candidate_dirs: list[Path] = []
        bundle_env = os.environ.get("TORAD_TPU_BUNDLE_DIR")
        if bundle_env:
            candidate_dirs.append(Path(bundle_env) / "wheels")
        try:
            mod_file = Path(__file__).resolve()
            for anc in mod_file.parents:
                wdir = anc / "wheels"
                if wdir.is_dir():
                    candidate_dirs.append(wdir)
                    break
        except Exception:
            pass

        wheels_dir = next((d for d in candidate_dirs if d.is_dir()), None)
        whl_files = sorted(wheels_dir.glob("*.whl")) if wheels_dir is not None else []
        if whl_files:
            assert wheels_dir is not None
            installed = False
            venv_dir = os.environ.get("VIRTUAL_ENV")
            venv_py = str(Path(venv_dir) / "bin" / "python") if venv_dir else ""
            if venv_py and Path(venv_py).is_file():
                res = subprocess.run(
                    [
                        venv_py,
                        "-m",
                        "pip",
                        "install",
                        "--quiet",
                        "--no-index",
                        "--find-links",
                        str(wheels_dir),
                        "--no-deps",
                        *[str(w) for w in whl_files],
                    ],
                    capture_output=True,
                )
                if res.returncode == 0:
                    installed = True
                else:
                    uv_bin = shutil.which("uv")
                    if uv_bin:
                        res_uv = subprocess.run(
                            [
                                uv_bin,
                                "pip",
                                "install",
                                "--quiet",
                                "--python",
                                venv_py,
                                "--no-index",
                                "--find-links",
                                str(wheels_dir),
                                "--no-deps",
                                *[str(w) for w in whl_files],
                            ],
                            capture_output=True,
                        )
                        if res_uv.returncode == 0:
                            installed = True

            if not installed:
                # Pure-Python PEP-427 offline wheel unpack fallback (owner-private 0o700 + atomic publish)
                py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
                env_cache = os.environ.get("TORAD_TPU_WHEEL_CACHE_DIR", "").strip()
                base_dir = (
                    Path(env_cache).expanduser()
                    if env_cache
                    else (Path.home() / ".cache" / "torad-tpu" / "runtime-wheels")
                )
                base_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                if hasattr(os, "getuid"):
                    st = base_dir.stat()
                    if st.st_uid != os.getuid():
                        raise PermissionError(
                            f"Refusing wheel cache directory owned by uid {st.st_uid} (expected {os.getuid()}): {base_dir}"
                        )
                    os.chmod(base_dir, 0o700)

                bundle_hasher = hashlib.sha256()
                for whl in whl_files:
                    bundle_hasher.update(whl.name.encode("utf-8") + b"\0")
                    bundle_hasher.update(hashlib.sha256(whl.read_bytes()).digest())
                bundle_sha = bundle_hasher.hexdigest()[:16]
                target_dir = base_dir / f"{py_tag}-{bundle_sha}"
                complete_marker = target_dir / ".complete"

                if not complete_marker.is_file():
                    stage_dir = Path(
                        tempfile.mkdtemp(prefix=f".stage-{py_tag}-", dir=str(base_dir))
                    )
                    try:
                        if hasattr(os, "chmod"):
                            os.chmod(stage_dir, 0o700)
                        for whl in whl_files:
                            with zipfile.ZipFile(whl, "r") as zf:
                                zf.extractall(stage_dir)
                        (stage_dir / ".complete").write_text(bundle_sha + "\n", encoding="utf-8")
                        try:
                            os.replace(stage_dir, target_dir)
                        except OSError:
                            if not complete_marker.is_file():
                                raise
                    finally:
                        if stage_dir.exists():
                            shutil.rmtree(stage_dir, ignore_errors=True)

                target_str = str(target_dir)
                if target_str not in sys.path:
                    sys.path.insert(0, target_str)

            importlib.invalidate_caches()

        import PIL.Image  # noqa: F401
        import PIL.ImageOps  # noqa: F401
        import pypdfium2  # noqa: F401

        _DEPS_READY = True


@dataclass(frozen=True)
class PreprocessedImage:
    """Normalized & `-1.0f` pre-norm padded `(H_pad, W_pad, 3)` image ready for `inkling2v`."""

    canvas: np.ndarray  # (H_pad, W_pad, 3) float32
    p_y: int
    p_x: int
    n_patches: int
    n_vis: int
    sha256_hex: str


@dataclass(frozen=True)
class EncodedVisionPart:
    """Encoded vision tokens & `(n_vis, 4608)` `bfloat16` embeddings for one image."""

    sha256_hex: str
    n_vis: int
    token_ids: tuple[int, ...]
    embeddings: np.ndarray  # (n_vis, 4608) ml_dtypes.bfloat16


def _canonical_sha256_digest(image_sha256: bytes | str) -> bytes:
    if isinstance(image_sha256, bytes):
        if len(image_sha256) == 32:
            return image_sha256
        if len(image_sha256) == 64:
            try:
                return bytes.fromhex(image_sha256.decode("ascii"))
            except ValueError:
                pass
        return hashlib.sha256(image_sha256).digest()
    s = image_sha256.strip()
    if len(s) == 64:
        try:
            return bytes.fromhex(s)
        except ValueError:
            pass
    return hashlib.sha256(s.encode("utf-8")).digest()


def allocate_image_token_span(image_sha256: bytes | str, n_vis: int) -> list[int]:
    """Return 256-bit collision-free deterministic negative `int32` IDs in `[-2^31, -1024]`.

    Each visual position `k in 0..n_vis-1` derives its own negative `int32` token via
    `BLAKE2b(sha256_bytes + k.to_bytes(4, 'little'))`, embedding full 256-bit image identity
    across the visual token sequence so `V3PagePrefixCache` never suffers 31-bit base collisions.
    """
    count = int(n_vis)
    if count < 0:
        raise ValueError(f"n_vis must be >= 0, got {n_vis}")
    if count == 0:
        return []
    total_range = MAX_VISION_NEG_ID - MIN_VISION_NEG_ID + 1
    if count > total_range:
        raise ValueError(f"n_vis={count} exceeds negative vision token address space")

    digest = _canonical_sha256_digest(image_sha256)
    out: list[int] = []
    for k in range(count):
        mixed = hashlib.blake2b(
            digest + k.to_bytes(4, "little"),
            key=b"inkling2v-tok-v2",
            digest_size=16,
        ).digest()
        val = MIN_VISION_NEG_ID + (int.from_bytes(mixed, "little") % total_range)
        out.append(val)
    return out


def _align_up(val: int, factor: int) -> int:
    return ((val + factor - 1) // factor) * factor


def _round_half_away_from_zero(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0.0 else int(math.ceil(x - 0.5))


def calc_size_preserved_ratio(
    width: int,
    height: int,
    *,
    align_size: int = DEFAULT_IMAGE_ALIGN,
    min_pixels: int = DEFAULT_IMAGE_MIN_PIXELS,
    max_pixels: int = DEFAULT_IMAGE_MAX_PIXELS,
) -> tuple[int, int]:
    """Port of `img_tool::calc_size_preserved_ratio` with strict aligned-canvas `max_pixels` bound."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {(width, height)}")

    w_bar = max(align_size, _round_half_away_from_zero(width / float(align_size)) * align_size)
    h_bar = max(align_size, _round_half_away_from_zero(height / float(align_size)) * align_size)

    if max_pixels > 0 and h_bar * w_bar > max_pixels:
        beta = math.sqrt((float(height) * float(width)) / float(max_pixels))
        h_bar = max(align_size, int(math.floor((height / beta) / float(align_size))) * align_size)
        w_bar = max(align_size, int(math.floor((width / beta) / float(align_size))) * align_size)
    elif min_pixels > 0 and h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / (float(height) * float(width)))
        h_bar = int(math.ceil((height * beta) / float(align_size))) * align_size
        w_bar = int(math.ceil((width * beta) / float(align_size))) * align_size

    if max_pixels > 0 and h_bar * w_bar > max_pixels:
        if w_bar <= h_bar:
            max_h = max(align_size, (max_pixels // w_bar // align_size) * align_size)
            h_bar = min(h_bar, max_h)
        else:
            max_w = max(align_size, (max_pixels // h_bar // align_size) * align_size)
            w_bar = min(w_bar, max_w)

    return w_bar, h_bar


def preprocess_inkling2v_image(
    image_bytes: bytes,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    spatial_merge_size: int = DEFAULT_SPATIAL_MERGE_SIZE,
    image_max_pixels: int = DEFAULT_IMAGE_MAX_PIXELS,
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> PreprocessedImage:
    """Decode, EXIF-transpose, conditionally bicubic-downscale, `-1.0f` pad, and normalize an image."""
    ensure_multimodal_runtime_deps()
    from PIL import Image, ImageOps

    sha256_hex = hashlib.sha256(image_bytes).hexdigest()
    with Image.open(io.BytesIO(image_bytes)) as raw_im:
        if getattr(raw_im, "is_animated", False):
            raw_im.seek(0)
        im = ImageOps.exif_transpose(raw_im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        else:
            im = im.copy()

    width, height = im.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Decoded image has invalid size {(width, height)}")

    align = patch_size * spatial_merge_size
    too_large = (
        image_max_pixels > 0
        and (_align_up(width, align) * _align_up(height, align)) > image_max_pixels
    )
    if too_large:
        new_w, new_h = calc_size_preserved_ratio(
            width,
            height,
            align_size=align,
            min_pixels=align * align,
            max_pixels=image_max_pixels,
        )
        im = im.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)
        width, height = im.size

    w_pad = _align_up(width, align)
    h_pad = _align_up(height, align)

    arr_u8 = np.asarray(im, dtype=np.uint8)
    canvas = np.full((h_pad, w_pad, 3), np.float32(-1.0), dtype=np.float32)
    canvas[:height, :width, :] = arr_u8

    mean_255 = np.array([m * 255.0 for m in image_mean], dtype=np.float32)
    std_255 = np.array([s * 255.0 for s in image_std], dtype=np.float32)
    canvas -= mean_255
    canvas /= std_255

    p_y = h_pad // patch_size
    p_x = w_pad // patch_size
    n_patches = p_y * p_x
    n_vis = (p_y // spatial_merge_size) * (p_x // spatial_merge_size)
    return PreprocessedImage(
        canvas=canvas,
        p_y=p_y,
        p_x=p_x,
        n_patches=n_patches,
        n_vis=n_vis,
        sha256_hex=sha256_hex,
    )


def _interpolate_position_embeddings_2d_np(pos_grid_hwc: np.ndarray, p_y: int, p_x: int) -> np.ndarray:
    """Fast vectorized host float32 half-pixel bilinear resize `(H0, W0, D) -> (p_y * p_x, D)`."""
    h0, w0, dim = pos_grid_hwc.shape
    if p_y == h0 and p_x == w0:
        return np.ascontiguousarray(pos_grid_hwc.reshape(p_y * p_x, dim), dtype=np.float32)

    sy = np.float32(p_y) / np.float32(h0)
    sx = np.float32(p_x) / np.float32(w0)
    iy = np.arange(p_y, dtype=np.float32)
    ix = np.arange(p_x, dtype=np.float32)
    ys = (iy + np.float32(0.5)) / sy - np.float32(0.5)
    xs = (ix + np.float32(0.5)) / sx - np.float32(0.5)

    y0_raw = np.floor(ys).astype(np.int32)
    x0_raw = np.floor(xs).astype(np.int32)
    y0 = np.clip(y0_raw, 0, h0 - 1)
    y1 = np.clip(y0_raw + 1, 0, h0 - 1)
    x0 = np.clip(x0_raw, 0, w0 - 1)
    x1 = np.clip(x0_raw + 1, 0, w0 - 1)

    dy = np.clip(ys - y0.astype(np.float32), np.float32(0.0), np.float32(1.0))[:, None, None]
    dx = np.clip(xs - x0.astype(np.float32), np.float32(0.0), np.float32(1.0))[None, :, None]

    v00 = pos_grid_hwc[y0[:, None], x0[None, :]]
    v01 = pos_grid_hwc[y0[:, None], x1[None, :]]
    v10 = pos_grid_hwc[y1[:, None], x0[None, :]]
    v11 = pos_grid_hwc[y1[:, None], x1[None, :]]

    top = v00 * (np.float32(1.0) - dx) + v01 * dx
    bot = v10 * (np.float32(1.0) - dx) + v11 * dx
    out = top * (np.float32(1.0) - dy) + bot * dy
    return np.ascontiguousarray(out.reshape(p_y * p_x, dim), dtype=np.float32)


def interpolate_position_embeddings_2d(
    pos_embd_weight: Any,
    p_y: int,
    p_x: int,
) -> np.ndarray:
    """Half-pixel center bilinear interpolation of `(H0*W0, D)` or `(H0, W0, D)` `position_embd`."""
    arr = np.asarray(pos_embd_weight, dtype=np.float32)
    if arr.ndim == 2:
        n_pos, dim = arr.shape
        side = int(round(math.sqrt(n_pos)))
        if side * side != n_pos:
            raise ValueError(f"Expected square position grid, got shape {arr.shape}")
        grid = arr.reshape(side, side, dim)
    elif arr.ndim == 3:
        grid = arr
    else:
        raise ValueError(f"Expected 2D or 3D position embedding array, got shape {arr.shape}")
    return _interpolate_position_embeddings_2d_np(grid, int(p_y), int(p_x))


def apply_2d_axial_rope(
    x: jax.Array,
    pos_w: jax.Array,
    pos_h: jax.Array,
    rope_theta: float = 10000.0,
) -> jax.Array:
    """Apply 1-indexed `GGML_ROPE_TYPE_NORMAL` (adjacent even/odd pairs) 2D axial RoPE.

    `x`: `(seq_len, n_heads, d_head)` float32
    `pos_w`, `pos_h`: `(seq_len,)` int32 (`0` at CLS index 0, `1..P_x` / `1..P_y` at patches)
    Dims `[0 : d_head//2)` rotate adjacent pairs `(2i, 2i+1)` by `pos_w * theta^(-2i / (d_head//2))`.
    Dims `[d_head//2 : d_head)` rotate adjacent pairs `(2i, 2i+1)` by `pos_h * theta^(-2i / (d_head//2))`.
    """
    x32 = jnp.asarray(x, dtype=jnp.float32)
    pw = jnp.asarray(pos_w, dtype=jnp.float32)
    ph = jnp.asarray(pos_h, dtype=jnp.float32)

    d_head = x32.shape[-1]
    half_d = d_head // 2
    n_pairs = half_d // 2

    pair_idx = jnp.arange(n_pairs, dtype=jnp.float32)
    inv_freq = jnp.power(jnp.float32(rope_theta), (-2.0 * pair_idx) / jnp.float32(half_d))

    ang_w = pw[:, None, None] * inv_freq[None, None, :]  # (L, 1, n_pairs)
    cos_w = jnp.cos(ang_w)
    sin_w = jnp.sin(ang_w)

    ang_h = ph[:, None, None] * inv_freq[None, None, :]  # (L, 1, n_pairs)
    cos_h = jnp.cos(ang_h)
    sin_h = jnp.sin(ang_h)

    xw = x32[:, :, :half_d]
    xh = x32[:, :, half_d:]

    xw0 = xw[:, :, 0::2]
    xw1 = xw[:, :, 1::2]
    yw = jnp.stack([xw0 * cos_w - xw1 * sin_w, xw0 * sin_w + xw1 * cos_w], axis=-1).reshape(xw.shape)

    xh0 = xh[:, :, 0::2]
    xh1 = xh[:, :, 1::2]
    yh = jnp.stack([xh0 * cos_h - xh1 * sin_h, xh0 * sin_h + xh1 * cos_h], axis=-1).reshape(xh.shape)

    return jnp.concatenate([yw, yh], axis=-1)


def spatial_merge_2x2(patch_tokens: jax.Array, p_y: int, p_x: int, merge_size: int = 2) -> jax.Array:
    """Merge `(p_y * p_x, D)` into `((p_y//m)*(p_x//m), m*m*D)` in `(y_sub, x_sub)` order."""
    d_model = patch_tokens.shape[-1]
    out_y = p_y // merge_size
    out_x = p_x // merge_size
    return (
        patch_tokens.reshape(out_y, merge_size, out_x, merge_size, d_model)
        .transpose(0, 2, 1, 3, 4)
        .reshape(out_y * out_x, merge_size * merge_size * d_model)
    )


def _layer_norm_f32(x: jax.Array, weight: jax.Array, bias: jax.Array, eps: float) -> jax.Array:
    x32 = x.astype(jnp.float32)
    mean = jnp.mean(x32, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x32 - mean), axis=-1, keepdims=True)
    normed = (x32 - mean) * jax.lax.rsqrt(var + jnp.float32(eps))
    return normed * weight.astype(jnp.float32) + bias.astype(jnp.float32)


def _matmul_f32(a: jax.Array, b_out_in: jax.Array) -> jax.Array:
    return jnp.dot(
        a.astype(jnp.float32),
        b_out_in.astype(jnp.float32).T,
        precision=jax.lax.Precision.HIGHEST,
    )


def _build_inkling2v_bucket_fn(
    patch_bucket: int,
    *,
    embed_dim: int,
    num_heads: int,
    spatial_merge_size: int,
    layer_norm_eps: float,
    rope_theta: float,
) -> Callable[..., jax.Array]:
    """Compile ONE aspect-ratio-invariant JAX executable for `n_patches <= patch_bucket`."""
    seq_bucket = patch_bucket + 1
    merge_area = spatial_merge_size * spatial_merge_size
    vis_bucket = patch_bucket // merge_area
    d_head = embed_dim // num_heads
    attn_scale = jnp.float32(1.0 / math.sqrt(float(d_head)))

    @jax.jit
    def _forward_bucket(
        w_dev: tuple[jax.Array, ...],
        patches_padded: jax.Array,   # (patch_bucket, 3 * patch_size * patch_size) f32
        pos_embd_padded: jax.Array,  # (patch_bucket, embed_dim) f32
        pos_w: jax.Array,            # (seq_bucket,) i32
        pos_h: jax.Array,            # (seq_bucket,) i32
        valid_len: jax.Array,        # scalar i32 == 1 + n_patches
        merge_idx: jax.Array,        # (vis_bucket, merge_area) i32
    ) -> jax.Array:
        (
            class_embd,
            class_position_embd,
            patch_embd_weight,
            pre_ln_weight,
            pre_ln_bias,
            mm_1_weight,
            mm_2_weight,
            *layer_params_list,
        ) = w_dev
        layer_params = tuple(layer_params_list)
        patch_w_flat = patch_embd_weight.astype(jnp.float32).reshape(embed_dim, -1)
        patch_toks = _matmul_f32(patches_padded, patch_w_flat) + pos_embd_padded.astype(jnp.float32)
        cls_tok = (class_embd.astype(jnp.float32) + class_position_embd.astype(jnp.float32))[None, :]
        x = jnp.concatenate([cls_tok, patch_toks], axis=0)  # (seq_bucket, embed_dim)
        x = _layer_norm_f32(x, pre_ln_weight, pre_ln_bias, layer_norm_eps)

        valid_mask = jnp.arange(seq_bucket, dtype=jnp.int32) < valid_len  # (seq_bucket,)
        key_bias = jnp.where(valid_mask[None, None, :], jnp.float32(0.0), jnp.float32(-1e30))

        def _vit_block(carry: jax.Array, lp: tuple[jax.Array, ...]) -> tuple[jax.Array, None]:
            (
                ln1_w,
                ln1_b,
                aq_w,
                aq_b,
                ak_w,
                ak_b,
                av_w,
                av_b,
                ao_w,
                ao_b,
                ls1_w,
                ln2_w,
                ln2_b,
                fu_w,
                fu_b,
                fd_w,
                fd_b,
                ls2_w,
            ) = lp

            u = _layer_norm_f32(carry, ln1_w, ln1_b, layer_norm_eps)
            q = _matmul_f32(u, aq_w) + aq_b.astype(jnp.float32)
            k = _matmul_f32(u, ak_w) + ak_b.astype(jnp.float32)
            v = _matmul_f32(u, av_w) + av_b.astype(jnp.float32)

            n_loc_heads = q.shape[-1] // d_head
            q = q.reshape(seq_bucket, n_loc_heads, d_head)
            k = k.reshape(seq_bucket, n_loc_heads, d_head)
            v = v.reshape(seq_bucket, n_loc_heads, d_head)

            q = apply_2d_axial_rope(q, pos_w, pos_h, rope_theta=rope_theta)
            k = apply_2d_axial_rope(k, pos_w, pos_h, rope_theta=rope_theta)

            qh = jnp.transpose(q, (1, 0, 2))  # (H_loc, L, D)
            kh = jnp.transpose(k, (1, 2, 0))  # (H_loc, D, L)
            vh = jnp.transpose(v, (1, 0, 2))  # (H_loc, L, D)

            scores = (
                jnp.matmul(qh, kh, precision=jax.lax.Precision.HIGHEST) * attn_scale
                + key_bias
            )
            probs = jax.nn.softmax(scores, axis=-1)
            ctx = jnp.matmul(probs, vh, precision=jax.lax.Precision.HIGHEST)
            ctx_flat = jnp.transpose(ctx, (1, 0, 2)).reshape(seq_bucket, n_loc_heads * d_head)

            attn_out = _matmul_f32(ctx_flat, ao_w) + ao_b.astype(jnp.float32)
            h1 = carry + attn_out * ls1_w.astype(jnp.float32)

            m_in = _layer_norm_f32(h1, ln2_w, ln2_b, layer_norm_eps)
            m_up = _matmul_f32(m_in, fu_w) + fu_b.astype(jnp.float32)
            m_act = jax.nn.gelu(m_up, approximate=False)
            m_dn = _matmul_f32(m_act, fd_w) + fd_b.astype(jnp.float32)
            h2 = h1 + m_dn * ls2_w.astype(jnp.float32)
            return h2, None

        x_out, _ = jax.lax.scan(_vit_block, x, layer_params)

        # Drop CLS token at index 0 (no post_ln!) and merge 2x2 patches in (y_sub, x_sub) order
        patch_tokens = x_out[1:, :]  # (patch_bucket, embed_dim)
        merged = patch_tokens[merge_idx].reshape(vis_bucket, merge_area * embed_dim)

        proj_h = jax.nn.gelu(_matmul_f32(merged, mm_1_weight), approximate=False)
        proj_out = _matmul_f32(proj_h, mm_2_weight)
        return proj_out.astype(jnp.bfloat16)

    return _forward_bucket


def _extract_device_weight_tuple(w: Inkling2vWeights) -> tuple[jax.Array, ...]:
    """Extract only pure device JAX arrays for JIT execution (keeps host `position_embd_np` off JIT)."""
    return (
        w.class_embd,
        w.class_position_embd,
        w.patch_embd_weight,
        w.pre_ln_weight,
        w.pre_ln_bias,
        w.mm_1_weight,
        w.mm_2_weight,
        w.ln1_weight,
        w.ln1_bias,
        w.attn_q_weight,
        w.attn_q_bias,
        w.attn_k_weight,
        w.attn_k_bias,
        w.attn_v_weight,
        w.attn_v_bias,
        w.attn_out_weight,
        w.attn_out_bias,
        w.ls1_weight,
        w.ln2_weight,
        w.ln2_bias,
        w.ffn_up_weight,
        w.ffn_up_bias,
        w.ffn_down_weight,
        w.ffn_down_bias,
        w.ls2_weight,
    )


def _register_weights_pytree_once() -> None:
    try:
        jax.tree_util.register_dataclass(
            Inkling2vWeights,
            data_fields=[
                "class_embd",
                "class_position_embd",
                "patch_embd_weight",
                "position_embd_weight",
                "position_embd_np",
                "pre_ln_weight",
                "pre_ln_bias",
                "mm_1_weight",
                "mm_2_weight",
                "ln1_weight",
                "ln1_bias",
                "attn_q_weight",
                "attn_q_bias",
                "attn_k_weight",
                "attn_k_bias",
                "attn_v_weight",
                "attn_v_bias",
                "attn_out_weight",
                "attn_out_bias",
                "ls1_weight",
                "ln2_weight",
                "ln2_bias",
                "ffn_up_weight",
                "ffn_up_bias",
                "ffn_down_weight",
                "ffn_down_bias",
                "ls2_weight",
            ],
            meta_fields=[
                "patch_size",
                "image_size",
                "spatial_merge_size",
                "embed_dim",
                "ffn_dim",
                "num_heads",
                "num_layers",
                "projection_dim",
                "layer_norm_eps",
                "rope_theta",
                "image_mean",
                "image_std",
                "image_max_pixels",
                "bytes_per_chip",
            ],
        )
    except ValueError:
        pass


_register_weights_pytree_once()


class Inkling2vEncoder:
    """Thread-safe bucketed JAX/TPU `inkling2v` encoder with host `bfloat16` LRU caching."""

    def __init__(
        self,
        weights: Inkling2vWeights,
        *,
        mesh: Optional[Any] = None,
        max_cache_entries: int = 256,
    ) -> None:
        self.weights = weights
        self._device_weights = _extract_device_weight_tuple(weights)
        self.mesh = mesh
        self.max_cache_entries = max(0, int(max_cache_entries))
        self._cache: OrderedDict[str, EncodedVisionPart] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._dispatch_lock = threading.Lock()
        self._bucket_fns: dict[int, Callable[..., jax.Array]] = {}
        self._known_buckets: list[int] = list(DEFAULT_PATCH_BUCKETS)
        self._rep_sharding = NamedSharding(mesh, P()) if mesh is not None else None

    def _put_replicated(self, arr_np: np.ndarray) -> jax.Array:
        if self._rep_sharding is not None:
            return jax.device_put(arr_np, self._rep_sharding)
        return jnp.asarray(arr_np)

    def _get_or_create_bucket_fn(self, patch_bucket: int) -> Callable[..., jax.Array]:
        merge_area = self.weights.spatial_merge_size * self.weights.spatial_merge_size
        aligned_bucket = _align_up(int(patch_bucket), merge_area)
        fn = self._bucket_fns.get(aligned_bucket)
        if fn is None:
            fn = _build_inkling2v_bucket_fn(
                aligned_bucket,
                embed_dim=self.weights.embed_dim,
                num_heads=self.weights.num_heads,
                spatial_merge_size=self.weights.spatial_merge_size,
                layer_norm_eps=self.weights.layer_norm_eps,
                rope_theta=self.weights.rope_theta,
            )
            self._bucket_fns[aligned_bucket] = fn
        return fn

    def _select_patch_bucket(self, n_patches: int) -> int:
        merge_area = self.weights.spatial_merge_size * self.weights.spatial_merge_size
        for b in self._known_buckets:
            if b >= n_patches and b % merge_area == 0:
                return b
        return _align_up(n_patches, merge_area)

    def _build_host_inputs(
        self,
        canvas: np.ndarray,
        p_y: int,
        p_x: int,
        patch_bucket: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ps = self.weights.patch_size
        m = self.weights.spatial_merge_size
        m_area = m * m
        n_patches = p_y * p_x
        vis_bucket = patch_bucket // m_area
        patch_vec_dim = 3 * ps * ps

        # OIHW-compatible patchify: (p_y, ps, p_x, ps, 3) -> (p_y, p_x, 3, ps, ps) -> (n_patches, 3*ps*ps)
        patches_valid = (
            canvas.reshape(p_y, ps, p_x, ps, 3)
            .transpose(0, 2, 4, 1, 3)
            .reshape(n_patches, patch_vec_dim)
        )
        patches_padded = np.zeros((patch_bucket, patch_vec_dim), dtype=np.float32)
        patches_padded[:n_patches] = patches_valid

        pos_valid = _interpolate_position_embeddings_2d_np(self.weights.position_embd_np, p_y, p_x)
        pos_padded = np.zeros((patch_bucket, self.weights.embed_dim), dtype=np.float32)
        pos_padded[:n_patches] = pos_valid

        pos_w = np.zeros((patch_bucket + 1,), dtype=np.int32)
        pos_h = np.zeros((patch_bucket + 1,), dtype=np.int32)
        xs = np.tile(np.arange(1, p_x + 1, dtype=np.int32), p_y)
        ys = np.repeat(np.arange(1, p_y + 1, dtype=np.int32), p_x)
        pos_w[1 : 1 + n_patches] = xs
        pos_h[1 : 1 + n_patches] = ys

        out_y = p_y // m
        out_x = p_x // m
        n_vis = out_y * out_x
        ty = np.repeat(np.arange(out_y, dtype=np.int32), out_x)
        tx = np.tile(np.arange(out_x, dtype=np.int32), out_y)
        sub_offsets = [
            (2 * ty + sub_y) * p_x + (2 * tx + sub_x)
            for sub_y in range(m)
            for sub_x in range(m)
        ]
        merge_valid = np.stack(sub_offsets, axis=-1)  # (n_vis, m*m)
        merge_idx = np.zeros((vis_bucket, m_area), dtype=np.int32)
        merge_idx[:n_vis] = merge_valid

        valid_len = np.int32(1 + n_patches)
        return patches_padded, pos_padded, pos_w, pos_h, valid_len, merge_idx

    def warmup_buckets(self, patch_buckets: Sequence[int] = (256, 1024, 4096)) -> None:
        """Pre-compile static ViT + projector buckets ahead of live serving."""
        m = self.weights.spatial_merge_size
        m_area = m * m
        ps = self.weights.patch_size
        patch_vec_dim = 3 * ps * ps

        merged_set = sorted(
            {_align_up(int(b), m_area) for b in patch_buckets if int(b) > 0}
            | set(self._known_buckets)
        )
        self._known_buckets = merged_set

        with self._dispatch_lock:
            for b in patch_buckets:
                b_aligned = _align_up(int(b), m_area)
                fn = self._get_or_create_bucket_fn(b_aligned)
                dummy_patches = self._put_replicated(np.zeros((b_aligned, patch_vec_dim), dtype=np.float32))
                dummy_pos = self._put_replicated(np.zeros((b_aligned, self.weights.embed_dim), dtype=np.float32))
                dummy_pw = self._put_replicated(np.zeros((b_aligned + 1,), dtype=np.int32))
                dummy_ph = self._put_replicated(np.zeros((b_aligned + 1,), dtype=np.int32))
                dummy_vlen = self._put_replicated(np.int32(1 + m_area))
                dummy_midx = self._put_replicated(np.zeros((b_aligned // m_area, m_area), dtype=np.int32))
                out = fn(
                    self._device_weights,
                    dummy_patches,
                    dummy_pos,
                    dummy_pw,
                    dummy_ph,
                    dummy_vlen,
                    dummy_midx,
                )
                out.block_until_ready()

    def encode_preprocessed(
        self,
        prep: PreprocessedImage,
        *,
        use_bucket: bool = True,
    ) -> EncodedVisionPart:
        """Run the JAX/TPU `inkling2v` ViT + projector on a `PreprocessedImage`."""
        patch_bucket = self._select_patch_bucket(prep.n_patches) if use_bucket else prep.n_patches
        patches_pad, pos_pad, pos_w, pos_h, valid_len, merge_idx = self._build_host_inputs(
            prep.canvas,
            prep.p_y,
            prep.p_x,
            patch_bucket,
        )

        with self._dispatch_lock:
            fn = self._get_or_create_bucket_fn(patch_bucket)
            dev_out = fn(
                self._device_weights,
                self._put_replicated(patches_pad),
                self._put_replicated(pos_pad),
                self._put_replicated(pos_w),
                self._put_replicated(pos_h),
                self._put_replicated(valid_len),
                self._put_replicated(merge_idx),
            )
            host_bf16 = np.asarray(jax.device_get(dev_out), dtype=ml_dtypes.bfloat16)

        emb = np.ascontiguousarray(host_bf16[: prep.n_vis], dtype=ml_dtypes.bfloat16)
        emb.flags.writeable = False
        tok_ids = tuple(allocate_image_token_span(prep.sha256_hex, prep.n_vis))
        return EncodedVisionPart(
            sha256_hex=prep.sha256_hex,
            n_vis=prep.n_vis,
            token_ids=tok_ids,
            embeddings=emb,
        )

    def encode_image_bytes(self, image_bytes: bytes) -> EncodedVisionPart:
        """Decode, encode, and LRU-cache `(token_ids, bfloat16 embeddings)` for raw image bytes."""
        sha256_hex = hashlib.sha256(image_bytes).hexdigest()
        if self.max_cache_entries > 0:
            with self._cache_lock:
                cached = self._cache.get(sha256_hex)
                if cached is not None:
                    self._cache.move_to_end(sha256_hex)
                    return cached

        prep = preprocess_inkling2v_image(
            image_bytes,
            patch_size=self.weights.patch_size,
            spatial_merge_size=self.weights.spatial_merge_size,
            image_max_pixels=self.weights.image_max_pixels,
            image_mean=self.weights.image_mean,
            image_std=self.weights.image_std,
        )
        part = self.encode_preprocessed(prep, use_bucket=True)

        if self.max_cache_entries > 0:
            with self._cache_lock:
                existing = self._cache.get(sha256_hex)
                if existing is not None:
                    self._cache.move_to_end(sha256_hex)
                    return existing
                self._cache[sha256_hex] = part
                while len(self._cache) > self.max_cache_entries:
                    self._cache.popitem(last=False)
        return part


def extract_pdf_multimodal_parts(
    pdf_bytes: bytes,
    *,
    max_rendered_pages: int = 8,
    dpi: int = 150,
    max_text_chars_per_page: int = 16000,
) -> list[dict[str, Any]]:
    """Extract structured page text + rendered PNG page bitmaps from a PDF document."""
    if not isinstance(pdf_bytes, (bytes, bytearray, memoryview)):
        raise ValueError("pdf_bytes must be a bytes-like object")
    raw_pdf = bytes(pdf_bytes)
    if len(raw_pdf) < 16 or not raw_pdf.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF stream: missing %PDF- header")

    ensure_multimodal_runtime_deps()
    import pypdfium2 as pdfium

    parts: list[dict[str, Any]] = []
    with _PDFIUM_LOCK:
        doc = pdfium.PdfDocument(raw_pdf)
        try:
            total = len(doc)
            if total == 0:
                return parts
            render_cap = max(0, int(max_rendered_pages))
            scale = float(dpi) / 72.0

            for zero_idx in range(total):
                page_num = zero_idx + 1
                page = doc[zero_idx]
                try:
                    textpage = page.get_textpage()
                    try:
                        raw_text = textpage.get_text_bounded() or ""
                    finally:
                        if hasattr(textpage, "close"):
                            textpage.close()
                    clean_text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
                    if max_text_chars_per_page > 0 and len(clean_text) > max_text_chars_per_page:
                        clean_text = clean_text[:max_text_chars_per_page] + "\n...[truncated]"

                    if page_num <= render_cap:
                        header = f"[PDF Page {page_num}/{total}]"
                        body = f"{header}\n{clean_text}" if clean_text else header
                        parts.append({"type": "text", "text": body})

                        if hasattr(page, "get_size"):
                            raw_w_pt, raw_h_pt = page.get_size()
                        else:
                            raw_w_pt = page.get_width()
                            raw_h_pt = page.get_height()
                        page_w_pt = max(1e-3, abs(float(raw_w_pt)))
                        page_h_pt = max(1e-3, abs(float(raw_h_pt)))
                        max_scale_by_pixels = math.sqrt(
                            float(DEFAULT_IMAGE_MAX_PIXELS) / (page_w_pt * page_h_pt)
                        )
                        min_scale_1px = 1.0 / max(1.0, page_w_pt, page_h_pt)
                        eff_scale = max(min_scale_1px, min(scale, max_scale_by_pixels))

                        bitmap = page.render(scale=eff_scale)
                        try:
                            pil_img = bitmap.to_pil()
                            buf = io.BytesIO()
                            pil_img.save(buf, format="PNG")
                            png_bytes = buf.getvalue()
                        finally:
                            if hasattr(bitmap, "close"):
                                bitmap.close()
                        sha_hex = hashlib.sha256(png_bytes).hexdigest()
                        parts.append(
                            {
                                "type": "image_bytes",
                                "bytes": png_bytes,
                                "media_type": "image/png",
                                "sha256": sha_hex,
                            }
                        )
                    else:
                        note = f"[PDF Page {page_num}/{total} (text-only; rendered pages capped at {render_cap})]"
                        body = f"{note}\n{clean_text}" if clean_text else note
                        parts.append({"type": "text", "text": body})
                finally:
                    if hasattr(page, "close"):
                        page.close()
        finally:
            if hasattr(doc, "close"):
                doc.close()

    return parts


__all__ = [
    "DEFAULT_IMAGE_ALIGN",
    "DEFAULT_IMAGE_MAX_PIXELS",
    "DEFAULT_IMAGE_MIN_PIXELS",
    "DEFAULT_PATCH_BUCKETS",
    "DEFAULT_PATCH_SIZE",
    "DEFAULT_SPATIAL_MERGE_SIZE",
    "EncodedVisionPart",
    "Inkling2vEncoder",
    "Inkling2vWeights",
    "MAX_VISION_NEG_ID",
    "MIN_VISION_NEG_ID",
    "PreprocessedImage",
    "allocate_image_token_span",
    "apply_2d_axial_rope",
    "calc_size_preserved_ratio",
    "ensure_multimodal_runtime_deps",
    "extract_pdf_multimodal_parts",
    "interpolate_position_embeddings_2d",
    "preprocess_inkling2v_image",
    "spatial_merge_2x2",
]
