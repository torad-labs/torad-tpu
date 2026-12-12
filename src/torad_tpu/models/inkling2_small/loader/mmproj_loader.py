"""GGUF v2/v3 weight loader and R2/GCS/cache resolver for Inkling-2 Vision (`inkling2v` `mmproj`).

Loads all 422 `v.*` and `mm.*` tensors from `mmproj-Inkling-2-Small-abliterated-e4853745-F16.gguf`
(`658,222,528` B, SHA-256 `06e2b478ca029ab3...`), preserving exact GGUF `ne[0]`-innermost tensor
orientations (`shape_np = tuple(reversed(ne))`) and placing weights onto a TP=4 TPU mesh (~158 MiB/chip)
or CPU/single-device JAX when `mesh is None`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct
import threading
import urllib.request
from urllib.parse import urlparse
from typing import Any, Optional

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from torad_tpu.models.inkling2_small.loader.ggml_dequant import (
    GGMLType,
    dequantize_tensor,
    ggml_tensor_nbytes,
)
from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import (
    DEFAULT_USER_AGENT,
    _extra_auth_headers,
    _is_remote_source,
    _normalize_remote_url,
)

ABLITERATED_MMPROJ_GGUF_URL: str = (
    "https://packs.torad.ai/packs/06e2b478ca029ab3aea9ed041032079401e168274c248d6eba39081c375ff031.gguf"
)
ABLITERATED_MMPROJ_SHA256: str = (
    "06e2b478ca029ab3aea9ed041032079401e168274c248d6eba39081c375ff031"
)
ABLITERATED_MMPROJ_SHA256_PREFIX: str = "06e2b478ca029ab3"

# Stock non-abliterated Inkling 2 Small F16 vision projector (422 v.*/mm.* tensors)
OFFICIAL_MMPROJ_GGUF_URL: str = (
    "https://huggingface.co/unsloth/Inkling-2-Small-GGUF/resolve/"
    "42593c63926d23380ea03d643ab2cde742427608/mmproj-F16.gguf"
)
OFFICIAL_MMPROJ_SHA256: str = (
    "f7f518e8ebe3b2c1fdd7109a22f9cda302cbe429c024ba5850647605438116dc"
)
OFFICIAL_MMPROJ_SHA256_PREFIX: str = "f7f518e8ebe3b2c1"


@dataclass(frozen=True)
class Inkling2vWeights:
    """Complete parameter pytree & hyperparameters for the 23-layer `inkling2v` ViT + projector."""

    # Stem & 2-layer bias-free projector
    class_embd: Any                # (embed_dim,) f32
    class_position_embd: Any       # (embed_dim,) f32
    patch_embd_weight: Any         # (embed_dim, 3, patch_size, patch_size) f16/f32 OIHW (no bias)
    position_embd_weight: Any      # (grid_h * grid_w, embed_dim) f32
    position_embd_np: np.ndarray   # host f32 copy (grid_h, grid_w, embed_dim) for fast bilinear resize
    pre_ln_weight: Any             # (embed_dim,) f32
    pre_ln_bias: Any               # (embed_dim,) f32
    mm_1_weight: Any               # (merged_dim, merged_dim) f16/f32 (out, in), no bias
    mm_2_weight: Any               # (projection_dim, merged_dim) f16/f32 (out, in), no bias

    # Stacked ViT blocks (num_layers, ...)
    ln1_weight: Any                # (num_layers, embed_dim) f32
    ln1_bias: Any                  # (num_layers, embed_dim) f32
    attn_q_weight: Any             # (num_layers, embed_dim, embed_dim) f16/f32 (L, out, in)
    attn_q_bias: Any               # (num_layers, embed_dim) f32
    attn_k_weight: Any             # (num_layers, embed_dim, embed_dim) f16/f32
    attn_k_bias: Any               # (num_layers, embed_dim) f32
    attn_v_weight: Any             # (num_layers, embed_dim, embed_dim) f16/f32
    attn_v_bias: Any               # (num_layers, embed_dim) f32
    attn_out_weight: Any           # (num_layers, embed_dim, embed_dim) f16/f32
    attn_out_bias: Any             # (num_layers, embed_dim) f32
    ls1_weight: Any                # (num_layers, embed_dim) f32
    ln2_weight: Any                # (num_layers, embed_dim) f32
    ln2_bias: Any                  # (num_layers, embed_dim) f32
    ffn_up_weight: Any             # (num_layers, ffn_dim, embed_dim) f16/f32 (L, out, in)
    ffn_up_bias: Any               # (num_layers, ffn_dim) f32
    ffn_down_weight: Any           # (num_layers, embed_dim, ffn_dim) f16/f32 (L, out, in)
    ffn_down_bias: Any             # (num_layers, embed_dim) f32
    ls2_weight: Any                # (num_layers, embed_dim) f32

    # Architecture hyperparameters
    patch_size: int = 20
    image_size: int = 640
    spatial_merge_size: int = 2
    embed_dim: int = 1024
    ffn_dim: int = 4096
    num_heads: int = 16
    num_layers: int = 23
    projection_dim: int = 4608
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_max_pixels: int = 6_553_600
    bytes_per_chip: int = 0


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _find_cached_mmproj_in_dir(
    directory: Path,
    sha_prefix: str,
    *,
    expected_sha256: Optional[str] = None,
) -> Optional[Path]:
    if not directory.is_dir():
        return None
    if expected_sha256:
        eff_expected = expected_sha256.strip().lower()
    elif sha_prefix == ABLITERATED_MMPROJ_SHA256_PREFIX:
        eff_expected = ABLITERATED_MMPROJ_SHA256.lower()
    elif sha_prefix == OFFICIAL_MMPROJ_SHA256_PREFIX:
        eff_expected = OFFICIAL_MMPROJ_SHA256.lower()
    else:
        eff_expected = None
    candidates: list[Path] = []
    exact = directory / f"mmproj-{sha_prefix}.gguf"
    if exact.is_file():
        candidates.append(exact)
    for cand in sorted(directory.glob("*.gguf")):
        if sha_prefix in cand.name and cand.is_file() and cand not in candidates:
            candidates.append(cand)

    for cand in candidates:
        try:
            if cand.stat().st_size <= 0:
                continue
            if eff_expected and _sha256_file(cand) != eff_expected:
                continue
            return cand.resolve()
        except OSError:
            continue
    return None


def _download_atomic_mmproj(
    url: str,
    dst: Path,
    *,
    expected_sha256: Optional[str] = None,
    expected_sha_prefix: Optional[str] = None,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    norm_url = _normalize_remote_url(url)
    host = urlparse(norm_url).hostname or ""
    part_path = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.part"

    hasher = hashlib.sha256()
    got_bytes = 0
    try:
        get_headers = {"User-Agent": DEFAULT_USER_AGENT}
        get_headers.update(_extra_auth_headers(host))
        req_get = urllib.request.Request(norm_url, headers=get_headers)
        with urllib.request.urlopen(req_get, timeout=180) as resp, part_path.open("wb") as f:
            cl_hdr = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None
            expected_len = int(cl_hdr) if (cl_hdr is not None and cl_hdr.strip().isdigit()) else None
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                hasher.update(chunk)
                got_bytes += len(chunk)
            if expected_len is not None and expected_len > 0 and got_bytes != expected_len:
                raise IOError(
                    f"Truncated mmproj download from {url}: got {got_bytes} B, expected {expected_len} B"
                )
            if got_bytes <= 0:
                raise IOError(f"Empty mmproj download from {url}")
            f.flush()
            os.fsync(f.fileno())

        got_hex = hasher.hexdigest()
        if expected_sha256 and got_hex != expected_sha256.strip().lower():
            raise ValueError(
                f"Downloaded mmproj SHA-256 mismatch: expected {expected_sha256!r}, got {got_hex!r}"
            )
        if expected_sha_prefix and not got_hex.startswith(expected_sha_prefix.strip().lower()):
            raise ValueError(
                f"Downloaded mmproj SHA-256 mismatch: expected prefix {expected_sha_prefix!r}, got {got_hex[:16]!r}"
            )
        part_path.replace(dst)
        return dst.resolve()
    except Exception:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def resolve_or_download_mmproj_gguf(
    mmproj_path_or_url: Optional[str] = None,
    *,
    cache_dir: Optional[Path] = None,
    expected_sha256: Optional[str] = None,
) -> Path:
    """Resolve a local `mmproj` GGUF path or atomically download & cache it."""
    raw_spec = (mmproj_path_or_url or "").strip()
    if not raw_spec:
        for env_key in ("TORAD_MMPROJ_PATH", "TORAD_TPU_MMPROJ_URL", "TORAD_MMPROJ_URL"):
            env_val = (os.environ.get(env_key) or "").strip()
            if env_val:
                raw_spec = env_val
                break

    eff_cache_dir = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else Path(
            os.environ.get(
                "TORAD_MMPROJ_CACHE_DIR",
                str(Path.home() / ".cache" / "torad-tpu" / "mmproj"),
            )
        ).expanduser()
    )

    if raw_spec and not _is_remote_source(raw_spec):
        p = Path(raw_spec).expanduser()
        if p.is_file():
            req_sha = expected_sha256
            if not req_sha:
                if ABLITERATED_MMPROJ_SHA256_PREFIX in p.name:
                    req_sha = ABLITERATED_MMPROJ_SHA256
                elif OFFICIAL_MMPROJ_SHA256_PREFIX in p.name:
                    req_sha = OFFICIAL_MMPROJ_SHA256
            if req_sha and _sha256_file(p) != req_sha.strip().lower():
                raise ValueError(
                    f"Local mmproj SHA-256 mismatch for {p}: expected {req_sha!r}"
                )
            return p.resolve()
        if p.is_dir():
            known_pins = (
                (ABLITERATED_MMPROJ_SHA256_PREFIX, ABLITERATED_MMPROJ_SHA256),
                (OFFICIAL_MMPROJ_SHA256_PREFIX, OFFICIAL_MMPROJ_SHA256),
            )
            for pin_prefix, pin_sha in known_pins:
                pinned_cands = [
                    c for c in sorted(p.glob("*.gguf"))
                    if pin_prefix in c.name and c.is_file()
                ]
                if pinned_cands:
                    found = _find_cached_mmproj_in_dir(
                        p,
                        pin_prefix,
                        expected_sha256=expected_sha256 or pin_sha,
                    )
                    if found is not None:
                        return found
                    raise ValueError(
                        f"Cached official mmproj in {p} failed full SHA-256 verification "
                        f"(expected {expected_sha256 or pin_sha!r})"
                    )
            any_gguf = sorted(c for c in p.glob("*mmproj*.gguf") if c.is_file() and c.stat().st_size > 0)
            if any_gguf:
                cand = any_gguf[0].resolve()
                if expected_sha256 and _sha256_file(cand) != expected_sha256.strip().lower():
                    raise ValueError(f"Cached mmproj SHA-256 mismatch for {cand}")
                return cand
        raise FileNotFoundError(f"mmproj GGUF not found at {raw_spec!r}")

    target_url = raw_spec or ABLITERATED_MMPROJ_GGUF_URL
    known_pin_prefix: Optional[str] = None
    known_pin_sha: Optional[str] = None
    if ABLITERATED_MMPROJ_SHA256 in target_url or ABLITERATED_MMPROJ_SHA256_PREFIX in target_url:
        known_pin_prefix = ABLITERATED_MMPROJ_SHA256_PREFIX
        known_pin_sha = expected_sha256 or ABLITERATED_MMPROJ_SHA256
    elif (
        target_url == OFFICIAL_MMPROJ_GGUF_URL
        or OFFICIAL_MMPROJ_SHA256 in target_url
        or OFFICIAL_MMPROJ_SHA256_PREFIX in target_url
    ):
        known_pin_prefix = OFFICIAL_MMPROJ_SHA256_PREFIX
        known_pin_sha = expected_sha256 or OFFICIAL_MMPROJ_SHA256

    if known_pin_prefix is not None:
        for probe_dir in (eff_cache_dir, Path.home() / "weights"):
            hit = _find_cached_mmproj_in_dir(
                probe_dir,
                known_pin_prefix,
                expected_sha256=known_pin_sha,
            )
            if hit is not None:
                return hit
        dst = eff_cache_dir / f"mmproj-{known_pin_prefix}.gguf"
        return _download_atomic_mmproj(
            target_url,
            dst,
            expected_sha256=known_pin_sha,
            expected_sha_prefix=known_pin_prefix,
        )

    parsed_path = Path(urlparse(target_url).path)
    stem = parsed_path.stem or "mmproj"
    url_tag = hashlib.sha256(target_url.encode("utf-8")).hexdigest()[:12]
    dst = eff_cache_dir / f"{stem}-{url_tag}.gguf"
    if dst.is_file() and dst.stat().st_size > 0:
        if expected_sha256 is None or _sha256_file(dst) == expected_sha256.strip().lower():
            return dst.resolve()
    return _download_atomic_mmproj(
        target_url,
        dst,
        expected_sha256=expected_sha256,
        expected_sha_prefix=None,
    )


def _parse_local_gguf(gguf_file: Path) -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], int, int, int]], int]:
    """Parse GGUF v2/v3 header & tensor table from a local file."""
    with gguf_file.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {gguf_file}")
        hdr = f.read(20)
        if len(hdr) < 20:
            raise ValueError(f"Truncated GGUF header in {gguf_file}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", hdr)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {gguf_file} (expected 2 or 3)")

        def _rd_exact(n: int) -> bytes:
            b = f.read(n)
            if len(b) != n:
                raise EOFError(f"Unexpected EOF reading {n} B from {gguf_file}")
            return b

        def _rd_str() -> str:
            slen = struct.unpack("<Q", _rd_exact(8))[0]
            return _rd_exact(slen).decode("utf-8", errors="replace")

        def _rd_val(vt: int) -> Any:
            if vt == 0:
                return struct.unpack("<B", _rd_exact(1))[0]
            if vt == 1:
                return struct.unpack("<b", _rd_exact(1))[0]
            if vt == 2:
                return struct.unpack("<H", _rd_exact(2))[0]
            if vt == 3:
                return struct.unpack("<h", _rd_exact(2))[0]
            if vt == 4:
                return struct.unpack("<I", _rd_exact(4))[0]
            if vt == 5:
                return struct.unpack("<i", _rd_exact(4))[0]
            if vt == 6:
                return struct.unpack("<f", _rd_exact(4))[0]
            if vt == 7:
                return bool(_rd_exact(1)[0])
            if vt == 8:
                return _rd_str()
            if vt == 9:
                elem_t, cnt = struct.unpack("<IQ", _rd_exact(12))
                if cnt > 4096 and elem_t == 8:
                    for _ in range(cnt):
                        _rd_str()
                    return None
                return [_rd_val(elem_t) for _ in range(cnt)]
            if vt == 10:
                return struct.unpack("<Q", _rd_exact(8))[0]
            if vt == 11:
                return struct.unpack("<q", _rd_exact(8))[0]
            if vt == 12:
                return struct.unpack("<d", _rd_exact(8))[0]
            raise ValueError(f"Unsupported GGUF metadata value type {vt}")

        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _rd_str()
            vt = struct.unpack("<I", _rd_exact(4))[0]
            val = _rd_val(vt)
            if val is not None:
                metadata[key] = val

        raw_entries: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            tname = _rd_str()
            ndim = struct.unpack("<I", _rd_exact(4))[0]
            dims_gguf = tuple(int(d) for d in struct.unpack(f"<{ndim}Q", _rd_exact(8 * ndim)))
            ttype, rel_off = struct.unpack("<IQ", _rd_exact(12))
            raw_entries.append((tname, dims_gguf, int(ttype), int(rel_off)))

        align = int(metadata.get("general.alignment", 32))
        cur_pos = f.tell()
        data_start = ((cur_pos + align - 1) // align) * align

    tensors: dict[str, tuple[tuple[int, ...], int, int, int]] = {}
    for tname, dims_gguf, ttype, rel_off in raw_entries:
        shape_np = tuple(reversed(dims_gguf))
        nbytes = ggml_tensor_nbytes(ttype, shape_np)
        tensors[tname] = (shape_np, ttype, data_start + rel_off, nbytes)
    return metadata, tensors, data_start


def load_inkling2v_weights(
    gguf_path: str | Path,
    *,
    mesh: Optional[Any] = None,
) -> Inkling2vWeights:
    """Load and validate all `inkling2v` ViT + projector weights from a GGUF v2/v3 file."""
    src_str = str(gguf_path)
    local_path = (
        resolve_or_download_mmproj_gguf(src_str)
        if _is_remote_source(src_str)
        else Path(src_str).expanduser().resolve()
    )
    if not local_path.is_file():
        raise FileNotFoundError(f"mmproj GGUF file does not exist: {local_path}")

    md, tensor_table, _ = _parse_local_gguf(local_path)

    proj_type = md.get("clip.vision.projector_type")
    if proj_type is not None and str(proj_type) != "inkling2v":
        raise ValueError(f"Expected projector_type='inkling2v', got {proj_type!r}")

    patch_size = int(md.get("clip.vision.patch_size", 20))
    image_size = int(md.get("clip.vision.image_size", 640))
    spatial_merge_size = int(md.get("clip.vision.spatial_merge_size", 2))
    embed_dim = int(md.get("clip.vision.embedding_length", 1024))
    ffn_dim = int(md.get("clip.vision.feed_forward_length", 4096))
    num_heads = int(md.get("clip.vision.attention.head_count", 16))
    num_layers = int(md.get("clip.vision.block_count", 23))
    projection_dim = int(md.get("clip.vision.projection_dim", 4608))
    layer_norm_eps = float(md.get("clip.vision.attention.layer_norm_epsilon", 1e-5))
    rope_theta = float(md.get("clip.vision.rope.freq_base", 10000.0))

    raw_mean = md.get("clip.vision.image_mean", [0.5, 0.5, 0.5])
    raw_std = md.get("clip.vision.image_std", [0.5, 0.5, 0.5])
    image_mean = (float(raw_mean[0]), float(raw_mean[1]), float(raw_mean[2]))
    image_std = (float(raw_std[0]), float(raw_std[1]), float(raw_std[2]))
    eff_patch = patch_size * spatial_merge_size
    image_max_pixels = 4096 * eff_patch * eff_patch

    if image_size % patch_size != 0:
        raise ValueError(f"image_size={image_size} must be divisible by patch_size={patch_size}")
    if embed_dim % num_heads != 0 or (embed_dim // num_heads) % 4 != 0:
        raise ValueError(f"Invalid (embed_dim={embed_dim}, num_heads={num_heads}) for 2D RoPE")

    grid_side = image_size // patch_size
    n_pos_base = grid_side * grid_side
    merged_dim = embed_dim * spatial_merge_size * spatial_merge_size

    with local_path.open("rb") as fh:
        def _read_np(name: str, expected_shape: tuple[int, ...], *, keep_f16: bool = False) -> np.ndarray:
            if name not in tensor_table:
                raise KeyError(f"Missing required inkling2v tensor {name!r} in {local_path}")
            shape_np, ttype, abs_off, nbytes = tensor_table[name]
            if shape_np != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {name!r}: GGUF shape_np={shape_np}, expected {expected_shape}"
                )
            fh.seek(abs_off)
            raw = fh.read(nbytes)
            if len(raw) != nbytes:
                raise EOFError(f"Short read for {name!r}: got {len(raw)} B, expected {nbytes} B")
            if ttype == int(GGMLType.F16):
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape_np).copy()
                return arr if keep_f16 else arr.astype(np.float32)
            if ttype == int(GGMLType.F32):
                return np.frombuffer(raw, dtype=np.float32).reshape(shape_np).copy()
            return dequantize_tensor(raw, ttype, shape_np).astype(np.float32)

        class_embd_np = _read_np("v.class_embd", (embed_dim,))
        class_pos_np = _read_np("v.class_position_embd.weight", (embed_dim,))
        patch_w_np = _read_np("v.patch_embd.weight", (embed_dim, 3, patch_size, patch_size), keep_f16=True)
        pos_w_np = _read_np("v.position_embd.weight", (n_pos_base, embed_dim))
        pre_ln_w_np = _read_np("v.pre_ln.weight", (embed_dim,))
        pre_ln_b_np = _read_np("v.pre_ln.bias", (embed_dim,))
        mm1_w_np = _read_np("mm.1.weight", (merged_dim, merged_dim), keep_f16=True)
        mm2_w_np = _read_np("mm.2.weight", (projection_dim, merged_dim), keep_f16=True)

        ln1_w, ln1_b = [], []
        aq_w, aq_b, ak_w, ak_b, av_w, av_b, ao_w, ao_b = [], [], [], [], [], [], [], []
        ls1_w, ln2_w, ln2_b = [], [], []
        fu_w, fu_b, fd_w, fd_b, ls2_w = [], [], [], [], []

        for il in range(num_layers):
            p = f"v.blk.{il}."
            ln1_w.append(_read_np(p + "ln1.weight", (embed_dim,)))
            ln1_b.append(_read_np(p + "ln1.bias", (embed_dim,)))
            aq_w.append(_read_np(p + "attn_q.weight", (embed_dim, embed_dim), keep_f16=True))
            aq_b.append(_read_np(p + "attn_q.bias", (embed_dim,)))
            ak_w.append(_read_np(p + "attn_k.weight", (embed_dim, embed_dim), keep_f16=True))
            ak_b.append(_read_np(p + "attn_k.bias", (embed_dim,)))
            av_w.append(_read_np(p + "attn_v.weight", (embed_dim, embed_dim), keep_f16=True))
            av_b.append(_read_np(p + "attn_v.bias", (embed_dim,)))
            ao_w.append(_read_np(p + "attn_out.weight", (embed_dim, embed_dim), keep_f16=True))
            ao_b.append(_read_np(p + "attn_out.bias", (embed_dim,)))
            ls1_w.append(_read_np(p + "ls1.weight", (embed_dim,)))
            ln2_w.append(_read_np(p + "ln2.weight", (embed_dim,)))
            ln2_b.append(_read_np(p + "ln2.bias", (embed_dim,)))
            fu_w.append(_read_np(p + "ffn_up.weight", (ffn_dim, embed_dim), keep_f16=True))
            fu_b.append(_read_np(p + "ffn_up.bias", (ffn_dim,)))
            fd_w.append(_read_np(p + "ffn_down.weight", (embed_dim, ffn_dim), keep_f16=True))
            fd_b.append(_read_np(p + "ffn_down.bias", (embed_dim,)))
            ls2_w.append(_read_np(p + "ls2.weight", (embed_dim,)))

    tp_axis: Optional[str] = None
    tp_size = 1
    if mesh is not None and getattr(mesh, "axis_names", None):
        tp_axis = str(mesh.axis_names[0])
        tp_size = int(mesh.shape[tp_axis])

    chip_bytes_acc = 0

    def _place(arr_np: np.ndarray, shard_axis: Optional[int] = None, *, head_aligned: bool = False) -> jax.Array:
        nonlocal chip_bytes_acc
        if mesh is None or tp_axis is None or tp_size <= 1:
            chip_bytes_acc += int(arr_np.nbytes)
            return jnp.asarray(arr_np)
        can_shard = (
            shard_axis is not None
            and arr_np.shape[shard_axis] % tp_size == 0
            and (not head_aligned or num_heads % tp_size == 0)
        )
        if can_shard:
            assert shard_axis is not None
            spec_elems = [None] * arr_np.ndim
            spec_elems[shard_axis] = tp_axis
            sharding = NamedSharding(mesh, P(*spec_elems))
            chip_bytes_acc += int(arr_np.nbytes) // tp_size
        else:
            sharding = NamedSharding(mesh, P())
            chip_bytes_acc += int(arr_np.nbytes)
        return jax.device_put(arr_np, sharding)

    pos_grid_np = np.ascontiguousarray(pos_w_np.reshape(grid_side, grid_side, embed_dim), dtype=np.float32)

    return Inkling2vWeights(
        class_embd=_place(class_embd_np),
        class_position_embd=_place(class_pos_np),
        patch_embd_weight=_place(patch_w_np),
        position_embd_weight=_place(pos_w_np),
        position_embd_np=pos_grid_np,
        pre_ln_weight=_place(pre_ln_w_np),
        pre_ln_bias=_place(pre_ln_b_np),
        mm_1_weight=_place(mm1_w_np, shard_axis=0),
        mm_2_weight=_place(mm2_w_np, shard_axis=1),
        ln1_weight=_place(np.stack(ln1_w, axis=0)),
        ln1_bias=_place(np.stack(ln1_b, axis=0)),
        attn_q_weight=_place(np.stack(aq_w, axis=0), shard_axis=1, head_aligned=True),
        attn_q_bias=_place(np.stack(aq_b, axis=0), shard_axis=1, head_aligned=True),
        attn_k_weight=_place(np.stack(ak_w, axis=0), shard_axis=1, head_aligned=True),
        attn_k_bias=_place(np.stack(ak_b, axis=0), shard_axis=1, head_aligned=True),
        attn_v_weight=_place(np.stack(av_w, axis=0), shard_axis=1, head_aligned=True),
        attn_v_bias=_place(np.stack(av_b, axis=0), shard_axis=1, head_aligned=True),
        attn_out_weight=_place(np.stack(ao_w, axis=0), shard_axis=2, head_aligned=True),
        attn_out_bias=_place(np.stack(ao_b, axis=0)),
        ls1_weight=_place(np.stack(ls1_w, axis=0)),
        ln2_weight=_place(np.stack(ln2_w, axis=0)),
        ln2_bias=_place(np.stack(ln2_b, axis=0)),
        ffn_up_weight=_place(np.stack(fu_w, axis=0), shard_axis=1),
        ffn_up_bias=_place(np.stack(fu_b, axis=0), shard_axis=1),
        ffn_down_weight=_place(np.stack(fd_w, axis=0), shard_axis=2),
        ffn_down_bias=_place(np.stack(fd_b, axis=0)),
        ls2_weight=_place(np.stack(ls2_w, axis=0)),
        patch_size=patch_size,
        image_size=image_size,
        spatial_merge_size=spatial_merge_size,
        embed_dim=embed_dim,
        ffn_dim=ffn_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        projection_dim=projection_dim,
        layer_norm_eps=layer_norm_eps,
        rope_theta=rope_theta,
        image_mean=image_mean,
        image_std=image_std,
        image_max_pixels=image_max_pixels,
        bytes_per_chip=chip_bytes_acc,
    )


__all__ = [
    "ABLITERATED_MMPROJ_GGUF_URL",
    "ABLITERATED_MMPROJ_SHA256",
    "ABLITERATED_MMPROJ_SHA256_PREFIX",
    "OFFICIAL_MMPROJ_GGUF_URL",
    "OFFICIAL_MMPROJ_SHA256",
    "OFFICIAL_MMPROJ_SHA256_PREFIX",
    "Inkling2vWeights",
    "load_inkling2v_weights",
    "resolve_or_download_mmproj_gguf",
]
