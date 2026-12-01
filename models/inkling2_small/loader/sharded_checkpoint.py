"""Pre-quantized 4-chip TPU `v5p-8` sharded checkpoint saver & parallel-stream GCS/local loader.

Persists and restores the exact post-`tpu_quant` 4-chip sharded weight pytrees
(`Inkling2WeightsV3` + optional `TunedDSparkWeightsV3` + `tokenizer.json`) with:
  - Layout/format version tag (`CHECKPOINT_FORMAT_VERSION = "torad-tpu-sharded-v1"`).
  - Native on-TPU 2-nibble `jnp.int4 <-> uint8` packing (`int4_packed_u8`), cutting storage,
    network transfer, and D2H/H2D DMA in HALF (`~295 GiB` instead of `~569 GiB` across 4 chips).
  - Bundled small tensors (`chip{c}/bundle.bin`, 64-byte aligned) + axis-0 sliced large tensors
    (`chip{c}/<tensor>_s<lo>_<hi>.bin`) streamed in parallel over keep-alive HTTPS with bounded
    host RAM and `donate_argnums=0` in-place `lax.dynamic_update_slice` HBM3 placement.
  - Zero personal logins and zero external CLI dependencies: authenticates to `gs://` via GCE
    VM metadata service-account bearer tokens (`roles/storage.objectAdmin` / `objectViewer`),
    and supports local directory paths for offline caching and fast CPU unit tests.
  - Optional warm JAX persistent compile cache archive (`jax_compile_cache.tar.gz`) keyed by
    `(jax.__version__, libtpu_version)` for ~90s cold-start on fresh TPU `v5p-8` VMs.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import http.client
import io
import json
from multiprocessing import shared_memory
import os
from pathlib import Path
import selectors
import shutil
import ssl
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Callable
from urllib.parse import quote, urlparse
import urllib.request

import jax
import jax.lax as lax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8ExpertWeights,
    W4A8TP4ExpertWeights,
)
from models.inkling2_small.loader.gguf_stream_loader import (
    DEFAULT_USER_AGENT,
    Inkling2WeightsV3,
    StackedGlobalDenseV3,
    StackedSWADenseV3,
    TunedDSparkWeightsV3,
    _extra_auth_headers,
    _get_gcs_bearer_token,
    _normalize_remote_url,
    download_file_parallel,
    fetch_bytes_parallel,
)

CHECKPOINT_FORMAT_VERSION = "torad-tpu-sharded-v1"
MANIFEST_FILENAME = "manifest.json"
TOKENIZER_FILENAME = "tokenizer.json"
COMPILE_CACHE_ARCHIVE_NAME = "jax_compile_cache.tar.gz"
COMPILE_CACHE_META_NAME = "jax_compile_cache.json"

# Tensors whose per-chip packed size exceeds this threshold are stored as axis-0 slice objects
# (e.g. per-layer MoE `w_gu_i4` / `w_dn_i4`) and streamed in-place into pre-allocated HBM3.
DEFAULT_BUNDLE_THRESHOLD_BYTES = 256 * 1024 * 1024  # 256 MiB
DEFAULT_MAX_CHUNK_BYTES = 1024 * 1024 * 1024        # 1 GiB (keeps 1 MoE layer = 972 MiB in 1 object)
BUNDLE_ALIGN_BYTES = 64

_UPLOAD_SSL_CTX = ssl.create_default_context()

_MAIN_SCALAR_FIELDS: tuple[str, ...] = (
    "group_size",
    "log_scale_floor",
    "log_scale_alpha",
    "situ_beta",
    "situ_linear_beta",
    "qk_clip",
    "rel_clip",
    "route_scale",
    "final_logit_softcapping",
    "unpadded_vocab_size",
)

_DSPARK_SCALAR_FIELDS: tuple[str, ...] = (
    "rope_freq_base",
    "final_logit_softcapping",
    "unpadded_vocab_size",
)

_DTYPE_NAME_TO_JNP: dict[str, Any] = {
    "float32": jnp.float32,
    "bfloat16": jnp.bfloat16,
    "int8": jnp.int8,
    "int4": jnp.int4,
    "uint8": jnp.uint8,
    "int32": jnp.int32,
    "bool": jnp.bool_,
}


# ---------------------------------------------------------------------------
# URI / Storage Transport Helpers (Local Dir + GCS `gs://` + HTTPS Read)
# ---------------------------------------------------------------------------
def _is_gcs_uri(uri: str) -> bool:
    return uri.startswith("gs://")


def _is_http_uri(uri: str) -> bool:
    return uri.startswith("http://") or uri.startswith("https://")


def _is_remote_prefix(prefix: str) -> bool:
    return _is_gcs_uri(prefix) or _is_http_uri(prefix)


def _join_prefix(prefix: str, rel_path: str) -> str:
    rel = rel_path.lstrip("/")
    if _is_remote_prefix(prefix):
        return f"{prefix.rstrip('/')}/{rel}"
    return str(Path(prefix).expanduser() / rel)


def _split_gcs_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    rest = uri[len("gs://") :]
    bucket, sep, obj = rest.partition("/")
    if not bucket or not sep or not obj:
        raise ValueError(f"Invalid GCS object URI: {uri!r}")
    return bucket, obj


def _gcs_upload_bytes(
    gcs_uri: str,
    data: bytes | bytearray | memoryview,
    *,
    content_type: str = "application/octet-stream",
    retries: int = 8,
    timeout_s: float = 180.0,
) -> int:
    """Upload raw bytes to `gs://bucket/object` via GCS JSON media upload API.

    Uses the GCE VM metadata service-account bearer token (zero personal logins, zero `gcloud`).
    """
    bucket, obj = _split_gcs_uri(gcs_uri)
    path = (
        f"/upload/storage/v1/b/{quote(bucket, safe='')}/o"
        f"?uploadType=media&name={quote(obj, safe='')}"
    )
    mv = memoryview(data)
    nbytes = len(mv)
    last_err: Exception | None = None
    force_refresh = False

    for attempt in range(retries):
        tok = _get_gcs_bearer_token(force_refresh=force_refresh)
        force_refresh = False
        if not tok:
            raise RuntimeError(
                "Could not obtain GCE metadata bearer token for GCS upload "
                f"({gcs_uri}); verify VM service account access."
            )
        conn: http.client.HTTPSConnection | None = None
        try:
            conn = http.client.HTTPSConnection(
                "storage.googleapis.com", 443, timeout=timeout_s, context=_UPLOAD_SSL_CTX
            )
            headers = {
                "Host": "storage.googleapis.com",
                "Authorization": f"Bearer {tok}",
                "Content-Type": content_type,
                "Content-Length": str(nbytes),
                "User-Agent": DEFAULT_USER_AGENT,
            }
            conn.request("POST", path, body=mv, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            if 200 <= resp.status < 300:
                return nbytes
            if resp.status == 401:
                force_refresh = True
                last_err = IOError(f"GCS upload HTTP 401 for {gcs_uri}: {body[:200]!r}")
            elif resp.status in (408, 429, 500, 502, 503, 504):
                last_err = IOError(f"GCS upload HTTP {resp.status} for {gcs_uri}: {body[:200]!r}")
            else:
                raise IOError(f"GCS upload HTTP {resp.status} for {gcs_uri}: {body[:400]!r}")
        except Exception as exc:
            if isinstance(exc, IOError) and "HTTP 403" in str(exc):
                raise
            last_err = exc
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        time.sleep(min(0.5 * (2**attempt), 10.0))

    raise IOError(f"GCS upload failed after {retries} attempts for {gcs_uri}: {last_err}")


def _write_object(
    prefix: str,
    rel_path: str,
    data: bytes | bytearray | memoryview,
    *,
    content_type: str = "application/octet-stream",
) -> int:
    dst = _join_prefix(prefix, rel_path)
    if _is_gcs_uri(dst):
        return _gcs_upload_bytes(dst, data, content_type=content_type)
    if _is_http_uri(dst):
        raise ValueError(f"Cannot upload sharded checkpoint to plain HTTP(S) URI: {dst!r}")
    p = Path(dst)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    tmp.replace(p)
    return len(data)


def _read_small_object(prefix: str, rel_path: str, *, timeout_s: float = 30.0) -> bytes:
    src = _join_prefix(prefix, rel_path)
    if not _is_remote_prefix(src):
        return Path(src).read_bytes()
    norm_url = _normalize_remote_url(src)
    host = urlparse(norm_url).hostname or ""
    last_err: Exception | None = None
    force_refresh = False
    for attempt in range(5):
        headers = {"User-Agent": DEFAULT_USER_AGENT}
        headers.update(_extra_auth_headers(host, force_refresh=force_refresh))
        force_refresh = False
        req = urllib.request.Request(norm_url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and host.endswith("storage.googleapis.com"):
                force_refresh = True
                last_err = exc
                continue
            if exc.code == 404:
                raise FileNotFoundError(f"Checkpoint object not found: {src}") from exc
            last_err = exc
        except Exception as exc:
            last_err = exc
        time.sleep(min(0.25 * (2**attempt), 4.0))
    raise IOError(f"Failed to read {src}: {last_err}")


def _read_object_bytes(
    prefix: str,
    rel_path: str,
    nbytes: int,
    *,
    max_workers: int = 8,
) -> bytearray:
    src = _join_prefix(prefix, rel_path)
    if not _is_remote_prefix(src):
        with open(src, "rb") as f:
            raw = bytearray(f.read())
        if len(raw) != nbytes:
            raise IOError(f"Short local read for {src}: got {len(raw)} B, expected {nbytes} B")
        return raw
    if nbytes == 0:
        return bytearray()
    chunk_bytes = 16 * 1024 * 1024
    workers = max(1, min(max_workers, (nbytes + chunk_bytes - 1) // chunk_bytes))
    return fetch_bytes_parallel(
        src,
        True,
        0,
        nbytes,
        chunk_bytes=chunk_bytes,
        max_workers=workers,
    )


def is_sharded_checkpoint_source(source: str | None) -> bool:
    """Return True if `source` points to a pre-quantized sharded checkpoint directory/prefix."""
    if not source:
        return False
    s = source.strip()
    if not s:
        return False
    if not _is_remote_prefix(s):
        p = Path(s).expanduser()
        return p.is_dir() and (p / MANIFEST_FILENAME).is_file()
    if s.lower().endswith(".gguf"):
        return False
    try:
        raw = _read_small_object(s, MANIFEST_FILENAME, timeout_s=10.0)
        doc = json.loads(raw.decode("utf-8"))
        return isinstance(doc, dict) and doc.get("format_version") == CHECKPOINT_FORMAT_VERSION
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Bit-Exact On-Device `jnp.int4 <-> uint8` Packing & `bfloat16` Byte Views
# ---------------------------------------------------------------------------
def _dtype_to_name(dt: Any) -> str:
    dt = jnp.dtype(dt)
    if dt == jnp.float32:
        return "float32"
    if dt == jnp.bfloat16:
        return "bfloat16"
    if dt == jnp.int8:
        return "int8"
    if dt == jnp.int4:
        return "int4"
    if dt == jnp.uint8:
        return "uint8"
    if dt == jnp.int32:
        return "int32"
    if dt == jnp.bool_:
        return "bool"
    raise ValueError(f"Unsupported checkpoint array dtype: {dt!r}")


def _packed_byte_shape_and_size(shape: tuple[int, ...], dtype_name: str) -> tuple[tuple[int, ...], int, str]:
    """Return `(storage_shape_u8_or_raw, nbytes, storage_encoding)` for a per-chip tensor shape."""
    if dtype_name == "int4":
        if not shape:
            raise ValueError("Scalar int4 tensors are not supported")
        packed_last = (shape[-1] + 1) // 2
        storage_shape = shape[:-1] + (packed_last,)
        nbytes = int(np.prod(storage_shape))
        return storage_shape, nbytes, "int4_packed_u8"
    itemsize_map = {
        "float32": 4,
        "bfloat16": 2,
        "int8": 1,
        "uint8": 1,
        "int32": 4,
        "bool": 1,
    }
    itemsize = itemsize_map[dtype_name]
    nbytes = int(np.prod(shape)) * itemsize if shape else itemsize
    return shape, nbytes, "raw"


def pack_int4_to_u8_jax(x_i4: jax.Array) -> jax.Array:
    """Bit-exact pack signed `jnp.int4` `(..., N)` -> `jnp.uint8` `(..., (N + 1) // 2)`."""
    last = x_i4.shape[-1]
    u = lax.bitcast_convert_type(x_i4.astype(jnp.int8), jnp.uint8)
    if last % 2 != 0:
        pad_cfg = [(0, 0)] * (u.ndim - 1) + [(0, 1)]
        u = jnp.pad(u, pad_cfg, constant_values=jnp.uint8(0))
    lo = u[..., 0::2] & jnp.uint8(0x0F)
    hi = (u[..., 1::2] & jnp.uint8(0x0F)) << jnp.uint8(4)
    return (lo | hi).astype(jnp.uint8)


def unpack_u8_to_int4_jax(packed_u8: jax.Array, orig_last: int) -> jax.Array:
    """Bit-exact unpack `jnp.uint8` `(..., ceil(N/2))` -> signed `jnp.int4` `(..., orig_last)`."""
    lo_i8 = lax.bitcast_convert_type(packed_u8 << jnp.uint8(4), jnp.int8) >> jnp.int8(4)
    hi_i8 = lax.bitcast_convert_type(packed_u8, jnp.int8) >> jnp.int8(4)
    out_shape = packed_u8.shape[:-1] + (packed_u8.shape[-1] * 2,)
    unpacked = jnp.stack([lo_i8, hi_i8], axis=-1).reshape(out_shape)
    if unpacked.shape[-1] != orig_last:
        unpacked = unpacked[..., :orig_last]
    return unpacked.astype(jnp.int4)


_PACK_JIT_CACHE: dict[tuple[tuple[int, ...], str], Any] = {}
_EXTRACT_PACK_JIT_CACHE: dict[tuple[tuple[int, ...], int, str], Any] = {}
_SLICE_UPDATE_JIT_CACHE: dict[tuple[tuple[int, ...], tuple[int, ...], str, int], Any] = {}
_JIT_LOCK = threading.Lock()


def _get_extract_pack_slice_jit(
    full_shard_shape: tuple[int, ...],
    slice_len: int,
    dtype_name: str,
) -> Any:
    """Zero-copy fused `dynamic_slice_in_dim` + optional pack/bitcast JIT (compiles once per tensor!)."""
    key = (full_shard_shape, slice_len, dtype_name)
    fn = _EXTRACT_PACK_JIT_CACHE.get(key)
    if fn is not None:
        return fn
    with _JIT_LOCK:
        fn = _EXTRACT_PACK_JIT_CACHE.get(key)
        if fn is None:
            if dtype_name == "int4":
                @jax.jit
                def _ext_i4(shard: jax.Array, start_idx: jax.Array) -> jax.Array:
                    sl = lax.dynamic_slice_in_dim(shard, start_idx, slice_len, axis=1)[0]
                    return pack_int4_to_u8_jax(sl)
                fn = _ext_i4
            elif dtype_name == "bfloat16":
                @jax.jit
                def _ext_bf16(shard: jax.Array, start_idx: jax.Array) -> jax.Array:
                    sl = lax.dynamic_slice_in_dim(shard, start_idx, slice_len, axis=1)[0]
                    return lax.bitcast_convert_type(sl, jnp.uint16)
                fn = _ext_bf16
            else:
                @jax.jit
                def _ext_raw(shard: jax.Array, start_idx: jax.Array) -> jax.Array:
                    return lax.dynamic_slice_in_dim(shard, start_idx, slice_len, axis=1)[0]
                fn = _ext_raw
            _EXTRACT_PACK_JIT_CACHE[key] = fn
    return fn


def _get_pack_int4_jit(slice_shape: tuple[int, ...], device_kind: str) -> Any:
    key = (slice_shape, device_kind)
    fn = _PACK_JIT_CACHE.get(key)
    if fn is not None:
        return fn
    with _JIT_LOCK:
        fn = _PACK_JIT_CACHE.get(key)
        if fn is None:
            @jax.jit
            def _pack(x: jax.Array) -> jax.Array:
                return pack_int4_to_u8_jax(x)
            _PACK_JIT_CACHE[key] = _pack
            fn = _pack
    return fn


def _get_slice_update_jit(
    full_shard_shape: tuple[int, ...],
    packed_slice_shape: tuple[int, ...],
    dtype_name: str,
    orig_last: int,
) -> Any:
    """Return a `donate_argnums=0` in-place `dynamic_update_slice` JIT (compiles once per tensor!)."""
    key = (full_shard_shape, packed_slice_shape, dtype_name, orig_last)
    fn = _SLICE_UPDATE_JIT_CACHE.get(key)
    if fn is not None:
        return fn
    with _JIT_LOCK:
        fn = _SLICE_UPDATE_JIT_CACHE.get(key)
        if fn is None:
            ndim = len(full_shard_shape)
            zero_tail = (0,) * (ndim - 2)
            if dtype_name == "int4":
                @jax.jit(donate_argnums=(0,))
                def _upd_i4(buf: jax.Array, raw_u8: jax.Array, start_idx: jax.Array) -> jax.Array:
                    vals = unpack_u8_to_int4_jax(raw_u8, orig_last)
                    return lax.dynamic_update_slice(buf, vals[None, ...], (0, start_idx) + zero_tail)
                fn = _upd_i4
            elif dtype_name == "bfloat16":
                @jax.jit(donate_argnums=(0,))
                def _upd_bf16(buf: jax.Array, raw_u16: jax.Array, start_idx: jax.Array) -> jax.Array:
                    vals = lax.bitcast_convert_type(raw_u16, jnp.bfloat16)
                    return lax.dynamic_update_slice(buf, vals[None, ...], (0, start_idx) + zero_tail)
                fn = _upd_bf16
            else:
                @jax.jit(donate_argnums=(0,))
                def _upd_raw(buf: jax.Array, vals: jax.Array, start_idx: jax.Array) -> jax.Array:
                    return lax.dynamic_update_slice(buf, vals[None, ...], (0, start_idx) + zero_tail)
                fn = _upd_raw
            _SLICE_UPDATE_JIT_CACHE[key] = fn
    return fn


@jax.jit(static_argnums=(1,))
def _unpack_u8_to_int4_jit(packed_u8: jax.Array, orig_last: int) -> jax.Array:
    return unpack_u8_to_int4_jax(packed_u8, orig_last)


@jax.jit
def _bitcast_u16_to_bf16_jit(u16: jax.Array) -> jax.Array:
    return lax.bitcast_convert_type(u16, jnp.bfloat16)


@jax.jit
def _bitcast_bf16_to_u16_jit(bf16: jax.Array) -> jax.Array:
    return lax.bitcast_convert_type(bf16, jnp.uint16)


def _device_slice_to_packed_np(
    shard_with_chip: jax.Array,
    dtype_name: str,
) -> np.ndarray:
    """Convert a small single-device per-chip shard `(1, *per_chip_shape)` to contiguous host NumPy bytes."""
    if dtype_name == "int4":
        dev_kind = str(getattr(shard_with_chip.device, "device_kind", "dev"))
        pack_fn = _get_pack_int4_jit(tuple(int(d) for d in shard_with_chip.shape), dev_kind)
        packed = pack_fn(shard_with_chip)
        out = np.ascontiguousarray(np.asarray(packed, dtype=np.uint8)[0])
        packed.delete()
        return out
    if dtype_name == "bfloat16":
        u16 = _bitcast_bf16_to_u16_jit(shard_with_chip)
        out = np.ascontiguousarray(np.asarray(u16, dtype=np.uint16)[0])
        u16.delete()
        return out
    np_dt_map = {
        "float32": np.float32,
        "int8": np.int8,
        "uint8": np.uint8,
        "int32": np.int32,
        "bool": np.bool_,
    }
    return np.ascontiguousarray(np.asarray(shard_with_chip, dtype=np_dt_map[dtype_name])[0])


def _device_chunk_to_packed_np(
    shard_with_chip: jax.Array,
    lo: int,
    hi: int,
    dtype_name: str,
) -> np.ndarray:
    """Zero-full-copy extract `[lo:hi]` along per-chip axis 0 on device and return contiguous host NumPy."""
    ext_fn = _get_extract_pack_slice_jit(tuple(int(d) for d in shard_with_chip.shape), hi - lo, dtype_name)
    dev_lo = jax.device_put(np.int32(lo), shard_with_chip.device)
    packed = ext_fn(shard_with_chip, dev_lo)
    if dtype_name == "int4":
        out = np.ascontiguousarray(np.asarray(packed, dtype=np.uint8))
    elif dtype_name == "bfloat16":
        out = np.ascontiguousarray(np.asarray(packed, dtype=np.uint16))
    else:
        np_dt_map = {
            "float32": np.float32,
            "int8": np.int8,
            "uint8": np.uint8,
            "int32": np.int32,
            "bool": np.bool_,
        }
        out = np.ascontiguousarray(np.asarray(packed, dtype=np_dt_map[dtype_name]))
    packed.delete()
    return out


def _raw_bytes_to_host_np(buf: bytes | bytearray | memoryview, shape: tuple[int, ...], dtype_name: str) -> np.ndarray:
    """Zero-copy NumPy view of raw storage bytes for H2D transfer."""
    if dtype_name == "int4":
        storage_shape, _, _ = _packed_byte_shape_and_size(shape, "int4")
        return np.frombuffer(buf, dtype=np.uint8).reshape(storage_shape)
    if dtype_name == "bfloat16":
        return np.frombuffer(buf, dtype=np.uint16).reshape(shape)
    np_dt_map = {
        "float32": np.float32,
        "int8": np.int8,
        "uint8": np.uint8,
        "int32": np.int32,
        "bool": np.bool_,
    }
    return np.frombuffer(buf, dtype=np_dt_map[dtype_name]).reshape(shape)


def _put_small_shard_on_device(
    host_np: np.ndarray,
    dtype_name: str,
    orig_last: int,
    device: jax.Device,
) -> jax.Array:
    """Transfer one per-chip tensor to `device` with leading chip axis `(1, ...)`."""
    if dtype_name == "int4":
        dev_u8 = jax.device_put(np.expand_dims(host_np, axis=0), device)
        return _unpack_u8_to_int4_jit(dev_u8, orig_last)
    if dtype_name == "bfloat16":
        dev_u16 = jax.device_put(np.expand_dims(host_np, axis=0), device)
        return _bitcast_u16_to_bf16_jit(dev_u16)
    return jax.device_put(np.expand_dims(host_np, axis=0), device)


# ---------------------------------------------------------------------------
# Pytree Leaf Enumeration & Reconstruction
# ---------------------------------------------------------------------------
def _iter_named_leaves(
    weights: Inkling2WeightsV3,
    dspark_weights: TunedDSparkWeightsV3 | None,
) -> list[tuple[str, jax.Array | None]]:
    leaves: list[tuple[str, jax.Array | None]] = []

    for f in ("token_embd", "token_embd_norm", "output_res_query", "output_norm", "lm_head_i8", "lm_head_sc"):
        leaves.append((f"main.{f}", getattr(weights, f)))
    for f in StackedSWADenseV3._fields:
        leaves.append((f"main.swa.{f}", getattr(weights.swa, f)))
    for f in StackedGlobalDenseV3._fields:
        leaves.append((f"main.glob.{f}", getattr(weights.glob, f)))
    for f in weights.moe._fields:
        leaves.append((f"main.moe.{f}", getattr(weights.moe, f)))

    if dspark_weights is not None:
        for f in TunedDSparkWeightsV3._fields:
            if f in _DSPARK_SCALAR_FIELDS:
                continue
            leaves.append((f"dspark.{f}", getattr(dspark_weights, f)))
    return leaves


def _reconstruct_pytrees(
    arrays_by_name: dict[str, jax.Array | None],
    manifest: dict[str, Any],
    *,
    load_dspark: bool,
) -> tuple[Inkling2WeightsV3, TunedDSparkWeightsV3 | None]:
    swa_kwargs = {f: arrays_by_name.get(f"main.swa.{f}") for f in StackedSWADenseV3._fields}
    swa = StackedSWADenseV3(**swa_kwargs)

    glob_kwargs = {f: arrays_by_name[f"main.glob.{f}"] for f in StackedGlobalDenseV3._fields}
    glob_w = StackedGlobalDenseV3(**glob_kwargs)

    moe_sharding = str(manifest["moe_sharding"])
    if moe_sharding == "tp4":
        moe_cls = W4A8TP4ExpertWeights
    elif moe_sharding == "ep4":
        moe_cls = W4A8ExpertWeights
    else:
        raise ValueError(f"Unsupported moe_sharding in manifest: {moe_sharding!r}")
    moe = moe_cls(**{f: arrays_by_name[f"main.moe.{f}"] for f in moe_cls._fields})

    ms = manifest["main_scalars"]
    weights = Inkling2WeightsV3(
        token_embd=arrays_by_name["main.token_embd"],
        token_embd_norm=arrays_by_name["main.token_embd_norm"],
        output_res_query=arrays_by_name["main.output_res_query"],
        output_norm=arrays_by_name["main.output_norm"],
        lm_head_i8=arrays_by_name["main.lm_head_i8"],
        lm_head_sc=arrays_by_name["main.lm_head_sc"],
        swa=swa,
        glob=glob_w,
        moe=moe,
        group_size=int(ms["group_size"]),
        log_scale_floor=int(ms["log_scale_floor"]),
        log_scale_alpha=float(ms["log_scale_alpha"]),
        situ_beta=float(ms["situ_beta"]),
        situ_linear_beta=float(ms["situ_linear_beta"]),
        qk_clip=float(ms["qk_clip"]),
        rel_clip=float(ms["rel_clip"]),
        route_scale=float(ms["route_scale"]),
        final_logit_softcapping=float(ms["final_logit_softcapping"]),
        unpadded_vocab_size=int(ms["unpadded_vocab_size"]),
    )

    dspark_w: TunedDSparkWeightsV3 | None = None
    if load_dspark and manifest.get("has_dspark"):
        ds = manifest["dspark_scalars"]
        ds_kwargs: dict[str, Any] = {
            f: arrays_by_name[f"dspark.{f}"]
            for f in TunedDSparkWeightsV3._fields
            if f not in _DSPARK_SCALAR_FIELDS
        }
        ds_kwargs["rope_freq_base"] = float(ds["rope_freq_base"])
        ds_kwargs["final_logit_softcapping"] = float(ds["final_logit_softcapping"])
        ds_kwargs["unpadded_vocab_size"] = int(ds["unpadded_vocab_size"])
        dspark_w = TunedDSparkWeightsV3(**ds_kwargs)

    return weights, dspark_w


def _get_per_chip_shards(arr: jax.Array, num_chips: int) -> list[jax.Array]:
    """Return zero-copy per-chip shards WITH leading chip axis `(1, *per_chip_shape)`.

    Never squeezes `s.data[0]` eagerly (which triggers a full-tensor `lax.squeeze` HBM3 copy on
    45.56 GiB MoE arrays); all slicing/squeezing happens fused inside `@jax.jit`.
    """
    shards_by_idx: dict[int, jax.Array] = {}
    for s in arr.addressable_shards:
        idx0 = s.index[0]
        c_idx = int(idx0.start or 0) if isinstance(idx0, slice) else int(idx0)
        shards_by_idx[c_idx] = s.data
    if len(shards_by_idx) != num_chips:
        # Fallback for single-device CPU arrays (e.g. unit tests with 1 virtual device)
        return [arr[c : c + 1] for c in range(num_chips)]
    return [shards_by_idx[c] for c in range(num_chips)]


# ---------------------------------------------------------------------------
# Save Pre-Quantized 4-Chip Sharded Checkpoint
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CheckpointSaveReport:
    prefix: str
    format_version: str
    num_chips: int
    total_bytes: int
    num_objects: int
    elapsed_seconds: float
    throughput_mb_s: float


def _choose_axis0_slices(per_chip_shape: tuple[int, ...], total_nbytes: int, max_chunk_bytes: int) -> list[tuple[int, int]]:
    if not per_chip_shape or per_chip_shape[0] <= 1:
        return [(0, per_chip_shape[0] if per_chip_shape else 1)]
    dim0 = per_chip_shape[0]
    bytes_per_slice = max(1, total_nbytes // dim0)
    step = max(1, max_chunk_bytes // bytes_per_slice)
    slices: list[tuple[int, int]] = []
    lo = 0
    while lo < dim0:
        hi = min(dim0, lo + step)
        slices.append((lo, hi))
        lo = hi
    return slices


def save_sharded_checkpoint(
    weights: Inkling2WeightsV3,
    prefix: str,
    *,
    dspark_weights: TunedDSparkWeightsV3 | None = None,
    tokenizer_path: str | Path | None = None,
    source_main: str | None = None,
    source_dspark: str | None = None,
    bundle_threshold_bytes: int = DEFAULT_BUNDLE_THRESHOLD_BYTES,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    max_upload_workers: int = 32,
    max_inflight_uploads: int = 32,
    compute_sha256: bool = True,
) -> CheckpointSaveReport:
    """Save post-`tpu_quant` 4-chip sharded `Inkling2WeightsV3` (+ DSpark + tokenizer) to GCS or local dir.

    Writes `manifest.json` LAST so an interrupted upload is never treated as a valid checkpoint.
    """
    t0 = time.perf_counter()
    num_chips = int(weights.token_embd.shape[0])
    moe_sharding = "tp4" if isinstance(weights.moe, W4A8TP4ExpertWeights) else "ep4"
    leaves = _iter_named_leaves(weights, dspark_weights)

    has_tokenizer = False
    total_bytes = 0
    num_objects = 0

    if tokenizer_path is not None:
        tok_bytes = Path(tokenizer_path).read_bytes()
        total_bytes += _write_object(prefix, TOKENIZER_FILENAME, tok_bytes, content_type="application/json")
        num_objects += 1
        has_tokenizer = True

    bundle_bufs: list[bytearray] = [bytearray() for _ in range(num_chips)]
    bundle_entries: list[dict[str, Any]] = []
    chunked_entries: list[dict[str, Any]] = []
    null_entries: list[dict[str, Any]] = []

    def _upload_one(rel_path: str, arr_np: np.ndarray) -> tuple[str, int, str]:
        mv = memoryview(arr_np).cast("B")
        digest = hashlib.sha256(mv).hexdigest() if compute_sha256 else ""
        written = _write_object(prefix, rel_path, mv)
        return rel_path, written, digest

    inflight: deque[tuple[Future[tuple[str, int, str]], dict[str, Any]]] = deque()

    def _drain_one() -> None:
        nonlocal total_bytes, num_objects
        fut, meta_slot = inflight.popleft()
        _, written, digest = fut.result()
        meta_slot["nbytes"] = written
        if digest:
            meta_slot["sha256"] = digest
        total_bytes += written
        num_objects += 1

    with ThreadPoolExecutor(max_workers=max(1, max_upload_workers)) as pool:
        for name, arr in leaves:
            if arr is None:
                null_entries.append({"name": name, "present": False})
                continue
            if int(arr.shape[0]) != num_chips:
                raise ValueError(f"Expected leading chip axis {num_chips} for {name}, got shape {arr.shape}")
            per_chip_shape = tuple(int(d) for d in arr.shape[1:])
            dtype_name = _dtype_to_name(arr.dtype)
            _, per_chip_nbytes, storage_enc = _packed_byte_shape_and_size(per_chip_shape, dtype_name)
            shards = _get_per_chip_shards(arr, num_chips)

            if per_chip_nbytes <= bundle_threshold_bytes or len(per_chip_shape) == 0:
                chip_offsets: list[int] = []
                for c in range(num_chips):
                    buf = bundle_bufs[c]
                    pad = (-len(buf)) % BUNDLE_ALIGN_BYTES
                    if pad:
                        buf.extend(b"\x00" * pad)
                    chip_offsets.append(len(buf))
                    host_np = _device_slice_to_packed_np(shards[c], dtype_name)
                    raw_mv = memoryview(host_np).cast("B")
                    if len(raw_mv) != per_chip_nbytes:
                        raise RuntimeError(
                            f"Packed size mismatch for {name} chip {c}: {len(raw_mv)} != {per_chip_nbytes}"
                        )
                    buf.extend(raw_mv)
                bundle_entries.append(
                    {
                        "name": name,
                        "present": True,
                        "storage": "bundle",
                        "per_chip_shape": list(per_chip_shape),
                        "dtype": dtype_name,
                        "storage_encoding": storage_enc,
                        "nbytes_per_chip": per_chip_nbytes,
                        "offsets_by_chip": chip_offsets,
                    }
                )
            else:
                slices = _choose_axis0_slices(per_chip_shape, per_chip_nbytes, max_chunk_bytes)
                safe_name = name.replace(".", "_")
                chunk_descs: list[dict[str, Any]] = []
                t_tensor = time.perf_counter()
                for lo, hi in slices:
                    slice_shape = (hi - lo,) + per_chip_shape[1:]
                    _, slice_nbytes, _ = _packed_byte_shape_and_size(slice_shape, dtype_name)
                    chip_objs: list[dict[str, Any]] = []
                    for c in range(num_chips):
                        while len(inflight) >= max(1, max_inflight_uploads):
                            _drain_one()
                        host_np = _device_chunk_to_packed_np(shards[c], lo, hi, dtype_name)
                        rel_obj = f"chip{c}/{safe_name}_s{lo:04d}_{hi:04d}.bin"
                        obj_meta: dict[str, Any] = {
                            "chip": c,
                            "path": rel_obj,
                            "nbytes": slice_nbytes,
                        }
                        chip_objs.append(obj_meta)
                        fut = pool.submit(_upload_one, rel_obj, host_np)
                        inflight.append((fut, obj_meta))
                    chunk_descs.append(
                        {
                            "start": lo,
                            "end": hi,
                            "slice_shape": list(slice_shape),
                            "nbytes_per_chip": slice_nbytes,
                            "objects": chip_objs,
                        }
                    )
                chunked_entries.append(
                    {
                        "name": name,
                        "present": True,
                        "storage": "chunked",
                        "per_chip_shape": list(per_chip_shape),
                        "dtype": dtype_name,
                        "storage_encoding": storage_enc,
                        "nbytes_per_chip": per_chip_nbytes,
                        "chunks": chunk_descs,
                    }
                )
                print(
                    f"[ckpt_save] Queued {name} ({num_chips * per_chip_nbytes / 1e9:.2f} GB across "
                    f"{len(slices) * num_chips} objects, queue_s={time.perf_counter() - t_tensor:.1f}s)",
                    flush=True,
                )

        # Upload per-chip bundles alongside the tail of chunked uploads
        bundle_files: list[dict[str, Any]] = []
        for c in range(num_chips):
            rel_obj = f"chip{c}/bundle.bin"
            b_meta: dict[str, Any] = {"chip": c, "path": rel_obj, "nbytes": len(bundle_bufs[c])}
            bundle_files.append(b_meta)
            b_np = np.frombuffer(bundle_bufs[c], dtype=np.uint8)
            fut = pool.submit(_upload_one, rel_obj, b_np)
            inflight.append((fut, b_meta))

        while inflight:
            _drain_one()

    main_scalars = {f: getattr(weights, f) for f in _MAIN_SCALAR_FIELDS}
    dspark_scalars = (
        {f: getattr(dspark_weights, f) for f in _DSPARK_SCALAR_FIELDS}
        if dspark_weights is not None
        else None
    )

    manifest: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_chips": num_chips,
        "moe_sharding": moe_sharding,
        "has_dspark": dspark_weights is not None,
        "has_tokenizer": has_tokenizer,
        "tokenizer_path": TOKENIZER_FILENAME if has_tokenizer else None,
        "source_main": source_main,
        "source_dspark": source_dspark,
        "total_weight_bytes": total_bytes,
        "bundle_files": bundle_files,
        "main_scalars": main_scalars,
        "dspark_scalars": dspark_scalars,
        "tensors": bundle_entries + chunked_entries + null_entries,
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    total_bytes += _write_object(prefix, MANIFEST_FILENAME, manifest_bytes, content_type="application/json")
    num_objects += 1

    elapsed = max(time.perf_counter() - t0, 1e-6)
    tp_mb_s = (total_bytes / 1e6) / elapsed
    print(
        f"[ckpt_save] Saved {CHECKPOINT_FORMAT_VERSION} to {prefix}: "
        f"{total_bytes / 1e9:.2f} GB ({num_objects} objects) in {elapsed:.1f}s ({tp_mb_s:.1f} MB/s)",
        flush=True,
    )
    return CheckpointSaveReport(
        prefix=prefix,
        format_version=CHECKPOINT_FORMAT_VERSION,
        num_chips=num_chips,
        total_bytes=total_bytes,
        num_objects=num_objects,
        elapsed_seconds=elapsed,
        throughput_mb_s=tp_mb_s,
    )


# ---------------------------------------------------------------------------
# Multi-Process Zero-Copy SharedMemory GCS/HTTPS Parallel Prefetcher
# (Bypasses single-process Python GIL/OpenSSL cap: ~920 MB/s -> ~6.8 GB/s!)
# ---------------------------------------------------------------------------
_SHM_FETCH_WORKER_SRC = r"""
import concurrent.futures, hashlib, http.client, json, ssl, sys, threading, time, urllib.request
from multiprocessing import resource_tracker, shared_memory
from urllib.parse import urlparse

GCE_META = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
SSL_CTX = ssl.create_default_context()
TLS = threading.local()
TOK_LOCK = threading.Lock()
TOK_VAL = ""
TOK_EXP = 0.0

def get_gcs_token(force=False):
    global TOK_VAL, TOK_EXP
    now = time.monotonic()
    if not force and TOK_VAL and now < TOK_EXP - 120.0:
        return TOK_VAL
    with TOK_LOCK:
        now = time.monotonic()
        if not force and TOK_VAL and now < TOK_EXP - 120.0:
            return TOK_VAL
        try:
            req = urllib.request.Request(GCE_META, headers={"Metadata-Flavor": "Google"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            TOK_VAL = str(d["access_token"])
            TOK_EXP = now + float(d.get("expires_in", 3000))
            return TOK_VAL
        except Exception:
            return None

def get_conn(scheme, host, port, force_new=False):
    conns = getattr(TLS, "conns", None)
    if conns is None:
        conns = {}
        TLS.conns = conns
    key = (scheme, host, port)
    c = conns.get(key)
    if force_new and c is not None:
        try:
            c.close()
        except Exception:
            pass
        c = None
    if c is None:
        if scheme == "https":
            c = http.client.HTTPSConnection(host, port, timeout=30.0, context=SSL_CTX)
        else:
            c = http.client.HTTPConnection(host, port, timeout=30.0)
        conns[key] = c
    return c

def fetch_range_into(scheme, host, port, path, start, end_incl, dst_mv, is_gcs):
    need = end_incl - start + 1
    force_new = False
    force_tok = False
    last_err = None
    for attempt in range(8):
        c = get_conn(scheme, host, port, force_new=force_new)
        force_new = False
        headers = {
            "Host": host,
            "User-Agent": "curl/8.5.0",
            "Range": f"bytes={start}-{end_incl}",
            "Connection": "keep-alive",
        }
        if is_gcs:
            tok = get_gcs_token(force=force_tok)
            force_tok = False
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
        try:
            c.request("GET", path, headers=headers)
            r = c.getresponse()
            if r.status not in (200, 206):
                st = r.status
                r.read()
                if st == 401 and is_gcs:
                    force_tok = True
                    force_new = True
                    continue
                raise IOError(f"HTTP {st} for range {start}-{end_incl}")
            got = 0
            while got < need:
                n = r.readinto(dst_mv[got:need])
                if not n:
                    break
                got += n
            if got == need:
                return need
            raise IOError(f"Short read {got} != {need}")
        except Exception as exc:
            last_err = exc
            force_new = True
            time.sleep(min(0.2 * (2 ** attempt), 4.0))
    raise IOError(f"Range {start}-{end_incl} failed: {last_err}")

pool = None
pool_size = 0
try:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        job = json.loads(line)
        shm = None
        mv = None
        try:
            nbytes = int(job["nbytes"])
            rw = max(1, int(job.get("range_workers", 8)))
            chunk_b = max(1, int(job.get("chunk_bytes", 32 * 1024 * 1024)))
            url = str(job["url"])
            parsed = urlparse(url)
            scheme = parsed.scheme or "https"
            host = parsed.hostname or ""
            port = parsed.port or (443 if scheme == "https" else 80)
            path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            is_gcs = host.endswith("storage.googleapis.com")
            if pool is None or rw > pool_size:
                if pool is not None:
                    pool.shutdown(wait=False)
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=rw)
                pool_size = rw
            shm = shared_memory.SharedMemory(name=str(job["shm"]))
            try:
                resource_tracker.unregister(shm._name, "shared_memory")
            except Exception:
                pass
            mv = memoryview(shm.buf)[:nbytes]
            if nbytes > 0:
                if nbytes <= chunk_b or rw == 1:
                    fetch_range_into(scheme, host, port, path, 0, nbytes - 1, mv, is_gcs)
                else:
                    futs = []
                    off = 0
                    while off < nbytes:
                        end = min(nbytes, off + chunk_b)
                        futs.append(pool.submit(fetch_range_into, scheme, host, port, path, off, end - 1, mv[off:end], is_gcs))
                        off = end
                    for f in futs:
                        f.result()
            exp_sha = str(job.get("sha256") or "")
            if exp_sha:
                got_sha = hashlib.sha256(mv).hexdigest()
                if got_sha != exp_sha:
                    raise IOError(f"SHA-256 mismatch: {got_sha} != {exp_sha}")
            sys.stdout.write(json.dumps({"ok": True, "nbytes": nbytes}) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "err": str(exc)}) + "\n")
            sys.stdout.flush()
        finally:
            if mv is not None:
                mv.release()
            if shm is not None:
                shm.close()
finally:
    if pool is not None:
        pool.shutdown(wait=False)
"""


def _find_python_executable() -> str | None:
    """Locate a Python 3 interpreter usable even when invoked from the compiled ELF launcher."""
    for cand in (
        Path(sys.prefix) / "bin" / "python3",
        Path(sys.prefix) / "bin" / "python",
        Path(os.environ.get("VIRTUAL_ENV", "")) / "bin" / "python3" if os.environ.get("VIRTUAL_ENV") else None,
    ):
        if cand is not None and cand.is_file():
            return str(cand)
    if Path(sys.executable).name.startswith("python"):
        return sys.executable
    return shutil.which("python3")


def _shm_available_bytes() -> int:
    try:
        st = os.statvfs("/dev/shm")
        return int(st.f_bavail) * int(st.f_frsize)
    except Exception:
        return 0


class _ShmParallelFetcher:
    """Pool of pure-stdlib subprocess workers streaming remote objects directly into POSIX SharedMemory."""

    def __init__(self, num_workers: int, slot_bytes: int, *, range_workers: int = 8) -> None:
        py_exe = _find_python_executable()
        if not py_exe:
            raise RuntimeError("No Python 3 executable found for SharedMemory parallel fetcher")
        self.num_workers = max(1, int(num_workers))
        self.slot_bytes = max(1, int(slot_bytes))
        self.range_workers = max(1, int(range_workers))
        self._procs: list[subprocess.Popen[bytes]] = []
        self._shms: list[shared_memory.SharedMemory] = []
        self._sel = selectors.DefaultSelector()
        try:
            for i in range(self.num_workers):
                shm = shared_memory.SharedMemory(create=True, size=self.slot_bytes)
                self._shms.append(shm)
                proc = subprocess.Popen(
                    [py_exe, "-u", "-c", _SHM_FETCH_WORKER_SRC],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                self._procs.append(proc)
                assert proc.stdout is not None
                self._sel.register(proc.stdout, selectors.EVENT_READ, data=i)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        try:
            self._sel.close()
        except Exception:
            pass
        for p in self._procs:
            try:
                if p.stdin is not None:
                    p.stdin.close()
            except Exception:
                pass
        for p in self._procs:
            try:
                p.wait(timeout=5.0)
            except Exception:
                try:
                    p.kill()
                    p.wait(timeout=2.0)
                except Exception:
                    pass
        self._procs.clear()
        for shm in self._shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        self._shms.clear()

    def __enter__(self) -> _ShmParallelFetcher:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def stream_objects(
        self,
        items: list[tuple[Any, str, int, str]],
        on_ready: Callable[[Any, memoryview, int], None],
        *,
        chunk_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        """Fetch `(tag, url, nbytes, expected_sha256)` items out-of-order and invoke `on_ready(tag, mv, nbytes)`."""
        if not items:
            return
        idle: deque[int] = deque(range(self.num_workers))
        active: dict[int, tuple[Any, int]] = {}
        idx = 0
        total = len(items)

        def _dispatch() -> None:
            nonlocal idx
            while idx < total and idle:
                wid = idle.popleft()
                tag, url, nbytes, sha = items[idx]
                idx += 1
                if nbytes > self.slot_bytes:
                    raise ValueError(f"Object size {nbytes} exceeds SharedMemory slot size {self.slot_bytes}")
                norm_url = _normalize_remote_url(url)
                payload = (
                    json.dumps(
                        {
                            "shm": self._shms[wid].name,
                            "url": norm_url,
                            "nbytes": nbytes,
                            "sha256": sha,
                            "range_workers": self.range_workers,
                            "chunk_bytes": chunk_bytes,
                        }
                    )
                    + "\n"
                ).encode("utf-8")
                proc = self._procs[wid]
                assert proc.stdin is not None
                proc.stdin.write(payload)
                proc.stdin.flush()
                active[wid] = (tag, nbytes)

        _dispatch()
        while active:
            events = self._sel.select(timeout=30.0)
            if not events:
                # Verify workers are still alive while waiting on large transfers
                for wid in list(active):
                    rc = self._procs[wid].poll()
                    if rc is not None:
                        err_out = b""
                        if self._procs[wid].stderr is not None:
                            err_out = self._procs[wid].stderr.read()
                        raise IOError(f"SharedMemory fetch worker {wid} died (rc={rc}): {err_out.decode('utf-8', 'replace')[:400]}")
                continue
            for key, _mask in events:
                wid = int(key.data)
                proc = self._procs[wid]
                assert proc.stdout is not None
                line = proc.stdout.readline()
                if not line:
                    err_out = proc.stderr.read() if proc.stderr is not None else b""
                    raise IOError(f"SharedMemory fetch worker {wid} closed unexpectedly: {err_out.decode('utf-8', 'replace')[:400]}")
                resp = json.loads(line.decode("utf-8"))
                tag, nbytes = active.pop(wid)
                if not resp.get("ok"):
                    raise IOError(f"SharedMemory fetch failed for {tag!r}: {resp.get('err')}")
                mv = memoryview(self._shms[wid].buf)[:nbytes]
                try:
                    on_ready(tag, mv, nbytes)
                finally:
                    mv.release()
                idle.append(wid)
                _dispatch()


# ---------------------------------------------------------------------------
# Load Pre-Quantized 4-Chip Sharded Checkpoint (Parallel Stream -> TPU HBM3)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CheckpointLoadReport:
    prefix: str
    format_version: str
    num_chips: int
    total_bytes: int
    elapsed_seconds: float
    throughput_mb_s: float


def load_sharded_checkpoint(
    prefix: str,
    *,
    mesh: Mesh | None = None,
    load_dspark: bool = True,
    tokenizer_dst: Path | None = None,
    max_chunk_workers: int = 16,
    range_workers_per_chunk: int = 8,
    max_prefetch_chunks: int = 16,
    verify_sha256: bool = False,
    use_multiproc_shm: bool = True,
    shm_min_total_bytes: int = 64 * 1024 * 1024,
) -> tuple[Inkling2WeightsV3, TunedDSparkWeightsV3 | None, Path | None, CheckpointLoadReport]:
    """Stream a pre-quantized 4-chip sharded checkpoint from GCS or local dir straight into TPU HBM3.

    Zero weight files are written to disk. Large MoE arrays are pre-allocated once in HBM3 and
    populated in-place via `donate_argnums=0` `dynamic_update_slice` + on-TPU `uint8 -> int4` unpack.
    For remote (`gs://` / `https://`) checkpoints >= 64 MiB, uses a pool of pure-stdlib subprocess
    workers streaming straight into POSIX `/dev/shm` (`~5-7 GB/s` on TPU `v5p-8` -> `~50-65s` total!).
    """
    t0 = time.perf_counter()
    manifest_raw = _read_small_object(prefix, MANIFEST_FILENAME)
    manifest = json.loads(manifest_raw.decode("utf-8"))
    fmt = manifest.get("format_version")
    if fmt != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Incompatible checkpoint format_version={fmt!r} at {prefix!r}; "
            f"expected {CHECKPOINT_FORMAT_VERSION!r}."
        )

    devices = list(jax.devices())
    num_chips = int(manifest["num_chips"])
    if mesh is None:
        if len(devices) == num_chips:
            mesh = Mesh(np.array(devices), axis_names=("tp",))
        elif len(devices) == 1:
            mesh = None
        else:
            raise ValueError(
                f"Checkpoint requires {num_chips} chips, but runtime has {len(devices)} devices."
            )
    sharding_tp = NamedSharding(mesh, P("tp")) if mesh is not None else None
    chip_devices = list(mesh.devices) if mesh is not None else [devices[0]] * num_chips

    tok_out_path: Path | None = None
    if tokenizer_dst is not None and manifest.get("has_tokenizer"):
        tok_rel = str(manifest.get("tokenizer_path") or TOKENIZER_FILENAME)
        tok_src = _join_prefix(prefix, tok_rel)
        if _is_remote_prefix(tok_src):
            tok_out_path = download_file_parallel(tok_src, tokenizer_dst, max_workers=8)
        else:
            tokenizer_dst.parent.mkdir(parents=True, exist_ok=True)
            tokenizer_dst.write_bytes(Path(tok_src).read_bytes())
            tok_out_path = tokenizer_dst

    tensors_meta: list[dict[str, Any]] = list(manifest["tensors"])
    arrays_by_name: dict[str, jax.Array | None] = {}
    bytes_loaded = 0

    def _wanted(name: str) -> bool:
        return load_dspark or not name.startswith("dspark.")

    chunked_metas = [
        m for m in tensors_meta
        if m.get("present", True) and m.get("storage") == "chunked" and _wanted(str(m["name"]))
    ]
    bundle_files = sorted(manifest.get("bundle_files", []), key=lambda x: int(x["chip"]))
    if len(bundle_files) != num_chips:
        raise ValueError(f"Expected {num_chips} bundle files in manifest, got {len(bundle_files)}")

    # Decide whether to use multi-process zero-copy SharedMemory fetcher (remote large checkpoints)
    max_obj_bytes = 0
    total_remote_bytes = 0
    for m in chunked_metas:
        for ch in m["chunks"]:
            for obj in ch["objects"]:
                nb = int(obj["nbytes"])
                max_obj_bytes = max(max_obj_bytes, nb)
                total_remote_bytes += nb
    for bf in bundle_files:
        nb = int(bf["nbytes"])
        max_obj_bytes = max(max_obj_bytes, nb)
        total_remote_bytes += nb

    shm_fetcher: _ShmParallelFetcher | None = None
    if (
        use_multiproc_shm
        and _is_remote_prefix(prefix)
        and max_obj_bytes > 0
        and total_remote_bytes >= shm_min_total_bytes
        and _find_python_executable() is not None
    ):
        shm_avail = _shm_available_bytes()
        n_shm_workers = max(1, min(max_chunk_workers, max_prefetch_chunks))
        while n_shm_workers > 1 and shm_avail > 0 and (n_shm_workers * max_obj_bytes * 1.2) > shm_avail:
            n_shm_workers //= 2
        if shm_avail == 0 or (n_shm_workers * max_obj_bytes * 1.1) <= shm_avail:
            try:
                shm_fetcher = _ShmParallelFetcher(
                    n_shm_workers,
                    max_obj_bytes,
                    range_workers=range_workers_per_chunk,
                )
            except Exception as exc:
                print(f"[ckpt_load] SharedMemory prefetcher unavailable ({exc}); using threaded reader", flush=True)
                shm_fetcher = None

    try:
        # 1. Load chunked large arrays FIRST while HBM3 has maximum headroom (in-place per-chip updates)
        for m in chunked_metas:
            name = str(m["name"])
            per_chip_shape = tuple(int(d) for d in m["per_chip_shape"])
            dtype_name = str(m["dtype"])
            jnp_dt = _DTYPE_NAME_TO_JNP[dtype_name]
            orig_last = per_chip_shape[-1] if per_chip_shape else 1
            t_tensor = time.perf_counter()

            # Pre-allocate per-chip destination HBM3 buffers ONCE (`0` host RAM!)
            chip_bufs = [
                jnp.zeros((1,) + per_chip_shape, dtype=jnp_dt, device=chip_devices[c])
                for c in range(num_chips)
            ]

            # Build flat list of `(chip, lo, hi, slice_shape, obj_path, nbytes, sha256)` tasks
            tasks: list[tuple[int, int, int, tuple[int, ...], str, int, str]] = []
            for ch in m["chunks"]:
                lo = int(ch["start"])
                hi = int(ch["end"])
                slice_shape = tuple(int(d) for d in ch["slice_shape"])
                for obj in ch["objects"]:
                    tasks.append(
                        (
                            int(obj["chip"]),
                            lo,
                            hi,
                            slice_shape,
                            str(obj["path"]),
                            int(obj["nbytes"]),
                            str(obj.get("sha256", "")),
                        )
                    )

            tensor_bytes = 0

            if shm_fetcher is not None:
                stream_items = [
                    (
                        t_item,
                        _join_prefix(prefix, t_item[4]),
                        t_item[5],
                        t_item[6] if verify_sha256 else "",
                    )
                    for t_item in tasks
                ]

                def _on_chunk_ready(
                    t_item: tuple[int, int, int, tuple[int, ...], str, int, str],
                    mv: memoryview,
                    nbytes: int,
                ) -> None:
                    nonlocal tensor_bytes
                    c, lo, _hi, slice_shape, _obj_path, _nb, _sha = t_item
                    tensor_bytes += nbytes
                    host_np = _raw_bytes_to_host_np(mv, slice_shape, dtype_name)
                    if chip_devices[c].platform == "cpu":
                        host_np = host_np.copy()
                    dev_slice = jax.device_put(host_np, chip_devices[c])
                    dev_slice.block_until_ready()
                    dev_lo = jax.device_put(np.int32(lo), chip_devices[c])
                    upd_fn = _get_slice_update_jit(
                        (1,) + per_chip_shape,
                        tuple(int(d) for d in host_np.shape),
                        dtype_name,
                        orig_last,
                    )
                    chip_bufs[c] = upd_fn(chip_bufs[c], dev_slice, dev_lo)
                    del host_np, dev_slice, dev_lo

                shm_fetcher.stream_objects(stream_items, _on_chunk_ready)
            else:
                def _fetch_chunk(obj_path: str, nbytes: int, expected_sha: str) -> bytearray:
                    raw = _read_object_bytes(prefix, obj_path, nbytes, max_workers=range_workers_per_chunk)
                    if verify_sha256 and expected_sha:
                        got = hashlib.sha256(raw).hexdigest()
                        if got != expected_sha:
                            raise IOError(f"SHA-256 mismatch for {obj_path}: {got} != {expected_sha}")
                    return raw

                inflight: deque[tuple[Future[bytearray], tuple[int, int, int, tuple[int, ...], str, int, str]]] = deque()
                task_idx = 0

                with ThreadPoolExecutor(max_workers=max(1, max_chunk_workers)) as pool:
                    while task_idx < len(tasks) or inflight:
                        while task_idx < len(tasks) and len(inflight) < max(1, max_prefetch_chunks):
                            t_item = tasks[task_idx]
                            task_idx += 1
                            fut = pool.submit(_fetch_chunk, t_item[4], t_item[5], t_item[6])
                            inflight.append((fut, t_item))

                        fut, t_item = inflight.popleft()
                        c, lo, _hi, slice_shape, _obj_path, nbytes, _sha = t_item
                        raw_buf = fut.result()
                        tensor_bytes += nbytes
                        host_np = _raw_bytes_to_host_np(raw_buf, slice_shape, dtype_name)
                        dev_slice = jax.device_put(host_np, chip_devices[c])
                        dev_lo = jax.device_put(np.int32(lo), chip_devices[c])
                        upd_fn = _get_slice_update_jit(
                            (1,) + per_chip_shape,
                            tuple(int(d) for d in host_np.shape),
                            dtype_name,
                            orig_last,
                        )
                        chip_bufs[c] = upd_fn(chip_bufs[c], dev_slice, dev_lo)
                        del raw_buf, host_np, dev_slice, dev_lo

            # Synchronize this tensor's writes before dropping temp buffers
            for b in chip_bufs:
                b.block_until_ready()
            if sharding_tp is not None:
                arrays_by_name[name] = jax.make_array_from_single_device_arrays(
                    (num_chips,) + per_chip_shape, sharding_tp, chip_bufs
                )
            else:
                arrays_by_name[name] = jnp.concatenate(chip_bufs, axis=0)
            bytes_loaded += tensor_bytes
            dt_t = max(time.perf_counter() - t_tensor, 1e-6)
            print(
                f"[ckpt_load] Loaded {name}: {tensor_bytes / 1e9:.2f} GB in {dt_t:.1f}s "
                f"({tensor_bytes / 1e6 / dt_t:.1f} MB/s)",
                flush=True,
            )

        # 2. Fetch all per-chip small-tensor bundles in parallel and place onto devices
        bundle_raws: list[bytearray] = [bytearray() for _ in range(num_chips)]
        if shm_fetcher is not None:
            b_items = [
                (
                    int(bf["chip"]),
                    _join_prefix(prefix, str(bf["path"])),
                    int(bf["nbytes"]),
                    str(bf.get("sha256", "")) if verify_sha256 else "",
                )
                for bf in bundle_files
            ]

            def _on_bundle_ready(chip_idx: int, mv: memoryview, nbytes: int) -> None:
                nonlocal bytes_loaded
                bundle_raws[chip_idx] = bytearray(mv[:nbytes])
                bytes_loaded += nbytes

            shm_fetcher.stream_objects(b_items, _on_bundle_ready)
        else:
            with ThreadPoolExecutor(max_workers=num_chips) as pool:
                b_futs = [
                    pool.submit(
                        _read_object_bytes,
                        prefix,
                        str(bf["path"]),
                        int(bf["nbytes"]),
                        max_workers=max(4, max_chunk_workers // max(1, num_chips)),
                    )
                    for bf in bundle_files
                ]
                bundle_raws = [f.result() for f in b_futs]

            for bf, raw in zip(bundle_files, bundle_raws):
                bytes_loaded += len(raw)
                if verify_sha256 and bf.get("sha256"):
                    got = hashlib.sha256(raw).hexdigest()
                    if got != bf["sha256"]:
                        raise IOError(f"SHA-256 mismatch for {bf['path']}: {got} != {bf['sha256']}")
    finally:
        if shm_fetcher is not None:
            shm_fetcher.close()

    for m in tensors_meta:
        name = str(m["name"])
        if not _wanted(name):
            continue
        if not m.get("present", True):
            arrays_by_name[name] = None
            continue
        if m.get("storage") != "bundle":
            continue
        per_chip_shape = tuple(int(d) for d in m["per_chip_shape"])
        dtype_name = str(m["dtype"])
        nbytes_pc = int(m["nbytes_per_chip"])
        offsets = [int(o) for o in m["offsets_by_chip"]]
        orig_last = per_chip_shape[-1] if per_chip_shape else 1
        dev_shards: list[jax.Array] = []
        for c in range(num_chips):
            mv = memoryview(bundle_raws[c])[offsets[c] : offsets[c] + nbytes_pc]
            host_np = _raw_bytes_to_host_np(mv, per_chip_shape, dtype_name)
            dev_shards.append(_put_small_shard_on_device(host_np, dtype_name, orig_last, chip_devices[c]))
        if sharding_tp is not None:
            arrays_by_name[name] = jax.make_array_from_single_device_arrays(
                (num_chips,) + per_chip_shape, sharding_tp, dev_shards
            )
        else:
            arrays_by_name[name] = jnp.concatenate(dev_shards, axis=0)

    bundle_raws.clear()
    weights, dspark_w = _reconstruct_pytrees(arrays_by_name, manifest, load_dspark=load_dspark)

    elapsed = max(time.perf_counter() - t0, 1e-6)
    tp_mb_s = (bytes_loaded / 1e6) / elapsed
    print(
        f"[ckpt_load] Loaded {CHECKPOINT_FORMAT_VERSION} from {prefix}: "
        f"{bytes_loaded / 1e9:.2f} GB in {elapsed:.1f}s ({tp_mb_s:.1f} MB/s)",
        flush=True,
    )
    return (
        weights,
        dspark_w,
        tok_out_path,
        CheckpointLoadReport(
            prefix=prefix,
            format_version=CHECKPOINT_FORMAT_VERSION,
            num_chips=num_chips,
            total_bytes=bytes_loaded,
            elapsed_seconds=elapsed,
            throughput_mb_s=tp_mb_s,
        ),
    )


# ---------------------------------------------------------------------------
# Optional Warm JAX Compile Cache Archive Sync (`jax_compile_cache.tar.gz`)
# ---------------------------------------------------------------------------
def _runtime_compile_cache_fingerprint() -> dict[str, Any]:
    libtpu_ver = "unknown"
    try:
        import importlib.metadata
        libtpu_ver = importlib.metadata.version("libtpu")
    except Exception:
        pass
    devs = jax.devices()
    return {
        "jax_version": str(getattr(jax, "__version__", "unknown")),
        "libtpu_version": libtpu_ver,
        "num_devices": len(devs),
        "device_kind": str(getattr(devs[0], "device_kind", "unknown")) if devs else "unknown",
    }


def upload_compile_cache_to_checkpoint(cache_dir: str | Path, prefix: str) -> dict[str, Any]:
    """Archive `cache_dir` (`jax_compilation_cache_dir`) into `<prefix>/jax_compile_cache.tar.gz`."""
    cdir = Path(cache_dir).expanduser()
    if not cdir.is_dir():
        raise FileNotFoundError(f"JAX compile cache directory not found: {cdir}")
    t0 = time.perf_counter()
    buf = io.BytesIO()
    n_files = 0
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1) as tf:
        for p in sorted(cdir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(cdir)))
                n_files += 1
    archive_bytes = buf.getvalue()
    sha = hashlib.sha256(archive_bytes).hexdigest()
    _write_object(prefix, COMPILE_CACHE_ARCHIVE_NAME, archive_bytes, content_type="application/gzip")
    meta = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprint": _runtime_compile_cache_fingerprint(),
        "num_files": n_files,
        "archive_bytes": len(archive_bytes),
        "sha256": sha,
    }
    _write_object(
        prefix,
        COMPILE_CACHE_META_NAME,
        json.dumps(meta, indent=2, sort_keys=True).encode("utf-8"),
        content_type="application/json",
    )
    dt = max(time.perf_counter() - t0, 1e-6)
    print(
        f"[ckpt_cache] Uploaded JAX compile cache ({n_files} files, {len(archive_bytes) / 1e6:.1f} MB) "
        f"to {prefix} in {dt:.1f}s",
        flush=True,
    )
    return meta


def maybe_restore_compile_cache_from_checkpoint(prefix: str, cache_dir: str | Path) -> bool:
    """Restore `<prefix>/jax_compile_cache.tar.gz` into `cache_dir` if empty and runtime matches."""
    cdir = Path(cache_dir).expanduser()
    cdir.mkdir(parents=True, exist_ok=True)
    if any(cdir.iterdir()):
        return False
    try:
        meta_raw = _read_small_object(prefix, COMPILE_CACHE_META_NAME, timeout_s=10.0)
        meta = json.loads(meta_raw.decode("utf-8"))
    except Exception:
        return False

    cur_fp = _runtime_compile_cache_fingerprint()
    saved_fp = meta.get("fingerprint") or {}
    if saved_fp != cur_fp:
        print(
            f"[ckpt_cache] Skipping remote JAX compile cache (fingerprint mismatch: "
            f"saved={saved_fp} vs cur={cur_fp})",
            flush=True,
        )
        return False

    t0 = time.perf_counter()
    archive_bytes = int(meta["archive_bytes"])
    raw = _read_object_bytes(prefix, COMPILE_CACHE_ARCHIVE_NAME, archive_bytes, max_workers=8)
    expected_sha = str(meta.get("sha256") or "")
    if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
        print("[ckpt_cache] Skipping remote JAX compile cache (SHA-256 mismatch)", flush=True)
        return False

    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for member in tf.getmembers():
            member_path = (cdir / member.name).resolve()
            if not str(member_path).startswith(str(cdir.resolve())):
                raise ValueError(f"Unsafe path in compile cache tarball: {member.name!r}")
        try:
            tf.extractall(path=cdir, filter="data")
        except TypeError:
            tf.extractall(path=cdir)
    dt = max(time.perf_counter() - t0, 1e-6)
    print(
        f"[ckpt_cache] Restored warm JAX compile cache ({meta.get('num_files')} files, "
        f"{len(raw) / 1e6:.1f} MB) in {dt:.1f}s",
        flush=True,
    )
    return True


def compute_weights_digest(
    weights: Inkling2WeightsV3,
    dspark_weights: TunedDSparkWeightsV3 | None = None,
) -> dict[str, Any]:
    """Compute a zero-HBM-spike per-leaf bit-sensitive fingerprint across all chips.

    Reduces chunk-by-chunk along axis 0 per chip so even 45 GiB `jnp.int4` MoE arrays never
    materialize an expanded `int32` copy in HBM3.
    """
    num_chips = int(weights.token_embd.shape[0])
    leaves = _iter_named_leaves(weights, dspark_weights)
    out: dict[str, Any] = {}

    @jax.jit
    def _reduce_i4(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        xi = x.astype(jnp.int32)
        return jnp.sum(xi, dtype=jnp.int32), jnp.sum(xi * xi, dtype=jnp.int32)

    @jax.jit
    def _reduce_bf16(x: jax.Array) -> jax.Array:
        return jnp.sum(lax.bitcast_convert_type(x, jnp.uint16).astype(jnp.uint32), dtype=jnp.uint32)

    @jax.jit
    def _reduce_f32(x: jax.Array) -> jax.Array:
        return jnp.sum(lax.bitcast_convert_type(x, jnp.uint32), dtype=jnp.uint32)

    @jax.jit
    def _reduce_int(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        xi = x.astype(jnp.int32)
        return jnp.sum(xi, dtype=jnp.int32), jnp.sum(xi * xi, dtype=jnp.int32)

    @jax.jit
    def _reduce_i4_loop(shard: jax.Array) -> tuple[jax.Array, jax.Array]:
        def _body(i: jax.Array, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            a0, a1 = carry
            xi = lax.dynamic_slice_in_dim(shard, i, 1, axis=1).astype(jnp.int32)
            return a0 + jnp.sum(xi, dtype=jnp.int32), a1 + jnp.sum(xi * xi, dtype=jnp.int32)
        return lax.fori_loop(0, shard.shape[1], _body, (jnp.int32(0), jnp.int32(0)))

    @jax.jit
    def _reduce_bf16_loop(shard: jax.Array) -> jax.Array:
        def _body(i: jax.Array, acc: jax.Array) -> jax.Array:
            sl = lax.dynamic_slice_in_dim(shard, i, 1, axis=1)
            return acc + jnp.sum(lax.bitcast_convert_type(sl, jnp.uint16).astype(jnp.uint32), dtype=jnp.uint32)
        return lax.fori_loop(0, shard.shape[1], _body, jnp.uint32(0))

    @jax.jit
    def _reduce_f32_loop(shard: jax.Array) -> jax.Array:
        def _body(i: jax.Array, acc: jax.Array) -> jax.Array:
            sl = lax.dynamic_slice_in_dim(shard, i, 1, axis=1)
            return acc + jnp.sum(lax.bitcast_convert_type(sl, jnp.uint32), dtype=jnp.uint32)
        return lax.fori_loop(0, shard.shape[1], _body, jnp.uint32(0))

    @jax.jit
    def _reduce_int_loop(shard: jax.Array) -> tuple[jax.Array, jax.Array]:
        def _body(i: jax.Array, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            a0, a1 = carry
            xi = lax.dynamic_slice_in_dim(shard, i, 1, axis=1).astype(jnp.int32)
            return a0 + jnp.sum(xi, dtype=jnp.int32), a1 + jnp.sum(xi * xi, dtype=jnp.int32)
        return lax.fori_loop(0, shard.shape[1], _body, (jnp.int32(0), jnp.int32(0)))

    for name, arr in leaves:
        if arr is None:
            out[name] = None
            continue
        dt_name = _dtype_to_name(arr.dtype)
        shards = _get_per_chip_shards(arr, num_chips)
        chip_stats: list[list[int]] = []
        for s in shards:
            use_loop = (s.ndim >= 4 and s.size > 64_000_000)
            if dt_name == "int4":
                r0, r1 = _reduce_i4_loop(s) if use_loop else _reduce_i4(s)
                chip_stats.append([int(r0) & 0xFFFFFFFF, int(r1) & 0xFFFFFFFF])
            elif dt_name == "bfloat16":
                r0 = _reduce_bf16_loop(s) if use_loop else _reduce_bf16(s)
                chip_stats.append([int(r0) & 0xFFFFFFFF, 0])
            elif dt_name == "float32":
                r0 = _reduce_f32_loop(s) if use_loop else _reduce_f32(s)
                chip_stats.append([int(r0) & 0xFFFFFFFF, 0])
            else:
                r0, r1 = _reduce_int_loop(s) if use_loop else _reduce_int(s)
                chip_stats.append([int(r0) & 0xFFFFFFFF, int(r1) & 0xFFFFFFFF])
        out[name] = {
            "shape": list(arr.shape),
            "dtype": dt_name,
            "chip_stats": chip_stats,
        }
    return {
        "leaves": out,
        "main_scalars": {f: getattr(weights, f) for f in _MAIN_SCALAR_FIELDS},
        "dspark_scalars": (
            {f: getattr(dspark_weights, f) for f in _DSPARK_SCALAR_FIELDS}
            if dspark_weights is not None
            else None
        ),
    }


def verify_weights_exact_parity(
    ref_weights: Inkling2WeightsV3,
    cand_weights: Inkling2WeightsV3,
    *,
    ref_dspark: TunedDSparkWeightsV3 | None = None,
    cand_dspark: TunedDSparkWeightsV3 | None = None,
) -> dict[str, Any]:
    """Assert 100% bit-exact parity across every leaf of `Inkling2WeightsV3` (+ optional DSpark)."""
    ref_leaves = dict(_iter_named_leaves(ref_weights, ref_dspark))
    cand_leaves = dict(_iter_named_leaves(cand_weights, cand_dspark))
    if set(ref_leaves.keys()) != set(cand_leaves.keys()):
        raise AssertionError(f"Leaf key mismatch: {set(ref_leaves) ^ set(cand_leaves)}")

    checked = 0
    for name, a in ref_leaves.items():
        b = cand_leaves[name]
        if a is None or b is None:
            if a is not b:
                raise AssertionError(f"Null mismatch on {name}: {a is None} vs {b is None}")
            continue
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f"Shape/dtype mismatch on {name}: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
        if not bool(jnp.all(a == b)):
            diff = jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32)))
            raise AssertionError(f"Value mismatch on {name}: max_abs_diff={float(diff)}")
        checked += 1

    for f in _MAIN_SCALAR_FIELDS:
        if getattr(ref_weights, f) != getattr(cand_weights, f):
            raise AssertionError(f"Scalar mismatch main.{f}: {getattr(ref_weights, f)} != {getattr(cand_weights, f)}")
    if ref_dspark is not None and cand_dspark is not None:
        for f in _DSPARK_SCALAR_FIELDS:
            if getattr(ref_dspark, f) != getattr(cand_dspark, f):
                raise AssertionError(f"Scalar mismatch dspark.{f}: {getattr(ref_dspark, f)} != {getattr(cand_dspark, f)}")
    return {"exact_match": True, "checked_leaves": checked}


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "COMPILE_CACHE_ARCHIVE_NAME",
    "COMPILE_CACHE_META_NAME",
    "CheckpointLoadReport",
    "CheckpointSaveReport",
    "MANIFEST_FILENAME",
    "TOKENIZER_FILENAME",
    "compute_weights_digest",
    "is_sharded_checkpoint_source",
    "load_sharded_checkpoint",
    "maybe_restore_compile_cache_from_checkpoint",
    "pack_int4_to_u8_jax",
    "save_sharded_checkpoint",
    "unpack_u8_to_int4_jax",
    "upload_compile_cache_to_checkpoint",
    "verify_weights_exact_parity",
]
