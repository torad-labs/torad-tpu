"""Zero-Disk Cloudflare R2 (`packs.torad.ai`) -> 4-Chip TPU v5p-8 Streaming Weight Loader (v3).

Streams the 283.5 GiB abliterated Inkling 2 Small GGUF (`Q3_K_M-imatrix`) over 64 parallel
HTTP Range connections (~717 MB/s -> ~6.6 min, **0 bytes GGUF written to disk**) with 1-layer
background lookahead prefetch, dequantizing GGML blocks (`Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) and
quantizing experts directly on the 4 TPU `v5p` chips into native `jnp.int4` W4A8 (`G=96`,
71.19 GiB/chip) + fused `W8A8` dense & replicated `BF16` router (`1.10 GiB/chip`) + vocab-sharded
`BF16` embeddings / `W8A8` LM head (`0.65 GiB/chip`).

Also downloads & loads the 4.28 GiB Claude-Code-tuned DSpark 5-layer drafter GGUF into fused
`W8A8` 5-layer linears + `BF16` FP64-folded Markov head on TP=4 (`0.50 GiB/chip`).

Total per-chip HBM3 footprint on 4-chip TPU `v5p-8` (95.73 GiB/chip usable):
  - 48L MoE W4A8 (`G=96`, 96 local experts/chip):      71.19 GiB/chip
  - 48L Fused Dense W8A8 + Norms + Rep BF16 Router:     1.10 GiB/chip
  - Vocab-sharded Token Embed (BF16) + LM Head (W8A8):  0.65 GiB/chip
  - Tuned 5L DSpark (Fused W8A8) + Markov Head (BF16):  0.50 GiB/chip
  - Total weights:                                     73.44 GiB/chip
  - Free HBM3 for 291K KV cache + XLA buffers:         22.29 GiB/chip (89.2 GiB cluster!)
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import http.client
import json
import math
from pathlib import Path
import ssl
import struct
import threading
import time
from typing import Any, Callable, NamedTuple
from urllib.parse import quote, urlparse
import urllib.request

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from torad_tpu.kernels.moe.w3_layout import MixedW3W4TP4ExpertWeights
from torad_tpu.kernels.moe.w4a8_layout import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8ExpertWeights,
    W4A8TP4ExpertWeights,
    pack_tp4_gu_weights_jax,
    pad_w4a8_scales_to_8,
    quantize_w4a8_jax,
    quantize_w8a8_dense_jax,
    w4a8_padded_num_groups,
)
from torad_tpu.kernels.primitives.fused import (
    pack_glob_kv_dyn_np,
    pack_glob_qgrs_np,
    pack_swa_qkvgrs_np,
)
from torad_tpu.models.inkling2_small.loader.ggml_dequant import (
    GGMLType,
    GGML_TYPE_INFO,
    _Q3_K_DTYPE,
    _Q4_K_DTYPE,
    _Q5_K_DTYPE,
    _Q6_K_DTYPE,
    dequantize_tensor,
    ggml_row_nbytes,
    ggml_tensor_nbytes,
)
from torad_tpu.kernels.moe.placement import (
    IDENTITY_EXPERT_PERMUTATION_SHA256,
    resolve_expert_permutation,
)

# Verified Cloudflare R2 public pack URLs (abliterated Inkling 2 Small + Claude-Code-tuned DSpark)
ABLITERATED_MAIN_GGUF_URL = (
    "https://packs.torad.ai/packs/afb72c67dad0c1c34424de631a9290595b6d1db55e346c001fc38db3efc59e2d.gguf"
)
TUNED_DSPARK_GGUF_URL = (
    "https://packs.torad.ai/packs/6b33335f190d39ffb57ce04a13ffeb11c6b162dfb55f0bfec037aab1ff27e7fa.gguf"
)
TOKENIZER_JSON_URL = (
    "https://huggingface.co/thinkingmachines/Inkling-2-Small/resolve/main/tokenizer.json"
)
# Non-urllib User-Agent required by Cloudflare WAF on packs.torad.ai
DEFAULT_USER_AGENT = "curl/8.5.0"


# ---------------------------------------------------------------------------
# HTTP Range Client & GGUF Header Parser
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RemoteTensorInfo:
    name: str
    dims_gguf: tuple[int, ...]   # inner-first [ne0, ne1, ...]
    shape_np: tuple[int, ...]    # NumPy C-order (..., ne1, ne0)
    ggml_type: int
    rel_offset: int
    abs_offset: int
    nbytes: int


@dataclass(frozen=True)
class RemoteGGUFIndex:
    source: str                  # HTTP URL or local file path
    is_url: bool
    data_start: int
    metadata: dict[str, Any]
    tensors: dict[str, RemoteTensorInfo]


_TLS_LOCAL = threading.local()
_SSL_CTX = ssl.create_default_context()
_GCE_METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
)
_GCS_TOKEN_LOCK = threading.Lock()
_GCS_TOKEN_VAL = ""
_GCS_TOKEN_EXP = 0.0


def _normalize_remote_url(source: str) -> str:
    """Translate `gs://bucket/object` into a GCS JSON API media HTTPS URL."""
    if source.startswith("gs://"):
        rest = source[len("gs://") :]
        bucket, sep, obj = rest.partition("/")
        if not bucket or not sep or not obj:
            raise ValueError(f"Invalid GCS URI: {source!r}")
        return (
            f"https://storage.googleapis.com/storage/v1/b/{quote(bucket, safe='')}"
            f"/o/{quote(obj, safe='')}?alt=media"
        )
    return source


def _is_remote_source(source: str) -> bool:
    return source.startswith("http://") or source.startswith("https://") or source.startswith("gs://")


def _get_gcs_bearer_token(*, force_refresh: bool = False) -> str | None:
    """Fetch & cache a GCE VM metadata service-account bearer token (zero personal logins)."""
    global _GCS_TOKEN_VAL, _GCS_TOKEN_EXP
    now = time.monotonic()
    if not force_refresh and _GCS_TOKEN_VAL and now < _GCS_TOKEN_EXP - 120.0:
        return _GCS_TOKEN_VAL
    with _GCS_TOKEN_LOCK:
        now = time.monotonic()
        if not force_refresh and _GCS_TOKEN_VAL and now < _GCS_TOKEN_EXP - 120.0:
            return _GCS_TOKEN_VAL
        try:
            req = urllib.request.Request(_GCE_METADATA_TOKEN_URL, headers={"Metadata-Flavor": "Google"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            _GCS_TOKEN_VAL = str(data["access_token"])
            _GCS_TOKEN_EXP = now + float(data.get("expires_in", 3000))
            return _GCS_TOKEN_VAL
        except Exception:
            return None


def _extra_auth_headers(host: str, *, force_refresh: bool = False) -> dict[str, str]:
    if host.endswith("storage.googleapis.com"):
        tok = _get_gcs_bearer_token(force_refresh=force_refresh)
        if tok:
            return {"Authorization": f"Bearer {tok}"}
    return {}


def _get_thread_conn(scheme: str, host: str, port: int, *, force_new: bool = False) -> http.client.HTTPConnection:
    """Thread-local persistent keep-alive HTTP(S) connection (avoids 19K fresh TLS handshakes)."""
    key = (scheme, host, port)
    conns: dict[tuple[str, str, int], http.client.HTTPConnection] = getattr(_TLS_LOCAL, "conns", {})
    if not hasattr(_TLS_LOCAL, "conns"):
        _TLS_LOCAL.conns = conns
    conn = conns.get(key)
    if force_new and conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        conn = None
    if conn is None:
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=10.0, context=_SSL_CTX)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
        conns[key] = conn
    return conn


def _http_fetch_range(
    url: str,
    start: int,
    end_inclusive: int,
    *,
    retries: int = 8,
    max_chunk_seconds: float = 15.0,
) -> bytes:
    """Fetch exact inclusive byte range `[start, end_inclusive]` via persistent keep-alive HTTPS
    with a hard wall-clock deadline so slow Cloudflare edge trickle connections are dropped & retried!
    """
    expected = end_inclusive - start + 1
    norm_url = _normalize_remote_url(url)
    parsed = urlparse(norm_url)
    scheme = parsed.scheme or "https"
    host = parsed.hostname or ""
    port = parsed.port or (443 if scheme == "https" else 80)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")

    last_err: Exception | None = None
    force_new = False
    force_refresh_auth = False
    for attempt in range(retries):
        t0 = time.perf_counter()
        conn = _get_thread_conn(scheme, host, port, force_new=force_new)
        force_new = False
        headers = {
            "Host": host,
            "User-Agent": DEFAULT_USER_AGENT,
            "Range": f"bytes={start}-{end_inclusive}",
            "Connection": "keep-alive",
        }
        headers.update(_extra_auth_headers(host, force_refresh=force_refresh_auth))
        force_refresh_auth = False
        try:
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            if resp.status == 200 and start:
                conn.close()
                raise ValueError(f"HTTP 200 ignored non-zero range {start}-{end_inclusive}")
            if resp.status not in (200, 206):
                status = resp.status
                resp.read()
                if status == 401 and host.endswith("storage.googleapis.com"):
                    force_refresh_auth = True
                    force_new = True
                    continue
                if status in (301, 302, 303, 307, 308) and resp.getheader("Location"):
                    # Follow redirect (e.g. HuggingFace CDN) via urllib fallback
                    req = urllib.request.Request(
                        norm_url, headers={"User-Agent": DEFAULT_USER_AGENT, "Range": f"bytes={start}-{end_inclusive}"}
                    )
                    with urllib.request.urlopen(req, timeout=20) as ur:
                        if ur.status == 200 and start:
                            raise ValueError(f"HTTP 200 ignored non-zero range {start}-{end_inclusive}")
                        data = ur.read(expected + 1)
                    if len(data) == expected:
                        return data
                    raise IOError(f"Short redirect range read: {len(data)} != {expected}")
                raise IOError(f"HTTP {status} for Range {start}-{end_inclusive}")

            # Read in 256 KiB slices checking wall-clock deadline to immediately kill slow trickle sockets!
            buf = bytearray(expected)
            mv = memoryview(buf)
            got = 0
            while got < expected:
                if (time.perf_counter() - t0) > max_chunk_seconds:
                    raise TimeoutError(
                        f"Slow stream ({got/1e6:.1f}/{expected/1e6:.1f} MB in {time.perf_counter()-t0:.1f}s); dropping socket"
                    )
                step = min(262144, expected - got)
                piece = resp.read(step)
                if not piece:
                    break
                mv[got : got + len(piece)] = piece
                got += len(piece)
            if got == expected:
                return bytes(buf)
            raise IOError(f"Short HTTP range read: got {got} B, expected {expected} B")
        except ValueError:
            raise
        except Exception as exc:
            last_err = exc
            force_new = True
            # Drop the bad/trickling socket right away and retry quickly
            time.sleep(min(0.2 * (attempt + 1), 2.0))
    raise RuntimeError(f"Failed HTTP Range {start}-{end_inclusive} from {url}: {last_err}")


_HTTP_POOL_LOCK = threading.Lock()
_HTTP_POOL: ThreadPoolExecutor | None = None


def _get_http_pool(max_workers: int = 48) -> ThreadPoolExecutor:
    global _HTTP_POOL
    with _HTTP_POOL_LOCK:
        if _HTTP_POOL is None:
            _HTTP_POOL = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="r2-http")
        return _HTTP_POOL


def fetch_bytes_parallel(
    source: str,
    is_url: bool,
    start: int,
    nbytes: int,
    *,
    max_workers: int = 48,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> bytearray:
    """Fetch `[start, start + nbytes)` from URL (persistent keep-alive HTTPS pool) or local file."""
    if not is_url:
        out = bytearray(nbytes)
        with open(source, "rb") as f:
            f.seek(start)
            mv = memoryview(out)
            pos = 0
            while pos < nbytes:
                n = f.readinto(mv[pos:])
                if not n:
                    raise EOFError(f"Unexpected EOF reading {source} at {start + pos}")
                pos += n
        return out

    if nbytes <= chunk_bytes:
        return bytearray(_http_fetch_range(source, start, start + nbytes - 1))

    out = bytearray(nbytes)
    n_chunks = (nbytes + chunk_bytes - 1) // chunk_bytes

    def _get(idx: int) -> tuple[int, bytes]:
        c_off = idx * chunk_bytes
        c_len = min(chunk_bytes, nbytes - c_off)
        return c_off, _http_fetch_range(source, start + c_off, start + c_off + c_len - 1)

    pool = _get_http_pool(max_workers=max_workers)
    futs = [pool.submit(_get, idx) for idx in range(n_chunks)]
    for fut in futs:
        c_off, chunk = fut.result()
        out[c_off : c_off + len(chunk)] = chunk
    return out


def parse_gguf_index(source: str, *, header_probe_bytes: int = 32 * 1024 * 1024) -> RemoteGGUFIndex:
    """Parse full GGUF v3 metadata and tensor table from either an HTTPS/GCS URL or local file."""
    is_url = _is_remote_source(source)
    norm_source = _normalize_remote_url(source) if is_url else source
    if not is_url:
        file_size = Path(norm_source).stat().st_size
        probe = min(header_probe_bytes, file_size)
        buf = bytes(fetch_bytes_parallel(norm_source, False, 0, probe))
    else:
        buf = bytes(_http_fetch_range(norm_source, 0, header_probe_bytes - 1))

    if buf[:4] != b"GGUF":
        raise ValueError(f"Invalid GGUF magic {buf[:4]!r} in {source}")
    off = 4
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, off)
    off += 20

    def _ensure(need: int) -> None:
        nonlocal buf
        if off + need > len(buf):
            extra = max(16 * 1024 * 1024, (off + need) - len(buf))
            more = bytes(fetch_bytes_parallel(source, is_url, len(buf), extra))
            buf = buf + more

    def _rd_str() -> str:
        nonlocal off
        _ensure(8)
        n = struct.unpack_from("<Q", buf, off)[0]
        off += 8
        _ensure(n)
        s = buf[off : off + n].decode("utf-8", "replace")
        off += n
        return s

    def _skip_val(vt: int) -> None:
        nonlocal off
        if vt in (0, 1, 7):
            off += 1
        elif vt in (2, 3):
            off += 2
        elif vt in (4, 5, 6):
            off += 4
        elif vt in (10, 11, 12):
            off += 8
        elif vt == 8:
            _rd_str()
        elif vt == 9:
            _ensure(12)
            et, cnt = struct.unpack_from("<IQ", buf, off)
            off += 12
            if et in (0, 1, 7):
                off += cnt
            elif et in (2, 3):
                off += 2 * cnt
            elif et in (4, 5, 6):
                off += 4 * cnt
            elif et in (10, 11, 12):
                off += 8 * cnt
            else:
                for _ in range(cnt):
                    _skip_val(et)
        else:
            raise ValueError(f"Unsupported GGUF metadata type {vt}")

    kvs: dict[str, Any] = {}
    for _ in range(n_kv):
        k = _rd_str()
        _ensure(4)
        vt = struct.unpack_from("<I", buf, off)[0]
        off += 4
        if vt in (4, 5, 6):
            _ensure(4)
            fmt = {4: "<I", 5: "<i", 6: "<f"}[vt]
            kvs[k] = struct.unpack_from(fmt, buf, off)[0]
            off += 4
        elif vt == 8:
            val = _rd_str()
            if len(val) < 256:
                kvs[k] = val
        elif vt in (10, 11, 12):
            _ensure(8)
            fmt = {10: "<Q", 11: "<q", 12: "<d"}[vt]
            kvs[k] = struct.unpack_from(fmt, buf, off)[0]
            off += 8
        elif vt == 7:
            _ensure(1)
            kvs[k] = bool(buf[off])
            off += 1
        elif vt == 9:
            _ensure(12)
            et, cnt = struct.unpack_from("<IQ", buf, off)
            if cnt <= 64 and et in (4, 5, 6, 7):
                sz = 1 if et == 7 else 4
                _ensure(12 + cnt * sz)
                fch = {4: "I", 5: "i", 6: "f", 7: "?"}[et]
                kvs[k] = list(struct.unpack_from(f"<{cnt}{fch}", buf, off + 12))
            _skip_val(vt)
        else:
            _skip_val(vt)

    raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name = _rd_str()
        _ensure(4)
        ndim = struct.unpack_from("<I", buf, off)[0]
        off += 4
        _ensure(8 * ndim + 12)
        dims = tuple(int(x) for x in struct.unpack_from(f"<{ndim}Q", buf, off))
        off += 8 * ndim
        ttype, toff = struct.unpack_from("<IQ", buf, off)
        off += 12
        raw_tensors.append((name, dims, int(ttype), int(toff)))

    align = int(kvs.get("general.alignment", 32))
    data_start = ((off + align - 1) // align) * align

    tensors: dict[str, RemoteTensorInfo] = {}
    for name, dims, ttype, toff in raw_tensors:
        shape_np = tuple(reversed(dims))
        nbytes = ggml_tensor_nbytes(ttype, shape_np)
        tensors[name] = RemoteTensorInfo(
            name=name,
            dims_gguf=dims,
            shape_np=shape_np,
            ggml_type=ttype,
            rel_offset=toff,
            abs_offset=data_start + toff,
            nbytes=nbytes,
        )

    return RemoteGGUFIndex(
        source=source,
        is_url=is_url,
        data_start=data_start,
        metadata=kvs,
        tensors=tensors,
    )


def download_file_parallel(url: str, dst: Path, *, max_workers: int = 32) -> Path:
    """Download a remote file (HTTPS or `gs://`) via parallel Range fetches."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    norm_url = _normalize_remote_url(url)
    host = urlparse(norm_url).hostname or ""
    head_headers = {"User-Agent": DEFAULT_USER_AGENT}
    head_headers.update(_extra_auth_headers(host))
    req = urllib.request.Request(norm_url, method="HEAD", headers=head_headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        total = int(resp.headers["Content-Length"])
    if dst.is_file() and dst.stat().st_size == total:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    t0 = time.perf_counter()
    # Stream in 128 MiB macro-windows to keep RAM bounded
    macro = 128 * 1024 * 1024
    with open(tmp, "wb") as f:
        pos = 0
        while pos < total:
            n = min(macro, total - pos)
            buf = fetch_bytes_parallel(norm_url, True, pos, n, max_workers=max_workers)
            f.write(buf)
            pos += n
    tmp.replace(dst)
    dt = time.perf_counter() - t0
    print(f"Downloaded {dst.name}: {total / 1e6:.1f} MB in {dt:.1f}s ({total / 1e6 / dt:.1f} MB/s)", flush=True)
    return dst


# ---------------------------------------------------------------------------
# Bit-Exact TPU-Accelerated GGML Dequantizers + W4A8 Expert Quantizers
# (Pure uint32 TPU inputs avoid XLA TPU uint8->u32 sub-word fusion window crashes)
# ---------------------------------------------------------------------------
def _u32_to_u8_bytes_jax(x_u32: jax.Array) -> jax.Array:
    """Unpack little-endian `(nb, M)` uint32 -> `(nb, M * 4)` uint32 bytes in `[0, 255]`."""
    shifts = jnp.array([0, 8, 16, 24], dtype=jnp.uint32)
    return ((x_u32[:, :, None] >> shifts[None, None, :]) & jnp.uint32(0xFF)).reshape(
        x_u32.shape[0], x_u32.shape[1] * 4
    )


def _unpack_scales_mins_k4_jax(scales_u32: jax.Array) -> tuple[jax.Array, jax.Array]:
    s = _u32_to_u8_bytes_jax(scales_u32)  # (nb, 12) uint32
    sc_lo = s[:, 0:4] & 63
    mn_lo = s[:, 4:8] & 63
    sc_hi = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)
    mn_hi = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return jnp.concatenate([sc_lo, sc_hi], axis=1), jnp.concatenate([mn_lo, mn_hi], axis=1)


def _dequant_q3_k_jax(
    hmask_u32: jax.Array, qs_u32: jax.Array, scales_u32: jax.Array, d_f32: jax.Array
) -> jax.Array:
    """Bit-exact TPU-accelerated `dequantize_row_q3_K`."""
    nb = d_f32.shape[0]
    sc = _u32_to_u8_bytes_jax(scales_u32)  # (nb, 12)
    s0 = (sc[:, 0:4] & 0x0F) | (((sc[:, 8:12] >> 0) & 0x03) << 4)
    s1 = (sc[:, 4:8] & 0x0F) | (((sc[:, 8:12] >> 2) & 0x03) << 4)
    s2 = ((sc[:, 0:4] >> 4) & 0x0F) | (((sc[:, 8:12] >> 4) & 0x03) << 4)
    s3 = ((sc[:, 4:8] >> 4) & 0x0F) | (((sc[:, 8:12] >> 6) & 0x03) << 4)
    scales_i32 = jnp.concatenate([s0, s1, s2, s3], axis=1).astype(jnp.int32) - 32  # (nb, 16)

    q_u = _u32_to_u8_bytes_jax(qs_u32).reshape(nb, 2, 32)
    hm = _u32_to_u8_bytes_jax(hmask_u32)
    shifts_q = jnp.array([0, 2, 4, 6], dtype=jnp.uint32)[None, None, :, None]
    low2 = (q_u[:, :, None, :] >> shifts_q) & 3
    hm_shifts = jnp.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=jnp.uint32)[None, :, :, None]
    hm_bit = (hm[:, None, None, :] >> hm_shifts) & 1
    q_signed = (low2.astype(jnp.int32) - jnp.where(hm_bit != 0, 0, 4)).reshape(nb, 16, 16)

    dl = d_f32[:, None] * scales_i32.astype(jnp.float32)  # (nb, 16)
    return (dl[:, :, None] * q_signed.astype(jnp.float32)).reshape(nb * 256)


def _dequant_q4_k_jax(
    d_f32: jax.Array, dmin_f32: jax.Array, scales_u32: jax.Array, qs_u32: jax.Array
) -> jax.Array:
    """Bit-exact TPU-accelerated `dequantize_row_q4_K`."""
    nb = d_f32.shape[0]
    sc, mn = _unpack_scales_mins_k4_jax(scales_u32)
    q_u = _u32_to_u8_bytes_jax(qs_u32).reshape(nb, 4, 32)
    q_all = jnp.stack([q_u & 0x0F, q_u >> 4], axis=2).reshape(nb, 8, 32).astype(jnp.float32)
    d_sub = (d_f32[:, None] * sc.astype(jnp.float32))[:, :, None]
    m_sub = (dmin_f32[:, None] * mn.astype(jnp.float32))[:, :, None]
    return (d_sub * q_all - m_sub).reshape(nb * 256)


def _dequant_q5_k_jax(
    d_f32: jax.Array,
    dmin_f32: jax.Array,
    scales_u32: jax.Array,
    qh_u32: jax.Array,
    qs_u32: jax.Array,
) -> jax.Array:
    """Bit-exact TPU-accelerated `dequantize_row_q5_K`."""
    nb = d_f32.shape[0]
    sc, mn = _unpack_scales_mins_k4_jax(scales_u32)
    ql = _u32_to_u8_bytes_jax(qs_u32).reshape(nb, 4, 32)
    q_lo4 = jnp.stack([ql & 0x0F, ql >> 4], axis=2).reshape(nb, 8, 32)
    qh = _u32_to_u8_bytes_jax(qh_u32)
    shifts = jnp.arange(8, dtype=jnp.uint32)[None, :, None]
    q_hi1 = ((qh[:, None, :] >> shifts) & 1) << 4
    q5 = (q_lo4 + q_hi1).astype(jnp.float32)
    d_sub = (d_f32[:, None] * sc.astype(jnp.float32))[:, :, None]
    m_sub = (dmin_f32[:, None] * mn.astype(jnp.float32))[:, :, None]
    return (d_sub * q5 - m_sub).reshape(nb * 256)


def _dequant_q6_k_jax(
    ql_u32: jax.Array, qh_u32: jax.Array, scales_u32: jax.Array, d_f32: jax.Array
) -> jax.Array:
    """Bit-exact TPU-accelerated `dequantize_row_q6_K`."""
    nb = d_f32.shape[0]
    ql_r = _u32_to_u8_bytes_jax(ql_u32).reshape(nb, 2, 64)
    ql_a, ql_b = ql_r[:, :, 0:32], ql_r[:, :, 32:64]
    qh_r = _u32_to_u8_bytes_jax(qh_u32).reshape(nb, 2, 32)
    # Sign-extend 8-bit signed scales via (b ^ 128) - 128
    sc_u = _u32_to_u8_bytes_jax(scales_u32).astype(jnp.int32)
    scales_i32 = (sc_u ^ 128) - 128
    q1 = ((ql_a & 0x0F) | (((qh_r >> 0) & 3) << 4)).astype(jnp.int32) - 32
    q2 = ((ql_b & 0x0F) | (((qh_r >> 2) & 3) << 4)).astype(jnp.int32) - 32
    q3 = ((ql_a >> 4) | (((qh_r >> 4) & 3) << 4)).astype(jnp.int32) - 32
    q4 = ((ql_b >> 4) | (((qh_r >> 6) & 3) << 4)).astype(jnp.int32) - 32
    q_all = jnp.stack([q1, q2, q3, q4], axis=2).reshape(nb, 16, 16).astype(jnp.float32)
    ds = (d_f32[:, None] * scales_i32.astype(jnp.float32))[:, :, None]
    return (ds * q_all).reshape(nb * 256)


def _as_u32_2d(arr: np.ndarray) -> np.ndarray:
    c = np.ascontiguousarray(arr)
    return c.view("<u4").reshape(c.shape[0], c.shape[1] // 4)


def _split_ggml_blocks_np(raw_bytes: bytes | bytearray | memoryview, ggml_type: int) -> tuple[np.ndarray, ...]:
    """Structured view into raw GGML blocks returning native uint32/f32 arrays for TPU transfer."""
    t = GGMLType(ggml_type)
    mv = memoryview(raw_bytes).cast("B")
    if t == GGMLType.Q3_K:
        b = np.frombuffer(mv, dtype=_Q3_K_DTYPE)
        return (
            _as_u32_2d(b["hmask"]),
            _as_u32_2d(b["qs"]),
            _as_u32_2d(b["scales"]),
            np.ascontiguousarray(b["d"].astype(np.float32)),
        )
    if t == GGMLType.Q4_K:
        b = np.frombuffer(mv, dtype=_Q4_K_DTYPE)
        return (
            np.ascontiguousarray(b["d"].astype(np.float32)),
            np.ascontiguousarray(b["dmin"].astype(np.float32)),
            _as_u32_2d(b["scales"]),
            _as_u32_2d(b["qs"]),
        )
    if t == GGMLType.Q5_K:
        b = np.frombuffer(mv, dtype=_Q5_K_DTYPE)
        return (
            np.ascontiguousarray(b["d"].astype(np.float32)),
            np.ascontiguousarray(b["dmin"].astype(np.float32)),
            _as_u32_2d(b["scales"]),
            _as_u32_2d(b["qh"]),
            _as_u32_2d(b["qs"]),
        )
    if t == GGMLType.Q6_K:
        b = np.frombuffer(mv, dtype=_Q6_K_DTYPE)
        return (
            _as_u32_2d(b["ql"]),
            _as_u32_2d(b["qh"]),
            _as_u32_2d(b["scales"]),
            np.ascontiguousarray(b["d"].astype(np.float32)),
        )
    raise ValueError(f"Unsupported TPU-dequant GGML type: {t}")


def _make_tpu_gate_up_quantizer(ggml_type: int, batch_e: int, inter: int, hidden: int, group_size: int):
    t = GGMLType(ggml_type)

    @jax.jit
    def _fn(*fields):
        if t == GGMLType.Q3_K:
            flat = _dequant_q3_k_jax(*fields)
        elif t == GGMLType.Q4_K:
            flat = _dequant_q4_k_jax(*fields)
        elif t == GGMLType.Q5_K:
            flat = _dequant_q5_k_jax(*fields)
        elif t == GGMLType.Q6_K:
            flat = _dequant_q6_k_jax(*fields)
        else:
            raise ValueError(t)
        w = flat.reshape(batch_e, 2 * inter, hidden)
        # Split [:inter] = gate, [inter:] = up, transpose to (batch_e, hidden, inter)
        w_gate = jnp.swapaxes(w[:, :inter, :], 1, 2)
        w_up = jnp.swapaxes(w[:, inter:, :], 1, 2)
        wg_i4, wg_sc = quantize_w4a8_jax(w_gate, group_size=group_size, pad_scales_to_8=True)
        wu_i4, wu_sc = quantize_w4a8_jax(w_up, group_size=group_size, pad_scales_to_8=True)
        return wg_i4, wg_sc, wu_i4, wu_sc

    return _fn


def _make_tpu_down_quantizer(ggml_type: int, batch_e: int, hidden: int, inter: int, group_size: int):
    t = GGMLType(ggml_type)

    @jax.jit
    def _fn(*fields):
        if t == GGMLType.Q3_K:
            flat = _dequant_q3_k_jax(*fields)
        elif t == GGMLType.Q4_K:
            flat = _dequant_q4_k_jax(*fields)
        elif t == GGMLType.Q5_K:
            flat = _dequant_q5_k_jax(*fields)
        elif t == GGMLType.Q6_K:
            flat = _dequant_q6_k_jax(*fields)
        else:
            raise ValueError(t)
        w = flat.reshape(batch_e, hidden, inter)
        w_dn = jnp.swapaxes(w, 1, 2)  # (batch_e, inter, hidden)
        return quantize_w4a8_jax(w_dn, group_size=group_size, pad_scales_to_8=True)

    return _fn


# ---------------------------------------------------------------------------
# Stacked 4-Chip TPU v5p-8 Model Weight Containers (axis 0 = TP/EP chip rank)
# ---------------------------------------------------------------------------
def _q_i8_np(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-output-column symmetric INT8 quantization on host NumPy `(K, N) -> ((K, N) i8, (N,) f32)`."""
    mat_f32 = mat.astype(np.float32, copy=False)
    amax = np.max(np.abs(mat_f32), axis=0)
    sc = np.maximum(amax / 127.0, 1e-12).astype(np.float32)
    wi8 = np.clip(np.rint(mat_f32 / sc[None, :]), -127.0, 127.0).astype(np.int8)
    return wi8, sc


class StackedSWADenseV3(NamedTuple):
    """40 SWA layers stacked per chip (`leading dims = (num_chips, 40, ...)`)."""
    attn_norm: jax.Array       # (C, 40, D) f32
    attn_res_query: jax.Array  # (C, 40, 1, D) f32
    has_attn_res: jax.Array    # (C, 40) bool
    w_qkvgr_i8: jax.Array      # (C, 40, D, 3840) i8 ([w_q(1536), w_gate(1536), w_k(256), w_v(256), w_rel(192), w_sink])
    w_qkvgr_sc: jax.Array      # (C, 40, 8, 3840) f32 (pre-tiled 8 sublanes -> 0 runtime broadcast!)
    w_sink: jax.Array          # (C, 40, D, 12) bf16
    w_o_i8: jax.Array          # (C, 40, 1536, D) i8
    w_o_sc: jax.Array          # (C, 40, 8, D) f32 (pre-tiled 8 sublanes -> 0 runtime broadcast!)
    q_clip: jax.Array          # (C, 40, 12, 128) f32
    rel_clip: jax.Array        # (C, 40, 12, 16) f32
    rel_bias: jax.Array        # (C, 40, 1024, 16) bf16
    k_conv: jax.Array          # (C, 40, 256, 4) or (C, 40, 8, 256) f32
    v_conv: jax.Array          # (C, 40, 256, 4) or (C, 40, 8, 256) f32
    attn_post_conv: jax.Array  # (C, 40, D, 4) or (C, 40, 8, D) f32
    ffn_post_conv: jax.Array   # (C, 40, D, 4) or (C, 40, 8, D) f32
    ffn_norm: jax.Array        # (C, 40, D) f32
    ffn_res_query: jax.Array   # (C, 40, D) f32
    router_w: jax.Array        # (C, 40, D, E_total=384) bf16 or int8 (replicated -> 0 router ICI!)
    router_bias: jax.Array     # (C, 40, E_total=384) f32
    rel_bias_rev_t: jax.Array | None = None  # (C, 40, 16, 1024) bf16 (reversed-transposed for pltpu.roll -> 8x smaller!)
    router_w_sc: jax.Array | None = None     # (C, 40, E_total=384) f32 per-column INT8 scales when router_w is int8


class StackedGlobalDenseV3(NamedTuple):
    """8 Global layers stacked per chip (`leading dims = (num_chips, 8, ...)`)."""
    attn_q_norm: jax.Array     # (C, 8, D) f32
    attn_k_norm: jax.Array     # (C, 8, D) f32
    attn_v_norm: jax.Array     # (C, 8, D) f32
    attn_res_query: jax.Array  # (C, 8, 3, D) f32
    k_conv_proj: jax.Array     # (C, 8, D, 8) bf16  (2 KV heads x 4 lags, reversed to [t-3..t])
    v_conv_proj: jax.Array     # (C, 8, D, 8) bf16
    w_qgr_i8: jax.Array        # (C, 8, D, 3328) i8 ([w_q(1536), w_gate(1536), w_rel(192), w_sink])
    w_qgr_sc: jax.Array        # (C, 8, 8, 3328) f32 (pre-tiled 8 sublanes -> 0 runtime broadcast!)
    w_k_i8: jax.Array          # (C, 8, D, 256) i8
    w_k_sc: jax.Array          # (C, 8, 256) f32
    w_v_i8: jax.Array          # (C, 8, D, 256) i8
    w_v_sc: jax.Array          # (C, 8, 256) f32
    w_sink: jax.Array          # (C, 8, D, 12) bf16
    w_o_i8: jax.Array          # (C, 8, 1536, D) i8
    w_o_sc: jax.Array          # (C, 8, 8, D) f32 (pre-tiled 8 sublanes -> 0 runtime broadcast!)
    q_clip: jax.Array          # (C, 8, 12, 128) f32
    rel_clip: jax.Array        # (C, 8, 12, 16) f32
    rel_bias: jax.Array        # (C, 8, 1024, 16) bf16
    k_conv: jax.Array          # (C, 8, 256, 4) or (C, 8, 8, 256) f32
    v_conv: jax.Array          # (C, 8, 256, 4) or (C, 8, 8, 256) f32
    attn_post_conv: jax.Array  # (C, 8, D, 4) or (C, 8, 8, D) f32
    ffn_post_conv: jax.Array   # (C, 8, D, 4) or (C, 8, 8, D) f32
    ffn_norm: jax.Array        # (C, 8, D) f32
    ffn_res_query: jax.Array   # (C, 8, D) f32
    router_w: jax.Array        # (C, 8, D, E_total=384) bf16 or int8 (replicated -> 0 router ICI!)
    router_bias: jax.Array     # (C, 8, E_total=384) f32
    router_w_sc: jax.Array | None = None     # (C, 8, E_total=384) f32 per-column INT8 scales when router_w is int8


class Inkling2WeightsV3(NamedTuple):
    """Complete 4-chip TPU v5p-8 sharded weights (`axis 0 = chip rank 0..3`)."""
    token_embd: jax.Array          # (C, V_loc=50256, D) bf16
    token_embd_norm: jax.Array     # (C, D) f32
    output_res_query: jax.Array    # (C, D) f32
    output_norm: jax.Array         # (C, D) f32
    lm_head_i8: jax.Array          # (C, D, V_loc=50256) int8 (W8A8 quantized!)
    lm_head_sc: jax.Array          # (C, V_loc=50256) bf16
    swa: StackedSWADenseV3
    glob: StackedGlobalDenseV3
    moe: W4A8ExpertWeights | W4A8TP4ExpertWeights | MixedW3W4TP4ExpertWeights
    group_size: int
    log_scale_floor: int
    log_scale_alpha: float
    situ_beta: float
    situ_linear_beta: float
    qk_clip: float
    rel_clip: float
    route_scale: float
    final_logit_softcapping: float
    unpadded_vocab_size: int
    expert_permutation_sha256: str = IDENTITY_EXPERT_PERMUTATION_SHA256


class TunedDSparkWeightsV3(NamedTuple):
    """Complete 4-chip TPU v5p-8 sharded Tuned DSpark 5-layer weights (fused W8A8 linears + BF16 Markov head)."""
    fuse_alpha: jax.Array          # (C, 6, 8) f32 (pre-softmaxed along axis -1)
    dflare_norm: jax.Array         # (C, 5, D) f32
    attn_norm: jax.Array           # (C, 5, D) f32
    ffn_norm: jax.Array            # (C, 5, D) f32
    q_norm: jax.Array              # (C, 5, 128) f32
    k_norm: jax.Array              # (C, 5, 128) f32
    k_ctx_norm: jax.Array          # (C, 5, 128) f32
    w_qkv_i8: jax.Array            # (C, 5, D, 2048) i8   ([w_q(1536), w_k(256), w_v(256)])
    w_qkv_sc: jax.Array            # (C, 5, 2048) f32
    w_kv_ctx_i8: jax.Array         # (C, 5, D, 512) i8    ([w_k_ctx(256), w_v_ctx(256)])
    w_kv_ctx_sc: jax.Array         # (C, 5, 512) f32
    w_o_i8: jax.Array              # (C, 5, 1536, D) i8
    w_o_sc: jax.Array              # (C, 5, D) f32
    w_gate_up_i8: jax.Array        # (C, 5, D, 2 * d_ff) i8 ([w_gate(d_ff), w_up(d_ff)])
    w_gate_up_sc: jax.Array        # (C, 5, 2 * d_ff) f32
    w_down_i8: jax.Array           # (C, 5, d_ff, D) i8
    w_down_sc: jax.Array           # (C, 5, D) f32
    dspark_norm: jax.Array         # (C, D) f32
    output_norm: jax.Array         # (C, D) f32
    mask_embd: jax.Array           # (C, D) bf16
    markov_w1: jax.Array           # (C, V, 256) bf16
    joint_proj_step_w: jax.Array   # (C, 512, 768) bf16
    joint_proj_ctx_w: jax.Array    # (C, 9216, 768) bf16
    joint_proj_b: jax.Array        # (C, 768) f32
    fold_w: jax.Array              # (C, 256, V_loc) bf16  (FP64-folded lm_head @ hidden_out_w)
    fold_b: jax.Array              # (C, V_loc) bf16       (FP64-folded lm_head @ hidden_out_b)
    rope_freq_base: float
    final_logit_softcapping: float
    unpadded_vocab_size: int


# ---------------------------------------------------------------------------
# Zero-Disk 4-Chip TPU Streaming Loader for Main Abliterated Inkling 2 Small
# ---------------------------------------------------------------------------
def _put_sharded(arrays_per_chip: list[np.ndarray | jax.Array], mesh: Mesh) -> jax.Array:
    """Place `num_chips` per-chip arrays onto `mesh` as a single `P('tp')`-sharded JAX array."""
    sharding = NamedSharding(mesh, P("tp"))
    dev_arrs = [
        jax.device_put(jnp.expand_dims(jnp.asarray(a), axis=0), dev)
        for a, dev in zip(arrays_per_chip, mesh.devices)
    ]
    return jax.make_array_from_single_device_arrays(
        (len(dev_arrs),) + tuple(arrays_per_chip[0].shape), sharding, dev_arrs
    )


def _put_replicated_stack(arr: np.ndarray | jax.Array, mesh: Mesh) -> jax.Array:
    """Replicate `arr` along axis 0 (`C`) sharded across `mesh`."""
    return _put_sharded([arr for _ in range(len(mesh.devices))], mesh)


_REQUIRED_LAYER_TENSORS = (
    "attn_q.weight",
    "attn_gate.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_rel.weight",
    "attn_sink_proj.weight",
    "attn_output.weight",
    "attn_q_clip.weight",
    "attn_rel_clip.weight",
    "attn_rel_bias.weight",
    "attn_k_conv.weight",
    "attn_v_conv.weight",
    "attn_post_conv.weight",
    "ffn_post_conv.weight",
    "ffn_norm.weight",
    "ffn_res_query.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_up_exps.weight",
    "ffn_down_exps.weight",
)

# SWA (sliding-window) layers: SWA attention norm; attn_res_query is optional (has_attn_res).
_SWA_LAYER_TENSORS = (
    "attn_norm.weight",
)

# Global layers: per-layer K/V input norms, attention residual query and dynamic conv proj.
_GLOBAL_LAYER_TENSORS = (
    "attn_q_inp_norm.weight",
    "attn_k_inp_norm.weight",
    "attn_v_inp_norm.weight",
    "attn_res_query.weight",
    "attn_k_conv_proj.weight",
    "attn_v_conv_proj.weight",
)


def _fetch_layer_bundle(
    index: RemoteGGUFIndex,
    layer_idx: int,
    *,
    max_workers: int = 64,
) -> dict[str, bytearray]:
    """Fetch ALL raw tensor bytes for layer `layer_idx` in one contiguous HTTP Range sweep!

    In Inkling 2 Small GGUFs, all tensors of `blk.<L>.*` sit contiguously on disk/R2 (~6.36 GiB),
    so fetching the single bounding span `[min_off, max_end)` in 64 parallel 16 MiB chunks saturates
    Cloudflare R2 at ~717 MB/s with zero per-tensor HTTP latency!
    """
    prefix = f"blk.{layer_idx}."
    layer_infos = [info for name, info in index.tensors.items() if name.startswith(prefix)]
    if not layer_infos:
        raise KeyError(f"No tensors found for {prefix}")
    span_start = min(i.abs_offset for i in layer_infos)
    span_end = max(i.abs_offset + i.nbytes for i in layer_infos)
    span_bytes = span_end - span_start
    # Safety: if tensors are non-contiguous (>25% gap), fetch individually
    sum_bytes = sum(i.nbytes for i in layer_infos)
    if span_bytes <= int(sum_bytes * 1.25):
        raw_span = fetch_bytes_parallel(
            index.source, index.is_url, span_start, span_bytes, max_workers=max_workers
        )
        mv = memoryview(raw_span)
        out: dict[str, bytearray] = {}
        for info in layer_infos:
            lo = info.abs_offset - span_start
            out[info.name] = bytearray(mv[lo : lo + info.nbytes])
        return out

    out = {}
    for info in layer_infos:
        out[info.name] = fetch_bytes_parallel(
            index.source, index.is_url, info.abs_offset, info.nbytes, max_workers=max_workers
        )
    return out


def permute_gguf_router_weights(
    router_w: np.ndarray,
    router_b: np.ndarray,
    layer_perm: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Permute `(D, E)` router columns and `(E,)` bias so slot `new_e` holds `layer_perm[new_e]`."""
    if layer_perm is None:
        return router_w, router_b
    idx = np.asarray(layer_perm, dtype=np.intp)
    if router_w.ndim != 2 or router_w.shape[1] != idx.shape[0]:
        raise ValueError(
            f"router_w shape {router_w.shape} incompatible with layer_perm shape {idx.shape}"
        )
    if router_b.ndim != 1 or router_b.shape[0] != idx.shape[0]:
        raise ValueError(
            f"router_b shape {router_b.shape} incompatible with layer_perm shape {idx.shape}"
        )
    return np.ascontiguousarray(router_w[:, idx]), np.ascontiguousarray(router_b[idx])


def gather_gguf_permuted_expert_bytes(
    raw_mv: memoryview,
    exp_bytes: int,
    start_e: int,
    count: int,
    layer_perm: np.ndarray | None,
) -> memoryview | bytearray:
    """Return contiguous GGML bytes for logical experts `[start_e : start_e + count]`."""
    if layer_perm is None:
        return raw_mv[start_e * exp_bytes : (start_e + count) * exp_bytes]
    out = bytearray(count * exp_bytes)
    out_mv = memoryview(out)
    try:
        for slot in range(count):
            orig_e = int(layer_perm[start_e + slot])
            out_mv[slot * exp_bytes : (slot + 1) * exp_bytes] = raw_mv[
                orig_e * exp_bytes : (orig_e + 1) * exp_bytes
            ]
    finally:
        out_mv.release()
    return out


def stream_load_inkling2_v3(
    source: str = ABLITERATED_MAIN_GGUF_URL,
    *,
    mesh: Mesh | None = None,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    num_layers_limit: int | None = None,
    max_http_workers: int = 64,
    progress_cb: Callable[[int, int, float, float], None] | None = None,
    moe_sharding: str = "tp4",
    expert_permutation: np.ndarray | str | Path | None = None,
) -> Inkling2WeightsV3:
    """Stream abliterated Inkling 2 Small from R2/local GGUF directly into 4-chip TPU HBM3.

    Zero bytes of the 283.5 GiB GGUF are ever written to disk. Uses 1-layer background lookahead
    prefetch + TPU-accelerated GGML dequantization + in-place `donate_argnums` HBM3 placement.
    Defaults to `moe_sharding="tp4"` (whole-expert `384E x I_loc=576`, `-2.36ms` on `B=1` plain,
    `+0.32 GiB/chip` HBM) when compatible with `(num_chips, inter, group_size)`, falling back cleanly
    to `"ep4"` otherwise.
    """
    t_total = time.perf_counter()
    devices = list(jax.devices())
    num_chips = len(devices)
    if mesh is None:
        mesh = Mesh(np.array(devices), axis_names=("tp",))
    sharding_tp = NamedSharding(mesh, P("tp"))

    index = parse_gguf_index(source)
    md = index.metadata
    num_layers = int(md.get("inkling2.block_count", 48))
    if num_layers_limit is not None:
        num_layers = min(num_layers, num_layers_limit)
    hidden = int(md.get("inkling2.embedding_length", 4608))
    inter = int(md.get("inkling2.expert_feed_forward_length", 2304))
    n_experts = int(md.get("inkling2.expert_count", 384))
    vocab = int(md.get("inkling2.vocab_size", 201024))
    unpadded_vocab = int(md.get("inkling2.vocab_size_unpadded", 200058))
    e_loc = n_experts // num_chips
    v_loc = vocab // num_chips
    swa_pattern = md.get("inkling2.attention.sliding_window_pattern") or [
        ((i + 1) % 6 != 0) for i in range(num_layers)
    ]
    perm_arr, perm_sha = resolve_expert_permutation(
        expert_permutation,
        num_layers=num_layers,
        num_experts=n_experts,
    )
    eff_perm_arr = None if perm_sha == IDENTITY_EXPERT_PERMUTATION_SHA256 else perm_arr

    use_tp4_moe = (
        moe_sharding == "tp4"
        and num_chips == 4
        and (inter % num_chips == 0)
        and ((inter // num_chips) % 64 == 0)
        and ((inter // num_chips) % group_size == 0)
        and (n_experts % num_chips == 0)
    )
    i_loc = inter // num_chips

    perm_note = "" if perm_sha == IDENTITY_EXPERT_PERMUTATION_SHA256 else f", expert_perm={perm_sha[:12]}"
    print(
        f"[r2_loader] Parsed {source.split('/')[-1]}: {num_layers}L, D={hidden}, I={inter}, "
        f"E={n_experts} ({'TP=4 I_loc=' + str(i_loc) if use_tp4_moe else 'EP=4 ' + str(e_loc) + '/chip'}), "
        f"V={vocab} ({v_loc}/chip), "
        f"log_scale_floor={md.get('inkling2.attention.log_scale_floor', 128000)}{perm_note}",
        flush=True,
    )

    # 1. Pre-allocate stacked MoE HBM3 buffers ONCE on the 4 TPU chips (0-copy in-place scatter!)
    k_groups = w4a8_padded_num_groups(hidden, group_size)
    i_groups = w4a8_padded_num_groups(inter, group_size)
    i_loc_groups = w4a8_padded_num_groups(i_loc, group_size) if use_tp4_moe else i_groups
    print(
        f"[r2_loader] Pre-allocating {num_layers}L x "
        f"{(f'{n_experts}E TP=4 (I_loc={i_loc})' if use_tp4_moe else f'{e_loc}E/chip EP=4')} "
        f"W4A8 (G={group_size}) in HBM3...",
        flush=True,
    )

    def _alloc_zero(per_chip_shape: tuple[int, ...], dtype: jnp.dtype) -> jax.Array:
        arrs = [jax.device_put(jnp.zeros((1,) + per_chip_shape, dtype=dtype), d) for d in devices]
        return jax.make_array_from_single_device_arrays((num_chips,) + per_chip_shape, sharding_tp, arrs)

    if use_tp4_moe:
        moe_wgu_i4 = _alloc_zero((num_layers, n_experts, hidden, 2 * i_loc), jnp.int4)
        moe_wgu_sc = _alloc_zero((num_layers, n_experts, k_groups, 2 * i_loc), jnp.bfloat16)
        moe_wdn_i4 = _alloc_zero((num_layers, n_experts, i_loc, hidden), jnp.int4)
        moe_wdn_sc = _alloc_zero((num_layers, n_experts, i_loc_groups, hidden), jnp.bfloat16)
        dev_wg_i4 = dev_wg_sc = dev_wu_i4 = dev_wu_sc = dev_wd_i4 = dev_wd_sc = []
        n_g_full = inter // group_size
        n_g_loc = i_loc // group_size

        def _tp4_scatter_body(
            b_gu_i4, b_gu_sc, b_dn_i4, b_dn_sc,
            wg_i4_b, wg_sc_b, wu_i4_b, wu_sc_b, wd_i4_b, wd_sc_b,
            l_idx_s, e_off_s,
        ):
            g_i4 = b_gu_i4[0]
            g_sc = b_gu_sc[0]
            d_i4 = b_dn_i4[0]
            d_sc = b_dn_sc[0]
            be = int(wg_i4_b.shape[1])

            wg_4 = wg_i4_b[0].reshape(be, hidden, num_chips, i_loc).transpose(2, 0, 1, 3)
            wu_4 = wu_i4_b[0].reshape(be, hidden, num_chips, i_loc).transpose(2, 0, 1, 3)
            gu_i4_4 = pack_tp4_gu_weights_jax(wg_4, wu_4).astype(jnp.int8)

            wgs_4 = wg_sc_b[0].reshape(be, k_groups, num_chips, i_loc).transpose(2, 0, 1, 3)
            wus_4 = wu_sc_b[0].reshape(be, k_groups, num_chips, i_loc).transpose(2, 0, 1, 3)
            gu_sc_4 = pack_tp4_gu_weights_jax(wgs_4, wus_4)

            dn_i4_4 = wd_i4_b[0].reshape(be, num_chips, i_loc, hidden).transpose(1, 0, 2, 3).astype(jnp.int8)
            dn_sc_raw = wd_sc_b[0][:, :n_g_full, :].reshape(be, num_chips, n_g_loc, hidden).transpose(1, 0, 2, 3)
            dn_sc_4 = pad_w4a8_scales_to_8(dn_sc_raw)

            gu_i4_r = jax.lax.all_to_all(gu_i4_4, axis_name="tp", split_axis=0, concat_axis=0).astype(jnp.int4)
            gu_sc_r = jax.lax.all_to_all(gu_sc_4, axis_name="tp", split_axis=0, concat_axis=0)
            dn_i4_r = jax.lax.all_to_all(dn_i4_4, axis_name="tp", split_axis=0, concat_axis=0).astype(jnp.int4)
            dn_sc_r = jax.lax.all_to_all(dn_sc_4, axis_name="tp", split_axis=0, concat_axis=0)

            for src in range(num_chips):
                e_dst = jnp.int32(src * e_loc) + e_off_s
                g_i4 = jax.lax.dynamic_update_slice(g_i4, gu_i4_r[src][None, ...], (l_idx_s, e_dst, 0, 0))
                g_sc = jax.lax.dynamic_update_slice(g_sc, gu_sc_r[src][None, ...], (l_idx_s, e_dst, 0, 0))
                d_i4 = jax.lax.dynamic_update_slice(d_i4, dn_i4_r[src][None, ...], (l_idx_s, e_dst, 0, 0))
                d_sc = jax.lax.dynamic_update_slice(d_sc, dn_sc_r[src][None, ...], (l_idx_s, e_dst, 0, 0))
            return g_i4[None, ...], g_sc[None, ...], d_i4[None, ...], d_sc[None, ...]

        _tp4_scatter_batch = jax.jit(
            jax.shard_map(
                _tp4_scatter_body,
                mesh=mesh,
                in_specs=(
                    P("tp"), P("tp"), P("tp"), P("tp"),
                    P("tp"), P("tp"), P("tp"), P("tp"), P("tp"), P("tp"),
                    P(), P(),
                ),
                out_specs=(P("tp"), P("tp"), P("tp"), P("tp")),
                check_vma=False,
            ),
            donate_argnums=(0, 1, 2, 3),
        )
        _inplace_put_slice_2 = None
    else:
        moe_wgu_i4 = moe_wgu_sc = moe_wdn_i4 = moe_wdn_sc = None
        _tp4_scatter_batch = None
        moe_wg_i4 = _alloc_zero((num_layers, e_loc, hidden, inter), jnp.int4)
        moe_wg_sc = _alloc_zero((num_layers, e_loc, k_groups, inter), jnp.bfloat16)
        moe_wu_i4 = _alloc_zero((num_layers, e_loc, hidden, inter), jnp.int4)
        moe_wu_sc = _alloc_zero((num_layers, e_loc, k_groups, inter), jnp.bfloat16)
        moe_wd_i4 = _alloc_zero((num_layers, e_loc, inter, hidden), jnp.int4)
        moe_wd_sc = _alloc_zero((num_layers, e_loc, i_groups, hidden), jnp.bfloat16)

        # In-place donor update on a SINGLE device (no extra HBM copy!)
        @jax.jit(donate_argnums=(0, 1))
        def _inplace_put_slice_2(buf_a, buf_b, l_idx, e_off, val_a, val_b):
            # buf_*: (1, L, E_loc, ...) ; val_*: (B_e, ...)
            buf_a = jax.lax.dynamic_update_slice(buf_a, val_a[None, None, ...], (0, l_idx, e_off, 0, 0))
            buf_b = jax.lax.dynamic_update_slice(buf_b, val_b[None, None, ...], (0, l_idx, e_off, 0, 0))
            return buf_a, buf_b

        # Keep per-device handles for zero-overhead single-device donated updates, re-wrapped at the end
        dev_wg_i4 = [s.data for s in moe_wg_i4.addressable_shards]
        dev_wg_sc = [s.data for s in moe_wg_sc.addressable_shards]
        dev_wu_i4 = [s.data for s in moe_wu_i4.addressable_shards]
        dev_wu_sc = [s.data for s in moe_wu_sc.addressable_shards]
        dev_wd_i4 = [s.data for s in moe_wd_i4.addressable_shards]
        dev_wd_sc = [s.data for s in moe_wd_sc.addressable_shards]
        del moe_wg_i4, moe_wg_sc, moe_wu_i4, moe_wu_sc, moe_wd_i4, moe_wd_sc

    # 2. Load global non-layer tensors (output.weight, token_embd.weight, norms)
    def _load_np_tensor(name: str) -> np.ndarray:
        info = index.tensors[name]
        raw = fetch_bytes_parallel(index.source, index.is_url, info.abs_offset, info.nbytes, max_workers=max_http_workers)
        return dequantize_tensor(raw, info.ggml_type, info.shape_np)

    def _load_vocab_sharded_bf16_tpu(name: str, *, transpose_per_chip: bool) -> jax.Array:
        """Fast TPU-accelerated dequant of huge vocab tensors (`token_embd` Q3_K, `output.weight` Q6_K)."""
        info = index.tensors[name]
        raw = fetch_bytes_parallel(index.source, index.is_url, info.abs_offset, info.nbytes, max_workers=max_http_workers)
        t = GGMLType(info.ggml_type)
        row_bytes = info.nbytes // info.shape_np[0]
        mv = memoryview(raw)
        dev_arrs = []
        @jax.jit
        def _dq_shard(*fields):
            if t == GGMLType.Q3_K:
                flat = _dequant_q3_k_jax(*fields)
            elif t == GGMLType.Q4_K:
                flat = _dequant_q4_k_jax(*fields)
            elif t == GGMLType.Q5_K:
                flat = _dequant_q5_k_jax(*fields)
            elif t == GGMLType.Q6_K:
                flat = _dequant_q6_k_jax(*fields)
            else:
                raise ValueError(t)
            mat = flat.reshape(v_loc, hidden).astype(jnp.bfloat16)
            return mat.T if transpose_per_chip else mat

        for c in range(num_chips):
            sub_mv = mv[c * v_loc * row_bytes : (c + 1) * v_loc * row_bytes]
            if t in (GGMLType.Q3_K, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K):
                fields = _split_ggml_blocks_np(sub_mv, int(t))
                dev_fields = tuple(jax.device_put(f, devices[c]) for f in fields)
                shard_c = _dq_shard(*dev_fields)
            else:
                arr_c = dequantize_tensor(sub_mv, t, (v_loc, hidden))
                shard_c = jax.device_put(
                    jnp.asarray(arr_c.T if transpose_per_chip else arr_c, dtype=jnp.bfloat16),
                    devices[c],
                )
            dev_arrs.append(jax.device_put(jnp.expand_dims(shard_c, axis=0), devices[c]))
        shape = (num_chips, hidden, v_loc) if transpose_per_chip else (num_chips, v_loc, hidden)
        return jax.make_array_from_single_device_arrays(shape, sharding_tp, dev_arrs)

    def _load_vocab_sharded_w8a8_tpu(name: str) -> tuple[jax.Array, jax.Array]:
        """Fast TPU-accelerated dequant + W8A8 quantization of vocab-sharded `output.weight` (`(D, V_loc)`/chip)."""
        info = index.tensors[name]
        raw = fetch_bytes_parallel(index.source, index.is_url, info.abs_offset, info.nbytes, max_workers=max_http_workers)
        t = GGMLType(info.ggml_type)
        row_bytes = info.nbytes // info.shape_np[0]
        mv = memoryview(raw)
        i8_arrs = []
        sc_arrs = []

        @jax.jit
        def _dq_and_q_shard(*fields):
            if t == GGMLType.Q3_K:
                flat = _dequant_q3_k_jax(*fields)
            elif t == GGMLType.Q4_K:
                flat = _dequant_q4_k_jax(*fields)
            elif t == GGMLType.Q5_K:
                flat = _dequant_q5_k_jax(*fields)
            elif t == GGMLType.Q6_K:
                flat = _dequant_q6_k_jax(*fields)
            else:
                raise ValueError(t)
            mat_t = flat.reshape(v_loc, hidden).T  # (D, V_loc) f32
            qw = quantize_w8a8_dense_jax(mat_t)
            return qw.w_i8, qw.w_sc.astype(jnp.bfloat16)

        @jax.jit
        def _q_only_shard(mat_t):
            qw = quantize_w8a8_dense_jax(mat_t)
            return qw.w_i8, qw.w_sc.astype(jnp.bfloat16)

        for c in range(num_chips):
            sub_mv = mv[c * v_loc * row_bytes : (c + 1) * v_loc * row_bytes]
            if t in (GGMLType.Q3_K, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K):
                fields = _split_ggml_blocks_np(sub_mv, int(t))
                dev_fields = tuple(jax.device_put(f, devices[c]) for f in fields)
                wi8_c, wsc_c = _dq_and_q_shard(*dev_fields)
            else:
                arr_c = dequantize_tensor(sub_mv, t, (v_loc, hidden))
                wi8_c, wsc_c = _q_only_shard(
                    jax.device_put(jnp.asarray(arr_c.T, dtype=jnp.float32), devices[c])
                )
            i8_arrs.append(jax.device_put(jnp.expand_dims(wi8_c, axis=0), devices[c]))
            sc_arrs.append(jax.device_put(jnp.expand_dims(wsc_c, axis=0), devices[c]))
        lm_i8 = jax.make_array_from_single_device_arrays((num_chips, hidden, v_loc), sharding_tp, i8_arrs)
        lm_sc = jax.make_array_from_single_device_arrays((num_chips, v_loc), sharding_tp, sc_arrs)
        return lm_i8, lm_sc

    print("[r2_loader] Loading global embeddings, W8A8 LM head & output norms (TPU-accelerated)...", flush=True)
    token_embd = _load_vocab_sharded_bf16_tpu("token_embd.weight", transpose_per_chip=False)
    lm_head_i8, lm_head_sc = _load_vocab_sharded_w8a8_tpu("output.weight")
    tok_norm_f32 = _load_np_tensor("token_embd_norm.weight")  # (D,)
    out_res_q_f32 = _load_np_tensor("output_res_query.weight")# (D,)
    out_norm_f32 = _load_np_tensor("output_norm.weight")      # (D,)
    token_embd_norm = _put_replicated_stack(tok_norm_f32.astype(np.float32), mesh)
    output_res_query = _put_replicated_stack(out_res_q_f32.astype(np.float32), mesh)
    output_norm = _put_replicated_stack(out_norm_f32.astype(np.float32), mesh)

    # Dense collectors on host RAM (tiny: ~1.27 GiB/chip across all 48 layers)
    swa_fields: dict[str, list[list[np.ndarray]]] = {k: [[] for _ in range(num_chips)] for k in StackedSWADenseV3._fields}
    glob_fields: dict[str, list[list[np.ndarray]]] = {k: [[] for _ in range(num_chips)] for k in StackedGlobalDenseV3._fields}

    # Cache JIT-compiled TPU dequant+quant functions per (kind, ggml_type)
    # Keep exp_batch=4 so XLA temp workspace stays ~4.4 GiB (well within 23 GiB free HBM3!)
    gu_q_cache: dict[int, Callable] = {}
    dn_q_cache: dict[int, Callable] = {}
    exp_batch = 8 if e_loc % 8 == 0 else (4 if e_loc % 4 == 0 else 1)
    # GCS streams at 2+ GB/s intra-region; capping workers to 16 prevents 48 Python HTTP threads
    # from contending with the main-thread GIL during `_split_ggml_blocks_np`!
    eff_http_workers = (
        min(max_http_workers, 16)
        if (index.source.startswith("gs://") or "storage.googleapis.com" in index.source)
        else max_http_workers
    )

    # 3. Pipelined streaming loop: fetch layer L+1 in background while TPU converts layer L!
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    next_fut: Future[dict[str, bytearray]] | None = prefetch_pool.submit(
        _fetch_layer_bundle, index, 0, max_workers=eff_http_workers
    )

    try:
        for l_idx in range(num_layers):
            t_l = time.perf_counter()
            assert next_fut is not None
            raw_map = next_fut.result()
            t_dl = time.perf_counter() - t_l
            # Immediately start downloading layer l_idx + 1 in the background!
            if l_idx + 1 < num_layers:
                next_fut = prefetch_pool.submit(
                    _fetch_layer_bundle, index, l_idx + 1, max_workers=eff_http_workers
                )
            else:
                next_fut = None

            p = f"blk.{l_idx}."
            is_swa = bool(swa_pattern[l_idx])

            required = list(_REQUIRED_LAYER_TENSORS)
            if is_swa:
                required += _SWA_LAYER_TENSORS
            else:
                required += _GLOBAL_LAYER_TENSORS
            missing = [name for name in required if (p + name) not in raw_map]
            if missing:
                raise ValueError(
                    f"layer {l_idx}: missing required tensor(s): {', '.join(sorted(p + m for m in missing))}"
                )
            consumed: set[str] = set()

            def _dq(suffix: str) -> np.ndarray:
                full = p + suffix
                consumed.add(full)
                info = index.tensors[full]
                return dequantize_tensor(raw_map[full], info.ggml_type, info.shape_np)

            # ---- A. Dense attention + norms + router (CPU dequant ~40 ms, quantize per-chip) ----
            w_q = _dq("attn_q.weight").T           # (D, 6144)
            w_gate = _dq("attn_gate.weight").T     # (D, 6144)
            w_k = _dq("attn_k.weight").T           # (D, 1024)
            w_v = _dq("attn_v.weight").T           # (D, 1024)
            w_rel = _dq("attn_rel.weight").T       # (D, 768)
            w_sink = _dq("attn_sink_proj.weight").T# (D, 48)
            w_o = _dq("attn_output.weight").T      # (6144, D)
            q_clip = _dq("attn_q_clip.weight").astype(np.float32)       # (48, 128)
            rel_clip = _dq("attn_rel_clip.weight").astype(np.float32)   # (48, 16)
            rel_bias = _dq("attn_rel_bias.weight").astype(np.float32)   # (1024, 16)
            k_conv = _dq("attn_k_conv.weight").astype(np.float32)       # (1024, 4)
            v_conv = _dq("attn_v_conv.weight").astype(np.float32)       # (1024, 4)
            attn_post_conv = _dq("attn_post_conv.weight").astype(np.float32)  # (D, 4)
            ffn_post_conv = _dq("ffn_post_conv.weight").astype(np.float32)    # (D, 4)
            ffn_norm = _dq("ffn_norm.weight").astype(np.float32)              # (D,)
            ffn_res_q = _dq("ffn_res_query.weight").astype(np.float32)        # (D,)
            router_w = _dq("ffn_gate_inp.weight").T.astype(np.float32)        # (D, 384)
            if (p + "exp_probs_b.bias") in raw_map:
                router_b = _dq("exp_probs_b.bias").astype(np.float32)
            else:
                router_b = np.zeros((n_experts,), dtype=np.float32)
            layer_perm = eff_perm_arr[l_idx] if eff_perm_arr is not None else None
            router_w, router_b = permute_gguf_router_weights(router_w, router_b, layer_perm)

            q_cols = w_q.shape[1] // num_chips       # 1536
            kv_cols = w_k.shape[1] // num_chips      # 256
            rel_cols = w_rel.shape[1] // num_chips   # 192
            hq_loc = q_clip.shape[0] // num_chips    # 12

            if is_swa:
                attn_norm = _dq("attn_norm.weight").astype(np.float32)
                has_ar = (p + "attn_res_query.weight") in raw_map
                attn_res_q = (
                    _dq("attn_res_query.weight").reshape(1, hidden).astype(np.float32)
                    if has_ar
                    else np.zeros((1, hidden), dtype=np.float32)
                )
                target = swa_fields
                for c in range(num_chips):
                    target["attn_norm"][c].append(attn_norm)
                    target["attn_res_query"][c].append(attn_res_q)
                    target["has_attn_res"][c].append(np.bool_(has_ar))
            else:
                aq_n = _dq("attn_q_inp_norm.weight").astype(np.float32)
                ak_n = _dq("attn_k_inp_norm.weight").astype(np.float32)
                av_n = _dq("attn_v_inp_norm.weight").astype(np.float32)
                attn_res_q = _dq("attn_res_query.weight").reshape(3, hidden).astype(np.float32)
                # Dynamic conv proj: GGUF (D, 32) -> np (32, D) -> (8 kv_heads, 4 lags, D)
                # Reverse lags so index 0=t-3 .. 3=t (matching static k_conv/v_conv!)
                kc_p = _dq("attn_k_conv_proj.weight").reshape(8, 4, hidden)[:, ::-1, :]
                vc_p = _dq("attn_v_conv_proj.weight").reshape(8, 4, hidden)[:, ::-1, :]
                hkv_loc = 8 // num_chips
                target = glob_fields
                for c in range(num_chips):
                    target["attn_q_norm"][c].append(aq_n)
                    target["attn_k_norm"][c].append(ak_n)
                    target["attn_v_norm"][c].append(av_n)
                    target["attn_res_query"][c].append(attn_res_q)
                    kc_c = kc_p[c * hkv_loc : (c + 1) * hkv_loc].reshape(hkv_loc * 4, hidden).T
                    vc_c = vc_p[c * hkv_loc : (c + 1) * hkv_loc].reshape(hkv_loc * 4, hidden).T
                    target["k_conv_proj"][c].append(np.asarray(jnp.asarray(kc_c, dtype=jnp.bfloat16)))
                    target["v_conv_proj"][c].append(np.asarray(jnp.asarray(vc_c, dtype=jnp.bfloat16)))

            rel_bias_bf16 = np.asarray(jnp.asarray(rel_bias, dtype=jnp.bfloat16))
            rel_bias_rev_t_bf16 = np.ascontiguousarray(rel_bias_bf16[::-1, :].T)  # (16, 1024) bf16
            router_w_bf16 = np.asarray(jnp.asarray(router_w, dtype=jnp.bfloat16))
            for c in range(num_chips):
                w_sink_c = w_sink[:, c * hq_loc : (c + 1) * hq_loc]
                if is_swa:
                    # Fused SWA Mega-GEMM: [w_q(1536), w_gate(1536), w_k(256), w_v(256), w_rel(192), 2-slice w_sink] -> 3840
                    w_qkvgr_c = np.concatenate(
                        [
                            w_q[:, c * q_cols : (c + 1) * q_cols],
                            w_gate[:, c * q_cols : (c + 1) * q_cols],
                            w_k[:, c * kv_cols : (c + 1) * kv_cols],
                            w_v[:, c * kv_cols : (c + 1) * kv_cols],
                            w_rel[:, c * rel_cols : (c + 1) * rel_cols],
                        ],
                        axis=1,
                    )
                    wi8, sc = pack_swa_qkvgrs_np(w_qkvgr_c, w_sink_c)
                    target["w_qkvgr_i8"][c].append(wi8)
                    target["w_qkvgr_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())
                    target["rel_bias_rev_t"][c].append(rel_bias_rev_t_bf16)
                else:
                    # Fused Global Q-branch Mega-GEMM: [w_q(1536), w_gate(1536), w_rel(192), 2-slice w_sink] -> 3328
                    w_qgr_c = np.concatenate(
                        [
                            w_q[:, c * q_cols : (c + 1) * q_cols],
                            w_gate[:, c * q_cols : (c + 1) * q_cols],
                            w_rel[:, c * rel_cols : (c + 1) * rel_cols],
                        ],
                        axis=1,
                    )
                    wi8, sc = pack_glob_qgrs_np(w_qgr_c, w_sink_c)
                    target["w_qgr_i8"][c].append(wi8)
                    target["w_qgr_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())
                    kc_c_f32 = kc_p[c * hkv_loc : (c + 1) * hkv_loc].reshape(hkv_loc * 4, hidden).T
                    vc_c_f32 = vc_p[c * hkv_loc : (c + 1) * hkv_loc].reshape(hkv_loc * 4, hidden).T
                    wi8, sc = pack_glob_kv_dyn_np(w_k[:, c * kv_cols : (c + 1) * kv_cols], kc_c_f32)
                    target["w_k_i8"][c].append(wi8); target["w_k_sc"][c].append(sc)
                    wi8, sc = pack_glob_kv_dyn_np(w_v[:, c * kv_cols : (c + 1) * kv_cols], vc_c_f32)
                    target["w_v_i8"][c].append(wi8); target["w_v_sc"][c].append(sc)
                target["w_sink"][c].append(
                    np.asarray(jnp.asarray(w_sink_c, dtype=jnp.bfloat16))
                )
                wi8, sc = _q_i8_np(w_o[c * q_cols : (c + 1) * q_cols, :])
                target["w_o_i8"][c].append(wi8)
                target["w_o_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())
                target["q_clip"][c].append(q_clip[c * hq_loc : (c + 1) * hq_loc])
                target["rel_clip"][c].append(rel_clip[c * hq_loc : (c + 1) * hq_loc])
                target["rel_bias"][c].append(rel_bias_bf16)
                def _pack_sconv_8c(w_c4: np.ndarray) -> np.ndarray:
                    """Pack `(C, 4)` ShortConv weight into `(8, C)` f32 (rows 0..3 active -> 16x less TPU HBM!)."""
                    out_8c = np.zeros((8, w_c4.shape[0]), dtype=np.float32)
                    out_8c[:4, :] = w_c4.T
                    return out_8c

                target["k_conv"][c].append(_pack_sconv_8c(k_conv[c * kv_cols : (c + 1) * kv_cols]))
                target["v_conv"][c].append(_pack_sconv_8c(v_conv[c * kv_cols : (c + 1) * kv_cols]))
                target["attn_post_conv"][c].append(_pack_sconv_8c(attn_post_conv))
                target["ffn_post_conv"][c].append(_pack_sconv_8c(ffn_post_conv))
                target["ffn_norm"][c].append(ffn_norm)
                target["ffn_res_query"][c].append(ffn_res_q)
                # Replicated BF16 router_w & FP32 router_bias (162 MiB/chip -> eliminates 96 router ICI collectives!)
                target["router_w"][c].append(router_w_bf16)
                target["router_bias"][c].append(router_b)

            # ---- B. TPU-Accelerated MoE Dequant + W4A8 Quantization (4 chips in parallel!) ----
            gu_name = p + "ffn_gate_up_exps.weight"
            dn_name = p + "ffn_down_exps.weight"
            consumed.add(gu_name)
            consumed.add(dn_name)
            gu_info = index.tensors[gu_name]
            dn_info = index.tensors[dn_name]
            gu_raw = memoryview(raw_map[gu_name])
            dn_raw = memoryview(raw_map[dn_name])

            gu_exp_bytes = gu_info.nbytes // n_experts
            dn_exp_bytes = dn_info.nbytes // n_experts

            if gu_info.ggml_type not in gu_q_cache:
                gu_q_cache[gu_info.ggml_type] = _make_tpu_gate_up_quantizer(
                    gu_info.ggml_type, exp_batch, inter, hidden, group_size
                )
            if dn_info.ggml_type not in dn_q_cache:
                dn_q_cache[dn_info.ggml_type] = _make_tpu_down_quantizer(
                    dn_info.ggml_type, exp_batch, hidden, inter, group_size
                )
            gu_fn = gu_q_cache[gu_info.ggml_type]
            dn_fn = dn_q_cache[dn_info.ggml_type]

            t_q0 = time.perf_counter()
            l_idx_arr = jnp.int32(l_idx)
            for e_off in range(0, e_loc, exp_batch):
                e_off_arr = jnp.int32(e_off)
                # Prepare all 4 chips' host slices in parallel, then dispatch to all 4 TPU chips!
                gu_slices = [
                    _split_ggml_blocks_np(
                        gather_gguf_permuted_expert_bytes(
                            gu_raw, gu_exp_bytes, c * e_loc + e_off, exp_batch, layer_perm
                        ),
                        gu_info.ggml_type,
                    )
                    for c in range(num_chips)
                ]
                dn_slices = [
                    _split_ggml_blocks_np(
                        gather_gguf_permuted_expert_bytes(
                            dn_raw, dn_exp_bytes, c * e_loc + e_off, exp_batch, layer_perm
                        ),
                        dn_info.ggml_type,
                    )
                    for c in range(num_chips)
                ]
                if use_tp4_moe:
                    assert _tp4_scatter_batch is not None
                    b_wgi, b_wgs, b_wui, b_wus, b_wdi, b_wds = [], [], [], [], [], []
                    for c in range(num_chips):
                        dev = devices[c]
                        gu_dev = tuple(jax.device_put(f, dev) for f in gu_slices[c])
                        wg_i4_b, wg_sc_b, wu_i4_b, wu_sc_b = gu_fn(*gu_dev)
                        dn_dev = tuple(jax.device_put(f, dev) for f in dn_slices[c])
                        wd_i4_b, wd_sc_b = dn_fn(*dn_dev)
                        b_wgi.append(jax.device_put(jnp.expand_dims(wg_i4_b, 0), dev))
                        b_wgs.append(jax.device_put(jnp.expand_dims(wg_sc_b, 0), dev))
                        b_wui.append(jax.device_put(jnp.expand_dims(wu_i4_b, 0), dev))
                        b_wus.append(jax.device_put(jnp.expand_dims(wu_sc_b, 0), dev))
                        b_wdi.append(jax.device_put(jnp.expand_dims(wd_i4_b, 0), dev))
                        b_wds.append(jax.device_put(jnp.expand_dims(wd_sc_b, 0), dev))

                    def _wrap_b(lst: list[jax.Array]) -> jax.Array:
                        return jax.make_array_from_single_device_arrays(
                            (num_chips,) + tuple(lst[0].shape[1:]), sharding_tp, lst
                        )

                    moe_wgu_i4, moe_wgu_sc, moe_wdn_i4, moe_wdn_sc = _tp4_scatter_batch(
                        moe_wgu_i4, moe_wgu_sc, moe_wdn_i4, moe_wdn_sc,
                        _wrap_b(b_wgi), _wrap_b(b_wgs), _wrap_b(b_wui), _wrap_b(b_wus),
                        _wrap_b(b_wdi), _wrap_b(b_wds),
                        l_idx_arr, e_off_arr,
                    )
                else:
                    assert _inplace_put_slice_2 is not None
                    for c in range(num_chips):
                        dev = devices[c]
                        gu_dev = tuple(jax.device_put(f, dev) for f in gu_slices[c])
                        wg_i4_b, wg_sc_b, wu_i4_b, wu_sc_b = gu_fn(*gu_dev)
                        dev_wg_i4[c], dev_wg_sc[c] = _inplace_put_slice_2(
                            dev_wg_i4[c], dev_wg_sc[c], l_idx_arr, e_off_arr, wg_i4_b, wg_sc_b
                        )
                        dev_wu_i4[c], dev_wu_sc[c] = _inplace_put_slice_2(
                            dev_wu_i4[c], dev_wu_sc[c], l_idx_arr, e_off_arr, wu_i4_b, wu_sc_b
                        )

                        dn_dev = tuple(jax.device_put(f, dev) for f in dn_slices[c])
                        wd_i4_b, wd_sc_b = dn_fn(*dn_dev)
                        dev_wd_i4[c], dev_wd_sc[c] = _inplace_put_slice_2(
                            dev_wd_i4[c], dev_wd_sc[c], l_idx_arr, e_off_arr, wd_i4_b, wd_sc_b
                        )
            unconsumed = sorted(name for name in raw_map if name not in consumed)
            if unconsumed:
                raise ValueError(
                    f"layer {l_idx}: unexpected unconsumed tensor(s): {', '.join(unconsumed)}"
                )
            # Sync layer completion before freeing raw_map
            if use_tp4_moe:
                assert moe_wdn_sc is not None
                moe_wdn_sc.block_until_ready()
            else:
                dev_wd_sc[0].block_until_ready()
            t_q = time.perf_counter() - t_q0
            raw_map.clear()

            if progress_cb is not None:
                progress_cb(l_idx + 1, num_layers, t_dl, t_q)
            elapsed = time.perf_counter() - t_total
            m_stats = devices[0].memory_stats() or {}
            m_gib = m_stats.get("bytes_in_use", 0) / 1024**3
            print(
                f"[r2_loader] Layer {l_idx + 1:2d}/{num_layers} done "
                f"(fetch={t_dl:.2f}s, tpu_quant={t_q:.2f}s, elapsed={elapsed:.1f}s, "
                f"chip0_HBM={m_gib:.2f} GiB)",
                flush=True,
            )
    finally:
        prefetch_pool.shutdown(wait=False)

    # Re-wrap per-device MoE arrays into unified P('tp')-sharded arrays (zero copy!)
    def _rewrap(dev_list: list[jax.Array]) -> jax.Array:
        shape = (num_chips,) + tuple(dev_list[0].shape[1:])
        return jax.make_array_from_single_device_arrays(shape, sharding_tp, dev_list)

    if use_tp4_moe:
        assert (
            moe_wgu_i4 is not None
            and moe_wgu_sc is not None
            and moe_wdn_i4 is not None
            and moe_wdn_sc is not None
        )
        moe_weights: W4A8ExpertWeights | W4A8TP4ExpertWeights = W4A8TP4ExpertWeights(
            w_gu_i4=moe_wgu_i4,
            w_gu_sc=moe_wgu_sc,
            w_dn_i4=moe_wdn_i4,
            w_dn_sc=moe_wdn_sc,
        )
    else:
        moe_weights = W4A8ExpertWeights(
            w_gate_i4=_rewrap(dev_wg_i4),
            w_gate_sc=_rewrap(dev_wg_sc),
            w_up_i4=_rewrap(dev_wu_i4),
            w_up_sc=_rewrap(dev_wu_sc),
            w_down_i4=_rewrap(dev_wd_i4),
            w_down_sc=_rewrap(dev_wd_sc),
        )

    def _stack_dense(field_map: dict[str, list[list[np.ndarray]]], cls):
        first_key = next(iter(field_map))
        if not field_map[first_key][0]:
            return None
        kwargs = {}
        for k, per_chip_lists in field_map.items():
            if not per_chip_lists[0]:
                kwargs[k] = None
                continue
            stacked_chips = [np.stack(lst, axis=0) for lst in per_chip_lists]
            kwargs[k] = _put_sharded(stacked_chips, mesh)
        return cls(**kwargs)

    swa_dense = _stack_dense(swa_fields, StackedSWADenseV3)
    glob_dense = _stack_dense(glob_fields, StackedGlobalDenseV3)

    # Release temporary loader JIT executables so full free HBM3 is available for KV cache!
    gu_q_cache.clear()
    dn_q_cache.clear()
    jax.clear_caches()

    total_s = time.perf_counter() - t_total
    m_final_stats = devices[0].memory_stats() or {}
    m_final = m_final_stats.get("bytes_in_use", 0) / 1024**3
    m_limit = m_final_stats.get("bytes_limit", 0) / 1024**3
    print(
        f"[r2_loader] COMPLETE: {num_layers}L abliterated Inkling 2 Small loaded in {total_s:.1f}s "
        f"(chip0 HBM in use: {m_final:.2f} / {m_limit:.2f} GiB)",
        flush=True,
    )

    return Inkling2WeightsV3(
        token_embd=token_embd,
        token_embd_norm=token_embd_norm,
        output_res_query=output_res_query,
        output_norm=output_norm,
        lm_head_i8=lm_head_i8,
        lm_head_sc=lm_head_sc,
        swa=swa_dense,
        glob=glob_dense,
        moe=moe_weights,
        group_size=group_size,
        log_scale_floor=int(md.get("inkling2.attention.log_scale_floor", 128000)),
        log_scale_alpha=float(md.get("inkling2.attention.log_scale_alpha", 0.1)),
        situ_beta=float(md.get("inkling2.activation.situ_beta", 4.0)),
        situ_linear_beta=float(md.get("inkling2.activation.situ_linear_beta", 25.0)),
        qk_clip=float(md.get("inkling2.attention.qk_clip", 22.627416997969522)),
        rel_clip=float(md.get("inkling2.attention.relative_clip", 8.0)),
        route_scale=float(md.get("inkling2.expert_weights_scale", 8.0)),
        final_logit_softcapping=float(md.get("inkling2.final_logit_softcapping", 30.0)),
        unpadded_vocab_size=unpadded_vocab,
        expert_permutation_sha256=perm_sha,
    )


# ---------------------------------------------------------------------------
# Tuned DSpark 5-Layer Draft Model Loader (4.28 GiB -> 0.50 GiB/chip W8A8+BF16)
# ---------------------------------------------------------------------------
def load_tuned_dspark_v3(
    source: str | Path = TUNED_DSPARK_GGUF_URL,
    *,
    cache_path: Path | None = None,
    mesh: Mesh | None = None,
    target_lm_head_f32: np.ndarray | None = None,
) -> TunedDSparkWeightsV3:
    """Download (if URL) and load the Claude-Code-tuned DSpark 5-layer GGUF into TP=4 fused W8A8 + BF16."""
    src_str = str(source)
    if _is_remote_source(src_str):
        if cache_path is None:
            cache_path = Path.home() / "weights" / "dspark_tuned.gguf"
        local_path = download_file_parallel(src_str, cache_path)
    else:
        local_path = Path(src_str)

    devices = list(jax.devices())
    num_chips = len(devices)
    if mesh is None:
        mesh = Mesh(np.array(devices), axis_names=("tp",))

    index = parse_gguf_index(str(local_path))
    md = index.metadata
    n_layers = int(md.get("dflash.block_count", 5))
    hidden = int(md.get("dflash.embedding_length", 4608))
    inter = int(md.get("dflash.feed_forward_length", 18432))
    rank = int(md.get("dflash.dspark.markov_rank", 256))
    vocab = int(md.get("dflash.vocab_size", 201024))
    unpadded_vocab = int(md.get("dflash.vocab_size_unpadded", 200058))
    v_loc = vocab // num_chips

    def _rd(name: str) -> np.ndarray:
        info = index.tensors[name]
        raw = fetch_bytes_parallel(index.source, False, info.abs_offset, info.nbytes)
        return dequantize_tensor(raw, info.ggml_type, info.shape_np)

    # Fuse weights (6, 8) -> FP32 softmax over the 8 target layer taps
    fuse_w = _rd("dspark_fuse.weight").astype(np.float32)  # (6, 8)
    fuse_w_shift = fuse_w - np.max(fuse_w, axis=-1, keepdims=True)
    fuse_alpha = np.exp(fuse_w_shift) / np.sum(np.exp(fuse_w_shift), axis=-1, keepdims=True)

    per_chip: dict[str, list[list[np.ndarray]]] = {
        k: [[] for _ in range(num_chips)]
        for k in (
            "dflare_norm", "attn_norm", "ffn_norm", "q_norm", "k_norm", "k_ctx_norm",
            "w_qkv_i8", "w_qkv_sc",
            "w_kv_ctx_i8", "w_kv_ctx_sc",
            "w_o_i8", "w_o_sc",
            "w_gate_up_i8", "w_gate_up_sc",
            "w_down_i8", "w_down_sc",
        )
    }

    q_loc = 6144 // num_chips    # 1536
    kv_loc = 1024 // num_chips   # 256
    i_loc = inter // num_chips   # 4608

    for il in range(n_layers):
        p = f"blk.{il}."
        df_n = _rd(p + "dflare_norm.weight").astype(np.float32)
        at_n = _rd(p + "attn_norm.weight").astype(np.float32)
        ff_n = _rd(p + "ffn_norm.weight").astype(np.float32)
        qn = _rd(p + "attn_q_norm.weight").astype(np.float32)
        kn = _rd(p + "attn_k_norm.weight").astype(np.float32)
        kcn = _rd(p + "attn_k_ctx_norm.weight").astype(np.float32)
        wq = _rd(p + "attn_q.weight").T          # (4608, 6144)
        wk = _rd(p + "attn_k.weight").T          # (4608, 1024)
        wv = _rd(p + "attn_v.weight").T          # (4608, 1024)
        wkc = _rd(p + "attn_k_ctx.weight").T     # (4608, 1024)
        wvc = _rd(p + "attn_v_ctx.weight").T     # (4608, 1024)
        wo = _rd(p + "attn_output.weight").T     # (6144, 4608)
        wg = _rd(p + "ffn_gate.weight").T        # (4608, 18432)
        wu = _rd(p + "ffn_up.weight").T          # (4608, 18432)
        wd = _rd(p + "ffn_down.weight").T        # (18432, 4608)

        for c in range(num_chips):
            per_chip["dflare_norm"][c].append(df_n)
            per_chip["attn_norm"][c].append(at_n)
            per_chip["ffn_norm"][c].append(ff_n)
            per_chip["q_norm"][c].append(qn)
            per_chip["k_norm"][c].append(kn)
            per_chip["k_ctx_norm"][c].append(kcn)
            # Fused W8A8 DSpark projections: halves weight reads & eliminates 25 launches/step!
            w_qkv_c = np.concatenate(
                [
                    wq[:, c * q_loc : (c + 1) * q_loc],
                    wk[:, c * kv_loc : (c + 1) * kv_loc],
                    wv[:, c * kv_loc : (c + 1) * kv_loc],
                ],
                axis=1,
            )
            wi8, sc = _q_i8_np(w_qkv_c)
            per_chip["w_qkv_i8"][c].append(wi8)
            per_chip["w_qkv_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())

            w_kv_ctx_c = np.concatenate(
                [
                    wkc[:, c * kv_loc : (c + 1) * kv_loc],
                    wvc[:, c * kv_loc : (c + 1) * kv_loc],
                ],
                axis=1,
            )
            wi8, sc = _q_i8_np(w_kv_ctx_c)
            per_chip["w_kv_ctx_i8"][c].append(wi8); per_chip["w_kv_ctx_sc"][c].append(sc)

            wi8, sc = _q_i8_np(wo[c * q_loc : (c + 1) * q_loc, :])
            per_chip["w_o_i8"][c].append(wi8)
            per_chip["w_o_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())

            w_gu_c = np.concatenate(
                [
                    wg[:, c * i_loc : (c + 1) * i_loc],
                    wu[:, c * i_loc : (c + 1) * i_loc],
                ],
                axis=1,
            )
            wi8, sc = _q_i8_np(w_gu_c)
            per_chip["w_gate_up_i8"][c].append(wi8)
            per_chip["w_gate_up_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())

            wi8, sc = _q_i8_np(wd[c * i_loc : (c + 1) * i_loc, :])
            per_chip["w_down_i8"][c].append(wi8)
            per_chip["w_down_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())

    dspark_norm = _rd("dspark_norm.weight").astype(np.float32)
    output_norm = _rd("output_norm.weight").astype(np.float32)
    mask_embd = np.asarray(jnp.asarray(_rd("mask_embd.weight"), dtype=jnp.bfloat16))
    markov_w1 = np.asarray(jnp.asarray(_rd("markov_w1.weight"), dtype=jnp.bfloat16))  # (V, 256)

    # joint_proj.weight: GGUF (9728, 768) -> np (768, 9728) -> transpose (9728, 768)
    # Input concat order (dflash.cpp L694-695): [state(256), markov_w1[prev](256), hidden(4608), f_rnn(4608)]
    jp_w = _rd("joint_proj.weight").T  # (9728, 768)
    jp_step_w = np.asarray(jnp.asarray(jp_w[: 2 * rank, :], dtype=jnp.bfloat16))
    jp_ctx_w = np.asarray(jnp.asarray(jp_w[2 * rank :, :], dtype=jnp.bfloat16))
    jp_b = _rd("joint_proj.bias").astype(np.float32)

    # FP64-fold dspark_hidden_out.{weight,bias} into vocab-sharded lm_head!
    # hidden_out.weight: GGUF (256, 4608) -> np (4608, 256)
    ho_w = _rd("dspark_hidden_out.weight").astype(np.float64)  # (4608, 256)
    ho_b = _rd("dspark_hidden_out.bias").astype(np.float64)    # (4608,)
    lm_w = (
        target_lm_head_f32
        if target_lm_head_f32 is not None
        else _rd("output.weight")
    )  # (V, 4608)
    fold_w_chips = []
    fold_b_chips = []
    for c in range(num_chips):
        lm_c = lm_w[c * v_loc : (c + 1) * v_loc].astype(np.float64)  # (V_loc, 4608)
        # (256, V_loc) and (V_loc,)
        fw_c = (lm_c @ ho_w).T
        fb_c = lm_c @ ho_b
        fold_w_chips.append(np.asarray(jnp.asarray(fw_c, dtype=jnp.bfloat16)))
        fold_b_chips.append(np.asarray(jnp.asarray(fb_c, dtype=jnp.bfloat16)))
    del lm_w

    sharded_layers = {
        k: _put_sharded([np.stack(lst, axis=0) for lst in v], mesh)
        for k, v in per_chip.items()
    }
    print(
        f"[r2_loader] Loaded Tuned DSpark ({n_layers}L fused W8A8 + FP64-folded Markov head), "
        f"chip0 HBM={devices[0].memory_stats()['bytes_in_use']/1024**3:.2f} GiB",
        flush=True,
    )

    return TunedDSparkWeightsV3(
        fuse_alpha=_put_replicated_stack(fuse_alpha.astype(np.float32), mesh),
        dflare_norm=sharded_layers["dflare_norm"],
        attn_norm=sharded_layers["attn_norm"],
        ffn_norm=sharded_layers["ffn_norm"],
        q_norm=sharded_layers["q_norm"],
        k_norm=sharded_layers["k_norm"],
        k_ctx_norm=sharded_layers["k_ctx_norm"],
        w_qkv_i8=sharded_layers["w_qkv_i8"],
        w_qkv_sc=sharded_layers["w_qkv_sc"],
        w_kv_ctx_i8=sharded_layers["w_kv_ctx_i8"],
        w_kv_ctx_sc=sharded_layers["w_kv_ctx_sc"],
        w_o_i8=sharded_layers["w_o_i8"],
        w_o_sc=sharded_layers["w_o_sc"],
        w_gate_up_i8=sharded_layers["w_gate_up_i8"],
        w_gate_up_sc=sharded_layers["w_gate_up_sc"],
        w_down_i8=sharded_layers["w_down_i8"],
        w_down_sc=sharded_layers["w_down_sc"],
        dspark_norm=_put_replicated_stack(dspark_norm, mesh),
        output_norm=_put_replicated_stack(output_norm, mesh),
        mask_embd=_put_replicated_stack(mask_embd, mesh),
        markov_w1=_put_replicated_stack(markov_w1, mesh),
        joint_proj_step_w=_put_replicated_stack(jp_step_w, mesh),
        joint_proj_ctx_w=_put_replicated_stack(jp_ctx_w, mesh),
        joint_proj_b=_put_replicated_stack(jp_b, mesh),
        fold_w=_put_sharded(fold_w_chips, mesh),
        fold_b=_put_sharded(fold_b_chips, mesh),
        rope_freq_base=float(md.get("dflash.rope.freq_base", 1_000_000.0)),
        final_logit_softcapping=float(md.get("dflash.final_logit_softcapping", 30.0)),
        unpadded_vocab_size=unpadded_vocab,
    )
