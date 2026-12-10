"""Streaming Hugging Face / R2 / GCS Safetensors -> 4-Chip TPU `v5p-8` W4A8 Loader & Converter.

Reads `benthecarman/Inkling-2-Small-uncensored` (`rev = 71d34fecf8627cb6bb747574141aebb3141933fb`)
or any compatible Inkling 2 Small safetensors release (`NVFP4` L0-39 + `MXFP8` or `NVFP4` L40-47
+ `BF16` dense/embeddings/LM-head/vision + `mtp.safetensors` / `dspark-g7`) directly over parallel
HTTP Range requests or local/GCS paths with zero intermediate GGUF double-quantization:

  - `token_embd` (`model.llm.embed.weight`): exact 0-loss `BF16` vocab shards (`(4, 50256, 4608)`).
  - `lm_head` (`model.llm.unembed.weight`): single-hop `BF16 -> W8A8` (`int8` + `bf16` scale), plus
    exact `FP64` fold into Tuned DSpark's `fold_w` and `fold_b`.
  - Dense SWA (40L) & Global (8L) projections: single-hop `BF16 -> W8A8` with exact `MANIFEST.json`
    SHA-256 verification on all 192 uncensored `Q/K/V/O` projections.
  - Routed MoE experts (48L x 384E): direct single-hop `NVFP4` / `MXFP8` -> TP=4 `W4A8` (`G=96`,
    MSE clip search `(1.0, 0.95, 0.90, 0.85)`, `int4_packed_u8`).

Supports two execution modes using the exact same JAX quantization kernels:
  1. `stream_convert_safetensors_to_sharded_checkpoint(...)`: bounded-RAM (`< 18 GiB`) layer-by-layer
     streaming converter that runs on a single TPU (`v6e-1`), single GPU, or CPU and writes a
     bit-exact 4-chip `torad-tpu-sharded-v1` checkpoint directly to `gs://...` or local disk.
  2. `stream_load_inkling2_safetensors_v3(...)`: direct 4-chip `v5p-8` HBM3 loader returning
     `(Inkling2WeightsV3, target_lm_head_f32)`.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import struct
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import quote, urlencode, urljoin
import urllib.error
import urllib.request

import jax
import jax.lax as lax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from models.inkling2_small.kernels.fused_ops import (
    pack_glob_kv_dyn_np,
    pack_glob_qgrs_np,
    pack_swa_qkvgrs_np,
)
from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8ExpertWeights,
    W4A8TP4ExpertWeights,
    pack_tp4_gu_weights_jax,
    pad_w4a8_scales_to_8,
    quantize_w4a8_jax,
    quantize_w8a8_dense_jax,
    w4a8_padded_num_groups,
)
from models.inkling2_small.loader.ggml_dequant import dequantize_tensor
from models.inkling2_small.loader.gguf_stream_loader import (
    Inkling2WeightsV3,
    StackedGlobalDenseV3,
    StackedSWADenseV3,
    TUNED_DSPARK_GGUF_URL,
    TunedDSparkWeightsV3,
    _get_gcs_bearer_token,
    _http_fetch_range,
    _is_remote_source,
    _put_replicated_stack,
    _put_sharded,
    _q_i8_np,
    download_file_parallel,
    fetch_bytes_parallel,
    parse_gguf_index,
)
from models.inkling2_small.loader.sharded_checkpoint import (
    BUNDLE_ALIGN_BYTES,
    CHECKPOINT_FORMAT_VERSION,
    CheckpointSaveReport,
    DEFAULT_BUNDLE_THRESHOLD_BYTES,
    DEFAULT_MAX_CHUNK_BYTES,
    LAYOUT_VERSION,
    MANIFEST_FILENAME,
    QUANTIZER_REVISION,
    TOKENIZER_FILENAME,
    _DSPARK_SCALAR_FIELDS,
    _MAIN_SCALAR_FIELDS,
    _choose_axis0_slices,
    _dtype_to_name,
    _packed_byte_shape_and_size,
    _split_gcs_uri,
    _write_object,
    pack_int4_to_u8_jax,
)
from models.inkling2_small.serving.moe_expert_load_tracker import (
    IDENTITY_EXPERT_PERMUTATION_SHA256,
    resolve_expert_permutation,
)

UNCENSORED_HF_REPO = "benthecarman/Inkling-2-Small-uncensored"
UNCENSORED_HF_REVISION = "71d34fecf8627cb6bb747574141aebb3141933fb"
OFFICIAL_MXFP8_HF_REPO = "thinkingmachines/Inkling-2-Small-MXFP8"
OFFICIAL_MXFP8_HF_REVISION = "14f2cb29a5d0f4c1fda8f645fa339e936c2147a2"
OFFICIAL_HF_REPO = "thinkingmachines/Inkling-2-Small"
OFFICIAL_HF_REVISION = "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
NVFP4_GPTQ_HF_REPO = "btbtyler09/Inkling-2-Small-NVFP4"
NVFP4_GPTQ_HF_REVISION = "b3ad9efcc3821a212aa3a87ee33fc96aa94465bf"


def _build_e4m3_table() -> np.ndarray:
    codes = np.arange(256, dtype=np.uint8)
    exponent = ((codes & 0x7F) >> 3).astype(np.int32)
    mantissa = (codes & 7).astype(np.float32)
    values = np.where(
        exponent == 0,
        np.ldexp(mantissa, -9),
        np.ldexp(1.0 + mantissa / 8.0, exponent - 7),
    )
    values = np.where(codes & 0x80, -values, values)
    values[(codes & 0x7F) == 0x7F] = np.nan
    return values.astype(np.float32)


_E4M3_NP = _build_e4m3_table()
_E2M1_NP = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


@dataclass(frozen=True)
class SafetensorsTensorEntry:
    name: str
    shard_file: str
    dtype: str
    shape: tuple[int, ...]
    abs_offset: int
    nbytes: int


@dataclass(frozen=True)
class SafetensorsRepoIndex:
    base_source: str          # HF resolve base URL, gs:// prefix, https:// prefix, or local dir
    is_url: bool
    config: dict[str, Any]
    quant_groups: dict[str, dict[str, Any]]
    tensors: dict[str, SafetensorsTensorEntry]
    manifest_sha256: dict[str, str]   # optional tensor_name -> expected sha256_merged


def resolve_safetensors_base(source: str) -> tuple[str, bool]:
    """Normalize `hf://org/repo@rev`, `org/repo@rev`, `gs://...`, `https://...`, or local path."""
    s = source.strip()
    if s.startswith("hf://"):
        s = s[len("hf://") :]
    if s.startswith("http://") or s.startswith("https://") or s.startswith("gs://"):
        return s.rstrip("/"), True
    p = Path(s).expanduser()
    if p.exists():
        return str(p.resolve()), False
    # Treat `org/repo` or `org/repo@rev` as Hugging Face Hub repository
    if "/" in s and not s.startswith(".") and not s.startswith("/"):
        repo_part, sep, rev_part = s.partition("@")
        rev = rev_part if sep and rev_part else (
            UNCENSORED_HF_REVISION if repo_part == UNCENSORED_HF_REPO else "main"
        )
        return f"https://huggingface.co/{repo_part}/resolve/{rev}", True
    return str(p), False


def _join_src(base_source: str, is_url: bool, rel_name: str) -> str:
    rel = rel_name.lstrip("/")
    if is_url:
        return f"{base_source}/{rel}"
    return str(Path(base_source) / rel)


def _read_src_bytes(base_source: str, is_url: bool, rel_name: str, offset: int = 0, nbytes: int | None = None) -> bytes:
    target = _join_src(base_source, is_url, rel_name)
    if not is_url:
        p = Path(target)
        with p.open("rb") as fh:
            if offset:
                fh.seek(offset)
            return fh.read() if nbytes is None else fh.read(nbytes)
    fast_target = _resolve_fast_url(target)
    if nbytes is not None:
        return bytes(_st_fetch_bytes_parallel(fast_target, True, offset, nbytes, max_workers=16))
    tmp = Path(f"/tmp/st_meta_{os.getpid()}_{hashlib.sha1(target.encode()).hexdigest()[:12]}")
    try:
        download_file_parallel(fast_target, tmp, max_workers=32)
        return tmp.read_bytes()
    finally:
        tmp.unlink(missing_ok=True)


def _try_read_src_json(base_source: str, is_url: bool, rel_name: str) -> dict[str, Any] | None:
    try:
        raw = _read_src_bytes(base_source, is_url, rel_name)
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None


def parse_safetensors_repo_index(source: str = f"{UNCENSORED_HF_REPO}@{UNCENSORED_HF_REVISION}") -> SafetensorsRepoIndex:
    """Index config, quant groups, MANIFEST checksums, and all safetensors shard headers."""
    base, is_url = resolve_safetensors_base(source)
    cfg = _try_read_src_json(base, is_url, "config.json")
    if cfg is None:
        raise FileNotFoundError(f"Could not read config.json from {source!r} ({base})")

    qcfg = _try_read_src_json(base, is_url, "hf_quant_config.json") or {}
    quant_groups: dict[str, dict[str, Any]] = {}
    for grp in qcfg.get("model", {}).get("parameter_groups", []):
        for tname in grp.get("tensors", []):
            quant_groups[tname] = grp

    manifest_sha: dict[str, str] = {}
    man = _try_read_src_json(base, is_url, "MANIFEST.json")
    if isinstance(man, dict) and isinstance(man.get("tensors"), dict):
        for tname, meta in man["tensors"].items():
            if isinstance(meta, dict) and meta.get("sha256_merged"):
                manifest_sha[tname] = str(meta["sha256_merged"]).lower()

    idx_json = _try_read_src_json(base, is_url, "model.safetensors.index.json")
    if idx_json is not None and "weight_map" in idx_json:
        shard_files = sorted(set(idx_json["weight_map"].values()))
    else:
        shard_files = ["model.safetensors"]

    def _read_shard_hdr(sfile: str) -> tuple[str, int, dict[str, Any]]:
        raw8 = _read_src_bytes(base, is_url, sfile, 0, 8)
        if len(raw8) != 8:
            raise ValueError(f"Truncated safetensors header length in {sfile}")
        hlen = struct.unpack("<Q", raw8)[0]
        hraw = _read_src_bytes(base, is_url, sfile, 8, hlen)
        return sfile, 8 + hlen, json.loads(hraw.decode("utf-8"))

    tensors: dict[str, SafetensorsTensorEntry] = {}
    with ThreadPoolExecutor(max_workers=min(24, max(1, len(shard_files)))) as pool:
        for sfile, data_start, hdr in pool.map(_read_shard_hdr, shard_files):
            for tname, meta in hdr.items():
                if tname == "__metadata__":
                    continue
                off_lo, off_hi = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                tensors[tname] = SafetensorsTensorEntry(
                    name=tname,
                    shard_file=sfile,
                    dtype=str(meta["dtype"]),
                    shape=tuple(int(d) for d in meta["shape"]),
                    abs_offset=data_start + off_lo,
                    nbytes=off_hi - off_lo,
                )

    return SafetensorsRepoIndex(
        base_source=base,
        is_url=is_url,
        config=cfg,
        quant_groups=quant_groups,
        tensors=tensors,
        manifest_sha256=manifest_sha,
    )


_CDN_URL_CACHE: dict[str, tuple[str, float]] = {}
_CDN_URL_LOCK = threading.Lock()
_ST_HTTP_POOL_LOCK = threading.Lock()
_ST_HTTP_POOL: ThreadPoolExecutor | None = None
_ST_HTTP_POOL_SIZE: int = 0


def _get_st_http_pool(max_workers: int = 48) -> ThreadPoolExecutor:
    """Return an HTTP Range ThreadPoolExecutor sized to at least `max_workers` (never poisoned by small metadata reads)."""
    global _ST_HTTP_POOL, _ST_HTTP_POOL_SIZE
    want = max(16, int(max_workers))
    with _ST_HTTP_POOL_LOCK:
        if _ST_HTTP_POOL is None or _ST_HTTP_POOL_SIZE < want:
            _ST_HTTP_POOL = ThreadPoolExecutor(max_workers=want, thread_name_prefix="st-http")
            _ST_HTTP_POOL_SIZE = want
        return _ST_HTTP_POOL


def _st_fetch_bytes_parallel(
    source: str,
    is_url: bool,
    start: int,
    nbytes: int,
    *,
    max_workers: int = 48,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> bytearray:
    if not is_url or nbytes <= chunk_bytes:
        return fetch_bytes_parallel(source, is_url, start, nbytes, max_workers=max_workers, chunk_bytes=chunk_bytes)
    out = bytearray(nbytes)
    n_chunks = (nbytes + chunk_bytes - 1) // chunk_bytes

    def _get(idx: int) -> tuple[int, bytes]:
        c_off = idx * chunk_bytes
        c_len = min(chunk_bytes, nbytes - c_off)
        return c_off, _http_fetch_range(source, start + c_off, start + c_off + c_len - 1)

    pool = _get_st_http_pool(max_workers=max_workers)
    futs = [pool.submit(_get, idx) for idx in range(n_chunks)]
    mv = memoryview(out)
    for fut in futs:
        c_off, chunk = fut.result()
        mv[c_off : c_off + len(chunk)] = chunk
    return out


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _resolve_fast_url(url: str, *, force_refresh: bool = False) -> str:
    """Resolve Hugging Face 302 redirects once per shard (e.g. to `us.gcp.cdn.hf.co`, 10x faster)."""
    if "huggingface.co/" not in url:
        return url
    now = time.monotonic()
    with _CDN_URL_LOCK:
        cached = _CDN_URL_CACHE.get(url)
        if not force_refresh and cached is not None and cached[1] > now:
            return cached[0]
    opener = urllib.request.build_opener(_NoRedirectHandler)
    resolved = url
    try:
        opener.open(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "torad-tpu/1.0"}), timeout=15)
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308):
            loc = exc.headers.get("Location")
            if loc:
                resolved = urljoin(url, loc)
    except Exception:
        resolved = url
    with _CDN_URL_LOCK:
        _CDN_URL_CACHE[url] = (resolved, now + 480.0)
    return resolved


def _resolve_cdn_or_orig(target: str, is_url: bool) -> str:
    return _resolve_fast_url(target) if is_url else target


def _fetch_tensor_batch(
    repo_idx: SafetensorsRepoIndex,
    names: list[str],
    *,
    max_workers: int = 32,
    verify_manifest: bool = True,
) -> dict[str, bytearray]:
    """Fetch a batch of tensors across 1+ shard files, coalescing contiguous spans per shard."""
    by_shard: dict[str, list[SafetensorsTensorEntry]] = {}
    for name in names:
        ent = repo_idx.tensors[name]
        by_shard.setdefault(ent.shard_file, []).append(ent)

    out: dict[str, bytearray] = {}
    for sfile, entries in by_shard.items():
        entries_sorted = sorted(entries, key=lambda e: e.abs_offset)
        spans: list[list[SafetensorsTensorEntry]] = []
        for ent in entries_sorted:
            if not spans:
                spans.append([ent])
                continue
            prev_end = spans[-1][-1].abs_offset + spans[-1][-1].nbytes
            gap = ent.abs_offset - prev_end
            if 0 <= gap <= (16 << 20):
                spans[-1].append(ent)
            else:
                spans.append([ent])

        orig_target = _join_src(repo_idx.base_source, repo_idx.is_url, sfile)
        fast_target = _resolve_cdn_or_orig(orig_target, repo_idx.is_url)
        for grp in spans:
            s_lo = grp[0].abs_offset
            s_hi = grp[-1].abs_offset + grp[-1].nbytes
            try:
                raw_span = _st_fetch_bytes_parallel(
                    fast_target, repo_idx.is_url, s_lo, s_hi - s_lo, max_workers=max_workers
                )
            except Exception:
                if repo_idx.is_url and fast_target != orig_target:
                    fast_target = _resolve_fast_url(orig_target, force_refresh=True)
                    raw_span = _st_fetch_bytes_parallel(
                        fast_target, repo_idx.is_url, s_lo, s_hi - s_lo, max_workers=max_workers
                    )
                else:
                    raise
            mv = memoryview(raw_span)
            for ent in grp:
                rel_lo = ent.abs_offset - s_lo
                tb = bytearray(mv[rel_lo : rel_lo + ent.nbytes])
                if verify_manifest and ent.name in repo_idx.manifest_sha256:
                    got_sha = hashlib.sha256(tb).hexdigest()
                    exp_sha = repo_idx.manifest_sha256[ent.name]
                    if got_sha != exp_sha:
                        raise ValueError(
                            f"Safetensors SHA-256 mismatch on {ent.name}: got {got_sha}, expected {exp_sha}"
                        )
                out[ent.name] = tb
    return out


def _bf16_u16_to_f32_np(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _f32_to_bf16_u16_np(f32: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even FP32 -> BF16 raw uint16 (matches JAX `astype(jnp.bfloat16)`)."""
    arr = np.asarray(f32, dtype=np.float32)
    u32 = arr.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        rounded = np.where(is_nan, (u32 >> np.uint32(16)).astype(np.uint16) | np.uint16(0x0040), rounded)
    return rounded


def _decode_st_f32(raw: bytes | bytearray | memoryview, entry: SafetensorsTensorEntry) -> np.ndarray:
    mv = memoryview(raw).cast("B")
    dt = entry.dtype
    if dt == "F32":
        return np.frombuffer(mv, dtype="<f4").reshape(entry.shape).copy()
    if dt == "BF16":
        u16 = np.frombuffer(mv, dtype="<u2").reshape(entry.shape)
        return _bf16_u16_to_f32_np(u16)
    if dt == "F16":
        return np.frombuffer(mv, dtype="<f2").reshape(entry.shape).astype(np.float32)
    if dt == "F8_E4M3":
        u8 = np.frombuffer(mv, dtype=np.uint8).reshape(entry.shape)
        return _E4M3_NP[u8]
    raise ValueError(f"Unsupported float tensor dtype {dt!r} for {entry.name}")


def _decode_st_bf16_u16(raw: bytes | bytearray | memoryview, entry: SafetensorsTensorEntry) -> np.ndarray:
    mv = memoryview(raw).cast("B")
    if entry.dtype == "BF16":
        return np.frombuffer(mv, dtype="<u2").reshape(entry.shape).copy()
    return _f32_to_bf16_u16_np(_decode_st_f32(raw, entry))


def _pack_sconv_8c(w_c4: np.ndarray) -> np.ndarray:
    out_8c = np.zeros((8, w_c4.shape[0]), dtype=np.float32)
    out_8c[:4, :] = w_c4.T
    return out_8c


def _pack_tp4_gu_np(wg: np.ndarray, wu: np.ndarray) -> np.ndarray:
    i_loc = int(wg.shape[-1])
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    if tail_cols == 0:
        return np.concatenate([wg, wu], axis=-1)
    return np.concatenate(
        [wg[..., :main_cols], wu[..., :main_cols], wg[..., main_cols:], wu[..., main_cols:]],
        axis=-1,
    )


def _pack_int4_i8_to_u8_np(q_i8: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(q_i8).view(np.uint8)
    if u.shape[-1] % 2 != 0:
        pad_cfg = [(0, 0)] * (u.ndim - 1) + [(0, 1)]
        u = np.pad(u, pad_cfg, constant_values=np.uint8(0))
    return ((u[..., 0::2] & np.uint8(0x0F)) | ((u[..., 1::2] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)


def _quantize_w4a8_mse_np(w_f32: np.ndarray, group_size: int, *, pad_scales_to_8: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact host NumPy counterpart of `quantize_w4a8_jax(..., mse_clip_search=True)`."""
    be, k_dim, n_dim = w_f32.shape
    ng = k_dim // group_size
    wg = w_f32.reshape(be, ng, group_size, n_dim)
    amax = np.max(np.abs(wg), axis=2)
    best_u16 = _f32_to_bf16_u16_np(np.maximum(amax / np.float32(7.0), np.float32(1e-12)))
    sc0 = _bf16_u16_to_f32_np(best_u16)[:, :, None, :]
    q0 = np.clip(np.rint(wg / sc0), -7.0, 7.0)
    d0 = wg - q0 * sc0
    best_err = np.sum(d0 * d0, axis=2)
    for cf in (0.95, 0.90, 0.85):
        cand_u16 = _f32_to_bf16_u16_np(np.maximum((amax * np.float32(cf)) / np.float32(7.0), np.float32(1e-12)))
        cand_exp = _bf16_u16_to_f32_np(cand_u16)[:, :, None, :]
        qc = np.clip(np.rint(wg / cand_exp), -7.0, 7.0)
        dc = wg - qc * cand_exp
        cerr = np.sum(dc * dc, axis=2)
        better = cerr < best_err
        best_err = np.where(better, cerr, best_err)
        best_u16 = np.where(better, cand_u16, best_u16)
    fexp = _bf16_u16_to_f32_np(best_u16)[:, :, None, :]
    qi8 = np.clip(np.rint(wg / fexp), -7.0, 7.0).astype(np.int8).reshape(be, k_dim, n_dim)
    if pad_scales_to_8 and (ng % 8 != 0):
        pad_g = 8 - (ng % 8)
        best_u16 = np.pad(best_u16, [(0, 0), (0, pad_g), (0, 0)], constant_values=np.uint16(0))
    return qi8, best_u16


def _make_cpu_parallel_moe_tp4_quantizer(
    scheme: str,
    inter: int,
    hidden: int,
    num_chips: int,
    group_size: int,
    *,
    num_threads: int | None = None,
):
    """Multi-threaded L3-local NumPy MoE dequant+W4A8 packer (10x lower RSS & 3x faster than XLA CPU gather)."""
    if num_threads is None:
        num_threads = min(24, max(1, os.cpu_count() or 8))
    i_loc = inter // num_chips
    k_groups = w4a8_padded_num_groups(hidden, group_size)
    n_g_full = inter // group_size
    n_g_loc = i_loc // group_size

    def _pack_chunk_f32(w13: np.ndarray, w2: np.ndarray):
        be = w13.shape[0]
        w_gate = np.ascontiguousarray(np.swapaxes(w13[:, 0::2, :], 1, 2))
        w_up = np.ascontiguousarray(np.swapaxes(w13[:, 1::2, :], 1, 2))
        w_dn = np.ascontiguousarray(np.swapaxes(w2, 1, 2))

        wg_i8, wg_sc = _quantize_w4a8_mse_np(w_gate, group_size, pad_scales_to_8=True)
        wu_i8, wu_sc = _quantize_w4a8_mse_np(w_up, group_size, pad_scales_to_8=True)
        wd_i8, wd_sc = _quantize_w4a8_mse_np(w_dn, group_size, pad_scales_to_8=True)

        wg_4 = wg_i8.reshape(be, hidden, num_chips, i_loc).transpose(2, 0, 1, 3)
        wu_4 = wu_i8.reshape(be, hidden, num_chips, i_loc).transpose(2, 0, 1, 3)
        gu_u8_4 = _pack_int4_i8_to_u8_np(_pack_tp4_gu_np(wg_4, wu_4))

        wgs_4 = wg_sc.reshape(be, k_groups, num_chips, i_loc).transpose(2, 0, 1, 3)
        wus_4 = wu_sc.reshape(be, k_groups, num_chips, i_loc).transpose(2, 0, 1, 3)
        gu_sc_u16 = np.ascontiguousarray(_pack_tp4_gu_np(wgs_4, wus_4))

        dn_i8_4 = wd_i8.reshape(be, num_chips, i_loc, hidden).transpose(1, 0, 2, 3)
        dn_u8_4 = _pack_int4_i8_to_u8_np(dn_i8_4)
        dn_sc_raw = wd_sc[:, :n_g_full, :].reshape(be, num_chips, n_g_loc, hidden).transpose(1, 0, 2, 3)
        if n_g_loc % 8 != 0:
            dn_sc_u16 = np.pad(
                dn_sc_raw, [(0, 0), (0, 0), (0, 8 - (n_g_loc % 8)), (0, 0)], constant_values=np.uint16(0)
            )
        else:
            dn_sc_u16 = np.ascontiguousarray(dn_sc_raw)
        return gu_u8_4, gu_sc_u16, dn_u8_4, dn_sc_u16

    worker_pool = ThreadPoolExecutor(max_workers=min(24, num_threads), thread_name_prefix="moe-q4")

    def _run_batch(*args: np.ndarray):
        total_e = int(args[0].shape[0])
        sub = max(1, min(2, total_e))
        ranges = [(i, min(i + sub, total_e)) for i in range(0, total_e, sub)]

        def _do_range(lo_hi: tuple[int, int]):
            lo, hi = lo_hi
            be = hi - lo
            if scheme == "nvfp4_nearest":
                w13_u8, w13_sc, w13_am, w13_dn, w2_u8, w2_sc, w2_am, w2_dn = args
                v13 = np.empty((be, w13_u8.shape[1], w13_u8.shape[2] * 2), dtype=np.float32)
                v13[:, :, 0::2] = _E2M1_NP[w13_u8[lo:hi] & 0x0F]
                v13[:, :, 1::2] = _E2M1_NP[w13_u8[lo:hi] >> 4]
                v13.reshape(be, v13.shape[1], -1, 16)[:] *= (
                    _E4M3_NP[w13_sc[lo:hi]] * (w13_am[lo:hi].astype(np.float32) / np.float32(w13_dn.reshape(-1)[0]))[:, None, None]
                )[..., None]

                v2 = np.empty((be, w2_u8.shape[1], w2_u8.shape[2] * 2), dtype=np.float32)
                v2[:, :, 0::2] = _E2M1_NP[w2_u8[lo:hi] & 0x0F]
                v2[:, :, 1::2] = _E2M1_NP[w2_u8[lo:hi] >> 4]
                v2.reshape(be, v2.shape[1], -1, 16)[:] *= (
                    _E4M3_NP[w2_sc[lo:hi]] * (w2_am[lo:hi].astype(np.float32) / np.float32(w2_dn.reshape(-1)[0]))[:, None, None]
                )[..., None]
                return _pack_chunk_f32(v13, v2)

            if scheme == "mxfp8_nearest":
                w13_u8, w13_sc, w2_u8, w2_sc = args
                v13 = _E4M3_NP[w13_u8[lo:hi]].copy()
                b13 = np.ldexp(np.ones_like(w13_sc[lo:hi], dtype=np.float32), w13_sc[lo:hi].astype(np.int32) - 127)
                v13.reshape(be, v13.shape[1], -1, 32)[:] *= b13[..., None]

                v2 = _E4M3_NP[w2_u8[lo:hi]].copy()
                b2 = np.ldexp(np.ones_like(w2_sc[lo:hi], dtype=np.float32), w2_sc[lo:hi].astype(np.int32) - 127)
                v2.reshape(be, v2.shape[1], -1, 32)[:] *= b2[..., None]
                return _pack_chunk_f32(v13, v2)

            w13_f, w2_f = args
            return _pack_chunk_f32(w13_f[lo:hi], w2_f[lo:hi])

        if len(ranges) == 1:
            return _do_range(ranges[0])
        parts = list(worker_pool.map(_do_range, ranges))
        return tuple(np.concatenate([p[idx] for p in parts], axis=1) for idx in range(4))

    return _run_batch


# ---------------------------------------------------------------------------
# JAX-Accelerated Single-Hop MoE Dequant (NVFP4 / MXFP8 / Float) + TP=4 W4A8
# ---------------------------------------------------------------------------
def _make_moe_tp4_batch_quantizer(
    scheme: str,
    batch_e: int,
    inter: int,
    hidden: int,
    num_chips: int,
    group_size: int,
    device: Any,
    *,
    force_jax: bool = False,
):
    if not force_jax and getattr(device, "platform", "") == "cpu":
        return _make_cpu_parallel_moe_tp4_quantizer(scheme, inter, hidden, num_chips, group_size)
    """Build a `@jax.jit` kernel on `device` returning packed per-chip TP=4 uint8/uint16 slices.

    Outputs for `batch_e` experts across `num_chips=4`:
      - `gu_u8`: `(num_chips, batch_e, hidden, i_loc)` `uint8` (`int4_packed_u8` of `(hidden, 2*i_loc)`)
      - `gu_sc_u16`: `(num_chips, batch_e, k_groups, 2 * i_loc)` `uint16` (raw `bfloat16`)
      - `dn_u8`: `(num_chips, batch_e, i_loc, hidden // 2)` `uint8` (`int4_packed_u8` of `(i_loc, hidden)`)
      - `dn_sc_u16`: `(num_chips, batch_e, i_loc_groups, hidden)` `uint16` (raw `bfloat16`)
    """
    i_loc = inter // num_chips
    k_groups = w4a8_padded_num_groups(hidden, group_size)
    n_g_full = inter // group_size
    n_g_loc = i_loc // group_size
    e4m3_jnp = jnp.asarray(_E4M3_NP, dtype=jnp.float32)
    e2m1_jnp = jnp.asarray(_E2M1_NP, dtype=jnp.float32)

    def _dequant_nvfp4(packed_u8: jax.Array, scale_u8: jax.Array, amax_e: jax.Array, denom: jax.Array) -> jax.Array:
        # packed_u8: (be, rows, cols // 2), scale_u8: (be, rows, cols // 16)
        lo = e2m1_jnp[(packed_u8 & jnp.uint8(0x0F)).astype(jnp.int32)]
        hi = e2m1_jnp[(packed_u8 >> jnp.uint8(4)).astype(jnp.int32)]
        vals = jnp.stack([lo, hi], axis=-1).reshape(packed_u8.shape[0], packed_u8.shape[1], packed_u8.shape[2] * 2)
        blk_sc = e4m3_jnp[scale_u8.astype(jnp.int32)]
        outer = (amax_e.astype(jnp.float32) / denom.astype(jnp.float32).reshape(()))[:, None, None]
        eff_sc = blk_sc * outer
        vals = (vals.reshape(vals.shape[0], vals.shape[1], -1, 16) * eff_sc[..., None]).reshape(vals.shape)
        return vals

    def _dequant_mxfp8(packed_u8: jax.Array, scale_u8: jax.Array) -> jax.Array:
        vals = e4m3_jnp[packed_u8.astype(jnp.int32)]
        blk_sc = jnp.ldexp(jnp.ones_like(scale_u8, dtype=jnp.float32), scale_u8.astype(jnp.int32) - jnp.int32(127))
        vals = (vals.reshape(vals.shape[0], vals.shape[1], -1, 32) * blk_sc[..., None]).reshape(vals.shape)
        return vals

    @jax.jit
    def _quant_from_w13_w2_f32(w13: jax.Array, w2: jax.Array):
        # In Inkling2 safetensors, w13 rows are INTERLEAVED: 0::2 = gate, 1::2 = up!
        w_gate = jnp.swapaxes(w13[:, 0::2, :], 1, 2)  # (be, hidden, inter)
        w_up = jnp.swapaxes(w13[:, 1::2, :], 1, 2)    # (be, hidden, inter)
        w_dn = jnp.swapaxes(w2, 1, 2)                 # (be, inter, hidden)

        wg_i4, wg_sc = quantize_w4a8_jax(w_gate, group_size=group_size, pad_scales_to_8=True)
        wu_i4, wu_sc = quantize_w4a8_jax(w_up, group_size=group_size, pad_scales_to_8=True)
        wd_i4, wd_sc = quantize_w4a8_jax(w_dn, group_size=group_size, pad_scales_to_8=True)

        wg_4 = wg_i4.reshape(batch_e, hidden, num_chips, i_loc).transpose(2, 0, 1, 3)
        wu_4 = wu_i4.reshape(batch_e, hidden, num_chips, i_loc).transpose(2, 0, 1, 3)
        gu_i4_4 = pack_tp4_gu_weights_jax(wg_4, wu_4)  # (C, be, hidden, 2 * i_loc) int4
        gu_u8_4 = pack_int4_to_u8_jax(gu_i4_4)

        wgs_4 = wg_sc.reshape(batch_e, k_groups, num_chips, i_loc).transpose(2, 0, 1, 3)
        wus_4 = wu_sc.reshape(batch_e, k_groups, num_chips, i_loc).transpose(2, 0, 1, 3)
        gu_sc_4 = pack_tp4_gu_weights_jax(wgs_4, wus_4)  # (C, be, k_groups, 2 * i_loc) bf16
        gu_sc_u16 = lax.bitcast_convert_type(gu_sc_4, jnp.uint16)

        dn_i4_4 = wd_i4.reshape(batch_e, num_chips, i_loc, hidden).transpose(1, 0, 2, 3)
        dn_u8_4 = pack_int4_to_u8_jax(dn_i4_4)
        dn_sc_raw = wd_sc[:, :n_g_full, :].reshape(batch_e, num_chips, n_g_loc, hidden).transpose(1, 0, 2, 3)
        dn_sc_4 = pad_w4a8_scales_to_8(dn_sc_raw)
        dn_sc_u16 = lax.bitcast_convert_type(dn_sc_4, jnp.uint16)
        return gu_u8_4, gu_sc_u16, dn_u8_4, dn_sc_u16

    if scheme == "nvfp4_nearest":
        @jax.jit
        def _run_nvfp4(w13_u8, w13_sc_u8, w13_amax, w13_den, w2_u8, w2_sc_u8, w2_amax, w2_den):
            w13 = _dequant_nvfp4(w13_u8, w13_sc_u8, w13_amax, w13_den)
            w2 = _dequant_nvfp4(w2_u8, w2_sc_u8, w2_amax, w2_den)
            return _quant_from_w13_w2_f32(w13, w2)

        def _call(*np_args: np.ndarray):
            dev_args = tuple(jax.device_put(a, device) for a in np_args)
            return tuple(np.asarray(x) for x in _run_nvfp4(*dev_args))
        return _call

    if scheme == "mxfp8_nearest":
        @jax.jit
        def _run_mxfp8(w13_u8, w13_sc_u8, w2_u8, w2_sc_u8):
            w13 = _dequant_mxfp8(w13_u8, w13_sc_u8)
            w2 = _dequant_mxfp8(w2_u8, w2_sc_u8)
            return _quant_from_w13_w2_f32(w13, w2)

        def _call(*np_args: np.ndarray):
            dev_args = tuple(jax.device_put(a, device) for a in np_args)
            return tuple(np.asarray(x) for x in _run_mxfp8(*dev_args))
        return _call

    if scheme == "float":
        def _call(w13_f32: np.ndarray, w2_f32: np.ndarray):
            return tuple(
                np.asarray(x)
                for x in _quant_from_w13_w2_f32(
                    jax.device_put(w13_f32, device),
                    jax.device_put(w2_f32, device),
                )
            )
        return _call

    raise ValueError(f"Unsupported MoE expert quantization scheme: {scheme!r}")


def _extract_layer_tensor_names(
    repo_idx: SafetensorsRepoIndex, layer_idx: int, *, include_moe: bool = True
) -> list[str]:
    p = f"model.llm.layers.{layer_idx}."
    names = [
        k for k in repo_idx.tensors
        if k.startswith(p) and (include_moe or ".mlp.experts." not in k)
    ]
    mlp_q = f"model.llm.attn_res.mlp_queries.{layer_idx}"
    if mlp_q in repo_idx.tensors:
        names.append(mlp_q)
    if layer_idx >= 1:
        attn_q = f"model.llm.attn_res.attn_queries.{layer_idx - 1}"
        if attn_q in repo_idx.tensors:
            names.append(attn_q)
    return sorted(names)


_RESUME_LEDGER_FILENAME = "_resume_hashes.json"
_RESUME_PERM_KEY = "__expert_permutation_sha256__"


def permute_safetensors_router_weights(
    router_w: np.ndarray,
    router_b: np.ndarray,
    layer_perm: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Permute `(D, E)` router weight columns and `(E,)` bias by `layer_perm`."""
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


def select_safetensors_permuted_experts(
    arr: np.ndarray,
    start_e: int,
    end_e: int,
    layer_perm: np.ndarray | None,
) -> np.ndarray:
    """Select expert batch `[start_e:end_e]` along axis 0, gathering through `layer_perm` when set."""
    if layer_perm is None:
        return arr[start_e:end_e]
    idx = np.asarray(layer_perm[start_e:end_e], dtype=np.intp)
    return np.ascontiguousarray(arr[idx])

def _whole_slice_cached_layers(
    layer_cached: list[bool], slices_by_leaf: dict[str, list[tuple[int, int]]]
) -> list[bool]:
    """Keep a layer cached only if every slice that holds it is cached end to end.

    Leaves are cut at different layer boundaries (one-layer INT4 slices, two-layer scale slices), so a
    run stopped mid-layer can leave one layer cached and its slice-mate not. A slice is rebuilt from
    all its layers, so both are recomputed.
    """
    out = list(layer_cached)
    changed = True
    while changed:
        changed = False
        for slices in slices_by_leaf.values():
            for lo, hi in slices:
                if any(out[lo:hi]) and not all(out[lo:hi]):
                    out[lo:hi] = [False] * (hi - lo)
                    changed = True
    return out


def _load_resume_state(
    dest_prefix: str,
    *,
    expected_perm_sha: str = IDENTITY_EXPERT_PERMUTATION_SHA256,
) -> tuple[dict[str, int], dict[str, str]]:
    """Return `(existing_sizes_by_rel, existing_sha256_by_rel)` from `dest_prefix` if any."""
    sizes: dict[str, int] = {}
    shas: dict[str, str] = {}
    try:
        if dest_prefix.startswith("gs://"):
            bucket, pfx = _split_gcs_uri(dest_prefix)
            norm_pfx = pfx.strip("/") + "/"
            tok = _get_gcs_bearer_token()
            if not tok:
                return {}, {}
            page_tok: str | None = None
            while True:
                q: dict[str, str] = {"prefix": norm_pfx, "maxResults": "1000"}
                if page_tok:
                    q["pageToken"] = page_tok
                url = f"https://storage.googleapis.com/storage/v1/b/{quote(bucket, safe='')}/o?{urlencode(q)}"
                req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for item in data.get("items", []):
                    name = str(item.get("name", ""))
                    if name.startswith(norm_pfx) and len(name) > len(norm_pfx):
                        sizes[name[len(norm_pfx) :]] = int(item.get("size", 0))
                page_tok = data.get("nextPageToken")
                if not page_tok:
                    break
            if _RESUME_LEDGER_FILENAME in sizes:
                l_obj = quote(norm_pfx + _RESUME_LEDGER_FILENAME, safe="")
                l_url = f"https://storage.googleapis.com/storage/v1/b/{quote(bucket, safe='')}/o/{l_obj}?alt=media"
                req = urllib.request.Request(l_url, headers={"Authorization": f"Bearer {tok}"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw_j = json.loads(resp.read().decode("utf-8"))
                if isinstance(raw_j, dict):
                    ledger_perm = str(raw_j.get(_RESUME_PERM_KEY) or IDENTITY_EXPERT_PERMUTATION_SHA256)
                    if ledger_perm != expected_perm_sha:
                        return {}, {}
                    shas = {
                        str(k): str(v)
                        for k, v in raw_j.items()
                        if k != _RESUME_PERM_KEY and isinstance(v, str) and len(v) == 64
                    }
        else:
            root = Path(dest_prefix)
            if root.is_dir():
                for fp in root.rglob("*"):
                    if fp.is_file():
                        sizes[fp.relative_to(root).as_posix()] = fp.stat().st_size
                lp = root / _RESUME_LEDGER_FILENAME
                if lp.is_file():
                    raw_j = json.loads(lp.read_text(encoding="utf-8"))
                    if isinstance(raw_j, dict):
                        ledger_perm = str(raw_j.get(_RESUME_PERM_KEY) or IDENTITY_EXPERT_PERMUTATION_SHA256)
                        if ledger_perm != expected_perm_sha:
                            return {}, {}
                        shas = {
                            str(k): str(v)
                            for k, v in raw_j.items()
                            if k != _RESUME_PERM_KEY and isinstance(v, str) and len(v) == 64
                        }
    except Exception as exc:
        print(f"[st_convert] Resume probe warning (starting fresh where needed): {exc}", flush=True)
    return sizes, shas


def _convert_dense_layer_per_chip(
    repo_idx: SafetensorsRepoIndex,
    raw_map: dict[str, bytearray],
    layer_idx: int,
    *,
    is_swa: bool,
    hidden: int,
    n_experts: int,
    num_chips: int,
    swa_fields: dict[str, list[list[np.ndarray]]],
    glob_fields: dict[str, list[list[np.ndarray]]],
    layer_perm: np.ndarray | None = None,
) -> None:
    """Convert all non-MoE tensors of layer `layer_idx` into per-chip raw NumPy arrays.

    Note: `bfloat16` fields store raw `uint16` (`<u2`) arrays so downstream bundle/chunk
    serialization writes bit-exact `BF16` bytes without needing `ml_dtypes` on host NumPy.
    """
    p = f"model.llm.layers.{layer_idx}."

    def _f32(full_name: str) -> np.ndarray:
        return _decode_st_f32(raw_map[full_name], repo_idx.tensors[full_name])

    w_q = _f32(p + "attn.wq_du.weight").T              # (D, 6144)
    w_gate = _f32(p + "attn.gate_attn.weight").T       # (D, 6144)
    w_k = _f32(p + "attn.wk_dv.weight").T              # (D, 1024)
    w_v = _f32(p + "attn.wv_dv.weight").T              # (D, 1024)
    w_rel = _f32(p + "attn.wr_du.weight").T            # (D, 768)
    w_sink = _f32(p + "attn.attn_sink_proj.weight").T  # (D, 48)
    w_o = _f32(p + "attn.wo_ud.weight").T              # (6144, D)

    q_clip = _f32(p + "attn.q_l2_clip.scale").astype(np.float32)       # (48, 128)
    rel_clip = _f32(p + "attn.rel_l2_clip.scale").astype(np.float32)   # (48, 16)
    # Safetensors stores rel_logits_proj.proj as (16, 1024); GGUF/TPU rel_bias is .T = (1024, 16)
    rel_proj = _f32(p + "attn.rel_logits_proj.proj")                   # (16, 1024)
    rel_bias_f32 = np.ascontiguousarray(rel_proj.T, dtype=np.float32)  # (1024, 16)
    rel_bias_u16 = _f32_to_bf16_u16_np(rel_bias_f32)
    rel_bias_rev_t_u16 = np.ascontiguousarray(rel_bias_u16[::-1, :].T) # (16, 1024) bf16 u16

    attn_post_conv = _f32(p + "attn_sconv.weight").squeeze(1).astype(np.float32)  # (D, 4)
    ffn_post_conv = _f32(p + "mlp_sconv.weight").squeeze(1).astype(np.float32)    # (D, 4)
    ffn_norm = _f32(p + "mlp_norm.weight").astype(np.float32)                     # (D,)
    ffn_res_q = _f32(f"model.llm.attn_res.mlp_queries.{layer_idx}").astype(np.float32)
    router_w_f32 = _f32(p + "mlp.gate.weight").T.astype(np.float32)               # (D, 384)
    router_b = (
        _f32(p + "mlp.gate.bias").astype(np.float32)
        if (p + "mlp.gate.bias") in raw_map
        else np.zeros((n_experts,), dtype=np.float32)
    )
    router_w_f32, router_b = permute_safetensors_router_weights(router_w_f32, router_b, layer_perm)
    router_w_u16 = _f32_to_bf16_u16_np(router_w_f32)

    q_cols = w_q.shape[1] // num_chips
    kv_cols = w_k.shape[1] // num_chips
    rel_cols = w_rel.shape[1] // num_chips
    hq_loc = q_clip.shape[0] // num_chips

    if is_swa:
        k_conv = _f32(p + "attn.k_sconv.weight").squeeze(1).astype(np.float32)  # (1024, 4)
        v_conv = _f32(p + "attn.v_sconv.weight").squeeze(1).astype(np.float32)  # (1024, 4)
        attn_norm = _f32(p + "attn_norm.weight").astype(np.float32)
        aq_key = f"model.llm.attn_res.attn_queries.{layer_idx - 1}"
        has_ar = layer_idx >= 1 and (aq_key in raw_map)
        attn_res_q = (
            _f32(aq_key).reshape(1, hidden).astype(np.float32)
            if has_ar
            else np.zeros((1, hidden), dtype=np.float32)
        )
        target = swa_fields
        for c in range(num_chips):
            target["attn_norm"][c].append(attn_norm)
            target["attn_res_query"][c].append(attn_res_q)
            target["has_attn_res"][c].append(np.bool_(has_ar))
    else:
        # Global static_w is (4, 1024) in safetensors; flip(0).T -> (1024, 4) lags [t-3..t]
        k_conv = np.ascontiguousarray(_f32(p + "attn.k_sconv.static_w")[::-1, :].T, dtype=np.float32)
        v_conv = np.ascontiguousarray(_f32(p + "attn.v_sconv.static_w")[::-1, :].T, dtype=np.float32)
        aq_n = _f32(p + "q_input_norm.weight").astype(np.float32)
        ak_n = _f32(p + "k_input_norm.weight").astype(np.float32)
        av_n = _f32(p + "v_input_norm.weight").astype(np.float32)
        aq_key = f"model.llm.attn_res.attn_queries.{layer_idx - 1}"
        attn_res_q = _f32(aq_key).reshape(3, hidden).astype(np.float32)
        head_dim = int(q_clip.shape[1])
        n_kv = k_conv.shape[0] // head_dim
        kc_p = _f32(p + "attn.k_sconv.weight_proj").reshape(n_kv, 4, hidden)[:, ::-1, :]
        vc_p = _f32(p + "attn.v_sconv.weight_proj").reshape(n_kv, 4, hidden)[:, ::-1, :]
        hkv_loc = n_kv // num_chips
        target = glob_fields
        for c in range(num_chips):
            target["attn_q_norm"][c].append(aq_n)
            target["attn_k_norm"][c].append(ak_n)
            target["attn_v_norm"][c].append(av_n)
            target["attn_res_query"][c].append(attn_res_q)
            kc_c = kc_p[c * hkv_loc : (c + 1) * hkv_loc].reshape(hkv_loc * 4, hidden).T
            vc_c = vc_p[c * hkv_loc : (c + 1) * hkv_loc].reshape(hkv_loc * 4, hidden).T
            target["k_conv_proj"][c].append(_f32_to_bf16_u16_np(kc_c))
            target["v_conv_proj"][c].append(_f32_to_bf16_u16_np(vc_c))

    for c in range(num_chips):
        w_sink_c = w_sink[:, c * hq_loc : (c + 1) * hq_loc]
        if is_swa:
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
            target["rel_bias_rev_t"][c].append(rel_bias_rev_t_u16)
        else:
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
            target["w_k_i8"][c].append(wi8)
            target["w_k_sc"][c].append(sc)
            wi8, sc = pack_glob_kv_dyn_np(w_v[:, c * kv_cols : (c + 1) * kv_cols], vc_c_f32)
            target["w_v_i8"][c].append(wi8)
            target["w_v_sc"][c].append(sc)

        target["w_sink"][c].append(_f32_to_bf16_u16_np(w_sink_c))
        wi8, sc = _q_i8_np(w_o[c * q_cols : (c + 1) * q_cols, :])
        target["w_o_i8"][c].append(wi8)
        target["w_o_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())
        target["q_clip"][c].append(q_clip[c * hq_loc : (c + 1) * hq_loc])
        target["rel_clip"][c].append(rel_clip[c * hq_loc : (c + 1) * hq_loc])
        target["rel_bias"][c].append(rel_bias_u16)
        target["k_conv"][c].append(_pack_sconv_8c(k_conv[c * kv_cols : (c + 1) * kv_cols]))
        target["v_conv"][c].append(_pack_sconv_8c(v_conv[c * kv_cols : (c + 1) * kv_cols]))
        target["attn_post_conv"][c].append(_pack_sconv_8c(attn_post_conv))
        target["ffn_post_conv"][c].append(_pack_sconv_8c(ffn_post_conv))
        target["ffn_norm"][c].append(ffn_norm)
        target["ffn_res_query"][c].append(ffn_res_q)
        target["router_w"][c].append(router_w_u16)
        target["router_bias"][c].append(router_b)


def _pack_dspark_leaves_per_chip(
    read_tensor: Callable[[str], np.ndarray],
    *,
    num_chips: int,
    target_lm_head_f32: np.ndarray,
    n_layers: int,
    inter: int,
    rank: int,
    vocab: int,
    unpadded_vocab: int,
    q_dim: int,
    kv_dim: int,
    rope_freq_base: float,
    final_logit_softcapping: float,
    safetensors_names: bool,
) -> tuple[dict[str, tuple[str, tuple[int, ...], list[np.ndarray]]], dict[str, Any]]:
    """Shared TP=4 W8A8 + FP64-lm_head-folded DSpark packer for GGUF and `mtp.safetensors`."""
    v_loc = vocab // num_chips
    q_loc = q_dim // num_chips
    kv_loc = kv_dim // num_chips
    i_loc = inter // num_chips

    fuse_key = "fuse_weight" if safetensors_names else "dspark_fuse.weight"
    fuse_w = read_tensor(fuse_key).astype(np.float32)
    fuse_w_shift = fuse_w - np.max(fuse_w, axis=-1, keepdims=True)
    fuse_alpha = (np.exp(fuse_w_shift) / np.sum(np.exp(fuse_w_shift), axis=-1, keepdims=True)).astype(np.float32)

    layer_keys = (
        "dflare_norm", "attn_norm", "ffn_norm", "q_norm", "k_norm", "k_ctx_norm",
        "w_qkv_i8", "w_qkv_sc", "w_kv_ctx_i8", "w_kv_ctx_sc",
        "w_o_i8", "w_o_sc", "w_gate_up_i8", "w_gate_up_sc", "w_down_i8", "w_down_sc",
    )
    per_chip: dict[str, list[list[np.ndarray]]] = {k: [[] for _ in range(num_chips)] for k in layer_keys}

    for il in range(n_layers):
        if safetensors_names:
            p = f"layers.{il}."
            df_n = read_tensor(p + "dflare_norm.weight").astype(np.float32)
            at_n = read_tensor(p + "input_layernorm.weight").astype(np.float32)
            ff_n = read_tensor(p + "post_attention_layernorm.weight").astype(np.float32)
            qn = read_tensor(p + "self_attn.q_norm.weight").astype(np.float32)
            kn = read_tensor(p + "self_attn.k_norm.weight").astype(np.float32)
            kcn = read_tensor(p + "self_attn.k_norm_ctx.weight").astype(np.float32)
            wq = read_tensor(p + "self_attn.q_proj.weight").T
            wk = read_tensor(p + "self_attn.k_proj.weight").T
            wv = read_tensor(p + "self_attn.v_proj.weight").T
            wkc = read_tensor(p + "self_attn.k_proj_ctx.weight").T
            wvc = read_tensor(p + "self_attn.v_proj_ctx.weight").T
            wo = read_tensor(p + "self_attn.o_proj.weight").T
            wg = read_tensor(p + "mlp.gate_proj.weight").T
            wu = read_tensor(p + "mlp.up_proj.weight").T
            wd = read_tensor(p + "mlp.down_proj.weight").T
        else:
            p = f"blk.{il}."
            df_n = read_tensor(p + "dflare_norm.weight").astype(np.float32)
            at_n = read_tensor(p + "attn_norm.weight").astype(np.float32)
            ff_n = read_tensor(p + "ffn_norm.weight").astype(np.float32)
            qn = read_tensor(p + "attn_q_norm.weight").astype(np.float32)
            kn = read_tensor(p + "attn_k_norm.weight").astype(np.float32)
            kcn = read_tensor(p + "attn_k_ctx_norm.weight").astype(np.float32)
            wq = read_tensor(p + "attn_q.weight").T
            wk = read_tensor(p + "attn_k.weight").T
            wv = read_tensor(p + "attn_v.weight").T
            wkc = read_tensor(p + "attn_k_ctx.weight").T
            wvc = read_tensor(p + "attn_v_ctx.weight").T
            wo = read_tensor(p + "attn_output.weight").T
            wg = read_tensor(p + "ffn_gate.weight").T
            wu = read_tensor(p + "ffn_up.weight").T
            wd = read_tensor(p + "ffn_down.weight").T

        for c in range(num_chips):
            per_chip["dflare_norm"][c].append(df_n)
            per_chip["attn_norm"][c].append(at_n)
            per_chip["ffn_norm"][c].append(ff_n)
            per_chip["q_norm"][c].append(qn)
            per_chip["k_norm"][c].append(kn)
            per_chip["k_ctx_norm"][c].append(kcn)

            w_qkv_c = np.concatenate(
                [wq[:, c * q_loc : (c + 1) * q_loc], wk[:, c * kv_loc : (c + 1) * kv_loc], wv[:, c * kv_loc : (c + 1) * kv_loc]],
                axis=1,
            )
            wi8, sc = _q_i8_np(w_qkv_c)
            per_chip["w_qkv_i8"][c].append(wi8)
            per_chip["w_qkv_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())

            w_kv_ctx_c = np.concatenate(
                [wkc[:, c * kv_loc : (c + 1) * kv_loc], wvc[:, c * kv_loc : (c + 1) * kv_loc]],
                axis=1,
            )
            wi8, sc = _q_i8_np(w_kv_ctx_c)
            per_chip["w_kv_ctx_i8"][c].append(wi8)
            per_chip["w_kv_ctx_sc"][c].append(sc)

            wi8, sc = _q_i8_np(wo[c * q_loc : (c + 1) * q_loc, :])
            per_chip["w_o_i8"][c].append(wi8)
            per_chip["w_o_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())

            w_gu_c = np.concatenate(
                [wg[:, c * i_loc : (c + 1) * i_loc], wu[:, c * i_loc : (c + 1) * i_loc]],
                axis=1,
            )
            wi8, sc = _q_i8_np(w_gu_c)
            per_chip["w_gate_up_i8"][c].append(wi8)
            per_chip["w_gate_up_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())

            wi8, sc = _q_i8_np(wd[c * i_loc : (c + 1) * i_loc, :])
            per_chip["w_down_i8"][c].append(wi8)
            per_chip["w_down_sc"][c].append(np.broadcast_to(sc[None, :], (8, sc.shape[0])).copy())

    if safetensors_names:
        dspark_norm = read_tensor("markov_head.dflare_norm.weight").astype(np.float32)
        output_norm = read_tensor("norm.weight").astype(np.float32)
        mask_embd_u16 = _f32_to_bf16_u16_np(read_tensor("mask_embed"))
        markov_w1_u16 = _f32_to_bf16_u16_np(read_tensor("markov_head.markov_w1.weight"))
        jp_w = read_tensor("markov_head.rnn_proj.weight").T
        jp_b = read_tensor("markov_head.rnn_proj.bias").astype(np.float32)
        ho_w = read_tensor("markov_head.hidden_out.weight").astype(np.float64)
        ho_b = read_tensor("markov_head.hidden_out.bias").astype(np.float64)
    else:
        dspark_norm = read_tensor("dspark_norm.weight").astype(np.float32)
        output_norm = read_tensor("output_norm.weight").astype(np.float32)
        mask_embd_u16 = _f32_to_bf16_u16_np(read_tensor("mask_embd.weight"))
        markov_w1_u16 = _f32_to_bf16_u16_np(read_tensor("markov_w1.weight"))
        jp_w = read_tensor("joint_proj.weight").T
        jp_b = read_tensor("joint_proj.bias").astype(np.float32)
        ho_w = read_tensor("dspark_hidden_out.weight").astype(np.float64)
        ho_b = read_tensor("dspark_hidden_out.bias").astype(np.float64)

    jp_step_u16 = _f32_to_bf16_u16_np(jp_w[: 2 * rank, :])
    jp_ctx_u16 = _f32_to_bf16_u16_np(jp_w[2 * rank :, :])

    fold_w_chips: list[np.ndarray] = []
    fold_b_chips: list[np.ndarray] = []
    for c in range(num_chips):
        lm_c = target_lm_head_f32[c * v_loc : (c + 1) * v_loc].astype(np.float64)
        fw_c = (lm_c @ ho_w).T
        fb_c = lm_c @ ho_b
        fold_w_chips.append(_f32_to_bf16_u16_np(fw_c.astype(np.float32)))
        fold_b_chips.append(_f32_to_bf16_u16_np(fb_c.astype(np.float32)))

    out: dict[str, tuple[str, tuple[int, ...], list[np.ndarray]]] = {}
    out["dspark.fuse_alpha"] = ("float32", tuple(fuse_alpha.shape), [fuse_alpha for _ in range(num_chips)])
    for k in layer_keys:
        stacked = [np.ascontiguousarray(np.stack(lst, axis=0)) for lst in per_chip[k]]
        dt_name = "int8" if k.endswith("_i8") else "float32"
        out[f"dspark.{k}"] = (dt_name, tuple(stacked[0].shape), stacked)
    out["dspark.dspark_norm"] = ("float32", tuple(dspark_norm.shape), [dspark_norm for _ in range(num_chips)])
    out["dspark.output_norm"] = ("float32", tuple(output_norm.shape), [output_norm for _ in range(num_chips)])
    out["dspark.mask_embd"] = ("bfloat16", tuple(mask_embd_u16.shape), [mask_embd_u16 for _ in range(num_chips)])
    out["dspark.markov_w1"] = ("bfloat16", tuple(markov_w1_u16.shape), [markov_w1_u16 for _ in range(num_chips)])
    out["dspark.joint_proj_step_w"] = ("bfloat16", tuple(jp_step_u16.shape), [jp_step_u16 for _ in range(num_chips)])
    out["dspark.joint_proj_ctx_w"] = ("bfloat16", tuple(jp_ctx_u16.shape), [jp_ctx_u16 for _ in range(num_chips)])
    out["dspark.joint_proj_b"] = ("float32", tuple(jp_b.shape), [jp_b for _ in range(num_chips)])
    out["dspark.fold_w"] = ("bfloat16", tuple(fold_w_chips[0].shape), fold_w_chips)
    out["dspark.fold_b"] = ("bfloat16", tuple(fold_b_chips[0].shape), fold_b_chips)

    scalars = {
        "rope_freq_base": float(rope_freq_base),
        "final_logit_softcapping": float(final_logit_softcapping),
        "unpadded_vocab_size": int(unpadded_vocab),
    }
    return out, scalars


def _load_dspark_safetensors_raw_per_chip(
    mtp_source: str | Path,
    *,
    num_chips: int,
    target_lm_head_f32: np.ndarray,
    repo_config: dict[str, Any] | None = None,
    cache_path: Path | None = None,
) -> tuple[dict[str, tuple[str, tuple[int, ...], list[np.ndarray]]], dict[str, Any]]:
    """Convert stock HF `mtp.safetensors` DSpark drafter with FP64-folded clean `target_lm_head_f32`."""
    src_str = str(mtp_source)
    cleanup_tmp = False
    if _is_remote_source(src_str):
        if cache_path is None:
            cache_path = Path(f"/tmp/dspark_mtp_{os.getpid()}.safetensors")
            cleanup_tmp = True
        local_path = download_file_parallel(_resolve_fast_url(src_str), cache_path, max_workers=24)
    else:
        local_path = Path(src_str).expanduser()
        if not local_path.is_file():
            raise FileNotFoundError(f"DSpark safetensors not found at {local_path}")

    try:
        with local_path.open("rb") as fh:
            raw8 = fh.read(8)
            if len(raw8) != 8:
                raise ValueError(f"Truncated safetensors header in {local_path}")
            hlen = struct.unpack("<Q", raw8)[0]
            hdr = json.loads(fh.read(hlen).decode("utf-8"))
            data_start = 8 + hlen

        entries: dict[str, SafetensorsTensorEntry] = {}
        for tname, meta in hdr.items():
            if tname == "__metadata__":
                continue
            off_lo, off_hi = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            entries[tname] = SafetensorsTensorEntry(
                name=tname,
                shard_file=local_path.name,
                dtype=str(meta["dtype"]),
                shape=tuple(int(d) for d in meta["shape"]),
                abs_offset=data_start + off_lo,
                nbytes=off_hi - off_lo,
            )

        layer_ids = sorted(
            {
                int(k.split(".")[1])
                for k in entries
                if k.startswith("layers.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
            }
        )
        if not layer_ids:
            raise ValueError(f"No `layers.<idx>.*` tensors found in DSpark safetensors {local_path}")
        n_layers = max(layer_ids) + 1
        q_dim = int(entries["layers.0.self_attn.q_proj.weight"].shape[0])
        kv_dim = int(entries["layers.0.self_attn.k_proj.weight"].shape[0])
        inter = int(entries["layers.0.mlp.gate_proj.weight"].shape[0])
        vocab, rank = (
            int(entries["markov_head.markov_w1.weight"].shape[0]),
            int(entries["markov_head.markov_w1.weight"].shape[1]),
        )

        rcfg = repo_config or {}
        mcfg = rcfg.get("mtp_config") or {}
        tcfg = rcfg.get("text_config") or {}
        rope_freq_base = float(mcfg.get("rope_theta", 1_000_000.0))
        final_softcap = float(tcfg.get("final_logit_softcapping", 30.0))
        unpadded_vocab = int(tcfg.get("unpadded_vocab_size", min(vocab, 200058)))

        with local_path.open("rb") as fh:
            def _rd_st(name: str) -> np.ndarray:
                ent = entries[name]
                fh.seek(ent.abs_offset)
                raw = fh.read(ent.nbytes)
                if len(raw) != ent.nbytes:
                    raise EOFError(f"Truncated read for {name} in {local_path}")
                return _decode_st_f32(raw, ent)

            return _pack_dspark_leaves_per_chip(
                _rd_st,
                num_chips=num_chips,
                target_lm_head_f32=target_lm_head_f32,
                n_layers=n_layers,
                inter=inter,
                rank=rank,
                vocab=vocab,
                unpadded_vocab=unpadded_vocab,
                q_dim=q_dim,
                kv_dim=kv_dim,
                rope_freq_base=rope_freq_base,
                final_logit_softcapping=final_softcap,
                safetensors_names=True,
            )
    finally:
        if cleanup_tmp:
            try:
                local_path.unlink(missing_ok=True)
            except OSError:
                pass


def _load_dspark_raw_per_chip(
    dspark_source: str | Path,
    *,
    num_chips: int,
    target_lm_head_f32: np.ndarray,
    repo_config: dict[str, Any] | None = None,
    cache_path: Path | None = None,
) -> tuple[dict[str, tuple[str, tuple[int, ...], list[np.ndarray]]], dict[str, Any]]:
    """Convert DSpark (`dspark-g7` GGUF or stock `mtp.safetensors`) with FP64-folded clean `target_lm_head_f32`.

    Returns `(leaves_by_name, dspark_scalars)` where `bfloat16` arrays are raw `<u2` uint16.
    """
    src_str = str(dspark_source)
    if src_str.lower().split("?", 1)[0].endswith(".safetensors"):
        return _load_dspark_safetensors_raw_per_chip(
            src_str,
            num_chips=num_chips,
            target_lm_head_f32=target_lm_head_f32,
            repo_config=repo_config,
            cache_path=cache_path,
        )

    if _is_remote_source(src_str):
        if cache_path is None:
            cache_path = Path(f"/tmp/dspark_tuned_{os.getpid()}.gguf")
        local_path = download_file_parallel(src_str, cache_path)
    else:
        local_path = Path(src_str)

    index = parse_gguf_index(str(local_path))
    md = index.metadata
    n_layers = int(md.get("dflash.block_count", 5))
    inter = int(md.get("dflash.feed_forward_length", 18432))
    rank = int(md.get("dflash.dspark.markov_rank", 256))
    vocab = int(md.get("dflash.vocab_size", 201024))
    unpadded_vocab = int(md.get("dflash.vocab_size_unpadded", 200058))
    q_dim = int(index.tensors["blk.0.attn_q.weight"].shape_np[0])
    kv_dim = int(index.tensors["blk.0.attn_k.weight"].shape_np[0])

    def _rd(name: str) -> np.ndarray:
        info = index.tensors[name]
        raw = fetch_bytes_parallel(index.source, False, info.abs_offset, info.nbytes)
        return dequantize_tensor(raw, info.ggml_type, info.shape_np)

    return _pack_dspark_leaves_per_chip(
        _rd,
        num_chips=num_chips,
        target_lm_head_f32=target_lm_head_f32,
        n_layers=n_layers,
        inter=inter,
        rank=rank,
        vocab=vocab,
        unpadded_vocab=unpadded_vocab,
        q_dim=q_dim,
        kv_dim=kv_dim,
        rope_freq_base=float(md.get("dflash.rope.freq_base", 1_000_000.0)),
        final_logit_softcapping=float(md.get("dflash.final_logit_softcapping", 30.0)),
        safetensors_names=False,
    )


_SWA_FIELD_DTYPES: dict[str, str] = {
    "attn_norm": "float32",
    "attn_res_query": "float32",
    "has_attn_res": "bool",
    "w_qkvgr_i8": "int8",
    "w_qkvgr_sc": "float32",
    "w_sink": "bfloat16",
    "w_o_i8": "int8",
    "w_o_sc": "float32",
    "q_clip": "float32",
    "rel_clip": "float32",
    "rel_bias": "bfloat16",
    "k_conv": "float32",
    "v_conv": "float32",
    "attn_post_conv": "float32",
    "ffn_post_conv": "float32",
    "ffn_norm": "float32",
    "ffn_res_query": "float32",
    "router_w": "bfloat16",
    "router_bias": "float32",
    "rel_bias_rev_t": "bfloat16",
    "router_w_sc": "float32",
}

_GLOB_FIELD_DTYPES: dict[str, str] = {
    "attn_q_norm": "float32",
    "attn_k_norm": "float32",
    "attn_v_norm": "float32",
    "attn_res_query": "float32",
    "k_conv_proj": "bfloat16",
    "v_conv_proj": "bfloat16",
    "w_qgr_i8": "int8",
    "w_qgr_sc": "float32",
    "w_k_i8": "int8",
    "w_k_sc": "float32",
    "w_v_i8": "int8",
    "w_v_sc": "float32",
    "w_sink": "bfloat16",
    "w_o_i8": "int8",
    "w_o_sc": "float32",
    "q_clip": "float32",
    "rel_clip": "float32",
    "rel_bias": "bfloat16",
    "k_conv": "float32",
    "v_conv": "float32",
    "attn_post_conv": "float32",
    "ffn_post_conv": "float32",
    "ffn_norm": "float32",
    "ffn_res_query": "float32",
    "router_w": "bfloat16",
    "router_bias": "float32",
    "router_w_sc": "float32",
}


def stream_convert_safetensors_to_sharded_checkpoint(
    source: str = f"{UNCENSORED_HF_REPO}@{UNCENSORED_HF_REVISION}",
    dest_prefix: str = "",
    *,
    dspark_source: str | Path | None = TUNED_DSPARK_GGUF_URL,
    mmproj_source: str | Path | None = None,
    num_chips: int = 4,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    num_layers_limit: int | None = None,
    exp_batch: int = 32,
    max_http_workers: int = 32,
    max_upload_workers: int = 24,
    max_inflight_uploads: int = 24,
    bundle_threshold_bytes: int = DEFAULT_BUNDLE_THRESHOLD_BYTES,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    verify_manifest: bool = True,
    resume: bool = True,
    expert_permutation: np.ndarray | str | Path | None = None,
) -> CheckpointSaveReport:
    """Stream-quantize Safetensors directly into a 4-chip `torad-tpu-sharded-v1` checkpoint.

    Peak memory is bounded (`< 18 GiB`), running on any single TPU (`v6e-1`), GPU, or CPU while
    writing the exact `manifest.json`, `chip{0..3}/bundle.bin`, and `chip{0..3}/*_sXXXX_YYYY.bin`
    layout consumed by `load_sharded_checkpoint` on 4-chip TPU `v5p-8`.
    """
    if not dest_prefix:
        raise ValueError("dest_prefix must be specified")

    t0 = time.perf_counter()
    repo_idx = parse_safetensors_repo_index(source)
    tcfg = repo_idx.config.get("text_config", repo_idx.config)
    num_layers = int(tcfg["num_hidden_layers"])
    if num_layers_limit is not None:
        num_layers = min(num_layers, num_layers_limit)
    hidden = int(tcfg["hidden_size"])
    inter = int(tcfg.get("moe_intermediate_size", tcfg.get("intermediate_size", 2304)))
    n_experts = int(tcfg["n_routed_experts"])
    vocab = int(tcfg["vocab_size"])
    unpadded_vocab = int(tcfg["unpadded_vocab_size"])

    if inter % num_chips != 0 or (inter // num_chips) % group_size != 0 or vocab % num_chips != 0:
        raise ValueError(f"Incompatible TP={num_chips} dimensions: inter={inter}, vocab={vocab}, G={group_size}")

    perm_arr, perm_sha = resolve_expert_permutation(
        expert_permutation,
        num_layers=num_layers,
        num_experts=n_experts,
    )
    eff_perm_arr = None if perm_sha == IDENTITY_EXPERT_PERMUTATION_SHA256 else perm_arr

    local_ids = set(tcfg.get("local_layer_ids") or [i for i in range(num_layers) if (i + 1) % 6 != 0])
    is_swa_by_layer = [i in local_ids for i in range(num_layers)]
    i_loc = inter // num_chips
    v_loc = vocab // num_chips
    k_groups = w4a8_padded_num_groups(hidden, group_size)
    i_loc_groups = w4a8_padded_num_groups(i_loc, group_size)
    eff_exp_batch = min(exp_batch, n_experts)
    while n_experts % eff_exp_batch != 0:
        eff_exp_batch //= 2

    accel_dev = jax.devices()[0]
    perm_note = "" if perm_sha == IDENTITY_EXPERT_PERMUTATION_SHA256 else f", expert_perm={perm_sha[:12]}"
    print(
        f"[st_convert] Indexed {source}: {num_layers}L ({sum(is_swa_by_layer)} SWA + "
        f"{num_layers - sum(is_swa_by_layer)} Global), D={hidden}, I={inter} (TP={num_chips} I_loc={i_loc}), "
        f"E={n_experts}, V={vocab}, manifest_sha_entries={len(repo_idx.manifest_sha256)}, "
        f"accel={accel_dev.device_kind}{perm_note}",
        flush=True,
    )

    total_bytes = 0
    num_objects = 0
    existing_sizes, resume_shas = (
        _load_resume_state(dest_prefix, expected_perm_sha=perm_sha) if resume else ({}, {})
    )
    if resume_shas:
        print(
            f"[st_convert] Found resume ledger with {len(resume_shas)} verified chunk hashes "
            f"({len(existing_sizes)} existing objects in {dest_prefix})",
            flush=True,
        )

    def _flush_resume_ledger() -> None:
        if not resume_shas:
            return
        try:
            ledger_doc = dict(resume_shas)
            ledger_doc[_RESUME_PERM_KEY] = perm_sha
            payload = json.dumps(ledger_doc, sort_keys=True).encode("utf-8")
            _write_object(dest_prefix, _RESUME_LEDGER_FILENAME, payload, content_type="application/json")
        except Exception:
            pass

    # 1. Copy tokenizer.json into checkpoint root
    has_tokenizer = False
    try:
        tok_bytes = _read_src_bytes(repo_idx.base_source, repo_idx.is_url, "tokenizer.json")
        total_bytes += _write_object(dest_prefix, TOKENIZER_FILENAME, tok_bytes, content_type="application/json")
        num_objects += 1
        has_tokenizer = True
    except Exception as exc:
        print(f"[st_convert] Warning: tokenizer.json not found in {source} ({exc})", flush=True)

    # Optional: copy self-contained F16 vision projector beside checkpoint
    mmproj_filename: str | None = None
    mmproj_sha256: str | None = None
    if mmproj_source:
        mm_str = str(mmproj_source)
        if _is_remote_source(mm_str):
            mm_tmp = Path(f"/tmp/mmproj_{os.getpid()}.gguf")
            try:
                download_file_parallel(_resolve_fast_url(mm_str), mm_tmp, max_workers=16)
                mm_bytes = mm_tmp.read_bytes()
            finally:
                mm_tmp.unlink(missing_ok=True)
        else:
            mm_bytes = Path(mm_str).read_bytes()
        mmproj_sha256 = hashlib.sha256(mm_bytes).hexdigest()
        mmproj_filename = f"mmproj-{mmproj_sha256[:16]}.gguf"
        total_bytes += _write_object(dest_prefix, mmproj_filename, mm_bytes)
        num_objects += 1

    def _upload_one(rel_path: str, raw_arr: np.ndarray) -> tuple[str, int, str]:
        c_arr = np.ascontiguousarray(raw_arr)
        mv = memoryview(c_arr).cast("B")
        digest = hashlib.sha256(mv).hexdigest()
        written = _write_object(dest_prefix, rel_path, mv)
        return rel_path, written, digest

    inflight: deque[tuple[Future[tuple[str, int, str]], dict[str, Any]]] = deque()

    def _drain_one() -> None:
        nonlocal total_bytes, num_objects
        fut, meta_slot = inflight.popleft()
        rel_p, written, digest = fut.result()
        meta_slot["nbytes"] = written
        meta_slot["sha256"] = digest
        resume_shas[rel_p] = digest
        total_bytes += written
        num_objects += 1

    bundle_bufs: list[bytearray] = [bytearray() for _ in range(num_chips)]
    bundle_entries: list[dict[str, Any]] = []
    chunked_entries: list[dict[str, Any]] = []
    null_entries: list[dict[str, Any]] = []

    def _emit_static_leaf(
        pool: ThreadPoolExecutor,
        name: str,
        dtype_name: str,
        per_chip_shape: tuple[int, ...],
        per_chip_raw_arrays: list[np.ndarray] | None,
    ) -> None:
        nonlocal total_bytes, num_objects
        if per_chip_raw_arrays is None:
            null_entries.append({"name": name, "present": False})
            return
        _, per_chip_nbytes, storage_enc = _packed_byte_shape_and_size(per_chip_shape, dtype_name)
        if per_chip_nbytes <= bundle_threshold_bytes or len(per_chip_shape) == 0:
            chip_offsets: list[int] = []
            for c in range(num_chips):
                buf = bundle_bufs[c]
                pad = (-len(buf)) % BUNDLE_ALIGN_BYTES
                if pad:
                    buf.extend(b"\x00" * pad)
                chip_offsets.append(len(buf))
                c_arr = np.ascontiguousarray(per_chip_raw_arrays[c])
                raw_mv = memoryview(c_arr).cast("B")
                if len(raw_mv) != per_chip_nbytes:
                    raise RuntimeError(
                        f"Bundle byte mismatch for {name} chip {c}: {len(raw_mv)} != {per_chip_nbytes}"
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
            for lo, hi in slices:
                slice_shape = (hi - lo,) + per_chip_shape[1:]
                _, slice_nbytes, _ = _packed_byte_shape_and_size(slice_shape, dtype_name)
                chip_objs: list[dict[str, Any]] = []
                for c in range(num_chips):
                    rel_obj = f"chip{c}/{safe_name}_s{lo:04d}_{hi:04d}.bin"
                    if existing_sizes.get(rel_obj) == slice_nbytes and rel_obj in resume_shas:
                        chip_objs.append(
                            {"chip": c, "path": rel_obj, "nbytes": slice_nbytes, "sha256": resume_shas[rel_obj]}
                        )
                        total_bytes += slice_nbytes
                        num_objects += 1
                        continue
                    while len(inflight) >= max(1, max_inflight_uploads):
                        _drain_one()
                    sub_arr = np.ascontiguousarray(per_chip_raw_arrays[c][lo:hi])
                    if sub_arr.nbytes != slice_nbytes:
                        raise RuntimeError(
                            f"Chunk byte mismatch for {name} [{lo}:{hi}] chip {c}: {sub_arr.nbytes} != {slice_nbytes}"
                        )
                    obj_meta: dict[str, Any] = {"chip": c, "path": rel_obj, "nbytes": slice_nbytes}
                    chip_objs.append(obj_meta)
                    inflight.append((pool.submit(_upload_one, rel_obj, sub_arr), obj_meta))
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

    # 2. Fetch & convert global non-layer tensors first (keeps clean BF16 unembed for DSpark fold!)
    global_names = [
        "model.llm.embed.weight",
        "model.llm.embed_norm.weight",
        "model.llm.attn_res.output_query",
        "model.llm.norm.weight",
        "model.llm.unembed.weight",
    ]
    print("[st_convert] Fetching global embeddings, norms, and BF16 LM head...", flush=True)
    global_raw = _fetch_tensor_batch(repo_idx, global_names, max_workers=max_http_workers, verify_manifest=verify_manifest)
    emb_u16 = _decode_st_bf16_u16(global_raw["model.llm.embed.weight"], repo_idx.tensors["model.llm.embed.weight"])
    tok_embd_chips = [np.ascontiguousarray(emb_u16[c * v_loc : (c + 1) * v_loc]) for c in range(num_chips)]
    del emb_u16

    tok_norm_f32 = _decode_st_f32(global_raw["model.llm.embed_norm.weight"], repo_idx.tensors["model.llm.embed_norm.weight"]).astype(np.float32)
    out_res_q_f32 = _decode_st_f32(global_raw["model.llm.attn_res.output_query"], repo_idx.tensors["model.llm.attn_res.output_query"]).astype(np.float32)
    out_norm_f32 = _decode_st_f32(global_raw["model.llm.norm.weight"], repo_idx.tensors["model.llm.norm.weight"]).astype(np.float32)

    unembed_f32 = _decode_st_f32(global_raw["model.llm.unembed.weight"], repo_idx.tensors["model.llm.unembed.weight"])
    global_raw.clear()

    lm_i8_chips: list[np.ndarray] = []
    lm_sc_chips: list[np.ndarray] = []

    @jax.jit
    def _q_lm_shard(mat_t: jax.Array):
        qw = quantize_w8a8_dense_jax(mat_t)
        return qw.w_i8, lax.bitcast_convert_type(qw.w_sc.astype(jnp.bfloat16), jnp.uint16)

    for c in range(num_chips):
        sub_t = np.ascontiguousarray(unembed_f32[c * v_loc : (c + 1) * v_loc].T, dtype=np.float32)
        wi8_c, wsc_u16_c = _q_lm_shard(jax.device_put(sub_t, accel_dev))
        lm_i8_chips.append(np.asarray(wi8_c))
        lm_sc_chips.append(np.asarray(wsc_u16_c))

    # Prepare DSpark (with clean BF16 unembed FP64-folded into fold_w / fold_b!) before freeing unembed_f32
    dspark_leaves: dict[str, tuple[str, tuple[int, ...], list[np.ndarray]]] | None = None
    dspark_scalars: dict[str, Any] | None = None
    eff_dspark_source: str | Path | None = dspark_source
    if isinstance(eff_dspark_source, str) and eff_dspark_source.strip().lower() in ("auto", "mtp.safetensors"):
        eff_dspark_source = (
            f"{repo_idx.base_source}/mtp.safetensors"
            if repo_idx.is_url
            else str(Path(repo_idx.base_source) / "mtp.safetensors")
        )
    if eff_dspark_source is not None:
        print(f"[st_convert] Converting DSpark ({eff_dspark_source}) and FP64-folding clean BF16 LM head...", flush=True)
        dspark_leaves, dspark_scalars = _load_dspark_raw_per_chip(
            eff_dspark_source,
            num_chips=num_chips,
            target_lm_head_f32=unembed_f32,
            repo_config=repo_idx.config,
        )
    del unembed_f32

    # 3. Pre-compute streaming slice schedules for the 4 MoE leaves so chunks flush immediately!
    moe_specs: dict[str, tuple[str, tuple[int, ...]]] = {
        "main.moe.w_gu_i4": ("int4", (num_layers, n_experts, hidden, 2 * i_loc)),
        "main.moe.w_gu_sc": ("bfloat16", (num_layers, n_experts, k_groups, 2 * i_loc)),
        "main.moe.w_dn_i4": ("int4", (num_layers, n_experts, i_loc, hidden)),
        "main.moe.w_dn_sc": ("bfloat16", (num_layers, n_experts, i_loc_groups, hidden)),
    }
    moe_is_bundle: dict[str, bool] = {}
    moe_slices: dict[str, list[tuple[int, int]]] = {}
    moe_next_slice_idx: dict[str, int] = {}
    moe_chunk_descs: dict[str, list[dict[str, Any]]] = {k: [] for k in moe_specs}
    moe_buffers: dict[str, list[list[np.ndarray]]] = {
        k: [[] for _ in range(num_chips)] for k in moe_specs
    }
    moe_buf_start_layer: dict[str, int] = {k: 0 for k in moe_specs}

    for mname, (dt_name, pshape) in moe_specs.items():
        _, nbytes_chip, _ = _packed_byte_shape_and_size(pshape, dt_name)
        is_b = nbytes_chip <= bundle_threshold_bytes
        moe_is_bundle[mname] = is_b
        # Flush MoE scale chunks every ~2 layers alongside w_dn_i4 so RAM stays tiny & resume granularity is 2 layers!
        eff_max_chunk = (
            min(max_chunk_bytes, 100 * 1024 * 1024)
            if mname.endswith("_sc") and not is_b
            else max_chunk_bytes
        )
        moe_slices[mname] = [] if is_b else _choose_axis0_slices(pshape, nbytes_chip, eff_max_chunk)
        moe_next_slice_idx[mname] = 0

    def _is_moe_slice_cached(mname: str, lo: int, hi: int) -> bool:
        dt_name, pshape = moe_specs[mname]
        _, slice_nbytes, _ = _packed_byte_shape_and_size((hi - lo,) + pshape[1:], dt_name)
        safe_name = mname.replace(".", "_")
        for c in range(num_chips):
            rel_obj = f"chip{c}/{safe_name}_s{lo:04d}_{hi:04d}.bin"
            if existing_sizes.get(rel_obj) != slice_nbytes or rel_obj not in resume_shas:
                return False
        return True

    layer_moe_cached: list[bool] = [False] * num_layers
    if resume and resume_shas and not any(moe_is_bundle.values()):
        for l_i in range(num_layers):
            all_ok = True
            for mname in moe_specs:
                for lo, hi in moe_slices[mname]:
                    if lo <= l_i < hi:
                        if not _is_moe_slice_cached(mname, lo, hi):
                            all_ok = False
                        break
                if not all_ok:
                    break
            layer_moe_cached[l_i] = all_ok
        layer_moe_cached = _whole_slice_cached_layers(layer_moe_cached, moe_slices)
        if any(layer_moe_cached):
            print(
                f"[st_convert] Resuming: {sum(layer_moe_cached)}/{num_layers} layers already have verified MoE chunks in {dest_prefix}",
                flush=True,
            )

    swa_fields: dict[str, list[list[np.ndarray]]] = {k: [[] for _ in range(num_chips)] for k in StackedSWADenseV3._fields}
    glob_fields: dict[str, list[list[np.ndarray]]] = {k: [[] for _ in range(num_chips)] for k in StackedGlobalDenseV3._fields}
    moe_quant_cache: dict[str, Callable] = {}

    with ThreadPoolExecutor(max_workers=max(1, max_upload_workers)) as upload_pool:
        # Emit global main leaves right away
        _emit_static_leaf(upload_pool, "main.token_embd", "bfloat16", (v_loc, hidden), tok_embd_chips)
        del tok_embd_chips
        _emit_static_leaf(upload_pool, "main.token_embd_norm", "float32", (hidden,), [tok_norm_f32] * num_chips)
        _emit_static_leaf(upload_pool, "main.output_res_query", "float32", (hidden,), [out_res_q_f32] * num_chips)
        _emit_static_leaf(upload_pool, "main.output_norm", "float32", (hidden,), [out_norm_f32] * num_chips)
        _emit_static_leaf(upload_pool, "main.lm_head_i8", "int8", (hidden, v_loc), lm_i8_chips)
        _emit_static_leaf(upload_pool, "main.lm_head_sc", "bfloat16", (v_loc,), lm_sc_chips)
        del lm_i8_chips, lm_sc_chips

        if dspark_leaves is not None:
            for f in TunedDSparkWeightsV3._fields:
                if f in _DSPARK_SCALAR_FIELDS:
                    continue
                dname = f"dspark.{f}"
                dt_name, pshape, per_chip_arrs = dspark_leaves[dname]
                _emit_static_leaf(upload_pool, dname, dt_name, pshape, per_chip_arrs)
            dspark_leaves.clear()
            dspark_leaves = None
        while inflight:
            _drain_one()
        _flush_resume_ledger()

        # 4. Pipelined 48-layer streaming loop (1-layer lookahead HTTP Range prefetch)
        prefetch_pool = ThreadPoolExecutor(max_workers=1)
        next_fut: Future[dict[str, bytearray]] | None = (
            prefetch_pool.submit(
                _fetch_tensor_batch,
                repo_idx,
                _extract_layer_tensor_names(repo_idx, 0, include_moe=not layer_moe_cached[0]),
                max_workers=max_http_workers,
                verify_manifest=verify_manifest,
            )
            if num_layers > 0
            else None
        )

        try:
            for l_idx in range(num_layers):
                t_l0 = time.perf_counter()
                assert next_fut is not None
                raw_map = next_fut.result()
                t_dl = time.perf_counter() - t_l0

                if l_idx + 1 < num_layers:
                    next_fut = prefetch_pool.submit(
                        _fetch_tensor_batch,
                        repo_idx,
                        _extract_layer_tensor_names(repo_idx, l_idx + 1, include_moe=not layer_moe_cached[l_idx + 1]),
                        max_workers=max_http_workers,
                        verify_manifest=verify_manifest,
                    )
                else:
                    next_fut = None

                t_q0 = time.perf_counter()
                layer_perm = eff_perm_arr[l_idx] if eff_perm_arr is not None else None
                _convert_dense_layer_per_chip(
                    repo_idx,
                    raw_map,
                    l_idx,
                    is_swa=is_swa_by_layer[l_idx],
                    hidden=hidden,
                    n_experts=n_experts,
                    num_chips=num_chips,
                    swa_fields=swa_fields,
                    glob_fields=glob_fields,
                    layer_perm=layer_perm,
                )

                if layer_moe_cached[l_idx]:
                    raw_map.clear()
                    for mname in moe_specs:
                        s_idx = moe_next_slice_idx[mname]
                        lo, hi = moe_slices[mname][s_idx]
                        if (l_idx + 1) == hi:
                            dt_name, pshape = moe_specs[mname]
                            slice_shape = (hi - lo,) + pshape[1:]
                            _, slice_nbytes, _ = _packed_byte_shape_and_size(slice_shape, dt_name)
                            safe_name = mname.replace(".", "_")
                            chip_objs = [
                                {
                                    "chip": c,
                                    "path": f"chip{c}/{safe_name}_s{lo:04d}_{hi:04d}.bin",
                                    "nbytes": slice_nbytes,
                                    "sha256": resume_shas[f"chip{c}/{safe_name}_s{lo:04d}_{hi:04d}.bin"],
                                }
                                for c in range(num_chips)
                            ]
                            total_bytes += slice_nbytes * num_chips
                            num_objects += num_chips
                            moe_chunk_descs[mname].append(
                                {
                                    "start": lo,
                                    "end": hi,
                                    "slice_shape": list(slice_shape),
                                    "nbytes_per_chip": slice_nbytes,
                                    "objects": chip_objs,
                                }
                            )
                            moe_next_slice_idx[mname] = s_idx + 1
                            moe_buf_start_layer[mname] = hi
                    print(
                        f"[st_convert] Layer {l_idx + 1:2d}/{num_layers} (resumed cached MoE) done "
                        f"(dense_fetch={t_dl:.2f}s, elapsed={time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
                    continue

                # Quantize MoE experts for layer l_idx
                p = f"model.llm.layers.{l_idx}.mlp.experts."
                w13_name = p + "w13_weight"
                w2_name = p + "w2_weight"
                w13_ent = repo_idx.tensors[w13_name]
                w2_ent = repo_idx.tensors[w2_name]
                grp_cfg = repo_idx.quant_groups.get(w13_name, {})
                scheme = grp_cfg.get("weight_transform")
                if scheme is None:
                    if (w13_name + "_amax") in raw_map:
                        scheme = "nvfp4_nearest"
                    elif (w13_name + "_scale") in raw_map:
                        scheme = "mxfp8_nearest"
                    else:
                        scheme = "float"

                if scheme not in moe_quant_cache:
                    moe_quant_cache[scheme] = _make_moe_tp4_batch_quantizer(
                        scheme, eff_exp_batch, inter, hidden, num_chips, group_size, accel_dev
                    )
                q_fn = moe_quant_cache[scheme]

                gu_u8_batches: list[list[np.ndarray]] = [[] for _ in range(num_chips)]
                gu_sc_batches: list[list[np.ndarray]] = [[] for _ in range(num_chips)]
                dn_u8_batches: list[list[np.ndarray]] = [[] for _ in range(num_chips)]
                dn_sc_batches: list[list[np.ndarray]] = [[] for _ in range(num_chips)]

                if scheme == "nvfp4_nearest":
                    w13_u8 = np.frombuffer(raw_map[w13_name], dtype=np.uint8).reshape(w13_ent.shape)
                    w13_sc = np.frombuffer(raw_map[w13_name + "_scale"], dtype=np.uint8).reshape(
                        repo_idx.tensors[w13_name + "_scale"].shape
                    )
                    w13_am = _decode_st_f32(raw_map[w13_name + "_amax"], repo_idx.tensors[w13_name + "_amax"])
                    w13_dn = _decode_st_f32(
                        raw_map[w13_name + "_outer_scale_denominator"],
                        repo_idx.tensors[w13_name + "_outer_scale_denominator"],
                    )
                    w2_u8 = np.frombuffer(raw_map[w2_name], dtype=np.uint8).reshape(w2_ent.shape)
                    w2_sc = np.frombuffer(raw_map[w2_name + "_scale"], dtype=np.uint8).reshape(
                        repo_idx.tensors[w2_name + "_scale"].shape
                    )
                    w2_am = _decode_st_f32(raw_map[w2_name + "_amax"], repo_idx.tensors[w2_name + "_amax"])
                    w2_dn = _decode_st_f32(
                        raw_map[w2_name + "_outer_scale_denominator"],
                        repo_idx.tensors[w2_name + "_outer_scale_denominator"],
                    )
                    for e0 in range(0, n_experts, eff_exp_batch):
                        e1 = e0 + eff_exp_batch
                        gu_b, gusc_b, dn_b, dnsc_b = q_fn(
                            select_safetensors_permuted_experts(w13_u8, e0, e1, layer_perm),
                            select_safetensors_permuted_experts(w13_sc, e0, e1, layer_perm),
                            select_safetensors_permuted_experts(w13_am, e0, e1, layer_perm),
                            w13_dn,
                            select_safetensors_permuted_experts(w2_u8, e0, e1, layer_perm),
                            select_safetensors_permuted_experts(w2_sc, e0, e1, layer_perm),
                            select_safetensors_permuted_experts(w2_am, e0, e1, layer_perm),
                            w2_dn,
                        )
                        for c in range(num_chips):
                            gu_u8_batches[c].append(gu_b[c])
                            gu_sc_batches[c].append(gusc_b[c])
                            dn_u8_batches[c].append(dn_b[c])
                            dn_sc_batches[c].append(dnsc_b[c])
                elif scheme == "mxfp8_nearest":
                    w13_u8 = np.frombuffer(raw_map[w13_name], dtype=np.uint8).reshape(w13_ent.shape)
                    w13_sc = np.frombuffer(raw_map[w13_name + "_scale"], dtype=np.uint8).reshape(
                        repo_idx.tensors[w13_name + "_scale"].shape
                    )
                    w2_u8 = np.frombuffer(raw_map[w2_name], dtype=np.uint8).reshape(w2_ent.shape)
                    w2_sc = np.frombuffer(raw_map[w2_name + "_scale"], dtype=np.uint8).reshape(
                        repo_idx.tensors[w2_name + "_scale"].shape
                    )
                    for e0 in range(0, n_experts, eff_exp_batch):
                        e1 = e0 + eff_exp_batch
                        gu_b, gusc_b, dn_b, dnsc_b = q_fn(
                            select_safetensors_permuted_experts(w13_u8, e0, e1, layer_perm),
                            select_safetensors_permuted_experts(w13_sc, e0, e1, layer_perm),
                            select_safetensors_permuted_experts(w2_u8, e0, e1, layer_perm),
                            select_safetensors_permuted_experts(w2_sc, e0, e1, layer_perm),
                        )
                        for c in range(num_chips):
                            gu_u8_batches[c].append(gu_b[c])
                            gu_sc_batches[c].append(gusc_b[c])
                            dn_u8_batches[c].append(dn_b[c])
                            dn_sc_batches[c].append(dnsc_b[c])
                else:
                    w13_f = _decode_st_f32(raw_map[w13_name], w13_ent)
                    w2_f = _decode_st_f32(raw_map[w2_name], w2_ent)
                    for e0 in range(0, n_experts, eff_exp_batch):
                        e1 = e0 + eff_exp_batch
                        gu_b, gusc_b, dn_b, dnsc_b = q_fn(
                            select_safetensors_permuted_experts(w13_f, e0, e1, layer_perm),
                            select_safetensors_permuted_experts(w2_f, e0, e1, layer_perm),
                        )
                        for c in range(num_chips):
                            gu_u8_batches[c].append(gu_b[c])
                            gu_sc_batches[c].append(gusc_b[c])
                            dn_u8_batches[c].append(dn_b[c])
                            dn_sc_batches[c].append(dnsc_b[c])

                raw_map.clear()

                layer_moe_arrays = {
                    "main.moe.w_gu_i4": [np.concatenate(gu_u8_batches[c], axis=0) for c in range(num_chips)],
                    "main.moe.w_gu_sc": [np.concatenate(gu_sc_batches[c], axis=0) for c in range(num_chips)],
                    "main.moe.w_dn_i4": [np.concatenate(dn_u8_batches[c], axis=0) for c in range(num_chips)],
                    "main.moe.w_dn_sc": [np.concatenate(dn_sc_batches[c], axis=0) for c in range(num_chips)],
                }

                # Append to MoE buffers & flush any completed slice immediately to free RAM!
                for mname, per_chip_l in layer_moe_arrays.items():
                    for c in range(num_chips):
                        moe_buffers[mname][c].append(per_chip_l[c])
                    if not moe_is_bundle[mname]:
                        s_idx = moe_next_slice_idx[mname]
                        lo, hi = moe_slices[mname][s_idx]
                        if (l_idx + 1) == hi:
                            assert moe_buf_start_layer[mname] == lo
                            dt_name, pshape = moe_specs[mname]
                            slice_shape = (hi - lo,) + pshape[1:]
                            _, slice_nbytes, _ = _packed_byte_shape_and_size(slice_shape, dt_name)
                            safe_name = mname.replace(".", "_")
                            chip_objs: list[dict[str, Any]] = []
                            for c in range(num_chips):
                                while len(inflight) >= max(1, max_inflight_uploads):
                                    _drain_one()
                                stacked_slice = np.ascontiguousarray(np.stack(moe_buffers[mname][c], axis=0))
                                moe_buffers[mname][c].clear()
                                if stacked_slice.nbytes != slice_nbytes:
                                    raise RuntimeError(
                                        f"MoE slice size mismatch on {mname} [{lo}:{hi}]: {stacked_slice.nbytes} != {slice_nbytes}"
                                    )
                                rel_obj = f"chip{c}/{safe_name}_s{lo:04d}_{hi:04d}.bin"
                                obj_meta: dict[str, Any] = {"chip": c, "path": rel_obj, "nbytes": slice_nbytes}
                                chip_objs.append(obj_meta)
                                inflight.append((upload_pool.submit(_upload_one, rel_obj, stacked_slice), obj_meta))
                            moe_chunk_descs[mname].append(
                                {
                                    "start": lo,
                                    "end": hi,
                                    "slice_shape": list(slice_shape),
                                    "nbytes_per_chip": slice_nbytes,
                                    "objects": chip_objs,
                                }
                            )
                            moe_next_slice_idx[mname] = s_idx + 1
                            moe_buf_start_layer[mname] = hi

                if (l_idx + 1) % 2 == 0 or (l_idx + 1) == num_layers:
                    while inflight:
                        _drain_one()
                    _flush_resume_ledger()
                t_q = time.perf_counter() - t_q0
                print(
                    f"[st_convert] Layer {l_idx + 1:2d}/{num_layers} ({scheme}) done "
                    f"(fetch={t_dl:.2f}s, quant={t_q:.2f}s, elapsed={time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
        finally:
            prefetch_pool.shutdown(wait=False)

        # 5. Emit stacked SWA & Global dense leaves, MoE metadata/bundles, and DSpark leaves in exact order
        for f in StackedSWADenseV3._fields:
            mname = f"main.swa.{f}"
            if not swa_fields[f][0]:
                _emit_static_leaf(upload_pool, mname, _SWA_FIELD_DTYPES[f], (0,), None)
            else:
                stacked = [np.ascontiguousarray(np.stack(lst, axis=0)) for lst in swa_fields[f]]
                _emit_static_leaf(upload_pool, mname, _SWA_FIELD_DTYPES[f], tuple(stacked[0].shape), stacked)
            swa_fields[f] = [[] for _ in range(num_chips)]

        for f in StackedGlobalDenseV3._fields:
            mname = f"main.glob.{f}"
            if not glob_fields[f][0]:
                _emit_static_leaf(upload_pool, mname, _GLOB_FIELD_DTYPES[f], (0,), None)
            else:
                stacked = [np.ascontiguousarray(np.stack(lst, axis=0)) for lst in glob_fields[f]]
                _emit_static_leaf(upload_pool, mname, _GLOB_FIELD_DTYPES[f], tuple(stacked[0].shape), stacked)
            glob_fields[f] = [[] for _ in range(num_chips)]

        for mname, (dt_name, pshape) in moe_specs.items():
            _, nbytes_chip, storage_enc = _packed_byte_shape_and_size(pshape, dt_name)
            if moe_is_bundle[mname]:
                stacked = [np.ascontiguousarray(np.stack(lst, axis=0)) for lst in moe_buffers[mname]]
                _emit_static_leaf(upload_pool, mname, dt_name, pshape, stacked)
                moe_buffers[mname] = [[] for _ in range(num_chips)]
            else:
                chunked_entries.append(
                    {
                        "name": mname,
                        "present": True,
                        "storage": "chunked",
                        "per_chip_shape": list(pshape),
                        "dtype": dt_name,
                        "storage_encoding": storage_enc,
                        "nbytes_per_chip": nbytes_chip,
                        "chunks": moe_chunk_descs[mname],
                    }
                )

        # Upload per-chip bundles
        bundle_files: list[dict[str, Any]] = []
        for c in range(num_chips):
            rel_obj = f"chip{c}/bundle.bin"
            b_meta: dict[str, Any] = {"chip": c, "path": rel_obj, "nbytes": len(bundle_bufs[c])}
            bundle_files.append(b_meta)
            b_np = np.frombuffer(bundle_bufs[c], dtype=np.uint8)
            inflight.append((upload_pool.submit(_upload_one, rel_obj, b_np), b_meta))

        while inflight:
            _drain_one()

    main_scalars = {
        "group_size": int(group_size),
        "log_scale_floor": int(tcfg.get("log_scaling_n_floor", 128000)),
        "log_scale_alpha": float(tcfg.get("log_scaling_alpha", 0.1)),
        "situ_beta": float(tcfg.get("mlp_gate_softcap", 4.0)),
        "situ_linear_beta": float(tcfg.get("mlp_up_softcap", 25.0)),
        "qk_clip": float(tcfg.get("qk_l2_clip_threshold", 22.627416997969522)),
        "rel_clip": float(tcfg.get("rel_l2_clip_threshold", 8.0)),
        "route_scale": float(tcfg.get("route_scale", 8.0)),
        "final_logit_softcapping": float(tcfg.get("final_logit_softcapping", 30.0)),
        "unpadded_vocab_size": int(unpadded_vocab),
    }

    manifest: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "layout_version": LAYOUT_VERSION,
        "quantizer_revision": QUANTIZER_REVISION,
        "expert_permutation_sha256": perm_sha,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_chips": num_chips,
        "moe_sharding": "tp4",
        "has_dspark": dspark_scalars is not None,
        "has_tokenizer": has_tokenizer,
        "tokenizer_path": TOKENIZER_FILENAME if has_tokenizer else None,
        "mmproj_filename": mmproj_filename,
        "mmproj_sha256": mmproj_sha256,
        "source_mmproj": str(mmproj_source) if mmproj_source is not None else None,
        "source_main": source,
        "source_dspark": str(eff_dspark_source) if eff_dspark_source is not None else None,
        "total_weight_bytes": total_bytes,
        "bundle_files": bundle_files,
        "main_scalars": main_scalars,
        "dspark_scalars": dspark_scalars,
        "tensors": bundle_entries + chunked_entries + null_entries,
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    total_bytes += _write_object(dest_prefix, MANIFEST_FILENAME, manifest_bytes, content_type="application/json")
    num_objects += 1

    elapsed = max(time.perf_counter() - t0, 1e-6)
    tp_mb_s = (total_bytes / 1e6) / elapsed
    print(
        f"[st_convert] COMPLETE: Saved {CHECKPOINT_FORMAT_VERSION} to {dest_prefix}: "
        f"{total_bytes / 1e9:.2f} GB ({num_objects} objects) in {elapsed:.1f}s ({tp_mb_s:.1f} MB/s)",
        flush=True,
    )
    return CheckpointSaveReport(
        prefix=dest_prefix,
        format_version=CHECKPOINT_FORMAT_VERSION,
        num_chips=num_chips,
        total_bytes=total_bytes,
        num_objects=num_objects,
        elapsed_seconds=elapsed,
        throughput_mb_s=tp_mb_s,
        expert_permutation_sha256=perm_sha,
    )


# ---------------------------------------------------------------------------
# Zero-Egress GCS Multi-Region Server-Side `rewriteTo` Mirror
# ---------------------------------------------------------------------------
def gcs_mirror_prefix_server_side(
    src_gcs_prefix: str,
    dst_gcs_prefixes: list[str],
    *,
    max_workers: int = 32,
) -> None:
    """Server-side copy all objects under `src_gcs_prefix` to each `dst_gcs_prefixes` via GCS `rewriteTo`."""
    import http.client
    import ssl
    import urllib.request

    src_bucket, src_dir = _split_gcs_uri(src_gcs_prefix.rstrip("/"))
    src_dir_slash = src_dir + "/"
    ssl_ctx = ssl.create_default_context()

    # List all objects under src_bucket/src_dir_slash
    objs: list[tuple[str, int]] = []
    page_token: Optional[str] = None
    while True:
        tok = _get_gcs_bearer_token()
        q = f"prefix={quote(src_dir_slash, safe='')}&maxResults=1000"
        if page_token:
            q += f"&pageToken={quote(page_token, safe='')}"
        url = f"https://storage.googleapis.com/storage/v1/b/{quote(src_bucket, safe='')}/o?{q}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
        with urllib.request.urlopen(req, timeout=60, context=ssl_ctx) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for item in data.get("items", []):
            name = str(item["name"])
            if name.startswith(src_dir_slash):
                rel = name[len(src_dir_slash) :]
                if rel:
                    objs.append((rel, int(item.get("size", 0))))
        page_token = data.get("nextPageToken")
        if not page_token:
            break

    # Ensure manifest.json is copied LAST so readers never observe a partial mirror
    objs.sort(key=lambda x: (1 if x[0] == MANIFEST_FILENAME else 0, x[0]))

    for dst_prefix in dst_gcs_prefixes:
        dst_bucket, dst_dir = _split_gcs_uri(dst_prefix.rstrip("/"))
        t0 = time.perf_counter()

        def _rewrite_one(rel_and_sz: tuple[str, int]) -> int:
            rel, sz = rel_and_sz
            s_obj = quote(f"{src_dir}/{rel}", safe="")
            d_obj = quote(f"{dst_dir}/{rel}", safe="")
            rw_tok: Optional[str] = None
            conn = http.client.HTTPSConnection("storage.googleapis.com", timeout=120, context=ssl_ctx)
            try:
                while True:
                    btok = _get_gcs_bearer_token()
                    path = (
                        f"/storage/v1/b/{quote(src_bucket, safe='')}/o/{s_obj}"
                        f"/rewriteTo/b/{quote(dst_bucket, safe='')}/o/{d_obj}"
                    )
                    if rw_tok:
                        path += f"?rewriteToken={quote(rw_tok, safe='')}"
                    conn.request(
                        "POST",
                        path,
                        body=b"",
                        headers={"Authorization": f"Bearer {btok}", "Content-Length": "0"},
                    )
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.status != 200:
                        raise RuntimeError(
                            f"GCS rewrite failed ({resp.status}) for {rel} -> {dst_bucket}: {raw[:300]!r}"
                        )
                    res = json.loads(raw.decode("utf-8"))
                    if res.get("done"):
                        return sz
                    rw_tok = res.get("rewriteToken")
            finally:
                conn.close()

        non_manifest = [x for x in objs if x[0] != MANIFEST_FILENAME]
        manifest_only = [x for x in objs if x[0] == MANIFEST_FILENAME]
        copied_bytes = 0
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            for b in pool.map(_rewrite_one, non_manifest):
                copied_bytes += b
        for x in manifest_only:
            copied_bytes += _rewrite_one(x)
        dt = max(time.perf_counter() - t0, 1e-6)
        print(
            f"[gcs_mirror] Mirrored {len(objs)} objects ({copied_bytes / 1e9:.2f} GB) "
            f"from {src_gcs_prefix} -> {dst_prefix} in {dt:.1f}s ({(copied_bytes / 1e6) / dt:.1f} MB/s)",
            flush=True,
        )
