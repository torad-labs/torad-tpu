# cython: annotation_typing=False
"""Shared KV page representation, packing and wire-format compatibility."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence
import numpy as np

try:
    import ml_dtypes

    BF16 = ml_dtypes.bfloat16
except ImportError:  # pragma: no cover - ml_dtypes is a hard repo dependency
    BF16 = np.uint16

try:
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    _HAVE_JAX = True
except ImportError:  # pragma: no cover - exercised only in jax-less environments
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    Mesh = None  # type: ignore[assignment]
    NamedSharding = None  # type: ignore[assignment]
    P = None  # type: ignore[assignment]
    _HAVE_JAX = False

from torad_tpu.cache.prefix.pages import BoundarySnapshot
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE

GLOBAL_NUM_LAYERS: int = 8
GLOBAL_LAYER_IDS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)
NUM_KV_HEADS: int = 2
HEAD_DIM: int = 128
NUM_CHIPS_V5P: int = 4
DEFAULT_MAX_HOST_BYTES: int = 256 * 1024**3

# KV format descriptor: identifies how page bytes are encoded so pages written by one
# configuration are never silently restored into another (e.g. hybrid_int4 FWHT-rotated
# int4 V vs plain int8). Used on KVPage, the tiered manager and .kvp headers.
from torad_tpu.config.cache import (
    KV_MODES as KV_MODES,
    KV_MODE_HYBRID_INT4 as KV_MODE_HYBRID_INT4,
    KV_MODE_INT4 as KV_MODE_INT4,
    KV_MODE_INT8 as KV_MODE_INT8,
    KV_MODE_K8V4_FOR as KV_MODE_K8V4_FOR,
)
INT4_CODEC_NIBBLE = "nibble"
SCALE_LAYOUT_1X = "1x"

KV_FORMAT_FIELDS = ("kv_mode", "fwht_rotated", "int4_codec", "scale_layout")


def default_kv_format(kv_mode: str | None = None) -> dict:
    return {
        "kv_mode": kv_mode or KV_MODE_INT8,
        "fwht_rotated": False,
        "int4_codec": INT4_CODEC_NIBBLE,
        "scale_layout": SCALE_LAYOUT_1X,
    }


def kv_format_from_kwargs(
    kv_mode: str | None,
    fwht_rotated: bool,
    int4_codec: str,
    scale_layout: str,
    kv_dtype_fallback: str = "int8",
) -> dict:
    mode = kv_mode or kv_dtype_fallback
    if mode not in KV_MODES:
        raise ValueError(f"kv_mode must be one of {KV_MODES}, got {mode!r}")
    if mode == KV_MODE_INT8 and fwht_rotated:
        # int8 pages are never FWHT-rotated in v1; keep the check honest.
        raise ValueError("kv_mode='int8' cannot carry fwht_rotated=True")
    return {
        "kv_mode": mode,
        "fwht_rotated": bool(fwht_rotated),
        "int4_codec": str(int4_codec),
        "scale_layout": str(scale_layout),
    }


def check_kv_format(actual: dict, expected: dict, *, what: str = "KV page") -> None:
    """Raise ValueError unless ``actual`` matches ``expected`` on every descriptor field."""
    mismatches = [f"{f}: expected {expected[f]!r}, got {actual.get(f)!r}" for f in KV_FORMAT_FIELDS if actual.get(f) != expected[f]]
    if mismatches:
        raise ValueError(f"{what} format mismatch: " + "; ".join(mismatches))


def _xp_of(arr):
    return jnp if type(arr).__module__.startswith("jax") else np


def _is_int4_dtype(dtype) -> bool:
    return "int4" in str(np.dtype(dtype)) or "int4" in str(dtype)


# ---------------------------------------------------------------------------
# int4 nibble packing (2 values per byte, two's complement)
# ---------------------------------------------------------------------------

def pack_int4_nibbles(values):
    """Pack int4 values in ``[-8, 7]`` into ``uint8``, low nibble = even index.

    Input shape ``(..., D)`` with even ``D``; output ``(..., D // 2)`` uint8.
    Works on NumPy and JAX arrays.
    """
    xp = _xp_of(values)
    x = values.astype(xp.int8) & 0x0F  # two's complement low nibble
    even = x[..., 0::2].astype(xp.uint8)
    odd = x[..., 1::2].astype(xp.uint8)
    return even | (odd << 4)


def unpack_int4_nibbles(packed, out_dtype=np.int8):
    """Unpack ``uint8`` nibbles to int4 values in ``[-8, 7]`` (inverse of :func:`pack_int4_nibbles`)."""
    xp = _xp_of(packed)
    u = packed.astype(xp.uint8)
    lo = (u & 0x0F).astype(xp.int16)
    hi = ((u >> 4) & 0x0F).astype(xp.int16)
    lo = xp.where(lo >= 8, lo - 16, lo).astype(xp.int8)
    hi = xp.where(hi >= 8, hi - 16, hi).astype(xp.int8)
    interleaved = xp.stack([lo, hi], axis=-1)
    out = interleaved.reshape(u.shape[:-1] + (u.shape[-1] * 2,))
    return out.astype(out_dtype)


# ---------------------------------------------------------------------------
# bf16 1x scale pack / unpack (drop VMEM sublane replication)
# ---------------------------------------------------------------------------

def pack_kv_scales_1x(scales, *, verify: bool = True):
    """Pack replicated ``(..., heads, 8, page)`` scales into ``(..., heads, page)``.

    The 8 sublane slots are byte-identical replicas. With ``verify=True`` (default) a mismatch
    raises ``ValueError`` instead of silently dropping data.
    """
    xp = _xp_of(scales)
    if scales.ndim < 3:
        raise ValueError(f"scales must have at least 3 dims, got {scales.shape}")
    if scales.shape[-2] != 8:
        raise ValueError(f"scales sublane axis must be 8, got shape {scales.shape}")
    head = scales[..., 0:1, :]
    if verify:
        if not bool(xp.all(scales == xp.broadcast_to(head, scales.shape))):
            raise ValueError("scales are not 8x-replicated; refusing to drop sublanes")
    return scales[..., 0, :]


def unpack_kv_scales_8x(scales, *, num_sublanes: int = 8):
    """Broadcast ``(..., heads, page)`` (or ``(..., heads, 1, page)``) to ``(..., heads, num_sublanes, page)``."""
    xp = _xp_of(scales)
    if scales.ndim >= 3 and scales.shape[-2] == 1:
        scales = scales[..., 0, :]
    return xp.broadcast_to(scales[..., None, :], scales.shape[:-1] + (num_sublanes, scales.shape[-1]))


# ---------------------------------------------------------------------------
# Page payload
# ---------------------------------------------------------------------------


@dataclass
class KVPage:
    """Host payload for one global KV page.

    ``k`` / ``v``: ``(num_chips, num_layers, num_kv_heads, page_size, head_dim)`` int8,
    or packed uint8 ``(..., head_dim // 2)`` for int4.
    ``k_scales`` / ``v_scales``: 1x bf16 scales, ``(num_chips, num_layers, num_kv_heads, page_size)``.

    The ``kv_*`` / ``*_codec`` / ``scale_layout`` fields carry the format descriptor:
    how the int4 payload was encoded (e.g. FWHT-rotated vs plain), and how scales are
    stored. ``None`` means "not stamped yet"; the tier that stores the page fills in the
    expected descriptor value on insert.
    """

    k: Any
    v: Any
    k_scales: Any
    v_scales: Any
    dspark_k: Any = None
    dspark_v: Any = None
    dspark_k_scales: Any = None
    dspark_v_scales: Any = None
    v_means_rot: Any = None
    kv_mode: str | None = None
    fwht_rotated: bool | None = None
    int4_codec: str | None = None
    scale_layout: str | None = None

    def format_descriptor(self) -> dict:
        return {
            "kv_mode": self.kv_mode,
            "fwht_rotated": self.fwht_rotated,
            "int4_codec": self.int4_codec,
            "scale_layout": self.scale_layout,
        }

    def as_numpy(self) -> "KVPage":
        return KVPage(
            k=np.ascontiguousarray(np.asarray(self.k)),
            v=np.ascontiguousarray(np.asarray(self.v)),
            k_scales=np.ascontiguousarray(np.asarray(self.k_scales)),
            v_scales=np.ascontiguousarray(np.asarray(self.v_scales)),
            dspark_k=None if self.dspark_k is None else np.ascontiguousarray(np.asarray(self.dspark_k)),
            dspark_v=None if self.dspark_v is None else np.ascontiguousarray(np.asarray(self.dspark_v)),
            dspark_k_scales=None if self.dspark_k_scales is None else np.ascontiguousarray(np.asarray(self.dspark_k_scales)),
            dspark_v_scales=None if self.dspark_v_scales is None else np.ascontiguousarray(np.asarray(self.dspark_v_scales)),
            v_means_rot=None if self.v_means_rot is None else np.ascontiguousarray(np.asarray(self.v_means_rot)),
            kv_mode=self.kv_mode,
            fwht_rotated=self.fwht_rotated,
            int4_codec=self.int4_codec,
            scale_layout=self.scale_layout,
        )


def page_bytes_per_chip(
    kv_dtype: str,
    *,
    num_layers: int = GLOBAL_NUM_LAYERS,
    num_kv_heads: int = NUM_KV_HEADS,
    page_size: int = BLOCKSPEC_PAGE_SIZE,
    head_dim: int = HEAD_DIM,
    v_dtype: str | None = None,
    include_v_means_rot: bool = False,
    include_dspark_global: bool = False,
) -> int:
    """Bytes one Tier-2 page occupies per chip (K+V plus 1x bf16 scales, optional FoR means & DSpark)."""
    k_elem = 1 if kv_dtype == "int8" else 0.5
    eff_v_dtype = kv_dtype if v_dtype is None else v_dtype
    v_elem = 1 if eff_v_dtype == "int8" else 0.5
    kv = num_layers * num_kv_heads * page_size * head_dim * (k_elem + v_elem)
    scales = 2 * num_layers * num_kv_heads * page_size * 2  # bf16
    vm_bytes = (num_layers * num_kv_heads * head_dim * 2) if include_v_means_rot else 0
    extra = (
        (2 * num_kv_heads * page_size * head_dim + 2 * num_kv_heads * page_size * 2)
        if include_dspark_global
        else 0
    )
    return int(kv + scales + vm_bytes + extra)


# ---------------------------------------------------------------------------
# HostPinnedKVPoolV3 — Tier-2 slab
# ---------------------------------------------------------------------------
