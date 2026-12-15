# cython: annotation_typing=False
"""Tiered HBM3 -> Host DDR5 global-KV management for the Inkling 2 Small v3 v5p-8 engine.

`GlobalKVPoolV3` keeps global KV pages (8 layers x 2 heads x 1024 tokens x 128 head_dim,
int8 or FWHT-int4) in TPU HBM3. When HBM fills, pages used to be dropped; this module adds
a Tier-2 tier in host DDR5 (~448 GiB across the v5p-8 hosts) so nothing is dropped:

  * 1x scale packing: device pages carry ``(page, 2, 8, 1024)`` bf16 scales where the 8
    sublanes are byte-identical replicas kept for VMEM sublane alignment. ``pack_kv_scales_1x``
    stores a single copy (``(..., 2, 1024)``), cutting scale storage 8x (512 KiB -> 64 KiB per
    page per chip), bit-exact.
  * ``HostPinnedKVPoolV3``: a Tier-2 slab sharded across ``num_chips`` chips, backed by a
    ``memory_kind="pinned_host"`` ``NamedSharding`` when the active JAX backend supports it,
    with a contiguous host NumPy buffer otherwise. int4 pages are stored nibble-packed
    (2 values / byte) so an int4 page costs ~half the host bytes of an int8 page.
  * ``TieredKVManagerV3``: thread-safe coordinator between HBM and host tiers implementing
    CachedAttention-style idle write-through mirroring, dual TTLs (``ttl_hot_s`` HBM -> host
    demotion, ``ttl_warm_s`` host eviction), layer-wise async H2D restore streaming (Global
    layer 0 / model layer 5 signals first), and zero-drop swap-out / swap-in of active
    sessions under HBM pressure.

Page payloads are carried in :class:`KVPage` with 1x-packed scales (``k_scales`` /
``v_scales`` shape ``(num_chips, num_layers, num_kv_heads, page_size)``). Scales arriving from
the device in 8x form are packed with :func:`pack_kv_scales_1x` (sublane axis = -2); the
inverse is :func:`unpack_kv_scales_8x`. KV with ``kv_dtype="int4"`` is stored nibble-packed
(``uint8``, ``head_dim`` halved); int4 arrays passed to the host pool are packed automatically.
"""

from __future__ import annotations

from collections import OrderedDict
import sys
import threading
import time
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

from models.inkling2_small.serving.prefix_cache import BoundarySnapshot

BLOCKSPEC_PAGE_SIZE: int = 1024
GLOBAL_NUM_LAYERS: int = 8
GLOBAL_LAYER_IDS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)
NUM_KV_HEADS: int = 2
HEAD_DIM: int = 128
NUM_CHIPS_V5P: int = 4
DEFAULT_MAX_HOST_BYTES: int = 256 * 1024**3

# KV format descriptor: identifies how page bytes are encoded so pages written by one
# configuration are never silently restored into another (e.g. hybrid_int4 FWHT-rotated
# int4 V vs plain int8). Used on KVPage, the tiered manager and .kvp headers.
KV_MODE_INT8 = "int8"
KV_MODE_INT4 = "int4"
KV_MODE_HYBRID_INT4 = "hybrid_int4"
KV_MODE_K8V4_FOR = "k8v4_for"
KV_MODES = (KV_MODE_INT8, KV_MODE_INT4, KV_MODE_HYBRID_INT4, KV_MODE_K8V4_FOR)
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


__all__ = [
    "BF16",
    "BLOCKSPEC_PAGE_SIZE",
    "INT4_CODEC_NIBBLE",
    "KV_FORMAT_FIELDS",
    "KV_MODE_HYBRID_INT4",
    "KV_MODE_INT4",
    "KV_MODE_INT8",
    "KV_MODE_K8V4_FOR",
    "KV_MODES",
    "SCALE_LAYOUT_1X",
    "check_kv_format",
    "default_kv_format",
    "kv_format_from_kwargs",
    "GLOBAL_LAYER_IDS",
    "GLOBAL_NUM_LAYERS",
    "HEAD_DIM",
    "NUM_CHIPS_V5P",
    "NUM_KV_HEADS",
    "DEFAULT_MAX_HOST_BYTES",
    "KVPage",
    "HostPinnedKVPoolV3",
    "TieredKVManagerV3",
    "SessionSwapRecord",
    "LayerStreamHandle",
    "pack_int4_nibbles",
    "unpack_int4_nibbles",
    "pack_kv_scales_1x",
    "unpack_kv_scales_8x",
    "page_bytes_per_chip",
]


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


class HostPinnedKVPoolV3:
    """Tier-2 host DDR5 slab for global KV pages, sharded across ``num_chips`` chips.

    A single contiguous tensor per array is created as a
    ``NamedSharding(mesh, P("tp"), memory_kind="pinned_host")`` JAX array when the active JAX
    backend supports pinned host memory; otherwise contiguous NumPy buffers are used. The
    leading axis is always the chip axis.
    """

    def __init__(
        self,
        *,
        num_chips: int = NUM_CHIPS_V5P,
        page_size: int = BLOCKSPEC_PAGE_SIZE,
        num_layers: int = GLOBAL_NUM_LAYERS,
        num_kv_heads: int = NUM_KV_HEADS,
        head_dim: int = HEAD_DIM,
        kv_dtype: str = "int8",
        v_dtype: str | None = None,
        include_v_means_rot: bool = False,
        max_host_pages: int | None = None,
        max_host_bytes: int = DEFAULT_MAX_HOST_BYTES,
        use_pinned_host: bool | None = None,
        mesh: Any = None,
        include_dspark_global: bool = False,
    ) -> None:
        if kv_dtype not in ("int8", "int4"):
            raise ValueError(f"kv_dtype must be 'int8' or 'int4', got {kv_dtype!r}")
        eff_v_dtype = kv_dtype if v_dtype is None else v_dtype
        if eff_v_dtype not in ("int8", "int4"):
            raise ValueError(f"v_dtype must be 'int8' or 'int4', got {v_dtype!r}")
        if not 1 <= num_chips <= 8:
            raise ValueError(f"num_chips must be in [1, 8], got {num_chips}")
        self.num_chips = int(num_chips)
        self.page_size = int(page_size)
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.kv_dtype = kv_dtype
        self.k_dtype = kv_dtype
        self.v_dtype = eff_v_dtype
        self.include_v_means_rot = bool(include_v_means_rot)
        self.include_dspark_global = bool(include_dspark_global)
        self.bytes_per_page_per_chip = page_bytes_per_chip(
            kv_dtype,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            page_size=page_size,
            head_dim=head_dim,
            v_dtype=self.v_dtype,
            include_v_means_rot=self.include_v_means_rot,
            include_dspark_global=self.include_dspark_global,
        )
        self.bytes_per_page = self.bytes_per_page_per_chip * self.num_chips
        if max_host_pages is None:
            max_host_pages = int(max_host_bytes) // self.bytes_per_page
        self.max_host_pages = int(max_host_pages)
        if self.max_host_pages <= 0:
            raise ValueError("max_host_pages must be positive")

        self._mesh = mesh
        self._pinned = self._resolve_pinned(use_pinned_host, mesh)
        self._pinned_sharding = (
            NamedSharding(self._mesh, P("tp"), memory_kind="pinned_host")
            if self._pinned
            else None
        )
        # 1 contiguous DDR5 `uint8` buffer per populated slot (`0` boot RAM, exactly 1 Linux `mmap` VMA per
        # 15 MB page -> 16,043 pages / 224 GiB uses ~16K VMAs << Ubuntu 22.04 `vm.max_map_count = 65530`,
        # releases exact per-page RSS immediately on `free_slot`, and avoids PJRT `Delinearize` VMA crashes).
        self._slots: dict[int, KVPage] = {}
        self._slot_bufs: dict[int, np.ndarray] = {}
        self._slot_layouts: dict[int, tuple[dict[str, Any], tuple[tuple[str, tuple[int, ...], np.dtype, int, int], ...]]] = {}
        self._allocated_slots: set[int] = set()

        self._lock = threading.Lock()
        self._free: list[int] = list(range(self.max_host_pages - 1, -1, -1))
        self._used = 0

    # ----------------------------------------------------------------
    # construction helpers
    # ----------------------------------------------------------------
    def _resolve_pinned(self, use_pinned_host: bool | None, mesh: Any) -> bool:
        if not _HAVE_JAX:
            return False
        # Default (`None`) uses 256-page contiguous NumPy DDR5 byte slabs (`<= 64` VMAs for 224 GiB)
        # because `read_page` unpacks to NumPy for 64-page `H2D_RESTORE_BATCH_PAGES` transfers anyway,
        # whereas per-page `pinned_host` PJRT buffers consume ~36 Linux VMAs/page and hit `vm.max_map_count`.
        if not use_pinned_host:
            return False
        try:
            cand_mesh = mesh if mesh is not None else Mesh(np.array(jax.devices()), axis_names=("tp",))
            jax.device_put(
                np.zeros((self.num_chips,), dtype=np.uint8),
                NamedSharding(cand_mesh, P("tp"), memory_kind="pinned_host"),
            )
            self._mesh = cand_mesh
            return True
        except Exception:
            self._mesh = None
            if use_pinned_host is True:
                raise
            return False

    def _make_slab(self, shape, dtype):
        shape = tuple(int(s) for s in shape)
        if self._pinned:
            sharding = NamedSharding(
                self._mesh, P("tp") + (None,) * (len(shape) - 1), memory_kind="pinned_host"
            )
            return jax.device_put(np.empty(shape, dtype=dtype), sharding)
        return np.empty(shape, dtype=dtype)

    # ----------------------------------------------------------------
    # capacity
    # ----------------------------------------------------------------
    @property
    def pinned_host(self) -> bool:
        return self._pinned

    @property
    def num_slots(self) -> int:
        return self.max_host_pages

    @property
    def num_free(self) -> int:
        with self._lock:
            return len(self._free)

    @property
    def bytes_used(self) -> int:
        with self._lock:
            return self._used * self.bytes_per_page

    @property
    def bytes_free(self) -> int:
        return self.bytes_per_page * self.num_free

    # ----------------------------------------------------------------
    # slot management
    # ----------------------------------------------------------------
    def alloc_slot(self) -> int:
        with self._lock:
            if not self._free:
                raise RuntimeError("HostPinnedKVPoolV3 exhausted (no free host slots)")
            slot = self._free.pop()
            self._allocated_slots.add(slot)
            self._used += 1
            return slot

    def free_slot(self, slot: int) -> None:
        with self._lock:
            if slot < 0 or slot >= self.max_host_pages:
                raise ValueError(f"host slot {slot} out of range")
            if slot not in self._allocated_slots:
                return
            self._allocated_slots.remove(slot)
            self._slots.pop(slot, None)
            self._slot_bufs.pop(slot, None)
            self._slot_layouts.pop(slot, None)
            self._free.append(slot)
            self._used -= 1

    # ----------------------------------------------------------------
    # page IO
    # ----------------------------------------------------------------
    def _prepare_kv(self, arr, name: str, *, target_dtype: str | None = None):
        tdt = self.kv_dtype if target_dtype is None else target_dtype
        a = np.asarray(np.asarray(arr))  # device -> host buffer
        if _is_int4_dtype(a.dtype):
            if tdt != "int4":
                raise ValueError(f"{name}: int4 data into an int8 pool")
            a = pack_int4_nibbles(a)
        elif tdt == "int4":
            if a.dtype == np.uint8 and a.shape[-1] == self.head_dim // 2:
                return np.ascontiguousarray(a)  # already nibble-packed
            raise ValueError(f"{name}: expected int4 values or packed uint8 for int4 pool, got {a.dtype}")
        elif a.dtype != np.int8:
            a = a.astype(np.int8)
        return np.ascontiguousarray(a)

    def write_page(self, slot: int, page: KVPage) -> None:
        k = self._prepare_kv(page.k, "k", target_dtype=self.k_dtype)
        v = self._prepare_kv(page.v, "v", target_dtype=self.v_dtype)
        ks = np.asarray(page.k_scales)
        vs = np.asarray(page.v_scales)
        if ks.ndim != k.ndim - 1 or vs.ndim != v.ndim - 1:
            raise ValueError(
                f"scales must be 1x (shape (..., num_layers, heads, page)); "
                f"got {ks.shape} for k and {vs.shape} for v (k is {k.shape})"
            )
        vm: np.ndarray | None = None
        if page.v_means_rot is not None:
            vm_raw = np.asarray(page.v_means_rot)
            if vm_raw.ndim == k.ndim and vm_raw.shape[-2] == 8:
                vm_raw = pack_kv_scales_1x(vm_raw, verify=False)
            vm = np.ascontiguousarray(vm_raw)
        elif self.include_v_means_rot:
            raise ValueError("k8v4_for host KV pool requires v_means_rot on KVPage")
        has_ds = (
            page.dspark_k is not None
            and page.dspark_v is not None
            and page.dspark_k_scales is not None
            and page.dspark_v_scales is not None
        )
        if has_ds:
            dk = np.ascontiguousarray(np.asarray(page.dspark_k, dtype=np.int8))
            dv = np.ascontiguousarray(np.asarray(page.dspark_v, dtype=np.int8))
            dks = np.ascontiguousarray(np.asarray(page.dspark_k_scales))
            dvs = np.ascontiguousarray(np.asarray(page.dspark_v_scales))
        else:
            dk = dv = dks = dvs = None
        desc = page.format_descriptor()

        def _stored(**fields):
            fields.setdefault("kv_mode", desc["kv_mode"])
            fields.setdefault("fwht_rotated", desc["fwht_rotated"])
            fields.setdefault("int4_codec", desc["int4_codec"])
            fields.setdefault("scale_layout", desc["scale_layout"])
            return KVPage(**fields)

        if self._pinned and self._pinned_sharding is not None:
            stored = _stored(
                k=jax.device_put(k, self._pinned_sharding),
                v=jax.device_put(v, self._pinned_sharding),
                k_scales=jax.device_put(ks, self._pinned_sharding),
                v_scales=jax.device_put(vs, self._pinned_sharding),
                dspark_k=None if dk is None else jax.device_put(dk, self._pinned_sharding),
                dspark_v=None if dv is None else jax.device_put(dv, self._pinned_sharding),
                dspark_k_scales=None if dks is None else jax.device_put(dks, self._pinned_sharding),
                dspark_v_scales=None if dvs is None else jax.device_put(dvs, self._pinned_sharding),
                v_means_rot=None if vm is None else jax.device_put(vm, self._pinned_sharding),
            )
            with self._lock:
                if slot not in self._allocated_slots:
                    return
                self._slots[slot] = stored
            return

        ks_c = np.ascontiguousarray(ks)
        vs_c = np.ascontiguousarray(vs)
        named_arrays: tuple[tuple[str, np.ndarray | None], ...] = (
            ("k", k),
            ("v", v),
            ("k_scales", ks_c),
            ("v_scales", vs_c),
            ("dspark_k", dk),
            ("dspark_v", dv),
            ("dspark_k_scales", dks),
            ("dspark_v_scales", dvs),
            ("v_means_rot", vm),
        )
        entries_meta: list[tuple[str, tuple[int, ...], np.dtype, int, int]] = []
        byte_views: list[tuple[int, int, np.ndarray]] = []
        off = 0
        for fname, arr in named_arrays:
            if arr is None:
                continue
            nb = int(arr.nbytes)
            entries_meta.append((fname, tuple(int(s) for s in arr.shape), arr.dtype, off, nb))
            if nb > 0:
                byte_views.append((off, nb, arr.view(np.uint8).ravel()))
            off += nb

        flat_buf = np.empty((off,), dtype=np.uint8)
        for b_off, b_len, b_arr in byte_views:
            flat_buf[b_off : b_off + b_len] = b_arr
        layout = (desc, tuple(entries_meta))
        with self._lock:
            if slot not in self._allocated_slots:
                return
            self._slot_bufs[slot] = flat_buf
            self._slot_layouts[slot] = layout

    def _unpack_slab_slot_locked(
        self, slot: int, *, only_fields: frozenset[str] | None = None
    ) -> tuple[dict[str, Any], dict[str, np.ndarray | None]]:
        desc, entries_meta = self._slot_layouts[slot]
        buf = self._slot_bufs[slot]
        fields_out: dict[str, np.ndarray | None] = {
            "k": None,
            "v": None,
            "k_scales": None,
            "v_scales": None,
            "dspark_k": None,
            "dspark_v": None,
            "dspark_k_scales": None,
            "dspark_v_scales": None,
            "v_means_rot": None,
        }
        for fname, sh, dt, b_off, b_len in entries_meta:
            if only_fields is not None and fname not in only_fields:
                continue
            fields_out[fname] = buf[b_off : b_off + b_len].view(dt).reshape(sh)
        return desc, fields_out

    def read_page(self, slot: int) -> KVPage:
        with self._lock:
            if slot in self._slot_layouts:
                desc, f_out = self._unpack_slab_slot_locked(slot)
                return KVPage(
                    k=f_out["k"],
                    v=f_out["v"],
                    k_scales=f_out["k_scales"],
                    v_scales=f_out["v_scales"],
                    dspark_k=f_out["dspark_k"],
                    dspark_v=f_out["dspark_v"],
                    dspark_k_scales=f_out["dspark_k_scales"],
                    dspark_v_scales=f_out["dspark_v_scales"],
                    v_means_rot=f_out["v_means_rot"],
                    kv_mode=desc["kv_mode"],
                    fwht_rotated=desc["fwht_rotated"],
                    int4_codec=desc["int4_codec"],
                    scale_layout=desc["scale_layout"],
                )
            stored = self._slots[slot]
        desc = stored.format_descriptor()
        return KVPage(
            k=np.asarray(stored.k),
            v=np.asarray(stored.v),
            k_scales=np.asarray(stored.k_scales),
            v_scales=np.asarray(stored.v_scales),
            dspark_k=None if stored.dspark_k is None else np.asarray(stored.dspark_k),
            dspark_v=None if stored.dspark_v is None else np.asarray(stored.dspark_v),
            dspark_k_scales=None if stored.dspark_k_scales is None else np.asarray(stored.dspark_k_scales),
            dspark_v_scales=None if stored.dspark_v_scales is None else np.asarray(stored.dspark_v_scales),
            v_means_rot=None if stored.v_means_rot is None else np.asarray(stored.v_means_rot),
            kv_mode=desc["kv_mode"],
            fwht_rotated=desc["fwht_rotated"],
            int4_codec=desc["int4_codec"],
            scale_layout=desc["scale_layout"],
        )

    def read_layer(self, slot: int, layer_idx: int) -> KVPage:
        """Read one global layer (``0..7``) of a host page — used by layer-wise restore."""
        with self._lock:
            if slot in self._slot_layouts:
                desc, f_out = self._unpack_slab_slot_locked(
                    slot,
                    only_fields=frozenset({"k", "v", "k_scales", "v_scales", "v_means_rot"}),
                )
                return KVPage(
                    k=f_out["k"][:, layer_idx],
                    v=f_out["v"][:, layer_idx],
                    k_scales=f_out["k_scales"][:, layer_idx],
                    v_scales=f_out["v_scales"][:, layer_idx],
                    v_means_rot=None if f_out["v_means_rot"] is None else f_out["v_means_rot"][:, layer_idx],
                    kv_mode=desc["kv_mode"],
                    fwht_rotated=desc["fwht_rotated"],
                    int4_codec=desc["int4_codec"],
                    scale_layout=desc["scale_layout"],
                )
            stored = self._slots[slot]
        return KVPage(
            k=np.asarray(stored.k)[:, layer_idx],
            v=np.asarray(stored.v)[:, layer_idx],
            k_scales=np.asarray(stored.k_scales)[:, layer_idx],
            v_scales=np.asarray(stored.v_scales)[:, layer_idx],
            v_means_rot=None if stored.v_means_rot is None else np.asarray(stored.v_means_rot)[:, layer_idx],
            kv_mode=stored.kv_mode,
            fwht_rotated=stored.fwht_rotated,
            int4_codec=stored.int4_codec,
            scale_layout=stored.scale_layout,
        )


# ---------------------------------------------------------------------------
# TieredKVManagerV3 — HBM Tier-1 <-> Host Tier-2 coordinator
# ---------------------------------------------------------------------------


@dataclass
class _PageEntry:
    page_hash: bytes
    phys_page: int | None = None  # HBM slot id
    host_slot: int | None = None  # Tier-2 slot id
    refcount: int = 0
    pinned: bool = False
    last_access: float = 0.0
    snapshot: BoundarySnapshot | None = None
    boundary_tokens: int = 0

    @property
    def hbm_resident(self) -> bool:
        return self.phys_page is not None

    @property
    def host_resident(self) -> bool:
        return self.host_slot is not None


@dataclass
class SessionSwapRecord:
    """Result of a swap-out / swap-in of one session's private pages."""

    session_id: str
    page_hashes: list[bytes] = field(default_factory=list)
    phys_pages: dict[bytes, int] = field(default_factory=dict)
    snapshot: BoundarySnapshot | None = None
    boundary_tokens: int = 0
    token_count: int = 0


@dataclass
class LayerStreamHandle:
    """Handle for a layer-wise H2D restore stream."""

    events: list[threading.Event]
    layer_ids: tuple[int, ...]
    page_hashes: list[bytes]
    phys_pages: dict[bytes, int]
    thread: threading.Thread | None = None

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for all layer events; returns True when the restore completed."""
        deadline = None if timeout is None else time.monotonic() + timeout
        for ev in self.events:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not ev.wait(remaining):
                return False
        if self.thread is not None:
            self.thread.join()
        return True

    def wait_layer(self, layer_idx: int, timeout: float | None = None) -> bool:
        """Wait for global layer index ``layer_idx`` (0-based within ``layer_ids``)."""
        return self.events[layer_idx].wait(timeout)


class TieredKVManagerV3:
    """Thread-safe HBM3 <-> host DDR5 coordinator for global KV pages.

    The manager is self-contained: it tracks HBM phys-page allocation itself (``max_hbm_pages``
    slots) so integration with ``LiveTPUv3Engine`` only needs to route its alloc/free paths here.
    Pages are keyed by a caller-owned hash (e.g. the prefix cache's chained SHA-256).
    """

    def __init__(
        self,
        *,
        num_chips: int = NUM_CHIPS_V5P,
        page_size: int = BLOCKSPEC_PAGE_SIZE,
        num_layers: int = GLOBAL_NUM_LAYERS,
        num_kv_heads: int = NUM_KV_HEADS,
        head_dim: int = HEAD_DIM,
        kv_dtype: str = "int8",
        max_hbm_pages: int = 1024,
        max_host_pages: int | None = None,
        max_host_bytes: int = DEFAULT_MAX_HOST_BYTES,
        ttl_hot_s: float = 90.0,
        ttl_warm_s: float = 3600.0,
        auto_sweep_interval_s: float = 0.0,
        on_hbm_page_demoted: Any = None,
        global_layer_ids: Sequence[int] | None = None,
        clock: Any = None,
        mesh: Any = None,
        use_pinned_host: bool | None = None,
        host_pool: HostPinnedKVPoolV3 | None = None,
        kv_mode: str | None = None,
        fwht_rotated: bool = False,
        int4_codec: str = INT4_CODEC_NIBBLE,
        scale_layout: str = SCALE_LAYOUT_1X,
        nvme_tier: Any = None,
        nvme_cache_dir: str | None = None,
        max_nvme_bytes: int = 256 * 1024**3,
        ttl_cold_s: float | None = 86400.0,
        include_dspark_global: bool = False,
        max_snapshot_bytes: int | None = None,
    ) -> None:
        self.page_size = int(page_size)
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.kv_dtype = kv_dtype
        self.num_chips = int(num_chips)
        self.kv_descriptor = kv_format_from_kwargs(
            kv_mode, fwht_rotated, int4_codec, scale_layout, kv_dtype_fallback=kv_dtype
        )
        is_k8v4 = self.kv_descriptor["kv_mode"] == KV_MODE_K8V4_FOR
        self.k_dtype = "int8" if is_k8v4 else kv_dtype
        self.v_dtype = "int4" if is_k8v4 else kv_dtype
        self.include_v_means_rot = is_k8v4
        self.ttl_hot_s = float(ttl_hot_s)
        self.ttl_warm_s = float(ttl_warm_s)
        self._on_hbm_page_demoted = on_hbm_page_demoted
        self._nvme_spills: int = 0
        self._nvme_promotions: int = 0
        self._owns_nvme_tier: bool = False
        if nvme_tier is not None:
            self._nvme_tier = nvme_tier
        elif nvme_cache_dir is not None:
            from models.inkling2_small.serving.nvme_kv_tier import NVMeKVTierV3

            self._nvme_tier = NVMeKVTierV3(
                nvme_cache_dir,
                max_disk_bytes=int(max_nvme_bytes),
                ttl_cold_s=ttl_cold_s,
                clock=(clock if clock is not None else time.monotonic),
                kv_descriptor=self.kv_descriptor,
            )
            self._owns_nvme_tier = True
        else:
            self._nvme_tier = None
        resolved_lids = (
            tuple(5 + 6 * i for i in range(self.num_layers))
            if global_layer_ids is None
            else tuple(int(x) for x in global_layer_ids)
        )
        self.global_layer_ids = resolved_lids
        if len(self.global_layer_ids) != self.num_layers:
            raise ValueError(f"global_layer_ids must have {self.num_layers} entries, got {global_layer_ids}")

        self.host_pool = host_pool or HostPinnedKVPoolV3(
            num_chips=num_chips,
            page_size=page_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_dtype=self.k_dtype,
            v_dtype=self.v_dtype,
            include_v_means_rot=self.include_v_means_rot,
            max_host_pages=max_host_pages,
            max_host_bytes=max_host_bytes,
            use_pinned_host=use_pinned_host,
            mesh=mesh,
            include_dspark_global=include_dspark_global,
        )
        self.max_host_bytes: int = self.host_pool.max_host_pages * self.host_pool.bytes_per_page
        if max_snapshot_bytes is None:
            self.max_snapshot_bytes: int = min(
                16 * 1024**3, max(256 * 1024**2, self.max_host_bytes // 4)
            )
        else:
            self.max_snapshot_bytes = max(0, int(max_snapshot_bytes))

        self.max_hbm_pages = int(max_hbm_pages)
        self._hbm: dict[int, KVPage | None] = {}
        self._hbm_free: list[int] = list(range(self.max_hbm_pages - 1, -1, -1))

        self._entries: dict[bytes, _PageEntry] = {}
        self._snapshot_lru: OrderedDict[bytes, int] = OrderedDict()
        self._snapshot_bytes: int = 0
        self._swaps: dict[str, SessionSwapRecord] = {}
        self._clock = clock if clock is not None else time.monotonic
        self._lock = threading.RLock()

        # Async mirror worker (CachedAttention-style write-through)
        self._cond = threading.Condition(self._lock)
        self._queue: list[tuple[int, bytes]] = []
        self._mirror_submitted = 0
        self._mirror_completed = 0
        self._closed = False
        self._worker = threading.Thread(target=self._mirror_worker, name="tiered-kv-mirror", daemon=True)
        self._worker.start()

        # Optional background auto-offload sweeper (e.g. 30-min idle HBM -> Host DDR5 offload)
        self._sweep_stop_ev = threading.Event()
        self._sweep_thread: threading.Thread | None = None
        if float(auto_sweep_interval_s) > 0.0:
            self.start_auto_sweep(float(auto_sweep_interval_s))

    # --------------------------------------------------------------
    # helpers
    # --------------------------------------------------------------
    @staticmethod
    def _check_hash(page_hash: bytes) -> None:
        if not isinstance(page_hash, bytes) or not page_hash:
            raise ValueError("page_hash must be non-empty bytes")

    def _now(self) -> float:
        return float(self._clock())

    def _stamp_page_format(self, page: KVPage) -> KVPage:
        """Validate a page against this tier's descriptor and stamp it in place."""
        for fname, expected in self.kv_descriptor.items():
            got = getattr(page, fname)
            if got is None:
                setattr(page, fname, expected)
            elif got != expected:
                raise ValueError(
                    f"KV page {fname} mismatch: tier expects {expected!r}, "
                    f"page carries {got!r}"
                )
        return page

    def _entry(self, page_hash: bytes) -> _PageEntry:
        entry = self._entries.get(page_hash)
        if entry is None:
            raise KeyError(f"unknown page {page_hash.hex()}")
        return entry

    @staticmethod
    def _estimate_snapshot_nbytes(snapshot: Any) -> int:
        if snapshot is None:
            return 0
        raw_nb = getattr(snapshot, "nbytes", None)
        if isinstance(raw_nb, (int, float)) and raw_nb >= 0:
            return int(raw_nb)
        try:
            from models.inkling2_small.serving.prefix_cache import estimate_payload_nbytes

            return max(0, int(estimate_payload_nbytes(snapshot)))
        except Exception:
            return 0

    def _clear_entry_snapshot_locked(self, entry: _PageEntry) -> int:
        old_bytes = self._snapshot_lru.pop(entry.page_hash, None)
        if old_bytes is not None:
            self._snapshot_bytes = max(0, self._snapshot_bytes - old_bytes)
        entry.snapshot = None
        return int(old_bytes or 0)

    def _set_entry_snapshot_locked(
        self,
        entry: _PageEntry,
        snapshot: Any,
        *,
        boundary_tokens: int | None = None,
    ) -> bool:
        if snapshot is None:
            return False
        snap_bytes = self._estimate_snapshot_nbytes(snapshot)
        if self.max_snapshot_bytes <= 0 or snap_bytes > self.max_snapshot_bytes:
            return False
        if entry.snapshot is not None:
            self._clear_entry_snapshot_locked(entry)
        while self._snapshot_lru and self._snapshot_bytes + snap_bytes > self.max_snapshot_bytes:
            victim_hash, victim_bytes = self._snapshot_lru.popitem(last=False)
            self._snapshot_bytes = max(0, self._snapshot_bytes - victim_bytes)
            victim_entry = self._entries.get(victim_hash)
            if victim_entry is not None:
                victim_entry.snapshot = None
        entry.snapshot = snapshot
        self._snapshot_lru[entry.page_hash] = snap_bytes
        self._snapshot_bytes += snap_bytes
        if boundary_tokens is not None and int(boundary_tokens) > 0:
            entry.boundary_tokens = int(boundary_tokens)
        elif entry.boundary_tokens <= 0:
            entry.boundary_tokens = int(getattr(snapshot, "boundary_tokens", 0) or 0)
        return True

    def normalize_page(self, page: KVPage) -> KVPage:
        """Use the same packed tensor layout for staging, host storage and CRCs."""
        if isinstance(page, KVPage):
            page = self._stamp_page_format(page)
        np_page = page if isinstance(page, KVPage) else KVPage(**page)
        np_page = np_page.as_numpy()
        out: dict[str, np.ndarray] = {}
        k_arr = self.host_pool._prepare_kv(np_page.k, "k", target_dtype=self.k_dtype)
        v_arr = self.host_pool._prepare_kv(np_page.v, "v", target_dtype=self.v_dtype)
        for fname, other in (("k_scales", k_arr), ("v_scales", v_arr)):
            sc = np.asarray(getattr(np_page, fname))
            if sc.ndim == other.ndim:
                if sc.shape[-2] * sc.shape[-1] == other.shape[-2]:  # compact (..., 8, 128) 1x tile -> (..., 1024)
                    sc = sc.reshape(*sc.shape[:-2], other.shape[-2])
                else:  # device 8x form (row 0 active) -> pack to 1x
                    sc = pack_kv_scales_1x(sc, verify=False)
            out[fname] = np.ascontiguousarray(sc)
        vm_arr: np.ndarray | None = None
        if np_page.v_means_rot is not None:
            vm_raw = np.asarray(np_page.v_means_rot)
            if vm_raw.ndim == k_arr.ndim and vm_raw.shape[-2] == 8:
                vm_raw = pack_kv_scales_1x(vm_raw, verify=False)
            vm_arr = np.ascontiguousarray(vm_raw)
        elif self.include_v_means_rot:
            raise ValueError("k8v4_for KVPage must carry v_means_rot")
        dk = dv = dks = dvs = None
        if (
            np_page.dspark_k is not None
            and np_page.dspark_v is not None
            and np_page.dspark_k_scales is not None
            and np_page.dspark_v_scales is not None
        ):
            dk = np.ascontiguousarray(np.asarray(np_page.dspark_k, dtype=np.int8))
            dv = np.ascontiguousarray(np.asarray(np_page.dspark_v, dtype=np.int8))
            dks_raw = np.asarray(np_page.dspark_k_scales)
            dvs_raw = np.asarray(np_page.dspark_v_scales)
            if dks_raw.ndim == dk.ndim:
                if dks_raw.shape[-2] * dks_raw.shape[-1] == dk.shape[-2]:
                    dks_raw = dks_raw.reshape(*dks_raw.shape[:-2], dk.shape[-2])
                else:
                    dks_raw = pack_kv_scales_1x(dks_raw, verify=False)
            if dvs_raw.ndim == dv.ndim:
                if dvs_raw.shape[-2] * dvs_raw.shape[-1] == dv.shape[-2]:
                    dvs_raw = dvs_raw.reshape(*dvs_raw.shape[:-2], dv.shape[-2])
                else:
                    dvs_raw = pack_kv_scales_1x(dvs_raw, verify=False)
            dks = np.ascontiguousarray(dks_raw)
            dvs = np.ascontiguousarray(dvs_raw)
        page = KVPage(
            k=k_arr,
            v=v_arr,
            k_scales=out["k_scales"],
            v_scales=out["v_scales"],
            dspark_k=dk,
            dspark_v=dv,
            dspark_k_scales=dks,
            dspark_v_scales=dvs,
            v_means_rot=vm_arr,
            kv_mode=np_page.kv_mode,
            fwht_rotated=np_page.fwht_rotated,
            int4_codec=np_page.int4_codec,
            scale_layout=np_page.scale_layout,
        )
        return self._stamp_page_format(page)

    def _empty_hbm_page(self, phys: int) -> KVPage:
        zeros_k = np.zeros(
            (
                self.num_chips,
                self.num_layers,
                self.num_kv_heads,
                self.page_size,
                self.head_dim if self.k_dtype == "int8" else self.head_dim // 2,
            ),
            dtype=np.int8 if self.k_dtype == "int8" else np.uint8,
        )
        zeros_v = np.zeros(
            (
                self.num_chips,
                self.num_layers,
                self.num_kv_heads,
                self.page_size,
                self.head_dim if self.v_dtype == "int8" else self.head_dim // 2,
            ),
            dtype=np.int8 if self.v_dtype == "int8" else np.uint8,
        )
        zeros_sc = np.zeros((self.num_chips, self.num_layers, self.num_kv_heads, self.page_size), dtype=BF16)
        zeros_vm = (
            np.zeros((self.num_chips, self.num_layers, self.num_kv_heads, self.head_dim), dtype=BF16)
            if self.include_v_means_rot
            else None
        )
        page = KVPage(
            k=zeros_k,
            v=zeros_v,
            k_scales=zeros_sc.copy(),
            v_scales=zeros_sc.copy(),
            v_means_rot=zeros_vm,
            **self.kv_descriptor,
        )
        self._hbm[phys] = page
        return page

    # --------------------------------------------------------------
    # HBM allocation / movement (callers hold self._lock)
    # --------------------------------------------------------------
    def _alloc_hbm_locked(self) -> int:
        if self._hbm_free:
            return self._hbm_free.pop()
        victim = None
        for e in self._entries.values():
            if e.phys_page is None or e.refcount != 0 or e.pinned:
                continue
            if victim is None or e.last_access < victim.last_access:
                victim = e
        if victim is None:
            raise RuntimeError("HBM tier exhausted: no free pages and no demoted-able page")
        self._demote_locked(victim)
        return self._hbm_free.pop()

    def _mirror_locked(self, entry: _PageEntry) -> bool:
        """Copy the HBM page into Tier-2 if not already there. Returns True if copied."""
        if entry.host_slot is not None:
            if entry.phys_page is not None and self._hbm.get(entry.phys_page) is not None:
                # Release duplicate host-side NumPy copy; keep placeholder key for HBM occupancy count.
                self._hbm[entry.phys_page] = None
            return False
        if entry.phys_page is None:
            raise RuntimeError("page has no HBM bytes to mirror")
        page = self._hbm.get(entry.phys_page)
        if page is None:
            raise RuntimeError("page has no HBM bytes to mirror")
        slot = self.host_pool.alloc_slot()
        try:
            self.host_pool.write_page(slot, page)
        except Exception:
            self.host_pool.free_slot(slot)
            raise
        entry.host_slot = slot
        # Release duplicate host-side NumPy copy now that host_pool owns the Tier-2 bytes.
        self._hbm[entry.phys_page] = None
        return True

    def _demote_locked(self, entry: _PageEntry) -> bool:
        if entry.phys_page is None:
            return False
        self._mirror_locked(entry)  # no-op if already mirrored -> O(1) demote
        phys = entry.phys_page
        self._hbm.pop(phys, None)
        self._hbm_free.append(phys)
        entry.phys_page = None
        if self._on_hbm_page_demoted is not None:
            try:
                self._on_hbm_page_demoted(int(phys))
            except Exception:
                pass
        return True

    def _evict_host_only_locked(self, entry: _PageEntry) -> int:
        """Evict a demoted page; return its unlinked snapshot charge."""
        if self._nvme_tier is not None:
            try:
                host_page = self.host_pool.read_page(entry.host_slot)
                nvme_snap = entry.snapshot
                if nvme_snap is not None and not isinstance(nvme_snap, BoundarySnapshot):
                    from models.inkling2_small.serving.compact_snapshot_and_autopin import (
                        decompress_boundary_snapshot,
                    )
                    nvme_snap = decompress_boundary_snapshot(nvme_snap)
                self._nvme_tier.put_page_async(
                    entry.page_hash,
                    host_page,
                    snapshot=nvme_snap,
                    boundary_tokens=entry.boundary_tokens,
                )
                self._nvme_spills += 1
            except Exception:
                pass
        self.host_pool.free_slot(entry.host_slot)
        entry.host_slot = None
        del self._entries[entry.page_hash]
        return self._clear_entry_snapshot_locked(entry)

    # --------------------------------------------------------------
    # page lifecycle
    # --------------------------------------------------------------
    def insert_page(
        self,
        page_hash: bytes,
        page: KVPage,
        *,
        snapshot: BoundarySnapshot | None = None,
        boundary_tokens: int = 0,
        refcount: int = 0,
        pinned: bool = False,
        last_access: float | None = None,
    ) -> int:
        """Insert a page into the HBM tier, demoting cold pages if needed. Returns phys page id."""
        self._check_hash(page_hash)
        norm = self.normalize_page(page)
        now = self._now() if last_access is None else float(last_access)
        with self._lock:
            existing = self._entries.get(page_hash)
            if existing is not None:
                existing.refcount += int(refcount)
                existing.pinned = existing.pinned or bool(pinned)
                existing.last_access = now
                if snapshot is not None:
                    self._set_entry_snapshot_locked(
                        existing, snapshot, boundary_tokens=int(boundary_tokens)
                    )
                if existing.phys_page is not None:
                    return existing.phys_page
                # host-resident page being re-inserted: pull slot back into HBM without duplicating host RAM
                phys = self._alloc_hbm_locked()
                self._hbm[phys] = None if existing.host_slot is not None else norm
                existing.phys_page = phys
                return phys
            phys = self._alloc_hbm_locked()
            self._hbm[phys] = norm
            new_entry = _PageEntry(
                page_hash=page_hash,
                phys_page=phys,
                refcount=int(refcount),
                pinned=bool(pinned),
                last_access=now,
                snapshot=None,
                boundary_tokens=int(boundary_tokens),
            )
            self._entries[page_hash] = new_entry
            if snapshot is not None:
                self._set_entry_snapshot_locked(
                    new_entry, snapshot, boundary_tokens=int(boundary_tokens)
                )
            return phys

    def touch_pages(self, page_hashes: Sequence[bytes]) -> int:
        """Refresh `last_access` on active pages under `self._lock` to prevent false hot-TTL demotion."""
        if not page_hashes:
            return 0
        now = self._now()
        touched = 0
        with self._lock:
            for h in page_hashes:
                entry = self._entries.get(h)
                if entry is not None:
                    entry.last_access = now
                    if h in self._snapshot_lru:
                        self._snapshot_lru.move_to_end(h, last=True)
                    touched += 1
        return touched

    def has_page(self, page_hash: bytes) -> bool:
        """Thread-safe residency check (HBM or host tier)."""
        with self._lock:
            e = self._entries.get(page_hash)
            return e is not None and (e.phys_page is not None or e.host_slot is not None)

    def get_entry_metadata(
        self, page_hash: bytes
    ) -> tuple[bool, bool, BoundarySnapshot | None, int]:
        """Thread-safe metadata lookup: `(has_host_slot, has_phys_page, snapshot, boundary_tokens)`."""
        with self._lock:
            e = self._entries.get(page_hash)
            if e is None:
                return (False, False, None, 0)
            return (
                e.host_slot is not None,
                e.phys_page is not None,
                e.snapshot,
                int(e.boundary_tokens),
            )

    def attach_snapshot(
        self,
        page_hash: bytes,
        snapshot: Any,
        *,
        boundary_tokens: int | None = None,
    ) -> bool:
        """Thread-safely attach a completed `BoundarySnapshot` to a tracked page if currently missing."""
        if snapshot is None:
            return False
        with self._lock:
            e = self._entries.get(page_hash)
            if e is None or e.snapshot is not None:
                return False
            return self._set_entry_snapshot_locked(e, snapshot, boundary_tokens=boundary_tokens)

    def record_nvme_promotion(self, count: int = 1) -> int:
        """Thread-safe increment of the Tier-3 NVMe promotion counter."""
        with self._lock:
            self._nvme_promotions += int(count)
            return self._nvme_promotions

    def refresh_resident_page(
        self, page_hash: bytes, *, snapshot: BoundarySnapshot | None,
        boundary_tokens: int, pinned: bool = False,
    ) -> bool:
        """Refresh metadata without fetching an already mirrored page from the device."""
        with self._lock:
            entry = self._entries.get(page_hash)
            if entry is None:
                return False
            entry.last_access = self._now()
            entry.pinned = entry.pinned or pinned
            if snapshot is not None and entry.snapshot is None:
                self._set_entry_snapshot_locked(
                    entry, snapshot, boundary_tokens=int(boundary_tokens)
                )
            elif page_hash in self._snapshot_lru:
                self._snapshot_lru.move_to_end(page_hash, last=True)
            return True

    def pin_page(self, page_hash: bytes) -> None:
        with self._lock:
            self._entry(page_hash).pinned = True

    def unpin_page(self, page_hash: bytes) -> None:
        with self._lock:
            self._entry(page_hash).pinned = False

    def release_page(self, page_hash: bytes, n: int = 1) -> None:
        with self._lock:
            e = self._entry(page_hash)
            e.refcount = max(0, e.refcount - int(n))

    def incref_page(self, page_hash: bytes, n: int = 1) -> None:
        with self._lock:
            self._entry(page_hash).refcount += int(n)

    def get_restore_page(
        self, page_hash: bytes, *, record_promotion: bool = True,
    ) -> tuple[KVPage, BoundarySnapshot | None] | None:
        """Return payload and matching snapshot from one residency lookup."""
        with self._lock:
            entry = self._entries.get(page_hash)
            if entry is not None:
                if page_hash in self._snapshot_lru:
                    self._snapshot_lru.move_to_end(page_hash, last=True)
                # The virtual HBM buffer can still be receiving streamed layers.
                if entry.host_slot is not None:
                    return self.host_pool.read_page(entry.host_slot), entry.snapshot
                if entry.phys_page is not None:
                    page = self._hbm.get(entry.phys_page)
                    if page is not None:
                        return page, entry.snapshot
        if self._nvme_tier is not None:
            got = self._nvme_tier.get_page(page_hash)
            if got is not None:
                page, snapshot, _ = got
                if record_promotion:
                    self.record_nvme_promotion()
                return self.normalize_page(page), snapshot
        return None

    def get_page(self, page_hash: bytes) -> KVPage | None:
        restored = self.get_restore_page(page_hash, record_promotion=False)
        return restored[0] if restored is not None else None

    def phys_page(self, page_hash: bytes) -> int | None:
        with self._lock:
            e = self._entries.get(page_hash)
            return e.phys_page if e is not None else None

    def host_slot(self, page_hash: bytes) -> int | None:
        with self._lock:
            e = self._entries.get(page_hash)
            return e.host_slot if e is not None else None

    # --------------------------------------------------------------
    # async write-through mirroring
    # --------------------------------------------------------------
    def mirror_page_async(self, page_hash: bytes) -> int:
        """Enqueue an HBM -> host mirror. Returns a sequence id; wait with :meth:`flush_d2h`."""
        self._check_hash(page_hash)
        with self._cond:
            if self._closed:
                raise RuntimeError("mirror worker is closed")
            entry = self._entries.get(page_hash)
            if entry is None:
                raise KeyError(f"unknown page {page_hash.hex()}")
            if entry.host_slot is not None:
                return -1  # already mirrored; nothing to wait on
            self._mirror_submitted += 1
            self._queue.append((self._mirror_submitted, page_hash))
            self._cond.notify_all()
            return self._mirror_submitted

    def flush_d2h(self, timeout: float | None = None) -> int:
        """Wait until all submitted mirrors complete. Returns count completed."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            target = self._mirror_submitted
            while self._mirror_completed < target:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                if remaining is not None and remaining == 0.0:
                    raise TimeoutError("timed out waiting for async D2H mirror copies")
                self._cond.wait(timeout=remaining)
            done = self._mirror_completed
            self._mirror_completed = 0
            self._mirror_submitted = 0
            return done

    def _mirror_worker(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue and self._closed:
                    return
                _seq, page_hash = self._queue.pop(0)
            try:
                with self._lock:
                    entry = self._entries.get(page_hash)
                    if entry is not None and entry.phys_page is not None:
                        self._mirror_locked(entry)
            except Exception as exc:
                print(
                    f"[tiered_kv] background mirror failed for {page_hash.hex()[:16]}: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
            finally:
                with self._cond:
                    self._mirror_completed += 1
                    self._cond.notify_all()

    def demote_to_host(self, page_hash: bytes) -> bool:
        """Move a page HBM -> host (O(1) if already mirrored). Refuses pinned/referenced pages."""
        with self._lock:
            entry = self._entry(page_hash)
            if entry.pinned or entry.refcount != 0:
                raise RuntimeError("cannot demote a pinned or referenced page")
            return self._demote_locked(entry)

    # --------------------------------------------------------------
    # tier movement
    # --------------------------------------------------------------
    def promote_pages_to_hbm(self, page_hashes: Sequence[bytes]) -> dict[bytes, int]:
        """Ensure pages live in HBM, allocating (and demoting cold pages) as needed.

        Returns ``{page_hash: phys_page}``. Bit-exact with the Tier-2 copy.
        """
        out: dict[bytes, int] = {}
        with self._lock:
            for h in page_hashes:
                self._check_hash(h)
                entry = self._entries.get(h)
                if entry is None and self._nvme_tier is not None:
                    got = self._nvme_tier.get_page(h)
                    if got is not None:
                        nvme_page, nvme_snap, nvme_bt = got
                        phys = self.insert_page(
                            h, nvme_page, snapshot=nvme_snap, boundary_tokens=nvme_bt
                        )
                        self._nvme_promotions += 1
                        out[h] = phys
                        continue
                entry = self._entry(h)
                entry.last_access = self._now()
                if entry.phys_page is not None:
                    out[h] = entry.phys_page
                    continue
                if entry.host_slot is None:
                    raise RuntimeError(f"page {h.hex()} has neither HBM nor host copy")
                phys = self._alloc_hbm_locked()
                # Host pool already holds the bytes; keep None placeholder to avoid 2x host RAM.
                self._hbm[phys] = None
                entry.phys_page = phys
                out[h] = phys
        return out

    def stream_pages_layerwise_to_hbm(
        self,
        page_hashes: Sequence[bytes],
        *,
        layer_ids: Sequence[int] | None = None,
    ) -> LayerStreamHandle:
        """Restore host-resident pages layer by layer, signalling one event per layer.

        Layer order follows ``layer_ids`` (default: the 8 global layers in execution order;
        Global layer 0 = model layer 5 first). Consumers can start layer 5 as soon as
        ``events[0]`` fires while the rest of the page is still DMA'ing in.
        """
        ids = tuple(int(x) for x in (layer_ids if layer_ids is not None else self.global_layer_ids))
        gidx = [self.global_layer_ids.index(l) for l in ids]
        with self._lock:
            allocs: list[_PageEntry] = []
            for h in page_hashes:
                self._check_hash(h)
                entry = self._entry(h)
                if entry.host_slot is None:
                    raise RuntimeError(f"page {h.hex()} is not host-resident")
                if entry.phys_page is None:
                    phys = self._alloc_hbm_locked()
                    self._empty_hbm_page(phys)
                    entry.phys_page = phys
                elif self._hbm.get(entry.phys_page) is None:
                    self._empty_hbm_page(entry.phys_page)
                entry.last_access = self._now()
                allocs.append(entry)
            events = [threading.Event() for _ in ids]
            phys_map = {e.page_hash: e.phys_page for e in allocs}

        def _work():
            for slot, g in enumerate(gidx):
                try:
                    for entry in allocs:
                        with self._lock:
                            phys = entry.phys_page
                            if phys is None or entry.host_slot is None:
                                continue
                            target = self._hbm.get(phys)
                            if target is None:
                                continue
                            src = self.host_pool.read_layer(entry.host_slot, g)
                            # (chips, heads, page, dim) — one layer slice
                            target.k[:, g] = np.asarray(src.k)
                            target.v[:, g] = np.asarray(src.v)
                            target.k_scales[:, g] = np.asarray(src.k_scales)
                            target.v_scales[:, g] = np.asarray(src.v_scales)
                            if src.v_means_rot is not None and target.v_means_rot is not None:
                                target.v_means_rot[:, g] = np.asarray(src.v_means_rot)
                except Exception as exc:
                    print(
                        f"[tiered_kv] layerwise stream failed at layer {g}: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                finally:
                    events[slot].set()

        thread = threading.Thread(target=_work, name="tiered-kv-layer-stream", daemon=True)
        thread.start()
        return LayerStreamHandle(events=events, layer_ids=ids, page_hashes=list(page_hashes),
                                  phys_pages=phys_map, thread=thread)

    # --------------------------------------------------------------
    # dual TTL sweep
    # --------------------------------------------------------------
    def sweep_ttls(self, now: float | None = None) -> dict[str, int]:
        """Apply the dual TTL policy.

        Tier-1: unpinned, unreferenced HBM pages idle >= ``ttl_hot_s`` are demoted to Tier-2.
        Tier-2: unpinned, unreferenced host pages (and their BoundarySnapshots) idle >=
        ``ttl_warm_s`` are evicted, freeing host slots. Returns counters.
        """
        now = self._now() if now is None else float(now)
        demoted = evicted = 0
        with self._lock:
            for entry in list(self._entries.values()):
                if entry.refcount != 0 or entry.pinned:
                    continue
                age = now - entry.last_access
                if entry.phys_page is not None and age >= self.ttl_hot_s:
                    self._demote_locked(entry)
                    demoted += 1
                if entry.phys_page is None and entry.host_slot is not None and age >= self.ttl_warm_s:
                    self._evict_host_only_locked(entry)
                    evicted += 1
        nvme_evicted = 0
        if self._nvme_tier is not None:
            try:
                nvme_evicted = len(self._nvme_tier.sweep_ttl(now=now))
            except Exception:
                nvme_evicted = 0
        return {"demoted": demoted, "evicted": evicted, "nvme_evicted": nvme_evicted}

    def evict_host_bytes(
        self,
        target_bytes: int,
        *,
        include_snapshots: bool = True,
        min_page_bytes: int = 0,
    ) -> dict[str, int]:
        """Reduce tier charges by `target_bytes`; only page buffers count toward `min_page_bytes`.

        A virtual HBM page can depend on its host slot for restore. Keep it charged until
        demotion. `bytes_freed` counts KV slots released by this tier, not process RSS;
        snapshots can have independent prefix/parking owners, so report their charges separately.
        """
        goal = max(0, int(target_bytes))
        page_floor = min(goal, max(0, int(min_page_bytes)))
        page_bytes = snapshot_bytes = pages_evicted = snapshots_evicted = 0
        with self._lock:
            while include_snapshots and self._snapshot_lru and snapshot_bytes < goal:
                victim_hash = next(iter(self._snapshot_lru))
                snapshot_bytes += self._clear_entry_snapshot_locked(self._entries[victim_hash])
                snapshots_evicted += 1
            if page_floor or snapshot_bytes < goal:
                candidates = sorted(
                    (e for e in self._entries.values()
                     if e.phys_page is None and e.host_slot is not None and not e.refcount and not e.pinned),
                    key=lambda e: e.last_access,
                )
                for entry in candidates:
                    if page_bytes >= page_floor and page_bytes + snapshot_bytes >= goal:
                        break
                    charge = self._evict_host_only_locked(entry)
                    snapshot_bytes += charge
                    snapshots_evicted += int(charge > 0)
                    pages_evicted += 1
                    page_bytes += self.host_pool.bytes_per_page
        return {
            "bytes_freed": page_bytes,
            "snapshot_bytes_unlinked": snapshot_bytes,
            "pages_evicted": pages_evicted,
            "snapshots_evicted": snapshots_evicted,
        }

    # --------------------------------------------------------------
    # session swap-out / swap-in
    # --------------------------------------------------------------
    def swap_out_session(
        self,
        session_id: str,
        page_hashes: Sequence[bytes],
        *,
        snapshot: BoundarySnapshot | None = None,
        boundary_tokens: int = 0,
        token_count: int = 0,
    ) -> SessionSwapRecord:
        """Move a session's private pages to Tier-2, freeing HBM pages. Zero drop."""
        if not session_id:
            raise ValueError("session_id must be non-empty")
        record = SessionSwapRecord(
            session_id=session_id,
            page_hashes=list(page_hashes),
            snapshot=snapshot,
            boundary_tokens=int(boundary_tokens),
            token_count=int(token_count),
        )
        with self._lock:
            for h in record.page_hashes:
                self._check_hash(h)
            for h in record.page_hashes:
                self._mirror_locked(self._entry(h))  # ensure Tier-2 copy exists
            for h in record.page_hashes:
                entry = self._entry(h)
                entry.refcount += 1  # paused session holds Tier-2 until it resumes
                phys = entry.phys_page
                if phys is not None:
                    # free the HBM page without changing refcount pinning semantics
                    self._hbm.pop(phys, None)
                    self._hbm_free.append(phys)
                    entry.phys_page = None
                    record.phys_pages[h] = phys
            self._swaps[session_id] = record
        return record

    def complete_swap(self, record: SessionSwapRecord) -> None:
        """Release the paused session's Tier-2 pins after successful materialization."""
        with self._lock:
            if self._swaps.get(record.session_id) is not record:
                return
            for h in record.page_hashes:
                entry = self._entry(h)
                entry.refcount = max(0, entry.refcount - 1)
                entry.last_access = self._now()
            del self._swaps[record.session_id]

    def swap_in_session(self, session_id: str | SessionSwapRecord) -> SessionSwapRecord:
        """Restore a swapped-out session into freshly allocated HBM pages (bit-identical)."""
        record = session_id if isinstance(session_id, SessionSwapRecord) else self._swaps.get(session_id)
        if record is None:
            raise KeyError(f"no swapped session {session_id!r}")
        with self._lock:
            phys_map: dict[bytes, int] = {}
            for h in record.page_hashes:
                entry = self._entry(h)
                if entry.phys_page is not None:
                    entry.last_access = self._now()
                    phys_map[h] = entry.phys_page
                    continue
                if entry.host_slot is None:
                    raise RuntimeError(f"page {h.hex()} has neither HBM nor host copy")
                phys = self._alloc_hbm_locked()
                # Host pool already holds the Tier-2 bytes; keep None placeholder to avoid 2x host RAM.
                self._hbm[phys] = None
                entry.phys_page = phys
                entry.last_access = self._now()
                phys_map[h] = phys
            record.phys_pages = phys_map
            self.complete_swap(record)
        return record

    # --------------------------------------------------------------
    # stats & shutdown
    # --------------------------------------------------------------
    def clear(self) -> int:
        """Drop idle mirrored pages without spilling them back into the next cell."""
        with self._lock:
            self.flush_d2h()
            if self._swaps or any(entry.refcount for entry in self._entries.values()):
                raise RuntimeError("Cannot clear tiered KV with active or swapped sessions")
            cleared = set(self._entries)
            disk = self._nvme_tier
            if disk is not None:
                disk.flush()
                # Disk-only pages may predate this process. Use the tier's index
                # and deletion path, never a directory sweep of unrelated files.
                with disk._lock:
                    disk_keys = tuple(disk._index)
                for key in disk_keys:
                    if disk.delete_page(key):
                        cleared.add(key)
                disk.persist_index()
            for entry in self._entries.values():
                if entry.host_slot is not None:
                    self.host_pool.free_slot(entry.host_slot)
            self._entries.clear()
            self._snapshot_lru.clear()
            self._snapshot_bytes = 0
            self._hbm_free.extend(self._hbm)
            self._hbm.clear()
            return len(cleared)

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            mirrored = sum(1 for e in self._entries.values() if e.host_slot is not None)
            hbm_resident = sum(1 for e in self._entries.values() if e.phys_page is not None)
            host_only = sum(1 for e in self._entries.values() if e.phys_page is None and e.host_slot is not None)
            return {
                "entries": len(self._entries),
                "mirrored": mirrored,
                "hbm_resident": hbm_resident,
                "host_only": host_only,
                "hbm_pages_used": len(self._hbm),
                "hbm_pages_free": len(self._hbm_free),
                "hbm_pages_total": self.max_hbm_pages,
                "host_slots_used": self.host_pool.bytes_used // self.host_pool.bytes_per_page,
                "host_slots_free": self.host_pool.num_free,
                "host_bytes_used": self.host_pool.bytes_used,
                "snapshot_count": len(self._snapshot_lru),
                "snapshot_bytes": self._snapshot_bytes,
                "max_snapshot_bytes": self.max_snapshot_bytes,
                "swaps_outstanding": len(self._swaps),
                "nvme_spills": self._nvme_spills,
                "nvme_promotions": self._nvme_promotions,
            }

    def start_auto_sweep(self, interval_s: float = 15.0) -> None:
        """Start background periodic TTL sweeper (`HBM -> Host DDR5` after `ttl_hot_s`)."""
        iv = max(0.05, float(interval_s))
        if self._sweep_thread is not None and self._sweep_thread.is_alive():
            return
        self._sweep_stop_ev.clear()

        def _sweep_loop() -> None:
            while not self._sweep_stop_ev.wait(iv):
                if self._closed:
                    break
                try:
                    self.sweep_ttls()
                except Exception:
                    pass

        self._sweep_thread = threading.Thread(
            target=_sweep_loop, name="tiered-kv-ttl-sweeper", daemon=True
        )
        self._sweep_thread.start()

    def stop_auto_sweep(self) -> None:
        self._sweep_stop_ev.set()
        if self._sweep_thread is not None and self._sweep_thread.is_alive():
            self._sweep_thread.join(timeout=2.0)
        self._sweep_thread = None

    def close(self) -> None:
        self.stop_auto_sweep()
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._worker.join(timeout=5.0)
        if self._owns_nvme_tier and self._nvme_tier is not None:
            try:
                self._nvme_tier.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
