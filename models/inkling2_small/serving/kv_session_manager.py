"""291K Claude Code Radix Prefix-Cache Pool + Host-RAM Cold Session Swapper for TPU v5p-8.

Dependency-light Python + NumPy/JAX KV memory manager for Inkling 2 Small on 4-chip TPU v5p
(TP=4: 12 Q / 2 KV heads per chip, 8 Global layers + 40 Local SWA-1024 layers, `page_size=128`,
`head_dim=128`, `SCONV_KERNEL_SIZE=4`):

  1. `PagedKVPool`:
     - Manages physical HBM3 page pools for BOTH:
         * **8 Global layers**: symmetric INT8 (`k_i8/v_i8` + `k_scales/v_scales`, 66 KiB/page/layer/chip)
           OR packed INT4 far pages (`k_i4/v_i4` + `k_scales/v_scales`, 34 KiB/page/layer/chip).
         * **40 Local SWA layers**: O(1) ring buffer of `SWA_RING_PAGES = 9` physical pages per
           session (1,152 tokens = 23.20 MiB/chip across all 40 layers, constant even at 291K+!).
     - Tracks exact HBM3 bytes/utilization, free/used pages, and active/paused/swapped counts.

  2. `RadixPrefixCache`:
     - Content-addressed 128-token prefix block deduplication via chained BLAKE2b digests
       `(parent_hash, tokens_128)` so concurrent Claude Code sessions and subagents on the
       same repo share a single physical copy of system prompt + tools + `CLAUDE.md` + files.
     - Reference-counted physical pages (`refcount`), leaf-to-root LRU eviction of zero-refcount
       cached prefix pages under HBM3 pressure, and lazy Copy-on-Write (CoW) fork on partial
       trailing pages.
     - `build_shared_prefix_batch(session_ids)` detects the longest common shared prefix across
       a decode batch and emits `(prefix_len, prefix_block_table, suffix_block_tables, seq_lens,
       swa_block_tables)` ready to pass straight into `shared_prefix_paged_decode_int8_pallas`!

  3. `HostRAMSessionSwapper` & `KVSessionManager`:
     - Keeps paused Claude Code sessions (waiting on user input or bash tool calls) in CPU host
       RAM holding ONLY the session's **unshared private global pages** + 9 SWA ring pages +
       48-layer short-conv states — shared repo prefix pages remain deduplicated in HBM3 (and
       are backed up at most ONCE into a deduplicated `host_prefix_store` if HBM3 pressure
       ever evicts them, guaranteeing **zero data loss**).
     - `swap_out(session_id)`: copies private global pages + SWA ring + conv states to host RAM,
       decrements shared prefix refcounts, frees ALL private HBM3 pages immediately, and marks
       the session `SWAPPED_OUT`.
     - `swap_in(session_id)` / `ensure_resident(session_id)`: allocates fresh HBM3 pages
       (auto-evicting zero-refcount prefix pages and LRU `PAUSED` sessions to host RAM if
       needed), restores every page and conv state bit-identically (`max_abs = 0.0`), remaps
       block tables transparently, and returns measured transfer bytes & estimated TPU `v5p-8`
       PCIe swap latency (`@ 25 GB/s/chip`).
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.ref.kv_int8_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
    INT8_QUANT_MAX,
)
from models.inkling2_small.ref.rel_paged_attention import NUM_NEAR_PAGES, PAGE_SIZE
from models.inkling2_small.spec import (
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_LAYER_IDS,
    NUM_LAYERS,
    SCONV_KERNEL_SIZE,
    V5P_NUM_CHIPS,
    plan_v5p4_memory,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SWA_RING_PAGES = NUM_NEAR_PAGES          # 9 pages = 1,152 tokens -> O(1) SWA memory even at 291K+
SCONV_TAPS = SCONV_KERNEL_SIZE - 1       # 3 taps per short-conv state
ROOT_PREFIX_HASH = b"\x00" * 16          # 128-bit BLAKE2b root sentinel
DEFAULT_PCIE_GB_S_PER_CHIP = 25.0        # Cloud TPU v5p host <-> HBM3 PCIe bandwidth/chip

# INT4 packed per-token KV bytes (K+V, 1 KV head, D=128):
# 2 * (128 // 2 bytes packed nibbles + 4 B FP32 scale) = 136 B vs 264 B INT8 vs 512 B BF16
INT4_QUANT_MAX = 7.0
INT4_KV_BYTES_PER_HEAD_TOKEN = 2 * (HEAD_DIM // 2 + 4)

_BF16_DTYPE = np.dtype(jnp.bfloat16)


class OutOfKVMemoryError(RuntimeError):
    """Raised when HBM3 KV page pool cannot satisfy an allocation even after LRU eviction."""


class SessionStatus(str, Enum):
    """Lifecycle state of a managed Claude Code KV session."""

    ACTIVE = "active"
    PAUSED = "paused"
    SWAPPED_OUT = "swapped_out"
    CLOSED = "closed"


# ---------------------------------------------------------------------------
# NumPy symmetric INT8 / INT4 KV quantization helpers (matching ref/kv_int8_attention.py)
# ---------------------------------------------------------------------------
def quantize_kv_int8_np(
    k: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric per-token INT8 quantization along last axis matching `ref/kv_int8_attention.py`."""

    def _q(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xf = np.asarray(x, dtype=np.float32)
        absmax = np.max(np.abs(xf), axis=-1)
        raw_scale = absmax / np.float32(INT8_QUANT_MAX)
        scale = np.where(raw_scale > np.float32(0.0), raw_scale, np.float32(1.0)).astype(np.float32)
        q = np.clip(
            np.rint(xf / scale[..., None]),
            -INT8_QUANT_MAX,
            INT8_QUANT_MAX,
        ).astype(np.int8)
        return q, scale

    k_i8, k_sc = _q(k)
    v_i8, v_sc = _q(v)
    return k_i8, k_sc, v_i8, v_sc


def dequantize_kv_int8_np(
    k_i8: np.ndarray,
    k_scales: np.ndarray,
    v_i8: np.ndarray,
    v_scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize symmetric INT8 K/V arrays back to FP32."""
    k_f32 = k_i8.astype(np.float32) * k_scales.astype(np.float32)[..., None]
    v_f32 = v_i8.astype(np.float32) * v_scales.astype(np.float32)[..., None]
    return k_f32, v_f32


def quantize_kv_int4_np(
    k: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric per-token signed INT4 quantization packed 2 values per uint8 along last axis."""

    def _q4(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xf = np.asarray(x, dtype=np.float32)
        if xf.shape[-1] % 2 != 0:
            raise ValueError(f"Last dimension must be even for INT4 packing, got {xf.shape[-1]}")
        absmax = np.max(np.abs(xf), axis=-1)
        raw_scale = absmax / np.float32(INT4_QUANT_MAX)
        scale = np.where(raw_scale > np.float32(0.0), raw_scale, np.float32(1.0)).astype(np.float32)
        q_signed = np.clip(
            np.rint(xf / scale[..., None]),
            -INT4_QUANT_MAX,
            INT4_QUANT_MAX,
        ).astype(np.int8)
        # Offset-binary nibble encoding in [0..15] with bias +8 (zero -> 8)
        q_u4 = (q_signed + np.int8(8)).astype(np.uint8)
        lo = q_u4[..., 0::2] & np.uint8(0x0F)
        hi = q_u4[..., 1::2] & np.uint8(0x0F)
        packed = (lo | (hi << np.uint8(4))).astype(np.uint8)
        return packed, scale

    k_i4, k_sc = _q4(k)
    v_i4, v_sc = _q4(v)
    return k_i4, k_sc, v_i4, v_sc


def dequantize_kv_int4_np(
    k_i4: np.ndarray,
    k_scales: np.ndarray,
    v_i4: np.ndarray,
    v_scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unpack and dequantize symmetric packed INT4 K/V arrays back to FP32."""

    def _dq4(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
        lo = (packed & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        hi = ((packed >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        out = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.float32)
        out[..., 0::2] = lo.astype(np.float32)
        out[..., 1::2] = hi.astype(np.float32)
        return out * scales.astype(np.float32)[..., None]

    return _dq4(k_i4, k_scales), _dq4(v_i4, v_scales)


# ---------------------------------------------------------------------------
# Content-addressed 128-token prefix block hashing
# ---------------------------------------------------------------------------
def hash_token_block(
    parent_hash: bytes,
    tokens_128: Sequence[int] | np.ndarray,
    *,
    page_size: int = PAGE_SIZE,
) -> bytes:
    """Compute chained 128-bit BLAKE2b digest for one full `page_size`-token block."""
    arr = np.asarray(tokens_128, dtype=np.int32)
    if arr.shape != (page_size,):
        raise ValueError(f"Expected 1D block of {page_size} tokens, got shape {arr.shape}")
    return hashlib.blake2b(parent_hash + arr.tobytes(), digest_size=16).digest()


def hash_full_blocks(
    token_ids: Sequence[int] | np.ndarray,
    *,
    page_size: int = PAGE_SIZE,
    parent_hash: bytes = ROOT_PREFIX_HASH,
) -> list[bytes]:
    """Compute chained BLAKE2b block hashes for all complete `page_size`-token blocks."""
    arr = np.asarray(token_ids, dtype=np.int32)
    n_full = arr.shape[0] // page_size
    hashes: list[bytes] = []
    cur = parent_hash
    for i in range(n_full):
        blk = arr[i * page_size : (i + 1) * page_size]
        cur = hashlib.blake2b(cur + blk.tobytes(), digest_size=16).digest()
        hashes.append(cur)
    return hashes


# ---------------------------------------------------------------------------
# Snapshots, conv state, batch descriptors, metrics & reports
# ---------------------------------------------------------------------------
@dataclass
class ConvStateBundle:
    """Per-session Inkling 2 Small short-conv state across all layers on one TPU chip."""

    conv_state_k: np.ndarray      # (L, W-1, H_kv, head_dim) bf16
    conv_state_v: np.ndarray      # (L, W-1, H_kv, head_dim) bf16
    attn_sconv_state: np.ndarray  # (L, W-1, hidden_size) bf16
    mlp_sconv_state: np.ndarray   # (L, W-1, hidden_size) bf16

    @classmethod
    def zeros(
        cls,
        num_layers: int = NUM_LAYERS,
        h_kv: int = KV_HEADS_PER_CHIP,
        head_dim: int = HEAD_DIM,
        hidden_size: int = HIDDEN_SIZE,
    ) -> ConvStateBundle:
        return cls(
            conv_state_k=np.zeros((num_layers, SCONV_TAPS, h_kv, head_dim), dtype=_BF16_DTYPE),
            conv_state_v=np.zeros((num_layers, SCONV_TAPS, h_kv, head_dim), dtype=_BF16_DTYPE),
            attn_sconv_state=np.zeros((num_layers, SCONV_TAPS, hidden_size), dtype=_BF16_DTYPE),
            mlp_sconv_state=np.zeros((num_layers, SCONV_TAPS, hidden_size), dtype=_BF16_DTYPE),
        )

    @property
    def nbytes(self) -> int:
        return int(
            self.conv_state_k.nbytes
            + self.conv_state_v.nbytes
            + self.attn_sconv_state.nbytes
            + self.mlp_sconv_state.nbytes
        )

    def copy(self) -> ConvStateBundle:
        return ConvStateBundle(
            conv_state_k=self.conv_state_k.copy(),
            conv_state_v=self.conv_state_v.copy(),
            attn_sconv_state=self.attn_sconv_state.copy(),
            mlp_sconv_state=self.mlp_sconv_state.copy(),
        )

    def bit_equal(self, other: ConvStateBundle) -> bool:
        return (
            np.array_equal(self.conv_state_k.view(np.uint16), other.conv_state_k.view(np.uint16))
            and np.array_equal(self.conv_state_v.view(np.uint16), other.conv_state_v.view(np.uint16))
            and np.array_equal(
                self.attn_sconv_state.view(np.uint16), other.attn_sconv_state.view(np.uint16)
            )
            and np.array_equal(
                self.mlp_sconv_state.view(np.uint16), other.mlp_sconv_state.view(np.uint16)
            )
        )


@dataclass
class GlobalPageSnapshot:
    """Contiguous host-RAM snapshot of one physical global KV page across all global layers."""

    k_data: np.ndarray | None     # (L_glob, H_kv, page_size, d_packed) int8 or uint8
    k_scales: np.ndarray | None   # (L_glob, H_kv, page_size) float32
    v_data: np.ndarray | None     # (L_glob, H_kv, page_size, d_packed) int8 or uint8
    v_scales: np.ndarray | None   # (L_glob, H_kv, page_size) float32
    logical_bytes: int            # Exact HBM3/host bytes (valid even when allocate_storage=False)

    @property
    def nbytes(self) -> int:
        if self.k_data is None:
            return self.logical_bytes
        return int(
            self.k_data.nbytes
            + self.k_scales.nbytes
            + self.v_data.nbytes
            + self.v_scales.nbytes
        )


@dataclass
class LocalRingSnapshot:
    """Contiguous host-RAM snapshot of a session's 9-page SWA ring across all local layers."""

    k_data: np.ndarray | None     # (L_loc, ring_pages, H_kv, page_size, head_dim) int8
    k_scales: np.ndarray | None   # (L_loc, ring_pages, H_kv, page_size) float32
    v_data: np.ndarray | None     # (L_loc, ring_pages, H_kv, page_size, head_dim) int8
    v_scales: np.ndarray | None   # (L_loc, ring_pages, H_kv, page_size) float32
    logical_bytes: int

    @property
    def nbytes(self) -> int:
        if self.k_data is None:
            return self.logical_bytes
        return int(
            self.k_data.nbytes
            + self.k_scales.nbytes
            + self.v_data.nbytes
            + self.v_scales.nbytes
        )


@dataclass(frozen=True)
class SwapMetrics:
    """Measured transfer bytes and estimated TPU v5p-8 PCIe latency for one swap operation."""

    session_id: str
    direction: Literal["swap_out", "swap_in"]
    private_global_pages: int
    shared_prefix_pages_reused: int
    shared_prefix_pages_restored: int
    swa_ring_pages: int
    global_kv_bytes: int
    swa_kv_bytes: int
    conv_state_bytes: int
    total_transfer_bytes: int
    estimated_pcie_ms: float
    wall_ms: float
    evicted_sessions: tuple[str, ...] = ()

    def summary(self) -> str:
        return (
            f"[{self.direction} {self.session_id}] "
            f"transfer={self.total_transfer_bytes / 1e6:.2f} MB/chip "
            f"(priv_glob={self.private_global_pages}p, prefix_reused={self.shared_prefix_pages_reused}p, "
            f"prefix_restored={self.shared_prefix_pages_restored}p, swa={self.swa_ring_pages}p, "
            f"conv={self.conv_state_bytes / 1e6:.2f} MB) | "
            f"est_pcie={self.estimated_pcie_ms:.2f} ms @ 25 GB/s | wall={self.wall_ms:.2f} ms"
        )


@dataclass(frozen=True)
class SharedPrefixBatch:
    """Batch metadata ready to pass straight into `shared_prefix_paged_decode_int8_pallas`."""

    session_ids: tuple[str, ...]
    prefix_len: int
    prefix_block_table: jax.Array    # (max_prefix_pages,) int32
    suffix_block_tables: jax.Array   # (B, max_suffix_pages) int32
    seq_lens: jax.Array              # (B,) int32
    swa_block_tables: jax.Array      # (B, SWA_RING_PAGES) int32
    prefix_pages_shared: int
    total_suffix_pages: int
    dedup_ratio: float


@dataclass(frozen=True)
class PoolStats:
    """Exact HBM3 & Host RAM accounting snapshot for `KVSessionManager`."""

    global_pages_total: int
    global_pages_used: int
    global_pages_free: int
    global_pages_cached_evictable: int
    local_pages_total: int
    local_pages_used: int
    local_pages_free: int
    hbm_used_bytes_per_chip: int
    hbm_capacity_bytes_per_chip: int
    hbm_utilization: float
    host_ram_used_bytes_per_chip: int
    active_sessions: int
    paused_sessions: int
    swapped_sessions: int
    total_logical_global_pages: int
    physical_global_dedup_ratio: float


# ---------------------------------------------------------------------------
# 1. PagedKVPool — Global (INT8 / INT4) + Local SWA Ring (INT8) HBM3 Page Pool
# ---------------------------------------------------------------------------
class PagedKVPool:
    """Physical page pool for Inkling 2 Small's 8 Global + 40 Local SWA layers on 1 TPU v5p chip.

    One global physical page ID addresses the same page slot across all `num_global_layers`
    in lockstep (matching a single `prefix_block_table` / `suffix_block_tables` across layers).
    One local physical page ID addresses the same ring slot across all `num_local_layers`
    in lockstep (9 SWA pages per resident session -> O(1) memory regardless of context length).
    """

    def __init__(
        self,
        num_global_pages: int,
        num_local_pages: int,
        *,
        num_global_layers: int = len(GLOBAL_LAYER_IDS),
        num_local_layers: int = len(LOCAL_LAYER_IDS),
        h_kv: int = KV_HEADS_PER_CHIP,
        page_size: int = PAGE_SIZE,
        head_dim: int = HEAD_DIM,
        global_kv_dtype: Literal["int8", "int4"] = "int8",
        allocate_storage: bool = True,
    ) -> None:
        if num_global_pages < 0 or num_local_pages < 0:
            raise ValueError("Page capacities must be non-negative.")
        if global_kv_dtype not in ("int8", "int4"):
            raise ValueError(f"Unsupported global_kv_dtype={global_kv_dtype!r}; use 'int8' or 'int4'.")
        if global_kv_dtype == "int4" and head_dim % 2 != 0:
            raise ValueError(f"head_dim={head_dim} must be even for int4 packing.")

        self.num_global_pages = int(num_global_pages)
        self.num_local_pages = int(num_local_pages)
        self.num_global_layers = int(num_global_layers)
        self.num_local_layers = int(num_local_layers)
        self.h_kv = int(h_kv)
        self.page_size = int(page_size)
        self.head_dim = int(head_dim)
        self.global_kv_dtype = global_kv_dtype
        self.allocate_storage = bool(allocate_storage)

        self.global_packed_dim = head_dim if global_kv_dtype == "int8" else (head_dim // 2)
        self.global_data_np_dtype = np.int8 if global_kv_dtype == "int8" else np.uint8

        # Exact HBM3 bytes per physical page slot (across all global / all local layers on 1 chip)
        self.bytes_per_global_layer_page = 2 * (
            self.h_kv * self.page_size * self.global_packed_dim * 1
            + self.h_kv * self.page_size * 4
        )
        self.bytes_per_global_page = self.num_global_layers * self.bytes_per_global_layer_page

        self.bytes_per_local_layer_page = 2 * (
            self.h_kv * self.page_size * self.head_dim * 1
            + self.h_kv * self.page_size * 4
        )
        self.bytes_per_local_page = self.num_local_layers * self.bytes_per_local_layer_page

        # Free page LIFO stacks + allocated sets (catch double-free or invalid IDs immediately)
        self._free_global: list[int] = list(range(self.num_global_pages - 1, -1, -1))
        self._allocated_global: set[int] = set()
        self._free_local: list[int] = list(range(self.num_local_pages - 1, -1, -1))
        self._allocated_local: set[int] = set()

        # Live session status counters (maintained by KVSessionManager)
        self.active_sessions: int = 0
        self.paused_sessions: int = 0
        self.swapped_sessions: int = 0

        # Allocate actual backing tensors when allocate_storage=True
        if self.allocate_storage:
            self.global_k_cache: np.ndarray | None = np.zeros(
                (self.num_global_layers, self.num_global_pages, self.h_kv, self.page_size, self.global_packed_dim),
                dtype=self.global_data_np_dtype,
            )
            self.global_v_cache: np.ndarray | None = np.zeros(
                (self.num_global_layers, self.num_global_pages, self.h_kv, self.page_size, self.global_packed_dim),
                dtype=self.global_data_np_dtype,
            )
            self.global_k_scales: np.ndarray | None = np.ones(
                (self.num_global_layers, self.num_global_pages, self.h_kv, self.page_size),
                dtype=np.float32,
            )
            self.global_v_scales: np.ndarray | None = np.ones(
                (self.num_global_layers, self.num_global_pages, self.h_kv, self.page_size),
                dtype=np.float32,
            )

            self.local_k_cache: np.ndarray | None = np.zeros(
                (self.num_local_layers, self.num_local_pages, self.h_kv, self.page_size, self.head_dim),
                dtype=np.int8,
            )
            self.local_v_cache: np.ndarray | None = np.zeros(
                (self.num_local_layers, self.num_local_pages, self.h_kv, self.page_size, self.head_dim),
                dtype=np.int8,
            )
            self.local_k_scales: np.ndarray | None = np.ones(
                (self.num_local_layers, self.num_local_pages, self.h_kv, self.page_size),
                dtype=np.float32,
            )
            self.local_v_scales: np.ndarray | None = np.ones(
                (self.num_local_layers, self.num_local_pages, self.h_kv, self.page_size),
                dtype=np.float32,
            )
        else:
            self.global_k_cache = None
            self.global_v_cache = None
            self.global_k_scales = None
            self.global_v_scales = None
            self.local_k_cache = None
            self.local_v_cache = None
            self.local_k_scales = None
            self.local_v_scales = None

    # ---- Accounting properties ----
    @property
    def used_global_pages(self) -> int:
        return len(self._allocated_global)

    @property
    def free_global_pages(self) -> int:
        return len(self._free_global)

    @property
    def used_local_pages(self) -> int:
        return len(self._allocated_local)

    @property
    def free_local_pages(self) -> int:
        return len(self._free_local)

    @property
    def hbm_capacity_bytes(self) -> int:
        return (
            self.num_global_pages * self.bytes_per_global_page
            + self.num_local_pages * self.bytes_per_local_page
        )

    @property
    def hbm_used_bytes(self) -> int:
        return (
            self.used_global_pages * self.bytes_per_global_page
            + self.used_local_pages * self.bytes_per_local_page
        )

    @property
    def hbm_utilization(self) -> float:
        cap = self.hbm_capacity_bytes
        return (self.hbm_used_bytes / cap) if cap > 0 else 0.0

    # ---- Physical page allocation / freeing ----
    def alloc_global_page(self) -> int:
        if not self._free_global:
            raise OutOfKVMemoryError(
                f"Global KV pool exhausted ({self.used_global_pages}/{self.num_global_pages} used)"
            )
        pid = self._free_global.pop()
        self._allocated_global.add(pid)
        return pid

    def alloc_global_pages(self, count: int) -> list[int]:
        if count > len(self._free_global):
            raise OutOfKVMemoryError(
                f"Requested {count} global pages, only {len(self._free_global)} free "
                f"(capacity {self.num_global_pages})"
            )
        pages = [self._free_global.pop() for _ in range(count)]
        self._allocated_global.update(pages)
        return pages

    def free_global_page(self, page_id: int) -> None:
        if page_id not in self._allocated_global:
            raise ValueError(f"Attempted to free unallocated global page {page_id}")
        self._allocated_global.remove(page_id)
        self._free_global.append(page_id)

    def release_global_pages(self, page_ids: Sequence[int]) -> None:
        for pid in page_ids:
            self.free_global_page(pid)

    def alloc_local_pages(self, count: int = SWA_RING_PAGES) -> list[int]:
        if count > len(self._free_local):
            raise OutOfKVMemoryError(
                f"Requested {count} local SWA pages, only {len(self._free_local)} free "
                f"(capacity {self.num_local_pages})"
            )
        pages = [self._free_local.pop() for _ in range(count)]
        self._allocated_local.update(pages)
        return pages

    def release_local_pages(self, page_ids: Sequence[int]) -> None:
        for pid in page_ids:
            if pid not in self._allocated_local:
                raise ValueError(f"Attempted to free unallocated local page {pid}")
            self._allocated_local.remove(pid)
            self._free_local.append(pid)

    # ---- Physical page data accessors ----
    def copy_global_page(self, src_page: int, dst_page: int) -> None:
        """Bit-exact HBM3-to-HBM3 page copy (used for Copy-on-Write trailing page fork)."""
        if not self.allocate_storage:
            return
        self.global_k_cache[:, dst_page] = self.global_k_cache[:, src_page]
        self.global_v_cache[:, dst_page] = self.global_v_cache[:, src_page]
        self.global_k_scales[:, dst_page] = self.global_k_scales[:, src_page]
        self.global_v_scales[:, dst_page] = self.global_v_scales[:, src_page]

    def copy_local_pages(self, src_pages: Sequence[int], dst_pages: Sequence[int]) -> None:
        """Bit-exact HBM3-to-HBM3 copy of a session's SWA ring pages (used on fork)."""
        if not self.allocate_storage:
            return
        src = list(src_pages)
        dst = list(dst_pages)
        self.local_k_cache[:, dst] = self.local_k_cache[:, src]
        self.local_v_cache[:, dst] = self.local_v_cache[:, src]
        self.local_k_scales[:, dst] = self.local_k_scales[:, src]
        self.local_v_scales[:, dst] = self.local_v_scales[:, src]

    def read_global_page(self, page_id: int) -> GlobalPageSnapshot:
        """Copy one physical global page (all global layers) to contiguous host RAM."""
        if not self.allocate_storage:
            return GlobalPageSnapshot(None, None, None, None, self.bytes_per_global_page)
        return GlobalPageSnapshot(
            k_data=np.ascontiguousarray(self.global_k_cache[:, page_id].copy()),
            k_scales=np.ascontiguousarray(self.global_k_scales[:, page_id].copy()),
            v_data=np.ascontiguousarray(self.global_v_cache[:, page_id].copy()),
            v_scales=np.ascontiguousarray(self.global_v_scales[:, page_id].copy()),
            logical_bytes=self.bytes_per_global_page,
        )

    def write_global_page(self, page_id: int, snapshot: GlobalPageSnapshot) -> None:
        """Restore a host-RAM global page snapshot bit-identically into `page_id`."""
        if not self.allocate_storage or snapshot.k_data is None:
            return
        self.global_k_cache[:, page_id] = snapshot.k_data
        self.global_k_scales[:, page_id] = snapshot.k_scales
        self.global_v_cache[:, page_id] = snapshot.v_data
        self.global_v_scales[:, page_id] = snapshot.v_scales

    def write_global_slots(
        self,
        page_id: int,
        start_slot: int,
        k_data: np.ndarray,
        k_scales: np.ndarray,
        v_data: np.ndarray,
        v_scales: np.ndarray,
    ) -> None:
        """Write `n_tok` quantized tokens into slots `[start_slot : start_slot + n_tok]`."""
        if not self.allocate_storage:
            return
        n_tok = k_data.shape[2]
        end_slot = start_slot + n_tok
        self.global_k_cache[:, page_id, :, start_slot:end_slot, :] = k_data
        self.global_k_scales[:, page_id, :, start_slot:end_slot] = k_scales
        self.global_v_cache[:, page_id, :, start_slot:end_slot, :] = v_data
        self.global_v_scales[:, page_id, :, start_slot:end_slot] = v_scales

    def write_local_slots(
        self,
        page_id: int,
        start_slot: int,
        k_i8: np.ndarray,
        k_scales: np.ndarray,
        v_i8: np.ndarray,
        v_scales: np.ndarray,
    ) -> None:
        """Write `n_tok` INT8 tokens into local SWA page slots `[start_slot : start_slot + n_tok]`."""
        if not self.allocate_storage:
            return
        n_tok = k_i8.shape[2]
        end_slot = start_slot + n_tok
        self.local_k_cache[:, page_id, :, start_slot:end_slot, :] = k_i8
        self.local_k_scales[:, page_id, :, start_slot:end_slot] = k_scales
        self.local_v_cache[:, page_id, :, start_slot:end_slot, :] = v_i8
        self.local_v_scales[:, page_id, :, start_slot:end_slot] = v_scales

    def read_local_ring(self, page_ids: Sequence[int]) -> LocalRingSnapshot:
        """Copy all SWA ring pages (across all local layers) to contiguous host RAM."""
        ids = list(page_ids)
        logical_bytes = len(ids) * self.bytes_per_local_page
        if not self.allocate_storage:
            return LocalRingSnapshot(None, None, None, None, logical_bytes)
        return LocalRingSnapshot(
            k_data=np.ascontiguousarray(self.local_k_cache[:, ids].copy()),
            k_scales=np.ascontiguousarray(self.local_k_scales[:, ids].copy()),
            v_data=np.ascontiguousarray(self.local_v_cache[:, ids].copy()),
            v_scales=np.ascontiguousarray(self.local_v_scales[:, ids].copy()),
            logical_bytes=logical_bytes,
        )

    def write_local_ring(self, page_ids: Sequence[int], snapshot: LocalRingSnapshot) -> None:
        """Restore a host-RAM SWA ring snapshot bit-identically into `page_ids`."""
        if not self.allocate_storage or snapshot.k_data is None:
            return
        ids = list(page_ids)
        self.local_k_cache[:, ids] = snapshot.k_data
        self.local_k_scales[:, ids] = snapshot.k_scales
        self.local_v_cache[:, ids] = snapshot.v_data
        self.local_v_scales[:, ids] = snapshot.v_scales

    def poison_global_page(self, page_id: int) -> None:
        """Overwrite a global physical page with garbage int8/uint8 + NaN scales (for testing)."""
        if not self.allocate_storage:
            return
        fill_val = np.int8(-127) if self.global_kv_dtype == "int8" else np.uint8(0xFF)
        self.global_k_cache[:, page_id] = fill_val
        self.global_v_cache[:, page_id] = fill_val
        self.global_k_scales[:, page_id] = np.nan
        self.global_v_scales[:, page_id] = np.nan

    def poison_local_page(self, page_id: int) -> None:
        """Overwrite a local SWA physical page with garbage int8 + NaN scales (for testing)."""
        if not self.allocate_storage:
            return
        self.local_k_cache[:, page_id] = np.int8(-127)
        self.local_v_cache[:, page_id] = np.int8(127)
        self.local_k_scales[:, page_id] = np.nan
        self.local_v_scales[:, page_id] = np.nan

    def get_global_layer_kv_jax(
        self, layer_idx: int = 0
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return `(k_cache, k_scales, v_cache, v_scales)` as JAX arrays for one global layer.

        For `global_kv_dtype == "int8"`, shapes match `shared_prefix_paged_decode_int8_pallas`
        directly: `(num_pages, H_kv, 128, 128) int8` and `(num_pages, H_kv, 128) float32`.
        """
        if not self.allocate_storage:
            raise RuntimeError("Pool was initialized with allocate_storage=False.")
        return (
            jnp.asarray(self.global_k_cache[layer_idx]),
            jnp.asarray(self.global_k_scales[layer_idx]),
            jnp.asarray(self.global_v_cache[layer_idx]),
            jnp.asarray(self.global_v_scales[layer_idx]),
        )

    def get_local_layer_kv_jax(
        self, layer_idx: int = 0
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return `(k_cache_i8, k_scales, v_cache_i8, v_scales)` as JAX arrays for one SWA layer."""
        if not self.allocate_storage:
            raise RuntimeError("Pool was initialized with allocate_storage=False.")
        return (
            jnp.asarray(self.local_k_cache[layer_idx]),
            jnp.asarray(self.local_k_scales[layer_idx]),
            jnp.asarray(self.local_v_cache[layer_idx]),
            jnp.asarray(self.local_v_scales[layer_idx]),
        )


# ---------------------------------------------------------------------------
# 2. RadixPrefixCache — Content-Addressed 128-Token Prefix Deduplication Tree
# ---------------------------------------------------------------------------
@dataclass
class RadixNode:
    """One content-addressed 128-token full global page in the radix prefix tree."""

    block_hash: bytes
    parent_hash: bytes
    depth: int
    phys_page: int
    refcount: int = 0
    children: set[bytes] = field(default_factory=set)


class RadixPrefixCache:
    """Content-addressed 128-token prefix cache with refcounts & leaf-to-root LRU eviction.

    Maintains two core invariants:
      1. **Prefix-closed tree**: a cached node's parent is ALWAYS cached (except depth 0 whose
         parent is `ROOT_PREFIX_HASH`). Eviction strictly pops leaves from `_evictable_leaves`
         and promotes a parent to `_evictable_leaves` only when its `children` becomes empty
         and `refcount == 0`.
      2. **Exact refcount accounting**: `node.refcount` equals the exact number of currently
         resident sessions referencing `node.block_hash`. Only nodes with `refcount == 0`
         and no children are eligible for LRU eviction.
    """

    def __init__(self, pool: PagedKVPool) -> None:
        self.pool = pool
        self.nodes: dict[bytes, RadixNode] = {}
        self._evictable_leaves: OrderedDict[bytes, None] = OrderedDict()

    @property
    def num_cached_pages(self) -> int:
        return len(self.nodes)

    @property
    def num_evictable_pages(self) -> int:
        return sum(1 for n in self.nodes.values() if n.refcount == 0)

    @property
    def total_active_refs(self) -> int:
        return sum(n.refcount for n in self.nodes.values())

    def match_hashes(self, block_hashes: Sequence[bytes]) -> list[RadixNode]:
        """Return longest cached prefix of `RadixNode`s matching `block_hashes`."""
        matched: list[RadixNode] = []
        for h in block_hashes:
            node = self.nodes.get(h)
            if node is None:
                break
            matched.append(node)
        return matched

    def match_tokens(self, token_ids: Sequence[int] | np.ndarray) -> tuple[list[RadixNode], list[bytes]]:
        """Hash full 128-token blocks of `token_ids` and return `(matched_nodes, all_hashes)`."""
        all_hashes = hash_full_blocks(token_ids, page_size=self.pool.page_size)
        return self.match_hashes(all_hashes), all_hashes

    def acquire_existing(self, block_hash: bytes) -> RadixNode:
        """Increment refcount of an already-cached node and remove from LRU eviction queue."""
        node = self.nodes[block_hash]
        node.refcount += 1
        self._evictable_leaves.pop(block_hash, None)
        return node

    def insert_new(
        self,
        block_hash: bytes,
        parent_hash: bytes,
        depth: int,
        phys_page: int,
        *,
        refcount: int = 1,
    ) -> RadixNode:
        """Insert a newly populated physical page into the radix tree."""
        if block_hash in self.nodes:
            raise ValueError(f"Block hash {block_hash.hex()} already exists in RadixPrefixCache.")
        if depth > 0:
            parent = self.nodes.get(parent_hash)
            if parent is None:
                raise ValueError(
                    f"Parent hash {parent_hash.hex()} missing for depth={depth} block."
                )
            parent.children.add(block_hash)
            # Parent is no longer a leaf, so it cannot be directly evicted
            self._evictable_leaves.pop(parent_hash, None)

        node = RadixNode(
            block_hash=block_hash,
            parent_hash=parent_hash,
            depth=depth,
            phys_page=phys_page,
            refcount=refcount,
        )
        self.nodes[block_hash] = node
        if refcount == 0:
            self._evictable_leaves[block_hash] = None
        return node

    def release_node(self, block_hash: bytes) -> int:
        """Decrement refcount; if 0 and a leaf, enqueue at MRU tail of `_evictable_leaves`."""
        node = self.nodes[block_hash]
        if node.refcount <= 0:
            raise ValueError(f"Refcount underflow on block {block_hash.hex()}")
        node.refcount -= 1
        if node.refcount == 0 and not node.children:
            self._evictable_leaves.pop(block_hash, None)
            self._evictable_leaves[block_hash] = None
        return node.refcount

    def remove_leaf_immediately(self, block_hash: bytes) -> int:
        """Remove a zero-refcount leaf node immediately and return its `phys_page`."""
        node = self.nodes[block_hash]
        if node.refcount != 0 or node.children:
            raise ValueError(
                f"Cannot immediately remove node {block_hash.hex()}: "
                f"refcount={node.refcount}, children={len(node.children)}"
            )
        self._evictable_leaves.pop(block_hash, None)
        del self.nodes[block_hash]
        if node.depth > 0:
            parent = self.nodes.get(node.parent_hash)
            if parent is not None:
                parent.children.discard(block_hash)
                if parent.refcount == 0 and not parent.children:
                    self._evictable_leaves.pop(parent.block_hash, None)
                    self._evictable_leaves[parent.block_hash] = None
        return node.phys_page

    def evict_lru(
        self,
        num_pages: int,
        *,
        on_evict: Callable[[RadixNode], None] | None = None,
    ) -> list[int]:
        """Evict up to `num_pages` zero-refcount cached prefix pages in strict leaf-to-root LRU."""
        freed: list[int] = []
        while len(freed) < num_pages and self._evictable_leaves:
            block_hash, _ = self._evictable_leaves.popitem(last=False)
            node = self.nodes[block_hash]
            if node.refcount != 0 or node.children:
                # Defensive guard: skip if invariants changed
                continue
            if on_evict is not None:
                on_evict(node)
            del self.nodes[block_hash]
            if node.depth > 0:
                parent = self.nodes.get(node.parent_hash)
                if parent is not None:
                    parent.children.discard(block_hash)
                    if parent.refcount == 0 and not parent.children:
                        self._evictable_leaves[parent.block_hash] = None
            self.pool.free_global_page(node.phys_page)
            freed.append(node.phys_page)
        return freed

    def longest_common_prefix_pages(
        self, session_chains: Sequence[Sequence[bytes]]
    ) -> list[bytes]:
        """Detect longest common leading chain of 128-token block hashes across sessions."""
        if not session_chains:
            return []
        min_len = min(len(c) for c in session_chains)
        common: list[bytes] = []
        first = session_chains[0]
        for idx in range(min_len):
            h = first[idx]
            if all(c[idx] == h for c in session_chains[1:]):
                common.append(h)
            else:
                break
        return common

    def build_shared_prefix_batch(
        self, sessions: Sequence[KVSession]
    ) -> SharedPrefixBatch:
        """Build `(prefix_len, prefix_block_table, suffix_block_tables, seq_lens, swa_block_tables)`
        directly compatible with `shared_prefix_paged_decode_int8_pallas`!
        """
        if not sessions:
            raise ValueError("Cannot build shared-prefix batch from empty session list.")
        for sess in sessions:
            if not sess.is_resident:
                raise RuntimeError(
                    f"Session {sess.session_id!r} is {sess.status.value}, not resident in HBM3."
                )

        common_hashes = self.longest_common_prefix_pages([s.full_block_hashes for s in sessions])
        num_prefix_pages = len(common_hashes)
        prefix_len = num_prefix_pages * self.pool.page_size
        prefix_phys = [self.nodes[h].phys_page for h in common_hashes]

        suffix_lists: list[list[int]] = []
        total_logical_pages = 0
        unique_phys_pages: set[int] = set(prefix_phys)
        for sess in sessions:
            all_global_pages = [self.nodes[h].phys_page for h in sess.full_block_hashes]
            if sess.partial_page is not None:
                all_global_pages.append(sess.partial_page)
            total_logical_pages += len(all_global_pages)
            suf = all_global_pages[num_prefix_pages:]
            suffix_lists.append(suf)
            unique_phys_pages.update(suf)

        max_suffix_pages = max((len(s) for s in suffix_lists), default=0)
        b_sz = len(sessions)
        sbt_np = np.zeros((b_sz, max_suffix_pages), dtype=np.int32)
        for i, suf in enumerate(suffix_lists):
            if suf:
                sbt_np[i, : len(suf)] = suf

        pbt_np = np.asarray(prefix_phys, dtype=np.int32)
        seq_lens_np = np.asarray([s.seq_len for s in sessions], dtype=np.int32)
        swa_np = np.asarray([s.swa_pages for s in sessions], dtype=np.int32)
        dedup_ratio = (
            total_logical_pages / len(unique_phys_pages) if unique_phys_pages else 1.0
        )

        return SharedPrefixBatch(
            session_ids=tuple(s.session_id for s in sessions),
            prefix_len=prefix_len,
            prefix_block_table=jnp.asarray(pbt_np, jnp.int32),
            suffix_block_tables=jnp.asarray(sbt_np, jnp.int32),
            seq_lens=jnp.asarray(seq_lens_np, jnp.int32),
            swa_block_tables=jnp.asarray(swa_np, jnp.int32),
            prefix_pages_shared=num_prefix_pages,
            total_suffix_pages=sum(len(s) for s in suffix_lists),
            dedup_ratio=dedup_ratio,
        )


# ---------------------------------------------------------------------------
# 3. Session State & HostRAMSessionSwapper
# ---------------------------------------------------------------------------
@dataclass
class KVSession:
    """Metadata and HBM3 page mapping for one Inkling 2 Small session."""

    session_id: str
    status: SessionStatus
    token_ids: np.ndarray                 # (seq_len,) int32
    full_block_hashes: list[bytes]        # Chained hashes for complete 128-token global pages
    partial_page: int | None              # Physical global page for trailing `seq_len % 128` tokens
    swa_pages: list[int]                  # 9 physical local SWA ring pages (empty when swapped out)
    conv_state: ConvStateBundle | None    # 48-layer short-conv state (moved to host record on swap_out)
    last_touched_step: int = 0

    @property
    def seq_len(self) -> int:
        return int(self.token_ids.shape[0])

    @property
    def is_resident(self) -> bool:
        return self.status in (SessionStatus.ACTIVE, SessionStatus.PAUSED)

    @property
    def num_logical_global_pages(self) -> int:
        return (self.seq_len + PAGE_SIZE - 1) // PAGE_SIZE


@dataclass
class SwappedSessionRecord:
    """Host-RAM cold backup of one swapped-out paused Claude Code session."""

    session_id: str
    seq_len: int
    token_ids: np.ndarray
    shared_prefix_hashes: tuple[bytes, ...]          # Left deduplicated in HBM3 / host_prefix_store
    private_block_hashes: tuple[bytes, ...]          # Hashes of private full global pages saved below
    private_global_pages: list[GlobalPageSnapshot]   # len == len(private_block_hashes) + int(has_partial)
    has_partial_page: bool
    swa_ring_snapshot: LocalRingSnapshot
    conv_state: ConvStateBundle

    @property
    def host_nbytes(self) -> int:
        return int(
            sum(p.nbytes for p in self.private_global_pages)
            + self.swa_ring_snapshot.nbytes
            + self.conv_state.nbytes
        )


class HostRAMSessionSwapper:
    """Host-RAM swapper for paused Claude Code sessions with zero-data-loss prefix dedup.

    Swapping out a session transfers ONLY its **unshared private global pages** + **9 SWA ring
    pages** + **48-layer short-conv states** into contiguous CPU host RAM buffers, freeing ALL
    private HBM3 pages immediately while keeping shared repo prefix pages deduplicated.

    If HBM3 pressure later evicts a zero-refcount shared prefix page still referenced by any
    swapped-out session, `on_prefix_evict(node)` backs up ONE deduplicated copy into
    `host_prefix_store[block_hash]`, guaranteeing 100% bit-exact (`max_abs = 0.0`) restoration
    even if the entire HBM3 pool is overwritten with garbage while the session is cold!
    """

    def __init__(
        self,
        pool: PagedKVPool,
        prefix_cache: RadixPrefixCache,
        *,
        pcie_gb_s_per_chip: float = DEFAULT_PCIE_GB_S_PER_CHIP,
    ) -> None:
        self.pool = pool
        self.prefix_cache = prefix_cache
        self.pcie_gb_s_per_chip = float(pcie_gb_s_per_chip)

        self.swapped_sessions: dict[str, SwappedSessionRecord] = {}
        self.host_prefix_store: dict[bytes, GlobalPageSnapshot] = {}
        self.swapped_prefix_refs: dict[bytes, int] = {}

    @property
    def num_swapped_sessions(self) -> int:
        return len(self.swapped_sessions)

    @property
    def host_ram_used_bytes(self) -> int:
        sess_bytes = sum(rec.host_nbytes for rec in self.swapped_sessions.values())
        shared_backup_bytes = sum(snap.nbytes for snap in self.host_prefix_store.values())
        return int(sess_bytes + shared_backup_bytes)

    def estimate_pcie_ms(self, transfer_bytes: int) -> float:
        return (transfer_bytes / (self.pcie_gb_s_per_chip * 1e9)) * 1e3

    def on_prefix_evict(self, node: RadixNode) -> None:
        """Eviction hook: save ONE deduplicated host copy if any cold session references `node`."""
        if (
            self.swapped_prefix_refs.get(node.block_hash, 0) > 0
            and node.block_hash not in self.host_prefix_store
        ):
            self.host_prefix_store[node.block_hash] = self.pool.read_global_page(node.phys_page)

    def swap_out(
        self,
        session: KVSession,
        *,
        release_partial_fn: Callable[[int], None],
        pinned_prefixes: set[bytes] | None = None,
    ) -> SwapMetrics:
        """Swap a resident session to host RAM and free all private HBM3 pages immediately."""
        if not session.is_resident:
            raise RuntimeError(
                f"Cannot swap_out session {session.session_id!r} in state {session.status.value}."
            )
        t0 = time.perf_counter()
        pinned = pinned_prefixes or set()

        # 1. Walk full global blocks leaf-to-root:
        #    Exclusively owned tail blocks are private -> copy to host RAM & free HBM3 immediately.
        #    Shared prefix blocks -> decrement refcount only (stay deduplicated in HBM3!).
        private_hashes_rev: list[bytes] = []
        private_snaps_rev: list[GlobalPageSnapshot] = []
        split_idx = 0

        for idx in range(len(session.full_block_hashes) - 1, -1, -1):
            h = session.full_block_hashes[idx]
            node = self.prefix_cache.nodes[h]
            is_private = (
                node.refcount == 1
                and not node.children
                and self.swapped_prefix_refs.get(h, 0) == 0
                and h not in pinned
            )
            if is_private:
                snap = self.pool.read_global_page(node.phys_page)
                private_hashes_rev.append(h)
                private_snaps_rev.append(snap)
                self.prefix_cache.release_node(h)
                freed_phys = self.prefix_cache.remove_leaf_immediately(h)
                self.pool.free_global_page(freed_phys)
            else:
                split_idx = idx + 1
                break

        shared_prefix_hashes = tuple(session.full_block_hashes[:split_idx])
        for h in reversed(shared_prefix_hashes):
            self.prefix_cache.release_node(h)
            self.swapped_prefix_refs[h] = self.swapped_prefix_refs.get(h, 0) + 1

        private_block_hashes = tuple(reversed(private_hashes_rev))
        private_global_pages = list(reversed(private_snaps_rev))

        # 2. Copy & free partial trailing page (if present)
        has_partial = session.partial_page is not None
        if has_partial:
            partial_pid = session.partial_page
            assert partial_pid is not None
            private_global_pages.append(self.pool.read_global_page(partial_pid))
            release_partial_fn(partial_pid)
            session.partial_page = None

        # 3. Copy & free 9 local SWA ring pages immediately
        swa_count = len(session.swa_pages)
        swa_snap = self.pool.read_local_ring(session.swa_pages)
        self.pool.release_local_pages(session.swa_pages)
        session.swa_pages = []

        # 4. Copy conv state to host RAM
        assert session.conv_state is not None
        conv_host = session.conv_state.copy()
        session.conv_state = None

        # Record host backup
        record = SwappedSessionRecord(
            session_id=session.session_id,
            seq_len=session.seq_len,
            token_ids=session.token_ids.copy(),
            shared_prefix_hashes=shared_prefix_hashes,
            private_block_hashes=private_block_hashes,
            private_global_pages=private_global_pages,
            has_partial_page=has_partial,
            swa_ring_snapshot=swa_snap,
            conv_state=conv_host,
        )
        self.swapped_sessions[session.session_id] = record
        session.status = SessionStatus.SWAPPED_OUT

        global_bytes = sum(p.nbytes for p in private_global_pages)
        swa_bytes = swa_snap.nbytes
        conv_bytes = conv_host.nbytes
        total_bytes = global_bytes + swa_bytes + conv_bytes
        wall_ms = (time.perf_counter() - t0) * 1e3

        return SwapMetrics(
            session_id=session.session_id,
            direction="swap_out",
            private_global_pages=len(private_global_pages),
            shared_prefix_pages_reused=len(shared_prefix_hashes),
            shared_prefix_pages_restored=0,
            swa_ring_pages=swa_count,
            global_kv_bytes=global_bytes,
            swa_kv_bytes=swa_bytes,
            conv_state_bytes=conv_bytes,
            total_transfer_bytes=total_bytes,
            estimated_pcie_ms=self.estimate_pcie_ms(total_bytes),
            wall_ms=wall_ms,
        )

    def swap_in(
        self,
        session: KVSession,
        *,
        ensure_free_fn: Callable[[int, int], tuple[str, ...]],
        register_partial_fn: Callable[[int], None],
        target_status: SessionStatus = SessionStatus.ACTIVE,
    ) -> SwapMetrics:
        """Restore a swapped-out session into fresh HBM3 pages bit-identically."""
        if session.status != SessionStatus.SWAPPED_OUT:
            raise RuntimeError(
                f"Cannot swap_in session {session.session_id!r} in state {session.status.value}."
            )
        t0 = time.perf_counter()
        record = self.swapped_sessions[session.session_id]

        # Step 1 (Atomic Pinning): First acquire any prefix/private full blocks ALREADY in HBM3
        # so ensure_free_fn cannot evict this session's own warm prefix hits!
        all_full_hashes = record.shared_prefix_hashes + record.private_block_hashes
        acquired_existing: list[bytes] = []
        for h in all_full_hashes:
            if h in self.prefix_cache.nodes:
                self.prefix_cache.acquire_existing(h)
                acquired_existing.append(h)
            else:
                break

        num_hits = len(acquired_existing)
        num_prefix = len(record.shared_prefix_hashes)
        shared_hits = min(num_hits, num_prefix)
        shared_misses = num_prefix - shared_hits
        private_full_hits = max(0, num_hits - num_prefix)
        private_full_misses = len(record.private_block_hashes) - private_full_hits

        need_global = shared_misses + private_full_misses + (1 if record.has_partial_page else 0)
        need_local = SWA_RING_PAGES

        # Step 2: Free HBM3 pages via LRU cache / LRU paused-session eviction (atomic rollback on OOM)
        try:
            evicted_sessions = ensure_free_fn(need_global, need_local)
            new_global_pages = self.pool.alloc_global_pages(need_global)
            new_local_pages = self.pool.alloc_local_pages(need_local)
        except Exception:
            for h in reversed(acquired_existing):
                self.prefix_cache.release_node(h)
            raise

        # Step 3: Restore missing shared prefix pages (from deduplicated host_prefix_store)
        alloc_cursor = 0
        restored_bytes = 0
        for depth in range(shared_hits, num_prefix):
            h = record.shared_prefix_hashes[depth]
            parent_h = ROOT_PREFIX_HASH if depth == 0 else record.shared_prefix_hashes[depth - 1]
            snap = self.host_prefix_store.get(h)
            if snap is None:
                raise RuntimeError(
                    f"Missing host backup for evicted shared prefix block {h.hex()}!"
                )
            pid = new_global_pages[alloc_cursor]
            alloc_cursor += 1
            self.pool.write_global_page(pid, snap)
            self.prefix_cache.insert_new(h, parent_h, depth, pid, refcount=1)
            restored_bytes += snap.nbytes

        # Step 4: Restore missing private full pages (from session's host record)
        for priv_idx in range(private_full_hits, len(record.private_block_hashes)):
            depth = num_prefix + priv_idx
            h = record.private_block_hashes[priv_idx]
            parent_h = ROOT_PREFIX_HASH if depth == 0 else all_full_hashes[depth - 1]
            snap = record.private_global_pages[priv_idx]
            pid = new_global_pages[alloc_cursor]
            alloc_cursor += 1
            self.pool.write_global_page(pid, snap)
            self.prefix_cache.insert_new(h, parent_h, depth, pid, refcount=1)
            restored_bytes += snap.nbytes

        # Step 5: Restore partial trailing page (if present)
        if record.has_partial_page:
            partial_snap = record.private_global_pages[-1]
            partial_pid = new_global_pages[alloc_cursor]
            alloc_cursor += 1
            self.pool.write_global_page(partial_pid, partial_snap)
            register_partial_fn(partial_pid)
            session.partial_page = partial_pid
            restored_bytes += partial_snap.nbytes
        else:
            session.partial_page = None

        assert alloc_cursor == len(new_global_pages)

        # Step 6: Restore 9 SWA ring pages & conv state bit-identically
        self.pool.write_local_ring(new_local_pages, record.swa_ring_snapshot)
        session.swa_pages = new_local_pages
        session.conv_state = record.conv_state.copy()
        session.full_block_hashes = list(all_full_hashes)
        session.status = target_status

        # Step 7: Release host record and garbage-collect unreferenced host_prefix_store blocks
        self._release_swapped_prefix_refs(record.shared_prefix_hashes)
        del self.swapped_sessions[session.session_id]

        swa_bytes = record.swa_ring_snapshot.nbytes
        conv_bytes = record.conv_state.nbytes
        total_bytes = restored_bytes + swa_bytes + conv_bytes
        wall_ms = (time.perf_counter() - t0) * 1e3

        return SwapMetrics(
            session_id=session.session_id,
            direction="swap_in",
            private_global_pages=private_full_misses + (1 if record.has_partial_page else 0),
            shared_prefix_pages_reused=shared_hits,
            shared_prefix_pages_restored=shared_misses,
            swa_ring_pages=len(new_local_pages),
            global_kv_bytes=restored_bytes,
            swa_kv_bytes=swa_bytes,
            conv_state_bytes=conv_bytes,
            total_transfer_bytes=total_bytes,
            estimated_pcie_ms=self.estimate_pcie_ms(total_bytes),
            wall_ms=wall_ms,
            evicted_sessions=evicted_sessions,
        )

    def discard_swapped(self, session_id: str) -> None:
        """Free host RAM for a swapped-out session that is being permanently closed."""
        record = self.swapped_sessions.pop(session_id, None)
        if record is not None:
            self._release_swapped_prefix_refs(record.shared_prefix_hashes)

    def _release_swapped_prefix_refs(self, shared_hashes: Sequence[bytes]) -> None:
        for h in shared_hashes:
            new_cnt = self.swapped_prefix_refs.get(h, 0) - 1
            if new_cnt <= 0:
                self.swapped_prefix_refs.pop(h, None)
                self.host_prefix_store.pop(h, None)
            else:
                self.swapped_prefix_refs[h] = new_cnt


# ---------------------------------------------------------------------------
# 4. KVSessionManager — Unified Runtime Coordinator
# ---------------------------------------------------------------------------
class KVSessionManager:
    """Unified 291K Claude Code KV pool + radix prefix cache + host-RAM swapper manager."""

    def __init__(
        self,
        pool: PagedKVPool,
        *,
        pcie_gb_s_per_chip: float = DEFAULT_PCIE_GB_S_PER_CHIP,
        hidden_size: int = HIDDEN_SIZE,
    ) -> None:
        self.pool = pool
        self.hidden_size = int(hidden_size)
        self.prefix_cache = RadixPrefixCache(pool)
        self.swapper = HostRAMSessionSwapper(
            pool, self.prefix_cache, pcie_gb_s_per_chip=pcie_gb_s_per_chip
        )
        self.sessions: dict[str, KVSession] = {}
        self._partial_page_refs: dict[int, int] = {}  # CoW refcounts for forked partial pages
        self._paused_lru: OrderedDict[str, None] = OrderedDict()  # LRU paused sessions
        self._pinned_prefixes: set[bytes] = set()
        self._step_counter: int = 0

    def _tick(self) -> int:
        self._step_counter += 1
        return self._step_counter

    def _sync_pool_session_counts(self) -> None:
        active = paused = swapped = 0
        for s in self.sessions.values():
            if s.status == SessionStatus.ACTIVE:
                active += 1
            elif s.status == SessionStatus.PAUSED:
                paused += 1
            elif s.status == SessionStatus.SWAPPED_OUT:
                swapped += 1
        self.pool.active_sessions = active
        self.pool.paused_sessions = paused
        self.pool.swapped_sessions = swapped

    def _register_partial_ref(self, page_id: int) -> None:
        self._partial_page_refs[page_id] = self._partial_page_refs.get(page_id, 0) + 1

    def _release_partial_ref(self, page_id: int) -> None:
        new_cnt = self._partial_page_refs.get(page_id, 0) - 1
        if new_cnt < 0:
            raise ValueError(f"Partial page CoW refcount underflow on page {page_id}")
        if new_cnt == 0:
            del self._partial_page_refs[page_id]
            self.pool.free_global_page(page_id)
        else:
            self._partial_page_refs[page_id] = new_cnt

    def _ensure_free_pages(
        self,
        need_global: int,
        need_local: int,
        *,
        exclude_sessions: set[str] | None = None,
    ) -> tuple[str, ...]:
        """Free HBM3 pages by evicting (1) LRU zero-refcount prefix cache, (2) LRU paused sessions."""
        excluded = exclude_sessions or set()
        evicted: list[str] = []

        # Tier 1: Evict zero-refcount cached prefix leaves (zero disruption to resident sessions)
        shortfall_g = need_global - self.pool.free_global_pages
        if shortfall_g > 0:
            self.prefix_cache.evict_lru(shortfall_g, on_evict=self.swapper.on_prefix_evict)

        # Tier 2: Auto-swap LRU paused sessions to host RAM until both global & local pools suffice
        while (
            self.pool.free_global_pages < need_global
            or self.pool.free_local_pages < need_local
        ):
            victim_id: str | None = None
            for cand_id in list(self._paused_lru.keys()):
                if cand_id in excluded:
                    continue
                cand = self.sessions.get(cand_id)
                if cand is not None and cand.status == SessionStatus.PAUSED:
                    victim_id = cand_id
                    break
            if victim_id is None:
                # One final try on any newly exposed zero-refcount prefix leaves
                rem_g = need_global - self.pool.free_global_pages
                if rem_g > 0 and self.prefix_cache.num_evictable_pages > 0:
                    self.prefix_cache.evict_lru(rem_g, on_evict=self.swapper.on_prefix_evict)
                if (
                    self.pool.free_global_pages >= need_global
                    and self.pool.free_local_pages >= need_local
                ):
                    break
                raise OutOfKVMemoryError(
                    f"Cannot satisfy allocation (need global={need_global}, local={need_local}; "
                    f"free global={self.pool.free_global_pages}, local={self.pool.free_local_pages}; "
                    f"active={self.pool.active_sessions}, paused={self.pool.paused_sessions})"
                )

            self._paused_lru.pop(victim_id, None)
            victim = self.sessions[victim_id]
            self.swapper.swap_out(
                victim,
                release_partial_fn=self._release_partial_ref,
                pinned_prefixes=self._pinned_prefixes,
            )
            evicted.append(victim_id)
            self._sync_pool_session_counts()

            # Evicting victim may have reduced shared prefix refcounts to 0; harvest if needed
            rem_g = need_global - self.pool.free_global_pages
            if rem_g > 0:
                self.prefix_cache.evict_lru(rem_g, on_evict=self.swapper.on_prefix_evict)

        return tuple(evicted)

    def _quantize_global_kv(
        self,
        k_raw: np.ndarray,
        v_raw: np.ndarray,
        k_scales: np.ndarray | None,
        v_scales: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if k_scales is not None and v_scales is not None:
            return (
                np.asarray(k_raw, dtype=self.pool.global_data_np_dtype),
                np.asarray(k_scales, dtype=np.float32),
                np.asarray(v_raw, dtype=self.pool.global_data_np_dtype),
                np.asarray(v_scales, dtype=np.float32),
            )
        if self.pool.global_kv_dtype == "int8":
            return quantize_kv_int8_np(k_raw, v_raw)
        return quantize_kv_int4_np(k_raw, v_raw)

    def _quantize_local_kv(
        self,
        k_raw: np.ndarray,
        v_raw: np.ndarray,
        k_scales: np.ndarray | None,
        v_scales: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if k_scales is not None and v_scales is not None:
            return (
                np.asarray(k_raw, dtype=np.int8),
                np.asarray(k_scales, dtype=np.float32),
                np.asarray(v_raw, dtype=np.int8),
                np.asarray(v_scales, dtype=np.float32),
            )
        return quantize_kv_int8_np(k_raw, v_raw)

    def _write_swa_tokens(
        self,
        swa_pages: Sequence[int],
        start_pos: int,
        k_i8: np.ndarray,
        k_scales: np.ndarray,
        v_i8: np.ndarray,
        v_scales: np.ndarray,
    ) -> None:
        """Scatter tokens `[start_pos .. start_pos + T - 1]` into the 9-page SWA ring (`lp % 9`)."""
        if not self.pool.allocate_storage:
            return
        total_tok = k_i8.shape[2]
        page_sz = self.pool.page_size
        pos = start_pos
        offset = 0
        while offset < total_tok:
            lp = pos // page_sz
            slot_in_page = pos % page_sz
            chunk = min(page_sz - slot_in_page, total_tok - offset)
            ring_slot = lp % SWA_RING_PAGES
            phys_local = swa_pages[ring_slot]
            self.pool.write_local_slots(
                phys_local,
                slot_in_page,
                k_i8[:, :, offset : offset + chunk, :],
                k_scales[:, :, offset : offset + chunk],
                v_i8[:, :, offset : offset + chunk, :],
                v_scales[:, :, offset : offset + chunk],
            )
            pos += chunk
            offset += chunk

    # ---- Session lifecycle API ----
    def create_session(
        self,
        session_id: str,
        token_ids: Sequence[int] | np.ndarray,
        *,
        k_global: np.ndarray | None = None,
        v_global: np.ndarray | None = None,
        k_global_scales: np.ndarray | None = None,
        v_global_scales: np.ndarray | None = None,
        k_local: np.ndarray | None = None,
        v_local: np.ndarray | None = None,
        k_local_scales: np.ndarray | None = None,
        v_local_scales: np.ndarray | None = None,
        conv_state: ConvStateBundle | None = None,
        pin_prefix_pages: int = 0,
    ) -> KVSession:
        """Create a resident session, deduplicating all matching 128-token prefix blocks.

        Expected K/V shapes (when provided):
          - `k_global, v_global`: `(L_glob, H_kv, T, D)` bf16/f32 (or pre-quantized int8/uint8 + scales)
          - `k_local, v_local`: `(L_loc, H_kv, T, D)` bf16/f32 (or pre-quantized int8 + scales);
            only the last `min(T, SWA_RING_PAGES * 128)` tokens are needed for the O(1) SWA ring!
        """
        if session_id in self.sessions and self.sessions[session_id].status != SessionStatus.CLOSED:
            raise ValueError(f"Session {session_id!r} already exists.")

        tok_arr = np.asarray(token_ids, dtype=np.int32).reshape(-1)
        seq_len = int(tok_arr.shape[0])
        page_sz = self.pool.page_size

        matched_nodes, all_hashes = self.prefix_cache.match_tokens(tok_arr)
        num_matched = len(matched_nodes)
        num_full = len(all_hashes)
        rem_tokens = seq_len - num_full * page_sz
        has_partial = rem_tokens > 0

        # Pin matched nodes FIRST so _ensure_free_pages cannot evict our own prefix hits!
        for node in matched_nodes:
            self.prefix_cache.acquire_existing(node.block_hash)

        need_global = (num_full - num_matched) + (1 if has_partial else 0)
        need_local = SWA_RING_PAGES
        try:
            self._ensure_free_pages(need_global, need_local)
            new_global_pages = self.pool.alloc_global_pages(need_global)
            swa_pages = self.pool.alloc_local_pages(need_local)
        except Exception:
            for node in reversed(matched_nodes):
                self.prefix_cache.release_node(node.block_hash)
            raise

        # Quantize uncached global suffix tokens (if storage enabled and K/V supplied)
        g_k_q = g_ks = g_v_q = g_vs = None
        if self.pool.allocate_storage and k_global is not None and v_global is not None:
            g_k_q, g_ks, g_v_q, g_vs = self._quantize_global_kv(
                k_global, v_global, k_global_scales, v_global_scales
            )

        cursor = 0
        for depth in range(num_matched, num_full):
            h = all_hashes[depth]
            parent_h = ROOT_PREFIX_HASH if depth == 0 else all_hashes[depth - 1]
            pid = new_global_pages[cursor]
            cursor += 1
            if g_k_q is not None:
                t0 = depth * page_sz
                t1 = t0 + page_sz
                self.pool.write_global_slots(
                    pid,
                    0,
                    g_k_q[:, :, t0:t1, :],
                    g_ks[:, :, t0:t1],
                    g_v_q[:, :, t0:t1, :],
                    g_vs[:, :, t0:t1],
                )
            self.prefix_cache.insert_new(h, parent_h, depth, pid, refcount=1)

        partial_pid: int | None = None
        if has_partial:
            partial_pid = new_global_pages[cursor]
            cursor += 1
            self._register_partial_ref(partial_pid)
            if g_k_q is not None:
                t0 = num_full * page_sz
                self.pool.write_global_slots(
                    partial_pid,
                    0,
                    g_k_q[:, :, t0:seq_len, :],
                    g_ks[:, :, t0:seq_len],
                    g_v_q[:, :, t0:seq_len, :],
                    g_vs[:, :, t0:seq_len],
                )
        assert cursor == len(new_global_pages)

        if pin_prefix_pages > 0:
            for h in all_hashes[: min(pin_prefix_pages, num_full)]:
                self._pinned_prefixes.add(h)

        # Populate O(1) 9-page SWA ring with the trailing window
        if self.pool.allocate_storage and k_local is not None and v_local is not None and seq_len > 0:
            ring_cap = SWA_RING_PAGES * page_sz
            tail_start = max(0, seq_len - ring_cap)
            l_k_q, l_ks, l_v_q, l_vs = self._quantize_local_kv(
                k_local[:, :, tail_start:seq_len, :],
                v_local[:, :, tail_start:seq_len, :],
                None if k_local_scales is None else k_local_scales[:, :, tail_start:seq_len],
                None if v_local_scales is None else v_local_scales[:, :, tail_start:seq_len],
            )
            self._write_swa_tokens(swa_pages, tail_start, l_k_q, l_ks, l_v_q, l_vs)

        if conv_state is None:
            conv_bundle = ConvStateBundle.zeros(
                num_layers=self.pool.num_global_layers + self.pool.num_local_layers,
                h_kv=self.pool.h_kv,
                head_dim=self.pool.head_dim,
                hidden_size=self.hidden_size,
            )
        else:
            conv_bundle = conv_state.copy()

        sess = KVSession(
            session_id=session_id,
            status=SessionStatus.ACTIVE,
            token_ids=tok_arr.copy(),
            full_block_hashes=list(all_hashes),
            partial_page=partial_pid,
            swa_pages=swa_pages,
            conv_state=conv_bundle,
            last_touched_step=self._tick(),
        )
        self.sessions[session_id] = sess
        self._sync_pool_session_counts()
        return sess

    def fork_session(self, parent_session_id: str, child_session_id: str) -> KVSession:
        """O(1) Copy-on-Write fork (e.g. Claude Code subagent branching mid-session!).

        Shares all full global prefix pages via `RadixPrefixCache` (`refcount += 1`) AND shares
        any partial trailing page lazily via CoW (`_partial_page_refs += 1`). Allocates fresh
        SWA ring pages + copies conv state so parent and child can diverge independently.
        """
        if child_session_id in self.sessions and self.sessions[child_session_id].status != SessionStatus.CLOSED:
            raise ValueError(f"Child session {child_session_id!r} already exists.")
        self.ensure_resident(parent_session_id)
        parent = self.sessions[parent_session_id]

        # Allocate 9 SWA ring pages for child (excluding parent from LRU eviction!)
        self._ensure_free_pages(0, SWA_RING_PAGES, exclude_sessions={parent_session_id})
        child_swa = self.pool.alloc_local_pages(SWA_RING_PAGES)
        self.pool.copy_local_pages(parent.swa_pages, child_swa)

        for h in parent.full_block_hashes:
            self.prefix_cache.acquire_existing(h)

        child_partial = parent.partial_page
        if child_partial is not None:
            self._register_partial_ref(child_partial)

        assert parent.conv_state is not None
        child = KVSession(
            session_id=child_session_id,
            status=SessionStatus.ACTIVE,
            token_ids=parent.token_ids.copy(),
            full_block_hashes=list(parent.full_block_hashes),
            partial_page=child_partial,
            swa_pages=child_swa,
            conv_state=parent.conv_state.copy(),
            last_touched_step=self._tick(),
        )
        self.sessions[child_session_id] = child
        self._sync_pool_session_counts()
        return child

    def append_tokens(
        self,
        session_id: str,
        new_token_ids: Sequence[int] | np.ndarray,
        *,
        k_global: np.ndarray | None = None,
        v_global: np.ndarray | None = None,
        k_global_scales: np.ndarray | None = None,
        v_global_scales: np.ndarray | None = None,
        k_local: np.ndarray | None = None,
        v_local: np.ndarray | None = None,
        k_local_scales: np.ndarray | None = None,
        v_local_scales: np.ndarray | None = None,
    ) -> KVSession:
        """Append decode/chunk tokens to a session, performing CoW on shared partial pages
        and promoting completed 128-token blocks into `RadixPrefixCache`.
        """
        self.ensure_resident(session_id)
        sess = self.sessions[session_id]
        new_toks = np.asarray(new_token_ids, dtype=np.int32).reshape(-1)
        n_new = int(new_toks.shape[0])
        if n_new == 0:
            return sess

        page_sz = self.pool.page_size
        old_len = sess.seq_len
        partial_used = old_len % page_sz

        g_k_q = g_ks = g_v_q = g_vs = None
        if self.pool.allocate_storage and k_global is not None and v_global is not None:
            g_k_q, g_ks, g_v_q, g_vs = self._quantize_global_kv(
                k_global, v_global, k_global_scales, v_global_scales
            )

        # Trigger Copy-on-Write if appending into a shared partial trailing page!
        if sess.partial_page is not None and self._partial_page_refs.get(sess.partial_page, 0) > 1:
            self._ensure_free_pages(1, 0, exclude_sessions={session_id})
            old_pid = sess.partial_page
            fresh_pid = self.pool.alloc_global_page()
            self.pool.copy_global_page(old_pid, fresh_pid)
            self._release_partial_ref(old_pid)
            self._register_partial_ref(fresh_pid)
            sess.partial_page = fresh_pid

        # Concatenate tokens now so full-block hashing can read slices cleanly
        full_tokens = np.concatenate([sess.token_ids, new_toks], axis=0)
        offset = 0
        cur_pos = old_len

        while offset < n_new:
            slot = cur_pos % page_sz
            chunk = min(page_sz - slot, n_new - offset)

            if sess.partial_page is None:
                self._ensure_free_pages(1, 0, exclude_sessions={session_id})
                pid = self.pool.alloc_global_page()
                self._register_partial_ref(pid)
                sess.partial_page = pid

            if g_k_q is not None:
                self.pool.write_global_slots(
                    sess.partial_page,
                    slot,
                    g_k_q[:, :, offset : offset + chunk, :],
                    g_ks[:, :, offset : offset + chunk],
                    g_v_q[:, :, offset : offset + chunk, :],
                    g_vs[:, :, offset : offset + chunk],
                )

            cur_pos += chunk
            offset += chunk

            # Completed a 128-token block -> promote into RadixPrefixCache (dedup if already cached!)
            if cur_pos % page_sz == 0:
                depth = len(sess.full_block_hashes)
                parent_h = ROOT_PREFIX_HASH if depth == 0 else sess.full_block_hashes[-1]
                blk_tokens = full_tokens[depth * page_sz : (depth + 1) * page_sz]
                blk_hash = hash_token_block(parent_h, blk_tokens, page_size=page_sz)
                completed_pid = sess.partial_page
                assert completed_pid is not None

                if blk_hash in self.prefix_cache.nodes:
                    # Exact duplicate 128-token block already cached -> dedup and free redundant page!
                    self.prefix_cache.acquire_existing(blk_hash)
                    self._release_partial_ref(completed_pid)
                else:
                    # Promote physical page ownership from partial_page -> RadixPrefixCache
                    del self._partial_page_refs[completed_pid]
                    self.prefix_cache.insert_new(
                        blk_hash, parent_h, depth, completed_pid, refcount=1
                    )
                sess.full_block_hashes.append(blk_hash)
                sess.partial_page = None

        sess.token_ids = full_tokens

        # Update O(1) 9-page SWA ring in-place (`lp % 9`)
        if self.pool.allocate_storage and k_local is not None and v_local is not None:
            l_k_q, l_ks, l_v_q, l_vs = self._quantize_local_kv(
                k_local, v_local, k_local_scales, v_local_scales
            )
            self._write_swa_tokens(sess.swa_pages, old_len, l_k_q, l_ks, l_v_q, l_vs)

        sess.last_touched_step = self._tick()
        self._sync_pool_session_counts()
        return sess

    def pause_session(self, session_id: str) -> None:
        """Mark an active session PAUSED (eligible for LRU host-RAM swap-out under pressure)."""
        sess = self.sessions[session_id]
        if sess.status == SessionStatus.SWAPPED_OUT:
            return
        if sess.status != SessionStatus.ACTIVE and sess.status != SessionStatus.PAUSED:
            raise RuntimeError(f"Cannot pause session {session_id!r} in state {sess.status.value}.")
        sess.status = SessionStatus.PAUSED
        sess.last_touched_step = self._tick()
        self._paused_lru.pop(session_id, None)
        self._paused_lru[session_id] = None
        self._sync_pool_session_counts()

    def resume_session(self, session_id: str) -> SwapMetrics | None:
        """Resume a paused or swapped-out session, swapping it back into HBM3 if needed."""
        metrics = self.ensure_resident(session_id, target_status=SessionStatus.ACTIVE)
        sess = self.sessions[session_id]
        sess.status = SessionStatus.ACTIVE
        sess.last_touched_step = self._tick()
        self._paused_lru.pop(session_id, None)
        self._sync_pool_session_counts()
        return metrics

    def swap_out(self, session_id: str) -> SwapMetrics:
        """Explicitly swap a resident session out to host RAM immediately."""
        sess = self.sessions[session_id]
        self._paused_lru.pop(session_id, None)
        metrics = self.swapper.swap_out(
            sess,
            release_partial_fn=self._release_partial_ref,
            pinned_prefixes=self._pinned_prefixes,
        )
        self._sync_pool_session_counts()
        return metrics

    def swap_in(
        self,
        session_id: str,
        *,
        target_status: SessionStatus = SessionStatus.ACTIVE,
    ) -> SwapMetrics:
        """Explicitly swap a cold session from host RAM back into HBM3."""
        sess = self.sessions[session_id]
        metrics = self.swapper.swap_in(
            sess,
            ensure_free_fn=lambda ng, nl: self._ensure_free_pages(
                ng, nl, exclude_sessions={session_id}
            ),
            register_partial_fn=self._register_partial_ref,
            target_status=target_status,
        )
        sess.last_touched_step = self._tick()
        if target_status == SessionStatus.PAUSED:
            self._paused_lru[session_id] = None
        else:
            self._paused_lru.pop(session_id, None)
        self._sync_pool_session_counts()
        return metrics

    def ensure_resident(
        self,
        session_id: str,
        *,
        target_status: SessionStatus = SessionStatus.ACTIVE,
    ) -> SwapMetrics | None:
        """Guarantee `session_id` is resident in HBM3 (no-op if resident, else `swap_in`)."""
        sess = self.sessions[session_id]
        if sess.status == SessionStatus.CLOSED:
            raise RuntimeError(f"Session {session_id!r} is closed.")
        if sess.is_resident:
            return None
        return self.swap_in(session_id, target_status=target_status)

    def close_session(self, session_id: str, *, evict_unreferenced_prefix: bool = False) -> None:
        """Permanently close a session (ACTIVE, PAUSED, or SWAPPED_OUT) with zero page leaks."""
        sess = self.sessions.pop(session_id, None)
        if sess is None or sess.status == SessionStatus.CLOSED:
            return
        self._paused_lru.pop(session_id, None)

        if sess.status == SessionStatus.SWAPPED_OUT:
            self.swapper.discard_swapped(session_id)
        else:
            if sess.partial_page is not None:
                self._release_partial_ref(sess.partial_page)
                sess.partial_page = None
            for h in reversed(sess.full_block_hashes):
                self.prefix_cache.release_node(h)
                if evict_unreferenced_prefix:
                    node = self.prefix_cache.nodes.get(h)
                    if node is not None and node.refcount == 0 and not node.children:
                        freed_pid = self.prefix_cache.remove_leaf_immediately(h)
                        self.pool.free_global_page(freed_pid)
            self.pool.release_local_pages(sess.swa_pages)
            sess.swa_pages = []
            sess.conv_state = None

        sess.status = SessionStatus.CLOSED
        self._sync_pool_session_counts()

    def evict_all_unreferenced_prefix_pages(self) -> int:
        """Reclaim every zero-refcount cached prefix page back into the global free pool."""
        freed = self.prefix_cache.evict_lru(
            self.prefix_cache.num_cached_pages,
            on_evict=self.swapper.on_prefix_evict,
        )
        return len(freed)

    def get_session_global_pages(self, session_id: str) -> list[int]:
        """Return ordered physical global page IDs for a resident session."""
        sess = self.sessions[session_id]
        if not sess.is_resident:
            raise RuntimeError(f"Session {session_id!r} is not resident.")
        pages = [self.prefix_cache.nodes[h].phys_page for h in sess.full_block_hashes]
        if sess.partial_page is not None:
            pages.append(sess.partial_page)
        return pages

    def build_shared_prefix_batch(
        self,
        session_ids: Sequence[str],
        *,
        auto_swap_in: bool = False,
    ) -> SharedPrefixBatch:
        """Build a shared-prefix decode batch ready for `shared_prefix_paged_decode_int8_pallas`."""
        if auto_swap_in:
            for sid in session_ids:
                self.ensure_resident(sid)
        sess_list = [self.sessions[sid] for sid in session_ids]
        return self.prefix_cache.build_shared_prefix_batch(sess_list)

    def stats(self) -> PoolStats:
        """Return exact HBM3, host RAM, dedup ratio, and session lifecycle accounting."""
        resident = [s for s in self.sessions.values() if s.is_resident]
        total_logical = sum(s.num_logical_global_pages for s in resident)
        used_g = self.pool.used_global_pages
        dedup_ratio = (total_logical / used_g) if used_g > 0 else 1.0
        return PoolStats(
            global_pages_total=self.pool.num_global_pages,
            global_pages_used=used_g,
            global_pages_free=self.pool.free_global_pages,
            global_pages_cached_evictable=self.prefix_cache.num_evictable_pages,
            local_pages_total=self.pool.num_local_pages,
            local_pages_used=self.pool.used_local_pages,
            local_pages_free=self.pool.free_local_pages,
            hbm_used_bytes_per_chip=self.pool.hbm_used_bytes,
            hbm_capacity_bytes_per_chip=self.pool.hbm_capacity_bytes,
            hbm_utilization=self.pool.hbm_utilization,
            host_ram_used_bytes_per_chip=self.swapper.host_ram_used_bytes,
            active_sessions=self.pool.active_sessions,
            paused_sessions=self.pool.paused_sessions,
            swapped_sessions=self.pool.swapped_sessions,
            total_logical_global_pages=total_logical,
            physical_global_dedup_ratio=dedup_ratio,
        )


# ---------------------------------------------------------------------------
# 5. Exact 4-Chip TPU v5p-8 291K Claude Code Capacity & Swap-Latency Math
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CapacityReport:
    """Exact 4-chip TPU v5p-8 HBM3 capacity + host-RAM swap latency report at 291K context."""

    total_context_tokens: int
    shared_prefix_tokens: int
    private_suffix_tokens: int
    num_shared_repos: int
    global_kv_dtype: Literal["int8", "int4"]
    free_kv_hbm_gib_per_chip: float
    free_kv_hbm_gib_cluster: float
    shared_prefix_gib_per_chip: float
    private_global_mib_per_session_chip: float
    swa_ring_mib_per_session_chip: float
    conv_state_mib_per_session_chip: float
    total_private_mib_per_session_chip: float
    unshared_full_session_gib_per_chip: float
    max_resident_unshared_sessions: int
    max_resident_shared_sessions: int
    paused_sessions_host_ram_gib_cluster: dict[int, float]
    shared_swap_pcie_ms: float
    unshared_full_swap_pcie_ms: float

    def summary(self) -> str:
        paused_str = ", ".join(
            f"{n} sessions={gib:.1f} GiB"
            for n, gib in sorted(self.paused_sessions_host_ram_gib_cluster.items())
        )
        return (
            f"4x TPU v5p-8 Claude Code {self.total_context_tokens:,}-tok Capacity "
            f"(global={self.global_kv_dtype.upper()}, SWA=INT8 9-page ring, "
            f"prefix={self.shared_prefix_tokens:,} + private={self.private_suffix_tokens:,}, "
            f"repos={self.num_shared_repos}):\n"
            f"  Usable KV HBM3:          {self.free_kv_hbm_gib_per_chip:.2f} GiB/chip "
            f"({self.free_kv_hbm_gib_cluster:.1f} GiB cluster)\n"
            f"  Shared repo prefix:      {self.shared_prefix_gib_per_chip:.3f} GiB/chip per repo\n"
            f"  Per-session private KV:  {self.total_private_mib_per_session_chip:.2f} MiB/chip "
            f"(priv_glob={self.private_global_mib_per_session_chip:.2f} MiB + "
            f"SWA_ring={self.swa_ring_mib_per_session_chip:.2f} MiB + "
            f"conv={self.conv_state_mib_per_session_chip:.2f} MiB)\n"
            f"  Unshared full 291K sess: {self.unshared_full_session_gib_per_chip:.3f} GiB/chip\n"
            f"  Resident in HBM3:        {self.max_resident_unshared_sessions} unshared | "
            f"{self.max_resident_shared_sessions} shared-prefix concurrent sessions!\n"
            f"  Host RAM (4-chip host):  {paused_str}\n"
            f"  PCIe swap (@ 25 GB/s):   {self.shared_swap_pcie_ms:.2f} ms (shared-prefix warm) | "
            f"{self.unshared_full_swap_pcie_ms:.2f} ms (worst-case unshared 291K)"
        )


def estimate_v5p8_291k_capacity(
    *,
    total_context_tokens: int = 291_000,
    shared_prefix_tokens: int = 262_144,
    num_shared_repos: int = 4,
    global_kv_dtype: Literal["int8", "int4"] = "int8",
    gate_up_bpw: float = 3.5,
    down_bpw: float = 5.0,
    non_expert_gib_per_chip: float = 4.0,
    pcie_gb_s_per_chip: float = DEFAULT_PCIE_GB_S_PER_CHIP,
    paused_session_counts: Sequence[int] = (50, 100, 200),
) -> CapacityReport:
    """Compute exact 4-chip TPU v5p-8 HBM3 residency, host RAM, and PCIe swap latency at 291K."""
    if shared_prefix_tokens > total_context_tokens:
        raise ValueError("shared_prefix_tokens cannot exceed total_context_tokens.")
    private_tokens = total_context_tokens - shared_prefix_tokens

    mem = plan_v5p4_memory(
        gate_up_bpw=gate_up_bpw,
        down_bpw=down_bpw,
        non_expert_gib_per_chip=non_expert_gib_per_chip,
    )
    free_gib_chip = mem.free_hbm_gib_per_chip
    free_bytes_chip = free_gib_chip * (1024**3)

    num_global = len(GLOBAL_LAYER_IDS)  # 8
    num_local = len(LOCAL_LAYER_IDS)    # 40

    tok_bytes_glob = (
        INT8_KV_BYTES_PER_HEAD_TOKEN
        if global_kv_dtype == "int8"
        else INT4_KV_BYTES_PER_HEAD_TOKEN
    )
    bytes_per_glob_page_chip = num_global * KV_HEADS_PER_CHIP * PAGE_SIZE * tok_bytes_glob
    bytes_per_loc_page_chip = num_local * KV_HEADS_PER_CHIP * PAGE_SIZE * INT8_KV_BYTES_PER_HEAD_TOKEN

    prefix_pages = math.ceil(shared_prefix_tokens / PAGE_SIZE)
    private_pages = math.ceil(private_tokens / PAGE_SIZE)
    total_pages = math.ceil(total_context_tokens / PAGE_SIZE)

    shared_prefix_bytes_chip = prefix_pages * bytes_per_glob_page_chip
    priv_glob_bytes_chip = private_pages * bytes_per_glob_page_chip
    swa_ring_bytes_chip = SWA_RING_PAGES * bytes_per_loc_page_chip

    # 48-layer short-conv state per session per chip (bf16 = 2 B):
    # conv_state_k + conv_state_v + attn_sconv + mlp_sconv
    conv_bytes_chip = NUM_LAYERS * SCONV_TAPS * (
        2 * KV_HEADS_PER_CHIP * HEAD_DIM * 2 + 2 * HIDDEN_SIZE * 2
    )

    total_private_bytes_chip = priv_glob_bytes_chip + swa_ring_bytes_chip + conv_bytes_chip
    unshared_full_bytes_chip = (
        total_pages * bytes_per_glob_page_chip + swa_ring_bytes_chip + conv_bytes_chip
    )

    max_unshared = int(free_bytes_chip // unshared_full_bytes_chip)
    rem_after_repos = max(0.0, free_bytes_chip - num_shared_repos * shared_prefix_bytes_chip)
    max_shared = int(rem_after_repos // total_private_bytes_chip)

    gib = 1024**3
    mib = 1024**2
    paused_host_gib = {
        n: (n * total_private_bytes_chip * V5P_NUM_CHIPS) / gib
        for n in paused_session_counts
    }
    shared_swap_ms = (total_private_bytes_chip / (pcie_gb_s_per_chip * 1e9)) * 1e3
    unshared_swap_ms = (unshared_full_bytes_chip / (pcie_gb_s_per_chip * 1e9)) * 1e3

    return CapacityReport(
        total_context_tokens=total_context_tokens,
        shared_prefix_tokens=shared_prefix_tokens,
        private_suffix_tokens=private_tokens,
        num_shared_repos=num_shared_repos,
        global_kv_dtype=global_kv_dtype,
        free_kv_hbm_gib_per_chip=free_gib_chip,
        free_kv_hbm_gib_cluster=free_gib_chip * V5P_NUM_CHIPS,
        shared_prefix_gib_per_chip=shared_prefix_bytes_chip / gib,
        private_global_mib_per_session_chip=priv_glob_bytes_chip / mib,
        swa_ring_mib_per_session_chip=swa_ring_bytes_chip / mib,
        conv_state_mib_per_session_chip=conv_bytes_chip / mib,
        total_private_mib_per_session_chip=total_private_bytes_chip / mib,
        unshared_full_session_gib_per_chip=unshared_full_bytes_chip / gib,
        max_resident_unshared_sessions=max_unshared,
        max_resident_shared_sessions=max_shared,
        paused_sessions_host_ram_gib_cluster=paused_host_gib,
        shared_swap_pcie_ms=shared_swap_ms,
        unshared_full_swap_pcie_ms=unshared_swap_ms,
    )


__all__ = [
    "BF16_KV_BYTES_PER_HEAD_TOKEN",
    "CapacityReport",
    "ConvStateBundle",
    "DEFAULT_PCIE_GB_S_PER_CHIP",
    "GlobalPageSnapshot",
    "HostRAMSessionSwapper",
    "INT4_KV_BYTES_PER_HEAD_TOKEN",
    "INT4_QUANT_MAX",
    "INT8_KV_BYTES_PER_HEAD_TOKEN",
    "KVSession",
    "KVSessionManager",
    "LocalRingSnapshot",
    "OutOfKVMemoryError",
    "PAGE_SIZE",
    "PagedKVPool",
    "PoolStats",
    "ROOT_PREFIX_HASH",
    "RadixNode",
    "RadixPrefixCache",
    "SCONV_TAPS",
    "SWA_RING_PAGES",
    "SessionStatus",
    "SharedPrefixBatch",
    "SwapMetrics",
    "SwappedSessionRecord",
    "dequantize_kv_int4_np",
    "dequantize_kv_int8_np",
    "estimate_v5p8_291k_capacity",
    "hash_full_blocks",
    "hash_token_block",
    "quantize_kv_int4_np",
    "quantize_kv_int8_np",
]
