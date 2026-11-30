"""Fused INT8 Attention Mega-GEMM (`qkv_mega_int8_pallas`) & Zero-Temp Aligned Prologue.

Eliminates 240 dense matmul kernel launches per decode token across Inkling 2 Small's 48
layers on 4-chip TPU `v5p-8` (TP=4: `D=4608, 12Q/2KV, head_dim=128, d_rel=16, W=4`) while
cutting attention projection weight HBM3 reads by ~2x via symmetric per-output-channel INT8:

  1. **Local SWA Layers (40/48, shared `x_q == x_k == x_v`)**:
       - Fuses all 6 separate matmuls (`W_q: 1536`, `W_gate: 1536`, `W_k: 256`, `W_v: 256`,
         `W_r: 192`, `W_sink: 12` -> `3,788` cols, padded to `3,840 = 30 * 128 = 15 * 256`)
         into ONE `qkv_mega_int8_pallas` launch (`6 -> 1`, saving `5 * 40 = 200` launches/step)
         that reads `x_q (M, 4608)` ONCE instead of 6 times!
       - Places all 128-col-aligned head projections (`q, gate, k, v`) first so every large
         output slice begins and ends on an exact 128-lane TPU hardware tile boundary.

  2. **Global Layers (8/48, separate `x_q, x_k, x_v` from 3-query Block AttnRes)**:
       - Query side fuses 4 separate matmuls (`W_q: 1536`, `W_gate: 1536`, `W_r: 192`,
         `W_sink: 12` -> `3,276` cols, padded to `3,328 = 26 * 128 = 13 * 256`) into ONE
         `qkv_mega_int8_pallas` launch (`4 -> 1`, saving `3 * 8 = 24` launches/step).
       - K+dk (`W_k: 256`, `W_dk: 8` -> `264`, padded to `384 = 3 * 128`) and V+dv
         (`W_v: 256`, `W_dv: 8` -> `264`, padded to `384 = 3 * 128`) fuse `2 -> 1` each
         (saving `2 * 8 = 16` launches/step).
       - Total across 48 layers: `200 + 24 + 16 = 240` fewer kernel launches per decode token!
       - Every fused shape compiles with `temp_bytes == 0` on TPU `v5p` AOT at `M=16`.

  3. **Zero-Padding-Copy Aligned Attention Prologue (`attn_prologue_aligned_pallas`)**:
       - Accepts pre-converted, 8-row-aligned `float32` prologue weights (`wk, wv: (8, 128)`,
         `q_scale: (16, 128)`, `r_scale: (16, 16)`) and uses a dedicated 1-prefetch static
         kernel when `dk is None and dv is None` (local layers), eliminating all weight-pad,
         f32-cast, and dummy zero-buffer temp allocations in Mosaic `v5p` AOT.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.kernels.attn_prologue import _attn_prologue_kernel
from models.inkling2_small.kernels.compressed_weights import dense_int8_linear_pallas
from models.inkling2_small.ref.compressed_weights import (
    QuantizedDenseInt8,
    dense_int8_linear_ref,
    quantize_dense_int8,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    LOG_SCALING_ALPHA,
    LOG_SCALING_N_FLOOR,
    Q_HEADS_PER_CHIP,
    QK_L2_CLIP_THRESHOLD,
    REL_L2_CLIP_THRESHOLD,
    RMS_NORM_EPS,
    SCONV_KERNEL_SIZE,
)

# ---------------------------------------------------------------------------
# Alignment & Inkling 2 Small TP=4 column constants
# ---------------------------------------------------------------------------
MEGA_COL_ALIGN = 128

LOCAL_QKV_MEGA_RAW_COLS = (
    Q_HEADS_PER_CHIP * HEAD_DIM      # 1536 (W_q)
    + Q_HEADS_PER_CHIP * HEAD_DIM    # 1536 (W_gate)
    + KV_HEADS_PER_CHIP * HEAD_DIM   #  256 (W_k)
    + KV_HEADS_PER_CHIP * HEAD_DIM   #  256 (W_v)
    + Q_HEADS_PER_CHIP * D_REL       #  192 (W_r)
    + Q_HEADS_PER_CHIP               #   12 (W_sink)
)  # 3,788
LOCAL_QKV_MEGA_PADDED_COLS = 3840    # 30 * 128 = 15 * 256

GLOBAL_Q_MEGA_RAW_COLS = (
    Q_HEADS_PER_CHIP * HEAD_DIM      # 1536 (W_q)
    + Q_HEADS_PER_CHIP * HEAD_DIM    # 1536 (W_gate)
    + Q_HEADS_PER_CHIP * D_REL       #  192 (W_r)
    + Q_HEADS_PER_CHIP               #   12 (W_sink)
)  # 3,276
GLOBAL_Q_MEGA_PADDED_COLS = 3328     # 26 * 128 = 13 * 256

GLOBAL_KV_DYN_RAW_COLS = (
    KV_HEADS_PER_CHIP * HEAD_DIM     #  256 (W_k or W_v)
    + KV_HEADS_PER_CHIP * SCONV_KERNEL_SIZE  # 8 (W_dk or W_dv)
)  # 264
GLOBAL_KV_DYN_PADDED_COLS = 384      # 3 * 128


def align_cols_up(n_cols: int, align: int = MEGA_COL_ALIGN) -> int:
    """Round column count `n_cols` up to the next multiple of `align` (default 128)."""
    if n_cols <= 0:
        raise ValueError(f"n_cols must be positive, got {n_cols}")
    if align <= 0:
        raise ValueError(f"align must be positive, got {align}")
    return ((n_cols + align - 1) // align) * align


# ---------------------------------------------------------------------------
# Column-layout descriptors (pure Python metadata, never passed as JAX leaves)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MegaQKVLayout:
    """Exact column boundaries inside a fused INT8 attention Mega-GEMM weight matrix."""

    is_local: bool
    q_slice: tuple[int, int]
    gate_slice: tuple[int, int]
    k_slice: tuple[int, int] | None
    v_slice: tuple[int, int] | None
    r_slice: tuple[int, int]
    sink_slice: tuple[int, int]
    raw_cols: int
    padded_cols: int


@dataclass(frozen=True)
class GlobalKVDynLayout:
    """Exact column boundaries inside a global K+dk or V+dv fused INT8 Mega-GEMM."""

    kv_slice: tuple[int, int]
    dyn_slice: tuple[int, int]
    raw_cols: int
    padded_cols: int


def local_qkv_mega_layout(
    *,
    h_q: int = Q_HEADS_PER_CHIP,
    h_kv: int = KV_HEADS_PER_CHIP,
    head_dim: int = HEAD_DIM,
    d_rel: int = D_REL,
    align_cols: int = MEGA_COL_ALIGN,
) -> MegaQKVLayout:
    """Column layout for local 6-in-1 Mega-GEMM: `[W_q, W_gate, W_k, W_v, W_r, W_sink]`."""
    c0 = 0
    c1 = c0 + h_q * head_dim       # q
    c2 = c1 + h_q * head_dim       # gate
    c3 = c2 + h_kv * head_dim      # k
    c4 = c3 + h_kv * head_dim      # v
    c5 = c4 + h_q * d_rel          # r
    c6 = c5 + h_q                  # sink
    return MegaQKVLayout(
        is_local=True,
        q_slice=(c0, c1),
        gate_slice=(c1, c2),
        k_slice=(c2, c3),
        v_slice=(c3, c4),
        r_slice=(c4, c5),
        sink_slice=(c5, c6),
        raw_cols=c6,
        padded_cols=align_cols_up(c6, align_cols),
    )


def global_q_mega_layout(
    *,
    h_q: int = Q_HEADS_PER_CHIP,
    head_dim: int = HEAD_DIM,
    d_rel: int = D_REL,
    align_cols: int = MEGA_COL_ALIGN,
) -> MegaQKVLayout:
    """Column layout for global 4-in-1 query Mega-GEMM: `[W_q, W_gate, W_r, W_sink]`."""
    c0 = 0
    c1 = c0 + h_q * head_dim       # q
    c2 = c1 + h_q * head_dim       # gate
    c3 = c2 + h_q * d_rel          # r
    c4 = c3 + h_q                  # sink
    return MegaQKVLayout(
        is_local=False,
        q_slice=(c0, c1),
        gate_slice=(c1, c2),
        k_slice=None,
        v_slice=None,
        r_slice=(c2, c3),
        sink_slice=(c3, c4),
        raw_cols=c4,
        padded_cols=align_cols_up(c4, align_cols),
    )


def global_kv_dyn_mega_layout(
    *,
    h_kv: int = KV_HEADS_PER_CHIP,
    head_dim: int = HEAD_DIM,
    sconv_w: int = SCONV_KERNEL_SIZE,
    align_cols: int = MEGA_COL_ALIGN,
) -> GlobalKVDynLayout:
    """Column layout for global 2-in-1 K+dk or V+dv Mega-GEMM: `[W_kv, W_dyn]`."""
    c0 = 0
    c1 = c0 + h_kv * head_dim
    c2 = c1 + h_kv * sconv_w
    return GlobalKVDynLayout(
        kv_slice=(c0, c1),
        dyn_slice=(c1, c2),
        raw_cols=c2,
        padded_cols=align_cols_up(c2, align_cols),
    )


# ---------------------------------------------------------------------------
# Pure-JAX PyTree weight containers (array leaves only -> AOT / shard_map safe)
# ---------------------------------------------------------------------------
class PackedMegaQKVInt8(NamedTuple):
    """Fused symmetric per-output-channel INT8 weight `(K, N_fused)` + FP32 scales `(N_fused,)`."""

    w_i8: jax.Array    # (K, N_fused) int8
    scales: jax.Array  # (N_fused,) float32


class AlignedPrologueWeights(NamedTuple):
    """Pre-converted, 8-row-padded FP32 weights for zero-padding-copy `attn_prologue_aligned_pallas`."""

    wk_aligned: jax.Array       # (ceil(W * H_kv / 8) * 8, head_dim) float32 -> (8, 128) at TP=4
    wv_aligned: jax.Array       # (ceil(W * H_kv / 8) * 8, head_dim) float32 -> (8, 128) at TP=4
    q_scale_aligned: jax.Array  # (ceil(H_q / 8) * 8, head_dim) float32      -> (16, 128) at TP=4
    r_scale_aligned: jax.Array  # (ceil(H_q / 8) * 8, d_rel) float32         -> (16, 16)  at TP=4


# ---------------------------------------------------------------------------
# Weight packing & quantization helpers
# ---------------------------------------------------------------------------
def _to_f32_2d(w: jax.Array | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix {name}, got shape {arr.shape}")
    return arr


def pack_dense_int8_padded(
    weight: jax.Array | np.ndarray,
    *,
    align_cols: int = MEGA_COL_ALIGN,
) -> QuantizedDenseInt8:
    """Pad output columns of `(K, N)` to a multiple of `align_cols` and quantize to INT8.

    Trailing zero columns quantize cleanly to `w_i8 = 0, scale = 1.0` (exact zero output,
    NaN-free), enabling zero-temp TPU tiling for non-128-aligned shapes like TP=4 `lm_head`
    (`50,256 -> 50,304`).
    """
    arr = _to_f32_2d(weight, "weight")
    k, n = arr.shape
    n_pad = align_cols_up(n, align_cols)
    if n_pad > n:
        arr = np.pad(arr, ((0, 0), (0, n_pad - n)), mode="constant", constant_values=0.0)
    return quantize_dense_int8(arr)


def pack_qkv_mega_int8(
    w_q: jax.Array | np.ndarray,
    w_r: jax.Array | np.ndarray,
    w_gate: jax.Array | np.ndarray,
    w_sink: jax.Array | np.ndarray,
    w_k: jax.Array | np.ndarray | None = None,
    w_v: jax.Array | np.ndarray | None = None,
    *,
    align_cols: int = MEGA_COL_ALIGN,
) -> PackedMegaQKVInt8:
    """Pack and symmetric-INT8 quantize all attention projections sharing `x_q` into ONE matrix.

    - Local layers (`w_k` and `w_v` provided): concatenates `[W_q, W_gate, W_k, W_v, W_r, W_sink]`
      (`3,788 -> 3,840` cols on Inkling 2 Small TP=4, 6 matmuls -> 1).
    - Global layers (`w_k is None` and `w_v is None`): concatenates `[W_q, W_gate, W_r, W_sink]`
      (`3,276 -> 3,328` cols on Inkling 2 Small TP=4, 4 matmuls -> 1).

    All 128-col-aligned matrices (`W_q`, `W_gate`, and local `W_k`, `W_v`) are placed first
    so their output slices stay strictly 128-lane tile-aligned. Trailing padding columns are
    zero-filled (`w_i8 = 0, scale = 1.0`).
    """
    if (w_k is None) != (w_v is None):
        raise ValueError("Pass either both (w_k, w_v) for local layers or neither for global layers")

    wq = _to_f32_2d(w_q, "w_q")
    wr = _to_f32_2d(w_r, "w_r")
    wg = _to_f32_2d(w_gate, "w_gate")
    ws = _to_f32_2d(w_sink, "w_sink")
    k_dim = wq.shape[0]

    parts = [wq, wg]
    if w_k is not None and w_v is not None:
        wk = _to_f32_2d(w_k, "w_k")
        wv = _to_f32_2d(w_v, "w_v")
        parts.extend([wk, wv])
    parts.extend([wr, ws])

    for idx, p in enumerate(parts):
        if p.shape[0] != k_dim:
            raise ValueError(
                f"Input K-dim mismatch at projection {idx}: expected K={k_dim}, got {p.shape[0]}"
            )

    fused = np.concatenate(parts, axis=1)
    n_pad = align_cols_up(fused.shape[1], align_cols)
    if n_pad > fused.shape[1]:
        fused = np.pad(
            fused, ((0, 0), (0, n_pad - fused.shape[1])), mode="constant", constant_values=0.0
        )

    q = quantize_dense_int8(fused)
    return PackedMegaQKVInt8(w_i8=q.w_i8, scales=q.scales)


def pack_global_kv_dyn_mega_int8(
    w_kv: jax.Array | np.ndarray,
    w_dyn: jax.Array | np.ndarray,
    *,
    align_cols: int = MEGA_COL_ALIGN,
) -> PackedMegaQKVInt8:
    """Pack and INT8-quantize global `[W_k, W_dk]` or `[W_v, W_dv]` into ONE `(K, 384)` matrix."""
    wkv = _to_f32_2d(w_kv, "w_kv")
    wdyn = _to_f32_2d(w_dyn, "w_dyn")
    if wkv.shape[0] != wdyn.shape[0]:
        raise ValueError(f"K mismatch between w_kv ({wkv.shape[0]}) and w_dyn ({wdyn.shape[0]})")
    fused = np.concatenate([wkv, wdyn], axis=1)
    n_pad = align_cols_up(fused.shape[1], align_cols)
    if n_pad > fused.shape[1]:
        fused = np.pad(
            fused, ((0, 0), (0, n_pad - fused.shape[1])), mode="constant", constant_values=0.0
        )
    q = quantize_dense_int8(fused)
    return PackedMegaQKVInt8(w_i8=q.w_i8, scales=q.scales)


def prepare_aligned_prologue_weights(
    wk: jax.Array | np.ndarray,       # (W, H_kv, head_dim)
    wv: jax.Array | np.ndarray,       # (W, H_kv, head_dim)
    q_scale: jax.Array | np.ndarray,  # (H_q, head_dim)
    r_scale: jax.Array | np.ndarray,  # (H_q, d_rel)
) -> AlignedPrologueWeights:
    """Pre-convert and 8-row-align prologue weights in FP32 ONCE at model load time."""
    w, h_kv, head_dim = wk.shape
    h_q, q_hd = q_scale.shape
    r_hq, d_rel = r_scale.shape
    if wv.shape != (w, h_kv, head_dim):
        raise ValueError(f"wv shape {wv.shape} != wk shape {wk.shape}")
    if q_hd != head_dim or r_hq != h_q:
        raise ValueError(
            f"Incompatible scale shapes: q_scale={q_scale.shape}, r_scale={r_scale.shape}, "
            f"head_dim={head_dim}"
        )

    wk_rows = w * h_kv
    wk_pad = (8 - (wk_rows % 8)) % 8
    wk_2d = jnp.asarray(wk, dtype=jnp.float32).reshape(wk_rows, head_dim)
    wv_2d = jnp.asarray(wv, dtype=jnp.float32).reshape(wk_rows, head_dim)
    if wk_pad:
        wk_2d = jnp.pad(wk_2d, ((0, wk_pad), (0, 0)))
        wv_2d = jnp.pad(wv_2d, ((0, wk_pad), (0, 0)))

    h_q_pad = ((h_q + 7) // 8) * 8
    qs_2d = jnp.asarray(q_scale, dtype=jnp.float32)
    rs_2d = jnp.asarray(r_scale, dtype=jnp.float32)
    if h_q_pad > h_q:
        qs_2d = jnp.pad(qs_2d, ((0, h_q_pad - h_q), (0, 0)))
        rs_2d = jnp.pad(rs_2d, ((0, h_q_pad - h_q), (0, 0)))

    return AlignedPrologueWeights(
        wk_aligned=wk_2d,
        wv_aligned=wv_2d,
        q_scale_aligned=qs_2d,
        r_scale_aligned=rs_2d,
    )


# ---------------------------------------------------------------------------
# Fused INT8 Mega-GEMM execution & zero-overhead output slicers
# ---------------------------------------------------------------------------
def qkv_mega_int8_ref(
    x: jax.Array,           # (M, K) bf16
    w_i8: jax.Array,        # (K, N_fused) int8
    scales: jax.Array,      # (N_fused,) f32
    *,
    out_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Pure-JAX reference for fused INT8 Attention Mega-GEMM."""
    return dense_int8_linear_ref(x, w_i8, scales, out_dtype=out_dtype)


def qkv_mega_int8_pallas(
    x: jax.Array,           # (M, K) bf16
    w_i8: jax.Array,        # (K, N_fused) int8
    scales: jax.Array,      # (N_fused,) f32
    *,
    bm: int = 16,
    bn: int | None = None,
    bk: int | None = None,
    out_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Launch ONE double-buffered Pallas TPU v5p INT8 Mega-GEMM for all attention projections.

    Reads `x (M, 4608)` ONCE from HBM3 instead of 4-6 separate times and compiles with
    `temp_bytes == 0` on TPU `v5p` AOT for both local (`4608 -> 3840`, `bn=256, bk=512`),
    global query (`4608 -> 3328`, `bn=256, bk=512`), and global K+dk / V+dv (`4608 -> 384`,
    `bn=128, bk=512`) whenever `M % bm == 0`.
    """
    return dense_int8_linear_pallas(
        x,
        w_i8,
        scales,
        bm=bm,
        bn=bn,
        bk=bk,
        out_dtype=out_dtype,
    )


def split_local_qkv_mega(
    mega_out: jax.Array,  # (B, N_fused >= 3788) bf16 or f32
    *,
    h_q: int = Q_HEADS_PER_CHIP,
    h_kv: int = KV_HEADS_PER_CHIP,
    head_dim: int = HEAD_DIM,
    d_rel: int = D_REL,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-overhead slicer for local 6-in-1 Mega-GEMM output.

    Returns `(q_raw, r_raw, gate, sinks, k_raw, v_raw)`:
      - `q_raw`: `(B, h_q, head_dim)` bf16
      - `r_raw`: `(B, h_q, d_rel)` bf16
      - `gate`:  `(B, h_q, head_dim)` bf16
      - `sinks`: `(B, h_q)` float32
      - `k_raw`: `(B, h_kv, head_dim)` bf16
      - `v_raw`: `(B, h_kv, head_dim)` bf16
    """
    if mega_out.ndim != 2:
        raise ValueError(f"Expected 2D mega_out (B, N_fused), got {mega_out.shape}")
    layout = local_qkv_mega_layout(h_q=h_q, h_kv=h_kv, head_dim=head_dim, d_rel=d_rel)
    if mega_out.shape[1] < layout.raw_cols:
        raise ValueError(
            f"mega_out has {mega_out.shape[1]} cols < required {layout.raw_cols} cols"
        )
    b_sz = mega_out.shape[0]
    q0, q1 = layout.q_slice
    g0, g1 = layout.gate_slice
    assert layout.k_slice is not None and layout.v_slice is not None
    k0, k1 = layout.k_slice
    v0, v1 = layout.v_slice
    r0, r1 = layout.r_slice
    s0, s1 = layout.sink_slice

    q_raw = mega_out[:, q0:q1].astype(jnp.bfloat16).reshape(b_sz, h_q, head_dim)
    gate = mega_out[:, g0:g1].astype(jnp.bfloat16).reshape(b_sz, h_q, head_dim)
    k_raw = mega_out[:, k0:k1].astype(jnp.bfloat16).reshape(b_sz, h_kv, head_dim)
    v_raw = mega_out[:, v0:v1].astype(jnp.bfloat16).reshape(b_sz, h_kv, head_dim)
    r_raw = mega_out[:, r0:r1].astype(jnp.bfloat16).reshape(b_sz, h_q, d_rel)
    sinks = mega_out[:, s0:s1].astype(jnp.float32)
    return q_raw, r_raw, gate, sinks, k_raw, v_raw


def split_global_q_mega(
    mega_out: jax.Array,  # (B, N_fused >= 3276) bf16 or f32
    *,
    h_q: int = Q_HEADS_PER_CHIP,
    head_dim: int = HEAD_DIM,
    d_rel: int = D_REL,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-overhead slicer for global 4-in-1 query Mega-GEMM output.

    Returns `(q_raw, r_raw, gate, sinks)`:
      - `q_raw`: `(B, h_q, head_dim)` bf16
      - `r_raw`: `(B, h_q, d_rel)` bf16
      - `gate`:  `(B, h_q, head_dim)` bf16
      - `sinks`: `(B, h_q)` float32
    """
    if mega_out.ndim != 2:
        raise ValueError(f"Expected 2D mega_out (B, N_fused), got {mega_out.shape}")
    layout = global_q_mega_layout(h_q=h_q, head_dim=head_dim, d_rel=d_rel)
    if mega_out.shape[1] < layout.raw_cols:
        raise ValueError(
            f"mega_out has {mega_out.shape[1]} cols < required {layout.raw_cols} cols"
        )
    b_sz = mega_out.shape[0]
    q0, q1 = layout.q_slice
    g0, g1 = layout.gate_slice
    r0, r1 = layout.r_slice
    s0, s1 = layout.sink_slice

    q_raw = mega_out[:, q0:q1].astype(jnp.bfloat16).reshape(b_sz, h_q, head_dim)
    gate = mega_out[:, g0:g1].astype(jnp.bfloat16).reshape(b_sz, h_q, head_dim)
    r_raw = mega_out[:, r0:r1].astype(jnp.bfloat16).reshape(b_sz, h_q, d_rel)
    sinks = mega_out[:, s0:s1].astype(jnp.float32)
    return q_raw, r_raw, gate, sinks


def split_global_kv_dyn_mega(
    mega_out: jax.Array,  # (B, N_fused >= 264) bf16 or f32
    *,
    h_kv: int = KV_HEADS_PER_CHIP,
    head_dim: int = HEAD_DIM,
    sconv_w: int = SCONV_KERNEL_SIZE,
) -> tuple[jax.Array, jax.Array]:
    """Zero-overhead slicer for global 2-in-1 K+dk or V+dv Mega-GEMM output.

    Returns `(kv_raw (B, h_kv, head_dim) bf16, dyn (B, h_kv, sconv_w) bf16)`.
    """
    if mega_out.ndim != 2:
        raise ValueError(f"Expected 2D mega_out (B, N_fused), got {mega_out.shape}")
    layout = global_kv_dyn_mega_layout(h_kv=h_kv, head_dim=head_dim, sconv_w=sconv_w)
    if mega_out.shape[1] < layout.raw_cols:
        raise ValueError(
            f"mega_out has {mega_out.shape[1]} cols < required {layout.raw_cols} cols"
        )
    b_sz = mega_out.shape[0]
    kv0, kv1 = layout.kv_slice
    d0, d1 = layout.dyn_slice
    kv_raw = mega_out[:, kv0:kv1].astype(jnp.bfloat16).reshape(b_sz, h_kv, head_dim)
    dyn = mega_out[:, d0:d1].astype(jnp.bfloat16).reshape(b_sz, h_kv, sconv_w)
    return kv_raw, dyn


# ---------------------------------------------------------------------------
# Zero-temp-weight-padding aligned Attention Prologue Pallas wrapper
# ---------------------------------------------------------------------------
def _attn_prologue_static_aligned_kernel(
    pos_smem,
    q_ref,
    r_ref,
    k_ref,
    v_ref,
    state_k_ref,
    state_v_ref,
    wk_ref,
    wv_ref,
    q_scale_ref,
    r_scale_ref,
    q_out_ref,
    r_out_ref,
    k_out_ref,
    v_out_ref,
    new_state_k_ref,
    new_state_v_ref,
    *,
    bb: int,
    h_q: int,
    h_kv: int,
    w: int,
    has_tau: bool,
    qk_clip_threshold: float,
    rel_clip_threshold: float,
    eps: float,
    n_floor: int,
    alpha: float,
):
    """Static-sconv entry point (`num_scalar_prefetch=1`): zero dummy `dk/dv` buffers."""
    _attn_prologue_kernel(
        pos_smem,
        None,
        None,
        q_ref,
        r_ref,
        k_ref,
        v_ref,
        state_k_ref,
        state_v_ref,
        wk_ref,
        wv_ref,
        q_scale_ref,
        r_scale_ref,
        q_out_ref,
        r_out_ref,
        k_out_ref,
        v_out_ref,
        new_state_k_ref,
        new_state_v_ref,
        bb=bb,
        h_q=h_q,
        h_kv=h_kv,
        w=w,
        dynamic=False,
        has_tau=has_tau,
        qk_clip_threshold=qk_clip_threshold,
        rel_clip_threshold=rel_clip_threshold,
        eps=eps,
        n_floor=n_floor,
        alpha=alpha,
    )


def attn_prologue_aligned_pallas(
    q_raw: jax.Array,               # (B, H_q, D) bf16
    r_raw: jax.Array,               # (B, H_q, D_rel) bf16
    k_raw: jax.Array,               # (B, H_kv, D) bf16
    v_raw: jax.Array,               # (B, H_kv, D) bf16
    conv_state_k: jax.Array,        # (W - 1, B, H_kv, D) bf16
    conv_state_v: jax.Array,        # (W - 1, B, H_kv, D) bf16
    wk_aligned: jax.Array,          # (ceil(W*H_kv/8)*8, D) float32 -> (8, 128) at TP=4
    wv_aligned: jax.Array,          # (ceil(W*H_kv/8)*8, D) float32 -> (8, 128) at TP=4
    dk: jax.Array | None,           # (B, H_kv, W) f32/bf16 or None (static sconv)
    dv: jax.Array | None,           # (B, H_kv, W) f32/bf16 or None (static sconv)
    q_scale_aligned: jax.Array,     # (ceil(H_q/8)*8, D) float32     -> (16, 128) at TP=4
    r_scale_aligned: jax.Array,     # (ceil(H_q/8)*8, D_rel) float32 -> (16, 16)  at TP=4
    positions: jax.Array,           # (B,) int32
    *,
    has_tau: bool = False,
    qk_clip_threshold: float = QK_L2_CLIP_THRESHOLD,
    rel_clip_threshold: float = REL_L2_CLIP_THRESHOLD,
    eps: float = RMS_NORM_EPS,
    n_floor: int = LOG_SCALING_N_FLOOR,
    alpha: float = LOG_SCALING_ALPHA,
    bb: int = 16,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-weight-padding-copy Pallas TPU v5p Attention Prologue using pre-aligned FP32 weights.

    Eliminates all runtime `bf16 -> f32` casts and row-padding temp buffers on `wk`, `wv`,
    `q_scale`, `r_scale` (and skips dummy `dk`/`dv` zero allocations completely on local
    static-sconv layers via a dedicated `num_scalar_prefetch=1` grid spec).
    """
    b_orig, h_q, d = q_raw.shape
    _, h_kv, d_kv = k_raw.shape
    d_rel = r_raw.shape[-1]
    w = conv_state_k.shape[0] + 1
    if d != d_kv or d % 128 != 0:
        raise ValueError(f"Expected matching head_dim multiple of 128, got {d} vs {d_kv}")
    if conv_state_k.shape != (w - 1, b_orig, h_kv, d):
        raise ValueError(f"conv_state_k shape {conv_state_k.shape} != {(w - 1, b_orig, h_kv, d)}")
    if bb % 16 != 0:
        raise ValueError(f"bb={bb} must be a multiple of 16 for bf16 TPU tile alignment")
    dynamic = (dk is not None) and (dv is not None)
    if (dk is None) != (dv is None):
        raise ValueError("dk and dv must both be provided or both be None")

    wk_rows_pad = ((w * h_kv + 7) // 8) * 8
    h_q_pad = ((h_q + 7) // 8) * 8
    if wk_aligned.shape != (wk_rows_pad, d) or wv_aligned.shape != (wk_rows_pad, d):
        raise ValueError(
            f"Expected aligned wk/wv shape {(wk_rows_pad, d)}, "
            f"got wk={wk_aligned.shape}, wv={wv_aligned.shape}"
        )
    if q_scale_aligned.shape != (h_q_pad, d) or r_scale_aligned.shape != (h_q_pad, d_rel):
        raise ValueError(
            f"Expected aligned q_scale {(h_q_pad, d)} & r_scale {(h_q_pad, d_rel)}, "
            f"got {q_scale_aligned.shape} & {r_scale_aligned.shape}"
        )

    wk_2d = wk_aligned if wk_aligned.dtype == jnp.float32 else wk_aligned.astype(jnp.float32)
    wv_2d = wv_aligned if wv_aligned.dtype == jnp.float32 else wv_aligned.astype(jnp.float32)
    qs_pad = (
        q_scale_aligned
        if q_scale_aligned.dtype == jnp.float32
        else q_scale_aligned.astype(jnp.float32)
    )
    rs_pad = (
        r_scale_aligned
        if r_scale_aligned.dtype == jnp.float32
        else r_scale_aligned.astype(jnp.float32)
    )

    pad_b = (bb - (b_orig % bb)) % bb
    b_pad = b_orig + pad_b
    if pad_b:
        q_raw = jnp.pad(q_raw, ((0, pad_b), (0, 0), (0, 0)))
        r_raw = jnp.pad(r_raw, ((0, pad_b), (0, 0), (0, 0)))
        k_raw = jnp.pad(k_raw, ((0, pad_b), (0, 0), (0, 0)))
        v_raw = jnp.pad(v_raw, ((0, pad_b), (0, 0), (0, 0)))
        conv_state_k = jnp.pad(conv_state_k, ((0, 0), (0, pad_b), (0, 0), (0, 0)))
        conv_state_v = jnp.pad(conv_state_v, ((0, 0), (0, pad_b), (0, 0), (0, 0)))
        positions = jnp.pad(positions, ((0, pad_b),))
        if dynamic:
            assert dk is not None and dv is not None
            dk = jnp.pad(dk, ((0, pad_b), (0, 0), (0, 0)))
            dv = jnp.pad(dv, ((0, pad_b), (0, 0), (0, 0)))

    q_2d = q_raw.reshape(b_pad * h_q, d)
    r_2d = r_raw.reshape(b_pad * h_q, d_rel)
    k_2d = k_raw.reshape(b_pad * h_kv, d)
    v_2d = v_raw.reshape(b_pad * h_kv, d)
    sk_3d = conv_state_k.reshape(w - 1, b_pad * h_kv, d)
    sv_3d = conv_state_v.reshape(w - 1, b_pad * h_kv, d)
    pos_i32 = positions if positions.dtype == jnp.int32 else positions.astype(jnp.int32)

    num_b_tiles = b_pad // bb
    in_specs = [
        pl.BlockSpec((bb * h_q, d), lambda bt, *_: (bt, 0)),
        pl.BlockSpec((bb * h_q, d_rel), lambda bt, *_: (bt, 0)),
        pl.BlockSpec((bb * h_kv, d), lambda bt, *_: (bt, 0)),
        pl.BlockSpec((bb * h_kv, d), lambda bt, *_: (bt, 0)),
        pl.BlockSpec((w - 1, bb * h_kv, d), lambda bt, *_: (0, bt, 0)),
        pl.BlockSpec((w - 1, bb * h_kv, d), lambda bt, *_: (0, bt, 0)),
        pl.BlockSpec((wk_rows_pad, d), lambda bt, *_: (0, 0)),
        pl.BlockSpec((wk_rows_pad, d), lambda bt, *_: (0, 0)),
        pl.BlockSpec((h_q_pad, d), lambda bt, *_: (0, 0)),
        pl.BlockSpec((h_q_pad, d_rel), lambda bt, *_: (0, 0)),
    ]
    out_specs = [
        pl.BlockSpec((bb * h_q, d), lambda bt, *_: (bt, 0)),
        pl.BlockSpec((bb * h_q, d_rel), lambda bt, *_: (bt, 0)),
        pl.BlockSpec((bb * h_kv, d), lambda bt, *_: (bt, 0)),
        pl.BlockSpec((bb * h_kv, d), lambda bt, *_: (bt, 0)),
        pl.BlockSpec((w - 1, bb * h_kv, d), lambda bt, *_: (0, bt, 0)),
        pl.BlockSpec((w - 1, bb * h_kv, d), lambda bt, *_: (0, bt, 0)),
    ]
    out_shape = [
        jax.ShapeDtypeStruct((b_pad * h_q, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_pad * h_q, d_rel), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_pad * h_kv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_pad * h_kv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((w - 1, b_pad * h_kv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((w - 1, b_pad * h_kv, d), jnp.bfloat16),
    ]

    if dynamic:
        assert dk is not None and dv is not None
        dk_f32 = dk if dk.dtype == jnp.float32 else dk.astype(jnp.float32)
        dv_f32 = dv if dv.dtype == jnp.float32 else dv.astype(jnp.float32)
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(num_b_tiles,),
            in_specs=in_specs,
            out_specs=out_specs,
        )
        kernel_fn = functools.partial(
            _attn_prologue_kernel,
            bb=bb,
            h_q=h_q,
            h_kv=h_kv,
            w=w,
            dynamic=True,
            has_tau=has_tau,
            qk_clip_threshold=qk_clip_threshold,
            rel_clip_threshold=rel_clip_threshold,
            eps=eps,
            n_floor=n_floor,
            alpha=alpha,
        )
        call_args = (
            pos_i32,
            dk_f32,
            dv_f32,
            q_2d,
            r_2d,
            k_2d,
            v_2d,
            sk_3d,
            sv_3d,
            wk_2d,
            wv_2d,
            qs_pad,
            rs_pad,
        )
        name = "inkling2_v5p_attn_prologue_aligned_dyn"
    else:
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_b_tiles,),
            in_specs=in_specs,
            out_specs=out_specs,
        )
        kernel_fn = functools.partial(
            _attn_prologue_static_aligned_kernel,
            bb=bb,
            h_q=h_q,
            h_kv=h_kv,
            w=w,
            has_tau=has_tau,
            qk_clip_threshold=qk_clip_threshold,
            rel_clip_threshold=rel_clip_threshold,
            eps=eps,
            n_floor=n_floor,
            alpha=alpha,
        )
        call_args = (
            pos_i32,
            q_2d,
            r_2d,
            k_2d,
            v_2d,
            sk_3d,
            sv_3d,
            wk_2d,
            wv_2d,
            qs_pad,
            rs_pad,
        )
        name = "inkling2_v5p_attn_prologue_aligned_static"

    q_o, r_o, k_o, v_o, nsk, nsv = pl.pallas_call(
        kernel_fn,
        out_shape=out_shape,
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
        ),
        name=name,
    )(*call_args)

    q_out = q_o.reshape(b_pad, h_q, d)[:b_orig]
    r_out = r_o.reshape(b_pad, h_q, d_rel)[:b_orig]
    k_out = k_o.reshape(b_pad, h_kv, d)[:b_orig]
    v_out = v_o.reshape(b_pad, h_kv, d)[:b_orig]
    new_sk = nsk.reshape(w - 1, b_pad, h_kv, d)[:, :b_orig]
    new_sv = nsv.reshape(w - 1, b_pad, h_kv, d)[:, :b_orig]
    return q_out, r_out, k_out, v_out, new_sk, new_sv


__all__ = [
    "AlignedPrologueWeights",
    "GLOBAL_KV_DYN_PADDED_COLS",
    "GLOBAL_KV_DYN_RAW_COLS",
    "GLOBAL_Q_MEGA_PADDED_COLS",
    "GLOBAL_Q_MEGA_RAW_COLS",
    "GlobalKVDynLayout",
    "LOCAL_QKV_MEGA_PADDED_COLS",
    "LOCAL_QKV_MEGA_RAW_COLS",
    "MEGA_COL_ALIGN",
    "MegaQKVLayout",
    "PackedMegaQKVInt8",
    "align_cols_up",
    "attn_prologue_aligned_pallas",
    "global_kv_dyn_mega_layout",
    "global_q_mega_layout",
    "local_qkv_mega_layout",
    "pack_dense_int8_padded",
    "pack_global_kv_dyn_mega_int8",
    "pack_qkv_mega_int8",
    "prepare_aligned_prologue_weights",
    "qkv_mega_int8_pallas",
    "qkv_mega_int8_ref",
    "split_global_kv_dyn_mega",
    "split_global_q_mega",
    "split_local_qkv_mega",
]
