"""Pure-JAX reference & helpers for FWHT-Rotated INT4 KV & Adaptive Near/Far Attention.

Implements TPU v5p-native FWHT-rotated symmetric per-token INT4 paged KV cache and
Lever #4 Adaptive Near-INT8 / Far-FWHT-INT4 global decode for Inkling 2 Small
(TP=4: 12 Q / 2 KV heads, GQA=6, D=128, d_rel=16, rel_extent=1024, page_size=128):

  1. Exact Orthogonal Sylvester Walsh-Hadamard Transform (`H_128`):
       - `hadamard_matrix(128)` matches `attn_prep_fwht<128>` in `attn-prep.cu`:
         symmetric (`H == H^T`), orthogonal & involutory (`H @ H^T == I`), entries
         `+-1 / sqrt(128)`.
       - Spreading channel outliers uniformly across all 128 dims shrinks the per-token
         crest factor before 4-bit quantization while preserving `Q @ K^T` and `P @ V`
         exactly (`(Q @ H) @ (K @ H)^T = Q @ K^T`, `(P @ (V @ H)) @ H = P @ V`).

  2. TPU v5p-Native 4-Bit Paged KV Cache Layout (Zero Padding, 3.765x vs BF16):
       - `k_cache_i4`, `v_cache_i4`: `(num_pages, H_kv, 16, 128)` `uint32`
         Exact 2 x 4096 B = 8,192 B TPU hardware tiles per page per KV head.
         Packs 8 signed 4-bit nibbles (`q in [-7, 7]` stored as `q + 8 in [1, 15]`,
         full representable range `[-8, 7] -> [0, 15]`) per `uint32` along the 128-token
         page axis:
           * Band 0 (rows 0..7, 8 sublanes): tokens 0..63 (`nibble j in 0..7` holds
             tokens `8*j .. 8*j+7` at bit shift `4*j`).
           * Band 1 (rows 8..15, 8 sublanes): tokens 64..127 (`nibble j in 0..7` holds
             tokens `64 + 8*j .. 64 + 8*j+7` at bit shift `4*j`).
       - `k_scales`, `v_scales`: `(num_pages, H_kv, 128)` `float32` (`512 B/page`,
         zero-padding XLA tiling `T(H_kv, 128)`).
       - Total KV HBM3 bytes/token/KV-head (K+V):
           * BF16:       512 B (1.000x)
           * INT8:       264 B (1.939x)
           * K8V4:       200 B (2.560x; ~0.90 GiB/chip per 291K session)
           * FWHT-INT4:  136 B (3.765x; ~0.60 GiB/chip per 291K session -> ~35-42
             concurrent 291K Claude Code sessions in 4x v5p HBM3).

  3. Lever #4 Adaptive Near-INT8 / Far-FWHT-INT4 Eviction:
       - `evict_int8_page_to_fwht_int4(...)` promotes a completed 128-token INT8 near
         page to a FWHT-rotated INT4 far page once it ages past `dist >= 1024`.

Also exposes `/maxkernel` entry points (`computation`, `get_inputs`).
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.ref.kv_int8_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
    dequantize_kv_int8,
    gather_paged_kv_int8_for_seq,
    quantize_kv_int8,
    rel_paged_decode_int8_ref,
)
from models.inkling2_small.ref.rel_paged_attention import (
    NUM_NEAR_PAGES,
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    apply_gate_sink,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.ref.splitk_far_attention import (
    ALLOWED_NUM_SPLITS,
    choose_num_splits,
    splitk_merge_gate_sink_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)

INT4_QUANT_MAX = 7.0
INT4_ZERO_OFFSET = 8
INT4_BANDS = 2
INT4_SUBLANES = 8
INT4_NIBBLES_PER_U32 = 8
INT4_PACKED_ROWS = INT4_BANDS * INT4_SUBLANES  # 16 (2 x 4096 B TPU hardware tiles)

# Per token, per KV head, for K+V combined:
#   INT4+f32 scale per tensor: (128 / 2) + 4 = 68 B -> 136 B for K+V
#   K8V4+f32 scales:           (128 + 4) + (64 + 4) = 200 B for K+V
INT4_KV_BYTES_PER_HEAD_TOKEN = 2 * (HEAD_DIM // 2 + 4)  # 136 B
K8V4_KV_BYTES_PER_HEAD_TOKEN = (HEAD_DIM + 4) + (HEAD_DIM // 2 + 4)  # 200 B
INT4_KV_COMPRESSION_RATIO = BF16_KV_BYTES_PER_HEAD_TOKEN / INT4_KV_BYTES_PER_HEAD_TOKEN
K8V4_KV_COMPRESSION_RATIO = BF16_KV_BYTES_PER_HEAD_TOKEN / K8V4_KV_BYTES_PER_HEAD_TOKEN


# ===========================================================================
# 1. Exact Orthogonal Sylvester Walsh-Hadamard Transform (matches attn-prep.cu)
# ===========================================================================
@functools.lru_cache(maxsize=8)
def _sylvester_hadamard_sign_np(n: int) -> np.ndarray:
    """Build exact unnormalized Sylvester Hadamard sign matrix (+1/-1) in float64.

    Matches `attn_prep_fwht<N>` in `torad-llama.cpp/ggml/src/ggml-cuda/attn-prep.cu`:
    at each butterfly stride `h = 1, 2, ..., N/2`, the low index takes `x + y` and the
    high index takes `x - y`, yielding `H[i, j] = (-1)^popcount(i & j)`.
    """
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size n must be a positive power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    h.setflags(write=False)
    return h


def hadamard_sign_matrix(
    n: int = HEAD_DIM,
    *,
    dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Unnormalized Sylvester Hadamard sign matrix `S_n` with exact `+-1` entries.

    Every entry is bit-exact in `bfloat16`, allowing exact MXU rotation via
    `(x @ S_n) * (1 / sqrt(n))` with zero `bfloat16` rounding error on `1/sqrt(n)`.
    """
    return jnp.asarray(_sylvester_hadamard_sign_np(n), dtype=dtype)


def hadamard_matrix(
    n: int = HEAD_DIM,
    *,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Exact normalized symmetric orthogonal Sylvester Walsh-Hadamard matrix `H_n`.

    Satisfies `H_n == H_n.T`, `H_n @ H_n.T == I_n`, entries `+-1 / sqrt(n)`, matching
    `attn_prep_fwht<n>` in `torad-llama.cpp/ggml/src/ggml-cuda/attn-prep.cu`.
    """
    h = _sylvester_hadamard_sign_np(n) / math.sqrt(float(n))
    return jnp.asarray(h, dtype=dtype)


def fwht_rotate(x: jax.Array, *, dtype: jnp.dtype | None = None) -> jax.Array:
    """Apply normalized Sylvester FWHT along the last axis: `x @ H_D`."""
    d = x.shape[-1]
    out_dtype = x.dtype if dtype is None else dtype
    h_f32 = hadamard_matrix(d, dtype=jnp.float32)
    y = jnp.matmul(x.astype(jnp.float32), h_f32)
    return y.astype(out_dtype)


# ===========================================================================
# 2. TPU v5p-Native 4-Bit Packing, Unpacking, Scattering & INT8->INT4 Eviction
# ===========================================================================
def _quantize_symmetric_int4_unsigned(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-token symmetric INT4 quantization along last axis.

    Maps `q = clip(round(x / scale), -7, 7)` and stores `q + 8 in [1, 15]` as `uint32`
    with `scale = max(|x|) / 7.0` (clamping zero/subnormal underflow to `1.0`).
    """
    x_f32 = x.astype(jnp.float32)
    absmax = jnp.max(jnp.abs(x_f32), axis=-1)
    raw_scale = absmax / jnp.float32(INT4_QUANT_MAX)
    scale = jnp.where(raw_scale > jnp.float32(0.0), raw_scale, jnp.float32(1.0))
    q_s = jnp.clip(
        jnp.round(x_f32 / scale[..., None]),
        jnp.float32(-INT4_QUANT_MAX),
        jnp.float32(INT4_QUANT_MAX),
    ).astype(jnp.int32)
    q_u = (q_s + jnp.int32(INT4_ZERO_OFFSET)).astype(jnp.uint32)
    return q_u, scale.astype(jnp.float32)


def pack_tensor_int4(
    x: jax.Array,
    *,
    rotate: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Optionally FWHT-rotate, quantize, and pack `(..., 128, 128)` into `(..., 16, 128)` u32.

    Packing layout along the 128-token page axis (`t in 0..127`):
      - `band = t // 64` in `{0, 1}`
      - `nibble j = (t % 64) // 8` in `0..7` (bit shift `4 * j`)
      - `sublane r = t % 8` in `0..7`
      - packed row = `band * 8 + r` in `0..15`
    """
    if x.ndim < 2 or x.shape[-2] != PAGE_SIZE or x.shape[-1] != HEAD_DIM:
        raise ValueError(
            f"Expected shape (..., {PAGE_SIZE}, {HEAD_DIM}), got {x.shape}"
        )
    leading = x.shape[:-2]
    x_work = fwht_rotate(x, dtype=jnp.float32) if rotate else x.astype(jnp.float32)
    q_u, scales = _quantize_symmetric_int4_unsigned(x_work)  # (..., 128, 128) u32, (..., 128) f32

    # (..., 2 bands, 8 nibbles, 8 sublanes, 128)
    q_bands = q_u.reshape(*leading, INT4_BANDS, INT4_NIBBLES_PER_U32, INT4_SUBLANES, HEAD_DIM)
    q4 = jnp.zeros((*leading, INT4_BANDS, INT4_SUBLANES, HEAD_DIM), dtype=jnp.uint32)
    for j in range(INT4_NIBBLES_PER_U32):
        q4 = q4 | (q_bands[..., j, :, :] << jnp.uint32(4 * j))
    return q4.reshape(*leading, INT4_PACKED_ROWS, HEAD_DIM), scales


def unpack_int4_nibbles_ref(q4: jax.Array) -> jax.Array:
    """Unpack `(..., 16, 128)` uint32 packed KV pages into signed `int32` `(..., 128, 128)`."""
    if q4.ndim < 2 or q4.shape[-2] != INT4_PACKED_ROWS or q4.shape[-1] != HEAD_DIM:
        raise ValueError(
            f"Expected packed shape (..., {INT4_PACKED_ROWS}, {HEAD_DIM}), got {q4.shape}"
        )
    if q4.dtype != jnp.uint32:
        raise ValueError(f"Expected uint32 packed tensor, got {q4.dtype}")
    leading = q4.shape[:-2]
    q4_bands = q4.reshape(*leading, INT4_BANDS, INT4_SUBLANES, HEAD_DIM)
    shifts = (jnp.arange(INT4_NIBBLES_PER_U32, dtype=jnp.uint32) * jnp.uint32(4))
    shift_shape = (1,) * len(leading) + (1, INT4_NIBBLES_PER_U32, 1, 1)
    q_u = (q4_bands[..., :, None, :, :] >> shifts.reshape(shift_shape)) & jnp.uint32(0xF)
    q_s = q_u.astype(jnp.int32) - jnp.int32(INT4_ZERO_OFFSET)
    return q_s.reshape(*leading, PAGE_SIZE, HEAD_DIM)


def unpack_tensor_int4_ref(
    q4: jax.Array,
    scales: jax.Array,
    *,
    unrotate: bool = True,
) -> jax.Array:
    """Unpack and FP32-dequantize `(..., 16, 128)` u32 + `(..., 128)` f32 -> `(..., 128, 128)` f32."""
    expected_scale_shape = q4.shape[:-2] + (PAGE_SIZE,)
    if scales.shape != expected_scale_shape:
        raise ValueError(f"Expected scales shape {expected_scale_shape}, got {scales.shape}")
    q_s = unpack_int4_nibbles_ref(q4).astype(jnp.float32)
    deq = q_s * scales.astype(jnp.float32)[..., None]
    if unrotate:
        deq = fwht_rotate(deq, dtype=jnp.float32)
    return deq


def quantize_pack_kv_int4(
    k_bf16: jax.Array,
    v_bf16: jax.Array,
    *,
    rotate_k: bool = True,
    rotate_v: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """FWHT-rotate (optional), quantize, and pack paged K/V into TPU v5p-native INT4 caches.

    Accepts `(..., 128, 128)` K and V (e.g., `(num_pages, H_kv, 128, 128)` or single page
    `(H_kv, 128, 128)`). Returns:
      `(k_cache_i4 (..., 16, 128) u32, k_scales (..., 128) f32,
        v_cache_i4 (..., 16, 128) u32, v_scales (..., 128) f32)`.
    """
    if k_bf16.shape != v_bf16.shape:
        raise ValueError(f"k shape {k_bf16.shape} != v shape {v_bf16.shape}")
    k_i4, k_scales = pack_tensor_int4(k_bf16, rotate=rotate_k)
    v_i4, v_scales = pack_tensor_int4(v_bf16, rotate=rotate_v)
    return k_i4, k_scales, v_i4, v_scales


def unpack_kv_int4_ref(
    k_cache_i4: jax.Array,
    k_scales: jax.Array,
    v_cache_i4: jax.Array,
    v_scales: jax.Array,
    *,
    rotate_k: bool = True,
    rotate_v: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Unpack and FP32-dequantize (and un-rotate if rotated) packed INT4 K/V caches."""
    k_f32 = unpack_tensor_int4_ref(k_cache_i4, k_scales, unrotate=rotate_k)
    v_f32 = unpack_tensor_int4_ref(v_cache_i4, v_scales, unrotate=rotate_v)
    return k_f32, v_f32


def scatter_page_kv_int4(
    k_cache_i4: jax.Array,                       # (num_pages, H_kv, 16, 128) uint32
    k_scales: jax.Array,                         # (num_pages, H_kv, 128) float32
    v_cache_i4: jax.Array,                       # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,                         # (num_pages, H_kv, 128) float32
    k_new: jax.Array,                            # (B, H_kv, 128) OR (P, H_kv, 128, 128) OR (P, H_kv, 16, 128) u32
    v_new: jax.Array,                            # matches k_new
    block_tables: jax.Array | None = None,       # (B, max_pages) int32
    positions: jax.Array | None = None,          # (B,) int32 token positions
    *,
    rotate_k: bool = True,
    rotate_v: bool = True,
    k_new_scales: jax.Array | None = None,       # optional (P, H_kv, 128) f32 for pre-packed pages
    v_new_scales: jax.Array | None = None,       # optional (P, H_kv, 128) f32 for pre-packed pages
    phys_pages: jax.Array | None = None,         # optional (P,) int32 direct physical page indices
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pack full 128-token pages OR update single token slots inside packed INT4 KV caches.

    Supports three clean call modes:
      1. Single-token decode update: `k_new, v_new` of shape `(B, H_kv, 128)` (bf16/f32),
         `block_tables (B, max_pages)`, `positions (B,)` -> bit-exact nibble RMW at
         `(phys_page, :, packed_row, :)` and scale write at `(phys_page, :, pos % 128)`.
      2. Full-page pack + scatter: `k_new, v_new` of shape `(P, H_kv, 128, 128)` (bf16/f32)
         -> packs full 128-token pages and writes to `phys_pages` (or
         `block_tables[arange(P), positions // 128]`).
      3. Pre-packed page scatter (e.g., direct from `evict_int8_page_to_fwht_int4`):
         `k_new, v_new` of shape `(P, H_kv, 16, 128)` `uint32` with `k_new_scales`,
         `v_new_scales` of shape `(P, H_kv, 128)` `float32`.
    """
    if k_new.shape != v_new.shape:
        raise ValueError(f"k_new shape {k_new.shape} != v_new shape {v_new.shape}")
    h_kv = k_cache_i4.shape[1]

    # Mode 1: Single-token decode update inside packed pages
    if k_new.ndim == 3:
        if k_new.shape[1] != h_kv or k_new.shape[2] != HEAD_DIM:
            raise ValueError(
                f"Expected single-token k_new shape (B, {h_kv}, {HEAD_DIM}), got {k_new.shape}"
            )
        if block_tables is None or positions is None:
            raise ValueError("Single-token scatter requires block_tables and positions")
        b_sz = k_new.shape[0]
        k_work = fwht_rotate(k_new, dtype=jnp.float32) if rotate_k else k_new.astype(jnp.float32)
        v_work = fwht_rotate(v_new, dtype=jnp.float32) if rotate_v else v_new.astype(jnp.float32)
        k_qu, k_sc = _quantize_symmetric_int4_unsigned(k_work)  # (B, H_kv, 128) u32, (B, H_kv) f32
        v_qu, v_sc = _quantize_symmetric_int4_unsigned(v_work)

        positions_i32 = positions.astype(jnp.int32)
        logical_pages = positions_i32 // PAGE_SIZE
        offsets = positions_i32 % PAGE_SIZE
        batch_idx = jnp.arange(b_sz, dtype=jnp.int32)
        target_phys = block_tables[batch_idx, logical_pages]  # (B,) int32
        head_idx = jnp.arange(h_kv, dtype=jnp.int32)

        band = offsets >> 6
        nibble = (offsets >> 3) & 7
        sublane = offsets & 7
        packed_row = band * INT4_SUBLANES + sublane  # (B,) in 0..15
        shift = (nibble * 4).astype(jnp.uint32)      # (B,) in {0,4,...,28}
        clear_mask = ~(jnp.uint32(0xF) << shift)[:, None, None]

        old_k = k_cache_i4[target_phys[:, None], head_idx[None, :], packed_row[:, None], :]
        old_v = v_cache_i4[target_phys[:, None], head_idx[None, :], packed_row[:, None], :]
        upd_k = (old_k & clear_mask) | (k_qu << shift[:, None, None])
        upd_v = (old_v & clear_mask) | (v_qu << shift[:, None, None])

        new_k_cache = k_cache_i4.at[
            target_phys[:, None], head_idx[None, :], packed_row[:, None], :
        ].set(upd_k)
        new_k_scales = k_scales.at[
            target_phys[:, None], head_idx[None, :], offsets[:, None]
        ].set(k_sc)
        new_v_cache = v_cache_i4.at[
            target_phys[:, None], head_idx[None, :], packed_row[:, None], :
        ].set(upd_v)
        new_v_scales = v_scales.at[
            target_phys[:, None], head_idx[None, :], offsets[:, None]
        ].set(v_sc)
        return new_k_cache, new_k_scales, new_v_cache, new_v_scales

    # Modes 2 & 3: Full-page scatter
    if k_new.ndim == 4:
        num_write = k_new.shape[0]
        if k_new.shape[1] != h_kv or k_new.shape[3] != HEAD_DIM:
            raise ValueError(
                f"Expected page shape (P, {h_kv}, {PAGE_SIZE}|{INT4_PACKED_ROWS}, {HEAD_DIM}), "
                f"got {k_new.shape}"
            )
        if k_new.shape[2] == PAGE_SIZE:
            k_pack, k_sc_pack, v_pack, v_sc_pack = quantize_pack_kv_int4(
                k_new, v_new, rotate_k=rotate_k, rotate_v=rotate_v
            )
        elif k_new.shape[2] == INT4_PACKED_ROWS and k_new.dtype == jnp.uint32:
            if k_new_scales is None or v_new_scales is None:
                raise ValueError(
                    "Pre-packed uint32 pages require both k_new_scales and v_new_scales"
                )
            k_pack = k_new
            v_pack = v_new
            k_sc_pack = k_new_scales.astype(jnp.float32)
            v_sc_pack = v_new_scales.astype(jnp.float32)
        else:
            raise ValueError(
                f"Unsupported full-page k_new shape/dtype: {k_new.shape}, {k_new.dtype}"
            )

        if phys_pages is not None:
            target_phys = phys_pages.astype(jnp.int32)
        elif block_tables is not None and positions is not None:
            logical_pages = positions.astype(jnp.int32) // PAGE_SIZE
            target_phys = block_tables[jnp.arange(num_write, dtype=jnp.int32), logical_pages]
        else:
            raise ValueError(
                "Full-page scatter requires either phys_pages or (block_tables, positions)"
            )

        new_k_cache = k_cache_i4.at[target_phys].set(k_pack)
        new_k_scales = k_scales.at[target_phys].set(k_sc_pack)
        new_v_cache = v_cache_i4.at[target_phys].set(v_pack)
        new_v_scales = v_scales.at[target_phys].set(v_sc_pack)
        return new_k_cache, new_k_scales, new_v_cache, new_v_scales

    raise ValueError(f"Expected k_new ndim 3 or 4, got {k_new.shape}")


def evict_int8_page_to_fwht_int4(
    k_page_i8: jax.Array,      # (..., 128, 128) int8
    k_page_scale: jax.Array,   # (..., 128) float32
    v_page_i8: jax.Array,      # (..., 128, 128) int8
    v_page_scale: jax.Array,   # (..., 128) float32
    *,
    rotate_k: bool = True,
    rotate_v: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Lever #4 eviction: promote completed INT8 near page(s) to FWHT-rotated INT4 far page(s).

    Accepts single page `(H_kv, 128, 128)`, batched pages `(P, H_kv, 128, 128)`, or a single
    head `(128, 128)` in symmetric INT8 + FP32 per-token scales. Dequantizes to FP32, applies
    exact Sylvester `H_128` rotation (when enabled), and packs to `(..., 16, 128)` `uint32` +
    `(..., 128)` `float32` scales.
    """
    k_f32, v_f32 = dequantize_kv_int8(k_page_i8, k_page_scale, v_page_i8, v_page_scale)
    return quantize_pack_kv_int4(k_f32, v_f32, rotate_k=rotate_k, rotate_v=rotate_v)


def evict_v_int8_page_to_fwht_int4(
    v_page_i8: jax.Array,      # (..., 128, 128) int8
    v_page_scale: jax.Array,   # (..., 128) float32
    *,
    rotate_v: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Promote completed INT8 V page(s) to FWHT-INT4 for K8V4 mode (K remains INT8)."""
    v_f32 = v_page_i8.astype(jnp.float32) * v_page_scale.astype(jnp.float32)[..., None]
    return pack_tensor_int4(v_f32, rotate=rotate_v)


# ===========================================================================
# 3. Pure-JAX FP32 References (Near FWHT-INT4, Split-K Far INT4/K8V4, Adaptive)
# ===========================================================================
def gather_paged_kv_int4_for_seq(
    k_cache_i4: jax.Array,   # (num_pages, H_kv, 16, 128) uint32
    k_scales: jax.Array,     # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,   # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,     # (num_pages, H_kv, 128) f32
    block_table: jax.Array,  # (max_pages,) int32
    *,
    rotate_k: bool = True,
    rotate_v: bool = True,
    valid_mask: jax.Array | None = None,  # optional (max_pages * 128,) bool to zero NaN scales
) -> tuple[jax.Array, jax.Array]:
    """Gather, unpack, dequantize, and un-rotate contiguous `(max_pages * 128, H_kv, 128)` K/V."""
    h_kv = k_cache_i4.shape[1]
    k_nib = unpack_int4_nibbles_ref(k_cache_i4[block_table]).astype(jnp.float32)
    v_nib = unpack_int4_nibbles_ref(v_cache_i4[block_table]).astype(jnp.float32)
    ks_blk = k_scales[block_table].astype(jnp.float32)
    vs_blk = v_scales[block_table].astype(jnp.float32)

    if valid_mask is not None:
        vm = valid_mask.reshape(block_table.shape[0], 1, PAGE_SIZE)
        ks_blk = jnp.where(vm, ks_blk, jnp.float32(0.0))
        vs_blk = jnp.where(vm, vs_blk, jnp.float32(0.0))

    k_blk = k_nib * ks_blk[..., None]
    v_blk = v_nib * vs_blk[..., None]
    if rotate_k:
        k_blk = fwht_rotate(k_blk, dtype=jnp.float32)
    if rotate_v:
        v_blk = fwht_rotate(v_blk, dtype=jnp.float32)

    k_seq = jnp.transpose(k_blk, (0, 2, 1, 3)).reshape(-1, h_kv, HEAD_DIM)
    v_seq = jnp.transpose(v_blk, (0, 2, 1, 3)).reshape(-1, h_kv, HEAD_DIM)
    return k_seq, v_seq


def rel_paged_decode_fwht_int4_ref(
    q: jax.Array,               # (B, H_q, 128) bf16
    r: jax.Array,               # (B, H_q, 16) bf16
    rel_logits_proj: jax.Array, # (16, 1024) bf16
    k_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    gate: jax.Array | None = None,   # (B, H_q, 128) bf16
    sinks: jax.Array | None = None,  # (B, H_q) f32
    *,
    is_local: bool = True,
    apply_sink: bool = True,
    rotate_k: bool = True,
    rotate_v: bool = True,
    scale: float | None = None,
):
    """Exact pure-JAX FP32 reference for FWHT-INT4 paged decode + relative bias + sink."""
    b_sz, h_q, d = q.shape
    h_kv = k_cache_i4.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    max_len = block_tables.shape[1] * PAGE_SIZE
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)

    outs = []
    lses = []
    for b in range(b_sz):
        q_pos = seq_lens[b] - 1
        dist = q_pos - kv_positions
        in_rel = (dist >= 0) & (dist < REL_EXTENT)
        valid = in_rel if is_local else ((kv_positions >= 0) & (kv_positions <= q_pos))

        k_seq, v_seq = gather_paged_kv_int4_for_seq(
            k_cache_i4,
            k_scales,
            v_cache_i4,
            v_scales,
            block_tables[b],
            rotate_k=rotate_k,
            rotate_v=rotate_v,
            valid_mask=valid,
        )
        k_rep = jnp.repeat(k_seq, gqa, axis=1)
        v_rep = jnp.repeat(v_seq, gqa, axis=1)

        q_b = q[b].astype(jnp.float32)
        r_b = r[b].astype(jnp.float32)
        logits = jnp.einsum("hd,shd->hs", q_b, k_rep) * sm_scale

        bias_table = jnp.dot(r_b, rel_logits_proj.astype(jnp.float32))
        clamped = jnp.clip(dist, 0, REL_EXTENT - 1)
        rel_bias = jnp.where(in_rel[None, :], bias_table[:, clamped], 0.0)
        logits = jnp.where(valid[None, :], logits + rel_bias, -1e30)

        m = jnp.max(logits, axis=-1)
        exp_l = jnp.where(valid[None, :], jnp.exp(logits - m[:, None]), 0.0)
        denom = jnp.sum(exp_l, axis=-1)
        lse = m + jnp.log(denom)
        probs = exp_l / denom[:, None]
        out_b = jnp.einsum("hs,shd->hd", probs, v_rep)

        outs.append(out_b)
        lses.append(lse)

    out_all = jnp.stack(outs, axis=0)
    lse_all = jnp.stack(lses, axis=0)
    if apply_sink:
        if gate is None or sinks is None:
            raise ValueError("apply_sink=True requires both gate and sinks")
        return apply_gate_sink(out_all, gate, lse_all, sinks)
    return out_all, lse_all


def _splitk_far_from_deq_seqs(
    q_b: jax.Array,          # (H_q, D) f32
    k_seq: jax.Array,        # (max_len, H_kv, D) f32 (invalid rows zeroed)
    v_seq: jax.Array,        # (max_len, H_kv, D) f32 (invalid rows zeroed)
    seq_len: jax.Array,      # scalar int32
    *,
    gqa: int,
    num_splits: int,
    sm_scale: float,
) -> tuple[jax.Array, jax.Array]:
    """Shared FP32 Split-K far-page reduction for one sequence."""
    max_len = k_seq.shape[0]
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)
    k_rep = jnp.repeat(k_seq, gqa, axis=1)
    v_rep = jnp.repeat(v_seq, gqa, axis=1)
    logits_all = jnp.einsum("hd,shd->hs", q_b, k_rep) * sm_scale

    far_end = seq_len - 1 - REL_EXTENT
    num_far_tokens = jnp.maximum(jnp.int32(0), seq_len - REL_EXTENT)
    num_far_pages = (num_far_tokens + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_far_pages + num_splits - 1) // num_splits

    split_outs = []
    split_lses = []
    for s in range(num_splits):
        p_start_raw = s * pages_per_split
        p_end = jnp.minimum(p_start_raw + pages_per_split, num_far_pages)
        p_start = jnp.minimum(p_start_raw, p_end)
        has_part = p_start < p_end

        tok_start = p_start * PAGE_SIZE
        tok_end_excl = jnp.minimum(p_end * PAGE_SIZE, far_end + 1)
        valid = has_part & (kv_positions >= tok_start) & (kv_positions < tok_end_excl)

        logits = jnp.where(valid[None, :], logits_all, -1e30)
        m = jnp.max(logits, axis=-1)
        exp_l = jnp.where(valid[None, :], jnp.exp(logits - m[:, None]), 0.0)
        denom = jnp.sum(exp_l, axis=-1)
        safe_denom = jnp.where(has_part, denom, 1.0)
        lse_s = jnp.where(has_part, m + jnp.log(safe_denom), -jnp.inf)
        probs = jnp.where(has_part, exp_l / safe_denom[:, None], 0.0)
        out_s = jnp.einsum("hs,shd->hd", probs, v_rep)

        split_outs.append(out_s)
        split_lses.append(lse_s)

    return jnp.stack(split_outs, axis=1), jnp.stack(split_lses, axis=1)


def far_paged_decode_fwht_int4_splitk_ref(
    q: jax.Array,               # (B, H_q, 128) bf16
    k_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    num_splits: int = 1,
    rotate_k: bool = True,
    rotate_v: bool = True,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact pure-JAX FP32 Split-K reference for FWHT-INT4 far-context paged decode."""
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")
    b_sz, h_q, d = q.shape
    h_kv = k_cache_i4.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale
    max_len = block_tables.shape[1] * PAGE_SIZE
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)

    batch_outs = []
    batch_lses = []
    for b in range(b_sz):
        far_end = seq_lens[b] - 1 - REL_EXTENT
        valid_far = (kv_positions >= 0) & (kv_positions <= far_end)
        k_seq, v_seq = gather_paged_kv_int4_for_seq(
            k_cache_i4,
            k_scales,
            v_cache_i4,
            v_scales,
            block_tables[b],
            rotate_k=rotate_k,
            rotate_v=rotate_v,
            valid_mask=valid_far,
        )
        out_b, lse_b = _splitk_far_from_deq_seqs(
            q[b].astype(jnp.float32),
            k_seq,
            v_seq,
            seq_lens[b],
            gqa=gqa,
            num_splits=num_splits,
            sm_scale=sm_scale,
        )
        batch_outs.append(out_b)
        batch_lses.append(lse_b)

    return jnp.stack(batch_outs, axis=0), jnp.stack(batch_lses, axis=0)


def far_paged_decode_k8v4_splitk_ref(
    q: jax.Array,               # (B, H_q, 128) bf16
    k_cache_i8: jax.Array,      # (num_pages, H_kv, 128, 128) int8
    k_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    v_cache_i4: jax.Array,      # (num_pages, H_kv, 16, 128) uint32
    v_scales: jax.Array,        # (num_pages, H_kv, 128) f32
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    *,
    num_splits: int = 1,
    rotate_k: bool = False,
    rotate_v: bool = True,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact pure-JAX FP32 Split-K reference for Mixed INT8-K + FWHT-INT4-V far decode."""
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")
    b_sz, h_q, d = q.shape
    h_kv = k_cache_i8.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale
    max_len = block_tables.shape[1] * PAGE_SIZE
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)

    batch_outs = []
    batch_lses = []
    for b in range(b_sz):
        far_end = seq_lens[b] - 1 - REL_EXTENT
        valid_far = (kv_positions >= 0) & (kv_positions <= far_end)
        vm = valid_far.reshape(block_tables.shape[1], 1, PAGE_SIZE)

        bt = block_tables[b]
        ks_blk = jnp.where(vm, k_scales[bt].astype(jnp.float32), jnp.float32(0.0))
        k_blk = k_cache_i8[bt].astype(jnp.float32) * ks_blk[..., None]
        if rotate_k:
            k_blk = fwht_rotate(k_blk, dtype=jnp.float32)
        k_seq = jnp.transpose(k_blk, (0, 2, 1, 3)).reshape(-1, h_kv, HEAD_DIM)

        v_nib = unpack_int4_nibbles_ref(v_cache_i4[bt]).astype(jnp.float32)
        vs_blk = jnp.where(vm, v_scales[bt].astype(jnp.float32), jnp.float32(0.0))
        v_blk = v_nib * vs_blk[..., None]
        if rotate_v:
            v_blk = fwht_rotate(v_blk, dtype=jnp.float32)
        v_seq = jnp.transpose(v_blk, (0, 2, 1, 3)).reshape(-1, h_kv, HEAD_DIM)

        out_b, lse_b = _splitk_far_from_deq_seqs(
            q[b].astype(jnp.float32),
            k_seq,
            v_seq,
            seq_lens[b],
            gqa=gqa,
            num_splits=num_splits,
            sm_scale=sm_scale,
        )
        batch_outs.append(out_b)
        batch_lses.append(lse_b)

    return jnp.stack(batch_outs, axis=0), jnp.stack(batch_lses, axis=0)


def adaptive_near_int8_far_fwht_int4_decode_ref(
    q: jax.Array,
    r: jax.Array,
    rel_logits_proj: jax.Array,
    k_near_i8: jax.Array,
    k_near_scales: jax.Array,
    v_near_i8: jax.Array,
    v_near_scales: jax.Array,
    k_far_i4: jax.Array,
    k_far_scales: jax.Array,
    v_far_i4: jax.Array,
    v_far_scales: jax.Array,
    block_tables_near: jax.Array,
    seq_lens: jax.Array,
    gate: jax.Array,
    sinks: jax.Array,
    *,
    block_tables_far: jax.Array | None = None,
    num_splits: int | None = None,
    rotate_k: bool = True,
    rotate_v: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """Exact pure-JAX FP32 reference for Lever #4 Adaptive Near-INT8 / Far-FWHT-INT4 decode."""
    bt_far = block_tables_near if block_tables_far is None else block_tables_far
    b_sz = q.shape[0]
    h_kv = k_far_i4.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits(b_sz, bt_far.shape[1] * PAGE_SIZE, h_kv=h_kv)

    out_near, lse_near = rel_paged_decode_int8_ref(
        q,
        r,
        rel_logits_proj,
        k_near_i8,
        k_near_scales,
        v_near_i8,
        v_near_scales,
        block_tables_near,
        seq_lens,
        gate,
        sinks,
        is_local=True,
        apply_sink=False,
        scale=scale,
    )
    out_parts, lse_parts = far_paged_decode_fwht_int4_splitk_ref(
        q,
        k_far_i4,
        k_far_scales,
        v_far_i4,
        v_far_scales,
        bt_far,
        seq_lens,
        num_splits=num_splits,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
        scale=scale,
    )
    return splitk_merge_gate_sink_ref(out_near, lse_near, out_parts, lse_parts, gate, sinks)


def adaptive_near_int8_far_k8v4_decode_ref(
    q: jax.Array,
    r: jax.Array,
    rel_logits_proj: jax.Array,
    k_near_i8: jax.Array,
    k_near_scales: jax.Array,
    v_near_i8: jax.Array,
    v_near_scales: jax.Array,
    k_far_i8: jax.Array,
    k_far_scales: jax.Array,
    v_far_i4: jax.Array,
    v_far_scales: jax.Array,
    block_tables_near: jax.Array,
    seq_lens: jax.Array,
    gate: jax.Array,
    sinks: jax.Array,
    *,
    block_tables_far: jax.Array | None = None,
    num_splits: int | None = None,
    rotate_k: bool = False,
    rotate_v: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """Exact pure-JAX FP32 reference for Adaptive Near-INT8 / Far-K8V4 global decode."""
    bt_far = block_tables_near if block_tables_far is None else block_tables_far
    b_sz = q.shape[0]
    h_kv = k_far_i8.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits(b_sz, bt_far.shape[1] * PAGE_SIZE, h_kv=h_kv)

    out_near, lse_near = rel_paged_decode_int8_ref(
        q,
        r,
        rel_logits_proj,
        k_near_i8,
        k_near_scales,
        v_near_i8,
        v_near_scales,
        block_tables_near,
        seq_lens,
        gate,
        sinks,
        is_local=True,
        apply_sink=False,
        scale=scale,
    )
    out_parts, lse_parts = far_paged_decode_k8v4_splitk_ref(
        q,
        k_far_i8,
        k_far_scales,
        v_far_i4,
        v_far_scales,
        bt_far,
        seq_lens,
        num_splits=num_splits,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
        scale=scale,
    )
    return splitk_merge_gate_sink_ref(out_near, lse_near, out_parts, lse_parts, gate, sinks)


def global_paged_decode_fwht_int4_ref(
    q: jax.Array,
    r: jax.Array,
    rel_logits_proj: jax.Array,
    k_cache_i4: jax.Array,
    k_scales: jax.Array,
    v_cache_i4: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    gate: jax.Array,
    sinks: jax.Array,
    *,
    rotate_k: bool = True,
    rotate_v: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """Exact pure-JAX FP32 reference for pure FWHT-INT4 global decode + gate_sink."""
    return rel_paged_decode_fwht_int4_ref(
        q,
        r,
        rel_logits_proj,
        k_cache_i4,
        k_scales,
        v_cache_i4,
        v_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
        is_local=False,
        apply_sink=True,
        rotate_k=rotate_k,
        rotate_v=rotate_v,
        scale=scale,
    )


# ---------------------------------------------------------------------------
# Standard /maxkernel entry points (4-chip TPU v5p per-chip TP=4: 12Q / 2KV)
# ---------------------------------------------------------------------------
def computation(
    q,
    r,
    rel_logits_proj,
    k_near_i8,
    k_near_scales,
    v_near_i8,
    v_near_scales,
    k_far_i4,
    k_far_scales,
    v_far_i4,
    v_far_scales,
    block_tables,
    seq_lens,
    gate,
    sinks,
):
    """Default /maxkernel entrypoint: Lever #4 Adaptive Near-INT8 / Far-FWHT-INT4 global decode."""
    return adaptive_near_int8_far_fwht_int4_decode_ref(
        q,
        r,
        rel_logits_proj,
        k_near_i8,
        k_near_scales,
        v_near_i8,
        v_near_scales,
        k_far_i4,
        k_far_scales,
        v_far_i4,
        v_far_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    )


def get_inputs(batch_size: int = 4, max_pages: int = 24, seed: int = 0):
    """Realistic 4-chip TPU v5p per-chip Adaptive Near-INT8 / Far-FWHT-INT4 decode inputs."""
    rng = np.random.default_rng(seed)
    num_pages = batch_size * max_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    k_near_i8, k_near_scales, v_near_i8, v_near_scales = quantize_kv_int8(k_bf16, v_bf16)
    k_far_i4, k_far_scales, v_far_i4, v_far_scales = evict_int8_page_to_fwht_int4(
        k_near_i8, k_near_scales, v_near_i8, v_near_scales
    )
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(batch_size, max_pages),
        jnp.int32,
    )
    low = min(max_pages * PAGE_SIZE, REL_EXTENT + 1)
    seq_lens = jnp.asarray(
        rng.integers(low, max_pages * PAGE_SIZE + 1, size=(batch_size,)), jnp.int32
    )
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(batch_size, Q_HEADS_PER_CHIP)), jnp.float32
    )
    return (
        q,
        r,
        rel_proj,
        k_near_i8,
        k_near_scales,
        v_near_i8,
        v_near_scales,
        k_far_i4,
        k_far_scales,
        v_far_i4,
        v_far_scales,
        block_tables,
        seq_lens,
        gate,
        sinks,
    )


__all__ = [
    "ALLOWED_NUM_SPLITS",
    "BF16_KV_BYTES_PER_HEAD_TOKEN",
    "INT4_BANDS",
    "INT4_KV_BYTES_PER_HEAD_TOKEN",
    "INT4_KV_COMPRESSION_RATIO",
    "INT4_NIBBLES_PER_U32",
    "INT4_PACKED_ROWS",
    "INT4_QUANT_MAX",
    "INT4_SUBLANES",
    "INT4_ZERO_OFFSET",
    "INT8_KV_BYTES_PER_HEAD_TOKEN",
    "K8V4_KV_BYTES_PER_HEAD_TOKEN",
    "K8V4_KV_COMPRESSION_RATIO",
    "NUM_NEAR_PAGES",
    "PAGE_SIZE",
    "REL_PROJ_ALIGNED_COLS",
    "adaptive_near_int8_far_fwht_int4_decode_ref",
    "adaptive_near_int8_far_k8v4_decode_ref",
    "apply_gate_sink",
    "choose_num_splits",
    "computation",
    "evict_int8_page_to_fwht_int4",
    "evict_v_int8_page_to_fwht_int4",
    "far_paged_decode_fwht_int4_splitk_ref",
    "far_paged_decode_k8v4_splitk_ref",
    "fwht_rotate",
    "gather_paged_kv_int4_for_seq",
    "gather_paged_kv_int8_for_seq",
    "get_inputs",
    "global_paged_decode_fwht_int4_ref",
    "hadamard_matrix",
    "hadamard_sign_matrix",
    "pack_tensor_int4",
    "prepare_rel_proj_rev_padded",
    "quantize_pack_kv_int4",
    "rel_paged_decode_fwht_int4_ref",
    "scatter_page_kv_int4",
    "splitk_merge_gate_sink_ref",
    "unpack_int4_nibbles_ref",
    "unpack_kv_int4_ref",
    "unpack_tensor_int4_ref",
]
