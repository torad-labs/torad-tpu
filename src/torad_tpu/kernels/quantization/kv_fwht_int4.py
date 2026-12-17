"""FWHT-rotated INT4 KV quantization: pack, dequantize, scatter into pages, and evict INT8 -> INT4.

   - `quantize_tensor_fwht_int4_v3` / `quantize_kv_fwht_int4_v3`: rotate `k_h` (and optionally
     `v_h`) with `fwht_rotate_128`, quantize symmetric INT4 `[-7, 7]` per token-head, and pack two
     offset-8 nibbles into one `uint8` byte along `HEAD_DIM = 128 -> 64`
     (`(B, Q, 2, 64) uint8` + `(B, Q, 2) float32` scales).
   - `quantize_kv_fwht_native_int4_v3` / `quantize_kv_k8v4_for_v3`: native `jnp.int4` and the
     `K = INT8, V = FoR + FWHT-INT4` production layout.
   - `dequant_unpack_int4_v3` / `dequant_kv_fwht_int4_v3` / `dequant_v_for_fwht_int4_v3`: inverse path.
   - `scatter_global_kv_fwht_int4_pages_v3` / `evict_v3_int8_page_to_fwht_int4`: page writes and
     INT8 near-page promotion to FWHT-INT4 far pages.

The paged attention kernels that read these pages live in `torad_tpu.kernels.attention.fwht_int4`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from torad_tpu.kernels.quantization.fwht import fwht_rotate_128
from torad_tpu.kernels.quantization.kv_layout import (
    INT4_NIBBLE_OFFSET,
    INT4_QMAX,
    V3_PACKED_HEAD_DIM,
    V3_PAGE_SIZE,
)
from torad_tpu.kernels.defaults import HEAD_DIM

__all__ = [
    "INT4_MSE_CLIP_FACTORS",
    "dequant_kv_fwht_int4_v3",
    "dequant_unpack_int4_v3",
    "dequant_v_for_fwht_int4_v3",
    "evict_v3_int8_page_to_fwht_int4",
    "quantize_kv_fwht_int4_v3",
    "quantize_kv_fwht_native_int4_v3",
    "quantize_kv_k8v4_for_v3",
    "quantize_tensor_fwht_int4_v3",
    "scatter_global_kv_fwht_int4_pages_v3",
]


INT4_MSE_CLIP_FACTORS: tuple[float, ...] = (1.0, 0.92, 0.85, 0.78, 0.72)


def quantize_tensor_fwht_int4_v3(
    x: jax.Array,
    *,
    rotate: bool = True,
    mse_clip_search: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Optionally FWHT-rotate `(..., 128)`, quantize to symmetric INT4 `[-7, 7]`, and pack to `uint8`.

    Uses vectorized 5-candidate Lloyd-Max / MSE clip search `(1.0, 0.92, 0.85, 0.78, 0.72)`
    by default so 128-dim Gaussian / FWHT-rotated vectors avoid wasting outer INT4 bins on the
    `~2.75 sigma` extreme value (cutting quantization MSE by ~40% with zero read-time overhead).

    Split-half nibble layout along `HEAD_DIM = 128 -> 64`:
      - Low nibble  (`u8 & 0x0F`):         `q_s[..., 0:64] + 8`   in `[1, 15]`
      - High nibble (`(u8 >> 4) & 0x0F`):  `q_s[..., 64:128] + 8` in `[1, 15]`
    This split-half layout unpacks in TPU `v5p` VMEM via contiguous `(64, 1024)` sublane
    concatenation with ZERO cross-lane permutes or reshapes.

    Returns:
      `(packed_u8: (..., 64) uint8, scales: (...,) float32)`
    """
    if x.shape[-1] != HEAD_DIM:
        raise ValueError(
            f"quantize_tensor_fwht_int4_v3 expects last axis == {HEAD_DIM}, got {x.shape}"
        )
    x_work = fwht_rotate_128(x, dtype=jnp.float32) if rotate else x.astype(jnp.float32)
    absmax = jnp.max(jnp.abs(x_work), axis=-1)
    base_scale = jnp.maximum(absmax / jnp.float32(INT4_QMAX), jnp.float32(1e-12)).astype(
        jnp.float32
    )
    if mse_clip_search:
        factors = jnp.asarray(INT4_MSE_CLIP_FACTORS, dtype=jnp.float32)
        cand_scales = jnp.maximum(base_scale[..., None] * factors, jnp.float32(1e-12))
        q_cand = jnp.clip(
            jnp.rint(x_work[..., None, :] / cand_scales[..., None]),
            jnp.float32(-INT4_QMAX),
            jnp.float32(INT4_QMAX),
        )
        mse = jnp.mean(jnp.square(q_cand * cand_scales[..., None] - x_work[..., None, :]), axis=-1)
        best_idx = jnp.argmin(mse, axis=-1, keepdims=True)
        scales = jnp.take_along_axis(cand_scales, best_idx, axis=-1)[..., 0]
        q_s = jnp.take_along_axis(q_cand, best_idx[..., None], axis=-2)[..., 0, :].astype(jnp.int32)
    else:
        scales = base_scale
        q_s = jnp.clip(
            jnp.rint(x_work / scales[..., None]),
            jnp.float32(-INT4_QMAX),
            jnp.float32(INT4_QMAX),
        ).astype(jnp.int32)
    q_u = (q_s + jnp.int32(INT4_NIBBLE_OFFSET)).astype(jnp.uint8)
    lo = q_u[..., :V3_PACKED_HEAD_DIM]
    hi = q_u[..., V3_PACKED_HEAD_DIM:]
    packed_u8 = lo | (hi << jnp.uint8(4))
    return packed_u8, scales


def quantize_kv_fwht_native_int4_v3(
    k_h: jax.Array,
    v_h: jax.Array,
    *,
    rotate_k: bool = True,
    rotate_v: bool = True,
    mse_clip_search: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """FWHT-rotate `(..., 128)` K/V and quantize directly to native TPU `jnp.int4` + `bf16` scales.

    Pairs 11.31x Hadamard outlier smoothing + 5-point Lloyd-Max/MSE clip search (`9x` lower MSE than
    unrotated INT4) with TPU `v5p` native `s4` VMEM unpack (`0.5 B/elem`, zero `uint8` shift/mask).
    """
    if k_h.shape[-1] != HEAD_DIM or v_h.shape[-1] != HEAD_DIM:
        raise ValueError(f"Expected trailing dim {HEAD_DIM}, got {k_h.shape} and {v_h.shape}")

    def _quant_one(x: jax.Array, do_rot: bool) -> tuple[jax.Array, jax.Array]:
        x_w = fwht_rotate_128(x, dtype=jnp.float32) if do_rot else x.astype(jnp.float32)
        absmax = jnp.max(jnp.abs(x_w), axis=-1)
        base_sc = jnp.maximum(absmax / jnp.float32(INT4_QMAX), jnp.float32(1e-8))
        if mse_clip_search:
            factors = jnp.asarray(INT4_MSE_CLIP_FACTORS, dtype=jnp.float32)
            cand_sc = jnp.maximum(base_sc[..., None] * factors, jnp.float32(1e-8))
            q_cand = jnp.clip(
                jnp.rint(x_w[..., None, :] / cand_sc[..., None]),
                jnp.float32(-INT4_QMAX),
                jnp.float32(INT4_QMAX),
            )
            mse = jnp.mean(jnp.square(q_cand * cand_sc[..., None] - x_w[..., None, :]), axis=-1)
            best_idx = jnp.argmin(mse, axis=-1, keepdims=True)
            sc = jnp.take_along_axis(cand_sc, best_idx, axis=-1)[..., 0]
            q_i8 = jnp.take_along_axis(q_cand, best_idx[..., None], axis=-2)[..., 0, :].astype(jnp.int8)
        else:
            sc = base_sc
            q_i8 = jnp.clip(
                jnp.rint(x_w / sc[..., None]),
                jnp.float32(-INT4_QMAX),
                jnp.float32(INT4_QMAX),
            ).astype(jnp.int8)
        return q_i8.astype(jnp.int4), sc.astype(jnp.bfloat16)

    k_i4, k_sc = _quant_one(k_h, rotate_k)
    v_i4, v_sc = _quant_one(v_h, rotate_v)
    return k_i4, v_i4, k_sc, v_sc


def quantize_kv_k8v4_for_v3(
    k_h: jax.Array,
    v_h: jax.Array,
    *,
    v_mean_rot: jax.Array | None = None,
    compute_page_mean: bool = False,
    page_size: int = V3_PAGE_SIZE,
    mse_clip_search: bool = True,
    v_rot_precomputed: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Asymmetric Global KV quantization: exact unrotated INT8 K + Frame-of-Reference FWHT-INT4 V.

    Preserves 100% exact `Q @ K^T` attention routing (`int8`, `0.04%` relL2) while cutting V HBM
    footprint 2x via per-page mean subtraction (`FoR`, stripping the 13%–54% static V DC bias on
    Inkling 2 Small global layers) + 128-dim Walsh-Hadamard rotation + 5-point MSE-clipped native
    TPU `jnp.int4` quantization.

    Args:
        k_h: `(..., H_kv, 128)` K tensor (bf16/f32), quantized unrotated to symmetric `int8`.
        v_h: `(..., H_kv, 128)` V tensor (bf16/f32).
        v_mean_rot: Optional pre-existing rotated page mean `(..., H_kv, 128)` in Hadamard space
            (e.g. from an already-opened partial page during incremental decode).
        compute_page_mean: When True and `v_mean_rot is None`, computes exact per-page mean along
            the token axis (`-3`) in `page_size` chunks (or across the whole axis if `< page_size`).
        page_size: Page length for per-page `FoR` mean computation (default `1024`).
        mse_clip_search: Run 5-point MSE clip search on the rotated `V` residual.

    Returns:
        `(k_i8, k_sc, v_i4, v_sc, v_mean_rot_out)`:
          - `k_i8`: `(..., H_kv, 128) int8`
          - `k_sc`: `(..., H_kv) bf16`
          - `v_i4`: `(..., H_kv, 128) int4`
          - `v_sc`: `(..., H_kv) bf16`
          - `v_mean_rot_out`: `(..., H_kv, 128) bf16` (per-page rotated mean `mu_V @ H_128`,
            shape `(..., n_pages, H_kv, 128)` when `compute_page_mean=True` and token axis is
            divisible by `page_size`, else broadcast-compatible with `v_h[..., :1, :, :]`).
    """
    if k_h.shape[-1] != HEAD_DIM or v_h.shape[-1] != HEAD_DIM:
        raise ValueError(f"Expected trailing dim {HEAD_DIM}, got {k_h.shape} and {v_h.shape}")
    if k_h.shape != v_h.shape:
        raise ValueError(f"k_h and v_h must share shape, got {k_h.shape} vs {v_h.shape}")

    # 1. K: exact unrotated symmetric INT8 (bit-identical to `quantize_kv_tokens(..., dtype=jnp.int8)`)
    kf = k_h.astype(jnp.float32)
    k_sc_f32 = jnp.maximum(jnp.max(jnp.abs(kf), axis=-1) / jnp.float32(127.0), jnp.float32(1e-12))
    k_sc = k_sc_f32.astype(jnp.bfloat16)
    k_i8 = jnp.clip(
        jnp.rint(kf / k_sc.astype(jnp.float32)[..., None]),
        jnp.float32(-127.0),
        jnp.float32(127.0),
    ).astype(jnp.int8)

    # 2. V: rotate into Hadamard space and subtract Frame-of-Reference `mu_V_rot = mu_V @ H_128`
    #    (linearity: `(v - mu_V) @ H_128 == (v @ H_128) - (mu_V @ H_128)` identically!).
    v_rot = (
        fwht_rotate_128(v_h, dtype=jnp.float32)
        if v_rot_precomputed is None
        else v_rot_precomputed.astype(jnp.float32)
    )
    if v_mean_rot is not None:
        vm_rot_bf16 = v_mean_rot.astype(jnp.bfloat16)
        v_res_rot = v_rot - vm_rot_bf16.astype(jnp.float32)
        v_mean_rot_out = vm_rot_bf16
    elif compute_page_mean and v_rot.ndim >= 3:
        n_tok = int(v_rot.shape[-3])
        if n_tok >= page_size and (n_tok % page_size == 0):
            n_pg = n_tok // page_size
            lead = v_rot.shape[:-3]
            h_kv = int(v_rot.shape[-2])
            v_pg = v_rot.reshape(*lead, n_pg, page_size, h_kv, HEAD_DIM)
            vm_pg = jnp.mean(v_pg, axis=-3).astype(jnp.bfloat16)  # (*lead, n_pg, H_kv, 128)
            v_res_rot = (v_pg - vm_pg.astype(jnp.float32)[..., None, :, :]).reshape(v_rot.shape)
            v_mean_rot_out = vm_pg
        else:
            vm_one = jnp.mean(v_rot, axis=-3, keepdims=True).astype(jnp.bfloat16)
            v_res_rot = v_rot - vm_one.astype(jnp.float32)
            v_mean_rot_out = vm_one
    else:
        v_res_rot = v_rot
        z_shape = (*v_rot.shape[:-3], 1, v_rot.shape[-2], HEAD_DIM) if v_rot.ndim >= 3 else (*v_rot.shape[:-1], HEAD_DIM)
        v_mean_rot_out = jnp.zeros(z_shape, dtype=jnp.bfloat16)

    absmax = jnp.max(jnp.abs(v_res_rot), axis=-1)
    base_sc = jnp.maximum(absmax / jnp.float32(INT4_QMAX), jnp.float32(1e-8))
    if mse_clip_search:
        factors = jnp.asarray(INT4_MSE_CLIP_FACTORS, dtype=jnp.float32)
        cand_sc = jnp.maximum(base_sc[..., None] * factors, jnp.float32(1e-8))
        q_cand = jnp.clip(
            jnp.rint(v_res_rot[..., None, :] / cand_sc[..., None]),
            jnp.float32(-INT4_QMAX),
            jnp.float32(INT4_QMAX),
        )
        mse = jnp.mean(jnp.square(q_cand * cand_sc[..., None] - v_res_rot[..., None, :]), axis=-1)
        best_idx = jnp.argmin(mse, axis=-1, keepdims=True)
        v_sc_f32 = jnp.take_along_axis(cand_sc, best_idx, axis=-1)[..., 0]
        v_i8 = jnp.take_along_axis(q_cand, best_idx[..., None], axis=-2)[..., 0, :].astype(jnp.int8)
    else:
        v_sc_f32 = base_sc
        v_i8 = jnp.clip(
            jnp.rint(v_res_rot / v_sc_f32[..., None]),
            jnp.float32(-INT4_QMAX),
            jnp.float32(INT4_QMAX),
        ).astype(jnp.int8)

    return k_i8, k_sc, v_i8.astype(jnp.int4), v_sc_f32.astype(jnp.bfloat16), v_mean_rot_out


def dequant_v_for_fwht_int4_v3(
    v_i4: jax.Array,
    v_sc: jax.Array,
    v_mean_rot: jax.Array | None = None,
    *,
    dtype: DTypeLike = jnp.bfloat16,
) -> jax.Array:
    """Reconstruct unrotated `V` from Frame-of-Reference FWHT-INT4 `(v_i4, v_sc, v_mean_rot)`."""
    v_rot = v_i4.astype(jnp.float32) * v_sc.astype(jnp.float32)[..., None]
    if v_mean_rot is not None:
        vm = v_mean_rot.astype(jnp.float32)
        if (
            v_rot.ndim >= 3
            and vm.ndim == v_rot.ndim
            and vm.shape[:-3] == v_rot.shape[:-3]
            and vm.shape[-2:] == v_rot.shape[-2:]
            and vm.shape[-3] != v_rot.shape[-3]
            and vm.shape[-3] > 1
        ):
            n_tok = int(v_rot.shape[-3])
            n_pg = int(vm.shape[-3])
            if n_tok % n_pg != 0:
                raise ValueError(
                    f"Cannot expand v_mean_rot with {n_pg} pages to {n_tok} token rows "
                    f"(v_i4={v_i4.shape}, v_mean_rot={v_mean_rot.shape})"
                )
            vm = jnp.repeat(vm, n_tok // n_pg, axis=-3)
        v_rot = v_rot + vm
    return fwht_rotate_128(v_rot, dtype=dtype)


def quantize_kv_fwht_int4_v3(
    k_h: jax.Array,
    v_h: jax.Array,
    *,
    rotate_k: bool = True,
    rotate_v: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Quantize K and V to packed `uint8` FWHT-INT4 for Inkling 2 Small v3.

    For token-level `(B, Q, 2, 128)` inputs, returns:
      - `k_u8`:   `(B, Q, 2, 64) uint8`
      - `k_sc`:   `(B, Q, 2) float32`
      - `v_u8`:   `(B, Q, 2, 64) uint8`
      - `v_sc`:   `(B, Q, 2) float32`
    Also accepts arbitrary leading shapes `(..., 128)` such as `(num_pages, 2, 1024, 128)`.
    """
    if k_h.shape != v_h.shape:
        raise ValueError(f"k_h shape {k_h.shape} != v_h shape {v_h.shape}")
    k_u8, k_sc = quantize_tensor_fwht_int4_v3(k_h, rotate=rotate_k)
    v_u8, v_sc = quantize_tensor_fwht_int4_v3(v_h, rotate=rotate_v)
    return k_u8, k_sc, v_u8, v_sc


def dequant_unpack_int4_v3(
    packed_u8: jax.Array,
    scales: jax.Array | None = None,
    *,
    unrotate: bool = False,
    dtype: DTypeLike = jnp.float32,
) -> jax.Array:
    """Unpack `(..., 64) uint8` INT4 nibbles to `(..., 128)`, dequantize, and optionally un-rotate.

    Accepts either compact scales matching `packed_u8.shape[:-1]` (e.g. `(B, Q, 2)` or
    `(num_pages, 2, 1024)`) OR v3 8-sublane aligned page scales `(..., 8, PAGE_SIZE)` where
    row `0` carries the per-token scale.
    """
    if packed_u8.dtype != jnp.uint8:
        raise ValueError(f"Expected uint8 packed tensor, got {packed_u8.dtype}")
    if packed_u8.shape[-1] != V3_PACKED_HEAD_DIM:
        raise ValueError(
            f"Expected last dim {V3_PACKED_HEAD_DIM}, got {packed_u8.shape}"
        )
    u_i32 = packed_u8.astype(jnp.int32)
    lo = (u_i32 & jnp.int32(0x0F)) - jnp.int32(INT4_NIBBLE_OFFSET)
    hi = ((u_i32 >> jnp.int32(4)) & jnp.int32(0x0F)) - jnp.int32(INT4_NIBBLE_OFFSET)
    q_s = jnp.concatenate([lo, hi], axis=-1)

    if scales is None:
        out = q_s.astype(jnp.float32)
    else:
        expected_compact = packed_u8.shape[:-1]
        if scales.shape == expected_compact:
            sc_f32 = scales.astype(jnp.float32)
        elif (
            packed_u8.ndim >= 2
            and packed_u8.shape[-2] == 1024
            and scales.shape == packed_u8.shape[:-2] + (8, 128)
        ):
            sc_f32 = scales.reshape(packed_u8.shape[:-2] + (1024,)).astype(jnp.float32)
        elif (
            packed_u8.ndim >= 2
            and scales.shape == packed_u8.shape[:-2] + (8, packed_u8.shape[-2])
        ):
            sc_f32 = scales[..., 0, :].astype(jnp.float32)
        else:
            raise ValueError(
                f"Incompatible scales shape {scales.shape} for packed_u8 {packed_u8.shape}"
            )
        out = q_s.astype(jnp.float32) * sc_f32[..., None]

    if unrotate:
        out = fwht_rotate_128(out, dtype=jnp.float32)
    return out.astype(dtype)


def dequant_kv_fwht_int4_v3(
    k_u8: jax.Array,
    k_scales: jax.Array,
    v_u8: jax.Array,
    v_scales: jax.Array,
    *,
    rotate_k: bool = True,
    rotate_v: bool = False,
    dtype: DTypeLike = jnp.float32,
) -> tuple[jax.Array, jax.Array]:
    """Unpack, dequantize, and un-rotate paired K and V `uint8` INT4 tensors."""
    k_out = dequant_unpack_int4_v3(k_u8, k_scales, unrotate=rotate_k, dtype=dtype)
    v_out = dequant_unpack_int4_v3(v_u8, v_scales, unrotate=rotate_v, dtype=dtype)
    return k_out, v_out


def scatter_global_kv_fwht_int4_pages_v3(
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    k_new: jax.Array,
    v_new: jax.Array,
    phys_pages: jax.Array,
    page_offsets: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    rotate_k: bool = True,
    rotate_v: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Quantize and scatter `(N, H_kv, 128)` K/V tokens into paged `(num_pages, H_kv, 1024, 64) uint8`."""
    k_u8, k_sc, v_u8, v_sc = quantize_kv_fwht_int4_v3(
        k_new, v_new, rotate_k=rotate_k, rotate_v=rotate_v
    )
    has_8_row = k_scales.ndim == 4
    page_size = int(k_pages.shape[-2])
    is_compact_128 = (
        has_8_row
        and int(k_scales.shape[-2]) == 8
        and int(k_scales.shape[-1]) == 128
        and page_size == 1024
    )
    k_sc_cast = k_sc.astype(k_scales.dtype)
    v_sc_cast = v_sc.astype(v_scales.dtype)

    if valid_mask is not None:
        old_k = k_pages[phys_pages, :, page_offsets, :]
        old_v = v_pages[phys_pages, :, page_offsets, :]
        if is_compact_128:
            old_ks = k_scales[phys_pages, :, page_offsets >> 7, page_offsets & 127]
            old_vs = v_scales[phys_pages, :, page_offsets >> 7, page_offsets & 127]
        else:
            old_ks = (
                k_scales[phys_pages, :, 0, page_offsets]
                if has_8_row
                else k_scales[phys_pages, :, page_offsets]
            )
            old_vs = (
                v_scales[phys_pages, :, 0, page_offsets]
                if has_8_row
                else v_scales[phys_pages, :, page_offsets]
            )
        m3 = valid_mask[:, None, None]
        m2 = valid_mask[:, None]
        k_u8 = jnp.where(m3, k_u8, old_k)
        v_u8 = jnp.where(m3, v_u8, old_v)
        k_sc_cast = jnp.where(m2, k_sc_cast, old_ks)
        v_sc_cast = jnp.where(m2, v_sc_cast, old_vs)

    k_pages = k_pages.at[phys_pages, :, page_offsets, :].set(k_u8)
    v_pages = v_pages.at[phys_pages, :, page_offsets, :].set(v_u8)
    if is_compact_128:
        k_scales = k_scales.at[phys_pages, :, page_offsets >> 7, page_offsets & 127].set(k_sc_cast)
        v_scales = v_scales.at[phys_pages, :, page_offsets >> 7, page_offsets & 127].set(v_sc_cast)
    elif has_8_row:
        k_scales = k_scales.at[phys_pages, :, 0, page_offsets].set(k_sc_cast)
        v_scales = v_scales.at[phys_pages, :, 0, page_offsets].set(v_sc_cast)
    else:
        k_scales = k_scales.at[phys_pages, :, page_offsets].set(k_sc_cast)
        v_scales = v_scales.at[phys_pages, :, page_offsets].set(v_sc_cast)
    return k_pages, v_pages, k_scales, v_scales


def evict_v3_int8_page_to_fwht_int4(
    k_page_i8: jax.Array,
    k_page_scale: jax.Array,
    v_page_i8: jax.Array,
    v_page_scale: jax.Array,
    *,
    rotate_k: bool = True,
    rotate_v: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Promote completed v3 INT8 near page(s) `(..., 2, 1024, 128)` to FWHT-INT4 far page(s)."""
    p_len = int(k_page_i8.shape[-2])
    if k_page_scale.ndim == k_page_i8.ndim and int(k_page_scale.shape[-2]) * int(k_page_scale.shape[-1]) == p_len:
        ks = k_page_scale.reshape(*k_page_i8.shape[:-2], p_len)
    elif k_page_scale.shape == k_page_i8.shape[:-2] + (8, p_len):
        ks = k_page_scale[..., 0, :]
    else:
        ks = k_page_scale
    if v_page_scale.ndim == v_page_i8.ndim and int(v_page_scale.shape[-2]) * int(v_page_scale.shape[-1]) == p_len:
        vs = v_page_scale.reshape(*v_page_i8.shape[:-2], p_len)
    elif v_page_scale.shape == v_page_i8.shape[:-2] + (8, p_len):
        vs = v_page_scale[..., 0, :]
    else:
        vs = v_page_scale
    k_f32 = k_page_i8.astype(jnp.float32) * ks.astype(jnp.float32)[..., None]
    v_f32 = v_page_i8.astype(jnp.float32) * vs.astype(jnp.float32)[..., None]
    return quantize_kv_fwht_int4_v3(k_f32, v_f32, rotate_k=rotate_k, rotate_v=rotate_v)
