"""Pallas TPU v5p kernels for Lever #1 weight compression:
  1. `moe_4bit_down_g32_pallas`: Exact 4.50-bpw MoE Down Projection (`G=32`, packed u32
     bf16 scales, zero half-tile padding, fused FP32 `router_weights` epilogue).
  2. `dense_int8_linear_pallas`: Double-buffered per-output-channel symmetric INT8 Dense
     Linear (`W_i8: (K, N) int8`, `scales: (N,) f32`, bit-exact `int8 -> bf16`, deferred
     FP32 epilogue scaling with zero `(K, N)` dequant multiplies).

Both kernels align strictly to TPU v5p's 4096-byte hardware tiles and compile through
Mosaic `v5p` AOT with `temp_bytes == 0` across all real Inkling 2 Small TP=4 / EP=4 shapes.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.ref.compressed_weights import (
    G32_GROUPS_PER_TILE,
    K_TILE,
    SCALE_PAIR_BLOCK_N,
)


# ---------------------------------------------------------------------------
# 1. Exact 4.50-bpw MoE Down Projection (G=32 with packed u32 bf16 scales)
# ---------------------------------------------------------------------------
def _unpack_scales_u32_f32_vmem(sc_u32: jax.Array) -> jax.Array:
    """Unpack `(8, bn // 2)` uint32 -> `(8, bn)` float32 directly in VMEM.

    Uses pure 32-bit VPU shifts/masks + `uint32 -> float32` bitcasts (zero 16-bit bitcasts,
    zero `tpu.reshape`, zero interleave):
      - `lo_f32 = bitcast_f32(sc_u32 << 16)` -> cols `0..127` of each 256-col block
      - `hi_f32 = bitcast_f32(sc_u32 & 0xFFFF0000)` -> cols `128..255`
    """
    half_bn = sc_u32.shape[1]
    lo_f32 = jax.lax.bitcast_convert_type(sc_u32 << jnp.uint32(16), jnp.float32)
    hi_f32 = jax.lax.bitcast_convert_type(sc_u32 & jnp.uint32(0xFFFF0000), jnp.float32)

    num_b256 = half_bn // 128
    if num_b256 == 1:
        return jnp.concatenate([lo_f32, hi_f32], axis=1)
    parts = []
    for sb in range(num_b256):
        s0 = sb * 128
        s1 = s0 + 128
        parts.append(lo_f32[:, s0:s1])
        parts.append(hi_f32[:, s0:s1])
    return jnp.concatenate(parts, axis=1)


def _unpack_scales_u32_vmem(sc_u32: jax.Array) -> jax.Array:
    """Unpack `(8, bn // 2)` uint32 -> `(8, bn)` bfloat16 directly in VMEM."""
    return _unpack_scales_u32_f32_vmem(sc_u32).astype(jnp.bfloat16)


def _dot_tile_4bit_g32_vmem(
    x_tile: jax.Array,  # (M, 256) bfloat16
    q4_32: jax.Array,   # (32, bn) uint32 (4 bands x 8 sublanes; 8 nibbles per u32)
    sc_u32: jax.Array,  # (8, bn // 2) uint32 (G = 32 -> 8 scale rows, 2 bf16 cols/u32)
) -> jax.Array:
    """Unpack and dot one `(256, bn)` 4.50-bpw tile with post-dot FP32 K-group scaling."""
    scales_8_f32 = _unpack_scales_u32_f32_vmem(sc_u32)  # (8, bn) float32
    acc = None
    for band in range(4):
        q_band = q4_32[band * 8 : (band + 1) * 8, :]  # (8, bn) uint32
        for g_in_band in range(2):
            g = band * 2 + g_in_band
            chunks = []
            for sub in range(4):
                j = g_in_band * 4 + sub
                if j == 0:
                    q_u = q_band & jnp.uint32(0xF)
                else:
                    q_u = (q_band >> jnp.uint32(4 * j)) & jnp.uint32(0xF)
                q_s = q_u.astype(jnp.int32) - jnp.int32(8)
                chunks.append(q_s.astype(jnp.bfloat16))
            q_g = jnp.concatenate(chunks, axis=0)   # (32, bn) bfloat16
            x_g = x_tile[:, g * 32 : (g + 1) * 32]  # (M, 32) bfloat16
            scale_g = scales_8_f32[g : g + 1, :]    # (1, bn) float32
            partial = jnp.dot(x_g, q_g, preferred_element_type=jnp.float32) * scale_g
            acc = partial if acc is None else (acc + partial)
    return acc


def _unpack_tile_4bit_g32_vmem(
    q4_32: jax.Array,   # (32, bn) uint32 (4 bands x 8 sublanes; 8 nibbles per u32)
    sc_u32: jax.Array,  # (8, bn // 2) uint32 (G = 32 -> 8 scale rows, 2 bf16 cols/u32)
) -> jax.Array:
    """Branchless VPU unpack of one `(256, bn)` 4.50-bpw weight tile directly in VMEM."""
    scales_8 = _unpack_scales_u32_vmem(sc_u32)  # (8, bn) bfloat16
    bn = scales_8.shape[1]
    chunks = []
    for band in range(4):
        q_band = q4_32[band * 8 : (band + 1) * 8, :]  # (8, bn) uint32
        for g_in_band in range(2):
            g = band * 2 + g_in_band
            scale_g = jnp.broadcast_to(scales_8[g : g + 1, :], (8, bn))
            for sub in range(4):
                j = g_in_band * 4 + sub
                q_u = (q_band >> jnp.uint32(4 * j)) & jnp.uint32(0xF)
                q_s = q_u.astype(jnp.int32) - jnp.int32(8)
                chunks.append(q_s.astype(jnp.bfloat16) * scale_g)
    return jnp.concatenate(chunks, axis=0)  # (256, bn) bfloat16


def _moe_4bit_down_g32_body(
    router_w_smem,  # SMEM (num_slots, M) f32 or None
    x_ref,          # VMEM (M, 256) bf16
    q4_ref,         # VMEM (32, bn) u32
    sc_u32_ref,     # VMEM (8, bn // 2) u32
    out_ref,        # VMEM (M, bn) bf16
    acc_ref,        # VMEM scratch (M, bn) f32
    *,
    num_kp: int,
    m_rows: int,
):
    s = pl.program_id(0)
    kp = pl.program_id(2)

    x_tile = x_ref[...]  # (M, 256) bf16
    d_out = _dot_tile_4bit_g32_vmem(x_tile, q4_ref[...], sc_u32_ref[...])

    # Avoid zero-init materialization on kp == 0
    acc = jnp.where(kp == 0, d_out, acc_ref[...] + d_out)
    acc_ref[...] = acc

    @pl.when(kp == num_kp - 1)
    def _epilogue():
        if router_w_smem is not None:
            rw_col = jnp.concatenate(
                [jnp.broadcast_to(router_w_smem[s, mi], (1, 1)) for mi in range(m_rows)],
                axis=0,
            )  # (M, 1) f32 — avoids tpu.reshape
            out_ref[...] = (acc * rw_col).astype(jnp.bfloat16)
        else:
            out_ref[...] = acc.astype(jnp.bfloat16)


def _moe_4bit_down_g32_kernel_rw(
    expert_ids_smem,
    router_w_smem,
    x_ref,
    q4_ref,
    sc_u32_ref,
    out_ref,
    acc_ref,
    *,
    num_kp: int,
    m_rows: int,
):
    del expert_ids_smem  # consumed by index_map in SMEM
    _moe_4bit_down_g32_body(
        router_w_smem,
        x_ref,
        q4_ref,
        sc_u32_ref,
        out_ref,
        acc_ref,
        num_kp=num_kp,
        m_rows=m_rows,
    )


def _moe_4bit_down_g32_kernel_norw(
    expert_ids_smem,
    x_ref,
    q4_ref,
    sc_u32_ref,
    out_ref,
    acc_ref,
    *,
    num_kp: int,
    m_rows: int,
):
    del expert_ids_smem  # consumed by index_map in SMEM
    _moe_4bit_down_g32_body(
        None,
        x_ref,
        q4_ref,
        sc_u32_ref,
        out_ref,
        acc_ref,
        num_kp=num_kp,
        m_rows=m_rows,
    )


def moe_4bit_down_g32_pallas(
    x: jax.Array,                             # (num_slots, M, K) bfloat16
    down_q4: jax.Array,                       # (E, K // 256, 32, N) uint32
    down_scales_u32: jax.Array,               # (E, K // 256, 8, N // 2) uint32
    expert_ids: jax.Array,                    # (num_slots,) int32
    router_weights: jax.Array | None = None,  # (num_slots, M) float32/bfloat16
    *,
    bn: int = 256,
) -> jax.Array:
    """Launch double-buffered Pallas TPU v5p kernel for exact 4.50-bpw MoE Down (`G=32`).

    Every DMA block aligns strictly to TPU's 4096-byte hardware tile boundary:
      - `down_q4`        tile `(32, bn)` uint32      (>= 8 x 4096 B)
      - `down_scales_u32` tile `(8, bn // 2)` uint32 (>= 1 x 4096 B, zero half-tile padding!)
      - `x` / `out`      tiles `(M, 256)` / `(M, bn)` bfloat16
    """
    num_slots, m, k = x.shape
    num_experts, q_kp, q_rows, n = down_q4.shape
    if k % K_TILE != 0:
        raise ValueError(f"K={k} must be a multiple of {K_TILE}")
    if m % 16 != 0:
        raise ValueError(f"M={m} must be a multiple of 16 for bf16 TPU tiling")
    if n % bn != 0 or bn % SCALE_PAIR_BLOCK_N != 0:
        raise ValueError(
            f"N={n} must be divisible by bn={bn} (multiple of {SCALE_PAIR_BLOCK_N} "
            "for exact 4096 B packed u32 scale tiles)"
        )
    num_kp = k // K_TILE
    if q_kp != num_kp or q_rows != 32:
        raise ValueError(
            f"down_q4 shape {down_q4.shape} does not match (E, {num_kp}, 32, {n})"
        )
    expected_sc_shape = (num_experts, num_kp, G32_GROUPS_PER_TILE, n // 2)
    if down_scales_u32.shape != expected_sc_shape:
        raise ValueError(
            f"down_scales_u32 shape {down_scales_u32.shape} != expected {expected_sc_shape}"
        )
    if down_q4.dtype != jnp.uint32 or down_scales_u32.dtype != jnp.uint32:
        raise ValueError(
            f"Expected uint32 packed tensors, got q4={down_q4.dtype}, scales_u32={down_scales_u32.dtype}"
        )

    num_nt = n // bn
    eids_i32 = expert_ids if expert_ids.dtype == jnp.int32 else expert_ids.astype(jnp.int32)
    x_bf16 = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)

    def _w_index(s, nt, kp, expert_ids_smem, *_):
        return (expert_ids_smem[s], kp, 0, nt)

    has_rw = router_weights is not None
    if has_rw:
        rw_f32 = (
            router_weights
            if router_weights.dtype == jnp.float32
            else router_weights.astype(jnp.float32)
        )
        num_scalar_prefetch = 2
        kernel_fn = functools.partial(
            _moe_4bit_down_g32_kernel_rw,
            num_kp=num_kp,
            m_rows=m,
        )
        call_args = (eids_i32, rw_f32, x_bf16, down_q4, down_scales_u32)
    else:
        num_scalar_prefetch = 1
        kernel_fn = functools.partial(
            _moe_4bit_down_g32_kernel_norw,
            num_kp=num_kp,
            m_rows=m,
        )
        call_args = (eids_i32, x_bf16, down_q4, down_scales_u32)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=num_scalar_prefetch,
        grid=(num_slots, num_nt, num_kp),
        in_specs=[
            pl.BlockSpec((None, m, K_TILE), lambda s, nt, kp, *_: (s, 0, kp)),
            pl.BlockSpec((None, None, 32, bn), _w_index),
            pl.BlockSpec((None, None, G32_GROUPS_PER_TILE, bn // 2), _w_index),
        ],
        out_specs=pl.BlockSpec((None, m, bn), lambda s, nt, kp, *_: (s, 0, nt)),
        scratch_shapes=[
            pltpu.VMEM((m, bn), jnp.float32),
        ],
    )

    return pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((num_slots, m, n), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
        ),
        name="inkling2_v5p_moe_4bit_down_g32",
    )(*call_args)


# ---------------------------------------------------------------------------
# 2. Per-Output-Channel Symmetric INT8 Dense Linear
# ---------------------------------------------------------------------------
def _dense_int8_linear_kernel(
    x_ref,          # VMEM (bm, bk) bf16
    w_i8_ref,       # VMEM (bk, bn) int8
    sc_ref,         # VMEM (bn,) f32
    out_ref,        # VMEM (bm, bn) bf16 or f32
    acc_ref,        # VMEM scratch (bm, bn) f32
    *,
    num_kt: int,
    out_is_bf16: bool,
):
    kt = pl.program_id(2)

    x_tile = x_ref[...]                            # (bm, bk) bf16
    w_bf16 = w_i8_ref[...].astype(jnp.bfloat16)    # (bk, bn) bf16 — bit-exact int8 -> bf16
    partial = jnp.dot(x_tile, w_bf16, preferred_element_type=jnp.float32)

    # Avoid zero-init materialization on kt == 0
    acc = jnp.where(kt == 0, partial, acc_ref[...] + partial)
    acc_ref[...] = acc

    @pl.when(kt == num_kt - 1)
    def _epilogue():
        sc = sc_ref[...].astype(jnp.float32)[None, :]  # (1, bn) f32
        scaled = acc * sc
        if out_is_bf16:
            out_ref[...] = scaled.astype(jnp.bfloat16)
        else:
            out_ref[...] = scaled


def dense_int8_linear_pallas(
    x: jax.Array,                       # (M, K) bfloat16
    w_i8: jax.Array,                    # (K, N) int8
    scales: jax.Array,                  # (N,) float32
    *,
    bm: int = 16,
    bn: int | None = None,
    bk: int | None = None,
    out_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Launch double-buffered Pallas TPU v5p kernel for per-output-channel INT8 dense linear.

    Handles arbitrary batch sizes `M` (pads `M` to a multiple of `bm` when `M % bm != 0`,
    and slices back to `M`). When `M % bm == 0` and inputs are already `(bf16, int8, f32)`,
    compiles with `temp_bytes == 0` on all Inkling 2 Small TP=4 shapes (`Q/Gate`, `K/V`,
    `O-proj`, `router`, and `lm_head`).
    """
    if x.ndim != 2:
        raise ValueError(f"Expected 2D input x (M, K), got shape {x.shape}")
    if w_i8.ndim != 2:
        raise ValueError(f"Expected 2D weight w_i8 (K, N), got shape {w_i8.shape}")
    if scales.ndim != 1:
        raise ValueError(f"Expected 1D scales (N,), got shape {scales.shape}")

    m_orig, k = x.shape
    wk, n = w_i8.shape
    if wk != k:
        raise ValueError(f"K mismatch: x has K={k}, w_i8 has K={wk}")
    if scales.shape != (n,):
        raise ValueError(f"scales shape {scales.shape} != ({n},)")
    if w_i8.dtype != jnp.int8:
        raise ValueError(f"Expected int8 weight matrix, got {w_i8.dtype}")

    out_dtype = jnp.dtype(out_dtype)
    if out_dtype not in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)):
        raise ValueError(f"out_dtype must be bfloat16 or float32, got {out_dtype}")

    if bn is None:
        bn = 256 if (n % 256 == 0) else 128
    if bk is None:
        if k % 512 == 0:
            bk = 512
        elif k % 256 == 0:
            bk = 256
        else:
            bk = 128

    if bm <= 0 or bm % 16 != 0:
        raise ValueError(f"bm={bm} must be a positive multiple of 16 for bf16 TPU tiling")
    if bn <= 0 or bn % 128 != 0 or n % bn != 0:
        raise ValueError(f"N={n} must be divisible by bn={bn} (multiple of 128)")
    if bk <= 0 or bk % 128 != 0 or k % bk != 0:
        raise ValueError(f"K={k} must be divisible by bk={bk} (multiple of 128)")

    if m_orig == 0:
        return jnp.empty((0, n), dtype=out_dtype)

    x_bf16 = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
    sc_f32 = scales if scales.dtype == jnp.float32 else scales.astype(jnp.float32)

    pad_m = (bm - (m_orig % bm)) % bm
    if pad_m:
        x_bf16 = jnp.pad(x_bf16, ((0, pad_m), (0, 0)))
    m_pad = m_orig + pad_m

    num_mt = m_pad // bm
    num_nt = n // bn
    num_kt = k // bk

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(num_mt, num_nt, num_kt),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda mt, nt, kt: (mt, kt)),
            pl.BlockSpec((bk, bn), lambda mt, nt, kt: (kt, nt)),
            pl.BlockSpec((bn,), lambda mt, nt, kt: (nt,)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda mt, nt, kt: (mt, nt)),
        scratch_shapes=[
            pltpu.VMEM((bm, bn), jnp.float32),
        ],
    )

    kernel_fn = functools.partial(
        _dense_int8_linear_kernel,
        num_kt=num_kt,
        out_is_bf16=(out_dtype == jnp.dtype(jnp.bfloat16)),
    )

    out = pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((m_pad, n), out_dtype),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
        ),
        name="inkling2_v5p_dense_int8_linear",
    )(x_bf16, w_i8, sc_f32)

    return out[:m_orig] if pad_m else out
