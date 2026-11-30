"""Pallas TPU v5p MegaCore kernels for Inkling 2 Small DSpark Bidirectional RoPE Attention.

Inkling 2 Small's bundled speculative drafter is **DSpark** (`mtp.safetensors`, 5 layers:
local SWA layers `[0, 1, 3, 4]`, global layer `2`, TP=4: `12 Q / 2 KV` heads, `gqa = 6`,
`head_dim = 128`, `sliding_window_size = 1024`, `block_size = 8`, `is_causal = False`,
`rope_theta = 1_000_000.0`, `rms_norm_eps = 1e-6`, BF16 paged KV cache):

  1. `dspark_qk_norm_rope_pallas`:
       - Fused per-head Q/K RMSNorm (fp32 -> bf16 round -> fp32, matching upstream
         `ops/dspark.py` bit-for-bit) + Neox RoPE -> bf16 in ONE Pallas launch.
       - Computes exact fp32 `cos/sin` on the fly from `positions` via `inv_freq` (zero
         512 MB cos/sin table in HBM at 1M context!).
       - Uses full 128-lane `pltpu.roll(x, shift=64, axis=1)` (`o = x * [cos, cos] +
         roll(x, 64) * [-sin, +sin]`) for zero minor-dim slicing and native `(96, 128)` /
         `(16, 128)` 4096 B bf16 tiles.

  2. `dspark_block_decode_local_pallas`:
       - Non-causal / bidirectional 8-token block decode for the 4 local SWA layers
         (`grid = (B, H_kv)`, `dimension_semantics = ("parallel", "parallel")`).
       - Packs `block_size * gqa = 8 * 6 = 48` Q rows per KV head (exact multiple of `8`
         and `16` -> zero sublane waste, **48x query reuse** per KV page load!).
       - Double-buffered async BF16 KV page DMA (`2 x (128, 128) bf16`) over ONLY the
         active window pages `[first_page .. last_page]` (at most `10` pages even when
         `block_start` straddles a 128-token boundary!).
       - Supports BOTH O(1) `ring_pages` modulo wrap (`ring_pages >= 10`, e.g. `10` or `16`,
         so 4 local layers stay `5.00 MiB/chip` even at `block_start = 291,000`!) AND
         SMEM-safe linear `block_tables` (per-row HBM -> SMEM async DMA).

  3. `dspark_block_decode_global_splitk_pallas`, `dspark_splitk_merge_pallas`, and
     `dspark_block_decode_pallas`:
       - For global layer `2` at 291K-512K: Split-K (`grid = (B, H_kv, num_splits)`,
         `dimension_semantics = ("parallel", "parallel", "parallel")`), keeping `block_tables`
         in `pltpu.HBM` and async-DMAing ONLY the active sequence's single row
         `block_tables_hbm.at[b, :]` into `pltpu.SMEM((max_pages,), int32)` (`10-16 KiB`
         SMEM ceiling — never overflows 1 MiB SMEM at `B=16/64, 512K`!).
       - Sweeps `[p_start, p_end)` over ALL pages `0 .. ((block_start + 7) // 128)` with
         exact bidirectional mask `kv_pos < block_start + 8`, NaN-safe KV masking, zero DMAs
         on empty splits (`out = 0.0, lse = -inf`), and native `(B, H_kv, S, 48, 128)` f32
         `return_packed=True` tiles wired directly into `dspark_splitk_merge_pallas`
         (`scratch_shapes = []`, `temp = 0 B`!).
       - `dspark_block_decode_pallas`: unified dispatcher for local (`is_local=True`) vs
         global (`is_local=False`, auto `num_splits` via `choose_num_splits`).
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.ref.dspark_attention import (
    ALLOWED_NUM_SPLITS,
    DSPARK_BF16_KV_BYTES_PER_HEAD_TOKEN,
    DSPARK_BLOCK_SIZE,
    DSPARK_HEAD_DIM,
    DSPARK_KV_HEADS_PER_CHIP,
    DSPARK_MIN_RING_PAGES,
    DSPARK_RMS_NORM_EPS,
    DSPARK_ROPE_THETA,
    DSPARK_SLIDING_WINDOW_SIZE,
    PAGE_SIZE,
    choose_num_splits,
    dspark_min_ring_pages,
    scatter_dspark_kv_bf16,
)

_EMPTY_LSE_THRESHOLD = -1e20
LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


# ===========================================================================
# Shared Validation & Native (48, 128) Tile Packing Helpers
# ===========================================================================
def _validate_dspark_bf16_kv(
    q: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    block_tables: jax.Array,
    block_starts: jax.Array,
) -> tuple[int, int, int, int, int]:
    """Validate shapes/dtypes for DSpark BF16 paged KV attention.

    Returns `(B, block_size, H_q, H_kv, gqa)`.
    """
    if q.ndim != 4:
        raise ValueError(f"Expected 4D q (B, block_size, H_q, {DSPARK_HEAD_DIM}), got {q.shape}")
    b_sz, block_size, h_q, d = q.shape
    if d != DSPARK_HEAD_DIM:
        raise ValueError(f"Expected head_dim={DSPARK_HEAD_DIM}, got {d}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape != v_cache.shape:
        raise ValueError(
            f"Expected matching 4D (num_pages, H_kv, {PAGE_SIZE}, {DSPARK_HEAD_DIM}) KV caches, "
            f"got k={k_cache.shape}, v={v_cache.shape}"
        )
    if k_cache.dtype != jnp.bfloat16 or v_cache.dtype != jnp.bfloat16:
        raise ValueError(
            f"DSpark draft KV MUST remain bf16, got k={k_cache.dtype}, v={v_cache.dtype}"
        )
    _, h_kv, page_size, kv_d = k_cache.shape
    if page_size != PAGE_SIZE or kv_d != DSPARK_HEAD_DIM:
        raise ValueError(
            f"Expected page_size={PAGE_SIZE}, head_dim={DSPARK_HEAD_DIM}, "
            f"got page_size={page_size}, head_dim={kv_d}"
        )
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables ({b_sz}, pages), got {block_tables.shape}"
        )
    if block_starts.shape != (b_sz,):
        raise ValueError(f"Expected block_starts ({b_sz},), got {block_starts.shape}")
    gqa = h_q // h_kv
    return b_sz, block_size, h_q, h_kv, gqa


def _pack_dspark_q(
    q: jax.Array,       # (B, block_size, H_q, D) bf16
    b_sz: int,
    block_size: int,
    h_kv: int,
    gqa: int,
    d: int,
) -> tuple[jax.Array, int, int]:
    """Pack `(B, block_size, H_q, D)` into native `(B, H_kv, q_rows_pad, D)` bf16 tiles.

    For Inkling 2 Small (`block_size=8, gqa=6`): `q_rows = q_rows_pad = 48` (exact multiple
    of both `8` and `16` -> zero sublane padding, 48x query reuse per KV page DMA!).
    """
    q_rows = block_size * gqa
    q_rows_pad = ((q_rows + 7) // 8) * 8
    q_g = jnp.transpose(
        q.astype(jnp.bfloat16).reshape(b_sz, block_size, h_kv, gqa, d),
        (0, 2, 1, 3, 4),
    ).reshape(b_sz, h_kv, q_rows, d)
    pad_rows = q_rows_pad - q_rows
    if pad_rows > 0:
        q_g = jnp.pad(q_g, ((0, 0), (0, 0), (0, pad_rows), (0, 0)))
    return q_g, q_rows, q_rows_pad


def _unpack_dspark_out(
    out_pad: jax.Array,  # (B, H_kv, q_rows_pad, D) bf16
    b_sz: int,
    block_size: int,
    h_kv: int,
    gqa: int,
    d: int,
) -> jax.Array:
    """Unpack `(B, H_kv, q_rows_pad, D)` -> `(B, block_size, H_q, D)`."""
    q_rows = block_size * gqa
    return jnp.transpose(
        out_pad[:, :, :q_rows, :].reshape(b_sz, h_kv, block_size, gqa, d),
        (0, 2, 1, 3, 4),
    ).reshape(b_sz, block_size, h_kv * gqa, d)


# ===========================================================================
# 1. Fused Q/K Per-Head RMSNorm + Dynamic Neox RoPE Kernel (Zero HBM Table!)
# ===========================================================================
def _dspark_qk_norm_rope_shared_w_kernel(
    pos_smem,       # (B, blk_pad) int32
    q_ref,          # (blk_pad * H_q, D) bf16
    k_ref,          # (blk_pad * H_kv, D) bf16
    meta_ref,       # (8, D) f32: [qw, kw, inv_freq_full, sign_full, 0, 0, 0, 0]
    q_out_ref,      # (blk_pad * H_q, D) bf16
    k_out_ref,      # (blk_pad * H_kv, D) bf16
    *,
    blk_pad: int,
    h_q: int,
    h_kv: int,
    head_dim: int,
    eps: float,
):
    b = pl.program_id(0)
    qw_row = meta_ref[0:1, :]
    kw_row = meta_ref[1:2, :]
    inv_row = meta_ref[2:3, :]
    sgn_row = meta_ref[3:4, :]
    half_d = head_dim // 2
    inv_d = jnp.float32(1.0 / head_dim)
    eps_f32 = jnp.float32(eps)

    # Compute exact fp32 cos/sin ONCE per token t in 0..blk_pad-1 (shared across all Q & K heads!)
    cos_list = []
    sin_list = []
    for t in range(blk_pad):
        th = pos_smem[b, t].astype(jnp.float32) * inv_row  # (1, D) f32
        cos_list.append(jnp.cos(th))
        sin_list.append(jnp.sin(th) * sgn_row)

    cos_q = jnp.concatenate([jnp.broadcast_to(c, (h_q, head_dim)) for c in cos_list], axis=0)
    sin_q = jnp.concatenate([jnp.broadcast_to(s, (h_q, head_dim)) for s in sin_list], axis=0)
    cos_k = jnp.concatenate([jnp.broadcast_to(c, (h_kv, head_dim)) for c in cos_list], axis=0)
    sin_k = jnp.concatenate([jnp.broadcast_to(s, (h_kv, head_dim)) for s in sin_list], axis=0)

    # Q: fp32 RMSNorm -> bf16 round -> fp32 -> full-lane Neox RoPE (roll by D/2) -> bf16
    qf = q_ref[...].astype(jnp.float32)
    q_var = jnp.sum(qf * qf, axis=-1, keepdims=True) * inv_d
    q_norm = (qf * jax.lax.rsqrt(q_var + eps_f32) * qw_row).astype(jnp.bfloat16).astype(jnp.float32)
    q_rot = q_norm * cos_q + pltpu.roll(q_norm, shift=half_d, axis=1) * sin_q
    q_out_ref[...] = q_rot.astype(jnp.bfloat16)

    # K: fp32 RMSNorm -> bf16 round -> fp32 -> full-lane Neox RoPE (roll by D/2) -> bf16
    kf = k_ref[...].astype(jnp.float32)
    k_var = jnp.sum(kf * kf, axis=-1, keepdims=True) * inv_d
    k_norm = (kf * jax.lax.rsqrt(k_var + eps_f32) * kw_row).astype(jnp.bfloat16).astype(jnp.float32)
    k_rot = k_norm * cos_k + pltpu.roll(k_norm, shift=half_d, axis=1) * sin_k
    k_out_ref[...] = k_rot.astype(jnp.bfloat16)


def _dspark_qk_norm_rope_per_head_w_kernel(
    pos_smem,       # (B, blk_pad) int32
    q_ref,          # (blk_pad * H_q, D) bf16
    k_ref,          # (blk_pad * H_kv, D) bf16
    qw_ref,         # (h_q_pad, D) f32
    kw_ref,         # (h_kv_pad, D) f32
    rope_meta_ref,  # (8, D) f32: [inv_freq_full, sign_full, 0..]
    q_out_ref,      # (blk_pad * H_q, D) bf16
    k_out_ref,      # (blk_pad * H_kv, D) bf16
    *,
    blk_pad: int,
    h_q: int,
    h_kv: int,
    head_dim: int,
    eps: float,
):
    b = pl.program_id(0)
    inv_row = rope_meta_ref[0:1, :]
    sgn_row = rope_meta_ref[1:2, :]
    half_d = head_dim // 2
    inv_d = jnp.float32(1.0 / head_dim)
    eps_f32 = jnp.float32(eps)

    cos_list = []
    sin_list = []
    for t in range(blk_pad):
        th = pos_smem[b, t].astype(jnp.float32) * inv_row
        cos_list.append(jnp.cos(th))
        sin_list.append(jnp.sin(th) * sgn_row)

    cos_q = jnp.concatenate([jnp.broadcast_to(c, (h_q, head_dim)) for c in cos_list], axis=0)
    sin_q = jnp.concatenate([jnp.broadcast_to(s, (h_q, head_dim)) for s in sin_list], axis=0)
    cos_k = jnp.concatenate([jnp.broadcast_to(c, (h_kv, head_dim)) for c in cos_list], axis=0)
    sin_k = jnp.concatenate([jnp.broadcast_to(s, (h_kv, head_dim)) for s in sin_list], axis=0)

    qw_tile = jnp.concatenate([qw_ref[:h_q, :]] * blk_pad, axis=0)
    kw_tile = jnp.concatenate([kw_ref[:h_kv, :]] * blk_pad, axis=0)

    qf = q_ref[...].astype(jnp.float32)
    q_var = jnp.sum(qf * qf, axis=-1, keepdims=True) * inv_d
    q_norm = (qf * jax.lax.rsqrt(q_var + eps_f32) * qw_tile).astype(jnp.bfloat16).astype(jnp.float32)
    q_out_ref[...] = (q_norm * cos_q + pltpu.roll(q_norm, shift=half_d, axis=1) * sin_q).astype(
        jnp.bfloat16
    )

    kf = k_ref[...].astype(jnp.float32)
    k_var = jnp.sum(kf * kf, axis=-1, keepdims=True) * inv_d
    k_norm = (kf * jax.lax.rsqrt(k_var + eps_f32) * kw_tile).astype(jnp.bfloat16).astype(jnp.float32)
    k_out_ref[...] = (k_norm * cos_k + pltpu.roll(k_norm, shift=half_d, axis=1) * sin_k).astype(
        jnp.bfloat16
    )


def dspark_qk_norm_rope_pallas(
    q: jax.Array,               # (B, block_size, H_q, 128) or (T, H_q, 128) bf16
    k: jax.Array,               # (B, block_size, H_kv, 128) or (T, H_kv, 128) bf16
    q_norm_w: jax.Array,        # (128,) or (H_q, 128) bf16/f32
    k_norm_w: jax.Array,        # (128,) or (H_kv, 128) bf16/f32
    positions: jax.Array,       # (B, block_size) or (B,) block_starts or (T,) int32
    *,
    rope_theta: float = DSPARK_ROPE_THETA,
    eps: float = DSPARK_RMS_NORM_EPS,
) -> tuple[jax.Array, jax.Array]:
    """Pallas TPU v5p fused per-head Q/K RMSNorm + dynamic fp32 Neox RoPE kernel.

    Matches upstream `ops/dspark.py` numerics exactly:
      per-head RMSNorm (fp32) -> bf16 round -> fp32 -> Neox RoPE (fp32) -> bf16.
    Computes `cos/sin` dynamically from `positions` via `inv_freq` (zero HBM table even
    at 1M+ positions!). Handles arbitrary `B` (and 3D `(T, H, 128)` inputs).
    """
    if q.ndim != k.ndim or q.ndim not in (3, 4):
        raise ValueError(f"q and k must both be 3D or 4D, got q={q.shape}, k={k.shape}")
    if q.shape[:-2] != k.shape[:-2] or q.shape[-1] != k.shape[-1]:
        raise ValueError(f"Incompatible q {q.shape} and k {k.shape}")

    h_q, d = q.shape[-2], q.shape[-1]
    h_kv = k.shape[-2]
    if d % 128 != 0:
        raise ValueError(f"Expected head_dim multiple of 128 for TPU lanes, got {d}")
    if q_norm_w.shape not in ((d,), (h_q, d)):
        raise ValueError(f"Expected q_norm_w shape {(d,)} or {(h_q, d)}, got {q_norm_w.shape}")
    if k_norm_w.shape not in ((d,), (h_kv, d)):
        raise ValueError(f"Expected k_norm_w shape {(d,)} or {(h_kv, d)}, got {k_norm_w.shape}")

    is_3d = q.ndim == 3
    if is_3d:
        t_orig = q.shape[0]
        if positions.shape != (t_orig,):
            raise ValueError(f"Expected positions shape {(t_orig,)}, got {positions.shape}")
        chunk_blk = DSPARK_BLOCK_SIZE
        pad_t = (chunk_blk - (t_orig % chunk_blk)) % chunk_blk
        q_in = jnp.pad(q, ((0, pad_t), (0, 0), (0, 0))) if pad_t else q
        k_in = jnp.pad(k, ((0, pad_t), (0, 0), (0, 0))) if pad_t else k
        pos_in = jnp.pad(positions.astype(jnp.int32), ((0, pad_t),)) if pad_t else positions.astype(jnp.int32)
        b_sz = (t_orig + pad_t) // chunk_blk
        q_4d = q_in.reshape(b_sz, chunk_blk, h_q, d)
        k_4d = k_in.reshape(b_sz, chunk_blk, h_kv, d)
        pos_2d = pos_in.reshape(b_sz, chunk_blk)
        blk_orig = chunk_blk
    else:
        b_sz, blk_orig = q.shape[0], q.shape[1]
        q_4d = q
        k_4d = k
        if positions.shape == (b_sz, blk_orig):
            pos_2d = positions.astype(jnp.int32)
        elif positions.shape == (b_sz,):
            pos_2d = positions.astype(jnp.int32)[:, None] + jnp.arange(
                blk_orig, dtype=jnp.int32
            )[None, :]
        else:
            raise ValueError(
                f"Expected positions shape {(b_sz, blk_orig)} or {(b_sz,)}, got {positions.shape}"
            )

    # Align blk_pad so BOTH blk_pad * H_q and blk_pad * H_kv are multiples of 8 sublanes.
    # For Inkling 2 Small (blk=8, H_q=12, H_kv=2): blk_pad = 8 (ZERO padding!).
    row_gcd = math.gcd(h_q, h_kv)
    blk_align = 8 // math.gcd(8, row_gcd)
    blk_pad = ((blk_orig + blk_align - 1) // blk_align) * blk_align
    pad_blk = blk_pad - blk_orig
    if pad_blk > 0:
        q_4d = jnp.pad(q_4d, ((0, 0), (0, pad_blk), (0, 0), (0, 0)))
        k_4d = jnp.pad(k_4d, ((0, 0), (0, pad_blk), (0, 0), (0, 0)))
        pos_2d = jnp.pad(pos_2d, ((0, 0), (0, pad_blk)))

    q_2d = q_4d.astype(jnp.bfloat16).reshape(b_sz, blk_pad * h_q, d)
    k_2d = k_4d.astype(jnp.bfloat16).reshape(b_sz, blk_pad * h_kv, d)

    # Precompute host-fp64 Neox RoPE inv_freq duplicated to 128 lanes + [-1..,-1, +1..,+1] signs
    inv_half = 1.0 / (float(rope_theta) ** (np.arange(0, d, 2, dtype=np.float64) / float(d)))
    inv_full = jnp.asarray(np.concatenate([inv_half, inv_half]), dtype=jnp.float32)
    sgn_full = jnp.asarray(
        np.concatenate([-np.ones(d // 2, dtype=np.float32), np.ones(d // 2, dtype=np.float32)]),
        dtype=jnp.float32,
    )

    shared_w = (q_norm_w.ndim == 1) and (k_norm_w.ndim == 1)
    if shared_w:
        meta = jnp.concatenate(
            [
                q_norm_w.astype(jnp.float32)[None, :],
                k_norm_w.astype(jnp.float32)[None, :],
                inv_full[None, :],
                sgn_full[None, :],
                jnp.zeros((4, d), dtype=jnp.float32),
            ],
            axis=0,
        )  # (8, D) f32 = 1 native 4096 B TPU tile
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(b_sz,),
            in_specs=[
                pl.BlockSpec((None, blk_pad * h_q, d), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((None, blk_pad * h_kv, d), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((8, d), lambda b, *_: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((None, blk_pad * h_q, d), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((None, blk_pad * h_kv, d), lambda b, *_: (b, 0, 0)),
            ],
        )
        q_o, k_o = pl.pallas_call(
            functools.partial(
                _dspark_qk_norm_rope_shared_w_kernel,
                blk_pad=blk_pad,
                h_q=h_q,
                h_kv=h_kv,
                head_dim=d,
                eps=eps,
            ),
            out_shape=[
                jax.ShapeDtypeStruct((b_sz, blk_pad * h_q, d), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_sz, blk_pad * h_kv, d), jnp.bfloat16),
            ],
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            name="inkling2_v5p_dspark_qk_norm_rope",
        )(pos_2d, q_2d, k_2d, meta)
    else:
        qw_2d = (
            jnp.broadcast_to(q_norm_w.astype(jnp.float32)[None, :], (h_q, d))
            if q_norm_w.ndim == 1
            else q_norm_w.astype(jnp.float32)
        )
        kw_2d = (
            jnp.broadcast_to(k_norm_w.astype(jnp.float32)[None, :], (h_kv, d))
            if k_norm_w.ndim == 1
            else k_norm_w.astype(jnp.float32)
        )
        h_q_pad = ((h_q + 7) // 8) * 8
        h_kv_pad = ((h_kv + 7) // 8) * 8
        if h_q_pad > h_q:
            qw_2d = jnp.pad(qw_2d, ((0, h_q_pad - h_q), (0, 0)))
        if h_kv_pad > h_kv:
            kw_2d = jnp.pad(kw_2d, ((0, h_kv_pad - h_kv), (0, 0)))
        rope_meta = jnp.concatenate(
            [inv_full[None, :], sgn_full[None, :], jnp.zeros((6, d), dtype=jnp.float32)],
            axis=0,
        )
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(b_sz,),
            in_specs=[
                pl.BlockSpec((None, blk_pad * h_q, d), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((None, blk_pad * h_kv, d), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((h_q_pad, d), lambda b, *_: (0, 0)),
                pl.BlockSpec((h_kv_pad, d), lambda b, *_: (0, 0)),
                pl.BlockSpec((8, d), lambda b, *_: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((None, blk_pad * h_q, d), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((None, blk_pad * h_kv, d), lambda b, *_: (b, 0, 0)),
            ],
        )
        q_o, k_o = pl.pallas_call(
            functools.partial(
                _dspark_qk_norm_rope_per_head_w_kernel,
                blk_pad=blk_pad,
                h_q=h_q,
                h_kv=h_kv,
                head_dim=d,
                eps=eps,
            ),
            out_shape=[
                jax.ShapeDtypeStruct((b_sz, blk_pad * h_q, d), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_sz, blk_pad * h_kv, d), jnp.bfloat16),
            ],
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            name="inkling2_v5p_dspark_qk_norm_rope_per_head",
        )(pos_2d, q_2d, k_2d, qw_2d, kw_2d, rope_meta)

    q_out_4d = q_o.reshape(b_sz, blk_pad, h_q, d)[:, :blk_orig, :, :]
    k_out_4d = k_o.reshape(b_sz, blk_pad, h_kv, d)[:, :blk_orig, :, :]
    if is_3d:
        return q_out_4d.reshape(b_sz * blk_orig, h_q, d)[: q.shape[0]], k_out_4d.reshape(
            b_sz * blk_orig, h_kv, d
        )[: k.shape[0]]
    return q_out_4d, k_out_4d


# ===========================================================================
# 2. Local SWA Bidirectional Block-Decode Kernel (Layers 0, 1, 3, 4; Linear & Ring)
# ===========================================================================
def _ring_slot_fn(block_tables_smem, b, ring_pages: int):
    if (ring_pages & (ring_pages - 1)) == 0:
        mask = ring_pages - 1
        return lambda lp: block_tables_smem[b, lp & mask]
    return lambda lp: block_tables_smem[b, lp % ring_pages]


def _dspark_local_bf16_sweep(
    *,
    kh,
    block_start,
    resolve_phys_page,
    q_tile,             # (q_rows_pad, 128) bf16 (48, 128 for block=8, gqa=6)
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    k_vmem,             # (2, 128, 128) bf16
    v_vmem,             # (2, 128, 128) bf16
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    block_size: int,
    sliding_window_size: int,
    sm_scale: float,
    q_rows_pad: int,
):
    """Double-buffered async BF16 sweep over local bidirectional window `[win_start, win_end_excl)`.

    Visits ONLY `[first_page .. last_page]` (1..10 pages for `window=1024, block=8`), masking
    both K/V pages and logits before MXU matmuls so NaN-poisoned or stale wrapped ring slots
    can never contaminate attention.
    """
    win_start = jnp.maximum(jnp.int32(0), block_start - jnp.int32(sliding_window_size))
    win_end_excl = block_start + jnp.int32(block_size)
    first_page = win_start >> 7
    last_page = (win_end_excl - jnp.int32(1)) >> 7
    p_end = last_page + jnp.int32(1)

    def _start_kv_dma(lp):
        phys_page = resolve_phys_page(lp)
        slot = lp & 1
        pltpu.make_async_copy(
            k_cache_hbm.at[phys_page, kh, :, :], k_vmem.at[slot], k_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            v_cache_hbm.at[phys_page, kh, :, :], v_vmem.at[slot], v_sems.at[slot]
        ).start()

    def _wait_kv_dma(lp):
        phys_page = resolve_phys_page(lp)
        slot = lp & 1
        pltpu.make_async_copy(
            k_cache_hbm.at[phys_page, kh, :, :], k_vmem.at[slot], k_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            v_cache_hbm.at[phys_page, kh, :, :], v_vmem.at[slot], v_sems.at[slot]
        ).wait()

    _start_kv_dma(first_page)

    row_offsets = jax.lax.broadcasted_iota(jnp.int32, (PAGE_SIZE, DSPARK_HEAD_DIM), 0)
    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)
    zero_bf16 = jnp.bfloat16(0.0)
    neg_large = jnp.float32(-1e30)
    scale_f32 = jnp.float32(sm_scale * LOG2E)

    init_m = jnp.full((q_rows_pad, 1), -1e30, dtype=jnp.float32)
    init_l = jnp.zeros((q_rows_pad, 1), dtype=jnp.float32)
    init_acc = jnp.zeros((q_rows_pad, DSPARK_HEAD_DIM), dtype=jnp.float32)

    def page_body(lp, state):
        m_prev, l_prev, acc_prev = state

        @pl.when(lp + 1 < p_end)
        def _prefetch_next():
            _start_kv_dma(lp + 1)

        _wait_kv_dma(lp)
        slot = lp & 1

        page_start_pos = lp * PAGE_SIZE
        kv_pos_row = page_start_pos + row_offsets  # (128, 128) int32
        valid_row = (kv_pos_row >= win_start) & (kv_pos_row < win_end_excl)

        # Mask invalid/stale BF16 KV slots to 0.0 before MXU so 0.0 * NaN never leaks!
        k_page = jnp.where(valid_row, k_vmem[slot], zero_bf16)  # (128, 128) bf16
        v_page = jnp.where(valid_row, v_vmem[slot], zero_bf16)  # (128, 128) bf16

        scores = (
            jax.lax.dot_general(
                q_tile,
                k_page,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            * scale_f32
        )

        kv_pos_col = page_start_pos + col_offsets  # (128,) int32
        valid_col = ((kv_pos_col >= win_start) & (kv_pos_col < win_end_excl))[None, :]
        scores = jnp.where(valid_col, scores, neg_large)

        # Online FlashAttention FP32 accumulation (TPU-native exp2, 48 query rows per KV page load!)
        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp2(m_prev - m_new)
        p_exp = jnp.where(valid_col, jnp.exp2(scores - m_new), jnp.float32(0.0))
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)
        pv = jax.lax.dot_general(
            p_exp.astype(jnp.bfloat16),
            v_page,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    _m_final, l_final, acc_final = jax.lax.fori_loop(
        first_page, p_end, page_body, (init_m, init_l, init_acc)
    )
    return (acc_final / l_final).astype(jnp.bfloat16)


def _dspark_block_decode_local_ring_kernel(
    # Tiny SMEM scalar prefetch: (B, ring_pages) int32 = 40 B/seq @ ring_pages=10!
    block_tables_smem,  # (B, ring_pages) int32
    block_starts_smem,  # (B,) int32
    # VMEM BlockSpec input
    q_ref,              # (q_rows_pad, 128) bf16
    # HBM BF16 paged KV caches
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    # VMEM BlockSpec output
    out_ref,            # (q_rows_pad, 128) bf16
    # Scratch VMEM double buffers + DMA semaphores
    k_vmem,             # (2, 128, 128) bf16
    v_vmem,             # (2, 128, 128) bf16
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    *,
    ring_pages: int,
    block_size: int,
    sliding_window_size: int,
    sm_scale: float,
    q_rows_pad: int,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    out_ref[...] = _dspark_local_bf16_sweep(
        kh=kh,
        block_start=block_starts_smem[b],
        resolve_phys_page=_ring_slot_fn(block_tables_smem, b, ring_pages),
        q_tile=q_ref[...],
        k_cache_hbm=k_cache_hbm,
        v_cache_hbm=v_cache_hbm,
        k_vmem=k_vmem,
        v_vmem=v_vmem,
        k_sems=k_sems,
        v_sems=v_sems,
        block_size=block_size,
        sliding_window_size=sliding_window_size,
        sm_scale=sm_scale,
        q_rows_pad=q_rows_pad,
    )


def _dspark_block_decode_local_linear_kernel(
    # SMEM scalar prefetch: ONLY block_starts (B * 4 B) -> never overflows SMEM at large B * max_pages!
    block_starts_smem,  # (B,) int32
    # VMEM BlockSpec input
    q_ref,              # (q_rows_pad, 128) bf16
    # HBM linear page table + BF16 paged KV caches
    block_tables_hbm,   # (B, max_pages) int32
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    # VMEM BlockSpec output
    out_ref,            # (q_rows_pad, 128) bf16
    # Per-batch SMEM page-table row + DMA semaphore (strictly O(max_pages) SMEM!)
    bt_row_smem,        # (max_pages,) int32
    bt_sem,             # DMA semaphore
    # Scratch VMEM double buffers + DMA semaphores
    k_vmem,             # (2, 128, 128) bf16
    v_vmem,             # (2, 128, 128) bf16
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    *,
    block_size: int,
    sliding_window_size: int,
    sm_scale: float,
    q_rows_pad: int,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    bt_copy = pltpu.make_async_copy(block_tables_hbm.at[b, :], bt_row_smem, bt_sem)
    bt_copy.start()
    bt_copy.wait()
    out_ref[...] = _dspark_local_bf16_sweep(
        kh=kh,
        block_start=block_starts_smem[b],
        resolve_phys_page=lambda lp: bt_row_smem[lp],
        q_tile=q_ref[...],
        k_cache_hbm=k_cache_hbm,
        v_cache_hbm=v_cache_hbm,
        k_vmem=k_vmem,
        v_vmem=v_vmem,
        k_sems=k_sems,
        v_sems=v_sems,
        block_size=block_size,
        sliding_window_size=sliding_window_size,
        sm_scale=sm_scale,
        q_rows_pad=q_rows_pad,
    )


def dspark_block_decode_local_pallas(
    q: jax.Array,               # (B, block_size, H_q, 128) bf16
    k_cache: jax.Array,         # (num_pages, H_kv, 128, 128) bf16
    v_cache: jax.Array,         # (num_pages, H_kv, 128, 128) bf16
    block_tables: jax.Array,    # (B, max_pages) or (B, ring_pages) int32
    block_starts: jax.Array,    # (B,) int32
    *,
    sliding_window_size: int = DSPARK_SLIDING_WINDOW_SIZE,
    ring_pages: int | None = None,
    scale: float | None = None,
) -> jax.Array:
    """Pallas TPU v5p non-causal 8-token block decode for DSpark local SWA layers `[0, 1, 3, 4]`.

    Packs `block_size * gqa = 8 * 6 = 48` Q rows per KV head (`grid = (B, H_kv)`, zero sublane
    padding, 48x query reuse per KV page load) and double-buffers async BF16 KV page DMAs
    over `[first_page .. last_page]` (at most 10 pages) with optional `ring_pages >= 10`
    modulo wrap.
    """
    b_sz, block_size, _h_q, h_kv, gqa = _validate_dspark_bf16_kv(
        q, k_cache, v_cache, block_tables, block_starts
    )
    min_ring = dspark_min_ring_pages(sliding_window_size, block_size, PAGE_SIZE)
    if ring_pages is not None:
        if ring_pages < min_ring:
            raise ValueError(
                f"ring_pages={ring_pages} < minimum {min_ring} for "
                f"window={sliding_window_size}, block_size={block_size}"
            )
        if block_tables.shape[1] < ring_pages:
            raise ValueError(
                f"block_tables width {block_tables.shape[1]} < ring_pages={ring_pages}"
            )

    sm_scale = (1.0 / math.sqrt(DSPARK_HEAD_DIM)) if scale is None else scale
    q_g, _q_rows, q_rows_pad = _pack_dspark_q(q, b_sz, block_size, h_kv, gqa, DSPARK_HEAD_DIM)
    bs_i32 = block_starts.astype(jnp.int32)
    bt_i32 = block_tables.astype(jnp.int32)

    if ring_pages is not None:
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(b_sz, h_kv),
            in_specs=[
                pl.BlockSpec((None, None, q_rows_pad, DSPARK_HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(
                (None, None, q_rows_pad, DSPARK_HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)
            ),
            scratch_shapes=[
                pltpu.VMEM((2, PAGE_SIZE, DSPARK_HEAD_DIM), jnp.bfloat16),
                pltpu.VMEM((2, PAGE_SIZE, DSPARK_HEAD_DIM), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        )
        out_pad = pl.pallas_call(
            functools.partial(
                _dspark_block_decode_local_ring_kernel,
                ring_pages=ring_pages,
                block_size=block_size,
                sliding_window_size=sliding_window_size,
                sm_scale=sm_scale,
                q_rows_pad=q_rows_pad,
            ),
            out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, q_rows_pad, DSPARK_HEAD_DIM), jnp.bfloat16),
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
            name=f"inkling2_v5p_dspark_block_decode_local_ring{ring_pages}",
        )(bt_i32, bs_i32, q_g, k_cache, v_cache)
    else:
        max_pages = bt_i32.shape[1]
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(b_sz, h_kv),
            in_specs=[
                pl.BlockSpec((None, None, q_rows_pad, DSPARK_HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(
                (None, None, q_rows_pad, DSPARK_HEAD_DIM), lambda b, kh, *_: (b, kh, 0, 0)
            ),
            scratch_shapes=[
                pltpu.SMEM((max_pages,), jnp.int32),
                pltpu.SemaphoreType.DMA,
                pltpu.VMEM((2, PAGE_SIZE, DSPARK_HEAD_DIM), jnp.bfloat16),
                pltpu.VMEM((2, PAGE_SIZE, DSPARK_HEAD_DIM), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        )
        out_pad = pl.pallas_call(
            functools.partial(
                _dspark_block_decode_local_linear_kernel,
                block_size=block_size,
                sliding_window_size=sliding_window_size,
                sm_scale=sm_scale,
                q_rows_pad=q_rows_pad,
            ),
            out_shape=jax.ShapeDtypeStruct((b_sz, h_kv, q_rows_pad, DSPARK_HEAD_DIM), jnp.bfloat16),
            grid_spec=grid_spec,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
            name="inkling2_v5p_dspark_block_decode_local_linear",
        )(bs_i32, q_g, bt_i32, k_cache, v_cache)

    return _unpack_dspark_out(out_pad, b_sz, block_size, h_kv, gqa, DSPARK_HEAD_DIM)


# ===========================================================================
# 3. Global Layer 2 Split-K Bidirectional Block-Decode Kernel (SMEM-Safe 512K!)
# ===========================================================================
def _dspark_block_decode_global_splitk_kernel(
    # SMEM scalar prefetch: ONLY block_starts (B * 4 B) -> O(max_pages) SMEM independent of B!
    block_starts_smem,  # (B,) int32
    # VMEM BlockSpec input
    q_ref,              # (q_rows_pad, 128) bf16 (48, 128 for block=8, gqa=6)
    # HBM linear page table + BF16 paged KV caches
    block_tables_hbm,   # (B, max_pages) int32
    k_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    v_cache_hbm,        # (num_pages, H_kv, 128, 128) bf16
    # VMEM BlockSpec outputs (native 4096 B-aligned (48, 128) f32 tiles per split)
    out_part_ref,       # (q_rows_pad, 128) f32
    lse_part_ref,       # (q_rows_pad, 128) f32 (broadcast per-row split LSE, -inf when empty)
    # Per-batch SMEM page-table row + DMA semaphore (10 KiB @ 2560p, 16 KiB @ 4096p!)
    bt_row_smem,        # (max_pages,) int32
    bt_sem,             # DMA semaphore
    # Scratch VMEM double buffers + DMA semaphores
    k_vmem,             # (2, 128, 128) bf16
    v_vmem,             # (2, 128, 128) bf16
    k_sems,             # DMA semaphore (2,)
    v_sems,             # DMA semaphore (2,)
    *,
    num_splits: int,
    block_size: int,
    sm_scale: float,
    q_rows_pad: int,
):
    b = pl.program_id(0)
    kh = pl.program_id(1)
    split_idx = pl.program_id(2)

    seq_len = block_starts_smem[b] + jnp.int32(block_size)
    num_active_pages = (seq_len + jnp.int32(PAGE_SIZE - 1)) >> 7

    if num_splits == 1:
        pages_per_split = num_active_pages
    elif (num_splits & (num_splits - 1)) == 0:
        split_shift = num_splits.bit_length() - 1
        pages_per_split = (num_active_pages + jnp.int32(num_splits - 1)) >> split_shift
    else:
        pages_per_split = (num_active_pages + jnp.int32(num_splits - 1)) // num_splits

    p_start_raw = split_idx * pages_per_split
    p_end = jnp.minimum(p_start_raw + pages_per_split, num_active_pages)
    p_start = jnp.minimum(p_start_raw, p_end)
    has_part = p_start < p_end

    q_tile = q_ref[...]  # (q_rows_pad, 128) bf16

    def _start_kv_dma(p_idx):
        phys_page = bt_row_smem[p_idx]
        slot = p_idx & 1
        pltpu.make_async_copy(
            k_cache_hbm.at[phys_page, kh, :, :], k_vmem.at[slot], k_sems.at[slot]
        ).start()
        pltpu.make_async_copy(
            v_cache_hbm.at[phys_page, kh, :, :], v_vmem.at[slot], v_sems.at[slot]
        ).start()

    def _wait_kv_dma(p_idx):
        phys_page = bt_row_smem[p_idx]
        slot = p_idx & 1
        pltpu.make_async_copy(
            k_cache_hbm.at[phys_page, kh, :, :], k_vmem.at[slot], k_sems.at[slot]
        ).wait()
        pltpu.make_async_copy(
            v_cache_hbm.at[phys_page, kh, :, :], v_vmem.at[slot], v_sems.at[slot]
        ).wait()

    # Empty splits (p_start >= p_end) execute ZERO DMAs (not even block_tables) and 0 iterations!
    @pl.when(has_part)
    def _load_bt_and_start_first():
        bt_copy = pltpu.make_async_copy(block_tables_hbm.at[b, :], bt_row_smem, bt_sem)
        bt_copy.start()
        bt_copy.wait()
        _start_kv_dma(p_start)

    row_offsets = jax.lax.broadcasted_iota(jnp.int32, (PAGE_SIZE, DSPARK_HEAD_DIM), 0)
    col_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)
    zero_bf16 = jnp.bfloat16(0.0)
    neg_large = jnp.float32(-1e30)
    scale_f32 = jnp.float32(sm_scale * LOG2E)

    init_m = jnp.full((q_rows_pad, 1), -1e30, dtype=jnp.float32)
    init_l = jnp.zeros((q_rows_pad, 1), dtype=jnp.float32)
    init_acc = jnp.zeros((q_rows_pad, DSPARK_HEAD_DIM), dtype=jnp.float32)

    def page_body(p_idx, state):
        m_prev, l_prev, acc_prev = state

        @pl.when(p_idx + 1 < p_end)
        def _prefetch_next():
            _start_kv_dma(p_idx + 1)

        _wait_kv_dma(p_idx)
        slot = p_idx & 1

        page_start_pos = p_idx * PAGE_SIZE
        valid_row = (page_start_pos + row_offsets) < seq_len
        k_page = jnp.where(valid_row, k_vmem[slot], zero_bf16)  # (128, 128) bf16
        v_page = jnp.where(valid_row, v_vmem[slot], zero_bf16)  # (128, 128) bf16

        scores = (
            jax.lax.dot_general(
                q_tile,
                k_page,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            * scale_f32
        )

        valid_col = ((page_start_pos + col_offsets) < seq_len)[None, :]
        scores = jnp.where(valid_col, scores, neg_large)

        m_block = jnp.max(scores, axis=-1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_block)
        alpha = jnp.exp2(m_prev - m_new)
        p_exp = jnp.where(valid_col, jnp.exp2(scores - m_new), jnp.float32(0.0))
        l_new = l_prev * alpha + jnp.sum(p_exp, axis=-1, keepdims=True)
        pv = jax.lax.dot_general(
            p_exp.astype(jnp.bfloat16),
            v_page,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        acc_new = acc_prev * alpha + pv
        return (m_new, l_new, acc_new)

    m_final, l_final, acc_final = jax.lax.fori_loop(
        p_start, p_end, page_body, (init_m, init_l, init_acc)
    )

    safe_l = jnp.where(has_part, l_final, jnp.float32(1.0))
    out_part = jnp.where(has_part, acc_final / safe_l, jnp.float32(0.0))
    lse_part_col = jnp.where(has_part, m_final * jnp.float32(_LN2) + jnp.log(safe_l), jnp.float32(-jnp.inf))

    out_part_ref[...] = out_part
    lse_part_ref[...] = jnp.broadcast_to(lse_part_col, (q_rows_pad, DSPARK_HEAD_DIM))


def dspark_block_decode_global_splitk_pallas(
    q: jax.Array,               # (B, block_size, H_q, 128) bf16
    k_cache: jax.Array,         # (num_pages, H_kv, 128, 128) bf16
    v_cache: jax.Array,         # (num_pages, H_kv, 128, 128) bf16
    block_tables: jax.Array,    # (B, max_pages) int32
    block_starts: jax.Array,    # (B,) int32
    *,
    num_splits: int | None = None,
    scale: float | None = None,
    return_packed: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Pallas TPU v5p Split-K bidirectional block decode for DSpark global layer 2.

    Runs `grid = (B, H_kv, num_splits)` with all-parallel `dimension_semantics`, streaming ONLY
    the active sequence's `block_tables[b, :]` row into SMEM (`10-16 KiB` at 291K-512K) so
    large batches never overflow v5p's 1 MiB SMEM. Empty splits perform ZERO DMAs.

    Returns:
      - If `return_packed=False` (default):
        `(out_parts (B, block_size, H_q, num_splits, 128) f32,
          lse_parts (B, block_size, H_q, num_splits) f32)`.
      - If `return_packed=True` (zero-reshape handoff into `dspark_splitk_merge_pallas`):
        `(out_parts_pad (B, H_kv, num_splits, q_rows_pad, 128) f32,
          lse_parts_pad (B, H_kv, num_splits, q_rows_pad, 128) f32)`.
    """
    b_sz, block_size, h_q, h_kv, gqa = _validate_dspark_bf16_kv(
        q, k_cache, v_cache, block_tables, block_starts
    )
    max_pages = block_tables.shape[1]
    if num_splits is None:
        num_splits = choose_num_splits(b_sz, max_pages * PAGE_SIZE, h_kv=h_kv)
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")

    sm_scale = (1.0 / math.sqrt(DSPARK_HEAD_DIM)) if scale is None else scale
    q_g, q_rows, q_rows_pad = _pack_dspark_q(q, b_sz, block_size, h_kv, gqa, DSPARK_HEAD_DIM)
    bs_i32 = block_starts.astype(jnp.int32)
    bt_i32 = block_tables.astype(jnp.int32)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(b_sz, h_kv, num_splits),
        in_specs=[
            pl.BlockSpec((None, None, q_rows_pad, DSPARK_HEAD_DIM), lambda b, kh, s, *_: (b, kh, 0, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec(
                (None, None, None, q_rows_pad, DSPARK_HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)
            ),
            pl.BlockSpec(
                (None, None, None, q_rows_pad, DSPARK_HEAD_DIM), lambda b, kh, s, *_: (b, kh, s, 0, 0)
            ),
        ],
        scratch_shapes=[
            pltpu.SMEM((max_pages,), jnp.int32),
            pltpu.SemaphoreType.DMA,
            pltpu.VMEM((2, PAGE_SIZE, DSPARK_HEAD_DIM), jnp.bfloat16),
            pltpu.VMEM((2, PAGE_SIZE, DSPARK_HEAD_DIM), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )

    out_pad, lse_pad = pl.pallas_call(
        functools.partial(
            _dspark_block_decode_global_splitk_kernel,
            num_splits=num_splits,
            block_size=block_size,
            sm_scale=sm_scale,
            q_rows_pad=q_rows_pad,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, q_rows_pad, DSPARK_HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((b_sz, h_kv, num_splits, q_rows_pad, DSPARK_HEAD_DIM), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        ),
        name=f"inkling2_v5p_dspark_global_splitk_s{num_splits}",
    )(bs_i32, q_g, bt_i32, k_cache, v_cache)

    if return_packed:
        return out_pad, lse_pad

    out_parts = jnp.transpose(
        out_pad[:, :, :, :q_rows, :].reshape(b_sz, h_kv, num_splits, block_size, gqa, DSPARK_HEAD_DIM),
        (0, 3, 1, 4, 2, 5),
    ).reshape(b_sz, block_size, h_q, num_splits, DSPARK_HEAD_DIM)
    lse_parts = jnp.transpose(
        lse_pad[:, :, :, :q_rows, 0].reshape(b_sz, h_kv, num_splits, block_size, gqa),
        (0, 3, 1, 4, 2),
    ).reshape(b_sz, block_size, h_q, num_splits)
    return out_parts, lse_parts


# ===========================================================================
# 4. Zero-Temp Split-K FlashDecoding Merge Kernel (`temp = 0 B` on packed tiles!)
# ===========================================================================
def _dspark_splitk_merge_kernel(
    out_parts_ref,  # (num_splits, q_rows_pad, 128) f32
    lse_parts_ref,  # (num_splits, q_rows_pad, 128) f32 (broadcast per-row split LSE)
    out_ref,        # (q_rows_pad, 128) bf16
    *,
    num_splits: int,
    q_rows_pad: int,
):
    thresh = jnp.float32(_EMPTY_LSE_THRESHOLD)
    zero_f32 = jnp.float32(0.0)

    # Pass 1: exact global max across all valid splits (no logaddexp, zero -inf NaN)
    m_all = jnp.full((q_rows_pad, DSPARK_HEAD_DIM), -1e30, dtype=jnp.float32)
    if num_splits <= 16:
        for s in range(num_splits):
            lse_s = lse_parts_ref[s]
            valid_s = lse_s > thresh
            lse_s_safe = jnp.where(valid_s, lse_s, m_all)
            m_all = jnp.maximum(m_all, lse_s_safe)
    else:
        def _max_body(s, m_curr):
            lse_s = lse_parts_ref[s]
            valid_s = lse_s > thresh
            lse_s_safe = jnp.where(valid_s, lse_s, m_curr)
            return jnp.maximum(m_curr, lse_s_safe)

        m_all = jax.lax.fori_loop(0, num_splits, _max_body, m_all)

    # Pass 2: exact FlashDecoding weighted reduction across all valid splits (TPU-native exp2)
    log2e = jnp.float32(LOG2E)
    denom = jnp.zeros((q_rows_pad, DSPARK_HEAD_DIM), dtype=jnp.float32)
    num = jnp.zeros((q_rows_pad, DSPARK_HEAD_DIM), dtype=jnp.float32)
    if num_splits <= 16:
        for s in range(num_splits):
            lse_s = lse_parts_ref[s]
            out_s = out_parts_ref[s]
            valid_s = lse_s > thresh
            lse_s_safe = jnp.where(valid_s, lse_s, m_all)
            w_s = jnp.where(valid_s, jnp.exp2((lse_s_safe - m_all) * log2e), zero_f32)
            denom = denom + w_s
            num = num + jnp.where(valid_s, out_s * w_s, zero_f32)
    else:
        def _sum_body(s, state):
            denom_curr, num_curr = state
            lse_s = lse_parts_ref[s]
            out_s = out_parts_ref[s]
            valid_s = lse_s > thresh
            lse_s_safe = jnp.where(valid_s, lse_s, m_all)
            w_s = jnp.where(valid_s, jnp.exp2((lse_s_safe - m_all) * log2e), zero_f32)
            return (
                denom_curr + w_s,
                num_curr + jnp.where(valid_s, out_s * w_s, zero_f32),
            )

        denom, num = jax.lax.fori_loop(0, num_splits, _sum_body, (denom, num))

    out_ref[...] = (num / denom).astype(jnp.bfloat16)


def _infer_h_kv_from_hq(h_q: int) -> int:
    if h_q % 6 == 0:
        return h_q // 6
    if h_q % DSPARK_KV_HEADS_PER_CHIP == 0:
        return DSPARK_KV_HEADS_PER_CHIP
    return h_q


def dspark_splitk_merge_pallas(
    out_parts: jax.Array,   # packed (B, H_kv, S, q_rows_pad, 128) OR unpacked (B, block, H_q, S, 128) f32
    lse_parts: jax.Array,   # packed (B, H_kv, S, q_rows_pad, 128) OR unpacked (B, block, H_q, S) f32
    *,
    block_size: int = DSPARK_BLOCK_SIZE,
    h_q: int | None = None,
    h_kv: int | None = None,
    return_packed: bool = False,
) -> jax.Array:
    """Fused Pallas TPU v5p Split-K reduction for DSpark global layer 2 (zero gate sink).

    Accepts either:
      - Pre-packed `(B, H_kv, S, q_rows_pad, 128)` f32 tiles from
        `dspark_block_decode_global_splitk_pallas(..., return_packed=True)`
        (identified unambiguously by `lse_parts.ndim == 5`; achieves **`temp = 0 B`** when
        `return_packed=True`!).
      - Public unpacked `out_parts (B, block_size, H_q, S, 128)` f32 and
        `lse_parts (B, block_size, H_q, S)` f32 (`lse_parts.ndim == 4`).

    Returns final `bf16` attention output `(B, block_size, H_q, 128)` (or
    `(B, H_kv, q_rows_pad, 128)` when `return_packed=True`).
    """
    is_packed = lse_parts.ndim == 5
    if is_packed:
        if out_parts.shape != lse_parts.shape:
            raise ValueError(
                f"Packed out_parts {out_parts.shape} and lse_parts {lse_parts.shape} must match"
            )
        b_sz, h_kv_p, num_splits, q_rows_pad, d = out_parts.shape
        if d != DSPARK_HEAD_DIM or q_rows_pad % 8 != 0:
            raise ValueError(
                f"Expected packed tiles (..., mult_of_8, {DSPARK_HEAD_DIM}), got {out_parts.shape}"
            )
        if h_kv is not None and h_kv != h_kv_p:
            raise ValueError(f"h_kv={h_kv} disagrees with packed H_kv={h_kv_p}")
        h_kv_resolved = h_kv_p
        out_parts_pad = out_parts if out_parts.dtype == jnp.float32 else out_parts.astype(jnp.float32)
        lse_parts_pad = lse_parts if lse_parts.dtype == jnp.float32 else lse_parts.astype(jnp.float32)
        if not return_packed:
            if h_q is not None:
                if h_q % h_kv_resolved != 0:
                    raise ValueError(f"h_q={h_q} not divisible by h_kv={h_kv_resolved}")
                gqa_resolved = h_q // h_kv_resolved
            else:
                if q_rows_pad % block_size != 0:
                    raise ValueError(
                        f"Cannot infer gqa from q_rows_pad={q_rows_pad}, block_size={block_size}; "
                        f"pass h_q explicitly"
                    )
                gqa_resolved = q_rows_pad // block_size
        else:
            gqa_resolved = None
    elif lse_parts.ndim == 4 and out_parts.ndim == 5:
        b_sz, blk_in, h_q_in, num_splits, d = out_parts.shape
        if d != DSPARK_HEAD_DIM:
            raise ValueError(f"Expected head_dim={DSPARK_HEAD_DIM}, got {d}")
        if lse_parts.shape != (b_sz, blk_in, h_q_in, num_splits):
            raise ValueError(
                f"Expected lse_parts {(b_sz, blk_in, h_q_in, num_splits)}, got {lse_parts.shape}"
            )
        block_size = blk_in
        h_kv_resolved = _infer_h_kv_from_hq(h_q_in) if h_kv is None else h_kv
        if h_q_in % h_kv_resolved != 0:
            raise ValueError(f"H_q={h_q_in} not divisible by H_kv={h_kv_resolved}")
        gqa_resolved = h_q_in // h_kv_resolved
        q_rows = block_size * gqa_resolved
        q_rows_pad = ((q_rows + 7) // 8) * 8
        pad_rows = q_rows_pad - q_rows

        op_g = jnp.transpose(
            out_parts.astype(jnp.float32).reshape(
                b_sz, block_size, h_kv_resolved, gqa_resolved, num_splits, d
            ),
            (0, 2, 4, 1, 3, 5),
        ).reshape(b_sz, h_kv_resolved, num_splits, q_rows, d)
        lp_g = jnp.transpose(
            lse_parts.astype(jnp.float32).reshape(
                b_sz, block_size, h_kv_resolved, gqa_resolved, num_splits
            ),
            (0, 2, 4, 1, 3),
        ).reshape(b_sz, h_kv_resolved, num_splits, q_rows, 1)
        if pad_rows > 0:
            op_g = jnp.pad(op_g, ((0, 0), (0, 0), (0, 0), (0, pad_rows), (0, 0)))
            lp_g = jnp.pad(
                lp_g,
                ((0, 0), (0, 0), (0, 0), (0, pad_rows), (0, 0)),
                constant_values=-jnp.inf,
            )
        out_parts_pad = op_g
        lse_parts_pad = jnp.broadcast_to(
            lp_g, (b_sz, h_kv_resolved, num_splits, q_rows_pad, d)
        )
    else:
        raise ValueError(
            f"Unsupported out_parts/lse_parts shapes: {out_parts.shape}, {lse_parts.shape}"
        )

    out_pad = pl.pallas_call(
        functools.partial(
            _dspark_splitk_merge_kernel,
            num_splits=num_splits,
            q_rows_pad=q_rows_pad,
        ),
        out_shape=jax.ShapeDtypeStruct((b_sz, h_kv_resolved, q_rows_pad, DSPARK_HEAD_DIM), jnp.bfloat16),
        grid=(b_sz, h_kv_resolved),
        in_specs=[
            pl.BlockSpec(
                (None, None, num_splits, q_rows_pad, DSPARK_HEAD_DIM), lambda b, kh: (b, kh, 0, 0, 0)
            ),
            pl.BlockSpec(
                (None, None, num_splits, q_rows_pad, DSPARK_HEAD_DIM), lambda b, kh: (b, kh, 0, 0, 0)
            ),
        ],
        out_specs=pl.BlockSpec(
            (None, None, q_rows_pad, DSPARK_HEAD_DIM), lambda b, kh: (b, kh, 0, 0)
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        name=f"inkling2_v5p_dspark_splitk_merge_s{num_splits}",
    )(out_parts_pad, lse_parts_pad)

    if return_packed:
        return out_pad
    assert gqa_resolved is not None
    return _unpack_dspark_out(out_pad, b_sz, block_size, h_kv_resolved, gqa_resolved, DSPARK_HEAD_DIM)


# ===========================================================================
# 5. Unified Dispatcher for All 5 DSpark Layers (Local SWA & Global Layer 2)
# ===========================================================================
def dspark_block_decode_pallas(
    q: jax.Array,               # (B, block_size, H_q, 128) bf16
    k_cache: jax.Array,         # (num_pages, H_kv, 128, 128) bf16
    v_cache: jax.Array,         # (num_pages, H_kv, 128, 128) bf16
    block_tables: jax.Array,    # (B, max_pages) or (B, ring_pages) int32
    block_starts: jax.Array,    # (B,) int32
    *,
    is_local: bool,
    sliding_window_size: int = DSPARK_SLIDING_WINDOW_SIZE,
    ring_pages: int | None = None,
    num_splits: int | None = None,
    scale: float | None = None,
) -> jax.Array:
    """Unified Pallas TPU v5p dispatcher for DSpark bidirectional 8-token block decode.

    - `is_local=True` (layers `[0, 1, 3, 4]`): calls `dspark_block_decode_local_pallas`
      (supporting both O(1) `ring_pages >= 10` and linear `block_tables`).
    - `is_local=False` (global layer `2`): picks `num_splits` via `choose_num_splits` (when
      `None`) and runs the zero-reshape packed pipeline
      `dspark_block_decode_global_splitk_pallas(..., return_packed=True)` ->
      `dspark_splitk_merge_pallas(..., return_packed=True)` -> unpack to `(B, block_size, H_q, 128)` bf16.
    """
    if is_local:
        return dspark_block_decode_local_pallas(
            q,
            k_cache,
            v_cache,
            block_tables,
            block_starts,
            sliding_window_size=sliding_window_size,
            ring_pages=ring_pages,
            scale=scale,
        )

    if ring_pages is not None:
        raise ValueError("Global DSpark layer (is_local=False) does not support ring_pages")

    b_sz, block_size, h_q, h_kv, gqa = _validate_dspark_bf16_kv(
        q, k_cache, v_cache, block_tables, block_starts
    )
    if num_splits is None:
        num_splits = choose_num_splits(b_sz, block_tables.shape[1] * PAGE_SIZE, h_kv=h_kv)

    out_parts_pad, lse_parts_pad = dspark_block_decode_global_splitk_pallas(
        q,
        k_cache,
        v_cache,
        block_tables,
        block_starts,
        num_splits=num_splits,
        scale=scale,
        return_packed=True,
    )
    out_pad = dspark_splitk_merge_pallas(
        out_parts_pad,
        lse_parts_pad,
        block_size=block_size,
        h_q=h_q,
        h_kv=h_kv,
        return_packed=True,
    )
    return _unpack_dspark_out(out_pad, b_sz, block_size, h_kv, gqa, DSPARK_HEAD_DIM)


__all__ = [
    "ALLOWED_NUM_SPLITS",
    "DSPARK_BF16_KV_BYTES_PER_HEAD_TOKEN",
    "DSPARK_BLOCK_SIZE",
    "DSPARK_HEAD_DIM",
    "DSPARK_MIN_RING_PAGES",
    "DSPARK_RMS_NORM_EPS",
    "DSPARK_ROPE_THETA",
    "DSPARK_SLIDING_WINDOW_SIZE",
    "PAGE_SIZE",
    "choose_num_splits",
    "dspark_block_decode_global_splitk_pallas",
    "dspark_block_decode_local_pallas",
    "dspark_block_decode_pallas",
    "dspark_min_ring_pages",
    "dspark_qk_norm_rope_pallas",
    "dspark_splitk_merge_pallas",
    "scatter_dspark_kv_bf16",
]
