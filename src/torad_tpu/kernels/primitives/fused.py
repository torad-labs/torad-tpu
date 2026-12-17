"""VMEM-Fused v3 Operations for 4-Chip TPU v5p-8 Inference (`live_tpu_v3_runner.py`).

Eliminates three major memory-bandwidth & launch bottlenecks in `live_tpu_v3_runner.py`:

  1. `attn_res_mix_norm_v3`:
       - Replaces the 97x/step `(9, B, Q, 4608) float32` `jnp.concatenate` (`3.09 GB/step` at
         `B=24, Q=8`) + separate `_rms_norm` HBM round-trip with:
         (a) A single-pass VMEM Pallas TPU `v5p` kernel (`bt=16` token tiles, `~1.3 MiB` VMEM)
             that streams `blocks_normed (8, bt, D) bf16` + `cur (bt, D) bf16` from HBM3 ONCE,
             computes gamma-free `cur_norm`, scores all `Q_m` (`1` or `3`) queries with SMEM
             scalar-prefetched `n_blocks` masking, mixes in FP32, applies `has_attn_res` and
             post-mix `norm_weight` RMSNorm in VMEM, and writes `(Q_m, B, Q, D) bf16` directly
             with zero intermediate HBM writes (`temp_bytes = 0 B` on `bt`-aligned tokens).
         (b) A zero-concat pure-JAX path (`use_pallas=False`) using mixed-dtype `lax.dot_general`
             directly on `bf16` `blocks_normed` without `astype(f32)` or `(9, B, Q, D)` concat.

  2. Zero-Cost 64-Column Mega-GEMM Sink & Dynamic-Conv Packing:
       - `pack_swa_qkvgrs_np` / `split_swa_qkvgrs`: packs SWA `w_sink (D, 12)` into the 64
         MXU pad columns of `w_qkvgr (D, 3776) -> (D, 3840)` (`30 * 128`), eliminating 40
         separate `inp @ w_sink` matmuls/step at zero extra MXU cost (using 2-slice INT8
         residual encoding inside the free zero-pad lanes for ~14-bit effective weight precision).
       - `pack_glob_qgrs_np` / `split_glob_qgrs`: packs Global `w_sink (D, 12)` into the 64
         MXU pad columns of `w_qgr (D, 3264) -> (D, 3328)` (`26 * 128`), eliminating 8 matmuls/step.
       - `pack_glob_kv_dyn_np` / `split_glob_kv_dyn`: packs Global `k_conv_proj` / `v_conv_proj`
         `(D, 8)` alongside `w_k` / `w_v` `(D, 256) -> (D, 384)` (`3 * 128`), eliminating 16
         separate `inp_kv @ conv_proj` matmuls/step.

  3. Fused DSpark RMSNorm + Full-Lane `pltpu.roll` NeoX RoPE & INT8 Context KV Two-Way Attention:
       - `dspark_rms_rope_v3` / `dspark_qk_rms_rope_v3`: fuses per-head `_rms_norm` + NeoX RoPE
         using full 128-lane `pltpu.roll(..., shift=64, axis=1)` on TPU `v5p` (or zero-concat
         `(..., 2, 64)` view rotation on CPU), eliminating minor-axis `[:64]`/`[64:]` slice+concat.
       - `quantize_dspark_ctx_kv_i8` & `dspark_two_way_attn_v3`: halves DSpark context KV HBM3
         footprint and bandwidth via per-token INT8 context KV + deferred 1D scale multiplication
         on both `Q @ K_ctx^T` and `P_ctx @ V_ctx` while also supporting `bf16` context KV.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np

from torad_tpu.kernels.defaults import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    RMS_NORM_EPS,
    SCONV_KERNEL_SIZE,
)

LOG2E: float = 1.4426950408889634
NEG_INF: float = -1e30
DSPARK_ROPE_FREQ_BASE: float = 1_000_000.0

# Exact TP=4 per-chip column counts for Inkling 2 Small Mega-GEMMs
SWA_Q_COLS: int = Q_HEADS_PER_CHIP * HEAD_DIM          # 1536
SWA_GATE_COLS: int = Q_HEADS_PER_CHIP * HEAD_DIM       # 1536
SWA_KV_COLS: int = KV_HEADS_PER_CHIP * HEAD_DIM        # 256
SWA_REL_COLS: int = Q_HEADS_PER_CHIP * D_REL           # 192
SWA_QKVGR_COLS: int = 3776                             # 1536 + 1536 + 256 + 256 + 192
SWA_SINK_COLS: int = Q_HEADS_PER_CHIP                  # 12
SWA_QKVGRS_PADDED_COLS: int = 3840                     # 30 * 128 (uses 64 existing MXU pad cols)

GLOB_QGR_COLS: int = 3264                              # 1536 + 1536 + 192
GLOB_SINK_COLS: int = Q_HEADS_PER_CHIP                 # 12
GLOB_QGRS_PADDED_COLS: int = 3328                      # 26 * 128 (uses 64 existing MXU pad cols)

GLOB_KV_COLS: int = KV_HEADS_PER_CHIP * HEAD_DIM       # 256
GLOB_CONV_DYN_COLS: int = KV_HEADS_PER_CHIP * SCONV_KERNEL_SIZE  # 8
GLOB_KV_DYN_PADDED_COLS: int = 384                     # 3 * 128

__all__ = [
    "DSPARK_ROPE_FREQ_BASE",
    "GLOB_CONV_DYN_COLS",
    "GLOB_KV_COLS",
    "GLOB_KV_DYN_PADDED_COLS",
    "GLOB_QGRS_PADDED_COLS",
    "GLOB_QGR_COLS",
    "GLOB_SINK_COLS",
    "SWA_QKVGRS_PADDED_COLS",
    "SWA_QKVGR_COLS",
    "SWA_SINK_COLS",
    "attn_res_mix_norm_jax_v3",
    "attn_res_mix_norm_pallas_v3",
    "attn_res_mix_norm_v3",
    "dspark_paged_two_way_attn_v3",
    "dspark_qk_rms_rope_v3",
    "dspark_rms_rope_jax_v3",
    "dspark_rms_rope_pallas_v3",
    "dspark_rms_rope_v3",
    "dspark_two_way_attn_v3",
    "pack_glob_kv_dyn_np",
    "pack_glob_qgrs_np",
    "pack_swa_qkvgrs_np",
    "post_conv_res_m1_pallas_v3",
    "post_conv_res_q8_pallas_v3",
    "quantize_dspark_ctx_kv_i8",
    "split_glob_kv_dyn",
    "split_glob_qgrs",
    "split_swa_qkvgrs",
]


def _is_tpu_backend() -> bool:
    return jax.default_backend() == "tpu"


def _is_static_python_bool(val: object) -> bool:
    return isinstance(val, (bool, np.bool_))


# ===========================================================================
# 1. Zero-Concat Single-Pass VMEM Block Attention Residuals + Fused RMSNorm
# ===========================================================================
def _normalize_query_and_norm_w(
    query: jax.Array,
    norm_weight: jax.Array | None,
    d: int,
) -> tuple[jax.Array, jax.Array | None, int]:
    if query.ndim == 1:
        if query.shape != (d,):
            raise ValueError(f"Expected 1D query shape ({d},), got {query.shape}")
        q_2d = query.astype(jnp.float32)[None, :]
    elif query.ndim == 2:
        if query.shape[1] != d or query.shape[0] < 1:
            raise ValueError(f"Expected 2D query shape (Q_m, {d}), got {query.shape}")
        q_2d = query.astype(jnp.float32)
    else:
        raise ValueError(f"query must be 1D (D,) or 2D (Q_m, D), got {query.shape}")

    q_m = int(q_2d.shape[0])
    if norm_weight is None:
        return q_2d, None, q_m

    if norm_weight.ndim == 1:
        if norm_weight.shape != (d,):
            raise ValueError(f"Expected 1D norm_weight shape ({d},), got {norm_weight.shape}")
        nw_2d = jnp.broadcast_to(norm_weight.astype(jnp.float32)[None, :], (q_m, d))
    elif norm_weight.ndim == 2:
        if norm_weight.shape == (q_m, d):
            nw_2d = norm_weight.astype(jnp.float32)
        elif norm_weight.shape == (1, d) and q_m > 1:
            nw_2d = jnp.broadcast_to(norm_weight.astype(jnp.float32), (q_m, d))
        else:
            raise ValueError(
                f"Expected 2D norm_weight shape ({q_m}, {d}), got {norm_weight.shape}"
            )
    else:
        raise ValueError(f"norm_weight must be 1D or 2D, got {norm_weight.shape}")
    return q_2d, nw_2d, q_m


def _is_compact_m1_blocks(blocks_normed: jax.Array, cur: jax.Array) -> bool:
    """Detect compact 8-sublane B=1 layout: `blocks_normed: (8, D)` with `cur: (8, D)` (row 0 live)."""
    return (
        blocks_normed.ndim == 2
        and cur.ndim == 2
        and int(cur.shape[0]) == 8
        and int(blocks_normed.shape[0]) == 8
        and int(blocks_normed.shape[1]) == int(cur.shape[1])
    )


def _validate_attn_res_inputs(
    blocks_normed: jax.Array,
    cur: jax.Array,
    query: jax.Array,
    norm_weight: jax.Array | None,
    squeeze_single: bool,
) -> tuple[int, tuple[int, ...], int, int, jax.Array, jax.Array | None, int]:
    if cur.ndim < 2:
        raise ValueError(f"Expected cur with shape (..., D) and ndim >= 2, got {cur.shape}")
    lead_shape = cur.shape[:-1]
    d = int(cur.shape[-1])
    is_compact = _is_compact_m1_blocks(blocks_normed, cur)
    if (not is_compact) and (blocks_normed.ndim != cur.ndim + 1 or blocks_normed.shape[1:] != cur.shape):
        raise ValueError(
            f"Expected blocks_normed shape (N_BLOCKS, *cur.shape) = (N_BLOCKS, *{cur.shape}), "
            f"got {blocks_normed.shape}"
        )
    n_stack = int(blocks_normed.shape[0])
    if n_stack < 1:
        raise ValueError(f"blocks_normed must have N_BLOCKS >= 1, got {n_stack}")
    q_2d, nw_2d, q_m = _normalize_query_and_norm_w(query, norm_weight, d)
    if squeeze_single and q_m != 1:
        raise ValueError(f"squeeze_single=True requires Q_m == 1, got Q_m={q_m}")
    t_orig = math.prod(lead_shape)
    return n_stack, lead_shape, t_orig, d, q_2d, nw_2d, q_m


def attn_res_mix_norm_jax_v3(
    blocks_normed: jax.Array,
    n_blocks: jax.Array | int,
    cur: jax.Array,
    query: jax.Array,
    norm_weight: jax.Array | None = None,
    *,
    has_attn_res: jax.Array | bool | None = None,
    eps: float = RMS_NORM_EPS,
    squeeze_single: bool = False,
) -> jax.Array:
    """Zero-concat pure-JAX v3 Block Attention Residuals + optional fused post-mix RMSNorm.

    Avoids both `blocks_normed.astype(jnp.float32)` and `(9, B, Q, D)` `jnp.concatenate` by
    applying `jax.lax.dot_general(..., preferred_element_type=jnp.float32)` directly to
    `bf16` `blocks_normed` and `cur_norm`, mixing into FP32, and fusing post-mix RMSNorm.
    """
    n_stack, lead_shape, t_orig, d, q_2d, nw_2d, q_m = _validate_attn_res_inputs(
        blocks_normed, cur, query, norm_weight, squeeze_single
    )
    if t_orig == 0:
        out_shape = lead_shape + (d,) if squeeze_single else (q_m,) + lead_shape + (d,)
        return jnp.empty(out_shape, dtype=jnp.bfloat16)

    if _is_compact_m1_blocks(blocks_normed, cur):
        # Compact B=1 fallback (CPU / unit tests): compute exact row-0 output and zero-pad rows 1..7
        y0 = attn_res_mix_norm_jax_v3(
            blocks_normed[:, None, :],
            n_blocks,
            cur[0:1, :],
            query,
            norm_weight,
            has_attn_res=has_attn_res,
            eps=eps,
            squeeze_single=squeeze_single,
        )
        if squeeze_single:
            return jnp.pad(y0, ((0, 7), (0, 0)))
        return jnp.pad(y0, ((0, 0), (0, 7), (0, 0)))

    cur_flat = cur.reshape(t_orig, d)
    cur_f32 = cur_flat.astype(jnp.float32)
    inv_d = 1.0 / float(d)

    # Static Python False shortcut (e.g. unrolled SWA layer 0): never touches blocks_normed!
    if _is_static_python_bool(has_attn_res) and not bool(has_attn_res):
        if nw_2d is not None:
            rstd = jax.lax.rsqrt(jnp.sum(cur_f32 * cur_f32, axis=-1, keepdims=True) * inv_d + eps)
            normed_base = cur_f32 * rstd  # (T, D) f32
            out_m = (normed_base[None, :, :] * nw_2d[:, None, :]).astype(jnp.bfloat16)
        else:
            out_m = jnp.broadcast_to(cur_flat.astype(jnp.bfloat16)[None, :, :], (q_m, t_orig, d))
        return out_m[0].reshape(lead_shape + (d,)) if squeeze_single else out_m.reshape((q_m,) + lead_shape + (d,))

    blocks_bf16 = blocks_normed.astype(jnp.bfloat16).reshape(n_stack, t_orig, d)
    cur_rstd = jax.lax.rsqrt(jnp.sum(cur_f32 * cur_f32, axis=-1, keepdims=True) * inv_d + eps)
    # Match `_rms_norm(cur, None, eps)` bf16 rounding 1:1 with `live_tpu_v3_runner.py`
    cur_norm_bf16 = (cur_f32 * cur_rstd).astype(jnp.bfloat16)

    inv_sqrt_d = jnp.float32(1.0 / math.sqrt(float(d)))
    # Mixed-dtype dot_general: reads `blocks_bf16` directly as bf16 with FP32 accumulation!
    # scores_blk: (S, T, Q_m) f32 ; scores_cur: (T, Q_m) f32
    scores_blk = (
        jax.lax.dot_general(
            blocks_bf16,
            q_2d,
            dimension_numbers=(((2,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        * inv_sqrt_d
    )
    scores_cur = (
        jax.lax.dot_general(
            cur_norm_bf16,
            q_2d,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        * inv_sqrt_d
    )

    n_blks_i32 = jnp.asarray(n_blocks, dtype=jnp.int32).reshape(())
    valid_blk = jnp.arange(n_stack, dtype=jnp.int32) < n_blks_i32  # (S,)
    scores_blk = jnp.where(valid_blk[:, None, None], scores_blk, jnp.float32(NEG_INF))
    scores_all = jnp.concatenate([scores_blk, scores_cur[None, :, :]], axis=0)  # (S+1, T, Q_m)
    weights = jax.nn.softmax(scores_all, axis=0)                                # (S+1, T, Q_m)

    # Mix along axis S directly from bf16 blocks_bf16 + bf16 cur_norm_bf16 -> (T, Q_m, D) f32
    w_blk = weights[:n_stack]   # (S, T, Q_m) f32
    w_cur = weights[n_stack]    # (T, Q_m) f32
    mixed_tmd = (
        jax.lax.dot_general(
            w_blk,
            blocks_bf16,
            dimension_numbers=(((0,), (0,)), ((1,), (1,))),
            preferred_element_type=jnp.float32,
        )
        + w_cur[:, :, None] * cur_norm_bf16.astype(jnp.float32)[:, None, :]
    )  # (T, Q_m, D) f32

    if has_attn_res is not None and not _is_static_python_bool(has_attn_res):
        do_mix = jnp.asarray(has_attn_res, dtype=jnp.bool_).reshape(())
        mixed_tmd = jnp.where(do_mix, mixed_tmd, cur_f32[:, None, :])

    if nw_2d is not None:
        out_rstd = jax.lax.rsqrt(
            jnp.sum(mixed_tmd * mixed_tmd, axis=-1, keepdims=True) * inv_d + eps
        )
        out_tmd = (mixed_tmd * out_rstd * nw_2d[None, :, :]).astype(jnp.bfloat16)
    else:
        out_tmd = mixed_tmd.astype(jnp.bfloat16)

    if q_m == 1:
        if squeeze_single:
            return out_tmd.reshape(lead_shape + (d,))
        return out_tmd.reshape((1,) + lead_shape + (d,))
    return jnp.swapaxes(out_tmd, 0, 1).reshape((q_m,) + lead_shape + (d,))


def _cur_only_rms_norm_kernel(
    cur_ref,    # (bt, d) bf16
    *nw_and_out,
    q_m: int,
    apply_norm: bool,
    eps: float,
    out_is_2d: bool,
):
    if apply_norm:
        nw_ref, out_ref = nw_and_out
    else:
        (out_ref,) = nw_and_out
        nw_ref = None

    x_cur = cur_ref[...].astype(jnp.float32)
    inv_d = jnp.float32(1.0 / cur_ref.shape[1])
    if apply_norm:
        assert nw_ref is not None
        rstd = jax.lax.rsqrt(jnp.sum(x_cur * x_cur, axis=-1, keepdims=True) * inv_d + jnp.float32(eps))
        base = x_cur * rstd
        if out_is_2d:
            out_ref[...] = (base * nw_ref[0:1, :]).astype(jnp.bfloat16)
        else:
            for m in range(q_m):
                out_ref[m, :, :] = (base * nw_ref[m : m + 1, :]).astype(jnp.bfloat16)
    else:
        y = cur_ref[...].astype(jnp.bfloat16)
        if out_is_2d:
            out_ref[...] = y
        else:
            for m in range(q_m):
                out_ref[m, :, :] = y


def _attn_res_mix_norm_v3_kernel(
    *refs,
    n_stack: int,
    q_m: int,
    apply_norm: bool,
    dynamic_has_attn_res: bool,
    eps: float,
    out_is_2d: bool,
    q_is_1d: bool,
    nw_is_1d: bool,
):
    idx = 0
    nb_smem = refs[idx]
    idx += 1
    har_smem = None
    if dynamic_has_attn_res:
        har_smem = refs[idx]
        idx += 1
    blocks_ref = refs[idx]
    cur_ref = refs[idx + 1]
    q_ref = refs[idx + 2]
    idx += 3
    nw_ref = None
    if apply_norm:
        nw_ref = refs[idx]
        idx += 1
    out_ref = refs[idx]

    d = cur_ref.shape[1]
    inv_d = jnp.float32(1.0 / d)
    inv_sqrt_d = jnp.float32(1.0 / math.sqrt(float(d)))
    eps_f32 = jnp.float32(eps)
    n_blks = nb_smem[0]

    # 1. Load `cur` once into VREG/VMEM and compute gamma-free `cur_norm` (exact bf16 round)
    x_cur = cur_ref[...].astype(jnp.float32)
    cur_rstd = jax.lax.rsqrt(jnp.sum(x_cur * x_cur, axis=-1, keepdims=True) * inv_d + eps_f32)
    cur_norm = (x_cur * cur_rstd).astype(jnp.bfloat16).astype(jnp.float32)

    # Precompute SMEM scalar masks for slots 0..n_stack-1 (zero i1 vector layout hazards!)
    slot_mults = []
    slot_biases = []
    for s in range(n_stack):
        is_valid_s = jnp.int32(s) < n_blks
        slot_mults.append(jax.lax.select(is_valid_s, jnp.float32(1.0), jnp.float32(0.0)))
        slot_biases.append(jax.lax.select(is_valid_s, jnp.float32(0.0), jnp.float32(NEG_INF)))

    if dynamic_has_attn_res:
        assert har_smem is not None
        do_mix = har_smem[0] != 0
        mix_mult = jax.lax.select(do_mix, jnp.float32(1.0), jnp.float32(0.0))
        cur_mult = jax.lax.select(do_mix, jnp.float32(0.0), jnp.float32(1.0))
    else:
        mix_mult = jnp.float32(1.0)
        cur_mult = jnp.float32(0.0)

    # 2. For each query m in 0..q_m-1: stream blocks_ref[s] lazily from VMEM (eliminates 396-VREG spill!)
    for m in range(q_m):
        q_row = q_ref[...][None, :] if q_is_1d else q_ref[m : m + 1, :]  # (1, d) f32

        all_logits = []
        for s in range(n_stack):
            x_s = blocks_ref[s, :, :].astype(jnp.float32)
            raw_s = jnp.sum(x_s * q_row, axis=-1, keepdims=True) * inv_sqrt_d  # (bt, 1) f32
            all_logits.append(raw_s * slot_mults[s] + slot_biases[s])
        logit_cur = jnp.sum(cur_norm * q_row, axis=-1, keepdims=True) * inv_sqrt_d
        all_logits.append(logit_cur)

        # Unrolled (bt, 1) online max + exp + sum avoids non-8-aligned (9, bt) tensor shapes in Mosaic
        m_max = all_logits[0]
        for lg in all_logits[1:]:
            m_max = jnp.maximum(m_max, lg)
        exps = [jnp.exp(lg - m_max) for lg in all_logits]
        denom = exps[0]
        for ex in exps[1:]:
            denom = denom + ex
        inv_denom = 1.0 / denom

        mix = (exps[n_stack] * inv_denom) * cur_norm
        for s in range(n_stack):
            x_s = blocks_ref[s, :, :].astype(jnp.float32)
            mix = mix + (exps[s] * inv_denom) * x_s

        if dynamic_has_attn_res:
            mix = mix * mix_mult + x_cur * cur_mult

        if apply_norm:
            assert nw_ref is not None
            out_rstd = jax.lax.rsqrt(
                jnp.sum(mix * mix, axis=-1, keepdims=True) * inv_d + eps_f32
            )
            nw_row = nw_ref[...][None, :] if nw_is_1d else nw_ref[m : m + 1, :]  # (1, d) f32
            y_m = (mix * out_rstd * nw_row).astype(jnp.bfloat16)
        else:
            y_m = mix.astype(jnp.bfloat16)

        if out_is_2d:
            out_ref[...] = y_m
        else:
            out_ref[m, :, :] = y_m


def _attn_res_mix_norm_compact_m1_kernel(
    *refs,
    n_stack: int,
    q_m: int,
    apply_norm: bool,
    dynamic_has_attn_res: bool,
    eps: float,
    out_is_2d: bool,
    q_is_1d: bool,
    nw_is_1d: bool,
):
    """Single-shot 8-sublane compact B=1 kernel (`blocks_ref: (8, D)` = 72 KiB, 8x less HBM!).

    Row 0 of `cur_ref` `(8, D)` is the active token (rows 1..7 are zero); all 8 committed blocks
    occupy the 8 sublanes of `blocks_ref` `(8, D)` so scoring and mixing execute in ONE vectorized
    8-sublane VPU pass with zero 8-iteration loop and zero VREG spills.
    """
    idx = 0
    nb_smem = refs[idx]
    idx += 1
    har_smem = None
    if dynamic_has_attn_res:
        har_smem = refs[idx]
        idx += 1
    blocks_ref = refs[idx]  # (8, D) bf16
    cur_ref = refs[idx + 1]  # (8, D) bf16 (row 0 live, rows 1..7 zero)
    q_ref = refs[idx + 2]
    idx += 3
    nw_ref = None
    if apply_norm:
        nw_ref = refs[idx]
        idx += 1
    out_ref = refs[idx]

    d = cur_ref.shape[1]
    inv_d = jnp.float32(1.0 / d)
    inv_sqrt_d = jnp.float32(1.0 / math.sqrt(float(d)))
    eps_f32 = jnp.float32(eps)
    n_blks = nb_smem[0]

    b_mat = blocks_ref[...].astype(jnp.float32)  # (8, D) f32 -> 36 VREGs
    x_cur = cur_ref[...].astype(jnp.float32)     # (8, D) f32 (rows 1..7 == 0)
    cur_rstd = jax.lax.rsqrt(jnp.sum(x_cur * x_cur, axis=-1, keepdims=True) * inv_d + eps_f32)
    cur_norm = (x_cur * cur_rstd).astype(jnp.bfloat16).astype(jnp.float32)

    s_idx_128 = jnp.broadcast_to(jnp.arange(n_stack, dtype=jnp.int32)[:, None], (n_stack, 128))
    row0_128 = (s_idx_128 == 0).astype(jnp.float32)
    row0_col = row0_128[:, 0:1]  # (8, 1) f32
    valid_128 = (s_idx_128 < n_blks).astype(jnp.float32)
    bias_128 = (jnp.float32(1.0) - valid_128) * jnp.float32(NEG_INF)

    if dynamic_has_attn_res:
        assert har_smem is not None
        do_mix = har_smem[0] != 0
        mix_mult = jax.lax.select(do_mix, jnp.float32(1.0), jnp.float32(0.0))
        cur_mult = jax.lax.select(do_mix, jnp.float32(0.0), jnp.float32(1.0))
    else:
        mix_mult = jnp.float32(1.0)
        cur_mult = jnp.float32(0.0)

    for m in range(q_m):
        q_row = q_ref[...][None, :] if q_is_1d else q_ref[m : m + 1, :]  # (1, D) f32
        s_blk_1 = jnp.sum(b_mat * q_row, axis=-1, keepdims=True) * inv_sqrt_d  # (8, 1)
        s_cur_1 = jnp.sum(cur_norm * q_row, axis=-1, keepdims=True) * inv_sqrt_d  # (8, 1)
        s_blk_128 = jnp.broadcast_to(s_blk_1, (n_stack, 128)) * valid_128 + bias_128
        s_cur_128 = jnp.sum(jnp.broadcast_to(s_cur_1, (n_stack, 128)) * row0_128, axis=0, keepdims=True)  # (1, 128)

        m_blk = jnp.max(s_blk_128, axis=0, keepdims=True)  # (1, 128)
        m_all = jnp.maximum(m_blk, s_cur_128)
        e_blk = jnp.exp(s_blk_128 - m_all) * valid_128     # (8, 128)
        e_cur = jnp.exp(s_cur_128 - m_all)                 # (1, 128)
        inv_den = jnp.float32(1.0) / (jnp.sum(e_blk, axis=0, keepdims=True) + e_cur)
        w_blk = (e_blk * inv_den)[:, 0:1]                  # (8, 1)
        w_cur = (e_cur * inv_den)[:, 0:1]                  # (1, 1)

        mix_blk = jnp.sum(b_mat * w_blk, axis=0, keepdims=True)  # (1, D)
        mix = jnp.broadcast_to(mix_blk, (n_stack, d)) * row0_col + cur_norm * (w_cur * row0_col)
        if dynamic_has_attn_res:
            mix = mix * mix_mult + x_cur * cur_mult

        if apply_norm:
            assert nw_ref is not None
            out_rstd = jax.lax.rsqrt(
                jnp.sum(mix * mix, axis=-1, keepdims=True) * inv_d + eps_f32
            )
            nw_row = nw_ref[...][None, :] if nw_is_1d else nw_ref[m : m + 1, :]
            y_m = (mix * out_rstd * nw_row).astype(jnp.bfloat16)
        else:
            y_m = mix.astype(jnp.bfloat16)

        if out_is_2d:
            out_ref[...] = y_m
        else:
            out_ref[m, :, :] = y_m


def _attn_res_mix_norm_large_prefill_kernel(
    *refs,
    n_stack: int,
    q_m: int,
    apply_norm: bool,
    dynamic_has_attn_res: bool,
    eps: float,
    out_is_2d: bool,
):
    """Large-token (`T >= 256, T % 128 == 0`) dual-TC MXU + dynamic-DMA AttnRes + RMSNorm kernel.

    - Streams only the `eff_n_blks` (`0..8`) committed `blocks_normed` slots from HBM via
      double-buffered `1.125 MiB` async DMAs (`fori_loop(0, eff_n_blks)`), skipping all
      `8 - eff_n_blks` uncommitted zero slots (`-12.39 GiB/chip` HBM traffic per `Q=4096` chunk).
    - Scores all `q_m` queries across `cur_norm` and `0..eff_n_blks-1` on the MXU using a 3-slice
      24-bit FP32 `[q_hi, q_mid, q_lo]` BF16 decomposition (`(128, 256) @ (256, 128)`), eliminating
      `~1.0M` XLU cross-lane tree reductions per chunk.
    - Mixes only `0..eff_n_blks-1` in paired `(128, 128)` (`16`-VREG, zero-spill) VREG strips while
      accumulating `ss_out` in registers (`mix_m_vmem` written once and read once).
    """
    idx = 0
    nb_smem = refs[idx]
    idx += 1
    har_smem = None
    if dynamic_has_attn_res:
        har_smem = refs[idx]
        idx += 1
    blocks_hbm_ref = refs[idx]
    cur_ref = refs[idx + 1]
    q_mxu_ref = refs[idx + 2]
    idx += 3
    nw_ref = None
    if apply_norm:
        nw_ref = refs[idx]
        idx += 1
    out_ref = refs[idx]
    blk_cache_vmem = refs[idx + 1]
    cur_norm_vmem = refs[idx + 2]
    mix_m_vmem = refs[idx + 3]
    scores_blk_vmem = refs[idx + 4]
    w_blk_vmem = refs[idx + 5]
    blk_sem = refs[idx + 6]

    d = cur_ref.shape[1]
    inv_d = jnp.float32(1.0 / d)
    eps_f32 = jnp.float32(eps)
    pid_t = pl.program_id(0)
    t_start = pid_t * 128

    raw_nb = jnp.clip(nb_smem[0], 0, n_stack)
    if dynamic_has_attn_res:
        assert har_smem is not None
        do_mix = har_smem[0] != 0
        eff_n_blks = jax.lax.select(do_mix, raw_nb, jnp.int32(0))
        mix_mult = jax.lax.select(do_mix, jnp.float32(1.0), jnp.float32(0.0))
        cur_mult = jax.lax.select(do_mix, jnp.float32(0.0), jnp.float32(1.0))
    else:
        eff_n_blks = raw_nb
        mix_mult = jnp.float32(1.0)
        cur_mult = jnp.float32(0.0)

    def _dma_start(s_idx):
        sem_slot = s_idx & 1
        pltpu.make_async_copy(
            src_ref=blocks_hbm_ref.at[s_idx, pl.ds(t_start, 128), :],
            dst_ref=blk_cache_vmem.at[s_idx],
            sem=blk_sem.at[sem_slot],
        ).start()

    def _dma_wait(s_idx):
        sem_slot = s_idx & 1
        pltpu.make_async_copy(
            src_ref=blocks_hbm_ref.at[s_idx, pl.ds(t_start, 128), :],
            dst_ref=blk_cache_vmem.at[s_idx],
            sem=blk_sem.at[sem_slot],
        ).wait()

    # 1. Kick off slot 0 HBM->VMEM DMA immediately when at least one block is active
    @pl.when(eff_n_blks > 0)
    def _kick_s0():
        _dma_start(jnp.int32(0))

    # 2. Overlap `scores_blk_vmem` init + `cur_norm` + MXU `scores_cur` behind slot 0's DMA
    neg_tile = jnp.full((128, 128), NEG_INF, dtype=jnp.float32)
    for s in range(n_stack):
        scores_blk_vmem[s, :, :] = neg_tile

    ss_cur = jnp.zeros((128, 1), dtype=jnp.float32)
    for c0 in range(0, d, 256):
        xc = cur_ref[:, c0 : c0 + 256].astype(jnp.float32)
        ss_cur = ss_cur + jnp.sum(xc * xc, axis=-1, keepdims=True)
    cur_rstd = jax.lax.rsqrt(ss_cur * inv_d + eps_f32)

    acc_cur = jnp.zeros((128, 128), dtype=jnp.float32)
    for c0 in range(0, d, 256):
        xc = cur_ref[:, c0 : c0 + 256].astype(jnp.float32)
        cn_bf16 = (xc * cur_rstd).astype(jnp.bfloat16)
        cur_norm_vmem[:, c0 : c0 + 256] = cn_bf16
        q_strip = q_mxu_ref[c0 : c0 + 256, :]
        acc_cur = acc_cur + jax.lax.dot_general(
            cn_bf16,
            q_strip,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    scores_cur = (
        acc_cur
        + pltpu.roll(acc_cur, 128 - q_m, axis=1)
        + pltpu.roll(acc_cur, 128 - 2 * q_m, axis=1)
    )

    # 3. Double-buffered async DMA + MXU scoring over ONLY active blocks `0..eff_n_blks-1`
    def _score_blk_body(s, _):
        nxt = s + 1

        @pl.when(nxt < eff_n_blks)
        def _kick_next():
            _dma_start(nxt)

        _dma_wait(s)

        acc_s = jnp.zeros((128, 128), dtype=jnp.float32)
        for c0 in range(0, d, 256):
            xs_bf16 = blk_cache_vmem.at[s][:, c0 : c0 + 256]
            q_strip = q_mxu_ref[c0 : c0 + 256, :]
            acc_s = acc_s + jax.lax.dot_general(
                xs_bf16,
                q_strip,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        scores_blk_vmem.at[s][...] = (
            acc_s
            + pltpu.roll(acc_s, 128 - q_m, axis=1)
            + pltpu.roll(acc_s, 128 - 2 * q_m, axis=1)
        )
        return None

    jax.lax.fori_loop(jnp.int32(0), eff_n_blks, _score_blk_body, None)

    # 4. Vectorized `(128, 128)` softmax across `n_stack + 1` streams for all `q_m` queries
    m_max = scores_cur
    s_list = []
    for s in range(n_stack):
        sc_s = jnp.where(
            jnp.int32(s) < eff_n_blks,
            scores_blk_vmem[s, :, :],
            jnp.float32(NEG_INF),
        )
        s_list.append(sc_s)
        m_max = jnp.maximum(m_max, sc_s)

    e_cur = jnp.exp(scores_cur - m_max)
    denom = e_cur
    e_blks = []
    for s in range(n_stack):
        es = jnp.where(
            jnp.int32(s) < eff_n_blks,
            jnp.exp(s_list[s] - m_max),
            jnp.float32(0.0),
        )
        e_blks.append(es)
        denom = denom + es
    inv_denom = jnp.float32(1.0) / denom
    w_cur_all = e_cur * inv_denom
    for s in range(n_stack):
        w_blk_vmem[s, :, :] = e_blks[s] * inv_denom

    # 5. Per-query in-VREG paired `(128, 128)` strip mixing over `0..eff_n_blks-1` + fused RMSNorm
    for m in range(q_m):
        w_cur_m = (
            w_cur_all[:, 0:1]
            if m == 0
            else pltpu.roll(w_cur_all, 128 - m, axis=1)[:, 0:1]
        )
        ss_out = jnp.zeros((128, 1), dtype=jnp.float32)

        for c0 in range(0, d, 256):
            cn0 = cur_norm_vmem[:, c0 : c0 + 128].astype(jnp.float32)
            cn1 = cur_norm_vmem[:, c0 + 128 : c0 + 256].astype(jnp.float32)
            if dynamic_has_attn_res:
                xc0 = cur_ref[:, c0 : c0 + 128].astype(jnp.float32)
                xc1 = cur_ref[:, c0 + 128 : c0 + 256].astype(jnp.float32)
                acc0_init = (w_cur_m * cn0) * mix_mult + xc0 * cur_mult
                acc1_init = (w_cur_m * cn1) * mix_mult + xc1 * cur_mult
            else:
                acc0_init = w_cur_m * cn0
                acc1_init = w_cur_m * cn1

            def _mix_pair_body(s, acc_pair, _c0=c0, _m=m):
                a0, a1 = acc_pair
                ws_all = w_blk_vmem.at[s][...]
                ws_m = (
                    ws_all[:, 0:1]
                    if _m == 0
                    else pltpu.roll(ws_all, 128 - _m, axis=1)[:, 0:1]
                )
                xs0 = blk_cache_vmem.at[s][:, _c0 : _c0 + 128].astype(jnp.float32)
                a0 = a0 + ws_m * xs0
                xs1 = blk_cache_vmem.at[s][:, _c0 + 128 : _c0 + 256].astype(jnp.float32)
                a1 = a1 + ws_m * xs1
                return (a0, a1)

            acc0, acc1 = jax.lax.fori_loop(
                jnp.int32(0), eff_n_blks, _mix_pair_body, (acc0_init, acc1_init)
            )

            if apply_norm:
                ss_out = (
                    ss_out
                    + jnp.sum(acc0 * acc0, axis=-1, keepdims=True)
                    + jnp.sum(acc1 * acc1, axis=-1, keepdims=True)
                )
                mix_m_vmem[:, c0 : c0 + 128] = acc0
                mix_m_vmem[:, c0 + 128 : c0 + 256] = acc1
            else:
                y0 = acc0.astype(jnp.bfloat16)
                y1 = acc1.astype(jnp.bfloat16)
                if out_is_2d:
                    out_ref[:, c0 : c0 + 128] = y0
                    out_ref[:, c0 + 128 : c0 + 256] = y1
                else:
                    out_ref[m, :, c0 : c0 + 128] = y0
                    out_ref[m, :, c0 + 128 : c0 + 256] = y1

        if apply_norm:
            assert nw_ref is not None
            out_rstd = jax.lax.rsqrt(ss_out * inv_d + eps_f32)
            for c0 in range(0, d, 256):
                nw0_8 = nw_ref[:, c0 : c0 + 128]
                nw0 = (nw0_8 if m == 0 else pltpu.roll(nw0_8, 8 - m, axis=0))[0:1, :]
                y0 = (mix_m_vmem[:, c0 : c0 + 128] * out_rstd * nw0).astype(jnp.bfloat16)

                nw1_8 = nw_ref[:, c0 + 128 : c0 + 256]
                nw1 = (nw1_8 if m == 0 else pltpu.roll(nw1_8, 8 - m, axis=0))[0:1, :]
                y1 = (mix_m_vmem[:, c0 + 128 : c0 + 256] * out_rstd * nw1).astype(jnp.bfloat16)

                if out_is_2d:
                    out_ref[:, c0 : c0 + 128] = y0
                    out_ref[:, c0 + 128 : c0 + 256] = y1
                else:
                    out_ref[m, :, c0 : c0 + 128] = y0
                    out_ref[m, :, c0 + 128 : c0 + 256] = y1


def _is_tpu_interpret_active() -> bool:
    getter = getattr(pltpu, "get_tpu_interpret_mode_state", None)
    if callable(getter):
        try:
            return getter() is not None
        except Exception:
            pass
    try:
        from jax._src import config as jax_config

        if jax_config.pallas_tpu_interpret_mode_context_manager.value is not None:
            return True
    except Exception:
        pass
    state = getattr(pltpu, "_INTERPRET_MODE_STATE", None)
    if state is not None:
        return getattr(state, "params", None) is not None
    return False


def _mosaic_cparams(
    dimension_semantics: tuple[str, ...],
    *,
    interpret: bool = False,
    vmem_limit_bytes: int | None = None,
    disable_semaphore_checks: bool = False,
) -> pltpu.CompilerParams:
    is_interp = bool(interpret) or _is_tpu_interpret_active()
    kw: dict[str, Any] = {"dimension_semantics": dimension_semantics}
    if vmem_limit_bytes is not None:
        kw["vmem_limit_bytes"] = int(vmem_limit_bytes)
    if disable_semaphore_checks:
        try:
            return pltpu.CompilerParams(
                **kw,
                disable_bounds_checks=(not is_interp),
                disable_semaphore_checks=(not is_interp),
            )
        except TypeError:
            pass
    try:
        return pltpu.CompilerParams(**kw, disable_bounds_checks=(not is_interp))
    except TypeError:
        base_kw: dict[str, Any] = {"dimension_semantics": dimension_semantics}
        return pltpu.CompilerParams(**base_kw)


def attn_res_mix_norm_pallas_v3(
    blocks_normed: jax.Array,
    n_blocks: jax.Array | int,
    cur: jax.Array,
    query: jax.Array,
    norm_weight: jax.Array | None = None,
    *,
    has_attn_res: jax.Array | bool | None = None,
    eps: float = RMS_NORM_EPS,
    squeeze_single: bool = False,
    bt: int | None = None,
) -> jax.Array:
    """Single-pass VMEM Pallas TPU `v5p` kernel for v3 Block Attention Residuals + Fused RMSNorm.

    Uses `bt=8` automatically when `t_orig <= 8` (eliminating `8 -> 16` pad/slice overhead on `B=1`
    verify-8 and 8-row-aligned `B=1` plain decode -> `0.57 ms` across all 97 calls vs `1.67 ms`!)
    and `bt=16` for `t_orig > 8`.
    """
    n_stack, lead_shape, t_orig, d, q_2d, nw_2d, q_m = _validate_attn_res_inputs(
        blocks_normed, cur, query, norm_weight, squeeze_single
    )
    if d % 128 != 0:
        raise ValueError(f"D={d} must be a multiple of 128 for TPU v5p tiling")
    eff_bt = (8 if t_orig <= 8 else 16) if bt is None else int(bt)
    if eff_bt % 8 != 0 or eff_bt <= 0:
        raise ValueError(f"bt={eff_bt} must be a positive multiple of 8 for TPU sublane alignment")

    if t_orig == 0:
        out_shape = lead_shape + (d,) if squeeze_single else (q_m,) + lead_shape + (d,)
        return jnp.empty(out_shape, dtype=jnp.bfloat16)

    cur_flat = cur.astype(jnp.bfloat16).reshape(t_orig, d)
    pad_t = (eff_bt - (t_orig % eff_bt)) % eff_bt
    t_padded = t_orig + pad_t
    num_t_tiles = t_padded // eff_bt
    apply_norm = nw_2d is not None
    out_is_2d = q_m == 1

    # Static Python False shortcut: single-input VMEM RMSNorm (never DMAs blocks_normed!)
    if _is_static_python_bool(has_attn_res) and not bool(has_attn_res):
        cur_in = jnp.pad(cur_flat, ((0, pad_t), (0, 0))) if pad_t else cur_flat
        in_specs_cur = [pl.BlockSpec((eff_bt, d), lambda i: (i, 0))]
        call_args_cur: list[jax.Array] = [cur_in]
        if apply_norm:
            assert nw_2d is not None
            in_specs_cur.append(pl.BlockSpec((q_m, d), lambda i: (0, 0)))
            call_args_cur.append(nw_2d)

        if out_is_2d:
            o_shape = jax.ShapeDtypeStruct((t_padded, d), jnp.bfloat16)
            o_spec = pl.BlockSpec((eff_bt, d), lambda i: (i, 0))
        else:
            o_shape = jax.ShapeDtypeStruct((q_m, t_padded, d), jnp.bfloat16)
            o_spec = pl.BlockSpec((q_m, eff_bt, d), lambda i: (0, i, 0))

        out = pl.pallas_call(
            functools.partial(
                _cur_only_rms_norm_kernel,
                q_m=q_m,
                apply_norm=apply_norm,
                eps=eps,
                out_is_2d=out_is_2d,
            ),
            out_shape=o_shape,
            grid=(num_t_tiles,),
            in_specs=tuple(in_specs_cur),
            out_specs=o_spec,
            compiler_params=_mosaic_cparams(("parallel",)),
            name=f"inkling2_v5p_cur_rms_norm_q{q_m}",
        )(*call_args_cur)

        if out_is_2d:
            out_trim = out[:t_orig] if pad_t else out
            return (
                out_trim.reshape(lead_shape + (d,))
                if squeeze_single
                else out_trim.reshape((1,) + lead_shape + (d,))
            )
        out_trim = out[:, :t_orig, :] if pad_t else out
        return out_trim.reshape((q_m,) + lead_shape + (d,))

    is_compact = _is_compact_m1_blocks(blocks_normed, cur)
    dynamic_has_ar = has_attn_res is not None and not _is_static_python_bool(has_attn_res)
    nb_1d = jnp.asarray(n_blocks, dtype=jnp.int32).reshape((1,))
    scalar_args: list[jax.Array] = [nb_1d]
    if dynamic_has_ar:
        scalar_args.append(jnp.asarray(has_attn_res, dtype=jnp.int32).reshape((1,)))

    # Large prefill fast path (`T >= 256, T % 128 == 0`): dynamic-slot async DMA + MXU scoring!
    if (
        bt is None
        and (not is_compact)
        and _is_tpu_backend()
        and (not _is_tpu_interpret_active())
        and t_orig >= 256
        and (t_orig % 128 == 0)
        and n_stack == 8
        and d >= 256
        and (d % 256 == 0)
        and 1 <= q_m <= 8
    ):
        bt_lg = 128
        num_tiles_lg = t_orig // bt_lg
        blocks_lg = blocks_normed.astype(jnp.bfloat16).reshape(n_stack, t_orig, d)
        inv_sqrt_d_f32 = jnp.float32(1.0 / math.sqrt(float(d)))
        q_scaled_t = (q_2d.astype(jnp.float32) * inv_sqrt_d_f32).T  # (d, q_m) f32
        q_hi = q_scaled_t.astype(jnp.bfloat16)
        q_rem1 = q_scaled_t - q_hi.astype(jnp.float32)
        q_mid = q_rem1.astype(jnp.bfloat16)
        q_rem2 = q_rem1 - q_mid.astype(jnp.float32)
        q_lo = q_rem2.astype(jnp.bfloat16)
        q_tri = jnp.concatenate([q_hi, q_mid, q_lo], axis=1)
        q_mxu = jnp.pad(q_tri, ((0, 0), (0, 128 - 3 * q_m)))  # (d, 128) bf16

        in_specs_lg: list[pl.BlockSpec] = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec((bt_lg, d), lambda i, *_: (i, 0)),
            pl.BlockSpec((d, 128), lambda i, *_: (0, 0)),
        ]
        vmem_args_lg: list[jax.Array] = [blocks_lg, cur_flat, q_mxu]
        if apply_norm:
            assert nw_2d is not None
            nw_pad8 = (
                nw_2d.astype(jnp.float32)
                if q_m == 8
                else jnp.pad(nw_2d.astype(jnp.float32), ((0, 8 - q_m), (0, 0)))
            )
            in_specs_lg.append(pl.BlockSpec((8, d), lambda i, *_: (0, 0)))
            vmem_args_lg.append(nw_pad8)

        if out_is_2d:
            o_shape_lg = jax.ShapeDtypeStruct((t_orig, d), jnp.bfloat16)
            o_spec_lg = pl.BlockSpec((bt_lg, d), lambda i, *_: (i, 0))
        else:
            o_shape_lg = jax.ShapeDtypeStruct((q_m, t_orig, d), jnp.bfloat16)
            o_spec_lg = pl.BlockSpec((q_m, bt_lg, d), lambda i, *_: (0, i, 0))

        scratch_lg: list[Any] = [
            pltpu.VMEM((n_stack, bt_lg, d), jnp.bfloat16),
            pltpu.VMEM((bt_lg, d), jnp.bfloat16),
            pltpu.VMEM((bt_lg, d), jnp.float32),
            pltpu.VMEM((n_stack, bt_lg, 128), jnp.float32),
            pltpu.VMEM((n_stack, bt_lg, 128), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
        ]
        grid_spec_lg = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalar_args),
            grid=(num_tiles_lg,),
            in_specs=in_specs_lg,
            out_specs=o_spec_lg,
            scratch_shapes=scratch_lg,
        )
        # Average active blocks across 48 layers is ~4.5 out of 8
        avg_blk_bytes = (n_stack // 2 + 1) * t_orig * d * 2
        cost_est_lg = pl.CostEstimate(
            flops=int(q_m * t_orig * (n_stack + 2) * 4 * d),
            transcendentals=int(q_m * t_orig * (n_stack + 2)),
            bytes_accessed=int(
                avg_blk_bytes
                + (t_orig * d * 2)
                + (d * 128 * 2)
                + (8 * d * 4 if apply_norm else 0)
                + (q_m * t_orig * d * 2)
            ),
        )
        out_lg = pl.pallas_call(
            functools.partial(
                _attn_res_mix_norm_large_prefill_kernel,
                n_stack=n_stack,
                q_m=q_m,
                apply_norm=apply_norm,
                dynamic_has_attn_res=dynamic_has_ar,
                eps=eps,
                out_is_2d=out_is_2d,
            ),
            out_shape=o_shape_lg,
            grid_spec=grid_spec_lg,
            compiler_params=_mosaic_cparams(
                ("parallel",),
                vmem_limit_bytes=32 * 1024 * 1024,
                disable_semaphore_checks=True,
            ),
            cost_estimate=cost_est_lg,
            name=f"inkling2_v5p_attn_res_mix_norm_lg128_q{q_m}",
        )(*scalar_args, *vmem_args_lg)

        if out_is_2d:
            if squeeze_single:
                return out_lg.reshape(lead_shape + (d,))
            return out_lg.reshape((1,) + lead_shape + (d,))
        return out_lg.reshape((q_m,) + lead_shape + (d,))

    if is_compact:
        blocks_in = blocks_normed.astype(jnp.bfloat16)  # (8, d)
        cur_in = cur_flat                               # (8, d)
        num_t_tiles = 1
        eff_bt = 8
        pad_t = 0
    else:
        blocks_flat = blocks_normed.astype(jnp.bfloat16).reshape(n_stack, t_orig, d)
        if pad_t:
            blocks_in = jnp.pad(blocks_flat, ((0, 0), (0, pad_t), (0, 0)))
            cur_in = jnp.pad(cur_flat, ((0, pad_t), (0, 0)))
        else:
            blocks_in = blocks_flat
            cur_in = cur_flat

    # Pass full `(q_m, d)` arrays directly (block shape == array shape -> ZERO HBM concat/temp!)

    q_is_1d = query.ndim == 1
    nw_is_1d = (norm_weight is not None) and (norm_weight.ndim == 1 or norm_weight.shape == (1, d))
    q_arg = query.astype(jnp.float32) if q_is_1d else q_2d
    in_specs = [
        (
            pl.BlockSpec((n_stack, d), lambda i, *_: (0, 0))
            if is_compact
            else pl.BlockSpec((n_stack, eff_bt, d), lambda i, *_: (0, i, 0))
        ),
        pl.BlockSpec((eff_bt, d), lambda i, *_: (i, 0)),
        pl.BlockSpec((d,), lambda i, *_: (0,)) if q_is_1d else pl.BlockSpec((q_m, d), lambda i, *_: (0, 0)),
    ]
    vmem_args: list[jax.Array] = [blocks_in, cur_in, q_arg]
    if apply_norm:
        assert norm_weight is not None and nw_2d is not None
        if norm_weight.ndim == 1:
            nw_is_1d = True
            in_specs.append(pl.BlockSpec((d,), lambda i, *_: (0,)))
            vmem_args.append(norm_weight.astype(jnp.float32))
        elif norm_weight.shape == (1, d) and q_m > 1:
            nw_is_1d = False
            in_specs.append(pl.BlockSpec((q_m, d), lambda i, *_: (0, 0)))
            vmem_args.append(nw_2d)
        else:
            nw_is_1d = False
            in_specs.append(pl.BlockSpec((q_m, d), lambda i, *_: (0, 0)))
            vmem_args.append(nw_2d)

    if out_is_2d:
        o_shape = jax.ShapeDtypeStruct((t_padded, d), jnp.bfloat16)
        o_spec = pl.BlockSpec((eff_bt, d), lambda i, *_: (i, 0))
    else:
        o_shape = jax.ShapeDtypeStruct((q_m, t_padded, d), jnp.bfloat16)
        o_spec = pl.BlockSpec((q_m, eff_bt, d), lambda i, *_: (0, i, 0))

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=len(scalar_args),
        grid=(num_t_tiles,),
        in_specs=in_specs,
        out_specs=o_spec,
    )

    blk_bytes = (n_stack * d * 2) if is_compact else (n_stack * t_padded * d * 2)
    cost_est = pl.CostEstimate(
        flops=int(q_m * (1 if is_compact else t_padded) * (n_stack + 2) * 4 * d),
        transcendentals=int(q_m * (1 if is_compact else t_padded) * (n_stack + 2)),
        bytes_accessed=int(
            blk_bytes + (t_padded * d * 2) + (q_m * d * 4) + (q_m * d * 4 if apply_norm else 0) + (q_m * t_padded * d * 2)
        ),
    )

    out = pl.pallas_call(
        functools.partial(
            _attn_res_mix_norm_compact_m1_kernel if is_compact else _attn_res_mix_norm_v3_kernel,
            n_stack=n_stack,
            q_m=q_m,
            apply_norm=apply_norm,
            dynamic_has_attn_res=dynamic_has_ar,
            eps=eps,
            out_is_2d=out_is_2d,
            q_is_1d=q_is_1d,
            nw_is_1d=nw_is_1d,
        ),
        out_shape=o_shape,
        grid_spec=grid_spec,
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=cost_est,
        name=f"inkling2_v5p_attn_res_mix_norm_{'m1c' if is_compact else 'v3'}_q{q_m}",
    )(*scalar_args, *vmem_args)

    if out_is_2d:
        out_trim = out[:t_orig] if pad_t else out
        if squeeze_single:
            return out_trim.reshape(lead_shape + (d,))
        return out_trim.reshape((1,) + lead_shape + (d,))
    out_trim = out[:, :t_orig, :] if pad_t else out
    return out_trim.reshape((q_m,) + lead_shape + (d,))


def attn_res_mix_norm_v3(
    blocks_normed: jax.Array,
    n_blocks: jax.Array | int,
    cur: jax.Array,
    query: jax.Array,
    norm_weight: jax.Array | None = None,
    *,
    has_attn_res: jax.Array | bool | None = None,
    eps: float = RMS_NORM_EPS,
    squeeze_single: bool = False,
    bt: int | None = None,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Unified v3 Block Attention Residuals + Fused RMSNorm (`Pallas` on TPU, zero-concat `JAX` on CPU).

    Real-silicon TPU v5p-8 sweep:
      - `t_orig == 1` (unpadded scalar token): pure-XLA `attn_res_mix_norm_jax_v3` wins
        (`1.38 ms` vs `1.67 ms` Pallas padded, zero Pallas fusion barrier!).
      - `t_orig == 8` (verify-8 or pre-aligned 8-row decode lane): `bt=8` Pallas runs with ZERO
        pad/slice (`0.57 ms` across all 97 calls — `2.9x` faster!).
      - `t_orig >= 16`: `bt=16` Pallas beats pure-XLA by `3-10x`.
    """
    t_orig = math.prod(cur.shape[:-1]) if cur.ndim >= 2 else 0
    if use_pallas is None:
        use_pallas = _is_tpu_backend() and (t_orig >= 2)
    if use_pallas:
        return attn_res_mix_norm_pallas_v3(
            blocks_normed,
            n_blocks,
            cur,
            query,
            norm_weight,
            has_attn_res=has_attn_res,
            eps=eps,
            squeeze_single=squeeze_single,
            bt=bt,
        )
    return attn_res_mix_norm_jax_v3(
        blocks_normed,
        n_blocks,
        cur,
        query,
        norm_weight,
        has_attn_res=has_attn_res,
        eps=eps,
        squeeze_single=squeeze_single,
    )


# ===========================================================================
# 2. Zero-Cost 64-Col Mega-GEMM Sink & Dynamic-Conv Packers / Splitters
# ===========================================================================
def _quantize_cols_i8_np(mat_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-output-column symmetric INT8 quantization along axis `-2` (`(..., K, N)`)."""
    amax = np.max(np.abs(mat_f32), axis=-2)
    nonzero = amax > 0.0
    sc = np.where(nonzero, np.maximum(amax / 127.0, 1e-12), 0.0).astype(np.float32)
    safe_sc = np.where(nonzero, sc, 1.0)[..., None, :]
    q_i8 = np.where(
        nonzero[..., None, :],
        np.clip(np.rint(mat_f32 / safe_sc), -127.0, 127.0),
        0.0,
    ).astype(np.int8)
    return q_i8, sc


def _pack_base_plus_small_fp_np(
    base_mat: np.ndarray,
    extra_mat: np.ndarray,
    *,
    pad_to_multiple: int = 128,
    residual_slice: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `base_mat (..., K, N_base)` + `extra_mat (..., K, N_extra)` to aligned W8A8.

    When `padded_cols >= N_base + 2 * N_extra` and `residual_slice=True`, uses `N_extra`
    otherwise-zero pad columns to store the INT8 residual `extra - q_hi * sc_hi`, giving
    ~14-bit effective weight precision on `sinks` / `conv_proj` at zero extra HBM or MXU cost!
    """
    base_f32 = np.asarray(base_mat, dtype=np.float32)
    extra_f32 = np.asarray(extra_mat, dtype=np.float32)
    if base_f32.ndim < 2 or extra_f32.ndim != base_f32.ndim:
        raise ValueError(
            f"Incompatible ranks: base={base_f32.shape}, extra={extra_f32.shape}"
        )
    if base_f32.shape[:-1] != extra_f32.shape[:-1]:
        raise ValueError(
            f"Leading/K dims must match: base={base_f32.shape}, extra={extra_f32.shape}"
        )
    if pad_to_multiple < 1:
        raise ValueError(f"pad_to_multiple must be >= 1, got {pad_to_multiple}")

    n_base = base_f32.shape[-1]
    n_extra = extra_f32.shape[-1]
    raw_cols = n_base + n_extra
    padded_cols = ((raw_cols + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple

    base_i8, base_sc = _quantize_cols_i8_np(base_f32)
    ex_hi_i8, ex_hi_sc = _quantize_cols_i8_np(extra_f32)

    i8_parts = [base_i8, ex_hi_i8]
    sc_parts = [base_sc, ex_hi_sc]
    used_cols = raw_cols

    if residual_slice and (padded_cols >= raw_cols + n_extra):
        rem_f32 = extra_f32 - ex_hi_i8.astype(np.float32) * ex_hi_sc[..., None, :]
        ex_lo_i8, ex_lo_sc = _quantize_cols_i8_np(rem_f32)
        i8_parts.append(ex_lo_i8)
        sc_parts.append(ex_lo_sc)
        used_cols += n_extra

    pad_cols = padded_cols - used_cols
    if pad_cols > 0:
        lead_k = base_f32.shape[:-1]
        lead_only = base_f32.shape[:-2]
        i8_parts.append(np.zeros(lead_k + (pad_cols,), dtype=np.int8))
        sc_parts.append(np.zeros(lead_only + (pad_cols,), dtype=np.float32))

    return np.concatenate(i8_parts, axis=-1), np.concatenate(sc_parts, axis=-1)


def pack_swa_qkvgrs_np(
    w_q_or_qkvgr: np.ndarray,
    w_gate_or_sink: np.ndarray,
    w_k: np.ndarray | None = None,
    w_v: np.ndarray | None = None,
    w_rel: np.ndarray | None = None,
    w_sink: np.ndarray | None = None,
    *,
    pad_to_multiple: int = 128,
    residual_slice: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack SWA `[w_q, w_gate, w_k, w_v, w_rel]` (`3776` cols) + `w_sink` (`12` cols) -> `(..., D, 3840)` W8A8.

    Accepts either:
      - 6 matrices: `(w_q, w_gate, w_k, w_v, w_rel, w_sink)`, or
      - 2 matrices: `(w_qkvgr, w_sink)` where `w_qkvgr` already concatenated `[w_q..w_rel]`.
    """
    if w_k is None and w_v is None and w_rel is None and w_sink is None:
        w_qkvgr = np.asarray(w_q_or_qkvgr, dtype=np.float32)
        sink = np.asarray(w_gate_or_sink, dtype=np.float32)
    else:
        if w_k is None or w_v is None or w_rel is None or w_sink is None:
            raise ValueError(
                "Pass either (w_qkvgr, w_sink) or all 6 (w_q, w_gate, w_k, w_v, w_rel, w_sink)"
            )
        w_qkvgr = np.concatenate(
            [
                np.asarray(w_q_or_qkvgr, dtype=np.float32),
                np.asarray(w_gate_or_sink, dtype=np.float32),
                np.asarray(w_k, dtype=np.float32),
                np.asarray(w_v, dtype=np.float32),
                np.asarray(w_rel, dtype=np.float32),
            ],
            axis=-1,
        )
        sink = np.asarray(w_sink, dtype=np.float32)

    if w_qkvgr.shape[-1] != SWA_QKVGR_COLS:
        raise ValueError(f"Expected w_qkvgr last dim {SWA_QKVGR_COLS}, got {w_qkvgr.shape}")
    if sink.shape[-1] != SWA_SINK_COLS:
        raise ValueError(f"Expected w_sink last dim {SWA_SINK_COLS}, got {sink.shape}")

    return _pack_base_plus_small_fp_np(
        w_qkvgr, sink, pad_to_multiple=pad_to_multiple, residual_slice=residual_slice
    )


def split_swa_qkvgrs(
    qkvgrs: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Split `(..., 3840)` (or unpadded `(..., 3788)`) SWA Mega-GEMM output into `(q_p, g_p, k_p, v_p, r_p, sinks)`."""
    cols = int(qkvgrs.shape[-1])
    min_cols = SWA_QKVGR_COLS + SWA_SINK_COLS
    if cols < min_cols:
        raise ValueError(f"Expected SWA qkvgrs last dim >= {min_cols}, got {qkvgrs.shape}")

    q_p = qkvgrs[..., 0:1536]
    g_p = qkvgrs[..., 1536:3072]
    k_p = qkvgrs[..., 3072:3328]
    v_p = qkvgrs[..., 3328:3584]
    r_p = qkvgrs[..., 3584:3776]
    s_hi = qkvgrs[..., 3776:3788]
    if cols >= 3776 + 2 * SWA_SINK_COLS:
        s_lo = qkvgrs[..., 3788:3800]
        sinks = (s_hi.astype(jnp.float32) + s_lo.astype(jnp.float32)).astype(qkvgrs.dtype)
    else:
        sinks = s_hi
    return q_p, g_p, k_p, v_p, r_p, sinks


def pack_glob_qgrs_np(
    w_q_or_qgr: np.ndarray,
    w_gate_or_sink: np.ndarray,
    w_rel: np.ndarray | None = None,
    w_sink: np.ndarray | None = None,
    *,
    pad_to_multiple: int = 128,
    residual_slice: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack Global `[w_q, w_gate, w_rel]` (`3264` cols) + `w_sink` (`12` cols) -> `(..., D, 3328)` W8A8.

    Accepts either:
      - 4 matrices: `(w_q, w_gate, w_rel, w_sink)`, or
      - 2 matrices: `(w_qgr, w_sink)` where `w_qgr` already concatenated `[w_q, w_gate, w_rel]`.
    """
    if w_rel is None and w_sink is None:
        w_qgr = np.asarray(w_q_or_qgr, dtype=np.float32)
        sink = np.asarray(w_gate_or_sink, dtype=np.float32)
    else:
        if w_rel is None or w_sink is None:
            raise ValueError("Pass either (w_qgr, w_sink) or all 4 (w_q, w_gate, w_rel, w_sink)")
        w_qgr = np.concatenate(
            [
                np.asarray(w_q_or_qgr, dtype=np.float32),
                np.asarray(w_gate_or_sink, dtype=np.float32),
                np.asarray(w_rel, dtype=np.float32),
            ],
            axis=-1,
        )
        sink = np.asarray(w_sink, dtype=np.float32)

    if w_qgr.shape[-1] != GLOB_QGR_COLS:
        raise ValueError(f"Expected w_qgr last dim {GLOB_QGR_COLS}, got {w_qgr.shape}")
    if sink.shape[-1] != GLOB_SINK_COLS:
        raise ValueError(f"Expected w_sink last dim {GLOB_SINK_COLS}, got {sink.shape}")

    return _pack_base_plus_small_fp_np(
        w_qgr, sink, pad_to_multiple=pad_to_multiple, residual_slice=residual_slice
    )


def split_glob_qgrs(
    qgrs: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Split `(..., 3328)` (or unpadded `(..., 3276)`) Global Q-branch output into `(q_p, g_p, r_p, sinks)`."""
    cols = int(qgrs.shape[-1])
    min_cols = GLOB_QGR_COLS + GLOB_SINK_COLS
    if cols < min_cols:
        raise ValueError(f"Expected Global qgrs last dim >= {min_cols}, got {qgrs.shape}")

    q_p = qgrs[..., 0:1536]
    g_p = qgrs[..., 1536:3072]
    r_p = qgrs[..., 3072:3264]
    s_hi = qgrs[..., 3264:3276]
    if cols >= 3264 + 2 * GLOB_SINK_COLS:
        s_lo = qgrs[..., 3276:3288]
        sinks = (s_hi.astype(jnp.float32) + s_lo.astype(jnp.float32)).astype(qgrs.dtype)
    else:
        sinks = s_hi
    return q_p, g_p, r_p, sinks


def pack_glob_kv_dyn_np(
    w_kv: np.ndarray,
    w_conv_proj: np.ndarray,
    *,
    pad_to_multiple: int = 128,
    residual_slice: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack Global `w_k`/`w_v` (`256` cols) + `k_conv_proj`/`v_conv_proj` (`8` cols) -> `(..., D, 384)` W8A8."""
    kv = np.asarray(w_kv, dtype=np.float32)
    dyn = np.asarray(w_conv_proj, dtype=np.float32)
    if kv.shape[-1] != GLOB_KV_COLS:
        raise ValueError(f"Expected w_kv last dim {GLOB_KV_COLS}, got {kv.shape}")
    if dyn.shape[-1] != GLOB_CONV_DYN_COLS:
        raise ValueError(f"Expected w_conv_proj last dim {GLOB_CONV_DYN_COLS}, got {dyn.shape}")

    return _pack_base_plus_small_fp_np(
        kv, dyn, pad_to_multiple=pad_to_multiple, residual_slice=residual_slice
    )


def split_glob_kv_dyn(
    kv_all: jax.Array,
    *,
    h_kv: int = KV_HEADS_PER_CHIP,
    kernel_size: int = SCONV_KERNEL_SIZE,
    reshape_dyn: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Split `(..., 384)` (or `(..., 264)`) Global KV+DynConv output into `(kv_p, kv_dyn)`.

    When `reshape_dyn=True` (default), `kv_dyn` has shape `(*lead, h_kv, kernel_size)` = `(*lead, 2, 4)`,
    plugging directly into `_short_conv_1d(kv_p, past, w_static, kv_dyn)`.
    """
    cols = int(kv_all.shape[-1])
    dyn_cols = h_kv * kernel_size
    min_cols = GLOB_KV_COLS + dyn_cols
    if cols < min_cols:
        raise ValueError(f"Expected Global kv_dyn last dim >= {min_cols}, got {kv_all.shape}")

    kv_p = kv_all[..., 0:GLOB_KV_COLS]
    d_hi = kv_all[..., GLOB_KV_COLS : GLOB_KV_COLS + dyn_cols]
    if cols >= GLOB_KV_COLS + 2 * dyn_cols:
        d_lo = kv_all[..., GLOB_KV_COLS + dyn_cols : GLOB_KV_COLS + 2 * dyn_cols]
        kv_dyn = (d_hi.astype(jnp.float32) + d_lo.astype(jnp.float32)).astype(kv_all.dtype)
    else:
        kv_dyn = d_hi

    if reshape_dyn:
        kv_dyn = kv_dyn.reshape(*kv_all.shape[:-1], h_kv, kernel_size)
    return kv_p, kv_dyn


# ===========================================================================
# 3. Fused DSpark RMSNorm + Full-Lane `pltpu.roll` NeoX RoPE & INT8 Context KV
# ===========================================================================
def _normalize_rope_positions(x_shape: tuple[int, ...], positions: jax.Array) -> jax.Array:
    """Validate and expand `positions` to match `x.shape[:-2]` (`(*lead_tok,)` `int32`)."""
    lead_tok = x_shape[:-2]
    if positions.shape == lead_tok:
        return positions.astype(jnp.int32)
    if len(lead_tok) == 2 and positions.shape == (lead_tok[0],):
        return positions.astype(jnp.int32)[:, None] + jnp.arange(lead_tok[1], dtype=jnp.int32)[None, :]
    raise ValueError(f"Expected positions shape {lead_tok}, got {positions.shape} for x={x_shape}")


def dspark_rms_rope_jax_v3(
    x: jax.Array,
    norm_weight: jax.Array | None,
    positions: jax.Array,
    *,
    freq_base: float = DSPARK_ROPE_FREQ_BASE,
    eps: float = RMS_NORM_EPS,
) -> jax.Array:
    """Zero-concat vectorized fused RMSNorm + NeoX RoPE (`(..., 2, D//2)` view rotation).

    Matches `_rope_neox(_rms_norm(x, norm_weight, eps), positions, freq_base)` in
    `live_tpu_v3_runner.py` without minor-axis `[:half]`/`[half:]` slice+concat.
    """
    if x.ndim < 3:
        raise ValueError(f"Expected x with shape (..., H, D) and ndim >= 3, got {x.shape}")
    h, d = int(x.shape[-2]), int(x.shape[-1])
    if d % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {d}")
    half = d // 2
    pos = _normalize_rope_positions(x.shape, positions)

    xf = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y_norm = xf * inv_rms
    if norm_weight is not None:
        if norm_weight.shape == (d,):
            y_norm = y_norm * norm_weight.astype(jnp.float32)
        elif norm_weight.shape == (h, d):
            y_norm = y_norm * norm_weight.astype(jnp.float32)
        else:
            raise ValueError(
                f"Expected norm_weight shape ({d},) or ({h}, {d}), got {norm_weight.shape}"
            )
    # Match `_rms_norm` bf16 rounding before RoPE
    x_norm = y_norm.astype(jnp.bfloat16).astype(jnp.float32)

    inv_freq = 1.0 / (jnp.float32(freq_base) ** (jnp.arange(0, half, dtype=jnp.float32) * jnp.float32(2.0 / d)))
    angles = pos.astype(jnp.float32)[..., None, None] * inv_freq  # (..., 1, half)
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)

    # Zero-concat NeoX rotation on (..., H, 2, half): [x1, x2] * cos + [x2, x1] * [-sin, +sin]
    x_pair = x_norm.reshape(*x.shape[:-1], 2, half)
    x_swapped = jnp.roll(x_pair, shift=1, axis=-2)
    sgn_pair = jnp.asarray([-1.0, 1.0], dtype=jnp.float32).reshape((1,) * (x.ndim - 1) + (2, 1))
    y_pair = x_pair * cos[..., None, :] + x_swapped * (sin[..., None, :] * sgn_pair)
    return y_pair.reshape(x.shape).astype(jnp.bfloat16)


def _build_neox_rope_const(d: int, freq_base: float) -> jax.Array:
    """Compile-time `(2, d) float32` `[inv_full, sgn_full]` matching `_rope_neox` XLA `lax.pow`."""
    half = d // 2
    inv_half = 1.0 / (
        jnp.float32(freq_base) ** (jnp.arange(0, half, dtype=jnp.float32) * jnp.float32(2.0 / d))
    )
    inv_full = jnp.concatenate([inv_half, inv_half], axis=0)
    sgn_full = jnp.concatenate(
        [-jnp.ones((half,), dtype=jnp.float32), jnp.ones((half,), dtype=jnp.float32)], axis=0
    )
    return jnp.stack([inv_full, sgn_full], axis=0)


def _dspark_rms_rope_shared_w_kernel(
    pos_smem,       # (num_tiles, bt_tok) int32
    x_ref,          # (bt_tok * h, d) bf16
    rope_const_ref, # (2, d) f32: [inv_full, sgn_full]
    *nw_and_out,
    bt_tok: int,
    h: int,
    d: int,
    apply_norm_w: bool,
    eps: float,
):
    if apply_norm_w:
        nw_ref, out_ref = nw_and_out
    else:
        (out_ref,) = nw_and_out
        nw_ref = None

    tile_i = pl.program_id(0)
    inv_row = rope_const_ref[0:1, :]
    sgn_row = rope_const_ref[1:2, :]
    half_d = d // 2
    inv_d = jnp.float32(1.0 / d)
    eps_f32 = jnp.float32(eps)

    cos_blocks = []
    sin_blocks = []
    for t in range(bt_tok):
        ang = pos_smem[tile_i, t].astype(jnp.float32) * inv_row
        cos_blocks.append(jnp.broadcast_to(jnp.cos(ang), (h, d)))
        sin_blocks.append(jnp.broadcast_to(jnp.sin(ang) * sgn_row, (h, d)))
    cos_tile = jnp.concatenate(cos_blocks, axis=0)
    sin_tile = jnp.concatenate(sin_blocks, axis=0)

    xf = x_ref[...].astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_d + eps_f32)
    y_norm = xf * rstd
    if apply_norm_w:
        assert nw_ref is not None
        y_norm = y_norm * nw_ref[...].astype(jnp.float32)[None, :]
    x_norm = y_norm.astype(jnp.bfloat16).astype(jnp.float32)
    y = x_norm * cos_tile + pltpu.roll(x_norm, shift=half_d, axis=1) * sin_tile
    out_ref[...] = y.astype(jnp.bfloat16)


def _dspark_rms_rope_per_head_w_kernel(
    pos_smem,       # (num_tiles, bt_tok) int32
    x_ref,          # (bt_tok * h, d) bf16
    nw_ref,         # (h, d) f32
    rope_const_ref, # (2, d) f32: [inv_full, sgn_full]
    out_ref,        # (bt_tok * h, d) bf16
    *,
    bt_tok: int,
    h: int,
    d: int,
    eps: float,
):
    tile_i = pl.program_id(0)
    inv_row = rope_const_ref[0:1, :]
    sgn_row = rope_const_ref[1:2, :]
    half_d = d // 2
    inv_d = jnp.float32(1.0 / d)
    eps_f32 = jnp.float32(eps)

    cos_blocks = []
    sin_blocks = []
    for t in range(bt_tok):
        ang = pos_smem[tile_i, t].astype(jnp.float32) * inv_row
        cos_blocks.append(jnp.broadcast_to(jnp.cos(ang), (h, d)))
        sin_blocks.append(jnp.broadcast_to(jnp.sin(ang) * sgn_row, (h, d)))
    cos_tile = jnp.concatenate(cos_blocks, axis=0)
    sin_tile = jnp.concatenate(sin_blocks, axis=0)
    nw_tile = jnp.concatenate([nw_ref[...].astype(jnp.float32)] * bt_tok, axis=0)

    xf = x_ref[...].astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_d + eps_f32)
    x_norm = (xf * rstd * nw_tile).astype(jnp.bfloat16).astype(jnp.float32)
    y = x_norm * cos_tile + pltpu.roll(x_norm, shift=half_d, axis=1) * sin_tile
    out_ref[...] = y.astype(jnp.bfloat16)


def dspark_rms_rope_pallas_v3(
    x: jax.Array,
    norm_weight: jax.Array | None,
    positions: jax.Array,
    *,
    freq_base: float = DSPARK_ROPE_FREQ_BASE,
    eps: float = RMS_NORM_EPS,
) -> jax.Array:
    """Pallas TPU `v5p` fused per-head RMSNorm + full-lane `pltpu.roll` NeoX RoPE."""
    if x.ndim < 3:
        raise ValueError(f"Expected x with shape (..., H, D) and ndim >= 3, got {x.shape}")
    h, d = int(x.shape[-2]), int(x.shape[-1])
    if d % 128 != 0:
        raise ValueError(f"Expected head_dim multiple of 128 for TPU v5p lanes, got {d}")
    if norm_weight is not None and norm_weight.shape not in ((d,), (h, d)):
        raise ValueError(f"Expected norm_weight shape ({d},) or ({h}, {d}), got {norm_weight.shape}")

    pos = _normalize_rope_positions(x.shape, positions)
    lead_tok = x.shape[:-2]
    t_orig = math.prod(lead_tok)
    if t_orig == 0:
        return jnp.empty(x.shape, dtype=jnp.bfloat16)

    # Tile in bounded `bt_tok` chunks (`bt_tok = 8` for H=2 or H=12 -> 16 or 96 rows/tile!)
    row_align = 16 // math.gcd(16, h)
    bt_tok = max(8, row_align)
    pad_tok = (bt_tok - (t_orig % bt_tok)) % bt_tok
    t_padded = t_orig + pad_tok
    num_tiles = t_padded // bt_tok

    x_flat = x.astype(jnp.bfloat16).reshape(t_orig, h, d)
    pos_flat = pos.reshape(t_orig)
    if pad_tok > 0:
        x_flat = jnp.pad(x_flat, ((0, pad_tok), (0, 0), (0, 0)))
        pos_flat = jnp.pad(pos_flat, ((0, pad_tok),))

    x_tiled = x_flat.reshape(num_tiles, bt_tok * h, d)
    pos_tiled = pos_flat.reshape(num_tiles, bt_tok)
    rope_const = _build_neox_rope_const(d, freq_base)

    if norm_weight is None or norm_weight.ndim == 1:
        in_specs = [
            pl.BlockSpec((None, bt_tok * h, d), lambda i, *_: (i, 0, 0)),
            pl.BlockSpec((2, d), lambda i, *_: (0, 0)),
        ]
        vmem_args: list[jax.Array] = [x_tiled, rope_const]
        apply_nw = norm_weight is not None
        if apply_nw:
            assert norm_weight is not None
            in_specs.append(pl.BlockSpec((d,), lambda i, *_: (0,)))
            vmem_args.append(norm_weight.astype(jnp.float32))

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tiles,),
            in_specs=in_specs,
            out_specs=pl.BlockSpec((None, bt_tok * h, d), lambda i, *_: (i, 0, 0)),
        )
        out_tiled = pl.pallas_call(
            functools.partial(
                _dspark_rms_rope_shared_w_kernel,
                bt_tok=bt_tok,
                h=h,
                d=d,
                apply_norm_w=apply_nw,
                eps=eps,
            ),
            out_shape=jax.ShapeDtypeStruct((num_tiles, bt_tok * h, d), jnp.bfloat16),
            grid_spec=grid_spec,
            compiler_params=_mosaic_cparams(("parallel",)),
            name=f"inkling2_v5p_dspark_rms_rope_h{h}",
        )(pos_tiled, *vmem_args)
    else:
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec((None, bt_tok * h, d), lambda i, *_: (i, 0, 0)),
                pl.BlockSpec((h, d), lambda i, *_: (0, 0)),
                pl.BlockSpec((2, d), lambda i, *_: (0, 0)),
            ],
            out_specs=pl.BlockSpec((None, bt_tok * h, d), lambda i, *_: (i, 0, 0)),
        )
        out_tiled = pl.pallas_call(
            functools.partial(
                _dspark_rms_rope_per_head_w_kernel,
                bt_tok=bt_tok,
                h=h,
                d=d,
                eps=eps,
            ),
            out_shape=jax.ShapeDtypeStruct((num_tiles, bt_tok * h, d), jnp.bfloat16),
            grid_spec=grid_spec,
            compiler_params=_mosaic_cparams(("parallel",)),
            name=f"inkling2_v5p_dspark_rms_rope_ph_h{h}",
        )(pos_tiled, x_tiled, norm_weight.astype(jnp.float32), rope_const)

    out_flat = out_tiled.reshape(t_padded, h, d)
    if pad_tok > 0:
        out_flat = out_flat[:t_orig]
    return out_flat.reshape(x.shape)


def _dspark_qk_rms_rope_kernel(
    pos_smem,       # (num_tiles, bt_tok) int32
    q_ref,          # (bt_tok * h_q, d) bf16
    k_ref,          # (bt_tok * h_kv, d) bf16
    qw_ref,         # (d,) f32
    kw_ref,         # (d,) f32
    rope_const_ref, # (2, d) f32
    q_out_ref,      # (bt_tok * h_q, d) bf16
    k_out_ref,      # (bt_tok * h_kv, d) bf16
    *,
    bt_tok: int,
    h_q: int,
    h_kv: int,
    d: int,
    eps: float,
):
    tile_i = pl.program_id(0)
    inv_row = rope_const_ref[0:1, :]
    sgn_row = rope_const_ref[1:2, :]
    qw_row = qw_ref[...].astype(jnp.float32)[None, :]
    kw_row = kw_ref[...].astype(jnp.float32)[None, :]
    half_d = d // 2
    inv_d = jnp.float32(1.0 / d)
    eps_f32 = jnp.float32(eps)

    cos_q_list, sin_q_list = [], []
    cos_k_list, sin_k_list = [], []
    for t in range(bt_tok):
        ang = pos_smem[tile_i, t].astype(jnp.float32) * inv_row
        c = jnp.cos(ang)
        s = jnp.sin(ang) * sgn_row
        cos_q_list.append(jnp.broadcast_to(c, (h_q, d)))
        sin_q_list.append(jnp.broadcast_to(s, (h_q, d)))
        cos_k_list.append(jnp.broadcast_to(c, (h_kv, d)))
        sin_k_list.append(jnp.broadcast_to(s, (h_kv, d)))

    cos_q = jnp.concatenate(cos_q_list, axis=0)
    sin_q = jnp.concatenate(sin_q_list, axis=0)
    cos_k = jnp.concatenate(cos_k_list, axis=0)
    sin_k = jnp.concatenate(sin_k_list, axis=0)

    qf = q_ref[...].astype(jnp.float32)
    q_norm = (
        qf * jax.lax.rsqrt(jnp.sum(qf * qf, axis=-1, keepdims=True) * inv_d + eps_f32) * qw_row
    ).astype(jnp.bfloat16).astype(jnp.float32)
    q_out_ref[...] = (q_norm * cos_q + pltpu.roll(q_norm, shift=half_d, axis=1) * sin_q).astype(
        jnp.bfloat16
    )

    kf = k_ref[...].astype(jnp.float32)
    k_norm = (
        kf * jax.lax.rsqrt(jnp.sum(kf * kf, axis=-1, keepdims=True) * inv_d + eps_f32) * kw_row
    ).astype(jnp.bfloat16).astype(jnp.float32)
    k_out_ref[...] = (k_norm * cos_k + pltpu.roll(k_norm, shift=half_d, axis=1) * sin_k).astype(
        jnp.bfloat16
    )


def dspark_rms_rope_v3(
    x: jax.Array,
    norm_weight: jax.Array | None,
    positions: jax.Array,
    *,
    freq_base: float = DSPARK_ROPE_FREQ_BASE,
    eps: float = RMS_NORM_EPS,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Unified fused DSpark RMSNorm + NeoX RoPE (`pltpu.roll` on TPU `v5p`, zero-concat view on CPU)."""
    if use_pallas is None:
        use_pallas = _is_tpu_backend()
    if use_pallas:
        return dspark_rms_rope_pallas_v3(
            x, norm_weight, positions, freq_base=freq_base, eps=eps
        )
    return dspark_rms_rope_jax_v3(
        x, norm_weight, positions, freq_base=freq_base, eps=eps
    )


def dspark_qk_rms_rope_v3(
    q: jax.Array,
    k: jax.Array,
    q_norm_weight: jax.Array,
    k_norm_weight: jax.Array,
    positions: jax.Array,
    *,
    freq_base: float = DSPARK_ROPE_FREQ_BASE,
    eps: float = RMS_NORM_EPS,
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Single-launch paired Q+K fused DSpark RMSNorm + NeoX RoPE (`pltpu.roll` on TPU, view on CPU)."""
    if q.ndim != k.ndim or q.ndim < 3 or q.shape[:-2] != k.shape[:-2] or q.shape[-1] != k.shape[-1]:
        raise ValueError(f"Incompatible q {q.shape} and k {k.shape}")
    if use_pallas is None:
        use_pallas = _is_tpu_backend()
    if not use_pallas:
        return (
            dspark_rms_rope_jax_v3(q, q_norm_weight, positions, freq_base=freq_base, eps=eps),
            dspark_rms_rope_jax_v3(k, k_norm_weight, positions, freq_base=freq_base, eps=eps),
        )
    if q_norm_weight.ndim != 1 or k_norm_weight.ndim != 1:
        return (
            dspark_rms_rope_pallas_v3(q, q_norm_weight, positions, freq_base=freq_base, eps=eps),
            dspark_rms_rope_pallas_v3(k, k_norm_weight, positions, freq_base=freq_base, eps=eps),
        )

    h_q, d = int(q.shape[-2]), int(q.shape[-1])
    h_kv = int(k.shape[-2])
    if d % 128 != 0:
        raise ValueError(f"Expected head_dim multiple of 128 for TPU v5p lanes, got {d}")
    if q_norm_weight.shape != (d,) or k_norm_weight.shape != (d,):
        raise ValueError(f"Expected 1D ({d},) Q/K norm weights, got {q_norm_weight.shape}, {k_norm_weight.shape}")

    pos = _normalize_rope_positions(q.shape, positions)
    lead_tok = q.shape[:-2]
    t_orig = math.prod(lead_tok)
    if t_orig == 0:
        return jnp.empty(q.shape, dtype=jnp.bfloat16), jnp.empty(k.shape, dtype=jnp.bfloat16)

    row_align = 16 // math.gcd(16, math.gcd(h_q, h_kv))
    bt_tok = max(8, row_align)
    pad_tok = (bt_tok - (t_orig % bt_tok)) % bt_tok
    t_padded = t_orig + pad_tok
    num_tiles = t_padded // bt_tok

    q_flat = q.astype(jnp.bfloat16).reshape(t_orig, h_q, d)
    k_flat = k.astype(jnp.bfloat16).reshape(t_orig, h_kv, d)
    pos_flat = pos.reshape(t_orig)
    if pad_tok > 0:
        q_flat = jnp.pad(q_flat, ((0, pad_tok), (0, 0), (0, 0)))
        k_flat = jnp.pad(k_flat, ((0, pad_tok), (0, 0), (0, 0)))
        pos_flat = jnp.pad(pos_flat, ((0, pad_tok),))

    q_tiled = q_flat.reshape(num_tiles, bt_tok * h_q, d)
    k_tiled = k_flat.reshape(num_tiles, bt_tok * h_kv, d)
    pos_tiled = pos_flat.reshape(num_tiles, bt_tok)
    rope_const = _build_neox_rope_const(d, freq_base)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(num_tiles,),
        in_specs=[
            pl.BlockSpec((None, bt_tok * h_q, d), lambda i, *_: (i, 0, 0)),
            pl.BlockSpec((None, bt_tok * h_kv, d), lambda i, *_: (i, 0, 0)),
            pl.BlockSpec((d,), lambda i, *_: (0,)),
            pl.BlockSpec((d,), lambda i, *_: (0,)),
            pl.BlockSpec((2, d), lambda i, *_: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((None, bt_tok * h_q, d), lambda i, *_: (i, 0, 0)),
            pl.BlockSpec((None, bt_tok * h_kv, d), lambda i, *_: (i, 0, 0)),
        ],
    )
    q_o, k_o = pl.pallas_call(
        functools.partial(
            _dspark_qk_rms_rope_kernel,
            bt_tok=bt_tok,
            h_q=h_q,
            h_kv=h_kv,
            d=d,
            eps=eps,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((num_tiles, bt_tok * h_q, d), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_tiles, bt_tok * h_kv, d), jnp.bfloat16),
        ],
        grid_spec=grid_spec,
        compiler_params=_mosaic_cparams(("parallel",)),
        name=f"inkling2_v5p_dspark_qk_rms_rope_hq{h_q}_hkv{h_kv}",
    )(
        pos_tiled,
        q_tiled,
        k_tiled,
        q_norm_weight.astype(jnp.float32),
        k_norm_weight.astype(jnp.float32),
        rope_const,
    )
    q_out = q_o.reshape(t_padded, h_q, d)[:t_orig].reshape(q.shape)
    k_out = k_o.reshape(t_padded, h_kv, d)[:t_orig].reshape(k.shape)
    return q_out, k_out


def quantize_dspark_ctx_kv_i8(
    k_c: jax.Array,
    v_c: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-token per-head symmetric INT8 quantization of DSpark context K and V (`[-127, 127]`).

    Works for any leading shape `(..., HEAD_DIM)` (both `(B, N_tok, H_kv, 128)` before transpose
    and `(B, H_kv, ctx_len, 128)` after transpose).

    Returns:
        `(k_i8, k_sc, v_i8, v_sc)` where `k_i8, v_i8` are `int8 (..., D)` and
        `k_sc, v_sc` are `bf16 (...)`.
    """
    if k_c.shape != v_c.shape:
        raise ValueError(f"Expected matching k_c and v_c shapes, got {k_c.shape} vs {v_c.shape}")
    k_f = k_c.astype(jnp.float32)
    v_f = v_c.astype(jnp.float32)
    k_sc = jnp.maximum(jnp.max(jnp.abs(k_f), axis=-1) / 127.0, 1e-12).astype(jnp.bfloat16)
    v_sc = jnp.maximum(jnp.max(jnp.abs(v_f), axis=-1) / 127.0, 1e-12).astype(jnp.bfloat16)
    k_i8 = jnp.clip(jnp.rint(k_f / k_sc.astype(jnp.float32)[..., None]), -127.0, 127.0).astype(jnp.int8)
    v_i8 = jnp.clip(jnp.rint(v_f / v_sc.astype(jnp.float32)[..., None]), -127.0, 127.0).astype(jnp.int8)
    return k_i8, k_sc, v_i8, v_sc


def dspark_two_way_attn_v3(
    q: jax.Array,
    k_blk: jax.Array,
    v_blk: jax.Array,
    k_ctx_l: jax.Array,
    v_ctx_l: jax.Array,
    ctx_valid: jax.Array,
    *,
    k_ctx_sc: jax.Array | None = None,
    v_ctx_sc: jax.Array | None = None,
    scale: float | None = None,
    flatten_heads: bool = False,
) -> jax.Array:
    """2-Way Online-Softmax DSpark Bidirectional Attention supporting BOTH `bf16` and `int8` ctx KV.

    When `k_ctx_l` / `v_ctx_l` are `int8` (`+ bf16` `k_ctx_sc, v_ctx_sc`), uses deferred 1D scale
    multiplication on BOTH `Q @ K_ctx^T` and `P_ctx @ V_ctx`:
      - `logits_ctx = einsum(q_h, k_ctx_i8.astype(bf16)) * (k_ctx_sc * scale)`
      - `acc_ctx    = einsum((p_ctx * v_ctx_sc).astype(bf16), v_ctx_i8.astype(bf16))`
    so `k_ctx_l` and `v_ctx_l` stream from HBM3 at 1 byte/elem (2x less HBM traffic & footprint)
    and `int8 -> bf16` converts losslessly inside the MXU load without 128-wide VPU dequantization!

    Args:
        q:          `(B, block, H_q, HEAD_DIM)` `bf16`
        k_blk:      `(B, block, H_kv, HEAD_DIM)` `bf16`
        v_blk:      `(B, block, H_kv, HEAD_DIM)` `bf16`
        k_ctx_l:    `(B, H_kv, ctx_len, HEAD_DIM)` `bf16` or `int8`
        v_ctx_l:    `(B, H_kv, ctx_len, HEAD_DIM)` `bf16` or `int8`
        ctx_valid:  `(B, ctx_len)` `bool`
        k_ctx_sc:   `(B, H_kv, ctx_len)` `bf16`/`f32` (required when `k_ctx_l` is quantized)
        v_ctx_sc:   `(B, H_kv, ctx_len)` `bf16`/`f32` (required when `v_ctx_l` is quantized)
        scale:      softmax scale (defaults to `1 / sqrt(HEAD_DIM)`)
        flatten_heads: if True, returns `(B, block, H_q * HEAD_DIM)` `bf16`;
                       otherwise returns `(B, block, H_q, HEAD_DIM)` `bf16`.
    """
    if q.ndim != 4 or k_blk.ndim != 4 or v_blk.ndim != 4:
        raise ValueError(f"Expected 4D q, k_blk, v_blk; got {q.shape}, {k_blk.shape}, {v_blk.shape}")
    bsz, block, h_q, head_dim = q.shape
    h_kv = int(k_blk.shape[2])
    if k_blk.shape != (bsz, block, h_kv, head_dim) or v_blk.shape != (bsz, block, h_kv, head_dim):
        raise ValueError(f"Mismatched k_blk/v_blk shapes: {k_blk.shape}, {v_blk.shape}")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    if k_ctx_l.ndim != 4 or v_ctx_l.shape != k_ctx_l.shape:
        raise ValueError(f"Expected matching 4D k_ctx_l/v_ctx_l, got {k_ctx_l.shape} vs {v_ctx_l.shape}")
    ctx_len = int(k_ctx_l.shape[2])
    if k_ctx_l.shape != (bsz, h_kv, ctx_len, head_dim):
        raise ValueError(
            f"Expected k_ctx_l shape ({bsz}, {h_kv}, {ctx_len}, {head_dim}), got {k_ctx_l.shape}"
        )
    if ctx_valid.shape != (bsz, ctx_len):
        raise ValueError(f"Expected ctx_valid shape ({bsz}, {ctx_len}), got {ctx_valid.shape}")

    is_quant_ctx = (k_ctx_l.dtype == jnp.int8) or (k_ctx_sc is not None) or (v_ctx_sc is not None)
    if is_quant_ctx:
        if k_ctx_sc is None or v_ctx_sc is None:
            raise ValueError("Both k_ctx_sc and v_ctx_sc must be provided for INT8 context KV")
        if k_ctx_sc.shape != (bsz, h_kv, ctx_len) or v_ctx_sc.shape != (bsz, h_kv, ctx_len):
            raise ValueError(
                f"Expected k_ctx_sc/v_ctx_sc shape ({bsz}, {h_kv}, {ctx_len}), "
                f"got {k_ctx_sc.shape}, {v_ctx_sc.shape}"
            )

    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(float(head_dim))) if scale is None else float(scale)

    q_h = (
        q.reshape(bsz, block, h_kv, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, block * gqa, head_dim)
        .astype(jnp.bfloat16)
    )

    # 1. Context attention (read-only on split ctx ring — zero buffer concat, deferred 1D scales)
    raw_logits_ctx = jnp.einsum(
        "bhqd,bhkd->bhqk",
        q_h,
        k_ctx_l.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    )
    if is_quant_ctx:
        assert k_ctx_sc is not None and v_ctx_sc is not None
        logits_ctx = raw_logits_ctx * (k_ctx_sc.astype(jnp.float32)[:, :, None, :] * sm_scale)
    else:
        logits_ctx = raw_logits_ctx * sm_scale

    valid_4d = ctx_valid[:, None, None, :]
    logits_ctx = jnp.where(valid_4d, logits_ctx, jnp.float32(NEG_INF))
    m_ctx = jnp.max(logits_ctx, axis=-1)  # (B, H_kv, block * gqa)
    p_ctx = jnp.where(
        valid_4d,
        jnp.exp2((logits_ctx - m_ctx[..., None]) * LOG2E),
        0.0,
    )
    l_ctx = jnp.sum(p_ctx, axis=-1)
    # Invalid ctx slots keep a previous session's K/V (slot reset only clears ctx_pos); p == 0 there,
    # but 0 * NaN == NaN in the PV product, so zero what multiplies p: the V scale, or bf16 V itself.
    valid_3d = ctx_valid[:, None, :]
    if is_quant_ctx:
        v_ctx_sc_ok = jnp.where(valid_3d, v_ctx_sc.astype(jnp.float32), 0.0)
        p_ctx_for_v = (p_ctx * v_ctx_sc_ok[:, :, None, :]).astype(jnp.bfloat16)
        v_ctx_bf16 = v_ctx_l.astype(jnp.bfloat16)
    else:
        p_ctx_for_v = p_ctx.astype(jnp.bfloat16)
        v_ctx_bf16 = jnp.where(valid_3d[..., None], v_ctx_l.astype(jnp.bfloat16), jnp.bfloat16(0.0))
    acc_ctx = jnp.einsum(
        "bhqk,bhkd->bhqd",
        p_ctx_for_v,
        v_ctx_bf16,
        preferred_element_type=jnp.float32,
    )

    # 2. Bidirectional 8-token block attention (all `block` tokens valid)
    k_blk_t = k_blk.transpose(0, 2, 1, 3).astype(jnp.bfloat16)  # (B, H_kv, block, D)
    v_blk_t = v_blk.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
    logits_blk = (
        jnp.einsum(
            "bhqd,bhkd->bhqk",
            q_h,
            k_blk_t,
            preferred_element_type=jnp.float32,
        )
        * sm_scale
    )
    m_blk = jnp.max(logits_blk, axis=-1)
    p_blk = jnp.exp2((logits_blk - m_blk[..., None]) * LOG2E)
    l_blk = jnp.sum(p_blk, axis=-1)
    acc_blk = jnp.einsum(
        "bhqk,bhkd->bhqd",
        p_blk.astype(jnp.bfloat16),
        v_blk_t,
        preferred_element_type=jnp.float32,
    )

    # 3. Exact FP32 online-softmax merge of Context + Block
    m_all = jnp.maximum(m_ctx, m_blk)
    w_ctx = jnp.exp2((m_ctx - m_all) * LOG2E)
    w_blk = jnp.exp2((m_blk - m_all) * LOG2E)
    l_all = l_ctx * w_ctx + l_blk * w_blk
    a_out = (acc_ctx * w_ctx[..., None] + acc_blk * w_blk[..., None]) / jnp.maximum(
        l_all[..., None], 1e-12
    )
    a_4d = (
        a_out.reshape(bsz, h_kv, block, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, block, h_q, head_dim)
        .astype(jnp.bfloat16)
    )
    if flatten_heads:
        return a_4d.reshape(bsz, block, h_q * head_dim)
    return a_4d


def dspark_paged_two_way_attn_v3(
    q: jax.Array,
    k_blk: jax.Array,
    v_blk: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    anchor_pos: jax.Array,
    *,
    num_splits: int = 1,
    shared_prefix_pages: int | jax.Array = 0,
    scale: float | None = None,
    flatten_heads: bool = False,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Full-context (327K) 3-way online-softmax DSpark Global Layer 2 attention over paged INT8 KV.

    Splits historical context `[0 .. anchor_pos - 1]` into:
      1. **Full prior pages** (`[0 .. num_full_pages * P - 1]`): zero-mask BlockSpec Split-K Pallas
         attention via `blockspec_far_splitk_pallas` (plus `blockspec_shared_prefix_splitk_pallas`
         for `B >= 2` batches sharing prefix pages).
      2. **Partial tail page** (`[num_full_pages * P .. anchor_pos - 1]`): zero-relayout Pallas DMA
         gather of 1 page/row via `gather_global_kv_pages_pallas_v3` with exact `< tail_len`
         NaN-safe masking on scales and logits.
      3. **Bidirectional `block`-token draft block** (`k_blk, v_blk` in `bf16`).

    Merges all three branches via exact FP32 online softmax. Accepts either 4D `(num_pages, H_kv, P, D)`
    or 5D `(1, num_pages, H_kv, P, D)` paged INT8 pools (with matching `(..., H_kv, 8, P)` `bf16` scales).
    """
    from torad_tpu.kernels.attention.far import (
        blockspec_far_splitk_pallas,
        blockspec_shared_prefix_splitk_pallas,
    )
    from torad_tpu.kernels.attention.sliding_window import gather_global_kv_pages_pallas_v3

    if q.ndim != 4 or k_blk.ndim != 4 or v_blk.ndim != 4:
        raise ValueError(f"Expected 4D q, k_blk, v_blk; got {q.shape}, {k_blk.shape}, {v_blk.shape}")
    bsz, block, h_q, head_dim = q.shape
    h_kv = int(k_blk.shape[2])
    if k_blk.shape != (bsz, block, h_kv, head_dim) or v_blk.shape != (bsz, block, h_kv, head_dim):
        raise ValueError(f"Mismatched k_blk/v_blk shapes: {k_blk.shape}, {v_blk.shape}")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    is_5d = k_pages.ndim == 5
    if not is_5d and k_pages.ndim != 4:
        raise ValueError(f"Expected 4D or 5D k_pages, got {k_pages.shape}")
    if v_pages.shape != k_pages.shape:
        raise ValueError(f"Mismatched k_pages/v_pages shapes: {k_pages.shape} vs {v_pages.shape}")
    page_size = int(k_pages.shape[-2])
    max_pages = int(block_tables.shape[1])
    layer_idx = 0 if is_5d else None

    gqa = h_q // h_kv
    q_grp = block * gqa
    q_pad = ((q_grp + 7) // 8) * 8
    sm_scale = (1.0 / math.sqrt(float(head_dim))) if scale is None else float(scale)

    q_h = (
        q.reshape(bsz, block, h_kv, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, q_grp, head_dim)
        .astype(jnp.bfloat16)
    )
    q_padded = jnp.pad(q_h, ((0, 0), (0, 0), (0, q_pad - q_grp), (0, 0))) if q_pad > q_grp else q_h

    ctx_len = jnp.clip(anchor_pos.astype(jnp.int32), 0, max_pages * page_size)  # (B,)
    num_full_pages = ctx_len // page_size                                       # (B,)
    tail_len = ctx_len - num_full_pages * page_size                             # (B,)

    def _empty_branch(_):
        return (
            jnp.zeros((bsz, h_kv, q_grp, head_dim), dtype=jnp.float32),
            jnp.full((bsz, h_kv, q_grp), NEG_INF, dtype=jnp.float32),
            jnp.zeros((bsz, h_kv, q_grp), dtype=jnp.float32),
        )

    def _run_per_seq_full(bt_in, nfull_in):
        a_s, m_s_raw, l_s_raw = blockspec_far_splitk_pallas(
            q_padded, k_pages, v_pages, k_scales, v_scales, bt_in, nfull_in,
            layer_idx=layer_idx, num_splits=num_splits, scale=sm_scale, use_pallas=use_pallas,
        )
        a_s = a_s[:, :, :, :q_grp, :]
        m_s_raw = m_s_raw[:, :, :, :q_grp]
        l_s_raw = l_s_raw[:, :, :, :q_grp]
        mf = jnp.max(m_s_raw, axis=1)
        ws = jnp.exp2((m_s_raw - mf[:, None, :, :]) * LOG2E)
        lf = jnp.sum(l_s_raw * ws, axis=1)
        af = jnp.sum(a_s * ws[:, :, :, :, None], axis=1)
        mf = jnp.where(lf > 0.0, mf, NEG_INF)
        return af, mf, lf

    # 1. Full prior pages `[0 .. num_full_pages * page_size - 1]`
    use_shared_prefix = (bsz >= 2) and not (
        isinstance(shared_prefix_pages, int) and shared_prefix_pages <= 0
    )
    if use_shared_prefix:
        sp_i32 = jnp.asarray(shared_prefix_pages, dtype=jnp.int32)
        n_shared = jnp.clip(sp_i32, 0, jnp.min(num_full_pages))
        acc_sh, m_sh, l_sh = jax.lax.cond(
            n_shared > 0,
            lambda _: blockspec_shared_prefix_splitk_pallas(
                q_h, k_pages, v_pages, k_scales, v_scales,
                block_tables[0], n_shared,
                layer_idx=layer_idx, num_splits=num_splits, scale=sm_scale, use_pallas=use_pallas,
            ),
            _empty_branch,
            None,
        )
        cols = jnp.minimum(jnp.arange(max_pages, dtype=jnp.int32) + n_shared, max_pages - 1)
        priv_bt = block_tables[:, cols]
        priv_nfull = jnp.maximum(num_full_pages - n_shared, 0)
        acc_pr, m_pr, l_pr = jax.lax.cond(
            jnp.any(priv_nfull > 0),
            lambda _: _run_per_seq_full(priv_bt, priv_nfull),
            _empty_branch,
            None,
        )
        m_full = jnp.maximum(m_sh, m_pr)
        w_sh = jnp.where(l_sh > 0.0, jnp.exp2((m_sh - m_full) * LOG2E), 0.0)
        w_pr = jnp.where(l_pr > 0.0, jnp.exp2((m_pr - m_full) * LOG2E), 0.0)
        l_full = l_sh * w_sh + l_pr * w_pr
        acc_full = acc_sh * w_sh[..., None] + acc_pr * w_pr[..., None]
        m_full = jnp.where(l_full > 0.0, m_full, NEG_INF)
    else:
        acc_full, m_full, l_full = jax.lax.cond(
            jnp.any(num_full_pages > 0),
            lambda _: _run_per_seq_full(block_tables, num_full_pages),
            _empty_branch,
            None,
        )

    # 2. Partial tail page `[num_full_pages * page_size .. anchor_pos - 1]` (zero-relayout 1-page DMA gather)
    def _run_tail(_):
        tail_page_idx = jnp.minimum(num_full_pages, max_pages - 1)
        tail_phys = block_tables[jnp.arange(bsz, dtype=jnp.int32), tail_page_idx]
        kt_bf16, vt_bf16, ks_bf16, vs_bf16 = gather_global_kv_pages_pallas_v3(
            k_pages, v_pages, k_scales, v_scales,
            tail_phys,
            layer_idx=layer_idx,
            use_pallas=use_pallas,
        )  # kt/vt: (B, H_kv, P, D) bf16; ks/vs: (B, H_kv, P) bf16
        tail_valid = jnp.arange(page_size, dtype=jnp.int32)[None, :] < tail_len[:, None]  # (B, P)
        ks_ok = jnp.where(tail_valid[:, None, :], ks_bf16.astype(jnp.float32), 0.0)
        vs_ok = jnp.where(tail_valid[:, None, :], vs_bf16.astype(jnp.float32), 0.0)
        raw_logits_t = jnp.einsum(
            "bhqd,bhkd->bhqk", q_h, kt_bf16, preferred_element_type=jnp.float32
        )
        logits_t = raw_logits_t * (ks_ok[:, :, None, :] * sm_scale)
        valid_4d = tail_valid[:, None, None, :]
        logits_t = jnp.where(valid_4d, logits_t, jnp.float32(NEG_INF))
        m_t = jnp.max(logits_t, axis=-1)
        p_t = jnp.where(valid_4d, jnp.exp2((logits_t - m_t[..., None]) * LOG2E), 0.0)
        l_t = jnp.sum(p_t, axis=-1)
        p_t_vs = (p_t * vs_ok[:, :, None, :]).astype(jnp.bfloat16)
        acc_t = jnp.einsum("bhqk,bhkd->bhqd", p_t_vs, vt_bf16, preferred_element_type=jnp.float32)
        m_t = jnp.where(l_t > 0.0, m_t, jnp.float32(NEG_INF))
        return acc_t, m_t, l_t

    acc_tail, m_tail, l_tail = jax.lax.cond(
        jnp.any(tail_len > 0),
        _run_tail,
        _empty_branch,
        None,
    )

    # 3. Bidirectional `block`-token draft block attention (all `block` tokens valid)
    k_blk_t = k_blk.transpose(0, 2, 1, 3).astype(jnp.bfloat16)  # (B, H_kv, block, D)
    v_blk_t = v_blk.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
    logits_blk = (
        jnp.einsum("bhqd,bhkd->bhqk", q_h, k_blk_t, preferred_element_type=jnp.float32)
        * sm_scale
    )
    m_blk = jnp.max(logits_blk, axis=-1)
    p_blk = jnp.exp2((logits_blk - m_blk[..., None]) * LOG2E)
    l_blk = jnp.sum(p_blk, axis=-1)
    acc_blk = jnp.einsum(
        "bhqk,bhkd->bhqd", p_blk.astype(jnp.bfloat16), v_blk_t, preferred_element_type=jnp.float32
    )

    # 4. Exact 3-way FP32 online-softmax merge: Full Pages + Partial Tail + Draft Block
    # Guard against any non-finite scale/accumulator poisoning the merge (only finite branches merge).
    full_ok = (l_full > 0.0) & jnp.isfinite(m_full) & jnp.isfinite(l_full) & jnp.all(jnp.isfinite(acc_full), axis=-1)
    tail_ok = (l_tail > 0.0) & jnp.isfinite(m_tail) & jnp.isfinite(l_tail) & jnp.all(jnp.isfinite(acc_tail), axis=-1)
    m_full_safe = jnp.where(full_ok, m_full, jnp.float32(-1e30))
    m_tail_safe = jnp.where(tail_ok, m_tail, jnp.float32(-1e30))
    l_full_safe = jnp.where(full_ok, l_full, jnp.float32(0.0))
    l_tail_safe = jnp.where(tail_ok, l_tail, jnp.float32(0.0))
    acc_full_safe = jnp.where(full_ok[..., None], acc_full, jnp.float32(0.0))
    acc_tail_safe = jnp.where(tail_ok[..., None], acc_tail, jnp.float32(0.0))

    m_all = jnp.maximum(jnp.maximum(m_full_safe, m_tail_safe), m_blk)
    w_full = jnp.where(full_ok, jnp.exp2((m_full_safe - m_all) * LOG2E), 0.0)
    w_tail = jnp.where(tail_ok, jnp.exp2((m_tail_safe - m_all) * LOG2E), 0.0)
    w_blk = jnp.exp2((m_blk - m_all) * LOG2E)
    l_all = l_full_safe * w_full + l_tail_safe * w_tail + l_blk * w_blk
    a_out = (
        acc_full_safe * w_full[..., None]
        + acc_tail_safe * w_tail[..., None]
        + acc_blk * w_blk[..., None]
    ) / jnp.maximum(l_all[..., None], 1e-12)
    a_4d = (
        a_out.reshape(bsz, h_kv, block, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, block, h_q, head_dim)
        .astype(jnp.bfloat16)
    )
    if flatten_heads:
        return a_4d.reshape(bsz, block, h_q * head_dim)
    return a_4d


def post_conv_res_m1_pallas_v3(
    res_8: jax.Array,         # (8, D) bf16 residual stream (row 0 live, rows 1..7 zero)
    x_8: jax.Array,           # (8, D) bf16 attention/MoE output after TP psum (row 0 live)
    past_all_8: jax.Array,    # (L_all, 8, D) bf16 hoisted 3-tap conv past (rows 0..2 valid)
    w_all: jax.Array,         # (L_w, 8, D) f32 static post-conv weights (rows 0..3 valid)
    *,
    layer_idx: jax.Array | int,
    w_idx: jax.Array | int,
    add_residual: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Fused Dual-TC VMEM Post-ShortConv + Residual Add + Zero-Pad-to-8 for `B=1, Q=1`!

    Replaces all 96 per-step post-conv `jnp.concatenate` + 4-tap mul-add + residual add +
    `row0_mask_8_f32` zero-pad chains with ONE spill-free Pallas call (`bc=1152`, 9 VREGs live)
    feeding `(8, D) bf16` directly into the next `attn_res_mix_norm_v3`.
    """
    d_dim = int(res_8.shape[1])
    bc = 1152 if (d_dim % 1152 == 0) else (512 if (d_dim % 512 == 0) else d_dim)
    n_grid = d_dim // bc
    il_arr = jnp.asarray([layer_idx], dtype=jnp.int32)
    wi_arr = jnp.asarray([w_idx], dtype=jnp.int32)

    def _kfn(il_s, wi_s, res_ref, x_ref, past_ref, w_ref, cur_out_ref, past_out_ref):
        row_iota = jax.lax.broadcasted_iota(jnp.int32, (8, bc), 0)
        row0_m = row_iota == 0
        z = jnp.zeros((8, bc), dtype=jnp.float32)

        x_r0 = jnp.where(row0_m, x_ref[...].astype(jnp.float32), z)
        pk = past_ref[...].astype(jnp.float32)
        w = w_ref[...].astype(jnp.float32)

        w4 = jnp.where(row_iota < 3, pk, jnp.where(row_iota == 3, pltpu.roll(x_r0, 3, axis=0), z))
        conv_sum = jnp.sum(jnp.where(row_iota < 4, w4 * w, z), axis=0, keepdims=True)
        conv_1 = (jnp.sum(x_r0, axis=0, keepdims=True) + conv_sum) * jnp.float32(1.0 / math.sqrt(5.0))
        conv_bf16_f32 = jnp.broadcast_to(conv_1, (8, bc)).astype(jnp.bfloat16).astype(jnp.float32)

        if add_residual:
            cur_f32 = res_ref[...].astype(jnp.float32) + conv_bf16_f32
        else:
            cur_f32 = conv_bf16_f32

        cur_out_ref[...] = jnp.where(row0_m, cur_f32, z).astype(jnp.bfloat16)
        past_out_ref[...] = jnp.where(row_iota < 3, pltpu.roll(w4, 7, axis=0), z).astype(jnp.bfloat16)

    cost_est = pl.CostEstimate(
        flops=int(12 * d_dim),
        transcendentals=0,
        bytes_accessed=int(8 * d_dim * (2 + 2 + 2 + 4 + 2 + 2)),
    )

    return pl.pallas_call(
        _kfn,
        out_shape=[
            jax.ShapeDtypeStruct((8, d_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, d_dim), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n_grid,),
            in_specs=[
                pl.BlockSpec((8, bc), lambda c, *_: (0, c)),
                pl.BlockSpec((8, bc), lambda c, *_: (0, c)),
                pl.BlockSpec((None, 8, bc), lambda c, il, wi: (il[0], 0, c)),
                pl.BlockSpec((None, 8, bc), lambda c, il, wi: (wi[0], 0, c)),
            ],
            out_specs=[
                pl.BlockSpec((8, bc), lambda c, *_: (0, c)),
                pl.BlockSpec((8, bc), lambda c, *_: (0, c)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=cost_est,
        name=f"inkling2_v5p_post_conv_res_m1_{'add' if add_residual else 'set'}",
    )(il_arr, wi_arr, res_8, x_8, past_all_8, w_all)


def _short_conv_q8_vmem(
    x_ref,                # (1, 8, bc) bf16 VMEM ref for current 8 tokens [x0..x7]
    past_ref,             # (1, 8, bc) bf16 VMEM ref for past 3 tokens in rows 0..2 ([t-3, t-2, t-1])
    w_ref,                # (8, bc) f32 VMEM ref with static taps in rows 0..3 ([w0..w3])
    row_iota: jax.Array,  # (8, bc) int32 broadcasted row index 0..7
    bc: int,
    past_out_ref=None,    # optional (1, 8, bc) bf16 VMEM ref for next 3-tap past [x5, x6, x7]
) -> jax.Array:
    """Exact `Q=8` 4-tap causal depthwise ShortConv in VMEM (`(8, bc) bf16`).

    Streams `x_ref[0]` and `past_ref[0]` from VMEM tap-by-tap in exact `_short_conv_1d` FP32
    order (`lag3*w0 + lag2*w1 + lag1*w2 + lag0*w3`, then `(x_f + out) * (1 / sqrt(5))`, then BF16
    round) so peak live VREGs stay <= 27 at `bc=1152` (9 VREGs/tensor, zero spills on TPU v5p)
    and `x_r3` writes `past_out_ref[0]` directly with zero extra VPU roll.
    """
    x_r3 = pltpu.roll(x_ref[0].astype(jnp.float32), 3, axis=0)
    if past_out_ref is not None:
        z = jnp.zeros((8, bc), dtype=jnp.float32)
        past_out_ref[0] = jnp.where(row_iota < 3, x_r3, z).astype(jnp.bfloat16)

    lag3 = jnp.where(row_iota < 3, past_ref[0].astype(jnp.float32), x_r3)
    w0 = jnp.broadcast_to(w_ref[0:1, :].astype(jnp.float32), (8, bc))
    conv_acc = lag3 * w0

    lag2 = jnp.where(
        row_iota < 2,
        pltpu.roll(past_ref[0].astype(jnp.float32), 7, axis=0),
        pltpu.roll(x_ref[0].astype(jnp.float32), 2, axis=0),
    )
    w1 = jnp.broadcast_to(w_ref[1:2, :].astype(jnp.float32), (8, bc))
    conv_acc = conv_acc + lag2 * w1

    lag1 = jnp.where(
        row_iota == 0,
        pltpu.roll(past_ref[0].astype(jnp.float32), 6, axis=0),
        pltpu.roll(x_ref[0].astype(jnp.float32), 1, axis=0),
    )
    w2 = jnp.broadcast_to(w_ref[2:3, :].astype(jnp.float32), (8, bc))
    conv_acc = conv_acc + lag1 * w2

    x_f = x_ref[0].astype(jnp.float32)
    w3 = jnp.broadcast_to(w_ref[3:4, :].astype(jnp.float32), (8, bc))
    conv_acc = conv_acc + x_f * w3

    return ((x_f + conv_acc) * jnp.float32(1.0 / math.sqrt(5.0))).astype(jnp.bfloat16)


def _post_conv_res_q8_core(x_ref, past_ref, w_ref, res_ref, cur_out_ref, past_out_ref, bc: int):
    row_iota = jax.lax.broadcasted_iota(jnp.int32, (8, bc), 0)
    conv_bf16 = _short_conv_q8_vmem(
        x_ref, past_ref, w_ref, row_iota, bc, past_out_ref=past_out_ref
    )
    if res_ref is not None:
        cur_out_ref[0] = (
            res_ref[0].astype(jnp.float32) + conv_bf16.astype(jnp.float32)
        ).astype(jnp.bfloat16)
    else:
        cur_out_ref[0] = conv_bf16


def _post_conv_res_q8_add_past_kernel(
    il_s, wi_s, res_ref, x_ref, past_ref, w_ref, cur_out_ref, past_out_ref, *, bc: int
):
    _post_conv_res_q8_core(x_ref, past_ref, w_ref, res_ref, cur_out_ref, past_out_ref, bc)


def _post_conv_res_q8_add_kernel(
    il_s, wi_s, res_ref, x_ref, past_ref, w_ref, cur_out_ref, *, bc: int
):
    _post_conv_res_q8_core(x_ref, past_ref, w_ref, res_ref, cur_out_ref, None, bc)


def _post_conv_res_q8_set_past_kernel(
    il_s, wi_s, x_ref, past_ref, w_ref, cur_out_ref, past_out_ref, *, bc: int
):
    _post_conv_res_q8_core(x_ref, past_ref, w_ref, None, cur_out_ref, past_out_ref, bc)


def _post_conv_res_q8_set_kernel(
    il_s, wi_s, x_ref, past_ref, w_ref, cur_out_ref, *, bc: int
):
    _post_conv_res_q8_core(x_ref, past_ref, w_ref, None, cur_out_ref, None, bc)


def _post_conv_res_q8_batched_core(
    x_ref, past_ref, w_ref, res_ref, cur_out_ref, past_out_ref, *, b_tile: int, bc: int
):
    """Batch-tiled `(b_tile, 8, bc)` ShortConv + residual sharing `w_ref` across all `b_tile` slots."""
    row_iota = jax.lax.broadcasted_iota(jnp.int32, (8, bc), 0)
    w0 = jnp.broadcast_to(w_ref[0:1, :].astype(jnp.float32), (8, bc))
    w1 = jnp.broadcast_to(w_ref[1:2, :].astype(jnp.float32), (8, bc))
    w2 = jnp.broadcast_to(w_ref[2:3, :].astype(jnp.float32), (8, bc))
    w3 = jnp.broadcast_to(w_ref[3:4, :].astype(jnp.float32), (8, bc))
    inv_s5 = jnp.float32(1.0 / math.sqrt(5.0))
    z = jnp.zeros((8, bc), dtype=jnp.float32) if past_out_ref is not None else None
    for bi in range(b_tile):
        xf = x_ref[bi].astype(jnp.float32)
        pf = past_ref[bi].astype(jnp.float32)
        x_r3 = pltpu.roll(xf, 3, axis=0)
        if past_out_ref is not None:
            past_out_ref[bi] = jnp.where(row_iota < 3, x_r3, z).astype(jnp.bfloat16)
        lag3 = jnp.where(row_iota < 3, pf, x_r3)
        acc = lag3 * w0
        lag2 = jnp.where(row_iota < 2, pltpu.roll(pf, 7, axis=0), pltpu.roll(xf, 2, axis=0))
        acc = acc + lag2 * w1
        lag1 = jnp.where(row_iota == 0, pltpu.roll(pf, 6, axis=0), pltpu.roll(xf, 1, axis=0))
        acc = acc + lag1 * w2
        acc = acc + xf * w3
        conv_bf16 = ((xf + acc) * inv_s5).astype(jnp.bfloat16)
        if res_ref is not None:
            cur_out_ref[bi] = (
                res_ref[bi].astype(jnp.float32) + conv_bf16.astype(jnp.float32)
            ).astype(jnp.bfloat16)
        else:
            cur_out_ref[bi] = conv_bf16


def _post_conv_res_q8_bt_add_past_kernel(
    il_s, wi_s, res_ref, x_ref, past_ref, w_ref, cur_out_ref, past_out_ref, *, b_tile: int, bc: int
):
    _post_conv_res_q8_batched_core(
        x_ref, past_ref, w_ref, res_ref, cur_out_ref, past_out_ref, b_tile=b_tile, bc=bc
    )


def _post_conv_res_q8_bt_add_kernel(
    il_s, wi_s, res_ref, x_ref, past_ref, w_ref, cur_out_ref, *, b_tile: int, bc: int
):
    _post_conv_res_q8_batched_core(
        x_ref, past_ref, w_ref, res_ref, cur_out_ref, None, b_tile=b_tile, bc=bc
    )


def _post_conv_res_q8_bt_set_past_kernel(
    il_s, wi_s, x_ref, past_ref, w_ref, cur_out_ref, past_out_ref, *, b_tile: int, bc: int
):
    _post_conv_res_q8_batched_core(
        x_ref, past_ref, w_ref, None, cur_out_ref, past_out_ref, b_tile=b_tile, bc=bc
    )


def _post_conv_res_q8_bt_set_kernel(
    il_s, wi_s, x_ref, past_ref, w_ref, cur_out_ref, *, b_tile: int, bc: int
):
    _post_conv_res_q8_batched_core(
        x_ref, past_ref, w_ref, None, cur_out_ref, None, b_tile=b_tile, bc=bc
    )


def post_conv_res_q8_pallas_v3(
    res: jax.Array,           # (B, Q, D) bf16 residual stream (2 <= Q <= 8)
    x: jax.Array,             # (B, Q, D) bf16 attention/MoE output after TP psum (2 <= Q <= 8)
    past_all_8: jax.Array,    # (L_all, B, 8, D) bf16 hoisted 3-tap conv past (rows 0..2 = [t-3, t-2, t-1])
    w_all: jax.Array,         # (L_w, 8, D) f32 static post-conv weights (rows 0..3 = [w0, w1, w2, w3])
    *,
    layer_idx: jax.Array | int,
    w_idx: jax.Array | int,
    add_residual: bool = True,
    return_past_out: bool = False,
    interpret: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Fused Dual-TC VMEM Post-ShortConv + Residual Add for `2 <= Q <= 8` (`B=1..32` Verify).

    For `B >= 8` divisible by 4 on `D % 2304 == 0`, uses batch-tiled `b_tile in {4, 8}, bc=2304`
    with `grid=(D // bc, B // b_tile)` and `("parallel", "arbitrary")` semantics so `w_all` is
    DMA'd once per TensorCore instead of `B` times (`1.07x-1.13x`, saving `1.1-2.3 ms/step`
    across 96 calls on TPU v5p with `0.0` bit-exact diff).
    """
    if x.ndim != 3:
        raise ValueError(f"Expected x with shape (B, 2..8, D), got {x.shape}")
    bsz, q_len, d_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    add_res = bool(add_residual)
    emit_past = bool(return_past_out)
    if emit_past:
        if q_len != 8:
            raise ValueError(
                f"post_conv_res_q8_pallas_v3 with return_past_out=True requires Q=8, got x.shape={x.shape}"
            )
    elif not (2 <= q_len <= 8):
        raise ValueError(
            f"post_conv_res_q8_pallas_v3 requires 2 <= Q <= 8, got x.shape={x.shape}"
        )
    if res.shape != (bsz, q_len, d_dim):
        raise ValueError(f"Expected res shape {(bsz, q_len, d_dim)}, got {res.shape}")
    if past_all_8.ndim != 4 or past_all_8.shape[1:] != (bsz, 8, d_dim):
        raise ValueError(
            f"Expected past_all_8 shape (L_all, {bsz}, 8, {d_dim}), got {past_all_8.shape}"
        )
    if w_all.ndim != 3 or w_all.shape[1:] != (8, d_dim):
        raise ValueError(f"Expected w_all shape (L_w, 8, {d_dim}), got {w_all.shape}")

    use_batch_tiled = (bsz >= 8) and (bsz % 4 == 0) and (d_dim % 2304 == 0)
    if use_batch_tiled:
        b_tile = 8 if (bsz >= 16 and bsz % 8 == 0) else 4
        bc = 2304
        n_c = d_dim // bc
        n_b = bsz // b_tile
    else:
        b_tile = 1
        bc = (
            1152
            if (d_dim % 1152 == 0)
            else (512 if (d_dim % 512 == 0) else (128 if (d_dim % 128 == 0) else d_dim))
        )
        n_c = d_dim // bc
        n_b = bsz

    pad_q = 8 - q_len
    res_in = res if res.dtype == jnp.bfloat16 else res.astype(jnp.bfloat16)
    x_in = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
    if pad_q > 0:
        if add_res:
            res_in = jnp.pad(res_in, ((0, 0), (0, pad_q), (0, 0)))
        x_in = jnp.pad(x_in, ((0, 0), (0, pad_q), (0, 0)))
    past_in = past_all_8 if past_all_8.dtype == jnp.bfloat16 else past_all_8.astype(jnp.bfloat16)
    w_in = w_all if w_all.dtype == jnp.float32 else w_all.astype(jnp.float32)

    il_arr = jnp.asarray(layer_idx, dtype=jnp.int32).reshape((1,))
    wi_arr = jnp.asarray(w_idx, dtype=jnp.int32).reshape((1,))

    if use_batch_tiled:
        if add_res and emit_past:
            kfn = functools.partial(_post_conv_res_q8_bt_add_past_kernel, b_tile=b_tile, bc=bc)
        elif add_res:
            kfn = functools.partial(_post_conv_res_q8_bt_add_kernel, b_tile=b_tile, bc=bc)
        elif emit_past:
            kfn = functools.partial(_post_conv_res_q8_bt_set_past_kernel, b_tile=b_tile, bc=bc)
        else:
            kfn = functools.partial(_post_conv_res_q8_bt_set_kernel, b_tile=b_tile, bc=bc)
        x_spec = pl.BlockSpec((b_tile, 8, bc), lambda c, b, il, wi: (b, 0, c))
        past_spec = pl.BlockSpec((None, b_tile, 8, bc), lambda c, b, il, wi: (il[0], b, 0, c))
        w_spec = pl.BlockSpec((None, 8, bc), lambda c, b, il, wi: (wi[0], 0, c))
        grid_shape = (n_c, n_b)
        dim_sem = ("parallel", "arbitrary")
    else:
        if add_res and emit_past:
            kfn = functools.partial(_post_conv_res_q8_add_past_kernel, bc=bc)
        elif add_res:
            kfn = functools.partial(_post_conv_res_q8_add_kernel, bc=bc)
        elif emit_past:
            kfn = functools.partial(_post_conv_res_q8_set_past_kernel, bc=bc)
        else:
            kfn = functools.partial(_post_conv_res_q8_set_kernel, bc=bc)
        x_spec = pl.BlockSpec((1, 8, bc), lambda b, c, il, wi: (b, 0, c))
        past_spec = pl.BlockSpec((None, 1, 8, bc), lambda b, c, il, wi: (il[0], b, 0, c))
        w_spec = pl.BlockSpec((None, 8, bc), lambda b, c, il, wi: (wi[0], 0, c))
        grid_shape = (bsz, n_c)
        dim_sem = ("parallel", "parallel")

    if add_res:
        in_specs = [x_spec, x_spec, past_spec, w_spec]
        vmem_args = (res_in, x_in, past_in, w_in)
    else:
        in_specs = [x_spec, past_spec, w_spec]
        vmem_args = (x_in, past_in, w_in)

    out_s = jax.ShapeDtypeStruct((bsz, 8, d_dim), jnp.bfloat16)
    if emit_past:
        out_shape: Any = [out_s, out_s]
        out_specs: Any = [x_spec, x_spec]
    else:
        out_shape = out_s
        out_specs = x_spec

    bytes_per_elem = 6 + (2 if add_res else 0) + (2 if emit_past else 0)
    cost_est = pl.CostEstimate(
        flops=int((10 if add_res else 9) * bsz * 8 * d_dim),
        transcendentals=0,
        bytes_accessed=int(bsz * 8 * d_dim * bytes_per_elem + 8 * d_dim * 4),
    )

    pallas_interp = (
        pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        if (interpret and not _is_tpu_interpret_active())
        else False
    )

    out = pl.pallas_call(
        kfn,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=grid_shape,
            in_specs=in_specs,
            out_specs=out_specs,
        ),
        compiler_params=_mosaic_cparams(dim_sem, interpret=interpret),
        cost_estimate=cost_est,
        interpret=pallas_interp,
        name=f"inkling2_v5p_post_conv_res_q8_{'add' if add_res else 'set'}{'_past' if emit_past else ''}",
    )(il_arr, wi_arr, *vmem_args)
    if emit_past:
        return (out[0], out[1])
    return out[:, :q_len, :] if pad_q > 0 else out
