"""Overlapped 4-Chip TPU v5p-8 ICI Collectives for Inkling 2 Small (v3).

Eliminates serialized MXU/VPU <-> ICI stalls and redundant 4-way replicated ShortConv state/compute
across all 48 layers on 4-chip Cloud TPU `v5p-8` (`TP=4 / EP=4`):

  1. `w8a8_row_parallel_overlapped_psum_v3`:
       Quantizes `x` (`(..., K_shard)`) to symmetric `int8` + `float32` scale **once**, splits the
       `N = 4608` output dimension of `w_o` / `w_down` into `num_chunks` (`2 x 2304` or `4 x 1152`,
       all exact `128`-column TPU `v5p` MXU multiples), and pipelines chunk `c` ICI `lax.psum`
       (or `lax.psum_scatter`) against chunk `c + 1` MXU `INT8xINT8 -> INT32` GEMM using a
       1-chunk-lookahead `lax.optimization_barrier` DAG that prevents XLA `DotMerger` and
       `AllReduceCombiner` from re-serializing the chunks while leaving `psum(c)` and `dot(c+1)`
       topologically independent for `AsyncCollectiveCreator` + `LatencyHidingScheduler`.

  2. `psum_scatter_depthwise_conv_allgather_v3`:
       Exploits the channel-independence of Inkling 2 Small's depthwise `K=4` `attn_post_conv` and
       `ffn_post_conv` (`D = 4608 = 4 x 1152`):
         - `lax.psum_scatter`: `(B, Q, 4608) -> (B, Q, 1152)` per chip (1st half of ring AR),
         - `depthwise_short_conv_1d`: runs on **1/4th the channels (`1152` vs `4608`)** ->
           **4.0x reduction in ShortConv VPU FLOPs** and **4.0x reduction in `conv_attn_post` +
           `conv_ffn_post` HBM3 capacity & bandwidth** (`540.0 MiB/chip -> 135.0 MiB/chip` at
           high-concurrency serving, saving `405 MiB/chip = 1.62 GiB` cluster HBM3),
         - `lax.all_gather`: `(B, Q, 1152) -> (B, Q, 4608)` (2nd half of ring AR, zero extra ICI
           bytes vs `lax.psum`) while keeping the updated `(B, 3 + Q, 1152)` ShortConv window
           chip-local!

  3. `pallas_ag_w8a8_matmul_v3`:
       Adapted from `vllm_torchtpu/kernels/collectives/all_gather_matmul.py` for TP-sharded
       activations `(M_per_chip, K)` (`M = TP * M_per_chip >= 32`):
         - Quantizes local `(M_per_chip, K)` `bfloat16` -> `int8` + `float32` scale **before** ICI
           all-gather (**4x less quantization work** and **2x smaller INT8 ICI payload** vs BF16),
         - Executes a Pallas TPU `v5p` kernel with neighbor double-barrier synchronization,
           bidirectional async ICI ring remote DMAs (`pltpu.make_async_remote_copy` across left &
           right torus links simultaneously), double-buffered local HBM->VMEM K-tile prefetch, and
           `INT8xINT8 -> INT32` MXU accumulation,
         - Cleanly falls back to pure JAX (`ag_w8a8_matmul_ref`) on CPU or when `M < 32` with
           bit-exact (`max_abs == 0.0`) parity against `lax.all_gather` + `w8a8_dense_linear`.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
from typing import Callable

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P
from jax.typing import DTypeLike

from torad_tpu.kernels.moe.w4a8_layout import (
    W8A8DenseWeight,
    dynamic_quantize_activations_i8,
)
from torad_tpu.kernels.defaults import (
    HIDDEN_SIZE,
    NUM_LAYERS,
    SCONV_KERNEL_SIZE,
    V5P_MXU_SIZE,
    V5P_NUM_CHIPS,
)

# Default VMEM cap for Pallas AG+W8A8 auto-tiler (~12 MiB << 60 MiB v5p scoped VMEM)
_AG_W8A8_MAX_VMEM_BYTES = 12 * 1024 * 1024

# Tuned `(bn, bk)` tile table for Inkling 2 Small column-parallel shapes on 4-chip TPU `v5p-8`
# Key: `(k_pad, n_pad)` -> `(bn, bk)` (all multiples of 128)
_TUNED_AG_W8A8_TILES_V5P: dict[tuple[int, int], tuple[int, int]] = {
    (4608, 3840): (1280, 768),   # SWA w_qkvgr (N_loc=3776 padded to 3840)
    (4608, 3328): (832, 768),    # Global w_qgr (N_loc=3264 padded to 3328 -> 26*128, 832 not div? 3328/2=1664!)
    (4608, 1152): (1152, 768),   # 4608 // 4 = 1152
    (4608, 2304): (1152, 768),   # Gate/Up shard
    (4608, 4608): (1152, 768),   # Full hidden
    (1536, 1152): (1152, 512),   # O-proj shard
    (1536, 4608): (1152, 512),   # Full O-proj
}
# Fix Global w_qgr (3328 = 26 * 128 = 2 * 13 * 128 -> bn = 1664 = 13 * 128)
_TUNED_AG_W8A8_TILES_V5P[(4608, 3328)] = (1664, 768)


def _unpack_w8a8_weight(
    weight: W8A8DenseWeight | tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    if isinstance(weight, W8A8DenseWeight):
        return weight.w_i8, weight.w_sc
    if isinstance(weight, tuple) and len(weight) == 2:
        return weight[0], weight[1]
    raise TypeError(f"Expected W8A8DenseWeight or (w_i8, w_sc) tuple, got {type(weight)!r}")


def _is_tpu_backend() -> bool:
    return jax.default_backend() == "tpu"


def _is_tpu_interpret_active(interpret: bool | pltpu.InterpretParams = False) -> bool:
    if interpret:
        return True
    try:
        from jax._src import config as jax_config

        return jax_config.pallas_tpu_interpret_mode_context_manager.value is not None
    except Exception:
        return False


def _has_abstract_tpu_mesh() -> bool:
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.abstract_device is None:
        return False
    kind = getattr(mesh.abstract_device, "device_kind", "")
    return "TPU" in str(kind)


# ---------------------------------------------------------------------------
# 1. Chunk-Pipelined W8A8 Row-Parallel Matmul + Overlapped ICI `psum` / `psum_scatter`
# ---------------------------------------------------------------------------
def _w8a8_chunk_dot(
    x_i8: jax.Array,
    x_sc: jax.Array,
    w_i8_chunk: jax.Array,
    w_sc_chunk: jax.Array,
    out_dtype: DTypeLike,
) -> jax.Array:
    """Exact W8A8 `INT8xINT8 -> INT32` MXU dot + FP32 per-token/per-channel dequantization."""
    acc = lax.dot_general(
        x_i8,
        w_i8_chunk,
        dimension_numbers=(((x_i8.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    out_f32 = acc.astype(jnp.float32) * (x_sc[..., None] * w_sc_chunk.astype(jnp.float32))
    return out_f32 if out_dtype == jnp.float32 else out_f32.astype(out_dtype)


def _split_scatter_stripe_widths(n_per_chip: int, num_chunks: int) -> tuple[int, ...]:
    """Split `n_per_chip` into `num_chunks` widths, preferring exact multiples of 128."""
    if num_chunks <= 0:
        raise ValueError(f"num_chunks must be >= 1, got {num_chunks}")
    if num_chunks == 1:
        return (n_per_chip,)
    if n_per_chip % V5P_MXU_SIZE == 0 and (n_per_chip // V5P_MXU_SIZE) >= num_chunks:
        total_tiles = n_per_chip // V5P_MXU_SIZE
        base = total_tiles // num_chunks
        rem = total_tiles % num_chunks
        # Place larger tile counts at the tail (e.g. 1152 -> (512, 640) for 2 chunks,
        # (256, 256, 256, 384) for 4 chunks) so chunk 0 finishes earliest to kick off ICI!
        return tuple(
            (base + (1 if i >= num_chunks - rem else 0)) * V5P_MXU_SIZE
            for i in range(num_chunks)
        )
    if n_per_chip % num_chunks != 0:
        raise ValueError(
            f"n_per_chip={n_per_chip} is neither divisible by num_chunks={num_chunks} "
            f"nor splittable into >= {num_chunks} tiles of {V5P_MXU_SIZE}"
        )
    w = n_per_chip // num_chunks
    return (w,) * num_chunks


def prepack_w8a8_for_pipelined_scatter(
    weight: W8A8DenseWeight | tuple[jax.Array, jax.Array],
    *,
    tp_size: int = V5P_NUM_CHIPS,
    num_chunks: int = 2,
) -> W8A8DenseWeight:
    """Offline weight column permutation so `scatter_output=True` slices contiguous HBM columns.

    Reorders `N = tp_size * n_per_chip` columns from `[chip 0 .. chip TP-1]` layout into
    `num_chunks` contiguous `psum_scatter` stripes, where stripe `c` has shape
    `(K_shard, tp_size * stripe_w_c)` (`[chip0_stripe_c, chip1_stripe_c, ...]`).
    """
    w_i8, w_sc = _unpack_w8a8_weight(weight)
    k_dim, n_dim = w_i8.shape
    if n_dim % tp_size != 0:
        raise ValueError(f"N={n_dim} must be divisible by tp_size={tp_size}")
    n_per_chip = n_dim // tp_size
    widths = _split_scatter_stripe_widths(n_per_chip, num_chunks)

    i8_parts = []
    sc_parts = []
    off = 0
    for w in widths:
        for r in range(tp_size):
            c0 = r * n_per_chip + off
            c1 = c0 + w
            i8_parts.append(w_i8[:, c0:c1])
            sc_parts.append(w_sc[c0:c1])
        off += w
    return W8A8DenseWeight(
        w_i8=jnp.concatenate(i8_parts, axis=1),
        w_sc=jnp.concatenate(sc_parts, axis=0),
    )


def w8a8_row_parallel_overlapped_psum_v3(
    x: jax.Array,
    weight: W8A8DenseWeight | tuple[jax.Array, jax.Array],
    *,
    axis_name: str | None = "tp",
    num_chunks: int = 4,
    scatter_output: bool = False,
    prepacked_scatter: bool = False,
    tp_size: int = V5P_NUM_CHIPS,
    psum_fn: Callable[[jax.Array], jax.Array] | None = None,
    out_dtype: DTypeLike = jnp.bfloat16,
    use_barrier: bool = True,
) -> jax.Array:
    """Chunk-pipelined W8A8 row-parallel matmul + overlapped ICI `psum` / `psum_scatter`.

    Args:
        x: Local shard activations `(..., K_shard)` (`bfloat16` or `float32`).
        weight: `W8A8DenseWeight(w_i8, w_sc)` with `w_i8: (K_shard, N) int8`, `w_sc: (N,) float32`.
        axis_name: Mesh/vmap TP axis name (`"tp"`), or `None` for single-device local execution.
        num_chunks: Number of column pipeline stages (`1`, `2`, `4`, ...). For `N=4608`,
            `num_chunks=2 -> 2304 (18x128)` and `num_chunks=4 -> 1152 (9x128)`.
        scatter_output: If `False` (default), reduces via `lax.psum` -> `(..., N)`.
            If `True`, reduces via `lax.psum_scatter(..., tiled=True)` -> `(..., N // tp_size)`.
        prepacked_scatter: Set `True` when `scatter_output=True` and `weight` was offline-reordered
            with `prepack_w8a8_for_pipelined_scatter(..., tp_size=tp_size, num_chunks=num_chunks)`.
        tp_size: Number of TP ranks (used when `scatter_output=True`).
        psum_fn: Optional custom 1-arg collective reducer (overrides `lax.psum` when `scatter_output=False`).
        out_dtype: Output dtype (`jnp.bfloat16` default, matching `w8a8_dense_linear`).
        use_barrier: Insert 1-stage-lookahead `lax.optimization_barrier` so XLA overlaps ICI
            `all-reduce-start..done` of chunk `c` with MXU compute of chunk `c + 1`.

    Returns:
        `(..., N)` `out_dtype` when `scatter_output=False`, or `(..., N // tp_size)` `out_dtype`
        when `scatter_output=True`. Bit-exact (`max_abs == 0.0`) vs monolithic `w8a8_dense_linear` + `psum`.
    """
    if num_chunks < 1:
        raise ValueError(f"num_chunks must be >= 1, got {num_chunks}")
    w_i8, w_sc = _unpack_w8a8_weight(weight)
    if w_i8.ndim != 2 or w_i8.dtype != jnp.int8:
        raise ValueError(f"Expected 2D int8 weight (K, N), got shape={w_i8.shape}, dtype={w_i8.dtype}")
    k_dim, n_dim = w_i8.shape
    if x.shape[-1] != k_dim:
        raise ValueError(f"Contracting K mismatch: x.shape={x.shape} vs w_i8.shape={w_i8.shape}")
    if w_sc.shape != (n_dim,):
        raise ValueError(f"Expected w_sc shape ({n_dim},), got {w_sc.shape}")

    # Quantize activations ONCE across K_shard (exact parity with monolithic w8a8_dense_linear!)
    x_i8, x_sc = dynamic_quantize_activations_i8(x)

    if scatter_output:
        if n_dim % tp_size != 0:
            raise ValueError(f"N={n_dim} must be divisible by tp_size={tp_size} for scatter_output=True")
        n_per_chip = n_dim // tp_size

        def _reduce_scatter(arr: jax.Array) -> jax.Array:
            if axis_name is None:
                return arr[..., :n_per_chip]
            return lax.psum_scatter(
                arr, axis_name=axis_name, scatter_dimension=arr.ndim - 1, tiled=True
            )

        if num_chunks == 1 or axis_name is None:
            out_loc = _w8a8_chunk_dot(x_i8, x_sc, w_i8, w_sc, out_dtype)
            return _reduce_scatter(out_loc)

        widths = _split_scatter_stripe_widths(n_per_chip, num_chunks)
        col_slices: list[tuple[jax.Array, jax.Array]] = []
        if prepacked_scatter:
            col_off = 0
            for w in widths:
                span = tp_size * w
                col_slices.append((w_i8[:, col_off : col_off + span], w_sc[col_off : col_off + span]))
                col_off += span
        else:
            off = 0
            for w in widths:
                wi_c = jnp.concatenate(
                    [w_i8[:, r * n_per_chip + off : r * n_per_chip + off + w] for r in range(tp_size)],
                    axis=1,
                )
                ws_c = jnp.concatenate(
                    [w_sc[r * n_per_chip + off : r * n_per_chip + off + w] for r in range(tp_size)],
                    axis=0,
                )
                col_slices.append((wi_c, ws_c))
                off += w

        return _run_lookahead_chunk_pipeline(
            x_i8, x_sc, col_slices, _reduce_scatter, out_dtype=out_dtype, use_barrier=use_barrier
        )

    # Standard `psum` mode: contiguous column slices `w_i8[:, c0:c1]` (zero weight copy!)
    if n_dim % num_chunks != 0:
        raise ValueError(f"N={n_dim} must be divisible by num_chunks={num_chunks}")

    if psum_fn is not None:
        reduce_fn = psum_fn
    elif axis_name is not None:
        reduce_fn = lambda arr: lax.psum(arr, axis_name=axis_name)
    else:
        reduce_fn = lambda arr: arr

    if num_chunks == 1 or (axis_name is None and psum_fn is None):
        out_loc = _w8a8_chunk_dot(x_i8, x_sc, w_i8, w_sc, out_dtype)
        return reduce_fn(out_loc)

    n_chunk = n_dim // num_chunks
    col_slices = [
        (w_i8[:, c * n_chunk : (c + 1) * n_chunk], w_sc[c * n_chunk : (c + 1) * n_chunk])
        for c in range(num_chunks)
    ]
    return _run_lookahead_chunk_pipeline(
        x_i8, x_sc, col_slices, reduce_fn, out_dtype=out_dtype, use_barrier=use_barrier
    )


def _run_lookahead_chunk_pipeline(
    x_i8: jax.Array,
    x_sc: jax.Array,
    col_slices: list[tuple[jax.Array, jax.Array]],
    collective_fn: Callable[[jax.Array], jax.Array],
    *,
    out_dtype: DTypeLike,
    use_barrier: bool,
) -> jax.Array:
    """Execute 1-chunk-lookahead overlapped MXU GEMM + ICI collective pipeline.

    DAG structure for `c = 0 .. C-1`:
      - `out_loc_0 = dot_0(x_i8, w_0)`
      - `barrier_0(out_loc_0, x_i8, x_sc)` -> initiates `coll_0 = collective_fn(out_loc_0)` on ICI
        in parallel with `out_loc_1 = dot_1(x_i8, w_1)` on MXU!
      - `barrier_1(coll_0, out_loc_1, x_i8, x_sc)` -> retires `coll_0` and initiates `coll_1` on ICI
        in parallel with `out_loc_2 = dot_2(x_i8, w_2)` on MXU!
    """
    num_chunks = len(col_slices)
    reduced_chunks: list[jax.Array] = []
    prev_coll: jax.Array | None = None

    for c, (wi_c, ws_c) in enumerate(col_slices):
        out_loc_c = _w8a8_chunk_dot(x_i8, x_sc, wi_c, ws_c, out_dtype)
        if not use_barrier:
            reduced_chunks.append(collective_fn(out_loc_c))
            continue

        if c < num_chunks - 1:
            if prev_coll is None:
                out_loc_c, x_i8, x_sc = lax.optimization_barrier((out_loc_c, x_i8, x_sc))
            else:
                prev_coll, out_loc_c, x_i8, x_sc = lax.optimization_barrier(
                    (prev_coll, out_loc_c, x_i8, x_sc)
                )
                reduced_chunks.append(prev_coll)
            prev_coll = collective_fn(out_loc_c)
        else:
            if prev_coll is not None:
                prev_coll, out_loc_c = lax.optimization_barrier((prev_coll, out_loc_c))
                reduced_chunks.append(prev_coll)
            reduced_chunks.append(collective_fn(out_loc_c))

    return jnp.concatenate(reduced_chunks, axis=-1)


# ---------------------------------------------------------------------------
# 2. Reduce-Scatter + 4-Way Sharded Depthwise ShortConv + All-Gather
# ---------------------------------------------------------------------------
def depthwise_short_conv_1d(
    x_in: jax.Array,
    past: jax.Array,
    w_static: jax.Array,
    dyn_taps: jax.Array | None = None,
    *,
    preserve_fp32: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Exact Inkling 2 depthwise `K=4` ShortConv (`1:1` with `live_tpu_v3_runner._short_conv_1d`).

    Every arithmetic operation is 100% channel-independent across `C`, so running this on a
    `TP=4` channel shard `(B, Q, 1152)` produces bit-identical results to running on `(B, Q, 4608)`.

    Args:
        x_in: `(B, Q, C_shard)` `bfloat16` or `float32`.
        past: `(B, 3, C_shard)` `bfloat16` or `float32` (`[t-3, t-2, t-1]`).
        w_static: `(C_shard, 4)` `float32` static conv taps.
        dyn_taps: Optional `(B, Q, H_kv_shard, 4)` dynamic per-head taps (`None` for post-convs).
        preserve_fp32: When `False` (default), matches `live_tpu_v3_runner._short_conv_1d` 1:1
            (`bfloat16` window + `bfloat16` output). When `True`, preserves full `float32` window
            and `float32` output for exact FP32 algebraic verification.

    Returns:
        `(out: (B, Q, C_shard), x_win: (B, 3 + Q, C_shard))`
    """
    if x_in.ndim != 3:
        raise ValueError(f"Expected 3D (B, Q, C) x_in, got shape {x_in.shape}")
    bsz, q_len, chans = x_in.shape
    if past.shape != (bsz, SCONV_KERNEL_SIZE - 1, chans):
        raise ValueError(
            f"Expected past shape ({bsz}, {SCONV_KERNEL_SIZE - 1}, {chans}), got {past.shape}"
        )
    is_8c = (w_static.ndim == 2) and (w_static.shape == (8, chans))
    if (not is_8c) and (w_static.shape != (chans, SCONV_KERNEL_SIZE)):
        raise ValueError(
            f"Expected w_static shape ({chans}, {SCONV_KERNEL_SIZE}) or (8, {chans}), got {w_static.shape}"
        )

    win_dtype = jnp.float32 if preserve_fp32 else jnp.bfloat16
    x_win = jnp.concatenate([past.astype(win_dtype), x_in.astype(win_dtype)], axis=1)
    xf = x_win.astype(jnp.float32)
    ws = w_static.astype(jnp.float32)
    if is_8c:
        w0, w1, w2, w3 = ws[0], ws[1], ws[2], ws[3]
    else:
        w0, w1, w2, w3 = ws[:, 0], ws[:, 1], ws[:, 2], ws[:, 3]
    out = (
        xf[:, 0:q_len, :] * w0[None, None, :]
        + xf[:, 1 : q_len + 1, :] * w1[None, None, :]
        + xf[:, 2 : q_len + 2, :] * w2[None, None, :]
        + xf[:, 3 : q_len + 3, :] * w3[None, None, :]
    )
    if dyn_taps is not None:
        h_kv = dyn_taps.shape[2]
        if chans % h_kv != 0:
            raise ValueError(f"chans={chans} must be divisible by h_kv={h_kv}")
        hd = chans // h_kv
        df = dyn_taps.astype(jnp.float32)
        xf_h = xf.reshape(bsz, (SCONV_KERNEL_SIZE - 1) + q_len, h_kv, hd)
        out_d = (
            xf_h[:, 0:q_len] * df[:, :, :, 0:1]
            + xf_h[:, 1 : q_len + 1] * df[:, :, :, 1:2]
            + xf_h[:, 2 : q_len + 2] * df[:, :, :, 2:3]
            + xf_h[:, 3 : q_len + 3] * df[:, :, :, 3:4]
        ).reshape(bsz, q_len, chans)
        out = out + out_d
        scale = 1.0 / 3.0
    else:
        scale = 1.0 / math.sqrt(5.0)

    res = (x_in.astype(jnp.float32) + out) * scale
    out_final = res.astype(jnp.float32) if preserve_fp32 else res.astype(jnp.bfloat16)
    return out_final, x_win


def psum_scatter_depthwise_conv_allgather_v3(
    x_loc: jax.Array,
    past_conv: jax.Array,
    w_static: jax.Array,
    *,
    dyn_taps: jax.Array | None = None,
    axis_name: str | None = "tp",
    tp_size: int = V5P_NUM_CHIPS,
    gather_output: bool = True,
    gather_conv_win: bool = False,
    preserve_fp32: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Reduce-Scatter + TP-sharded depthwise ShortConv + All-Gather (`D=4608 -> 1152/chip -> 4608`).

    Replaces `o_sum = lax.psum(o_loc, "tp"); o_conv, win = _short_conv_1d(o_sum, past, w, None)`
    for both `attn_post_conv` and `ffn_post_conv` across all 48 layers:
      1. `x_shard = lax.psum_scatter(x_loc, axis_name, scatter_dimension=2, tiled=True)` -> `(B, Q, D // TP)`
      2. `out_shard, win_shard = depthwise_short_conv_1d(x_shard, past_shard, w_shard)` -> **4x less VPU & HBM!**
      3. `out = lax.all_gather(out_shard, axis_name, axis=2, tiled=True)` -> `(B, Q, D)`

    Accepts EITHER pre-sharded `past_conv: (B, 3, D // TP)` & `w_static: (D // TP, 4)` (recommended:
    cuts resident `conv_ap` / `conv_fp` HBM3 by `4.0x`, `540 MiB -> 135 MiB/chip`) OR replicated
    `past_conv: (B, 3, D)` & `w_static: (D, 4)` (auto-sliced per TP rank).
    """
    if x_loc.ndim != 3:
        raise ValueError(f"Expected 3D (B, Q, D) x_loc, got shape {x_loc.shape}")
    bsz, q_len, d_full = x_loc.shape

    if axis_name is None or tp_size == 1:
        return depthwise_short_conv_1d(
            x_loc, past_conv, w_static, dyn_taps, preserve_fp32=preserve_fp32
        )

    if d_full % tp_size != 0:
        raise ValueError(f"Channel dim D={d_full} must be divisible by tp_size={tp_size}")
    d_shard = d_full // tp_size
    rank = lax.axis_index(axis_name)

    # Phase 1: ICI Reduce-Scatter `(B, Q, D) -> (B, Q, D_shard)`
    x_shard = lax.psum_scatter(x_loc, axis_name=axis_name, scatter_dimension=2, tiled=True)

    # Support both pre-sharded (D_shard) and legacy replicated (D) conv states & weights
    if past_conv.shape == (bsz, SCONV_KERNEL_SIZE - 1, d_shard):
        past_shard = past_conv
    elif past_conv.shape == (bsz, SCONV_KERNEL_SIZE - 1, d_full):
        past_shard = lax.dynamic_slice_in_dim(past_conv, rank * d_shard, d_shard, axis=2)
    else:
        raise ValueError(
            f"Expected past_conv shape ({bsz}, 3, {d_shard}) or ({bsz}, 3, {d_full}), got {past_conv.shape}"
        )

    if w_static.shape == (d_shard, SCONV_KERNEL_SIZE) or w_static.shape == (8, d_shard):
        w_shard = w_static
    elif w_static.shape == (d_full, SCONV_KERNEL_SIZE):
        w_shard = lax.dynamic_slice_in_dim(w_static, rank * d_shard, d_shard, axis=0)
    elif w_static.shape == (8, d_full):
        w_shard = lax.dynamic_slice_in_dim(w_static, rank * d_shard, d_shard, axis=1)
    else:
        raise ValueError(
            f"Expected w_static shape ({d_shard}, 4), ({d_full}, 4), (8, {d_shard}), or (8, {d_full}), got {w_static.shape}"
        )

    dyn_shard = None
    if dyn_taps is not None:
        h_total = dyn_taps.shape[2]
        if dyn_taps.shape == (bsz, q_len, h_total, SCONV_KERNEL_SIZE) and d_shard % h_total == 0:
            dyn_shard = dyn_taps
        elif h_total % tp_size == 0:
            h_loc = h_total // tp_size
            dyn_shard = lax.dynamic_slice_in_dim(dyn_taps, rank * h_loc, h_loc, axis=2)
        else:
            raise ValueError(f"Incompatible dyn_taps shape {dyn_taps.shape} for tp_size={tp_size}")

    # Phase 2: 4x smaller depthwise ShortConv on `(B, Q, D_shard)`
    out_shard, win_shard = depthwise_short_conv_1d(
        x_shard, past_shard, w_shard, dyn_shard, preserve_fp32=preserve_fp32
    )

    # Phase 3: ICI All-Gather `(B, Q, D_shard) -> (B, Q, D)` (keep `win_shard` local unless requested)
    out = (
        lax.all_gather(out_shard, axis_name=axis_name, axis=2, tiled=True)
        if gather_output
        else out_shard
    )
    win = (
        lax.all_gather(win_shard, axis_name=axis_name, axis=2, tiled=True)
        if gather_conv_win
        else win_shard
    )
    return out, win


def w8a8_psum_scatter_depthwise_conv_allgather_v3(
    x: jax.Array,
    weight: W8A8DenseWeight | tuple[jax.Array, jax.Array],
    past_conv: jax.Array,
    w_static: jax.Array,
    *,
    axis_name: str | None = "tp",
    tp_size: int = V5P_NUM_CHIPS,
    num_chunks: int = 1,
    prepacked_scatter: bool = False,
    gather_output: bool = True,
    gather_conv_win: bool = False,
    preserve_fp32: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Fused W8A8 row-parallel projection + `psum_scatter` + sharded ShortConv + `all_gather`."""
    if x.ndim != 3:
        raise ValueError(f"Expected 3D (B, Q, K_shard) x, got shape {x.shape}")
    bsz, q_len, _ = x.shape
    w_i8, _ = _unpack_w8a8_weight(weight)
    d_full = w_i8.shape[1]

    if axis_name is None or tp_size == 1:
        o_loc = w8a8_row_parallel_overlapped_psum_v3(
            x,
            weight,
            axis_name=None,
            num_chunks=1,
            out_dtype=jnp.float32 if preserve_fp32 else jnp.bfloat16,
        )
        return depthwise_short_conv_1d(
            o_loc, past_conv, w_static, None, preserve_fp32=preserve_fp32
        )

    d_shard = d_full // tp_size
    rank = lax.axis_index(axis_name)
    x_shard = w8a8_row_parallel_overlapped_psum_v3(
        x,
        weight,
        axis_name=axis_name,
        num_chunks=num_chunks,
        scatter_output=True,
        prepacked_scatter=prepacked_scatter,
        tp_size=tp_size,
        out_dtype=jnp.float32 if preserve_fp32 else jnp.bfloat16,
    )

    past_shard = (
        past_conv
        if past_conv.shape == (bsz, SCONV_KERNEL_SIZE - 1, d_shard)
        else lax.dynamic_slice_in_dim(past_conv, rank * d_shard, d_shard, axis=2)
    )
    w_shard = (
        w_static
        if w_static.shape == (d_shard, SCONV_KERNEL_SIZE)
        else lax.dynamic_slice_in_dim(w_static, rank * d_shard, d_shard, axis=0)
    )
    out_shard, win_shard = depthwise_short_conv_1d(
        x_shard, past_shard, w_shard, None, preserve_fp32=preserve_fp32
    )
    out = (
        lax.all_gather(out_shard, axis_name=axis_name, axis=2, tiled=True)
        if gather_output
        else out_shard
    )
    win = (
        lax.all_gather(win_shard, axis_name=axis_name, axis=2, tiled=True)
        if gather_conv_win
        else win_shard
    )
    return out, win


def shard_post_conv_weights(
    w_static: jax.Array,
    *,
    tp_size: int = V5P_NUM_CHIPS,
) -> jax.Array:
    """Shard replicated `(..., D, 4)` post-conv weights into `(tp_size, ..., D // tp_size, 4)`."""
    if w_static.shape[-1] != SCONV_KERNEL_SIZE:
        raise ValueError(f"Expected trailing tap dim {SCONV_KERNEL_SIZE}, got {w_static.shape}")
    d_full = w_static.shape[-2]
    if d_full % tp_size != 0:
        raise ValueError(f"D={d_full} must be divisible by tp_size={tp_size}")
    d_shard = d_full // tp_size
    lead = w_static.shape[:-2]
    reshaped = w_static.reshape(*lead, tp_size, d_shard, SCONV_KERNEL_SIZE)
    perm = (len(lead), *range(len(lead)), len(lead) + 1, len(lead) + 2)
    return jnp.transpose(reshaped, perm)


def shard_post_conv_state(
    conv_state: jax.Array,
    *,
    tp_size: int = V5P_NUM_CHIPS,
    has_tp_axis: bool = False,
) -> jax.Array:
    """Shard `(..., 3, D)` (or `(tp_size, ..., 3, D)` when `has_tp_axis=True`) -> `(tp_size, ..., 3, D // tp_size)`."""
    d_full = conv_state.shape[-1]
    if d_full % tp_size != 0:
        raise ValueError(f"D={d_full} must be divisible by tp_size={tp_size}")
    d_shard = d_full // tp_size
    if has_tp_axis:
        if conv_state.shape[0] != tp_size:
            raise ValueError(
                f"Expected leading axis tp_size={tp_size} when has_tp_axis=True, got {conv_state.shape}"
            )
        return jnp.stack(
            [conv_state[r, ..., r * d_shard : (r + 1) * d_shard] for r in range(tp_size)],
            axis=0,
        )
    lead = conv_state.shape[:-1]
    reshaped = conv_state.reshape(*lead, tp_size, d_shard)
    perm = (len(lead), *range(len(lead)), len(lead) + 1)
    return jnp.transpose(reshaped, perm)


@dataclass(frozen=True)
class ShortConvShardingReport:
    """Exact HBM3 footprint, bandwidth, and VPU FLOP accounting for 4-way sharded post-ShortConvs."""

    tp_size: int
    num_layers: int
    hidden_size: int
    sharded_channels_per_chip: int
    slot_table_size: int
    batch_size: int
    q_len: int
    replicated_state_mib_per_chip: float
    sharded_state_mib_per_chip: float
    state_reduction_ratio: float
    replicated_step_hbm_bytes_per_chip: int
    sharded_step_hbm_bytes_per_chip: int
    replicated_step_vpu_flops_per_chip: int
    sharded_step_vpu_flops_per_chip: int
    vpu_reduction_ratio: float

    def summary(self) -> str:
        return (
            f"ShortConv TP={self.tp_size} sharding ({self.num_layers} layers x 2 post-convs, "
            f"D={self.hidden_size} -> {self.sharded_channels_per_chip}/chip, slots={self.slot_table_size}, "
            f"B={self.batch_size}, Q={self.q_len}): "
            f"resident HBM3/chip {self.replicated_state_mib_per_chip:.2f} -> "
            f"{self.sharded_state_mib_per_chip:.2f} MiB ({self.state_reduction_ratio:.1f}x), "
            f"step HBM I/O {self.replicated_step_hbm_bytes_per_chip / 1e6:.2f} -> "
            f"{self.sharded_step_hbm_bytes_per_chip / 1e6:.2f} MB/chip, "
            f"step VPU FLOPs {self.replicated_step_vpu_flops_per_chip / 1e6:.2f} -> "
            f"{self.sharded_step_vpu_flops_per_chip / 1e6:.2f} MFLOPs/chip ({self.vpu_reduction_ratio:.1f}x)"
        )


def short_conv_sharding_report(
    *,
    slot_table_size: int = 213,
    batch_size: int = 24,
    q_len: int = 8,
    hidden_size: int = HIDDEN_SIZE,
    num_layers: int = NUM_LAYERS,
    tp_size: int = V5P_NUM_CHIPS,
    lag: int = SCONV_KERNEL_SIZE - 1,
) -> ShortConvShardingReport:
    """Compute exact resident HBM3 & per-step VPU/HBM savings from sharding `conv_ap` + `conv_fp`."""
    if hidden_size % tp_size != 0:
        raise ValueError(f"hidden_size={hidden_size} must be divisible by tp_size={tp_size}")
    d_shard = hidden_size // tp_size
    num_post_convs = 2 * num_layers  # attn_post_conv + ffn_post_conv per layer (96 total)
    mib = float(1024 * 1024)

    rep_state_bytes = num_post_convs * slot_table_size * lag * hidden_size * 2
    shd_state_bytes = num_post_convs * slot_table_size * lag * d_shard * 2

    # Per-step active HBM bytes per chip: read past (B, 3, C) + x_in (B, Q, C) + w (C, 4) f32,
    # write out (B, Q, C) + new window ((3 + Q) if Q > 1 else 3)
    win_write = (lag + q_len) if q_len > 1 else lag
    rep_step_bytes = num_post_convs * (
        batch_size * (lag + 2 * q_len + win_write) * hidden_size * 2 + hidden_size * 4 * 4
    )
    shd_step_bytes = num_post_convs * (
        batch_size * (lag + 2 * q_len + win_write) * d_shard * 2 + d_shard * 4 * 4
    )

    # Exact FP32 VPU FLOPs per (b, q, c) in static ShortConv: 4 muls + 3 adds + 1 res add + 1 scale mul = 9 FLOPs
    rep_flops = num_post_convs * batch_size * q_len * hidden_size * 9
    shd_flops = num_post_convs * batch_size * q_len * d_shard * 9

    return ShortConvShardingReport(
        tp_size=tp_size,
        num_layers=num_layers,
        hidden_size=hidden_size,
        sharded_channels_per_chip=d_shard,
        slot_table_size=slot_table_size,
        batch_size=batch_size,
        q_len=q_len,
        replicated_state_mib_per_chip=rep_state_bytes / mib,
        sharded_state_mib_per_chip=shd_state_bytes / mib,
        state_reduction_ratio=rep_state_bytes / float(shd_state_bytes),
        replicated_step_hbm_bytes_per_chip=rep_step_bytes,
        sharded_step_hbm_bytes_per_chip=shd_step_bytes,
        replicated_step_vpu_flops_per_chip=rep_flops,
        sharded_step_vpu_flops_per_chip=shd_flops,
        vpu_reduction_ratio=rep_flops / float(shd_flops),
    )


# ---------------------------------------------------------------------------
# 3. Pallas Async ICI Ring All-Gather + W8A8 Matmul (`pallas_ag_w8a8_matmul_v3`)
# ---------------------------------------------------------------------------
def _ag_w8a8_local_barrier(
    left_neighbor: jax.Array,
    right_neighbor: jax.Array,
    *,
    axis_name: str,
    double_barrier: bool = True,
) -> None:
    """Neighbor barrier with scoped `double_barrier` so back-to-back calls share `collective_id` safely."""
    barrier_sem = pltpu.get_barrier_semaphore()
    for nb in (left_neighbor, right_neighbor):
        pl.semaphore_signal(
            barrier_sem,
            inc=1,
            device_id={axis_name: nb},
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier_sem, 2)
    if double_barrier:

        @functools.partial(pl.run_scoped, second_barrier=pltpu.SemaphoreType.REGULAR)
        def _(second_barrier):
            for nb in (left_neighbor, right_neighbor):
                pl.semaphore_signal(
                    second_barrier,
                    inc=1,
                    device_id={axis_name: nb},
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(second_barrier, 2)


def _pallas_ag_w8a8_ring_kernel(
    # Inputs in HBM
    x_i8_hbm_ref,     # (m_pad, k_pad) int8
    x_sc_hbm_ref,     # (m_pad, 128) float32
    w_i8_hbm_ref,     # (k_pad, n_pad) int8
    w_sc_hbm_ref,     # (8, n_pad) float32
    # Outputs & HBM ring buffers
    o_hbm_ref,        # (tp_size, m_pad, n_pad) bfloat16 (or float32)
    x_ring_hbm_ref,   # (tp_size - 1, m_pad, k_pad) int8
    sc_ring_hbm_ref,  # (tp_size - 1, m_pad, 128) float32
    # Local & remote DMA semaphores
    sem_slot0,        # [] DMA
    sem_slot1,        # [] DMA
    sem_aux,          # [] DMA
    send_sems,        # (2, tp_size - 1) DMA
    recv_sems,        # (2, tp_size - 1) DMA
    sc_send_sems,     # (2, tp_size - 1) DMA
    sc_recv_sems,     # (2, tp_size - 1) DMA
    # VMEM double-buffered scratches
    x_vmem_ref,       # (2, m_pad, bk) int8
    sc_vmem_ref,      # (m_pad, 128) float32
    w_vmem_ref,       # (2, bk, bn) int8
    wsc_vmem_ref,     # (8, bn) float32
    acc_vmem_ref,     # (m_pad, bn) float32
    o_vmem_ref,       # (m_pad, bn) out_dtype
    *,
    axis_name: str,
    tp_size: int,
    bn: int,
    bk: int,
):
    """Bidirectional async ICI ring all-gather + double-buffered W8A8 `INT8xINT8 -> INT32` MXU kernel."""
    ring_step = pl.program_id(0)
    bn_i = pl.program_id(1)
    bk_i = pl.program_id(2)
    grid_n = pl.num_programs(1)
    grid_k = pl.num_programs(2)

    m_pad = x_i8_hbm_ref.shape[0]
    m_half = m_pad // 2

    my_id = lax.axis_index(axis_name)
    left = lax.rem(my_id + tp_size - 1, jnp.int32(tp_size))
    right = lax.rem(my_id + 1, jnp.int32(tp_size))

    def _remote_ring_step0(wait: bool):
        ops = (
            pltpu.make_async_remote_copy(
                src_ref=x_i8_hbm_ref.at[0:m_half],
                dst_ref=x_ring_hbm_ref.at[0, 0:m_half],
                send_sem=send_sems.at[0, 0],
                recv_sem=recv_sems.at[0, 0],
                device_id={axis_name: left},
                device_id_type=pl.DeviceIdType.MESH,
            ),
            pltpu.make_async_remote_copy(
                src_ref=x_i8_hbm_ref.at[m_half:m_pad],
                dst_ref=x_ring_hbm_ref.at[0, m_half:m_pad],
                send_sem=send_sems.at[1, 0],
                recv_sem=recv_sems.at[1, 0],
                device_id={axis_name: right},
                device_id_type=pl.DeviceIdType.MESH,
            ),
            pltpu.make_async_remote_copy(
                src_ref=x_sc_hbm_ref.at[0:m_half],
                dst_ref=sc_ring_hbm_ref.at[0, 0:m_half],
                send_sem=sc_send_sems.at[0, 0],
                recv_sem=sc_recv_sems.at[0, 0],
                device_id={axis_name: left},
                device_id_type=pl.DeviceIdType.MESH,
            ),
            pltpu.make_async_remote_copy(
                src_ref=x_sc_hbm_ref.at[m_half:m_pad],
                dst_ref=sc_ring_hbm_ref.at[0, m_half:m_pad],
                send_sem=sc_send_sems.at[1, 0],
                recv_sem=sc_recv_sems.at[1, 0],
                device_id={axis_name: right},
                device_id_type=pl.DeviceIdType.MESH,
            ),
        )
        for op in ops:
            if wait:
                op.wait()
            else:
                op.start()

    def _remote_ring_subseq(wait: bool):
        prev = ring_step - 1
        ops = (
            pltpu.make_async_remote_copy(
                src_ref=x_ring_hbm_ref.at[prev, 0:m_half],
                dst_ref=x_ring_hbm_ref.at[ring_step, 0:m_half],
                send_sem=send_sems.at[0, ring_step],
                recv_sem=recv_sems.at[0, ring_step],
                device_id={axis_name: left},
                device_id_type=pl.DeviceIdType.MESH,
            ),
            pltpu.make_async_remote_copy(
                src_ref=x_ring_hbm_ref.at[prev, m_half:m_pad],
                dst_ref=x_ring_hbm_ref.at[ring_step, m_half:m_pad],
                send_sem=send_sems.at[1, ring_step],
                recv_sem=recv_sems.at[1, ring_step],
                device_id={axis_name: right},
                device_id_type=pl.DeviceIdType.MESH,
            ),
            pltpu.make_async_remote_copy(
                src_ref=sc_ring_hbm_ref.at[prev, 0:m_half],
                dst_ref=sc_ring_hbm_ref.at[ring_step, 0:m_half],
                send_sem=sc_send_sems.at[0, ring_step],
                recv_sem=sc_recv_sems.at[0, ring_step],
                device_id={axis_name: left},
                device_id_type=pl.DeviceIdType.MESH,
            ),
            pltpu.make_async_remote_copy(
                src_ref=sc_ring_hbm_ref.at[prev, m_half:m_pad],
                dst_ref=sc_ring_hbm_ref.at[ring_step, m_half:m_pad],
                send_sem=sc_send_sems.at[1, ring_step],
                recv_sem=sc_recv_sems.at[1, ring_step],
                device_id={axis_name: right},
                device_id_type=pl.DeviceIdType.MESH,
            ),
        )
        for op in ops:
            if wait:
                op.wait()
            else:
                op.start()

    def _local_xw_dma(k_idx, slot: int, wait: bool):
        sem = sem_slot0 if slot == 0 else sem_slot1
        k_sl = pl.ds(k_idx * bk, bk)
        n_sl = pl.ds(bn_i * bn, bn)

        @pl.when(ring_step == 0)
        def _copy_local_x0():
            opx = pltpu.make_async_copy(
                src_ref=x_i8_hbm_ref.at[:, k_sl],
                dst_ref=x_vmem_ref.at[slot],
                sem=sem,
            )
            if wait:
                opx.wait()
            else:
                opx.start()

        @pl.when(ring_step > 0)
        def _copy_ring_x():
            opx = pltpu.make_async_copy(
                src_ref=x_ring_hbm_ref.at[ring_step - 1, :, k_sl],
                dst_ref=x_vmem_ref.at[slot],
                sem=sem,
            )
            if wait:
                opx.wait()
            else:
                opx.start()

        opw = pltpu.make_async_copy(
            src_ref=w_i8_hbm_ref.at[k_sl, n_sl],
            dst_ref=w_vmem_ref.at[slot],
            sem=sem,
        )
        if wait:
            opw.wait()
        else:
            opw.start()

    # 1. Neighbor double-barrier + kick off async bidirectional ICI ring DMA at start of `ring_step`
    @pl.when(jnp.logical_and(ring_step == 0, jnp.logical_and(bn_i == 0, bk_i == 0)))
    def _entry_barrier_and_ring0():
        _ag_w8a8_local_barrier(left, right, axis_name=axis_name, double_barrier=True)
        if tp_size > 1:
            _remote_ring_step0(wait=False)

    @pl.when(
        jnp.logical_and(
            jnp.logical_and(ring_step > 0, ring_step < tp_size - 1),
            jnp.logical_and(bn_i == 0, bk_i == 0),
        )
    )
    def _start_ring_subseq():
        _remote_ring_subseq(wait=False)

    # 2. Load per-token activation scales once per `ring_step`
    @pl.when(jnp.logical_and(bn_i == 0, bk_i == 0))
    def _load_x_scales():
        @pl.when(ring_step == 0)
        def _sc0():
            op = pltpu.make_async_copy(x_sc_hbm_ref, sc_vmem_ref, sem_aux)
            op.start()
            op.wait()

        @pl.when(ring_step > 0)
        def _scn():
            op = pltpu.make_async_copy(sc_ring_hbm_ref.at[ring_step - 1], sc_vmem_ref, sem_aux)
            op.start()
            op.wait()

    # 3. Double-buffered K-tile HBM->VMEM pipeline + per-column weight scale load
    n_sl = pl.ds(bn_i * bn, bn)

    @pl.when(bk_i == 0)
    def _prime_k_pipeline():
        op_ws = pltpu.make_async_copy(w_sc_hbm_ref.at[:, n_sl], wsc_vmem_ref, sem_aux)
        op_ws.start()
        _local_xw_dma(0, 0, wait=False)
        if grid_k > 1:
            _local_xw_dma(1, 1, wait=False)
        op_ws.wait()

    cur_slot = lax.rem(bk_i, 2)

    @pl.when(cur_slot == 0)
    def _prep_slot0():
        @pl.when(jnp.logical_and(bk_i > 0, bk_i + 1 < grid_k))
        def _prefetch_slot1():
            _local_xw_dma(bk_i + 1, 1, wait=False)

        _local_xw_dma(bk_i, 0, wait=True)

    @pl.when(cur_slot == 1)
    def _prep_slot1():
        @pl.when(bk_i + 1 < grid_k)
        def _prefetch_slot0():
            _local_xw_dma(bk_i + 1, 0, wait=False)

        _local_xw_dma(bk_i, 1, wait=True)

    # 4. TPU v5p 918-TOPS INT8xINT8 -> INT32 MXU dot (overlapped with ICI ring + next K-tile DMA!)
    dot_i32 = lax.dot_general(
        x_vmem_ref.at[cur_slot][...],
        w_vmem_ref.at[cur_slot][...],
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    ).astype(jnp.float32)

    @pl.when(bk_i == 0)
    def _init_acc():
        acc_vmem_ref[...] = dot_i32

    @pl.when(bk_i > 0)
    def _accum_acc():
        acc_vmem_ref[...] = acc_vmem_ref[...] + dot_i32

    # 5. Epilogue on final K-tile: exact FP32 dequantize + scatter top/bottom halves to source-chip slots
    @pl.when(bk_i == grid_k - 1)
    def _write_output_tile():
        s_top = lax.rem(my_id + ring_step, jnp.int32(tp_size))
        s_bot = lax.rem(my_id + tp_size - ring_step, jnp.int32(tp_size))
        x_sc_tile = jnp.tile(sc_vmem_ref[...], (1, bn // 128))
        w_sc_tile = jnp.tile(wsc_vmem_ref[...], (m_pad // 8, 1))
        scaled = acc_vmem_ref[...] * (x_sc_tile * w_sc_tile)
        o_vmem_ref[...] = (
            scaled if o_vmem_ref.dtype == jnp.float32 else scaled.astype(o_vmem_ref.dtype)
        )
        op_top = pltpu.make_async_copy(
            src_ref=o_vmem_ref.at[0:m_half],
            dst_ref=o_hbm_ref.at[s_top, 0:m_half, n_sl],
            sem=sem_aux,
        )
        op_top.start()
        op_top.wait()
        op_bot = pltpu.make_async_copy(
            src_ref=o_vmem_ref.at[m_half:m_pad],
            dst_ref=o_hbm_ref.at[s_bot, m_half:m_pad, n_sl],
            sem=sem_aux,
        )
        op_bot.start()
        op_bot.wait()

    # 6. Wait for in-flight ICI ring remote copies at the end of all MXU tiles in `ring_step`
    @pl.when(
        jnp.logical_and(
            ring_step == 0,
            jnp.logical_and(bn_i == grid_n - 1, bk_i == grid_k - 1),
        )
    )
    def _wait_ring0():
        if tp_size > 1:
            _remote_ring_step0(wait=True)

    @pl.when(
        jnp.logical_and(
            jnp.logical_and(ring_step > 0, ring_step < tp_size - 1),
            jnp.logical_and(bn_i == grid_n - 1, bk_i == grid_k - 1),
        )
    )
    def _wait_ring_subseq():
        _remote_ring_subseq(wait=True)


def _estimate_ag_w8a8_vmem_bytes(
    m_pad: int,
    bn: int,
    bk: int,
    out_dtype: DTypeLike,
) -> int:
    out_b = jnp.dtype(out_dtype).itemsize
    return (
        2 * m_pad * bk                       # x_vmem_ref (int8)
        + m_pad * 128 * 4                    # sc_vmem_ref (float32)
        + 2 * bk * bn                        # w_vmem_ref (int8)
        + 8 * bn * 4                         # wsc_vmem_ref (float32)
        + m_pad * bn * 4                     # acc_vmem_ref (float32)
        + m_pad * bn * out_b                 # o_vmem_ref
    )


def choose_ag_w8a8_block_sizes(
    m_pad: int,
    k_pad: int,
    n_pad: int,
    *,
    out_dtype: DTypeLike = jnp.bfloat16,
    max_vmem_bytes: int = _AG_W8A8_MAX_VMEM_BYTES,
) -> tuple[int, int]:
    """Select TPU `v5p` `(bn, bk)` multiples of 128 dividing `(n_pad, k_pad)` within VMEM budget."""
    tuned = _TUNED_AG_W8A8_TILES_V5P.get((k_pad, n_pad))
    if tuned is not None:
        bn_t, bk_t = tuned
        if _estimate_ag_w8a8_vmem_bytes(m_pad, bn_t, bk_t, out_dtype) <= max_vmem_bytes:
            return bn_t, bk_t

    bn_candidates = [
        c
        for c in (2048, 1536, 1280, 1152, 1024, 896, 768, 640, 512, 384, 256, 128)
        if c <= n_pad and n_pad % c == 0
    ]
    if not bn_candidates:
        bn_candidates = [128]
    bk_candidates = [
        c
        for c in (1024, 768, 512, 384, 256, 128)
        if c <= k_pad and k_pad % c == 0
    ]
    if not bk_candidates:
        bk_candidates = [128]

    for bn in bn_candidates:
        for bk in bk_candidates:
            if _estimate_ag_w8a8_vmem_bytes(m_pad, bn, bk, out_dtype) <= max_vmem_bytes:
                return bn, bk
    return 128, 128


def ag_w8a8_matmul_ref(
    x_shard: jax.Array,
    weight: W8A8DenseWeight | tuple[jax.Array, jax.Array],
    *,
    axis_name: str | None = "tp",
    out_dtype: DTypeLike = jnp.bfloat16,
) -> jax.Array:
    """Pure-JAX INT8-wire reference & fallback for All-Gather + W8A8 Matmul.

    Quantizes `x_shard` locally **before** `lax.all_gather` (`4x` less quantization work & `2x`
    smaller INT8 ICI payload vs BF16 AG), while remaining 100% bit-identical (`max_abs == 0.0`)
    to `w8a8_dense_linear(lax.all_gather(x_shard, axis_name, axis=0, tiled=True), weight)`.
    """
    w_i8, w_sc = _unpack_w8a8_weight(weight)
    if x_shard.ndim < 2:
        raise ValueError(f"Expected >=2D x_shard (..., K), got shape {x_shard.shape}")
    k_dim, n_loc = w_i8.shape
    if x_shard.shape[-1] != k_dim:
        raise ValueError(
            f"Contracting K mismatch: x_shard.shape={x_shard.shape} vs w_i8.shape={w_i8.shape}"
        )

    lead = x_shard.shape[:-1]
    m_loc = math.prod(lead)
    x_2d = x_shard.reshape(m_loc, k_dim)
    x_i8_loc, x_sc_loc = dynamic_quantize_activations_i8(x_2d)

    if axis_name is not None:
        x_i8_all = lax.all_gather(x_i8_loc, axis_name=axis_name, axis=0, tiled=True)
        x_sc_all = lax.all_gather(x_sc_loc, axis_name=axis_name, axis=0, tiled=True)
        tp_eff = x_i8_all.shape[0] // m_loc if m_loc > 0 else 1
    else:
        x_i8_all = x_i8_loc
        x_sc_all = x_sc_loc
        tp_eff = 1

    out_2d = _w8a8_chunk_dot(x_i8_all, x_sc_all, w_i8, w_sc, out_dtype)
    out_lead = (tp_eff * lead[0], *lead[1:], n_loc)
    return out_2d.reshape(out_lead)


def pallas_ag_w8a8_matmul_v3(
    x_shard: jax.Array,
    weight: W8A8DenseWeight | tuple[jax.Array, jax.Array],
    *,
    axis_name: str | None = "tp",
    tp_size: int = V5P_NUM_CHIPS,
    collective_id: int = 0,
    bn: int | None = None,
    bk: int | None = None,
    min_m_for_pallas: int = 32,
    out_dtype: DTypeLike = jnp.bfloat16,
    use_pallas: bool | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """Pallas Async Bidirectional ICI Ring All-Gather + W8A8 Matmul (`M >= 32`), pure-JAX fallback otherwise.

    Args:
        x_shard: TP-sharded activations `(M_per_chip, K)` (or `(B_per_chip, Q, K)`), where global
            token count is `M = tp_size * M_per_chip`.
        weight: Per-chip column-parallel `W8A8DenseWeight(w_i8, w_sc)` (`(K, N_per_chip)`).
        axis_name: Mesh/vmap collective axis (`"tp"`), or `None` for single-device execution.
        tp_size: Number of TP devices along `axis_name` (`4` on `v5p-8`).
        collective_id: TPU barrier semaphore ID (`0..31`, safe across repeated calls via double-barrier).
        bn: Optional explicit N-tile size (multiple of 128).
        bk: Optional explicit K-tile size (multiple of 128).
        min_m_for_pallas: Minimum global `M = tp_size * M_per_chip` to dispatch the Pallas ring
            kernel (`32` default; smaller `M` uses `ag_w8a8_matmul_ref`).
        out_dtype: Output dtype (`jnp.bfloat16` default, or `jnp.float32`).
        use_pallas: `None` (auto: TPU backend / TPU AOT mesh / active TPU interpret mode when
            `M >= min_m_for_pallas` and `tp_size >= 2`), `True` (force Pallas when `M >= min_m_for_pallas`),
            or `False` (force pure-JAX fallback).
        interpret: Optional `bool` or `pltpu.InterpretParams` for multi-device CPU `shard_map`
            verification (e.g. `pltpu.InterpretParams(detect_races=True)`).

    Returns:
        `(M, N_per_chip)` (or `(tp_size * B_per_chip, Q, N_per_chip)`) in `out_dtype`, bit-exact
        (`max_abs == 0.0`) with `lax.all_gather` + `w8a8_dense_linear`.
    """
    w_i8, w_sc = _unpack_w8a8_weight(weight)
    if x_shard.ndim < 2:
        raise ValueError(f"Expected >=2D x_shard (..., K), got shape {x_shard.shape}")
    if w_i8.ndim != 2 or w_i8.dtype != jnp.int8:
        raise ValueError(f"Expected 2D int8 w_i8, got shape={w_i8.shape}, dtype={w_i8.dtype}")
    k_dim, n_loc = w_i8.shape
    if x_shard.shape[-1] != k_dim:
        raise ValueError(
            f"Contracting K mismatch: x_shard.shape={x_shard.shape} vs w_i8.shape={w_i8.shape}"
        )
    if w_sc.shape != (n_loc,):
        raise ValueError(f"Expected w_sc shape ({n_loc},), got {w_sc.shape}")

    lead = x_shard.shape[:-1]
    m_loc = math.prod(lead)
    eff_tp = tp_size if axis_name is not None else 1
    m_global = eff_tp * m_loc

    interpret_active = _is_tpu_interpret_active(interpret)
    if use_pallas is None:
        run_pallas = (
            axis_name is not None
            and eff_tp >= 2
            and m_global >= min_m_for_pallas
            and (_is_tpu_backend() or _has_abstract_tpu_mesh() or interpret_active)
        )
    else:
        run_pallas = (
            bool(use_pallas)
            and axis_name is not None
            and eff_tp >= 2
            and m_global >= min_m_for_pallas
        )

    if not run_pallas:
        return ag_w8a8_matmul_ref(
            x_shard, W8A8DenseWeight(w_i8, w_sc), axis_name=axis_name, out_dtype=out_dtype
        )

    assert axis_name is not None
    x_2d = x_shard.reshape(m_loc, k_dim)
    x_i8_loc, x_sc_loc = dynamic_quantize_activations_i8(x_2d)

    # Pad m_loc to multiple of 64 so `m_half = m_pad // 2` aligns to TPU v5p `int8` 32-sublane tiles
    m_pad = ((m_loc + 63) // 64) * 64
    k_pad = ((k_dim + 127) // 128) * 128
    n_pad = ((n_loc + 127) // 128) * 128

    xi_pad = (
        jnp.pad(x_i8_loc, ((0, m_pad - m_loc), (0, k_pad - k_dim)))
        if (m_pad > m_loc or k_pad > k_dim)
        else x_i8_loc
    )
    xs_pad = jnp.pad(x_sc_loc, ((0, m_pad - m_loc),)) if m_pad > m_loc else x_sc_loc
    wi_pad = (
        jnp.pad(w_i8, ((0, k_pad - k_dim), (0, n_pad - n_loc)))
        if (k_pad > k_dim or n_pad > n_loc)
        else w_i8
    )
    ws_pad = (
        jnp.pad(w_sc.astype(jnp.float32), ((0, n_pad - n_loc),))
        if n_pad > n_loc
        else w_sc.astype(jnp.float32)
    )

    # 2D tile-aligned scale buffers: zero VMEM reshape/lane-broadcast instructions
    xs_2d = jnp.broadcast_to(xs_pad[:, None], (m_pad, 128))
    ws_2d = jnp.broadcast_to(ws_pad[None, :], (8, n_pad))

    auto_bn, auto_bk = choose_ag_w8a8_block_sizes(m_pad, k_pad, n_pad, out_dtype=out_dtype)
    bn_val = bn if bn is not None else auto_bn
    bk_val = bk if bk is not None else auto_bk
    if bn_val <= 0 or bn_val % 128 != 0 or n_pad % bn_val != 0:
        raise ValueError(f"bn={bn_val} must be a multiple of 128 dividing n_pad={n_pad}")
    if bk_val <= 0 or bk_val % 128 != 0 or k_pad % bk_val != 0:
        raise ValueError(f"bk={bk_val} must be a multiple of 128 dividing k_pad={k_pad}")

    grid_n = n_pad // bn_val
    grid_k = k_pad // bk_val
    est_vmem = _estimate_ag_w8a8_vmem_bytes(m_pad, bn_val, bk_val, out_dtype)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        in_specs=[pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)] * 4,
        out_specs=[pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)] * 3,
        scratch_shapes=(
            pltpu.SemaphoreType.DMA,                     # sem_slot0
            pltpu.SemaphoreType.DMA,                     # sem_slot1
            pltpu.SemaphoreType.DMA,                     # sem_aux
            pltpu.SemaphoreType.DMA((2, eff_tp - 1)),    # send_sems (left, right)
            pltpu.SemaphoreType.DMA((2, eff_tp - 1)),    # recv_sems (left, right)
            pltpu.SemaphoreType.DMA((2, eff_tp - 1)),    # sc_send_sems (left, right)
            pltpu.SemaphoreType.DMA((2, eff_tp - 1)),    # sc_recv_sems (left, right)
            pltpu.VMEM((2, m_pad, bk_val), jnp.int8),    # x_vmem_ref
            pltpu.VMEM((m_pad, 128), jnp.float32),       # sc_vmem_ref
            pltpu.VMEM((2, bk_val, bn_val), jnp.int8),   # w_vmem_ref
            pltpu.VMEM((8, bn_val), jnp.float32),        # wsc_vmem_ref
            pltpu.VMEM((m_pad, bn_val), jnp.float32),    # acc_vmem_ref
            pltpu.VMEM((m_pad, bn_val), out_dtype),      # o_vmem_ref
        ),
        grid=(eff_tp, grid_n, grid_k),
    )

    flops = 2 * eff_tp * m_loc * k_dim * n_loc
    bytes_accessed = (
        eff_tp * m_loc * k_dim
        + k_dim * n_loc
        + eff_tp * m_loc * n_loc * jnp.dtype(out_dtype).itemsize
    )
    cost_estimate = pl.CostEstimate(
        flops=flops, bytes_accessed=bytes_accessed, transcendentals=0
    )

    if isinstance(interpret, pltpu.InterpretParams):
        interp_arg: bool | pltpu.InterpretParams = interpret
    elif interpret:
        interp_arg = pltpu.InterpretParams(detect_races=True)
    else:
        interp_arg = False

    o_pad = pl.pallas_call(
        functools.partial(
            _pallas_ag_w8a8_ring_kernel,
            axis_name=axis_name,
            tp_size=eff_tp,
            bn=bn_val,
            bk=bk_val,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((eff_tp, m_pad, n_pad), out_dtype),
            jax.ShapeDtypeStruct((eff_tp - 1, m_pad, k_pad), jnp.int8),
            jax.ShapeDtypeStruct((eff_tp - 1, m_pad, 128), jnp.float32),
        ],
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=est_vmem + 4 * 1024 * 1024,
        ),
        cost_estimate=cost_estimate,
        interpret=interp_arg,
        name=f"inkling2_v5p_ag_w8a8_bn_{bn_val}_bk_{bk_val}",
    )(xi_pad, xs_2d, wi_pad, ws_2d)[0]

    o_valid = o_pad[:, :m_loc, :n_loc]
    return o_valid.reshape(eff_tp * lead[0], *lead[1:], n_loc)


def pallas_ag_w8a8_matmul_sharded(
    x: jax.Array,
    w_i8: jax.Array,
    w_sc: jax.Array,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    *,
    axis_name: str = "tp",
    collective_id: int = 0,
    bn: int | None = None,
    bk: int | None = None,
    min_m_for_pallas: int = 32,
    out_dtype: DTypeLike = jnp.bfloat16,
    use_pallas: bool | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """Mesh-level `jax.shard_map` wrapper matching `vllm_torchtpu.all_gather_matmul` sharding `(P(tp, None), P(None, tp)) -> P(None, tp)`."""
    tp_size = int(mesh.shape[axis_name])

    def _per_shard(xs: jax.Array, wi: jax.Array, ws: jax.Array) -> jax.Array:
        return pallas_ag_w8a8_matmul_v3(
            xs,
            W8A8DenseWeight(wi, ws),
            axis_name=axis_name,
            tp_size=tp_size,
            collective_id=collective_id,
            bn=bn,
            bk=bk,
            min_m_for_pallas=min_m_for_pallas,
            out_dtype=out_dtype,
            use_pallas=use_pallas,
            interpret=interpret,
        )

    x_spec = P(axis_name, *([None] * (x.ndim - 1)))
    out_spec = P(*([None] * (x.ndim - 1)), axis_name)
    return jax.shard_map(
        _per_shard,
        mesh=mesh,
        in_specs=(x_spec, P(None, axis_name), P(axis_name)),
        out_specs=out_spec,
        check_vma=False,
    )(x, w_i8, w_sc)


__all__ = [
    "ShortConvShardingReport",
    "ag_w8a8_matmul_ref",
    "choose_ag_w8a8_block_sizes",
    "depthwise_short_conv_1d",
    "pallas_ag_w8a8_matmul_sharded",
    "pallas_ag_w8a8_matmul_v3",
    "prepack_w8a8_for_pipelined_scatter",
    "psum_scatter_depthwise_conv_allgather_v3",
    "shard_post_conv_state",
    "shard_post_conv_weights",
    "short_conv_sharding_report",
    "w8a8_psum_scatter_depthwise_conv_allgather_v3",
    "w8a8_row_parallel_overlapped_psum_v3",
]
