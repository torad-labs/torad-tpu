"""Wave 2A: Sort-Free Fused Router Top-K & O(update) In-Place Pallas KV/ShortConv Updaters (v3).

Eliminates two major launch & HBM-bandwidth bottlenecks in `live_tpu_v3_runner.py` on 4-chip
Cloud TPU `v5p-8` (`TP=4 / EP=4`):

  1. `router_sigmoid_topk_v3`:
       - Replaces the 48-layer `jax.lax.top_k(r_sel, 8)` over `E = 384` experts (which XLA lowers
         to a 45-stage bitonic `stablehlo.sort` + `take_along_axis` VPU gather on every layer)
         with a single VMEM-fused Pallas TPU kernel:
           * `probs = sigmoid(r_logits_f32)`
           * `sel = probs + router_b_f32`
           * `k = 8` sort-free max-and-mask passes (`O(k * E)`, breaking ties to the lowest expert
             ID identically to `jax.lax.top_k` / `router_topk.py`)
           * Simultaneous `take_along_axis`-free extraction of unbiased `probs` at each chosen expert
           * In-VMEM normalization `(topk_w / maximum(sum(topk_w), 1e-12)) * route_scale`
           * `valid_tok` masking (`topk_ids = -1`, `topk_w = 0.0`, NaN-safe on padded/invalid rows)

  2. O(update) Aliased In-Place Pallas Pool Updaters (`input_output_aliases` + `@pl.when` DMA):
       - `pallas_scatter_slots_v3`: general pure-JAX/Pallas slot updater along `slot_axis=0` or `1`
         using `pltpu.make_async_copy` inside `@pl.when(is_valid)` so invalid/padded entries issue
         ZERO HBM reads/writes and never clobber existing pool state or sibling updates.
       - `pad_shortconv_state_v3` / `unpad_shortconv_state_v3` / `update_shortconv_slots_v3`:
         aligns `(48, max_slots, 3, C)` ShortConv lag state to `(48, max_slots, 4, C)` (or `8`) so
         XLA chooses standard descending tile layout with zero pool-sized layout copy (`~130 KB`
         temp vs multi-MB/GB pool), supporting both direct `(L, B, 3, C)` updates and DSpark
         speculative verify-8 windows `(L, B, 3 + Q, C)` indexed by per-batch `n_accepts`.
       - `update_swa_ring_v3`: updates `(swa_k_ring, swa_v_ring, swa_k_sc, swa_v_sc)` in ONE single
         aliased `pl.pallas_call` (plus optional `swa_ring_pos`) with `@pl.when(is_valid)` sub-ring
         tile DMAs so rejected speculative tail tokens never clobber `[pos-1024 .. pos-1017]`.
       - `update_global_kv_pages_v3`: updates `(k_pages, v_pages, k_scales, v_scales)` (`int8` or
         `int4`, 4D or 5D stacked) in ONE single aliased `pl.pallas_call` (`~163 KB` temp vs
         multi-GiB global KV pool), accepting either pre-quantized tokens+scales or float `k_new`/`v_new`.
"""

from __future__ import annotations

import functools
from typing import Literal, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.kernels.quantization.kv_tokens import quantize_kv_tokens
from torad_tpu.kernels.defaults import NUM_EXPERTS_PER_TOK

# Clamp floor strictly above float32 min (-3.4028235e38) so masked-out columns
# never tie with clamped NaN/-inf entries (mirrors `vllm_torchtpu/kernels/router_topk.py`).
ROUTER_CLAMP_NEG: float = -3.0e38
TPU_SUBLANES: int = 8
TPU_LANES: int = 128

__all__ = [
    "ROUTER_CLAMP_NEG",
    "pad_shortconv_state_v3",
    "pallas_scatter_slots_v3",
    "router_matmul_sigmoid_topk_pallas_v3",
    "router_sigmoid_topk_jax_v3",
    "router_sigmoid_topk_pallas_v3",
    "router_sigmoid_topk_sortfree_jax_v3",
    "router_sigmoid_topk_v3",
    "scatter_slots_jax_v3",
    "scatter_slots_pallas_v3",
    "unpad_shortconv_state_v3",
    "update_global_kv_pages_jax_v3",
    "update_global_kv_pages_pallas_v3",
    "update_global_kv_pages_v3",
    "update_shortconv_slots_v3",
    "update_swa_ring_jax_v3",
    "update_swa_ring_pallas_v3",
    "update_swa_ring_v3",
]


# ===========================================================================
# Backend & Interpret-Mode Detection
# ===========================================================================
def _should_use_pallas(
    use_pallas: bool | None,
    interpret: bool | pltpu.InterpretParams = False,
) -> bool:
    """Select Pallas on TPU, explicit `interpret=True`, `force_tpu_interpret_mode`, or `check_aot`."""
    if use_pallas is not None:
        return bool(use_pallas)
    if interpret or jax.default_backend() == "tpu":
        return True
    try:
        ad = jax.sharding.get_abstract_mesh().abstract_device
        if ad is not None and getattr(ad, "platform", None) == "tpu":
            return True
    except Exception:
        pass
    try:
        from jax._src import config as jax_config

        if jax_config.pallas_tpu_interpret_mode_context_manager.value is not None:
            return True
    except Exception:
        pass
    return False


def _dedup_last_valid_mask(keys_1d: jax.Array, valid_1d: jax.Array) -> jax.Array:
    """Keep only the LAST valid entry for each duplicate key so `.at[...].set(..., mode='drop')` is deterministic."""
    n = int(keys_1d.shape[0])
    if n <= 1:
        return valid_1d.astype(jnp.bool_)
    v = valid_1d.astype(jnp.bool_)
    iota = jnp.arange(n, dtype=jnp.int32)
    same_later = (iota[:, None] < iota[None, :]) & v[None, :] & (keys_1d[:, None] == keys_1d[None, :])
    return v & (~jnp.any(same_later, axis=1))


def _is_sub32_int_dtype(dtype: jnp.dtype) -> bool:
    dt = jnp.dtype(dtype)
    return jnp.issubdtype(dt, jnp.integer) and dt != jnp.int32


def _tpu_kv_row_tile(dtype: jnp.dtype, dim_size: int) -> tuple[int, int]:
    """Return `(tr_dst, tr_src)` aligned to TPU physical sublane-packed row tile height.

    On TPU v5p/v6e, sub-32-bit HBM tensors pack `(4 // itemsize)` rows per sublane:
      - `f32`/`i32` (32-bit): `8` rows
      - `bf16`/`f16` (16-bit): `8` rows (hardware `(8, 128)` with 2-way sublane packing)
      - `int8`/`uint8` (8-bit): `32` rows (`8 * 4`)
      - `int4`/`uint4` (4-bit): `64` rows (`8 * 8`)
    Slicing an `int8` HBM array at row offsets not divisible by `32` triggers a hardware
    `BoundsCheck` halt once `dim_size >= 32`.
    """
    dt = jnp.dtype(dtype)
    if dt == jnp.int4 or dt == jnp.uint4:
        unit = 64
    elif dt.itemsize == 1:
        unit = 32
    else:
        unit = TPU_SUBLANES
    tr_dst = dim_size if dim_size < unit else unit
    if dim_size >= unit and dim_size % unit != 0:
        raise ValueError(
            f"dim_size={dim_size} must be < {unit} or divisible by {unit} for {dt} TPU DMA"
        )
    return tr_dst, unit


# ===========================================================================
# 1. Sort-Free Fused Router Sigmoid + Bias + Top-K + Normalize
# ===========================================================================
def _validate_router_inputs(
    r_logits: jax.Array,
    router_b: jax.Array,
    valid_tok: jax.Array | None,
    topk: int,
) -> tuple[int, int]:
    if r_logits.ndim != 2:
        raise ValueError(f"Expected 2D r_logits of shape (T, E), got {r_logits.shape}")
    t_rows, n_experts = int(r_logits.shape[0]), int(r_logits.shape[1])
    if router_b.ndim != 1 or int(router_b.shape[0]) != n_experts:
        raise ValueError(
            f"Expected 1D router_b of shape ({n_experts},), got {router_b.shape}"
        )
    if topk < 1 or topk > n_experts:
        raise ValueError(f"Expected 1 <= topk <= E ({n_experts}), got topk={topk}")
    if valid_tok is not None and valid_tok.shape != (t_rows,):
        raise ValueError(
            f"Expected valid_tok of shape ({t_rows},), got {valid_tok.shape}"
        )
    return t_rows, n_experts


def _is_tpu_interpret_active() -> bool:
    try:
        from jax._src import config as jax_config

        return jax_config.pallas_tpu_interpret_mode_context_manager.value is not None
    except Exception:
        return False


def _mosaic_cparams(
    dimension_semantics: Sequence[Literal["parallel", "core_parallel", "subcore_parallel", "arbitrary"]],
    *,
    interpret: bool = False,
) -> pltpu.CompilerParams:
    is_interp = bool(interpret) or _is_tpu_interpret_active()
    try:
        return pltpu.CompilerParams(
            dimension_semantics=dimension_semantics,
            disable_bounds_checks=(not is_interp),
        )
    except TypeError:
        return pltpu.CompilerParams(dimension_semantics=dimension_semantics)


def _choose_router_block_t(t_pad: int, block_t: int | None) -> int:
    if block_t is not None:
        if block_t < TPU_SUBLANES or block_t % TPU_SUBLANES != 0:
            raise ValueError(f"block_t={block_t} must be a positive multiple of {TPU_SUBLANES}")
        return block_t
    if t_pad <= 8:
        return 8
    if t_pad <= 16:
        return 16
    if t_pad <= 32:
        return 32
    if t_pad <= 256:
        return 64
    return 128


def router_sigmoid_topk_jax_v3(
    r_logits: jax.Array,
    router_b: jax.Array,
    valid_tok: jax.Array | None = None,
    *,
    topk: int = NUM_EXPERTS_PER_TOK,
    route_scale: float,
    invalid_expert_id: int = -1,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX reference / CPU fallback for `router_sigmoid_topk_v3`."""
    t_rows, n_experts = _validate_router_inputs(r_logits, router_b, valid_tok, topk)
    if t_rows == 0:
        return (
            jnp.empty((0, topk), dtype=jnp.int32),
            jnp.empty((0, topk), dtype=jnp.float32),
        )

    logits_f32 = r_logits.astype(jnp.float32)
    if valid_tok is not None:
        v_bool = valid_tok.astype(jnp.bool_)
        logits_f32 = jnp.where(v_bool[:, None], logits_f32, jnp.float32(0.0))

    r_probs = jax.nn.sigmoid(logits_f32)
    r_sel = r_probs + router_b.astype(jnp.float32)[None, :]
    r_sel = jnp.where(r_sel > ROUTER_CLAMP_NEG, r_sel, jnp.float32(ROUTER_CLAMP_NEG))
    _, topk_ids = jax.lax.top_k(r_sel, topk)
    topk_ids = topk_ids.astype(jnp.int32)
    topk_w = jnp.take_along_axis(r_probs, topk_ids, axis=-1)
    denom = jnp.maximum(jnp.sum(topk_w, axis=-1, keepdims=True), jnp.float32(1e-12))
    topk_w = (topk_w / denom) * jnp.float32(route_scale)

    if valid_tok is not None:
        v_bool = valid_tok.astype(jnp.bool_)
        topk_ids = jnp.where(v_bool[:, None], topk_ids, jnp.int32(invalid_expert_id))
        topk_w = jnp.where(v_bool[:, None], topk_w, jnp.float32(0.0))
    return topk_ids, topk_w


def _router_sigmoid_topk_kernel(
    *refs,
    has_valid_smem: bool,
    block_t: int,
    e_orig: int,
    e_pad: int,
    topk: int,
    route_scale: float,
    invalid_expert_id: int,
):
    if has_valid_smem:
        v_ref, logits_ref, bias_ref, ids_ref, w_ref = refs
        pid = pl.program_id(0)
        # Gather int32 validity flags first and compare in 1D/2D separately to avoid
        # Mosaic TPU's unsupported `vector<Bxi1> -> vector<Bx1xi1>` mask reshape.
        row_v_i32 = jnp.stack(
            [v_ref[pid * block_t + r] for r in range(block_t)], axis=0
        )
        row_valid_1d = row_v_i32 != 0
        row_valid_2d = row_v_i32[:, None] != 0
        x = jnp.where(row_valid_2d, logits_ref[...].astype(jnp.float32), jnp.float32(0.0))
    else:
        logits_ref, bias_ref, ids_ref, w_ref = refs
        row_valid_1d = None
        x = logits_ref[...].astype(jnp.float32)

    probs = jax.nn.sigmoid(x)
    b_vec = jnp.broadcast_to(bias_ref[0:1, :].astype(jnp.float32), x.shape)
    sel = probs + b_vec
    iota = jax.lax.broadcasted_iota(jnp.int32, (block_t, e_pad), 1)
    neg = jnp.float32(ROUTER_CLAMP_NEG)
    if e_pad > e_orig:
        sel = jnp.where(iota < e_orig, sel, neg)
    sel = jnp.where(sel > neg, sel, neg)
    masked = jnp.finfo(jnp.float32).min

    w_sum = jnp.zeros((block_t,), dtype=jnp.float32)
    w_cols: list[jax.Array] = []
    for j in range(topk):
        m = jnp.max(sel, axis=1, keepdims=True)
        # Lowest column index attaining the row maximum (exact tie-break parity with lax.top_k).
        idx = jnp.min(jnp.where(sel == m, iota, jnp.int32(e_orig - 1)), axis=1)
        hit = iota == idx[:, None]
        # Simultaneous unbiased probability lookup with ZERO take_along_axis gather.
        p_j = jnp.sum(jnp.where(hit, probs, jnp.float32(0.0)), axis=1)
        if row_valid_1d is not None:
            ids_ref[:, j] = jnp.where(row_valid_1d, idx, jnp.int32(invalid_expert_id))
        else:
            ids_ref[:, j] = idx
        w_cols.append(p_j)
        w_sum = w_sum + p_j
        sel = jnp.where(hit, masked, sel)

    denom = jnp.maximum(w_sum, jnp.float32(1e-12))
    scale_f32 = jnp.float32(route_scale)
    for j in range(topk):
        w_j = (w_cols[j] / denom) * scale_f32
        if row_valid_1d is not None:
            w_j = jnp.where(row_valid_1d, w_j, jnp.float32(0.0))
        w_ref[:, j] = w_j


def router_sigmoid_topk_pallas_v3(
    r_logits: jax.Array,
    router_b: jax.Array,
    valid_tok: jax.Array | None = None,
    *,
    topk: int = NUM_EXPERTS_PER_TOK,
    route_scale: float,
    invalid_expert_id: int = -1,
    block_t: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """VMEM-fused sort-free Pallas TPU router (`sigmoid + bias + top-k + normalize`)."""
    t_orig, e_orig = _validate_router_inputs(r_logits, router_b, valid_tok, topk)
    if t_orig == 0:
        return (
            jnp.empty((0, topk), dtype=jnp.int32),
            jnp.empty((0, topk), dtype=jnp.float32),
        )

    e_pad = ((e_orig + TPU_LANES - 1) // TPU_LANES) * TPU_LANES
    t_pad = max(TPU_SUBLANES, t_orig) if t_orig < TPU_SUBLANES else t_orig
    eff_block_t = _choose_router_block_t(t_pad, block_t)
    if t_pad < eff_block_t:
        t_pad = eff_block_t

    pad_t = t_pad - t_orig
    pad_e = e_pad - e_orig
    if pad_t > 0 or pad_e > 0:
        logits_in = jnp.pad(r_logits, ((0, pad_t), (0, pad_e)))
    else:
        logits_in = r_logits

    b_1d = jnp.pad(router_b.astype(jnp.float32), (0, pad_e)) if pad_e > 0 else router_b.astype(jnp.float32)
    # Broadcast to (8, e_pad) so the bias block satisfies TPU 8 x 128 tiling unconditionally.
    b_tile = jnp.broadcast_to(b_1d[None, :], (TPU_SUBLANES, e_pad))

    n_grid = pl.cdiv(t_pad, eff_block_t)
    t_grid = n_grid * eff_block_t
    need_valid_smem = (valid_tok is not None) or (t_grid > t_orig)

    kern = functools.partial(
        _router_sigmoid_topk_kernel,
        has_valid_smem=need_valid_smem,
        block_t=eff_block_t,
        e_orig=e_orig,
        e_pad=e_pad,
        topk=topk,
        route_scale=float(route_scale),
        invalid_expert_id=int(invalid_expert_id),
    )
    out_shapes = [
        jax.ShapeDtypeStruct((t_pad, topk), jnp.int32),
        jax.ShapeDtypeStruct((t_pad, topk), jnp.float32),
    ]

    if need_valid_smem:
        if valid_tok is None:
            v_smem = jnp.concatenate(
                [
                    jnp.ones((t_orig,), dtype=jnp.int32),
                    jnp.zeros((t_grid - t_orig,), dtype=jnp.int32),
                ],
                axis=0,
            )
        else:
            v_i32 = valid_tok.astype(jnp.int32)
            v_smem = jnp.pad(v_i32, (0, t_grid - t_orig)) if t_grid > t_orig else v_i32

        ids_out, w_out = pl.pallas_call(
            kern,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(n_grid,),
                in_specs=[
                    pl.BlockSpec((eff_block_t, e_pad), lambda i, _v: (i, 0)),
                    pl.BlockSpec((TPU_SUBLANES, e_pad), lambda i, _v: (0, 0)),
                ],
                out_specs=[
                    pl.BlockSpec((eff_block_t, topk), lambda i, _v: (i, 0)),
                    pl.BlockSpec((eff_block_t, topk), lambda i, _v: (i, 0)),
                ],
            ),
            out_shape=out_shapes,
            compiler_params=_mosaic_cparams(("parallel",), interpret=interpret),
            interpret=interpret,
        )(v_smem, logits_in, b_tile)
    else:
        ids_out, w_out = pl.pallas_call(
            kern,
            grid=(n_grid,),
            in_specs=[
                pl.BlockSpec((eff_block_t, e_pad), lambda i: (i, 0)),
                pl.BlockSpec((TPU_SUBLANES, e_pad), lambda i: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((eff_block_t, topk), lambda i: (i, 0)),
                pl.BlockSpec((eff_block_t, topk), lambda i: (i, 0)),
            ],
            out_shape=out_shapes,
            compiler_params=_mosaic_cparams(("parallel",), interpret=interpret),
            interpret=interpret,
        )(logits_in, b_tile)

    if t_pad > t_orig:
        return ids_out[:t_orig], w_out[:t_orig]
    return ids_out, w_out


def router_sigmoid_topk_sortfree_jax_v3(
    r_logits: jax.Array,
    router_b: jax.Array,
    valid_tok: jax.Array | None = None,
    *,
    topk: int = NUM_EXPERTS_PER_TOK,
    route_scale: float,
    invalid_expert_id: int = -1,
) -> tuple[jax.Array, jax.Array]:
    """Pure-XLA sort-free `topk`-pass `argmax` router (`sigmoid + bias + top-k + unbiased prob norm`).

    Real 4-chip TPU v5p-8 sweep across `T = 1..2048` proved this beats both Pallas and `lax.top_k`
    at EVERY token count (`0.51 ms` at `T=1`, `0.24 ms` at `T=8`, `0.36 ms` at `T=192`, `0.75 ms`
    at `T=2048` vs `0.55..1.92 ms` Pallas) while eliminating 48 Pallas fusion barriers per step.
    Breaks ties to the lowest expert ID identically to `jax.lax.top_k` (`jnp.argmax` semantics).
    """
    t_rows, n_experts = _validate_router_inputs(r_logits, router_b, valid_tok, topk)
    if t_rows == 0:
        return (
            jnp.empty((0, topk), dtype=jnp.int32),
            jnp.empty((0, topk), dtype=jnp.float32),
        )

    logits_f32 = r_logits.astype(jnp.float32)
    if valid_tok is not None:
        v_bool = valid_tok.astype(jnp.bool_)
        logits_f32 = jnp.where(v_bool[:, None], logits_f32, jnp.float32(0.0))

    probs = jax.nn.sigmoid(logits_f32)
    sel = probs + router_b.astype(jnp.float32)[None, :]
    neg = jnp.float32(ROUTER_CLAMP_NEG)
    sel = jnp.where(sel > neg, sel, neg)
    masked = jnp.finfo(jnp.float32).min
    iota = jnp.arange(n_experts, dtype=jnp.int32)[None, :]

    ids_list: list[jax.Array] = []
    w_list: list[jax.Array] = []
    for _ in range(topk):
        idx = jnp.argmax(sel, axis=-1).astype(jnp.int32)
        p_j = jnp.take_along_axis(probs, idx[:, None], axis=-1)[:, 0]
        ids_list.append(idx)
        w_list.append(p_j)
        sel = jnp.where(iota == idx[:, None], masked, sel)

    topk_ids = jnp.stack(ids_list, axis=-1)
    topk_w = jnp.stack(w_list, axis=-1)
    denom = jnp.maximum(jnp.sum(topk_w, axis=-1, keepdims=True), jnp.float32(1e-12))
    topk_w = (topk_w / denom) * jnp.float32(route_scale)

    if valid_tok is not None:
        v_bool = valid_tok.astype(jnp.bool_)
        topk_ids = jnp.where(v_bool[:, None], topk_ids, jnp.int32(invalid_expert_id))
        topk_w = jnp.where(v_bool[:, None], topk_w, jnp.float32(0.0))
    return topk_ids, topk_w


def router_sigmoid_topk_v3(
    r_logits: jax.Array,
    router_b: jax.Array,
    valid_tok: jax.Array | None = None,
    *,
    topk: int = NUM_EXPERTS_PER_TOK,
    route_scale: float,
    invalid_expert_id: int = -1,
    block_t: int | None = None,
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Fused MoE router: `sigmoid(r_logits) + router_b -> sort-free top-k -> unbiased prob norm`.

    Real-silicon TPU v5p-8 sweep winner: pure-XLA sort-free `topk`-pass `argmax`
    (`router_sigmoid_topk_sortfree_jax_v3`) beats Pallas at all `T = 1..2048` (`2.3-2.6x` faster
    at `T=8..2048`) with zero Pallas fusion barriers. Passing `use_pallas=True` or `interpret=True`
    still invokes the explicit Pallas kernel.
    """
    if use_pallas is True or interpret:
        return router_sigmoid_topk_pallas_v3(
            r_logits,
            router_b,
            valid_tok,
            topk=topk,
            route_scale=route_scale,
            invalid_expert_id=invalid_expert_id,
            block_t=block_t,
            interpret=interpret,
        )
    if use_pallas is False:
        return router_sigmoid_topk_jax_v3(
            r_logits,
            router_b,
            valid_tok,
            topk=topk,
            route_scale=route_scale,
            invalid_expert_id=invalid_expert_id,
        )
    return router_sigmoid_topk_sortfree_jax_v3(
        r_logits,
        router_b,
        valid_tok,
        topk=topk,
        route_scale=route_scale,
        invalid_expert_id=invalid_expert_id,
    )


def router_matmul_sigmoid_topk_pallas_v3(
    x_bf16: jax.Array,           # (T, D) bf16 (T <= 256, grid-tiled across TensorCores for 64 < T <= 256)
    router_w: jax.Array,         # (L, D, E) or (D, E) bf16 or int8
    router_b: jax.Array,         # (L, E) or (E,) f32
    valid_tok: jax.Array | None = None,
    *,
    router_w_sc: jax.Array | None = None,  # (L, E) or (E,) f32 per-column scales when router_w is int8
    layer_idx: jax.Array | int | None = None,
    topk: int = NUM_EXPERTS_PER_TOK,
    route_scale: float,
    invalid_expert_id: int = -1,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Fused VMEM Pallas Router (`x @ router_w + sigmoid + bias + 8-pass top-k + norm`, `T <= 256`).

    Eliminates HBM round-trip of `(T, 384)` router logits, `router_w_stack[layer_idx]` dynamic-slice
    copies, AND all `8 x 48 = 384` XLA `iota_reduce_fusion` launches (`~1.1 ms` vs `~4.2 ms` across 48L).
    When `router_w` is `int8` with `router_w_sc`, quantizes `x` dynamically once in VMEM and runs
    native `INT8xINT8 -> INT32` MXU (half router weight HBM + 1.18-1.23x faster across 48L on v5p).
    For `64 < T <= 256` (`B=12..32` verify), tiles `T` into `64`-row blocks across both TensorCores.
    """
    is_3d = router_w.ndim == 3
    if is_3d and layer_idx is None:
        raise ValueError("layer_idx must be provided when router_w is 3D (L, D, E)")
    t_orig, d_dim = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    e_dim = int(router_w.shape[-1])
    if t_orig == 0:
        return jnp.empty((0, topk), dtype=jnp.int32), jnp.empty((0, topk), dtype=jnp.float32)

    use_int8_rw = (jnp.dtype(router_w.dtype) == jnp.dtype(jnp.int8)) and (router_w_sc is not None)

    is_interp = bool(interpret)
    if not is_interp:
        try:
            from jax._src import config as jax_config

            ctx_state = getattr(jax_config, "pallas_tpu_interpret_mode_context_manager", None)
            is_interp = ctx_state is not None and ctx_state.value is not None
        except Exception:
            is_interp = False

    bk = 1536 if (d_dim % 1536 == 0) else (1024 if (d_dim % 1024 == 0) else (512 if (d_dim % 512 == 0) else d_dim))
    can_pallas_large = (
        (jax.default_backend() == "tpu")
        and (not is_interp)
        and use_int8_rw
        and (t_orig > 256)
        and (t_orig <= 8192)
        and (t_orig % 128 == 0)
        and (e_dim % TPU_LANES == 0)
        and (d_dim % TPU_LANES == 0)
        and (bk % TPU_LANES == 0)
        and (d_dim % bk == 0)
        and (topk <= TPU_LANES)
    )
    if can_pallas_large:
        assert router_w_sc is not None
        block_t_lg = 64
        n_blks_lg = t_orig // block_t_lg
        my_blks_lg = n_blks_lg // 2
        n_k_stages_lg = d_dim // bk
        x_lg = x_bf16.astype(jnp.bfloat16)
        v_smem_lg = (
            valid_tok.reshape(t_orig).astype(jnp.int32)
            if valid_tok is not None
            else jnp.ones((t_orig,), dtype=jnp.int32)
        )
        l_arr_lg = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
        rb_f32_lg = router_b.astype(jnp.float32)
        wsc_f32_lg = router_w_sc.astype(jnp.float32)
        rb_chunk8_lg = bool(is_3d and (int(rb_f32_lg.shape[0]) % TPU_SUBLANES == 0))
        if rb_chunk8_lg:
            rb_in_lg = rb_f32_lg
            wsc_in_lg = wsc_f32_lg
            rb_spec_lg = pl.BlockSpec((TPU_SUBLANES, e_dim), lambda _tc, ly, _v: (ly[0] // TPU_SUBLANES, 0))
        else:
            rb_row_lg = rb_f32_lg[layer_idx] if is_3d else rb_f32_lg
            wsc_row_lg = wsc_f32_lg[layer_idx] if is_3d else wsc_f32_lg
            rb_in_lg = jnp.broadcast_to(rb_row_lg[None, :], (TPU_SUBLANES, e_dim))
            wsc_in_lg = jnp.broadcast_to(wsc_row_lg[None, :], (TPU_SUBLANES, e_dim))
            rb_spec_lg = pl.BlockSpec((TPU_SUBLANES, e_dim), lambda _tc, _ly, _v: (0, 0))

        def _kfn_large(
            ly_s, v_s, x_hbm, rw_hbm, rb_ref, wsc_ref, ids_hbm, w_hbm,
            w_vmem, x_buf, out_ids_buf, out_w_buf, sem_w, sem_x, sem_o1, sem_o2,
        ):
            tc = pl.program_id(0)
            l_i = ly_s[0]
            rw_src = rw_hbm.at[l_i] if is_3d else rw_hbm
            pltpu.make_async_copy(rw_src, w_vmem, sem_w).start()
            if rb_chunk8_lg:
                row_iota = jax.lax.broadcasted_iota(jnp.int32, (TPU_SUBLANES, e_dim), 0)
                row_sel = row_iota == (l_i & (TPU_SUBLANES - 1))
                b_row = jnp.sum(jnp.where(row_sel, rb_ref[...].astype(jnp.float32), jnp.float32(0.0)), axis=0, keepdims=True)
                wsc_row = jnp.sum(jnp.where(row_sel, wsc_ref[...].astype(jnp.float32), jnp.float32(0.0)), axis=0, keepdims=True)
            else:
                b_row = rb_ref[0:1, :].astype(jnp.float32)
                wsc_row = wsc_ref[0:1, :].astype(jnp.float32)
            iota = jax.lax.broadcasted_iota(jnp.int32, (block_t_lg, e_dim), 1)
            neg = jnp.float32(ROUTER_CLAMP_NEG)
            masked = jnp.finfo(jnp.float32).min
            sc_f32 = jnp.float32(route_scale)

            pltpu.make_async_copy(x_hbm.at[pl.ds(tc * block_t_lg, block_t_lg)], x_buf.at[0], sem_x.at[0]).start()
            pltpu.make_async_copy(rw_src, w_vmem, sem_w).wait()

            def _body(st, carry):
                cb, prev_b = carry
                bi = st * jnp.int32(2) + tc
                nb = jnp.int32(1) - cb

                @pl.when(st + jnp.int32(1) < jnp.int32(my_blks_lg))
                def _px():
                    pltpu.make_async_copy(
                        x_hbm.at[pl.ds((bi + jnp.int32(2)) * block_t_lg, block_t_lg)],
                        x_buf.at[nb],
                        sem_x.at[nb],
                    ).start()

                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(bi * block_t_lg, block_t_lg)], x_buf.at[cb], sem_x.at[cb]
                ).wait()
                if valid_tok is not None:
                    row_base = bi * jnp.int32(block_t_lg)
                    row_v_i32 = jnp.stack([v_s[row_base + r] for r in range(block_t_lg)], axis=0)
                    row_valid_1d = row_v_i32 != 0
                    row_valid_2d: jax.Array | None = row_v_i32[:, None] != 0
                else:
                    row_valid_1d = None
                    row_valid_2d = None

                xf = x_buf.at[cb][...].astype(jnp.float32)
                if row_valid_2d is not None:
                    xf = jnp.where(row_valid_2d, xf, jnp.float32(0.0))
                xam = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
                xsc = jnp.where(xam > 0.0, xam * jnp.float32(1.0 / 127.0), jnp.float32(0.0))
                xinv = jnp.where(xsc > 0.0, jnp.float32(1.0) / jnp.maximum(xsc, jnp.float32(1e-12)), jnp.float32(0.0))
                x_i8 = jnp.clip(jnp.rint(xf * xinv), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)

                acc_i32 = jnp.zeros((block_t_lg, e_dim), dtype=jnp.int32)
                for ks in range(n_k_stages_lg):
                    acc_i32 = acc_i32 + jax.lax.dot(
                        x_i8[:, ks * bk : (ks + 1) * bk],
                        w_vmem[pl.ds(ks * bk, bk), :],
                        preferred_element_type=jnp.int32,
                    )
                acc = acc_i32.astype(jnp.float32) * (xsc * wsc_row)
                if row_valid_2d is not None:
                    acc = jnp.where(row_valid_2d, acc, jnp.float32(0.0))

                probs = jax.nn.sigmoid(acc)
                sel = probs + b_row
                sel = jnp.where(sel > neg, sel, neg)
                w_sum = jnp.zeros((block_t_lg,), dtype=jnp.float32)
                w_cols: list[jax.Array] = []
                ids_cols: list[jax.Array] = []
                for _j in range(topk):
                    m = jnp.max(sel, axis=1, keepdims=True)
                    idx = jnp.min(jnp.where(sel == m, iota, jnp.int32(e_dim - 1)), axis=1)
                    hit = iota == idx[:, None]
                    p_j = jnp.sum(jnp.where(hit, probs, jnp.float32(0.0)), axis=1)
                    sel = jnp.where(hit, masked, sel)
                    w_sum = w_sum + p_j
                    w_cols.append(p_j)
                    ids_cols.append(
                        jnp.where(row_valid_1d, idx, jnp.int32(invalid_expert_id))
                        if row_valid_1d is not None
                        else idx
                    )
                denom = jnp.maximum(w_sum, jnp.float32(1e-12))
                w_stack = jnp.stack(
                    [
                        jnp.where(row_valid_1d, (wc / denom) * sc_f32, jnp.float32(0.0))
                        if row_valid_1d is not None
                        else (wc / denom) * sc_f32
                        for wc in w_cols
                    ],
                    axis=1,
                )
                ids_stack = jnp.stack(ids_cols, axis=1)

                @pl.when(prev_b >= jnp.int32(0))
                def _wo():
                    pltpu.make_async_copy(
                        out_ids_buf.at[nb], ids_hbm.at[pl.ds(prev_b * block_t_lg, block_t_lg)], sem_o1.at[nb]
                    ).wait()
                    pltpu.make_async_copy(
                        out_w_buf.at[nb], w_hbm.at[pl.ds(prev_b * block_t_lg, block_t_lg)], sem_o2.at[nb]
                    ).wait()

                out_ids_buf.at[cb][:, 0:topk] = ids_stack
                out_w_buf.at[cb][:, 0:topk] = w_stack
                pltpu.make_async_copy(
                    out_ids_buf.at[cb], ids_hbm.at[pl.ds(bi * block_t_lg, block_t_lg)], sem_o1.at[cb]
                ).start()
                pltpu.make_async_copy(
                    out_w_buf.at[cb], w_hbm.at[pl.ds(bi * block_t_lg, block_t_lg)], sem_o2.at[cb]
                ).start()
                return (nb, bi)

            last_nb, last_bi = jax.lax.fori_loop(
                jnp.int32(0), jnp.int32(my_blks_lg), _body, (jnp.int32(0), jnp.int32(-1))
            )
            lb = jnp.int32(1) - last_nb
            pltpu.make_async_copy(
                out_ids_buf.at[lb], ids_hbm.at[pl.ds(last_bi * block_t_lg, block_t_lg)], sem_o1.at[lb]
            ).wait()
            pltpu.make_async_copy(
                out_w_buf.at[lb], w_hbm.at[pl.ds(last_bi * block_t_lg, block_t_lg)], sem_o2.at[lb]
            ).wait()

        hbm_lg = pl.BlockSpec(memory_space=pltpu.HBM)
        cost_est_lg = pl.CostEstimate(
            flops=int(2 * t_orig * d_dim * e_dim + 10 * t_orig * e_dim * topk),
            transcendentals=int(t_orig * e_dim),
            bytes_accessed=int(2 * d_dim * e_dim + t_orig * d_dim * 2 + e_dim * 8 + t_orig * topk * 8),
        )
        ids128, w128 = pl.pallas_call(
            _kfn_large,
            out_shape=[
                jax.ShapeDtypeStruct((t_orig, TPU_LANES), jnp.int32),
                jax.ShapeDtypeStruct((t_orig, TPU_LANES), jnp.float32),
            ],
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(2,),
                in_specs=[hbm_lg, hbm_lg, rb_spec_lg, rb_spec_lg],
                out_specs=[hbm_lg, hbm_lg],
                scratch_shapes=[
                    pltpu.VMEM((d_dim, e_dim), jnp.int8),
                    pltpu.VMEM((2, block_t_lg, d_dim), jnp.bfloat16),
                    pltpu.VMEM((2, block_t_lg, TPU_LANES), jnp.int32),
                    pltpu.VMEM((2, block_t_lg, TPU_LANES), jnp.float32),
                    pltpu.SemaphoreType.DMA(()),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=_mosaic_cparams(("parallel",), interpret=False),
            cost_estimate=cost_est_lg,
            name="inkling2_v5p_fused_router_matmul_topk_i8_prefill",
        )(l_arr_lg, v_smem_lg, x_lg, router_w, rb_in_lg, wsc_in_lg)
        return ids128[:, :topk], w128[:, :topk]

    can_pallas = (
        (jax.default_backend() == "tpu" or is_interp)
        and (t_orig <= 256)
        and (e_dim % TPU_LANES == 0)
        and (d_dim % TPU_LANES == 0)
        and (bk % TPU_LANES == 0)
        and (d_dim % bk == 0)
    )
    if not can_pallas:
        rw = router_w[layer_idx] if is_3d else router_w
        rb = router_b[layer_idx] if is_3d else router_b
        if use_int8_rw:
            assert router_w_sc is not None
            wsc = (router_w_sc[layer_idx] if is_3d else router_w_sc).astype(jnp.float32)
            xf = x_bf16.astype(jnp.float32)
            xam = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
            xsc = jnp.where(xam > 0.0, xam * jnp.float32(1.0 / 127.0), jnp.float32(0.0))
            xinv = jnp.where(xsc > 0.0, jnp.float32(1.0) / jnp.maximum(xsc, jnp.float32(1e-12)), jnp.float32(0.0))
            xi8 = jnp.clip(jnp.rint(xf * xinv), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
            acc_i32 = jax.lax.dot_general(
                xi8, rw, dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.int32
            )
            logits = acc_i32.astype(jnp.float32) * (xsc * wsc[None, :])
        else:
            logits = jnp.dot(x_bf16.astype(jnp.bfloat16), rw.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        return router_sigmoid_topk_v3(
            logits, rb, valid_tok=valid_tok, topk=topk,
            route_scale=route_scale, invalid_expert_id=invalid_expert_id,
        )

    if t_orig <= 64:
        block_t = ((t_orig + TPU_SUBLANES - 1) // TPU_SUBLANES) * TPU_SUBLANES
        n_grid = 1
        t_pad = block_t
    else:
        block_t = 64
        n_grid = (t_orig + 63) // 64
        t_pad = n_grid * 64
    pad_t = t_pad - t_orig
    x_in = jnp.pad(x_bf16.astype(jnp.bfloat16), ((0, pad_t), (0, 0))) if pad_t else x_bf16.astype(jnp.bfloat16)
    n_k_stages = d_dim // bk

    need_valid = (valid_tok is not None) or (pad_t > 0)
    if valid_tok is None:
        v_smem = (
            jnp.concatenate([jnp.ones((t_orig,), jnp.int32), jnp.zeros((pad_t,), jnp.int32)], axis=0)
            if pad_t
            else jnp.ones((t_pad,), jnp.int32)
        )
    else:
        vi = valid_tok.reshape(t_orig).astype(jnp.int32)
        v_smem = jnp.pad(vi, (0, pad_t)) if pad_t else vi
    l_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    rw_in = router_w if use_int8_rw else router_w.astype(jnp.bfloat16)
    rb_f32 = router_b.astype(jnp.float32)
    rb_is_chunked_8 = bool(is_3d and (int(rb_f32.shape[0]) % TPU_SUBLANES == 0))
    if rb_is_chunked_8:
        rb_in = rb_f32  # (L, E) f32 with L % 8 == 0 -> BlockSpec((8, E)) satisfies TPU 8x128 tiling!
        rb_spec = pl.BlockSpec((TPU_SUBLANES, e_dim), lambda _g, ly, v: (ly[0] // TPU_SUBLANES, 0))
    else:
        rb_row = rb_f32[layer_idx] if is_3d else rb_f32
        rb_in = jnp.broadcast_to(rb_row[None, :], (TPU_SUBLANES, e_dim))
        rb_spec = pl.BlockSpec((TPU_SUBLANES, e_dim), lambda _g, ly, v: (0, 0))

    if use_int8_rw:
        assert router_w_sc is not None
        wsc_f32 = router_w_sc.astype(jnp.float32)
        if rb_is_chunked_8:
            wsc_in = wsc_f32
        else:
            wsc_row_host = wsc_f32[layer_idx] if is_3d else wsc_f32
            wsc_in = jnp.broadcast_to(wsc_row_host[None, :], (TPU_SUBLANES, e_dim))
    else:
        wsc_in = None

    def _kfn(*refs):
        if use_int8_rw:
            ly_s, v_s, x_ref, rw_hbm, rb_ref, wsc_ref, ids_ref, w_ref, w_vmem, sem_w = refs
        else:
            ly_s, v_s, x_ref, rw_hbm, rb_ref, ids_ref, w_ref, w_vmem, sem_w = refs
            wsc_ref = None
        pid = pl.program_id(0)
        l_i = ly_s[0]

        def _w_src(ks):
            if is_3d:
                return rw_hbm.at[l_i, pl.ds(ks * bk, bk), :]
            return rw_hbm.at[pl.ds(ks * bk, bk), :]

        def _start(sl, ks):
            pltpu.make_async_copy(_w_src(ks), w_vmem.at[sl], sem_w.at[sl]).start()

        def _wait(sl, ks):
            pltpu.make_async_copy(_w_src(ks), w_vmem.at[sl], sem_w.at[sl]).wait()

        _start(0, 0)
        x_t = x_ref[...]  # (block_t, D) bf16
        if rb_is_chunked_8:
            rb_8 = rb_ref[...].astype(jnp.float32)  # (8, E) f32
            row_iota = jax.lax.broadcasted_iota(jnp.int32, (TPU_SUBLANES, e_dim), 0)
            row_sel = row_iota == (l_i & (TPU_SUBLANES - 1))
            b_row = jnp.sum(jnp.where(row_sel, rb_8, jnp.float32(0.0)), axis=0, keepdims=True)
            if use_int8_rw:
                assert wsc_ref is not None
                wsc_8 = wsc_ref[...].astype(jnp.float32)
                wsc_row = jnp.sum(jnp.where(row_sel, wsc_8, jnp.float32(0.0)), axis=0, keepdims=True)
            else:
                wsc_row = None
        else:
            b_row = rb_ref[0:1, :].astype(jnp.float32)  # (1, E) f32
            wsc_row = wsc_ref[0:1, :].astype(jnp.float32) if (use_int8_rw and wsc_ref is not None) else None

        if need_valid:
            row_base = pid * block_t
            row_v_i32 = jnp.stack([v_s[row_base + r] for r in range(block_t)], axis=0)
            row_valid_1d = row_v_i32 != 0
            row_valid_2d: jax.Array | None = row_v_i32[:, None] != 0
            x_t = jnp.where(row_valid_2d, x_t, jnp.bfloat16(0.0))
        else:
            row_valid_1d = None
            row_valid_2d = None

        if use_int8_rw:
            assert wsc_row is not None
            xf = x_t.astype(jnp.float32)
            xam = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
            xsc = jnp.where(xam > 0.0, xam * jnp.float32(1.0 / 127.0), jnp.float32(0.0))
            xinv = jnp.where(xsc > 0.0, jnp.float32(1.0) / jnp.maximum(xsc, jnp.float32(1e-12)), jnp.float32(0.0))
            x_i8 = jnp.clip(jnp.rint(xf * xinv), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
            acc_i32 = jnp.zeros((block_t, e_dim), dtype=jnp.int32)
            for ks in range(n_k_stages):
                sl = ks & 1
                if ks + 1 < n_k_stages:
                    _start((ks + 1) & 1, ks + 1)
                _wait(sl, ks)
                acc_i32 = acc_i32 + jax.lax.dot(
                    x_i8[:, ks * bk : (ks + 1) * bk],
                    w_vmem.at[sl][...],
                    preferred_element_type=jnp.int32,
                )
            acc = acc_i32.astype(jnp.float32) * (xsc * wsc_row)
        else:
            acc = jnp.zeros((block_t, e_dim), dtype=jnp.float32)
            for ks in range(n_k_stages):
                sl = ks & 1
                if ks + 1 < n_k_stages:
                    _start((ks + 1) & 1, ks + 1)
                _wait(sl, ks)
                acc = acc + jax.lax.dot(
                    x_t[:, ks * bk : (ks + 1) * bk],
                    w_vmem.at[sl][...],
                    preferred_element_type=jnp.float32,
                )

        if row_valid_2d is not None:
            acc = jnp.where(row_valid_2d, acc, jnp.float32(0.0))

        probs = jax.nn.sigmoid(acc)
        sel = probs + b_row
        neg = jnp.float32(ROUTER_CLAMP_NEG)
        sel = jnp.where(sel > neg, sel, neg)
        iota = jax.lax.broadcasted_iota(jnp.int32, (block_t, e_dim), 1)
        masked = jnp.finfo(jnp.float32).min

        w_sum = jnp.zeros((block_t,), dtype=jnp.float32)
        w_cols: list[jax.Array] = []
        for j in range(topk):
            m = jnp.max(sel, axis=1, keepdims=True)
            idx = jnp.min(jnp.where(sel == m, iota, jnp.int32(e_dim - 1)), axis=1)
            hit = iota == idx[:, None]
            p_j = jnp.sum(jnp.where(hit, probs, jnp.float32(0.0)), axis=1)
            if row_valid_1d is not None:
                ids_ref[:, j] = jnp.where(row_valid_1d, idx, jnp.int32(invalid_expert_id))
            else:
                ids_ref[:, j] = idx
            w_cols.append(p_j)
            w_sum = w_sum + p_j
            sel = jnp.where(hit, masked, sel)

        denom = jnp.maximum(w_sum, jnp.float32(1e-12))
        sc_f32 = jnp.float32(route_scale)
        for j in range(topk):
            w_j = (w_cols[j] / denom) * sc_f32
            if row_valid_1d is not None:
                w_j = jnp.where(row_valid_1d, w_j, jnp.float32(0.0))
            w_ref[:, j] = w_j

    w_elem_bytes = 1 if use_int8_rw else 2
    cost_est = pl.CostEstimate(
        flops=int(2 * t_pad * d_dim * e_dim + 10 * t_pad * e_dim * topk),
        transcendentals=int(t_pad * e_dim),
        bytes_accessed=int(n_grid * d_dim * e_dim * w_elem_bytes + t_pad * d_dim * 2 + e_dim * 4 + t_pad * topk * 8),
    )

    in_specs_list = [
        pl.BlockSpec((block_t, d_dim), lambda g, ly, v: (g, 0)),
        pl.BlockSpec(memory_space=pltpu.HBM),
        rb_spec,
    ]
    call_args: list[jax.Array] = [l_arr, v_smem, x_in, rw_in, rb_in]
    if use_int8_rw:
        assert wsc_in is not None
        in_specs_list.append(rb_spec)
        call_args.append(wsc_in)

    ids_out, w_out = pl.pallas_call(
        _kfn,
        out_shape=[
            jax.ShapeDtypeStruct((t_pad, topk), jnp.int32),
            jax.ShapeDtypeStruct((t_pad, topk), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n_grid,),
            in_specs=in_specs_list,
            out_specs=[
                pl.BlockSpec((block_t, topk), lambda g, ly, v: (g, 0)),
                pl.BlockSpec((block_t, topk), lambda g, ly, v: (g, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((2, bk, e_dim), jnp.int8 if use_int8_rw else jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",), interpret=is_interp),
        interpret=interpret,
        cost_estimate=cost_est,
        name="inkling2_v5p_fused_router_matmul_topk_i8" if use_int8_rw else "inkling2_v5p_fused_router_matmul_topk",
    )(*call_args)

    if pad_t > 0:
        return ids_out[:t_orig], w_out[:t_orig]
    return ids_out, w_out


# ===========================================================================
# 2. O(update) Aliased In-Place Pallas Slot Scatter (`pallas_scatter_slots_v3`)
# ===========================================================================
def _infer_and_validate_slot_axis(
    pool: jax.Array,
    slot_ids: jax.Array,
    vals: jax.Array,
    valid_mask: jax.Array | None,
    slot_axis: int | None,
) -> int:
    if pool.ndim < 2:
        raise ValueError(f"pool must have ndim >= 2, got {pool.shape}")
    if pool.dtype != vals.dtype:
        raise ValueError(
            f"pool.dtype ({pool.dtype}) != vals.dtype ({vals.dtype}); dtype views must not "
            "materialize pool-sized copies in XLA"
        )
    if slot_ids.ndim != 1:
        raise ValueError(f"slot_ids must be 1D (U,), got {slot_ids.shape}")
    u = int(slot_ids.shape[0])
    if valid_mask is not None and valid_mask.shape != (u,):
        raise ValueError(f"Expected valid_mask shape ({u},), got {valid_mask.shape}")

    if slot_axis is None:
        if vals.shape == (u,) + pool.shape[1:]:
            slot_axis = 0
        elif pool.ndim >= 3 and vals.shape == (pool.shape[0], u) + pool.shape[2:]:
            slot_axis = 1
        else:
            raise ValueError(
                f"Cannot infer slot_axis (0 or 1) from pool.shape={pool.shape}, "
                f"slot_ids.shape={slot_ids.shape}, vals.shape={vals.shape}"
            )

    if slot_axis == 0:
        expected = (u,) + pool.shape[1:]
    elif slot_axis == 1:
        if pool.ndim < 3:
            raise ValueError(f"slot_axis=1 requires pool.ndim >= 3, got {pool.shape}")
        expected = (pool.shape[0], u) + pool.shape[2:]
    else:
        raise ValueError(f"slot_axis must be 0 or 1, got {slot_axis}")

    if vals.shape != expected:
        raise ValueError(
            f"Expected vals.shape={expected} for pool.shape={pool.shape} and slot_axis={slot_axis}, "
            f"got {vals.shape}"
        )
    return slot_axis


def scatter_slots_jax_v3(
    pool: jax.Array,
    slot_ids: jax.Array,
    vals: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    slot_axis: int | None = None,
) -> jax.Array:
    """Pure-JAX slot scatter with zero invalid-slot clobbering and deterministic last-valid wins."""
    ax = _infer_and_validate_slot_axis(pool, slot_ids, vals, valid_mask, slot_axis)
    u = int(slot_ids.shape[0])
    if u == 0:
        return pool

    num_slots = int(pool.shape[ax])
    s_i32 = slot_ids.astype(jnp.int32)
    v_bool = (
        jnp.ones((u,), dtype=jnp.bool_)
        if valid_mask is None
        else valid_mask.astype(jnp.bool_)
    )
    in_bounds = (s_i32 >= 0) & (s_i32 < num_slots)
    eff_valid = _dedup_last_valid_mask(s_i32, v_bool & in_bounds)
    safe_s = jnp.where(eff_valid, s_i32, jnp.int32(num_slots))

    if ax == 0:
        return pool.at[safe_s].set(vals, mode="drop")
    return pool.at[:, safe_s].set(vals, mode="drop")


def _scatter_slots_pallas_whole_tile(
    pool: jax.Array,
    s_i32: jax.Array,
    vals: jax.Array,
    v_i32: jax.Array,
    *,
    slot_axis: int,
    interpret: bool,
) -> jax.Array:
    """`len(tail) >= 2`: `slot_axis` sits outside the 2 tiled dims -> direct whole-slot HBM DMA."""
    u = int(s_i32.shape[0])
    tail_shape = pool.shape[slot_axis + 1 :]

    if slot_axis == 0:
        def _kern_ax0(s_ref, v_ref, vals_hbm, _pool_in, pool_out, vmem_buf, sem):
            i = pl.program_id(0)

            @pl.when(v_ref[i] != 0)
            def _dma():
                slot = s_ref[i]
                c_in = pltpu.make_async_copy(vals_hbm.at[i], vmem_buf, sem.at[0])
                c_in.start()
                c_in.wait()
                c_out = pltpu.make_async_copy(vmem_buf, pool_out.at[slot], sem.at[1])
                c_out.start()
                c_out.wait()

        return pl.pallas_call(
            _kern_ax0,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(u,),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                scratch_shapes=[
                    pltpu.VMEM(tail_shape, pool.dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
            input_output_aliases={3: 0},
            compiler_params=_mosaic_cparams(("arbitrary",), interpret=interpret),
            interpret=interpret,
        )(s_i32, v_i32, vals, pool)

    num_layers = int(pool.shape[0])

    def _kern_ax1(s_ref, v_ref, vals_hbm, _pool_in, pool_out, vmem_buf, sem):
        l = pl.program_id(0)
        i = pl.program_id(1)

        @pl.when(v_ref[i] != 0)
        def _dma():
            slot = s_ref[i]
            c_in = pltpu.make_async_copy(vals_hbm.at[l, i], vmem_buf, sem.at[0])
            c_in.start()
            c_in.wait()
            c_out = pltpu.make_async_copy(vmem_buf, pool_out.at[l, slot], sem.at[1])
            c_out.start()
            c_out.wait()

    return pl.pallas_call(
        _kern_ax1,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(num_layers, u),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM(tail_shape, pool.dtype),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={3: 0},
        compiler_params=_mosaic_cparams(("parallel", "arbitrary"), interpret=interpret),
        interpret=interpret,
    )(s_i32, v_i32, vals, pool)


def _scatter_slots_pallas_sublane_rmw(
    pool: jax.Array,
    s_i32: jax.Array,
    vals: jax.Array,
    v_i32: jax.Array,
    *,
    slot_axis: int,
    interpret: bool,
) -> jax.Array:
    """`len(tail) == 1`: `slot_axis` lands on the second-minor dim -> 8-sublane RMW tile DMA."""
    u = int(s_i32.shape[0])
    num_slots = int(pool.shape[slot_axis])
    width = int(pool.shape[-1])
    tr = num_slots if num_slots < TPU_SUBLANES else TPU_SUBLANES
    if num_slots >= TPU_SUBLANES and num_slots % TPU_SUBLANES != 0:
        raise ValueError(
            f"2D/3D sublane-tiled pool num_slots={num_slots} must be < {TPU_SUBLANES} or "
            f"divisible by {TPU_SUBLANES} so RMW tiles stay in-bounds of the aliased HBM pool"
        )
    if width >= TPU_LANES and width % TPU_LANES != 0:
        raise ValueError(
            f"Trailing width={width} must be < {TPU_LANES} or divisible by {TPU_LANES} for TPU DMA"
        )

    u_pad = max(tr, ((u + tr - 1) // tr) * tr)
    if u_pad > u:
        if slot_axis == 0:
            vals_in = jnp.pad(vals, ((0, u_pad - u), (0, 0)))
        else:
            vals_in = jnp.pad(vals, ((0, 0), (0, u_pad - u), (0, 0)))
    else:
        vals_in = vals

    upcast_int = _is_sub32_int_dtype(pool.dtype)

    if slot_axis == 0:
        def _kern_2d(s_ref, v_ref, vals_hbm, _pool_in, pool_out, dst_vmem, src_vmem, sem):
            i = pl.program_id(0)

            @pl.when(v_ref[i] != 0)
            def _rmw():
                slot = s_ref[i]
                dst_base = 0 if num_slots < TPU_SUBLANES else (slot // tr) * tr
                dst_in = slot - dst_base
                src_base = (i // tr) * tr
                src_in = i - src_base

                c_dst = pltpu.make_async_copy(
                    pool_out.at[pl.ds(dst_base, tr), :], dst_vmem, sem.at[0]
                )
                c_src = pltpu.make_async_copy(
                    vals_hbm.at[pl.ds(src_base, tr), :], src_vmem, sem.at[1]
                )
                c_dst.start()
                c_src.start()
                c_dst.wait()
                c_src.wait()

                rows = jax.lax.broadcasted_iota(jnp.int32, (tr, width), 0)
                if upcast_int:
                    src_arr = src_vmem[...].astype(jnp.int32)
                    picked = jnp.sum(jnp.where(rows == src_in, src_arr, 0), axis=0, keepdims=True)
                    old_arr = dst_vmem[...].astype(jnp.int32)
                    dst_vmem[...] = jnp.where(rows == dst_in, picked, old_arr).astype(pool.dtype)
                elif pool.dtype == jnp.bfloat16:
                    src_arr = src_vmem[...].astype(jnp.float32)
                    picked = jnp.sum(jnp.where(rows == src_in, src_arr, 0.0), axis=0, keepdims=True)
                    dst_vmem[...] = jnp.where(
                        rows == dst_in, picked.astype(jnp.bfloat16), dst_vmem[...]
                    )
                else:
                    src_arr = src_vmem[...]
                    picked = jnp.sum(jnp.where(rows == src_in, src_arr, 0), axis=0, keepdims=True)
                    dst_vmem[...] = jnp.where(rows == dst_in, picked, dst_vmem[...])

                c_wr = pltpu.make_async_copy(
                    dst_vmem, pool_out.at[pl.ds(dst_base, tr), :], sem.at[2]
                )
                c_wr.start()
                c_wr.wait()

        return pl.pallas_call(
            _kern_2d,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(u,),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                scratch_shapes=[
                    pltpu.VMEM((tr, width), pool.dtype),
                    pltpu.VMEM((tr, width), pool.dtype),
                    pltpu.SemaphoreType.DMA((3,)),
                ],
            ),
            out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
            input_output_aliases={3: 0},
            compiler_params=_mosaic_cparams(("arbitrary",), interpret=interpret),
            interpret=interpret,
        )(s_i32, v_i32, vals_in, pool)

    num_layers = int(pool.shape[0])

    def _kern_3d_ax1(s_ref, v_ref, vals_hbm, _pool_in, pool_out, dst_vmem, src_vmem, sem):
        l = pl.program_id(0)
        i = pl.program_id(1)

        @pl.when(v_ref[i] != 0)
        def _rmw():
            slot = s_ref[i]
            dst_base = 0 if num_slots < TPU_SUBLANES else (slot // tr) * tr
            dst_in = slot - dst_base
            src_base = (i // tr) * tr
            src_in = i - src_base

            c_dst = pltpu.make_async_copy(
                pool_out.at[l, pl.ds(dst_base, tr), :], dst_vmem, sem.at[0]
            )
            c_src = pltpu.make_async_copy(
                vals_hbm.at[l, pl.ds(src_base, tr), :], src_vmem, sem.at[1]
            )
            c_dst.start()
            c_src.start()
            c_dst.wait()
            c_src.wait()

            rows = jax.lax.broadcasted_iota(jnp.int32, (tr, width), 0)
            if upcast_int:
                src_arr = src_vmem[...].astype(jnp.int32)
                picked = jnp.sum(jnp.where(rows == src_in, src_arr, 0), axis=0, keepdims=True)
                old_arr = dst_vmem[...].astype(jnp.int32)
                dst_vmem[...] = jnp.where(rows == dst_in, picked, old_arr).astype(pool.dtype)
            elif pool.dtype == jnp.bfloat16:
                src_arr = src_vmem[...].astype(jnp.float32)
                picked = jnp.sum(jnp.where(rows == src_in, src_arr, 0.0), axis=0, keepdims=True)
                dst_vmem[...] = jnp.where(
                    rows == dst_in, picked.astype(jnp.bfloat16), dst_vmem[...]
                )
            else:
                src_arr = src_vmem[...]
                picked = jnp.sum(jnp.where(rows == src_in, src_arr, 0), axis=0, keepdims=True)
                dst_vmem[...] = jnp.where(rows == dst_in, picked, dst_vmem[...])

            c_wr = pltpu.make_async_copy(
                dst_vmem, pool_out.at[l, pl.ds(dst_base, tr), :], sem.at[2]
            )
            c_wr.start()
            c_wr.wait()

    return pl.pallas_call(
        _kern_3d_ax1,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(num_layers, u),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((tr, width), pool.dtype),
                pltpu.VMEM((tr, width), pool.dtype),
                pltpu.SemaphoreType.DMA((3,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={3: 0},
        compiler_params=_mosaic_cparams(("parallel", "arbitrary"), interpret=interpret),
        interpret=interpret,
    )(s_i32, v_i32, vals_in, pool)


def scatter_slots_pallas_v3(
    pool: jax.Array,
    slot_ids: jax.Array,
    vals: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    slot_axis: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Explicit Pallas TPU aliased in-place slot updater (`@pl.when` conditional async DMA)."""
    ax = _infer_and_validate_slot_axis(pool, slot_ids, vals, valid_mask, slot_axis)
    u = int(slot_ids.shape[0])
    if u == 0:
        return pool

    num_slots = int(pool.shape[ax])
    s_i32 = slot_ids.astype(jnp.int32)
    in_bounds = (s_i32 >= 0) & (s_i32 < num_slots)
    if valid_mask is None:
        v_bool = in_bounds
    else:
        v_bool = valid_mask.astype(jnp.bool_) & in_bounds
    v_i32 = v_bool.astype(jnp.int32)
    safe_s = jnp.where(v_bool, s_i32, jnp.int32(0))

    tail_ndim = pool.ndim - (ax + 1)
    if tail_ndim >= 2:
        return _scatter_slots_pallas_whole_tile(
            pool, safe_s, vals, v_i32, slot_axis=ax, interpret=interpret
        )
    return _scatter_slots_pallas_sublane_rmw(
        pool, safe_s, vals, v_i32, slot_axis=ax, interpret=interpret
    )


def pallas_scatter_slots_v3(
    pool: jax.Array,
    slot_ids: jax.Array,
    vals: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    slot_axis: int | None = None,
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Aliased O(update) in-place slot scatter along `slot_axis=0` or `slot_axis=1`.

    Uses `pltpu.make_async_copy` inside `@pl.when(is_valid)` with `input_output_aliases` so
    masked-out entries perform ZERO HBM reads or writes, untouched slots remain in HBM without
    pool-sized copies, and duplicate valid indices resolve deterministically (last valid wins).
    """
    if _should_use_pallas(use_pallas, interpret):
        return scatter_slots_pallas_v3(
            pool,
            slot_ids,
            vals,
            valid_mask,
            slot_axis=slot_axis,
            interpret=interpret,
        )
    return scatter_slots_jax_v3(
        pool,
        slot_ids,
        vals,
        valid_mask,
        slot_axis=slot_axis,
    )


# ===========================================================================
# 3. Tile-Aligned ShortConv State Padding & In-Place Slot Updater
# ===========================================================================
def pad_shortconv_state_v3(
    conv_state: jax.Array,
    *,
    padded_win: int = 4,
) -> jax.Array:
    """Pad ShortConv lag axis (`-2`, length 3) up to a power-of-two (`4` or `8`) for zero-relayout TPU DMA.

    On TPU `v5p`, `(48, max_slots, 3, C)` has non-power-of-two second-minor dim `3`, causing XLA
    buffer assignment to emit a pool-sized layout conversion around Pallas calls. Padding axis `-2`
    to `4` (or `8`) keeps standard descending layout with `~130 KB` temp regardless of `max_slots`.
    """
    if conv_state.ndim < 2:
        raise ValueError(f"conv_state must have ndim >= 2, got {conv_state.shape}")
    if padded_win not in (4, 8):
        raise ValueError(f"padded_win must be 4 or 8 for TPU sublane/layout alignment, got {padded_win}")
    cur_w = int(conv_state.shape[-2])
    if cur_w == padded_win:
        return conv_state
    if cur_w > padded_win:
        raise ValueError(
            f"conv_state window axis ({cur_w}) exceeds padded_win={padded_win}"
        )
    pad_spec = [(0, 0)] * (conv_state.ndim - 2) + [(0, padded_win - cur_w), (0, 0)]
    return jnp.pad(conv_state, pad_spec)


def unpad_shortconv_state_v3(
    conv_state: jax.Array,
    *,
    win_len: int = 3,
) -> jax.Array:
    """Slice the active `win_len` (`3`) lag taps from a padded `(..., 4/8, C)` ShortConv state."""
    if conv_state.ndim < 2 or int(conv_state.shape[-2]) < win_len:
        raise ValueError(
            f"Expected conv_state with axis -2 >= {win_len}, got {conv_state.shape}"
        )
    return conv_state[..., :win_len, :]


def _update_shortconv_slots_jax_v3(
    conv_pool: jax.Array,
    slot_ids: jax.Array,
    new_conv: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    n_accepts: jax.Array | None = None,
) -> jax.Array:
    slot_ax = 0 if conv_pool.ndim == 3 else 1
    w_pool = int(conv_pool.shape[-2])
    bsz = int(slot_ids.shape[0])

    if n_accepts is not None:
        win_total = int(new_conv.shape[-2])
        safe_acc = jnp.clip(n_accepts.astype(jnp.int32), 0, win_total - 3)
        offs = safe_acc[:, None] + jnp.arange(3, dtype=jnp.int32)[None, :]
        b_idx = jnp.arange(bsz, dtype=jnp.int32)[:, None]
        picked = new_conv[b_idx, offs, :] if slot_ax == 0 else new_conv[:, b_idx, offs, :]
    else:
        picked = new_conv

    w_upd = int(picked.shape[-2])
    if w_upd < w_pool:
        pad_spec = [(0, 0)] * (picked.ndim - 2) + [(0, w_pool - w_upd), (0, 0)]
        vals_aligned = jnp.pad(picked.astype(conv_pool.dtype), pad_spec)
    else:
        vals_aligned = picked.astype(conv_pool.dtype)

    return scatter_slots_jax_v3(
        conv_pool, slot_ids, vals_aligned, valid_mask, slot_axis=slot_ax
    )


def _update_shortconv_slots_pallas_v3(
    conv_pool: jax.Array,
    slot_ids: jax.Array,
    new_conv: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    n_accepts: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """VMEM-fused ShortConv slot updater: slices `n_accepts` + pads `3 -> W_pool` in VMEM (zero XLA gather/pad)."""
    is_3d = conv_pool.ndim == 3
    slot_ax = 0 if is_3d else 1
    bsz = int(slot_ids.shape[0])
    if bsz == 0:
        return conv_pool

    w_pool = int(conv_pool.shape[-2])
    w_in = int(new_conv.shape[-2])
    chans = int(conv_pool.shape[-1])
    active_taps = 3 if n_accepts is not None else min(w_in, w_pool)

    # Fast exact whole-tile path when shapes already match and no n_accepts slicing is needed.
    if n_accepts is None and w_in == w_pool and new_conv.dtype == conv_pool.dtype:
        return scatter_slots_pallas_v3(
            conv_pool, slot_ids, new_conv, valid_mask, slot_axis=slot_ax, interpret=interpret
        )

    num_slots = int(conv_pool.shape[slot_ax])
    s_i32 = slot_ids.astype(jnp.int32)
    in_bounds = (s_i32 >= 0) & (s_i32 < num_slots)
    v_bool = in_bounds if valid_mask is None else (valid_mask.astype(jnp.bool_) & in_bounds)
    v_i32 = v_bool.astype(jnp.int32)
    safe_s = jnp.where(v_bool, s_i32, jnp.int32(0))
    if n_accepts is None:
        acc_i32 = jnp.zeros((bsz,), dtype=jnp.int32)
    else:
        acc_i32 = jnp.clip(n_accepts.astype(jnp.int32), 0, w_in - active_taps)

    nc_in = new_conv.astype(conv_pool.dtype) if new_conv.dtype != conv_pool.dtype else new_conv

    def _pack_vmem(src_vmem, dst_vmem, start_off):
        src_f32 = src_vmem[...].astype(jnp.float32)
        src_rows = jax.lax.broadcasted_iota(jnp.int32, (w_in, chans), 0)
        dst_rows = jax.lax.broadcasted_iota(jnp.int32, (w_pool, chans), 0)
        out_f32 = jnp.zeros((w_pool, chans), dtype=jnp.float32)
        for k in range(active_taps):
            tap_k = jnp.sum(
                jnp.where(src_rows == (start_off + k), src_f32, 0.0),
                axis=0,
                keepdims=True,
            )
            out_f32 = jnp.where(dst_rows == k, tap_k, out_f32)
        dst_vmem[...] = out_f32.astype(conv_pool.dtype)

    if is_3d:
        def _kern_3d(s_ref, v_ref, acc_ref, nc_hbm, _pool_in, pool_out, src_vmem, dst_vmem, sem):
            b = pl.program_id(0)

            @pl.when(v_ref[b] != 0)
            def _go():
                slot = s_ref[b]
                c_in = pltpu.make_async_copy(nc_hbm.at[b], src_vmem, sem.at[0])
                c_in.start()
                c_in.wait()
                _pack_vmem(src_vmem, dst_vmem, acc_ref[b])
                c_out = pltpu.make_async_copy(dst_vmem, pool_out.at[slot], sem.at[1])
                c_out.start()
                c_out.wait()

        return pl.pallas_call(
            _kern_3d,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(bsz,),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                scratch_shapes=[
                    pltpu.VMEM((w_in, chans), conv_pool.dtype),
                    pltpu.VMEM((w_pool, chans), conv_pool.dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            out_shape=jax.ShapeDtypeStruct(conv_pool.shape, conv_pool.dtype),
            input_output_aliases={4: 0},
            compiler_params=_mosaic_cparams(("arbitrary",), interpret=interpret),
            interpret=interpret,
        )(safe_s, v_i32, acc_i32, nc_in, conv_pool)

    num_layers = int(conv_pool.shape[0])

    def _kern_4d(s_ref, v_ref, acc_ref, nc_hbm, _pool_in, pool_out, src_vmem, dst_vmem, sem):
        l = pl.program_id(0)
        b = pl.program_id(1)

        @pl.when(v_ref[b] != 0)
        def _go():
            slot = s_ref[b]
            c_in = pltpu.make_async_copy(nc_hbm.at[l, b], src_vmem, sem.at[0])
            c_in.start()
            c_in.wait()
            _pack_vmem(src_vmem, dst_vmem, acc_ref[b])
            c_out = pltpu.make_async_copy(dst_vmem, pool_out.at[l, slot], sem.at[1])
            c_out.start()
            c_out.wait()

    return pl.pallas_call(
        _kern_4d,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(num_layers, bsz),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((w_in, chans), conv_pool.dtype),
                pltpu.VMEM((w_pool, chans), conv_pool.dtype),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(conv_pool.shape, conv_pool.dtype),
        input_output_aliases={4: 0},
        compiler_params=_mosaic_cparams(("parallel", "arbitrary"), interpret=interpret),
        interpret=interpret,
    )(safe_s, v_i32, acc_i32, nc_in, conv_pool)


def update_shortconv_slots_v3(
    conv_pool: jax.Array,
    slot_ids: jax.Array,
    new_conv: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    n_accepts: jax.Array | None = None,
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """In-place ShortConv state slot update for `(L, max_slots, 3|4|8, C)` (or 3D `(max_slots, 3|4|8, C)`).

    Supports both:
      - Direct 3-tap (or pre-padded) updates: `new_conv` of shape `(L, B, 3|W_pool, C)`.
      - Speculative DSpark verify-8 windows: `new_conv` of shape `(L, B, 3 + Q, C)` with per-batch
        `n_accepts: (B,) int32`, slicing `[n_accepts[b] : n_accepts[b] + 3]` inside VMEM before DMA.
    """
    if conv_pool.ndim not in (3, 4):
        raise ValueError(
            f"Expected 3D (max_slots, W, C) or 4D (L, max_slots, W, C) conv_pool, got {conv_pool.shape}"
        )
    slot_ax = 0 if conv_pool.ndim == 3 else 1
    w_pool = int(conv_pool.shape[-2])
    chans = int(conv_pool.shape[-1])
    bsz = int(slot_ids.shape[0])

    if new_conv.ndim != conv_pool.ndim or int(new_conv.shape[-1]) != chans:
        raise ValueError(
            f"Incompatible new_conv shape {new_conv.shape} for conv_pool shape {conv_pool.shape}"
        )
    if slot_ax == 1 and int(new_conv.shape[0]) != int(conv_pool.shape[0]):
        raise ValueError(
            f"Layer count mismatch: conv_pool has L={conv_pool.shape[0]}, new_conv has L={new_conv.shape[0]}"
        )
    if int(new_conv.shape[slot_ax]) != bsz:
        raise ValueError(
            f"Batch size mismatch: slot_ids has B={bsz}, new_conv axis {slot_ax} has {new_conv.shape[slot_ax]}"
        )

    w_upd = int(new_conv.shape[-2])
    if n_accepts is not None:
        if n_accepts.shape != (bsz,):
            raise ValueError(f"Expected n_accepts shape ({bsz},), got {n_accepts.shape}")
        if w_upd < 3:
            raise ValueError(
                f"n_accepts window slicing requires new_conv.shape[-2] >= 3, got {new_conv.shape}"
            )
    elif w_upd > w_pool:
        raise ValueError(
            f"new_conv window length ({w_upd}) exceeds conv_pool window length ({w_pool}); "
            "pass n_accepts to slice a (3 + Q) speculative window"
        )

    if _should_use_pallas(use_pallas, interpret):
        return _update_shortconv_slots_pallas_v3(
            conv_pool,
            slot_ids,
            new_conv,
            valid_mask,
            n_accepts=n_accepts,
            interpret=interpret,
        )
    return _update_shortconv_slots_jax_v3(
        conv_pool,
        slot_ids,
        new_conv,
        valid_mask,
        n_accepts=n_accepts,
    )


# ===========================================================================
# 4. O(update) Aliased In-Place SWA Ring Updater (`update_swa_ring_v3`)
# ===========================================================================
def _normalize_swa_inputs(
    swa_k_ring: jax.Array,
    swa_v_ring: jax.Array,
    swa_k_sc: jax.Array,
    swa_v_sc: jax.Array,
    k_new_q: jax.Array,
    v_new_q: jax.Array,
    k_new_sc: jax.Array,
    v_new_sc: jax.Array,
    slot_ids: jax.Array,
    q_positions: jax.Array,
    valid_mask: jax.Array | None,
    swa_ring_pos: jax.Array | None,
    ring_idx: jax.Array | None,
):
    is_4d = swa_k_ring.ndim == 4
    if not is_4d and swa_k_ring.ndim != 5:
        raise ValueError(
            f"Expected 4D (S, H, R, D) or 5D (L, S, H, R, D) swa_k_ring, got {swa_k_ring.shape}"
        )
    if swa_v_ring.shape != swa_k_ring.shape:
        raise ValueError(f"swa_v_ring shape {swa_v_ring.shape} != swa_k_ring shape {swa_k_ring.shape}")

    if is_4d:
        swa_k_ring = swa_k_ring[None, ...]
        swa_v_ring = swa_v_ring[None, ...]
        swa_k_sc = swa_k_sc[None, ...]
        swa_v_sc = swa_v_sc[None, ...]
        k_new_q = k_new_q[None, ...]
        v_new_q = v_new_q[None, ...]
        k_new_sc = k_new_sc[None, ...]
        v_new_sc = v_new_sc[None, ...]

    n_layers, max_slots, h_kv, ring_size, head_dim = swa_k_ring.shape
    if swa_k_sc.shape != (n_layers, max_slots, h_kv, ring_size) or swa_v_sc.shape != swa_k_sc.shape:
        raise ValueError(
            f"Expected swa_k_sc/swa_v_sc shape {(n_layers, max_slots, h_kv, ring_size)}, "
            f"got {swa_k_sc.shape} / {swa_v_sc.shape}"
        )

    if q_positions.ndim == 1:
        q_pos_2d = q_positions[:, None]
    elif q_positions.ndim == 2:
        q_pos_2d = q_positions
    else:
        raise ValueError(f"Expected q_positions of shape (B, Q) or (B,), got {q_positions.shape}")

    bsz, q_len = int(q_pos_2d.shape[0]), int(q_pos_2d.shape[1])
    if slot_ids.shape != (bsz,):
        raise ValueError(f"Expected slot_ids of shape ({bsz},), got {slot_ids.shape}")

    exp_kv_new = (n_layers, bsz, h_kv, q_len, head_dim)
    exp_sc_new = (n_layers, bsz, h_kv, q_len)
    if k_new_q.shape != exp_kv_new or v_new_q.shape != exp_kv_new:
        raise ValueError(
            f"Expected k_new_q/v_new_q shape {exp_kv_new}, got {k_new_q.shape} / {v_new_q.shape}"
        )
    if k_new_sc.shape != exp_sc_new or v_new_sc.shape != exp_sc_new:
        raise ValueError(
            f"Expected k_new_sc/v_new_sc shape {exp_sc_new}, got {k_new_sc.shape} / {v_new_sc.shape}"
        )

    if ring_idx is None:
        r_idx_2d = jnp.mod(q_pos_2d.astype(jnp.int32), ring_size)
    else:
        r_idx_2d = ring_idx[:, None] if ring_idx.ndim == 1 else ring_idx
        if r_idx_2d.shape != (bsz, q_len):
            raise ValueError(f"Expected ring_idx shape {(bsz, q_len)}, got {ring_idx.shape}")
        r_idx_2d = r_idx_2d.astype(jnp.int32)

    if valid_mask is None:
        v_2d = jnp.ones((bsz, q_len), dtype=jnp.bool_)
    elif valid_mask.shape == (bsz,):
        v_2d = jnp.broadcast_to(valid_mask.astype(jnp.bool_)[:, None], (bsz, q_len))
    elif valid_mask.shape == (bsz, q_len):
        v_2d = valid_mask.astype(jnp.bool_)
    else:
        raise ValueError(
            f"Expected valid_mask shape ({bsz},) or {(bsz, q_len)}, got {valid_mask.shape}"
        )

    if swa_ring_pos is not None and swa_ring_pos.shape != (max_slots, ring_size):
        raise ValueError(
            f"Expected swa_ring_pos shape {(max_slots, ring_size)}, got {swa_ring_pos.shape}"
        )

    return (
        is_4d,
        swa_k_ring,
        swa_v_ring,
        swa_k_sc,
        swa_v_sc,
        k_new_q.astype(swa_k_ring.dtype),
        v_new_q.astype(swa_v_ring.dtype),
        k_new_sc.astype(swa_k_sc.dtype),
        v_new_sc.astype(swa_v_sc.dtype),
        q_pos_2d.astype(jnp.int32),
        r_idx_2d,
        v_2d,
    )


def update_swa_ring_jax_v3(
    swa_k_ring: jax.Array,
    swa_v_ring: jax.Array,
    swa_k_sc: jax.Array,
    swa_v_sc: jax.Array,
    k_new_q: jax.Array,
    v_new_q: jax.Array,
    k_new_sc: jax.Array,
    v_new_sc: jax.Array,
    slot_ids: jax.Array,
    q_positions: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    swa_ring_pos: jax.Array | None = None,
    ring_idx: jax.Array | None = None,
):
    """Pure-JAX SWA ring updater with zero invalid clobbering and deterministic last-valid wins."""
    (
        is_4d,
        kr,
        vr,
        ks,
        vs,
        kq,
        vq,
        ksc,
        vsc,
        q_pos_2d,
        r_idx_2d,
        v_2d,
    ) = _normalize_swa_inputs(
        swa_k_ring,
        swa_v_ring,
        swa_k_sc,
        swa_v_sc,
        k_new_q,
        v_new_q,
        k_new_sc,
        v_new_sc,
        slot_ids,
        q_positions,
        valid_mask,
        swa_ring_pos,
        ring_idx,
    )
    n_layers, max_slots, h_kv, ring_size, head_dim = kr.shape
    bsz, q_len = q_pos_2d.shape
    u = bsz * q_len
    if u == 0:
        outs = (kr[0], vr[0], ks[0], vs[0]) if is_4d else (kr, vr, ks, vs)
        return (*outs, swa_ring_pos) if swa_ring_pos is not None else outs

    flat_slot = jnp.repeat(slot_ids.astype(jnp.int32), q_len)  # (U,)
    flat_ring = r_idx_2d.reshape(u)
    flat_pos = q_pos_2d.reshape(u)
    in_bounds = (
        (flat_slot >= 0)
        & (flat_slot < max_slots)
        & (flat_ring >= 0)
        & (flat_ring < ring_size)
    )
    flat_valid = v_2d.reshape(u) & in_bounds
    keys = flat_slot * ring_size + flat_ring
    eff_valid = _dedup_last_valid_mask(keys, flat_valid)
    safe_slot = jnp.where(eff_valid, flat_slot, jnp.int32(max_slots))

    # Flatten (L, B, H, Q, D) -> (L, U, H, D) so each u = b*Q + q maps cleanly.
    kq_flat = kq.transpose(0, 1, 3, 2, 4).reshape(n_layers, u, h_kv, head_dim)
    vq_flat = vq.transpose(0, 1, 3, 2, 4).reshape(n_layers, u, h_kv, head_dim)
    ksc_flat = ksc.transpose(0, 1, 3, 2).reshape(n_layers, u, h_kv)
    vsc_flat = vsc.transpose(0, 1, 3, 2).reshape(n_layers, u, h_kv)

    l_idx = jnp.arange(n_layers, dtype=jnp.int32)[:, None, None]
    h_idx = jnp.arange(h_kv, dtype=jnp.int32)[None, None, :]
    s_idx = safe_slot[None, :, None]
    r_idx_b = flat_ring[None, :, None]

    new_kr = kr.at[l_idx, s_idx, h_idx, r_idx_b, :].set(kq_flat, mode="drop")
    new_vr = vr.at[l_idx, s_idx, h_idx, r_idx_b, :].set(vq_flat, mode="drop")
    new_ks = ks.at[l_idx, s_idx, h_idx, r_idx_b].set(ksc_flat, mode="drop")
    new_vs = vs.at[l_idx, s_idx, h_idx, r_idx_b].set(vsc_flat, mode="drop")

    if is_4d:
        new_kr, new_vr, new_ks, new_vs = new_kr[0], new_vr[0], new_ks[0], new_vs[0]

    if swa_ring_pos is not None:
        new_rp = swa_ring_pos.at[safe_slot, flat_ring].set(flat_pos, mode="drop")
        return new_kr, new_vr, new_ks, new_vs, new_rp
    return new_kr, new_vr, new_ks, new_vs


def update_swa_ring_pallas_v3(
    swa_k_ring: jax.Array,
    swa_v_ring: jax.Array,
    swa_k_sc: jax.Array,
    swa_v_sc: jax.Array,
    k_new_q: jax.Array,
    v_new_q: jax.Array,
    k_new_sc: jax.Array,
    v_new_sc: jax.Array,
    slot_ids: jax.Array,
    q_positions: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    swa_ring_pos: jax.Array | None = None,
    ring_idx: jax.Array | None = None,
    interpret: bool = False,
):
    """Single-launch Pallas TPU in-place SWA ring updater (`@pl.when` conditional async DMA)."""
    (
        is_4d,
        kr,
        vr,
        ks,
        vs,
        kq,
        vq,
        ksc,
        vsc,
        q_pos_2d,
        r_idx_2d,
        v_2d,
    ) = _normalize_swa_inputs(
        swa_k_ring,
        swa_v_ring,
        swa_k_sc,
        swa_v_sc,
        k_new_q,
        v_new_q,
        k_new_sc,
        v_new_sc,
        slot_ids,
        q_positions,
        valid_mask,
        swa_ring_pos,
        ring_idx,
    )
    n_layers, max_slots, h_kv, ring_size, head_dim = kr.shape
    bsz, q_len = q_pos_2d.shape
    u = bsz * q_len
    if u == 0:
        outs = (kr[0], vr[0], ks[0], vs[0]) if is_4d else (kr, vr, ks, vs)
        return (*outs, swa_ring_pos) if swa_ring_pos is not None else outs

    tr_dst, tr_src = _tpu_kv_row_tile(kr.dtype, ring_size)
    sc_lanes = ring_size if ring_size < TPU_LANES else TPU_LANES
    if ring_size >= TPU_LANES and ring_size % TPU_LANES != 0:
        raise ValueError(f"ring_size={ring_size} must be < 128 or divisible by 128 for TPU DMA")

    flat_slot = jnp.repeat(slot_ids.astype(jnp.int32), q_len)
    flat_ring = r_idx_2d.reshape(u)
    flat_pos = q_pos_2d.reshape(u)
    in_bounds = (
        (flat_slot >= 0)
        & (flat_slot < max_slots)
        & (flat_ring >= 0)
        & (flat_ring < ring_size)
    )
    v_bool = v_2d.reshape(u) & in_bounds
    v_i32 = v_bool.astype(jnp.int32)
    safe_slot = jnp.where(v_bool, flat_slot, jnp.int32(0))
    safe_ring = jnp.where(v_bool, flat_ring, jnp.int32(0))

    u_pad = max(tr_src, ((u + tr_src - 1) // tr_src) * tr_src)
    # Arrange new KV as (L, H, U_pad, D) so each step reads an aligned (H, tr_src, D) tile.
    kq_in = kq.transpose(0, 2, 1, 3, 4).reshape(n_layers, h_kv, u, head_dim)
    vq_in = vq.transpose(0, 2, 1, 3, 4).reshape(n_layers, h_kv, u, head_dim)
    if u_pad > u:
        kq_in = jnp.pad(kq_in, ((0, 0), (0, 0), (0, u_pad - u), (0, 0)))
        vq_in = jnp.pad(vq_in, ((0, 0), (0, 0), (0, u_pad - u), (0, 0)))

    # Scales (L, U, H) fit in SMEM when small (<= 64 KB total), or we stream (L, H, U_pad_128) from HBM.
    sc_u_pad = max(TPU_LANES, ((u + TPU_LANES - 1) // TPU_LANES) * TPU_LANES)
    ksc_in = ksc.transpose(0, 2, 1, 3).reshape(n_layers, h_kv, u)
    vsc_in = vsc.transpose(0, 2, 1, 3).reshape(n_layers, h_kv, u)
    if sc_u_pad > u:
        ksc_in = jnp.pad(ksc_in, ((0, 0), (0, 0), (0, sc_u_pad - u)))
        vsc_in = jnp.pad(vsc_in, ((0, 0), (0, 0), (0, sc_u_pad - u)))

    kv_upcast = _is_sub32_int_dtype(kr.dtype)

    def _swa_kern(
        slot_ref,
        ring_ref,
        v_ref,
        kq_hbm,
        vq_hbm,
        ksc_hbm,
        vsc_hbm,
        _kr_in,
        _vr_in,
        _ks_in,
        _vs_in,
        kr_out,
        vr_out,
        ks_out,
        vs_out,
        kt_vmem,
        vt_vmem,
        ksrc_vmem,
        vsrc_vmem,
        kst_vmem,
        vst_vmem,
        kssrc_vmem,
        vssrc_vmem,
        sem,
    ):
        l = pl.program_id(0)
        i = pl.program_id(1)

        @pl.when(v_ref[i] != 0)
        def _upd():
            slot = slot_ref[i]
            roff = ring_ref[i]
            t_base = 0 if ring_size < tr_dst else (roff // tr_dst) * tr_dst
            in_tile = roff - t_base
            src_base = (i // tr_src) * tr_src
            src_in = i - src_base

            sc_base = 0 if ring_size < TPU_LANES else (roff // sc_lanes) * sc_lanes
            sc_in = roff - sc_base
            sc_src_base = (i // TPU_LANES) * TPU_LANES
            sc_src_in = i - sc_src_base

            c1 = pltpu.make_async_copy(
                kr_out.at[l, slot, :, pl.ds(t_base, tr_dst), :], kt_vmem, sem.at[0]
            )
            c2 = pltpu.make_async_copy(
                vr_out.at[l, slot, :, pl.ds(t_base, tr_dst), :], vt_vmem, sem.at[1]
            )
            c3 = pltpu.make_async_copy(
                kq_hbm.at[l, :, pl.ds(src_base, tr_src), :], ksrc_vmem, sem.at[2]
            )
            c4 = pltpu.make_async_copy(
                vq_hbm.at[l, :, pl.ds(src_base, tr_src), :], vsrc_vmem, sem.at[3]
            )
            c5 = pltpu.make_async_copy(
                ks_out.at[l, slot, :, pl.ds(sc_base, sc_lanes)], kst_vmem, sem.at[4]
            )
            c6 = pltpu.make_async_copy(
                vs_out.at[l, slot, :, pl.ds(sc_base, sc_lanes)], vst_vmem, sem.at[5]
            )
            c7 = pltpu.make_async_copy(
                ksc_hbm.at[l, :, pl.ds(sc_src_base, TPU_LANES)], kssrc_vmem, sem.at[6]
            )
            c8 = pltpu.make_async_copy(
                vsc_hbm.at[l, :, pl.ds(sc_src_base, TPU_LANES)], vssrc_vmem, sem.at[7]
            )
            for c in (c1, c2, c3, c4, c5, c6, c7, c8):
                c.start()
            for c in (c1, c2, c3, c4, c5, c6, c7, c8):
                c.wait()

            src_rows_3d = jax.lax.broadcasted_iota(jnp.int32, (h_kv, tr_src, head_dim), 1)
            dst_rows_3d = jax.lax.broadcasted_iota(jnp.int32, (h_kv, tr_dst, head_dim), 1)
            if kv_upcast:
                kp = jnp.sum(
                    jnp.where(src_rows_3d == src_in, ksrc_vmem[...].astype(jnp.int32), 0),
                    axis=1,
                    keepdims=True,
                )
                vp = jnp.sum(
                    jnp.where(src_rows_3d == src_in, vsrc_vmem[...].astype(jnp.int32), 0),
                    axis=1,
                    keepdims=True,
                )
                kt_vmem[...] = jnp.where(
                    dst_rows_3d == in_tile, kp, kt_vmem[...].astype(jnp.int32)
                ).astype(kr.dtype)
                vt_vmem[...] = jnp.where(
                    dst_rows_3d == in_tile, vp, vt_vmem[...].astype(jnp.int32)
                ).astype(vr.dtype)
            else:
                kp = jnp.sum(
                    jnp.where(src_rows_3d == src_in, ksrc_vmem[...].astype(jnp.float32), 0.0),
                    axis=1,
                    keepdims=True,
                ).astype(kr.dtype)
                vp = jnp.sum(
                    jnp.where(src_rows_3d == src_in, vsrc_vmem[...].astype(jnp.float32), 0.0),
                    axis=1,
                    keepdims=True,
                ).astype(vr.dtype)
                kt_vmem[...] = jnp.where(dst_rows_3d == in_tile, kp, kt_vmem[...])
                vt_vmem[...] = jnp.where(dst_rows_3d == in_tile, vp, vt_vmem[...])

            src_cols = jax.lax.broadcasted_iota(jnp.int32, (h_kv, TPU_LANES), 1)
            ks_pick = jnp.sum(
                jnp.where(src_cols == sc_src_in, kssrc_vmem[...].astype(jnp.float32), 0.0),
                axis=1,
                keepdims=True,
            ).astype(ks.dtype)
            vs_pick = jnp.sum(
                jnp.where(src_cols == sc_src_in, vssrc_vmem[...].astype(jnp.float32), 0.0),
                axis=1,
                keepdims=True,
            ).astype(vs.dtype)
            dst_cols = jax.lax.broadcasted_iota(jnp.int32, (h_kv, sc_lanes), 1)
            kst_vmem[...] = jnp.where(dst_cols == sc_in, ks_pick, kst_vmem[...])
            vst_vmem[...] = jnp.where(dst_cols == sc_in, vs_pick, vst_vmem[...])

            w1 = pltpu.make_async_copy(
                kt_vmem, kr_out.at[l, slot, :, pl.ds(t_base, tr_dst), :], sem.at[0]
            )
            w2 = pltpu.make_async_copy(
                vt_vmem, vr_out.at[l, slot, :, pl.ds(t_base, tr_dst), :], sem.at[1]
            )
            w3 = pltpu.make_async_copy(
                kst_vmem, ks_out.at[l, slot, :, pl.ds(sc_base, sc_lanes)], sem.at[4]
            )
            w4 = pltpu.make_async_copy(
                vst_vmem, vs_out.at[l, slot, :, pl.ds(sc_base, sc_lanes)], sem.at[5]
            )
            for w in (w1, w2, w3, w4):
                w.start()
            for w in (w1, w2, w3, w4):
                w.wait()

    new_kr, new_vr, new_ks, new_vs = pl.pallas_call(
        _swa_kern,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(n_layers, u),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 8,
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
            scratch_shapes=[
                pltpu.VMEM((h_kv, tr_dst, head_dim), kr.dtype),
                pltpu.VMEM((h_kv, tr_dst, head_dim), vr.dtype),
                pltpu.VMEM((h_kv, tr_src, head_dim), kr.dtype),
                pltpu.VMEM((h_kv, tr_src, head_dim), vr.dtype),
                pltpu.VMEM((h_kv, sc_lanes), ks.dtype),
                pltpu.VMEM((h_kv, sc_lanes), vs.dtype),
                pltpu.VMEM((h_kv, TPU_LANES), ks.dtype),
                pltpu.VMEM((h_kv, TPU_LANES), vs.dtype),
                pltpu.SemaphoreType.DMA((8,)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct(kr.shape, kr.dtype),
            jax.ShapeDtypeStruct(vr.shape, vr.dtype),
            jax.ShapeDtypeStruct(ks.shape, ks.dtype),
            jax.ShapeDtypeStruct(vs.shape, vs.dtype),
        ],
        input_output_aliases={7: 0, 8: 1, 9: 2, 10: 3},
        compiler_params=_mosaic_cparams(("parallel", "arbitrary"), interpret=interpret),
        interpret=interpret,
    )(safe_slot, safe_ring, v_i32, kq_in, vq_in, ksc_in, vsc_in, kr, vr, ks, vs)

    if is_4d:
        new_kr, new_vr, new_ks, new_vs = new_kr[0], new_vr[0], new_ks[0], new_vs[0]

    if swa_ring_pos is not None:
        new_rp = _update_swa_ring_pos_pallas(
            swa_ring_pos, safe_slot, safe_ring, flat_pos, v_i32, interpret=interpret
        )
        return new_kr, new_vr, new_ks, new_vs, new_rp
    return new_kr, new_vr, new_ks, new_vs


def _update_swa_ring_pos_pallas(
    swa_ring_pos: jax.Array,
    safe_slot: jax.Array,
    safe_ring: jax.Array,
    flat_pos: jax.Array,
    v_i32: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """In-place 2D `(max_slots, ring_size) int32` ring-position updater via `(8, sc_lanes)` RMW DMA."""
    max_slots, ring_size = int(swa_ring_pos.shape[0]), int(swa_ring_pos.shape[1])
    u = int(safe_slot.shape[0])
    sr = max_slots if max_slots < TPU_SUBLANES else TPU_SUBLANES
    sc = ring_size if ring_size < TPU_LANES else TPU_LANES
    if max_slots >= TPU_SUBLANES and max_slots % TPU_SUBLANES != 0:
        # Non-8-aligned slot table (e.g. max_slots=24 + dummy slot 0 = 25): swa_ring_pos is only
        # ~100 KB, so exact mode='drop' scatter avoids 2D TPU (8, 128) alignment restrictions.
        v_bool = v_i32 != 0
        eff_v = _dedup_last_valid_mask(safe_slot * ring_size + safe_ring, v_bool)
        drop_s = jnp.where(eff_v, safe_slot, jnp.int32(max_slots))
        return swa_ring_pos.at[drop_s, safe_ring].set(flat_pos, mode="drop")
    if ring_size >= TPU_LANES and ring_size % TPU_LANES != 0:
        raise ValueError(
            f"swa_ring_pos ring_size={ring_size} must be < 128 or divisible by 128 for 2D TPU DMA"
        )

    def _rp_kern(slot_ref, ring_ref, pos_ref, v_ref, _rp_in, rp_out, tile_vmem, sem):
        i = pl.program_id(0)

        @pl.when(v_ref[i] != 0)
        def _upd_rp():
            slot = slot_ref[i]
            roff = ring_ref[i]
            pval = pos_ref[i]
            s_base = 0 if max_slots < TPU_SUBLANES else (slot // sr) * sr
            s_in = slot - s_base
            c_base = 0 if ring_size < TPU_LANES else (roff // sc) * sc
            c_in = roff - c_base

            c_rd = pltpu.make_async_copy(
                rp_out.at[pl.ds(s_base, sr), pl.ds(c_base, sc)], tile_vmem, sem.at[0]
            )
            c_rd.start()
            c_rd.wait()

            r_iota = jax.lax.broadcasted_iota(jnp.int32, (sr, sc), 0)
            c_iota = jax.lax.broadcasted_iota(jnp.int32, (sr, sc), 1)
            hit = (r_iota == s_in) & (c_iota == c_in)
            tile_vmem[...] = jnp.where(hit, pval, tile_vmem[...])

            c_wr = pltpu.make_async_copy(
                tile_vmem, rp_out.at[pl.ds(s_base, sr), pl.ds(c_base, sc)], sem.at[1]
            )
            c_wr.start()
            c_wr.wait()

    return pl.pallas_call(
        _rp_kern,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(u,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((sr, sc), swa_ring_pos.dtype),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(swa_ring_pos.shape, swa_ring_pos.dtype),
        input_output_aliases={4: 0},
        compiler_params=_mosaic_cparams(("arbitrary",), interpret=interpret),
        interpret=interpret,
    )(safe_slot, safe_ring, flat_pos, v_i32, swa_ring_pos)


def update_swa_ring_v3(
    swa_k_ring: jax.Array,
    swa_v_ring: jax.Array,
    swa_k_sc: jax.Array,
    swa_v_sc: jax.Array,
    k_new_q: jax.Array,
    v_new_q: jax.Array,
    k_new_sc: jax.Array,
    v_new_sc: jax.Array,
    slot_ids: jax.Array,
    q_positions: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    swa_ring_pos: jax.Array | None = None,
    ring_idx: jax.Array | None = None,
    use_pallas: bool | None = None,
    interpret: bool = False,
):
    """Aliased O(update) in-place 40-layer SWA 1024-token ring updater (+ optional `swa_ring_pos`)."""
    if _should_use_pallas(use_pallas, interpret):
        return update_swa_ring_pallas_v3(
            swa_k_ring,
            swa_v_ring,
            swa_k_sc,
            swa_v_sc,
            k_new_q,
            v_new_q,
            k_new_sc,
            v_new_sc,
            slot_ids,
            q_positions,
            valid_mask,
            swa_ring_pos=swa_ring_pos,
            ring_idx=ring_idx,
            interpret=interpret,
        )
    return update_swa_ring_jax_v3(
        swa_k_ring,
        swa_v_ring,
        swa_k_sc,
        swa_v_sc,
        k_new_q,
        v_new_q,
        k_new_sc,
        v_new_sc,
        slot_ids,
        q_positions,
        valid_mask,
        swa_ring_pos=swa_ring_pos,
        ring_idx=ring_idx,
    )


# ===========================================================================
# 5. O(update) Aliased In-Place Global Paged KV Updater (`update_global_kv_pages_v3`)
# ===========================================================================
def _normalize_global_kv_inputs(
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    k_new: jax.Array,
    v_new: jax.Array,
    phys_pages: jax.Array,
    page_offsets: jax.Array,
    valid_mask: jax.Array | None,
    k_new_sc: jax.Array | None,
    v_new_sc: jax.Array | None,
):
    is_4d = k_pages.ndim == 4
    if not is_4d and k_pages.ndim != 5:
        raise ValueError(
            f"Expected 4D (NP, H, P, D) or 5D (L, NP, H, P, D) k_pages, got {k_pages.shape}"
        )
    if v_pages.shape != k_pages.shape:
        raise ValueError(f"v_pages shape {v_pages.shape} != k_pages.shape {k_pages.shape}")

    if is_4d:
        kp = k_pages[None, ...]
        vp = v_pages[None, ...]
        ks = k_scales[None, ...]
        vs = v_scales[None, ...]
    else:
        kp, vp, ks, vs = k_pages, v_pages, k_scales, v_scales

    n_layers, num_pages, h_kv, page_size, head_dim = kp.shape
    sc_rows = int(ks.shape[-2])
    sc_w = int(ks.shape[-1])
    valid_sc_shape = (
        ks.shape == (n_layers, num_pages, h_kv, sc_rows, page_size)
        or (page_size == 1024 and sc_rows == 8 and sc_w == 128 and ks.shape == (n_layers, num_pages, h_kv, 8, 128))
    )
    if not valid_sc_shape or vs.shape != ks.shape:
        raise ValueError(
            f"Expected k_scales/v_scales shape {(n_layers, num_pages, h_kv, sc_rows, page_size)} "
            f"(or compact (..., 8, 128) for page_size=1024), got {ks.shape} / {vs.shape}"
        )

    pp_flat = phys_pages.reshape(-1).astype(jnp.int32)
    po_flat = page_offsets.reshape(-1).astype(jnp.int32)
    t_tok = int(pp_flat.shape[0])
    if po_flat.shape != (t_tok,):
        raise ValueError(
            f"phys_pages ({phys_pages.shape}) and page_offsets ({page_offsets.shape}) must have matching size"
        )

    if k_new_sc is None or v_new_sc is None:
        if k_new_sc is not None or v_new_sc is not None:
            raise ValueError("Provide both k_new_sc and v_new_sc, or neither (to quantize k_new/v_new)")
        if is_4d:
            kn_in = k_new.reshape(1, t_tok, h_kv, head_dim)
            vn_in = v_new.reshape(1, t_tok, h_kv, head_dim)
        else:
            kn_in = k_new.reshape(n_layers, t_tok, h_kv, head_dim)
            vn_in = v_new.reshape(n_layers, t_tok, h_kv, head_dim)
        kq, ksc, vq, vsc = quantize_kv_tokens(kn_in, vn_in, dtype=kp.dtype)
    else:
        if is_4d:
            kq = k_new.reshape(1, t_tok, h_kv, head_dim).astype(kp.dtype)
            vq = v_new.reshape(1, t_tok, h_kv, head_dim).astype(vp.dtype)
            ksc = k_new_sc.reshape(1, t_tok, h_kv).astype(ks.dtype)
            vsc = v_new_sc.reshape(1, t_tok, h_kv).astype(vs.dtype)
        else:
            kq = k_new.reshape(n_layers, t_tok, h_kv, head_dim).astype(kp.dtype)
            vq = v_new.reshape(n_layers, t_tok, h_kv, head_dim).astype(vp.dtype)
            ksc = k_new_sc.reshape(n_layers, t_tok, h_kv).astype(ks.dtype)
            vsc = v_new_sc.reshape(n_layers, t_tok, h_kv).astype(vs.dtype)

    if valid_mask is None:
        v_flat = jnp.ones((t_tok,), dtype=jnp.bool_)
    elif valid_mask.size == t_tok:
        v_flat = valid_mask.reshape(t_tok).astype(jnp.bool_)
    elif phys_pages.ndim == 2 and valid_mask.shape == (phys_pages.shape[0],):
        v_flat = jnp.repeat(valid_mask.astype(jnp.bool_), phys_pages.shape[1])
    else:
        raise ValueError(
            f"Incompatible valid_mask shape {valid_mask.shape} for {t_tok} tokens ({phys_pages.shape})"
        )

    return is_4d, kp, vp, ks, vs, kq, vq, ksc, vsc, pp_flat, po_flat, v_flat


def update_global_kv_pages_jax_v3(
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
    k_new_sc: jax.Array | None = None,
    v_new_sc: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pure-JAX Global KV page updater (`mode='drop'` + deterministic last-valid deduplication)."""
    (
        is_4d,
        kp,
        vp,
        ks,
        vs,
        kq,
        vq,
        ksc,
        vsc,
        pp_flat,
        po_flat,
        v_flat,
    ) = _normalize_global_kv_inputs(
        k_pages,
        v_pages,
        k_scales,
        v_scales,
        k_new,
        v_new,
        phys_pages,
        page_offsets,
        valid_mask,
        k_new_sc,
        v_new_sc,
    )
    n_layers, num_pages, h_kv, page_size, _ = kp.shape
    t_tok = int(pp_flat.shape[0])
    if t_tok == 0:
        return (kp[0], vp[0], ks[0], vs[0]) if is_4d else (kp, vp, ks, vs)

    in_bounds = (
        (pp_flat >= 0)
        & (pp_flat < num_pages)
        & (po_flat >= 0)
        & (po_flat < page_size)
    )
    eff_valid = _dedup_last_valid_mask(pp_flat * page_size + po_flat, v_flat & in_bounds)
    safe_pp = jnp.where(eff_valid, pp_flat, jnp.int32(num_pages))

    l_idx = jnp.arange(n_layers, dtype=jnp.int32)[:, None, None]
    h_idx = jnp.arange(h_kv, dtype=jnp.int32)[None, None, :]
    p_idx = safe_pp[None, :, None]
    o_idx = po_flat[None, :, None]
    z_idx = jnp.zeros((1, 1, 1), dtype=jnp.int32)

    new_kp = kp.at[l_idx, p_idx, h_idx, o_idx, :].set(kq, mode="drop")
    new_vp = vp.at[l_idx, p_idx, h_idx, o_idx, :].set(vq, mode="drop")
    if int(ks.shape[-2]) == 8 and int(ks.shape[-1]) == 128 and page_size == 1024:
        r_idx = o_idx >> jnp.int32(7)
        c_idx = o_idx & jnp.int32(127)
        new_ks = ks.at[l_idx, p_idx, h_idx, r_idx, c_idx].set(ksc, mode="drop")
        new_vs = vs.at[l_idx, p_idx, h_idx, r_idx, c_idx].set(vsc, mode="drop")
    else:
        new_ks = ks.at[l_idx, p_idx, h_idx, z_idx, o_idx].set(ksc, mode="drop")
        new_vs = vs.at[l_idx, p_idx, h_idx, z_idx, o_idx].set(vsc, mode="drop")

    if is_4d:
        return new_kp[0], new_vp[0], new_ks[0], new_vs[0]
    return new_kp, new_vp, new_ks, new_vs


def update_global_kv_pages_pallas_v3(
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
    k_new_sc: jax.Array | None = None,
    v_new_sc: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-launch Pallas TPU in-place Global KV page + scale updater (`int8` or `int4`)."""
    (
        is_4d,
        kp,
        vp,
        ks,
        vs,
        kq,
        vq,
        ksc,
        vsc,
        pp_flat,
        po_flat,
        v_flat,
    ) = _normalize_global_kv_inputs(
        k_pages,
        v_pages,
        k_scales,
        v_scales,
        k_new,
        v_new,
        phys_pages,
        page_offsets,
        valid_mask,
        k_new_sc,
        v_new_sc,
    )
    n_layers, num_pages, h_kv, page_size, head_dim = kp.shape
    sc_rows = int(ks.shape[-2])
    t_tok = int(pp_flat.shape[0])
    if t_tok == 0:
        return (kp[0], vp[0], ks[0], vs[0]) if is_4d else (kp, vp, ks, vs)

    k_tr_dst, k_tr_src = _tpu_kv_row_tile(kp.dtype, page_size)
    v_tr_dst, v_tr_src = _tpu_kv_row_tile(vp.dtype, page_size)
    is_compact_128 = (page_size == 1024) and (sc_rows == 8) and (int(ks.shape[-1]) == 128)
    sc_lanes = 128 if is_compact_128 else (page_size if page_size < TPU_LANES else TPU_LANES)
    if page_size >= TPU_LANES and page_size % TPU_LANES != 0:
        raise ValueError(f"page_size={page_size} must be < 128 or divisible by 128 for TPU DMA")

    in_bounds = (
        (pp_flat >= 0)
        & (pp_flat < num_pages)
        & (po_flat >= 0)
        & (po_flat < page_size)
    )
    v_bool = v_flat & in_bounds
    v_i32 = v_bool.astype(jnp.int32)
    safe_pp = jnp.where(v_bool, pp_flat, jnp.int32(0))
    safe_po = jnp.where(v_bool, po_flat, jnp.int32(0))

    k_t_pad = max(k_tr_src, ((t_tok + k_tr_src - 1) // k_tr_src) * k_tr_src)
    v_t_pad = max(v_tr_src, ((t_tok + v_tr_src - 1) // v_tr_src) * v_tr_src)
    kq_in = kq.transpose(0, 2, 1, 3)  # (L, H, T, D)
    vq_in = vq.transpose(0, 2, 1, 3)
    if k_t_pad > t_tok:
        kq_in = jnp.pad(kq_in, ((0, 0), (0, 0), (0, k_t_pad - t_tok), (0, 0)))
    if v_t_pad > t_tok:
        vq_in = jnp.pad(vq_in, ((0, 0), (0, 0), (0, v_t_pad - t_tok), (0, 0)))

    sc_t_pad = max(TPU_LANES, ((t_tok + TPU_LANES - 1) // TPU_LANES) * TPU_LANES)
    ksc_in = ksc.transpose(0, 2, 1)  # (L, H, T)
    vsc_in = vsc.transpose(0, 2, 1)
    if sc_t_pad > t_tok:
        ksc_in = jnp.pad(ksc_in, ((0, 0), (0, 0), (0, sc_t_pad - t_tok)))
        vsc_in = jnp.pad(vsc_in, ((0, 0), (0, 0), (0, sc_t_pad - t_tok)))

    k_upcast = _is_sub32_int_dtype(kp.dtype)
    v_upcast = _is_sub32_int_dtype(vp.dtype)

    def _gkv_kern(
        pp_ref,
        po_ref,
        v_ref,
        kq_hbm,
        vq_hbm,
        ksc_hbm,
        vsc_hbm,
        _kp_in,
        _vp_in,
        _ks_in,
        _vs_in,
        kp_out,
        vp_out,
        ks_out,
        vs_out,
        kt_vmem,
        vt_vmem,
        ksrc_vmem,
        vsrc_vmem,
        kst_vmem,
        vst_vmem,
        kssrc_vmem,
        vssrc_vmem,
        sem,
    ):
        l = pl.program_id(0)
        t = pl.program_id(1)

        @pl.when(v_ref[t] != 0)
        def _upd():
            pg = pp_ref[t]
            off = po_ref[t]
            k_t_base = 0 if page_size < k_tr_dst else (off // k_tr_dst) * k_tr_dst
            k_in_tile = off - k_t_base
            k_src_base = (t // k_tr_src) * k_tr_src
            k_src_in = t - k_src_base

            v_t_base = 0 if page_size < v_tr_dst else (off // v_tr_dst) * v_tr_dst
            v_in_tile = off - v_t_base
            v_src_base = (t // v_tr_src) * v_tr_src
            v_src_in = t - v_src_base

            if is_compact_128:
                sc_base = jnp.int32(0)
                sc_target_r = off >> jnp.int32(7)
                sc_in = off & jnp.int32(127)
            else:
                sc_base = 0 if page_size < TPU_LANES else (off // sc_lanes) * sc_lanes
                sc_target_r = jnp.int32(0)
                sc_in = off - sc_base
            sc_src_base = (t // TPU_LANES) * TPU_LANES
            sc_src_in = t - sc_src_base

            c1 = pltpu.make_async_copy(
                kp_out.at[l, pg, :, pl.ds(k_t_base, k_tr_dst), :], kt_vmem, sem.at[0]
            )
            c2 = pltpu.make_async_copy(
                vp_out.at[l, pg, :, pl.ds(v_t_base, v_tr_dst), :], vt_vmem, sem.at[1]
            )
            c3 = pltpu.make_async_copy(
                kq_hbm.at[l, :, pl.ds(k_src_base, k_tr_src), :], ksrc_vmem, sem.at[2]
            )
            c4 = pltpu.make_async_copy(
                vq_hbm.at[l, :, pl.ds(v_src_base, v_tr_src), :], vsrc_vmem, sem.at[3]
            )
            c5 = pltpu.make_async_copy(
                ks_out.at[l, pg, :, :, pl.ds(sc_base, sc_lanes)], kst_vmem, sem.at[4]
            )
            c6 = pltpu.make_async_copy(
                vs_out.at[l, pg, :, :, pl.ds(sc_base, sc_lanes)], vst_vmem, sem.at[5]
            )
            c7 = pltpu.make_async_copy(
                ksc_hbm.at[l, :, pl.ds(sc_src_base, TPU_LANES)], kssrc_vmem, sem.at[6]
            )
            c8 = pltpu.make_async_copy(
                vsc_hbm.at[l, :, pl.ds(sc_src_base, TPU_LANES)], vssrc_vmem, sem.at[7]
            )
            for c in (c1, c2, c3, c4, c5, c6, c7, c8):
                c.start()
            for c in (c1, c2, c3, c4, c5, c6, c7, c8):
                c.wait()

            k_src_rows_3d = jax.lax.broadcasted_iota(jnp.int32, (h_kv, k_tr_src, head_dim), 1)
            k_dst_rows_3d = jax.lax.broadcasted_iota(jnp.int32, (h_kv, k_tr_dst, head_dim), 1)
            if k_upcast:
                kp_row = jnp.sum(
                    jnp.where(k_src_rows_3d == k_src_in, ksrc_vmem[...].astype(jnp.int32), 0),
                    axis=1,
                    keepdims=True,
                )
                kt_vmem[...] = jnp.where(
                    k_dst_rows_3d == k_in_tile, kp_row, kt_vmem[...].astype(jnp.int32)
                ).astype(kp.dtype)
            else:
                kp_row = jnp.sum(
                    jnp.where(k_src_rows_3d == k_src_in, ksrc_vmem[...].astype(jnp.float32), 0.0),
                    axis=1,
                    keepdims=True,
                ).astype(kp.dtype)
                kt_vmem[...] = jnp.where(k_dst_rows_3d == k_in_tile, kp_row, kt_vmem[...])

            v_src_rows_3d = jax.lax.broadcasted_iota(jnp.int32, (h_kv, v_tr_src, head_dim), 1)
            v_dst_rows_3d = jax.lax.broadcasted_iota(jnp.int32, (h_kv, v_tr_dst, head_dim), 1)
            if v_upcast:
                vp_row = jnp.sum(
                    jnp.where(v_src_rows_3d == v_src_in, vsrc_vmem[...].astype(jnp.int32), 0),
                    axis=1,
                    keepdims=True,
                )
                vt_vmem[...] = jnp.where(
                    v_dst_rows_3d == v_in_tile, vp_row, vt_vmem[...].astype(jnp.int32)
                ).astype(vp.dtype)
            else:
                vp_row = jnp.sum(
                    jnp.where(v_src_rows_3d == v_src_in, vsrc_vmem[...].astype(jnp.float32), 0.0),
                    axis=1,
                    keepdims=True,
                ).astype(vp.dtype)
                vt_vmem[...] = jnp.where(v_dst_rows_3d == v_in_tile, vp_row, vt_vmem[...])

            src_cols = jax.lax.broadcasted_iota(jnp.int32, (h_kv, TPU_LANES), 1)
            ks_pick = jnp.sum(
                jnp.where(src_cols == sc_src_in, kssrc_vmem[...].astype(jnp.float32), 0.0),
                axis=1,
                keepdims=True,
            )[:, None, :].astype(ks.dtype)  # (H, 1, 1)
            vs_pick = jnp.sum(
                jnp.where(src_cols == sc_src_in, vssrc_vmem[...].astype(jnp.float32), 0.0),
                axis=1,
                keepdims=True,
            )[:, None, :].astype(vs.dtype)  # (H, 1, 1)

            sc_r = jax.lax.broadcasted_iota(jnp.int32, (h_kv, sc_rows, sc_lanes), 1)
            sc_c = jax.lax.broadcasted_iota(jnp.int32, (h_kv, sc_rows, sc_lanes), 2)
            sc_hit = (sc_r == sc_target_r) & (sc_c == sc_in)
            kst_vmem[...] = jnp.where(sc_hit, ks_pick, kst_vmem[...])
            vst_vmem[...] = jnp.where(sc_hit, vs_pick, vst_vmem[...])

            w1 = pltpu.make_async_copy(
                kt_vmem, kp_out.at[l, pg, :, pl.ds(k_t_base, k_tr_dst), :], sem.at[0]
            )
            w2 = pltpu.make_async_copy(
                vt_vmem, vp_out.at[l, pg, :, pl.ds(v_t_base, v_tr_dst), :], sem.at[1]
            )
            w3 = pltpu.make_async_copy(
                kst_vmem, ks_out.at[l, pg, :, :, pl.ds(sc_base, sc_lanes)], sem.at[4]
            )
            w4 = pltpu.make_async_copy(
                vst_vmem, vs_out.at[l, pg, :, :, pl.ds(sc_base, sc_lanes)], sem.at[5]
            )
            for w in (w1, w2, w3, w4):
                w.start()
            for w in (w1, w2, w3, w4):
                w.wait()

    new_kp, new_vp, new_ks, new_vs = pl.pallas_call(
        _gkv_kern,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(n_layers, t_tok),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 8,
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
            scratch_shapes=[
                pltpu.VMEM((h_kv, k_tr_dst, head_dim), kp.dtype),
                pltpu.VMEM((h_kv, v_tr_dst, head_dim), vp.dtype),
                pltpu.VMEM((h_kv, k_tr_src, head_dim), kp.dtype),
                pltpu.VMEM((h_kv, v_tr_src, head_dim), vp.dtype),
                pltpu.VMEM((h_kv, sc_rows, sc_lanes), ks.dtype),
                pltpu.VMEM((h_kv, sc_rows, sc_lanes), vs.dtype),
                pltpu.VMEM((h_kv, TPU_LANES), ks.dtype),
                pltpu.VMEM((h_kv, TPU_LANES), vs.dtype),
                pltpu.SemaphoreType.DMA((8,)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct(kp.shape, kp.dtype),
            jax.ShapeDtypeStruct(vp.shape, vp.dtype),
            jax.ShapeDtypeStruct(ks.shape, ks.dtype),
            jax.ShapeDtypeStruct(vs.shape, vs.dtype),
        ],
        input_output_aliases={7: 0, 8: 1, 9: 2, 10: 3},
        compiler_params=_mosaic_cparams(("parallel", "arbitrary"), interpret=interpret),
        interpret=interpret,
    )(safe_pp, safe_po, v_i32, kq_in, vq_in, ksc_in, vsc_in, kp, vp, ks, vs)

    if is_4d:
        return new_kp[0], new_vp[0], new_ks[0], new_vs[0]
    return new_kp, new_vp, new_ks, new_vs


def update_global_kv_pages_v3(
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
    k_new_sc: jax.Array | None = None,
    v_new_sc: jax.Array | None = None,
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Aliased O(update) in-place Global KV page + scale updater (`int8` or `int4`, 4D or 5D).

    Accepts either pre-quantized `(k_new, v_new)` + `(k_new_sc, v_new_sc)` (matching
    `live_tpu_v3_runner.py` post-scan deltas) OR float `k_new, v_new` (auto-quantized via
    `quantize_kv_tokens`).
    """
    if _should_use_pallas(use_pallas, interpret):
        return update_global_kv_pages_pallas_v3(
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            k_new,
            v_new,
            phys_pages,
            page_offsets,
            valid_mask,
            k_new_sc=k_new_sc,
            v_new_sc=v_new_sc,
            interpret=interpret,
        )
    return update_global_kv_pages_jax_v3(
        k_pages,
        v_pages,
        k_scales,
        v_scales,
        k_new,
        v_new,
        phys_pages,
        page_offsets,
        valid_mask,
        k_new_sc=k_new_sc,
        v_new_sc=v_new_sc,
    )
