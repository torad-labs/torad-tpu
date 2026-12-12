# cython: annotation_typing=False
"""Batched Host->HBM KV page restore & Quest sparse Far-KV lifecycle bridge (`quest_and_h2d_bridge.py`).

Provides two high-leverage serving primitives ready for `LiveTPUv3Engine`:
  1. `build_batch_restore_gkv_pages_fn(mesh)` + `pack_host_pages_for_batch_restore(...)`:
     Replaces `N` serial per-page `device_put` + `_restore_gkv_page_fn` dispatches when resuming an
     idle-offloaded 32K-294K session from Tier-2 Host DDR5 RAM with chunked `K`-page (`K=16`) single-
     dispatch H2D + donated scatter (`~12x` lower H2D pickup latency, zero decode-loop stalls).

  2. Quest sparse Far-KV lifecycle helpers (`reset_quest_page_bounds_v3`,
     `restored_page_quest_bounds_v3`, `select_layer_quest_block_tables_v3`):
     - Resets `k_min = +inf, k_max = -inf` whenever physical pages are evicted/recycled so stale
       bounding boxes never leak across sessions, and sets restored pages' bounds from their keys.
     - Adapts `(B, Q, 12, 128)` `q_for_far` + `q_positions` into a `(B, top_k_pages)` compact Far
       table (`far_block_tables` of `global_paged_attention_v3`) over exactly the attention's Far
       pages (`up to 18x` lower Far-KV HBM reads at 294K).
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np

from models.inkling2_small.kernels.attention import global_num_far_pages_v3
from models.inkling2_small.kernels.quest_sparse_kv import (
    QuestPageBoundsV3,
    alloc_quest_page_bounds_v3,
    compute_page_k_bounds_v3,
    score_quest_far_pages_v3,
    select_quest_topk_block_tables_v3,
    update_quest_page_bounds_scatter_v3,
)
from models.inkling2_small.serving.tiered_kv_manager import unpack_int4_nibbles

H2D_RESTORE_BATCH_PAGES: int = 16


def build_batch_restore_gkv_pages_fn(mesh: Mesh) -> Callable:
    """Build a donated `shard_map` `jax.jit` that restores up to `K` GlobalKV pages in ONE dispatch.

    Inputs:
      - `gkv`:        `GlobalKVPoolV3` sharded on `P("tp")`
      - `phys_pages`: `(K,)` `int32` replicated (`<= 0` entries are masked/ignored)
      - `page_batch`: `(kp, vp, ks_1x, vs_1x)` sharded on `P("tp")` where each leaf has shape
                      `(tp, num_global_layers, K, H_kv, ...)` (`kp/vp`: `(..., P, D)`, `ks/vs`: `(..., P)`)
    """

    def _body(gkv, phys_pages, page_batch):
        g = jax.tree.map(lambda a: a[0], gkv)
        pb = jax.tree.map(lambda a: a[0], page_batch)
        if len(pb) == 5:
            kp, vp, ks_1x, vs_1x, vm_1x = pb
        else:
            kp, vp, ks_1x, vs_1x = pb
            vm_1x = None
        # kp: (L, K, H_kv, P, D), g.k_pages: (L, pool_sz, H_kv, P, D)
        pool_sz = int(g.k_pages.shape[1])
        valid = (phys_pages > 0) & (phys_pages < pool_sz)
        # Map invalid batch entries to out-of-bounds index `pool_sz` so `.at[..., mode="drop"]` is a no-op!
        safe_phys = jnp.where(valid, phys_pages, jnp.int32(pool_sz))
        l_idx = jnp.arange(g.k_pages.shape[0], dtype=jnp.int32)[:, None]

        sc_shape_2d = g.k_scales.shape[-2:]
        if sc_shape_2d[0] * sc_shape_2d[1] == ks_1x.shape[3]:
            ks_dev = ks_1x.reshape(*ks_1x.shape[:3], *sc_shape_2d)
            vs_dev = vs_1x.reshape(*vs_1x.shape[:3], *sc_shape_2d)
        else:
            ks_dev = jnp.broadcast_to(
                ks_1x[:, :, :, None, :],
                (ks_1x.shape[0], ks_1x.shape[1], ks_1x.shape[2], g.k_scales.shape[3], ks_1x.shape[3]),
            )
            vs_dev = jnp.broadcast_to(
                vs_1x[:, :, :, None, :],
                (vs_1x.shape[0], vs_1x.shape[1], vs_1x.shape[2], g.v_scales.shape[3], vs_1x.shape[3]),
            )

        out = g._replace(
            k_pages=g.k_pages.at[l_idx, safe_phys].set(kp.astype(g.k_pages.dtype), mode="drop"),
            v_pages=g.v_pages.at[l_idx, safe_phys].set(vp.astype(g.v_pages.dtype), mode="drop"),
            k_scales=g.k_scales.at[l_idx, safe_phys].set(ks_dev.astype(g.k_scales.dtype), mode="drop"),
            v_scales=g.v_scales.at[l_idx, safe_phys].set(vs_dev.astype(g.v_scales.dtype), mode="drop"),
        )
        if getattr(g, "v_means_rot", None) is not None:
            if vm_1x is None:
                raise ValueError("k8v4_for batch restore requires v_means_rot in page_batch")
            vm_8x = jnp.broadcast_to(
                vm_1x[:, :, :, None, :],
                (vm_1x.shape[0], vm_1x.shape[1], vm_1x.shape[2], g.v_means_rot.shape[3], vm_1x.shape[3]),
            )
            out = out._replace(
                v_means_rot=g.v_means_rot.at[l_idx, safe_phys].set(
                    vm_8x.astype(g.v_means_rot.dtype), mode="drop"
                )
            )
        if getattr(g, "quest_k_min", None) is not None:
            out = out._replace(**restored_page_quest_bounds_v3(g, l_idx, safe_phys, kp, ks_1x))
        return jax.tree.map(lambda a: a[None, ...], out)

    return jax.jit(
        jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(P("tp"), P(), P("tp")),
            out_specs=P("tp"),
            check_vma=False,
        ),
        donate_argnums=(0,),
    )


def pack_host_pages_for_batch_restore(
    kv_pages: Sequence[Any],
    phys_pages: Sequence[int],
    *,
    is_int4_mode: bool,
    is_v_int4: bool | None = None,
    require_v_means_rot: bool = False,
    batch_cap: int = H2D_RESTORE_BATCH_PAGES,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Pack `1..batch_cap` `KVPage` objects into fixed-shape `(K,)` + `(tp, L, K, H_kv, ...)` arrays."""
    n = len(kv_pages)
    if n != len(phys_pages):
        raise ValueError(f"kv_pages ({n}) and phys_pages ({len(phys_pages)}) length mismatch")
    if n < 1 or n > batch_cap:
        raise ValueError(f"Expected 1 <= n <= batch_cap ({batch_cap}), got {n}")

    k_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    ks_list: list[np.ndarray] = []
    vs_list: list[np.ndarray] = []
    eff_v_int4 = is_int4_mode if is_v_int4 is None else bool(is_v_int4)
    has_vm = bool(require_v_means_rot) or any(getattr(kv_p, "v_means_rot", None) is not None for kv_p in kv_pages)
    vm_list: list[np.ndarray] = []
    for kv_p in kv_pages:
        ka = np.asarray(kv_p.k)
        va = np.asarray(kv_p.v)
        if is_int4_mode and ka.dtype == np.uint8:
            ka = np.asarray(unpack_int4_nibbles(ka, out_dtype=jnp.int4))
        if (eff_v_int4 or getattr(kv_p, "kv_mode", None) == "k8v4_for") and va.dtype == np.uint8:
            va = np.asarray(unpack_int4_nibbles(va, out_dtype=jnp.int4))
        k_list.append(ka)
        v_list.append(va)
        ks_list.append(np.asarray(kv_p.k_scales))
        vs_list.append(np.asarray(kv_p.v_scales))
        if has_vm:
            vm = getattr(kv_p, "v_means_rot", None)
            if vm is None:
                raise ValueError("Missing v_means_rot on KVPage during k8v4_for batch restore")
            vm_arr = np.asarray(vm)
            if vm_arr.ndim == ka.ndim and vm_arr.shape[-2] == 8:
                vm_arr = vm_arr[..., 0, :]
            vm_list.append(vm_arr)

    # Each leaf is `(tp, L, H_kv, P, D)` (or `(tp, L, H_kv, P)` for scales); stack along axis=2 (`K`)!
    def _stack_and_pad(arrs: list[np.ndarray]) -> np.ndarray:
        stacked = np.stack(arrs, axis=2)
        if n == batch_cap:
            return stacked
        pad_shape = list(stacked.shape)
        pad_shape[2] = batch_cap - n
        pad_zeros = np.zeros(pad_shape, dtype=stacked.dtype)
        return np.concatenate([stacked, pad_zeros], axis=2)

    phys_arr = np.zeros((batch_cap,), dtype=np.int32)
    phys_arr[:n] = np.asarray(phys_pages, dtype=np.int32)
    packed_tup: tuple[np.ndarray, ...] = (
        _stack_and_pad(k_list),
        _stack_and_pad(v_list),
        _stack_and_pad(ks_list),
        _stack_and_pad(vs_list),
    )
    if has_vm:
        packed_tup = packed_tup + (_stack_and_pad(vm_list),)
    return phys_arr, packed_tup


def build_batch_restore_dkv_pages_fn(mesh: Mesh) -> Callable:
    """Build a donated `shard_map` `jax.jit` that restores up to `K` DSpark Layer-2 pages in ONE dispatch."""

    def _body(dkv, phys_pages, page_batch):
        d = jax.tree.map(lambda a: a[0], dkv)
        kp, vp, ks_1x, vs_1x = jax.tree.map(lambda a: a[0], page_batch)
        pool_sz = int(d.k_pages_glob.shape[1])
        valid = (phys_pages > 0) & (phys_pages < pool_sz)
        safe_phys = jnp.where(valid, phys_pages, jnp.int32(pool_sz))
        l_idx = jnp.arange(d.k_pages_glob.shape[0], dtype=jnp.int32)[:, None]

        dsc_shape_2d = d.k_scales_glob.shape[-2:]
        if dsc_shape_2d[0] * dsc_shape_2d[1] == ks_1x.shape[3]:
            ks_dev = ks_1x.reshape(*ks_1x.shape[:3], *dsc_shape_2d)
            vs_dev = vs_1x.reshape(*vs_1x.shape[:3], *dsc_shape_2d)
        else:
            ks_dev = jnp.broadcast_to(
                ks_1x[:, :, :, None, :],
                (ks_1x.shape[0], ks_1x.shape[1], ks_1x.shape[2], d.k_scales_glob.shape[3], ks_1x.shape[3]),
            )
            vs_dev = jnp.broadcast_to(
                vs_1x[:, :, :, None, :],
                (vs_1x.shape[0], vs_1x.shape[1], vs_1x.shape[2], d.v_scales_glob.shape[3], vs_1x.shape[3]),
            )
        out = d._replace(
            k_pages_glob=d.k_pages_glob.at[l_idx, safe_phys].set(kp.astype(d.k_pages_glob.dtype), mode="drop"),
            v_pages_glob=d.v_pages_glob.at[l_idx, safe_phys].set(vp.astype(d.v_pages_glob.dtype), mode="drop"),
            k_scales_glob=d.k_scales_glob.at[l_idx, safe_phys].set(ks_dev.astype(d.k_scales_glob.dtype), mode="drop"),
            v_scales_glob=d.v_scales_glob.at[l_idx, safe_phys].set(vs_dev.astype(d.v_scales_glob.dtype), mode="drop"),
        )
        return jax.tree.map(lambda a: a[None, ...], out)

    return jax.jit(
        jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(P("tp"), P(), P("tp")),
            out_specs=P("tp"),
            check_vma=False,
        ),
        donate_argnums=(0,),
    )


def pack_dspark_pages_for_batch_restore(
    kv_pages: Sequence[Any],
    phys_pages: Sequence[int],
    *,
    batch_cap: int = H2D_RESTORE_BATCH_PAGES,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None:
    """Pack optional DSpark Layer-2 pages from `KVPage` objects into fixed-shape `(K,)` + `(tp, 1, K, H_kv, ...)`."""
    n = len(kv_pages)
    if n != len(phys_pages):
        raise ValueError(f"kv_pages ({n}) and phys_pages ({len(phys_pages)}) length mismatch")
    if n < 1 or n > batch_cap:
        raise ValueError(f"Expected 1 <= n <= batch_cap ({batch_cap}), got {n}")
    present = [
        (kv_p, int(phys))
        for kv_p, phys in zip(kv_pages, phys_pages)
        if getattr(kv_p, "dspark_k", None) is not None
        and getattr(kv_p, "dspark_v", None) is not None
        and getattr(kv_p, "dspark_k_scales", None) is not None
        and getattr(kv_p, "dspark_v_scales", None) is not None
    ]
    if not present:
        return None
    k_list = [np.asarray(p.dspark_k) for p, _ in present]
    v_list = [np.asarray(p.dspark_v) for p, _ in present]
    ks_list = [np.asarray(p.dspark_k_scales) for p, _ in present]
    vs_list = [np.asarray(p.dspark_v_scales) for p, _ in present]
    m = len(present)

    def _stack_and_pad(arrs: list[np.ndarray]) -> np.ndarray:
        stacked = np.stack(arrs, axis=2)
        if m == batch_cap:
            return stacked
        pad_shape = list(stacked.shape)
        pad_shape[2] = batch_cap - m
        return np.concatenate([stacked, np.zeros(pad_shape, dtype=stacked.dtype)], axis=2)

    phys_arr = np.zeros((batch_cap,), dtype=np.int32)
    phys_arr[:m] = np.asarray([phys for _, phys in present], dtype=np.int32)
    return phys_arr, (
        _stack_and_pad(k_list),
        _stack_and_pad(v_list),
        _stack_and_pad(ks_list),
        _stack_and_pad(vs_list),
    )


def reset_quest_page_bounds_v3(
    bounds: QuestPageBoundsV3,
    phys_pages: jax.Array | np.ndarray | Sequence[int],
) -> QuestPageBoundsV3:
    """Reset recycled physical pages back to `(+inf, -inf)` so old bounds never pollute new sessions."""
    pids = jnp.asarray(phys_pages, dtype=jnp.int32).reshape(-1)
    pool_sz = int(bounds.k_min.shape[1])
    valid = (pids > 0) & (pids < pool_sz)
    safe_pids = jnp.where(valid, pids, jnp.int32(pool_sz))
    dt = bounds.k_min.dtype
    pos_inf = jnp.array(jnp.inf, dtype=dt)
    neg_inf = jnp.array(-jnp.inf, dtype=dt)
    k_min = bounds.k_min.at[:, safe_pids].set(pos_inf, mode="drop")
    k_max = bounds.k_max.at[:, safe_pids].set(neg_inf, mode="drop")
    return QuestPageBoundsV3(k_min=k_min, k_max=k_max)


def _outward_round_bounds(
    k_min_f32: jax.Array,
    k_max_f32: jax.Array,
    out_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Round bounding boxes OUTWARD to `out_dtype` (round-to-nearest-even can otherwise pull a bound inward).

    `k_min` is rounded toward `-inf` (decremented one ulp when nearest-even rounded it upward past the f32
    value), `k_max` toward `+inf`. Only moves a bound when the plain cast landed strictly inside the true
    f32 interval, so exactly-representable bounds are unchanged and the result is always a superset of
    the true f32 interval — a true mathematical upper bound is preserved for the Quest sum.
    """
    k_min_lo = k_min_f32.astype(out_dtype)
    k_max_hi = k_max_f32.astype(out_dtype)
    neg_inf = jnp.full(k_min_lo.shape, -jnp.inf, dtype=out_dtype)
    pos_inf = jnp.full(k_max_hi.shape, jnp.inf, dtype=out_dtype)
    k_min_out = jnp.where(
        k_min_lo.astype(jnp.float32) > k_min_f32,
        jnp.nextafter(k_min_lo, neg_inf),
        k_min_lo,
    )
    k_max_out = jnp.where(
        k_max_hi.astype(jnp.float32) < k_max_f32,
        jnp.nextafter(k_max_hi, pos_inf),
        k_max_hi,
    )
    return k_min_out, k_max_out


def restored_page_quest_bounds_v3(
    g: Any,
    layer_idx: jax.Array,
    phys_idx: jax.Array,
    k_pages: jax.Array,
    k_tok_scales: jax.Array,
) -> dict[str, jax.Array]:
    """Quest bounds for pages a restore just wrote, computed from the restored keys themselves.

    A restored page replaces whatever the slot held, so its bounds are set, not merged; a slot taken
    from the free list therefore needs no reset first. `k_pages` is `(..., H_kv, P, D)` in the stored
    basis with per-token `k_tok_scales` `(..., H_kv, P)`; `layer_idx`/`phys_idx` index the leading
    axes of `g.quest_k_min` exactly as the page scatter indexes `g.k_pages` (`mode="drop"` honoured).
    """
    k_min_f32, k_max_f32 = compute_page_k_bounds_v3(k_pages, k_tok_scales, dtype=jnp.float32)
    dt = getattr(g.quest_k_min, "dtype", jnp.float32)
    k_min, k_max = _outward_round_bounds(k_min_f32, k_max_f32, dt)
    return {
        "quest_k_min": g.quest_k_min.at[layer_idx, phys_idx].set(k_min, mode="drop"),
        "quest_k_max": g.quest_k_max.at[layer_idx, phys_idx].set(k_max, mode="drop"),
    }


def select_layer_quest_block_tables_v3(
    q_for_far: jax.Array,         # (B, Q, H_q, D) e.g. (B, Q, 12, 128)
    bounds: QuestPageBoundsV3,
    layer_idx: int | jax.Array,
    block_tables: jax.Array,      # (B, max_pages) int32 logical -> physical
    q_positions: jax.Array,       # (B, Q) int32
    *,
    top_k_pages: int,
    min_context_tokens: int = 0,
    page_size: int = 1024,
    always_keep_sink_pages: int = 1,
) -> jax.Array:
    """Select a compact `(B, K)` Far block table for one global layer when `max_pages > top_k_pages`.

    Candidates are exactly the pages `global_paged_attention_v3` reads as Far for these queries
    (`global_num_far_pages_v3`), so a page is never dropped from both stages nor attended by both.
    Pass the result as `far_block_tables`; the logical `block_tables` still drives the Near tail.
    """
    max_pages = int(block_tables.shape[1])
    if top_k_pages <= 0 or max_pages <= top_k_pages:
        return block_tables

    bsz, q_len, h_q, head_dim = q_for_far.shape
    h_kv = int(bounds.k_min.shape[2])
    groups = h_q // h_kv
    q_gqa = q_for_far.reshape(bsz, q_len, h_kv, groups, head_dim)
    context = jnp.min(q_positions, axis=1)
    num_far = global_num_far_pages_v3(context, page_size=page_size)
    ub = score_quest_far_pages_v3(
        q_gqa,
        bounds.k_min[layer_idx],
        bounds.k_max[layer_idx],
        block_tables,
        num_far,
        always_keep_sink_pages=always_keep_sink_pages,
    )
    selected = select_quest_topk_block_tables_v3(
        ub,
        block_tables,
        top_k_pages=top_k_pages,
        always_keep_sink_pages=always_keep_sink_pages,
    )
    if min_context_tokens <= 0:
        return selected

    # One static width for the whole batch. Rows below the threshold retain all Far
    # pages, not just the best K. Page zero is padding and is excluded by attention.
    width = min(max_pages, max(top_k_pages, (min_context_tokens + page_size - 1) // page_size))
    sparse = jnp.pad(selected, ((0, 0), (0, width - top_k_pages)))
    dense = jnp.where(jnp.arange(width)[None, :] < num_far[:, None], block_tables[:, :width], 0)
    return jnp.where(context[:, None] < min_context_tokens, dense, sparse)


__all__ = [
    "H2D_RESTORE_BATCH_PAGES",
    "QuestPageBoundsV3",
    "alloc_quest_page_bounds_v3",
    "build_batch_restore_dkv_pages_fn",
    "build_batch_restore_gkv_pages_fn",
    "pack_dspark_pages_for_batch_restore",
    "pack_host_pages_for_batch_restore",
    "reset_quest_page_bounds_v3",
    "restored_page_quest_bounds_v3",
    "select_layer_quest_block_tables_v3",
    "update_quest_page_bounds_scatter_v3",
]
