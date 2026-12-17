"""TPU v5p SparseCore MoE Gather, Destination-Major Top-8 Gather-Reduce & Scheduling-Group Allocator.

Offloads Inkling 2 Small's (`HIDDEN_SIZE = 4608`, `NUM_EXPERTS_PER_TOK = 8`, `NUM_LAYERS = 48`)
ragged MoE token gather and destination-major top-8 weighted expert reduction from the TensorCore
VPU onto the 4 SparseCores (64 vector SIMD subcores, 8 SIMD lanes/subcore, 512 KiB VMEM/subcore)
present on every Cloud TPU `v5p` chip (`async_execution_thread="sparsecore"`, `COMPUTE_TYPE_TILE`),
and provides deterministic per-layer `_scheduling_group_id` allocation for TensorCore/SparseCore
overlap across all 48 layers without JIT/AOT compile-cache drift across ranks.

Components:
  1. Deterministic Per-Layer `_scheduling_group_id` Allocator:
       - `slot_scheduling_group_ids(slot, count=1)`: assigns static IDs
         `SLOT_ID_BASE + slot * MAX_IDS_PER_SLOT` (`slot in 0..47` for Inkling 2 Small) so
         repeated `jax.jit` traces and multi-rank builds produce identical HLO cache keys
         and never merge two layers into an invalid gap-containing scheduling group.
       - `annotate_scheduling_group(value, scheduling_group_id, barrier=False)`: attaches
         `mhlo.frontend_attributes = {_scheduling_group_id = "<gid>"}` via
         `jax.experimental.xla_metadata.set_xla_metadata` (plus optional `optimization_barrier`).
       - `reserve_scheduling_group_ids(count=1)` / `reset_scheduling_group_ids()` /
         `layer_scheduling_group_slot(layer)`: process-wide counter and prefix-to-slot helpers.

  2. SparseCore Indirect Ragged Gather (`sparsecore_moe_gather_v3`):
       - Gathers `(M_routes, 4608)` (or `(*gather_indices.shape, D)`) across all 64 `v5p`
         SparseCore vector subcores using hardware row-packed 32-bit indirect `pl.Indirect`
         DMAs and vectorized sub-word unpacking (`bf16`, `f32`, `int8`, `int4`).
       - Cleanly pads odd/small source row counts (`T = 1`) and arbitrary route counts up to
         SparseCore block alignment (`8 * 64 = 512` routes on `v5p`), slices back to `[:M_routes]`,
         zeroes masked/non-local EP routes when `valid_mask` is supplied, and falls back to
         pure JAX on CPU or when SparseCore is unavailable.

  3. Destination-Major Top-8 SparseCore Gather-Reduce (`pack_sparsecore_route_metadata_v3`,
     `sparsecore_moe_gather_reduce_top8_v3`):
       - Assigns each SparseCore row partition a contiguous `_TOKEN_BLOCK = 64` block of
         destination tokens (`token_block_alignment(4608, v5p) = 16 * 64 = 1024`), compacts
         valid local EP routes per block (`(dst_in_block << 20) | src_idx`), gathers each active
         expert output row once via `pl.Indirect(num_simd_lanes)`, accumulates weighted FP32
         contributions in VMEM via `plsc.addupdate_scatter`, packs row-interleaved BF16 tiles
         via `plsc.pack(..., INTERLEAVED)`, and slices back `[:T]` for arbitrary `T >= 1`.
"""

from __future__ import annotations

import functools
import itertools
import threading
from typing import Any, NamedTuple, TypeVar

import jax
from jax import lax
from jax._src import api
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp

from torad_tpu.kernels.defaults import (
    HIDDEN_SIZE,
    NUM_EXPERTS_PER_TOK,
)

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Hardware & SparseCore destination-major block constants
# ---------------------------------------------------------------------------
_OUT_TILE_BF16_ROWS: int = 16       # 16 BF16 rows == 8 uint32 sublanes (exact TC tile height)
_NUM_OUT_TILES_PER_BLOCK: int = 4   # 4 x 16-row tiles per destination token block
_TOKEN_BLOCK: int = _OUT_TILE_BF16_ROWS * _NUM_OUT_TILES_PER_BLOCK  # 64 tokens/block
TOKEN_BLOCK: int = _TOKEN_BLOCK

_ROUTE_INDEX_BITS: int = 20
_ROUTE_INDEX_MASK: int = (1 << _ROUTE_INDEX_BITS) - 1
ROUTE_INDEX_BITS: int = _ROUTE_INDEX_BITS
ROUTE_INDEX_MASK: int = _ROUTE_INDEX_MASK

# TPU v5p default SparseCore geometry (used on CPU when `tpu_info` is omitted)
_V5P_TC_NUM_LANES: int = 128
_V5P_SC_NUM_CORES: int = 4
_V5P_SC_NUM_SUBCORES: int = 16
_V5P_SC_NUM_SIMD_LANES: int = 8
_V5P_SC_VMEM_BYTES: int = 512 * 1024

# Validated SparseCore chip families (matching vllm_torchtpu/kernels/sparse_core/support.py)
_SC_KERNEL_CHIPS = frozenset(
    getattr(pltpu.ChipVersion, attr)
    for attr in ("TPU_V5P", "TPU_V6E", "TPU_7", "TPU_7X")
    if hasattr(pltpu.ChipVersion, attr)
)

# ---------------------------------------------------------------------------
# 1. Deterministic Per-Layer `_scheduling_group_id` Allocator
# ---------------------------------------------------------------------------
SLOT_ID_BASE: int = 1 << 20
MAX_IDS_PER_SLOT: int = 1 << 16
MAX_SCHEDULING_GROUP_SLOT: int = ((1 << 31) - SLOT_ID_BASE) // MAX_IDS_PER_SLOT - 1

_FALLBACK_SLOT_BASE: int = 1 << 12
_scheduling_group_ids = itertools.count(1)
_scheduling_group_ids_lock = threading.Lock()
_fallback_slots: dict[str, int] = {}
_fallback_slots_lock = threading.Lock()

__all__ = [
    "MAX_IDS_PER_SLOT",
    "MAX_SCHEDULING_GROUP_SLOT",
    "ROUTE_INDEX_BITS",
    "ROUTE_INDEX_MASK",
    "SLOT_ID_BASE",
    "SparseCoreRouteMetadataV3",
    "TOKEN_BLOCK",
    "annotate_scheduling_group",
    "calculate_gather_col_size",
    "get_sparse_core_info",
    "layer_scheduling_group_slot",
    "pack_sparsecore_route_metadata_v3",
    "partition_counts",
    "reserve_scheduling_group_ids",
    "reset_scheduling_group_ids",
    "sc_kernel",
    "slot_scheduling_group_ids",
    "sparsecore_moe_gather_reduce_top8_v3",
    "sparsecore_moe_gather_v3",
    "token_block_alignment",
]


def reserve_scheduling_group_ids(count: int = 1) -> int:
    """Reserve `count` process-unique `_scheduling_group_id`s from the dynamic counter."""
    if count < 1:
        raise ValueError(f"count ({count}) must be positive.")
    with _scheduling_group_ids_lock:
        first = next(_scheduling_group_ids)
        for _ in range(count - 1):
            next(_scheduling_group_ids)
    return first


def reset_scheduling_group_ids() -> None:
    """Reset the dynamic `_scheduling_group_id` counter to 1 at the start of a new program.

    Note: `slot_scheduling_group_ids` is purely functional (`SLOT_ID_BASE + slot * MAX_IDS_PER_SLOT`)
    and therefore remains invariant across resets and independent of trace order.
    """
    global _scheduling_group_ids
    with _scheduling_group_ids_lock:
        _scheduling_group_ids = itertools.count(1)


def slot_scheduling_group_ids(slot: int, count: int = 1) -> int:
    """Return the first of `count` deterministic `_scheduling_group_id`s owned by `slot`.

    Layer `il in 0..47` (`NUM_LAYERS = 48`) receives `[SLOT_ID_BASE + il * MAX_IDS_PER_SLOT,
    SLOT_ID_BASE + il * MAX_IDS_PER_SLOT + count)`, keeping HLO frontend attributes and
    XLA compile-cache keys identical across ranks and repeated `jax.jit` traces.
    """
    if isinstance(slot, bool) or not isinstance(slot, int):
        raise TypeError(f"scheduling group slot must be an int, got {type(slot).__name__}.")
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an int, got {type(count).__name__}.")
    if not 0 <= slot <= MAX_SCHEDULING_GROUP_SLOT:
        raise ValueError(
            f"scheduling group slot ({slot}) must be in [0, {MAX_SCHEDULING_GROUP_SLOT}]."
        )
    if not 1 <= count <= MAX_IDS_PER_SLOT:
        raise ValueError(
            f"count ({count}) must be in [1, {MAX_IDS_PER_SLOT}]: a slot owns "
            f"{MAX_IDS_PER_SLOT} ids."
        )
    return SLOT_ID_BASE + slot * MAX_IDS_PER_SLOT


def layer_scheduling_group_slot(layer: int | str) -> int:
    """Resolve an integer layer index (`0..47`) or module prefix (`'model.layers.7.moe'`) to a slot."""
    if not isinstance(layer, bool) and isinstance(layer, int):
        if not 0 <= layer <= MAX_SCHEDULING_GROUP_SLOT:
            raise ValueError(
                f"layer ({layer}) must be in [0, {MAX_SCHEDULING_GROUP_SLOT}]."
            )
        return layer
    if not isinstance(layer, str):
        raise TypeError(f"layer must be int or str, got {type(layer).__name__}.")
    ints = [int(part) for part in layer.split(".") if part.isdigit()]
    if len(ints) == 1 and ints[0] < _FALLBACK_SLOT_BASE:
        return ints[0]
    with _fallback_slots_lock:
        return _fallback_slots.setdefault(
            layer, _FALLBACK_SLOT_BASE + len(_fallback_slots)
        )


def _resolve_scheduling_group_id(
    scheduling_group_id: int | None,
    scheduling_group_slot: int | None,
) -> int | None:
    if scheduling_group_id is not None and scheduling_group_slot is not None:
        raise ValueError(
            "Specify at most one of scheduling_group_id or scheduling_group_slot."
        )
    if scheduling_group_slot is not None:
        return slot_scheduling_group_ids(scheduling_group_slot, 1)
    if scheduling_group_id is not None:
        if isinstance(scheduling_group_id, bool) or not isinstance(scheduling_group_id, int):
            raise TypeError(
                f"scheduling_group_id must be an int, got {type(scheduling_group_id).__name__}."
            )
        if not 1 <= scheduling_group_id < (1 << 31):
            raise ValueError(
                f"scheduling_group_id ({scheduling_group_id}) must be in [1, {2**31 - 1}]."
            )
        return scheduling_group_id
    return None


def annotate_scheduling_group(
    value: T,
    scheduling_group_id: int | None,
    *,
    barrier: bool = False,
) -> T:
    """Attach `mhlo.frontend_attributes = {_scheduling_group_id = str(gid)}` to `value`.

    When `scheduling_group_id is None`, returns `value` unchanged so unpipelined calls add
    zero HLO ops and never split `jax.jit` trace caches.
    """
    if scheduling_group_id is None:
        return value
    gid = _resolve_scheduling_group_id(scheduling_group_id, None)
    assert gid is not None
    out = lax.optimization_barrier(value) if barrier else value
    return xla_metadata.set_xla_metadata(out, _scheduling_group_id=gid)


# ---------------------------------------------------------------------------
# SparseCore Support, `pl.kernel` Helper & Partitioning Math
# ---------------------------------------------------------------------------
def _align_to(value: int, alignment: int) -> int:
    return pl.cdiv(value, alignment) * alignment


def _in_tpu_interpret_mode() -> bool:
    """Return True when Pallas CPU interpret mode is active (`plsc` has no CPU MLIR rule)."""
    get_interp = getattr(pltpu, "get_tpu_interpret_mode_state", None)
    if callable(get_interp):
        try:
            state = get_interp()
            if state is not None and getattr(state, "interpret_params", None) is not None:
                return True
        except Exception:
            pass
    return False


def get_sparse_core_info(tpu_info: pltpu.TpuInfo | None = None):
    """Return `SparseCoreInfo` when targeting a validated SparseCore TPU (e.g. `v5p`), else `None`."""
    if tpu_info is None and _in_tpu_interpret_mode():
        return None
    if tpu_info is not None:
        info = tpu_info
    else:
        try:
            info = pltpu.get_tpu_info()
        except Exception:
            return None
    if info.sparse_core is None:
        return None
    if info.chip_version not in _SC_KERNEL_CHIPS:
        return None
    return info.sparse_core


def sc_kernel(
    body,
    *,
    out_type,
    mesh,
    scratch_types=(),
    compiler_params=None,
    interpret: bool = False,
    cost_estimate=None,
    debug: bool = False,
    name: str | None = None,
    metadata=None,
    scheduling_group_id: int | None = None,
):
    """JIT-wrapped `pl.kernel` (`mpmd_map` with zero `AllocateBuffer` ops) + optional `_scheduling_group_id`."""
    raw_fn = pl.kernel(
        body,
        out_type=out_type,
        mesh=mesh,
        scratch_types=scratch_types,
        compiler_params=compiler_params,
        interpret=interpret,
        cost_estimate=cost_estimate,
        debug=debug,
        name=name,
        metadata=metadata,
    )
    if scheduling_group_id is None:
        return api.jit(raw_fn)

    @api.jit
    def _wrapped(*args):
        out = raw_fn(*args)
        return annotate_scheduling_group(out, scheduling_group_id)

    return _wrapped


def _resolve_sc_geometry(
    tpu_info: pltpu.TpuInfo | None = None,
) -> tuple[int, int, int, int]:
    """Return `(num_tot_subcores, num_simd_lanes, tc_num_lanes, sc_vmem_bytes)` for `tpu_info` or `v5p`."""
    info = tpu_info
    if info is None:
        try:
            info = pltpu.get_tpu_info()
        except Exception:
            info = None
    if info is not None and info.sparse_core is not None:
        sc = info.sparse_core
        return (
            sc.num_cores * sc.num_subcores,
            sc.num_lanes,
            info.num_lanes,
            sc.vmem_capacity_bytes,
        )
    return (
        _V5P_SC_NUM_CORES * _V5P_SC_NUM_SUBCORES,
        _V5P_SC_NUM_SIMD_LANES,
        _V5P_TC_NUM_LANES,
        _V5P_SC_VMEM_BYTES,
    )


def calculate_gather_col_size(
    hidden_size: int,
    packing: int,
    tpu_info: pltpu.TpuInfo | None = None,
) -> int:
    """Largest 128-lane-aligned column chunk dividing `hidden_size` within SparseCore VMEM budget."""
    _, lanes, _, sc_vmem_bytes = _resolve_sc_geometry(tpu_info)
    target_bytes = sc_vmem_bytes * 0.8
    num_buffers = 2
    bytes_per_col = (lanes + max(1, lanes // packing)) * 4 * num_buffers
    max_safe_col = int((target_bytes // bytes_per_col) // 128) * 128
    start_col = (min(hidden_size, max_safe_col) // 128) * 128
    for col in range(start_col, 127, -128):
        if hidden_size % col == 0:
            return col
    return max(128, max_safe_col)


def _calculate_num_column_partitions(
    hidden_size: int,
    num_cores: int,
    tc_num_lanes: int,
) -> int:
    preferred_num_stages = 4
    num_column_partitions = 1
    while (
        num_cores % (num_column_partitions * 2) == 0
        and hidden_size % (tc_num_lanes * num_column_partitions * 2) == 0
        and hidden_size // (num_column_partitions * 2 * tc_num_lanes)
        >= preferred_num_stages
    ):
        num_column_partitions *= 2
    if num_column_partitions >= 2 and hidden_size <= 1024 * (
        num_column_partitions // 2
    ):
        num_column_partitions //= 2
    return num_column_partitions


def partition_counts(
    hidden_size: int = HIDDEN_SIZE,
    tpu_info: pltpu.TpuInfo | None = None,
) -> tuple[int, int]:
    """Return `(num_column_partitions, num_row_partitions)` across SparseCore vector subcores.

    For Inkling 2 Small (`hidden_size = 4608`) on TPU `v5p` (`64` vector subcores, `128` TC lanes),
    returns `(4, 16)` (`col_size = 1152 = 9 * 128`, `16` parallel 64-token row partitions).
    """
    num_cores, _, tc_num_lanes, _ = _resolve_sc_geometry(tpu_info)
    num_col_parts = _calculate_num_column_partitions(
        hidden_size, num_cores, tc_num_lanes
    )
    return num_col_parts, num_cores // num_col_parts


def token_block_alignment(
    hidden_size: int = HIDDEN_SIZE,
    tpu_info: pltpu.TpuInfo | None = None,
) -> int:
    """Destination-token granularity: one `_TOKEN_BLOCK = 64` block per SparseCore row partition."""
    return partition_counts(hidden_size, tpu_info)[1] * _TOKEN_BLOCK


# ---------------------------------------------------------------------------
# 2. SparseCore Indirect Ragged Gather (`sparsecore_moe_gather_v3`)
# ---------------------------------------------------------------------------
def _moe_gather_sc_kernel(
    start_ref: jax.Ref,
    end_ref: jax.Ref,
    in_hbm_ref: jax.Ref,
    indices_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    start_vmem_ref: jax.Ref,
    end_vmem_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_row_subchunks: int,
    col_size: int,
):
    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core
    assert sc_info is not None
    num_simd_lanes = sc_info.num_lanes
    hidden_size = in_hbm_ref.shape[-1]
    dtype = out_hbm_ref.dtype
    dtype_bits = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bits

    num_cores = lax.axis_size((core_axis_name, subcore_axis_name))
    row_subchunk_size = num_simd_lanes
    row_chunk_size = row_subchunk_size * num_row_subchunks
    block_size = row_chunk_size * num_cores

    recv_sem = sem_ref.at[0]
    copy_start = pltpu.make_async_copy(start_ref, start_vmem_ref.at[:1], recv_sem)
    copy_end = pltpu.make_async_copy(end_ref, end_vmem_ref.at[:1], recv_sem)
    copy_start.start()
    copy_end.start()
    copy_start.wait()
    copy_end.wait()

    start = start_vmem_ref[...][0]
    end = end_vmem_ref[...][0]

    block_start = start // block_size
    block_end = pl.cdiv(end, block_size)
    num_blocks = jnp.where(end <= start, 0, block_end - block_start)
    num_cols = pl.cdiv(hidden_size, col_size)
    core_index = lax.axis_index((core_axis_name, subcore_axis_name))

    in_hbm_i32 = in_hbm_ref.bitcast(jnp.int32)  # type: ignore[attr-defined]
    out_hbm_i32 = out_hbm_ref.bitcast(jnp.int32)  # type: ignore[attr-defined]
    num_phys_cols = col_size

    def col_loop(col_base, gather_ref, out_ref, idx_rem, unpack_col_chunk):
        col_slice = pl.ds(col_base, unpack_col_chunk)
        if packing == 1:
            gather_dt = gather_ref.bitcast(dtype)
            out_dt = out_ref.bitcast(dtype)
            out_dt[:, col_slice] = gather_dt[:, col_slice]
        else:
            mask = (1 << dtype_bits) - 1
            shift_multiplier = dtype_bits.bit_length() - 1
            for i in range(num_simd_lanes // packing):
                packed_row = jnp.zeros((1, unpack_col_chunk), dtype=jnp.int32)
                for j in range(packing):
                    k = i * packing + j
                    dynamic_shift = jnp.left_shift(idx_rem[k], shift_multiplier)
                    val = jnp.bitwise_right_shift(
                        gather_ref[pl.ds(k, 1), col_slice], dynamic_shift
                    )
                    val = jnp.bitwise_and(val, mask)
                    pack_shift = j * dtype_bits
                    packed_row = jnp.bitwise_or(
                        packed_row, jnp.left_shift(val, pack_shift)
                    )
                out_ref[pl.ds(i, 1), col_slice] = packed_row

    def inner_pipeline(gather_ref, out_ref, idx_ref, unpack_col_chunk):
        row_slice = pl.ds(pl.program_id(0) * row_subchunk_size, row_subchunk_size)
        subchunk_idxs = idx_ref[row_slice]
        if packing > 1:
            idx_rem = jnp.bitwise_and(subchunk_idxs, packing - 1)
        else:
            idx_rem = jnp.zeros_like(subchunk_idxs)
        col_loop_fn = functools.partial(
            col_loop,
            gather_ref=gather_ref,
            out_ref=out_ref,
            idx_rem=idx_rem,
            unpack_col_chunk=unpack_col_chunk,
        )
        plsc.parallel_loop(0, num_phys_cols, step=unpack_col_chunk)(col_loop_fn)

    def outer_pipeline(idx_ref):
        b = pl.program_id(0)
        b_global = b + block_start
        unpack_col_chunk = 128
        assert num_phys_cols % unpack_col_chunk == 0
        shift_amount = packing.bit_length() - 1
        pltpu.emit_pipeline(
            functools.partial(
                inner_pipeline, idx_ref=idx_ref, unpack_col_chunk=unpack_col_chunk
            ),
            grid=(num_row_subchunks, num_cols),
            in_specs=pl.BlockSpec(
                (pl.Indirect(row_subchunk_size), num_phys_cols),
                lambda r, col_id: (
                    jnp.bitwise_right_shift(
                        idx_ref[pl.ds(r * row_subchunk_size, row_subchunk_size)],
                        shift_amount,
                    ),
                    col_id,
                ),
            ),
            out_specs=pl.BlockSpec(
                (row_subchunk_size // packing, num_phys_cols),
                lambda r, col_id: (
                    (b_global * num_cores + core_index) * num_row_subchunks + r,
                    col_id,
                ),
            ),
        )(in_hbm_i32, out_hbm_i32)

    pltpu.emit_pipeline(
        outer_pipeline,
        grid=(num_blocks,),
        in_specs=pl.BlockSpec(
            (row_chunk_size,),
            lambda b: ((b + block_start) * num_cores + core_index,),
        ),
    )(indices_hbm_ref)


def _pure_jax_moe_gather(
    x: jax.Array,
    flat_indices: jax.Array,
    valid_flat: jax.Array | None,
    *,
    scheduling_group_id: int | None = None,
) -> jax.Array:
    n_src = x.shape[0]
    if n_src == 0 or flat_indices.size == 0:
        out = jnp.zeros((flat_indices.size, x.shape[-1]), dtype=x.dtype)
        return annotate_scheduling_group(out, scheduling_group_id)
    clamped = jnp.clip(flat_indices.astype(jnp.int32), 0, n_src - 1)
    if valid_flat is not None:
        safe_idx = jnp.where(valid_flat, clamped, 0)
        gathered = x[safe_idx]
        out = jnp.where(valid_flat[:, None], gathered, jnp.zeros((), dtype=x.dtype))
    else:
        out = x[clamped]
    return annotate_scheduling_group(out, scheduling_group_id)


@functools.partial(
    jax.jit,
    static_argnames=(
        "min_routes",
        "scheduling_group_id",
        "scheduling_group_slot",
        "use_sparsecore",
    ),
)
def sparsecore_moe_gather_v3(
    x_bf16: jax.Array,
    gather_indices_i32: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    start: jax.Array | int | None = None,
    end: jax.Array | int | None = None,
    min_routes: int = 1,
    scheduling_group_id: int | None = None,
    scheduling_group_slot: int | None = None,
    use_sparsecore: bool | None = None,
) -> jax.Array:
    """Gather `(M_routes, D)` (or `(*gather_indices_i32.shape, D)`) on TPU `v5p` SparseCores.

    Supports `bfloat16` (default), `float32`, `int8`, and `int4` 2D inputs `(N_src, D)`.
    Automatically pads odd `N_src` (e.g. `T = 1`) to `packing` rows (`2` for `bf16`) and
    arbitrary `M_routes` up to the 64-subcore SparseCore block size (`512` on `v5p`), slicing
    back to `[:M_routes, :D]`. When `valid_mask` is provided, invalid/non-local EP routes have
    their gather index sanitized before DMA and their output rows masked to exact zero.
    """
    if x_bf16.ndim != 2:
        raise ValueError(f"x_bf16 must be 2D (N_src, D), got shape {x_bf16.shape}.")
    dtype = x_bf16.dtype
    if dtype not in (jnp.bfloat16, jnp.float32, jnp.int8, jnp.int4):
        raise ValueError(
            f"x_bf16 dtype must be bfloat16, float32, int8, or int4, got {dtype}."
        )
    if valid_mask is not None and valid_mask.shape != gather_indices_i32.shape:
        raise ValueError(
            f"valid_mask shape {valid_mask.shape} must match gather_indices_i32 shape "
            f"{gather_indices_i32.shape}."
        )

    eff_gid = _resolve_scheduling_group_id(scheduling_group_id, scheduling_group_slot)
    orig_idx_shape = gather_indices_i32.shape
    flat_indices = gather_indices_i32.reshape(-1).astype(jnp.int32)
    valid_flat = (
        valid_mask.reshape(-1).astype(jnp.bool_) if valid_mask is not None else None
    )
    out_size = flat_indices.size
    n_src, hidden_size = x_bf16.shape

    sc_info = get_sparse_core_info() if use_sparsecore is not False else None
    run_sc = (
        sc_info is not None
        and n_src > 0
        and out_size > 0
        and out_size >= min_routes
        and hidden_size >= 128
    )
    if use_sparsecore is True and sc_info is None:
        run_sc = False

    if not run_sc:
        out_2d = _pure_jax_moe_gather(
            x_bf16, flat_indices, valid_flat, scheduling_group_id=eff_gid
        )
        return out_2d.reshape(*orig_idx_shape, hidden_size)

    assert sc_info is not None
    tpu_info = pltpu.get_tpu_info()
    dtype_bits = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bits
    col_size = calculate_gather_col_size(hidden_size, packing, tpu_info)
    aligned_hidden_size = _align_to(hidden_size, col_size)

    # Sanitize invalid/out-of-bounds indices before `disable_bounds_checks=True` indirect DMA.
    safe_indices = jnp.clip(flat_indices, 0, n_src - 1)
    if valid_flat is not None:
        safe_indices = jnp.where(valid_flat, safe_indices, 0)

    # SparseCore `.bitcast(jnp.int32)` packs `packing` rows per 32-bit word (`2` for bf16).
    x_padded = x_bf16
    src_row_rem = n_src % packing
    src_row_pad = (packing - src_row_rem) if src_row_rem != 0 else 0
    col_pad = aligned_hidden_size - hidden_size
    if src_row_pad or col_pad:
        x_padded = jnp.pad(x_padded, ((0, src_row_pad), (0, col_pad)))

    num_simd_lanes = sc_info.num_lanes
    num_cores = sc_info.num_cores * sc_info.num_subcores
    base_block_size = num_simd_lanes * num_cores
    num_row_subchunks = max(
        1, min(4, (out_size + base_block_size - 1) // base_block_size)
    )
    row_chunk_size = num_simd_lanes * num_row_subchunks
    block_size = row_chunk_size * num_cores

    out_pad_size = _align_to(out_size, block_size) - out_size
    if out_pad_size:
        safe_indices = jnp.pad(safe_indices, (0, out_pad_size))

    start_arr = (
        jnp.zeros((1,), dtype=jnp.int32)
        if start is None
        else jnp.reshape(jnp.asarray(start, dtype=jnp.int32), (1,))
    )
    end_arr = (
        jnp.asarray([out_size], dtype=jnp.int32)
        if end is None
        else jnp.reshape(jnp.asarray(end, dtype=jnp.int32), (1,))
    )

    scratch_lanes = max(16, num_simd_lanes)
    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    raw_out = sc_kernel(
        functools.partial(
            _moe_gather_sc_kernel,
            core_axis_name=vector_mesh.core_axis_name,
            subcore_axis_name=vector_mesh.subcore_axis_name,
            num_row_subchunks=num_row_subchunks,
            col_size=col_size,
        ),
        out_type=jax.ShapeDtypeStruct(
            (out_size + out_pad_size, aligned_hidden_size), dtype
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=[
            pltpu.VMEM((scratch_lanes,), jnp.int32),
            pltpu.VMEM((scratch_lanes,), jnp.int32),
            pltpu.SemaphoreType.DMA((1,)),
        ],
        mesh=vector_mesh,
        name="sc_inkling2_moe_gather_v3",
        scheduling_group_id=eff_gid,
    )(start_arr, end_arr, x_padded, safe_indices)

    out_2d = (
        raw_out
        if (out_pad_size == 0 and aligned_hidden_size == hidden_size)
        else raw_out[:out_size, :hidden_size]
    )
    if valid_flat is not None:
        out_2d = jnp.where(valid_flat[:, None], out_2d, jnp.zeros((), dtype=dtype))
    return (
        out_2d
        if len(orig_idx_shape) == 1
        else out_2d.reshape(*orig_idx_shape, hidden_size)
    )


# ---------------------------------------------------------------------------
# 3. Destination-Major Top-8 Route Metadata Packer & Gather-Reduce (`v3`)
# ---------------------------------------------------------------------------
class SparseCoreRouteMetadataV3(NamedTuple):
    """Compacted destination-major route tables for `_TOKEN_BLOCK = 64` SparseCore gather-reduce."""

    route_metadata: jax.Array     # (num_blocks * _TOKEN_BLOCK * topk,) int32: (dst_in_block << 20) | src_idx
    route_weights: jax.Array      # (num_blocks * _TOKEN_BLOCK * topk,) float32: compacted weights (0 on invalid)
    route_counts: jax.Array       # (num_blocks * num_simd_lanes,) int32: valid route count per 64-tok block
    num_tokens: int               # original unpadded T
    padded_num_tokens: int        # T padded up to token_block_alignment(hidden_size, tpu_info)
    topk: int                     # routes per token (8 for Inkling 2 Small)
    num_blocks: int               # padded_num_tokens // _TOKEN_BLOCK
    num_row_partitions: int       # SparseCore row partitions (16 on v5p at D=4608)
    num_column_partitions: int    # SparseCore column partitions (4 on v5p at D=4608)
    num_simd_lanes: int           # SparseCore vector lane count (8 on v5p, 16 on v6e/7x)


def _normalize_route_inputs(
    route_indices_i32: jax.Array,
    topk_weights_f32: jax.Array,
    valid_mask_bool: jax.Array | None,
    topk: int,
) -> tuple[jax.Array, jax.Array, jax.Array, int, int]:
    """Normalize 1D `(T * topk,)` or 2D `(T, topk)` route tensors into `(T, topk)`."""
    if route_indices_i32.ndim == 2:
        num_tokens, eff_topk = route_indices_i32.shape
    elif route_indices_i32.ndim == 1:
        if topk < 1:
            raise ValueError(f"topk ({topk}) must be positive.")
        if route_indices_i32.size % topk != 0:
            raise ValueError(
                f"1D route_indices_i32 size ({route_indices_i32.size}) must be divisible by topk ({topk})."
            )
        eff_topk = topk
        num_tokens = route_indices_i32.size // eff_topk
    else:
        raise ValueError(
            f"route_indices_i32 must be 1D or 2D, got shape {route_indices_i32.shape}."
        )

    expected_size = num_tokens * eff_topk
    if topk_weights_f32.size != expected_size:
        raise ValueError(
            f"topk_weights_f32 size ({topk_weights_f32.size}) must equal T * topk ({expected_size})."
        )
    indices_2d = route_indices_i32.reshape(num_tokens, eff_topk).astype(jnp.int32)
    weights_2d = topk_weights_f32.reshape(num_tokens, eff_topk).astype(jnp.float32)

    if valid_mask_bool is None:
        valid_2d = indices_2d >= 0
    else:
        if valid_mask_bool.size != expected_size:
            raise ValueError(
                f"valid_mask_bool size ({valid_mask_bool.size}) must equal T * topk ({expected_size})."
            )
        valid_2d = valid_mask_bool.reshape(num_tokens, eff_topk).astype(jnp.bool_)

    return indices_2d, weights_2d, valid_2d, num_tokens, eff_topk


def pack_sparsecore_route_metadata_v3(
    token_expert_positions_i32: jax.Array,
    topk_weights_f32: jax.Array,
    valid_mask_bool: jax.Array | None = None,
    *,
    hidden_size: int = HIDDEN_SIZE,
    topk: int = NUM_EXPERTS_PER_TOK,
    max_source_rows: int | None = None,
    tpu_info: pltpu.TpuInfo | None = None,
) -> SparseCoreRouteMetadataV3:
    """Pack destination-major route metadata (`_TOKEN_BLOCK = 64`) for `v5p` SparseCores.

    Pads arbitrary `T` up to `token_block_alignment(hidden_size, tpu_info)` (`1024` at `D = 4608`
    on `v5p`) with `valid = False` so padded 64-token blocks have `route_counts == 0` (issuing
    zero indirect HBM gathers on idle row partitions), compacts valid routes to the front of
    each 64-token block via stable boolean partitioning, and packs `(dst_in_block << 20) | src_idx`.
    """
    indices_2d, weights_2d, valid_2d, num_tokens, eff_topk = _normalize_route_inputs(
        token_expert_positions_i32, topk_weights_f32, valid_mask_bool, topk
    )
    if max_source_rows is not None and max_source_rows > (1 << _ROUTE_INDEX_BITS):
        raise ValueError(
            f"Destination-major SparseCore gather-reduce supports at most "
            f"{1 << _ROUTE_INDEX_BITS} source rows, got {max_source_rows}."
        )

    _, num_simd_lanes, _, _ = _resolve_sc_geometry(tpu_info)
    num_col_parts, num_row_parts = partition_counts(hidden_size, tpu_info)
    alignment = num_row_parts * _TOKEN_BLOCK
    padded_num_tokens = max(alignment, _align_to(max(num_tokens, 1), alignment))
    token_padding = padded_num_tokens - num_tokens

    # Also ignore negative indices if caller left valid_mask_bool=True on a sentinel `-1`.
    valid_2d = valid_2d & (indices_2d >= 0)
    if max_source_rows is not None and max_source_rows > 0:
        indices_2d = jnp.where(
            valid_2d, jnp.clip(indices_2d, 0, max_source_rows - 1), 0
        )
    else:
        indices_2d = jnp.where(valid_2d, jnp.bitwise_and(indices_2d, _ROUTE_INDEX_MASK), 0)

    if token_padding:
        indices_2d = jnp.pad(indices_2d, ((0, token_padding), (0, 0)))
        weights_2d = jnp.pad(weights_2d, ((0, token_padding), (0, 0)))
        valid_2d = jnp.pad(valid_2d, ((0, token_padding), (0, 0)), constant_values=False)

    num_blocks = padded_num_tokens // _TOKEN_BLOCK
    metadata_block_size = _TOKEN_BLOCK * eff_topk
    indices_blocks = indices_2d.reshape(num_blocks, metadata_block_size)
    weights_blocks = weights_2d.reshape(num_blocks, metadata_block_size)
    valid_blocks = valid_2d.reshape(num_blocks, metadata_block_size)

    destination_template = jnp.repeat(
        jnp.arange(_TOKEN_BLOCK, dtype=jnp.int32), eff_topk
    )
    destination_blocks = jnp.broadcast_to(destination_template, indices_blocks.shape)

    # Stable boolean partition keeps each token's valid routes adjacent in destination order
    # while compacting all valid routes into `[0, valid_route_count)` of each 64-token block.
    route_order = jnp.argsort(~valid_blocks, axis=1, stable=True)
    compact_valid = jnp.take_along_axis(valid_blocks, route_order, axis=1)
    route_indices = jnp.take_along_axis(indices_blocks, route_order, axis=1)
    route_destinations = jnp.take_along_axis(destination_blocks, route_order, axis=1)
    route_weights = jnp.take_along_axis(weights_blocks, route_order, axis=1)

    route_indices = jnp.where(compact_valid, route_indices, 0).astype(jnp.int32)
    route_destinations = jnp.where(compact_valid, route_destinations, 0).astype(jnp.int32)
    route_metadata = jnp.bitwise_or(
        jnp.bitwise_and(route_indices, _ROUTE_INDEX_MASK),
        jnp.left_shift(route_destinations, _ROUTE_INDEX_BITS),
    ).reshape(-1)
    route_weights = jnp.where(compact_valid, route_weights, 0.0).astype(jnp.float32).reshape(-1)

    block_counts = jnp.sum(valid_blocks, axis=1, dtype=jnp.int32)
    route_counts = jnp.broadcast_to(
        block_counts[:, None], (num_blocks, num_simd_lanes)
    ).reshape(-1)

    return SparseCoreRouteMetadataV3(
        route_metadata=route_metadata,
        route_weights=route_weights,
        route_counts=route_counts,
        num_tokens=num_tokens,
        padded_num_tokens=padded_num_tokens,
        topk=eff_topk,
        num_blocks=num_blocks,
        num_row_partitions=num_row_parts,
        num_column_partitions=num_col_parts,
        num_simd_lanes=num_simd_lanes,
    )


def _moe_gather_reduce_sc_kernel(
    x_hbm_ref: jax.Ref,
    route_metadata_hbm_ref: jax.Ref,
    route_weights_hbm_ref: jax.Ref,
    route_counts_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    accum_vmem_ref: jax.Ref,
    out_tile_vmem_ref: jax.Ref,
    send_sem_ref: jax.Ref,
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_column_partitions: int,
    blocks_per_row_partition: int,
    topk: int,
):
    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None
    num_simd_lanes = sc_info.num_lanes  # 8 on v5p, 16 on v6e/7x
    out_u32_rows = _OUT_TILE_BF16_ROWS // 2  # 8 uint32 rows == 16 bf16 rows

    core_id = lax.axis_index((core_axis_name, subcore_axis_name))
    row_partition_id = core_id // num_column_partitions
    col_partition_id = core_id % num_column_partitions
    col_size = accum_vmem_ref.shape[-1]
    col_start = col_partition_id * col_size
    metadata_block_size = topk * _TOKEN_BLOCK

    x_32b_hbm_ref = x_hbm_ref.bitcast(jnp.int32)  # type: ignore[attr-defined]
    out_32b_hbm_ref = out_hbm_ref.bitcast(jnp.uint32)  # type: ignore[attr-defined]

    def metadata_block_index(block_id):
        return (row_partition_id * blocks_per_row_partition + block_id,)

    @functools.partial(
        pltpu.emit_pipeline,
        grid=(blocks_per_row_partition,),
        in_specs=(
            pl.BlockSpec((metadata_block_size,), metadata_block_index),
            pl.BlockSpec((metadata_block_size,), metadata_block_index),
            pl.BlockSpec((num_simd_lanes,), metadata_block_index),
        ),
        out_specs=(),
    )
    def token_block_pipeline(
        route_metadata_ref, route_weights_ref, route_counts_ref
    ):
        block_id = pl.program_id(0)
        global_block_id = row_partition_id * blocks_per_row_partition + block_id
        valid_route_count = route_counts_ref[...][0]
        num_route_chunks = pl.cdiv(valid_route_count, num_simd_lanes)

        # Initialize dense `(_TOKEN_BLOCK, col_size)` FP32 accumulator in VMEM; also
        # guarantees exact zero output for tokens with zero local EP routes.
        def zero_column(col_offset):
            col_slice = pl.ds(col_offset, num_simd_lanes)
            zero = jnp.zeros((num_simd_lanes,), jnp.float32)
            for token_row in range(_TOKEN_BLOCK):
                accum_vmem_ref[token_row, col_slice] = zero

        plsc.parallel_loop(0, col_size, step=num_simd_lanes)(zero_column)

        def route_indices_slice(route_chunk):
            start = route_chunk * num_simd_lanes
            metadata = route_metadata_ref[pl.ds(start, num_simd_lanes)]
            return jnp.bitwise_and(metadata, _ROUTE_INDEX_MASK)

        @functools.partial(
            pltpu.emit_pipeline,
            grid=(num_route_chunks,),
            in_specs=pl.BlockSpec(
                (pl.Indirect(num_simd_lanes), col_size),
                lambda route_chunk: (
                    jnp.bitwise_right_shift(route_indices_slice(route_chunk), 1),
                    col_partition_id,
                ),
            ),
            out_specs=(),
        )
        def route_pipeline(gather_ref):
            route_chunk = pl.program_id(0)
            metadata_start = route_chunk * num_simd_lanes
            metadata_slice = pl.ds(metadata_start, num_simd_lanes)
            route_metadata = route_metadata_ref[metadata_slice]
            source_indices = jnp.bitwise_and(route_metadata, _ROUTE_INDEX_MASK)
            route_destinations = jnp.bitwise_right_shift(
                route_metadata, _ROUTE_INDEX_BITS
            )
            route_weights = route_weights_ref[metadata_slice]

            route_batch_size = min(4, num_simd_lanes)

            def column_scatter_loop(col_offset):
                col_slice = pl.ds(col_offset, num_simd_lanes)
                feature_indices = col_offset + jnp.arange(
                    num_simd_lanes, dtype=jnp.int32
                )
                for route_batch_start in range(0, num_simd_lanes, route_batch_size):
                    weighted_values = []
                    for route_lane in range(
                        route_batch_start, route_batch_start + route_batch_size
                    ):
                        value_i32 = gather_ref[route_lane, col_slice]
                        # Row-packed BF16 in int32: even source row sits in low 16 bits,
                        # odd source row in high 16 bits. Shift into FP32 upper 16 bits.
                        shift = jnp.where(
                            jnp.bitwise_and(source_indices[route_lane], 1) == 0,
                            16,
                            0,
                        )
                        shifted = jnp.bitwise_and(
                            jnp.left_shift(value_i32, shift),
                            jnp.int32(-65536),
                        )
                        value_f32 = plsc.bitcast(shifted, jnp.float32)
                        value_f32 *= route_weights[route_lane]
                        weighted_values.append(value_f32)

                    for batch_lane in range(route_batch_size):
                        route_lane = route_batch_start + batch_lane
                        destination_indices = jnp.full_like(
                            feature_indices, route_destinations[route_lane]
                        )
                        route_valid = metadata_start + route_lane < valid_route_count
                        scatter_mask = jnp.broadcast_to(
                            route_valid, (num_simd_lanes,)
                        )
                        plsc.addupdate_scatter(
                            accum_vmem_ref,
                            (destination_indices, feature_indices),
                            weighted_values[batch_lane],
                            mask=scatter_mask,
                        )

            plsc.parallel_loop(0, col_size, step=num_simd_lanes)(column_scatter_loop)

        route_pipeline(x_32b_hbm_ref)

        # Pack pairs of FP32 destination rows into interleaved BF16 (`8` uint32 rows =
        # `16` BF16 rows) and asynchronously DMA four complete 16-row tiles to HBM3.
        for tile_pair in range(_NUM_OUT_TILES_PER_BLOCK // 2):
            copies = []
            for output_buffer in range(2):
                tile_idx = tile_pair * 2 + output_buffer
                accum_row_start = tile_idx * _OUT_TILE_BF16_ROWS

                def cast_column(col_offset):
                    col_slice = pl.ds(col_offset, num_simd_lanes)
                    for token_lane in range(0, _OUT_TILE_BF16_ROWS, 2):
                        accum_row = accum_row_start + token_lane
                        packed_bf16 = plsc.pack(
                            accum_vmem_ref[accum_row, col_slice],
                            accum_vmem_ref[accum_row + 1, col_slice],
                            format=plsc.PackFormat.INTERLEAVED,
                        )
                        out_tile_vmem_ref[
                            output_buffer, token_lane // 2, col_slice
                        ] = plsc.bitcast(packed_bf16, jnp.uint32)

                plsc.parallel_loop(0, col_size, step=num_simd_lanes)(cast_column)

                output_row = (
                    global_block_id * _TOKEN_BLOCK + tile_idx * _OUT_TILE_BF16_ROWS
                )
                output_row_packed = pl.multiple_of(output_row // 2, out_u32_rows)
                copy = pltpu.make_async_copy(
                    out_tile_vmem_ref.at[output_buffer],
                    out_32b_hbm_ref.at[
                        pl.ds(output_row_packed, out_u32_rows),
                        pl.ds(col_start, col_size),
                    ],
                    send_sem_ref.at[output_buffer],
                )
                copy.start()
                copies.append(copy)
            for copy in copies:
                copy.wait()

    token_block_pipeline(
        route_metadata_hbm_ref,
        route_weights_hbm_ref,
        route_counts_hbm_ref,
    )


def _pure_jax_moe_gather_reduce(
    x_2d: jax.Array,
    indices_2d: jax.Array,
    weights_2d: jax.Array,
    valid_2d: jax.Array,
    *,
    out_dtype: Any = jnp.bfloat16,
    scheduling_group_id: int | None = None,
) -> jax.Array:
    num_tokens = indices_2d.shape[0]
    hidden_size = x_2d.shape[-1]
    n_src = x_2d.shape[0]
    if num_tokens == 0 or n_src == 0:
        out = jnp.zeros((num_tokens, hidden_size), dtype=out_dtype)
        return annotate_scheduling_group(out, scheduling_group_id)

    valid_eff = valid_2d & (indices_2d >= 0)
    safe_idx = jnp.where(valid_eff, jnp.clip(indices_2d, 0, n_src - 1), 0)
    gathered_f32 = jnp.where(
        valid_eff[:, :, None],
        x_2d[safe_idx].astype(jnp.float32),
        jnp.float32(0.0),
    )
    safe_w = jnp.where(valid_eff, weights_2d.astype(jnp.float32), jnp.float32(0.0))
    acc_f32 = jnp.sum(gathered_f32 * safe_w[:, :, None], axis=1)
    out = acc_f32.astype(out_dtype)
    return annotate_scheduling_group(out, scheduling_group_id)


@functools.partial(
    jax.jit,
    static_argnames=(
        "topk",
        "min_tokens",
        "scheduling_group_id",
        "scheduling_group_slot",
        "use_sparsecore",
    ),
)
def sparsecore_moe_gather_reduce_top8_v3(
    expert_out_bf16: jax.Array,
    route_indices_i32: jax.Array,
    topk_weights_f32: jax.Array,
    valid_mask_bool: jax.Array | None = None,
    *,
    topk: int = NUM_EXPERTS_PER_TOK,
    packed_metadata: SparseCoreRouteMetadataV3 | None = None,
    min_tokens: int = 1,
    scheduling_group_id: int | None = None,
    scheduling_group_slot: int | None = None,
    use_sparsecore: bool | None = None,
) -> jax.Array:
    """Destination-major SparseCore indirect gather + FP32 VMEM scatter-add reduce (`(T, D) bf16`).

    Accepts `expert_out_bf16` of shape `(M_expert_rows, D)` or `(S_tiles, tile_rows, D)` (`bf16`),
    and `route_indices_i32` / `topk_weights_f32` / `valid_mask_bool` of shape `(T, topk)` or
    flattened `(T * topk,)` (`topk = 8` default for Inkling 2 Small). Pads arbitrary `T` up to
    `token_block_alignment(D, tpu_info)` (`1024` on `v5p` at `D = 4608`) and slices back `[:T]`.
    """
    if expert_out_bf16.ndim == 3:
        x_2d = expert_out_bf16.reshape(-1, expert_out_bf16.shape[-1])
    elif expert_out_bf16.ndim == 2:
        x_2d = expert_out_bf16
    else:
        raise ValueError(
            f"expert_out_bf16 must be 2D or 3D, got shape {expert_out_bf16.shape}."
        )

    eff_gid = _resolve_scheduling_group_id(scheduling_group_id, scheduling_group_slot)
    indices_2d, weights_2d, valid_2d, num_tokens, eff_topk = _normalize_route_inputs(
        route_indices_i32, topk_weights_f32, valid_mask_bool, topk
    )
    n_src, hidden_size = x_2d.shape

    sc_info = get_sparse_core_info() if use_sparsecore is not False else None
    run_sc = False
    if (
        sc_info is not None
        and x_2d.dtype == jnp.bfloat16
        and n_src > 0
        and n_src <= (1 << _ROUTE_INDEX_BITS)
        and num_tokens > 0
        and num_tokens >= min_tokens
    ):
        tpu_info = pltpu.get_tpu_info()
        if hidden_size >= tpu_info.num_lanes and hidden_size % tpu_info.num_lanes == 0:
            num_col_parts, _ = partition_counts(hidden_size, tpu_info)
            col_size_check = hidden_size // num_col_parts
            # Verify `accum_vmem + out_tile_vmem + 2x gather_ref` (`384 * col_size` B) fits SC VMEM.
            vmem_bytes_needed = (
                _TOKEN_BLOCK * 4 + 2 * (_OUT_TILE_BF16_ROWS // 2) * 4 + 2 * sc_info.num_lanes * 4
            ) * col_size_check
            if (
                hidden_size % num_col_parts == 0
                and col_size_check % tpu_info.num_lanes == 0
                and vmem_bytes_needed <= int(sc_info.vmem_capacity_bytes * 0.92)
            ):
                run_sc = True

    if not run_sc:
        return _pure_jax_moe_gather_reduce(
            x_2d,
            indices_2d,
            weights_2d,
            valid_2d,
            out_dtype=jnp.bfloat16,
            scheduling_group_id=eff_gid,
        )

    assert sc_info is not None
    tpu_info = pltpu.get_tpu_info()
    # SparseCore row-packing views BF16 HBM tensors as pairs of rows (`int32`).
    x_padded = jnp.pad(x_2d, ((0, 1), (0, 0))) if (n_src % 2 != 0) else x_2d

    meta = (
        packed_metadata
        if packed_metadata is not None
        else pack_sparsecore_route_metadata_v3(
            indices_2d,
            weights_2d,
            valid_2d,
            hidden_size=hidden_size,
            topk=eff_topk,
            max_source_rows=n_src,
            tpu_info=tpu_info,
        )
    )

    col_size = hidden_size // meta.num_column_partitions
    blocks_per_row_partition = meta.num_blocks // meta.num_row_partitions
    out_u32_rows = _OUT_TILE_BF16_ROWS // 2

    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out_padded = sc_kernel(
        functools.partial(
            _moe_gather_reduce_sc_kernel,
            core_axis_name=vector_mesh.core_axis_name,
            subcore_axis_name=vector_mesh.subcore_axis_name,
            num_column_partitions=meta.num_column_partitions,
            blocks_per_row_partition=blocks_per_row_partition,
            topk=meta.topk,
        ),
        out_type=jax.ShapeDtypeStruct(
            (meta.padded_num_tokens, hidden_size), jnp.bfloat16
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            disable_bounds_checks=True,
            needs_layout_passes=False,
        ),
        scratch_types=(
            pltpu.VMEM((_TOKEN_BLOCK, col_size), jnp.float32),
            pltpu.VMEM((2, out_u32_rows, col_size), jnp.uint32),
            pltpu.SemaphoreType.DMA((2,)),
        ),
        mesh=vector_mesh,
        name="sc_inkling2_moe_gather_reduce_top8_v3",
        scheduling_group_id=eff_gid,
    )(x_padded, meta.route_metadata, meta.route_weights, meta.route_counts)

    return out_padded if meta.padded_num_tokens == num_tokens else out_padded[:num_tokens]
