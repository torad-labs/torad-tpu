# cython: annotation_typing=False
"""Bit-exact mixed float and integer TP gathers."""

from __future__ import annotations

from typing import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import jax


def all_gather_mixed_f32_i32_tp(
    f32_list: Sequence[jax.Array],
    i32_list: Sequence[jax.Array],
    *,
    axis_name: str = "tp",
    axis: int = -1,
    tiled: bool = False,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """Gather `M` `float32` and `N` `int32` arrays of identical shape in ONE `lax.all_gather`.

    Bitcasts every input tensor to `uint32`, stacks along leading axis `0` (`(M + N, *shape)`),
    executes a single `jax.lax.all_gather` across `axis_name`, slices back along axis `0`, and
    bitcasts back to `float32` and `int32` — preserving IEEE-754 special values (`-0.0`, `-inf`,
    subnormals) and full 32-bit signed integers bit-for-bit.
    """
    import jax
    import jax.numpy as jnp

    f32_tup = tuple(f32_list)
    i32_tup = tuple(i32_list)
    m = len(f32_tup)
    n = len(i32_tup)
    if m == 0 and n == 0:
        return (), ()

    first = f32_tup[0] if m > 0 else i32_tup[0]
    ref_shape = first.shape
    ndim = first.ndim

    for idx, arr in enumerate(f32_tup):
        if arr.dtype != jnp.float32:
            raise TypeError(
                f"f32_list[{idx}] must have dtype float32 for lossless uint32 bitcast, got {arr.dtype}"
            )
        if arr.shape != ref_shape:
            raise ValueError(
                f"f32_list[{idx}] shape {arr.shape} does not match expected shape {ref_shape}"
            )
    for idx, arr in enumerate(i32_tup):
        if arr.dtype != jnp.int32:
            raise TypeError(
                f"i32_list[{idx}] must have dtype int32 for lossless uint32 bitcast, got {arr.dtype}"
            )
        if arr.shape != ref_shape:
            raise ValueError(
                f"i32_list[{idx}] shape {arr.shape} does not match expected shape {ref_shape}"
            )

    out_rank = ndim if tiled else (ndim + 1)
    canon_axis = axis if axis >= 0 else (axis + out_rank)
    if canon_axis < 0 or canon_axis >= out_rank:
        raise ValueError(
            f"axis={axis} out of bounds for input rank {ndim} with tiled={tiled} (out_rank={out_rank})"
        )

    # Single-tensor fast path: avoid stack/slice while keeping identical axis semantics.
    if m + n == 1:
        if m == 1:
            return (
                jax.lax.all_gather(f32_tup[0], axis_name=axis_name, axis=canon_axis, tiled=tiled),
            ), ()
        return (), (
            jax.lax.all_gather(i32_tup[0], axis_name=axis_name, axis=canon_axis, tiled=tiled),
        )

    u32_parts = [jax.lax.bitcast_convert_type(a, jnp.uint32) for a in f32_tup] + [
        jax.lax.bitcast_convert_type(a, jnp.uint32) for a in i32_tup
    ]
    packed_u32 = jnp.stack(u32_parts, axis=0)  # (M + N, *ref_shape)
    gathered_u32 = jax.lax.all_gather(
        packed_u32,
        axis_name=axis_name,
        axis=canon_axis + 1,
        tiled=tiled,
    )

    f32_out = tuple(
        jax.lax.bitcast_convert_type(gathered_u32[k], jnp.float32) for k in range(m)
    )
    i32_out = tuple(
        jax.lax.bitcast_convert_type(gathered_u32[m + k], jnp.int32) for k in range(n)
    )
    return f32_out, i32_out


def all_gather_f32_i32_tp(
    f32_arr: jax.Array,
    i32_arr: jax.Array,
    *,
    axis_name: str = "tp",
    axis: int = -1,
    tiled: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Gather one `float32` tensor and one `int32` tensor of matching shape in ONE collective.

    Replaces back-to-back `(all_gather(vals_f32), all_gather(ids_i32))` pairs in greedy argmax,
    top-64 nucleus candidate gathering (`tiled=True`), and DSpark's 7-step recurrent Markov loop.
    Also accepts `(tuple/list of f32, tuple/list of i32)` by delegating to
    `all_gather_mixed_f32_i32_tp`.
    """
    if isinstance(f32_arr, (tuple, list)) or isinstance(i32_arr, (tuple, list)):
        if not (isinstance(f32_arr, (tuple, list)) and isinstance(i32_arr, (tuple, list))):
            raise TypeError(
                "f32_arr and i32_arr must either both be single jax.Arrays or both be sequences"
            )
        return all_gather_mixed_f32_i32_tp(  # type: ignore[return-value]
            f32_arr, i32_arr, axis_name=axis_name, axis=axis, tiled=tiled
        )

    f_out, i_out = all_gather_mixed_f32_i32_tp(
        (f32_arr,),
        (i32_arr,),
        axis_name=axis_name,
        axis=axis,
        tiled=tiled,
    )
    return f_out[0], i_out[0]
