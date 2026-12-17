"""Opt-in Mini BF16 attention using Small's production kernels.

The attention *mask* is the same as Mini's. The arithmetic is not bit exact:
Small keeps QK, relative logits and the scaled sum in FP32 and rounds
unnormalized softmax weights for PV. Mini rounds those scores and the learned
profile to BF16, then rounds the normalized probabilities before PV.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE as PAGE
from torad_tpu.kernels.attention.dispatch import chunked_prefill_attention_v3
from torad_tpu.kernels.attention.sliding_window import (
    build_swa_prefill_kv_band_v3,
    prefill_flash_band_pallas_v3,
    swa_ring_verify_flash_pallas_v3,
)


def ring_shape(*, local: bool) -> tuple[int, ...]:
    # Small's global near band spans at most two pages before the tile.
    return (1, 8, PAGE if local else 2 * PAGE, 128)


def page_shape(capacity: int) -> tuple[int, ...]:
    return ((capacity + PAGE - 1) // PAGE, 8, PAGE, 128)


@jax.jit
def _seal(pool, ring, page):
    rows = jax.lax.dynamic_slice_in_dim(ring[0], (page % 2) * PAGE, PAGE, axis=1)
    return pool.at[page].set(rows)


def seal_pages(pages, keys, values, start: int, width: int):
    """Publish a completed global page. Reuse the immutable pool otherwise.

    The host already knows both offsets. Keeping the pool out of the layer's
    outputs avoids copying it on every call without donating a branch's history.
    A tile spans at most one page. Its last write is less than two pages
    from the beginning of the page being sealed, even for an unaligned start.
    """
    page = start // PAGE
    if page == (start + width) // PAGE:
        return pages
    return _seal(pages[0], keys, page), _seal(pages[1], values, page)


def attend(
    q, k, v, r, proj, sink, gate, keys, values, start, *, local: bool, pages=None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Attend one contiguous Mini tile; return gated [T,3072], updated K/V rings.

    Pass clipped Q/R (including Mini's global log scaling with floor 8192),
    convolved, clipped K and normalized V, the original [16,1024] projection,
    sink logits and *pre-sigmoid* gate. Caller owns capacity and position:
    [0,start) is committed, start + T <= capacity. Use the previous ring
    before overwriting it. Global pages are in logical order, never recycled.

    For TPU JIT (static local) or Pallas TPU interpretation. Call seal_pages
    with the returned rings after each global tile, outside this JIT.
    """
    t = len(q)
    if not (1 <= t <= 32 or t in (128, PAGE)):
        raise ValueError(f"Expected a Mini tile of 1..32, 128 or {PAGE} rows")
    if (q.shape != (t, 24, 128) or k.shape != (t, 8, 128) or v.shape != k.shape
            or r.shape != (t, 24, 16) or proj.shape != (16, PAGE)
            or sink.shape != (t, 24) or gate.shape != (t, 3072)):
        raise ValueError("Expected Mini Q24/KV8/D128/R16, sink and flat gate logits")
    if keys.shape != ring_shape(local=local) or values.shape != keys.shape:
        raise ValueError("Expected Mini KV rings [1,8,1024 (local) or 2048 (global),128]")
    if local != (pages is None):
        raise ValueError("Only global attention takes a pair of page pools")
    if pages is not None and (pages[0].shape[1:] != (8, PAGE, 128)
                              or pages[1].shape != pages[0].shape or not len(pages[0])):
        raise ValueError("Expected Mini KV pages [P,8,1024,128]")
    operands = (q, k, v, r, proj, sink, gate, keys, values, *(pages or ()))
    if any(x.dtype != jnp.bfloat16 for x in operands):
        raise TypeError("Mini shared attention requires BF16 operands and KV")

    start = jnp.asarray(start, jnp.int32)
    pos = start + jnp.arange(t, dtype=jnp.int32)
    # Latest absolute position in each physical slot. Negative slots are
    # empty. The global kernel excludes pages already consumed by Far.
    width = keys.shape[2]
    last = start - 1
    ring_pos = (last - (last - jnp.arange(width, dtype=jnp.int32)) % width)[None]
    ones = jnp.ones(keys.shape[:-1], jnp.bfloat16)
    if local:
        if t <= 8:
            # Choose Small's verify kernel explicitly: for B=Q=1 the generic
            # TPU dispatcher would instead gate M1's unrounded FP32 output.
            y = swa_ring_verify_flash_pallas_v3(
                q[None], r[None], sink[None], proj.T, keys, values, ones, ones,
                ring_pos, pos[None], k_new=k[None], v_new=v[None], gate=gate[None],
            )
        else:
            # Same band as swa_ring_attention_v3, including partial tiles
            # below that dispatcher's 128-row Flash threshold.
            band = build_swa_prefill_kv_band_v3(
                keys, values, ones, ones, ring_pos, k[None], v[None],
                start[None], q_padded_len=max(t, 128),
            )
            y = prefill_flash_band_pallas_v3(
                q[None], r[None], sink[None], proj.T, *band, start[None],
                is_swa=True, gate=gate[None],
            )
    else:
        # Compact [8,128] unity scales per page/head: no KV quantization.
        # Let Small use long-context Far prefill for a full page (3072
        # grouped queries). Retain two-split Far for the original short
        # shapes. Flash still processes Near in 128-query blocks.
        kp, vp = pages
        scales = jnp.ones((len(kp), 8, 8, 128), jnp.bfloat16)
        y = chunked_prefill_attention_v3(
            q, r, sink, proj.T, k, v, kp, vp, scales, scales,
            jnp.arange(len(kp), dtype=jnp.int32), start,
            is_swa=False, num_splits=None if t == PAGE else 2, use_pallas=True, gate=gate,
            near_k_ring=keys, near_v_ring=values, near_k_sc=ones,
            near_v_sc=ones, near_ring_pos=ring_pos,
        )

    index = (0, jnp.arange(8), pos[:, None] % width)
    keys = keys.at[index].set(k, unique_indices=True)
    values = values.at[index].set(v, unique_indices=True)
    return y.reshape(t, 3072), keys, values
