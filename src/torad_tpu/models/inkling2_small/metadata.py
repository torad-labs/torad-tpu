# cython: annotation_typing=False
"""Decode metadata layout and on-device lookahead advancement."""

from __future__ import annotations

from typing import Optional, Tuple
import jax
import jax.numpy as jnp
from torad_tpu.kernels.attention.dispatch import BLOCKSPEC_PAGE_SIZE


PLAIN_META_HDR: int = 11


DEFAULT_PAGE_SIZE: int = int(BLOCKSPEC_PAGE_SIZE)


LCG_MULT_U32: int = 1664525


LCG_INC_U32: int = 1013904223


LCG_MASK_I31: int = 0x7FFFFFFF


def dspark_meta_layout(verify_q: int) -> Tuple[int, int]:
    """Return `(c_base, meta_hdr)` for a DSpark `verify_q = draft_depth + 1` in `[2, 16]`."""
    vq = int(verify_q)
    if vq < 2 or vq > 16:
        raise ValueError(
            f"verify_q must be in [2, 16] (draft_depth in [1, 15]), got {vq}"
        )
    c_base = 4 + 2 * vq
    meta_hdr = c_base + 5
    return c_base, meta_hdr


def advance_rng_seed_lcg_int(seed: int) -> int:
    """Host-side deterministic 32-bit LCG matching `advance_rng_seed_lcg` bit-for-bit."""
    u = int(seed) & 0xFFFFFFFF
    return int((u * LCG_MULT_U32 + LCG_INC_U32) & LCG_MASK_I31)


def advance_rng_seed_lcg(seed: jax.Array) -> jax.Array:
    """Pure-JAX 32-bit LCG step returning a non-negative `int32` seed in `[0, 2**31 - 1]`."""
    u = seed.astype(jnp.uint32)
    nxt = (u * jnp.uint32(LCG_MULT_U32) + jnp.uint32(LCG_INC_U32)) & jnp.uint32(LCG_MASK_I31)
    return nxt.astype(jnp.int32)


def advance_plain_meta_on_device(
    meta: jax.Array,
    next_tokens: jax.Array,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    meta_hdr: int = PLAIN_META_HDR,
    hit_stop: Optional[jax.Array] = None,
) -> jax.Array:
    """Advance packed Plain decode metadata `(B, meta_hdr + pb) int32` by 1 token on device.

    Plain `meta` column layout (`engine.py`, `_PLAIN_META_HDR = 11`):
      - `col 0`:  `tok` (input token ID)
      - `col 1`:  `qpos` (`p = len(sess.token_ids)`)
      - `col 2`:  `slot_id` (preserved)
      - `col 3`:  `valid_batch` (`1` active, `0` padded — cleared to `0` when `hit_stop[row]` is True)
      - `col 4`:  `seq_lens` (`p + 1`)
      - `col 5`:  `write_phys` (`block_tables[row, min(p // page_size, pb - 1)]`)
      - `col 6`:  `write_offs` (`p % page_size`)
      - `col 7`:  `temp_bits` (preserved)
      - `col 8`:  `top_p_bits` (preserved)
      - `col 9`:  `rng_seed` in row 0 (advanced deterministically via 32-bit LCG)
      - `col 10`: `shared_p` in row 0 (preserved)
      - `col meta_hdr..meta_hdr+pb-1`: `block_tables` (preserved)

    Padded rows (`meta[:, 3] == 0`), including `use_shared_prefix` dummy rows, are left
    completely untouched. When `hit_stop` (`(B,) bool`) is provided, any row whose emitted
    token matched a stop token gets `valid_batch = 0` on-device so a pipelined lookahead
    step `t+1` performs ZERO KV/ShortConv/DSpark writes for that slot, preserving clean
    `commit_turn=True` prefix-cache parking!
    """
    ps = int(page_size)
    hdr = int(meta_hdr)
    if ps <= 0:
        raise ValueError(f"page_size must be positive, got {ps}")
    if hdr < PLAIN_META_HDR:
        raise ValueError(f"meta_hdr must be >= {PLAIN_META_HDR}, got {hdr}")
    if meta.ndim != 2:
        raise ValueError(f"meta must be 2D (B, meta_hdr + pb), got shape {meta.shape}")
    bsz = int(meta.shape[0])
    pb = int(meta.shape[1]) - hdr
    if pb <= 0:
        raise ValueError(
            f"meta width {meta.shape[1]} must exceed meta_hdr={hdr} by at least 1 page"
        )
    if next_tokens.ndim != 1 or int(next_tokens.shape[0]) != bsz:
        raise ValueError(
            f"next_tokens must have shape ({bsz},), got {next_tokens.shape}"
        )

    b_idx = jnp.arange(bsz, dtype=jnp.int32)
    valid = meta[:, 3] != jnp.int32(0)
    if hit_stop is not None:
        still_valid = valid & (~hit_stop.astype(jnp.bool_))
    else:
        still_valid = valid

    p_next = meta[:, 1] + jnp.int32(1)
    page_idx = jnp.clip(
        p_next // jnp.int32(ps),
        jnp.int32(0),
        jnp.int32(pb - 1),
    )
    bt = meta[:, hdr:]
    wp_next = bt[b_idx, page_idx]
    wo_next = p_next % jnp.int32(ps)

    tok_col = jnp.where(still_valid, next_tokens.astype(jnp.int32), meta[:, 0])
    pos_col = jnp.where(still_valid, p_next, meta[:, 1])
    sl_col = jnp.where(still_valid, p_next + jnp.int32(1), meta[:, 4])
    wp_col = jnp.where(still_valid, wp_next, meta[:, 5])
    wo_col = jnp.where(still_valid, wo_next, meta[:, 6])
    next_seed = advance_rng_seed_lcg(meta[0, 9])

    meta_next = meta.at[:, 0].set(tok_col)
    meta_next = meta_next.at[:, 1].set(pos_col)
    if hit_stop is not None:
        meta_next = meta_next.at[:, 3].set(jnp.where(still_valid, meta[:, 3], jnp.int32(0)))
    meta_next = meta_next.at[:, 4].set(sl_col)
    meta_next = meta_next.at[:, 5].set(wp_col)
    meta_next = meta_next.at[:, 6].set(wo_col)
    meta_next = meta_next.at[0, 9].set(next_seed)
    return meta_next


def advance_dspark_meta_on_device(
    meta: jax.Array,
    emitted: jax.Array,
    n_accepts: jax.Array,
    *,
    verify_q: int,
    page_size: int = DEFAULT_PAGE_SIZE,
    hit_stop: Optional[jax.Array] = None,
) -> jax.Array:
    """Advance packed DSpark decode metadata `(B, meta_hdr + pb) int32` on device.

    Automatically derives `c_base = 4 + 2 * verify_q` and `meta_hdr = c_base + 5` matching
    `engine.py` for any configurable `draft_depth` in `1..15` (`verify_q = draft_depth + 1`):
      - `col 0`:                          `anchor_tokens` (`emitted[row, n_acc - 1]`)
      - `col 1`:                          `anchor_pos` (`p0_next = p0 + n_acc`)
      - `col 2`:                          `slot_ids` (preserved)
      - `col 3`:                          `valid_batch` (`1` active, `0` padded — cleared to `0` on `hit_stop`)
      - `col 4 .. 4 + verify_q - 1`:      `write_phys` for `pj = p0_next + j`
      - `col 4 + verify_q .. c_base - 1`: `write_offs` for `pj = p0_next + j`
      - `col c_base + 0`:                 `temp_bits` (preserved)
      - `col c_base + 1`:                 `top_p_bits` (preserved)
      - `col c_base + 2`:                 `rng_seed` in row 0 (advanced via 32-bit LCG)
      - `col c_base + 3`:                 `min_survival_bits` in row 0 (preserved)
      - `col c_base + 4`:                 `shared_p` in row 0 (preserved)
      - `col meta_hdr .. meta_hdr+pb-1`:  `block_tables` (preserved)

    Padded rows (`meta[:, 3] == 0`), including `use_shared_prefix` dummy rows, are left
    completely untouched. When `hit_stop` (`(B,) bool`) is provided, any row that hit an
    on-device stop token gets `valid_batch = 0` so a pipelined lookahead step `t+1` performs
    ZERO KV/ShortConv/DSpark writes for that slot, preserving exact prefix-cache parking!
    """
    vq = int(verify_q)
    ps = int(page_size)
    c_base, meta_hdr = dspark_meta_layout(vq)
    if ps <= 0:
        raise ValueError(f"page_size must be positive, got {ps}")
    if meta.ndim != 2:
        raise ValueError(f"meta must be 2D (B, meta_hdr + pb), got shape {meta.shape}")
    bsz = int(meta.shape[0])
    pb = int(meta.shape[1]) - meta_hdr
    if pb <= 0:
        raise ValueError(
            f"meta width {meta.shape[1]} must exceed meta_hdr={meta_hdr} by at least 1 page"
        )
    if emitted.ndim != 2 or int(emitted.shape[0]) != bsz or int(emitted.shape[1]) != vq:
        raise ValueError(
            f"emitted must have shape ({bsz}, {vq}), got {emitted.shape}"
        )
    if n_accepts.ndim != 1 or int(n_accepts.shape[0]) != bsz:
        raise ValueError(
            f"n_accepts must have shape ({bsz},), got {n_accepts.shape}"
        )

    b_idx = jnp.arange(bsz, dtype=jnp.int32)
    valid = meta[:, 3] != jnp.int32(0)
    if hit_stop is not None:
        still_valid = valid & (~hit_stop.astype(jnp.bool_))
    else:
        still_valid = valid
    still_valid_2d = still_valid[:, None]

    n_acc = jnp.clip(n_accepts.astype(jnp.int32), jnp.int32(1), jnp.int32(vq))
    next_anchor = emitted[b_idx, n_acc - jnp.int32(1)].astype(jnp.int32)
    p0_next = meta[:, 1] + n_acc

    j_offs = jnp.arange(vq, dtype=jnp.int32)[None, :]
    pj = p0_next[:, None] + j_offs
    page_idx = jnp.clip(
        pj // jnp.int32(ps),
        jnp.int32(0),
        jnp.int32(pb - 1),
    )
    bt = meta[:, meta_hdr:]
    wp_next = bt[b_idx[:, None], page_idx]
    wo_next = pj % jnp.int32(ps)

    tok_col = jnp.where(still_valid, next_anchor, meta[:, 0])
    pos_col = jnp.where(still_valid, p0_next, meta[:, 1])
    wp_cols = jnp.where(still_valid_2d, wp_next, meta[:, 4 : 4 + vq])
    wo_cols = jnp.where(still_valid_2d, wo_next, meta[:, 4 + vq : c_base])
    next_seed = advance_rng_seed_lcg(meta[0, c_base + 2])

    meta_next = meta.at[:, 0].set(tok_col)
    meta_next = meta_next.at[:, 1].set(pos_col)
    if hit_stop is not None:
        meta_next = meta_next.at[:, 3].set(jnp.where(still_valid, meta[:, 3], jnp.int32(0)))
    meta_next = meta_next.at[:, 4 : 4 + vq].set(wp_cols)
    meta_next = meta_next.at[:, 4 + vq : c_base].set(wo_cols)
    meta_next = meta_next.at[0, c_base + 2].set(next_seed)
    return meta_next
