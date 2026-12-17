# cython: annotation_typing=False
"""Masked prefill operations for padded query buckets."""

from __future__ import annotations

from torad_tpu.kernels.defaults import DEFAULT_SWA_RING_SIZE
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import jax


def mask_padded_moe_tokens(
    x_ffn: jax.Array,
    valid_batch: jax.Array,
    valid_tok_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Zero padded batch/token activations and return flat `(B * Q,)` bool mask for MoE routing.

    Because `pack_ep_ragged_tiles` filters `is_local = (flat_rw > 0.0) & ...` BEFORE counting
    per-expert tiles, zeroing `topk_w` with `valid_tok_flat[:, None]` guarantees padded positions
    `j >= n_valid` activate **zero** MoE expert tiles.
    """
    import jax.numpy as jnp

    bsz, q_len, _ = x_ffn.shape
    vb_2d = jnp.broadcast_to(valid_batch.astype(jnp.bool_)[:, None], (bsz, q_len))
    tok_mask_2d = vb_2d if valid_tok_mask is None else (vb_2d & valid_tok_mask.astype(jnp.bool_))
    x_masked = jnp.where(tok_mask_2d[:, :, None], x_ffn, jnp.zeros((), dtype=x_ffn.dtype))
    return x_masked, tok_mask_2d.reshape(bsz * q_len)


def extract_trailing_conv_from_inputs(
    past: jax.Array,
    x_in: jax.Array,
    n_valid: jax.Array | None = None,
) -> jax.Array:
    """Extract 3-tap trailing ShortConv state `(B, 3, C)` directly from `(past, x_in)`.

    Bit-for-bit identical to `extract_trailing_conv_state(concat([past, x_in]), n_valid)` without
    keeping the unaligned `(B, 3 + Q, C)` concatenated window live across `dynamic_slice_in_dim`.
    """
    import jax.numpy as jnp

    p_bf16 = past.astype(jnp.bfloat16)
    x_bf16 = x_in.astype(jnp.bfloat16)
    bsz, q_len, _ = x_bf16.shape
    if n_valid is None:
        if q_len >= 3:
            return x_bf16[:, q_len - 3 : q_len, :]
        if q_len == 2:
            return jnp.concatenate([p_bf16[:, 2:3, :], x_bf16], axis=1)
        return jnp.concatenate([p_bf16[:, 1:3, :], x_bf16], axis=1)

    nv = jnp.clip(jnp.broadcast_to(jnp.asarray(n_valid, dtype=jnp.int32), (bsz,)), 1, q_len)
    iota3 = jnp.arange(3, dtype=jnp.int32)
    if bsz == 1:
        pos3 = nv[0] + iota3
        x_idx3 = jnp.clip(pos3 - 3, 0, q_len - 1)
        p_idx3 = jnp.clip(pos3, 0, 2)
        return jnp.where((pos3 < 3)[None, :, None], p_bf16[:, p_idx3, :], x_bf16[:, x_idx3, :])

    b_idx = jnp.arange(bsz, dtype=jnp.int32)[:, None]
    pos_b3 = nv[:, None] + iota3[None, :]
    x_idx_b3 = jnp.clip(pos_b3 - 3, 0, q_len - 1)
    p_idx_b3 = jnp.clip(pos_b3, 0, 2)
    return jnp.where(
        (pos_b3 < 3)[:, :, None],
        p_bf16[b_idx, p_idx_b3, :],
        x_bf16[b_idx, x_idx_b3, :],
    )


def extract_trailing_conv_state(x_win: jax.Array, n_valid: jax.Array) -> jax.Array:
    """Extract the 3-token trailing ShortConv state `[n_valid[b] : n_valid[b] + 3]` per batch row.

    Args:
        x_win:   `(*lead, B, 3 + Q, C)` array returned by `_short_conv_1d` (supports 3D `(B, 3+Q, C)`,
                 4D `(48, B, 3+Q, C)`, or arbitrary leading layer/block axes).
        n_valid: `(B,)` int32 count of valid tokens in `[1, Q]` per batch item.

    Returns:
        `(*lead, B, 3, C)` trailing ShortConv state — bit-for-bit identical to running `n_valid`
        unpadded tokens.
    """
    import jax
    import jax.numpy as jnp

    if x_win.ndim < 3:
        raise ValueError(f"x_win must have rank >= 3 (*lead, B, 3+Q, C), got shape {x_win.shape}")
    win_len = x_win.shape[-2]
    if win_len < 4:
        raise ValueError(f"x_win window axis (-2) must have size >= 4 (3 + Q), got {win_len}")
    bsz = x_win.shape[-3]
    q_len = win_len - 3

    nv = jnp.broadcast_to(jnp.asarray(n_valid, dtype=jnp.int32), (bsz,))
    nv_safe = jnp.clip(nv, 1, q_len)

    if bsz == 1:
        return jax.lax.dynamic_slice_in_dim(x_win, nv_safe[0], 3, axis=-2)

    return jax.vmap(
        lambda w, n_b: jax.lax.dynamic_slice_in_dim(w, n_b, 3, axis=-2),
        in_axes=(-3, 0),
        out_axes=-3,
    )(x_win, nv_safe)


def extract_last_valid_hidden(x: jax.Array, n_valid: jax.Array) -> jax.Array:
    """Extract `[n_valid[b] - 1 : n_valid[b]]` along `axis=-2` for `logits_mode == 'last'`.

    Args:
        x:       `(*lead, B, Q, C)` hidden states or block-residual states `(8, B, Q, D)`.
        n_valid: `(B,)` int32 count of valid tokens in `[1, Q]` per batch item.

    Returns:
        `(*lead, B, 1, C)` hidden state at the last valid token `n_valid[b] - 1` (instead of
        padded index `Q - 1`).
    """
    import jax
    import jax.numpy as jnp

    if x.ndim < 3:
        raise ValueError(f"x must have rank >= 3 (*lead, B, Q, C), got shape {x.shape}")
    q_len = x.shape[-2]
    if q_len < 1:
        raise ValueError(f"x sequence axis (-2) must have size >= 1, got {q_len}")
    bsz = x.shape[-3]

    nv = jnp.broadcast_to(jnp.asarray(n_valid, dtype=jnp.int32), (bsz,))
    last_idx = jnp.clip(nv - 1, 0, q_len - 1)

    if bsz == 1:
        return jax.lax.dynamic_slice_in_dim(x, last_idx[0], 1, axis=-2)

    return jax.vmap(
        lambda h, idx_b: jax.lax.dynamic_slice_in_dim(h, idx_b, 1, axis=-2),
        in_axes=(-3, 0),
        out_axes=-3,
    )(x, last_idx)


def scatter_swa_ring_masked(
    swa_kr: jax.Array,
    swa_vr: jax.Array,
    swa_ks: jax.Array,
    swa_vs: jax.Array,
    swa_ring_pos: jax.Array,
    swa_kq_40: jax.Array,
    swa_vq_40: jax.Array,
    swa_ks_40: jax.Array,
    swa_vs_40: jax.Array,
    slot_ids: jax.Array,
    q_positions: jax.Array,
    valid_tok_mask: jax.Array,
    *,
    ring_size: int = DEFAULT_SWA_RING_SIZE,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Scatter valid SWA KV tokens into the `ring_size` circular buffer with zero wrap collisions.

    Handles both regimes seamlessly:
      1. `Q <= ring_size` (e.g. `16..1024`): invalid positions (`~valid_tok_mask`) receive out-of-bounds
         ring index `ring_size` with `.at[...].set(..., mode="drop")`, so padded tail tokens and
         inactive batch slots NEVER overwrite prior ring entries or collide with active slots.
      2. `Q > ring_size` (e.g. `Q = 2048`, `ring_size = 1024`): slices the trailing `ring_size`
         window `[win_start : win_start + ring_size]` where
         `win_start = clip(last_valid + 1 - ring_size, 0, Q - ring_size)`, ensuring ONLY the newest
         `min(n_valid, ring_size)` valid tokens are scattered with strictly unique ring indices
         (so earlier tokens `[0 .. n_valid - ring_size - 1]` never clobber `[n_valid - ring_size .. n_valid - 1]`
         in parallel XLA scatter).
    """
    import jax
    import jax.numpy as jnp

    if ring_size <= 0:
        raise ValueError(f"ring_size must be > 0, got {ring_size}")
    if swa_kr.shape[3] != ring_size or swa_ring_pos.shape[1] != ring_size:
        raise ValueError(
            f"Ring buffer width mismatch: swa_kr.shape={swa_kr.shape}, "
            f"swa_ring_pos.shape={swa_ring_pos.shape}, ring_size={ring_size}"
        )

    n_swa_layers, bsz, h_kv, q_len, _ = swa_kq_40.shape
    mask_bool = jnp.broadcast_to(valid_tok_mask.astype(jnp.bool_), (bsz, q_len))
    qpos_i32 = jnp.broadcast_to(q_positions.astype(jnp.int32), (bsz, q_len))
    sids_i32 = slot_ids.astype(jnp.int32)

    if q_len > ring_size:
        q_iota = jnp.arange(q_len, dtype=jnp.int32)[None, :]
        last_valid = jnp.max(jnp.where(mask_bool, q_iota, jnp.int32(-1)), axis=1)  # (B,)
        win_start = jnp.clip(last_valid + 1 - ring_size, 0, q_len - ring_size)     # (B,)
        if bsz == 1:
            ws0 = win_start[0]
            win_kq = jax.lax.dynamic_slice_in_dim(swa_kq_40, ws0, ring_size, axis=3)
            win_vq = jax.lax.dynamic_slice_in_dim(swa_vq_40, ws0, ring_size, axis=3)
            win_ks = jax.lax.dynamic_slice_in_dim(swa_ks_40, ws0, ring_size, axis=3)
            win_vs = jax.lax.dynamic_slice_in_dim(swa_vs_40, ws0, ring_size, axis=3)
            win_qpos = jax.lax.dynamic_slice_in_dim(qpos_i32, ws0, ring_size, axis=1)
            win_valid = jax.lax.dynamic_slice_in_dim(mask_bool, ws0, ring_size, axis=1)
        else:
            _slice_kv = jax.vmap(
                lambda a, ws: jax.lax.dynamic_slice_in_dim(a, ws, ring_size, axis=2),
                in_axes=(1, 0),
                out_axes=1,
            )
            _slice_2d = jax.vmap(
                lambda a, ws: jax.lax.dynamic_slice_in_dim(a, ws, ring_size, axis=0),
                in_axes=(0, 0),
                out_axes=0,
            )
            win_kq = _slice_kv(swa_kq_40, win_start)
            win_vq = _slice_kv(swa_vq_40, win_start)
            win_ks = _slice_kv(swa_ks_40, win_start)
            win_vs = _slice_kv(swa_vs_40, win_start)
            win_qpos = _slice_2d(qpos_i32, win_start)
            win_valid = _slice_2d(mask_bool, win_start)
    else:
        win_kq = swa_kq_40
        win_vq = swa_vq_40
        win_ks = swa_ks_40
        win_vs = swa_vs_40
        win_qpos = qpos_i32
        win_valid = mask_bool

    r_idx = jnp.mod(win_qpos, ring_size)
    # Out-of-bounds index `ring_size` drops masked writes in XLA without reading/writing HBM!
    r_safe = jnp.where(win_valid, r_idx, jnp.int32(ring_size))

    l_swa = jnp.arange(n_swa_layers, dtype=jnp.int32)[:, None, None, None]
    s_swa = sids_i32[None, :, None, None]
    h_swa = jnp.arange(h_kv, dtype=jnp.int32)[None, None, :, None]
    r_swa = r_safe[None, :, None, :]

    new_kr = swa_kr.at[l_swa, s_swa, h_swa, r_swa].set(win_kq, mode="drop")
    new_vr = swa_vr.at[l_swa, s_swa, h_swa, r_swa].set(win_vq, mode="drop")
    new_ks = swa_ks.at[l_swa, s_swa, h_swa, r_swa].set(win_ks, mode="drop")
    new_vs = swa_vs.at[l_swa, s_swa, h_swa, r_swa].set(win_vs, mode="drop")
    new_ring_pos = swa_ring_pos.at[sids_i32[:, None], r_safe].set(win_qpos, mode="drop")
    return new_kr, new_vr, new_ks, new_vs, new_ring_pos


def scatter_global_kv_masked(
    g_kp: jax.Array,
    g_vp: jax.Array,
    g_ks: jax.Array,
    g_vs: jax.Array,
    all_gkq: jax.Array,
    all_gvq: jax.Array,
    all_gksc: jax.Array,
    all_gvsc: jax.Array,
    write_phys_pages: jax.Array,
    write_page_offs: jax.Array,
    valid_tok_mask: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Scatter valid global KV tokens into `(L_glob, num_pages, H_kv, page_size, D)` with `mode='drop'`.

    Eliminates prior HBM gather reads before scatter and prevents padded tail positions (`j >= n_valid`)
    from colliding with valid page slots even when `pos + padded_chunk > len(page_table) * page_size`.
    """
    import jax.numpy as jnp

    n_glob, num_pages, h_kv, _, head_dim = g_kp.shape
    n_tok = int(write_phys_pages.size)

    valid_flat = valid_tok_mask.astype(jnp.bool_).reshape(n_tok)
    phys_flat = write_phys_pages.astype(jnp.int32).reshape(n_tok)
    offs_flat = write_page_offs.astype(jnp.int32).reshape(n_tok)
    phys_safe = jnp.where(valid_flat, phys_flat, jnp.int32(num_pages))

    gkq_f = all_gkq.reshape(n_glob, n_tok, h_kv, head_dim)
    gvq_f = all_gvq.reshape(n_glob, n_tok, h_kv, head_dim)
    gksc_f = all_gksc.reshape(n_glob, n_tok, h_kv)
    gvsc_f = all_gvsc.reshape(n_glob, n_tok, h_kv)

    blk_3d = jnp.arange(n_glob, dtype=jnp.int32)[:, None, None]
    phys_3d = phys_safe.reshape(1, n_tok, 1)
    h_3d = jnp.arange(h_kv, dtype=jnp.int32)[None, None, :]
    offs_3d = offs_flat.reshape(1, n_tok, 1)
    zero_3d = jnp.zeros((1, 1, 1), dtype=jnp.int32)

    new_kp = g_kp.at[blk_3d, phys_3d, h_3d, offs_3d].set(gkq_f, mode="drop")
    new_vp = g_vp.at[blk_3d, phys_3d, h_3d, offs_3d].set(gvq_f, mode="drop")
    if int(g_ks.shape[-2]) == 8 and int(g_ks.shape[-1]) == 128 and int(g_kp.shape[-2]) == 1024:
        r_3d = offs_3d >> jnp.int32(7)
        c_3d = offs_3d & jnp.int32(127)
        new_ks = g_ks.at[blk_3d, phys_3d, h_3d, r_3d, c_3d].set(gksc_f, mode="drop")
        new_vs = g_vs.at[blk_3d, phys_3d, h_3d, r_3d, c_3d].set(gvsc_f, mode="drop")
    else:
        new_ks = g_ks.at[blk_3d, phys_3d, h_3d, zero_3d, offs_3d].set(gksc_f, mode="drop")
        new_vs = g_vs.at[blk_3d, phys_3d, h_3d, zero_3d, offs_3d].set(gvsc_f, mode="drop")
    return new_kp, new_vp, new_ks, new_vs


def dspark_swa_ring_valid_mask(
    valid_tok_mask: jax.Array,
    *,
    ring_size: int = DEFAULT_SWA_RING_SIZE,
) -> jax.Array:
    """Restrict `(B, Q)` valid mask to at most the trailing `ring_size` valid tokens per batch row.

    Useful when committing a `Q = 2048` chunk into DSpark's 1024-slot SWA context ring alongside
    its 4096-slot Global context ring.
    """
    import jax.numpy as jnp

    mask_bool = valid_tok_mask.astype(jnp.bool_)
    bsz, q_len = mask_bool.shape
    if q_len <= ring_size:
        return mask_bool
    q_iota = jnp.arange(q_len, dtype=jnp.int32)[None, :]
    last_valid = jnp.max(jnp.where(mask_bool, q_iota, jnp.int32(-1)), axis=1)  # (B,)
    min_keep = last_valid + 1 - ring_size                                       # (B,)
    return mask_bool & (q_iota >= min_keep[:, None])
