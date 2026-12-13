# cython: annotation_typing=False
"""Algorithm paths of single-sequence chunked prefill attention (SWA and global).

`dispatch.chunked_prefill_attention_v3` decides which path serves a call. The functions here are those
paths: folding the Far stage into the running state, laying a chunk out in query tiles, and attending the
chunk's own K/V through a sliding window, KV blocks, the whole chunk, or the untiled direct path. Every
attend function takes and returns the online-softmax state `(m, l, acc)` of `(H_kv, rows)`,
`(H_kv, rows)` and `(H_kv, rows, D)`; prior cached context is folded in by `prior_reference.py`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torad_tpu.kernels.attention.common import LOG2E, NEG_INF, _compute_rel_bias_fast
from torad_tpu.models.inkling2_small.config import REL_EXTENT


# ---------------------------------------------------------------------------
# Far stage: kernel outputs -> running state
# ---------------------------------------------------------------------------
def long_context_far_to_state(
    out_f: jax.Array, lse_f: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Far `(m, l, acc)` of the long-context kernel, whose output is already normalized (`l` is 1 where any key)."""
    mf = lse_f
    lf = jnp.where(lse_f > (NEG_INF * 0.5), jnp.float32(1.0), jnp.float32(0.0))
    af = out_f
    return mf, lf, af


def splitk_far_to_state(
    a_s: jax.Array, m_s_raw: jax.Array, l_s_raw: jax.Array, *, q_grp: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Far `(m, l, acc)` from Split-K partials: drop the padded query rows, then merge the splits."""
    a_s = a_s[0, :, :, :q_grp, :]
    m_s_raw = m_s_raw[0, :, :, :q_grp]
    l_s_raw = l_s_raw[0, :, :, :q_grp]

    mf = jnp.max(m_s_raw, axis=0)
    ws = jnp.exp2((m_s_raw - mf[None, :, :]) * LOG2E)
    lf = jnp.sum(l_s_raw * ws, axis=0)
    af = jnp.sum(a_s * ws[:, :, :, None], axis=0)
    return mf, lf, af


def merge_far_into_state(
    state: tuple[jax.Array, jax.Array, jax.Array],
    mf: jax.Array,
    lf: jax.Array,
    af: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Online-softmax merge of a Far `(m, l, acc)` into the running state."""
    m_c, l_c, a_c = state
    m_new = jnp.maximum(m_c, mf)
    w_c = jnp.exp2((m_c - m_new) * LOG2E)
    w_f = jnp.exp2((mf - m_new) * LOG2E)
    l_new = l_c * w_c + lf * w_f
    a_new = a_c * w_c[:, :, None] + af * w_f[:, :, None]
    return (m_new, l_new, a_new)


# ---------------------------------------------------------------------------
# Query tiles and chunk K/V layout
# ---------------------------------------------------------------------------
def tile_prefill_queries(
    q_h: jax.Array,
    r: jax.Array,
    m_cur: jax.Array,
    l_cur: jax.Array,
    acc_cur: jax.Array,
    *,
    n_tiles: int,
    pad_q: int,
    q_tile_size: int,
    g_ratio: int,
    h_kv: int,
    h_q: int,
    head_dim: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pad the chunk by `pad_q` rows and lay queries and their running state out per tile.

    Returns `(q_tiles, r_tiles, m_tiles, l_tiles, acc_tiles)`.
    """
    qt_grp = q_tile_size * g_ratio

    if pad_q > 0:
        pad_grp = pad_q * g_ratio
        q_h_pad = jnp.pad(q_h, ((0, 0), (0, pad_grp), (0, 0)))
        r_pad = jnp.pad(r, ((0, pad_q), (0, 0), (0, 0)))
        m_pad = jnp.pad(m_cur, ((0, 0), (0, pad_grp)))
        l_pad = jnp.pad(l_cur, ((0, 0), (0, pad_grp)), constant_values=1.0)
        acc_pad = jnp.pad(acc_cur, ((0, 0), (0, pad_grp), (0, 0)))
    else:
        q_h_pad, r_pad, m_pad, l_pad, acc_pad = q_h, r, m_cur, l_cur, acc_cur

    q_tiles = q_h_pad.reshape(h_kv, n_tiles, qt_grp, head_dim).transpose(1, 0, 2, 3)
    r_tiles = r_pad.reshape(n_tiles, q_tile_size, h_q, r.shape[-1])
    m_tiles = m_pad.reshape(h_kv, n_tiles, qt_grp).transpose(1, 0, 2)
    l_tiles = l_pad.reshape(h_kv, n_tiles, qt_grp).transpose(1, 0, 2)
    acc_tiles = acc_pad.reshape(h_kv, n_tiles, qt_grp, head_dim).transpose(1, 0, 2, 3)
    return q_tiles, r_tiles, m_tiles, l_tiles, acc_tiles


def pad_chunk_kv_tokens(
    kc: jax.Array, vc: jax.Array, pad: int
) -> tuple[jax.Array, jax.Array]:
    """Zero-pad the token axis of the `(H_kv, tokens, D)` chunk K/V by `pad` rows (no-op when `pad <= 0`)."""
    kc_pad = jnp.pad(kc, ((0, 0), (0, pad), (0, 0))) if pad > 0 else kc
    vc_pad = jnp.pad(vc, ((0, 0), (0, pad), (0, 0))) if pad > 0 else vc
    return kc_pad, vc_pad


# ---------------------------------------------------------------------------
# Current chunk attended per query tile
# ---------------------------------------------------------------------------
def attend_chunk_sliding_window(
    state: tuple[jax.Array, jax.Array, jax.Array],
    q_t: jax.Array,
    r_tb: jax.Array,
    qp_tb: jax.Array,
    qp_t_g: jax.Array,
    rel_bias_w: jax.Array,
    kc_swa: jax.Array,
    vc_swa: jax.Array,
    *,
    q_off: jax.Array,
    q_tile_size: int,
    q_len: int,
    q_padded_len: int,
    win_k: int,
    use_swa_win: bool,
    start_pos_i32: jax.Array,
    sliding_window: int,
    scale: float,
    h_kv: int,
    head_dim: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """SWA layer: the tile attends the chunk keys inside its window (a `win_k` slice once the chunk outgrows it)."""
    m_t, l_t, a_t = state
    if use_swa_win:
        k_win_start = jnp.clip(q_off + q_tile_size - win_k, 0, q_padded_len - win_k)
        kc_w = jax.lax.dynamic_slice(kc_swa, (0, k_win_start, 0), (h_kv, win_k, head_dim))
        vc_w = jax.lax.dynamic_slice(vc_swa, (0, k_win_start, 0), (h_kv, win_k, head_dim))
        k_idx_w = k_win_start + jnp.arange(win_k, dtype=jnp.int32)
        k_start_w = start_pos_i32 + k_win_start
    else:
        kc_w, vc_w = kc_swa, vc_swa
        k_idx_w = jnp.arange(q_len, dtype=jnp.int32)
        k_start_w = start_pos_i32
    kp_w = start_pos_i32 + k_idx_w
    dist_c = qp_t_g[:, None] - kp_w[None, :]
    valid_c = (k_idx_w[None, :] < q_len) & (dist_c >= 0) & (dist_c < sliding_window)
    rb_c = _compute_rel_bias_fast(
        r_tb, rel_bias_w, qp_tb, kp_w[None, :],
        h_kv=h_kv, k_start=k_start_w, q_contiguous=True,
    )[0]
    lg_c = jnp.einsum("hqd,hkd->hqk", q_t, kc_w, preferred_element_type=jnp.float32) * scale + rb_c
    lg_c = jnp.where(valid_c[None, :, :], lg_c, NEG_INF)
    c_max = jnp.max(lg_c, axis=-1)
    m_n = jnp.maximum(m_t, c_max)
    alpha = jnp.exp2((m_t - m_n) * LOG2E)
    probs_c = jnp.where(valid_c[None, :, :], jnp.exp2((lg_c - m_n[:, :, None]) * LOG2E), 0.0)
    l_t = l_t * alpha + jnp.sum(probs_c, axis=-1)
    a_t = a_t * alpha[:, :, None] + jnp.einsum(
        "hqk,hkd->hqd", probs_c.astype(jnp.bfloat16), vc_w, preferred_element_type=jnp.float32
    )
    m_t = m_n
    return m_t, l_t, a_t


def attend_chunk_kv_blocks(
    state: tuple[jax.Array, jax.Array, jax.Array],
    q_t: jax.Array,
    r_tb: jax.Array,
    qp_tb: jax.Array,
    qp_t_g: jax.Array,
    rel_bias_w: jax.Array,
    kc_glob: jax.Array,
    vc_glob: jax.Array,
    *,
    q_off: jax.Array,
    q_tile_size: int,
    q_len: int,
    n_kb: int,
    kv_block_size: int,
    qt_grp: int,
    start_pos_i32: jax.Array,
    scale: float,
    h_kv: int,
    head_dim: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Global layer, long chunk: the tile walks the causally reachable `kv_block_size` blocks of the chunk."""
    m_t, l_t, a_t = state
    n_active_kb = jnp.minimum(
        n_kb, (q_off + q_tile_size + kv_block_size - 1) // kv_block_size
    )

    def _kv_blk_step(kb_i, carry_b):
        m_b, l_b, a_b = carry_b
        k_off = kb_i * kv_block_size
        kc_b = jax.lax.dynamic_slice(kc_glob, (0, k_off, 0), (h_kv, kv_block_size, head_dim))
        vc_b = jax.lax.dynamic_slice(vc_glob, (0, k_off, 0), (h_kv, kv_block_size, head_dim))
        k_idx_b = k_off + jnp.arange(kv_block_size, dtype=jnp.int32)
        kp_b = start_pos_i32 + k_idx_b
        dist_b = qp_t_g[:, None] - kp_b[None, :]
        valid_b = (k_idx_b[None, :] < q_len) & (dist_b >= 0)
        needs_rb = (q_off - (k_off + kv_block_size - 1)) < REL_EXTENT
        rb_b = jax.lax.cond(
            needs_rb,
            lambda _: _compute_rel_bias_fast(
                r_tb, rel_bias_w, qp_tb, kp_b[None, :],
                h_kv=h_kv, k_start=start_pos_i32 + k_off, q_contiguous=True,
            )[0],
            lambda _: jnp.zeros((h_kv, qt_grp, kv_block_size), dtype=jnp.float32),
            None,
        )
        lg_b = jnp.einsum("hqd,hkd->hqk", q_t, kc_b, preferred_element_type=jnp.float32) * scale + rb_b
        lg_b = jnp.where(valid_b[None, :, :], lg_b, NEG_INF)
        b_max = jnp.max(lg_b, axis=-1)
        m_n = jnp.maximum(m_b, b_max)
        alpha = jnp.exp2((m_b - m_n) * LOG2E)
        probs_b = jnp.where(valid_b[None, :, :], jnp.exp2((lg_b - m_n[:, :, None]) * LOG2E), 0.0)
        l_n = l_b * alpha + jnp.sum(probs_b, axis=-1)
        a_n = a_b * alpha[:, :, None] + jnp.einsum(
            "hqk,hkd->hqd", probs_b.astype(jnp.bfloat16), vc_b, preferred_element_type=jnp.float32
        )
        has_vb = jnp.any(valid_b)
        return (
            jnp.where(has_vb, m_n, m_b),
            jnp.where(has_vb, l_n, l_b),
            jnp.where(has_vb, a_n, a_b),
        )

    m_t, l_t, a_t = jax.lax.fori_loop(0, n_active_kb, _kv_blk_step, (m_t, l_t, a_t))
    return m_t, l_t, a_t


def attend_chunk_full(
    state: tuple[jax.Array, jax.Array, jax.Array],
    q_t: jax.Array,
    r_tb: jax.Array,
    qp_tb: jax.Array,
    qp_t_g: jax.Array,
    rel_bias_w: jax.Array,
    kc_glob: jax.Array,
    vc_glob: jax.Array,
    *,
    q_len: int,
    start_pos_i32: jax.Array,
    scale: float,
    h_kv: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Global layer, short chunk: the tile attends every chunk key causally in one block."""
    m_t, l_t, a_t = state
    kp_all = start_pos_i32 + jnp.arange(q_len, dtype=jnp.int32)
    dist_c = qp_t_g[:, None] - kp_all[None, :]
    valid_c = dist_c >= 0
    rb_c = _compute_rel_bias_fast(
        r_tb, rel_bias_w, qp_tb, kp_all[None, :],
        h_kv=h_kv, k_start=start_pos_i32, q_contiguous=True,
    )[0]
    lg_c = jnp.einsum("hqd,hkd->hqk", q_t, kc_glob, preferred_element_type=jnp.float32) * scale + rb_c
    lg_c = jnp.where(valid_c[None, :, :], lg_c, NEG_INF)
    c_max = jnp.max(lg_c, axis=-1)
    m_n = jnp.maximum(m_t, c_max)
    alpha = jnp.exp2((m_t - m_n) * LOG2E)
    probs_c = jnp.where(valid_c[None, :, :], jnp.exp2((lg_c - m_n[:, :, None]) * LOG2E), 0.0)
    l_t = l_t * alpha + jnp.sum(probs_c, axis=-1)
    a_t = a_t * alpha[:, :, None] + jnp.einsum(
        "hqk,hkd->hqd", probs_c.astype(jnp.bfloat16), vc_glob, preferred_element_type=jnp.float32
    )
    m_t = m_n
    return m_t, l_t, a_t


def attend_chunk_direct(
    state: tuple[jax.Array, jax.Array, jax.Array],
    q_h: jax.Array,
    r_b: jax.Array,
    q_pos_b: jax.Array,
    q_pos: jax.Array,
    q_pos_g: jax.Array,
    rel_bias_w: jax.Array,
    k_chunk: jax.Array,
    v_chunk: jax.Array,
    *,
    is_swa: bool,
    sliding_window: int,
    scale: float,
    h_kv: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Untiled path: all queries attend the whole chunk (causal, plus the window on SWA layers)."""
    m_d, l_d, acc_d = state
    kc = k_chunk.transpose(1, 0, 2).astype(jnp.bfloat16)  # (H_kv, q_len, D)
    vc = v_chunk.transpose(1, 0, 2).astype(jnp.bfloat16)
    dist_c = q_pos_g[:, None] - q_pos[None, :]            # (q_grp, q_len)
    valid_c = dist_c >= 0
    if is_swa:
        valid_c = valid_c & (dist_c < sliding_window)
    rb_c = _compute_rel_bias_fast(
        r_b, rel_bias_w, q_pos_b, q_pos_b, h_kv=h_kv, is_self=True
    )[0]
    lg_c = jnp.einsum("hqd,hkd->hqk", q_h, kc, preferred_element_type=jnp.float32) * scale + rb_c
    lg_c = jnp.where(valid_c[None, :, :], lg_c, NEG_INF)
    c_max = jnp.max(lg_c, axis=-1)
    m_new = jnp.maximum(m_d, c_max)
    alpha = jnp.exp2((m_d - m_new) * LOG2E)
    probs_c = jnp.where(valid_c[None, :, :], jnp.exp2((lg_c - m_new[:, :, None]) * LOG2E), 0.0)
    l_new = l_d * alpha + jnp.sum(probs_c, axis=-1)
    a_new = acc_d * alpha[:, :, None] + jnp.einsum(
        "hqk,hkd->hqd", probs_c.astype(jnp.bfloat16), vc, preferred_element_type=jnp.float32
    )
    return m_new, l_new, a_new


# ---------------------------------------------------------------------------
# State -> output rows
# ---------------------------------------------------------------------------
def finalize_prefill_rows(
    l_t: jax.Array,
    a_t: jax.Array,
    *,
    n_rows: int,
    g_ratio: int,
    h_kv: int,
    h_q: int,
    head_dim: int,
) -> jax.Array:
    """Normalize the state and return `(n_rows, H_q, D)` bf16 rows, before the optional output gate."""
    out_h_t = a_t / jnp.maximum(l_t[:, :, None], 1e-12)
    return (
        out_h_t.reshape(h_kv, n_rows, g_ratio, head_dim)
        .transpose(1, 0, 2, 3)
        .reshape(n_rows, h_q, head_dim)
        .astype(jnp.bfloat16)
    )
