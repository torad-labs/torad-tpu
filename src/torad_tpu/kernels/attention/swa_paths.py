# cython: annotation_typing=False
"""Algorithm paths of exact O(1) SWA ring attention (`window = 1024`) for the local layers.

`dispatch.swa_ring_attention_v3` decides which path serves a call. The functions here are those paths: the
masked verify launch and the XLA reference paths, tiled (`q_len > q_tile_size`) or direct, each with or
without the current step's own K/V. The ring scales arrive already deferred (`ks_ring_f32` carries the
softmax scale) and every path returns the bf16 output before the optional output gate.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torad_tpu.kernels.attention.common import LOG2E, NEG_INF, _compute_rel_bias_fast


# ---------------------------------------------------------------------------
# Fused verify kernel with per-row validity (`n_valid_tokens`)
# ---------------------------------------------------------------------------
def swa_verify_flash_masked(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_ring: jax.Array,
    v_ring: jax.Array,
    k_ring_sc: jax.Array,
    v_ring_sc: jax.Array,
    ring_pos: jax.Array,
    q_positions: jax.Array,
    k_new: jax.Array,
    v_new: jax.Array,
    gate: jax.Array | None,
    nv_vec: jax.Array,
    *,
    sliding_window: int,
    interpret: bool,
) -> jax.Array:
    """Verify launch over only the first `nv_vec[b]` query rows of each sequence; padded rows come back zero."""
    from torad_tpu.kernels.attention.sliding_window import (
        swa_ring_verify_flash_pallas_v3,
    )

    q_len = q.shape[1]
    q_valid_2d = jnp.arange(q_len, dtype=jnp.int32)[None, :] < nv_vec[:, None]
    m4 = q_valid_2d[:, :, None, None]
    m3 = q_valid_2d[:, :, None]
    q_m = jnp.where(m4, q, jnp.bfloat16(0.0))
    r_m = jnp.where(m4, r, jnp.bfloat16(0.0))
    sk_m = jnp.where(m3, sinks, jnp.asarray(0, dtype=sinks.dtype))
    kn_m = jnp.where(m4, k_new, jnp.bfloat16(0.0))
    vn_m = jnp.where(m4, v_new, jnp.bfloat16(0.0))
    gt_m = jnp.where(m3, gate, jnp.bfloat16(0.0)) if gate is not None else None
    out_v = swa_ring_verify_flash_pallas_v3(
        q_m, r_m, sk_m, rel_bias_w, k_ring, v_ring, k_ring_sc, v_ring_sc, ring_pos, q_positions,
        k_new=kn_m, v_new=vn_m, sliding_window=sliding_window, gate=gt_m, interpret=interpret,
    )
    return jnp.where(m4, out_v, jnp.bfloat16(0.0))


# ---------------------------------------------------------------------------
# XLA reference: query layouts
# ---------------------------------------------------------------------------
def _tile_swa_queries(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    q_positions: jax.Array,
    *,
    h_kv: int,
    q_tile_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pad `q_len` up to whole `q_tile_size` tiles and lay queries out per tile.

    Returns `(q_tiles, r_tiles, sinks_tiles, qp_tiles, qp_pad_in)`; `qp_pad_in` is `q_positions` extended
    past the last query by consecutive positions.
    """
    bsz, q_len, h_q, head_dim = q.shape
    g_ratio = h_q // h_kv
    n_tiles = (q_len + q_tile_size - 1) // q_tile_size
    q_padded_len = n_tiles * q_tile_size
    pad_q = q_padded_len - q_len
    qt_grp = q_tile_size * g_ratio

    if pad_q > 0:
        q_pad_in = jnp.pad(q, ((0, 0), (0, pad_q), (0, 0), (0, 0)))
        r_pad_in = jnp.pad(r, ((0, 0), (0, pad_q), (0, 0), (0, 0)))
        sinks_pad_in = jnp.pad(sinks, ((0, 0), (0, pad_q), (0, 0)))
        qp_tail = q_positions[:, -1:] + jnp.arange(1, pad_q + 1, dtype=jnp.int32)[None, :]
        qp_pad_in = jnp.concatenate([q_positions, qp_tail], axis=1)
    else:
        q_pad_in, r_pad_in, sinks_pad_in, qp_pad_in = q, r, sinks, q_positions

    q_tiles = (
        q_pad_in.astype(jnp.bfloat16)
        .reshape(bsz, n_tiles, q_tile_size, h_kv, g_ratio, head_dim)
        .transpose(1, 0, 3, 2, 4, 5)
        .reshape(n_tiles, bsz, h_kv, qt_grp, head_dim)
    )
    r_tiles = r_pad_in.reshape(bsz, n_tiles, q_tile_size, h_q, r.shape[-1]).transpose(1, 0, 2, 3, 4)
    sinks_tiles = (
        sinks_pad_in.astype(jnp.float32)
        .reshape(bsz, n_tiles, q_tile_size, h_kv, g_ratio)
        .transpose(1, 0, 3, 2, 4)
        .reshape(n_tiles, bsz, h_kv, qt_grp)
    )
    qp_tiles = qp_pad_in.reshape(bsz, n_tiles, q_tile_size).transpose(1, 0, 2)
    return q_tiles, r_tiles, sinks_tiles, qp_tiles, qp_pad_in


def _direct_query_layout(
    q: jax.Array,
    sinks: jax.Array,
    q_positions: jax.Array,
    *,
    h_kv: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Queries, their positions and sinks grouped per KV head for the untiled path: `(q_h, q_pos_g, sinks_h)`."""
    bsz, q_len, h_q, head_dim = q.shape
    g_ratio = h_q // h_kv
    q_grp = q_len * g_ratio
    q_h = (
        q.reshape(bsz, q_len, h_kv, g_ratio, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, q_grp, head_dim)
        .astype(jnp.bfloat16)
    )
    q_pos_g = jnp.repeat(q_positions, g_ratio, axis=1)  # (B, q_grp)
    sinks_h = sinks.astype(jnp.float32).reshape(bsz, q_len, h_kv, g_ratio).transpose(0, 2, 1, 3).reshape(
        bsz, h_kv, q_grp
    )
    return q_h, q_pos_g, sinks_h


# ---------------------------------------------------------------------------
# XLA reference: tiled large-Q prefill (`q_len > q_tile_size`, bounded `O(q_tile * (1024 + q_tile))` VMEM!)
# ---------------------------------------------------------------------------
def swa_tiled_with_current_chunk(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_ring: jax.Array,
    v_ring: jax.Array,
    ring_pos: jax.Array,
    q_positions: jax.Array,
    k_new: jax.Array,
    v_new: jax.Array,
    ks_ring_f32: jax.Array,
    vs_ring_f32: jax.Array,
    *,
    sliding_window: int,
    q_tile_size: int,
    scale: float,
) -> jax.Array:
    """Each query tile attends the prior ring, then the chunk's own K/V (windowed when the chunk outgrows it)."""
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = k_ring.shape[1]
    g_ratio = h_q // h_kv
    n_tiles = (q_len + q_tile_size - 1) // q_tile_size
    q_padded_len = n_tiles * q_tile_size
    pad_q = q_padded_len - q_len
    qt_grp = q_tile_size * g_ratio

    q_tiles, r_tiles, sinks_tiles, qp_tiles, qp_pad_in = _tile_swa_queries(
        q, r, sinks, q_positions, h_kv=h_kv, q_tile_size=q_tile_size
    )

    q_pos_min = jnp.min(q_positions, axis=1)  # (B,) unpadded start of chunk
    win_k = sliding_window + q_tile_size
    use_k_window = q_padded_len > win_k
    if use_k_window:
        if pad_q > 0:
            kc_all = jnp.pad(k_new, ((0, 0), (0, pad_q), (0, 0), (0, 0))).transpose(0, 2, 1, 3).astype(jnp.bfloat16)
            vc_all = jnp.pad(v_new, ((0, 0), (0, pad_q), (0, 0), (0, 0))).transpose(0, 2, 1, 3).astype(jnp.bfloat16)
        else:
            kc_all = k_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
            vc_all = v_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
    else:
        kc_all = k_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
        vc_all = v_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)

    def _scan_tile_with_new(_, scan_inp):
        t_idx, q_t, r_t, sinks_t, qp_t = scan_inp
        qp_t_g = jnp.repeat(qp_t, g_ratio, axis=1)  # (B, qt_grp)
        tile_q_min = jnp.min(qp_t, axis=1)          # (B,)
        # Ring slots any query of this tile reads (every query is >= q_pos_min > ring_pos, so
        # only the window's lower edge depends on the query, and the earliest query is loosest).
        ring_ok_t = (
            (ring_pos >= 0)
            & (ring_pos < q_pos_min[:, None])
            & ((tile_q_min[:, None] - ring_pos) < sliding_window)
        )
        has_ring_t = jnp.any(ring_ok_t)

        def _do_ring_t(_):
            dist = qp_t_g[:, :, None] - ring_pos[:, None, :]
            valid = (
                (ring_pos[:, None, :] >= 0)
                & (ring_pos[:, None, :] < q_pos_min[:, None, None])
                & (dist >= 0)
                & (dist < sliding_window)
            )
            rb_r = _compute_rel_bias_fast(r_t, rel_bias_w, qp_t, ring_pos, h_kv=h_kv)
            lg_r = (
                jnp.einsum(
                    "bhqd,bhwd->bhqw", q_t, k_ring.astype(jnp.bfloat16), preferred_element_type=jnp.float32
                ) * ks_ring_f32[:, :, None, :] + rb_r
            )
            lg_r = jnp.where(valid[:, None, :, :], lg_r, NEG_INF)
            m_r = jnp.max(lg_r, axis=-1)
            p_r = jnp.where(
                valid[:, None, :, :],
                jnp.exp2((lg_r - m_r[:, :, :, None]) * LOG2E),
                0.0,
            )
            l_r = jnp.sum(p_r, axis=-1)
            vs_ok = jnp.where(ring_ok_t[:, None, :], vs_ring_f32, 0.0)
            p_r_vs = (p_r * vs_ok[:, :, None, :]).astype(jnp.bfloat16)
            acc_r = jnp.einsum(
                "bhqw,bhwd->bhqd", p_r_vs, v_ring.astype(jnp.bfloat16), preferred_element_type=jnp.float32
            )
            return m_r, l_r, acc_r

        def _empty_ring_t(_):
            return (
                jnp.full((bsz, h_kv, qt_grp), NEG_INF, dtype=jnp.float32),
                jnp.zeros((bsz, h_kv, qt_grp), dtype=jnp.float32),
                jnp.zeros((bsz, h_kv, qt_grp, head_dim), dtype=jnp.float32),
            )

        m_r, l_r, acc_r = jax.lax.cond(has_ring_t, _do_ring_t, _empty_ring_t, None)

        if use_k_window:
            k_win_start = jnp.clip((t_idx + 1) * q_tile_size - win_k, 0, q_padded_len - win_k)
            kc_w = jax.lax.dynamic_slice(kc_all, (0, 0, k_win_start, 0), (bsz, h_kv, win_k, head_dim))
            vc_w = jax.lax.dynamic_slice(vc_all, (0, 0, k_win_start, 0), (bsz, h_kv, win_k, head_dim))
            kp_w = jax.lax.dynamic_slice(qp_pad_in, (0, k_win_start), (bsz, win_k))
            k_in_bounds = (k_win_start + jnp.arange(win_k, dtype=jnp.int32)) < q_len
            dist_c = qp_t_g[:, :, None] - kp_w[:, None, :]
            valid_c = k_in_bounds[None, None, :] & (dist_c >= 0) & (dist_c < sliding_window)
            rb_c = _compute_rel_bias_fast(
                r_t, rel_bias_w, qp_t, kp_w, h_kv=h_kv, k_start=kp_w[:, 0], q_contiguous=True
            )
        else:
            kc_w = kc_all
            vc_w = vc_all
            kp_w = q_positions
            dist_c = qp_t_g[:, :, None] - kp_w[:, None, :]
            valid_c = (dist_c >= 0) & (dist_c < sliding_window)
            rb_c = _compute_rel_bias_fast(
                r_t, rel_bias_w, qp_t, kp_w, h_kv=h_kv, k_start=kp_w[:, 0], q_contiguous=True
            )

        lg_c = (
            jnp.einsum("bhqd,bhkd->bhqk", q_t, kc_w, preferred_element_type=jnp.float32) * scale + rb_c
        )
        lg_c = jnp.where(valid_c[:, None, :, :], lg_c, NEG_INF)
        m_c = jnp.max(lg_c, axis=-1)
        p_c = jnp.where(
            valid_c[:, None, :, :],
            jnp.exp2((lg_c - m_c[:, :, :, None]) * LOG2E),
            0.0,
        )
        l_c = jnp.sum(p_c, axis=-1)
        acc_c = jnp.einsum(
            "bhqk,bhkd->bhqd", p_c.astype(jnp.bfloat16), vc_w, preferred_element_type=jnp.float32
        )

        m_all = jnp.maximum(jnp.maximum(m_r, m_c), sinks_t)
        w_r = jnp.exp2((m_r - m_all) * LOG2E)
        w_c = jnp.exp2((m_c - m_all) * LOG2E)
        w_s = jnp.exp2((sinks_t - m_all) * LOG2E)
        l_all = l_r * w_r + l_c * w_c + w_s
        out_h = (acc_r * w_r[:, :, :, None] + acc_c * w_c[:, :, :, None]) / jnp.maximum(
            l_all[:, :, :, None], 1e-12
        )
        out_t = (
            out_h.reshape(bsz, h_kv, q_tile_size, g_ratio, head_dim)
            .transpose(0, 2, 1, 3, 4)
            .reshape(bsz, q_tile_size, h_q, head_dim)
            .astype(jnp.bfloat16)
        )
        return None, out_t

    _, out_tiles = jax.lax.scan(
        _scan_tile_with_new,
        None,
        (jnp.arange(n_tiles, dtype=jnp.int32), q_tiles, r_tiles, sinks_tiles, qp_tiles),
    )
    return out_tiles.transpose(1, 0, 2, 3, 4).reshape(bsz, q_padded_len, h_q, head_dim)[:, :q_len, :, :]


def swa_tiled_ring_only(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_ring: jax.Array,
    v_ring: jax.Array,
    ring_pos: jax.Array,
    q_positions: jax.Array,
    ks_ring_f32: jax.Array,
    vs_ring_f32: jax.Array,
    *,
    sliding_window: int,
    q_tile_size: int,
) -> jax.Array:
    """Each query tile attends the ring alone, which already holds the chunk's own K/V."""
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = k_ring.shape[1]
    g_ratio = h_q // h_kv
    n_tiles = (q_len + q_tile_size - 1) // q_tile_size
    q_padded_len = n_tiles * q_tile_size

    q_tiles, r_tiles, sinks_tiles, qp_tiles, _ = _tile_swa_queries(
        q, r, sinks, q_positions, h_kv=h_kv, q_tile_size=q_tile_size
    )

    def _scan_tile_ring_only(_, scan_inp):
        q_t, r_t, sinks_t, qp_t = scan_inp
        qp_t_g = jnp.repeat(qp_t, g_ratio, axis=1)
        dist = qp_t_g[:, :, None] - ring_pos[:, None, :]
        valid = (ring_pos[:, None, :] >= 0) & (dist >= 0) & (dist < sliding_window)
        rb = _compute_rel_bias_fast(r_t, rel_bias_w, qp_t, ring_pos, h_kv=h_kv)
        logits = (
            jnp.einsum(
                "bhqd,bhwd->bhqw", q_t, k_ring.astype(jnp.bfloat16), preferred_element_type=jnp.float32
            ) * ks_ring_f32[:, :, None, :] + rb
        )
        logits = jnp.where(valid[:, None, :, :], logits, NEG_INF)
        m_max = jnp.maximum(jnp.max(logits, axis=-1), sinks_t)
        probs = jnp.where(valid[:, None, :, :], jnp.exp2((logits - m_max[:, :, :, None]) * LOG2E), 0.0)
        l_sum = jnp.sum(probs, axis=-1) + jnp.exp2((sinks_t - m_max) * LOG2E)
        vs_ok = jnp.where(jnp.any(valid, axis=1)[:, None, :], vs_ring_f32, 0.0)
        probs_vs = (probs * vs_ok[:, :, None, :]).astype(jnp.bfloat16)
        out_h = jnp.einsum(
            "bhqw,bhwd->bhqd", probs_vs, v_ring.astype(jnp.bfloat16), preferred_element_type=jnp.float32
        ) / jnp.maximum(l_sum[:, :, :, None], 1e-12)
        out_t = (
            out_h.reshape(bsz, h_kv, q_tile_size, g_ratio, head_dim)
            .transpose(0, 2, 1, 3, 4)
            .reshape(bsz, q_tile_size, h_q, head_dim)
            .astype(jnp.bfloat16)
        )
        return None, out_t

    _, out_tiles = jax.lax.scan(
        _scan_tile_ring_only, None, (q_tiles, r_tiles, sinks_tiles, qp_tiles)
    )
    return out_tiles.transpose(1, 0, 2, 3, 4).reshape(bsz, q_padded_len, h_q, head_dim)[:, :q_len, :, :]


# ---------------------------------------------------------------------------
# XLA reference: direct path (`q_len <= q_tile_size`, e.g. Q=1 decode, Q=8 DSpark verify, small chunks)
# ---------------------------------------------------------------------------
def swa_direct_with_current_chunk(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_ring: jax.Array,
    v_ring: jax.Array,
    ring_pos: jax.Array,
    q_positions: jax.Array,
    k_new: jax.Array,
    v_new: jax.Array,
    ks_ring_f32: jax.Array,
    vs_ring_f32: jax.Array,
    *,
    sliding_window: int,
    scale: float,
) -> jax.Array:
    """Ring state and the chunk's own K/V state, merged with the sink."""
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = k_ring.shape[1]
    g_ratio = h_q // h_kv
    q_grp = q_len * g_ratio
    q_h, q_pos_g, sinks_h = _direct_query_layout(q, sinks, q_positions, h_kv=h_kv)

    q_pos_min = jnp.min(q_positions, axis=1)  # (B,)
    # Ring slots any query reads (all queries are >= q_pos_min > ring_pos; the earliest has the
    # loosest window edge). Other slots may hold a previous session's NaN V scale.
    ring_ok = (
        (ring_pos >= 0) & (ring_pos < q_pos_min[:, None]) & ((q_pos_min[:, None] - ring_pos) < sliding_window)
    )

    def _run_ring(_):
        dist = q_pos_g[:, :, None] - ring_pos[:, None, :]  # (B, q_grp, W)
        valid = (
            (ring_pos[:, None, :] >= 0)
            & (ring_pos[:, None, :] < q_pos_min[:, None, None])
            & (dist >= 0)
            & (dist < sliding_window)
        )
        rel_bias = _compute_rel_bias_fast(r, rel_bias_w, q_positions, ring_pos, h_kv=h_kv)
        logits = (
            jnp.einsum(
                "bhqd,bhwd->bhqw", q_h, k_ring.astype(jnp.bfloat16), preferred_element_type=jnp.float32
            ) * ks_ring_f32[:, :, None, :]
            + rel_bias
        )
        logits = jnp.where(valid[:, None, :, :], logits, NEG_INF)
        m_r = jnp.max(logits, axis=-1)
        p_r = jnp.where(
            valid[:, None, :, :],
            jnp.exp2((logits - m_r[:, :, :, None]) * LOG2E),
            0.0,
        )
        l_r = jnp.sum(p_r, axis=-1)
        vs_ok = jnp.where(ring_ok[:, None, :], vs_ring_f32, 0.0)
        p_r_vs = (p_r * vs_ok[:, :, None, :]).astype(jnp.bfloat16)
        acc_r = jnp.einsum(
            "bhqw,bhwd->bhqd", p_r_vs, v_ring.astype(jnp.bfloat16), preferred_element_type=jnp.float32
        )
        return m_r, l_r, acc_r

    if q_len <= 16:
        # Decode / verify-8 fast path: ring is always valid after prompt pos>=1 (and masked
        # safely to 0.0 when empty), so skipping 40x jax.lax.cond saves -0.16ms and unlocks fusion!
        m_ring, l_ring, acc_ring = _run_ring(None)
    else:
        has_ring = jnp.any(ring_ok)

        def _empty_ring(_):
            return (
                jnp.full((bsz, h_kv, q_grp), NEG_INF, dtype=jnp.float32),
                jnp.zeros((bsz, h_kv, q_grp), dtype=jnp.float32),
                jnp.zeros((bsz, h_kv, q_grp, head_dim), dtype=jnp.float32),
            )

        m_ring, l_ring, acc_ring = jax.lax.cond(has_ring, _run_ring, _empty_ring, None)

    kc_bf16 = k_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)  # (B, H_kv, Q_len, D)
    vc_bf16 = v_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
    dist_c = q_pos_g[:, :, None] - q_positions[:, None, :]      # (B, q_grp, Q_len)
    valid_c = (dist_c >= 0) & (dist_c < sliding_window)
    rb_c = _compute_rel_bias_fast(
        r, rel_bias_w, q_positions, q_positions,
        h_kv=h_kv, is_self=(q_len == 1 or q_len % 8 == 0),
    )
    lg_c = (
        jnp.einsum("bhqd,bhkd->bhqk", q_h, kc_bf16, preferred_element_type=jnp.float32) * scale
        + rb_c
    )
    lg_c = jnp.where(valid_c[:, None, :, :], lg_c, NEG_INF)
    m_new = jnp.max(lg_c, axis=-1)
    p_new = jnp.where(
        valid_c[:, None, :, :],
        jnp.exp2((lg_c - m_new[:, :, :, None]) * LOG2E),
        0.0,
    )
    l_new = jnp.sum(p_new, axis=-1)
    acc_new = jnp.einsum(
        "bhqk,bhkd->bhqd", p_new.astype(jnp.bfloat16), vc_bf16, preferred_element_type=jnp.float32
    )

    m_all = jnp.maximum(jnp.maximum(m_ring, m_new), sinks_h)
    w_ring = jnp.exp2((m_ring - m_all) * LOG2E)
    w_new = jnp.exp2((m_new - m_all) * LOG2E)
    w_sink = jnp.exp2((sinks_h - m_all) * LOG2E)
    l_all = l_ring * w_ring + l_new * w_new + w_sink
    out_h = (acc_ring * w_ring[:, :, :, None] + acc_new * w_new[:, :, :, None]) / jnp.maximum(
        l_all[:, :, :, None], 1e-12
    )
    out = out_h.reshape(bsz, h_kv, q_len, g_ratio, head_dim).transpose(0, 2, 1, 3, 4).reshape(
        bsz, q_len, h_q, head_dim
    )
    return out.astype(jnp.bfloat16)


def swa_direct_ring_only(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_ring: jax.Array,
    v_ring: jax.Array,
    ring_pos: jax.Array,
    q_positions: jax.Array,
    ks_ring_f32: jax.Array,
    vs_ring_f32: jax.Array,
    *,
    sliding_window: int,
) -> jax.Array:
    """Attend the ring alone, which already holds the chunk's own K/V, with the sink in the softmax."""
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = k_ring.shape[1]
    g_ratio = h_q // h_kv
    q_h, q_pos_g, sinks_h = _direct_query_layout(q, sinks, q_positions, h_kv=h_kv)

    dist = q_pos_g[:, :, None] - ring_pos[:, None, :]   # (B, q_grp, W)
    valid = (ring_pos[:, None, :] >= 0) & (dist >= 0) & (dist < sliding_window)

    rel_bias = _compute_rel_bias_fast(r, rel_bias_w, q_positions, ring_pos, h_kv=h_kv)

    logits = (
        jnp.einsum(
            "bhqd,bhwd->bhqw", q_h, k_ring.astype(jnp.bfloat16), preferred_element_type=jnp.float32
        ) * ks_ring_f32[:, :, None, :]
        + rel_bias
    )
    logits = jnp.where(valid[:, None, :, :], logits, NEG_INF)

    m_max = jnp.maximum(jnp.max(logits, axis=-1), sinks_h)
    probs = jnp.where(valid[:, None, :, :], jnp.exp2((logits - m_max[:, :, :, None]) * LOG2E), 0.0)
    l_sum = jnp.sum(probs, axis=-1) + jnp.exp2((sinks_h - m_max) * LOG2E)
    vs_ok = jnp.where(jnp.any(valid, axis=1)[:, None, :], vs_ring_f32, 0.0)
    probs_vs = (probs * vs_ok[:, :, None, :]).astype(jnp.bfloat16)
    out_h = jnp.einsum(
        "bhqw,bhwd->bhqd", probs_vs, v_ring.astype(jnp.bfloat16), preferred_element_type=jnp.float32
    ) / jnp.maximum(l_sum[:, :, :, None], 1e-12)
    out = out_h.reshape(bsz, h_kv, q_len, g_ratio, head_dim).transpose(0, 2, 1, 3, 4).reshape(
        bsz, q_len, h_q, head_dim
    )
    return out.astype(jnp.bfloat16)
