# cython: annotation_typing=False
"""Algorithm paths of exact Inkling 2 global paged attention.

`dispatch.global_paged_attention_v3` decides which path serves a call. The functions here are those paths:
the Far stage with and without a shared prefix, the Near window read from a ring or from gathered pages,
the current-step K/V stage and the Far + Near + sink merge. Every stage keeps the online-softmax triple
`(acc, m, l)` shaped `(B, H_kv, q_grp, D)`, `(B, H_kv, q_grp)`, `(B, H_kv, q_grp)`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torad_tpu.kernels.attention.common import LOG2E, NEG_INF, _compute_rel_bias_fast
from torad_tpu.kernels.attention.far import (
    blockspec_shared_prefix_splitk_pallas, far_decode_merged_pallas,
)


# ---------------------------------------------------------------------------
# Far stage
# ---------------------------------------------------------------------------
def empty_far_state(q_h: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Far state of a batch with no Far page: `acc = 0`, `m = NEG_INF`, `l = 0`."""
    bsz, h_kv, q_grp, head_dim = q_h.shape
    return (
        jnp.zeros((bsz, h_kv, q_grp, head_dim), dtype=jnp.float32),
        jnp.full((bsz, h_kv, q_grp), NEG_INF, dtype=jnp.float32),
        jnp.zeros((bsz, h_kv, q_grp), dtype=jnp.float32),
    )


def _far_per_sequence(
    q_h: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    bt_in: jax.Array,
    nfar_in: jax.Array,
    *,
    layer_idx: jax.Array | int | None,
    num_splits: int,
    scale: float,
    use_pallas: bool | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return far_decode_merged_pallas(
        q_h,
        k_pages,
        v_pages,
        k_scales,
        v_scales,
        bt_in,
        nfar_in,
        layer_idx=layer_idx,
        num_splits=num_splits,
        scale=scale,
        use_pallas=use_pallas,
    )


def far_pages_per_sequence(
    q_h: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    far_bt: jax.Array,
    far_count: jax.Array,
    *,
    layer_idx: jax.Array | int | None,
    num_splits: int,
    scale: float,
    use_pallas: bool | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Far pages through BlockSpec Split-K, each sequence reading its own pages; skipped when no row has any."""
    has_far = jnp.any(far_count > 0)
    return jax.lax.cond(
        has_far,
        lambda _: _far_per_sequence(
            q_h, k_pages, v_pages, k_scales, v_scales, far_bt, far_count,
            layer_idx=layer_idx, num_splits=num_splits, scale=scale, use_pallas=use_pallas,
        ),
        lambda _: empty_far_state(q_h),
        None,
    )


def far_pages_with_shared_prefix(
    q_h: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    far_bt: jax.Array,
    far_count: jax.Array,
    shared_prefix_pages: int | jax.Array,
    *,
    layer_idx: jax.Array | int | None,
    num_splits: int,
    scale: float,
    use_pallas: bool | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Far pages with the batch-grouped shared-prefix read: the prefix once for all rows, the rest per row."""
    far_max_pages = far_bt.shape[1]
    sp_i32 = jnp.asarray(shared_prefix_pages, dtype=jnp.int32)
    has_far = far_count > 0
    min_positive = jnp.min(jnp.where(has_far, far_count, far_max_pages))
    n_shared = jnp.where(jnp.any(has_far), jnp.clip(sp_i32, 0, min_positive), 0)
    acc_sh, m_sh, l_sh = jax.lax.cond(
        n_shared > 0,
        lambda _: blockspec_shared_prefix_splitk_pallas(
            q_h, k_pages, v_pages, k_scales, v_scales,
            far_bt[jnp.argmax(has_far)], n_shared,
            layer_idx=layer_idx, num_splits=num_splits, scale=scale, use_pallas=use_pallas,
        ),
        lambda _: empty_far_state(q_h),
        None,
    )
    cols = jnp.minimum(jnp.arange(far_max_pages, dtype=jnp.int32) + n_shared, far_max_pages - 1)
    priv_bt = far_bt[:, cols]
    priv_nfar = jnp.maximum(far_count - n_shared, 0)
    acc_pr, m_pr, l_pr = jax.lax.cond(
        jnp.any(priv_nfar > 0),
        lambda _: _far_per_sequence(
            q_h, k_pages, v_pages, k_scales, v_scales, priv_bt, priv_nfar,
            layer_idx=layer_idx, num_splits=num_splits, scale=scale, use_pallas=use_pallas,
        ),
        lambda _: empty_far_state(q_h),
        None,
    )
    # Zero-far rows did not contribute to n_shared and must not attend that prefix.
    m_sh = jnp.where(has_far[:, None, None], m_sh, NEG_INF)
    l_sh = jnp.where(has_far[:, None, None], l_sh, 0)
    acc_sh = jnp.where(has_far[:, None, None, None], acc_sh, 0)
    m_far = jnp.maximum(m_sh, m_pr)
    w_sh = jnp.exp2((m_sh - m_far) * LOG2E)
    w_pr = jnp.exp2((m_pr - m_far) * LOG2E)
    l_far = l_sh * w_sh + l_pr * w_pr
    acc_far = acc_sh * w_sh[:, :, :, None] + acc_pr * w_pr[:, :, :, None]
    m_far = jnp.where(l_far > 0.0, m_far, NEG_INF)
    return acc_far, m_far, l_far


# ---------------------------------------------------------------------------
# Near stage (up to 2 pages starting at num_far_pages)
# ---------------------------------------------------------------------------
def near_tail_pages(block_tables: jax.Array, num_far_pages: jax.Array, *, bsz: int) -> jax.Array:
    """`(B, 2)` physical pages of the Near tail, clamped to the last logical page."""
    max_pages = block_tables.shape[1]
    p0_idx = jnp.minimum(num_far_pages, max_pages - 1)
    p1_idx = jnp.minimum(num_far_pages + 1, max_pages - 1)
    return jnp.stack([
        block_tables[jnp.arange(bsz), p0_idx],
        block_tables[jnp.arange(bsz), p1_idx],
    ], axis=1)  # (B, 2)


def near_window_masks(
    q_pos_g: jax.Array,
    near_k_start: jax.Array,
    q_positions: jax.Array,
    prior_limit_1d: jax.Array,
    *,
    page_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Key positions `k_pos`, query-key distance and the per-key read mask of the `2 * page_size` Near window."""
    k_pos = near_k_start[:, None] + jnp.arange(2 * page_size, dtype=jnp.int32)[None, :]
    dist = q_pos_g[:, :, None] - k_pos[:, None, :]      # (B, q_grp, 2*page_size)
    # Near slots some query may read. The rest (a recycled page's tail, a ring slot left by an
    # earlier session) hold stale K/V/scales; p == 0 there, but 0 * NaN == NaN in `p * v_scale`,
    # so the V scale is zeroed by the same per-key mask before the product.
    near_key_ok = (k_pos < prior_limit_1d[:, None]) & (k_pos <= jnp.max(q_positions, axis=1)[:, None])
    return k_pos, dist, near_key_ok


def near_keys_from_ring(
    near_k_ring: jax.Array,
    near_v_ring: jax.Array,
    near_k_sc: jax.Array,
    near_v_sc: jax.Array,
    near_ring_pos: jax.Array | None,
    k_pos: jax.Array,
    near_key_ok: jax.Array,
    *,
    page_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Near K/V and scales read from the unrotated INT8 ring; ring slots holding another position stop being read."""
    slot_u = jnp.mod(k_pos, 2 * page_size)  # (B, 2048)
    idx_4d = slot_u[:, None, :, None]
    idx_3d = slot_u[:, None, :]
    kn_bf16 = jnp.take_along_axis(near_k_ring, idx_4d, axis=2).astype(jnp.bfloat16)
    vn_bf16 = jnp.take_along_axis(near_v_ring, idx_4d, axis=2).astype(jnp.bfloat16)
    ks_f32 = jnp.take_along_axis(near_k_sc, idx_3d, axis=2).astype(jnp.float32)
    vs_f32 = jnp.take_along_axis(near_v_sc, idx_3d, axis=2).astype(jnp.float32)
    if near_ring_pos is not None:
        rp_u = jnp.take_along_axis(near_ring_pos, slot_u, axis=1)
        near_key_ok = near_key_ok & (rp_u == k_pos)
    return kn_bf16, vn_bf16, ks_f32, vs_f32, near_key_ok


def near_keys_from_pages(
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    num_far_pages: jax.Array,
    *,
    layer_idx: jax.Array | int | None,
    use_pallas: bool | None,
    bsz: int,
    h_kv: int,
    page_size: int,
    head_dim: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Near K/V and scales gathered from the two Near tail pages of the paged pool."""
    near_phys = near_tail_pages(block_tables, num_far_pages, bsz=bsz)

    from torad_tpu.kernels.attention.sliding_window import gather_global_kv_pages_pallas_v3

    kn_g, vn_g, ks_g, vs_g = gather_global_kv_pages_pallas_v3(
        k_pages,
        v_pages,
        k_scales,
        v_scales,
        near_phys.reshape(-1),
        layer_idx=layer_idx,
        use_pallas=use_pallas,
    )
    kn_bf16 = kn_g.reshape(bsz, 2, h_kv, page_size, head_dim).transpose(0, 2, 1, 3, 4).reshape(
        bsz, h_kv, 2 * page_size, head_dim
    )
    vn_bf16 = vn_g.reshape(bsz, 2, h_kv, page_size, head_dim).transpose(0, 2, 1, 3, 4).reshape(
        bsz, h_kv, 2 * page_size, head_dim
    )
    ks_f32 = ks_g.reshape(bsz, 2, h_kv, page_size).transpose(0, 2, 1, 3).reshape(
        bsz, h_kv, 2 * page_size
    ).astype(jnp.float32)
    vs_f32 = vs_g.reshape(bsz, 2, h_kv, page_size).transpose(0, 2, 1, 3).reshape(
        bsz, h_kv, 2 * page_size
    ).astype(jnp.float32)
    return kn_bf16, vn_bf16, ks_f32, vs_f32


def near_window_attention(
    q_h: jax.Array,
    r: jax.Array,
    rel_bias_w: jax.Array,
    q_positions: jax.Array,
    k_pos: jax.Array,
    near_k_start: jax.Array,
    dist: jax.Array,
    near_key_ok: jax.Array,
    kn_bf16: jax.Array,
    vn_bf16: jax.Array,
    ks_f32: jax.Array,
    vs_f32: jax.Array,
    *,
    h_kv: int,
    scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Attend the queries to the Near window with deferred K/V scales; returns `(acc, m, l)`."""
    valid_near = near_key_ok[:, None, :] & (dist >= 0)
    vs_f32 = jnp.where(near_key_ok[:, None, :], vs_f32, 0.0)
    rel_bias = _compute_rel_bias_fast(
        r, rel_bias_w, q_positions, k_pos, h_kv=h_kv, k_start=near_k_start
    )

    near_logits = (
        jnp.einsum(
            "bhqd,bhkd->bhqk", q_h.astype(jnp.bfloat16), kn_bf16, preferred_element_type=jnp.float32
        ) * (ks_f32[:, :, None, :] * scale) + rel_bias
    )
    near_logits = jnp.where(valid_near[:, None, :, :], near_logits, NEG_INF)
    m_near = jnp.max(near_logits, axis=-1)
    p_near = jnp.where(
        valid_near[:, None, :, :],
        jnp.exp2((near_logits - m_near[:, :, :, None]) * LOG2E),
        0.0,
    )
    l_near = jnp.sum(p_near, axis=-1)
    p_near_vs = (p_near * vs_f32[:, :, None, :]).astype(jnp.bfloat16)
    acc_near = jnp.einsum(
        "bhqk,bhkd->bhqd", p_near_vs, vn_bf16, preferred_element_type=jnp.float32
    )
    return acc_near, m_near, l_near


# ---------------------------------------------------------------------------
# Current-step K/V (read-only KV pool path: zero in-loop HBM scatter!)
# ---------------------------------------------------------------------------
def current_step_attention(
    q_h: jax.Array,
    r: jax.Array,
    rel_bias_w: jax.Array,
    q_positions: jax.Array,
    q_pos_g: jax.Array,
    k_new: jax.Array,
    v_new: jax.Array,
    *,
    h_kv: int,
    q_len: int,
    scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Attend the queries to the current step's own K/V in-register; returns `(acc, m, l)`."""
    kc_bf16 = k_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)  # (B, H_kv, Q_len, D)
    vc_bf16 = v_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
    dist_c = q_pos_g[:, :, None] - q_positions[:, None, :]      # (B, q_grp, Q_len)
    valid_c = dist_c >= 0
    rb_c = _compute_rel_bias_fast(
        r, rel_bias_w, q_positions, q_positions,
        h_kv=h_kv, is_self=(q_len == 1 or q_len % 8 == 0),
    )
    lg_c = (
        jnp.einsum("bhqd,bhkd->bhqk", q_h.astype(jnp.bfloat16), kc_bf16, preferred_element_type=jnp.float32)
        * scale + rb_c
    )
    lg_c = jnp.where(valid_c[:, None, :, :], lg_c, NEG_INF)
    m_c = jnp.max(lg_c, axis=-1)
    p_c = jnp.where(valid_c[:, None, :, :], jnp.exp2((lg_c - m_c[:, :, :, None]) * LOG2E), 0.0)
    l_c = jnp.sum(p_c, axis=-1)
    acc_c = jnp.einsum("bhqk,bhkd->bhqd", p_c.astype(jnp.bfloat16), vc_bf16, preferred_element_type=jnp.float32)
    return acc_c, m_c, l_c


def merge_near_with_current_step(
    acc_near: jax.Array,
    m_near: jax.Array,
    l_near: jax.Array,
    acc_c: jax.Array,
    m_c: jax.Array,
    l_c: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Online-softmax merge of the Near state with the current-step state; returns `(acc, m, l)`."""
    m_n2 = jnp.maximum(m_near, m_c)
    wn1 = jnp.exp2((m_near - m_n2) * LOG2E)
    wn2 = jnp.exp2((m_c - m_n2) * LOG2E)
    l_near = l_near * wn1 + l_c * wn2
    acc_near = acc_near * wn1[:, :, :, None] + acc_c * wn2[:, :, :, None]
    m_near = m_n2
    return acc_near, m_near, l_near


# ---------------------------------------------------------------------------
# Online-softmax merge of Far + Near + Attention Sink (virtual logit with V=0!)
# ---------------------------------------------------------------------------
def merge_far_near_sink(
    acc_far: jax.Array,
    m_far: jax.Array,
    l_far: jax.Array,
    acc_near: jax.Array,
    m_near: jax.Array,
    l_near: jax.Array,
    sinks: jax.Array,
    *,
    bsz: int,
    q_len: int,
    h_q: int,
    h_kv: int,
    g_ratio: int,
    q_grp: int,
    head_dim: int,
) -> jax.Array:
    """Normalized `(B, q_len, H_q, D)` bf16 output, before the optional output gate."""
    sinks_h = sinks.astype(jnp.float32).reshape(bsz, q_len, h_kv, g_ratio).transpose(0, 2, 1, 3).reshape(
        bsz, h_kv, q_grp
    )
    m_all = jnp.maximum(jnp.maximum(m_far, m_near), sinks_h)
    w_far = jnp.exp2((m_far - m_all) * LOG2E)
    w_near = jnp.exp2((m_near - m_all) * LOG2E)
    w_sink = jnp.exp2((sinks_h - m_all) * LOG2E)

    l_all = l_far * w_far + l_near * w_near + w_sink
    out_h = (acc_far * w_far[:, :, :, None] + acc_near * w_near[:, :, :, None]) / jnp.maximum(
        l_all[:, :, :, None], 1e-12
    )
    return out_h.reshape(bsz, h_kv, q_len, g_ratio, head_dim).transpose(0, 2, 1, 3, 4).reshape(
        bsz, q_len, h_q, head_dim
    ).astype(jnp.bfloat16)
