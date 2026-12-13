# cython: annotation_typing=False
"""XLA reference attention over KV that is already cached, for chunked prefill.

`dispatch.chunked_prefill_attention_v3` attends each query tile to the prior context (cached pages, or the
unrotated INT8 Near ring) before it attends to the chunk itself. Both reads fold their keys into a running
online-softmax `(m, l, acc)` state. Page gathers respect the caller’s backend selection.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torad_tpu.kernels.attention.common import LOG2E, NEG_INF, _compute_rel_bias_fast
from torad_tpu.kernels.quantization.fwht import fwht_rotate_128


def _scan_prior_pages_for_queries(
    state: tuple[jax.Array, jax.Array, jax.Array],
    q_h: jax.Array,
    r_b: jax.Array,
    q_pos_b: jax.Array,
    q_pos_g: jax.Array,
    rel_bias_w: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_table: jax.Array,
    start_pos_i32: jax.Array,
    first_page: jax.Array,
    n_window_pages: int,
    *,
    is_swa: bool,
    use_pallas: bool | None,
    interpret: bool,
    layer_idx: jax.Array | int | None,
    sliding_window: int,
    scale: float,
    v_means_rot: jax.Array | None = None,
    v_is_fwht_rotated: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Scan `n_window_pages` prior cached KV pages with deferred scale and zero-gather Toeplitz rel_bias."""
    h_kv = k_pages.shape[-3]
    page_size = k_pages.shape[-2]
    n_prior_pages = block_table.shape[0]

    def _scan_prior(carry, p_off):
        m_c, l_c, a_c = carry
        p_i = first_page + p_off
        in_bounds = p_i < n_prior_pages
        safe_p = jnp.minimum(p_i, n_prior_pages - 1)
        phys_p = block_table[safe_p]
        k_start_p = p_i * page_size
        k_pos_p = k_start_p + jnp.arange(page_size, dtype=jnp.int32)
        dist = q_pos_g[:, None] - k_pos_p[None, :]
        # Page slots any query may read (all queries are >= start_pos > k_pos; the earliest query has
        # the loosest window edge). Slots past start_pos are a recycled page's stale tail.
        key_ok_p = in_bounds & (k_pos_p < start_pos_i32)
        if is_swa:
            key_ok_p = key_ok_p & ((jnp.min(q_pos_g) - k_pos_p) < sliding_window)
        valid_p = key_ok_p[None, :] & (dist >= 0)
        if is_swa:
            valid_p = valid_p & (dist < sliding_window)

        has_any = jnp.any(valid_p)

        def _do_page(_):
            from torad_tpu.kernels.attention.sliding_window import (
                gather_global_kv_pages_pallas_v3,
            )

            kp_g, vp_g, ks_g, vs_g = gather_global_kv_pages_pallas_v3(
                k_pages,
                v_pages,
                k_scales,
                v_scales,
                jnp.asarray([phys_p], dtype=jnp.int32),
                layer_idx=layer_idx, use_pallas=use_pallas, interpret=interpret,
            )
            kp_bf16 = kp_g[0]
            vp_bf16 = vp_g[0]
            ks_f32 = ks_g[0].astype(jnp.float32) * scale
            vs_f32 = jnp.where(key_ok_p[None, :], vs_g[0].astype(jnp.float32), 0.0)

            rb = _compute_rel_bias_fast(
                r_b, rel_bias_w, q_pos_b, k_pos_p[None, :],
                h_kv=h_kv, k_start=k_start_p, q_contiguous=True,
            )[0]
            lg = (
                jnp.einsum("hqd,hpd->hqp", q_h, kp_bf16, preferred_element_type=jnp.float32)
                * ks_f32[:, None, :] + rb
            )
            lg = jnp.where(valid_p[None, :, :], lg, NEG_INF)
            p_max = jnp.max(lg, axis=-1)
            m_new = jnp.maximum(m_c, p_max)
            alpha = jnp.exp2((m_c - m_new) * LOG2E)
            probs = jnp.where(valid_p[None, :, :], jnp.exp2((lg - m_new[:, :, None]) * LOG2E), 0.0)
            l_new = l_c * alpha + jnp.sum(probs, axis=-1)
            probs_vs = (probs * vs_f32[:, None, :]).astype(jnp.bfloat16)
            pv_p = jnp.einsum(
                "hqp,hpd->hqd", probs_vs, vp_bf16, preferred_element_type=jnp.float32
            )
            if v_means_rot is not None:
                num_vm_p = int(v_means_rot.shape[1 if v_means_rot.ndim == 5 else 0])
                safe_phys_vm = jnp.clip(phys_p, 0, max(num_vm_p - 1, 0))
                if v_means_rot.ndim == 5:
                    li_vm = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32)
                    vm_p = v_means_rot[li_vm, safe_phys_vm, :, 0, :].astype(jnp.float32)
                else:
                    vm_p = v_means_rot[safe_phys_vm, :, 0, :].astype(jnp.float32)
                pv_p = pv_p + jnp.sum(probs, axis=-1, keepdims=True) * vm_p[:, None, :]
            if v_is_fwht_rotated:
                pv_p = fwht_rotate_128(pv_p, dtype=jnp.float32)
            a_new = a_c * alpha[:, :, None] + pv_p
            return (m_new, l_new, a_new)

        return jax.lax.cond(has_any, _do_page, lambda _: carry, None), None

    out_state, _ = jax.lax.scan(_scan_prior, state, jnp.arange(n_window_pages, dtype=jnp.int32))
    return out_state


def _attend_prior_near_ring_for_queries(
    state: tuple[jax.Array, jax.Array, jax.Array],
    q_h: jax.Array,             # (H_kv, q_sub_grp, D) bf16
    r_b: jax.Array,             # (1, q_sub_len, H_q, 16) bf16
    q_pos_b: jax.Array,         # (1, q_sub_len) int32
    q_pos_g: jax.Array,         # (q_sub_grp,) int32
    rel_bias_w: jax.Array,
    near_k_ring: jax.Array,     # ([1,] H_kv, 2048, D) int8
    near_v_ring: jax.Array,     # ([1,] H_kv, 2048, D) int8
    near_k_sc: jax.Array,       # ([1,] H_kv, 2048) bf16
    near_v_sc: jax.Array,       # ([1,] H_kv, 2048) bf16
    near_ring_pos: jax.Array,   # ([1,] 2048) int32
    start_pos_i32: jax.Array,
    num_far_pages: jax.Array,
    *,
    scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Attend query sub-tile to prior Near tokens `[num_far_pages * 1024 .. start_pos)` from unrotated INT8 ring."""
    m_c, l_c, a_c = state
    h_kv = q_h.shape[0]
    kr_3d = near_k_ring[0] if near_k_ring.ndim == 4 else near_k_ring
    vr_3d = near_v_ring[0] if near_v_ring.ndim == 4 else near_v_ring
    ks_2d = near_k_sc[0] if near_k_sc.ndim == 3 else near_k_sc
    vs_2d = near_v_sc[0] if near_v_sc.ndim == 3 else near_v_sc
    rp_1d = near_ring_pos[0] if near_ring_pos.ndim == 2 else near_ring_pos

    k0_near = num_far_pages * 1024
    u = jnp.arange(2048, dtype=jnp.int32)
    k_pos_u = k0_near + u
    slot_u = jnp.mod(k_pos_u, 2048)
    rp_u = rp_1d[slot_u]
    valid_u = (k_pos_u < start_pos_i32) & (rp_u == k_pos_u)
    valid_p = valid_u[None, :] & (q_pos_g[:, None] >= k_pos_u[None, :])

    def _do_ring(_):
        kp_bf16 = kr_3d[:, slot_u, :].astype(jnp.bfloat16)
        vp_bf16 = vr_3d[:, slot_u, :].astype(jnp.bfloat16)
        ks_f32 = ks_2d[:, slot_u].astype(jnp.float32) * scale
        vs_f32 = jnp.where(valid_u[None, :], vs_2d[:, slot_u].astype(jnp.float32), 0.0)
        rb = _compute_rel_bias_fast(
            r_b, rel_bias_w, q_pos_b, k_pos_u[None, :],
            h_kv=h_kv, k_start=k0_near, q_contiguous=True,
        )[0]
        lg = (
            jnp.einsum("hqd,hpd->hqp", q_h, kp_bf16, preferred_element_type=jnp.float32)
            * ks_f32[:, None, :] + rb
        )
        lg = jnp.where(valid_p[None, :, :], lg, NEG_INF)
        p_max = jnp.max(lg, axis=-1)
        m_new = jnp.maximum(m_c, p_max)
        alpha = jnp.exp2((m_c - m_new) * LOG2E)
        probs = jnp.where(valid_p[None, :, :], jnp.exp2((lg - m_new[:, :, None]) * LOG2E), 0.0)
        l_new = l_c * alpha + jnp.sum(probs, axis=-1)
        probs_vs = (probs * vs_f32[:, None, :]).astype(jnp.bfloat16)
        a_new = a_c * alpha[:, :, None] + jnp.einsum(
            "hqp,hpd->hqd", probs_vs, vp_bf16, preferred_element_type=jnp.float32
        )
        return (m_new, l_new, a_new)

    return jax.lax.cond(jnp.any(valid_p), _do_ring, lambda _: state, None)
