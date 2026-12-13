# cython: annotation_typing=False
"""Device programs for resetting, extracting and restoring slots and pages."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from torad_tpu.cache.paging.transfer import (
    QuestPageBoundsV3,
    reset_quest_page_bounds_v3,
    restored_page_quest_bounds_v3,
)
from torad_tpu.models.inkling2_small.state import SessionSlotStatesV3


def build_reset_slot_fn(mesh: Mesh):
    def _body(slots, slot_id):
        slots = jax.tree.map(lambda a: a[0], slots)
        slots = SessionSlotStatesV3(
            swa_k_ring=slots.swa_k_ring,
            swa_v_ring=slots.swa_v_ring,
            swa_k_sc=slots.swa_k_sc,
            swa_v_sc=slots.swa_v_sc,
            swa_ring_pos=slots.swa_ring_pos.at[slot_id].set(jnp.int32(-1)),
            conv_k=slots.conv_k.at[:, slot_id].set(jnp.bfloat16(0.0)),
            conv_v=slots.conv_v.at[:, slot_id].set(jnp.bfloat16(0.0)),
            conv_attn_post=slots.conv_attn_post.at[:, slot_id].set(jnp.bfloat16(0.0)),
            conv_ffn_post=slots.conv_ffn_post.at[:, slot_id].set(jnp.bfloat16(0.0)),
        )
        return jax.tree.map(lambda a: a[None, ...], slots)

    return jax.jit(
        jax.shard_map(_body, mesh=mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False),
        donate_argnums=(0,),
    )


def build_reset_dkv_slot_fn(mesh: Mesh):
    def _body(dkv, slot_id):
        dkv = jax.tree.map(lambda a: a[0], dkv)
        dkv = dkv._replace(
            ctx_pos_swa=dkv.ctx_pos_swa.at[slot_id].set(jnp.int32(-1)),
            last_f_rnn=dkv.last_f_rnn.at[slot_id].set(jnp.bfloat16(0.0)),
        )
        return jax.tree.map(lambda a: a[None, ...], dkv)

    return jax.jit(
        jax.shard_map(_body, mesh=mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False),
        donate_argnums=(0,),
    )


def build_restore_slot_fn(mesh: Mesh):
    def _body(slots, slot_id, swa, conv):
        s = jax.tree.map(lambda a: a[0], slots)
        swa_kr, swa_vr, swa_ks, swa_vs, swa_rp = jax.tree.map(lambda a: a[0], swa)
        ck, cv, cap, cfp = jax.tree.map(lambda a: a[0], conv)
        out = SessionSlotStatesV3(
            swa_k_ring=s.swa_k_ring.at[:, slot_id].set(swa_kr),
            swa_v_ring=s.swa_v_ring.at[:, slot_id].set(swa_vr),
            swa_k_sc=s.swa_k_sc.at[:, slot_id].set(swa_ks),
            swa_v_sc=s.swa_v_sc.at[:, slot_id].set(swa_vs),
            swa_ring_pos=s.swa_ring_pos.at[slot_id].set(swa_rp),
            conv_k=s.conv_k.at[:, slot_id].set(ck),
            conv_v=s.conv_v.at[:, slot_id].set(cv),
            conv_attn_post=s.conv_attn_post.at[:, slot_id].set(cap),
            conv_ffn_post=s.conv_ffn_post.at[:, slot_id].set(cfp),
        )
        return jax.tree.map(lambda a: a[None, ...], out)

    return jax.jit(
        jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(P("tp"), P(), P("tp"), P("tp")),
            out_specs=P("tp"),
            check_vma=False,
        ),
        donate_argnums=(0,),
    )


def build_restore_dkv_slot_fn(mesh: Mesh):
    def _body(dkv, slot_id, snap):
        d = jax.tree.map(lambda a: a[0], dkv)
        k_swa, v_swa, p_swa, f_rnn = jax.tree.map(lambda a: a[0], snap)
        out = d._replace(
            k_ctx_swa=d.k_ctx_swa.at[:, slot_id].set(k_swa),
            v_ctx_swa=d.v_ctx_swa.at[:, slot_id].set(v_swa),
            ctx_pos_swa=d.ctx_pos_swa.at[slot_id].set(p_swa),
            last_f_rnn=d.last_f_rnn.at[slot_id].set(f_rnn),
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


def build_fused_restore_boundary_fn(mesh: Mesh):
    """Restore `slots` (SWA + conv) and `dkv` in ONE single sharded JIT dispatch."""
    def _body(slots, dkv, slot_id, swa, conv, dsnap):
        s = jax.tree.map(lambda a: a[0], slots)
        d = jax.tree.map(lambda a: a[0], dkv)
        swa_kr, swa_vr, swa_ks, swa_vs, swa_rp = jax.tree.map(lambda a: a[0], swa)
        ck, cv, cap, cfp = jax.tree.map(lambda a: a[0], conv)
        k_swa, v_swa, p_swa, f_rnn = jax.tree.map(lambda a: a[0], dsnap)
        out_s = SessionSlotStatesV3(
            swa_k_ring=s.swa_k_ring.at[:, slot_id].set(swa_kr),
            swa_v_ring=s.swa_v_ring.at[:, slot_id].set(swa_vr),
            swa_k_sc=s.swa_k_sc.at[:, slot_id].set(swa_ks),
            swa_v_sc=s.swa_v_sc.at[:, slot_id].set(swa_vs),
            swa_ring_pos=s.swa_ring_pos.at[slot_id].set(swa_rp),
            conv_k=s.conv_k.at[:, slot_id].set(ck),
            conv_v=s.conv_v.at[:, slot_id].set(cv),
            conv_attn_post=s.conv_attn_post.at[:, slot_id].set(cap),
            conv_ffn_post=s.conv_ffn_post.at[:, slot_id].set(cfp),
        )
        out_d = d._replace(
            k_ctx_swa=d.k_ctx_swa.at[:, slot_id].set(k_swa),
            v_ctx_swa=d.v_ctx_swa.at[:, slot_id].set(v_swa),
            ctx_pos_swa=d.ctx_pos_swa.at[slot_id].set(p_swa),
            last_f_rnn=d.last_f_rnn.at[slot_id].set(f_rnn),
        )
        return jax.tree.map(lambda a: a[None, ...], out_s), jax.tree.map(lambda a: a[None, ...], out_d)

    return jax.jit(
        jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(P("tp"), P("tp"), P(), P("tp"), P("tp"), P("tp")),
            out_specs=(P("tp"), P("tp")),
            check_vma=False,
        ),
        donate_argnums=(0, 1),
    )


def build_reset_gkv_near_slot_fn(mesh: Mesh):
    def _body(gkv, slot_id):
        g = jax.tree.map(lambda a: a[0], gkv)
        assert g.near_ring_pos is not None
        out = g._replace(near_ring_pos=g.near_ring_pos.at[slot_id].set(jnp.int32(-1)))
        return jax.tree.map(lambda a: a[None, ...], out)

    return jax.jit(
        jax.shard_map(_body, mesh=mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False),
        donate_argnums=(0,),
    )


def build_extract_gkv_near_slot_fn(mesh: Mesh):
    def _body(gkv, slot_id):
        g = jax.tree.map(lambda a: a[0], gkv)
        assert (
            g.near_k_ring is not None
            and g.near_v_ring is not None
            and g.near_k_sc is not None
            and g.near_v_sc is not None
            and g.near_ring_pos is not None
        )
        near = (
            g.near_k_ring[:, slot_id],
            g.near_v_ring[:, slot_id],
            g.near_k_sc[:, slot_id],
            g.near_v_sc[:, slot_id],
            g.near_ring_pos[slot_id],
        )
        return jax.tree.map(lambda a: a[None, ...], near)

    return jax.jit(
        jax.shard_map(_body, mesh=mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False)
    )


def build_restore_gkv_near_slot_fn(mesh: Mesh):
    def _body(gkv, slot_id, near):
        g = jax.tree.map(lambda a: a[0], gkv)
        nkr, nvr, nks, nvs, nrp = jax.tree.map(lambda a: a[0], near)
        assert (
            g.near_k_ring is not None
            and g.near_v_ring is not None
            and g.near_k_sc is not None
            and g.near_v_sc is not None
            and g.near_ring_pos is not None
        )
        out = g._replace(
            near_k_ring=g.near_k_ring.at[:, slot_id].set(nkr),
            near_v_ring=g.near_v_ring.at[:, slot_id].set(nvr),
            near_k_sc=g.near_k_sc.at[:, slot_id].set(nks),
            near_v_sc=g.near_v_sc.at[:, slot_id].set(nvs),
            near_ring_pos=g.near_ring_pos.at[slot_id].set(nrp),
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


def build_extract_gkv_page_fn(mesh: Mesh):
    def _body(gkv, phys_page):
        g = jax.tree.map(lambda a: a[0], gkv)
        p_len = int(g.k_pages.shape[-2])
        if g.k_scales.shape[-2] * g.k_scales.shape[-1] == p_len:
            ks_1x = g.k_scales[:, phys_page].reshape(g.k_pages.shape[0], g.k_pages.shape[2], p_len)
            vs_1x = g.v_scales[:, phys_page].reshape(g.v_pages.shape[0], g.v_pages.shape[2], p_len)
        else:
            ks_1x = g.k_scales[:, phys_page, :, 0, :]
            vs_1x = g.v_scales[:, phys_page, :, 0, :]
        if g.v_means_rot is not None:
            out = (
                g.k_pages[:, phys_page],
                g.v_pages[:, phys_page],
                ks_1x,
                vs_1x,
                g.v_means_rot[:, phys_page, :, 0, :],
            )
        else:
            out = (
                g.k_pages[:, phys_page],
                g.v_pages[:, phys_page],
                ks_1x,
                vs_1x,
            )
        return jax.tree.map(lambda a: a[None, ...], out)

    return jax.jit(
        jax.shard_map(_body, mesh=mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False)
    )


def build_reset_quest_page_fn(mesh: Mesh):
    def _body(gkv, phys_page):
        g = jax.tree.map(lambda a: a[0], gkv)
        if g.quest_k_min is None or g.quest_k_max is None:
            return jax.tree.map(lambda a: a[None, ...], g)
        rst = reset_quest_page_bounds_v3(
            QuestPageBoundsV3(k_min=g.quest_k_min, k_max=g.quest_k_max),
            phys_page,
        )
        out = g._replace(quest_k_min=rst.k_min, quest_k_max=rst.k_max)
        return jax.tree.map(lambda a: a[None, ...], out)

    return jax.jit(
        jax.shard_map(_body, mesh=mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False),
        donate_argnums=(0,),
    )


def build_restore_gkv_page_fn(mesh: Mesh):
    def _body(gkv, phys_page, page_tup):
        g = jax.tree.map(lambda a: a[0], gkv)
        pt = jax.tree.map(lambda a: a[0], page_tup)
        if len(pt) == 5:
            kp, vp, ks_1x, vs_1x, vm_1x = pt
        else:
            kp, vp, ks_1x, vs_1x = pt
            vm_1x = None
        sc_2d = g.k_scales.shape[-2:]
        if sc_2d[0] * sc_2d[1] == ks_1x.shape[-1]:
            ks_dev = ks_1x.reshape(*ks_1x.shape[:-1], *sc_2d)
            vs_dev = vs_1x.reshape(*vs_1x.shape[:-1], *sc_2d)
        else:
            ks_dev = jnp.broadcast_to(ks_1x[:, :, None, :], g.k_scales[:, 0].shape)
            vs_dev = jnp.broadcast_to(vs_1x[:, :, None, :], g.v_scales[:, 0].shape)
        out = g._replace(
            k_pages=g.k_pages.at[:, phys_page].set(kp.astype(g.k_pages.dtype)),
            v_pages=g.v_pages.at[:, phys_page].set(vp.astype(g.v_pages.dtype)),
            k_scales=g.k_scales.at[:, phys_page].set(ks_dev.astype(g.k_scales.dtype)),
            v_scales=g.v_scales.at[:, phys_page].set(vs_dev.astype(g.v_scales.dtype)),
        )
        if g.v_means_rot is not None:
            if vm_1x is None:
                raise ValueError("k8v4_for page restore requires v_means_rot")
            vm_8x = jnp.broadcast_to(vm_1x[:, :, None, :], g.v_means_rot[:, 0].shape)
            out = out._replace(
                v_means_rot=g.v_means_rot.at[:, phys_page].set(vm_8x.astype(g.v_means_rot.dtype))
            )
        if g.quest_k_min is not None:
            # Bounds of the page as restored (a sub-page tail's zero padding included).
            l_all = jnp.arange(g.k_pages.shape[0], dtype=jnp.int32)
            out = out._replace(**restored_page_quest_bounds_v3(g, l_all, phys_page, kp, ks_1x))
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


def build_extract_dkv_page_fn(mesh: Mesh):
    def _body(dkv, phys_page):
        d = jax.tree.map(lambda a: a[0], dkv)
        p_len = int(d.k_pages_glob.shape[-2])
        if d.k_scales_glob.shape[-2] * d.k_scales_glob.shape[-1] == p_len:
            dks_1x = d.k_scales_glob[:, phys_page].reshape(
                d.k_pages_glob.shape[0], d.k_pages_glob.shape[2], p_len
            )
            dvs_1x = d.v_scales_glob[:, phys_page].reshape(
                d.v_pages_glob.shape[0], d.v_pages_glob.shape[2], p_len
            )
        else:
            dks_1x = d.k_scales_glob[:, phys_page, :, 0, :]
            dvs_1x = d.v_scales_glob[:, phys_page, :, 0, :]
        out = (
            d.k_pages_glob[:, phys_page],
            d.v_pages_glob[:, phys_page],
            dks_1x,
            dvs_1x,
        )
        return jax.tree.map(lambda a: a[None, ...], out)

    return jax.jit(
        jax.shard_map(_body, mesh=mesh, in_specs=(P("tp"), P()), out_specs=P("tp"), check_vma=False)
    )


def build_restore_dkv_page_fn(mesh: Mesh):
    def _body(dkv, phys_page, page_tup):
        d = jax.tree.map(lambda a: a[0], dkv)
        kp, vp, ks_1x, vs_1x = jax.tree.map(lambda a: a[0], page_tup)
        dsc_2d = d.k_scales_glob.shape[-2:]
        if dsc_2d[0] * dsc_2d[1] == ks_1x.shape[-1]:
            ks_dev = ks_1x.reshape(*ks_1x.shape[:-1], *dsc_2d)
            vs_dev = vs_1x.reshape(*vs_1x.shape[:-1], *dsc_2d)
        else:
            ks_dev = jnp.broadcast_to(ks_1x[:, :, None, :], d.k_scales_glob[:, 0].shape)
            vs_dev = jnp.broadcast_to(vs_1x[:, :, None, :], d.v_scales_glob[:, 0].shape)
        out = d._replace(
            k_pages_glob=d.k_pages_glob.at[:, phys_page].set(kp.astype(d.k_pages_glob.dtype)),
            v_pages_glob=d.v_pages_glob.at[:, phys_page].set(vp.astype(d.v_pages_glob.dtype)),
            k_scales_glob=d.k_scales_glob.at[:, phys_page].set(ks_dev.astype(d.k_scales_glob.dtype)),
            v_scales_glob=d.v_scales_glob.at[:, phys_page].set(vs_dev.astype(d.v_scales_glob.dtype)),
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


def _slice_slot_states_core(slots: Any, slot_id: jax.Array) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """Slice `swa_state` (5 tensors) and `conv_state` (4 tensors) for `slot_id` without transposes."""
    sid = jnp.asarray(slot_id, dtype=jnp.int32)
    has_chip_axis = slots.swa_ring_pos.ndim == 3
    ax_layered = 2 if has_chip_axis else 1
    ax_flat = 1 if has_chip_axis else 0

    swa = (
        jax.lax.dynamic_index_in_dim(slots.swa_k_ring, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.swa_v_ring, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.swa_k_sc, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.swa_v_sc, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.swa_ring_pos, sid, axis=ax_flat, keepdims=False),
    )
    conv = (
        jax.lax.dynamic_index_in_dim(slots.conv_k, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.conv_v, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.conv_attn_post, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.conv_ffn_post, sid, axis=ax_layered, keepdims=False),
    )
    return swa, conv


def _slice_dkv_states_core(dkv: Any, slot_id: jax.Array) -> tuple[jax.Array, ...] | None:
    """Slice per-slot DSpark state for `slot_id` (4-field paged Layer-2 `DSparkSlotKVStateV3` or legacy 7/4-field)."""
    if dkv is None:
        return None
    sid = jnp.asarray(slot_id, dtype=jnp.int32)
    has_chip_axis = dkv.last_f_rnn.ndim == 3
    ax_layered = 2 if has_chip_axis else 1
    ax_flat = 1 if has_chip_axis else 0

    if hasattr(dkv, "k_ctx_swa"):
        if hasattr(dkv, "k_ctx_glob"):
            return (
                jax.lax.dynamic_index_in_dim(dkv.k_ctx_swa, sid, axis=ax_layered, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.v_ctx_swa, sid, axis=ax_layered, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.ctx_pos_swa, sid, axis=ax_flat, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.k_ctx_glob, sid, axis=ax_flat, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.v_ctx_glob, sid, axis=ax_flat, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.ctx_pos_glob, sid, axis=ax_flat, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.last_f_rnn, sid, axis=ax_flat, keepdims=False),
            )
        return (
            jax.lax.dynamic_index_in_dim(dkv.k_ctx_swa, sid, axis=ax_layered, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.v_ctx_swa, sid, axis=ax_layered, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.ctx_pos_swa, sid, axis=ax_flat, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.last_f_rnn, sid, axis=ax_flat, keepdims=False),
        )
    if hasattr(dkv, "k_ctx"):
        ax_k = 2 if (has_chip_axis and dkv.k_ctx.ndim == 6) else (1 if has_chip_axis else 0)
        if not has_chip_axis and dkv.k_ctx.ndim == 5:
            ax_k = 1
        return (
            jax.lax.dynamic_index_in_dim(dkv.k_ctx, sid, axis=ax_k, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.v_ctx, sid, axis=ax_k, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.ctx_pos, sid, axis=ax_flat, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.last_f_rnn, sid, axis=ax_flat, keepdims=False),
        )
    raise TypeError(f"Unsupported dkv container type {type(dkv)!r}")


@jax.jit
def extract_slot_boundary_tuple_fn(
    slots: Any,
    dkv: Any,
    slot_id: jax.Array,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...] | None]:
    """Single `@jax.jit` device slice returning compact per-slot `(swa_dev, conv_dev, dkv_dev)`.

    Allocates independent per-slot output buffers on device in program order so the caller can
    immediately mutate or donate `slots` and `dkv` on the next prefill/decode step without races.
    Works seamlessly on both `NamedSharding(mesh, P("tp"))` multi-chip arrays and 1-device arrays.
    """
    swa, conv = _slice_slot_states_core(slots, slot_id)
    dkv_out = _slice_dkv_states_core(dkv, slot_id)
    return swa, conv, dkv_out


def build_extract_slot_boundary_tuple_fn(
    mesh: Mesh | None = None,
) -> Callable[[Any, Any, jax.Array], tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...] | None]]:
    """Build an explicit `shard_map` + `jax.jit` fused slot boundary extractor when `mesh` is given."""
    if mesh is None:
        return extract_slot_boundary_tuple_fn

    def _body_no_dkv(slots: Any, slot_id: jax.Array):
        s_loc = jax.tree.map(lambda a: a[0], slots)
        swa, conv = _slice_slot_states_core(s_loc, slot_id)
        return (
            jax.tree.map(lambda a: a[None, ...], swa),
            jax.tree.map(lambda a: a[None, ...], conv),
        )

    def _body_with_dkv(slots: Any, dkv: Any, slot_id: jax.Array):
        s_loc = jax.tree.map(lambda a: a[0], slots)
        d_loc = jax.tree.map(lambda a: a[0], dkv)
        swa, conv = _slice_slot_states_core(s_loc, slot_id)
        dkv_out = _slice_dkv_states_core(d_loc, slot_id)
        return (
            jax.tree.map(lambda a: a[None, ...], swa),
            jax.tree.map(lambda a: a[None, ...], conv),
            jax.tree.map(lambda a: a[None, ...], dkv_out),
        )

    jit_no_dkv = jax.jit(
        jax.shard_map(
            _body_no_dkv,
            mesh=mesh,
            in_specs=(P("tp"), P()),
            out_specs=(P("tp"), P("tp")),
            check_vma=False,
        )
    )
    jit_with_dkv = jax.jit(
        jax.shard_map(
            _body_with_dkv,
            mesh=mesh,
            in_specs=(P("tp"), P("tp"), P()),
            out_specs=(P("tp"), P("tp"), P("tp")),
            check_vma=False,
        )
    )

    def _fused_extract(slots: Any, dkv: Any, slot_id: jax.Array):
        sid = jnp.asarray(slot_id, dtype=jnp.int32)
        if dkv is None:
            swa, conv = jit_no_dkv(slots, sid)
            return swa, conv, None
        return jit_with_dkv(slots, dkv, sid)

    return _fused_extract


def _slice_near_core(gkv: Any, slot_id: jax.Array) -> tuple[jax.Array, ...]:
    if getattr(gkv, "near_k_ring", None) is None:
        raise ValueError("GlobalKVPoolV3 has no near_* tensors; not a hybrid_int4 pool")
    sid = jnp.asarray(slot_id, dtype=jnp.int32)
    has_chip_axis = gkv.near_k_ring.ndim >= 6
    ax = 2 if has_chip_axis else 1
    pos_ax = 1 if has_chip_axis else 0
    return (
        jax.lax.dynamic_index_in_dim(gkv.near_k_ring, sid, axis=ax, keepdims=False),
        jax.lax.dynamic_index_in_dim(gkv.near_v_ring, sid, axis=ax, keepdims=False),
        jax.lax.dynamic_index_in_dim(gkv.near_k_sc, sid, axis=ax, keepdims=False),
        jax.lax.dynamic_index_in_dim(gkv.near_v_sc, sid, axis=ax, keepdims=False),
        jax.lax.dynamic_index_in_dim(gkv.near_ring_pos, sid, axis=pos_ax, keepdims=False),
    )


def build_hybrid_extract_slot_boundary_tuple_fn(
    mesh: Mesh | None = None,
    *,
    gkv: Any | None = None,
) -> Callable[..., Any]:
    """Like `build_extract_slot_boundary_tuple_fn`, but also slices the 5 `hybrid_int4` near-ring tensors.

    Returns `extract(slots, dkv, slot_id, *, gkv=None)`:
      - when the pool (`gkv` arg or the `gkv` passed at build time) exposes `near_k_ring`,
        a single fused `jax.jit(jax.shard_map(...))` dispatch slices `(swa_5 + near_5, conv_4,
        dspark_7)` together;
      - otherwise it transparently falls back to the base extractor.

    Usable as the `extract_fn` for `AsyncBoundarySnapshotter` via a small closure:
    ``AsyncBoundarySnapshotter(cache, extract_fn=lambda s, d, sid: extract(s, d, sid, gkv=self.gkv))``.
    """
    base = build_extract_slot_boundary_tuple_fn(mesh)

    if mesh is None:

        @jax.jit
        def _fused(slots, dkv, g, slot_id):
            swa, conv = _slice_slot_states_core(slots, slot_id)
            dkv_out = _slice_dkv_states_core(dkv, slot_id)
            near = _slice_near_core(g, slot_id)
            return swa + near, conv, dkv_out

        def extract(slots, dkv, slot_id, *, gkv: Any | None = None):
            g = gkv if gkv is not None else gkv_default
            if g is None or getattr(g, "near_k_ring", None) is None:
                return base(slots, dkv, slot_id)
            return _fused(slots, dkv, g, jnp.asarray(slot_id, dtype=jnp.int32))

    else:

        def restore_chip_axis(tree):
            return jax.tree.map(lambda a: a[None, ...], tree)

        def _body_with_dkv(slots, dkv, g, slot_id):
            s = jax.tree.map(lambda a: a[0], slots)
            d = jax.tree.map(lambda a: a[0], dkv)
            gg = jax.tree.map(lambda a: a[0], g)
            swa, conv = _slice_slot_states_core(s, slot_id)
            dkv_out = _slice_dkv_states_core(d, slot_id)
            near = _slice_near_core(gg, slot_id)
            return restore_chip_axis(swa + near), restore_chip_axis(conv), restore_chip_axis(dkv_out)

        def _body_no_dkv(slots, g, slot_id):
            s = jax.tree.map(lambda a: a[0], slots)
            gg = jax.tree.map(lambda a: a[0], g)
            swa, conv = _slice_slot_states_core(s, slot_id)
            near = _slice_near_core(gg, slot_id)
            return restore_chip_axis(swa + near), restore_chip_axis(conv), None

        jit_with = jax.jit(
            jax.shard_map(
                _body_with_dkv,
                mesh=mesh,
                in_specs=(P("tp"), P("tp"), P("tp"), P()),
                out_specs=(P("tp"), P("tp"), P("tp")),
                check_vma=False,
            )
        )
        jit_without = jax.jit(
            jax.shard_map(
                _body_no_dkv,
                mesh=mesh,
                in_specs=(P("tp"), P("tp"), P()),
                out_specs=(P("tp"), P("tp"), P()),
                check_vma=False,
            )
        )

        def extract(slots, dkv, slot_id, *, gkv: Any | None = None):
            g = gkv if gkv is not None else gkv_default
            if g is None or getattr(g, "near_k_ring", None) is None:
                return base(slots, dkv, slot_id)
            sid = jnp.asarray(slot_id, dtype=jnp.int32)
            if dkv is not None:
                return jit_with(slots, dkv, g, sid)
            return jit_without(slots, g, sid)

    gkv_default = gkv
    return extract
