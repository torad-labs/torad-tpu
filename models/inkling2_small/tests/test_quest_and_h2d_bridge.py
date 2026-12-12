"""Tests for `quest_and_h2d_bridge.py` (batched H2D restore & Quest page lifecycle)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from models.inkling2_small.serving.quest_and_h2d_bridge import (
    alloc_quest_page_bounds_v3,
    build_batch_restore_gkv_pages_fn,
    pack_host_pages_for_batch_restore,
    reset_quest_page_bounds_v3,
    restored_page_quest_bounds_v3,
    select_layer_quest_block_tables_v3,
    update_quest_page_bounds_scatter_v3,
)
from models.inkling2_small.serving.tiered_kv_manager import KVPage
from typing import NamedTuple


class _DummyGKV(NamedTuple):
    k_pages: jax.Array
    v_pages: jax.Array
    k_scales: jax.Array
    v_scales: jax.Array


def test_pack_and_batch_restore_gkv_pages_single_dispatch():
    devs = jax.devices()[:1]
    mesh = Mesh(np.asarray(devs), ("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))
    sh_rep = NamedSharding(mesh, P())

    num_layers = 2
    pool_sz = 8
    h_kv = 2
    p_sz = 16
    dim = 8

    gkv = _DummyGKV(
        k_pages=jax.device_put(np.zeros((1, num_layers, pool_sz, h_kv, p_sz, dim), dtype=np.int8), sh_tp),
        v_pages=jax.device_put(np.zeros((1, num_layers, pool_sz, h_kv, p_sz, dim), dtype=np.int8), sh_tp),
        k_scales=jax.device_put(np.zeros((1, num_layers, pool_sz, h_kv, 8, p_sz), dtype=np.float32), sh_tp),
        v_scales=jax.device_put(np.zeros((1, num_layers, pool_sz, h_kv, 8, p_sz), dtype=np.float32), sh_tp),
    )

    p1 = KVPage(
        k=np.full((1, num_layers, h_kv, p_sz, dim), 7, dtype=np.int8),
        v=np.full((1, num_layers, h_kv, p_sz, dim), -3, dtype=np.int8),
        k_scales=np.full((1, num_layers, h_kv, p_sz), 0.5, dtype=np.float32),
        v_scales=np.full((1, num_layers, h_kv, p_sz), 0.25, dtype=np.float32),
    )
    p2 = KVPage(
        k=np.full((1, num_layers, h_kv, p_sz, dim), 19, dtype=np.int8),
        v=np.full((1, num_layers, h_kv, p_sz, dim), 11, dtype=np.int8),
        k_scales=np.full((1, num_layers, h_kv, p_sz), 1.5, dtype=np.float32),
        v_scales=np.full((1, num_layers, h_kv, p_sz), 2.0, dtype=np.float32),
    )

    phys_arr, batch_np = pack_host_pages_for_batch_restore(
        [p1, p2], [3, 6], is_int4_mode=False, batch_cap=4
    )
    restore_fn = build_batch_restore_gkv_pages_fn(mesh)
    gkv_out = restore_fn(
        gkv,
        jax.device_put(phys_arr, sh_rep),
        jax.device_put(batch_np, sh_tp),
    )

    kp_host = np.asarray(gkv_out.k_pages)
    ks_host = np.asarray(gkv_out.k_scales)
    # Restored pages 3 and 6 match exact payloads; dummy page 0 and untouched page 1 stay 0!
    assert np.all(kp_host[0, :, 3] == 7)
    assert np.all(kp_host[0, :, 6] == 19)
    assert np.all(kp_host[0, :, 0] == 0)
    assert np.all(kp_host[0, :, 1] == 0)
    # Scales broadcast cleanly across all 8 sublanes!
    assert np.allclose(ks_host[0, :, 3], 0.5)
    assert np.allclose(ks_host[0, :, 6], 1.5)


class _DummyQuestGKV(NamedTuple):
    k_pages: jax.Array
    v_pages: jax.Array
    k_scales: jax.Array
    v_scales: jax.Array
    quest_k_min: jax.Array
    quest_k_max: jax.Array


def test_batch_restore_sets_quest_bounds_from_restored_keys():
    """A restored page's Quest bounds come from its own keys, replacing whatever the slot held."""
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))
    sh_rep = NamedSharding(mesh, P())
    num_layers, pool_sz, h_kv, p_sz, dim = 2, 8, 2, 16, 8
    rng = np.random.default_rng(0)

    stale = np.full((1, num_layers, pool_sz, h_kv, dim), 99.0, dtype=np.float32)  # a previous session's
    gkv = _DummyQuestGKV(
        k_pages=jax.device_put(np.zeros((1, num_layers, pool_sz, h_kv, p_sz, dim), dtype=np.int8), sh_tp),
        v_pages=jax.device_put(np.zeros((1, num_layers, pool_sz, h_kv, p_sz, dim), dtype=np.int8), sh_tp),
        k_scales=jax.device_put(np.zeros((1, num_layers, pool_sz, h_kv, 8, p_sz), dtype=np.float32), sh_tp),
        v_scales=jax.device_put(np.zeros((1, num_layers, pool_sz, h_kv, 8, p_sz), dtype=np.float32), sh_tp),
        quest_k_min=jax.device_put(stale, sh_tp),
        quest_k_max=jax.device_put(-stale, sh_tp),
    )
    pages = []
    for _ in range(2):
        pages.append(
            KVPage(
                k=rng.integers(-127, 128, size=(1, num_layers, h_kv, p_sz, dim), dtype=np.int8),
                v=rng.integers(-127, 128, size=(1, num_layers, h_kv, p_sz, dim), dtype=np.int8),
                k_scales=rng.uniform(0.01, 0.1, size=(1, num_layers, h_kv, p_sz)).astype(np.float32),
                v_scales=rng.uniform(0.01, 0.1, size=(1, num_layers, h_kv, p_sz)).astype(np.float32),
            )
        )
    phys_arr, batch_np = pack_host_pages_for_batch_restore(pages, [3, 6], is_int4_mode=False, batch_cap=4)
    out = build_batch_restore_gkv_pages_fn(mesh)(
        gkv, jax.device_put(phys_arr, sh_rep), jax.device_put(batch_np, sh_tp)
    )
    k_min = np.asarray(out.quest_k_min)[0]
    k_max = np.asarray(out.quest_k_max)[0]
    for page, phys in zip(pages, (3, 6)):
        k_deq = page.k[0].astype(np.float32) * page.k_scales[0][..., None]  # (L, H, P, D)
        np.testing.assert_allclose(k_min[:, phys], k_deq.min(axis=-2), rtol=1e-6)
        np.testing.assert_allclose(k_max[:, phys], k_deq.max(axis=-2), rtol=1e-6)
    # Pages the restore did not touch (incl. the padded batch entries mapped to page 0) keep their bounds.
    for phys in (0, 1, 2, 4, 5, 7):
        assert np.all(k_min[:, phys] == 99.0) and np.all(k_max[:, phys] == -99.0)


def test_restored_page_quest_bounds_for_one_page_across_layers():
    """The engine's one-page restore indexes every layer and a scalar physical page."""
    rng = np.random.default_rng(1)
    num_layers, pool_sz, h_kv, p_sz, dim = 3, 5, 2, 16, 8
    g = _DummyQuestGKV(
        k_pages=None, v_pages=None, k_scales=None, v_scales=None,
        quest_k_min=jnp.full((num_layers, pool_sz, h_kv, dim), 7.0, dtype=jnp.float32),
        quest_k_max=jnp.full((num_layers, pool_sz, h_kv, dim), -7.0, dtype=jnp.float32),
    )
    kq = rng.integers(-127, 128, size=(num_layers, h_kv, p_sz, dim), dtype=np.int8)
    ks = rng.uniform(0.01, 0.1, size=(num_layers, h_kv, p_sz)).astype(np.float32)
    out = restored_page_quest_bounds_v3(
        g, jnp.arange(num_layers, dtype=jnp.int32), jnp.int32(2), jnp.asarray(kq), jnp.asarray(ks)
    )
    k_deq = kq.astype(np.float32) * ks[..., None]
    np.testing.assert_allclose(np.asarray(out["quest_k_min"])[:, 2], k_deq.min(axis=-2), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(out["quest_k_max"])[:, 2], k_deq.max(axis=-2), rtol=1e-6)
    for phys in (0, 1, 3, 4):
        assert np.all(np.asarray(out["quest_k_min"])[:, phys] == 7.0)
        assert np.all(np.asarray(out["quest_k_max"])[:, phys] == -7.0)


def test_quest_page_reset_and_layer_block_table_selection():
    bounds = alloc_quest_page_bounds_v3(num_global_layers=2, page_pool_size=16, num_kv_heads=2, head_dim=8)
    # Populate page 1 (sink) and page 5 (needle matching query [1, 1, ...]) and page 9 (anti-correlated)
    k_sink = jnp.zeros((4, 2, 8), dtype=jnp.float32)
    k_needle = jnp.full((4, 2, 8), 5.0, dtype=jnp.float32)
    k_other = jnp.full((4, 2, 8), -5.0, dtype=jnp.float32)

    bounds = update_quest_page_bounds_scatter_v3(bounds, 0, k_sink, jnp.full((4,), 1, dtype=jnp.int32))
    bounds = update_quest_page_bounds_scatter_v3(bounds, 0, k_needle, jnp.full((4,), 5, dtype=jnp.int32))
    bounds = update_quest_page_bounds_scatter_v3(bounds, 0, k_other, jnp.full((4,), 9, dtype=jnp.int32))

    q = jnp.ones((1, 1, 12, 8), dtype=jnp.float32)
    bt = jnp.asarray([[1, 9, 5, 0, 0, 0]], dtype=jnp.int32)
    q_positions = jnp.asarray([[4095]], dtype=jnp.int32)  # decode at seq 4096: logical pages 0..2 are Far

    sel = select_layer_quest_block_tables_v3(q, bounds, 0, bt, q_positions, top_k_pages=2, page_size=1024)
    # Sink page 1 + needle page 5 selected in ascending logical order!
    assert sel.shape == (1, 2)
    assert sel[0].tolist() == [1, 5]

    # At a single compiled width, only rows whose cached context reaches the configured
    # threshold may discard the anti-correlated page. A speculative tail cannot tip the decision.
    mixed = jax.jit(lambda pos: select_layer_quest_block_tables_v3(
        jnp.broadcast_to(q, (2, 2, 12, 8)), bounds, 0, jnp.tile(bt, (2, 1)), pos,
        top_k_pages=2, min_context_tokens=4096,
    ))(jnp.array([[4095, 4096], [4096, 4097]], dtype=jnp.int32))
    assert [[page for page in row if page] for row in mixed.tolist()] == [[1, 9, 5], [1, 5]]

    # Resetting recycled page 5 restores (+inf, -inf) without touching page 1!
    bounds_reset = reset_quest_page_bounds_v3(bounds, [5, 0])
    assert bool(jnp.all(jnp.isposinf(bounds_reset.k_min[0, 5])))
    assert bool(jnp.all(jnp.isneginf(bounds_reset.k_max[0, 5])))
    assert bool(jnp.all(jnp.isfinite(bounds_reset.k_min[0, 1])))
