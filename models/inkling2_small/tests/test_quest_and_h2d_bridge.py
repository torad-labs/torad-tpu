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
    seq_lens = jnp.asarray([4096], dtype=jnp.int32)

    sel = select_layer_quest_block_tables_v3(
        q, bounds, 0, bt, seq_lens, top_k_pages=2, page_size=1024, near_window_tokens=1024
    )
    # Sink page 1 + needle page 5 selected in ascending logical order!
    assert sel.shape == (1, 2)
    assert sel[0].tolist() == [1, 5]

    # Resetting recycled page 5 restores (+inf, -inf) without touching page 1!
    bounds_reset = reset_quest_page_bounds_v3(bounds, [5, 0])
    assert bool(jnp.all(jnp.isposinf(bounds_reset.k_min[0, 5])))
    assert bool(jnp.all(jnp.isneginf(bounds_reset.k_max[0, 5])))
    assert bool(jnp.all(jnp.isfinite(bounds_reset.k_min[0, 1])))
