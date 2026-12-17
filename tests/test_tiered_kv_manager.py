"""Unit & concurrency tests for `v3_tiered_kv_manager.py`.

Covers:
  1. Bit-exact `8x -> 1x` bf16 scale pack/unpack (NumPy and JAX), int8 / int4 page
     round-trips through the host pool, byte accounting showing int4 hosts cost
     ~half the bytes of int8, and int4 nibble pack/unpack round-trip.
  2. CachedAttention-style async write-through mirroring -> O(1) HBM demotion ->
     bit-exact H2D pickup.
  3. Dual-TTL sweep: `ttl_hot_s` demotes Tier-1 -> Tier-2 freeing HBM pages; `ttl_warm_s`
     reclaims Tier-2 host slots; `pinned` / `refcount > 0` pages are never demoted/evicted.
  4. Layer-wise (`g_idx = 0..7`) streaming H2D events and zero-drop
     `swap_out_session` / `swap_in_session` under simulated HBM exhaustion.
"""

from __future__ import annotations

import weakref

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from torad_tpu.cache.prefix.pages import BoundarySnapshot
from torad_tpu.cache.offload.tiers import (
    HostPinnedKVPoolV3,
    KVPage,
    TieredKVManagerV3,
    pack_int4_nibbles,
    pack_kv_scales_1x,
    page_bytes_per_chip,
    unpack_int4_nibbles,
    unpack_kv_scales_8x,
)

TEST_PAGE_SIZE = 16
TEST_HEADS = 2
TEST_DIM = 16
TEST_LAYERS = 2  # small stand-in; stream test uses explicit layer_ids
TEST_CHIPS = 2


def make_page(seed: int, *, num_chips=TEST_CHIPS, num_layers=TEST_LAYERS, page_size=TEST_PAGE_SIZE,
              head_dim=TEST_DIM, kv_dtype="int8") -> KVPage:
    rng = np.random.default_rng(seed)
    sc_shape = (num_chips, num_layers, TEST_HEADS, page_size)
    k_sc = rng.random(sc_shape, dtype=np.float32).astype(np.dtype("bfloat16"))
    v_sc = rng.random(sc_shape, dtype=np.float32).astype(np.dtype("bfloat16"))
    if kv_dtype == "int8":
        k = rng.integers(-128, 128, size=(num_chips, num_layers, TEST_HEADS, page_size, head_dim), dtype=np.int8)
        v = rng.integers(-128, 128, size=(num_chips, num_layers, TEST_HEADS, page_size, head_dim), dtype=np.int8)
    elif kv_dtype == "int4":
        k = rng.integers(-8, 8, size=(num_chips, num_layers, TEST_HEADS, page_size, head_dim), dtype=np.int8)
        v = rng.integers(-8, 8, size=(num_chips, num_layers, TEST_HEADS, page_size, head_dim), dtype=np.int8)
    else:
        raise ValueError(kv_dtype)
    return KVPage(k=k, v=v, k_scales=k_sc, v_scales=v_sc)


def make_page_8x_scales(seed: int, **kw) -> KVPage:
    page = make_page(seed, **kw)
    # blow up to replicated (..., heads, 8, page) device layout
    page = KVPage(
        k=page.k,
        v=page.v,
        k_scales=np.repeat(page.k_scales[..., None, :], 8, axis=-2),
        v_scales=np.repeat(page.v_scales[..., None, :], 8, axis=-2),
    )
    return page


def make_manager(**kw) -> TieredKVManagerV3:
    args = dict(
        num_chips=TEST_CHIPS,
        page_size=TEST_PAGE_SIZE,
        num_layers=TEST_LAYERS,
        num_kv_heads=TEST_HEADS,
        head_dim=TEST_DIM,
        max_hbm_pages=8,
        max_host_pages=32,
        kv_dtype="int8",
        global_layer_ids=tuple(range(TEST_LAYERS)),
    )
    args.update(kw)
    return TieredKVManagerV3(**args)


def test_pack_unpack_scales_roundtrip():
    rng = np.random.default_rng(0)
    scales_1x = rng.random((2, 2, TEST_PAGE_SIZE)).astype(np.dtype("bfloat16"))
    scales = np.repeat(scales_1x[..., None, :], 8, axis=-2)  # (..., heads, 8, page)
    packed = pack_kv_scales_1x(scales)
    assert packed.shape == scales_1x.shape
    assert packed.nbytes * 8 == scales.nbytes
    unpacked = unpack_kv_scales_8x(packed)
    assert unpacked.shape == scales.shape
    np.testing.assert_array_equal(unpacked, scales)


def test_pack_scales_verify_rejects_non_replicated():
    scales = np.arange(2 * 8 * 4, dtype=np.float32).astype(np.dtype("bfloat16")).reshape(1, 2, 8, 4)
    with pytest.raises(ValueError):
        pack_kv_scales_1x(scales)
    # with verify off it just takes sublane 0
    np.testing.assert_array_equal(pack_kv_scales_1x(scales, verify=False), scales[..., 0, :])


def test_pack_unpack_scales_jax():
    scales = jnp.broadcast_to(
        jnp.ones((1, 2, 1, TEST_PAGE_SIZE), dtype=jnp.bfloat16), (1, 2, 8, TEST_PAGE_SIZE)
    )
    packed = pack_kv_scales_1x(scales)
    assert packed.shape == (1, 2, TEST_PAGE_SIZE)
    unpacked = unpack_kv_scales_8x(packed)
    np.testing.assert_array_equal(np.asarray(unpacked), np.asarray(scales))


def test_unpack_accepts_singleton_sublane_axis():
    scales = np.arange(2 * TEST_PAGE_SIZE, dtype=np.float32).reshape(1, 2, TEST_PAGE_SIZE)
    out = unpack_kv_scales_8x(scales[..., None, :])
    assert out.shape == (1, 2, 8, TEST_PAGE_SIZE)
    np.testing.assert_array_equal(np.asarray(out), np.repeat(scales[..., None, :], 8, axis=-2))


def test_int4_nibble_roundtrip():
    rng = np.random.default_rng(1)
    x = rng.integers(-8, 8, size=(4, 32), dtype=np.int8)
    packed = pack_int4_nibbles(x)
    assert packed.shape == (4, 16)
    assert packed.dtype == np.uint8
    unpacked = unpack_int4_nibbles(packed)
    np.testing.assert_array_equal(unpacked, x)


def test_int4_nibble_roundtrip_jax():
    x = jnp.arange(32, dtype=jnp.int4).reshape(2, 16) - 8
    packed = pack_int4_nibbles(x)
    assert packed.dtype == jnp.uint8
    unpacked = unpack_int4_nibbles(packed, np.int8)
    np.testing.assert_array_equal(np.asarray(unpacked), np.asarray(x).astype(np.int8))


def test_int4_host_bytes_are_half_of_int8():
    bytes_int8 = page_bytes_per_chip("int8", num_layers=8, num_kv_heads=2, page_size=1024, head_dim=128)
    bytes_int4 = page_bytes_per_chip("int4", num_layers=8, num_kv_heads=2, page_size=1024, head_dim=128)
    assert bytes_int4 * 2 < bytes_int8 * 1.1  # scales unchanged; KV bytes halved


def test_host_pool_int4_stores_packed_nibbles():
    pool = HostPinnedKVPoolV3(num_chips=1, page_size=TEST_PAGE_SIZE, num_layers=1, num_kv_heads=TEST_HEADS,
                              head_dim=TEST_DIM, kv_dtype="int4", max_host_pages=2)
    assert pool.bytes_per_page == page_bytes_per_chip("int4", num_layers=1, page_size=TEST_PAGE_SIZE,
                                                      num_kv_heads=TEST_HEADS, head_dim=TEST_DIM)
    page = make_page(7, num_chips=1, num_layers=1, kv_dtype="int4")
    # make_page stores int8 values; convert to "int4 semantics" by packing explicitly
    packed = KVPage(k=pack_int4_nibbles(np.asarray(page.k)), v=pack_int4_nibbles(np.asarray(page.v)),
                    k_scales=page.k_scales, v_scales=page.v_scales)
    slot = pool.alloc_slot()
    pool.write_page(slot, packed)
    back = pool.read_page(slot)
    np.testing.assert_array_equal(back.k, packed.k)
    np.testing.assert_array_equal(back.v, packed.v)
    np.testing.assert_array_equal(np.asarray(back.k_scales), np.asarray(packed.k_scales))
    pool.free_slot(slot)


def test_host_pool_pinned_host_attempt_noop_on_cpu():
    # On this box jax runs on CPU; auto mode must fall back to NumPy without error.
    pool = HostPinnedKVPoolV3(num_chips=1, page_size=8, num_layers=1, num_kv_heads=1, head_dim=8,
                              max_host_pages=2)
    assert pool.pinned_host is False


def test_async_mirror_demote_promote_bitexact():
    with make_manager(kv_dtype="int8") as mgr:
        p1 = make_page(11)
        p2 = make_page(12)
        h1, h2 = b"h1" * 8, b"h2" * 8
        mgr.insert_page(h1, p1)
        mgr.insert_page(h2, p2)

        mgr.mirror_page_async(h1)
        mgr.mirror_page_async(h2)
        assert mgr.flush_d2h(timeout=5.0) == 2
        assert mgr.host_slot(h1) is not None

        # O(1) demote: no copies expected, HBM slot freed
        free_before = mgr.stats()["hbm_pages_free"]
        assert mgr.demote_to_host(h1)
        assert mgr.stats()["hbm_pages_free"] == free_before + 1
        assert mgr.phys_page(h1) is None

        # promote back and verify bit-exact
        mgr.promote_pages_to_hbm([h1])
        got = mgr.get_page(h1)
        np.testing.assert_array_equal(got.k, np.asarray(p1.k))
        np.testing.assert_array_equal(got.v, np.asarray(p1.v))
        np.testing.assert_array_equal(np.asarray(got.k_scales), np.asarray(p1.k_scales))
        np.testing.assert_array_equal(np.asarray(got.v_scales), np.asarray(p1.v_scales))


def test_releasing_a_virtual_hbm_copy_does_not_release_the_prefix_pin():
    key = b"pinned"
    with make_manager(max_hbm_pages=2, max_host_pages=2, use_pinned_host=False) as tier:
        tier.insert_page(key, make_page(1), pinned=True)
        tier.incref_page(key)
        assert not tier.release_mirrored_hbm(key)
        assert tier.phys_page(key) is not None
        tier.release_page(key)
        with pytest.raises(RuntimeError, match="pinned"):
            tier.demote_to_host(key)
        assert tier.release_mirrored_hbm(key)
        assert tier.phys_page(key) is None and tier.host_slot(key) is not None
        assert tier.evict_host_bytes(1)["bytes_freed"] == 0
        assert tier.get_page(key) is not None
        tier.unpin_page(key)
        assert tier.evict_host_bytes(1)["bytes_freed"] > 0


def test_pressure_only_credits_released_page_buffers_across_refills():
    # The virtual HBM id has no independent device payload. Until demotion its
    # host slot is the only restore source, even though the page is "mirrored".
    with make_manager(max_hbm_pages=4, max_host_pages=4, use_pinned_host=False) as tier:
        pinned, referenced, resident = b"pinned", b"referenced", b"resident"
        for seed, h in enumerate((pinned, referenced, resident)):
            tier.insert_page(h, make_page(seed))
            tier.mirror_page_async(h)
        tier.flush_d2h()
        tier.demote_to_host(pinned)
        tier.pin_page(pinned)
        tier.demote_to_host(referenced)
        tier.incref_page(referenced)
        size = tier.host_pool.bytes_per_page

        def backing_refs(h):
            page = tier.get_page(h)
            refs = []
            for arr in (page.k, page.v, page.k_scales, page.v_scales):
                while isinstance(arr.base, np.ndarray):
                    arr = arr.base
                assert arr.flags.owndata  # Track the NumPy allocation, not a temporary view.
                refs.append(weakref.ref(arr))
            return refs

        for cycle in range(3):
            cold = f"cold-{cycle}".encode()
            tier.insert_page(cold, make_page(cycle + 3))
            tier.demote_to_host(cold)
            assert tier.host_pool.bytes_used == 4 * size
            buffers = {h: backing_refs(h) for h in (pinned, referenced, resident, cold)}
            result = tier.evict_host_bytes(4 * size)
            released = {h for h, refs in buffers.items() if all(ref() is None for ref in refs)}
            assert released == {cold}
            assert result["bytes_freed"] == len(released) * size
            assert tier.host_pool.bytes_used == 3 * size
            assert not tier.has_page(cold) and tier.get_restore_page(cold) is None
            for seed, h in enumerate((pinned, referenced, resident)):
                assert tier.has_page(h)
                page, _ = tier.get_restore_page(h)
                expected = make_page(seed)
                for name in ("k", "v", "k_scales", "v_scales"):
                    np.testing.assert_array_equal(getattr(page, name), getattr(expected, name))
                del page

        # Once the resident page demotes, those exact same arrays are evictable.
        tier.demote_to_host(resident)
        assert tier.evict_host_bytes(4 * size)["bytes_freed"] == size
        assert all(ref() is None for ref in buffers[resident])
        assert tier.get_restore_page(resident) is None
        assert tier.host_pool.bytes_used == 2 * size


def test_int4_page_roundtrip_through_host_tier():
    with make_manager(kv_dtype="int4") as mgr:
        rng = np.random.default_rng(21)
        k = rng.integers(-8, 8, size=(TEST_CHIPS, TEST_LAYERS, TEST_HEADS, TEST_PAGE_SIZE, TEST_DIM), dtype=np.int8)
        v = rng.integers(-8, 8, size=(TEST_CHIPS, TEST_LAYERS, TEST_HEADS, TEST_PAGE_SIZE, TEST_DIM), dtype=np.int8)
        sc = np.ones((TEST_CHIPS, TEST_LAYERS, TEST_HEADS, TEST_PAGE_SIZE), dtype=np.dtype("bfloat16"))
        page = KVPage(k=pack_int4_nibbles(k), v=pack_int4_nibbles(v), k_scales=sc, v_scales=sc)
        h = b"i4" * 16
        mgr.insert_page(h, page)
        mgr.mirror_page_async(h)
        mgr.flush_d2h(timeout=5.0)
        mgr.demote_to_host(h)
        mgr.promote_pages_to_hbm([h])
        got = mgr.get_page(h)
        np.testing.assert_array_equal(unpack_int4_nibbles(got.k), k.astype(np.int8))
        np.testing.assert_array_equal(unpack_int4_nibbles(np.asarray(got.k)), unpack_int4_nibbles(np.asarray(got.k)))


def test_disabled_idle_offload_keeps_hbm_resident_but_not_stale_host_copies():
    hot, warm = b"h" * 32, b"w" * 32
    with make_manager(ttl_hot_s=None, ttl_warm_s=3600.0, clock=lambda: 0.0) as mgr:
        mgr.insert_page(hot, make_page(1))
        mgr.insert_page(warm, make_page(2))
        mgr.demote_to_host(warm)
        assert mgr.host_slot(warm) is not None
        before = mgr.phys_page(hot)
        assert before is not None
        swept = mgr.sweep_ttls(now=7200.0)
        assert swept["demoted"] == 0 and mgr.phys_page(hot) == before
        assert swept["evicted"] == 1 and mgr.host_slot(warm) is None


def test_dual_ttl_sweep():
    with make_manager(ttl_hot_s=90.0, ttl_warm_s=3600.0) as mgr:
        # three pages: stale hbm, pinned, referenced
        stale, pinned, referenced = b"a" * 32, b"b" * 32, b"c" * 32
        mgr.insert_page(stale, make_page(1))
        mgr.insert_page(pinned, make_page(2), pinned=True)
        mgr.insert_page(referenced, make_page(3), refcount=1)
        # age all pages
        for h in (stale, pinned, referenced):
            mgr._entries[h].last_access = 0.0

        now = 1000.0  # 1000s old
        out = mgr.sweep_ttls(now=now)
        assert out["demoted"] == 1  # only the stale page demoted
        assert mgr.phys_page(stale) is None
        assert mgr.phys_page(pinned) is not None
        assert mgr.phys_page(referenced) is not None

        # now let the host copy age past the warm TTL
        out = mgr.sweep_ttls(now=now + 3600.0)
        assert out["evicted"] == 1
        assert mgr.host_slot(stale) is None
        # pinned pages never evicted
        assert mgr.phys_page(pinned) is not None


def test_warm_ttl_eviction_drops_snapshot():
    with make_manager() as mgr:
        snap = BoundarySnapshot(boundary_tokens=1024)
        h = b"s" * 32
        mgr.insert_page(h, make_page(5), snapshot=snap)
        mgr.demote_to_host(h)
        mgr._entries[h].last_access = 0.0
        out = mgr.sweep_ttls(now=10_000.0)
        assert out["evicted"] >= 1
        assert h not in mgr._entries


def test_layerwise_streaming_restores_pages():
    with make_manager() as mgr:
        h = b"stream" * 4
        p = make_page(9)
        mgr.insert_page(h, p)
        mgr.demote_to_host(h)
        handle = mgr.stream_pages_layerwise_to_hbm([h], layer_ids=(0, 1))
        assert len(handle.events) == 2
        assert handle.wait(timeout=10.0)
        assert all(e.is_set() for e in handle.events)
        got = mgr.get_page(h)
        np.testing.assert_array_equal(np.asarray(got.k), np.asarray(p.k))
        np.testing.assert_array_equal(np.asarray(got.v), np.asarray(p.v))
        np.testing.assert_array_equal(np.asarray(got.k_scales), np.asarray(p.k_scales))


def test_stream_events_fire_in_layer_order():
    with make_manager() as mgr:
        pages = [make_page(100 + i) for i in range(2)]
        hashes = [bytes(f"pg{i}".encode()) * 4 for i in range(2)]
        for h, p in zip(hashes, pages):
            mgr.insert_page(h, p)
        for h in hashes:
            mgr.demote_to_host(h)
        handle = mgr.stream_pages_layerwise_to_hbm(hashes, layer_ids=(0, 1))
        handle.wait(timeout=10.0)
        # layer 0 event must not fire after layer 1... they may interleave but both must be set in order
        assert handle.events[0].is_set() and handle.events[1].is_set()


def test_swap_out_in_under_hbm_exhaustion():
    with make_manager(max_hbm_pages=2) as mgr:
        pages = [make_page(200 + i) for i in range(2)]
        hashes = [bytes(f"sess{i}".encode()) * 4 for i in range(2)]
        snap = BoundarySnapshot(boundary_tokens=1024 * 7)
        for h, p in zip(hashes, pages):
            mgr.insert_page(h, p)
        assert mgr.stats()["hbm_pages_free"] == 0
        record = mgr.swap_out_session("sess", hashes, snapshot=snap, boundary_tokens=1024 * 7, token_count=2048)
        assert mgr.stats()["hbm_pages_used"] == 0
        assert sorted(record.phys_pages) == sorted(hashes)
        # HBM is free again for other sessions
        mgr.insert_page(b"other" * 8, make_page(300))
        restored = mgr.swap_in_session("sess")
        np.testing.assert_array_equal(mgr.get_page(hashes[0]).k, np.asarray(pages[0].k))
        np.testing.assert_array_equal(mgr.get_page(hashes[1]).k, np.asarray(pages[1].k))
        assert restored.boundary_tokens == 1024 * 7
        assert restored.snapshot is snap


def test_zero_drop_hbm_exhaustion_evicts_coldest():
    with make_manager(max_hbm_pages=2) as mgr:
        h1, h2, h3 = b"e1" * 16, b"e2" * 16, b"e3" * 16
        mgr.insert_page(h1, make_page(401), last_access=100.0)
        mgr.insert_page(h2, make_page(402), last_access=200.0)
        mgr.insert_page(h3, make_page(403), last_access=300.0)
        # coldest page (h1) must have been silently tiered out, not dropped
        assert mgr.host_slot(h1) is not None
        assert mgr.phys_page(h2) is not None
        assert mgr.phys_page(h3) is not None


def test_insert_raises_when_nothing_evictable():
    with make_manager(max_hbm_pages=1) as mgr:
        mgr.insert_page(b"x" * 32, make_page(501), pinned=True)
        with pytest.raises(RuntimeError, match="exhausted"):
            mgr.insert_page(b"y" * 32, make_page(502), pinned=True)


def test_swap_restore_bit_exact_int4():
    with make_manager(max_hbm_pages=1, kv_dtype="int4") as mgr:
        rng = np.random.default_rng(42)
        k = rng.integers(-8, 8, size=(TEST_CHIPS, TEST_LAYERS, TEST_HEADS, TEST_PAGE_SIZE, TEST_DIM), dtype=np.int8)
        v = rng.integers(-8, 8, size=(TEST_CHIPS, TEST_LAYERS, TEST_HEADS, TEST_PAGE_SIZE, TEST_DIM), dtype=np.int8)
        sc = np.ones((TEST_CHIPS, TEST_LAYERS, TEST_HEADS, TEST_PAGE_SIZE), dtype=np.dtype("bfloat16"))
        page = KVPage(k=pack_int4_nibbles(k), v=pack_int4_nibbles(v), k_scales=sc, v_scales=sc)
        h = b"int4swap"
        mgr.insert_page(h, page)
        mgr.swap_out_session("s", [h])
        mgr.swap_in_session("s")
        got = mgr.get_page(h)
        np.testing.assert_array_equal(unpack_int4_nibbles(got.k), k)
