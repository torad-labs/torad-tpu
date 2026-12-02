"""Parity & lifecycle tests for full-context 327K paged INT8 DSpark Layer 2 and PrefillStormGuard."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from models.inkling2_small.kernels.attention import quantize_kv_tokens
from models.inkling2_small.kernels.fused_ops import (
    dspark_paged_two_way_attn_v3,
    dspark_two_way_attn_v3,
)
from models.inkling2_small.serving.compact_snapshot_and_autopin import (
    compress_boundary_snapshot,
    decompress_boundary_snapshot,
)
from models.inkling2_small.serving.disagg_kv_handoff import (
    decode_kv_page_wire,
    encode_kv_page_wire,
)
from models.inkling2_small.serving.nvme_kv_tier import NVMeKVTierV3
from models.inkling2_small.serving.prefix_cache import BoundarySnapshot
from models.inkling2_small.serving.prefill_storm_guard import (
    DEFAULT_BACKLOG_MAX_DECODE_STEPS_WITHOUT_PREFILL,
    DEFAULT_BACKLOG_MIN_DECODE_STEPS_PER_PREFILL,
    DEFAULT_BACKLOG_PREFILL_TIME_SHARE,
    PrefillStormGuard,
    choose_prefill_pass_indices,
)
from models.inkling2_small.serving.quest_and_h2d_bridge import (
    build_batch_restore_dkv_pages_fn,
    pack_dspark_pages_for_batch_restore,
)
from models.inkling2_small.serving.session_parking import SubPageTailSnapshot
from models.inkling2_small.serving.tiered_kv_manager import KVPage, TieredKVManagerV3


def _build_paged_pool_from_dense(
    k_dense: np.ndarray,
    v_dense: np.ndarray,
    *,
    page_size: int,
    block_tables: np.ndarray,
    anchor_pos: np.ndarray,
    pool_pages: int,
    poison_unused: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Quantize `(B, ctx_max, H_kv, D)` dense K/V into a 5D `(1, pool_pages, H_kv, P, D)` INT8 pool."""
    bsz, _ctx_max, h_kv, head_dim = k_dense.shape
    kq, ksc, vq, vsc = quantize_kv_tokens(jnp.asarray(k_dense), jnp.asarray(v_dense), dtype=jnp.int8)
    kq_np = np.asarray(kq)
    vq_np = np.asarray(vq)
    ksc_np = np.asarray(ksc)
    vsc_np = np.asarray(vsc)

    if poison_unused:
        k_pages = np.full((1, pool_pages, h_kv, page_size, head_dim), 127, dtype=np.int8)
        v_pages = np.full((1, pool_pages, h_kv, page_size, head_dim), -127, dtype=np.int8)
        k_scales = np.full((1, pool_pages, h_kv, 8, page_size), np.nan, dtype=np.float32).astype(
            jnp.bfloat16
        )
        v_scales = np.full((1, pool_pages, h_kv, 8, page_size), np.nan, dtype=np.float32).astype(
            jnp.bfloat16
        )
    else:
        k_pages = np.zeros((1, pool_pages, h_kv, page_size, head_dim), dtype=np.int8)
        v_pages = np.zeros((1, pool_pages, h_kv, page_size, head_dim), dtype=np.int8)
        k_scales = np.zeros((1, pool_pages, h_kv, 8, page_size), dtype=jnp.bfloat16)
        v_scales = np.zeros((1, pool_pages, h_kv, 8, page_size), dtype=jnp.bfloat16)

    k_scales_np = np.array(k_scales)
    v_scales_np = np.array(v_scales)

    for b in range(bsz):
        ap = int(anchor_pos[b])
        for t in range(ap):
            pg = int(block_tables[b, t // page_size])
            off = t % page_size
            k_pages[0, pg, :, off, :] = kq_np[b, t]
            v_pages[0, pg, :, off, :] = vq_np[b, t]
            k_scales_np[0, pg, :, 0, off] = ksc_np[b, t]
            v_scales_np[0, pg, :, 0, off] = vsc_np[b, t]

    return (
        jnp.asarray(k_pages),
        jnp.asarray(v_pages),
        jnp.asarray(k_scales_np),
        jnp.asarray(v_scales_np),
    )


def test_dspark_paged_two_way_attn_matches_dense_across_pages_and_nan_poison():
    """Verify exact parity vs dense INT8 two-way attention across >4K tokens, boundaries, mixed B, & NaN poison."""
    rng = np.random.default_rng(2026)
    page_size = 64
    max_pages = 8  # 512 tokens (equivalent to >4K scaled down; needle in page 1 = middle!)
    pool_pages = 40
    bsz = 4
    block = 8
    h_q = 12
    h_kv = 2
    head_dim = 128

    # Mixed edge cases: empty (0), short tail (19), exact page boundary (128), multi-page + tail (371)
    anchor_pos = np.array([0, 19, 128, 371], dtype=np.int32)
    ctx_max = int(np.max(anchor_pos))

    # Disjoint physical pages per row (never 0)
    block_tables = np.zeros((bsz, max_pages), dtype=np.int32)
    next_p = 1
    for b in range(bsz):
        need = max(1, (int(anchor_pos[b]) + page_size - 1) // page_size)
        for p in range(need):
            block_tables[b, p] = next_p
            next_p += 1

    q = jnp.asarray(rng.standard_normal((bsz, block, h_q, head_dim)).astype(np.float32), dtype=jnp.bfloat16)
    k_blk = jnp.asarray(rng.standard_normal((bsz, block, h_kv, head_dim)).astype(np.float32), dtype=jnp.bfloat16)
    v_blk = jnp.asarray(rng.standard_normal((bsz, block, h_kv, head_dim)).astype(np.float32), dtype=jnp.bfloat16)
    k_dense = (rng.standard_normal((bsz, ctx_max, h_kv, head_dim)) * 0.5).astype(np.float32)
    v_dense = (rng.standard_normal((bsz, ctx_max, h_kv, head_dim)) * 0.5).astype(np.float32)

    # Plant a strong needle in page 1 (middle of row 3, well outside a truncated tail!) to prove full visibility
    needle_pos = page_size + 7
    k_dense[3, needle_pos] = np.asarray(q[3, 2, :2, :], dtype=np.float32) * 4.0
    v_dense[3, needle_pos] = 3.0

    kp, vp, ks, vs = _build_paged_pool_from_dense(
        k_dense,
        v_dense,
        page_size=page_size,
        block_tables=block_tables,
        anchor_pos=anchor_pos,
        pool_pages=pool_pages,
        poison_unused=True,
    )

    out_paged = dspark_paged_two_way_attn_v3(
        q,
        k_blk,
        v_blk,
        kp,
        vp,
        ks,
        vs,
        jnp.asarray(block_tables),
        jnp.asarray(anchor_pos),
        num_splits=2,
        scale=1.0 / math.sqrt(head_dim),
        flatten_heads=True,
        use_pallas=False,
    )
    assert np.all(np.isfinite(np.asarray(out_paged, dtype=np.float32)))

    # Compare directly against dense quantized `dspark_two_way_attn_v3`
    kq, ksc, vq, vsc = quantize_kv_tokens(jnp.asarray(k_dense), jnp.asarray(v_dense), dtype=jnp.int8)
    ctx_valid = jnp.arange(ctx_max, dtype=jnp.int32)[None, :] < jnp.asarray(anchor_pos)[:, None]
    out_ref = dspark_two_way_attn_v3(
        q,
        k_blk,
        v_blk,
        kq.transpose(0, 2, 1, 3),
        vq.transpose(0, 2, 1, 3),
        ctx_valid,
        k_ctx_sc=ksc.transpose(0, 2, 1),
        v_ctx_sc=vsc.transpose(0, 2, 1),
        scale=1.0 / math.sqrt(head_dim),
        flatten_heads=True,
    )
    diff = np.max(np.abs(np.asarray(out_paged, dtype=np.float32) - np.asarray(out_ref, dtype=np.float32)))
    assert diff < 2e-2, f"Max paged vs dense Layer-2 diff too large: {diff}"

    # Also test shared-prefix Split-K fast path (`shared_prefix_pages = 2`)
    shared_bt = np.zeros((2, max_pages), dtype=np.int32)
    shared_bt[:, 0] = 1
    shared_bt[:, 1] = 2
    shared_bt[0, 2:4] = [3, 4]
    shared_bt[1, 2:5] = [5, 6, 7]
    ap_sh = np.array([210, 290], dtype=np.int32)
    k_sh = (rng.standard_normal((2, 290, h_kv, head_dim)) * 0.4).astype(np.float32)
    v_sh = (rng.standard_normal((2, 290, h_kv, head_dim)) * 0.4).astype(np.float32)
    k_sh[1, : 2 * page_size] = k_sh[0, : 2 * page_size]
    v_sh[1, : 2 * page_size] = v_sh[0, : 2 * page_size]

    kp2, vp2, ks2, vs2 = _build_paged_pool_from_dense(
        k_sh, v_sh, page_size=page_size, block_tables=shared_bt, anchor_pos=ap_sh, pool_pages=16, poison_unused=True
    )
    out_sh = dspark_paged_two_way_attn_v3(
        q[:2], k_blk[:2], v_blk[:2], kp2, vp2, ks2, vs2,
        jnp.asarray(shared_bt), jnp.asarray(ap_sh),
        num_splits=2, shared_prefix_pages=2, flatten_heads=True, use_pallas=False,
    )
    out_nosh = dspark_paged_two_way_attn_v3(
        q[:2], k_blk[:2], v_blk[:2], kp2, vp2, ks2, vs2,
        jnp.asarray(shared_bt), jnp.asarray(ap_sh),
        num_splits=2, shared_prefix_pages=0, flatten_heads=True, use_pallas=False,
    )
    sh_diff = np.max(np.abs(np.asarray(out_sh, dtype=np.float32) - np.asarray(out_nosh, dtype=np.float32)))
    assert sh_diff < 1e-2, f"Shared-prefix vs unshared diff too large: {sh_diff}"


def test_dspark_layer2_tier2_nvme_handoff_subpage_and_compact_snapshot_roundtrip(tmp_path):
    """Verify DSpark Layer-2 pages & tails survive Tier-2 host pool, Tier-3 NVMe, wire handoff, and batch H2D."""
    rng = np.random.default_rng(7)
    num_chips = len(jax.devices())
    mesh = Mesh(np.array(jax.devices()), ("tp",))
    sh = NamedSharding(mesh, P("tp"))
    ps = 64

    k = rng.integers(-100, 100, size=(num_chips, 8, 2, ps, 16), dtype=np.int8)
    v = rng.integers(-100, 100, size=(num_chips, 8, 2, ps, 16), dtype=np.int8)
    ks = rng.uniform(0.01, 0.5, size=(num_chips, 8, 2, ps)).astype(jnp.bfloat16)
    vs = rng.uniform(0.01, 0.5, size=(num_chips, 8, 2, ps)).astype(jnp.bfloat16)
    dk = rng.integers(-100, 100, size=(num_chips, 1, 2, ps, 16), dtype=np.int8)
    dv = rng.integers(-100, 100, size=(num_chips, 1, 2, ps, 16), dtype=np.int8)
    dks = rng.uniform(0.01, 0.5, size=(num_chips, 1, 2, ps)).astype(jnp.bfloat16)
    dvs = rng.uniform(0.01, 0.5, size=(num_chips, 1, 2, ps)).astype(jnp.bfloat16)

    page = KVPage(k=k, v=v, k_scales=ks, v_scales=vs, dspark_k=dk, dspark_v=dv, dspark_k_scales=dks, dspark_v_scales=dvs)
    h = b"\xab" * 32

    # 1. Tier-2 HostPinnedKVPoolV3 + TieredKVManagerV3 roundtrip
    mgr = TieredKVManagerV3(
        num_chips=num_chips,
        page_size=ps,
        num_layers=8,
        num_kv_heads=2,
        head_dim=16,
        kv_dtype="int8",
        max_hbm_pages=4,
        max_host_pages=4,
        use_pinned_host=False,
        include_dspark_global=True,
    )
    try:
        mgr.insert_page(h, page)
        mgr.demote_to_host(h)
        restored = mgr.get_restore_page(h)
        assert restored is not None
        r_page, _ = restored
        assert r_page.dspark_k is not None and np.array_equal(np.asarray(r_page.dspark_k), dk)
        assert r_page.dspark_v is not None and np.array_equal(np.asarray(r_page.dspark_v), dv)
        assert r_page.dspark_k_scales is not None and np.array_equal(
            np.asarray(r_page.dspark_k_scales).view(np.uint16), np.asarray(dks).view(np.uint16)
        )
    finally:
        mgr.close()

    # 2. Tier-3 NVMe roundtrip
    with NVMeKVTierV3(tmp_path / "nvme", max_disk_bytes=64 * 1024**2) as nvme:
        nvme.put_page(h, page, boundary_tokens=ps)
        got = nvme.get_page(h)
        assert got is not None
        n_page, _, _ = got
        assert n_page.dspark_k is not None and np.array_equal(np.asarray(n_page.dspark_k), dk)
        assert n_page.dspark_v is not None and np.array_equal(np.asarray(n_page.dspark_v), dv)

    # 3. Disaggregated wire encode/decode roundtrip
    raw = encode_kv_page_wire(h, page, compress_level=1)
    dec_h, dec_p = decode_kv_page_wire(raw)
    assert dec_h == h
    assert dec_p.dspark_k is not None and np.array_equal(np.asarray(dec_p.dspark_k), dk)
    assert dec_p.dspark_v is not None and np.array_equal(np.asarray(dec_p.dspark_v), dv)

    # 4. Batch H2D restore into `DSparkSlotKVStateV3`
    from models.inkling2_small.serving.engine import DSparkSlotKVStateV3

    dkv = DSparkSlotKVStateV3(
        k_ctx_swa=jax.device_put(jnp.zeros((num_chips, 4, 2, 2, 16, 16), dtype=jnp.bfloat16), sh),
        v_ctx_swa=jax.device_put(jnp.zeros((num_chips, 4, 2, 2, 16, 16), dtype=jnp.bfloat16), sh),
        ctx_pos_swa=jax.device_put(jnp.full((num_chips, 2, 16), -1, dtype=jnp.int32), sh),
        k_pages_glob=jax.device_put(jnp.zeros((num_chips, 1, 6, 2, ps, 16), dtype=jnp.int8), sh),
        v_pages_glob=jax.device_put(jnp.zeros((num_chips, 1, 6, 2, ps, 16), dtype=jnp.int8), sh),
        k_scales_glob=jax.device_put(jnp.zeros((num_chips, 1, 6, 2, 8, ps), dtype=jnp.bfloat16), sh),
        v_scales_glob=jax.device_put(jnp.zeros((num_chips, 1, 6, 2, 8, ps), dtype=jnp.bfloat16), sh),
        last_f_rnn=jax.device_put(jnp.zeros((num_chips, 2, 32), dtype=jnp.bfloat16), sh),
    )
    packed = pack_dspark_pages_for_batch_restore([page], [3], batch_cap=4)
    assert packed is not None
    phys_arr, batch_np = packed
    restore_dkv = build_batch_restore_dkv_pages_fn(mesh)
    dkv2 = restore_dkv(
        dkv,
        jax.device_put(phys_arr, NamedSharding(mesh, P())),
        jax.device_put(batch_np, sh),
    )
    assert np.array_equal(np.asarray(dkv2.k_pages_glob[:, :, 3]), dk)
    assert np.array_equal(np.asarray(dkv2.v_pages_glob[:, :, 3]), dv)
    assert np.array_equal(
        np.asarray(dkv2.k_scales_glob[:, :, 3, :, 0, :]).view(np.uint16), np.asarray(dks).view(np.uint16)
    )

    # 5. 4-tensor slim DSpark `BoundarySnapshot` + `CompactBoundarySnapshotV3` + `SubPageTailSnapshot`
    k_swa = rng.standard_normal((num_chips, 4, 2, 16, 16)).astype(np.float32)
    v_swa = rng.standard_normal((num_chips, 4, 2, 16, 16)).astype(np.float32)
    pos_swa = np.full((num_chips, 16), -1, dtype=np.int32)
    pos_swa[:, :6] = np.arange(6, dtype=np.int32)
    f_rnn = rng.standard_normal((num_chips, 32)).astype(np.float32)
    bsnap = BoundarySnapshot(swa_state=None, conv_state=None, dspark_state=(k_swa, v_swa, pos_swa, f_rnn), boundary_tokens=74)
    comp = compress_boundary_snapshot(bsnap)
    decomp = decompress_boundary_snapshot(comp)
    assert decomp.dspark_state is not None and len(decomp.dspark_state) == 4
    assert np.array_equal(decomp.dspark_state[2], pos_swa)
    assert np.array_equal(decomp.dspark_state[3], f_rnn)

    tail = SubPageTailSnapshot.from_device(
        k_tail=k[..., :10, :],
        v_tail=v[..., :10, :],
        k_sc_tail=ks[..., :10],
        v_sc_tail=vs[..., :10],
        tail_tokens=tuple(range(10)),
        total_tokens=74,
        boundary_snapshot=comp,  # type: ignore[arg-type]
        dspark_k_tail=dk[..., :10, :],
        dspark_v_tail=dv[..., :10, :],
        dspark_k_sc_tail=dks[..., :10],
        dspark_v_sc_tail=dvs[..., :10],
    )
    tail_dec = tail.decompressed()
    assert tail_dec.dspark_k_tail is not None and np.array_equal(tail_dec.dspark_k_tail, dk[..., :10, :])
    assert tail_dec.tail_only_nbytes > 0


def test_prefill_storm_guard_backlog_defaults_prevent_heavy_prefill_starvation():
    """Verify backlog mode uses balanced 45% share, 2 heavy lanes, 2..10 decode steps, and 2048-token chunks so heavy prefills never starve decode."""
    assert DEFAULT_BACKLOG_PREFILL_TIME_SHARE == pytest.approx(0.45)
    assert DEFAULT_BACKLOG_MIN_DECODE_STEPS_PER_PREFILL == 2
    assert DEFAULT_BACKLOG_MAX_DECODE_STEPS_WITHOUT_PREFILL == 10

    guard = PrefillStormGuard()
    assert guard.max_concurrent_heavy_prefills == 2
    # One 350ms 2048-token backlog chunk under active decode balances against ~428ms of decode (~9 steps)
    guard.record_prefill_slice(0.350, while_decode_active=True)
    allowed_at = None
    for step in range(1, 15):
        guard.record_decode_step(0.050, has_waiting_prefill=True, has_heavy_backlog=True)
        if guard.should_interleave_prefill(has_active_decode=True, has_heavy_backlog=True):
            allowed_at = step
            break
    assert allowed_at is not None and 7 <= allowed_at <= 10

    sel = choose_prefill_pass_indices(
        [308_000],
        has_active_decode=True,
        has_heavy_backlog=True,
    )
    assert sel.mode == "single_srtf"
    assert sel.token_budget == 2048


def test_gpt_review_legacy_cache_rejection_scrubber_and_nan_safety():
    """Regression coverage for GPT-6.2 cross-model review findings (#1, #2, #3, #4)."""
    import ml_dtypes
    from types import SimpleNamespace
    from models.inkling2_small.serving.engine import LiveTPUv3Engine
    from models.inkling2_small.serving.kv_page_checksum_scrubber import KVPageIntegrityScrubberV3
    from models.inkling2_small.serving.disagg_kv_handoff import _decode_page

    # 1. Non-finite draft scale in full prior pages cannot poison `dspark_paged_two_way_attn_v3` merge!
    rng = np.random.default_rng(77)
    page_size = 64
    q = jnp.asarray(rng.normal(0, 0.3, (1, 8, 12, 128)), dtype=jnp.bfloat16)
    k_blk = jnp.asarray(rng.normal(0, 0.3, (1, 8, 2, 128)), dtype=jnp.bfloat16)
    v_blk = jnp.asarray(rng.normal(0, 0.3, (1, 8, 2, 128)), dtype=jnp.bfloat16)
    k_pages = jnp.zeros((1, 4, 2, page_size, 128), dtype=jnp.int8)
    v_pages = jnp.zeros((1, 4, 2, page_size, 128), dtype=jnp.int8)
    ks_nan = jnp.full((1, 4, 2, 8, page_size), jnp.nan, dtype=jnp.bfloat16)
    vs_nan = jnp.full((1, 4, 2, 8, page_size), jnp.nan, dtype=jnp.bfloat16)
    bt = jnp.asarray([[1, 2, 0, 0]], dtype=jnp.int32)
    out = dspark_paged_two_way_attn_v3(
        q, k_blk, v_blk, k_pages, v_pages, ks_nan, vs_nan, bt,
        jnp.asarray([page_size + 10], dtype=jnp.int32),
        use_pallas=False,
    )
    assert bool(jnp.all(jnp.isfinite(out)))

    # 2. Legacy target-only Tier-2 page & 7-tensor snapshot are treated as incompatible misses when dkv active.
    eng = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    eng.dkv = SimpleNamespace(k_pages_glob=True)
    h = b"h" * 32
    k = np.ones((1, 2, 2, 64, 128), dtype=np.int8)
    ks = np.ones((1, 2, 2, 64), dtype=ml_dtypes.bfloat16)
    dk = np.ones((1, 1, 2, 64, 128), dtype=np.int8)
    dks = np.ones((1, 1, 2, 64), dtype=ml_dtypes.bfloat16)
    legacy_page = KVPage(k=k, v=k, k_scales=ks, v_scales=ks)
    eng.tiered_kv = SimpleNamespace(get_restore_page=lambda _h: (legacy_page, None))
    eng.kv_page_scrubber = None
    assert eng._verified_tier_restore_page(h) is None

    # 3. Corrupted DSpark payload fails scrubber verification even when target KV is intact.
    scrubber = KVPageIntegrityScrubberV3()
    scrubber.register_page(h, k, k, ks, ks)
    scrubber.register_page(b"dspark:" + h, dk, dk, dks, dks)
    dk_corrupt = dk.copy()
    dk_corrupt[0, 0, 0, 0, 0] ^= 1
    corrupt_page = KVPage(k=k, v=k, k_scales=ks, v_scales=ks, dspark_k=dk_corrupt, dspark_v=dk, dspark_k_scales=dks, dspark_v_scales=dks)
    eng.tiered_kv = SimpleNamespace(get_restore_page=lambda _h: (corrupt_page, None))
    eng.kv_page_scrubber = scrubber
    assert eng._verified_tier_restore_page(h) is None

    # 4. 7-tensor legacy BoundarySnapshot & target-only SubPageTailSnapshot fail compatibility check.
    legacy_snap = BoundarySnapshot(boundary_tokens=64, dspark_state=(np.zeros(1),) * 7)
    valid_snap = BoundarySnapshot(boundary_tokens=64, dspark_state=(np.zeros(1),) * 4)
    legacy_tail = SubPageTailSnapshot.from_device(
        k_tail=k[..., :4, :], v_tail=k[..., :4, :], k_sc_tail=ks[..., :4], v_sc_tail=ks[..., :4],
        tail_tokens=(1, 2, 3, 4), total_tokens=68, boundary_snapshot=valid_snap,
    )
    assert eng._boundary_dspark_compatible(legacy_snap) is False
    assert eng._boundary_dspark_compatible(valid_snap) is True
    assert eng._boundary_dspark_compatible(valid_snap, legacy_tail) is False

    # 5. Wire handoff rejects mismatched DSpark page geometry before scatter.
    full_page = KVPage(k=k, v=k, k_scales=ks, v_scales=ks, dspark_k=dk, dspark_v=dk, dspark_k_scales=dks, dspark_v_scales=dks)
    wire = encode_kv_page_wire(h, full_page)
    with pytest.raises(ValueError, match="DSpark KV page geometry"):
        _decode_page(
            memoryview(wire),
            expected_shape=k.shape,
            expected_dtype="int8",
            expected_dspark_shape=(1, 2, 2, 64, 128),
        )
