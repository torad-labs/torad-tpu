"""Regression tests for P1-B (`begin_prefill` bounded async waits), P1-D (`q_len in {2..7}` SWA
verify Pallas parity & zero-NaN isolation), P1-F (`_step_prefill_chunk` redundant `wait_until_idle`
removal), and Cython 3 `.so` native compilation of all modified runtime modules.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sysconfig
import threading
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import pytest

from tests.support.engines import NoPrefillReservations
from torad_tpu.kernels.attention import dispatch as attn_mod
from torad_tpu.kernels.attention import sliding_window as fswa_mod
from torad_tpu.kernels.attention.dispatch import (
    BLOCKSPEC_PAGE_SIZE,
    quantize_kv_tokens,
    swa_ring_attention_v3,
)
from torad_tpu.kernels.attention.sliding_window import (
    build_swa_q8_ring_mask_v3,
    swa_fused_q8_pallas_v3,
)
from torad_tpu.kernels.primitives.fused import (
    post_conv_res_q8_pallas_v3,
    split_swa_qkvgrs,
)
from torad_tpu.engine import executor as engine_mod
from torad_tpu.scheduler import loop as sched_mod
from torad_tpu.engine.executor import TurnAwarePrefixCacheV3
from torad_tpu.cache.prefix.pages import (
    BoundarySnapshot,
    compute_page_hashes,
)
from torad_tpu.models.inkling2_small import numerics as numerics_mod
from torad_tpu.models.inkling2_small.scan import AsyncBoundarySnapshotter
from torad_tpu.cache.transcript.continuity import AsyncTurnParker, PendingTurnParkJob
from torad_tpu.models.inkling2_small.config import D_REL, HEAD_DIM, RMS_NORM_EPS, SLIDING_WINDOW_SIZE


def _make_lightweight_engine_for_begin_prefill(
    *,
    prefix_cache: TurnAwarePrefixCacheV3,
    snapshotter: AsyncBoundarySnapshotter | None,
    turn_parker: AsyncTurnParker | None,
) -> engine_mod.LiveTPUv3Engine:
    """Construct a fast, zero-XLA-compile `LiveTPUv3Engine` exercising the real `begin_prefill` path."""
    eng = engine_mod.LiveTPUv3Engine.__new__(engine_mod.LiveTPUv3Engine)
    eng.max_context = 32_768
    eng.max_pages_per_seq = 32
    eng.max_slots = 16
    eng.global_kv_pages = 64
    eng.prefix_cache = prefix_cache
    eng.tiered_kv = None
    eng._write_through_worker = None
    eng._async_snapshotter = snapshotter
    eng._async_turn_parker = turn_parker
    eng.enable_turn_parking = turn_parker is not None
    eng.kv_precision_router = None
    eng.think_time_predictor = None
    eng._numerical_canary_probe_sid = None

    eng._exec_lock = threading.RLock()
    eng._exec_lock_depth = 0
    eng._exec_lock_released_s = 0.0
    eng.exec_lock_max_hold_ms = 0.0
    eng.exec_lock_holds_over_250ms = 0
    eng._exec_lock_over_by_phase = {}
    eng.exec_lock_last_slow_phase = ""

    eng.sessions = {}
    eng._free_slots = list(range(1, eng.max_slots + 1))
    eng._free_pages = list(range(10, 10 + eng.global_kv_pages))
    eng.peak_resident = 0

    eng.slots = SimpleNamespace()
    eng.gkv = SimpleNamespace()
    eng.dkv = None
    eng._reset_slot_fn = lambda slots, _sid: slots
    eng._reset_gkv_near_slot_fn = None
    eng._reset_dkv_slot_fn = None
    eng._reset_quest_page_fn = None
    eng._extract_gkv_near_slot_fn = None
    eng._restore_gkv_near_slot_fn = None
    eng._fused_restore_boundary_fn = None
    eng._restore_dkv_slot_fn = None
    eng.restored_boundaries: list[tuple[int, int]] = []
    eng.restore_slot_boundary = lambda slot_id, snap: eng.restored_boundaries.append(
        (int(slot_id), int(snap.boundary_tokens))
    )
    return eng


# ---------------------------------------------------------------------------
# 1. P1-B: Bounded `wait_for_hashes` & `wait_if_matching` around `begin_prefill`
# ---------------------------------------------------------------------------
def test_p1b_begin_prefill_under_50ms_when_snapshotter_and_parker_blocked_2s():
    """Verify `begin_prefill` returns in `< 50 ms` even when BOTH `AsyncBoundarySnapshotter`
    and `AsyncTurnParker` background workers are artificially blocked for `2.0s`, never holds
    `_exec_lock` while waiting, and cleanly falls back to the deepest restorable snapshot.
    """
    ps = BLOCKSPEC_PAGE_SIZE  # 1024
    cache = TurnAwarePrefixCacheV3(page_size=ps, compact_snapshots=False)

    snap_gate = threading.Event()
    park_gate = threading.Event()
    snap_worker_entered = threading.Event()
    park_worker_entered = threading.Event()

    def _extract_fn(_slots, _dkv, _sid):
        return (
            (np.zeros((1, 4), dtype=np.float32),),
            (np.zeros((1, 4), dtype=np.float32),),
            None,
        )

    def _blocked_snap_hook():
        snap_worker_entered.set()
        snap_gate.wait(timeout=2.0)

    def _blocked_park_commit(job: PendingTurnParkJob):
        park_worker_entered.set()
        park_gate.wait(timeout=2.0)
        return job.slot_id, []

    snapper = AsyncBoundarySnapshotter(
        cache,
        extract_fn=_extract_fn,
        before_device_get_hook=_blocked_snap_hook,
    )
    parker = AsyncTurnParker(_blocked_park_commit)

    try:
        prompt_tokens = [17] * (2 * ps + 128)
        hashes = compute_page_hashes(prompt_tokens, page_size=ps)
        assert len(hashes) == 2

        # Page 1 is already committed with a restorable BoundarySnapshot at 1024 tokens.
        snap_p1 = BoundarySnapshot(
            swa_state=(np.zeros((1, 4), dtype=np.float32),),
            conv_state=(np.zeros((1, 4), dtype=np.float32),),
            dspark_state=None,
            boundary_tokens=ps,
        )
        cache.insert_or_pin_page(None, hashes[0], 1, snapshot=snap_p1)
        cache.release_pages([hashes[0]])

        # Page 2 has an in-flight BoundarySnapshot whose worker is blocked for 2.0s!
        snapper.submit_boundary_snapshot(
            hashes[1],
            slots=None,
            dkv=None,
            slot_id=1,
            boundary_tokens=2 * ps,
            parent_hash=hashes[0],
            phys_page=2,
        )
        cache.release_pages([hashes[1]])
        assert snap_worker_entered.wait(timeout=1.0)
        assert snapper.pending_count == 1

        # Also enqueue an in-flight matching turn park whose worker is blocked for 2.0s!
        parker.submit(
            PendingTurnParkJob(
                session_id="parked-prev",
                slot_id=16,
                token_ids=prompt_tokens[: 2 * ps + 64],
                page_table=[1, 2, 3],
                cached_page_hashes=[hashes[0]],
                device_boundary_tuple=(),
                device_tail_tuple=None,
                tail_phys_page=3,
                submitted_at=time.monotonic(),
            )
        )
        assert park_worker_entered.wait(timeout=1.0)
        assert parker.pending_count == 1

        eng = _make_lightweight_engine_for_begin_prefill(
            prefix_cache=cache,
            snapshotter=snapper,
            turn_parker=parker,
        )
        # Exclude slot 16 (owned by in-flight park job) from initial free list
        eng._free_slots = list(range(1, 16))

        lock_depths_during_wait: list[int] = []
        orig_wait_hashes = snapper.wait_for_hashes
        orig_wait_park = parker.wait_if_matching

        def _checked_wait_hashes(*args, **kwargs):
            lock_depths_during_wait.append(int(eng._exec_lock_depth))
            return orig_wait_hashes(*args, **kwargs)

        def _checked_wait_park(*args, **kwargs):
            lock_depths_during_wait.append(int(eng._exec_lock_depth))
            return orig_wait_park(*args, **kwargs)

        snapper.wait_for_hashes = _checked_wait_hashes  # type: ignore[method-assign]
        parker.wait_if_matching = _checked_wait_park  # type: ignore[method-assign]

        t0 = time.perf_counter()
        sess = eng.begin_prefill("live-req-1", prompt_tokens)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert elapsed_ms < 50.0, (
            f"begin_prefill stalled for {elapsed_ms:.2f} ms (must be < 50 ms when workers are blocked 2.0s)"
        )
        assert lock_depths_during_wait == [0, 0], (
            f"_exec_lock must NEVER be held while waiting on background threads, got depths={lock_depths_during_wait}"
        )
        # Conservative fast path: restored deepest already-ready snapshot (1024 tokens) cleanly!
        assert sess.prefill_pos == ps
        assert eng.restored_boundaries == [(sess.slot_id, ps)]
        assert eng.exec_lock_holds_over_250ms == 0
        assert eng.exec_lock_max_hold_ms < 25.0
        mem_sample = eng._build_memory_telemetry_sample()
        assert mem_sample.snapshot_max_bytes == cache.max_snapshot_bytes + cache.max_parked_tail_bytes
    finally:
        snap_gate.set()
        park_gate.set()
        snapper.close(wait=False)
        parker.close(timeout=1.0)


# ---------------------------------------------------------------------------
# 2. P1-D: `q_len in {3, 4, 5}` SWA Verify Flash Pallas vs `use_pallas=False`
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("q_len", [3, 4, 5])
def test_p1d_swa_verify_q3_q4_q5_pallas_vs_pure_jax_ref_interpret_zero_nan(q_len: int, monkeypatch):
    """Verify `q_len in {3, 4, 5}` SWA verify (`swa_ring_attention_v3` with `use_pallas=True`,
    `swa_fused_q8_pallas_v3`, and `post_conv_res_q8_pallas_v3`) matches `use_pallas=False`
    pure-JAX reference within `bf16` tolerance on TPU interpret mode with zero NaNs, even when
    invalid/evicted/rolled-back SWA ring slots carry poisoned `NaN` scales!
    """
    rng = np.random.default_rng(9100 + q_len)
    bsz, h_q, h_kv, hd, d_rel, w_len = 2, 12, 2, HEAD_DIM, D_REL, SLIDING_WINDOW_SIZE
    # Row 0 crosses the 1024-token sliding-window eviction cliff (`q0 = 1022`);
    # Row 1 has short history (`q0 = 37`) + rolled-back speculative draft slots at `q0 .. q0 + 3`.
    q0_list = [1022, 37]
    q_positions_8 = jnp.asarray(
        [[q0 + j for j in range(8)] for q0 in q0_list], dtype=jnp.int32
    )
    q_positions = q_positions_8[:, :q_len]

    rp_np = np.full((bsz, w_len), -1, dtype=np.int32)
    live_mask = np.zeros((bsz, w_len), dtype=bool)
    for b, q0 in enumerate(q0_list):
        lo = max(0, q0 - w_len - 8)
        for pos in range(lo, q0):
            s = pos % w_len
            rp_np[b, s] = pos
            if (q0 - pos) < w_len:
                live_mask[b, s] = True
        # Poison rolled-back draft positions `q0 .. q0 + 2` in the ring (must be ignored since `ring_pos >= q0`)!
        for stale_draft_pos in range(q0, q0 + 3):
            s = stale_draft_pos % w_len
            rp_np[b, s] = stale_draft_pos
            live_mask[b, s] = False

    k_ring = jnp.asarray(rng.integers(-95, 96, size=(bsz, h_kv, w_len, hd), dtype=np.int8))
    v_ring = jnp.asarray(rng.integers(-95, 96, size=(bsz, h_kv, w_len, hd), dtype=np.int8))
    ks_f32 = rng.uniform(0.004, 0.025, size=(bsz, h_kv, w_len)).astype(np.float32)
    vs_f32 = rng.uniform(0.004, 0.025, size=(bsz, h_kv, w_len)).astype(np.float32)
    # Poison ALL non-live ring slots (uninitialized `-1`, evicted `dist >= 1024`, and rolled-back `>= q0`) with NaN!
    stale_3d = ~np.broadcast_to(live_mask[:, None, :], ks_f32.shape)
    vs_poison = np.where(stale_3d, np.float32(np.nan), vs_f32)
    k_ring_sc = jnp.asarray(ks_f32, dtype=jnp.bfloat16)
    v_ring_sc = jnp.asarray(vs_poison, dtype=jnp.bfloat16)
    ring_pos = jnp.asarray(rp_np, dtype=jnp.int32)

    q_8 = jnp.asarray(rng.normal(0.0, 0.35, (bsz, 8, h_q, hd)), dtype=jnp.bfloat16)
    r_8 = jnp.asarray(rng.normal(0.0, 0.25, (bsz, 8, h_q, d_rel)), dtype=jnp.bfloat16)
    sinks_8 = jnp.asarray(rng.normal(0.0, 0.4, (bsz, 8, h_q)), dtype=jnp.bfloat16)
    gate_8 = jnp.asarray(rng.normal(0.0, 0.6, (bsz, 8, h_q * hd)), dtype=jnp.bfloat16)
    kn_8 = jnp.asarray(rng.normal(0.0, 0.35, (bsz, 8, h_kv, hd)), dtype=jnp.bfloat16)
    vn_8 = jnp.asarray(rng.normal(0.0, 0.35, (bsz, 8, h_kv, hd)), dtype=jnp.bfloat16)
    rel_bias_w = jnp.asarray(rng.normal(0.0, 0.08, (w_len, d_rel)), dtype=jnp.bfloat16)

    q_sub = q_8[:, :q_len]
    r_sub = r_8[:, :q_len]
    sinks_sub = sinks_8[:, :q_len]
    gate_sub = gate_8[:, :q_len]
    kn_sub = kn_8[:, :q_len]
    vn_sub = vn_8[:, :q_len]

    # Spy to confirm Pallas kernel is genuinely invoked when `use_pallas=True` and NOT when `use_pallas=False`.
    pallas_calls: list[tuple[int, int]] = []
    orig_flash_verify = fswa_mod.swa_ring_verify_flash_pallas_v3

    def _wrapped_flash_verify(q_arg, *args, **kwargs):
        pallas_calls.append((int(q_arg.shape[0]), int(q_arg.shape[1])))
        return orig_flash_verify(q_arg, *args, **kwargs)

    monkeypatch.setattr(fswa_mod, "swa_ring_verify_flash_pallas_v3", _wrapped_flash_verify)

    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            out_ref = swa_ring_attention_v3(
                q_sub,
                r_sub,
                sinks_sub,
                rel_bias_w,
                k_ring,
                v_ring,
                k_ring_sc,
                v_ring_sc,
                ring_pos,
                q_positions,
                k_new=kn_sub,
                v_new=vn_sub,
                ring_is_modulo=True,
                gate=gate_sub,
                use_pallas=False,
            )
            assert pallas_calls == [], "use_pallas=False must run pure-JAX reference without Pallas!"

            out_pallas = swa_ring_attention_v3(
                q_sub,
                r_sub,
                sinks_sub,
                rel_bias_w,
                k_ring,
                v_ring,
                k_ring_sc,
                v_ring_sc,
                ring_pos,
                q_positions,
                k_new=kn_sub,
                v_new=vn_sub,
                ring_is_modulo=True,
                gate=gate_sub,
                use_pallas=True,
            )
            assert pallas_calls == [(bsz, q_len)], (
                f"Expected swa_ring_verify_flash_pallas_v3 call [(bsz={bsz}, q_len={q_len})], got {pallas_calls}"
            )

            out_pallas_q8 = swa_ring_attention_v3(
                q_8,
                r_8,
                sinks_8,
                rel_bias_w,
                k_ring,
                v_ring,
                k_ring_sc,
                v_ring_sc,
                ring_pos,
                q_positions_8,
                k_new=kn_8,
                v_new=vn_8,
                ring_is_modulo=True,
                gate=gate_8,
                use_pallas=True,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    out_pallas_f32 = np.asarray(out_pallas.astype(jnp.float32))
    out_ref_f32 = np.asarray(out_ref.astype(jnp.float32))
    out_q8_prefix_f32 = np.asarray(out_pallas_q8[:, :q_len].astype(jnp.float32))

    assert out_pallas.shape == (bsz, q_len, h_q, hd)
    assert np.isfinite(out_pallas_f32).all(), f"NaN/Inf in Pallas SWA verify at q_len={q_len}!"
    assert np.isfinite(out_ref_f32).all(), f"NaN/Inf in pure-JAX SWA ref at q_len={q_len}!"
    # 100% bitwise causal invariance against full Q=8 Pallas verify on rows `0 .. q_len - 1`!
    np.testing.assert_array_equal(out_pallas_f32, out_q8_prefix_f32)
    # Numerical parity against `use_pallas=False` pure-JAX reference within bf16 tolerance!
    np.testing.assert_allclose(out_pallas_f32, out_ref_f32, rtol=1.5e-2, atol=1.5e-2)

    # Also verify end-to-end fused prologue+attention (`swa_fused_q8_pallas_v3`) + `post_conv_res_q8_pallas_v3`
    # at `q_len` (including `q_len=5` for `B=32` `draft_k=4`) vs pure-JAX `use_pallas=False` unfused reference!
    qk_clip = 22.627416997969522
    rel_clip_thr = 8.0
    qkvgrs_f32 = rng.normal(0.0, 1.2, (bsz, q_len, 3840)).astype(np.float32)
    qkvgrs_f32[..., 3776:3788] = rng.normal(0.0, 0.4, (bsz, q_len, 12))
    qkvgrs_f32[..., 3788:3800] = rng.normal(0.0, 0.04, (bsz, q_len, 12))
    qkvgrs_f32[..., 3800:] = 0.0
    qkvgrs = jnp.asarray(qkvgrs_f32, dtype=jnp.bfloat16)

    past_k = jnp.asarray(rng.normal(0.0, 0.5, (2, bsz, 3, 256)), dtype=jnp.bfloat16)
    past_v = jnp.asarray(rng.normal(0.0, 0.5, (2, bsz, 3, 256)), dtype=jnp.bfloat16)
    k_conv = jnp.asarray(rng.normal(0.0, 0.15, (2, 256, 4)), dtype=jnp.float32)
    v_conv = jnp.asarray(rng.normal(0.0, 0.15, (2, 256, 4)), dtype=jnp.float32)
    q_clip = jnp.asarray(rng.uniform(0.7, 1.3, (2, 12, hd)), dtype=jnp.float32)
    rel_clip = jnp.asarray(rng.uniform(0.7, 1.3, (2, 12, d_rel)), dtype=jnp.float32)
    rel_bias_all = jnp.stack([rel_bias_w, rel_bias_w], axis=0)
    rel_bias_rev_t_all = jnp.swapaxes(rel_bias_all[:, ::-1, :], 1, 2)

    swa_kr_ro = jnp.broadcast_to(k_ring[None, ...], (2, bsz, h_kv, w_len, hd))
    swa_vr_ro = jnp.broadcast_to(v_ring[None, ...], (2, bsz, h_kv, w_len, hd))
    swa_ks_ro = jnp.broadcast_to(k_ring_sc[None, :, :, None, :], (2, bsz, h_kv, 8, w_len))
    swa_vs_ro = jnp.broadcast_to(v_ring_sc[None, :, :, None, :], (2, bsz, h_kv, 8, w_len))
    slot_ids = jnp.arange(bsz, dtype=jnp.int32)
    valid_8_bf16, qp0_mod_w = build_swa_q8_ring_mask_v3(ring_pos, q_positions)
    q_row_valid = (jnp.arange(8, dtype=jnp.int32) < q_len)[None, :, None]
    valid_8_bf16 = jnp.where(q_row_valid, valid_8_bf16, jnp.bfloat16(0.0))

    # Pure-JAX unfused reference (`use_pallas=False`)
    q_p, g_p, k_p, v_p, r_p, sk_p = split_swa_qkvgrs(qkvgrs)
    k_c_ref, _ = numerics_mod._short_conv_1d(k_p, past_k[1], k_conv[1], None)
    v_c_ref, _ = numerics_mod._short_conv_1d(v_p, past_v[1], v_conv[1], None)
    q_h_ref = numerics_mod._l2_clip(q_p.reshape(bsz, q_len, 12, hd), q_clip[1], qk_clip)
    k_h_ref = numerics_mod._l2_clip(k_c_ref.reshape(bsz, q_len, 2, hd), None, qk_clip)
    v_h_ref = numerics_mod._rms_norm(v_c_ref.reshape(bsz, q_len, 2, hd), None, RMS_NORM_EPS)
    r_h_ref = numerics_mod._l2_clip(r_p.reshape(bsz, q_len, 12, d_rel), rel_clip[1], rel_clip_thr)
    kq_ref, ksc_ref, vq_ref, vsc_ref = quantize_kv_tokens(k_h_ref, v_h_ref, dtype=jnp.int8)
    kn_q_ref = kq_ref.astype(jnp.bfloat16) * ksc_ref.astype(jnp.bfloat16)[..., None]
    vn_q_ref = vq_ref.astype(jnp.bfloat16) * vsc_ref.astype(jnp.bfloat16)[..., None]
    attn_ref = swa_ring_attention_v3(
        q_h_ref,
        r_h_ref,
        sk_p,
        rel_bias_all[1],
        k_ring,
        v_ring,
        k_ring_sc,
        v_ring_sc,
        ring_pos,
        q_positions,
        k_new=kn_q_ref,
        v_new=vn_q_ref,
        ring_is_modulo=True,
        gate=g_p,
        use_pallas=False,
    ).reshape(bsz, q_len, 1536)

    d_post = 1152
    res_post = jnp.asarray(rng.normal(0.0, 0.4, (bsz, q_len, d_post)), dtype=jnp.bfloat16)
    x_post = jnp.asarray(rng.normal(0.0, 0.4, (bsz, q_len, d_post)), dtype=jnp.bfloat16)
    past_post_3 = jnp.asarray(rng.normal(0.0, 0.4, (2, bsz, 3, d_post)), dtype=jnp.bfloat16)
    past_post_8 = jnp.pad(past_post_3, ((0, 0), (0, 0), (0, 5), (0, 0)))
    w_post_c4 = jnp.asarray(rng.normal(0.0, 0.15, (2, d_post, 4)), dtype=jnp.float32)
    w_post_8 = jnp.pad(jnp.swapaxes(w_post_c4, 1, 2), ((0, 0), (0, 4), (0, 0)))
    conv_post_ref, _ = numerics_mod._short_conv_1d(x_post, past_post_3[1], w_post_c4[1], None)
    post_ref = (res_post.astype(jnp.float32) + conv_post_ref.astype(jnp.float32)).astype(jnp.bfloat16)

    try:
        with pltpu.force_tpu_interpret_mode(params):
            gated_got, kq_got, vq_got, ks_got, vs_got = swa_fused_q8_pallas_v3(
                qkvgrs,
                past_k,
                past_v,
                k_conv,
                v_conv,
                q_clip,
                rel_clip,
                rel_bias_rev_t_all,
                swa_kr_ro,
                swa_vr_ro,
                swa_ks_ro,
                swa_vs_ro,
                valid_8_bf16,
                slot_ids,
                qp0_mod_w,
                swa_idx=1,
                layer_idx=1,
                qk_clip=qk_clip,
                rel_clip_thr=rel_clip_thr,
                rms_norm_eps=RMS_NORM_EPS,
                ks_indexed_by_slot=False,
                interpret=True,
            )
            post_got = post_conv_res_q8_pallas_v3(
                res_post,
                x_post,
                past_post_8,
                w_post_8,
                layer_idx=1,
                w_idx=1,
                add_residual=True,
                return_past_out=False,
                interpret=True,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    gated_got_f32 = np.asarray(gated_got.astype(jnp.float32))
    attn_ref_f32 = np.asarray(attn_ref.astype(jnp.float32))
    post_got_f32 = np.asarray(post_got.astype(jnp.float32))
    post_ref_f32 = np.asarray(post_ref.astype(jnp.float32))

    assert gated_got.shape == (bsz, q_len, 1536)
    assert np.isfinite(gated_got_f32).all()
    assert np.isfinite(post_got_f32).all()
    np.testing.assert_array_equal(np.asarray(kq_got), np.asarray(kq_ref.transpose(0, 2, 1, 3)))
    np.testing.assert_array_equal(np.asarray(vq_got), np.asarray(vq_ref.transpose(0, 2, 1, 3)))
    np.testing.assert_array_equal(np.asarray(ks_got), np.asarray(ksc_ref.transpose(0, 2, 1)))
    np.testing.assert_array_equal(np.asarray(vs_got), np.asarray(vsc_ref.transpose(0, 2, 1)))
    np.testing.assert_allclose(gated_got_f32, attn_ref_f32, rtol=1.5e-2, atol=1.5e-2)
    np.testing.assert_allclose(post_got_f32, post_ref_f32, rtol=1e-2, atol=2e-3)


# ---------------------------------------------------------------------------
# 3. P1-F: `_step_prefill_chunk` skips redundant `wait_until_idle()` on pipelined decode
# ---------------------------------------------------------------------------
def test_p1f_step_prefill_chunk_skips_wait_until_idle_on_pipelined_engine():
    """Verify `_step_prefill_chunk` NEVER calls `engine.wait_until_idle()` when the engine
    supports async pipelined decode (`LiveTPUv3Engine` contract), eliminating full-device
    interleave stalls on both incomplete and completed prefill slices.
    """

    class _Sess:
        def __init__(self, sid: str, toks: list[int]):
            self.session_id = sid
            self.slot_id = 1
            self.prefill_tokens = list(toks)
            self.prefill_pos = 0
            self.token_ids: list[int] = []
            self.page_table = [1, 2, 3, 4]
            self.snapshot_target_pages = frozenset()

    class _PipelinedEng(NoPrefillReservations):
        max_slots = 16
        max_context = 327_680
        dspark_weights = None
        stop_token_ids = (2,)
        draft_depth = 0
        free_page_count = 512

        def __init__(self):
            self.sessions: dict[str, _Sess] = {}
            self.wait_idle_calls = 0

        def begin_prefill(self, sid: str, prompt_tokens: list[int], **_kw):
            s = _Sess(sid, prompt_tokens)
            self.sessions[sid] = s
            return s

        def prefill_one_chunk(self, sid: str, *, temperature=0.0, top_p=0.95, max_chunk_tokens=None):
            s = self.sessions[sid]
            step = min(1024, int(max_chunk_tokens or 1024), len(s.prefill_tokens) - s.prefill_pos)
            s.prefill_pos += step
            if s.prefill_pos >= len(s.prefill_tokens):
                s.token_ids = list(s.prefill_tokens)
                s.prefill_tokens = []
                return step, 10
            return step, None

        def submit_plain_step(self, session_ids, input_tokens, **_kw):
            raise NotImplementedError

        def submit_plain_step_from_meta(self, sig, meta_dev):
            raise NotImplementedError

        def commit_plain_materialized(self, sig, toks, next_meta):
            raise NotImplementedError

        def submit_dspark_step(self, session_ids, input_tokens, **_kw):
            raise NotImplementedError

        def submit_dspark_step_from_meta(self, sig, meta_dev):
            raise NotImplementedError

        def commit_dspark_materialized(self, sig, emitted, n_acc, next_meta):
            raise NotImplementedError

        def wait_until_idle(self):
            self.wait_idle_calls += 1

        def close_session(self, sid: str, *, commit_turn: bool = True):
            self.sessions.pop(sid, None)

    tok = SimpleNamespace(get_vocab=lambda: {"<eos>": 2}, decode=lambda ids, **_: "x")
    eng = _PipelinedEng()
    sched = sched_mod.AsyncLiveTPUv3Scheduler(eng, tok, use_dspark=False, max_batch_size=16)
    sched.stop()
    assert sched._supports_async_pipeline is True

    # Seed one active decoder and one 3072-token prefill job (runs incomplete slices + final slice).
    eng.begin_prefill("dec-0", [1] * 32)
    eng.sessions["dec-0"].token_ids = [1] * 32
    eng.sessions["dec-0"].prefill_tokens = []
    sched._active.append(
        sched_mod._ActiveDecode(
            req=SimpleNamespace(
                req_id="dec-0",
                temperature=0.0,
                top_p=1.0,
                tenant_id="default",
                cancelled=threading.Event(),
            ),
            session_id="dec-0",
            next_input_token=11,
            decoder=SimpleNamespace(push=lambda _t: "", flush=lambda: ""),
            parser=SimpleNamespace(),
        )
    )

    pf_tokens = [9] * 3072
    eng.begin_prefill("pf-0", pf_tokens)
    pf_req = sched_mod._PendingRequest(
        req_id="pf-0",
        prompt_tokens=pf_tokens,
        max_tokens=4,
        temperature=0.0,
        top_p=1.0,
        stop_strings=(),
        out_queue=sched_mod._AsyncOutQueue(),
        loop=None,
    )
    sched._prefilling.append(
        sched_mod._PrefillJob(req=pf_req, session_id="pf-0", cached_tokens=0)
    )

    # Slice 1 (incomplete, `first_tok is None` while `self._active` is non-empty): 0 `wait_until_idle` calls!
    sched._step_prefill_chunk(1024)
    assert eng.wait_idle_calls == 0
    assert len(sched._prefilling) == 1

    # Remaining slices through completion (`first_tok == 10`): still 0 `wait_until_idle` calls!
    while sched._prefilling:
        sched._step_prefill_chunk(1024)
    assert eng.wait_idle_calls == 0

    # Also verify that even on a non-pipelined engine, a COMPLETED slice (`first_tok is not None`,
    # already host-synchronized via `first_tok` transfer) skips the redundant `wait_until_idle()`.
    class _SyncOnlyEng(NoPrefillReservations):
        max_slots = 16
        max_context = 327_680
        dspark_weights = None
        stop_token_ids = (2,)
        draft_depth = 0
        free_page_count = 512

        def __init__(self):
            self.sessions: dict[str, _Sess] = {}
            self.wait_idle_calls = 0

        def begin_prefill(self, sid: str, prompt_tokens: list[int], **_kw):
            s = _Sess(sid, prompt_tokens)
            self.sessions[sid] = s
            return s

        def prefill_one_chunk(self, sid: str, *, temperature=0.0, top_p=0.95, max_chunk_tokens=None):
            s = self.sessions[sid]
            step = min(1024, int(max_chunk_tokens or 1024), len(s.prefill_tokens) - s.prefill_pos)
            s.prefill_pos += step
            if s.prefill_pos >= len(s.prefill_tokens):
                s.token_ids = list(s.prefill_tokens)
                s.prefill_tokens = []
                return step, 10
            return step, None

        def decode_step_plain(self, session_ids, input_tokens, **_kw):
            return [10 for _ in session_ids]

        def wait_until_idle(self):
            self.wait_idle_calls += 1

        def close_session(self, sid: str, *, commit_turn: bool = True):
            self.sessions.pop(sid, None)

    sync_eng = _SyncOnlyEng()
    sync_sched = sched_mod.AsyncLiveTPUv3Scheduler(sync_eng, tok, use_dspark=False, max_batch_size=16)
    sync_sched.stop()
    assert sync_sched._supports_async_pipeline is False

    sync_eng.begin_prefill("dec-s0", [1] * 32)
    sync_eng.sessions["dec-s0"].token_ids = [1] * 32
    sync_eng.sessions["dec-s0"].prefill_tokens = []
    sync_sched._active.append(
        sched_mod._ActiveDecode(
            req=SimpleNamespace(
                req_id="dec-s0",
                temperature=0.0,
                top_p=1.0,
                tenant_id="default",
                cancelled=threading.Event(),
            ),
            session_id="dec-s0",
            next_input_token=11,
            decoder=SimpleNamespace(push=lambda _t: "", flush=lambda: ""),
            parser=SimpleNamespace(),
        )
    )
    short_pf = [9] * 512
    sync_eng.begin_prefill("pf-short", short_pf)
    sync_pf_req = sched_mod._PendingRequest(
        req_id="pf-short",
        prompt_tokens=short_pf,
        max_tokens=4,
        temperature=0.0,
        top_p=1.0,
        stop_strings=(),
        out_queue=sched_mod._AsyncOutQueue(),
        loop=None,
    )
    sync_sched._prefilling.append(
        sched_mod._PrefillJob(req=sync_pf_req, session_id="pf-short", cached_tokens=0)
    )
    sync_sched._step_prefill_chunk(1024)
    assert len(sync_sched._prefilling) == 0
    assert sync_eng.wait_idle_calls == 0


# ---------------------------------------------------------------------------
# 4. Cython 3 `cythonize(..., nthreads=0)` + `build_ext` -> `.so` Verification
# ---------------------------------------------------------------------------
def test_cython_build_imports_source_free_cli_and_compiles_device_programs(tmp_path: Path):
    """Use release module names and load compiled packages outside the source tree."""
    import os
    import subprocess
    import sys

    from tools.build_binary import _collect_module_targets

    pytest.importorskip("Cython", minversion="3.0.0")
    from Cython.Build import cythonize
    from setuptools import Distribution, Extension
    from setuptools.command.build_ext import build_ext

    repo_root = Path(__file__).resolve().parents[1]
    targets = _collect_module_targets(repo_root, git_sha="abc1234")
    # Exercise the CLI closure and representative hot modules. CI separately
    # translates the entire runtime, including every operator family.
    hot = {
        "torad_tpu.engine.executor",
        "torad_tpu.scheduler.loop",
        "torad_tpu.kernels.attention.dispatch",
    }
    model = "torad_tpu.models.inkling2_small."
    selected = [
        t for t in targets
        if t.dotted_name in hot | {"torad_tpu.__init__", "torad_tpu.cli"}
        or t.dotted_name.startswith("torad_tpu.config.")
        or (t.dotted_name.startswith(model) and t.dotted_name[len(model):] in {
            "state", "numerics", "sampling", "forward", "dspark", "decode",
        })
    ]

    stage_dir = tmp_path / "src"
    build_temp = tmp_path / "build_temp"
    build_lib = tmp_path / "build_lib"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

    extensions: list[Extension] = []
    expected_sos: list[Path] = []
    for target in selected:
        staged = stage_dir / (target.rel_out_path + ".py")
        staged.parent.mkdir(parents=True, exist_ok=True)
        if target.generated_source is not None:
            staged.write_text(target.generated_source, encoding="utf-8")
        else:
            shutil.copy2(target.source_path, staged)
        mod_name = target.dotted_name
        extensions.append(
            Extension(
                mod_name,
                [str(staged)],
                extra_compile_args=["-O1", "-g0"],
            )
        )
        expected_sos.append(build_lib / (target.rel_out_path + ext_suffix))

    cythonized = cythonize(
        extensions,
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        build_dir=str(build_temp / "c_src"),
        nthreads=0,
        quiet=True,
    )

    dist = Distribution({"name": "torad_tpu_cython_check", "ext_modules": cythonized})
    cmd = build_ext(dist)
    cmd.initialize_options()
    cmd.build_lib = str(build_lib)
    cmd.build_temp = str(build_temp / "obj")
    cmd.parallel = 4
    cmd.finalize_options()
    cmd.run()

    for so_path in expected_sos:
        assert so_path.is_file(), f"Expected compiled shared library missing: {so_path}"
        assert so_path.stat().st_size > 0, f"Compiled shared library is empty: {so_path}"

    env = os.environ.copy()
    env.pop("TORAD_TPU_BUILD_SHA", None)
    subprocess.run(
        [sys.executable, "-I", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
from torad_tpu import cli, get_build_sha
assert get_build_sha() == "abc1234"
cfg = cli.parse_server_args(["--model", "weights.gguf"], environ={})
assert cfg.model == "weights.gguf"
assert "jax" not in sys.modules
""", str(build_lib)],
        cwd=tmp_path, env=env, check=True,
    )
