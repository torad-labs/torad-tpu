"""Unit & concurrency tests for `v3_scan_pipeline_and_async_snap.py` (Wave 2E).

Covers:
  1. `choose_v3_scan_unroll` & `estimate_hlo_icache_footprint` across prefill, plain `Q=1` decode,
     verify `Q=8`, and `TORAD_TPU_OUTER_UNROLL` / `TORAD_TPU_SWA_UNROLL` overrides `{1, 2, 4, 8}`.
  2. Exact bit-for-bit parity of `apply_block_local_state_updates_v3` (per-block carry updates with
     `0 bytes` cross-scan `all_deltas`) vs post-scan full-48-layer `.at[].set()` scatter across
     8 blocks × (5 SWA + 1 Global) layers, including `valid_batch` masking, duplicate dummy padded
     indices, and `Q > ring_size` circular wrap.
  3. Exact bit-for-bit parity of `pack_compact_verify_conv_ring_v3` & `select_accepted_conv_window_v3`
     across all 9 `n_accepts` slices (`0..8`) vs `live_tpu_v3_runner.py` full-window concat + slice.
  4. Deterministic race-free correctness of `AsyncBoundarySnapshotter`: mutating & donating `slots`
     and `dkv` immediately after `submit_boundary_snapshot(...)` *before* the background D2H worker
     runs `jax.device_get`, plus concurrent `get_or_wait_snapshot` & `match_prefix` waiters.
"""

from __future__ import annotations

import threading
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from torad_tpu.engine.executor import (
    DSparkSlotKVStateV3,
    GlobalKVPoolV3,
    SessionSlotStatesV3,
)
from torad_tpu.cache.prefix.pages import (
    BoundarySnapshot,
    V3PagePrefixCache,
    hash_page,
)
from torad_tpu.engine.sessions.boundary import AsyncBoundarySnapshotter, capture_slot_boundary_batched
from torad_tpu.engine.sessions.transfers import build_extract_slot_boundary_tuple_fn
from torad_tpu.models.inkling2_small.scan import (
    OUTER_UNROLL_ENV_VAR,
    SWA_UNROLL_ENV_VAR,
    VALID_OUTER_UNROLL_SWEEP,
    choose_v3_scan_unroll,
    estimate_hlo_icache_footprint,
    estimate_scan_delta_bytes_v3,
    extract_verify_conv_new_tokens_v3,
    pack_compact_verify_conv_ring_v3,
    select_accepted_conv_window_v3,
    apply_block_local_state_updates_v3,
)


def _assert_arrays_bit_identical(actual: np.ndarray | jax.Array, expected: np.ndarray | jax.Array) -> None:
    a = np.asarray(actual)
    e = np.asarray(expected)
    assert a.shape == e.shape, f"Shape mismatch: {a.shape} != {e.shape}"
    assert a.dtype == e.dtype, f"Dtype mismatch: {a.dtype} != {e.dtype}"
    a_bytes = np.ascontiguousarray(a).view(np.uint8)
    e_bytes = np.ascontiguousarray(e).view(np.uint8)
    assert np.array_equal(a_bytes, e_bytes), (
        f"Bit-level mismatch for shape={a.shape}, dtype={a.dtype}"
    )


def _assert_snapshots_bit_identical(actual: BoundarySnapshot, expected: BoundarySnapshot) -> None:
    assert actual.boundary_tokens == expected.boundary_tokens
    assert actual.nbytes == expected.nbytes
    for a_leaf, e_leaf in zip(
        jax.tree.leaves((actual.swa_state, actual.conv_state, actual.dspark_state)),
        jax.tree.leaves((expected.swa_state, expected.conv_state, expected.dspark_state)),
        strict=True,
    ):
        _assert_arrays_bit_identical(a_leaf, e_leaf)


# ---------------------------------------------------------------------------
# 1. I-Cache-Aware Outer/Inner `lax.scan` Unroll Policy Tests
# ---------------------------------------------------------------------------
class TestV3ScanUnrollController:
    @pytest.mark.parametrize("q_len", [16, 64, 512, 1024, 2048])
    def test_prefill_defaults_to_outer1_swa5(
        self, monkeypatch: pytest.MonkeyPatch, q_len: int
    ) -> None:
        monkeypatch.delenv(OUTER_UNROLL_ENV_VAR, raising=False)
        monkeypatch.delenv(SWA_UNROLL_ENV_VAR, raising=False)
        plan = choose_v3_scan_unroll(is_prefill=True, batch_size=1, q_len=q_len, num_blocks=8)
        outer_u, swa_u = plan
        assert (outer_u, swa_u) == (1, 5)
        assert plan.unrolled_layers_per_iter == 6
        assert not plan.enables_two_stage_weight_prefetch

    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    @pytest.mark.parametrize("q_len", [1, 8])
    def test_small_batch_decode_and_verify8_default_to_outer8_swa5(
        self, monkeypatch: pytest.MonkeyPatch, batch_size: int, q_len: int
    ) -> None:
        monkeypatch.delenv(OUTER_UNROLL_ENV_VAR, raising=False)
        monkeypatch.delenv(SWA_UNROLL_ENV_VAR, raising=False)
        plan = choose_v3_scan_unroll(
            is_prefill=False, batch_size=batch_size, q_len=q_len, num_blocks=8
        )
        assert (plan.outer_unroll, plan.swa_unroll) == (8, 5)
        assert plan.unrolled_swa_layers == 40
        assert plan.unrolled_global_layers == 8
        assert plan.unrolled_layers_per_iter == 48
        assert plan.enables_two_stage_weight_prefetch

    @pytest.mark.parametrize("batch_size", [8, 16, 24])
    @pytest.mark.parametrize("q_len", [1, 8])
    def test_large_batch_decode_and_verify8_default_to_outer1_swa5(
        self, monkeypatch: pytest.MonkeyPatch, batch_size: int, q_len: int
    ) -> None:
        monkeypatch.delenv(OUTER_UNROLL_ENV_VAR, raising=False)
        monkeypatch.delenv(SWA_UNROLL_ENV_VAR, raising=False)
        plan = choose_v3_scan_unroll(
            is_prefill=False, batch_size=batch_size, q_len=q_len, num_blocks=8
        )
        assert (plan.outer_unroll, plan.swa_unroll) == (1, 5)
        assert plan.unrolled_swa_layers == 5
        assert plan.unrolled_global_layers == 1
        assert plan.unrolled_layers_per_iter == 6
        assert not plan.enables_two_stage_weight_prefetch

    @pytest.mark.parametrize("sweep_outer", VALID_OUTER_UNROLL_SWEEP)
    @pytest.mark.parametrize("is_prefill", [True, False])
    def test_env_var_and_explicit_overrides(
        self, monkeypatch: pytest.MonkeyPatch, sweep_outer: int, is_prefill: bool
    ) -> None:
        monkeypatch.setenv(OUTER_UNROLL_ENV_VAR, str(sweep_outer))
        monkeypatch.setenv(SWA_UNROLL_ENV_VAR, "3")
        p_env = choose_v3_scan_unroll(is_prefill=is_prefill, batch_size=4, q_len=8, num_blocks=8)
        assert (p_env.outer_unroll, p_env.swa_unroll) == (sweep_outer, 3)

        # Explicit string override takes precedence over os.environ
        p_str = choose_v3_scan_unroll(
            is_prefill=is_prefill, batch_size=4, q_len=8, num_blocks=8, env_override="4,5"
        )
        assert (p_str.outer_unroll, p_str.swa_unroll) == (4, 5)

        p_kv = choose_v3_scan_unroll(
            is_prefill=is_prefill,
            batch_size=4,
            q_len=8,
            num_blocks=8,
            env_override="outer=2,swa=5",
        )
        assert (p_kv.outer_unroll, p_kv.swa_unroll) == (2, 5)

    def test_invalid_unroll_values_raise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(OUTER_UNROLL_ENV_VAR, raising=False)
        monkeypatch.delenv(SWA_UNROLL_ENV_VAR, raising=False)
        with pytest.raises(ValueError):
            choose_v3_scan_unroll(True, 1, 1, num_blocks=8, env_override="0")
        with pytest.raises(ValueError):
            choose_v3_scan_unroll(False, 1, 1, num_blocks=8, env_override="16")
        with pytest.raises(ValueError):
            choose_v3_scan_unroll(False, 1, 1, num_blocks=8, env_override="2,9")
        with pytest.raises(ValueError):
            choose_v3_scan_unroll(False, 1, 1, num_blocks=8, env_override="not_an_int")

    def test_icache_footprint_diagnostics(self) -> None:
        est_1 = estimate_hlo_icache_footprint(outer_unroll=1, swa_unroll=5)
        est_2 = estimate_hlo_icache_footprint(outer_unroll=2, swa_unroll=5)
        est_4 = estimate_hlo_icache_footprint(outer_unroll=4, swa_unroll=5)
        est_8 = estimate_hlo_icache_footprint(outer_unroll=8, swa_unroll=5)

        assert est_1.fits_v5p_icache is True
        assert est_2.fits_v5p_icache is True
        assert est_4.fits_v5p_icache is False
        assert est_8.fits_v5p_icache is False

        assert est_2.unrolled_total_layers == 12
        assert est_8.unrolled_total_layers == 48
        assert est_2.cross_block_dma_stages == 2
        assert est_2.loop_code_reduction_vs_full_unroll == pytest.approx(4.0)
        assert est_1.loop_code_reduction_vs_full_unroll == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# 2. Zero-Delta Per-Block Carry Updater & Verify-8 ShortConv Parity Tests
# ---------------------------------------------------------------------------
def _make_chip_local_states(
    rng: np.random.Generator,
    *,
    num_blocks: int = 8,
    max_slots: int = 4,
    num_pages: int = 6,
    page_size: int = 32,
    ring_size: int = 32,
    h_kv: int = 2,
    head_dim: int = 16,
    hidden_size: int = 32,
) -> tuple[GlobalKVPoolV3, SessionSlotStatesV3]:
    n_swa = num_blocks * 5
    n_layers = num_blocks * 6
    kv_chans = h_kv * head_dim

    gkv = GlobalKVPoolV3(
        k_pages=jnp.asarray(
            rng.integers(-100, 100, size=(num_blocks, num_pages, h_kv, page_size, head_dim), dtype=np.int8)
        ),
        v_pages=jnp.asarray(
            rng.integers(-100, 100, size=(num_blocks, num_pages, h_kv, page_size, head_dim), dtype=np.int8)
        ),
        k_scales=jnp.asarray(
            rng.standard_normal((num_blocks, num_pages, h_kv, 8, page_size), dtype=np.float32)
        ).astype(jnp.bfloat16),
        v_scales=jnp.asarray(
            rng.standard_normal((num_blocks, num_pages, h_kv, 8, page_size), dtype=np.float32)
        ).astype(jnp.bfloat16),
    )

    slots = SessionSlotStatesV3(
        swa_k_ring=jnp.asarray(
            rng.integers(-100, 100, size=(n_swa, max_slots, h_kv, ring_size, head_dim), dtype=np.int8)
        ),
        swa_v_ring=jnp.asarray(
            rng.integers(-100, 100, size=(n_swa, max_slots, h_kv, ring_size, head_dim), dtype=np.int8)
        ),
        swa_k_sc=jnp.asarray(
            rng.standard_normal((n_swa, max_slots, h_kv, ring_size), dtype=np.float32)
        ).astype(jnp.bfloat16),
        swa_v_sc=jnp.asarray(
            rng.standard_normal((n_swa, max_slots, h_kv, ring_size), dtype=np.float32)
        ).astype(jnp.bfloat16),
        swa_ring_pos=jnp.asarray(
            rng.integers(-1, 500, size=(max_slots, ring_size), dtype=np.int32)
        ),
        conv_k=jnp.asarray(
            rng.standard_normal((n_layers, max_slots, 3, kv_chans), dtype=np.float32)
        ).astype(jnp.bfloat16),
        conv_v=jnp.asarray(
            rng.standard_normal((n_layers, max_slots, 3, kv_chans), dtype=np.float32)
        ).astype(jnp.bfloat16),
        conv_attn_post=jnp.asarray(
            rng.standard_normal((n_layers, max_slots, 3, hidden_size), dtype=np.float32)
        ).astype(jnp.bfloat16),
        conv_ffn_post=jnp.asarray(
            rng.standard_normal((n_layers, max_slots, 3, hidden_size), dtype=np.float32)
        ).astype(jnp.bfloat16),
    )
    return gkv, slots


class TestBlockLocalCarryAndCompactVerify:
    @pytest.mark.parametrize("outer_unroll", [1, 2, 4, 8])
    @pytest.mark.parametrize("q_len", [1, 8])
    def test_in_block_carry_matches_post_scan_48_layer_scatter_bit_for_bit(
        self, outer_unroll: int, q_len: int
    ) -> None:
        rng = np.random.default_rng(42 + outer_unroll * 10 + q_len)
        num_blocks = 8
        num_layers = 48
        n_swa_layers = 40
        max_slots = 6
        bsz = 4
        h_kv = 2
        head_dim = 16
        kv_chans = h_kv * head_dim
        hidden_size = 32
        ring_size = 32
        page_size = 32
        n_tok = bsz * q_len

        gkv0, slots0 = _make_chip_local_states(
            rng,
            num_blocks=num_blocks,
            max_slots=max_slots,
            num_pages=8,
            page_size=page_size,
            ring_size=ring_size,
            h_kv=h_kv,
            head_dim=head_dim,
            hidden_size=hidden_size,
        )

        # Synthetic per-block outputs across all 8 blocks × (5 SWA + 1 Global)
        swa_kq_all = jnp.asarray(
            rng.integers(-127, 127, size=(num_blocks, 5, bsz, h_kv, q_len, head_dim), dtype=np.int8)
        )
        swa_vq_all = jnp.asarray(
            rng.integers(-127, 127, size=(num_blocks, 5, bsz, h_kv, q_len, head_dim), dtype=np.int8)
        )
        swa_ks_all = jnp.asarray(
            rng.standard_normal((num_blocks, 5, bsz, h_kv, q_len), dtype=np.float32)
        ).astype(jnp.bfloat16)
        swa_vs_all = jnp.asarray(
            rng.standard_normal((num_blocks, 5, bsz, h_kv, q_len), dtype=np.float32)
        ).astype(jnp.bfloat16)

        gkq_all = jnp.asarray(
            rng.integers(-127, 127, size=(num_blocks, n_tok, h_kv, head_dim), dtype=np.int8)
        )
        gvq_all = jnp.asarray(
            rng.integers(-127, 127, size=(num_blocks, n_tok, h_kv, head_dim), dtype=np.int8)
        )
        gksc_all = jnp.asarray(
            rng.standard_normal((num_blocks, n_tok, h_kv), dtype=np.float32)
        ).astype(jnp.bfloat16)
        gvsc_all = jnp.asarray(
            rng.standard_normal((num_blocks, n_tok, h_kv), dtype=np.float32)
        ).astype(jnp.bfloat16)

        swa_ck_all = jnp.asarray(
            rng.standard_normal((num_blocks, 5, bsz, 3, kv_chans), dtype=np.float32)
        ).astype(jnp.bfloat16)
        swa_cv_all = jnp.asarray(
            rng.standard_normal((num_blocks, 5, bsz, 3, kv_chans), dtype=np.float32)
        ).astype(jnp.bfloat16)
        swa_cap_all = jnp.asarray(
            rng.standard_normal((num_blocks, 5, bsz, 3, hidden_size), dtype=np.float32)
        ).astype(jnp.bfloat16)
        swa_cfp_all = jnp.asarray(
            rng.standard_normal((num_blocks, 5, bsz, 3, hidden_size), dtype=np.float32)
        ).astype(jnp.bfloat16)

        g_ck_all = jnp.asarray(
            rng.standard_normal((num_blocks, bsz, 3, kv_chans), dtype=np.float32)
        ).astype(jnp.bfloat16)
        g_cv_all = jnp.asarray(
            rng.standard_normal((num_blocks, bsz, 3, kv_chans), dtype=np.float32)
        ).astype(jnp.bfloat16)
        g_cap_all = jnp.asarray(
            rng.standard_normal((num_blocks, bsz, 3, hidden_size), dtype=np.float32)
        ).astype(jnp.bfloat16)
        g_cfp_all = jnp.asarray(
            rng.standard_normal((num_blocks, bsz, 3, hidden_size), dtype=np.float32)
        ).astype(jnp.bfloat16)

        slot_ids = jnp.asarray([1, 3, 4, 5], dtype=jnp.int32)
        valid_batch = jnp.asarray([True, False, True, False], dtype=jnp.bool_)
        base_pos = jnp.asarray([10, 20, 35, 50], dtype=jnp.int32)[:, None]
        q_positions = base_pos + jnp.arange(q_len, dtype=jnp.int32)[None, :]
        write_phys = jnp.asarray([[1], [2], [4], [6]], dtype=jnp.int32) * jnp.ones(
            (1, q_len), dtype=jnp.int32
        )
        write_offs = (q_positions % page_size).astype(jnp.int32)

        # ---- Reference: exact `live_tpu_v3_runner.py` lines 710-804 post-scan scatter ----
        @jax.jit
        def _run_reference(gkv: GlobalKVPoolV3, slots: SessionSlotStatesV3):
            ring_idx = q_positions & (ring_size - 1)
            valid_tok = jnp.repeat(valid_batch, q_len)
            h2_idx = jnp.arange(h_kv, dtype=jnp.int32)
            prior_ring_pos = slots.swa_ring_pos[slot_ids]

            def _ref_blk(carry_pos_sum, blk_idx):
                # Read ring_pos across all 8 blocks to verify invariant
                pos_acc = carry_pos_sum + jnp.sum(prior_ring_pos)
                blk_delta = (
                    (
                        swa_kq_all[blk_idx],
                        swa_vq_all[blk_idx],
                        swa_ks_all[blk_idx],
                        swa_vs_all[blk_idx],
                        swa_ck_all[blk_idx],
                        swa_cv_all[blk_idx],
                        swa_cap_all[blk_idx],
                        swa_cfp_all[blk_idx],
                    ),
                    gkq_all[blk_idx],
                    gvq_all[blk_idx],
                    gksc_all[blk_idx],
                    gvsc_all[blk_idx],
                    g_ck_all[blk_idx],
                    g_cv_all[blk_idx],
                    g_cap_all[blk_idx],
                    g_cfp_all[blk_idx],
                )
                return pos_acc, blk_delta

            pos_sum, all_deltas = jax.lax.scan(
                _ref_blk, jnp.int32(0), jnp.arange(num_blocks, dtype=jnp.int32), unroll=8
            )
            (
                all_swa,
                all_gkq,
                all_gvq,
                all_gksc,
                all_gvsc,
                all_g_ck,
                all_g_cv,
                all_g_cap,
                all_g_cfp,
            ) = all_deltas
            (
                all_swa_kq,
                all_swa_vq,
                all_swa_ks,
                all_swa_vs,
                all_swa_ck,
                all_swa_cv,
                all_swa_cap,
                all_swa_cfp,
            ) = all_swa

            blk_3d = jnp.arange(num_blocks, dtype=jnp.int32)[:, None, None]
            phys_3d = write_phys.reshape(1, n_tok, 1)
            h2_3d = h2_idx[None, None, :]
            offs_3d = write_offs.reshape(1, n_tok, 1)
            zero_3d = jnp.zeros((1, 1, 1), dtype=jnp.int32)
            m_gkv = valid_tok[None, :, None, None]
            m_gsc = valid_tok[None, :, None]
            g_kp = gkv.k_pages.at[blk_3d, phys_3d, h2_3d, offs_3d].set(
                jnp.where(m_gkv, all_gkq, gkv.k_pages[blk_3d, phys_3d, h2_3d, offs_3d])
            )
            g_vp = gkv.v_pages.at[blk_3d, phys_3d, h2_3d, offs_3d].set(
                jnp.where(m_gkv, all_gvq, gkv.v_pages[blk_3d, phys_3d, h2_3d, offs_3d])
            )
            g_ks = gkv.k_scales.at[blk_3d, phys_3d, h2_3d, zero_3d, offs_3d].set(
                jnp.where(m_gsc, all_gksc, gkv.k_scales[blk_3d, phys_3d, h2_3d, zero_3d, offs_3d])
            )
            g_vs = gkv.v_scales.at[blk_3d, phys_3d, h2_3d, zero_3d, offs_3d].set(
                jnp.where(m_gsc, all_gvsc, gkv.v_scales[blk_3d, phys_3d, h2_3d, zero_3d, offs_3d])
            )

            swa_kq_40 = all_swa_kq.reshape(n_swa_layers, bsz, h_kv, q_len, head_dim)
            swa_vq_40 = all_swa_vq.reshape(n_swa_layers, bsz, h_kv, q_len, head_dim)
            swa_ks_40 = all_swa_ks.reshape(n_swa_layers, bsz, h_kv, q_len)
            swa_vs_40 = all_swa_vs.reshape(n_swa_layers, bsz, h_kv, q_len)
            l_swa = jnp.arange(n_swa_layers, dtype=jnp.int32)[:, None, None, None]
            s_swa = slot_ids[None, :, None, None]
            h_swa = h2_idx[None, None, :, None]
            r_swa = ring_idx[None, :, None, :]
            m_skv = valid_batch[None, :, None, None, None]
            m_ssc = valid_batch[None, :, None, None]
            swa_kr = slots.swa_k_ring.at[l_swa, s_swa, h_swa, r_swa].set(
                jnp.where(m_skv, swa_kq_40, slots.swa_k_ring[l_swa, s_swa, h_swa, r_swa])
            )
            swa_vr = slots.swa_v_ring.at[l_swa, s_swa, h_swa, r_swa].set(
                jnp.where(m_skv, swa_vq_40, slots.swa_v_ring[l_swa, s_swa, h_swa, r_swa])
            )
            swa_ks = slots.swa_k_sc.at[l_swa, s_swa, h_swa, r_swa].set(
                jnp.where(m_ssc, swa_ks_40, slots.swa_k_sc[l_swa, s_swa, h_swa, r_swa])
            )
            swa_vs = slots.swa_v_sc.at[l_swa, s_swa, h_swa, r_swa].set(
                jnp.where(m_ssc, swa_vs_40, slots.swa_v_sc[l_swa, s_swa, h_swa, r_swa])
            )
            s_2d = slot_ids[:, None]
            swa_rp = slots.swa_ring_pos.at[s_2d, ring_idx].set(
                jnp.where(valid_batch[:, None], q_positions, slots.swa_ring_pos[s_2d, ring_idx])
            )

            ck_h = jnp.concatenate([all_swa_ck, all_g_ck[:, None, ...]], axis=1).reshape(
                num_layers, bsz, 3, kv_chans
            )
            cv_h = jnp.concatenate([all_swa_cv, all_g_cv[:, None, ...]], axis=1).reshape(
                num_layers, bsz, 3, kv_chans
            )
            cap_h = jnp.concatenate([all_swa_cap, all_g_cap[:, None, ...]], axis=1).reshape(
                num_layers, bsz, 3, hidden_size
            )
            cfp_h = jnp.concatenate([all_swa_cfp, all_g_cfp[:, None, ...]], axis=1).reshape(
                num_layers, bsz, 3, hidden_size
            )
            m_c = valid_batch[None, :, None, None]
            ck = slots.conv_k.at[:, slot_ids].set(jnp.where(m_c, ck_h, slots.conv_k[:, slot_ids]))
            cv = slots.conv_v.at[:, slot_ids].set(jnp.where(m_c, cv_h, slots.conv_v[:, slot_ids]))
            cap = slots.conv_attn_post.at[:, slot_ids].set(
                jnp.where(m_c, cap_h, slots.conv_attn_post[:, slot_ids])
            )
            cfp = slots.conv_ffn_post.at[:, slot_ids].set(
                jnp.where(m_c, cfp_h, slots.conv_ffn_post[:, slot_ids])
            )
            return (
                GlobalKVPoolV3(g_kp, g_vp, g_ks, g_vs),
                SessionSlotStatesV3(swa_kr, swa_vr, swa_ks, swa_vs, swa_rp, ck, cv, cap, cfp),
                pos_sum,
            )

        # ---- Optimized: per-block carry updates with 0-byte `blk_delta = ()` ----
        @jax.jit
        def _run_pipelined(gkv: GlobalKVPoolV3, slots: SessionSlotStatesV3):
            def _pipe_blk(carry, blk_idx):
                gkv_c, slots_c, pos_acc = carry
                # Read directly from `slots_c.swa_ring_pos[slot_ids]` inside the scan to prove
                # blocks 0..7 all observe the untouched pre-step `swa_ring_pos`!
                pos_acc = pos_acc + jnp.sum(slots_c.swa_ring_pos[slot_ids])
                gkv_c, slots_c, blk_delta = apply_block_local_state_updates_v3(
                    gkv_c,
                    slots_c,
                    blk_idx,
                    swa_kq=swa_kq_all[blk_idx],
                    swa_vq=swa_vq_all[blk_idx],
                    swa_ks=swa_ks_all[blk_idx],
                    swa_vs=swa_vs_all[blk_idx],
                    gkq=gkq_all[blk_idx],
                    gvq=gvq_all[blk_idx],
                    gksc=gksc_all[blk_idx],
                    gvsc=gvsc_all[blk_idx],
                    swa_ck=swa_ck_all[blk_idx],
                    swa_cv=swa_cv_all[blk_idx],
                    swa_cap=swa_cap_all[blk_idx],
                    swa_cfp=swa_cfp_all[blk_idx],
                    g_ck=g_ck_all[blk_idx],
                    g_cv=g_cv_all[blk_idx],
                    g_cap=g_cap_all[blk_idx],
                    g_cfp=g_cfp_all[blk_idx],
                    slot_ids=slot_ids,
                    q_positions=q_positions,
                    write_phys_pages=write_phys,
                    write_page_offs=write_offs,
                    valid_batch=valid_batch,
                    in_block_update=True,
                    num_blocks=num_blocks,
                    ring_size=ring_size,
                )
                return (gkv_c, slots_c, pos_acc), blk_delta

            (gkv_out, slots_out, pos_sum), empty_deltas = jax.lax.scan(
                _pipe_blk,
                (gkv, slots, jnp.int32(0)),
                jnp.arange(num_blocks, dtype=jnp.int32),
                unroll=outer_unroll,
            )
            return gkv_out, slots_out, pos_sum, empty_deltas

        ref_gkv, ref_slots, ref_pos_sum = _run_reference(gkv0, slots0)
        opt_gkv, opt_slots, opt_pos_sum, empty_deltas = _run_pipelined(gkv0, slots0)

        assert empty_deltas == ()
        assert len(jax.tree.leaves(empty_deltas)) == 0
        assert isinstance(opt_gkv, GlobalKVPoolV3)
        assert isinstance(opt_slots, SessionSlotStatesV3)
        assert int(opt_pos_sum) == int(ref_pos_sum)

        for a_leaf, e_leaf in zip(jax.tree.leaves(opt_gkv), jax.tree.leaves(ref_gkv), strict=True):
            _assert_arrays_bit_identical(a_leaf, e_leaf)
        for a_leaf, e_leaf in zip(jax.tree.leaves(opt_slots), jax.tree.leaves(ref_slots), strict=True):
            _assert_arrays_bit_identical(a_leaf, e_leaf)

        # Explicitly verify invalid batch slots (3 and 5) and untouched slot (0) did NOT change!
        for untouched_sid in (0, 3, 5):
            _assert_arrays_bit_identical(
                opt_slots.swa_k_ring[:, untouched_sid], slots0.swa_k_ring[:, untouched_sid]
            )
            _assert_arrays_bit_identical(
                opt_slots.conv_attn_post[:, untouched_sid], slots0.conv_attn_post[:, untouched_sid]
            )
            _assert_arrays_bit_identical(
                opt_slots.swa_ring_pos[untouched_sid], slots0.swa_ring_pos[untouched_sid]
            )

    def test_duplicate_zero_padded_indices_and_q_gt_ring_size_wrap(self) -> None:
        """Padded rows with dummy `slot_id=0, phys=0` must not clobber slot 0; `Q > ring_size` keeps newest."""
        rng = np.random.default_rng(777)
        num_blocks = 2
        ring_size = 8
        q_len = 16  # Q = 2 * ring_size (mirrors Q=2048 > ring_size=1024!)
        bsz = 2     # row 0 valid at slot 0, row 1 INVALID padded with dummy slot 0!
        h_kv, head_dim, hidden = 2, 8, 16
        kv_chans = h_kv * head_dim

        gkv0, slots0 = _make_chip_local_states(
            rng,
            num_blocks=num_blocks,
            max_slots=3,
            num_pages=4,
            page_size=32,
            ring_size=ring_size,
            h_kv=h_kv,
            head_dim=head_dim,
            hidden_size=hidden,
        )
        swa_kq = jnp.asarray(
            rng.integers(-50, 50, size=(5, bsz, h_kv, q_len, head_dim), dtype=np.int8)
        )
        swa_vq = jnp.asarray(
            rng.integers(-50, 50, size=(5, bsz, h_kv, q_len, head_dim), dtype=np.int8)
        )
        swa_ks = jnp.ones((5, bsz, h_kv, q_len), dtype=jnp.bfloat16)
        swa_vs = jnp.ones((5, bsz, h_kv, q_len), dtype=jnp.bfloat16)
        gkq = jnp.asarray(rng.integers(-50, 50, size=(bsz * q_len, h_kv, head_dim), dtype=np.int8))
        gvq = jnp.asarray(rng.integers(-50, 50, size=(bsz * q_len, h_kv, head_dim), dtype=np.int8))
        gksc = jnp.ones((bsz * q_len, h_kv), dtype=jnp.bfloat16)
        gvsc = jnp.ones((bsz * q_len, h_kv), dtype=jnp.bfloat16)

        swa_c_kv = jnp.ones((5, bsz, 3 + q_len, kv_chans), dtype=jnp.bfloat16) * jnp.bfloat16(3.5)
        swa_c_h = jnp.ones((5, bsz, 3 + q_len, hidden), dtype=jnp.bfloat16) * jnp.bfloat16(4.5)
        g_c_kv = jnp.ones((bsz, 3 + q_len, kv_chans), dtype=jnp.bfloat16) * jnp.bfloat16(5.5)
        g_c_h = jnp.ones((bsz, 3 + q_len, hidden), dtype=jnp.bfloat16) * jnp.bfloat16(6.5)

        slot_ids = jnp.asarray([0, 0], dtype=jnp.int32)
        valid_batch = jnp.asarray([True, False], dtype=jnp.bool_)
        q_positions = jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (bsz, q_len))
        write_phys = jnp.zeros((bsz, q_len), dtype=jnp.int32)
        write_offs = q_positions

        gkv1, slots1, delta = apply_block_local_state_updates_v3(
            gkv0,
            slots0,
            jnp.int32(num_blocks - 1),
            swa_kq=swa_kq,
            swa_vq=swa_vq,
            swa_ks=swa_ks,
            swa_vs=swa_vs,
            gkq=gkq,
            gvq=gvq,
            gksc=gksc,
            gvsc=gvsc,
            swa_ck=swa_c_kv,
            swa_cv=swa_c_kv,
            swa_cap=swa_c_h,
            swa_cfp=swa_c_h,
            g_ck=g_c_kv,
            g_cv=g_c_kv,
            g_cap=g_c_h,
            g_cfp=g_c_h,
            slot_ids=slot_ids,
            q_positions=q_positions,
            write_phys_pages=write_phys,
            write_page_offs=write_offs,
            valid_batch=valid_batch,
            in_block_update=True,
            num_blocks=num_blocks,
            ring_size=ring_size,
        )
        assert delta == ()
        # Ring positions for slot 0 must hold the trailing 8 positions [8..15], NOT [0..7]!
        expected_rp = np.arange(8, 16, dtype=np.int32)
        np.testing.assert_array_equal(np.asarray(slots1.swa_ring_pos[0]), expected_rp)
        # Ring KV at slot 0 must match trailing tokens [8..15] of row 0 (not clobbered by row 1!)
        _assert_arrays_bit_identical(slots1.swa_k_ring[5:10, 0], swa_kq[:, 0, :, 8:16, :])
        _assert_arrays_bit_identical(
            gkv1.k_pages[1, 0, :, :q_len, :],
            jnp.swapaxes(gkq[:q_len], 0, 1),
        )

    def test_verify8_compact_conv_selector_all_9_accept_slices(self) -> None:
        """Test all 9 `n_accepts` values `[0..8]` simultaneously with mixed `valid_batch` masking."""
        rng = np.random.default_rng(2026)
        num_blocks = 8
        num_layers = 48
        q_len = 8
        bsz = 11  # covers n_accepts = 0..8 (9 active rows) + 2 invalid padded rows
        max_slots = 14
        chans = 64

        conv_slots = jnp.asarray(
            rng.standard_normal((num_layers, max_slots, 3, chans), dtype=np.float32)
        ).astype(jnp.bfloat16)
        slot_ids = jnp.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 10], dtype=jnp.int32)
        valid_batch = jnp.asarray(
            [True, True, True, True, True, True, True, True, True, False, False],
            dtype=jnp.bool_,
        )
        n_accepts = jnp.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 3, 7], dtype=jnp.int32)

        # Build exact `_short_conv_1d` windows `concat([past, x_in], axis=-2)` across 8 blocks
        swa_x_in = jnp.asarray(
            rng.standard_normal((num_blocks, 5, bsz, q_len, chans), dtype=np.float32)
        ).astype(jnp.bfloat16)
        glob_x_in = jnp.asarray(
            rng.standard_normal((num_blocks, bsz, q_len, chans), dtype=np.float32)
        ).astype(jnp.bfloat16)

        past_by_blk = conv_slots[:, slot_ids, :, :].reshape(num_blocks, 6, bsz, 3, chans)
        swa_full_win = jnp.concatenate([past_by_blk[:, :5], swa_x_in], axis=3)   # (8, 5, B, 11, C)
        glob_full_win = jnp.concatenate([past_by_blk[:, 5], glob_x_in], axis=2)  # (8, B, 11, C)

        # Reference `live_tpu_v3_runner.py` lines 788-791 + 2061-2068 (using distinct slots on active rows)
        full_48 = jnp.concatenate([swa_full_win, glob_full_win[:, None, ...]], axis=1).reshape(
            num_layers, bsz, 3 + q_len, chans
        )
        offsets = n_accepts[:9, None] + jnp.arange(3, dtype=jnp.int32)[None, :]
        b_active = jnp.arange(9, dtype=jnp.int32)[:, None]
        picked_ref = full_48[:, b_active, offsets, :]
        ref_slots = conv_slots.at[:, slot_ids[:9], :, :].set(picked_ref)

        # 1) Compact ring packed from new-only Q tokens (`extract_verify_conv_new_tokens_v3`)
        ring_from_new = pack_compact_verify_conv_ring_v3(
            extract_verify_conv_new_tokens_v3(swa_full_win),
            extract_verify_conv_new_tokens_v3(glob_full_win),
            q_len=q_len,
        )
        assert ring_from_new.swa_new.shape == (num_blocks, 5, bsz, q_len, chans)
        assert ring_from_new.glob_new.shape == (num_blocks, bsz, q_len, chans)
        got_from_new = jax.jit(select_accepted_conv_window_v3)(
            conv_slots, ring_from_new, slot_ids, n_accepts, valid_batch
        )
        _assert_arrays_bit_identical(got_from_new, ref_slots)

        # 2) Compact ring auto-stripping 3-token past from `(3 + Q)` window when `q_len=8` is passed
        ring_auto = pack_compact_verify_conv_ring_v3(swa_full_win, glob_full_win, q_len=q_len)
        got_auto = select_accepted_conv_window_v3(
            conv_slots, ring_auto, slot_ids, n_accepts, valid_batch
        )
        _assert_arrays_bit_identical(got_auto, ref_slots)

    def test_verify8_in_block_update_false_end_to_end_scan(self) -> None:
        """`in_block_update=False` updates Global KV in-block & emits stripped Q-token conv deltas."""
        rng = np.random.default_rng(31415)
        num_blocks = 8
        q_len = 8
        bsz = 3
        h_kv, head_dim, hidden = 2, 8, 16
        kv_chans = h_kv * head_dim

        gkv0, slots0 = _make_chip_local_states(
            rng,
            num_blocks=num_blocks,
            max_slots=5,
            num_pages=4,
            page_size=32,
            ring_size=16,
            h_kv=h_kv,
            head_dim=head_dim,
            hidden_size=hidden,
        )
        slot_ids = jnp.asarray([0, 2, 4], dtype=jnp.int32)
        valid_batch = jnp.asarray([True, True, False], dtype=jnp.bool_)
        n_accepts = jnp.asarray([1, 8, 4], dtype=jnp.int32)
        q_positions = jnp.broadcast_to(jnp.arange(q_len, dtype=jnp.int32)[None, :], (bsz, q_len))
        write_phys = jnp.asarray([[0], [1], [2]], dtype=jnp.int32) * jnp.ones((1, q_len), dtype=jnp.int32)
        write_offs = q_positions

        swa_x_kv = jnp.asarray(
            rng.standard_normal((num_blocks, 5, bsz, q_len, kv_chans), dtype=np.float32)
        ).astype(jnp.bfloat16)
        glob_x_kv = jnp.asarray(
            rng.standard_normal((num_blocks, bsz, q_len, kv_chans), dtype=np.float32)
        ).astype(jnp.bfloat16)
        swa_x_h = jnp.asarray(
            rng.standard_normal((num_blocks, 5, bsz, q_len, hidden), dtype=np.float32)
        ).astype(jnp.bfloat16)
        glob_x_h = jnp.asarray(
            rng.standard_normal((num_blocks, bsz, q_len, hidden), dtype=np.float32)
        ).astype(jnp.bfloat16)

        past_kv = slots0.conv_k[:, slot_ids, :, :].reshape(num_blocks, 6, bsz, 3, kv_chans)
        past_h = slots0.conv_attn_post[:, slot_ids, :, :].reshape(num_blocks, 6, bsz, 3, hidden)
        swa_win_kv = jnp.concatenate([past_kv[:, :5], swa_x_kv], axis=3)
        glob_win_kv = jnp.concatenate([past_kv[:, 5], glob_x_kv], axis=2)
        swa_win_h = jnp.concatenate([past_h[:, :5], swa_x_h], axis=3)
        glob_win_h = jnp.concatenate([past_h[:, 5], glob_x_h], axis=2)

        swa_kq = jnp.ones((num_blocks, 5, bsz, h_kv, q_len, head_dim), dtype=jnp.int8)
        swa_ks = jnp.ones((num_blocks, 5, bsz, h_kv, q_len), dtype=jnp.bfloat16)
        gkq = jnp.ones((num_blocks, bsz * q_len, h_kv, head_dim), dtype=jnp.int8) * jnp.int8(9)
        gksc = jnp.ones((num_blocks, bsz * q_len, h_kv), dtype=jnp.bfloat16)

        @jax.jit
        def _verify_scan(gkv_in: GlobalKVPoolV3, slots_in: SessionSlotStatesV3):
            def _blk(carry, blk_idx):
                gkv_c, slots_c = carry
                gkv_c, slots_c, delta = apply_block_local_state_updates_v3(
                    gkv_c,
                    slots_c,
                    blk_idx,
                    swa_kq=swa_kq[blk_idx],
                    swa_vq=swa_kq[blk_idx],
                    swa_ks=swa_ks[blk_idx],
                    swa_vs=swa_ks[blk_idx],
                    gkq=gkq[blk_idx],
                    gvq=gkq[blk_idx],
                    gksc=gksc[blk_idx],
                    gvsc=gksc[blk_idx],
                    swa_ck=swa_win_kv[blk_idx],
                    swa_cv=swa_win_kv[blk_idx],
                    swa_cap=swa_win_h[blk_idx],
                    swa_cfp=swa_win_h[blk_idx],
                    g_ck=glob_win_kv[blk_idx],
                    g_cv=glob_win_kv[blk_idx],
                    g_cap=glob_win_h[blk_idx],
                    g_cfp=glob_win_h[blk_idx],
                    slot_ids=slot_ids,
                    q_positions=q_positions,
                    write_phys_pages=write_phys,
                    write_page_offs=write_offs,
                    valid_batch=valid_batch,
                    in_block_update=False,
                    num_blocks=num_blocks,
                    ring_size=16,
                )
                return (gkv_c, slots_c), delta

            (gkv_out, slots_mid), deltas = jax.lax.scan(
                _blk, (gkv_in, slots_in), jnp.arange(num_blocks, dtype=jnp.int32), unroll=2
            )
            _, glob_kv_d, swa_conv_d, glob_conv_d = deltas
            assert glob_kv_d is None
            ring_ck = pack_compact_verify_conv_ring_v3(swa_conv_d[0], glob_conv_d[0], q_len=q_len)
            new_ck = select_accepted_conv_window_v3(
                slots_mid.conv_k, ring_ck, slot_ids, n_accepts, valid_batch
            )
            return gkv_out, slots_mid, new_ck, swa_conv_d[0]

        gkv_out, slots_mid, new_ck, stripped_swa_ck = _verify_scan(gkv0, slots0)
        # Stripped SWA conv delta has shape (8, 5, B, 8, C) instead of (8, 5, B, 11, C)!
        assert stripped_swa_ck.shape == (num_blocks, 5, bsz, q_len, kv_chans)
        # `slots_mid` remained untouched during scan, while Global KV updated in-block for valid rows
        _assert_arrays_bit_identical(slots_mid.conv_k, slots0.conv_k)
        assert np.all(np.asarray(gkv_out.k_pages[:, 0, :, :q_len, :]) == 9)
        _assert_arrays_bit_identical(gkv_out.k_pages[:, 2], gkv0.k_pages[:, 2])

        ref_ck = select_accepted_conv_window_v3(
            slots0.conv_k,
            jnp.concatenate([swa_win_kv, glob_win_kv[:, None, ...]], axis=1).reshape(48, bsz, 11, kv_chans),
            slot_ids,
            n_accepts,
            valid_batch,
            has_past_prefix=True,
        )
        _assert_arrays_bit_identical(new_ck, ref_ck)

    def test_scan_delta_memory_report_numbers(self) -> None:
        rep_prefill_b1 = estimate_scan_delta_bytes_v3(batch_size=1, q_len=2048, in_block_update=True)
        assert rep_prefill_b1.optimized_scan_delta_bytes_per_chip == 0
        assert rep_prefill_b1.optimized_peak_bytes_cluster == 0
        assert rep_prefill_b1.legacy_scan_delta_bytes_per_chip > 50_000_000
        assert rep_prefill_b1.saved_peak_bytes_cluster > 200_000_000

        rep_prefill_b3 = estimate_scan_delta_bytes_v3(batch_size=3, q_len=2048, in_block_update=True)
        assert rep_prefill_b3.legacy_scan_delta_bytes_per_chip > 160_000_000
        assert rep_prefill_b3.optimized_scan_delta_bytes_per_chip == 0

        rep_verify8 = estimate_scan_delta_bytes_v3(batch_size=24, q_len=8, in_block_update=False)
        # Legacy post-scan concat alone at B=24, Q=8 (win_len=11) is 246.55 MB/chip!
        assert rep_verify8.legacy_post_scan_concat_bytes_per_chip == 246_546_432
        assert rep_verify8.saved_peak_bytes_per_chip > 246_000_000


# ---------------------------------------------------------------------------
# 3. Non-Blocking Async D2H Boundary Snapshotter & Race-Freedom Tests
# ---------------------------------------------------------------------------
class _FourFieldDSparkKV(NamedTuple):
    k_ctx: jax.Array
    v_ctx: jax.Array
    ctx_pos: jax.Array
    last_f_rnn: jax.Array


def _make_sharded_engine_slot_buffers(
    rng: np.random.Generator,
    mesh: Mesh,
    *,
    max_slots: int = 4,
    n_swa: int = 40,
    n_layers: int = 48,
    ring_size: int = 16,
    head_dim: int = 16,
    hidden_size: int = 32,
) -> tuple[SessionSlotStatesV3, DSparkSlotKVStateV3]:
    num_chips = len(mesh.devices)
    sh = NamedSharding(mesh, P("tp"))
    h_kv = 2
    kv_chans = h_kv * head_dim

    slots = SessionSlotStatesV3(
        swa_k_ring=jax.device_put(
            jnp.asarray(
                rng.integers(-120, 120, size=(num_chips, n_swa, max_slots, h_kv, ring_size, head_dim), dtype=np.int8)
            ),
            sh,
        ),
        swa_v_ring=jax.device_put(
            jnp.asarray(
                rng.integers(-120, 120, size=(num_chips, n_swa, max_slots, h_kv, ring_size, head_dim), dtype=np.int8)
            ),
            sh,
        ),
        swa_k_sc=jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_chips, n_swa, max_slots, h_kv, ring_size), dtype=np.float32)
            ).astype(jnp.bfloat16),
            sh,
        ),
        swa_v_sc=jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_chips, n_swa, max_slots, h_kv, ring_size), dtype=np.float32)
            ).astype(jnp.bfloat16),
            sh,
        ),
        swa_ring_pos=jax.device_put(
            jnp.asarray(rng.integers(0, 1024, size=(num_chips, max_slots, ring_size), dtype=np.int32)),
            sh,
        ),
        conv_k=jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_chips, n_layers, max_slots, 3, kv_chans), dtype=np.float32)
            ).astype(jnp.bfloat16),
            sh,
        ),
        conv_v=jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_chips, n_layers, max_slots, 3, kv_chans), dtype=np.float32)
            ).astype(jnp.bfloat16),
            sh,
        ),
        conv_attn_post=jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_chips, n_layers, max_slots, 3, hidden_size), dtype=np.float32)
            ).astype(jnp.bfloat16),
            sh,
        ),
        conv_ffn_post=jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_chips, n_layers, max_slots, 3, hidden_size), dtype=np.float32)
            ).astype(jnp.bfloat16),
            sh,
        ),
    )

    dkv = DSparkSlotKVStateV3(
        k_ctx_swa=jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_chips, 4, max_slots, h_kv, ring_size, head_dim), dtype=np.float32)
            ).astype(jnp.bfloat16),
            sh,
        ),
        v_ctx_swa=jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_chips, 4, max_slots, h_kv, ring_size, head_dim), dtype=np.float32)
            ).astype(jnp.bfloat16),
            sh,
        ),
        ctx_pos_swa=jax.device_put(
            jnp.asarray(rng.integers(0, 1024, size=(num_chips, max_slots, ring_size), dtype=np.int32)),
            sh,
        ),
        k_pages_glob=jax.device_put(
            jnp.asarray(rng.integers(-127, 127, size=(num_chips, 1, 4, h_kv, ring_size, head_dim), dtype=np.int8)),
            sh,
        ),
        v_pages_glob=jax.device_put(
            jnp.asarray(rng.integers(-127, 127, size=(num_chips, 1, 4, h_kv, ring_size, head_dim), dtype=np.int8)),
            sh,
        ),
        k_scales_glob=jax.device_put(
            jnp.ones((num_chips, 1, 4, h_kv, 8, ring_size), dtype=jnp.bfloat16),
            sh,
        ),
        v_scales_glob=jax.device_put(
            jnp.ones((num_chips, 1, 4, h_kv, 8, ring_size), dtype=jnp.bfloat16),
            sh,
        ),
        last_f_rnn=jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_chips, max_slots, hidden_size), dtype=np.float32)
            ).astype(jnp.bfloat16),
            sh,
        ),
    )
    return slots, dkv


def _reference_sync_snapshot(
    slots: SessionSlotStatesV3,
    dkv: DSparkSlotKVStateV3 | None,
    slot_id: int,
    boundary_tokens: int,
) -> BoundarySnapshot:
    swa = (
        slots.swa_k_ring[:, :, slot_id],
        slots.swa_v_ring[:, :, slot_id],
        slots.swa_k_sc[:, :, slot_id],
        slots.swa_v_sc[:, :, slot_id],
        slots.swa_ring_pos[:, slot_id],
    )
    conv = (
        slots.conv_k[:, :, slot_id],
        slots.conv_v[:, :, slot_id],
        slots.conv_attn_post[:, :, slot_id],
        slots.conv_ffn_post[:, :, slot_id],
    )
    dkv_s = (
        None
        if dkv is None
        else (
            dkv.k_ctx_swa[:, :, slot_id],
            dkv.v_ctx_swa[:, :, slot_id],
            dkv.ctx_pos_swa[:, slot_id],
            dkv.last_f_rnn[:, slot_id],
        )
    )
    return BoundarySnapshot.from_host_copy(
        boundary_tokens=boundary_tokens,
        swa_state=swa,
        conv_state=conv,
        dspark_state=dkv_s,
    )


@jax.jit(donate_argnums=(0,))
def _poison_slots_in_place(slots: SessionSlotStatesV3, slot_id: jax.Array) -> SessionSlotStatesV3:
    return SessionSlotStatesV3(
        swa_k_ring=slots.swa_k_ring.at[:, :, slot_id].set(jnp.int8(-127)),
        swa_v_ring=slots.swa_v_ring.at[:, :, slot_id].set(jnp.int8(127)),
        swa_k_sc=slots.swa_k_sc.at[:, :, slot_id].set(jnp.bfloat16(-999.0)),
        swa_v_sc=slots.swa_v_sc.at[:, :, slot_id].set(jnp.bfloat16(999.0)),
        swa_ring_pos=slots.swa_ring_pos.at[:, slot_id].set(jnp.int32(-77777)),
        conv_k=slots.conv_k.at[:, :, slot_id].set(jnp.bfloat16(-555.0)),
        conv_v=slots.conv_v.at[:, :, slot_id].set(jnp.bfloat16(555.0)),
        conv_attn_post=slots.conv_attn_post.at[:, :, slot_id].set(jnp.bfloat16(-333.0)),
        conv_ffn_post=slots.conv_ffn_post.at[:, :, slot_id].set(jnp.bfloat16(333.0)),
    )


@jax.jit(donate_argnums=(0,))
def _poison_dkv_in_place(dkv: DSparkSlotKVStateV3, slot_id: jax.Array) -> DSparkSlotKVStateV3:
    return dkv._replace(
        k_ctx_swa=dkv.k_ctx_swa.at[:, :, slot_id].set(jnp.bfloat16(-888.0)),
        v_ctx_swa=dkv.v_ctx_swa.at[:, :, slot_id].set(jnp.bfloat16(888.0)),
        ctx_pos_swa=dkv.ctx_pos_swa.at[:, slot_id].set(jnp.int32(-99999)),
        last_f_rnn=dkv.last_f_rnn.at[:, slot_id].set(jnp.bfloat16(-222.0)),
    )


class TestAsyncBoundarySnapshotter:
    def test_close_reports_transfer_error_after_stopping_worker(self) -> None:
        workers = []

        def fail_transfer():
            workers.append(threading.current_thread())
            raise OSError("transfer failed")

        snapshotter = AsyncBoundarySnapshotter(
            extract_fn=lambda *_: ((), (), None),
            before_device_get_hook=fail_transfer,
        )
        try:
            pending = snapshotter.submit_boundary_snapshot(b"page", None, None, 0, 1024)
            with pytest.raises(OSError, match="transfer failed"):
                snapshotter.close()
            assert pending.done()
            assert not workers[0].is_alive()
        finally:
            snapshotter.close(wait=False)

    @pytest.mark.parametrize("timeout_s", [None, 0.0])
    @pytest.mark.parametrize("failure", ["closed", "extraction"])
    def test_rejected_snapshot_never_pins_a_page(self, failure, timeout_s) -> None:
        def fail_extract(*_):
            raise ValueError("extraction failed")

        cache = V3PagePrefixCache(page_size=1024)
        with AsyncBoundarySnapshotter(cache, extract_fn=fail_extract) as snapshotter:
            if failure == "closed":
                snapshotter.close()
            with pytest.raises(RuntimeError if failure == "closed" else ValueError, match=failure):
                snapshotter.submit_boundary_snapshot(
                    b"page", None, None, 0, 1024, phys_page=7, timeout_s=timeout_s,
                )
            assert cache.get_entry(b"page") is None

    @pytest.mark.parametrize("use_shard_map_mesh", [False, True])
    def test_immediate_donated_mutation_before_worker_d2h_preserves_exact_snapshot(
        self, use_shard_map_mesh: bool
    ) -> None:
        """Deterministically pause worker before `device_get`, mutate `slots` & `dkv`, then `flush`."""
        rng = np.random.default_rng(12345)
        devices = np.array(jax.devices())
        mesh = Mesh(devices, ("tp",))
        slots, dkv = _make_sharded_engine_slot_buffers(rng, mesh)
        slot_id = 2
        page_size = 64
        page_tokens = list(range(100, 100 + page_size))
        page_hash = hash_page(None, page_tokens, page_size=page_size)

        expected_snap = _reference_sync_snapshot(slots, dkv, slot_id, boundary_tokens=page_size)
        cache = V3PagePrefixCache(page_size=page_size, max_snapshots=8)
        cache.insert_or_pin_page(None, page_hash, phys_page=7, snapshot=None)

        worker_parked = threading.Event()
        allow_d2h = threading.Event()

        def _gate_before_d2h() -> None:
            worker_parked.set()
            assert allow_d2h.wait(timeout=5.0), "Timed out waiting for test to release D2H gate"

        with AsyncBoundarySnapshotter(
            cache,
            mesh=(mesh if use_shard_map_mesh else None),
            before_device_get_hook=_gate_before_d2h,
        ) as snapshotter:
            pending = snapshotter.submit_boundary_snapshot(
                page_hash=page_hash,
                slots=slots,
                dkv=dkv,
                slot_id=slot_id,
                boundary_tokens=page_size,
            )
            assert not pending.done()
            assert worker_parked.wait(timeout=5.0), "Background worker did not reach D2H gate"

            # Mutate & donate BOTH `slots` and `dkv` in-place BEFORE worker runs `jax.device_get`!
            slots = _poison_slots_in_place(slots, jnp.int32(slot_id))
            dkv = _poison_dkv_in_place(dkv, jnp.int32(slot_id))
            jax.block_until_ready((slots, dkv))

            # Prove live slot 2 is now completely overwritten with poison values
            assert int(np.asarray(slots.swa_ring_pos[0, slot_id, 0])) == -77777
            assert int(np.asarray(dkv.ctx_pos_swa[0, slot_id, 0])) == -99999

            # Release background D2H worker and flush!
            allow_d2h.set()
            snapshotter.flush(timeout=5.0)
            assert pending.done()
            assert pending.stored_in_cache is True
            assert snapshotter.pending_count == 0

            entry = cache.get_entry(page_hash)
            assert entry is not None and entry.snapshot is not None
            _assert_snapshots_bit_identical(entry.snapshot, expected_snap)

    def test_concurrent_get_or_wait_snapshot_and_match_prefix_are_race_free(self) -> None:
        rng = np.random.default_rng(9876)
        mesh = Mesh(np.array(jax.devices()), ("tp",))
        slots, dkv = _make_sharded_engine_slot_buffers(rng, mesh)
        page_size = 32
        prompt_tokens = list(range(1, page_size + 5))  # 1 full page + 4 suffix tokens
        p0_hash = hash_page(None, prompt_tokens[:page_size], page_size=page_size)
        expected = _reference_sync_snapshot(slots, dkv, slot_id=1, boundary_tokens=page_size)

        cache = V3PagePrefixCache(page_size=page_size, max_snapshots=8)
        worker_parked = threading.Event()
        release_worker = threading.Event()

        def _gate() -> None:
            worker_parked.set()
            assert release_worker.wait(timeout=5.0)

        with AsyncBoundarySnapshotter(
            cache,
            extract_fn=build_extract_slot_boundary_tuple_fn(mesh),
            before_device_get_hook=_gate,
        ) as snapshotter:
            pending = snapshotter.submit_boundary_snapshot(
                page_hash=p0_hash,
                slots=slots,
                dkv=dkv,
                slot_id=1,
                boundary_tokens=page_size,
                parent_hash=None,
                phys_page=3,
            )
            assert pending.canonical_phys_page == 3
            assert pending.deduped is False
            assert worker_parked.wait(timeout=5.0)

            # Spawn concurrent callers of `get_or_wait_snapshot` and `match_prefix` while gated!
            results: list[BoundarySnapshot | None] = [None, None]
            matches: list[object] = [None]
            errors: list[BaseException] = []

            def _waiter(idx: int) -> None:
                try:
                    results[idx] = snapshotter.get_or_wait_snapshot(p0_hash, timeout=5.0)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            def _matcher() -> None:
                try:
                    matches[0] = snapshotter.match_prefix(prompt_tokens, timeout=5.0)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [
                threading.Thread(target=_waiter, args=(0,)),
                threading.Thread(target=_waiter, args=(1,)),
                threading.Thread(target=_matcher),
            ]
            for t in threads:
                t.start()

            release_worker.set()
            for t in threads:
                t.join(timeout=5.0)

            assert not errors
            assert results[0] is not None and results[1] is not None
            _assert_snapshots_bit_identical(results[0], expected)
            _assert_snapshots_bit_identical(results[1], expected)

            m = matches[0]
            assert m is not None
            assert m.matched_pages == 1
            assert m.matched_tokens == page_size
            assert m.snapshot is not None
            _assert_snapshots_bit_identical(m.snapshot, expected)

    def test_capture_slot_boundary_batched_handles_none_and_4field_dkv(self) -> None:
        rng = np.random.default_rng(555)
        mesh = Mesh(np.array(jax.devices()), ("tp",))
        slots, _ = _make_sharded_engine_slot_buffers(rng, mesh)

        snap_no_dkv = capture_slot_boundary_batched(slots, None, slot_id=0, boundary_tokens=1024)
        expected_no_dkv = _reference_sync_snapshot(slots, None, slot_id=0, boundary_tokens=1024)
        assert snap_no_dkv.dspark_state is None
        _assert_snapshots_bit_identical(snap_no_dkv, expected_no_dkv)

        c = len(mesh.devices)
        dkv4 = _FourFieldDSparkKV(
            k_ctx=jnp.ones((c, 5, 4, 2, 16, 16), dtype=jnp.bfloat16) * jnp.bfloat16(2.0),
            v_ctx=jnp.ones((c, 5, 4, 2, 16, 16), dtype=jnp.bfloat16) * jnp.bfloat16(-2.0),
            ctx_pos=jnp.full((c, 4, 16), 9, dtype=jnp.int32),
            last_f_rnn=jnp.ones((c, 4, 32), dtype=jnp.bfloat16) * jnp.bfloat16(0.5),
        )
        snap_4 = capture_slot_boundary_batched(slots, dkv4, slot_id=3, boundary_tokens=2048)
        assert snap_4.dspark_state is not None
        assert len(snap_4.dspark_state) == 4
        assert snap_4.dspark_state[0].shape == (c, 5, 2, 16, 16)
        assert snap_4.dspark_state[3].shape == (c, 32)
