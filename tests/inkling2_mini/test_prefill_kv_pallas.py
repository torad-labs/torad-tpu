"""TPU interpret-mode bit-exact parity tests for aliased Pallas prefill KV updaters."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from ml_dtypes import bfloat16

from torad_tpu.kernels.primitives.prefill import (
    scatter_global_kv_masked,
    scatter_swa_ring_masked,
)
from torad_tpu.models.inkling2_mini.prefill_kv_pallas import (
    prefill_update_global_kv_pages_pallas,
    prefill_update_swa_ring_pallas,
)

_INTERP = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")


@pytest.mark.parametrize(
    ("t_len", "start", "n_valid"),
    [
        (2048, 1000, 1500),
        (2048, 3000, 700),
        (2048, 100, 1025),
        (2048, 4096, 2048),
        (2048, 512, 0),
        (128, 127, 128),
        (32, 1010, 30),
    ],
)
def test_prefill_update_swa_and_global_kv_pallas_bit_exact(t_len: int, start: int, n_valid: int):
    rng = np.random.default_rng(1000 + t_len + start + n_valid)
    l_swa, l_glob, max_slots, num_pages = 4, 2, 4, 16
    slot = 2
    block_table = jnp.asarray([13, 2, 9, 5, 11, 0, 7, 14, 3, 8, 1, 6], dtype=jnp.int32)

    swa_kr = jnp.asarray(rng.integers(-120, 120, size=(l_swa, max_slots, 2, 1024, 128), dtype=np.int8))
    swa_vr = jnp.asarray(rng.integers(-120, 120, size=(l_swa, max_slots, 2, 1024, 128), dtype=np.int8))
    swa_ks = jnp.asarray((rng.uniform(0.05, 2.0, size=(l_swa, max_slots, 2, 1024))).astype(bfloat16))
    swa_vs = jnp.asarray((rng.uniform(0.05, 2.0, size=(l_swa, max_slots, 2, 1024))).astype(bfloat16))
    swa_rp = jnp.asarray(rng.integers(-1, 5000, size=(max_slots, 1024), dtype=np.int32))

    k_pages = jnp.asarray(rng.integers(-120, 120, size=(l_glob, num_pages, 2, 1024, 128), dtype=np.int8))
    v_pages = jnp.asarray(rng.integers(-120, 120, size=(l_glob, num_pages, 2, 1024, 128), dtype=np.int8))
    k_scales = jnp.asarray((rng.uniform(0.05, 2.0, size=(l_glob, num_pages, 2, 8, 128))).astype(bfloat16))
    v_scales = jnp.asarray((rng.uniform(0.05, 2.0, size=(l_glob, num_pages, 2, 8, 128))).astype(bfloat16))

    swa_k = jnp.asarray(rng.integers(-120, 120, size=(l_swa, t_len, 2, 128), dtype=np.int8))
    swa_v = jnp.asarray(rng.integers(-120, 120, size=(l_swa, t_len, 2, 128), dtype=np.int8))
    swa_ksc = jnp.asarray((rng.uniform(0.05, 2.0, size=(l_swa, t_len, 2))).astype(bfloat16))
    swa_vsc = jnp.asarray((rng.uniform(0.05, 2.0, size=(l_swa, t_len, 2))).astype(bfloat16))

    glob_k = jnp.asarray(rng.integers(-120, 120, size=(l_glob, t_len, 2, 128), dtype=np.int8))
    glob_v = jnp.asarray(rng.integers(-120, 120, size=(l_glob, t_len, 2, 128), dtype=np.int8))
    glob_ksc = jnp.asarray((rng.uniform(0.05, 2.0, size=(l_glob, t_len, 2))).astype(bfloat16))
    glob_vsc = jnp.asarray((rng.uniform(0.05, 2.0, size=(l_glob, t_len, 2))).astype(bfloat16))

    positions = jnp.int32(start) + jnp.arange(t_len, dtype=jnp.int32)
    valid_all = jnp.arange(t_len, dtype=jnp.int32) < jnp.int32(n_valid)
    log_pages = jnp.clip(positions // 1024, 0, block_table.shape[0] - 1)
    phys_pages = block_table[log_pages]
    page_offs = positions % 1024

    r_kr, r_vr, r_ks, r_vs, r_rp = scatter_swa_ring_masked(
        swa_kr, swa_vr, swa_ks, swa_vs, swa_rp,
        swa_k.transpose(0, 2, 1, 3)[:, None],
        swa_v.transpose(0, 2, 1, 3)[:, None],
        swa_ksc.transpose(0, 2, 1)[:, None],
        swa_vsc.transpose(0, 2, 1)[:, None],
        jnp.asarray([slot], dtype=jnp.int32),
        positions[None, :],
        valid_all[None, :],
        ring_size=1024,
    )
    r_kp, r_vp, r_ksc, r_vsc = scatter_global_kv_masked(
        k_pages, v_pages, k_scales, v_scales,
        glob_k, glob_v, glob_ksc, glob_vsc,
        phys_pages, page_offs, valid_all,
    )

    try:
        with pltpu.force_tpu_interpret_mode(_INTERP):
            g_kr, g_vr, g_ks, g_vs, g_rp = prefill_update_swa_ring_pallas(
                swa_kr, swa_vr, swa_ks, swa_vs, swa_rp,
                swa_k, swa_v, swa_ksc, swa_vsc,
                jnp.int32(slot), jnp.int32(start), jnp.int32(n_valid),
            )
            g_kp, g_vp, g_ksc, g_vsc = prefill_update_global_kv_pages_pallas(
                k_pages, v_pages, k_scales, v_scales,
                glob_k, glob_v, glob_ksc, glob_vsc,
                block_table, jnp.int32(start), jnp.int32(n_valid),
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    np.testing.assert_array_equal(np.asarray(g_kr), np.asarray(r_kr))
    np.testing.assert_array_equal(np.asarray(g_vr), np.asarray(r_vr))
    np.testing.assert_array_equal(np.asarray(g_ks, np.float32), np.asarray(r_ks, np.float32))
    np.testing.assert_array_equal(np.asarray(g_vs, np.float32), np.asarray(r_vs, np.float32))
    np.testing.assert_array_equal(np.asarray(g_rp), np.asarray(r_rp))
    np.testing.assert_array_equal(np.asarray(g_kp), np.asarray(r_kp))
    np.testing.assert_array_equal(np.asarray(g_vp), np.asarray(r_vp))
    np.testing.assert_array_equal(np.asarray(g_ksc, np.float32), np.asarray(r_ksc, np.float32))
    np.testing.assert_array_equal(np.asarray(g_vsc, np.float32), np.asarray(r_vsc, np.float32))
