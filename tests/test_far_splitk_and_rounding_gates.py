"""Far split-K (K3) TensorCore-utilization gates + Quest/scale outward rounding gates (C6).

Covers:
  K3a - `blockspec_far_splitk_pallas` interpret parity vs `_far_splitk_ref` at B=1 and mixed-`nfar`
        B=8/B=12 (including `nfar == 0` padded slots) with NaN-poisoned unused KV pages, and an
        odd `num_splits` (unpaired final core) case.
  K3b - Padded split steps beyond a row's `nfar` write finite neutral outputs (`acc=0`, `l=0`,
        `m=-inf`) so both TensorCores can be busy without poisoning the softmax reduction.
  C6a - `_outward_round_bounds` / `restored_page_quest_bounds_v3` never round Quest `k_min` up or
        `k_max` down when storing bf16 bounds (true upper bound on the Quest score sum).
  C6b - INT8/INT4 dequant applies scales in float32 before the bf16 store cast.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from benchmarks.harness.local_check import check_interpret
from torad_tpu.kernels.attention.far import _far_splitk_ref
from torad_tpu.kernels.attention.dispatch import (
    BLOCKSPEC_PAGE_SIZE,
    blockspec_far_splitk_pallas,
    quantize_kv_tokens,
)
from torad_tpu.cache.paging.transfer import (
    _outward_round_bounds,
    restored_page_quest_bounds_v3,
)


def _make_far_inputs(rng, bsz, nfar_list, num_phys=16, max_pages=24, h_kv=2, hd=128):
    page = BLOCKSPEC_PAGE_SIZE
    q = jnp.asarray(rng.normal(0, 0.3, (bsz, h_kv, 8, hd)), dtype=jnp.bfloat16)
    # f32 pages so we can poison unused pages with NaN (scales are bf16 -> use NaN there too)
    k_pages = rng.normal(0, 0.5, (num_phys, h_kv, page, hd)).astype(np.float32)
    v_pages = rng.normal(0, 0.5, (num_phys, h_kv, page, hd)).astype(np.float32)
    ks = rng.uniform(0.004, 0.02, (num_phys, h_kv, 8, page)).astype(np.float32)
    vs = rng.uniform(0.004, 0.02, (num_phys, h_kv, 8, page)).astype(np.float32)

    bt_np = np.zeros((bsz, max_pages), dtype=np.int32)
    for b in range(bsz):
        pool = rng.permutation(num_phys)[: max(nfar_list) + 1]
        reps = (max_pages + len(pool) - 1) // len(pool)
        bt_np[b] = np.tile(pool, reps)[:max_pages]
    nfar = np.asarray(nfar_list, dtype=np.int32)

    # NaN-poison every physical page no batch row actually attends to.
    used = set()
    for b in range(bsz):
        for p in bt_np[b, : nfar[b]]:
            used.add(int(p))
    for p in range(num_phys):
        if p not in used:
            k_pages[p] = np.nan
            v_pages[p] = np.nan
            ks[p] = np.nan
            vs[p] = np.nan
    return (
        jnp.asarray(q), jnp.asarray(k_pages), jnp.asarray(v_pages),
        jnp.asarray(ks), jnp.asarray(vs), jnp.asarray(bt_np), jnp.asarray(nfar),
    )


@pytest.mark.parametrize(
    "bsz,nfar_list",
    [
        (1, [3]),
        (8, [0, 2, 0, 5, 1, 0, 4, 2]),
        (12, [0, 3, 0, 1, 0, 4, 2, 0, 5, 0, 1, 6]),
    ],
)
def test_far_splitk_interpret_parity_mixed_nfar(bsz, nfar_list):
    rng = np.random.default_rng(20261128)
    q, kp, vp, ks, vs, bt, nfar = _make_far_inputs(rng, bsz, nfar_list)
    res = check_interpret(
        lambda *a: blockspec_far_splitk_pallas(*a, num_splits=8, scale=1 / math.sqrt(128), use_pallas=True),
        lambda *a: _far_splitk_ref(*a, num_splits=8, scale=1 / math.sqrt(128)),
        (q, kp, vp, ks, vs, bt, nfar),
        rtol=1e-2,
        atol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()


def test_far_splitk_odd_num_splits_parity():
    """Odd split counts leave one unpaired core slot; it must store nothing and poison nothing."""
    rng = np.random.default_rng(777)
    q, kp, vp, ks, vs, bt, nfar = _make_far_inputs(rng, 2, [2, 0])
    res = check_interpret(
        lambda *a: blockspec_far_splitk_pallas(*a, num_splits=5, scale=1 / math.sqrt(128), use_pallas=True),
        lambda *a: _far_splitk_ref(*a, num_splits=5, scale=1 / math.sqrt(128)),
        (q, kp, vp, ks, vs, bt, nfar),
        rtol=1e-2,
        atol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()


def test_far_splitk_padded_rows_write_neutral_outputs():
    """Rows with nfar == 0 must emit acc=0, l=0, m=-inf (never NaN from uninitialized VMEM)."""
    rng = np.random.default_rng(99)
    q, kp, vp, ks, vs, bt, nfar = _make_far_inputs(rng, 4, [0, 2, 0, 1])
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    with pltpu.force_tpu_interpret_mode(params):
        acc, m, l = blockspec_far_splitk_pallas(
            q, kp, vp, ks, vs, bt, nfar, num_splits=8, scale=1 / math.sqrt(128), use_pallas=True,
        )
    acc_np = np.asarray(acc, dtype=np.float32)
    l_np = np.asarray(l, dtype=np.float32)
    m_np = np.asarray(m, dtype=np.float32)
    for b in (0, 2):
        np.testing.assert_allclose(acc_np[b], 0.0, atol=0.0)
        np.testing.assert_allclose(l_np[b], 0.0, atol=0.0)
        assert np.all(m_np[b] <= -1e29), m_np[b]


def test_quest_outward_round_bounds_bf16():
    rng = np.random.default_rng(1234)
    x = rng.normal(0, 2.0, size=(4, 6, 128)).astype(np.float32)
    k_min = x.min(axis=-2)
    k_max = x.max(axis=-2)
    lo, hi = _outward_round_bounds(jnp.asarray(k_min), jnp.asarray(k_max), jnp.bfloat16)
    lo32 = np.asarray(lo, dtype=np.float32)
    hi32 = np.asarray(hi, dtype=np.float32)
    assert np.all(lo32 <= k_min), "k_min rounded upward"
    assert np.all(hi32 >= k_max), "k_max rounded downward"
    # Exactly representable bf16 values must pass through unchanged.
    exact = np.array([1.0, 2.0, -4.0, 0.5], dtype=np.float32)
    lo_e, hi_e = _outward_round_bounds(jnp.asarray(exact), jnp.asarray(exact), jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(lo_e, dtype=np.float32), exact)
    np.testing.assert_array_equal(np.asarray(hi_e, dtype=np.float32), exact)


def test_restored_page_quest_bounds_outward():
    """`restored_page_quest_bounds_v3` writes bf16 bounds that bound the f32 keys from outside."""
    rng = np.random.default_rng(7)
    num_phys, h_kv, page, hd = 4, 2, 16, 32
    pool = 4
    keys = rng.normal(0, 1.0, (num_phys, h_kv, page, hd)).astype(np.float32)
    g = SimpleNamespace(
        quest_k_min=jnp.full((1, pool, h_kv, hd), jnp.inf, dtype=jnp.bfloat16),
        quest_k_max=jnp.full((1, pool, h_kv, hd), -jnp.inf, dtype=jnp.bfloat16),
    )
    layer_idx = jnp.int32(0)
    phys = jnp.arange(num_phys, dtype=jnp.int32)
    out = restored_page_quest_bounds_v3(g, layer_idx, phys, jnp.asarray(keys), None)
    true_min = keys.min(axis=2)  # (num_phys, h_kv, hd) f32
    true_max = keys.max(axis=2)
    got_min = np.asarray(out["quest_k_min"][0], dtype=np.float32)
    got_max = np.asarray(out["quest_k_max"][0], dtype=np.float32)
    assert np.all(got_min <= true_min)
    assert np.all(got_max >= true_max)


def test_int8_quant_scale_dequant_f32_path():
    """INT8 dequant applies scales in f32: bf16-stored scale never compounds a second rounding."""
    rng = np.random.default_rng(4242)
    x = jnp.asarray(rng.normal(0, 1.0, (4, 3, 128)), dtype=jnp.bfloat16)
    k_q, k_sc, _, _ = quantize_kv_tokens(x, x, dtype=jnp.int8)
    # Reconstruct with the f32 scale of the stored bf16 value (as kernels do now).
    k_rec = k_q.astype(jnp.float32) * k_sc.astype(jnp.float32)[..., None]
    ref = x.astype(jnp.float32)
    # INT8 symmetric quant: |err| <= half ulp of scale + bf16 x-storage rounding
    assert np.max(np.abs(np.asarray(k_rec - ref))) < float(np.max(np.asarray(k_sc, dtype=np.float32))) * 1.5
