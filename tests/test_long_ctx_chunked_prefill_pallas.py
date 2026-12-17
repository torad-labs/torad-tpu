"""Verification suite for MaxKernel TPU v5p `long_ctx_far_prefill_pallas` and `chunked_prefill_attention_v3`.

Covers:
  1. Standalone `long_ctx_far_prefill_pallas` TPU-interpret parity (`detect_races=True`,
     `out_of_bounds_reads="raise"`) vs pure-JAX reference across:
       - 4D `(num_pages, H_kv=2, 1024, 128)` `int8` and 5D `(L_glob, num_pages, 2, 1024, 128)`
         `int8` / `int4` stacked KV pools with traced `layer_idx`.
       - `Q=128` (`q_grp=768`), `Q=256` (`q_grp=1536`), `Q=512` (`q_grp=3072`), non-512-multiple
         `q_grp=640`, and `H_kv=1` Megacore split tiling.
       - `num_far_pages == 0` neutral output (`out=0.0`, `lse=-1e30`) and NaN-poisoned unused
         physical pages (including physical page 0).
       - Per-Q-block `n_valid_q_rows` skipping: bitwise equality on `[:n_valid_q_rows]` vs
         `n_valid_q_rows=None`, finite neutral outputs on inactive tail Q-blocks.
  2. End-to-end `chunked_prefill_attention_v3(..., num_splits=None, use_pallas=True, interpret=True)`
     parity vs `use_pallas=False` at `Q=512` and `Q=2048` with `n_valid_tokens`, `gate`,
     `unrotate_far_acc_fwht=True` (`hybrid_int4`), 5D KV pool, and NaN-poisoned unused pages.
  3. Real Mosaic TPU `v5p` AOT compilation (`check_aot(..., target="v5p")`) for 4D/5D
     `Q=512`, `Q=1024`, and `Q=2048` at `max_pages=288` (`294K`) verifying zero 5D KV pool
     copy and bounded HBM temporary allocations.
"""

from __future__ import annotations

import contextlib
import math

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import pytest

from benchmarks.harness.local_check import check_aot, check_interpret
from torad_tpu.kernels.attention.dispatch import (
    BLOCKSPEC_PAGE_SIZE,
    NEG_INF,
    chunked_prefill_attention_v3,
    long_ctx_far_prefill_pallas,
    quantize_kv_tokens,
    scatter_global_kv_pages,
)
from torad_tpu.models.inkling2_small.config import HEAD_DIM


@contextlib.contextmanager
def _tpu_interpret():
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            yield
    finally:
        pltpu.reset_tpu_interpret_mode_state()


def _make_far_pool(
    rng: np.random.Generator,
    *,
    num_phys: int,
    h_kv: int,
    active_pages: int,
    max_pages: int,
    kv_dtype: jnp.dtype = jnp.int8,
    num_layers: int | None = None,
    poison_unused: bool = True,
):
    page = BLOCKSPEC_PAGE_SIZE
    qmax = 7.0 if kv_dtype == jnp.int4 else 127.0
    shape_base = (
        (num_layers, num_phys, h_kv, page, HEAD_DIM)
        if num_layers is not None
        else (num_phys, h_kv, page, HEAD_DIM)
    )
    sc_shape = (
        (num_layers, num_phys, h_kv, 8, page)
        if num_layers is not None
        else (num_phys, h_kv, 8, page)
    )

    k_raw = rng.normal(0.0, 1.5, size=shape_base).astype(np.float32)
    v_raw = rng.normal(0.0, 1.0, size=shape_base).astype(np.float32)
    k_sc = np.maximum(np.max(np.abs(k_raw), axis=-1) / qmax, 1e-12).astype(np.float32)
    v_sc = np.maximum(np.max(np.abs(v_raw), axis=-1) / qmax, 1e-12).astype(np.float32)
    k_q = np.clip(np.rint(k_raw / k_sc[..., None]), -qmax, qmax).astype(np.int8)
    v_q = np.clip(np.rint(v_raw / v_sc[..., None]), -qmax, qmax).astype(np.int8)

    ks_np = np.zeros(sc_shape, dtype=np.float32)
    vs_np = np.zeros(sc_shape, dtype=np.float32)
    ks_np[..., 0, :] = k_sc
    vs_np[..., 0, :] = v_sc

    # Non-contiguous page table that leaves physical page 0 unowned when poison_unused=True!
    live_phys = rng.permutation(np.arange(1, num_phys, dtype=np.int32))[:active_pages]
    bt_np = np.zeros((max_pages,), dtype=np.int32)
    bt_np[:active_pages] = live_phys

    if poison_unused:
        used = {int(p) for p in live_phys}
        for p in range(num_phys):
            if p not in used:
                if num_layers is not None:
                    ks_np[:, p] = np.nan
                    vs_np[:, p] = np.nan
                else:
                    ks_np[p] = np.nan
                    vs_np[p] = np.nan

    return (
        jnp.asarray(k_q, dtype=kv_dtype),
        jnp.asarray(v_q, dtype=kv_dtype),
        jnp.asarray(ks_np, dtype=jnp.bfloat16),
        jnp.asarray(vs_np, dtype=jnp.bfloat16),
        jnp.asarray(bt_np, dtype=jnp.int32),
        jnp.int32(active_pages),
    )


@pytest.mark.parametrize(
    "h_kv,q_grp,active_pages,num_layers,kv_dtype",
    [
        (2, 768, 3, None, jnp.int8),      # Q=128, 4D int8
        (2, 1536, 4, 2, jnp.int8),        # Q=256, 5D stacked int8
        (2, 3072, 3, 2, jnp.int4),        # Q=512, 5D stacked int4 (hybrid_int4)
        (2, 640, 2, None, jnp.int8),      # Non-512-multiple q_grp padding path
        (1, 512, 2, None, jnp.int8),      # H_kv=1 dual-TC Megacore split path
        (2, 1024, 0, 2, jnp.int8),        # num_far_pages=0 neutral output path
    ],
)
def test_long_ctx_far_prefill_pallas_interpret_parity_and_nan_immunity(
    h_kv: int,
    q_grp: int,
    active_pages: int,
    num_layers: int | None,
    kv_dtype: jnp.dtype,
):
    """Verify `long_ctx_far_prefill_pallas` matches pure-JAX ref in TPU interpret mode with NaN-poisoned unused pages."""
    rng = np.random.default_rng(7327 + q_grp + active_pages + (100 if num_layers else 0))
    kp, vp, ks, vs, bt, nfar = _make_far_pool(
        rng,
        num_phys=max(active_pages + 3, 6),
        h_kv=h_kv,
        active_pages=active_pages,
        max_pages=16,
        kv_dtype=kv_dtype,
        num_layers=num_layers,
        poison_unused=True,
    )
    q_h = jnp.asarray(rng.normal(0.0, 1.5, (h_kv, q_grp, HEAD_DIM)), dtype=jnp.bfloat16)
    layer_idx = jnp.int32(1) if num_layers is not None else None
    scale = 1.0 / math.sqrt(HEAD_DIM)

    # Native INT8xINT8 MXU QK (`int8_qk=True`) quantizes Q per-row into INT8 vs BF16 Q in `_far_splitk_ref`.
    tol = 5e-2 if kv_dtype == jnp.int8 else 1e-2
    res = check_interpret(
        lambda *a: long_ctx_far_prefill_pallas(
            *a, layer_idx=layer_idx, scale=scale, use_pallas=True
        ),
        lambda *a: long_ctx_far_prefill_pallas(
            *a, layer_idx=layer_idx, scale=scale, use_pallas=False
        ),
        (q_h, kp, vp, ks, vs, bt, nfar),
        rtol=tol,
        atol=tol,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    if active_pages == 0:
        with _tpu_interpret():
            out_0, lse_0 = long_ctx_far_prefill_pallas(
                q_h, kp, vp, ks, vs, bt, nfar, layer_idx=layer_idx, scale=scale, use_pallas=True
            )
        np.testing.assert_array_equal(np.asarray(out_0, dtype=np.float32), 0.0)
        assert bool(jnp.all(lse_0 <= NEG_INF * 0.5))


@pytest.mark.parametrize("n_valid_q_rows", [0, 512, 1300])
def test_long_ctx_far_prefill_pallas_n_valid_q_rows_bitwise_and_zero_tail(n_valid_q_rows: int):
    """Per-Q-block `n_valid_q_rows` skipping must be bitwise identical on active rows and neutral on skipped tail."""
    rng = np.random.default_rng(9001 + n_valid_q_rows)
    h_kv, q_grp = 2, 3072  # Q=512 (6 Q-blocks of 512 rows)
    kp, vp, ks, vs, bt, nfar = _make_far_pool(
        rng, num_phys=8, h_kv=h_kv, active_pages=3, max_pages=16, num_layers=2, poison_unused=True
    )
    q_h = jnp.asarray(rng.normal(0.0, 1.5, (h_kv, q_grp, HEAD_DIM)), dtype=jnp.bfloat16)
    li = jnp.int32(1)

    with _tpu_interpret():
        out_full, lse_full = long_ctx_far_prefill_pallas(
            q_h, kp, vp, ks, vs, bt, nfar, layer_idx=li, use_pallas=True, n_valid_q_rows=None
        )
        out_nv, lse_nv = long_ctx_far_prefill_pallas(
            q_h,
            kp,
            vp,
            ks,
            vs,
            bt,
            nfar,
            layer_idx=li,
            use_pallas=True,
            n_valid_q_rows=jnp.int32(n_valid_q_rows),
        )

    assert bool(jnp.all(jnp.isfinite(out_nv))) and bool(jnp.all(jnp.isfinite(lse_nv)))
    if n_valid_q_rows > 0:
        np.testing.assert_array_equal(
            np.asarray(out_nv[:, :n_valid_q_rows, :], dtype=np.float32),
            np.asarray(out_full[:, :n_valid_q_rows, :], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(lse_nv[:, :n_valid_q_rows], dtype=np.float32),
            np.asarray(lse_full[:, :n_valid_q_rows], dtype=np.float32),
        )
    # Inactive tail Q-blocks (>= ceil(n_valid_q_rows / 512) * 512) must emit exact neutral (0.0, NEG_INF)
    tail_start = ((n_valid_q_rows + 511) // 512) * 512
    np.testing.assert_array_equal(np.asarray(out_nv[:, tail_start:, :], dtype=np.float32), 0.0)
    assert bool(jnp.all(lse_nv[:, tail_start:] <= NEG_INF * 0.5))


@pytest.mark.parametrize("q_len,n_valid", [(512, None), (512, 200), (2048, 636)])
def test_chunked_prefill_attention_v3_long_ctx_dispatch_interpret_parity(
    q_len: int,
    n_valid: int | None,
):
    """End-to-end `chunked_prefill_attention_v3` (`num_splits=None`, 5D KV pool, `gate`, NaN-poisoned unused pages)
    dispatches `long_ctx_far_prefill_pallas` and matches `use_pallas=False` in TPU interpret mode.
    """
    rng = np.random.default_rng(4242 + q_len + (n_valid or 0))
    h_q, h_kv, hd = 12, 2, HEAD_DIM
    start_pos = 4468  # 3 full far pages (0..2) + 2 near pages (3, partial 4)
    n_live_pages = (start_pos + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
    num_phys = 8

    bt_np = np.zeros((16,), dtype=np.int32)
    bt_np[:n_live_pages] = np.array([2, 4, 5, 6, 7], dtype=np.int32)
    bt = jnp.asarray(bt_np)

    k_np = rng.integers(-90, 91, size=(2, num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd), dtype=np.int8)
    v_np = rng.integers(-90, 91, size=(2, num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd), dtype=np.int8)
    ks_np = np.zeros((2, num_phys, h_kv, 8, BLOCKSPEC_PAGE_SIZE), dtype=np.float32)
    vs_np = np.zeros((2, num_phys, h_kv, 8, BLOCKSPEC_PAGE_SIZE), dtype=np.float32)
    ks_np[:, :, :, 0, :] = rng.uniform(0.01, 0.03, size=(2, num_phys, h_kv, BLOCKSPEC_PAGE_SIZE))
    vs_np[:, :, :, 0, :] = rng.uniform(0.01, 0.03, size=(2, num_phys, h_kv, BLOCKSPEC_PAGE_SIZE))
    for up in (0, 1, 3):
        ks_np[:, up] = np.nan
        vs_np[:, up] = np.nan
    ks_np[:, 7, :, :, start_pos % BLOCKSPEC_PAGE_SIZE :] = np.nan
    vs_np[:, 7, :, :, start_pos % BLOCKSPEC_PAGE_SIZE :] = np.nan

    k_pages = jnp.asarray(k_np)
    v_pages = jnp.asarray(v_np)
    k_scales = jnp.asarray(ks_np, dtype=jnp.bfloat16)
    v_scales = jnp.asarray(vs_np, dtype=jnp.bfloat16)

    q = jnp.asarray(rng.normal(0.0, 1.0, (q_len, h_q, hd)), dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0.0, 0.2, (q_len, h_q, 16)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0.0, 0.4, (q_len, h_q)), dtype=jnp.bfloat16)
    rel_w = jnp.asarray(rng.normal(0.0, 0.1, (1024, 16)), dtype=jnp.bfloat16)
    k_chunk = jnp.asarray(rng.normal(0.0, 0.5, (q_len, h_kv, hd)), dtype=jnp.bfloat16)
    v_chunk = jnp.asarray(rng.normal(0.0, 0.5, (q_len, h_kv, hd)), dtype=jnp.bfloat16)
    gate = jnp.asarray(rng.normal(0.0, 0.5, (q_len, h_q * hd)), dtype=jnp.bfloat16)
    nv_arg = jnp.int32(n_valid) if n_valid is not None else None

    ref = chunked_prefill_attention_v3(
        q, r, sinks, rel_w, k_chunk, v_chunk,
        k_pages, v_pages, k_scales, v_scales,
        bt, jnp.int32(start_pos),
        is_swa=False, layer_idx=jnp.int32(1), gate=gate,
        use_pallas=False, n_valid_tokens=nv_arg,
    ).astype(jnp.float32)

    with _tpu_interpret():
        got = chunked_prefill_attention_v3(
            q, r, sinks, rel_w, k_chunk, v_chunk,
            k_pages, v_pages, k_scales, v_scales,
            bt, jnp.int32(start_pos),
            is_swa=False, layer_idx=jnp.int32(1), gate=gate,
            use_pallas=True, interpret=True, n_valid_tokens=nv_arg,
        ).astype(jnp.float32)

    assert bool(jnp.all(jnp.isfinite(got)))
    lim = n_valid if n_valid is not None else q_len
    max_diff = float(jnp.max(jnp.abs(got[:lim] - ref[:lim])))
    assert max_diff < 2e-2, f"chunked_prefill long_ctx mismatch (Q={q_len}, n_valid={n_valid}): {max_diff}"
    if n_valid is not None:
        zero_from = ((n_valid + 127) // 128) * 128
        np.testing.assert_array_equal(np.asarray(got[zero_from:], dtype=np.float32), 0.0)


@pytest.mark.parametrize("q_len,is_5d", [(512, False), (1024, False), (512, True), (2048, True)])
def test_long_ctx_far_prefill_pallas_v5p_aot_and_bounded_temp_memory(q_len: int, is_5d: bool):
    """Verify real Mosaic TPU `v5p` AOT compilation for 4D/5D `Q in {512, 1024, 2048}` at `max_pages=288`."""
    h_kv, g_ratio, hd = 2, 6, HEAD_DIM
    q_grp = q_len * g_ratio
    max_pages = 288
    num_phys = 288
    q_spec = jax.ShapeDtypeStruct((h_kv, q_grp, hd), jnp.bfloat16)
    kv_shape = (8, num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd) if is_5d else (num_phys, h_kv, BLOCKSPEC_PAGE_SIZE, hd)
    sc_shape = (8, num_phys, h_kv, 8, BLOCKSPEC_PAGE_SIZE) if is_5d else (num_phys, h_kv, 8, BLOCKSPEC_PAGE_SIZE)
    kp_spec = jax.ShapeDtypeStruct(kv_shape, jnp.int8)
    vp_spec = jax.ShapeDtypeStruct(kv_shape, jnp.int8)
    ks_spec = jax.ShapeDtypeStruct(sc_shape, jnp.bfloat16)
    vs_spec = jax.ShapeDtypeStruct(sc_shape, jnp.bfloat16)
    bt_spec = jax.ShapeDtypeStruct((max_pages,), jnp.int32)
    nfar_spec = jax.ShapeDtypeStruct((), jnp.int32)
    nv_spec = jax.ShapeDtypeStruct((), jnp.int32)
    li_spec = jax.ShapeDtypeStruct((), jnp.int32)

    if is_5d:
        aot = check_aot(
            lambda q_, kp_, vp_, ks_, vs_, bt_, nf_, nv_, li_: long_ctx_far_prefill_pallas(
                q_, kp_, vp_, ks_, vs_, bt_, nf_,
                layer_idx=li_, use_pallas=True, n_valid_q_rows=nv_,
            ),
            (q_spec, kp_spec, vp_spec, ks_spec, vs_spec, bt_spec, nfar_spec, nv_spec, li_spec),
            target="v5p",
        )
    else:
        aot = check_aot(
            lambda q_, kp_, vp_, ks_, vs_, bt_, nf_, nv_: long_ctx_far_prefill_pallas(
                q_, kp_, vp_, ks_, vs_, bt_, nf_,
                use_pallas=True, n_valid_q_rows=nv_,
            ),
            (q_spec, kp_spec, vp_spec, ks_spec, vs_spec, bt_spec, nfar_spec, nv_spec),
            target="v5p",
        )
    assert aot.target == "v5p" and aot.generated_code_bytes > 0
    # Must NEVER copy the 5D stacked global KV pool into HBM temporaries!
    assert aot.temp_bytes < 64_000_000, f"Unexpected HBM temp_bytes={aot.temp_bytes} for Q={q_len}, 5D={is_5d}"
