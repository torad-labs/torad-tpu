"""Attention backend ownership.

Every attention kernel module must make the same two decisions the same way:

  * Is a Pallas TPU interpret context (`pltpu.force_tpu_interpret_mode` / `set_tpu_interpret_mode`)
    active on this thread?
  * Does `use_pallas=None` pick Pallas (TPU backend, abstract TPU mesh or interpret) or the XLA reference?

A module that probes JAX's interpret state differently from its neighbours silently runs the reference path
(and disables kernel bounds checks) under the same interpret context that makes its neighbours run Pallas.
The reference attention math that `dispatch.py` hands its prior-KV reads to is owned by `prior_reference.py`.
"""

from __future__ import annotations

import importlib
import math

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.kernels.attention import common
from torad_tpu.kernels.attention.prior_reference import (
    _attend_prior_near_ring_for_queries,
)

_INTERPRET_PROBE_MODULES = ("common", "paged", "sliding_window", "fwht_int4", "dispatch", "long_context")
_COMPILER_PARAM_MODULES = ("common", "sliding_window", "far", "near", "swa_decode", "long_context")


def _module(name: str):
    return importlib.import_module(f"torad_tpu.kernels.attention.{name}")


class _interpret_context:
    """Enter JAX's TPU interpret context the way the repo's interpret harness does."""

    def __enter__(self):
        self._cm = pltpu.force_tpu_interpret_mode(pltpu.InterpretParams())
        self._cm.__enter__()
        return self

    def __exit__(self, *exc):
        try:
            return self._cm.__exit__(*exc)
        finally:
            pltpu.reset_tpu_interpret_mode_state()


@pytest.mark.parametrize("name", _INTERPRET_PROBE_MODULES)
def test_every_attention_module_sees_the_active_jax_interpret_context(name: str):
    probe = _module(name)._is_tpu_interpret_active

    assert probe() is False
    with _interpret_context():
        assert probe() is True
    assert probe() is False


@pytest.mark.parametrize(
    "tpu_backend, abstract_tpu_mesh, interpret_ctx, use_pallas, expected",
    [
        pytest.param(False, False, False, None, False, id="cpu-reference"),
        pytest.param(True, False, False, None, True, id="tpu-backend"),
        pytest.param(False, True, False, None, True, id="abstract-tpu-mesh"),
        pytest.param(False, False, True, None, True, id="cpu-pallas-interpret"),
        pytest.param(True, False, False, False, False, id="explicit-reference-beats-tpu"),
        pytest.param(False, False, True, False, False, id="explicit-reference-beats-interpret"),
        pytest.param(False, False, False, True, True, id="explicit-pallas-beats-cpu"),
    ],
)
def test_global_prefill_routes_to_flash_only_on_the_selected_backend(
    monkeypatch, tpu_backend, abstract_tpu_mesh, interpret_ctx, use_pallas, expected
):
    from torad_tpu.kernels.attention import dispatch, sliding_window

    monkeypatch.setattr(common, "_is_tpu_backend", lambda: tpu_backend)
    monkeypatch.setattr(common, "_has_abstract_tpu_mesh", lambda: abstract_tpu_mesh)

    # Only replace the TPU launch. A zero value tensor produces zero on the reference path.
    def flash(q, *args, **kwargs):
        return jnp.ones_like(q)

    monkeypatch.setattr(sliding_window, "prefill_flash_band_pallas_v3", flash)
    q = jnp.zeros((128, 2, 128), jnp.bfloat16)

    def prefill(*, interpret=False):
        return dispatch.chunked_prefill_attention_v3(
            q, jnp.zeros((128, 2, 16), jnp.bfloat16), jnp.zeros((128, 2)),
            jnp.zeros((1024, 16), jnp.bfloat16), q, q, None, None, None, None, None,
            0, is_swa=False, use_pallas=use_pallas, interpret=interpret,
        )

    if interpret_ctx:
        with _interpret_context():
            np.testing.assert_array_equal(prefill(), int(expected))
        np.testing.assert_array_equal(prefill(interpret=True), int(expected))
    else:
        np.testing.assert_array_equal(prefill(), int(expected))


@pytest.mark.parametrize("name", _COMPILER_PARAM_MODULES)
def test_kernel_bounds_checks_are_disabled_only_outside_interpret(name: str):
    cparams = _module(name)._mosaic_cparams

    assert cparams(("parallel",)).disable_bounds_checks is True
    assert cparams(("parallel",), interpret=True).disable_bounds_checks is False
    with _interpret_context():
        assert cparams(("parallel",)).disable_bounds_checks is False
    assert cparams(("parallel",)).disable_bounds_checks is True


# ---------------------------------------------------------------------------
# Prior-KV reference math (owned by `prior_reference.py`, called by `dispatch.py`)
# ---------------------------------------------------------------------------
def _near_ring_dense_ref(
    q_h, r_b, q_pos, rel_w, ring_k, ring_v, ring_ks, ring_vs, ring_pos, start_pos, k0, state, g_ratio, scale
):
    """float64 dense reference: attend `[k0, start_pos)` ring tokens whose slot still holds that position."""
    m_c, l_c, a_c = (np.asarray(x, dtype=np.float64) for x in state)
    h_kv, rows, _ = q_h.shape
    rel_w64 = np.asarray(rel_w.astype(jnp.float32), dtype=np.float64)
    r64 = np.asarray(r_b[0].astype(jnp.float32), dtype=np.float64)  # (q_len, H_q, 16)
    q64 = np.asarray(q_h.astype(jnp.float32), dtype=np.float64)
    k64 = np.asarray(ring_k, dtype=np.float64)
    v64 = np.asarray(ring_v, dtype=np.float64)
    ks64 = np.asarray(ring_ks.astype(jnp.float32), dtype=np.float64) * scale
    vs64 = np.asarray(ring_vs.astype(jnp.float32), dtype=np.float64)
    rp = np.asarray(ring_pos)
    out = np.zeros_like(a_c)
    for h in range(h_kv):
        for i in range(rows):
            t, g = divmod(i, g_ratio)
            qpos = int(q_pos[t])
            logits, vals = [], []
            for pos in range(k0, start_pos):
                slot = pos % 2048
                if rp[slot] != pos or qpos < pos:
                    continue
                dist = qpos - pos
                rb = float(r64[t, h * g_ratio + g] @ rel_w64[dist]) if dist < 1024 else 0.0
                logits.append(float(q64[h, i] @ k64[h, slot]) * ks64[h, slot] + rb)
                vals.append(v64[h, slot] * vs64[h, slot])
            lg = np.asarray(logits)
            top = max(float(lg.max()) if lg.size else -np.inf, m_c[h, i])
            w = np.exp(lg - top)
            carried = np.exp(m_c[h, i] - top)  # the incoming state is expressed relative to its own max
            denom = l_c[h, i] * carried + w.sum()
            acc = a_c[h, i] * carried + (w[:, None] * np.asarray(vals)).sum(axis=0) if vals else a_c[h, i] * carried
            out[h, i] = acc / denom
    return out


def test_prior_near_ring_reference_attends_only_ring_slots_that_still_hold_their_position():
    rng = np.random.default_rng(2026)
    h_kv, g_ratio, q_len, d = 2, 2, 4, 128
    h_q = h_kv * g_ratio
    num_far_pages, start_pos = 1, 1324
    k0 = num_far_pages * 1024
    scale = 1.0 / math.sqrt(d)

    q_h = jnp.asarray(rng.normal(0, 0.3, (h_kv, q_len * g_ratio, d)), dtype=jnp.bfloat16)
    r_b = jnp.asarray(rng.normal(0, 0.3, (1, q_len, h_q, 16)), dtype=jnp.bfloat16)
    rel_w = jnp.asarray(rng.normal(0, 0.3, (1024, 16)), dtype=jnp.bfloat16)
    q_pos = start_pos + np.arange(q_len, dtype=np.int32)
    q_pos_g = np.repeat(q_pos, g_ratio)

    ring_k = rng.integers(-20, 21, (h_kv, 2048, d)).astype(np.int8)
    ring_v = rng.integers(0, 41, (h_kv, 2048, d)).astype(np.int8)
    ring_ks = jnp.asarray(rng.uniform(0.02, 0.08, (h_kv, 2048)), dtype=jnp.bfloat16)
    ring_vs = jnp.asarray(rng.uniform(0.01, 0.03, (h_kv, 2048)), dtype=jnp.bfloat16)
    ring_pos = np.full((2048,), -1, dtype=np.int32)
    for pos in range(k0, start_pos):
        ring_pos[pos % 2048] = pos
    stale = np.arange(1100, 1110)  # slots overwritten by another position: must never be attended
    ring_pos[stale % 2048] = -1

    state = (
        jnp.asarray(rng.normal(0, 0.5, (h_kv, q_len * g_ratio)), dtype=jnp.float32),
        jnp.ones((h_kv, q_len * g_ratio), dtype=jnp.float32),
        jnp.zeros((h_kv, q_len * g_ratio, d), dtype=jnp.float32),
    )

    def run(k_arr, v_arr):
        m, l, a = _attend_prior_near_ring_for_queries(
            state, q_h, r_b, jnp.asarray(q_pos)[None, :], jnp.asarray(q_pos_g), rel_w,
            jnp.asarray(k_arr), jnp.asarray(v_arr), ring_ks, ring_vs, jnp.asarray(ring_pos),
            jnp.int32(start_pos), jnp.int32(num_far_pages), scale=scale,
        )
        return np.asarray(a / l[..., None], dtype=np.float64), np.asarray(m)

    got, _ = run(ring_k, ring_v)
    want = _near_ring_dense_ref(
        q_h, r_b, q_pos, rel_w, ring_k, ring_v, ring_ks, ring_vs, ring_pos, start_pos, k0,
        (np.asarray(state[0]), np.asarray(state[1]), np.asarray(state[2])), g_ratio, scale,
    )
    np.testing.assert_allclose(got, want, rtol=3e-2, atol=1e-2)

    # Poisoning the stale slots must not move the result: the position check, not luck, excludes them.
    k_poison, v_poison = ring_k.copy(), ring_v.copy()
    k_poison[:, stale % 2048] = 127
    v_poison[:, stale % 2048] = 127
    poisoned, _ = run(k_poison, v_poison)
    np.testing.assert_array_equal(poisoned, got)


def test_prior_near_ring_reference_is_a_no_op_when_no_ring_slot_is_readable():
    h_kv, g_ratio, q_len, d = 2, 1, 2, 128
    state = (
        jnp.full((h_kv, q_len * g_ratio), 0.25, dtype=jnp.float32),
        jnp.ones((h_kv, q_len * g_ratio), dtype=jnp.float32),
        jnp.zeros((h_kv, q_len * g_ratio, d), dtype=jnp.float32),
    )
    q_pos = jnp.arange(1500, 1500 + q_len, dtype=jnp.int32)
    out = _attend_prior_near_ring_for_queries(
        state,
        jnp.zeros((h_kv, q_len * g_ratio, d), dtype=jnp.bfloat16),
        jnp.zeros((1, q_len, h_kv * g_ratio, 16), dtype=jnp.bfloat16),
        q_pos[None, :], jnp.repeat(q_pos, g_ratio),
        jnp.zeros((1024, 16), dtype=jnp.bfloat16),
        jnp.zeros((h_kv, 2048, d), dtype=jnp.int8), jnp.zeros((h_kv, 2048, d), dtype=jnp.int8),
        jnp.ones((h_kv, 2048), dtype=jnp.bfloat16), jnp.ones((h_kv, 2048), dtype=jnp.bfloat16),
        jnp.full((2048,), -1, dtype=jnp.int32),
        jnp.int32(1500), jnp.int32(1), scale=1.0,
    )
    for got, want in zip(out, state):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("splits", [1, 2])
def test_explicit_interpretation_includes_global_far_pages(splits):
    from torad_tpu.kernels.attention.dispatch import chunked_prefill_attention_v3

    q = jnp.zeros((8, 2, 128), jnp.bfloat16)
    page = jnp.zeros((3, 2, 1024, 128), jnp.int8)
    scales = jnp.ones((3, 2, 8, 1024), jnp.bfloat16)

    def attend(**backend):
        # Only the Far page has nonzero values. Skipping it cannot match the reference.
        return chunked_prefill_attention_v3(
            q, jnp.zeros((8, 2, 16), jnp.bfloat16), jnp.zeros((8, 2)),
            jnp.zeros((1024, 16), jnp.bfloat16), q, q, page, page.at[1].set(1), scales, scales,
            jnp.array([1, 2], jnp.int32), jnp.int32(2048), is_swa=False, num_splits=splits, **backend,
        )

    expected = attend(use_pallas=False)
    assert float(expected[0, 0, 0]) > 0
    np.testing.assert_array_equal(attend(interpret=True), expected)


def test_interpreted_prefill_runs_the_prior_page_gather_on_cpu():
    from torad_tpu.kernels.attention.dispatch import chunked_prefill_attention_v3

    q = jnp.zeros((8, 2, 128), jnp.bfloat16)
    page = jnp.zeros((2, 2, 1024, 128), jnp.int8)
    scales = jnp.ones((2, 2, 8, 128), jnp.bfloat16)

    def attend(**backend):
        return chunked_prefill_attention_v3(
            q, jnp.zeros((8, 2, 16), jnp.bfloat16), jnp.zeros((8, 2)),
            jnp.zeros((1024, 16), jnp.bfloat16), q, q, page, page + 1, scales, scales,
            jnp.array([0, 1], jnp.int32), jnp.int32(8), is_swa=True, **backend,
        )

    expected = attend(use_pallas=False)
    assert float(expected[0, 0, 0]) > 0
    np.testing.assert_array_equal(attend(interpret=True), expected)


@pytest.mark.parametrize("length", [8, 256])
def test_explicit_reference_prefill_does_not_call_device_gather(monkeypatch, length):
    from torad_tpu.kernels.attention import dispatch, sliding_window

    monkeypatch.setattr(common, "_is_tpu_backend", lambda: True)
    monkeypatch.setattr(
        sliding_window.pl, "pallas_call",
        lambda *a, **kw: pytest.fail("reference requested a Pallas operation"),
    )
    q = jnp.zeros((length, 2, 128), jnp.bfloat16)
    page = jnp.zeros((2, 2, 1024, 128), jnp.int8)
    scales = jnp.ones((2, 2, 8, 1024), jnp.bfloat16)
    out = dispatch.chunked_prefill_attention_v3(
        q, jnp.zeros((length, 2, 16), jnp.bfloat16), jnp.zeros((length, 2)),
        jnp.zeros((1024, 16), jnp.bfloat16), q, q, page, page, scales, scales,
        jnp.array([0, 1], jnp.int32), jnp.int32(8), is_swa=True, use_pallas=False,
    )
    np.testing.assert_array_equal(out, q)
