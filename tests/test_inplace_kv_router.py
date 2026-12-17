"""Verification suite for Wave 2A: Sort-Free Router & O(update) In-Place Pallas KV/Conv Updaters.

Covers:
  1. `router_sigmoid_topk_v3`:
       - Bit-exact top-8 expert IDs & `< 1e-6` normalized weight parity of `interpret=True` (and
         CPU JAX path) vs `jax.nn.sigmoid` + `jax.lax.top_k` + `jnp.take_along_axis` across
         `T in {1, 8, 16, 64, 192}` (plus unaligned `T=20` and non-128-multiple `E=300`).
       - Exact lowest-expert-ID tie-breaking under exact multi-way ties.
       - `valid_tok` masking with `NaN`, `+inf`, `-inf`, and `0.0` in invalid rows -> sentinel
         `topk_ids = -1` (or `E`) and exact `0.0` weights with zero NaN leakage.
  2. `pallas_scatter_slots_v3`, `pad_shortconv_state_v3` / `update_shortconv_slots_v3`,
     `update_swa_ring_v3`, and `update_global_kv_pages_v3`:
       - Exact parity (`interpret=True`, `check_interpret(detect_races=True)`, and CPU JAX path)
         across 2D/3D/4D/5D pools, `int8` & `int4` quantized KV pages, and DSpark verify-8
         speculative windows (`n_accepts` / `accept_mask`).
       - Masked/invalid entries NEVER clobber existing pool contents or valid updates sharing the
         same slot/page/ring index (e.g. padded batch slots at `slot_id = 0`).
       - Deterministic duplicate-index resolution (last valid write wins) across same-tile and
         cross-tile updates.
  3. `$0` real Mosaic TPU `v5p` AOT compilation (`benchmarks.harness.local_check.check_aot(..., target="v5p")`)
     for `router_sigmoid_topk_v3` and all aliased in-place Pallas pool updaters, verifying
     `O(update)` `temp_bytes` (zero pool-sized XLA layout copies).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.harness.local_check import check_aot, check_interpret
from torad_tpu.kernels.attention.dispatch import (
    quantize_kv_tokens,
    scatter_global_kv_pages,
)
from torad_tpu.kernels.primitives.router import (
    pad_shortconv_state_v3,
    pallas_scatter_slots_v3,
    router_sigmoid_topk_jax_v3,
    router_sigmoid_topk_v3,
    scatter_slots_jax_v3,
    unpad_shortconv_state_v3,
    update_global_kv_pages_jax_v3,
    update_global_kv_pages_v3,
    update_shortconv_slots_v3,
    update_swa_ring_jax_v3,
    update_swa_ring_v3,
)
from torad_tpu.models.inkling2_small.config import HIDDEN_SIZE, N_ROUTED_EXPERTS, NUM_EXPERTS_PER_TOK, ROUTE_SCALE


# ---------------------------------------------------------------------------
# Reference Helpers Matching `live_tpu_v3_runner.py`
# ---------------------------------------------------------------------------
def _runner_router_ref(
    r_logits: jax.Array,
    router_b: jax.Array,
    valid_tok: jax.Array | None = None,
    *,
    topk: int = NUM_EXPERTS_PER_TOK,
    route_scale: float = ROUTE_SCALE,
    invalid_expert_id: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact lines 481-487 of `live_tpu_v3_runner.py` (with NaN-safe invalid-token masking)."""
    logits_np = np.asarray(r_logits, dtype=np.float32).copy()
    if valid_tok is not None:
        v_np = np.asarray(valid_tok, dtype=bool)
        logits_np[~v_np] = 0.0
    logits_j = jnp.asarray(logits_np, dtype=jnp.float32)
    r_probs = jax.nn.sigmoid(logits_j)
    r_sel = r_probs + jnp.asarray(router_b, dtype=jnp.float32)[None, :]
    _, topk_ids = jax.lax.top_k(r_sel, topk)
    topk_ids = topk_ids.astype(jnp.int32)
    topk_w = jnp.take_along_axis(r_probs, topk_ids, axis=-1)
    topk_w = (topk_w / jnp.maximum(jnp.sum(topk_w, axis=-1, keepdims=True), 1e-12)) * route_scale
    if valid_tok is not None:
        vm = jnp.asarray(valid_tok, dtype=jnp.bool_)[:, None]
        topk_ids = jnp.where(vm, topk_ids, jnp.int32(invalid_expert_id))
        topk_w = jnp.where(vm, topk_w, jnp.float32(0.0))
    return np.asarray(topk_ids), np.asarray(topk_w)


def _sequential_scatter_ref(
    pool_np: np.ndarray,
    slot_ids_np: np.ndarray,
    vals_np: np.ndarray,
    valid_np: np.ndarray | None,
    *,
    slot_axis: int,
) -> np.ndarray:
    """Ground-truth sequential Python loop: invalid entries do zero writes; last valid wins."""
    out = pool_np.copy()
    u = len(slot_ids_np)
    for i in range(u):
        if valid_np is not None and not bool(valid_np[i]):
            continue
        s = int(slot_ids_np[i])
        if s < 0 or s >= out.shape[slot_axis]:
            continue
        if slot_axis == 0:
            out[s] = vals_np[i]
        else:
            out[:, s] = vals_np[:, i]
    return out


# ===========================================================================
# 1. Sort-Free Fused Router Tests (`router_sigmoid_topk_v3`)
# ===========================================================================
@pytest.mark.parametrize("t_tok", [1, 8, 16, 20, 64, 192])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_router_sigmoid_topk_interpret_and_jax_parity(t_tok: int, dtype: jnp.dtype):
    rng = np.random.default_rng(1000 + t_tok + (1 if dtype == jnp.bfloat16 else 0))
    r_logits = jnp.asarray(rng.normal(0.0, 2.2, (t_tok, N_ROUTED_EXPERTS)), dtype=dtype)
    router_b = jnp.asarray(rng.normal(0.0, 0.15, (N_ROUTED_EXPERTS,)), dtype=dtype)

    ref_ids, ref_w = _runner_router_ref(r_logits, router_b, route_scale=2.5)
    got_ids_p, got_w_p = router_sigmoid_topk_v3(
        r_logits, router_b, route_scale=2.5, interpret=True
    )
    got_ids_j, got_w_j = router_sigmoid_topk_v3(
        r_logits, router_b, route_scale=2.5, use_pallas=False
    )

    assert got_ids_p.dtype == jnp.int32 and got_w_p.dtype == jnp.float32
    assert got_ids_p.shape == (t_tok, NUM_EXPERTS_PER_TOK)
    assert got_w_p.shape == (t_tok, NUM_EXPERTS_PER_TOK)
    np.testing.assert_array_equal(np.asarray(got_ids_p), ref_ids)
    np.testing.assert_array_equal(np.asarray(got_ids_j), ref_ids)

    max_err_p = float(np.max(np.abs(np.asarray(got_w_p) - ref_w)))
    max_err_j = float(np.max(np.abs(np.asarray(got_w_j) - ref_w)))
    assert max_err_p < 1e-6, f"T={t_tok} dtype={dtype} max_err={max_err_p:.3e}"
    assert max_err_j < 1e-6, f"T={t_tok} dtype={dtype} jax max_err={max_err_j:.3e}"


@pytest.mark.parametrize("t_tok", [8, 24, 64, 96, 120, 128, 160, 256])
def test_router_matmul_sigmoid_topk_pallas_t_up_to_256_interpret_and_lowering(t_tok: int):
    from torad_tpu.kernels.primitives.router import router_matmul_sigmoid_topk_pallas_v3

    rng = np.random.default_rng(5100 + t_tok)
    rw = jnp.asarray(rng.normal(0.0, 0.05, (8, 512, N_ROUTED_EXPERTS)), dtype=jnp.bfloat16)
    rb = jnp.asarray(rng.normal(0.0, 0.1, (8, N_ROUTED_EXPERTS)), dtype=jnp.float32)
    x = jnp.asarray(rng.normal(0.0, 0.5, (t_tok, 512)), dtype=jnp.bfloat16)
    valid = jnp.asarray(rng.random(t_tok) > 0.25, dtype=jnp.bool_)

    ids_p, w_p = router_matmul_sigmoid_topk_pallas_v3(
        x, rw, rb, valid_tok=valid, layer_idx=jnp.int32(3),
        topk=NUM_EXPERTS_PER_TOK, route_scale=ROUTE_SCALE, invalid_expert_id=-1, interpret=True,
    )
    logits = jnp.dot(x, rw[3], preferred_element_type=jnp.float32)
    ref_ids, ref_w = _runner_router_ref(logits, rb[3], valid, route_scale=ROUTE_SCALE, invalid_expert_id=-1)
    np.testing.assert_array_equal(np.asarray(ids_p), ref_ids)
    np.testing.assert_allclose(np.asarray(w_p), ref_w, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("t_tok", [1, 8, 16, 64, 192])
def test_router_valid_tok_masking_with_nans_and_zeros(t_tok: int):
    rng = np.random.default_rng(2000 + t_tok)
    logits_np = rng.normal(0.0, 1.8, (t_tok, N_ROUTED_EXPERTS)).astype(np.float32)
    bias_np = rng.normal(0.0, 0.1, (N_ROUTED_EXPERTS,)).astype(np.float32)

    if t_tok == 1:
        valid_np = np.array([False])
        logits_np[0, :64] = np.nan
        logits_np[0, 64:128] = np.inf
        logits_np[0, 128:] = 0.0
    else:
        valid_np = (rng.random(t_tok) > 0.35)
        valid_np[0] = True
        valid_np[-1] = False
        inv_rows = np.where(~valid_np)[0]
        for idx_k, r in enumerate(inv_rows):
            if idx_k % 3 == 0:
                logits_np[r, :] = np.nan
            elif idx_k % 3 == 1:
                logits_np[r, :] = 0.0
            else:
                logits_np[r, ::2] = np.nan
                logits_np[r, 1::2] = -np.inf

    r_logits = jnp.asarray(logits_np, dtype=jnp.float32)
    router_b = jnp.asarray(bias_np, dtype=jnp.float32)
    valid_tok = jnp.asarray(valid_np, dtype=jnp.bool_)

    for sentinel in (-1, N_ROUTED_EXPERTS):
        ref_ids, ref_w = _runner_router_ref(
            r_logits, router_b, valid_tok, route_scale=8.0, invalid_expert_id=sentinel
        )
        got_ids, got_w = router_sigmoid_topk_v3(
            r_logits,
            router_b,
            valid_tok,
            route_scale=8.0,
            invalid_expert_id=sentinel,
            interpret=True,
        )
        got_ids_cpu, got_w_cpu = router_sigmoid_topk_v3(
            r_logits,
            router_b,
            valid_tok,
            route_scale=8.0,
            invalid_expert_id=sentinel,
            use_pallas=False,
        )

        assert not np.any(np.isnan(np.asarray(got_w)))
        assert not np.any(np.isnan(np.asarray(got_w_cpu)))
        np.testing.assert_array_equal(np.asarray(got_ids), ref_ids)
        np.testing.assert_array_equal(np.asarray(got_ids_cpu), ref_ids)
        assert float(np.max(np.abs(np.asarray(got_w) - ref_w))) < 1e-6
        assert float(np.max(np.abs(np.asarray(got_w_cpu) - ref_w))) < 1e-6

        # Invalid rows must have exact 0.0 weights and exact sentinel IDs.
        np.testing.assert_array_equal(np.asarray(got_ids)[~valid_np], sentinel)
        np.testing.assert_array_equal(np.asarray(got_w)[~valid_np], 0.0)


def test_router_exact_tie_breaking_and_non_128_experts():
    # 1. Exact multi-way ties must pick lowest expert IDs identically to jax.lax.top_k.
    logits = np.full((8, N_ROUTED_EXPERTS), -4.0, dtype=np.float32)
    tied_cols = [3, 19, 127, 128, 200, 256, 300, 350, 381, 383]
    for r in range(8):
        logits[r, tied_cols] = 1.25
    bias = np.zeros((N_ROUTED_EXPERTS,), dtype=np.float32)
    bias[tied_cols] = 0.25  # exact 10-way tie at top!

    ref_ids, ref_w = _runner_router_ref(jnp.asarray(logits), jnp.asarray(bias), route_scale=ROUTE_SCALE)
    got_ids, got_w = router_sigmoid_topk_v3(
        jnp.asarray(logits), jnp.asarray(bias), route_scale=ROUTE_SCALE, interpret=True
    )
    np.testing.assert_array_equal(np.asarray(got_ids), ref_ids)
    np.testing.assert_array_equal(np.asarray(got_ids)[0], np.array(tied_cols[:8], dtype=np.int32))
    assert float(np.max(np.abs(np.asarray(got_w) - ref_w))) < 1e-6

    # 2. Non-128-multiple E=300 (internally padded to 384 without ever picking cols >= 300)
    #    plus harness `check_interpret(..., detect_races=True)` verification.
    rng = np.random.default_rng(77)
    l_300 = jnp.asarray(rng.normal(0.0, 1.5, (24, 300)), dtype=jnp.float32)
    # Use negative bias on real experts to verify padded cols [300..384) are masked to NEG, not 0!
    b_300 = jnp.asarray(rng.uniform(-2.0, -0.5, (300,)), dtype=jnp.float32)
    v_300 = jnp.asarray(rng.random(24) > 0.25, dtype=jnp.bool_)

    res = check_interpret(
        lambda l, b, v: router_sigmoid_topk_v3(l, b, v, route_scale=ROUTE_SCALE),
        lambda l, b, v: router_sigmoid_topk_jax_v3(l, b, v, route_scale=ROUTE_SCALE),
        (l_300, b_300, v_300),
        rtol=1e-6,
        atol=1e-6,
        detect_races=True,
    )
    assert res.passed, res.summary()


# ===========================================================================
# 2. In-Place Slot Scatter & ShortConv Pool Updater Tests
# ===========================================================================
@pytest.mark.parametrize(
    "pool_shape,vals_shape,slot_axis,dtype",
    [
        ((16, 256), (6, 256), 0, jnp.bfloat16),
        ((16, 128), (5, 128), 0, jnp.int32),
        ((12, 4, 256), (5, 4, 256), 0, jnp.bfloat16),
        ((10, 2, 16, 128), (4, 2, 16, 128), 0, jnp.int8),
        ((6, 16, 256), (6, 5, 256), 1, jnp.bfloat16),
        ((8, 12, 4, 256), (8, 5, 4, 256), 1, jnp.bfloat16),
    ],
)
def test_pallas_scatter_slots_v3_masked_and_duplicates(
    pool_shape: tuple[int, ...],
    vals_shape: tuple[int, ...],
    slot_axis: int,
    dtype: jnp.dtype,
):
    rng = np.random.default_rng(300 + len(pool_shape) * 10 + slot_axis)
    u = vals_shape[slot_axis]
    if jnp.issubdtype(dtype, jnp.integer):
        pool_np = rng.integers(-50, 50, size=pool_shape, dtype=np.int32)
        vals_np = rng.integers(60, 120, size=vals_shape, dtype=np.int32)
    else:
        pool_np = rng.normal(0.0, 1.0, size=pool_shape).astype(np.float32)
        vals_np = rng.normal(5.0, 1.0, size=vals_shape).astype(np.float32)

    pool = jnp.asarray(pool_np, dtype=dtype)
    vals = jnp.asarray(vals_np, dtype=dtype)

    # Deliberately mix:
    #  - same-sublane-block neighbors (2 and 5)
    #  - duplicate valid indices (2 appears twice as True -> second wins)
    #  - trailing INVALID duplicate at index 2 and index 0 -> MUST NOT clobber valid update!
    #  - pure invalid index at slot 7 -> slot 7 MUST remain untouched!
    raw_slots = [2, 5, 2, 2, 0, 7][:u]
    raw_valid = [True, True, True, False, False, False][:u]
    slot_ids = jnp.asarray(raw_slots, dtype=jnp.int32)
    valid_mask = jnp.asarray(raw_valid, dtype=jnp.bool_)

    expected = _sequential_scatter_ref(
        np.asarray(pool),
        np.asarray(slot_ids),
        np.asarray(vals),
        np.asarray(valid_mask),
        slot_axis=slot_axis,
    )

    got_pallas = pallas_scatter_slots_v3(
        pool, slot_ids, vals, valid_mask, slot_axis=slot_axis, interpret=True
    )
    got_jax = pallas_scatter_slots_v3(
        pool, slot_ids, vals, valid_mask, slot_axis=slot_axis, use_pallas=False
    )

    np.testing.assert_array_equal(np.asarray(got_pallas), expected)
    np.testing.assert_array_equal(np.asarray(got_jax), expected)

    res = check_interpret(
        lambda p, s, v, m: pallas_scatter_slots_v3(p, s, v, m, slot_axis=slot_axis),
        lambda p, s, v, m: scatter_slots_jax_v3(p, s, v, m, slot_axis=slot_axis),
        (pool, slot_ids, vals, valid_mask),
        rtol=0.0,
        atol=0.0,
        detect_races=True,
    )
    assert res.passed, res.summary()


@pytest.mark.parametrize("padded_win", [3, 4, 8])
def test_shortconv_pad_and_update_shortconv_slots_v3(padded_win: int):
    rng = np.random.default_rng(450 + padded_win)
    n_layers, max_slots, bsz, q_len, chans = 6, 10, 4, 8, 256
    raw_state = jnp.asarray(
        rng.normal(0.0, 1.0, (n_layers, max_slots, 3, chans)), dtype=jnp.bfloat16
    )
    if padded_win == 3:
        conv_pool = raw_state
    else:
        conv_pool = pad_shortconv_state_v3(raw_state, padded_win=padded_win)
        assert conv_pool.shape == (n_layers, max_slots, padded_win, chans)
        np.testing.assert_array_equal(
            np.asarray(unpad_shortconv_state_v3(conv_pool)), np.asarray(raw_state)
        )

    # 1) Direct 3-tap update with padded/invalid duplicate slot_ids=[1, 4, 1, 7]
    new_conv_3 = jnp.asarray(
        rng.normal(3.0, 0.5, (n_layers, bsz, 3, chans)), dtype=jnp.bfloat16
    )
    slot_ids = jnp.array([1, 4, 1, 7], dtype=jnp.int32)
    valid_batch = jnp.array([True, False, False, True], dtype=jnp.bool_)

    out_p = update_shortconv_slots_v3(
        conv_pool, slot_ids, new_conv_3, valid_batch, interpret=True
    )
    out_j = update_shortconv_slots_v3(
        conv_pool, slot_ids, new_conv_3, valid_batch, use_pallas=False
    )
    np.testing.assert_array_equal(np.asarray(out_p), np.asarray(out_j))
    # Slot 1 updated by b=0 (NOT clobbered by invalid b=2!), slot 4 untouched, slot 7 updated by b=3.
    np.testing.assert_array_equal(np.asarray(out_p[:, 1, :3, :]), np.asarray(new_conv_3[:, 0]))
    np.testing.assert_array_equal(np.asarray(out_p[:, 4, :3, :]), np.asarray(raw_state[:, 4]))
    np.testing.assert_array_equal(np.asarray(out_p[:, 7, :3, :]), np.asarray(new_conv_3[:, 3]))

    # 2) DSpark speculative verify-8 window (3 + Q = 11) sliced by per-batch `n_accepts`
    conv_win = jnp.asarray(
        rng.normal(-2.0, 0.5, (n_layers, bsz, 3 + q_len, chans)), dtype=jnp.bfloat16
    )
    n_accepts = jnp.array([1, 8, 4, 6], dtype=jnp.int32)
    valid_spec = jnp.array([True, False, True, True], dtype=jnp.bool_)  # b=2 overwrites slot 1!

    spec_p = update_shortconv_slots_v3(
        conv_pool, slot_ids, conv_win, valid_spec, n_accepts=n_accepts, interpret=True
    )
    spec_j = update_shortconv_slots_v3(
        conv_pool, slot_ids, conv_win, valid_spec, n_accepts=n_accepts, use_pallas=False
    )
    np.testing.assert_array_equal(np.asarray(spec_p), np.asarray(spec_j))
    # Slot 1 gets b=2 (last valid write, n_accepts=4 -> [4:7]); slot 4 untouched; slot 7 gets b=3 ([6:9]).
    np.testing.assert_array_equal(np.asarray(spec_p[:, 1, :3, :]), np.asarray(conv_win[:, 2, 4:7, :]))
    np.testing.assert_array_equal(np.asarray(spec_p[:, 4, :3, :]), np.asarray(raw_state[:, 4]))
    np.testing.assert_array_equal(np.asarray(spec_p[:, 7, :3, :]), np.asarray(conv_win[:, 3, 6:9, :]))


# ===========================================================================
# 3. SWA Ring & Global KV Pages In-Place Updater Tests
# ===========================================================================
def test_update_swa_ring_v3_verify8_accept_mask_and_duplicates():
    rng = np.random.default_rng(512)
    n_layers, max_slots, h_kv, ring_size, head_dim = 4, 8, 2, 128, 128
    bsz, q_len = 3, 8

    swa_kr = jnp.asarray(
        rng.integers(-100, 100, (n_layers, max_slots, h_kv, ring_size, head_dim), dtype=np.int8)
    )
    swa_vr = jnp.asarray(
        rng.integers(-100, 100, (n_layers, max_slots, h_kv, ring_size, head_dim), dtype=np.int8)
    )
    swa_ks = jnp.asarray(
        rng.uniform(0.01, 0.5, (n_layers, max_slots, h_kv, ring_size)), dtype=jnp.bfloat16
    )
    swa_vs = jnp.asarray(
        rng.uniform(0.01, 0.5, (n_layers, max_slots, h_kv, ring_size)), dtype=jnp.bfloat16
    )
    swa_rp = jnp.asarray(
        rng.integers(0, 500, (max_slots, ring_size), dtype=np.int32)
    )

    kq_new = jnp.asarray(
        rng.integers(-120, 120, (n_layers, bsz, h_kv, q_len, head_dim), dtype=np.int8)
    )
    vq_new = jnp.asarray(
        rng.integers(-120, 120, (n_layers, bsz, h_kv, q_len, head_dim), dtype=np.int8)
    )
    ks_new = jnp.asarray(
        rng.uniform(0.5, 1.5, (n_layers, bsz, h_kv, q_len)), dtype=jnp.bfloat16
    )
    vs_new = jnp.asarray(
        rng.uniform(0.5, 1.5, (n_layers, bsz, h_kv, q_len)), dtype=jnp.bfloat16
    )

    # b=0 wraps across ring boundary 125..132 (ring_idx 125,126,127,0,1,2,3,4), accepts 5 tokens ->
    # rejected tail tokens (j=5,6,7 -> ring_idx 2,3,4) MUST NOT clobber existing ring entries!
    # b=1 is an invalid padded batch row pointing at the SAME slot 2 and overlapping positions!
    # b=2 writes slot 6 with duplicate overlap check.
    slot_ids = jnp.array([2, 2, 6], dtype=jnp.int32)
    anchor_pos = jnp.array([125, 125, 11], dtype=jnp.int32)
    q_positions = anchor_pos[:, None] + jnp.arange(q_len, dtype=jnp.int32)[None, :]
    n_accepts = jnp.array([5, 8, 3], dtype=jnp.int32)
    valid_batch = jnp.array([True, False, True], dtype=jnp.bool_)
    accept_mask = valid_batch[:, None] & (
        jnp.arange(q_len, dtype=jnp.int32)[None, :] < n_accepts[:, None]
    )

    got_p = update_swa_ring_v3(
        swa_kr, swa_vr, swa_ks, swa_vs,
        kq_new, vq_new, ks_new, vs_new,
        slot_ids, q_positions, accept_mask,
        swa_ring_pos=swa_rp,
        interpret=True,
    )
    got_j = update_swa_ring_v3(
        swa_kr, swa_vr, swa_ks, swa_vs,
        kq_new, vq_new, ks_new, vs_new,
        slot_ids, q_positions, accept_mask,
        swa_ring_pos=swa_rp,
        use_pallas=False,
    )
    for arr_p, arr_j in zip(got_p, got_j):
        np.testing.assert_array_equal(np.asarray(arr_p), np.asarray(arr_j))

    # Explicitly check rejected wrap positions [2, 3, 4] on slot 2 were NOT clobbered!
    for rej_r in (2, 3, 4):
        np.testing.assert_array_equal(np.asarray(got_p[0][:, 2, :, rej_r, :]), np.asarray(swa_kr[:, 2, :, rej_r, :]))
        np.testing.assert_array_equal(np.asarray(got_p[2][:, 2, :, rej_r]), np.asarray(swa_ks[:, 2, :, rej_r]))
        assert int(got_p[4][2, rej_r]) == int(swa_rp[2, rej_r])
    # Accepted wrapped positions [125, 126, 127, 0, 1] on slot 2 MUST equal b=0 updates!
    for j, acc_r in enumerate((125, 126, 127, 0, 1)):
        np.testing.assert_array_equal(np.asarray(got_p[0][:, 2, :, acc_r, :]), np.asarray(kq_new[:, 0, :, j, :]))
        assert int(got_p[4][2, acc_r]) == 125 + j

    res = check_interpret(
        lambda kr, vr, ks, vs, kq, vq, ksc, vsc, s, qp, vm, rp: update_swa_ring_v3(
            kr, vr, ks, vs, kq, vq, ksc, vsc, s, qp, vm, swa_ring_pos=rp
        ),
        lambda kr, vr, ks, vs, kq, vq, ksc, vsc, s, qp, vm, rp: update_swa_ring_jax_v3(
            kr, vr, ks, vs, kq, vq, ksc, vsc, s, qp, vm, swa_ring_pos=rp
        ),
        (swa_kr, swa_vr, swa_ks, swa_vs, kq_new, vq_new, ks_new, vs_new, slot_ids, q_positions, accept_mask, swa_rp),
        rtol=0.0,
        atol=0.0,
        detect_races=True,
    )
    assert res.passed, res.summary()


@pytest.mark.parametrize("kv_dtype", [jnp.int8, jnp.int4])
def test_update_global_kv_pages_v3_int8_and_int4_parity(kv_dtype: jnp.dtype):
    rng = np.random.default_rng(700 + (4 if kv_dtype == jnp.int4 else 8))
    n_layers, num_pages, h_kv, page_size, head_dim = 4, 6, 2, 128, 128
    t_tok = 7
    qmax = 7 if kv_dtype == jnp.int4 else 127

    kp = jnp.asarray(
        rng.integers(-qmax, qmax + 1, (n_layers, num_pages, h_kv, page_size, head_dim), dtype=np.int8),
        dtype=kv_dtype,
    )
    vp = jnp.asarray(
        rng.integers(-qmax, qmax + 1, (n_layers, num_pages, h_kv, page_size, head_dim), dtype=np.int8),
        dtype=kv_dtype,
    )
    # Populate all 8 scale rows to verify rows 1..7 are preserved untouched when row 0 is updated.
    ks = jnp.asarray(
        rng.uniform(0.01, 0.4, (n_layers, num_pages, h_kv, 8, page_size)), dtype=jnp.bfloat16
    )
    vs = jnp.asarray(
        rng.uniform(0.01, 0.4, (n_layers, num_pages, h_kv, 8, page_size)), dtype=jnp.bfloat16
    )

    k_float = jnp.asarray(rng.normal(0.0, 2.0, (n_layers, t_tok, h_kv, head_dim)), dtype=jnp.bfloat16)
    v_float = jnp.asarray(rng.normal(0.0, 2.0, (n_layers, t_tok, h_kv, head_dim)), dtype=jnp.bfloat16)
    kq, ksc, vq, vsc = quantize_kv_tokens(k_float, v_float, dtype=kv_dtype)

    # Includes: same 8-row tile (offs 3 & 4), duplicate valid (page 2, off 3), trailing invalid
    # duplicate at (page 2, off 3), and invalid entry at (page 4, off 127).
    phys_pages = jnp.array([2, 2, 2, 2, 0, 4, 5], dtype=jnp.int32)
    page_offsets = jnp.array([3, 4, 3, 3, 0, 127, 126], dtype=jnp.int32)
    valid_mask = jnp.array([True, True, True, False, True, False, True], dtype=jnp.bool_)

    got_p = update_global_kv_pages_v3(
        kp, vp, ks, vs, kq, vq, phys_pages, page_offsets, valid_mask,
        k_new_sc=ksc, v_new_sc=vsc, interpret=True,
    )
    got_j = update_global_kv_pages_v3(
        kp, vp, ks, vs, kq, vq, phys_pages, page_offsets, valid_mask,
        k_new_sc=ksc, v_new_sc=vsc, use_pallas=False,
    )
    for a_p, a_j in zip(got_p, got_j):
        np.testing.assert_array_equal(
            np.asarray(a_p, dtype=np.float32), np.asarray(a_j, dtype=np.float32)
        )

    # Verify scale rows 1..7 are 100% untouched, invalid (4, 127) untouched, and duplicate (2, 3) = t=2!
    np.testing.assert_array_equal(np.asarray(got_p[2][:, :, :, 1:, :]), np.asarray(ks[:, :, :, 1:, :]))
    np.testing.assert_array_equal(
        np.asarray(got_p[0][:, 4, :, 127, :], dtype=np.int32),
        np.asarray(kp[:, 4, :, 127, :], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        np.asarray(got_p[0][:, 2, :, 3, :], dtype=np.int32),
        np.asarray(kq[:, 2, :, :], dtype=np.int32),
    )

    # Verify 4D auto-quantizing path matches `scatter_global_kv_pages` on distinct valid indices.
    distinct_pp = jnp.array([0, 1, 3, 5], dtype=jnp.int32)
    distinct_po = jnp.array([0, 7, 64, 127], dtype=jnp.int32)
    distinct_vm = jnp.array([True, False, True, True], dtype=jnp.bool_)
    ref_4d = scatter_global_kv_pages(
        kp[0], vp[0], ks[0], vs[0], k_float[0, :4], v_float[0, :4],
        distinct_pp, distinct_po, distinct_vm,
    )
    got_4d = update_global_kv_pages_v3(
        kp[0], vp[0], ks[0], vs[0], k_float[0, :4], v_float[0, :4],
        distinct_pp, distinct_po, distinct_vm, interpret=True,
    )
    for g4, r4 in zip(got_4d, ref_4d):
        np.testing.assert_array_equal(
            np.asarray(g4, dtype=np.float32), np.asarray(r4, dtype=np.float32)
        )

    res = check_interpret(
        lambda kp_, vp_, ks_, vs_, kq_, vq_, ksc_, vsc_, pp_, po_, vm_: update_global_kv_pages_v3(
            kp_, vp_, ks_, vs_, kq_, vq_, pp_, po_, vm_, k_new_sc=ksc_, v_new_sc=vsc_
        ),
        lambda kp_, vp_, ks_, vs_, kq_, vq_, ksc_, vsc_, pp_, po_, vm_: update_global_kv_pages_jax_v3(
            kp_, vp_, ks_, vs_, kq_, vq_, pp_, po_, vm_, k_new_sc=ksc_, v_new_sc=vsc_
        ),
        (kp, vp, ks, vs, kq, vq, ksc, vsc, phys_pages, page_offsets, valid_mask),
        rtol=0.0,
        atol=0.0,
        detect_races=True,
    )
    assert res.passed, res.summary()


# ===========================================================================
# 4. $0 Real Mosaic TPU `v5p` AOT Compilation & Zero-Pool-Copy Verification
# ===========================================================================
def test_v5p_mosaic_aot_router_and_inplace_pool_updaters():
    try:
        from jax.experimental import topologies

        topologies.get_topology_desc(platform="tpu", topology_name="v5p:1x1x1", chips_per_host_bounds=(1, 1, 1), num_slices=1)
    except RuntimeError as exc:
        if "TPU support not installed" in str(exc):
            pytest.skip("Requires libtpu / JAX TPU topology support")
        raise
    # 1. Router across all target token buckets T in {1, 8, 16, 64, 192}
    for t_tok in (1, 8, 16, 64, 192):
        aot_r = check_aot(
            lambda l, b, v: router_sigmoid_topk_v3(l, b, v, route_scale=8.0),
            (
                jax.ShapeDtypeStruct((t_tok, N_ROUTED_EXPERTS), jnp.bfloat16),
                jax.ShapeDtypeStruct((N_ROUTED_EXPERTS,), jnp.float32),
                jax.ShapeDtypeStruct((t_tok,), jnp.bool_),
            ),
            target="v5p",
        )
        assert aot_r.generated_code_bytes > 0
        print(f"[v5p AOT router T={t_tok}] {aot_r.summary()}")

    # 2. General 2D & 4D aliased `pallas_scatter_slots_v3` -> exact 0 B temp!
    aot_2d = check_aot(
        jax.jit(lambda p, s, v, m: pallas_scatter_slots_v3(p, s, v, m), donate_argnums=(0,)),
        (
            jax.ShapeDtypeStruct((64, HIDDEN_SIZE), jnp.bfloat16),
            jax.ShapeDtypeStruct((8,), jnp.int32),
            jax.ShapeDtypeStruct((8, HIDDEN_SIZE), jnp.bfloat16),
            jax.ShapeDtypeStruct((8,), jnp.bool_),
        ),
        target="v5p",
    )
    assert aot_2d.generated_code_bytes > 0
    assert aot_2d.temp_bytes == 0
    print(f"[v5p AOT scatter_slots 2D] {aot_2d.summary()}")

    # 3. Full 48-layer Inkling 2 Small tile-aligned ShortConv pool `(48, 64, 4, 4608)` -> 0 B temp!
    conv_pool_bytes = 48 * 64 * 4 * HIDDEN_SIZE * 2
    aot_conv_aligned = check_aot(
        jax.jit(lambda p, s, n, v: update_shortconv_slots_v3(p, s, n, v), donate_argnums=(0,)),
        (
            jax.ShapeDtypeStruct((48, 64, 4, HIDDEN_SIZE), jnp.bfloat16),
            jax.ShapeDtypeStruct((8,), jnp.int32),
            jax.ShapeDtypeStruct((48, 8, 4, HIDDEN_SIZE), jnp.bfloat16),
            jax.ShapeDtypeStruct((8,), jnp.bool_),
        ),
        target="v5p",
    )
    assert aot_conv_aligned.generated_code_bytes > 0
    assert aot_conv_aligned.temp_bytes == 0
    print(f"[v5p AOT shortconv W=4 aligned (pool={conv_pool_bytes // 1024**2} MiB)] {aot_conv_aligned.summary()}")

    # Verify O(B) capacity-independence on DSpark verify-8 window (`temp_bytes` invariant in `max_slots`!)
    aot_conv_spec_64 = check_aot(
        jax.jit(
            lambda p, s, win, v, acc: update_shortconv_slots_v3(p, s, win, v, n_accepts=acc),
            donate_argnums=(0,),
        ),
        (
            jax.ShapeDtypeStruct((48, 64, 4, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((8,), jnp.int32),
            jax.ShapeDtypeStruct((48, 8, 11, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((8,), jnp.bool_),
            jax.ShapeDtypeStruct((8,), jnp.int32),
        ),
        target="v5p",
    )
    aot_conv_spec_256 = check_aot(
        jax.jit(
            lambda p, s, win, v, acc: update_shortconv_slots_v3(p, s, win, v, n_accepts=acc),
            donate_argnums=(0,),
        ),
        (
            jax.ShapeDtypeStruct((48, 256, 4, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((8,), jnp.int32),
            jax.ShapeDtypeStruct((48, 8, 11, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((8,), jnp.bool_),
            jax.ShapeDtypeStruct((8,), jnp.int32),
        ),
        target="v5p",
    )
    assert aot_conv_spec_64.generated_code_bytes > 0
    assert aot_conv_spec_256.temp_bytes == aot_conv_spec_64.temp_bytes
    assert aot_conv_spec_256.temp_bytes < aot_conv_spec_256.output_bytes // 6
    print(f"[v5p AOT shortconv verify-8 n_accepts (S=256)] {aot_conv_spec_256.summary()}")

    # 4. Full 40-layer SWA 1024-token ring + `swa_ring_pos` -> temp < 1% of 681 MiB pool!
    aot_swa = check_aot(
        jax.jit(
            lambda kr, vr, ks, vs, kq, vq, ksc, vsc, s, qp, vm, rp: update_swa_ring_v3(
                kr, vr, ks, vs, kq, vq, ksc, vsc, s, qp, vm, swa_ring_pos=rp
            ),
            donate_argnums=(0, 1, 2, 3, 11),
        ),
        (
            jax.ShapeDtypeStruct((40, 32, 2, 1024, 128), jnp.int8),
            jax.ShapeDtypeStruct((40, 32, 2, 1024, 128), jnp.int8),
            jax.ShapeDtypeStruct((40, 32, 2, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((40, 32, 2, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((40, 4, 2, 8, 128), jnp.int8),
            jax.ShapeDtypeStruct((40, 4, 2, 8, 128), jnp.int8),
            jax.ShapeDtypeStruct((40, 4, 2, 8), jnp.bfloat16),
            jax.ShapeDtypeStruct((40, 4, 2, 8), jnp.bfloat16),
            jax.ShapeDtypeStruct((4,), jnp.int32),
            jax.ShapeDtypeStruct((4, 8), jnp.int32),
            jax.ShapeDtypeStruct((4, 8), jnp.bool_),
            jax.ShapeDtypeStruct((32, 1024), jnp.int32),
        ),
        target="v5p",
    )
    assert aot_swa.generated_code_bytes > 0
    assert aot_swa.temp_bytes < aot_swa.output_bytes // 100
    print(f"[v5p AOT swa_ring 40L] {aot_swa.summary()}")

    # 5. Full 8-layer Global KV pages (`int8` & `int4`) -> temp < 1% of pool!
    for dt in (jnp.int8, jnp.int4):
        aot_gkv = check_aot(
            jax.jit(
                lambda kp, vp, ks, vs, kq, vq, ksc, vsc, pp, po, vm: update_global_kv_pages_v3(
                    kp, vp, ks, vs, kq, vq, pp, po, vm, k_new_sc=ksc, v_new_sc=vsc
                ),
                donate_argnums=(0, 1, 2, 3),
            ),
            (
                jax.ShapeDtypeStruct((8, 64, 2, 1024, 128), dt),
                jax.ShapeDtypeStruct((8, 64, 2, 1024, 128), dt),
                jax.ShapeDtypeStruct((8, 64, 2, 8, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((8, 64, 2, 8, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((8, 32, 2, 128), dt),
                jax.ShapeDtypeStruct((8, 32, 2, 128), dt),
                jax.ShapeDtypeStruct((8, 32, 2), jnp.bfloat16),
                jax.ShapeDtypeStruct((8, 32, 2), jnp.bfloat16),
                jax.ShapeDtypeStruct((4, 8), jnp.int32),
                jax.ShapeDtypeStruct((4, 8), jnp.int32),
                jax.ShapeDtypeStruct((4, 8), jnp.bool_),
            ),
            target="v5p",
        )
        assert aot_gkv.generated_code_bytes > 0
        assert aot_gkv.temp_bytes < aot_gkv.output_bytes // 100
        print(f"[v5p AOT global_kv 8L {dt}] {aot_gkv.summary()}")
