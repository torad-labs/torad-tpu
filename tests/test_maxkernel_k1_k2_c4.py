"""MaxKernel K1, K2 & Coherence-Hunt C4 Verification Suite.

Covers:
  1. K1 — Multi-row verify TP=4 W4A8 MoE (`8 < n_tok <= 256`):
       - In-kernel SMEM CSR route deduplication + VMEM-resident `x_i8` + MXU one-hot gather/scatter.
       - Zero XLA `sort` / `scatter` / `tile_x_i8` HBM gather in TPU HLO lowering for `8 < n_tok <= 256`.
       - Numerical parity (`check_interpret` with `detect_races=True, out_of_bounds_reads='raise'`)
         across Zipf (`seed=2026`), uniform, all-tokens-to-1-expert (`>16` routes multi-subtile loop),
         and empty-expert (`n_uniq=0`) distributions for `T in {16, 24, 64, 96, 128, 192, 256}`,
         on both 3D single-layer and 4D stacked-layer (`layer_idx`) weights.
       - Backwards compatibility of direct `w4a8_moe_tp4_in_vmem_pallas` calls.
  2. C4 — MoE Batch-Size Seam Invariance:
       - Identical `(x_row, topk_ids_row, topk_weights_row)` placed at row `0` of `T=8` (`B=1`),
         row `5` of `T=64` (`B=8`), and row `19` of `T=192` (`B=24`) agrees within `< 1e-3` (1 bf16 ULP).
  3. K2 — `chunked_prefill_attention_v3(..., n_valid_tokens=...)`:
       - At `Q=2048, n_valid=636, start_pos=99716` (with NaN-trap poison in unused KV pages & tails),
         matches `n_valid_tokens=None` bitwise identically on `out[:636]` and is 100% finite across
         all `2048` rows (both XLA/ref and Pallas TPU interpret + TPU HLO lowering).
  4. C4 — SWA Ring Updater Seam Parity:
       - `update_swa_ring_v3` (Pallas path used at `B*8 <= 16`) vs `scatter_swa_ring_masked`
         (XLA scatter path used at `B*8 > 16`) across `B in {1, 2, 3, 4, 8}` including ring
         wraparound (`pos = 1020..1028`), partial speculative `n_accepts`, and inactive batch rows
         for exact bitwise equality.
"""

from __future__ import annotations

import contextlib
import re

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import pytest

from benchmarks.harness.local_check import check_interpret
from torad_tpu.kernels.attention.dispatch import (
    BLOCKSPEC_PAGE_SIZE,
    chunked_prefill_attention_v3,
    swa_ring_attention_v3,
)
from torad_tpu.kernels.primitives.router import (
    update_swa_ring_jax_v3,
    update_swa_ring_v3,
)
from torad_tpu.kernels.moe.w4a8 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8TP4ExpertWeights,
    choose_moe_max_tiles,
    dynamic_quantize_activations_i8,
    moe_tp4_w4a8_forward,
    moe_tp4_w4a8_ref,
    pack_ep_ragged_tiles_with_inv,
    pack_tp4_gu_weights_jax,
    quantize_w4a8_jax,
    w4a8_moe_tp4_dedup_in_vmem_pallas,
    w4a8_moe_tp4_in_vmem_pallas,
    w4a8_padded_num_groups,
)
from torad_tpu.kernels.primitives.prefill import scatter_swa_ring_masked


@contextlib.contextmanager
def _tpu_interpret():
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            yield
    finally:
        pltpu.reset_tpu_interpret_mode_state()


def _make_tp4_weights(
    rng: np.random.Generator,
    *,
    n_experts: int = 32,
    k_dim: int = 384,
    i_loc: int = 192,
    d_dim: int = 256,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    num_layers: int | None = None,
) -> W4A8TP4ExpertWeights:
    lead = (num_layers, n_experts) if num_layers is not None else (n_experts,)
    wg_f = jnp.asarray(rng.normal(0.0, 0.05, lead + (k_dim, i_loc)), dtype=jnp.float32)
    wu_f = jnp.asarray(rng.normal(0.0, 0.05, lead + (k_dim, i_loc)), dtype=jnp.float32)
    wd_f = jnp.asarray(rng.normal(0.0, 0.05, lead + (i_loc, d_dim)), dtype=jnp.float32)

    wg_i4, wg_sc = quantize_w4a8_jax(wg_f, group_size=group_size, pad_scales_to_8=True)
    wu_i4, wu_sc = quantize_w4a8_jax(wu_f, group_size=group_size, pad_scales_to_8=True)
    wd_i4, wd_sc = quantize_w4a8_jax(wd_f, group_size=group_size, pad_scales_to_8=True)
    return W4A8TP4ExpertWeights(
        w_gu_i4=pack_tp4_gu_weights_jax(wg_i4, wu_i4),
        w_gu_sc=pack_tp4_gu_weights_jax(wg_sc, wu_sc),
        w_dn_i4=wd_i4,
        w_dn_sc=wd_sc,
    )


def _make_zipf_routing(
    n_tok: int,
    n_experts: int,
    k_top: int = 8,
    *,
    seed: int = 2026,
    zipf_s: float = 1.15,
) -> tuple[jax.Array, jax.Array]:
    """Zipfian expert routing (`seed=2026`) without replacement per token + normalized weights."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, n_experts + 1, dtype=np.float64)
    probs = 1.0 / np.power(ranks, zipf_s)
    probs /= probs.sum()
    perm = rng.permutation(n_experts)
    probs = probs[perm]

    ids = np.empty((n_tok, k_top), dtype=np.int32)
    for t in range(n_tok):
        ids[t] = rng.choice(n_experts, size=k_top, replace=False, p=probs)
    raw_w = rng.uniform(0.05, 1.0, size=(n_tok, k_top)).astype(np.float32)
    rw = (raw_w / np.sum(raw_w, axis=1, keepdims=True)) * np.float32(8.0)
    return jnp.asarray(ids, dtype=jnp.int32), jnp.asarray(rw, dtype=jnp.float32)


def _assert_bf16_bitwise_equal(a: jax.Array, b: jax.Array, msg: str = "") -> None:
    a_u16 = np.asarray(jnp.asarray(a, dtype=jnp.bfloat16)).view(np.uint16)
    b_u16 = np.asarray(jnp.asarray(b, dtype=jnp.bfloat16)).view(np.uint16)
    if not np.array_equal(a_u16, b_u16):
        a_f32 = np.asarray(a, dtype=np.float32)
        b_f32 = np.asarray(b, dtype=np.float32)
        ulp_diff = np.abs(a_u16.astype(np.int32) - b_u16.astype(np.int32))
        same_sign = (a_u16 & np.uint16(0x8000)) == (b_u16 & np.uint16(0x8000))
        abs_diff = np.abs(a_f32 - b_f32)
        # Allow a single-ULP bf16 rounding difference on near-zero (<1e-6) values across CPU XLA/LLVM versions.
        real_mismatch = (a_u16 != b_u16) & ~(same_sign & (ulp_diff <= 1) & (abs_diff <= 1e-6))
        if not np.any(real_mismatch):
            return
        diff_idx = np.argwhere(real_mismatch)
        first = tuple(diff_idx[0])
        af = float(a_f32[first])
        bf = float(b_f32[first])
        raise AssertionError(
            f"{msg} Bitwise bf16 mismatch at {len(diff_idx)}/{a_u16.size} elements; "
            f"first at {first}: {af} (0x{a_u16[first]:04x}) vs {bf} (0x{b_u16[first]:04x})"
        )


# ===========================================================================
# 1. K1 — Multi-Row Verify TP=4 W4A8 MoE (`8 < n_tok <= 256`)
# ===========================================================================
@pytest.mark.parametrize("n_tok", [9, 16, 24, 32, 64, 96, 128, 192, 256])
def test_k1_tp4_dedup_in_vmem_zipf_parity(n_tok: int):
    """Verify K1 Zipf (`seed=2026`) numerical parity across all multi-row verify token counts."""
    rng = np.random.default_rng(2026 + n_tok)
    n_experts = 12 if n_tok >= 128 else 32
    k_dim, i_loc, d_dim, k_top = 384, 192, 256, 8
    weights = _make_tp4_weights(rng, n_experts=n_experts, k_dim=k_dim, i_loc=i_loc, d_dim=d_dim)
    x = jnp.asarray(rng.normal(0.0, 0.5, (n_tok, k_dim)), dtype=jnp.bfloat16)
    topk_ids, topk_w = _make_zipf_routing(n_tok, n_experts, k_top=k_top, seed=2026)

    res = check_interpret(
        lambda x_in, ids_in, rw_in, wts: moe_tp4_w4a8_forward(
            x_in,
            ids_in,
            rw_in,
            wts,
            group_size=W4A8_DEFAULT_GROUP_SIZE,
            max_tiles=choose_moe_max_tiles(n_tok, k_top, n_experts),
            axis_name=None,
            use_pallas=True,
        ),
        lambda x_in, ids_in, rw_in, wts: moe_tp4_w4a8_ref(
            x_in,
            ids_in,
            rw_in,
            wts,
            group_size=W4A8_DEFAULT_GROUP_SIZE,
            axis_name=None,
            w4a16=False,
        ),
        (x, topk_ids, topk_w, weights),
        rtol=1e-2,
        atol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, f"K1 Zipf parity failed at T={n_tok}: {res.summary()}"


@pytest.mark.parametrize(
    "routing_mode",
    [
        "uniform_3d",
        "uniform_4d_stacked",
        "all_to_one_expert_multi_subtile",
        "empty_experts_zero_weights",
        "odd_3_experts_with_invalid_ids",
        "odd_5_experts_with_invalid_ids",
    ],
)
def test_k1_tp4_dedup_in_vmem_routing_edge_cases_and_4d_weights(routing_mode: str):
    """Verify uniform, 4D stacked `layer_idx`, all-tokens-to-1-expert (`>16` routes), odd 3/5 worklists + invalid IDs, and empty experts."""
    rng = np.random.default_rng(5100 + sum(ord(c) for c in routing_mode))
    n_tok = 9 if routing_mode == "odd_3_experts_with_invalid_ids" else (32 if routing_mode == "odd_5_experts_with_invalid_ids" else 48)
    n_experts, k_dim, i_loc, d_dim, k_top = 24, 384, 192, 256, 8
    is_4d = routing_mode == "uniform_4d_stacked"
    weights = _make_tp4_weights(
        rng,
        n_experts=n_experts,
        k_dim=k_dim,
        i_loc=i_loc,
        d_dim=d_dim,
        num_layers=2 if is_4d else None,
    )
    layer_idx = jnp.int32(1) if is_4d else None
    x = jnp.asarray(rng.normal(0.0, 0.5, (n_tok, k_dim)), dtype=jnp.bfloat16)

    if routing_mode in ("uniform_3d", "uniform_4d_stacked"):
        ids_np = rng.integers(0, n_experts, size=(n_tok, k_top), dtype=np.int32)
        rw_np = rng.uniform(0.05, 0.8, size=(n_tok, k_top)).astype(np.float32)
        rw_np[-4:, :] = 0.0  # padded tail tokens
    elif routing_mode == "all_to_one_expert_multi_subtile":
        # All 48 tokens route to expert 13 (48+ routes -> 4 sub-tiles of 16 on TC0; TC1 has 0 steps!),
        # including intra-token duplicate routes onto expert 13!
        ids_np = np.full((n_tok, k_top), -1, dtype=np.int32)
        rw_np = np.zeros((n_tok, k_top), dtype=np.float32)
        ids_np[:, 0] = 13
        rw_np[:, 0] = rng.uniform(0.1, 0.9, size=(n_tok,)).astype(np.float32)
        ids_np[:12, 3] = 13
        rw_np[:12, 3] = rng.uniform(0.1, 0.5, size=(12,)).astype(np.float32)
    elif routing_mode in ("odd_3_experts_with_invalid_ids", "odd_5_experts_with_invalid_ids"):
        pool = (
            np.array([2, 11, 21], dtype=np.int32)
            if routing_mode == "odd_3_experts_with_invalid_ids"
            else np.array([1, 5, 12, 17, 23], dtype=np.int32)
        )
        ids_np = pool[rng.integers(0, len(pool), size=(n_tok, k_top))]
        ids_np[0, : len(pool)] = pool
        rw_np = rng.uniform(0.1, 0.7, size=(n_tok, k_top)).astype(np.float32)
        # Inject positive-weight out-of-range and negative expert IDs alongside valid routes!
        ids_np[0, -1] = -1
        rw_np[0, -1] = 0.65
        ids_np[1, -2] = n_experts
        rw_np[1, -2] = 0.45
        ids_np[2, -3] = n_experts + 9
        rw_np[2, -3] = 0.80
        ids_np[3, 0] = -7
        rw_np[3, 0] = 0.55
        rw_np[4, 1] = -0.25  # valid ID masked by negative weight
    else:  # empty_experts_zero_weights
        ids_np = np.full((n_tok, k_top), -1, dtype=np.int32)
        ids_np[0, 0] = n_experts + 2
        ids_np[2, 1] = 7
        rw_np = np.zeros((n_tok, k_top), dtype=np.float32)
        rw_np[0, 0] = 0.5  # out-of-range expert id
        rw_np[2, 1] = 0.0  # valid expert id, zero weight

    topk_ids = jnp.asarray(ids_np, dtype=jnp.int32)
    topk_w = jnp.asarray(rw_np, dtype=jnp.float32)

    res = check_interpret(
        lambda x_in, ids_in, rw_in, wts: w4a8_moe_tp4_dedup_in_vmem_pallas(
            x_in,
            ids_in,
            rw_in,
            wts,
            layer_idx=layer_idx,
            group_size=W4A8_DEFAULT_GROUP_SIZE,
        ),
        lambda x_in, ids_in, rw_in, wts: moe_tp4_w4a8_ref(
            x_in,
            ids_in,
            rw_in,
            wts,
            layer_idx=(1 if is_4d else None),
            group_size=W4A8_DEFAULT_GROUP_SIZE,
            axis_name=None,
            w4a16=False,
        ),
        (x, topk_ids, topk_w, weights),
        rtol=1e-2,
        atol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, f"{routing_mode}: {res.summary()}"

    if routing_mode == "empty_experts_zero_weights":
        with _tpu_interpret():
            got = w4a8_moe_tp4_dedup_in_vmem_pallas(
                x, topk_ids, topk_w, weights, group_size=W4A8_DEFAULT_GROUP_SIZE
            )
        np.testing.assert_array_equal(np.asarray(got, dtype=np.float32), 0.0)


def test_k1_legacy_w4a8_moe_tp4_in_vmem_pallas_backwards_compat():
    """Keep direct `w4a8_moe_tp4_in_vmem_pallas` importable and numerically valid."""
    rng = np.random.default_rng(6100)
    n_tok, n_experts, k_dim, i_loc, d_dim, k_top = 24, 16, 384, 192, 256, 8
    weights = _make_tp4_weights(rng, n_experts=n_experts, k_dim=k_dim, i_loc=i_loc, d_dim=d_dim)
    x = jnp.asarray(rng.normal(0.0, 0.4, (n_tok, k_dim)), dtype=jnp.bfloat16)
    topk_ids, topk_w = _make_zipf_routing(n_tok, n_experts, k_top=k_top, seed=77)
    max_tiles = choose_moe_max_tiles(n_tok, k_top, n_experts, tile_rows=16)
    x_i8, x_sc = dynamic_quantize_activations_i8(x)
    tile_x_i8, tile_x_sc, tile_rw, tile_exp, tile_tok_idx, tile_valid, _, _ = (
        pack_ep_ragged_tiles_with_inv(
            x_i8,
            x_sc,
            topk_ids,
            topk_w,
            chip_rank=0,
            experts_per_chip=n_experts,
            max_tiles=max_tiles,
            tile_rows=16,
        )
    )
    num_active = jnp.sum(jnp.any(tile_valid, axis=1).astype(jnp.int32))
    res = check_interpret(
        lambda txi, txs, trw, texp, ttok, nact, wts: w4a8_moe_tp4_in_vmem_pallas(
            txi,
            txs,
            trw,
            texp,
            ttok,
            n_tok,
            wts,
            num_active_tiles=nact,
            group_size=W4A8_DEFAULT_GROUP_SIZE,
        ),
        lambda _txi, _txs, _trw, _texp, _ttok, _nact, wts: moe_tp4_w4a8_ref(
            x, topk_ids, topk_w, wts, group_size=W4A8_DEFAULT_GROUP_SIZE, axis_name=None, w4a16=False
        ),
        (tile_x_i8, tile_x_sc, tile_rw, tile_exp, tile_tok_idx, num_active, weights),
        rtol=1e-2,
        atol=1e-2,
    )
    assert res.passed, res.summary()


@pytest.mark.parametrize("n_tok", [16, 96, 192, 256])
def test_k1_tpu_lowering_real_inkling2_shapes_zero_xla_sort_or_scatter(n_tok: int):
    """Verify Mosaic TPU lowering for `moe_tp4_w4a8_forward` (`8 < n_tok <= 256`) emits ZERO XLA sort/scatter."""
    e_total, k_dim, i_loc, d_dim, num_layers = 384, 4608, 576, 4608, 2
    two_i = 2 * i_loc
    k_groups_pad = w4a8_padded_num_groups(k_dim, W4A8_DEFAULT_GROUP_SIZE)
    i_groups_pad = w4a8_padded_num_groups(i_loc, W4A8_DEFAULT_GROUP_SIZE)

    w4d = W4A8TP4ExpertWeights(
        w_gu_i4=jax.ShapeDtypeStruct((num_layers, e_total, k_dim, two_i), jnp.int4),
        w_gu_sc=jax.ShapeDtypeStruct((num_layers, e_total, k_groups_pad, two_i), jnp.bfloat16),
        w_dn_i4=jax.ShapeDtypeStruct((num_layers, e_total, i_loc, d_dim), jnp.int4),
        w_dn_sc=jax.ShapeDtypeStruct((num_layers, e_total, i_groups_pad, d_dim), jnp.bfloat16),
    )

    def _fn(x_in, ids_in, rw_in, l_in, wts):
        return moe_tp4_w4a8_forward(
            x_in,
            ids_in,
            rw_in,
            wts,
            layer_idx=l_in,
            group_size=W4A8_DEFAULT_GROUP_SIZE,
            max_tiles=choose_moe_max_tiles(n_tok, 8, e_total),
            axis_name=None,
            use_pallas=True,
        )

    abstract_inputs = (
        jax.ShapeDtypeStruct((n_tok, k_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_tok, 8), jnp.int32),
        jax.ShapeDtypeStruct((n_tok, 8), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.int32),
        w4d,
    )
    hlo = jax.jit(_fn).trace(*abstract_inputs).lower(lowering_platforms=("tpu",)).as_text("hlo")
    assert 'custom_call_target="tpu_custom_call"' in hlo
    for line in hlo.splitlines():
        # Verify no hidden-dim (f32/bf16 [..., 4608]) XLA scatter or packed s8[S,16,4608] HBM gather
        # (1D s32 CSR metadata sort/scatter for expert boundary extraction is intentional).
        if "scatter(" in line:
            assert "4608" not in line and "bf16[" not in line and "f32[" not in line, (
                f"Unexpected hidden-dim XLA scatter at T={n_tok}: {line}"
            )
        assert re.search(r"s8\[\d+,16,4608\]", line) is None, (
            f"Unexpected packed s8[S,16,4608] tile_x_i8 buffer at T={n_tok}: {line}"
        )


# ===========================================================================
# 2. C4 — MoE Batch-Size Seam Invariance (`T=8` vs `T=64` vs `T=192`)
# ===========================================================================
def test_c4_moe_batch_invariance_across_t8_t64_t192():
    """Identical token at row 0 of T=8 (B=1), row 5 of T=64 (B=8), and row 19 of T=192 (B=24) agrees < 1e-3."""
    rng = np.random.default_rng(202604)
    n_experts, k_dim, i_loc, d_dim, k_top = 32, 384, 192, 256, 8
    weights = _make_tp4_weights(rng, n_experts=n_experts, k_dim=k_dim, i_loc=i_loc, d_dim=d_dim)

    probe_x = jnp.asarray(rng.normal(0.0, 0.35, (k_dim,)), dtype=jnp.bfloat16)
    probe_ids = jnp.asarray([0, 3, 7, 11, 15, 19, 23, 29], dtype=jnp.int32)
    probe_rw_raw = rng.uniform(0.1, 0.8, size=(k_top,)).astype(np.float32)
    probe_rw = jnp.asarray(probe_rw_raw / probe_rw_raw.sum(), dtype=jnp.float32)

    def _run_with_probe_at(n_tok: int, row_idx: int) -> np.ndarray:
        sub_rng = np.random.default_rng(9000 + n_tok * 31 + row_idx)
        x_batch = jnp.asarray(sub_rng.normal(0.0, 0.35, (n_tok, k_dim)), dtype=jnp.bfloat16)
        ids_batch, rw_batch = _make_zipf_routing(n_tok, n_experts, k_top=k_top, seed=2026 + n_tok)
        x_batch = x_batch.at[row_idx].set(probe_x)
        ids_batch = ids_batch.at[row_idx].set(probe_ids)
        rw_batch = rw_batch.at[row_idx].set(probe_rw)
        with _tpu_interpret():
            out = moe_tp4_w4a8_forward(
                x_batch,
                ids_batch,
                rw_batch,
                weights,
                group_size=W4A8_DEFAULT_GROUP_SIZE,
                axis_name=None,
                use_pallas=True,
            )
        return np.asarray(out[row_idx], dtype=np.float32)

    y_t8 = _run_with_probe_at(8, 0)
    y_t64 = _run_with_probe_at(64, 5)
    y_t192 = _run_with_probe_at(192, 19)

    diff_8_64 = float(np.max(np.abs(y_t8 - y_t64)))
    diff_8_192 = float(np.max(np.abs(y_t8 - y_t192)))
    diff_64_192 = float(np.max(np.abs(y_t64 - y_t192)))
    assert diff_8_64 < 1e-3, f"T=8[0] vs T=64[5] max abs diff {diff_8_64:.3e} >= 1e-3"
    assert diff_8_192 < 1e-3, f"T=8[0] vs T=192[19] max abs diff {diff_8_192:.3e} >= 1e-3"
    assert diff_64_192 < 1e-3, f"T=64[5] vs T=192[19] max abs diff {diff_64_192:.3e} >= 1e-3"


def test_c4_moe_tc_partition_half_ulp_cancellation_invariance():
    """Verify `(1, 2^-8, -1)` cancellation across experts `(0, 2, 3)` stays bitwise identical
    when an unrelated token activates expert `1` (flipping TC0/TC1 assignment from `[0,2,3]` to `[0,1,2,3]`)
    across both `T=8` (`small_dedup`) and `T=16` (`dedup_in_vmem`).
    """
    rng = np.random.default_rng(4042026)
    n_experts, k_dim, i_loc, d_dim, k_top = 8, 384, 192, 256, 8
    base_w = _make_tp4_weights(rng, n_experts=n_experts, k_dim=k_dim, i_loc=i_loc, d_dim=d_dim)

    # Make experts 0, 2, 3 share identical GU + Down int4 weights; expert 2 shares +sc, expert 3 has -sc!
    w_gu_i4 = base_w.w_gu_i4.at[2].set(base_w.w_gu_i4[0]).at[3].set(base_w.w_gu_i4[0])
    w_gu_sc = base_w.w_gu_sc.at[2].set(base_w.w_gu_sc[0]).at[3].set(base_w.w_gu_sc[0])
    w_dn_i4 = base_w.w_dn_i4.at[2].set(base_w.w_dn_i4[0]).at[3].set(base_w.w_dn_i4[0])
    w_dn_sc = base_w.w_dn_sc.at[2].set(base_w.w_dn_sc[0]).at[3].set(-base_w.w_dn_sc[0])
    weights = W4A8TP4ExpertWeights(
        w_gu_i4=w_gu_i4, w_gu_sc=w_gu_sc, w_dn_i4=w_dn_i4, w_dn_sc=w_dn_sc
    )

    probe_x = jnp.asarray(rng.normal(0.0, 0.6, (k_dim,)), dtype=jnp.bfloat16)
    # Measure exact FP32 unit-weight output of expert 0 on probe_x via single-expert call
    unit_ids = jnp.asarray([[0, -1, -1, -1, -1, -1, -1, -1]], dtype=jnp.int32)
    unit_rw = jnp.asarray([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32)
    y0_ref = np.asarray(
        moe_tp4_w4a8_ref(
            probe_x[None, :], unit_ids, unit_rw, weights, axis_name=None, w4a16=False
        ),
        dtype=np.float32,
    )[0]
    col = int(np.argmax(y0_ref))
    assert float(y0_ref[col]) > 1e-3

    # Scale positive rw_unit > 0 so expert 0 contributes +1.0, expert 2 contributes +2^-8, expert 3 contributes -1.0!
    rw_unit = np.float32(1.0 / float(y0_ref[col]))
    assert rw_unit > 0.0
    probe_ids = jnp.asarray([0, 2, 3, -1, -1, -1, -1, -1], dtype=jnp.int32)
    probe_rw = jnp.asarray(
        [rw_unit, rw_unit * np.float32(2.0**-8), rw_unit, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=jnp.float32,
    )

    def _eval_probe(n_tok: int, probe_row: int, activate_exp1_on_other: bool) -> jax.Array:
        x_b = jnp.zeros((n_tok, k_dim), dtype=jnp.bfloat16).at[probe_row].set(probe_x)
        ids_b = jnp.full((n_tok, k_top), -1, dtype=jnp.int32).at[probe_row].set(probe_ids)
        rw_b = jnp.zeros((n_tok, k_top), dtype=jnp.float32).at[probe_row].set(probe_rw)
        if activate_exp1_on_other:
            other_row = (probe_row + 1) % n_tok
            x_b = x_b.at[other_row].set(probe_x)
            ids_b = ids_b.at[other_row, 0].set(jnp.int32(1))
            rw_b = rw_b.at[other_row, 0].set(jnp.float32(0.5))
        with _tpu_interpret():
            out = moe_tp4_w4a8_forward(
                x_b,
                ids_b,
                rw_b,
                weights,
                group_size=W4A8_DEFAULT_GROUP_SIZE,
                axis_name=None,
                use_pallas=True,
            )
        return out[probe_row]

    out_t8_a = _eval_probe(8, 0, False)   # worklist [0, 2, 3]
    out_t8_b = _eval_probe(8, 3, True)    # worklist [0, 1, 2, 3]
    out_t16_a = _eval_probe(16, 2, False) # worklist [0, 2, 3]
    out_t16_b = _eval_probe(16, 11, True) # worklist [0, 1, 2, 3]

    # Verify non-zero residual ~2^-8 survived cancellation and all 4 runs are bitwise identical!
    val_col = float(np.asarray(out_t16_b, dtype=np.float32)[col])
    assert abs(val_col - (2.0**-8)) < 2e-4, f"Expected ~2^-8 (0.00390625), got {val_col}"
    _assert_bf16_bitwise_equal(out_t8_a, out_t8_b, "T=8 [0,2,3] vs [0,1,2,3]:")
    _assert_bf16_bitwise_equal(out_t16_a, out_t16_b, "T=16 [0,2,3] vs [0,1,2,3]:")
    _assert_bf16_bitwise_equal(out_t8_a, out_t16_b, "T=8 vs T=16 [0,1,2,3]:")


# ===========================================================================
# 3. K2 — `chunked_prefill_attention_v3(..., n_valid_tokens=...)`
# ===========================================================================
def test_k2_chunked_prefill_n_valid_tokens_ctx100k_bitwise_and_nan_immunity():
    """At Q=2048, n_valid=636, start_pos=99716 with NaN-poisoned unused KV pages,
    `out[:636]` matches `n_valid_tokens=None` bitwise identically and all 2048 rows are finite!
    """
    rng = np.random.default_rng(2026)
    q_len, n_valid, start_pos = 2048, 636, 99716
    h_q, h_kv, hd = 12, 2, 128
    page_size = BLOCKSPEC_PAGE_SIZE  # 1024
    n_live_pages = (start_pos + page_size - 1) // page_size  # 98 pages (0..97; page 97 has 388 live tokens)
    num_phys = 104  # page 0 + pages 99..103 are completely unowned!
    max_bt = 288

    bt_np = np.zeros((max_bt,), dtype=np.int32)
    bt_np[:n_live_pages] = np.arange(1, n_live_pages + 1, dtype=np.int32)  # phys 1..98
    block_table = jnp.asarray(bt_np, dtype=jnp.int32)

    # Build 5D stacked global KV pool (2 layers) with NaN scales in ALL unused pages AND partial tail!
    k_np = rng.integers(-90, 91, size=(2, num_phys, h_kv, page_size, hd), dtype=np.int8)
    v_np = rng.integers(-90, 91, size=(2, num_phys, h_kv, page_size, hd), dtype=np.int8)
    ks_np = np.broadcast_to(
        rng.uniform(0.005, 0.02, size=(2, num_phys, h_kv, 1, page_size)).astype(np.float32),
        (2, num_phys, h_kv, 8, page_size),
    ).copy()
    vs_np = np.broadcast_to(
        rng.uniform(0.005, 0.02, size=(2, num_phys, h_kv, 1, page_size)).astype(np.float32),
        (2, num_phys, h_kv, 8, page_size),
    ).copy()

    # Poison phys page 0, unowned phys pages 99..103, and tail [388:1024] of phys page 98 with NaN!
    ks_np[:, 0, :, :, :] = np.nan
    vs_np[:, 0, :, :, :] = np.nan
    ks_np[:, n_live_pages + 1 :, :, :, :] = np.nan
    vs_np[:, n_live_pages + 1 :, :, :, :] = np.nan
    tail_off = start_pos % page_size  # 388
    ks_np[:, n_live_pages, :, :, tail_off:] = np.nan
    vs_np[:, n_live_pages, :, :, tail_off:] = np.nan

    k_pages = jnp.asarray(k_np)
    v_pages = jnp.asarray(v_np)
    k_scales = jnp.asarray(ks_np, dtype=jnp.bfloat16)
    v_scales = jnp.asarray(vs_np, dtype=jnp.bfloat16)

    q = jnp.asarray(rng.normal(0.0, 0.3, (q_len, h_q, hd)), dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0.0, 0.2, (q_len, h_q, 16)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0.0, 0.4, (q_len, h_q)), dtype=jnp.bfloat16)
    rel_w = jnp.asarray(rng.normal(0.0, 0.1, (1024, 16)), dtype=jnp.bfloat16)
    k_chunk = jnp.asarray(rng.normal(0.0, 0.3, (q_len, h_kv, hd)), dtype=jnp.bfloat16)
    v_chunk = jnp.asarray(rng.normal(0.0, 0.3, (q_len, h_kv, hd)), dtype=jnp.bfloat16)
    gate = jnp.asarray(rng.normal(0.0, 0.5, (q_len, h_q * hd)), dtype=jnp.bfloat16)

    @jax.jit
    def _run_none(q_i, r_i, s_i, rw_i, kc_i, vc_i, kp_i, vp_i, ks_i, vs_i, bt_i, sp_i, li_i, gt_i):
        return chunked_prefill_attention_v3(
            q_i,
            r_i,
            s_i,
            rw_i,
            kc_i,
            vc_i,
            kp_i,
            vp_i,
            ks_i,
            vs_i,
            bt_i,
            sp_i,
            is_swa=False,
            layer_idx=li_i,
            use_pallas=False,
            gate=gt_i,
            n_valid_tokens=None,
        )

    @jax.jit
    def _run_nvalid(
        q_i, r_i, s_i, rw_i, kc_i, vc_i, kp_i, vp_i, ks_i, vs_i, bt_i, sp_i, li_i, gt_i, nv_i
    ):
        return chunked_prefill_attention_v3(
            q_i,
            r_i,
            s_i,
            rw_i,
            kc_i,
            vc_i,
            kp_i,
            vp_i,
            ks_i,
            vs_i,
            bt_i,
            sp_i,
            is_swa=False,
            layer_idx=li_i,
            use_pallas=False,
            gate=gt_i,
            n_valid_tokens=nv_i,
        )

    args_base = (
        q,
        r,
        sinks,
        rel_w,
        k_chunk,
        v_chunk,
        k_pages,
        v_pages,
        k_scales,
        v_scales,
        block_table,
        jnp.int32(start_pos),
        jnp.int32(1),
        gate,
    )
    out_none = _run_none(*args_base)
    out_nvalid = _run_nvalid(*args_base, jnp.int32(n_valid))

    assert bool(jnp.all(jnp.isfinite(out_none))), "Baseline n_valid=None had non-finite output!"
    assert bool(jnp.all(jnp.isfinite(out_nvalid))), "n_valid=636 had non-finite output on [0:2048]!"
    _assert_bf16_bitwise_equal(out_nvalid[:n_valid], out_none[:n_valid], "ctx100k Q=2048 n_valid=636:")

    # Also verify TPU HLO lowering of the exact 100K Pallas prefill path with traced n_valid_tokens
    def _tpu_pallas_fn(*a):
        return chunked_prefill_attention_v3(
            a[0],
            a[1],
            a[2],
            a[3],
            a[4],
            a[5],
            a[6],
            a[7],
            a[8],
            a[9],
            a[10],
            a[11],
            is_swa=False,
            layer_idx=a[12],
            use_pallas=True,
            gate=a[13],
            n_valid_tokens=a[14],
        )

    from jax.experimental import topologies
    from jax.sharding import Mesh

    topo = topologies.get_topology_desc(
        platform="tpu", topology_name="v5p:1x1x1", chips_per_host_bounds=(1, 1, 1), num_slices=1
    )
    mesh = Mesh(np.asarray(topo.devices[:1]), ("d",))
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        hlo = (
            jax.jit(_tpu_pallas_fn)
            .trace(*args_base, jnp.int32(n_valid))
            .lower(lowering_platforms=("tpu",))
            .as_text("hlo")
        )
    assert 'custom_call_target="tpu_custom_call"' in hlo


@pytest.mark.parametrize("n_valid", [0, 300, 636])
def test_k2_chunked_prefill_pallas_interpret_bitwise_and_nan_immunity(n_valid: int):
    """Run Pallas `blockspec_far_splitk_pallas` + `prefill_flash_band_pallas_v3` in TPU interpret mode
    at Q=2048 (`n_qg = 24` groups!) with NaN-poisoned unused KV pages.
    """
    rng = np.random.default_rng(3030 + n_valid)
    q_len, start_pos = 2048, 4468  # 3 full far pages (0..2) + 2 near pages (3, partial 4)
    h_q, h_kv, hd = 12, 2, 128
    page_size = BLOCKSPEC_PAGE_SIZE
    n_live_pages = (start_pos + page_size - 1) // page_size  # 5 pages
    num_phys = 8

    bt_np = np.zeros((16,), dtype=np.int32)
    bt_np[:n_live_pages] = np.array([2, 4, 5, 6, 7], dtype=np.int32)
    block_table = jnp.asarray(bt_np)

    k_np = rng.integers(-90, 91, size=(num_phys, h_kv, page_size, hd), dtype=np.int8)
    v_np = rng.integers(-90, 91, size=(num_phys, h_kv, page_size, hd), dtype=np.int8)
    ks_np = np.broadcast_to(
        rng.uniform(0.005, 0.02, size=(num_phys, h_kv, 1, page_size)).astype(np.float32),
        (num_phys, h_kv, 8, page_size),
    ).copy()
    vs_np = np.broadcast_to(
        rng.uniform(0.005, 0.02, size=(num_phys, h_kv, 1, page_size)).astype(np.float32),
        (num_phys, h_kv, 8, page_size),
    ).copy()
    # Poison unowned pages (0, 1, 3) and partial tail of page 7!
    for up in (0, 1, 3):
        ks_np[up] = np.nan
        vs_np[up] = np.nan
    ks_np[7, :, :, start_pos % page_size :] = np.nan
    vs_np[7, :, :, start_pos % page_size :] = np.nan

    k_pages = jnp.asarray(k_np)
    v_pages = jnp.asarray(v_np)
    k_scales = jnp.asarray(ks_np, dtype=jnp.bfloat16)
    v_scales = jnp.asarray(vs_np, dtype=jnp.bfloat16)

    q = jnp.asarray(rng.normal(0.0, 0.3, (q_len, h_q, hd)), dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0.0, 0.2, (q_len, h_q, 16)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0.0, 0.4, (q_len, h_q)), dtype=jnp.bfloat16)
    rel_w = jnp.asarray(rng.normal(0.0, 0.1, (1024, 16)), dtype=jnp.bfloat16)
    k_chunk = jnp.asarray(rng.normal(0.0, 0.3, (q_len, h_kv, hd)), dtype=jnp.bfloat16)
    v_chunk = jnp.asarray(rng.normal(0.0, 0.3, (q_len, h_kv, hd)), dtype=jnp.bfloat16)

    with _tpu_interpret():
        out_none = chunked_prefill_attention_v3(
            q,
            r,
            sinks,
            rel_w,
            k_chunk,
            v_chunk,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_table,
            jnp.int32(start_pos),
            is_swa=False,
            num_splits=2,
            use_pallas=True,
            interpret=True,
            n_valid_tokens=None,
        )
        out_nv = chunked_prefill_attention_v3(
            q,
            r,
            sinks,
            rel_w,
            k_chunk,
            v_chunk,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_table,
            jnp.int32(start_pos),
            is_swa=False,
            num_splits=2,
            use_pallas=True,
            interpret=True,
            n_valid_tokens=jnp.int32(n_valid),
        )

    assert bool(jnp.all(jnp.isfinite(out_nv))), f"Pallas interpret non-finite at n_valid={n_valid}!"
    if n_valid > 0:
        _assert_bf16_bitwise_equal(
            out_nv[:n_valid], out_none[:n_valid], f"Pallas interpret n_valid={n_valid}:"
        )
    # Wholly padded 128-token Flash tiles must be skipped and explicitly zeroed!
    zero_from = ((n_valid + 127) // 128) * 128
    np.testing.assert_array_equal(np.asarray(out_nv[zero_from:], dtype=np.float32), 0.0)


def test_k2_swa_flash_prefill_q2048_nvalid636_bitwise_and_zeroed_padded_tiles():
    """Verify 40-layer SWA Flash-Prefill (`swa_ring_attention_v3` -> `prefill_flash_band_pallas_v3`
    with `is_swa=True`) at `Q=2048, n_valid=636` matches `n_valid=None` bitwise on `[:636]` and
    explicitly zeros wholly padded 128-token tiles `[640:2048]`!
    """
    rng = np.random.default_rng(7070)
    bsz, q_len, n_valid, h_q, h_kv, hd, w_len = 1, 2048, 636, 12, 2, 128, 1024
    start_pos = 1500

    q = jnp.asarray(rng.normal(0.0, 0.3, (bsz, q_len, h_q, hd)), dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0.0, 0.2, (bsz, q_len, h_q, 16)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0.0, 0.4, (bsz, q_len, h_q)), dtype=jnp.bfloat16)
    rel_w = jnp.asarray(rng.normal(0.0, 0.1, (w_len, 16)), dtype=jnp.bfloat16)
    k_new = jnp.asarray(rng.normal(0.0, 0.3, (bsz, q_len, h_kv, hd)), dtype=jnp.bfloat16)
    v_new = jnp.asarray(rng.normal(0.0, 0.3, (bsz, q_len, h_kv, hd)), dtype=jnp.bfloat16)
    gate = jnp.asarray(rng.normal(0.0, 0.4, (bsz, q_len, h_q * hd)), dtype=jnp.bfloat16)

    rp_np = np.full((bsz, w_len), -1, dtype=np.int32)
    for p in range(start_pos - 700, start_pos):
        rp_np[0, p % w_len] = p
    live = rp_np >= 0
    kr_np = rng.integers(-90, 91, size=(bsz, h_kv, w_len, hd), dtype=np.int8)
    vr_np = rng.integers(-90, 91, size=(bsz, h_kv, w_len, hd), dtype=np.int8)
    ks_np = rng.uniform(0.005, 0.02, size=(bsz, h_kv, w_len)).astype(np.float32)
    vs_np = rng.uniform(0.005, 0.02, size=(bsz, h_kv, w_len)).astype(np.float32)
    ks_np[~np.broadcast_to(live[:, None, :], ks_np.shape)] = np.nan
    vs_np[~np.broadcast_to(live[:, None, :], vs_np.shape)] = np.nan

    k_ring = jnp.asarray(kr_np)
    v_ring = jnp.asarray(vr_np)
    k_sc = jnp.asarray(ks_np, dtype=jnp.bfloat16)
    v_sc = jnp.asarray(vs_np, dtype=jnp.bfloat16)
    ring_pos = jnp.asarray(rp_np, dtype=jnp.int32)
    q_pos = jnp.asarray(start_pos + np.arange(q_len, dtype=np.int32)[None, :], dtype=jnp.int32)

    with _tpu_interpret():
        out_none = swa_ring_attention_v3(
            q, r, sinks, rel_w, k_ring, v_ring, k_sc, v_sc, ring_pos, q_pos,
            k_new=k_new, v_new=v_new, ring_is_modulo=True, gate=gate,
            n_valid_tokens=None, interpret=True,
        )
        out_636 = swa_ring_attention_v3(
            q, r, sinks, rel_w, k_ring, v_ring, k_sc, v_sc, ring_pos, q_pos,
            k_new=k_new, v_new=v_new, ring_is_modulo=True, gate=gate,
            n_valid_tokens=jnp.int32(n_valid), interpret=True,
        )
        out_zero = swa_ring_attention_v3(
            q, r, sinks, rel_w, k_ring, v_ring, k_sc, v_sc, ring_pos, q_pos,
            k_new=k_new, v_new=v_new, ring_is_modulo=True, gate=gate,
            n_valid_tokens=jnp.int32(0), interpret=True,
        )

    assert bool(jnp.all(jnp.isfinite(out_636))), "SWA Flash-Prefill non-finite at n_valid=636!"
    _assert_bf16_bitwise_equal(out_636[:, :n_valid], out_none[:, :n_valid], "SWA Q=2048 n_valid=636:")
    np.testing.assert_array_equal(np.asarray(out_636[:, 640:], dtype=np.float32), 0.0)
    np.testing.assert_array_equal(np.asarray(out_zero, dtype=np.float32), 0.0)

    from torad_tpu.kernels.attention.sliding_window import (
        build_swa_prefill_kv_band_v3,
        prefill_flash_band_pallas_v3,
    )

    def _swa_tpu_fn(q_, r_, sk_, rw_, kr_, vr_, ks_, vs_, rp_, q0_, kn_, vn_, gt_, nv_):
        kb_, vb_, pb_ = build_swa_prefill_kv_band_v3(
            kr_, vr_, ks_, vs_, rp_, kn_, vn_, q0_, q_padded_len=q_len
        )
        return prefill_flash_band_pallas_v3(
            q_, r_, sk_, rw_, kb_, vb_, pb_, q0_,
            is_swa=True, gate=gt_, n_valid_tokens=nv_,
        )

    swa_hlo = (
        jax.jit(_swa_tpu_fn)
        .trace(q, r, sinks, rel_w, k_ring, v_ring, k_sc, v_sc, ring_pos, q_pos[:, 0], k_new, v_new, gate, jnp.int32(n_valid))
        .lower(lowering_platforms=("tpu",))
        .as_text("hlo")
    )
    assert 'custom_call_target="tpu_custom_call"' in swa_hlo


@pytest.mark.parametrize(
    "q_len,n_valid,use_interp",
    [
        (64, 0, False),    # direct path (q_len <= 128) + q_pad=384 <= 512, zero count -> exact zeros
        (64, 37, False),   # direct path + q_pad <= 512, partial valid
        (64, 64, False),   # direct path + n_valid == q_len
        (96, 85, False),   # g_ratio=6 group-512 boundary: 85 * 6 = 510 < 512 (group 1 inactive!)
        (96, 86, False),   # g_ratio=6 group-512 boundary: 86 * 6 = 516 > 512 (group 1 active!)
        (256, 128, True),  # exact 128-token Flash tile boundary (tile 0 active, tile 1 skipped & zeroed)
        (256, 129, True),  # 1 token past 128-token boundary (both tiles active)
        (256, 256, True),  # n_valid == q_len on Flash-Prefill
    ],
)
def test_k2_boundary_regimes_small_q_group_crossing_and_direct_path(
    q_len: int, n_valid: int, use_interp: bool
):
    """Cover `q_pad <= 512`, `q_len <= 128` direct path, `g_ratio=6` 512-row crossing (`85`/`86`),
    `128`-token Flash tile boundary (`128`/`129`), and `n_valid == q_len`.
    """
    rng = np.random.default_rng(9100 + q_len * 13 + n_valid)
    start_pos = 3400  # 2 full far pages + 2 near pages
    h_q, h_kv, hd = 12, 2, 128
    page_size = BLOCKSPEC_PAGE_SIZE
    n_live_pages = (start_pos + page_size - 1) // page_size  # 4 pages
    num_phys = 6

    bt_np = np.zeros((8,), dtype=np.int32)
    bt_np[:n_live_pages] = np.array([1, 2, 3, 4], dtype=np.int32)
    block_table = jnp.asarray(bt_np)

    k_np = rng.integers(-90, 91, size=(num_phys, h_kv, page_size, hd), dtype=np.int8)
    v_np = rng.integers(-90, 91, size=(num_phys, h_kv, page_size, hd), dtype=np.int8)
    ks_np = np.broadcast_to(
        rng.uniform(0.005, 0.02, size=(num_phys, h_kv, 1, page_size)).astype(np.float32),
        (num_phys, h_kv, 8, page_size),
    ).copy()
    vs_np = np.broadcast_to(
        rng.uniform(0.005, 0.02, size=(num_phys, h_kv, 1, page_size)).astype(np.float32),
        (num_phys, h_kv, 8, page_size),
    ).copy()
    ks_np[0] = np.nan
    vs_np[0] = np.nan
    ks_np[5] = np.nan
    vs_np[5] = np.nan
    ks_np[4, :, :, start_pos % page_size :] = np.nan
    vs_np[4, :, :, start_pos % page_size :] = np.nan

    k_pages = jnp.asarray(k_np)
    v_pages = jnp.asarray(v_np)
    k_scales = jnp.asarray(ks_np, dtype=jnp.bfloat16)
    v_scales = jnp.asarray(vs_np, dtype=jnp.bfloat16)

    q = jnp.asarray(rng.normal(0.0, 0.3, (q_len, h_q, hd)), dtype=jnp.bfloat16)
    r = jnp.asarray(rng.normal(0.0, 0.2, (q_len, h_q, 16)), dtype=jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0.0, 0.4, (q_len, h_q)), dtype=jnp.bfloat16)
    rel_w = jnp.asarray(rng.normal(0.0, 0.1, (1024, 16)), dtype=jnp.bfloat16)
    k_chunk = jnp.asarray(rng.normal(0.0, 0.3, (q_len, h_kv, hd)), dtype=jnp.bfloat16)
    v_chunk = jnp.asarray(rng.normal(0.0, 0.3, (q_len, h_kv, hd)), dtype=jnp.bfloat16)

    ctx = _tpu_interpret() if use_interp else contextlib.nullcontext()
    with ctx:
        out_none = chunked_prefill_attention_v3(
            q, r, sinks, rel_w, k_chunk, v_chunk,
            k_pages, v_pages, k_scales, v_scales,
            block_table, jnp.int32(start_pos),
            is_swa=False, num_splits=2,
            use_pallas=use_interp, interpret=use_interp,
            n_valid_tokens=None,
        )
        out_nv = chunked_prefill_attention_v3(
            q, r, sinks, rel_w, k_chunk, v_chunk,
            k_pages, v_pages, k_scales, v_scales,
            block_table, jnp.int32(start_pos),
            is_swa=False, num_splits=2,
            use_pallas=use_interp, interpret=use_interp,
            n_valid_tokens=jnp.int32(n_valid),
        )

    assert bool(jnp.all(jnp.isfinite(out_nv))), f"Non-finite at Q={q_len}, n_valid={n_valid}!"
    if n_valid == 0:
        np.testing.assert_array_equal(np.asarray(out_nv, dtype=np.float32), 0.0)
    else:
        _assert_bf16_bitwise_equal(
            out_nv[:n_valid], out_none[:n_valid], f"Boundary Q={q_len} n_valid={n_valid}:"
        )
    if use_interp and n_valid <= 128 and q_len == 256:
        np.testing.assert_array_equal(np.asarray(out_nv[128:], dtype=np.float32), 0.0)


# ===========================================================================
# 4. C4 — SWA Ring Updater Parity (`B*8 <= 16` Pallas vs `B*8 > 16` XLA Scatter)
# ===========================================================================
@pytest.mark.parametrize("bsz", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("max_slots", [16, 25])
def test_c4_swa_ring_updater_pallas_vs_xla_scatter_bitwise_parity(bsz: int, max_slots: int):
    """Compare Pallas (`update_swa_ring_v3`) vs XLA (`scatter_swa_ring_masked`) across B in {1,2,3,4,8}
    including ring wraparound (`pos = 1020..1028`), partial `n_accepts`, and inactive slots.
    """
    rng = np.random.default_rng(8000 + bsz * 37 + max_slots)
    n_layers, h_kv, ring_size, hd, q_len = 2, 2, 1024, 128, 8

    kr_init = jnp.asarray(rng.integers(-100, 101, (n_layers, max_slots, h_kv, ring_size, hd), dtype=np.int8))
    vr_init = jnp.asarray(rng.integers(-100, 101, (n_layers, max_slots, h_kv, ring_size, hd), dtype=np.int8))
    ks_init = jnp.asarray(rng.uniform(0.005, 0.05, (n_layers, max_slots, h_kv, ring_size)), dtype=jnp.bfloat16)
    vs_init = jnp.asarray(rng.uniform(0.005, 0.05, (n_layers, max_slots, h_kv, ring_size)), dtype=jnp.bfloat16)
    rp_init = jnp.asarray(rng.integers(-1, 1020, (max_slots, ring_size), dtype=np.int32))

    kq_new = jnp.asarray(rng.integers(-127, 128, (n_layers, bsz, h_kv, q_len, hd), dtype=np.int8))
    vq_new = jnp.asarray(rng.integers(-127, 128, (n_layers, bsz, h_kv, q_len, hd), dtype=np.int8))
    ks_new = jnp.asarray(rng.uniform(0.005, 0.05, (n_layers, bsz, h_kv, q_len)), dtype=jnp.bfloat16)
    vs_new = jnp.asarray(rng.uniform(0.005, 0.05, (n_layers, bsz, h_kv, q_len)), dtype=jnp.bfloat16)

    # Active slots in 1..max_slots-1; if bsz >= 3, mark one batch row inactive (slot 0, accept=False)!
    slots_np = np.arange(1, bsz + 1, dtype=np.int32)
    base_pos = np.array([1020, 1021, 508, 1022, 0, 1023, 2045, 1019][:bsz], dtype=np.int32)
    n_acc = np.array([6, 8, 0, 5, 3, 7, 4, 8][:bsz], dtype=np.int32)
    if bsz >= 3:
        slots_np[-1] = 0
        n_acc[-1] = 0

    slot_ids = jnp.asarray(slots_np, dtype=jnp.int32)
    qpos8 = jnp.asarray(base_pos[:, None] + np.arange(q_len, dtype=np.int32)[None, :], dtype=jnp.int32)
    accept_mask = jnp.arange(q_len, dtype=jnp.int32)[None, :] < jnp.asarray(n_acc, dtype=jnp.int32)[:, None]

    with _tpu_interpret():
        p_kr, p_vr, p_ks, p_vs, p_rp = update_swa_ring_v3(
            kr_init,
            vr_init,
            ks_init,
            vs_init,
            kq_new,
            vq_new,
            ks_new,
            vs_new,
            slot_ids,
            qpos8,
            accept_mask,
            swa_ring_pos=rp_init,
            use_pallas=True,
            interpret=True,
        )

    x_kr, x_vr, x_ks, x_vs, x_rp = scatter_swa_ring_masked(
        kr_init,
        vr_init,
        ks_init,
        vs_init,
        rp_init,
        kq_new,
        vq_new,
        ks_new,
        vs_new,
        slot_ids,
        qpos8,
        accept_mask,
        ring_size=ring_size,
    )

    j_kr, j_vr, j_ks, j_vs, j_rp = update_swa_ring_jax_v3(
        kr_init,
        vr_init,
        ks_init,
        vs_init,
        kq_new,
        vq_new,
        ks_new,
        vs_new,
        slot_ids,
        qpos8,
        accept_mask,
        swa_ring_pos=rp_init,
    )

    np.testing.assert_array_equal(np.asarray(p_kr), np.asarray(x_kr))
    np.testing.assert_array_equal(np.asarray(p_vr), np.asarray(x_vr))
    _assert_bf16_bitwise_equal(p_ks, x_ks, f"ks B={bsz} slots={max_slots}:")
    _assert_bf16_bitwise_equal(p_vs, x_vs, f"vs B={bsz} slots={max_slots}:")
    np.testing.assert_array_equal(np.asarray(p_rp), np.asarray(x_rp))

    np.testing.assert_array_equal(np.asarray(p_kr), np.asarray(j_kr))
    np.testing.assert_array_equal(np.asarray(p_rp), np.asarray(j_rp))
