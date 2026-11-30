"""$0 verification tests for Inkling 2 Small DSpark Bidirectional RoPE Block-Decode Attention on TPU v5p."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.dspark_attention import (
    ALLOWED_NUM_SPLITS,
    DSPARK_BF16_KV_BYTES_PER_HEAD_TOKEN,
    DSPARK_BLOCK_SIZE,
    DSPARK_HEAD_DIM,
    DSPARK_MIN_RING_PAGES,
    DSPARK_RMS_NORM_EPS,
    DSPARK_ROPE_THETA,
    DSPARK_SLIDING_WINDOW_SIZE,
    PAGE_SIZE,
    choose_num_splits,
    dspark_block_decode_global_splitk_pallas,
    dspark_block_decode_local_pallas,
    dspark_block_decode_pallas,
    dspark_qk_norm_rope_pallas,
    dspark_splitk_merge_pallas,
    scatter_dspark_kv_bf16,
)
from models.inkling2_small.ref.dspark_attention import (
    DSPARK_GLOBAL_LAYER_IDS,
    DSPARK_KV_HEADS_PER_CHIP,
    DSPARK_LOCAL_LAYER_IDS,
    DSPARK_NUM_LAYERS,
    DSPARK_Q_HEADS_PER_CHIP,
    computation,
    compute_dspark_rope_inv_freq,
    dspark_block_decode_global_splitk_ref,
    dspark_block_decode_ref,
    dspark_qk_norm_rope_ref,
    dspark_splitk_merge_ref,
    get_global_inputs,
    get_inputs,
    global_computation,
)

ROPE_TEST_POSITIONS = [0, 7, 127, 1024, 291_000, 1_000_000]
LOCAL_LINEAR_BLOCK_STARTS = [0, 1, 120, 124, 128, 1020, 1024, 1028, 1151]
LOCAL_RING_BLOCK_STARTS = [0, 1, 120, 124, 128, 1020, 1024, 1028, 1151, 291_000, 291_068]
GLOBAL_MIXED_BLOCK_STARTS = [0, 120, 124, 1024, 1500, 2300]


def _flat_unrolled_bidirectional_attn_ref(
    q_b: jax.Array,         # (block_size, H_q, D) bf16
    k_win_bf16: jax.Array,  # (W, H_kv, D) bf16, exact active window [win_start .. bs + 7]
    v_win_bf16: jax.Array,  # (W, H_kv, D) bf16
) -> jax.Array:
    """Independent flat unrolled FP32 bidirectional reference (zero paging/ring math!)."""
    _blk, h_q, d = q_b.shape
    h_kv = k_win_bf16.shape[1]
    gqa = h_q // h_kv
    sm_scale = 1.0 / math.sqrt(d)

    k_rep = jnp.repeat(k_win_bf16.astype(jnp.float32), gqa, axis=1)  # (W, H_q, D)
    v_rep = jnp.repeat(v_win_bf16.astype(jnp.float32), gqa, axis=1)  # (W, H_q, D)
    logits = jnp.einsum("thd,shd->ths", q_b.astype(jnp.float32), k_rep) * sm_scale
    m = jnp.max(logits, axis=-1, keepdims=True)
    exp_l = jnp.exp(logits - m)
    probs = exp_l / jnp.sum(exp_l, axis=-1, keepdims=True)
    return jnp.einsum("ths,shd->thd", probs, v_rep).astype(jnp.bfloat16)


def _make_dspark_linear_case(
    block_starts_list: list[int],
    max_pages: int,
    seed: int = 42,
    poison_unused: bool = True,
    poison_before_window: bool = False,
):
    rng = np.random.default_rng(seed)
    b_sz = len(block_starts_list)
    num_pages = b_sz * max_pages

    q = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, DSPARK_BLOCK_SIZE, DSPARK_Q_HEADS_PER_CHIP, DSPARK_HEAD_DIM)),
        jnp.bfloat16,
    )
    k_np = rng.normal(
        0, 0.4, size=(num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM)
    ).astype(np.float32)
    v_np = rng.normal(
        0, 0.4, size=(num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM)
    ).astype(np.float32)
    block_tables_np = rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages)

    if poison_unused:
        for b, bs in enumerate(block_starts_list):
            win_start = max(0, bs - DSPARK_SLIDING_WINDOW_SIZE) if poison_before_window else 0
            win_end_excl = bs + DSPARK_BLOCK_SIZE
            for p_idx in range(max_pages):
                phys = block_tables_np[b, p_idx]
                for off in range(PAGE_SIZE):
                    pos = p_idx * PAGE_SIZE + off
                    if pos < win_start or pos >= win_end_excl:
                        k_np[phys, :, off, :] = np.nan
                        v_np[phys, :, off, :] = np.nan

    k_cache = jnp.asarray(k_np, jnp.bfloat16)
    v_cache = jnp.asarray(v_np, jnp.bfloat16)
    block_tables = jnp.asarray(block_tables_np, jnp.int32)
    block_starts = jnp.asarray(block_starts_list, jnp.int32)
    return q, k_cache, v_cache, block_tables, block_starts


# ---------------------------------------------------------------------------
# 1. Split-K Heuristic for Global Layer 2 (`choose_num_splits`)
# ---------------------------------------------------------------------------
def test_choose_num_splits_heuristic_v5p():
    """Verify DSpark BF16 Split-K heuristic hits S=16 @ B=1 291K and S=2 @ B=16 291K-512K."""
    for b in (1, 2, 4, 8, 16, 32):
        for ctx in (8, 512, 1024, 2048, 3968):
            assert choose_num_splits(b, ctx, h_kv=DSPARK_KV_HEADS_PER_CHIP) == 1

    assert choose_num_splits(1, 4096, h_kv=2) == 2
    assert choose_num_splits(1, 8192, h_kv=2) == 4
    assert choose_num_splits(1, 16384, h_kv=2) == 8
    assert choose_num_splits(1, 32768, h_kv=2) == 16
    assert choose_num_splits(1, 291_000, h_kv=2) == 16
    assert choose_num_splits(1, 294_912, h_kv=2) == 16
    assert choose_num_splits(1, 524_288, h_kv=2) == 16

    assert choose_num_splits(4, 294_912, h_kv=2) == 8
    assert choose_num_splits(8, 294_912, h_kv=2) == 4
    assert choose_num_splits(16, 294_912, h_kv=2) == 2
    assert choose_num_splits(16, 524_288, h_kv=2) == 2
    assert choose_num_splits(32, 294_912, h_kv=2) == 1
    assert choose_num_splits(64, 524_288, h_kv=2) == 1

    for b in (1, 2, 3, 4, 8, 16, 32, 64):
        for ctx in (16, 1024, 8192, 65536, 294_912, 524_288):
            assert choose_num_splits(b, ctx, h_kv=2) in ALLOWED_NUM_SPLITS


# ---------------------------------------------------------------------------
# 2. Fused Q/K Per-Head RMSNorm + Dynamic Neox RoPE Interpret Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("weight_mode", ["shared_1d", "per_head_2d"])
def test_dspark_qk_norm_rope_interpret_parity(weight_mode: str):
    """Verify dspark_qk_norm_rope_pallas at [0, 7, 127, 1024, 291_000, 1_000_000] & arbitrary B."""
    rng = np.random.default_rng(17 if weight_mode == "shared_1d" else 29)
    b_sz = 3  # Non-power-of-2 batch covering all target positions across 3 * 8 = 24 tokens
    q = jnp.asarray(
        rng.normal(0, 1.5, size=(b_sz, DSPARK_BLOCK_SIZE, DSPARK_Q_HEADS_PER_CHIP, DSPARK_HEAD_DIM)),
        jnp.bfloat16,
    )
    k = jnp.asarray(
        rng.normal(0, 1.5, size=(b_sz, DSPARK_BLOCK_SIZE, DSPARK_KV_HEADS_PER_CHIP, DSPARK_HEAD_DIM)),
        jnp.bfloat16,
    )
    if weight_mode == "shared_1d":
        qw = jnp.asarray(rng.normal(1.0, 0.25, size=(DSPARK_HEAD_DIM,)), jnp.bfloat16)
        kw = jnp.asarray(rng.normal(1.0, 0.25, size=(DSPARK_HEAD_DIM,)), jnp.bfloat16)
    else:
        qw = jnp.asarray(
            rng.normal(1.0, 0.25, size=(DSPARK_Q_HEADS_PER_CHIP, DSPARK_HEAD_DIM)), jnp.bfloat16
        )
        kw = jnp.asarray(
            rng.normal(1.0, 0.25, size=(DSPARK_KV_HEADS_PER_CHIP, DSPARK_HEAD_DIM)), jnp.bfloat16
        )

    # Row 0: exact required positions [0, 7, 127, 1024, 291_000, 1_000_000] + 1_048_575 + 291_007
    # Row 1: contiguous draft block at block_start = 291_000
    # Row 2: contiguous draft block at block_start = 1_000_000
    pos_rows = np.array(
        [
            ROPE_TEST_POSITIONS + [1_048_575, 291_007],
            [291_000 + i for i in range(DSPARK_BLOCK_SIZE)],
            [1_000_000 + i for i in range(DSPARK_BLOCK_SIZE)],
        ],
        dtype=np.int32,
    )
    positions = jnp.asarray(pos_rows, jnp.int32)

    res = check_interpret(
        dspark_qk_norm_rope_pallas,
        dspark_qk_norm_rope_ref,
        (q, k, qw, kw, positions),
        rtol=1e-2,
        atol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()

    # Also verify exact 6-token 3D path for ROPE_TEST_POSITIONS directly
    q_6 = q[0, : len(ROPE_TEST_POSITIONS)]
    k_6 = k[0, : len(ROPE_TEST_POSITIONS)]
    pos_6 = jnp.asarray(ROPE_TEST_POSITIONS, jnp.int32)
    res_3d = check_interpret(
        dspark_qk_norm_rope_pallas,
        dspark_qk_norm_rope_ref,
        (q_6, k_6, qw, kw, pos_6),
        rtol=1e-2,
        atol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_3d.passed, res_3d.summary()

    # Verify optional precomputed cos_sin path in ref matches dynamic ref bit-for-bit
    inv_freq = compute_dspark_rope_inv_freq(DSPARK_HEAD_DIM, DSPARK_ROPE_THETA)
    freqs = positions.astype(jnp.float32)[..., None] * inv_freq
    ref_dyn = dspark_qk_norm_rope_ref(q, k, qw, kw, positions)
    ref_pre = dspark_qk_norm_rope_ref(
        q, k, qw, kw, positions, cos_sin=(jnp.cos(freqs), jnp.sin(freqs))
    )
    assert np.array_equal(np.asarray(ref_dyn[0]), np.asarray(ref_pre[0]))
    assert np.array_equal(np.asarray(ref_dyn[1]), np.asarray(ref_pre[1]))

    # Verify 1D block_starts shorthand on 4D inputs matches explicit 2D positions bit-for-bit
    bs_1d = jnp.asarray([0, 291_000, 1_000_000], jnp.int32)
    res_bs = check_interpret(
        dspark_qk_norm_rope_pallas,
        dspark_qk_norm_rope_ref,
        (q, k, qw, kw, bs_1d),
        rtol=1e-2,
        atol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_bs.passed, res_bs.summary()

    print(
        f"\n[qk_norm_rope {weight_mode}] 4D: {res.summary()} | "
        f"3D_6pos: {res_3d.summary()} | block_starts_1d: {res_bs.summary()}"
    )


# ---------------------------------------------------------------------------
# 3. Local SWA Bidirectional Block-Decode (Linear Table + NaN Poison + Non-Causal Check)
# ---------------------------------------------------------------------------
def test_dspark_block_decode_local_linear_interpret_parity():
    """Verify linear-table local SWA bidirectional decode across boundary-straddling block_starts."""
    q, k_cache, v_cache, block_tables, block_starts = _make_dspark_linear_case(
        LOCAL_LINEAR_BLOCK_STARTS,
        max_pages=12,
        seed=101,
        poison_unused=True,
        poison_before_window=True,  # Poison BOTH < max(0, bs - 1024) AND >= bs + 8!
    )

    ref_fn = functools.partial(dspark_block_decode_ref, is_local=True, ring_pages=None)
    pallas_fn = functools.partial(dspark_block_decode_local_pallas, ring_pages=None)
    dispatch_fn = functools.partial(dspark_block_decode_pallas, is_local=True, ring_pages=None)

    res = check_interpret(
        pallas_fn,
        ref_fn,
        (q, k_cache, v_cache, block_tables, block_starts),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()

    res_disp = check_interpret(
        dispatch_fn,
        ref_fn,
        (q, k_cache, v_cache, block_tables, block_starts),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_disp.passed, res_disp.summary()

    # Explicit non-causal (bidirectional) check: mutating draft token 7 at bs+7 MUST affect token 0!
    k_mut = np.asarray(k_cache).copy()
    v_mut = np.asarray(v_cache).copy()
    bs0 = LOCAL_LINEAR_BLOCK_STARTS[0]  # 0 -> token 7 is at page 0, off 7
    phys0 = int(block_tables[0, (bs0 + 7) // PAGE_SIZE])
    v_mut[phys0, :, (bs0 + 7) % PAGE_SIZE, :] += 5.0
    out_orig = ref_fn(q, k_cache, v_cache, block_tables, block_starts)
    out_mut = ref_fn(q, k_cache, jnp.asarray(v_mut, jnp.bfloat16), block_tables, block_starts)
    tok0_delta = float(
        np.max(np.abs(np.asarray(out_mut[0, 0], np.float32) - np.asarray(out_orig[0, 0], np.float32)))
    )
    assert tok0_delta > 1e-1, f"Expected bidirectional dependence tok0 -> tok7, got delta={tok0_delta}"

    print(f"\n[local_linear NaN-poisoned] {res.summary()} | bidir tok0<-tok7 delta={tok0_delta:.3f}")


# ---------------------------------------------------------------------------
# 4. Local SWA O(1) Ring-Buffer Interpret Parity up to block_start=291,068!
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ring_pages", [10, 16], ids=["ring10", "ring16"])
def test_dspark_block_decode_local_ring_interpret_parity_291k(ring_pages: int):
    """Verify O(1) ring-buffer local SWA block decode up to 291K with NaN & 10x stale wrap slots.

    Covers all boundary-straddling `block_starts` including `0, 1, 120, 124, 128, 1020, 1024,
    1028, 1151, 291_000, 291_068` (spanning up to all 10 ring pages at 291K!).
    """
    rng = np.random.default_rng(200 + ring_pages)
    b_sz = len(LOCAL_RING_BLOCK_STARTS)
    num_pages = b_sz * ring_pages

    q = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, DSPARK_BLOCK_SIZE, DSPARK_Q_HEADS_PER_CHIP, DSPARK_HEAD_DIM)),
        jnp.bfloat16,
    )
    ring_block_tables_np = rng.permutation(num_pages).astype(np.int32).reshape(b_sz, ring_pages)
    ring_block_tables = jnp.asarray(ring_block_tables_np, jnp.int32)
    block_starts = jnp.asarray(LOCAL_RING_BLOCK_STARTS, jnp.int32)

    # Start with 100% NaN-poisoned BF16 ring cache in EVERY slot!
    k_cache_np = np.full(
        (num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM), np.nan, dtype=np.float32
    )
    v_cache_np = np.full(
        (num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM), np.nan, dtype=np.float32
    )

    unrolled_k: list[jax.Array] = []
    unrolled_v: list[jax.Array] = []
    draft_k_blocks = []
    draft_v_blocks = []

    for b, bs in enumerate(LOCAL_RING_BLOCK_STARTS):
        win_start = max(0, bs - DSPARK_SLIDING_WINDOW_SIZE)
        win_end_excl = bs + DSPARK_BLOCK_SIZE
        win_len = win_end_excl - win_start  # up to 1032 tokens

        k_win = jnp.asarray(
            rng.normal(0, 0.4, size=(win_len, DSPARK_KV_HEADS_PER_CHIP, DSPARK_HEAD_DIM)),
            jnp.bfloat16,
        )
        v_win = jnp.asarray(
            rng.normal(0, 0.4, size=(win_len, DSPARK_KV_HEADS_PER_CHIP, DSPARK_HEAD_DIM)),
            jnp.bfloat16,
        )
        unrolled_k.append(k_win)
        unrolled_v.append(v_win)

        # Save the final 8 draft block tokens to scatter via `scatter_dspark_kv_bf16` below!
        draft_k_blocks.append(k_win[-DSPARK_BLOCK_SIZE:])
        draft_v_blocks.append(v_win[-DSPARK_BLOCK_SIZE:])

        # Populate context tokens [win_start .. bs - 1] into ring slots
        k_win_np = np.asarray(k_win, dtype=np.float32)
        v_win_np = np.asarray(v_win, dtype=np.float32)
        ctx_len = bs - win_start
        for i in range(ctx_len):
            pos = win_start + i
            ring_slot = (pos // PAGE_SIZE) % ring_pages
            phys = ring_block_tables_np[b, ring_slot]
            off = pos % PAGE_SIZE
            k_cache_np[phys, :, off, :] = k_win_np[i]
            v_cache_np[phys, :, off, :] = v_win_np[i]

    k_cache = jnp.asarray(k_cache_np, jnp.bfloat16)
    v_cache = jnp.asarray(v_cache_np, jnp.bfloat16)

    # Scatter the 8-token draft blocks at [block_start .. block_start + 7] via `scatter_dspark_kv_bf16`!
    k_draft = jnp.stack(draft_k_blocks, axis=0)  # (B, 8, H_kv, 128) bf16
    v_draft = jnp.stack(draft_v_blocks, axis=0)
    k_cache, v_cache = scatter_dspark_kv_bf16(
        k_cache,
        v_cache,
        k_draft,
        v_draft,
        ring_block_tables,
        block_starts,
        ring_pages=ring_pages,
    )

    # Independent unrolled ground-truth over exact active window [win_start .. bs + 7]
    unrolled_ref = jnp.stack(
        [
            _flat_unrolled_bidirectional_attn_ref(q[b], unrolled_k[b], unrolled_v[b])
            for b in range(b_sz)
        ],
        axis=0,
    )

    pallas_ring_fn = functools.partial(dspark_block_decode_local_pallas, ring_pages=ring_pages)
    ref_ring_fn = functools.partial(
        dspark_block_decode_ref, is_local=True, ring_pages=ring_pages
    )

    # (A) NaN-poisoned unused ring slots: Pallas vs ring ref AND vs independent unrolled ref!
    res_vs_ref = check_interpret(
        pallas_ring_fn,
        ref_ring_fn,
        (q, k_cache, v_cache, ring_block_tables, block_starts),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_vs_ref.passed, res_vs_ref.summary()

    res_vs_unrolled = check_interpret(
        pallas_ring_fn,
        lambda *_: unrolled_ref,
        (q, k_cache, v_cache, ring_block_tables, block_starts),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_vs_unrolled.passed, res_vs_unrolled.summary()

    # (B) Live wrap-around stress: overwrite ALL outside-window NaN slots with huge 10x finite
    # stale keys & values (magnitude 4.0 vs 0.4!) proving wrapped stale tokens NEVER leak!
    k_stale_np = np.asarray(k_cache, dtype=np.float32).copy()
    v_stale_np = np.asarray(v_cache, dtype=np.float32).copy()
    nan_mask = np.isnan(k_stale_np)
    assert np.any(nan_mask), "Expected masked outside-window ring slots to exist"
    k_stale_np[nan_mask] = 4.0
    v_stale_np[nan_mask] = 4.0

    res_stale = check_interpret(
        pallas_ring_fn,
        lambda *_: unrolled_ref,
        (
            q,
            jnp.asarray(k_stale_np, jnp.bfloat16),
            jnp.asarray(v_stale_np, jnp.bfloat16),
            ring_block_tables,
            block_starts,
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_stale.passed, res_stale.summary()

    print(
        f"\n[local_ring r={ring_pages:2d} @291K] "
        f"NaN-poison vs_ref: {res_vs_ref.summary()} | "
        f"vs_unrolled: {res_vs_unrolled.summary()} | "
        f"10x-stale: {res_stale.summary()}"
    )


# ---------------------------------------------------------------------------
# 5. Global Layer 2 Split-K + Zero-Temp Merge Interpret Parity (NaN-Poisoned)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_splits", [1, 2, 4, 8], ids=["s1", "s2", "s4", "s8"])
def test_dspark_block_decode_global_splitk_and_merge_interpret_parity(num_splits: int):
    """Verify global Split-K + merge + unified dispatcher across S in {1, 2, 4, 8} & mixed starts."""
    q, k_cache, v_cache, block_tables, block_starts = _make_dspark_linear_case(
        GLOBAL_MIXED_BLOCK_STARTS,
        max_pages=20,  # 2,560 slots: covers block_start=2300 (+8=2308) + empty tail page
        seed=300 + num_splits,
        poison_unused=True,
        poison_before_window=False,
    )

    ref_parts_out, ref_parts_lse = dspark_block_decode_global_splitk_ref(
        q, k_cache, v_cache, block_tables, block_starts, num_splits=num_splits
    )
    ref_dense = dspark_block_decode_ref(
        q, k_cache, v_cache, block_tables, block_starts, is_local=False
    )
    ref_merged = dspark_splitk_merge_ref(ref_parts_out, ref_parts_lse)
    ref_diff = np.abs(
        np.asarray(ref_dense, dtype=np.float32) - np.asarray(ref_merged, dtype=np.float32)
    )
    assert np.allclose(
        np.asarray(ref_dense, dtype=np.float32),
        np.asarray(ref_merged, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
    ), f"Split-K ref diverged from dense global ref: max_abs={ref_diff.max():.3e}"

    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out, got_lse = dspark_block_decode_global_splitk_pallas(
                q, k_cache, v_cache, block_tables, block_starts,
                num_splits=num_splits, return_packed=False,
            )
            got_out_p, got_lse_p = dspark_block_decode_global_splitk_pallas(
                q, k_cache, v_cache, block_tables, block_starts,
                num_splits=num_splits, return_packed=True,
            )
            merged_from_packed = dspark_splitk_merge_pallas(
                got_out_p, got_lse_p,
                block_size=DSPARK_BLOCK_SIZE,
                h_q=DSPARK_Q_HEADS_PER_CHIP,
                h_kv=DSPARK_KV_HEADS_PER_CHIP,
                return_packed=False,
            )
            merged_from_public = dspark_splitk_merge_pallas(
                got_out, got_lse,
                h_kv=DSPARK_KV_HEADS_PER_CHIP,
                return_packed=False,
            )
            unified_out = dspark_block_decode_pallas(
                q, k_cache, v_cache, block_tables, block_starts,
                is_local=False, num_splits=num_splits,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    # Check exact native (48, 128) packed shapes & bit-exact public/packed consistency
    b_sz = len(GLOBAL_MIXED_BLOCK_STARTS)
    gqa = DSPARK_Q_HEADS_PER_CHIP // DSPARK_KV_HEADS_PER_CHIP
    assert got_out_p.shape == (b_sz, DSPARK_KV_HEADS_PER_CHIP, num_splits, DSPARK_BLOCK_SIZE * gqa, DSPARK_HEAD_DIM)
    assert got_lse_p.shape == got_out_p.shape
    assert np.array_equal(np.asarray(merged_from_packed), np.asarray(merged_from_public))
    assert np.array_equal(np.asarray(merged_from_packed), np.asarray(unified_out))

    # Verify empty splits emit exact out=0.0 and lse=-inf, zero NaNs anywhere
    got_out_np = np.asarray(got_out, dtype=np.float32)
    ref_out_np = np.asarray(ref_parts_out, dtype=np.float32)
    got_lse_np = np.asarray(got_lse, dtype=np.float32)
    ref_lse_np = np.asarray(ref_parts_lse, dtype=np.float32)
    assert not np.any(np.isnan(got_out_np)), "NaN leaked into global Split-K out_parts!"
    assert not np.any(np.isnan(got_lse_np)), "NaN leaked into global Split-K lse_parts!"

    empty_mask = np.isneginf(ref_lse_np)
    if num_splits > 1:
        assert np.any(empty_mask), "Expected empty splits for block_start=0 when num_splits > 1"
        assert np.all(np.isneginf(got_lse_np[empty_mask]))
        assert np.all(got_out_np[empty_mask] == 0.0)

    active_mask = ~empty_mask
    part_out_err = float(np.max(np.abs(got_out_np[active_mask] - ref_out_np[active_mask])))
    part_lse_err = float(np.max(np.abs(got_lse_np[active_mask] - ref_lse_np[active_mask])))
    assert np.allclose(got_out_np[active_mask], ref_out_np[active_mask], rtol=2e-2, atol=2e-2)
    assert np.allclose(got_lse_np[active_mask], ref_lse_np[active_mask], rtol=2e-2, atol=2e-2)

    unified_np = np.asarray(unified_out, dtype=np.float32)
    dense_np = np.asarray(ref_dense, dtype=np.float32)
    e2e_diff = np.abs(unified_np - dense_np)
    assert np.allclose(unified_np, dense_np, rtol=2e-2, atol=2e-2)

    print(
        f"\n[global_splitk S={num_splits}] PASS | active={int(active_mask.sum())}, "
        f"empty={int(empty_mask.sum())} | part_out_err={part_out_err:.3e}, "
        f"part_lse_err={part_lse_err:.3e}, e2e_vs_dense={float(e2e_diff.max()):.3e}"
    )


# ---------------------------------------------------------------------------
# 6. /maxkernel Entrypoints & Variable-Length Context Scatter (`valid_mask`)
# ---------------------------------------------------------------------------
def test_dspark_maxkernel_entrypoints_and_scatter_valid_mask():
    """Verify /maxkernel entrypoints and variable-length context scatter with valid_mask."""
    local_inputs = get_inputs(batch_size=4, ring_pages=DSPARK_MIN_RING_PAGES, seed=55)
    res_local = check_interpret(
        functools.partial(
            dspark_block_decode_pallas, is_local=True, ring_pages=DSPARK_MIN_RING_PAGES
        ),
        computation,
        local_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_local.passed, res_local.summary()

    global_inputs = get_global_inputs(batch_size=1, max_pages=16, seed=66)
    res_global = check_interpret(
        functools.partial(dspark_block_decode_pallas, is_local=False),
        global_computation,
        global_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_global.passed, res_global.summary()

    # Verify variable-length context scatter with valid_mask drops masked writes cleanly
    rng = np.random.default_rng(77)
    b_sz, t_max, max_pages = 2, 140, 2
    num_pages = b_sz * max_pages
    k_cache = jnp.full((num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM), jnp.nan, jnp.bfloat16)
    v_cache = jnp.full_like(k_cache, jnp.nan)
    bt = jnp.asarray([[0, 1], [2, 3]], jnp.int32)
    k_ctx = jnp.asarray(rng.normal(0, 0.5, (b_sz, t_max, DSPARK_KV_HEADS_PER_CHIP, DSPARK_HEAD_DIM)), jnp.bfloat16)
    v_ctx = jnp.asarray(rng.normal(0, 0.5, (b_sz, t_max, DSPARK_KV_HEADS_PER_CHIP, DSPARK_HEAD_DIM)), jnp.bfloat16)
    ctx_lens = jnp.asarray([10, 135], jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(t_max, dtype=jnp.int32)[None, :], (b_sz, t_max))
    valid_mask = pos < ctx_lens[:, None]
    k_cache, v_cache = scatter_dspark_kv_bf16(
        k_cache, v_cache, k_ctx, v_ctx, bt, pos, valid_mask=valid_mask
    )
    # Slot 10 of seq 0 must remain NaN (dropped); slot 134 of seq 1 (page 3, off 6) must match!
    assert np.all(np.isnan(np.asarray(k_cache[0, :, 10, :], np.float32)))
    assert np.array_equal(np.asarray(k_cache[3, :, 6, :]), np.asarray(k_ctx[1, 134]))
    assert np.all(np.isnan(np.asarray(k_cache[3, :, 7, :], np.float32)))

    print(f"\n[maxkernel local]  {res_local.summary()}")
    print(f"[maxkernel global] {res_global.summary()}")


# ---------------------------------------------------------------------------
# 7. Real Mosaic TPU v5p AOT Compilation: QK-Norm + RoPE (B=1, B=16)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("b_sz", [1, 16], ids=["B1", "B16"])
def test_aot_v5p_dspark_qk_norm_rope(b_sz: int):
    """AOT-compile dspark_qk_norm_rope_pallas (block=8, 12Q/2KV, D=128) on TPU v5p."""
    q_s = jax.ShapeDtypeStruct((b_sz, DSPARK_BLOCK_SIZE, DSPARK_Q_HEADS_PER_CHIP, DSPARK_HEAD_DIM), jnp.bfloat16)
    k_s = jax.ShapeDtypeStruct((b_sz, DSPARK_BLOCK_SIZE, DSPARK_KV_HEADS_PER_CHIP, DSPARK_HEAD_DIM), jnp.bfloat16)
    qw_s = jax.ShapeDtypeStruct((DSPARK_HEAD_DIM,), jnp.bfloat16)
    kw_s = jax.ShapeDtypeStruct((DSPARK_HEAD_DIM,), jnp.bfloat16)
    pos_s = jax.ShapeDtypeStruct((b_sz, DSPARK_BLOCK_SIZE), jnp.int32)

    aot = check_aot(dspark_qk_norm_rope_pallas, (q_s, k_s, qw_s, kw_s, pos_s), target="v5p")
    assert aot.generated_code_bytes > 0
    smem_bytes = b_sz * DSPARK_BLOCK_SIZE * 4
    print(
        f"\n[AOT v5p qk_norm_rope B={b_sz:2d}] {aot.summary()} | "
        f"positions SMEM={smem_bytes} B (zero 512 MB cos/sin table!)"
    )


# ---------------------------------------------------------------------------
# 8. Real Mosaic TPU v5p AOT Compilation: Local SWA Ring & Linear (12Q/2KV)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("b_sz", "ring_pages"),
    [(1, 10), (16, 10), (1, 16), (16, 16), (16, None)],
    ids=["B1_r10", "B16_r10", "B1_r16", "B16_r16", "B16_linear_2560p"],
)
def test_aot_v5p_dspark_local_swa(b_sz: int, ring_pages: int | None):
    """AOT-compile dspark_block_decode_local_pallas (O(1) ring & 291K linear) on TPU v5p."""
    bt_cols = ring_pages if ring_pages is not None else 2560
    num_pages = b_sz * bt_cols
    q_s = jax.ShapeDtypeStruct((b_sz, DSPARK_BLOCK_SIZE, DSPARK_Q_HEADS_PER_CHIP, DSPARK_HEAD_DIM), jnp.bfloat16)
    k_s = jax.ShapeDtypeStruct((num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM), jnp.bfloat16)
    v_s = jax.ShapeDtypeStruct((num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM), jnp.bfloat16)
    bt_s = jax.ShapeDtypeStruct((b_sz, bt_cols), jnp.int32)
    bs_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)

    aot_local = check_aot(
        functools.partial(dspark_block_decode_local_pallas, ring_pages=ring_pages),
        (q_s, k_s, v_s, bt_s, bs_s),
        target="v5p",
    )
    assert aot_local.generated_code_bytes > 0

    if ring_pages is not None:
        smem_bytes = (b_sz * ring_pages + b_sz) * 4
        mode_str = f"ring={ring_pages:2d}"
    else:
        smem_bytes = (bt_cols + b_sz) * 4
        mode_str = f"linear({bt_cols}p)"
    print(
        f"\n[AOT v5p local SWA B={b_sz:2d} {mode_str}] {aot_local.summary()} | "
        f"SMEM={smem_bytes / 1024.0:.2f} KiB"
    )


# ---------------------------------------------------------------------------
# 9. Real Mosaic TPU v5p AOT Compilation: Global Layer 2 Split-K @ 291K-512K
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("b_sz", "ctx_len", "max_pages", "num_splits"),
    [
        (1, 294_912, 2560, 16),   # B=1,  291K+ (2560p), S=16 (32 parallel programs)
        (16, 294_912, 2560, 2),   # B=16, 291K+ (2560p), S=2  (64 parallel programs)
        (16, 524_288, 4096, 2),   # B=16, 512K  (4096p), S=2  (64 parallel programs)
        (64, 524_288, 4096, 1),   # SMEM stress: 64*4096*4B = 1 MiB would overflow full-SMEM!
    ],
    ids=[
        "B1_291K_2560p_S16",
        "B16_291K_2560p_S2",
        "B16_512K_4096p_S2",
        "B64_512K_4096p_S1_SMEM_stress",
    ],
)
def test_aot_v5p_dspark_global_splitk_291k_512k_smem(
    b_sz: int,
    ctx_len: int,
    max_pages: int,
    num_splits: int,
):
    """AOT-compile Global Split-K + zero-temp Merge at 291K-512K on TPU v5p."""
    assert choose_num_splits(b_sz, ctx_len, h_kv=DSPARK_KV_HEADS_PER_CHIP) == num_splits

    num_pages = min(b_sz * max_pages, 65_536)
    gqa = DSPARK_Q_HEADS_PER_CHIP // DSPARK_KV_HEADS_PER_CHIP
    q_rows = DSPARK_BLOCK_SIZE * gqa  # 48 (exact mult of 8 & 16!)

    q_s = jax.ShapeDtypeStruct((b_sz, DSPARK_BLOCK_SIZE, DSPARK_Q_HEADS_PER_CHIP, DSPARK_HEAD_DIM), jnp.bfloat16)
    k_s = jax.ShapeDtypeStruct((num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM), jnp.bfloat16)
    v_s = jax.ShapeDtypeStruct((num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM), jnp.bfloat16)
    bt_s = jax.ShapeDtypeStruct((b_sz, max_pages), jnp.int32)
    bs_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)

    # 1. Global Split-K (packed native (48, 128) f32 tiles)
    aot_splitk_packed = check_aot(
        functools.partial(
            dspark_block_decode_global_splitk_pallas, num_splits=num_splits, return_packed=True
        ),
        (q_s, k_s, v_s, bt_s, bs_s),
        target="v5p",
    )
    assert aot_splitk_packed.generated_code_bytes > 0

    # 2. Global Split-K (public unpacked API)
    aot_splitk_public = check_aot(
        functools.partial(
            dspark_block_decode_global_splitk_pallas, num_splits=num_splits, return_packed=False
        ),
        (q_s, k_s, v_s, bt_s, bs_s),
        target="v5p",
    )
    assert aot_splitk_public.generated_code_bytes > 0

    # 3. Packed Split-K Merge (MUST have temp = 0 B!)
    parts_s = jax.ShapeDtypeStruct(
        (b_sz, DSPARK_KV_HEADS_PER_CHIP, num_splits, q_rows, DSPARK_HEAD_DIM), jnp.float32
    )
    aot_merge = check_aot(
        functools.partial(dspark_splitk_merge_pallas, return_packed=True),
        (parts_s, parts_s),
        target="v5p",
    )
    assert aot_merge.generated_code_bytes > 0
    assert aot_merge.temp_bytes == 0, f"Expected temp=0 B in packed merge, got {aot_merge.temp_bytes}"

    # 4. End-to-end unified global dispatcher
    aot_global_e2e = check_aot(
        functools.partial(dspark_block_decode_pallas, is_local=False, num_splits=num_splits),
        (q_s, k_s, v_s, bt_s, bs_s),
        target="v5p",
    )
    assert aot_global_e2e.generated_code_bytes > 0

    smem_row_kb = (max_pages * 4 + b_sz * 4) / 1024.0
    full_bt_kb = (b_sz * max_pages * 4) / 1024.0
    assert smem_row_kb < 32.0, f"Per-row SMEM {smem_row_kb:.2f} KiB unexpectedly large"

    print(
        f"\n=== TPU v5p DSpark Global Split-K AOT: B={b_sz}, ctx={ctx_len} ({max_pages}p), S={num_splits} ==="
    )
    print(f"  SMEM per program:      {smem_row_kb:.2f} KiB (vs {full_bt_kb:.1f} KiB full block_tables)")
    print(f"  global_splitk(packed): {aot_splitk_packed.summary()}")
    print(f"  global_splitk(public): {aot_splitk_public.summary()}")
    print(f"  splitk_merge (packed): {aot_merge.summary()}")
    print(f"  global_decode (e2e):   {aot_global_e2e.summary()}")


# ---------------------------------------------------------------------------
# 10. Full 5-Layer DSpark Attention Roofline Floor & BF16 KV Budget @ 291K
# ---------------------------------------------------------------------------
def test_dspark_5layer_291k_v5p_roofline_and_hbm3_budget():
    """Report full 5-layer DSpark attention latency floor (4 local + 1 global) at B=1 & B=16 @ 291K."""
    ctx_291k = 291_000
    seq_len = ctx_291k + DSPARK_BLOCK_SIZE  # 291,008
    local_active_toks = DSPARK_SLIDING_WINDOW_SIZE + DSPARK_BLOCK_SIZE  # 1,032
    local_worst_dma_toks = DSPARK_MIN_RING_PAGES * PAGE_SIZE            # 1,280 (10 pages)
    glob_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE                 # 2,274 pages
    max_pages_291k = 2560
    gqa = DSPARK_Q_HEADS_PER_CHIP // DSPARK_KV_HEADS_PER_CHIP           # 6
    q_rows = DSPARK_BLOCK_SIZE * gqa                                    # 48

    print(
        f"\n=== Inkling 2 Small 5-Layer DSpark Attention Roofline @ 291K on 4x TPU v5p (TP=4: 12Q/2KV, block=8) ==="
    )
    for b_sz in (1, 16):
        s = choose_num_splits(b_sz, seq_len, h_kv=DSPARK_KV_HEADS_PER_CHIP)

        # Q/K/O traffic per layer (bf16)
        q_o_bytes = 2 * b_sz * DSPARK_BLOCK_SIZE * DSPARK_Q_HEADS_PER_CHIP * DSPARK_HEAD_DIM * 2
        qk_rope_bytes = (
            2
            * b_sz
            * DSPARK_BLOCK_SIZE
            * (DSPARK_Q_HEADS_PER_CHIP + DSPARK_KV_HEADS_PER_CHIP)
            * DSPARK_HEAD_DIM
            * 2
        )
        # Rough VPU FLOPs for RMSNorm + RoPE (negligible vs attention)
        qk_rope_flops = (
            b_sz
            * DSPARK_BLOCK_SIZE
            * (DSPARK_Q_HEADS_PER_CHIP + DSPARK_KV_HEADS_PER_CHIP)
            * DSPARK_HEAD_DIM
            * 12
        )
        roof_rope = roofline_report(qk_rope_flops, qk_rope_bytes, target="v5p")

        # 1 Local SWA layer (active 1,032 tokens & worst-case 10-page DMA = 1,280 tokens)
        local_kv_bytes = b_sz * DSPARK_KV_HEADS_PER_CHIP * local_active_toks * DSPARK_BF16_KV_BYTES_PER_HEAD_TOKEN
        local_worst_kv_bytes = b_sz * DSPARK_KV_HEADS_PER_CHIP * local_worst_dma_toks * DSPARK_BF16_KV_BYTES_PER_HEAD_TOKEN
        local_flops = b_sz * DSPARK_BLOCK_SIZE * DSPARK_Q_HEADS_PER_CHIP * 4 * local_active_toks * DSPARK_HEAD_DIM
        roof_local = roofline_report(local_flops, local_kv_bytes + q_o_bytes, target="v5p")
        roof_local_10p = roofline_report(local_flops, local_worst_kv_bytes + q_o_bytes, target="v5p")

        # 1 Global layer (layer 2: full 291,008 BF16 tokens + Split-K partial RW + bt row DMA)
        glob_kv_bytes = b_sz * DSPARK_KV_HEADS_PER_CHIP * seq_len * DSPARK_BF16_KV_BYTES_PER_HEAD_TOKEN
        partial_rw_bytes = 2 * b_sz * DSPARK_KV_HEADS_PER_CHIP * s * (q_rows * DSPARK_HEAD_DIM * 4) * 2
        bt_row_bytes = b_sz * DSPARK_KV_HEADS_PER_CHIP * s * (max_pages_291k * 4)
        glob_flops = b_sz * DSPARK_BLOCK_SIZE * DSPARK_Q_HEADS_PER_CHIP * 4 * seq_len * DSPARK_HEAD_DIM
        roof_global = roofline_report(
            glob_flops, glob_kv_bytes + partial_rw_bytes + bt_row_bytes + q_o_bytes, target="v5p"
        )

        # Totals across all 5 DSpark layers (4 local + 1 global)
        four_local_us = len(DSPARK_LOCAL_LAYER_IDS) * roof_local.floor_us
        four_local_10p_us = len(DSPARK_LOCAL_LAYER_IDS) * roof_local_10p.floor_us
        one_global_us = len(DSPARK_GLOBAL_LAYER_IDS) * roof_global.floor_us
        five_rope_us = DSPARK_NUM_LAYERS * roof_rope.floor_us
        total_attn_us = four_local_us + one_global_us
        total_attn_10p_us = four_local_10p_us + one_global_us
        total_with_rope_us = total_attn_us + five_rope_us

        # BF16 Draft KV HBM3 footprint per chip
        glob_kv_gib = (
            len(DSPARK_GLOBAL_LAYER_IDS)
            * b_sz
            * glob_pages
            * PAGE_SIZE
            * DSPARK_KV_HEADS_PER_CHIP
            * DSPARK_BF16_KV_BYTES_PER_HEAD_TOKEN
        ) / (1024**3)
        local_ring_mib = (
            len(DSPARK_LOCAL_LAYER_IDS)
            * b_sz
            * DSPARK_MIN_RING_PAGES
            * PAGE_SIZE
            * DSPARK_KV_HEADS_PER_CHIP
            * DSPARK_BF16_KV_BYTES_PER_HEAD_TOKEN
        ) / (1024**2)

        if b_sz == 1:
            # Verify spec ground truth: 1 global layer @ 291K = 0.278 GiB/chip, 4 local ring = 5.00 MiB/chip!
            assert abs(glob_kv_gib - 0.2776) < 0.002
            assert abs(local_ring_mib - 5.0) < 1e-6

        assert roof_local.bottleneck == "memory"
        assert roof_global.bottleneck == "memory"

        print(
            f"  [B={b_sz:2d}, S={s:2d}] "
            f"1-local={roof_local.floor_us:5.2f} us (10p={roof_local_10p.floor_us:5.2f} us) | "
            f"4-local={four_local_us:6.2f} us (10p={four_local_10p_us:6.2f} us) | "
            f"1-global={one_global_us:7.2f} us ({roof_global.summary()}) | "
            f"5-layer attn={total_attn_us:7.2f} us (10p={total_attn_10p_us:7.2f} us, +5xRoPE={total_with_rope_us:7.2f} us) | "
            f"KV/chip: global={glob_kv_gib:.3f} GiB + 4-local-ring={local_ring_mib:.2f} MiB"
        )
