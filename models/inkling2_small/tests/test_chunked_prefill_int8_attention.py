"""$0 verification tests for 291K+ Chunked Paged INT8 Prefill Attention on TPU v5p."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.chunked_prefill_int8_attention import (
    rel_chunked_prefill_int8_pallas,
)
from models.inkling2_small.ref.chunked_prefill_int8_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_COMPRESSION_RATIO,
    PAGE_SIZE,
    PREFILL_BQ,
    PREFILL_REL_PROJ_COLS,
    computation,
    dequantize_kv_int8,
    get_inputs,
    get_local_inputs,
    local_computation,
    min_swa_ring_pages,
    prepare_rel_proj_prefill,
    quantize_kv_int8,
    rel_chunked_prefill_int8_ref,
    scatter_chunk_kv_pages_int8,
)
from models.inkling2_small.ref.far_and_prefill_attention import (
    rel_prefill_attention_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    LOCAL_LAYER_IDS,
    NUM_KV_HEADS,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)

ALIGNED_AND_UNALIGNED_Q_STARTS = [0, 1, 73, 127, 128, 300, 1024, 1025]


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


def _make_chunked_case(
    q_starts_list: list[int],
    t_q: int,
    *,
    q_lens_list: list[int] | None = None,
    max_pages: int | None = None,
    seed: int = 42,
    poison_unused_scales: bool = True,
):
    """Build a randomized INT8 paged KV cache + chunk query batch with optional NaN poisoning."""
    rng = np.random.default_rng(seed)
    b_sz = len(q_starts_list)
    if q_lens_list is None:
        q_lens_list = [t_q] * b_sz
    needed_pages = max(
        max(1, math.ceil((qs + ql) / PAGE_SIZE))
        for qs, ql in zip(q_starts_list, q_lens_list)
    )
    if max_pages is None:
        max_pages = needed_pages
    assert max_pages >= needed_pages

    num_pages = b_sz * max_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, t_q, HEAD_DIM)), jnp.bfloat16
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(b_sz, Q_HEADS_PER_CHIP, t_q, D_REL)), jnp.bfloat16
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)

    k_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    k_i8, k_scales, v_i8, v_scales = quantize_kv_int8(k_bf16, v_bf16)

    block_tables_np = rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages)
    if poison_unused_scales:
        ks_np = np.asarray(k_scales).copy()
        vs_np = np.asarray(v_scales).copy()
        for b, (qs, ql) in enumerate(zip(q_starts_list, q_lens_list)):
            end_pos = qs + ql
            for p_idx in range(max_pages):
                phys = block_tables_np[b, p_idx]
                start_tok = p_idx * PAGE_SIZE
                for off in range(PAGE_SIZE):
                    if start_tok + off >= end_pos:
                        ks_np[phys, :, off] = np.nan
                        vs_np[phys, :, off] = np.nan
        k_scales = jnp.asarray(ks_np, jnp.float32)
        v_scales = jnp.asarray(vs_np, jnp.float32)

    block_tables = jnp.asarray(block_tables_np, jnp.int32)
    q_starts = jnp.asarray(q_starts_list, jnp.int32)
    q_lens = jnp.asarray(q_lens_list, jnp.int32)
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, t_q, HEAD_DIM)), jnp.bfloat16
    )
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)
    return (
        q,
        r,
        rel_proj,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        q_starts,
        q_lens,
        gate,
        sinks,
    )


# ---------------------------------------------------------------------------
# 1. Chunked INT8 KV Scatter (Unaligned, Variable q_lens, SWA Ring Wrap)
# ---------------------------------------------------------------------------
def test_scatter_chunk_kv_pages_int8_unaligned_qlens_and_ring():
    """Verify chunk scatter across unaligned starts, q_lens masking, and 290.5K ring wrap."""
    rng = np.random.default_rng(7)
    b_sz = 4
    t_q = 195
    max_pages = 16
    num_pages = b_sz * max_pages

    # Poison cache with NaN scales and sentinel int8 values to verify untouched slots stay exact
    k_cache_init = jnp.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), -99, jnp.int8)
    v_cache_init = jnp.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), 77, jnp.int8)
    k_scales_init = jnp.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, jnp.float32)
    v_scales_init = jnp.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, jnp.float32)

    k_new_np = rng.normal(0, 1.1, size=(b_sz, KV_HEADS_PER_CHIP, t_q, HEAD_DIM)).astype(np.float32)
    v_new_np = rng.normal(0, 0.9, size=(b_sz, KV_HEADS_PER_CHIP, t_q, HEAD_DIM)).astype(np.float32)
    # Zero and subnormal tokens
    k_new_np[0, 0, 5, :] = 0.0
    v_new_np[1, 1, 0, :] = 1e-44
    k_new = jnp.asarray(k_new_np, jnp.bfloat16)
    v_new = jnp.asarray(v_new_np, jnp.bfloat16)

    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages), jnp.int32
    )
    q_starts = jnp.asarray([0, 73, 127, 1025], jnp.int32)
    q_lens = jnp.asarray([0, 195, 130, 50], jnp.int32)

    # Inline quantization path
    kc_a, ks_a, vc_a, vs_a = scatter_chunk_kv_pages_int8(
        k_cache_init,
        k_scales_init,
        v_cache_init,
        v_scales_init,
        k_new,
        v_new,
        block_tables,
        q_starts,
        q_lens=q_lens,
    )
    # Pre-quantized path must be bit-identical
    k_i8, k_sc, v_i8, v_sc = quantize_kv_int8(k_new, v_new)
    kc_b, ks_b, vc_b, vs_b = scatter_chunk_kv_pages_int8(
        k_cache_init,
        k_scales_init,
        v_cache_init,
        v_scales_init,
        k_i8,
        v_i8,
        block_tables,
        q_starts,
        q_lens=q_lens,
        k_new_scales=k_sc,
        v_new_scales=v_sc,
    )
    assert np.array_equal(np.asarray(kc_a), np.asarray(kc_b))
    assert np.array_equal(np.asarray(vc_a), np.asarray(vc_b))
    assert np.array_equal(np.asarray(ks_a), np.asarray(ks_b), equal_nan=True)
    assert np.array_equal(np.asarray(vs_a), np.asarray(vs_b), equal_nan=True)

    # Check exact token placement and untouched tail slots
    written_slots: set[tuple[int, int]] = set()
    for b in range(b_sz):
        qs = int(q_starts[b])
        ql = int(q_lens[b])
        for t in range(ql):
            pos = qs + t
            phys = int(block_tables[b, pos // PAGE_SIZE])
            off = pos % PAGE_SIZE
            written_slots.add((phys, off))
            assert np.array_equal(np.asarray(kc_a[phys, :, off, :]), np.asarray(k_i8[b, :, t, :]))
            assert np.array_equal(np.asarray(ks_a[phys, :, off]), np.asarray(k_sc[b, :, t]))
            assert np.array_equal(np.asarray(vc_a[phys, :, off, :]), np.asarray(v_i8[b, :, t, :]))
            assert np.array_equal(np.asarray(vs_a[phys, :, off]), np.asarray(v_sc[b, :, t]))

    # Verify b=0 (q_len=0) and padded tail tokens left sentinel/NaN slots completely untouched
    ks_a_np = np.asarray(ks_a)
    kc_a_np = np.asarray(kc_a)
    for phys in range(num_pages):
        for off in range(PAGE_SIZE):
            if (phys, off) not in written_slots:
                assert np.all(kc_a_np[phys, :, off, :] == -99)
                assert np.all(np.isnan(ks_a_np[phys, :, off]))

    # Test SWA ring_pages wrap at q_starts = 290_500 with tiny 16-page ring buffer
    ring_pages = 16
    bt_ring = jnp.asarray(
        rng.permutation(ring_pages).astype(np.int32)[None, :], jnp.int32
    )
    kc_r = jnp.zeros((ring_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    ks_r = jnp.full((ring_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, jnp.float32)
    vc_r = jnp.zeros((ring_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    vs_r = jnp.full((ring_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, jnp.float32)

    q_start_290k = jnp.asarray([290_500], jnp.int32)
    kc_r, ks_r, vc_r, vs_r = scatter_chunk_kv_pages_int8(
        kc_r,
        ks_r,
        vc_r,
        vs_r,
        k_new[:1],
        v_new[:1],
        bt_ring,
        q_start_290k,
        ring_pages=ring_pages,
    )
    for t in range(t_q):
        pos = 290_500 + t
        phys = int(bt_ring[0, (pos // PAGE_SIZE) % ring_pages])
        off = pos % PAGE_SIZE
        assert np.array_equal(np.asarray(kc_r[phys, :, off, :]), np.asarray(k_i8[0, :, t, :]))
        assert np.array_equal(np.asarray(ks_r[phys, :, off]), np.asarray(k_sc[0, :, t]))
    print("\n[scatter_chunk_kv_pages_int8] PASS (unaligned + q_lens + 290.5K ring wrap)")


# ---------------------------------------------------------------------------
# 2. Interpret Parity Across Aligned & Unaligned q_starts, T_q, Local & Global
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("is_local", [True, False], ids=["local_1024", "global"])
@pytest.mark.parametrize("t_q", [73, 128, 256, 300])
def test_chunked_prefill_int8_interpret_parity_all_alignments(t_q: int, is_local: bool):
    """Verify Pallas chunked INT8 prefill across ALL aligned & unaligned q_starts + NaN poisoning."""
    (
        q,
        r,
        rel_proj,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        q_starts,
        _q_lens,
        gate,
        sinks,
    ) = _make_chunked_case(
        ALIGNED_AND_UNALIGNED_Q_STARTS,
        t_q,
        seed=t_q * 10 + (1 if is_local else 2),
        poison_unused_scales=True,
    )
    rel_proj_pre = prepare_rel_proj_prefill(rel_proj)

    pallas_fn = functools.partial(rel_chunked_prefill_int8_pallas, is_local=is_local)
    ref_fn = functools.partial(rel_chunked_prefill_int8_ref, is_local=is_local)

    res = check_interpret(
        pallas_fn,
        ref_fn,
        (
            q,
            r,
            rel_proj_pre,
            k_i8,
            k_scales,
            v_i8,
            v_scales,
            block_tables,
            q_starts,
            gate,
            sinks,
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(f"\n[chunked_prefill T_q={t_q} is_local={is_local} 8-starts] " + res.summary())


@pytest.mark.parametrize("is_local", [True, False], ids=["local_1024", "global"])
def test_chunked_prefill_int8_variable_qlens_and_tight_pages(is_local: bool):
    """Verify variable-length q_lens (incl. 0, partial block, full) with tight page allocation."""
    # Sequence 0 has q_start=73, q_len=55 -> q_valid_end=127 (page 0 only!), while T_q=256!
    # Sequence 1 has q_len=0 -> whole sequence inactive (0 DMAs, exact 0 output)!
    # Sequence 2 has q_start=1150, q_len=129 -> spans page 0..9 (unaligned 10-page near window)!
    # Sequence 3 has q_start=1280, q_len=256 -> aligned rem=0 + 2 far pages!
    q_starts_list = [73, 128, 1150, 1280]
    q_lens_list = [55, 0, 129, 256]
    t_q = 256
    # max_pages = 12 covers exact max(q_start + q_len) = 1536, NOT q_start + t_q for seq 2/3 if tight
    (
        q,
        r,
        rel_proj,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        block_tables,
        q_starts,
        q_lens,
        gate,
        sinks,
    ) = _make_chunked_case(
        q_starts_list,
        t_q,
        q_lens_list=q_lens_list,
        max_pages=12,
        seed=501 + (0 if is_local else 1),
        poison_unused_scales=True,
    )

    def pallas_fn(*args):
        *main_args, ql = args
        return rel_chunked_prefill_int8_pallas(
            *main_args, q_lens=ql, is_local=is_local
        )

    def ref_fn(*args):
        *main_args, ql = args
        return rel_chunked_prefill_int8_ref(
            *main_args, q_lens=ql, is_local=is_local
        )

    res = check_interpret(
        pallas_fn,
        ref_fn,
        (
            q,
            r,
            rel_proj,
            k_i8,
            k_scales,
            v_i8,
            v_scales,
            block_tables,
            q_starts,
            gate,
            sinks,
            q_lens,
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()

    # Explicitly confirm padded tail rows & q_len=0 sequence emit exact 0.0 (no NaN)
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got = rel_chunked_prefill_int8_pallas(
                q,
                r,
                rel_proj,
                k_i8,
                k_scales,
                v_i8,
                v_scales,
                block_tables,
                q_starts,
                gate,
                sinks,
                q_lens=q_lens,
                is_local=is_local,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    got_np = np.asarray(got, dtype=np.float32)
    assert not np.any(np.isnan(got_np))
    for b, ql in enumerate(q_lens_list):
        if ql < t_q:
            assert np.all(got_np[b, :, ql:, :] == 0.0), f"Non-zero tail for b={b}, q_len={ql}"
    print(f"\n[chunked_prefill variable q_lens is_local={is_local}] " + res.summary())


# ---------------------------------------------------------------------------
# 3. SWA Ring-Buffer Wrap-Around at q_starts = 290,500+ (Claude Code 291K)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ring_pages", [16, 25], ids=["ring16_pow2", "ring25_nonpow2"])
def test_swa_ring_buffer_wrap_at_290500(ring_pages: int):
    """Verify SWA ring_pages wrap at q_starts ~ 290,500 (aligned & unaligned) with NaN poisoning."""
    # Cover rem=0 (290_432 = 2269*128), rem=68 (290_500), rem=127 (290_559), and 291_000!
    q_starts_list = [290_432, 290_500, 290_559, 291_000]
    t_q = 200  # unaligned chunk > 1 page, spans up to 11 ring pages <= 16
    b_sz = len(q_starts_list)
    assert ring_pages >= min_swa_ring_pages(t_q)

    rng = np.random.default_rng(291_000 + ring_pages)
    num_pages = b_sz * ring_pages

    # Start with completely NaN-poisoned ring cache; populate ONLY active window + chunk tokens!
    k_cache_i8 = jnp.zeros((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    v_cache_i8 = jnp.zeros((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    k_scales = jnp.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, jnp.float32)
    v_scales = jnp.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, jnp.float32)
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(b_sz, ring_pages), jnp.int32
    )

    # Scatter the preceding 1024-token SWA history + the new 300-token chunk into the ring!
    history_len = REL_EXTENT
    k_hist = jnp.asarray(
        rng.normal(0, 0.4, size=(b_sz, KV_HEADS_PER_CHIP, history_len, HEAD_DIM)), jnp.bfloat16
    )
    v_hist = jnp.asarray(
        rng.normal(0, 0.4, size=(b_sz, KV_HEADS_PER_CHIP, history_len, HEAD_DIM)), jnp.bfloat16
    )
    k_chunk = jnp.asarray(
        rng.normal(0, 0.4, size=(b_sz, KV_HEADS_PER_CHIP, t_q, HEAD_DIM)), jnp.bfloat16
    )
    v_chunk = jnp.asarray(
        rng.normal(0, 0.4, size=(b_sz, KV_HEADS_PER_CHIP, t_q, HEAD_DIM)), jnp.bfloat16
    )

    q_starts = jnp.asarray(q_starts_list, jnp.int32)
    k_cache_i8, k_scales, v_cache_i8, v_scales = scatter_chunk_kv_pages_int8(
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        k_hist,
        v_hist,
        block_tables,
        q_starts - history_len,
        ring_pages=ring_pages,
    )
    k_cache_i8, k_scales, v_cache_i8, v_scales = scatter_chunk_kv_pages_int8(
        k_cache_i8,
        k_scales,
        v_cache_i8,
        v_scales,
        k_chunk,
        v_chunk,
        block_tables,
        q_starts,
        ring_pages=ring_pages,
    )

    q = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, t_q, HEAD_DIM)), jnp.bfloat16
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(b_sz, Q_HEADS_PER_CHIP, t_q, D_REL)), jnp.bfloat16
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, t_q, HEAD_DIM)), jnp.bfloat16
    )
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)

    pallas_fn = functools.partial(
        rel_chunked_prefill_int8_pallas, is_local=True, ring_pages=ring_pages
    )
    ref_fn = functools.partial(
        rel_chunked_prefill_int8_ref, is_local=True, ring_pages=ring_pages
    )

    res = check_interpret(
        pallas_fn,
        ref_fn,
        (
            q,
            r,
            rel_proj,
            k_cache_i8,
            k_scales,
            v_cache_i8,
            v_scales,
            block_tables,
            q_starts,
            gate,
            sinks,
        ),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()

    # Cross-check against dense single-shot local prefill on [hist || chunk] (position-shift invariant!)
    k_full = jnp.concatenate([k_hist, k_chunk], axis=2)
    v_full = jnp.concatenate([v_hist, v_chunk], axis=2)
    k_full_i8, k_full_sc, v_full_i8, v_full_sc = quantize_kv_int8(k_full, v_full)
    k_full_deq, v_full_deq = dequantize_kv_int8(k_full_i8, k_full_sc, v_full_i8, v_full_sc)
    q_full = jnp.pad(q, ((0, 0), (0, 0), (history_len, 0), (0, 0)))
    r_full = jnp.pad(r, ((0, 0), (0, 0), (history_len, 0), (0, 0)))
    gate_full = jnp.pad(gate, ((0, 0), (0, 0), (history_len, 0), (0, 0)))
    dense_ref = rel_prefill_attention_ref(
        q_full, r_full, k_full_deq, v_full_deq, rel_proj, gate_full, sinks, is_local=True
    )[:, :, history_len:, :]

    ring_ref = ref_fn(
        q, r, rel_proj, k_cache_i8, k_scales, v_cache_i8, v_scales, block_tables, q_starts, gate, sinks
    )
    diff_dense = np.abs(np.asarray(ring_ref, np.float32) - np.asarray(dense_ref, np.float32))
    assert float(diff_dense.max()) < 1e-3, f"Ring ref vs dense shift-invariant ref: {diff_dense.max()}"
    print(
        f"\n[SWA ring_pages={ring_pages} @290.5K] {res.summary()} | "
        f"vs dense shift-invariant max_abs={float(diff_dense.max()):.3e}"
    )


# ---------------------------------------------------------------------------
# 4. Multi-Chunk Equivalence: T=1536 in 3 Unaligned Chunks [300, 737, 499]
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "is_local,ring_pages",
    [(False, None), (True, None), (True, 16)],
    ids=["global", "local_linear", "local_ring16"],
)
def test_multi_chunk_equivalence_3_unaligned_chunks(is_local: bool, ring_pages: int | None):
    """Feed T=1536 in 3 unaligned chunks [300, 737, 499] and match full single-shot INT8 prefill."""
    chunks = [300, 737, 499]
    total_t = sum(chunks)
    assert total_t == 1536
    b_sz = 1
    max_pages = ring_pages if ring_pages is not None else (total_t // PAGE_SIZE)
    num_pages = b_sz * max_pages

    rng = np.random.default_rng(1536 + (0 if is_local else 100) + (ring_pages or 0))
    q_full = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, total_t, HEAD_DIM)), jnp.bfloat16
    )
    r_full = jnp.asarray(
        rng.normal(0, 0.3, size=(b_sz, Q_HEADS_PER_CHIP, total_t, D_REL)), jnp.bfloat16
    )
    k_full = jnp.asarray(
        rng.normal(0, 0.4, size=(b_sz, KV_HEADS_PER_CHIP, total_t, HEAD_DIM)), jnp.bfloat16
    )
    v_full = jnp.asarray(
        rng.normal(0, 0.4, size=(b_sz, KV_HEADS_PER_CHIP, total_t, HEAD_DIM)), jnp.bfloat16
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    rel_proj_pre = prepare_rel_proj_prefill(rel_proj)
    gate_full = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, total_t, HEAD_DIM)), jnp.bfloat16
    )
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)

    # Start with NaN-poisoned empty INT8 KV cache
    k_cache_i8 = jnp.zeros((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    v_cache_i8 = jnp.zeros((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    k_scales = jnp.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, jnp.float32)
    v_scales = jnp.full((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), np.nan, jnp.float32)
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages), jnp.int32
    )

    chunk_outputs = []
    pos = 0
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            for c_len in chunks:
                q_c = q_full[:, :, pos : pos + c_len, :]
                r_c = r_full[:, :, pos : pos + c_len, :]
                k_c = k_full[:, :, pos : pos + c_len, :]
                v_c = v_full[:, :, pos : pos + c_len, :]
                g_c = gate_full[:, :, pos : pos + c_len, :]
                q_starts = jnp.full((b_sz,), pos, dtype=jnp.int32)

                k_cache_i8, k_scales, v_cache_i8, v_scales = scatter_chunk_kv_pages_int8(
                    k_cache_i8,
                    k_scales,
                    v_cache_i8,
                    v_scales,
                    k_c,
                    v_c,
                    block_tables,
                    q_starts,
                    ring_pages=ring_pages,
                )
                out_c = rel_chunked_prefill_int8_pallas(
                    q_c,
                    r_c,
                    rel_proj_pre,
                    k_cache_i8,
                    k_scales,
                    v_cache_i8,
                    v_scales,
                    block_tables,
                    q_starts,
                    g_c,
                    sinks,
                    is_local=is_local,
                    ring_pages=ring_pages,
                )
                chunk_outputs.append(out_c)
                pos += c_len
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    got_concat = jnp.concatenate(chunk_outputs, axis=2)  # (B, 12, 1536, 128) bf16

    # Ground truth 1: full single-shot INT8 prefill (exact dequantized K/V -> rel_prefill_attention_ref)
    k_i8_all, k_sc_all, v_i8_all, v_sc_all = quantize_kv_int8(k_full, v_full)
    k_deq_all, v_deq_all = dequantize_kv_int8(k_i8_all, k_sc_all, v_i8_all, v_sc_all)
    ref_int8_full = rel_prefill_attention_ref(
        q_full, r_full, k_deq_all, v_deq_all, rel_proj, gate_full, sinks, is_local=is_local
    )

    # Ground truth 2: full single-shot BF16 prefill (quantization accuracy check)
    ref_bf16_full = rel_prefill_attention_ref(
        q_full, r_full, k_full, v_full, rel_proj, gate_full, sinks, is_local=is_local
    )

    got_np = np.asarray(got_concat, np.float32)
    ref_i8_np = np.asarray(ref_int8_full, np.float32)
    ref_bf16_np = np.asarray(ref_bf16_full, np.float32)

    assert not np.any(np.isnan(got_np)), "NaN in multi-chunk output"
    diff_i8 = np.abs(got_np - ref_i8_np)
    cos_i8 = _cosine_similarity(got_np, ref_i8_np)
    cos_bf16 = _cosine_similarity(got_np, ref_bf16_np)
    assert np.allclose(got_np, ref_i8_np, rtol=2e-2, atol=2e-2), (
        f"Multi-chunk vs single-shot INT8 mismatch: max_abs={diff_i8.max():.4e}"
    )
    assert cos_bf16 > 0.999, f"Multi-chunk INT8 vs BF16 cosine {cos_bf16:.6f} <= 0.999"

    # Also verify single-shot Pallas call (when non-ring) matches 3-chunk Pallas call closely
    single_shot_note = ""
    if ring_pages is None:
        try:
            with pltpu.force_tpu_interpret_mode(params):
                got_single = rel_chunked_prefill_int8_pallas(
                    q_full,
                    r_full,
                    rel_proj_pre,
                    k_cache_i8,
                    k_scales,
                    v_cache_i8,
                    v_scales,
                    block_tables,
                    jnp.zeros((b_sz,), jnp.int32),
                    gate_full,
                    sinks,
                    is_local=is_local,
                )
        finally:
            pltpu.reset_tpu_interpret_mode_state()
        diff_single = np.abs(got_np - np.asarray(got_single, np.float32))
        assert np.allclose(got_np, np.asarray(got_single, np.float32), rtol=2e-2, atol=2e-2)
        single_shot_note = f" | vs 1-shot Pallas max_abs={float(diff_single.max()):.3e}"

    print(
        f"\n[multi-chunk 300+737+499=1536 is_local={is_local} ring={ring_pages}] PASS | "
        f"vs INT8 ref max_abs={float(diff_i8.max()):.3e}, mean_abs={float(diff_i8.mean()):.3e}, "
        f"cos_i8={cos_i8:.6f}, cos_bf16={cos_bf16:.6f}{single_shot_note}"
    )


# ---------------------------------------------------------------------------
# 5. /maxkernel Entrypoints Check
# ---------------------------------------------------------------------------
def test_maxkernel_entrypoints_chunked_prefill_int8():
    """Verify /maxkernel computation/get_inputs & local_computation match Pallas kernel."""
    glob_inputs = get_inputs(batch_size=1, chunk_len=256, prefix_len=1150, max_pages=16, seed=31)
    res_g = check_interpret(
        functools.partial(rel_chunked_prefill_int8_pallas, is_local=False),
        computation,
        glob_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_g.passed, res_g.summary()

    loc_inputs = get_local_inputs(batch_size=1, chunk_len=256, prefix_len=1150, max_pages=16, seed=32)
    res_l = check_interpret(
        functools.partial(rel_chunked_prefill_int8_pallas, is_local=True),
        local_computation,
        loc_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_l.passed, res_l.summary()
    print("\n[maxkernel global chunked INT8] " + res_g.summary())
    print("[maxkernel local  chunked INT8] " + res_l.summary())


# ---------------------------------------------------------------------------
# 6. Real Mosaic TPU v5p AOT Compilation @ Claude Code 291K Shapes + Roofline
# ---------------------------------------------------------------------------
def test_aot_v5p_claude_code_291k_chunked_prefill_and_roofline():
    """AOT-compile 2K-on-291K chunked INT8 prefill (local, ring, global, scatter) on TPU v5p."""
    b_sz = 1
    t_q = 2048
    prefix_len = 291_000
    max_pages = 2560       # 327,680 max context tokens (> 291K + 2K)
    num_pages = 2560
    ring_pages_pow2 = 32   # >= 9 + ceil(2048/128) = 25; O(1) SWA ring buffer (4096 tokens)
    ring_pages_exact = 25  # exact non-power-of-2 minimum for T_q=2048

    q_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, t_q, HEAD_DIM), jnp.bfloat16)
    r_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, t_q, D_REL), jnp.bfloat16)
    proj_s = jax.ShapeDtypeStruct((D_REL, PREFILL_REL_PROJ_COLS), jnp.bfloat16)
    gate_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, t_q, HEAD_DIM), jnp.bfloat16)
    sinks_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)
    q_starts_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
    q_lens_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)

    # Full 327K paged INT8 KV pool (global / linear local)
    ki_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    ks_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    vi_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    vs_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    bt_s = jax.ShapeDtypeStruct((b_sz, max_pages), jnp.int32)

    # Compact O(1) SWA ring pool (32 pages = 4096 tokens)
    ki_r_s = jax.ShapeDtypeStruct((ring_pages_pow2, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    ks_r_s = jax.ShapeDtypeStruct((ring_pages_pow2, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    vi_r_s = jax.ShapeDtypeStruct((ring_pages_pow2, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    vs_r_s = jax.ShapeDtypeStruct((ring_pages_pow2, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    bt_r_s = jax.ShapeDtypeStruct((b_sz, ring_pages_pow2), jnp.int32)

    # Non-power-of-2 ring pool (25 pages)
    ki_r25_s = jax.ShapeDtypeStruct((ring_pages_exact, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    ks_r25_s = jax.ShapeDtypeStruct((ring_pages_exact, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    vi_r25_s = jax.ShapeDtypeStruct((ring_pages_exact, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    vs_r25_s = jax.ShapeDtypeStruct((ring_pages_exact, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    bt_r25_s = jax.ShapeDtypeStruct((b_sz, ring_pages_exact), jnp.int32)

    # 1. Global chunked INT8 prefill (2560 pages = 327K max ctx)
    # Note: temp_bytes (~6.5 MB) is strictly the lane-tiling buffer for r (1, 12, 2048, 16->128)
    # matching dense rel_prefill_attention_pallas (~6.49 MB) — zero copies of the 173 MB KV pool!
    aot_global = check_aot(
        functools.partial(rel_chunked_prefill_int8_pallas, is_local=False),
        (q_s, r_s, proj_s, ki_s, ks_s, vi_s, vs_s, bt_s, q_starts_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_global.generated_code_bytes > 0
    assert aot_global.temp_bytes <= 8 * 1024 * 1024, f"Unexpected temp in global: {aot_global.temp_bytes} B"

    # 2. Local chunked INT8 prefill (linear 2560 pages)
    aot_local = check_aot(
        functools.partial(rel_chunked_prefill_int8_pallas, is_local=True),
        (q_s, r_s, proj_s, ki_s, ks_s, vi_s, vs_s, bt_s, q_starts_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_local.generated_code_bytes > 0
    assert aot_local.temp_bytes <= 8 * 1024 * 1024, f"Unexpected temp in local: {aot_local.temp_bytes} B"

    # 3. Local SWA ring_pages=32 with dynamic q_lens
    def _local_ring32_qlens(q_, r_, p_, ki_, ks_, vi_, vs_, bt_, qs_, g_, s_, ql_):
        return rel_chunked_prefill_int8_pallas(
            q_, r_, p_, ki_, ks_, vi_, vs_, bt_, qs_, g_, s_,
            q_lens=ql_, is_local=True, ring_pages=ring_pages_pow2,
        )

    aot_local_ring32 = check_aot(
        _local_ring32_qlens,
        (q_s, r_s, proj_s, ki_r_s, ks_r_s, vi_r_s, vs_r_s, bt_r_s, q_starts_s, gate_s, sinks_s, q_lens_s),
        target="v5p",
    )
    assert aot_local_ring32.generated_code_bytes > 0
    assert aot_local_ring32.temp_bytes <= 8 * 1024 * 1024

    # 4. Local SWA non-power-of-2 ring_pages=25
    aot_local_ring25 = check_aot(
        functools.partial(
            rel_chunked_prefill_int8_pallas, is_local=True, ring_pages=ring_pages_exact
        ),
        (q_s, r_s, proj_s, ki_r25_s, ks_r25_s, vi_r25_s, vs_r25_s, bt_r25_s, q_starts_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_local_ring25.generated_code_bytes > 0

    # 5. scatter_chunk_kv_pages_int8 AOT compilation (global 2560 pages & SWA ring32)
    k_new_s = jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, t_q, HEAD_DIM), jnp.bfloat16)
    v_new_s = jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, t_q, HEAD_DIM), jnp.bfloat16)
    aot_scatter_global = check_aot(
        scatter_chunk_kv_pages_int8,
        (ki_s, ks_s, vi_s, vs_s, k_new_s, v_new_s, bt_s, q_starts_s),
        target="v5p",
    )
    assert aot_scatter_global.generated_code_bytes > 0

    def _scatter_ring32(ki_, ks_, vi_, vs_, kn_, vn_, bt_, qs_, ql_):
        return scatter_chunk_kv_pages_int8(
            ki_, ks_, vi_, vs_, kn_, vn_, bt_, qs_, q_lens=ql_, ring_pages=ring_pages_pow2
        )

    aot_scatter_ring32 = check_aot(
        _scatter_ring32,
        (ki_r_s, ks_r_s, vi_r_s, vs_r_s, k_new_s, v_new_s, bt_r_s, q_starts_s, q_lens_s),
        target="v5p",
    )
    assert aot_scatter_ring32.generated_code_bytes > 0

    # Verify zero unexpected HBM padding on 2560-page INT8 KV + scales pool
    expected_kv_hbm = num_pages * KV_HEADS_PER_CHIP * PAGE_SIZE * INT8_KV_BYTES_PER_HEAD_TOKEN
    # Q + gate + R + rel_proj + bt + q_starts + sinks ~ 13.5 MB
    assert aot_global.argument_bytes - expected_kv_hbm < 16 * 1024 * 1024

    # -----------------------------------------------------------------------
    # Roofline Analysis: 2K chunk (T_q=2048) appended onto 291K cached Claude Code session
    # on 1 TPU v5p chip (TP=4: 12Q/2KV, 459 BF16 TFLOPS, 2765 GB/s HBM3)
    # -----------------------------------------------------------------------
    num_q_blocks = t_q // PREFILL_BQ  # 16 Q blocks
    q_r_gate_out_bytes = b_sz * (
        3 * Q_HEADS_PER_CHIP * t_q * HEAD_DIM * 2 + Q_HEADS_PER_CHIP * t_q * D_REL * 2
    )

    # Global layer (is_local=False):
    # Each query t in 0..T_q-1 attends to (prefix_len + t + 1) keys.
    eff_pairs_global = t_q * prefix_len + t_q * (t_q + 1) // 2
    flops_global = b_sz * Q_HEADS_PER_CHIP * (
        4 * eff_pairs_global * HEAD_DIM + 2 * t_q * D_REL * PREFILL_REL_PROJ_COLS
    )
    # Each of the 16 Q blocks sweeps an average of (prefix_len + T_q/2) KV tokens from HBM3.
    avg_kv_toks_global = prefix_len + t_q // 2
    kv_bytes_global_int8 = (
        b_sz * num_q_blocks * KV_HEADS_PER_CHIP * avg_kv_toks_global * INT8_KV_BYTES_PER_HEAD_TOKEN
    )
    kv_bytes_global_bf16 = (
        b_sz * num_q_blocks * KV_HEADS_PER_CHIP * avg_kv_toks_global * BF16_KV_BYTES_PER_HEAD_TOKEN
    )
    roof_global_int8 = roofline_report(
        flops_global, kv_bytes_global_int8 + q_r_gate_out_bytes, target="v5p"
    )
    roof_global_bf16 = roofline_report(
        flops_global, kv_bytes_global_bf16 + q_r_gate_out_bytes, target="v5p"
    )

    # Local SWA layer (is_local=True, window=1024):
    eff_pairs_local = t_q * REL_EXTENT
    flops_local = b_sz * Q_HEADS_PER_CHIP * (
        4 * eff_pairs_local * HEAD_DIM + 2 * t_q * D_REL * PREFILL_REL_PROJ_COLS
    )
    # Each of the 16 Q blocks reads at most 10 near pages (1280 tokens)
    kv_bytes_local_int8 = (
        b_sz * num_q_blocks * KV_HEADS_PER_CHIP * (10 * PAGE_SIZE) * INT8_KV_BYTES_PER_HEAD_TOKEN
    )
    roof_local_int8 = roofline_report(
        flops_local, kv_bytes_local_int8 + q_r_gate_out_bytes, target="v5p"
    )

    # Full 48-layer Inkling 2 Small (8 global + 40 local SWA) attention TTFT floor
    n_global = len(GLOBAL_LAYER_IDS)
    n_local = len(LOCAL_LAYER_IDS)
    total_attn_ttft_ms = (
        n_global * roof_global_int8.floor_us + n_local * roof_local_int8.floor_us
    ) / 1000.0

    # Full 291K+2K session KV memory footprint across 4-chip v5p-8 (8 global + 40 SWA ring32)
    total_ctx = prefix_len + t_q
    cluster_global_kv_gib = (
        n_global * NUM_KV_HEADS * total_ctx * INT8_KV_BYTES_PER_HEAD_TOKEN / (1024**3)
    )
    cluster_local_ring_kv_gib = (
        n_local * NUM_KV_HEADS * (ring_pages_pow2 * PAGE_SIZE) * INT8_KV_BYTES_PER_HEAD_TOKEN
        / (1024**3)
    )
    cluster_total_kv_gib = cluster_global_kv_gib + cluster_local_ring_kv_gib
    cluster_bf16_noring_gib = (
        (n_global + n_local) * NUM_KV_HEADS * total_ctx * BF16_KV_BYTES_PER_HEAD_TOKEN / (1024**3)
    )

    assert roof_global_int8.bottleneck == "compute"
    assert roof_local_int8.bottleneck == "compute"

    print("\n--- TPU v5p AOT Compilation (Claude Code 291K: B=1, T_q=2048, max_pages=2560=327K) ---")
    print("[global INT8 327K]        " + aot_global.summary())
    print("[local  INT8 327K]        " + aot_local.summary())
    print("[local  INT8 ring32+qlen] " + aot_local_ring32.summary())
    print("[local  INT8 ring25]      " + aot_local_ring25.summary())
    print("[scatter INT8 327K]       " + aot_scatter_global.summary())
    print("[scatter INT8 ring32]     " + aot_scatter_ring32.summary())
    print(
        f"--- Roofline: 2K Chunk (T_q={t_q}) Appended onto {prefix_len:,}-Token Session (1x v5p) ---"
    )
    print(f"[global layer INT8]       {roof_global_int8.summary()}")
    print(
        f"[global layer BF16 HBM]   {roof_global_bf16.summary()} "
        f"(INT8 cuts KV HBM3 reads {kv_bytes_global_bf16 / kv_bytes_global_int8:.2f}x: "
        f"{kv_bytes_global_bf16 / 1e9:.2f} GB -> {kv_bytes_global_int8 / 1e9:.2f} GB)"
    )
    print(f"[local  layer INT8 SWA]   {roof_local_int8.summary()}")
    print(
        f"[48-layer Attn TTFT]      {total_attn_ttft_ms:.2f} ms "
        f"({n_global}x global {n_global * roof_global_int8.floor_us / 1e3:.2f} ms + "
        f"{n_local}x local {n_local * roof_local_int8.floor_us / 1e3:.2f} ms)"
    )
    print(
        f"[4-chip 291K KV HBM3]     {cluster_total_kv_gib:.2f} GiB cluster "
        f"({cluster_total_kv_gib / 4:.2f} GiB/chip: {cluster_global_kv_gib:.2f} GiB global + "
        f"{cluster_local_ring_kv_gib:.2f} GiB 40x SWA ring32) vs "
        f"{cluster_bf16_noring_gib:.2f} GiB BF16 dense "
        f"({cluster_bf16_noring_gib / cluster_total_kv_gib:.1f}x smaller!)"
    )
