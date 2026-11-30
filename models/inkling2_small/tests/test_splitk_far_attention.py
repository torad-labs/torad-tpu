"""$0 verification tests for Inkling 2 Small Split-K Long-Context Attention on TPU v5p."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.splitk_far_attention import (
    ALLOWED_NUM_SPLITS,
    choose_num_splits,
    far_paged_decode_splitk_pallas,
    global_splitk_paged_decode_pallas,
    splitk_merge_gate_sink_pallas,
)
from models.inkling2_small.ref.far_and_prefill_attention import (
    global_paged_decode_attention_ref,
)
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    prepare_rel_proj_rev_padded,
)
from models.inkling2_small.ref.splitk_far_attention import (
    computation,
    far_paged_decode_splitk_ref,
    get_inputs,
    global_splitk_paged_decode_ref,
    splitk_merge_gate_sink_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)

MIXED_SEQ_LENS = [1, 512, 1024, 1025, 1153, 1600, 2300, 4096]


def _make_decode_case(seq_lens_list: list[int], max_pages: int = 32, seed: int = 42):
    rng = np.random.default_rng(seed)
    b_sz = len(seq_lens_list)
    num_pages = b_sz * max_pages
    q = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    r = jnp.asarray(rng.normal(0, 0.3, size=(b_sz, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16)
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)), jnp.bfloat16
    )
    v_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)), jnp.bfloat16
    )
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages), jnp.int32
    )
    seq_lens = jnp.asarray(seq_lens_list, jnp.int32)
    gate = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)
    return q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks


# ---------------------------------------------------------------------------
# 1. Split-K Heuristic Tests (`choose_num_splits`)
# ---------------------------------------------------------------------------
def test_choose_num_splits_heuristic_v5p():
    """Verify Split-K heuristic picks powers of 2 in {1,2,4,8,16} with proper v5p scaling."""
    # Tiny / short contexts must never over-split
    for b in (1, 2, 4, 8, 32):
        for ctx in (1, 512, 1024, 2048, 4096):
            s = choose_num_splits(b, ctx, h_kv=KV_HEADS_PER_CHIP)
            assert s == 1, f"Over-split at B={b}, ctx={ctx}: got {s}"

    # Low-batch long-context decode saturates v5p dual TensorCores + 2,765 GB/s HBM3
    assert choose_num_splits(1, 8192, h_kv=2) == 2
    assert choose_num_splits(1, 16384, h_kv=2) == 4
    assert choose_num_splits(1, 32768, h_kv=2) == 8
    assert choose_num_splits(1, 65536, h_kv=2) == 16
    assert choose_num_splits(1, 131072, h_kv=2) == 16

    assert choose_num_splits(4, 16384, h_kv=2) == 4
    assert choose_num_splits(4, 32768, h_kv=2) == 4
    assert choose_num_splits(4, 65536, h_kv=2) == 4

    assert choose_num_splits(8, 32768, h_kv=2) == 2
    assert choose_num_splits(16, 65536, h_kv=2) == 1
    assert choose_num_splits(32, 131072, h_kv=2) == 1

    # Always returns a valid power of 2 in ALLOWED_NUM_SPLITS
    for b in (1, 2, 3, 4, 6, 8, 12, 16, 32, 64):
        for ctx in (100, 1024, 1025, 4096, 10000, 32768, 65536, 131072):
            s = choose_num_splits(b, ctx, h_kv=2)
            assert s in ALLOWED_NUM_SPLITS


# ---------------------------------------------------------------------------
# 2. Standalone Split-K Far Paged Decode Interpret Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_splits", [1, 2, 4, 8], ids=["s1", "s2", "s4", "s8"])
def test_far_paged_decode_splitk_interpret_parity(num_splits: int):
    """Verify per-split out_part & lse_part against pure-JAX Split-K ref with race checks."""
    q, _r, _rel_proj, k_cache, v_cache, block_tables, seq_lens, _gate, _sinks = _make_decode_case(
        MIXED_SEQ_LENS, max_pages=32, seed=100 + num_splits
    )

    ref_out, ref_lse = far_paged_decode_splitk_ref(
        q, k_cache, v_cache, block_tables, seq_lens, num_splits=num_splits
    )

    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out, got_lse = far_paged_decode_splitk_pallas(
                q, k_cache, v_cache, block_tables, seq_lens, num_splits=num_splits
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    got_out_np = np.asarray(got_out, dtype=np.float32)
    ref_out_np = np.asarray(ref_out, dtype=np.float32)
    got_lse_np = np.asarray(got_lse, dtype=np.float32)
    ref_lse_np = np.asarray(ref_lse, dtype=np.float32)

    assert got_out_np.shape == (len(MIXED_SEQ_LENS), Q_HEADS_PER_CHIP, num_splits, HEAD_DIM)
    assert got_lse_np.shape == (len(MIXED_SEQ_LENS), Q_HEADS_PER_CHIP, num_splits)
    assert not np.any(np.isnan(got_out_np)), "NaN in Split-K out_part"
    assert not np.any(np.isnan(got_lse_np)), "NaN in Split-K lse_part"

    # Empty splits must match exact 0.0 output and -inf LSE
    empty_mask = np.isneginf(ref_lse_np)
    assert np.any(empty_mask), "Expected empty splits in mixed seq_lens test"
    assert np.all(np.isneginf(got_lse_np[empty_mask]))
    assert np.all(got_out_np[empty_mask] == 0.0)

    # Active splits must match FP32 reference tightly
    active_mask = ~empty_mask
    assert np.any(active_mask), "Expected active splits in mixed seq_lens test"
    out_diff = np.abs(got_out_np[active_mask] - ref_out_np[active_mask])
    lse_diff = np.abs(got_lse_np[active_mask] - ref_lse_np[active_mask])
    assert np.allclose(got_out_np[active_mask], ref_out_np[active_mask], rtol=2e-2, atol=2e-2)
    assert np.allclose(got_lse_np[active_mask], ref_lse_np[active_mask], rtol=2e-2, atol=2e-2)
    print(
        f"\n[far_splitk S={num_splits}] PASS | active_splits={int(active_mask.sum())}, "
        f"empty_splits={int(empty_mask.sum())} | "
        f"out max_abs={out_diff.max():.3e}, lse max_abs={lse_diff.max():.3e}"
    )


# ---------------------------------------------------------------------------
# 3. Standalone Fused Split-K Merge + Gate Sink Interpret Parity (Edge Cases)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_splits", [1, 2, 4, 8, 16], ids=["s1", "s2", "s4", "s8", "s16"])
def test_splitk_merge_gate_sink_edge_cases_interpret(num_splits: int):
    """Verify merge kernel with all-empty (-inf & -1e30), partial-empty, and extreme LSEs."""
    rng = np.random.default_rng(700 + num_splits)
    b_sz = 4
    out_near = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.float32
    )
    lse_near = jnp.asarray(rng.normal(2.0, 1.5, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)
    out_parts_np = rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, num_splits, HEAD_DIM)).astype(
        np.float32
    )
    lse_parts_np = rng.normal(1.5, 2.0, size=(b_sz, Q_HEADS_PER_CHIP, num_splits)).astype(
        np.float32
    )

    # Seq 0: ALL splits empty with -inf
    out_parts_np[0] = 0.0
    lse_parts_np[0] = -np.inf
    # Seq 1: ALL splits empty with -1e30 sentinel
    out_parts_np[1] = 0.0
    lse_parts_np[1] = -1e30
    # Seq 2: half splits empty (-inf), half active with large LSE dominating near
    half = max(1, num_splits // 2)
    lse_parts_np[2, :, :half] += 15.0
    if half < num_splits:
        out_parts_np[2, :, half:] = 0.0
        lse_parts_np[2, :, half:] = -np.inf
    # Seq 3: all splits active with very negative LSEs (near dominates)
    lse_parts_np[3] -= 20.0

    out_parts = jnp.asarray(out_parts_np, jnp.float32)
    lse_parts = jnp.asarray(lse_parts_np, jnp.float32)
    gate = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)

    res = check_interpret(
        splitk_merge_gate_sink_pallas,
        splitk_merge_gate_sink_ref,
        (out_near, lse_near, out_parts, lse_parts, gate, sinks),
        rtol=1e-2,
        atol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(f"\n[splitk_merge edge-cases S={num_splits}] " + res.summary())


def test_splitk_merge_packed_and_large_splits_fori_loop():
    """Verify packed (8,128) tile merge API and num_splits=32 fori_loop path (interpret + v5p AOT)."""
    num_splits = 32
    b_sz = 1
    h_kv = KV_HEADS_PER_CHIP
    gqa = Q_HEADS_PER_CHIP // h_kv
    rng = np.random.default_rng(909)

    out_near = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.float32)
    lse_near = jnp.asarray(rng.normal(1.0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)
    out_parts_np = rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, num_splits, HEAD_DIM)).astype(
        np.float32
    )
    lse_parts_np = rng.normal(0.5, 1.5, size=(b_sz, Q_HEADS_PER_CHIP, num_splits)).astype(np.float32)
    # Mark last 10 splits empty
    out_parts_np[:, :, 22:] = 0.0
    lse_parts_np[:, :, 22:] = -np.inf
    out_parts = jnp.asarray(out_parts_np, jnp.float32)
    lse_parts = jnp.asarray(lse_parts_np, jnp.float32)
    gate = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)

    # Pack all inputs to exact (8, 128) tiles
    pad_gqa = 8 - gqa
    out_near_p = jnp.pad(
        out_near.reshape(b_sz, h_kv, gqa, HEAD_DIM), ((0, 0), (0, 0), (0, pad_gqa), (0, 0))
    )
    lse_near_p = jnp.broadcast_to(
        jnp.pad(lse_near.reshape(b_sz, h_kv, gqa, 1), ((0, 0), (0, 0), (0, pad_gqa), (0, 0))),
        (b_sz, h_kv, 8, HEAD_DIM),
    )
    out_parts_p = jnp.pad(
        jnp.transpose(
            out_parts.reshape(b_sz, h_kv, gqa, num_splits, HEAD_DIM), (0, 1, 3, 2, 4)
        ),
        ((0, 0), (0, 0), (0, 0), (0, pad_gqa), (0, 0)),
    )
    lse_parts_p = jnp.broadcast_to(
        jnp.pad(
            jnp.transpose(lse_parts.reshape(b_sz, h_kv, gqa, num_splits), (0, 1, 3, 2))[..., None],
            ((0, 0), (0, 0), (0, 0), (0, pad_gqa), (0, 0)),
            constant_values=-jnp.inf,
        ),
        (b_sz, h_kv, num_splits, 8, HEAD_DIM),
    )
    gate_p = jnp.pad(
        gate.reshape(b_sz, h_kv, gqa, HEAD_DIM), ((0, 0), (0, 0), (0, pad_gqa), (0, 0))
    )
    sinks_p = jnp.broadcast_to(
        jnp.pad(sinks.reshape(b_sz, h_kv, gqa, 1), ((0, 0), (0, 0), (0, pad_gqa), (0, 0))),
        (b_sz, h_kv, 8, HEAD_DIM),
    )

    def packed_merge_unpacked_out(on_p, ln_p, op_p, lp_p, g_p, s_p):
        res_p = splitk_merge_gate_sink_pallas(on_p, ln_p, op_p, lp_p, g_p, s_p, return_packed=True)
        return res_p[:, :, :gqa, :].reshape(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)

    def ref_fn(_on_p, _ln_p, _op_p, _lp_p, _g_p, _s_p):
        return splitk_merge_gate_sink_ref(out_near, lse_near, out_parts, lse_parts, gate, sinks)

    res = check_interpret(
        packed_merge_unpacked_out,
        ref_fn,
        (out_near_p, lse_near_p, out_parts_p, lse_parts_p, gate_p, sinks_p),
        rtol=1e-2,
        atol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()

    # Verify v5p AOT on S=32 (fori_loop branch) and S=1 (single-split boundary) both give temp=0 B
    for s_test in (1, 32):
        tile_f32_s = jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.float32)
        tile_bf16_s = jax.ShapeDtypeStruct((b_sz, h_kv, 8, HEAD_DIM), jnp.bfloat16)
        parts_f32_s = jax.ShapeDtypeStruct((b_sz, h_kv, s_test, 8, HEAD_DIM), jnp.float32)
        aot_m = check_aot(
            functools.partial(splitk_merge_gate_sink_pallas, return_packed=True),
            (tile_f32_s, tile_f32_s, parts_f32_s, parts_f32_s, tile_bf16_s, tile_f32_s),
            target="v5p",
        )
        assert aot_m.generated_code_bytes > 0
        assert aot_m.temp_bytes == 0
        print(f"\n[splitk_merge packed AOT S={s_test}] {aot_m.summary()}")

    print("\n[splitk_merge packed + S=32 fori_loop interpret] " + res.summary())


# ---------------------------------------------------------------------------
# 4. End-to-End Global Split-K Paged Decode Parity vs `global_paged_decode_attention_ref`
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_splits", [1, 2, 4, 8], ids=["s1", "s2", "s4", "s8"])
def test_global_splitk_paged_decode_interpret_parity(num_splits: int):
    """Verify full global_splitk_paged_decode_pallas across mixed seq_lens vs dense global ref."""
    q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks = _make_decode_case(
        MIXED_SEQ_LENS, max_pages=32, seed=300 + num_splits
    )
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)

    # First verify pure-JAX Split-K ref matches monolithic dense global ref
    ref_dense = global_paged_decode_attention_ref(
        q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks
    )
    ref_splitk = global_splitk_paged_decode_ref(
        q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks, num_splits=num_splits
    )
    ref_diff = np.abs(
        np.asarray(ref_dense, dtype=np.float32) - np.asarray(ref_splitk, dtype=np.float32)
    )
    assert np.allclose(
        np.asarray(ref_dense, dtype=np.float32),
        np.asarray(ref_splitk, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
    ), f"Split-K ref diverged from dense ref: max_abs={ref_diff.max():.3e}"

    def pallas_global_splitk(q_, r_, proj_rev_, kc_, vc_, bt_, sl_, g_, s_):
        return global_splitk_paged_decode_pallas(
            q_, r_, proj_rev_, kc_, vc_, bt_, sl_, g_, s_, num_splits=num_splits
        )

    def ref_global_dense(q_, r_, _proj_rev, kc_, vc_, bt_, sl_, g_, s_):
        return global_paged_decode_attention_ref(
            q_, r_, rel_proj, kc_, vc_, bt_, sl_, g_, s_
        )

    res = check_interpret(
        pallas_global_splitk,
        ref_global_dense,
        (q, r, rel_proj_rev_pad, k_cache, v_cache, block_tables, seq_lens, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(
        f"\n[global_splitk S={num_splits}] "
        + res.summary()
        + f" (ref_vs_dense max_abs={ref_diff.max():.3e})"
    )


def test_global_splitk_raw_rel_proj_auto_splits_and_maxkernel_entrypoints():
    """Verify raw (16, 1024) rel_proj, auto num_splits=None, and /maxkernel computation/get_inputs."""
    inputs = get_inputs(batch_size=1, max_pages=24, seed=77)
    res = check_interpret(
        global_splitk_paged_decode_pallas,
        computation,
        inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print("\n[maxkernel entrypoint raw rel_proj + auto splits] " + res.summary())


# ---------------------------------------------------------------------------
# 5. Real Mosaic TPU v5p AOT Compilation & Long-Context Roofline Reports
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("b_sz", "ctx_len", "num_splits"),
    [
        (1, 32768, 8),    # 256 pages, 1x2x8 = 16 parallel programs
        (4, 16384, 4),    # 128 pages/seq, 4x2x4 = 32 parallel programs
        (1, 131072, 16),  # 1024 pages (128K ctx), 1x2x16 = 32 parallel programs
    ],
    ids=["B1_ctx32K_S8", "B4_ctx16K_S4", "B1_ctx128K_S16"],
)
def test_aot_v5p_splitk_long_context_and_roofline(b_sz: int, ctx_len: int, num_splits: int):
    """AOT-compile Split-K far, packed merge (temp=0 B), and full global decode on TPU v5p."""
    max_pages = ctx_len // PAGE_SIZE
    num_pages = b_sz * max_pages
    assert choose_num_splits(b_sz, ctx_len, h_kv=KV_HEADS_PER_CHIP) == num_splits

    q_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    r_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16)
    proj_rev_s = jax.ShapeDtypeStruct((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16)
    kc_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16)
    vc_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16)
    bt_s = jax.ShapeDtypeStruct((b_sz, max_pages), jnp.int32)
    sl_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
    gate_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    sinks_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)

    # 1. Split-K Far Decode (packed zero-reshape output)
    far_packed_fn = functools.partial(
        far_paged_decode_splitk_pallas, num_splits=num_splits, return_packed=True
    )
    aot_far_packed = check_aot(far_packed_fn, (q_s, kc_s, vc_s, bt_s, sl_s), target="v5p")
    assert aot_far_packed.generated_code_bytes > 0

    # 2. Split-K Far Decode (public unpacked API)
    far_public_fn = functools.partial(
        far_paged_decode_splitk_pallas, num_splits=num_splits, return_packed=False
    )
    aot_far_public = check_aot(far_public_fn, (q_s, kc_s, vc_s, bt_s, sl_s), target="v5p")
    assert aot_far_public.generated_code_bytes > 0

    # 3. Fused Merge + Gate Sink on packed (8, 128) tiles -> zero temp HBM allocation!
    tile_f32_s = jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, 8, HEAD_DIM), jnp.float32)
    tile_bf16_s = jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, 8, HEAD_DIM), jnp.bfloat16)
    parts_f32_s = jax.ShapeDtypeStruct(
        (b_sz, KV_HEADS_PER_CHIP, num_splits, 8, HEAD_DIM), jnp.float32
    )
    merge_packed_fn = functools.partial(splitk_merge_gate_sink_pallas, return_packed=True)
    aot_merge_packed = check_aot(
        merge_packed_fn,
        (tile_f32_s, tile_f32_s, parts_f32_s, parts_f32_s, tile_bf16_s, tile_f32_s),
        target="v5p",
    )
    assert aot_merge_packed.generated_code_bytes > 0
    assert aot_merge_packed.temp_bytes == 0, (
        f"Expected 0 B temp for packed splitk_merge_gate_sink_pallas, got {aot_merge_packed.temp_bytes}"
    )

    # 4. End-to-End Global Split-K Decode (3 kernels: near + splitk far + fused merge)
    global_fn = functools.partial(global_splitk_paged_decode_pallas, num_splits=num_splits)
    aot_global = check_aot(
        global_fn,
        (q_s, r_s, proj_rev_s, kc_s, vc_s, bt_s, sl_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_global.generated_code_bytes > 0

    # Long-context v5p roofline analysis
    far_tokens = ctx_len - REL_EXTENT
    far_kv_bytes = b_sz * KV_HEADS_PER_CHIP * far_tokens * HEAD_DIM * 2 * 2
    partial_tile_bytes = b_sz * KV_HEADS_PER_CHIP * num_splits * (8 * HEAD_DIM * 4) * 2
    far_bytes = far_kv_bytes + partial_tile_bytes
    far_flops = b_sz * Q_HEADS_PER_CHIP * (4 * far_tokens * HEAD_DIM)
    roof_far = roofline_report(far_flops, far_bytes, target="v5p")

    total_kv_bytes = b_sz * KV_HEADS_PER_CHIP * ctx_len * HEAD_DIM * 2 * 2
    global_bytes = total_kv_bytes + 2 * partial_tile_bytes
    global_flops = b_sz * Q_HEADS_PER_CHIP * (4 * ctx_len * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    roof_global = roofline_report(global_flops, global_bytes, target="v5p")
    partial_overhead_pct = (2 * partial_tile_bytes / total_kv_bytes) * 100.0

    print(f"\n=== TPU v5p Split-K AOT & Roofline: B={b_sz}, ctx={ctx_len} ({max_pages}p), S={num_splits} ===")
    print(f"  far_splitk (packed):  {aot_far_packed.summary()}")
    print(f"  far_splitk (public):  {aot_far_public.summary()}")
    print(f"  merge_gate_sink:      {aot_merge_packed.summary()}")
    print(f"  global_splitk (e2e):  {aot_global.summary()}")
    print(f"  far_splitk roofline:  {roof_far.summary()}")
    print(
        f"  global e2e roofline:  {roof_global.summary()} "
        f"(partial R/W overhead={partial_overhead_pct:.2f}%)"
    )
