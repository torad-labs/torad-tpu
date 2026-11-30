"""$0 verification tests for Inkling 2 Small Spec-Verify & Shared-Prefix Paged Attention on TPU v5p."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.rel_grouped_and_prefix_attention import (
    private_suffix_merge_pallas,
    rel_spec_verify_paged_pallas,
    shared_prefix_paged_decode_pallas,
    shared_prefix_pages_pallas,
)
from models.inkling2_small.ref.rel_grouped_and_prefix_attention import (
    PAGE_SIZE,
    PREFIX_REL_PROJ_COLS,
    SPEC_REL_PROJ_COLS,
    computation,
    far_spec_verify_paged_ref,
    get_inputs,
    get_shared_prefix_inputs,
    merge_spec_near_far_lse_with_gate_sink,
    prepare_rel_proj_prefix_padded,
    prepare_rel_proj_rev_padded,
    prepare_rel_proj_spec_padded,
    rel_spec_verify_paged_ref,
    shared_prefix_computation,
    shared_prefix_paged_decode_ref,
    shared_prefix_pages_ref,
)
from models.inkling2_small.ref.rel_paged_attention import (
    REL_PROJ_ALIGNED_COLS,
    rel_paged_decode_attention_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)


def _make_spec_case(
    seq_lens_list: list[int],
    q_group: int,
    max_pages: int = 16,
    seed: int = 123,
):
    rng = np.random.default_rng(seed)
    b_sz = len(seq_lens_list)
    num_pages = b_sz * max_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(b_sz, q_group, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages), jnp.int32
    )
    seq_lens = jnp.asarray(seq_lens_list, jnp.int32)
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(b_sz, q_group, Q_HEADS_PER_CHIP)), jnp.float32
    )
    return q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks


def _make_prefix_case(
    prefix_len: int,
    suffix_lens_list: list[int],
    max_suffix_pages: int | None = None,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    b_sz = len(suffix_lens_list)
    max_prefix_pages = (prefix_len + PAGE_SIZE - 1) // PAGE_SIZE
    if max_suffix_pages is None:
        max_suf_tok = max(suffix_lens_list) if suffix_lens_list else 0
        max_suffix_pages = max(1, (max_suf_tok + PAGE_SIZE - 1) // PAGE_SIZE)
    num_pages = max(1, max_prefix_pages + b_sz * max_suffix_pages)

    q = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    r = jnp.asarray(rng.normal(0, 0.3, size=(b_sz, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16)
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    perm = rng.permutation(num_pages).astype(np.int32)
    prefix_block_table = jnp.asarray(perm[:max_prefix_pages], jnp.int32)
    suffix_block_tables = jnp.asarray(
        perm[max_prefix_pages : max_prefix_pages + b_sz * max_suffix_pages].reshape(
            b_sz, max_suffix_pages
        ),
        jnp.int32,
    )
    seq_lens = jnp.asarray([prefix_len + s for s in suffix_lens_list], jnp.int32)
    gate = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)
    return (
        q,
        r,
        rel_proj,
        k_cache,
        v_cache,
        prefix_block_table,
        suffix_block_tables,
        seq_lens,
        gate,
        sinks,
    )


# ===========================================================================
# 1. Spec-Verify Multi-Token Paged Attention Interpret Parity Tests
# ===========================================================================
@pytest.mark.parametrize("q_group", [2, 4, 8], ids=["q2", "q4", "q8"])
def test_spec_verify_sliding_window_page_boundaries_interpret_parity(q_group: int):
    """Verify sliding-window spec-verify across 128-token & 1024-window page crossings."""
    # Covers: min seq_len=q_group, exact 128, crossing 128 (129, 130), exact 1024,
    # crossing 1024 (1025, 1026), full 10-page near span (1153, 1281), and unaligned (1337).
    seq_lens_list = [q_group, 128, 129, 130, 1024, 1025, 1026, 1153, 1281, 1337]
    q, r, rel_proj, kc, vc, bt, sl, gate, sinks = _make_spec_case(
        seq_lens_list, q_group=q_group, max_pages=12, seed=100 + q_group
    )
    rel_proj_spec = prepare_rel_proj_spec_padded(rel_proj)

    def pallas_fn(q_, r_, proj_, kc_, vc_, bt_, sl_, g_, s_):
        return rel_spec_verify_paged_pallas(
            q_, r_, proj_, kc_, vc_, bt_, sl_, g_, s_, is_local=True, apply_sink=True
        )

    def ref_fn(q_, r_, _proj, kc_, vc_, bt_, sl_, g_, s_):
        return rel_spec_verify_paged_ref(
            q_, r_, rel_proj, kc_, vc_, bt_, sl_, g_, s_, is_local=True, apply_sink=True
        )

    res = check_interpret(
        pallas_fn,
        ref_fn,
        (q, r, rel_proj_spec, kc, vc, bt, sl, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(f"\n[spec_verify sliding q_group={q_group}] " + res.summary())


@pytest.mark.parametrize("q_group", [4, 8], ids=["q4", "q8"])
def test_spec_verify_global_near_plus_far_lse_merge_parity(q_group: int):
    """Verify apply_sink=False global near pass + far LSE merge == full global dense ref."""
    seq_lens_list = [129, 1024, 1025, 1026, 1153, 1500]
    q, r, rel_proj, kc, vc, bt, sl, gate, sinks = _make_spec_case(
        seq_lens_list, q_group=q_group, max_pages=14, seed=200 + q_group
    )
    rel_proj_spec = prepare_rel_proj_spec_padded(rel_proj)

    def split_global_pallas(q_, r_, proj_, kc_, vc_, bt_, sl_, g_, s_):
        out_near, lse_near = rel_spec_verify_paged_pallas(
            q_, r_, proj_, kc_, vc_, bt_, sl_, is_local=True, apply_sink=False
        )
        out_far, lse_far = far_spec_verify_paged_ref(q_, kc_, vc_, bt_, sl_)
        return merge_spec_near_far_lse_with_gate_sink(
            out_near, lse_near, out_far, lse_far, g_, s_
        )

    def ref_global(q_, r_, _proj, kc_, vc_, bt_, sl_, g_, s_):
        return rel_spec_verify_paged_ref(
            q_, r_, rel_proj, kc_, vc_, bt_, sl_, g_, s_, is_local=False, apply_sink=True
        )

    res = check_interpret(
        split_global_pallas,
        ref_global,
        (q, r, rel_proj_spec, kc, vc, bt, sl, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(f"\n[spec_verify global near+far LSE merge q_group={q_group}] " + res.summary())


@pytest.mark.parametrize("q_group", [4, 8], ids=["q4", "q8"])
def test_spec_verify_single_kernel_global_interpret_parity(q_group: int):
    """Verify single-kernel global spec-verify (is_local=False, far+near in 1 kernel)."""
    # 1281 has 1 far page (page 0) + full 10-page near span (pages 1..10) simultaneously!
    seq_lens_list = [129, 1025, 1026, 1153, 1281, 1600]
    q, r, rel_proj, kc, vc, bt, sl, gate, sinks = _make_spec_case(
        seq_lens_list, q_group=q_group, max_pages=14, seed=300 + q_group
    )

    pallas_fn = functools.partial(rel_spec_verify_paged_pallas, is_local=False, apply_sink=True)
    ref_fn = functools.partial(rel_spec_verify_paged_ref, is_local=False, apply_sink=True)

    res = check_interpret(
        pallas_fn,
        ref_fn,
        (q, r, rel_proj, kc, vc, bt, sl, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(f"\n[spec_verify single-kernel global q_group={q_group}] " + res.summary())

    # Also exercise apply_sink=False in global mode (returns (out_f32, lse_f32))
    res_lse = check_interpret(
        functools.partial(rel_spec_verify_paged_pallas, is_local=False, apply_sink=False),
        functools.partial(rel_spec_verify_paged_ref, is_local=False, apply_sink=False),
        (q, r, rel_proj, kc, vc, bt, sl),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_lse.passed, res_lse.summary()
    print(f"[spec_verify single-kernel global lse q_group={q_group}] " + res_lse.summary())


def test_spec_verify_q_starts_2d_sinks_and_single_token_consistency():
    """Verify explicit q_starts, 2D (B, H_q) sinks, and exact match vs single-token decode ref."""
    q_group = 4
    seq_lens_list = [200, 1200]
    q_starts = jnp.array([126, 1022], dtype=jnp.int32)  # both cross 128-token page boundaries!
    q, r, rel_proj, kc, vc, bt, sl, gate, _ = _make_spec_case(
        seq_lens_list, q_group=q_group, max_pages=12, seed=404
    )
    sinks_2d = jnp.asarray(
        np.random.default_rng(405).normal(0, 1.0, size=(len(seq_lens_list), Q_HEADS_PER_CHIP)),
        jnp.float32,
    )

    pallas_fn = functools.partial(
        rel_spec_verify_paged_pallas, q_starts=q_starts, is_local=True, apply_sink=True
    )
    ref_fn = functools.partial(
        rel_spec_verify_paged_ref, q_starts=q_starts, is_local=True, apply_sink=True
    )

    res = check_interpret(
        pallas_fn,
        ref_fn,
        (q, r, rel_proj, kc, vc, bt, sl, gate, sinks_2d),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()

    # Cross-consistency: each draft token t in ref matches rel_paged_decode_attention_ref!
    spec_out = ref_fn(q, r, rel_proj, kc, vc, bt, sl, gate, sinks_2d)
    for t in range(q_group):
        tok_sl = q_starts + t + 1
        single_out = rel_paged_decode_attention_ref(
            q[:, t], r[:, t], rel_proj, kc, vc, bt, tok_sl, gate[:, t], sinks_2d,
            is_local=True, apply_sink=True,
        )
        assert np.allclose(
            np.asarray(spec_out[:, t], np.float32),
            np.asarray(single_out, np.float32),
            rtol=1e-3,
            atol=1e-3,
        )
    print("\n[spec_verify q_starts + 2D sinks + single-token consistency] " + res.summary())


# ===========================================================================
# 2. Shared-Prefix + Private-Suffix Two-Pass Batch Decode Interpret Parity
# ===========================================================================
@pytest.mark.parametrize("is_local", [False, True], ids=["global", "local_1024"])
def test_shared_prefix_pass1_standalone_interpret_parity(is_local: bool):
    """Verify Pass 1 (shared_prefix_pages_pallas) standalone on mixed short + long suffixes."""
    prefix_len = 512
    # Mix: 1 private token, partial overlap (500), exact 1024 boundary, far (>1024)
    suffix_lens = [1, 500, 1024, 1025, 1400]
    q, r, rel_proj, kc, vc, pbt, _sbt, sl, _gate, _sinks = _make_prefix_case(
        prefix_len=prefix_len, suffix_lens_list=suffix_lens, seed=501 + int(is_local)
    )
    rel_proj_pre = prepare_rel_proj_prefix_padded(rel_proj)

    from jax.experimental.pallas import tpu as pltpu

    ref_out, ref_lse = shared_prefix_pages_ref(
        q, r, rel_proj, kc, vc, pbt, sl, prefix_len, is_local=is_local
    )
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out, got_lse = shared_prefix_pages_pallas(
                q, r, rel_proj_pre, kc, vc, pbt, sl, prefix_len, is_local=is_local
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    got_out_np = np.asarray(got_out, np.float32)
    ref_out_np = np.asarray(ref_out, np.float32)
    got_lse_np = np.asarray(got_lse, np.float32)
    ref_lse_np = np.asarray(ref_lse, np.float32)

    assert not np.any(np.isnan(got_out_np)), "NaN in out_prefix"
    assert not np.any(np.isnan(got_lse_np)), "NaN in lse_prefix"

    no_pre = np.isneginf(ref_lse_np)
    if np.any(no_pre):
        assert np.all(np.isneginf(got_lse_np[no_pre]))
        assert np.all(got_out_np[no_pre] == 0.0)
    has_pre = ~no_pre
    out_diff = np.abs(got_out_np[has_pre] - ref_out_np[has_pre])
    lse_diff = np.abs(got_lse_np[has_pre] - ref_lse_np[has_pre])
    assert np.allclose(got_out_np[has_pre], ref_out_np[has_pre], rtol=2e-2, atol=2e-2)
    assert np.allclose(got_lse_np[has_pre], ref_lse_np[has_pre], rtol=2e-2, atol=2e-2)
    print(
        f"\n[shared_prefix pass1 is_local={is_local}] PASS | "
        f"out max_abs={out_diff.max():.3e}, lse max_abs={lse_diff.max():.3e}"
    )


@pytest.mark.parametrize("is_local", [False, True], ids=["global", "local_1024"])
@pytest.mark.parametrize(
    "case_name,prefix_len,suffix_lens",
    [
        ("zero_prefix", 0, [1, 128, 1025, 1300]),
        ("single_private_token", 1536, [1, 1, 2, 0]),
        ("all_far_prefix", 1280, [1025, 1152, 1400, 1600]),
        ("mixed_aligned_prefix", 1536, [1, 128, 500, 1024, 1025, 1400]),
        ("mixed_unaligned_prefix", 300, [1, 73, 724, 1024, 1025, 1300]),
    ],
)
def test_shared_prefix_two_pass_all_edge_cases_interpret_parity(
    is_local: bool, case_name: str, prefix_len: int, suffix_lens: list[int]
):
    """Verify full two-pass shared-prefix + private-suffix decode across all edge cases."""
    q, r, rel_proj, kc, vc, pbt, sbt, sl, gate, sinks = _make_prefix_case(
        prefix_len=prefix_len,
        suffix_lens_list=suffix_lens,
        seed=600 + prefix_len + int(is_local) * 7,
    )
    rel_proj_pre = prepare_rel_proj_prefix_padded(rel_proj)

    def pallas_fn(q_, r_, proj_, kc_, vc_, pbt_, sbt_, sl_, g_, s_):
        return shared_prefix_paged_decode_pallas(
            q_, r_, proj_, kc_, vc_, pbt_, sbt_, sl_, prefix_len, g_, s_,
            is_local=is_local, apply_sink=True,
        )

    def ref_fn(q_, r_, _proj, kc_, vc_, pbt_, sbt_, sl_, g_, s_):
        return shared_prefix_paged_decode_ref(
            q_, r_, rel_proj, kc_, vc_, pbt_, sbt_, sl_, prefix_len, g_, s_,
            is_local=is_local, apply_sink=True,
        )

    res = check_interpret(
        pallas_fn,
        ref_fn,
        (q, r, rel_proj_pre, kc, vc, pbt, sbt, sl, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(f"\n[shared_prefix {case_name} is_local={is_local}] " + res.summary())


def test_shared_prefix_nosink_lse_path_interpret_parity():
    """Verify apply_sink=False path for shared_prefix_paged_decode_pallas (out_f32, lse_f32)."""
    prefix_len = 512
    suffix_lens = [1, 500, 1200]
    q, r, rel_proj, kc, vc, pbt, sbt, sl, _gate, _sinks = _make_prefix_case(
        prefix_len=prefix_len, suffix_lens_list=suffix_lens, seed=699
    )

    res = check_interpret(
        functools.partial(
            shared_prefix_paged_decode_pallas,
            prefix_len=prefix_len,
            is_local=False,
            apply_sink=False,
        ),
        functools.partial(
            shared_prefix_paged_decode_ref,
            prefix_len=prefix_len,
            is_local=False,
            apply_sink=False,
        ),
        (q, r, rel_proj, kc, vc, pbt, sbt, sl),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print("\n[shared_prefix nosink (out_f32, lse_f32)] " + res.summary())


@pytest.mark.parametrize("is_local", [False, True], ids=["global", "local_1024"])
def test_shared_prefix_multitile_batch_padding_and_flat_decode_consistency(is_local: bool):
    """Verify multi-tile batch (B=20, batch_tile=16 -> 2 tiles w/ padding) & flat paged match."""
    prefix_len = 256  # page-aligned -> exact flat concatenation match
    # 20 sequences spanning short, mid, boundary, and far suffixes
    suffix_lens = [1, 5, 128, 300, 1024, 1025, 1200, 1, 64, 512,
                   1023, 1024, 1025, 1300, 2, 200, 800, 1100, 10, 900]
    q, r, rel_proj, kc, vc, pbt, sbt, sl, gate, sinks = _make_prefix_case(
        prefix_len=prefix_len, suffix_lens_list=suffix_lens, seed=777 + int(is_local)
    )

    def pallas_fn(q_, r_, proj_, kc_, vc_, pbt_, sbt_, sl_, g_, s_):
        return shared_prefix_paged_decode_pallas(
            q_, r_, proj_, kc_, vc_, pbt_, sbt_, sl_, prefix_len, g_, s_,
            is_local=is_local, apply_sink=True, batch_tile=16,
        )

    # Compare directly against flat rel_paged_decode_attention_ref with concatenated block tables!
    flat_bt = jnp.concatenate(
        [jnp.broadcast_to(pbt[None, :], (len(suffix_lens), pbt.shape[0])), sbt], axis=1
    )

    def flat_ref_fn(q_, r_, proj_, kc_, vc_, _pbt, _sbt, sl_, g_, s_):
        return rel_paged_decode_attention_ref(
            q_, r_, proj_, kc_, vc_, flat_bt, sl_, g_, s_,
            is_local=is_local, apply_sink=True,
        )

    res = check_interpret(
        pallas_fn,
        flat_ref_fn,
        (q, r, rel_proj, kc, vc, pbt, sbt, sl, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(f"\n[shared_prefix B=20 multitile vs flat decode is_local={is_local}] " + res.summary())


# ===========================================================================
# 3. /maxkernel Entry Points Verification
# ===========================================================================
def test_maxkernel_entrypoints_interpret_parity():
    """Verify /maxkernel computation/get_inputs & shared_prefix_computation/inputs."""
    spec_inputs = get_inputs(batch_size=4, q_group=4, max_pages=10, seed=11)
    res_spec = check_interpret(
        functools.partial(rel_spec_verify_paged_pallas, is_local=True, apply_sink=True),
        computation,
        spec_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_spec.passed, res_spec.summary()

    pre_inputs = get_shared_prefix_inputs(
        batch_size=4, prefix_len=512, max_suffix_pages=10, seed=22
    )
    res_pre = check_interpret(
        functools.partial(shared_prefix_paged_decode_pallas, is_local=False, apply_sink=True),
        shared_prefix_computation,
        pre_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_pre.passed, res_pre.summary()
    print("\n[maxkernel spec_verify] " + res_spec.summary())
    print("[maxkernel shared_prefix] " + res_pre.summary())


# ===========================================================================
# 4. Real Mosaic TPU v5p AOT Compilation & Roofline Speedups (Full TP=4 Shapes)
# ===========================================================================
@pytest.mark.parametrize("q_group", [4, 8], ids=["q4", "q8"])
@pytest.mark.parametrize(
    "mode,is_local,apply_sink",
    [
        ("sliding_fused_sink", True, True),
        ("global_near_lse", True, False),
        ("global_fused_1kernel", False, True),
    ],
)
def test_aot_v5p_spec_verify_full_inkling2_shapes(
    q_group: int, mode: str, is_local: bool, apply_sink: bool
):
    """AOT-compile spec-verify on TPU v5p (B=16, 12Q/2KV, D=128, d_rel=16) + roofline speedup."""
    b_sz = 16
    max_pages = 32
    num_pages = 2048

    q_s = jax.ShapeDtypeStruct((b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    r_s = jax.ShapeDtypeStruct((b_sz, q_group, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16)
    proj_s = jax.ShapeDtypeStruct((D_REL, SPEC_REL_PROJ_COLS), jnp.bfloat16)
    kc_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16)
    vc_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16)
    bt_s = jax.ShapeDtypeStruct((b_sz, max_pages), jnp.int32)
    sl_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
    gate_s = jax.ShapeDtypeStruct((b_sz, q_group, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    sinks_s = jax.ShapeDtypeStruct((b_sz, q_group, Q_HEADS_PER_CHIP), jnp.float32)

    if apply_sink:
        fn = functools.partial(rel_spec_verify_paged_pallas, is_local=is_local, apply_sink=True)
        aot = check_aot(fn, (q_s, r_s, proj_s, kc_s, vc_s, bt_s, sl_s, gate_s, sinks_s), target="v5p")
    else:
        fn = functools.partial(rel_spec_verify_paged_pallas, is_local=is_local, apply_sink=False)
        aot = check_aot(fn, (q_s, r_s, proj_s, kc_s, vc_s, bt_s, sl_s), target="v5p")
    assert aot.generated_code_bytes > 0

    # Roofline comparison: grouped spec-verify vs ungrouped decode (q_group=1 run q_group times)
    ctx_tokens = REL_EXTENT if is_local else 4096
    flops = b_sz * q_group * Q_HEADS_PER_CHIP * (4 * ctx_tokens * HEAD_DIM + 2 * D_REL * SPEC_REL_PROJ_COLS)
    q_io_bytes = b_sz * q_group * Q_HEADS_PER_CHIP * (HEAD_DIM * 2 * (3 if apply_sink else 2) + D_REL * 2)
    kv_grouped_bytes = b_sz * KV_HEADS_PER_CHIP * ctx_tokens * HEAD_DIM * 2 * 2
    kv_ungrouped_bytes = q_group * kv_grouped_bytes

    roof_grouped = roofline_report(flops, kv_grouped_bytes + q_io_bytes, target="v5p")
    roof_ungrouped = roofline_report(flops, kv_ungrouped_bytes + q_io_bytes, target="v5p")
    speedup = roof_ungrouped.floor_us / roof_grouped.floor_us

    print(f"\n[spec_verify q_group={q_group} {mode}] {aot.summary()}")
    print(f"  Grouped   ({ctx_tokens} ctx): {roof_grouped.summary()}")
    print(f"  Ungrouped ({ctx_tokens} ctx): {roof_ungrouped.summary()}")
    print(f"  Roofline speedup vs ungrouped decode: {speedup:.2f}x (KV traffic {q_group}.00x lower)")


@pytest.mark.parametrize("is_local", [False, True], ids=["global", "local_1024"])
def test_aot_v5p_shared_prefix_full_inkling2_shapes(is_local: bool):
    """AOT-compile Pass 1, Pass 2, and full two-pass shared-prefix decode on v5p (B=16, prefix=4096)."""
    b_sz = 16
    prefix_len = 4096
    suffix_len = 256
    max_prefix_pages = prefix_len // PAGE_SIZE  # 32
    max_suffix_pages = 16
    num_pages = 2048

    q_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    r_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16)
    proj_pre_s = jax.ShapeDtypeStruct((D_REL, PREFIX_REL_PROJ_COLS), jnp.bfloat16)
    proj_rev_s = jax.ShapeDtypeStruct((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16)
    kc_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16)
    vc_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16)
    pbt_s = jax.ShapeDtypeStruct((max_prefix_pages,), jnp.int32)
    sbt_s = jax.ShapeDtypeStruct((b_sz, max_suffix_pages), jnp.int32)
    sl_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
    plen_s = jax.ShapeDtypeStruct((), jnp.int32)
    out_pre_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.float32)
    lse_pre_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)
    gate_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    sinks_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)

    aot_p1 = check_aot(
        functools.partial(shared_prefix_pages_pallas, is_local=is_local, batch_tile=16),
        (q_s, r_s, proj_pre_s, kc_s, vc_s, pbt_s, sl_s, plen_s),
        target="v5p",
    )
    assert aot_p1.generated_code_bytes > 0

    aot_p2 = check_aot(
        functools.partial(private_suffix_merge_pallas, is_local=is_local, apply_sink=True),
        (q_s, r_s, proj_rev_s, kc_s, vc_s, sbt_s, sl_s, plen_s, out_pre_s, lse_pre_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_p2.generated_code_bytes > 0

    aot_full = check_aot(
        functools.partial(
            shared_prefix_paged_decode_pallas, is_local=is_local, apply_sink=True, batch_tile=16
        ),
        (q_s, r_s, proj_pre_s, kc_s, vc_s, pbt_s, sbt_s, sl_s, plen_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_full.generated_code_bytes > 0

    print(f"\n[shared_prefix is_local={is_local}]")
    print(f"  Pass 1 (shared prefix): {aot_p1.summary()}")
    print(f"  Pass 2 (private merge): {aot_p2.summary()}")
    print(f"  Full two-pass fused:    {aot_full.summary()}")

    # Roofline comparison (B=16, prefix_len=4096, private suffix=256)
    if not is_local:
        # Prefix-only roofline (Pass 1 vs ungrouped prefix read)
        pre_flops = b_sz * Q_HEADS_PER_CHIP * (4 * prefix_len * HEAD_DIM)
        pre_kv_shared = KV_HEADS_PER_CHIP * prefix_len * HEAD_DIM * 2 * 2
        pre_kv_ungrouped = b_sz * pre_kv_shared
        pre_io = b_sz * Q_HEADS_PER_CHIP * (HEAD_DIM * 2 + HEAD_DIM * 4)
        roof_p1 = roofline_report(pre_flops, pre_kv_shared + pre_io, target="v5p")
        roof_p1_un = roofline_report(pre_flops, pre_kv_ungrouped + pre_io, target="v5p")

        # End-to-end (prefix=4096 + suffix=256 = 4352 total ctx)
        total_len = prefix_len + suffix_len
        tot_flops = b_sz * Q_HEADS_PER_CHIP * (
            4 * total_len * HEAD_DIM + 2 * D_REL * REL_EXTENT
        )
        tot_kv_shared = (
            KV_HEADS_PER_CHIP * prefix_len * HEAD_DIM * 2 * 2
            + b_sz * KV_HEADS_PER_CHIP * suffix_len * HEAD_DIM * 2 * 2
        )
        tot_kv_ungrouped = b_sz * KV_HEADS_PER_CHIP * total_len * HEAD_DIM * 2 * 2
        tot_io = b_sz * Q_HEADS_PER_CHIP * (HEAD_DIM * 2 * 3 + D_REL * 2)
        roof_tot = roofline_report(tot_flops, tot_kv_shared + tot_io, target="v5p")
        roof_tot_un = roofline_report(tot_flops, tot_kv_ungrouped + tot_io, target="v5p")

        print(f"  Pass 1 shared (4096 pre, B=16):   {roof_p1.summary()}")
        print(f"  Pass 1 ungrouped (4096 pre):      {roof_p1_un.summary()}")
        print(f"  Prefix-only roofline speedup:     {roof_p1_un.floor_us / roof_p1.floor_us:.2f}x")
        print(f"  E2E shared (4096 pre + 256 suf):  {roof_tot.summary()}")
        print(f"  E2E ungrouped (4352 ctx, B=16):   {roof_tot_un.summary()}")
        print(f"  E2E roofline speedup:             {roof_tot_un.floor_us / roof_tot.floor_us:.2f}x")
    else:
        # Local sliding window (1024) with short private suffix (suffix=256 -> 768 tokens in prefix)
        shared_win = REL_EXTENT - suffix_len  # 768 shared near tokens
        loc_flops = b_sz * Q_HEADS_PER_CHIP * (4 * REL_EXTENT * HEAD_DIM + 2 * D_REL * PREFIX_REL_PROJ_COLS)
        loc_kv_shared = (
            KV_HEADS_PER_CHIP * shared_win * HEAD_DIM * 2 * 2
            + b_sz * KV_HEADS_PER_CHIP * suffix_len * HEAD_DIM * 2 * 2
        )
        loc_kv_ungrouped = b_sz * KV_HEADS_PER_CHIP * REL_EXTENT * HEAD_DIM * 2 * 2
        loc_io = b_sz * Q_HEADS_PER_CHIP * (HEAD_DIM * 2 * 3 + D_REL * 2)
        roof_loc = roofline_report(loc_flops, loc_kv_shared + loc_io, target="v5p")
        roof_loc_un = roofline_report(loc_flops, loc_kv_ungrouped + loc_io, target="v5p")
        print(f"  Local shared (768 pre + 256 suf): {roof_loc.summary()}")
        print(f"  Local ungrouped (1024 win, B=16): {roof_loc_un.summary()}")
        print(f"  Local E2E roofline speedup:       {roof_loc_un.floor_us / roof_loc.floor_us:.2f}x")
