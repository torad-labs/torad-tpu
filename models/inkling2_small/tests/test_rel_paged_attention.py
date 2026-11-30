"""$0 verification tests for Inkling 2 Small Relative-Bias Paged Attention on TPU v5p."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.rel_paged_attention import (
    rel_paged_near_decode_pallas,
)
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    far_paged_decode_attention_ref,
    merge_near_far_lse_with_gate_sink,
    prepare_rel_proj_rev_padded,
    rel_paged_decode_attention_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)


def _make_decode_case(seq_lens_list: list[int], max_pages: int = 16, seed: int = 123):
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
    # Non-contiguous shuffled physical pages per sequence
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages), jnp.int32
    )
    seq_lens = jnp.asarray(seq_lens_list, jnp.int32)
    gate = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)
    return q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks


def test_sliding_window_interpret_parity_all_edge_boundaries():
    """Verify sliding-window (1024) + fused gate_sink across edge seq_lens with race detection."""
    # Covers: 1 token, partial page, exact 128 boundary, exact 1024 window, crossing 1024, unaligned
    seq_lens_list = [1, 73, 128, 1024, 1025, 1337]
    q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks = _make_decode_case(
        seq_lens_list, max_pages=12, seed=7
    )
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)

    def pallas_sliding(q_, r_, proj_rev_, kc_, vc_, bt_, sl_, g_, s_):
        return rel_paged_near_decode_pallas(
            q_, r_, proj_rev_, kc_, vc_, bt_, sl_, g_, s_, apply_sink=True
        )

    def ref_sliding(q_, r_, _proj_rev, kc_, vc_, bt_, sl_, g_, s_):
        return rel_paged_decode_attention_ref(
            q_, r_, rel_proj, kc_, vc_, bt_, sl_, g_, s_, is_local=True, apply_sink=True
        )

    res = check_interpret(
        pallas_sliding,
        ref_sliding,
        (q, r, rel_proj_rev_pad, k_cache, v_cache, block_tables, seq_lens, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print("\n" + res.summary())


def test_global_split_near_pallas_plus_far_lse_merge_parity():
    """Prove Pallas near (dist<1024) + zero-bias far (dist>=1024) + LSE merge == full global ref."""
    # Mix sequences shorter than 1024 (no far keys) and longer than 1024 (crossing rel_extent)
    seq_lens_list = [256, 1024, 1025, 1600]
    q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks = _make_decode_case(
        seq_lens_list, max_pages=14, seed=99
    )
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)

    def split_global_pallas(q_, r_, proj_rev_, kc_, vc_, bt_, sl_, g_, s_):
        out_near, lse_near = rel_paged_near_decode_pallas(
            q_, r_, proj_rev_, kc_, vc_, bt_, sl_, g_, s_, apply_sink=False
        )
        out_far, lse_far = far_paged_decode_attention_ref(q_, kc_, vc_, bt_, sl_)
        return merge_near_far_lse_with_gate_sink(out_near, lse_near, out_far, lse_far, g_, s_)

    def ref_global(q_, r_, _proj_rev, kc_, vc_, bt_, sl_, g_, s_):
        return rel_paged_decode_attention_ref(
            q_, r_, rel_proj, kc_, vc_, bt_, sl_, g_, s_, is_local=False, apply_sink=True
        )

    res = check_interpret(
        split_global_pallas,
        ref_global,
        (q, r, rel_proj_rev_pad, k_cache, v_cache, block_tables, seq_lens, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print("\n" + res.summary())


@pytest.mark.parametrize("apply_sink", [True, False], ids=["sliding_fused_sink", "global_near_lse"])
def test_aot_compile_v5p_full_inkling2_small_shapes(apply_sink: bool):
    """AOT-compile real 4-chip TPU v5p Inkling 2 Small decode shapes (B=32, 12Q/2KV, D=128)."""
    b_sz = 32
    max_pages = 64
    num_pages = 2048

    inputs = (
        jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16),
        jax.ShapeDtypeStruct((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, max_pages), jnp.int32),
        jax.ShapeDtypeStruct((b_sz,), jnp.int32),
        jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32),
    )

    fn = functools.partial(rel_paged_near_decode_pallas, apply_sink=apply_sink)
    res = check_aot(fn, inputs, target="v5p")
    assert res.generated_code_bytes > 0

    # Roofline for B=32 full 1024-token near window on 1 TPU v5p chip (12 Q / 2 KV heads)
    # KV read: B * 2 KV heads * 1024 * 128 * 2 (K+V) * 2 B (bf16)
    kv_bytes = b_sz * KV_HEADS_PER_CHIP * REL_EXTENT * HEAD_DIM * 2 * 2
    # FLOPs: QK + PV = B * 12 Q heads * (2 * 1024 * 128 + 2 * 1024 * 128) + bias (12 * 2 * 16 * 1024)
    flops = b_sz * Q_HEADS_PER_CHIP * (4 * REL_EXTENT * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    roof = roofline_report(flops, kv_bytes, target="v5p")
    print(f"\n[apply_sink={apply_sink}] {res.summary()}")
    print(roof.summary())
