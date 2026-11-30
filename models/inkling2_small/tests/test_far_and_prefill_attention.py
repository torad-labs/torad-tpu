"""$0 verification tests for Inkling 2 Small Far-Context Decode & Prefill Attention on TPU v5p."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.far_and_prefill_attention import (
    far_paged_decode_pallas,
    global_paged_decode_attention_pallas,
    rel_prefill_attention_pallas,
)
from models.inkling2_small.ref.far_and_prefill_attention import (
    PAGE_SIZE,
    PREFILL_REL_PROJ_COLS,
    computation,
    far_decode_computation,
    far_paged_decode_attention_ref,
    get_far_decode_inputs,
    get_inputs,
    global_paged_decode_attention_ref,
    prepare_rel_proj_prefill,
    prepare_rel_proj_rev_padded,
    rel_prefill_attention_ref,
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


def _make_decode_case(seq_lens_list: list[int], max_pages: int = 20, seed: int = 42):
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


def _make_prefill_case(seq_len: int, batch_size: int = 1, seed: int = 17):
    rng = np.random.default_rng(seed)
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, seq_len, HEAD_DIM)), jnp.bfloat16
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, Q_HEADS_PER_CHIP, seq_len, D_REL)), jnp.bfloat16
    )
    k = jnp.asarray(
        rng.normal(0, 0.4, size=(batch_size, KV_HEADS_PER_CHIP, seq_len, HEAD_DIM)), jnp.bfloat16
    )
    v = jnp.asarray(
        rng.normal(0, 0.4, size=(batch_size, KV_HEADS_PER_CHIP, seq_len, HEAD_DIM)), jnp.bfloat16
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, seq_len, HEAD_DIM)), jnp.bfloat16
    )
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(batch_size, Q_HEADS_PER_CHIP)), jnp.float32)
    return q, r, k, v, rel_proj, gate, sinks


# ---------------------------------------------------------------------------
# 1. Far-Context Paged Decode & Global Paged Decode Interpret Parity
# ---------------------------------------------------------------------------
def test_far_paged_decode_standalone_interpret_parity():
    """Verify standalone far_paged_decode_pallas across no-far and multi-page far lengths."""
    seq_lens_list = [1, 512, 1024, 1025, 1152, 1153, 1600, 2300]
    q, _r, _rel_proj, k_cache, v_cache, block_tables, seq_lens, _gate, _sinks = _make_decode_case(
        seq_lens_list, max_pages=20, seed=101
    )

    from jax.experimental.pallas import tpu as pltpu

    ref_out, ref_lse = far_paged_decode_attention_ref(q, k_cache, v_cache, block_tables, seq_lens)
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out, got_lse = far_paged_decode_pallas(q, k_cache, v_cache, block_tables, seq_lens)
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    got_out_np = np.asarray(got_out, dtype=np.float32)
    ref_out_np = np.asarray(ref_out, dtype=np.float32)
    got_lse_np = np.asarray(got_lse, dtype=np.float32)
    ref_lse_np = np.asarray(ref_lse, dtype=np.float32)

    assert not np.any(np.isnan(got_out_np)), "NaN in out_far"
    assert not np.any(np.isnan(got_lse_np)), "NaN in lse_far"

    # Sequences with seq_len <= 1024: exact 0.0 output and -inf LSE
    no_far = np.asarray(seq_lens_list) <= REL_EXTENT
    assert np.all(got_out_np[no_far] == 0.0)
    assert np.all(np.isneginf(got_lse_np[no_far]))
    assert np.all(np.isneginf(ref_lse_np[no_far]))

    # Sequences with seq_len > 1024: tight FP32 parity on both out_far and lse_far
    has_far = ~no_far
    out_diff = np.abs(got_out_np[has_far] - ref_out_np[has_far])
    lse_diff = np.abs(got_lse_np[has_far] - ref_lse_np[has_far])
    assert np.allclose(got_out_np[has_far], ref_out_np[has_far], rtol=2e-2, atol=2e-2)
    assert np.allclose(got_lse_np[has_far], ref_lse_np[has_far], rtol=2e-2, atol=2e-2)
    print(
        f"\n[far_decode standalone] PASS | out max_abs={out_diff.max():.3e}, "
        f"lse max_abs={lse_diff.max():.3e}"
    )


def test_global_paged_decode_fused_interpret_parity():
    """Verify full global_paged_decode_attention_pallas (near + fused far LSE merge + gate_sink)."""
    seq_lens_list = [1, 512, 1024, 1025, 1600, 2300]
    q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks = _make_decode_case(
        seq_lens_list, max_pages=20, seed=202
    )
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)

    def pallas_global(q_, r_, proj_rev_, kc_, vc_, bt_, sl_, g_, s_):
        return global_paged_decode_attention_pallas(
            q_, r_, proj_rev_, kc_, vc_, bt_, sl_, g_, s_
        )

    def ref_global(q_, r_, _proj_rev, kc_, vc_, bt_, sl_, g_, s_):
        return global_paged_decode_attention_ref(
            q_, r_, rel_proj, kc_, vc_, bt_, sl_, g_, s_
        )

    res = check_interpret(
        pallas_global,
        ref_global,
        (q, r, rel_proj_rev_pad, k_cache, v_cache, block_tables, seq_lens, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print("\n[global_decode fused] " + res.summary())


# ---------------------------------------------------------------------------
# 2. Causal Relative-Bias Prefill FlashAttention + Fused Gate Sink Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("is_local", [True, False], ids=["local_1024", "global"])
@pytest.mark.parametrize("seq_len", [73, 128, 300, 1024, 1152, 1300])
def test_rel_prefill_interpret_parity(seq_len: int, is_local: bool):
    """Verify causal relative-bias prefill + gate_sink across unaligned/window/far boundaries."""
    q, r, k, v, rel_proj, gate, sinks = _make_prefill_case(
        seq_len=seq_len, batch_size=1, seed=seq_len + (0 if is_local else 10000)
    )

    pallas_fn = functools.partial(rel_prefill_attention_pallas, is_local=is_local)
    ref_fn = functools.partial(rel_prefill_attention_ref, is_local=is_local)

    res = check_interpret(
        pallas_fn,
        ref_fn,
        (q, r, k, v, rel_proj, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(f"\n[prefill T={seq_len} is_local={is_local}] " + res.summary())


@pytest.mark.parametrize("is_local", [True, False], ids=["local_1024", "global"])
def test_rel_prefill_multibatch_preprepared_interpret_parity(is_local: bool):
    """Verify multi-batch (B=2) unaligned prefill with pre-prepared rel_proj (16, 1280)."""
    q, r, k, v, rel_proj, gate, sinks = _make_prefill_case(
        seq_len=200, batch_size=2, seed=555 + (0 if is_local else 1)
    )
    rel_proj_pre = prepare_rel_proj_prefill(rel_proj)

    def pallas_fn(q_, r_, k_, v_, proj_, g_, s_):
        return rel_prefill_attention_pallas(q_, r_, k_, v_, proj_, g_, s_, is_local=is_local)

    def ref_fn(q_, r_, k_, v_, _proj, g_, s_):
        return rel_prefill_attention_ref(q_, r_, k_, v_, rel_proj, g_, s_, is_local=is_local)

    res = check_interpret(
        pallas_fn,
        ref_fn,
        (q, r, k, v, rel_proj_pre, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(f"\n[prefill B=2 T=200 preprepared is_local={is_local}] " + res.summary())


def test_maxkernel_entrypoints_and_raw_rel_proj_global_decode():
    """Verify /maxkernel entrypoints (computation/get_inputs) and raw rel_proj (16, 1024) path."""
    prefill_inputs = get_inputs(batch_size=1, seq_len=128, seed=11)
    res_p = check_interpret(
        functools.partial(rel_prefill_attention_pallas, is_local=False),
        computation,
        prefill_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_p.passed, res_p.summary()

    decode_inputs = get_far_decode_inputs(batch_size=4, max_pages=12, seed=22)
    res_d = check_interpret(
        global_paged_decode_attention_pallas,
        far_decode_computation,
        decode_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_d.passed, res_d.summary()
    print("\n[maxkernel prefill] " + res_p.summary())
    print("[maxkernel global decode raw rel_proj] " + res_d.summary())


@pytest.mark.parametrize("is_local", [True, False], ids=["local_1024", "global"])
def test_prefill_last_token_matches_paged_decode_ref(is_local: bool):
    """Cross-consistency: prefill output at t = T - 1 matches paged decode ref at seq_len = T."""
    seq_len = 1300
    q, r, k, v, rel_proj, gate, sinks = _make_prefill_case(seq_len=seq_len, batch_size=1, seed=77)
    prefill_out = rel_prefill_attention_ref(q, r, k, v, rel_proj, gate, sinks, is_local=is_local)

    # Pack contiguous K/V into 128-token pages for paged decode ref
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pad_t = num_pages * PAGE_SIZE - seq_len
    k_pad = jnp.pad(k, ((0, 0), (0, 0), (0, pad_t), (0, 0)))
    v_pad = jnp.pad(v, ((0, 0), (0, 0), (0, pad_t), (0, 0)))
    # (1, H_kv, num_pages, PAGE_SIZE, D) -> (num_pages, H_kv, PAGE_SIZE, D)
    k_cache = jnp.transpose(k_pad[0].reshape(KV_HEADS_PER_CHIP, num_pages, PAGE_SIZE, HEAD_DIM), (1, 0, 2, 3))
    v_cache = jnp.transpose(v_pad[0].reshape(KV_HEADS_PER_CHIP, num_pages, PAGE_SIZE, HEAD_DIM), (1, 0, 2, 3))
    block_tables = jnp.arange(num_pages, dtype=jnp.int32)[None, :]
    seq_lens = jnp.array([seq_len], dtype=jnp.int32)

    decode_out = rel_paged_decode_attention_ref(
        q[:, :, -1, :],
        r[:, :, -1, :],
        rel_proj,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        gate[:, :, -1, :],
        sinks,
        is_local=is_local,
        apply_sink=True,
    )
    diff = np.abs(
        np.asarray(prefill_out[:, :, -1, :], dtype=np.float32)
        - np.asarray(decode_out, dtype=np.float32)
    )
    assert np.allclose(prefill_out[:, :, -1, :], decode_out, rtol=1e-3, atol=1e-3)
    print(f"\n[prefill vs decode ref is_local={is_local}] PASS | max_abs={diff.max():.3e}")


# ---------------------------------------------------------------------------
# 3. Real Mosaic TPU v5p AOT Compilation & Roofline Reports (Full TP=4 Shapes)
# ---------------------------------------------------------------------------
def test_aot_v5p_far_and_global_paged_decode_full_shapes():
    """AOT-compile far standalone, far fused-merge, and full global decode on TPU v5p (B=32)."""
    b_sz = 32
    max_pages = 64
    num_pages = 2048
    # Assume 4096 total context (3072 far tokens + 1024 near tokens) for roofline
    far_tokens = 3072
    total_tokens = 4096

    q_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    r_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16)
    proj_rev_s = jax.ShapeDtypeStruct((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16)
    kc_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16)
    vc_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16)
    bt_s = jax.ShapeDtypeStruct((b_sz, max_pages), jnp.int32)
    sl_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
    out_near_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.float32)
    lse_near_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)
    gate_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    sinks_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)

    aot_far = check_aot(far_paged_decode_pallas, (q_s, kc_s, vc_s, bt_s, sl_s), target="v5p")
    assert aot_far.generated_code_bytes > 0

    def far_fused_fn(q_, kc_, vc_, bt_, sl_, on_, ln_, g_, s_):
        return far_paged_decode_pallas(
            q_, kc_, vc_, bt_, sl_, out_near=on_, lse_near=ln_, gate=g_, sinks=s_
        )

    aot_far_fused = check_aot(
        far_fused_fn,
        (q_s, kc_s, vc_s, bt_s, sl_s, out_near_s, lse_near_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_far_fused.generated_code_bytes > 0

    aot_global = check_aot(
        global_paged_decode_attention_pallas,
        (q_s, r_s, proj_rev_s, kc_s, vc_s, bt_s, sl_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_global.generated_code_bytes > 0

    # Roofline for B=32, 3072 far tokens (far-only) and 4096 total tokens (global decode)
    far_kv_bytes = b_sz * KV_HEADS_PER_CHIP * far_tokens * HEAD_DIM * 2 * 2
    far_flops = b_sz * Q_HEADS_PER_CHIP * (4 * far_tokens * HEAD_DIM)
    roof_far = roofline_report(far_flops, far_kv_bytes, target="v5p")

    glob_kv_bytes = b_sz * KV_HEADS_PER_CHIP * total_tokens * HEAD_DIM * 2 * 2
    glob_flops = b_sz * Q_HEADS_PER_CHIP * (4 * total_tokens * HEAD_DIM + 2 * D_REL * REL_EXTENT)
    roof_glob = roofline_report(glob_flops, glob_kv_bytes, target="v5p")

    print("\n[far_decode standalone] " + aot_far.summary())
    print("[far_decode fused]      " + aot_far_fused.summary())
    print("[far_decode roofline @3072 far] " + roof_far.summary())
    print("[global_decode full]    " + aot_global.summary())
    print("[global_decode roofline @4096 ctx] " + roof_glob.summary())


@pytest.mark.parametrize("is_local", [True, False], ids=["local_1024", "global"])
def test_aot_v5p_rel_prefill_full_shapes(is_local: bool):
    """AOT-compile causal relative-bias prefill + gate_sink on TPU v5p (B=1, T=2048, 12Q/2KV)."""
    b_sz = 1
    seq_len = 2048

    inputs = (
        jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, seq_len, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, seq_len, D_REL), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, seq_len, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, KV_HEADS_PER_CHIP, seq_len, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((D_REL, PREFILL_REL_PROJ_COLS), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, seq_len, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32),
    )

    fn = functools.partial(rel_prefill_attention_pallas, is_local=is_local)
    aot = check_aot(fn, inputs, target="v5p")
    assert aot.generated_code_bytes > 0

    # Effective attended (q, k) pairs for T=2048:
    # - local (window=1024): first 1024 tokens attend ~512.5 avg, next 1024 attend 1024 -> ~1.57M pairs
    # - global (causal): T*(T+1)/2 = 2,098,176 pairs
    if is_local:
        eff_pairs = REL_EXTENT * (REL_EXTENT + 1) // 2 + (seq_len - REL_EXTENT) * REL_EXTENT
    else:
        eff_pairs = seq_len * (seq_len + 1) // 2
    # FLOPs: 4 * D per attended (q, k) pair + relative bias (2 * D_REL * 1280 per Q token)
    flops = b_sz * Q_HEADS_PER_CHIP * (4 * eff_pairs * HEAD_DIM + 2 * seq_len * D_REL * PREFILL_REL_PROJ_COLS)
    # HBM bytes: Q + gate + out (12 heads * T * 128 * 2B), R (12 * T * 16 * 2B), K + V (2 * T * 128 * 2B)
    bytes_accessed = b_sz * (
        3 * Q_HEADS_PER_CHIP * seq_len * HEAD_DIM * 2
        + Q_HEADS_PER_CHIP * seq_len * D_REL * 2
        + 2 * KV_HEADS_PER_CHIP * seq_len * HEAD_DIM * 2
    )
    roof = roofline_report(flops, bytes_accessed, target="v5p")

    print(f"\n[prefill T={seq_len} is_local={is_local}] " + aot.summary())
    print(f"[prefill T={seq_len} is_local={is_local} roofline] " + roof.summary())
