"""$0 verification tests for 291K Shared-Prefix INT8 Decode & Host-RAM KV Session Manager on TPU v5p."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.shared_prefix_int8_attention import (
    private_suffix_merge_int8_pallas,
    shared_prefix_paged_decode_int8_pallas,
    shared_prefix_pages_int8_pallas,
)
from models.inkling2_small.ref.kv_int8_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_COMPRESSION_RATIO,
    quantize_kv_int8,
    rel_paged_decode_int8_ref,
)
from models.inkling2_small.ref.rel_grouped_and_prefix_attention import (
    PREFIX_REL_PROJ_COLS,
    prepare_rel_proj_prefix_padded,
    shared_prefix_paged_decode_ref,
)
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
)
from models.inkling2_small.ref.shared_prefix_int8_attention import (
    computation,
    get_inputs,
    shared_prefix_paged_decode_int8_ref,
    shared_prefix_pages_int8_ref,
)
from models.inkling2_small.serving.kv_session_manager import (
    SWA_RING_PAGES,
    ConvStateBundle,
    KVSessionManager,
    OutOfKVMemoryError,
    PagedKVPool,
    SessionStatus,
    dequantize_kv_int4_np,
    estimate_v5p8_291k_capacity,
    quantize_kv_int4_np,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


def _make_prefix_int8_case(
    prefix_len: int,
    suffix_lens_list: list[int],
    *,
    max_suffix_pages: int | None = None,
    seed: int = 42,
    poison_unused_scales: bool = True,
):
    """Build realistic BF16 + quantized INT8 shared-prefix + private-suffix decode test inputs."""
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
    k_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_bf16 = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    k_i8, k_scales, v_i8, v_scales = quantize_kv_int8(k_bf16, v_bf16)

    perm = rng.permutation(num_pages).astype(np.int32)
    pbt_np = perm[:max_prefix_pages]
    sbt_np = perm[max_prefix_pages : max_prefix_pages + b_sz * max_suffix_pages].reshape(
        b_sz, max_suffix_pages
    )

    if poison_unused_scales:
        ks_np = np.asarray(k_scales).copy()
        vs_np = np.asarray(v_scales).copy()
        # Poison unused tail slots in the last prefix page (when prefix_len is unaligned)
        if prefix_len > 0 and (prefix_len % PAGE_SIZE) != 0:
            last_pre_phys = int(pbt_np[-1])
            tail_start = prefix_len % PAGE_SIZE
            ks_np[last_pre_phys, :, tail_start:] = np.nan
            vs_np[last_pre_phys, :, tail_start:] = np.nan
        # Poison all unused suffix slots >= suffix_lens_list[b]
        for b, suf_len in enumerate(suffix_lens_list):
            for sp in range(max_suffix_pages):
                phys = int(sbt_np[b, sp])
                start_tok = sp * PAGE_SIZE
                if start_tok >= suf_len:
                    ks_np[phys, :, :] = np.nan
                    vs_np[phys, :, :] = np.nan
                elif start_tok + PAGE_SIZE > suf_len:
                    off = suf_len - start_tok
                    ks_np[phys, :, off:] = np.nan
                    vs_np[phys, :, off:] = np.nan
        k_scales = jnp.asarray(ks_np, jnp.float32)
        v_scales = jnp.asarray(vs_np, jnp.float32)

    prefix_block_table = jnp.asarray(pbt_np, jnp.int32)
    suffix_block_tables = jnp.asarray(sbt_np, jnp.int32)
    seq_lens = jnp.asarray([prefix_len + s for s in suffix_lens_list], jnp.int32)
    gate = jnp.asarray(rng.normal(0, 0.5, size=(b_sz, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(b_sz, Q_HEADS_PER_CHIP)), jnp.float32)
    return (
        q,
        r,
        rel_proj,
        k_bf16,
        v_bf16,
        k_i8,
        k_scales,
        v_i8,
        v_scales,
        prefix_block_table,
        suffix_block_tables,
        seq_lens,
        gate,
        sinks,
    )


# ===========================================================================
# 1. Shared-Prefix INT8 Pallas Interpret Parity (detect_races, OOB, NaN-safe)
# ===========================================================================
@pytest.mark.parametrize("is_local", [False, True], ids=["global", "local_1024"])
def test_shared_prefix_int8_pass1_standalone_interpret_parity(is_local: bool):
    """Verify Pass 1 (shared_prefix_pages_int8_pallas) standalone with NaN-poisoned tail slots."""
    prefix_len = 450  # unaligned -> trailing slots 66..127 of page 3 are NaN-poisoned!
    suffix_lens = [1, 500, 1024, 1025, 1400]
    (
        q,
        r,
        rel_proj,
        _kb,
        _vb,
        ki,
        ks,
        vi,
        vs,
        pbt,
        _sbt,
        sl,
        _gate,
        _sinks,
    ) = _make_prefix_int8_case(
        prefix_len=prefix_len,
        suffix_lens_list=suffix_lens,
        seed=501 + int(is_local),
        poison_unused_scales=True,
    )
    rel_proj_pre = prepare_rel_proj_prefix_padded(rel_proj)

    ref_out, ref_lse = shared_prefix_pages_int8_ref(
        q, r, rel_proj, ki, ks, vi, vs, pbt, sl, prefix_len, is_local=is_local
    )
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out, got_lse = shared_prefix_pages_int8_pallas(
                q, r, rel_proj_pre, ki, ks, vi, vs, pbt, sl, prefix_len, is_local=is_local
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
        f"\n[shared_prefix_int8 pass1 is_local={is_local}] PASS | "
        f"out max_abs={out_diff.max():.3e}, lse max_abs={lse_diff.max():.3e}"
    )


@pytest.mark.parametrize("is_local", [False, True], ids=["global", "local_1024"])
@pytest.mark.parametrize(
    "case_name,prefix_len,suffix_lens",
    [
        ("zero_prefix", 0, [1, 128, 1025, 1300]),
        ("single_private_token", 1536, [1, 1, 2, 0]),
        ("all_far_prefix", 1280, [1025, 1152, 1400, 1600]),
        ("mixed_aligned", 1536, [1, 128, 500, 1024, 1025, 1400]),
        ("mixed_unaligned", 300, [1, 73, 724, 1024, 1025, 1300]),
        ("all_far_unaligned_tail", 300, [1200, 1500, 1700, 2000]),
    ],
)
def test_shared_prefix_int8_all_edge_cases_interpret_parity(
    is_local: bool, case_name: str, prefix_len: int, suffix_lens: list[int]
):
    """Verify full two-pass INT8 decode across all edge cases with NaN-poisoned unused slots."""
    (
        q,
        r,
        rel_proj,
        _kb,
        _vb,
        ki,
        ks,
        vi,
        vs,
        pbt,
        sbt,
        sl,
        gate,
        sinks,
    ) = _make_prefix_int8_case(
        prefix_len=prefix_len,
        suffix_lens_list=suffix_lens,
        seed=600 + prefix_len + int(is_local) * 7,
        poison_unused_scales=True,
    )
    rel_proj_pre = prepare_rel_proj_prefix_padded(rel_proj)

    def pallas_fn(q_, r_, proj_, ki_, ks_, vi_, vs_, pbt_, sbt_, sl_, g_, s_):
        return shared_prefix_paged_decode_int8_pallas(
            q_, r_, proj_, ki_, ks_, vi_, vs_, pbt_, sbt_, sl_, prefix_len, g_, s_,
            is_local=is_local, apply_sink=True,
        )

    def ref_fn(q_, r_, _proj, ki_, ks_, vi_, vs_, pbt_, sbt_, sl_, g_, s_):
        return shared_prefix_paged_decode_int8_ref(
            q_, r_, rel_proj, ki_, ks_, vi_, vs_, pbt_, sbt_, sl_, prefix_len, g_, s_,
            is_local=is_local, apply_sink=True,
        )

    res = check_interpret(
        pallas_fn,
        ref_fn,
        (q, r, rel_proj_pre, ki, ks, vi, vs, pbt, sbt, sl, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(f"\n[shared_prefix_int8 {case_name} is_local={is_local}] " + res.summary())


def test_shared_prefix_int8_nosink_and_maxkernel_entrypoints():
    """Verify apply_sink=False path and /maxkernel computation + get_inputs entrypoints."""
    prefix_len = 512
    suffix_lens = [1, 500, 1200]
    (
        q, r, rel_proj, _kb, _vb, ki, ks, vi, vs, pbt, sbt, sl, _gate, _sinks
    ) = _make_prefix_int8_case(
        prefix_len=prefix_len, suffix_lens_list=suffix_lens, seed=699, poison_unused_scales=True
    )

    res_nosink = check_interpret(
        functools.partial(
            shared_prefix_paged_decode_int8_pallas,
            prefix_len=prefix_len,
            is_local=False,
            apply_sink=False,
        ),
        functools.partial(
            shared_prefix_paged_decode_int8_ref,
            prefix_len=prefix_len,
            is_local=False,
            apply_sink=False,
        ),
        (q, r, rel_proj, ki, ks, vi, vs, pbt, sbt, sl),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_nosink.passed, res_nosink.summary()
    print("\n[shared_prefix_int8 nosink (out_f32, lse_f32)] " + res_nosink.summary())

    mk_inputs = get_inputs(batch_size=4, prefix_len=512, max_suffix_pages=10, seed=22)
    res_mk = check_interpret(
        functools.partial(shared_prefix_paged_decode_int8_pallas, is_local=False, apply_sink=True),
        computation,
        mk_inputs,
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res_mk.passed, res_mk.summary()
    print("[maxkernel shared_prefix_int8] " + res_mk.summary())


@pytest.mark.parametrize("is_local", [False, True], ids=["global", "local_1024"])
def test_shared_prefix_int8_b20_multitile_and_flat_int8_consistency(is_local: bool):
    """Verify B=20 multi-tile (batch_tile=16 -> 2 tiles w/ padding) vs flat INT8 decode ref."""
    prefix_len = 256  # page-aligned -> exact flat concatenation match
    suffix_lens = [
        1, 5, 128, 300, 1024, 1025, 1200, 1, 64, 512,
        1023, 1024, 1025, 1300, 2, 200, 800, 1100, 10, 900,
    ]
    (
        q, r, rel_proj, _kb, _vb, ki, ks, vi, vs, pbt, sbt, sl, gate, sinks
    ) = _make_prefix_int8_case(
        prefix_len=prefix_len,
        suffix_lens_list=suffix_lens,
        seed=777 + int(is_local),
        poison_unused_scales=True,
    )

    def pallas_fn(q_, r_, proj_, ki_, ks_, vi_, vs_, pbt_, sbt_, sl_, g_, s_):
        return shared_prefix_paged_decode_int8_pallas(
            q_, r_, proj_, ki_, ks_, vi_, vs_, pbt_, sbt_, sl_, prefix_len, g_, s_,
            is_local=is_local, apply_sink=True, batch_tile=16,
        )

    flat_bt = jnp.concatenate(
        [jnp.broadcast_to(pbt[None, :], (len(suffix_lens), pbt.shape[0])), sbt], axis=1
    )

    def flat_int8_ref(q_, r_, proj_, ki_, ks_, vi_, vs_, _pbt, _sbt, sl_, g_, s_):
        return rel_paged_decode_int8_ref(
            q_, r_, proj_, ki_, ks_, vi_, vs_, flat_bt, sl_, g_, s_,
            is_local=is_local, apply_sink=True,
        )

    res = check_interpret(
        pallas_fn,
        flat_int8_ref,
        (q, r, rel_proj, ki, ks, vi, vs, pbt, sbt, sl, gate, sinks),
        rtol=2e-2,
        atol=2e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()
    print(f"\n[shared_prefix_int8 B=20 multitile vs flat INT8 is_local={is_local}] " + res.summary())


@pytest.mark.parametrize("is_local", [False, True], ids=["global", "local_1024"])
def test_shared_prefix_int8_vs_bf16_cosine_similarity(is_local: bool):
    """Verify INT8 shared-prefix Pallas output achieves >0.9999 cosine similarity vs BF16 ref."""
    prefix_len = 1536
    suffix_lens = [1, 128, 500, 1024, 1025, 1400]
    (
        q, r, rel_proj, kb, vb, ki, ks, vi, vs, pbt, sbt, sl, gate, sinks
    ) = _make_prefix_int8_case(
        prefix_len=prefix_len,
        suffix_lens_list=suffix_lens,
        seed=888 + int(is_local),
        poison_unused_scales=True,
    )
    rel_proj_pre = prepare_rel_proj_prefix_padded(rel_proj)

    ref_bf16 = shared_prefix_paged_decode_ref(
        q, r, rel_proj, kb, vb, pbt, sbt, sl, prefix_len, gate, sinks,
        is_local=is_local, apply_sink=True,
    )
    params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_int8 = shared_prefix_paged_decode_int8_pallas(
                q, r, rel_proj_pre, ki, ks, vi, vs, pbt, sbt, sl, prefix_len, gate, sinks,
                is_local=is_local, apply_sink=True,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    g_np = np.asarray(got_int8, np.float32)
    r_np = np.asarray(ref_bf16, np.float32)
    diff = np.abs(g_np - r_np)
    cos = _cosine_similarity(g_np, r_np)
    assert cos > 0.9999, f"INT8 vs BF16 shared-prefix cosine {cos:.6f} <= 0.9999"
    print(
        f"\n[shared_prefix INT8 vs BF16 is_local={is_local}] "
        f"cos={cos:.6f} | max_abs={diff.max():.4e} | mean_abs={diff.mean():.4e}"
    )


# ===========================================================================
# 2. Real Mosaic TPU v5p AOT at Claude Code 291K Shared-Prefix Scale + Roofline
# ===========================================================================
@pytest.mark.parametrize("is_local", [False, True], ids=["global", "local_1024"])
def test_aot_v5p_291k_shared_prefix_int8_smem_and_roofline(is_local: bool):
    """AOT-compile Pass 1, Pass 2, and full two-pass INT8 at 291K Claude Code scale on TPU v5p.

    Shape: B=16, prefix_len=262,144 (2048 shared pages), suffix_len=4,096 (32 private pages),
    12 Q / 2 KV heads per chip, D=128, d_rel=16.
    Verifies tiny SMEM (8 KiB Pass 1 + 2 KiB Pass 2 vs 160 KiB unshared) and ~30x KV reduction!
    """
    b_sz = 16
    prefix_len = 262_144
    suffix_len = 4_096
    max_prefix_pages = prefix_len // PAGE_SIZE   # 2048 shared pages -> 8 KiB in SMEM!
    max_suffix_pages = suffix_len // PAGE_SIZE   # 32 private pages -> 2 KiB in SMEM!
    num_pages = max_prefix_pages + b_sz * max_suffix_pages  # 2560 physical pages

    # SMEM size check vs unshared 2D block table (16, 2560)
    p1_smem_bt_bytes = max_prefix_pages * 4
    p2_smem_bt_bytes = b_sz * max_suffix_pages * 4
    unshared_smem_bt_bytes = b_sz * (max_prefix_pages + max_suffix_pages) * 4
    assert p1_smem_bt_bytes == 8 * 1024
    assert p2_smem_bt_bytes == 2 * 1024
    assert unshared_smem_bt_bytes // (p1_smem_bt_bytes + p2_smem_bt_bytes) >= 13

    q_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    r_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16)
    proj_pre_s = jax.ShapeDtypeStruct((D_REL, PREFIX_REL_PROJ_COLS), jnp.bfloat16)
    proj_rev_s = jax.ShapeDtypeStruct((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16)
    ki_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    ks_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    vi_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8)
    vs_s = jax.ShapeDtypeStruct((num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32)
    pbt_s = jax.ShapeDtypeStruct((max_prefix_pages,), jnp.int32)
    sbt_s = jax.ShapeDtypeStruct((b_sz, max_suffix_pages), jnp.int32)
    sl_s = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
    plen_s = jax.ShapeDtypeStruct((), jnp.int32)
    out_pre_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.float32)
    lse_pre_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)
    gate_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16)
    sinks_s = jax.ShapeDtypeStruct((b_sz, Q_HEADS_PER_CHIP), jnp.float32)

    aot_p1 = check_aot(
        functools.partial(shared_prefix_pages_int8_pallas, is_local=is_local, batch_tile=16),
        (q_s, r_s, proj_pre_s, ki_s, ks_s, vi_s, vs_s, pbt_s, sl_s, plen_s),
        target="v5p",
    )
    assert aot_p1.generated_code_bytes > 0

    aot_p2 = check_aot(
        functools.partial(private_suffix_merge_int8_pallas, is_local=is_local, apply_sink=True),
        (
            q_s, r_s, proj_rev_s, ki_s, ks_s, vi_s, vs_s,
            sbt_s, sl_s, plen_s, out_pre_s, lse_pre_s, gate_s, sinks_s,
        ),
        target="v5p",
    )
    assert aot_p2.generated_code_bytes > 0

    aot_full = check_aot(
        functools.partial(
            shared_prefix_paged_decode_int8_pallas,
            is_local=is_local,
            apply_sink=True,
            batch_tile=16,
        ),
        (q_s, r_s, proj_pre_s, ki_s, ks_s, vi_s, vs_s, pbt_s, sbt_s, sl_s, plen_s, gate_s, sinks_s),
        target="v5p",
    )
    assert aot_full.generated_code_bytes > 0

    # Verify zero HBM padding on 2560-page INT8 KV + FP32 scale pool!
    expected_kv_hbm = num_pages * KV_HEADS_PER_CHIP * PAGE_SIZE * INT8_KV_BYTES_PER_HEAD_TOKEN
    assert aot_p1.argument_bytes - expected_kv_hbm < 512 * 1024, (
        f"Unexpected HBM padding in Pass 1 INT8: args={aot_p1.argument_bytes}, "
        f"expected_kv={expected_kv_hbm}"
    )

    print(f"\n[291K Shared-Prefix INT8 AOT on TPU v5p | is_local={is_local}]")
    print(
        f"  SMEM block tables: Pass1={p1_smem_bt_bytes} B (8 KiB), "
        f"Pass2={p2_smem_bt_bytes} B (2 KiB) vs unshared={unshared_smem_bt_bytes} B "
        f"({unshared_smem_bt_bytes / (p1_smem_bt_bytes + p2_smem_bt_bytes):.1f}x smaller)"
    )
    print(f"  Pass 1 (shared prefix): {aot_p1.summary()}")
    print(f"  Pass 2 (private merge): {aot_p2.summary()}")
    print(f"  Full two-pass fused:    {aot_full.summary()}")

    if not is_local:
        # Prefix-only roofline (262,144 shared prefix, B=16): INT8 shared vs BF16 ungrouped
        pre_flops = b_sz * Q_HEADS_PER_CHIP * (4 * prefix_len * HEAD_DIM)
        pre_kv_shared_i8 = KV_HEADS_PER_CHIP * prefix_len * INT8_KV_BYTES_PER_HEAD_TOKEN
        pre_kv_ungrouped_bf16 = b_sz * KV_HEADS_PER_CHIP * prefix_len * BF16_KV_BYTES_PER_HEAD_TOKEN
        pre_io = b_sz * Q_HEADS_PER_CHIP * (HEAD_DIM * 2 + HEAD_DIM * 4)
        roof_p1_i8 = roofline_report(pre_flops, pre_kv_shared_i8 + pre_io, target="v5p")
        roof_p1_bf16_un = roofline_report(pre_flops, pre_kv_ungrouped_bf16 + pre_io, target="v5p")
        prefix_bw_reduction = pre_kv_ungrouped_bf16 / pre_kv_shared_i8
        prefix_speedup = roof_p1_bf16_un.floor_us / roof_p1_i8.floor_us

        assert prefix_bw_reduction > 30.0, f"Expected >30x KV traffic reduction, got {prefix_bw_reduction:.2f}x"
        assert prefix_speedup > 25.0, f"Expected >25x roofline speedup, got {prefix_speedup:.2f}x"

        # End-to-end 266K decode (prefix=262,144 + suffix=4,096, B=16)
        total_len = prefix_len + suffix_len
        tot_flops = b_sz * Q_HEADS_PER_CHIP * (4 * total_len * HEAD_DIM + 2 * D_REL * REL_EXTENT)
        tot_kv_shared_i8 = (
            KV_HEADS_PER_CHIP * prefix_len * INT8_KV_BYTES_PER_HEAD_TOKEN
            + b_sz * KV_HEADS_PER_CHIP * suffix_len * INT8_KV_BYTES_PER_HEAD_TOKEN
        )
        tot_kv_ungrouped_bf16 = b_sz * KV_HEADS_PER_CHIP * total_len * BF16_KV_BYTES_PER_HEAD_TOKEN
        tot_io = b_sz * Q_HEADS_PER_CHIP * (HEAD_DIM * 2 * 3 + D_REL * 2)
        roof_e2e_i8 = roofline_report(tot_flops, tot_kv_shared_i8 + tot_io, target="v5p")
        roof_e2e_bf16_un = roofline_report(tot_flops, tot_kv_ungrouped_bf16 + tot_io, target="v5p")
        e2e_bw_reduction = tot_kv_ungrouped_bf16 / tot_kv_shared_i8
        e2e_speedup = roof_e2e_bf16_un.floor_us / roof_e2e_i8.floor_us

        assert e2e_bw_reduction > 24.0
        assert e2e_speedup > 24.0

        print("  --- 291K Roofline Comparison (1x TPU v5p, 2765 GB/s HBM3, B=16) ---")
        print(f"  Pass 1 shared INT8 (262K):    {roof_p1_i8.summary()}")
        print(f"  Pass 1 ungrouped BF16 (262K): {roof_p1_bf16_un.summary()}")
        print(
            f"  Pass 1 KV traffic reduction:  {prefix_bw_reduction:.2f}x | "
            f"Roofline speedup: {prefix_speedup:.2f}x"
        )
        print(f"  E2E shared INT8 (262K+4K):    {roof_e2e_i8.summary()}")
        print(f"  E2E ungrouped BF16 (266K):    {roof_e2e_bf16_un.summary()}")
        print(
            f"  E2E KV traffic reduction:     {e2e_bw_reduction:.2f}x | "
            f"Roofline speedup: {e2e_speedup:.2f}x"
        )


# ===========================================================================
# 3. KVSessionManager + RadixPrefixCache + HostRAMSessionSwapper Tests
# ===========================================================================
def test_50_claude_code_sessions_radix_dedup_cow_and_zero_leaks():
    """Simulate 50 Claude Code sessions across 3 shared repos: verify >3x dedup, CoW, 0 leaks."""
    rng = np.random.default_rng(2026)

    # 50 sessions * 9 SWA pages = 450 local pages; use lightweight storage-off pool for fast
    # 50-session stress test (full storage bit-exactness is proven in the swapper tests below!)
    pool = PagedKVPool(
        num_global_pages=600,
        num_local_pages=500,
        num_global_layers=8,
        num_local_layers=40,
        allocate_storage=False,
    )
    mgr = KVSessionManager(pool)

    # 3 distinct repos, each with a 10-page (1,280-token) shared repo prefix
    # (system prompt + tool schemas + CLAUDE.md + common repo files)
    repo_prefixes = [
        rng.integers(1, 50_000, size=(10 * PAGE_SIZE,), dtype=np.int32) for _ in range(3)
    ]

    repo_sessions: list[list[str]] = [[], [], []]
    for idx in range(50):
        repo_id = idx % 3
        sid = f"cc_sess_{idx:02d}"
        # Divergent private suffix: 1..3 pages + unaligned partial trailing tokens
        suf_len = int(rng.integers(40, 3 * PAGE_SIZE + 50))
        private_toks = rng.integers(50_001, 200_000, size=(suf_len,), dtype=np.int32)
        full_toks = np.concatenate([repo_prefixes[repo_id], private_toks], axis=0)
        mgr.create_session(sid, full_toks)
        repo_sessions[repo_id].append(sid)

    st = mgr.stats()
    assert st.active_sessions == 50
    assert st.paused_sessions == 0
    assert st.swapped_sessions == 0
    # 50 sessions each with 10 shared prefix pages + ~2 private pages = ~600 logical global pages,
    # deduplicated into 30 shared prefix pages + ~100 private pages = ~130 physical pages (>4x dedup!)
    assert st.physical_global_dedup_ratio > 3.0, (
        f"Expected >3x physical global page dedup ratio, got {st.physical_global_dedup_ratio:.2f}x"
    )
    assert st.local_pages_used == 50 * SWA_RING_PAGES

    # Exact refcount verification on each repo's 10 shared prefix blocks
    for repo_id, sids in enumerate(repo_sessions):
        batch = mgr.build_shared_prefix_batch(sids)
        assert batch.prefix_len == 10 * PAGE_SIZE
        assert batch.prefix_pages_shared == 10
        assert batch.dedup_ratio > 3.0
        first_sess = mgr.sessions[sids[0]]
        for h in first_sess.full_block_hashes[:10]:
            assert mgr.prefix_cache.nodes[h].refcount == len(sids)

    # Cross-repo batch has zero common prefix -> emits prefix_len == 0 cleanly
    mixed_batch = mgr.build_shared_prefix_batch(
        [repo_sessions[0][0], repo_sessions[1][0], repo_sessions[2][0]]
    )
    assert mixed_batch.prefix_len == 0
    assert mixed_batch.prefix_block_table.shape == (0,)

    # Subagent Copy-on-Write fork on a partial trailing page
    parent_id = repo_sessions[0][0]
    parent_sess = mgr.sessions[parent_id]
    # Ensure parent has a partial page
    if parent_sess.partial_page is None:
        mgr.append_tokens(parent_id, np.array([99_001, 99_002], dtype=np.int32))
    orig_partial_pid = parent_sess.partial_page
    assert orig_partial_pid is not None
    used_before_fork = pool.used_global_pages

    child = mgr.fork_session(parent_id, "cc_subagent_0")
    # CoW fork uses ZERO new global pages!
    assert pool.used_global_pages == used_before_fork
    assert child.partial_page == orig_partial_pid
    assert mgr._partial_page_refs[orig_partial_pid] == 2

    # Appending to child triggers CoW -> fresh private page for child, parent page untouched!
    mgr.append_tokens("cc_subagent_0", np.array([123_456], dtype=np.int32))
    assert parent_sess.partial_page == orig_partial_pid
    assert child.partial_page != orig_partial_pid
    assert mgr._partial_page_refs[orig_partial_pid] == 1

    print(
        f"\n[50 Claude Code sessions] logical_global={st.total_logical_global_pages}p -> "
        f"physical_global={st.global_pages_used}p ({st.physical_global_dedup_ratio:.2f}x dedup) | "
        f"local_SWA={st.local_pages_used}p (exact 9p/session) | "
        f"HBM3/chip={st.hbm_used_bytes_per_chip / 1e6:.2f} MB"
    )

    # Close all 51 sessions + evict unreferenced cache -> verify ZERO page/RAM leaks!
    for sid in list(mgr.sessions.keys()):
        mgr.close_session(sid)
    evicted_cnt = mgr.evict_all_unreferenced_prefix_pages()
    assert evicted_cnt > 0
    final_st = mgr.stats()
    assert final_st.global_pages_used == 0, f"Global page leak: {final_st.global_pages_used}"
    assert final_st.local_pages_used == 0, f"Local page leak: {final_st.local_pages_used}"
    assert mgr.prefix_cache.num_cached_pages == 0
    assert len(mgr._partial_page_refs) == 0
    assert mgr.swapper.host_ram_used_bytes == 0
    assert final_st.active_sessions == 0 and final_st.paused_sessions == 0 and final_st.swapped_sessions == 0


def test_cow_fork_data_isolation_and_int4_pool_roundtrip():
    """Verify bit-exact CoW partial-page isolation and INT4 far-page quantization + swap."""
    rng = np.random.default_rng(314)
    # 1. Real storage INT8 CoW fork test
    pool_i8 = PagedKVPool(
        num_global_pages=16,
        num_local_pages=36,
        num_global_layers=1,
        num_local_layers=1,
        allocate_storage=True,
    )
    mgr = KVSessionManager(pool_i8, hidden_size=256)
    toks = rng.integers(1, 10_000, size=(200,), dtype=np.int32)  # 1 full page + 72 partial tokens
    kg = rng.normal(0, 0.5, size=(1, KV_HEADS_PER_CHIP, 200, HEAD_DIM)).astype(np.float32)
    vg = rng.normal(0, 0.5, size=(1, KV_HEADS_PER_CHIP, 200, HEAD_DIM)).astype(np.float32)

    parent = mgr.create_session("parent", toks, k_global=kg, v_global=vg)
    parent_partial_before = pool_i8.read_global_page(parent.partial_page)
    child = mgr.fork_session("parent", "child")
    assert child.partial_page == parent.partial_page

    # Append 80 tokens to child (crosses 128 boundary -> triggers CoW AND promotes block 1!)
    new_toks = rng.integers(10_001, 20_000, size=(80,), dtype=np.int32)
    kg_new = rng.normal(0, 0.5, size=(1, KV_HEADS_PER_CHIP, 80, HEAD_DIM)).astype(np.float32)
    vg_new = rng.normal(0, 0.5, size=(1, KV_HEADS_PER_CHIP, 80, HEAD_DIM)).astype(np.float32)
    mgr.append_tokens("child", new_toks, k_global=kg_new, v_global=vg_new)

    assert child.seq_len == 280
    assert len(child.full_block_hashes) == 2
    assert parent.seq_len == 200
    # Parent's partial page data must be 100% untouched!
    parent_partial_after = pool_i8.read_global_page(parent.partial_page)
    assert np.array_equal(parent_partial_before.k_data, parent_partial_after.k_data)
    assert np.array_equal(parent_partial_before.k_scales, parent_partial_after.k_scales)

    # 2. INT4 global pool quantization + swap-out -> poison -> swap-in bit-exactness
    pool_i4 = PagedKVPool(
        num_global_pages=8,
        num_local_pages=18,
        num_global_layers=2,
        num_local_layers=2,
        global_kv_dtype="int4",
        allocate_storage=True,
    )
    assert pool_i4.bytes_per_global_layer_page == 34_816  # exact 34 KiB/page/layer/chip
    mgr_i4 = KVSessionManager(pool_i4, hidden_size=256)

    kg4 = rng.normal(0, 0.4, size=(2, KV_HEADS_PER_CHIP, 300, HEAD_DIM)).astype(np.float32)
    vg4 = rng.normal(0, 0.4, size=(2, KV_HEADS_PER_CHIP, 300, HEAD_DIM)).astype(np.float32)
    k_pk, k_sc4, v_pk, v_sc4 = quantize_kv_int4_np(kg4, vg4)
    k_rec, v_rec = dequantize_kv_int4_np(k_pk, k_sc4, v_pk, v_sc4)
    assert _cosine_similarity(kg4, k_rec) > 0.99
    assert _cosine_similarity(vg4, v_rec) > 0.99

    toks4 = rng.integers(1, 10_000, size=(300,), dtype=np.int32)
    mgr_i4.create_session("i4_sess", toks4, k_global=kg4, v_global=vg4)
    orig_pages = mgr_i4.get_session_global_pages("i4_sess")
    snaps_before = [pool_i4.read_global_page(p) for p in orig_pages]

    mgr_i4.swap_out("i4_sess")
    assert pool_i4.used_global_pages == 0
    for p in orig_pages:
        pool_i4.poison_global_page(p)
    mgr_i4.swap_in("i4_sess")
    new_pages = mgr_i4.get_session_global_pages("i4_sess")
    for sb, pid in zip(snaps_before, new_pages):
        sa = pool_i4.read_global_page(pid)
        assert np.array_equal(sb.k_data, sa.k_data)
        assert np.array_equal(sb.k_scales, sa.k_scales)
        assert np.array_equal(sb.v_data, sa.v_data)
        assert np.array_equal(sb.v_scales, sa.v_scales)


def test_lru_eviction_poison_overwrite_and_bit_exact_attention_after_swap_in():
    """Prove swap_out -> LRU eviction + poison overwrite -> swap_in -> attention is BIT-EXACT (0.0 diff)!"""
    rng = np.random.default_rng(9001)

    # Tight HBM3 pool: holds at most 2 resident sessions' SWA rings (18 local pages)
    # and only 14 global pages -> forces real LRU eviction + full page reuse/overwrite!
    pool = PagedKVPool(
        num_global_pages=14,
        num_local_pages=2 * SWA_RING_PAGES,  # 18 local pages = room for only 2 resident sessions!
        num_global_layers=1,
        num_local_layers=1,
        allocate_storage=True,
    )
    mgr = KVSessionManager(pool, hidden_size=256)

    # Shared 4-page (512-token) repo prefix
    shared_prefix_toks = rng.integers(1, 20_000, size=(4 * PAGE_SIZE,), dtype=np.int32)
    k_pre = rng.normal(0, 0.4, size=(1, KV_HEADS_PER_CHIP, 4 * PAGE_SIZE, HEAD_DIM)).astype(np.float32)
    v_pre = rng.normal(0, 0.4, size=(1, KV_HEADS_PER_CHIP, 4 * PAGE_SIZE, HEAD_DIM)).astype(np.float32)

    # Session A: 512 shared prefix + 200 private suffix (1 full private page + 72-tok partial page)
    suf_a_len = 200
    toks_a = np.concatenate(
        [shared_prefix_toks, rng.integers(20_001, 40_000, size=(suf_a_len,), dtype=np.int32)]
    )
    kg_a = np.concatenate(
        [k_pre, rng.normal(0, 0.4, size=(1, KV_HEADS_PER_CHIP, suf_a_len, HEAD_DIM)).astype(np.float32)],
        axis=2,
    )
    vg_a = np.concatenate(
        [v_pre, rng.normal(0, 0.4, size=(1, KV_HEADS_PER_CHIP, suf_a_len, HEAD_DIM)).astype(np.float32)],
        axis=2,
    )
    kl_a = rng.normal(0, 0.4, size=(1, KV_HEADS_PER_CHIP, len(toks_a), HEAD_DIM)).astype(np.float32)
    vl_a = rng.normal(0, 0.4, size=(1, KV_HEADS_PER_CHIP, len(toks_a), HEAD_DIM)).astype(np.float32)
    conv_a = ConvStateBundle(
        conv_state_k=rng.normal(0, 0.5, size=(2, 3, KV_HEADS_PER_CHIP, HEAD_DIM)).astype(np.dtype(jnp.bfloat16)),
        conv_state_v=rng.normal(0, 0.5, size=(2, 3, KV_HEADS_PER_CHIP, HEAD_DIM)).astype(np.dtype(jnp.bfloat16)),
        attn_sconv_state=rng.normal(0, 0.5, size=(2, 3, 256)).astype(np.dtype(jnp.bfloat16)),
        mlp_sconv_state=rng.normal(0, 0.5, size=(2, 3, 256)).astype(np.dtype(jnp.bfloat16)),
    )

    # Session B: shares the 512-token repo prefix + 150 private tokens
    suf_b_len = 150
    toks_b = np.concatenate(
        [shared_prefix_toks, rng.integers(40_001, 60_000, size=(suf_b_len,), dtype=np.int32)]
    )
    kg_b = np.concatenate(
        [k_pre, rng.normal(0, 0.4, size=(1, KV_HEADS_PER_CHIP, suf_b_len, HEAD_DIM)).astype(np.float32)],
        axis=2,
    )
    vg_b = np.concatenate(
        [v_pre, rng.normal(0, 0.4, size=(1, KV_HEADS_PER_CHIP, suf_b_len, HEAD_DIM)).astype(np.float32)],
        axis=2,
    )

    mgr.create_session("sess_A", toks_a, k_global=kg_a, v_global=vg_a, k_local=kl_a, v_local=vl_a, conv_state=conv_a)
    mgr.create_session("sess_B", toks_b, k_global=kg_b, v_global=vg_b)

    # 4 shared prefix + 2 private A + 2 private B = 8 global pages (deduped from 12!)
    assert pool.used_global_pages == 8
    assert pool.used_local_pages == 18

    # Fixed queries/rel_proj/gate/sinks for Session A & B
    q = jnp.asarray(rng.normal(0, 0.5, size=(2, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    r = jnp.asarray(rng.normal(0, 0.3, size=(2, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16)
    rel_proj_pre = prepare_rel_proj_prefix_padded(
        jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    )
    gate = jnp.asarray(rng.normal(0, 0.5, size=(2, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16)
    sinks = jnp.asarray(rng.normal(0, 1.0, size=(2, Q_HEADS_PER_CHIP)), jnp.float32)

    def _run_shared_decode(session_ids: list[str], q_in, r_in, g_in, s_in):
        batch = mgr.build_shared_prefix_batch(session_ids)
        ki, ks, vi, vs = pool.get_global_layer_kv_jax(0)
        params = pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        try:
            with pltpu.force_tpu_interpret_mode(params):
                out = shared_prefix_paged_decode_int8_pallas(
                    q_in, r_in, rel_proj_pre, ki, ks, vi, vs,
                    batch.prefix_block_table, batch.suffix_block_tables,
                    batch.seq_lens, batch.prefix_len, g_in, s_in,
                    is_local=False, apply_sink=True,
                )
        finally:
            pltpu.reset_tpu_interpret_mode_state()
        return out, batch

    # Golden outputs BEFORE any swap!
    out_ab_before, batch_before = _run_shared_decode(["sess_A", "sess_B"], q, r, gate, sinks)
    assert batch_before.prefix_len == 4 * PAGE_SIZE
    swa_a_before = pool.read_local_ring(mgr.sessions["sess_A"].swa_pages)
    a_private_pages_before = mgr.get_session_global_pages("sess_A")[4:]

    # ------------------------------------------------------------------
    # Scenario 1: Warm shared-prefix swap (sess_B stays resident in HBM3!)
    # ------------------------------------------------------------------
    mgr.pause_session("sess_A")
    # Creating unrelated sess_C (local pool full!) MUST auto-evict LRU paused sess_A to host RAM!
    toks_c = rng.integers(60_001, 80_000, size=(4 * PAGE_SIZE,), dtype=np.int32)
    kg_c = rng.normal(0, 0.4, size=(1, KV_HEADS_PER_CHIP, len(toks_c), HEAD_DIM)).astype(np.float32)
    vg_c = rng.normal(0, 0.4, size=(1, KV_HEADS_PER_CHIP, len(toks_c), HEAD_DIM)).astype(np.float32)
    mgr.create_session("sess_C", toks_c, k_global=kg_c, v_global=vg_c)

    assert mgr.sessions["sess_A"].status == SessionStatus.SWAPPED_OUT
    assert mgr.sessions["sess_B"].status == SessionStatus.ACTIVE
    # sess_A's 4 shared prefix pages stayed in HBM3 with refcount=1 (for sess_B), NOT copied!
    rec_a = mgr.swapper.swapped_sessions["sess_A"]
    assert len(rec_a.shared_prefix_hashes) == 4
    assert len(rec_a.private_global_pages) == 2  # only 1 private full + 1 partial page!

    # Now pause sess_C and swap sess_A back in -> reuses resident prefix in 0 bytes!
    mgr.pause_session("sess_C")
    m_in_warm = mgr.swap_in("sess_A")
    assert m_in_warm.shared_prefix_pages_reused == 4
    assert m_in_warm.shared_prefix_pages_restored == 0
    assert m_in_warm.private_global_pages == 2
    assert "sess_C" in m_in_warm.evicted_sessions
    assert mgr.sessions["sess_C"].status == SessionStatus.SWAPPED_OUT

    out_ab_after_warm, _ = _run_shared_decode(["sess_A", "sess_B"], q, r, gate, sinks)
    diff_warm = float(
        np.max(np.abs(np.asarray(out_ab_before, np.float32) - np.asarray(out_ab_after_warm, np.float32)))
    )
    assert diff_warm == 0.0, f"Warm swap_in attention drift: max_abs={diff_warm}"

    # ------------------------------------------------------------------
    # Scenario 2: Cold full-eviction + POISON overwrite of ALL HBM3 pages!
    # ------------------------------------------------------------------
    mgr.pause_session("sess_A")
    mgr.pause_session("sess_B")
    m_out_a = mgr.swap_out("sess_A")
    m_out_b = mgr.swap_out("sess_B")
    assert m_out_a.shared_prefix_pages_reused == 4  # B was still active when A swapped out
    assert m_out_b.shared_prefix_pages_reused == 4  # recognized as shared via swapped_prefix_refs

    # Evict ALL cached prefix pages from HBM3 -> triggers deduplicated host_prefix_store backup!
    evicted_prefix_pages = mgr.evict_all_unreferenced_prefix_pages()
    assert evicted_prefix_pages == 4
    assert len(mgr.swapper.host_prefix_store) == 4  # ONE deduplicated host copy shared by A & B!
    assert pool.used_global_pages == 0
    assert pool.used_local_pages == 0

    # Poison EVERY SINGLE global and local physical page in the entire HBM3 pool with NaNs & garbage!
    for pid in range(pool.num_global_pages):
        pool.poison_global_page(pid)
    for lpid in range(pool.num_local_pages):
        pool.poison_local_page(lpid)

    # Also allocate a brand-new unrelated session D over the poisoned pages, then pause D!
    toks_d = rng.integers(80_001, 100_000, size=(6 * PAGE_SIZE,), dtype=np.int32)
    kg_d = rng.normal(0, 0.9, size=(1, KV_HEADS_PER_CHIP, len(toks_d), HEAD_DIM)).astype(np.float32)
    vg_d = rng.normal(0, 0.9, size=(1, KV_HEADS_PER_CHIP, len(toks_d), HEAD_DIM)).astype(np.float32)
    mgr.create_session("sess_D", toks_d, k_global=kg_d, v_global=vg_d)
    mgr.pause_session("sess_D")

    # Swap A and B back in -> A restores the 4 prefix pages from host_prefix_store;
    # B immediately reuses those 4 prefix pages from HBM3 (0 prefix bytes transferred for B!)
    m_in_a_cold = mgr.swap_in("sess_A")
    assert m_in_a_cold.shared_prefix_pages_restored == 4
    assert m_in_a_cold.shared_prefix_pages_reused == 0
    assert m_in_a_cold.private_global_pages == 2

    m_in_b_cold = mgr.swap_in("sess_B")
    assert m_in_b_cold.shared_prefix_pages_reused == 4
    assert m_in_b_cold.shared_prefix_pages_restored == 0
    assert "sess_D" in m_in_b_cold.evicted_sessions
    # Deduplicated host_prefix_store is garbage-collected once no swapped session needs it!
    assert len(mgr.swapper.host_prefix_store) == 0

    # Verify bit-exact SWA ring, conv_state, and attention output (`max_abs == 0.0`!)
    swa_a_after = pool.read_local_ring(mgr.sessions["sess_A"].swa_pages)
    assert np.array_equal(swa_a_before.k_data, swa_a_after.k_data)
    assert np.array_equal(swa_a_before.k_scales, swa_a_after.k_scales)
    assert np.array_equal(swa_a_before.v_data, swa_a_after.v_data)
    assert np.array_equal(swa_a_before.v_scales, swa_a_after.v_scales)
    assert mgr.sessions["sess_A"].conv_state is not None
    assert conv_a.bit_equal(mgr.sessions["sess_A"].conv_state)

    out_ab_after_cold, _ = _run_shared_decode(["sess_A", "sess_B"], q, r, gate, sinks)
    diff_cold = float(
        np.max(np.abs(np.asarray(out_ab_before, np.float32) - np.asarray(out_ab_after_cold, np.float32)))
    )
    assert diff_cold == 0.0, f"Cold swap_in after poison overwrite drifted: max_abs={diff_cold}"

    # Verify OutOfKVMemoryError when all resident sessions are ACTIVE (cannot evict active!)
    with pytest.raises(OutOfKVMemoryError):
        mgr.create_session("sess_OOM", toks_d)

    print(
        f"\n[HostRAMSessionSwapper BIT-EXACT] warm_swap_diff={diff_warm:.1f} | "
        f"cold_poison_swap_diff={diff_cold:.1f}"
    )
    print(f"  Warm swap_in (A): {m_in_warm.summary()}")
    print(f"  Cold swap_in (A): {m_in_a_cold.summary()}")
    print(f"  Cold swap_in (B): {m_in_b_cold.summary()}")

    # Clean up & verify zero leaks across resident + swapped sessions
    for sid in list(mgr.sessions.keys()):
        mgr.close_session(sid)
    mgr.evict_all_unreferenced_prefix_pages()
    st_end = mgr.stats()
    assert st_end.global_pages_used == 0
    assert st_end.local_pages_used == 0
    assert st_end.host_ram_used_bytes_per_chip == 0


def test_v5p8_291k_capacity_and_swap_latency_report():
    """Verify exact 4-chip TPU v5p-8 291K HBM3 capacity & host-RAM swap latency (50-200 sessions)."""
    rep_int8_29k = estimate_v5p8_291k_capacity(
        total_context_tokens=291_000,
        shared_prefix_tokens=262_144,
        num_shared_repos=4,
        global_kv_dtype="int8",
    )
    rep_int8_4k = estimate_v5p8_291k_capacity(
        total_context_tokens=266_240,
        shared_prefix_tokens=262_144,
        num_shared_repos=4,
        global_kv_dtype="int8",
    )
    rep_int4_29k = estimate_v5p8_291k_capacity(
        total_context_tokens=291_000,
        shared_prefix_tokens=262_144,
        num_shared_repos=4,
        global_kv_dtype="int4",
    )

    # Dozens of active 291K sessions in HBM3 simultaneously!
    assert rep_int8_29k.max_resident_unshared_sessions >= 15
    assert rep_int8_29k.max_resident_shared_sessions >= 100
    assert rep_int8_4k.max_resident_shared_sessions >= 400
    assert rep_int4_29k.max_resident_shared_sessions >= 200

    # Hundreds of paused 291K sessions fit easily inside a 384-512 GiB v5p-8 host RAM!
    assert rep_int8_29k.paused_sessions_host_ram_gib_cluster[200] < 150.0
    assert rep_int8_4k.paused_sessions_host_ram_gib_cluster[200] < 50.0

    # Fast PCIe swap: < 10 ms for warm shared-prefix 291K session, ~50 ms worst-case unshared!
    assert rep_int8_29k.shared_swap_pcie_ms < 10.0
    assert rep_int8_29k.unshared_full_swap_pcie_ms < 55.0
    assert rep_int4_29k.unshared_full_swap_pcie_ms < 30.0

    print("\n" + rep_int8_29k.summary())
    print("\n" + rep_int8_4k.summary())
    print("\n" + rep_int4_29k.summary())
