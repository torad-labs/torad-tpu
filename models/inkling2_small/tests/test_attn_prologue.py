"""Tests for Inkling 2 Small Fused Decode Attention Prologue on 4-chip TPU v5p:
  1. Interpret parity (detect_races=True, OOB=raise) on sliding-window (`has_tau=False`)
     and global (`has_tau=True`, active log-scaling at pos > 8192), dynamic & static sconv,
     unaligned & aligned batch sizes (B=1, 7, 16), including pos=0,1,2 edge taps.
  2. Multi-step rolling decode conv-state test (verifies 5 consecutive decode steps match
     the exact reference state progression).
  3. Full Inkling 2 Small TP=4 TPU v5p AOT compile (B=32, 12Q/2KV, D=128, d_rel=16, W=4)
     + HBM3 bandwidth roofline floor.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
import pytest

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.attn_prologue import attn_prologue_decode_pallas
from models.inkling2_small.ref.attn_prologue import (
    attn_prologue_decode_ref,
    get_inputs,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    SCONV_KERNEL_SIZE,
)


@pytest.mark.parametrize("batch_size", [1, 7, 16])
@pytest.mark.parametrize("has_tau", [False, True])
@pytest.mark.parametrize("dynamic", [True, False])
def test_attn_prologue_interpret_parity(batch_size, has_tau, dynamic):
    """Exact parity under Pallas TPU interpret mode (detect_races=True)."""
    inputs = get_inputs(
        batch_size=batch_size,
        h_q=Q_HEADS_PER_CHIP,
        h_kv=KV_HEADS_PER_CHIP,
        head_dim=HEAD_DIM,
        d_rel=D_REL,
        w=SCONV_KERNEL_SIZE,
        seed=batch_size * 17 + int(has_tau) * 3 + int(dynamic),
    )

    def _run_ref(*args):
        q, r, k, v, sk, sv, wk, wv, dk, dv, qs, rs, pos = args
        return attn_prologue_decode_ref(
            q, r, k, v, sk, sv, wk, wv,
            dk if dynamic else None,
            dv if dynamic else None,
            qs, rs, pos,
            has_tau=has_tau,
        )

    def _run_pallas(*args):
        q, r, k, v, sk, sv, wk, wv, dk, dv, qs, rs, pos = args
        return attn_prologue_decode_pallas(
            q, r, k, v, sk, sv, wk, wv,
            dk if dynamic else None,
            dv if dynamic else None,
            qs, rs, pos,
            has_tau=has_tau,
        )

    res = check_interpret(_run_pallas, _run_ref, inputs, atol=2e-2, rtol=1e-2)
    print(
        f"\n[AttnPrologue B={batch_size} tau={has_tau} dyn={dynamic}] {res.summary()}"
    )
    assert res.passed, res.summary()


def test_attn_prologue_multistep_conv_state_progression():
    """Verify rolling 3-tap conv_state across 5 consecutive decode steps from pos=0."""
    b_sz = 4
    inputs = get_inputs(batch_size=b_sz, seed=99)
    q, r, k, v, sk0, sv0, wk, wv, dk, dv, qs, rs, _ = inputs
    # Start with garbage in conv_state to confirm pos<lag masking zeroes stale entries
    sk_ref = sk0
    sv_ref = sv0
    sk_pal = sk0
    sv_pal = sv0

    for step in range(5):
        pos = jnp.full((b_sz,), step, dtype=jnp.int32)
        k_step = (k.astype(jnp.float32) + jnp.float32(0.1 * step)).astype(jnp.bfloat16)
        v_step = (v.astype(jnp.float32) - jnp.float32(0.1 * step)).astype(jnp.bfloat16)

        def _ref(qs_, rs_, ks_, vs_, skr_, svr_):
            return attn_prologue_decode_ref(
                qs_, rs_, ks_, vs_, skr_, svr_, wk, wv, dk, dv, q_scale=qs, r_scale=rs,
                positions=pos, has_tau=True,
            )

        def _pal(qs_, rs_, ks_, vs_, skp_, svp_):
            return attn_prologue_decode_pallas(
                qs_, rs_, ks_, vs_, skp_, svp_, wk, wv, dk, dv, q_scale=qs, r_scale=rs,
                positions=pos, has_tau=True,
            )

        res = check_interpret(_pal, _ref, (q, r, k_step, v_step, sk_ref, sv_ref), atol=2e-2, rtol=1e-2)
        assert res.passed, f"Step {step} failed: {res.summary()}"
        _, _, _, _, sk_ref, sv_ref = _ref(q, r, k_step, v_step, sk_ref, sv_ref)
        with pltpu.force_tpu_interpret_mode():
            _, _, _, _, sk_pal, sv_pal = _pal(q, r, k_step, v_step, sk_pal, sv_pal)
        pltpu.reset_tpu_interpret_mode_state()

    assert jnp.array_equal(sk_ref, sk_pal)
    assert jnp.array_equal(sv_ref, sv_pal)


def test_attn_prologue_v5p_aot_and_roofline():
    """Full Inkling 2 Small TP=4 shape (B=32, 12Q/2KV, D=128, d_rel=16, W=4) v5p AOT + roofline."""
    b_sz = 32
    h_q = Q_HEADS_PER_CHIP
    h_kv = KV_HEADS_PER_CHIP
    d = HEAD_DIM
    d_rel = D_REL
    w = SCONV_KERNEL_SIZE

    shapes = (
        jax.ShapeDtypeStruct((b_sz, h_q, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, h_q, d_rel), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, h_kv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, h_kv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((w - 1, b_sz, h_kv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((w - 1, b_sz, h_kv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((w, h_kv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((w, h_kv, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, h_kv, w), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz, h_kv, w), jnp.bfloat16),
        jax.ShapeDtypeStruct((h_q, d), jnp.bfloat16),
        jax.ShapeDtypeStruct((h_q, d_rel), jnp.bfloat16),
        jax.ShapeDtypeStruct((b_sz,), jnp.int32),
    )

    def _local(*args):
        return attn_prologue_decode_pallas(*args, has_tau=False)

    def _global(*args):
        return attn_prologue_decode_pallas(*args, has_tau=True)

    aot_local = check_aot(_local, shapes, target="v5p")
    print(f"\n[AttnPrologue v5p AOT local (has_tau=False)] {aot_local.summary()}")
    assert aot_local.generated_code_bytes > 0

    aot_global = check_aot(_global, shapes, target="v5p")
    print(f"[AttnPrologue v5p AOT global (has_tau=True)] {aot_global.summary()}")
    assert aot_global.generated_code_bytes > 0

    # HBM3 bytes (read + write):
    # q_raw/out (2*B*12*128*2), r_raw/out (2*B*12*16*2), k/v raw/out (4*B*2*128*2),
    # conv_state_k/v read+write (4*3*B*2*128*2), weights + scales + dk/dv + pos
    hbm_bytes = (
        2 * b_sz * h_q * (d + d_rel) * 2
        + 4 * b_sz * h_kv * d * 2
        + 4 * (w - 1) * b_sz * h_kv * d * 2
        + 2 * w * h_kv * d * 2
        + 2 * b_sz * h_kv * w * 2
        + h_q * (d + d_rel) * 2
        + b_sz * 4
    )
    flops = b_sz * (
        h_q * (4 * d + 4 * d_rel)
        + h_kv * d * (2 * (3 * w + 5))
    )
    roof = roofline_report(flops, hbm_bytes, target="v5p")
    print(f"[AttnPrologue roofline B=32, 12Q/2KV] {roof.summary()}")
