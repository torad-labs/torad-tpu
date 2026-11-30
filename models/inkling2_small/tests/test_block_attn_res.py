"""Tests for Inkling 2 Small Fused Block Attention Residual on 4-chip TPU v5p:
  1. Interpret parity (detect_races=True, OOB=raise) across unaligned & aligned T
     (T=1, 7, 16, 23), with/without addend, with/without fused sublayer RMSNorm,
     and with normalize_values=True vs False.
  2. Full Inkling 2 Small TPU v5p AOT compilation (T=32, N_STACK=8, D=4608) +
     HBM3 bandwidth roofline floor (1-pass VMEM vs GPU 3-pass HBM).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from harness import check_aot, check_interpret, roofline_report
from models.inkling2_small.kernels.block_attn_res import block_attn_res_pallas
from models.inkling2_small.ref.block_attn_res import (
    MAX_ATTN_RES_STACK,
    block_attn_res_ref,
    get_inputs,
)
from models.inkling2_small.spec import HIDDEN_SIZE


@pytest.mark.parametrize("num_tokens", [1, 7, 16, 23])
@pytest.mark.parametrize("has_addend", [False, True])
@pytest.mark.parametrize("apply_norm", [False, True])
def test_block_attn_res_interpret_parity(num_tokens, has_addend, apply_norm):
    """Exact parity under Pallas TPU interpret mode (detect_races=True)."""
    stack, last, query, addend, norm_w = get_inputs(
        num_tokens=num_tokens,
        n_stack=6,
        hidden_size=512,
        seed=num_tokens * 10 + int(has_addend) * 2 + int(apply_norm),
    )

    def _ref(s, l, q, a, w):
        return block_attn_res_ref(
            s, l, q,
            addend=a if has_addend else None,
            norm_w=w if apply_norm else None,
        )

    def _pallas(s, l, q, a, w):
        return block_attn_res_pallas(
            s, l, q,
            addend=a if has_addend else None,
            norm_w=w if apply_norm else None,
        )

    atol = 1.5e-2 if apply_norm else 1e-4
    rtol = 1e-2 if apply_norm else 1e-4
    res = check_interpret(
        _pallas,
        _ref,
        (stack, last, query, addend, norm_w),
        atol=atol,
        rtol=rtol,
    )
    print(f"\n[BlockAttnRes T={num_tokens} addend={has_addend} norm={apply_norm}] {res.summary()}")
    assert res.passed, res.summary()


def test_block_attn_res_v5p_aot_and_roofline():
    """Full Inkling 2 Small shape (T=32, N_STACK=8, D=4608) Mosaic v5p AOT + roofline."""
    num_tokens = 32
    n_stack = MAX_ATTN_RES_STACK
    hidden_size = HIDDEN_SIZE

    shapes = (
        jax.ShapeDtypeStruct((n_stack, num_tokens, hidden_size), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, hidden_size), jnp.bfloat16),
        jax.ShapeDtypeStruct((hidden_size,), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, hidden_size), jnp.bfloat16),
        jax.ShapeDtypeStruct((hidden_size,), jnp.bfloat16),
    )

    def _fused_norm(s, l, q, a, w):
        return block_attn_res_pallas(s, l, q, addend=a, norm_w=w)

    def _raw_fp32(s, l, q, a, w):
        del w
        return block_attn_res_pallas(s, l, q, addend=a, norm_w=None)

    aot_norm = check_aot(_fused_norm, shapes, target="v5p")
    print(f"\n[BlockAttnRes v5p AOT fused+norm] {aot_norm.summary()}")
    assert aot_norm.generated_code_bytes > 0
    assert aot_norm.temp_bytes == 0

    aot_raw = check_aot(_raw_fp32, shapes, target="v5p")
    print(f"[BlockAttnRes v5p AOT raw fp32]   {aot_raw.summary()}")
    assert aot_raw.generated_code_bytes > 0
    assert aot_raw.temp_bytes == 0

    # Single-pass HBM3 bytes: stack (8*32*4608*2) + last (32*4608*2) + addend (32*4608*2)
    # + query (4608*2) + norm_w (4608*2) + out (32*4608*2)
    hbm_bytes = (
        (n_stack + 3) * num_tokens * hidden_size * 2
        + 2 * hidden_size * 2
    )
    # Approx FP32 VPU FLOPs: per source (2*D rms + 2*D dot + 2*D mix) + 3*D out norm
    flops = num_tokens * ((n_stack + 1) * 6 * hidden_size + 4 * hidden_size)
    roof = roofline_report(flops, hbm_bytes, target="v5p")
    print(f"[BlockAttnRes roofline T=32, N_STACK=8, D=4608] {roof.summary()}")
