"""Smoke tests verifying local Pallas TPU interpret mode, Mosaic AOT, and roofline helpers."""

import jax
import jax.numpy as jnp
import pytest
from jax.experimental import pallas as pl

from benchmarks.harness import check_aot, check_interpret, roofline_report, verify_kernel


def _add_kernel_body(x_ref, y_ref, o_ref):
    o_ref[...] = x_ref[...] + y_ref[...]


def _pallas_add(x: jax.Array, y: jax.Array) -> jax.Array:
    block = (8, 128)
    grid = (x.shape[0] // block[0], x.shape[1] // block[1])
    return pl.pallas_call(
        _add_kernel_body,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec(block, lambda i, j: (i, j)),
            pl.BlockSpec(block, lambda i, j: (i, j)),
        ],
        out_specs=pl.BlockSpec(block, lambda i, j: (i, j)),
    )(x, y)


def _ref_add(x: jax.Array, y: jax.Array) -> jax.Array:
    return x + y


def test_interpret_parity():
    x = jnp.arange(16 * 256, dtype=jnp.bfloat16).reshape(16, 256) * 1e-3
    y = jnp.ones((16, 256), dtype=jnp.bfloat16)
    res = check_interpret(_pallas_add, _ref_add, (x, y))
    assert res.passed, res.summary()
    assert res.max_abs_err == 0.0


@pytest.mark.parametrize("target", ["v5e", "v5p", "v6e", "v7x"])
def test_aot_compile_targets(target: str):
    spec = jax.ShapeDtypeStruct((16, 256), jnp.bfloat16)
    res = check_aot(_pallas_add, (spec, spec), target=target)
    assert res.generated_code_bytes > 0


def test_verify_kernel_end_to_end_with_tpu_aot():
    x = jnp.ones((16, 256), dtype=jnp.bfloat16)
    y = jnp.full((16, 256), 2.0, dtype=jnp.bfloat16)
    res = verify_kernel(_pallas_add, _ref_add, (x, y), target="v6e")
    assert res.interpret.passed
    assert res.aot.generated_code_bytes > 0
    assert res.roofline.bottleneck == "memory"


def test_roofline_ridge_classification():
    mem_bound = roofline_report(flops=1_000_000, bytes_accessed=1_000_000, target="v6e")
    assert mem_bound.bottleneck == "memory"
    compute_bound = roofline_report(flops=1_000_000_000, bytes_accessed=1_000_000, target="v6e")
    assert compute_bound.bottleneck == "compute"
