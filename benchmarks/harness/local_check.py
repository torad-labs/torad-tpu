"""$0 local verification for Pallas TPU kernels: interpret parity + Mosaic AOT compile."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import jax
import numpy as np
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from benchmarks.harness.roofline import RooflineResult, estimate_ref_roofline, get_spec


@dataclass(frozen=True)
class InterpretResult:
    passed: bool
    max_abs_err: float
    max_rel_err: float
    num_outputs: int

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[interpret] {status} | outputs={self.num_outputs} | "
            f"max_abs={self.max_abs_err:.3e}, max_rel={self.max_rel_err:.3e}"
        )


@dataclass(frozen=True)
class AOTResult:
    target: str
    device_kind: str
    generated_code_bytes: int
    argument_bytes: int
    output_bytes: int
    temp_bytes: int
    cost_analysis: Any

    def summary(self) -> str:
        return (
            f"[aot:{self.target}] PASS ({self.device_kind}) | "
            f"code={self.generated_code_bytes} B, temp={self.temp_bytes} B, "
            f"args={self.argument_bytes} B, out={self.output_bytes} B"
        )


@dataclass(frozen=True)
class VerifyResult:
    interpret: InterpretResult
    aot: AOTResult
    roofline: RooflineResult

    def summary(self) -> str:
        return "\n".join(
            [
                self.interpret.summary(),
                self.aot.summary(),
                self.roofline.summary(),
            ]
        )


def _to_shape_dtype(x: Any) -> Any:
    if isinstance(x, jax.ShapeDtypeStruct):
        return x
    if hasattr(x, "shape") and hasattr(x, "dtype"):
        return jax.ShapeDtypeStruct(x.shape, x.dtype)
    return x


def check_interpret(
    kernel_fn: Callable[..., Any],
    ref_fn: Callable[..., Any],
    inputs: Sequence[Any],
    *,
    rtol: float = 1e-2,
    atol: float = 1e-2,
    detect_races: bool = True,
    out_of_bounds_reads: str = "raise",
) -> InterpretResult:
    """Run kernel_fn in Pallas TPU interpret mode on CPU and compare against ref_fn."""
    ref_out = ref_fn(*inputs)
    params = pltpu.InterpretParams(
        detect_races=detect_races,
        out_of_bounds_reads=out_of_bounds_reads,
    )
    try:
        with pltpu.force_tpu_interpret_mode(params):
            got_out = kernel_fn(*inputs)
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    ref_leaves = jax.tree_util.tree_leaves(ref_out)
    got_leaves = jax.tree_util.tree_leaves(got_out)
    if len(ref_leaves) != len(got_leaves):
        raise AssertionError(
            f"Output leaf count mismatch: kernel returned {len(got_leaves)}, ref returned {len(ref_leaves)}"
        )

    max_abs = 0.0
    max_rel = 0.0
    all_ok = True
    for g, r in zip(got_leaves, ref_leaves):
        g_np = np.asarray(g, dtype=np.float32)
        r_np = np.asarray(r, dtype=np.float32)
        if g_np.shape != r_np.shape:
            raise AssertionError(f"Output shape mismatch: kernel {g_np.shape} vs ref {r_np.shape}")
        diff = np.abs(g_np - r_np)
        max_abs = max(max_abs, float(diff.max()) if diff.size else 0.0)
        rel = diff / np.maximum(np.abs(r_np), 1e-8)
        max_rel = max(max_rel, float(rel.max()) if rel.size else 0.0)
        if not np.allclose(g_np, r_np, rtol=rtol, atol=atol):
            all_ok = False

    return InterpretResult(
        passed=all_ok,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        num_outputs=len(got_leaves),
    )


def check_aot(
    kernel_fn: Callable[..., Any],
    inputs: Sequence[Any],
    *,
    target: str = "v6e",
    host_arg_indices: Sequence[int] = (),
) -> AOTResult:
    """AOT-compile kernel_fn through Mosaic/XLA for a virtual single-core TPU target.

    Args:
        host_arg_indices: positional input indices placed in `pinned_host` memory
            (for Pallas kernels reading `pltpu.HOST` buffers via `async_copy`).
    """
    spec = get_spec(target)
    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name=spec.topology_name,
        chips_per_host_bounds=spec.chips_per_host_bounds,
        num_slices=1,
    )
    # Single-device mesh (v7x has 2 TensorCores per chip; take [:1] for single-core kernels).
    mesh = Mesh(np.asarray(topo.devices[:1]), ("d",))
    abstract_inputs = tuple(jax.tree_util.tree_map(_to_shape_dtype, inputs))

    hbm_sharding = NamedSharding(mesh, P())
    host_sharding = NamedSharding(mesh, P(), memory_kind="pinned_host")
    host_set = set(host_arg_indices)
    in_shardings = tuple(
        jax.tree_util.tree_map(lambda _: host_sharding if i in host_set else hbm_sharding, arg)
        for i, arg in enumerate(abstract_inputs)
    )

    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        lowered = (
            jax.jit(kernel_fn, in_shardings=in_shardings, out_shardings=hbm_sharding)
            .trace(*abstract_inputs)
            .lower(lowering_platforms=("tpu",))
        )
        compiled = lowered.compile()

    mem = compiled.memory_analysis()
    return AOTResult(
        target=spec.name,
        device_kind=topo.devices[0].device_kind,
        generated_code_bytes=int(mem.generated_code_size_in_bytes),
        argument_bytes=int(mem.argument_size_in_bytes),
        output_bytes=int(mem.output_size_in_bytes),
        temp_bytes=int(mem.temp_size_in_bytes),
        cost_analysis=compiled.cost_analysis(),
    )


def verify_kernel(
    kernel_fn: Callable[..., Any],
    ref_fn: Callable[..., Any],
    inputs: Sequence[Any],
    *,
    target: str = "v6e",
    rtol: float = 1e-2,
    atol: float = 1e-2,
    fp8: bool = False,
    host_arg_indices: Sequence[int] = (),
) -> VerifyResult:
    """Run all three $0 local gates: interpret parity, Mosaic AOT compile, and roofline floor."""
    interp = check_interpret(kernel_fn, ref_fn, inputs, rtol=rtol, atol=atol)
    if not interp.passed:
        raise AssertionError(f"Interpret parity failed: {interp.summary()}")
    aot = check_aot(kernel_fn, inputs, target=target, host_arg_indices=host_arg_indices)
    roof = estimate_ref_roofline(ref_fn, *inputs, target=target, fp8=fp8)
    return VerifyResult(interpret=interp, aot=aot, roofline=roof)
