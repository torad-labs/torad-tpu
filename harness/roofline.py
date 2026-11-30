"""TPU hardware specs and theoretical roofline floor calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
from jax.experimental import pallas as pl


@dataclass(frozen=True)
class TPUSpec:
    name: str
    topology_name: str
    chips_per_host_bounds: tuple[int, int, int]
    peak_bf16_tflops: float
    hbm_bw_gb_s: float
    mxu_size: int
    peak_fp8_tflops: float | None = None

    @property
    def ridge_flops_per_byte(self) -> float:
        """BF16 arithmetic intensity ridge (FLOPs/byte)."""
        return (self.peak_bf16_tflops * 1e12) / (self.hbm_bw_gb_s * 1e9)


# Per-chip specs matching MaxKernel's TPU reference tables
# (note: v7x is dual-TensorCore per chip; per-chip totals shown).
TPU_SPECS: dict[str, TPUSpec] = {
    "v5e": TPUSpec(
        name="v5e",
        topology_name="v5e:1x1",
        chips_per_host_bounds=(1, 1, 1),
        peak_bf16_tflops=197.0,
        hbm_bw_gb_s=819.0,
        mxu_size=128,
    ),
    "v5p": TPUSpec(
        name="v5p",
        topology_name="v5p:1x1x1",
        chips_per_host_bounds=(1, 1, 1),
        peak_bf16_tflops=459.0,
        hbm_bw_gb_s=2765.0,
        mxu_size=128,
    ),
    "v6e": TPUSpec(
        name="v6e",
        topology_name="v6e:1x1",
        chips_per_host_bounds=(1, 1, 1),
        peak_bf16_tflops=918.0,
        hbm_bw_gb_s=1638.0,
        mxu_size=256,
    ),
    "v7x": TPUSpec(
        name="v7x",
        topology_name="tpu7x:1x1x1",
        chips_per_host_bounds=(1, 1, 1),
        peak_bf16_tflops=2307.0,
        peak_fp8_tflops=4614.0,
        hbm_bw_gb_s=7380.0,
        mxu_size=256,
    ),
}


@dataclass(frozen=True)
class RooflineResult:
    target: str
    flops: int
    bytes_accessed: int
    arithmetic_intensity: float
    ridge_point: float
    bottleneck: str
    compute_floor_us: float
    memory_floor_us: float
    floor_us: float

    def summary(self) -> str:
        return (
            f"[{self.target}] {self.bottleneck}-bound | "
            f"AI={self.arithmetic_intensity:.1f} vs ridge={self.ridge_point:.0f} FLOPs/B | "
            f"floor={self.floor_us:.2f} us "
            f"(mem={self.memory_floor_us:.2f} us, compute={self.compute_floor_us:.2f} us)"
        )


def get_spec(target: str) -> TPUSpec:
    key = target.lower()
    if key not in TPU_SPECS:
        raise ValueError(f"Unknown TPU target {target!r}; choose from {sorted(TPU_SPECS)}")
    return TPU_SPECS[key]


def roofline_report(
    flops: int,
    bytes_accessed: int,
    *,
    target: str = "v6e",
    fp8: bool = False,
) -> RooflineResult:
    """Compute theoretical compute/memory latency floor for an op."""
    spec = get_spec(target)
    peak_tflops = (
        spec.peak_fp8_tflops if (fp8 and spec.peak_fp8_tflops is not None) else spec.peak_bf16_tflops
    )
    ridge = (peak_tflops * 1e12) / (spec.hbm_bw_gb_s * 1e9)
    ai = (flops / bytes_accessed) if bytes_accessed > 0 else float("inf")
    compute_us = (flops / (peak_tflops * 1e12)) * 1e6 if flops > 0 else 0.0
    memory_us = (bytes_accessed / (spec.hbm_bw_gb_s * 1e9)) * 1e6 if bytes_accessed > 0 else 0.0
    bottleneck = "compute" if compute_us >= memory_us else "memory"
    return RooflineResult(
        target=spec.name,
        flops=flops,
        bytes_accessed=bytes_accessed,
        arithmetic_intensity=ai,
        ridge_point=ridge,
        bottleneck=bottleneck,
        compute_floor_us=compute_us,
        memory_floor_us=memory_us,
        floor_us=max(compute_us, memory_us),
    )


def estimate_ref_roofline(
    ref_fn: Callable[..., Any],
    *input_specs: Any,
    target: str = "v6e",
    fp8: bool = False,
) -> RooflineResult:
    """Estimate FLOPs and HBM bytes directly from a pure-JAX reference function."""
    abstract_inputs = tuple(
        x if isinstance(x, jax.ShapeDtypeStruct) else jax.ShapeDtypeStruct(x.shape, x.dtype)
        for x in input_specs
    )
    cost = pl.estimate_cost(ref_fn, *abstract_inputs)
    return roofline_report(
        flops=int(cost.flops),
        bytes_accessed=int(cost.bytes_accessed),
        target=target,
        fp8=fp8,
    )
