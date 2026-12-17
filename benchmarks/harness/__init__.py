"""Local $0 TPU kernel verification harness (interpret mode, Mosaic AOT, roofline)."""

from benchmarks.harness.local_check import (
    AOTResult,
    InterpretResult,
    VerifyResult,
    check_aot,
    check_interpret,
    verify_kernel,
)
from benchmarks.harness.roofline import (
    TPU_SPECS,
    RooflineResult,
    TPUSpec,
    estimate_ref_roofline,
    roofline_report,
)

__all__ = [
    "AOTResult",
    "InterpretResult",
    "RooflineResult",
    "TPU_SPECS",
    "TPUSpec",
    "VerifyResult",
    "check_aot",
    "check_interpret",
    "estimate_ref_roofline",
    "roofline_report",
    "verify_kernel",
]
