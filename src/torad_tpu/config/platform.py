# cython: annotation_typing=False
"""Configure v5p collective flags before JAX initializes a backend."""

from __future__ import annotations

import os
from typing import MutableMapping

LIBTPU_INIT_ARGS_ENV_VAR: str = "LIBTPU_INIT_ARGS"
XLA_PRESET_ENV_VAR: str = "TORAD_TPU_XLA_PRESET"
DISABLE_DEFAULT_XLA_FLAGS_ENV_VAR: str = "TORAD_TPU_DISABLE_DEFAULT_XLA_FLAGS"
DEFAULT_V5P_XLA_PRESET: str = "lhs_async_v5p"

V5P_LHS_ASYNC_COLLECTIVE_FLAGS: str = (
    "--xla_tpu_enable_latency_hiding_scheduler=true "
    "--xla_tpu_enable_async_collective_fusion=true "
    "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true "
    "--xla_tpu_enable_async_collective_fusion_multiple_steps=true"
)

# Real 4-chip v5p-8 sweep winner (`megacore_ag_dp_full`):
#   - Drops `--xla_tpu_scoped_vmem_limit_kib=61440` so XLA MSA keeps full 64 MiB VMEM unstarved
#     (-1.24 ms/6L = ~10 ms across 48L on B=24).
#   - Keeps `--xla_tpu_megacore_fusion_allow_ags=true --xla_tpu_enable_data_parallel_all_reduce_opt=true`
#     (-0.60 ms on B=1 DSpark: 14.09 -> 13.49 ms; matches B=24 at 68.2 ms / 1,760 tok/s agg @ E[k]=5).
V5P_PRODUCTION_LIBTPU_FLAGS: str = (
    f"{V5P_LHS_ASYNC_COLLECTIVE_FLAGS} "
    "--xla_enable_async_all_reduce=true "
    "--xla_tpu_megacore_fusion_allow_ags=true "
    "--xla_tpu_enable_data_parallel_all_reduce_opt=true"
)

V5P_LIBTPU_PRESETS: dict[str, str] = {
    "lhs_async_v5p": V5P_PRODUCTION_LIBTPU_FLAGS,
    "megacore_vmem60m": (
        f"{V5P_LHS_ASYNC_COLLECTIVE_FLAGS} "
        "--xla_enable_async_all_reduce=true "
        "--xla_tpu_megacore_fusion_allow_ags=true "
        "--xla_tpu_enable_data_parallel_all_reduce_opt=true "
        "--xla_tpu_scoped_vmem_limit_kib=61440"
    ),
    "lhs_async_collectives": V5P_LHS_ASYNC_COLLECTIVE_FLAGS,
    "megacore_aggressive": (
        f"{V5P_LHS_ASYNC_COLLECTIVE_FLAGS} "
        "--xla_tpu_megacore_fusion_allow_ags=true "
        "--xla_tpu_enable_data_parallel_all_reduce_opt=true"
    ),
    "vmem_48m": f"{V5P_LHS_ASYNC_COLLECTIVE_FLAGS} --xla_tpu_scoped_vmem_limit_kib=49152",
    "vmem_60m": f"{V5P_LHS_ASYNC_COLLECTIVE_FLAGS} --xla_tpu_scoped_vmem_limit_kib=61440",
    "megacore_vmem48m": (
        f"{V5P_LHS_ASYNC_COLLECTIVE_FLAGS} "
        "--xla_tpu_megacore_fusion_allow_ags=true "
        "--xla_tpu_enable_data_parallel_all_reduce_opt=true "
        "--xla_tpu_scoped_vmem_limit_kib=49152"
    ),
    "baseline": "",
}


def _is_truthy_env_value(val: str | None) -> bool:
    if val is None:
        return False
    s = val.strip().lower()
    return bool(s) and s not in ("0", "false", "no", "off")


def ensure_v5p_libtpu_flags(
    environ: MutableMapping[str, str] | None = None,
    preset: str | None = None,
    *,
    overwrite: bool = False,
) -> str:
    """Configure `LIBTPU_INIT_ARGS` for 4-chip TPU `v5p-8` serving prior to `jax` backend init.

    - Respects any existing non-empty `LIBTPU_INIT_ARGS` unless `overwrite=True`.
    - Honors `TORAD_TPU_DISABLE_DEFAULT_XLA_FLAGS` (`1`/`true`/`yes`/`on`) when neither `preset`
      nor `TORAD_TPU_XLA_PRESET` is explicitly set (matching the native C launcher).
    - Resolves preset from `preset`, else `environ["TORAD_TPU_XLA_PRESET"]`, else
      `"lhs_async_v5p"` (`V5P_PRODUCTION_LIBTPU_FLAGS`).
    - Pure Python stdlib: safe to import and call at the top of CLI entrypoints before `jax`.

    Returns:
        The effective `LIBTPU_INIT_ARGS` string in `environ` (empty string `""` for `"baseline"`).
    """
    env = os.environ if environ is None else environ
    existing = env.get(LIBTPU_INIT_ARGS_ENV_VAR, "")
    # JAX 0.12+ auto-injects `--xla_tpu_use_enhanced_launch_barrier=true` at import time;
    # do not mistake that single auto-injected flag for an explicit operator override.
    _jax_auto_only = existing.strip() == "--xla_tpu_use_enhanced_launch_barrier=true"
    if not overwrite and existing.strip() and not _jax_auto_only:
        return existing

    env_preset = env.get(XLA_PRESET_ENV_VAR, "").strip()
    if preset is not None:
        resolved_preset = preset.strip()
    elif env_preset:
        resolved_preset = env_preset
    elif _is_truthy_env_value(env.get(DISABLE_DEFAULT_XLA_FLAGS_ENV_VAR)):
        resolved_preset = "baseline"
    else:
        resolved_preset = DEFAULT_V5P_XLA_PRESET
    if resolved_preset not in V5P_LIBTPU_PRESETS:
        valid = ", ".join(sorted(V5P_LIBTPU_PRESETS))
        raise ValueError(
            f"Unknown TPU XLA preset {resolved_preset!r} (from preset arg or {XLA_PRESET_ENV_VAR}); "
            f"expected one of: {valid}"
        )

    flags = V5P_LIBTPU_PRESETS[resolved_preset]
    if flags:
        env[LIBTPU_INIT_ARGS_ENV_VAR] = flags
    elif overwrite:
        env.pop(LIBTPU_INIT_ARGS_ENV_VAR, None)
    return flags
