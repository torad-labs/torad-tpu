"""Pallas TPU v5p kernels: Per-Token Symmetric INT8 ICI All-Reduce Wire (`GGML_CUDA_AR_WIRE_Q8` port).

On 4-chip Cloud TPU `v5p-8` (TP=4 / EP=4), Inkling 2 Small executes **96 layer collectives per step**
(`2` per layer x `48` layers: row-parallel O-projection + EP=4 MoE down combine). Under DSpark
depth-7 (`verify-8`) at `B = 16..32` (`T = 128..256` tokens x `D = 4608`), raw BF16 all-reduce
transfers `113.25..226.49 MB/step` of activations across ICI.

This module ports `torad-llama.cpp`'s `GGML_CUDA_AR_WIRE_Q8` natively to TPU `v5p`:
  1. `int8_wire_quantize_pallas(x_bf16)`:
       Single-pass Pallas TPU `v5p` kernel (`temp = 0 B` whenever `T % 16 == 0` and `D % 128 == 0`)
       quantizing `(T, D)` `bfloat16` -> `(T, D)` `int8` + `(T,)` `float32` per-token symmetric
       scales (`max(abs(row)) / 127.0`, safe on all-zero and subnormal rows with zero NaN/Inf).
  2. ICI exchange:
       `all_gather` the `int8` payload `(T, D)` + `float32` scales `(T,)` across the 4 chips
       (`4612 B/tok` vs `9216 B/tok` BF16 = **1.9983x smaller per-chip ICI payload**, single
       collective round, zero inter-chip integer overflow!).
  3. `int8_wire_dequant_sum_pallas(gathered_i8, gathered_scales)`:
       Single-pass Pallas TPU `v5p` kernel (`temp = 0 B` whenever `T % 16 == 0` and `D % 128 == 0`)
       loading `(num_chips, bm, bd)` `int8` tiles + `(num_chips, T)` `float32` SMEM scales,
       casting bit-exact `int8 -> bfloat16 -> float32`, scaling each chip's rows in FP32, summing
       across all chips in FP32, and writing final `(T, D)` `bfloat16` in ONE VMEM pass.
  4. `int8_all_reduce_wire(x_bf16, *, all_gather_fn=None, num_chips=4, axis_name=None)`:
       Drop-in replacement for `collective_psum_fn` that works both on single-device `$0` local
       runs and inside 4-chip `jax.shard_map` over virtual or physical TPU `v5p:2x2x1`.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from models.inkling2_small.spec import HIDDEN_SIZE, NUM_LAYERS, V5P_NUM_CHIPS

INT8_WIRE_MAX = 127.0
_QUANT_MAX_SINGLE_BLOCK_T = 256
_DEQUANT_MAX_SINGLE_BLOCK_T = 256


# ---------------------------------------------------------------------------
# Pure-JAX References (exact mathematical definitions for $0 interpret parity)
# ---------------------------------------------------------------------------
def int8_wire_quantize_ref(x_bf16: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX reference for per-token symmetric INT8 quantization `(T, D) -> (q_i8, scales)`."""
    if x_bf16.ndim != 2:
        raise ValueError(f"Expected 2D (T, D) input, got shape {x_bf16.shape}")
    xf = x_bf16.astype(jnp.bfloat16).astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
    raw_scale = amax / jnp.float32(INT8_WIRE_MAX)
    safe = raw_scale > jnp.float32(0.0)
    inv_scale = jnp.where(safe, jnp.float32(1.0) / jnp.where(safe, raw_scale, jnp.float32(1.0)), jnp.float32(0.0))
    scale = jnp.where(safe, raw_scale, jnp.float32(0.0))
    q_i8 = jnp.clip(jnp.round(xf * inv_scale), -INT8_WIRE_MAX, INT8_WIRE_MAX).astype(jnp.int8)
    return q_i8, scale[:, 0]


def int8_wire_dequant_sum_ref(
    gathered_i8: jax.Array,       # (num_chips, T, D) int8
    gathered_scales: jax.Array,   # (num_chips, T) or (num_chips, T, 128) float32
) -> jax.Array:
    """Pure-JAX reference for FP32 dequantize + cross-chip sum -> `(T, D)` bfloat16."""
    if gathered_i8.ndim != 3:
        raise ValueError(f"Expected 3D (num_chips, T, D) gathered_i8, got shape {gathered_i8.shape}")
    sc = _normalize_gathered_scales(gathered_scales, gathered_i8.shape[0], gathered_i8.shape[1])
    # Cast int8 -> bf16 -> f32 (every int8 in [-127, 127] is bit-exact in bf16 and f32)
    vals_f32 = gathered_i8.astype(jnp.bfloat16).astype(jnp.float32)
    scaled = vals_f32 * sc[:, :, None]
    return jnp.sum(scaled, axis=0).astype(jnp.bfloat16)


def _normalize_gathered_scales(
    gathered_scales: jax.Array,
    num_chips: int,
    num_tokens: int,
) -> jax.Array:
    if gathered_scales.ndim == 3 and gathered_scales.shape[:2] == (num_chips, num_tokens):
        sc = gathered_scales[:, :, 0]
    elif gathered_scales.ndim == 2 and gathered_scales.shape == (num_chips, num_tokens):
        sc = gathered_scales
    else:
        raise ValueError(
            f"Expected gathered_scales shape ({num_chips}, {num_tokens}) or "
            f"({num_chips}, {num_tokens}, 128), got {gathered_scales.shape}"
        )
    return sc if sc.dtype == jnp.float32 else sc.astype(jnp.float32)


# ---------------------------------------------------------------------------
# 1. Pallas TPU v5p Kernel: Per-Token Symmetric INT8 Wire Quantize
# ---------------------------------------------------------------------------
def _int8_wire_quantize_kernel(
    x_ref,          # VMEM (bm, D) bf16
    out_i8_ref,     # VMEM (bm, D) int8
    out_sc_ref,     # VMEM (bm,) f32
):
    xf = x_ref[...].astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
    raw_scale = amax / jnp.float32(INT8_WIRE_MAX)
    safe = raw_scale > jnp.float32(0.0)
    safe_denom = jnp.where(safe, raw_scale, jnp.float32(1.0))
    inv_scale = jnp.where(safe, jnp.float32(1.0) / safe_denom, jnp.float32(0.0))
    scale = jnp.where(safe, raw_scale, jnp.float32(0.0))
    q_i8 = jnp.clip(jnp.round(xf * inv_scale), -INT8_WIRE_MAX, INT8_WIRE_MAX).astype(jnp.int8)
    out_i8_ref[...] = q_i8
    out_sc_ref[...] = scale[:, 0]


def _choose_quant_bm_and_pad(t: int) -> tuple[int, int]:
    """Select TPU v5p tile height `bm` and row padding `pad_t` so `temp == 0` when `T % 16 == 0`.

    TPU v5p Mosaic rules:
      - 2D `int8` output blocks require `bm % 32 == 0` OR `bm == T_pad` (single block).
      - 1D `float32` scale output blocks require `bm % 128 == 0` OR `bm == T_pad` (single block).
      - 2D `bfloat16` input blocks require `bm % 16 == 0`.
    For `T % 128 == 0`: `bm = 128`, `pad_t = 0` (exact 128-row blocks, double-buffered for `T >= 256`).
    For `T % 16 == 0` and `T <= 256`: `bm = T`, `pad_t = 0` (single VMEM pass, `temp = 0 B`).
    For `T % 16 != 0`: pad up to multiple of 16 (<= 256) or 128 (> 256), then slice back `[:T]`.
    """
    if t <= 0:
        raise ValueError(f"Expected T >= 1, got T={t}")
    if t % 128 == 0:
        return 128, 0
    if t <= _QUANT_MAX_SINGLE_BLOCK_T:
        t_pad = ((t + 15) // 16) * 16
        return t_pad, t_pad - t
    t_pad = ((t + 127) // 128) * 128
    return 128, t_pad - t


def int8_wire_quantize_pallas(x_bf16: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Quantize `(T, D)` bfloat16 -> `(q_i8: (T, D) int8, scales: (T,) float32)` on TPU v5p.

    Compiles with `temp_bytes == 0` on Mosaic `v5p` whenever `T % 16 == 0` (and `T <= 256` or
    `T % 128 == 0`), `D % 128 == 0`, and `x_bf16.dtype == bfloat16`. Safe on all-zero rows
    (`scale = 0.0`, `q_i8 = 0`, zero NaN/Inf).
    """
    if x_bf16.ndim != 2:
        raise ValueError(f"Expected 2D (T, D) tensor, got shape {x_bf16.shape}")
    t_orig, d = x_bf16.shape
    if d <= 0 or d % 128 != 0:
        raise ValueError(f"D={d} must be a positive multiple of 128 for TPU v5p tile alignment")

    x_in = x_bf16 if x_bf16.dtype == jnp.bfloat16 else x_bf16.astype(jnp.bfloat16)
    bm, pad_t = _choose_quant_bm_and_pad(t_orig)
    if pad_t > 0:
        x_in = jnp.pad(x_in, ((0, pad_t), (0, 0)))
    t_pad = t_orig + pad_t
    num_mt = t_pad // bm

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(num_mt,),
        in_specs=[
            pl.BlockSpec((bm, d), lambda mt: (mt, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bm, d), lambda mt: (mt, 0)),
            pl.BlockSpec((bm,), lambda mt: (mt,)),
        ],
    )

    q_i8, scales = pl.pallas_call(
        _int8_wire_quantize_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((t_pad, d), jnp.int8),
            jax.ShapeDtypeStruct((t_pad,), jnp.float32),
        ),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
        ),
        name="inkling2_v5p_int8_wire_quantize",
    )(x_in)

    if pad_t > 0:
        return q_i8[:t_orig], scales[:t_orig]
    return q_i8, scales


# ---------------------------------------------------------------------------
# 2. Pallas TPU v5p Kernel: Multi-Chip INT8 Wire Dequantize + FP32 Sum
# ---------------------------------------------------------------------------
def _int8_wire_dequant_sum_kernel(
    gathered_scales_smem,  # SMEM (num_chips, T_pad) f32
    gathered_i8_ref,       # VMEM (num_chips, bm, bd) int8
    out_ref,               # VMEM (bm, bd) bf16
    *,
    num_chips: int,
    bm: int,
):
    mt = pl.program_id(0)
    t0 = mt * bm
    acc = None
    for c in range(num_chips):
        sc_col = jnp.concatenate(
            [jnp.broadcast_to(gathered_scales_smem[c, t0 + r], (1, 1)) for r in range(bm)],
            axis=0,
        )  # (bm, 1) f32 — zero tpu.reshape
        # Bit-exact int8 -> bf16 -> f32, scaled & accumulated in FP32
        term = gathered_i8_ref[c, :, :].astype(jnp.bfloat16).astype(jnp.float32) * sc_col
        acc = term if acc is None else (acc + term)
    out_ref[...] = acc.astype(jnp.bfloat16)


def _choose_dequant_bm_and_pad(t: int) -> tuple[int, int]:
    """Select TPU v5p tile height `bm` for `(num_chips, T, D) int8` -> `(T, D) bf16`.

    Mosaic `v5p` requires `bm % 32 == 0` OR `bm == T_pad` for `int8` blocks, and `bm % 16 == 0`
    for `bfloat16` output blocks.
    """
    if t <= 0:
        raise ValueError(f"Expected T >= 1, got T={t}")
    if t % 32 == 0:
        return 32, 0
    if t <= _DEQUANT_MAX_SINGLE_BLOCK_T:
        t_pad = ((t + 15) // 16) * 16
        return t_pad, t_pad - t
    t_pad = ((t + 31) // 32) * 32
    return 32, t_pad - t


def int8_wire_dequant_sum_pallas(
    gathered_i8: jax.Array,       # (num_chips, T, D) int8
    gathered_scales: jax.Array,   # (num_chips, T) or (num_chips, T, 128) f32
    *,
    bd: int | None = None,
) -> jax.Array:
    """Dequantize and FP32-sum gathered per-chip INT8 payloads -> `(T, D)` bfloat16 in ONE pass.

    Compiles with `temp_bytes == 0` on Mosaic `v5p` whenever `T % 16 == 0` (and `T <= 256` or
    `T % 32 == 0`), `D % 128 == 0`, `gathered_i8.dtype == int8`, and `gathered_scales` is
    `(num_chips, T)` `float32`.
    """
    if gathered_i8.ndim != 3:
        raise ValueError(
            f"Expected 3D (num_chips, T, D) gathered_i8, got shape {gathered_i8.shape}"
        )
    if gathered_i8.dtype != jnp.int8:
        raise ValueError(f"Expected int8 gathered_i8, got {gathered_i8.dtype}")

    num_chips, t_orig, d = gathered_i8.shape
    if num_chips <= 0:
        raise ValueError(f"Expected num_chips >= 1, got {num_chips}")
    if d <= 0 or d % 128 != 0:
        raise ValueError(f"D={d} must be a positive multiple of 128 for TPU v5p tile alignment")

    sc_f32 = _normalize_gathered_scales(gathered_scales, num_chips, t_orig)

    if bd is None:
        if d % 512 == 0:
            bd = 512
        elif d % 256 == 0:
            bd = 256
        else:
            bd = 128
    if bd <= 0 or bd % 128 != 0 or d % bd != 0:
        raise ValueError(f"D={d} must be divisible by bd={bd} (multiple of 128)")

    bm, pad_t = _choose_dequant_bm_and_pad(t_orig)
    gi8_in = gathered_i8
    if pad_t > 0:
        gi8_in = jnp.pad(gi8_in, ((0, 0), (0, pad_t), (0, 0)))
        sc_f32 = jnp.pad(sc_f32, ((0, 0), (0, pad_t)))
    t_pad = t_orig + pad_t
    num_mt = t_pad // bm
    num_dt = d // bd

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(num_mt, num_dt),
        in_specs=[
            pl.BlockSpec((num_chips, bm, bd), lambda mt, dt, _: (0, mt, dt)),
        ],
        out_specs=pl.BlockSpec((bm, bd), lambda mt, dt, _: (mt, dt)),
    )

    kernel_fn = functools.partial(
        _int8_wire_dequant_sum_kernel,
        num_chips=num_chips,
        bm=bm,
    )

    out = pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((t_pad, d), jnp.bfloat16),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name="inkling2_v5p_int8_wire_dequant_sum",
    )(sc_f32, gi8_in)

    return out[:t_orig] if pad_t > 0 else out


# ---------------------------------------------------------------------------
# 3. Drop-In `collective_psum_fn` Replacement: `int8_all_reduce_wire`
# ---------------------------------------------------------------------------
def int8_all_reduce_wire(
    x_bf16: jax.Array,
    *,
    all_gather_fn: Callable[[jax.Array], jax.Array] | None = None,
    num_chips: int = V5P_NUM_CHIPS,
    axis_name: str | None = None,
    use_pallas: bool = True,
) -> jax.Array:
    """Drop-in `collective_psum_fn` replacement using per-token symmetric INT8 ICI wire.

    Modes:
      1. Multi-chip ICI (`all_gather_fn` provided, or `axis_name` provided inside `jax.shard_map`):
           - Quantizes local `(..., D)` `bf16` -> `(T, D)` `int8` + `(T,)` `f32` scales.
           - Calls `all_gather_fn` (or `jax.lax.all_gather(..., axis_name, axis=0, tiled=False)`)
             on both `q_i8` and `scales` -> `(num_chips, T, D)` + `(num_chips, T)`.
           - Runs fused FP32 dequantize + cross-chip sum -> `(..., D)` `bfloat16`.
      2. Single-device `$0` local drop-in (`all_gather_fn=None` and `axis_name=None`):
           - Quantizes local `x_bf16` and dequantizes across `1` local chip, preserving exact
             single-device `collective_psum_fn` semantics while exercising both Pallas kernels.
             (To simulate 4 distinct chips locally on CPU, use `int8_all_reduce_wire_simulate`.)
    """
    orig_shape = x_bf16.shape
    if x_bf16.ndim < 2:
        raise ValueError(f"Expected >=2D (..., D) tensor, got shape {orig_shape}")
    d = orig_shape[-1]
    t = int(x_bf16.size // d)
    x_2d = x_bf16.reshape(t, d)
    if x_2d.dtype != jnp.bfloat16:
        x_2d = x_2d.astype(jnp.bfloat16)

    quant_fn = int8_wire_quantize_pallas if use_pallas else int8_wire_quantize_ref
    deq_fn = int8_wire_dequant_sum_pallas if use_pallas else int8_wire_dequant_sum_ref

    q_i8, scales = quant_fn(x_2d)

    if all_gather_fn is None and axis_name is not None:
        all_gather_fn = lambda arr: jax.lax.all_gather(arr, axis_name, axis=0, tiled=False)

    if all_gather_fn is not None:
        gathered_i8 = all_gather_fn(q_i8)
        gathered_scales = all_gather_fn(scales)
        if gathered_i8.shape[0] != num_chips:
            raise ValueError(
                f"all_gather_fn returned leading chip dim {gathered_i8.shape[0]} != num_chips={num_chips}"
            )
    else:
        gathered_i8 = q_i8[None, :, :]
        gathered_scales = scales[None, :]

    out_2d = deq_fn(gathered_i8, gathered_scales)
    return out_2d.reshape(orig_shape)


def make_int8_all_reduce_collective(
    axis_name: str = "tp",
    *,
    num_chips: int = V5P_NUM_CHIPS,
    use_pallas: bool = True,
) -> Callable[[jax.Array], jax.Array]:
    """Return a 1-arg `collective_psum_fn` drop-in for 4-chip `jax.shard_map` over `axis_name`."""
    ag_fn = lambda arr: jax.lax.all_gather(arr, axis_name, axis=0, tiled=False)
    return functools.partial(
        int8_all_reduce_wire,
        all_gather_fn=ag_fn,
        num_chips=num_chips,
        use_pallas=use_pallas,
    )


def int8_all_reduce_wire_simulate(
    x_per_chip_bf16: jax.Array,  # (num_chips, T, D) bf16
    *,
    use_pallas: bool = True,
) -> jax.Array:
    """Simulate 4-chip INT8 ICI all-reduce locally on `$0` CPU across distinct per-chip shards.

    Independently quantizes each chip's `(T, D)` activation via `int8_wire_quantize_*`, stacks
    the `(num_chips, T, D)` `int8` payload and `(num_chips, T)` `f32` scales (mirroring ICI
    `all_gather`), and runs `int8_wire_dequant_sum_*` -> `(T, D)` `bfloat16`.
    """
    if x_per_chip_bf16.ndim != 3:
        raise ValueError(
            f"Expected 3D (num_chips, T, D) tensor, got shape {x_per_chip_bf16.shape}"
        )
    num_chips = x_per_chip_bf16.shape[0]
    quant_fn = int8_wire_quantize_pallas if use_pallas else int8_wire_quantize_ref
    deq_fn = int8_wire_dequant_sum_pallas if use_pallas else int8_wire_dequant_sum_ref

    q_list = []
    sc_list = []
    for c in range(num_chips):
        q_c, sc_c = quant_fn(x_per_chip_bf16[c])
        q_list.append(q_c)
        sc_list.append(sc_c)
    gathered_i8 = jnp.stack(q_list, axis=0)
    gathered_scales = jnp.stack(sc_list, axis=0)
    return deq_fn(gathered_i8, gathered_scales)


# ---------------------------------------------------------------------------
# 4. Exact ICI Wire Bandwidth & Step Savings Accounting
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ICIWireReport:
    """Exact ICI wire byte comparison: BF16 all-reduce vs Per-Token Symmetric INT8 wire."""

    num_tokens: int
    hidden_size: int
    num_chips: int
    num_collectives_per_step: int
    bf16_payload_bytes_per_op: int
    int8_payload_bytes_per_op: int
    bf16_step_payload_mb: float
    int8_step_payload_mb: float
    payload_reduction_ratio: float
    bf16_allgather_egress_mb_per_chip: float
    int8_allgather_egress_mb_per_chip: float
    bf16_ring_ar_egress_mb_per_chip: float

    def summary(self) -> str:
        return (
            f"T={self.num_tokens:3d}, D={self.hidden_size}, {self.num_collectives_per_step} ops/step "
            f"({self.num_chips} chips): "
            f"BF16 payload={self.bf16_step_payload_mb:6.2f} MB/step -> "
            f"INT8+f32 wire={self.int8_step_payload_mb:6.2f} MB/step "
            f"({self.payload_reduction_ratio:.4f}x less payload; "
            f"1-round all_gather egress/chip: {self.bf16_allgather_egress_mb_per_chip:.2f} -> "
            f"{self.int8_allgather_egress_mb_per_chip:.2f} MB, "
            f"vs 2-round BF16 ring AR {self.bf16_ring_ar_egress_mb_per_chip:.2f} MB)"
        )


def ici_wire_bandwidth_report(
    num_tokens: int,
    *,
    hidden_size: int = HIDDEN_SIZE,
    num_chips: int = V5P_NUM_CHIPS,
    num_collectives_per_step: int = NUM_LAYERS * 2,
) -> ICIWireReport:
    """Compute exact BF16 vs Per-Token Symmetric INT8 ICI wire traffic for Inkling 2 Small."""
    bf16_op = num_tokens * hidden_size * 2
    int8_op = num_tokens * hidden_size * 1 + num_tokens * 4
    bf16_step_mb = (num_collectives_per_step * bf16_op) / 1e6
    int8_step_mb = (num_collectives_per_step * int8_op) / 1e6
    ratio = bf16_op / float(int8_op)
    # 1-round all_gather egress per chip across N chips = (N - 1) * local_payload
    bf16_ag_mb = (num_chips - 1) * bf16_step_mb
    int8_ag_mb = (num_chips - 1) * int8_step_mb
    # 2-round ring all-reduce (ReduceScatter + AllGather) = 2 * ((N - 1) / N) * payload
    bf16_ring_mb = 2.0 * ((num_chips - 1) / float(num_chips)) * bf16_step_mb
    return ICIWireReport(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        num_chips=num_chips,
        num_collectives_per_step=num_collectives_per_step,
        bf16_payload_bytes_per_op=bf16_op,
        int8_payload_bytes_per_op=int8_op,
        bf16_step_payload_mb=bf16_step_mb,
        int8_step_payload_mb=int8_step_mb,
        payload_reduction_ratio=ratio,
        bf16_allgather_egress_mb_per_chip=bf16_ag_mb,
        int8_allgather_egress_mb_per_chip=int8_ag_mb,
        bf16_ring_ar_egress_mb_per_chip=bf16_ring_mb,
    )


__all__ = [
    "INT8_WIRE_MAX",
    "ICIWireReport",
    "ici_wire_bandwidth_report",
    "int8_all_reduce_wire",
    "int8_all_reduce_wire_simulate",
    "int8_wire_dequant_sum_pallas",
    "int8_wire_dequant_sum_ref",
    "int8_wire_quantize_pallas",
    "int8_wire_quantize_ref",
    "make_int8_all_reduce_collective",
]
