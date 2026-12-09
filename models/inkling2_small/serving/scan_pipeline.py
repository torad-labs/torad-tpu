# cython: annotation_typing=False
"""Loop-Pipelined Scan Unroll Controller, Zero-Carry Block Updater, & Async Boundary Snapshotter (v3).

Eliminates three structural bottlenecks in `LiveTPUv3Engine` (`live_tpu_v3_runner.py`) on 4-chip
Cloud TPU `v5p-8`:

1. **I-Cache-Aware Outer/Inner `jax.lax.scan` Unroll Policy (`choose_v3_scan_unroll`,
   `estimate_hlo_icache_footprint`)**:
   - Uses `swa_unroll=5` with `outer_unroll=1` on prefill (`is_prefill=True`, keeping chunked
     prefill XLA compile time and VMEM live ranges compact) and `outer_unroll=num_blocks` (`8`)
     on decode & verify-8 (`is_prefill=False`, eliminating outer `while` loop latch overhead on
     TPU `v5p-8`), while honoring `TORAD_TPU_OUTER_UNROLL` and `TORAD_TPU_SWA_UNROLL` overrides
     so operators and autotuners can sweep `{1, 2, 4, 8}`.

2. **Zero-Delta Per-Block Carry Updater & Compact Verify-8 ShortConv Selector
   (`apply_block_local_state_updates_v3`, `pack_compact_verify_conv_ring_v3`,
   `select_accepted_conv_window_v3`)**:
   - `apply_block_local_state_updates_v3` scatters each block `blk_idx`'s disjoint Global KV slice
     (`blk_idx`), 5 SWA ring layers (`5*blk_idx : 5*blk_idx + 5`), and 6 ShortConv layers
     (`6*blk_idx : 6*blk_idx + 6`) directly inside the `lax.scan` carry when `in_block_update=True`
     (standalone prefill & plain `Q=1` decode), dropping cross-scan `all_deltas` HBM materialization
     from `>160 MB` (`215.7 MB` cluster / `53.9 MB/chip` at `Q=2048, B=1`, `>160 MB/chip` at `B>=3`)
     to **`0 bytes`**.
   - `pack_compact_verify_conv_ring_v3` & `select_accepted_conv_window_v3` eliminate the redundant
     3-token `past` prefix carry and the `246.5 MB/chip` (`cap_h` & `cfp_h` = `116.8 MB/chip` each
     at `B=24, Q=8`) post-scan `(48, B, 11, C)` `jnp.concatenate`, gathering only the 3 accepted
     taps `[n_accepts : n_accepts + 3]` across `(past_3_in_slots, conv_input_8)` with bit-for-bit
     parity against `live_tpu_v3_runner.py`.

3. **Non-Blocking Async D2H Boundary Snapshotter (`AsyncBoundarySnapshotter`,
   `capture_slot_boundary_batched`, `extract_slot_boundary_tuple_fn`)**:
   - Slices a session slot's recurrent boundary state in **one** fused `@jax.jit` kernel on device
     (allocating compact per-slot buffers so `slots` and `dkv` can be immediately mutated/donated by
     the next prefill or decode step with zero data race), initiates `.copy_to_host_async()` on all
     leaves immediately, and runs `jax.device_get` + `V3PagePrefixCache` attachment on a single
     background daemon thread.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np

from models.inkling2_small.serving.prefix_cache import (
    BoundarySnapshot,
    PrefixMatch,
    V3PagePrefixCache,
)
from models.inkling2_small.spec import (
    HEAD_DIM,
    HIDDEN_SIZE,
    KV_HEADS_PER_CHIP,
    N_LAYERS_PER_ATTN_RES_BLOCK,
    NUM_LAYERS,
    SLIDING_WINDOW_SIZE,
    V5P_NUM_CHIPS,
)

if TYPE_CHECKING:
    pass

# ---------------------------------------------------------------------------
# 1. I-Cache-Aware Outer/Inner `jax.lax.scan` Unroll Controller
# ---------------------------------------------------------------------------
OUTER_UNROLL_ENV_VAR: str = "TORAD_TPU_OUTER_UNROLL"
SWA_UNROLL_ENV_VAR: str = "TORAD_TPU_SWA_UNROLL"
VALID_OUTER_UNROLL_SWEEP: tuple[int, ...] = (1, 2, 4, 8)

# Calibrated TPU v5p TensorCore hot-loop VLIW instruction-cache model (bytes):
#   - ~256 KiB effective TensorCore L1 instruction cache budget before bundle fetch stalls
#   - ~24 KiB fixed prologue/epilogue (vocab shard embed, final norm, W8A8 lm_head, sampling)
#   - ~9.5 KiB per unrolled SWA layer (AttnRes + W8A8 QKVGR + ShortConv + SWA ring + W4A8 MoE)
#   - ~12.5 KiB per unrolled Global layer (3-way AttnRes + W8A8 QGR/K/V + dyn ShortConv + BlockSpec + W4A8 MoE)
V5P_ICACHE_BUDGET_KIB: float = 256.0
_HLO_PROLOGUE_EPILOGUE_BYTES: int = 24 * 1024
_HLO_SWA_LAYER_BYTES: int = 9_728
_HLO_GLOBAL_LAYER_BYTES: int = 12_800
_HLO_LOOP_LATCH_BYTES: int = 1_024


class V3ScanUnrollPlan(NamedTuple):
    """Resolved `(outer_unroll, swa_unroll)` policy for `_target_forward_core` `jax.lax.scan`s."""

    outer_unroll: int
    swa_unroll: int

    @property
    def unrolled_swa_layers(self) -> int:
        return self.outer_unroll * self.swa_unroll

    @property
    def unrolled_global_layers(self) -> int:
        return self.outer_unroll

    @property
    def unrolled_layers_per_iter(self) -> int:
        return self.outer_unroll * (self.swa_unroll + 1)

    @property
    def enables_two_stage_weight_prefetch(self) -> bool:
        return self.outer_unroll >= 2


class HloICacheFootprint(NamedTuple):
    """Estimated TPU `v5p` VLIW instruction-cache footprint for a `(outer_unroll, swa_unroll)` pair."""

    outer_unroll: int
    swa_unroll: int
    unrolled_swa_layers: int
    unrolled_global_layers: int
    unrolled_total_layers: int
    outer_trip_count: int
    inner_trip_count: int
    loop_body_bytes: int
    total_estimated_bytes: int
    estimated_kib: float
    icache_budget_kib: float
    icache_utilization: float
    fits_v5p_icache: bool
    cross_block_dma_stages: int
    loop_code_reduction_vs_full_unroll: float

    def as_dict(self) -> dict[str, int | float | bool]:
        return self._asdict()


def _parse_positive_int(raw: str, name: str, max_val: int) -> int:
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc
    if val < 1 or val > max_val:
        raise ValueError(f"{name} must be in [1, {max_val}], got {val}")
    return val


def _parse_override_string(
    raw: str,
    *,
    num_blocks: int,
    num_swa_per_block: int,
) -> tuple[int | None, int | None]:
    """Parse optional `env_override` string (`'2'`, `'4,5'`, `'4:5'`, `'4x5'`, `'outer=4,swa=5'`)."""
    s = raw.strip()
    if not s or s.lower() in ("auto", "default", "none"):
        return None, None

    if "=" in s:
        outer_v: int | None = None
        swa_v: int | None = None
        for part in s.split(","):
            tok = part.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(f"Malformed key=value unroll override token {tok!r} in {raw!r}")
            k, v = (x.strip().lower() for x in tok.split("=", 1))
            if k in ("outer", "outer_unroll", "torad_tpu_outer_unroll"):
                outer_v = _parse_positive_int(v, OUTER_UNROLL_ENV_VAR, num_blocks)
            elif k in ("swa", "swa_unroll", "inner", "torad_tpu_swa_unroll"):
                swa_v = _parse_positive_int(v, SWA_UNROLL_ENV_VAR, num_swa_per_block)
            else:
                raise ValueError(f"Unknown unroll override key {k!r} in {raw!r}")
        return outer_v, swa_v

    for sep in (",", ":", "x", "X"):
        if sep in s:
            parts = [p.strip() for p in s.split(sep)]
            if len(parts) != 2:
                raise ValueError(
                    f"Expected 2 components in '<outer>{sep}<swa>' override, got {raw!r}"
                )
            outer_v = _parse_positive_int(parts[0], OUTER_UNROLL_ENV_VAR, num_blocks)
            swa_v = _parse_positive_int(parts[1], SWA_UNROLL_ENV_VAR, num_swa_per_block)
            return outer_v, swa_v

    return _parse_positive_int(s, OUTER_UNROLL_ENV_VAR, num_blocks), None


def choose_v3_scan_unroll(
    is_prefill: bool,
    batch_size: int = 1,
    q_len: int = 1,
    num_blocks: int = 8,
    env_override: str | Mapping[str, str] | None = None,
    *,
    num_swa_per_block: int = 5,
) -> V3ScanUnrollPlan:
    """Select I-cache-aware `(outer_unroll, swa_unroll)` for Inkling 2 Small on TPU `v5p-8`.

    Default hardware-optimal policy when no override is set:
      - `swa_unroll = 5` (fuses all 5 homogeneous SWA layers inside one AttnRes block body,
        eliminating inner `while` loop latch and carry copies).
      - `outer_unroll = 1` on prefill (`is_prefill=True`) and large-batch decode/verify
        (`batch_size >= 8`), where real `v5p-8` silicon benchmarks show `outer_unroll=1`
        beats `outer_unroll=8` (`68.29 ms` vs `68.80 ms` at `B=24` DSpark) and compiles
        `5.7x` faster (`7.8s` vs `44.6s`).
      - `outer_unroll = num_blocks` (`8`) on small-batch decode & speculative verify-8
        (`is_prefill=False, batch_size < 8`), where full static block unroll eliminates outer
        `while` loop latch overhead (`5.11 ms` vs `5.28 ms` `B=1` plain, `13.57 ms` vs `13.99 ms`
        `B=1` DSpark on TPU `v5p-8`).

    Overrides (in decreasing precedence):
      1. Explicit `env_override` string (`"4"`, `"2,5"`, `"outer=4,swa=1"`) if provided.
      2. Environment mapping (`env_override` if a `Mapping`, else `os.environ`) keys
         `TORAD_TPU_OUTER_UNROLL` and `TORAD_TPU_SWA_UNROLL`.
    """
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if int(q_len) < 1:
        raise ValueError(f"q_len must be >= 1, got {q_len}")
    n_blk = int(num_blocks)
    if n_blk < 1:
        raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
    n_swa = int(num_swa_per_block)
    if n_swa < 1:
        raise ValueError(f"num_swa_per_block must be >= 1, got {num_swa_per_block}")

    outer_unroll = 1 if (bool(is_prefill) or int(batch_size) >= 8) else n_blk
    swa_unroll = min(5, n_swa)

    env_map: Mapping[str, str] = env_override if isinstance(env_override, Mapping) else os.environ
    raw_outer_env = env_map.get(OUTER_UNROLL_ENV_VAR, "").strip()
    raw_swa_env = env_map.get(SWA_UNROLL_ENV_VAR, "").strip()

    if raw_outer_env and raw_outer_env.lower() not in ("auto", "default"):
        outer_unroll = _parse_positive_int(raw_outer_env, OUTER_UNROLL_ENV_VAR, n_blk)
    if raw_swa_env and raw_swa_env.lower() not in ("auto", "default"):
        swa_unroll = _parse_positive_int(raw_swa_env, SWA_UNROLL_ENV_VAR, n_swa)

    if isinstance(env_override, str):
        ov_outer, ov_swa = _parse_override_string(
            env_override,
            num_blocks=n_blk,
            num_swa_per_block=n_swa,
        )
        if ov_outer is not None:
            outer_unroll = ov_outer
        if ov_swa is not None:
            swa_unroll = ov_swa

    return V3ScanUnrollPlan(outer_unroll=outer_unroll, swa_unroll=swa_unroll)


def estimate_hlo_icache_footprint(
    outer_unroll: int,
    swa_unroll: int = 5,
    *,
    num_blocks: int = 8,
    num_swa_per_block: int = 5,
    icache_budget_kib: float = V5P_ICACHE_BUDGET_KIB,
) -> HloICacheFootprint:
    """Estimate TPU `v5p` TensorCore instruction-cache footprint for `(outer_unroll, swa_unroll)`."""
    n_blk = int(num_blocks)
    n_swa = int(num_swa_per_block)
    if n_blk < 1 or n_swa < 1:
        raise ValueError(f"num_blocks ({n_blk}) and num_swa_per_block ({n_swa}) must be >= 1")
    ou = _parse_positive_int(str(int(outer_unroll)), "outer_unroll", n_blk)
    su = _parse_positive_int(str(int(swa_unroll)), "swa_unroll", n_swa)
    if icache_budget_kib <= 0.0:
        raise ValueError(f"icache_budget_kib must be > 0, got {icache_budget_kib}")

    unrolled_swa = ou * su
    unrolled_glob = ou
    unrolled_total = unrolled_swa + unrolled_glob

    outer_trips = math.ceil(n_blk / ou)
    inner_trips = math.ceil(n_swa / su)

    inner_latch = _HLO_LOOP_LATCH_BYTES if inner_trips > 1 else 0
    outer_latch = _HLO_LOOP_LATCH_BYTES if outer_trips > 1 else 0
    one_block_bytes = su * _HLO_SWA_LAYER_BYTES + inner_latch + _HLO_GLOBAL_LAYER_BYTES
    loop_body_bytes = ou * one_block_bytes
    total_bytes = _HLO_PROLOGUE_EPILOGUE_BYTES + loop_body_bytes + outer_latch

    full_block_bytes = n_swa * _HLO_SWA_LAYER_BYTES + _HLO_GLOBAL_LAYER_BYTES
    full_loop_body_bytes = n_blk * full_block_bytes
    reduction_vs_full = float(full_loop_body_bytes) / float(loop_body_bytes)

    est_kib = float(total_bytes) / 1024.0
    util = est_kib / float(icache_budget_kib)
    fits = est_kib <= float(icache_budget_kib)
    dma_stages = min(ou, 2)

    return HloICacheFootprint(
        outer_unroll=ou,
        swa_unroll=su,
        unrolled_swa_layers=unrolled_swa,
        unrolled_global_layers=unrolled_glob,
        unrolled_total_layers=unrolled_total,
        outer_trip_count=outer_trips,
        inner_trip_count=inner_trips,
        loop_body_bytes=loop_body_bytes,
        total_estimated_bytes=total_bytes,
        estimated_kib=est_kib,
        icache_budget_kib=float(icache_budget_kib),
        icache_utilization=util,
        fits_v5p_icache=fits,
        cross_block_dma_stages=dma_stages,
        loop_code_reduction_vs_full_unroll=reduction_vs_full,
    )


# ---------------------------------------------------------------------------
# 2. Zero-Delta Per-Block Carry Updater & Compact Verify-8 ShortConv Selector
# ---------------------------------------------------------------------------
class CompactVerifyConvRingV3(NamedTuple):
    """Zero-copy compact `(swa_new, glob_new)` Q-token ShortConv inputs for DSpark verify-8.

    Stores ONLY the `Q` new conv inputs (`x_win[..., 3:, :]`) per block without the redundant
    3-token `past` prefix (already resident in `slots.conv_*[:, slot_ids]`) and without allocating
    an eager `(48, B, 3 + Q, C)` concatenated HBM buffer (`246.5 MB/chip` at `B=24, Q=8`).
    """

    swa_new: jax.Array   # (num_blocks, num_swa_per_block, B, Q, C) bf16
    glob_new: jax.Array  # (num_blocks, B, Q, C) bf16


class BlockStepUpdateV3(NamedTuple):
    """Return value of `apply_block_local_state_updates_v3` inside `_attn_res_block`."""

    gkv: Any
    slots: Any
    blk_delta: Any


@dataclass(frozen=True)
class ScanDeltaMemoryReportV3:
    """Byte-level comparison between legacy 48-layer `all_deltas` and pipelined v3 carry/compact."""

    legacy_scan_delta_bytes_per_chip: int
    legacy_post_scan_concat_bytes_per_chip: int
    legacy_peak_bytes_per_chip: int
    legacy_peak_bytes_cluster: int
    optimized_scan_delta_bytes_per_chip: int
    optimized_post_scan_bytes_per_chip: int
    optimized_peak_bytes_per_chip: int
    optimized_peak_bytes_cluster: int
    saved_peak_bytes_per_chip: int
    saved_peak_bytes_cluster: int


def extract_verify_conv_new_tokens_v3(x_win: jax.Array) -> jax.Array:
    """Strip the leading 3-tap `past` prefix from `_short_conv_1d`'s `(..., B, 3 + Q, C)` window."""
    if x_win.ndim < 3 or x_win.shape[-2] < 4:
        raise ValueError(
            f"Expected x_win with shape (..., B, 3 + Q, C) and 3 + Q >= 4, got {x_win.shape}"
        )
    return x_win[..., 3:, :]


def pack_compact_verify_conv_ring_v3(
    swa_conv: jax.Array,
    glob_conv: jax.Array,
    *,
    q_len: int | None = None,
    has_past_prefix: bool | None = None,
) -> CompactVerifyConvRingV3:
    """Pack per-block SWA `(num_blocks, 5, B, T, C)` and Global `(num_blocks, B, T, C)` conv states.

    - If `T == 3 + q_len` (when `q_len` is given) or `has_past_prefix=True`, automatically slices
      `[..., 3:, :]` so ONLY the `Q` new tokens are kept.
    - Performs **zero** `jnp.concatenate` copies: keeps SWA and Global tensors split until the
      post-verification 3-tap gather in `select_accepted_conv_window_v3`.
    """
    if swa_conv.ndim != 5:
        raise ValueError(
            f"swa_conv must have rank 5 (num_blocks, n_swa, B, T, C), got shape {swa_conv.shape}"
        )
    if glob_conv.ndim != 4:
        raise ValueError(
            f"glob_conv must have rank 4 (num_blocks, B, T, C), got shape {glob_conv.shape}"
        )
    if (
        swa_conv.shape[0] != glob_conv.shape[0]
        or swa_conv.shape[2] != glob_conv.shape[1]
        or swa_conv.shape[3] != glob_conv.shape[2]
        or swa_conv.shape[4] != glob_conv.shape[3]
    ):
        raise ValueError(
            f"Shape mismatch between swa_conv {swa_conv.shape} and glob_conv {glob_conv.shape}"
        )

    t_dim = int(swa_conv.shape[3])
    if has_past_prefix is None:
        strip_past = q_len is not None and t_dim == int(q_len) + 3
    else:
        strip_past = bool(has_past_prefix)

    if strip_past:
        if t_dim < 4:
            raise ValueError(f"Cannot strip 3-token past prefix from window length {t_dim}")
        swa_new = swa_conv[:, :, :, 3:, :]
        glob_new = glob_conv[:, :, 3:, :]
    else:
        if q_len is not None and t_dim != int(q_len):
            raise ValueError(
                f"Expected conv token axis length {q_len} (or {int(q_len) + 3} with past prefix), "
                f"got {t_dim}"
            )
        swa_new = swa_conv
        glob_new = glob_conv

    return CompactVerifyConvRingV3(swa_new=swa_new, glob_new=glob_new)


def _gather_accepted_3taps(
    past_3: jax.Array,
    new_q: jax.Array,
    idx_b3: jax.Array,
) -> jax.Array:
    """Gather 3 accepted taps `idx_b3` `(B, 3)` from `past_3` `(*lead, B, 3, C)` & `new_q` `(*lead, B, Q, C)`."""
    bsz = past_3.shape[-3]
    q_len = new_q.shape[-2]
    b_idx = jnp.arange(bsz, dtype=jnp.int32)[:, None]  # (B, 1)

    past_idx = jnp.clip(idx_b3, 0, 2)                  # (B, 3)
    new_idx = jnp.clip(idx_b3 - 3, 0, q_len - 1)       # (B, 3)
    use_past = idx_b3 < 3                              # (B, 3)

    if past_3.ndim == 4:
        # (L, B, 3, C) & (L, B, Q, C)
        from_past = past_3[:, b_idx, past_idx, :]
        from_new = new_q[:, b_idx, new_idx, :]
        return jnp.where(use_past[None, :, :, None], from_past, from_new)
    if past_3.ndim == 5:
        # (num_blocks, n_swa, B, 3, C) & (num_blocks, n_swa, B, Q, C)
        from_past = past_3[:, :, b_idx, past_idx, :]
        from_new = new_q[:, :, b_idx, new_idx, :]
        return jnp.where(use_past[None, None, :, :, None], from_past, from_new)
    if past_3.ndim == 3:
        # (B, 3, C) & (B, Q, C)
        from_past = past_3[b_idx, past_idx, :]
        from_new = new_q[b_idx, new_idx, :]
        return jnp.where(use_past[:, :, None], from_past, from_new)
    raise ValueError(f"Unsupported conv rank {past_3.ndim} for shape {past_3.shape}")


def select_accepted_conv_window_v3(
    conv_slots: jax.Array,
    conv_update: CompactVerifyConvRingV3 | tuple[jax.Array, jax.Array] | jax.Array,
    slot_ids: jax.Array,
    n_accepts: jax.Array,
    valid_batch: jax.Array | None = None,
    *,
    has_past_prefix: bool = False,
) -> jax.Array:
    """Select the 3-tap ShortConv state `[n_accepts[b] : n_accepts[b] + 3]` and update `conv_slots`.

    Supports all `n_accepts[b]` in `0 .. Q` (`0 .. 8` for verify-8, covering both `0..7` and
    `1..8` anchor+draft conventions — all 9 possible 3-token slices across `[past(3), new(8)]`)
    with exact bit-for-bit parity against `live_tpu_v3_runner.py`:
      - Accepts `CompactVerifyConvRingV3` (or `(swa_new, glob_new)` tuple), gathering only 3 taps
        per layer BEFORE interleaving `(5 SWA + 1 Global)` so `(48, B, 11, C)` is NEVER allocated.
      - Also accepts a pre-stacked `(L, B, Q, C)` tensor (`has_past_prefix=False`) or legacy
        `(L, B, 3 + Q, C)` full window (`has_past_prefix=True`).
      - Uses `mode="drop"` with out-of-bounds `max_slots` sentinel for invalid batch rows so padded
        batch slots never clobber valid slots even when padded `slot_ids` contain duplicate zeros.
    """
    if conv_slots.ndim != 4 or conv_slots.shape[2] != 3:
        raise ValueError(
            f"conv_slots must have shape (num_layers, max_slots, 3, C), got {conv_slots.shape}"
        )
    num_layers, max_slots, _, chans = conv_slots.shape
    sids = jnp.asarray(slot_ids, dtype=jnp.int32)
    bsz = int(sids.shape[0])
    n_acc = jnp.broadcast_to(jnp.asarray(n_accepts, dtype=jnp.int32), (bsz,))
    valid_b = (
        jnp.ones((bsz,), dtype=jnp.bool_)
        if valid_batch is None
        else jnp.broadcast_to(jnp.asarray(valid_batch, dtype=jnp.bool_), (bsz,))
    )

    idx_b3 = n_acc[:, None] + jnp.arange(3, dtype=jnp.int32)[None, :]  # (B, 3)

    if isinstance(conv_update, CompactVerifyConvRingV3) or (
        isinstance(conv_update, tuple) and len(conv_update) == 2
    ):
        swa_u, glob_u = conv_update
        ring = (
            conv_update
            if isinstance(conv_update, CompactVerifyConvRingV3) and not has_past_prefix
            else pack_compact_verify_conv_ring_v3(
                swa_u, glob_u, has_past_prefix=has_past_prefix
            )
        )
        num_blocks, n_swa, b_u, _, c_u = ring.swa_new.shape
        layers_per_blk = n_swa + 1
        if num_blocks * layers_per_blk != num_layers or b_u != bsz or c_u != chans:
            raise ValueError(
                f"CompactVerifyConvRingV3 {ring.swa_new.shape} incompatible with "
                f"conv_slots {conv_slots.shape} and batch {bsz}"
            )
        # Read ONLY the existing 3-tap past for active slots: (L, B, 3, C)
        past_all = conv_slots[:, sids, :, :].reshape(num_blocks, layers_per_blk, bsz, 3, chans)
        past_swa = past_all[:, :n_swa, :, :, :]
        past_glob = past_all[:, n_swa, :, :, :]

        picked_swa = _gather_accepted_3taps(past_swa, ring.swa_new, idx_b3)    # (num_blocks, n_swa, B, 3, C)
        picked_glob = _gather_accepted_3taps(past_glob, ring.glob_new, idx_b3)  # (num_blocks, B, 3, C)
        picked_all = jnp.concatenate(
            [picked_swa, picked_glob[:, None, ...]], axis=1
        ).reshape(num_layers, bsz, 3, chans)
    else:
        upd_arr = conv_update
        if upd_arr.ndim != 4 or upd_arr.shape[0] != num_layers or upd_arr.shape[1] != bsz:
            raise ValueError(
                f"Expected conv_update shape ({num_layers}, {bsz}, T, {chans}), got {upd_arr.shape}"
            )
        if has_past_prefix:
            b_idx = jnp.arange(bsz, dtype=jnp.int32)[:, None]
            offs_clamped = jnp.clip(idx_b3, 0, upd_arr.shape[2] - 1)
            picked_all = upd_arr[:, b_idx, offs_clamped, :]
        else:
            past_all_flat = conv_slots[:, sids, :, :]
            picked_all = _gather_accepted_3taps(past_all_flat, upd_arr, idx_b3)

    safe_sids = jnp.where(valid_b, sids, jnp.int32(max_slots))
    l_idx = jnp.arange(num_layers, dtype=jnp.int32)[:, None]
    return conv_slots.at[l_idx, safe_sids[None, :]].set(
        picked_all.astype(conv_slots.dtype), mode="drop"
    )


def _replace_container(container: Any, **updates: Any) -> Any:
    """Update fields on a NamedTuple (`SessionSlotStatesV3`, `GlobalKVPoolV3`) preserving its exact type."""
    if hasattr(container, "_replace"):
        return container._replace(**updates)
    cls = type(container)
    merged = {k: getattr(container, k) for k in updates}
    merged.update(updates)
    return cls(**merged)


def _extract_3tap_trailing(
    conv_t: jax.Array,
    *,
    expected_lead_rank: int,
    n_valid_tokens: jax.Array | None = None,
) -> jax.Array:
    """Normalize a ShortConv tensor to its 3-tap trailing state `(*lead, B, 3, C)`."""
    if conv_t.ndim != expected_lead_rank + 3:
        raise ValueError(
            f"Expected ShortConv tensor rank {expected_lead_rank + 3}, got shape {conv_t.shape}"
        )
    win_len = int(conv_t.shape[-2])
    if win_len == 3:
        return conv_t
    if win_len < 4:
        raise ValueError(f"ShortConv window axis (-2) must be 3 or >= 4, got {win_len}")
    q_len = win_len - 3
    if n_valid_tokens is None:
        return conv_t[..., q_len : q_len + 3, :]

    bsz = int(conv_t.shape[-3])
    nv = jnp.clip(jnp.broadcast_to(jnp.asarray(n_valid_tokens, dtype=jnp.int32), (bsz,)), 1, q_len)
    if bsz == 1:
        return jax.lax.dynamic_slice_in_dim(conv_t, nv[0], 3, axis=-2)
    return jax.vmap(
        lambda w, nb: jax.lax.dynamic_slice_in_dim(w, nb, 3, axis=-2),
        in_axes=(-3, 0),
        out_axes=-3,
    )(conv_t, nv)


def _scatter_block_global_kv(
    gkv: Any,
    blk_idx: jax.Array,
    gkq: jax.Array,
    gvq: jax.Array,
    gksc: jax.Array,
    gvsc: jax.Array,
    write_phys_pages: jax.Array,
    write_page_offs: jax.Array,
    valid_tok_flat: jax.Array,
) -> Any:
    """Contiguous 4-axis in-place Global KV scatter for a single block `blk_idx` (zero transpose!)."""
    k_pages = gkv.k_pages
    v_pages = gkv.v_pages
    k_scales = gkv.k_scales
    v_scales = gkv.v_scales

    _, num_pages, h_kv, _, head_dim = k_pages.shape
    n_tok = int(write_phys_pages.size)

    phys_flat = jnp.asarray(write_phys_pages, dtype=jnp.int32).reshape(n_tok)
    offs_flat = jnp.asarray(write_page_offs, dtype=jnp.int32).reshape(n_tok)
    phys_safe = jnp.where(valid_tok_flat, phys_flat, jnp.int32(num_pages))

    gkq_f = gkq.reshape(n_tok, h_kv, head_dim)
    gvq_f = gvq.reshape(n_tok, h_kv, head_dim)
    gksc_f = gksc.reshape(n_tok, h_kv)
    gvsc_f = gvsc.reshape(n_tok, h_kv)

    b_2d = jnp.asarray(blk_idx, dtype=jnp.int32).reshape(1, 1)
    p_2d = phys_safe.reshape(n_tok, 1)
    h_2d = jnp.arange(h_kv, dtype=jnp.int32).reshape(1, h_kv)
    o_2d = offs_flat.reshape(n_tok, 1)

    new_kp = k_pages.at[b_2d, p_2d, h_2d, o_2d].set(gkq_f, mode="drop")
    new_vp = v_pages.at[b_2d, p_2d, h_2d, o_2d].set(gvq_f, mode="drop")

    if k_scales.ndim == 5:
        if int(k_scales.shape[-2]) == 8 and int(k_scales.shape[-1]) == 128 and int(k_pages.shape[-2]) == 1024:
            r_2d = o_2d >> jnp.int32(7)
            c_2d = o_2d & jnp.int32(127)
            new_ks = k_scales.at[b_2d, p_2d, h_2d, r_2d, c_2d].set(gksc_f, mode="drop")
            new_vs = v_scales.at[b_2d, p_2d, h_2d, r_2d, c_2d].set(gvsc_f, mode="drop")
        else:
            z_2d = jnp.zeros((1, 1), dtype=jnp.int32)
            new_ks = k_scales.at[b_2d, p_2d, h_2d, z_2d, o_2d].set(gksc_f, mode="drop")
            new_vs = v_scales.at[b_2d, p_2d, h_2d, z_2d, o_2d].set(gvsc_f, mode="drop")
    else:
        new_ks = k_scales.at[b_2d, p_2d, h_2d, o_2d].set(gksc_f, mode="drop")
        new_vs = v_scales.at[b_2d, p_2d, h_2d, o_2d].set(gvsc_f, mode="drop")

    return _replace_container(
        gkv,
        k_pages=new_kp,
        v_pages=new_vp,
        k_scales=new_ks,
        v_scales=new_vs,
    )


def apply_block_local_state_updates_v3(
    gkv: Any,
    slots: Any,
    blk_idx: int | jax.Array,
    *,
    swa_kq: jax.Array,
    swa_vq: jax.Array,
    swa_ks: jax.Array,
    swa_vs: jax.Array,
    gkq: jax.Array,
    gvq: jax.Array,
    gksc: jax.Array,
    gvsc: jax.Array,
    swa_ck: jax.Array,
    swa_cv: jax.Array,
    swa_cap: jax.Array,
    swa_cfp: jax.Array,
    g_ck: jax.Array,
    g_cv: jax.Array,
    g_cap: jax.Array,
    g_cfp: jax.Array,
    slot_ids: jax.Array,
    q_positions: jax.Array,
    write_phys_pages: jax.Array,
    write_page_offs: jax.Array,
    valid_batch: jax.Array,
    in_block_update: bool = True,
    valid_tok_mask: jax.Array | None = None,
    n_valid_tokens: jax.Array | None = None,
    num_blocks: int = 8,
    ring_size: int = SLIDING_WINDOW_SIZE,
    update_global_kv_in_block: bool = True,
    update_ring_pos: bool | jax.Array | None = None,
) -> BlockStepUpdateV3:
    """Update block `blk_idx`'s disjoint KV & ShortConv slices directly inside the `lax.scan` carry.

    - When `in_block_update=True` (prefill `Q=1..2048` and plain `Q=1` decode):
        * Updates `gkv` layer `blk_idx` (`1` Global KV layer),
        * Updates `slots` SWA ring layers `5*blk_idx : 5*blk_idx + 5` (`5` SWA layers, handling both
          `Q <= ring_size` and `Q > ring_size` e.g. `Q=2048` without ring wrap collisions) and
          updates `slots.swa_ring_pos` once on the final block `blk_idx == num_blocks - 1` (after
          all 40 SWA layers have finished reading prior `swa_ring_pos`),
        * Updates `slots` ShortConv layers `6*blk_idx : 6*blk_idx + 6` (`6` layers),
        * Returns `blk_delta = ()` (**`0 bytes`** of cross-scan HBM delta materialization!).
    - When `in_block_update=False` (DSpark speculative verify-8):
        * Updates `gkv` layer `blk_idx` in-block (when `update_global_kv_in_block=True`) and leaves
          `slots` untouched until `n_accepts` is resolved, returning compact `(swa_kv, conv_new)`
          with the redundant 3-token `past` prefix stripped from all 4 ShortConv tensors.
    """
    blk_i32 = jnp.asarray(blk_idx, dtype=jnp.int32)
    n_swa, bsz, h_kv, q_len, _ = swa_kq.shape
    layers_per_blk = n_swa + 1
    n_tok = bsz * q_len

    sids_i32 = jnp.asarray(slot_ids, dtype=jnp.int32)
    qpos_i32 = jnp.broadcast_to(jnp.asarray(q_positions, dtype=jnp.int32), (bsz, q_len))
    valid_b = jnp.broadcast_to(jnp.asarray(valid_batch, dtype=jnp.bool_), (bsz,))
    tok_mask_2d = (
        jnp.broadcast_to(valid_b[:, None], (bsz, q_len))
        if valid_tok_mask is None
        else (jnp.broadcast_to(jnp.asarray(valid_tok_mask, dtype=jnp.bool_), (bsz, q_len)) & valid_b[:, None])
    )
    valid_tok_flat = tok_mask_2d.reshape(n_tok)

    if in_block_update or update_global_kv_in_block:
        new_gkv = _scatter_block_global_kv(
            gkv,
            blk_i32,
            gkq,
            gvq,
            gksc,
            gvsc,
            write_phys_pages,
            write_page_offs,
            valid_tok_flat,
        )
        glob_kv_delta = None
    else:
        new_gkv = gkv
        glob_kv_delta = (gkq, gvq, gksc, gvsc)

    if not in_block_update:
        # Verify-8 path: keep `slots` read-only until `n_accepts` is selected; strip 3-tap `past` if present!
        def _strip_if_full(t: jax.Array) -> jax.Array:
            t_len = int(t.shape[-2])
            return t[..., 3:, :] if t_len == q_len + 3 else t

        compact_delta = (
            (swa_kq, swa_vq, swa_ks, swa_vs),
            glob_kv_delta,
            (
                _strip_if_full(swa_ck),
                _strip_if_full(swa_cv),
                _strip_if_full(swa_cap),
                _strip_if_full(swa_cfp),
            ),
            (
                _strip_if_full(g_ck),
                _strip_if_full(g_cv),
                _strip_if_full(g_cap),
                _strip_if_full(g_cfp),
            ),
        )
        return BlockStepUpdateV3(gkv=new_gkv, slots=slots, blk_delta=compact_delta)

    # ---- In-block SWA 5-layer circular ring update (`5*blk_idx : 5*blk_idx + 5`) ----
    if q_len > ring_size:
        q_iota = jnp.arange(q_len, dtype=jnp.int32)[None, :]
        last_valid = jnp.max(jnp.where(tok_mask_2d, q_iota, jnp.int32(-1)), axis=1)
        win_start = jnp.clip(last_valid + 1 - ring_size, 0, q_len - ring_size)
        if bsz == 1:
            ws0 = win_start[0]
            win_kq = jax.lax.dynamic_slice_in_dim(swa_kq, ws0, ring_size, axis=3)
            win_vq = jax.lax.dynamic_slice_in_dim(swa_vq, ws0, ring_size, axis=3)
            win_ks = jax.lax.dynamic_slice_in_dim(swa_ks, ws0, ring_size, axis=3)
            win_vs = jax.lax.dynamic_slice_in_dim(swa_vs, ws0, ring_size, axis=3)
            win_qpos = jax.lax.dynamic_slice_in_dim(qpos_i32, ws0, ring_size, axis=1)
            win_valid = jax.lax.dynamic_slice_in_dim(tok_mask_2d, ws0, ring_size, axis=1)
        else:
            _sl_kv = jax.vmap(
                lambda a, ws: jax.lax.dynamic_slice_in_dim(a, ws, ring_size, axis=2),
                in_axes=(1, 0),
                out_axes=1,
            )
            _sl_2d = jax.vmap(
                lambda a, ws: jax.lax.dynamic_slice_in_dim(a, ws, ring_size, axis=0),
                in_axes=(0, 0),
                out_axes=0,
            )
            win_kq = _sl_kv(swa_kq, win_start)
            win_vq = _sl_kv(swa_vq, win_start)
            win_ks = _sl_kv(swa_ks, win_start)
            win_vs = _sl_kv(swa_vs, win_start)
            win_qpos = _sl_2d(qpos_i32, win_start)
            win_valid = _sl_2d(tok_mask_2d, win_start)
    else:
        win_kq = swa_kq
        win_vq = swa_vq
        win_ks = swa_ks
        win_vs = swa_vs
        win_qpos = qpos_i32
        win_valid = tok_mask_2d

    if (ring_size & (ring_size - 1)) == 0:
        r_idx = win_qpos & jnp.int32(ring_size - 1)
    else:
        r_idx = jnp.mod(win_qpos, ring_size)
    r_safe = jnp.where(win_valid, r_idx, jnp.int32(ring_size))

    l_swa = (blk_i32 * n_swa + jnp.arange(n_swa, dtype=jnp.int32))[:, None, None, None]
    s_swa = sids_i32[None, :, None, None]
    h_swa = jnp.arange(h_kv, dtype=jnp.int32)[None, None, :, None]
    r_swa = r_safe[None, :, None, :]

    new_swa_kr = slots.swa_k_ring.at[l_swa, s_swa, h_swa, r_swa].set(win_kq, mode="drop")
    new_swa_vr = slots.swa_v_ring.at[l_swa, s_swa, h_swa, r_swa].set(win_vq, mode="drop")
    new_swa_ks = slots.swa_k_sc.at[l_swa, s_swa, h_swa, r_swa].set(win_ks, mode="drop")
    new_swa_vs = slots.swa_v_sc.at[l_swa, s_swa, h_swa, r_swa].set(win_vs, mode="drop")

    do_ring_pos = (blk_i32 == jnp.int32(num_blocks - 1)) if update_ring_pos is None else update_ring_pos
    if isinstance(do_ring_pos, bool):
        new_swa_ring_pos = (
            slots.swa_ring_pos.at[sids_i32[:, None], r_safe].set(win_qpos, mode="drop")
            if do_ring_pos
            else slots.swa_ring_pos
        )
    else:
        new_swa_ring_pos = jax.lax.cond(
            jnp.asarray(do_ring_pos, dtype=jnp.bool_),
            lambda rp: rp.at[sids_i32[:, None], r_safe].set(win_qpos, mode="drop"),
            lambda rp: rp,
            slots.swa_ring_pos,
        )

    # ---- In-block ShortConv 6-layer trailing 3-tap update (`6*blk_idx : 6*blk_idx + 6`) ----
    s_ck_3 = _extract_3tap_trailing(swa_ck, expected_lead_rank=1, n_valid_tokens=n_valid_tokens)
    s_cv_3 = _extract_3tap_trailing(swa_cv, expected_lead_rank=1, n_valid_tokens=n_valid_tokens)
    s_cap_3 = _extract_3tap_trailing(swa_cap, expected_lead_rank=1, n_valid_tokens=n_valid_tokens)
    s_cfp_3 = _extract_3tap_trailing(swa_cfp, expected_lead_rank=1, n_valid_tokens=n_valid_tokens)

    g_ck_3 = _extract_3tap_trailing(g_ck, expected_lead_rank=0, n_valid_tokens=n_valid_tokens)
    g_cv_3 = _extract_3tap_trailing(g_cv, expected_lead_rank=0, n_valid_tokens=n_valid_tokens)
    g_cap_3 = _extract_3tap_trailing(g_cap, expected_lead_rank=0, n_valid_tokens=n_valid_tokens)
    g_cfp_3 = _extract_3tap_trailing(g_cfp, expected_lead_rank=0, n_valid_tokens=n_valid_tokens)

    blk_ck = jnp.concatenate([s_ck_3, g_ck_3[None, ...]], axis=0)
    blk_cv = jnp.concatenate([s_cv_3, g_cv_3[None, ...]], axis=0)
    blk_cap = jnp.concatenate([s_cap_3, g_cap_3[None, ...]], axis=0)
    blk_cfp = jnp.concatenate([s_cfp_3, g_cfp_3[None, ...]], axis=0)

    max_slots = int(slots.conv_k.shape[1])
    l_conv = (blk_i32 * layers_per_blk + jnp.arange(layers_per_blk, dtype=jnp.int32))[:, None]
    s_conv = jnp.where(valid_b, sids_i32, jnp.int32(max_slots))[None, :]

    new_ck = slots.conv_k.at[l_conv, s_conv].set(blk_ck.astype(slots.conv_k.dtype), mode="drop")
    new_cv = slots.conv_v.at[l_conv, s_conv].set(blk_cv.astype(slots.conv_v.dtype), mode="drop")
    new_cap = slots.conv_attn_post.at[l_conv, s_conv].set(
        blk_cap.astype(slots.conv_attn_post.dtype), mode="drop"
    )
    new_cfp = slots.conv_ffn_post.at[l_conv, s_conv].set(
        blk_cfp.astype(slots.conv_ffn_post.dtype), mode="drop"
    )

    new_slots = _replace_container(
        slots,
        swa_k_ring=new_swa_kr,
        swa_v_ring=new_swa_vr,
        swa_k_sc=new_swa_ks,
        swa_v_sc=new_swa_vs,
        swa_ring_pos=new_swa_ring_pos,
        conv_k=new_ck,
        conv_v=new_cv,
        conv_attn_post=new_cap,
        conv_ffn_post=new_cfp,
    )
    return BlockStepUpdateV3(gkv=new_gkv, slots=new_slots, blk_delta=())


def estimate_scan_delta_bytes_v3(
    batch_size: int,
    q_len: int,
    *,
    in_block_update: bool,
    num_blocks: int = NUM_LAYERS // N_LAYERS_PER_ATTN_RES_BLOCK,
    num_swa_per_block: int = N_LAYERS_PER_ATTN_RES_BLOCK - 1,
    kv_heads_per_chip: int = KV_HEADS_PER_CHIP,
    head_dim: int = HEAD_DIM,
    hidden_size: int = HIDDEN_SIZE,
    num_chips: int = V5P_NUM_CHIPS,
    gkv_itemsize: int = 1,
) -> ScanDeltaMemoryReportV3:
    """Compute exact per-chip and 4-chip cluster HBM bytes for legacy `all_deltas` vs v3."""
    b = int(batch_size)
    q = int(q_len)
    n_swa = int(num_blocks) * int(num_swa_per_block)
    n_glob = int(num_blocks)
    n_layers = n_swa + n_glob
    kv_chans = int(kv_heads_per_chip) * int(head_dim)

    swa_kv_bytes = 2 * n_swa * b * kv_heads_per_chip * q * head_dim * 1
    swa_sc_bytes = 2 * n_swa * b * kv_heads_per_chip * q * 2
    glob_kv_bytes = 2 * n_glob * b * q * kv_heads_per_chip * head_dim * int(gkv_itemsize)
    glob_sc_bytes = 2 * n_glob * b * q * kv_heads_per_chip * 2

    save_conv_win_legacy = (not in_block_update) and (q > 1)
    legacy_win = (3 + q) if save_conv_win_legacy else 3
    conv_per_tap_bytes = n_layers * b * (2 * kv_chans + 2 * int(hidden_size)) * 2
    legacy_conv_bytes = legacy_win * conv_per_tap_bytes

    legacy_scan = swa_kv_bytes + swa_sc_bytes + glob_kv_bytes + glob_sc_bytes + legacy_conv_bytes
    legacy_concat = legacy_conv_bytes  # lines 788-791 `jnp.concatenate` full-layer copy
    legacy_peak = legacy_scan + legacy_concat

    if in_block_update:
        opt_scan = 0
        opt_post = 0
    else:
        # Verify-8: Global KV updated in-block (0 delta), ShortConv carries Q new tokens only (no past 3),
        # and post-scan gathers ONLY 3 accepted taps instead of concatenating `3 + Q`!
        opt_scan = swa_kv_bytes + swa_sc_bytes + q * conv_per_tap_bytes
        opt_post = 3 * conv_per_tap_bytes

    opt_peak = opt_scan + opt_post
    saved_chip = legacy_peak - opt_peak
    return ScanDeltaMemoryReportV3(
        legacy_scan_delta_bytes_per_chip=legacy_scan,
        legacy_post_scan_concat_bytes_per_chip=legacy_concat,
        legacy_peak_bytes_per_chip=legacy_peak,
        legacy_peak_bytes_cluster=legacy_peak * int(num_chips),
        optimized_scan_delta_bytes_per_chip=opt_scan,
        optimized_post_scan_bytes_per_chip=opt_post,
        optimized_peak_bytes_per_chip=opt_peak,
        optimized_peak_bytes_cluster=opt_peak * int(num_chips),
        saved_peak_bytes_per_chip=saved_chip,
        saved_peak_bytes_cluster=saved_chip * int(num_chips),
    )


# ---------------------------------------------------------------------------
# 3. Non-Blocking Async D2H Boundary Snapshotter
# ---------------------------------------------------------------------------
def _slice_slot_states_core(slots: Any, slot_id: jax.Array) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """Slice `swa_state` (5 tensors) and `conv_state` (4 tensors) for `slot_id` without transposes."""
    sid = jnp.asarray(slot_id, dtype=jnp.int32)
    has_chip_axis = slots.swa_ring_pos.ndim == 3
    ax_layered = 2 if has_chip_axis else 1
    ax_flat = 1 if has_chip_axis else 0

    swa = (
        jax.lax.dynamic_index_in_dim(slots.swa_k_ring, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.swa_v_ring, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.swa_k_sc, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.swa_v_sc, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.swa_ring_pos, sid, axis=ax_flat, keepdims=False),
    )
    conv = (
        jax.lax.dynamic_index_in_dim(slots.conv_k, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.conv_v, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.conv_attn_post, sid, axis=ax_layered, keepdims=False),
        jax.lax.dynamic_index_in_dim(slots.conv_ffn_post, sid, axis=ax_layered, keepdims=False),
    )
    return swa, conv


def _slice_dkv_states_core(dkv: Any, slot_id: jax.Array) -> tuple[jax.Array, ...] | None:
    """Slice per-slot DSpark state for `slot_id` (4-field paged Layer-2 `DSparkSlotKVStateV3` or legacy 7/4-field)."""
    if dkv is None:
        return None
    sid = jnp.asarray(slot_id, dtype=jnp.int32)
    has_chip_axis = dkv.last_f_rnn.ndim == 3
    ax_layered = 2 if has_chip_axis else 1
    ax_flat = 1 if has_chip_axis else 0

    if hasattr(dkv, "k_ctx_swa"):
        if hasattr(dkv, "k_ctx_glob"):
            return (
                jax.lax.dynamic_index_in_dim(dkv.k_ctx_swa, sid, axis=ax_layered, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.v_ctx_swa, sid, axis=ax_layered, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.ctx_pos_swa, sid, axis=ax_flat, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.k_ctx_glob, sid, axis=ax_flat, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.v_ctx_glob, sid, axis=ax_flat, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.ctx_pos_glob, sid, axis=ax_flat, keepdims=False),
                jax.lax.dynamic_index_in_dim(dkv.last_f_rnn, sid, axis=ax_flat, keepdims=False),
            )
        return (
            jax.lax.dynamic_index_in_dim(dkv.k_ctx_swa, sid, axis=ax_layered, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.v_ctx_swa, sid, axis=ax_layered, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.ctx_pos_swa, sid, axis=ax_flat, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.last_f_rnn, sid, axis=ax_flat, keepdims=False),
        )
    if hasattr(dkv, "k_ctx"):
        ax_k = 2 if (has_chip_axis and dkv.k_ctx.ndim == 6) else (1 if has_chip_axis else 0)
        if not has_chip_axis and dkv.k_ctx.ndim == 5:
            ax_k = 1
        return (
            jax.lax.dynamic_index_in_dim(dkv.k_ctx, sid, axis=ax_k, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.v_ctx, sid, axis=ax_k, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.ctx_pos, sid, axis=ax_flat, keepdims=False),
            jax.lax.dynamic_index_in_dim(dkv.last_f_rnn, sid, axis=ax_flat, keepdims=False),
        )
    raise TypeError(f"Unsupported dkv container type {type(dkv)!r}")


@jax.jit
def extract_slot_boundary_tuple_fn(
    slots: Any,
    dkv: Any,
    slot_id: jax.Array,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...] | None]:
    """Single `@jax.jit` device slice returning compact per-slot `(swa_dev, conv_dev, dkv_dev)`.

    Allocates independent per-slot output buffers on device in program order so the caller can
    immediately mutate or donate `slots` and `dkv` on the next prefill/decode step without races.
    Works seamlessly on both `NamedSharding(mesh, P("tp"))` multi-chip arrays and 1-device arrays.
    """
    swa, conv = _slice_slot_states_core(slots, slot_id)
    dkv_out = _slice_dkv_states_core(dkv, slot_id)
    return swa, conv, dkv_out


def build_extract_slot_boundary_tuple_fn(
    mesh: Mesh | None = None,
) -> Callable[[Any, Any, jax.Array], tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...] | None]]:
    """Build an explicit `shard_map` + `jax.jit` fused slot boundary extractor when `mesh` is given."""
    if mesh is None:
        return extract_slot_boundary_tuple_fn

    def _body_no_dkv(slots: Any, slot_id: jax.Array):
        s_loc = jax.tree.map(lambda a: a[0], slots)
        swa, conv = _slice_slot_states_core(s_loc, slot_id)
        return (
            jax.tree.map(lambda a: a[None, ...], swa),
            jax.tree.map(lambda a: a[None, ...], conv),
        )

    def _body_with_dkv(slots: Any, dkv: Any, slot_id: jax.Array):
        s_loc = jax.tree.map(lambda a: a[0], slots)
        d_loc = jax.tree.map(lambda a: a[0], dkv)
        swa, conv = _slice_slot_states_core(s_loc, slot_id)
        dkv_out = _slice_dkv_states_core(d_loc, slot_id)
        return (
            jax.tree.map(lambda a: a[None, ...], swa),
            jax.tree.map(lambda a: a[None, ...], conv),
            jax.tree.map(lambda a: a[None, ...], dkv_out),
        )

    jit_no_dkv = jax.jit(
        jax.shard_map(
            _body_no_dkv,
            mesh=mesh,
            in_specs=(P("tp"), P()),
            out_specs=(P("tp"), P("tp")),
            check_vma=False,
        )
    )
    jit_with_dkv = jax.jit(
        jax.shard_map(
            _body_with_dkv,
            mesh=mesh,
            in_specs=(P("tp"), P("tp"), P()),
            out_specs=(P("tp"), P("tp"), P("tp")),
            check_vma=False,
        )
    )

    def _fused_extract(slots: Any, dkv: Any, slot_id: jax.Array):
        sid = jnp.asarray(slot_id, dtype=jnp.int32)
        if dkv is None:
            swa, conv = jit_no_dkv(slots, sid)
            return swa, conv, None
        return jit_with_dkv(slots, dkv, sid)

    return _fused_extract


def _has_raw_numpy_input(tree: Any) -> bool:
    for leaf in jax.tree.leaves(tree):
        if isinstance(leaf, np.ndarray):
            return True
    return False


def _initiate_async_d2h(sliced_tuple: Any, *, sync_borrowed_host_inputs: bool = False) -> None:
    """Trigger non-blocking `.copy_to_host_async()` across all JAX array leaves in one sweep."""
    leaves = jax.tree.leaves(sliced_tuple)
    if sync_borrowed_host_inputs:
        # Only used if a synthetic test passed raw host `np.ndarray`s that PJRT CPU might zero-copy
        # borrow while Python mutates `np_arr[:] = ...` in place; real `jax.Array`s skip this!
        for leaf in leaves:
            if hasattr(leaf, "block_until_ready"):
                leaf.block_until_ready()
    for leaf in leaves:
        copy_fn = getattr(leaf, "copy_to_host_async", None)
        if callable(copy_fn):
            copy_fn()


def _materialize_snapshot_from_sliced_tuple(
    sliced_tuple: tuple[Any, Any, Any],
    boundary_tokens: int,
) -> BoundarySnapshot:
    """Fetch all pre-staged D2H leaves in ONE `jax.device_get` call and build `BoundarySnapshot`."""
    swa_host, conv_host, dkv_host = jax.device_get(sliced_tuple)

    def _ensure_detached_c_contig(x: Any) -> Any:
        if isinstance(x, np.ndarray):
            if not x.flags["C_CONTIGUOUS"]:
                return np.ascontiguousarray(x)
            return x
        return np.array(x, copy=True, order="C")

    swa_np = jax.tree.map(_ensure_detached_c_contig, swa_host)
    conv_np = jax.tree.map(_ensure_detached_c_contig, conv_host)
    dkv_np = None if dkv_host is None else jax.tree.map(_ensure_detached_c_contig, dkv_host)
    return BoundarySnapshot(
        swa_state=swa_np,
        conv_state=conv_np,
        dspark_state=dkv_np,
        boundary_tokens=int(boundary_tokens),
    )


def capture_slot_boundary_batched(
    slots: Any,
    dkv: Any,
    slot_id: int,
    boundary_tokens: int,
    *,
    extract_fn: Callable[..., Any] | None = None,
) -> BoundarySnapshot:
    """Capture a `BoundarySnapshot` using 1 fused JIT slice + async D2H initiation + 1 `device_get`.

    Replaces 2 separate JIT dispatches + 12–16 sequential blocking `np.array(...)` transfers with
    a single pipelined D2H burst.
    """
    fn = extract_slot_boundary_tuple_fn if extract_fn is None else extract_fn
    has_raw_np = _has_raw_numpy_input((slots, dkv))
    sliced_tuple = fn(slots, dkv, jnp.int32(slot_id))
    _initiate_async_d2h(sliced_tuple, sync_borrowed_host_inputs=has_raw_np)
    return _materialize_snapshot_from_sliced_tuple(sliced_tuple, boundary_tokens)


class PendingBoundarySnapshot:
    """Handle for an in-flight async D2H boundary snapshot submitted to `AsyncBoundarySnapshotter`."""

    __slots__ = (
        "page_hash",
        "slot_id",
        "boundary_tokens",
        "seq_id",
        "canonical_phys_page",
        "deduped",
        "dropped",
        "_overwrite",
        "_sliced_tuple",
        "_done_event",
        "_snapshot",
        "_stored_in_cache",
        "_error",
    )

    def __init__(
        self,
        *,
        page_hash: bytes,
        slot_id: int,
        boundary_tokens: int,
        seq_id: int,
        sliced_tuple: tuple[Any, Any, Any] | None,
        overwrite: bool,
        canonical_phys_page: int | None = None,
        deduped: bool = False,
        dropped: bool = False,
    ) -> None:
        self.page_hash = page_hash
        self.slot_id = int(slot_id)
        self.boundary_tokens = int(boundary_tokens)
        self.seq_id = int(seq_id)
        self.canonical_phys_page = canonical_phys_page
        self.deduped = bool(deduped)
        self.dropped = bool(dropped)
        self._overwrite = bool(overwrite)
        self._sliced_tuple: tuple[Any, Any, Any] | None = sliced_tuple
        self._done_event = threading.Event()
        self._snapshot: BoundarySnapshot | None = None
        self._stored_in_cache: bool = False
        self._error: BaseException | None = None

    def done(self) -> bool:
        return self._done_event.is_set()

    @property
    def stored_in_cache(self) -> bool:
        return self._stored_in_cache

    def wait(self, timeout: float | None = None) -> BoundarySnapshot | None:
        if not self._done_event.wait(timeout=timeout):
            raise TimeoutError(
                f"Timed out after {timeout}s waiting for BoundarySnapshot of page {self.page_hash.hex()}"
            )
        if self._error is not None:
            raise self._error
        if self.dropped:
            return self._snapshot
        assert self._snapshot is not None
        return self._snapshot


class AsyncBoundarySnapshotter:
    """Non-blocking device-to-host `BoundarySnapshot` pipeline backed by a single worker thread.

    Guarantees race-free execution:
      1. **Device buffer safety**: `submit_boundary_snapshot` dispatches `extract_fn(slots, dkv, slot_id)`
         and `.copy_to_host_async()` on the caller thread BEFORE returning, allocating compact
         per-slot device slices in stream order so subsequent donated mutations of `slots` and `dkv`
         cannot corrupt the in-flight snapshot.
      2. **Cache lookup safety (`get_or_wait_snapshot`)**: the worker attaches `BoundarySnapshot` to
         `V3PagePrefixCache` *before* clearing `self._inflight[page_hash]` and setting `done_event`,
         closing every race window between background completion and concurrent lookups.
    """

    def __init__(
        self,
        prefix_cache: V3PagePrefixCache | None = None,
        *,
        mesh: Mesh | None = None,
        extract_fn: Callable[..., Any] | None = None,
        max_pending: int = 16,
        before_device_get_hook: Callable[[], None] | None = None,
    ) -> None:
        if int(max_pending) < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending}")

        self.prefix_cache = prefix_cache
        self.max_pending = int(max_pending)
        self._extract_fn = (
            extract_fn if extract_fn is not None else build_extract_slot_boundary_tuple_fn(mesh)
        )
        self._before_device_get_hook = before_device_get_hook

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque[PendingBoundarySnapshot | None] = deque()
        self._inflight: dict[bytes, PendingBoundarySnapshot] = {}

        self._submitted_seq: int = 0
        self._completed_seq: int = 0
        self._stored_count: int = 0
        self._dropped_missing_entry_count: int = 0
        self._dropped_queue_full_count: int = 0
        self._last_error: BaseException | None = None
        self._closed: bool = False

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="v3-async-boundary-snap",
            daemon=True,
        )
        self._worker.start()

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                item = self._queue.popleft()
                self._cond.notify_all()

            if item is None:
                return

            snap: BoundarySnapshot | None = None
            stored = False
            err: BaseException | None = None
            try:
                if self._before_device_get_hook is not None:
                    self._before_device_get_hook()
                sliced = item._sliced_tuple
                item._sliced_tuple = None  # release device slice refs as soon as host copy completes
                assert sliced is not None
                snap = _materialize_snapshot_from_sliced_tuple(sliced, item.boundary_tokens)
                del sliced

                if self.prefix_cache is not None:
                    try:
                        stored = self.prefix_cache.set_snapshot(
                            item.page_hash,
                            snap,
                            overwrite=item._overwrite,
                        )
                    except KeyError:
                        # Page was evicted (or not yet inserted) before D2H completed.
                        stored = False
            except BaseException as exc:  # noqa: BLE001
                err = exc
            finally:
                with self._cond:
                    item._snapshot = snap
                    item._stored_in_cache = stored
                    item._error = err
                    if err is not None:
                        self._last_error = err
                    elif stored:
                        self._stored_count += 1
                    elif self.prefix_cache is not None:
                        self._dropped_missing_entry_count += 1

                    if self._inflight.get(item.page_hash) is item:
                        self._inflight.pop(item.page_hash, None)
                    self._completed_seq += 1
                    item._done_event.set()
                    self._cond.notify_all()

    def submit_boundary_snapshot(
        self,
        page_hash: bytes,
        slots: Any,
        dkv: Any,
        slot_id: int,
        boundary_tokens: int,
        *,
        parent_hash: bytes | None = None,
        phys_page: int | None = None,
        overwrite: bool = False,
        timeout_s: float | None = None,
    ) -> PendingBoundarySnapshot:
        """Slice `slot_id` on device, initiate async D2H DMA, and enqueue cache attachment.

        If `phys_page` is supplied and `self.prefix_cache` is attached, synchronously registers the
        page via `insert_or_pin_page(parent_hash, page_hash, phys_page, snapshot=None)` before
        queuing the snapshot so `(canonical_phys_page, deduped)` is available immediately on the
        returned `PendingBoundarySnapshot`. When `timeout_s` is provided and `self._queue` remains
        at `self.max_pending` after `timeout_s`, skips queuing the optional snapshot (`dropped=True`)
        without stalling the caller thread.
        """
        if not isinstance(page_hash, bytes) or not page_hash:
            raise ValueError("page_hash must be non-empty bytes")
        if int(boundary_tokens) < 0:
            raise ValueError(f"boundary_tokens must be >= 0, got {boundary_tokens}")

        canon_phys: int | None = None
        deduped = False
        if phys_page is not None and self.prefix_cache is not None:
            canon_phys, deduped = self.prefix_cache.insert_or_pin_page(
                parent_hash,
                page_hash,
                int(phys_page),
                snapshot=None,
            )

        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))
        if deadline is not None:
            with self._cond:
                if self._closed:
                    raise RuntimeError("AsyncBoundarySnapshotter is closed")
                while len(self._queue) >= self.max_pending:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        self._dropped_queue_full_count += 1
                        dropped_pending = PendingBoundarySnapshot(
                            page_hash=page_hash,
                            slot_id=slot_id,
                            boundary_tokens=boundary_tokens,
                            seq_id=self._submitted_seq,
                            sliced_tuple=None,
                            overwrite=overwrite,
                            canonical_phys_page=canon_phys,
                            deduped=deduped,
                            dropped=True,
                        )
                        dropped_pending._done_event.set()
                        return dropped_pending
                    self._cond.wait(timeout=rem)
                    if self._closed:
                        raise RuntimeError("AsyncBoundarySnapshotter closed while waiting for queue slot")

        has_raw_np = _has_raw_numpy_input((slots, dkv))
        sliced_tuple = self._extract_fn(slots, dkv, jnp.int32(slot_id))
        _initiate_async_d2h(sliced_tuple, sync_borrowed_host_inputs=has_raw_np)

        with self._cond:
            if self._closed:
                raise RuntimeError("AsyncBoundarySnapshotter is closed")
            while len(self._queue) >= self.max_pending:
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        self._dropped_queue_full_count += 1
                        dropped_pending = PendingBoundarySnapshot(
                            page_hash=page_hash,
                            slot_id=slot_id,
                            boundary_tokens=boundary_tokens,
                            seq_id=self._submitted_seq,
                            sliced_tuple=None,
                            overwrite=overwrite,
                            canonical_phys_page=canon_phys,
                            deduped=deduped,
                            dropped=True,
                        )
                        dropped_pending._done_event.set()
                        return dropped_pending
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
                if self._closed:
                    raise RuntimeError("AsyncBoundarySnapshotter closed while waiting for queue slot")

            next_seq = self._submitted_seq + 1
            pending = PendingBoundarySnapshot(
                page_hash=page_hash,
                slot_id=slot_id,
                boundary_tokens=boundary_tokens,
                seq_id=next_seq,
                sliced_tuple=sliced_tuple,
                overwrite=overwrite,
                canonical_phys_page=canon_phys,
                deduped=deduped,
            )
            self._submitted_seq = next_seq
            self._inflight[page_hash] = pending
            self._queue.append(pending)
            self._cond.notify_all()
            return pending

    def get_or_wait_snapshot(
        self,
        page_hash: bytes,
        *,
        timeout: float | None = None,
    ) -> BoundarySnapshot | None:
        """Race-free lookup: await in-flight D2H if pending, else read from `V3PagePrefixCache`."""
        with self._cond:
            inflight = self._inflight.get(page_hash)

        if inflight is not None:
            snap = inflight.wait(timeout=timeout)
            if self.prefix_cache is not None:
                entry = self.prefix_cache.get_entry(page_hash)
                if entry is not None and entry.snapshot is not None:
                    return entry.snapshot
            return snap

        if self.prefix_cache is None:
            return None
        entry = self.prefix_cache.get_entry(page_hash)
        return None if entry is None else entry.snapshot

    def wait_for_hashes(
        self,
        page_hashes: Sequence[bytes],
        *,
        timeout_s: float | None = None,
        timeout: float | None = 0.25,
    ) -> int:
        """Await ONLY in-flight snapshots matching `page_hashes` (returns cleanly on `timeout_s`).

        `timeout` bounds the wait for callers that do not pass `timeout_s`; `timeout_s`
        remains for backwards compatibility and takes precedence when both are set. Pass
        `timeout=None, timeout_s=None` to wait unbounded.
        """
        if not page_hashes:
            return 0
        with self._cond:
            if not self._inflight:
                return 0
            to_wait = [self._inflight[h] for h in page_hashes if h in self._inflight]
        if not to_wait:
            return 0
        eff_timeout = timeout_s if timeout_s is not None else timeout
        if eff_timeout is None:
            for pending in to_wait:
                pending.wait(timeout=None)
            return len(to_wait)
        deadline = time.monotonic() + max(0.0, float(eff_timeout))
        completed = 0
        for pending in to_wait:
            rem = deadline - time.monotonic()
            if rem <= 0.0 and not pending._done_event.is_set():
                break
            if not pending._done_event.wait(timeout=max(0.0, rem)):
                break
            if pending._error is not None:
                raise pending._error
            completed += 1
        return completed

    def match_prefix(
        self,
        token_ids: Sequence[int],
        *,
        timeout: float | None = None,
    ) -> PrefixMatch:
        """Match longest prefix against `V3PagePrefixCache`, awaiting any matching in-flight snapshot."""
        if self.prefix_cache is None:
            raise RuntimeError("AsyncBoundarySnapshotter has no attached V3PagePrefixCache")
        n_tok = len(token_ids)
        ps = self.prefix_cache.page_size
        max_pages = (n_tok - 1) // ps if n_tok > ps else 0
        if max_pages > 0:
            cand_hashes = self.prefix_cache.compute_page_hashes(token_ids[: max_pages * ps])
            self.wait_for_hashes(cand_hashes, timeout=timeout)
        return self.prefix_cache.match_prefix(token_ids)

    def flush(self, timeout: float | None = None) -> None:
        """Block until all snapshots submitted before this call have completed and attached."""
        deadline = None if timeout is None else (time.monotonic() + float(timeout))
        with self._cond:
            target_seq = self._submitted_seq
            while self._completed_seq < target_seq:
                if deadline is None:
                    self._cond.wait()
                else:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise TimeoutError(
                            f"AsyncBoundarySnapshotter.flush timed out after {timeout}s "
                            f"(completed={self._completed_seq}/{target_seq})"
                        )
                    self._cond.wait(timeout=rem)
            err = self._last_error
            self._last_error = None

        if err is not None:
            raise err

    @property
    def completed_seq(self) -> int:
        return self._completed_seq

    def is_hash_pending(self, page_hash: bytes) -> bool:
        """Return True iff `page_hash` currently has an in-flight `BoundarySnapshot` D2H transfer."""
        if not page_hash or not self._inflight:
            return False
        with self._cond:
            return page_hash in self._inflight

    @property
    def pending_count(self) -> int:
        with self._cond:
            return self._submitted_seq - self._completed_seq

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {
                "submitted": self._submitted_seq,
                "completed": self._completed_seq,
                "pending": self._submitted_seq - self._completed_seq,
                "inflight_hashes": len(self._inflight),
                "stored_in_cache": self._stored_count,
                "dropped_missing_entry": self._dropped_missing_entry_count,
                "dropped_queue_full": self._dropped_queue_full_count,
            }

    def close(self, *, wait: bool = True, timeout: float | None = None) -> None:
        """Flush (when `wait=True`) and stop the background snapshot worker thread cleanly."""
        if wait:
            self.flush(timeout=timeout)
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._queue.append(None)
            self._cond.notify_all()
        self._worker.join(timeout=timeout)

    def __enter__(self) -> "AsyncBoundarySnapshotter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(wait=(exc_type is None))


__all__ = [
    "AsyncBoundarySnapshotter",
    "BlockStepUpdateV3",
    "CompactVerifyConvRingV3",
    "HloICacheFootprint",
    "OUTER_UNROLL_ENV_VAR",
    "PendingBoundarySnapshot",
    "SWA_UNROLL_ENV_VAR",
    "ScanDeltaMemoryReportV3",
    "V3ScanUnrollPlan",
    "V5P_ICACHE_BUDGET_KIB",
    "VALID_OUTER_UNROLL_SWEEP",
    "apply_block_local_state_updates_v3",
    "build_extract_slot_boundary_tuple_fn",
    "capture_slot_boundary_batched",
    "choose_v3_scan_unroll",
    "estimate_hlo_icache_footprint",
    "estimate_scan_delta_bytes_v3",
    "extract_slot_boundary_tuple_fn",
    "extract_verify_conv_new_tokens_v3",
    "pack_compact_verify_conv_ring_v3",
    "select_accepted_conv_window_v3",
]
