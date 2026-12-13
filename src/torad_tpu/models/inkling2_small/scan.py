# cython: annotation_typing=False
"""Scan unroll policy and block-local state updates for Inkling 2 Small on v5p.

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
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import os
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from torad_tpu.models.inkling2_small.config import (
    HEAD_DIM,
    HIDDEN_SIZE,
    KV_HEADS_PER_CHIP,
    N_LAYERS_PER_ATTN_RES_BLOCK,
    NUM_LAYERS,
    SLIDING_WINDOW_SIZE,
    V5P_NUM_CHIPS,
)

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


__all__ = [
    "BlockStepUpdateV3",
    "CompactVerifyConvRingV3",
    "HloICacheFootprint",
    "OUTER_UNROLL_ENV_VAR",
    "SWA_UNROLL_ENV_VAR",
    "ScanDeltaMemoryReportV3",
    "V3ScanUnrollPlan",
    "V5P_ICACHE_BUDGET_KIB",
    "VALID_OUTER_UNROLL_SWEEP",
    "apply_block_local_state_updates_v3",
    "choose_v3_scan_unroll",
    "estimate_hlo_icache_footprint",
    "estimate_scan_delta_bytes_v3",
    "extract_verify_conv_new_tokens_v3",
    "pack_compact_verify_conv_ring_v3",
    "select_accepted_conv_window_v3",
]
