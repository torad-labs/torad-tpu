# cython: annotation_typing=False
"""Per-chip resident KV, ShortConv and DSpark state for the Inkling 2 Small programs.

Owns the containers every compiled program threads through `shard_map` (all sharded on
axis 0 = chip rank) and the ring sizes that fix their shapes, so the forward, drafter,
decode programs and the engine that allocates them share one definition.
"""

from __future__ import annotations

from typing import NamedTuple

import jax

from torad_tpu.models.inkling2_small.config import DEFAULT_SWA_RING_SIZE


# 1024-slot SWA ring (exact sliding window! Read-only during attention via `k_new`/`v_new` + post-accept scatter -> 0 wrap/rollback hazard!)
SWA_RING_SIZE = DEFAULT_SWA_RING_SIZE
GLOBAL_NEAR_RING_SIZE = 2048
DSPARK_SWA_RING_SIZE = DEFAULT_SWA_RING_SIZE
DSPARK_SINK_LEN = 512


# ---------------------------------------------------------------------------
# Per-Chip Resident KV & ShortConv State Containers (sharded along axis 0 = C)
# ---------------------------------------------------------------------------
class GlobalKVPoolV3(NamedTuple):
    """8-layer paged global KV pool per chip (`axis 0 = chip rank 0..3`), plus optional 2048-slot Near INT8 ring."""
    k_pages: jax.Array   # (C, 8, num_pages, H_kv=2, 1024, 128) int8 or int4
    v_pages: jax.Array   # (C, 8, num_pages, H_kv=2, 1024, 128) int8 or int4
    k_scales: jax.Array  # (C, 8, num_pages, H_kv=2, 8, 1024) bf16
    v_scales: jax.Array  # (C, 8, num_pages, H_kv=2, 8, 1024) bf16
    near_k_ring: jax.Array | None = None    # optional (C, 8, slot_table_size, H_kv=2, 2048, 128) int8
    near_v_ring: jax.Array | None = None    # optional (C, 8, slot_table_size, H_kv=2, 2048, 128) int8
    near_k_sc: jax.Array | None = None      # optional (C, 8, slot_table_size, H_kv=2, 2048) bf16
    near_v_sc: jax.Array | None = None      # optional (C, 8, slot_table_size, H_kv=2, 2048) bf16
    near_ring_pos: jax.Array | None = None  # optional (C, slot_table_size, 2048) int32 (-1 if empty)
    quest_k_min: jax.Array | None = None    # optional (C, 8, num_pages, H_kv=2, 128) bf16
    quest_k_max: jax.Array | None = None    # optional (C, 8, num_pages, H_kv=2, 128) bf16
    v_means_rot: jax.Array | None = None    # optional (C, 8, num_pages, H_kv=2, 8, 128) bf16 (k8v4_for FoR page mean)


class SessionSlotStatesV3(NamedTuple):
    """Per-chip resident states for `max_slots` active sessions (`axis 0 = chip rank 0..3`)."""
    # SWA 1024-token ring KV buffers for all 40 local layers:
    swa_k_ring: jax.Array      # (C, 40, max_slots, H_kv=2, 1024, 128) int8
    swa_v_ring: jax.Array      # (C, 40, max_slots, H_kv=2, 1024, 128) int8
    swa_k_sc: jax.Array        # (C, 40, max_slots, H_kv=2, 1024) bf16
    swa_v_sc: jax.Array        # (C, 40, max_slots, H_kv=2, 1024) bf16
    swa_ring_pos: jax.Array    # (C, max_slots, 1024) int32 (-1 if empty)
    # ShortConv states (lag window = 3) for all 48 layers:
    conv_k: jax.Array          # (C, 48, max_slots, 3, 256) bf16 (TP-sharded KV channels!)
    conv_v: jax.Array          # (C, 48, max_slots, 3, 256) bf16
    conv_attn_post: jax.Array  # (C, 48, max_slots, 3, 4608) bf16 (replicated)
    conv_ffn_post: jax.Array   # (C, 48, max_slots, 3, 4608) bf16 (replicated)


class DSparkSlotKVStateV3(NamedTuple):
    """Per-chip DSpark 5-layer split context KV cache + recurrent state (`axis 0 = C`).

    - 4 SWA draft layers (`0, 1, 3, 4`): `1024`-token per-slot ring (`bf16`), matching
      `dflash.attention.sliding_window = 1024`.
    - 1 Global draft layer (`2`): full-context `327K` paged `int8` pool (`page_size = 1024`)
      aligned 1:1 with `GlobalKVPoolV3` physical pages and `block_tables` (5D with `L = 1`
      and `(8, 1024)` sublane-aligned `bf16` scales so all TPU BlockSpec/DMA kernels reuse
      their production 5D path natively).
    """
    # 4 SWA draft layers (0, 1, 3, 4): 1024-token ring (clamped to `dspark_ctx` for tiny unit tests)
    k_ctx_swa: jax.Array      # (C, 4, slot_table_size, H_kv=2, swa_ctx, 128) bf16
    v_ctx_swa: jax.Array      # (C, 4, slot_table_size, H_kv=2, swa_ctx, 128) bf16
    ctx_pos_swa: jax.Array    # (C, slot_table_size, swa_ctx) int32 (-1 if empty)
    # 1 Global draft layer (2): full-context paged INT8 pool sharing `block_tables` with `GlobalKVPoolV3`
    k_pages_glob: jax.Array   # (C, 1, page_pool_size, H_kv=2, 1024, 128) int8
    v_pages_glob: jax.Array   # (C, 1, page_pool_size, H_kv=2, 1024, 128) int8
    k_scales_glob: jax.Array  # (C, 1, page_pool_size, H_kv=2, 8, 1024) bf16
    v_scales_glob: jax.Array  # (C, 1, page_pool_size, H_kv=2, 8, 1024) bf16
    last_f_rnn: jax.Array     # (C, slot_table_size, HIDDEN_SIZE) bf16
