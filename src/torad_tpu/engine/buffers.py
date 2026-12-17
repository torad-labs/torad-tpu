# cython: annotation_typing=False
"""Allocate the engine's donated state directly on the owning devices."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding

from torad_tpu.config.cache import KV_MODE_HYBRID_INT4, KV_MODE_INT4, KV_MODE_K8V4_FOR
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.models.inkling2_small.config import HEAD_DIM, HIDDEN_SIZE
from torad_tpu.models.inkling2_small.state import (
    GLOBAL_NEAR_RING_SIZE,
    SWA_RING_SIZE,
    DSparkSlotKVStateV3,
    GlobalKVPoolV3,
    SessionSlotStatesV3,
)


@dataclass(frozen=True, slots=True)
class ResidentLayout:
    """Physical sizes include the sink slot and page zero. No weights or live sessions."""

    pages: int
    slots: int
    global_layers: int
    swa_layers: int
    layers: int
    post_conv_channels: int
    kv_mode: str
    quest: bool
    draft_ring: int | None

    def allocate(
        self, devices: Sequence[jax.Device], sharding: NamedSharding,
    ) -> tuple[GlobalKVPoolV3, SessionSlotStatesV3, DSparkSlotKVStateV3 | None]:
        def alloc(shape: tuple[int, ...], dtype: Any, fill: float = 0) -> jax.Array:
            arrays = [jnp.full((1, *shape), fill, dtype=dtype, device=device) for device in devices]
            return jax.make_array_from_single_device_arrays((len(devices), *shape), sharding, arrays)

        page = (self.pages, 2, BLOCKSPEC_PAGE_SIZE, HEAD_DIM)
        # A native scale tile avoids 8x sublane padding for 1024-token pages.
        scale_tile = (8, 128) if BLOCKSPEC_PAGE_SIZE == 1024 else (8, BLOCKSPEC_PAGE_SIZE)
        scales = (self.pages, 2, *scale_tile)
        near = (self.global_layers, self.slots, 2, GLOBAL_NEAR_RING_SIZE)
        bounds = (self.global_layers, self.pages, 2, HEAD_DIM)
        hybrid = self.kv_mode == KV_MODE_HYBRID_INT4
        rotated = self.kv_mode == KV_MODE_K8V4_FOR
        k_dtype = jnp.int4 if hybrid or self.kv_mode == KV_MODE_INT4 else jnp.int8
        v_dtype = jnp.int4 if rotated else k_dtype

        gkv = GlobalKVPoolV3(
            k_pages=alloc((self.global_layers, *page), k_dtype),
            v_pages=alloc((self.global_layers, *page), v_dtype),
            k_scales=alloc((self.global_layers, *scales), jnp.bfloat16),
            v_scales=alloc((self.global_layers, *scales), jnp.bfloat16),
            near_k_ring=alloc((*near, HEAD_DIM), jnp.int8) if hybrid else None,
            near_v_ring=alloc((*near, HEAD_DIM), jnp.int8) if hybrid else None,
            near_k_sc=alloc(near, jnp.bfloat16) if hybrid else None,
            near_v_sc=alloc(near, jnp.bfloat16) if hybrid else None,
            near_ring_pos=alloc((self.slots, GLOBAL_NEAR_RING_SIZE), jnp.int32, -1) if hybrid else None,
            quest_k_min=alloc(bounds, jnp.bfloat16, jnp.inf) if self.quest else None,
            quest_k_max=alloc(bounds, jnp.bfloat16, -jnp.inf) if self.quest else None,
            v_means_rot=alloc((self.global_layers, self.pages, 2, 8, HEAD_DIM), jnp.bfloat16) if rotated else None,
        )
        ring = (self.swa_layers, self.slots, 2, SWA_RING_SIZE)
        conv = (self.layers, self.slots, 3)
        slots = SessionSlotStatesV3(
            swa_k_ring=alloc((*ring, HEAD_DIM), jnp.int8),
            swa_v_ring=alloc((*ring, HEAD_DIM), jnp.int8),
            swa_k_sc=alloc(ring, jnp.bfloat16),
            swa_v_sc=alloc(ring, jnp.bfloat16),
            swa_ring_pos=alloc((self.slots, SWA_RING_SIZE), jnp.int32, -1),
            conv_k=alloc((*conv, 256), jnp.bfloat16),
            conv_v=alloc((*conv, 256), jnp.bfloat16),
            conv_attn_post=alloc((*conv, self.post_conv_channels), jnp.bfloat16),
            conv_ffn_post=alloc((*conv, self.post_conv_channels), jnp.bfloat16),
        )
        if self.draft_ring is None:
            return gkv, slots, None
        draft = (4, self.slots, 2, self.draft_ring, HEAD_DIM)
        dkv = DSparkSlotKVStateV3(
            k_ctx_swa=alloc(draft, jnp.bfloat16),
            v_ctx_swa=alloc(draft, jnp.bfloat16),
            ctx_pos_swa=alloc((self.slots, self.draft_ring), jnp.int32, -1),
            k_pages_glob=alloc((1, *page), jnp.int8),
            v_pages_glob=alloc((1, *page), jnp.int8),
            k_scales_glob=alloc((1, *scales), jnp.bfloat16),
            v_scales_glob=alloc((1, *scales), jnp.bfloat16),
            last_f_rnn=alloc((self.slots, HIDDEN_SIZE), jnp.bfloat16),
        )
        return gkv, slots, dkv
