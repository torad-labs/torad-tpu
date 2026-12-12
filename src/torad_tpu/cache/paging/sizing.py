# cython: annotation_typing=False
"""Post-weight HBM accounting and global KV capacity."""

from __future__ import annotations

from typing import Any, Optional, Sequence
from torad_tpu.config.cache import DEFAULT_GLOBAL_KV_PAGES
from torad_tpu.config.engine import DEFAULT_MAX_BATCH_SIZE
from torad_tpu.kernels.quantization.kv_layout import BLOCKSPEC_PAGE_SIZE
from torad_tpu.models.inkling2_small.config import HEAD_DIM, HIDDEN_SIZE


SWA_RING_SIZE_DEFAULT: int = 1024


DSPARK_SWA_RING_SIZE_DEFAULT: int = 1024


def compute_v3_hbm_kv_budget(
    devices: Sequence[Any],
    *,
    num_global_layers: int = 8,
    num_swa_layers: int = 40,
    num_layers: int = 48,
    max_slots: int = DEFAULT_MAX_BATCH_SIZE,
    has_dspark: bool = True,
    dspark_ctx_len: int = 4096,
    kv_dtype_bytes: float = 1.0,
    reserve_xla_gib: float = 4.5,
    fallback_pages: int = DEFAULT_GLOBAL_KV_PAGES,
    page_size: int = BLOCKSPEC_PAGE_SIZE,
    h_kv: int = 2,
    head_dim: int = HEAD_DIM,
    hidden_size: int = HIDDEN_SIZE,
    swa_ring_size: int = SWA_RING_SIZE_DEFAULT,
    page_multiple: int = 64,
    include_hybrid_near_ring: bool = False,
    shard_post_conv: bool = False,
    hybrid_near_ring_size: int = 2048,
    vision_bytes_per_chip: int = 0,
    k_dtype_bytes: float | None = None,
    v_dtype_bytes: float | None = None,
    include_v_means_rot: bool = False,
    weight_savings_bytes_per_chip: int = 0,
) -> dict[str, Any]:
    """Compute exact per-chip TPU HBM3 byte accounting and recommended `global_kv_pages`.

    Matches `LiveTPUv3Engine.__init__` allocations 1:1 (`slot_table_size = max_slots + 1`,
    `page_pool_size = global_kv_pages + 1`, `SessionSlotStatesV3`, `DSparkSlotKVStateV3`, and
    `GlobalKVPoolV3` `k_pages + v_pages + k_scales(8x) + v_scales(8x)` + optional `hybrid_int4`
    `2048`-token `INT8` Near ring).
    """
    fallback = max(1, int(fallback_pages))
    multiple = max(1, int(page_multiple))
    slot_table_size = max(1, int(max_slots)) + 1
    num_chips = max(1, len(devices)) if devices else 1
    eff_post_conv_chans = (
        (int(hidden_size) // num_chips)
        if (bool(shard_post_conv) and num_chips > 1 and int(hidden_size) % num_chips == 0)
        else int(hidden_size)
    )

    # 1. Exact per-chip SessionSlotStatesV3 bytes:
    #    - swa_k_ring + swa_v_ring: 2 * (num_swa_layers, slot_table_size, h_kv, swa_ring_size, head_dim) int8 (1B)
    #    - swa_k_sc   + swa_v_sc:   2 * (num_swa_layers, slot_table_size, h_kv, swa_ring_size) bf16 (2B)
    #    - swa_ring_pos:            (slot_table_size, swa_ring_size) int32 (4B)
    #    - conv_k     + conv_v:     2 * (num_layers, slot_table_size, 3, h_kv * head_dim) bf16 (2B)
    #    - conv_attn_post + ffn:    2 * (num_layers, slot_table_size, 3, eff_post_conv_chans) bf16 (2B)
    swa_kv_bytes = 2 * int(num_swa_layers) * slot_table_size * int(h_kv) * int(swa_ring_size) * int(head_dim)
    swa_sc_bytes = 2 * int(num_swa_layers) * slot_table_size * int(h_kv) * int(swa_ring_size) * 2
    swa_pos_bytes = slot_table_size * int(swa_ring_size) * 4
    conv_kv_bytes = 2 * int(num_layers) * slot_table_size * 3 * (int(h_kv) * int(head_dim)) * 2
    conv_post_bytes = 2 * int(num_layers) * slot_table_size * 3 * eff_post_conv_chans * 2
    slot_state_bytes = swa_kv_bytes + swa_sc_bytes + swa_pos_bytes + conv_kv_bytes + conv_post_bytes
    if include_hybrid_near_ring:
        near_ring_sz = max(1, int(hybrid_near_ring_size))
        hybrid_near_bytes = (
            2 * int(num_global_layers) * slot_table_size * int(h_kv) * near_ring_sz * int(head_dim)
            + 2 * int(num_global_layers) * slot_table_size * int(h_kv) * near_ring_sz * 2
            + slot_table_size * near_ring_sz * 4
        )
        slot_state_bytes += hybrid_near_bytes

    # 2. Exact per-chip per-slot DSparkSlotKVStateV3 bytes (when has_dspark=True):
    #    - k_ctx_swa + v_ctx_swa: 2 * (4, slot_table_size, h_kv, dspark_swa_len, head_dim) bf16 (2B)
    #    - ctx_pos_swa:           (slot_table_size, dspark_swa_len) int32 (4B)
    #    - last_f_rnn:            (slot_table_size, hidden_size) bf16 (2B)
    #    (Global Layer 2 lives in the paged INT8 pool below, aligned 1:1 with GlobalKVPoolV3!)
    if has_dspark:
        d_ctx = max(1, int(dspark_ctx_len))
        d_swa = min(DSPARK_SWA_RING_SIZE_DEFAULT, d_ctx)
        dkv_swa_bytes = 2 * 4 * slot_table_size * int(h_kv) * d_swa * int(head_dim) * 2
        dkv_swa_pos_bytes = slot_table_size * d_swa * 4
        dkv_rnn_bytes = slot_table_size * int(hidden_size) * 2
        dspark_state_bytes = dkv_swa_bytes + dkv_swa_pos_bytes + dkv_rnn_bytes
    else:
        dspark_state_bytes = 0

    # 3. Exact per-page paged KV bytes per chip (GlobalKVPoolV3 + optional DSpark Layer-2 INT8):
    #    - main k_pages  + v_pages:  num_global_layers * h_kv * page_size * head_dim * (k_bytes + v_bytes)
    #    - main k_scales + v_scales: compact 1x (8, 128) bf16 tile when page_size==1024 (64 KiB vs 512 KiB!)
    #    - optional FoR v_means_rot: num_global_layers * h_kv * 8 * head_dim * 2 (bf16 = 32 KiB/page @ h_kv=2)
    #    - dspark L2 k/v + scales:   2 * h_kv * page_size * head_dim * 1 + 2 * h_kv * sc_elems * 2
    eff_k_b = float(kv_dtype_bytes) if k_dtype_bytes is None else float(k_dtype_bytes)
    eff_v_b = float(kv_dtype_bytes) if v_dtype_bytes is None else float(v_dtype_bytes)
    sc_elems_per_page = int(page_size) if int(page_size) == 1024 else 8 * int(page_size)
    kv_data_per_page = int(
        round(int(num_global_layers) * int(h_kv) * int(page_size) * int(head_dim) * (eff_k_b + eff_v_b))
    )
    kv_scales_per_page = 2 * int(num_global_layers) * int(h_kv) * sc_elems_per_page * 2
    v_means_per_page = (
        int(num_global_layers) * int(h_kv) * 8 * int(head_dim) * 2
        if include_v_means_rot
        else 0
    )
    dspark_kv_per_page = (
        (2 * int(h_kv) * int(page_size) * int(head_dim) + 2 * int(h_kv) * sc_elems_per_page * 2)
        if has_dspark
        else 0
    )
    bytes_per_page = kv_data_per_page + kv_scales_per_page + v_means_per_page + dspark_kv_per_page
    reserve_bytes = int(round(float(reserve_xla_gib) * (1024**3)))

    stats: Optional[dict[str, Any]] = None
    if devices:
        m_fn = getattr(devices[0], "memory_stats", None)
        if callable(m_fn):
            try:
                stats = m_fn()
            except Exception:
                stats = None

    vision_bytes = max(0, int(vision_bytes_per_chip))
    if (
        not isinstance(stats, dict)
        or "bytes_limit" not in stats
        or "bytes_in_use" not in stats
        or int(stats["bytes_limit"]) <= 0
        or bytes_per_page <= 0
    ):
        return {
            "telemetry_available": False,
            "bytes_limit": 0,
            "bytes_in_use": 0,
            "slot_state_bytes": slot_state_bytes,
            "dspark_state_bytes": dspark_state_bytes,
            "vision_bytes_per_chip": vision_bytes,
            "reserve_xla_bytes": reserve_bytes,
            "available_kv_bytes": 0,
            "bytes_per_page": bytes_per_page,
            "recommended_pages": fallback,
        }

    bytes_limit = int(stats["bytes_limit"])
    bytes_in_use = max(0, int(stats["bytes_in_use"]) - max(0, int(weight_savings_bytes_per_chip)))
    available_kv_bytes = (
        bytes_limit
        - bytes_in_use
        - slot_state_bytes
        - dspark_state_bytes
        - vision_bytes
        - reserve_bytes
    )
    # Subtract 1 page for `page_pool_size = global_kv_pages + 1` dummy sink page 0
    raw_usable_pages = max(0, (available_kv_bytes // bytes_per_page) - 1)
    aligned_pages = (raw_usable_pages // multiple) * multiple
    recommended = int(aligned_pages) if aligned_pages > 0 else max(1, int(raw_usable_pages))

    return {
        "telemetry_available": True,
        "bytes_limit": bytes_limit,
        "bytes_in_use": bytes_in_use,
        "slot_state_bytes": slot_state_bytes,
        "dspark_state_bytes": dspark_state_bytes,
        "vision_bytes_per_chip": vision_bytes,
        "reserve_xla_bytes": reserve_bytes,
        "available_kv_bytes": available_kv_bytes,
        "bytes_per_page": bytes_per_page,
        "raw_usable_pages": raw_usable_pages,
        "recommended_pages": recommended,
    }


def recommend_global_kv_pages(
    devices: Sequence[Any],
    *,
    num_global_layers: int = 8,
    num_swa_layers: int = 40,
    num_layers: int = 48,
    max_slots: int = DEFAULT_MAX_BATCH_SIZE,
    has_dspark: bool = True,
    dspark_ctx_len: int = 4096,
    kv_dtype_bytes: float = 1.0,
    reserve_xla_gib: float = 4.5,
    fallback_pages: int = DEFAULT_GLOBAL_KV_PAGES,
    page_size: int = BLOCKSPEC_PAGE_SIZE,
    h_kv: int = 2,
    head_dim: int = HEAD_DIM,
    hidden_size: int = HIDDEN_SIZE,
    swa_ring_size: int = SWA_RING_SIZE_DEFAULT,
    page_multiple: int = 64,
    include_hybrid_near_ring: bool = False,
    shard_post_conv: bool = False,
    hybrid_near_ring_size: int = 2048,
    vision_bytes_per_chip: int = 0,
    k_dtype_bytes: float | None = None,
    v_dtype_bytes: float | None = None,
    include_v_means_rot: bool = False,
    weight_savings_bytes_per_chip: int = 0,
) -> int:
    """Recommend `global_kv_pages` from post-weight `devices[0].memory_stats()` HBM3 headroom.

    Rounds measured capacity down to a multiple of `64` pages where possible.
    Returns `fallback_pages` on CPU or when `memory_stats()` is unavailable.
    """
    budget = compute_v3_hbm_kv_budget(
        devices,
        num_global_layers=num_global_layers,
        num_swa_layers=num_swa_layers,
        num_layers=num_layers,
        max_slots=max_slots,
        has_dspark=has_dspark,
        dspark_ctx_len=dspark_ctx_len,
        kv_dtype_bytes=kv_dtype_bytes,
        reserve_xla_gib=reserve_xla_gib,
        fallback_pages=fallback_pages,
        page_size=page_size,
        h_kv=h_kv,
        head_dim=head_dim,
        hidden_size=hidden_size,
        swa_ring_size=swa_ring_size,
        page_multiple=page_multiple,
        include_hybrid_near_ring=include_hybrid_near_ring,
        shard_post_conv=shard_post_conv,
        hybrid_near_ring_size=hybrid_near_ring_size,
        vision_bytes_per_chip=vision_bytes_per_chip,
        k_dtype_bytes=k_dtype_bytes,
        v_dtype_bytes=v_dtype_bytes,
        include_v_means_rot=include_v_means_rot,
        weight_savings_bytes_per_chip=weight_savings_bytes_per_chip,
    )
    return int(budget["recommended_pages"])
