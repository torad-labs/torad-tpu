# cython: annotation_typing=False
"""Encode extracted KV leaves and validate host mirrors before reuse. No live device state."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from torad_tpu.cache.offload.format import KVPage
from torad_tpu.cache.offload.tiers import TieredKVManagerV3
from torad_tpu.cache.paging.checksums import KVPageIntegrityScrubberV3
from torad_tpu.cache.prefix.entries import SubPageTailSnapshot
from torad_tpu.cache.prefix.pages import BoundarySnapshot
from torad_tpu.cache.prefix.snapshots import decompress_boundary_snapshot
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE


def extracted_page(leaves: Sequence[Any]) -> KVPage:
    """Target K/V and scales, optional rotated means, then optional draft K/V and scales."""
    n = len(leaves)
    if n not in (4, 5, 8, 9):
        raise ValueError(f"Unexpected extracted tier page leaf count: {n}")
    means = leaves[4] if n in (5, 9) else None
    k, v, k_sc, v_sc = leaves[:4]
    if n < 8:
        return KVPage(k, v, k_sc, v_sc, v_means_rot=means)
    dk, dv, dk_sc, dv_sc = leaves[-4:]
    return KVPage(
        k, v, k_sc, v_sc, v_means_rot=means,
        dspark_k=dk, dspark_v=dv, dspark_k_scales=dk_sc, dspark_v_scales=dv_sc,
    )


def subpage_tail(
    extracted: Sequence[Any], token_ids: Sequence[int], boundary_snapshot: BoundarySnapshot,
) -> SubPageTailSnapshot:
    total = len(token_ids)
    length = total % BLOCKSPEC_PAGE_SIZE
    if not length:
        raise ValueError(f"Expected non-zero tail_len for total={total}")
    page = extracted_page(extracted)
    draft = {}
    if page.dspark_k is not None:
        draft = {
            "dspark_k_tail": page.dspark_k[..., :length, :],
            "dspark_v_tail": page.dspark_v[..., :length, :],
            "dspark_k_sc_tail": page.dspark_k_scales[..., :length],
            "dspark_v_sc_tail": page.dspark_v_scales[..., :length],
        }
    return SubPageTailSnapshot.from_device(
        k_tail=page.k[..., :length, :], v_tail=page.v[..., :length, :],
        k_sc_tail=page.k_scales[..., :length], v_sc_tail=page.v_scales[..., :length],
        tail_tokens=token_ids[-length:], total_tokens=total, boundary_snapshot=boundary_snapshot,
        v_means_rot=page.v_means_rot, **draft,
    )


def store(
    tier: TieredKVManagerV3, page_hash: bytes, host_page: Sequence[Any] | None, *,
    snapshot: Any, boundary_tokens: int, pinned: bool, scrubber: KVPageIntegrityScrubberV3 | None,
) -> None:
    if tier.refresh_resident_page(
        page_hash, snapshot=snapshot, boundary_tokens=boundary_tokens, pinned=pinned,
    ) or host_page is None:
        return
    # The checksum must cover the representation that will be restored, including INT4 packing.
    page = tier.normalize_page(extracted_page(host_page))
    if scrubber is not None:
        try:
            scrubber.register_page(
                page_hash, page.k, page.v, page.k_scales, page.v_scales, page.v_means_rot
            )
            if (
                page.dspark_k is not None
                and page.dspark_v is not None
                and page.dspark_k_scales is not None
                and page.dspark_v_scales is not None
            ):
                scrubber.register_page(
                    b"dspark:" + page_hash,
                    page.dspark_k,
                    page.dspark_v,
                    page.dspark_k_scales,
                    page.dspark_v_scales,
                )
        except Exception as exc:
            print(f"[kv mirror] checksum registration failed: {exc}", file=sys.stderr)
    tier.insert_page(
        page_hash, page,
        snapshot=snapshot, boundary_tokens=boundary_tokens, pinned=pinned,
    )
    tier.mirror_page_async(page_hash)


def verified_restore(
    tier: TieredKVManagerV3, page_hash: bytes, *, has_paged_dspark: bool, rotated: bool,
    compatible: Callable[[BoundarySnapshot], bool], scrubber: KVPageIntegrityScrubberV3 | None,
) -> tuple[KVPage, BoundarySnapshot | None] | None:
    restored = tier.get_restore_page(page_hash)
    if restored is None:
        return None
    page, snap = restored
    if snap is not None and not isinstance(snap, BoundarySnapshot):
        snap = decompress_boundary_snapshot(snap)
    if has_paged_dspark:
        if (
            page.dspark_k is None
            or page.dspark_v is None
            or page.dspark_k_scales is None
            or page.dspark_v_scales is None
        ):
            return None
        if (
            not bool(np.all(np.isfinite(np.asarray(page.dspark_k_scales, dtype=np.float32))))
            or not bool(np.all(np.isfinite(np.asarray(page.dspark_v_scales, dtype=np.float32))))
        ):
            return None
        if snap is not None and not compatible(snap):
            snap = None
    if rotated:
        if page.v_means_rot is None:
            return None
        if not bool(np.all(np.isfinite(np.asarray(page.v_means_rot, dtype=np.float32)))):
            return None
    if scrubber is not None:
        result = scrubber.verify_page(
            page_hash, page.k, page.v, page.k_scales, page.v_scales, page.v_means_rot
        )
        if not result.ok and (getattr(result, "quarantined", False) or result.reason != "unregistered"):
            return None
        if has_paged_dspark and page.dspark_k is not None:
            d_res = scrubber.verify_page(
                b"dspark:" + page_hash,
                page.dspark_k,
                page.dspark_v,
                page.dspark_k_scales,
                page.dspark_v_scales,
            )
            if not d_res.ok and (getattr(d_res, "quarantined", False) or d_res.reason != "unregistered"):
                return None
    return page, snap
