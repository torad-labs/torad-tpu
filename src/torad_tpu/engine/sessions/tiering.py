# cython: annotation_typing=False
"""Host-RAM KV tiering, subpage tail offload, memory pressure, and boundary snapshots."""

from __future__ import annotations

import time
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from torad_tpu.cache.offload import mirror, write_through
from torad_tpu.cache.offload.tiers import KVPage
from torad_tpu.cache.paging.restore import PageRestore
from torad_tpu.cache.paging.transfer import (
    H2D_RESTORE_BATCH_PAGES,
    pack_dspark_pages_for_batch_restore,
    pack_host_pages_for_batch_restore,
)
from torad_tpu.cache.prefix.entries import SubPageTailSnapshot
from torad_tpu.cache.prefix.pages import BoundarySnapshot, copy_payload_to_host
from torad_tpu.cache.prefix.snapshots import decompress_boundary_snapshot
from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
from torad_tpu.cache.pressure import (
    GovernorDirectiveV3,
    MemoryTelemetrySample,
    probe_linux_host_memory_and_vmas,
)
from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.engine.runtime_types import (
    BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S,
    MIRRORED_FREE_PAGE_CUSHION,
    _EngineMixinBase,
    _serialize_engine_execution,
)
from torad_tpu.engine.sessions.boundary import capture_slot_boundary_batched


class _SessionTieringMixin(_EngineMixinBase):
    """Extracted _SessionTieringMixin methods mixed into `LiveTPUv3Engine`."""

    def _extract_tier_page_dev(self, phys_page: int) -> Any:
        pid = jnp.int32(phys_page)
        gkv_p = self._extract_gkv_page_fn(self.gkv, pid)
        extract_d = getattr(self, "_extract_dkv_page_fn", None)
        if self.dkv is not None and extract_d is not None:
            dkv_p = extract_d(self.dkv, pid)
            return (*gkv_p, *dkv_p)
        return gkv_p

    def _put_sharded_np_tree(self, tree: Any) -> Any:
        """Single batched PJRT pytree H2D transfer across `tp` (eliminates 64x serial `device_put` stalls!)."""
        return jax.device_put(tree, self.sharding_tp)

    def capture_subpage_tail(
        self,
        tail_phys_page: int,
        token_ids: list[int] | tuple[int, ...],
        boundary_snapshot: BoundarySnapshot,
    ) -> SubPageTailSnapshot:
        extracted = jax.device_get(self._extract_tier_page_dev(tail_phys_page))
        return mirror.subpage_tail(extracted, token_ids, boundary_snapshot)

    def restore_subpage_tail(self, tail_phys_page: int, tail_snapshot: SubPageTailSnapshot) -> None:
        tl = tail_snapshot.tail_len
        kt = np.asarray(tail_snapshot.k_tail)
        vt = np.asarray(tail_snapshot.v_tail)
        kst = np.asarray(tail_snapshot.k_sc_tail)
        vst = np.asarray(tail_snapshot.v_sc_tail)
        ps = BLOCKSPEC_PAGE_SIZE
        kp_full = np.zeros(kt.shape[:-2] + (ps, kt.shape[-1]), dtype=kt.dtype)
        vp_full = np.zeros(vt.shape[:-2] + (ps, vt.shape[-1]), dtype=vt.dtype)
        ks_full = np.zeros(kst.shape[:-1] + (ps,), dtype=kst.dtype)
        vs_full = np.zeros(vst.shape[:-1] + (ps,), dtype=vst.dtype)
        kp_full[..., :tl, :] = kt
        vp_full[..., :tl, :] = vt
        ks_full[..., :tl] = kst
        vs_full[..., :tl] = vst
        if self.gkv.v_means_rot is not None:
            vm_raw = getattr(tail_snapshot, "v_means_rot", None)
            if vm_raw is None:
                raise ValueError("k8v4_for sub-page tail restore requires v_means_rot")
            vm_arr = np.asarray(vm_raw)
            if vm_arr.ndim == kp_full.ndim and vm_arr.shape[-2] == 8:
                vm_arr = vm_arr[..., 0, :]
            dev_tup = self._put_sharded_np_tree((kp_full, vp_full, ks_full, vs_full, vm_arr))
        else:
            dev_tup = self._put_sharded_np_tree((kp_full, vp_full, ks_full, vs_full))
        self.gkv = self._restore_gkv_page_fn(self.gkv, jnp.int32(tail_phys_page), dev_tup)
        restore_d = getattr(self, "_restore_dkv_page_fn", None)
        if self.dkv is not None and restore_d is not None:
            has_ds_tail = (
                tail_snapshot.dspark_k_tail is not None
                and tail_snapshot.dspark_v_tail is not None
                and tail_snapshot.dspark_k_sc_tail is not None
                and tail_snapshot.dspark_v_sc_tail is not None
            )
            if not has_ds_tail:
                if self._uses_paged_dspark_kv():
                    raise ValueError("Paged DSpark sub-page tail restore requires dspark tail tensors")
                return
            dkt = np.asarray(tail_snapshot.dspark_k_tail)
            dvt = np.asarray(tail_snapshot.dspark_v_tail)
            dkst = np.asarray(tail_snapshot.dspark_k_sc_tail)
            dvst = np.asarray(tail_snapshot.dspark_v_sc_tail)
            dkp_full = np.zeros(dkt.shape[:-2] + (ps, dkt.shape[-1]), dtype=dkt.dtype)
            dvp_full = np.zeros(dvt.shape[:-2] + (ps, dvt.shape[-1]), dtype=dvt.dtype)
            dks_full = np.zeros(dkst.shape[:-1] + (ps,), dtype=dkst.dtype)
            dvs_full = np.zeros(dvst.shape[:-1] + (ps,), dtype=dvst.dtype)
            dkp_full[..., :tl, :] = dkt
            dvp_full[..., :tl, :] = dvt
            dks_full[..., :tl] = dkst
            dvs_full[..., :tl] = dvst
            d_dev_tup = self._put_sharded_np_tree((dkp_full, dvp_full, dks_full, dvs_full))
            self.dkv = restore_d(self.dkv, jnp.int32(tail_phys_page), d_dev_tup)

    def mirror_page_to_host_tier(
        self,
        page_hash: bytes,
        phys_page: int,
        *,
        snapshot: BoundarySnapshot | None = None,
        boundary_tokens: int = 0,
        pinned: bool = False,
        allow_extract: bool = True,
    ) -> None:
        tier = self.tiered_kv
        if tier is None or tier.refresh_resident_page(
            page_hash, snapshot=snapshot, boundary_tokens=boundary_tokens, pinned=pinned
        ) or not allow_extract:
            return
        self._store_host_mirror(
            page_hash, jax.device_get(self._extract_tier_page_dev(phys_page)),
            snapshot=snapshot, boundary_tokens=boundary_tokens, pinned=pinned,
        )

    def _store_host_mirror(
        self, page_hash: bytes, host_page: Any, *, snapshot: Any,
        boundary_tokens: int, pinned: bool = False,
    ) -> None:
        if self.tiered_kv is not None:
            mirror.store(
                self.tiered_kv, page_hash, host_page, snapshot=snapshot, boundary_tokens=boundary_tokens,
                pinned=pinned, scrubber=getattr(self, "kv_page_scrubber", None),
            )

    def _replenish_mirrored_free_pages(
        self,
        target_free: int = MIRRORED_FREE_PAGE_CUSHION,
        *,
        candidate_hashes: Sequence[bytes] | None = None,
    ) -> int:
        """Proactively reclaim already-mirrored `refcount == 0` HBM cache leaves (0 device DMAs)."""
        tier = self.tiered_kv
        pc = self.prefix_cache
        if tier is None or pc is None:
            return 0
        need = (
            int(target_free)
            if candidate_hashes is not None
            else (int(target_free) - len(self._free_pages))
        )
        if need <= 0:
            return 0
        evict_mirrored_fn = getattr(pc, "evict_mirrored_only_with_meta", None)
        if not callable(evict_mirrored_fn):
            return 0
        evicted = evict_mirrored_fn(
            need,
            tier.can_back_eviction,
            candidate_hashes=candidate_hashes,
        )
        if not evicted:
            return 0
        self._free_pages.extend(phys for _, phys, *_ in evicted)
        write_through.release_resident(tier, evicted)
        return len(evicted)

    def sweep_idle_offload(self, now: float | None = None) -> dict[str, int]:
        """Offload idle contexts (`>= idle_offload_ttl_s`, e.g. 30 min) to Host DDR5 RAM and reclaim HBM3 pages."""
        now_t = time.monotonic() if now is None else float(now)
        expired_parked = 0
        reclaimed_hbm = 0
        if isinstance(self.prefix_cache, TurnAwarePrefixCacheV3):
            expired_parked = self.prefix_cache.expire_parked(now_t)
            z_reclaimed = self.prefix_cache.drain_reclaimed_pages()
            if z_reclaimed:
                self._free_pages.extend(z_reclaimed)
                reclaimed_hbm += len(z_reclaimed)
        tier_res = {"demoted": 0, "evicted": 0}
        demoted_to_host = 0
        if self.tiered_kv is not None:
            tier_res = self.tiered_kv.sweep_ttls(now_t)
            demoted_to_host = int(tier_res["demoted"])
            if demoted_to_host > 0 and self.prefix_cache is not None:
                ev = self._evict_prefix_pages_with_tier2_mirror(demoted_to_host)
                if ev:
                    self._free_pages.extend(ev)
                    reclaimed_hbm += len(ev)
            # With lazy on-eviction Tier-2 mirroring (`mirror_pages_per_close == 0`), idle HBM
            # pages past `idle_offload_ttl_s` are not yet mirrored in `tiered_kv`. Lazily mirror
            # and demote up to one bounded mirror batch per sweep tick so idle contexts offload to
            # Host DDR5 RAM without blocking active decode or dropping unmirrored pages.
            ttl_s = self.idle_offload_ttl_s
            idle_budget = self._cache_environment.mirror_pages_per_evict
            if (
                ttl_s is not None
                and ttl_s > 0.0
                and idle_budget > 0
                and self.prefix_cache is not None
            ):
                cutoff = now_t - float(ttl_s)
                ev_idle = self._evict_prefix_pages_with_tier2_mirror(
                    idle_budget,
                    mirror_budget_ref=[idle_budget],
                    max_last_access=cutoff,
                )
                if ev_idle:
                    self._free_pages.extend(ev_idle)
                    reclaimed_hbm += len(ev_idle)
                    demoted_to_host += len(ev_idle)
            reclaimed_hbm += self._replenish_mirrored_free_pages()
        return {
            "expired_parked": expired_parked,
            "demoted_to_host": demoted_to_host,
            "evicted_from_host": tier_res["evicted"],
            "reclaimed_hbm_pages": reclaimed_hbm,
        }

    def _build_memory_telemetry_sample(self) -> MemoryTelemetrySample:
        evictable_cached = (
            int(self.prefix_cache.evictable_page_count)
            if self.prefix_cache is not None
            else 0
        )
        hbm_used = max(0, self.global_kv_pages - len(self._free_pages) - evictable_cached)
        host_kv_used = 0
        host_kv_max = 0
        nvme_used = 0
        nvme_max = 0
        if self.tiered_kv is not None:
            t_stats = self.tiered_kv.stats()
            host_kv_used = int(t_stats.get("host_bytes_used", 0) or 0) + int(
                t_stats.get("snapshot_bytes", 0) or 0
            )
            host_kv_max = int(getattr(self.tiered_kv, "max_host_bytes", 0) or 0) + int(
                getattr(self.tiered_kv, "max_snapshot_bytes", 0) or 0
            )
            nvme_used, nvme_max = self.tiered_kv.disk_usage()
        snap_used = 0
        snap_max = 0
        if self.prefix_cache is not None:
            p_stats = self.prefix_cache.stats()
            # `snapshot_bytes` (`_snapshot_lru`) is 100% LRU-evictable cache on demand
            # (identical to `evictable_page_count` on HBM above); counting warm LRU fill
            # as un-reclaimable pressure permanently pinned `host_cache` >= 0.94 ("critical")
            # and clamped `effective_max_batch_size` to 2. Count only active parked turn tails.
            snap_used = int(p_stats.get("parked_tail_bytes", 0) or 0)
            snap_max = int(getattr(self.prefix_cache, "max_snapshot_bytes", 0) or 0) + int(
                getattr(self.prefix_cache, "max_parked_tail_bytes", 0) or 0
            )
        linux_mem = probe_linux_host_memory_and_vmas()
        return MemoryTelemetrySample(
            hbm_used_pages=hbm_used,
            hbm_total_pages=max(1, self.global_kv_pages),
            host_kv_used_bytes=host_kv_used,
            host_kv_max_bytes=host_kv_max,
            snapshot_used_bytes=snap_used,
            snapshot_max_bytes=snap_max,
            host_mem_available_bytes=linux_mem["host_mem_available_bytes"],
            host_mem_total_bytes=linux_mem["host_mem_total_bytes"],
            vma_count=linux_mem["vma_count"],
            max_map_count=linux_mem["max_map_count"],
            nvme_used_bytes=nvme_used,
            nvme_max_bytes=nvme_max,
        )

    def evaluate_memory_pressure(
        self,
        *,
        apply_reclaim: bool = True,
        now: float | None = None,
    ) -> GovernorDirectiveV3:
        """Sample HBM3 + Host DDR5 + Linux VMA + NVMe pressure and optionally execute proactive reclaim."""
        sample = self._build_memory_telemetry_sample()
        directive = self.memory_governor.evaluate(sample)
        if apply_reclaim and directive.state != "normal":
            if isinstance(self.prefix_cache, TurnAwarePrefixCacheV3) and directive.shorten_park_ttl_factor < 1.0:
                ttl = getattr(self.prefix_cache, "park_ttl_s", None)
                eff_now = now
                if ttl is not None:
                    eff_now = (time.monotonic() if now is None else now) + ttl * (
                        1.0 - directive.shorten_park_ttl_factor
                    )
                self.prefix_cache.expire_parked(eff_now)
                z_reclaimed = self.prefix_cache.drain_reclaimed_pages()
                if z_reclaimed:
                    self._free_pages.extend(z_reclaimed)
            if self.prefix_cache is not None and directive.proactive_hbm_evict_pages > 0:
                proactive_cap = min(
                    int(directive.proactive_hbm_evict_pages),
                    max(1, self._cache_environment.mirror_pages_per_evict),
                )
                evicted_ids = self._evict_prefix_pages_with_tier2_mirror(proactive_cap)
                if evicted_ids:
                    self._free_pages.extend(evicted_ids)
            if self.tiered_kv is not None and directive.proactive_host_demote_bytes > 0:
                self.tiered_kv.sweep_ttls(now)
                evict_fn = getattr(self.tiered_kv, "evict_host_bytes", None)
                if callable(evict_fn):
                    evict_fn(directive.proactive_host_demote_bytes,
                             min_page_bytes=directive.host_ram_reclaim_bytes)
            if (
                directive.dominant_axis == "host_ram"
                and directive.state in ("high", "critical")
                and self.prefix_cache is not None
            ):
                trim_fn = getattr(self.prefix_cache, "trim_snapshots_to_bytes", None)
                if callable(trim_fn):
                    max_sb = int(getattr(self.prefix_cache, "max_snapshot_bytes", 0) or 0)
                    target_sb = (max_sb // 4) if directive.state == "critical" else (max_sb // 2)
                    trim_fn(target_sb)
        return directive

    def maybe_enforce_memory_pressure(
        self,
        *,
        min_interval_s: float = 5.0,
        now: float | None = None,
    ) -> GovernorDirectiveV3 | None:
        """Rate-limited scheduler hook that enforces active host-RAM and HBM reclaim."""
        now_t = time.monotonic() if now is None else float(now)
        last_t = float(getattr(self, "_last_mem_pressure_eval_ts", -1e9))
        if (now_t - last_t) < max(0.25, float(min_interval_s)):
            return None
        self._last_mem_pressure_eval_ts = now_t
        return self.evaluate_memory_pressure(apply_reclaim=True, now=now_t)

    def _uses_paged_dspark_kv(self) -> bool:
        """True iff this engine holds a real paged DSpark Layer-2 KV pool."""
        dkv = getattr(self, "dkv", None)
        return dkv is not None and hasattr(dkv, "k_pages_glob")

    def boundary_dspark_compatible(
        self,
        snap: BoundarySnapshot | None,
        tail: SubPageTailSnapshot | None = None,
    ) -> bool:
        """Verify cached boundary/tail snapshots match active KV FoR and paged DSpark layouts."""
        if (
            tail is not None
            and getattr(getattr(self, "gkv", None), "v_means_rot", None) is not None
            and getattr(tail, "v_means_rot", None) is None
        ):
            return False
        if not self._uses_paged_dspark_kv():
            return True
        if snap is None or snap.dspark_state is None:
            return False
        ds = snap.dspark_state
        if isinstance(snap, BoundarySnapshot):
            if len(ds) != 4:
                return False
        elif hasattr(ds, "k_glob"):
            if ds.k_glob is not None:
                return False
        elif hasattr(ds, "k_glob_q"):
            if ds.k_glob_q is not None:
                return False
        else:
            try:
                if len(ds) != 4:
                    return False
            except TypeError:
                return False
        if tail is not None and (
            tail.dspark_k_tail is None
            or tail.dspark_v_tail is None
            or tail.dspark_k_sc_tail is None
            or tail.dspark_v_sc_tail is None
        ):
            return False
        return True

    def _verified_tier_restore_page(self, page_hash: bytes) -> tuple[KVPage, BoundarySnapshot | None] | None:
        if self.tiered_kv is None:
            return None
        return mirror.verified_restore(
            self.tiered_kv, page_hash, has_paged_dspark=self._uses_paged_dspark_kv(),
            rotated=getattr(getattr(self, "gkv", None), "v_means_rot", None) is not None,
            compatible=self.boundary_dspark_compatible, scrubber=getattr(self, "kv_page_scrubber", None),
        )

    def _find_deepest_tier2_restore_hashes(
        self,
        prompt_tokens: list[int],
        *,
        precomputed_hashes: Sequence[bytes] | None = None,
        allow_wait: bool = True,
    ) -> tuple[tuple[bytes, ...], int]:
        """Return `(cand_hashes[:best_tier2_idx+1], missing_in_hbm)` when Tier-2 holds restorable prefix pages."""
        if self.tiered_kv is None or self.prefix_cache is None:
            return (), 0
        wt = getattr(self, "_write_through_worker", None)
        wt_pending = wt is not None and wt.pending_count > 0
        if not wt_pending and not self.tiered_kv.has_restore_source:
            return (), 0
        n_tok = len(prompt_tokens)
        max_pages = (n_tok - 1) // BLOCKSPEC_PAGE_SIZE if n_tok > BLOCKSPEC_PAGE_SIZE else 0
        if max_pages <= 0:
            return (), 0
        if precomputed_hashes is not None and len(precomputed_hashes) >= max_pages:
            cand_hashes: Sequence[bytes] = precomputed_hashes[:max_pages]
        else:
            cand_hashes = self.prefix_cache.compute_page_hashes(
                prompt_tokens[: max_pages * BLOCKSPEC_PAGE_SIZE]
            )
        if allow_wait and wt_pending and wt is not None:
            if int(getattr(self, "_exec_lock_depth", 0) or 0) > 0:
                with self._exec_lock_released():
                    wt.wait_for_hashes(cand_hashes, timeout_s=BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S)
            else:
                wt.wait_for_hashes(cand_hashes, timeout_s=BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S)
        return self.tiered_kv.deepest_restore(
            cand_hashes, cached=self.prefix_cache,
            pinned_tail_pages=self.prefix_cache.matching_pinned_tail_pages(cand_hashes, prompt_tokens),
        )

    def _transfer_restored_pages(self, pages: list[KVPage], physical: list[int]) -> None:
        """Only the executor replaces the donated target and draft buffers."""
        cap = H2D_RESTORE_BATCH_PAGES
        indices, payload = pack_host_pages_for_batch_restore(
            pages, physical,
            is_int4_mode=self.global_kv_mode in ("int4", "hybrid_int4"),
            is_v_int4=self.global_kv_mode in ("int4", "hybrid_int4", "k8v4_for"),
            require_v_means_rot=getattr(self.gkv, "v_means_rot", None) is not None,
            batch_cap=cap,
        )
        self.gkv = self._batch_restore_gkv_pages_fn(
            self.gkv, jax.device_put(indices, self._sharding_rep), self._put_sharded_np_tree(payload),
        )
        restore_draft = getattr(self, "_batch_restore_dkv_pages_fn", None)
        if getattr(self, "dkv", None) is not None and restore_draft is not None:
            packed = pack_dspark_pages_for_batch_restore(pages, physical, batch_cap=cap)
            if packed is not None:
                indices, draft = packed
                self.dkv = restore_draft(
                    self.dkv, jax.device_put(indices, self._sharding_rep), self._put_sharded_np_tree(draft),
                )

    def _page_restore(self) -> PageRestore:
        if self.prefix_cache is None:
            raise RuntimeError("Prefix cache must be enabled for KV materialization")
        budget = [self._cache_environment.mirror_pages_per_evict]

        def reclaim(target: int, allow_pinned: bool) -> None:
            self.drain_async_reclaims()
            deficit = target - len(self._free_pages)
            if deficit > 0:
                self._free_pages.extend(self._evict_prefix_pages_with_tier2_mirror(
                    deficit, mirror_budget_ref=budget, allow_mirrored_pinned_fallback=allow_pinned,
                ))

        return PageRestore(
            self.prefix_cache, self._free_pages, reclaim,
            self._verified_tier_restore_page, self._transfer_restored_pages,
        )

    def _restore_host_pages_bounded(
        self,
        target_hashes: Sequence[bytes],
        *,
        max_restore_pages: int | None = None,
        staged_pins: list[bytes] | None = None,
    ) -> tuple[int, bool]:
        """Return the pages transferred and whether prefill can now bind the prefix."""
        if not target_hashes or self.tiered_kv is None or self.prefix_cache is None:
            return 0, True
        result = self._page_restore().run(
            target_hashes, required=False, retain=staged_pins, limit=max_restore_pages,
        )
        return result.transferred, not result.more

    def _restore_host_pages_if_needed(
        self,
        prompt_tokens: list[int],
        *,
        precomputed_hashes: Sequence[bytes] | None = None,
    ) -> int:
        """Transparently restore Tier-2 Host DDR5 KV pages back into HBM3 when an offloaded context resumes."""
        target_hashes, missing = self._find_deepest_tier2_restore_hashes(
            prompt_tokens, precomputed_hashes=precomputed_hashes
        )
        if not target_hashes or missing <= 0:
            return 0
        restored, _ = self._restore_host_pages_bounded(target_hashes, max_restore_pages=None)
        return restored

    @_serialize_engine_execution
    def materialize_handoff_pages(
        self, hashes: Sequence[bytes], *, pin_for_session: bool = False,
    ) -> list[int]:
        """Materialize KV into TPU HBM; optionally transfer cache pins to a resumed session."""
        result = self._page_restore().run(hashes, required=True, retain=[] if pin_for_session else None)
        return [result.physical[i] for i in range(len(hashes))]

    def _flush_deferred_dspark_local_for_slot(self, slot_id: int) -> None:
        commit_fn = getattr(self, "_commit_prefill_taps", None)
        if not callable(commit_fn) or getattr(self, "dkv", None) is None:
            return
        for s in tuple(getattr(self, "sessions", {}).values()):
            if int(getattr(s, "slot_id", -1)) == int(slot_id):
                deferred = getattr(s, "deferred_dspark_local", None)
                if deferred is not None:
                    s.deferred_dspark_local = None
                    taps_d, pos_d, valid_d, wphys_d, woffs_d = deferred
                    commit_fn(
                        taps_d,
                        pos_d,
                        np.asarray([int(slot_id)], dtype=np.int32),
                        valid_d,
                        wphys_d,
                        woffs_d,
                        commit_global=False,
                        commit_local=True,
                    )

    def capture_slot_boundary(self, slot_id: int, boundary_tokens: int) -> BoundarySnapshot:
        """Capture detached host-RAM snapshot via 1 fused JIT slice + async D2H + 1 `device_get`."""
        self._flush_deferred_dspark_local_for_slot(slot_id)
        snap_fn = getattr(self, "_snap_extract_fn", None) or self._fused_extract_boundary_fn
        snap = capture_slot_boundary_batched(
            self.slots,
            self.dkv,
            slot_id,
            boundary_tokens,
            extract_fn=snap_fn,
        )
        if len(snap.swa_state) == 5 and self._extract_gkv_near_slot_fn is not None:
            near_dev = self._extract_gkv_near_slot_fn(self.gkv, jnp.int32(slot_id))
            near_host = copy_payload_to_host(jax.device_get(near_dev))
            return BoundarySnapshot(
                swa_state=tuple(snap.swa_state) + tuple(near_host),
                conv_state=snap.conv_state,
                dspark_state=snap.dspark_state,
                boundary_tokens=snap.boundary_tokens,
            )
        return snap

    def flush_prefix_snapshots(self, timeout: float | None = None) -> None:
        """Wait for any in-flight async `BoundarySnapshot`, `AsyncTurnParker`, and write-through D2H copies."""
        flush_wt = getattr(self, "_flush_deferred_write_through", None)
        if callable(flush_wt):
            for s in tuple(getattr(self, "sessions", {}).values()):
                if getattr(s, "deferred_wt_pages", None):
                    flush_wt(s)
        if self._async_snapshotter is not None:
            self._async_snapshotter.flush(timeout=timeout)
        if self._async_turn_parker is not None:
            self._async_turn_parker.flush(timeout=timeout)
            self.drain_async_reclaims()
        wt = getattr(self, "_write_through_worker", None)
        if wt is not None:
            wt.flush(timeout=timeout)

    def clear_idle_prefix_cache(self) -> list[int]:
        """Clear all cached prefix pages + snapshots when no sessions are active and recycle pages."""
        if self.sessions:
            raise RuntimeError("Cannot clear prefix cache while sessions are active")
        if self._async_snapshotter is not None:
            self._async_snapshotter.flush()
        if self._async_turn_parker is not None:
            self._async_turn_parker.flush()
            self.drain_async_reclaims()
        wt = getattr(self, "_write_through_worker", None)
        if wt is not None:
            wt.flush()
        if self.prefix_cache is None:
            return []
        freed = self.prefix_cache.clear()
        if freed:
            self._free_pages.extend(freed)
        return freed

    def restore_slot_boundary(self, slot_id: int, snapshot: BoundarySnapshot) -> None:
        """Restore a host-RAM `BoundarySnapshot` back into TPU slot `slot_id` (zero ICI traffic)."""
        if not isinstance(snapshot, BoundarySnapshot):
            snapshot = decompress_boundary_snapshot(snapshot)
        raw_swa = snapshot.swa_state
        if isinstance(raw_swa, tuple) and len(raw_swa) == 10:
            swa_host, near_host = raw_swa[:5], raw_swa[5:]
        else:
            swa_host, near_host = raw_swa, None
        fused_fn = getattr(self, "_fused_restore_boundary_fn", None)
        if (
            fused_fn is not None
            and self.dkv is not None
            and snapshot.dspark_state is not None
        ):
            swa_dev, conv_dev, dkv_dev = self._put_sharded_np_tree(
                (swa_host, snapshot.conv_state, snapshot.dspark_state)
            )
            self.slots, self.dkv = fused_fn(
                self.slots, self.dkv, jnp.int32(slot_id), swa_dev, conv_dev, dkv_dev
            )
        else:
            swa_dev, conv_dev = self._put_sharded_np_tree((swa_host, snapshot.conv_state))
            self.slots = self._restore_slot_fn(self.slots, jnp.int32(slot_id), swa_dev, conv_dev)
            if (
                self.dkv is not None
                and self._restore_dkv_slot_fn is not None
                and snapshot.dspark_state is not None
            ):
                dkv_dev = self._put_sharded_np_tree(snapshot.dspark_state)
                self.dkv = self._restore_dkv_slot_fn(self.dkv, jnp.int32(slot_id), dkv_dev)
        if near_host is not None and self._restore_gkv_near_slot_fn is not None:
            near_dev = self._put_sharded_np_tree(near_host)
            self.gkv = self._restore_gkv_near_slot_fn(self.gkv, jnp.int32(slot_id), near_dev)
